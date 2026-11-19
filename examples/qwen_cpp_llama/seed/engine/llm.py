"""The engine entry point: llama.cpp behind the standard ``LLMEngine`` interface.

This is the candidate-editable half of the seed. ``generate`` and
``generate_logits`` drive a long-lived ``llama_context`` through the ctypes
bindings in ``bindings.py``; the C++ those bindings touch lives in ``cpp/`` and
is compiled to ``libllama.so`` by ``build.py`` at construction time (or, for the
frozen reference, loaded from a bundled ``libllama.so`` directory).

The public surface matches the other speccompiler CPU tasks exactly:

    generate(prompts, max_new_tokens, sampling) -> list[list[int]]
    generate_logits(prompts, max_new_tokens, topk, sampling) -> nested lists

Decode shape
------------
llama.cpp decodes one batch per call and keeps a K/V cache per *sequence id*.
Ragged batches need no padding: every token carries its own sequence id and
position, and attention is causal within a sequence, so a sequence's logits
depend only on its own history — never on what else is in the batch.

The loop is the standard llama.cpp generation loop, batched:

  * prefill: one ``llama_decode`` over every prompt token, with the LAST token
    of each sequence marked for logit output; that yields one logit row per
    sequence, in sequence order.
  * each decode step: read the current logit rows (index ``i`` = the i-th token
    with logits flag set in the batch we just decoded, which is exactly the
    alive sequences in order), sample greedily (the declared mode), record
    row/argmax, then ``llama_decode`` the sampled tokens at their positions --
    which refreshes the logit rows for the next step.

Greedy sampling is an argmax over the raw float32 logits; the full
``vocab_size`` row is read so ``generate_logits`` can expose the top-k values
the tier-1 gate compares.
"""

from __future__ import annotations

import ctypes as C
import os
from pathlib import Path

import numpy as np

from . import bindings
from .sampler import SamplingParams

# Context sizing. llama.cpp divides n_ctx across the n_seq_max sequences and
# pads each share to 256, so n_ctx must be (per-sequence ceiling) x n_seq_max.
# Declared max_model_len is 2048; the off-spec long scenario reaches 1200 + 3.
MAX_SEQ = 16
N_CTX = 2048 * MAX_SEQ  # 32768: 2048 tokens per sequence
# n_batch is the largest single llama_decode; the off-spec long prefill is
# ~1200 tokens, so it must be at least that. n_ubatch is the physical split.
N_BATCH = 2048
N_UBATCH = 512
SEQ_PER_TOKEN = 8  # per-token seq-id array capacity (index 0 is the real id)


def _topk_rows(values: np.ndarray, k: int) -> list[list[float]]:
    """Top-``k`` (token_id, logit) pairs of one vocab row, descending."""
    idx = np.argpartition(values, -k)[-k:]
    idx = idx[np.argsort(-values[idx])]
    return [[int(t), float(values[t])] for t in idx]


class _GgufParam:
    """One GGUF tensor as a ``named_parameters()`` entry.

    Tier 1 freezes parameter dtypes: the grader reads ``engine.model`` and
    compares each side's dtype histogram. llama.cpp's weights live inside a
    single opaque GGUF file, not as Python tensors, so the model stand-in
    replays the file's own tensor-dtype census — the exact thing a candidate
    cannot change without producing a different checkpoint, which both sides
    read from the same staged file.
    """

    def __init__(self, name: str, dtype: str, numel: int):
        self.name = name
        self.dtype = dtype
        self._numel = numel

    def numel(self) -> int:
        return self._numel


class GgufTensorCensus:
    """``named_parameters()`` over every tensor in a GGUF file, lazily read."""

    def __init__(self, gguf_path: Path):
        self.gguf_path = gguf_path
        self._census: list[_GgufParam] | None = None

    def _read(self) -> list[_GgufParam]:
        from gguf.gguf_reader import GGUFReader
        out = []
        for t in GGUFReader(self.gguf_path).tensors:
            dtype = getattr(t.tensor_type, "name", str(int(t.tensor_type)))
            n = 1
            for d in t.shape:
                n *= d
            out.append(_GgufParam(t.name, dtype, int(n)))
        return out

    def named_parameters(self):
        if self._census is None:
            self._census = self._read()
        return ((p.name, p) for p in self._census)


class LLMEngine:
    def __init__(self, model_dir: str, *, lib_dir: str = ""):
        # ``model_dir`` is the checkpoint directory; the GGUF is discovered
        # beside it (the grader stages both). The library directory defaults to
        # whatever build_engine produced for this checkout.
        self.model_dir = Path(model_dir)
        self.lib_dir = lib_dir

        self.gguf = self._resolve_gguf()
        # Resolve the library directory lazily: the frozen reference passes
        # ``lib_dir`` and never touches the build system; the candidate lets
        # ``build_engine()`` compile its ``cpp/`` tree.
        if not self.lib_dir:
            from .build import build_engine
            self.lib_dir = build_engine()
        self._lib = bindings.LlamaLib(self.lib_dir)
        self._load(self.gguf)
        # Tier 1 freezes parameter dtypes: the grader reads this stand-in.
        self.model = GgufTensorCensus(self.gguf)

    # -- construction ----------------------------------------------------------

    def _resolve_gguf(self) -> Path:
        cand = self.model_dir / "qwen2.5-0.5b-f16.gguf"
        if cand.exists():
            return cand
        for p in (self.model_dir, self.model_dir.parent):
            found = sorted(p.glob("*.gguf"))
            if found:
                return found[0]
        raise FileNotFoundError(
            f"no gguf model under {self.model_dir}; convert the checkpoint with "
            "llama.cpp's convert_hf_to_gguf.py first")

    def _load(self, gguf: Path) -> None:
        lib = self._lib.lib
        model = lib.llama_model_load_from_file(str(gguf).encode(),
                                               lib.llama_model_default_params())
        if not model:
            raise RuntimeError(f"llama_model_load_from_file failed for {gguf}")
        self._model = model

        vocab = lib.llama_model_get_vocab(model)
        self.n_vocab = int(lib.llama_vocab_n_tokens(vocab))
        self._vocab = vocab
        self._eog_cache: dict[int, bool] = {}

        cp = lib.llama_context_default_params()
        cp.n_ctx = N_CTX
        cp.n_batch = N_BATCH
        cp.n_ubatch = N_UBATCH
        cp.n_seq_max = MAX_SEQ
        # Pinned to one thread: the grader refuses a candidate that changes
        # this, because more cores buy wall clock without computing better.
        # SPEC_THREADS is what pins it; the grader sets it to 1 for both roles.
        self.threads = int(os.environ.get("SPEC_THREADS", "1"))
        cp.n_threads = self.threads
        cp.n_threads_batch = self.threads
        self._ctx = lib.llama_init_from_model(model, cp)
        if not self._ctx:
            raise RuntimeError("llama_init_from_model failed")

    def _is_eog(self, token: int) -> bool:
        v = self._eog_cache.get(token)
        if v is None:
            v = bool(self._lib.lib.llama_vocab_is_eog(self._vocab, token))
            self._eog_cache[token] = v
        return v

    # -- run state -------------------------------------------------------------

    def _reset(self) -> None:
        """Drop every sequence's K/V cache, ready for a fresh batch."""
        self._lib.lib.llama_memory_clear(self._lib.lib.llama_get_memory(self._ctx), True)

    def _decode(self, tokens: np.ndarray, positions: np.ndarray,
                seq_ids: list[int], want_logits: np.ndarray) -> int:
        n = len(tokens)
        batch = self._lib.lib.llama_batch_init(n, 0, SEQ_PER_TOKEN)
        try:
            bindings.fill_batch(batch, tokens, positions, seq_ids, want_logits,
                                SEQ_PER_TOKEN)
            return int(self._lib.lib.llama_decode(self._ctx, batch))
        finally:
            self._lib.lib.llama_batch_free(batch)

    def _logits_row(self, output_idx: int) -> np.ndarray:
        """The ``output_idx``-th logit row of the last decode.

        ``llama_get_logits`` returns the dense buffer of every token that asked
        for logits in the last batch, contiguous and in the order those tokens
        appeared in the batch. Our batches always mark the last ``n`` alive
        tokens (prefill) or the single freshly-sampled token per alive sequence
        (decode), so output ordinal ``j`` is exactly the ``j``-th alive sequence,
        and row ``j`` sits at byte offset ``j * n_vocab * sizeof(float)``.
        """
        ptr = C.cast(self._lib.lib.llama_get_logits(self._ctx), C.c_void_p).value
        base = ptr + output_idx * self.n_vocab * 4
        return np.ctypeslib.as_array(C.cast(base, C.POINTER(C.c_float)),
                                     shape=(self.n_vocab,)).copy()

    # -- public interface ------------------------------------------------------

    def generate(self, prompts: list[list[int]], max_new_tokens: int,
                 sampling=None) -> list[list[int]]:
        return self._generate_impl(prompts, max_new_tokens, sampling, topk=0)

    def generate_logits(self, prompts: list[list[int]], max_new_tokens: int, topk: int,
                        sampling=None) -> list:
        return self._generate_impl(prompts, max_new_tokens, sampling, topk=topk)

    def _generate_impl(self, prompts, max_new_tokens, sampling, topk=0):
        params = SamplingParams.coerce(sampling)
        assert params.temperature == 0.0, "only greedy sampling is declared"

        b = len(prompts)
        lens = [len(p) for p in prompts]
        out: list[list[int]] = [[] for _ in range(b)]
        logits_out: list[list] = [[] for _ in range(b)]
        done = [False] * b

        self._reset()

        # Prefill: one decode over all prompt tokens, per-sequence positions,
        # logits requested only for each sequence's last token (so exactly one
        # logit row per sequence comes out, in sequence order).
        p_tok: list[int] = []
        p_pos: list[int] = []
        p_seq: list[int] = []
        p_lg: list[int] = []
        for i, p in enumerate(prompts):
            L = lens[i]
            for j, t in enumerate(p):
                p_tok.append(int(t))
                p_pos.append(j)
                p_seq.append(i)
                p_lg.append(1 if j == L - 1 else 0)
        if p_tok:
            r = self._decode(np.array(p_tok, np.int32), np.array(p_pos, np.int32),
                             p_seq, np.array(p_lg, np.int8))
            if r != 0:
                raise RuntimeError(f"prefill decode failed ({r})")

        # Decode all b sequences every step — finished ones include their last
        # token but their row is computed and ignored — so the batch membership
        # and the logit-row -> sequence mapping are constant. That is the same
        # choice as the PyTorch sibling: K/V caches never compact, and a row
        # index always means the same sequence.
        for step in range(max_new_tokens):
            rows = [self._logits_row(j) for j in range(b)]
            toks: list[int] = []
            for i in range(b):
                if not done[i]:
                    t = int(np.argmax(rows[i]))
                    out[i].append(t)
                    if topk:
                        logits_out[i].append(_topk_rows(rows[i], topk))
                    if not params.ignore_eos and self._is_eog(t):
                        done[i] = True
                else:
                    # A finished request re-decodes its last token; its row is
                    # ignored. 0 is always a valid token id in the vocab range.
                    t = out[i][-1] if out[i] else 0
                toks.append(t)
            if all(done):
                break
            positions = np.array([lens[i] + step for i in range(b)], np.int32)
            r = self._decode(np.array(toks, np.int32), positions, list(range(b)),
                             np.ones(b, np.int8))
            if r != 0:
                raise RuntimeError(f"decode step {step} failed ({r})")

        return logits_out if topk else out