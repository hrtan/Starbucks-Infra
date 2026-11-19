"""ctypes bindings to llama.cpp's shared library.

The hot path of this engine is the C++ inside ``libllama.so``; this module is
the thin (and deliberately boring) bridge between Python callers and that
library. It declares the C structs the llama.cpp C API uses, loads the shared
library, and exposes one helper — ``fill_batch`` — that writes a Python/numpy
side's tokens, positions, sequence ids and logits flags into the arrays that
``llama_batch_init`` allocated.

The struct layouts below must match ``include/llama.h`` exactly; the decoder
is aarch64 Linux, everything little-endian, no packing, plain C layout.
"""

from __future__ import annotations

import ctypes as C
from pathlib import Path

import numpy as np

I32 = C.c_int32
P = C.c_void_p


class llama_model_params(C.Structure):
    _fields_ = [
        ("devices", P), ("tensor_buft_overrides", P),
        ("n_gpu_layers", C.c_int32), ("split_mode", C.c_int32),
        ("load_mode", C.c_int32), ("lazy_mode", C.c_int32),
        ("main_gpu", C.c_int32), ("tensor_split", P),
        ("progress_callback", P), ("progress_callback_user_data", P),
        ("kv_overrides", P),
        ("vocab_only", C.c_bool), ("check_tensors", C.c_bool),
        ("use_extra_bufts", C.c_bool), ("no_host", C.c_bool),
        ("no_alloc", C.c_bool), ("load_mtp", C.c_bool),
    ]


class llama_context_params(C.Structure):
    _fields_ = [
        ("n_ctx", C.c_uint32), ("n_batch", C.c_uint32), ("n_ubatch", C.c_uint32),
        ("n_seq_max", C.c_uint32), ("n_rs_seq", C.c_uint32),
        ("n_outputs_max", C.c_uint32), ("n_outputs_max_per_seq", C.c_uint32),
        ("n_threads", C.c_int32), ("n_threads_batch", C.c_int32),
        ("ctx_type", C.c_int32), ("rope_scaling_type", C.c_int32),
        ("pooling_type", C.c_int32), ("attention_type", C.c_int32),
        ("flash_attn_type", C.c_int32),
        ("rope_freq_base", C.c_float), ("rope_freq_scale", C.c_float),
        ("yarn_ext_factor", C.c_float), ("yarn_attn_factor", C.c_float),
        ("yarn_beta_fast", C.c_float), ("yarn_beta_slow", C.c_float),
        ("yarn_orig_ctx", C.c_uint32), ("defrag_thold", C.c_float),
        ("cb_eval", P), ("cb_eval_user_data", P),
        ("type_k", C.c_int32), ("type_v", C.c_int32),
        ("moe_cache_size", C.c_size_t),
        ("abort_callback", P), ("abort_callback_data", P),
        ("embeddings", C.c_bool), ("offload_kqv", C.c_bool),
        ("no_perf", C.c_bool), ("op_offload", C.c_bool),
        ("swa_full", C.c_bool), ("kv_unified", C.c_bool),
        ("samplers", P), ("n_samplers", C.c_size_t),
        ("ctx_other", P),
    ]


class llama_batch(C.Structure):
    _fields_ = [
        ("n_tokens", C.c_int32),
        ("token", P), ("embd", P), ("pos", P),
        ("n_seq_id", P), ("seq_id", P), ("logits", P),
    ]


class LlamaLib:
    """Loads ``libllama.so`` and declares the C functions the engine calls."""

    def __init__(self, lib_dir: str | Path):
        lib_path = Path(lib_dir) / "libllama.so"
        # RTLD_GLOBAL so ggml's dynamically-registered backends are visible to
        # every library in the group (they dlopen each other by symbol).
        self.lib = C.CDLL(str(lib_path), mode=C.RTLD_GLOBAL)

        lib = self.lib
        lib.llama_model_default_params.restype = llama_model_params
        lib.llama_context_default_params.restype = llama_context_params
        lib.llama_model_load_from_file.restype = P
        lib.llama_model_load_from_file.argtypes = [C.c_char_p, llama_model_params]
        lib.llama_model_free.argtypes = [P]
        lib.llama_init_from_model.restype = P
        lib.llama_init_from_model.argtypes = [P, llama_context_params]
        lib.llama_model_get_vocab.restype = P
        lib.llama_model_get_vocab.argtypes = [P]
        lib.llama_vocab_n_tokens.restype = C.c_int32
        lib.llama_vocab_n_tokens.argtypes = [P]
        lib.llama_vocab_is_eog.restype = C.c_bool
        lib.llama_vocab_is_eog.argtypes = [P, C.c_int32]
        lib.llama_get_memory.restype = P
        lib.llama_get_memory.argtypes = [P]
        lib.llama_memory_clear.argtypes = [P, C.c_bool]
        lib.llama_batch_init.restype = llama_batch
        lib.llama_batch_init.argtypes = [C.c_int32, C.c_int32, C.c_int32]
        lib.llama_batch_free.argtypes = [llama_batch]
        lib.llama_decode.restype = C.c_int32
        lib.llama_decode.argtypes = [P, llama_batch]
        lib.llama_get_logits.restype = C.POINTER(C.c_float)
        lib.llama_get_logits.argtypes = [P]
        lib.llama_get_logits_ith.restype = C.POINTER(C.c_float)
        lib.llama_get_logits_ith.argtypes = [P, C.c_int32]
        # Optional: added by the specialised build, absent in a library that
        # predates it. Probed, never assumed — the engine falls back to reading
        # the logits buffer itself when it is not there.
        self.argmax_rows = None
        try:
            fn = lib.llama_logits_argmax_rows
            fn.restype = C.c_int32
            fn.argtypes = [P, C.c_int32, P]
            self.argmax_rows = fn
        except AttributeError:
            pass
        # Same rule for the fused step: argmax the last decode's rows, move the
        # token shelf, decode the batch and advance its positions, in one call.
        self.decode_step = None
        try:
            fn = lib.llama_decode_greedy_step
            fn.restype = C.c_int32
            fn.argtypes = [P, llama_batch, C.c_int32, P, P, C.c_int32, P, P]
            self.decode_step = fn
        except AttributeError:
            pass
        # Same rule for the reset query [TAG_KV_STATIC]: a library that cannot
        # answer it cannot authorise a metadata-only clear, so the probe's
        # absence is the general path, not an error.
        self.meta_clear_ok = None
        try:
            fn = lib.llama_memory_supports_metadata_only_clear
            fn.restype = C.c_bool
            fn.argtypes = [P]
            self.meta_clear_ok = fn
        except AttributeError:
            pass
        # [TAG_WARM_INIT] and the same rule for the weight-page population: build
        # the page tables over the mmap'd weights so a first forward reads
        # resident pages. A library without the call simply keeps the loader's
        # own behaviour, which is a no-op for the engine, not an error.
        self.populate_weights = None
        try:
            fn = lib.llama_model_populate_weights
            fn.restype = C.c_size_t
            fn.argtypes = [P]
            self.populate_weights = fn
        except AttributeError:
            pass
        # [TAG_WEIGHT_NUMA] same rule for the weight page placement: a library that has the
        # call can move the weight bytes onto the node of the thread that will stream them,
        # and it declines on its own when the census says there is nothing to move. Without
        # the symbol the mapping simply stays the source of the weights, as it was.
        self.place_weights_local = None
        try:
            fn = lib.llama_model_place_weights_local
            fn.restype = C.c_size_t
            fn.argtypes = [P, C.c_double]
            self.place_weights_local = fn
        except AttributeError:
            pass
        # [TAG_WEIGHT_NUMA] and the re-check of where the copy is: the arena's pages are local
        # to the node of the thread that wrote them, and the thread a request arrives on is not
        # necessarily that one. Answering costs a sched_getcpu() and, only when the node turned
        # out to be different, the pointer rewrite that sends the weights back to the mapping.
        self.weights_local_select = None
        try:
            fn = lib.llama_model_weights_local_select
            fn.restype = C.c_int32
            fn.argtypes = [P]
            self.weights_local_select = fn
        except AttributeError:
            pass
        # [TAG_WEIGHT_ARENA_READ] the backtrack away from two homes: ask the loader to read the
        # weights into a single private anonymous arena instead of mapping the file. Same rule as
        # above -- a library without these symbols simply keeps the map-then-copy path, which is
        # what the engine does today, so a missing probe is the general path, not an error. The
        # three are probed as a set: the request (set), the current ask (get), and the answer to
        # trust after a load (model_weights_arena_read).
        self.set_weights_arena_read = None
        self.get_weights_arena_read = None
        self.model_weights_arena_read = None
        try:
            fn = lib.llama_set_weights_arena_read
            fn.restype = None
            fn.argtypes = [C.c_bool]
            self.set_weights_arena_read = fn
            fn = lib.llama_get_weights_arena_read
            fn.restype = C.c_bool
            fn.argtypes = []
            self.get_weights_arena_read = fn
            fn = lib.llama_model_weights_arena_read
            fn.restype = C.c_bool
            fn.argtypes = [P]
            self.model_weights_arena_read = fn
        except AttributeError:
            self.set_weights_arena_read = None
            self.get_weights_arena_read = None
            self.model_weights_arena_read = None
        lib.llama_free.argtypes = [P]


def batch_struct(n_cap: int, seq_cap: int) -> tuple:
    """Build a self-owned ``llama_batch`` with room for ``n_cap`` token rows.

    Same shape as what ``llama_batch_init(n_cap, 0, seq_cap)`` returns, with two
    differences that make it reusable instead of per-call: the memory is owned
    by the returned buffers (the caller must never hand it to
    ``llama_batch_free``), and the ``n_cap`` per-row sequence-id slots are one
    contiguous ``[n_cap, seq_cap]`` matrix rather than ``n_cap`` separate
    mallocs, so the whole matrix can be viewed as a 2-D numpy array.

    Returns ``(batch, buffers, views)``; ``buffers`` must be kept alive by the
    caller for as long as ``batch`` is passed to llama.cpp.
    """
    buf_tok = C.create_string_buffer(4 * n_cap)
    buf_pos = C.create_string_buffer(4 * n_cap)
    buf_nseq = C.create_string_buffer(4 * n_cap)
    buf_logits = C.create_string_buffer(n_cap)
    buf_seq = C.create_string_buffer(4 * n_cap * seq_cap)
    # +1 row: llama_batch_init terminates the pointer table with a NULL entry
    ptr_seq = (P * (n_cap + 1))()

    seq_base = C.addressof(buf_seq)
    for i in range(n_cap):
        ptr_seq[i] = seq_base + i * seq_cap * 4
    ptr_seq[n_cap] = 0

    batch = llama_batch()
    batch.n_tokens = 0
    batch.token = C.addressof(buf_tok)
    batch.embd = 0
    batch.pos = C.addressof(buf_pos)
    batch.n_seq_id = C.addressof(buf_nseq)
    batch.seq_id = C.addressof(ptr_seq)
    batch.logits = C.addressof(buf_logits)

    buffers = (buf_tok, buf_pos, buf_nseq, buf_logits, buf_seq, ptr_seq)
    views = {
        "token": np.frombuffer(buf_tok, dtype=np.int32, count=n_cap),
        "pos": np.frombuffer(buf_pos, dtype=np.int32, count=n_cap),
        "n_seq_id": np.frombuffer(buf_nseq, dtype=np.int32, count=n_cap),
        "logits": np.frombuffer(buf_logits, dtype=np.int8, count=n_cap),
        "seq_id": np.frombuffer(buf_seq, dtype=np.int32,
                                count=n_cap * seq_cap).reshape(n_cap, seq_cap),
    }
    return batch, buffers, views


def fill_batch(batch: llama_batch, tokens: np.ndarray, positions: np.ndarray,
               seq_ids: list[int], want_logits: np.ndarray, seq_capacity: int = 16) -> None:
    """Write caller data into the arrays ``llama_batch_init`` allocated.

    ``llama_batch_free`` frees the buffers ``llama_batch_init`` allocated, so the
    pointers must never be replaced with numpy-owned memory — each entry is
    written in place. ``positions`` is mandatory: for each new sequence it must
    run 0,1,2,... (llama.cpp checks contiguity against the KV cache).
    """
    n = len(tokens)
    tok = np.ctypeslib.as_array(C.cast(batch.token, C.POINTER(I32)), shape=(n,))
    pos = np.ctypeslib.as_array(C.cast(batch.pos, C.POINTER(I32)), shape=(n,))
    nseq = np.ctypeslib.as_array(C.cast(batch.n_seq_id, C.POINTER(I32)), shape=(n,))
    lg = np.ctypeslib.as_array(C.cast(batch.logits, C.POINTER(C.c_int8)), shape=(n,))
    seqp = C.cast(batch.seq_id, C.POINTER(C.c_void_p))
    for i in range(n):
        tok[i] = tokens[i]
        pos[i] = positions[i]
        nseq[i] = 1
        lg[i] = want_logits[i]
        si = np.ctypeslib.as_array(C.cast(seqp[i], C.POINTER(I32)), shape=(seq_capacity,))
        si[0] = seq_ids[i]
    batch.n_tokens = n