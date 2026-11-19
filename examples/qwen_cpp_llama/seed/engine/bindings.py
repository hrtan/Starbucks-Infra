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
        lib.llama_free.argtypes = [P]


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