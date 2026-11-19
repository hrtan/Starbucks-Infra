"""Fuzz the census fast path against the general reader on synthetic GGUFs.

Builds files that exercise every GGUFValueType the format defines — including
the ones the Qwen artifact never contains (nested arrays, empty arrays, bool,
every int/float width) — and asserts the header walk's triples, the fast-path
arm of GgufTensorCensus and the GGUFReader arm all agree, or that the walk
refuses and the general path answers alone.

    python3 census_fuzz.py
"""
import os
import struct
import sys
import tempfile
from pathlib import Path

from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFValueType as V

from engine.llm import GgufTensorCensus, _gguf_walk_tensor_info

U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 = (
    V.UINT8, V.INT8, V.UINT16, V.INT16, V.UINT32, V.INT32, V.FLOAT32,
    V.BOOL, V.STRING, V.ARRAY, V.UINT64, V.INT64, V.FLOAT64)

_SCALARS = {U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i",
            F32: "<f", U64: "<Q", I64: "<q", F64: "<d"}


def s(v):
    b = v.encode("utf-8") if isinstance(v, str) else v
    return struct.pack("<Q", len(b)) + b


def val(t, v):
    if t == ARR:
        itype, items = v
        out = struct.pack("<I", itype) + struct.pack("<Q", len(items))
        for it in items:
            out += val(itype, it)
        return out
    if t in _SCALARS:
        return struct.pack(_SCALARS[t], v)
    if t == BOOL:
        return struct.pack("<B", 1 if v else 0)
    if t == STR:
        return s(v)
    raise AssertionError(t)


def build(path, kvs, tensors, alignment=32):
    body = b"".join(s(k) + struct.pack("<I", t) + val(t, v) for k, t, v in kvs)
    head = b"GGUF" + struct.pack("<I", 3)
    head += struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(kvs))
    data, recs = bytearray(), b""
    for name, dtype, dims in tensors:
        n_elems = 1
        for d in dims:
            n_elems *= d
        bs, ts = GGML_QUANT_SIZES[dtype]
        off = len(data)
        data += bytes(n_elems * ts // bs + 8)
        recs += s(name) + struct.pack("<I", len(dims))
        recs += struct.pack(f"<{len(dims)}Q", *dims)
        recs += struct.pack("<I", int(dtype)) + struct.pack("<Q", off)
    meta = head + body + recs
    path.write_bytes(meta + bytes((-len(meta)) % alignment) + bytes(data))


def _read_census(path, walk):
    os.environ["SPEC_CENSUS_WALK"] = "1" if walk else "0"
    try:
        return [(p.name, p.dtype, p.numel())
                for _n, p in GgufTensorCensus(path).named_parameters()]
    except Exception as e:
        return f"raised {type(e).__name__}"
    finally:
        del os.environ["SPEC_CENSUS_WALK"]


def triples(path):
    """(what the bare walk says, what the fast arm says, what the general arm says)"""
    return (_gguf_walk_tensor_info(path),
            _read_census(path, True), _read_census(path, False))


KVS = {
    "scalars": [("a.uint8", U8, 255), ("a.int8", I8, -128),
                ("a.uint16", U16, 65535), ("a.int16", I16, -32768),
                ("a.uint32", U32, 4294967295), ("a.int32", I32, -2147483648),
                ("a.uint64", U64, 2**63), ("a.int64", I64, -2**62),
                ("a.float32", F32, 1.5), ("a.float64", F64, -2.25),
                ("a.bool", BOOL, True), ("a.str", STR, "hello")],
    "arrays": [("b.u32s", ARR, (U32, [1, 2, 3])),
               ("b.empty", ARR, (U32, [])),
               ("b.strs", ARR, (STR, ["", "a", "bb", "c" * 300])),
               ("b.bools", ARR, (BOOL, [True, False, True])),
               ("b.f64s", ARR, (F64, [1.0, 2.0]))],
    "nested": [("c.nest_u32", ARR, (ARR, [(U32, [1, 2]), (U32, []), (U32, [3])])),
                ("c.nest_str", ARR, (ARR, [(STR, ["x", "yy"]), (STR, [])])),
                ("c.deep", ARR, (ARR, [(STR, ["q"] * 40),
                                       (ARR, [(U8, [1, 2, 3])])]))],
    "empty_kv": [],
    "many_kv": [(f"k.{i}", ARR, (STR, [f"tok_{i}_{j}" for j in range(50)]))
                for i in range(200)],
}

TENSORS = {
    "f16": [("blk.0.w", GGMLQuantizationType.F16, (896, 4864)),
            ("token_embd.weight", GGMLQuantizationType.F16, (896, 151936))],
    "mixed": [("n.f32", GGMLQuantizationType.F32, (128,)),
              ("n.f16", GGMLQuantizationType.F16, (128, 4)),
              ("n.bf16", GGMLQuantizationType.BF16, (64, 2)),
              ("n.q4_0", GGMLQuantizationType.Q4_0, (256, 8)),
              ("n.q8_0", GGMLQuantizationType.Q8_0, (512,)),
              ("n.i32", GGMLQuantizationType.I32, (7, 3, 2)),
              ("n.one", GGMLQuantizationType.F32, (1,))],
    "single": [("only", GGMLQuantizationType.F16, (4,))],
}


_TYPE_NAMES = {int(e): e.name for e in GGMLQuantizationType}


def expected(tensors):
    return [(n, _TYPE_NAMES[int(d)], _prod(dm)) for n, d, dm in tensors]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="census_fuzz_"))
    bad = 0
    for cname, kvs in KVS.items():
        for tname, tensors in TENSORS.items():
            p = tmp / f"{cname}__{tname}.gguf"
            build(p, kvs, tensors)
            walk, fast, gen = triples(p)
            want = expected(tensors)
            ok = walk == gen == fast == want
            if not ok:
                bad += 1
                print(f"MISMATCH {cname}/{tname}\n  walk={walk}\n  gen ={gen}\n  want={want}")
            else:
                print(f"ok {cname}/{tname}: {len(fast)} tensors, all arms agree")

    # refused inputs: v2, byte-swapped version, a truncated record stream
    for name in ("v2", "swapped", "truncated"):
        p = tmp / f"{name}.gguf"
        build(p, KVS["scalars"], TENSORS["single"])
        raw = bytearray(p.read_bytes())
        if name == "v2":
            struct.pack_into("<I", raw, 4, 2)
        elif name == "swapped":
            struct.pack_into(">I", raw, 4, 3)
        else:
            # cut the record stream mid-kv: the walker cannot size it, and the
            # general reader raises -- the census must report the same thing
            # either way, so the fallback has to be what runs.
            del raw[100:]
        p.write_bytes(bytes(raw))
        walk, fast, gen = triples(p)
        refused = walk is None
        # the census must still produce exactly what the general path produces
        agree = fast == gen
        print(f"{name}: walk refused={refused} census==general={agree}")
        if not (refused and agree):
            bad += 1
    return 1 if bad else 0


def _prod(dims):
    n = 1
    for d in dims:
        n *= d
    return n


if __name__ == "__main__":
    sys.exit(main())
