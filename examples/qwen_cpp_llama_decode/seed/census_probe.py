"""Prototype + equality check for the header-only GGUF tensor-info walk.

Compares the new walk's (name, dtype, numel) triples against the tuples the
existing gguf.GGUFReader path produces, and times both in-process.

    python3 -I census_probe.py [path-to-gguf]
"""
import struct
import sys
import time
from pathlib import Path

GGUF_MAGIC = b"GGUF"

# GGMLQuantizationType value -> enum .name, mirrored from gguf.constants so
# the census reports the same dtype strings the GGUFReader path reported.
_TENSOR_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4",
}

# GGUFValueType value -> fixed byte size of one scalar (None: not fixed).
_VALUE_SIZES = {
    0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
    10: 8, 11: 8, 12: 8,
}


def _skip_value(buf, offs, vtype):
    """Return the offset just past a GGUF metadata value of type `vtype`."""
    if vtype == 8:  # STRING
        slen = struct.unpack_from("<Q", buf, offs)[0]
        return offs + 8 + slen
    size = _VALUE_SIZES.get(vtype)
    if size is not None:
        return offs + size
    if vtype == 9:  # ARRAY
        itype = struct.unpack_from("<I", buf, offs)[0]
        alen = struct.unpack_from("<Q", buf, offs + 4)[0]
        if itype == 9:  # nested array: element sizes vary, walk them
            o = offs + 12
            for _ in range(alen):
                o = _skip_value(buf, o, itype)
            return o
        size = _VALUE_SIZES.get(itype)
        if size is not None:  # fixed-width element array: one jump
            return offs + 12 + alen * size
        if itype == 8:  # string array: only the lengths matter
            o = offs + 12
            for _ in range(alen):
                slen = struct.unpack_from("<Q", buf, o)[0]
                o += 8 + slen
            return o
        raise ValueError(f"unhandled array element type {itype}")
    raise ValueError(f"unhandled value type {vtype}")


def walk_tensor_info(path):
    """(name, dtype, numel) per tensor, parsed straight off the file header.

    Raises on anything the walker cannot prove it read correctly; callers
    fall back to the general reader then.
    """
    import mmap
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            if mm[:4] != GGUF_MAGIC:
                raise ValueError("not a GGUF file")
            version = struct.unpack_from("<I", mm, 4)[0]
            if version != 3:
                raise ValueError(f"unsupported GGUF version {version}")
            n_tensors = struct.unpack_from("<Q", mm, 8)[0]
            n_kv = struct.unpack_from("<Q", mm, 16)[0]
            if not (0 < n_tensors < 100000 and 0 <= n_kv < 1000000):
                raise ValueError("implausible tensor/kv counts")
            size = len(mm)
            offs = 24
            for _ in range(n_kv):
                klen = struct.unpack_from("<Q", mm, offs)[0]
                offs += 8 + klen
                vtype = struct.unpack_from("<I", mm, offs)[0]
                offs += 4
                offs = _skip_value(mm, offs, vtype)
                if offs > size:
                    raise ValueError("kv walk ran past EOF")
            out = []
            for _ in range(n_tensors):
                nlen = struct.unpack_from("<Q", mm, offs)[0]
                offs += 8
                name = bytes(mm[offs:offs + nlen]).decode("utf-8")
                offs += nlen
                n_dims = struct.unpack_from("<I", mm, offs)[0]
                offs += 4
                if not (0 < n_dims <= 4):
                    raise ValueError(f"implausible n_dims {n_dims}")
                dims = struct.unpack_from(f"<{n_dims}Q", mm, offs)
                offs += 8 * n_dims
                raw_dtype = struct.unpack_from("<I", mm, offs)[0]
                offs += 4
                offs += 8  # tensor data offset, unused here
                dtype = _TENSOR_TYPE_NAMES.get(raw_dtype)
                if dtype is None:
                    raise ValueError(f"unknown tensor type {raw_dtype}")
                numel = 1
                for d in dims:
                    numel *= int(d)
                out.append((name, dtype, numel))
            return out
        finally:
            mm.close()


def read_with_ggufreader(path):
    from gguf.gguf_reader import GGUFReader
    out = []
    for t in GGUFReader(path).tensors:
        dtype = getattr(t.tensor_type, "name", str(int(t.tensor_type)))
        n = 1
        for d in t.shape:
            n *= d
        out.append((t.name, dtype, int(n)))
    return out


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else
                "/mnt/workspace/tanhaoru_thr/models/Qwen2.5-0.5B/qwen2.5-0.5b-f16.gguf")
    import gc
    gc.collect()
    t0 = time.perf_counter()
    old = read_with_ggufreader(path)
    t1 = time.perf_counter()
    new = walk_tensor_info(path)
    t2 = time.perf_counter()
    print(f"GGUFReader : {t1 - t0:.3f} s  ({len(old)} entries)")
    print(f"header walk: {t2 - t1:.3f} s  ({len(new)} entries)")
    print(f"ratio      : {(t1 - t0) / max(t2 - t1, 1e-9):.1f}x")
    print(f"equal      : {old == new}  (same order: {old == list(new)})")
    if old != new:
        for a, b in zip(old, new):
            if a != b:
                print("first diff:", a, b)
                break
        sys.exit(1)


if __name__ == "__main__":
    main()
