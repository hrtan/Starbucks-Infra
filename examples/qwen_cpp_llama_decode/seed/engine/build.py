"""Compile the candidate's ``cpp/`` tree into ``libllama.so`` and locate it.

This is the boundary between "engine construction is free to do work" and "the
hot path is timed". llama.cpp is a C++ library; the way a specialising compiler
speeds it up is by editing its source (``cpp/``) so the compiled artifact gets
faster. That compilation happens here, at ``LLMEngine`` construction time,
which the grader explicitly does NOT time: the score is the decode loop only.

Why a shared, mirrored build tree
---------------------------------
Each candidate is a fresh git worktree, so its ``cpp/`` lives at a different
absolute path every time. llma.cpp's CMake build is path-sensitive (``__FILE__``
in log macros, ``-I`` include paths, the generated ``ggml-version.h``), so a
build directory keyed by the checkout would be cold every single candidate.

Instead, this module mirrors the candidate's ``cpp/`` into ONE fixed source
directory and builds there. The path is stable, so:

  * ccache hits across candidates — only the files an agent actually edited get
    recompiled (a handful of seconds) instead of a ~40s cold build;
  * the fixed build keeps working when an agent *deletes* a file (the mirror
    removes it) or edits a CMakeLists glom list.

The correctness gate never reads this directory directly; it only needs the
``libllama.so`` this function returns. Grading is serial, but the implement
agents also run ``bench.py`` concurrently during their own A/B loops, so the
whole mirror+configure+build sequence is guarded by an ``fcntl`` file lock —
inter-process, not the per-process ``threading`` kind.

``lib_dir`` beats this function entirely: the frozen reference engine is built
ahead of the run and never comes here (its ``LlamaLib`` is pointed at the
bundled ``bin/`` directly). Candidates call the default path.
"""

from __future__ import annotations

import fcntl
import os
import shutil
import subprocess
from pathlib import Path

# Must stay in sync with the grader's ``model_cache``, so the candidate build
# and the frozen reference share one ccache. This is a *cache*, not a source of
# truth: the source of truth is the checkout's ``cpp/``, mirrored in below.
_CACHE_ROOT = Path(os.environ.get("SPEC_MODEL_CACHE", "/tmp/speccomp_models"))

# The build/source dirs are keyed, because two callers must not mirror into one
# directory concurrently. The five implement agents each run `bench.py` in their
# own worktree at the same time; keying on the checkout's basename gives each a
# private mirror. The grader sets SPEC_BUILD_KEY="grade" so every scoring build
# lands in one fixed dir and stays warm across the ~100 graded candidates.
_BUILD_KEY = os.environ.get("SPEC_BUILD_KEY") or os.path.basename(os.getcwd().rstrip("/")) or "cand"

_SRC = _CACHE_ROOT / f"llama_src_{_BUILD_KEY}"
_BUILD = _CACHE_ROOT / f"llama_build_{_BUILD_KEY}"
_LOCK_PATH = _CACHE_ROOT / f".llama_build_{_BUILD_KEY}.lock"


def _cpp_dir() -> Path:
    """The vendored llama.cpp source tree the agent edits."""
    here = Path(__file__).resolve().parent.parent     # seed/
    return here / "cpp"


def _mirror(cpp: Path, dst: Path) -> None:
    """Mirror ``cpp`` into ``dst``: add/update changed files, remove the gone.

    A straight copytree would leave stale files behind when an agent deletes a
    source file, and the next cmake/bison pass would then see files the tree no
    longer has. Mirroring keeps ``dst`` an exact image.
    """
    dst.mkdir(parents=True, exist_ok=True)
    # Walk source, copying files (and their parent dirs) with metadata.
    for root, dirs, files in os.walk(cpp):
        rel = Path(root).relative_to(cpp)
        for d in dirs:
            (dst / rel / d).mkdir(parents=True, exist_ok=True)
        for f in files:
            s, t = Path(root) / f, dst / rel / f
            if not t.exists() or s.stat().st_mtime_ns != t.stat().st_mtime_ns \
                    or s.stat().st_size != t.stat().st_size:
                shutil.copy2(s, t)
    # Prune destination entries with no source counterpart.
    _prune(dst, cpp)


def _prune(dst: Path, src: Path) -> None:
    for root, dirs, files in os.walk(dst, topdown=False):
        rel = Path(root).relative_to(dst)
        for f in files:
            if not (src / rel / f).exists():
                (Path(root) / f).unlink()
        for d in dirs:
            if not (src / rel / d).is_dir():
                shutil.rmtree(Path(root) / d, ignore_errors=True)


def build_engine() -> str:
    """Mirror ``engine/cpp`` into the shared build tree, compile, return bin/.

    Configuration is fixed — CPU backend, native arch (the task's device), no
    tools, ``$ORIGIN`` rpath so the .so group loads wherever it is copied.
    """
    cpp = _cpp_dir()
    _SRC.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("CCACHE_DIR", str(_CACHE_ROOT / ".ccache"))

    with open(_LOCK_PATH, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            _mirror(cpp, _SRC)
            # Reconfigure then build: reconfigure is cheap, keeps ccache paths
            # stable, and picks up any CMakeLists change the mirror brought in.
            # cmake --build then recompiles only what the candidate edited.
            subprocess.run(
                ["cmake", "-S", str(_SRC), "-B", str(_BUILD),
                 "-DGGML_NATIVE=ON", "-DCMAKE_BUILD_TYPE=Release",
                 "-DLLAMA_BUILD_COMMON=OFF", "-DLLAMA_BUILD_TESTS=OFF",
                 "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_TOOLS=OFF",
                 "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_BUILD_APP=OFF",
                 "-DCMAKE_BUILD_RPATH=$ORIGIN", "-DCMAKE_INSTALL_RPATH=$ORIGIN"],
                cwd=str(_SRC), env=env, check=True, capture_output=True, text=True)
            subprocess.run(["cmake", "--build", str(_BUILD), "-j", "4"],
                           cwd=str(_SRC), env=env, check=True,
                           capture_output=True, text=True)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
    return str(_BUILD / "bin")