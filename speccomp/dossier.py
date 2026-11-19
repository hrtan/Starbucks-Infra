"""What the device can do, as distinct from what it was measured doing.

The probe in ``target.py`` answers "how fast" — bandwidth, GEMM rate, launch
cost. It cannot answer "by what mechanism": no measurement reveals that this
architecture has an asynchronous bulk-copy engine, what alignment it demands,
which swizzle modes it supports, or that a thread-block cluster can share
memory. That knowledge lives in documentation, and a search that has only
measurements can see it is at 43% of bandwidth without being able to name the
instruction that would fix it.

So a run may research its own target once and cache the result. Two rules keep
this from becoming a channel for confident nonsense:

1. **Provenance travels with every claim.** ``measured`` came from this
   machine, ``documented`` came from a search, ``inferred`` is neither. The
   rendered block says which, every time.
2. **Anything that overlaps the probe is cross-checked.** A documented L2 size
   or SM count is compared against what was measured here; agreement is stated,
   disagreement is stated louder. A source that gets a checkable fact wrong is
   not trusted on the uncheckable ones, and the block says so.

The dossier is cached per device identity, so the cost is paid once per
machine rather than once per generation, and the file can be read by a human
who wants to know what the system believes about the hardware.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROMPT = """You are researching one GPU so that a compiler can exploit it. The
target is:

{target}

Use web search. Prefer vendor documentation and the CUDA programming guide for
this architecture over blog posts, and say when you could not find something
rather than filling the gap.

Report ONLY mechanisms that bear on a MEMORY-BOUND decode step in float32:
moving weights from HBM to the SMs as fast as the device allows, with the
arithmetic left exactly as it is. Specifically worth covering, if they exist
on this architecture:

- asynchronous / bulk copy engines: the instruction or API, the alignment and
  size constraints, how many transfers can be in flight, and what the data
  must look like in memory for a transfer to be issued as one block
- shared-memory swizzle or layout modes, and the access pattern each is for
- thread-block clusters and distributed shared memory: size, scope, what they
  let one block read from another
- the L2 / shared-memory hierarchy: capacities, and any residency or
  persistence control the programmer has
- anything that changes how many memory requests one SM can keep outstanding

For each fact emit one JSON object per line, no prose, no code fences:

{{"claim": "one sentence, specific and checkable",
  "kind": "mechanism|capacity|constraint|pitfall",
  "actionable": "what a kernel author would do differently because of it",
  "source": "where this came from",
  "confidence": "high|medium|low"}}

Facts a programmer cannot act on are not wanted. Neither is anything you are
guessing: omit it, or mark confidence low and say so in the claim.
"""

# Claims mentioning one of these are compared against the probe. Patterns are
# written for either word order ("129 MB of L2" and "L2 is 129 MB"), because a
# checkable fact that the regex misses is silently treated as uncheckable.
NUM = r"(\d+(?:\.\d+)?)"
CHECKABLE: dict[str, tuple[tuple[str, ...], float]] = {
    "sm_count": ((rf"{NUM}\s*(?:SMs?\b|streaming multiprocessors)",
                  rf"(?:SMs?|streaming multiprocessors)[^.]{{0,20}}?{NUM}"), 0.02),
    "l2_cache_mb": ((rf"{NUM}\s*MB[^.]{{0,20}}?L2", rf"L2[^.]{{0,20}}?{NUM}\s*MB"), 0.10),
    "device_memory_gb": ((rf"{NUM}\s*GB[^.]{{0,20}}?(?:HBM|memory)",
                          rf"(?:HBM|memory)[^.]{{0,20}}?{NUM}\s*GB"), 0.10),
}


@dataclass
class Fact:
    claim: str
    kind: str = "mechanism"
    actionable: str = ""
    source: str = ""
    confidence: str = "medium"
    provenance: str = "documented"
    cross_check: str = ""          # "" when nothing in the claim was checkable


@dataclass
class Dossier:
    device: str
    compute_capability: str = ""
    facts: list[Fact] = field(default_factory=list)
    disagreements: int = 0

    def to_dict(self) -> dict:
        return {"device": self.device, "compute_capability": self.compute_capability,
                "disagreements": self.disagreements,
                "facts": [asdict(f) for f in self.facts]}

    @classmethod
    def from_dict(cls, d: dict) -> Dossier:
        return cls(device=d.get("device", ""), compute_capability=d.get("compute_capability", ""),
                   disagreements=int(d.get("disagreements", 0)),
                   facts=[Fact(**f) for f in d.get("facts", [])])

    def render(self, limit: int = 12) -> str:
        if not self.facts:
            return ""
        head = (f"DEVICE MECHANISMS ({self.device}) — researched from documentation, NOT measured "
                "here. Every line is a lead to verify, not a result.")
        if self.disagreements:
            head += (f"\n  WARNING: {self.disagreements} researched fact(s) contradict this "
                     "machine's own probe. Treat the rest of this block as unreliable.")
        rows = []
        for f in self.facts[:limit]:
            rows.append(f"  [{f.kind}/{f.confidence}] {f.claim}")
            if f.actionable:
                rows.append(f"      do: {f.actionable}")
            if f.cross_check:
                rows.append(f"      cross-check vs probe: {f.cross_check}")
        return head + "\n" + "\n".join(rows)


def cross_check(fact: Fact, target) -> Fact:
    """Compare any checkable number in the claim against the measured probe."""
    for attr, (patterns, tol) in CHECKABLE.items():
        measured = getattr(target, attr, None)
        if measured in (None, 0):
            continue
        m = next((x for x in (re.search(p, fact.claim, re.IGNORECASE) for p in patterns) if x), None)
        if not m:
            continue
        said = float(m.group(1))
        agree = abs(said - float(measured)) <= tol * float(measured)
        fact.cross_check = (f"{'agrees' if agree else 'DISAGREES'} — claim says {said:g}, "
                            f"this machine measures {measured:g}")
        if not agree:
            fact.confidence = "low"
        break
    return fact


def parse(text: str, target) -> tuple[list[Fact], int]:
    facts, bad = [], 0
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not d.get("claim"):
            continue
        f = cross_check(Fact(
            claim=str(d["claim"])[:300], kind=str(d.get("kind", "mechanism")),
            actionable=str(d.get("actionable", ""))[:220], source=str(d.get("source", ""))[:120],
            confidence=str(d.get("confidence", "medium")),
        ), target)
        if "DISAGREES" in f.cross_check:
            bad += 1
        facts.append(f)
    # A source that is wrong about something checkable goes last.
    facts.sort(key=lambda f: ("DISAGREES" in f.cross_check,
                              {"high": 0, "medium": 1, "low": 2}.get(f.confidence, 1)))
    return facts, bad


def cache_key(target) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-",
                  f"{target.device}-{target.compute_capability}").strip("-").lower()


# Researching a device means many web searches, and it is paid once per
# machine and then cached, so it gets far more room than a per-generation call.
RESEARCH_TIMEOUT_S = 2400


def build(target, run_claude=None, cache_dir: str | Path = "", model: str = "",
          effort: str = "", timeout: int = RESEARCH_TIMEOUT_S) -> Dossier:
    """Load this device's dossier, researching it once if not already cached."""
    path = Path(cache_dir) / f"dossier-{cache_key(target)}.json" if cache_dir else None
    if path and path.exists():
        try:
            return Dossier.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            pass
    if run_claude is None:
        return Dossier(device=target.device, compute_capability=target.compute_capability or "")
    try:
        out = run_claude(PROMPT.format(target=target.render()), cwd=Path.cwd(),
                         model=model, timeout=timeout)
    except Exception:
        return Dossier(device=target.device, compute_capability=target.compute_capability or "")
    facts, bad = parse(out, target)
    d = Dossier(device=target.device, compute_capability=target.compute_capability or "",
                facts=facts, disagreements=bad)
    if path and facts:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(d.to_dict(), indent=2), encoding="utf-8")
    return d
