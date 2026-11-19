"""The Plan record and its on-disk store.

A Plan is the unit the Bayesian engine reasons about: a piece of *text* (a
proposed code modification) plus, once evaluated, objectives and, optionally, an
embedding. In infra mode the text is a prose rendering of an ``InfraHypothesis``
(see ``infra_types``), and the plan additionally references the pre-state,
judgment, transition and result objects it is linked to.

The ``id`` has always been a hash of the text. Schema v2 keeps that as the
fallback so old records and ``Plan(text=...)`` callers keep working, but allows a
persistent ``stored_id`` (a pre-state fingerprint + hypothesis digest) to be
pinned at creation time, so a plan stays referenceable even if its rendering is
rewritten.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from simpleevolve.types import PROPOSED


def plan_id(text: str) -> str:
    """A stable id for a plan, from its text. Equal text -> equal id, so the
    store stays idempotent under repeated reads and a child can cite a parent
    by id without the parent having been written yet."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


@dataclass
class Plan:
    text: str
    generation: int = 0
    parent_ids: list[str] = field(default_factory=list)
    embedding: list[float] | None = None
    schema_version: int = 2
    stored_id: str = ""
    hypothesis: dict | None = None
    pre_state_ref: str = ""
    judgment_ref: str = ""
    transition_ref: str = ""
    result_ref: str = ""
    metadata: dict = field(default_factory=dict)
    commit_hash: str = ""
    true_score: float | None = None
    objectives: dict[str, float] = field(default_factory=dict)
    status: str = PROPOSED
    feedback: str = ""

    @property
    def id(self) -> str:
        return self.stored_id or plan_id(self.text)

    @property
    def evaluated(self) -> bool:
        return self.true_score is not None

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "id": self.id,
            "stored_id": self.stored_id,
            "text": self.text,
            "generation": self.generation,
            "parent_ids": self.parent_ids,
            "embedding": self.embedding,
            "hypothesis": self.hypothesis,
            "pre_state_ref": self.pre_state_ref,
            "judgment_ref": self.judgment_ref,
            "transition_ref": self.transition_ref,
            "result_ref": self.result_ref,
            "metadata": self.metadata,
            "commit_hash": self.commit_hash,
            "true_score": self.true_score,
            "objectives": self.objectives,
            "status": self.status,
            "feedback": self.feedback,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Plan:
        # v1 records carried no explicit schema/status; read them as v1 and let
        # `id` fall back to the text hash exactly as before.
        schema_version = int(d.get("schema_version", 1))
        plan = cls(
            text=d["text"],
            generation=d.get("generation", 0),
            parent_ids=d.get("parent_ids", []),
            embedding=d.get("embedding"),
            schema_version=schema_version,
            stored_id=d.get("stored_id", ""),
            hypothesis=d.get("hypothesis"),
            pre_state_ref=d.get("pre_state_ref", ""),
            judgment_ref=d.get("judgment_ref", ""),
            transition_ref=d.get("transition_ref", ""),
            result_ref=d.get("result_ref", ""),
            metadata=d.get("metadata") or {},
            commit_hash=d.get("commit_hash", ""),
            true_score=d.get("true_score"),
            objectives=d.get("objectives") or {},
            status=d.get("status", PROPOSED),
            feedback=d.get("feedback", ""),
        )
        # Lazy migration convenience: a v1 scalar true_score is the single
        # objective under the canonical key, so downstream multi-objective code
        # never has to special-case legacy records.
        if schema_version < 2 and plan.true_score is not None and not plan.objectives:
            plan.objectives = {"score": plan.true_score}
        return plan


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class PlanStore:
    """History population, one JSON file per Plan under ``<dir>/<id>.json``.

    Mirrors ``simpleevolve.store``'s atomic-write discipline for the same
    reader-vs-writer reason: the engine writes while nothing else runs, but the
    store is also read after a crash or between iterations.
    """

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)

    def _path(self, plan: Plan) -> Path:
        return self.directory / f"{plan.id}.json"

    def save(self, plan: Plan) -> Plan:
        _atomic_write(self._path(plan), json.dumps(plan.to_dict(), indent=2))
        return plan

    def get(self, plan_id: str) -> Plan | None:
        path = self.directory / f"{plan_id}.json"
        try:
            return Plan.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError, KeyError):
            return None

    def all(self) -> list[Plan]:
        if not self.directory.is_dir():
            return []
        out = []
        for path in self.directory.glob("*.json"):
            try:
                out.append(Plan.from_dict(json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, json.JSONDecodeError, KeyError):
                continue
        out.sort(key=lambda p: (p.generation, p.id))
        return out

    def evaluated(self) -> list[Plan]:
        """The population the surrogate can fit on: embedding + true score."""
        return [p for p in self.all() if p.evaluated and p.embedding]

    def generation(self, n: int) -> list[Plan]:
        return [p for p in self.all() if p.generation == n]

    def by_commit(self, commit_hash: str) -> Plan | None:
        for p in self.all():
            if p.commit_hash == commit_hash:
                return p
        return None