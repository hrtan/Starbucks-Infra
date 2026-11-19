# SETUP — Base environment for the evolution framework (written for an agent harness)

> **Scope**: this file covers only what the **framework itself** (`simpleevolve`
> orchestrator, `speccomp` driver, `bayes` engine) needs to run. The per-case
> environments under `examples/` (torch / CUDA / vLLM / MNN / GPU, …) are
> **out of scope** — see each example's README and the pitfalls table in
> `SPECCOMP.md`.
>
> **Assumed reader**: you are an agent with shell access. Every step is
> «command → verify → what to do on failure»; execute them in order, no human
> confirmation needed.

---

## 0. Overview: what you need

| dependency | why | verify |
|---|---|---|
| Python ≥ 3.11 | the framework (uses 3.11 features such as `datetime.UTC`) | `python3 --version` |
| git | worktrees, commits, lineage (the framework writes its own `user.name`/`user.email`, so **no global git identity is required** on the host) | `git --version` |
| [uv](https://astral.sh/uv) | venvs, locked dependency install, the grader venv (`uv pip install -e ./grader`) | `uv --version` |
| Claude Code CLI | every agent is one headless `claude -p` invocation | `claude --version` |

Python dependencies (pinned by `pyproject.toml` + `uv.lock`): `pyyaml`,
`numpy`, `scikit-learn`; the dev group adds `pytest`, `ruff`. Optional
`matplotlib`, used only by `run_system_opt.py --plot`.

---

## 1. Install uv (if missing)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh    # or: pipx install uv / pip install uv
uv --version
```

## 2. Install the framework dependencies

From the repository root (the directory this file lives in):

```bash
uv sync --group dev
```

Verify (should pass; pure Python, no GPU/network/model calls, ~10 seconds):

```bash
uv run pytest tests/ -v
```

- The tests use `examples/prime_speedup` (pure Python, graded in milliseconds);
  `test_generation.py` replaces `claude` with a script, so a real CLI is
  **not** needed.
- Failure triage: `ModuleNotFoundError` → `uv sync` was not run, or was run in
  the wrong directory; `pytest: command not found` → use `uv run pytest`, not
  bare `pytest`.
- **Mandatory reading when the host already carries a venv**: if the shell
  exports `VIRTUAL_ENV` / `PYTHONPATH` (e.g. `/opt/venv`), `uv run` gets
  polluted by them and you will see errors like
  `ImportError: cannot import name '_console_main'`. Strip them first:
  ```bash
  env -u VIRTUAL_ENV -u PYTHONPATH uv run pytest tests/ -v
  ```
  The same applies to every `uv run` below: prefix with
  `env -u VIRTUAL_ENV -u PYTHONPATH` when needed.

## 3. Install / verify the Claude CLI

The framework spawns (see `simpleevolve/generation.py`):

```
claude -p <prompt> --model <model> --permission-mode auto \
       --output-format stream-json --verbose
```

So it requires:

1. `claude` on PATH;
2. headless mode already usable (onboarding completed);
3. a reachable backend with quota.

Verify (minimal token spend):

```bash
claude -p "reply with the single word: ok" --model <your-model>
```

- With the official Anthropic backend: `claude login` or set
  `ANTHROPIC_API_KEY`, then skip section 4.
- With a self-hosted / third-party gateway: continue to section 4.

## 4. Wiring up a model (self-hosted gateway / third-party model)

The framework reads no environment variables for model configuration; models
are configured through **task.yaml fields**:

| field | role |
|---|---|
| `agents.model` | the model used by the implementation agents and other subprocesses |
| `agents.settings` | path to a Claude settings JSON whose `env` block is injected **only** into the framework's own subprocesses (hypothesis/judge/implement/dossier); your outer shell is untouched |
| `spec.audit.settings` | settings for the auditor, an independent choice (may point at the same file) |

Settings JSON template (replace the placeholders; never commit a real token):

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "https://your-gateway",
    "ANTHROPIC_AUTH_TOKEN": "<token>",
    "ANTHROPIC_MODEL": "<full-model-id>",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "<full-model-id>",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "<full-model-id>",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "<full-model-id>",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "1000000"
  },
  "hasCompletedOnboarding": true
}
```

### Three pitfalls already paid for (do as told)

1. **Write the full model ID in `agents.model`, not the `opus/sonnet/haiku`
   aliases.** The aliases resolve through `ANTHROPIC_DEFAULT_*_MODEL`; if those
   env vars point at a model your key cannot use (e.g. 403), the symptom is
   **every agent failing instantly (`claude failed`), each generation ending
   in ~5 seconds with zero hypotheses** — it looks like the framework is
   broken when in fact the model was unreachable.
2. **Set `CLAUDE_CODE_MAX_CONTEXT_TOKENS` explicitly.** A model ID the CLI
   does not recognise is treated as a default 200k window; a large implement
   prompt then dies at startup (this once killed every plan of an entire
   generation).
3. **The settings `env` block and the DEFAULT_* aliases must be configured as
   a set**: changing only `ANTHROPIC_MODEL` while leaving the three DEFAULT_*
   aliases stale keeps the alias path pointed at the old model.

## 5. Smoke test (spends no tokens)

Verifies the whole infrastructure chain — venv + grader install + grading —
**without calling claude**:

```bash
uv run python run_system_opt.py --check   # builds the run + grades the baseline
```

Or the same via the speccomp driver (`qwen_decode` is a pure-CPU case, when
its dependencies are present):

```bash
uv run python -m speccomp.driver --task examples/qwen_decode/task.yaml \
    --run-dir /tmp/speccomp_check --check
```

Expected: a clean exit with a score for the baseline in the run directory.
Most failures happen in the grader venv's `uv pip install -e ./grader` (look
at the first pip error in the output).

## 6. End-to-end verification (minimal token spend)

Run one generation, two agents, on the pure-Python case:

```bash
uv run simple-evolve start -c examples/system_opt/task.yaml \
    run.generations=1 agents.count=2 agents.model=<full-model-id> \
    agents.settings=/abs/path/your-settings.json
```

Pass criteria (check all three):

- `results/system-opt/<timestamp>/logs/*.gen0.log`: `stream-json` output, no
  `claude failed`;
- attempt JSONs with scores appear under `shared/attempts/`;
- the closing log line says `generation 0 done: 2 graded`.

Stop, resume and inspect commands: the Commands table in `README.md`.

## 7. Optional

- **Isolation (agents cannot read the grading logic)**: set `spec.agent_uid`
  to an unprivileged uid (the machine must have `nobody` available). The
  default is `0` = **off**, deliberately — under a dropped uid the agent may
  be unable to read model checkpoints behind 0700 mounts, and the symptom
  looks like a weaker model. See `ISOLATION.md`.
- **bayes embedding**: no configuration needed. An empty endpoint means the
  deterministic hash-derived mock is used; configure
  `bayes.embedding_endpoint` + `IDEALAB_API_KEY` (or `embedding_api_key`)
  to use a real OpenAI-compatible embeddings service.
- **Curves**: `uv pip install matplotlib`, then `run_system_opt.py --plot`.

## 8. Per-case environments (out of scope here; entry points)

The framework venv above is shared. Each example's **engine** environment is
separate and too large to ship. To rebuild one on a new machine:

- **Generic runbook:** [`examples/ENGINE_ENV.md`](examples/ENGINE_ENV.md) — the
  layered env model, the build process, and the cross-example rules/pitfalls.
- **Per-example spec card:** `examples/<case>/ENV.md` — exact qualified
  versions, hardware gates, pinned lock file, and build/warm/verify commands.
  `h3_video` is the fully worked reference (its `--check` grades ~1.00x).
- Examples whose engine lives in `seed/` (pure-Python / grader-compiled) need
  no engine venv; their README + `grader.setup` in `task.yaml` suffice.

Acceptance gate for any engine env: `driver --check` must grade the stock seed
at ~1.00x before you run evolution.

---

## Minimal execution sequence for an agent harness

```
1. uv sync --group dev                 && uv run pytest tests/ -v
2. claude -p "ok" --model <model>      (or configure a settings.json per section 4)
3. uv run python run_system_opt.py --check
4. the 1-generation × 2-agent system_opt run (section 6) to verify the grading loop
```

All four green ⇒ the environment is ready.
