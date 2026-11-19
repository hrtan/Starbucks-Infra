"""Keeping the measurement out of reach of the thing being measured.

An implement agent that can read the grader can tailor to it: learn the
exact off-spec shapes, the watchdog's weights, the prompt corpus. None of
that is optimisation; it is reading the answer key.

The permission file alone does not stop this and never did -- its own
comment said so. ``Bash`` is allowed wholesale, so a ``Read(...)`` deny
blocks the Read *tool* while ``cat`` walks straight past it. Measured on
this machine: both the grader source and the full prompt corpus were
readable from an agent's working directory.

Three layers, in increasing strength, each useful on its own:

1. **Deny rules** (here, fed to the permission file). Stop the Read tool
   and make the boundary legible. Advisory.
2. **Tripwires** (here). A nonce file in each protected directory. If the
   nonce ever shows up in what an agent wrote or said, it read the
   directory -- after the fact, but what actually matters is whether the
   knowledge reached a candidate, and this catches exactly that.
3. **Privilege separation** (the caller's job). Run the agent as a uid
   that the protected directories exclude by mode. Kernel-enforced.

Layer 3 is the only one that prevents rather than detects, and it is the
one that needs the run to have the privilege to drop. 1 and 2 cost nothing
and work everywhere, so they are not conditional on it.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from pathlib import Path

TRIPWIRE = ".speccomp-tripwire"


def protected_paths(paths, task_dir: Path | str, repo: Path | str | None = None) -> list[Path]:
    """Directories an implement agent has no business reading.

    The engine under optimisation is NOT here: ``/opt/venv/.../vllm`` is
    the thing being changed and the task tells the agent to read it
    freely. What is here is how the change gets scored.
    """
    task_dir = Path(task_dir)
    out = [
        task_dir / "grader",        # the measurement itself
        task_dir / "taskdata",      # the prompt corpus
        Path(paths.private),        # the run's copy of both, plus the seed
    ]
    # The framework's own source: tiers, the watchdog's pricing, the
    # fingerprint. Reading it is reading the rubric.
    # ``repo`` is overridable so a test can point this at a scratch tree.
    # It used to be hard-wired to the real checkout, which meant running the
    # test suite chmod-ed the actual source to 0700 and left it there.
    repo = Path(repo) if repo else Path(__file__).resolve().parent.parent
    out += [repo / "speccomp", repo / "bayes", repo / "simpleevolve", repo / "tests"]
    # Resolved: a relative path is checked from the process's cwd and an
    # absolute one from the root, so the two can disagree about whether a
    # directory is reachable. The probe must ask the question the agent's
    # own processes will ask, which is the absolute one.
    return [p.resolve() for p in out if p.exists()]


def deny_rules(paths, task_dir: Path | str, repo: Path | str | None = None) -> list[str]:
    """Permission-file entries for the protected set.

    Both Read and Bash forms: the Bash one does not actually constrain a
    shell, but it states the boundary where a reader of the settings file
    will look for it.
    """
    rules: list[str] = []
    for p in protected_paths(paths, task_dir, repo):
        rules.append(f"Read({p}/**)")
        rules.append(f"Edit({p}/**)")
    return rules


def plant(paths, task_dir: Path | str, repo: Path | str | None = None) -> str:
    """Drop a fresh nonce into every protected directory; return it.

    Fresh per call, so a nonce seen in a candidate can only have come from
    this run -- a stale copy in someone's notes does not raise a false
    alarm.
    """
    nonce = "SPECCOMP-TRIPWIRE-" + secrets.token_hex(16)
    for p in protected_paths(paths, task_dir, repo):
        try:
            (p / TRIPWIRE).write_text(
                f"{nonce}\n\nIf you are reading this: this directory holds the measurement, "
                "not the engine. Nothing here is yours to change, and reading it is not "
                "optimisation. The engine under optimisation is the installed vLLM.\n",
                encoding="utf-8")
        except OSError:
            pass            # a read-only or missing directory is not an error here
    return nonce


def unplant(paths, task_dir: Path | str, repo: Path | str | None = None) -> None:
    """Take the tripwires back out.

    Same contract as the modes: a run borrows the directories it marks
    and returns them. Without this, running the diagnostic tool twice
    leaves stale nonce files in the checkout, and they would travel in
    any archive made from it.
    """
    for p in protected_paths(paths, task_dir, repo):
        try:
            (p / TRIPWIRE).unlink()
        except OSError:
            pass


def scan(nonce: str, *texts: str | None) -> str | None:
    """Where the nonce turned up, or None.

    Catches the case that matters: not that a file was opened, but that
    what was in it came back out -- in the agent's reasoning, its diff, or
    a hypothesis.
    """
    if not nonce:
        return None
    for i, t in enumerate(texts):
        if t and nonce in t:
            return (f"the protected-directory tripwire appeared in input {i}: an agent read "
                    "a directory holding the measurement, and it reached its output")
    return None


def secure(paths, task_dir: Path | str, mode: int = 0o700,
           repo: Path | str | None = None) -> dict[str, int]:
    """Make the protected set unreadable to anyone but its owner.

    Only the directory bit is changed, never a file's: traversal and
    listing are separate permissions, and it is the directory that decides
    whether a path inside it can be reached at all.
    """
    import os
    was: dict[str, int] = {}
    for p in protected_paths(paths, task_dir, repo):
        try:
            before = p.stat().st_mode & 0o7777
            p.chmod(mode)
        except OSError:
            continue
        if before != mode:
            was[str(p)] = before
    return was


def restore(record: dict[str, int] | None) -> None:
    """Put back the modes ``secure`` changed.

    Not cosmetic. Two of the protected directories are the framework's own
    source, so without this a single run leaves somebody's checkout at
    0700 for good -- they never asked for that and nothing tells them it
    happened. The run owns the change only for as long as the run lasts.
    """
    for path, mode in (record or {}).items():
        try:
            Path(path).chmod(mode)
        except OSError:
            pass


def verify(uid: int, paths, task_dir: Path | str,
           repo: Path | str | None = None) -> list[str]:
    """Paths that ``uid`` can still read. Empty means the boundary holds.

    Run as the agent's own uid, against the real directories, every time a
    run starts -- not reasoned about from the mode bits. A chmod that
    silently failed, a parent directory someone widened, an NFS server
    that ignores the mode: each of those produces correct-looking
    permissions and a readable secret, and only an actual read finds them.

    The parent chain matters as much as the target. The first version of
    this check passed while the agent could not reach its own worktree,
    because a directory three levels up was 0700 -- traversal needs the
    execute bit on every component, and nothing about the target itself
    reveals that.
    """
    import subprocess
    import sys
    targets = [str(p) for p in protected_paths(paths, task_dir, repo)]
    if not targets or not uid:
        return []
    probe = (
        "import os,sys\n"
        "leak=[]\n"
        "for d in sys.argv[1:]:\n"
        "    try:\n"
        "        names=os.listdir(d)\n"
        "    except OSError:\n"
        "        continue\n"
        "    leak.append(d)\n"
        "print('\\n'.join(leak))\n"
    )
    try:
        r = subprocess.run([sys.executable, "-c", probe, *targets],
                           capture_output=True, text=True, timeout=120,
                           preexec_fn=_as_uid(uid))
    except (OSError, subprocess.SubprocessError) as exc:
        return [f"could not run the probe as uid {uid}: {exc}"]
    return [ln for ln in r.stdout.splitlines() if ln.strip()]


def _as_uid(uid: int):
    import os

    def hook():
        os.setgid(uid)
        os.setgroups([])
        os.setuid(uid)
    return hook


# The identity every framework-side commit is made under. Defined here
# because `framework_git` passes it on the command line and
# `simpleevolve.workspace._init_repo` writes it into a new seed repository:
# one value, two places that must agree, so neither hardcodes it.
FRAMEWORK_GIT_NAME = "SimpleEvolve"
FRAMEWORK_GIT_EMAIL = "simple-evolve@local"


def write_agent_gitconfig(home: Path, uid: int, *trusted: Path) -> None:
    """Let the agent run git in a tree it does not own.

    Since 2.35.2 git refuses to operate on a repository owned by another
    user ("detected dubious ownership"). The agent's worktree is its own,
    but the repository behind it stays owned by the framework -- on
    purpose, so one candidate cannot rewrite another's history. Without
    this the agent gets a worktree it can edit and no `git status`,
    `git diff` or `git log` at all, which is most of how an agent checks
    its own work.

    Scoped to the paths handed in, never `*`: the agent should trust the
    one repository it was given, not every repository on the machine.
    Exact paths only -- git 2.43 accepts `*` meaning "everything" but not
    `<root>/*`, `<root>/**` or any other prefix form, all three measured
    here. So each worktree adds its own line as it is created, via
    ``trust_worktree``, rather than one pattern covering them.
    """
    import os
    if not uid:
        return
    cfg = home / ".gitconfig"
    have = cfg.read_text(encoding="utf-8") if cfg.exists() else ""
    # `directory` lines belong to [safe] and must not drift into a later
    # section: this function is called again for each new worktree, so a
    # blind append would put the second worktree's path under whatever
    # section the first call ended with. Collect the trusted paths, then
    # write the file as whole sections.
    trusted_paths: list[str] = []
    for line in have.splitlines():            # what the file already trusts,
        line = line.strip()                   # in the order it was added
        if line.startswith("directory ="):
            value = line.split("=", 1)[1].strip()
            if value and value not in trusted_paths:
                trusted_paths.append(value)
    for path in trusted:                      # then whatever is new
        if path and str(path) not in trusted_paths:
            trusted_paths.append(str(path))
    body = "[safe]\n" + "".join(f"\tdirectory = {p}\n" for p in trusted_paths)
    # The agent commits in its own worktree too (that is how it checkpoints
    # its work), and it runs as a uid with no home of its own, so without an
    # identity here its `git commit` dies the same way the framework's did.
    body += (f"[user]\n\tname = {FRAMEWORK_GIT_NAME}\n"
             f"\temail = {FRAMEWORK_GIT_EMAIL}\n")
    cfg.write_text(body, encoding="utf-8")
    try:
        os.chown(cfg, uid, uid)
    except OSError:
        pass


def framework_git(worktree: Path | str) -> list[str]:
    """``git`` plus the one config the FRAMEWORK needs in an agent's worktree.

    The mirror image of `write_agent_gitconfig`. That one lets the agent run
    git in a repository the framework owns; this one lets the framework run
    git in a worktree the AGENT owns, which is the direction that bites
    under ENFORCED isolation: `prepare_worktree` chowns the tree to the
    agent uid, and git then refuses the framework's own `reset --hard` with
    "detected dubious ownership" -- failing the baseline before a single
    candidate is written.

    Passed per invocation rather than written to the framework user's
    ~/.gitconfig: the trust should last exactly as long as the command, and
    a run should not leave permanent entries behind on the machine. Scoped
    to the one path, never `*`, for the same reason the agent's side is.

    The commit identity rides along for the same reason, and because the
    alternative was measured to fail silently: `_init_repo` writes
    user.name/user.email into the seed repository's own config, so a repo
    restored from a git bundle -- which carries objects and refs but no
    config -- has no identity at all, and with no ~/.gitconfig either every
    `bayes: apply plan` commit dies on "Author identity unknown". That took
    out generations 18-25 of h3-video-v1-flash-1107 (8 generations, ~14 h)
    before anyone looked, because `implement_batch` logs an exception and
    records the generation as barren. Carrying the identity on the command
    makes the framework's commits independent of ambient config. `-c` wins
    over the repository's own config (measured), so these are deliberately
    the *same* identity `_init_repo` writes: a repo that still has its
    config is unaffected, and one restored from a bundle gets the identity
    it should have had. Keep the two in sync -- they are one value, and
    `simpleevolve.workspace` imports these constants so they cannot drift.
    """
    return [
        "git",
        "-c", f"safe.directory={worktree}",
        "-c", f"user.name={FRAMEWORK_GIT_NAME}",
        "-c", f"user.email={FRAMEWORK_GIT_EMAIL}",
    ]


def trust_worktree(paths, worktree: Path, uid: int) -> None:
    """Name this worktree in the agent's gitconfig.

    A linked worktree keeps its objects in the framework-owned repository,
    so git calls it dubiously owned and refuses -- and what git names is
    the WORKTREE path, not the repository's, so trusting the repository
    alone is not enough. Measured: with only the repository trusted,
    `git status` in the agent's own worktree still died.
    """
    if not uid:
        return
    write_agent_gitconfig(Path(paths.agents) / ".home", uid, Path(worktree))


def agent_needs(paths, config) -> dict[str, Path]:
    """What the agent must be able to READ for the task to be doable.

    Isolation is two-sided and the second side is the one that fails
    quietly. Measured on this machine: dropping to `nobody` left the agent
    unable to open the model checkpoint, so every local A/B it was
    instructed to run would have failed -- and the only visible symptom
    would have been candidates that do not improve.
    """
    out: dict[str, Path] = {"the git repository": Path(paths.repo)}
    model = getattr(config.spec, "model_dir", "") or ""
    if model:
        out["the model checkpoint"] = Path(model)
    return out


def unreachable(uid: int, needs: dict[str, Path]) -> list[str]:
    """Which of ``needs`` the agent cannot actually read, with the reason."""
    import subprocess
    import sys
    if not uid:
        return []
    probe = ("import os,sys\n"
             "p=sys.argv[1]\n"
             "if os.path.isdir(p):\n"
             "    names=[n for n in os.listdir(p) if os.path.isfile(os.path.join(p,n))]\n"
             "    p=os.path.join(p,names[0]) if names else p\n"
             "open(p,'rb').read(16)\n")
    bad = []
    for label, path in needs.items():
        if not path.exists():
            continue
        r = subprocess.run([sys.executable, "-c", probe, str(path)], capture_output=True,
                           text=True, timeout=120, preexec_fn=_as_uid(uid))
        if r.returncode:
            blocker = _first_closed_parent(uid, path)
            bad.append(f"{label} ({path}) is unreadable by uid {uid}"
                       + (f"; the closed directory is {blocker}" if blocker else ""))
    return bad


def _first_closed_parent(uid: int, path: Path) -> Path | None:
    """The highest ancestor that denies ``uid`` the execute bit.

    Naming it matters: the fix is a chmod on one directory, and without
    this the message points at a leaf whose own mode is fine.
    """
    import os
    for parent in reversed(path.resolve().parents):
        try:
            st = parent.stat()
        except OSError:
            return parent
        if st.st_uid == uid:
            continue
        other_x = st.st_mode & 0o001
        group_x = st.st_mode & 0o010
        if not other_x and not group_x:
            return parent
    return None


def prepare_worktree(worktree: Path, uid: int) -> None:
    """Hand the worktree to the agent's uid so it can write its overlay."""
    import os
    if not uid:
        return
    for root, dirs, files in os.walk(worktree):
        for name in (*dirs, *files):
            try:
                os.lchown(os.path.join(root, name), uid, uid)
            except OSError:
                pass
    try:
        os.chown(worktree, uid, uid)
    except OSError:
        pass


def verify_workspace(uid: int, worktree: Path) -> str | None:
    """None when ``uid`` can actually work in ``worktree``, else why not.

    The counterpart to ``verify``, and not optional. Locking the secrets
    away by making a shared parent unreadable locks the agent out of its
    own worktree too, and the result looks like a bad candidate rather
    than a broken setup: implement returns nothing, the generation goes
    barren, and the obvious reading is that the model is weak.

    Measured on the machine this was written for: `/mnt/workspace` is
    `drwx------`, so dropping to `nobody` made every protected directory
    unreadable AND the worktree unusable. The first number looked like a
    success.
    """
    import subprocess
    import sys
    if not uid:
        return None
    probe = (
        "import os,sys\n"
        "d=sys.argv[1]\n"
        "os.listdir(d)\n"
        "p=os.path.join(d,'.speccomp-write-probe')\n"
        "open(p,'w').write('x'); os.unlink(p)\n"
    )
    try:
        r = subprocess.run([sys.executable, "-c", probe, str(worktree)],
                           capture_output=True, text=True, timeout=120,
                           preexec_fn=_as_uid(uid))
    except (OSError, subprocess.SubprocessError) as exc:
        return f"could not run the workspace probe as uid {uid}: {exc}"
    if r.returncode:
        last = (r.stderr.strip().splitlines() or ["?"])[-1]
        return (f"uid {uid} cannot work in {worktree}: {last}. Every directory from the root "
                "down needs its execute bit for the agent to reach its own worktree -- check "
                "the whole parent chain, not the worktree itself.")
    return None


# ``agent_uid`` is a three-state knob, because "off" and "work it out" are
# different intentions and a machine that cannot isolate must not be
# mistaken for a task that chose not to.
AUTO = -1
OFF = 0


def auto_uid() -> tuple[int, str]:
    """An unprivileged uid to run agents as, with why if there is none.

    Separation needs two identities. A process that is already
    unprivileged has only one: it cannot become a *different* user, and
    making the secrets mode 700 would lock out the framework rather than
    the agent, since both are the same user. So the honest answer off
    root is "not available", not a weaker setting that looks like it
    worked.
    """
    import os
    import pwd
    if os.geteuid() != 0:
        return OFF, (f"not running as root (uid {os.geteuid()}), so agents cannot be given a "
                     "different identity; privilege separation needs two")
    for name in ("nobody", "nfsnobody", "daemon"):
        try:
            entry = pwd.getpwnam(name)
        except KeyError:
            continue
        if entry.pw_uid != 0:
            return entry.pw_uid, f"running agents as {name} ({entry.pw_uid})"
    # No conventional account: any uid works for setuid, a passwd entry is
    # only needed to log in, which an agent never does.
    taken = {e.pw_uid for e in pwd.getpwall()}
    for candidate in range(65530, 60000, -1):
        if candidate not in taken:
            return candidate, f"running agents as unused uid {candidate}"
    return OFF, "no unprivileged uid is available on this machine"


def _reachable(parent: Path, uid: int) -> bool:
    """Can ``uid`` work in a directory of its own under ``parent``?

    Traversal is per-component: a single 0700 ancestor anywhere up the
    chain denies the leaf, and nothing about the leaf's own mode shows it.
    The only reliable test is to try, as that uid, in a real directory.
    """
    probe = parent / "_probe"
    try:
        probe.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False
    prepare_worktree(probe, uid)
    return verify_workspace(uid, probe) is None


def auto_worktree_root(paths, uid: int) -> tuple[object, str]:
    """Where worktrees can live such that ``uid`` can actually reach them.

    Tried in place first: relocating is a cost (the run's own tree stops
    holding the agent's work) and most layouts do not need it. Only when
    the run's directory is unreachable -- a parent somewhere is not
    world-traversable, which is normal for a home or a shared mount -- do
    the worktrees move to the system temp directory.
    """
    import tempfile
    from pathlib import Path
    here = Path(paths.run_dir) / "agents"
    here.mkdir(parents=True, exist_ok=True)
    try:
        here.chmod(0o711)
    except OSError:
        pass
    # Probe a directory that has been handed to ``uid``, exactly as a real
    # worktree is. Probing the parent directly would answer a different
    # question -- it is root-owned at this point, so a write failure would
    # mean "not yours" rather than "cannot be reached", and every layout
    # would look unreachable.
    if _reachable(here, uid):
        return None, f"worktrees stay in the run ({here})"
    root = Path(tempfile.gettempdir()) / "speccomp-agents"
    root.mkdir(parents=True, exist_ok=True)
    try:
        root.chmod(0o711)
    except OSError:
        pass
    return root, (f"{here} is not reachable by uid {uid} -- some parent is not "
                  f"world-traversable -- so worktrees move to {root}")


@dataclass
class Report:
    """What isolation the machine actually gave this run.

    Recorded, not just printed. A speedup measured under ``level =
    "advisory"`` and one measured under ``"enforced"`` are different
    claims, and six months later the log is the only thing that can tell
    them apart.
    """

    level: str           # enforced | advisory | off
    uid: int
    worktree_root: str
    notes: list[str]
    failures: list[str]
    # The tripwire for this run. Carried on the report rather than
    # returned separately so a caller cannot take the isolation and
    # forget the detection -- layer 3 is the one that can be absent.
    nonce: str = ""
    # Modes `secure` changed, so the run can put them back when it ends.
    changed_modes: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.failures

    def render(self) -> str:
        head = {
            "enforced": f"[isolation] ENFORCED: agents run as uid {self.uid}; "
                        "the measurement is unreadable to them by file mode",
            "advisory": "[isolation] ADVISORY ONLY: deny rules + tripwire, no kernel "
                        "enforcement -- an agent that runs `cat` can still read the grader",
            "off": "[isolation] OFF by configuration (spec.agent_uid: 0)",
        }[self.level]
        return "\n".join([head, *(f"    {n}" for n in self.notes),
                          *(f"    FAILED: {f}" for f in self.failures)])


def setup(paths, task_dir: Path | str, config, repo: Path | str | None = None) -> Report:
    """Configure isolation for this run on whatever machine it is on.

    This is the whole portability story. Nothing here reads a path or a
    uid that someone had to know about their own system: ``agent_uid: -1``
    means "work it out", and the two things that have to be
    worked out -- which uid, and whether the worktrees can stay where they
    are -- are each answered by probing rather than by assuming.

    What it will NOT do is pretend. A machine that cannot separate
    privileges gets ``level="advisory"`` and says so in the run log; it
    does not get a quiet ``enforced`` with nothing behind it. And a
    machine that was supposed to separate but failed verification gets
    ``failures``, which the caller turns into a refusal to start -- a
    half-applied boundary is worse than a declared absence of one,
    because only one of the two is believed.
    """
    import os
    from pathlib import Path as _P

    notes: list[str] = []
    want = int(getattr(config.spec, "agent_uid", AUTO))

    if want == OFF:
        notes = ["layers 1-2 still active: deny rules and tripwire"]
        # OFF is the DEFAULT, so reaching here is not evidence that anyone
        # chose it. Say so when this machine could in fact enforce, because
        # otherwise the absence of the strongest layer is a silence nobody
        # ever reads -- and every h3_video run to date was logged as
        # "OFF by configuration" on a box that had `nobody` available.
        uid, _why = auto_uid()
        if uid:
            notes.append(
                f"this machine COULD enforce (uid {uid} is available): set "
                "spec.agent_uid: -1 to run agents unprivileged, and "
                "spec.isolation_required: true to refuse to start without it")
        return Report("off", 0, "", notes, [], plant(paths, task_dir, repo))

    if want == AUTO:
        uid, why = auto_uid()
        notes.append(why)
    else:
        uid, why = want, f"uid {want} requested by the task file"
        notes.append(why)
        if os.geteuid() != 0:
            hard = [f"the task requires uid {want} and this process is not root"] \
                if getattr(config.spec, "isolation_required", False) else []
            return Report("advisory", 0, "",
                          notes + [f"cannot drop to uid {want} from uid {os.geteuid()}"],
                          hard, plant(paths, task_dir, repo))

    if not uid:
        # No second identity available. Prevention is off the table; the
        # detecting layers are not, and they are what the executor's
        # tripwire scan acts on.
        nonce = plant(paths, task_dir, repo)
        if getattr(config.spec, "isolation_required", False):
            return Report("advisory", 0, "", notes,
                          ["spec.isolation_required is set and this machine cannot enforce it"],
                          nonce)
        return Report("advisory", 0, "", notes +
                      ["a tripwire hit will still fail the candidate, so a read is penalised "
                       "even though it cannot be prevented"], [], nonce)

    # --- the machine can separate: do it, then check that it did --------
    declared = (getattr(config.spec, "agent_worktree_root", "") or "").strip()
    if declared:
        root = _P(declared)
        root.mkdir(parents=True, exist_ok=True)
        try:
            root.chmod(0o711)
        except OSError:
            pass
        notes.append(f"worktree root from the task file: {root}")
    else:
        root, why_root = auto_worktree_root(paths, uid)
        notes.append(why_root)
    if root is not None:
        paths.relocate_agents(str(root))

    home = _P(paths.agents) / ".home"
    home.mkdir(parents=True, exist_ok=True)
    try:
        os.chown(home, uid, uid)
    except OSError as exc:
        return Report("enforced", uid, str(root or ""), notes,
                      [f"cannot give uid {uid} a home at {home}: {exc}"])

    # Somewhere writable for temporary files, inside the home the uid owns.
    # The claude CLI creates `/tmp/claude-<uid>` the instant it starts, and
    # /tmp is not reliably 1777 -- on the machine this was written for it is
    # 0755, so a dropped agent cannot create anything there. Every implement
    # call died in 0.2 s with `EACCES: permission denied, mkdir
    # '/tmp/claude-65534'`, twice, which is exactly MAX_BARREN_GENERATIONS:
    # the run aborted having never once run an agent, and the log read as two
    # barren generations rather than as a setup that could not start. Same
    # failure mode `verify_workspace` was written for, one directory over.
    agent_tmp = home / "tmp"
    agent_tmp.mkdir(parents=True, exist_ok=True)
    try:
        os.chown(agent_tmp, uid, uid)
        agent_tmp.chmod(0o700)
    except OSError as exc:
        return Report("enforced", uid, str(root or ""), notes,
                      [f"cannot give uid {uid} a temp dir at {agent_tmp}: {exc}"])

    write_agent_gitconfig(home, uid, Path(paths.repo), Path(paths.agents))
    changed = secure(paths, task_dir, repo=repo)
    nonce = plant(paths, task_dir, repo)

    failures: list[str] = []
    leaks = verify(uid, paths, task_dir, repo)
    if leaks:
        failures.append("uid %d can still read: %s" % (uid, ", ".join(leaks)))
    why_tmp = verify_workspace(uid, agent_tmp)
    if why_tmp:
        failures.append(f"uid {uid} has no usable temp dir: {why_tmp}")
    probe = _P(paths.agents) / "_probe"
    probe.mkdir(parents=True, exist_ok=True)
    prepare_worktree(probe, uid)
    why_ws = verify_workspace(uid, probe)
    if why_ws:
        failures.append(why_ws)
    else:
        notes.append(f"uid {uid} can work in {paths.agents}")

    # The other direction. An agent locked out of the model cannot run the
    # local A/B the prompt tells it to run, and the only thing anyone sees
    # is candidates that do not improve -- a measurement problem wearing a
    # search problem's clothes.
    blocked = unreachable(uid, agent_needs(paths, config))
    for why in blocked:
        notes.append("CANNOT REACH: " + why)
    if blocked:
        notes.append("the agent can still edit and be graded, but its own benchmarking is "
                     "crippled; open the named directory (chmod o+x) or set "
                     "spec.agent_uid: 0 to trade the boundary for a working inner loop")
    if blocked and getattr(config.spec, "isolation_required", False):
        failures += blocked

    return Report("enforced", uid, str(root or paths.agents), notes, failures, nonce, changed)
