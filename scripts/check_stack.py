"""Run every gate in one command: four package suites, the graft, the model.

Why the source trees and not the installed wheels: the 0.2.1 necrograft bug
shipped because the test suite imported ``necrograft`` from ``site-packages``
when run as a file, so it never touched the edited code. Every suite here is
launched with ``PYTHONPATH`` pointing at its own package root, so the thing
being tested is the thing in the repository. The smoke test at the end then
proves the *installed* stack works on a real model, which is the other half.

Usage:
    python scripts/check_stack.py                # everything
    python scripts/check_stack.py --skip-model   # no Qwen weights downloaded
    python scripts/check_stack.py --only qsa     # one suite, by name prefix

Exit code is 0 only if every step passed.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
JERVIS = HERE.parent
GRIMOIRE = JERVIS.parent

# (name, package root relative to GRIMOIRE, test target relative to that root)
SUITES = [
    ("necrograft", "Necrograft", "tests/test_paper_fidelity.py"),
    ("qsa", "Quantum-self-attention", "tests"),
    ("elbalor", "Elbalor-Neuron/necro-neuron", "tests"),
    ("mirror", "MirrorDimension", "tests"),
]

STEPS = []  # (name, ok, seconds, detail)


def run(name, cmd, cwd, env_extra=None, timeout=1800, require_stdout=None):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update(env_extra or {})
    env["PYTHONIOENCODING"] = "utf-8"
    print(f"\n=== {name} ===")
    print("   ", " ".join(str(c) for c in cmd), f"  (cwd={cwd})")
    start = time.time()
    proc = subprocess.run([str(c) for c in cmd], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=timeout)
    elapsed = time.time() - start
    tail = ""
    for stream in (proc.stdout, proc.stderr):
        lines = [ln for ln in (stream or "").splitlines() if ln.strip()]
        if lines:
            tail = lines[-1]
    for line in (proc.stdout or "").splitlines()[-4:]:
        print("   ", line)
    ok = proc.returncode == 0
    note = ""
    # This box's local CUDA install faults from a background thread as the
    # process ends (0xC0000005), *after* the work and its success marker are
    # written. Gating on the marker is the same contract train_jervis.py uses
    # for exit 139: the check must fail on a real failure, not on teardown.
    if not ok and require_stdout and require_stdout in (proc.stdout or ""):
        ok = True
        note = f" (rc={proc.returncode}, teardown crash after success marker)"
        tail = require_stdout
    STEPS.append((name, ok, elapsed, tail[:110]))
    print(f"   -> {'PASS' if ok else 'FAIL'}  ({elapsed:.1f}s){note}")
    if not ok:
        print("   --- stderr tail ---")
        for line in (proc.stderr or "").splitlines()[-15:]:
            print("   ", line)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-model", action="store_true",
                    help="skip the Qwen smoke test (needs the 0.5B weights cached)")
    ap.add_argument("--only", default="",
                    help="run only suites whose name starts with this")
    args = ap.parse_args()

    print("=" * 68)
    print("JERVIS-LITE — full stack check")
    print("=" * 68)

    import elbalor
    import mirror_dimension
    import necrograft
    import qsa

    print("\ninstalled packages (what the smoke test will exercise):")
    for mod in (qsa, elbalor, mirror_dimension, necrograft):
        print(f"  {mod.__name__:16s} {mod.__version__:8s} {mod.__file__}")

    failed = []
    for name, root, target in SUITES:
        if args.only and not name.startswith(args.only):
            continue
        path = GRIMOIRE / root
        if not (path / target).exists():
            STEPS.append((name, False, 0.0, f"missing {path / target}"))
            failed.append(name)
            print(f"\n=== {name} ===\n    SKIP: {path / target} not found")
            continue
        env = {"PYTHONPATH": str(path)}
        if target.endswith(".py"):
            cmd = [sys.executable, target]
        else:
            cmd = [sys.executable, "-m", "pytest", "-q", target]
        if not run(name, cmd, path, env):
            failed.append(name)

    if not args.only:
        # The architecture the notebooks train: 18 behavioural assertions over
        # the installed packages, including "graft trains" and "base frozen".
        if not run("selftest_arch",
                   [sys.executable, "scripts/selftest_arch.py"], JERVIS):
            failed.append("selftest_arch")
        if not run("jervis-tests",
                   [sys.executable, "-m", "pytest", "-q", "tests"], JERVIS):
            failed.append("jervis-tests")

        if args.skip_model:
            print("\n=== smoke (graft stack on Qwen 0.5B) ===\n    skipped: --skip-model")
        elif not run("smoke-graft-dtype",
                     [sys.executable, "scripts/smoke_graft_dtype.py"], JERVIS,
                     timeout=3600,
                     require_stdout="OK: grafted 0.5B runs"):
            failed.append("smoke-graft-dtype")

    print("\n" + "=" * 68)
    for name, ok, elapsed, detail in STEPS:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:22s} {elapsed:6.1f}s  {detail}")
    if args.skip_model and not args.only:
        print("  SKIP  smoke-graft-dtype       0.0s  --skip-model")
    print("=" * 68)
    if failed:
        print(f"FAILED: {', '.join(failed)}")
        return 1
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
