"""One-command eval runner: writes JSON + Markdown reports into evals/reports/."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVALS = ROOT / "evals"
REPORTS = EVALS / "reports"

SUITES = {
    "offline": ["-m", "offline"],
    "smoke": ["-m", "smoke"],
    "all": ["-m", "not live_llm and not integration and not load"],
    "live": ["-m", "live_llm"],
    "operational": ["operational", "-m", "live_llm"],
    "pipeline": ["pipeline", "-m", "live_llm"],
    "compare": ["-m", "comparison"],
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CRAG evals and persist reports")
    parser.add_argument("--suite", choices=sorted(SUITES), default="all")
    parser.add_argument("--name", default=None, help="report name (default: <suite>-evals)")
    parser.add_argument("--maxfail", type=int, default=None)
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER, help="extra args passed to pytest")
    args = parser.parse_args()

    name = args.name or f"{args.suite}-evals"
    env = os.environ.copy()
    env["EVAL_REPORT_NAME"] = name
    pythonpath = env.get("PYTHONPATH", "")
    parts = [str(ROOT), str(ROOT / "backend")]
    if pythonpath:
        parts.append(pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(parts)

    cmd = [sys.executable, "-m", "pytest", str(EVALS), *SUITES[args.suite]]
    if args.maxfail is not None:
        cmd += ["--maxfail", str(args.maxfail)]
    extra = list(args.pytest_args)
    if extra and extra[0] == "--":
        extra = extra[1:]
    cmd += extra

    REPORTS.mkdir(parents=True, exist_ok=True)
    print(f"Running {name}: {' '.join(cmd)}")
    rc = subprocess.call(cmd, cwd=str(ROOT), env=env)
    print(f"Reports directory: {REPORTS}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
