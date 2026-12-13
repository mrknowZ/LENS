"""Run one Codex query from the IPA root. Example: python ask.py --dry-run "debug training"."""

import argparse
from pathlib import Path
import re
import subprocess


MODELS = {"luna": "gpt-6-luna", "sol": "gpt-6.2-sol", "astra": "gpt-6.3-astra"}


def route(query):
    if re.search(r"\b(debug|implement|refactor|diagnose|retrain|ablation|bootstrap|statistical analysis|code review)\b", query, re.I):
        return "sol"
    return "luna"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--tier", choices=MODELS, help="Override automatic routing")
    parser.add_argument("--dry-run", action="store_true", help="Show model without sending a query")
    args = parser.parse_args()
    if not args.query.strip():
        parser.error("A query is required")
    model = MODELS[args.tier or route(args.query)]
    print(f"Model: {model}", flush=True)
    if args.dry_run:
        return 0
    return subprocess.run(
        ["codex", "exec", "--model", model, "-c", 'model_reasoning_effort="low"', "-"],
        cwd=Path(__file__).resolve().parent,
        input=args.query.encode("utf-8"),
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
