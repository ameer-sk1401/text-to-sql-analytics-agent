#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agent.service import build_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the Text-to-SQL agent a question.")
    parser.add_argument("question")
    parser.add_argument("--max-retries", type=int, default=None)
    args = parser.parse_args()
    agent = build_agent()
    print(json.dumps(agent.ask(args.question, max_retries=args.max_retries), indent=2))


if __name__ == "__main__":
    main()
