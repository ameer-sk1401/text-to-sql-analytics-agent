#!/usr/bin/env python3
"""Compare eval accuracy and estimated cost across two eval reports."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))["summary"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    args = parser.parse_args()
    baseline = load(args.baseline)
    candidate = load(args.candidate)
    cost_ratio = (
        baseline["average_cost_usd"] / candidate["average_cost_usd"]
        if candidate["average_cost_usd"]
        else 0.0
    )
    print(
        json.dumps(
            {
                "baseline_accuracy": baseline["execution_accuracy"],
                "candidate_accuracy": candidate["execution_accuracy"],
                "accuracy_delta": candidate["execution_accuracy"] - baseline["execution_accuracy"],
                "baseline_average_cost_usd": baseline["average_cost_usd"],
                "candidate_average_cost_usd": candidate["average_cost_usd"],
                "candidate_cost_reduction_x": cost_ratio,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
