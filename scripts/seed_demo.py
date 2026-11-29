#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.db.seed import create_demo_database


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed the DuckDB demo database.")
    parser.add_argument("--path", default=None, help="DuckDB file path")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    settings = Settings.from_env()
    path = create_demo_database(args.path or settings.duckdb_path, overwrite=args.overwrite)
    print(f"Seeded demo database at {path}")


if __name__ == "__main__":
    main()
