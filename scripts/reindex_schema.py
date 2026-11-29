#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.schema.vector_store import build_schema_index


def main() -> None:
    settings = Settings.from_env()
    index = build_schema_index(settings)
    count = index.reindex()
    print(f"Indexed {count} schema tables with {type(index).__name__}")


if __name__ == "__main__":
    main()
