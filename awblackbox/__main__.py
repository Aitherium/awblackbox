"""Allow running `python3 -m awblackbox` directly."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
