#!/usr/bin/env python3
"""Launch the complete articulated RadInterAct GUI workflow."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    if "--pad-exchange" in sys.argv:
        sys.path.insert(0, str(root / "examples/pad_exchange"))
        from mission import main as run_exchange

        options = [arg for arg in sys.argv[1:] if arg != "--pad-exchange"]
        run_exchange(["--gui", "--output-directory", str(root / "outputs/pad-exchange"), *options])
        raise SystemExit(0)

    from run_gui_validation import main

    arguments = [
        "--interactive",
        "--artifact",
        str(root / "artifacts/app/latest.json"),
        *sys.argv[1:],
    ]
    raise SystemExit(main(arguments))
