#!/usr/bin/env python3
from __future__ import annotations

import runpy
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TARGET_SCRIPT = PROJECT_ROOT / "rare_cases" / "scripts" / "run_rare_cases_agent_pipeline.py"


if __name__ == "__main__":
    sys.argv[0] = str(TARGET_SCRIPT)
    runpy.run_path(str(TARGET_SCRIPT), run_name="__main__")
