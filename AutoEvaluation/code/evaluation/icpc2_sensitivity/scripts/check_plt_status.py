#!/usr/bin/env python3
"""Report progress for the background ICPC-2 PLT run."""

from __future__ import annotations

import csv
import json
import os
import socket
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def process_running(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
        return True
    except (OSError, PermissionError):
        return False


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    run_dir = root / "outputs/plt_icpc2/primary"
    summary_path = run_dir / "run_summary.json"
    predictions_path = run_dir / "predictions.csv"
    pid_path = root / "outputs/plt_icpc2/nohup.pid"
    host_path = root / "outputs/plt_icpc2/nohup.host"

    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    counts = Counter()
    unique_completed: set[str] = set()
    last_row: dict[str, str] | None = None
    if predictions_path.exists():
        with predictions_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                last_row = dict(row)
                status = str(row.get("status", "")).strip().lower() or "unknown"
                counts[status] += 1
                if status == "completed":
                    unique_completed.add(str(row.get("case_index", "")))

    pid = None
    if pid_path.exists():
        try:
            pid = int(pid_path.read_text(encoding="utf-8").strip())
        except ValueError:
            pass
    selected = int(summary.get("selected_cases") or 10030)
    completed = len(unique_completed)
    last_finished = last_row.get("finished_at") if last_row else None
    seconds_since_last_completion = None
    if last_finished:
        try:
            finished_time = datetime.fromisoformat(last_finished.replace("Z", "+00:00"))
            seconds_since_last_completion = int(
                (datetime.now(timezone.utc) - finished_time.astimezone(timezone.utc)).total_seconds()
            )
        except ValueError:
            pass
    appears_active = bool(
        summary.get("status") == "running"
        and seconds_since_last_completion is not None
        and seconds_since_last_completion < 600
    )
    report = {
        "run_status": summary.get("status", "not_started"),
        "model": summary.get("model"),
        "started_at": summary.get("started_at"),
        "finished_at": summary.get("finished_at"),
        "background_pid": pid,
        "launch_host": host_path.read_text(encoding="utf-8").strip() if host_path.exists() else None,
        "status_check_host": socket.gethostname(),
        "background_process_visible_on_status_host": process_running(pid),
        "appears_active_from_recent_output": appears_active,
        "selected_cases": selected,
        "unique_completed": completed,
        "percent_completed": round(100.0 * completed / selected, 3) if selected else None,
        "prediction_row_status_counts": dict(counts),
        "last_case_index": last_row.get("case_index") if last_row else None,
        "last_finished_at": last_finished,
        "seconds_since_last_completion": seconds_since_last_completion,
        "predictions_csv": str(predictions_path),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
