"""Append one JSON line per run to logs/runs.jsonl (stdlib only)."""
import json, platform, subprocess
from datetime import datetime, timezone
from pathlib import Path

LOG = Path(__file__).resolve().parents[1] / "logs" / "runs.jsonl"


def _sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def start_info():
    return {
        "start": datetime.now(timezone.utc).isoformat(),
        "cpu": platform.processor() or platform.machine(),
        "git_hash": _sh("git", "rev-parse", "--short", "HEAD"),
        "git_dirty": bool(_sh("git", "status", "--porcelain", "--", ".")),
    }


def write(record: dict):
    record["end"] = datetime.now(timezone.utc).isoformat()
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
