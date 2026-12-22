"""
Experiment log (Sarcina 1 / Sarcina 5).

Every training run is stored as one JSON line in `experiments/log.jsonl` and
rendered as a Markdown table inside `experiments.md` between the markers
`<!-- EXPERIMENTS:START -->` and `<!-- EXPERIMENTS:END -->`.
"""

from __future__ import annotations

import json
import os
from datetime import datetime

from ml.config import EXPERIMENTS_DIR, EXPERIMENTS_MD

LOG_PATH = os.path.join(EXPERIMENTS_DIR, "log.jsonl")

COLUMNS = [
    ("id", "ID"),
    ("date", "Data"),
    ("model", "Model"),
    ("strategy", "Strategie"),
    ("epochs", "Epoci"),
    ("lr", "LR"),
    ("augmentation", "Augmentare"),
    ("val_top1", "Val top-1 (%)"),
    ("val_top5", "Val top-5 (%)"),
    ("train_time", "Timp (s)"),
    ("notes", "Observatii"),
]


def append_log(entry: dict) -> None:
    """Store one experiment result and refresh the Markdown table."""
    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
    entry = dict(entry)
    entry.setdefault("date", datetime.now().strftime("%Y-%m-%d %H:%M"))
    entries = load_log()
    entries = [e for e in entries if e.get("id") != entry.get("id")] + [entry]
    order = {"E1": 0, "E2": 1, "E3": 2}
    entries.sort(key=lambda e: (order.get(str(e.get("id", ""))[:2], 9), str(e.get("id", ""))))
    with open(LOG_PATH, "w", encoding="utf-8") as fh:
        for item in entries:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    render_table(entries)


def load_log() -> list[dict]:
    if not os.path.isfile(LOG_PATH):
        return []
    entries = []
    with open(LOG_PATH, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return entries


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return str(value).replace("|", "/")


def render_table(entries: list[dict]) -> None:
    """Rewrite the table block inside experiments.md."""
    header = "| " + " | ".join(label for _, label in COLUMNS) + " |"
    sep = "| " + " | ".join("---" for _ in COLUMNS) + " |"
    lines = [header, sep]
    for e in entries:
        lines.append("| " + " | ".join(_fmt(e.get(key)) for key, _ in COLUMNS) + " |")
    table = "\n".join(lines)

    start, end = "<!-- EXPERIMENTS:START -->", "<!-- EXPERIMENTS:END -->"
    if os.path.isfile(EXPERIMENTS_MD):
        text = open(EXPERIMENTS_MD, encoding="utf-8").read()
        if start in text and end in text:
            before, rest = text.split(start, 1)
            _, after = rest.split(end, 1)
            text = f"{before}{start}\n{table}\n{end}{after}"
            open(EXPERIMENTS_MD, "w", encoding="utf-8").write(text)
            return
    os.makedirs(os.path.dirname(EXPERIMENTS_MD), exist_ok=True)
    with open(EXPERIMENTS_MD, "w", encoding="utf-8") as fh:
        fh.write(f"# Experiments - HealthVision AI\n\n{start}\n{table}\n{end}\n")
