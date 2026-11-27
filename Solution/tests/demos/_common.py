"""Shared helpers for the walkthrough demos: history only, readable step logs.

The demos exist to show, on one real history ticket, what each section of the
interview notes describes. They never read dev: any path whose name contains
"dev" is refused, and the default input is data/history.jsonl.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
SOLUTION = ROOT / "Solution"
for path in (SOLUTION, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

from triage.devices import DeviceResolver  # noqa: E402
from triage.io import load_json, read_tickets  # noqa: E402
from triage.rules import CRITICAL, HEDGE, HIGH_1, HIGH_2, REPEAT  # noqa: E402
from triage.text import matches  # noqa: E402

HISTORY = ROOT / "data/history.jsonl"
FINETUNED = ROOT / "transfer/finetuned"


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--ticket", help="指定 history 工單編號；省略時依本 demo 的條件自動挑一筆")
    p.add_argument("--history", type=Path, default=HISTORY, help="預設 data/history.jsonl；拒絕 dev")
    return p


def guard(path: Path) -> Path:
    if "dev" in path.resolve().name.casefold():
        raise SystemExit("demo 只接受 history（AGENTS.md：dev 僅供驗證，不得用於觀察或開發）")
    if not path.is_file():
        raise SystemExit(f"找不到 {path}；請先把題目資料放進 data/")
    return path


def load_history(path: Path):
    """Four-field tickets for the algorithm, plus labels kept apart for display only."""
    path = guard(path)
    tickets = read_tickets(path)
    with path.open(encoding="utf-8") as stream:
        labels = {row["ticket_id"]: row for row in map(json.loads, filter(str.strip, stream))}
    return tickets, labels


def public_tables():
    devices = load_json(ROOT / "data/devices.json")
    codes = load_json(ROOT / "data/error_codes.json")
    aliases = load_json(SOLUTION / "config/device_aliases.json")
    rules = load_json(SOLUTION / "config/category_rules.json")
    return devices, codes, aliases, rules


def resolver():
    devices, codes, aliases, _ = public_tables()
    return DeviceResolver(devices, codes, aliases)


def urgency_reason(text: str, critical: bool):
    """Which spec rule (1-6) fires first, and on which term; mirrors rules.urgency."""
    ordered = [(1, "high", HIGH_1), (2, "high", HIGH_2), (3, "high", CRITICAL if critical else []),
               (4, "high", REPEAT), (5, "low", HEDGE)]
    for number, level, words in ordered:
        hit = next((w for w in words if matches(w, text, missing=True)), None)
        if hit:
            return number, level, hit
    return 6, "normal", None


def pick(tickets, ticket_id, predicate, why):
    """Explicit --ticket wins; otherwise the earliest ticket meeting the demo's condition."""
    if ticket_id:
        found = next((t for t in tickets if t.ticket_id == ticket_id), None)
        if found is None:
            raise SystemExit(f"history 裡沒有 {ticket_id}")
        return found
    found = next((t for t in sorted(tickets, key=lambda t: t.created_at) if predicate(t)), None)
    if found is None:
        raise SystemExit(f"history 裡找不到符合條件的工單：{why}")
    print(f"[挑選] 自動挑選條件：{why} → {found.ticket_id}（可用 --ticket 指定其他筆）")
    return found


def title(text):
    print(f"\n=== {text} ===")


def log(key, value=""):
    print(f"  {key:<14} {value}")


def one_line(text, limit=80):
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[:limit] + "…"


def gold(labels, ticket_id):
    row = labels[ticket_id]
    return {k: row[k] for k in ("device_id", "category", "urgency", "duplicate_of")}


def load_classifier(method):
    """Build a category classifier, or return (None, reason) when its assets are missing."""
    from triage.factory import build_classifier

    _, codes, _, rules = public_tables()
    path = FINETUNED if method == "bge-finetuned" else None
    try:
        classifier, info, _ = build_classifier(method, codes, rules, path)
    except (ValueError, OSError, KeyError) as exc:
        return None, str(exc)
    return classifier, info
