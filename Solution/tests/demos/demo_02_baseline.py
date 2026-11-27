#!/usr/bin/env python3
"""第二段「先拆解 baseline 的四欄」：同一張工單，baseline 與我們的管線逐欄對照。

    .venv/bin/python Solution/tests/demos/demo_02_baseline.py [--ticket T00123] [--method rules]

看 log 的重點：baseline 四欄各錯在不同地方——device 第一個命中就回傳、category 依清單順序
先命中先贏、urgency 詞表與規格不同、duplicate 永遠 null。所以要逐欄修，而不是只追總分。
"""
import importlib.util

from _common import (ROOT, gold, load_classifier, load_history, log, one_line, parser, pick,
                     public_tables, resolver, title)
from triage.pipeline import predict
from triage.text import normalize

FIELDS = ("device_id", "category", "urgency", "duplicate_of")


def load_baseline():
    spec = importlib.util.spec_from_file_location("baseline_predict", ROOT / "baseline/predict.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def baseline_row(base, text, devices):
    return {"device_id": base.guess_device(text, devices), "category": base.guess_category(text),
            "urgency": base.guess_urgency(text), "duplicate_of": None}


def explain(base, text, devices):
    """Why baseline answered what it did, per field."""
    device = next((d for d in devices if d["name"] in text or d["location"] in text), None)
    device_why = (f"清單中第一台命中的是 {device['device_id']}（命中「"
                  f"{device['name'] if device['name'] in text else device['location']}」）"
                  if device else "名稱與位置都沒逐字出現 → None（不認別名、型號、錯誤碼、簡體）")
    hit = next(((cat, w) for cat, words in base.KEYWORDS for w in words if w in text), None)
    category_why = (f"依 noise→temperature→power→software 順序，先命中 {hit[0]} 的「{hit[1]}」"
                    if hit else "四類關鍵詞都沒命中 → 一律 other（不會回 null）")
    clean = normalize(text)
    missed = [w for _, words in base.KEYWORDS for w in words if w not in text and w in clean]
    if missed:
        category_why += f"；原文經簡轉繁／全半形正規化後才會出現 {missed}，baseline 沒做正規化"
    missed = [w for w in base.SAFETY + base.HEDGE if w not in text and w in clean]
    safety = [w for w in base.SAFETY if w in text]
    hedge = [w for w in base.HEDGE if w in text]
    urgency_why = (f"命中自訂危險詞 {safety}" if safety else
                   f"命中猶豫詞 {hedge}" if hedge else "兩組詞都沒命中 → normal（沒有關鍵設備與重報規則）")
    if missed:
        urgency_why += f"；正規化後才會出現 {missed}"
    if "高溫" in clean and "高溫" not in base.SAFETY:
        urgency_why += "；規格第 2 條的安全詞「高溫」不在 baseline 詞表裡"
    return {"device_id": device_why, "category": category_why, "urgency": urgency_why,
            "duplicate_of": "程式寫死 None，整欄 0 分"}


def main():
    p = parser(__doc__)
    p.add_argument("--method", default="rules", help="我們這邊用哪個方案；預設方案 A（四欄的規則都一樣）")
    args = p.parse_args()
    tickets, labels = load_history(args.history)
    devices, *_ = public_tables()
    base = load_baseline()
    classifier, info = load_classifier(args.method)
    if classifier is None:
        raise SystemExit(f"{args.method} 無法載入：{info}")
    ours = {p.ticket_id: p.to_dict() for p in predict(tickets, resolver(), classifier)[0]}
    theirs = {t.ticket_id: baseline_row(base, t.raw_text, devices) for t in tickets}

    title(f"整份 history（{len(tickets)} 筆）逐欄答對筆數：baseline vs {info['scheme']}")
    print("  （簡單準確率，只為看出哪一欄差最多；官方分數是 macro-F1，見 bench.md）")
    for field in FIELDS:
        b = sum(theirs[t.ticket_id][field] == labels[t.ticket_id][field] for t in tickets)
        o = sum(ours[t.ticket_id][field] == labels[t.ticket_id][field] for t in tickets)
        log(field, f"baseline {b:>3} → ours {o:>3}")

    def interesting(t):
        g = gold(labels, t.ticket_id)
        wrong = sum(theirs[t.ticket_id][f] != g[f] for f in FIELDS)
        return wrong >= 3 and all(ours[t.ticket_id][f] == g[f] for f in FIELDS)
    ticket = pick(tickets, args.ticket, interesting, "baseline 至少錯 3 欄、我們四欄全對")

    title(f"工單 {ticket.ticket_id}")
    log("原文", one_line(ticket.raw_text, 120))
    g, why = gold(labels, ticket.ticket_id), explain(base, ticket.raw_text, devices)
    for field in FIELDS:
        b, o = theirs[ticket.ticket_id][field], ours[ticket.ticket_id][field]
        title(field)
        log("標準答案", g[field])
        log("baseline", f"{b}  {'✓' if b == g[field] else '✗'}  ← {why[field]}")
        log("ours", f"{o}  {'✓' if o == g[field] else '✗'}")


if __name__ == "__main__":
    main()
