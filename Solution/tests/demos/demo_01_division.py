#!/usr/bin/env python3
"""第一段「分工原則」：同一張工單的四個欄位，各由誰決定、各花多少時間。

    .venv/bin/python Solution/tests/demos/demo_01_division.py [--ticket T00123] [--method rules]

看 log 的重點：只有 category 那一步用到模型（C-FT），而且耗時集中在那一步；
device 與 urgency 都能指出是哪個詞、哪一條規則；llm_used 一律 False。
"""
from time import perf_counter

from _common import (gold, load_classifier, load_history, log, one_line, parser, pick,
                     public_tables, resolver, title, urgency_reason)
from triage.pipeline import predict
from triage.text import classification_text, error_codes, urgency_text


def main():
    p = parser(__doc__)
    p.add_argument("--method", default="bge-finetuned", help="預設 C-FT；可改 rules 看方案 A")
    args = p.parse_args()
    tickets, labels = load_history(args.history)
    devices, *_ = public_tables()
    by_id = {d["device_id"]: d for d in devices}
    res = resolver()
    classifier, info = load_classifier(args.method)
    if classifier is None:
        print(f"[略過] {args.method} 無法載入（{info}），改用方案 A")
        classifier, info = load_classifier("rules")

    title(f"整份 history 跑一次管線（{info['scheme']}；duplicate 需要前面工單的狀態）")
    began = perf_counter()
    predictions = {p.ticket_id: p for p in predict(tickets, res, classifier)[0]}
    log("筆數／總耗時", f"{len(tickets)} 筆／{perf_counter() - began:.2f} 秒（含批次分類，不含模型載入）")

    def interesting(t):
        pred = predictions[t.ticket_id]
        evidence = res.candidates(classification_text(t.raw_text)).evidence
        return (pred.duplicate_of and pred.urgency == "high" and not error_codes(t.raw_text)
                and any(e.startswith("direct:") for e in evidence))
    ticket = pick(tickets, args.ticket, interesting,
                  "設備有直接證據、沒有錯誤碼（類別交給模型）、urgency=high、且被判為重複報修")
    pred, text = predictions[ticket.ticket_id], classification_text(ticket.raw_text)

    title(f"工單 {ticket.ticket_id}")
    log("回報人", ticket.reporter)
    log("時間", ticket.created_at.isoformat())
    log("原文", one_line(ticket.raw_text, 120))

    title("逐欄：誰決定、依據是什麼")
    t0 = perf_counter()
    match = res.candidates(text)
    t1 = perf_counter()
    category = classifier.classify(res.mask_names(text) if classifier.mask_device_names else text)
    t2 = perf_counter()
    critical = bool(pred.device_id and by_id[pred.device_id]["critical"])
    rule, level, term = urgency_reason(urgency_text(ticket.raw_text), critical)
    t3 = perf_counter()
    log("device_id", f"{pred.device_id}  ← 規則＋公開設備表；證據 {list(match.evidence)}（{(t1 - t0) * 1000:.2f} ms）")
    log("category", f"{pred.category}  ← {info['scheme']}；依據「{category.evidence}」（{(t2 - t1) * 1000:.2f} ms）")
    log("urgency", f"{pred.urgency}  ← 規格第 {rule} 條，命中「{term}」"
                   f"{'（關鍵設備）' if rule == 3 else ''}（{(t3 - t2) * 1000:.2f} ms）")
    log("duplicate_of", f"{pred.duplicate_of}  ← 規則：同回報人＋同設備＋同類別的最近一張")
    log("llm_used", f"{pred.llm_used}  ← 第一部分沒有生成式模型")
    log("suggestion", pred.suggestion)

    title("history 標準答案（只用來對照，不進算法）")
    for key, value in gold(labels, ticket.ticket_id).items():
        mark = "✓" if getattr(pred, key) == value else "✗"
        log(key, f"{value}  {mark}")
    if args.method == "bge-finetuned":
        print("\n註：C-FT 用 history 前 70% 訓練；這張若在訓練段，category 對不代表泛化能力（見 demo_04）。")


if __name__ == "__main__":
    main()
