#!/usr/bin/env python3
"""第三段「共用管線」：一張工單逐步走過 正規化 → 設備候選 → 遮罩 → 分類 → 前單上下文 → urgency → duplicate。

    .venv/bin/python Solution/tests/demos/demo_03_pipeline.py [--ticket T00123] [--method rules]

看 log 的重點：
- 只用「時間更早」的同回報人工單當上下文；
- 「那台」只有在有指涉詞、且沒有衝突候選時才沿用前單設備；
- 遮罩只發生在 mask_device_names=True 的方案（A、B）；C-FT 看得到完整原文；
- duplicate 的索引鍵是（回報人, 預測設備, 預測類別），指向最近一張。
最後會用正式的 pipeline.predict 重跑一次，確認逐步重算的結果完全一致。
"""
from _common import (gold, load_classifier, load_history, log, one_line, parser, pick,
                     public_tables, resolver, title, urgency_reason)
from triage.pipeline import predict
from triage.rules import REFERENCE, SAME_PROBLEM, resolve_context
from triage.text import classification_text, matches, normalize, urgency_text


def walk(tickets, res, classifier, by_id):
    """Same steps as pipeline.predict, keeping every intermediate value."""
    previous, duplicates, steps = {}, {}, {}
    for ticket in sorted(tickets, key=lambda t: t.created_at):
        text = classification_text(ticket.raw_text)
        candidates = res.candidates(text)
        features = res.mask_names(text) if classifier.mask_device_names else text
        raw_category = classifier.classify(features)
        before = previous.get(ticket.reporter)
        context, category = resolve_context(ticket, text, candidates, raw_category, before)
        critical = bool(context.device_id and by_id[context.device_id]["critical"])
        key = (ticket.reporter, context.device_id, category.category)
        duplicate = duplicates.get(key) if context.device_id and category.category else None
        steps[ticket.ticket_id] = dict(text=text, candidates=candidates, features=features,
                                       raw_category=raw_category, before=before, context=context,
                                       category=category, critical=critical, key=key,
                                       duplicate=duplicate, index=dict(duplicates))
        if context.device_id and category.category:
            duplicates[key] = ticket.ticket_id
        previous[ticket.reporter] = context
    return steps


def main():
    p = parser(__doc__)
    p.add_argument("--method", default="rules", help="預設方案 A（看得到遮罩）；bge-finetuned 則不遮罩")
    args = p.parse_args()
    tickets, labels = load_history(args.history)
    devices, *_ = public_tables()
    by_id = {d["device_id"]: d for d in devices}
    res = resolver()
    classifier, info = load_classifier(args.method)
    if classifier is None:
        raise SystemExit(f"{args.method} 無法載入：{info}")
    steps = walk(tickets, res, classifier, by_id)

    def interesting(t):
        s = steps[t.ticket_id]
        return (not s["candidates"].candidates and s["context"].device_id and s["duplicate"])
    ticket = pick(tickets, args.ticket, interesting, "原文沒有設備線索、靠前單沿用設備、且判為重複報修")
    s = steps[ticket.ticket_id]

    title(f"0. 輸入（只取四欄）{ticket.ticket_id}")
    log("回報人／時間", f"{ticket.reporter}／{ticket.created_at.isoformat()}")
    log("原文", one_line(ticket.raw_text, 120))
    title("1. 正規化（原文不改寫，只產生比對用的版本）")
    log("比對用", one_line(normalize(s["text"]), 120))
    title("2. 設備候選（直接線索 → 錯誤碼 → 位置）")
    log("候選", sorted(s["candidates"].candidates) or "（無）")
    log("證據", list(s["candidates"].evidence) or "（無）")
    title(f"3. 分類（{info['scheme']}，mask_device_names={classifier.mask_device_names}）")
    log("送進分類器", one_line(s["features"], 120))
    log("分類結果", f"{s['raw_category'].category}（依據：{s['raw_category'].evidence}）")
    masked_example = next((t for t in sorted(tickets, key=lambda t: t.created_at)
                           if res.mask_names(steps[t.ticket_id]["text"]) != steps[t.ticket_id]["text"]), None)
    if masked_example and res.mask_names(s["text"]) == s["text"]:
        e = steps[masked_example.ticket_id]["text"]
        log("遮罩示範", f"這張沒有設備名，遮罩前後相同；換看 {masked_example.ticket_id}：")
        log("  遮罩前", one_line(e, 100) + "  ← C-FT（mask_device_names=False）看到的")
        log("  遮罩後", one_line(res.mask_names(e), 100) + "  ← A、B 看到的")
    title("4. 同回報人前單上下文")
    before = s["before"]
    if before:
        log("前一張", f"{before.source_ticket_id}：device={before.device_id} category={before.category}")
    else:
        log("前一張", "（這位回報人沒有更早的工單）")
    refers = [w for w in REFERENCE if matches(w, s["text"], missing=True)]
    same = [w for w in SAME_PROBLEM if matches(w, s["text"])]
    log("指涉詞", refers or "（無）")
    log("同問題詞", same or "（無）")
    log("決定", f"device={s['context'].device_id}（來源工單 {s['context'].source_ticket_id}）"
                f"、category={s['category'].category}（{s['category'].evidence}）")
    title("5. urgency（規格六條，第一條命中就停）")
    rule, level, term = urgency_reason(urgency_text(ticket.raw_text), s["critical"])
    hit = f"命中「{term}」" if term else "前五條都沒命中"
    log("結果", f"{level}：第 {rule} 條，{hit}；設備 critical={s['critical']}")
    title("6. duplicate 索引")
    log("索引鍵", s["key"])
    log("索引中已有", s["index"].get(s["key"], "（無）"))
    log("duplicate_of", s["duplicate"])

    title("核對：正式 pipeline.predict 的輸出")
    official = {p.ticket_id: p for p in predict(tickets, res, classifier)[0]}[ticket.ticket_id]
    mine = dict(device_id=s["context"].device_id, category=s["category"].category,
                urgency=level, duplicate_of=s["duplicate"])
    same_result = all(getattr(official, k) == v for k, v in mine.items())
    log("逐步重算一致", same_result)
    for key, value in gold(labels, ticket.ticket_id).items():
        log(f"答案 {key}", f"{value}  {'✓' if getattr(official, key) == value else '✗'}")
    if not same_result:
        raise SystemExit("逐步重算與 pipeline.predict 不一致，demo 需要更新")


if __name__ == "__main__":
    main()
