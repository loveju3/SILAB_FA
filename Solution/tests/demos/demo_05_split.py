#!/usr/bin/env python3
"""第五段「資料紀律」：只取四欄、拒絕 dev，以及 history 的時間＋近似模板切分。

    .venv/bin/python Solution/tests/demos/demo_05_split.py [--ticket T00018]

看 log 的重點：
- 算法讀到的工單只有四個欄位，答案欄位在讀檔時就被丟掉；
- 訓練程式看到檔名不是 history.jsonl 就拒絕（不會開檔）；
- 前 70% 時間當訓練、後 30% 當驗證；訓練段中與驗證段「遮罩後文字相似度 ≥ 0.9」的工單被剔除，
  避免同一個模板同時出現在訓練與驗證；分群只看文字，不看標籤；
- 切分結果與 C-FT 的 model.json 紀錄逐筆一致。
"""
from difflib import SequenceMatcher
import json
from pathlib import Path
import re

from _common import FINETUNED, load_history, log, one_line, parser, resolver, title
from training.data import history_split, load_history as training_load_history
from triage.text import classification_text


def signature(res, text):
    return re.sub(r"[\W_]+", "", res.mask_names(classification_text(text)))


def main():
    args = parser(__doc__).parse_args()
    tickets, labels = load_history(args.history)
    res = resolver()

    title("1. 算法只拿到四個欄位")
    first = tickets[0]
    log("原始 JSON 欄位", sorted(labels[first.ticket_id]))
    log("Ticket 欄位", list(first.__dataclass_fields__))
    title("2. 訓練程式拒絕非 history 的檔名（只檢查檔名，不會開檔）")
    try:
        training_load_history(Path("/nonexistent/dev.jsonl"))
    except ValueError as exc:
        log("dev.jsonl", f"拒絕：{exc}")

    title("3. history_split（fraction=0.7、similarity=0.9）")
    ordered = sorted(tickets, key=lambda t: t.created_at)
    train, validation, purged = history_split(ordered, res)
    boundary = ordered[validation[0]].created_at
    log("時間切點", boundary.isoformat())
    log("訓練／驗證／剔除", f"{len(train)}／{len(validation)}／{len(purged)}")
    recorded = json.loads((FINETUNED / "model.json").read_text(encoding="utf-8"))["split"]
    same = ([ordered[i].ticket_id for i in train] == recorded["train_ids"]
            and [ordered[i].ticket_id for i in validation] == recorded["validation_ids"]
            and [ordered[i].ticket_id for i in purged] == recorded["purged_train_ids"])
    log("與 model.json 一致", same)

    title("4. 一張被剔除的訓練工單，和它最像的驗證工單")
    ids = [ordered[i].ticket_id for i in purged]
    chosen = args.ticket if args.ticket in ids else ids[0]
    if args.ticket and args.ticket not in ids:
        print(f"  （{args.ticket} 不在剔除名單，改看 {chosen}）")
    source = next(t for t in ordered if t.ticket_id == chosen)
    mine = signature(res, source.raw_text)
    scored = sorted(((SequenceMatcher(None, mine, signature(res, ordered[i].raw_text), autojunk=False).ratio(),
                      ordered[i]) for i in validation), key=lambda pair: -pair[0])
    ratio, partner = scored[0]
    log("剔除的訓練工單", f"{source.ticket_id}  {one_line(source.raw_text, 70)}")
    log("  遮罩後簽名", one_line(mine, 70))
    log("最像的驗證工單", f"{partner.ticket_id}  {one_line(partner.raw_text, 70)}")
    log("  遮罩後簽名", one_line(signature(res, partner.raw_text), 70))
    log("相似度", f"{ratio:.3f}" + ("（≥ 0.9，直接同群）" if ratio >= .9 else
                                   "（< 0.9：經由其他工單串成同群，union-find 會傳遞）"))
    log("全部剔除名單", ids)


if __name__ == "__main__":
    main()
