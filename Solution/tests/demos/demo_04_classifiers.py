#!/usr/bin/env python3
"""第四段「模型選型」：同一張工單交給 A、B-LR、B-SVC、C-LR、C-SVC、C-FT，看各自的輸入與判斷。

    .venv/bin/python Solution/tests/demos/demo_04_classifiers.py [--ticket T00250]

看 log 的重點：
- 只換 category 這一步，其餘管線相同；
- A、B 看到遮罩後的文字，C 系列看到完整原文；
- C-FT 有兩個頭：資訊頭先判 known／unknown，五類頭再給機率；
- 預設從 C-FT 的 history 驗證段挑工單（C-FT 沒拿它訓練，但用它選過 epoch）。
  B 的交付模型是用整份 history 重訓的，所以對 B 來說任何 history 工單都是訓練內資料。
"""
import json

from _common import (FINETUNED, gold, load_classifier, load_history, log, one_line, parser, pick,
                     resolver, title)
from triage.text import classification_text, error_codes

METHODS = (("rules", "A"), ("tfidf-lr", "B-LR"), ("tfidf-svc", "B-SVC"),
           ("bge-lr", "C-LR"), ("bge-svc", "C-SVC"), ("bge-finetuned", "C-FT"))


def finetuned_probabilities(classifier, text):
    import torch

    vector = classifier.vectorizer.transform([text])
    with torch.inference_mode():
        features = torch.as_tensor(vector, dtype=torch.float32)
        category = classifier.category_model.layer(features).softmax(-1)[0].tolist()
        information = classifier.information_model.layer(features).softmax(-1)[0].tolist()
    return dict(zip(classifier.category_model.labels, category)), \
        dict(zip(classifier.information_model.labels, information))


def main():
    args = parser(__doc__).parse_args()
    tickets, labels = load_history(args.history)
    res = resolver()
    split = json.loads((FINETUNED / "model.json").read_text(encoding="utf-8"))["split"]
    validation = set(split["validation_ids"])

    loaded = {}
    for method, name in METHODS:
        classifier, info = load_classifier(method)
        if classifier is None:
            reason = ("本機沒有固定 BGE encoder（Solution/scripts/download_encoder.py 可下載）"
                      if method in ("bge-lr", "bge-svc") and "No such file" in info else one_line(info, 70))
            print(f"[略過] {name}：{reason}")
        else:
            loaded[name] = classifier

    def run(classifier, text):
        features = res.mask_names(text) if classifier.mask_device_names else text
        return features, classifier.classify(features)

    title(f"C-FT 驗證段（{len(validation)} 筆，非訓練資料）上各方案的 category 答對筆數")
    pool = [t for t in tickets if t.ticket_id in validation]
    results = {name: {t.ticket_id: run(c, classification_text(t.raw_text))[1].category for t in pool}
               for name, c in loaded.items()}
    for name in loaded:
        right = sum(results[name][t.ticket_id] == labels[t.ticket_id]["category"] for t in pool)
        note = "（訓練內：整份 history 重訓）" if name.startswith("B") else ""
        log(name, f"{right}/{len(pool)} {note}")

    def interesting(t):
        g = labels[t.ticket_id]["category"]
        return (t.ticket_id in validation and g and not error_codes(t.raw_text)
                and results.get("A", {}).get(t.ticket_id) != g and results.get("C-FT", {}).get(t.ticket_id) == g)
    ticket = pick(tickets, args.ticket, interesting, "C-FT 驗證段、沒有錯誤碼、A 判錯而 C-FT 判對")
    text = classification_text(ticket.raw_text)

    title(f"工單 {ticket.ticket_id}（{'C-FT 驗證段' if ticket.ticket_id in validation else 'C-FT 訓練段'}）")
    log("原文", one_line(ticket.raw_text, 120))
    log("標準答案", gold(labels, ticket.ticket_id)["category"])
    for name, classifier in loaded.items():
        features, match = run(classifier, text)
        title(f"{name}（mask_device_names={classifier.mask_device_names}）")
        log("看到的文字", one_line(features, 100))
        log("判斷", f"{match.category}  {'✓' if match.category == labels[ticket.ticket_id]['category'] else '✗'}"
                  f"（依據：{match.evidence}）")
        if name == "C-FT" and match.evidence != "已知錯誤碼":
            category, information = finetuned_probabilities(classifier, features)
            log("資訊頭", "  ".join(f"{k}={v:.3f}" for k, v in information.items())
                + "  ← unknown 較高就回 null")
            log("五類頭", "  ".join(f"{k}={v:.3f}" for k, v in sorted(category.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
