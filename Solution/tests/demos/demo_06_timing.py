#!/usr/bin/env python3
"""第六段「量測」：逐筆延遲怎麼記、P50／P95 怎麼取，以及 P95 偏高是否來自 padding。

    .venv/bin/python Solution/tests/demos/demo_06_timing.py [--ticket T00040] [--repeat 3]

看 log 的重點：
- C-FT 批次推論，同一批的每一筆都記「整批時間＋自己的規則處理」，所以逐筆值是上界；
- P50／P95 用 nearest-rank；峰值記憶體用 ru_maxrss；
- 依批次內最長 token 數排序，最慢的批次是不是最長的那些（padding 假說的直接證據）；
- 同樣 8 筆，「最短 8 筆」與「最長 8 筆」各自成批的耗時差多少。
這只是單機小樣本，正式數字以 bench.md 與 evidence/ 為準。
"""
from time import perf_counter

from _common import load_classifier, load_history, log, parser, resolver, title
from triage.metrics import latency_summary, peak_rss_bytes
from triage.pipeline import predict
from triage.text import classification_text


def main():
    p = parser(__doc__)
    p.add_argument("--repeat", type=int, default=3, help="padding 對照實驗重複次數")
    args = p.parse_args()
    tickets, _ = load_history(args.history)
    began = perf_counter()
    classifier, info = load_classifier("bge-finetuned")
    if classifier is None:
        raise SystemExit(f"C-FT 無法載入：{info}")
    load_seconds = perf_counter() - began
    res = resolver()

    title(f"1. 整份 history 跑一次（{info['scheme']}，batch_size={classifier.batch_size}）")
    log("模型載入", f"{load_seconds:.2f} 秒（不算進逐筆延遲）")
    predict(tickets[:classifier.batch_size], res, classifier)  # warm-up, not measured
    began = perf_counter()
    _, timings = predict(tickets, res, classifier)
    log("推論總時間", f"{perf_counter() - began:.2f} 秒（{len(tickets)} 筆，已預熱一批）")
    summary = latency_summary(timings)
    log("P50／P95／最大", f"{summary['p50_seconds'] * 1000:.1f}／{summary['p95_seconds'] * 1000:.1f}／"
                        f"{summary['max_seconds'] * 1000:.1f} ms（nearest-rank）")
    log("峰值 RSS", f"{peak_rss_bytes() / 2**20:.0f} MiB（ru_maxrss）")

    ordered = sorted(tickets, key=lambda t: t.created_at)
    position = {t.ticket_id: i for i, t in enumerate(ordered)}
    target = args.ticket or ordered[0].ticket_id
    start = position[target] // classifier.batch_size * classifier.batch_size
    members = {t.ticket_id for t in ordered[start:start + classifier.batch_size]}
    title(f"2. {target} 所在的那一批：每筆都記整批時間")
    for row in timings:
        if row["ticket_id"] in members:
            own = row["seconds"] - row["batch_classification_seconds"]
            log(row["ticket_id"], f"總 {row['seconds'] * 1000:6.1f} ms ＝ 整批 "
                                  f"{row['batch_classification_seconds'] * 1000:6.1f} ＋ 自己的規則 {own * 1000:.2f}")

    tokenizer = classifier.vectorizer.tokenizer
    texts = [classification_text(t.raw_text) for t in ordered]
    lengths = [len(tokenizer(text)["input_ids"]) for text in texts]
    batch_time = {position[r["ticket_id"]] // classifier.batch_size: r["batch_classification_seconds"]
                  for r in timings}
    batches = [(batch_time[b], max(lengths[b * classifier.batch_size:(b + 1) * classifier.batch_size]), b)
               for b in batch_time]
    title("3. 批次耗時 vs 批次內最長 token 數（padding 會補到最長那筆）")
    ranked = sorted(batches, reverse=True)
    for seconds, longest, b in ranked[:3]:
        log(f"最慢 batch {b}", f"{seconds * 1000:6.1f} ms，最長 {longest} tokens")
    for seconds, longest, b in ranked[-3:]:
        log(f"最快 batch {b}", f"{seconds * 1000:6.1f} ms，最長 {longest} tokens")
    log("全體 token 數", f"中位數 {sorted(lengths)[len(lengths) // 2]}，最大 {max(lengths)}")

    title(f"4. 對照實驗：最短 8 筆 vs 最長 8 筆各成一批（各跑 {args.repeat} 次取最小值）")
    by_length = sorted(range(len(texts)), key=lambda i: lengths[i])
    for name, chosen in (("最短 8 筆", by_length[:8]), ("最長 8 筆", by_length[-8:])):
        batch = [texts[i] for i in chosen]
        best = min(_timed(classifier, batch) for _ in range(args.repeat))
        log(name, f"{best * 1000:6.1f} ms（token 數 {[lengths[i] for i in chosen]}）")


def _timed(classifier, batch):
    began = perf_counter()
    classifier.vectorizer.transform(batch)
    return perf_counter() - began


if __name__ == "__main__":
    main()
