#!/usr/bin/env python3
"""第八段「評測設計」：history 題怎麼出、預期答案怎麼算、評分有多嚴。

    .venv/bin/python Solution/tests/demos/demo_08_evals.py [--case history-reporter]
    .venv/bin/python Solution/tests/demos/demo_08_evals.py --llm   # 另用本機 Qwen 實答該題並評分

看 log 的重點：
- history 題的預期答案只用四個輸入欄位獨立計算，不用答案標籤，也不呼叫 Agent 工具；
- 評分要求「值與 JSON 型別都相同」：23 對、"23" 錯、"共 23 張" 錯；
- evidence 不計內容，但格式不合（超過 20 筆、編號不存在、該列卻空著）整題判錯；
- 開發組與保留組分開，保留組只在版本凍結後跑。
"""
import json
import subprocess
import sys

from _common import ROOT, guard, log, one_line, title
from agent.tools import Store
from evals.history_suite import build_history_suite
from evals.run import grade_answer, select_cases
import _common


def main():
    p = _common.parser(__doc__)
    p.add_argument("--case", default="history-reporter", help="history 題的 id")
    p.add_argument("--llm", action="store_true", help="用本機 Qwen 實際回答這一題並評分")
    args = p.parse_args()
    guard(args.history)
    suite = build_history_suite(ROOT)
    case = next((c for c in suite["cases"] if c["id"] == args.case), None)
    if case is None:
        raise SystemExit(f"沒有這一題；可選：{[c['id'] for c in suite['cases']]}")
    ids = {row["ticket_id"] for row in suite["tickets"]}

    title("1. history 題庫")
    log("來源", suite["provenance"])
    log("題數", f"{len(suite['cases'])}（{sum(c['id'].startswith('public-') for c in suite['cases'])} 題與合成題共用的公開查表）")
    fixtures = json.loads((ROOT / "evals/fixtures.json").read_text(encoding="utf-8"))["cases"]
    log("合成題分組", f"開發組 {len(select_cases(fixtures))}、保留組 {len(select_cases(fixtures, split='holdout'))}")

    title(f"2. 這一題：{case['id']}")
    log("問題", case["question"])
    log("預期答案", f"{case['answer']!r}（由 history_suite 直接數四欄算出）")
    log("設計理由", case.get("rationale", ""))

    title("3. 同一題，用 Agent 工具算一次（確認兩條獨立路徑對得上）")
    store = Store(args.history)
    reporter = case["question"].split("「")[1].split("」")[0] if "「" in case["question"] else None
    if case["id"] == "history-reporter" and reporter:
        result = store.call("query_tickets", {"operation": "count", "reporter": reporter})
        log("query_tickets", f"answer={result['answer']}，evidence {len(result['evidence'])} 筆")
        good = {"answer": result["answer"], "evidence": result["evidence"]}
    else:
        good = {"answer": case["answer"], "evidence": sorted(ids)[:1]}
        log("說明", "此題不示範工具路徑，直接用預期答案組一個合格輸出")

    title("4. 評分有多嚴（grade_answer）")
    variants = [("正確：值與型別都對", good),
                (f"字串 \"{good['answer']}\"（型別錯）", {**good, "answer": str(good["answer"])}),
                ("答案帶前後文", {**good, "answer": f"共 {good['answer']} 張"}),
                ("evidence 超過 20 筆", {**good, "evidence": sorted(ids)[:21]}),
                ("evidence 有不存在的編號", {**good, "evidence": ["T99999"]}),
                ("用到工單卻沒附 evidence", {**good, "evidence": []})]
    for name, answer in variants:
        log("通過" if grade_answer(case, answer, ids) else "不通過", name)

    if args.llm:
        title("5. 本機 Qwen 實際作答")
        done = subprocess.run([sys.executable, str(ROOT / "ask.py"), case["question"], "--tickets", str(args.history)],
                              capture_output=True, text=True, encoding="utf-8", timeout=60)
        output = json.loads(done.stdout) if done.returncode == 0 else None
        log("stdout", one_line(done.stdout.strip() or done.stderr.strip(), 140))
        log("評分", "通過" if output and grade_answer(case, output, ids) else "不通過")


if __name__ == "__main__":
    main()
