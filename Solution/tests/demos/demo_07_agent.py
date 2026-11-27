#!/usr/bin/env python3
"""第七段「Agent：模型決策、程式執行與驗證」：用 history 當工單，直接呼叫 Agent 的工具與巡檢規則。

    .venv/bin/python Solution/tests/demos/demo_07_agent.py            # 不載入 LLM，約 1 秒
    .venv/bin/python Solution/tests/demos/demo_07_agent.py --llm      # 另跑一次真正的 ask.py --trace（約 10～15 秒）

看 log 的重點：
- 寫法統一由程式做：簡體、大小寫、連字號都能查到；查不到就回空，不會「選最像的」；
- 漏填條件檢查：題目有設備與日期，模型卻只帶日期時，程式先擋下並附上補好的動作；
- 模型只看到預覽，finish 時答案取自工具保存的完整結果；
- 巡檢：安全詞工單由程式直接列 high，引文由程式從原文擷取。
"""
import json
import subprocess
import sys

from _common import ROOT, guard, log, one_line, parser, title
from agent.core import preview
from agent.tools import Store
from patrol import forced_items, prioritize_candidates, shortlist


def main():
    p = parser(__doc__)
    p.add_argument("--llm", action="store_true", help="另外用本機 Qwen 跑一題 ask.py --trace")
    args = p.parse_args()
    store = Store(guard(args.history))

    title("1. 寫法統一由程式做（lookup_key），查不到回空")
    for tool, arguments in (("devices_at_location", {"location": "B1 动力室"}),
                            ("get_device", {"identifier": "空压机", "field": "location"}),
                            ("get_error_code", {"code": "e_03"}),
                            ("devices_at_location", {"location": "二樓機房"}),
                            ("get_device", {"identifier": "D13", "field": "name"})):
        result = store.call(tool, arguments)
        log(tool, f"{json.dumps(arguments, ensure_ascii=False)} → {result['answer']}")

    rows = store.tickets
    since = rows[len(rows) // 2]["created_at"][:10]
    question = f"{since} 之後 D01 有幾張工單？"
    title(f"2. 漏填條件檢查：「{question}」")
    model_args = {"operation": "count", "since": since}
    log("模型送出", json.dumps(model_args, ensure_ascii=False))
    log("程式擋下", store.missing_filters(question, model_args))
    wrong = store.call("query_tickets", model_args)["answer"]
    right = store.call("query_tickets", {"operation": "count", "device_id": "D01", "since": since})["answer"]
    log("若直接執行", f"{wrong} 張（漏了設備，數成全部）")
    log("補上設備後", f"{right} 張")

    title("3. 模型只看預覽；finish 用的是完整結果")
    full = store.call("query_tickets", {"operation": "ticket_ids", "since": since})
    shown = preview(full)
    log("工具保存", f"answer 共 {len(full['answer'])} 個 ID，evidence {len(full['evidence'])} 筆（上限 20）")
    log("送給模型", f"answer 只有 {len(shown['answer'])} 個，answer_total={shown.get('answer_total')}，"
                    f"answer_preview_only={shown.get('answer_preview_only')}")

    title("4. 巡檢的程式部分（history 當工單）")
    candidates = shortlist(store)
    top = prioritize_candidates(candidates)
    forced = forced_items(top)
    log("候選", f"{len(candidates)} 張提到關鍵設備 → 縮到 {len(top)} 張 → 含安全詞直接列 high：{len(forced)} 張")
    for item in forced[:2]:
        log(item["ticket_id"], one_line(item["reason"], 110))
    log("說明", "其餘名額才交給 LLM 從沒有安全詞的候選中挑；引文一律由 quote_of 從原文擷取")

    if args.llm:
        question = f"{since} 之後 D01 有幾張工單？"
        title(f"5. 真正的 ask.py --trace：「{question}」（工具直接算的正確值 {right}）")
        done = subprocess.run([sys.executable, str(ROOT / "ask.py"), question, "--tickets", str(args.history),
                               "--trace"], capture_output=True, text=True, encoding="utf-8", timeout=60)
        for line in done.stderr.splitlines():
            if line.startswith("{"):
                event = json.loads(line)
                if "action" in event:
                    log(f"step {event['step']} 動作", json.dumps(event["action"], ensure_ascii=False))
                elif "observation" in event:
                    log(f"step {event['step']} 觀察", one_line(json.dumps(event["observation"], ensure_ascii=False), 110))
                elif "elapsed_s" in event:
                    log("總耗時", f"{event['elapsed_s']:.1f} 秒")
        log("stdout", one_line(done.stdout.strip(), 140))
        log("exit code", done.returncode)


if __name__ == "__main__":
    main()
