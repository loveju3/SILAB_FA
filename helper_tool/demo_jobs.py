"""Run the Solution/tests/demos walkthrough scripts from the UI and keep their logs.

Only the fixed demo scripts can run, with whitelisted options; every demo reads
history only (the scripts refuse dev on their own as well). Jobs run one at a
time in a background thread so the timing demo is not disturbed by another run.
"""
import ast
from datetime import datetime, timedelta, timezone
import json
import os
import re
import subprocess
import sys
import threading
from time import perf_counter
import uuid

from .common import ROOT
from Solution.triage.io import atomic_write

DEMOS = ROOT / "Solution/tests/demos"
REGISTRY = ROOT / "helper_tool/reports/demos"
TERMINAL = {"completed", "failed", "interrupted"}
MAX_LOG = 256 * 1024
TIMEOUT = 120
METHOD_NAMES = {"rules": "方案 A（規則）", "tfidf-lr": "B-LR", "tfidf-svc": "B-SVC", "bge-finetuned": "C-FT"}
# id → (file, interview-notes section, title, allowed --method values, supports --llm)
CATALOG = {
    "division": ("demo_01_division.py", "1", "分工原則", ("bge-finetuned", "rules"), False),
    "baseline": ("demo_02_baseline.py", "2", "拆解 baseline 四欄", ("rules", "tfidf-lr", "tfidf-svc", "bge-finetuned"), False),
    "pipeline": ("demo_03_pipeline.py", "3", "共用管線逐步追蹤", ("rules", "tfidf-lr", "tfidf-svc", "bge-finetuned"), False),
    "classifiers": ("demo_04_classifiers.py", "4", "模型選型：各方案判同一張單", (), False),
    "split": ("demo_05_split.py", "5", "資料紀律與 history 切分", (), False),
    "timing": ("demo_06_timing.py", "6", "量測：P50／P95 與 padding", (), False),
    "agent": ("demo_07_agent.py", "7", "Agent：程式執行與驗證", (), True),
    "evals": ("demo_08_evals.py", "8", "評測設計與評分嚴格度", (), True),
}
_lock = threading.Lock()
_active = set()


def save(path, value):
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def directory(job_id):
    if not isinstance(job_id, str) or not re.fullmatch(r"\d{8}-\d{6}-\d{6}-[a-f0-9]{8}", job_id):
        raise ValueError("試跑工作 ID 不合法")
    return REGISTRY / job_id


def catalog():
    rows = []
    for demo_id, (name, section, title, methods, llm) in CATALOG.items():
        path = DEMOS / name
        doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) if path.is_file() else ""
        summary, _, rest = (doc or "").partition("\n")
        focus = rest.split("看 log 的重點：", 1)[1].strip() if "看 log 的重點：" in rest else ""
        rows.append({"id": demo_id, "file": f"Solution/tests/demos/{name}", "section": section, "title": title,
                     "summary": summary.strip(), "focus": focus, "available": path.is_file(),
                     "methods": [{"value": m, "label": METHOD_NAMES[m]} for m in methods], "llm": llm})
    return rows


def llm_ready():
    server = ROOT / ("agent_assets/runtime/llama-server.exe" if os.name == "nt" else "agent_assets/runtime/llama-server")
    return (ROOT / "agent_assets/Qwen_Qwen3-1.7B-Q4_K_M.gguf").is_file() and server.is_file()


def command_for(demo_id, ticket=None, method=None, llm=False):
    name, _, _, methods, supports_llm = CATALOG[demo_id]
    command = [sys.executable, "-u", str(DEMOS / name)]
    if ticket:
        command += ["--ticket", ticket]
    if method and method in methods:
        command += ["--method", method]
    if llm and supports_llm:
        command.append("--llm")
    return command


def validate(payload):
    allowed = {"demos", "ticket", "method", "llm"}
    if not isinstance(payload, dict) or set(payload) - allowed:
        raise ValueError("只接受 demos、ticket、method、llm 四個欄位，不接受自訂命令或資料路徑")
    demos = payload.get("demos")
    if not isinstance(demos, list) or not demos or len(demos) != len(set(demos)) or \
            any(not isinstance(d, str) or d not in CATALOG for d in demos):
        raise ValueError(f"demos 必須是 {list(CATALOG)} 中不重複的項目")
    ticket, method, llm = payload.get("ticket") or None, payload.get("method") or None, payload.get("llm", False)
    if ticket is not None and (not isinstance(ticket, str) or not re.fullmatch(r"T\d{5}", ticket)):
        raise ValueError("工單編號格式為 T 加 5 位數字，例如 T00040")
    if type(llm) is not bool:
        raise ValueError("llm 必須是布林值")
    if len(demos) > 1 and (ticket or method):
        raise ValueError("一次執行多個試跑時不能指定工單或方法，各自用預設挑選")
    if method is not None and method not in CATALOG[demos[0]][3]:
        raise ValueError(f"這個試跑不支援方法 {method!r}")
    if llm and not any(CATALOG[d][4] for d in demos):
        raise ValueError("只有 Agent 與評測兩個試跑支援 LLM")
    if llm and not llm_ready():
        raise ValueError("缺少本機 Qwen 模型或 llama-server；請先執行 python3 install.py --with-agent")
    if not (ROOT / "data/history.jsonl").is_file():
        raise ValueError("找不到 data/history.jsonl；試跑只使用 history")
    return demos, ticket, method, llm


def get_job(job_id):
    folder = directory(job_id)
    job = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    if job["state"] not in TERMINAL and job_id not in _active:
        job.update(state="interrupted", message="工具重新啟動或程序已停止，保留已完成的試跑")
        save(folder / "status.json", job)
    for run in job["runs"]:
        log = folder / f"{run['demo']}.log"
        text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
        run["log"] = text[-MAX_LOG:]
        run["log_truncated"] = len(text) > MAX_LOG
    return job


def list_jobs():
    if not REGISTRY.exists():
        return []
    folders = [p for p in sorted(REGISTRY.iterdir(), reverse=True) if (p / "status.json").is_file()][:30]
    rows = []
    for folder in folders:
        job = get_job(folder.name)
        rows.append({k: job[k] for k in ("job_id", "state", "created_at", "message")} |
                    {"demos": [r["demo"] for r in job["runs"]]})
    return rows


def start_job(payload):
    demos, ticket, method, llm = validate(payload)
    with _lock:
        if _active:
            raise ValueError("已有試跑進行中，請等它完成（避免量測互相干擾）")
        job_id = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d-%H%M%S-%f-") + uuid.uuid4().hex[:8]
        folder = directory(job_id)
        folder.mkdir(parents=True)
        runs = [{"demo": d, "title": CATALOG[d][2], "section": CATALOG[d][1], "state": "queued",
                 "command": " ".join([".venv/bin/python"] + [os.path.relpath(p, ROOT) if os.path.isabs(p) else p
                                                             for p in command_for(d, ticket, method, llm)[2:]]),
                 "exit_code": None, "seconds": None} for d in demos]
        job = {"job_id": job_id, "state": "queued", "created_at": datetime.now(timezone.utc).isoformat(),
               "options": {"ticket": ticket, "method": method, "llm": llm}, "runs": runs,
               "message": f"等待執行 {len(runs)} 個試跑"}
        save(folder / "status.json", job)
        _active.add(job_id)
    threading.Thread(target=worker, args=(job_id,), daemon=True).start()
    return get_job(job_id)


def worker(job_id):
    folder = directory(job_id)
    job = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    options = job["options"]
    try:
        job["state"] = "running"
        for index, run in enumerate(job["runs"]):
            run["state"] = "running"
            job["message"] = f"執行中 {index + 1} / {len(job['runs'])}：{run['title']}"
            save(folder / "status.json", job)
            started = perf_counter()
            with (folder / f"{run['demo']}.log").open("w", encoding="utf-8") as log:
                process = subprocess.Popen(command_for(run["demo"], options["ticket"], options["method"], options["llm"]),
                                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                           env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                try:
                    run["exit_code"] = process.wait(timeout=TIMEOUT)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    log.write(f"\n[逾時] 超過 {TIMEOUT} 秒，已停止\n")
                    run["exit_code"] = None
            run["seconds"] = perf_counter() - started
            run["state"] = "completed" if run["exit_code"] == 0 else "failed"
            save(folder / "status.json", job)
        failed = [r["title"] for r in job["runs"] if r["state"] == "failed"]
        job["state"] = "failed" if failed else "completed"
        job["message"] = f"失敗：{'、'.join(failed)}" if failed else f"完成 {len(job['runs'])} 個試跑"
    except Exception as exc:  # keep the record readable even when launching fails
        job.update(state="failed", message=str(exc))
    finally:
        save(folder / "status.json", job)
        with _lock:
            _active.discard(job_id)
