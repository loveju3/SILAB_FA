#!/usr/bin/env python3
"""Local, dependency-free UI for scoring and ticket lookup."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import threading
from time import perf_counter
from urllib.parse import parse_qs, quote, urlsplit
import uuid
import webbrowser

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _venv  # noqa: E402

if __name__ == "__main__":
    _venv.ensure()
try:
    from .common import ROOT, read_records
    from .evaluate import analyze, write_reports
    from .lookup import build_index
except ImportError:
    from common import ROOT, read_records
    from evaluate import analyze, write_reports
    from lookup import build_index
from baseline.predict import main as baseline_predict
# experiments uses package-relative imports, also when this server is a script.
from helper_tool.experiments import run_experiment
from helper_tool import agent_jobs, batch_runs, demo_jobs
from helper_tool.comparison import list_experiments
from Solution.triage.io import file_sha256


def training_action(action, *args):
    try:
        from helper_tool import training_jobs
    except ModuleNotFoundError as exc:
        raise ValueError("模型訓練模組缺失，請確認專案與訓練依賴已安裝") from exc
    return getattr(training_jobs, action)(*args)

WEB = Path(__file__).resolve().parent / "web"
RUNS = Path(__file__).resolve().parent / "reports/ui"
DOWNLOADS = {"summary.json", "errors.jsonl", "errors.csv", "official.txt", "report.md"}
MAX_BODY = 16 * 1024 * 1024


class LocalHTTPServer(ThreadingHTTPServer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Read browser preconnections independently, but serialize application
        # operations because the official evaluator captures process-wide stdout.
        self.operation_lock = threading.Lock()


def evaluate_upload(payload):
    started = perf_counter()
    prediction_seconds = None
    gold_name = payload.get("gold", "dev")
    if gold_name not in ("dev", "history", "custom"):
        raise ValueError("請選擇 dev、history 或自訂標準答案")
    with tempfile.TemporaryDirectory(prefix="silab-ui-") as temporary:
        temp = Path(temporary)
        gold = ROOT / "data" / f"{gold_name}.jsonl"
        if gold_name == "custom":
            content = payload.get("gold_content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("請選擇自訂標準答案 JSONL 檔")
            gold = temp / "gold.jsonl"
            gold.write_text(content, encoding="utf-8")
        predictions = temp / "predictions.jsonl"
        if payload.get("baseline") is True:
            for line, record in read_records(gold):
                if not isinstance(record.get("raw_text"), str):
                    raise ValueError(f"標準答案第 {line} 行缺少字串 raw_text，無法執行 Baseline")
            with redirect_stdout(io.StringIO()):
                prediction_started = perf_counter()
                baseline_predict(str(gold), str(predictions))
                prediction_seconds = perf_counter() - prediction_started
            label = f"Baseline · {gold_name}"
        else:
            content = payload.get("prediction_content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("請先選擇預測 JSONL 檔")
            predictions.write_text(content, encoding="utf-8")
            label = str(payload.get("prediction_name") or "predictions.jsonl")[:200]
        summary, errors, official_output = analyze(predictions, gold)
        dataset_sha256 = file_sha256(gold)
        # Temporary upload paths are not useful provenance after this request.
        summary["prediction_file"] = label
        gold_label = str(payload.get("gold_name") or "自訂標準答案")[:200] if gold_name == "custom" else str(gold)
        summary["gold_file"] = gold_label
        for error in errors:
            error["source_file"] = gold_label
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
        write_reports(RUNS / run_id, summary, errors, official_output)
    timing = {"total_seconds": perf_counter() - started, "prediction_seconds": prediction_seconds}
    (RUNS / run_id / "run.json").write_text(
        json.dumps({"label": label, "timing": timing, "dataset": gold_label,
                    "dataset_sha256": dataset_sha256, "count": summary['gold_count'],
                    "method": 'baseline' if payload.get('baseline') is True else 'uploaded',
                    "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat()},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"summary": summary, "errors": errors, "label": label, "run_id": run_id,
            "timing": timing,
            "downloads": {name: f"/reports/{run_id}/{name}" for name in sorted(DOWNLOADS)}}


class Handler(BaseHTTPRequestHandler):
    def respond(self, value, status=200):
        self.send_bytes(json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

    def send_bytes(self, content, content_type, status=200, attachment=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")
        if attachment:
            self.send_header("Content-Disposition", f"attachment; filename=download; filename*=UTF-8''{quote(attachment)}")
        self.end_headers()
        self.wfile.write(content)

    def local_request(self):
        port = self.server.server_address[1]
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host") not in allowed:
            self.respond({"error": "請從本機網址開啟工具"}, 403)
            return False
        origin = self.headers.get("Origin")
        if origin and origin not in {f"http://{host}" for host in allowed}:
            self.respond({"error": "不接受其他網站的請求"}, 403)
            return False
        return True

    def do_GET(self):
        # Batch status is in memory and must stay readable while a method runs
        # (the running method holds operation_lock for its whole duration).
        if urlsplit(self.path).path in ("/api/run-all", "/api/run-all/models"):
            self.handle_batch_get()
            return
        with self.server.operation_lock:
            self.handle_get()

    def handle_batch_get(self):
        if not self.local_request():
            return
        query = parse_qs(urlsplit(self.path).query)
        job_id, method = query.get("id", [None])[0], query.get("method", [None])[0]
        try:
            if urlsplit(self.path).path == "/api/run-all/models":
                self.respond(batch_runs.model_choices())
            elif method:
                self.respond(batch_runs.get_result(job_id, method))
            else:
                self.respond({"job": batch_runs.get_job(job_id)})
        except (OSError, ValueError) as exc:
            self.respond({"error": str(exc)}, 404)

    def handle_get(self):
        if not self.local_request():
            return
        url = urlsplit(self.path)
        try:
            if url.path == "/api/info":
                sources = []
                for name in ("tickets", "dev", "history"):
                    path = ROOT / "data" / f"{name}.jsonl"
                    # Opening the workspace must not inspect the dev holdout.
                    count = None if name == "dev" else (sum(1 for _ in read_records(path)) if path.is_file() else 0)
                    sources.append({"name": name, "count": count, "available": path.is_file()})
                self.respond({"sources": sources, "default_output_dir": str(ROOT / "Solution/predictions"),
                              "devices": json.loads((ROOT / "data/devices.json").read_text(encoding="utf-8"))})
            elif url.path == "/api/experiments":
                self.respond(list_experiments(RUNS))
            elif url.path == "/api/training":
                job_id = parse_qs(url.query).get("id", [None])[0]
                self.respond(training_action("get_job", job_id) if job_id else {"jobs": training_action("list_jobs")})
            elif url.path == "/api/agent/jobs":
                job_id = parse_qs(url.query).get("id", [None])[0]
                self.respond(agent_jobs.get_job(job_id) if job_id else
                             {"jobs": agent_jobs.list_jobs(), "availability": agent_jobs.availability()})
            elif url.path == "/api/demos":
                job_id = parse_qs(url.query).get("id", [None])[0]
                self.respond(demo_jobs.get_job(job_id) if job_id else
                             {"catalog": demo_jobs.catalog(), "jobs": demo_jobs.list_jobs(),
                              "llm_ready": demo_jobs.llm_ready()})
            elif url.path == "/api/agent/report":
                job_id = parse_qs(url.query).get("id", [None])[0]
                folder = agent_jobs.directory(job_id)
                self.send_bytes((folder / "report.json").read_bytes(), "application/json; charset=utf-8",
                                attachment=f"agent-{job_id}.json")
            elif url.path == "/api/lookup":
                ids = parse_qs(url.query).get("id", [""])[0].split()
                if not ids or len(ids) > 30:
                    raise ValueError("請輸入 1～30 個 ticket_id，以空白分隔")
                index = build_index([p for name in ("tickets", "dev", "history")
                                     if (p := ROOT / "data" / f"{name}.jsonl").is_file()])
                self.respond({"results": {tid: index.get(tid, []) for tid in ids}})
            elif url.path.startswith("/reports/"):
                match = re.fullmatch(r"/reports/([0-9]{8}-[0-9]{6}-[a-f0-9]{8})/([a-z.]+)", url.path)
                if not match or match[2] not in DOWNLOADS | {"predictions.jsonl"}:
                    self.respond({"error": "找不到報告"}, 404)
                    return
                name = match[2]
                if name == "predictions.jsonl":
                    name = json.loads((RUNS / match[1] / "run.json").read_text(encoding="utf-8"))["filename"]
                self.send_bytes((RUNS / match[1] / match[2]).read_bytes(), "application/octet-stream", attachment=name)
            else:
                files = {"/": ("index.html", "text/html; charset=utf-8"),
                         "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                         "/style.css": ("style.css", "text/css; charset=utf-8")}
                if url.path not in files:
                    self.respond({"error": "找不到頁面"}, 404)
                    return
                name, content_type = files[url.path]
                self.send_bytes((WEB / name).read_bytes(), content_type)
        except FileNotFoundError:
            self.respond({"error": "找不到資料或報告檔案"}, 404)
        except (OSError, ValueError) as exc:
            self.respond({"error": str(exc)}, 400)

    def do_POST(self):
        with self.server.operation_lock:
            self.handle_post()

    def handle_post(self):
        if not self.local_request():
            return
        if self.path not in ("/api/evaluate", "/api/run", "/api/run-all", "/api/training", "/api/agent/jobs",
                             "/api/demos"):
            self.respond({"error": "找不到操作"}, 404)
            return
        try:
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                raise ValueError("請傳送 JSON")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                raise ValueError("檔案總量需介於 1 byte 與 16 MB 之間")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("請傳送 JSON object")
            if self.path == "/api/training":
                self.respond(training_action("start_job", payload), 202)
            elif self.path == "/api/agent/jobs":
                self.respond(agent_jobs.start_job(payload), 202)
            elif self.path == "/api/demos":
                self.respond(demo_jobs.start_job(payload), 202)
            elif self.path == "/api/run-all":
                self.respond(batch_runs.start_job(payload, RUNS, self.server.operation_lock), 202)
            else:
                self.respond(run_experiment(payload, RUNS) if self.path == "/api/run" else evaluate_upload(payload))
        except (OSError, ValueError, UnicodeError) as exc:
            self.respond({"error": str(exc)}, 400)


def main():
    parser = argparse.ArgumentParser(description="啟動 SILAB 開發輔助工具 UI")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    server = None
    # Idle browser preconnections must not block requests from other connections.
    for port in range(args.port, min(args.port + 20, 65536)):
        try:
            server = LocalHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError as exc:
            if exc.errno not in (48, 98, 10048):
                raise
    if server is None:
        parser.exit(1, "無法取得本機連接埠，請使用 --port 指定其他埠號。\n")
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"SILAB 開發輔助工具：{url}\n保留此視窗即可使用；按 Ctrl+C 結束。", flush=True)
    if not args.no_browser:
        threading.Timer(.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n工具已停止。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
