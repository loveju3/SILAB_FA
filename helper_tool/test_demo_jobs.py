"""Design-walkthrough jobs: whitelisted demos only, history only, logs kept per run."""
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from helper_tool import demo_jobs as jobs, ui_server

HISTORY = jobs.ROOT / "data/history.jsonl"


class DemoJobsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        patcher = patch.object(jobs, "REGISTRY", Path(temp.name) / "demos")
        patcher.start()
        self.addCleanup(patcher.stop)

    def wait(self, job_id, limit=90):
        deadline = time.monotonic() + limit
        while time.monotonic() < deadline:
            job = jobs.get_job(job_id)
            if job["state"] in jobs.TERMINAL:
                return job
            time.sleep(.2)
        self.fail("試跑沒有在時限內結束")

    def test_catalog_lists_every_demo_script_with_its_focus(self):
        rows = jobs.catalog()
        self.assertEqual([r["section"] for r in rows], [str(i) for i in range(1, 9)])
        for row in rows:
            self.assertTrue(row["available"], row["file"])
            self.assertTrue(row["summary"] and row["focus"], row["id"])

    def test_invalid_payloads_rejected_before_creating_jobs(self):
        for payload in ({}, {"demos": []}, {"demos": ["split", "split"]}, {"demos": ["../ask.py"]},
                        {"demos": ["split"], "command": "rm"}, {"demos": ["split"], "history": "data/dev.jsonl"},
                        {"demos": ["split"], "ticket": "T1; ls"}, {"demos": ["split"], "method": "rules"},
                        {"demos": ["pipeline"], "method": "anything"}, {"demos": ["split"], "llm": True},
                        {"demos": ["split", "pipeline"], "ticket": "T00040"}, {"demos": ["agent"], "llm": "yes"}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                jobs.start_job(payload)
        self.assertFalse(jobs.REGISTRY.exists())

    def test_command_only_passes_whitelisted_options(self):
        command = jobs.command_for("pipeline", "T00040", "bge-finetuned", True)
        self.assertEqual(command[2], str(jobs.DEMOS / "demo_03_pipeline.py"))
        self.assertEqual(command[3:], ["--ticket", "T00040", "--method", "bge-finetuned"])
        self.assertNotIn("--history", jobs.command_for("agent", llm=True))

    def test_unfinished_job_without_worker_becomes_interrupted(self):
        folder = jobs.directory("20261127-120000-000000-abcdef12")
        folder.mkdir(parents=True)
        jobs.save(folder / "status.json", {"job_id": folder.name, "state": "running", "created_at": "x",
                                           "message": "", "options": {}, "runs": []})
        self.assertEqual(jobs.get_job(folder.name)["state"], "interrupted")
        for value in (None, "../x", folder.name + "/.."):
            with self.assertRaises(ValueError):
                jobs.directory(value)

    @unittest.skipUnless(HISTORY.is_file(), "需要 data/history.jsonl")
    def test_real_runs_keep_logs_and_sections(self):
        job = jobs.start_job({"demos": ["pipeline"], "ticket": "T00126", "method": "rules"})
        with self.assertRaisesRegex(ValueError, "進行中"):
            jobs.start_job({"demos": ["split"]})
        job = self.wait(job["job_id"])
        self.assertEqual(job["state"], "completed", job["runs"][0]["log"][-500:])
        run = job["runs"][0]
        self.assertEqual(run["exit_code"], 0)
        self.assertIn("--ticket T00126 --method rules", run["command"])
        self.assertIn("=== 6. duplicate 索引 ===", run["log"])
        self.assertIn("逐步重算一致         True", run["log"])
        self.assertEqual(jobs.list_jobs()[0]["demos"], ["pipeline"])

    @unittest.skipUnless(HISTORY.is_file(), "需要 data/history.jsonl")
    def test_failing_demo_is_reported_with_its_log(self):
        job = self.wait(jobs.start_job({"demos": ["pipeline"], "ticket": "T99999"})["job_id"])
        self.assertEqual(job["state"], "failed")
        self.assertNotEqual(job["runs"][0]["exit_code"], 0)
        self.assertIn("T99999", job["runs"][0]["log"])


class DemoHTTPTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        patcher = patch.object(jobs, "REGISTRY", Path(temp.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.server = ui_server.LocalHTTPServer(("127.0.0.1", 0), ui_server.Handler)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 3)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def test_page_and_catalog_endpoint(self):
        with urlopen(self.url + "/") as response:
            self.assertIn(b'id="page-demos"', response.read())
        with urlopen(self.url + "/api/demos") as response:
            data = json.load(response)
        self.assertEqual(len(data["catalog"]), 8)
        self.assertEqual(data["jobs"], [])

    def test_bad_payload_and_cross_origin_rejected(self):
        for origin, expected in ((None, 400), ("https://example.invalid", 403)):
            headers = {"Content-Type": "application/json"}
            if origin:
                headers["Origin"] = origin
            request = Request(self.url + "/api/demos", data=b'{"demos":["../../ask.py"]}', headers=headers)
            with self.assertRaises(HTTPError) as error:
                urlopen(request)
            self.assertEqual(error.exception.code, expected)


if __name__ == "__main__":
    unittest.main()
