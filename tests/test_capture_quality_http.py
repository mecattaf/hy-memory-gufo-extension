"""Exercise the capture client against a local mock, without a model server."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools/capture_quality_http.py"


class CaptureQualityHttp(unittest.TestCase):
    def test_exact_capture_and_admission_guards(self):
        received = []
        raw_response = ('{ "choices": [ {"message":{"content":"Café\\n[]",'
                        '"reasoning_content":"separate reasoning"}, '
                        '"finish_reason":"stop"} ], "usage": {"completion_tokens":3} }\n').encode()

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append(self.rfile.read(int(self.headers["Content-Length"])))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw_response)))
                self.end_headers()
                self.wfile.write(raw_response)

            def log_message(self, *_):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                provenance = directory / "provided.json"
                provenance_raw = (b'{ "runtime": "mock-only", "not_a_model_run": true, '
                                  b'"native_server_controls": ["--reasoning", "off"] }\n')
                provenance.write_bytes(provenance_raw)
                output = directory / "capture"
                command = [sys.executable, str(TOOL), "--endpoint",
                           f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                           "--model", "mock-only", "--provenance", str(provenance),
                           "--out", str(output)]
                result = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(len(received), 8)
                corpus = json.loads((TOOL.parents[1] / "tests/quality/sdk-v1/requests.json").read_bytes())
                report = json.loads((output / "capture.json").read_bytes())
                self.assertEqual((output / "provenance.json").read_bytes(), provenance_raw)
                self.assertEqual(report["supplied_provenance_sha256"],
                                 hashlib.sha256(provenance_raw).hexdigest())
                for case, sent, receipt in zip(corpus, received, report["cases"], strict=True):
                    case_directory = output / case["name"]
                    self.assertEqual((case_directory / "request.json").read_bytes(), sent)
                    self.assertEqual((case_directory / "response.body").read_bytes(), raw_response)
                    self.assertEqual(receipt["response_sha256"], hashlib.sha256(raw_response).hexdigest())
                    parsed = json.loads(sent)
                    self.assertEqual(parsed["messages"], case["messages"])
                    self.assertEqual({k: parsed[k] for k in ("max_tokens", "temperature", "top_p", "seed")},
                                     {"max_tokens": 2000, "temperature": 0, "top_p": 1, "seed": 0})
                    self.assertFalse(parsed["stream"])
                    self.assertNotIn("reasoning", parsed)
                    self.assertNotIn("reasoning_effort", parsed)
                    self.assertNotIn("chat_template_kwargs", parsed)
                    self.assertEqual(receipt["content"], "Café\n[]")
                    self.assertEqual(receipt["reasoning_content"], "separate reasoning")
                    self.assertEqual(receipt["reasoning_content_sha256"],
                                     hashlib.sha256(b"separate reasoning").hexdigest())
                    self.assertEqual(case_directory.stat().st_mode & 0o777, 0o700)
                    self.assertEqual((case_directory / "response.body").stat().st_mode & 0o777, 0o600)
                repeated = subprocess.run(command, capture_output=True, text=True)
                self.assertNotEqual(repeated.returncode, 0)
                self.assertIn("File exists", repeated.stderr)
                for overrides in ('{"messages":[]}', '{"model":"other"}',
                                  '{"logit_bias":{"1":100}}', '{"frequency_penalty":2}',
                                  '{"response_format":{"type":"json_object"}}'):
                    denied = command.copy()
                    denied[denied.index("--out") + 1] = str(directory / "must-not-exist")
                    denied.extend(["--extra-body", overrides])
                    rejected = subprocess.run(denied, capture_output=True, text=True)
                    self.assertNotEqual(rejected.returncode, 0)
                    self.assertIn("cannot override", rejected.stderr)
                    self.assertFalse((directory / "must-not-exist").exists())
                self.assertEqual(len(received), 8, "guard failure sent an extra request")
                controlled = command.copy()
                controlled[controlled.index("--out") + 1] = str(directory / "explicit-controls")
                controls = {"reasoning_effort": "none", "reasoning": {"enabled": False},
                            "chat_template_kwargs": {"reasoning_effort": "no_think", "enable_thinking": False},
                            "cache_prompt": False}
                controlled.extend(["--extra-body", json.dumps(controls)])
                captured = subprocess.run(controlled, capture_output=True, text=True)
                self.assertEqual(captured.returncode, 0, captured.stderr)
                self.assertEqual(len(received), 16)
                for raw in received[8:]:
                    wire = json.loads(raw)
                    self.assertEqual({key: wire[key] for key in controls}, controls)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
