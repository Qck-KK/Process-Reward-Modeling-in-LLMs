import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEACHER_DIR = os.path.join(ROOT, "experiments", "teacher_labels")
sys.path.insert(0, TEACHER_DIR)

from calc_check import calc_first_error, wrong_annotation  # noqa: E402
from make_sets import variant_labels  # noqa: E402
from teacher import (  # noqa: E402
    build_messages,
    first_error_from_labels,
    labels_from_first_error,
    majority,
    parse_first_error,
)


class FakeTeacher(BaseHTTPRequestHandler):
    """OpenAI-style server: thinks out loud, then says step 2 is wrong."""

    def log_message(self, *args):
        pass

    def _send(self, body):
        data = json.dumps(body).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send({"data": [{"id": "fake-teacher"}]})

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        json.loads(self.rfile.read(length))
        content = '<think>{"first_error": 9} is a guess</think>\n{"first_error": 2}'
        self._send({"choices": [{"message": {"content": content}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5}})


class TeacherParsingTest(unittest.TestCase):
    def test_parse_first_error(self):
        self.assertEqual(parse_first_error('{"first_error": 3}', 5), 2)
        self.assertEqual(parse_first_error('{"first_error": -1}', 5), -1)
        self.assertIsNone(parse_first_error('{"first_error": 6}', 5))
        self.assertIsNone(parse_first_error("no json here", 5))
        self.assertEqual(parse_first_error('<think>{"first_error": 1}</think>{"first_error": 4}', 5), 3)

    def test_labels_round_trip(self):
        self.assertEqual(labels_from_first_error(-1, 3), [1, 1, 1])
        self.assertEqual(labels_from_first_error(1, 4), [1, 0, 0, 0])
        self.assertEqual(first_error_from_labels([1, 0, 0, 0]), 1)
        self.assertEqual(first_error_from_labels([1, 1]), -1)

    def test_majority(self):
        self.assertEqual(majority([2, 2, -1]), (2, 2))
        self.assertEqual(majority([None, -1, 3]), (-1, 1))
        self.assertEqual(majority([None]), (None, 0))

    def test_prompt_numbers_steps_once(self):
        user = build_messages("Q?", ["Step 1: a", "Step 2: b"])[1]["content"]
        self.assertIn("Step 1: a", user)
        self.assertNotIn("Step 1: Step 1:", user)


class CalcAndSetsTest(unittest.TestCase):
    def test_calc_check(self):
        self.assertTrue(wrong_annotation("so 65 * 45 = <<65*45=2975>>2975 kg"))
        self.assertFalse(wrong_annotation("4500 + 2925 = <<4500+2925=7425>>7425"))
        self.assertFalse(wrong_annotation("2/3 of 16 is <<2/3*16=10.67>>10.67"))
        self.assertFalse(wrong_annotation("<<x+1=3>> is not arithmetic"))
        self.assertEqual(calc_first_error(["<<1+1=2>>", "<<2*3=7>>", "<<1+1=3>>"]), 1)

    def test_variant_labels(self):
        row = {"steps": ["<<1+1=2>>", "<<2*3=7>>", "done"], "mc_labels": [1, 1, 1],
               "mc_first_error": -1, "teacher_first_error": 2}
        self.assertEqual(variant_labels(row, "mc"), [1, 1, 1])
        self.assertEqual(variant_labels(row, "teacher"), [1, 1, 0])
        self.assertEqual(variant_labels(row, "teacher_calc"), [1, 0, 0])
        self.assertIsNone(variant_labels(row, "agree"))
        row["teacher_first_error"] = -1
        self.assertEqual(variant_labels(row, "agree"), [1, 1, 1])


class LabelStepsEndToEndTest(unittest.TestCase):
    def test_label_and_resume(self):
        server = HTTPServer(("127.0.0.1", 0), FakeTeacher)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = "http://127.0.0.1:{0}".format(server.server_address[1])
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out = os.path.join(tmp, "labels.jsonl")
                cmd = [sys.executable, os.path.join(TEACHER_DIR, "label_steps.py"),
                       "--input", os.path.join(ROOT, "data", "dummy_train.jsonl"),
                       "--out", out, "--n", "6", "--task", "", "--base_url", url]
                subprocess.run(cmd + ["--limit", "4"], check=True, capture_output=True)
                subprocess.run(cmd, check=True, capture_output=True)
                with open(out, encoding="utf-8") as f:
                    rows = [json.loads(line) for line in f]
                self.assertEqual(len(rows), 6)
                self.assertEqual(len({r["id"] for r in rows}), 6)
                self.assertEqual(sum(0 in r["mc_labels"] for r in rows), 3)
                for r in rows:
                    self.assertEqual(r["teacher_first_error"], 1)
                    self.assertEqual(r["teacher_labels"],
                                     labels_from_first_error(1, len(r["steps"])))
                    self.assertEqual(r["teacher"], "fake-teacher")
        finally:
            server.shutdown()


if __name__ == "__main__":
    unittest.main()
