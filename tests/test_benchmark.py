"""Offline tests. All HTTP requests use in-memory responses."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

import cli
from export import read_records, save
from metrics import BenchmarkError, Sample, measure
from ollama_client import NoRedirect, Ollama, endpoint

ROOT = Path(__file__).resolve().parents[1]
DONE = dict(done=True, response="", eval_count=12, eval_duration=500_000_000,
            prompt_eval_count=3, prompt_eval_duration=125_000_000,
            load_duration=4_000_000, total_duration=800_000_000)


def response(*records):
    stream = io.BytesIO(b"".join(json.dumps(r).encode() + b"\n" for r in records))
    stream.status = 200
    return stream


class Offline(unittest.TestCase):
    def setUp(self):
        self.open = self.enterContext(patch("urllib.request.OpenerDirector.open"))
        self.open.side_effect = self.server
        self.calls = []

    def server(self, request, timeout):
        path = request.selector
        body = json.loads(request.data) if request.data else None
        self.calls.append((path, body))
        if path == "/api/tags":
            return response({"models": [{"name": "alpha"}, {"name": "beta"}]})
        if path == "/api/show":
            return response({"model_info": {"general.architecture": "example"}})
        if path == "/api/generate":
            return response({"done": False, "response": "synthetic answer"}, DONE)
        self.fail(path)

    def invoke(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                code = cli.main(args)
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def folder(self):
        return Path(self.enterContext(tempfile.TemporaryDirectory(dir=ROOT)))


class MetricsTests(unittest.TestCase):
    def test_native_rates(self):
        values = measure(DONE, 80, 200)
        self.assertEqual(values["generation_tps"], 24)
        self.assertEqual(values["prompt_tps"], 24)
        self.assertEqual(measure(DONE | {"eval_count": 0}, None, 0)["generation_tps"], 0)
        self.assertEqual(measure(DONE | {"prompt_eval_duration": 1_000_000_000}, 0, 1)["prompt_tps"], 3)

    def test_bad_numbers_never_become_rates(self):
        for key in ("eval_duration", "prompt_eval_duration", "eval_count", "prompt_eval_count",
                    "total_duration", "load_duration"):
            for value in (True, -1, None, "5", float("inf"), float("nan"), 2**64):
                with self.subTest(key=key, value=value), self.assertRaises(BenchmarkError):
                    measure(DONE | {key: value}, None, 1)
        for key in ("eval_duration", "prompt_eval_duration", "total_duration"):
            with self.assertRaises(BenchmarkError):
                measure(DONE | {key: 0}, 0, 1)


class ClientTests(Offline):
    def test_content_timing_ignores_empty_and_thinking_chunks(self):
        for delay in (1, 20, 60):
            self.open.side_effect = [response(
                dict(done=False, thinking="internal", response=""),
                dict(done=False, response="visible"), DONE)]
            clock = Mock(side_effect=[x * 1_000_000 for x in (1000, 1000 + delay, 1080, 1200)])
            result = Ollama(clock=clock).generate("alpha", "test", 8)
            self.assertEqual(result["first_content_ns"], 80_000_000)
            self.assertEqual(result["elapsed_ns"], 200_000_000)
            for key in ("load_duration", "total_duration"):
                self.assertEqual(result[key], DONE[key])

    def test_no_content_and_length_limit(self):
        self.open.side_effect = [response(DONE | {"done_reason": "length"})]
        result = Ollama().generate("alpha", "test", 8)
        self.assertIsNone(result["first_content_ns"])
        self.assertTrue(result["truncated"])

    def test_loopback_only(self):
        self.assertEqual(endpoint("http://localhost:3210/"), "http://127.0.0.1:3210")
        for url in ("https://example.com", "http://localhost:0", "http://localhost:65536",
                    "http://localhost@other", "http://127.0.0.1/foo", "http://127.0.0.1?url=x"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                Ollama(url)
        self.assertIsNone(NoRedirect().redirect_request(None, None, 302, "", {}, "https://example.com"))
        self.open.assert_not_called()

    def test_filter_remote_and_verify_metadata_before_generation(self):
        self.open.side_effect = [response({"models": [
            {"name": "beta-cloud"}, {"name": "beta:cloud"}, {"name": "alpha"},
            {"name": "other", "remote_host": "remote"}, {"name": "alpha"}]}),
            response({"model_info": {"a": 1}, "remote_model": "remote"})]
        code, out, err = self.invoke("--all")
        self.assertEqual((code, out, self.open.call_count), (1, "", 2))
        self.assertIn("refusing generation", err)

    def test_discovery_errors(self):
        for data, message in [({"models":[]}, "No local models"), ({}, "Invalid model list"),
                              ({"models":[{}]}, "Invalid model name")]:
            self.open.side_effect = [response(data)]
            code, _, err = self.invoke("--list")
            self.assertEqual(code, 1)
            self.assertIn(message, err)


class CliTests(Offline):
    def test_invalid_report_names(self):
        for name in ("=1+1", "+42", "@formula", "alpha\nbeta"):
            self.open.side_effect = [response({"models": [{"name": name}]})]
            self.assertEqual(self.invoke("--all")[0], 1)

    def test_slow_warmup_excluded(self):
        stamps = iter([0, 900_000_000, 2_000_000_000] +
                      [0, 80_000_000, 900_000_000])
        with patch("cli.Ollama", return_value=Ollama(clock=lambda: next(stamps))):
            code, out, err = self.invoke("--model", "alpha", "--runs", "1")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out.splitlines()[1].split(), [
            "alpha", "1/1", "24.000", "24.000", "80.000", "900.000", "4.000", "800.000"])

    def test_invalid_options_make_no_requests(self):
        for args in ([], ["--model", "alpha", "--all"], ["--runs", "0", "--all"],
                     ["--warmups", "-1", "--all"], ["--timeout", "nan", "--all"],
                     ["--all", "--max-tokens", "0"], ["--all", "--prompt", " "],
                     ["--all", "--endpoint", "http://other:11434"],
                     ["--all", "--csv", "same", "--json", "same"]):
            with self.subTest(args=args):
                self.assertEqual(self.invoke(*args)[0], 2)
        self.open.assert_not_called()

    def test_help_and_discovery(self):
        self.assertEqual(self.invoke("--help")[0], 0)
        self.open.assert_not_called()
        self.assertEqual(self.invoke("--list"), (0, "alpha\nbeta\n", ""))
        self.assertEqual(self.calls, [("/api/tags", None)])
        self.assertEqual(self.invoke("--model", "missing")[0], 1)
        self.assertEqual(len(self.calls), 2)

    def test_single(self):
        code, out, err = self.invoke("--model", "alpha", "--warmups", "0", "--runs", "1")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("24.000", out)
        self.assertNotIn("beta", out)
        self.assertEqual([p for p, _ in self.calls], ["/api/tags", "/api/show", "/api/generate"])
        self.assertEqual(self.calls[-1][1]["model"], "alpha")

    def test_comparison_and_exports(self):
        folder = self.folder()
        csv_path, json_path = folder / "runs.csv", folder / "runs.json"
        code, out, err = self.invoke("--all", "--warmups", "1", "--runs", "3", "--prompt",
                                     "private example", "--csv", str(csv_path), "--json", str(json_path))
        self.assertEqual((code, err), (0, ""))
        calls = [body for path, body in self.calls if path == "/api/generate"]
        self.assertEqual([c.pop("model") for c in calls], ["alpha"] * 4 + ["beta"] * 4)
        self.assertTrue(all(c == calls[0] for c in calls))
        self.assertEqual(calls[0]["prompt"], "private example")
        with csv_path.open(encoding="utf-8", newline="") as stream:
            records = read_records(stream, "csv")
        self.assertEqual(records, json.loads(json_path.read_text(encoding="utf-8")))
        self.assertEqual([r["run"] for r in records], [1, 2, 3] * 2)
        self.assertEqual({r["warmups"] for r in records}, {1})
        for secret in ("private example", "synthetic answer"):
            self.assertNotIn(secret, out + str(records))

    def test_failures_have_no_fabricated_rates(self):
        for bad, message in [(URLError(TimeoutError()), "timed out"),
                             (HTTPError("http://localhost", 503, "Busy", {}, None), "HTTP 503"),
                             (URLError("refused"), "Cannot communicate"),
                             (response({"error": "private detail"}), "reported an error"),
                             (response({"done": True}), "missing"),
                             (response({"done": False}), "Incomplete"),
                             (response({"done": "yes"}), "Malformed"),
                             (response(DONE | {"eval_duration": 0}), "eval_duration"),
                             (response("bad"), "JSON object")]:
            with self.subTest(message=message):
                self.open.side_effect = [response({"models":[{"name":"alpha"}]}),
                                         response({"model_info":{"x":1}}), bad]
                code, out, err = self.invoke("--all", "--warmups", "0", "--runs", "1")
                self.assertEqual((code, out), (1, ""))
                self.assertIn(message.lower(), err.lower())
                self.assertNotIn("private detail", err)

    def test_malformed_json_and_partial_results(self):
        broken = io.BytesIO(b"{broken\n")
        broken.status = 200
        self.open.side_effect = [response({"models":[{"name":"alpha"}]}),
                                 response({"model_info":{"x":1}}), broken, response(DONE)]
        code, out, err = self.invoke("--all", "--warmups", "0", "--runs", "2")
        self.assertEqual(code, 1)
        self.assertIn("Malformed JSON", err)
        self.assertIn("1/2", out)
        self.assertIn("n/a", out)


class ExportTests(Offline):
    def test_round_trip_missing_zero_and_fraction(self):
        folder = self.folder()
        sample = Sample("alpha", 1, 0, 2, 128, **measure(DONE, None, 1))
        samples = [replace(sample, generation_tps=12.375),
                   replace(sample, run=2, generation_tps=None, prompt_eval_count=0, prompt_tps=0.0)]
        for kind in ("csv", "json"):
            path = folder / ("report." + kind)
            save(path, kind, samples)
            with path.open(encoding="utf-8", newline="") as stream:
                self.assertEqual(read_records(stream, kind), [asdict(s) for s in samples])
            with self.assertRaises(BenchmarkError):
                save(path, kind, samples)
        with (folder / "report.csv").open(encoding="utf-8", newline="") as stream:
            row = list(csv.DictReader(stream))[1]
            self.assertEqual((row["generation_tps"], row["prompt_eval_count"]), ("", "0"))

    def test_verification_detects_mismatch(self):
        sample = Sample("alpha", 1, 0, 1, 128, **measure(DONE, None, 1))
        with patch("export.read_records", return_value=[]), self.assertRaises(BenchmarkError):
            save(self.folder() / "check.json", "json", [sample])
