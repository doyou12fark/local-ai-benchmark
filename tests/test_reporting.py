from dataclasses import replace

from metrics import Sample, measure
from reporting import render, summary
from tests.test_benchmark import DONE, Offline, response


class Reports(Offline):
    def test_ranking_and_ties(self):
        s = Sample("alpha", 1, 0, 1, 128, **measure(DONE, 0, 200))
        rows = summary([s, replace(s, model="beta"), replace(s, model="gamma", generation_tps=1)],
                       ["gamma", "beta", "alpha", "missing"], 1)
        self.assertEqual([(r["model"], r["rank"]) for r in rows],
                         [("alpha", 1), ("beta", 1), ("gamma", 3), ("missing", None)])
        self.assertEqual(rows[0]["first"], 0)
        self.assertIsNone(summary([s], ["alpha"], 2)[0]["rank"])

    def test_limit_or_invisible_excluded_and_escaped(self):
        s = Sample("<script>", 1, 0, 1, 128, **measure(DONE, 1, 200))
        for sample in (replace(s, truncated=True), replace(s, first_content_ns=None)):
            rows = summary([sample], [sample.model], 1)
            self.assertIsNone(rows[0]["rank"])
            page = render(rows, s)
            self.assertIn("&lt;script&gt;", page)
            self.assertNotIn("<script>", page)

    def test_thinking_only_no_retry(self):
        self.open.side_effect = [
            response({"models": [{"name": "alpha"}]}),
            response({"model_info": {"architecture": "mock"}}),
            response({"done": False, "thinking": "private", "response": "  "},
                     DONE | {"done_reason": "length"})]
        path = self.folder() / "report.html"
        code, out, err = self.invoke("--all", "--warmups", "0", "--runs", "1",
                                     "--html", str(path))
        self.assertEqual((code, err, self.open.call_count), (0, "", 3))
        self.assertIn("unranked", out)
        page = path.read_text(encoding="utf8")
        self.assertIn("Unranked", page)
        self.assertIn('data-label="Status"', page)
        self.assertNotIn("warm-up(s) ?", page)
        self.assertIn("without visible text", page)
        self.assertIn("--max-tokens", page)
        self.assertNotIn("private", page)
        self.assertNotIn("autumn", page)
        self.assertEqual(self.invoke("--all", "--html", str(path))[0], 2)
        self.assertEqual(self.open.call_count, 3)

    def test_collisions(self):
        self.assertEqual(self.invoke("--all", "--html", "x", "--csv", "x")[0], 2)
        self.open.assert_not_called()
