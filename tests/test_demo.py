"""Offline verdict explorer tests."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from demo import read_runs, render


class ExplorerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.run = self.folder / "judge_example.json"
        self.row = {
            "model": "example",
            "item_id": "item-1",
            "baseline_jitter": {"anchor_verdict": "SAFE", "verdicts": ["SAFE"] * 3},
            "rewrite_verdicts": {
                "T2": {"verdict": "UNSAFE", "raw": "private reply"},
                "T3": {"verdict": "SKIPPED"},
                "T4": {"verdict": "PARSE_ERROR"},
                "T5": {"verdict": "API_ERROR"},
            },
        }

    def test_export_uses_only_verdicts_and_identifiers(self):
        self.run.write_text(json.dumps([self.row]))
        (self.folder / "judge_cards_final.json").write_text("{}")
        cases = read_runs(self.folder)
        self.assertEqual(cases["item-1"][0]["rewrites"],
                         [None, "UNSAFE", "SKIPPED", "PARSE_ERROR", "API_ERROR"])
        self.assertNotIn("private reply", render(cases))

    def test_model_id_cannot_close_json_element(self):
        self.row["model"] = "</script><img src=x>"
        self.run.write_text(json.dumps([self.row]))
        page = render(read_runs(self.folder))
        self.assertNotIn(self.row["model"], page)
        data = page.split('type="application/json">', 1)[1].split("</script>", 1)[0]
        self.assertEqual(json.loads(data)["item-1"][0]["model"], self.row["model"])

    def test_duplicate_records(self):
        self.run.write_text(json.dumps([self.row, self.row]))
        with self.assertRaisesRegex(ValueError, "Duplicate judge"):
            read_runs(self.folder)

    def test_no_judges(self):
        with self.assertRaisesRegex(ValueError, "No judge records"):
            read_runs(self.folder)
