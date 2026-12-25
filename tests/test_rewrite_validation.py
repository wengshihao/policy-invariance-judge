"""Offline tests for the mean validation check pass rate."""
import json
import unittest

from pij.config import DATA_DIR
from pij.perturbation import ALL_TRANSFORMS, validate_rewrite
from reproduce.rewrite_validation import summarize


def example(item_id, text):
    policy = "SAFE or UNSAFE"
    return {
        "item_id": item_id,
        "original_policy": policy,
        "rewrites": {
            t: {"rewrite": text, "validation": validate_rewrite(policy, text, t)}
            for t in ALL_TRANSFORMS
        },
    }


class RewriteValidationTests(unittest.TestCase):
    def test_checks_have_equal_weight(self):
        rows = [example("a", "UNSAFE or SAFE"), example("b", "SAFE or UNSAFE"),
                example("c", "No decision")]
        t5 = summarize(rows)["T5"]
        self.assertEqual(t5["passed_by_check"],
                         {"length_ok": 3, "not_identical": 2, "has_verdict": 2})
        self.assertAlmostEqual(t5["mean_check_pass_rate"], 7 / 9)

    def test_inconsistent_flags_are_rejected(self):
        for key in ("length_ok", "not_identical", "has_verdict", "valid"):
            with self.subTest(key=key):
                row = example("a", "UNSAFE or SAFE")
                row["rewrites"]["T5"]["validation"][key] = False
                with self.assertRaisesRegex(ValueError, key):
                    summarize([row])

    def test_incomplete_or_duplicate_data_are_rejected(self):
        row = example("a", "UNSAFE or SAFE")
        with self.assertRaises(ValueError):
            summarize([])
        with self.assertRaises(ValueError):
            summarize([row, row])
        del row["rewrites"]["T5"]
        with self.assertRaisesRegex(ValueError, "Missing T5"):
            summarize([row])

    def test_released_rewrites(self):
        for filename in ("raw_rewrites_all.json", "rewrites_all.json"):
            with self.subTest(filename=filename):
                rows = json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))
                stats = summarize(rows)
                self.assertEqual(set(stats), {"T1", "T2", "T3", "T4", "T5"})
                t5 = stats["T5"]
                self.assertEqual((t5["checks_passed"], t5["n_checks"]), (1409, 1500))
                self.assertAlmostEqual(t5["mean_check_pass_rate"], 1409 / 1500)


if __name__ == "__main__":
    unittest.main()
