import contextlib
import io
import json
from math import log2
import tempfile
import unittest
import warnings
from pathlib import Path

from rankmill import Index, Recipe
from rankmill.experiment import compare, metrics, tune


class RankingTests(unittest.TestCase):
    def test_order_and_weight(self):
        index = Index({"a": {"text": "red"}, "b": {"title": "red", "text": ""}})
        self.assertEqual(index.search("Red"), ["a", "b"])
        self.assertEqual(index.search("red", Recipe(title=3), k=1), ["b"])
        self.assertEqual(index.search("blue"), [])
        self.assertEqual(index.search("red", k=0), [])

    def test_empty_index_search_is_quiet(self):
        # Index is public API: an empty one must not leak numpy
        # warnings (mean of empty slice, invalid scalar divide).
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            index = Index({})
            self.assertEqual(index.search("cat"), [])
            self.assertEqual(index.search("cat", k=0), [])

    def test_index_rejects_invalid_document_text_fields(self):
        invalid = [
            ({"doc-7": {"title": "cat"}}, ValueError, "doc-7.*text"),
            ({"doc-8": {"text": 123}}, TypeError, "doc-8.*text"),
            ({"doc-9": {"text": "cat", "title": None}}, TypeError, "doc-9.*title"),
        ]
        for docs, error, message in invalid:
            with self.subTest(docs=docs):
                with self.assertRaisesRegex(error, message):
                    Index(docs)

        # A missing title is optional and remains equivalent to an empty title.
        self.assertEqual(Index({"a": {"text": "cat"}}).search("cat"), ["a"])

    def test_search_and_prepare_reject_non_string_queries(self):
        index = Index({"a": {"text": "cat"}})
        for query in (None, b"cat", 123):
            with self.subTest(query=query):
                with self.assertRaisesRegex(TypeError, "query must be a string"):
                    index.search(query)
                with self.assertRaisesRegex(TypeError, "query must be a string"):
                    index.prepare(query)

    def test_recipe_rejects_invalid_values(self):
        invalid = [
            ({"k1": float("nan")}, "k1"),
            ({"k1": float("inf")}, "k1"),
            ({"k1": 0}, "k1"),
            ({"k1": -1}, "k1"),
            ({"b": -0.1}, "b"),
            ({"b": 1.5}, "b"),
            ({"b": float("nan")}, "b"),
            ({"title": -1}, "title"),
            ({"title": float("-inf")}, "title"),
            ({"rarity": -0.5}, "rarity"),
            ({"coverage": -1}, "coverage"),
        ]
        for kwargs, field in invalid:
            with self.subTest(**kwargs):
                with self.assertRaisesRegex(ValueError, f"recipe {field} "):
                    Recipe(**kwargs)

    def test_recipe_accepts_valid_edge_values(self):
        self.assertEqual(Recipe().k1, 1.2)
        recipe = Recipe(k1=2.5, b=0, title=0, rarity=2, coverage=2)
        self.assertEqual((recipe.b, recipe.title, recipe.coverage), (0, 0, 2))
        self.assertEqual(Recipe(b=1).b, 1)

    def test_ties_keep_insertion_order_at_the_cutoff(self):
        from rankmill.formulas import BASE, compile_score

        ids = ["h", "k", "a", "c", "j", "b", "g", "f", "l", "e", "d", "i"]
        index = Index({key: {"text": "lake"} for key in ids})
        for name, args in [("default", ()), ("compiled", (compile_score(BASE),))]:
            with self.subTest(scorer=name):
                self.assertEqual(index.search("lake", *args), ids[:10])
                self.assertEqual(index.search("lake", *args, k=3), ids[:3])

    def test_metrics_count_each_document_once(self):
        self.assertEqual(metrics(["a", "a"], {"a": 1}), (1, 1))

    def test_metrics_keep_ranks_after_a_repeat(self):
        score, recall = metrics(["a", "a", "b"], {"a": 3, "b": 1})
        self.assertAlmostEqual(score, (3 + 1 / log2(4)) / (3 + 1 / log2(3)))
        self.assertEqual(recall, 1)

    def test_metrics_do_not_promote_rank_eleven_after_repeats(self):
        score, recall = metrics(["a"] * 10 + ["b"], {"a": 1, "b": 1})
        self.assertAlmostEqual(score, 1 / (1 + 1 / log2(3)))
        self.assertEqual(recall, 0.5)

    def test_metrics(self):
        score, recall = metrics(["wrong", "a"], {"a": 1})
        self.assertAlmostEqual(score, 0.6309297536)
        self.assertEqual(recall, 1)
        self.assertEqual(metrics([], {"a": 1}), (0, 0))
        self.assertEqual(metrics(["a", "b"], {"a": 2, "b": 1}), (1, 1))

    def test_metrics_without_positive_labels_is_zero(self):
        # No judgments, or every grade 0: no ranking signal, no crash.
        self.assertEqual(metrics(["a"], {}), (0.0, 0.0))
        self.assertEqual(metrics(["a", "b"], {"a": 0, "b": 0}), (0.0, 0.0))
        # Queries with positives are unchanged.
        score, recall = metrics(["a"], {"a": 2})
        self.assertAlmostEqual(score, 1.0)
        self.assertEqual(recall, 1)

    def test_top_rejects_non_integer_k(self):
        index = Index({"a": {"text": "red"}})
        for bad in (2.5, True, "3"):
            with self.subTest(k=bad):
                with self.assertRaisesRegex(ValueError, "k must be a whole number"):
                    index.search("red", k=bad)
        # Zero, negative and positive whole numbers behave as before.
        self.assertEqual(index.search("red", k=0), [])
        self.assertEqual(index.search("red", k=-1), [])
        self.assertEqual(index.search("red", k=1), ["a"])

    def test_metrics_use_graded_relevance_at_rank_ten(self):
        labels = {"low": 1, "high": 3}
        fillers = [f"unjudged-{i}" for i in range(9)]
        ideal_dcg = 3 + 1 / log2(3)  # high at rank 1, low at rank 2

        for rank, dcg, expected_recall in [
            (11, 1, 0.5),
            (10, 1 + 3 / log2(11), 1.0),
        ]:
            with self.subTest(high_grade_rank=rank):
                ranked = ["low", *fillers]
                ranked.insert(rank - 1, "high")
                ndcg, recall = metrics(ranked, labels)
                self.assertAlmostEqual(ndcg, dcg / ideal_dcg, places=12)
                self.assertEqual(recall, expected_recall)


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = self.root / "run"
        for filename, data in [
            ("corpus", ["red", "blue"]),
            ("queries", ["red", "<script>blue</script>"]),
        ]:
            rows = [
                json.dumps({"_id": str(i), "text": value})
                for i, value in enumerate(data)
            ]
            (self.root / f"{filename}.jsonl").write_text("\n".join(rows))
        (self.root / "qrels").mkdir()
        self.header = "query-id\tcorpus-id\tscore\n"
        (self.root / "qrels/train.tsv").write_text(self.header + "0\t0\t1\n")

    def test_resume_without_test_labels(self):
        tune(self.root, self.run, 2, 42)
        tune(self.root, self.run, 6, 42)
        tune(self.root, self.root / "reference", 6, 42)

        def results(folder):
            run = json.loads((folder / "run.json").read_text())
            return [(row["recipe"], row["ndcg"]) for row in run["trials"]]

        self.assertEqual(results(self.run), results(self.root / "reference"))
        with self.assertRaises(ValueError):
            tune(self.root, self.run, 8, 9)

    def test_holdout_and_escaping(self):
        tune(self.root, self.run, 1, 42)
        test = self.root / "qrels/test.tsv"
        test.write_text(self.header + "0\t1\t1\n")
        with self.assertRaisesRegex(ValueError, "overlapping"):
            compare(self.root, self.run)
        test.write_text(self.header + "1\t1\t1\n")
        compare(self.root, self.run)
        self.assertIn("&lt;script&gt;blue", (self.run / "report.html").read_text())

    def test_search_limit_option(self):
        import subprocess
        import sys

        tune(self.root, self.run, 1, 42)
        base = [
            sys.executable, "-m", "rankmill", "search",
            str(self.root), "red blue", "--out", str(self.run),
        ]
        full = subprocess.run(base, capture_output=True, text=True)
        self.assertEqual(full.returncode, 0, full.stderr)
        self.assertEqual(len(full.stdout.splitlines()), 2)
        limited = subprocess.run(base + ["--limit", "1"], capture_output=True, text=True)
        self.assertEqual(limited.returncode, 0, limited.stderr)
        self.assertEqual(len(limited.stdout.splitlines()), 1)
        jsonl = subprocess.run(
            base + ["--limit", "1", "--jsonl"], capture_output=True, text=True
        )
        self.assertEqual(jsonl.returncode, 0, jsonl.stderr)
        self.assertEqual(len(jsonl.stdout.splitlines()), 1)
        for bad in ("0", "-1"):
            with self.subTest(bad=bad):
                result = subprocess.run(
                    base + ["--limit", bad], capture_output=True, text=True
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("--limit", result.stderr)

    def test_search_reports_no_results(self):
        # Covers the CLI search path (rankmill.__main__), the only one
        # left: the duplicate experiment.search was removed in #57.
        from rankmill.__main__ import _search_text

        tune(self.root, self.run, 1, 42)

        def run_search(query):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                _search_text(self.root, self.run, query)
            return out.getvalue()

        self.assertIn("No matching documents for query", run_search("green"))
        self.assertIn("query is empty", run_search(""))
        self.assertIn("query is empty", run_search("   "))
        # A matching query keeps the current tab-separated format.
        self.assertEqual(run_search("red"), "0\tred\n")

    def test_overnight_resume_and_export(self):
        from runpy import run_path

        from rankmill.night import overnight

        (self.root / "qrels/test.tsv").write_text(self.header + "1\t1\t1\n")
        overnight(self.root, self.run, 1e-12, None, 42)
        history = self.run / "history.json"
        self.assertEqual(len(json.loads(history.read_text())["trials"]), 1)
        overnight(self.root, self.run, 1, 12, 42)
        run = json.loads(history.read_text())
        self.assertEqual(len(run["trials"]), 12)
        self.assertEqual(run["best"], run["trials"][0]["recipe"])
        scorer = run_path(str(self.run / "best.py"))["score"]
        self.assertEqual(Index({"a": {"text": "red"}}).search("red", scorer), ["a"])
        with self.assertRaisesRegex(ValueError, "seed"):
            overnight(self.root, self.run, 1, 13, 43)

    def test_generated_formulas(self):
        from itertools import product

        from rankmill.formulas import BASE, FREQUENCY, POOL, WEIGHT, compile_score

        index = Index(
            {"a": {"title": "hello", "text": "world"}, "b": {"text": "world"}}
        )
        self.assertEqual(
            index.search("hello world"),
            index.search("hello world", compile_score(BASE)),
        )
        for ops in product(FREQUENCY, WEIGHT, POOL):
            scorer = compile_score(BASE[:5] + ops)
            self.assertEqual(index.search("hello world", scorer), ["a", "b"])
        with self.assertRaises(ValueError):
            compile_score(BASE[:-1] + ("invalid",))
