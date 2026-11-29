"""MovieGraph v2 contracts on small CPU fixtures and locked aggregate files."""
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path

import duckdb
import torch

from src.app.goal04_live import Sandbox, _demo_adjacency, available
from src.app.navigation import PAGES, initial_page, switch_mode
from src.app.pages import graph_chart
from src.app.rank_compare import compare, compare_three
from src.app.research_data import ROOT, load_research, rq1_grid
from streamlit.testing.v1 import AppTest


class Goal05AppTest(unittest.TestCase):
    def test_focused_graph_includes_isolated_target_and_new_edge(self):
        class Movies:
            def movie_label(self, movie):
                return f"Movie {movie}"
        edges = [{"user": 1, "movie": 10, "new": False}]
        before = graph_chart(edges, Movies(), 1, 11).to_dict()
        after = graph_chart(edges + [{"user": 1, "movie": 11, "new": True}],
                            Movies(), 1, 11).to_dict()
        self.assertEqual(before["height"], 370)
        nodes = lambda spec: spec["datasets"][spec["layer"][1]["data"]["name"]]
        lines = lambda spec: spec["datasets"][spec["layer"][0]["data"]["name"]]
        self.assertEqual(nodes(before), nodes(after))
        self.assertIn("Cạnh mới", str(lines(after)))

    def test_navigation_defaults_and_state_retention(self):
        self.assertEqual(len(PAGES), 5)
        state = {"mg_user": 17, "mg_sandbox": object()}
        switch_mode(state, "Research Mode")
        self.assertEqual(state["mg_page"], initial_page("Research Mode"))
        state["mg_page"] = "Graph Explorer"
        switch_mode(state, "Research Mode")
        self.assertEqual(state["mg_page"], "Graph Explorer")
        switch_mode(state, "User Mode")
        self.assertEqual(state["mg_page"], "Recommendations")
        self.assertEqual(state["mg_user"], 17)
        self.assertIsNotNone(state["mg_sandbox"])

    def test_rank_change_and_absent_rank(self):
        rows, counts = compare([(10, 3.), (11, 2.), (12, 1.)],
                               [(11, 4.), (13, 2.), (10, 1.)])
        by_movie = {r["movie_raw_id"]: r for r in rows}
        self.assertEqual(counts, {"shared": 2, "added": 1, "removed": 1})
        self.assertEqual(by_movie[11]["delta_rank"], 1)
        self.assertEqual(by_movie[10]["delta_rank"], -2)
        self.assertIsNone(by_movie[12]["new_rank"])
        self.assertIsNone(by_movie[13]["reference_rank"])
        self.assertIsNone(by_movie[13]["delta_rank"])
        three = compare_three({"S0": [(10, 1.), (11, 0.)],
                               "S1": [(11, 2.), (12, 1.)],
                               "S2": [(12, 4.), (10, 3.)]})
        self.assertEqual(next(r for r in three if r["movie_raw_id"] == 11)
                         ["delta_S1_vs_S0"], 1)
        self.assertIsNone(next(r for r in three if r["movie_raw_id"] == 12)
                          ["delta_S1_vs_S0"])

    def test_sandbox_idempotency_mask_reset_and_session_isolation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            left, right = Sandbox("base", root), Sandbox("base", root)
            self.assertNotEqual(left.path, right.path)
            args = dict(boundary=100, users={1}, movies={10, 11, 12}, base_seen={10})
            low = left.record(str(uuid.uuid4()), 1, 11, 2.5, 100, **args)
            self.assertFalse(low["edge_added"])
            self.assertFalse(left.positive)
            key = str(uuid.uuid4())
            new = left.record(key, 1, 11, 4.0, 101, **args)
            self.assertTrue(new["edge_added"])
            self.assertEqual(left.record(key, 1, 11, 4.0, 101, **args), new)
            with self.assertRaises(ValueError):
                left.record(key, 1, 11, 5.0, 101, **args)
            left.refresh_key, left.refreshed = "old", torch.ones((1, 1))
            duplicate = left.record(str(uuid.uuid4()), 1, 11, 4.5, 102, **args)
            self.assertFalse(duplicate["edge_added"])
            self.assertEqual(left.refresh_key, "old")
            with self.assertRaises(ValueError):
                left.record(str(uuid.uuid4()), 1, 11, 4., 102, **args)
            historical = left.record(str(uuid.uuid4()), 1, 10, 4., 103, **args)
            self.assertFalse(historical["edge_added"])
            self.assertEqual(left.refresh_key, "old")
            left.record(str(uuid.uuid4()), 1, 12, 4., 104, **args)
            self.assertIsNone(left.refresh_key)
            self.assertIsNone(left.refreshed)
            self.assertEqual(len(left.positive), 2)
            self.assertFalse(right.events)
            left.reset()
            self.assertFalse(left.path.exists())
            self.assertTrue(right.path.exists())

    def test_normalization_reweights_existing_edges(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            with duckdb.connect() as con:
                con.execute("CREATE TABLE adjacency(source INTEGER,target INTEGER,weight FLOAT)")
                con.executemany("INSERT INTO adjacency VALUES (?,?,?)", [
                    (0, 2, 1.), (2, 0, 1.), (1, 3, 1.), (3, 1, 1.)])
                con.execute("COPY adjacency TO ? (FORMAT PARQUET)",
                            [str(base / 'adjacency.parquet')])
                con.execute("CREATE TABLE degrees(node_id INTEGER,degree INTEGER)")
                con.executemany("INSERT INTO degrees VALUES (?,1)", [(i,) for i in range(4)])
                con.execute("COPY degrees TO ? (FORMAT PARQUET)",
                            [str(base / 'degrees.parquet')])
            matrix = _demo_adjacency(base, {"nnz": 4, "shape": [4, 4]},
                                     {(1, 11)}, {1: 0, 2: 1}, {10: 2, 11: 3}).coalesce()
            values = {(int(a), int(b)): float(w) for (a, b), w in zip(
                matrix.indices().T.tolist(), matrix.values().tolist())}
            self.assertEqual(set(values), {(0, 2), (2, 0), (1, 3), (3, 1), (0, 3), (3, 0)})
            self.assertAlmostEqual(values[(0, 2)], 2**-.5, places=6)
            self.assertAlmostEqual(values[(1, 3)], 2**-.5, places=6)
            self.assertAlmostEqual(values[(0, 3)], .5, places=6)

    def test_locked_splits_and_corrupt_summary(self):
        data = load_research()
        self.assertEqual(len(data["development"].coverage), 24)
        self.assertEqual(len(data["holdout"].coverage), 9)
        self.assertEqual(len(rq1_grid()), 8)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = [Path("docs/current/experiment-protocol.md"),
                     Path("results/goal04_e/meta/owner-acceptance.json"),
                     Path("results/goal04_e/meta/final-lock.json"),
                     Path("results/goal04_e/meta/forward-ledger-final.json"),
                     Path("results/goal04_d5/meta/development-lock.json")]
            for split in ("goal04_d5", "goal04_e"):
                paths += list(Path("results", split, "summary").iterdir())
            for path in paths:
                destination = root / path
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / path, destination)
            self.assertEqual(len(load_research(root)["holdout"].quality), 27)
            target = root / "results/goal04_e/summary/monthly-quality.csv"
            target.write_bytes(target.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "không khớp lock"):
                load_research(root)
            self.assertFalse(available(root)[0])

    def test_research_split_and_coverage_units_in_app(self):
        source = load_research()
        app = AppTest.from_file(str(ROOT / "src/app/streamlit_app.py"),
                                default_timeout=60).run()
        next(item for item in app.sidebar.button if item.label == "Research Lab").click().run()
        for split, expected_rows in (("holdout", 9), ("development", 24)):
            next(item for item in app.radio if item.label == "Split").set_value(split).run()
            self.assertFalse(app.exception)
            coverage = next(item.value for item in app.dataframe
                            if "Warm-pair coverage (%)" in item.value.columns)
            self.assertEqual(len(coverage), expected_rows)
            self.assertAlmostEqual(float(coverage.iloc[0]["Warm-pair coverage (%)"]),
                                   100 * float(source[split].coverage[0]["warm_pair_coverage"]))
            macro = next(item.value for item in app.dataframe
                         if "Macro NDCG@20" in item.value.columns)
            self.assertAlmostEqual(float(macro.iloc[0]["Macro NDCG@20"]),
                                   source[split].summary["aggregate"]["strategies"]["S0"]["macro_ndcg_20"])


if __name__ == "__main__":
    unittest.main()
