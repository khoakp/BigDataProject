"""Small CPU checks for EXP-03 phase timing and unchanged graph semantics."""
import tempfile
import unittest
from pathlib import Path

import duckdb

from src.benchmarking.exp01 import case_inputs, prepare_history
from src.benchmarking.exp03 import equivalent, measure
from src.benchmarking.exp03_sequential import incremental, run
from src.ingest.replay import slice_events


class Exp03Test(unittest.TestCase):
    def test_timers_and_exact_pair(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "canonical.parquet"
            with duckdb.connect() as con:
                con.execute("CREATE TABLE e(event_id BIGINT,event_ts BIGINT,user_raw_id BIGINT,"
                            "movie_raw_id BIGINT,rating FLOAT,source_row_id BIGINT)")
                con.executemany("INSERT INTO e VALUES (?,?,?,?,?,?)", [
                    (0, 1, 1, 10, 5.0, 0), (1, 2, 1, 11, 4.0, 1),
                    (2, 3, 2, 10, 2.0, 2), (3, 4, 2, 11, 5.0, 3)])
                con.execute(f"COPY e TO '{source.as_posix()}' (FORMAT PARQUET)")
            history = prepare_history(source, root / "history", 3)
            combined, delta = case_inputs(source, root / "case", 3, 1)
            full = measure("full", combined, delta, history["db_path"], root / "full", 3)
            inc = measure("incremental", combined, delta, history["db_path"], root / "inc", 3)
            self.assertTrue(equivalent(root / "full", root / "inc")["pass"])
            self.assertEqual((full["events_processed"], inc["events_processed"]), (4, 1))
            for row in (full, inc):
                self.assertGreater(row["processing_s"], 0)
                self.assertGreater(row["export_s"], 0)
                self.assertGreater(row["export_bytes_written"], 0)
                self.assertAlmostEqual(row["processing_s"] + row["export_s"] +
                                       row["other_s"], row["boundary_wall_s"], places=9)
            self.assertEqual(full["input_hash_s"] > 0, True)
            self.assertEqual(inc["copy_s"] > 0, True)

    def test_two_successive_boundaries_match_full_rebuild(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "canonical.parquet"
            with duckdb.connect() as con:
                con.execute("CREATE TABLE e(event_id BIGINT,event_ts BIGINT,user_raw_id BIGINT,"
                            "movie_raw_id BIGINT,rating FLOAT,source_row_id BIGINT)")
                con.executemany("INSERT INTO e VALUES (?,?,?,?,?,?)", [
                    (0, 1, 1, 10, 5.0, 0), (1, 2, 1, 11, 4.0, 1),
                    (2, 3, 1, 10, 2.0, 2), (3, 4, 2, 11, 5.0, 3),
                    (4, 5, 2, 12, 5.0, 4)])
                con.execute(f"COPY e TO '{source.as_posix()}' (FORMAT PARQUET)")
            db = root / "sequence.duckdb"
            for k in range(3):
                prefix = root / f"prefix{k}.parquet"
                batch = root / f"batch{k}.parquet"
                slice_events(source, prefix, 0, 3 + k)
                slice_events(source, batch, 0 if k == 0 else 2 + k, 3 + k)
                full_dir, inc_dir = root / f"full{k}", root / f"inc{k}"
                measure("full", prefix, batch, db, full_dir, 3)
                result = incremental(db, batch, k, inc_dir)
                self.assertGreater(result["boundary_wall_s"], 0)
                self.assertTrue(equivalent(full_dir, inc_dir)["pass"])
            for name in ("smoke", "official"):
                self.assertEqual(run(source, root / name, history=3, batch_size=1,
                                     cycles=2, repetitions=1)["status"], "COMPLETE")


if __name__ == "__main__":
    unittest.main()
