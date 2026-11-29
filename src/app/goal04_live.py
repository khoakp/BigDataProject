"""Read-only GOAL 04 inference plus an isolated, non-official feedback sandbox."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import threading
import uuid
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import psutil
import torch

from src.artifacts import file_sha256
from src.evaluation.c0_validation import score_batched
from src.evaluation.baselines import popularity_counts_snapshot
from src.graph.model_replay import load_projection_snapshot
from src.metadata.movie_lookup import load_movies
from src.models.c0 import C0Config, load_candidate
from src.models.refresh_cache import load_verified, parameter_sha256


ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / "data/processed/goal04_d5_job9_input_dataset_v1"
D4 = ROOT / "data/processed/goal04_d4_v5_review/goal04_d4"
MOVIES = ROOT.parent / "ml-32m/movies.csv"
SANDBOX_ROOT = ROOT / "data/processed/goal05_sandboxes"
BOUNDARY = 1609459200  # The verified D4 v5 S1 snapshot: 2021-01-01 UTC.


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def available(root: Path = ROOT, movies: Path = MOVIES) -> tuple[bool, list[str]]:
    """Names are user-safe; do not reveal private machine paths in the UI."""
    required = {
        "C0 checkpoint": root / "results/goal04_c4/run_04/goal04_c4/candidates/candidate_1500.pt",
        "G0 manifest": root / "data/processed/goal04_d5_job9_input_dataset_v1/g0/base_snapshot/manifest.json",
        "P0 cache": root / "data/processed/goal04_d4_v5_review/goal04_d4/p0/embeddings.pt",
        "S1 cache tháng 01/2021": root / "data/processed/goal04_d4_v5_review/goal04_d4/s1/embeddings.pt",
        "snapshot tháng 01/2021": root / "data/processed/goal04_d4_v5_review/goal04_d4/snapshot/manifest.json",
        "movies.csv": movies,
    }
    missing = [label for label, path in required.items() if not path.is_file()]
    return not missing, missing


class Goal04Assets:
    """Verified historical inputs shared read-only across Streamlit sessions."""

    def __init__(self, root: Path = ROOT, movies_path: Path = MOVIES):
        self.root = Path(root)
        self.movies_path = Path(movies_path)
        ok, missing = available(self.root, self.movies_path)
        if not ok:
            raise FileNotFoundError("Thiếu: " + ", ".join(missing))
        self.private = self.root / "data/processed/goal04_d5_job9_input_dataset_v1"
        self.d4 = self.root / "data/processed/goal04_d4_v5_review/goal04_d4"
        self.snapshot = self.d4 / "snapshot"
        lock = _json(self.root / "results/goal04_e/meta/final-lock.json")
        owner = _json(self.root / "results/goal04_e/meta/owner-acceptance.json")
        if (file_sha256(self.root / "results/goal04_e/meta/final-lock.json") !=
                owner["final_lock_sha256"] or owner["status"] != "GOAL04_COMPLETE"):
            raise ValueError("Final Research Lock không khớp Owner acceptance")
        expected = lock["frozen_input_sha256"]
        self.c0_path = self.root / "results/goal04_c4/run_04/goal04_c4/candidates/candidate_1500.pt"
        for path, key in (
            (self.c0_path, "c0"),
            (self.private / "g0/base_snapshot/manifest.json", "g0_manifest"),
            (self.d4 / "p0/manifest.json", "p0_manifest"),
            (self.d4 / "p0/embeddings.pt", "p0_tensor"),
            (self.d4 / "s1/manifest.json", "s1_manifest"),
            (self.d4 / "s1/embeddings.pt", "s1_tensor"),
            (self.snapshot / "manifest.json", "snapshot_manifest"),
        ):
            if file_sha256(path) != expected[key]:
                raise ValueError(f"GOAL 04 {key} không khớp lock")
        self.manifest, _, _ = load_projection_snapshot(
            self.snapshot, expected_mapping="996848022d92e20ef63b498cfedb38b97545fb006da4c00fef9ed35d40dc90f9",
            expected_version=1, expected_boundary=BOUNDARY,
            expected_source=expected["canonical"], materialize=False)
        if self.manifest["edge_count"] != 5_128_001:
            raise ValueError("S1 snapshot không đúng số cạnh")
        self.p0_manifest = _json(self.d4 / "p0/manifest.json")
        self.s1_manifest = _json(self.d4 / "s1/manifest.json")
        self.p0, _ = load_verified(self.d4 / "p0", self.p0_manifest["identity"],
                                   expected_manifest_sha256=expected["p0_manifest"])
        self.s1, _ = load_verified(self.d4 / "s1", self.s1_manifest["identity"],
                                   expected_manifest_sha256=expected["s1_manifest"])
        if (self.p0_manifest["parameter_before"] != self.s1_manifest["parameter_before"] or
                self.p0_manifest["parameter_after"] != self.s1_manifest["parameter_after"]):
            raise ValueError("C0 parameter provenance khác giữa P0/S1")
        with duckdb.connect(config={"memory_limit": "1GB", "threads": "1"}) as con:
            rows = con.execute("SELECT node_id,node_type,raw_id FROM read_parquet(?) ORDER BY node_id",
                               [str(self.snapshot / "nodes.parquet")]).fetchall()
        self.users = {raw: node for node, kind, raw in rows if kind == "user"}
        self.movies = {raw: node for node, kind, raw in rows if kind == "movie"}
        if len(self.users) != 49_587 or len(self.movies) != 40_666:
            raise ValueError("Fixed cohort/catalog không khớp")
        self.movie_info, _ = load_movies(self.movies_path)
        self.counts = popularity_counts_snapshot(self.snapshot, self.movies)
        self.popular_order = sorted(self.movies, key=lambda m: (-self.counts[m], m))
        self.checkpoint_sha = expected["c0"]
        self.snapshot_sha = expected["snapshot_manifest"]
        self._seen: dict[int, frozenset[int]] = {}

    def seen(self, user: int) -> frozenset[int]:
        if user not in self.users:
            return frozenset()
        if user not in self._seen:
            with duckdb.connect(config={"memory_limit": "1GB", "threads": "1"}) as con:
                rows = con.execute("SELECT movie_node_id FROM read_parquet(?) WHERE user_node_id=?",
                                   [str(self.snapshot / "edges.parquet"), self.users[user]]).fetchall()
            inverse = {node: raw for raw, node in self.movies.items()}
            self._seen[user] = frozenset(inverse[node] for (node,) in rows)
        return self._seen[user]

    def movie_label(self, movie: int) -> str:
        title, _ = self.movie_info.get(movie, (None, None))
        return title or f"Movie ID {movie}"

    def ranks(self, user: int, sandbox: "Sandbox | None" = None,
              *, before: bool = False) -> dict[str, list[tuple[int, float]]]:
        seen = set(self.seen(user))
        if sandbox and not before:
            seen.update(movie for u, movie in sandbox.positive if u == user)
        counts = self.counts
        if sandbox and not before and sandbox.positive:
            counts = counts.copy()
            for _, movie in sandbox.positive:
                counts[movie] += 1
        ordered = (self.popular_order if counts is self.counts else
                   sorted(self.movies, key=lambda m: (-counts[m], m)))
        result = {
            "S2": [(movie, float(counts[movie])) for movie in ordered
                   if movie not in seen][:20]
        }
        if user in self.users:
            result["S0"] = score_batched(
                self.p0, {user: self.users[user]}, self.movies,
                {user: seen}, k=20)[user]
            embedding = (sandbox.refreshed if sandbox and not before and
                         sandbox.refreshed is not None else self.s1)
            result["S1"] = score_batched(
                embedding, {user: self.users[user]}, self.movies,
                {user: seen}, k=20)[user]
        return result

    def neighborhood(self, user: int, limit: int = 38) -> list[dict]:
        if user not in self.users:
            return []
        inverse = {node: raw for raw, node in self.movies.items()}
        with duckdb.connect(config={"memory_limit": "1GB", "threads": "1"}) as con:
            rows = con.execute(
                "SELECT movie_node_id FROM read_parquet(?) WHERE user_node_id=? "
                "ORDER BY movie_node_id LIMIT ?",
                [str(self.snapshot / "edges.parquet"), self.users[user], limit]).fetchall()
        return [{"user": user, "movie": inverse[node], "new": False}
                for (node,) in rows]

    def degree(self, user: int, movie: int) -> tuple[int, int]:
        with duckdb.connect(config={"memory_limit": "1GB", "threads": "1"}) as con:
            rows = con.execute("SELECT node_id,degree FROM read_parquet(?) "
                               "WHERE node_id IN (?,?)",
                               [str(self.snapshot / "degrees.parquet"),
                                self.users[user], self.movies[movie]]).fetchall()
        values = dict(rows)
        return values[self.users[user]], values[self.movies[movie]]

    def refresh(self, sandbox: "Sandbox", *, device: str = "cpu") -> dict:
        """A demo-only full propagation; never writes GOAL 04 cache/ledger."""
        if not sandbox.positive:
            raise ValueError("Chưa có cạnh positive mới để làm mới S1")
        key = hashlib.sha256(json.dumps(
            [self.checkpoint_sha, self.snapshot_sha, sorted(sandbox.positive)],
            separators=(",", ":")).encode()).hexdigest()
        if sandbox.refresh_key == key and sandbox.refreshed is not None:
            return {**sandbox.refresh_evidence, "cache_hit": True,
                    "demo_forwards_this_call": 0}
        if psutil.virtual_memory().available < 1_500_000_000:
            raise MemoryError("RAM khả dụng dưới 1,5 GB; đóng ứng dụng khác rồi thử lại")
        if device not in ("cpu", "cuda:0") or (device == "cuda:0" and
                (not torch.cuda.is_available() or torch.cuda.mem_get_info(0)[0] < 2_000_000_000)):
            raise ValueError("Thiết bị tính toán không khả dụng")
        start = perf_counter()
        # Exact provenance is read from the original checkpoint, then checked by load_candidate.
        original = torch.load(self.c0_path, map_location="cpu", weights_only=True)
        provenance = original["provenance"]
        model = load_candidate(self.c0_path, expected_sha256=self.checkpoint_sha,
                               config=C0Config(), provenance=provenance)
        before = parameter_sha256(model)
        if before != self.p0_manifest["parameter_before"]:
            raise ValueError("C0 parameter hash khác P0")
        adjacency = _demo_adjacency(self.snapshot, self.manifest, sandbox.positive,
                                    self.users, self.movies)
        setup_s = perf_counter() - start
        target = torch.device(device)
        model = model.to(target).eval()
        adjacency = adjacency.to(target)
        if target.type == "cuda":
            torch.cuda.synchronize(target)
        forward_start = perf_counter()
        with torch.inference_mode():
            embeddings = model(adjacency).cpu()
        if target.type == "cuda":
            torch.cuda.synchronize(target)
        forward_s = perf_counter() - forward_start
        after = parameter_sha256(model)
        if before != after or not torch.isfinite(embeddings).all():
            raise ValueError("C0 thay đổi hoặc embedding không hợp lệ")
        evidence = {
            "cache_hit": False, "device": device, "setup_s": setup_s,
            "propagation_s": forward_s, "wall_s": perf_counter() - start,
            "parameter_before": before, "parameter_after": after,
            "optimizer_updates": 0, "demo_forwards": 1,
            "base_snapshot_sha256": self.snapshot_sha,
            "checkpoint_sha256": self.checkpoint_sha,
            "graph_key": key, "graph_edges": self.manifest["edge_count"] + len(sandbox.positive),
        }
        sandbox.publish_refresh(key, embeddings, evidence)
        return evidence


def _demo_adjacency(snapshot: Path, manifest: dict,
                    additions: set[tuple[int, int]], users: dict[int, int],
                    movies: dict[int, int]) -> torch.Tensor:
    """Reweight every affected incident edge, then add each unique new pair."""
    count = manifest["nnz"] + 2 * len(additions)
    source = np.empty(count, dtype=np.int64)
    target = np.empty(count, dtype=np.int64)
    weights = np.empty(count, dtype=np.float32)
    with duckdb.connect(config={"memory_limit": "1GB", "threads": "1"}) as con:
        degrees = np.zeros(manifest["shape"][0], dtype=np.float64)
        for node, degree in con.execute(
                "SELECT node_id,degree FROM read_parquet(?)",
                [str(snapshot / "degrees.parquet")]).fetchall():
            degrees[node] = degree
        delta = np.zeros_like(degrees)
        for user, movie in additions:
            delta[users[user]] += 1
            delta[movies[movie]] += 1
        if np.any(degrees <= 0):
            raise ValueError("Base snapshot has orphan node")
        new_degrees = degrees + delta
        cursor = con.execute("SELECT source,target,weight FROM read_parquet(?)",
                             [str(snapshot / "adjacency.parquet")])
        reader = cursor.fetch_record_batch(rows_per_batch=262144)
        offset = 0
        for batch in reader:
            n = batch.num_rows
            a = batch.column(0).to_numpy()
            b = batch.column(1).to_numpy()
            w = batch.column(2).to_numpy()
            source[offset:offset+n] = a
            target[offset:offset+n] = b
            weights[offset:offset+n] = w * np.sqrt(
                degrees[a] / new_degrees[a] * degrees[b] / new_degrees[b])
            offset += n
    if offset != manifest["nnz"]:
        raise ValueError("Adjacency size differs from snapshot manifest")
    for user, movie in sorted(additions):
        u, m = users[user], movies[movie]
        w = 1.0 / math.sqrt(new_degrees[u] * new_degrees[m])
        source[offset:offset+2] = (u, m)
        target[offset:offset+2] = (m, u)
        weights[offset:offset+2] = w
        offset += 2
    indices = torch.from_numpy(np.stack((source, target)))
    values = torch.from_numpy(weights)
    return torch.sparse_coo_tensor(indices, values,
                                   tuple(manifest["shape"]))


class Sandbox:
    """One session's append-only feedback and ephemeral refresh cache."""

    def __init__(self, base_snapshot_sha: str, root: Path = SANDBOX_ROOT,
                 session_id: str | None = None):
        self.root = Path(root)
        self.session_id = session_id or str(uuid.uuid4())
        if str(uuid.UUID(self.session_id)) != self.session_id:
            raise ValueError("Invalid sandbox session ID")
        self.path = self.root / self.session_id
        self.path.mkdir(parents=True, exist_ok=False)
        self.base_snapshot_sha = base_snapshot_sha
        self.events: list[dict] = []
        self.positive: set[tuple[int, int]] = set()
        self.refresh_key: str | None = None
        self.refreshed: torch.Tensor | None = None
        self.refresh_evidence: dict = {}
        self._lock = threading.RLock()

    def record(self, request_id: str, user: int, movie: int, rating: float,
               timestamp: int, *, boundary: int, users: set[int],
               movies: set[int], base_seen: set[int]) -> dict:
        with self._lock:
            existing = next((e for e in self.events if e["request_id"] == request_id), None)
            if existing:
                if (existing["user"], existing["movie"], existing["rating"],
                        existing["timestamp"]) != (user, movie, float(rating), timestamp):
                    raise ValueError("Request ID đã dùng với rating khác")
                return dict(existing)
            try:
                uuid.UUID(request_id)
            except (ValueError, TypeError) as exc:
                raise ValueError("Invalid event identity") from exc
            if (type(user) is not int or user not in users or
                    type(movie) is not int or movie not in movies):
                raise ValueError("Cold/omitted node: chỉ cho phép feedback-only ngoài fixed cohort")
            if (type(rating) not in (int, float) or not 0.5 <= rating <= 5.0 or
                    rating * 2 != int(rating * 2)):
                raise ValueError("Rating phải từ 0,5 đến 5,0 theo bước 0,5")
            if (type(timestamp) is not int or timestamp < boundary or
                    (self.events and timestamp <= self.events[-1]["timestamp"])):
                raise ValueError("Timestamp phải sau boundary và tăng nghiêm ngặt")
            pair = (user, movie)
            edge_added = rating >= 4.0 and movie not in base_seen and pair not in self.positive
            event = {"request_id": request_id, "user": user, "movie": movie,
                     "rating": float(rating), "timestamp": timestamp,
                     "edge_added": edge_added}
            path = self.path / f"event-{len(self.events)+1:04d}.json"
            tmp = path.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8") as handle:
                json.dump(event, handle, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
            self.events.append(event)
            if edge_added:
                self.positive.add(pair)
                self.refresh_key = None
                self.refreshed = None
                self.refresh_evidence = {}
            return dict(event)

    def publish_refresh(self, key: str, embeddings: torch.Tensor,
                        evidence: dict) -> None:
        with self._lock:
            expected = hashlib.sha256(json.dumps(
                [evidence["checkpoint_sha256"], self.base_snapshot_sha,
                 sorted(self.positive)], separators=(",", ":")).encode()).hexdigest()
            if key != expected:
                raise ValueError("Sandbox graph changed during refresh")
            if (evidence["parameter_before"] != evidence["parameter_after"] or
                    evidence["optimizer_updates"] != 0 or
                    tuple(embeddings.shape) != (90_253, 64)):
                raise ValueError("Invalid sandbox refresh provenance")
            cache = self.path / f"refresh-{key}.pt"
            temp = cache.with_suffix(".tmp")
            torch.save(embeddings, temp)
            os.replace(temp, cache)
            manifest = {**evidence, "cache_tensor_sha256": file_sha256(cache),
                        "status": "SANDBOX_NOT_OFFICIAL"}
            meta = cache.with_suffix(".json")
            meta_temp = meta.with_suffix(".json.tmp")
            meta_temp.write_text(json.dumps(manifest, sort_keys=True) + "\n",
                                 encoding="utf-8")
            os.replace(meta_temp, meta)
            self.refresh_key = key
            self.refreshed = embeddings
            self.refresh_evidence = dict(evidence)

    def reset(self) -> None:
        with self._lock:
            if self.path.resolve().parent != self.root.resolve():
                raise ValueError("Unsafe sandbox reset path")
            shutil.rmtree(self.path)
            self.events.clear()
            self.positive.clear()
            self.refreshed = None
            self.refresh_key = None
            self.refresh_evidence = {}
