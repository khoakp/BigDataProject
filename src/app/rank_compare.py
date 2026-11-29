"""One rank convention for strategy and before/after comparisons."""
from __future__ import annotations


def compare(reference: list[tuple[int, float]],
            new: list[tuple[int, float]]) -> tuple[list[dict], dict]:
    """Positive delta means moved up; absent ranks remain absent."""
    ref = {movie: (i, score) for i, (movie, score) in enumerate(reference, 1)}
    fresh = {movie: (i, score) for i, (movie, score) in enumerate(new, 1)}
    if len(ref) != len(reference) or len(fresh) != len(new):
        raise ValueError("Duplicate movie in Top-K")
    rows = []
    for movie in sorted(ref.keys() | fresh.keys(),
                        key=lambda m: (fresh.get(m, (float("inf"),))[0],
                                       ref.get(m, (float("inf"),))[0], m)):
        old = ref.get(movie)
        current = fresh.get(movie)
        rows.append({
            "movie_raw_id": movie,
            "reference_rank": old[0] if old else None,
            "new_rank": current[0] if current else None,
            "delta_rank": old[0] - current[0] if old and current else None,
            "status": "Chung" if old and current else
                      ("Mới" if current else "Rời Top-20"),
            "reference_score": old[1] if old else None,
            "new_score": current[1] if current else None,
        })
    counts = {
        "shared": len(ref.keys() & fresh.keys()),
        "added": len(fresh.keys() - ref.keys()),
        "removed": len(ref.keys() - fresh.keys()),
    }
    return rows, counts


def compare_three(ranks: dict[str, list[tuple[int, float]]]) -> list[dict]:
    """Union of Top-20 lists, always using S0 as the named reference."""
    if set(ranks) != {"S0", "S1", "S2"}:
        raise ValueError("Need same-boundary S0/S1/S2 lists")
    maps = {strategy: {movie: (i, score)
                       for i, (movie, score) in enumerate(rows, 1)}
            for strategy, rows in ranks.items()}
    if any(len(maps[s]) != len(ranks[s]) for s in ranks):
        raise ValueError("Duplicate movie in strategy Top-20")
    result = []
    for movie in sorted(set().union(*(set(m) for m in maps.values())),
                        key=lambda m: (maps["S0"].get(m, (float("inf"),))[0],
                                       maps["S1"].get(m, (float("inf"),))[0],
                                       maps["S2"].get(m, (float("inf"),))[0], m)):
        a, b, c = (maps[s].get(movie) for s in ("S0", "S1", "S2"))
        result.append({
            "movie_raw_id": movie,
            "S0_rank": a[0] if a else None,
            "S1_rank": b[0] if b else None,
            "S2_rank": c[0] if c else None,
            "delta_S1_vs_S0": a[0] - b[0] if a and b else None,
            "delta_S2_vs_S0": a[0] - c[0] if a and c else None,
            "S0_score": a[1] if a else None,
            "S1_score": b[1] if b else None,
            "S2_score": c[1] if c else None,
        })
    return result
