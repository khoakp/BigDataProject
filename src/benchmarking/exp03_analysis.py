"""Validate EXP-03 raw evidence and regenerate summaries and figures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _validate(df: pd.DataFrame, keys: list[str], expected: int) -> None:
    if len(df) != expected or df.duplicated(keys).any():
        raise AssertionError(f"Missing/duplicate records: {len(df)} versus {expected}")
    if not df.correctness_pass.eq(True).all() or ("status" in df and not df.status.eq("PASS").all()):
        raise AssertionError("Failed method or graph-equivalence receipt")
    residual = df.boundary_wall_s - df.processing_s - df.export_s - df.other_s
    if residual.abs().max() > 1e-6 or (df[["processing_s", "export_s", "other_s"]] < 0).any().any():
        raise AssertionError("Overlapping, missing or negative timing interval")


def core(path: Path) -> pd.DataFrame:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "COMPLETE":
        raise AssertionError("Core benchmark incomplete")
    cases = len(manifest["config"]["grid"])
    raw = pd.read_csv(path / "core-raw.csv")
    _validate(raw, ["history_events", "delta_events", "phase", "repetition", "method"], cases * 12)
    if len(raw.query("phase == 'warmup'")) != cases * 2 or len(raw.query("phase == 'measured'")) != cases * 10:
        raise AssertionError("Incorrect warmup/measured counts")
    receipts = list((path / "pairs").glob("*.json"))
    if len(receipts) != cases * 6 or any(not json.loads(p.read_text(encoding="utf-8"))["correctness"]["pass"]
                                        for p in receipts):
        raise AssertionError("Missing or failed core graph-equivalence receipt")
    measured = raw.query("phase == 'measured'").copy()
    keys = ["history_events", "delta_events", "repetition"]
    paired = measured.pivot(index=keys, columns="method", values=["processing_s", "boundary_wall_s"])
    if len(paired) != cases * 5 or paired.isna().any().any():
        raise AssertionError("Unpaired core measurements")
    output = []
    for (history, delta, method), rows in measured.groupby(["history_events", "delta_events", "method"]):
        record = {"history_events": int(history), "delta_events": int(delta), "method": method, "n": len(rows)}
        if len(rows) != 5:
            raise AssertionError("Case does not have five measurements")
        for col in ("processing_s", "export_s", "other_s", "boundary_wall_s", "cpu_s", "peak_rss_bytes", "export_bytes_written"):
            record.update({f"{col}_{stat}": getattr(rows[col], stat)() for stat in ("median", "min", "max")})
        output.append(record)
    summary = pd.DataFrame(output).sort_values(["history_events", "delta_events", "method"])
    paired_rows = []
    for (history, delta), rows in paired.groupby(level=[0, 1]):
        record = {"history_events": int(history), "delta_events": int(delta), "n": len(rows)}
        for metric in ("processing_s", "boundary_wall_s"):
            ratios = rows[(metric, "full")] / rows[(metric, "incremental")]
            record.update({f"{metric}_speedup_{stat}": getattr(ratios, stat)() for stat in ("median", "min", "max")})
            record[f"{metric}_incremental_wins"] = int((ratios > 1).sum())
        paired_rows.append(record)
    pair_summary = pd.DataFrame(paired_rows).sort_values(["history_events", "delta_events"])
    summary.to_csv(path / "core-summary.csv", index=False)
    pair_summary.to_csv(path / "core-paired-summary.csv", index=False)
    with (path / "core-summary.json").open("w", encoding="utf-8") as f:
        json.dump({"measured_pairs": len(paired), "warmup_pairs": cases,
                   "strategy_rows": len(measured), "all_equivalent": True,
                   "paired_speedup_definition": "Full time / Incremental time for each paired repetition",
                   "cases": summary.to_dict("records"), "paired_cases": pair_summary.to_dict("records")}, f, indent=2)
    _core_figures(path, measured, summary, pair_summary)
    return pair_summary


def _core_figures(path: Path, measured: pd.DataFrame, summary: pd.DataFrame, paired: pd.DataFrame) -> None:
    colors = {"full": "#2166ac", "incremental": "#b2182b"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, delta in zip(axes, (1000, 10000)):
        for method in colors:
            subset = summary.query("delta_events == @delta and method == @method")
            ax.errorbar((subset.history_events / 1e6).to_numpy(), subset.boundary_wall_s_median.to_numpy(),
                        yerr=[(subset.boundary_wall_s_median-subset.boundary_wall_s_min).to_numpy(),
                              (subset.boundary_wall_s_max-subset.boundary_wall_s_median).to_numpy()],
                        marker="o", capsize=3, color=colors[method], label=method)
            points = measured.query("delta_events == @delta and method == @method")
            ax.scatter(points.history_events / 1e6, points.boundary_wall_s, color=colors[method], alpha=.18, s=12)
        ax.set(title=f"Δ = {delta:,} events", xlabel="History rating events (million)")
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Boundary wall time (s)")
    axes[0].legend()
    fig.suptitle("EXP-03A/B: measured full-state export, one DuckDB thread")
    fig.tight_layout()
    fig.savefig(path / "figure-1-latency.svg")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, delta in zip(axes, (1000, 10000)):
        subset = summary.query("delta_events == @delta")
        for method, shift in (("full", -.16), ("incremental", .16)):
            rows = subset.query("method == @method")
            x = rows.history_events / 1e6 + shift
            bottom = 0
            for phase, color in (("processing_s", "#2166ac"), ("export_s", "#4dac26"), ("other_s", "#f4a582")):
                values = rows[f"{phase}_median"].to_numpy()
                ax.bar(x, values, bottom=bottom, width=.3, color=color,
                       label=phase if method == "full" else None)
                bottom = bottom + values
        ax.set(title=f"Δ = {delta:,} events; left Full, right Incremental",
               xlabel="History rating events (million)")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Median phase duration (s)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path / "figure-2-cost-breakdown.svg")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, delta in zip(axes, (1000, 10000)):
        rows = paired.query("delta_events == @delta")
        for metric, color in (("processing_s", "#2166ac"), ("boundary_wall_s", "#b2182b")):
            median = rows[f"{metric}_speedup_median"]
            ax.errorbar((rows.history_events / 1e6).to_numpy(), median.to_numpy(),
                        yerr=[(median-rows[f"{metric}_speedup_min"]).to_numpy(),
                              (rows[f"{metric}_speedup_max"]-median).to_numpy()],
                        marker="o", capsize=3, label=metric, color=color)
        ax.axhline(1, color="black", linestyle="--", linewidth=1)
        ax.set(title=f"Δ = {delta:,} events", xlabel="History rating events (million)")
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Paired Full / Incremental time (>1: Incremental faster)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path / "figure-3-paired-speedup.svg")
    plt.close(fig)


def sequential(path: Path) -> pd.DataFrame:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "COMPLETE" or manifest["config"]["cycles"] != 20:
        raise AssertionError("Sequential core incomplete")
    raw = pd.read_csv(path / "sequential-raw.csv")
    _validate(raw, ["repetition", "method", "boundary"], 210)
    if any(json.loads(Path(receipt).read_text(encoding="utf-8"))["status"] != "PASS"
           for receipt in raw.receipt_path):
        raise AssertionError("Failed sequential method receipt")
    if set(raw.boundary) != set(range(21)) or set(raw.repetition) != set(range(1, 6)):
        raise AssertionError("Missing sequential boundary or repetition")
    receipts = list((path / "pairs").glob("*.json"))
    if len(receipts) != 105 or any(not json.loads(p.read_text(encoding="utf-8"))["correctness"]["pass"]
                                  for p in receipts):
        raise AssertionError("Missing or failed sequential graph-equivalence receipt")
    rows = []
    for (rep, method), group in raw.groupby(["repetition", "method"]):
        group = group.sort_values("boundary")
        startup = float(group.iloc[0].boundary_wall_s)
        cumulative = group.boundary_wall_s.cumsum()
        for index, (_, row) in enumerate(group.iterrows()):
            rows.append({"repetition": int(rep), "method": method, "boundary": index,
                         "cumulative_without_startup_s": float(cumulative.iloc[index]-startup),
                         "cumulative_with_startup_s": float(cumulative.iloc[index]),
                         "startup_s": startup})
    costs = pd.DataFrame(rows)
    paired = costs.pivot(index=["repetition", "boundary"], columns="method",
                         values=["cumulative_without_startup_s", "cumulative_with_startup_s"])
    if paired.isna().any().any():
        raise AssertionError("Unpaired sequence")
    speedups = []
    for (rep, boundary), row in paired.iterrows():
        record = {"repetition": rep, "boundary": boundary}
        for name in ("cumulative_without_startup_s", "cumulative_with_startup_s"):
            denominator = row[(name, "incremental")]
            record[name[:-2] + "_speedup"] = row[(name, "full")] / denominator if denominator else None
        speedups.append(record)
    speedups = pd.DataFrame(speedups)
    costs.to_csv(path / "sequential-cumulative.csv", index=False)
    speedups.to_csv(path / "sequential-paired-speedup.csv", index=False)
    totals = costs.query("boundary == 20").sort_values(["repetition", "method"])
    summary = {"pairs": 5, "cycles": 20, "all_equivalent": True,
               "final_costs": totals.to_dict("records"),
               "final_paired_speedups": speedups.query("boundary == 20").to_dict("records")}
    (path / "sequential-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, cost in zip(axes, ("cumulative_without_startup_s", "cumulative_with_startup_s")):
        for method, color in (("full", "#2166ac"), ("incremental", "#b2182b")):
            group = costs.query("method == @method").groupby("boundary")[cost]
            median, minimum, maximum = group.median(), group.min(), group.max()
            ax.plot(median.index, median, marker=".", color=color, label=method)
            ax.fill_between(median.index, minimum, maximum, alpha=.15, color=color)
        ax.set(title=cost.replace("_", " "), xlabel="Successive 10k-event batches")
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Cumulative wall time (s); five paired sequences")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path / "figure-4-sequential-cumulative.svg")
    plt.close(fig)
    return speedups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--sequential", type=Path, required=True)
    args = parser.parse_args()
    print(core(args.core).to_string(index=False))
    print(sequential(args.sequential).query("boundary == 20").to_string(index=False))


if __name__ == "__main__":
    main()
