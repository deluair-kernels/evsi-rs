"""Refresh only the measured parts of README.md, without rerunning timings."""

import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
doc = root / "README.md"
result = json.loads((root / "benchmarks/results.json").read_text())
e = result["empirical"]
b = result["benchmark"]
grid = e["binary_grid"]
surv = e["survival_grid"]
best = max(grid, key=lambda p: p["enbs"])
follow = max(surv, key=lambda p: p["enbs"])
lines = [
    (
        f"The {e['reports']:,} reports contain {e['discharges']:,} discharges and "
        f"{e['inpatient_days']:,} inpatient days. Median hospital mean stay was "
        f"{e['median_alos']:.3f} days. Under the model, mean p was {e['mean_p']:.5f} "
        f"and EVPI was {best['evpi']:.6f} per person."
    ),
    "",
    f"**Binary endpoint** · Highest ENBS at **{best['n_per_arm']:.0f} per arm**.",
    "",
    "| n per arm | EVSI | Bootstrap SE | Trial cost | ENBS |",
    "|---:|---:|---:|---:|---:|",
]
for r in grid:
    lines.append(
        f"| {r['n_per_arm']:.0f} | {r['evsi']:.7f} | {r['bootstrap_se']:.7f} | {r['trial_cost']:.2f} | {r['enbs']:.2f} |"
    )
lines.extend(
    [
        "",
        "**Estimator check at 64 per arm**",
        "",
        "| Method | EVSI | Difference from exact | MCSE |",
        "|---|---:|---:|---:|",
    ]
)
exact = next(r["evsi"] for r in grid if r["n_per_arm"] == 64)
for name, r in e["methods_at_64"].items():
    se = f"{r['mcse']:.7f}" if "mcse" in r else "—"
    lines.append(f"| {name} | {r['evsi']:.7f} | {r['evsi'] - exact:+.7f} | {se} |")
r = e["methods_at_64"]["is"]
lines.extend(
    [
        "",
        f"Mean IS effective sample size was {r['mean_ess']:,.1f}, but the minimum was {r['min_ess']:.2f}. Rare simulated outcomes can depend on very few hospitals.",
        "",
        f"**Censored time to discharge** · ENBS peaks at **{follow['n_per_arm']:.0f} per arm and {follow['follow']:.0f} days**.",
        "",
        "| n per arm | 1 day | 2 days | 4 days | 8 days | 12 days | 16 days | 24 days |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
)
for n in sorted({p["n_per_arm"] for p in surv}):
    lines.append(
        f"| {n:.0f} | "
        + " | ".join(f"{p['enbs']:.2f}" for p in surv if p["n_per_arm"] == n)
        + " |"
    )
timing = [
    f"{result['cpu']} on {result['host']}. Ratios divide each median by the Rust time at the indicated worker count. Absolute errors use four-worker Rust as reference.",
    "",
    "| Engine | Median ms | / Rust 1 | / Rust 4 | EVSI checksum | Absolute error |",
    "|---|---:|---:|---:|---:|---:|",
]
for name, r in sorted(b["engines"].items(), key=lambda pair: pair[1]["median_ms"]):
    timing.append(
        f"| {name} | {r['median_ms']:.6f} | {r['time_over_rust_1']:.2f}× | {r['time_over_rust_4']:.2f}× | {r['checksum']:.17g} | {r['abs_error_vs_rust']:.4g} |"
    )
text = doc.read_text()
for key, content in [("empirical", lines), ("timing", timing)]:
    start = f"<!-- {key}:start -->"
    end = f"<!-- {key}:end -->"
    i = text.index(start) + len(start)
    j = text.index(end, i)
    text = text[:i] + "\n" + "\n".join(content) + "\n" + text[j:]
doc.write_text(text)
