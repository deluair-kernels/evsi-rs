"""Closed-form decision checks and in-process EVSI integration timings."""

import csv
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

import numpy as np
import scipy
from empirical import SOURCE, load, stress
from scipy.stats import binom, norm


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def check_designs(path):
    def run(arms, endpoints, method, sizes="1", times="1", threads=3, fixed=0):
        args = [
            "target/release/evsi",
            path,
            arms,
            endpoints,
            method,
            sizes,
            times,
            1000,
            fixed,
            2,
            1,
            24000,
            17,
            threads,
        ]
        result = subprocess.run(
            list(map(str, args)), capture_output=True, text=True, check=True
        )
        return list(csv.DictReader(io.StringIO(result.stdout))), result.stderr

    # Symmetric two-point prior. With one Bernoulli observation E[max INB]=1/4.
    path.write_text("0,-1,0,0.25\n0,1,0,0.75\n")
    for method in ("is", "nested:128", "mm", "gam", "gp"):
        rows, best = run(2, "binary", method)
        r = rows[0]
        np.testing.assert_allclose(float(r["evsi"]), 0.25, atol=0.002)
        assert float(r["evpi"]) == 0.5 and float(r["trial_cost"]) == 6
        assert float(r["enbs"]) == 1000 * float(r["evsi"]) - 6
        assert "n_per_arm=1" in best
        assert (rows, best) == run(2, "binary", method, threads=1)
    assert "no trial" in run(2, "binary", "is", fixed=1000)[1]
    path.write_text("0,-1,0,-1\n0,1,0,1\n")
    rows, _ = run(2, "normal:1", "is", "1,4")
    np.testing.assert_allclose(
        [float(r["evsi"]) for r in rows], norm.cdf([1, 2]) - 0.5, atol=0.006
    )
    # Hazard ratio 2. For t <= log(2), any failure favors the higher hazard.
    path.write_text("0,-1,1,1\n0,1,1,2\n")
    times = np.array([0.1, 0.5, 2.0])
    rows, _ = run(2, "survival", "is", times="0.1,0.5,2")
    t = np.minimum(times, np.log(2))
    np.testing.assert_allclose(
        [float(r["evsi"]) for r in rows], (np.exp(-t) - np.exp(-2 * t)) / 2, atol=0.004
    )
    # Three equiprobable decisions, perfectly revealing binary observations.
    path.write_text("1,0,0,1,0,0,0,0,0\n0,1,0,0,1,0,0,0,0\n0,0,1,0,0,1,0,0,0\n")
    for method in ("is", "mm", "nested:4", "gam", "gp"):
        rows, _ = run(3, "binary,normal:1", method)
        np.testing.assert_allclose(float(rows[0]["evsi"]), 2 / 3, atol=0.002)
    path.write_text("0,-1,0,0\n0,1,0,0\n")
    for method in ("is", "mm", "gam", "gp"):
        assert abs(float(run(2, "binary", method)[0][0]["evsi"])) < 1e-10


def check_input(path):
    args = [
        "target/release/evsi",
        path,
        "2",
        "binary",
        "exact",
        "1",
        "4",
        "1000",
        "1",
        "1",
        "1",
        "2",
        "1",
        "1",
    ]
    for data, fmt in [
        ('b0,b1,p0,p1\n0,"-1",0,0.25\n0,1,0,0.75\n0,NaN,0,0.75\n', "--header"),
        ("[[0,-1,0,0.25],[0,1,0,0.75],[0,null,0,0.75]]", "--json"),
    ]:
        path.write_text(data)
        bad = subprocess.run([*args, fmt], check=False, capture_output=True, text=True)
        assert bad.returncode and "missing cell" in bad.stderr
        ok = subprocess.run(
            [*args, fmt, "--drop-missing"], capture_output=True, text=True, check=True
        )
        assert "retained=2 skipped=1" in ok.stderr
        assert float(next(csv.DictReader(io.StringIO(ok.stdout)))["evsi"]) == 0.25
    path.write_text("0,-1,0,0.25\n0,1,0,0.75\n0,inf,0,0.5\n")
    assert subprocess.run(
        [*args, "--drop-missing"], check=False, capture_output=True
    ).returncode


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scipy_value(n, p, delta):
    # Independent PMF implementation. No rounded probabilities.
    return (
        sum(max(0.0, (binom.pmf(k, n, p) * delta).sum()) for k in range(n + 1))
        - max(0.0, delta.sum())
    ) / len(p)


def empirical():
    events, days = load()
    assert (
        sha(SOURCE)
        == "610e1b61c4cbe36a2cca7e1cf853f60874140638bb40924c62bf0945a63dcdf3"
    )
    assert len(events) == 2977
    p = -np.expm1(-4 * events / days)
    delta = p - 0.60

    def run(method, sizes, follow="4", endpoint="binary", extra=()):
        command = [
            "target/release/evsi",
            SOURCE,
            "2",
            endpoint,
            method,
            sizes,
            follow,
            "10000",
            "10",
            "0.2",
            "0.01",
            "4096",
            "17",
            "4",
            "--hcris",
            *extra,
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        rows = [
            {k: float(v) for k, v in r.items() if v}
            for r in csv.DictReader(io.StringIO(result.stdout))
        ]
        best = max(rows, key=lambda r: r["enbs"])
        assert (
            f"optimal n_per_arm={int(best['n_per_arm'])} follow={int(best['follow'])} "
            in result.stderr
        )
        return rows

    grid = run("exact", "8,16,32,64,128,256,512", extra=("--bootstrap=200",))
    for r in grid:
        v = scipy_value(int(r["n_per_arm"]), p, delta)
        assert abs(r["evsi"] - v) < 1e-10
        assert abs(r["enbs"] - (10000 * v - 10 - 0.48 * r["n_per_arm"])) < 1e-10
        assert r["bootstrap_se"] > 0
    estimates = {m: run(m, "64")[0] for m in ("is", "mm", "gam", "gp", "nested:512")}
    for m, r in estimates.items():
        assert abs(r["evsi"] - grid[3]["evsi"]) < 0.004, (m, r)
    survival = run("is", "32,48,64,80,96,128", "1,2,4,8,12,16,24", "survival")
    return {
        "source": str(SOURCE),
        "sha256": sha(SOURCE),
        "reports": len(events),
        "discharges": int(events.sum()),
        "inpatient_days": int(days.sum()),
        "median_alos": float(np.median(days / events)),
        "mean_p": float(p.mean()),
        "binary_grid": grid,
        "methods_at_64": estimates,
        "survival_grid": survival,
        "draws": 4096,
        "seed": 17,
        "threads": 4,
        "bootstrap_reps": 200,
    }


def measure(path):
    n = 128
    p, delta = stress(path)
    measurements = {"SciPy pmf": []}
    for i in range(11):
        start = time.perf_counter_ns()
        ref = scipy_value(n, p, delta)
        elapsed = time.perf_counter_ns() - start
        if i >= 2:
            measurements["SciPy pmf"].append((elapsed, float(ref)))
    engines = {
        f"{name}-{t}": [exe, path, str(n), str(t)]
        for t in (1, 4)
        for name, exe in [
            ("rust", "target/release/kernel-bench"),
            ("clang", "target/reference"),
        ]
    }
    if shutil.which("Rscript"):
        for variant in ("dbinom", "recurrence"):
            engines[f"R {variant}"] = [
                "Rscript",
                "--vanilla",
                "benchmarks/reference.R",
                path,
                str(n),
                variant,
            ]
    for name, command in engines.items():
        measurements[name] = [
            tuple(map(float, line.split())) for line in output(*command).splitlines()
        ]
    # NumPy implementation of the reflected binomial recurrence, using
    # reusable scratch arrays and vectorized ufuncs.
    groups = []
    for side in (p <= 0.5, p > 0.5):
        x = p[side]
        q = np.maximum(x, 1 - x)
        groups.append(
            (
                q,
                np.minimum(x, 1 - x) / q,
                delta[side],
                np.empty_like(q),
            )
        )
    prior = max(0.0, delta.sum())

    def numpy_value():
        gains = np.zeros(n + 1)
        k = np.arange(1, n + 1, dtype=float)
        choose = np.cumprod((n - k + 1) / k)
        for j, (q, odds, d, w) in enumerate(groups):
            np.power(q, n, out=w)
            w *= d
            gains[n * j] += w.sum()
            for k in range(1, n + 1):
                w *= odds
                gains[n - k if j else k] += choose[k - 1] * w.sum()
        return (np.maximum(gains, 0).sum() - prior) / p.size

    measurements["NumPy"] = []
    for i in range(11):
        start = time.perf_counter_ns()
        value = numpy_value()
        elapsed = time.perf_counter_ns() - start
        if i >= 2:
            measurements["NumPy"].append((elapsed, float(value)))
    results = {}
    for name, obs in measurements.items():
        assert len(obs) == 9 and all(ns > 0 and x == obs[0][1] for ns, x in obs)
        ms = [ns / 1e6 for ns, x in obs]
        value = obs[0][1]
        diff = abs(value - ref)
        assert diff <= 1e-10, (name, value, ref)
        results[name] = {
            "ms": ms,
            "median_ms": median(ms),
            "checksum": value,
            "abs_error_vs_scipy": diff,
            "calls_per_batch": 8 if name.startswith(("rust", "clang")) else 1,
        }
    for r in results.values():
        r["time_over_rust_1"] = r["median_ms"] / results["rust-1"]["median_ms"]
        r["time_over_rust_4"] = r["median_ms"] / results["rust-4"]["median_ms"]
        r["abs_error_vs_rust"] = abs(r["checksum"] - results["rust-4"]["checksum"])
        assert r["abs_error_vs_rust"] <= 1e-10
    return {
        "kernel": "exact binomial EVSI including likelihood generation",
        "n": n,
        "rows": p.size,
        "stress_sha256": sha(path),
        "scipy_evsi": ref,
        "warmups": 2,
        "runs": 9,
        "engines": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Python assertions must be enabled")
    with tempfile.TemporaryDirectory() as directory:
        check_designs(Path(directory) / "prior.csv")
        check_input(Path(directory) / "input.csv")
        findings = empirical()
        bench = measure(Path(directory) / "matrix.bin")
    result = {
        "utc": datetime.now(UTC).isoformat(),
        "host": platform.platform(),
        "cpu": output("sysctl", "-n", "machdep.cpu.brand_string")
        if sys.platform == "darwin"
        else platform.processor() or platform.machine(),
        "logical_cpus": os.cpu_count(),
        "rust_flags": os.environ.get("RUSTFLAGS"),
        "clang_flags": os.environ.get("CLANG_FLAGS"),
        "rustc": output("rustc", "-V"),
        "clang": output("clang", "--version").splitlines()[0],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "R": output("Rscript", "--version") if shutil.which("Rscript") else None,
        "empirical": findings,
        "benchmark": bench,
    }
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    Path("benchmarks/results.json").write_text(report)
    print(json.dumps(bench, indent=2))
