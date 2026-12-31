"""Closed-form decision checks and in-process EVSI integration timings."""

import csv
import io
import json
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import numpy as np
import scipy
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


def measure(path):
    n, draws = 256, 2048
    p = (np.arange(draws) + 0.5) / draws
    delta = p - 0.5
    # Dyadic CDF grid keeps every dot product and reduction exact in binary64.
    cdf = binom.cdf(np.arange(n + 1)[:, None], n, p)
    likelihood = np.diff(np.rint(cdf * 2**29), axis=0, prepend=0.0) / 2**29
    assert likelihood.min() >= 0 and np.all(likelihood.sum(axis=0) == 1)
    with path.open("wb") as f:
        delta.tofile(f)
        likelihood.tofile(f)
    measurements = {}
    for name, binary in [
        ("rust", "target/release/kernel-bench"),
        ("clang", "target/reference"),
    ]:
        measurements[name] = [
            tuple(map(float, line.split()))
            for line in output(binary, path, str(draws)).splitlines()
        ]
    measurements["numpy"] = []
    for i in range(13):
        start = time.perf_counter_ns()
        for _ in range(32):
            gains = np.einsum("ij,j->i", likelihood, delta)
            value = (np.maximum(gains, 0).sum() - max(delta.sum(), 0)) / draws
        elapsed = time.perf_counter_ns() - start
        if i >= 2:
            measurements["numpy"].append((elapsed // 32, float(value)))
    exact = sum(max((k + 1) / (n + 2) - 0.5, 0) for k in range(n + 1)) / (n + 1)
    np.testing.assert_allclose(value, exact, atol=1e-7, rtol=0)
    medians, checksums = {}, {}
    for name, obs in measurements.items():
        assert len(obs) == 11 and all(x == value and ns > 0 for ns, x in obs), obs
        medians[name] = int(median(ns for ns, _ in obs))
        checksums[name] = obs[0][1]
    return dict(
        kernel="binary_decision_evsi",
        trials_n=n,
        psa_rows=draws,
        warmups=2,
        runs=11,
        calls_per_run=32,
        median_ns=medians,
        checksums=checksums,
        checksum_hex=float(value).hex(),
        continuous_prior_evsi=exact,
        speedup_vs={k: medians[k] / medians["rust"] for k in ("clang", "numpy")},
        utc=datetime.now(timezone.utc).isoformat(),
        host=platform.platform(),
        cpu=output("sysctl", "-n", "machdep.cpu.brand_string")
        if sys.platform == "darwin"
        else platform.processor() or platform.machine(),
        rust_flags="release -C target-cpu=native",
        clang_flags="-O3 native",
        rustc=output("rustc", "-V"),
        clang=output("clang", "--version").splitlines()[0],
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Python assertions must be enabled")
    with tempfile.TemporaryDirectory() as directory:
        check_designs(Path(directory) / "prior.csv")
        result = measure(Path(directory) / "matrix.bin")
    report = json.dumps(result, indent=2) + "\n"
    Path("benchmarks/results.json").write_text(report)
    print(report)
