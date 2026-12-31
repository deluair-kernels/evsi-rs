"""Equal hospital weights, conditional rate uncertainty from aggregate exposure."""

from pathlib import Path

import numpy as np

SOURCE = Path("data/cms_hcris_fy2024_sth.csv")


def load():
    import csv

    with SOURCE.open() as f:
        rows = list(csv.DictReader(f))
    events, exposure = np.array(
        [[float(r[k]) for k in ("discharges", "ip_days")] for r in rows]
    ).T
    assert events.min() > 0 and exposure.min() > 0
    return events, exposure


def stress(path):
    count, days = load()
    # Gamma posterior under a scale prior, with 48 samples per report.
    rate = np.random.default_rng(173).gamma(count, 1 / days, (48, len(days)))
    p = -np.expm1(-4 * rate.ravel())
    delta = p - 0.6
    with path.open("wb") as f:
        p.tofile(f)
        delta.tofile(f)
    return p, delta


if __name__ == "__main__":
    stress(Path("target/stress.bin"))
