# evsi-rs

Estimate the value of a proposed trial from joint probabilistic sensitivity analysis (PSA) draws. Compare balanced trial sizes and follow-up times against the option of doing no trial. The Rust library and CLI have no third-party runtime dependencies.

## Decision model

Let `B_a` be net benefit per eligible patient for arm `a`, and `Y` the future trial data. All arms, including the comparator, are decision options.

```text
EVSI(n,t) = E_Y[max_a E(B_a | Y)] - max_a E(B_a)
EVPI      = E[max_a B_a] - max_a E(B_a)
Cost(n,t) = fixed + arms × n × (per_patient + t × per_patient_time)
ENBS(n,t) = population × EVSI(n,t) - Cost(n,t)
```

The optimizer returns the first positive maximum in size-major grid order. No trial wins at zero. Population is the effective eligible population supplied by the analyst. Include discounting and implementation adjustments in the inputs. Follow-up affects the survival likelihood and time costs. It does not automatically reduce the eligible population.

## Input and CLI

Build with stable Rust and Cargo using `cargo build --release`. Supply a headerless numeric CSV with at least two equally weighted rows. Each row represents one joint draw. List all arm net benefits first, followed by one block of arm parameters per endpoint, always in the same arm order. Rows retain dependence across parameters and benefits. Conditional on a draw, observations are independent across arms, participants and endpoints.

| Endpoint | PSA parameter per arm | Simulated sufficient statistics |
|---|---|---|
| `binary` | Success probability in [0,1] | Binomial success count |
| `normal:SD` | Mean, with known common positive SD in the endpoint argument | Sample mean with standard error SD/√n |
| `survival` | Positive constant hazard per time unit | Failure count and total time at risk under administrative censoring at t |

For two arms with binary and survival endpoints, the six columns are `B0,B1,p0,p1,h0,h1`. Use the same time unit for hazards, follow-up and costs. The following command uses analyst-supplied economic inputs and evaluates three per-arm sizes at two horizons.

```sh
target/release/evsi psa.csv 2 binary,survival is 50,100,200 1,2 \
  "$POP" "$FIXED" "$PATIENT" "$PATIENT_TIME" 10000 17 4 > curve.csv
```

The last three arguments specify predictive draws, seed and maximum threads. CSV on stdout gives n per arm, follow-up, EVSI, cost, ENBS, mean effective sample size (ESS) where applicable, and EVPI. The optimum goes to stderr. Use `evsi --help` for argument order.

## Library

Add `evsi-core` from this Git repository with Cargo. Pass the same row layout as the CLI.

```rust
use evsi_core::{Config, Curve, Endpoint, Psa};

fn design(rows: &[Vec<f64>], config: Config) -> Result<Curve, &'static str> {
    let psa = Psa::new(2, vec![Endpoint::Binary, Endpoint::Survival], rows)?;
    psa.evaluate(&[50, 100, 200], &[1.0, 2.0], config)
}
```

`Config` takes `method`, `draws`, `seed`, `threads`, `population`, `fixed`, `per_patient` and `per_patient_time`. Inspect `curve.points` for the full surface and `curve.best` for the optimal design. `None` selects no trial.

## Estimators

All methods work on incremental net benefits relative to arm zero. Estimated posterior means are recentered at the PSA mean before maximizing. This enforces the prior mean identity across simulated trials.

| CLI | Rust method | Computation |
|---|---|---|
| `is` | `Importance` | Menzies-style prior importance sampling. Normalize log likelihoods over all PSA rows after subtracting the maximum. ESS is 1/Σw² for normalized weights. |
| `nested:K` | `Nested { inner: K }` | Simulate predictive trials in parallel. Draw K independent categorical posterior samples per trial using cumulative weights. Compare with IS as K increases. |
| `mm` | `Moment` | Heath-style moment matching. Subtract mean posterior covariance from prior covariance. Whiten benefits conditional on distinct study parameter vectors and recolor with the target covariance root. Small and negative eigenvalues are truncated. |
| `gam` | `Gam` | Strong-style regression on simulated summaries with additive penalized cubic splines. Five basis knots at standardized values −1.5, −0.75, 0, 0.75 and 1.5. |
| `gp` | `Gp` | Sparse Gaussian process regression with linear mean, unit-length squared exponential kernel on standardized summaries, noise ratio 0.05 and up to 96 inducing observations. |

See the [comparative methods study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7968749/) and [Heath’s treatment of multi-decision covariance matching](https://discovery.ucl.ac.uk/id/eprint/10050229/1/Heath_10050229_thesis.pdf). These are implementations for a discrete PSA prior.

**Interpretation limits.** IS and nested sampling share the same empirical support. A low ESS calls for richer PSA coverage. Finite inner samples can inflate the expected maximum. Moment matching uses exact parameter ties to average nuisance draws and approximates distribution shape. Regression uses fixed smoothing and in-sample predictions. Repeat with different seeds, check convergence and compare near-optimal designs with IS. Estimates can exceed EVPI through approximation or sampling error. There are no confidence intervals, staggered recruitment, competing risks or correlated residuals. No clinical dataset or incumbent-package equivalence study is claimed.

## Local verification and benchmark

Run `scripts/verify.sh` with stable Rust, rustfmt, Clippy, Clang and uv. Set `PYTHON` to an interpreter with NumPy and SciPy to use an existing environment. The script checks repository hygiene, builds and tests release binaries, validates analytical cases and regenerates [benchmarks/results.json](benchmarks/results.json).

The benchmark integrates two-decision EVSI over 257 binomial outcomes for 2,048 midpoint nodes of a uniform prior, with incremental benefit p − 0.5. SciPy constructs a shared likelihood matrix at n = 256. Rounding the CDF to multiples of 2⁻²⁹ before differencing makes the reductions exactly representable. The unrounded continuous-prior result is checked independently to absolute tolerance 10⁻⁷.

Apple M5 Max, native CPU tuning, two warm-up batches and 11 timed batches of 32 calls. Medians per call from [the recorded run](benchmarks/results.json) exclude process startup, file I/O and likelihood generation.

| Implementation | Median µs | Time / Rust |
|---|---:|---:|
| Rust release | 44.424 | 1.00× |
| Clang -O3 | 52.968 | 1.19× |
| NumPy einsum | 172.800 | 3.89× |

All three returned `0.12451360874550077`. These timings cover `binary_decision_evsi`, a standalone exact reduction for enumerated likelihoods. They do not measure simulation, regression fitting or an entire design grid.
