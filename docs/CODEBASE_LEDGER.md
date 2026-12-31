# Codebase ledger

## 2026-12-31 · empirical trial design

| Source | Responsibility |
|---|---|
| `crates/evsi-core/src/lib.rs` | Input invariants, incremental benefits, EVPI, design costs, grid selection and the legacy enumerated-likelihood API |
| `input.rs` | Quoted CSV, numeric JSON matrices, explicit complete-case handling and CMS discharge scenario |
| `trial.rs` | Predictive-index SplitMix64 streams, simulated sufficient statistics, scoped workers, cached likelihood columns, 512-row log-weight tiles, ESS and posterior resampling |
| `regression.rs` | Two-fold cross-fitting, training-only scaling and distinct GP centers, augmented penalized SVD with multiple responses |
| `matrix.rs` | Conditional benefit averaging at exact parameter ties, symmetric eigen decomposition with convergence checks, covariance whitening and recoloring |
| `exact.rs` | Mixed-radix binary counts, reflected two-decision integration, parallel reduction before maximization, policy scores |
| `uncertainty.rs` | Centering-adjusted Monte Carlo error, empirical row and cluster refits, intercept-only robust policy-score inference |
| `crates/evsi-cli/src/main.rs` | Endpoints, economics, input options, pointwise CSV and optimum on stderr |
| `data/MANIFEST.md`, `benchmarks/empirical.py` | Staged FY 2024 hospital extract, conditional rate simulation and stress format |
| `benchmarks/check.py`, `kernel.rs`, `reference.c`, `reference.R` | Analytical and empirical validation, in-process timers, shared unrounded data, native and statistical references |
| `scripts/verify.sh` | Local repository checks, release toolchain, tests and measured JSON report |
| `scripts/report.py` | Render README result tables from the recorded JSON |

The original benchmark rounded synthetic CDFs and timed only a supplied-matrix reduction. The new benchmark includes likelihood generation and decision optimization. It excludes file reading, prior preparation and PSA generation. The former scalar Cholesky solver used normal equations on the estimation sample. Cross-fitting now separates estimation from prediction. The previous row-major likelihood loop rebuilt coefficients for every point. The tiled engine reuses them across the grid and skips invariant parameters. Constant study parameters now produce zero EVSI even for a finite nested sample.

## Verification coverage

Rust tests cover validation, no trial, singular targets, covariance transformation and overflow, exact multi-arm outcomes, reflection boundaries, score identities, worker partitions, bootstrap reproducibility, centering influence, robust variances and scalar integration tails. Python adds CLI format failures, analytical Bernoulli, normal and censored exponential checks, three-arm identification, thread reproducibility, empirical curves, SciPy parity and the engine comparisons. There are no hosted workflows.

## Remaining boundaries

Only the exact binary kernel has cross-language timing and tight numerical parity. Sampling and metamodel checks use approximation tolerances. Equal PSA weights, conditional independence, balanced allocation and constant hazards are substantive assumptions. The hospital example supplies neither a causal treatment contrast nor a validated economic evaluation. The benchmark does not establish interchangeability with voi, BCEA or SAVI.
