# Codebase ledger

## 2026-12-30 (America/New_York)

| Source | Responsibility |
|---|---|
| `crates/evsi-core/src/lib.rs` | PSA validation, incremental benefits, grid search, EVPI, EVSI, ENBS and four-row blocked exact integration |
| `trial.rs` | SplitMix64 streams keyed by predictive index, sufficient statistics, precomputed likelihood coefficients, posterior weights, ESS and nested resampling |
| `matrix.rs` | Empirical conditional means, population covariance, symmetric Jacobi decomposition and moment transformation |
| `regression.rs` | Standardization, additive cubic and sparse GP bases, multi-response penalized Cholesky solve |
| `crates/evsi-cli/src/main.rs` | Numeric CSV input, design options, machine-readable curves and optimum |
| `benchmarks/` | In-process Rust and Clang kernels, SciPy quadrature, NumPy reference and generated measurements |

**Verified locally** with `scripts/verify.sh`. Four release tests cover validation, grid economics, covariance recoloring and scalar parity for blocked reductions with tails. Python checks all five methods on Bernoulli and three-arm revealing experiments, one versus three threads on the binary design, Gaussian and censored exponential analytical IS values, and no-information and no-trial cases. All timed implementations agree bit for bit in [results.json](../benchmarks/results.json).

**Resolved** GP shrinkage on the revealing multi-arm design with an ancillary normal endpoint. The fit now includes a linear trend and removes summaries with invariant generating parameters.

**Conventions** Equal PSA weights, balanced n per arm, nonnegative costs, positive survival horizons. Mean ESS is absent for regression. No hosted CI. Benchmarks cover exact integration only. Nested validation shares IS support and cannot diagnose missing prior mass.
