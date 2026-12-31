# evsi-rs

Choose a balanced trial size and follow-up time from probabilistic sensitivity analysis (PSA) draws. The Rust library and CLI compare every design with doing no trial. They support two or more decisions and combinations of binary, normal and administratively censored exponential outcomes.

## Run the hospital example

```sh
cargo build --release --locked
reports=data/cms_hcris_fy2024_sth.csv
target/release/evsi "$reports" 2 binary exact 8,16,32,64,128,256,512 4 \
  10000 10 0.2 0.01 4096 17 4 --hcris --bootstrap=200
target/release/evsi "$reports" 2 survival is 32,48,64,80,96,128 1,2,4,8,12,16,24 \
  10000 10 0.2 0.01 4096 17 4 --hcris
```

The [FY 2024 CMS extract](data/MANIFEST.md) records hospital activity. Suppose a new site's discharge rate is unknown and each observed hospital is equally plausible. Under exponential stays we use λ = discharges / inpatient days. Net benefit is one unit per discharge by day four, so the candidate's expected benefit is p = 1 − exp(−4λ). The comparator is assumed known at 0.60, with constant hazard −log(0.40)/4. Both arms incur recruitment costs. Only the candidate arm updates beliefs.

These are hypothetical planning assumptions. Hospital variation mixes case mix, practice and reporting differences. The reports cannot identify treatment effects. The four-day endpoint stays fixed even when the survival study collects event times for longer.

<!-- empirical:start -->
The 2,977 reports contain 30,656,401 discharges and 154,237,121 inpatient days. Median hospital mean stay was 4.407 days. Under the model, mean p was 0.60389 and EVPI was 0.036897 per person.

**Binary endpoint** · Highest ENBS at **64 per arm**.

| n per arm | EVSI | Bootstrap SE | Trial cost | ENBS |
|---:|---:|---:|---:|---:|
| 8 | 0.0188141 | 0.0009808 | 13.84 | 174.30 |
| 16 | 0.0235472 | 0.0010830 | 17.68 | 217.79 |
| 32 | 0.0277347 | 0.0011482 | 25.36 | 251.99 |
| 64 | 0.0309863 | 0.0011497 | 40.72 | 269.14 |
| 128 | 0.0333994 | 0.0011504 | 71.44 | 262.55 |
| 256 | 0.0349346 | 0.0011391 | 132.88 | 216.47 |
| 512 | 0.0358431 | 0.0011309 | 255.76 | 102.67 |

**Estimator check at 64 per arm**

| Method | EVSI | Difference from exact | MCSE |
|---|---:|---:|---:|
| is | 0.0309902 | +0.0000038 | 0.0004950 |
| mm | 0.0320925 | +0.0011062 | — |
| gam | 0.0311129 | +0.0001266 | — |
| gp | 0.0311103 | +0.0001239 | — |
| nested:512 | 0.0309837 | -0.0000027 | 0.0004973 |

Mean IS effective sample size was 1,518.1, but the minimum was 3.77. Rare simulated outcomes can depend on very few hospitals.

**Censored time to discharge** · ENBS peaks at **64 per arm and 8 days**.

| n per arm | 1 day | 2 days | 4 days | 8 days | 12 days | 16 days | 24 days |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 193.96 | 228.33 | 257.64 | 271.67 | 274.18 | 271.91 | 268.07 |
| 48 | 214.70 | 243.40 | 266.60 | 275.24 | 275.49 | 271.71 | 264.41 |
| 64 | 220.56 | 249.62 | 269.18 | 278.31 | 276.79 | 271.58 | 261.39 |
| 80 | 232.30 | 254.43 | 269.96 | 276.77 | 273.03 | 266.93 | 254.61 |
| 96 | 229.45 | 252.80 | 265.19 | 270.94 | 265.36 | 258.47 | 243.80 |
| 128 | 232.95 | 253.47 | 263.27 | 261.01 | 252.77 | 243.80 | 223.24 |
<!-- empirical:end -->

The binary grid uses exact enumeration and 200 resamples of whole reports. The survival grid uses importance sampling (IS) with 4,096 predictive trials and seed 17. Population is 10,000, fixed cost 10, participant cost 0.20 and follow-up cost 0.01 per participant-day, all in the same benefit units. The optima apply only to these grids. Repeat the survival analysis with more draws and check nearby designs before interpreting small differences.

## Bring your own PSA

```text
evsi FILE ARMS ENDPOINTS METHOD SIZES TIMES POP FIXED PATIENT PATIENT_TIME DRAWS SEED THREADS
     [--header|--json|--hcris] [--drop-missing] [--bootstrap=B]
```

Use one joint draw per row. Supply all arm net benefits first, then a parameter per arm for each endpoint in order. For two arms with binary and survival endpoints the six cells are `B0,B1,p0,p1,h0,h1`. Rows are equally weighted. Dependence within a draw is preserved. Observations are conditionally independent across arms, participants and endpoints.

| Endpoint | Parameter | Trial summary |
|---|---|---|
| `binary` | Probability in [0,1] | Success count |
| `normal:SD` | Mean with known common SD > 0 | Sample mean with SE = SD/√n |
| `survival` | Constant positive hazard | Failures and total time at risk through t > 0 |

CSV defaults to headerless. Use `--header` for a positional header. CSV quoting is supported. JSON files ending in `.json` or passed with `--json` contain an array of row arrays. Missing cells fail by default. With `--drop-missing`, an empty cell, NA, N/A, NaN, null or a single dot drops the row. JSON requires null or quoted missing strings. Wrong widths, infinities and malformed numbers fail. Counts retained and omitted go to stderr. Complete-case deletion may change the prior. The separate `--hcris` adapter reads named hospital columns as described above.

```sh
target/release/evsi joint.csv 2 binary,survival nested:512 50,100 1,2 \
  100000 500 10 1 10000 17 4 --header > curve.csv
target/release/evsi draws.json 3 normal:1.5 gam 25,50,100 0 \
  100000 500 10 0 20000 17 4
```

CSV on stdout gives each design, per-person EVSI and EVPI, cost, ENBS and available diagnostics. Stderr reports the first positive maximum in size-major order. No trial wins ties at zero. Supply an effective eligible population and incorporate discounting in the economics. Follow-up changes survival information and costs. It does not reduce the eligible population automatically.

```text
EVPI      = E[max_a B_a] − max_a E[B_a]
EVSI(n,t) = E_Y[max_a E(B_a | Y)] − max_a E[B_a]
Cost(n,t) = fixed + arms × n × (patient + t × patient_time)
ENBS(n,t) = population × EVSI(n,t) − Cost(n,t)
```

## Estimators and uncertainty

All methods use contrasts to arm zero. Simulated posterior means are recentered to the known PSA mean before optimization. The last three positional arguments set predictive trials (≥2), seed and maximum threads. Exact integration ignores the predictive draw count after validation.

| Method | Computation and limits |
|---|---|
| `exact` | Enumerate varying binomial counts and maximize unnormalized joint gains. Up to 512 per arm and four million outcome–contrast cells. Two decisions and one informative count use a reflected binomial recurrence over 16 PSA rows at a time. |
| `is` | Menzies-style empirical-prior importance sampling. Shift log likelihoods by the maximum and report minimum and mean ESS = 1/Σw² for normalized weights. |
| `nested:K` | K posterior categorical draws per simulated trial. Uses the same finite support as IS. Small K can inflate the expected maximum. |
| `mm` | Heath-style moment matching. Subtract mean posterior covariance from prior covariance. Whiten conditional gains averaged at exact study-parameter ties and recolor with the target covariance. Truncate negative and numerically null modes. Shape is approximate. |
| `gam` | Strong-style additive regression with cubic terms and truncated cubic bases at standardized −1.5, −0.75, 0, 0.75, 1.5. Squared penalty 0.01 on nonlinear coefficients. |
| `gp` | Sparse squared-exponential GP, unit length scale, linear mean, noise ratio 0.05 and up to 96 distinct training centers. |

Both regressions use alternating two-fold cross-fitting, training-only scaling and truncated SVD of the augmented design. Fixed smoothing, extrapolation and sparse summaries can bias EVSI. Estimates may exceed EVPI. Compare against IS and vary seeds. See the [comparative methods study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7968749/). There is no staggered recruitment, competing risk or residual correlation model.

* **mcse** estimates outer simulation error for IS and nested sampling. The influence calculation subtracts each arm's centered posterior mean times its winning frequency. Near decision ties this first-order approximation can be unreliable. It excludes finite-inner bias.
* **bootstrap_se** is the pointwise EVSI standard deviation after refitting resampled PSA rows with common simulation seeds. Multiply by population for ENBS standard error at fixed costs. This does not quantify selection uncertainty for the maximizing size.
* **Library inference** supports cluster resampling via `Psa::bootstrap_se`. For one informative binary count use `BinaryPrior::policy_scores` and `uncertainty::mean_se` with HC0–HC3, CRV1–CRV3 or Bartlett HAC. These are intercept-only fixed-policy score errors. HC1 and HC2 coincide. CRV3 uses the full-estimate-centered delete-cluster correction. HAC uses input order. Choose clusters and lags to match the data. Refitting is preferable if resampling may change decisions.

```rust
use evsi_core::{Config, Curve, Endpoint, Psa};

fn design(rows: &[Vec<f64>], config: Config) -> Result<Curve, &'static str> {
    let psa = Psa::new(2, vec![Endpoint::Binary, Endpoint::Survival], rows)?;
    psa.evaluate(&[50, 100, 200], &[1.0, 2.0], config)
}
```

Use `input::read_psa` for files. `Curve::points` contains the full surface and `Curve::best` is absent when no trial wins.

## Same-host benchmark

[Recorded samples, versions, checksums and parity errors](benchmarks/results.json) cover exact binary EVSI at n = 128. The [stress generator](benchmarks/empirical.py) draws 48 gamma rates conditional on each of 2,977 real reports, giving 142,896 PSA rows. This adds within-hospital rate uncertainty to the example above.

<!-- timing:start -->
Apple M4 on macOS-27.3.1-arm64-arm-64bit. Ratios divide each median by the Rust time at the indicated worker count. Absolute errors use four-worker Rust as reference.

| Engine | Median ms | / Rust 1 | / Rust 4 | EVSI checksum | Absolute error |
|---|---:|---:|---:|---:|---:|
| rust-4 | 0.468437 | 0.34× | 1.00× | 0.033518574834866657 | 0 |
| clang-4 | 0.551625 | 0.40× | 1.18× | 0.033518574834866657 | 0 |
| rust-1 | 1.366911 | 1.00× | 2.92× | 0.033518574834866643 | 1.388e-17 |
| clang-1 | 1.756625 | 1.29× | 3.75× | 0.033518574834866643 | 1.388e-17 |
| NumPy | 6.057042 | 4.43× | 12.93× | 0.033518574834866567 | 9.021e-17 |
| R recurrence | 30.000000 | 21.95× | 64.04× | 0.033518574834866866 | 2.082e-16 |
| R dbinom | 660.000000 | 482.84× | 1408.94× | 0.033518574834867178 | 5.204e-16 |
| SciPy pmf | 726.269458 | 531.32× | 1550.41× | 0.033518574834866567 | 9.021e-17 |
<!-- timing:end -->

Two warm-up batches precede nine measured batches. Native times are per call in batches of eight. Python and R use one call per batch. All clocks run inside the engine. Timings include generation of 129 outcome likelihoods per row, decision integration and native worker creation. They exclude startup, input, rate simulation and preparation of the reusable prior. Rust and Clang use native CPU tuning, optimization level 3, matched partitions and a blocked recurrence. R and NumPy also implement the recurrence. SciPy and R additionally evaluate binomial PMFs directly. Differences in summation order are retained without CDF rounding.

These timings cover one binary integration kernel. No end-to-end speedup for simulation or full trial optimization is implied. The R references use base R. No comparison against installed voi, BCEA or SAVI packages was performed.

## Verify locally

Run `./scripts/verify.sh` with stable Rust, rustfmt, Clippy, Clang and Python with NumPy and SciPy. The script uses `$PYTHON`, then the staged venv if available, then python3. R runs when Rscript is on PATH. It checks repository hygiene, builds and tests release binaries, runs analytical and empirical checks, enforces absolute kernel parity within 1e−10 and rewrites the JSON report. Run `python3 scripts/report.py` to refresh these tables from that report. See the [codebase ledger](docs/CODEBASE_LEDGER.md).
