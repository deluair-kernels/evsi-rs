# Data manifest

| File | Vintage | Records excluding header | Fields | Bytes |
|---|---|---:|---:|---:|
| [cms_hcris_fy2024_sth.csv](cms_hcris_fy2024_sth.csv) | FY 2024 | 2,977 | 18 | 461,270 |

SHA-256 `610e1b61c4cbe36a2cca7e1cf853f60874140638bb40924c62bf0945a63dcdf3`

Copied byte for byte from `/tmp/sota-data/cms_hcris_fy2024_sth.csv`. The staged short-term hospital extract comes from the [CMS Healthcare Provider Cost Reporting Information System, Hospital Form 2552-10](https://www.cms.gov/data-research/statistics-trends-and-reports/cost-reports). The extract was supplied without its original filtering code, archive revision or retrieval date. Its checksum identifies the exact input here. It covers a subset of reports and should not be treated as the full CMS archive.

There are 2,977 distinct report IDs and provider CCNs. Both `discharges` and `ip_days` are positive on all rows. The scenario uses these two fields only, with equal weight per report. Neither patient-level event times nor randomized effects are available.

## Generated stress input

[empirical.py](../benchmarks/empirical.py) draws 48 conditional rates per hospital, assuming exponential stays and a prior proportional to 1/rate. The gamma shape is discharges and the scale is 1/ip_days. NumPy default_rng seed 173, shape (48, 2977), C order. For each rate λ, set p = 1 − exp(−4λ). The temporary file stores 142,896 values of p followed by 142,896 values of p − 0.60, native binary64. These are modeled PSA rows sharing 2,977 observed reports. See [results.json](../benchmarks/results.json) for the generated file hash and software versions.
