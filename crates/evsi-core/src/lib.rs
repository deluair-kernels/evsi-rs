//! Trial design under a discrete, equally weighted PSA prior.
mod exact;
pub use exact::BinaryPrior;
pub mod input;
mod matrix;
mod regression;
mod trial;
pub mod uncertainty;
use matrix::*;

#[derive(Clone, Copy, Debug)]
pub enum Endpoint {
    Binary,
    Continuous { sd: f64 },
    Survival,
}
#[derive(Clone, Copy, Debug)]
pub enum Method {
    Exact,
    Importance,
    Nested { inner: usize },
    Moment,
    Gam,
    Gp,
}
#[derive(Clone, Copy)]
pub struct Config {
    pub method: Method,
    pub draws: usize,
    pub seed: u64,
    pub threads: usize,
    pub population: f64,
    pub fixed: f64,
    pub per_patient: f64,
    pub per_patient_time: f64,
}
#[derive(Debug, Clone, Copy)]
pub struct Point {
    pub n: usize,
    pub follow: f64,
    pub evsi: f64,
    pub cost: f64,
    pub enbs: f64,
    pub mcse: Option<f64>,
    pub min_ess: Option<f64>,
    pub mean_ess: Option<f64>,
}
pub struct Curve {
    pub points: Vec<Point>,
    pub best: Option<Point>,
    pub evpi: f64,
}
pub struct Psa {
    arms: usize,
    rows: usize,
    endpoints: Vec<Endpoint>,
    theta: Vec<f64>,
    nb: Vec<f64>,
    mean: Vec<f64>,
}
fn maximum(x: &[f64]) -> f64 {
    x.iter().copied().fold(0., f64::max)
}
impl Psa {
    /// Net benefits and endpoint-major arm parameters, one joint draw per row.
    pub fn new(
        arms: usize,
        endpoints: Vec<Endpoint>,
        rows: &[Vec<f64>],
    ) -> Result<Self, &'static str> {
        if arms < 2
            || endpoints.is_empty()
            || rows.len() < 2
            || endpoints
                .iter()
                .any(|e| matches!(e,Endpoint::Continuous{sd} if !sd.is_finite() || *sd<=0.))
        {
            return Err("need >=2 arms and rows, endpoints and positive finite SDs");
        }
        let mut theta = vec![];
        let mut nb = vec![];
        for row in rows {
            if Some(row.len()) != arms.checked_mul(1 + endpoints.len())
                || !row.iter().all(|v| v.is_finite())
            {
                return Err("invalid PSA width or nonfinite cell");
            }
            for (e, values) in endpoints.iter().zip(row[arms..].chunks_exact(arms)) {
                for &x in values {
                    if match e {
                        Endpoint::Binary => !(0. ..=1.).contains(&x),
                        Endpoint::Survival => x <= 0.,
                        _ => false,
                    } {
                        return Err("probability outside [0,1] or nonpositive hazard");
                    }
                    theta.push(x)
                }
            }
            nb.extend(row[1..arms].iter().map(|x| x - row[0]));
        }
        let mean = means(&nb, arms - 1);
        if !mean.iter().all(|x| x.is_finite()) {
            return Err("net benefit overflow");
        }
        Ok(Self {
            arms,
            rows: rows.len(),
            endpoints,
            theta,
            nb,
            mean,
        })
    }
    pub fn evaluate(
        &self,
        sizes: &[usize],
        times: &[f64],
        cfg: Config,
    ) -> Result<Curve, &'static str> {
        let d = self.arms - 1;
        if sizes.is_empty()
            || times.is_empty()
            || sizes.contains(&0)
            || sizes.iter().any(|&n| n > u32::MAX as usize)
            || times.iter().any(|t| {
                !t.is_finite()
                    || *t < 0.
                    || (*t == 0.
                        && self
                            .endpoints
                            .iter()
                            .any(|e| matches!(e, Endpoint::Survival)))
            })
            || cfg.draws < 2
            || cfg.threads == 0
            || matches!(cfg.method, Method::Nested { inner: 0 })
            || [
                cfg.population,
                cfg.fixed,
                cfg.per_patient,
                cfg.per_patient_time,
            ]
            .iter()
            .any(|x| !x.is_finite() || *x < 0.)
        {
            return Err("invalid grid, draws, threads, population or costs");
        }
        let base = maximum(&self.mean);
        let evpi = self.nb.chunks_exact(d).map(maximum).sum::<f64>() / self.rows as f64 - base;
        let mut curve = Curve {
            points: vec![],
            best: None,
            evpi,
        };
        let laws = self.likelihood(cfg.method);
        let moment = matches!(cfg.method, Method::Moment)
            .then(|| self.moment_prior())
            .transpose()?;
        let exact = matches!(cfg.method, Method::Exact)
            .then(|| self.prepare_exact())
            .transpose()?;
        for &n in sizes {
            let integrated = exact.as_ref().map(|f| f(n, cfg.threads)).transpose()?;
            for &follow in times {
                let cost = cfg.fixed
                    + n as f64
                        * self.arms as f64
                        * (cfg.per_patient + follow * cfg.per_patient_time);
                let (evsi, ess, min_ess, mcse) = if let Some(v) = integrated {
                    (v, None, None, None)
                } else {
                    let (values, ess, min_ess) =
                        self.run(n, follow, cfg, moment.as_ref(), &laws)?;
                    if !values.iter().all(|v| v.is_finite()) {
                        return Err("nonfinite estimates");
                    }
                    let mc = matches!(cfg.method, Method::Importance | Method::Nested { .. });
                    let (v, se) = uncertainty::summarize(&values, &self.mean, mc)?;
                    (v, ess, min_ess, se)
                };
                let enbs = cfg.population * evsi - cost;
                if !enbs.is_finite() || !evpi.is_finite() {
                    return Err("numeric overflow, rescale inputs");
                }
                let p = Point {
                    n,
                    follow,
                    evsi,
                    cost,
                    enbs,
                    mean_ess: ess,
                    min_ess,
                    mcse,
                };
                if enbs > 0. && curve.best.is_none_or(|b| enbs > b.enbs) {
                    curve.best = Some(p)
                }
                curve.points.push(p);
            }
        }
        Ok(curve)
    }
}

/// Integrate positive incremental net benefit over enumerated outcomes.
/// Rows are likelihoods P(outcome | PSA draw). Caller supplies normalized columns.
pub fn binary_decision_evsi(delta: &[f64], likelihood: &[f64]) -> f64 {
    assert!(
        !delta.is_empty() && !likelihood.is_empty() && likelihood.len().is_multiple_of(delta.len())
    );
    let mut total = 0.;
    // Reuse each contrast vector load across four outcome rows.
    let n = delta.len();
    let mut blocks = likelihood.chunks_exact(4 * n);
    for block in &mut blocks {
        let (a, rest) = block.split_at(n);
        let (b, rest) = rest.split_at(n);
        let (c, d) = rest.split_at(n);
        let mut sums = [[0.; 8]; 4];
        for ((((x, wa), wb), wc), wd) in delta
            .as_chunks::<8>()
            .0
            .iter()
            .zip(a.as_chunks::<8>().0)
            .zip(b.as_chunks::<8>().0)
            .zip(c.as_chunks::<8>().0)
            .zip(d.as_chunks::<8>().0)
        {
            for k in 0..8 {
                sums[0][k] = x[k].mul_add(wa[k], sums[0][k]);
                sums[1][k] = x[k].mul_add(wb[k], sums[1][k]);
                sums[2][k] = x[k].mul_add(wc[k], sums[2][k]);
                sums[3][k] = x[k].mul_add(wd[k], sums[3][k]);
            }
        }
        for (acc, w) in sums.into_iter().zip([a, b, c, d]) {
            let mut sum = acc.into_iter().sum::<f64>();
            for i in n / 8 * 8..n {
                sum += delta[i] * w[i]
            }
            total += sum.max(0.);
        }
    }
    for w in blocks.remainder().chunks_exact(delta.len()) {
        let mut acc = [0.; 8];
        for (x, y) in delta.as_chunks::<8>().0.iter().zip(w.as_chunks::<8>().0) {
            for k in 0..8 {
                acc[k] = x[k].mul_add(y[k], acc[k]);
            }
        }
        let mut sum = acc.into_iter().sum::<f64>();
        for i in delta.len() / 8 * 8..delta.len() {
            sum += delta[i] * w[i]
        }
        total += sum.max(0.);
    }
    (total - delta.iter().sum::<f64>().max(0.)) / delta.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> Config {
        Config {
            method: Method::Importance,
            draws: 4096,
            seed: 23,
            threads: 2,
            population: 100.,
            fixed: 0.,
            per_patient: 1.,
            per_patient_time: 1.,
        }
    }
    #[test]
    fn invalid_inputs() {
        let rows = [vec![0., 1., 0., 1.], vec![0., -1., 0., 0.]];
        for e in [Endpoint::Survival, Endpoint::Continuous { sd: 0. }] {
            assert!(Psa::new(2, vec![e], &rows).is_err())
        }
        assert!(Psa::new(3, vec![Endpoint::Binary], &rows).is_err());
        let p = Psa::new(2, vec![Endpoint::Binary], &rows).unwrap();
        assert!(p.evaluate(&[0], &[1.], config()).is_err());
        assert!(p.evaluate(&[1], &[f64::NAN], config()).is_err());
        assert!(
            p.evaluate(
                &[1],
                &[1.],
                Config {
                    method: Method::Nested { inner: 0 },
                    ..config()
                }
            )
            .is_err()
        );
    }
    #[test]
    fn optimize_grid_and_no_trial() {
        let rows = [vec![0., 1., 0., 1.], vec![0., -1., 0., 0.]];
        let p = Psa::new(2, vec![Endpoint::Binary], &rows).unwrap();
        let grid = p.evaluate(&[2, 1], &[2., 1.], config()).unwrap();
        let best = grid.best.unwrap();
        assert_eq!(grid.points.len(), 4);
        assert_eq!((best.n, best.follow, best.cost), (1, 1., 4.));
        assert!((best.enbs - 46.).abs() < 0.1);
        assert!(p.evaluate(&[100], &[1.], config()).unwrap().best.is_none());
    }
    #[test]
    fn exact_reduction_including_remainders() {
        for n in 1..36 {
            let delta: Vec<_> = (0..n).map(|i| i as f64 - 10.).collect();
            let w: Vec<_> = (0..7)
                .flat_map(|j| (0..n).map(move |i| f64::from(i % 7 == j)))
                .collect();
            let expected = (delta.iter().map(|x| x.max(0.)).sum::<f64>()
                - delta.iter().sum::<f64>().max(0.))
                / n as f64;
            let gain = binary_decision_evsi(&delta, &w);
            if n <= 7 {
                assert_eq!(gain, expected)
            }
            let naive = (w.chunks(n).map(|r| dot(&delta, r).max(0.)).sum::<f64>()
                - delta.iter().sum::<f64>().max(0.))
                / n as f64;
            assert_eq!(gain, naive);
        }
    }
}
