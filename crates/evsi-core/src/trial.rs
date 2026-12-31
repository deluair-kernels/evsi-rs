use super::*;

pub(super) struct Rng(pub(super) u64);
impl Rng {
    pub(super) fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((x ^ (x >> 31)) >> 12) as f64 + 0.5) / 4503599627370496.
    }
    fn normal(&mut self) -> f64 {
        (-2. * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
}
type Simulation = (Vec<f64>, Option<f64>, Option<f64>);
pub(super) struct Likelihood {
    informative: Vec<bool>,
    columns: Vec<(usize, Law)>,
}
enum Law {
    Binomial(Vec<f64>, Vec<f64>),
    Normal(Vec<f64>, f64),
    Exponential(Vec<f64>, Vec<f64>),
}
impl Likelihood {
    // Tile the PSA axis to keep the current log weights in L1 while
    // applying each informative endpoint in a branch-free inner loop.
    fn weights(&self, n: f64, data: &[f64], weights: &mut [f64]) -> f64 {
        const TILE: usize = 512;
        let mut high = f64::NEG_INFINITY;
        for (block, w) in weights.chunks_mut(TILE).enumerate() {
            let offset = block * TILE;
            w.fill(0.);
            for (j, law) in &self.columns {
                let a = data[2 * j];
                let add = |w: &mut [f64], scale: f64, col: &[f64]| {
                    if scale != 0. {
                        for (v, x) in w.iter_mut().zip(&col[offset..]) {
                            *v += scale * x;
                        }
                    }
                };
                match law {
                    Law::Binomial(lp, lq) => {
                        add(w, a, lp);
                        add(w, n - a, lq);
                    }
                    Law::Exponential(log_rate, rate) => {
                        add(w, a, log_rate);
                        add(w, -data[2 * j + 1], rate);
                    }
                    Law::Normal(mean, sd) => {
                        for (v, x) in w.iter_mut().zip(&mean[offset..]) {
                            *v -= 0.5 * n * ((a - x) / sd).powi(2);
                        }
                    }
                }
            }
            high = w.iter().copied().fold(high, f64::max);
        }
        high
    }
}

impl Psa {
    pub(super) fn likelihood(&self, method: Method) -> Likelihood {
        let p = self.endpoints.len() * self.arms;
        let informative: Vec<_> = (0..p)
            .map(|j| self.theta.chunks_exact(p).any(|r| r[j] != self.theta[j]))
            .collect();
        let mut columns = Vec::new();
        if !matches!(method, Method::Gam | Method::Gp | Method::Exact) {
            for (j, &keep) in informative.iter().enumerate() {
                if !keep {
                    continue;
                }
                let x: Vec<_> = self.theta.chunks_exact(p).map(|r| r[j]).collect();
                let log = || x.iter().map(|v| v.ln()).collect();
                let law = match self.endpoints[j / self.arms] {
                    Endpoint::Binary => {
                        Law::Binomial(log(), x.iter().map(|v| (-v).ln_1p()).collect())
                    }
                    Endpoint::Continuous { sd } => Law::Normal(x, sd),
                    Endpoint::Survival => Law::Exponential(log(), x),
                };
                columns.push((j, law));
            }
        }
        Likelihood {
            informative,
            columns,
        }
    }
    fn simulate(&self, n: usize, time: f64, rng: &mut Rng, data: &mut [f64]) -> usize {
        let idx = (rng.uniform() * self.rows as f64) as usize;
        let p = self.arms * self.endpoints.len();
        for (j, (&x, out)) in self.theta[idx * p..][..p]
            .iter()
            .zip(data.as_chunks_mut::<2>().0)
            .enumerate()
        {
            out.fill(0.);
            match self.endpoints[j / self.arms] {
                Endpoint::Binary => {
                    for _ in 0..n {
                        out[0] += f64::from(rng.uniform() < x)
                    }
                }
                Endpoint::Continuous { sd } => out[0] = x + sd / (n as f64).sqrt() * rng.normal(),
                Endpoint::Survival => {
                    for _ in 0..n {
                        let t = -rng.uniform().ln() / x;
                        out[0] += f64::from(t <= time);
                        out[1] += t.min(time);
                    }
                }
            }
        }
        idx
    }

    pub(super) fn run(
        &self,
        n: usize,
        time: f64,
        c: Config,
        prior: Option<&MomentPrior>,
        laws: &Likelihood,
    ) -> Result<Simulation, &'static str> {
        let p = self.endpoints.len() * self.arms;
        let d = self.arms - 1;
        let reg = matches!(c.method, Method::Gam | Method::Gp);
        let informative = &laws.informative;
        if !informative.iter().any(|&v| v) {
            let ess = (!reg).then_some(self.rows as f64);
            return Ok((vec![0.; d], ess, ess));
        }
        let width = if reg {
            2 * p + d
        } else if prior.is_some() {
            d * d + 1
        } else {
            d + 1
        };
        let mut result = vec![
            0.;
            width
                .checked_mul(c.draws)
                .filter(|&v| v <= isize::MAX as usize / 8)
                .ok_or("draw count too large")?
        ];
        let block = c.draws.div_ceil(
            c.threads
                .min(std::thread::available_parallelism().map_or(1, usize::from)),
        );
        std::thread::scope(|s| {
            for (b, chunk) in result.chunks_mut(block * width).enumerate() {
                s.spawn(move || {
                    let mut w = vec![0.; if reg { 0 } else { self.rows }];
                    let mut data = vec![0.; 2 * p];
                    let mut mu = vec![0.; d];
                    for (i, out) in chunk.chunks_exact_mut(width).enumerate() {
                        let mut rng = Rng(c.seed.wrapping_add(
                            ((b * block + i) as u64).wrapping_mul(0xd1342543de82ef95),
                        ));
                        let idx = self.simulate(n, time, &mut rng, &mut data);
                        if reg {
                            for (j, &keep) in informative.iter().enumerate() {
                                if keep {
                                    out[2 * j..2 * j + 2].copy_from_slice(&data[2 * j..2 * j + 2])
                                }
                            }
                            out[2 * p..].copy_from_slice(&self.nb[idx * d..][..d]);
                            continue;
                        }
                        let high = laws.weights(n as f64, &data, &mut w);
                        let (mut z, mut ss) = (0., 0.);
                        mu.fill(0.);
                        for (v, row) in w.iter_mut().zip(self.nb.chunks_exact(d)) {
                            *v = (*v - high).exp();
                            z += *v;
                            ss += *v * *v;
                            for k in 0..d {
                                mu[k] += *v * row[k]
                            }
                        }
                        out[0] = z * z / ss;
                        for x in &mut mu {
                            *x /= z
                        }
                        let vals = &mut out[1..];
                        match c.method {
                            Method::Nested { inner } => {
                                let mut cum = 0.;
                                for x in &mut w {
                                    cum += *x;
                                    *x = cum
                                }
                                for _ in 0..inner {
                                    let u = rng.uniform() * z;
                                    let r = w.partition_point(|&v| v <= u).min(self.rows - 1);
                                    for (k, v) in vals.iter_mut().enumerate() {
                                        *v += self.nb[r * d + k] / inner as f64
                                    }
                                }
                            }
                            Method::Moment => {
                                for (&v, row) in w.iter().zip(self.nb.chunks_exact(d)) {
                                    for j in 0..d {
                                        for k in 0..d {
                                            vals[j * d + k] +=
                                                v / z * (row[j] - mu[j]) * (row[k] - mu[k]);
                                        }
                                    }
                                }
                            }
                            _ => vals.copy_from_slice(&mu),
                        }
                    }
                });
            }
        });
        if !result.iter().all(|x| x.is_finite()) {
            return Err("nonfinite simulation or posterior weights");
        }
        if reg {
            return Ok((regression::fit(&result, 2 * p, d, c.method)?, None, None));
        }
        let min = result
            .chunks_exact(width)
            .map(|r| r[0])
            .fold(f64::INFINITY, f64::min);
        let ess = result.chunks_exact(width).map(|r| r[0]).sum::<f64>() / c.draws as f64;
        if let Some(prior) = prior {
            let cov = means(&result, width);
            return Ok((prior.transform(&cov[1..], d)?, Some(ess), Some(min)));
        }
        for i in 0..c.draws {
            result.copy_within(i * width + 1..(i + 1) * width, i * d)
        }
        result.truncate(d * c.draws);
        Ok((result, Some(ess), Some(min)))
    }
}
