//! Exact binomial integration. Work with joint (unnormalized) gains so
//! impossible outcomes need neither a division nor a special posterior.
use super::{Endpoint, Psa};

/// Two decisions and one informative binomial count. Prepared arrays are
/// reusable across a size grid. Reflect high probabilities to start at the
/// heavier endpoint, where the initial mass is at least 2^-512.
pub struct BinaryPrior {
    groups: [Group; 2],
    prior: f64,
    len: usize,
}
#[derive(Default)]
struct Group {
    q: Vec<f64>,
    odds: Vec<f64>,
    delta: Vec<f64>,
    index: Vec<usize>,
}
impl BinaryPrior {
    pub fn new(p: &[f64], delta: &[f64]) -> Result<Self, &'static str> {
        if p.len() != delta.len() || p.is_empty() {
            return Err("need aligned nonempty probabilities and benefits");
        }
        let mut groups: [Group; 2] = Default::default();
        for (idx, (&x, &v)) in p.iter().zip(delta).enumerate() {
            if !(0.0..=1.0).contains(&x) || !v.is_finite() {
                return Err("invalid binary prior");
            }
            let g = &mut groups[usize::from(x > 0.5)];
            let q = x.max(1. - x);
            g.q.push(q);
            g.odds.push(x.min(1. - x) / q);
            g.delta.push(v);
            g.index.push(idx);
        }
        Ok(Self {
            groups,
            prior: delta.iter().sum(),
            len: p.len(),
        })
    }

    pub fn evsi(&self, n: usize) -> Result<f64, &'static str> {
        self.evsi_parallel(n, 1)
    }
    /// Split large priors across workers, then combine joint gains
    /// before optimizing the decision for each outcome.
    pub fn evsi_parallel(&self, n: usize, threads: usize) -> Result<f64, &'static str> {
        if threads == 0 {
            return Err("need positive thread count");
        }
        let workers = threads.min(self.len.div_ceil(8192));
        let gain = if workers == 1 {
            self.gains(n, 0, 1)?
        } else {
            let workers = workers.min(std::thread::available_parallelism().map_or(1, usize::from));
            std::thread::scope(|scope| {
                let jobs: Vec<_> = (1..workers)
                    .map(|i| scope.spawn(move || self.gains(n, i, workers)))
                    .collect();
                let mut sum = self.gains(n, 0, workers)?;
                for job in jobs {
                    let part = job.join().map_err(|_| "worker failed")??;
                    for (a, x) in sum.iter_mut().zip(part) {
                        *a += x;
                    }
                }
                Ok::<_, &'static str>(sum)
            })?
        };
        let v = (gain[..=n].iter().map(|v| v.max(0.)).sum::<f64>() - self.prior.max(0.))
            / self.len as f64;
        if !v.is_finite() {
            return Err("binary gain overflow");
        }
        Ok(v.max(0.))
    }

    /// Row contributions to the EVSI of the fitted decision rule, in
    /// original PSA order. Ties favor the comparator.
    pub fn policy_scores(&self, n: usize) -> Result<Vec<f64>, &'static str> {
        let gains = self.gains(n, 0, 1)?;
        let mut scores = vec![0.; self.len];
        for (side, g) in self.groups.iter().enumerate() {
            for (i, &idx) in g.index.iter().enumerate() {
                let mut mass = g.q[i].powi(n as i32);
                let mut choose = 0.;
                for k in 0..=n {
                    if gains[if side == 0 { k } else { n - k }] > 0. {
                        choose += mass;
                    }
                    mass *= g.odds[i] * ((n - k) as f64 / (k + 1) as f64);
                }
                scores[idx] = g.delta[i] * (choose - f64::from(self.prior > 0.));
            }
        }
        Ok(scores)
    }

    fn gains(&self, n: usize, worker: usize, workers: usize) -> Result<[f64; 513], &'static str> {
        if !(1..=512).contains(&n) {
            return Err("exact requires 1..512 per arm");
        }
        let mut gain = [0.; 513];
        // C(n,k) is common across the PSA, so apply it once per
        // outcome after summation. Even C(512,256) fits in binary64.
        let mut choose = [1.; 513];
        for k in 1..=n {
            choose[k] = choose[k - 1] * ((n + 1 - k) as f64 / k as f64);
        }
        for (side, g) in self.groups.iter().enumerate() {
            let mut sums = [[0.; 16]; 513];
            let range = g.q.len() * worker / workers..g.q.len() * (worker + 1) / workers;
            for ((qs, odds), delta) in g.q[range.clone()]
                .chunks(16)
                .zip(g.odds[range.clone()].chunks(16))
                .zip(g.delta[range].chunks(16))
            {
                let mut w = [0.; 16];
                let mut o = [0.; 16];
                o[..odds.len()].copy_from_slice(odds);
                let mut base = [0.; 16];
                base[..qs.len()].copy_from_slice(qs);
                w[..qs.len()].copy_from_slice(delta);
                let mut exponent = n;
                while exponent > 0 {
                    if exponent & 1 != 0 {
                        for i in 0..16 {
                            w[i] *= base[i];
                        }
                    }
                    exponent >>= 1;
                    if exponent > 0 {
                        for v in &mut base {
                            *v *= *v;
                        }
                    }
                }
                for i in 0..16 {
                    sums[0][i] += w[i];
                }
                for acc in &mut sums[1..=n] {
                    for i in 0..16 {
                        w[i] *= o[i];
                        acc[i] += w[i];
                    }
                }
            }
            for (k, s) in sums[..=n].iter().enumerate() {
                gain[if side == 0 { k } else { n - k }] += choose[k] * s.iter().sum::<f64>();
            }
        }
        if !self.prior.is_finite() || !gain.iter().all(|x| x.is_finite()) {
            return Err("binary gain overflow");
        }
        Ok(gain)
    }
}

impl Psa {
    // Compile the informative columns once per grid. Known arm
    // probabilities integrate to one and do not enlarge the outcome space.
    pub(super) fn prepare_exact(
        &self,
    ) -> Result<impl Fn(usize, usize) -> Result<f64, &'static str> + '_, &'static str> {
        if !self.endpoints.iter().all(|e| matches!(e, Endpoint::Binary)) {
            return Err("exact requires binary endpoints");
        }
        let p = self.arms * self.endpoints.len();
        let cols: Vec<_> = (0..p)
            .filter(|&j| self.theta.chunks_exact(p).any(|r| r[j] != self.theta[j]))
            .collect();
        let binary = if cols.len() == 1 && self.arms == 2 {
            let prob: Vec<_> = self.theta.chunks_exact(p).map(|r| r[cols[0]]).collect();
            Some(BinaryPrior::new(&prob, &self.nb)?)
        } else {
            None
        };
        Ok(move |n, threads| {
            if !(1..=512).contains(&n) {
                return Err("exact requires 1..512 per arm");
            }
            if cols.is_empty() {
                return Ok(0.);
            }
            if let Some(bp) = &binary {
                return bp.evsi_parallel(n, threads);
            }
            self.enumerate(n, &cols)
        })
    }
    fn enumerate(&self, n: usize, cols: &[usize]) -> Result<f64, &'static str> {
        let p = self.arms * self.endpoints.len();
        // Mixed radix enumeration over varying counts only. Guard the
        // Cartesian product before allocating any outcome storage.
        let d = self.arms - 1;
        let outcomes = cols
            .iter()
            .try_fold(1usize, |a, _| a.checked_mul(n + 1))
            .filter(|&k| k <= 4_000_000 / d)
            .ok_or("exact grid too large, use is")?;
        let mut gains = vec![0.; outcomes * d];
        let mut pmf = vec![0.; cols.len() * (n + 1)];
        for (row, nb) in self.theta.chunks_exact(p).zip(self.nb.chunks_exact(d)) {
            for (&j, mass) in cols.iter().zip(pmf.chunks_exact_mut(n + 1)) {
                let x = row[j];
                let q = x.max(1. - x);
                mass[0] = q.powi(n as i32);
                for k in 1..=n {
                    mass[k] = mass[k - 1] * (x.min(1. - x) / q) * ((n + 1 - k) as f64 / k as f64);
                }
                if x > 0.5 {
                    mass.reverse()
                }
            }
            for (mut idx, gain) in gains.chunks_exact_mut(d).enumerate() {
                let mut weight = 1.;
                for mass in pmf.chunks_exact(n + 1) {
                    weight *= mass[idx % (n + 1)];
                    idx /= n + 1;
                }
                for (g, b) in gain.iter_mut().zip(nb) {
                    *g += weight * b;
                }
            }
        }
        if gains.iter().any(|x| !x.is_finite()) {
            return Err("exact overflow");
        }
        Ok(
            (gains.chunks_exact(d).map(super::maximum).sum::<f64>() / self.rows as f64
                - super::maximum(&self.mean))
            .max(0.),
        )
    }
}
