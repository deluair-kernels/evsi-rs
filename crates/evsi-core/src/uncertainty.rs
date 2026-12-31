//! Pointwise uncertainty over empirical PSA draws. Sandwich estimators
//! target the mean of fixed-policy gains (an intercept-only regression).
use super::{Config, Psa, trial::Rng};
use std::collections::BTreeMap;

pub enum Variance<'a> {
    Hc0,
    Hc1,
    Hc2,
    Hc3,
    Crv1(&'a [usize]),
    Crv2(&'a [usize]),
    Crv3(&'a [usize]),
    /// Bartlett weights, in input row order.
    Hac(usize),
}

fn clusters(ids: &[usize], n: usize) -> Result<Vec<Vec<usize>>, &'static str> {
    if ids.len() != n {
        return Err("cluster length mismatch");
    }
    let mut groups = BTreeMap::new();
    for (i, &g) in ids.iter().enumerate() {
        groups.entry(g).or_insert_with(Vec::new).push(i);
    }
    if groups.len() < 2 {
        return Err("need at least two clusters");
    }
    Ok(groups.into_values().collect())
}

pub fn mean_se(scores: &[f64], kind: Variance<'_>) -> Result<f64, &'static str> {
    use Variance::*;
    let n = scores.len();
    if n < 2 || !scores.iter().all(|x| x.is_finite()) {
        return Err("need two or more finite scores");
    }
    let m = n as f64;
    let avg = scores.iter().sum::<f64>() / m;
    let u: Vec<_> = scores.iter().map(|x| (x - avg) / m).collect();
    let ss = u.iter().map(|x| x * x).sum::<f64>();
    let var = match kind {
        Hc0 => ss,
        Hc1 | Hc2 => ss * m / (m - 1.),
        Hc3 => ss * (m / (m - 1.)).powi(2),
        Hac(lag) => {
            if lag >= n {
                return Err("HAC lag must be below sample size");
            }
            let mut v = ss;
            for j in 1..=lag {
                v += 2. * (1. - j as f64 / (lag + 1) as f64) * super::dot(&u[j..], &u[..n - j]);
            }
            v
        }
        Crv1(ids) | Crv2(ids) | Crv3(ids) => {
            let groups = clusters(ids, n)?;
            let g = groups.len() as f64;
            groups
                .iter()
                .map(|rows| {
                    let x = rows.iter().map(|&i| u[i]).sum::<f64>();
                    let a = 1. - rows.len() as f64 / m;
                    x * x
                        * match kind {
                            Crv1(_) => g / (g - 1.),
                            Crv2(_) => 1. / a,
                            _ => (g - 1.) / g / (a * a),
                        }
                })
                .sum()
        }
    };
    if !var.is_finite() || var < 0. {
        return Err("invalid variance");
    }
    Ok(var.sqrt())
}

impl Psa {
    /// Refit every design on each resampled prior. Use common predictive
    /// seeds so uncertainty is conditional on the simulation streams.
    pub fn bootstrap_se(
        &self,
        sizes: &[usize],
        times: &[f64],
        cfg: Config,
        reps: usize,
        ids: Option<&[usize]>,
    ) -> Result<Vec<f64>, &'static str> {
        if reps < 2 {
            return Err("need at least two bootstrap replicates");
        }
        let groups = ids.map(|g| clusters(g, self.rows)).transpose()?;
        let mut rng = Rng(cfg.seed ^ 0x467c24f169ad48dd);
        let d = self.arms - 1;
        let p = self.arms * self.endpoints.len();
        let count = sizes
            .len()
            .checked_mul(times.len())
            .ok_or("grid overflow")?;
        let mut avg = vec![0.; count];
        let mut m2 = vec![0.; count];
        let mut sample = Self {
            arms: self.arms,
            endpoints: self.endpoints.clone(),
            rows: 0,
            nb: Vec::with_capacity(self.nb.len()),
            theta: Vec::with_capacity(self.theta.len()),
            mean: vec![],
        };
        for b in 1..=reps {
            sample.nb.clear();
            sample.theta.clear();
            let mut add = |i: usize| {
                sample.nb.extend_from_slice(&self.nb[i * d..][..d]);
                sample.theta.extend_from_slice(&self.theta[i * p..][..p]);
            };
            if let Some(groups) = &groups {
                for _ in 0..groups.len() {
                    for &i in &groups[(rng.uniform() * groups.len() as f64) as usize] {
                        add(i)
                    }
                }
            } else {
                for _ in 0..self.rows {
                    add((rng.uniform() * self.rows as f64) as usize)
                }
            }
            sample.rows = sample.nb.len() / d;
            sample.mean = super::means(&sample.nb, d);
            let curve = sample.evaluate(sizes, times, cfg)?;
            for (i, r) in curve.points.iter().enumerate() {
                let diff = r.evsi - avg[i];
                avg[i] += diff / b as f64;
                m2[i] += diff * (r.evsi - avg[i]);
            }
        }
        if m2.iter().any(|x| !x.is_finite() || *x < 0.) {
            return Err("invalid bootstrap variance");
        }
        Ok(m2
            .into_iter()
            .map(|x| (x / (reps - 1) as f64).sqrt())
            .collect())
    }
}

// The centering correction is estimated on the same predictive trials.
// Its derivative is minus the frequency with which each decision wins.
pub(super) fn summarize(
    values: &[f64],
    prior: &[f64],
    mc: bool,
) -> Result<(f64, Option<f64>), &'static str> {
    let d = prior.len();
    let avg = super::means(values, d);
    let count = values.len() / d;
    let mut freq = vec![0.; d];
    let decision = |row: &[f64]| {
        let mut best = 0.;
        let mut winner = None;
        for j in 0..d {
            let x = row[j] - avg[j] + prior[j];
            if x > best {
                best = x;
                winner = Some(j);
            }
        }
        (best, winner)
    };
    let mut sum = 0.;
    for row in values.chunks_exact(d) {
        let (gain, winner) = decision(row);
        sum += gain;
        if let Some(j) = winner {
            freq[j] += 1.;
        }
    }
    if !sum.is_finite() || avg.iter().any(|x| !x.is_finite()) {
        return Err("overflow centering predictions");
    }
    let mean = sum / count as f64;
    let evsi = (mean - super::maximum(prior)).max(0.);
    if !mc {
        return Ok((evsi, None));
    }
    if count == 1 {
        return Ok((evsi, Some(0.)));
    }
    for x in &mut freq {
        *x /= count as f64
    }
    let mut ss = 0.;
    for row in values.chunks_exact(d) {
        let mut influence = decision(row).0 - mean;
        for j in 0..d {
            influence -= freq[j] * (row[j] - avg[j]);
        }
        ss += influence * influence;
    }
    if !ss.is_finite() {
        return Err("MC variance overflow");
    }
    Ok((evsi, Some((ss / count as f64 / (count - 1) as f64).sqrt())))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn centering_influence() {
        let (v, se) = summarize(&[-2., -1., 1., 2.], &[0.], true).unwrap();
        assert_eq!(v, 0.75);
        assert!((se.unwrap().powi(2) - 0.25 / 12.).abs() < 1e-15);
        assert_eq!(
            summarize(&[1., 2., 3.], &[2.], true).unwrap(),
            (0., Some(0.))
        );
    }
}
