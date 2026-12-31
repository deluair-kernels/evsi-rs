use super::Psa;

pub fn means(rows: &[f64], d: usize) -> Vec<f64> {
    let mut mean = vec![0.; d];
    for row in rows.chunks_exact(d) {
        for i in 0..d {
            mean[i] += row[i]
        }
    }
    for x in &mut mean {
        *x /= (rows.len() / d) as f64
    }
    mean
}
fn covariance(rows: &[f64], mean: &[f64]) -> Vec<f64> {
    let d = mean.len();
    let mut cov = vec![0.; d * d];
    for row in rows.chunks_exact(d) {
        for j in 0..d {
            for k in 0..d {
                cov[j * d + k] += (row[j] - mean[j]) * (row[k] - mean[k])
            }
        }
    }
    for v in &mut cov {
        *v /= (rows.len() / d) as f64
    }
    cov
}

// Cyclic symmetric Jacobi rotations. Project noisy negative eigenvalues to zero.
fn root(mut a: Vec<f64>, n: usize, inverse: bool) -> Vec<f64> {
    let mut q = vec![0.; n * n];
    for i in 0..n {
        q[i * n + i] = 1.
    }
    let tol = a.iter().map(|v| v.abs()).fold(0., f64::max) * 1e-12;
    for _ in 0..64 {
        let mut changed = false;
        for i in 0..n {
            for j in i + 1..n {
                let off = a[i * n + j];
                if off.abs() <= tol {
                    continue;
                }
                changed = true;
                let angle = 0.5 * (2. * off).atan2(a[j * n + j] - a[i * n + i]);
                let (s, c) = angle.sin_cos();
                let rotate = |x: f64, y: f64| (c * x - s * y, s * x + c * y);
                for k in 0..n {
                    (a[i * n + k], a[j * n + k]) = rotate(a[i * n + k], a[j * n + k]);
                }
                for k in 0..n {
                    (a[k * n + i], a[k * n + j]) = rotate(a[k * n + i], a[k * n + j]);
                    (q[k * n + i], q[k * n + j]) = rotate(q[k * n + i], q[k * n + j]);
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut out = vec![0.; n * n];
    for k in 0..n {
        let x = a[k * n + k];
        if x <= tol {
            continue;
        }
        let w = if inverse { 1. / x.sqrt() } else { x.sqrt() };
        for i in 0..n {
            for j in 0..n {
                out[i * n + j] += q[i * n + k] * w * q[j * n + k]
            }
        }
    }
    out
}

pub struct MomentPrior {
    centered: Vec<f64>,
    cov: Vec<f64>,
    whitening: Vec<f64>,
}
impl Psa {
    pub(super) fn moment_prior(&self) -> MomentPrior {
        let p = self.arms * self.endpoints.len();
        let d = self.arms - 1;
        let theta = |i: usize| &self.theta[i * p..][..p];
        let mut idx: Vec<_> = (0..self.rows).collect();
        idx.sort_unstable_by(|&i, &j| theta(i).partial_cmp(theta(j)).unwrap());
        let mut centered = vec![0.; self.nb.len()];
        // Average nuisance draws sharing identical study parameters.
        let mut i = 0;
        while i < idx.len() {
            let mut j = i + 1;
            while j < idx.len() && theta(idx[i]) == theta(idx[j]) {
                j += 1
            }
            for k in 0..d {
                let m = idx[i..j].iter().map(|&r| self.nb[r * d + k]).sum::<f64>() / (j - i) as f64;
                for &r in &idx[i..j] {
                    centered[r * d + k] = m - self.mean[k]
                }
            }
            i = j
        }
        let whitening = root(covariance(&centered, &vec![0.; d]), d, true);
        MomentPrior {
            centered,
            cov: covariance(&self.nb, &self.mean),
            whitening,
        }
    }
}
impl MomentPrior {
    pub fn transform(&self, post: &[f64], d: usize) -> Vec<f64> {
        let color = root(
            self.cov.iter().zip(post).map(|(x, y)| x - y).collect(),
            d,
            false,
        );
        let mut out = vec![0.; self.centered.len()];
        let mut tmp = vec![0.; d];
        for (x, y) in self.centered.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
            for (i, v) in tmp.iter_mut().enumerate() {
                *v = dot(&self.whitening[i * d..][..d], x)
            }
            for (i, v) in y.iter_mut().enumerate() {
                *v = dot(&color[i * d..][..d], &tmp)
            }
        }
        out
    }
}
pub fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn correlated_covariance_recoloring() {
        let centered = vec![-2., -3., -2., 1., 2., -1., 2., 3.];
        let cov = covariance(&centered, &[0., 0.]);
        let prior = MomentPrior {
            centered,
            whitening: root(cov.clone(), 2, true),
            cov,
        };
        let new = prior.transform(&[2., 1.5, 1.5, 3.], 2);
        let actual = covariance(&new, &[0., 0.]);
        for (a, b) in actual.iter().zip([2., 0.5, 0.5, 2.]) {
            assert!((a - b).abs() < 1e-12)
        }
    }
}
