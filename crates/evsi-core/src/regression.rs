use super::Method;
use nalgebra::DMatrix;

fn kernel(x: &[f64], y: &[f64]) -> f64 {
    (-0.5 * x.iter().zip(y).map(|(a, b)| (a - b).powi(2)).sum::<f64>()).exp()
}

// Cross-fit both metamodels. All scaling and GP locations are estimated
// from the training half alone. Solve [X;L] beta ~ [Y;0] by truncated SVD,
// where L'L is the penalty. This avoids squaring the condition number.
pub fn fit(data: &[f64], m: usize, d: usize, method: Method) -> Result<Vec<f64>, &'static str> {
    let width = m + d;
    let n = data.len() / width;
    let mut out = vec![0.; n * d];
    let row = |i: usize| &data[i * width..][..width];
    let gp = matches!(method, Method::Gp);
    for fold in 0..2 {
        let train: Vec<_> = (fold..n).step_by(2).collect();
        let nt = train.len();
        let mut active = vec![];
        let mut x = vec![0.; n * m];
        for j in 0..m {
            let mean = train.iter().map(|&i| row(i)[j]).sum::<f64>() / nt as f64;
            let sd = (train
                .iter()
                .map(|&i| (row(i)[j] - mean).powi(2))
                .sum::<f64>()
                / nt as f64)
                .sqrt();
            if !sd.is_finite() {
                return Err("summary scale overflow");
            }
            if sd > 0. && train.iter().any(|&i| row(i)[j] != row(fold)[j]) {
                active.push(j);
                for i in 0..n {
                    x[i * m + j] = (row(i)[j] - mean) / sd
                }
            }
        }
        let center = |i: usize| &x[i * m..][..m];
        let mut inducing = Vec::new();
        if gp {
            for &i in &train {
                if !inducing.iter().any(|&j| center(j) == center(i)) {
                    inducing.push(i);
                }
                if inducing.len() == 96 {
                    break;
                }
            }
        }
        let count = inducing.len();
        let p = 1 + if gp {
            count + active.len()
        } else {
            8 * active.len()
        };
        let mut a = DMatrix::<f64>::zeros(nt + p, p);
        let mut b = DMatrix::<f64>::zeros(nt + p, d);
        if gp {
            let penalty = DMatrix::from_fn(count, count, |i, j| {
                0.05 * kernel(center(inducing[i]), center(inducing[j]))
                    + if i == j { 1e-9 } else { 0. }
            });
            let root = penalty.cholesky().ok_or("invalid kernel penalty")?.l();
            a.view_mut((nt + 1, 1), (count, count))
                .copy_from(&root.transpose());
        } else {
            for i in 1..p {
                if i % 8 != 1 {
                    a[(nt + i, i)] = 0.1
                }
            }
        }
        let mut f = vec![1.; p];
        let features = |r: &[f64], f: &mut [f64]| {
            if gp {
                for (k, &j) in active.iter().enumerate() {
                    f[1 + count + k] = r[j];
                }
                for (k, &j) in inducing.iter().enumerate() {
                    f[1 + k] = kernel(r, center(j));
                }
            } else {
                for (&j, col) in active.iter().zip(f[1..].as_chunks_mut::<8>().0) {
                    let t = r[j];
                    col[0] = t;
                    col[1] = t * t;
                    col[2] = t * t * t;
                    for (v, k) in col[3..].iter_mut().zip([-1.5, -0.75, 0., 0.75, 1.5]) {
                        *v = (t - k).max(0.).powi(3)
                    }
                }
            }
        };
        for (i, &r) in train.iter().enumerate() {
            features(center(r), &mut f);
            for j in 0..p {
                a[(i, j)] = f[j]
            }
            for k in 0..d {
                b[(i, k)] = row(r)[m + k]
            }
        }
        if !a.iter().all(|x| x.is_finite()) {
            return Err("nonfinite regression design");
        }
        let svd = a
            .try_svd(true, true, 1e-14, 1000)
            .ok_or("SVD failed to converge")?;
        let tol = svd.singular_values[0] * f64::EPSILON * (nt + p) as f64;
        let beta = svd.solve(&b, tol)?;
        for i in (1 - fold..n).step_by(2) {
            features(center(i), &mut f);
            for k in 0..d {
                out[i * d + k] = super::dot(&f, beta.column(k).as_slice());
            }
        }
    }
    Ok(out)
}
