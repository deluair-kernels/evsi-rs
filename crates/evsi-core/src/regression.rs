use super::{Method, matrix::dot};

fn kernel(x: &[f64], y: &[f64]) -> f64 {
    (-0.5 * x.iter().zip(y).map(|(a, b)| (a - b).powi(2)).sum::<f64>()).exp()
}

// Solve the penalized normal equations for all decision contrasts together.
fn solve(a: &mut [f64], b: &mut [f64], p: usize, d: usize) -> Result<(), &'static str> {
    for i in 0..p {
        for j in 0..=i {
            let t = a[i * p + j] - dot(&a[i * p..][..j], &a[j * p..][..j]);
            if i == j && t <= 0. {
                return Err("singular regression");
            }
            a[i * p + j] = if i == j { t.sqrt() } else { t / a[j * p + j] };
        }
        for k in 0..d {
            for j in 0..i {
                b[i * d + k] -= a[i * p + j] * b[j * d + k]
            }
            b[i * d + k] /= a[i * p + i];
        }
    }
    for i in (0..p).rev() {
        for k in 0..d {
            for j in i + 1..p {
                b[i * d + k] -= a[j * p + i] * b[j * d + k]
            }
            b[i * d + k] /= a[i * p + i];
        }
    }
    Ok(())
}

pub fn fit(data: &[f64], m: usize, d: usize, method: Method) -> Result<Vec<f64>, &'static str> {
    let rows = || data.chunks_exact(m + d);
    let n = rows().len();
    let mut x = vec![0.; n * m];
    let mut active = vec![];
    for j in 0..m {
        let mean = rows().map(|r| r[j]).sum::<f64>() / n as f64;
        let sd = (rows().map(|r| (r[j] - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
        if sd > 0. {
            active.push(j);
            for (i, r) in rows().enumerate() {
                x[i * m + j] = (r[j] - mean) / sd
            }
        }
    }
    let gp = matches!(method, Method::Gp);
    let count = n.min(96);
    let p = 1 + if gp {
        count + active.len()
    } else {
        active.len() * 8
    };
    let center = |i: usize| &x[i * m..][..m];
    let mut a = vec![0.; p * p];
    let mut b = vec![0.; p * d];
    if gp {
        // Subset-of-regressors GP, with a diffuse linear mean.
        for i in 0..count {
            for j in 0..=i {
                a[(i + 1) * p + j + 1] = 0.05 * kernel(center(i), center(j))
            }
        }
    }
    for i in 1..p {
        a[i * p + i] += if gp || i % 8 == 1 { 1e-8 } else { 0.01 }
    }
    let mut f = vec![1.; p];
    let features = |r: &[f64], f: &mut [f64]| {
        if gp {
            for (i, &j) in active.iter().enumerate() {
                f[1 + count + i] = r[j]
            }
            for i in 0..count {
                f[1 + i] = kernel(r, center(i))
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
    for (i, row) in rows().enumerate() {
        features(center(i), &mut f);
        for j in 0..p {
            for k in 0..=j {
                a[j * p + k] += f[j] * f[k]
            }
            for k in 0..d {
                b[j * d + k] += f[j] * row[m + k]
            }
        }
    }
    solve(&mut a, &mut b, p, d)?;
    let mut out = vec![0.; n * d];
    for (i, row) in out.chunks_exact_mut(d).enumerate() {
        features(center(i), &mut f);
        for j in 0..p {
            for k in 0..d {
                row[k] += f[j] * b[j * d + k]
            }
        }
    }
    Ok(out)
}
