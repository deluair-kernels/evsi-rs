use evsi_core::{
    BinaryPrior, Config, Endpoint, Method, Psa,
    uncertainty::{Variance::*, mean_se},
};
fn config(method: Method) -> Config {
    Config {
        method,
        draws: 2048,
        threads: 3,
        population: 1000.,
        seed: 38,
        fixed: 0.,
        per_patient: 0.1,
        per_patient_time: 0.02,
    }
}
#[test]
fn revealed_multiarm_and_budget() {
    let rows = [
        vec![1., 0., 0., 1., 0., 0.],
        vec![0., 1., 0., 0., 1., 0.],
        vec![0., 0., 1., 0., 0., 1.],
    ];
    let psa = Psa::new(3, vec![Endpoint::Binary], &rows).unwrap();
    let curve = psa
        .evaluate(&[1, 2], &[1., 2.], config(Method::Exact))
        .unwrap();
    for p in curve.points {
        assert!((p.evsi - 2. / 3.).abs() < 1e-14);
    }
    assert!(psa.evaluate(&[512], &[1.], config(Method::Exact)).is_err());
}
#[test]
fn reflected_mass_boundaries_and_scores() {
    let p = [0., 1e-12, 0.499, 0.5, 0.501, 1. - 1e-12, 1.];
    let d = [-1., -1., 0., 0., 0., 1., 1.];
    let bp = BinaryPrior::new(&p, &d).unwrap();
    for n in [1, 2, 7, 127, 512] {
        let value = bp.evsi(n).unwrap();
        assert!((value - 2. / 7.).abs() < 1e-11);
        let scores = bp.policy_scores(n).unwrap();
        assert!((scores.iter().sum::<f64>() / 7. - value).abs() < 1e-13);
    }
    assert!(bp.evsi(513).is_err());
    assert!(bp.evsi(0).is_err());
    assert!(bp.evsi_parallel(2, 0).is_err());
    assert!(BinaryPrior::new(&[1.01], &[1.]).is_err());
}
#[test]
fn parallel_reduces_before_deciding() {
    let p: Vec<_> = (0..33001).map(|i| i as f64 / 33000.).collect();
    let d: Vec<_> = p.iter().map(|x| x - 0.53).collect();
    let bp = BinaryPrior::new(&p, &d).unwrap();
    assert!((bp.evsi(37).unwrap() - bp.evsi_parallel(37, 4).unwrap()).abs() < 1e-13);
}
#[test]
fn sandwich_and_hac() {
    let x = [1., 2., 3., 4.];
    let ids = [1, 1, 2, 2];
    for (kind, variance) in [
        (Hc0, 5. / 16.),
        (Hc1, 5. / 12.),
        (Hc2, 5. / 12.),
        (Hc3, 5. / 9.),
        (Hac(1), 6.25 / 16.),
        (Crv1(&ids), 1.),
        (Crv2(&ids), 1.),
        (Crv3(&ids), 1.),
    ] {
        assert!((mean_se(&x, kind).unwrap().powi(2) - variance).abs() < 1e-14);
    }
    assert!(mean_se(&x, Crv3(&[1; 4])).is_err());
    assert!(mean_se(&x, Hac(4)).is_err());
}
#[test]
fn cluster_refits_are_reproducible() {
    let rows = [
        vec![0., -1., 0., 0.],
        vec![0., 1., 0., 1.],
        vec![0., 1., 0., 1.],
    ];
    let p = Psa::new(2, vec![Endpoint::Binary], &rows).unwrap();
    let se = || {
        p.bootstrap_se(&[1, 4], &[1.], config(Method::Exact), 100, Some(&[1, 2, 2]))
            .unwrap()
    };
    let actual = se();
    assert_eq!(actual, se());
    assert_eq!(actual[0], actual[1]);
    assert!(actual[0] > 0.);
}
#[test]
fn duplicate_summaries_and_singular_targets() {
    let rows = [vec![0., -1., -2., 0., 0., 0.], vec![0., 1., 2., 1., 1., 1.]];
    let psa = Psa::new(3, vec![Endpoint::Binary], &rows).unwrap();
    for method in [Method::Gp, Method::Gam, Method::Moment] {
        let curve = psa.evaluate(&[1], &[1.], config(method)).unwrap();
        assert!((curve.points[0].evsi - 1.).abs() < 0.01);
    }
}
#[test]
fn no_information_even_for_nested() {
    let p = Psa::new(
        2,
        vec![Endpoint::Binary],
        &[vec![0., -1., 0., 0.5], vec![0., 1., 0., 0.5]],
    )
    .unwrap();
    let grid = p
        .evaluate(&[1], &[0.], config(Method::Nested { inner: 1 }))
        .unwrap();
    assert_eq!(grid.points[0].evsi, 0.);
    assert_eq!(grid.points[0].min_ess, Some(2.));
}

#[test]
fn moment_covariance_overflow_is_an_error() {
    let p = Psa::new(
        2,
        vec![Endpoint::Binary],
        &[vec![0., -1e200, 0., 0.], vec![0., 1e200, 0., 1.]],
    )
    .unwrap();
    assert!(p.evaluate(&[1], &[0.], config(Method::Moment)).is_err());
}
