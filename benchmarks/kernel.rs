use evsi_core::BinaryPrior;
use std::{hint::black_box, time::Instant};
fn main() {
    let bytes = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let raw: Vec<_> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_ne_bytes(*b))
        .collect();
    let (p, d) = raw.split_at(raw.len() / 2);
    let prior = BinaryPrior::new(p, d).unwrap();
    let n = std::env::args().nth(2).unwrap().parse().unwrap();
    let threads = std::env::args().nth(3).unwrap().parse().unwrap();
    for i in 0..11 {
        let start = Instant::now();
        let mut v = 0.;
        for _ in 0..8 {
            v = black_box(prior.evsi_parallel(black_box(n), threads).unwrap());
        }
        let ns = start.elapsed().as_nanos() / 8;
        if i >= 2 {
            println!("{ns} {v:.17e}")
        }
    }
}
