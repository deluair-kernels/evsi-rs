use evsi_core::binary_decision_evsi;
use std::{hint::black_box, time::Instant};
fn main() {
    let bytes = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let raw: Vec<_> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_ne_bytes(*b))
        .collect();
    let (d, l) = raw.split_at(std::env::args().nth(2).unwrap().parse().unwrap());
    for i in 0..13 {
        let start = Instant::now();
        let mut v = 0.;
        for _ in 0..32 {
            v = black_box(binary_decision_evsi(black_box(d), black_box(l)));
        }
        let elapsed = start.elapsed().as_nanos() / 32;
        if i >= 2 {
            println!("{elapsed} {v:.17e}")
        }
    }
}
