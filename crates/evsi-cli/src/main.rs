use evsi_core::{Config, Endpoint, Method, Psa};
use std::{
    env,
    error::Error,
    fs,
    io::{self, Write},
};
const USAGE:&str="evsi PSA.csv ARMS ENDPOINTS METHOD SIZES TIMES POP FIXED PATIENT PATIENT_TIME DRAWS SEED THREADS
ENDPOINTS: comma-separated binary, normal:SD, survival
METHOD: is | nested:INNER | mm | gam | gp
SIZES and TIMES: comma-separated, size per arm
PSA: headerless numeric CSV, arm benefits then arm parameters per endpoint";
fn list<T: std::str::FromStr>(s: &str) -> Result<Vec<T>, T::Err> {
    s.split(',').map(|x| x.trim().parse()).collect()
}
fn main() -> Result<(), Box<dyn Error>> {
    let a: Vec<_> = env::args().collect();
    if a.len() == 2 && a[1] == "--help" {
        println!("{USAGE}");
        return Ok(());
    }
    if a.len() != 14 {
        return Err(USAGE.into());
    }
    let mut endpoints = vec![];
    for e in a[3].split(',') {
        endpoints.push(match e {
            "binary" => Endpoint::Binary,
            "survival" => Endpoint::Survival,
            _ => Endpoint::Continuous {
                sd: e.strip_prefix("normal:").ok_or(USAGE)?.parse()?,
            },
        })
    }
    let method = match a[4].as_str() {
        "is" => Method::Importance,
        "mm" => Method::Moment,
        "gam" => Method::Gam,
        "gp" => Method::Gp,
        s => Method::Nested {
            inner: s.strip_prefix("nested:").ok_or(USAGE)?.parse()?,
        },
    };
    let cfg = Config {
        method,
        population: a[7].parse()?,
        fixed: a[8].parse()?,
        per_patient: a[9].parse()?,
        per_patient_time: a[10].parse()?,
        draws: a[11].parse()?,
        seed: a[12].parse()?,
        threads: a[13].parse()?,
    };
    let rows = fs::read_to_string(&a[1])?
        .lines()
        .map(list::<f64>)
        .collect::<Result<Vec<_>, _>>()?;
    let psa = Psa::new(a[2].parse()?, endpoints, &rows)?;
    let curve = psa.evaluate(&list(&a[5])?, &list(&a[6])?, cfg)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "n_per_arm,follow,evsi,trial_cost,enbs,mean_ess,evpi")?;
    for p in curve.points {
        writeln!(
            out,
            "{},{},{},{},{},{},{}",
            p.n,
            p.follow,
            p.evsi,
            p.cost,
            p.enbs,
            p.mean_ess.map(|x| x.to_string()).unwrap_or_default(),
            curve.evpi
        )?;
    }
    out.flush()?;
    match curve.best {
        Some(p) => eprintln!(
            "optimal n_per_arm={} follow={} enbs={}",
            p.n, p.follow, p.enbs
        ),
        None => eprintln!("optimal no trial enbs=0"),
    }
    Ok(())
}
