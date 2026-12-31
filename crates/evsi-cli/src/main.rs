use evsi_core::{
    Config, Endpoint, Method,
    input::{Format, read_psa},
};
use std::{
    env,
    error::Error,
    io::{self, Write},
};
const USAGE:&str="evsi PSA.csv ARMS ENDPOINTS METHOD SIZES TIMES POP FIXED PATIENT PATIENT_TIME DRAWS SEED THREADS [--header|--hcris|--json] [--drop-missing] [--bootstrap=B]
ENDPOINTS: comma-separated binary, normal:SD, survival
METHOD: exact | is | nested:INNER | mm | gam | gp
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
    if a.len() < 14 {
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
        "exact" => Method::Exact,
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
    let mut format = None;
    let mut drop_missing = false;
    let mut reps = None;
    for arg in &a[14..] {
        let f = match arg.as_str() {
            "--header" => Format::Header,
            "--hcris" => Format::Hcris,
            "--json" => Format::Json,
            "--drop-missing" => {
                drop_missing = true;
                continue;
            }
            _ => {
                reps = Some(arg.strip_prefix("--bootstrap=").ok_or(USAGE)?.parse()?);
                continue;
            }
        };
        if format.replace(f).is_some() {
            return Err("specify one format".into());
        }
    }
    let input = read_psa(
        &a[1],
        a[2].parse()?,
        endpoints,
        format.unwrap_or(if a[1].ends_with(".json") {
            Format::Json
        } else {
            Format::Csv
        }),
        drop_missing,
    )?;
    eprintln!("retained={} skipped={}", input.retained, input.skipped);
    let psa = input.psa;
    let sizes = list(&a[5])?;
    let times = list(&a[6])?;
    let se = reps
        .map(|b| psa.bootstrap_se(&sizes, &times, cfg, b, None))
        .transpose()?;
    let curve = psa.evaluate(&sizes, &times, cfg)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "n_per_arm,follow,evsi,trial_cost,enbs,mean_ess,evpi,min_ess,bootstrap_se,mcse"
    )?;
    for (i, p) in curve.points.into_iter().enumerate() {
        writeln!(
            out,
            "{},{},{},{},{},{},{},{},{},{}",
            p.n,
            p.follow,
            p.evsi,
            p.cost,
            p.enbs,
            p.mean_ess.map(|x| x.to_string()).unwrap_or_default(),
            curve.evpi,
            p.min_ess.map(|x| x.to_string()).unwrap_or_default(),
            se.as_ref().map(|s| s[i].to_string()).unwrap_or_default(),
            p.mcse.map(|s| s.to_string()).unwrap_or_default()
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
