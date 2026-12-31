//! File adapters. Missing cells are never silently converted to zero.
use super::{Endpoint, Psa};
use std::{fs, path::Path};

#[derive(Clone, Copy, Debug)]
pub enum Format {
    Csv,
    Header,
    Json,
    /// Hospital scenario, using the discharges and ip_days fields.
    Hcris,
}

pub struct Imported {
    pub psa: Psa,
    pub skipped: usize,
    pub retained: usize,
}

fn cell(s: &str) -> Result<Option<f64>, String> {
    let s = s.trim();
    if ["", "na", "nan", "null", "n/a", "."]
        .iter()
        .any(|v| s.eq_ignore_ascii_case(v))
    {
        return Ok(None);
    }
    s.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .map(Some)
        .ok_or_else(|| format!("invalid number '{s}'"))
}

pub fn read_psa(
    path: impl AsRef<Path>,
    arms: usize,
    endpoints: Vec<Endpoint>,
    format: Format,
    drop_missing: bool,
) -> Result<Imported, String> {
    let mut rows = Vec::new();
    let mut skipped = 0;
    let width = arms
        .checked_mul(1 + endpoints.len())
        .ok_or("width overflow")?;
    let mut push = |i: usize, row: Vec<Option<f64>>| -> Result<(), String> {
        if row.len() != width {
            return Err(format!("wrong width at record {i}"));
        }
        if let Some(r) = row.into_iter().collect::<Option<Vec<_>>>() {
            rows.push(r)
        } else if drop_missing {
            skipped += 1
        } else {
            return Err(format!(
                "missing cell at record {i}, use --drop-missing to omit"
            ));
        }
        Ok(())
    };
    if matches!(format, Format::Json) {
        let input: serde_json::Value =
            serde_json::from_reader(fs::File::open(path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        for (i, r) in input
            .as_array()
            .ok_or("expected JSON matrix")?
            .iter()
            .enumerate()
        {
            let row = r
                .as_array()
                .ok_or("expected JSON row")?
                .iter()
                .map(|v| match v {
                    serde_json::Value::Null => Ok(None),
                    serde_json::Value::String(s) => cell(s),
                    _ => v
                        .as_f64()
                        .map(Some)
                        .ok_or("expected numeric JSON cell".to_owned()),
                })
                .collect::<Result<_, _>>()?;
            push(i + 1, row)?;
        }
    } else {
        let mut reader = csv::ReaderBuilder::new()
            .has_headers(!matches!(format, Format::Csv))
            .from_path(path)
            .map_err(|e| e.to_string())?;
        let columns = if matches!(format, Format::Hcris) {
            if arms != 2
                || !matches!(
                    endpoints.as_slice(),
                    [Endpoint::Binary] | [Endpoint::Survival]
                )
            {
                return Err("HCRIS requires 2 arms and binary or survival".into());
            }
            let headers = reader.headers().map_err(|e| e.to_string())?;
            let col = |s| {
                headers
                    .iter()
                    .position(|x| x == s)
                    .ok_or_else(|| format!("missing column {s}"))
            };
            Some((col("discharges")?, col("ip_days")?))
        } else {
            None
        };
        for (i, r) in reader.records().enumerate() {
            let r = r.map_err(|e| e.to_string())?;
            let row = if let Some((a, b)) = columns {
                match (cell(&r[a])?, cell(&r[b])?) {
                    (Some(events), Some(days)) if events > 0. && days > 0. => {
                        let rate = events / days;
                        if !rate.is_finite() || rate == 0. {
                            return Err("invalid rate".into());
                        }
                        let p = -(-4. * rate).exp_m1();
                        let (control, study) = if matches!(endpoints[0], Endpoint::Binary) {
                            (0.6, p)
                        } else {
                            (-0.4f64.ln() / 4., rate)
                        };
                        vec![Some(0.6), Some(p), Some(control), Some(study)]
                    }
                    (Some(_), Some(_)) => return Err("events and days must be positive".into()),
                    _ => vec![None; 4],
                }
            } else {
                r.iter().map(cell).collect::<Result<_, _>>()?
            };
            push(i + 1, row)?;
        }
    }
    Ok(Imported {
        psa: Psa::new(arms, endpoints, &rows)?,
        retained: rows.len(),
        skipped,
    })
}
