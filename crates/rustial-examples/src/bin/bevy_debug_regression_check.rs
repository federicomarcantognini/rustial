use std::env;
use std::error::Error;
use std::path::PathBuf;
use std::process::ExitCode;

use rustial_renderer_bevy::debug_regression::{
    compute_debug_regression_metrics, evaluate_debug_regression_thresholds,
    load_debug_regression_samples, DebugRegressionThresholds,
};

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::from(1)
        }
    }
}

fn run() -> Result<ExitCode, Box<dyn Error>> {
    let mut args = env::args().skip(1).peekable();
    let mut path = PathBuf::from("docs/debug/rustial_debug_values.csv");
    let mut path_set = false;
    let mut thresholds = DebugRegressionThresholds::default();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(ExitCode::SUCCESS);
            }
            "--max-first-loaded-sample" => {
                thresholds.max_first_loaded_sample_index = Some(parse_value(&mut args, &arg)?);
            }
            "--max-first-renderable-sample" => {
                thresholds.max_first_renderable_sample_index = Some(parse_value(&mut args, &arg)?);
            }
            "--max-first-majority-visible-sample" => {
                thresholds.max_first_majority_visible_coverage_sample_index =
                    Some(parse_value(&mut args, &arg)?);
            }
            "--max-first-majority-exact-sample" => {
                thresholds.max_first_majority_exact_coverage_sample_index =
                    Some(parse_value(&mut args, &arg)?);
            }
            "--max-longest-fallback-only-streak" => {
                thresholds.max_longest_fallback_only_streak = Some(parse_value(&mut args, &arg)?);
            }
            "--max-longest-missing-streak" => {
                thresholds.max_longest_missing_visible_streak = Some(parse_value(&mut args, &arg)?);
            }
            "--max-longest-saturated-streak" => {
                thresholds.max_longest_saturated_request_streak =
                    Some(parse_value(&mut args, &arg)?);
            }
            "--max-missing-visible-tiles" => {
                thresholds.max_missing_visible_tiles = Some(parse_value(&mut args, &arg)?);
            }
            "--max-final-stale-cancels" => {
                thresholds.max_final_counter_cancelled_stale_pending =
                    Some(parse_value(&mut args, &arg)?);
            }
            "--min-final-exact-coverage-ratio" => {
                thresholds.min_final_exact_coverage_ratio = Some(parse_value(&mut args, &arg)?);
            }
            _ if arg.starts_with('-') => {
                return Err(format!("unknown argument `{arg}`").into());
            }
            _ => {
                if path_set {
                    return Err(format!("unexpected positional argument `{arg}`").into());
                }
                path = PathBuf::from(arg);
                path_set = true;
            }
        }
    }

    let samples = load_debug_regression_samples(&path)?;
    let metrics = compute_debug_regression_metrics(&samples);

    println!("debug regression report for `{}`", path.display());
    println!();
    println!("{}", metrics.to_report());

    if thresholds.is_empty() {
        println!();
        println!("threshold check: skipped (report-only mode)");
        return Ok(ExitCode::SUCCESS);
    }

    let failures = evaluate_debug_regression_thresholds(&metrics, &thresholds);
    println!();
    if failures.is_empty() {
        println!("threshold check: PASS");
        return Ok(ExitCode::SUCCESS);
    }

    eprintln!("threshold check: FAIL");
    for failure in failures {
        eprintln!("- {}", failure.message);
    }
    Ok(ExitCode::from(1))
}

fn parse_value<T>(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<T, Box<dyn Error>>
where
    T: std::str::FromStr,
    T::Err: Error + 'static,
{
    let Some(value) = args.next() else {
        return Err(format!("missing value for `{flag}`").into());
    };
    Ok(value.parse::<T>()?)
}

fn print_usage() {
    println!("Usage: cargo run -p rustial-examples --bin bevy_debug_regression_check -- [CSV_PATH] [thresholds]");
    println!();
    println!("Default CSV path: docs/debug/rustial_debug_values.csv");
    println!();
    println!("Threshold flags:");
    println!("  --max-first-loaded-sample <u64>");
    println!("  --max-first-renderable-sample <u64>");
    println!("  --max-first-majority-visible-sample <u64>");
    println!("  --max-first-majority-exact-sample <u64>");
    println!("  --max-longest-fallback-only-streak <usize>");
    println!("  --max-longest-missing-streak <usize>");
    println!("  --max-longest-saturated-streak <usize>");
    println!("  --max-missing-visible-tiles <usize>");
    println!("  --max-final-stale-cancels <u64>");
    println!("  --min-final-exact-coverage-ratio <f64>");
    println!();
    println!("Without threshold flags the command prints a route report and exits successfully.");
}
