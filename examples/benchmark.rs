#[path = "../src/cli.rs"]
mod cli;
use anyhow::{Result, ensure};
use clap::Parser;
use std::{path::PathBuf, time::Instant};
#[derive(Parser)]
#[command(about = "Mide la ampliación en memoria, desde RGB de 8 bits hasta RGB de 8 bits")]
struct Options {
    #[arg(short, long)]
    input: PathBuf,
    #[arg(short = 'n', long)]
    model: PathBuf,
    #[arg(long, default_value_t = 7)]
    runs: usize,
    #[arg(long, default_value_t = 1)]
    warmup: usize,
    #[arg(long)]
    cpu: bool,
    #[arg(long)]
    output: Option<PathBuf>,
}
fn main() -> Result<()> {
    let options = cli::parse::<Options>(std::env::args_os());
    ensure!(options.runs > 0, "Se necesita al menos una pasada");
    let image = image::DynamicImage::ImageRgb8(image::open(&options.input)?.into_rgb8());
    let scale = if options
        .model
        .file_stem()
        .unwrap()
        .to_string_lossy()
        .contains("x2")
    {
        2.
    } else {
        4.
    };
    let mut engine = kgen::Engine::new(&options.model, scale, options.cpu, 0)?;
    let mut times = Vec::new();
    let mut last = None;
    for i in 0..options.warmup + options.runs {
        let start = Instant::now();
        let output = engine.enhance(&image, std::path::Path::new("memory.png"))?;
        let ms = start.elapsed().as_secs_f64() * 1000.;
        ensure!(output.as_rgb8().is_some(), "Se esperaba una imagen RGB");
        if i >= options.warmup {
            times.push(ms);
        }
        last = Some(output);
    }
    if let Some(file) = options.output {
        ensure!(!file.exists(), "El archivo ya existe");
        last.unwrap().save(file)?;
    }
    println!("{}", serde_json::to_string(&times)?);
    times.sort_by(f64::total_cmp);
    eprintln!(
        "Mediana de {} pasadas: {:.2} ms",
        times.len(),
        (times[times.len() / 2] + times[(times.len() - 1) / 2]) * 0.5
    );
    Ok(())
}
