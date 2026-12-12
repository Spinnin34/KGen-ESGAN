#[path = "../cli.rs"]
mod cli;
use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};
#[derive(Parser)]
#[command(about = "Preparar conjuntos de imágenes para Real-ESRGAN")]
struct Args {
    /// Procesos de lectura y escritura simultáneos
    #[arg(long, global = true, alias = "n_thread", default_value_t = 4)]
    threads: usize,
    /// Compresión PNG de 0 a 9
    #[arg(long, global = true, alias = "compression_level", default_value_t = 3)]
    compression: u8,
    #[command(subcommand)]
    task: Task,
}
#[derive(Subcommand)]
enum Task {
    /// Generar cuatro tamaños por imagen
    Scales { input: PathBuf, output: PathBuf },
    /// Extraer parches cuadrados
    Patches {
        input: PathBuf,
        output: PathBuf,
        #[arg(long, default_value_t = 480)]
        size: u32,
        #[arg(long, default_value_t = 240)]
        step: u32,
        #[arg(long, default_value_t = 0)]
        threshold: u32,
    },
    /// Enumerar imágenes o emparejar originales y degradadas por orden alfabético
    List {
        input: PathBuf,
        output: PathBuf,
        #[arg(long)]
        pairs: Option<PathBuf>,
        /// Añadir otra carpeta de originales a la lista
        #[arg(long, conflicts_with = "pairs")]
        extra: Vec<PathBuf>,
        /// Comprobar la decodificación de cada archivo
        #[arg(long, alias = "check")]
        verify: bool,
        /// Directorio base de las rutas de originales
        #[arg(long)]
        root: Option<PathBuf>,
        /// Directorio base de las rutas de baja resolución
        #[arg(long)]
        low_root: Option<PathBuf>,
    },
}
fn list_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut v = vec![];
    for e in fs::read_dir(dir)? {
        let p = e?.path();
        if p.is_file()
            && matches!(
                p.extension()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_ascii_lowercase()
                    .as_str(),
                "png" | "jpg" | "jpeg" | "webp"
            )
        {
            v.push(p);
        }
    }
    ensure!(!v.is_empty(), "Sin imágenes en {}", dir.display());
    v.sort();
    Ok(v)
}
fn positions(n: u32, l: u32, p: u32, u: u32) -> Vec<u32> {
    let mut v: Vec<_> = (0..=n - l).step_by(p as usize).collect();
    if n - l - v.last().unwrap() > u {
        v.push(n - l);
    }
    v
}
fn relative(p: &Path, root: Option<&Path>) -> Result<String> {
    if let Some(root) = root {
        return Ok(p
            .canonicalize()?
            .strip_prefix(root.canonicalize()?)?
            .to_string_lossy()
            .replace(char::from(92), "/"));
    }
    Ok(p.strip_prefix(
        p.parent()
            .and_then(Path::parent)
            .context("Ruta incompleta")?,
    )?
    .to_string_lossy()
    .replace('\\', "/"))
}
fn main() -> Result<()> {
    let Args {
        task,
        threads,
        compression,
    } = cli::parse::<Args>(std::env::args_os());
    ensure!(
        threads > 0 && compression <= 9,
        "Número de hilos o compresión incorrectos"
    );
    let (input, output) = match &task {
        Task::List {
            input,
            output,
            pairs,
            extra,
            verify,
            root,
            low_root,
        } => {
            let mut files = list_files(input)?;
            for dir in extra {
                files.extend(list_files(dir)?);
            }
            if let Some(parent) = output.parent() {
                fs::create_dir_all(parent)?;
            }
            let other = pairs.as_deref().map(list_files).transpose()?;
            ensure!(
                other.as_ref().is_none_or(|v| v.len() == files.len()),
                "Cantidad de imágenes desigual"
            );
            let mut f = fs::File::create_new(output)?;
            for (i, p) in files.iter().enumerate() {
                if *verify
                    && (image::open(p).is_err()
                        || other.as_ref().is_some_and(|v| image::open(&v[i]).is_err()))
                {
                    eprintln!("Se omite la fila {}", p.display());
                    continue;
                }
                if let Some(v) = &other {
                    writeln!(
                        f,
                        "{}, {}",
                        relative(p, root.as_deref())?,
                        relative(&v[i], low_root.as_deref())?
                    )?;
                } else {
                    writeln!(f, "{}", relative(p, root.as_deref())?)?;
                }
            }
            return Ok(());
        }
        Task::Patches { input, output, .. } | Task::Scales { input, output } => (input, output),
    };
    fs::create_dir_all(output)?;
    let inputs = list_files(input)?;
    let mut names = std::collections::HashSet::new();
    let base = |p: &Path| {
        let mut name = p.file_stem().unwrap().to_string_lossy().into_owned();
        if matches!(task, Task::Patches { .. }) {
            for suf in ["x2", "x3", "x4", "x8"] {
                name = name.replace(suf, "");
            }
        }
        name
    };
    for p in &inputs {
        ensure!(
            names.insert(base(p).to_lowercase()),
            "Nombre repetido en {}",
            p.display()
        );
    }
    let process_image = |p: &PathBuf| -> Result<()> {
        let img = image::open(p)?;
        let (w, h) = (img.width(), img.height());
        let name = base(p);
        let save = |suffix: String, im: image::DynamicImage| -> Result<()> {
            let path = output.join(format!("{name}{suffix}.png"));
            ensure!(!path.exists(), "Ya existe {}", path.display());
            use image::codecs::png::{CompressionType, FilterType, PngEncoder};
            let level = if compression == 0 {
                CompressionType::Uncompressed
            } else {
                CompressionType::Level(compression)
            };
            im.write_with_encoder(PngEncoder::new_with_quality(
                std::io::BufWriter::new(fs::File::create_new(path)?),
                level,
                FilterType::Adaptive,
            ))?;
            Ok(())
        };
        if let Task::Patches {
            size,
            step,
            threshold,
            ..
        } = task
        {
            ensure!(
                size > 0 && step > 0 && w.min(h) >= size,
                "Tamaño o paso inválido para {name}"
            );
            let mut i = 0;
            for y in positions(h, size, step, threshold) {
                for x in positions(w, size, step, threshold) {
                    i += 1;
                    save(format!("_s{i:03}"), img.crop_imm(x, y, size, size))?;
                }
            }
        } else {
            for (i, s) in [0.75, 0.5, 1. / 3., 400. / w.min(h) as f64]
                .into_iter()
                .enumerate()
            {
                let dim = |n: u32| ((n as f64 * s) as u32).max(1);
                save(
                    format!("T{i}"),
                    img.resize_exact(dim(w), dim(h), image::imageops::FilterType::Lanczos3),
                )?;
            }
        }
        Ok(())
    };
    let step = inputs.len().div_ceil(threads);
    std::thread::scope(|scope| -> Result<()> {
        let tasks = inputs
            .chunks(step)
            .map(|part| scope.spawn(|| part.iter().try_for_each(&process_image)))
            .collect::<Vec<_>>();
        for task in tasks {
            task.join()
                .map_err(|_| anyhow::anyhow!("Error preparando los datos"))??;
        }
        Ok(())
    })
}
#[test]
fn padding() {
    assert_eq!(positions(11, 4, 3, 0), [0, 3, 6, 7]);
    assert_eq!(positions(11, 4, 3, 1), [0, 3, 6]);
}
