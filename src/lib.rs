use anyhow::{Context, Result, ensure};
use clap::Parser;
use image::{
    DynamicImage as Img, Rgb32FImage,
    imageops::{FilterType::Lanczos3, resize},
};
use ort::{ep, session::Session, value::Tensor};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
mod api;
mod cli;
mod faces;
mod tensors;
mod video;

#[derive(Parser, Clone)]
#[command(about = "KGen ESGAN · superresolución local con Real-ESRGAN")]
struct Args {
    /// Imagen, vídeo o carpeta de imágenes
    #[arg(short = 'i', long)]
    input: PathBuf,
    /// Archivo nuevo o carpeta de destino para lotes
    #[arg(short = 'o', long)]
    output: PathBuf,
    /// Perfil JSON con modelo, escala y memoria
    #[arg(long)]
    config: Option<PathBuf>,
    /// Nombre del modelo o ruta ONNX
    #[arg(short = 'n', aliases=["model_name","model_path"], long, default_value = "auto")]
    model: String,
    /// Usar CPU en lugar de DirectML
    #[arg(long)]
    cpu: bool,
    /// Lado del bloque en píxeles (0 procesa la imagen entera)
    #[arg(short = 't', alias = "tile", long)]
    tile_size: Option<u32>,
    /// Contexto adicional en los bordes
    #[arg(long, alias = "tile_pad", default_value_t = 16)]
    margin: u32,
    /// Factor de salida entre 0,1 y 8
    #[arg(short = 's', alias = "outscale", long)]
    scale: Option<f32>,
    /// Repeticiones para medir la inferencia
    #[arg(long, default_value_t = 1)]
    repeat: usize,
    /// Intensidad de reducción de ruido del modelo general (0 a 1)
    #[arg(short = 'd', alias = "denoise_strength", long, default_value_t = 1.0)]
    denoise: f32,
    /// Restaurar rostros con GFPGAN 1.4
    #[arg(long, aliases = ["face-enhance","face_enhance"])]
    faces: bool,
    /// Usar los pesos rápidos de media precisión en DirectML
    #[arg(long, alias = "fp16", conflicts_with = "fp32")]
    fast: bool,
    /// Precisión completa, predeterminada
    #[arg(long)]
    fp32: bool,
    /// Adaptador DirectML
    #[arg(short = 'g', long, alias = "gpu-id", default_value_t = 0)]
    gpu: i32,
    /// Extender los bordes inferior y derecho por reflexión
    #[arg(long, alias = "pre_pad", default_value_t = 0)]
    padding: u32,
    /// Remuestreo del canal alfa
    #[arg(long,alias="alpha_upsampler",value_parser=["realesrgan","bicubic"],default_value="realesrgan")]
    alpha: String,
    /// Sufijo para el nombre de salida en una carpeta
    #[arg(long)]
    suffix: Option<String>,
    /// Formato de salida en una carpeta
    #[arg(long,alias="ext",value_parser=["auto","png","jpg","webp"])]
    format: Option<String>,
    /// Frecuencia de reproducción del vídeo
    #[arg(long)]
    fps: Option<f64>,
    /// Ruta de FFmpeg
    #[arg(long, alias = "ffmpeg_bin", default_value = "ffmpeg")]
    ffmpeg: PathBuf,
    /// Extraer primero los fotogramas a una carpeta temporal
    #[arg(long, alias = "extract_frame_first")]
    extract: bool,
    /// Sesiones de vídeo por dispositivo
    #[arg(long, alias = "num_process_per_gpu", default_value_t = 1)]
    sessions: usize,
    /// Adaptadores adicionales para vídeo, separados por comas
    #[arg(long, value_delimiter = ',')]
    adapters: Vec<i32>,
    /// Hilos de CPU
    #[arg(long, default_value_t = 8)]
    threads: usize,
}
pub struct Engine {
    faces: Option<faces::FaceRestorer>,
    args: Args,
    session: Session,
    k: u32,
}
#[allow(clippy::result_large_err)] // ORT returns the builder inside its error type.
fn open_session(path: &Path, a: &Args, gpu: bool) -> Result<Session> {
    let mut b = Session::builder()?
        .with_intra_threads(a.threads)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    if gpu {
        b = b
            .with_memory_pattern(false)
            .and_then(|b| b.with_parallel_execution(false))
            .and_then(|b| {
                b.with_execution_providers([ep::DirectML::default()
                    .with_device_id(a.gpu)
                    .build()
                    .error_on_failure()])
            })
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    if a.denoise == 1.0 || path.parent().is_some_and(|p| p.ends_with("faces")) {
        return Ok(b.commit_from_file(path)?);
    }
    ensure!(
        a.model == "realesr-general-x4v3" && (0.0..=1.0).contains(&a.denoise),
        "Usa -d entre 0 y 1 con el modelo general"
    );
    let mut strong = fs::read(path)?;
    let weak = fs::read(path.with_file_name("realesr-general-wdn-x4v3.onnx"))?;
    let mapping = tensors::ranges(&strong)?;
    let mild = tensors::ranges(&weak)?;
    ensure!(
        mapping.len() == mild.len() && !mapping.is_empty(),
        "Modelos generales incompatibles"
    );
    for (name, range) in mapping {
        if !name.starts_with("body.") {
            continue;
        }
        let counterpart = mild
            .get(&name)
            .context("Falta un parámetro del modelo suave")?;
        ensure!(
            range.len() == counterpart.len() && range.len() % 4 == 0,
            "Pesos incompatibles"
        );
        for (x, y) in strong[range]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(weak[counterpart.clone()].as_chunks::<4>().0)
        {
            let a1 = f32::from_le_bytes(*x);
            let a2 = f32::from_le_bytes(*y);
            x.copy_from_slice(&(a1 * a.denoise + a2 * (1. - a.denoise)).to_le_bytes());
        }
    }
    Ok(b.commit_from_memory(&strong)?)
}
impl Engine {
    /// Create a reusable inference session from an ONNX file.
    pub fn new(model: &Path, scale: f32, cpu: bool, tile_size: u32) -> Result<Self> {
        let mut a = Args::try_parse_from(["kgen", "-i", "input", "-o", "output"])?;
        a.model = model.to_str().context("Ruta no UTF-8")?.to_owned();
        a.cpu = cpu;
        a.scale = Some(scale);
        a.tile_size = Some(tile_size);
        build_engine(a)
    }
    fn dimensions(&self, w: u32, h: u32) -> (u32, u32) {
        let s = self.args.scale.unwrap_or(self.k as f32);
        (
            ((w as f32 * s) as u32).max(1),
            ((h as f32 * s) as u32).max(1),
        )
    }
    fn upscale(&mut self, img: Rgb32FImage) -> Result<Rgb32FImage> {
        let (w, h) = img.dimensions();
        let mut dst = Rgb32FImage::new(w * self.k, h * self.k);
        self.render_tiles(img, |x, y, pixel| dst.put_pixel(x, y, pixel))?;
        let (ow, oh) = self.dimensions(w, h);
        Ok(if dst.dimensions() == (ow, oh) {
            dst
        } else {
            resize(&dst, ow, oh, Lanczos3)
        })
    }
    fn render_tiles(
        &mut self,
        img: Rgb32FImage,
        mut write: impl FnMut(u32, u32, image::Rgb<f32>),
    ) -> Result<()> {
        let (w, h) = img.dimensions();
        let k = self.k;
        let step = if k == 2 { 2 } else { 1 };
        let round_size = |x: u32| x.next_multiple_of(step);
        let pre = self.args.padding;
        ensure!(
            pre < w && pre < h,
            "El borde debe ser menor que cada dimensión"
        );
        let (pw, ph) = (w + pre, h + pre);
        let (ww, hh) = (round_size(pw), round_size(ph));
        let reflect = |mut i: u32, n: u32| {
            if i >= n + pre {
                i = (n + pre).saturating_sub(2);
            }
            if i < n { i } else { n - 2 - (i - n) }
        };
        let t = if self.args.tile_size == Some(0) {
            ww.max(hh)
        } else {
            round_size(self.args.tile_size.unwrap_or_else(|| {
                if self.args.model.starts_with("realesr-")
                    || self.args.model.starts_with("KGen-")
                    || self.args.model.starts_with("SPAN-")
                    || self.args.model.starts_with("Paragon-")
                {
                    512
                } else {
                    192
                }
            }))
        };
        let m = round_size(self.args.margin);

        for y in (0..h).step_by(t as usize) {
            for x in (0..w).step_by(t as usize) {
                let (l, u) = (x.saturating_sub(m), y.saturating_sub(m));
                let (a, b) = ((x + t + m).min(ww) - l, (y + t + m).min(hh) - u);
                let n = (a * b) as usize;
                let mut data = vec![0f32; n * 3];
                for j in 0..b {
                    for i in 0..a {
                        let p = img.get_pixel(reflect(l + i, w), reflect(u + j, h));
                        for c in 0..3 {
                            data[c * n + (j * a + i) as usize] = p[c];
                        }
                    }
                }
                let input = Tensor::from_array(([1, 3, b as usize, a as usize], data))?;
                let out = self.session.run(ort::inputs![input])?;
                let (shape, v) = out[0].try_extract_tensor::<f32>()?;
                ensure!(
                    **shape == [1, 3, (b * k) as i64, (a * k) as i64],
                    "Dimensiones de salida incompatibles {shape:?}"
                );
                let plane = n * (k * k) as usize;
                for j in y * k..(y + t).min(h) * k {
                    let start = ((j - u * k) * a * k + (x - l) * k) as usize;
                    for (pos, i) in (start..).zip(x * k..(x + t).min(w) * k) {
                        write(
                            i,
                            j,
                            image::Rgb(
                                [v[pos], v[pos + plane], v[pos + 2 * plane]]
                                    .map(|f| f.clamp(0., 1.)),
                            ),
                        );
                    }
                }
            }
        }
        Ok(())
    }
    fn image_file(&mut self, path: &Path, out: &Path) -> Result<()> {
        ensure!(!out.exists(), "Ya existe {}", out.display());
        let src = image::open(path)?;
        self.enhance(&src, out)?.save(out)?;
        Ok(())
    }
    /// Process an image in memory. The output extension determines alpha and bit depth.
    pub fn enhance(&mut self, src: &Img, out: &Path) -> Result<Img> {
        let color = src.color();
        let direct = color == image::ColorType::Rgb8
            && self.faces.is_none()
            && self.args.scale.unwrap_or(self.k as f32) == self.k as f32;
        let mut rgb = Some(src.to_rgb32f());
        let mut times = vec![];
        let mut res = None;
        for i in 0..self.args.repeat {
            let t = Instant::now();
            let frame = if i + 1 == self.args.repeat {
                rgb.take().unwrap()
            } else {
                rgb.as_ref().unwrap().clone()
            };
            drop(res.take());
            res = Some(if direct {
                let mut bytes = image::RgbImage::new(src.width() * self.k, src.height() * self.k);
                self.render_tiles(frame, |x, y, pixel| {
                    bytes.put_pixel(x, y, image::Rgb(pixel.0.map(|v| (v * 255.).round() as u8)));
                })?;
                Img::ImageRgb8(bytes)
            } else {
                Img::ImageRgb32F(self.process_image(frame)?)
            });
            times.push(t.elapsed().as_secs_f64() * 1000.);
        }
        eprintln!("{} · ms RGB {times:.2?}", out.display());
        let mut dst = res.unwrap();
        if direct {
            return Ok(dst);
        }
        let png = ext(out) == "png";
        if color.has_alpha() && !matches!(ext(out).as_str(), "jpg" | "jpeg") {
            let original = src.to_rgba32f();
            let alpha = image::ImageBuffer::from_fn(src.width(), src.height(), |x, y| {
                image::Rgb([original.get_pixel(x, y)[3]; 3])
            });
            let a = if self.args.alpha == "bicubic" {
                resize(
                    &alpha,
                    dst.width(),
                    dst.height(),
                    image::imageops::FilterType::CatmullRom,
                )
            } else {
                self.upscale(alpha)?
            };
            let mut rgba = dst.to_rgba32f();
            for (p, q) in rgba.pixels_mut().zip(a.pixels()) {
                p[3] = q[0];
            }
            dst = Img::ImageRgba32F(rgba);
        }
        let deep = png && color.bits_per_pixel() / color.channel_count() as u16 == 16;
        let result = match (color.has_color() || !png, dst.color().has_alpha(), deep) {
            (true, true, true) => Img::ImageRgba16(dst.to_rgba16()),
            (true, true, false) => Img::ImageRgba8(dst.to_rgba8()),
            (true, false, true) => Img::ImageRgb16(dst.to_rgb16()),
            (true, false, false) => Img::ImageRgb8(dst.to_rgb8()),
            (false, true, true) => Img::ImageLumaA16(dst.to_luma_alpha16()),
            (false, true, false) => Img::ImageLumaA8(dst.to_luma_alpha8()),
            (false, false, true) => Img::ImageLuma16(dst.to_luma16()),
            (false, false, false) => Img::ImageLuma8(dst.to_luma8()),
        };
        Ok(result)
    }
}
fn ext(p: &Path) -> String {
    p.extension()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase()
}
fn build_engine(a: Args) -> Result<Engine> {
    ensure!(
        a.repeat > 0
            && a.threads > 0
            && a.gpu >= 0
            && (1..=16).contains(&a.sessions)
            && a.adapters.iter().all(|&id| id >= 0)
            && (a.adapters.len() + 1) * a.sessions <= 16
            && a.fps.is_none_or(|f| f.is_finite() && f > 0. && f <= 1000.)
            && a.suffix
                .as_ref()
                .is_none_or(|s| !s.contains(['/', char::from(92), ':']))
            && a.tile_size.unwrap_or_default() <= 65536
            && a.margin <= 2048
            && (0.1..=8.).contains(&a.scale.unwrap_or(4.)),
        "Parámetros fuera de rango"
    );
    let mut path = if a.model.ends_with(".onnx") {
        PathBuf::from(&a.model)
    } else {
        std::env::current_exe()?
            .ancestors()
            .skip(1)
            .map(|d| {
                d.join(if a.fast && !a.cpu && a.denoise == 1.0 {
                    "fp16"
                } else {
                    "models"
                })
                .join(format!("{}.onnx", a.model))
            })
            .find(|p| p.is_file())
            .context("Modelo no encontrado")?
    };
    let k = if path.file_stem().unwrap().to_string_lossy().contains("x2") {
        2
    } else {
        4
    };
    let session = match open_session(&path, &a, !a.cpu) {
        Ok(s) => {
            eprintln!("Motor {}", if a.cpu { "CPU" } else { "DirectML" });
            s
        }
        Err(e) if !a.cpu => {
            eprintln!("DirectML falló ({e}), usando CPU");
            if a.fast && !a.model.ends_with(".onnx") {
                path = path
                    .parent()
                    .unwrap()
                    .parent()
                    .unwrap()
                    .join("models")
                    .join(format!("{}.onnx", a.model));
            }
            open_session(&path, &a, false)?
        }
        Err(e) => return Err(e),
    };
    Ok(Engine {
        faces: if a.faces {
            Some(faces::FaceRestorer::open_session(&a)?)
        } else {
            None
        },
        args: a,
        session,
        k,
    })
}
fn name(a: &Args, p: &Path) -> Result<PathBuf> {
    let mut name = if a.format.is_none() && a.suffix.is_none() {
        p.file_name()
    } else {
        p.file_stem()
    }
    .context("Nombre inválido")?
    .to_owned();
    if let Some(s) = &a.suffix
        && !s.is_empty()
    {
        name.push(format!("_{s}"));
    }
    let original = ext(p);
    let format = match a.format.as_deref() {
        Some("auto") => original.as_str(),
        Some(f) => f,
        None => "png",
    };
    name.push(format!(".{format}"));
    Ok(a.output.join(name))
}
pub fn execute() -> Result<()> {
    if std::env::args_os().nth(1).is_some_and(|s| s == "models") {
        println!("{}", api::catalog());
        return Ok(());
    }
    if std::env::args_os().nth(1).is_some_and(|s| s == "serve") {
        return api::start();
    }
    let mut a = cli::parse::<Args>(std::env::args_os());
    if let Some(path) = a.config.take() {
        api::configure(&mut a, &path)?;
    }
    if a.model == "auto" {
        a.model = if a.denoise == 1.0 {
            "SPAN-JPEG_x4"
        } else {
            "realesr-general-x4v3"
        }
        .into();
    }
    let (i, mut o) = (a.input.clone(), a.output.clone());
    let mut engine = build_engine(a)?;
    if i.is_dir() && matches!(ext(&o).as_str(), "mp4" | "mkv") {
        return engine.sequence(&i, &o);
    }
    if i.is_dir() {
        fs::create_dir_all(&o)?;
        let mut inputs = vec![];
        for entry in fs::read_dir(i)? {
            let p = entry?.path();
            if p.is_file() && matches!(ext(&p).as_str(), "jpg" | "jpeg" | "png" | "webp") {
                inputs.push((p.clone(), name(&engine.args, &p)?));
            }
        }
        ensure!(!inputs.is_empty(), "Sin imágenes compatibles");
        inputs.sort();
        batches(&mut engine, inputs)?;
    } else {
        if o.is_dir() || o.extension().is_none() {
            o = if matches!(ext(&i).as_str(), "mp4" | "mkv" | "avi" | "mov" | "webm") {
                o.join(format!(
                    "{}_{}.mp4",
                    i.file_stem().unwrap().to_string_lossy(),
                    engine.args.suffix.as_deref().unwrap_or("out")
                ))
            } else {
                name(&engine.args, &i)?
            };
        }
        if let Some(parent) = o.parent() {
            fs::create_dir_all(parent)?;
        }
        if matches!(ext(&i).as_str(), "mp4" | "mkv" | "avi" | "mov" | "webm") {
            engine.video(&i, &o)?;
        } else {
            engine.image_file(&i, &o)?;
        }
    }
    Ok(())
}

// Limit each queue to one pending image to bound RAM usage.
fn batches(engine: &mut Engine, inputs: Vec<(PathBuf, PathBuf)>) -> Result<()> {
    use std::sync::mpsc::sync_channel;
    let mut destinations = std::collections::HashSet::new();
    for (_, p) in &inputs {
        ensure!(
            !p.exists() && destinations.insert(p.to_string_lossy().to_lowercase()),
            "Destino existente o repetido {}",
            p.display()
        );
    }
    std::thread::scope(|scope| -> Result<()> {
        let (tx, rx) = sync_channel(1);
        let (save, outputs) = sync_channel::<(Img, PathBuf)>(1);
        scope.spawn(move || {
            for (p, dst) in inputs {
                if tx
                    .send((
                        image::open(&p).with_context(|| p.display().to_string()),
                        dst,
                    ))
                    .is_err()
                {
                    break;
                }
            }
        });
        let writer_task = scope.spawn(move || -> Result<()> {
            for (img, p) in outputs {
                img.save(&p).with_context(|| p.display().to_string())?;
            }
            Ok(())
        });
        for (im, out) in rx {
            let result = engine.enhance(&im?, &out)?;
            if save.send((result, out)).is_err() {
                break;
            }
        }
        drop(save);
        writer_task
            .join()
            .map_err(|_| anyhow::anyhow!("Error de escritura"))?
    })
}
