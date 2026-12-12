use super::*;
use std::{
    io::{Read, Write},
    process::{Child, Command, Stdio},
};

struct ChildProcess(Child);
impl Drop for ChildProcess {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
impl Engine {
    pub fn sequence(&mut self, dir: &Path, out: &Path) -> Result<()> {
        ensure!(!out.exists(), "Ya existe el vídeo de salida");
        if let Some(parent) = out.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut paths = vec![];
        for e in fs::read_dir(dir)? {
            let p = e?.path();
            if p.is_file() && matches!(ext(&p).as_str(), "png" | "jpg" | "jpeg" | "webp") {
                paths.push(p);
            }
        }
        paths.sort();
        let (w, h) = image::image_dimensions(paths.first().context("Carpeta sin fotogramas")?)?;
        let temp = tempfile::tempdir()?;
        let source = temp.path().join("source.mkv");
        let mut child = ChildProcess(
            Command::new(&self.args.ffmpeg)
                .args([
                    "-v",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    &format!("{w}x{h}"),
                    "-r",
                    &self.args.fps.unwrap_or(24.).to_string(),
                    "-i",
                    "pipe:0",
                    "-c:v",
                    "ffv1",
                ])
                .arg(&source)
                .stdin(Stdio::piped())
                .spawn()?,
        );
        let mut writer = child.0.stdin.take().unwrap();
        for p in paths {
            let img = image::open(&p)?.into_rgb8();
            ensure!(
                img.dimensions() == (w, h),
                "Dimensiones distintas en {}",
                p.display()
            );
            writer.write_all(&img)?;
        }
        drop(writer);
        ensure!(
            child.0.wait()?.success(),
            "Falló la creación de la secuencia"
        );
        self.video(&source, out)
    }

    pub fn video(&mut self, input: &Path, out: &Path) -> Result<()> {
        ensure!(!out.exists(), "Ya existe el vídeo de salida");
        let probe = self.args.ffmpeg.with_file_name("ffprobe.exe");
        let info = Command::new(if probe.is_file() {
            probe
        } else {
            PathBuf::from("ffprobe")
        })
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate",
            "-of",
            "csv=p=0",
        ])
        .arg(input)
        .output()
        .context("Instala FFmpeg y ffprobe")?;
        ensure!(info.status.success(), "No se pudo analizar el vídeo");
        let line = String::from_utf8(info.stdout)?;
        let mut fields = line
            .lines()
            .next()
            .context("Sin pista de vídeo")?
            .split(',');
        let w: u32 = fields.next().context("Falta ancho")?.parse()?;
        let h: u32 = fields.next().context("Falta alto")?.parse()?;
        let fps = fields.next().context("Faltan FPS")?;
        ensure!(
            w > 0 && h > 0 && fps != "0/0",
            "Vídeo sin dimensiones o frecuencia válidas"
        );
        let (ow, oh) = self.dimensions(w, h);
        let mut dec = ChildProcess(
            Command::new(&self.args.ffmpeg)
                .args(["-nostdin", "-v", "error", "-xerror", "-noautorotate", "-i"])
                .arg(input)
                .args([
                    "-map",
                    "0:v:0",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-fps_mode",
                    "passthrough",
                    "pipe:1",
                ])
                .stdout(Stdio::piped())
                .spawn()?,
        );
        let codecs = Command::new(&self.args.ffmpeg)
            .args(["-hide_banner", "-encoders"])
            .output()?;
        let x264 = String::from_utf8_lossy(&codecs.stdout).contains("libx264 ");
        let options: &[&str] = if x264 {
            &["libx264", "-preset", "veryfast", "-crf", "17"]
        } else {
            &[
                "libopenh264",
                "-b:v",
                "12M",
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            ]
        };
        let mut enc = ChildProcess(
            Command::new(&self.args.ffmpeg)
                .args([
                    "-v",
                    "error",
                    "-n",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    &format!("{ow}x{oh}"),
                    "-r",
                    fps,
                    "-i",
                    "pipe:0",
                    "-i",
                ])
                .arg(input)
                .args(["-map", "0:v:0", "-map", "1:a?", "-c:a", "aac", "-c:v"])
                .args(options)
                .args([
                    "-pix_fmt",
                    if !x264 || (ow | oh) & 1 == 0 {
                        "yuv420p"
                    } else {
                        "yuv444p"
                    },
                ])
                .arg(out)
                .stdin(Stdio::piped())
                .spawn()?,
        );
        let mut reader = dec.0.stdout.take().unwrap();
        let mut writer = enc.0.stdin.take().unwrap();
        let mut extras = vec![];
        let ids = std::iter::once(self.args.gpu).chain(self.args.adapters.iter().copied());
        for gpu in ids
            .flat_map(|id| std::iter::repeat_n(id, self.args.sessions))
            .skip(1)
        {
            let mut options = self.args.clone();
            options.gpu = gpu;
            extras.push(build_engine(options)?);
        }
        let mut engines = vec![self];
        engines.extend(extras.iter_mut());
        let mut n = 0usize;
        let start = Instant::now();
        loop {
            let mut frames = Vec::with_capacity(engines.len());
            for _ in 0..engines.len() {
                let mut buf = image::RgbImage::new(w, h);
                if reader.read(&mut buf.as_mut()[..1])? == 0 {
                    break;
                }
                reader.read_exact(&mut buf.as_mut()[1..])?;
                frames.push(buf);
            }
            if frames.is_empty() {
                break;
            }
            let execute = |m: &mut Engine, buf: image::RgbImage| -> Result<image::RgbImage> {
                let rgb = Img::ImageRgb8(buf).into_rgb32f();
                Ok(Img::ImageRgb32F(m.process_image(rgb)?).into_rgb8())
            };
            if frames.len() == 1 {
                writer.write_all(&execute(engines[0], frames.pop().unwrap())?)?;
                n += 1;
            } else {
                std::thread::scope(|scope| -> Result<()> {
                    let tasks = engines
                        .iter_mut()
                        .zip(frames)
                        .map(|(m, buf)| scope.spawn(move || execute(m, buf)))
                        .collect::<Vec<_>>();
                    for task in tasks {
                        let frame = task
                            .join()
                            .map_err(|_| anyhow::anyhow!("Fallo de la sesión de vídeo"))??;
                        writer.write_all(&frame)?;
                        n += 1;
                    }
                    Ok(())
                })?;
            }
            if n.is_multiple_of(30) {
                eprintln!(
                    "{n} fotogramas · {:.2} fps",
                    n as f64 / start.elapsed().as_secs_f64()
                );
            }
        }
        drop(writer);
        ensure!(
            dec.0.wait()?.success() && enc.0.wait()?.success() && n > 0,
            "Falló el procesamiento del vídeo"
        );
        eprintln!("{n} fotogramas procesados");
        Ok(())
    }
}
