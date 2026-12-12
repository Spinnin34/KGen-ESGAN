use super::*;
use rand::{
    Rng,
    distributions::{Distribution, WeightedIndex},
    rngs::StdRng,
    seq::SliceRandom,
};
use serde_yaml::Value as Y;
use std::f64::consts::PI;
type Pair = (T, T);

fn read_image(path: &Path) -> Result<T> {
    let im = if let Some(dir) = path
        .parent()
        .filter(|d| d.extension().is_some_and(|x| x == "lmdb"))
    {
        use lmdb::{Environment, EnvironmentFlags, Transaction};
        let env = Environment::new()
            .set_flags(EnvironmentFlags::READ_ONLY | EnvironmentFlags::NO_TLS)
            .open(dir)?;
        let db = env.open_db(None)?;
        let txn = env.begin_ro_txn()?;
        let key = path
            .file_stem()
            .context("Falta clave LMDB")?
            .to_string_lossy();
        image::load_from_memory(txn.get(db, &key.as_bytes())?)
    } else {
        image::open(path)
    }
    .with_context(|| path.display().to_string())?
    .into_rgb32f();
    let (w, h) = im.dimensions();
    Ok(T::from_slice(im.as_raw())
        .view([1, h as i64, w as i64, 3])
        .permute([0, 3, 1, 2]))
}
fn reflect_indices(n: i64, total: i64) -> T {
    let m = (n - 1).max(1);
    T::from_slice(
        &(0..total)
            .map(|i| (m - (m - i % (2 * m)).abs()).min(n - 1))
            .collect::<Vec<_>>(),
    )
}
fn crop(x: &T, y: i64, z: i64, n: i64) -> T {
    x.narrow(2, y, n).narrow(3, z, n).contiguous()
}
fn context_crop(x: &T, n: i64, r: &mut StdRng) -> T {
    let mut a = x.shallow_clone();
    for d in [2, 3] {
        let k = a.size()[d];
        if k < n {
            a = a.index_select(d as i64, &reflect_indices(k, n));
        }
    }
    crop(
        &a,
        r.gen_range(0..=a.size()[2] - n),
        r.gen_range(0..=a.size()[3] - n),
        n,
    )
}
fn filter_image(x: &T, f: &T) -> T {
    let (h, w) = (f.size()[0], f.size()[1]);
    let a = x.reflection_pad2d([w / 2, w / 2, h / 2, h / 2]);
    a.conv2d(
        &f.view([1, 1, h, w]).repeat([3, 1, 1, 1]),
        None::<&T>,
        1,
        0,
        1,
        3,
    )
}
pub fn sharpen(x: &T) -> T {
    let a = T::arange_start(-25, 26, (Kind::Float, Device::Cpu));
    let v = (&a * &a / (-128.)).exp();
    let f = (&v / v.sum(Kind::Float)).view([1, 51]);
    let smooth = |x: &T| filter_image(&filter_image(x, &f), &f.tr());
    let detail = x - smooth(x);
    let matte = smooth(&(detail.abs() * 255.).gt(10.).to_kind(Kind::Float));
    x + matte * ((x + detail * 0.5).clamp(0., 1.) - x)
}
fn sample_range(r: &mut StdRng, param: &Y) -> f64 {
    let a = param[0].as_f64().unwrap();
    let b = param[1].as_f64().unwrap();
    r.gen_range(a..=b)
}
fn choose(r: &mut StdRng, p: &Y) -> usize {
    WeightedIndex::new(p.as_sequence().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .unwrap()
        .sample(r)
}
fn kernel(r: &mut StdRng, d: &Y, s: &str, is_final: bool) -> T {
    let radius = r.gen_range(3i64..=10);
    let n = 2 * radius + 1;
    let parameter = |k: &str| &d[format!("{k}{s}")];
    let sinc = is_final || r.gen_bool(parameter("sinc_prob").as_f64().unwrap());
    let cutoff = r.gen_range(PI / if n < 13 || is_final { 3. } else { 5. }..PI);
    let category = parameter("kernel_list")[choose(r, parameter("kernel_prob"))]
        .as_str()
        .unwrap();
    let sx = sample_range(r, parameter("blur_sigma"));
    let sy = if category.contains("aniso") {
        sample_range(r, parameter("blur_sigma"))
    } else {
        sx
    };
    let (sin, cos) = r.gen_range(-PI..PI).sin_cos();
    let plateau = category.starts_with("plateau");
    let beta = if plateau {
        sample_range(r, parameter("betap_range"))
    } else if category.starts_with("generalized") {
        let p = parameter("betag_range");
        if r.gen_bool(0.5) {
            r.gen_range(p[0].as_f64().unwrap()..=1.)
        } else {
            r.gen_range(1.0..=p[1].as_f64().unwrap())
        }
    } else {
        1.
    };
    let mut v = vec![];
    for i in -radius..=radius {
        for j in -radius..=radius {
            let (x, y) = (i as f64, j as f64);
            let z = if sinc {
                let dist = x.hypot(y);
                if dist == 0. {
                    cutoff * cutoff / (4. * PI)
                } else {
                    cutoff * libm::j1(cutoff * dist) / (2. * PI * dist)
                }
            } else {
                let q = (((cos * x + sin * y) / sx).powi(2) + ((cos * y - sin * x) / sy).powi(2))
                    .powf(beta);
                if plateau {
                    1. / (1. + q)
                } else {
                    (-0.5 * q).exp()
                }
            };
            v.push(z as f32);
        }
    }
    let t = T::from_slice(&v).view([n, n]);
    &t / t.sum(Kind::Float)
}
fn resize_random(x: &T, n: i64, r: &mut StdRng) -> T {
    match r.gen_range(0..3) {
        0 => x.adaptive_avg_pool2d([n, n]),
        1 => x.upsample_bilinear2d([n, n], false, None, None),
        _ => x.upsample_bicubic2d([n, n], false, None, None),
    }
}
fn stage(x: &T, n: i64, r: &mut StdRng, p: &Y, s: &str) -> T {
    let parameter = |k: &str| &p[format!("{k}{s}")];
    let limits = parameter("resize_range");
    let scale = match choose(r, parameter("resize_prob")) {
        0 => r.gen_range(1.0..=limits[1].as_f64().unwrap()),
        1 => r.gen_range(limits[0].as_f64().unwrap()..=1.),
        _ => 1.,
    };
    let x = resize_random(x, ((n as f64 * scale) as i64).max(11), r);
    let gray = r.gen_bool(parameter("gray_noise_prob").as_f64().unwrap());
    let base = if gray {
        (&x * T::from_slice(&[0.299f32, 0.587, 0.114]).view([1, 3, 1, 1])).sum_dim_intlist(
            &[1i64][..],
            true,
            Kind::Float,
        )
    } else {
        x.shallow_clone()
    };
    let denoise = if r.gen_bool(parameter("gaussian_noise_prob").as_f64().unwrap()) {
        base.randn_like() * (sample_range(r, parameter("noise_range")) / 255.)
    } else {
        let z = (base * 255.).round().clamp(0., 255.) / 255.;
        let levels = (z
            .internal_unique(false, false)
            .0
            .numel()
            .next_power_of_two()) as f64;
        ((&z * levels).poisson() / levels - z) * sample_range(r, parameter("poisson_scale_range"))
    };
    (x + denoise).clamp(0., 1.)
}
fn jpeg(x: &T, q: f64) -> Result<T> {
    let h = x.size()[2];
    let data = (x.clamp(0., 1.) * 255.)
        .round()
        .to_kind(Kind::Uint8)
        .permute([0, 2, 3, 1])
        .contiguous();
    let mut v = vec![0; data.numel()];
    data.copy_data_u8(&mut v, data.numel());
    let mut b = vec![];
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut b, q as u8).encode(
        &v,
        h as u32,
        h as u32,
        image::ExtendedColorType::Rgb8,
    )?;
    let im = image::load_from_memory(&b)?.into_rgb32f();
    Ok(T::from_slice(im.as_raw())
        .view([1, h, h, 3])
        .permute([0, 3, 1, 2]))
}
fn degrade(gt: &T, k: i64, r: &mut StdRng, p: &Y) -> Result<T> {
    let d = &p["datasets"]["train"];
    let n = gt.size()[2];
    let x = filter_image(gt, &kernel(r, d, "", false));
    let x = stage(&x, n, r, p, "");
    let mut x = jpeg(&x, sample_range(r, &p["jpeg_range"]))?;
    if r.gen_bool(p["second_blur_prob"].as_f64().unwrap()) {
        x = filter_image(&x, &kernel(r, d, "2", false));
    }
    x = stage(&x, n / k, r, p, "2");
    let before = r.gen_bool(0.5);
    let q = sample_range(r, &p["jpeg_range2"]);
    if before {
        x = jpeg(&x, q)?;
    }
    x = resize_random(&x, n / k, r);
    if r.gen_bool(d["final_sinc_prob"].as_f64().unwrap()) {
        x = filter_image(&x, &kernel(r, d, "", true));
    }
    if !before {
        x = jpeg(&x, q)?;
    }
    Ok((x * 255.).round().clamp(0., 255.) / 255.)
}
pub struct Dataset {
    files: Vec<(PathBuf, Option<PathBuf>)>,
    order: Vec<usize>,
    queue: Vec<Pair>,
    cap: usize,
}
impl Dataset {
    pub fn new(
        meta: Option<&Path>,
        gt: &Path,
        lq: Option<&Path>,
        cap: usize,
        template: &str,
    ) -> Result<Self> {
        let mut files = vec![];
        let db = gt.extension().is_some_and(|x| x == "lmdb");
        if !db && meta.is_none() {
            for e in std::fs::read_dir(gt)? {
                let path = e?.path();
                if !path.is_file() {
                    continue;
                }
                let ext = path.extension().unwrap_or_default().to_string_lossy();
                if !matches!(
                    ext.to_ascii_lowercase().as_str(),
                    "png" | "jpg" | "jpeg" | "webp"
                ) {
                    continue;
                }
                let name = path.file_stem().unwrap().to_string_lossy();
                let low_path =
                    lq.map(|root| root.join(format!("{}.{ext}", template.replace("{}", &name))));
                files.push((path, low_path));
            }
            files.sort();
        } else {
            let source_path = if db {
                gt.join("meta_info.txt")
            } else {
                meta.unwrap().to_owned()
            };
            for line in std::fs::read_to_string(&source_path)
                .with_context(|| source_path.display().to_string())?
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
            {
                let (a, b) = if db {
                    let key = line.split(" (").next().unwrap();
                    (key, lq.map(|root| root.join(key)))
                } else if let Some(root) = lq {
                    let (x, y) = line.split_once(',').context(
                        "La lista emparejada debe contener dos rutas separadas por coma",
                    )?;
                    (x.trim(), Some(root.join(y.trim())))
                } else {
                    (line.split(" (").next().unwrap(), None)
                };
                files.push((gt.join(a), b));
            }
        }
        ensure!(!files.is_empty(), "Lista vacía");
        Ok(Self {
            files,
            order: vec![],
            queue: vec![],
            cap: if lq.is_none() { cap } else { 0 },
        })
    }
    pub fn batch(&mut self, r: &mut StdRng, p: &Y, n: i64, b: usize) -> Result<Pair> {
        let k = p["scale"].as_i64().unwrap();
        let d = &p["datasets"]["train"];
        let mut pairs = vec![];
        for _ in 0..b {
            if self.order.is_empty() {
                self.order = (0..self.files.len()).collect();
                if d["use_shuffle"].as_bool().unwrap_or(true) {
                    self.order.shuffle(r);
                }
            }
            let (a, b) = &self.files[self.order.pop().unwrap()];
            let mut gt = read_image(a)?;
            let mut lq = if let Some(low) = b {
                let x = read_image(low)?;
                ensure!(
                    gt.size()[2] == x.size()[2] * k && gt.size()[3] == x.size()[3] * k,
                    "Escala incorrecta en {}",
                    a.display()
                );
                x
            } else {
                gt = context_crop(&gt, n.max(400), r);
                let sharp = if p["gt_usm"].as_bool().unwrap_or(true) {
                    sharpen(&gt)
                } else {
                    gt.shallow_clone()
                };
                let x = degrade(&sharp, k, r, p)?;
                if p["gt_usm"].as_bool() == Some(true) {
                    gt = sharp;
                }
                x
            };
            let (h, w) = (lq.size()[2], lq.size()[3]);
            ensure!(
                h >= n / k && w >= n / k,
                "Imagen demasiado pequeña para el recorte"
            );
            let (y, z) = (r.gen_range(0..=h - n / k), r.gen_range(0..=w - n / k));
            gt = crop(&gt, y * k, z * k, n);
            lq = crop(&lq, y, z, n / k);
            let rot = d["use_rot"].as_bool().unwrap_or(false);
            for (dim, enabled) in [(3, d["use_hflip"].as_bool().unwrap_or(false)), (2, rot)] {
                if enabled && r.gen_bool(0.5) {
                    gt = gt.flip([dim]);
                    lq = lq.flip([dim]);
                }
            }
            if rot && r.gen_bool(0.5) {
                gt = gt.transpose(2, 3);
                lq = lq.transpose(2, 3);
            }
            if let (Some(mean), Some(std)) = (d["mean"].as_sequence(), d["std"].as_sequence()) {
                let vector = |v: &[Y]| -> Result<T> {
                    ensure!(v.len() == 3, "Se necesitan tres componentes RGB");
                    let a = v
                        .iter()
                        .map(|x| x.as_f64().context("Componente no numérico"))
                        .collect::<Result<Vec<_>>>()?;
                    Ok(T::from_slice(&a).to_kind(Kind::Float).view([1, 3, 1, 1]))
                };
                let average = vector(mean)?;
                let deviation = vector(std)?;
                ensure!(
                    deviation.min().double_value(&[]) > 0.,
                    "Desviación no positiva"
                );
                lq = (lq - &average) / &deviation;
                gt = (gt - &average) / &deviation;
            }
            pairs.push((lq, gt));
        }
        if self.cap > 0 {
            if self.queue.len() == self.cap {
                self.queue.shuffle(r);
                for (x, y) in pairs.iter_mut().zip(&mut self.queue) {
                    std::mem::swap(x, y);
                }
            } else {
                for (x, y) in &pairs {
                    self.queue.push((x.shallow_clone(), y.shallow_clone()));
                }
            }
        }
        let (x, y): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
        Ok((T::cat(&x, 0), T::cat(&y, 0)))
    }
}

impl Dataset {
    pub fn validate(&self, network: &Generator, k: i64, dir: &Path) -> Result<f64> {
        std::fs::create_dir(dir)?;
        let mut sum = 0.;
        for (i, (a, b)) in self.files.iter().enumerate() {
            let gt = read_image(a)?;
            let x = read_image(b.as_ref().context("Falta LQ de validación")?)?;
            let (h, w) = (x.size()[2], x.size()[3]);
            ensure!(
                gt.size()[2] == h * k && gt.size()[3] == w * k,
                "Pareja de validación desalineada"
            );
            let x = if k == 2 {
                x.reflection_pad2d([0, w % 2, 0, h % 2])
            } else {
                x
            };
            let y = no_grad(|| network.forward(&x))
                .narrow(2, 0, h * k)
                .narrow(3, 0, w * k)
                .clamp(0., 1.);
            let mse = (&gt - &y).square().mean(Kind::Float).double_value(&[]);
            sum += -10. * mse.max(1e-14).log10();
            let bytes = (y * 255.)
                .round()
                .to_kind(Kind::Uint8)
                .permute([0, 2, 3, 1])
                .contiguous();
            let mut v = vec![0; bytes.numel()];
            bytes.copy_data_u8(&mut v, bytes.numel());
            image::save_buffer(
                dir.join(format!("{i:05}.png")),
                &v,
                (w * k) as u32,
                (h * k) as u32,
                image::ExtendedColorType::Rgb8,
            )?;
        }
        Ok(sum / self.files.len() as f64)
    }
}
