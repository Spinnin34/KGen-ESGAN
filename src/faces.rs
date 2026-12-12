use super::*;
use image::{
    GrayImage, Luma, Rgb,
    imageops::{FilterType::Triangle, blur},
};
type Point = (f32, f32);
const REF: [Point; 5] = [
    (192.98138, 239.94708),
    (318.90277, 240.1936),
    (256.63416, 314.01935),
    (201.26117, 371.41043),
    (313.08905, 371.15118),
];
struct Face {
    p: [Point; 5],
    c: [f32; 4],
    score: f32,
}
impl Face {
    fn overlaps(&self, other_face: &Self) -> bool {
        let [x, y, a, b] = self.c;
        let [u, v, c, d] = other_face.c;
        let inter = (a.min(c) - x.max(u)).max(0.) * (b.min(d) - y.max(v)).max(0.);
        inter > 0.4 * ((a - x) * (b - y) + (c - u) * (d - v) - inter)
    }
}
// Fit a similarity transform from the aligned portrait to the source.
struct Affine {
    a: f32,
    b: f32,
    x: f32,
    y: f32,
}
impl Affine {
    fn estimate(p: [Point; 5]) -> Self {
        let center = |v: &[Point]| {
            v.iter()
                .fold((0., 0.), |(x, y), (u, w)| (x + u / 5., y + w / 5.))
        };
        let (cx, cy) = center(&REF);
        let (dx, dy) = center(&p);
        let (mut a, mut b, mut d) = (0., 0., 0.);
        for ((x, y), (u, v)) in REF.into_iter().zip(p) {
            let (x, y, u, v) = (x - cx, y - cy, u - dx, v - dy);
            a += x * u + y * v;
            b += x * v - y * u;
            d += x * x + y * y;
        }
        a /= d;
        b /= d;
        Self {
            a,
            b,
            x: dx - a * cx + b * cy,
            y: dy - b * cx - a * cy,
        }
    }
    fn map(&self, x: f32, y: f32) -> Point {
        (
            self.x + self.a * x - self.b * y,
            self.y + self.b * x + self.a * y,
        )
    }
    fn inverse(&self, x: f32, y: f32) -> Point {
        let (x, y) = (x - self.x, y - self.y);
        let d = self.a * self.a + self.b * self.b;
        ((x * self.a + y * self.b) / d, (y * self.a - x * self.b) / d)
    }
}
fn sample_pixel(im: &Rgb32FImage, (x, y): Point) -> Rgb<f32> {
    image::imageops::interpolate_bilinear(im, x, y).unwrap_or(Rgb([0.53, 0.52, 0.53]))
}
pub struct FaceRestorer {
    det: Session,
    network: Session,
    seg: Session,
}
impl FaceRestorer {
    pub fn open_session(a: &Args) -> Result<Self> {
        let dir = std::env::current_exe()?
            .ancestors()
            .skip(1)
            .map(|p| p.join("faces"))
            .find(|p| p.is_dir())
            .context("Falta la carpeta faces")?;
        let load_weights = |n: &str| {
            let path = dir.join(format!("{n}.onnx"));
            super::open_session(&path, a, !a.cpu).or_else(|e| {
                eprintln!("{n} en CPU por {e}");
                super::open_session(&path, a, false)
            })
        };
        Ok(Self {
            det: load_weights("retinaface_10g")?,
            network: load_weights("gfpgan_1.4")?,
            seg: load_weights("bisenet_resnet_34")?,
        })
    }
    fn detect(&mut self, img: &Rgb32FImage) -> Result<Vec<Face>> {
        let (w, h) = img.dimensions();
        let s = 640. / w.max(h) as f32;
        let mini = resize(
            img,
            ((w as f32 * s).round() as u32).max(1),
            ((h as f32 * s).round() as u32).max(1),
            Triangle,
        );
        let mut v = vec![-127.5f32 / 128.; 3 * 640 * 640];
        for (x, y, p) in mini.enumerate_pixels() {
            for c in 0..3 {
                v[c * 640 * 640 + (y * 640 + x) as usize] = (p[2 - c] * 255. - 127.5) / 128.;
            }
        }
        let out = self
            .det
            .run(ort::inputs![Tensor::from_array(([1, 3, 640, 640], v))?])?;
        let mut candidates = vec![];
        for (i, step) in [8, 16, 32].into_iter().enumerate() {
            let width = 640 / step;
            let (_, scores) = out[i].try_extract_tensor::<f32>()?;
            let (_, boxes) = out[i + 3].try_extract_tensor::<f32>()?;
            let (_, landmarks) = out[i + 6].try_extract_tensor::<f32>()?;
            ensure!(
                scores.len() == width * width * 2
                    && landmarks.len() == 10 * scores.len()
                    && boxes.len() == 4 * scores.len(),
                "Formato del detector no compatible"
            );
            let f = step as f32 / s;
            for (j, &score) in scores.iter().enumerate() {
                if score < 0.7 {
                    continue;
                }
                let (x, y) = ((j / 2 % width) as f32, (j / 2 / width) as f32);
                let b = &boxes[4 * j..];
                let z = &landmarks[10 * j..];
                let p: [Point; 5] =
                    std::array::from_fn(|m| ((x + z[2 * m]) * f, (y + z[2 * m + 1]) * f));
                if (p[0].0 - p[1].0).hypot(p[0].1 - p[1].1) < 5. {
                    continue;
                }
                candidates.push(Face {
                    p,
                    c: [
                        (x - b[0]) * f,
                        (y - b[1]) * f,
                        (x + b[2]) * f,
                        (y + b[3]) * f,
                    ],
                    score,
                });
            }
        }
        candidates.sort_by(|x, y| y.score.total_cmp(&x.score));
        let mut faces = vec![];
        for c in candidates {
            if !faces.iter().any(|o| c.overlaps(o)) {
                faces.push(c);
            }
        }
        Ok(faces)
    }
    pub fn forward(&mut self, img: &Rgb32FImage, dst: &mut Rgb32FImage) -> Result<()> {
        const N: usize = 512 * 512;
        let faces = self.detect(img)?;
        if !faces.is_empty() {
            eprintln!("Rostros detectados: {}", faces.len());
        }
        let sx = dst.width() as f32 / img.width() as f32;
        let sy = dst.height() as f32 / img.height() as f32;
        for face in faces {
            let t = Affine::estimate(face.p);
            let mut v = vec![0f32; 3 * N];
            for j in 0..N {
                let p = sample_pixel(img, t.map((j % 512) as f32, (j / 512) as f32));
                for c in 0..3 {
                    v[c * N + j] = p[c] * 2. - 1.;
                }
            }
            let out = self
                .network
                .run(ort::inputs![Tensor::from_array(([1, 3, 512, 512], v))?])?;
            let (_, f) = out[0].try_extract_tensor::<f32>()?;
            ensure!(f.len() == 3 * N, "Salida GFPGAN inválida");
            let mut seg = vec![0f32; 3 * N];
            let restored = Rgb32FImage::from_fn(512, 512, |x, y| {
                let j = (y * 512 + x) as usize;
                Rgb(std::array::from_fn(|c| {
                    let value = ((f[c * N + j] + 1.) * 0.5).clamp(0., 1.);
                    seg[c * N + j] = (value - [0.485, 0.456, 0.406][c]) / [0.229, 0.224, 0.225][c];
                    value
                }))
            });
            let out = self
                .seg
                .run(ort::inputs![Tensor::from_array(([1, 3, 512, 512], seg))?])?;
            let (_, logits) = out[0].try_extract_tensor::<f32>()?;
            ensure!(logits.len() == 19 * N, "Formato de segmentación inesperado");
            let mask = GrayImage::from_fn(512, 512, |x, y| {
                let j = (y * 512 + x) as usize;
                let mut category = 0;
                for i in 1..19 {
                    if logits[i * N + j] > logits[category * N + j] {
                        category = i;
                    }
                }
                Luma([
                    if matches!(category, 1..=13 | 15)
                        && (10..502).contains(&x)
                        && (10..502).contains(&y)
                    {
                        255
                    } else {
                        0
                    },
                ])
            });
            let mask = blur(&mask, 9.);
            let (cx, cy) = t.map(256., 256.);
            let r = 257. * (t.a.abs() + t.b.abs());
            for y in ((cy - r) * sy) as u32..dst.height().min(((cy + r) * sy).ceil() as u32) {
                for x in ((cx - r) * sx) as u32..dst.width().min(((cx + r) * sx).ceil() as u32) {
                    let (u, v) =
                        t.inverse((x as f32 + 0.5) / sx - 0.5, (y as f32 + 0.5) / sy - 0.5);
                    if !(0.0..=511.).contains(&u) || !(0.0..=511.).contains(&v) {
                        continue;
                    }
                    let alpha = mask.get_pixel(u.round() as u32, v.round() as u32)[0] as f32 / 255.;
                    if alpha > 0. {
                        let q = sample_pixel(&restored, (u, v));
                        let px = dst.get_pixel_mut(x, y);
                        for c in 0..3 {
                            px[c] += alpha * (q[c] - px[c]);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
impl Engine {
    pub fn process_image(&mut self, rgb: Rgb32FImage) -> Result<Rgb32FImage> {
        if self.faces.is_none() {
            return self.upscale(rgb);
        }
        let mut dst = self.upscale(rgb.clone())?;
        self.faces.as_mut().unwrap().forward(&rgb, &mut dst)?;
        Ok(dst)
    }
}
#[test]
fn alignment() {
    let t = Affine::estimate(REF.map(|(x, y)| (y * 0.3 + 2., -x * 0.3 + 8.)));
    let (x, y) = t.map(20., 50.);
    assert!((x - 17.).abs() < 0.001 && (y - 2.).abs() < 0.001);
    let (u, v) = t.inverse(x, y);
    assert!((u - 20.).abs() < 0.001 && (v - 50.).abs() < 0.001);
}
