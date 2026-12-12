use tch::{
    Kind, Tensor as T,
    nn::{self, Conv2D, Path},
    no_grad,
};
fn uniform(fan: i64) -> nn::Init {
    let v = 1. / (fan as f64).sqrt();
    nn::Init::Uniform { lo: -v, up: v }
}
fn conv(p: Path, i: i64, o: i64) -> Conv2D {
    nn::conv2d(
        p,
        i,
        o,
        3,
        nn::ConvConfig {
            padding: 1,
            ws_init: uniform(i * 9),
            bs_init: uniform(i * 9),
            ..Default::default()
        },
    )
}
fn act(x: T) -> T {
    x.maximum(&(&x * 0.2))
}
fn upscale(x: &T, k: i64) -> T {
    x.upsample_nearest2d([x.size()[2] * k, x.size()[3] * k], None, None)
}

struct DenseBlock(Vec<Conv2D>);
impl DenseBlock {
    fn new(p: Path, f: i64, g: i64) -> Self {
        Self(
            (0..5)
                .map(|i| {
                    let mut c = conv(
                        &p / format!("conv{}", i + 1),
                        f + g * i,
                        if i == 4 { f } else { g },
                    );
                    no_grad(|| {
                        c.ws.init(nn::init::DEFAULT_KAIMING_NORMAL);
                        let _ = c.ws.g_mul_scalar_(0.1);
                        let _ = c.bs.as_mut().unwrap().zero_();
                    });
                    c
                })
                .collect(),
        )
    }
    fn forward(&self, x: &T) -> T {
        let mut v = vec![x.shallow_clone()];
        for c in &self.0[..4] {
            v.push(act(T::cat(&v, 1).apply(c)));
        }
        x + T::cat(&v, 1).apply(&self.0[4]) * 0.2
    }
}
pub struct Rrdb {
    first_layer: Conv2D,
    blocks: Vec<Vec<DenseBlock>>,
    trunk: Conv2D,
    upsample: [Conv2D; 2],
    hr: Conv2D,
    last_layer: Conv2D,
    k: i64,
}
impl Rrdb {
    pub fn new(p: Path, k: i64, n: usize) -> Self {
        Self::config(p, k, n, 64, 32)
    }
    pub fn config(p: Path, k: i64, n: usize, f: i64, g: i64) -> Self {
        Self {
            first_layer: conv(&p / "conv_first", if k == 2 { 12 } else { 3 }, f),
            blocks: (0..n)
                .map(|j| {
                    (1..=3)
                        .map(|i| DenseBlock::new(&p / "body" / j / format!("rdb{i}"), f, g))
                        .collect()
                })
                .collect(),
            trunk: conv(&p / "conv_body", f, f),
            upsample: [conv(&p / "conv_up1", f, f), conv(&p / "conv_up2", f, f)],
            hr: conv(&p / "conv_hr", f, f),
            last_layer: conv(&p / "conv_last", f, 3),
            k,
        }
    }
    pub fn forward(&self, x: &T) -> T {
        let base = if self.k == 2 {
            x.pixel_unshuffle(2)
        } else {
            x.shallow_clone()
        }
        .apply(&self.first_layer);
        let mut y = base.shallow_clone();
        for block in &self.blocks {
            let mut z = y.shallow_clone();
            for d in block {
                z = d.forward(&z);
            }
            y = &y + z * 0.2;
        }
        y = base + y.apply(&self.trunk);
        for c in &self.upsample {
            y = act(upscale(&y, 2).apply(c));
        }
        act(y.apply(&self.hr)).apply(&self.last_layer)
    }
}
pub struct Srvgg {
    layers: Vec<(Conv2D, T)>,
    output_layer: Conv2D,
}
impl Srvgg {
    pub fn new(p: Path, n: usize) -> Self {
        Self::compact(p, n, 64)
    }
    pub fn compact(p: Path, n: usize, width: i64) -> Self {
        let p = p / "body";
        Self {
            layers: (0..=n)
                .map(|i| {
                    (
                        conv(&p / (i * 2), if i == 0 { 3 } else { width }, width),
                        (&p / (i * 2 + 1)).var("weight", &[width], nn::Init::Const(0.25)),
                    )
                })
                .collect(),
            output_layer: conv(&p / (2 * n + 2), width, 48),
        }
    }
    pub fn forward(&self, x: &T) -> T {
        let mut y = x.shallow_clone();
        for (c, w) in &self.layers {
            y = y.apply(c).prelu(w);
        }
        y.apply(&self.output_layer).pixel_shuffle(4) + upscale(x, 4)
    }
}

fn normalize(x: T) -> T {
    &x / x.norm().clamp_min(1e-12)
}
struct SpectralConv {
    w: T,
    u: T,
    v: T,
    s: i64,
}
impl SpectralConv {
    fn new(p: Path, i: i64, o: i64, k: i64) -> Self {
        let w = p.var("weight_orig", &[o, i, k, k], uniform(i * k * k));
        let vector = |name, n| {
            p.add(
                name,
                normalize(T::randn([n], (Kind::Float, p.device()))),
                false,
            )
        };
        Self {
            w,
            u: vector("weight_u", o),
            v: vector("weight_v", i * k * k),
            s: if k == 4 { 2 } else { 1 },
        }
    }
    fn forward(&mut self, x: &T) -> T {
        let a = self.w.flatten(1, -1);
        let (u, v) = no_grad(|| {
            self.v.copy_(&normalize(a.tr().mv(&self.u)));
            self.u.copy_(&normalize(a.mv(&self.v)));
            (self.u.copy(), self.v.copy())
        });
        let w = &self.w / u.dot(&a.mv(&v)).clamp_min(1e-12);
        act(x.conv2d(&w, None::<&T>, self.s, 1, 1, 1))
    }
}
pub struct Discriminator {
    start: Conv2D,
    layers: Vec<SpectralConv>,
    end_layer: Conv2D,
    skip_connections: bool,
}
impl Discriminator {
    pub fn new(p: Path, f: i64, skip_connections: bool) -> Self {
        let channels = [1, 2, 4, 8, 4, 2, 1, 1, 1];
        Self {
            start: conv(&p / "conv0", 3, f),
            layers: (0..8)
                .map(|i| {
                    SpectralConv::new(
                        &p / format!("conv{}", i + 1),
                        f * channels[i],
                        f * channels[i + 1],
                        if i < 3 { 4 } else { 3 },
                    )
                })
                .collect(),
            end_layer: conv(&p / "conv9", f, 1),
            skip_connections,
        }
    }
    pub fn forward(&mut self, x: &T) -> T {
        let mut y = act(x.apply(&self.start));
        let mut stack = vec![];
        for c in &mut self.layers[..3] {
            stack.push(y.shallow_clone());
            y = c.forward(&y);
        }
        for c in &mut self.layers[3..6] {
            let previous_layer = stack.pop().unwrap();
            y = c.forward(&y.upsample_bilinear2d(&previous_layer.size()[2..], false, None, None));
            if self.skip_connections {
                y = &y + previous_layer;
            }
        }
        for c in &mut self.layers[6..] {
            y = c.forward(&y);
        }
        y.apply(&self.end_layer)
    }
}
pub struct Vgg(Vec<Vec<Conv2D>>);
impl Vgg {
    pub fn new(p: Path) -> Self {
        let mut i = 0;
        let mut input = 3;
        Self(
            [2, 2, 4, 4, 4]
                .into_iter()
                .zip([64, 128, 256, 512, 512])
                .map(|(n, output)| {
                    let group = (0..n)
                        .map(|_| {
                            let c = conv(&p / "features" / i, input, output);
                            i += 2;
                            input = output;
                            c
                        })
                        .collect();
                    i += 1;
                    group
                })
                .collect(),
        )
    }
    pub fn loss(&self, out: &T, gt: &T, weights: [f64; 5]) -> T {
        let color = |a: &[f32]| T::from_slice(a).view([1, 3, 1, 1]).to_device(out.device());
        let mut x =
            (T::cat(&[out, gt], 0) - color(&[0.485, 0.456, 0.406])) / color(&[0.229, 0.224, 0.225]);
        let mut loss = T::zeros([], (Kind::Float, out.device()));
        for (j, group) in self.0.iter().enumerate() {
            if j > 0 {
                x = x.max_pool2d_default(2);
            }
            for (i, c) in group.iter().enumerate() {
                x = x.apply(c);
                if i + 1 == group.len() {
                    let a = x.chunk(2, 0);
                    loss += (&a[0] - &a[1]).abs().mean(Kind::Float) * weights[j];
                }
                x = x.relu();
            }
        }
        loss
    }
}
