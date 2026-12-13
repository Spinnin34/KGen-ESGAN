use super::*;
use rand::{SeedableRng, rngs::StdRng};
use serde_yaml::Value as Y;
use std::{collections::HashMap, fs};

#[derive(clap::Args)]
pub struct Plan {
    /// Archivo YAML de opciones
    pub config: PathBuf,
    /// Carpeta nueva para las instantáneas
    pub output: PathBuf,
    /// Lista de rutas de entrenamiento
    #[arg(long)]
    list: Option<PathBuf>,
    /// Raíz de imágenes originales
    #[arg(long)]
    gt: Option<PathBuf>,
    /// Raíz de imágenes de baja resolución para entrenamiento emparejado
    #[arg(long)]
    lq: Option<PathBuf>,
    /// Lista de validación con rutas absolutas o relativas a las raíces GT y LQ
    #[arg(long)]
    validate: Option<PathBuf>,
    /// Número total de iteraciones, incluidas las ya guardadas
    #[arg(long)]
    steps: Option<usize>,
    #[arg(long)]
    size: Option<i64>,
    #[arg(long)]
    batch: Option<usize>,
    #[arg(long)]
    queue: Option<usize>,
    #[arg(long)]
    save: Option<usize>,
    /// Nombre de la arquitectura incluida
    #[arg(short = 'n', long)]
    model: Option<String>,
    /// Pesos iniciales del generador
    #[arg(long)]
    initial: Option<PathBuf>,
    /// Pesos iniciales del discriminador
    #[arg(long)]
    discriminator: Option<PathBuf>,
    /// Inicializar las redes sin pesos previos
    #[arg(long,conflicts_with_all=["initial","discriminator","resume"])]
    from_scratch: bool,
    /// Carpeta de una instantánea completa
    #[arg(long,conflicts_with_all=["initial","discriminator"])]
    resume: Option<PathBuf>,
    #[arg(long)]
    vgg: Option<PathBuf>,
}

struct Adam {
    vars: Vec<(String, T, T, T)>,
    b1: f64,
    b2: f64,
    lr: f64,
    step: usize,
    wd: f64,
}
impl Adam {
    fn new(v: &VarStore, c: &Y) -> Result<Self> {
        let vars = v
            .variables()
            .into_iter()
            .filter(|(_, t)| t.requires_grad())
            .map(|(n, x)| {
                let m = x.zeros_like();
                let z = x.zeros_like();
                (n, x, m, z)
            })
            .collect();
        ensure!(c["type"] == "Adam", "Se requiere Adam");
        Ok(Self {
            vars,
            b1: c["betas"][0].as_f64().context("beta1")?,
            b2: c["betas"][1].as_f64().context("beta2")?,
            lr: c["lr"].as_f64().context("lr")?,
            step: 0,
            wd: c["weight_decay"].as_f64().unwrap_or(0.),
        })
    }
    fn update(&mut self, loss: &T, factor: f64) -> Result<()> {
        ensure!(loss.double_value(&[]).is_finite(), "Pérdida no finita");
        for (_, x, _, _) in &mut self.vars {
            x.zero_grad();
        }
        loss.backward();
        self.step += 1;
        let lr = self.lr * factor / (1. - self.b1.powf(self.step as f64));
        let corr = (1. - self.b2.powf(self.step as f64)).sqrt();
        no_grad(|| {
            for (_, x, m, v) in &mut self.vars {
                let mut g = x.grad();
                if self.wd != 0. {
                    g += &*x * self.wd;
                }
                *m = &*m * self.b1 + &g * (1. - self.b1);
                *v = &*v * self.b2 + g.square() * (1. - self.b2);
                let _ = x.g_sub_(&(&*m * lr / (v.sqrt() / corr + 1e-8)));
            }
        });
        Ok(())
    }
    fn save(&self, path: PathBuf) -> Result<()> {
        let mut t = vec![("step".to_owned(), T::from(self.step as i64))];
        for (n, _, m, v) in &self.vars {
            t.push((format!("m.{n}"), m.shallow_clone()));
            t.push((format!("v.{n}"), v.shallow_clone()));
        }
        Ok(T::write_safetensors(&t, path)?)
    }
    fn restore(&mut self, path: PathBuf) -> Result<()> {
        let mut map: HashMap<_, _> = T::read_safetensors(path)?.into_iter().collect();
        self.step = map.remove("step").context("Falta paso")?.int64_value(&[]) as usize;
        for (n, x, m, v) in &mut self.vars {
            *m = map
                .remove(&format!("m.{n}"))
                .context("Falta primer momento")?;
            *v = map
                .remove(&format!("v.{n}"))
                .context("Falta segundo momento")?;
            ensure!(
                m.size() == x.size() && v.size() == x.size(),
                "Estado de Adam incompatible"
            );
        }
        Ok(())
    }
}
fn path_value(y: &Y) -> Option<PathBuf> {
    y.as_str().map(PathBuf::from)
}
fn number(y: &Y, def: usize) -> usize {
    y.as_f64().map(|n| n as usize).unwrap_or(def)
}
fn previous(path: Option<PathBuf>, dir: &Path) -> Result<Option<PathBuf>> {
    let Some(p) = path else { return Ok(None) };
    if p.is_file() {
        return Ok(Some(p));
    }
    let f = dir
        .join(p.file_name().context("Ruta inválida")?)
        .with_extension("onnx");
    ensure!(
        f.is_file(),
        "No se encontró {}. Indica pesos iniciales o usa --from-scratch",
        p.display()
    );
    Ok(Some(f))
}
fn logit(x: T, real: bool) -> T {
    if real { -x } else { x }.softplus().mean(Kind::Float)
}
fn gradient_l1(prediction: &T, target: &T) -> T {
    let shape = prediction.size();
    let height = shape[2];
    let width = shape[3];
    let prediction_x = prediction.narrow(3, 1, width - 1) - prediction.narrow(3, 0, width - 1);
    let target_x = target.narrow(3, 1, width - 1) - target.narrow(3, 0, width - 1);
    let prediction_y = prediction.narrow(2, 1, height - 1) - prediction.narrow(2, 0, height - 1);
    let target_y = target.narrow(2, 1, height - 1) - target.narrow(2, 0, height - 1);
    (prediction_x - target_x).abs().mean(Kind::Float)
        + (prediction_y - target_y).abs().mean(Kind::Float)
}
pub fn execute(a: Plan, dir: &Path) -> Result<()> {
    let yaml = fs::read_to_string(&a.config)?;
    let p: Y = serde_yaml::from_str(&yaml)?;
    let d = &p["datasets"]["train"];
    let t = &p["train"];
    let gan = p["model_type"] == "RealESRGANModel";
    ensure!(
        gan || p["model_type"] == "RealESRNetModel",
        "Tipo de entrenamiento desconocido"
    );
    let k = p["scale"].as_i64().context("Falta scale")?;
    let n = a
        .size
        .or_else(|| p["gt_size"].as_i64())
        .or_else(|| d["gt_size"].as_i64())
        .context("Falta gt_size")?;
    let b = a.batch.unwrap_or(number(&d["batch_size_per_gpu"], 1));
    let cap = a.queue.unwrap_or(number(&p["queue_size"], 0));
    let total = a.steps.unwrap_or(number(&t["total_iter"], 0));
    let interval = a
        .save
        .unwrap_or(number(&p["logger"]["save_checkpoint_freq"], 5000));
    let frequency = number(&t["net_d_iters"], 1);
    let init = number(&t["net_d_init_iters"], 0);
    let edge_weight = t["edge_opt"]["loss_weight"].as_f64().unwrap_or(0.);
    ensure!(
        edge_weight.is_finite() && edge_weight >= 0.,
        "Edge loss weight must be non-negative"
    );
    ensure!(
        matches!(k, 2 | 4)
            && n >= 32
            && n % 8 == 0
            && b > 0
            && cap.is_multiple_of(b)
            && interval > 0
            && frequency > 0,
        "Usa escala 2/4, recorte múltiplo de 8 desde 32 y cola múltiplo del lote"
    );
    let selected = a
        .model
        .or_else(|| p["network_g"]["profile"].as_str().map(str::to_owned));
    let config_rrdb = selected.is_none();
    let blocks = number(&p["network_g"]["num_block"], 23);
    let feat = p["network_g"]["num_feat"].as_i64().unwrap_or(64);
    let growth = p["network_g"]["num_grow_ch"].as_i64().unwrap_or(32);
    ensure!(
        blocks > 0 && feat > 0 && growth > 0,
        "Parámetros de RRDBNet no válidos"
    );
    let model = selected.unwrap_or_else(|| format!("RealESRGAN_x{k}plus"));
    ensure!(
        (k == 2) == model.contains("x2"),
        "Escala incompatible con el generador"
    );

    let lq = a.lq.clone().or_else(|| path_value(&d["dataroot_lq"]));
    ensure!(
        lq.is_some() || p["high_order_degradation"].as_bool() != Some(false),
        "Falta la raíz de baja resolución"
    );
    let gt_root =
        a.gt.or_else(|| path_value(&d["dataroot_gt"]))
            .context("Falta raíz GT")?;
    let list = if a.list.is_some() {
        a.list
    } else if a.lq.is_some() {
        None
    } else {
        path_value(&d["meta_info"])
    };
    let mut dataset = dataset::Dataset::new(
        list.as_deref(),
        &gt_root,
        lq.as_deref(),
        cap,
        d["filename_tmpl"].as_str().unwrap_or("{}"),
    )?;
    let val = &p["datasets"]["val"];
    let validation = if let Some(meta) = a.validate {
        Some(dataset::Dataset::new(
            Some(&meta),
            &gt_root,
            Some(lq.as_deref().unwrap_or(&gt_root)),
            0,
            "{}",
        )?)
    } else if let (Some(x), Some(y)) = (
        path_value(&val["dataroot_gt"]),
        path_value(&val["dataroot_lq"]),
    ) {
        Some(dataset::Dataset::new(
            path_value(&val["meta_info"]).as_deref(),
            &x,
            Some(&y),
            0,
            val["filename_tmpl"].as_str().unwrap_or("{}"),
        )?)
    } else {
        None
    };
    let seed = p["manual_seed"].as_i64().unwrap_or(0);
    tch::manual_seed(seed);
    let cpu = Device::Cpu;
    let mut vg = VarStore::new(cpu);
    let create_network = |v: &VarStore| {
        if config_rrdb {
            Ok(Generator::R(Box::new(Rrdb::config(
                v.root(),
                k,
                blocks,
                feat,
                growth,
            ))))
        } else {
            Generator::new(v, &model)
        }
    };
    let g = create_network(&vg)?;
    let mut ve = VarStore::new(cpu);
    let ema = create_network(&ve)?;
    let mut vd = VarStore::new(cpu);
    let mut disc = gan.then(|| {
        Discriminator::new(
            vd.root(),
            p["network_d"]["num_feat"].as_i64().unwrap_or(64),
            p["network_d"]["skip_connection"].as_bool().unwrap_or(true),
        )
    });
    let mut vv = VarStore::new(cpu);
    let perc = &t["perceptual_opt"];
    let vgg = if perc["perceptual_weight"].as_f64().unwrap_or(0.) > 0. {
        let network = Vgg::new(vv.root());
        vv.load(
            a.vgg
                .unwrap_or_else(|| dir.parent().unwrap().join("training/vgg19.safetensors")),
        )?;
        vv.freeze();
        Some(network)
    } else {
        None
    };
    let layers = ["conv1_2", "conv2_2", "conv3_4", "conv4_4", "conv5_4"]
        .map(|s| perc["layer_weights"][s].as_f64().unwrap_or(0.));
    let mut ag = Adam::new(&vg, &t["optim_g"])?;
    let mut ad = if gan {
        Some(Adam::new(&vd, &t["optim_d"])?)
    } else {
        None
    };
    let mut start = 0;
    if let Some(check) = a.resume {
        start = fs::read_to_string(check.join("step.txt"))?.trim().parse()?;
        vg.load(check.join("generator.safetensors"))?;
        ve.load(check.join("ema.safetensors"))?;
        ag.restore(check.join("adam_g.safetensors"))?;
        if let Some(o) = &mut ad {
            vd.load(check.join("discriminator.safetensors"))?;
            o.restore(check.join("adam_d.safetensors"))?;
        }
    } else {
        if !a.from_scratch {
            if let Some(f) = previous(
                a.initial
                    .or_else(|| path_value(&p["path"]["pretrain_network_g"])),
                dir,
            )? {
                if k == 2
                    && p["path"]["strict_load_g"].as_bool() == Some(false)
                    && f.file_stem().unwrap().to_string_lossy().contains("x4")
                {
                    let mut source_path = VarStore::new(cpu);
                    let _network = Rrdb::new(source_path.root(), 4, 23);
                    weights::load_weights(&mut source_path, &f, "auto")?;
                    no_grad(|| {
                        let vars = source_path.variables();
                        for (name, mut dst) in vg.variables() {
                            let src = &vars[&name];
                            if src.size() == dst.size() {
                                dst.copy_(src);
                            }
                        }
                    });
                } else {
                    weights::load_weights(&mut vg, &f, "auto")?;
                }
            }
            if gan
                && let Some(f) = previous(
                    a.discriminator
                        .or_else(|| path_value(&p["path"]["pretrain_network_d"])),
                    dir,
                )?
            {
                weights::load_weights(&mut vd, &f, "auto")?;
            }
        }
        ve.copy(&vg)?;
    }
    let detail_gain = t["detail_gain"].as_f64().unwrap_or(0.);
    ensure!((0.0..=1.0).contains(&detail_gain), "Realce fuera de rango");
    let decay = t["ema_decay"].as_f64().unwrap_or(0.);
    ensure!(
        total > start && !a.output.exists(),
        "Comprueba el total de pasos y usa una carpeta de salida nueva"
    );
    fs::create_dir_all(&a.output)?;
    fs::write(a.output.join("configs.yml"), yaml)?;
    let mut rng = StdRng::seed_from_u64((seed as u64).wrapping_add(start as u64));
    let mut log = fs::File::create_new(a.output.join("losses.csv"))?;
    use std::io::Write;
    writeln!(
        log,
        "step,l_g_pix,l_g_percep,l_g_gan,discriminator,l_g_edge,l_d_real,out_d_real,l_d_fake,out_d_fake"
    )?;
    for i in start + 1..=total {
        let (lq, gt) = dataset.batch(&mut rng, &p, n, b)?;
        let gt = if detail_gain > 0. {
            let smooth = gt.avg_pool2d([5, 5], [1, 1], [2, 2], false, false, None);
            (&gt + (&gt - smooth) * detail_gain).clamp(0., 1.)
        } else {
            gt
        };
        let use_usm_target = ["l1_gt_usm", "percep_gt_usm", "gan_gt_usm"]
            .iter()
            .any(|name| p[*name].as_bool() == Some(true));
        let sharp = if use_usm_target {
            dataset::sharpen(&gt)
        } else {
            gt.shallow_clone()
        };
        let target = |name: &str| {
            if p[name].as_bool() == Some(true) {
                &sharp
            } else {
                &gt
            }
        };
        let sched = &t["scheduler"];
        let hits = sched["milestones"].as_sequence().map_or(0, |s| {
            s.iter().filter(|x| number(x, usize::MAX) <= i).count()
        });
        let factor = sched["gamma"].as_f64().unwrap_or(1.).powi(hits as i32);
        let should_update = !gan || (i % frequency == 0 && i > init);
        let y = if should_update {
            g.forward(&lq)
        } else {
            no_grad(|| g.forward(&lq))
        };
        let mut values = [0.; 5];
        let mut statistics = [0.; 4];
        if should_update {
            vd.freeze();
            let mut loss = (&y - target("l1_gt_usm")).abs().mean(Kind::Float)
                * t["pixel_opt"]["loss_weight"].as_f64().unwrap_or(1.);
            values[0] = loss.double_value(&[]);
            if edge_weight > 0. {
                let edge = gradient_l1(&y, target("l1_gt_usm")) * edge_weight;
                values[4] = edge.double_value(&[]);
                loss += edge;
            }
            if let Some(v) = &vgg {
                let z = v.loss(&y, target("percep_gt_usm"), layers)
                    * perc["perceptual_weight"].as_f64().unwrap();
                values[1] = z.double_value(&[]);
                loss += z;
            }
            if let Some(d) = &mut disc {
                let z = logit(d.forward(&y), true)
                    * t["gan_opt"]["loss_weight"].as_f64().unwrap_or(0.1);
                values[2] = z.double_value(&[]);
                loss += z;
            }
            ag.update(&loss, factor)?;
        }
        if let (Some(d), Some(o)) = (&mut disc, &mut ad) {
            vd.unfreeze();
            let real = d.forward(target("gan_gt_usm"));
            let fake = d.forward(&y.detach());
            statistics[1] = real.mean(Kind::Float).double_value(&[]);
            statistics[3] = fake.mean(Kind::Float).double_value(&[]);
            let lr = logit(real, true);
            let lf = logit(fake, false);
            statistics[0] = lr.double_value(&[]);
            statistics[2] = lf.double_value(&[]);
            let loss = lr + lf;
            values[3] = loss.double_value(&[]);
            o.update(&loss, factor)?;
        }
        no_grad(|| {
            let vars = vg.variables();
            for (name, mut e) in ve.variables() {
                e.copy_(&(&e * decay + &vars[&name] * (1. - decay)));
            }
        });
        let [l, per, adv, dis, edge] = values;
        let [cr, sr, cf, sf] = statistics;
        writeln!(log, "{i},{l},{per},{adv},{dis},{edge},{cr},{sr},{cf},{sf}")?;
        if i == start + 1 || i == total || i % number(&p["logger"]["print_freq"], 100).max(1) == 0 {
            eprintln!(
                "{i}/{total} · L1 {l:.5} · VGG {per:.5} · GAN {adv:.5} · Edge {edge:.5} · D {dis:.5}"
            );
        }
        if let Some(val) = &validation
            && (i == total || i.is_multiple_of(number(&p["val"]["val_freq"], interval).max(1)))
        {
            let dest = a.output.join(format!("validation-{i}"));
            let psnr = val.validate(&ema, k, &dest)?;
            fs::write(dest.join("psnr.txt"), format!("{psnr:.5} dB"))?;
            eprintln!("PSNR de validación {psnr:.3} dB");
        }
        if i % interval == 0 || i == total {
            let folder = a.output.join(format!("step-{i}"));
            fs::create_dir(&folder)?;
            vg.save(folder.join("generator.safetensors"))?;
            ve.save(folder.join("ema.safetensors"))?;
            ag.save(folder.join("adam_g.safetensors"))?;
            if let Some(o) = &ad {
                vd.save(folder.join("discriminator.safetensors"))?;
                o.save(folder.join("adam_d.safetensors"))?;
            }
            let destination = folder.join(format!("KGen_x{k}.onnx"));
            if config_rrdb {
                onnx::rrdb(&ve, k, blocks, &destination, false)?;
            } else {
                onnx::export(&ve, &model, &destination, false)?;
            }
            fs::write(folder.join("step.txt"), i.to_string())?;
        }
    }
    Ok(())
}
