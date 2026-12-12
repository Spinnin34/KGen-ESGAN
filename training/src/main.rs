#[path = "../../src/cli.rs"]
mod cli;
mod networks;
mod onnx;
mod train;
mod weights;
use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand};
use networks::*;
use std::path::{Path, PathBuf};
use tch::{Device, Kind, Tensor as T, nn::VarStore, no_grad};
#[derive(Parser)]
#[command(about = "Entrenamiento y conversión de Real-ESRGAN")]
struct Args {
    #[arg(long, default_value_t = 4, global = true)]
    threads: i32,
    #[arg(long, global = true)]
    models: Option<PathBuf>,
    #[command(subcommand)]
    task: Task,
}
#[derive(Subcommand)]
enum Task {
    /// Entrenar o ajustar RealESRNet y Real-ESRGAN
    Fit(Box<train::Plan>),
    /// Importar pesos PTH, ONNX o safetensors y exportar a ONNX
    Convert {
        input: PathBuf,
        output: PathBuf,
        #[arg(short = 'n', long, default_value = "RealESRGAN_x4plus")]
        model: String,
        #[arg(long, default_value = "auto")]
        key: String,
        /// Convertir convoluciones y activaciones a media precisión
        #[arg(long)]
        fp16: bool,
    },
}
enum Generator {
    R(Box<Rrdb>),
    S(Srvgg),
}
impl Generator {
    fn new(v: &VarStore, n: &str) -> Result<Self> {
        Ok(match n {
            "RealESRGAN_x4plus" | "RealESRNet_x4plus" => {
                Self::R(Box::new(Rrdb::new(v.root(), 4, 23)))
            }
            "RealESRGAN_x2plus" => Self::R(Box::new(Rrdb::new(v.root(), 2, 23))),
            "RealESRGAN_x4plus_anime_6B" => Self::R(Box::new(Rrdb::new(v.root(), 4, 6))),
            "realesr-general-x4v3" | "realesr-general-wdn-x4v3" => {
                Self::S(Srvgg::new(v.root(), 32))
            }
            "KGen-AnimeLite_x4" => Self::S(Srvgg::compact(v.root(), 4, 32)),
            "realesr-animevideov3" | "KGen-Photo_x4" => Self::S(Srvgg::new(v.root(), 16)),
            _ => bail!("Modelo desconocido {n}"),
        })
    }
    fn forward(&self, x: &T) -> T {
        match self {
            Self::R(r) => r.forward(x),
            Self::S(s) => s.forward(x),
        }
    }
}
fn main() -> Result<()> {
    let a = cli::parse::<Args>(std::env::args_os());
    ensure!(a.threads > 0, "Hilos inválidos");
    tch::set_num_threads(a.threads);
    let dir = a
        .models
        .or_else(|| {
            std::env::current_exe()
                .ok()?
                .ancestors()
                .skip(1)
                .map(|p| p.join("models"))
                .find(|p| p.is_dir())
        })
        .context("Indica --models")?;
    match a.task {
        Task::Fit(plan) => train::execute(*plan, &dir)?,
        Task::Convert {
            input,
            output,
            model,
            key,
            fp16,
        } => {
            let mut vs = VarStore::new(Device::Cpu);
            let _g = Generator::new(&vs, &model)?;
            weights::load_weights(&mut vs, &input, &key)?;
            onnx::export(&vs, &model, &output, fp16)?;
        }
    }
    Ok(())
}
mod dataset;
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unet_and_gradients() {
        tch::set_num_threads(2);
        let vs = VarStore::new(Device::Cpu);
        let mut d = Discriminator::new(vs.root(), 4, true);
        let x = T::rand([1, 3, 32, 32], (Kind::Float, Device::Cpu)).set_requires_grad(true);
        let y = d.forward(&x);
        assert_eq!(y.size(), [1, 1, 32, 32]);
        y.mean(Kind::Float).backward();
        assert!(x.grad().abs().max().double_value(&[]) > 0.);
    }
    #[test]
    fn matches_pytorch() -> Result<()> {
        tch::set_num_threads(4);
        let im = image::open("../tests/sample.png")?.into_rgb32f();
        let x = T::from_slice(im.as_raw())
            .view([1, 96, 128, 3])
            .permute([0, 3, 1, 2]);
        let mut vs = VarStore::new(Device::Cpu);
        let network = Generator::new(&vs, "realesr-general-x4v3")?;
        weights::load_weights(
            &mut vs,
            Path::new("../models/realesr-general-x4v3.onnx"),
            "auto",
        )?;
        let y = no_grad(|| network.forward(&x))
            .clamp(0., 1.)
            .permute([0, 2, 3, 1]);
        let gt = image::open("../tests/reference.png")?.into_rgb32f();
        let delta = ((y - T::from_slice(gt.as_raw()).view([1, 384, 512, 3])) * 255.)
            .abs()
            .max()
            .double_value(&[]);
        assert!(delta <= 1., "Error máximo {delta}");
        Ok(())
    }
}
