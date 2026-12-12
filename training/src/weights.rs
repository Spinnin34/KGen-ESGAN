use anyhow::{Context, Result, bail, ensure};
#[path = "../../src/tensors.rs"]
mod tensors;
use repugnant_pickle::{Value as V, evaluate, parse_ops};
use std::{collections::HashMap, fs, io::Read, path::Path};
use tch::{Kind, Tensor as T, nn::VarStore, no_grad};
use tensors::ranges;

fn find_value<'a, 'b>(v: &'a V<'b>, name: &str) -> Option<&'a V<'b>> {
    match v {
        V::Build(x, _) => find_value(x, name),
        V::Global(_, s) | V::Seq(_, s) => {
            if let [V::String(k), x] = s.as_slice()
                && *k == name
            {
                return Some(x);
            }
            s.iter().find_map(|x| find_value(x, name))
        }
        _ => None,
    }
}
fn pairs<'a, 'b>(v: &'a V<'b>, m: &mut HashMap<String, &'a V<'b>>) {
    match v {
        V::Build(x, _) => pairs(x, m),
        V::Global(_, s) | V::Seq(_, s) => {
            if let [V::String(k), x] = s.as_slice() {
                m.insert(k.trim_start_matches("module.").to_owned(), x);
            } else {
                for x in s {
                    pairs(x, m);
                }
            }
        }
        _ => (),
    }
}
fn pth(vs: &VarStore, path: &Path, key: &str) -> Result<()> {
    let mut zip = zip::ZipArchive::new(fs::File::open(path)?)?;
    let f = zip
        .file_names()
        .find(|f| f.ends_with("/data.pkl"))
        .context("Falta data.pkl")?
        .to_owned();
    let prefix = f.trim_end_matches("data.pkl");
    let mut bytes = vec![];
    zip.by_name(&f)?.take(32 << 20).read_to_end(&mut bytes)?;
    let (_, ops) = parse_ops::<nom::error::VerboseError<&[u8]>>(&bytes)
        .map_err(|_| anyhow::anyhow!("Formato pickle incompatible"))?;
    let (val, _) = evaluate(&ops, true)?;
    let root = val.first().context("PTH vacío")?;
    let v = find_value(root, key)
        .or_else(|| {
            if key == "auto" {
                find_value(root, "params_ema")
                    .or_else(|| find_value(root, "params"))
                    .or(Some(root))
            } else {
                None
            }
        })
        .context("No se encontró la clave de pesos")?;
    let mut m = HashMap::new();
    pairs(v, &mut m);
    for (name, mut t) in vs.variables() {
        let Some(V::Global(_, args)) = m.get(&name) else {
            bail!("No se encontró {name} en PTH ({} claves)", m.len())
        };
        let [V::Seq(_, seq)] = args.as_slice() else {
            bail!("Tensor incorrecto")
        };
        let [
            V::PersId(id),
            V::Int(0),
            V::Seq(_, shape),
            V::Seq(_, stride),
            ..,
        ] = seq.as_slice()
        else {
            bail!("Se esperan pesos contiguos")
        };
        let V::Seq(_, info) = id.as_ref() else {
            bail!("Almacenamiento incorrecto")
        };
        let [_, kind_id, V::String(key), ..] = info.as_slice() else {
            bail!("Falta el identificador de almacenamiento")
        };
        let storage = format!("{kind_id:?}");
        let dtype = if storage.contains("FloatStorage") {
            Kind::Float
        } else if storage.contains("HalfStorage") {
            Kind::Half
        } else {
            bail!("Se necesitan pesos FP32 o FP16")
        };
        let dims = |s: &[V]| {
            s.iter()
                .map(|d| if let V::Int(n) = d { *n } else { -1 })
                .collect::<Vec<_>>()
        };
        ensure!(
            dims(shape) == t.size() && dims(stride) == t.stride(),
            "Forma o paso no compatible en {name}"
        );
        let mut data = vec![0; t.numel() * dtype.elt_size_in_bytes()];
        zip.by_name(&format!("{prefix}data/{key}"))?
            .read_exact(&mut data)?;
        t.copy_(&T::f_from_data_size(&data, &t.size(), dtype)?.to_kind(Kind::Float));
    }
    Ok(())
}
pub fn load_weights(vs: &mut VarStore, path: &Path, key: &str) -> Result<()> {
    no_grad(|| -> Result<()> {
        match path.extension().and_then(|v| v.to_str()) {
            Some("pth") => pth(vs, path, key),
            Some("onnx") => {
                let b = fs::read(path)?;
                let mut map = ranges(&b)?;
                for (name, mut t) in vs.variables() {
                    let r = map
                        .remove(&name)
                        .with_context(|| format!("No existe {name}"))?;
                    ensure!(r.len() == t.numel() * 4, "Forma incorrecta en {name}");
                    t.copy_(&T::f_from_data_size(&b[r], &t.size(), Kind::Float)?);
                }
                Ok(())
            }
            _ => {
                vs.load(path)?;
                vs.float();
                Ok(())
            }
        }
    })
}
