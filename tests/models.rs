use anyhow::{Result, ensure};
use std::path::Path;
#[test]
#[ignore = "Verificación completa con DirectML y los catorce modelos"]
fn bundled_models() -> Result<()> {
    let src = image::open("tests/sample.png")?;
    let mut total = 0;
    for f in std::fs::read_dir("tests/references")? {
        let p = f?.path();
        let n = p.file_stem().unwrap().to_string_lossy();
        let reference = image::open(&p)?.into_rgb8();
        for dir in ["models", "fp16"] {
            let model = Path::new(dir).join(format!("{n}.onnx"));
            let mut m =
                kgen::Engine::new(&model, if n.contains("x2") { 2. } else { 4. }, false, 0)?;
            let dst = m.enhance(&src, &p)?.into_rgb8();
            ensure!(
                reference.dimensions() == dst.dimensions(),
                "Dimensiones incorrectas en {n}"
            );
            let mut max = 0;
            let mut sum = 0u64;
            for (x, y) in reference.iter().zip(dst.iter()) {
                let e = x.abs_diff(*y);
                max = max.max(e);
                sum += e as u64;
            }
            let average = sum as f64 / dst.len() as f64;
            eprintln!("{dir}/{n} · máximo {max}, media {average:.6}");
            if dir == "models" {
                ensure!(max <= 1, "Desviación en {n}");
            } else {
                ensure!(max <= 24 && average < 0.7, "Desviación en {n}");
            }
            total += 1;
        }
    }
    assert_eq!(total, 14);
    Ok(())
}

#[test]
#[ignore = "Compara los perfiles nuevos en DirectML"]
fn updated_profiles() -> Result<()> {
    let path = Path::new("tests/sample.png");
    let src = image::open(path)?;
    for (name, scale) in [
        ("KGen-AnimeLite_x4", 4),
        ("KGen-AnimeRefined_x4", 4),
        ("KGen-Portrait_x4", 4),
        ("KGen-AnimeDetail_x4", 4),
        ("SPAN-JPEG_x4", 4),
        ("KGen-Photo_x4", 4),
        ("KGen-Fusion_x4", 4),
        ("Paragon-Nano_x2", 2),
    ] {
        let run = |dir: &str| -> Result<_> {
            let model = Path::new(dir).join(format!("{name}.onnx"));
            let out = kgen::Engine::new(&model, scale as f32, false, 0)?
                .enhance(&src, path)?
                .into_rgb8();
            assert_eq!(
                out.dimensions(),
                (src.width() * scale, src.height() * scale)
            );
            assert_ne!(out.iter().min(), out.iter().max());
            Ok(out)
        };
        let full = run("models")?;
        let half = run("fp16")?;
        let error = full
            .iter()
            .zip(half.iter())
            .map(|(x, y)| x.abs_diff(*y) as f64)
            .sum::<f64>()
            / full.len() as f64;
        eprintln!("{name} · error medio {error:.4}");
        assert!(error < 1.0);
    }
    Ok(())
}
