use anyhow::Result;
use image::{ColorType, DynamicImage, GenericImageView};
use std::process::Command;

#[test]
fn formats_and_edges() -> Result<()> {
    let dir = tempfile::tempdir()?;
    for (idx, src) in [
        DynamicImage::new_luma8(9, 7),
        DynamicImage::new_rgb8(9, 7),
        DynamicImage::new_rgba8(9, 7),
        DynamicImage::new_rgba16(9, 7),
    ]
    .into_iter()
    .enumerate()
    {
        let input = dir.path().join(format!("input{idx}.png"));
        let output = dir.path().join(format!("output{idx}.png"));
        src.save(&input)?;
        let status = Command::new(env!("CARGO_BIN_EXE_kgen"))
            .args([
                "--cpu",
                "-n",
                "RealESRGAN_x2plus",
                "--padding",
                "2",
                "-s",
                "3",
                "-t",
                "6",
                "--alpha",
                if idx == 2 { "bicubic" } else { "realesrgan" },
                "-i",
            ])
            .arg(input)
            .arg("-o")
            .arg(&output)
            .status()?;
        assert!(status.success());
        let dst = image::open(output)?;
        assert_eq!(dst.dimensions(), (27, 21));
        assert_eq!(dst.color(), src.color());
        if idx == 3 {
            assert_eq!(dst.color(), ColorType::Rgba16);
        }
    }
    Ok(())
}

#[test]
fn library_and_blend() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let src = image::open("tests/sample.png")?;
    let mut m = kgen::Engine::new(
        std::path::Path::new("models/realesr-general-wdn-x4v3.onnx"),
        4.,
        true,
        0,
    )?;
    let out = temp.path().join("blend.png");
    let expected = m.enhance(&src, &out)?;
    assert!(
        Command::new(env!("CARGO_BIN_EXE_kgen"))
            .args(["--cpu", "-i", "tests/sample.png", "-d", "0", "-o"])
            .arg(&out)
            .status()?
            .success()
    );
    assert_eq!(image::open(out)?.as_bytes(), expected.as_bytes());
    Ok(())
}
