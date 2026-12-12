use std::process::Command;

#[test]
fn profiles_and_overrides() -> anyhow::Result<()> {
    let exe = env!("CARGO_BIN_EXE_kgen");
    let list = Command::new(exe).arg("models").output()?;
    assert!(list.status.success());
    let catalog: serde_json::Value = serde_json::from_slice(&list.stdout)?;
    for model in catalog["models"].as_array().unwrap() {
        let id = model["id"].as_str().unwrap();
        for dir in ["models", "fp16"] {
            assert!(
                std::path::Path::new(dir)
                    .join(format!("{id}.onnx"))
                    .is_file()
            );
        }
    }
    let dir = tempfile::tempdir()?;
    for (profile, scale, expected) in [
        ("portrait", None, 4),
        ("anime", Some("3"), 3),
        ("portrait", Some("8"), 8),
        ("double", None, 2),
    ] {
        let dest = dir.path().join(format!("{expected}.png"));
        let mut cmd = Command::new(exe);
        cmd.args([
            "--cpu",
            "--config",
            &format!("profiles/{profile}.json"),
            "-i",
            "tests/sample.png",
            "-o",
        ])
        .arg(&dest);
        if let Some(k) = scale {
            cmd.args(["-s", k]);
        }
        assert!(cmd.status()?.success());
        assert_eq!(
            image::image_dimensions(dest)?,
            (128 * expected, 96 * expected)
        );
    }
    Ok(())
}
