use std::{path::Path, process::Command};
#[test]
fn parity_and_tiles() {
    let dir = Path::new("target").join(format!("test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let expected = image::open("tests/reference.png").unwrap().into_rgb8();
    for size in ["0", "64"] {
        let out = dir.join(format!("{size}.png"));
        assert!(
            Command::new(env!("CARGO_BIN_EXE_kgen"))
                .args([
                    "--cpu",
                    "-n",
                    "realesr-general-x4v3",
                    "-i",
                    "tests/sample.png",
                    "-t",
                    size,
                    "--margin",
                    "34",
                    "-o"
                ])
                .arg(&out)
                .status()
                .unwrap()
                .success()
        );
        let result = image::open(&out).unwrap().into_rgb8();
        assert_eq!(expected.dimensions(), result.dimensions());
        assert!(
            expected
                .iter()
                .zip(result.iter())
                .all(|(a, b)| a.abs_diff(*b) <= 1)
        );
        std::fs::remove_file(out).unwrap();
    }
}
