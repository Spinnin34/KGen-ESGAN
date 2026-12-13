"""Score precomputed x4 anime outputs against the held-out HR images."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
from skimage.metrics import structural_similarity


MODELS = (
    "RealESRGAN_x4plus_anime_6B",
    "RealESRGAN_x4plus",
    "realesr-animevideov3",
    "KGen-AnimeLite_x4",
    "KGen-AnimeRefined_x4",
    "KGen-AnimeDetail_x4",
    "KGen-Photo_x4",
)


def as_lpips_tensor(image: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().unsqueeze(0) / 127.5 - 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated-root", required=True, type=Path)
    parser.add_argument("--dataset-root", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "anime")
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parents[1] / "benchmarks")
    args = parser.parse_args()

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    metric = lpips.LPIPS(net="alex", verbose=False).eval()
    inputs = sorted(args.dataset_root.glob("test_*_lr.png"))
    if len(inputs) != 100:
        raise SystemExit(f"Expected 100 held-out test inputs; found {len(inputs)}")

    args.output_root.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_root / "anime-baseline-raw.csv"
    rows: list[dict[str, object]] = []
    with torch.inference_mode():
        for model in MODELS:
            folder = args.generated_root / model
            files = sorted(folder.glob("test_*_lr.png"))
            if len(files) != len(inputs):
                raise SystemExit(f"{model}: expected 100 outputs; found {len(files)} in {folder}")
            for output_path in files:
                name = output_path.name
                reference_path = args.dataset_root / name.replace("_lr.png", "_hr.png")
                reference = cv2.imread(str(reference_path), cv2.IMREAD_COLOR)
                output = cv2.imread(str(output_path), cv2.IMREAD_COLOR)
                if reference is None or output is None or reference.shape != output.shape:
                    raise SystemExit(f"Missing or mis-sized pair for {model}/{name}")
                ref_y = cv2.cvtColor(reference, cv2.COLOR_BGR2YCrCb)[:, :, 0]
                out_y = cv2.cvtColor(output, cv2.COLOR_BGR2YCrCb)[:, :, 0]
                edges = cv2.Canny(ref_y, 60, 120) > 0
                edge_mae = float(cv2.absdiff(ref_y, out_y)[edges].mean()) if edges.any() else float("nan")
                rows.append({
                    "model": model,
                    "image": name,
                    "degradation": "jpeg75" if int(name.split("_")[1]) % 2 else "resize-only",
                    "psnr": float(cv2.PSNR(reference, output)),
                    "ssim": float(structural_similarity(ref_y, out_y, data_range=255, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)),
                    "lpips": float(metric(as_lpips_tensor(reference), as_lpips_tensor(output)).item()),
                    "edge_mae": edge_mae,
                })

    columns = ["model", "image", "degradation", "psnr", "ssim", "lpips", "edge_mae"]
    with raw_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    summary_path = args.output_root / "anime-baseline-summary.csv"
    summary_columns = ["model", "subset", "count", "psnr_mean", "ssim_mean", "lpips_mean", "edge_mae_mean"]
    summary: list[dict[str, object]] = []
    for model in MODELS:
        model_rows = [row for row in rows if row["model"] == model]
        for subset, selected in (
            ("all", model_rows),
            ("resize-only", [row for row in model_rows if row["degradation"] == "resize-only"]),
            ("jpeg75", [row for row in model_rows if row["degradation"] == "jpeg75"]),
        ):
            summary.append({
                "model": model,
                "subset": subset,
                "count": len(selected),
                "psnr_mean": float(np.mean([row["psnr"] for row in selected])),
                "ssim_mean": float(np.mean([row["ssim"] for row in selected])),
                "lpips_mean": float(np.mean([row["lpips"] for row in selected])),
                "edge_mae_mean": float(np.nanmean([row["edge_mae"] for row in selected])),
            })
    with summary_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_columns)
        writer.writeheader()
        writer.writerows(summary)
    for row in summary:
        if row["subset"] == "all":
            print(
                f"{row['model']:32} n={row['count']:3} "
                f"PSNR={row['psnr_mean']:.3f} SSIM={row['ssim_mean']:.4f} "
                f"LPIPS={row['lpips_mean']:.4f} edgeMAE={row['edge_mae_mean']:.3f}"
            )
    print(f"Saved {raw_path} and {summary_path}")


if __name__ == "__main__":
    main()
