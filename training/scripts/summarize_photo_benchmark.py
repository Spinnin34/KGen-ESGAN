"""Summarize existing per-image photo benchmark results and DirectML timings."""

from __future__ import annotations

import argparse
import csv
import re
import statistics
from pathlib import Path

import numpy as np


DISPLAY_NAMES = {
    "plus": "RealESRGAN_x4plus_FP32",
    "plus16": "RealESRGAN_x4plus_FP16",
    "photomodels": "KGen-Photo_x4_FP32",
    "photofp16": "KGen-Photo_x4_FP16",
    "photo_detail": "KGen-PhotoDetail_x4",
    "fusionmodels": "KGen-Fusion_x4_FP32",
    "fusionfp16": "KGen-Fusion_x4_FP16",
    "span": "SPAN-JPEG_x4",
    "general": "realesr-general-x4v3",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "benchmarks" / "photo-baseline-summary.csv")
    args = parser.parse_args()

    rows = []
    for folder_name, display in DISPLAY_NAMES.items():
        folder = args.eval_root / folder_name
        metrics_path = folder / "metrics.csv"
        lpips_path = folder / "lpips.csv"
        time_path = folder / "time.log"
        if not all(path.is_file() for path in (metrics_path, lpips_path, time_path)):
            raise SystemExit(f"Missing benchmark data for {display}: {folder}")
        metrics = np.loadtxt(metrics_path, delimiter=",", skiprows=1)
        lpips_values = np.loadtxt(lpips_path, delimiter=",")
        times = [float(value) for value in re.findall(r"RGB \[([0-9.]+)\]", time_path.read_text(encoding="utf-8"))]
        if len(metrics) != 80 or len(lpips_values) != 80 or len(times) < 2:
            raise SystemExit(f"Unexpected sample count for {display}: metrics={len(metrics)}, LPIPS={len(lpips_values)}, timings={len(times)}")
        rows.append({
            "model": display,
            "samples": len(metrics),
            "psnr_db_mean": float(metrics[:, 1].mean()),
            "ssim_y_mean": float(metrics[:, 2].mean()),
            "lpips_alex_mean": float(lpips_values.mean()),
            "directml_ms_median": statistics.median(times[1:]),
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model", "samples", "psnr_db_mean", "ssim_y_mean", "lpips_alex_mean", "directml_ms_median"]
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            f"{row['model']:30} n={row['samples']:2} PSNR={row['psnr_db_mean']:.3f} "
            f"SSIM={row['ssim_y_mean']:.4f} LPIPS={row['lpips_alex_mean']:.4f} "
            f"DirectML={row['directml_ms_median']:.2f}ms"
        )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
