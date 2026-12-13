"""Aggregate per-image degradation benchmark results without dropping valid edges."""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np


def mean(values: list[float]) -> float:
    valid = np.asarray(values, dtype=np.float64)
    valid = valid[np.isfinite(valid)]
    return float(valid.mean()) if valid.size else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    with args.raw_csv.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            groups[(row["category"], row["model"], row["case"])].append(row)

    fields = ["category", "model", "case", "count", "psnr_mean", "ssim_y_mean", "lpips_alex_mean", "edge_mae_mean", "directml_ms_median"]
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for (category, model, case), rows in groups.items():
            times = [float(row["inference_ms"]) for row in rows]
            writer.writerow({
                "category": category,
                "model": model,
                "case": case,
                "count": len(rows),
                "psnr_mean": mean([float(row["psnr"]) for row in rows]),
                "ssim_y_mean": mean([float(row["ssim_y"]) for row in rows]),
                "lpips_alex_mean": mean([float(row["lpips_alex"]) for row in rows]),
                "edge_mae_mean": mean([float(row["edge_mae"]) for row in rows]),
                "directml_ms_median": statistics.median(times[1:] or times),
            })
            print(f"{category:8} {model:24} {case:20} n={len(rows):2}")
    print(f"Saved {args.output_csv}")


if __name__ == "__main__":
    main()
