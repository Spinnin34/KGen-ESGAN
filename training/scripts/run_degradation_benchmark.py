"""Generate controlled x4 degradations, run ONNX profiles, and score outputs."""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
from skimage.metrics import structural_similarity


def tensor(image: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().unsqueeze(0) / 127.5 - 1


def jpeg_roundtrip(image: np.ndarray, quality: int) -> np.ndarray:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("JPEG decoding failed")
    return decoded


def make_degradations(hr: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    h, w = hr.shape[:2]
    h -= h % 4
    w -= w % 4
    hr = hr[:h, :w]
    base = cv2.resize(hr, (w // 4, h // 4), interpolation=cv2.INTER_CUBIC)
    rng = np.random.default_rng(seed)
    noise_4 = np.clip(base.astype(np.float32) + rng.normal(0, 4, base.shape), 0, 255).astype(np.uint8)
    noise_8 = np.clip(base.astype(np.float32) + rng.normal(0, 8, base.shape), 0, 255).astype(np.uint8)
    blurred_hr = cv2.GaussianBlur(hr, (0, 0), sigmaX=0.8, sigmaY=0.8)
    blurred = cv2.resize(blurred_hr, (w // 4, h // 4), interpolation=cv2.INTER_CUBIC)
    blurred_noise = np.clip(blurred.astype(np.float32) + rng.normal(0, 3, blurred.shape), 0, 255).astype(np.uint8)
    return {
        "bicubic": base,
        "gaussian4": noise_4,
        "jpeg45": jpeg_roundtrip(base, 45),
        "blur_noise_jpeg65": jpeg_roundtrip(blurred_noise, 65),
        "gaussian8_jpeg45": jpeg_roundtrip(noise_8, 45),
    }


def summarize(values: list[float]) -> float:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return float(finite.mean()) if finite.size else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", choices=("photo", "portrait", "anime"), required=True)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--generated-root", required=True, type=Path)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--model", action="append", required=True, help="Model label=path.onnx; repeat for each model")
    parser.add_argument(
        "--denoise",
        action="append",
        default=[],
        metavar="LABEL=STRENGTH",
        help="Set the 0..1 denoise blend for a realesr-general-x4v3 model label",
    )
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--seed", type=int, default=581213)
    args = parser.parse_args()

    models: dict[str, Path] = {}
    for item in args.model:
        label, separator, path = item.partition("=")
        if not separator or not label or not path:
            raise SystemExit(f"Invalid --model value {item!r}; use label=path.onnx")
        models[label] = Path(path).resolve()
    denoise: dict[str, float] = {}
    for item in args.denoise:
        label, separator, value = item.partition("=")
        if not separator or label not in models:
            raise SystemExit(f"Invalid --denoise value {item!r}; use an existing model label=0..1")
        try:
            strength = float(value)
        except ValueError as error:
            raise SystemExit(f"Invalid denoise strength {value!r}") from error
        if not 0.0 <= strength <= 1.0:
            raise SystemExit(f"Denoise strength must be between 0 and 1: {strength}")
        if models[label].stem != "realesr-general-x4v3":
            raise SystemExit(f"--denoise is only available for realesr-general-x4v3: {label}")
        denoise[label] = strength
    if not args.exe.is_file():
        raise SystemExit(f"Inference executable not found: {args.exe}")
    for label, model in models.items():
        if not model.is_file():
            raise SystemExit(f"Model not found for {label}: {model}")

    if args.category in ("anime", "portrait"):
        references = sorted(args.dataset_root.glob("test_*_hr.png"))
    else:
        references = sorted(args.dataset_root.glob("valid_*_hr.png"))
    if len(references) < args.limit:
        raise SystemExit(f"Expected at least {args.limit} held-out HR images; found {len(references)}")
    if args.limit < len(references):
        indices = np.linspace(0, len(references) - 1, args.limit, dtype=int)
        references = [references[index] for index in indices]

    output_root = args.generated_root / args.category
    inputs_root = output_root / "inputs"
    input_rows: list[dict[str, str]] = []
    cases = ("bicubic", "gaussian4", "jpeg45", "blur_noise_jpeg65", "gaussian8_jpeg45")
    for case in cases:
        case_dir = inputs_root / case
        case_dir.mkdir(parents=True, exist_ok=True)
        for index, reference_path in enumerate(references):
            reference = cv2.imread(str(reference_path), cv2.IMREAD_COLOR)
            if reference is None:
                raise SystemExit(f"Could not read {reference_path}")
            degraded = make_degradations(reference, args.seed + index)
            filename = f"{index:04}_{reference_path.stem}_{case}.png"
            input_path = case_dir / filename
            if not cv2.imwrite(str(input_path), degraded[case]):
                raise SystemExit(f"Could not write {input_path}")
            input_rows.append({"case": case, "input": str(input_path), "reference": str(reference_path), "filename": filename})

    import os

    os.environ.setdefault("TORCH_HOME", str(Path.home() / ".cache" / "torch"))
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    perceptual = lpips.LPIPS(net="alex", verbose=False).eval()
    raw: list[dict[str, object]] = []
    summary: list[dict[str, object]] = []
    for label, model_path in models.items():
        for case in cases:
            case_dir = inputs_root / case
            result_dir = output_root / "outputs" / label / case
            result_dir.mkdir(parents=True, exist_ok=True)
            model_arg = "realesr-general-x4v3" if label in denoise else str(model_path)
            denoise_args = ["-d", str(denoise[label])] if label in denoise else []
            process = subprocess.run(
                [str(args.exe.resolve()), "-i", str(case_dir), "-o", str(result_dir), "-n", model_arg, *denoise_args, "-t", "0", "--format", "png"],
                capture_output=True,
                text=True,
                check=False,
            )
            if process.returncode:
                raise SystemExit(f"Inference failed for {label}/{case}: {process.stderr[-1500:]}")
            times = [float(value) for value in re.findall(r"RGB \[([0-9.]+)\]", process.stderr)]
            if len(times) != len(references):
                raise SystemExit(f"Expected {len(references)} timing records for {label}/{case}; found {len(times)}")
            selected = [row for row in input_rows if row["case"] == case]
            for row, elapsed in zip(selected, times):
                output_path = result_dir / row["filename"]
                reference = cv2.imread(row["reference"], cv2.IMREAD_COLOR)
                output = cv2.imread(str(output_path), cv2.IMREAD_COLOR)
                if output is None or reference is None or output.shape != reference.shape:
                    raise SystemExit(f"Missing or mis-sized output for {label}/{row['filename']}")
                reference_y = cv2.cvtColor(reference, cv2.COLOR_BGR2YCrCb)[:, :, 0]
                output_y = cv2.cvtColor(output, cv2.COLOR_BGR2YCrCb)[:, :, 0]
                edge_mask = cv2.Canny(reference_y, 60, 120) > 0
                edge_mae = float(cv2.absdiff(reference_y, output_y)[edge_mask].mean()) if edge_mask.any() else float("nan")
                with torch.inference_mode():
                    lpips_value = float(perceptual(tensor(reference), tensor(output)).item())
                raw.append({
                    "category": args.category,
                    "model": label,
                    "case": case,
                    "image": row["filename"],
                    "psnr": float(cv2.PSNR(reference, output)),
                    "ssim_y": float(structural_similarity(reference_y, output_y, data_range=255, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)),
                    "lpips_alex": lpips_value,
                    "edge_mae": edge_mae,
                    "inference_ms": elapsed,
                })
            group = [row for row in raw if row["model"] == label and row["case"] == case]
            summary.append({
                "category": args.category,
                "model": label,
                "case": case,
                "count": len(group),
                "psnr_mean": summarize([float(row["psnr"]) for row in group]),
                "ssim_y_mean": summarize([float(row["ssim_y"]) for row in group]),
                "lpips_alex_mean": summarize([float(row["lpips_alex"]) for row in group]),
                "edge_mae_mean": summarize([float(row["edge_mae"]) for row in group]),
                "directml_ms_median": float(np.median(times[1:] or times)),
            })
            item = summary[-1]
            print(
                f"{label:27} {case:20} n={item['count']:2} PSNR={item['psnr_mean']:.3f} "
                f"SSIM={item['ssim_y_mean']:.4f} LPIPS={item['lpips_alex_mean']:.4f} "
                f"edgeMAE={item['edge_mae_mean']:.3f} DirectML={item['directml_ms_median']:.2f}ms",
                flush=True,
            )

    args.generated_root.mkdir(parents=True, exist_ok=True)
    for filename, rows, fields in (
        (f"{args.category}-degradation-raw.csv", raw, ["category", "model", "case", "image", "psnr", "ssim_y", "lpips_alex", "edge_mae", "inference_ms"]),
        (f"{args.category}-degradation-summary.csv", summary, ["category", "model", "case", "count", "psnr_mean", "ssim_y_mean", "lpips_alex_mean", "edge_mae_mean", "directml_ms_median"]),
    ):
        with (args.generated_root / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    print(f"Saved CSV summaries in {args.generated_root}")


if __name__ == "__main__":
    main()
