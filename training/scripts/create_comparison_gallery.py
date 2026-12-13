"""Create a local, self-contained visual review gallery from benchmark outputs."""

from __future__ import annotations

import argparse
import base64
import html
from pathlib import Path


def image_data(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", choices=("photo", "portrait", "anime"), required=True)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--generated-root", required=True, type=Path)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--case", action="append")
    parser.add_argument("--samples", type=int, nargs="+", default=[0, 12, 23])
    args = parser.parse_args()

    category_root = args.generated_root / args.category
    blocks = []
    cases = args.case or ["bicubic", "gaussian8_jpeg45"]
    for case in cases:
        input_dir = category_root / "inputs" / case
        inputs = sorted(input_dir.glob("*.png"))
        for sample_index in args.samples:
            if sample_index >= len(inputs):
                continue
            input_path = inputs[sample_index]
            filename = input_path.name
            reference_name = filename.split("_", 1)[1].removesuffix(f"_{case}.png") + ".png"
            reference_path = args.dataset_root / reference_name
            if not reference_path.is_file():
                raise SystemExit(f"Reference image is missing: {reference_path}")
            figures = [
                ("Referencia HR", reference_path),
                ("Entrada degradada", input_path),
            ]
            for model in args.model:
                output_path = category_root / "outputs" / model / case / filename
                if output_path.is_file():
                    figures.append((model, output_path))
            cells = "".join(
                f'<figure><figcaption>{html.escape(label)}</figcaption><img src="{image_data(path)}" alt="{html.escape(label)}"></figure>'
                for label, path in figures
            )
            blocks.append(
                f'<section><h2>{html.escape(case)} · {html.escape(filename)}</h2><div class="grid">{cells}</div></section>'
            )

    title = f"KGen ESGAN · comparación de restauración {args.category}"
    document = f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><style>
body{{margin:0;padding:24px;background:#111318;color:#e8e9ee;font:15px/1.5 Segoe UI,Arial,sans-serif}}
main{{max-width:1500px;margin:auto}}h1{{font-size:24px}}h2{{font-size:16px;color:#c6c8d0}}
section{{margin:24px 0;padding:16px;background:#1a1d24;border:1px solid #303541;border-radius:12px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}}
figure{{margin:0;padding:10px;background:#111318;border-radius:8px}}figcaption{{margin-bottom:8px;font-weight:600;color:#d9dbe3}}
img{{display:block;width:100%;height:auto;image-rendering:auto;border-radius:4px}}
.note{{color:#a7aab5}}
</style></head><body><main><h1>{html.escape(title)}</h1>
<p class="note">Todos los paneles usan la misma imagen de prueba. La entrada degradada se muestra a su resolución original; el resto son salidas x4.</p>
{''.join(blocks)}</main></body></html>"""
    output = args.generated_root / f"{args.category}-gallery.html"
    output.write_text(document, encoding="utf-8")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
