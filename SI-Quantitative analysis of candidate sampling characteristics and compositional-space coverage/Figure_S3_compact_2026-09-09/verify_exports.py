"""Verify source-data identity, raster metadata, and vector page dimensions."""
from pathlib import Path
import hashlib
import json

import pymupdf as fitz
from PIL import Image

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "Figure_S3_integration_2026-09-08"
Image.MAX_IMAGE_PIXELS = 150_000_000


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    report = {"source_data": {}, "rasters": {}}
    for path in sorted((HERE / "source_data").glob("*.csv")):
        original = BASELINE / "source_data" / path.name
        same = digest(path) == digest(original)
        assert same, f"Source-data difference: {path.name}"
        report["source_data"][path.name] = {"identical": same, "sha256": digest(path)}
    assert len(report["source_data"]) == 5
    for name in ["Figure_S3.tiff", "Figure_S3.png", "Figure_S3_preview.png"]:
        with Image.open(HERE / name) as im:
            report["rasters"][name] = {
                "pixels": list(im.size), "dpi": [float(v) for v in im.info.get("dpi", ())],
                "mode": im.mode, "compression": im.info.get("compression"),
                "bytes": (HERE / name).stat().st_size,
            }
            if name.endswith(".tiff"):
                assert im.size == (12755, 9756)
                assert im.info["dpi"] == (1800.0, 1800.0)
    with fitz.open(HERE / "Figure_S3.pdf") as doc:
        page = doc[0]
        report["pdf"] = {"pages": len(doc), "width_mm": page.rect.width/72*25.4,
            "height_mm": page.rect.height/72*25.4, "selectable_text": bool(page.get_text()),
            "embedded_raster_images": len(page.get_images())}
        assert report["pdf"]["selectable_text"]
        assert report["pdf"]["embedded_raster_images"] == 0
    qa = HERE / "qa"
    (qa / "export_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
