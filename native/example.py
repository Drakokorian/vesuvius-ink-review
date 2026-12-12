"""Generate an offline practice page using synthetic shapes only."""

import argparse
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageDraw, ImageFilter

from native.cli import prepare
from native.stores import surface


def generate(folder):
    folder.mkdir(parents=True, exist_ok=False)
    shape = (512, 512)
    reference = Image.new("L", shape)
    pen = ImageDraw.Draw(reference)
    pen.arc((76, 80, 278, 316), 20, 302, fill=255, width=19)
    pen.arc((238, 180, 422, 414), 218, 510, fill=255, width=17)
    pen.line([(170, 424), (202, 357), (324, 58)], fill=255, width=14)

    # A missing line and an extra spot give the reviewer two things to inspect.
    score = reference.copy()
    pen = ImageDraw.Draw(score)
    pen.rectangle((236, 206, 280, 266), fill=0)
    pen.ellipse((373, 78, 397, 102), fill=240)
    score = score.filter(ImageFilter.GaussianBlur(4))
    rng = np.random.default_rng(42)
    noise = rng.normal(16, 11, shape)
    pixels = np.clip(np.asarray(score) * 0.8 + noise, 0, 255).astype("u1")
    tiff = folder / "prediction.tif"
    labels = folder / "reference.tif"
    volume = folder / "surface.zarr"
    tifffile.imwrite(tiff, pixels, tile=(128, 128), metadata=None)
    tifffile.imwrite(labels, np.asarray(reference), tile=(128, 128), metadata=None)

    # This artificial stack demonstrates the depth control and XY alignment.
    layers = np.empty((17, *shape), dtype=np.uint8)
    for z, layer in enumerate(layers):
        weight = (8 - abs(z - 8)) / 16
        texture = rng.normal(75, 12, shape)
        layer[:] = np.clip(texture + np.asarray(reference) * weight, 0, 255)
    surface(volume, layers)
    output = folder / "review.html"
    prepare(tiff, output, "practice", 0, 0, 512, volume, labels)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="New folder for the synthetic example"
    )
    print(generate(parser.parse_args().folder))
