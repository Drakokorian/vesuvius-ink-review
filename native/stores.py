"""Write sparse Zarr v2 arrays on the native YX grid. No full label canvas in RAM."""

import json
import re

import numpy as np
from numcodecs import Blosc, blosc

blosc.set_nthreads(1)
CODEC = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
DEPTH = 65
CENTER = 32
B = 128


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n")


def safe_name(name):
    if not isinstance(name, str) or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,150}", name
    ):
        raise ValueError("Expected one segment identifier without paths")
    return name


def create(root, shape, depth=DEPTH, levels=6):
    root.mkdir(exist_ok=False, parents=True)
    if levels < 1 or depth < 1 or min(shape) < 1:
        raise ValueError("Invalid array dimensions")
    write(root / ".zgroup", {"zarr_format": 2})
    sizes = []
    for level in range(levels):
        scale = 2**level
        sizes.append(
            {
                "path": str(level),
                "coordinateTransformations": [
                    {"type": "scale", "scale": [1, scale, scale]}
                ],
            }
        )
        d = root / str(level)
        h, w = [(n + scale - 1) // scale for n in shape]
        write(
            d / ".zarray",
            dict(
                zarr_format=2,
                shape=[depth, h, w],
                chunks=[depth, B, B],
                dtype="|u1",
                compressor=CODEC.get_config(),
                fill_value=0,
                order="C",
                filters=None,
                dimension_separator="/",
            ),
        )
        write(d / ".zattrs", {"_ARRAY_DIMENSIONS": ["z", "y", "x"]})
    write(
        root / ".zattrs",
        {
            "multiscales": [
                dict(
                    version="0.4",
                    name=root.stem,
                    axes=[dict(name=axis, type="space") for axis in "zyx"],
                    datasets=sizes,
                )
            ]
        },
    )


def put(root, level, iy, ix, buf, *, sparse=True):
    if sparse and not np.any(buf):
        return
    p = root / str(level) / "0" / str(iy) / str(ix)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = CODEC.encode(np.ascontiguousarray(buf))
    with p.open("xb") as f:
        f.write(raw)


def surface(root, image):
    if image.ndim != 3 or image.dtype != np.uint8:
        raise ValueError("Require native ZYX uint8")
    d, h, w = image.shape
    create(root, (h, w), d, 1)
    for i in range(0, h, B):
        for j in range(0, w, B):
            block = np.zeros((d, B, B), np.uint8)
            part = image[:, i : i + B, j : j + B]
            block[:, : part.shape[1], : part.shape[2]] = part
            put(root, 0, i // B, j // B, block, sparse=False)


class Mosaic:
    """Sparse patches with state 0 unknown, 1 ink and 2 trusted background."""

    def __init__(self, shape):
        self.h, self.w = shape
        if not all(type(s) is int and s > 0 for s in shape):
            raise ValueError("Native canvas size")
        self.patches = {}

    def add(self, r, c, states):
        if (
            states.ndim != 2
            or states.dtype != np.uint8
            or states.size == 0
            or states.max() > 2
        ):
            raise ValueError("Invalid review states")
        h, w = states.shape
        if min(r, c) < 0 or r + h > self.h or c + w > self.w:
            raise ValueError("Patch outside native image")
        # Confirm every overlap before committing any changes.
        pending = {}
        for i in range(r // B, (r + h - 1) // B + 1):
            for j in range(c // B, (c + w - 1) // B + 1):
                y, x = i * B, j * B
                a, b = max(r, y), max(c, x)
                d, e = min(r + h, y + B), min(c + w, x + B)
                src = states[a - r : d - r, b - c : e - c]
                if not src.any():
                    continue
                dest = (
                    self.patches[(i, j)].copy()
                    if (i, j) in self.patches
                    else np.zeros((B, B), np.uint8)
                )
                v = dest[a - y : d - y, b - x : e - x]
                both = (src > 0) & (v > 0) & (src != v)
                if both.any():
                    y0, x0 = np.argwhere(both)[0]
                    raise ValueError(
                        f"Conflicting decisions at native row {a + y0}, column {b + x0}"
                    )
                np.maximum(src, v, out=v)
                pending[i, j] = dest
        self.patches.update(pending)

    def export(self, folder, name):
        safe_name(name)
        layers = [
            folder / (name + suffix + ".zarr")
            for suffix in ("_inklabels", "_supervision_mask")
        ]
        for store in layers:
            create(store, (self.h, self.w))
        counts = []
        for level in range(6):
            scale = 1 << level
            n = B // scale
            planes = {}
            # Native chunk origins are multiples of 128, hence align up to level 5.
            for (i, j), raw in self.patches.items():
                target = (i // scale, j // scale)
                if target not in planes:
                    planes[target] = np.zeros((B, B), np.uint8)
                y, x = (i % scale) * n, (j % scale) * n
                planes[target][y : y + n, x : x + n] = raw[::scale, ::scale]
            positives = reviewed = 0
            block = np.zeros((DEPTH, B, B), np.uint8)
            for (i, j), states in sorted(planes.items()):
                positives += int((states == 1).sum())
                reviewed += int((states != 0).sum())
                for store, pixels in zip(layers, (states == 1, states != 0)):
                    block[CENTER] = pixels.astype(np.uint8) * 255
                    put(store, level, i, j, block)
            counts.append(
                dict(
                    level=level,
                    ink=positives,
                    background=reviewed - positives,
                    reviewed=reviewed,
                )
            )
        return counts
