"""Read the displayed subset of a matching Zarr v2 surface volume at native XY."""

import json
from pathlib import Path

import numpy as np
from numcodecs import get_codec


def metadata(path, canvas):
    p = Path(path) / "0"
    z = json.loads((p / ".zarray").read_text())
    if (
        z.get("zarr_format") != 2
        or len(z["shape"]) != 3
        or list(z["shape"][1:]) != list(canvas)
        or z["shape"][0] < 9
        or z["shape"][0] > 512
        or z["order"] != "C"
        or z["filters"]
        or z["dtype"] not in ("|u1", "uint8")
        or z["chunks"] != [z["shape"][0], 128, 128]
        or z.get("dimension_separator", ".") not in (".", "/")
    ):
        raise ValueError(
            "Expected native ZYX surface, matching canvas and (depth,128,128) uint8 Zarr v2 chunks"
        )
    if z["compressor"] and z["compressor"]["id"] != "blosc":
        raise ValueError("Require raw or Blosc input")
    attrs = p / ".zattrs"
    if attrs.exists() and json.loads(attrs.read_text()).get(
        "_ARRAY_DIMENSIONS", ["z", "y", "x"]
    ) != ["z", "y", "x"]:
        raise ValueError("Wrong surface axes")
    return z


def stack_planes(path, canvas, row, col, side):
    z = metadata(path, canvas)
    d = z["shape"][0]
    indices = list(
        range(
            d // 2 - 4 * min(4, (d - 1) // 8),
            d // 2 + 4 * min(4, (d - 1) // 8) + 1,
            min(4, (d - 1) // 8),
        )
    )
    yx = np.empty((len(indices), side, side), np.uint8)
    codec = get_codec(z["compressor"]) if z["compressor"] else None
    for i in range(row // 128, (row + side - 1) // 128 + 1):
        for j in range(col // 128, (col + side - 1) // 128 + 1):
            chunk = (
                path
                / "0"
                / z.get("dimension_separator", ".").join(["0", str(i), str(j)])
            )
            if not chunk.is_file():
                raise FileNotFoundError(f"Missing source tile {chunk}")
            raw = chunk.read_bytes()
            if codec:
                raw = codec.decode(raw)
            a = np.frombuffer(raw, "u1").reshape(d, 128, 128)
            y, x = i * 128, j * 128
            top, left = max(y, row), max(x, col)
            b, r = min(y + 128, row + side), min(x + 128, col + side)
            yx[:, top - row : b - row, left - col : r - col] = a[
                indices, top - y : b - y, left - x : r - x
            ]
    return dict(zip(indices, yx))
