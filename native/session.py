"""Portable native-coordinate review sessions. Predictions never count as labels."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from native.stores import safe_name

SCHEMA = "ink-review/1"


def sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def png(a):
    f = io.BytesIO()
    Image.fromarray(a).save(f, "PNG")
    return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()


def window(path, row, col, side):
    if not 64 <= side <= 2560 or min(row, col) < 0:
        raise ValueError("Choose a 64 to 2560 pixel square inside the source")
    with tifffile.TiffFile(path) as t:
        page = t.pages[0]
        if (
            len(t.pages) != 1
            or len(page.shape) != 2
            or page.dtype != np.uint8
            or page.photometric != 1
        ):
            raise ValueError("Use one 8-bit, black-is-zero, greyscale prediction TIFF")
        if (
            page.tags.get("Orientation") is not None
            and int(page.tags["Orientation"].value) != 1
        ):
            raise ValueError("Use the native top-left orientation")
        height, width = page.shape
        if row + side > height or col + side > width:
            raise ValueError("Window exceeds source canvas")
        if not page.is_tiled:
            if hasattr(path, "read"):
                raise ValueError("Remote review requires a tiled TIFF")
            if height * width > 50_000_000:
                raise ValueError("Use a tiled TIFF for a large image")
            return page.asarray(maxworkers=1)[
                row : row + side, col : col + side
            ].copy(), (height, width)
        h, w = page.tilelength, page.tilewidth
        if hasattr(path, "read") and h * w > 16_777_216:
            raise ValueError("Remote TIFF tile too large")
        per = (width + w - 1) // w
        img = np.empty((side, side), np.uint8)
        f = t.filehandle
        for i in range(row // h, (row + side - 1) // h + 1):
            for j in range(col // w, (col + side - 1) // w + 1):
                index = i * per + j
                f.seek(page.dataoffsets[index])
                buf = f.read(page.databytecounts[index])
                block, pos, _ = page.decode(buf, index, jpegtables=page.jpegtables)
                if block is None or tuple(pos[2:4]) != (i * h, j * w):
                    raise ValueError("Missing or shifted tile")
                a, b = max(i * h, row), max(j * w, col)
                r, c = min((i + 1) * h, row + side), min((j + 1) * w, col + side)
                img[a - row : r - row, b - col : c - col] = block[
                    0, a - i * h : r - i * h, b - j * w : c - j * w, 0
                ]
        return img, (height, width)


def info(name, pred, shape, row, col):
    h, w = pred.shape
    if (
        h != w
        or not (64 <= h <= 2560)
        or row < 0
        or col < 0
        or row + h > shape[0]
        or col + w > shape[1]
    ):
        raise ValueError("Bad geometry")
    return dict(
        schema=SCHEMA,
        segment=safe_name(name),
        canvas=list(shape),
        row=row,
        col=col,
        side=h,
        sha256=sha(pred),
        crop=safe_name(f"{name}_r{row}_c{col}_s{h}"),
    )


def page(meta, pred, ct=None, reference=None):
    if meta["sha256"] != sha(pred) or pred.shape != (meta["side"], meta["side"]):
        raise ValueError("Wrong prediction")
    packet = dict(info=meta, score=png(pred), layers=[])
    if ct is not None:
        if isinstance(ct, dict):
            planes = ct
        else:
            if ct.ndim != 3:
                raise ValueError("Expected ZYX CT")
            step = max(1, min(4, (len(ct) - 1) // 8))
            planes = {
                i: ct[i]
                for i in range(
                    len(ct) // 2 - 4 * step, len(ct) // 2 + 4 * step + 1, step
                )
                if 0 <= i < len(ct)
            }
        for i, img in planes.items():
            if img.shape != pred.shape or img.dtype != np.uint8:
                raise ValueError("CT and prediction must share the same grid")
            packet["layers"].append(dict(z=i, url=png(img)))
    if reference is not None:
        if reference.shape != pred.shape:
            raise ValueError("Reference shape")
        packet["reference"] = png(reference)
    template = Path(__file__).with_name("editor.html").read_text(encoding="utf-8")
    return template.replace(
        "/*PACKET*/",
        json.dumps(packet, separators=(",", ":"), ensure_ascii=True).replace(
            "<", "\\u003c"
        ),
    )


def decode(meta, source=None):
    if not isinstance(meta, dict) or meta.get("schema") != SCHEMA:
        raise ValueError("Unknown session")
    name = safe_name(meta["segment"])
    r, c, n = meta["row"], meta["col"], meta["side"]
    h, w = meta["canvas"]
    if (
        not all(type(v) is int for v in (r, c, n, h, w))
        or not 64 <= n <= 2560
        or min(r, c) < 0
        or r + n > h
        or c + n > w
    ):
        raise ValueError("Session lies outside the canvas")
    if not re.fullmatch("[a-f0-9]{64}", meta["sha256"]) or meta["crop"] != safe_name(
        f"{name}_r{r}_c{c}_s{n}"
    ):
        raise ValueError("Wrong session identity")
    if source is not None:
        if isinstance(source, dict):
            if meta["crop"] not in source:
                raise ValueError("No matching region folder for this review")
            source = source[meta["crop"]]
        if source.is_dir():
            region = json.loads((source / "region.json").read_text())
            if any(
                region.get(key) != meta[key]
                for key in (
                    "schema",
                    "segment",
                    "canvas",
                    "row",
                    "col",
                    "side",
                    "sha256",
                    "crop",
                )
            ):
                raise ValueError(
                    "Patch identifier, shape, location or source digest differs"
                )
            pred, shape = window(source / "prediction.tif", 0, 0, n)
            if shape != (n, n):
                raise ValueError("Unexpected packet dimensions")
        else:
            pred, shape = window(source, r, c, n)
            if shape != (h, w):
                raise ValueError("Source dimensions changed")
        if sha(pred) != meta["sha256"]:
            raise ValueError("Source prediction hash changed")
    buf = base64.b64decode(meta["states"], validate=True)
    if len(buf) != n * n:
        raise ValueError("Wrong state count")
    a = np.frombuffer(buf, np.uint8).reshape(n, n)
    if a.max() > 2:
        raise ValueError("Invalid review value")
    return a


def read(path, source=None):
    if path.stat().st_size > 40_000_000:
        raise ValueError("Session too large")
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            if len(z.infolist()) != 3 or any(
                f.file_size > 12_000_000 for f in z.infolist()
            ):
                raise ValueError("Use a single exported patch ZIP")
            payload = json.loads(z.read("review.json"))
            states = decode(payload, source)
            name = payload["crop"]
            for key, mask in [
                ("inklabels", states == 1),
                ("supervision_mask", states > 0),
            ]:
                raw = z.read(f"{name}/{name}_{key}.tif")
                with tifffile.TiffFile(io.BytesIO(raw)) as t:
                    if (
                        len(t.pages) != 1
                        or t.pages[0].shape != states.shape
                        or t.pages[0].dtype != np.uint8
                        or t.pages[0].photometric != 1
                    ):
                        raise ValueError("Bad exported TIFF")
                    if not np.array_equal(t.asarray(), mask.astype("u1") * 255):
                        raise ValueError("TIFF disagrees with session")
    else:
        payload = json.loads(path.read_text())
        states = decode(payload, source)
    return {
        k: payload[k]
        for k in ("schema", "segment", "canvas", "row", "col", "side", "sha256", "crop")
    }, states
