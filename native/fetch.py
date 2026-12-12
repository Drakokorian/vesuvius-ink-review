"""Prepare a private editor page from a window of a Vesuvius Open Data prediction."""

import argparse
import io
import json
import re
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import tifffile

from native import session, stores

BUCKET = "vesuvius-challenge-open-data"
BASE = f"https://{BUCKET}.s3.us-east-1.amazonaws.com/"
LIMIT = 64 * 1024**2
HEADER = 65536
DEPTH = 17
TILE = 128


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("Use the direct Open Data object address")


def source(url, with_ct):
    for prefix in (BASE, f"s3://{BUCKET}/", f"https://{BUCKET}.s3.amazonaws.com/"):
        if url.startswith(prefix):
            key = url[len(prefix) :]
            break
    else:
        raise ValueError("Expected an object in the public Vesuvius Open Data bucket")
    parts = key.split("/")
    if (
        len(parts) != 5
        or parts[1] != "segments"
        or parts[3] != "ink-detection"
        or not parts[-1].lower().endswith((".tif", ".tiff"))
        or not all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", item) for item in parts)
    ):
        raise ValueError("Expected a direct segment ink-detection TIFF address")
    sample, _, segment, _, filename = parts
    name = stores.safe_name(f"{sample}_{segment}")
    surface = None
    if with_ct:
        stem = f"{sample}-{segment}-"
        match = re.match(
            r"([0-9.]+um-[a-zA-Z0-9.-]+?-volume-[0-9]{14})(?:-|[.])",
            filename.removeprefix(stem),
        )
        if not filename.startswith(stem) or not match:
            raise ValueError(
                "Cannot infer a matching surface from this prediction name"
            )
        surface = f"{BASE}{sample}/segments/{segment}/surface-volumes/{match[1]}.zarr/"
    return name, BASE + key, surface


class Transfer:
    """Budget for response bodies across a single window. No credentials or uploads."""

    def __init__(self):
        self.open = urllib.request.build_opener(NoRedirect()).open
        self.bytes = 0
        self.requests = 0

    def request(self, url, start=0, size=HEADER, *, metadata=False, etag=None):
        if not url.startswith(BASE) or start < 0 or size <= 0:
            raise ValueError("Invalid Open Data request")
        if self.requests >= 256 or self.bytes + size > LIMIT:
            raise ValueError("Window exceeds transfer budget. Choose a smaller region.")
        headers = {"Accept-Encoding": "identity"}
        if not metadata:
            headers["Range"] = f"bytes={start}-{start + size - 1}"
        if etag is not None:
            headers["If-Match"] = etag
        self.requests += 1
        with self.open(
            urllib.request.Request(url, headers=headers), timeout=30
        ) as reply:
            if reply.headers.get("Content-Encoding", "identity") != "identity":
                raise ValueError("Unexpected content encoding")
            length = int(reply.headers.get("Content-Length", -1))
            if length < 1 or length > size:
                raise ValueError("Unexpected response length")
            if metadata:
                if reply.status != 200:
                    raise ValueError("Expected a complete metadata document")
                total = length
            else:
                record = re.fullmatch(
                    r"bytes ([0-9]+)-([0-9]+)/([0-9]+)",
                    reply.headers.get("Content-Range", ""),
                )
                if reply.status != 206 or not record:
                    raise ValueError("Server did not honor byte ranges")
                lo, hi, total = map(int, record.groups())
                if (
                    lo != start
                    or hi != min(total, start + size) - 1
                    or hi - lo + 1 != length
                ):
                    raise ValueError("Wrong or incomplete byte range")
            tag = reply.headers.get("ETag")
            if not tag or (etag is not None and tag != etag):
                raise ValueError("Missing or changed object identity")
            buf = reply.read(length + 1)
            if len(buf) != length:
                raise ValueError("Truncated response")
            self.bytes += length
        return buf, total, tag


class TiledSource(io.RawIOBase):
    """Seekable TIFF input with a cached header and exact byte-range reads."""

    def __init__(self, transfer, url):
        self.transfer = transfer
        self.url = url
        self.pos = 0
        self.header, self.size, self.tag = transfer.request(url)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError("Bad seek origin")
        pos = (0, self.pos, self.size)[whence] + offset
        if not 0 <= pos <= self.size:
            raise ValueError("Invalid TIFF offset")
        self.pos = pos
        return pos

    def read(self, size=-1):
        if size is None or size < 0:
            raise ValueError("Refusing unbounded TIFF read")
        stop = min(self.size, self.pos + size)
        data = self.header[self.pos : stop]
        gap = self.pos + len(data)
        if gap < stop:
            extra, total, _ = self.transfer.request(
                self.url, gap, stop - gap, etag=self.tag
            )
            if total != self.size:
                raise ValueError("TIFF size changed during review")
            data += extra
        self.pos = stop
        return data

    def readinto(self, target):
        data = self.read(len(target))
        target[: len(data)] = data
        return len(data)


def surface_window(transfer, url, meta):
    """Fetch contiguous central layers of uncompressed, full-depth ZYX chunks."""
    attrs = json.loads(transfer.request(url + ".zattrs", metadata=True)[0])
    z = json.loads(transfer.request(url + "0/.zarray", metadata=True)[0])
    depth = z["shape"][0]
    ms = attrs["multiscales"][0]
    axes = [a["name"] for a in ms["axes"]]
    grid = ms["datasets"][0]
    transforms = grid["coordinateTransformations"]
    if (
        axes != ["z", "y", "x"]
        or grid["path"] != "0"
        or [a["type"] for a in transforms] != ["scale", "translation"]
        or transforms[1]["translation"] != [0, 0, 0]
        or attrs["canvas_size"][::-1] != meta["canvas"]
        or type(depth) is not int
        or not DEPTH <= depth <= 512
        or z["shape"][1:] != meta["canvas"]
        or z["zarr_format"] != 2
        or z["dtype"] != "|u1"
        or z["order"] != "C"
        or z["filters"]
        or z["compressor"] is not None
        or z["chunks"] != [depth, TILE, TILE]
        or z.get("dimension_separator") != "/"
    ):
        raise ValueError(
            "Need a matching raw ZYX surface with full-depth 128-pixel chunks"
        )
    start = depth // 2 - DEPTH // 2
    r, c, n = meta["row"], meta["col"], meta["side"]
    image = np.empty((DEPTH, n, n), np.uint8)
    for i in range(r // TILE, (r + n - 1) // TILE + 1):
        for j in range(c // TILE, (c + n - 1) // TILE + 1):
            data, total, _ = transfer.request(
                f"{url}0/0/{i}/{j}", start * TILE * TILE, DEPTH * TILE * TILE
            )
            if total != depth * TILE * TILE:
                raise ValueError("Unexpected surface chunk size")
            block = np.frombuffer(data, "u1").reshape(DEPTH, TILE, TILE)
            y, x = i * TILE, j * TILE
            a, b = max(r, y), max(c, x)
            d, e = min(r + n, y + TILE), min(c + n, x + TILE)
            image[:, a - r : d - r, b - c : e - c] = block[
                :, a - y : d - y, b - x : e - x
            ]
    return start, image


def fetch(url, folder, row, col, side=512, with_ct=False):
    if folder.exists():
        raise FileExistsError(folder)
    if min(row, col) < 0 or not 64 <= side <= 1024:
        raise ValueError("Use nonnegative coordinates and a side of 64 to 1024 pixels")
    name, tiff, surface = source(url, with_ct)
    transfer = Transfer()
    with TiledSource(transfer, tiff) as stream:
        pred, shape = session.window(stream, row, col, side)
    meta = session.info(name, pred, shape, row, col)
    receipt = {
        "prediction": tiff,
        "tiff_size": stream.size,
        "tiff_bytes": transfer.bytes,
        "tiff_etag": stream.tag,
        "prediction_sha256": meta["sha256"],
    }
    layers = None
    if surface:
        start, stack = surface_window(transfer, surface, meta)
        layers = {start + i: stack[i] for i in range(0, DEPTH, 2)}
        receipt.update(
            surface=surface,
            z_start=start,
            z_stop_exclusive=start + DEPTH,
            surface_bytes=transfer.bytes - receipt["tiff_bytes"],
            surface_sha256=session.sha(stack),
        )
    receipt.update(total_bytes=transfer.bytes, requests=transfer.requests)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "packet"
        stores.write(stage / "region.json", meta)
        stores.write(stage / "transfer.json", receipt)
        tifffile.imwrite(
            stage / "prediction.tif", pred, metadata=None, tile=(TILE, TILE)
        )
        if surface:
            stores.surface(stage / "surface.zarr", stack)
        (stage / "review.html").write_text(
            session.page(meta, pred, ct=layers), encoding="utf-8"
        )
        if folder.exists():
            raise FileExistsError(folder)
        stage.rename(folder)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Direct public segment prediction TIFF URL")
    parser.add_argument("folder", type=Path, help="New local folder")
    parser.add_argument(
        "--at", type=int, nargs=2, required=True, metavar=("ROW", "COLUMN")
    )
    parser.add_argument("--side", type=int, default=512)
    parser.add_argument(
        "--with-ct",
        action="store_true",
        help="Also fetch the 17 central surface planes",
    )
    args = parser.parse_args()
    result = fetch(args.url, args.folder, *args.at, args.side, args.with_ct)
    print(f"Read {result['total_bytes']:,} bytes in {result['requests']} requests.")
    print(f"Open {args.folder / 'review.html'} locally.")


if __name__ == "__main__":
    main()
