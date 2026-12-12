"""Simulate the public bucket locally. The tests never contact a server."""

import base64
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

from native import cli, fetch, session, stack

TIFF = (
    fetch.BASE
    + "sample/segments/sheet/ink-detection/sample-sheet-2um-1m-70keV-volume-20000101000000-v1.tif"
)
SURFACE = (
    fetch.BASE
    + "sample/segments/sheet/surface-volumes/2um-1m-70keV-volume-20000101000000.zarr/"
)


class Bucket:
    def __init__(self):
        rng = np.random.default_rng(42)
        self.image = rng.integers(0, 256, (512, 512), dtype=np.uint8)
        f = io.BytesIO()
        tifffile.imwrite(f, self.image, tile=(128, 128))
        self.objects = {TIFF: f.getvalue()}
        self.meta = {
            "zarr_format": 2,
            "shape": [25, 512, 512],
            "chunks": [25, 128, 128],
            "compressor": None,
            "dtype": "|u1",
            "filters": None,
            "order": "C",
            "dimension_separator": "/",
        }
        self.attrs = {
            "canvas_size": [512, 512],
            "multiscales": [
                {
                    "axes": [{"name": axis} for axis in "zyx"],
                    "datasets": [
                        {
                            "path": "0",
                            "coordinateTransformations": [
                                {"type": "scale", "scale": [2, 2, 2]},
                                {"type": "translation", "translation": [0, 0, 0]},
                            ],
                        }
                    ],
                }
            ],
        }
        self.volume = rng.integers(0, 256, (25, 512, 512), dtype=np.uint8)
        self.volume[:, :128, :128] = 0
        self.returned = []
        self.change = False
        self.ignore_range = False
        self.short = False

    def open(self, req, timeout):
        url = req.full_url
        assert req.get_method() == "GET"
        if url == SURFACE + ".zattrs":
            raw = json.dumps(self.attrs).encode()
        elif url == SURFACE + "0/.zarray":
            raw = json.dumps(self.meta).encode()
        elif url.startswith(SURFACE + "0/0/"):
            _, y, x = url.rsplit("/", 2)
            y, x = int(y) * 128, int(x) * 128
            raw = self.volume[:, y : y + 128, x : x + 128].tobytes()
        else:
            raw = self.objects[url]
        region = req.get_header("Range")
        headers = {"ETag": '"original"'}
        if req.get_header("If-match") is not None:
            assert req.get_header("If-match") == '"original"'
            if self.change:
                headers["ETag"] = '"changed"'
        status = 200
        if region and not self.ignore_range:
            a, b = map(int, re.fullmatch(r"bytes=([0-9]+)-([0-9]+)", region).groups())
            last = min(b, len(raw) - 1)
            headers["Content-Range"] = f"bytes {a}-{last}/{len(raw)}"
            raw = raw[a : last + 1]
            status = 206
        headers["Content-Length"] = str(len(raw))
        self.returned.append((url, len(raw)))
        res = io.BytesIO(raw[:-1] if self.short else raw)
        res.headers = headers
        res.status = status
        return res


class WindowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bucket = Bucket()
        intercept = patch("urllib.request.build_opener", return_value=self.bucket)
        intercept.start()
        self.addCleanup(intercept.stop)

    def test_partial_tiles_and_registered_depth(self):
        packet = self.root / "window"
        report = fetch.fetch(TIFF, packet, 227, 233, 128, True)
        self.assertEqual(report["requests"], len(self.bucket.returned))
        self.assertEqual(report["total_bytes"], sum(n for _, n in self.bucket.returned))
        self.assertLess(report["tiff_bytes"], len(self.bucket.objects[TIFF]))
        chunks = [
            n for url, n in self.bucket.returned if url.startswith(SURFACE + "0/0/")
        ]
        self.assertEqual(chunks, [17 * 128 * 128] * 4)
        self.assertEqual((report["z_start"], report["z_stop_exclusive"]), (4, 21))
        arr = tifffile.imread(packet / "prediction.tif")
        np.testing.assert_array_equal(arr, self.bucket.image[227:355, 233:361])
        planes = stack.stack_planes(packet / "surface.zarr", (128, 128), 0, 0, 128)
        for z, plane in planes.items():
            np.testing.assert_array_equal(
                plane, self.bucket.volume[4 + z, 227:355, 233:361]
            )
        self.assertEqual(report["prediction_sha256"], session.sha(arr))
        self.assertEqual(
            report["surface_sha256"],
            session.sha(self.bucket.volume[4:21, 227:355, 233:361]),
        )
        self.assertNotIn(TIFF, (packet / "review.html").read_text(encoding="utf-8"))

    def test_unknowns_and_original_coordinates(self):
        packet = self.root / "window"
        fetch.fetch(TIFF, packet, 301, 117, 96)
        self.assertEqual({key for key, _ in self.bucket.returned}, {TIFF})
        meta = json.loads((packet / "region.json").read_text())
        states = np.zeros((96, 96), dtype=np.uint8)
        states[5, 7] = 2
        meta["states"] = base64.b64encode(states.tobytes()).decode("ascii")
        review = self.root / "session.json"
        review.write_text(json.dumps(meta))
        result = cli.build(packet, [review], self.root / "labels")
        self.assertEqual(result["shape_yx"], [512, 512])
        self.assertEqual(result["level_counts"][0]["reviewed"], 1)
        folder = self.root / "labels/segments" / result["segment"]
        name = result["segment"] + "_supervision_mask.zarr"
        self.assertTrue((folder / name / "0/0/2/0").exists())
        with self.assertRaises(FileExistsError):
            fetch.fetch(TIFF, packet, 301, 117, 96)

    def test_no_full_download_or_mixed_revision(self):
        for fault in ("ignore_range", "change", "short"):
            out = self.root / fault
            setattr(self.bucket, fault, True)
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                fetch.fetch(TIFF, out, 280, 280, 128)
            self.assertFalse(out.exists())
            setattr(self.bucket, fault, False)

    def test_reject_shifted_surface_and_unsupported_addresses(self):
        for invalid in [
            TIFF + "?extra",
            TIFF.replace("ink-detection", "other"),
            "file:///tmp/sample.tif",
            "https://example.org/sample.tif",
        ]:
            with self.assertRaises(ValueError):
                fetch.fetch(invalid, self.root / "unused", 0, 0)
        self.assertEqual(self.bucket.returned, [])
        self.bucket.attrs["multiscales"][0]["datasets"][0]["coordinateTransformations"][
            1
        ]["translation"] = [0, 5, 0]
        with self.assertRaises(ValueError):
            fetch.fetch(TIFF, self.root / "shifted", 0, 0, 128, True)
        self.assertFalse((self.root / "shifted").exists())

    def test_merge_matches_folders_and_checks_object_revision(self):
        regions, files = [], []
        for start in [32, 64]:
            folder = self.root / f"region{start}"
            fetch.fetch(TIFF, folder, start, start, 128)
            regions.append(folder)
            meta = json.loads((folder / "region.json").read_text())
            states = np.zeros((128, 128), np.uint8)
            states[80 - start, 80 - start] = 1
            states[3, 3] = 2
            meta["states"] = base64.b64encode(states.tobytes()).decode("ascii")
            path = self.root / f"session{start}.json"
            path.write_text(json.dumps(meta))
            files.append(path)
        out = cli.build(
            regions[0], files[::-1], self.root / "labels", packets=regions[1:]
        )
        self.assertEqual(out["level_counts"][0]["reviewed"], 3)
        self.assertEqual(out["level_counts"][0]["ink"], 1)
        record = regions[1] / "transfer.json"
        saved = json.loads(record.read_text())
        saved["tiff_etag"] = '"later"'
        record.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "different prediction"):
            cli.build(regions[0], files, self.root / "mixed", packets=regions[1:])
        self.assertFalse((self.root / "mixed").exists())

    def test_transfer_budget_applies_before_reading(self):
        with (
            patch.object(fetch, "LIMIT", fetch.HEADER - 1),
            self.assertRaisesRegex(ValueError, "budget"),
        ):
            fetch.fetch(TIFF, self.root / "large", 0, 0, 512)
        self.assertEqual(self.bucket.returned, [])

    def test_blank_ct_tile_is_explicit(self):
        out = self.root / "empty"
        fetch.fetch(TIFF, out, 0, 0, 128, True)
        planes = stack.stack_planes(out / "surface.zarr", (128, 128), 0, 0, 128)
        self.assertEqual(len(planes), 9)
        self.assertFalse(any(plane.any() for plane in planes.values()))


if __name__ == "__main__":
    unittest.main()
