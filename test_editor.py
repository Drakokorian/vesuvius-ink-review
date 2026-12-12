"""Offline editor tests. All predictions, reviews and volumes are synthetic."""

import base64
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import tifffile
from numcodecs import get_codec

from native import cli, session, stack, stores


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class EditorTests(unittest.TestCase):
    # Odd canvas dimensions, off-grid origins and a window crossing four tiles.
    row, col, side = 72, 81, 96

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        y, x = np.indices((181, 199))
        self.pred = ((13 * y + 29 * x) % 256).astype(np.uint8)
        self.source = self.root / "prediction.tif"
        tifffile.imwrite(self.source, self.pred, tile=(32, 32))
        self.states = np.zeros((self.side, self.side), np.uint8)
        self.states[0, 0] = 2
        self.states[32:36, 16:21] = 1
        self.states[56, 47] = 1
        self.states[60, 53] = 2
        self.states[-1, -1] = 1

    def patch(self, row, col):
        return np.s_[row : row + self.side, col : col + self.side]

    def review(
        self, filename="review.json", *, states=None, offset=(0, 0), name="sample"
    ):
        r, c = self.row + offset[0], self.col + offset[1]
        data = session.info(name, self.pred[self.patch(r, c)], self.pred.shape, r, c)
        raw = self.states if states is None else states
        data["states"] = base64.b64encode(raw.tobytes()).decode("ascii")
        path = self.root / filename
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def surface(self, crop=False):
        path = self.root / ("cut.zarr" if crop else "surface.zarr")
        image = self.pred[self.patch(self.row, self.col)] if crop else self.pred
        z = np.arange(109, dtype=np.uint8)[:, None, None]
        ct = image[None] ^ z
        stores.surface(path, ct)
        return path, ct

    def test_prepare_reads_native_tiles_and_depth(self):
        surface, ct = self.surface()
        html = self.root / "editor.html"
        meta = cli.prepare(
            self.source, html, "sample", self.row, self.col, self.side, surface
        )
        cut = self.patch(self.row, self.col)
        self.assertEqual(meta["sha256"], digest(self.pred[cut]))
        self.assertEqual(meta["canvas"], list(self.pred.shape))
        self.assertEqual((meta["row"], meta["col"]), (self.row, self.col))
        text = html.read_text(encoding="utf-8")
        self.assertIn(meta["sha256"], text)
        self.assertIn("data:image/png;base64,", text)
        self.assertNotIn("/*PACKET*/", text)
        planes = stack.stack_planes(
            surface, self.pred.shape, self.row, self.col, self.side
        )
        self.assertEqual(sorted(planes), list(range(38, 71, 4)))
        for z, data in planes.items():
            np.testing.assert_array_equal(data, ct[z][cut])
        with self.assertRaises(FileExistsError):
            cli.prepare(self.source, html, "sample", 0, 0, self.side)
        with self.assertRaises(ValueError):
            cli.prepare(
                self.source, self.root / "bad.html", "sample", 100, 0, self.side
            )

    def test_prediction_digest_and_geometry_are_checked(self):
        file = self.review()
        changed = self.pred.copy()
        changed[self.row + 1, self.col + 2] ^= 1
        for key, pixels in [("changed", changed), ("shorter", self.pred[:-1])]:
            with self.subTest(key=key):
                source = self.root / (key + ".tif")
                tifffile.imwrite(source, pixels)
                out = self.root / key
                with self.assertRaises(ValueError):
                    cli.build(source, [file], out)
                self.assertFalse(out.exists())
        meta = load_json(file)
        for edit in ({"sha256": "0" * 64}, {"row": self.row + 1}, {"states": "AA=="}):
            with self.subTest(fields=list(edit)), self.assertRaises(ValueError):
                session.decode({**meta, **edit}, self.source)
        with self.assertRaises(ValueError):
            session.read(self.review(states=np.full_like(self.states, 3)), self.source)

    def test_zip_masks_must_match_each_decision(self):
        meta = load_json(self.review())
        name = meta["crop"]
        for wrong in (False, True):
            path = self.root / ("wrong.zip" if wrong else "valid.zip")
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("review.json", json.dumps(meta))
                for key, mask in [
                    ("inklabels", self.states == 1),
                    ("supervision_mask", self.states > 0),
                ]:
                    if wrong and key == "supervision_mask":
                        mask[0, 0] = False
                    stream = io.BytesIO()
                    tifffile.imwrite(stream, mask.astype(np.uint8) * 255)
                    archive.writestr(f"{name}/{name}_{key}.tif", stream.getvalue())
            if wrong:
                with self.assertRaises(ValueError):
                    session.read(path, self.source)
            else:
                _, restored = session.read(path, self.source)
                np.testing.assert_array_equal(restored, self.states)

    def check_labels(self, export, expected):
        """Decode stored bytes directly, including zero padding and sparse chunks."""
        receipt = load_json(export / "receipt.json")
        self.assertEqual(receipt["shape_yx"], list(expected.shape))
        name = receipt["segment"]
        directory = export / "segments" / name
        levels = receipt["level_counts"]
        self.assertEqual(len(levels), 6)
        for level, record in enumerate(levels):
            scale = 2**level
            labels = expected[::scale, ::scale]
            n_ink = int(np.count_nonzero(labels == 1))
            n_background = int(np.count_nonzero(labels == 2))
            self.assertEqual(record["ink"], n_ink)
            self.assertEqual(record["background"], n_background)
            self.assertEqual(record["reviewed"], n_ink + n_background)
            for kind, selected in [
                ("inklabels", labels == 1),
                ("supervision_mask", labels > 0),
            ]:
                root = directory / f"{name}_{kind}.zarr"
                self.assertEqual(load_json(root / ".zgroup")["zarr_format"], 2)
                layer = root / str(level)
                config = load_json(layer / ".zarray")
                self.assertEqual(config["shape"], [65, *labels.shape])
                self.assertEqual(config["chunks"], [65, 128, 128])
                self.assertEqual(config["fill_value"], 0)
                self.assertEqual(config["dimension_separator"], "/")
                self.assertEqual(
                    load_json(layer / ".zattrs")["_ARRAY_DIMENSIONS"], ["z", "y", "x"]
                )
                codec = get_codec(config["compressor"])
                found = set()
                for r in range(0, labels.shape[0], 128):
                    for c in range(0, labels.shape[1], 128):
                        block = selected[r : r + 128, c : c + 128]
                        if not block.any():
                            continue
                        key = layer / "0" / str(r // 128) / str(c // 128)
                        found.add(key)
                        raw = codec.decode(key.read_bytes())
                        target = np.zeros((65, 128, 128), np.uint8)
                        target[32, : block.shape[0], : block.shape[1]] = 255 * block
                        self.assertTrue(
                            raw == target.tobytes(), f"Unexpected bytes in {key}"
                        )
                self.assertEqual(set(layer.glob("*/*/*")), found)

    def test_crop_and_canvas_preserve_review_coordinates(self):
        file = self.review()
        full = np.zeros_like(self.pred)
        full[self.patch(self.row, self.col)] = self.states
        for local, expected in [(False, full), (True, self.states)]:
            scope = "crop" if local else "canvas"
            out = self.root / scope
            surface, _ = self.surface(local)
            receipt = cli.build(self.source, [file], out, volume=surface, local=local)
            self.assertEqual(receipt["scope"], scope)
            self.assertEqual(
                receipt["segment"], load_json(file)["crop"] if local else "sample"
            )
            recorded = receipt["sources"][0]
            self.assertEqual(
                recorded["session_sha256"],
                hashlib.sha256(file.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                recorded["sha256"], digest(self.pred[self.patch(self.row, self.col)])
            )
            config = load_json(out / "dataset.json")["datasets"][0]
            self.assertEqual(config["segments"], [receipt["segment"]])
            self.assertEqual(Path(config["surface_volume_path"]), surface.resolve())
            self.check_labels(out, expected)
            with self.assertRaises(FileExistsError):
                cli.build(self.source, [file], out)
            with self.assertRaises(ValueError):
                cli.build(
                    self.source,
                    [file],
                    self.root / "mismatch",
                    volume=surface,
                    local=not local,
                )

    def test_overlapping_reviews_merge_only_consistent_decisions(self):
        first = self.review()
        second = np.zeros_like(self.states)
        second[48, 30] = 1  # Same global cell as (56, 47) in the first review.
        second[-1, -1] = 2
        other = self.review("second.json", states=second, offset=(8, 17))
        expected = np.zeros_like(self.pred)
        expected[self.patch(self.row, self.col)] = self.states
        expected[self.row + 8 + self.side - 1, self.col + 17 + self.side - 1] = 2
        for i, files in enumerate(([first, other], [other, first])):
            dest = self.root / f"merge{i}"
            cli.build(self.source, files, dest)
            self.check_labels(dest, expected)
        with self.assertRaises(ValueError):
            cli.build(self.source, [first, other], self.root / "multi", local=True)
        second[48, 30] = 2
        bad = self.review("conflict.json", states=second, offset=(8, 17))
        out = self.root / "conflict"
        with self.assertRaises(ValueError):
            cli.build(self.source, [first, bad], out)
        self.assertFalse(out.exists())

    def test_background_only_review_is_eligible_for_patch_discovery(self):
        decisions = np.zeros_like(self.states)
        decisions[43, 61] = 2
        volume, _ = self.surface()
        review = self.review(states=decisions)
        out = self.root / "negative"
        receipt = cli.build(self.source, [review], out, volume=volume)
        self.assertEqual(receipt["level_counts"][0]["reviewed"], 1)
        self.assertEqual(receipt["level_counts"][0]["ink"], 0)
        config = load_json(out / "dataset.json")
        self.assertEqual(config["patch_min_labeled_coverage"], 0.0)
        expected = np.zeros_like(self.pred)
        expected[self.patch(self.row, self.col)] = decisions
        self.check_labels(out, expected)

    def test_reserved_area_blocks_both_ink_and_background(self):
        file = self.review()
        protect = self.root / "reserved.tif"
        for r, c in [(0, 0), (56, 47)]:
            mask = np.zeros_like(self.pred)
            mask[self.row + r, self.col + c] = 255
            tifffile.imwrite(protect, mask)
            for local in (True, False):
                with self.subTest(r=r, c=c, crop=local):
                    out = self.root / "blocked"
                    with self.assertRaises(ValueError):
                        cli.build(
                            self.source, [file], out, local=local, protect=protect
                        )
                    self.assertFalse(out.exists())
        mask = np.zeros_like(self.pred)
        mask[self.row + 1, self.col + 1] = 255  # An undecided pixel.
        tifffile.imwrite(protect, mask)
        cli.build(self.source, [file], self.root / "allowed", protect=protect)
        tifffile.imwrite(protect, mask[:-1])
        with self.assertRaises(ValueError):
            cli.build(self.source, [file], self.root / "wrong-shape", protect=protect)

    def test_empty_reviews_and_mixed_segments_are_rejected(self):
        blank = self.review("blank.json", states=np.zeros_like(self.states))
        other = self.review("other.json", name="different")
        for files in ([], [blank], [self.review(), other]):
            out = self.root / "invalid"
            with self.assertRaises(ValueError):
                cli.build(self.source, files, out)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
