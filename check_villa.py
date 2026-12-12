"""Optional integration test with Villa's native reader, dataset and training loss."""

import base64
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile
import torch
from vesuvius.ink_detection.config import InkDataConfig
from vesuvius.ink_detection.data.dataset import InkDataset
from vesuvius.ink_detection.training.losses import LabelSmoothedDCAndBCELoss
from vesuvius.ink_detection.training.train import prepare_loss_inputs

from native import cli, session, stores


class VillaTest(unittest.TestCase):
    def test_sparse_review_reaches_loss(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)

        # A reviewed positive and a distant negative occupy separate patches.
        side = 256
        image = np.zeros((side, side), dtype=np.uint8)
        image[42, 37] = 220
        source = root / "prediction.tif"
        tifffile.imwrite(source, image)
        volume = root / "surface.zarr"
        stack = np.full((17, side, side), 80, dtype=np.uint8)
        stack[8, 42, 37] = 160
        stores.surface(volume, stack)
        states = np.zeros_like(image)
        states[42, 37] = 1
        states[241, 238] = 2
        data = session.info("sample", image, image.shape, 0, 0)
        data["states"] = base64.b64encode(states.tobytes()).decode("ascii")
        patch = root / "review.json"
        patch.write_text(json.dumps(data), encoding="utf-8")
        export = root / "export"
        cli.build(source, [patch], export, volume=volume)

        config = json.loads((export / "dataset.json").read_text(encoding="utf-8"))
        config["out_dir"] = str(root / "scratch")
        ds = InkDataset(InkDataConfig.from_mapping(config), do_augmentations=False)
        loss = LabelSmoothedDCAndBCELoss(
            bce_kwargs={}, soft_dice_kwargs={}, use_ignore_label=True
        )
        seen = set()
        for index, tile in enumerate(ds.patches):
            _, row, col, _, _, _ = tile.bbox
            batch = {key: value[None] for key, value in ds[index].items()}
            self.assertEqual(tuple(batch["image"].shape), (1, 1, 17, 128, 128))
            logits = torch.zeros((1, 1, 128, 128), requires_grad=True)
            prediction, target, ignored = prepare_loss_inputs(
                logits, batch, mode="flat"
            )
            value = loss(prediction, torch.cat([target, ignored], dim=1))
            value.backward()
            gradient = logits.grad[0, 0]
            self.assertTrue(torch.isfinite(gradient).all().item())
            self.assertTrue(torch.all(gradient[ignored[0, 0] > 0] == 0).item())
            for y, x in torch.nonzero(ignored[0, 0] == 0).tolist():
                pos = row + y, col + x
                self.assertLess(max(pos), side)
                state = states[pos]
                self.assertIn(state, (1, 2))
                self.assertEqual(target[0, 0, y, x].item(), float(state == 1))
                if state == 1:
                    self.assertLess(gradient[y, x].item(), 0)
                else:
                    self.assertGreater(gradient[y, x].item(), 0)
                seen.add(pos)
        self.assertEqual(seen, {(42, 37), (241, 238)})


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
