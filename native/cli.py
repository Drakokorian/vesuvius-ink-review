"""Make a local review page or assemble reviewed patches on their original grid."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from native.session import info, page, read, window
from native.stack import metadata, stack_planes
from native.stores import Mosaic, write


def prepare(source, output, segment, row, col, side, volume=None, reference=None):
    if output.exists():
        raise FileExistsError(output)
    pred, shape = window(source, row, col, side)
    meta = info(segment, pred, shape, row, col)
    layers = stack_planes(volume, shape, row, col, side) if volume is not None else None
    ref = None
    if reference is not None:
        ref, canvas = window(reference, row, col, side)
        if canvas != shape or not np.isin(ref, [0, 255]).all():
            raise ValueError("Reference must match the canvas and use 0 and 255")
    doc = page(meta, pred, ct=layers, reference=ref)
    with output.open("x", encoding="utf-8") as out:
        out.write(doc)
    return meta


def packet_index(folders):
    """Match saved regions from a single version of one tiled prediction."""
    index = {}
    identity = None
    for folder in folders:
        region = json.loads((folder / "region.json").read_text())
        record = json.loads((folder / "transfer.json").read_text())
        key = (record["prediction"], record["tiff_etag"], record["tiff_size"])
        if identity is not None and key != identity:
            raise ValueError("Packets use different prediction sources or revisions")
        identity = key
        if region["sha256"] != record["prediction_sha256"]:
            raise ValueError("Packet reference differs from transfer summary")
        crop = region["crop"]
        if crop in index:
            raise ValueError("Supply each region folder only once")
        index[crop] = folder
    return index


def build(source, files, output, volume=None, local=False, protect=None, packets=()):
    if output.exists():
        raise FileExistsError(output)
    if not files:
        raise ValueError("No sessions")
    if local and len(files) != 1:
        raise ValueError("Crop exports use a single session")
    if packets:
        if local:
            raise ValueError("Use one packet for a crop export")
        source = packet_index([source, *packets])
    receipts = []
    prior = None
    for p in files:
        meta, states = read(p, source)
        if protect is not None:
            block, canvas = window(protect, meta["row"], meta["col"], meta["side"])
            if list(canvas) != meta["canvas"]:
                raise ValueError("Reserved mask has a different canvas")
            if np.any((states > 0) & (block > 0)):
                raise ValueError("A decision touches the reserved validation mask")
        key = (
            (meta["crop"], list(states.shape))
            if local
            else (meta["segment"], meta["canvas"])
        )
        if prior is None:
            mosaic = Mosaic(key[1])
            prior = key
        if prior != key:
            raise ValueError("Different segment or canvas")
        mosaic.add(0 if local else meta["row"], 0 if local else meta["col"], states)
        receipts.append(
            dict(
                **meta,
                session_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                reviewed=int((states > 0).sum()),
                ink=int((states == 1).sum()),
            )
        )
    if not mosaic.patches:
        raise ValueError(
            "No reviewed pixels. Blank sessions are not training examples."
        )
    name, canvas = prior
    if volume is not None:
        metadata(volume, canvas)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "export"
        counts = mosaic.export(stage / "segments" / name, name)
        receipt = dict(
            segment=name,
            scope="crop" if local else "canvas",
            shape_yx=canvas,
            level_counts=counts,
            sources=receipts,
            note="Only explicit reviews. All pixels outside reviewed areas are ignored. Plane 32 is a storage convention.",
        )
        write(stage / "receipt.json", receipt)
        if volume is not None:
            record = dict(
                segments_path=str((output / "segments").resolve()),
                segments=[name],
                volume_scale=0,
                surface_volume_path=str(volume.resolve()),
            )
            write(
                stage / "dataset.json",
                dict(
                    mode="flat",
                    patch_size=[17, 128, 128],
                    patch_overlap=0.25,
                    # Villa measures the ink bounding box here. A positive
                    # cutoff can drop explicitly reviewed background patches.
                    patch_min_labeled_coverage=0.0,
                    dataloader_workers=0,
                    datasets=[record],
                ),
            )
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="op", required=True)
    a = sub.add_parser(
        "open", help="Generate an offline editor for one native TIFF window"
    )
    a.add_argument("source", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("--segment", required=True)
    a.add_argument("--at", nargs=2, type=int, required=True, metavar=("ROW", "COLUMN"))
    a.add_argument(
        "--reference",
        type=Path,
        help="Optional aligned binary TIFF to inspect, 255 for ink",
    )
    a.add_argument(
        "--volume",
        type=Path,
        help="Optional aligned Zarr v2 surface for native depth previews",
    )
    a.add_argument("--side", type=int, default=2560)
    b = sub.add_parser("assemble", help="Create new full-canvas Zarr label stores")
    b.add_argument("source", type=Path, help="Local TIFF or downloaded region folder")
    b.add_argument(
        "--packet",
        type=Path,
        action="append",
        default=[],
        help="Additional downloaded region folder for a full-canvas merge. Repeat as needed.",
    )
    b.add_argument("output", type=Path)
    b.add_argument("sessions", type=Path, nargs="+")
    b.add_argument(
        "--crop",
        action="store_true",
        help="Produce a crop on its own grid for one session",
    )
    b.add_argument(
        "--protect",
        type=Path,
        help="Reject changes on this native validation mask TIFF",
    )
    b.add_argument(
        "--volume", type=Path, help="Matching local Zarr v2 surface stack with level 0"
    )
    args = parser.parse_args()
    if args.op == "open":
        print(
            prepare(
                args.source,
                args.output,
                args.segment,
                *args.at,
                args.side,
                args.volume,
                args.reference,
            )
        )
    else:
        print(
            build(
                args.source,
                args.sessions,
                args.output,
                args.volume,
                args.crop,
                args.protect,
                args.packet,
            )["level_counts"][0]
        )


if __name__ == "__main__":
    main()
