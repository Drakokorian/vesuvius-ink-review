# Vesuvius Ink Review

Mark a small part of a large ink prediction on a laptop. Compare it with aligned CT slices, paint ink and trusted background, and merge overlapping reviews on the original pixel grid. The editor runs offline in a browser. Python prepares the page and writes the Zarr stores. No server, GPU or model weights are required.

**Every pixel starts unknown.** When only a few strokes have been checked, a single binary image cannot distinguish an untouched pixel from a deliberate background decision. Keep the two exported masks together.

| Decision | Ink label | Supervision mask |
| --- | ---: | ---: |
| Unknown or cleared | 0 | 0 |
| Ink | 255 | 255 |
| Confirmed background | 0 | 255 |

## Try a synthetic example

Run these commands from the repository root in a POSIX shell. The dependencies were tested with Python 3.12. Installation needs access to a package index unless you already have the wheels.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m native.example practice
```

Open **practice/review.html** in a browser. The example uses artificial shapes. The depth slider demonstrates registration with a simulated volume.

1. Find the bright dot in the upper right of **Prediction**. Compare **Reference** and the middle **CT slice**. The dot is absent from both. The diagonal stroke also has a gap in the prediction.
2. Return to **Prediction**. Set the brush radius to zero. Click once on the dot with **Background** and once on the left arc with **Ink**. **My labels** should show one blue pixel, one orange pixel and 262,142 unknown pixels. Zoom with the wheel and hold Shift to pan.
3. Try **Clear** and **Undo**. **Save session** downloads JSON. Reload the page and use **Resume** to restore it. Save before closing the page.
4. Choose **Export TIFF pair**. Move the downloaded ZIP to the repository root and run the command below. The ZIP contains the native crop masks and `review.json`. The assembler also accepts saved session JSON directly.

```sh
python -m native.cli assemble practice/prediction.tif practice/export \
    practice_r0_c0_s512.zip --volume practice/surface.zarr
```

Check `practice/export/receipt.json`. With two single clicks the level-zero counts should be 1 ink, 1 background and 2 reviewed. Choose a new output directory for another run. The practice data exercises the file formats only.

## Review a real prediction

Use local files that you are entitled to process. Start with one window. The numbers after `--at` are the zero-based **row and column** of its top left corner.

```sh
python -m native.cli open prediction.tif a.html \
    --segment sheet01 --at 0 0 --side 768 --volume surface.zarr
python -m native.cli open prediction.tif b.html \
    --segment sheet01 --at 0 512 --side 768 --volume surface.zarr
```

- **Prediction** accepts one top-left, black-is-zero, unsigned 8-bit grayscale TIFF. A higher value should indicate a stronger prediction. The requested square must fit and be 64–2560 pixels wide. Use a tiled TIFF above 50 million pixels. Tiled reads decode just the intersecting tiles.
- **CT** is optional. Omit `--volume` to review the prediction alone. For nine preview slices, use a local Zarr v2 group containing `0/.zarray`. It must have ZYX axes, 9–512 planes, C order, unsigned 8-bit pixels and chunks of (full depth, 128, 128). Raw or Blosc data without additional filters works. All intersecting chunks must be present.
- **Reference** is optional. Pass `--reference reference.tif` for a read-only binary mask with white ink and black elsewhere. Neither preview nor reference pixels populate decisions. Omit the reference for blind review.
- **Registration** requires the same XY origin, resolution, orientation and extent. Check landmarks before marking. Shape checks alone cannot detect an offset or a reflection. The session digest covers the prediction window only. Keep the segment identifier and associated volume consistent across reviewers.

Save each review. Assuming you renamed the downloads to `a.zip` and `b.json`, merge them with the original prediction as follows.

```sh
python -m native.cli assemble prediction.tif merged a.zip b.json \
    --volume surface.zarr --protect reserved.tif
```

Use a native grayscale TIFF for `--protect`. Any nonzero value reserves that pixel. Omit this option if you have no reserved area. Protection applies to explicit decisions, so plan any larger train and evaluation separation separately.

## What gets written

- The assembler rechecks each window against the prediction and compares any ZIP masks with the session. It combines matching decisions once and stops on a conflict with its native coordinates. Unknown pixels leave prior decisions alone. Supply the latest session for each review to avoid reintroducing old marks.
- `merged/segments/sheet01/` contains `sheet01_inklabels.zarr` and `sheet01_supervision_mask.zarr`. Both have six Zarr v2 levels with zero fill. Only nonempty chunks are stored. The native labels are on plane 32 of 65, a **flat storage convention**. CT inspection does not locate ink in 3D.
- At level *k*, the exporter takes every 2ᵏ-th row and column from the origin. A fine mark may disappear at a coarser scale. Use level zero for exact labels. The receipt records the counts per level, source locations and hashes.
- To export one review on a smaller grid, pass `--crop` with that session alone. In this case an optional `--volume` must match the crop. The source TIFF and reserved mask still use the original grid.
- Supplying a volume during assembly adds a flat-mode `dataset.json` with absolute paths. It is a starting point for segment discovery. Its example patch coverage threshold can exclude very sparse reviews. Inspect coverage, validation separation and configuration before training.

**Keep local work private.** Generated HTML embeds the selected imagery. The dataset configuration includes machine paths. Sessions contain identifiers, coordinates, decisions and hashes. Check source permissions before sharing any of these files. The [MIT licence](LICENSE) covers this code and documentation. No scroll imagery is distributed here.

## Verification and limits

```sh
python -m unittest -v test_editor
```

The tests generate all inputs in temporary directories. They exercise tile boundaries, depth previews, changed inputs, inconsistent TIFFs, reserved areas, overlapping edits, crop placement and every output level.

A separate local integration check used an existing 768 × 768 annotated window and a registered 109-plane surface from the [Vesuvius Challenge](https://scrollprize.org/data). Three overlapping 448 × 448 sessions replayed existing labels. The test deliberately left the lower-right 320 × 320 square untouched.

| Check | Result |
| --- | ---: |
| Decisions before removing repeats | 602,112 |
| Unique reviewed pixels | 487,424 |
| Ink / background | 80,674 / 406,750 |
| Unknown pixels retained | 102,400 |
| Differences from the expected full-resolution masks | 0 |

Reversing the input order produced identical label stores. A conflicting decision and a separate attempt to mark the reserved square were both rejected. These checks measure coordinate and label preservation. They do not measure ink detection accuracy or reviewer speed.

The pinned Villa [configuration and segment discovery code](https://github.com/ScrollPrize/villa/blob/f182f60bde294c50583515b7a1e97e44386af848/vesuvius/src/vesuvius/ink_detection/data/segment.py#L155-L234) located the two masks and the surface. Zarr-Python checked their contents independently. The native `vc_reader` extension, full training loader and model training remain untested.

See the [ink detection tutorial](https://scrollprize.org/tutorial5), [Villa documentation](https://github.com/ScrollPrize/villa/blob/f182f60bde294c50583515b7a1e97e44386af848/vesuvius/docs/ink_detection.md#L544-L555) and [label format implementation](https://github.com/ScrollPrize/villa/blob/f182f60bde294c50583515b7a1e97e44386af848/vesuvius/src/vesuvius/ink_detection/label_zarr.py).
