# Vesuvius Ink Review

Mark a small part of a large ink prediction on a laptop. Compare it with aligned CT slices, paint ink and trusted background, and merge overlapping reviews on the original pixel grid. The editor runs offline in a browser. Python prepares the page and writes the Zarr stores. No server, GPU or model weights are required.

**Every pixel starts unknown.** When only a few strokes have been checked, a single binary image cannot distinguish an untouched pixel from a deliberate background decision. Keep the two exported masks together.

| Decision | Ink label | Supervision mask |
| --- | ---: | ---: |
| Unknown or cleared | 0 | 0 |
| Ink | 255 | 255 |
| Confirmed background | 0 | 255 |

## Try it without installing anything

Open [native/editor.html](native/editor.html) on GitHub, choose **Download raw file** and open the saved HTML in a recent browser with Web Crypto enabled. You can also double-click the file in an extracted source archive. It creates an artificial prediction locally. No scan or connection is needed.

1. Compare **Reference** and **Prediction**. There is a gap near the top left and a bright extra dot near the top right.
2. On **Prediction**, use **Ink** to bridge the gap and **Background** to mark the dot. **My labels** shows exactly which pixels you reviewed.
3. **Save session** downloads JSON. Reload the file, select **Resume** and choose the JSON. **Export TIFF pair** saves both masks and a copy of the session in a ZIP.

For the optional Python handoff, also choose **Download practice prediction TIFF**. After installation, run `python -m native.cli assemble practice-prediction.tif assembled practice_r0_c0_s512.zip` from the repository root with both downloads there. The browser exercise and the Python example below generate **different images**. Keep the two sets of downloads in separate folders.

## Install the Python tools

Run these commands from the repository root in a POSIX shell. The dependencies were tested with Python 3.12. Installation needs access to a package index unless you already have the wheels.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

### Try a generated example with a depth slider

```sh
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

## Open a window from public data

This optional command uses the network during preparation. It reads a window from a remote tiled prediction, optionally takes the central 17 CT planes, and writes a local folder that works offline. The local editor and assembler make no network requests.

Find a tiled prediction in the [Vesuvius Open Data bucket](https://scrollprize.org/data). Copy its direct HTTPS or S3 address. It should have the form `s3://vesuvius-challenge-open-data/<sample>/segments/<segment>/ink-detection/<filename>.tif`. Set `PREDICTION_URL` to that address. Choose a top-left row and column inside the image. These illustrative coordinates must fit your source.

```sh
python -m native.fetch "$PREDICTION_URL" region-a --at 512 512 --side 512 --with-ct
```

Open **region-a/review.html**. Inspect the prediction and use the depth slider to check the selected slices. Export the TIFF pair and rename the downloaded ZIP to `a.zip`. You can now work offline.

```sh
# Training labels and the matching 17-plane surface on the local crop grid
python -m native.cli assemble region-a crop-labels a.zip --crop --volume region-a/surface.zarr

# Sparse labels at the original global coordinates, with no full TIFF on disk
python -m native.cli assemble region-a full-labels a.zip
```

The packet contains the exact prediction crop and `region.json`, which records the original canvas and coordinates. Keep the folder intact. With CT enabled, `transfer.json` records the source depth interval, with the stop index excluded. The local surface starts at zero. The editor slider displays original slice numbers. Use the crop volume only for the corresponding crop.

To merge two downloaded regions, run `native.fetch` again on the same TIFF using a different origin and folder. Save that review as `b.zip`. This full-canvas merge uses both local folders and checks the original object address and ETag, a version identifier supplied by the storage service.

```sh
python -m native.cli assemble region-a combined a.zip b.zip --packet region-b
```

Repeat `--packet` for more regions. Supply each region folder once. Multiple reviewers of the same region can supply multiple sessions.

### Limits and measured transfer

- Accepted sources are direct, unsigned prediction addresses in the public bucket. The reader requests the first 64 KiB, then any additional index bytes and intersecting tiles. It rejects redirects, inconsistent ranges and changed TIFF ETags. It permits up to 256 requests and 64 MiB of response bodies per run. Window sides can be 64–1024 pixels. A failed transfer leaves no completed region folder.
- Omit `--with-ct` to use only the prediction. CT preparation requires a filename beginning with the sample, segment and matching volume descriptor ending in `-volume-<14 digits>`. It supports raw, unfiltered Zarr v2 surface chunks in ZYX order with the full depth and a 128 × 128 footprint. The level-zero canvas must match, with no translation. Check visual registration before annotating.
- A 768 × 768 test window needed **539,973 bytes** from a 345,330,945-byte prediction TIFF, about 0.16% of the object. Including the 17 central planes and metadata, 43 responses totalled 10,570,588 bytes. Counts exclude HTTP headers. The prediction matched the local crop and all 10,027,008 CT values matched the corresponding planes of a separate 109-plane read. Two test marks produced identical image, label and supervision tensors in Villa with the full and shortened stacks.
- Transfer size depends on tile layout, compression, window position and size. This compares bytes against the original objects. No other viewer was timed. Full training on the original canvas can still require substantial memory in downstream software.

## Review a local prediction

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
- Supplying a volume during assembly adds a flat-mode `dataset.json` with absolute paths. The export sets `patch_min_labeled_coverage` to **0.0** so isolated marks and background-only reviews can reach training. Villa still requires supervision in the patch. Check the balance of positive and negative samples and set up validation separately before training.

**Keep local work private.** Generated HTML embeds the selected imagery. The dataset configuration includes machine paths. Sessions contain identifiers, coordinates, decisions and hashes. Check source permissions before sharing any of these files. The [MIT licence](LICENSE) covers this code and documentation. No scroll imagery is distributed here.

## Verification and limits

```sh
python -m unittest -v test_editor test_fetch
```

The tests generate temporary inputs and simulate remote responses in memory. They exercise tile boundaries, depth previews, changed inputs, inconsistent TIFFs, reserved areas, overlapping edits, crop placement and every output level.

A separate local integration check used an existing 768 × 768 annotated window and a registered 109-plane surface from the [Vesuvius Challenge](https://scrollprize.org/data). Three overlapping 448 × 448 sessions replayed existing labels. The test deliberately left the lower-right 320 × 320 square untouched.

| Check | Result |
| --- | ---: |
| Decisions before removing repeats | 602,112 |
| Unique reviewed pixels | 487,424 |
| Ink / background | 80,674 / 406,750 |
| Unknown pixels retained | 102,400 |
| Differences from the expected full-resolution masks | 0 |

Reversing the input order produced identical label stores. A conflicting decision and a separate attempt to mark the reserved square were both rejected. These checks measure coordinate and label preservation. They do not measure ink detection accuracy or reviewer speed.

## Check the handoff to Villa

The [patch finder](https://github.com/ScrollPrize/villa/blob/f182f60bde294c50583515b7a1e97e44386af848/vesuvius/src/vesuvius/ink_detection/data/patch_finding_default.py#L65-L151) computes coverage from the bounding rectangle around positive ink marks. A patch with 100% reviewed background therefore has 0% ink coverage. An earlier editor configuration used a 5% cutoff, which dropped such patches. For earlier exports, set `patch_min_labeled_coverage` to `0.0` in the local dataset configuration. The paired masks need no changes.

With the same three reviews above, [Villa’s dataset loader](https://github.com/ScrollPrize/villa/blob/f182f60bde294c50583515b7a1e97e44386af848/vesuvius/src/vesuvius/ink_detection/data/dataset.py#L331-L374) produced these results with 17 × 128 × 128 patches and augmentation disabled. Counts of reviewed pixels are unions across overlapping windows.

| Editor configuration | Patches | Distinct reviewed pixels reached | Reviewed pixels missed |
| --- | ---: | ---: | ---: |
| Earlier 5% cutoff | 126 | 139,264 | 348,160 |
| Current 0% cutoff | 476 | 487,424 | 0 |

All 348,160 additional pixels were confirmed background in the replay. The trade-off is more computation and a different class balance. Of the 476 patches, 345 contained no positive ink. No withheld pixel was treated as supervised. With normalization disabled, all 476 image windows also matched the original CT values including boundary padding.

The compiled CPU reader and Villa’s TIFF converter were checked at [revision f182f60](https://github.com/ScrollPrize/villa/tree/f182f60bde294c50583515b7a1e97e44386af848). Every decoded voxel agreed across six levels for both masks in the replay and a separate two-click browser export. Tests exercised loading and loss preparation. No model was trained.

### Optional integration test

In a **separate** Python 3.14 environment with that Villa revision, its compiled `vc_reader`, PyTorch and ink training dependencies available, run the following from the editor repository. The test also imports NumPy, Pillow, tifffile and numcodecs. Keep Villa’s compatible versions of those packages. The editor-only requirements are for the standalone workflow.

```sh
python check_villa.py -v
```

This small CPU test writes artificial data to a temporary directory, builds a dataset and feeds two distant decisions through Villa’s loader and [loss preparation](https://github.com/ScrollPrize/villa/blob/f182f60bde294c50583515b7a1e97e44386af848/vesuvius/src/vesuvius/ink_detection/training/train.py#L170-L187). It checks that the ink and background logits receive gradients in opposite directions and that every ignored pixel receives zero gradient.

See the [ink detection tutorial](https://scrollprize.org/tutorial5), [Villa documentation](https://github.com/ScrollPrize/villa/blob/f182f60bde294c50583515b7a1e97e44386af848/vesuvius/docs/ink_detection.md#L544-L555) and [label format implementation](https://github.com/ScrollPrize/villa/blob/f182f60bde294c50583515b7a1e97e44386af848/vesuvius/src/vesuvius/ink_detection/label_zarr.py).
