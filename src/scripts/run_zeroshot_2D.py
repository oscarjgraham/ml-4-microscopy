#!/usr/bin/env python3
"""
Zero-shot 2D NeuN segmentation -- sanity check.

Runs a *stock* (no fine-tuning) Cellpose-SAM model per Z-slice with a fixed
physical nucleus diameter (default 8 um, converted to pixels per objective).

  4x  : 8 um / 0.98 um/px  ~=  8.2 px
  12x : 8 um / 0.22 um/px  ~= 36.4 px

2D per-slice like the paper baseline (so a nucleus spanning N slices -> N
labels); `--stitch` adds z-linking if you want pseudo-3D instances. Keeps BOTH
masks and centroids.

Per patch and objective, writes into data/patches/<id>/seg/:
    <obj>_NeuN_cpsam2d_masks.tif        (Z, Y, X) label volume
    <obj>_NeuN_cpsam2d_centroids.npy    (N, 3) float32 [z, y, x]
    <obj>_NeuN_cpsam2d_centroids.csv    label, z, y, x, n_voxels

Usage (needs the `cellpose4` env):
    PY=/home/lpxfd2/.conda/envs/cellpose4/bin/python
    $PY run_zeroshot_2d.py                          # all patches, 4x + 12x, stock cpsam, 8 um
    $PY run_zeroshot_2d.py --objectives 12xobj
    $PY run_zeroshot_2d.py --diameter-um 10
    $PY run_zeroshot_2d.py --model ../3D_from_Qija/training/models/cpsam_YX   # A/B vs the fine-tune
    $PY run_zeroshot_2d.py --stitch 0.5             # link across z
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import tifffile
import yaml
from skimage.measure import regionprops

PATCH_ROOT = Path("/data/WT_bioimaging/WT_LSM_cell_morphology_extraction/data/patches")
OBJECTIVES = ("4xobj", "12xobj")
NEUN_CHANNEL_NAME = "NeuN"

FLOW_THRESHOLD = 0.4
CELLPROB_THRESHOLD = 0.0
MIN_INTENSITY = 500

_MODEL = None


def get_model(spec: str | None, gpu: bool):
    global _MODEL
    if _MODEL is None:
        from cellpose import models
        if spec in (None, "cpsam", "sam"):
            print(f"Loading stock Cellpose-SAM (gpu={gpu})")
            _MODEL = models.CellposeModel(gpu=gpu)
        else:
            print(f"Loading model: {spec} (gpu={gpu})")
            _MODEL = models.CellposeModel(gpu=gpu, pretrained_model=str(Path(spec).expanduser()))
    return _MODEL


def load_meta(patch_dir: Path) -> dict:
    with open(patch_dir / "meta.yaml") as f:
        return yaml.safe_load(f)


def load_neun(patch_dir: Path, objective: str):
    meta = load_meta(patch_dir)
    ci = meta["channels"].index(NEUN_CHANNEL_NAME)
    stack = tifffile.imread(patch_dir / f"{objective}.tif")
    vol = stack[:, ci] if stack.ndim == 4 else stack
    vx, vy, vz = meta[objective]["voxel_size_um"]          # [x, y, z]
    return np.ascontiguousarray(vol), (vx, vy, vz)


def iter_patches(patch_ids):
    if patch_ids:
        for pid in patch_ids:
            d = PATCH_ROOT / pid
            if not d.is_dir():
                raise FileNotFoundError(d)
            yield d
        return
    for d in sorted(PATCH_ROOT.iterdir()):
        if d.is_dir() and (d / "meta.yaml").exists():
            yield d


def write_seg_meta(patch_dir: Path, objective: str, entry: dict) -> None:
    path = patch_dir / "seg" / "seg_meta.yaml"
    meta = yaml.safe_load(open(path)) or {} if path.exists() else {}
    meta.setdefault(objective, {}).update(entry)
    with open(path, "w") as f:
        yaml.safe_dump(meta, f, sort_keys=False)


def run_2d(model, vol, diam_px, stitch, flow_th, cellprob_th):
    kw = dict(diameter=diam_px, flow_threshold=flow_th, cellprob_threshold=cellprob_th)
    if stitch and stitch > 0:
        masks, _, _ = model.eval(vol, z_axis=0, do_3D=False, stitch_threshold=stitch, **kw)
        return np.asarray(masks).astype(np.uint32)
    # plain 2D per slice, stacked with globally-unique labels
    out, _, _ = model.eval([vol[z] for z in range(vol.shape[0])], **kw)
    vol_mask = np.zeros(vol.shape, np.uint32)
    for z, m in enumerate(out):
        m = m.astype(np.uint32)
        if m.max():
            m[m > 0] += vol_mask.max()
        vol_mask[z] = m
    return vol_mask


def segment_patch(patch_dir, objective, model_spec, gpu, diam_um, stitch, overwrite,
                  flow_th, cellprob_th):
    out = patch_dir / "seg"
    out.mkdir(exist_ok=True)
    mask_path = out / f"{objective}_NeuN_cpsam2d_masks.tif"
    npy_path = out / f"{objective}_NeuN_cpsam2d_centroids.npy"
    csv_path = out / f"{objective}_NeuN_cpsam2d_centroids.csv"

    if not (patch_dir / f"{objective}.tif").exists():
        print(f"  [{objective}] no tif, skipping")
        return
    if mask_path.exists() and not overwrite:
        print(f"  [{objective}] exists, skipping (use --overwrite)")
        return

    vol, (vx, vy, vz) = load_neun(patch_dir, objective)
    diam_px = diam_um / vx
    print(f"  [{objective}] NeuN {vol.shape}  diameter {diam_um} um = {diam_px:.1f} px")

    if int(vol.max()) < MIN_INTENSITY:
        print(f"  [{objective}] max {vol.max()} < {MIN_INTENSITY}; empty result")
        masks = np.zeros(vol.shape, np.uint32)
    else:
        model = get_model(model_spec, gpu)
        masks = run_2d(model, vol, diam_px, stitch, flow_th, cellprob_th)

    props = regionprops(masks) if masks.max() else []
    centroids = np.array([p.centroid for p in props], dtype=np.float32).reshape(-1, 3)

    if masks.max() < np.iinfo(np.uint16).max:
        tifffile.imwrite(mask_path, masks.astype(np.uint16), imagej=True, metadata={"axes": "ZYX"})
    else:
        tifffile.imwrite(mask_path, masks.astype(np.uint32))
    np.save(npy_path, centroids)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "z", "y", "x", "n_voxels"])
        for p in props:
            cz, cy, cx = p.centroid
            w.writerow([p.label, f"{cz:.3f}", f"{cy:.3f}", f"{cx:.3f}", int(p.area)])

    write_seg_meta(patch_dir, objective, {"neun_cpsam2d": {
        "model": model_spec or "cpsam",
        "mode": f"stitch{stitch}" if stitch else "2d_per_slice",
        "diameter_um": diam_um,
        "diameter_px": round(diam_px, 2),
        "flow_threshold": flow_th,
        "cellprob_threshold": cellprob_th,
        "n_labels": int(masks.max()),
        "n_centroids": len(props),
        "masks": mask_path.name,
        "centroids_npy": npy_path.name,
        "centroids_csv": csv_path.name,
    }})
    print(f"  [{objective}] {int(masks.max())} labels, {len(props)} centroids -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patches", nargs="*", default=None)
    ap.add_argument("--objectives", nargs="*", default=list(OBJECTIVES), choices=list(OBJECTIVES))
    ap.add_argument("--model", default="cpsam", help="cpsam (default) | /path/to/model")
    ap.add_argument("--diameter-um", type=float, default=8.0)
    ap.add_argument("--stitch", type=float, default=0.0, help="stitch_threshold for z-linking (0 = off)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--flow-threshold", type=float, default=FLOW_THRESHOLD)
    ap.add_argument("--cellprob-threshold", type=float, default=CELLPROB_THRESHOLD)
    args = ap.parse_args()

    for patch_dir in iter_patches(args.patches):
        print(f"\n{patch_dir.name}")
        for objective in args.objectives:
            segment_patch(patch_dir, objective, args.model, not args.cpu, args.diameter_um,
                          args.stitch, args.overwrite, args.flow_threshold, args.cellprob_threshold)


if __name__ == "__main__":
    main()