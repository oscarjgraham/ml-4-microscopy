import numpy as np
import pandas as pd
import tifffile
import yaml
from collections.abc import Iterator
from itertools import product

from pathlib import Path
import os
import glob
from dotenv import load_dotenv


from ml4microscopy.config import DATA_ROOT, OUTPUT_ROOT, OBJECTIVES, CHANNEL_NAMES, Z_PADDING
from ml4microscopy.io import *


def load_dataset_meta() -> dict:
    with open(DATA_ROOT / "dataset.yaml") as f:
        return yaml.safe_load(f)

def load_patch_meta(patch_dir: Path) -> dict:
    with open(patch_dir / "patch_set.yaml") as f:
        return yaml.safe_load(f)


def px_to_um(px_coord, vox_dims):
    return np.multiply(px_coord, vox_dims)

def um_to_px(um_coord, vox_dims):
    return np.divide(um_coord, vox_dims)

def get_voxel_dims():
    data_meta = load_dataset_meta(data_meta_path)
    voxel_size_um = data_meta["volumes"][row["volume"]]["voxel_size_um"]

    return voxel_size_um
    

def create_patch(row: pd.Series) -> np.ndarray:
    """Lazily loads the full tissue volume and crops the desired subsection, then returns it as a numpy array"""
    
    centre = row[["centre_z_um", "centre_y_um", "centre_x_um"]].to_numpy(dtype=float)
    size = row[["size_z_um", "size_y_um", "size_x_um"]].to_numpy(dtype=float)

    data_meta = load_dataset_meta()
    voxel_size_um = data_meta["volumes"][row["volume"]]["voxel_size_um"]

    ref_vol = row["volume"]
    vol_path = DATA_ROOT / "volumes" / data_meta["volumes"][ref_vol]["path"]

    c_px = centre / voxel_size_um 
    s_px = np.maximum(1, np.round(size / voxel_size_um)).astype(int) # never fewer than 1 voxel
    
    volume = tifffile.imread(vol_path, aszarr=True)
    z_arr = zarr.open(volume, mode="r")

    start = np.round(c_px - (s_px - 1) / 2).astype(int)
    stop = start + s_px
    crop = z_arr[tuple(slice(a, b) for a, b in zip(start, stop))]

    return crop


def compute_volume_extent(volume: str) -> list:
    dataset_meta = load_dataset_meta()
    shape = dataset_meta["volumes"][volume]["shape"]
    vox_size_um = dataset_meta["volumes"][volume]["voxel_size_um"]
    return np.multiply(shape, vox_size_um)


def generate_manifest(patch_set_path):
    patch_meta = load_patch_meta(patch_set_path)
    
    size = np.array(patch_meta["patch"]["size_um"])
    step = np.array(patch_meta["sampling"]["step_um"])
    r = patch_meta["sampling"]["region_um"]
    start = np.array([r["z"][0], r["y"][0], r["x"][0]])
    stop = np.array([r["z"][1], r["y"][1], r["x"][1]])

    # number of complete patches that lie within the region
    counts = np.floor((stop - start - size) / step + 1e-9).astype(int) + 1

    # patch centres along each axis
    axes = [start[a] + size[a]/2 + step[a] * np.arange(counts[a]) for a in range(3)]

    volume = patch_meta["coordinates"]["reference_volume"]
    rows = [
        {
            "patch_id": f"p{i:05d}",
            "centre_z_um": cz, "centre_y_um": cy, "centre_x_um": cx,
            "size_z_um": size[0], "size_y_um": size[1], "size_x_um": size[2],
            "volume": volume,
        }
        for i, (cz, cy, cx) in enumerate(product(*axes))
    ]
    manifest = pd.DataFrame(rows)
    manifest.set_index("patch_id")

    manifest.to_csv(patch_set_path / "manifest.csv")
    
    return manifest
    



def main():
    patch_set_path = DATA_ROOT / "patch_sets/2D_patches12x_z90-114_5um"
    manifest = generate_manifest(patch_set_path)


if __name__ == "__main__":
    main()

    

    