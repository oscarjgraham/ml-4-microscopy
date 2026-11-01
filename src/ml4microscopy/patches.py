import numpy as np
import tifffile
from collections.abc import Iterator

from pathlib import Path
import os
from dotenv import load_dotenv


from ml4microscopy.config import DATA_ROOT, OUTPUT_ROOT, OBJECTIVES, CHANNEL_NAMES, Z_PADDING
from ml4microscopy.io import *



def create_patch(vol_path: str | Path,
                 x_range: tuple = None,
                 y_range: tuple = None,
                 z_range: tuple = None) -> np.ndarray:
    """Lazily loads the full tissue volume and """

    volume = tifffile.imread(vol_path, aszarr=True)
    z = zarr.open(volume, mode="r")

    crop = z[z_range[0]:z_range[1], y_range[0]:y_range[1], x_range[0]:x_range[1]]

    return crop


def main():
    vol_path = DATA_ROOT / "volumes" / "12xObj_NeuN_stack_slices_0-156.tif"
    patch = create_patch(vol_path, (0, 10), (0, 10), (0, 10))
    print(type(patch))
    print(patch.shape)

if __name__ == "__main__":
    main()

    

    