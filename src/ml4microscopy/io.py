import numpy as np
import tifffile
import zarr
from collections.abc import Iterator
from pathlib import Path

from ml4microscopy.config import DATA_ROOT, OUTPUT_ROOT, OBJECTIVES, CHANNEL_NAMES, Z_PADDING
from ml4microscopy.utils import *


def get_section_paths(dir_path: str | Path,
                    channel: str,
                    objective: str,
                    z_min: int,
                    z_max: int) -> list[str]:
    valid_section(channel, objective)

    folder = Path(dir_path) / f"{objective}_{channel}"
    
    path_list = []
    for z in range(z_min, z_max+1):
        z_tag = f"Z{z:0{Z_PADDING[objective]}d}"
        matches = list(folder.glob(f"*{z_tag}*"))

        if not matches:
            raise FileNotFoundError(f"No file matching {z_tag} in {folder}")
        if len(matches) > 1:
            raise ValueError(f"Expected one file for {z_tag} in {folder}, found {len(matches)}: {matches}")

        path_list.append(matches[0])

    return path_list


# def load_section(file_path: str | Path,
#                  channel: str,
#                  objective: str,
#                  z_plane: int) -> np.ndarray:
#     """Loads a single Z plane from the data root and returns them as a"""

#     arr = tifffile.imread(file_path)
    
#     return np.ascontiguousarray(arr)


def iter_sections(section_paths: list[Path]) -> Iterator[np.ndarray]:
    """Loads multiple full sections and returns them as a stacked 3D array. Instead of loading every section into RAM at once, uses a generator to yield sections z_min to z_max one at a time."""

    for path in section_paths:
        yield tifffile.imread(path)
 
    

def stack_info(section_paths: str | Path,
               z_min: int,
               z_max: int) -> tuple[tuple, np.dtype]:
    """Return the (Z, Y, X) shape and dtype that the full stack will have."""
    if z_min > z_max:
        raise ValueError(f"z_min ({z_min}) must be <= z_max ({z_max})")
    first = tifffile.imread(section_paths[0])
    return (z_max - z_min + 1, *first.shape), first.dtype
    


def iter_tiles(section_iterator, tile=(256, 256)):
    th, tw = tile
    for section in section_iterator:
        h, w = section.shape
        for y in range(0, h, th):
            for x in range(0, w, tw):
                t = section[y:y+th, x:x+tw]
                if t.shape != tile:
                    t = np.pad(t, ((0, th - t.shape[0]), (0, tw - t.shape[1])))
                yield t


def save_stack_as_tif(section_iterator: Iterator[np.ndarray],
                      shape: tuple[int, int ,int],
                      dtype: np.dtype,
                      channel: str,
                      objective: str,
                      slices: str | None = None,
                      output_dir: str | Path = OUTPUT_ROOT):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"_slices_{slices}" if slices else ""
    out_path = output_dir / f"{objective}_{channel}_stack{suffix}.tif"

    tile_iterator = iter_tiles(section_iterator)

    with tifffile.TiffWriter(out_path, bigtiff=True) as tw:
            tw.write(tile_iterator,
                     shape=shape,
                     dtype=dtype,
                     tile=(256, 256),
                     photometric="minisblack",
                     metadata={"axes": "ZYX"})

    with tifffile.TiffFile(out_path) as tif:
        print(len(tif.series), tif.series[0].shape)   # want: 1, (Z, Y, X)
        print(tif.pages[0].is_tiled, tif.pages[0].tile)
    
    return out_path