import numpy as np
import tifffile
from collections.abc import Iterator

from pathlib import Path
import os
from dotenv import load_dotenv


from ml4microscopy.config import DATA_ROOT, OUTPUT_ROOT, OBJECTIVES, CHANNEL_NAMES, Z_PADDING
from ml4microscopy.io import *


def main():
    raw = DATA_ROOT / "raw"
    volumes = DATA_ROOT / "volumes"
    all_paths = get_section_paths(raw, "NeuN", "12xObj", 0, 156)
    all_sections = iter_sections(all_paths)
    shape, dtype = stack_info(all_paths, 0, 96)
    save_stack_as_tif(all_sections, shape, dtype, "NeuN", "12xObj", "0-156", volumes)




if __name__ == "__main__":
    main()