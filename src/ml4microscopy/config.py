import os
from dotenv import load_dotenv
from pathlib import Path


load_dotenv()
DATA_ROOT = Path(os.environ["DATA_ROOT"])
OUTPUT_ROOT = Path(os.environ["OUTPUT_ROOT"])


OBJECTIVES = ["4xObj", "12xObj"]
CHANNEL_NAMES = ["NeuN", "GFAP"]
Z_PADDING = {"4xObj": 2, "12xObj": 3}
CELL_DIAM_UM = 8