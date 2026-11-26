from ml4microscopy.config import DATA_ROOT, OUTPUT_ROOT, OBJECTIVES, CHANNEL_NAMES, Z_PADDING
from ml4microscopy.utils import *
from ml4microscopy.io import *
from ml4microscopy.patches import *

from cellpose import models, io





def main():
    test_folder = DATA_ROOT / "patch_sets" / "test"
    gpu = core.use_gpu()
    model = models.CellposeModel(gpu=gpu, model="cpsam")

def surface_area(region_mask)

    
                

if __name__ == "__main__":
    main()

                
                