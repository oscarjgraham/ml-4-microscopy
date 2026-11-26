from ml4microscopy.config import DATA_ROOT, OUTPUT_ROOT, OBJECTIVES, CHANNEL_NAMES, Z_PADDING
from ml4microscopy.utils import *
from ml4microscopy.io import *
from ml4microscopy.patches import *





def main():
    test_folder = DATA_ROOT / "patch_sets" / "test"
    vol_path = DATA_ROOT / "volumes" / "12xObj_NeuN_stack_slices_0-156.tif"

    
    patch_id = 120
    for z in range(0, 157, ):
        for y in range(4500, 6500, 800):
            for x in range(4250, 4251):
                patch = create_patch(vol_path,
                                     z_range=(z, z+40), 
                                     y_range=(y, y+900),
                                     x_range=(x, x+1))[0]
                
                out_path = test_folder / f"patch_{patch_id:04d}_z{z}_y{y}_x{x}.tif"
                tifffile.imwrite(out_path, patch, photometric="minisblack")
                patch_id +=1
                
                

if __name__ == "__main__":
    main()

                
                