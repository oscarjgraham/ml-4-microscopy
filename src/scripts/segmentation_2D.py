from create_stack import load_section

import numpy as np
import tifffile
from collections.abc import Iterator


from pathlib import Path
import os
from dotenv import load_dotenv

from cellpose import io, models, core
from skimage.measure import regionprops

load_dotenv()
DATA_ROOT = Path(os.environ["DATA_ROOT"])
OUTPUT_ROOT = Path(os.environ["OUTPUT_ROOT"])

FLOW_THRESHOLD = 0.4
CELLPROB_THRESHOLD = 0.0
MIN_INTENSITY = 500

DIAM_UM = 10

_MODEL = None


def get_model(gpu: bool):
    global _MODEL
    if _MODEL is None:
        _MODEL = models.CellposeModel(gpu=gpu, model_type="cpsam")
        print("GPU Available:", gpu)
    return _MODEL




# def segment_2D(vol, vox_dims, out_dir, gpu, diam_um, flow_th, cell_prob_th):
    
#     out_path = out_dir / f"mask_test"
    
    
#     diam_px = diam_um / vox_dims[0]

#     model = get_model(gpu=True)
#     masks, _, _ = model.eval(vol, z_axis=0, do_3D=False, diameter=diam_px)

#     if masks.max() < np.iinfo(np.uint16).max:
#         tifffile.imwrite(out_path, masks.astype(np.uint16), metadata={"axes": "ZYX"})
#     else:
#         tifffile.imwrite(out_path, masks.astype(np.uint32))
    
#     return np.asarray(masks).astype(np.uint32)

def segment_2D(img, px_um_xy, out_dir, gpu, diam_um, flow_th, cellprob_th):
    assert img.ndim == 2, f"expected (Y, X), got {img.shape}"
    diam_px = diam_um / px_um_xy
    print(f"diameter {diam_um} um = {diam_px:.1f} px")   # expect ~36 at 12x

    model = get_model(gpu)
    masks, _, _ = model.eval(np.ascontiguousarray(img), diameter=diam_px,
                             flow_threshold=flow_th, cellprob_threshold=cellprob_th)


    tifffile.imwrite(out_dir / "mask_test.tif", masks.astype(np.uint16))
    
    return masks.astype(np.uint32)



def main():

    out_dir = OUTPUT_ROOT / "test"
    diam_um = DIAM_UM
    flow_th = FLOW_THRESHOLD
    cell_prob_th = CELLPROB_THRESHOLD

    whole_section, vox_dims = load_section(DATA_ROOT, "NeuN", "12xObj", 100)
    patch = whole_section[2000:4000, 2000:4000]
    
    mask = segment_2D(patch, 0.2167, out_dir, True, diam_um, flow_th, cell_prob_th)

    

if __name__ == "__main__":
    main()