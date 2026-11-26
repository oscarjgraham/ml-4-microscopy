import tifffile
from ml4microscopy.config import DATA_ROOT, OUTPUT_ROOT, OBJECTIVES, CHANNEL_NAMES, Z_PADDING
from skimage.measure import regionprops, regionprops_table, marching_cubes, mesh_surface_area
from scipy.ndimage import gaussian_filter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

def make_sphericity(voxel_spacing, sigma=1.0):
    spacing = np.asarray(voxel_spacing, dtype=float)
    sigma_vox = sigma / spacing # Same physical blur in um along each axis

    def sphericity(region_mask):

        m = np.pad(region_mask, 3).astype(np.float32)
        smoothed = gaussian_filter(m.astype(np.float32), sigma=sigma_vox)
        try:
            verts, faces, _, _ = marching_cubes(smoothed, level=0.5, spacing=voxel_spacing)
        except(ValueError, RuntimeError): # cell disappeared after smoothing
            return np.nan
            
        surface_area = mesh_surface_area(verts, faces)

        # --- Spend some more time understanding this ---
        v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        vol = abs(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum()) / 6
        # -----------------------------------------------
        
        return ((np.pi**(1/3) * (6*vol)**(2/3))/surface_area)
    return sphericity




def identify_single_slices(df):
    z_extent = df["bbox-3"]-df["bbox-0"]
    df["single_slice"] = z_extent == 1
    df.loc[df["single_slice"], "solidity"] = np.nan
    return df


def sphericity_histogram(df, cfg, out_dir):
    s = df.loc[~df["single_slice"], "sphericity"].dropna()

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(s, bins=np.linspace(0, 1.05, 43), color="steelblue", edgecolor="white")
    ax.axvline(1.0, color="k", ls="--", lw=1, label="perfect sphere")
    ax.axvline(s.median(), color="tab:orange", lw=1.5, label=f"median = {s.median():.2f}")
    ax.set_xlabel("Sphericity Ψ")
    ax.set_ylabel("Number of cells")
    ax.set_title(f"Sphericity (n = {len(s)})")
    ax.legend()
    plt.tight_layout()

    fig_name = out_dir / f"sphericity.png"
    plt.savefig(fig_name, format="png")



def major_axis_lengths(df):
    ev = np.sort(df[["inertia_tensor_eigvals-0",
                 "inertia_tensor_eigvals-1",
                 "inertia_tensor_eigvals-2"]].to_numpy(), axis=1)[:, ::-1] # sorts the eigenvalues to be in descending order

    I1, I2, I3 = ev[:, 0], ev[:, 1], ev[:, 2]
    
    df["L_major"] = np.sqrt(np.clip((10 * (I1 + I2 - I3)), 0, None)) # clipping prevents square rooting og -ve numbers resulting in NaN
    df["L_mid"] = np.sqrt(np.clip((10 * (I1 - I2 + I3)), 0, None))
    df["L_minor"] = np.sqrt(np.clip((10 * (-I1 + I2 + I3)), 0, None))
    return df


def compute_elongation_and_flatness(df):
    df["elongation"] = df["L_mid"] / df["L_major"]
    df["flatness"] = df["L_minor"] / df["L_mid"]
    
    t = 2 / 3   # Zingg's standard threshold for both ratios
    
    conditions = [
        (df["elongation"] >= t) & (df["flatness"] >= t),   # no long or short axis
        (df["elongation"] >= t) & (df["flatness"] <  t),   # one axis squashed
        (df["elongation"] <  t) & (df["flatness"] >= t),   # one axis stretched
        (df["elongation"] <  t) & (df["flatness"] <  t),   # stretched and squashed
    ]
    labels = ["spheroid", "disc", "column", "blade"]
    
    df["zingg_class"] = np.select(conditions, labels, default="undefined")
    return df


def zingg_diagram(df, cfg, out_dir):
    
    t = 2 / 3
    classes = ["spheroid", "disc", "column", "blade"]
    colours = {"spheroid": "tab:blue", "disc": "tab:orange",
               "column": "tab:green", "blade": "tab:red"}
    
    fig, ax = plt.subplots(figsize=(6, 6))
    
    for cls in classes:
        sub = df[df["zingg_class"] == cls]
        ax.scatter(sub["flatness"], sub["elongation"], s=8, alpha=0.6,
                   color=colours[cls], label=f"{cls} (n={len(sub)})")
    
    # Zingg threshold lines
    ax.axvline(t, color="k", lw=0.8)
    ax.axhline(t, color="k", lw=0.8)
    
    # class names in each quadrant
    ax.text(0.83, 0.83, "spheroid", ha="center", va="center", alpha=0.5)
    ax.text(0.83, 0.33, "disc",     ha="center", va="center", alpha=0.5)
    ax.text(0.33, 0.83, "column",   ha="center", va="center", alpha=0.5)
    ax.text(0.33, 0.33, "blade",    ha="center", va="center", alpha=0.5)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Elongation (L_mid / L_major)")
    ax.set_ylabel("Flatness (L_minor / L_mid)")
    ax.set_title("Zingg diagram")
    ax.legend(loc="lower right", markerscale=2, fontsize=8)
    
    plt.tight_layout()
    fig_name = out_dir / f"zingg_plot.png"
    plt.savefig(fig_name, format="png")




def z_elongation(df):
    T = df[[f"inertia_tensor-{i}-{j}" for i in range(3) for j in range(3)]].to_numpy().reshape(-1, 3, 3)

    w, v = np.linalg.eigh(T) # w: eigenvalues, v: eigenvectors
    
    long_axis = v[:, :, 0] # Smallest eigenvector for each region
    cos_z = np.abs(long_axis[:, 0])
    
    df["cos_z_long_ax"] = cos_z
    return df



def z_alignment_hist(df, cfg, out_dir):
    elongated_only = df[df["zingg_class"].isin(["column", "blade"])]
    z_align = np.abs(elongated_only["cos_z_long_ax"])
    bins=np.linspace(0, 1, 41)
    
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(z_align, bins=bins, color="steelblue", edgecolor="white")
    ax.axhline(len(z_align)/40, color="k", ls="--", lw=1, label="random orientation distribution")
    ax.axvline(z_align.median(), color="tab:orange", lw=1.5, label=f"median = {z_align.median():.2f}")
    ax.set_xlabel("|cos theta|")
    ax.set_ylabel("Number of cells")
    ax.set_title(f"Alignment in z (n = {len(z_align)})")
    ax.legend()
    plt.tight_layout()

    fig_name = out_dir / f"z_alignment.png"
    plt.savefig(fig_name, format="png")



def main():
    
    # in_path = DATA_ROOT / "patch_sets"/"seg_validation"

    # for f in 
    # out_dir = OUTPUT_ROOT / "test_figs" / "downsampling_factor-1_tiled_normalisation-0_cellprob_threshold--1.0_flow3D_smooth-0"
    # propfile = in_path / "props_downsampling_factor-1_tiled_normalisation-0_cellprob_threshold--1.0_flow3D_smooth-0.csv"

    # df = pd.read_csv(propfile)
    
    # first_row = df.iloc[0]
    # ds_fact = first_row["downsampling_factor"]
    # t_norm = first_row["tiled_normalisation"]
    # cp_th = first_row["cellprob_threshold"]
    # fl_3d = first_row["flow3D_smooth"]

    # cfg = [ds_fact, t_norm, cp_th, fl_3d]
    
    # df = identify_single_slices(df)
    # df = major_axis_lengths(df)
    # df = compute_elongation_and_flatness(df)
    # df = z_elongation(df)

    # sphericity_histogram(df, cfg, out_dir)
    # zingg_diagram(df, cfg, out_dir)
    # z_alignment_hist(df, cfg, out_dir)
    in_path = DATA_ROOT / "patch_sets" / "seg_validation"
    fig_root = OUTPUT_ROOT / "test_figs"
    
    for propfile in sorted(in_path.glob("props_*.csv")):
        tag = propfile.stem.removeprefix("props_")      # e.g. "downsampling_factor-1_tiled_normalisation-0_..."
        out_dir = fig_root / tag
        out_dir.mkdir(parents=True, exist_ok=True)      # create the folder if it doesn't exist
    
        df = pd.read_csv(propfile)
        if df.empty:
            print(f"Skipping {propfile.name}: no cells")
            continue
    
        first_row = df.iloc[0]
        cfg = [first_row["downsampling_factor"], first_row["tiled_normalisation"],
               first_row["cellprob_threshold"], first_row["flow3D_smooth"]]
    
        df = identify_single_slices(df)
        df = major_axis_lengths(df)
        df = compute_elongation_and_flatness(df)
        df = z_elongation(df)
    
        sphericity_histogram(df, cfg, out_dir)
        zingg_diagram(df, cfg, out_dir)
        z_alignment_hist(df, cfg, out_dir)
    
        print(f"Done: {tag}")
    
    


if __name__ == "__main__":
    main()





