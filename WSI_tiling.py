# One-file MVP: load WSIs -> thumbnail tissue mask -> tiling -> (optional) stain norm samples -> CSV index
# Edit the constants below to match your machine.

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import cv2
import openslide
from tqdm import tqdm
import warnings

from pathlib import Path
import os

# Base directory = this script's folder
BASE_DIR = Path(__file__).resolve().parent

# Folder with your internal slides (tiffs) inside the project
SLIDES_DIR  = BASE_DIR / "internal_dataset" / "internal_dataset"   # nested folder structure
SLIDES_GLOB = "*.tiff"

# Output folder inside the project
OUT_DIR = BASE_DIR / "output"

TILE_SIZE           = 512                     # tile width/height at level-0
STRIDE              = 512                     # step between tiles
TISSUE_THRESHOLD    = 0.60                    # keep tile if >= 60% tissue (by thumbnail mask)
TARGET_MPP          = 0.5                     # informational only in this MVP

SAVE_HDF5           = False                    # if True, save index as HDF5; else CSV
STAIN_NORM_METHOD   = "macenko"              # "off", "macenko", or "vahadane"
STAIN_REF_PATH      = None                      # Path to reference image for global stain fit (or None)
SAMPLE_TILES        = 16                          # number of sample tiles to save for QA when stain-norm enabled
BLUR_KSIZE          = 5

def make_tissue_mask(slide: openslide.OpenSlide, max_side=2048):
    # creating a thumbnail  
    W, H = slide.dimensions
    scale = max_side / max(W, H)
    tw, th = int(W * scale), int(H * scale)
    thumb = slide.get_thumbnail((tw, th)).convert("RGB")
    arr = np.array(thumb)
    
    #converting to HSV and thresholding s using Otsu method
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    s = hsv[:, :, 1]

    # median blur 
    if BLUR_KSIZE and BLUR_KSIZE >= 3 and BLUR_KSIZE % 2 == 1:
        s_blur = cv2.medianBlur(s, BLUR_KSIZE)
    else:
        s_blur = s
        
        
    _, binmask = cv2.threshold(s_blur, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    mask = (binmask > 0).astype(np.uint8)  # 1 for tissue, 0 for background

    #filling small holes
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8), iterations=2)
    return mask, scale, (tw, th), thumb

def foreground_fraction(mask_thumb: np.ndarray, x0: int, y0: int, tile_w: int, tile_h: int, scale: float):
    xs, ys = int(x0 * scale), int(y0 * scale)
    tws, ths = int(tile_w * scale), int(tile_h * scale)
    ys2, xs2 = max(0, ys), max(0, xs)
    tile = mask_thumb[ys2:ys2+ths, xs2:xs2+tws]
    if tile.size == 0:
        return 0.0
    return float(tile.mean())

# if fraction of tissue more than 60% then keep it else discard the tile
def get_valid_tile(slide, mask_thumb, x, y, size, scale, threshold=0.6):
    if foreground_fraction(mask_thumb, x, y, size, size, scale) >= threshold:
        return read_tile(slide, x, y, size)
    return None

def read_tile(slide, x, y, size):
    """Read a TILE_SIZE x TILE_SIZE patch from level-0 and return as RGB PIL.Image."""
    return slide.read_region((int(x), int(y)), 0, (int(size), int(size))).convert("RGB")

def ensure_dir(dir_path: Path):
    dir_path.mkdir(parents=True, exist_ok=True)
    
#stain normalization
def load_stain_normalizer(method: str, ref_path: Path | None):
    """Try to load Macenko/Vahadane from tiatoolbox; return a normalizer or None (no-op)."""
    if method == "off":
        return None
    try:
        from tiatoolbox.tools.stainnorm import MacenkoNormalizer, VahadaneNormalizer
    except Exception as e:
        warnings.warn(f"[stain-norm] tiatoolbox not available ({e}). Proceeding without normalization.")
        return None

    norm = MacenkoNormalizer() if method == "macenko" else VahadaneNormalizer()
    if ref_path and ref_path.exists():
        ref = Image.open(ref_path).convert("RGB")
        norm.fit(np.array(ref))
        norm._fitted = True
    else:
        # fallback: fit per tile (still helpful, but not true global normalization)
        norm._fitted = False
    return norm

def apply_stain_norm(norm, tile_rgb: np.ndarray):
    if norm is None:
        return tile_rgb
    try:
        if not getattr(norm, "_fitted", True):
            norm.fit(tile_rgb)
        out = norm.transform(tile_rgb)
        norm._fitted = True
        return out
    except Exception:
        # be robust: if normalization fails for a tile, return original
        return tile_rgb

def save_normalized_samples(slide, df: pd.DataFrame, norm, out_dir: Path, sample_n=16):
    """Save N normalized tile PNGs to quickly inspect color normalization results."""
    if sample_n <= 0 or df.empty:
        return
    ensure_dir(out_dir)
    idx = np.linspace(0, len(df)-1, num=min(sample_n, len(df)), dtype=int)
    for i, ridx in enumerate(idx):
        r = df.iloc[ridx]
        tile = read_tile(slide, r.x, r.y, r.tile_w)
        arr = np.array(tile)
        arr = apply_stain_norm(norm, arr)
        Image.fromarray(arr).save(out_dir / f"sample_{i:02d}_x{int(r.x)}_y{int(r.y)}.png")

#either HDF5 or CSV
def write_index_csv(out_csv: Path, rows: list[tuple]):
    df = pd.DataFrame(rows, columns=["x","y","tile_w","tile_h","target_mpp","tissue_pct"])
    ensure_dir(out_csv.parent)
    df.to_csv(out_csv, index=False)
    return df

def write_index_hdf5(out_h5: Path, df: pd.DataFrame):
    import h5py
    ensure_dir(out_h5.parent)
    with h5py.File(out_h5, "w") as h5:
        h5.create_dataset("coords", data=df[["x","y"]].to_numpy(np.int32))
        h5.create_dataset("tissue_pct", data=df["tissue_pct"].to_numpy(np.float32))
        h5.attrs["tile_w"] = int(df["tile_w"].iloc[0]) if len(df) else 0
        h5.attrs["tile_h"] = int(df["tile_h"].iloc[0]) if len(df) else 0
        h5.attrs["target_mpp"] = float(df["target_mpp"].iloc[0]) if len(df) else 0.0


# our main pipeline
def process_slide(slide_path: Path):
    slide_id = slide_path.stem
    out_idx = OUT_DIR / "indices"
    out_qa  = OUT_DIR / "qa" / slide_id

    slide = openslide.OpenSlide(str(slide_path))

    # 1) Thumbnail + tissue mask
    mask_thumb, scale, (tw, th), thumb = make_tissue_mask(slide, max_side=2048)

    # 2) Grid over level-0, compute tissue fraction, keep tiles above threshold
    W, H = slide.dimensions
    kept = []
    for y in range(0, H - TILE_SIZE + 1, STRIDE):
        for x in range(0, W - TILE_SIZE + 1, STRIDE):
            fg = foreground_fraction(mask_thumb, x, y, TILE_SIZE, TILE_SIZE, scale)
            if fg >= TISSUE_THRESHOLD:
                kept.append((x, y, TILE_SIZE, TILE_SIZE, TARGET_MPP, fg))

    #either HDF5 or CSV
    if SAVE_HDF5:
        df = pd.DataFrame(kept, columns=["x","y","tile_w","tile_h","target_mpp","tissue_pct"])
        write_index_hdf5(out_idx / f"{slide_id}.h5", df)
    else:
        df = write_index_csv(out_idx / f"{slide_id}.csv", kept)

    # stain normalization 
    norm = load_stain_normalizer(STAIN_NORM_METHOD, STAIN_REF_PATH)
    if norm is not None:
        save_normalized_samples(slide, df, norm, out_qa / "normalized_samples", sample_n=SAMPLE_TILES)

    slide.close()
    print(f"[{slide_id}] kept {len(df)} tiles  ->  {('HDF5' if SAVE_HDF5 else 'CSV')} written")

def main():
    ensure_dir(OUT_DIR)
    slide_paths = sorted(SLIDES_DIR.glob(SLIDES_GLOB))
    if not slide_paths:
        raise FileNotFoundError(f"No slides match: {SLIDES_DIR}/{SLIDES_GLOB}")
    print(f"Found {len(slide_paths)} slides in {SLIDES_DIR}")
    for sp in slide_paths:
        print(f"-> Processing {sp.name}")
        process_slide(sp)

if __name__ == "__main__":
    main()

