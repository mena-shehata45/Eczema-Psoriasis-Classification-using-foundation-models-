# Extract raw tiles from WSI files based on indices
# Pipeline: Read indices → Read tiles from WSI → Save to tiles_raw/

import cv2
import numpy as np
import pandas as pd
import openslide
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from typing import Tuple, List

# =========================
# CONFIGURATION
# =========================

# Base = folder where this script lives
BASE_DIR = Path(__file__).resolve().parent
SLIDES_DIR = BASE_DIR / "internal_dataset" / "internal_dataset"
INDICES_DIR = BASE_DIR / "output" / "indices"
TILES_OUTPUT_DIR = BASE_DIR / "output" / "tiles_raw"  # raw extracted tiles (output)

# Random seed for reproducibility
RANDOM_SEED = 42
import random
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# =========================
# HELPER FUNCTIONS
# =========================

def read_tile_from_slide(slide, x: int, y: int, size: int) -> np.ndarray:
    """Read a tile from OpenSlide at level 0."""
    try:
        tile = slide.read_region((x, y), 0, (size, size))
        return np.array(tile.convert("RGB"))
    except Exception as e:
        print(f"    Error reading tile at ({x},{y}): {e}")
        return None

def is_tile_mostly_white(tile_rgb: np.ndarray, white_threshold: int = 240, percent_white: float = 0.5) -> bool:
    """Check if tile is mostly white (background)."""
    if tile_rgb is None or tile_rgb.size == 0:
        return True
    gray = cv2.cvtColor(tile_rgb, cv2.COLOR_RGB2GRAY)
    white_pixels = np.sum(gray > white_threshold)
    return (white_pixels / gray.size) > percent_white

# =========================
# EXTRACT TILES FROM SLIDES
# =========================

def extract_tiles_from_slide(slide_path: Path, index_csv: Path) -> int:
    """
    Extract all tiles from a slide based on index and save to disk.
    Returns number of tiles extracted.
    """
    slide_id = slide_path.stem
    slide = openslide.OpenSlide(str(slide_path))
    
    # Create output directory for this slide
    slide_tiles_dir = TILES_OUTPUT_DIR / slide_id
    slide_tiles_dir.mkdir(parents=True, exist_ok=True)
    
    # Read index
    df = pd.read_csv(index_csv)
    
    extracted = 0
    skipped = 0
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"  {slide_id}", leave=False):
        x, y = int(row['x']), int(row['y'])
        tile_size = int(row['tile_w'])
        
        # Read tile from slide
        tile_rgb = read_tile_from_slide(slide, x, y, tile_size)
        if tile_rgb is None or is_tile_mostly_white(tile_rgb):
            skipped += 1
            continue
        
        # Save raw tile to disk
        tile_filename = f"tile_{idx:06d}_x{int(x)}_y{int(y)}.png"
        tile_path = slide_tiles_dir / tile_filename
        Image.fromarray(tile_rgb).save(str(tile_path))
        
        extracted += 1
    
    slide.close()
    print(f"  {slide_id}: extracted {extracted} tiles (skipped {skipped} white tiles)")
    
    return extracted

# =========================
# MAIN PIPELINE
# =========================

def main():
    print("=" * 60)
    print("RAW TILE EXTRACTION PIPELINE")
    print("=" * 60)
    
    # Step 1: Create output directory
    print("\n[STEP 1] Creating output directory...")
    TILES_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Step 2: Extract tiles from all slides
    print("\n[STEP 2] Extracting tiles from slides...")
    total_extracted = 0
    
    for index_csv in sorted(INDICES_DIR.glob("*.csv")):
        slide_id = index_csv.stem
        slide_files = list(SLIDES_DIR.glob(f"{slide_id}.*"))
        if not slide_files:
            print(f"  Slide not found for {slide_id}")
            continue
        slide_path = slide_files[0]
        
        extracted = extract_tiles_from_slide(slide_path, index_csv)
        total_extracted += extracted
    
    print("\n" + "=" * 60)
    print("EXTRACTION COMPLETE!")
    print(f"Total tiles extracted: {total_extracted}")
    print(f"Output directory: {TILES_OUTPUT_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()
