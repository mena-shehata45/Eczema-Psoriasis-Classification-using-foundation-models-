#!/usr/bin/env python3
"""
LIGHTWEIGHT, STAIN-LIKE AUGMENTATION FOR WSI TILES

Pipeline:
    input:  output/tiles_raw/<slide_id>/*.png           (raw tiles)
    output: output/augmented_data_light/{train,val,test}/<slide_id>/*.png

For each raw tile, we create 3 variants:
    - orig   : original tile
    - dark   : slightly darker (factor = 0.9)
    - bright : slightly brighter (factor = 1.1)

Total: 3x tiles per slide, with slide-level train/val/test split.
"""

import cv2
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import random

# =========================
#   PATHS & CONFIG
# =========================

BASE_DIR = Path(__file__).resolve().parent

# Input tiles: created by your "extract_raw_tiles" step
TILES_INPUT_DIR = BASE_DIR / "output" / "tiles_raw"

# Output augmented tiles
AUGMENTED_OUTPUT_DIR = BASE_DIR / "output" / "augmented_data_light"

# Data split ratios (per slide)
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

# Brightness factors (stain-like augmentation)
BRIGHTNESS_FACTORS = {
    "orig": 1.0,   # keep as is
    "dark": 0.9,   # slightly darker
    "bright": 1.1  # slightly brighter
}

# Reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# =========================
#   HELPER FUNCTIONS
# =========================

def adjust_brightness(tile_rgb: np.ndarray, factor: float) -> np.ndarray:
    """
    Change brightness by scaling the V channel in HSV.
    factor > 1.0 -> brighter, factor < 1.0 -> darker
    """
    tile_hsv = cv2.cvtColor(tile_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    tile_hsv[:, :, 2] = np.clip(tile_hsv[:, :, 2] * factor, 0, 255)
    return cv2.cvtColor(tile_hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def generate_lightweight_augmentations(tile_rgb: np.ndarray) -> dict:
    """
    Lightweight but useful augmentations for WSI tiles:
      - orig   : unchanged
      - dark   : slightly darker
      - bright : slightly brighter
    """
    augmentations = {}
    for name, factor in BRIGHTNESS_FACTORS.items():
        if factor == 1.0:
            augmentations[name] = tile_rgb
        else:
            augmentations[name] = adjust_brightness(tile_rgb, factor)
    return augmentations


def create_splits(all_slides: list[str]) -> dict[str, str]:
    """
    Create train/val/test splits at the SLIDE level.
    Each slide_id is assigned to exactly ONE split.
    """
    split_mapping: dict[str, str] = {}
    slides = all_slides.copy()
    random.shuffle(slides)

    for slide_id in slides:
        r = random.random()
        if r < TRAIN_RATIO:
            split = "train"
        elif r < (TRAIN_RATIO + VAL_RATIO):
            split = "val"
        else:
            split = "test"
        split_mapping[slide_id] = split

    return split_mapping


# =========================
#   MAIN AUGMENTATION
# =========================

def augment_tiles():
    """Process all tiles with brightness-based augmentation."""

    if not TILES_INPUT_DIR.exists():
        raise FileNotFoundError(f"Input tiles directory not found: {TILES_INPUT_DIR}")

    # Create base output directories
    for split in ["train", "val", "test"]:
        (AUGMENTED_OUTPUT_DIR / split).mkdir(parents=True, exist_ok=True)

    # All slide directories under tiles_raw
    slide_dirs = [d for d in TILES_INPUT_DIR.iterdir() if d.is_dir()]
    if not slide_dirs:
        raise FileNotFoundError(f"No slide directories found in {TILES_INPUT_DIR}")

    all_slides = [d.name for d in slide_dirs]
    split_mapping = create_splits(all_slides)

    print(f"Found {len(slide_dirs)} slides under {TILES_INPUT_DIR}")
    print("Slide-level split assignment:")
    for sid in sorted(all_slides):
        print(f"  {sid}: {split_mapping[sid]}")

    total_tiles_out = 0

    # Process each slide
    for slide_dir in tqdm(slide_dirs, desc="Processing slides"):
        slide_id = slide_dir.name
        split = split_mapping.get(slide_id, "train")

        # Create slide directory in its split
        split_slide_dir = AUGMENTED_OUTPUT_DIR / split / slide_id
        split_slide_dir.mkdir(parents=True, exist_ok=True)

        # All PNG tiles for this slide
        tile_files = sorted(slide_dir.glob("*.png"))
        if not tile_files:
            # no tiles, just skip this slide
            continue

        for tile_file in tile_files:
            # Load tile as RGB array
            tile_rgb = np.array(Image.open(tile_file).convert("RGB"))

            # Generate augmentations (orig/dark/bright)
            augmentations = generate_lightweight_augmentations(tile_rgb)

            # Save each augmented version
            for aug_name, aug_tile in augmentations.items():
                tile_id = f"{tile_file.stem}_{aug_name}"
                output_path = split_slide_dir / f"{tile_id}.png"
                Image.fromarray(aug_tile).save(str(output_path))

            total_tiles_out += len(augmentations)

    # Summary
    print(f"\n✓ Total augmented tiles created: {total_tiles_out}")
    print(f"✓ Output directory: {AUGMENTED_OUTPUT_DIR}")

    print("\nTile counts per split:")
    for split in ["train", "val", "test"]:
        split_dir = AUGMENTED_OUTPUT_DIR / split
        if not split_dir.exists():
            continue
        tile_count = sum(
            len(list(sd.glob("*.png")))
            for sd in split_dir.iterdir()
            if sd.is_dir()
        )
        slide_count = sum(1 for sd in split_dir.iterdir() if sd.is_dir())
        print(f"  {split}: {tile_count} tiles across {slide_count} slides")


# =========================
#       ENTRY POINT
# =========================

if __name__ == "__main__":
    print("╔════════════════════════════════════════════════════════════════╗")
    print("║   LIGHTWEIGHT AUGMENTATION (brightness, 3 versions per tile)   ║")
    print("╚════════════════════════════════════════════════════════════════╝")
    print(f"\nInput tiles : {TILES_INPUT_DIR}")
    print(f"Output tiles: {AUGMENTED_OUTPUT_DIR}")
    print("Augmentations per tile: 3 (orig, dark, bright)")
    print("")
    augment_tiles()
