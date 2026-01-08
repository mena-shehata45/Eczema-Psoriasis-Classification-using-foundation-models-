# Augmentation, splitting, and validation pipeline for pre-extracted tiles
# Pipeline: Load tiles from tiles_raw -> Apply stain normalization -> Apply augmentations -> Split & organize -> Validate

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import random
import matplotlib.pyplot as plt
from typing import Tuple, List

# =========================
# CONFIGURATION
# =========================

# Base = folder where this script lives
BASE_DIR = Path(__file__).resolve().parent
TILES_INPUT_DIR = BASE_DIR / "output" / "tiles_raw"  # raw extracted tiles (from WSI_tiling.py)
AUGMENTED_OUTPUT_DIR = BASE_DIR / "output" / "augmented_data"  # final output with splits

# Data split ratios (per slide)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Stain normalization settings
STAIN_NORM_METHOD = "macenko"  # "off", "macenko", or "vahadane"
STAIN_REF_PATH = None  # Set to reference image path if you have one

# Augmentation settings
ENABLE_AUGMENTATION = True
ROTATION_ANGLES = [90, 180, 270]  # rotate by these angles
ENABLE_FLIP = True  # horizontal/vertical flips
ENABLE_BRIGHTNESS = True
BRIGHTNESS_RANGE = (0.8, 1.2)

# Random seed for reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# =========================
# HELPER FUNCTIONS
# =========================

def load_stain_normalizer(method: str, ref_path: Path | None):
    """Load Macenko/Vahadane normalizer from tiatoolbox."""
    if method == "off":
        return None
    try:
        from tiatoolbox.tools.stainnorm import MacenkoNormalizer, VahadaneNormalizer
    except Exception as e:
        print(f"[stain-norm] tiatoolbox not available ({e}). Proceeding without normalization.")
        return None

    norm = MacenkoNormalizer() if method == "macenko" else VahadaneNormalizer()
    if ref_path and ref_path.exists():
        ref = Image.open(ref_path).convert("RGB")
        norm.fit(np.array(ref))
        norm._fitted = True
    else:
        norm._fitted = False
    return norm

def apply_stain_norm(norm, tile_rgb: np.ndarray):
    """Apply stain normalization to a single tile."""
    if norm is None:
        return tile_rgb
    try:
        if not getattr(norm, "_fitted", True):
            norm.fit(tile_rgb)
        out = norm.transform(tile_rgb)
        norm._fitted = True
        return out
    except Exception:
        return tile_rgb

# =========================
# AUGMENTATION FUNCTIONS
# =========================

def rotate_tile(tile_rgb: np.ndarray, angle: int) -> np.ndarray:
    """Rotate tile by given angle (90, 180, 270)."""
    k = angle // 90
    return np.rot90(tile_rgb, k)

def flip_tile_horizontal(tile_rgb: np.ndarray) -> np.ndarray:
    """Flip tile horizontally."""
    return cv2.flip(tile_rgb, 1)

def flip_tile_vertical(tile_rgb: np.ndarray) -> np.ndarray:
    """Flip tile vertically."""
    return cv2.flip(tile_rgb, 0)

def adjust_brightness(tile_rgb: np.ndarray, factor: float) -> np.ndarray:
    """Adjust tile brightness."""
    tile_hsv = cv2.cvtColor(tile_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    tile_hsv[:, :, 2] = np.clip(tile_hsv[:, :, 2] * factor, 0, 255)
    return cv2.cvtColor(tile_hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

def generate_augmentations(tile_rgb: np.ndarray, tile_id: str) -> dict:
    """
    Generate augmented versions of a tile.
    Returns dict: {augmentation_name: tile_array}
    """
    augmentations = {"original": tile_rgb}
    
    if not ENABLE_AUGMENTATION:
        return augmentations
    
    # Rotations
    for angle in ROTATION_ANGLES:
        aug_name = f"rot{angle}"
        augmentations[aug_name] = rotate_tile(tile_rgb, angle)
    
    # Flips
    if ENABLE_FLIP:
        augmentations["flip_h"] = flip_tile_horizontal(tile_rgb)
        augmentations["flip_v"] = flip_tile_vertical(tile_rgb)
        # Flip + rotate
        for angle in [90, 180, 270]:
            flipped = flip_tile_horizontal(tile_rgb)
            augmentations[f"flip_h_rot{angle}"] = rotate_tile(flipped, angle)
    
    # Brightness adjustments
    if ENABLE_BRIGHTNESS:
        for factor in BRIGHTNESS_RANGE:
            factor_str = f"{factor:.1f}".replace(".", "_")
            augmentations[f"brightness_{factor_str}"] = adjust_brightness(tile_rgb, factor)
    
    return augmentations

# =========================
# NORMALIZE & AUGMENT TILES
# =========================

def normalize_and_augment_tiles(stain_norm, split_mapping: dict) -> None:
    """
    Process all extracted tiles: normalize, augment, and save to split folders.
    split_mapping: {slide_id: "train"|"val"|"test"}
    """
    for split_dir in [AUGMENTED_OUTPUT_DIR / split for split in ["train", "val", "test"]]:
        split_dir.mkdir(parents=True, exist_ok=True)
    
    slide_dirs = [d for d in TILES_INPUT_DIR.iterdir() if d.is_dir()]
    
    for slide_dir in tqdm(slide_dirs, desc="Processing slides", position=0):
        slide_id = slide_dir.name
        tile_files = sorted(slide_dir.glob("*.png"))
        
        # Get the split for this entire slide
        split = split_mapping.get(slide_id, "train")
        
        # Create slide subdirectory in the assigned split
        (AUGMENTED_OUTPUT_DIR / split / slide_id).mkdir(parents=True, exist_ok=True)
        
        for tile_file in tqdm(tile_files, desc=f"  {slide_id}", leave=False):
            # Read raw tile
            tile_rgb = np.array(Image.open(tile_file))
            
            # Apply stain normalization
            tile_normalized = apply_stain_norm(stain_norm, tile_rgb)
            
            # Generate augmentations
            augmentations = generate_augmentations(tile_normalized, tile_file.stem)
            
            # Save augmented tiles to the assigned split
            for aug_name, aug_tile in augmentations.items():
                tile_id = f"{tile_file.stem}_{aug_name}"
                output_path = AUGMENTED_OUTPUT_DIR / split / slide_id / f"{tile_id}.png"
                Image.fromarray(aug_tile).save(str(output_path))

# =========================
# TRAIN/VAL/TEST SPLIT
# =========================

def create_splits(all_slide_dirs: list) -> dict:
    """
    Create train/val/test splits at the SLIDE level to avoid data leakage.
    Each slide (and therefore all its tiles) is assigned to a single split.

    all_slide_dirs: list of slide directory paths
    Returns: {slide_id: "train"|"val"|"test"}
    """
    split_mapping = {}
    
    slide_dirs = all_slide_dirs.copy()
    random.shuffle(slide_dirs)

    for slide_dir in slide_dirs:
        slide_id = slide_dir.name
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
# CREATE METADATA CSV
# =========================

def create_metadata_csv(stain_norm_method: str) -> None:
    """Create a metadata CSV for the entire dataset."""
    data = []
    
    for split_dir in [AUGMENTED_OUTPUT_DIR / split for split in ["train", "val", "test"]]:
        split_name = split_dir.name
        for slide_dir in split_dir.iterdir():
            if not slide_dir.is_dir():
                continue
            slide_id = slide_dir.name
            for tile_file in slide_dir.glob("*.png"):
                data.append({
                    "split": split_name,
                    "slide_id": slide_id,
                    "tile_path": str(tile_file),
                    "stain_norm": stain_norm_method,
                    "augmented": "original" not in tile_file.name
                })
    
    metadata_df = pd.DataFrame(data)
    metadata_csv = AUGMENTED_OUTPUT_DIR / "metadata.csv"
    metadata_df.to_csv(metadata_csv, index=False)
    print(f"\nMetadata saved: {metadata_csv}")
    print(f"Total tiles: {len(metadata_df)}")
    print(metadata_df["split"].value_counts())

# =========================
# QUALITY ASSURANCE & VALIDATION
# =========================

def verify_folder_structure() -> None:
    """Verify the output folder structure is correct."""
    print("\n" + "=" * 60)
    print("FOLDER STRUCTURE VERIFICATION")
    print("=" * 60)
    
    for split in ["train", "val", "test"]:
        split_dir = AUGMENTED_OUTPUT_DIR / split
        if not split_dir.exists():
            print(f"  {split}: NOT FOUND")
            continue
        
        slide_dirs = list(split_dir.iterdir())
        n_slides = len([d for d in slide_dirs if d.is_dir()])
        n_tiles = sum(len(list(d.glob("*.png"))) for d in slide_dirs if d.is_dir())
        
        print(f"  {split}: {n_slides} slides, {n_tiles} tiles")

def count_tiles_per_split() -> None:
    """Count tiles in each split and print statistics."""
    metadata_csv = AUGMENTED_OUTPUT_DIR / "metadata.csv"
    if not metadata_csv.exists():
        print("metadata.csv not found")
        return
    
    df = pd.read_csv(metadata_csv)
    
    print("\n" + "=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)
    
    print("\nTiles per split:")
    print(df["split"].value_counts())
    
    print("\nTiles per slide (top 10):")
    print(df.groupby("slide_id").size().sort_values(ascending=False).head(10))
    
    print("\nAugmentation types:")
    df["aug_type"] = df["tile_path"].str.extract(r"_(original|rot|flip|brightness|.*?)\.png$")[0]
    print(df["aug_type"].value_counts())
    
    print("\n" + "=" * 60)

def visualize_augmentations(slide_id: str, n_tiles: int = 4) -> None:
    """
    Visualize augmentations for a sample of tiles from a slide.
    Shows original + augmented versions side-by-side.
    """
    train_dir = AUGMENTED_OUTPUT_DIR / "train" / slide_id
    if not train_dir.exists():
        print(f"Slide {slide_id} not found in augmented data")
        return
    
    tile_files = sorted(train_dir.glob("*.png"))[:n_tiles]
    
    for tile_file in tile_files:
        # Extract base tile ID (without augmentation suffix)
        base_tile_id = tile_file.stem.rsplit("_", 1)[0]
        
        # Find all augmentations for this base tile
        all_variants = sorted(train_dir.glob(f"{base_tile_id}_*.png"))
        
        if len(all_variants) == 0:
            continue
        
        # Create figure with subplots
        n_cols = min(4, len(all_variants))
        n_rows = (len(all_variants) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
        axes = axes.flatten() if len(all_variants) > 1 else [axes]
        
        for idx, var_path in enumerate(all_variants):
            img = Image.open(var_path)
            aug_name = var_path.stem.split("_", 2)[-1]  # extract augmentation name
            
            axes[idx].imshow(img)
            axes[idx].set_title(aug_name, fontsize=10)
            axes[idx].axis("off")
        
        # Hide unused subplots
        for idx in range(len(all_variants), len(axes)):
            axes[idx].axis("off")
        
        plt.tight_layout()
        qa_dir = AUGMENTED_OUTPUT_DIR / "qa_samples"
        qa_dir.mkdir(parents=True, exist_ok=True)
        output_viz = qa_dir / f"qa_viz_{base_tile_id}.png"
        plt.savefig(output_viz, dpi=100, bbox_inches="tight")
        plt.close()
        print(f"Saved visualization: {output_viz}")

def sample_tiles_for_inspection() -> None:
    """Extract sample tiles from each split for manual inspection."""
    qa_dir = AUGMENTED_OUTPUT_DIR / "qa_samples"
    qa_dir.mkdir(parents=True, exist_ok=True)
    
    for split in ["train", "val", "test"]:
        split_dir = AUGMENTED_OUTPUT_DIR / split
        if not split_dir.exists():
            continue
        
        sample_tiles = []
        for slide_dir in split_dir.iterdir():
            if not slide_dir.is_dir():
                continue
            # Get 3 tiles per slide
            tiles = list(slide_dir.glob("tile_*_original.png"))[:3]
            sample_tiles.extend(tiles)
        
        # Create a grid visualization
        if sample_tiles:
            n_samples = min(16, len(sample_tiles))
            fig, axes = plt.subplots(4, 4, figsize=(12, 12))
            axes = axes.flatten()
            
            for idx in range(n_samples):
                img = Image.open(sample_tiles[idx])
                axes[idx].imshow(img)
                axes[idx].set_title(f"{sample_tiles[idx].parent.name}", fontsize=8)
                axes[idx].axis("off")
            
            for idx in range(n_samples, 16):
                axes[idx].axis("off")
            
            plt.suptitle(f"Sample tiles from {split} set", fontsize=14)
            plt.tight_layout()
            output_path = qa_dir / f"samples_{split}.png"
            plt.savefig(output_path, dpi=100, bbox_inches="tight")
            plt.close()
            print(f"Saved: {output_path}")

# =========================
# MAIN PIPELINE
# =========================

def main():
    print("=" * 60)
    print("AUGMENTATION, SPLITTING & VALIDATION PIPELINE")
    print("=" * 60)
    
    # Verify input exists
    if not TILES_INPUT_DIR.exists():
        raise FileNotFoundError(f"Input tiles directory not found: {TILES_INPUT_DIR}")
    
    slide_dirs = [d for d in TILES_INPUT_DIR.iterdir() if d.is_dir()]
    if not slide_dirs:
        raise FileNotFoundError(f"No slide directories found in {TILES_INPUT_DIR}")
    
    print(f"\nFound {len(slide_dirs)} slides with tiles")
    
    # Step 1: Create train/val/test splits
    print("\n[STEP 1] Creating train/val/test splits at SLIDE level...")
    split_mapping = create_splits(slide_dirs)
    train_count = sum(1 for s in split_mapping.values() if s == 'train')
    val_count = sum(1 for s in split_mapping.values() if s == 'val')
    test_count = sum(1 for s in split_mapping.values() if s == 'test')
    print(f"  Train slides: {train_count}")
    print(f"  Val slides:   {val_count}")
    print(f"  Test slides:  {test_count}")
    print(f"\n  Split assignment:")
    for slide_id, split in sorted(split_mapping.items()):
        print(f"    {slide_id}: {split}")
    
    # Step 2: Load stain normalizer
    print("\n[STEP 2] Loading stain normalizer...")
    stain_norm = load_stain_normalizer(STAIN_NORM_METHOD, STAIN_REF_PATH)
    if stain_norm is None:
        print("  No stain normalization will be applied")
    else:
        print(f"  Loaded {STAIN_NORM_METHOD} normalizer")
    
    # Step 3: Normalize, augment, and organize
    print("\n[STEP 3] Normalizing, augmenting, and organizing tiles...")
    normalize_and_augment_tiles(stain_norm, split_mapping)
    
    # Step 4: Create metadata
    print("\n[STEP 4] Creating metadata...")
    create_metadata_csv(STAIN_NORM_METHOD)
    
    # Step 5: Verify structure
    print("\n[STEP 5] Verifying output structure...")
    verify_folder_structure()
    
    # Step 6: Count statistics
    print("\n[STEP 6] Generating dataset statistics...")
    count_tiles_per_split()
    
    # Step 7: Sample tiles
    print("\n[STEP 7] Creating sample visualizations...")
    sample_tiles_for_inspection()
    
    # Step 8: Visualize augmentations for first slide
    print("\n[STEP 8] Creating augmentation visualizations...")
    slide_dirs_train = list((AUGMENTED_OUTPUT_DIR / "train").iterdir())
    if slide_dirs_train:
        first_slide = slide_dirs_train[0].name
        visualize_augmentations(first_slide, n_tiles=2)
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE!")
    print(f"Output directory: {AUGMENTED_OUTPUT_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()
