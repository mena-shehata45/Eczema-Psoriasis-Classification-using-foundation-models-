#!/usr/bin/env python3
"""
Extract tile embeddings for UNI or Virchow2 from augmented tiles.

Usage examples:

  # UNI embeddings
  python3 extract_embeddings.py \
    --fm_name uni

  # Virchow2 embeddings
  python3 extract_embeddings.py \
    --fm_name virchow2
"""

import argparse
from pathlib import Path
import os

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torchvision import transforms

import timm
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from timm.layers import SwiGLUPacked

# ---- your modules: reuse stain normalization logic & OUT_DIR from WSI_tiling
from WSI_tiling import apply_stain_norm, load_stain_normalizer, OUT_DIR


# =========================
#        PATHS & SETTINGS
# =========================

# Base directory = folder where this script lives
BASE_DIR = Path(__file__).resolve().parent

# Where your lightweight augmented tiles live
#   output/augmented_data_light/{train,val,test}/<slide_id>/*.png
AUG_DIR = BASE_DIR / "output" / "augmented_data_light"

# Root where to save embeddings for ABMIL
# We will save under: EMBED_ROOT / fm_name / <slide_id> / tile_embeddings.npz
EMBED_ROOT = BASE_DIR / "output" / "embeddings_aug_light"

# UNI / stain normalization settings
USE_GLOBAL_NORM = True
STAIN_METHOD = "macenko"
STAIN_REF_PATH = OUT_DIR / "ref" / "ref_tile.png"  # adjust if needed

# Local checkpoints (EDIT paths if needed)
UNI_CKPT_PATH = BASE_DIR / "models" / "uni_snapshot" / "pytorch_model.bin"
VIRCHOW2_CKPT_PATH = BASE_DIR / "models" / "virchow2_snapshot" / "pytorch_model.bin"


# =========================
#   UNI PREPROCESSING
# =========================

# Basic preprocessing for UNI: resize -> 224, center crop, to tensor, normalize
uni_preproc = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# =========================
#        ARGUMENTS
# =========================

def parse_args():
    p = argparse.ArgumentParser(
        description="Extract tile embeddings for UNI or Virchow2 "
                    "from augmented tiles (for ABMIL training)."
    )
    p.add_argument(
        "--fm_name",
        type=str,
        default="uni",
        choices=["uni", "virchow2"],
        help="Which foundation model to use for embeddings."
    )
    p.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use: 'cuda' or 'cpu' (default: auto-detect)."
    )
    return p.parse_args()


# =========================
#     MODEL LOADING
# =========================

def load_uni(device: str):
    """
    Load ViT-L/16 backbone with UNI weights from local checkpoint (no HF calls).
    """
    # fully offline for UNI
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    if not UNI_CKPT_PATH.exists():
        raise FileNotFoundError(f"UNI weights not found at {UNI_CKPT_PATH}")

    model = timm.create_model(
        "vit_large_patch16_224",
        img_size=224,
        patch_size=16,
        init_values=1e-5,
        num_classes=0,          # feature extractor, not classifier
        dynamic_img_size=True,
    )

    state = torch.load(UNI_CKPT_PATH, map_location="cpu")
    # Some checkpoints wrap weights under "state_dict"
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    # Use the fixed ImageNet-style preproc defined above
    transform = uni_preproc
    return model, transform


def load_virchow2(device: str):
    """
    Load Virchow2 backbone from a local .bin checkpoint.

    NOTE: This still uses timm's 'hf-hub:paige-ai/Virchow2' architecture,
    so your environment must be able to access Hugging Face for the
    model definition / config at least once OR have it cached.
    """
    if not VIRCHOW2_CKPT_PATH.exists():
        raise FileNotFoundError(f"Virchow2 weights not found at {VIRCHOW2_CKPT_PATH}")

    # Do NOT force HF offline here, since timm may need the HF config
    # to instantiate the Virchow2 architecture.

    model = timm.create_model(
        "hf-hub:paige-ai/Virchow2",
        pretrained=False,               # don't download weights from HF
        mlp_layer=SwiGLUPacked,
        act_layer=nn.SiLU,
    )

    state = torch.load(VIRCHOW2_CKPT_PATH, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    # Use Virchow2's official transform
    cfg = resolve_data_config(model.pretrained_cfg, model=model)
    transform = create_transform(**cfg)

    return model, transform


def load_model_and_transform(fm_name: str, device: str):
    if fm_name == "uni":
        return load_uni(device)
    elif fm_name == "virchow2":
        return load_virchow2(device)
    else:
        raise ValueError(f"Unknown fm_name={fm_name}")


# =========================
#    HELPER: PARSE COORDS
# =========================

def parse_coords_from_stem(stem: str):
    """
    Parse x,y from filenames like:
        tile_000123_x40000_y26000_original
    or:
        tile_000123_x40000_y26000_rot180

    Returns (x, y) as ints. If parsing fails, returns (0, 0).
    """
    parts = stem.split("_")
    x_val, y_val = 0, 0
    for p in parts:
        if p.startswith("x") and len(p) > 1 and p[1:].isdigit():
            x_val = int(p[1:])
        if p.startswith("y") and len(p) > 1 and p[1:].isdigit():
            y_val = int(p[1:])
    return x_val, y_val


# =========================
#    EMBEDDING FUNCTION
# =========================

@torch.inference_mode()
def embed_tiles(model, device, tiles_rgb, transform, fm_name: str, n_rot_views=1):
    """
    Given a list of RGB NumPy tiles, compute embeddings.

    tiles_rgb: list of (H, W, 3) uint8 arrays (RGB)
    fm_name: 'uni' or 'virchow2'
    n_rot_views: 4 -> use 0°, 90°, 180°, 270° rotations and average embeddings (slower).
                 1 -> no rotation augmentation (faster).

    Returns: (N, D) NumPy array of embeddings.
    """
    if not tiles_rgb:
        return np.zeros((0, 0), np.float32)

    multi_view = []
    for arr in tiles_rgb:
        pil = Image.fromarray(arr)
        if n_rot_views == 4:
            views = [
                pil,
                pil.transpose(Image.ROTATE_90),
                pil.transpose(Image.ROTATE_180),
                pil.transpose(Image.ROTATE_270),
            ]
        else:
            views = [pil]
        multi_view.extend(views)

    # preprocessing
    batch = torch.stack([transform(v) for v in multi_view], dim=0).to(device)

    # Forward pass
    feats = model(batch)

    # --- FM-specific output handling ---
    if fm_name == "virchow2":
        # feats: (N*V, 261, 1280)
        class_token = feats[:, 0]         # (N*V, 1280)
        patch_tokens = feats[:, 5:]       # (N*V, 256, 1280)
        feats_vec = torch.cat(
            [class_token, patch_tokens.mean(1)],
            dim=-1
        )                                 # (N*V, 2560)
    else:
        # UNI: assume model returns (N*V, D)
        feats_vec = feats
        if isinstance(feats_vec, dict):
            feats_vec = feats_vec.get("feat", feats_vec[list(feats_vec.keys())[0]])

    # Average rotation views back to (N, D)
    if n_rot_views == 4:
        N_views = n_rot_views
        N_tiles = len(tiles_rgb)
        D = feats_vec.shape[-1]
        feats_vec = feats_vec.view(N_tiles, N_views, D).mean(dim=1)
        # (N_tiles, D)

    return feats_vec.detach().cpu().numpy()


# =========================
#    PER-SLIDE PROCESSING
# =========================

def process_one_slide_from_aug(
    slide_id: str,
    slide_dir: Path,
    model,
    device: str,
    norm,
    transform,
    fm_name: str,
    out_root: Path,
):
    """
    Embed all AUGMENTED tiles for a single slide and save coords + embeddings + slide mean
    into out_root/<slide_id>/tile_embeddings.npz

    slide_dir: e.g. output/augmented_data_light/train/<slide_id>
    out_root: e.g. output/embeddings_aug_light/uni
    """
    print(f"\n=== Processing slide (augmented, fm={fm_name}): {slide_id} ===")
    save_dir = out_root / slide_id
    save_dir.mkdir(parents=True, exist_ok=True)

    tile_files = sorted(slide_dir.glob("*.png"))
    if not tile_files:
        print(f"  -> No tiles found in {slide_dir}, skipping.")
        return

    all_vecs, all_xy = [], []
    BATCH = 256 if device == "cuda" else 64
    tiles_batch, coords_batch = [], []

    for tile_file in tqdm(tile_files, desc=slide_id, leave=False):
        # read RGB tile
        arr = np.array(Image.open(tile_file).convert("RGB"))

        # stain normalization (if enabled)
        if norm is not None:
            arr = apply_stain_norm(norm, arr)

        # parse coords from filename (if possible)
        x, y = parse_coords_from_stem(tile_file.stem)

        tiles_batch.append(arr)
        coords_batch.append((int(x), int(y)))

        if len(tiles_batch) == BATCH:
            vecs = embed_tiles(model, device, tiles_batch, transform, fm_name, n_rot_views=1)
            all_vecs.append(vecs)
            all_xy.extend(coords_batch)
            tiles_batch, coords_batch = [], []

    # last incomplete batch
    if tiles_batch:
        vecs = embed_tiles(model, device, tiles_batch, transform, fm_name, n_rot_views=1)
        all_vecs.append(vecs)
        all_xy.extend(coords_batch)

    # stack everything
    if all_vecs:
        emb = np.concatenate(all_vecs, axis=0).astype(np.float32)
    else:
        emb = np.zeros((0, 0), np.float32)

    xy = np.array(all_xy, dtype=np.int32)

    # slide-level mean embedding
    if emb.size > 0:
        slide_vec = emb.mean(axis=0).astype(np.float32)
    else:
        dim = emb.shape[1] if emb.ndim == 2 else 0
        slide_vec = np.zeros((dim,), np.float32)

    out_path = save_dir / "tile_embeddings.npz"
    np.savez(out_path, coords=xy, embeddings=emb, slide_mean=slide_vec)
    print("  -> Saved:", out_path)


# =========================
#           MAIN
# =========================

def main():
    args = parse_args()

    # device
    if args.device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"Using device: {device}, fm_name={args.fm_name}")

    # stain normalizer
    norm = load_stain_normalizer(STAIN_METHOD, STAIN_REF_PATH) if USE_GLOBAL_NORM else None

    # model + transform
    model, transform = load_model_and_transform(args.fm_name, device)

    if not AUG_DIR.exists():
        raise FileNotFoundError(f"Augmented tiles directory not found: {AUG_DIR}")

    # Collect all slide directories across splits (train / val / test)
    slide_dirs = {}  # slide_id -> slide_dir
    for split in ["train", "val", "test"]:
        split_dir = AUG_DIR / split
        if not split_dir.exists():
            continue
        for sd in split_dir.iterdir():
            if sd.is_dir():
                slide_id = sd.name
                slide_dirs.setdefault(slide_id, sd)

    if not slide_dirs:
        print(f"No slide directories found under {AUG_DIR}")
        return

    # FM-specific output root
    out_root = EMBED_ROOT / args.fm_name
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(slide_dirs)} slides in augmented_data_light")
    print(f"Saving embeddings under: {out_root}")

    for slide_id, slide_dir in sorted(slide_dirs.items()):
        try:
            process_one_slide_from_aug(
                slide_id,
                slide_dir,
                model,
                device,
                norm,
                transform,
                args.fm_name,
                out_root,
            )
        except Exception as e:
            print(f"Error while processing {slide_id}: {e}")
            # continue with the next slide


if __name__ == "__main__":
    main()
