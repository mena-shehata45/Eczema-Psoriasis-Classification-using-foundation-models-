#!/usr/bin/env python3
"""
On-the-fly MIL training:

WSI + indices -> tiles (OpenSlide) -> stain + aug -> FM encoder (UNI, Virchow2, timm) -> ABMIL MIL head

No PNG tiles or NPZ embeddings are saved to disk. GPU-heavy (FM + ABMIL).

Example (cluster GPU):

  python3 on_the_fly_training.py \
    --labels ./data/slide_labels.csv \
    --fm_name uni \
    --uni_ckpt ./models/uni_snapshot/pytorch_model.bin \
    --device cuda \
    --max_tiles_per_slide 200 \
    --epochs 30 \
    --batch_size 1 \
    --num_workers 16
"""

import argparse
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import openslide
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import timm
from torchvision import transforms
from timm.layers import SwiGLUPacked  # <- needed for Virchow2 MLP

# --- your modules ---
from WSI_tiling import OUT_DIR, SLIDES_DIR, apply_stain_norm, load_stain_normalizer
from mil_heads.abmil import ABMIL
from mil_dataset import LabelLoader  # uses your existing label loader


# ============================================================
#   Foundation model encoder
# ============================================================

class FMEncoder(nn.Module):
    """
    Generic image encoder wrapper for:
      - UNI (ViT-L/16 with local ckpt)
      - Virchow2 (ViT-H/14 with local ckpt)
      - Other timm backbones (no ckpt or your own)

    Output:
      UNI:        (N, 1024)  (as before)
      Virchow2:   (N, 2560)  [class token + mean patch tokens]
      timm:       (N, embed_dim) as provided by timm backbone
    """

    def __init__(
        self,
        fm_name: str,
        uni_ckpt_path: Path | None = None,
        virchow2_ckpt_path: Path | None = None,
        giga_ckpt_path: Path | None = None,
        timm_model_name: str = "vit_large_patch16_224",
        embed_dim: int = 1024,
    ):
        super().__init__()
        self.fm_name = fm_name.lower()
        self.embed_dim = embed_dim

        if self.fm_name == "uni":
            if uni_ckpt_path is None or not uni_ckpt_path.exists():
                raise FileNotFoundError(f"UNI checkpoint not found: {uni_ckpt_path}")

            self.backbone = timm.create_model(
                "vit_large_patch16_224",
                img_size=224,
                patch_size=16,
                init_values=1e-5,
                num_classes=0,
                dynamic_img_size=True,
            )

            state = torch.load(uni_ckpt_path, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            self.backbone.load_state_dict(state, strict=True)

        elif self.fm_name == "virchow2":
            if virchow2_ckpt_path is None or not virchow2_ckpt_path.exists():
                raise FileNotFoundError(f"Virchow2 checkpoint not found: {virchow2_ckpt_path}")

            # We use the Virchow2 architecture from timm, but load local weights
            self.backbone = timm.create_model(
                "hf-hub:paige-ai/Virchow2",
                pretrained=False,              # don't download weights from HF
                mlp_layer=SwiGLUPacked,
                act_layer=nn.SiLU,
            )

            state = torch.load(virchow2_ckpt_path, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            self.backbone.load_state_dict(state, strict=True)

            # Virchow2 embedding = class token + mean patch tokens → 2560
            self.embed_dim = 2560

        elif (self.fm_name == "giga"):
            state = torch.load(giga_ckpt_path, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            self.backbone.load_state_dict(state, strict=True)
            
        else:
            # Generic timm backbone for experiments
            self.backbone = timm.create_model(
                timm_model_name,
                num_classes=0,
                pretrained=True,
            )
            # Optionally infer dim: many timm models expose num_features
            if hasattr(self.backbone, "num_features"):
                self.embed_dim = int(self.backbone.num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (N, 3, 224, 224)
        returns: (N, D) where D = self.embed_dim
        """
        feats = self.backbone(x)

        if self.fm_name == "virchow2":
            # Virchow2 output: (N, 261, 1280)
            # token 0: class token
            # tokens 1-4: register tokens
            # tokens 5-260: patch tokens
            class_token = feats[:, 0]      # (N, 1280)
            patch_tokens = feats[:, 5:]    # (N, 256, 1280)
            emb = torch.cat(
                [class_token, patch_tokens.mean(1)],
                dim=-1
            )                               # (N, 2560)
            return emb

        # UNI & generic timm: assume feats is already (N, D)
        if isinstance(feats, dict):
            # (just in case) some models return dicts
            feats = feats.get("feat", feats[list(feats.keys())[0]])

        return feats


# ============================================================
#   Dataset: slide -> bag of tiles (on-the-fly)
# ============================================================

class OnTheFlyMILDataset(Dataset):
    """
    Each item is one slide (bag of tiles):

       {
         'tiles': Tensor [N_tiles, 3, 224, 224],
         'label': LongTensor scalar (0/1),
         'slide_id': str
       }

    Tiles are read on-the-fly from the WSI using indices CSV.
    """

    def __init__(
        self,
        slide_ids: List[str],
        labels: Dict[str, int],
        indices_dir: Path,
        stain_norm_method: str = "off",
        stain_ref_path: Path | None = None,
        max_tiles_per_slide: int | None = None,
    ):
        super().__init__()
        self.slide_ids = slide_ids
        self.labels = labels
        self.indices_dir = indices_dir
        self.max_tiles_per_slide = max_tiles_per_slide

        # stain normalizer (can be None = no-op)
        self.norm = load_stain_normalizer(stain_norm_method, stain_ref_path)

        # On-the-fly augmentations
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.RandomResizedCrop(224, scale=(0.9, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.1,
                contrast=0.1,
                saturation=0.1,
                hue=0.02,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        # cache OpenSlide handles
        self._slides_cache: Dict[str, openslide.OpenSlide] = {}

    def __len__(self):
        return len(self.slide_ids)

    def _get_slide_handle(self, slide_id: str) -> openslide.OpenSlide:
        if slide_id in self._slides_cache:
            return self._slides_cache[slide_id]

        slide_files = list(SLIDES_DIR.glob(f"{slide_id}.*"))
        if not slide_files:
            raise FileNotFoundError(f"No slide file found for id {slide_id} in {SLIDES_DIR}")

        slide_path = slide_files[0]
        slide = openslide.OpenSlide(str(slide_path))
        self._slides_cache[slide_id] = slide
        return slide

    def _load_indices(self, slide_id: str) -> pd.DataFrame:
        idx_path = self.indices_dir / f"{slide_id}.csv"
        if not idx_path.exists():
            raise FileNotFoundError(f"Index CSV not found: {idx_path}")
        return pd.read_csv(idx_path)

    def __getitem__(self, idx: int) -> Dict:
        slide_id = self.slide_ids[idx]
        label = int(self.labels[slide_id])

        slide = self._get_slide_handle(slide_id)
        df = self._load_indices(slide_id)

        # optional: subsample tiles
        if self.max_tiles_per_slide is not None and len(df) > self.max_tiles_per_slide:
            df = df.sample(self.max_tiles_per_slide, random_state=42).reset_index(drop=True)

        tiles_tensors = []

        for _, row in df.iterrows():
            x, y = int(row["x"]), int(row["y"])
            tile_w = int(row["tile_w"])
            tile = slide.read_region((x, y), 0, (tile_w, tile_w)).convert("RGB")

            arr = np.array(tile)
            arr = apply_stain_norm(self.norm, arr)
            tile_pil = Image.fromarray(arr)

            tile_tensor = self.transform(tile_pil)  # (3, 224, 224)
            tiles_tensors.append(tile_tensor)

        if not tiles_tensors:
            tiles = torch.zeros(0, 3, 224, 224, dtype=torch.float32)
        else:
            tiles = torch.stack(tiles_tensors, dim=0)

        return {
            "tiles": tiles,
            "label": torch.tensor(label, dtype=torch.long),
            "slide_id": slide_id,
        }


def mil_collate_fn(batch: List[Dict]) -> Dict:
    """
    Collate: keep variable length bags (list of tensors).
    """
    tiles_list = [b["tiles"] for b in batch]
    labels = torch.stack([b["label"] for b in batch], dim=0)
    slide_ids = [b["slide_id"] for b in batch]
    return {
        "tiles_list": tiles_list,
        "labels": labels,
        "slide_ids": slide_ids,
    }


# ============================================================
#   Combined model: FM + ABMIL
# ============================================================

class FMABMILModel(nn.Module):
    """
    Foundation model encoder + ABMIL head.
    """

    def __init__(
        self,
        fm_encoder: FMEncoder,
        embed_dim: int = 1024,
        num_classes: int = 2,
        dropout: float = 0.25,
        freeze_fm: bool = True,
    ):
        super().__init__()
        self.fm = fm_encoder
        self.embed_dim = embed_dim
        self.freeze_fm = freeze_fm

        self.abmil = ABMIL(
            input_dim=self.embed_dim,
            hidden_dim=128,
            num_classes=num_classes,
            dropout=dropout,
        )

        if freeze_fm:
            for p in self.fm.parameters():
                p.requires_grad = False


    def forward_batched(self, tiles_list):
        """
        tiles_list: list of tensors, each [N_i, 3, 224, 224]
        returns:
          logits_batch: [B, num_classes]
          att_list: list of attention tensors (one per slide)
        """
        lengths = [t.shape[0] for t in tiles_list]

        # handle empty bags (rare, but your dataset can return N=0)
        if any(L == 0 for L in lengths):
            # simplest safe behavior: replace empty with 1 dummy tile (zeros)
            # so the network doesn't crash. You may prefer to skip instead.
            fixed = []
            for t in tiles_list:
                if t.shape[0] == 0:
                    fixed.append(torch.zeros(1, 3, 224, 224, device=t.device, dtype=t.dtype))
                else:
                    fixed.append(t)
            tiles_list = fixed
            lengths = [t.shape[0] for t in tiles_list]

        all_tiles = torch.cat(tiles_list, dim=0)  # [sum(N_i), 3, 224, 224]

        # --- FM forward ONCE ---
        if self.freeze_fm:
            with torch.no_grad():
                emb_all = self.fm(all_tiles)       # [sum(N_i), D]
        else:
            emb_all = self.fm(all_tiles)

        # split embeddings per slide
        emb_list = list(torch.split(emb_all, lengths, dim=0))

        # --- ABMIL per slide ---
        logits_list = []
        att_list = []
        for emb in emb_list:
            logits, att = self.abmil(emb)          # logits: [num_classes]
            logits_list.append(logits)
            att_list.append(att)

        logits_batch = torch.stack(logits_list, dim=0)  # [B, num_classes]
        return logits_batch, att_list


# ============================================================
#   Metrics without scikit-learn
# ============================================================

def binary_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Simple accuracy for binary labels.
    """
    if len(y_true) == 0:
        return 0.0
    return float((y_true == y_pred).mean())


def binary_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Compute ROC AUC for binary classification without scikit-learn.

    Uses the Mann–Whitney U statistic:
    AUC = P(score_pos > score_neg) + 0.5 * P(score_pos == score_neg)
    implemented via ranking.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    # need both classes present
    if len(np.unique(y_true)) < 2:
        return 0.5

    # ranks of scores
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(y_score)) + 1

    pos_mask = (y_true == 1)
    n_pos = int(pos_mask.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    pos_ranks_sum = ranks[pos_mask].sum()
    # Mann–Whitney U for positives
    u = pos_ranks_sum - n_pos * (n_pos + 1) / 2.0
    auc = u / (n_pos * n_neg)
    return float(auc)


# ============================================================
#   Training / eval
# ============================================================

def train_one_epoch(model, loader, device, optimizer, criterion) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in tqdm(loader, desc="Train", leave=False):
        tiles_list = [t.to(device, non_blocking=True) for t in batch["tiles_list"]]
        labels = batch["labels"].to(device, non_blocking=True)  # [B]

        optimizer.zero_grad()
        logits_batch, _ = model.forward_batched(tiles_list)      # [B, 2]
        loss = criterion(logits_batch, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def eval_model(model, loader, device, criterion):
    model.eval()
    total_loss = 0.0
    n_batches = 0

    all_labels, all_preds, all_probs1 = [], [], []

    for batch in tqdm(loader, desc="Eval", leave=False):
        tiles_list = [t.to(device, non_blocking=True) for t in batch["tiles_list"]]
        labels = batch["labels"].to(device, non_blocking=True)  # [B]

        logits_batch, _ = model.forward_batched(tiles_list)     # [B, 2]
        loss = criterion(logits_batch, labels)

        probs = torch.softmax(logits_batch, dim=1)              # [B, 2]
        preds = torch.argmax(probs, dim=1)                      # [B]

        total_loss += loss.item()
        n_batches += 1

        all_labels.extend(labels.cpu().numpy().tolist())
        all_preds.extend(preds.cpu().numpy().tolist())
        all_probs1.extend(probs[:, 1].cpu().numpy().tolist())

    avg_loss = total_loss / max(n_batches, 1)

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_score = np.array(all_probs1)

    acc = binary_accuracy(y_true, y_pred)
    auc = binary_auc(y_true, y_score)

    return avg_loss, acc, auc


# ============================================================
#   Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True, help="slide_labels.csv")
    parser.add_argument("--indices_dir", type=Path, default=OUT_DIR / "indices")
    parser.add_argument("--fm_name", type=str, default="uni",
                        help="uni, virchow2, or timm")
    parser.add_argument("--uni_ckpt", type=Path,
                        default=Path("models/uni_snapshot/pytorch_model.bin"),
                        help="UNI checkpoint (if fm_name=uni)")
    parser.add_argument("--virchow2_ckpt", type=Path,
                        default=Path("models/virchow2_snapshot/pytorch_model.bin"),
                        help="Virchow2 checkpoint (if fm_name=virchow2)")
    parser.add_argument("--giga_ckpt", type=Path,
                        default=Path("models/gigapath_snapshot/pytorch_model.bin"),
                        help="Gigapath checkpoint (if fm_name=giga)")
    parser.add_argument("--timm_model_name", type=str, default="vit_large_patch16_224",
                        help="timm model name if fm_name=timm")
    parser.add_argument("--stain_method", type=str, default="off", help="off / macenko / vahadane")
    parser.add_argument("--stain_ref", type=Path, default=OUT_DIR / "ref" / "ref_tile.png")
    parser.add_argument("--max_tiles_per_slide", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--freeze_fm", type=int, default=1)
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu; if None, auto")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    # Device
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        print("WARNING: CUDA requested but not available; falling back to CPU.")
        args.device = "cpu"
    device = torch.device(args.device)
    print(f"Using device: {device}")
    if device.type == "cuda":
        print("CUDA device:", torch.cuda.get_device_name(0))

    # Labels
    labels = LabelLoader.load_labels(args.labels)
    slide_ids = list(labels.keys())
    print(f"Loaded {len(slide_ids)} slides with labels from {args.labels}")

    # RNG
    rng = np.random.default_rng(seed=42)

    # 5-fold split without scikit-learn
    n_splits = 5
    indices = np.arange(len(slide_ids))
    rng.shuffle(indices)
    folds = np.array_split(indices, n_splits)

    # Base output directory
    base_out_dir = Path("results_on_the_fly")
    base_out_dir.mkdir(parents=True, exist_ok=True)

    # ---- here we collect per-fold metrics ----
    cv_results = []   # list of dicts -> will become one CSV at the end

    for fold_idx in range(n_splits):
        print(f"\n=== Fold {fold_idx + 1}/{n_splits} ===")

        test_idx = folds[fold_idx]
        train_val_idx = np.concatenate(
            [folds[i] for i in range(n_splits) if i != fold_idx]
        )

        train_ids_all = [slide_ids[i] for i in train_val_idx]
        test_ids = [slide_ids[i] for i in test_idx]

        # Inside training set: train/val split (80/20)
        rng.shuffle(train_ids_all)
        n_val = max(1, int(0.2 * len(train_ids_all)))
        val_ids = train_ids_all[:n_val]
        train_ids = train_ids_all[n_val:]

        print(f"Train slides: {len(train_ids)} | Val slides: {len(val_ids)} | Test slides: {len(test_ids)}")

        # Datasets & loaders
        train_ds = OnTheFlyMILDataset(
            slide_ids=train_ids,
            labels=labels,
            indices_dir=args.indices_dir,
            stain_norm_method=args.stain_method,
            stain_ref_path=args.stain_ref,
            max_tiles_per_slide=args.max_tiles_per_slide,
        )
        val_ds = OnTheFlyMILDataset(
            slide_ids=val_ids,
            labels=labels,
            indices_dir=args.indices_dir,
            stain_norm_method=args.stain_method,
            stain_ref_path=args.stain_ref,
            max_tiles_per_slide=args.max_tiles_per_slide,
        )
        test_ds = OnTheFlyMILDataset(
            slide_ids=test_ids,
            labels=labels,
            indices_dir=args.indices_dir,
            stain_norm_method=args.stain_method,
            stain_ref_path=args.stain_ref,
            max_tiles_per_slide=args.max_tiles_per_slide,
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=mil_collate_fn,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=mil_collate_fn,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=mil_collate_fn,
        )

        # Choose embedding dimension depending on FM
        fm_name_lower = args.fm_name.lower()
        if fm_name_lower == "virchow2":
            embed_dim = 2560
        else:
            embed_dim = 1024  # UNI / most ViTs in your setup

        # FM encoder + ABMIL model
        fm_encoder = FMEncoder(
            fm_name=args.fm_name,
            uni_ckpt_path=args.uni_ckpt,
            virchow2_ckpt_path=args.virchow2_ckpt,
            giga_ckpt_path=args.giga_ckpt,
            timm_model_name=args.timm_model_name,
            embed_dim=embed_dim,
        )
        model = FMABMILModel(
            fm_encoder=fm_encoder,
            embed_dim=embed_dim,
            num_classes=2,          # 0 = psoriasis, 1 = eczema
            dropout=args.dropout,
            freeze_fm=bool(args.freeze_fm),
        ).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

        best_val_auc = 0.0
        out_dir = base_out_dir / f"fold_{fold_idx + 1}"
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_dir / "best_model.pt"

        # ------------------ training loop ------------------
        for epoch in range(1, args.epochs + 1):
            print(f"\n=== Fold {fold_idx + 1} | Epoch {epoch}/{args.epochs} ===")
            train_loss = train_one_epoch(model, train_loader, device, optimizer, criterion)
            print(f"Train loss: {train_loss:.4f}")

            val_loss, val_acc, val_auc = eval_model(model, val_loader, device, criterion)
            print(f"Val  loss: {val_loss:.4f} | acc: {val_acc:.4f} | AUC: {val_auc:.4f}")

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                torch.save(model.state_dict(), ckpt_path)
                print(f"  -> New best AUC ({best_val_auc:.4f}), model saved to {ckpt_path}")
        # ---------------- end training loop ----------------

        # ---- Evaluate best model on TEST set ----
        if ckpt_path.exists():
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            print(f"\nEvaluating best model of fold {fold_idx + 1} on TEST set...")
        else:
            print("\nWARNING: No checkpoint found for this fold, using last epoch weights.")

        test_loss, test_acc, test_auc = eval_model(model, test_loader, device, criterion)
        print(f"TEST loss: {test_loss:.4f} | acc: {test_acc:.4f} | AUC: {test_auc:.4f}")

        # ---- store metrics for this fold ----
        cv_results.append({
            "fold": fold_idx + 1,
            "n_train": len(train_ids),
            "n_val": len(val_ids),
            "n_test": len(test_ids),
            "best_val_auc": float(best_val_auc),
            "test_loss": float(test_loss),
            "test_acc": float(test_acc),
            "test_auc": float(test_auc),
        })

    # ===== After all folds: write one CSV =====
    df = pd.DataFrame(cv_results)

    tiles_tag = f"tiles{args.max_tiles_per_slide}" if args.max_tiles_per_slide is not None else "tilesALL"
    bs_tag = f"bs{args.batch_size}"

    summary_path = base_out_dir / f"cv_summary_{args.fm_name}_{tiles_tag}_{bs_tag}.csv"

    df.to_csv(summary_path, index=False)
    print(f"\nSaved cross-validation summary to: {summary_path}")
    print(df)

if __name__ == "__main__":
    main()
