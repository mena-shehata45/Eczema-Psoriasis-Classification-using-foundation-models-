#!/usr/bin/env python3
"""
Train ABMIL head with 5-fold cross-validation

Usage:
    python3 train_abmil.py \
        --labels data/slide_labels.csv \
        --embeddings ./output/embeddings_aug_light \
        --output results/
"""

import argparse
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# ============================================================
# Metrics: sklearn if available, otherwise fallbacks
# ============================================================
try:
    from sklearn.metrics import roc_auc_score as sk_roc_auc_score, accuracy_score as sk_accuracy_score
except ImportError:
    sk_roc_auc_score = None
    sk_accuracy_score = None


def accuracy_score(y_true, y_pred):
    """Use sklearn if available, otherwise simple mean correctness."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if sk_accuracy_score is not None:
        return float(sk_accuracy_score(y_true, y_pred))
    return float(np.mean(y_true == y_pred))


def safe_roc_auc_score(y_true, y_score):
    """
    Safer AUC implementation for binary labels (0 = Psoriasis, 1 = Eczema).

    - If only one class present in y_true, return np.nan (AUC undefined).
    - If sklearn is available, use its implementation.
    - Otherwise, fall back to a manual ROC AUC.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    classes = np.unique(y_true)
    if len(classes) < 2:
        # AUC is undefined with a single class
        return np.nan

    # Prefer sklearn if available
    if sk_roc_auc_score is not None:
        return float(sk_roc_auc_score(y_true, y_score))

    # Manual ROC AUC
    order = np.argsort(y_score)[::-1]
    y_true_sorted = y_true[order]

    n_pos = np.sum(y_true_sorted == 1)
    n_neg = len(y_true_sorted) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan

    tp = np.cumsum(y_true_sorted == 1)
    fp = np.cumsum(y_true_sorted == 0)

    tpr = tp / n_pos
    fpr = fp / n_neg

    auc = np.trapz(tpr, fpr)
    return float(np.clip(auc, 0.0, 1.0))


# ============================================================
# MIL imports
# ============================================================
from mil_heads.abmil import ABMIL
from mil_dataset import MILDataset, CVSplitter, MILDataLoader, LabelLoader

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================
# Early stopping
# ============================================================
class EarlyStopping:
    """Early stopping to prevent overfitting"""

    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None

    def __call__(self, val_loss: float) -> bool:
        """
        Returns True if training should stop.
        """
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                return True
        else:
            self.best_loss = val_loss
            self.counter = 0

        return False


# ============================================================
# ABMIL Trainer
# ============================================================
class ABMILTrainer:
    """Trainer for ABMIL model (binary: 0 = Psoriasis, 1 = Eczema)"""

    def __init__(
        self,
        device: torch.device,
        num_classes: int = 2,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        dropout: float = 0.25,
    ):
        self.device = device
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.dropout = dropout

    def create_model(self, input_dim: int) -> ABMIL:
        """Create ABMIL model."""
        model = ABMIL(
            input_dim=input_dim,
            hidden_dim=128,
            num_classes=self.num_classes,
            dropout=self.dropout,
        )
        return model.to(self.device)

    def train_epoch(
        self,
        model: ABMIL,
        loader: DataLoader,
        optimizer: optim.Optimizer,
        criterion: nn.Module,
    ) -> float:
        """Train one epoch."""
        model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in loader:
            embeddings = batch['embeddings'].to(self.device)
            label = batch['label'].to(self.device)

            optimizer.zero_grad()

            # Forward
            logits, attention_weights = model(embeddings)
            loss = criterion(logits.unsqueeze(0), label.unsqueeze(0))

            # Backward
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def validate(
        self,
        model: ABMIL,
        loader: DataLoader,
        criterion: nn.Module,
    ) -> Tuple[float, float, float]:
        """
        Validate model.

        Returns:
            (loss, accuracy, auc)
        """
        model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []  # prob of class 1 (Eczema)

        for batch in loader:
            embeddings = batch['embeddings'].to(self.device)
            label = batch['label'].to(self.device)

            logits, _ = model(embeddings)
            loss = criterion(logits.unsqueeze(0), label.unsqueeze(0))

            total_loss += loss.item()

            probs = torch.softmax(logits, dim=0)
            pred = torch.argmax(logits)

            all_preds.append(pred.cpu().item())
            all_labels.append(label.cpu().item())
            all_probs.append(probs[1].cpu().item())  # prob(class 1 = Eczema)

        avg_loss = total_loss / max(len(loader), 1)
        acc = accuracy_score(all_labels, all_preds)

        # Compute AUC
        auc = safe_roc_auc_score(all_labels, all_probs)
        if np.isnan(auc):
            logger.warning(
                "AUC undefined for this split (only one class present in labels); "
                "setting AUC = 0.5 for reporting."
            )
            auc = 0.5

        return avg_loss, acc, auc

    def train_fold(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        input_dim: int,
        epochs: int = 50,
        patience: int = 10,
    ) -> Dict:
        """
        Train model for one fold.

        Returns:
            {
                'model': trained model,
                'train_loss': final train loss,
                'val_auc': validation AUC,
                'test_auc': test AUC,
                'test_acc': test accuracy,
            }
        """
        model = self.create_model(input_dim)
        optimizer = optim.Adam(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        criterion = nn.CrossEntropyLoss()

        early_stopping = EarlyStopping(patience=patience)

        best_model_state = None
        best_val_auc = 0.0

        for epoch in range(epochs):
            # Train
            train_loss = self.train_epoch(model, train_loader, optimizer, criterion)

            # Validate
            val_loss, val_acc, val_auc = self.validate(model, val_loader, criterion)

            if epoch % 10 == 0:
                logger.info(
                    f"Epoch {epoch:3d} | Train loss: {train_loss:.4f} | "
                    f"Val loss: {val_loss:.4f} | Val AUC: {val_auc:.4f}"
                )

            # Track best model
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_model_state = model.state_dict().copy()

            # Early stopping
            if early_stopping(val_loss):
                logger.info(f"Early stopping at epoch {epoch}")
                break

        # Load best model
        if best_model_state is not None:
            model.load_state_dict(best_model_state)

        # Test
        test_loss, test_acc, test_auc = self.validate(model, test_loader, criterion)

        logger.info(f"Test AUC: {test_auc:.4f}, Test Acc: {test_acc:.4f}")

        return {
            'model': model,
            'train_loss': train_loss,
            'val_auc': best_val_auc,
            'test_auc': test_auc,
            'test_acc': test_acc,
        }


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Train ABMIL head with 5-fold cross-validation "
                    "(0 = Psoriasis, 1 = Eczema)"
    )
    parser.add_argument(
        '--labels',
        type=Path,
        required=True,
        help='Path to slide_labels.csv (slide_id,label)',
    )
    parser.add_argument(
        '--embeddings',
        type=Path,
        default=Path('embeddings'),
        help='Path to embeddings/ directory',
    )
    parser.add_argument(
        '--fm_name',
        type=str,
        default='uni',
        help='Foundation model name (uni, virchow2, gigapath)',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=Path('results/abmil'),
        help='Output directory for results',
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='Number of epochs per fold',
    )
    parser.add_argument(
        '--patience',
        type=int,
        default=10,
        help='Early stopping patience',
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=1e-3,
        help='Learning rate',
    )
    parser.add_argument(
        '--dropout',
        type=float,
        default=0.25,
        help='Dropout rate',
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        help='Device (cuda or cpu)',
    )
    parser.add_argument(
        '--n_folds',
        type=int,
        default=5,
        help='Number of CV folds',
    )

    args = parser.parse_args()

    # Setup
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)

    logger.info(f"Device: {device}")
    logger.info(f"Output: {args.output}")

    # ------------------------------------------------------
    # Load labels (0 = Psoriasis, 1 = Eczema)
    # ------------------------------------------------------
    logger.info(f"Loading labels from {args.labels}")
    labels = LabelLoader.load_labels(args.labels)
    slide_ids = list(labels.keys())
    logger.info(f"Loaded {len(labels)} slides from label file")

    # Filter embeddings: skip missing/corrupt ones
    emb_dir = args.embeddings
    valid_ids = []
    missing_ids = []
    corrupt_ids = []

    for sid in slide_ids:
        npz_path = emb_dir / sid / "tile_embeddings.npz"
        if not npz_path.exists():
            missing_ids.append(sid)
            continue

        try:
            with np.load(npz_path) as data:
                if "embeddings" not in data:
                    corrupt_ids.append((sid, "no 'embeddings' key"))
                    continue
                emb = data["embeddings"]
                if emb.size == 0:
                    corrupt_ids.append((sid, "empty embeddings"))
                    continue
        except Exception as e:
            corrupt_ids.append((sid, str(e)))
            continue

        valid_ids.append(sid)

    if missing_ids:
        logger.warning(
            f"Skipping {len(missing_ids)} slides with MISSING embeddings in {emb_dir} "
            f"(e.g. {missing_ids[:5]}...)"
        )

    if corrupt_ids:
        logger.warning(
            f"Skipping {len(corrupt_ids)} slides with CORRUPTED embeddings in {emb_dir} "
            f"(e.g. {[c[0] for c in corrupt_ids[:5]]}...)"
        )

    slide_ids = valid_ids
    logger.info(f"{len(slide_ids)} slides remain after filtering for existing & valid embeddings")

    # ------------------------------------------------------
    # Get input dimension from a sample
    # ------------------------------------------------------
    dataset_test = MILDataset(
        slide_ids=slide_ids[:1],
        labels=labels,
        embeddings_dir=args.embeddings,
        fm_name=args.fm_name,
    )
    sample = dataset_test[0]
    input_dim = sample['embeddings'].shape[1]
    logger.info(f"Input dimension: {input_dim}")

    # ------------------------------------------------------
    # CV splits
    # ------------------------------------------------------
    logger.info(f"Creating {args.n_folds}-fold CV splits")
    splitter = CVSplitter(
        slide_ids=slide_ids,
        labels=labels,
        n_splits=args.n_folds,
        random_seed=42,
    )

    trainer = ABMILTrainer(
        device=device,
        learning_rate=args.lr,
        dropout=args.dropout,
    )

    fold_results = []

    for fold_idx in range(args.n_folds):
        logger.info(f"\n{'='*60}")
        logger.info(f"Fold {fold_idx + 1}/{args.n_folds}")
        logger.info(f"{'='*60}")

        # Get fold data (train + test)
        fold_train, fold_test = splitter.get_fold(fold_idx)

        # Further split train into train/val (80/20)
        np.random.seed(42 + fold_idx)
        val_size = max(1, len(fold_train) // 5)
        val_indices = np.random.choice(len(fold_train), val_size, replace=False)
        fold_val = [fold_train[i] for i in val_indices]
        fold_train = [fold_train[i] for i in range(len(fold_train)) if i not in val_indices]

        logger.info(f"Train: {len(fold_train)}, Val: {len(fold_val)}, Test: {len(fold_test)}")

        # Create loaders
        train_loader = MILDataLoader.create_loader(
            fold_train, labels, args.embeddings, args.fm_name,
            batch_size=1, shuffle=True
        )
        val_loader = MILDataLoader.create_loader(
            fold_val, labels, args.embeddings, args.fm_name,
            batch_size=1, shuffle=False
        )
        test_loader = MILDataLoader.create_loader(
            fold_test, labels, args.embeddings, args.fm_name,
            batch_size=1, shuffle=False
        )

        # Train fold
        fold_result = trainer.train_fold(
            train_loader,
            val_loader,
            test_loader,
            input_dim=input_dim,
            epochs=args.epochs,
            patience=args.patience,
        )

        fold_results.append(fold_result)

        # Save model
        model_path = args.output / f"abmil_fold{fold_idx}.pt"
        torch.save(fold_result['model'].state_dict(), model_path)
        logger.info(f"Saved model to {model_path}")

    # ------------------------------------------------------
    # Summary
    # ------------------------------------------------------
    logger.info(f"\n{'='*60}")
    logger.info("CROSS-VALIDATION SUMMARY")
    logger.info(f"{'='*60}")

    test_aucs = np.array([r['test_auc'] for r in fold_results], dtype=float)
    test_accs = np.array([r['test_acc'] for r in fold_results], dtype=float)

    logger.info(f"Test AUC: {np.mean(test_aucs):.4f} ± {np.std(test_aucs):.4f}")
    logger.info(f"Test Acc: {np.mean(test_accs):.4f} ± {np.std(test_accs):.4f}")

    results_summary = {
        'fm_name': args.fm_name,
        'n_folds': args.n_folds,
        'n_slides': len(slide_ids),
        'input_dim': input_dim,
        'learning_rate': args.lr,
        'dropout': args.dropout,
        'test_auc_mean': float(np.mean(test_aucs)),
        'test_auc_std': float(np.std(test_aucs)),
        'test_acc_mean': float(np.mean(test_accs)),
        'test_acc_std': float(np.std(test_accs)),
        'fold_results': [
            {
                'fold': i,
                'test_auc': float(r['test_auc']),
                'test_acc': float(r['test_acc']),
            }
            for i, r in enumerate(fold_results)
        ],
        'timestamp': datetime.now().isoformat(),
    }

    results_path = args.output / "results.json"
    with open(results_path, 'w') as f:
        json.dump(results_summary, f, indent=2)

    logger.info(f"Saved results to {results_path}")


if __name__ == "__main__":
    main()
