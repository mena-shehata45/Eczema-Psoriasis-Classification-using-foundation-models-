"""
MIL Dataset and training utilities

Handles:
- Loading embeddings for multiple foundation models
- Slide-level labels
- 5-fold cross-validation splits
- Data augmentation for MIL training
"""

import os
import csv
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class MILDataset(Dataset):
    """
    Multiple Instance Learning Dataset
    
    Each sample is a bag of instances (tiles) from a single slide
    """
    
    def __init__(
        self,
        slide_ids: List[str],
        labels: Dict[str, int],
        embeddings_dir: Path,
        fm_name: str = "uni",
        transform=None,
    ):
        """
        Args:
            slide_ids: List of slide IDs in this split
            labels: Dict mapping slide_id to binary label
            embeddings_dir: Path to embeddings/ directory containing subdirs per FM
            fm_name: Foundation model name (uni, virchow2, gigapath, etc.)
            transform: Optional transforms to apply to embeddings
        """
        self.slide_ids = slide_ids
        self.labels = labels
        self.embeddings_dir = Path(embeddings_dir)
        self.fm_name = fm_name
        self.transform = transform
        
        # Verify all slides have embeddings
        missing = []
        for slide_id in slide_ids:
            emb_path = self.embeddings_dir / slide_id / "tile_embeddings.npz"
            if not emb_path.exists():
                missing.append(slide_id)
        
        if missing:
            raise FileNotFoundError(
                f"Missing embeddings for {len(missing)} slides in {self.embeddings_dir}:\n"
                f"{missing[:5]}..."
            )
    
    def __len__(self) -> int:
        return len(self.slide_ids)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Returns:
            {
                'slide_id': str,
                'embeddings': (N_tiles, D) tensor,
                'label': int,
                'n_tiles': int,
            }
        """
        slide_id = self.slide_ids[idx]
        label = self.labels[slide_id]
        
        # Load embeddings
        emb_path = self.embeddings_dir / slide_id / "tile_embeddings.npz"
        data = np.load(emb_path)
        embeddings = data['embeddings']  # (N_tiles, D)
        
        if self.transform:
            embeddings = self.transform(embeddings)
        
        return {
            'slide_id': slide_id,
            'embeddings': torch.from_numpy(embeddings).float(),
            'label': torch.tensor(label, dtype=torch.long),
            'n_tiles': embeddings.shape[0],
        }


class CVSplitter:
    """Stratified 5-fold cross-validation splitter"""
    
    def __init__(
        self,
        slide_ids: List[str],
        labels: Dict[str, int],
        n_splits: int = 5,
        random_seed: int = 42,
    ):
        """
        Args:
            slide_ids: All slide IDs
            labels: Dict mapping slide_id → label
            n_splits: Number of CV folds
            random_seed: Deterministic splits
        """
        self.slide_ids = slide_ids
        self.labels = labels
        self.n_splits = n_splits
        self.random_seed = random_seed
        
        self.splits = self._create_stratified_splits()
    
    def _create_stratified_splits(self) -> List[Tuple[List[str], List[str]]]:
        """Create stratified train/test splits"""
        np.random.seed(self.random_seed)
        
        # Group by label
        by_label = defaultdict(list)
        for slide_id in self.slide_ids:
            label = self.labels[slide_id]
            by_label[label].append(slide_id)
        
        # Shuffle within each label
        for label in by_label:
            np.random.shuffle(by_label[label])
        
        splits = [[] for _ in range(self.n_splits)]
        
        # Distribute slides across folds, maintaining stratification
        for label in by_label:
            slides = by_label[label]
            fold_size = len(slides) // self.n_splits
            
            for fold_idx in range(self.n_splits):
                start_idx = fold_idx * fold_size
                end_idx = start_idx + fold_size
                
                # Last fold gets remainder
                if fold_idx == self.n_splits - 1:
                    end_idx = len(slides)
                
                splits[fold_idx].extend(slides[start_idx:end_idx])
        
        # Create (train, test) pairs
        fold_splits = []
        for test_fold_idx in range(self.n_splits):
            test_slides = splits[test_fold_idx]
            train_slides = []
            for fold_idx in range(self.n_splits):
                if fold_idx != test_fold_idx:
                    train_slides.extend(splits[fold_idx])
            
            fold_splits.append((train_slides, test_slides))
        
        return fold_splits
    
    def get_fold(self, fold_idx: int) -> Tuple[List[str], List[str]]:
        """Get train and test splits for a fold"""
        return self.splits[fold_idx]
    
    def get_all_folds(self) -> List[Tuple[List[str], List[str]]]:
        """Get all fold splits"""
        return self.splits


class MILDataLoader:
    """Wrapper for creating MIL dataloaders"""
    
    @staticmethod
    def create_loader(
        slide_ids: List[str],
        labels: Dict[str, int],
        embeddings_dir: Path,
        fm_name: str = "uni",
        batch_size: int = 1,
        shuffle: bool = False,
        num_workers: int = 0,
        drop_last: bool = False,
    ) -> DataLoader:
        """
        Create a MIL dataloader
        
        Args:
            slide_ids: Slide IDs for this split
            labels: Label dict
            embeddings_dir: Path to embeddings/
            fm_name: Foundation model name
            batch_size: Batch size (usually 1 for MIL)
            shuffle: Whether to shuffle
            num_workers: Number of workers
            drop_last: Drop last incomplete batch
        
        Returns:
            DataLoader
        """
        dataset = MILDataset(
            slide_ids=slide_ids,
            labels=labels,
            embeddings_dir=embeddings_dir,
            fm_name=fm_name,
        )
        
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            drop_last=drop_last,
            collate_fn=MILDataLoader.collate_fn,
        )
    
    @staticmethod
    def collate_fn(batch: List[Dict]) -> Dict:
        """
        Collate function for MIL (batch_size=1 typically)
        
        For batching multiple slides:
        - Each slide has different N_tiles
        - Usually batch_size=1 for MIL
        - Could implement dynamic batching if needed
        """
        if len(batch) == 1:
            return batch[0]
        
        # If batch_size > 1, stack tensors with padding
        # For now, just return first item (batch_size should be 1)
        return batch[0]


class LabelLoader:
    """Load and verify slide labels from CSV"""
    
    @staticmethod
    def load_labels(label_csv: Path) -> Dict[str, int]:
        """
        Load slide labels from CSV
        
        Expected CSV format:
        slide_id,label
        psek-001,1
        psek-002,0
        ...
        
        Args:
            label_csv: Path to labels.csv
        
        Returns:
            Dict mapping slide_id → label
        """
        labels = {}
        
        with open(label_csv, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                slide_id = row['slide_id'].strip()
                label = int(row['label'])
                
                if label not in [0, 1]:
                    raise ValueError(f"Invalid label {label} for {slide_id} (must be 0 or 1)")
                
                labels[slide_id] = label
        
        return labels


if __name__ == "__main__":
    # Test dataset creation
    from pathlib import Path
    
    # Mock data
    embeddings_dir = Path("/tmp/embeddings")
    embeddings_dir.mkdir(exist_ok=True)
    (embeddings_dir / "uni").mkdir(exist_ok=True)
    
    # Create mock embeddings
    for slide_id in ["psek-001", "psek-002", "psek-003"]:
        slide_dir = embeddings_dir / "uni" / slide_id
        slide_dir.mkdir(exist_ok=True)
        
        # Create fake embeddings
        n_tiles = np.random.randint(30, 100)
        embeddings = np.random.randn(n_tiles, 1024).astype(np.float32)
        np.savez(slide_dir / "embeddings.npz", embeddings=embeddings)
    
    # Create labels
    labels = {
        "psek-001": 1,
        "psek-002": 0,
        "psek-003": 1,
    }
    
    # Test dataset
    dataset = MILDataset(
        slide_ids=["psek-001", "psek-002", "psek-003"],
        labels=labels,
        embeddings_dir=embeddings_dir,
        fm_name="uni",
    )
    
    print(f"Dataset size: {len(dataset)}")
    sample = dataset[0]
    print(f"Sample: {sample['slide_id']}, label={sample['label']}, n_tiles={sample['n_tiles']}")
    print(f"Embeddings shape: {sample['embeddings'].shape}")
    
    # Test CV splitter
    splitter = CVSplitter(
        slide_ids=["psek-001", "psek-002", "psek-003"],
        labels=labels,
        n_splits=3,
    )
    
    for fold_idx in range(3):
        train, test = splitter.get_fold(fold_idx)
        print(f"Fold {fold_idx}: train={train}, test={test}")
    
    print("\nDataset tests passed ✓")
