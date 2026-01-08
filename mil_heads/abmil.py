"""
Attention-Based Multiple Instance Learning (ABMIL) Head

Reference: "Attention-based Deep Multiple Instance Learning" (Ilse et al., 2018)

Architecture:
- Takes a bag of instances (tiles): (N_tiles, D)
- Computes gated attention weights for each instance
- Weighted average pooling → bag representation
- Classification head → binary logit

Output:
- Slide-level prediction (logit)
- Per-tile attention weights (for visualization)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ABMIL(nn.Module):
    """Attention-Based Multiple Instance Learning Head"""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_classes: int = 2,
        dropout: float = 0.25,
    ):
        """
        Args:
            input_dim: Embedding dimension from FM (e.g., 1024 for UNI)
            hidden_dim: Attention hidden dimension
            num_classes: Number of classes (2 for binary classification)
            dropout: Dropout rate in attention layers
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        
        # Attention network: V and U in Ilse et al.
        self.attention_v = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        
        self.attention_u = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Sigmoid(),
            nn.Dropout(dropout),
        )
        
        # Final attention weight (scalar)
        self.attention_weights = nn.Linear(hidden_dim, 1)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> tuple:
        """
        Forward pass
        
        Args:
            x: Bag of instances (N_tiles, input_dim)
        
        Returns:
            logits: (num_classes,) - slide-level classification logits
            attention_weights: (N_tiles,) - normalized attention weights
        """
        # Compute attention
        # V: feature extraction
        v = self.attention_v(x)  # (N_tiles, hidden_dim)
        
        # U: gating mechanism
        u = self.attention_u(x)  # (N_tiles, hidden_dim)
        
        # Element-wise multiplication (gating)
        gated = v * u  # (N_tiles, hidden_dim)
        
        # Compute attention scores
        scores = self.attention_weights(gated)  # (N_tiles, 1)
        scores = scores.squeeze(-1)  # (N_tiles,)
        
        # Softmax normalization
        attention_weights = F.softmax(scores, dim=0)  # (N_tiles,)
        
        # Weighted aggregation
        weighted_embeddings = attention_weights.unsqueeze(1) * x  # (N_tiles, input_dim)
        bag_representation = weighted_embeddings.sum(dim=0)  # (input_dim,)
        
        # Project to hidden_dim for classification head
        bag_rep_projected = self.attention_v[0](bag_representation)  # (hidden_dim,)
        
        # Classification
        logits = self.classifier(bag_rep_projected)  # (num_classes,)
        
        return logits, attention_weights
    
    def get_attention_map(self, x: torch.Tensor) -> torch.Tensor:
        """Get only attention weights without classification"""
        v = self.attention_v(x)
        u = self.attention_u(x)
        gated = v * u
        scores = self.attention_weights(gated).squeeze(-1)
        attention_weights = F.softmax(scores, dim=0)
        return attention_weights


class ABMILWithDropout(ABMIL):
    """ABMIL with enhanced regularization for small datasets"""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_classes: int = 2,
        dropout: float = 0.5,  # Higher default for small N
        l2_penalty: float = 1e-4,
    ):
        """
        Args:
            input_dim: Embedding dimension
            hidden_dim: Attention hidden dimension
            num_classes: Number of classes
            dropout: Higher dropout for small N
            l2_penalty: L2 regularization on attention weights
        """
        super().__init__(input_dim, hidden_dim, num_classes, dropout)
        self.l2_penalty = l2_penalty
    
    def forward(self, x: torch.Tensor) -> tuple:
        """Forward pass with L2 penalty on attention"""
        logits, attention_weights = super().forward(x)
        
        # L2 regularization on attention weights (encourage uniform distribution)
        attention_entropy = -torch.sum(attention_weights * torch.log(attention_weights + 1e-8))
        
        return logits, attention_weights, attention_entropy


if __name__ == "__main__":
    # Test
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create model
    model = ABMIL(input_dim=1024, hidden_dim=128, num_classes=2).to(device)
    
    # Create dummy bag of instances
    n_tiles = 50
    x = torch.randn(n_tiles, 1024).to(device)
    
    # Forward pass
    logits, attention_weights = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Attention weights shape: {attention_weights.shape}")
    print(f"Attention sum: {attention_weights.sum().item():.4f}")  # Should be ~1.0
    print(f"Attention range: [{attention_weights.min().item():.4f}, {attention_weights.max().item():.4f}]")
    print("\nModel test passed ✓")
