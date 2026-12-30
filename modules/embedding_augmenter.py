
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, Dict
from pathlib import Path
import warnings


class IndependentMLP(nn.Module):
    """
    Independent MLP variant - assumes embedding dimensions are independent.
    Processes each dimension separately with small MLPs.

    This is the simpler, faster variant (MLP_Ind in the paper).
    """

    def __init__(self, feature_dim: int = 1024, hidden_dim: int = 4, dropout: float = 0.0):
        """
        Initialize independent MLP.

        Args:
            feature_dim: Dimension of patch embeddings (e.g., 1024 for UNI features)
            hidden_dim: Hidden dimension for per-feature MLP
            dropout: Dropout rate for regularization
        """
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim

        self.mlp = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden_dim, 1)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights with Xavier initialization."""
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, z: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            z: Random noise [batch_size, feature_dim] or [batch_size, n_patches, feature_dim]
            h: Original embeddings [batch_size, feature_dim] or [batch_size, n_patches, feature_dim]

        Returns:
            Augmented embeddings (same shape as h)
        """
        input_shape = h.shape
        if len(input_shape) == 3:
            batch_size, n_patches, feature_dim = input_shape
            h = h.reshape(-1, feature_dim)
            z = z.reshape(-1, feature_dim)

        outputs = []
        for j in range(self.feature_dim):
            input_j = torch.stack([z[:, j], h[:, j]], dim=1)
            output_j = self.mlp(input_j)
            outputs.append(output_j)

        h_tilde = torch.cat(outputs, dim=1)

        if len(input_shape) == 3:
            h_tilde = h_tilde.reshape(batch_size, n_patches, feature_dim)

        return h_tilde


class ExpressiveMLP(nn.Module):
    """
    Expressive MLP variant - models all-to-all interactions between features.
    Uses a larger MLP with encoder-decoder architecture.

    This is the more powerful variant (MLP_Exp in the paper).
    """

    def __init__(self, feature_dim: int = 1024, bottleneck_dim: int = 256, dropout: float = 0.1):
        """
        Initialize expressive MLP.

        Args:
            feature_dim: Dimension of patch embeddings
            bottleneck_dim: Bottleneck dimension in encoder-decoder
            dropout: Dropout rate for regularization
        """
        super().__init__()
        self.feature_dim = feature_dim
        self.bottleneck_dim = bottleneck_dim

        self.encoder = nn.Sequential(
            nn.Linear(2 * feature_dim, feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(feature_dim, bottleneck_dim),
            nn.ReLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(feature_dim, feature_dim)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights with Xavier initialization."""
        for module in list(self.encoder) + list(self.decoder):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, z: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            z: Random noise [batch_size, feature_dim] or [batch_size, n_patches, feature_dim]
            h: Original embeddings [batch_size, feature_dim] or [batch_size, n_patches, feature_dim]

        Returns:
            Augmented embeddings (same shape as h)
        """
        input_shape = h.shape
        if len(input_shape) == 3:
            batch_size, n_patches, feature_dim = input_shape
            h = h.reshape(-1, feature_dim)
            z = z.reshape(-1, feature_dim)

        combined = torch.cat([z, h], dim=1)

        encoded = self.encoder(combined)
        h_tilde = self.decoder(encoded)

        if len(input_shape) == 3:
            h_tilde = h_tilde.reshape(batch_size, n_patches, feature_dim)

        return h_tilde


class Discriminator(nn.Module):
    """
    Discriminator to distinguish real from generated embeddings.

    Can use either Independent or Expressive architecture.
    """

    def __init__(self, feature_dim: int = 1024, architecture: str = 'expressive',
                 hidden_dim: int = 4, bottleneck_dim: int = 256, dropout: float = 0.1):
        """
        Initialize discriminator.

        Args:
            feature_dim: Dimension of patch embeddings
            architecture: 'independent' or 'expressive'
            hidden_dim: Hidden dimension for independent architecture
            bottleneck_dim: Bottleneck dimension for expressive architecture
            dropout: Dropout rate
        """
        super().__init__()
        self.feature_dim = feature_dim
        self.architecture = architecture

        if architecture == 'independent':
            self.disc = nn.Sequential(
                nn.Linear(1, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                nn.Linear(hidden_dim, 1)
            )
        elif architecture == 'expressive':
            self.disc = nn.Sequential(
                nn.Linear(feature_dim, feature_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                nn.Linear(feature_dim // 2, bottleneck_dim),
                nn.ReLU(),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                nn.Linear(bottleneck_dim, 1)
            )
        else:
            raise ValueError(f"Unknown architecture: {architecture}")

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights with Xavier initialization."""
        for module in self.disc:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            h: Embeddings [batch_size, feature_dim] or [batch_size, n_patches, feature_dim]

        Returns:
            Discriminator scores [batch_size] or [batch_size, n_patches]
        """
        input_shape = h.shape

        if self.architecture == 'independent':
            if len(input_shape) == 3:
                batch_size, n_patches, feature_dim = input_shape
                h = h.reshape(-1, feature_dim)

            scores = []
            for j in range(self.feature_dim):
                h_j = h[:, j:j+1]
                score_j = self.disc(h_j)
                scores.append(score_j)

            output = torch.cat(scores, dim=1).mean(dim=1, keepdim=True)

            if len(input_shape) == 3:
                output = output.reshape(batch_size, n_patches)
                output = output.mean(dim=1)

        else:
            if len(input_shape) == 3:
                batch_size, n_patches, feature_dim = input_shape
                h = h.reshape(-1, feature_dim)
                output = self.disc(h).reshape(batch_size, n_patches)
                output = output.mean(dim=1)
            else:
                output = self.disc(h).squeeze(-1)

        return output


class EmbAugmenterGAN:
    """
    Complete GAN system for embedding space augmentation.

    Manages both generator and discriminator training.
    """

    def __init__(self,
                 feature_dim: int = 1024,
                 architecture: str = 'independent',
                 generator_hidden_dim: int = 4,
                 generator_bottleneck_dim: int = 256,
                 discriminator_hidden_dim: int = 4,
                 discriminator_bottleneck_dim: int = 256,
                 dropout: float = 0.0,
                 device: Optional[torch.device] = None):
        """
        Initialize EmbAugmenter GAN.

        Args:
            feature_dim: Dimension of patch embeddings
            architecture: 'independent' (faster) or 'expressive' (more powerful)
            generator_hidden_dim: Hidden dim for independent generator
            generator_bottleneck_dim: Bottleneck dim for expressive generator
            discriminator_hidden_dim: Hidden dim for independent discriminator
            discriminator_bottleneck_dim: Bottleneck dim for expressive discriminator
            dropout: Dropout rate
            device: Device for training
        """
        self.feature_dim = feature_dim
        self.architecture = architecture
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if architecture == 'independent':
            self.generator = IndependentMLP(
                feature_dim=feature_dim,
                hidden_dim=generator_hidden_dim,
                dropout=dropout
            )
        elif architecture == 'expressive':
            self.generator = ExpressiveMLP(
                feature_dim=feature_dim,
                bottleneck_dim=generator_bottleneck_dim,
                dropout=dropout
            )
        else:
            raise ValueError(f"Unknown architecture: {architecture}")

        self.discriminator = Discriminator(
            feature_dim=feature_dim,
            architecture=architecture,
            hidden_dim=discriminator_hidden_dim,
            bottleneck_dim=discriminator_bottleneck_dim,
            dropout=dropout
        )

        self.generator = self.generator.to(self.device)
        self.discriminator = self.discriminator.to(self.device)

    def save(self, path: str):
        """Save generator and discriminator."""
        torch.save({
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'feature_dim': self.feature_dim,
            'architecture': self.architecture
        }, path)
        print(f"Saved EmbAugmenter to {path}")

    def load(self, path: str):
        """Load generator and discriminator."""
        checkpoint = torch.load(path, map_location=self.device)
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        print(f"Loaded EmbAugmenter from {path}")

    def generate(self, h: torch.Tensor, z: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Generate augmented embeddings.

        Args:
            h: Original embeddings [batch_size, feature_dim] or [batch_size, n_patches, feature_dim]
            z: Random noise (generated if None)

        Returns:
            Augmented embeddings
        """
        self.generator.eval()
        with torch.no_grad():
            if z is None:
                z = torch.randn_like(h)

            h = h.to(self.device)
            z = z.to(self.device)

            h_aug = self.generator(z, h)

        return h_aug


def cosine_similarity_loss(h_real: torch.Tensor, h_fake: torch.Tensor) -> torch.Tensor:
    """
    Cosine similarity loss between real and fake embeddings.

    This encourages the generated embeddings to be close to the original.
    """
    h_real_norm = F.normalize(h_real, p=2, dim=-1)
    h_fake_norm = F.normalize(h_fake, p=2, dim=-1)

    cos_sim = (h_real_norm * h_fake_norm).sum(dim=-1)

    loss = (1 - cos_sim).mean()

    return loss


def create_emb_augmenter(architecture: str = 'independent',
                        feature_dim: int = 1024,
                        **kwargs) -> EmbAugmenterGAN:
    """
    Factory function to create EmbAugmenter.

    Args:
        architecture: 'independent' or 'expressive'
        feature_dim: Dimension of patch embeddings
        **kwargs: Additional arguments for EmbAugmenterGAN

    Returns:
        EmbAugmenterGAN instance
    """
    return EmbAugmenterGAN(
        feature_dim=feature_dim,
        architecture=architecture,
        **kwargs
    )


if __name__ == '__main__':
    print("Testing EmbAugmenter components...")

    batch_size = 8
    n_patches = 50
    feature_dim = 1024

    h = torch.randn(batch_size, n_patches, feature_dim)
    z = torch.randn(batch_size, n_patches, feature_dim)

    print(f"\nInput shape: {h.shape}")

    print("\n" + "="*60)
    print("Testing Independent Architecture (MLP_Ind)")
    print("="*60)

    gen_ind = IndependentMLP(feature_dim=feature_dim)
    disc_ind = Discriminator(feature_dim=feature_dim, architecture='independent')

    h_aug_ind = gen_ind(z, h)
    scores_real_ind = disc_ind(h)
    scores_fake_ind = disc_ind(h_aug_ind)

    print(f"Generator output shape: {h_aug_ind.shape}")
    print(f"Discriminator output shape (real): {scores_real_ind.shape}")
    print(f"Discriminator output shape (fake): {scores_fake_ind.shape}")
    print(f"Generator parameters: {sum(p.numel() for p in gen_ind.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in disc_ind.parameters()):,}")

    print("\n" + "="*60)
    print("Testing Expressive Architecture (MLP_Exp)")
    print("="*60)

    gen_exp = ExpressiveMLP(feature_dim=feature_dim, bottleneck_dim=256)
    disc_exp = Discriminator(feature_dim=feature_dim, architecture='expressive')

    h_aug_exp = gen_exp(z, h)
    scores_real_exp = disc_exp(h)
    scores_fake_exp = disc_exp(h_aug_exp)

    print(f"Generator output shape: {h_aug_exp.shape}")
    print(f"Discriminator output shape (real): {scores_real_exp.shape}")
    print(f"Discriminator output shape (fake): {scores_fake_exp.shape}")
    print(f"Generator parameters: {sum(p.numel() for p in gen_exp.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in disc_exp.parameters()):,}")

    print("\n" + "="*60)
    print("Testing Cosine Similarity Loss")
    print("="*60)

    cos_loss = cosine_similarity_loss(h, h_aug_ind)
    print(f"Cosine similarity loss: {cos_loss.item():.4f}")

    print("\n" + "="*60)
    print("Testing Complete GAN System")
    print("="*60)

    gan = EmbAugmenterGAN(feature_dim=feature_dim, architecture='independent')
    h_generated = gan.generate(h)
    print(f"Generated embeddings shape: {h_generated.shape}")

    import tempfile
    with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
        temp_path = f.name

    gan.save(temp_path)
    gan_loaded = EmbAugmenterGAN(feature_dim=feature_dim, architecture='independent')
    gan_loaded.load(temp_path)

    import os
    os.remove(temp_path)

    print("\n✅ All EmbAugmenter components working correctly!")
