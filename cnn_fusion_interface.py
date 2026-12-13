"""
Sanitized PyTorch interface for the Multi-View Physics-Informed Late Fusion CNN.

Processes three standard clinical infrared views (anterior, oblique-left 45 deg,
oblique-right 45 deg) with weight-sharing and fuses 6 calibrated physical
descriptors (e.g., delta_T_max, radial temperature gradient) prior to classification.
"""

import torch
import torch.nn as nn


class PhysicsInformedMultiViewCNN(nn.Module):
    """
    Reference architecture specification for Multi-View Late Fusion.
    Input image tensor: (batch, num_views=3, channels=3, H=145, W=300)
    Input physics tensor: (batch, 6)
    """

    def __init__(self, num_classes: int = 2, num_physics_features: int = 6):
        super().__init__()
        self.num_physics_features = num_physics_features

        # Weight-shared 4-block CNN backbone -> 128-dim GAP embedding per view
        self.backbone_out_dim = 128
        self.physics_proj_dim = 16

        self.physics_projector = nn.Sequential(
            nn.Linear(num_physics_features, self.physics_proj_dim),
            nn.LayerNorm(self.physics_proj_dim),
            nn.ReLU(),
            nn.Dropout(p=0.2),
        )

        fused_dim = self.backbone_out_dim * 3 + self.physics_proj_dim  # 400
        self.classifier = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, 128),
            nn.ReLU(),
            nn.Dropout(p=0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, views: torch.Tensor, physics_descriptors: torch.Tensor) -> torch.Tensor:
        """Forward pass signature; trained weights and full feature extractor withheld."""
        raise NotImplementedError("Trained weights and full feature extractor withheld in showcase repo.")
