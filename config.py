from dataclasses import dataclass
from pathlib import Path

import torch

LSE_VALUES = tuple(value / 2 for value in range(8, 21))


@dataclass
class Config:
    dataset: str
    data_dir: Path
    features_dir: Path
    run_dir: Path
    device: torch.device
    num_workers: int
    supervision: str = "weak"
    seed: int = 42
    batch_size: int = 32
    max_epochs: int = 200
    patience: int = 20
    negative_ratio: int = 10
    wsl_alpha: float = 0.55
    wsl_gamma: float = 2.0
    aux_lse_loss_weight: float = 0.30
    aux_match_loss_weight: float = 0.10
    ranking_loss_weight: float = 0.10
    lse_r: float = 5.0
    fusion_dim: int = 128
    vocab_size: int = 30
    ligand_node_dim: int = 77
    ligand_edge_dim: int = 12
    n_heads: int = 4
    num_layers: int = 3
    struct_group_idx: int = 0
    struct_3d_group_idx: int = 0
    struct_h5_key: str = "s2d_triu"
    struct_3d_h5_key: str = "c3d_triu"
    interaction_min_epochs: int = 20
    interaction_min_delta: float = 5e-4
    site_frozen_max_epochs: int = 100
    site_unfrozen_max_epochs: int = 50
    site_min_epochs: int = 10
    site_patience: int = 15
    site_min_delta: float = 1e-3
    site_head_lr: float = 3e-4
    site_backbone_lr: float = 3e-5

    @property
    def supervised(self):
        return self.supervision == "supervised"

    @property
    def subset(self):
        return f"{self.dataset}_random"

    @property
    def struct_h5_path(self):
        return self.features_dir / "ERNIE_2D_features.h5"

    @property
    def struct_3d_h5_path(self):
        return self.features_dir / "RhoFold_3D_features.h5"

    @property
    def checkpoint_dir(self):
        return self.run_dir / "checkpoints"

    def checkpoint_name(self, r_value, task=None):
        suffix = f"_best_{task}" if task else ""
        return f"rnaligsite_{self.subset}_r{r_value:.1f}{suffix}.pth"

    def archive_name(self, r_value, task=None):
        mode = "_site_sup_dualhead_twostage" if task else ""
        dataset = "_biosensor_random" if self.dataset == "biosensor" else ""
        suffix = f"_best_{task}" if task else ""
        return f"wsl_drug_3D_E5_all_r_rank010{mode}{dataset}_r{r_value:.1f}{suffix}.pth"
