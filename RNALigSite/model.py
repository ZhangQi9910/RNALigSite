import torch
import torch.nn as nn
import torch.nn.functional as F
from modules import BioRelativePositionEncoding, CrossModalTransformer, ModalityEmbedding
from torch_geometric.utils import to_dense_batch
from torch_geometric.nn import GINEConv

class RNAStructureEncoder(nn.Module):
    def __init__(self, d_model, num_layers=3):
        super().__init__()
        self.num_layers = num_layers
        self.convs = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(num_layers)
        ])

    def forward(self, h_rna, adjacency_norm):
        h_out = h_rna
        for i in range(self.num_layers):
            h_spatial = torch.bmm(adjacency_norm, h_out)
            h_out = self.norms[i](h_out + F.gelu(self.convs[i](h_spatial)))
        return h_out


class DrugGINEEncoder(nn.Module):
    def __init__(self, node_dim, edge_dim, d_model, num_layers=3):
        super().__init__()
        self.node_proj = nn.Linear(node_dim, d_model)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            update_mlp = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Linear(d_model * 2, d_model),
            )
            self.convs.append(
                GINEConv(update_mlp, train_eps=True, edge_dim=edge_dim)
            )
            self.norms.append(nn.LayerNorm(d_model))

    def forward(self, x, edge_index, edge_attr):
        h = self.node_proj(x)
        for conv, norm in zip(self.convs, self.norms):
            h_update = F.gelu(conv(h, edge_index, edge_attr))
            h = norm(h + h_update)
        return h


class MILLSELayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def forward(self, s_r, rna_mask):
        r = self.cfg.lse_r
        s_r = s_r.masked_fill(rna_mask, 0.0)
        L_r = (~rna_mask).sum(dim=1).float()
        L_r = torch.clamp(L_r, min=1.0)
        exp_term = torch.exp(r * s_r)
        exp_term = exp_term.masked_fill(rna_mask, 0.0)
        sum_exp = exp_term.sum(dim=1)
        s_global = (1.0 / r) * torch.log(sum_exp / L_r + 1e-8)
        s_global = torch.clamp(s_global, min=1e-7, max=1.0 - 1e-7)
        return s_global


class RNALigSite(nn.Module):
    """The weakly supervised interaction and site predictor."""

    def __init__(self, cfg):
        super().__init__()
        self.d_model = cfg.fusion_dim

        self.rna_proj = nn.Embedding(cfg.vocab_size, self.d_model, padding_idx=0)
        self.drug_gnn = DrugGINEEncoder(
            cfg.ligand_node_dim, cfg.ligand_edge_dim, self.d_model, num_layers=3
        )
        self.drug_proj = nn.Linear(self.d_model, self.d_model)

        self.rna_3d_extractor = RNAStructureEncoder(self.d_model, num_layers=3)

        self.modality_embed = ModalityEmbedding(self.d_model)
        self.pos_encoder = BioRelativePositionEncoding(max_len=2000, d_model=self.d_model)
        self.transformer = CrossModalTransformer(self.d_model, cfg.n_heads, cfg.num_layers)

        self.supervised = cfg.supervised
        if self.supervised:
            self.mil_site_head = self._site_head()
            self.supervised_site_head = self._site_head()
        else:
            self.site_head = self._site_head(nn.Sigmoid())
        self.lse_pool = MILLSELayer(cfg)

        self.match_mlp = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.d_model * 2, self.d_model),
            nn.GELU()
        )
        self.match_head = nn.Sequential(
            nn.Linear(self.d_model, 1),
            nn.Sigmoid()
        )
        self.pure_global_head = nn.Sequential(
            nn.Linear(self.d_model * 4, self.d_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(self.d_model * 2, 1),
            nn.Sigmoid()
        )

    def _site_head(self, *output_layers):
        return nn.Sequential(
            nn.Linear(self.d_model, 64), nn.GELU(), nn.Linear(64, 1), *output_layers
        )

    def forward(self, rnas, graphs, pair_scores, return_aux=False, *, site_logits=False):
        rna_mask = (rnas == 0)
        h_rna = self.rna_proj(rnas)

        eye = torch.eye(pair_scores.size(1), device=h_rna.device).unsqueeze(0)
        adjacency = pair_scores + eye
        degree = adjacency.sum(dim=-1, keepdim=True)
        adjacency_norm = adjacency / torch.clamp(degree, min=1.0)

        h_rna = self.rna_3d_extractor(h_rna, adjacency_norm)

        h_node = self.drug_gnn(graphs.x, graphs.edge_index, graphs.edge_attr)
        x_dense, drug_mask_valid = to_dense_batch(h_node, graphs.batch)
        h_drug = self.drug_proj(x_dense)
        drug_mask = ~drug_mask_valid

        h_rna, h_drug = self.modality_embed(h_rna, h_drug)
        pos_r = torch.arange(h_rna.size(1), device=h_rna.device).unsqueeze(0)
        h_rna = h_rna + self.pos_encoder.pe_rna(pos_r)

        h_out = self.transformer(h_rna, h_drug, rna_mask, drug_mask)

        seq_len_r = h_rna.size(1)
        h_out_rna = h_out[:, 0:seq_len_r, :]
        h_out_drug = h_out[:, seq_len_r:, :]

        if self.supervised:
            s_r_raw = torch.sigmoid(self.mil_site_head(h_out_rna).squeeze(-1))
            supervised_logits = self.supervised_site_head(h_out_rna).squeeze(-1)
            if site_logits:
                return supervised_logits
        else:
            s_r_raw = self.site_head(h_out_rna).squeeze(-1)
        s_global_lse = self.lse_pool(s_r_raw, rna_mask)

        s_r_scaled = s_r_raw * 10.0
        s_r_masked = s_r_scaled.masked_fill(rna_mask, -10000.0)
        pocket_attn = F.softmax(s_r_masked, dim=1)
        h_rna_pocket = (h_out_rna * pocket_attn.unsqueeze(-1)).sum(dim=1)

        drug_mask_float = drug_mask.unsqueeze(-1).float()
        valid_drug_lens = (1.0 - drug_mask_float).sum(dim=1).clamp(min=1.0)
        h_drug_pooled = (h_out_drug * (1.0 - drug_mask_float)).sum(dim=1) / valid_drug_lens

        rna_mask_float = rna_mask.unsqueeze(-1).float()
        valid_rna_lens = (1.0 - rna_mask_float).sum(dim=1).clamp(min=1.0)
        h_rna_global = (h_out_rna * (1.0 - rna_mask_float)).sum(dim=1) / valid_rna_lens
        pure_global_feat = torch.cat([
            h_rna_global,
            h_drug_pooled,
            h_rna_global * h_drug_pooled,
            torch.abs(h_rna_global - h_drug_pooled)
        ], dim=-1)
        pure_global_prob = self.pure_global_head(pure_global_feat).squeeze(-1)

        h_interact = h_rna_pocket * h_drug_pooled
        h_refined = h_interact + self.match_mlp(h_interact)
        match_prob = self.match_head(h_refined).squeeze(-1)

        mil_global = s_global_lse * match_prob
        s_global = mil_global

        if return_aux:
            return s_global, s_r_raw, s_global_lse, match_prob, mil_global, pure_global_prob
        if self.supervised:
            return s_global, torch.sigmoid(supervised_logits)
        return s_global, s_r_raw
