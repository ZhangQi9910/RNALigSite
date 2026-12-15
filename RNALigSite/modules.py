import torch
import torch.nn as nn


class ModalityEmbedding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.rna_embed = nn.Parameter(torch.randn(1, 1, d_model))
        self.drug_embed = nn.Parameter(torch.randn(1, 1, d_model))
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, h_rna, h_drug):
        h_rna_prime = h_rna + self.rna_embed
        h_drug_prime = h_drug + self.drug_embed
        return self.layer_norm(h_rna_prime), self.layer_norm(h_drug_prime)


class BioRelativePositionEncoding(nn.Module):
    """Learned position embeddings with archived parameter names."""

    def __init__(self, max_len, d_model):
        super().__init__()
        self.pe_rna = nn.Embedding(max_len, d_model)
        self.pe_drug = nn.Embedding(max_len, d_model)

    def forward(self, h_rna, h_drug):
        seq_len_r = h_rna.size(1)
        seq_len_d = h_drug.size(1)

        pos_r = torch.arange(seq_len_r, device=h_rna.device).unsqueeze(0)
        pos_d = torch.arange(seq_len_d, device=h_drug.device).unsqueeze(0)

        h_rna_sec = h_rna + self.pe_rna(pos_r)
        h_drug_sec = h_drug + self.pe_drug(pos_d)
        return h_rna_sec, h_drug_sec


class CrossModalTransformer(nn.Module):
    def __init__(self, d_model, n_heads=4, num_layers=3):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, h_rna, h_drug, rna_mask, drug_mask):
        h_in = torch.cat([h_rna, h_drug], dim=1)
        combined_mask = torch.cat([rna_mask, drug_mask], dim=1)
        h_out = self.encoder(h_in, src_key_padding_mask=combined_mask)
        return h_out
