import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from torch_geometric.data import Data, Batch
import pandas as pd
import h5py
import ast
import json
import random
import numpy as np
from rdkit import Chem

def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set: return list(map(lambda s: x == s, allowable_set))[-1]
    return list(map(lambda s: x == s, allowable_set))

def one_of_k_encoding_unk(x, allowable_set):
    if x not in allowable_set: return [0] * len(allowable_set) + [1]
    return list(map(lambda s: x == s, allowable_set)) + [0]

def get_atom_features(atom):
    symbol = one_of_k_encoding_unk(atom.GetSymbol(), ['C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na', 'Ca', 'Fe', 'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb', 'Sn', 'Ag', 'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H', 'Li', 'Ge', 'Cu', 'Au', 'Ni', 'Cd', 'In', 'Mn', 'Zr', 'Cr', 'Pt', 'Hg', 'Pb', 'Unknown'])
    degree = one_of_k_encoding(atom.GetDegree(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    imp_val = one_of_k_encoding(atom.GetValence(Chem.ValenceType.IMPLICIT), [0, 1, 2, 3, 4, 5, 6])
    formal_charge = [atom.GetFormalCharge()]
    rad_elec = [atom.GetNumRadicalElectrons()]
    hyb = one_of_k_encoding_unk(str(atom.GetHybridization()), ['SP', 'SP2', 'SP3', 'SP3D', 'SP3D2'])
    arom = [1 if atom.GetIsAromatic() else 0]
    num_hs = one_of_k_encoding(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])
    return symbol + degree + imp_val + formal_charge + rad_elec + hyb + arom + num_hs


def get_bond_features(bond):
    bond_types = [
        Chem.rdchem.BondType.SINGLE,
        Chem.rdchem.BondType.DOUBLE,
        Chem.rdchem.BondType.TRIPLE,
        Chem.rdchem.BondType.AROMATIC,
    ]
    stereo_types = [
        Chem.rdchem.BondStereo.STEREONONE,
        Chem.rdchem.BondStereo.STEREOANY,
        Chem.rdchem.BondStereo.STEREOZ,
        Chem.rdchem.BondStereo.STEREOE,
        Chem.rdchem.BondStereo.STEREOCIS,
        Chem.rdchem.BondStereo.STEREOTRANS,
    ]
    return (
        [float(bond.GetBondType() == bond_type) for bond_type in bond_types]
        + [float(bond.GetIsConjugated()), float(bond.IsInRing())]
        + [float(bond.GetStereo() == stereo) for stereo in stereo_types]
    )


class RNABindDataset(Dataset):
    def __init__(self, df, cfg, include_site_labels=False):
        self.include_site_labels = include_site_labels
        self.data = df
        self.cfg = cfg
        self.rna_vocab = {'A': 1, 'C': 2, 'G': 3, 'U': 4, 'T': 4, 'N': 5}

        with h5py.File(cfg.struct_h5_path, 'r') as f:
            self.struct_features_all = f[cfg.struct_h5_key][:]
        with h5py.File(cfg.struct_3d_h5_path, 'r') as f:
            self.struct_3d_features_all = f[cfg.struct_3d_h5_key][:]

    def _reconstruct_symmetric_matrix(self, triu_array, seq_len):
        mat = torch.zeros((seq_len, seq_len), dtype=torch.float32)
        idx = 0
        max_idx = len(triu_array)
        for i in range(seq_len):
            for j in range(i, seq_len):
                if idx < max_idx:
                    mat[i, j] = triu_array[idx]
                    mat[j, i] = triu_array[idx]
                idx += 1
        return mat

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        source = row['source']
        rna_seq = row['rna_sequence']
        seq_len = len(rna_seq)

        rnas = torch.tensor([self.rna_vocab.get(c.upper(), 5) for c in rna_seq], dtype=torch.long)

        label = 1.0 if source == "hariboss" else float(row["label"])
        labels = torch.tensor(label, dtype=torch.float32)
        binding_vec = torch.zeros(seq_len, dtype=torch.float32)
        if source == "hariboss" and self.include_site_labels:
            binding_vec = torch.tensor(json.loads(row["binding_vector"]), dtype=torch.float32)
            if binding_vec.shape != (seq_len,):
                raise ValueError(f"Invalid binding_vector length for row {idx}")

        h5_indices = ast.literal_eval(row['h5_indices'])

        target_idx_2d = int(h5_indices[self.cfg.struct_group_idx])
        s2d_triu = torch.tensor(self.struct_features_all[target_idx_2d], dtype=torch.float32)
        mat_2d = self._reconstruct_symmetric_matrix(s2d_triu, seq_len)
        is_stem_mask = (mat_2d.sum(dim=-1) >= 0.5).float()

        target_idx_3d = int(h5_indices[self.cfg.struct_3d_group_idx])
        c3d_triu = torch.tensor(self.struct_3d_features_all[target_idx_3d], dtype=torch.float32)
        pair_scores = self._reconstruct_symmetric_matrix(c3d_triu, seq_len)

        indices = torch.arange(seq_len)
        dist_matrix = torch.abs(indices.unsqueeze(0) - indices.unsqueeze(1))
        long_range_mask = (dist_matrix >= 24).float()
        pair_scores = pair_scores * long_range_mask

        smiles = row['sm_smiles']
        mol = Chem.MolFromSmiles(smiles) if pd.notna(smiles) else None
        if mol is None:
            x = torch.zeros(1, self.cfg.ligand_node_dim, dtype=torch.float32)
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty(
                (0, self.cfg.ligand_edge_dim), dtype=torch.float32
            )
        else:
            features = [get_atom_features(atom) for atom in mol.GetAtoms()]
            x = torch.tensor(features, dtype=torch.float32)
            edges_list, edge_features = [], []
            for bond in mol.GetBonds():
                i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                bond_feature = get_bond_features(bond)
                edges_list.extend([(i, j), (j, i)])
                edge_features.extend([bond_feature, bond_feature])
            if edges_list:
                edge_index = torch.tensor(
                    edges_list, dtype=torch.long
                ).t().contiguous()
                edge_attr = torch.tensor(edge_features, dtype=torch.float32)
            else:
                edge_index = torch.empty((2, 0), dtype=torch.long)
                edge_attr = torch.empty(
                    (0, self.cfg.ligand_edge_dim), dtype=torch.float32
                )

        graphs = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

        return rnas, graphs, labels, binding_vec, is_stem_mask, pair_scores


def custom_collate_fn(batch):
    rnas_list, graphs_list, labels_list, b_vecs_list, stem_masks_list, pair_scores_list = zip(*batch)

    rnas_padded = pad_sequence(rnas_list, batch_first=True, padding_value=0)
    b_vecs_padded = pad_sequence(b_vecs_list, batch_first=True, padding_value=0.0)
    stem_masks_padded = pad_sequence(stem_masks_list, batch_first=True, padding_value=0.0)

    labels_stacked = torch.stack(labels_list)
    graphs_batch = Batch.from_data_list(graphs_list)

    max_len = rnas_padded.size(1)
    batch_size = len(batch)
    pair_scores_padded = torch.zeros((batch_size, max_len, max_len), dtype=torch.float32)
    for i, mat in enumerate(pair_scores_list):
        l = mat.size(0)
        pair_scores_padded[i, :l, :l] = mat

    return rnas_padded, graphs_batch, labels_stacked, b_vecs_padded, stem_masks_padded, pair_scores_padded


def _seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loader(df, cfg, shuffle=False, include_site_labels=False):
    dataset = RNABindDataset(df, cfg, include_site_labels=include_site_labels)
    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    num_workers = cfg.num_workers
    loader_kwargs = {
        'batch_size': cfg.batch_size,
        'shuffle': shuffle,
        'collate_fn': custom_collate_fn,
        'num_workers': num_workers,
        'pin_memory': cfg.device.type == 'cuda' and shuffle,
        'worker_init_fn': _seed_worker if num_workers > 0 else None,
        'generator': generator,
    }
    if num_workers > 0:
        loader_kwargs['prefetch_factor'] = 2
    return DataLoader(dataset, **loader_kwargs)


def load_split(cfg, split, *, hariboss=False):
    if hariboss:
        path = cfg.data_dir / "hariboss" / f"hariboss_{split}.csv"
    else:
        subset = cfg.subset
        path = cfg.data_dir / cfg.dataset / subset / f"{subset}_{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing split CSV: {path}")
    frame = pd.read_csv(path)
    required = {"rna_sequence", "sm_smiles", "h5_indices"}
    if not hariboss:
        required.add("label")
    elif split == "test":
        required.add("binding_vector")
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
    if frame.empty or frame["rna_sequence"].isna().any():
        raise ValueError(f"{path}: expected nonempty RNA sequences")
    if not hariboss and not frame["label"].isin([0, 1]).all():
        raise ValueError(f"{path}: labels must be 0 or 1")
    frame["source"] = "hariboss" if hariboss else cfg.dataset
    if split != "train":
        frame["seq_len"] = frame["rna_sequence"].str.len()
        frame = frame.sort_values(by="seq_len").reset_index(drop=True)
    return frame


def load_training_data(cfg):
    interaction = load_split(cfg, "train")
    positives = interaction[interaction["label"] == 1]
    negatives = interaction[interaction["label"] == 0]
    limit = cfg.negative_ratio * len(positives)
    if len(negatives) > limit:
        negatives = negatives.sample(n=limit, random_state=cfg.seed)
    hariboss = load_split(cfg, "train", hariboss=True)
    data = pd.concat([positives, negatives, hariboss], ignore_index=True)
    return data.sample(frac=1.0, random_state=cfg.seed).reset_index(drop=True)


def labeled_site_rows(frame, split):
    if "binding_vector" not in frame:
        raise ValueError(f"HARIBOSS {split} requires binding_vector")
    if "has_site_label" in frame:
        frame = frame.loc[frame["has_site_label"] > 0.5]
    if frame.empty:
        raise ValueError(f"HARIBOSS {split} has no labeled site rows")
    return frame.reset_index(drop=True)


def load_site_validation(cfg, test):
    valid = load_split(cfg, "valid", hariboss=True)
    overlaps = pd.Series(False, index=valid.index)
    if "id" in valid and "id" in test:
        overlaps |= valid["id"].astype(str).isin(test["id"].astype(str))
    test_pairs = set(zip(test["rna_sequence"], test["sm_smiles"]))
    pair_overlap = pd.Series(
        [(sequence, smiles) in test_pairs
         for sequence, smiles in zip(valid["rna_sequence"], valid["sm_smiles"])],
        index=valid.index,
        dtype=bool,
    )
    overlaps |= pair_overlap
    return labeled_site_rows(valid.loc[~overlaps], "validation"), int(overlaps.sum())
