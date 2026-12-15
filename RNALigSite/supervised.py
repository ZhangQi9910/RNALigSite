import json

import torch
from sklearn.metrics import average_precision_score
from tqdm import tqdm

from data import labeled_site_rows, load_site_validation, load_split, make_loader
from evaluate import score_batches
from runtime import save_checkpoint


def prepare_site_training(cfg):
    training = labeled_site_rows(load_split(cfg, "train", hariboss=True), "train")
    test = load_split(cfg, "test", hariboss=True)
    validation, removed = load_site_validation(cfg, test)
    positives = negatives = 0
    for encoded in training["binding_vector"]:
        values = json.loads(encoded)
        positives += int(sum(values))
        negatives += len(values) - int(sum(values))
    if not positives:
        raise ValueError("HARIBOSS train contains no positive site labels")
    return training, validation, negatives / positives, removed


def run_site_stage(cfg, model, loaders, criterion, optimizer, modules, max_epochs,
                   stage_name, checkpoint, best_ap, logger):
    training, validation = loaders
    patience_reference = -1.0
    stale_epochs = 0
    for epoch in range(1, max_epochs + 1):
        model.eval()
        for module in modules:
            module.train()
        total_loss = 0.0
        for rnas, graphs, _, binding, _, pair_scores in tqdm(
            training, desc=f"r={cfg.lse_r:.1f} {stage_name} epoch {epoch}", leave=False
        ):
            rnas = rnas.to(cfg.device)
            mask = rnas != 0
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                rnas, graphs.to(cfg.device), pair_scores.to(cfg.device), site_logits=True
            )
            loss = criterion(logits[mask], binding.to(cfg.device)[mask])
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        labels, scores = score_batches(cfg, model, validation, site=True)
        ap = float(average_precision_score(labels, scores))
        logger.info(
            "r=%.1f | %s | epoch=%d | loss=%.4f | HARIBOSS val AUPRC=%.4f",
            cfg.lse_r, stage_name, epoch, total_loss / len(training), ap,
        )
        if ap > best_ap:
            best_ap = ap
            save_checkpoint(model, checkpoint)
        if ap > patience_reference + cfg.site_min_delta:
            patience_reference = ap
            stale_epochs = 0
        else:
            stale_epochs += 1
        if epoch >= cfg.site_min_epochs and stale_epochs >= cfg.site_patience:
            break
    return best_ap


def train_site_head(cfg, model, interaction_checkpoint, site_data, logger):
    training, validation, pos_weight, removed = site_data
    logger.info("HARIBOSS validation: removed %d test-overlap rows, kept %d.", removed, len(validation))
    loaders = (
        make_loader(training, cfg, shuffle=True, include_site_labels=True),
        make_loader(validation, cfg, include_site_labels=True),
    )
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=cfg.device))
    site_checkpoint = cfg.checkpoint_dir / cfg.checkpoint_name(cfg.lse_r, "site")
    model.load_state_dict(torch.load(interaction_checkpoint, map_location=cfg.device, weights_only=True))
    head = model.supervised_site_head
    final_layer = model.transformer.encoder.layers[-1]
    model.requires_grad_(False)
    head.requires_grad_(True)
    frozen = torch.optim.AdamW(head.parameters(), lr=cfg.site_head_lr, weight_decay=1e-4)
    best_ap = run_site_stage(
        cfg, model, loaders, criterion, frozen, (head,), cfg.site_frozen_max_epochs,
        "site-head-frozen", site_checkpoint, -1.0, logger,
    )

    model.load_state_dict(torch.load(site_checkpoint, map_location=cfg.device, weights_only=True))
    final_layer.requires_grad_(True)
    unfrozen = torch.optim.AdamW(
        [{"params": head.parameters(), "lr": cfg.site_head_lr},
         {"params": final_layer.parameters(), "lr": cfg.site_backbone_lr}],
        weight_decay=1e-4,
    )
    best_ap = run_site_stage(
        cfg, model, loaders, criterion, unfrozen, (head, final_layer), cfg.site_unfrozen_max_epochs,
        "site-last-layer-unfrozen", site_checkpoint, best_ap, logger,
    )
    logger.info("Saved %s | best HARIBOSS validation AUPRC=%.4f", site_checkpoint, best_ap)
