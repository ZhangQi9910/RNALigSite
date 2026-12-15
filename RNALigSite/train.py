import math

import torch
from torch.nn import functional as F
from tqdm import tqdm

from config import LSE_VALUES
from data import load_split, load_training_data, make_loader
from evaluate import score_batches
from metrics import MetricsEvaluator, WSLLoss
from model import RNALigSite
from runtime import configure_logging, save_checkpoint, set_seed


def pairwise_ranking_loss(scores, labels):
    positives = scores[labels > 0.5]
    negatives = scores[labels <= 0.5]
    if positives.numel() == 0 or negatives.numel() == 0:
        return scores.sum() * 0.0
    positive_logits = torch.logit(positives.clamp(1e-7, 1.0 - 1e-7))
    negative_logits = torch.logit(negatives.clamp(1e-7, 1.0 - 1e-7))
    return F.softplus(-(positive_logits[:, None] - negative_logits[None, :])).mean()


def training_loss(outputs, labels, rnas, criterion, cfg):
    global_scores, site_scores, lse_scores, match_scores, _, _ = outputs
    negative_positions = (rnas != 0).float() * (labels == 0).float().unsqueeze(-1)
    sparse_loss = (site_scores * negative_positions).sum() / negative_positions.sum().clamp(min=1.0)
    return (
        criterion(global_scores, labels)
        + cfg.aux_lse_loss_weight * criterion(lse_scores, labels)
        + cfg.aux_match_loss_weight * criterion(match_scores, labels)
        + 0.001 * sparse_loss
        + cfg.ranking_loss_weight * pairwise_ranking_loss(global_scores, labels)
    )


def train_candidate(cfg, r_value, training_data, validation_data, logger):
    cfg.lse_r = r_value
    train_loader = make_loader(training_data, cfg, shuffle=True)
    valid_loader = make_loader(validation_data, cfg)
    model = RNALigSite(cfg).to(cfg.device)
    criterion = WSLLoss(alpha=cfg.wsl_alpha, gamma=cfg.wsl_gamma)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    total_steps = len(train_loader) * cfg.max_epochs
    warmup_steps = max(1, int(total_steps * 0.05))

    def lr_multiplier(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    task = "interaction" if cfg.supervised else None
    checkpoint = cfg.checkpoint_dir / cfg.checkpoint_name(r_value, task)
    min_epochs = cfg.interaction_min_epochs if cfg.supervised else 1
    min_delta = cfg.interaction_min_delta if cfg.supervised else 0.0
    best_ap = -1.0
    patience_reference = -1.0
    stale_epochs = 0
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        loss_total = 0.0
        for rnas, graphs, targets, _, _, pair_scores in tqdm(
            train_loader, desc=f"r={r_value:.1f}, epoch {epoch}", leave=False
        ):
            rnas = rnas.to(cfg.device)
            targets = targets.to(cfg.device)
            optimizer.zero_grad()
            outputs = model(rnas, graphs.to(cfg.device), pair_scores.to(cfg.device), return_aux=True)
            loss = training_loss(outputs, targets, rnas, criterion, cfg)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_total += loss.item()

        labels, scores = score_batches(cfg, model, valid_loader)
        metrics = MetricsEvaluator.eval_global(labels, scores, scores >= 0.5)
        logger.info(
            "r=%.1f | epoch=%d | loss=%.4f | val F1@0.5=%.4f | val AUC=%.4f | val AUPRC=%.4f",
            r_value, epoch, loss_total / len(train_loader), metrics["F1"], metrics["AUC"], metrics["AUPRC"],
        )
        score = metrics["AUPRC"]
        if score > best_ap:
            best_ap = score
            save_checkpoint(model, checkpoint)
        if score > patience_reference + min_delta:
            patience_reference = score
            stale_epochs = 0
        else:
            stale_epochs += 1
        if epoch >= min_epochs and stale_epochs >= cfg.patience:
            logger.info("Early stopping for r=%.1f.", r_value)
            break

    logger.info("Saved %s | best validation AUPRC=%.4f", checkpoint, best_ap)
    return model, checkpoint


def train(cfg):
    training_data = load_training_data(cfg)
    validation_data = load_split(cfg, "valid")
    if cfg.supervised:
        from supervised import prepare_site_training, train_site_head

        site_data = prepare_site_training(cfg)
    try:
        cfg.checkpoint_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise ValueError(f"Checkpoint directory already exists: {cfg.checkpoint_dir}. Choose a new --run-dir.") from exc

    set_seed(cfg.seed)
    logger = configure_logging(cfg.run_dir / "train.log")
    logger.info("Dataset=%s | supervision=%s | device=%s | seed=%d", cfg.subset, cfg.supervision, cfg.device, cfg.seed)
    logger.info("Training pairs by source: %s", training_data["source"].value_counts().to_dict())
    for r_value in LSE_VALUES:
        model, checkpoint = train_candidate(cfg, r_value, training_data, validation_data, logger)
        if cfg.supervised:
            train_site_head(cfg, model, checkpoint, site_data, logger)
