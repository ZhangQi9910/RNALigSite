import json

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from tqdm import tqdm

from config import LSE_VALUES
from data import labeled_site_rows, load_site_validation, load_split, make_loader
from metrics import BioPriorPostProcessor, MetricsEvaluator
from model import RNALigSite
from runtime import configure_logging, set_seed


def rank_metrics(y_true, y_prob):
    return (
        float(roc_auc_score(y_true, y_prob)),
        float(average_precision_score(y_true, y_prob)),
    )


def find_best_f1_threshold(y_true, y_prob):
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if thresholds.size == 0:
        return 0.5, 0.0
    f1 = 2.0 * precision[:-1] * recall[:-1] / (
        precision[:-1] + recall[:-1] + 1e-12
    )
    best_idx = int(np.nanargmax(f1))
    return float(thresholds[best_idx]), float(f1[best_idx])


def greedy_select(y_true, score_map, alpha_step, max_models):
    single_metrics = {
        name: rank_metrics(y_true, scores)
        for name, scores in score_map.items()
    }
    first = max(
        score_map,
        key=lambda name: (single_metrics[name][1], single_metrics[name][0]),
    )
    weights = {first: 1.0}
    ensemble_scores = score_map[first].copy()
    _, current_auprc = rank_metrics(y_true, ensemble_scores)
    selected = {first}
    history = [(first, 1.0, current_auprc)]

    alpha_values = np.arange(alpha_step, 1.0, alpha_step, dtype=np.float64)
    while len(selected) < max_models:
        best_addition = None
        for name, candidate_scores in score_map.items():
            if name in selected:
                continue
            for alpha in alpha_values:
                trial_scores = (
                    (1.0 - alpha) * ensemble_scores
                    + alpha * candidate_scores
                )
                auc, auprc = rank_metrics(y_true, trial_scores)
                trial = {
                    "name": name,
                    "alpha": float(alpha),
                    "scores": trial_scores,
                    "auc": auc,
                    "auprc": auprc,
                }
                if best_addition is None or (
                    trial["auprc"],
                    trial["auc"],
                ) > (
                    best_addition["auprc"],
                    best_addition["auc"],
                ):
                    best_addition = trial

        if (
            best_addition is None
            or best_addition["auprc"] <= current_auprc + 1e-6
        ):
            break

        alpha = best_addition["alpha"]
        weights = {
            name: weight * (1.0 - alpha)
            for name, weight in weights.items()
        }
        weights[best_addition["name"]] = alpha
        ensemble_scores = best_addition["scores"]
        current_auprc = best_addition["auprc"]
        selected.add(best_addition["name"])
        history.append((best_addition["name"], alpha, current_auprc))

    return weights, ensemble_scores, history


def weighted_scores(score_map, weights):
    return sum(weights[name] * score_map[name] for name in weights)


def find_checkpoints(cfg, directory, task=None):
    candidates = {}
    for r_value in LSE_VALUES:
        path = directory / cfg.checkpoint_name(r_value, task)
        if not path.is_file():
            path = directory / cfg.archive_name(r_value, task)
        if path.is_file():
            candidates[r_value] = path
    if len(candidates) != len(LSE_VALUES):
        missing = [f"{value:.1f}" for value in LSE_VALUES if value not in candidates]
        kind = f" {task}" if task else ""
        raise FileNotFoundError(
            f"{directory}: missing {cfg.subset}{kind} checkpoints for r={', '.join(missing)}"
        )
    return candidates


@torch.no_grad()
def score_batches(cfg, model, loader, *, site=False, description=None):
    model.eval()
    outputs = []
    labels = []
    batches = tqdm(loader, desc=description, leave=False) if description else loader
    for rnas, graphs, targets, binding, stems, pair_scores in batches:
        rnas = rnas.to(cfg.device)
        with torch.amp.autocast("cuda", enabled=cfg.device.type == "cuda"):
            global_scores, site_scores = model(
                rnas, graphs.to(cfg.device), pair_scores.to(cfg.device)
            )
            if site and not cfg.supervised:
                site_scores = BioPriorPostProcessor.apply_priors(
                    site_scores, global_scores, stems.to(cfg.device), penalty=0.0
                )
        if site:
            mask = rnas != 0
            outputs.append(site_scores[mask].float().cpu().numpy())
            labels.append(binding[mask.cpu()].numpy())
        else:
            outputs.append(global_scores.float().cpu().numpy())
            labels.append(targets.numpy())
    return np.concatenate(labels), np.concatenate(outputs)


def collect_scores(cfg, model, loader, candidates, selected, *, site=False):
    expected_labels = None
    scores = {}
    for r_value in selected:
        cfg.lse_r = r_value
        state = torch.load(candidates[r_value], map_location=cfg.device, weights_only=True)
        model.load_state_dict(state)
        labels, outputs = score_batches(
            cfg, model, loader, site=site, description=f"r={r_value:.1f}"
        )
        if expected_labels is None:
            expected_labels = labels
        elif not np.array_equal(labels, expected_labels):
            raise RuntimeError("Labels are not aligned across checkpoint predictions.")
        scores[r_value] = outputs
    return expected_labels, scores


def evaluate_supervised_sites(cfg, model, candidates, test, logger):
    valid, removed = load_site_validation(cfg, test)
    logger.info("HARIBOSS validation: removed %d test-overlap rows, kept %d.", removed, len(valid))
    valid_loader = make_loader(valid, cfg, include_site_labels=True)
    labels, valid_scores = collect_scores(cfg, model, valid_loader, candidates, candidates, site=True)
    ranks = {value: rank_metrics(labels, scores) for value, scores in valid_scores.items()}
    selected = max(ranks, key=lambda value: (ranks[value][1], ranks[value][0]))
    threshold, valid_f1 = find_best_f1_threshold(labels, valid_scores[selected])
    logger.info(
        "Selected site r=%.1f | validation AUC=%.4f | AUPRC=%.4f | threshold=%.6f",
        selected, *ranks[selected], threshold,
    )
    test_loader = make_loader(labeled_site_rows(test, "test"), cfg, include_site_labels=True)
    labels, scores = collect_scores(cfg, model, test_loader, candidates, [selected], site=True)
    return labels, scores[selected], {
        "site_checkpoint_r": selected,
        "site_threshold": threshold,
        "site_validation_f1": valid_f1,
    }


def evaluate(cfg, checkpoint_dir):
    candidates = find_checkpoints(cfg, checkpoint_dir, "interaction" if cfg.supervised else None)
    site_candidates = find_checkpoints(cfg, checkpoint_dir, "site") if cfg.supervised else None
    valid = make_loader(load_split(cfg, "valid"), cfg)
    test = make_loader(load_split(cfg, "test"), cfg)
    hariboss_test = load_split(cfg, "test", hariboss=True)
    set_seed(cfg.seed)
    logger = configure_logging(cfg.run_dir / "evaluate.log")
    model = RNALigSite(cfg).to(cfg.device)

    logger.info("Selecting the %s ensemble from %d candidates.", cfg.subset, len(candidates))
    valid_labels, valid_scores = collect_scores(cfg, model, valid, candidates, candidates)
    weights, ensemble, history = greedy_select(valid_labels, valid_scores, alpha_step=0.05, max_models=5)
    for r_value, alpha, ap in history:
        logger.info("Selected r=%.1f | mixing weight=%.2f | validation AUPRC=%.4f", r_value, alpha, ap)
    threshold, val_f1 = find_best_f1_threshold(valid_labels, ensemble)

    test_labels, test_scores = collect_scores(cfg, model, test, candidates, weights)
    predicted = weighted_scores(test_scores, weights)
    interaction = MetricsEvaluator.eval_global(test_labels, predicted, predicted >= threshold)

    if cfg.supervised:
        site_labels, predicted_sites, site_details = evaluate_supervised_sites(
            cfg, model, site_candidates, hariboss_test, logger
        )
    else:
        hariboss = make_loader(hariboss_test, cfg, include_site_labels=True)
        site_labels, site_scores = collect_scores(cfg, model, hariboss, candidates, weights, site=True)
        predicted_sites = weighted_scores(site_scores, weights)
        site_details = {"site_threshold": 0.05, "site_stem_weight": 0.0}
    site = MetricsEvaluator.eval_site_gpu(
        torch.as_tensor(site_labels), torch.as_tensor(predicted_sites), site_details["site_threshold"]
    )
    site["AUC"], site["AUPRC"] = rank_metrics(site_labels, predicted_sites)

    report = {
        "dataset": cfg.dataset,
        "split": "random",
        "supervision": cfg.supervision,
        "ensemble_weights": {f"{value:.1f}": weight for value, weight in weights.items()},
        "interaction_threshold": threshold,
        "validation_f1": val_f1,
        **site_details,
        "interaction_test": {key: float(value) for key, value in interaction.items()},
        "hariboss_site_test": site,
    }
    logger.info("%s interaction test: %s", cfg.subset, report["interaction_test"])
    logger.info("HARIBOSS site test: %s", site)
    output = cfg.run_dir / "metrics.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    logger.info("Saved %s", output)
