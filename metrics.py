import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score


class WSLLoss(nn.Module):
    def __init__(self, alpha=0.85, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, s_global, y_true):
        probs = torch.clamp(s_global, min=1e-7, max=1.0 - 1e-7)
        y_true = y_true.float()

        bce_pos = -y_true * torch.log(probs)
        bce_neg = -(1.0 - y_true) * torch.log(1.0 - probs)

        loss_pos = self.alpha * torch.pow(1.0 - probs, self.gamma) * bce_pos
        loss_neg = (1.0 - self.alpha) * torch.pow(probs, self.gamma) * bce_neg

        return torch.mean(loss_pos + loss_neg)


class BioPriorPostProcessor:
    @staticmethod
    def apply_priors(s_r, s_global, is_stem_mask, penalty):
        s_r_calibrated = s_r * s_global.unsqueeze(-1)
        window_size = 3
        s_r_padded = F.pad(s_r_calibrated.unsqueeze(1), (window_size//2, window_size//2), mode='replicate')
        s_r_smoothed = F.avg_pool1d(s_r_padded, kernel_size=window_size, stride=1).squeeze(1)

        domain_mask = 1.0 - (1.0 - penalty) * is_stem_mask
        s_r_final = s_r_smoothed * domain_mask
        return s_r_final


class MetricsEvaluator:
    @staticmethod
    def eval_global(y_true, y_pred_prob, y_pred_bin=None):
        try:
            auc = roc_auc_score(y_true, y_pred_prob)
            auprc = average_precision_score(y_true, y_pred_prob)
        except ValueError:
            auc, auprc = 0.0, 0.0

        acc = accuracy_score(y_true, y_pred_bin) if y_pred_bin is not None else 0.0
        f1 = f1_score(y_true, y_pred_bin, zero_division=0) if y_pred_bin is not None else 0.0
        return {'AUC': auc, 'AUPRC': auprc, 'ACC': acc, 'F1': f1}

    @staticmethod
    def eval_site_gpu(site_trues, site_preds_prob, th):
        bin_preds = (site_preds_prob >= th).float()
        tp = (bin_preds * site_trues).sum()
        tn = ((1.0 - bin_preds) * (1.0 - site_trues)).sum()
        fp = (bin_preds * (1.0 - site_trues)).sum()
        fn = ((1.0 - bin_preds) * site_trues).sum()

        precision = tp / (tp + fp) if (tp + fp) > 0 else torch.tensor(0.0, device=tp.device)
        recall = tp / (tp + fn) if (tp + fn) > 0 else torch.tensor(0.0, device=tp.device)
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else torch.tensor(0.0, device=tp.device)

        denominator = torch.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = (tp * tn - fp * fn) / denominator if denominator > 0 else torch.tensor(0.0, device=tp.device)

        return {'Precision': precision.item(), 'Recall': recall.item(), 'F1': f1.item(), 'MCC': mcc.item()}
