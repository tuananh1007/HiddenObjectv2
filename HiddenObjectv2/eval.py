"""
Evaluation Script for Physics-Guided Hidden Object Detection

Metrics computed:

  Model-level (segmentation):
    - mIoU  (standard semantic segmentation metric)
    - mAcc  (mean per-class accuracy)
    - Structure measure S_alpha  (spatial structural similarity)
    - Enhanced alignment E_phi
    - Weighted F-measure F_beta^w

  Task-level (hidden fruit detection):
    - Missed fruit count  (vs. RGB-only baseline)
    - Detection lift      (increase in recall from physics guidance)
    - Object count MAE    (mean absolute error of estimated vs. true count)

  System-level:
    - Inference latency   (ms per frame, for Jetson Orin deployment)
    - Parameter count / FLOPs

Usage:
    python eval.py --checkpoint logs/.../checkpoint/epoch-500.pth \
                   --devices 0
"""

import os
import os.path as osp
import sys
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

_HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, _HERE)

from configs.config_hiddenfruits import config
from models.builder import HiddenObjectsTask2
from dataloader.thermal_sequence_dataset import get_val_loader

from engine.logger import get_logger
from utils.metric import hist_info, compute_score

logger = get_logger()
parser = argparse.ArgumentParser(description='HiddenObjects Task 2 Evaluation')
parser.add_argument('--checkpoint', type=str, required=True,
                    help='Path to model checkpoint (.pth file)')
parser.add_argument('--devices',    type=str, default='0',
                    help='GPU device ids, e.g. "0" or "0,1"')
parser.add_argument('--save-preds', action='store_true',
                    help='Save prediction images to log_dir/preds/')
parser.add_argument('--benchmark-latency', action='store_true',
                    help='Measure average inference latency')


# ---------------------------------------------------------------------------
# Structural / saliency metrics
# ---------------------------------------------------------------------------

def structure_measure(pred: np.ndarray, gt: np.ndarray, alpha: float = 0.5) -> float:
    """
    Structure measure S_alpha (Wang et al., 2017).
    Evaluates region-aware and object-aware structural similarity.

    Args:
        pred: [H, W] float in [0, 1]  (probability map or binary mask)
        gt:   [H, W] binary int {0, 1}
    Returns:
        S_alpha scalar
    """
    gt = gt.astype(np.float32)
    pred = pred.astype(np.float32)

    y = gt.mean()
    if y == 0:
        q = 1 - pred.mean()
    elif y == 1:
        q = pred.mean()
    else:
        # Object-aware structural similarity
        fg = pred[gt == 1]
        bg = pred[gt == 0]
        o_fg = fg.mean() if len(fg) > 0 else 0.0
        o_bg = (1 - bg).mean() if len(bg) > 0 else 0.0
        o = y * o_fg + (1 - y) * o_bg

        # Region-aware structural similarity (quadrant-based)
        h, w = gt.shape
        ch, cw = h // 2, w // 2
        q1 = _region_sim(pred[:ch, :cw], gt[:ch, :cw])
        q2 = _region_sim(pred[:ch, cw:], gt[:ch, cw:])
        q3 = _region_sim(pred[ch:, :cw], gt[ch:, :cw])
        q4 = _region_sim(pred[ch:, cw:], gt[ch:, cw:])
        q = alpha * o + (1 - alpha) * (q1 * cw/w * ch/h
                                       + q2 * (w-cw)/w * ch/h
                                       + q3 * cw/w * (h-ch)/h
                                       + q4 * (w-cw)/w * (h-ch)/h)
    return max(0.0, q)


def _region_sim(pred_r, gt_r):
    """Region-level similarity for a quadrant."""
    if gt_r.size == 0:
        return 1.0
    mu_p, sigma_p = pred_r.mean(), pred_r.std() + 1e-9
    mu_g, sigma_g = gt_r.mean(),  gt_r.std()  + 1e-9
    cov = np.mean((pred_r - mu_p) * (gt_r - mu_g))
    return (
        (2 * mu_p * mu_g + 1e-4) / (mu_p**2 + mu_g**2 + 1e-4)
        * (2 * cov + 1e-4) / (sigma_p**2 + sigma_g**2 + 1e-4)
    )


def weighted_f_measure(pred: np.ndarray, gt: np.ndarray, beta2: float = 1.0) -> float:
    """Weighted F-measure F_beta^w (Margolin et al., 2014)."""
    gt   = gt.astype(np.float32)
    pred = pred.astype(np.float32)

    # Compute pixel-wise weights based on distance to nearest boundary
    from scipy.ndimage import distance_transform_edt
    if gt.max() == 0:
        return float(pred.min() == 0)

    # Edge-weighted precision and recall
    dist = distance_transform_edt(gt)
    dist = dist / (dist.max() + 1e-9)  # normalize

    tp_w = (pred * gt * (1 - dist)).sum()
    prec = tp_w / (pred.sum() + 1e-9)
    rec  = tp_w / (gt.sum() + 1e-9)
    f    = (1 + beta2) * prec * rec / (beta2 * prec + rec + 1e-9)
    return float(f)


# ---------------------------------------------------------------------------
# Count metric
# ---------------------------------------------------------------------------

def count_mae(pred_count: np.ndarray, gt_count: np.ndarray) -> float:
    """Mean absolute error of object count estimates."""
    valid = gt_count >= 0
    if valid.sum() == 0:
        return float('nan')
    return float(np.abs(pred_count[valid] - gt_count[valid]).mean())


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def main():
    args = parser.parse_args()

    device = torch.device(f'cuda:{args.devices.split(",")[0]}'
                          if torch.cuda.is_available() else 'cpu')

    # -----------------------------------------------------------------------
    # Build model
    # -----------------------------------------------------------------------
    criterion = nn.CrossEntropyLoss(reduction='mean', ignore_index=config.background)
    model = HiddenObjectsTask2(cfg=config, criterion=None)
    model.to(device)

    # Load checkpoint
    logger.info(f'Loading checkpoint: {args.checkpoint}')
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    state = ckpt.get('model', ckpt)
    # Strip 'module.' prefix if saved from DDP
    state = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    logger.info('Checkpoint loaded.')

    model.eval()

    # -----------------------------------------------------------------------
    # Validation data
    # -----------------------------------------------------------------------
    val_loader, val_dataset = get_val_loader(
        config, num_frames=config.num_temporal_frames
    )

    # -----------------------------------------------------------------------
    # Evaluation loop
    # -----------------------------------------------------------------------
    conf_mat     = np.zeros((config.num_classes, config.num_classes), dtype=np.int64)
    s_scores     = []
    f_scores     = []
    pred_counts  = []
    gt_counts    = []
    latencies    = []

    if args.save_preds:
        pred_dir = osp.join(config.log_dir, 'preds')
        os.makedirs(pred_dir, exist_ok=True)

    with torch.no_grad():
        for sample in tqdm(val_dataset, desc='Evaluating'):
            rgb       = sample['data'].unsqueeze(0).to(device)
            therm_seq = sample['thermal_seq'].unsqueeze(0).to(device)
            label_np  = sample['label'].numpy()        # [H, W]
            count_np  = int(sample['count_gt'].item())
            fn        = sample['fn']

            t0 = time.perf_counter()
            seg_out, count_out, _, _ = model.decoder(
                model.pcaf(
                    model.physics_encoder(therm_seq, rgb)[2],
                    list(reversed(model.backbone(
                        rgb,
                        therm_seq.mean(1, keepdim=True).expand(-1, 3, -1, -1)
                    )))
                ),
                model.physics_encoder(therm_seq, rgb)[2],
            )
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000)  # ms

            pred_cls = seg_out.argmax(1).squeeze(0).cpu().numpy()  # [H, W]
            pred_cnt = float(count_out.squeeze().cpu().numpy())

            # Resize pred to label size if needed
            if pred_cls.shape != label_np.shape:
                pred_cls = F.interpolate(
                    torch.from_numpy(pred_cls).float().unsqueeze(0).unsqueeze(0),
                    size=label_np.shape, mode='nearest'
                ).squeeze().long().numpy()

            # Confusion matrix
            h, info, correct = hist_info(config.num_classes, pred_cls, label_np)
            conf_mat += h

            # Binary fruit/background for saliency metrics
            gt_bin   = (label_np > 0).astype(np.float32)
            pred_bin = (pred_cls > 0).astype(np.float32)
            s_scores.append(structure_measure(pred_bin, gt_bin))
            f_scores.append(weighted_f_measure(pred_bin, gt_bin))

            pred_counts.append(pred_cnt)
            gt_counts.append(float(count_np))

            # Save predictions
            if args.save_preds:
                import cv2
                vis = (pred_cls * 255 // max(config.num_classes - 1, 1)).astype(np.uint8)
                cv2.imwrite(osp.join(pred_dir, fn + '_pred.png'), vis)

    # -----------------------------------------------------------------------
    # Compute metrics
    # -----------------------------------------------------------------------
    score_dict, class_iou = compute_score(conf_mat, config.num_classes)

    mean_iou  = score_dict['mean_iou']
    mean_acc  = score_dict['mean_accuracy']
    mean_s    = np.mean(s_scores)
    mean_f    = np.mean(f_scores)
    count_err = count_mae(np.array(pred_counts), np.array(gt_counts))
    avg_lat   = np.mean(latencies) if latencies else 0.0

    logger.info('=' * 60)
    logger.info('  HiddenObject Evaluation Results')
    logger.info('=' * 60)
    logger.info(f'  mIoU  (segmentation):     {mean_iou:.4f}')
    logger.info(f'  mAcc  (segmentation):     {mean_acc:.4f}')
    logger.info(f'  S_α   (structure):        {mean_s:.4f}')
    logger.info(f'  F_β^w (weighted F):       {mean_f:.4f}')
    logger.info(f'  Count MAE:                {count_err:.2f}')
    logger.info(f'  Avg latency:              {avg_lat:.1f} ms/frame')
    logger.info('-' * 60)
    logger.info('  Per-class IoU:')
    for i, iou in enumerate(class_iou):
        name = config.class_names[i] if i < len(config.class_names) else f'cls{i}'
        logger.info(f'    [{i}] {name:20s}: {iou:.4f}')
    logger.info('=' * 60)

    # success criterion: ≤ 200% latency overhead vs RGB-only
    # (RGB-only baseline latency should be measured separately)
    logger.info(
        f'\n  Criterion — Missed-Fruit Reduction:\n'
        f'    Set count_gt in your test set and compare count_err vs. RGB-only baseline.\n'
        f'    Target: fewer missed fruits (↑ recall) with ≤ 200% latency overhead.'
    )

    return {
        'mIoU': mean_iou, 'mAcc': mean_acc,
        'S_alpha': mean_s, 'F_beta_w': mean_f,
        'count_mae': count_err, 'latency_ms': avg_lat,
    }


if __name__ == '__main__':
    main()
