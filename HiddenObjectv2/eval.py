"""
Evaluation Script for Physics-Guided Hidden Object Detection

Metrics computed:

  Segmentation:
    - mIoU  (standard semantic segmentation metric)
    - mAcc  (mean per-class accuracy)
    - Structure measure S_alpha  (spatial structural similarity)
    - Weighted F-measure F_beta^w  (images without an object are left out: it is
      undefined there. The log says how many)
    Pixels with the ignore label (config.background, 255) are left out of all of them.

  Counting:
    - Object count MAE    (mean absolute error of estimated vs. true count)

  Speed:
    - Inference latency   (ms per frame)

Usage:
    python eval.py --checkpoint logs/.../checkpoint/epoch-500.pth \
                   --devices 0

The model is built from configs/config_hiddenfruits.py, so the checkpoint must come from a
model with that configuration (backbone, image size, number of frames, temporal PCAF).
Weights are read from the key 'model' (written by train.py), 'model_state' (written by
tools/train_synthetic.py) or 'state_dict', or from a bare state dict. If any model weight is
missing from the checkpoint or has a different shape, or the checkpoint holds weights the
model lacks, the script stops with the list instead of evaluating a different or partly
initialised model; --allow-partial overrides this.

Image size and number of frames do not change any weight shape, so the check cannot see
them: set them in the config to the values used in training. The same holds for the
alpha/k ablations: train.py records them in its checkpoints and eval.py applies what is
recorded; for other checkpoints pass --ablate_alpha / --ablate_k as in training.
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
                    help='Has no effect: the average latency is always measured and reported')
parser.add_argument('--ablate_alpha', action='store_true',
                    help='Evaluate a model trained with --ablate_alpha (constant alpha_map). '
                         'Not needed for train.py checkpoints that record the setting')
parser.add_argument('--ablate_k',     action='store_true',
                    help='Evaluate a model trained with --ablate_k (constant k_map). '
                         'Not needed for train.py checkpoints that record the setting')
parser.add_argument('--allow-partial', action='store_true',
                    help='Evaluate even if the checkpoint does not match the model: weights '
                         'missing from it or of a different shape keep their initial values, '
                         'and weights the model lacks are ignored')


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

# State-dict entries of the loss modules: constant kernels used only to compute training
# losses. train.py and tools/train_synthetic.py name these modules differently, and
# inference does not read them, so they are left out of the comparison below.
LOSS_PREFIXES = ('physics_loss.', 'pde_loss.', 'contrastive_loss.', 'criterion.',
                 'count_criterion.')

# Entries tools/train_synthetic.py adds for its MoCo contrastive loss (--use-moco): a
# momentum copy of the encoder, projection heads and the key queue. Training only.
TRAINING_ONLY_PREFIXES = LOSS_PREFIXES + ('encoder_k.', 'proj_q.', 'proj_k.', 'moco_queue')

def extract_state_dict(ckpt):
    """
    Return (state_dict, key) for a loaded checkpoint.

    train.py stores the weights under 'model', tools/train_synthetic.py under
    'model_state'; 'state_dict' and a bare state dict are accepted too (key is None).
    """
    if isinstance(ckpt, dict):
        for key in ('model', 'model_state', 'state_dict'):
            if isinstance(ckpt.get(key), dict):
                return ckpt[key], key
    return ckpt, None


def load_weights(model, ckpt, allow_partial=False):
    """
    Load checkpoint weights into the model and report exactly what was loaded.

    Raises RuntimeError unless allow_partial is set if a model weight is missing from the
    checkpoint or has a different shape, or if the checkpoint holds weights the model does
    not have (a sign that it was trained with a different architecture, for example with
    temporal PCAF when the config has it off). Entries used only in training are ignored.
    """
    state, key = extract_state_dict(ckpt)
    if not isinstance(state, dict) or not all(isinstance(k, str) for k in state):
        raise RuntimeError(f'Checkpoint holds no state dict (found {type(state).__name__}).')

    # Strip the 'module.' prefix of checkpoints saved from DataParallel / DDP
    state = {(k[len('module.'):] if k.startswith('module.') else k): v
             for k, v in state.items()}

    state      = {k: v for k, v in state.items() if not k.startswith(TRAINING_ONLY_PREFIXES)}
    own        = {k: v for k, v in model.state_dict().items()
                  if not k.startswith(LOSS_PREFIXES)}

    def shape_of(value):
        """Shape of a checkpoint entry, or a description if it is not a tensor."""
        return tuple(value.shape) if torch.is_tensor(value) else f'not a tensor: {type(value).__name__}'

    missing    = [k for k in own if k not in state]
    mismatched = [k for k in own if k in state and shape_of(state[k]) != tuple(own[k].shape)]
    unexpected = [k for k in state if k not in own]
    loadable   = {k: state[k] for k in own if k in state and k not in mismatched}

    source = f"key '{key}'" if key else 'bare state dict'
    logger.info(f'  Weights read from {source}: {len(loadable)} of {len(own)} model tensors '
                f'matched; {len(missing)} missing, {len(mismatched)} with a different shape, '
                f'{len(unexpected)} checkpoint entries not in the model.')

    if missing or mismatched or unexpected:
        lines = ['Checkpoint does not match the model built from configs/config_hiddenfruits.py.']
        if missing:
            lines.append(f'  Missing from the checkpoint ({len(missing)}), e.g.: '
                         + ', '.join(missing[:5]))
        if mismatched:
            lines.append(f'  Different shape ({len(mismatched)}), e.g.: ' + ', '.join(
                f'{k} (checkpoint {shape_of(state[k])}, model {tuple(own[k].shape)})'
                for k in mismatched[:5]))
        if unexpected:
            lines.append(f'  Not in the model ({len(unexpected)}), e.g.: '
                         + ', '.join(unexpected[:5]))
        lines.append('  Evaluate a checkpoint with the configuration it was trained with. '
                     'Checkpoints from tools/train_synthetic.py are normally evaluated with '
                     'the tools/eval_*.py scripts, which take --backbone, --img-h, --img-w '
                     'and --num-frames.')
        if not allow_partial:
            lines.append('  Pass --allow-partial to evaluate anyway.')
            raise RuntimeError('\n'.join(lines))
        for line in lines:
            logger.warning(line)
        logger.warning('  Continuing because --allow-partial is set: model weights listed '
                       'above keep their initial values, and checkpoint entries the model '
                       'lacks are ignored.')

    model.load_state_dict(loadable, strict=False)
    return len(loadable), len(own)


# ---------------------------------------------------------------------------
# Structural / saliency metrics
# ---------------------------------------------------------------------------

def structure_measure(pred: np.ndarray, gt: np.ndarray, alpha: float = 0.5,
                      valid: np.ndarray = None) -> float:
    """
    Structure measure S_alpha (Wang et al., 2017).
    Evaluates region-aware and object-aware structural similarity.

    Args:
        pred: [H, W] float in [0, 1]  (probability map or binary mask)
        gt:   [H, W] binary int {0, 1}
        valid: [H, W] bool, True where the pixel is labelled (default: everywhere).
               The other pixels are left out: means, deviations and the weight of each
               quadrant are taken over its labelled pixels. At least one must be labelled.
    Returns:
        S_alpha scalar
    """
    gt = gt.astype(np.float32)
    pred = pred.astype(np.float32)
    if valid is None or valid.all():
        valid = None
        inside = slice(None)            # every pixel, in the shape of the image
    else:
        inside = valid

    y = gt[inside].mean()
    if y == 0:
        q = 1 - pred[inside].mean()
    elif y == 1:
        q = pred[inside].mean()
    else:
        # Object-aware structural similarity
        fg = pred[inside][gt[inside] == 1]
        bg = pred[inside][gt[inside] == 0]
        o_fg = fg.mean() if len(fg) > 0 else 0.0
        o_bg = (1 - bg).mean() if len(bg) > 0 else 0.0
        o = y * o_fg + (1 - y) * o_bg

        # Region-aware structural similarity (quadrant-based)
        h, w = gt.shape
        ch, cw = h // 2, w // 2
        quadrants = [(slice(None, ch), slice(None, cw)), (slice(None, ch), slice(cw, None)),
                     (slice(ch, None), slice(None, cw)), (slice(ch, None), slice(cw, None))]
        if valid is None:
            q1, q2, q3, q4 = (_region_sim(pred[r], gt[r]) for r in quadrants)
            region = (q1 * cw/w * ch/h
                      + q2 * (w-cw)/w * ch/h
                      + q3 * cw/w * (h-ch)/h
                      + q4 * (w-cw)/w * (h-ch)/h)
        else:
            region = sum(_region_sim(pred[r][valid[r]], gt[r][valid[r]]) * valid[r].sum()
                         for r in quadrants) / valid.sum()
        q = alpha * o + (1 - alpha) * region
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


def weighted_f_measure(pred: np.ndarray, gt: np.ndarray, beta2: float = 1.0,
                       valid: np.ndarray = None) -> float:
    """
    Weighted F-measure F_beta^w (Margolin et al., 2014).

    valid: [H, W] bool, True where the pixel is labelled (default: everywhere). The other
    pixels enter none of the sums; for the distance weights they count as outside the object.

    The measure is undefined for an image without an object (recall is 0/0). The value
    returned then, 1 if any pixel is predicted as background, is no score: main() leaves
    such images out of the mean.
    """
    gt   = gt.astype(np.float32)
    pred = pred.astype(np.float32)
    if valid is None:
        valid = np.ones(gt.shape, dtype=bool)
    gt = gt * valid

    # Compute pixel-wise weights based on distance to nearest boundary
    from scipy.ndimage import distance_transform_edt
    if gt.max() == 0:
        return float(pred[valid].min() == 0)
    pred = pred * valid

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
    logger.info(f'Loading checkpoint: {args.checkpoint}')
    ckpt = torch.load(args.checkpoint, map_location='cpu')

    # BatchNorm epsilon is not stored in a checkpoint. train.py builds the model with a
    # criterion, which makes HiddenObjectsTask2 re-initialise its decoder, PCAF and
    # count-guided attention with bn_eps from the config; tools/train_synthetic.py leaves
    # the PyTorch default. Build the model the way the checkpoint's trainer did, so that
    # evaluation reproduces the scores seen during training.
    state_dict, state_key = extract_state_dict(ckpt)
    names = [k for k in state_dict if isinstance(k, str)] if isinstance(state_dict, dict) else []
    if state_key == 'model_state' or any(k.startswith('pde_loss.') for k in names):
        from_train_synthetic = True
        logger.info('  Checkpoint written by tools/train_synthetic.py: BatchNorm epsilon left '
                    'at the PyTorch default, as in that trainer.')
    else:
        from_train_synthetic = False
        if state_key == 'model' or any(k.startswith('physics_loss.') for k in names):
            logger.info(f'  Checkpoint written by train.py: BatchNorm epsilon set to bn_eps = '
                        f'{config.bn_eps} from the config, as in that trainer.')
        else:
            logger.warning(f'  The checkpoint does not show which trainer wrote it; assuming '
                           f'train.py (BatchNorm epsilon = {config.bn_eps} in the decoder, '
                           f'PCAF and count-guided attention). tools/train_synthetic.py '
                           f'uses the PyTorch default, which changes scores slightly.')

    # A Stage 1 checkpoint of tools/train_synthetic.py holds the whole model, but only the
    # PhysicsEncoder has been trained at that point.
    if isinstance(ckpt, dict) and ckpt.get('stage') == 1:
        message = ('This is a Stage 1 checkpoint: only the PhysicsEncoder is trained, the '
                   'backbone, fusion and decoder are still at their initial values.')
        if not args.allow_partial:
            logger.error(message + ' Pass --allow-partial to evaluate anyway.')
            sys.exit(1)
        logger.warning(message + ' Continuing because --allow-partial is set.')

    # The alpha/k ablations change the forward pass but no weight, so they cannot be read
    # from the weights. train.py records them under 'settings'; otherwise the command
    # line decides.
    recorded = ckpt.get('settings') if isinstance(ckpt, dict) else None
    for name in ('ablate_alpha', 'ablate_k'):
        requested = bool(getattr(args, name))
        if isinstance(recorded, dict) and name in recorded:
            if requested and not recorded[name]:
                logger.error(f'--{name} was given, but the checkpoint records that it was '
                             f'trained without it.')
                sys.exit(1)
            config[name] = bool(recorded[name])
            logger.info(f'  {name} = {config[name]} (recorded in the checkpoint)')
        else:
            config[name] = requested
            logger.info(f'  {name} = {config[name]} (not recorded in the checkpoint; taken '
                        f'from the command line)')

    criterion = None if from_train_synthetic else nn.CrossEntropyLoss(
        reduction='mean', ignore_index=config.background)
    model = HiddenObjectsTask2(cfg=config, criterion=criterion)
    model.to(device)
    try:
        load_weights(model, ckpt, allow_partial=args.allow_partial)
    except RuntimeError as err:
        logger.error(str(err))
        sys.exit(1)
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
    n_labeled    = 0
    n_correct    = 0
    s_scores     = []
    f_scores     = []
    n_no_object  = 0      # images left out of f_scores because they show no object
    pred_counts  = []
    gt_counts    = []
    latencies    = []

    if args.save_preds:
        pred_dir = osp.join(config.log_dir, 'preds')
        os.makedirs(pred_dir, exist_ok=True)

    # The model's forward() returns only the segmentation logits at inference. The count
    # estimate is the second output of the decoder, so it is read with a forward hook.
    # This keeps evaluation on the model's own forward pass (temporal physics features,
    # count-guided attention, PCAF, decoder) instead of a copy of it.
    decoder_out = {}
    hook = model.decoder.register_forward_hook(
        lambda _module, _inputs, output: decoder_out.__setitem__('out', output)
    )

    with torch.no_grad():
        for sample in tqdm(val_dataset, desc='Evaluating'):
            rgb       = sample['data'].unsqueeze(0).to(device)
            therm_seq = sample['thermal_seq'].unsqueeze(0).to(device)
            label_np  = sample['label'].numpy()        # [H, W]
            count_np  = int(sample['count_gt'].item())
            fn        = sample['fn']

            if device.type == 'cuda':
                torch.cuda.synchronize(device)   # finish queued GPU work before timing
            t0 = time.perf_counter()
            seg_out   = model(rgb, therm_seq)
            count_out = decoder_out['out'][1]
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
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
            h, labeled, correct = hist_info(config.num_classes, pred_cls, label_np)
            conf_mat  += h
            n_labeled += labeled
            n_correct += correct

            # Binary fruit/background for saliency metrics
            valid    = label_np != config.background      # the ignore label
            gt_bin   = ((label_np > 0) & valid).astype(np.float32)
            pred_bin = (pred_cls > 0).astype(np.float32)
            if valid.any():
                s_scores.append(structure_measure(pred_bin, gt_bin, valid=valid))
                if gt_bin.any():
                    f_scores.append(weighted_f_measure(pred_bin, gt_bin, valid=valid))
                else:
                    n_no_object += 1
            else:
                logger.warning(f'  {fn}: no labelled pixel, left out of the S and F scores')

            pred_counts.append(pred_cnt)
            gt_counts.append(float(count_np))

            # Save predictions
            if args.save_preds:
                import cv2
                vis = (pred_cls * 255 // max(config.num_classes - 1, 1)).astype(np.uint8)
                cv2.imwrite(osp.join(pred_dir, fn + '_pred.png'), vis)

    hook.remove()

    # -----------------------------------------------------------------------
    # Compute metrics
    # -----------------------------------------------------------------------
    # compute_score returns
    # (iou, mean_IoU, mean_IoU_no_back, freq_IoU, mean_pixel_acc, pixel_acc);
    # mean_pixel_acc is the mean per-class accuracy (mAcc).
    class_iou, mean_iou, _, _, mean_acc, _ = compute_score(conf_mat, n_correct, n_labeled)
    mean_s    = np.mean(s_scores)
    mean_f    = np.mean(f_scores) if f_scores else float('nan')
    count_err = count_mae(np.array(pred_counts), np.array(gt_counts))
    avg_lat   = np.mean(latencies) if latencies else 0.0

    logger.info('=' * 60)
    logger.info('  HiddenObject Evaluation Results')
    logger.info('=' * 60)
    logger.info(f'  mIoU  (segmentation):     {mean_iou:.4f}')
    logger.info(f'  mAcc  (segmentation):     {mean_acc:.4f}')
    logger.info(f'  S_α   (structure):        {mean_s:.4f}')
    logger.info(f'  F_β^w (weighted F):       {mean_f:.4f}')
    if n_no_object:
        logger.info(f'    F_β^w is the mean over {len(f_scores)} images; {n_no_object} without '
                    f'an object left out (it is undefined there)')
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
