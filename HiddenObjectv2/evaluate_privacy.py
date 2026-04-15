"""
Evaluate privacy-aware checkpoint on FLIR ADAS Person (zero-shot person detection)
and on the fruit validation set.

Reports:
  - Fruit mIoU   (should remain high)
  - FLIR person mIoU  (should be lower than 77% baseline after privacy training)

Usage:
    python evaluate_privacy.py \\
        --ckpt logs/privacy_suppression/ckpt/best.pth \\
        --flir-dir datasets/FLIR_ADAS_Person \\
        --fruit-dir datasets/HiddenFruits_LowContrast \\
        --devices 0
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from dataloader.thermal_sequence_dataset import (
    ThermalSequenceDataset, ThermalSequenceValPre,
)

import importlib.util
_ts_spec = importlib.util.spec_from_file_location(
    'train_synthetic',
    os.path.join(_HERE, 'tools', 'train_synthetic.py'),
)
_ts = importlib.util.module_from_spec(_ts_spec)
_ts_spec.loader.exec_module(_ts)
SyntheticModel = _ts.SyntheticModel
compute_miou   = _ts.compute_miou


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt',       required=True)
    p.add_argument('--flir-dir',   default='datasets/FLIR_ADAS_Person')
    p.add_argument('--fruit-dir',  default='datasets/HiddenFruits_LowContrast')
    p.add_argument('--backbone',   default='vmamba_tiny')
    p.add_argument('--num-frames', type=int, default=4)
    p.add_argument('--img-h',      type=int, default=120)
    p.add_argument('--img-w',      type=int, default=160)
    p.add_argument('--devices',    default='0')
    return p.parse_args()


@torch.no_grad()
def eval_dataset(model, setting, split_file, device, num_frames,
                 num_classes, label_str, val_hw=None):
    """Evaluate model on a dataset; returns (mIoU, avg_prediction_entropy)."""
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    s = dict(setting)
    s['train_source'] = split_file
    s['eval_source']  = split_file

    val_pre = ThermalSequenceValPre(mean=mean, std=std)
    dataset = ThermalSequenceDataset(
        setting=s, split_name='val',
        preprocess=val_pre, num_frames=num_frames,
    )
    print(f'\n  Evaluating on {label_str}: {len(dataset)} samples...', flush=True)

    model.eval()
    all_preds   = []
    all_labels  = []
    entropy_sum = 0.0
    entropy_n   = 0

    for i in range(len(dataset)):
        sample = dataset[i]
        rgb   = sample['data'].unsqueeze(0).to(device)
        therm = sample['thermal_seq'].unsqueeze(0).to(device)
        lbl   = sample['label'].numpy()

        # Resize to training resolution (avoids OOM and positional-embedding mismatch)
        if val_hw is not None:
            rgb   = F.interpolate(rgb,   size=val_hw, mode='bilinear', align_corners=False)
            therm = F.interpolate(therm, size=val_hw, mode='bilinear', align_corners=False)

        seg_out = model(rgb, therm)              # [1, C, H_train, W_train]

        # Compute per-pixel entropy at training resolution (before output resize)
        probs   = torch.softmax(seg_out, dim=1)  # [1, C, H, W]
        log_p   = torch.log(probs + 1e-8)
        H_pixel = -(probs * log_p).sum(dim=1)    # [1, H, W]
        C = seg_out.shape[1]
        H_norm  = H_pixel / float(np.log(max(C, 2)))  # normalised to [0, 1]
        entropy_sum += H_norm.mean().item()
        entropy_n   += 1

        lH, lW = lbl.shape
        if seg_out.shape[-2:] != (lH, lW):
            seg_out = F.interpolate(seg_out, size=(lH, lW),
                                    mode='bilinear', align_corners=False)
        pred = seg_out.argmax(1).squeeze(0).cpu().numpy()
        all_preds.append(pred.ravel())
        all_labels.append(lbl.ravel())

        if (i + 1) % 50 == 0:
            print(f'    {i+1}/{len(dataset)}', flush=True)

    all_preds  = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    miou, per_cls = compute_miou(all_preds, all_labels, num_classes,
                                 return_per_class=True)
    avg_entropy = entropy_sum / max(entropy_n, 1)
    print(f'  {label_str} mIoU = {miou:.4f}  avg_entropy = {avg_entropy:.4f}', flush=True)
    for c, iou in enumerate(per_cls):
        print(f'    Class {c}: IoU = {iou:.4f}', flush=True)
    return miou, avg_entropy


def main():
    args = parse_args()

    if not os.path.isabs(args.flir_dir):
        args.flir_dir = os.path.join(_HERE, args.flir_dir)
    if not os.path.isabs(args.fruit_dir):
        args.fruit_dir = os.path.join(_HERE, args.fruit_dir)

    device = torch.device(f'cuda:{args.devices.split(",")[0]}'
                          if torch.cuda.is_available() else 'cpu')

    # Build model
    model = SyntheticModel(
        num_classes=2,
        physics_hidden_dim=64,
        physics_out_dim=64,
        num_temporal_frames=args.num_frames,
        decoder_dim=128,
        pcaf_num_heads=4,
        img_size=(args.img_h, args.img_w),
        backbone_type=args.backbone,
        temporal_pcaf=False,
        w_contrast=0.0,
    ).to(device)

    # Load checkpoint
    print(f'Loading checkpoint: {args.ckpt}', flush=True)
    ckpt = torch.load(args.ckpt, map_location=device)
    if isinstance(ckpt, dict) and 'model_state' in ckpt:
        state = ckpt['model_state']
    elif isinstance(ckpt, dict) and 'model' in ckpt:
        state = ckpt['model']
    else:
        state = ckpt
    state = {k.replace('module.', ''): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f'Loaded (missing={len(missing)}, unexpected={len(unexpected)})', flush=True)

    # ---- Fruit evaluation ----
    fruit_setting = {
        'rgb_root':       os.path.join(args.fruit_dir, 'RGB'),
        'rgb_format':     '.png',
        'thermal_root':   os.path.join(args.fruit_dir, 'Thermal'),
        'thermal_format': '.npy',
        'gt_root':        os.path.join(args.fruit_dir, 'Label'),
        'gt_format':      '.png',
        'transform_gt':   False,
        'count_root':     os.path.join(args.fruit_dir, 'Counts'),
        'train_source':   os.path.join(args.fruit_dir, 'test.txt'),
        'eval_source':    os.path.join(args.fruit_dir, 'test.txt'),
        'class_names':    ['background', 'fruit'],
    }
    val_hw = (args.img_h, args.img_w)
    fruit_miou, fruit_entropy = eval_dataset(
        model, fruit_setting,
        os.path.join(args.fruit_dir, 'test.txt'),
        device, args.num_frames, 2, 'Fruit (HiddenFruits_LowContrast)',
        val_hw=val_hw,
    )

    # ---- FLIR person evaluation ----
    flir_setting = {
        'rgb_root':       os.path.join(args.flir_dir, 'RGB'),
        'rgb_format':     '.png',
        'thermal_root':   os.path.join(args.flir_dir, 'Thermal'),
        'thermal_format': '.npy',
        'gt_root':        os.path.join(args.flir_dir, 'Label'),
        'gt_format':      '.png',
        'transform_gt':   False,
        'count_root':     os.path.join(args.flir_dir, 'Counts'),
        'train_source':   os.path.join(args.flir_dir, 'test.txt'),
        'eval_source':    os.path.join(args.flir_dir, 'test.txt'),
        'class_names':    ['background', 'person'],
    }
    flir_miou, flir_entropy = eval_dataset(
        model, flir_setting,
        os.path.join(args.flir_dir, 'test.txt'),
        device, args.num_frames, 2, 'FLIR ADAS Person (zero-shot)',
        val_hw=val_hw,
    )

    print('\n' + '=' * 55)
    print('  Privacy-Suppression Evaluation Summary')
    print('=' * 55)
    print(f'  Fruit mIoU       (should stay high):  {fruit_miou:.4f}')
    print(f'  Fruit entropy    (lower = confident):  {fruit_entropy:.4f}')
    print(f'  Person mIoU      (zero-shot):          {flir_miou:.4f}')
    print(f'  Person entropy   (higher = suppressed):{flir_entropy:.4f}')
    print('=' * 55)

    # Save results
    import json
    results = {
        'ckpt': args.ckpt,
        'fruit_miou': float(fruit_miou),
        'fruit_entropy': float(fruit_entropy),
        'flir_person_miou': float(flir_miou),
        'flir_person_entropy': float(flir_entropy),
        'baseline_flir_person_miou': 0.77,
        'privacy_lambda': ckpt.get('privacy_lambda', 'unknown')
            if isinstance(ckpt, dict) else 'unknown',
    }
    out_json = os.path.join(os.path.dirname(args.ckpt), '..', 'privacy_eval_results.json')
    out_json = os.path.normpath(out_json)
    with open(out_json, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\n  Results saved to: {out_json}')


if __name__ == '__main__':
    main()
