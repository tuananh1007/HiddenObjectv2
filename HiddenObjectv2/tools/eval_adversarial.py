"""
Adversarial Robustness Evaluation — Thermal Pipeline

Tests FGSM and PGD adversarial attacks on the thermal input to evaluate
whether the physics-guided model is robust to adversarial perturbations.

This is relevant for the "Imaging Robustness" topic of the IJCV SI on
Responsible Imaging: can an adversary craft imperceptible thermal
perturbations that defeat detection?

Usage:
    python tools/eval_adversarial.py \
        --ckpt logs/kfuji_vmamba_v5_full/ckpt/best.pth \
        --data-dir datasets/KFuji_HiddenFruits \
        --backbone vmamba_tiny --img-h 373 --img-w 548

    python tools/eval_adversarial.py \
        --ckpt logs/exp13_person_baseline_vmamba/ckpt/best.pth \
        --data-dir datasets/FLIR_ADAS_Person \
        --backbone vmamba_tiny --img-h 373 --img-w 548 --num-frames 4
"""

import os, sys, argparse, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE  = os.path.dirname(os.path.abspath(__file__))
_ROOT  = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

import importlib.util
_spec = importlib.util.spec_from_file_location(
    'train_synthetic', os.path.join(_HERE, 'train_synthetic.py'))
_ts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ts)
SyntheticModel = _ts.SyntheticModel

from dataloader.thermal_sequence_dataset import (
    ThermalSequenceDataset, ThermalSequenceValPre,
)


def compute_miou(preds, labels, num_classes=2):
    mask = labels != 255
    p, l = preds[mask], labels[mask]
    ious = []
    for c in range(num_classes):
        tp = np.sum((p == c) & (l == c))
        fn = np.sum((p != c) & (l == c))
        fp = np.sum((p == c) & (l != c))
        d = tp + fn + fp
        ious.append(tp / d if d > 0 else float('nan'))
    return float(np.nanmean(ious))


def fgsm_attack(model, rgb, thermal_seq, label, epsilon, criterion):
    """Single-step FGSM on thermal input only (RGB held fixed)."""
    thermal_adv = thermal_seq.clone().detach().requires_grad_(True)
    seg_out = model(rgb, thermal_adv)
    if seg_out.shape[-2:] != label.shape[-2:]:
        seg_out = F.interpolate(seg_out, size=label.shape[-2:],
                                mode='bilinear', align_corners=False)
    loss = criterion(seg_out, label)
    loss.backward()
    # Perturb thermal in direction that maximizes loss
    grad_sign = thermal_adv.grad.sign()
    thermal_adv = thermal_seq + epsilon * grad_sign
    return thermal_adv.detach()


def pgd_attack(model, rgb, thermal_seq, label, epsilon, criterion,
               alpha=None, n_steps=10):
    """Multi-step PGD on thermal input only."""
    if alpha is None:
        alpha = epsilon / 4
    thermal_adv = thermal_seq.clone().detach()
    thermal_orig = thermal_seq.clone().detach()

    for _ in range(n_steps):
        thermal_adv.requires_grad_(True)
        seg_out = model(rgb, thermal_adv)
        if seg_out.shape[-2:] != label.shape[-2:]:
            seg_out = F.interpolate(seg_out, size=label.shape[-2:],
                                    mode='bilinear', align_corners=False)
        loss = criterion(seg_out, label)
        loss.backward()
        grad_sign = thermal_adv.grad.sign()
        thermal_adv = thermal_adv.detach() + alpha * grad_sign
        # Project back to epsilon-ball around original
        delta = torch.clamp(thermal_adv - thermal_orig, -epsilon, epsilon)
        thermal_adv = thermal_orig + delta

    return thermal_adv.detach()


def evaluate_attack(model, val_dataset, device, attack_fn, epsilon, criterion,
                    attack_name='clean', **attack_kwargs):
    """Evaluate model under a specific attack."""
    model.eval()
    all_preds, all_labels = [], []

    for i, sample in enumerate(val_dataset):
        rgb   = sample['data'].unsqueeze(0).to(device)
        therm = sample['thermal_seq'].unsqueeze(0).to(device)
        lbl   = sample['label']
        lbl_dev = lbl.unsqueeze(0).long().to(device)
        lH, lW = lbl.shape

        if attack_fn is not None:
            therm_adv = attack_fn(model, rgb, therm, lbl_dev, epsilon,
                                  criterion, **attack_kwargs)
        else:
            therm_adv = therm

        with torch.no_grad():
            seg_out = model(rgb, therm_adv)
            if seg_out.shape[-2:] != (lH, lW):
                seg_out = F.interpolate(seg_out, size=(lH, lW),
                                        mode='bilinear', align_corners=False)
            pred = torch.argmax(seg_out, dim=1).squeeze(0).cpu().numpy()

        all_preds.append(pred.ravel())
        all_labels.append(lbl.numpy().ravel())

    preds  = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    miou = compute_miou(preds, labels)
    return miou


def main():
    parser = argparse.ArgumentParser(description='Adversarial robustness eval')
    parser.add_argument('--ckpt',       required=True)
    parser.add_argument('--data-dir',   required=True)
    parser.add_argument('--split',      default='test')
    parser.add_argument('--name',       default='')
    parser.add_argument('--num-frames', type=int, default=4)
    parser.add_argument('--img-h',      type=int, default=373)
    parser.add_argument('--img-w',      type=int, default=548)
    parser.add_argument('--backbone',   default='vmamba_tiny',
                        choices=['stub', 'vmamba_tiny', 'vmamba_small', 'vmamba_base'])
    parser.add_argument('--epsilons',   default='0.001,0.005,0.01,0.02,0.05,0.1',
                        help='Comma-separated epsilon values for attacks. '
                             'These are in normalized thermal units.')
    parser.add_argument('--pgd-steps',  type=int, default=10)
    parser.add_argument('--out-json',   default=None)
    args = parser.parse_args()

    if not os.path.isabs(args.data_dir):
        args.data_dir = os.path.join(_ROOT, args.data_dir)
    if not os.path.isabs(args.ckpt):
        args.ckpt = os.path.join(_ROOT, args.ckpt)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    epsilons = [float(e) for e in args.epsilons.split(',')]

    # Load model
    ckpt_data = torch.load(args.ckpt, map_location=device)
    model = SyntheticModel(
        num_classes=2, physics_hidden_dim=64, physics_out_dim=64,
        num_temporal_frames=args.num_frames, decoder_dim=128,
        pcaf_num_heads=4, img_size=(args.img_h, args.img_w),
        backbone_type=args.backbone, w_contrast=0.0,
    ).to(device)
    model.load_state_dict(ckpt_data['model_state'], strict=False)

    criterion = nn.CrossEntropyLoss(ignore_index=255)

    # Dataset
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    split_file = f'{args.split}.txt'
    setting = {
        'rgb_root':       os.path.join(args.data_dir, 'RGB'),
        'rgb_format':     '.png',
        'thermal_root':   os.path.join(args.data_dir, 'Thermal'),
        'thermal_format': '.npy',
        'gt_root':        os.path.join(args.data_dir, 'Label'),
        'gt_format':      '.png',
        'transform_gt':   False,
        'count_root':     os.path.join(args.data_dir, 'Counts'),
        'train_source':   os.path.join(args.data_dir, 'train.txt'),
        'eval_source':    os.path.join(args.data_dir, split_file),
        'class_names':    ['background', 'object'],
    }
    val_pre = ThermalSequenceValPre(mean=mean, std=std)
    val_ds  = ThermalSequenceDataset(setting, 'val', val_pre, args.num_frames)

    title = args.name or f'{args.backbone} on {os.path.basename(args.data_dir)}'
    print(f'\n{"="*70}')
    print(f'  Adversarial Robustness: {title}')
    print(f'  Samples: {len(val_ds)}  |  PGD steps: {args.pgd_steps}')
    print(f'  Epsilons: {epsilons}')
    print(f'{"="*70}\n')

    results = {'name': title, 'epsilons': [], 'clean': None}

    # Clean baseline
    print('  Evaluating clean (no attack)...')
    clean_miou = evaluate_attack(model, val_ds, device, None, 0, criterion)
    results['clean'] = clean_miou
    print(f'  Clean mIoU: {clean_miou*100:.2f}%\n')

    # FGSM attacks
    print('  --- FGSM ---')
    fgsm_results = []
    for eps in epsilons:
        miou = evaluate_attack(model, val_ds, device, fgsm_attack, eps, criterion)
        drop = (clean_miou - miou) * 100
        print(f'  ε={eps:.4f}  mIoU={miou*100:.2f}%  (Δ={-drop:+.2f} pp)')
        fgsm_results.append({'epsilon': eps, 'miou': miou, 'drop_pp': drop})

    # PGD attacks
    print(f'\n  --- PGD-{args.pgd_steps} ---')
    pgd_results = []
    for eps in epsilons:
        miou = evaluate_attack(model, val_ds, device, pgd_attack, eps, criterion,
                               n_steps=args.pgd_steps)
        drop = (clean_miou - miou) * 100
        print(f'  ε={eps:.4f}  mIoU={miou*100:.2f}%  (Δ={-drop:+.2f} pp)')
        pgd_results.append({'epsilon': eps, 'miou': miou, 'drop_pp': drop})

    results['fgsm'] = fgsm_results
    results['pgd']  = pgd_results

    # Summary table
    print(f'\n  {"="*60}')
    print(f'  {"ε":>8s}  {"Clean":>8s}  {"FGSM":>8s}  {"PGD-{0}":>8s}'.format(args.pgd_steps))
    print(f'  {"-"*40}')
    for i, eps in enumerate(epsilons):
        print(f'  {eps:8.4f}  {clean_miou*100:7.2f}%  '
              f'{fgsm_results[i]["miou"]*100:7.2f}%  '
              f'{pgd_results[i]["miou"]*100:7.2f}%')
    print()

    # Save JSON
    if args.out_json:
        out_path = args.out_json if os.path.isabs(args.out_json) \
                   else os.path.join(_ROOT, args.out_json)
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f'  Saved: {out_path}')


if __name__ == '__main__':
    main()
