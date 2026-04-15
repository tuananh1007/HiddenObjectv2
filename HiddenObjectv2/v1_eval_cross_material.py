#!/usr/bin/env python
"""
Cross-material evaluation for HiddenObjectv1 baseline.

Loads a HiddenObjectv1 model trained on one FLIR dataset (Person or Vehicle)
and evaluates it on the other dataset's test set.

Usage:
    cd Code/HiddenObjectv2
    # Person model → Vehicle test set
    python v1_eval_cross_material.py \
        --ckpt log_final/log_flir_person/log_FLIR_Person_v1_tiny/checkpoint/epoch-40.pth \
        --eval-dataset flir_vehicle

    # Vehicle model → Person test set
    python v1_eval_cross_material.py \
        --ckpt log_final/log_flir_vehicle/log_FLIR_Vehicle_v1_tiny/checkpoint/epoch-100.pth \
        --eval-dataset flir_person
"""

import os
import sys
import argparse
import time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.builder import EncoderDecoder as segmodel
from dataloader.RGBXDataset import RGBXDataset
from dataloader.dataloader import ValPre
from v1_eval import SegEvaluator
from engine.logger import get_logger

logger = get_logger()


def get_config(dataset_name):
    """Load config for a dataset."""
    if dataset_name == 'flir_person':
        from configs.config_flir_person import config
    elif dataset_name == 'flir_vehicle':
        from configs.config_flir_vehicle import config
    elif dataset_name == 'occluded_fruit':
        from configs.config_occluded_fruit import config
    else:
        raise ValueError(f'Unknown dataset: {dataset_name}')
    return config


def main():
    parser = argparse.ArgumentParser(description='HiddenObjectv1 cross-material evaluation')
    parser.add_argument('--ckpt', required=True, help='Path to trained checkpoint')
    parser.add_argument('--eval-dataset', required=True, choices=['flir_person', 'flir_vehicle', 'occluded_fruit'],
                        help='Dataset to evaluate on (cross-material target)')
    parser.add_argument('--device', default='0', help='GPU device ID')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load eval dataset config
    config = get_config(args.eval_dataset)

    print('=' * 60)
    print(f'  HiddenObjectv1 Cross-Material Evaluation')
    print(f'  Checkpoint: {args.ckpt}')
    print(f'  Eval dataset: {args.eval_dataset}')
    print(f'  Num classes: {config.num_classes}')
    print(f'  Eval images: {config.num_eval_imgs}')
    print('=' * 60)

    # Build model
    model = segmodel(cfg=config, criterion=None, norm_layer=nn.BatchNorm2d)

    # Load checkpoint
    ckpt_path = os.path.abspath(args.ckpt)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')

    checkpoint = torch.load(ckpt_path, map_location='cpu')
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint

    # Handle DDP 'module.' prefix
    new_state_dict = {}
    for k, v in state_dict.items():
        new_key = k.replace('module.', '') if k.startswith('module.') else k
        new_state_dict[new_key] = v

    model.load_state_dict(new_state_dict, strict=True)
    model = model.to(device)
    model.eval()
    print(f'  Loaded checkpoint: {ckpt_path}')

    # Prepare eval dataset
    val_setting = {
        'rgb_root': config.rgb_root_folder,
        'rgb_format': config.rgb_format,
        'gt_root': config.gt_root_folder,
        'gt_format': config.gt_format,
        'transform_gt': config.gt_transform,
        'x_root': config.x_root_folder,
        'x_format': config.x_format,
        'x_single_channel': config.x_is_single_channel,
        'class_names': config.class_names,
        'train_source': config.train_source,
        'eval_source': config.eval_source,
    }
    val_pre = ValPre()
    val_dataset = RGBXDataset(val_setting, 'val', val_pre)
    print(f'  Eval dataset size: {len(val_dataset)}')

    # Run evaluation using sliding window (matches training-time eval)
    log_file = f'/tmp/v1_cross_{args.eval_dataset}.log'
    with torch.no_grad():
        segmentor = SegEvaluator(
            dataset=val_dataset,
            class_num=config.num_classes,
            norm_mean=config.norm_mean,
            norm_std=config.norm_std,
            network=model,
            multi_scales=config.eval_scale_array,
            is_flip=config.eval_flip,
            devices=[0],
            verbose=False,
            config=config,
        )
        # run() uses self.network directly (no checkpoint loading)
        result_line, mean_IoU = segmentor.run(
            '/tmp',           # model_path (unused when model already loaded)
            'cross_material', # model_indice (will create /tmp/epoch-cross_material.pth path, won't load)
            log_file,
            log_file + '.link',
        )

    print('\n' + '=' * 60)
    print(f'  RESULT: HiddenObjectv1 Cross-Material Evaluation')
    print(f'  Train: {"flir_person" if "vehicle" in args.eval_dataset else "flir_vehicle"}')
    print(f'  Eval:  {args.eval_dataset}')
    print(f'  mean_IoU: {mean_IoU:.4f} ({mean_IoU*100:.2f}%)')
    print('=' * 60)


if __name__ == '__main__':
    main()
