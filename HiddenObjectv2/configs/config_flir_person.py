"""
HiddenObjectv1 baseline config for FLIR ADAS Person dataset.
Used for IJCV comparison: HiddenObjectv1 (standard RGB-T fusion) vs HiddenObject (physics-guided).

Data must be prepared first:
    python tools/prepare_v1_data.py --dataset flir_person

Train:
    python v1_train.py -p configs/config_flir_person.py -d 0
"""

import os
import os.path as osp
import sys
import time
import numpy as np
from easydict import EasyDict as edict
import argparse

C = edict()
config = C
cfg = C

C.seed = 42

remoteip = os.popen('pwd').read()
C.root_dir = os.path.abspath(os.path.join(os.getcwd(), './'))
C.abs_dir = osp.realpath(".")

# Dataset config
C.dataset_name = 'FLIR_Person'
C.dataset_path = osp.join(C.root_dir, '..', 'HiddenObjectv2', 'datasets_v1', 'FLIR_Person')
C.rgb_root_folder = osp.join(C.dataset_path, 'RGB')
C.rgb_format = '.png'
C.gt_root_folder = osp.join(C.dataset_path, 'Label')
C.gt_format = '.png'
C.gt_transform = False
C.x_root_folder = osp.join(C.dataset_path, 'Modal')
C.x_format = '.png'
C.x_is_single_channel = True
C.train_source = osp.join(C.dataset_path, "train.txt")
C.eval_source = osp.join(C.dataset_path, "test.txt")
C.is_test = False
C.num_train_imgs = 1209
C.num_eval_imgs = 291
C.num_classes = 2
C.class_names = ['background', 'person']

# Image Config
C.background = 255
C.image_height = 373
C.image_width = 548
C.norm_mean = np.array([0.485, 0.456, 0.406])
C.norm_std = np.array([0.229, 0.224, 0.225])

# Network
C.backbone = 'v1_tiny'
C.pretrained_model = None
C.decoder = 'MambaDecoder'
C.decoder_embed_dim = 512
C.optimizer = 'AdamW'

# Train Config
C.lr = 6e-5
C.lr_power = 0.9
C.momentum = 0.9
C.weight_decay = 0.01
C.batch_size = 2
C.nepochs = 100
C.niters_per_epoch = C.num_train_imgs // C.batch_size + 1
C.num_workers = 4
C.train_scale_array = [0.75, 1, 1.25]
C.warm_up_epoch = 5

C.fix_bias = True
C.bn_eps = 1e-3
C.bn_momentum = 0.1

# Eval Config
C.eval_stride_rate = 2 / 3
C.eval_scale_array = [1]
C.eval_flip = False
C.eval_crop_size = [373, 548]

# Store Config
C.checkpoint_start_epoch = 20
C.checkpoint_step = 10

# Path Config
def add_path(path):
    if path not in sys.path:
        sys.path.insert(0, path)
add_path(osp.join(C.root_dir))

C.log_dir = osp.abspath('log_final/log_flir_person/log_' + C.dataset_name + '_' + C.backbone)
C.tb_dir = osp.abspath(osp.join(C.log_dir, "tb"))
C.log_dir_link = C.log_dir
C.checkpoint_dir = osp.abspath(osp.join(C.log_dir, "checkpoint"))

exp_time = time.strftime('%Y_%m_%d_%H_%M_%S', time.localtime())
C.log_file = C.log_dir + '/log_' + exp_time + '.log'
C.link_log_file = C.log_file + '/log_last.log'
C.val_log_file = C.log_dir + '/val_' + exp_time + '.log'
C.link_val_log_file = C.log_dir + '/val_last.log'
