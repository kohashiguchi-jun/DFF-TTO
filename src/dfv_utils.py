import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

# DFV (https://github.com/fuy34/DFV) uses absolute imports such as
# `from models.featExactor2 import FeatExactor`, so its root directory has to be on sys.path.
DFV_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'thirdparty', 'DFV')
if DFV_ROOT not in sys.path:
    sys.path.insert(0, DFV_ROOT)

from models import DFFNet
from dataloader import FoD500Loader, DDFF12Loader


def _import_dfv_calmetrics():
    # DFV's eval_FoD500.py parses sys.argv at import time, so hide our own arguments from it.
    argv = sys.argv
    sys.argv = argv[:1]
    try:
        from eval_FoD500 import calmetrics
    finally:
        sys.argv = argv
    return calmetrics


calmetrics = _import_dfv_calmetrics()


def load_dff_model(loadmodel):

    # loading DFV model
    level = 4
    use_diff = 1

    model_dff = DFFNet(clean=False, level=level, use_diff=use_diff)
    model_dff = nn.DataParallel(model_dff)
    model_dff.cuda()

    pretrained_dict = torch.load(loadmodel)
    pretrained_dict['state_dict'] = {k: v for k, v in pretrained_dict['state_dict'].items() if 'disp' not in k}
    model_dff.load_state_dict(pretrained_dict['state_dict'], strict=False)
    model_dff.eval()

    return model_dff


def run_dff_model(model_dff, img_stack, foc_dist):
    # In eval mode, DFFNet returns (disparity, uncertainty, softmax(cost)).
    # We additionally need the cost volume before softmax, so capture it from the last decoder
    # and upsample it in the same way as DFFNet.forward does.
    captured = {}

    def hook(module, inputs, output):
        captured['cost'] = output[1]

    handle = model_dff.module.decoder3.register_forward_hook(hook)
    try:
        pred, std, focusMap = model_dff(img_stack, foc_dist)
    finally:
        handle.remove()

    h, w = img_stack.shape[-2:]
    cost = F.interpolate(captured['cost'], [h, w], mode='bilinear').squeeze()
    return pred, std, focusMap, cost


def get_original_stack(img_stack):
    # Undo the ImageNet normalization.
    # img_stack: (1,S,C,H,W)
    img_mean = torch.FloatTensor([0.485, 0.456, 0.406]).reshape([1,1,3,1,1]).cuda()
    img_std = torch.FloatTensor([0.229, 0.224, 0.225]).reshape([1,1,3,1,1]).cuda()
    img_stack_original = img_stack * img_std + img_mean
    img_stack_original = img_stack_original.squeeze(0)
    img_stack_original = torch.clamp(img_stack_original, 0, 1)
    return img_stack_original
