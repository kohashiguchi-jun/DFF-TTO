import os
import sys
import random

import logging
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2


# Write to both the terminal and a file
class DualOutput:
    def __init__(self, file, toTerminal, toFile):
        self.terminal = sys.__stdout__
        self.file = file
        self.toTerminal = toTerminal
        self.toFile = toFile

    def write(self, message):
        if self.toTerminal:
            self.terminal.write(message)
        if self.toFile:
            self.file.write(message)

    def flush(self):
        if self.toTerminal:
            self.terminal.flush()
        if self.toFile:
            self.file.flush()


def set_logger(dir_path, toTerminal=True, toFile=True):

    logging.basicConfig(level=logging.INFO)

    if toFile:
        stdout_file = open(os.path.join(dir_path, 'log.txt'), 'w')
        stderr_file = open(os.path.join(dir_path, 'log_err.txt'), 'w')
    else:
        stdout_file = None
        stderr_file = None

    # replace stdout / stderr with DualOutput
    sys.stdout = DualOutput(stdout_file, toTerminal, toFile)
    sys.stderr = DualOutput(stderr_file, toTerminal, toFile)

def set_gpu_logger(dir_path, gpu_id, toTerminal=True, toFile=True):

    logging.basicConfig(level=logging.INFO)

    if toFile:
        log_dir = os.path.join(dir_path, 'log')
        log_err_dir = os.path.join(dir_path, 'log_err')
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(log_err_dir, exist_ok=True)
        stdout_file = open(os.path.join(log_dir, f'gpu{gpu_id}.txt'), 'w')
        stderr_file = open(os.path.join(log_err_dir, f'gpu{gpu_id}.txt'), 'w')
    else:
        stdout_file = None
        stderr_file = None

    # replace stdout / stderr with DualOutput
    sys.stdout = DualOutput(stdout_file, toTerminal, toFile)
    sys.stderr = DualOutput(stderr_file, toTerminal, toFile)


def set_device():
    if torch.cuda.is_available():
        device = 'cuda'
    else:
        print('No GPU available')
        exit()
    return device


def get_all_in_focus(img_stack_original, focusMap):

    img_stack_original = img_stack_original.unsqueeze(0).permute(0,2,1,3,4)
    focusMap_fivedim = focusMap.unsqueeze(0).unsqueeze(0)
    full_focus = torch.sum(img_stack_original * focusMap_fivedim, axis=2, keepdim=True)
    full_focus = full_focus.squeeze()
    all_in_focus = full_focus.permute(1,2,0).cpu().detach().numpy()
    all_in_focus = (all_in_focus * 255).astype(np.uint8)

    return all_in_focus


def save_imgs(images_dict, inx, indices, dir_path, dataset_type):
    os.makedirs(os.path.join(dir_path, 'images'), exist_ok=True)

    if dataset_type == 'FoD500':
        # DFV clips the FoD500 depth at 1.5
        upper_limit = 1.5
        lower_limit = 0.0
    elif dataset_type == 'DDFF-12':
        # GT does not cover the whole image, so the color range is set from the predictions
        upper_limit = max(images_dict['disp_dff'].max(), images_dict['disp_single_before'].max(), images_dict['disp_single_optimized'].max())
        lower_limit = min(images_dict['disp_dff'].min(), images_dict['disp_single_before'].min(), images_dict['disp_single_optimized'].min())
    else:
        raise ValueError('Invalid dataset')

    for key in images_dict.keys():
        os.makedirs(os.path.join(dir_path, f'images/{key}'), exist_ok=True)
        if key == 'all_in_focus':
            bgr = cv2.cvtColor(images_dict[key], cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(dir_path, f'images/{key}', f'{key}_{inx:03}' + '.png'), bgr)
        elif key == 'focus_volume':
            np.save(os.path.join(dir_path, f'images/{key}', f'{key}_{inx:03}' + '.npy'), images_dict[key].astype(np.float32))
        else:
            np.save(os.path.join(dir_path, f'images/{key}', f'{key}_{inx:03}' + '.npy'), images_dict[key].astype(np.float32))

            dmap = images_dict[key]
            if dataset_type in ['FoD500']:
                dmap = 1.0 / dmap
                dmap = dmap.clip(lower_limit, upper_limit)
            elif dataset_type == 'DDFF-12':
                pass
            else:
                raise ValueError('Invalid dataset')

            os.makedirs(os.path.join(dir_path, f'images/heatmap_{key}'), exist_ok=True)
            if key == 'disp_single_original':
                plt.imshow(dmap, cmap='viridis')
            else:
                plt.imshow(dmap, cmap='viridis', vmin=lower_limit, vmax=upper_limit)
            plt.colorbar()
            plt.savefig(os.path.join(dir_path, f'images/heatmap_{key}', f'heatmap_{key}_{inx:03}' + '.png'))
            plt.close()


def load_depthmaps(dataset_type, dir_path, inx, ignore_zero=False, load_before=False, load_mask=False):

    disp_dff = np.load(os.path.join(dir_path, 'images', 'disp_dff', f'disp_dff_{inx:0>3}.npy'))
    disp_single_optimized = np.load(os.path.join(dir_path, 'images', 'disp_single_optimized', f'disp_single_optimized_{inx:0>3}.npy'))
    disp_gt = np.load(os.path.join(dir_path, 'images', 'disp_gt', f'disp_gt_{inx:0>3}.npy'))
    all_in_focus = cv2.imread(os.path.join(dir_path, 'images', 'all_in_focus', f'all_in_focus_{inx:0>3}.png'), -1)
    if load_before:
        disp_single_before = np.load(os.path.join(dir_path, 'images', 'disp_single_before', f'disp_single_before_{inx:0>3}.npy'))
    if load_mask:
        mask = np.load(os.path.join(dir_path, 'images', 'mask', f'mask_{inx:0>3}.npy'))

    all_in_focus = cv2.cvtColor(all_in_focus, cv2.COLOR_BGR2RGB)

    if dataset_type == 'FoD500':
        upper_limit = 1.5
        depth_gt = 1.0 / disp_gt
        depth_dff = 1.0 / disp_dff
        depth_single_optimized = 1.0 / disp_single_optimized
        if load_before:
            depth_single_before = 1.0 / disp_single_before

    elif dataset_type == 'DDFF-12':
        upper_limit = disp_single_optimized.max()
        depth_gt = disp_gt
        depth_dff = disp_dff
        depth_single_optimized = disp_single_optimized
        if load_before:
            depth_single_before = disp_single_before

    else:
        raise ValueError('Invalid dataset')

    depth_gt[depth_gt == 0.0] = np.nan
    if ignore_zero:
        depth_dff[depth_gt == 0.0] = 0.0
        depth_single_optimized[depth_gt == 0.0] = 0.0
        if load_before:
            depth_single_before[depth_gt == 0.0] = 0.0

    if not load_before:
        if not load_mask:
            return depth_dff, depth_single_optimized, depth_gt, all_in_focus, upper_limit
        else:
            return depth_dff, depth_single_optimized, depth_gt, all_in_focus, mask, upper_limit
    else:
        if not load_mask:
            return depth_dff, depth_single_before, depth_single_optimized, depth_gt, all_in_focus, upper_limit
        else:
            return depth_dff, depth_single_before, depth_single_optimized, depth_gt, all_in_focus, mask, upper_limit


def scale_toDFF(pred_disp, disp_dff, args, mask=None):

    if mask == None or args.use_mask_in_scaling == False:
        masked_pred_disp = pred_disp
        masked_disp_dff = disp_dff
    else:
        masked_pred_disp = pred_disp * mask
        masked_disp_dff = disp_dff * mask

    if args.scale_method == 'min_max':
        disp_scaled = (pred_disp - masked_pred_disp.min()) / (masked_pred_disp.max() - masked_pred_disp.min()) * (masked_disp_dff.max() - masked_disp_dff.min()) + masked_disp_dff.min()
        a = (masked_disp_dff.max() - masked_disp_dff.min()) / (masked_pred_disp.max() - masked_pred_disp.min())
        b = masked_disp_dff.min() - a * masked_pred_disp.min()

    elif args.scale_method == 'mean_std':
        disp_scaled = (pred_disp - masked_pred_disp.mean()) / masked_pred_disp.std() * masked_disp_dff.std() + masked_disp_dff.mean()
        a = masked_disp_dff.std() / masked_pred_disp.std()
        b = masked_disp_dff.mean() - a * masked_pred_disp.mean()

    elif args.scale_method == 'least_squares':
        x_data = masked_pred_disp.flatten()
        y_data = masked_disp_dff.flatten()
        x_mean = torch.mean(x_data)
        y_mean = torch.mean(y_data)
        a = torch.sum((x_data - x_mean) * (y_data - y_mean)) / torch.sum((x_data - x_mean) ** 2)
        b = y_mean - a * x_mean
        disp_scaled = a * pred_disp + b

    elif args.scale_method == 'huber':
        x = masked_pred_disp.flatten()
        y = masked_disp_dff.flatten()
        a, b = fit_IRLS(x, y, loss_type='huber', delta=0.05, iters=5)
        disp_scaled = a * pred_disp + b

    elif args.scale_method == 'charbonnier':
        x = masked_pred_disp.flatten()
        y = masked_disp_dff.flatten()
        a, b = fit_IRLS(x, y, loss_type='charbonnier', eps=1e-10, iters=5)
        disp_scaled = a * pred_disp + b

    else:
        raise ValueError('Invalid scaling method')

    scale_params = {'slope': a, 'intercept': b}
    return disp_scaled, scale_params


def charbonnier_loss(r, eps=1e-3, w=None):
    if w is None:
        return torch.sum(torch.sqrt(r**2 + eps**2))
    else:
        return torch.sum(w * torch.sqrt(r**2 + eps**2))


def charbonnier_loss_split(disp_dff, pred, eps=1e-3, w=None, th=0.1):
    r = disp_dff - pred
    loss_map = torch.sqrt(r**2 + eps**2)

    if w is not None:
        loss_map = w * loss_map

    mask_high = (loss_map >= th)
    mask_low = (loss_map < th)

    loss_high = torch.sum(loss_map[mask_high]) if torch.any(mask_high) else torch.tensor(0.0, device=disp_dff.device)
    loss_low = torch.sum(loss_map[mask_low]) if torch.any(mask_low) else torch.tensor(0.0, device=disp_dff.device)

    return loss_high + loss_low


def fit_IRLS(x, y, loss_type='charbonnier', delta=0.05, eps=1e-3, iters=5):
    a = torch.tensor(1.0, device=x.device)
    b = torch.tensor(0.0, device=x.device)

    for _ in range(iters):
        r = y - (a * x + b)

        if loss_type == 'charbonnier':
            w = 1.0 / torch.sqrt(r**2 + eps**2)
        elif loss_type == 'huber':
            w = torch.ones_like(r)
            mask = (r.abs() > delta)
            w[mask] = delta / r[mask].abs()
        else:
            raise ValueError('Invalid loss type')

        Sw = w.sum()
        Sx = (w * x).sum()
        Sy = (w * y).sum()
        Sxx = (w * x * x).sum()
        Sxy = (w * x * y).sum()

        denom = (Sxx * Sw - Sx * Sx).clamp(min=1e-9)
        a = (Sxy * Sw - Sx * Sy) / denom
        b = (Sxx * Sy - Sx * Sxy) / denom

    return a.detach(), b.detach()


def fix_seeds(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def normalize_torch(x):
    x = (x - torch.min(x)) / (torch.max(x) - torch.min(x))
    return x
