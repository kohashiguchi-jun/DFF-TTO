import os

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2

from common_utils import normalize_torch


# Sobel gradient magnitude
def calc_sobel(all_in_focus):
    # all_in_focus: ndarray

    gray = cv2.cvtColor(all_in_focus, cv2.COLOR_RGB2GRAY)

    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel = np.sqrt(sobelx**2 + sobely**2)

    return sobel


def make_mask_01(img_stack_original):
    # standard deviation of the pixel values along the focal stack
    std_img = torch.std(torch.squeeze(img_stack_original), dim=0)
    std_img = torch.max(std_img, dim=0).values # max over RGB
    mask = std_img
    return mask


def make_mask_02(all_in_focus):
    sobel = calc_sobel(all_in_focus)
    mask = torch.Tensor(sobel).cuda()
    return mask


# local (spatial) standard deviation of the all-in-focus image
def make_mask_03(all_in_focus):
    gray = cv2.cvtColor(all_in_focus, cv2.COLOR_RGB2GRAY)
    gray = gray.astype(np.float32)

    kernel_size = 3
    mean = cv2.boxFilter(gray, -1, (kernel_size, kernel_size), borderType=cv2.BORDER_REFLECT)
    mean_sqr = cv2.boxFilter(gray**2, -1, (kernel_size, kernel_size), borderType=cv2.BORDER_REFLECT)
    spatial_std = np.sqrt(mean_sqr - mean**2)

    mask = torch.Tensor(spatial_std).cuda()

    # set the 2-pixel border to zero
    mask[:2, :] = 0.0
    mask[-2:, :] = 0.0
    mask[:, :2] = 0.0
    mask[:, -2:] = 0.0

    return mask


def mask_half(H, W, side='left'):
    mask = torch.zeros(H, W)

    if side == 'left':
        mask[:, : W // 2] = 1.0
    elif side == 'right':
        mask[:, W // 2:] = 1.0
    elif side == 'top':
        mask[: H // 2, :] = 1.0
    elif side == 'bottom':
        mask[H // 2:, :] = 1.0
    else:
        raise ValueError('Invalid side: {}'.format(side))

    return mask.cuda()

def mask_zero(H, W):
    mask = torch.zeros(H, W)
    return mask.cuda()

def mask_one(H, W):
    mask = torch.ones(H, W)
    return mask.cuda()


def mask_random_01(H, W, p=0.5):
    # randomly set p * H * W pixels to 1.0
    N = H * W
    k = int(N * p)
    mask = torch.zeros(N, dtype=torch.float32)
    indices = torch.randperm(N)[:k]
    mask[indices] = 1.0
    mask = mask.view(H, W).cuda()
    return mask

def mask_random_02(std, sampling_rate=0.1):
    # randomly sample pixels with a probability that is higher for lower DFV uncertainty
    H, W = std.shape

    weights = 1 - normalize_torch(std)

    weights_flat = weights.flatten()
    prob = weights_flat / weights_flat.sum()
    indices = torch.multinomial(prob, num_samples=int(H * W * sampling_rate), replacement=False)

    mask = torch.zeros(H * W, dtype=torch.float32)
    mask[indices] = 1.0
    mask = mask.view(H, W)
    return mask.cuda()


def make_mask(args, std, img_stack_original, all_in_focus, inx):
    dir_path = args.dir_path

    if args.mask_type in ['spatial_std', 'focal_std', 'sobel']:
        if args.mask_type == 'spatial_std':
            mask = make_mask_03(all_in_focus)
        elif args.mask_type == 'focal_std':
            mask = make_mask_01(img_stack_original)
        elif args.mask_type == 'sobel':
            mask = make_mask_02(all_in_focus)
        else:
            pass
        # normalize and threshold
        mask = normalize_torch(mask)
        mask[mask < args.mask_threshold] = 0.0

    # confidence from the DFV uncertainty
    elif args.mask_type == 'dfv_uncertainty':
        mask = std
        # normalize (higher uncertainty -> lower confidence) and threshold
        mask = 1 - normalize_torch(mask)
        mask[mask < args.mask_threshold] = 0.0

    # random masks
    elif args.mask_type == 'random_from_uniform':
        mask = mask_random_01(all_in_focus.shape[0], all_in_focus.shape[1], p=args.random_mask_rate)
    elif args.mask_type == 'random_from_dfv_uncertainty':
        mask = mask_random_02(std, sampling_rate=args.random_mask_rate)

    # masks for sanity checks
    elif args.mask_type in ['half_left', 'half_right', 'half_top', 'half_bottom', 'all_zero', 'all_one']:
        H, W = all_in_focus.shape[0], all_in_focus.shape[1]
        if args.mask_type == 'half_left':
            mask = mask_half(H, W, side='left')
        elif args.mask_type == 'half_right':
            mask = mask_half(H, W, side='right')
        elif args.mask_type == 'half_top':
            mask = mask_half(H, W, side='top')
        elif args.mask_type == 'half_bottom':
            mask = mask_half(H, W, side='bottom')
        elif args.mask_type == 'all_zero':
            mask = mask_zero(H, W)
        elif args.mask_type == 'all_one':
            mask = mask_one(H, W)
        else:
            pass

    else:
        raise ValueError('Invalid mask_type: {}'.format(args.mask_type))


    # save the mask
    mask_np = mask.cpu().detach().numpy()
    os.makedirs(os.path.join(dir_path, 'images', 'heat_map_mask'), exist_ok=True)
    os.makedirs(os.path.join(dir_path, 'images', 'mask'), exist_ok=True)

    if os.path.exists(os.path.join(dir_path, 'images', 'mask', f'mask_{inx:0>3}.npy')):
        raise ValueError(f'Mask file already exists: mask_{inx:0>3}.npy')
    np.save(os.path.join(dir_path, 'images', 'mask', f'mask_{inx:0>3}.npy'), mask_np)

    plt.imshow(mask_np, cmap='hot', vmin=0, vmax=1, interpolation='nearest')
    plt.colorbar()
    plt.savefig(os.path.join(dir_path, 'images', 'heat_map_mask', f'heat_map_mask_{inx:0>3}.png'))
    plt.close()

    return mask
