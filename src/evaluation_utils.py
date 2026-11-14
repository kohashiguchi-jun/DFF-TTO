import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

from dfv_utils import calmetrics


# The metrics follow the evaluation scripts of DFV (eval_FoD500.py / eval_DDFF12.py)
def calculate_metrics_on_one_image(depth_gt, depth_pred, args):
    # set foc_dist_min, foc_dist_max
    if args.dataset_type == 'FoD500':
        foc_dist_min = 0.0
        foc_dist_max = 1.5
    elif args.dataset_type == 'DDFF-12':
        foc_dist_min = 0.02
        foc_dist_max = 0.28
    else:
        raise ValueError('Invalid dataset_type')

    # set valid mask
    if args.ignore_out_of_range:
        # same evaluation protocol as HybridDepth
        mk = (depth_gt >= foc_dist_min) & (depth_gt <= foc_dist_max)
    else:
        mk = (depth_gt > 0.0)
    
    # apply the valid mask
    depth_pred_valid = depth_pred[mk]
    depth_gt_valid = depth_gt[mk]
    numPixels = mk.sum() # number of valid pixels

    # clamp pred/gt with a small value for log and delta metrics
    eps = 1e-6
    depth_pred_valid_safe = np.clip(depth_pred_valid, eps, None)
    depth_gt_valid_safe = np.clip(depth_gt_valid, eps, None)

    # bumpiness is evaluated only on the valid pixels (target > 0)
    depth_gt[~mk] = 0.0

    # mse, rms, logrms
    squared_errors = np.square(depth_pred_valid - depth_gt_valid)
    mse = squared_errors.sum() / numPixels
    rms = np.sqrt(mse)
    log_squared_errors = np.square(np.log(depth_pred_valid_safe) - np.log(depth_gt_valid_safe))
    logrms = np.sqrt(log_squared_errors.sum() / numPixels)

    # absrel, sqrel
    absrel = np.divide(np.abs(depth_pred_valid - depth_gt_valid), depth_gt_valid).sum() / numPixels
    sqrel = np.divide(np.square(depth_pred_valid - depth_gt_valid), depth_gt_valid).sum() / numPixels

    # accuracies
    accuracies = np.zeros(3)
    accthrs = [1.25, 1.25 ** 2, 1.25 ** 3]
    acc = np.maximum(np.divide(depth_pred_valid_safe, depth_gt_valid_safe), np.divide(depth_gt_valid_safe, depth_pred_valid_safe))
    for i, thr in enumerate(accthrs):
        if depth_pred_valid.sum() == 0:
            accuracies[i] = 0.0
        else:
            accuracies[i] = (acc < thr).sum() / numPixels * 100.

    bump = calc_bumpiness(depth_pred, depth_gt, numPixels)

    return [mse, rms, logrms, absrel, sqrel, accuracies[0], accuracies[1], accuracies[2], bump]


def calc_bumpiness(pred, target, numPixels):
    # Bumpiness (Frobenius norm of the Hessian of the error) computed by DFV's evaluation code.
    # DFV normalizes it by the number of pixels with target > 0; renormalize it by the number of
    # valid pixels used for the other metrics.
    accthrs = [1.25, 1.25 ** 2, 1.25 ** 3]
    metrics = calmetrics(pred, target, 1.0, accthrs, bumpinessclip=0.05, ignore_zero=True)
    return metrics[0, 9] * (target > 0).sum() / numPixels


def add_colorbar(ax, fig, im):
    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size='5%', pad=0.1)
    fig.colorbar(im, cax)

def save_error_map_02(args, all_in_focus, depth_gt, depth_dff, depth_single_before, depth_single_optimized, mask, dataset_type, save_path, inx, indices, upper_limit):

    if dataset_type == 'FoD500':
        lower_limit = 0.0
        upper_limit = 1.5
    elif dataset_type in ['DDFF-12']:
        lower_limit = min(depth_single_optimized.min(), depth_single_before.min(), depth_dff.min())
        upper_limit = max(depth_single_optimized.max(), depth_single_before.max(), depth_dff.max())
    else:
        raise ValueError('Invalid dataset')

    error_map_dff = (depth_dff - depth_gt) ** 2
    error_map_single_before = (depth_single_before - depth_gt) ** 2
    error_map_single_optimized = (depth_single_optimized - depth_gt) ** 2

    error_map_vs_before = (depth_single_optimized - depth_single_before) ** 2

    if dataset_type == 'FoD500':
        error_upper_limit = np.nanmax(np.nanpercentile(error_map_single_optimized, 90))
        error_lower_limit = np.nanmin(np.nanpercentile(error_map_single_optimized, 10))
    elif dataset_type == 'DDFF-12':
        error_upper_limit = np.nanmax(np.nanpercentile(error_map_single_optimized, 90))
        error_lower_limit = np.nanmin(np.nanpercentile(error_map_single_optimized, 10))

    else:
        raise ValueError('Invalid dataset')

    fontsize = 35
    plt.rcParams["font.size"] = fontsize
    depth_color = 'viridis'
    error_color = 'jet'

    if dataset_type == 'FoD500':
        figsize = (40, 60)
    elif dataset_type == 'DDFF-12':
        figsize = (40, 40)
    else:
        raise ValueError('Invalid dataset')

    fig, ax = plt.subplots(5, 3, figsize=figsize)

    ax_tmp = ax[0,0]
    ax_tmp.imshow(all_in_focus)
    ax_tmp.set_title('All-in-focus')

    ax_tmp = ax[0,1]
    im = ax_tmp.imshow(depth_gt, cmap=depth_color, vmin=lower_limit, vmax=upper_limit)
    add_colorbar(ax_tmp, fig, im)
    ax_tmp.set_title('GT')

    ax_tmp= ax[0,2]
    im = ax_tmp.imshow(mask, cmap='hot', vmin=0, vmax=1)
    add_colorbar(ax_tmp, fig, im)
    ax_tmp.set_title('Confidence')

    ax_tmp = ax[1,0]
    im = ax_tmp.imshow(depth_dff, cmap=depth_color, vmin=lower_limit, vmax=upper_limit)
    add_colorbar(ax_tmp, fig, im)
    ax_tmp.set_title('DFF')

    ax_tmp = ax[1,1]
    im = ax_tmp.imshow(depth_single_before, cmap=depth_color, vmin=lower_limit, vmax=upper_limit)
    add_colorbar(ax_tmp, fig, im)
    ax_tmp.set_title('Linear')

    ax_tmp = ax[1,2]
    im = ax_tmp.imshow(depth_single_optimized, cmap=depth_color, vmin=lower_limit, vmax=upper_limit)
    add_colorbar(ax_tmp, fig, im)
    ax_tmp.set_title('Ours')

    ax_tmp = ax[2,0]
    im = ax_tmp.imshow(error_map_dff, cmap=error_color, vmin=error_lower_limit, vmax=error_upper_limit)
    add_colorbar(ax_tmp, fig, im)

    ax_tmp = ax[2,1]
    add_colorbar(ax_tmp, fig, im)
    im = ax_tmp.imshow(error_map_single_before, cmap=error_color, vmin=error_lower_limit, vmax=error_upper_limit)
    add_colorbar(ax_tmp, fig, im)

    ax_tmp = ax[2,2]
    add_colorbar(ax_tmp, fig, im)
    im = ax_tmp.imshow(error_map_single_optimized, cmap=error_color, vmin=error_lower_limit, vmax=error_upper_limit)
    add_colorbar(ax_tmp, fig, im)

    ax_tmp = ax[3,0]
    im = ax_tmp.imshow(error_map_dff, cmap=error_color, vmin=0.0, vmax=error_upper_limit)
    add_colorbar(ax_tmp, fig, im)

    ax_tmp = ax[3,1]
    im = ax_tmp.imshow(error_map_single_before, cmap=error_color, vmin=0.0, vmax=error_upper_limit)
    add_colorbar(ax_tmp, fig, im)

    ax_tmp = ax[3,2]
    im = ax_tmp.imshow(error_map_single_optimized, cmap=error_color, vmin=0.0, vmax=error_upper_limit)
    add_colorbar(ax_tmp, fig, im)

    ax_tmp = ax[4,0]
    im = ax_tmp.imshow(error_map_vs_before, cmap=error_color, vmin=0.0, vmax=0.001)
    add_colorbar(ax_tmp, fig, im)

    ax_tmp = ax[4,1]
    im = ax_tmp.imshow(error_map_vs_before, cmap=error_color, vmin=0.0, vmax=0.0001)
    add_colorbar(ax_tmp, fig, im)

    metrics_dff, metrics_single_before, metrics_single_optimized = read_quantitative(args.dir_path)
    mse = [metrics_dff[indices.index(inx), 0], metrics_single_before[indices.index(inx), 0], metrics_single_optimized[indices.index(inx), 0]]
    text = f'  DFF  : {mse[0]:.6f}\nLinear : {mse[1]:.6f}\n Ours  : {mse[2]:.6f}'
    ax[4,2].text(0.5, 0.5, text, fontsize=60, ha='center', va='center')

    for i in range(5):
        for j in range(3):
            ax[i, j].axis('off')

    plt.tight_layout()
    fig.savefig(os.path.join(save_path, f'error_maps_{inx:03}.png'), bbox_inches='tight')
    plt.close(fig)

def read_quantitative(dir_path):
    metrics_dff = np.genfromtxt(os.path.join(dir_path, 'metrics_disp_dff.txt'), delimiter=' ', skip_header=3, usecols=range(1,9))
    metrics_single_before = np.genfromtxt(os.path.join(dir_path, 'metrics_disp_single_before.txt'), delimiter=' ', skip_header=3, usecols=range(1,9))
    metrics_single_optimized = np.genfromtxt(os.path.join(dir_path, 'metrics_disp_single_optimized.txt'), delimiter=' ', skip_header=3, usecols=range(1,9))
    metrics_dff = metrics_dff[:-1]
    metrics_single_before = metrics_single_before[:-1]
    metrics_single_optimized = metrics_single_optimized[:-1]

    return metrics_dff, metrics_single_before, metrics_single_optimized
