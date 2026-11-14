import os

import argparse
import numpy as np
from tqdm import tqdm
import json
import re

from common_utils import load_depthmaps
from evaluation_utils import calculate_metrics_on_one_image, save_error_map_02


def calculate_metrics(args, indices, disp_name, f_all):

    with open(os.path.join(args.dir_path, f'metrics_{disp_name}.txt'), 'w') as f:
        print('sample_indices:', indices, '\n', file=f)
        print('inx mse rms logrms absrel sqrel delta1 delta2 delta3 bump', file=f)

        metrics_list = []

        for inx in tqdm(indices):

            disp_gt = np.load(os.path.join(args.dir_path, 'images', 'disp_gt', f'disp_gt_{inx:03}.npy'))
            disp_pred = np.load(os.path.join(args.dir_path, 'images', disp_name, f'{disp_name}_{inx:03}.npy'))


            # compute metrics (in depth for FoD500, in disparity for DDFF-12)
            if args.dataset_type == 'FoD500':
                depth_gt = 1.0 / disp_gt
                depth_pred = 1.0 / disp_pred
                depth_gt = depth_gt.clip(0, 1.5)
                depth_pred = depth_pred.clip(0, 1.5)
                metrics = calculate_metrics_on_one_image(depth_gt, depth_pred, args)
            elif args.dataset_type == 'DDFF-12':
                metrics = calculate_metrics_on_one_image(disp_gt, disp_pred, args)
            else:
                raise ValueError('Invalid dataset_type')


            # save per-sample metrics
            print(f'{inx:0>3}', end=' ', file=f)
            for i in range(len(metrics)):
                print(f'{metrics[i]:.20f}', end=' ', file=f)
            print(file=f)
            metrics_list.append(metrics)

        # mean over samples
        metrics_array = np.array(metrics_list)
        metrics_mean = np.mean(metrics_array, axis=0)

        print('mean', end=' ', file=f)
        for i in range(metrics_mean.shape[0]):
            print(metrics_mean[i], end=' ', file=f)
        print(file=f)

        print(disp_name, file=f_all)
        for i in range(metrics_mean.shape[0]):
            print(f'{metrics_mean[i]:.10f}', end=' ', file=f_all)
        print('\n', file=f_all)


def save_error_maps_all_sample(args, indices):

    for inx in tqdm(indices):
        error_map_path = os.path.join(args.dir_path, 'eval_images', 'error_maps')
        os.makedirs(error_map_path, exist_ok=True)

        ignore_zero = False
        depth_dff, depth_single_before, depth_single_optimized, depth_gt, all_in_focus, mask, upper_limit = load_depthmaps(args.dataset_type, args.dir_path, inx, ignore_zero, load_before=True, load_mask=True)

        save_error_map_02(args, all_in_focus, depth_gt, depth_dff, depth_single_before, depth_single_optimized, mask, args.dataset_type, error_map_path, inx, indices, upper_limit)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--dir_path', type=str, required=True)
    parser.add_argument('--dataset_type', type=str, default='FoD500', choices=['FoD500', 'DDFF-12'], required=True)
    parser.add_argument('--ignore_out_of_range', action='store_true')
    parser.add_argument('--calc_metrics', action='store_true')
    parser.add_argument('--save_error_map', action='store_true')
    args = parser.parse_args()

    # sample indices are recovered from the saved all-in-focus images
    pattern = re.compile(r'all_in_focus_(\d+)\.png')
    indices = []
    for fname in os.listdir(os.path.join(args.dir_path, 'images', 'all_in_focus')):
        match = pattern.match(fname)
        if match:
            indices.append(int(match.group(1)))
    indices.sort()

    if args.calc_metrics:

        if args.ignore_out_of_range:
            file_name = 'metrics_ignore_out_of_focus.txt'
        else:
            file_name = 'metrics_include_out_of_focus.txt'
        with open(os.path.join(args.dir_path, file_name), 'w') as f_all:
            args_dict = vars(args)
            print(json.dumps(args_dict, indent=4), file=f_all)
            print()

            print('Metrics\nmse rms logrms absrel sqrel delta1 delta2 delta3 bump\n', file=f_all)
            calculate_metrics(args, indices, 'disp_dff', f_all)
            calculate_metrics(args, indices, 'disp_single_before', f_all)
            calculate_metrics(args, indices, 'disp_single_optimized', f_all)

    if args.save_error_map:
        save_error_maps_all_sample(args, indices)


if __name__ == '__main__':
    main()
