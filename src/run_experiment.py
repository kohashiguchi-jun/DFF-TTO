import os
from datetime import datetime

import argparse
import numpy as np
import json
import torch.multiprocessing as mp
from torch.utils.data import DataLoader

from data_handling import set_dataset
from common_utils import set_logger, set_gpu_logger, save_imgs, set_device, fix_seeds
from dfv_utils import load_dff_model
from da2_utils import load_model
from optimization import optimize_on_one_sample


def experiment_loop(model_dff, model, dataloader, indices, args, device):

    for inx, data_tuple in enumerate(dataloader):
        print(f"{inx+1} / {len(dataloader)}")

        images_dict = optimize_on_one_sample(model_dff, model, data_tuple, indices[inx], indices, args, device)

        save_imgs(images_dict, indices[inx], indices, args.dir_path, args.dataset_type)
        print('\n')


# Worker function for each GPU
def run_on_gpu(gpu_id, args, sampled_indices_chunk):
    if gpu_id == args.gpus[0]:
        set_gpu_logger(args.dir_path, gpu_id, toTerminal=args.toTerminal, toFile=args.toFile)
    else:
        set_gpu_logger(args.dir_path, gpu_id, toTerminal=False, toFile=args.toFile)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = set_device()
    fix_seeds()

    # loading DFF and monocular depth models
    model_dff = load_dff_model(loadmodel=args.dff_weight_path)
    model = load_model()

    # build a DataLoader for the samples assigned to this GPU
    args.sample_indices = sampled_indices_chunk.tolist()
    dataset, indices = set_dataset(args)
    if args.dataset_type == 'DDFF-12':
        # num_workers > 0 fails for the HDF5-based DDFF-12 loader in a spawned process
        dataloader = DataLoader(dataset=dataset, num_workers=0, batch_size=1, shuffle=False)
    else:
        dataloader = DataLoader(dataset=dataset, num_workers=1, batch_size=1, shuffle=False)

    experiment_loop(model_dff, model, dataloader, indices, args, device)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser()

    # general
    parser.add_argument('--toFile', action='store_true')
    parser.add_argument('--toTerminal', action='store_true')
    parser.add_argument('--dir_path', type=str, default=None)
    parser.add_argument('--gpus', type=int, nargs='+', default=[0])

    # pretrained weights
    parser.add_argument('--dff_weight_path', type=str, default=os.path.join(script_dir, './thirdparty/DFV/pretrained_checkpoint/DFF-DFV.tar'))
    parser.add_argument('--model_weight_path', type=str, default=os.path.join(script_dir, './thirdparty/DepthAnythingV2/checkpoints/depth_anything_v2_vitl.pth'))

    # dataset
    parser.add_argument('--dataset_type', type=str, default='FoD500', choices=['FoD500', 'DDFF-12'])
    parser.add_argument('--preprocess', type=str, default='pad', choices=['cut', 'pad', 'enlarge', 'shrink'])
    parser.add_argument('--sample_size', type=int, default=None)
    parser.add_argument('--sample_indices', type=int, nargs='+', default=None)
    parser.add_argument('--sample_range', type=int, nargs=2, default=None)

    # confidence mask
    parser.add_argument('--use_dff_outlier_mask', action='store_true')
    parser.add_argument('--mask_type', type=str, default='spatial_std')
    parser.add_argument('--mask_threshold', type=float, default=0.1)

    # scale and shift alignment
    parser.add_argument('--scale_method', type=str, default='least_squares', choices=['least_squares', 'min_max', 'mean_std', 'huber', 'charbonnier'])
    parser.add_argument('--use_mask_in_scaling', action='store_true')

    # loss
    parser.add_argument('--use_softmax', action='store_true')
    parser.add_argument('--main_loss_type', type=str, default='direct_error', choices=['direct_error', 'focus_volume', 'L1', 'charbonnier', 'charbonnier_split'])
    parser.add_argument('--use_mask_in_loss', action='store_true')

    # optional gradient loss (not used in the paper; disabled when --grad_loss_weight is 0)
    parser.add_argument('--grad_type', type=str, default='diff', choices=['diff', 'ratio'])
    parser.add_argument('--grad_loss_type', type=str, default='L1', choices=['L1', 'L2', 'log', 'charbonnier'])
    parser.add_argument('--grad_loss_weight', type=float, default=0.0)

    # optimization
    parser.add_argument('--update_scale_params', action='store_true')
    parser.add_argument('--learnable_part', type=str, default='all')
    parser.add_argument('--learnable_range', type=int, nargs=2, default=[0, 23])
    parser.add_argument('--num_itr', type=int, default=500)
    parser.add_argument('--base_lr', type=float, default=1e-3)
    parser.add_argument('--warmup_steps', type=int, default=0)
    # optional cosine annealing (not used in the paper; enabled only when both options below are given)
    parser.add_argument('--end_of_cosine_annealing', type=int, default=None)
    parser.add_argument('--min_lr', type=float, default=None)
    # optional early stopping after --min_steps iterations (not used in the paper)
    parser.add_argument('--use_early_stopping', action='store_true')
    parser.add_argument('--min_steps', type=int, default=500)

    # random mask
    parser.add_argument('--use_random_mask', action='store_true')
    parser.add_argument('--random_mask_rate', type=float, default=0.05)

    args = parser.parse_args()

    if args.sample_size is not None and args.sample_indices is None and args.sample_range is None:
        sample_size = args.sample_size
    elif args.sample_indices is not None and args.sample_size is None and args.sample_range is None:
        sample_size = len(args.sample_indices)
    elif args.sample_range is not None and args.sample_size is None and args.sample_indices is None:
        sample_size = args.sample_range[1] - args.sample_range[0]
    else:
        raise ValueError('Please set one of --sample_size, --sample_indices, or --sample_range.')

    # output directory
    if args.dir_path is not None:
        os.makedirs(args.dir_path, exist_ok=True)
    else:
        ex_no = 1
        while os.path.exists(os.path.join(script_dir, '../result', f'{args.dataset_type}_{sample_size:04}samples_{ex_no:0>2}')):
            ex_no += 1
        args.dir_path = os.path.join(script_dir, '../result', f'{args.dataset_type}_{sample_size:04}samples_{ex_no:0>2}')
        os.makedirs(args.dir_path, exist_ok=True)

    set_logger(args.dir_path, args.toTerminal, args.toFile)
    args_dict = vars(args)
    print(json.dumps(args_dict, indent=4))

    fix_seeds()

    dataset, indices = set_dataset(args)
    del dataset

    # split the samples across the GPUs
    num_gpus = len(args.gpus)
    if num_gpus == 0:
        raise RuntimeError("No GPU detected.")
    chunks = np.array_split(indices, num_gpus)

    now = datetime.now()
    print(f"Experiment started at: {now.strftime('%Y-%m-%d %H:%M:%S')}\n")

    mp.set_start_method('spawn', force=True)
    processes = []
    for gpu_id, chunk in zip(args.gpus, chunks):
        p = mp.Process(target=run_on_gpu, args=(gpu_id, args, chunk))
        p.start()
        processes.append(p)
        print(f"Started process on GPU {gpu_id} with {len(chunk)} samples.")

    for p in processes:
        p.join()

    now = datetime.now()
    print(f"\nExperiment finished at: {now.strftime('%Y-%m-%d %H:%M:%S')}\n")


if __name__ == '__main__':
    main()
