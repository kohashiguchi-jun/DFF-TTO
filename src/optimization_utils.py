import torch
from torch.optim.lr_scheduler import LambdaLR
import math


def set_optimizer(model, args):
    learnable_part = args.learnable_part
    start = args.learnable_range[0]
    end = args.learnable_range[1]
    lr = args.base_lr

    if learnable_part == 'all':
        optimizer = torch.optim.Adam(model.parameters(), lr)
    elif learnable_part == 'encoder':
        optimizer = torch.optim.Adam(model.pretrained.blocks[start:end+1].parameters(), lr)
    elif learnable_part == 'decoder':
        optimizer = torch.optim.Adam(model.depth_head.parameters(), lr)
    else:
        print('invalid learnable_part')
        exit()

    return optimizer


# learning rate scheduler: linear warmup followed by a constant learning rate.
# Optionally, cosine annealing down to min_lr until end_of_cosine_annealing
# (not used in the paper; enabled only when both --end_of_cosine_annealing and --min_lr are given).
def get_scheduler(optimizer, args):
    end_of_cosine_annealing = args.end_of_cosine_annealing
    warmup_steps = args.warmup_steps
    base_lr = args.base_lr
    min_lr = args.min_lr
    use_cosine_annealing = end_of_cosine_annealing is not None and min_lr is not None

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        if not use_cosine_annealing:
            return 1.0
        # cosine annealing
        progress = min(1.0, float(current_step - warmup_steps) / float(max(1, end_of_cosine_annealing - warmup_steps)))
        return max(min_lr / base_lr, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


# early stopping based on the relative improvement of the loss within a window
def early_stopping(window_beginning, window_end, th=1e-2):
    if window_beginning == 0:
        return False
    rel_impr = (window_beginning - window_end) / window_beginning
    return rel_impr < th
