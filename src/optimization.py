import os

import gc
import numpy as np
import torch
from torch.autograd import Variable
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time
import torch.nn.functional as F

from common_utils import get_all_in_focus, scale_toDFF, charbonnier_loss, charbonnier_loss_split
from dfv_utils import get_original_stack, run_dff_model
from da2_utils import load_params, infer_image
from mask import make_mask
from optimization_utils import set_optimizer, get_scheduler, early_stopping


class CustomLoss_ver03(torch.nn.Module):
    def __init__(self, grad_loss_weight=1e-10):
        super().__init__()
        self.grad_loss_weight = grad_loss_weight
        self.main_loss = 0.0
        self.grad_loss = 0.0
        self.imgs = dict()
        self.charbonnier_eps = 1e-10
        self.charbonnier_eps_grad = 1e-10

    def calc_grad(self, x):
        d_h = x[:, 1:] - x[:, :-1]
        d_w = x[1:, :] - x[:-1, :]
        return d_h, d_w

    def calc_ratio(self, x):
        d_h = x[:, 1:] / x[:, :-1]
        d_w = x[1:, :] / x[:-1, :]
        return d_h, d_w

    def calc_grad_loss(self, pred, disp_single_before, mask, args):
        if args.grad_type == 'diff':
            d_disp_before_dh, d_disp_before_dw = self.calc_grad(disp_single_before)
            d_pred_dh, d_pred_dw = self.calc_grad(pred)
        elif args.grad_type == 'ratio':
            d_disp_before_dh, d_disp_before_dw = self.calc_ratio(disp_single_before)
            d_pred_dh, d_pred_dw = self.calc_ratio(pred)
        else:
            print('invalid grad_type')
            exit()

        if args.grad_loss_type == 'L2':
            grad_loss_map_h = (d_disp_before_dh - d_pred_dh) ** 2
            grad_loss_map_w = (d_disp_before_dw - d_pred_dw) ** 2
        elif args.grad_loss_type == 'L1':
            grad_loss_map_h = torch.abs(d_disp_before_dh - d_pred_dh)
            grad_loss_map_w = torch.abs(d_disp_before_dw - d_pred_dw)
        elif args.grad_loss_type == 'log':
            grad_loss_map_h = torch.log(torch.abs(d_disp_before_dh - d_pred_dh) + 1.0)
            grad_loss_map_w = torch.log(torch.abs(d_disp_before_dw - d_pred_dw) + 1.0)
        elif args.grad_loss_type == 'charbonnier':
            grad_loss_map_h = torch.sqrt((d_disp_before_dh - d_pred_dh) ** 2 + self.charbonnier_eps_grad ** 2)
            grad_loss_map_w = torch.sqrt((d_disp_before_dw - d_pred_dw) ** 2 + self.charbonnier_eps_grad ** 2)
        else:
            print('invalid grad_loss_type')
            exit()

        grad_loss = (torch.sum(grad_loss_map_h) + torch.sum(grad_loss_map_w)) / np.prod(d_pred_dh.shape)

        self.grad_loss = (self.grad_loss_weight * grad_loss).item()
        return grad_loss

    def calc_main_loss(self, mask, pred, focusMap, foc_dist, disp_dff, args):
        if args.main_loss_type == 'focus_volume':
            if not args.use_mask_in_loss:
                raise ValueError('use_mask_in_loss must be True when main_loss_type is focus_volume')
            pred_expanded = pred.expand(5, -1, -1)
            self.imgs['loss_map'] = torch.sum(focusMap * (foc_dist - pred_expanded) ** 2, dim=0)
            self.imgs['loss_with_weight'] = torch.sum(focusMap * mask * (foc_dist - pred_expanded) ** 2, dim=0)
            loss = torch.sum(focusMap * mask * (foc_dist - pred_expanded) ** 2)
            loss /= np.prod(pred_expanded.shape)

        elif args.main_loss_type == 'direct_error':
            if not args.use_mask_in_loss:
                raise ValueError('use_mask_in_loss must be True when main_loss_type is direct_error')
            self.imgs['loss_map'] = torch.sum((disp_dff - pred) ** 2)
            self.imgs['loss_with_weight'] = torch.sum(mask * (disp_dff - pred) ** 2)
            loss = torch.sum(mask * (disp_dff - pred) ** 2)
            loss /= np.prod(pred.shape)

        elif args.main_loss_type == 'L1':
            self.imgs['loss_map'] = torch.abs(disp_dff - pred)
            self.imgs['loss_with_weight'] = torch.abs(mask * (disp_dff - pred))
            if args.use_mask_in_loss:
                loss = torch.sum(mask * torch.abs(disp_dff - pred))
            else:
                loss = torch.sum(torch.abs(disp_dff - pred))
            loss /= np.prod(pred.shape)

        elif args.main_loss_type == 'charbonnier':
            self.imgs['loss_map'] = torch.sqrt((disp_dff - pred) ** 2 + self.charbonnier_eps ** 2)
            self.imgs['loss_with_weight'] = torch.sqrt(mask * (disp_dff - pred) ** 2 + self.charbonnier_eps ** 2)
            if args.use_mask_in_loss:
                loss = charbonnier_loss(disp_dff - pred, eps=self.charbonnier_eps, w=mask)
            else:
                loss = charbonnier_loss(disp_dff - pred, eps=self.charbonnier_eps)
            loss /= np.prod(pred.shape)

        elif args.main_loss_type == 'charbonnier_split':
            self.imgs['loss_map'] = torch.sqrt((disp_dff - pred) ** 2 + self.charbonnier_eps ** 2)
            self.imgs['loss_with_weight'] = torch.sqrt(mask * (disp_dff - pred) ** 2 + self.charbonnier_eps ** 2)
            if args.use_mask_in_loss:
                loss = charbonnier_loss_split(disp_dff, pred, eps=self.charbonnier_eps, w=mask, th=0.14)
            else:
                loss = charbonnier_loss_split(disp_dff, pred, eps=self.charbonnier_eps, th=0.14)
            loss /= np.prod(pred.shape)

        else:
            raise ValueError(f"Invalid main_loss_type: {args.main_loss_type}")

        self.main_loss = loss.item()
        return loss

    def forward(self, pred, focusMap, mask, foc_dist, disp_dff, disp_single_before, args):
        self.imgs = dict()

        loss = self.calc_main_loss(mask, pred, focusMap, foc_dist, disp_dff, args)

        # Optional gradient loss (not used in the paper; disabled by default with --grad_loss_weight 0)
        if self.grad_loss_weight == 0.0:
            return loss

        grad_loss = self.calc_grad_loss(pred, disp_single_before, mask, args)

        return loss + self.grad_loss_weight * grad_loss


def plot_learning_curve(learning_curve, dir_path, inx, grad_loss=False):
    learning_curve = np.array(learning_curve)
    if not grad_loss:
        plt.plot(learning_curve[11:, 0], learning_curve[11:, 1])
        learning_curve_path = os.path.join(dir_path, 'learning_curve')
        os.makedirs(learning_curve_path, exist_ok=True)
        plt.savefig(os.path.join(learning_curve_path, f'learning_curve_{inx:0>4}.png'))
    else:
        plt.plot(learning_curve[0:, 0], learning_curve[0:, 1])
        plt.plot(learning_curve[0:, 0], learning_curve[0:, 2])
        plt.plot(learning_curve[0:, 0], learning_curve[0:, 3])
        plt.legend(['loss', 'main_loss', 'grad_loss'])
        plt.xlabel('iteration')
        plt.ylabel('loss')
        plt.yscale('log')
        learning_curve_path = os.path.join(dir_path, 'learning_curve_gradloss')
        os.makedirs(learning_curve_path, exist_ok=True)
        plt.savefig(os.path.join(learning_curve_path, f'learning_curve_gradloss_{inx:0>4}.png'))
    plt.close()


def optimization_loop(model, all_in_focus, focusMap, mask, inverse_foc_dist, inx, args, optimizer, scheduler, loss_fn,
                      disp_dff, disp_single_before, std, img_stack_original, scale_params):

    learning_curve = []
    early_stopping_counter = 0

    start_time = time.time()
    print('Start time:', time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time)))

    for t in range(1, args.num_itr+1):
        if args.use_random_mask:
            mask = make_mask(args, std, img_stack_original, all_in_focus, inx)

        pred = infer_image(model, all_in_focus, 518)
        if args.update_scale_params:
            pred, scale_params = scale_toDFF(pred, disp_dff, args, mask)
        else:
            pred = pred * scale_params['slope'] + scale_params['intercept']
        loss = loss_fn(pred, focusMap, mask, inverse_foc_dist, disp_dff, disp_single_before, args)

        if t == 1 or t % 10 == 0:
            print(t, loss.item(), loss_fn.grad_loss)

        learning_curve.append([t, loss.item(), loss_fn.main_loss, loss_fn.grad_loss])

        # early stopping
        if t > args.min_steps:
            if args.use_early_stopping:
                if early_stopping(learning_curve[-20][1], learning_curve[-1][1]):
                    early_stopping_counter += 1
                    if early_stopping_counter >= 3:
                        print(f'Early stopping at iteration {t}')
                        break
                else:
                    early_stopping_counter = 0

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        del pred, loss

    end_time = time.time()
    print('End time:', time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time)))
    print(f'Optimization Time: {end_time - start_time} sec')

    print()
    plot_learning_curve(learning_curve, args.dir_path, inx)
    plot_learning_curve(learning_curve, args.dir_path, inx, grad_loss=True)


def convert_tensor_to_numpy(images_dict):
    for key in images_dict.keys():
        image = images_dict[key]
        if isinstance(image, torch.Tensor):
            images_dict[key] = image.cpu().detach().numpy()
        elif isinstance(image, np.ndarray):
            pass
        else:
            print('invalid type')
            exit()


def set_optimization_input(img_stack, gt, foc_dist, model_dff, args, device):
    # compute the all-in-focus image and the focus volume needed for the optimization

    img_stack = Variable(torch.FloatTensor(img_stack)).cuda()
    img_stack_original = get_original_stack(img_stack)
    H, W = img_stack.shape[3], img_stack.shape[4]

    # preprocess
    if args.preprocess in ['enlarge', 'shrink']:
        img_stack = img_stack.squeeze(0)  # (5,3,H,W)
        if args.preprocess == 'enlarge':
            size_new = (int(np.ceil((H / 32)) * 32), int(np.ceil((W / 32)) * 32))
        elif args.preprocess == 'shrink':
            size_new = (int(np.floor((H / 32)) * 32), int(np.floor((W / 32)) * 32))
        else:
            raise ValueError('invalid preprocess')
        img_stack = F.interpolate(img_stack, size=size_new, mode='bilinear', align_corners=False)
        img_stack = img_stack.unsqueeze(0)  # (1,5,3,H,W)

    # DFV inference
    with torch.no_grad():
        pred, std, focusMap, cost = run_dff_model(model_dff, img_stack, foc_dist)
    del model_dff
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    gc.collect()


    # undo the preprocessing
    if args.preprocess in ['enlarge', 'shrink']:
        pred = F.interpolate(pred, size=(H, W), mode='bilinear', align_corners=False)
        std = F.interpolate(std.unsqueeze(0).unsqueeze(0), size=(H, W), mode='bilinear', align_corners=False).squeeze(0, 1)
        focusMap = F.interpolate(focusMap.unsqueeze(0), size=(H, W), mode='bilinear', align_corners=False).squeeze(0)
        cost = F.interpolate(cost.unsqueeze(0), size=(H, W), mode='bilinear', align_corners=False).squeeze(0)

    gt = gt.squeeze()
    pred = pred.squeeze()


    if args.dataset_type == 'FoD500':
        disp_gt = 1.0 / gt
        disp_dff = 1.0 / pred
        foc_dist = 1.0 / foc_dist
    elif args.dataset_type == 'DDFF-12':
        disp_gt = gt
        disp_dff = pred
        foc_dist = foc_dist
    else:
        raise ValueError('dataset is not supported')

    foc_dist = foc_dist.squeeze().unsqueeze(-1).unsqueeze(-1).to(device)

    # focus scores before softmax (made non-negative)
    focusMap_noSoftMax = torch.exp(cost)

    # get all in focus image
    all_in_focus = get_all_in_focus(img_stack_original, focusMap)

    return img_stack_original, foc_dist, disp_gt, disp_dff, focusMap, focusMap_noSoftMax, std, all_in_focus


def run_optimization_ver02(model, img_stack_original, all_in_focus, foc_dist, focusMap, focusMap_noSoftMax, std,
                           disp_dff, disp_single_before, mask, scale_params, inx, args):

    if not args.use_softmax:
        del focusMap
        focusMap = focusMap_noSoftMax
        del focusMap_noSoftMax
    else:
        del focusMap_noSoftMax

    loss_fn = CustomLoss_ver03(args.grad_loss_weight)
    optimizer = set_optimizer(model, args)
    scheduler = get_scheduler(optimizer, args)

    optimization_loop(model, all_in_focus, focusMap, mask, foc_dist, inx, args, optimizer, scheduler, loss_fn,
                      disp_dff, disp_single_before, std, img_stack_original, scale_params)


def optimize_on_one_sample(model_dff, model, data_tuple, inx, indices, args, device):

    img_stack, gt, foc_dist = data_tuple

    # all-in-focus image and focus volume from DFV
    img_stack_original, foc_dist, disp_gt, disp_dff, focusMap, focusMap_noSoftMax, std, all_in_focus = set_optimization_input(img_stack, gt, foc_dist, model_dff, args, device)

    # confidence mask
    mask = make_mask(args, std, img_stack_original, all_in_focus, inx)

    # mask out DFF outliers
    if args.use_dff_outlier_mask:
        dff_outlier_threshold = torch.quantile(disp_dff, 0.95)
        dff_outlier_mask = (disp_dff > dff_outlier_threshold).float()
        mask = mask * (1 - dff_outlier_mask)
        del dff_outlier_mask

    # load the monocular depth model parameters (reset for each sample)
    load_params(model, args.model_weight_path)
    model = model.to(device)
    model.eval()

    with torch.no_grad():
        disp_single_original = infer_image(model, all_in_focus, 518)
    disp_single_before, scale_params = scale_toDFF(disp_single_original, disp_dff, args, mask)

    # test-time optimization
    model.train()
    run_optimization_ver02(model, img_stack_original, all_in_focus, foc_dist, focusMap, focusMap_noSoftMax, std,
                           disp_dff, disp_single_before, mask, scale_params, inx, args)

    model.eval()
    with torch.no_grad():
        disp_single_optimized = infer_image(model, all_in_focus, 518)
    if args.update_scale_params:
        disp_single_optimized, scale_params = scale_toDFF(disp_single_optimized, disp_dff, args, mask)
    else:
        disp_single_optimized = disp_single_optimized * scale_params['slope'] + scale_params['intercept']

    torch.cuda.empty_cache()
    gc.collect()

    images_dict = {
        'all_in_focus': all_in_focus,
        'disp_gt': disp_gt,
        'disp_dff': disp_dff,
        'disp_single_original': disp_single_original,
        'disp_single_before': disp_single_before,
        'disp_single_optimized': disp_single_optimized,
        'focus_volume': focusMap
    }
    convert_tensor_to_numpy(images_dict)
    return images_dict
