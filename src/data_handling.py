import os

import numpy as np
import torchvision
from torch.utils.data import Subset

from dfv_utils import FoD500Loader, DDFF12Loader

DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')


def set_dataset(args):
    dataset_type = args.dataset_type

    if dataset_type == 'FoD500':
        dataset = set_FoD500_dataset()

    elif dataset_type == 'DDFF-12':
        dataset = set_DDFF12_dataset(args)

    else:
        raise ValueError('dataset is not supported')

    # random sampling
    if args.sample_size is not None and args.sample_indices is None and args.sample_range is None:
        sample_size = args.sample_size
        if sample_size < 1 or sample_size > len(dataset):
            raise ValueError('sample_size is out of range')
        indices = subsample_dataset(dataset, sample_size)

    # samples specified by the user
    elif args.sample_size is None:
        if args.sample_indices is None and args.sample_range is not None:
            start, end = args.sample_range
            if start < 0 or end > len(dataset) or start >= end:
                raise ValueError('sample_range is out of range')
            indices = list(range(start, end))
        else:
            indices = args.sample_indices
            if max(indices) >= len(dataset) or min(indices) < 0:
                raise ValueError('sample_indices is out of range')
    else:
        raise ValueError('Only one of sample_size or sample_indices should be specified.')

    print('sampled indices:', indices, '\n')
    dataset_subsampled = Subset(dataset, indices)

    args.sample_size = None
    args.sample_indices = None
    args.sample_range = None

    return dataset_subsampled, indices


# random subsample
def subsample_dataset(dataset, sample_size):
    np.random.seed(0)
    indices = np.random.choice(len(dataset), size=sample_size, replace=False)
    indices = np.sort(indices)
    return indices


class CutSamples(object):
    # Crop the DDFF-12 samples (bottom/right) to a size divisible by 32.
    # Counterpart of DDFF12Loader.PadSamples, which pads instead of cropping.
    def __init__(self, output_size):
        self.output_size = tuple(map(int, output_size))

    def __call__(self, sample):
        h, w = sample['input'].shape[2:4]
        new_h, new_w = self.output_size
        if h < new_h or w < new_w:
            raise ValueError(f"Input size {h}x{w} is smaller than output size {new_h}x{new_w}")
        sample['input'] = sample['input'][:, :, :new_h, :new_w]
        sample['output'] = sample['output'][:, :new_h, :new_w]
        return sample


def set_FoD500_dataset():
    dataset_train, dataset_validation = FoD500Loader(os.path.join(DATA_ROOT, 'fs_6', ''), n_stack=5)
    del dataset_train
    return dataset_validation


def set_DDFF12_dataset(args):
    image_size = (383, 552)
    data_path = os.path.join(DATA_ROOT, 'my_ddff_trainVal.h5')
    stack_num = 5
    min_disp = 0.02
    max_disp = 0.28

    # Create test set transforms
    if args.preprocess == 'cut':
        test_pad_size = (np.floor((image_size[0] / 32)) * 32, np.floor((image_size[1] / 32)) * 32)
        transform_test = [DDFF12Loader.ToTensor(),
                        CutSamples(test_pad_size),
                        DDFF12Loader.Normalize(mean_input=[0.485, 0.456, 0.406],std_input=[0.229, 0.224, 0.225])]
    elif args.preprocess == 'pad':
        test_pad_size = (np.ceil((image_size[0] / 32)) * 32, np.ceil((image_size[1] / 32)) * 32)
        transform_test = [DDFF12Loader.ToTensor(),
                        DDFF12Loader.PadSamples(test_pad_size),
                        DDFF12Loader.Normalize(mean_input=[0.485, 0.456, 0.406],std_input=[0.229, 0.224, 0.225])]
    elif args.preprocess in ['enlarge', 'shrink']:
        transform_test = [DDFF12Loader.ToTensor(),
                        DDFF12Loader.Normalize(mean_input=[0.485, 0.456, 0.406],std_input=[0.229, 0.224, 0.225])]
    else:
        raise ValueError('DDFF12_process is not supported.')
    transform_test = torchvision.transforms.Compose(transform_test)

    test_set = DDFF12Loader(data_path, stack_key="stack_val", disp_key="disp_val", transform=transform_test,
                            n_stack=stack_num,
                            min_disp=min_disp, max_disp=max_disp, b_test=True
                            )
    return test_set
