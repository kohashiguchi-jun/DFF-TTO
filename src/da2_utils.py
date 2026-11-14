import torch
import torch.nn.functional as F
from thirdparty.DepthAnythingV2.depth_anything_v2.dpt import DepthAnythingV2


def load_model():
    model_da2 = DepthAnythingV2(encoder='vitl', features=256, out_channels=[256, 512, 1024, 1024])
    return model_da2


def load_params(model_da2, da2_weight_path):
    model_da2.load_state_dict(torch.load(da2_weight_path, map_location='cpu'))


def infer_image(model, raw_image, input_size=518):
    # Same as DepthAnythingV2.infer_image, but without @torch.no_grad() and returning a tensor
    # on the GPU, so that the prediction can be back-propagated during test-time optimization.
    image, (h, w) = model.image2tensor(raw_image, input_size)
    depth = model.forward(image)
    depth = F.interpolate(depth[:, None], (h, w), mode='bilinear', align_corners=True)[0, 0]
    return depth
