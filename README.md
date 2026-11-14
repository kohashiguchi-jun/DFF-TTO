# Depth From Focus via Test-Time Optimization of Monocular Depth Estimation Models

Official implementation of the paper

> **Depth From Focus via Test-Time Optimization of Monocular Depth Estimation Models**<br>
> Jun Kohashiguchi, Yuki Fujimura, Kazuya Kitano, Takuya Funatomi, Yasuhiro Mukaigawa<br>
> *IEEE Access*, vol. 14, pp. 59828–59838, 2026.<br>
> [[Paper (DOI: 10.1109/ACCESS.2026.3683242)]](https://doi.org/10.1109/ACCESS.2026.3683242)

<p align="center"><img src="figure/teaser.gif" width="800"></p>

Given a focal stack, an existing depth-from-focus (DFF) model estimates a metric depth map. Using it as a reference,
the parameters of a pretrained monocular depth estimation (MDE) model are optimized per scene at test time.

This repository provides the implementation with [DFV](https://github.com/fuy34/DFV) as the DFF model and
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (ViT-L) as the MDE model,
evaluated on FoD500 (DefocusNet) and DDFF-12.
The results correspond to "Ours (DFV+DA)" in Tables 6 and 7 of the paper
(on DDFF-12, this is also "Ours" in Table 3).

## Setup

### 1. Environment

The code was tested with Python 3.11 on Linux with an NVIDIA GPU.

```bash
# install PyTorch for your CUDA version first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

### 2. Third-party code

Clone DFV and Depth Anything V2 under `src/thirdparty/` and check out the commits this code was tested with.
The upstream code is used as-is (no modification is needed).

```bash
mkdir -p src/thirdparty

git clone https://github.com/fuy34/DFV.git src/thirdparty/DFV
git -C src/thirdparty/DFV checkout 5a42ad1baaf1c0b1c1c19bc772b4b3ed8b368a89

git clone https://github.com/DepthAnything/Depth-Anything-V2.git src/thirdparty/DepthAnythingV2
git -C src/thirdparty/DepthAnythingV2 checkout a561b849ebae10a6f5ef49e26c83cbbcd36c71bf
```

### 3. Pretrained weights

- **DFV**: download the [Ours-DFV checkpoint](https://drive.google.com/file/d/1kKJlZybv4Kbpn7Xa2f2K25VErOQyind8/view?usp=sharing)
  (trained on FoD500 and DDFF-12, linked from the DFV README) and save it as
  `src/thirdparty/DFV/pretrained_checkpoint/DFF-DFV.tar`.
- **Depth Anything V2 (ViT-L)**: download
  [`depth_anything_v2_vitl.pth`](https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth?download=true)
  and save it as `src/thirdparty/DepthAnythingV2/checkpoints/depth_anything_v2_vitl.pth`.
  Note that **the ViT-L weights are released under CC-BY-NC-4.0 (non-commercial use only)**; see [License](#license).

Other locations can be given with `--dff_weight_path` and `--model_weight_path` of `src/run_experiment.py`.

### 4. Datasets

This repository uses FoD500 and DDFF-12 in the same format as DFV.
Download and prepare them by following the *Data Preparation* section of the
[DFV README](https://github.com/fuy34/DFV#data-preparation), and place them as follows:

```text
data/
├── fs_6/                    # FoD500 raw data (no pre-processing needed)
│   ├── 000000Dpt.exr
│   ├── 000000_00All.tif
│   └── ...
└── my_ddff_trainVal.h5      # DDFF-12 train/validation split in the DFV format
```

For DDFF-12, either use the pre-processed `.h5` file provided by DFV, or generate it from the official DDFF-12
*Lightfield* and *Depth* data with the scripts in `src/thirdparty/DFV/data_preprocess/`.
Following DFV, the 200 samples of the validation split (`stack_val`) are used for evaluation.
For FoD500, the 100 test samples (`000400`–`000499`) are used.

The expected directory structure is:

```text
DFF-TTO/
├── data/
├── run_experiment.sh
├── run_evaluation.sh
└── src/
    ├── run_experiment.py
    ├── run_evaluation.py
    ├── ...
    └── thirdparty/
        ├── DFV/
        │   └── pretrained_checkpoint/DFF-DFV.tar
        └── DepthAnythingV2/
            └── checkpoints/depth_anything_v2_vitl.pth
```

## Usage

Run the commands from the repository root.

### Test-time optimization

```bash
bash run_experiment.sh
```

This runs the test-time optimization on all FoD500 test samples and all DDFF-12 validation samples with the
settings used in the paper (Adam, learning rate 1e-7, 100 iterations per scene, Charbonnier loss, only the encoder of
Depth Anything V2 is optimized).
The results are written to `result/<dataset>_<N>samples_<run id>/`, e.g.
`result/FoD500_0100samples_01/` and `result/DDFF-12_0200samples_01/`:

- `images/disp_dff/`: DFV output
- `images/disp_single_before/`: Depth Anything V2 output aligned to the DFV output (scale and shift only)
- `images/disp_single_optimized/`: output after test-time optimization (**ours**)
- `images/disp_gt/`, `images/all_in_focus/`, `images/mask/`, ...: ground truth, all-in-focus image, confidence mask, ...
- `log/`: logs of each GPU process

Depth maps are saved as disparity (`.npy`). Samples are split across GPUs with `--gpus`
(e.g. change `--gpus 0` in `run_experiment.sh` to `--gpus 0 1 2 3`).

### Evaluation

```bash
bash run_evaluation.sh
```

The metrics (MSE, RMS, log RMS, AbsRel, SqRel, δ, δ², δ³, Bumpiness) are written to
`metrics_ignore_out_of_focus.txt` (averages) and `metrics_<disp name>.txt` (per sample) in each result directory.
Metrics are computed in depth for FoD500 and in disparity for DDFF-12.
Add `--save_error_map` to also save error-map figures.

## Citation

```bibtex
@article{kohashiguchi2026dfftto,
  author  = {Kohashiguchi, Jun and Fujimura, Yuki and Kitano, Kazuya and Funatomi, Takuya and Mukaigawa, Yasuhiro},
  title   = {Depth From Focus via Test-Time Optimization of Monocular Depth Estimation Models},
  journal = {IEEE Access},
  volume  = {14},
  pages   = {59828--59838},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3683242}
}
```

## License

**This repository**: the code in this repository is released under the [MIT License](LICENSE).

The MIT License applies only to the code in this repository. This repository does not include any third-party code,
model weights or datasets; they are downloaded separately and are subject to their own licenses:

- **[DFV](https://github.com/fuy34/DFV)**: MIT and GPLv3 (see its [LICENSE](https://github.com/fuy34/DFV/blob/main/LICENSE)).
- **[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)** (MDE model, imported from
  `src/thirdparty/DepthAnythingV2`): the code is under the Apache License 2.0.
  The **Depth-Anything-V2-Large (ViT-L) weights used in this work are under CC-BY-NC-4.0**, so running this method
  with the settings of the paper is restricted to **non-commercial use**.
- **Datasets** ([FoD500 / DefocusNet](https://github.com/dvl-tum/defocus-net),
  [DDFF-12](https://hazirbas.com/datasets/ddff12scene/)): follow the terms of each original distributor.

## Acknowledgements

This implementation uses [DFV](https://github.com/fuy34/DFV) and
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2). We thank the authors for releasing their code
and models.
