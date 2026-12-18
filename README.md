<div align="center">
<h1>ASAP-3R: Towards Training-Free Extreme Sparsity in Geometric Foundation Models</h1>

<a href="https://asap3r.github.io/"><img src="https://img.shields.io/badge/Project_Page-green" alt="Project Page"></a>
<a href="https://arxiv.org/abs/2612.14391"><img src="https://img.shields.io/badge/arXiv-2612.14391-b31b1b" alt="arXiv"></a>

<a href="https://ry-lu.github.io">Ryan Lu</a><sup>1</sup>, <a href="https://infinity1096.github.io">Yuchen Zhang</a><sup>2</sup>, <a href="https://jedyang.com">Jianing Yang</a><sup>1</sup>, <a href="https://ri.cmu.edu/ri-faculty/wenshan-wang">Wenshan Wang</a><sup>2</sup>, <a href="https://web.eecs.umich.edu/~chaijy/">Joyce Chai</a><sup>1</sup>, <a href="https://theairlab.org/team/sebastian/">Sebastian Scherer</a><sup>2</sup>

<sup>1</sup>University of Michigan &nbsp; <sup>2</sup>Carnegie Mellon University

</div>

<p align="center">
  <img src="assets/teaser.webp" alt="Pose accuracy against speedup for VGGT-Omega, and our reconstruction of Courthouse with DA3 latency at 512 views" width="100%">
</p>

**TL;DR:** ASAP-3R is a training-free sparse attention that targets each query's top keys, setting a new Pareto front
of speed and accuracy for 3D reconstruction.

**Update:** the improved ASAP-3R kernel is now included. `da3.install(model)` and `omega.install(model)` use it at a
1% key budget, and `method="original"` runs the ASAP-3R of the paper, e.g.
`da3.install(model, 0.10, method="original")`.
It is meant for long sequences, so for short inputs with few tokens consider a larger budget.

**Also seen in [LoopMap](https://github.com/facebookresearch/loopmap), which now uses improved ASAP-3R for >10× faster inference by default!**

## Install

```bash
git clone https://github.com/ry-lu/asap3r
git clone https://github.com/facebookresearch/vggt-omega
git clone https://github.com/ByteDance-Seed/Depth-Anything-3
pip install "./asap3r[da3,omega,test]"
pip install --no-deps -e ./vggt-omega -e ./Depth-Anything-3
```

Tested with Python 3.12, torch 2.8.0 and triton 3.4.0 on H200 GPUs.
DA3-GIANT downloads from Hugging Face on first use, and `vggt_omega_1b_512.pt` comes as the
[VGGT-Omega](https://github.com/facebookresearch/vggt-omega) README describes.

## Usage

`install(model, budget, method)` replaces the global attention of a loaded model in place.
The model then runs as before.

```python
from asap3r import da3, omega

da3.install(da3_model, 0.10, method="original")  # a DepthAnything3 model (DA3-GIANT)
omega.install(omega_model, 0.10, method="original")  # a VGGTOmega model
```

`asap3r/attention_pytorch.py` is a PyTorch version producing the same attention output for readability.

**Quick start with DA3.** Reconstruct a folder of images densely and with ASAP-3R, and compare time and depth:

```python
import glob
import time

import torch
from depth_anything_3.api import DepthAnything3

from asap3r import da3

image_paths = sorted(glob.glob("/path/to/images/*.png"))
model = DepthAnything3.from_pretrained("depth-anything/DA3-GIANT").to("cuda").eval()


def reconstruct():
    """Depth and cameras of all views, and the seconds the second of two calls took (the first compiles kernels)."""
    model.inference(image_paths, ref_view_strategy="first")
    torch.cuda.synchronize()
    start = time.perf_counter()
    prediction = model.inference(image_paths, ref_view_strategy="first")
    torch.cuda.synchronize()
    return prediction, time.perf_counter() - start


dense, dense_seconds = reconstruct()
da3.install(model, 0.10, method="original")  # 10% key budget
sparse, sparse_seconds = reconstruct()
print(f"{len(image_paths)} views: dense {dense_seconds:.2f} s, ASAP-3R {sparse_seconds:.2f} s")
print(f"depth {sparse.depth.shape}, mean relative change {abs(sparse.depth / dense.depth - 1).mean():.4f}")
```

**Quick start with VGGT-Omega:**

```python
import glob
import time

import torch
from vggt_omega.models import VGGTOmega
from vggt_omega.utils.load_fn import load_and_preprocess_images

from asap3r import omega

image_paths = sorted(glob.glob("/path/to/images/*.png"))
model = VGGTOmega().to("cuda").eval()
model.load_state_dict(torch.load("/path/to/vggt_omega_1b_512.pt", map_location="cpu"))
images = load_and_preprocess_images(image_paths).to("cuda")


def reconstruct():
    """Predictions of all views, and the seconds the second of two calls took (the first compiles kernels)."""
    with torch.no_grad():
        model(images)
        torch.cuda.synchronize()
        start = time.perf_counter()
        predictions = model(images)
        torch.cuda.synchronize()
    return predictions, time.perf_counter() - start


dense, dense_seconds = reconstruct()
omega.install(model, 0.10, method="original")  # 10% key budget
sparse, sparse_seconds = reconstruct()
print(f"{len(image_paths)} views: dense {dense_seconds:.2f} s, ASAP-3R {sparse_seconds:.2f} s")
print(f"depth {tuple(sparse['depth'].shape)}, mean relative change "
      f"{(sparse['depth'] / dense['depth'] - 1).abs().mean().item():.4f}")
```

## Evaluation on DA3-Bench

The script follows the DA3-Bench protocol of [SAF3R](https://github.com/jndeng/SAF3R) on 7-Scenes, ETH3D, ScanNet++,
HiRoom and DTU-64, and runs DA3 from the copy that SAF3R ships.
Set it up with

```bash
git clone https://github.com/jndeng/SAF3R
pip install "./asap3r[eval]"
```

and place DA3-Bench in `SAF3R/workspace/benchmark_dataset` as the SAF3R README describes.

```bash
# DA3, dense and at a 10% budget
python eval/da3bench.py --model da3 --checkpoint /path/to/da3_cache --saf3r /path/to/SAF3R
python eval/da3bench.py --model da3 --checkpoint /path/to/da3_cache --saf3r /path/to/SAF3R --budget 0.10

# VGGT-Omega at a 5% budget, on HiRoom only
python eval/da3bench.py --model omega \
    --checkpoint /path/to/vggt_omega_1b_512.pt --saf3r /path/to/SAF3R --budget 0.05 --datasets hiroom
```

`--checkpoint` is the Hugging Face cache directory of `depth-anything/DA3-GIANT` for DA3, and the checkpoint file for
VGGT-Omega.

## Tests

```bash
python -m pytest tests  # needs a CUDA GPU
```

## Acknowledgments

ASAP-3R accelerates [VGGT-Ω](https://github.com/facebookresearch/vggt-omega) and
[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), and evaluates on DA3-Bench with the evaluation
code of [SAF3R](https://github.com/jndeng/SAF3R). We thank their authors for releasing their code and models.

## Citation

```bibtex
@article{lu2026asap3r,
  title   = {ASAP-3R: Towards Training-Free Extreme Sparsity in Geometric Foundation Models},
  author  = {Lu, Ryan and Zhang, Yuchen and Yang, Jianing and Wang, Wenshan and Chai, Joyce and Scherer, Sebastian},
  journal = {arXiv preprint arXiv:2612.14391},
  year    = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE). DA3 and VGGT-Omega keep their own licenses.
