"""Evaluate DA3 or VGGT-Omega on DA3-Bench with the SAF3R protocol, dense or with ASAP-3R."""
import argparse
import os
import sys

import numpy as np
import torch
from addict import Dict
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the asap3r package
from asap3r import da3, omega  # noqa: E402

DATASETS = ["7scenes", "eth3d", "scannetpp", "hiroom", "dtu64"]
DA3_RESOLUTION = 504  # long side of the DA3 inputs, as in the DA3-Bench protocol
DEPTH_DECIMALS, CONFIDENCE_DECIMALS = 8, 2  # rounding of the DA3 npz export that the protocol evaluates


def build_da3(checkpoint):
    """Dense DA3-GIANT."""
    from saf3r.models.official_da3.api import DepthAnything3
    return DepthAnything3.from_pretrained("depth-anything/DA3-GIANT", cache_dir=checkpoint).to("cuda").eval()


def build_omega(checkpoint):
    """Dense VGGT-Omega."""
    from vggt_omega.models.vggt_omega import VGGTOmega
    model = VGGTOmega().eval()
    state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state.get("model", state), strict=False)
    return model.to("cuda")


def infer_da3(model, image_files):
    """DA3 predictions of one scene in the protocol format."""
    images_cpu, _, _ = model._preprocess_inputs(image_files, process_res=DA3_RESOLUTION,
                                                process_res_method="upper_bound_resize")
    images, _, _ = model._prepare_model_inputs(images_cpu, None, None)
    output = model._run_model_forward(images, None, None, export_feat_layers=[], ref_view_strategy="first")
    prediction = model._convert_to_prediction(output)
    prediction = model._add_processed_images(prediction, images_cpu)
    return Dict({
        "processed_images": prediction.processed_images.astype(np.float32) / 255.0,
        "depth": np.round(prediction.depth, DEPTH_DECIMALS),
        "conf": np.round(prediction.conf, CONFIDENCE_DECIMALS),
        "extrinsics": prediction.extrinsics,
        "intrinsics": prediction.intrinsics,
    })


def infer_omega(model, image_files):
    """VGGT-Omega predictions of one scene in the protocol format."""
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera
    images = load_and_preprocess_images(list(image_files)).to("cuda")
    with torch.no_grad():
        prediction = model(images)
    extrinsics, intrinsics = encoding_to_camera(prediction["pose_enc"], images.shape[-2:], build_intrinsics=True)
    return Dict({
        "processed_images": images.float().cpu().numpy().transpose(0, 2, 3, 1),
        "depth": np.round(prediction["depth"][0].squeeze(-1).float().cpu().numpy(), DEPTH_DECIMALS),
        "conf": np.round(prediction["depth_conf"][0].float().cpu().numpy(), CONFIDENCE_DECIMALS),
        "extrinsics": extrinsics[0].float().cpu().numpy(),
        "intrinsics": intrinsics[0].float().cpu().numpy(),
    })


MODELS = {"da3": (build_da3, infer_da3, da3.install), "omega": (build_omega, infer_omega, omega.install)}


def parse_args():
    """Command line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--checkpoint", required=True, help="DA3: Hugging Face cache dir, VGGT-Omega: checkpoint file")
    parser.add_argument("--saf3r", required=True, help="SAF3R repo root with DA3-Bench in workspace/benchmark_dataset")
    parser.add_argument("--budget", type=float, default=None, help="key budget, e.g. 0.10 (dense if not given)")
    parser.add_argument("--method", choices=["original", "improved"], default="original",
                        help="original: the ASAP-3R of the paper, improved: improved ASAP-3R")
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    return parser.parse_args()


def main():
    """Evaluate each dataset and print its metrics."""
    args = parse_args()
    saf3r_root = os.path.abspath(args.saf3r)
    # SAF3R resolves the dataset paths relative to its repo root.
    os.chdir(saf3r_root)
    sys.path[1:1] = [saf3r_root, os.path.join(saf3r_root, "evaluation")]
    from evaluate_da3bench import evaluate, load_scene_data, print_dataset_summary, print_metrics
    from benchmarks.da3.bench.registries import MV_REGISTRY

    protocol = OmegaConf.load(os.path.join(saf3r_root, "configs/evaluation/default_datasets.yaml"))
    build, infer, install = MODELS[args.model]
    model = build(args.checkpoint)
    if args.budget is not None:
        install(model, args.budget, method=args.method)
    print(f"model {args.model}, method {args.method}, budget {args.budget or 'dense'}", flush=True)

    for dataset_name in args.datasets:
        dataset_config = protocol.datasets[dataset_name]
        dataset = MV_REGISTRY.get(dataset_name)()
        scenes = dataset_config.scenes or dataset.SCENES
        metrics = Dict()
        for scene in scenes:
            scene_data, ground_truth = load_scene_data(dataset, dataset_name, scene, dataset_config.max_frames,
                                                       dataset_config.sample_mode, seed=protocol.seed)
            prediction = infer(model, scene_data.image_files)
            metrics[scene] = evaluate(dataset, ground_truth, prediction, dataset_config.eval_tasks)
        print_metrics(metrics, scenes, dataset_name)
        print_dataset_summary(metrics, scenes)


if __name__ == "__main__":
    main()
