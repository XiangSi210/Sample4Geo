"""Evaluate a checkpoint on the six GeoRS / UniGeoRS retrieval directions.

Examples::

    # all six directions, all images (benchmark protocol)
    python eval_geors.py --checkpoint geors/convnext_base.../weights_end.pth \
        --data-folder ./data/GeoRS --model convnext_base.fb_in22k_ft_in1k_384 --gpus 0

    # fast check: one image per scene as query/gallery
    python eval_geors.py --checkpoint weights_end.pth --limit-per-scene 1 --gpus 0

    # one direction only
    python eval_geors.py --checkpoint weights_end.pth --directions satellite->drone
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass

import torch

from sample4geo.dataset.geors import (
    DEFAULT_DIRECTIONS,
    DIRECTIONS,
    get_transforms_val,
    normalize_direction,
)
from sample4geo.evaluate.geors import evaluate_directions
from sample4geo.model import TimmModel


@dataclass
class Configuration:
    model: str = "convnext_base.fb_in22k_ft_in1k_384"
    pretrained: bool = True
    img_size: int = 384
    view_aspect: float = 9.0 / 16.0

    data_folder: str = "./data/GeoRS"
    split: str = "test"

    batch_size: int = 128
    num_workers: int = 0 if os.name == "nt" else 8
    gpu_ids: tuple = (0,)
    normalize_features: bool = True
    verbose: bool = True

    directions: tuple = DEFAULT_DIRECTIONS
    max_images_per_scene: int = 0   # 0 = all images
    score_chunk: int = 256
    ranks: tuple = (1, 5, 10)

    checkpoint_start: str = None
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a Sample4Geo checkpoint on GeoRS.")
    parser.add_argument("--checkpoint", default=None, help="path to weights_*.pth")
    parser.add_argument("--data-folder", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--split", default=None, choices=["test", "train"])
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--gpus", default=None, help='comma separated, e.g. "0"')
    parser.add_argument("--directions", default=None,
                        help="'all' or comma separated subset of: " + ", ".join(DEFAULT_DIRECTIONS))
    parser.add_argument("--limit-per-scene", type=int, default=None,
                        help="cap query/gallery images per scene (0 = all)")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--score-chunk", type=int, default=None)
    parser.add_argument("--output-json", default=None, help="optional path to dump metrics as JSON")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=None)
    return parser.parse_args(argv)


def main():
    args = parse_args()
    config = Configuration()

    if args.data_folder is not None:
        config.data_folder = args.data_folder
    if args.model is not None:
        config.model = args.model
    if args.img_size is not None:
        config.img_size = args.img_size
    if args.split is not None:
        config.split = args.split
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.num_workers is not None:
        config.num_workers = args.num_workers
    if args.score_chunk is not None:
        config.score_chunk = args.score_chunk
    if args.gpus is not None:
        config.gpu_ids = tuple(int(g) for g in args.gpus.split(",") if g.strip() != "")
    if args.limit_per_scene is not None:
        config.max_images_per_scene = args.limit_per_scene
    if args.checkpoint is not None:
        config.checkpoint_start = args.checkpoint
    if args.pretrained is not None:
        config.pretrained = args.pretrained
    elif args.checkpoint is not None:
        # the checkpoint already contains every weight; no ImageNet download needed
        config.pretrained = False

    if args.directions is not None:
        if args.directions.lower() == "all":
            config.directions = DEFAULT_DIRECTIONS
        else:
            try:
                config.directions = tuple(
                    normalize_direction(d) for d in args.directions.split(",") if d.strip())
            except ValueError as error:
                print("ERROR: {}".format(error))
                print("Available:", ", ".join(DIRECTIONS))
                return 1
    unknown = [d for d in config.directions if d not in DIRECTIONS]
    if unknown:
        print("ERROR: unknown direction(s): {}".format(unknown))
        print("Available:", ", ".join(DIRECTIONS))
        return 1

    image_size_sat = (config.img_size, config.img_size)
    view_h = max(32, int(round(config.img_size * config.view_aspect)))
    image_size_view = (view_h, config.img_size)

    print("\nModel: {}".format(config.model))
    model = TimmModel(config.model, pretrained=config.pretrained, img_size=config.img_size)
    data_config = model.get_config()
    mean = data_config["mean"]
    std = data_config["std"]

    if config.checkpoint_start is not None:
        if not os.path.isfile(config.checkpoint_start):
            print("ERROR: checkpoint not found: {}".format(config.checkpoint_start))
            return 1
        print("Checkpoint:", config.checkpoint_start)
        state_dict = torch.load(config.checkpoint_start, map_location="cpu")
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
        try:
            model.load_state_dict(state_dict, strict=True)
        except RuntimeError as error:
            print("ERROR: checkpoint does not match the model: {}".format(error))
            return 1
    else:
        print("WARNING: no --checkpoint given; evaluating the raw (ImageNet) backbone.")

    if torch.cuda.device_count() > 1 and len(config.gpu_ids) > 1:
        model = torch.nn.DataParallel(model, device_ids=config.gpu_ids)
    model = model.to(config.device)

    sat_transforms_val, view_transforms_val = get_transforms_val(
        image_size_sat, image_size_view, mean=mean, std=std)

    print("Image Size Satellite:", image_size_sat)
    print("Image Size Drone/Street:", image_size_view)
    print("Checkpoint: {}\n".format(config.checkpoint_start))

    results = evaluate_directions(
        config=config,
        model=model,
        data_folder=config.data_folder,
        split=config.split,
        directions=config.directions,
        sat_transforms=sat_transforms_val,
        view_transforms=view_transforms_val,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        max_images_per_scene=(config.max_images_per_scene if config.max_images_per_scene > 0 else None),
        ranks=config.ranks,
        chunk_size=config.score_chunk,
    )

    # summary table
    print("\n" + "=" * 78)
    header = "{:<22} {:>7} {:>8} {:>8} {:>8} {:>8}".format(
        "direction", "R@1", "R@5", "R@10", "AP", "Q/G")
    print(header)
    print("-" * 78)
    for name, metrics in results.items():
        print("{:<22} {:>7.2f} {:>8.2f} {:>8.2f} {:>8.2f} {:>8}".format(
            name, metrics.get("recall@1", 0.0), metrics.get("recall@5", 0.0),
            metrics.get("recall@10", 0.0), metrics["ap"],
            "{}/{}".format(metrics["num_queries"], metrics["num_gallery"])))
    print("=" * 78)
    print("Metrics are percentages. A query is correct if any ground-truth "
          "gallery image of the same scene is retrieved.")

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)) or ".", exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print("Wrote: {}".format(args.output_json))

    return 0


if __name__ == "__main__":
    sys.exit(main())
