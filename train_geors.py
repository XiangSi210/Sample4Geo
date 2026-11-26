"""Train Sample4Geo on GeoRS / UniGeoRS (satellite + drone + street).

The DataLoader/loss/optimizer pipeline is identical to the original
``train_university.py``; only the datasets and the multi-positive evaluation are
GeoRS specific.  Training is satellite-anchored: one satellite image per scene is
the query and every drone/street image of that scene is a reference image.

Quick smoke test (single GPU, small model)::

    python train_geors.py --data-folder ./data/GeoRS --model resnet18 \
        --img-size 224 --batch-size 32 --epochs 2 --gpus 0 \
        --pairs-per-scene 2 --eval-every 1 --num-workers 4 --output ./geors_smoke

Full run (4 GPUs, ConvNeXt-B)::

    python train_geors.py --data-folder ./data/GeoRS --model convnext_base.fb_in22k_ft_in1k_384 \
        --img-size 384 --batch-size 128 --epochs 20 --gpus 0,1,2,3 \
        --train-views drone,street --pairs-per-scene 8 --eval-every 4
"""

import argparse
import os
import pickle
import shutil
import sys
import time
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader
from transformers import (
    get_constant_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
    get_polynomial_decay_schedule_with_warmup,
)

from sample4geo.dataset.geors import (
    DEFAULT_DIRECTIONS,
    GeoRSDatasetTrain,
    get_transforms_train,
    get_transforms_val,
    normalize_direction,
)
from sample4geo.evaluate.geors import build_scene_similarity, evaluate_directions
from sample4geo.loss import InfoNCE
from sample4geo.model import TimmModel
from sample4geo.trainer import train
from sample4geo.utils import Logger, setup_system


def build_grad_scaler(init_scale=2.0 ** 10):
    """Use torch.amp (PyTorch >= 2.4) and fall back to the legacy torch.cuda.amp API."""
    amp = getattr(torch, "amp", None)
    if amp is not None and hasattr(amp, "GradScaler"):
        try:
            return amp.GradScaler(device="cuda", init_scale=init_scale)
        except TypeError:
            pass
    from torch.cuda.amp import GradScaler
    return GradScaler(init_scale=init_scale)


@dataclass
class Configuration:

    # Model
    model: str = "convnext_base.fb_in22k_ft_in1k_384"
    pretrained: bool = True

    # Override model image size (satellite is square, drone/street keep 16:9)
    img_size: int = 384
    view_aspect: float = 9.0 / 16.0

    # Training
    mixed_precision: bool = True
    seed: int = 1
    epochs: int = 20
    batch_size: int = 128         # unique scenes per batch
    verbose: bool = True
    gpu_ids: tuple = (0, 1, 2, 3)

    # Hard negative sampling
    custom_sampling: bool = True
    sim_sample: bool = True       # visual scene similarity (recommended)
    gps_sample: bool = False      # VIRTUAL GeoRS coordinates - off by default
    neighbour_select: int = 64
    neighbour_range: int = 128
    pairs_per_scene: int = 8      # gallery images used per scene per epoch
    gps_dict_path: str = "./data/GeoRS/gps_dict.pkl"

    # Eval
    batch_size_eval: int = 128
    eval_every_n_epoch: int = 4
    eval_directions: tuple = DEFAULT_DIRECTIONS
    eval_max_images_per_scene: int = 1   # 1 = fast scene-level proxy, 0 = all images
    eval_score_chunk: int = 256
    normalize_features: bool = True

    # Optimizer
    clip_grad: float = 100.
    decay_exclue_bias: bool = False
    grad_checkpointing: bool = False

    # Loss
    label_smoothing: float = 0.1

    # Learning rate
    lr: float = 0.001
    scheduler: str = "cosine"
    warmup_epochs: int = 1
    lr_end: float = 0.0001

    # Dataset
    data_folder: str = "./data/GeoRS"
    train_gallery_views: tuple = ("drone", "street")
    prob_flip: float = 0.5

    # Output
    model_path: str = "./geors"
    checkpoint_start: str = None
    zero_shot: bool = False

    # Runtime
    num_workers: int = 0 if os.name == "nt" else 8
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    cudnn_benchmark: bool = True
    cudnn_deterministic: bool = False


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train Sample4Geo on GeoRS.")
    parser.add_argument("--data-folder", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--batch-size-eval", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--gpus", default=None, help='comma separated, e.g. "0" or "0,1,2,3"')
    parser.add_argument("--output", default=None, help="directory for checkpoints/logs")
    parser.add_argument("--train-views", default=None,
                        help="gallery views used for training, e.g. 'drone', 'street' or 'drone,street'")
    parser.add_argument("--pairs-per-scene", type=int, default=None)
    parser.add_argument("--neighbour-select", type=int, default=None)
    parser.add_argument("--neighbour-range", type=int, default=None)
    parser.add_argument("--prob-flip", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--scheduler", default=None, choices=["cosine", "polynomial", "constant"])
    parser.add_argument("--warmup-epochs", type=float, default=None)
    parser.add_argument("--label-smoothing", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-directions", default=None,
                        help="'all' or comma separated subset of: " + ", ".join(DEFAULT_DIRECTIONS))
    parser.add_argument("--eval-max-per-scene", type=int, default=None,
                        help="images per scene used for periodic eval (0 = all images)")
    parser.add_argument("--sim-sample", action=argparse.BooleanOptionalAction, default=None,
                        help="enable/disable visual similarity hard-negative sampling")
    parser.add_argument("--gps-sample", action="store_true", default=None,
                        help="enable VIRTUAL-coordinate based sampling (not recommended)")
    parser.add_argument("--gps-dict", default=None, help="path to gps_dict.pkl")
    parser.add_argument("--custom-sampling", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=None,
                        help="load ImageNet weights from timm (needs internet on first run)")
    parser.add_argument("--checkpoint-start", default=None)
    parser.add_argument("--zero-shot", action="store_true", default=None)
    parser.add_argument("--grad-checkpointing", action="store_true", default=None)
    return parser.parse_args(argv)


def apply_args(config, args):
    if args.data_folder is not None:
        config.data_folder = args.data_folder
    if args.model is not None:
        config.model = args.model
    if args.img_size is not None:
        config.img_size = args.img_size
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.batch_size_eval is not None:
        config.batch_size_eval = args.batch_size_eval
    if args.lr is not None:
        config.lr = args.lr
    if args.gpus is not None:
        config.gpu_ids = tuple(int(g) for g in args.gpus.split(",") if g.strip() != "")
    if args.output is not None:
        config.model_path = args.output
    if args.train_views is not None:
        config.train_gallery_views = tuple(v.strip() for v in args.train_views.split(",") if v.strip())
    if args.pairs_per_scene is not None:
        config.pairs_per_scene = args.pairs_per_scene
    if args.neighbour_select is not None:
        config.neighbour_select = args.neighbour_select
    if args.neighbour_range is not None:
        config.neighbour_range = args.neighbour_range
    if args.prob_flip is not None:
        config.prob_flip = args.prob_flip
    if args.seed is not None:
        config.seed = args.seed
    if args.scheduler is not None:
        config.scheduler = args.scheduler
    if args.warmup_epochs is not None:
        config.warmup_epochs = args.warmup_epochs
    if args.label_smoothing is not None:
        config.label_smoothing = args.label_smoothing
    if args.num_workers is not None:
        config.num_workers = args.num_workers
    if args.eval_every is not None:
        config.eval_every_n_epoch = args.eval_every
    if args.eval_directions is not None:
        if args.eval_directions.lower() == "all":
            config.eval_directions = DEFAULT_DIRECTIONS
        else:
            config.eval_directions = tuple(
                normalize_direction(d) for d in args.eval_directions.split(",") if d.strip())
    if args.eval_max_per_scene is not None:
        config.eval_max_images_per_scene = args.eval_max_per_scene
    if args.sim_sample is not None:
        config.sim_sample = args.sim_sample
    if args.gps_sample:
        config.gps_sample = True
        # An explicit --gps-sample must not be silently overridden by the default
        # sim_sample=True; only an explicit --sim-sample keeps both enabled.
        if args.sim_sample is None:
            config.sim_sample = False
    if args.gps_dict is not None:
        config.gps_dict_path = args.gps_dict
    if args.custom_sampling is not None:
        config.custom_sampling = args.custom_sampling
    if args.pretrained is not None:
        config.pretrained = args.pretrained
    if args.checkpoint_start is not None:
        config.checkpoint_start = args.checkpoint_start
    if args.zero_shot:
        config.zero_shot = True
    if args.grad_checkpointing:
        config.grad_checkpointing = True
    return config


def main():
    config = apply_args(Configuration(), parse_args())

    if config.gps_sample:
        print("\n*** WARNING: GPS sampling on GeoRS uses VIRTUAL synthetic coordinates. ***")
        print("Nearest neighbours are grid neighbours, not verified physical adjacency.\n")

    image_size_sat = (config.img_size, config.img_size)
    view_h = max(32, int(round(config.img_size * config.view_aspect)))
    image_size_view = (view_h, config.img_size)

    model_path = "{}/{}/{}".format(config.model_path, config.model, time.strftime("%H%M%S"))
    os.makedirs(model_path, exist_ok=True)
    shutil.copyfile(os.path.abspath(__file__), os.path.join(model_path, "train.py"))

    sys.stdout = Logger(os.path.join(model_path, "log.txt"))

    setup_system(seed=config.seed,
                 cudnn_benchmark=config.cudnn_benchmark,
                 cudnn_deterministic=config.cudnn_deterministic)

    print("\nConfig:")
    for key, value in vars(config).items():
        print("  {:<28} {}".format(key, value))
    print("\nModel: {}".format(config.model))

    # ------------------------------------------------------------------ model
    model = TimmModel(config.model, pretrained=config.pretrained, img_size=config.img_size)
    data_config = model.get_config()
    print(data_config)
    mean = data_config["mean"]
    std = data_config["std"]

    if config.grad_checkpointing:
        model.set_grad_checkpointing(True)

    if config.checkpoint_start is not None:
        print("Start from:", config.checkpoint_start)
        state_dict = torch.load(config.checkpoint_start, map_location="cpu")
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict, strict=False)

    print("GPUs available:", torch.cuda.device_count())
    if torch.cuda.device_count() > 1 and len(config.gpu_ids) > 1:
        model = torch.nn.DataParallel(model, device_ids=config.gpu_ids)

    model = model.to(config.device)

    print("\nImage Size Satellite:", image_size_sat)
    print("Image Size Drone/Street:", image_size_view)
    print("Mean: {}".format(mean))
    print("Std:  {}\n".format(std))

    # ------------------------------------------------------------------ data
    sat_transforms_train, view_transforms_train = get_transforms_train(
        image_size_sat, image_size_view, mean=mean, std=std)
    sat_transforms_val, view_transforms_val = get_transforms_val(
        image_size_sat, image_size_view, mean=mean, std=std)

    train_dataset = GeoRSDatasetTrain(
        data_folder=config.data_folder,
        query_view="satellite",
        gallery_views=config.train_gallery_views,
        transforms_query=sat_transforms_train,
        transforms_gallery=view_transforms_train,
        prob_flip=config.prob_flip,
        pairs_per_scene=config.pairs_per_scene,
        shuffle_batch_size=config.batch_size,
    )

    if config.batch_size > len(train_dataset.ids):
        print("WARNING: batch_size ({}) exceeds the number of training scenes ({}); "
              "clamping it to {} (batches must contain unique scenes).".format(
                  config.batch_size, len(train_dataset.ids), len(train_dataset.ids)))
        config.batch_size = len(train_dataset.ids)
        train_dataset.shuffle_batch_size = config.batch_size

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=not config.custom_sampling,
        pin_memory=True,
        drop_last=True,
        persistent_workers=config.num_workers > 0,
    )

    # ------------------------------------------------------------------ sampling
    # NOTE: this has to run before the scheduler is created.  shuffle() replaces
    # the full pair list with one sampled epoch (pairs_per_scene gallery images
    # per scene), so len(train_dataloader) is only correct afterwards.
    sim_dict = None

    if config.gps_sample and config.sim_sample:
        print("\nWARNING: both GPS and visual similarity sampling were requested; using GPS.")
        config.sim_sample = False

    if config.gps_sample:
        print("\n{}[{}]{}".format(30 * "-", "GPS Sampling", 30 * "-"))
        if not os.path.isfile(config.gps_dict_path):
            print("ERROR: GPS dictionary not found: {}".format(config.gps_dict_path))
            print("Build it first with:")
            print("  python calc_distance_geors.py --data-folder {} --topk {}".format(
                config.data_folder, config.neighbour_range))
            sys.exit(1)

        with open(config.gps_dict_path, "rb") as f:
            sim_dict = pickle.load(f)
        if not isinstance(sim_dict, dict) or not sim_dict:
            print("ERROR: {} does not contain a scene -> neighbours dictionary.".format(
                config.gps_dict_path))
            sys.exit(1)

        # normalise keys/values to int so they match the dataset scene labels
        sim_dict = {int(scene): [int(n) for n in neighbours]
                    for scene, neighbours in sim_dict.items()}
        print("Loaded GPS dictionary: {} scenes, {} neighbours for the first scene".format(
            len(sim_dict), len(next(iter(sim_dict.values())))))
        print("NOTE: GeoRS coordinates are VIRTUAL grid anchors, not surveyed GPS.")
    elif config.sim_sample:
        print("\n{}[{}]{}".format(30 * "-", "Scene Similarity Sampling", 30 * "-"))
        sim_dict = build_scene_similarity(
            config, model, config.data_folder, sat_transforms_val,
            batch_size=config.batch_size_eval,
            num_workers=config.num_workers,
            neighbour_range=config.neighbour_range,
        )

    if config.custom_sampling:
        train_dataset.shuffle(
            sim_dict,
            neighbour_select=config.neighbour_select,
            neighbour_range=config.neighbour_range,
            pairs_per_scene=config.pairs_per_scene,
        )

    # ------------------------------------------------------------------ loss
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    loss_function = InfoNCE(loss_function=loss_fn, device=config.device)

    if config.mixed_precision and torch.cuda.is_available():
        scaler = build_grad_scaler(init_scale=2. ** 10)
    else:
        scaler = None

    # ------------------------------------------------------------------ optim
    if config.decay_exclue_bias:
        param_optimizer = list(model.named_parameters())
        no_decay = ["bias", "LayerNorm.bias"]
        optimizer_parameters = [
            {"params": [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)],
             "weight_decay": 0.01},
            {"params": [p for n, p in param_optimizer if any(nd in n for nd in no_decay)],
             "weight_decay": 0.0},
        ]
        optimizer = torch.optim.AdamW(optimizer_parameters, lr=config.lr)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)

    # ------------------------------------------------------------------ scheduler
    train_steps = len(train_dataloader) * config.epochs
    warmup_steps = int(len(train_dataloader) * config.warmup_epochs)

    if config.scheduler == "polynomial":
        print("\nScheduler: polynomial - max LR: {} - end LR: {}".format(config.lr, config.lr_end))
        scheduler = get_polynomial_decay_schedule_with_warmup(
            optimizer, num_training_steps=train_steps, lr_end=config.lr_end,
            power=1.5, num_warmup_steps=warmup_steps)
    elif config.scheduler == "cosine":
        print("\nScheduler: cosine - max LR: {}".format(config.lr))
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_training_steps=train_steps, num_warmup_steps=warmup_steps)
    elif config.scheduler == "constant":
        print("\nScheduler: constant - max LR: {}".format(config.lr))
        scheduler = get_constant_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps)
    else:
        scheduler = None

    print("Warmup Epochs: {} - Warmup Steps: {}".format(str(config.warmup_epochs).ljust(2), warmup_steps))
    print("Train Epochs:  {} - Train Steps:  {}".format(config.epochs, train_steps))

    eval_max = config.eval_max_images_per_scene if config.eval_max_images_per_scene and config.eval_max_images_per_scene > 0 else None
    eval_kwargs = dict(
        data_folder=config.data_folder,
        split="test",
        directions=config.eval_directions,
        sat_transforms=sat_transforms_val,
        view_transforms=view_transforms_val,
        batch_size=config.batch_size_eval,
        num_workers=config.num_workers,
        max_images_per_scene=eval_max,
        ranks=(1, 5, 10),
        chunk_size=config.eval_score_chunk,
    )

    # ------------------------------------------------------------------ zero shot
    if config.zero_shot:
        print("\n{}[{}]{}".format(30 * "-", "Zero Shot", 30 * "-"))
        evaluate_directions(config=config, model=model, **eval_kwargs)

    # ------------------------------------------------------------------ train
    best_score = 0.0
    for epoch in range(1, config.epochs + 1):
        print("\n{}[Epoch: {}]{}".format(30 * "-", epoch, 30 * "-"))

        train_loss = train(config, model, dataloader=train_dataloader,
                           loss_function=loss_function, optimizer=optimizer,
                           scheduler=scheduler, scaler=scaler)

        print("Epoch: {}, Train Loss = {:.3f}, Lr = {:.6f}".format(
            epoch, train_loss, optimizer.param_groups[0]["lr"]))

        if (config.eval_every_n_epoch > 0 and epoch % config.eval_every_n_epoch == 0) or epoch == config.epochs:
            print("\n{}[{}]{}".format(30 * "-", "Evaluate", 30 * "-"))
            results = evaluate_directions(config=config, model=model, **eval_kwargs)

            score = sum(m["ap"] for m in results.values()) / max(1, len(results))
            print("Mean AP over {} directions: {:.2f}".format(len(results), score))

            if score > best_score:
                best_score = score
                state = model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict()
                torch.save(state, "{}/weights_e{}_{:.2f}.pth".format(model_path, epoch, score))
                print("Saved best checkpoint (mean AP {:.2f})".format(score))

        state = model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict()
        torch.save(state, "{}/last.pth".format(model_path))

        if config.custom_sampling:
            train_dataset.shuffle(
                sim_dict,
                neighbour_select=config.neighbour_select,
                neighbour_range=config.neighbour_range,
                pairs_per_scene=config.pairs_per_scene,
            )

    state = model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict()
    torch.save(state, "{}/weights_end.pth".format(model_path))
    print("\nTraining finished. Best mean AP: {:.2f}".format(best_score))
    print("Checkpoints: {}".format(model_path))


if __name__ == "__main__":
    main()
