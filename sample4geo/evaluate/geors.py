"""Retrieval evaluation for GeoRS / UniGeoRS.

The benchmark is a *scene retrieval* task: one scene has exactly one satellite
image but many drone and street images, so a query has several correct gallery
items.  We therefore report the multi-positive protocol used by
University-1652/UniGeoRS: Recall@1/5/10 (a query counts as a hit if any of its
ground-truth gallery images is inside the top-K) and mean Average Precision
(AP) over all ground-truth gallery images.

Scoring is chunked over queries, so the Q x R similarity matrix is never
materialised for the large directions (27k x 27k would need several GB).
"""

import gc
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..dataset.geors import (
    DEFAULT_DIRECTIONS,
    DIRECTIONS,
    GeoRSDatasetEval,
)
from ..trainer import predict


def _make_loader(dataset, batch_size, num_workers):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )


def extract_features(config, model, data_folder, split, role, view, transforms,
                     batch_size=128, num_workers=4, max_images_per_scene=None):
    """Extract L2-normalised features of one view and return (features, labels, dataset)."""
    dataset = GeoRSDatasetEval(
        data_folder,
        split=split,
        view=view,
        role=role,
        transforms=transforms,
        max_images_per_scene=max_images_per_scene,
    )
    loader = _make_loader(dataset, batch_size, num_workers)
    print("  {} {}: {} images".format(role, view, len(dataset)))
    features, labels = predict(config, model, loader)
    return features, labels, dataset


@torch.no_grad()
def score_retrieval(query_features, query_labels, gallery_features, gallery_labels,
                    ranks=(1, 5, 10), chunk_size=256):
    """Multi-positive Recall@K and mAP, vectorised over chunks of queries.

    For every query the full gallery ranking is built once; the K-th hit rule is
    "any ground-truth gallery image ranked in the top K".  AP uses the same
    trapezoidal Re-ID definition as the University-1652 evaluation shipped with
    Sample4Geo (``evaluate/university.py``), so numbers stay comparable to the
    published cross-view benchmarks.
    """
    device = query_features.device
    Q = int(query_features.shape[0])
    R = int(gallery_features.shape[0])
    ranks = tuple(sorted({int(r) for r in ranks if int(r) > 0}))

    rank_positions = torch.arange(1, R + 1, device=device, dtype=torch.float32)

    hits = {k: 0 for k in ranks}
    ap_sum = 0.0
    n_eval = 0
    gt_total = 0

    for start in range(0, Q, chunk_size):
        end = min(start + chunk_size, Q)

        similarity = query_features[start:end] @ gallery_features.T          # B x R
        order = torch.argsort(similarity, dim=1, descending=True)            # B x R
        ordered_labels = gallery_labels[order]                               # B x R
        mask = ordered_labels == query_labels[start:end].unsqueeze(1)        # B x R

        n_gt = mask.sum(dim=1)
        valid = n_gt > 0
        if not bool(valid.any()):
            continue

        cumulative = torch.cumsum(mask.float(), dim=1)
        precision = cumulative / rank_positions.unsqueeze(0)
        # University-1652 trapezoidal AP: average of the precision before and
        # after each hit (old_precision is 1.0 when the hit is at rank 1).
        previous = (cumulative - 1.0) / (rank_positions.unsqueeze(0) - 1.0).clamp(min=1.0)
        previous = torch.where(rank_positions.unsqueeze(0) > 1.0, previous, torch.ones_like(previous))
        ap_rows = (mask.float() * (previous + precision) / 2.0).sum(dim=1) / n_gt.clamp(min=1).float()

        ap_sum += float(ap_rows[valid].sum().item())
        n_eval += int(valid.sum().item())
        gt_total += int(n_gt[valid].sum().item())

        for k in ranks:
            if k <= R:
                hits[k] += int(mask[:, :k].any(dim=1)[valid].sum().item())

    metrics = {"recall@{}".format(k): 100.0 * hits[k] / max(1, n_eval) for k in ranks}
    metrics["ap"] = 100.0 * ap_sum / max(1, n_eval)
    metrics["num_queries"] = Q
    metrics["num_gallery"] = R
    metrics["num_eval_queries"] = n_eval
    metrics["avg_gt"] = gt_total / max(1, n_eval)
    return metrics


def format_metrics(name, metrics, ranks=(1, 5, 10)):
    parts = ["[{}]".format(name),
             "Q={}".format(metrics["num_queries"]),
             "R={}".format(metrics["num_gallery"])]
    for k in ranks:
        key = "recall@{}".format(k)
        if key in metrics:
            parts.append("R@{}: {:.2f}".format(k, metrics[key]))
    parts.append("AP: {:.2f}".format(metrics["ap"]))
    return "  ".join(parts)


def evaluate_directions(config, model, data_folder, split="test",
                        directions=None, sat_transforms=None, view_transforms=None,
                        batch_size=128, num_workers=4, max_images_per_scene=None,
                        ranks=(1, 5, 10), chunk_size=256, verbose=True,
                        cleanup=True):
    """Evaluate one or several of the six GeoRS directions.

    Features are cached per (role, view), so evaluating all six directions only
    needs one forward pass over satellite, drone-query, drone-gallery,
    street-query and street-gallery images respectively.
    """
    directions = list(DEFAULT_DIRECTIONS if directions is None else directions)
    unknown = [d for d in directions if d not in DIRECTIONS]
    if unknown:
        raise ValueError("Unknown direction(s) {}; choose from {}".format(unknown, list(DIRECTIONS)))

    def transforms_for(view):
        return sat_transforms if view == "satellite" else view_transforms

    cache = {}
    results = {}

    for name in directions:
        query_view, gallery_view = DIRECTIONS[name]
        print("\n{}[{}]{}".format(30 * "-", name, 30 * "-"))
        t0 = time.time()

        for role, view in (("query", query_view), ("gallery", gallery_view)):
            key = (role, view)
            if key in cache:
                continue
            cache[key] = extract_features(
                config, model, data_folder, split=split, role=role, view=view,
                transforms=transforms_for(view), batch_size=batch_size,
                num_workers=num_workers, max_images_per_scene=max_images_per_scene,
            )

        q_features, q_labels, _ = cache[("query", query_view)]
        g_features, g_labels, _ = cache[("gallery", gallery_view)]

        metrics = score_retrieval(q_features, q_labels, g_features, g_labels,
                                  ranks=ranks, chunk_size=chunk_size)
        results[name] = metrics
        if verbose:
            print(format_metrics(name, metrics, ranks=ranks))
            print("  scored in {:.1f}s".format(time.time() - t0))

    if cleanup:
        cache.clear()
        del cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if verbose and results:
        mean_ap = float(np.mean([m["ap"] for m in results.values()]))
        mean_r1 = float(np.mean([m.get("recall@1", 0.0) for m in results.values()]))
        print("\nMean over {} directions: R@1 {:.2f}  AP {:.2f}".format(
            len(results), mean_r1, mean_ap))

    return results


@torch.no_grad()
def build_scene_similarity(config, model, data_folder, transforms,
                           batch_size=128, num_workers=4, neighbour_range=128,
                           verbose=True):
    """Scene-to-scene similarity from satellite embeddings for hard-negative sampling.

    Returns ``{scene_label: [nearest scene labels, ...]}`` which can be passed
    straight to ``GeoRSDatasetTrain.shuffle(sim_dict)``.
    """
    if verbose:
        print("\nBuilding scene similarity dictionary (satellite only):")

    features, labels, dataset = extract_features(
        config, model, data_folder, split="train", role="query", view="satellite",
        transforms=transforms, batch_size=batch_size, num_workers=num_workers,
    )

    similarity = features @ features.T
    similarity.fill_diagonal_(-1.0)

    k = max(1, min(int(neighbour_range), len(labels) - 1))
    _, ids = torch.topk(similarity, k=k, dim=1)

    labels_np = labels.detach().cpu().numpy()
    ids_np = ids.detach().cpu().numpy()

    near_dict = {}
    for i in range(len(labels_np)):
        near_dict[int(labels_np[i])] = [int(labels_np[j]) for j in ids_np[i]]

    if verbose:
        print("Scene similarity: {} scenes, {} neighbours each".format(
            len(near_dict), k))

    del features, labels, similarity, ids
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return near_dict
