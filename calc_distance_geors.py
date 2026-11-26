#!/usr/bin/env python
"""Build a GPS/geo nearest-neighbour dictionary for GeoRS.

GeoRS ships ``virtual_center_coordinates.csv`` with one row per scene.  IMPORTANT:
those coordinates are USER-REQUESTED SYNTHETIC GRID ANCHORS, not surveyed GPS.
The dataset README and audit.json explicitly forbid treating them as real
adjacency or measured locations.  Consequently:

* ``train_geors.py`` uses visual similarity sampling by default
  (``--sim-sample``) and does not read this file unless you pass ``--gps-sample``.
* If you do enable GPS sampling, understand that "nearby" scenes are simply
  neighbours on a 1 km synthetic grid, which may be unrelated buildings.

Output: a pickle ``{scene_id: [nearest scene ids, ...]}`` (top-K by haversine
distance, self excluded), compatible with ``GeoRSDatasetTrain.shuffle``.
"""

import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6371008.8


def haversine_matrix(lat_deg, lon_deg):
    """Pairwise great-circle distance in metres."""
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def main():
    parser = argparse.ArgumentParser(description="Build gps_dict.pkl for GeoRS (virtual coordinates!).")
    parser.add_argument("--data-folder", default="./data/GeoRS",
                        help="dataset root containing virtual_center_coordinates.csv")
    parser.add_argument("--csv", default=None,
                        help="coordinate csv (default: <data-folder>/virtual_center_coordinates.csv)")
    parser.add_argument("--out", default=None,
                        help="output pickle (default: <data-folder>/gps_dict.pkl)")
    parser.add_argument("--topk", type=int, default=128)
    parser.add_argument("--only-train", action="store_true",
                        help="restrict the dictionary to scenes present in train/satellite")
    args = parser.parse_args()

    csv_path = args.csv or os.path.join(args.data_folder, "virtual_center_coordinates.csv")
    out_path = args.out or os.path.join(args.data_folder, "gps_dict.pkl")

    if not os.path.isfile(csv_path):
        print("ERROR: coordinate csv not found: {}".format(csv_path))
        return 1

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    for column in ("scene", "latitude", "longitude"):
        if column not in df.columns:
            print("ERROR: column {!r} missing in {} (columns: {})".format(column, csv_path, list(df.columns)))
            return 1

    df["scene"] = df["scene"].astype(str).str.strip()
    df = df.dropna(subset=["latitude", "longitude"])
    df = df.drop_duplicates(subset=["scene"], keep="first")

    if args.only_train:
        train_root = os.path.join(args.data_folder, "train", "satellite")
        if not os.path.isdir(train_root):
            print("ERROR: --only-train given but {} does not exist".format(train_root))
            return 1
        train_scenes = {entry.name for entry in os.scandir(train_root) if entry.is_dir()}
        df = df[df["scene"].isin(train_scenes)]
        print("Restricted to train scenes: {} rows".format(len(df)))

    scenes = df["scene"].tolist()
    coords = np.stack([df["latitude"].astype(float).values,
                       df["longitude"].astype(float).values], axis=1)

    print("\n*** WARNING ***")
    print("These coordinates are VIRTUAL synthetic anchors (1 km grid), not real GPS.")
    print("Nearest neighbours are grid neighbours, not necessarily the same street/area.")
    print("Use this dictionary only if you explicitly accept that proxy for sampling.\n")

    print("Scenes: {}".format(len(scenes)))
    print("Computing haversine distances...")
    dm = haversine_matrix(coords[:, 0], coords[:, 1])

    off_diagonal = dm[~np.eye(len(scenes), dtype=bool)]
    if off_diagonal.size:
        print("Pairwise distance: min {:.1f} m, median {:.1f} m, max {:.1f} m".format(
            off_diagonal.min(),
            float(np.median(off_diagonal)),
            off_diagonal.max()))

    np.fill_diagonal(dm, dm.max() + 1.0)

    topk = max(1, min(int(args.topk), len(scenes) - 1))
    order = np.argsort(dm, axis=1)[:, :topk]

    near_dict = {int(scenes[i]): [int(scenes[j]) for j in order[i]] for i in range(len(scenes))}

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(near_dict, f)

    print("Saved: {} ({} scenes, top-{} neighbours each)".format(out_path, len(near_dict), topk))
    print("\nEnable it in training with:")
    print("  python train_geors.py --data-folder {} --gps-sample --gps-dict {}".format(
        args.data_folder, out_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
