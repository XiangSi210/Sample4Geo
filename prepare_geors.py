#!/usr/bin/env python
"""Validate a GeoRS / UniGeoRS folder and write the split lists used for training.

This script intentionally has no PyTorch/albumentations dependency, so it can be
run on a login node before installing the training environment.

It checks the layout that the training/evaluation code expects::

    GeoRS/
      train/{satellite,drone,street}/<scene>/...
      test/{query,gallery}_{satellite,drone,street}/<scene>/...

and writes ``splits/train_scenes.txt``, ``splits/test_scenes.txt`` and
``splits/geors_summary.json`` inside the dataset folder.
"""

import argparse
import json
import os
import sys

VIEWS = ("satellite", "drone", "street")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def is_image(name):
    return name.lower().endswith(IMAGE_EXTENSIONS)


def scene_sort_key(scene):
    try:
        return (0, int(scene))
    except (TypeError, ValueError):
        return (1, str(scene))


def scan_view(folder):
    scenes = {}
    if not os.path.isdir(folder):
        return scenes
    with os.scandir(folder) as it:
        for entry in it:
            if entry.is_dir():
                with os.scandir(entry.path) as files:
                    images = [f.path for f in files if f.is_file() and is_image(f.name)]
                scenes[entry.name] = sorted(images)
    return dict(sorted(scenes.items(), key=lambda kv: scene_sort_key(kv[0])))


def stats(images_per_scene):
    counts = [len(v) for v in images_per_scene.values()]
    if not counts:
        return {"scenes": 0, "images": 0, "min": 0, "max": 0, "avg": 0.0}
    return {
        "scenes": len(counts),
        "images": sum(counts),
        "min": min(counts),
        "max": max(counts),
        "avg": round(sum(counts) / len(counts), 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Validate GeoRS layout and write split files.")
    parser.add_argument("--data-folder", required=True,
                        help="dataset root containing train/ and test/ (e.g. ./data/GeoRS)")
    parser.add_argument("--no-write", action="store_true",
                        help="only validate, do not write splits/*")
    args = parser.parse_args()

    root = os.path.abspath(args.data_folder)
    errors = []
    warnings = []

    if not os.path.isdir(root):
        print("ERROR: dataset folder does not exist: {}".format(root))
        return 1

    # ------------------------------------------------------------------ scan
    train = {view: scan_view(os.path.join(root, "train", view)) for view in VIEWS}
    test = {}
    for view in VIEWS:
        for role in ("query", "gallery"):
            test["{}_{}".format(role, view)] = scan_view(os.path.join(root, "test", "{}_{}".format(role, view)))

    # ------------------------------------------------------------------ checks
    for view in VIEWS:
        if not train[view]:
            errors.append("missing or empty train/{}".format(view))

    if train["satellite"]:
        bad = [s for s, imgs in train["satellite"].items() if len(imgs) != 1]
        if bad:
            errors.append("train/satellite must have exactly one image per scene, "
                          "{} scenes differ (e.g. {})".format(len(bad), bad[:5]))

    for view in VIEWS:
        train_scenes = set(train[view])
        for role in ("query", "gallery"):
            key = "{}_{}".format(role, view)
            if not test[key]:
                errors.append("missing or empty test/{}".format(key))

    train_scene_sets = [set(train[v]) for v in VIEWS if train[v]]
    if train_scene_sets:
        common = set.intersection(*train_scene_sets)
        union = set.union(*train_scene_sets)
        if common != union:
            errors.append("train scenes are not identical across views: {} scene(s) missing in some view "
                          "(e.g. {})".format(len(union - common), sorted(union - common, key=scene_sort_key)[:5]))
        train_scenes = common
    else:
        train_scenes = set()

    test_scene_sets = [set(test[k]) for k in test if test[k]]
    if test_scene_sets:
        common = set.intersection(*test_scene_sets)
        union = set.union(*test_scene_sets)
        if common != union:
            errors.append("test scenes are not identical across views/roles: {} scene(s) missing "
                          "(e.g. {})".format(len(union - common), sorted(union - common, key=scene_sort_key)[:5]))
        test_scenes = common
    else:
        test_scenes = set()

    overlap = train_scenes & test_scenes
    if overlap:
        errors.append("{} scene id(s) appear in both train and test (e.g. {})".format(
            len(overlap), sorted(overlap, key=scene_sort_key)[:5]))

    # ------------------------------------------------------------------ report
    print("\nDataset: {}".format(root))
    print("{:<26} {:>7} {:>8} {:>6} {:>6} {:>7}".format("split / view", "scenes", "images", "min", "max", "avg"))
    print("-" * 70)
    for view in VIEWS:
        for split_name, data in (("train", train[view]),
                                 ("test.query", test.get("query_" + view, {})),
                                 ("test.gallery", test.get("gallery_" + view, {}))):
            s = stats(data)
            print("{:<26} {:>7} {:>8} {:>6} {:>6} {:>7}".format(
                "{} / {}".format(split_name, view), s["scenes"], s["images"], s["min"], s["max"], s["avg"]))

    # optional virtual coordinates
    csv_path = os.path.join(root, "virtual_center_coordinates.csv")
    gps_info = None
    if os.path.isfile(csv_path):
        import csv
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            csv_scenes = {str(row.get("scene", "")).strip() for row in reader}
        csv_scenes.discard("")
        missing_train = sorted(train_scenes - csv_scenes, key=scene_sort_key)
        missing_test = sorted(test_scenes - csv_scenes, key=scene_sort_key)
        gps_info = {
            "csv": csv_path,
            "scenes": len(csv_scenes),
            "train_missing": len(missing_train),
            "test_missing": len(missing_test),
        }
        print("\nVirtual coordinates: {} scenes in {}".format(len(csv_scenes), csv_path))
        if missing_train:
            warnings.append("{} train scene(s) have no row in virtual_center_coordinates.csv "
                            "(e.g. {})".format(len(missing_train), missing_train[:5]))
        if missing_test:
            warnings.append("{} test scene(s) have no row in virtual_center_coordinates.csv "
                            "(e.g. {})".format(len(missing_test), missing_test[:5]))
        print("NOTE: these coordinates are VIRTUAL (synthetic grid anchors), not surveyed GPS. "
              "Do not treat them as real adjacency; GPS-based hard-negative sampling is off by default.")
    else:
        print("\nNo virtual_center_coordinates.csv found - GPS sampling will be unavailable (fine, it is optional).")

    print("\nTrain scenes: {}   Test scenes: {}".format(len(train_scenes), len(test_scenes)))

    for w in warnings:
        print("WARNING: " + w)
    for e in errors:
        print("ERROR: " + e)

    if errors:
        print("\nValidation FAILED with {} error(s).".format(len(errors)))
        return 1

    # ------------------------------------------------------------------ write
    if not args.no_write:
        split_dir = os.path.join(root, "splits")
        os.makedirs(split_dir, exist_ok=True)
        for name, scenes in (("train_scenes.txt", train_scenes), ("test_scenes.txt", test_scenes)):
            with open(os.path.join(split_dir, name), "w", encoding="utf-8") as f:
                for scene in sorted(scenes, key=scene_sort_key):
                    f.write("{}\n".format(scene))

        summary = {
            "dataset": root,
            "views": list(VIEWS),
            "train": {view: stats(train[view]) for view in VIEWS},
            "test": {"{}_{}".format(role, view): stats(test["{}_{}".format(role, view)])
                     for view in VIEWS for role in ("query", "gallery")},
            "train_scenes": len(train_scenes),
            "test_scenes": len(test_scenes),
            "virtual_coordinates": gps_info,
        }
        with open(os.path.join(split_dir, "geors_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print("\nWrote:")
        print("  {}".format(os.path.join(split_dir, "train_scenes.txt")))
        print("  {}".format(os.path.join(split_dir, "test_scenes.txt")))
        print("  {}".format(os.path.join(split_dir, "geors_summary.json")))

    print("\nValidation OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
