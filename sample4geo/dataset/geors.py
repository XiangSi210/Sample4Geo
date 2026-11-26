"""GeoRS / UniGeoRS (satellite + drone + street, tri-view) adapters for Sample4Geo.

Directory layout expected under ``data_folder`` (same for train and test)::

    GeoRS/
      train/
        satellite/<scene>/<scene>s.jpg     # exactly one image per scene
        drone/<scene>/<scene>d*.jpg        # many images per scene
        street/<scene>/<scene>t*.jpg       # many images per scene
      test/
        query_drone/<scene>/...            # query views
        gallery_drone/<scene>/...
        query_street/<scene>/...
        gallery_street/<scene>/...
        query_satellite/<scene>/...
        gallery_satellite/<scene>/...

That is exactly what the downloaded ``GeoRS`` / ``GeoRS-compact-*`` archive
contains, so no re-organisation of the images is required.

The six standard retrieval directions of the benchmark are defined in
``DIRECTIONS``.  Training is satellite-anchored (one satellite image per scene),
like University-1652 in the original Sample4Geo code: the satellite image is the
query and drone and/or street images are the reference (gallery) images.
"""

import copy
import os
import random
import time

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

import albumentations as A
from albumentations.pytorch import ToTensorV2

VIEWS = ("satellite", "drone", "street")

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

#: name -> (query view, gallery view)
DIRECTIONS = {
    "drone->satellite": ("drone", "satellite"),
    "satellite->drone": ("satellite", "drone"),
    "street->satellite": ("street", "satellite"),
    "satellite->street": ("satellite", "street"),
    "drone->street": ("drone", "street"),
    "street->drone": ("street", "drone"),
}

DEFAULT_DIRECTIONS = tuple(DIRECTIONS.keys())


def normalize_direction(name):
    """Accept ``drone->satellite``, ``drone_to_satellite`` or ``drone2satellite``."""
    key = str(name).strip().lower().replace(" ", "")
    if key in DIRECTIONS:
        return key
    canonical = key.replace("_to_", "->").replace("→", "->").replace("2", "->")
    if canonical in DIRECTIONS:
        return canonical
    raise ValueError("Unknown direction {!r}; choose from {}".format(name, list(DIRECTIONS)))


# --------------------------------------------------------------------------- #
# Filesystem helpers                                                          #
# --------------------------------------------------------------------------- #
def _is_image(name):
    return name.lower().endswith(IMAGE_EXTENSIONS)


def list_scene_images(folder):
    """Sorted list of image files inside one scene folder."""
    with os.scandir(folder) as it:
        files = [entry.path for entry in it if entry.is_file() and _is_image(entry.name)]
    files.sort()
    return files


def scan_view(view_root):
    """Scan a folder of ``<scene>/<images>`` sub-folders.

    Returns ``{scene: [abs image path, ...]}`` sorted by scene id.
    """
    if not os.path.isdir(view_root):
        raise FileNotFoundError(
            "GeoRS view folder not found: {}\n"
            "Check --data-folder and that the dataset keeps the train/test layout.".format(view_root)
        )
    scenes = {}
    with os.scandir(view_root) as it:
        for entry in it:
            if entry.is_dir():
                scenes[entry.name] = list_scene_images(entry.path)
    return dict(sorted(scenes.items(), key=lambda kv: scene_sort_key(kv[0])))


def scene_sort_key(scene):
    """Numeric scene ids sort numerically, anything else lexicographically."""
    try:
        return (0, int(scene))
    except (TypeError, ValueError):
        return (1, str(scene))


def scene_label(scene, fallback=None):
    """Integer label used for retrieval.  GeoRS scene ids are numeric strings."""
    try:
        return int(scene)
    except (TypeError, ValueError):
        return int(fallback)


def resolve_view_folder(data_folder, split, view, role=None):
    """Resolve the folder of one view.

    ``test`` uses ``{role}_{view}`` (e.g. ``query_drone``), ``train`` simply uses
    ``{view}`` (e.g. ``train/satellite``) but ``{role}_{view}`` is accepted as
    well so that re-organised copies still work.
    """
    if view not in VIEWS:
        raise ValueError("view must be one of {}, got {!r}".format(VIEWS, view))

    names = []
    if role is not None:
        names.append("{}_{}".format(role, view))
    names.append(view)

    split_root = os.path.join(data_folder, split)
    for name in names:
        candidate = os.path.join(split_root, name)
        if os.path.isdir(candidate):
            return candidate

    raise FileNotFoundError(
        "Cannot find view {!r} (role={!r}) under {}.\nTried: {}".format(
            view, role, split_root, ", ".join(os.path.join(split_root, n) for n in names)
        )
    )


# --------------------------------------------------------------------------- #
# Training dataset                                                            #
# --------------------------------------------------------------------------- #
class GeoRSDatasetTrain(Dataset):
    """Satellite-anchored training pairs for GeoRS.

    Parameters
    ----------
    data_folder : root that contains ``train/`` and ``test/``.
    query_view : view used as query tower.  It must contain one image per scene,
        which is true for ``satellite`` (the recommended default).
    gallery_views : one or several of ``('drone', 'street')``.  Every gallery
        image forms one pair with the scene's satellite image.
    pairs_per_scene : how many different gallery images of each scene are used
        per epoch (i.e. how many passes over the scene list ``shuffle()`` makes).
    shuffle_batch_size : number of *distinct scenes* per batch.
    """

    def __init__(
        self,
        data_folder,
        query_view="satellite",
        gallery_views=("drone", "street"),
        transforms_query=None,
        transforms_gallery=None,
        prob_flip=0.5,
        pairs_per_scene=8,
        shuffle_batch_size=128,
    ):
        super().__init__()

        if isinstance(gallery_views, str):
            gallery_views = (gallery_views,)
        gallery_views = tuple(gallery_views)
        if not gallery_views:
            raise ValueError("gallery_views must not be empty")

        self.data_folder = data_folder
        self.query_view = query_view
        self.gallery_views = gallery_views
        self.transforms_query = transforms_query
        self.transforms_gallery = transforms_gallery
        self.prob_flip = prob_flip
        self.pairs_per_scene = int(pairs_per_scene)
        self.shuffle_batch_size = int(shuffle_batch_size)

        query_data = scan_view(resolve_view_folder(data_folder, "train", query_view))
        gallery_data = [scan_view(resolve_view_folder(data_folder, "train", v)) for v in gallery_views]

        scene_sets = [set(query_data.keys())] + [set(d.keys()) for d in gallery_data]
        self.ids = sorted(set.intersection(*scene_sets), key=scene_sort_key)
        if not self.ids:
            raise RuntimeError("No common scene ids between train views: {} + {}".format(query_view, gallery_views))

        unknown = [s for s in self.ids if len(query_data[s]) != 1]
        if unknown:
            raise RuntimeError(
                "query_view={!r} must contain exactly one image per scene, "
                "but {} scenes have a different count (e.g. {}).".format(
                    query_view, len(unknown), unknown[:5]
                )
            )

        self.scene2label = {scene: scene_label(scene, fallback=i) for i, scene in enumerate(self.ids)}
        self.label2scene = {label: scene for scene, label in self.scene2label.items()}

        # one pair = (scene, query image, gallery image)
        self.pairs = []
        for scene in self.ids:
            query_img = query_data[scene][0]
            for view, data in zip(gallery_views, gallery_data):
                for gallery_img in data[scene]:
                    self.pairs.append((scene, query_img, gallery_img))

        self.pairs_by_scene = {scene: [] for scene in self.ids}
        for pair in self.pairs:
            self.pairs_by_scene[pair[0]].append(pair)

        self.samples = copy.deepcopy(self.pairs)

        print("GeoRS train: {} scenes, query_view={}, gallery_views={}".format(
            len(self.ids), query_view, ", ".join(gallery_views)))
        print("GeoRS train pairs: {} (avg {:.1f} per scene)".format(
            len(self.pairs), len(self.pairs) / max(1, len(self.ids))))

    def __getitem__(self, index):
        scene, query_path, gallery_path = self.samples[index]
        label = self.scene2label[scene]

        query_img = cv2.imread(query_path)
        query_img = cv2.cvtColor(query_img, cv2.COLOR_BGR2RGB)

        gallery_img = cv2.imread(gallery_path)
        gallery_img = cv2.cvtColor(gallery_img, cv2.COLOR_BGR2RGB)

        # simultaneous flip: a mirrored world is still a valid pair
        if np.random.random() < self.prob_flip:
            query_img = cv2.flip(query_img, 1)
            gallery_img = cv2.flip(gallery_img, 1)

        if self.transforms_query is not None:
            query_img = self.transforms_query(image=query_img)["image"]

        if self.transforms_gallery is not None:
            gallery_img = self.transforms_gallery(image=gallery_img)["image"]

        return query_img, gallery_img, label

    def __len__(self):
        return len(self.samples)

    # ------------------------------------------------------------------ #
    def shuffle(self, sim_dict=None, neighbour_select=64, neighbour_range=128,
                pairs_per_scene=None):
        """Build batches that contain every scene at most once.

        Unlike University-1652 each scene owns many gallery images, so one epoch
        makes ``pairs_per_scene`` passes over the scene list and consumes a
        different gallery image each time.  This keeps batches class-balanced
        (the InfoNCE loss assumes one positive per batch row) while still seeing
        a good part of the ~90 drone / ~30 street images per scene.

        ``sim_dict`` (scene label -> nearest scene labels, as produced by
        ``evaluate.geors.build_scene_similarity``) fills half of every batch with
        visually / geographically close scenes, i.e. Sample4Geo hard negatives.
        """
        print("\nShuffle Dataset:")
        time.sleep(0.1)

        rounds = self.pairs_per_scene if pairs_per_scene is None else int(pairs_per_scene)
        rounds = max(1, rounds)
        max_available = max(len(pairs) for pairs in self.pairs_by_scene.values())
        rounds = min(rounds, max_available)
        batch_size = self.shuffle_batch_size
        neighbour_split = max(1, neighbour_select // 2)

        by_scene = {scene: list(pairs) for scene, pairs in self.pairs_by_scene.items()}
        for pairs in by_scene.values():
            random.shuffle(pairs)
        cursor = {scene: 0 for scene in by_scene}

        def take(scene):
            pos = cursor[scene]
            if pos >= len(by_scene[scene]):
                return None
            cursor[scene] = pos + 1
            return by_scene[scene][pos]

        batches = []
        dropped_total = 0
        pbar = tqdm(total=rounds * len(self.ids))

        for _ in range(rounds):
            pool = list(self.ids)
            random.shuffle(pool)
            pool_set = set(pool)

            used_scenes = set()
            current_batch = []

            while pool:
                scene = pool.pop(0)
                pool_set.discard(scene)
                if scene in used_scenes:
                    continue

                pair = take(scene)
                if pair is None:
                    continue

                current_batch.append(pair)
                used_scenes.add(scene)
                pbar.update(1)

                if sim_dict is not None and len(current_batch) < batch_size:
                    label = self.scene2label[scene]
                    near = list(sim_dict.get(label, []))[:neighbour_range]
                    near_neighbours = near[:neighbour_split]
                    far_neighbours = list(near[neighbour_split:])
                    random.shuffle(far_neighbours)
                    candidates = near_neighbours + far_neighbours[:neighbour_split]

                    for cand_label in candidates:
                        if len(current_batch) >= batch_size:
                            break
                        cand_scene = self.label2scene.get(int(cand_label))
                        if cand_scene is None or cand_scene in used_scenes or cand_scene not in pool_set:
                            continue
                        cand_pair = take(cand_scene)
                        if cand_pair is None:
                            continue
                        pool.remove(cand_scene)
                        pool_set.discard(cand_scene)
                        used_scenes.add(cand_scene)
                        current_batch.append(cand_pair)
                        pbar.update(1)

                if len(current_batch) >= batch_size:
                    batches.extend(current_batch)
                    current_batch = []
                    used_scenes = set()

            # incomplete tail is dropped: it would otherwise be concatenated with
            # the first batch of the next round and introduce duplicate scenes
            dropped_total += len(current_batch)

        pbar.close()
        time.sleep(0.1)

        self.samples = batches
        print("Sampling rounds (pairs per scene): {}".format(rounds))
        print("Pairs available: {} - Pairs used this epoch: {}".format(len(self.pairs), len(self.samples)))
        print("Scenes per batch: {} - Batches per epoch: {}".format(
            batch_size, len(self.samples) // max(1, batch_size)))
        print("Tail pairs dropped to keep batches scene-unique: {}".format(dropped_total))
        if self.samples:
            print("First label: {} - Last label: {}".format(
                self.scene2label[self.samples[0][0]], self.scene2label[self.samples[-1][0]]))


# --------------------------------------------------------------------------- #
# Evaluation dataset                                                          #
# --------------------------------------------------------------------------- #
class GeoRSDatasetEval(Dataset):
    """Flat query or gallery list of one view, labelled by scene id."""

    def __init__(self, data_folder, split, view, role=None, transforms=None,
                 max_images_per_scene=None, seed=0):
        super().__init__()

        self.data_folder = data_folder
        self.split = split
        self.view = view
        self.role = role
        self.transforms = transforms

        folder = resolve_view_folder(data_folder, split, view, role=role)
        data = scan_view(folder)
        self.ids = list(data.keys())

        rng = random.Random(seed)
        self.images = []
        self.labels = []
        self.sample_ids = []

        for scene_index, scene in enumerate(self.ids):
            images = data[scene]
            if not images:
                continue
            if max_images_per_scene is not None and len(images) > int(max_images_per_scene):
                images = sorted(rng.sample(images, int(max_images_per_scene)))
            label = scene_label(scene, fallback=scene_index)
            for path in images:
                self.images.append(path)
                self.labels.append(label)
                self.sample_ids.append(scene)

        if not self.images:
            raise RuntimeError("No images found for split={} view={} under {}".format(
                split, view, folder))

    def __getitem__(self, index):
        img = cv2.imread(self.images[index])
        if img is None:
            raise FileNotFoundError("cv2.imread failed for {}".format(self.images[index]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transforms is not None:
            img = self.transforms(image=img)["image"]

        return img, self.labels[index]

    def __len__(self):
        return len(self.images)

    def get_scene_ids(self):
        return set(self.sample_ids)


# --------------------------------------------------------------------------- #
# Transforms (albumentations 1.x and 2.x compatible)                          #
# --------------------------------------------------------------------------- #
def _alb_major_version():
    try:
        return int(str(A.__version__).split(".")[0])
    except (TypeError, ValueError):
        return 1


def _image_compression(p=0.5):
    if _alb_major_version() >= 2:
        return A.ImageCompression(quality_range=(90, 100), p=p)
    return A.ImageCompression(quality_lower=90, quality_upper=100, p=p)


def _coarse_dropout(height, width, p=1.0):
    if _alb_major_version() >= 2:
        return A.CoarseDropout(
            num_holes_range=(10, 25),
            hole_height_range=(0.1, 0.2),
            hole_width_range=(0.1, 0.2),
            p=p,
        )
    return A.CoarseDropout(
        max_holes=25,
        max_height=int(0.2 * height),
        max_width=int(0.2 * width),
        min_holes=10,
        min_height=int(0.1 * height),
        min_width=int(0.1 * width),
        p=p,
    )


def _spatial_augmentations(height, width, grid_ratio):
    return [
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
        A.OneOf([A.AdvancedBlur(p=1.0), A.Sharpen(p=1.0)], p=0.3),
        A.OneOf([A.GridDropout(ratio=grid_ratio, p=1.0),
                 _coarse_dropout(height, width, p=1.0)], p=0.3),
    ]


def get_transforms_train(image_size_sat, image_size_view,
                         mean=(0.485, 0.456, 0.406),
                         std=(0.229, 0.224, 0.225)):
    """Training transforms for (satellite, drone/street)."""
    sat_h, sat_w = int(image_size_sat[0]), int(image_size_sat[1])
    view_h, view_w = int(image_size_view[0]), int(image_size_view[1])

    satellite_transforms = A.Compose([
        _image_compression(p=0.5),
        A.Resize(sat_h, sat_w, interpolation=cv2.INTER_LINEAR_EXACT, p=1.0),
        *_spatial_augmentations(sat_h, sat_w, grid_ratio=0.4),
        A.Normalize(mean, std),
        ToTensorV2(),
    ])

    view_transforms = A.Compose([
        _image_compression(p=0.5),
        A.Resize(view_h, view_w, interpolation=cv2.INTER_LINEAR_EXACT, p=1.0),
        *_spatial_augmentations(view_h, view_w, grid_ratio=0.5),
        A.Normalize(mean, std),
        ToTensorV2(),
    ])

    return satellite_transforms, view_transforms


def get_transforms_val(image_size_sat, image_size_view,
                       mean=(0.485, 0.456, 0.406),
                       std=(0.229, 0.224, 0.225)):
    """Deterministic transforms for evaluation."""
    sat_h, sat_w = int(image_size_sat[0]), int(image_size_sat[1])
    view_h, view_w = int(image_size_view[0]), int(image_size_view[1])

    satellite_transforms = A.Compose([
        A.Resize(sat_h, sat_w, interpolation=cv2.INTER_LINEAR_EXACT, p=1.0),
        A.Normalize(mean, std),
        ToTensorV2(),
    ])

    view_transforms = A.Compose([
        A.Resize(view_h, view_w, interpolation=cv2.INTER_LINEAR_EXACT, p=1.0),
        A.Normalize(mean, std),
        ToTensorV2(),
    ])

    return satellite_transforms, view_transforms
