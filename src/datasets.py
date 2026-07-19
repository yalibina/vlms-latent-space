from torch.utils.data import Dataset
from datasets import load_dataset, get_dataset_config_names, concatenate_datasets
import json
from pathlib import Path
from collections import defaultdict
from PIL import Image

'''
Class for a unified image dataset schema.
Each dataset needs an index and a loader function
'''
class UnifiedImageDataset(Dataset):
    """
    Dataset-agnostic image dataset.
    All dataset-specific logic is injected via a loader.
    """

    def __init__(self, index, loader, dataset_name, transform=None):
        """
        index: list of opaque records (paths, ids, dicts, ...)
        loader: callable(record) -> dict with keys:
                image, id, labels, meta
        dataset_name: str
        """
        self.index = index
        self.loader = loader
        self.dataset_name = dataset_name
        # self.transform = transform

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        record = self.index[idx]
        sample = self.loader(record)

        # if self.transform:
        #     sample['image'] = self.transform(sample['image'])

        # enforce schema
        return {
            "image": sample["image"],
            "id": sample["id"],
            "labels": sample.get("labels"),
            "meta": sample.get("meta", {}),
            "dataset": self.dataset_name
        }

'''
Helpers for COCO
'''

def load_coco_categories(annotation_file):
    with open(annotation_file) as f:
        ann = json.load(f)

    catid_to_super = {
        cat["id"]: cat["supercategory"]
        for cat in ann["categories"]
    }

    return catid_to_super

def build_coco_index(annotation_file):
    with open(annotation_file) as f:
        ann = json.load(f)
    return ann["annotations"]

def build_image_index(image_root):
    image_root = Path(image_root)
    index = {}

    for p in image_root.iterdir():
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            index[p.stem] = p

    return index

def get_main_object_by_center(segments_info, image_width, image_height):
    img_center = (image_width / 2, image_height / 2)

    def center_dist(seg):
        x, y, w, h = seg["bbox"]
        obj_center = (x + w/2, y + h/2)
        return ((obj_center[0] - img_center[0]) ** 2 + (obj_center[1] - img_center[1]) ** 2) ** 0.5

    center_seg = min(segments_info, key=center_dist)
    return center_seg["category_id"]

def coco_ds_loader(record, image_index, catid_to_super):
    stem = Path(record["file_name"]).stem
    img_path = image_index[stem]
    image = Image.open(img_path).convert("RGB")
    width = record.get("width", image.width)
    height = record.get("height", image.height)

    super_count = defaultdict(int)
    super_area = defaultdict(float)

    for seg in record["segments_info"]:
        cat_id = seg["category_id"]
        supercat = catid_to_super[cat_id]

        super_count[supercat] += 1
        super_area[supercat] += seg.get("area", 0.0)

    dominant_by_count = (
        max(super_count, key=super_count.get)
        if super_count else None
    )
    dominant_by_area = (
        max(super_area, key=super_area.get)
        if super_area else None
    )

    main_center_cat = get_main_object_by_center(record["segments_info"], width, height)
    main_center_supercat = catid_to_super[main_center_cat]


    return {
        "image": image,
        "id": record["image_id"],
        "labels": {
            "supercategories": sorted(super_count.keys()),
            "main_supcat_count": dominant_by_count,
            "main_supcat_area": dominant_by_area,
            "center_supercat": main_center_supercat,
            "num_objects": sum(super_count.values())
        },
        "meta": {
            "file_name": record["file_name"]
        },
    }

def create_coco_ds():
    coco_index = build_coco_index("./coco/annotations/panoptic_val2017.json")
    image_index = build_image_index("/content/coco/val2017")
    catid_to_super = load_coco_categories("./coco/annotations/panoptic_val2017.json")

    coco_dataset = UnifiedImageDataset(
        index=coco_index,
        loader=lambda r: coco_ds_loader(r, image_index, catid_to_super),
        dataset_name="coco"
    )

    return coco_dataset

'''
MMMU
'''

def build_mmmu_index(hf_dataset):
    # List of example indices
    return list(range(len(hf_dataset)))

def mmmu_loader(idx, mm_dataset):
    example = mm_dataset[idx]


    # Find first non-None image among image_1..image_7
    image = None
    for i in range(1, 8):
        key = f"image_{i}"
        if example.get(key) is not None:
            image = example[key]
            break

    # If no image found, you may want to raise or return None
    id = example.get("id")
    subset = id.split('_')[1]
    # Labels could include answer, question type, difficulty, etc.
    labels = {
        "subset": subset,
        "answer": example.get("answer"),
        "question_type": example.get("question_type"),
        "topic_difficulty": example.get("topic_difficulty"),
        "subfield": example.get("subfield")
    }

    # Metadata can hold other fields like question text, options, explanation, img_type
    meta_keys = ["question", "options", "explanation", "img_type"]
    meta = {k: example.get(k) for k in meta_keys}

    return {
        "image": image.convert("RGB"),
        "id": example.get("id"),
        "labels": labels,
        "meta": meta
    }

def create_mmmu_ds():
    available_subsets = get_dataset_config_names('MMMU/MMMU')
    ds = load_dataset("MMMU/MMMU", available_subsets[0], split = 'validation')
    for subset in available_subsets[1:]:
        ds_new = load_dataset("MMMU/MMMU", subset, split = 'validation')
        ds = concatenate_datasets([ds, ds_new])
    
    index = build_mmmu_index(ds)

    mmmu_ds = UnifiedImageDataset(index,
                                loader=lambda r: mmmu_loader(r, ds),
                                dataset_name="MMMU")
    return mmmu_ds

'''
Hateful Memes
'''

def build_memes_index(ds):
    return list(range(len(ds)))

def memes_loader(idx, memes_dataset):
    example = memes_dataset[idx]

    image = example.get('image')

    labels = {
        "label": example.get("label")
    }

    meta = {"text": example.get('text')}

    return {
        "image": image,
        "id": example.get("id"),
        "labels": labels,
        "meta": meta
    }


def create_memes_ds():
    ds = load_dataset("emily49/hateful_memes_train_dev", split = 'validation')
    index = build_memes_index(ds)

    memes_ds = UnifiedImageDataset(index,
                                loader=lambda r: memes_loader(r, ds),
                                dataset_name="HatefulMemes")
    
    return memes_ds


