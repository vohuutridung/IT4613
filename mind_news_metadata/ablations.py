"""Single-component ablations for the 15-field model."""
from pathlib import Path


REMOVED_FIELDS = {
    "full": (),
    "wo-din": (),
    "wo-pairwise": (),
    "wo-user-id": ("uid",),
    "wo-news-id": ("did", "his_id"),
    "wo-title": ("cur_title", "his_title"),
    "wo-entity": ("title_entities", "abstract_entities",
                  "his_title_merge_entities", "his_abstract_merge_entities"),
    "wo-abstract": ("cur_abstract", "his_abstract"),
    "wo-category": ("cat", "sub_cat", "his_cats", "his_sub_cats"),
}


def normalize_ablation(value):
    value = "full" if value is None else value
    if not isinstance(value, str) or value not in REMOVED_FIELDS:
        raise ValueError(f"unknown model ablation {value!r}")
    return value


def run_directory(root, partition, ablation=None):
    root = Path(root)
    variant = normalize_ablation(ablation)
    if variant != "full":
        root = root / "ablations" / variant
    return root / f"partition-{partition}"
