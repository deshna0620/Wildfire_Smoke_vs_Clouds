import os

def prepare_dataset(dataset_src):
    """
    Prepares dataset paths for train/val/test splits.
    Assumes dataset_src has subfolders: train/, val/, test/
    each containing class subfolders.
    """
    train_dir = os.path.join(dataset_src, "train")
    val_dir = os.path.join(dataset_src, "val")
    test_dir = os.path.join(dataset_src, "test")

    if not all(os.path.exists(p) for p in [train_dir, val_dir, test_dir]):
        raise FileNotFoundError("[ERROR] train/val/test folders not found in dataset")

    print("[INFO] Using pre-split dataset (train/val/test).")
    return train_dir, val_dir, test_dir


def get_class_names(dataset_src):
    """
    Reads class names from the train/ folder.
    """
    classes = sorted(os.listdir(os.path.join(dataset_src, "train")))
    print(f"[INFO] Found classes: {classes}")
    return classes