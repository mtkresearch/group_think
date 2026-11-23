from torch.utils.data import DataLoader

from .custom_dataset import CUSTOM_DATASET_MAP
from .hf_dataset import HF_DATASET_MAP

dataset_map = {**CUSTOM_DATASET_MAP, **HF_DATASET_MAP}


def get_dataset(**kwargs):
    try:
        return dataset_map[kwargs["name_or_path"]](**kwargs)
    except KeyError:
        print(
            f"Invalid dataset type: {kwargs['name_or_path']}\n\nPlease choose from the following datasets: {dataset_map.keys()}"
        )


def get_dataloader(dataset, **kwargs):
    def identity_collate(batch):
        # Just return the batch as-is (a list of Chats)
        return batch

    return DataLoader(dataset, collate_fn=identity_collate, **kwargs)
