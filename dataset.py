import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Union


class PixelSequenceDataset(Dataset):
    def __init__(self, data: List[List[int]], mode: str = "train"):
        self.data = data
        self.mode = mode

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        sequence = self.data[idx]
        if self.mode == "train":
            input_ids = torch.tensor(sequence[:-1], dtype=torch.long)
            labels = torch.tensor(sequence[1:], dtype=torch.long)
            return input_ids, labels
        elif self.mode == "dev":
            input_ids = torch.tensor(sequence[:-160], dtype=torch.long)
            labels = torch.tensor(sequence[-160:], dtype=torch.long)
            return input_ids, labels
        elif self.mode == "test":
            input_ids = torch.tensor(sequence, dtype=torch.long)
            return input_ids
        raise ValueError(f"Invalid mode: {self.mode}. Choose from 'train', 'dev', or 'test'.")


def get_dataloaders(pokemon_dataset, batch_size: int):
    train_dataset = PixelSequenceDataset(pokemon_dataset["train"]["pixel_color"], mode="train")
    dev_dataset   = PixelSequenceDataset(pokemon_dataset["dev"]["pixel_color"],   mode="dev")
    test_dataset  = PixelSequenceDataset(pokemon_dataset["test"]["pixel_color"],  mode="test")
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    dev_dataloader   = DataLoader(dev_dataset,   batch_size=batch_size, shuffle=False)
    test_dataloader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False)
    return train_dataloader, dev_dataloader, test_dataloader