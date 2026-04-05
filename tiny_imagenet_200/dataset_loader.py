"""
Tiny ImageNet dataset loader for PyTorch.
Uses Hugging Face datasets library to load zh-plus/tiny-imagenet.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from PIL import Image


class TinyImageNetDataset(Dataset):
    def __init__(
        self,
        split: str = "train",
        transform=None
    ):
        self.split = split
        self.transform = transform
        
        print(f"Loading Tiny ImageNet {split} dataset from Hugging Face...")
        self.dataset = load_dataset("zh-plus/tiny-imagenet", split=split, trust_remote_code=True)
        print(f"Loaded {len(self.dataset)} samples for {split}")
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        image = item["image"]
        label = item["label"]
        
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        if self.transform:
            image = self.transform(image)
        else:
            image = torch.tensor(np.array(image), dtype=torch.float32).permute(2, 0, 1) / 255.0
        
        return image, label


def create_tiny_imagenet_dataloader(
    split: str = "train",
    batch_size: int = 32,
    num_workers: int = 4,
    shuffle: bool = True,
    transform=None
):
    dataset = TinyImageNetDataset(
        split=split,
        transform=transform
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return dataloader


if __name__ == "__main__":
    from torchvision import transforms
    
    transform = transforms.Compose([
        transforms.Resize(64),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_loader = create_tiny_imagenet_dataloader(split="train", batch_size=32, transform=transform)
    print(f"Training dataset batches: {len(train_loader)}")
    
    for images, labels in train_loader:
        print(f"Batch images shape: {images.shape}")
        print(f"Batch labels shape: {labels.shape}")
        break
