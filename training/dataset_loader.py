import os
import torch
from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import numpy as np
from PIL import Image, ImageFilter
import random

from src.config import TRAIN_DIR, VAL_DIR, TEST_DIR, BATCH_SIZE


class RandomNoise:
    """Add random salt-and-pepper noise to simulate camera grain and canvas imperfections."""
    def __init__(self, prob=0.04):
        self.prob = prob

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.array(img, dtype=np.float32)
        noise_mask = np.random.random(arr.shape) < self.prob
        arr[noise_mask] = np.random.choice([0.0, 255.0], size=noise_mask.sum())
        return Image.fromarray(arr.clip(0, 255).astype(np.uint8), mode='L')


class RandomBlur:
    """Randomly apply a slight Gaussian blur to simulate out-of-focus camera patches."""
    def __init__(self, prob=0.25, radius_max=1.2):
        self.prob = prob
        self.radius_max = radius_max

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.prob:
            radius = random.uniform(0.3, self.radius_max)
            return img.filter(ImageFilter.GaussianBlur(radius=radius))
        return img


class RandomThicken:
    """Randomly dilate strokes to simulate thick pen / bold handwriting."""
    def __init__(self, prob=0.2):
        self.prob = prob

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.prob:
            return img.filter(ImageFilter.MaxFilter(size=3))
        return img


class RAMCachedDataset(Dataset):
    """A wrapper that preloads all images into RAM to eliminate disk I/O bottlenecks."""
    def __init__(self, dataset):
        self.dataset = dataset
        self.cached_data = []
        self.cached_labels = []
        self.classes = dataset.classes
        self.targets = []

        print(f"Loading {len(dataset)} images into RAM...")
        for i in tqdm(range(len(dataset)), desc="Caching to RAM", leave=False, dynamic_ncols=True):
            img, label = dataset[i]
            self.cached_data.append(img)
            self.cached_labels.append(label)
            self.targets.append(label)

    def __len__(self):
        return len(self.cached_data)

    def __getitem__(self, idx):
        return self.cached_data[idx], self.cached_labels[idx]


def get_dataloaders(cache_ram=False, num_workers=4, pin_memory=True, prefetch_factor=2):
    """
    Creates and returns optimized PyTorch DataLoaders.

    Training uses heavy augmentation to bridge the gap between clean EMNIST
    training samples and real-world handwritten / camera-captured symbols:
      - Random affine: small rotations, translations and shear (mimics tilted writing)
      - Random perspective: mild distortion (mimics camera angle)
      - Random noise: salt-and-pepper (mimics paper grain / camera noise)
      - Random blur: slight defocus (mimics blurry camera patches)
      - Random stroke thickening: dilate pixels (mimics thick pens)
      - Random horizontal/vertical flips are NOT used (would flip digits like 6/9, b/d)

    Validation and test sets use only the same normalization as inference so
    the reported accuracy reflects real-world performance.
    """
    # --- TRAINING AUGMENTATION ---
    train_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((32, 32)),          # Slightly larger before crop gives cleaner edges
        transforms.RandomCrop(28, padding=2), # Replaces fixed Resize(28) — adds spatial jitter
        transforms.RandomAffine(
            degrees=12,                        # ±12° rotation — common in handwriting
            translate=(0.1, 0.1),              # 10% shift in x/y
            shear=8,                           # Mild italic slant
            fill=0,
        ),
        transforms.RandomPerspective(distortion_scale=0.15, p=0.3, fill=0),
        RandomThicken(prob=0.2),
        RandomBlur(prob=0.25, radius_max=1.0),
        RandomNoise(prob=0.03),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    # --- VALIDATION / TEST (clean, mirrors inference) ---
    eval_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    train_dataset = datasets.ImageFolder(root=TRAIN_DIR, transform=train_transform)
    val_dataset   = datasets.ImageFolder(root=VAL_DIR,   transform=eval_transform)
    test_dataset  = datasets.ImageFolder(root=TEST_DIR,  transform=eval_transform)
    
    if cache_ram:
        print("\n[Optimization] Caching Training Dataset into RAM...")
        train_dataset = RAMCachedDataset(train_dataset)
        print("\n[Optimization] Caching Validation Dataset into RAM...")
        val_dataset = RAMCachedDataset(val_dataset)
        
    dl_kwargs = {
        'batch_size': BATCH_SIZE,
        'num_workers': num_workers,
        'pin_memory': pin_memory
    }
    
    # Persistent workers and prefetch factor are only valid if num_workers > 0
    if num_workers > 0:
        dl_kwargs['persistent_workers'] = True
        dl_kwargs['prefetch_factor'] = prefetch_factor

    train_loader = DataLoader(train_dataset, shuffle=True, **dl_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **dl_kwargs)
    # Test loader doesn't need to be optimized as aggressively since it's only run once at the end
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=max(1, num_workers//2))
    
    return train_loader, val_loader, test_loader, train_dataset

def get_class_counts(dataset):
    """Returns a dictionary mapping class name to number of samples."""
    from collections import Counter
    counts = Counter(dataset.targets)
    class_counts = {dataset.classes[idx]: count for idx, count in counts.items()}
    return class_counts
