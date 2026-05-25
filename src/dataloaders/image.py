import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.io import decode_image
from torchvision.transforms import v2
import numpy as np

INPUT_RES = (224, 224)

def test_transform(input_res=INPUT_RES):
    return v2.Compose([
        v2.Resize(size=input_res, antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

def train_transform(input_res=INPUT_RES):
    return v2.Compose([
        v2.RandomResizedCrop(size=input_res, scale=(0.5, 1.0), antialias=True),
        v2.ColorJitter(brightness=.5, hue=.3),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

class ISICDataset(Dataset):
    def __init__(self, df, img_dir, patient_ids=None, transform=None, target_transform=None):
        self.img_labels = df
        self.img_dir = img_dir
        self.patient_ids = patient_ids
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_labels.iloc[idx, 0] + ".jpg")
        image = decode_image(img_path)
        label = np.asarray(self.img_labels.iloc[idx, 1:], dtype=np.float32)
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)
        if self.patient_ids is None:
            return image, label
        patient_id = self.patient_ids[idx]
        return image, patient_id, label

def dataloader(df, img_dir, patient_ids=None, train=False, sampler=None, device="cuda", batch_size=128, input_res=INPUT_RES):
    if train:
        tf = train_transform(input_res)
    else:
        tf = test_transform(input_res)
    return DataLoader(
        ISICDataset(df, img_dir, patient_ids=patient_ids, transform=tf,
                      target_transform=v2.ToDtype(torch.float32)),
        batch_size=batch_size,
        pin_memory=(True if device == 'cuda' else False),
        shuffle=(train if sampler is None else False),
        sampler=sampler
    )

