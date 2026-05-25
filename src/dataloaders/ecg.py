import os
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.io import loadmat
import numpy as np
import random

INPUT_WIDTH = 2048

# simplified transforms
def normalize(mseq):
    for i, row in enumerate(mseq):
        scale = np.max(row) - np.min(row)
        if scale > 0:
            mseq[i,:] = (row - np.min(row)) / scale
    return mseq

def random_clip(mseq, w=INPUT_WIDTH):
    if mseq.shape[1] >= w:
        start = random.randint(0, mseq.shape[1] - w)
        mseq = mseq[:, start:start + w]
    else:
        left = random.randint(0, w - mseq.shape[1])
        right = w - mseq.shape[1] - left
        zeros_padding1 = np.zeros(shape=(mseq.shape[0], left))
        zeros_padding2 = np.zeros(shape=(mseq.shape[0], right))
        mseq = np.hstack((zeros_padding1, mseq, zeros_padding2))
    return mseq

def clip(mseq, w=INPUT_WIDTH):
    if mseq.shape[1] >= w:
        mseq = mseq[:, :w]
    else:
        zeros_padding = np.zeros(shape=(mseq.shape[0], w - mseq.shape[1]), dtype=np.float32)
        mseq = np.hstack((mseq, zeros_padding))
    return mseq

class ECGTransform:
    def __init__(self, train=False, w=INPUT_WIDTH):
        self.train = train
        self.w = w

    def __call__(self, mseq):
        mseq = normalize(mseq)
        if self.train:
            mseq = random_clip(mseq, self.w)
        else:
            mseq = clip(mseq, self.w)
        return mseq.astype(np.float32)

class ECGDataset(Dataset):
    def __init__(self, df, ecg_dir, patient_ids=None, transform=None, target_transform=None):
        self.ecg_labels = df
        self.ecg_dir = ecg_dir
        self.patient_ids = patient_ids  # must match df (can supply e.g. df.patient_id)
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.ecg_labels)

    def __getitem__(self, idx):
        ecg_path = os.path.join(self.ecg_dir, self.ecg_labels.path.iloc[idx])
        d = loadmat(ecg_path)
        ecg_data = np.asarray(d['val'], dtype=np.float32)
        label = np.asarray(self.ecg_labels.iloc[idx, 2:], dtype=np.float32)
        if self.transform:
            ecg_data = self.transform(ecg_data)
        if self.target_transform:
            label = self.target_transform(label)
        if self.patient_ids is None:
            return ecg_data, label
        patient_id = self.patient_ids[idx]
        return ecg_data, patient_id, label

def dataloader(df, ecg_dir, patient_ids=None, train=False, sampler=None, device="cuda", batch_size=256, input_width=INPUT_WIDTH):
    return DataLoader(
        ECGDataset(df, ecg_dir, patient_ids=patient_ids, transform=ECGTransform(train, input_width)),
        batch_size=batch_size,
        pin_memory=(True if device == 'cuda' else False),
        shuffle=(train if sampler is None else False),
        sampler=sampler
    )

