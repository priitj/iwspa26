import numpy as np
from scipy import interpolate
import scipy.signal as signal
import torch
import random

class Spline_interpolation:
    def __init__(self, fs_new, fs_old):
        self.fs_new = fs_new
        self.fs_old = fs_old

    def spliner(self, ind_orig, val_orig, ind_new):
        spline_fn = interpolate.interp1d(ind_orig, val_orig, kind='cubic')
        return spline_fn(ind_new)

    def __call__(self, mseq):
        n_old = mseq.shape[1]
        n_new = int(n_old*self.fs_new/self.fs_old)
        
        T = n_old/self.fs_old
        ind_orig = np.linspace(0,T,n_old)
        ind_new = np.linspace(ind_orig[0],ind_orig[-1],n_new)
        
        mseq_rs = np.zeros([mseq.shape[0], n_new])
        for i, row in enumerate(mseq):
            mseq_rs[i,:] = self.spliner(ind_orig, row, ind_new)
        return mseq_rs

class BandPassFilter:
    def __init__(self, fs, lf=0.5, hf=50, order=2):
        self.fs = fs
        self.lf = lf
        self.hf = hf
        self.order = order
        
    def bpf(self, arr, fs, lf=0.5, hf=50, order=2):
        wbut = [2*lf/fs, 2*hf/fs]
        sos = signal.butter(order, wbut, btype = 'bandpass', output = 'sos')       
        return signal.sosfiltfilt(sos, arr, padlen=250, padtype='even') 
                
    def __call__(self, mseq):
        for i, row in enumerate(mseq):
            mseq[i,:] = self.bpf(row, self.fs, self.lf, self.hf, self.order)
        return mseq    

def set_seed(seed):
    #print(f"Setting seed to {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class KRows:
    def __init__(self, k=1, seed=42):
        self.k = k
        self.rs = np.random.RandomState(seed=seed)

    def __call__(self, df):
        if df.shape[0] <= self.k:
            return df
        else:
            return df.sample(self.k, random_state=self.rs)

def group_df(df, key, k=1, seed=42):
    return df.groupby(key).apply(KRows(k, seed=seed),
                include_groups=False).reset_index(level=[key])

