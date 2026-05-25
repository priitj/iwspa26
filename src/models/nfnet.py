import torch.nn as nn
import torch
import timm
from ..utils import set_seed

def setup_eca(model):
    model.final_act = torch.nn.SiLU(inplace=False)
    for param in model.parameters():
        param.requires_grad = False
    for param in model.head.parameters():
        param.requires_grad = True
    for param in model.final_conv.parameters():
        param.requires_grad = True
    return model

def setup_dm(model):
    for param in model.parameters():
        param.requires_grad = False
    for param in model.head.parameters():
        param.requires_grad = True
    for param in model.final_conv.parameters():
        param.requires_grad = True
    return model

ARCH_CONF = {
    "dm" : {"uri": "dm_nfnet_f0.dm_in1k",
             "classif_in": 3072,
             "patch_func": setup_dm},
    "eca" : {"uri": "hf_hub:timm/eca_nfnet_l0",
             "classif_in": 2304,
             "patch_func": setup_eca},
}

def nfnet(seed, arch="eca", **kwargs):
    """NFNet model for finetuning binary classification
    """
    model = timm.create_model(ARCH_CONF[arch]["uri"], pretrained=True)
    set_seed(seed)
    model.head.fc = torch.nn.Linear(in_features=ARCH_CONF[arch]["classif_in"],
            out_features=1, bias=True)
    return ARCH_CONF[arch]["patch_func"](model)

