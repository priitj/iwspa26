#!/usr/bin/env python

import os
import torch
import pandas as pd
import json
import sulp

from src import seeds, metrics, dp
from src.loop import train, train_uldp, test
from src.dataloaders import ecg, image
from src.models import seresnet, nfnet
from src.utils import group_df

def get_dataloader(config, storage, split_name, seed=1, train=False):
    df = pd.read_csv(os.path.join(storage,
        config["dataset"][split_name]["data_split"]))

    if train:
        priv_mode = config["train"]["priv_mode"]
        if priv_mode == "user":
            key = config["privacy"]["group_by"]
            df = df.sort_values(key)
            patient_ids = df[key]
            sampler = sulp.GroupPoissonSampler(patient_ids.tolist(),
                    config["privacy"]["q"],
                    seed=seed)
        else:
            patient_ids = None
            sampler = None
        if priv_mode == "group":
            k = config["privacy"]["group_k"]
            df = group_df(df,
                    config["privacy"]["group_by"],
                    k=k, seed=seed)
        if priv_mode in ["group", "sample"]:
            # Opacus has hardcoded dependency on dataloader batch size
            batch_size = config["privacy"]["virt_batch_size"]
        else:
            batch_size = config["train"]["batch_size"]
    else:
        batch_size = config["eval"]["batch_size"]
        patient_ids = None
        sampler = None

    dl_type = config["dataset"]["dataloader"]
    if dl_type == "ecg":
        dl = ecg.dataloader(df,
                os.path.join(storage, config["dataset"][split_name]["data_files"]),
                train=train,
                patient_ids=patient_ids,
                sampler=sampler,
                batch_size=batch_size,
                device=device)
    elif dl_type == "image":
        # allow setting reso from .yml
        # this ignores huggingface reso metadata but
        # allows using any model/any reso here
        input_res = image.INPUT_RES
        if train and "train_res" in config["dataset"]:
            input_res = tuple(config["dataset"]["train_res"])
        if not train and "test_res" in config["dataset"]:
            input_res = tuple(config["dataset"]["test_res"])
        dl_type = config["dataset"]["dataloader"]
        dl = image.dataloader(df[["image_id", "melanoma"]],
                os.path.join(storage, config["dataset"][split_name]["data_files"]),
                train=train,
                patient_ids=patient_ids,
                sampler=sampler,
                batch_size=batch_size,
                device=device,
                input_res=input_res)

    return dl

def model_path(model_dir, cp_id):
    if cp_id < 0:  # test run
        cp_str = ""
    else:
        cp_str = f"_{cp_id}"
    return os.path.join(model_dir, f"checkpoint{cp_str}")

def get_model(config, storage, model_dir, device, seed, cp_id, load_cp=False):
    model_type = config["model"]["arch"]
    if model_type == "seresnet":
        model = seresnet.resnet18(seed, 
            config["model"]["version"],
            in_channel=config["model"]["in_channels"],
            out_channel=config["model"]["out_channels"])
    elif model_type == "nfnet":
        model = nfnet.nfnet(seed, config["model"]["version"])
    # XXX: other architectures may use storage + checkpoints to load pretrained
    if load_cp:
        fn = model_path(model_dir, cp_id)
        model.load_state_dict(torch.load(fn + ".bin", weights_only=True))

    return model.to(device)

def save_cp(model, model_dir, cp_id, history=None):
    fn = model_path(model_dir, cp_id)
    torch.save(model.state_dict(), fn + ".bin")
    if history:
        with open(fn + "_hist.json", "w") as f:
            json.dump(history, f)

def setup_optimizer(config, model):
    model_type = config["model"]["arch"]
    if model_type in ["seresnet", "nfnet"]:
        params = model.parameters()

    if config["train"]["optimizer"] == "adam":
        optimizer = torch.optim.Adam(params,
                lr=config["train"]["lr"])
    elif config["train"]["optimizer"] == "sgd":
        optimizer = torch.optim.SGD(params,
                lr=config["train"]["lr"])
    return optimizer

def get_loss(config):
    model_type = config["model"]["arch"]
    if model_type in ["seresnet", "nfnet"]:
        loss_fn = torch.nn.BCEWithLogitsLoss()
    return loss_fn

def run_train(config, storage, model_dir, device, seed, cp_id, resume=False):
    train_dl = get_dataloader(config, storage, "train_split", seed=seed, train=True)
    if "val_split" in config["dataset"]:
        val_dl = get_dataloader(config, storage, "val_split", train=False)
    else:
        val_dl = None

    model = get_model(config, storage, model_dir, device, seed, cp_id, load_cp=resume)
    optimizer = setup_optimizer(config, model)
    loss_fn = get_loss(config)

    priv_mode = config["train"]["priv_mode"]
    if priv_mode in ["sample", "group"]:
        epsilon = config["privacy"]["epsilon"]
        delta = config["privacy"]["delta"]
        if priv_mode == "group":
            k = config["privacy"]["group_k"]
            if k > 1:
                epsilon, delta = dp.group_budget_rev(epsilon, delta, k)
        # use opacus
        if "sigma" in config["privacy"]:
            sigma = config["privacy"]["sigma"]  # allow override
                                                # until tight bound on group DP
                                                # implemented
        else:
            sigma = dp.calc_sigma(
                    epsilon,
                    delta,
                    len(train_dl.dataset),
                    train_dl.batch_size,
                    config["train"]["epochs"])
        dpmodel, dpoptimizer, batchmm = dp.make_private(model, optimizer, train_dl, sigma,
                config["privacy"]["max_grad_norm"],
                phys_batch_size=config["train"]["batch_size"])
        with batchmm as private_dl:
            hist = train(private_dl, dpmodel, loss_fn, dpoptimizer, device,
                    epochs=config["train"]["epochs"], val_dataloader=val_dl)
        hist.update({"epsilon": epsilon, "delta": delta, "sigma": sigma})
    elif priv_mode == "user":
        # use sulp
        z = dp.calc_sigma_q(
                config["privacy"]["epsilon"],
                config["privacy"]["delta"],
                config["privacy"]["q"],
                config["train"]["steps"])
        qN = config["privacy"]["q"] * len(train_dl.dataset)
        print("qN", qN)
        hist = train_uldp(train_dl, model, loss_fn, optimizer,
                z, config["privacy"]["max_grad_norm"], qN, device,
                steps=config["train"]["steps"], val_dataloader=val_dl)
        hist.update({"epsilon": config["privacy"]["epsilon"],
            "delta": config["privacy"]["delta"],
            "sigma": z})
    else:
        # non-private
        hist = train(train_dl, model, loss_fn, optimizer, device,
                epochs=config["train"]["epochs"], val_dataloader=val_dl)

    save_cp(model, model_dir, cp_id, history=hist)

def make_report(config, y_true, y_hat, model_dir, cp_id):
    fn = model_path(model_dir, cp_id)
    auc_score = metrics.auc(y_true, y_hat)
    sensitivity, specificity, support = metrics.recall(y_true, y_hat)
    with open(fn + "_report.tsv", "w") as f:
        metrics.report_all(auc_score,
            sensitivity, specificity, support,
            config["dataset"]["labels"], f)

def run_eval(config, storage, model_dir, device, cp_id):
    test_dl = get_dataloader(config, storage, "test_split", train=False)
    model = get_model(config, storage, model_dir, device, 1, cp_id, load_cp=True)
    loss_fn = get_loss(config)

    y_true, y_hat, test_loss = test(test_dl, model, loss_fn, device)
    make_report(config, y_true, y_hat, model_dir, cp_id)

if __name__ == "__main__":
    import argparse
    import sys
    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="config file", type=str, required=True)
    parser.add_argument("--model-dir", help="relative to checkpoint directory", type=str, required=True)
    parser.add_argument("--train", help="run training", action="store_true")
    parser.add_argument("--eval", help="run evaluation", action="store_true")
    parser.add_argument("--experiment-id", help="experiment id (for random seed)",
            default=-1, type=int)
    parser.add_argument("--storage", help="add prefix to paths in config",
            default=".", type=str)
    args = parser.parse_args()

    try:
        with open(args.config) as f:
            config = yaml.safe_load(f)
    except:
        print("Config file error.")
        sys.exit(1)

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    print("device", device)
    print("using", args.storage, "as storage")
    print("model checkpoint path", args.model_dir)
    seed = seeds.get_seed(args.experiment_id)
    print("random seed", seed)

    if args.train:
        run_train(config, args.storage, args.model_dir, device, seed, cp_id=args.experiment_id)

    if args.eval:
        run_eval(config, args.storage, args.model_dir, device, cp_id=args.experiment_id)

