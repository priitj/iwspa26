# User level DP experiments

This repository contains the code for the experiments presented in the paper:

Priit Järv, Tapio Pahikkala, and Antti Airola. 2026. Patient Privacy in Differentially Private Diagnostic Models. In _Proceedings of the 12th ACM International Workshop on Security and Privacy Analytics (IWSPA ’26), June 23–25, 2026, Frankfurt am Main, Germany_.

## Setup

Clone this repository and run

```
pip install -r requirements.txt
```

## Data preparation

The notebooks for [PTB-XL](preproc_ptb.ipynb) and [ISIC](preproc_isic.ipynb) have instructions for downloading and preprocessing the datasets. The default location for the preprocessed files is the `data/` subdirectory.

## Running the experiments

The repository includes [YAML configurations](config/) for the experiments described in the paper. Create a directory to hold the results for one training configuration:

```
mkdir test1
```

The paper Run the experiment with the given configuration:

```
python run_experiment.py --storage=. \
    --experiment-id=0 --model-dir=test1 \
    --config=config/ecg/ptbxl/group_k1_train.yml --train --eval
```

Options explained:
* `--storage=.`  path to the `data/` directory with preprocessed datasets
* `--experiment-id=0`  the experiment number for reproducing the results (0-14 used in the paper)
* `--model-dir=test1`  path to trained models and report files

With these options, the evaluation report is placed in `test1/checkpoint_0_report.tsv`.
