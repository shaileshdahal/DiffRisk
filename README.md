# DiffRisk

This is the official repository of the NeurIPS 2026 accepted paper:

**[DiffRisk: Diffusion Representation Learning with Informative Missingness for Health Risk Prediction](https://openreview.net/pdf?id=Ys3sg1XgsA)**

[[Paper]](https://openreview.net/pdf?id=Ys3sg1XgsA) [[OpenReview]](https://openreview.net/forum?id=Ys3sg1XgsA)

This repository provides the training pipeline for five clinical prediction tasks:

| Task | Type |
|------|------|
| In-Hospital Mortality (IHM) | Binary |
| Decompensation | Binary |
| Phenotyping | Multilabel (25 labels) |
| Length of Stay (LOS) | Multiclass (10 bins) |
| Cardiology (PhysioNet Challenge 2012) | Binary |

---

## Structure

```
├── models/
│   ├── smart.py              # SMART encoder backbone (shared components)
│   ├── mnar_encoder.py       # MNAR-Gated Encoder (proposed)
│   ├── intent_masking.py     # Intent-Driven Masking (proposed)
│   └── scd_diffusion.py      # SCD Score Network (proposed)
├── data/
│   ├── challenge2012.py      # PhysioNet Challenge 2012 loader
│   ├── mimiciii.py           # MIMIC-III loader
│   ├── dataloader.py         # Collate / dataset utilities
│   ├── Challenge2012/        # Preprocessing notebook for C12
│   └── MIMIC-III/            # Preprocessing notebook for MIMIC-III
├── utils/
│   ├── metrics.py            # AUROC / AUPRC / regression metrics
│   └── utils.py              # Seeding, logging
├── main_joint_scd.py         # Joint training entry point
├── run.sh                    # Single run: one seed × one dataset
├── run_all.sh                # Full sweep: 3 seeds × 5 datasets
└── requirements.txt          # Pinned dependencies
```

---

## 1. Installation

```bash
git clone <repo>
cd DiffRisk
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10+ with CUDA-enabled PyTorch is recommended.  
Key dependencies: `torch==2.10.0`, `scikit-learn==1.8.0`, `numpy==2.3.5`, `pandas==3.0.0`.

---

## 2. Data Preprocessing

> **Note:** Preprocessed `.pkl` files are **not included** due to file size constraints.  
> Follow the steps below to generate them before running experiments.

### PhysioNet Challenge 2012 (Cardiology)

1. Download the dataset from https://physionet.org/content/challenge-2012/1.0.0/
2. Place the raw files under `data/Challenge2012/`.
3. Open `data/Challenge2012/preprocess_cardiology.ipynb` and run all cells.
4. The notebook saves the preprocessed `.pkl` file to `data/Challenge2012/`.

### MIMIC-III (IHM, Decompensation, Phenotyping, LOS)

Requires a PhysioNet credentialed account and a signed Data Use Agreement.

1. Download MIMIC-III from https://physionet.org/content/mimiciii/1.4/
2. Place the raw data under `data/`.
3. Open `data/MIMIC-III/preprocess_mimiciii.ipynb` and run all cells.
4. Place the generated `.pkl` files in the corresponding subdirectories:
   - `data/in-hospital-mortality/`
   - `data/decompensation/`
   - `data/phenotyping/`
   - `data/length-of-stay/`

---

## 3. Reproducing Results

Run all experiments (3 seeds × 5 datasets):

```bash
bash run_all.sh [gpu]        # e.g. bash run_all.sh 0
```

Single run example:

```bash
bash run.sh 42 mimic_mortality 0
bash run.sh 42 mimic_decompensation 0
bash run.sh 42 c12 0
```

Results are saved under `./export/seed_<SEED>/<dataset>/scd_joint/`.

---

## 4. Results and Logs

- Best checkpoint: `export/seed_<SEED>/<dataset>/scd_joint/checkpoint-joint.pth`
- Training log: `export/seed_<SEED>/<dataset>/scd_joint/train.log`

---

## Acknowledgements

We thank the authors of the following works for making their code and datasets publicly available.

- *SMART: Towards Pre-trained Missing-Aware Model for Patient Health Status Prediction*  
  https://github.com/yzhHoward/SMART

- *RAINDROP: Graph-Guided Network for Irregularly Sampled Multivariate Time Series*  
  https://github.com/mims-harvard/Raindrop

- *CSDI: Conditional Score-based Diffusion Models for Probabilistic Time Series Imputation*  
  https://github.com/ermongroup/CSDI
