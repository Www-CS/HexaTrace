# HexaTrace

**AIGCTrustDetect 2027 · Track 1 · Multilingual AI-generated text detection**

HexaTrace uses two independently fine-tuned XLM-RoBERTa classifiers. A three-class router identifies fully generated text. A binary specialist distinguishes human originals from texts revised by a language model. The [technical report](technical_report.pdf) explains the architecture, training objective and evaluation.

This repository provides the training, calibration and inference code. To reproduce the workflow, start with the official data and the pinned pretrained encoder. Both fine-tuned checkpoints are created locally.

## Repository layout

| Path | Purpose |
| --- | --- |
| [prepare.py](prepare.py) | Verify the official data, split groups and select training pairs |
| [train.py](train.py) | Train the router and specialist in separate processes |
| [infer.py](infer.py) | Generate and verify Phase 2 predictions |
| [src/](src/) | Model, tokenization, losses, training loop and routing |
| [scripts/](scripts/) | Stage-specific training, calibration and evaluation |
| [config.yaml](config.yaml) | Shared training settings |

## 1. Set up Python

Run all commands from the repository root in a clean Python 3.11 environment. Full training requires an NVIDIA GPU with native BF16 support. The reference runs used Windows, Python 3.11.18 and an RTX 5060 Laptop GPU with 8 GB of VRAM.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## 2. Prepare the data

Download the official Track 1 files and place them next to `prepare.py`. Preserve the original bytes, including line endings.

| File | Source | Use |
| --- | --- | --- |
| `train.json` | [Official training data v1](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-training-v1) | Training, model selection and calibration |
| `testp2.json` | [Official Phase 2 data v1](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-phase2-v1) | Final inference only |

```sh
python -u prepare.py
```

This downloads [the pinned XLM-RoBERTa base revision](https://huggingface.co/FacebookAI/xlm-roberta-base/tree/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089) to `work/base`. If you already have this revision, run `python -u prepare.py --base PATH` instead. Preparation saves the resolved encoder path in `work/base.json` for both stages.

Preparation verifies the input and split fingerprints. It keeps the three versions of each document together, assigns 15,360 groups to training and 1,920 to validation, and sets aside 1,920 unused groups. It identifies 1,508 lightly edited training pairs for extra weight in the router loss. The selected group IDs and excluded pairs are stored locally in `work/weights.json`.

## 3. Train and calibrate

```sh
python -u train.py router
python -u train.py specialist
```

Run these commands in order. Both models start from the same pretrained encoder with new classification heads. A message about newly initialized classifier weights is expected. [config.yaml](config.yaml) contains the shared settings and the router batch configuration. [train_router.py](scripts/train_router.py) keeps groups together and calls the original [training loop](src/training/trainer.py) with [weighted cross-entropy](src/weighting.py) and a [triplet loss](src/triplets.py). [train_specialist.py](scripts/train_specialist.py) uses only human and refined texts. It sets a microbatch of four with eight accumulation steps and uses the same training loop.

To check the data, gradients and GPU before training, run `python train.py router check` after preparation. Run `python train.py specialist check` after the router has finished. Both checks require native CUDA BF16. Each stage also accepts `pilot` for a short trial using a temporary output directory.

| Stage | Training texts | Checkpoint selection | Reference step |
| --- | ---: | --- | ---: |
| Router | 46,080 | Three-class Macro-F1 on all validation groups | 3,840 |
| Specialist | 30,720 | Three-class Macro-F1 with frozen routing and a zero threshold on 960 calibration groups | 1,440 |

The specialist command automatically fits the decision threshold on the calibration groups and reports performance on the other 960 groups. The search covers −4.0 through 4.0 in increments of 0.1. Ties favor the value closest to zero, then the smaller value. Each stage writes a `checkpoint/` directory, `run_config.json`, `training_log.json` and `threshold.json` under `work/router` or `work/specialist`. The router's auxiliary threshold affects only the diagnostic comparison between labels 0 and 2. The final system uses the router only for label 1. [routing.py](src/routing.py) selects the specialist threshold.

Training refuses to overwrite a completed or partial run. To start another run, set the environment variable `HEXATRACE_WORK` to a new directory before preparation and keep it set through verification.

## 4. Predict and verify

```sh
python infer.py check --input testp2.json --replay
python -u infer.py run --input testp2.json
python infer.py verify --input testp2.json
```

The script checks the input and checkpoint fingerprints recorded by the local run. The optional `--replay` check compares saved validation decisions and reruns selected validation texts before processing any test predictions. It processes the models sequentially in FP32. Both use the first 510 content tokens plus two special tokens and dynamic right padding. To use CPU inference, append `--device cpu` to the run command.

1. If the router's highest logit is LGT, return **1** (fully generated).
2. Otherwise, compute the specialist's HLT logit minus its HWT logit. Return **2** (machine-refined) if the difference strictly exceeds the locally calibrated threshold. Return **0** (human-written) otherwise.

The reference threshold was **3.4**. Each decision uses only the current document. IDs preserve input order. The script writes `outputs/predictions/prediction.json` and a local manifest. If the output directory already exists, `run` verifies the existing files. To generate a second output, pass a new `--out PATH` to both `run` and `verify`.

## 5. Reference results

| Evaluation | Texts | Macro-F1 |
| --- | ---: | ---: |
| Calibration | 2,880 | 0.963011 |
| Review | 2,880 | 0.953255 |
| Full validation | 5,760 | 0.958131 |
| Official Phase 1 | 3,000 | 0.8784 |

The router used both validation halves for checkpoint selection. The review score is descriptive. The Phase 1 result is the official development score.

Verification checks all 1,000 ordered IDs, integer labels and the local manifest. It reports byte-level agreement with the original Phase 2 prediction file separately. GPU kernels and library differences can change the selected checkpoints, threshold or labels after retraining, even with seed 42.

**Reference prediction SHA-256**

```text
8aaf5a20f6c018fad5f1cfb7cb65060cd219a03e18f6e3511d7d53c7ca0d7b75
```

Keep competition data, `work/` and `outputs/` local.
