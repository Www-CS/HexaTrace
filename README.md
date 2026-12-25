# AIGCTrustDetect 2027 · Track 1

We use two fine-tuned XLM-RoBERTa models to distinguish human-written, machine-generated and machine-refined text across languages. The [technical report](technical_report.pdf) describes the training data, model selection and threshold calibration. Prediction reproduction starts from two fixed checkpoints. No training or validation files are needed.

## 1. Set up the environment

Use Python 3.11 in a clean environment. Run the following commands from the directory that contains `infer.py`. The reference system used Windows, Python 3.11.18, PyTorch 2.8.0+cu128 and an NVIDIA GeForce RTX 5060 Laptop GPU with 8 GB VRAM.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

For CPU inference, install the CPU build of PyTorch 2.8.0 and append `--device cpu` to the run command. Small numerical differences between devices can affect near-threshold decisions.

## 2. Download the inputs

- Get `testp2.json` from the [official Track 1 Phase 2 v1 release](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-phase2-v1). Preserve its original bytes.
- Open **Releases** in this GitHub repository and download the two assets `router.zip` and `specialist.zip` from the model release. Save both next to the script. Each archive includes its own model directory.
- The models were independently fine-tuned from [XLM-RoBERTa base](https://huggingface.co/FacebookAI/xlm-roberta-base/tree/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089). No separate base model download is required.

```sh
python -m zipfile -e router.zip .
python -m zipfile -e specialist.zip .
python infer.py check --input testp2.json
```

The check verifies the input digest, 1,000 unique IDs, both model files and the configuration and tokenizer files. Each model directory should contain `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json` and `sentencepiece.bpe.model`.

## 3. Generate and verify the labels

```sh
python infer.py run --input testp2.json
python infer.py verify --input testp2.json
```

Read `outputs/predictions/prediction.json`. The companion manifest is a local integrity record. An existing output directory triggers verification only. For a fresh run, add the same new `--out` directory to both commands.

The three-class router assigns label 1 when its highest logit is LGT. For all other texts, the binary specialist assigns label 2 if its HLT logit exceeds its HWT logit by more than 3.4, and 0 otherwise. We compute this difference on raw logits. The two stages use FP32, right truncation to 512 tokens including special tokens, and dynamic padding. Each decision uses a single text. IDs are used solely for output alignment.

The reference prediction SHA-256 is

```text
8aaf5a20f6c018fad5f1cfb7cb65060cd219a03e18f6e3511d7d53c7ca0d7b75
```

Compare this value to the digest printed by `verify` for byte-level agreement. The repository excludes competition data and prediction files.
