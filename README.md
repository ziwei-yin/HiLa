# HiLa

HiLa is a magnetoencephalography (MEG) encoder. It decodes keypresses from [SpanishBCBL](https://huggingface.co/datasets/bcbl190626/SpanishBCBL) recordings (Brain2Qwerty / DECOMEG).

The model aligns each subject, mixes MEG channels, and applies a multiband convolution. It then splits one latent vector into three branches:

- **Context** predicts the sentence.
- **Key** predicts the finger.
- **Order** predicts the character position in the word.

This repository contains the seed-0 model, its config, the best checkpoint, and the top 5 trials for S1, S2, and S3. The full MEG recordings stay on Hugging Face.

**Paper:** Lévy et al., *Nature Neuroscience*, 2026. [10.1038/s41593-026-02303-2](https://doi.org/10.1038/s41593-026-02303-2)

**Data:** [`bcbl190626/SpanishBCBL`](https://huggingface.co/datasets/bcbl190626/SpanishBCBL) · CC BY-NC 4.0

## Set up uv

[uv](https://docs.astral.sh/uv/) is the Python package manager for this repository. Python 3.11 or newer is required.

1. Install uv if it is not on your machine:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. Open a terminal in this repository root.
3. Create the environment:

```bash
uv sync --extra cu129
```

This command builds `.venv` from `pyproject.toml` and `uv.lock`. The `cu129` extra installs the CUDA 12.9 PyTorch wheel.

## Download the dataset and build the cache

From the repository root, download the public MEG files and build the window cache:

```bash
uv run python scripts/download_spanishbcbl.py --all --build-cache
```

The download writes MEG files into `data/SpanishBCBL/`. `--build-cache` then writes `data/SpanishBCBL/processed/brain2qwerty_v1_window.npz`. `--all` uses every Brain2Qwerty subject except S13 and S23.

Use one subject when you do not need the full set:

```bash
uv run python scripts/download_spanishbcbl.py --subject S1 --build-cache
```

Print the subject map and exit:

```bash
uv run python scripts/download_spanishbcbl.py --list
```

## Load the checkpoint and run validation

The checkpoint is `spanishbcbl/checkpoints/best_checkpoint.pth`. Git LFS stores this file. The file size is about 261 MB.

1. Check the checkpoint. If the file is a short text pointer, download the real file:

```bash
git lfs install
git lfs pull
```

2. From the repository root, load the checkpoint and score the top 5 trials for S1, S2, and S3:

```bash
uv run python spanishbcbl/validate.py
```

The script uses these defaults:

| Option | Default |
| --- | --- |
| `--config` | `spanishbcbl/configs/3branch_seed0.yaml` |
| `--checkpoint` | `spanishbcbl/checkpoints/best_checkpoint.pth` |
| `--npz` | `data/SpanishBCBL/processed/val_trials_sample.npz` |
| `--batch-size` | `32` |

It loads `model_state_dict` from the checkpoint into the three-branch model. It then scores `val_trials_sample.npz`. That file holds the top 5 trials for each of S1, S2, and S3. The script uses the GPU when CUDA is available. It uses the CPU when CUDA is not available.

The script prints `key_acc`, `order_acc`, and `sentence_acc`. It also prints `checkpoint val_key_acc` from the saved training run.

Pass a flag to use another file. Example:

```bash
uv run python spanishbcbl/validate.py --checkpoint spanishbcbl/checkpoints/best_checkpoint.pth
```
