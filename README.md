# HiLa SpanishBCBL sample

This private repo holds the seed-0 BCBL encoder, its yaml, one checkpoint, and 8 validation trials. The recordings themselves stay on Hugging Face.

The dataset is SpanishBCBL (DECOMEG), the public Meta Brain2Qwerty MEG release.

- Hugging Face: `bcbl190626/SpanishBCBL`
- Data license: CC BY-NC 4.0

## What is in this folder

- `c_bcbl_testinfo/model.py` and `c_bcbl_testinfo/data.py` are the encoder.
- `c_bcbl_testinfo/a_configs/info5_seed0.yaml` is the saved seed-0 config. `paths.root` is `.`.
- `checkpoints/best_checkpoint.pth` is the best checkpoint from run `t28_ep75_rerun_seed0` (261 MB, Git LFS).
- `a_data/SpanishBCBL/processed/val_trials_sample.npz` holds 8 validation trials (310 windows) from the Brain2Qwerty sentence val split.
- `a_data/SpanishBCBL/neuromag306_pos_3D.csv` is the sensor position file named in the yaml.

The yaml still points `data.window.cache_npz` at `a_data/SpanishBCBL/processed/brain2qwerty_v1_window.npz`. That full cache is not in this repo. The sample file is for a load check.

## Download the public MEG files

From this folder:

```bash
python scripts/download_spanishbcbl.py
```

That command downloads subject S1 into `a_data/SpanishBCBL/`. Pass `--subject S1 S2` to download more subjects. Pass `--list` to print the subject map.

Build the window cache after the download if you want to train. Training reads the full cache path in the yaml.

## Citation

Lévy et al., Nature Neuroscience, 2026. DOI: `10.1038/s41593-026-02303-2`.
