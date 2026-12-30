# HATS: Hematopathology Automatic Triaging System

Code for training and evaluating HATS, an attention-based multiple-instance learning (MIL) classifier that
predicts one of ten hematologic diagnostic categories from an H&E whole-slide image and maps the prediction
to a first-round immunohistochemistry panel.

Trained checkpoints: https://huggingface.co/isafa/HATS

No patient data, slide identifiers, embeddings or whole-slide images are part of this repository. De-identified
patch-level embeddings of the development cohort are available from the corresponding author upon reasonable
request for non-commercial research, subject to an institutional data sharing agreement with Memorial Sloan
Kettering Cancer Center.

## What is here

| Path | Purpose |
|---|---|
| `segmentation_extraction_w_trident.py` | Tissue segmentation, patching at 20x and feature extraction with a pathology foundation model (uses TRIDENT) |
| `preprocessing/concatenate_foundation_features.py` | Concatenates the patch features of two foundation models |
| `train_with_synthetic_bags.py` | Training script used for every model in the paper |
| `modules/` | Dataset and patient-level split, gated-attention MIL model, training loop, metrics, case-level aggregation |
| `configs/hats_hoptimus0.json` | The exact training arguments of the ten H-optimus-0 models |
| `run_ten_splits.sh` | Trains the ten models (random states 442 to 451) with those arguments |
| `generate_panel_predictions.py` | Category-to-panel mapping and panel concordance |
| `cohort_v2/train_combined.py` | Re-runs training with the arguments stored in a finished run (used for cross-validation and the loss and class-weighting comparisons) |
| `cohort_v2/score_test_by_scanner.py` | Model loader and split replay used by the evaluation scripts |
| `revision/dump_predictions.py` | Full-slide predictions for every checkpoint and split, and for an external directory of feature files |
| `revision/analysis.py` | Headline metrics, patient-level bootstrap, calibration, deferral, clinical-cohort metrics |
| `revision/make_folds.py` | Ten-fold patient-level cross-validation folds |
| `revision/meanpool_baselines.py` | Mean-pooled logistic regression and k-nearest-neighbour baselines |
| `revision/attention_ablation.py`, `revision/ablation_k3.py` | Attention ablations (top-k patches and proportional) |
| `revision/aggregation_v2.py` | Case-level aggregation methods |
| `revision/deferral_by_class.py` | Confidence-based deferral by category |
| `revision/outside_summary.py` | Summary of the test on slides prepared at outside laboratories |
| `revision/reader_stats_check.py` | Reader study: pair agreement and cluster-robust confidence intervals |
| `revision/make_figures_tables.py`, `revision/make_supp_extras.py`, `revision/compare_arms.py` | Supplementary tables and figures |
| `revision/paper_figures/` | Scripts for the main figures |

## Requirements

Python 3.10 with the packages in `requirements.txt`. Models were trained with PyTorch 2.8 and CUDA 12.8 on
NVIDIA RTX 3090 GPUs (24 GB). Feature extraction needs [TRIDENT](https://github.com/mahmoodlab/TRIDENT) and
access to the foundation model weights (H-optimus-0 for the main model).

```bash
pip install -r requirements.txt
```

## Input data

1. **A slide table** (comma-separated) with one row per slide and the columns
   `slide_name` (file name of the slide, for example `1234567.svs`), `diagnosis` (one of AITL, ALCL, BL, CHL, CLL,
   DLBCL, FL, MCL, MZL, PCN), `MRN` (any patient identifier; used only to keep a patient's slides in one
   partition) and `case_id` (specimen identifier; used for case-level aggregation).
2. **One HDF5 file per slide** in a single directory, named after the slide, with a dataset `features` of shape
   (number of patches, embedding dimension). For H-optimus-0 the embedding dimension is 1,536.

## Training

The ten models in the paper use patient-level 70% / 15% / 15% splits with random states 442 to 451, 15 epochs,
Adam with learning rate 1e-4 and weight decay 0.01, batch size 32, cross-entropy loss without class weights,
dropout 0.4 (0.15 in the attention branch), and at most 10,000 patches per slide during training. Slides with
fewer than 50 patches are excluded. The checkpoint with the highest validation accuracy is kept, and the final
evaluation uses every patch of every test slide.

```bash
bash run_ten_splits.sh /path/to/features /path/to/slides_table /path/to/output 0
```

A single split:

```bash
python train_with_synthetic_bags.py \
    --h5_directory /path/to/features --master_df_path /path/to/slides_table --output_dir /path/to/output/seed_446 \
    --random_state 446 --num_epochs 15 --batch_size 32 --learning_rate 0.0001 --weight_decay 0.01 \
    --val_split 0.15 --test_split 0.15 --dropout 0.4 --attention_dropout 0.15 --latent_dim 128 \
    --min_patches 50 --max_patches 10000 --stratification_bins 5 \
    --phase1_loss_type cross_entropy --phase2_loss_type cross_entropy \
    --enable_val_epoch_sampling --enable_full_slide_final_eval --gpu_device 0
```

Despite its name, `train_with_synthetic_bags.py` does not generate synthetic bags unless
`--enable_synthetic_bags` is given; the paper's models do not use them.

## Evaluation

```bash
# full-slide predictions of the ten models on their validation and test partitions
python revision/dump_predictions.py --runs '/path/to/output/seed_*' --splits val test --gpu 0 --out outputs/dumps

# the same models on a directory of feature files from another cohort
python revision/dump_predictions.py --runs '/path/to/output/seed_*' --splits none \
    --external-h5-dir /path/to/other/features --external-meta /path/to/other/slides_table \
    --external-name outside --tag outside --gpu 0 --out outputs/dumps

# metrics, bootstrap, calibration and deferral
python revision/analysis.py --dumps outputs/dumps --master /path/to/slides_table --out outputs/tables
```

Run any script with `--help` to see its arguments.

## Panel mapping

FL, DLBCL and BL map to one B-cell panel; MZL, MCL and CLL to a second B-cell panel; AITL, ALCL, CHL and PCN
each have their own panel. The mapping and the concordance rules are in `generate_panel_predictions.py`.

## Citation

If you use this code, please cite the HATS paper (reference to be added on publication).

## License

See `LICENSE`.
