# Data behind the HiLa figures

The interactive article uses the [ICLR manuscript](https://openreview.net/forum?id=whosb2J6SI), the corresponding plotting records, and a separate tapping checkpoint demonstration. Files in [src/data](src/data) supply the plotted values. The paper’s overview and model schematic are the only full figures shipped as images.

## Figure map

The source names below identify the authors’ analysis records. The website can be built from this repository alone. Readers can use **View data** to inspect the selected measurements.

| Page section | Data file | Source and derivation |
| --- | --- | --- |
| Press decoder | [press.json](src/data/press.json) | A single tapping checkpoint. Trial-time and press-aligned probabilities and observed class frequencies, averaged by participant. |
| Architecture | [layers.json](src/data/layers.json) | The same checkpoint and the 495 reference presses. Root mean square across mixed channels and filter outputs, token-pooling weights and posterior means. |
| Component ablations | [ablation.json](src/data/ablation.json) | Figure 3, Table S2 and `Fig3_ablation/long.csv`. Deltas from the same seed’s matched baseline. |
| Supervision | [decoding.json](src/data/decoding.json) | Table 2 and Table S1. `Table2_test_info/neuron2019_accuracy_fold.csv` and `bcbl_accuracy_seed.csv`. Five objectives × three outputs × 20 paired evaluation units per dataset. |
| Benchmarks | [decoding.json](src/data/decoding.json) | Table 1 for overall scores and sizes. Figures S1–S2 for participant scores, from `participant_finger_acc.csv`, `participant_key_recall_mean.csv` and `participant_key_acc_mean.csv`. |
| Keystrokes | [sentences.json](src/data/sentences.json) | Figure S4, `best_val_sentence.pdf` and `sentence_rank.csv`. Digitized key and position predictions for three published validation sentences. |
| Key map | [keys.json](src/data/keys.json) | Table S8, cross-checked against `table_key_order_breakdown/key_order_breakdown.md`. Counts and five metrics for 27 keys and 40 within-word positions. |
| Transfer | [transfer.json](src/data/transfer.json) | Figure 4 and Table S3. `Fig4_held_out/heldout_ktrial_long.csv` and `heldout_seq_long.csv`. Three seeds averaged within each held-out participant. |
| Latent projections | [projection.json](src/data/projection.json) | Figure 5c–d, from the vector export `branching.pdf` and the class palettes in `b_plot_trial_tsne_all_subjects.py`. |
| Mutual information | [information.json](src/data/information.json) | Figure 5e and conditional analyses. `mi_estimates_long.csv` divided by the relevant label entropies in `y_entropy_bits.json`. |
| Branch probes | [probes.json](src/data/probes.json) | Figure S8 and `latent_probe_summary.csv`. Thirteen split-model settings, nine branch–label pairs and 20 runs. |
| Loss variants | [variants.json](src/data/variants.json) | Figure 5a–b and Table S4. `scores.csv` for β-VAE scores, `all14_advloss_accuracy_long.csv` and the Table 2 fold results for accuracies. |
| Sensor groups and similarity | [sensors.json](src/data/sensors.json) | Figure 6b–d. `pos_2D.csv`, `sensor_ablation_subjectwise_{long,subject_means,region_stats}.csv` and `task_similarity_long.csv`. |
| Sensitivity maps | [gradient.json](src/data/gradient.json), [fields.json](src/data/fields.json) | Figures 6a and S9. Channel estimates and the interpolated fields digitized from `activation_zmean_all_subjects_grid.pdf`. |

## Tapping example

The opening strands are an illustration. The two five-press orders come from recorded labels. The model reads 500 ms at 100 Hz, with 50 samples on 273 channels. Inference used a three-branch checkpoint from seed 0, fold 1. A grouped split was reconstructed on a ten-participant subset. The subset has 40 global sequence IDs, the checkpoint has a 20-class context head and the paper uses 56 sequence classes. The demo therefore shows finger and position outputs only. These outputs do not measure performance on the full study population.

Trials were selected by labels before inference. A trial needed all five fingers, at least 80% overlap at each reference press and five adjacent windows on both sides. The two most widely represented orders contributed 60 and 39 trials from four and three people respectively. Two people contributed to both groups. The scores average trials within each person and then give each person equal weight.

- **Full trial** uses 136 starts in 40 ms steps from the first retained window. The model evaluated 13,464 windows. Overlapping input samples established the elapsed time across 45 skipped steps. Missing starts are omitted and the later windows beyond the common span are excluded. The displayed count changes with time. The initial cursor uses the rounded median reference time.
- **Press aligned** takes the 11 adjacent starts centred on the maximum-overlap window of each trial. Zero is a window start relative to this reference. It does not denote the physiological onset of a press.
- **Layer views** use one aligned window per press and trial. The pooling table normalizes over 15 tokens for each of two heads and 25 steps. The posterior mean map follows the checkpoint’s feature order, with 29 sequence, 19 position and 48 finger dimensions. Selection is shared with the decoder.

## Reading the statistical comparisons

Percentages refer to the displayed outcome. Differences use percentage points (pp). SD is the sample standard deviation. SEM is SD divided by the square root of the number of participants. A participant, a seed and a seed–fold pair are different units. Participant labels are local to their analysis. The website makes no identity link between independent datasets or between the digitized map rows and individual scores.

- **Supervision.** The tapping runs are four seeds × five grouped folds. The typing records are 20 sentence splits. Each output is shown even if it was not directly supervised. The primary task has ten paired, two-sided Wilcoxon signed-rank comparisons per dataset. The reported adjustment uses a running maximum from the smallest sorted p-value. The recomputed column uses the standard Benjamini–Hochberg step-up adjustment with a reverse cumulative minimum. Both use Pratt’s treatment of zero differences. All decisions at 0.05 agree.
- **Differences from the printed tables.** Tapping target-only position averages 15.72% in the fold records and 15.79% in Table 2. The all-shared sequence SD is 1.49 in the records and 1.93 in Table 2. The interactive distributions use the fold records. The full typing model’s key SD is 0.90 in Table 1 and 0.91 in the Table 2 records. The panels preserve their respective sources. Typing records include different training budgets and position-branch widths.
- **Benchmarks.** Overall means and SDs come from Table 1. Participant dots come from separate supplementary summaries, with 14 tapping participants and 19 typing participants. For tapping, overall participant accuracy weights recall by class count. The typing participant plots summarize ten sentence splits. The typing class table separately reports 20 splits. Accuracy uses balanced draws, while recall, precision, false-positive rate and specificity use all test windows. A dash marks an unreported value.
- **Ablation.** Each dot is the change in a seed’s five-fold mean from the matched full model. The p and q values for the finger task are those in Table S2, computed from the 20 paired folds across eight comparisons. They cannot be reconstructed from the four displayed means alone. Additional heads are descriptive.
- **Transfer.** The two modes share the same zero-shot baseline. Nine trial counts and three unseen contexts per mode give 24 conditions. Three pairwise comparisons per condition give the 72-test Benjamini–Hochberg family used for Figure 4. Each point summarizes 14 held-out participants. Gain subtracts the target-only result within each participant. The x-axis uses equal spacing for the tested trial counts.
- **Representations.** Mutual information values use per-dimension estimates normalized by label entropy, with conditional entropy used when finger identity is known. The conditional comparison uses concatenated features and the finger branch from the same split model. Linear probe SDs use four seed means after averaging five folds per seed. Loss comparisons use 20 paired observations, with 12 additional penalties per output in each Benjamini–Hochberg family. Arrows on the site point from the input representation to the label predicted by the adversary.
- **Sensors.** An effect applies to the complete perturbed group. The 11 grey midline sensors lie outside the ten regional tests. Effects are averaged across 20 runs per participant. Each output has ten corrected comparisons. Pearson and cosine coefficients come directly from the analysis table, independently of the digitized maps.

## What can be recovered from a figure

**Sentences.** The three high-scoring validation examples are selected from one participant. Their windows span −200 to +300 ms relative to key onset. The vector plots contain 126 keystrokes, two prediction heads and five ranked candidates per head. Candidate labels, colour, horizontal position and 192 observed-class markers were matched. The recovered first-choice key scores are 23/33, 26/39 and 35/54. The transcription preserves the source text, including the leading space in the second sentence. Probabilities are approximate. The examples illustrate offline decoding.

**t-SNE.** The six panels reuse 6,318 windows each. The 37,908 marks are plotted occurrences. Each panel’s marker centres were recentered isotropically on a 4,096-unit square. Each integer encodes `4096 * x + y`. The original palettes identify 56 sequence, six finger and six position classes. Point order is discarded. Class selections are linked across models. Coordinates have no direct interpretation across separate embeddings.

**Gradient maps.** The supplement provides 14 rows and four losses per row. The map has 272 channels because MRT27 is absent. Sensor centres were registered to the displayed colour fields and read against the −6 to +6 z scale. Of 15,232 channel samples, 94 could not be matched reliably and are stored as null. The background fields use 112 × 112 grids of deflate-compressed colour indices, with zero reserved for missing or outside pixels. The fields preserve the original spatial interpolation and are not independent measurements. No sensor map establishes the location of a cortical source.

## Access

The study uses [Neuron2019](https://doi.org/10.1016/j.neuron.2019.01.018) and [SpanishBCBL](https://doi.org/10.1038/s41593-026-02303-2). A separate [public tapping example](https://doi.org/10.17632/fxbmm66cr6.1) covers only part of the study. For complete data or reproduction materials, contact [Ziwei Yin](mailto:zxy370@student.bham.ac.uk).
