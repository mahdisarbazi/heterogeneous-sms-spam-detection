# Figure guide

- `00_proposed_framework`: Proposed heterogeneous stacking framework for SMS spam detection. Five classifiers operate on the compact representation with fold-local SMOTE during training; a shared sparse word/character TF-IDF representation supplies logistic regression and linear SVM, contributing two scores. The RF meta-learner receives out-of-fold training scores and combines seven refitted base-model scores at inference. The specialized branch is detailed in the supplementary figure.
- `S01_word_character_branch`: Illustrative word and character n-gram extraction, separate TF-IDF vocabularies, sparse concatenation and the regularized linear LR/SVM classifiers. Examples illustrate candidate tokens before corpus-based filtering, not actual learned vocabulary or weights.
- `01_model_comparison`: Pooled group-aware outer-fold model comparison using spam-class F1, ROC-AUC and average precision.
- `02_feature_ablation`: Feature ablation of the compact branch with a fixed sparse textual branch.
- `03_imbalance_ablation`: Imbalance-treatment comparison within the compact branch of the stacking framework.
- `04_roc_curves`, `05_precision_recall_curves`: Curves computed from pooled outer-fold predictions of the proposed and selected competing models.
- `06_cross_source`: Spam-class F1 for overlap-filtered cross-source evaluation in each transfer direction.
- `07_threshold_tradeoff`: False-positive and false-negative counts across training-calibrated threshold policies, using the same calibration-fit estimator for calibration and outer testing (including the default threshold reference).
- `08_topsis_distribution`, `08_vikor_distribution`: Distributions of fold-local supervised structural scores by observed class.
- `09_parallel_speedup`, `10_training_runtime`, `11_inference_throughput`, `12_memory`: Single-machine benchmark; state exact workload, worker counts, repetition counts, and timing scope from run_info and timing.csv. Range bands indicate observed min–max, not confidence intervals.
- `13_confusion_matrices`: Pooled confusion counts for the proposed framework and standalone word–character LR.

Figure numbering in the manuscript may be assigned later. 
