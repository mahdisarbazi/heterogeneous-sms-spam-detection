# Heterogeneous SMS Spam Detection

Research implementation and reproducibility artifact for a two-branch stacking framework for SMS spam detection. This repository contains the **exact scientific source files from the completed reference experiment**, aggregate results, and scripts to repeat the experiment locally. The manuscript is under review; no acceptance, publication DOI, or independent external validation is claimed.

![Proposed framework](docs/figures/00_proposed_framework.png)

Five base classifiers (random forest, gradient boosting, KNN, Gaussian naive Bayes, MLP) use a compact lexical and engineered representation (up to 511 features). Logistic regression and linear SVM share a sparse word–character TF-IDF representation. A random forest combines seven out-of-fold scores. The sparse SVM uses a sigmoid-transformed margin, not a calibrated probability. See the [textual branch](docs/figures/S01_word_character_branch.png) and [protocol](REPRODUCIBILITY.md).

## Download the datasets

Download the source datasets yourself; raw SMS messages are not redistributed in this repository.

| Dataset | Download page | Required local filename | Valid records |
|---|---|---|---:|
| ExAIS | [Kaggle: ysfbil/exais-sms-dataset](https://www.kaggle.com/datasets/ysfbil/exais-sms-dataset) | `data/ExAIS_SMS_SPAM_DATA.csv` | 4,981 |
| UCI SMS Spam Collection (CSV distribution) | [Kaggle: uciml/sms-spam-collection-dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) | `data/spam.csv` | 5,572 |

The original UCI corpus citation is [DOI: 10.24432/C5CC84](https://doi.org/10.24432/C5CC84). On each Kaggle page, use **Download**, extract the archive and place the corresponding CSV in `data/` without editing its contents. Kaggle may require sign-in or acceptance of its terms. Before installing research dependencies or starting training, run:

```bash
python tests/check_input_files.py
```

This standard-library check validates both files against the SHA-256 hashes from the completed reference experiment. The links identify the cited sources and candidate CSV distributions; the currently downloadable bytes have not been independently verified against the reference files. If a file differs, follow [the data instructions](data/README.md) or contact the authors for lawful access to the exact snapshot. Do not bypass the checksum guard.

## Reference results

Five group-aware outer folds, 8,886 unique normalized messages, with training-only nested tuning of the LR branch. The architecture was fixed for this run after exploratory evaluation of the same corpora.

| Method | Spam F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|
| Proposed framework | 0.8532 | 0.9782 | 0.9290 |
| Conventional stacking | 0.8240 | 0.9681 | 0.9042 |
| Stacking with sparse LR only | 0.8475 | 0.9767 | 0.9248 |
| Word–character LR | 0.8488 | 0.9736 | 0.9171 |
| Word–character SVM (fixed) | 0.8488 | 0.9737 | 0.9204 |
| Word–character SVM (tuned comparator) | 0.8488 | 0.9737 | 0.9204 |
| Blending | 0.8566 | 0.9761 | 0.9237 |


The fixed SVM and tuned SVM are distinct fits; their rounded metrics coincide in this run. The fixed SVM is the one used in the proposed framework.

Full [model comparison](reference_results/tables/01_model_comparison.csv), [cross-source results](reference_results/tables/05_cross_source_results.csv), [feature ablations](reference_results/tables/02_feature_ablation.csv), [imbalance ablations](reference_results/tables/03_imbalance_ablation.csv), [paired tests](reference_results/tables/07_paired_tests.csv), [runtime measurements](reference_results/tables/13_training_scalability.csv), and [all tables and figures](reference_results/README.md) are supplied. Higher F1 is not universal; the compact-branch ablations and the faster standalone linear baselines are retained, including unfavorable outcomes. AUPRC denotes average precision here.

## 1. Verify the public artifact (no data or dependencies required)

```bash
python tests/check_release.py
python tests/check_public_artifact.py
```

The first command checks all distributed files against the release manifest; the second checks the reference snapshot hashes, exact scientific-source identity, aggregate count/metric consistency and reference-run completion. It does not independently retrain or verify per-message predictions.

## 2. Optional data-free integration test

Create and activate a separate Python 3.13 virtual environment. Use the documented validation environment (no spaCy model download required):

```bash
python -m pip install -r requirements-validation.txt
python tests/check_core.py
python tests/check_integration.py
```

Keep this environment separate from the reference environment described below. The integration check exercises the actual outer-evaluation method, inner OOF fitting, seven-score fusion and checkpoint replay on fabricated messages. It uses reduced models and omits POS; it is not evidence of classification performance. GitHub Actions is configured to run integrity and synthetic checks, not the private-data experiment.

## 3. Prepare the reference environment and data

Use Python 3.13.9 where possible; the reference Windows run used the versions recorded in [run_info.json](reference_results/run_info.json). The direct dependencies are in `requirements-reference.txt`. The exact pandas version and complete transitive lockfile were not captured, so this is an observed environment specification, not a fully locked environment. If a recorded version is unavailable on your package index, a different installation may run but is not an exact replay. The alternative local validation environment is documented in [validation](docs/VALIDATION.md) and `requirements-validation.txt`; it is not the original training environment.

```bash
python -m venv .venv
```

Activate it (`.venv\Scripts\activate` on Windows CMD, `source .venv/bin/activate` on Linux/macOS), then:

```bash
python -m pip install -r requirements-reference.txt
python -m spacy download en_core_web_sm
python -c "import spacy; print(spacy.load('en_core_web_sm').meta['version'])"
```

Reference spaCy model: **3.8.0**. Install that exact model if the downloader selects another version. The experimental launcher performs no automatic installations or downloads. A GPU is not required. Install psutil for memory measurements (included in the reference requirements).

Download and verify both CSV files using the instructions at the top of this README and [data/README.md](data/README.md). If the downloaded files fail the checksums, contact the authors to arrange lawful access to the exact research inputs.

```bash
python tests/check_core.py
python tests/check_protocol.py
```

The first command uses only synthetic examples and tests core operations; the second needs the exact corpora. The latter is not an experimental result.

## 4. Repeat the full experiment independently

From a fresh checkout with the data installed:

```bash
python -u src/launch.py --fresh --workers 4
```

Windows: `RUN_FRESH.bat`. `RUN_ALL.bat` is also supported in an empty checkout, but use the same command and worker count when resuming because the checkpoint signature records the fresh flag. All published results are from an independent full run with **zero** reused fit blocks. The public repository does not include a cache. The launcher supports resuming identical interrupted runs. Only resume checkpoints generated by your own trusted local run; joblib serialization is not safe for untrusted files. `--fresh` disables prior-run numerical reuse, not existing local checkpoints. To start from zero use a new checkout. The reference run measured workers 1–8 twice and took approximately 4.6 hours; runtime and results may vary by environment. Fewer detected logical CPUs reduce the measured worker range.

After completion:

```bash
python tests/check_outputs.py --results results
python src/report.py --results results
python src/draw_architecture.py --output results/figures
```

The first command verifies local per-message outputs; the second regenerates tables and plots without refitting; the third regenerates the conceptual figures. `results/` is the local working directory and is not the static `reference_results/` snapshot. The plotting script requires locally generated numerical files; it cannot reconstruct ROC/PR curves from summary CSVs alone. `RUN_SMOKE.bat` or `python src/launch.py --smoke --workers 2` runs a reduced software check **with the exact corpora installed**. It does not produce research evidence (reduced estimators, no POS).

## Repository contents

| Path | Purpose |
|---|---|
| `src/experiment.py` | Main scientific experiment: stacking, tuning, ablations, cross-source transfer, benchmarks |
| `src/r3.py` | Shared feature representations, MCDM equations, classifiers |
| `src/raw_features.py` | Raw lexical, POS, structural and optional network extraction |
| `src/pilot_reference.py` | Corpus loading, grouping, metric utilities; inherited module name |
| `src/report.py` | Tables, statistical tests and experimental figures |
| `src/draw_architecture.py` | Conceptual figures |
| `src/launch.py` | Execution, checkpoints, output checks and result archives |
| `config/` | Protocol and dataset checksums |
| `tests/` | Release integrity, synthetic core/integration, full protocol and full output checks |
| `reference_results/` | Immutable-by-convention reference aggregate results and figures |
| `docs/` | Validation, figure guide and methodology notes |

## Scope and limitations

This is a retrospective, fixed-architecture study. Earlier exploration of these two corpora influenced architecture selection; neither pooled outer folds nor cross-source results are an untouched prospective evaluation. Near-duplicate grouping uses text across the corpus, including target texts for overlap filtering. No third independent corpus is claimed. Grouped intervals and significance tests are conditional on saved predictions and do not fully account for retraining dependence or architecture exploration. Inherited classifiers suppress convergence warnings; the fixed sparse SVM explicitly checks its iteration limit. Exact historical R2 code was not available; conventional stacking is a controlled reconstructed comparator, not a byte-identical historical run. Literature-inspired comparators are controlled method-family proxies. The benchmarks measure single-machine multicore execution, not a distributed cluster or guaranteed service latency.

## Reviewer guide

See [the code-to-method map](docs/METHOD_MAP.md) for the location of the MCDM equations, stacking protocol, comparisons and statistical analysis. See [publication checklist](docs/PUBLICATION_CHECKLIST.md) for the remaining author-side release prerequisites.

## Citation and license

See [CITATION.cff](CITATION.cff) for the software citation. The software is provided under the MIT License; public release requires authorization from the copyright holders. It does not grant rights to the input datasets or third-party dependencies. See [LICENSE](LICENSE) and [DATA_AVAILABILITY](data/README.md).
