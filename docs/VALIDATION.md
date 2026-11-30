# Validation and reference environment

The completed reference run reports COMPLETE, exit code 0, 436 completed task blocks, 8,886 pooled messages, five outer folds, eight worker counts and zero reused compact/baseline blocks. Elapsed time recorded by the launcher: 16,599.54 s (approximately 4 h 37 min). The reference host ran Windows 10, Python 3.13.9 (Anaconda), four physical cores, eight logical cores and approximately 64 GiB RAM. The exact direct package versions captured by the run are in `reference_results/run_info.json`; pandas metadata was null. No complete transitive lock or package-build manifest was captured.

Release preparation checks:

- Verified the original ZIP integrity, both actual dataset SHA-256 values, and all seven executed scientific source SHA-256 values against the reference run signature.
- Reran the original `tests/check_outputs.py` on the full private outputs in a separate local environment: PASS, 8,886 pooled predictions per method, 31 methods, 83 leakage-checked split blocks, thresholds, timing, equivalence and paired statistics. This is an output verification, not a retraining in the reference environment.
- Retained the original full scientific source verbatim. Added standalone public-artifact and synthetic-core checks and corrected release documentation. No estimator, data, equation or timing algorithm was changed.
- Reran `tests/check_protocol.py` on both exact input CSVs in the local environment: 10,553 valid rows, 8,886 pooled rows, all five folds disjoint and covering every pooled observation, overlap-filtered targets of 5,154 and 3,715 rows.
- `tests/check_public_artifact.py` passed (86 SHA-256 entries and all 31 aggregate confusion/metric rows); `tests/check_core.py` passed (synthetic shared sparse branch, seven-score matrix, group isolation and independent arithmetic checks of retained MCDM equations); all source and test modules compiled.
- Public aggregates are copied from the completed run, not generated from the smoke test. Per-message results and raw data are intentionally excluded from the public archive.

The preparation environment is recorded in `requirements-validation.txt` and uses Python and dependency versions different from the reference host (notably scikit-learn 1.8.0 instead of recorded 1.9.0). The smoke software test performed before the reference run used 299 real messages, reduced models, no POS, 186 blocks and exit 0. It was not a scientific experiment. No claim of bitwise retraining equivalence across environments is made.

Limitations: the original historical R2 code was unavailable, the architecture was selected after exploratory analysis on the same two corpora, no third corpus was tested, and the historical exact pandas version was not captured. The inherited code suppresses general classifier convergence warnings; the fixed sparse SVM explicitly checks convergence. Lawful access to exact inputs remains necessary for full independent reproduction.

## Additional pre-publication audit

The seven scientific sources and both input hashes were checked directly against the original completed archive again. All 77 distributed numerical and figure files under `reference_results/` (excluding release documentation and checksum manifests) match the original result files byte-for-byte. The full-output checker passed again on the private predictions. The new integration check completed on 120 fabricated messages, verified outer/inner group separation and exact OOF coverage, exercised the actual `Run.evaluate` implementation, and reproduced identical predictions and OOF scores on local checkpoint replay. It intentionally bypasses the production file-signature constructor, uses reduced estimators and omits POS. The new full-file integrity check and a clean local Git checkout are also verified. The GitHub Actions workflow has been prepared but has not been executed on GitHub.
