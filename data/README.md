# Data availability and exact input identity

The experiment used the following two author-supplied CSV snapshots. The checksum guard requires exact bytes; matching dataset names or approximate record counts are not sufficient.

| Local filename | Valid rows | SHA-256 |
|---|---:|---|
| `ExAIS_SMS_SPAM_DATA.csv` | 4,981 | `74959bd9aeaa50de8f76fc12a0963162bdcf6245903950ac59f1df991965ebf6` |
| `spam.csv` | 5,572 | `440e6ea9fa825578abfdd7b7932ef8393d72ef86c0c33f64676705ce40b1dfc2` |

## Download instructions

1. Open the [ExAIS SMS dataset on Kaggle](https://www.kaggle.com/datasets/ysfbil/exais-sms-dataset), the distribution cited in the manuscript. Download the archive and extract `ExAIS_SMS_SPAM_DATA.csv` into this directory.
2. Open the [UCI SMS Spam Collection CSV distribution on Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset). Download the archive and extract `spam.csv` into this directory. The canonical UCI citation is [DOI: 10.24432/C5CC84](https://doi.org/10.24432/C5CC84); the UCI archive may use a different file format.
3. From the repository root, run `python tests/check_input_files.py`. No third-party Python packages are required for this check. Both exact hashes must match before training. Then follow the environment setup in the main README and run `python tests/check_protocol.py`.

Kaggle may require authentication. Do not open and resave the CSVs in spreadsheet software, since encoding or line endings may change. The currently downloadable files have not been checksum-verified against the authors' archived inputs. If filenames differ, inspect the source archive and contact the authors if necessary; renaming alone does not establish file identity.

## Upstream corpus references

- **ExAIS SMS Spam:** [original corpus repository](https://github.com/AbayomiAlli/SMS-Spam-Dataset). Onashoga, A. S., Abayomi-Alli, O. O., Sodiya, A. S., and Ojo, D. A. (2015). An Adaptive and Collaborative Server-Side SMS Spam Filtering Scheme Using Artificial Immune System. *Information Security Journal: A Global Perspective*, 24(4–6), 133–145. https://doi.org/10.1080/19393555.2015.1078017. The original repository describes 5,240 collected messages with metadata. It does not establish that its archive is byte-identical to the 4,981-row CSV used in this experiment; a redistribution license for the exact research snapshot has not been verified.
- **UCI SMS Spam Collection:** [UCI dataset 228](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (CC BY 4.0 according to the UCI dataset record). [CSV distribution on Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) is a possible source of the `spam.csv` format, not a checksum-verified match. Cite the original dataset and verify the terms of the exact distribution.

## Reproduction

First try the download instructions above. If the checksum check fails or the sources are unavailable, contact the authors to arrange permitted access to the exact snapshots. After verification, run `python tests/check_protocol.py` from the repository root. The expected checksums are also stored in `config/data_sha256.json`. If a downloaded file fails the checksum, do not rename or silently substitute it, or edit the reference checksums to force the main run. Any alternative corpus/version requires a separately documented protocol and results.

The raw messages, per-message identifiers/labels, per-message hashes, OOF scores, fitted models and private checkpoints are not included in the public release. SMS text can contain personal or identifying information. No dataset license is granted by the repository's software license. The upstream URLs provide provenance, not verified direct access to the exact processed inputs. Full independent reproduction therefore remains conditional on lawful access to those inputs.

The exact-file requirement is intentional but is also a reproducibility limitation: the two checksums alone do not deliver the inputs. A lawful transfer channel or a documented, checksum-matching reconstruction from the upstream datasets must be arranged before claiming unrestricted end-to-end reproducibility. For privacy, never upload the raw files or output archives as GitHub issues, attachments or Actions artifacts.
