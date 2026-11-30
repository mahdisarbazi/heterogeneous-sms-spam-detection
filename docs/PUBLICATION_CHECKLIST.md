# Author-side release prerequisites

The package is prepared for public release, not evidence that publication or permissions have already been completed.

- MIT is the selected software license. Confirm all copyright holders authorize public release of the original software and associated documentation. Dataset and third-party rights are not included in the software license.
- Confirm author names and citation metadata; add the permanent repository URL or DOI only once it exists.
- Check journal policy on public author-identifying repositories if review is anonymized.
- Arrange lawful access to the exact input snapshots or document a checksum-matching reconstruction. Source links alone do not guarantee access to the exact CSVs. Do not post raw SMS, per-message output, logs or checkpoints publicly.
- If available, recover the original pandas version from the reference Python environment; do not guess a version. The archived run metadata is not a complete dependency lock.
- Create a fresh repository from this release, include hidden files, and run both GitHub Actions jobs. The workflow does not upload data, logs or model artifacts.
- Create a fixed release tag `v1.0.0`; cite the actual repository/release URL in the manuscript and reviewer response. An archival DOI may be added after it is minted.

If changing any distributed file before the first release, regenerate `RELEASE_SHA256SUMS.txt` and rerun the checks. Do not edit or regenerate the historical `reference_results/SHA256SUMS.txt` to conceal changes to reference data or scientific sources. If a later scientific modification is required, archive the old release and version the new implementation and experiment separately.
