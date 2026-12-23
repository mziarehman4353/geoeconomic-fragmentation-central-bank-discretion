# Geoeconomic Fragmentation and Central Bank Discretion

JCLI code and frozen reproduction package

Start with RELEASE_SCOPE_AND_LICENSING.md and the C25 claim ledger. This is an archival reproduction package, not a deployable predictor.

- notebooks/: original recovered stage notebooks, including negative/development stages; duplicates tracked in notebook_receipts.csv.
- frozen_evidence/: exact C25 full, M1A/M1B review, and pinned C25 source bundle containing C17/C23/C24 full plus 25 historical archives. Retain these unchanged.
- reproduction/: original C25, C23, C24 scripts; historical scripts require their own archived inputs; do not run unrestricted notebooks for review.
- publication_figures/: final published-style figures, source tables and renderer. Extract the original figures ZIP to inspect visual files.

## Frozen replay (optional)
Use an isolated Python environment with the archived environment.json in workspace/C17_FULL.zip inside the source bundle as the historical environment record. The figure script imports numpy, pandas, matplotlib, Pillow; the C25 replay imports numpy, pandas, matplotlib. See notebook imports for earlier dependencies; no inferred version pin is presented as original. From the package root, run only if needed:
```sh
python reproduction/run_c25.py --source frozen_evidence/M0H_R4C25_SOURCE_INPUTS.zip --out replay_output --export replay_exports
python publication_figures/JCLI_Figures/generate_figures.py
```
The second command renders from archived extracts. C25 output directory must not exist. No new model fitting is required for manuscript review. Do not load joblib files from untrusted sources. No claim of byte-identical reproduction across environments.

For data and reference access, use the companion Hugging Face and Zotero private packages. See the shared limitations and SHA256SUMS.
