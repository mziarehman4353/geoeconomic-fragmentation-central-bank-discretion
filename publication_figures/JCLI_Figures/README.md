# JCLI publication figure package

Two multi-panel figures for the manuscript. Insert Figure 1 in the results/evidence section and Figure 2 in the institutional governance discussion. Use FIGURE_CAPTIONS.md to accompany the figures; captions contain all relevant qualifications and panel references. No extra supplementary figures are needed.

## Files
- figures/: each of the two figures in vector PDF, 600-dpi PNG and 600-dpi losslessly compressed TIFF.
- FIGURE_CAPTIONS.md: detailed manuscript captions.
- source_data/: exact verified extracts from the frozen C25 and M1B source archives, including the historical legal matrix and governance protocol informing the conceptual schematic.
- source_receipts.json: archive/member SHA-256 provenance and manifest checks.
- generate_figures.py: self-contained rendering script (Python 3 with matplotlib, pandas, numpy, Pillow); run from any directory. It does not download, train, rescore predictions or perform new inference.
- package_manifest.sha256: SHA-256 checksums of package files (excluding the manifest itself).
- verification.json: export validation.

The graphics are newly assembled visual representations of existing evidence, not new research findings. Figures use a consistent color-accessible scientific palette, labeled panels, vector PDF typography and concise labels. Exact sources are preserved for reviewer inspection. The source evidence is historical/retrospective; the original raw datasets and prediction archives have not been independently replayed in this figure-generation step. Legal holds and deployment restrictions remain unchanged. Consult journal formatting specifications before final typesetting.
