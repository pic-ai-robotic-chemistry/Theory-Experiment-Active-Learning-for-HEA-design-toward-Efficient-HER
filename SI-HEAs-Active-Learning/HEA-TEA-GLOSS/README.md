# HEA theory–experiment active learning data and analysis

This package accompanies the Au–Cu–Pd–Pt–Ir alkaline hydrogen evolution study. It is a local release candidate, not a claim that every original experiment or optimization run is fully reproducible from the available files.

## Directory map

| Directory | Contents |
|---|---|
| data/experimental | Original screening exports, device and FTIR measurements, audit and sample index |
| data/dft | 18,000 adsorption-site CIF structures, id_prop.xlsx and atom initialization metadata |
| data/recommendations | Recorded recommendation tables; keep nominal aliquots distinct from normalized fractions |
| data/figure_source_data | Current Figure S3 source tables |
| src/active_learning | Supplied Au–Cu–Pd–Pt–Ir implementation, with original package layout |
| analysis/composition_space | Figure S3 and UMAP/heatmap analysis packages |
| analysis/shap | Original SHAP scripts and experimental input |
| analysis/mechanism | MD statistics, representative structures, force benchmarks and charge analysis |
| configs, models | Indexes and current provenance gaps |
| scripts | Reproduction and verification utilities |
| docs | File manifest, figure mapping, data dictionary and unresolved items |

## Reproduction

Create the proposed environment with `conda env create -f environment.yml`. This is not a historical version lockfile.

Run `python scripts/reproduce_s3_statistics.py` to independently recompute the published sampling summaries. Run `python scripts/audit_screening.py` to compare raw electrochemical exports against the SI table values. The scripts write to `data/figure_source_data/recomputed` and `data/experimental` respectively. Run `python scripts/verify_manifest.py` to check the files copied from the source collection.

The figure renderer can be run with `python analysis/composition_space/figure_s3/draw_figure_S3.py`; it also creates a large high-resolution TIFF. The original SHAP analysis can be invoked with `python analysis/shap/SHAP.py`; it is computationally expensive and reports post-selection validation rather than nested validation. Read docs/OPEN_ISSUES.md first. MD scripts retain their original nested folder structure because their relative paths depend on it. Do not treat their historical figure numbers as current manuscript numbers.

## Large files

The accompanying `Large_Data_Archive` is separate from the Git source tree. It contains large UMAP objects and charge-density grids, at matching repository-relative paths. Restore a needed file to its matching path before running an analysis requiring it. The manifest records checksums. A repository DOI and data-archive URL must be added after the authors actually deposit them; none has been invented here.

## Scope and provenance

Original scientific data and code were copied without silent numerical changes. Derived indexes and audit outputs are identified separately. Historical caches, QA renders, superseded Figure S3 packages and alternate-element development code were not selected for the paper repository; their original paths and exclusion reasons remain in docs/file_manifest.csv. The source collection was not deleted or modified.

The supplied instrument text files contain acquisition metadata, including original workstation paths. No credentials are required by the analysis. Authors should review the release package before uploading it. No upload has been performed.

The author-approved code and data licenses and the final repository/archive links remain to be supplied. The associated preprint is DOI 10.26434/chemrxiv.15008410/v1.
