# Spherical storage tank seismic fragility – dataset and analysis code (revised version)

Data and code accompanying: "Benchmarking Machine Learning Surrogates for Seismic Damage and Fragility Assessment of Spherical Storage Tanks" (revision of AJSE-D-26-11130).

## Contents
- `data/dataset.csv` – 696 finite-element analyses (6 tank configurations x 116 ground-motion records): tank parameters, PGA, earthquake type, maximum plastic strain (PEEQ), damage state (DS1-DS5; thresholds 1/2/3/5 % strain).
- `data/im_all.csv` – additional intensity measures per record (Sa,gm(T1), Arias intensity, etc.) used in Section 4.3.
- `data/CHANGELOG.md` – corrections relative to the earlier 720-row version (damage states recomputed with one threshold set, 4 duplicate records removed, PGA corrections).
- `code/` – Python scripts: record-grouped cross-validation, nested cross-validation, leave-one-tank-out, per-class metrics, feature importance, category-wise validation, fragility fitting (MLE) with bootstrap, intensity-measure computation.
- `results/` – output files from which the tables and figures of the manuscript were produced.

## Not included
- Raw ground-motion records (PEER NGA-West2: https://ngawest2.berkeley.edu/; AFAD TADAS: https://tadas.afad.gov.tr/) – redistribution is restricted; download from the sources.
- Abaqus input/output files (Abaqus is licensed software).

## Notes
- Records are identified by position in the analysis order; the six analyses of one record must stay in the same cross-validation fold (see `code/grouped_cv.py`).
- Scripts expect to be run from the repository root; adjust the file paths at the top of each script if needed.
- `code/run_sa*.py`, `code/run_maras.py`, `code/sa.py` compute spectral intensity measures from the raw records and therefore require the raw ground-motion files (not included); their output is provided in `data/im_all.csv`.
