# Do aggregate privacy checks hide risk to outlier records in synthetic tabular data?

STATS 507 course project (Megha Chaudhari, Austin Qi).

## Reproduce

```bash
pip install -r requirements.txt             # sdv brings PyTorch
python generate.py                          # fit 5 generators x 2 datasets x 5 seeds (~40 min on a laptop CPU)
python evaluate.py main                     # utility, aggregate checks, attacks
python evaluate.py planted                  # planted-leakage test
python make_figures.py                      # tables and figures in results/final/
```

The datasets are downloaded from public GitHub mirrors of UCI Adult and UCI Bank Marketing
(see `data.py`); pass `--data-dir` to use local copies named `adult.csv` and `bank.csv`.
Synthetic datasets are written to `results/synthetic/` (not committed; regenerate with
`generate.py`).

## Files

| File | Purpose |
|---|---|
| `data.py` | Dataset definitions, train/holdout/test/calibration/reference splits, distance encoding |
| `generate.py` | Copy reference, SMOTE-style interpolation, Gaussian copula, CTGAN, TVAE |
| `evaluate.py` | TSTR utility, DCR share and outlier-only DCR share, three membership attacks, three outlier definitions, planted-leakage test |
| `make_figures.py` | Summary tables and report figures |
| `final_report/` | Final report (LaTeX; upload the folder to Overleaf) |
| `midterm/` | Code, results and report from the midterm update (Adult only, 3 seeds) |
