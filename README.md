# Molecular context-aware Cox modeling of neuronal-glioma expression signatures for survival prediction

**Yitong Yang · Columbia College · COMS 4762: Machine Learning for Functional Genomics**

## Research question

Does a literature-informed 14-gene neuronal-glioma expression signature improve survival prediction beyond clinical and molecular covariates? Does mechanism-informed group regularization or molecular-subtype interaction improve on ordinary ridge regression?

This individual course project implements a censoring-aware Cox estimator with Breslow ties, ridge and group penalties, and mechanism-by-subtype interactions. Matched repeated nested cross-validation compares clinical, molecular, equal-score, ridge, group and interaction models. Frozen TCGA models are evaluated in two CGGA cohorts.

![Study workflow](figures/Final_Fig1_workflow.png)

## Principal findings

| Matched TCGA WHO cohort (n = 478, 113 deaths) | Held-out C-index |
|---|---:|
| Clinical | 0.796 |
| Clinical + equal score | 0.810 |
| Clinical + ridge | 0.823 |
| Clinical + WHO | 0.835 |
| Clinical + WHO + ridge | 0.828 |
| Clinical + WHO + group | 0.830 |
| Clinical + WHO + interactions | 0.828 |

The expression panel added little consistent information after molecular adjustment. Biological grouping did not consistently outperform ordinary regularization. Frozen ridge C-indices were 0.641 and 0.703 in CGGA693 and CGGA325; absolute survival was severely underestimated. This is a retrospective negative result, not evidence of clinical utility or causality.

![Matched model results](figures/Final_Fig2_matched.png)

### Exploratory interpretation

![Kaplan-Meier analysis](figures/kaplan_meier_signature.png)

High signature scores were associated with more favorable pooled survival, but the high-score group was enriched for IDH-mutant tumors. Evidence weakened after IDH stratification. These curves are descriptive, not held-out predictions.

![Gene-level coefficients](figures/gene_coefficients.png)

The coefficient analysis compares the same 15 outer training fits with and without WHO adjustment, including a common ridge penalty sensitivity. IQRs summarize dependent fits, not inferential confidence intervals.

![External calibration](figures/Final_Fig5_calibration.png)

## Repository structure

Start with the notebook or the synthetic-data smoke test. The table maps the analysis components to the existing file paths.

| Component | Path |
|---|---|
| Analysis walkthrough | `ML4FG_Analysis.ipynb` |
| Custom Cox objective, gradient, penalties and concordance | `legacy_week5/cox_core.py` |
| Baseline models and biological group regularization | `legacy_week5/` |
| Molecular adjustment, interaction models and external evaluation | `current/` |
| Additional sensitivity analyses | `legacy_postcolab/` |
| Kaplan-Meier and gene-coefficient analysis | `final_revision_analysis.py` |
| Predictive-model replay | `run_current.py` |
| Primary fit and external bootstrap verification | `verify_primary.py`, `verify_external_bootstrap.py` |
| Report figures and selected aggregate results | `figures/`, `revision_results/`, `current/results/`, `legacy_week5/results/` |
| Pinned environment and synthetic-data test | `requirements.txt`, `smoke_test.py` |

The original directory names are retained to preserve relative imports and compatibility with the archived inputs. Full patient-level inputs and prediction tables are supplied separately with the course report.

## Reproduction

Python 3.12.16 and the pinned numerical dependencies were used for the fresh verification; the archived reference revision used Python 3.13.5. To inspect the estimator on **synthetic data only** (no archive required):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_test.py
```

Exact reproduction of the course results requires the separate `ML4FG_Research_Archive_Verified.zip` (SHA-256 `b5efb2b4f21cc70c6fcd395f4e1cd01d8acc4ce37f8a08b2f113d5748e447078`). It contains the original processed inputs and archived fits. The public checkout supports code inspection and synthetic-data testing; full reproduction uses the separate archive linked in the report. Place the ZIP beside the notebook, install Jupyter if necessary, and open `ML4FG_Analysis.ipynb`. The default notebook runs the revision analyses and displays stored predictive results; enabling `RUN_MODELS` triggers the optional current-model replay. Alternatively, extract the research archive in a separate working directory and run these commands from its `ML4FG_Consolidated_Final` root, after installing the pinned dependencies:

```bash
python final_revision_analysis.py --out ./revision_replay
python run_current.py --workers 2 --output ./predictive_replay
python verify_primary.py --out ./primary_replay --workers 4
python verify_external_bootstrap.py --out ./bootstrap_replay
```

Fresh verification reran all 135 primary outer fits including inner tuning, all 180 additional panel/marker outer fits, frozen external evaluation, 2,000-draw paired grade-stratified bootstrap intervals, and descriptive analyses. The verified archive includes `verify_primary.py`, `verify_external_bootstrap.py`, and `submission_checks/`. The complete upstream raw preprocessing is outside this replay. These checks establish computational reproducibility rather than independent biological validation. Near-tied penalty selection may differ across environments. Aggregate numbers in this repository retain calculation precision; report figures use rounded presentation labels.

## Data sources

- [UCSC Xena](https://xenabrowser.net/datapages/) - TCGA expression, clinical and survival data.
- [Chinese Glioma Genome Atlas](https://www.cgga.org.cn/) - CGGA mRNAseq 693/325.
- Neftel et al., *Cell* (2019), [doi:10.1016/j.cell.2019.06.024](https://doi.org/10.1016/j.cell.2019.06.024).
- Retrospective WHO classification: de Mendonça et al., *Scientific Data* (2025), [doi:10.1038/s41597-025-05117-2](https://doi.org/10.1038/s41597-025-05117-2).

Patient-level expression, survival records, predictions, raw archives and identifiers are not distributed in this repository. Obtain data from the original providers in accordance with their terms. The course report provides the separate archive and processed-data links. No open-source license is specified. Do not commit the verified research ZIP, its extracted workspace, patient-level predictions or executed notebook outputs to this public repository. Clear all notebook outputs before committing.

## Limitations

Retrospective panel development, possible overlap between CGGA cohorts, differing expression quantification and IDH annotations, limited events and proportional-hazards deviations constrain interpretation. Target centering is transductive. Gene coefficients and marker proxies do not establish causal effects or cell fractions. The work is educational research, not a clinical prediction tool.
