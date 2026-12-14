# Supplementary Pipelines

- `clinical/fit_clinical_firth.R`: training-cohort univariable (`P < 0.05`) Firth logistic regression screening of objective preoperative clinical variables and MELD-based clinical model fitting.
- `semantic/fit_firth.R`: univariable (`P < 0.05`) and multivariable semantic CT Firth regression.
- `radiomics/run_radiomics.py`: 5-fold patient-grouped CV over 9 classifiers (28 configurations; ICC >= 0.75, Z-score, StandardComBat, univariate screening, Spearman pruning, mRMR, grouped 10-fold LASSO CV).
- `radiomics/extraction/`: PyRadiomics extraction script and YAML settings.
- `segmentation/calculate_dice.py`: paired liver segmentation Dice score.
