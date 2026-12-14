# Model weights

All files are indexed in [manifest.csv](manifest.csv) with SHA-256 checksums for released artifacts.

## Included trained models (`weights/trained/`)

Raw CT scans and clinical records cannot be shared due to institutional ethics restrictions. To support external testing and inspection, sanitized trained model parameters from the training cohort (n = 50) are included with no patient identifiers, case records, or cross-validation split indices:

- `trained/MIL16_ResNet34.joblib`: GraftIFINet 20-round gated-attention MIL ensemble (linear head, attention layers, feature scalers, whitened PCAs, and training Youden cutoff).
- `trained/2D_ResNet34.joblib`: Single-slice 2D ResNet34 20-round linear head ensemble.
- `trained/3D_ResNet34.joblib`: Volumetric 3D MedicalNet ResNet34 20-round linear head ensemble.
- `trained/radiomics_random_forest.joblib`: Selected 5-feature Random Forest classifier with frozen Z-score parameters and empirical-Bayes ComBat estimates (`Philips` and `Siemens Healthineers`).
- `trained/semantic_firth.json`: Multivariable Firth logistic regression coefficients (`Cholestasis`, `Focal liver lesion`) and locked Youden cutoff. The raw R `logistf` `.rds` object is omitted because it stores the training design matrix.
- `trained/clinical_firth.json`: Preoperative clinical Firth logistic regression coefficients (`MELD`) and locked Youden cutoff. The raw R `logistf` `.rds` object is omitted because it stores the training design matrix.

Only load `.joblib` checkpoints from trusted sources.

## External frozen encoders (not redistributed)

Upstream pretrained backbones are not redistributed in this repository:

- `torchvision_resnet34_imagenet1k_v1.pth`: torchvision ResNet34 (`IMAGENET1K_V1`). Used by `scripts/02_modeling/extract_features.py`, external CT inference, and Grad-CAM; downloaded automatically by torchvision if absent locally.
- `medicalnet_resnet34_23datasets.pth`: Tencent MedicalNet ResNet34 (`23datasets`). Obtain directly from the upstream repository before extracting 3D embeddings with `scripts/02_modeling/extract_3d_features.py`.
