# Identification of Invasive Fungal Infections Before Liver Retransplantation at CT Using Multiple-Instance Learning

Code and trained model weights for preoperative clinical Firth regression, semantic CT Firth regression, whole-liver CT radiomics, and gated multiple-instance learning (GraftIFINet). The study cohort includes 75 portal venous phase CT records from 69 patients assigned at the patient level to training (n = 50) and internal test (n = 25) cohorts.

## What is included

Due to institutional ethics and patient privacy restrictions, raw CT images, segmentation masks, clinical tables, and patient-level feature tables are not distributed. This repository provides:

- Full source code for preprocessing, modeling, statistical evaluation, and interpretability.
- Sanitized trained model weights for all six models in [weights/trained](weights/README.md), containing no patient identifiers or individual training records.
- Configuration files, PyRadiomics feature dictionary, upstream encoder manifest, reference aggregate metrics, and unit tests.

## Repository structure

```text
GraftIFINet/
├── .github/workflows/
│   └── tests.yml                         # Automated unit test workflow (Python 3.12)
├── configs/
│   └── mil.json                          # Hyperparameters and paths for 2D, 3D, and MIL training
├── data/
│   └── README.md                         # Private input specification (data not redistributed)
├── requirements/
│   ├── imaging.txt                       # NIfTI, MONAI, and torchvision dependencies
│   ├── radiomics-extraction.txt          # PyRadiomics extraction environment (Python 3.9)
│   └── radiomics-model.txt               # Radiomics modeling and SHAP dependencies
├── scripts/
│   ├── 01_preprocessing/
│   │   ├── 01_convert_to_nifti.py        # DICOM/NIfTI conversion to .nii.gz
│   │   ├── 02_resample.py                # 1-mm isotropic resampling (MONAI)
│   │   ├── 03_normalize.py               # Soft-tissue HU windowing and [0, 1] normalization
│   │   └── 04_crop_roi_views.py          # 3D whole-liver ROI cropping (128x128x128) and 2D previews
│   ├── 02_modeling/
│   │   ├── extract_features.py           # Frozen ImageNet ResNet34 16-slice and 2D embeddings
│   │   ├── extract_3d_features.py        # Frozen 3D MedicalNet ResNet34 GAP embeddings
│   │   ├── run_mil.py                    # 20-round repeated-holdout training (2D, GraftIFINet, 3D)
│   │   └── predict.py                    # Standalone inference using released weights (all 6 models)
│   └── 03_evaluation/
│       ├── summarize_models.py           # Metric aggregation, calibration, Brier, DCA, NRI, and IDI
│       ├── evaluate_models.R             # Paired DeLong AUC comparisons with Holm adjustment
│       ├── install_R_packages.R          # Pinned R package installer (pROC, logistf)
│       └── interpretability/
│           ├── mil_gradcam.py            # GraftIFINet slice attention and Grad-CAM maps
│           ├── radiomics_shap.py         # Interventional TreeSHAP for radiomics Random Forest
│           └── radiomics_texture_maps.py # Voxel-wise axial PyRadiomics texture maps
├── src/fungal_mil/
│   ├── cohorts.py                        # Patient-disjoint cohort and fold boundary validation
│   ├── imaging.py                        # Whole-liver slice selection and 224x224 ROI cropping
│   ├── metrics.py                        # Youden threshold selection and patient-cluster bootstrap
│   └── mil.py                            # Gated-attention MIL architecture and ensemble training
├── supplementary/
│   ├── clinical/fit_clinical_firth.R     # Univariable Firth screening and MELD clinical model
│   ├── semantic/fit_firth.R              # Univariable and multivariable semantic CT Firth model
│   ├── radiomics/
│   │   ├── run_radiomics.py              # Patient-grouped 5-fold CV over 9 radiomics classifiers
│   │   ├── code/                         # ICC(2,1), StandardComBat, and feature selection modules
│   │   ├── extraction/                   # PyRadiomics extraction script and YAML settings
│   │   └── inputs/                       # Feature dictionary (1,106 features) and fixed config
│   ├── segmentation/calculate_dice.py    # Inter-reader 3D liver segmentation Dice evaluation
│   └── data/reference_performance.csv    # Reference internal test metrics across all 6 models
├── tests/
│   ├── check_reproduction.py             # Verify reproduction outputs against reference metrics
│   ├── test_layout.py                    # Repository layout and split-boundary unit tests
│   ├── test_metrics.py                   # Metrics, Youden cutoff, and cluster bootstrap tests
│   ├── test_mil.py                       # Gated MIL forward pass and holdout isolation tests
│   └── test_trained_weights.py           # SHA-256, privacy sanitization, and inference tests
├── weights/
│   ├── manifest.csv                      # Encoder index and SHA-256 checksums for released weights
│   ├── README.md                         # Weight documentation and upstream encoder notes
│   └── trained/                          # Sanitized trained weights for all 6 models
├── pyproject.toml                        # Package metadata and core dependencies
├── requirements.txt                      # Core Python dependencies
└── run_pipeline.py                       # End-to-end reproduction entry point
```

## Install and test without study data

Use Python 3.12 in a clean environment and run commands from the repository root:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Unit tests verify cohort boundary checks, metrics, MIL forward passes, SHA-256 checksums, privacy sanitization of released checkpoints, and synthetic inference across all six trained models.

## Inference on external data with trained weights

Install `requirements/imaging.txt` when running directly from normalized NIfTI CT volumes and liver masks:

```sh
# GraftIFINet (16-slice MIL) directly from normalized CT volumes and liver masks
python scripts/02_modeling/predict.py --model mil16 --image-dir /path/to/images --mask-dir /path/to/masks --output-csv predictions_mil16.csv

# GraftIFINet or 2D ResNet34 from precomputed ResNet34 bag features (.npz)
python scripts/02_modeling/predict.py --model mil16 --features-npz /path/to/bags.npz --output-csv predictions_mil16.csv
python scripts/02_modeling/predict.py --model 2d --features-npz /path/to/bags.npz --output-csv predictions_2d.csv

# 3D MedicalNet linear head from 512 GAP features
python scripts/02_modeling/predict.py --model 3d --features-csv /path/to/features_3d.csv --output-csv predictions_3d.csv

# Whole-liver radiomics Random Forest (requires PyRadiomics features + scanner manufacturer)
python scripts/02_modeling/predict.py --model radiomics --features-csv /path/to/radiomics.csv --scanner-csv /path/to/scanners.csv --output-csv predictions_radiomics.csv

# Semantic CT model (requires Cholestasis and Focal liver lesion binary columns)
python scripts/02_modeling/predict.py --model semantic --features-csv /path/to/semantic.csv --output-csv predictions_semantic.csv

# Clinical model (requires MELD column)
python scripts/02_modeling/predict.py --model clinical --features-csv /path/to/clinical.csv --output-csv predictions_clinical.csv
```

Only load `.joblib` checkpoints from trusted sources. External clinical validation is required before clinical use.

## Reproduce full training with authorized data

Authorized institutional datasets follow the [private input specification](data/README.md) under `../clean_data`. Reproduction outputs are written to `../results/reproduction` outside the repository. R 4.5.2 was used for regression and statistical testing.

```sh
python -m pip install -r requirements/radiomics-model.txt
Rscript scripts/03_evaluation/install_R_packages.R
python run_pipeline.py --device cuda
python tests/check_reproduction.py
```

Use `--rscript` if `Rscript` is not on PATH, `--data-dir` / `--output-dir` for custom paths, and `--stage clinical|semantic|radiomics|mil|summary|evaluation|shap` to run individual stages. See [interpretability notes](scripts/03_evaluation/interpretability/README.md) and [radiomics notes](supplementary/radiomics/README.md).

## Internal test performance

| Test model | AUC |
| --- | ---: |
| Clinical model | 0.662 |
| Semantic CT model | 0.713 |
| Radiomics Random Forest | 0.838 |
| GraftIFINet | 0.882 |
| 2D ResNet34 | 0.794 |
| 3D ResNet34 | 0.471 |

Full test classification metrics and confusion counts are listed in [reference_performance.csv](supplementary/data/reference_performance.csv).

The [MIT license](LICENSE) covers the source code and released trained model parameters. Upstream pretrained encoders remain governed by their respective licenses.
