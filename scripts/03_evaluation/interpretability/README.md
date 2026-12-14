# Model Interpretability

- `radiomics_shap.py`: interventional TreeSHAP on the selected Random Forest model (no CT images required).
- `mil_gradcam.py`: 16-slice attention weights and positive-class Grad-CAM maps (requires normalized CT volumes, masks, and ResNet34 weights).
- `radiomics_texture_maps.py`: axial voxel-wise PyRadiomics texture maps (requires 1-mm resampled CT volumes, masks, and the `radiomics-extraction.txt` environment).

Run from the repository root after model fitting. The first command uses the radiomics model environment; the second requires the imaging dependencies and matching normalized volumes and masks.

```sh
python run_pipeline.py --stage shap
python scripts/03_evaluation/interpretability/mil_gradcam.py --image-dir ../clean_data/normalized/images --mask-dir ../clean_data/normalized/masks
```

For local texture maps use `radiomics_texture_maps.py --help` in the extraction environment. Local feature values are not voxel-level SHAP contributions. Keep all case-level outputs outside the repository.
