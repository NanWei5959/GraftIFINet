# Radiomics

From the repository root, install `requirements/radiomics-model.txt` and run `python run_pipeline.py --stage radiomics`. This stage consumes paired feature tables and scanner metadata, not DICOM data. See the [input specification](../../data/README.md).

The candidate grids are defined in `run_radiomics.py` and baseline estimators in `code/feature_selection.py`. The selection thresholds are in `inputs/fixed_configuration.json`. Training uses grouped five-fold cross-validation. Each fold fits ICC filtering, standardization, ComBat, feature selection and model parameters without that fold's validation records. The test cohort is not used for choosing the classifier or threshold.

## Optional extraction

Use a separate Python 3.9 environment with `requirements/radiomics-extraction.txt`. From the repository root run `python supplementary/radiomics/extraction/run_extraction.py`. Default paths are `../clean_data/resampled/images` for 1-mm CT in HU and `../clean_data/segmentations/masks_1`, `masks_2` for liver masks. The default run selects only IDs listed in `../clean_data/splits/patient_split.csv` and checks for all three inputs. Alternatively, pass `--input-root` with folders named `images`, `masks_1`, `masks_2`. Match basenames across directories.

Extraction writes separate reader tables to `../results/reproduction/extracted`. Check the column names against the feature dictionary before supplying them to the model. The optional ICC reporting utility requires a training-only ID file; the modeling pipeline computes ICC within each training fold itself.
