# Private input specification

Raw imaging and clinical data cannot be released due to institutional ethics approval. For authorized local reproduction, place private inputs under `../clean_data` (outside the Git repository). Never commit clinical tables, CT volumes, masks, patient identifiers, split files, per-record feature tables, or unsanitized `.rds` model objects.

| File | Required fields |
| --- | --- |
| `splits/patient_split.csv` | Unique string `case_id`, grouping key `patient_group`, binary `label`, `set` (`support` = training; `query` = test) |
| `splits/support_5fold_cv.csv` | Each training record once with `case_id`, `patient_group`, `label`, and `fold` (1 to 5); patients cannot span folds |
| `clinical/clinical_features_source.csv` | `ID`, `label`, `group`, and de-identified preoperative clinical variables including `meld` |
| `semantic/semantic_features_source.csv` | `ID`, `label`, `Cholestasis`, `Hepatic artery patency`, `Portal or hepatic vein thrombosis`, `Focal liver lesion`, `Hepatic abscess`, `Wedge shaped hypodensity` |
| `radiomics/scanner_metadata.csv` | `ID`, `manufacturer` |
| `radiomics/reader1_all_features.csv`, `radiomics/reader2_all_features.csv` | `ID` followed by the 1,106 [radiomic features](../supplementary/radiomics/inputs/feature_dictionary.csv) |
| `features/mil16_resnet34_slices.npz` | String `case_id`, `embeddings` `[N, 16, 512]`, `slice_z` `[N, 16]`, zero-based `largest_slot` `[N]` |
| `features/3d_resnet34_imagelevel_pretrained_gap_features.csv` | `case_id` and 512 global-average-pooled features |

Use a consistent study key across files. The semantic script converts `Portal or hepatic vein thrombosis` to venous patency. Single-slice 2D features are taken from the `largest_slot` index in each 16-slice bag.
