# Prepared clinical inputs

Clinical experiments start from the study’s authorized, harmonized splits. Keep the three NPZ files per dataset outside version control. You can also rebuild the split files from the authorized harmonized inputs listed below. Obtain those inputs through the study and CAPE authors under your agreement. Starting with a raw study download requires the upstream harmonization and cohort definitions. The split sizes below count sequences.

| Task | Train / validation / test | Measurements per sequence | Required NPZ fields |
| --- | --- | --- | --- |
| ADNI | 642 / 160 / 200 | 12 visits, 4 biomarkers | `x`, `y`, `mask`, `feat_list` |
| WOMAC and KLG | 3,141 / 737 / 2,367 knees | 7 visits, 27 features | `x`, `WOMAC`, `KLG` |
| ILIADD | 27,999 / 6,140 / 6,140 windows | 10 visits, 34 features | `x`, `y` |

## Rebuild the prepared inputs

Set the source variables to the locations of the authorized inputs. The OAI output serves both WOMAC and KLG. Pass `--data data/oai` when running either task. The ILIADD output still requires the separate authorized initial-mask file for deployment.

```bash
python -m cape.prepare adni --source "$ADNI_HARMONIZED_NPZ" --output data/adni
python -m cape.prepare oai --source "$OAI_COMBINED_NPZ" --output data/oai
python -m cape.prepare iliadd --source "$ILIADD_V3_SPLITS" --output data/iliadd
```

- **ADNI** takes the 1,002-sequence, 41-feature `data_with_orig.npz` in its original order. The original code uses a seed-0 PyTorch CPU generator for two successive 80/20 splits. It first sets aside the test set, then splits the remaining 802 sequences into training and validation. The NumPy implementation reproduces the original CPU permutations.
- **OAI** takes the study’s harmonized 6,245-knee `all_data.npz`. Its row order is 3,141 training knees, then 2,367 test knees, then 737 validation knees. This order belongs to that archive. To start from OAI source tables, the original preparation also requires the authorized KLG and WOMAC outcome sheets, enrollment covariates, visit-specific joint-space width tables and participant split manifests.
- **ILIADD** takes the v3 `train_data.npz`, `val_data.npz` and `test_data.npz` windows with `x_static`, `x` and `y`. The preparation repeats the 26 baseline features across ten visits and appends the eight time-varying features. Missing entries and measured zeros retain their original values. The v2 test file has misaligned baseline rows; use v3.

We compared every prepared model input and label against the archive, including row order, dtype and missing values, across all nine split files. The OAI export includes only the arrays needed for training and evaluation.

## Access and schema

**ADNI.** Obtain authorization through the Alzheimer’s Disease Neuroimaging Initiative. The archived input has 41 named feature columns. The loader retains FDG, AV45, Hippocampus and Entorhinal, in that order. PET features cost 1 and MRI features cost 0.5. Use `y` of shape (N, 12, 1) with three diagnosis classes, and `mask` of shape (N, 12) with 1 for valid diagnoses. [ADNI](https://adni.loni.usc.edu/) · [Terms of use](https://adni.loni.usc.edu/terms-of-use/)

**OAI.** Obtain Osteoarthritis Initiative data through the NIMH Data Archive. WOMAC and KLG use the same prepared arrays and separate models. The original preprocessing groups by participant and knee side at 0, 12, 24, 36, 48, 72 and 96 months. It label-encodes categorical clinical features and min-max scales observed values above zero. The 17 clinical features follow the enrollment sheet order (HISP, RACE, SEX, FAMHXKR, EDCV, AGE, SMOKE, DRNKAMT, DRKMORE, INCOME2, MARITST, BPSYS, BPDIAS, BMI, CEMPLOY, CUREMP, MEDINS). Append radiographic JSW150, 200, 250, 300, lateral JSW700, 750, 800, 850, 900, and MCMJSW. Provide numeric WOMAC and KLG arrays of shape (N, 7). The loader thresholds WOMAC knee pain at 5. It maps positive KLG scores to score minus one and leaves grade 0 at 0. [OAI access](https://nda.nih.gov/oai/)

**ILIADD.** Request authorized access to the Intensive Longitudinal Investigation of Alternative Diagnostic Dimensions data and the corresponding ten-visit windows. Supply the 26 baseline features first and the eight time-varying features last. The loader carries baseline values from the first visit through the window. Use integer class labels 0–2 in `y` with shape (N, 10). Every observed feature costs 1. The initial feature mask depends on the archived embedding seed and α. Supply the authorized `initial_masks.json` beside the split files or pass `--initial-masks FILE`. It maps keys such as `"1/0.01"` to 34-character binary strings in feature order. The source runner used the first row of the corresponding authorized rollout’s `Action` array, reshaped the first 340 entries to (34, 10), and took column zero > 0. These participant-derived masks are restricted inputs. [Dataset description and study reference](https://arxiv.org/html/2507.12412v3#S4.SS1)

Across the tasks, NaN or negative labels mark invalid targets. ADNI also uses its label mask. Missing observations are zero-filled. ADNI and OAI treat zero values as unavailable. ILIADD uses an explicit availability mask, so a measured zero remains observable. On OAI and ILIADD, the archival evaluator ends availability after the last valid test target. Flat network inputs group all visits of one modality together. The loader applies these transformations before fitting and evaluation. [Loader](cape/data.py) · [Per-feature costs and initial observations](configs)
