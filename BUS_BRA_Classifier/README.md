# BUS-BRA classifier dataset metadata

This folder records the frozen data partition used to train and evaluate four-class BI-RADS classifiers with ResNet18 and ResNet50. **Ultrasound images and lesion masks are not included.** Obtain the original data from the [BUS-BRA dataset repository](https://doi.org/10.5281/zenodo.8231412), subject to its usage terms.

## Data partition

| Split | Images | Cases | BI-RADS 2 / 3 / 4 / 5 |
|---|---:|---:|---|
| Training | 1,312 | 744 | 388 / 328 / 486 / 110 |
| Validation | 286 | 161 | 88 / 67 / 107 / 24 |
| Test | 277 | 159 | 86 / 68 / 100 / 23 |

All views from a case belong to one partition. The classification partition is identical to the segmentation partition; it was not independently reshuffled. This is a project-specific holdout split, not one of the authors' official cross-validation folds.

## Files

- `manifest.csv`: image-level metadata, relative image/mask paths, labels, dimensions and checksums.
- `train.csv`, `val.csv`, `test.csv`: manifest subsets for each partition.
- `case_assignments.csv`: frozen case membership.
- `provenance.json`: manifest fingerprints, class mapping and source-preservation information.
- `LICENSE.txt`: original dataset usage terms; separate from the classifier code license.

`ID` identifies an image and `Case` identifies its case. BI-RADS labels 2, 3, 4 and 5 map to class indices 0, 1, 2 and 3. Per-image labels are retained even where different views of a case have different labels. Source bounding boxes and dimensions are metadata, not coordinates in a resized classifier input.

## Supplying the image files

The `images` and `masks` CSV fields are relative to this folder. Populate them with **byte-identical copies of the original-resolution source PNGs**, using `source_image` and `source_mask` to identify the corresponding original files. Source paths are relative to a project directory containing the original dataset under `BUSBRA/`.

Expected layout, for each of `train`, `val` and `test`:

```text
BUS_BRA_Classifier/
├── manifest.csv
├── train.csv
├── val.csv
├── test.csv
├── ... other metadata ...
└── train/
    ├── images/bus_0003-l.png
    └── masks/bus_0003-l.png
```

The example shows one training pair; follow the manifest for every image. Original mask filenames may differ from these destination filenames. Do not resize or re-encode the source files when assembling this dataset: the loader checks recorded checksums.

Once all files are present, validate from the repository root:

```bash
python BUS_BRA_Classifier_Multimodel/dataset.py validate --data-root BUS_BRA_Classifier
```

The code's historical `prepare` command expects the original working-project folder name `BUSBRA_EMGANet_patient_disjoint_2026-11-06`; it is not an automatic builder for this renamed metadata-only repository layout. The validation and training interfaces accept an explicit `--data-root`.

## Processing in the classifier

Preprocessing happens at runtime in `BUS_BRA_Classifier_Multimodel/transforms.py`:

- **Whole-image:** resize the full grayscale image to 224×224, replicate it into three channels, scale and apply ImageNet normalization.
- **ROI:** crop the original image using the mask plus a 10-pixel margin, contrast-stretch, pad and resize, then construct channels containing ROI appearance, masked ROI appearance, and the binary mask.

Training adds paired geometric augmentation and grayscale brightness/contrast changes. Validation and test omit random augmentation. ROI training uses GT masks; predicted EMGANet masks are used in a separate evaluation condition. ResNet18 and ResNet50 share the same input-processing pipeline.

## Citation

W. Gómez-Flores, M. J. Gregorio-Calas, and W. C. de Albuquerque Pereira, “BUS-BRA: A breast ultrasound dataset for assessing computer-aided diagnosis systems,” *Medical Physics*, vol. 51, no. 4, pp. 3110–3123, 2024. [doi:10.1002/mp.16812](https://doi.org/10.1002/mp.16812).

See also [the project acknowledgements](../Acknowledgements.md).
