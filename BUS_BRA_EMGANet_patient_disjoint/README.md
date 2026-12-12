# BUS-BRA segmentation dataset metadata

This folder documents the case-disjoint BUS-BRA partition and preprocessing used for EMGANet segmentation. **Prepared images and masks are not included.** Obtain the original [BUS-BRA dataset](https://doi.org/10.5281/zenodo.8231412) under its usage terms.

## Frozen partition

| Split | Images | Cases |
|---|---:|---:|
| Training | 1,312 | 744 |
| Validation | 286 | 161 |
| Test | 277 | 159 |
| Total | 1,875 | 1,064 |

All images of a case remain together. Cases were stratified by their maximum BI-RADS label, ordered within each stratum by the SHA256 digest of `123:<Case>`, and allocated approximately 70%/15%/15% using largest remainders. `validation_summary.json` records the exact algorithm and allocations; `case_assignments.csv` preserves the resulting membership. This is a project-specific holdout split rather than the official BUS-BRA cross-validation folds. The classifier dataset uses the same cases in each partition.

## Files

- `manifest.csv`: complete metadata and source/prepared paths, dimensions and SHA256 checksums.
- `train.csv`, `val.csv`, `test.csv`: split-specific manifest rows.
- `case_assignments.csv`: frozen case-to-split mapping.
- `source_checksums.json`: original source file fingerprints.
- `validation_summary.json`: preparation environment, partition statistics and integrity checks.

`ID` is the image identifier; `Case` is the case identifier. These correspond to the classification exports and can be used for joining results. Source BI-RADS labels are preserved per image; the maximum case label is used only for split stratification.

## Image and mask preparation

The experiment used these deterministic transformations:

1. Read each original image and its corresponding lesion mask.
2. Convert the ultrasound image to RGB and resize it to 256×256 with bilinear interpolation.
3. Resize the grayscale binary mask to 256×256 with nearest-neighbor interpolation and encode background/lesion as 0/255.
4. Save matching BMP image/mask files using the manifest's destination paths.

No lesion cropping or offline augmentation was performed. Actual source file dimensions govern resizing; source CSV width/height and bounding boxes are retained as metadata and should not be interpreted as prepared-image coordinates.

Expected layout, for each of `train`, `val` and `test`:

```text
BUS_BRA_EMGANet_patient_disjoint/
├── manifest.csv
├── train.csv
├── val.csv
├── test.csv
├── ... other metadata ...
└── train/
    ├── img/bus_0003-l.bmp
    └── mask/bus_0003-l.bmp
```

Paths in `images` and `masks` are relative to this folder. Original `source_image` and `source_mask` paths are relative to a project directory containing `BUSBRA/`. Training/evaluation accept this folder through `--data-root` once all prepared files are supplied.

## Reproducibility scope

The standalone script used to create the initial prepared segmentation dataset was not retained. The split assignments, source/prepared checksums and preparation specification are retained, but this metadata-only folder is **not a turnkey dataset reconstruction utility**. Recreated files must be checked against the manifest; matching dimensions alone does not establish byte-identical reconstruction.

`EMGANet_BUS_BRA/med_seg/busbra_data.py` validates already-prepared data and constructs training selections. Its `prepare` command selects a demo subset; it does not build these resized image/mask files from original BUS-BRA data.

At runtime the existing segmentation loader applies paired training augmentation; validation/test use deterministic transforms. Images are float tensors retaining the raw 0–255 scale, rather than ImageNet-standardized inputs. Mask targets are converted to class indices 0/1. Evaluation is performed at 256×256.

## Citation and terms

W. Gómez-Flores, M. J. Gregorio-Calas, and W. C. de Albuquerque Pereira, “BUS-BRA: A breast ultrasound dataset for assessing computer-aided diagnosis systems,” *Medical Physics*, vol. 51, no. 4, pp. 3110–3123, 2024. [doi:10.1002/mp.16812](https://doi.org/10.1002/mp.16812).

Consult the original dataset terms distributed by BUS-BRA (also retained as `../BUS_BRA_Classifier/LICENSE.txt`). Image preprocessing does not replace those terms. See [the project acknowledgements](../Acknowledgements.md) for EMGANet attribution.
