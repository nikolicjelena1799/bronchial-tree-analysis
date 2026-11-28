# bronchial-tree-analysis
# Bronchial tree analysis from chest CT

Code of the Master's thesis *Segmentation and Quantitative Analysis of the Bronchial Tree from Chest CT Scans* (University of Padova, 2026).

The pipeline reconstructs the bronchial tree from a chest CT scan and measures, for every branch, its length and inscribed radius. From these it computes the Poiseuille resistance of the tree and the Murray ratio at every bifurcation.

The repository contains only code. No CT images, segmentation masks or patient data are included.

## Pipeline

```
DICOM series
  -> TotalSegmentator (task lung_vessels)    airway mask, NIfTI
  -> pipeline/pipeline.py                    conversion to model.npz (cubic 0.5 mm voxels)
  -> Airway, stages 2-7                      tree.graphml
  -> analysis/measure_trees.py               lengths, radii, resistance, Murray ratio
  -> analysis/cohort_statistics.py           statistics of the cohort, Monte Carlo
  -> analysis/make_figures.py                figures of the results
```

## Contents

| File | Task |
|---|---|
| `pipeline/pipeline.py` | Organises the DICOM files, runs TotalSegmentator, checks and converts the mask for Airway, runs Airway and checks its output. |
| `analysis/read_ct_resolution.py` | Reads the image geometry (pixel size, slice spacing, number of slices) from the header of each mask. |
| `analysis/measure_trees.py` | Measures lengths, radii, resistances and Murray ratios, and checks each mask and tree. |
| `analysis/cohort_statistics.py` | Computes the statistics of the cohort, by generation and by patient, including the Monte Carlo intervals. |
| `analysis/make_figures.py` | Produces the figures of the results chapter. |
| `analysis/figure_thesis.py` | Produces the figures of the airway graph, the distance transform and the mask projections. |
| `analysis/make_tree_figure.py` | Produces the figure of one airway tree. |
| `tests/test_pipeline.py` | Tests of the conversion and of the tree comparison on synthetic data. |

## Installation

```
pip install -r requirements.txt
pip install TotalSegmentator==2.16.0
```

Airway 0.2.3 is installed from its repository: https://github.com/LiquidFun/Airway. Minor changes were needed to run it with current versions of its dependencies.

## Usage

One case, from the DICOM series to the tree:

```
python pipeline/pipeline.py patient <case_code> --data <airway_folder> --series <dicom_series_folder>
```

or, starting from an existing airway mask:

```
python pipeline/pipeline.py patient <case_code> --data <airway_folder> --mask <mask.nii.gz>
```

Analysis of a folder that contains one subfolder per examination:

```
python analysis/read_ct_resolution.py <data_folder>
python analysis/measure_trees.py <data_folder>
python analysis/cohort_statistics.py <data_folder> --exclude <folder> ...
python analysis/make_figures.py <data_folder> --test <folder_ct_c> <folder_ct_pc> --exclude <folder> ...
```

`--exclude` removes folders from the cohort. `--test` gives the two scans of the test patient, which are shown separately and are not part of the cohort.

Tests:

```
python -m pytest tests
```

## Main parameters

| Parameter | Value |
|---|---|
| Voxel side after conversion | 0.5 mm |
| Radius samples per branch | 11, between 25% and 75% of the branch length |
| Reliability threshold | radius of at least 3 voxels (1.5 mm) |
| Air viscosity | 1.9e-5 Pa s |
| Truncation generation | 4 |
| Monte Carlo iterations | 300 |

## Data protection

Use anonymous codes for all folders and files. Do not add images, masks, trees or result tables to this repository.

## License

MIT
