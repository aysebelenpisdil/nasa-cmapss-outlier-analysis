# NASA Predictive Maintenance

Outlier detection and statistical analysis project on the NASA C-MAPSS dataset.

## Dataset

[NASA C-MAPSS — Kaggle](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps)

## File Descriptions

### `src/outlier_removal.py`

Outlier detection and cleaning utilities. The `compute_percentile` function computes percentiles via linear interpolation. `compute_bounds` finds Q1, Q3, and IQR per sensor and defines lower/upper bounds using the 1.5×IQR rule. `replace_outliers_with_nan` marks values outside these bounds as NaN instead of removing them.

### `src/statistics.py`

Computes statistical metrics on cleaned data. The `calculate_statistics` function computes central tendency (mean, median, mode) and dispersion (range, mean absolute deviation, variance, standard deviation, coefficient of variation, IQR) per sensor using manual formulas. The `write_results_to_file` function writes outlier details and the statistics table to `results.txt`.

### `notebooks/01_outlier_detection_and_eda.ipynb`

Main analysis notebook. Workflow: import libraries, load dataset, generate boxplots for 21 sensors and print outlier details, replace outliers with NaN, build statistics table on cleaned data, export cleaned data to `data/processed/` and the report to `results.txt`.

## results.txt Output Structure

The `results.txt` file has two main sections:

1. **Sensor-Wise Outlier Details** — Per-sensor reporting of IQR-based outliers with Q1, Q3, IQR, lower/upper bounds, and outlier counts.

2. **Statistics Table** — After marking outliers as NaN, per-sensor metrics on clean data:
   - **Central Tendency:** Mean, Median, Mode
   - **Central Dispersion:** Range, Mean Absolute Deviation, Variance, Standard Deviation, Coefficient of Variation (CV), Interquartile Range (IQR)
