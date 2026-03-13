"""
Outlier detection and removal utilities for NASA C-MAPSS sensor data.
Uses linear interpolation for percentile computation and 1.5×IQR rule for bounds.
"""

import numpy as np


def compute_percentile(data, percentile):
    """
    Compute percentile via linear interpolation (manual implementation).
    """
    sorted_data = sorted(data)
    n = len(sorted_data)
    position = (n - 1) * (percentile / 100)
    lower_idx = int(position)
    upper_idx = lower_idx + 1
    fraction = position - lower_idx
    if upper_idx >= n:
        return sorted_data[lower_idx]
    return sorted_data[lower_idx] + fraction * (
        sorted_data[upper_idx] - sorted_data[lower_idx]
    )


def compute_bounds(dataframe, sensor_columns):
    """
    Compute Q1, Q3, IQR and lower/upper bounds per sensor using 1.5×IQR rule.
    """
    bounds_dict = {}

    for col in sensor_columns:
        values = dataframe[col].dropna().tolist()

        q1 = compute_percentile(values, 25)
        q3 = compute_percentile(values, 75)
        iqr = q3 - q1

        bounds_dict[col] = {
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower_bound": q1 - (1.5 * iqr),
            "upper_bound": q3 + (1.5 * iqr),
        }

    return bounds_dict


def replace_outliers_with_nan(dataframe, bounds_dict):
    """
    Replace values outside bounds with NaN to maintain dataset shape.
    """
    cleaned_df = dataframe.copy()

    for col, bounds in bounds_dict.items():
        lower_bound = bounds["lower_bound"]
        upper_bound = bounds["upper_bound"]

        cleaned_df[col] = cleaned_df[col].apply(
            lambda x, lb=lower_bound, ub=upper_bound: (
                np.nan if (x < lb or x > ub) else x
            )
        )

    return cleaned_df
