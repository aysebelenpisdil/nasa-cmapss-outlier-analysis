"""
Statistical analysis on cleaned NASA C-MAPSS sensor data.
Computes central tendency and dispersion metrics using manual formulas.
"""

import pandas as pd

from src.outlier_removal import compute_percentile


def calculate_statistics(dataframe, columns):
    """
    Compute central tendency (mean, median, mode) and dispersion
    (range, mean absolute deviation, variance, std dev, CV, IQR) per column.
    """
    results = []

    for col in columns:
        values = dataframe[col].dropna().tolist()
        n = len(values)

        if n == 0:
            results.append({"Sensor": col})
            continue

        sum_val = 0
        for v in values:
            sum_val += v
        mean_val = sum_val / n

        min_val = values[0]
        max_val = values[0]
        for v in values:
            if v < min_val:
                min_val = v
            if v > max_val:
                max_val = v

        range_val = max_val - min_val

        squared_diff_sum = 0
        abs_deviation_sum = 0
        for v in values:
            squared_diff_sum += (v - mean_val) ** 2
            abs_deviation_sum += abs(v - mean_val)
        variance = squared_diff_sum / n
        mean_abs_deviation = abs_deviation_sum / n

        std_deviation = variance ** 0.5

        cv = (std_deviation / mean_val) * 100 if mean_val != 0 else 0

        q1 = compute_percentile(values, 25)
        q3 = compute_percentile(values, 75)
        iqr = q3 - q1

        sorted_values = sorted(values)
        if n % 2 == 1:
            median_val = sorted_values[n // 2]
        else:
            median_val = (
                sorted_values[n // 2 - 1] + sorted_values[n // 2]
            ) / 2

        frequencies = {}
        for v in values:
            frequencies[v] = frequencies.get(v, 0) + 1
        max_freq = 0
        mode_val = None
        for v, f in frequencies.items():
            if f > max_freq:
                max_freq = f
                mode_val = v

        results.append({
            "Sensor": col,
            "Mean": round(mean_val, 4),
            "Median": round(median_val, 4),
            "Mode": round(mode_val, 4) if mode_val is not None else None,
            "Range": round(range_val, 4),
            "Mean Abs Dev": round(mean_abs_deviation, 4),
            "Variance": round(variance, 4),
            "Std Dev": round(std_deviation, 4),
            "CV (%)": round(cv, 4),
            "Q1": round(q1, 4),
            "Q3": round(q3, 4),
            "IQR": round(iqr, 4),
            "Min": round(min_val, 4),
            "Max": round(max_val, 4),
            "Clean Observations": n,
        })

    return pd.DataFrame(results)


def write_results_to_file(
    file_path,
    sensor_columns,
    bounds_dict,
    df_original,
    df_cleaned,
    statistics_table,
):
    """
    Write outlier details and statistics table to output file.
    """
    with open(file_path, "w", encoding="utf-8") as f:
        f.write("=" * 90 + "\n")
        f.write("SENSOR-WISE OUTLIER DETAILS\n")
        f.write("=" * 90 + "\n")

        for col in sensor_columns:
            bounds = bounds_dict[col]
            values = df_original[col].dropna().tolist()
            n = len(values)

            lower_outliers = [v for v in values if v < bounds["lower_bound"]]
            upper_outliers = [v for v in values if v > bounds["upper_bound"]]
            total_outliers = len(lower_outliers) + len(upper_outliers)
            ratio = (total_outliers / n) * 100

            f.write(f'\n{"─" * 60}\n')
            f.write(f"  {col}\n")
            f.write(f'{"─" * 60}\n')
            f.write(f'  Q1            : {round(bounds["q1"], 4)}\n')
            f.write(f'  Q3            : {round(bounds["q3"], 4)}\n')
            f.write(f'  IQR           : {round(bounds["iqr"], 4)}\n')
            f.write(f'  Lower Bound   : {round(bounds["lower_bound"], 4)}\n')
            f.write(f'  Upper Bound   : {round(bounds["upper_bound"], 4)}\n')
            f.write(f"  Lower Outliers: {len(lower_outliers)} count\n")
            f.write(f"  Upper Outliers: {len(upper_outliers)} count\n")
            f.write(
                f"  Total Outliers: {total_outliers} / {n}  "
                f"(%{round(ratio, 2)})\n"
            )

            if total_outliers > 0 and total_outliers <= 30:
                if lower_outliers:
                    f.write(
                        f"  Lower Values  : "
                        f"{sorted(round(v, 4) for v in lower_outliers)}\n"
                    )
                if upper_outliers:
                    f.write(
                        f"  Upper Values  : "
                        f"{sorted(round(v, 4) for v in upper_outliers)}\n"
                    )
            elif total_outliers > 30:
                if lower_outliers:
                    sample_lower = sorted(
                        round(v, 4) for v in lower_outliers
                    )[:10]
                    f.write(f"  Lower Values  : {sample_lower} ... (first 10)\n")
                if upper_outliers:
                    sample_upper = sorted(
                        round(v, 4) for v in upper_outliers
                    )[-10:]
                    f.write(f"  Upper Values  : ... {sample_upper} (last 10)\n")

        f.write(f'\n{"=" * 90}\n')

        total_nan = df_cleaned[sensor_columns].isna().sum().sum()
        total_cells = df_cleaned[sensor_columns].size
        f.write("\nPREPROCESSING SUMMARY\n")
        f.write(f'{"─" * 60}\n')
        f.write(f"  Cells converted to NaN : {total_nan}\n")
        f.write(f"  Total sensor cells    : {total_cells}\n")
        f.write(
            f"  NaN ratio              : "
            f"%{round(total_nan / total_cells * 100, 2)}\n"
        )

        f.write(f'\n{"=" * 90}\n')
        f.write("STATISTICS TABLE (On Clean Data)\n")
        f.write("─" * 90 + "\n")
        f.write(
            "Central Tendency : Mean, Median, Mode\n"
        )
        f.write(
            "Central Dispersion: Range, Mean Abs Dev, "
            "Variance, Std Dev, CV (%), IQR\n"
        )
        f.write("=" * 90 + "\n\n")

        for _, row in statistics_table.iterrows():
            f.write(f'{"─" * 60}\n')
            f.write(
                f"  {row['Sensor']}  "
                f"(Clean Observations: {row['Clean Observations']})\n"
            )
            f.write(f'{"─" * 60}\n')
            f.write("  [Central Tendency]\n")
            f.write(f"    Mean               : {row['Mean']}\n")
            f.write(f"    Median             : {row['Median']}\n")
            f.write(f"    Mode               : {row['Mode']}\n")
            f.write("  [Central Dispersion]\n")
            f.write(f"    Range              : {row['Range']}\n")
            f.write(f"    Mean Abs Dev        : {row['Mean Abs Dev']}\n")
            f.write(f"    Variance            : {row['Variance']}\n")
            f.write(f"    Std Dev             : {row['Std Dev']}\n")
            f.write(f"    CV (%)              : {row['CV (%)']}\n")
            f.write(f"    Q1                  : {row['Q1']}\n")
            f.write(f"    Q3                  : {row['Q3']}\n")
            f.write(f"    IQR                 : {row['IQR']}\n")
            f.write(f"    Min                 : {row['Min']}\n")
            f.write(f"    Max                 : {row['Max']}\n")
            f.write("\n")

        f.write("=" * 90 + "\n")
