import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import zscore

def show_ecostress_line_pattern_in_distribution(df):
    """
    Create a figure with KDE curves showing the frequency distribution of Ecostress uncertainties.

    Parameters:
    df (pd.DataFrame): The input dataframe.
    """
    # Group the observations by ecostress time
    group = df.groupby('validation_time')
    # Create a figure
    plt.figure(figsize=(10, 6))
    # For each group, plot the KDE of the Ecostress uncertainties
    for name, group in group:
        z_scores = zscore(group['validation_LST_err'])
        outliers = (z_scores) > 2
        filtered_data = group[~outliers]

        plt.hist(filtered_data['validation_LST_err'], bins=100, alpha=0.5, edgecolor='blue', fill=False, width= 0.01, label="filtered data")
        plt.hist(group['validation_LST_err'], bins=100, alpha=0.3, edgecolor='red', fill=False, width= 0.01, label="all data")
        plt.title(f"Frequency distribution of Ecostress LST uncertainty for {name}")
        plt.xlabel('ECOSTRESS LST uncertainty [K]')
        plt.ylabel('Pixel count')
        # sns.kdeplot(filtered_data['validation_LST_err'], common_norm=True, label="filtered data")
        # sns.kdeplot(group['validation_LST_err'], common_norm=True, label="all data")
        # # Display the plot
        plt.legend()
        plt.show()
    # Display the legend
    plt.legend()

def show_lst_difference_distribution(df):
    """
    Create a figure with KDE curves showing the frequency distribution of the difference between S3 and Ecostress LST.

    Parameters:
    df (pd.DataFrame): The input dataframe.
    """
    # Group the observations by ecostress time
    group = df.groupby('validation_time')
    # Create a figure
    plt.figure(figsize=(10, 6))
    # For each group, plot the KDE of the LST differences
    for name, group in group:
        # z_scores = zscore(group['validation_LST_err'])
        # outliers = (z_scores) > 2
        # filtered_data = group[~outliers]
        differences = group['lst_S3hr'] - group['validation_LST']
        plt.hist(differences, bins=100, alpha=0.5, edgecolor='blue', fill=False, width= 0.01, label="filtered data")
        plt.title(f"Frequency distribution of Ecostress LST uncertainty for {name}")
        plt.xlabel('ECOSTRESS LST uncertainty [K]')
        plt.ylabel('Pixel count')
        # sns.kdeplot(filtered_data['validation_LST_err'], common_norm=True, label="filtered data")
        # sns.kdeplot(group['validation_LST_err'], common_norm=True, label="all data")
        # # Display the plot
        plt.legend()
        plt.show()
    # Display the legend
    plt.legend()

def remove_ecostress_line_pattern(df, from_qc = False):
    """
    Remove the Ecostress line pattern from the input dataframe.

    Parameters:
    df (pd.DataFrame): The input dataframe.

    Returns:
    pd.DataFrame: The dataframe with the Ecostress line pattern removed.
    """
    if from_qc:
        new_df = ecostress_qc_screening(df)
        return new_df

    else:
        # Group the observations by ecostress time
        grouped = df.groupby('validation_time')
        # For each group, remove the Ecostress line pattern
        filtered_dfs = []
        for name, group in grouped:
            z_scores = zscore(group['validation_LST_err'])
            outliers = (z_scores > 2)
            filtered_data = group[~outliers]
            filtered_dfs.append(filtered_data)
        new_df = pd.concat(filtered_dfs, ignore_index=True)
        return new_df

def z_score_screening(df, z_score = 2):

    # Group the observations by ecostress time
    grouped = df.groupby('S3_time')
    # For each group, remove the Ecostress line pattern
    filtered_dfs = []
    for name, group in grouped:
        lst_differences = group['lst_S3hr'] - group['validation_LST']
        z_scores = zscore(lst_differences)
        outliers = (abs(z_scores) > z_score)
        filtered_data = group[~outliers]
        filtered_dfs.append(filtered_data)
    new_df = pd.concat(filtered_dfs, ignore_index=True)
    return new_df

def ecostress_qc_screening(df):
    """
    Screen the dataframe for quality control based on the 'validation_QC' bit flag.

    Parameters:
    df (pd.DataFrame): The input dataframe.

    Returns:
    pd.DataFrame: The dataframe with only the best quality pixels retained.
    """
    # the bit flag for the quality control is shown by column 'validation_QC'
    # the bit flag is a 16-bit integer. bit 1&0 determine are the mandatory QA flags of the pixel
    # (00: best quality, 01: nominal quality (striping pattern, possible cloud or low transmittance), 10: cloud, 11: no data)
    # Only the best quality pixels are retained.
    best_quality_mask = (df['validation_QC'].astype(int) & 0b11) == 0b00
    return df[best_quality_mask]

def iqr_screening(df):
    """
    Screen the dataframe for quality control based on the interquartile range.

    Parameters:
    df (pd.DataFrame): The input dataframe.

    Returns:
    pd.DataFrame: The dataframe with only the best quality pixels retained.
    """
    # Group the observations by ecostress time
    grouped = df.groupby('validation_time')
    # For each group, remove the Ecostress line pattern
    filtered_dfs = []
    for name, group in grouped:
        temp_differences = group['lst_S3hr'] - group['validation_LST']
        q1 = temp_differences.quantile(0.25)
        q3 = temp_differences.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1  - 1.5 * iqr
        upper_bound = q3  + 1.5 * iqr
        outliers = (temp_differences < lower_bound) | (temp_differences > upper_bound)
        filtered_data = group[~outliers]
        filtered_dfs.append(filtered_data)
    new_df = pd.concat(filtered_dfs, ignore_index=True)
    return new_df