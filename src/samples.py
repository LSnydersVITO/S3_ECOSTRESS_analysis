"""
This script processes data by removing rows with empty angles, sampling a fraction of each group,
and concatenating the results into a single dataframe. The processed dataframe is then saved to a pickle file.

Functions:
- remove_angle_empty_rows(df): Removes rows with empty angles from the dataframe.
- create_sample_data(pickle_files, sample_fraction, outpath): Creates a sampled dataframe from the given pickle files and saves it to a pickle file.

Workflow:
1. Load configuration from 'config.json'.
2. Read pickle files specified in the configuration.
3. Sample X% of each group ("S3_time") from the dataframes.
4. Concatenate the sampled dataframes.
5. Drop rows with any NaN values.
6. Remove rows with empty angles.
7. Save the processed dataframe to a pickle file.
"""


import os
import json
import pandas as pd


def remove_angle_empty_rows(df):
    """
    Remove rows with empty angles from the dataframe.

    Parameters:
    df (pd.DataFrame): The input dataframe.

    Returns:
    pd.DataFrame: The dataframe with rows containing empty angles removed.
    """
    original_len = len(df)
    df = df[(df["original_S3_vza"] != 0.0) & (df["original_S3_vaa"] != 0.0) & (df["original_S3_sza"] != 0.0) & (
                df["original_S3_saa"] != 0.0)]
    new_len = len(df)
    print(f"Removed {original_len - new_len} rows with empty angles")

    return df

def create_sample_data(pickle_files, sample_fraction, outpath):
    """
    Create a sampled dataframe from the given pickle files and save it to a pickle file.

    Parameters:
    pickle_files (list): List of paths to the pickle files.
    sample_fraction (float): Fraction of each group to sample.
    outpath (str): Path to save the sampled dataframe.
    """
    total_df = pd.DataFrame()
    for pickle_file in pickle_files:
        dataframe = pd.read_pickle(pickle_file)
        # sample 10% of each group ("S3_time") of the dataframe to reduce the size of the dataframe
        dataframe = dataframe.groupby("S3_time").apply(
            lambda x: x.sample(frac=sample_fraction, random_state=1)).reset_index(drop=True)
        total_df = pd.concat([total_df, dataframe])
    total_df = total_df.dropna()
    total_df = remove_angle_empty_rows(total_df)
    pd.DataFrame.to_pickle(total_df, outpath)


def dataframe_equal_observationpair_pixels(df, random_state=1, number_of_pixels_per_sample=100):
    # group by observation time
    grouped =  df.groupby('S3_time')
    # remove groups with less than 100 observations
    filtered = grouped.filter(lambda x: len(x) >= number_of_pixels_per_sample)
    # create a new dataframe with 100 random samples with replacement from each group
    sampled = filtered.groupby('S3_time').apply(lambda x: x.sample(n= number_of_pixels_per_sample, replace=True, random_state=random_state)).reset_index(drop=True)
    return sampled


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, '..', "config.json")
    with open(config_path, "r") as config_file:
        config = json.load(config_file)
    pickle_files = config.get("pickle_files")
    sample_folder = config.get("sample_folder")

    create_sample_data(pickle_files, 0.001, os.path.join(sample_folder, "small_sample.pkl"))
    create_sample_data(pickle_files, 0.01, os.path.join(sample_folder, "middle_sample.pkl"))
    create_sample_data(pickle_files, 0.1, os.path.join(sample_folder, "large_sample.pkl"))


