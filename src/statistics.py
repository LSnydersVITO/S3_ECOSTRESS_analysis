import pandas as pd
from dataframes.sub_dataframes import time_subdfs
import numpy as np


def print_stats(df_in, subset_name=""):
    print(f"statistics for {subset_name}")
    print(f"Number of different acquisition times: {len(df_in['S3_time'].unique())}")
    print(f"Number of total pixels: {len(df_in)}")
    print(f"Number of pixels per acquisition time: {df_in['S3_time'].value_counts()}")
    for s3_time, group in df_in.groupby('S3_time'):
        vza = group['original_S3_vza'].median()
        vaa = group['original_S3_vaa'].median()
        sza = group['original_S3_sza'].median()
        saa = group['original_S3_saa'].median()
        vza_ec = group['validation_vza'].median()
        vaa_ec = group['validation_vaa'].median()
        delta_vza = abs(vza - vza_ec)
        print(f"S3_time: {s3_time} - Median VZA: {vza:.0f}, VAA: {vaa:.0f}, SZA: {sza:.0f}, SAA: {saa:.0f}, vza_ec: {vza_ec:.0f}, vaa_ec: {vaa_ec:.0f}, delta_vza: {delta_vza:.0f}")


def df_time_subset_stats(df):
    # print(f"View zenith angle distribution: {df_in['original_S3_vza'].describe()}")
    # print(f"View azimuth angle distribution: {df_in['original_S3_vaa'].describe()}")
    # print(f"Land cover distribution: {df_in['land_cover'].value_counts()}")
    # print(f"Number of different land cover types: {len(df_in['land_cover'].unique())}")

    print_stats(df, "general")
    time_subdfs_dict = time_subdfs(df)
    for key, value in time_subdfs_dict.items():
        print_stats(value, key)

    return


def df_land_cover_stats(df):
    # All pixels
    print(f"Number of all pixels: {len(df)}")
    print(f"Number of different land cover types: {df['land_cover'].value_counts()}")
    # Pure pixels
    df_pure = df[df['pure land cover pixel'] == True]
    print(f"Number of pure pixels: {len(df_pure)}")
    print(f"Number of different land cover types for pure pixels: {df_pure['land_cover'].value_counts()}")


def general_dataframe_stats(df, save_stats = False):
    print(f"Number of total pixel pairs: {len(df)}")
    total_pixel_pairs = 0
    df_stats= []

    groups = df.groupby(df['S3_time'])

    summer_groups = df[df['S3_time'].str[4:6].isin(['04', '05', '06', '07', '08', '09'])]
    winter_groups = df[df['S3_time'].str[4:6].isin(['10', '11', '12', '01', '02', '03'])]
    print(f"Number of Summer observations {len(df.groupby(summer_groups['S3_time']))}")
    print(f"Number of Winter observations {len(df.groupby(winter_groups['S3_time']))}")

    print(f"Number of different acquisition times: {len(groups)}")
    for name, group in groups:
        pixel_pairs = len(group)
        total_pixel_pairs += pixel_pairs
        # if pixel_pairs > 10000:
        #     observation_weight = 1 + np.log10(pixel_pairs / 10000)
        #     number_of_samples = int(observation_weight * 10000)
        # else:
        #     observation_weight = pixel_pairs/10000
        #     number_of_samples = pixel_pairs

        date = name.split("T")[0]
        date = f"{date[6:8]}/{date[4:6]}/{date[0:4]}"
        time = name.split("T")[1]
        time = f"{time[0:2]}:{time[2:4]}:{time[4:6]}"

        val_time = group['validation_time'].unique()[0].split("T")[1]
        val_time = f"{val_time[0:2]}:{val_time[2:4]}:{val_time[4:6]}"

        print(
            f"statistics for {date} - S3 time: {time} - Ecostress time: {val_time} - Number of pixel pairs: {pixel_pairs}")# - Number of pixel samples: {number_of_samples} - observation weight: {observation_weight}")
        # df_stats.append([date, time, val_time, pixel_pairs, number_of_samples, observation_weight])
        print("temporary total pixel pairs: ", total_pixel_pairs)
        df_stats.append([date, time, val_time, pixel_pairs])

    df_stats = pd.DataFrame(df_stats, columns=["Date", "S3 time", "Ecostress time", "Number of pixel pairs"])#, "Number of pixel samples", "Observation weight"])
    if save_stats:
        df_stats.to_excel("/vitodata/aries/validation_data/flanders_for_ARIES_paper/Ecostress/observation_stats.xlsx")
    # print_stats(df, "All data")
    print(f"Total number of pixel pairs: {total_pixel_pairs}")
    return


def caldatastats_for_varying_vaa(df):
    df_vzadiff_below10 = df[abs(df['original_S3_vza'] - df['validation_vza']) < 10]

    for max_vaa_diff in range(10, 181, 10):
        df_vaadiff_belowX = df[(abs(df['original_S3_vaa'] - df['validation_vaa']) < max_vaa_diff)|
                               (abs(df['original_S3_vaa'] - df['validation_vaa']) > 360 - max_vaa_diff)]

        df_vzadiff_below10_vaadiff_belowX = pd.merge(df_vzadiff_below10, df_vaadiff_belowX, how='inner')
        print_stats(df_vzadiff_below10_vaadiff_belowX, "vza diff below 10 and vaa diff below " + str(max_vaa_diff))
    #
    #     gain, offset, r_squared, std_after_cross_cal, gain_std, offset_std =\
    #         cross_calibration.get_cross_calibration_parameters(df_vzadiff_below10_vaadiff_belowX, return_parstd=True)
    #     print('For view azimuth angle difference below', max_vaa_diff, 'degrees:')
    #     print(f"Gain: {gain} +/- {gain_std}, Offset: {offset} +/- {offset_std}, "
    #           f"R^2: {r_squared}, std after cross-cal: {std_after_cross_cal}")
    # df_vaadiff_below10 = df[abs(df['original_S3_vaa'] - df['validation_vaa']) < 10|
    #                                (abs(df['original_S3_vaa'] - df['validation_vaa']) > 360 - max_vaa_diff)]
    # df_vaadiff_below20 = df[abs(df['original_S3_vaa'] - df['validation_vaa']) < 20]
    # df_vaadiff_below30 = df[abs(df['original_S3_vaa'] - df['validation_vaa']) < 30]
    # df_vaadiff_below40 = df[abs(df['original_S3_vaa'] - df['validation_vaa']) < 40]
    # df_vaadiff_below50 = df[abs(df['original_S3_vaa'] - df['validation_vaa']) < 50]
    #
    #
    # #intersection of the above dataframes
    # df_vzadiff_below10_vaadiff_below10 = pd.merge(df_vzadiff_below10, df_vaadiff_below10, how='inner')
    # df_vzadiff_below10_vaadiff_below20 = pd.merge(df_vzadiff_below10, df_vaadiff_below20, how='inner')
    # df_vzadiff_below10_vaadiff_below30 = pd.merge(df_vzadiff_below10, df_vaadiff_below30, how='inner')
    # df_vzadiff_below10_vaadiff_below40 = pd.merge(df_vzadiff_below10, df_vaadiff_below40, how='inner')
    # df_vzadiff_below10_vaadiff_below50 = pd.merge(df_vzadiff_below10, df_vaadiff_below50, how='inner')
    #
    #
    # # print stats for the different dataframes
    # print_stats(df_vzadiff_below10, "vza diff below 10")
    # print_stats(df_vzadiff_below10_vaadiff_below10, "vza diff below 10 and vaa diff below 10")
    # print_stats(df_vzadiff_below10_vaadiff_below20, "vza diff below 10 and vaa diff below 20")
    # print_stats(df_vzadiff_below10_vaadiff_below30, "vza diff below 10 and vaa diff below 30")
    # print_stats(df_vzadiff_below10_vaadiff_below40, "vza diff below 10 and vaa diff below 40")
    # print_stats(df_vzadiff_below10_vaadiff_below50, "vza diff below 10 and vaa diff below 50")

    return