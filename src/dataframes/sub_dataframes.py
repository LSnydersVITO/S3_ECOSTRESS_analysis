import pandas as pd


def group_by_observation(df):
    groups = df.groupby(df['S3_time'])
    ecostress_groups = df.groupby(df['validation_time'])
    S3_times = []
    ecostress_times = []
    for S3_time, group in groups:
        if len(group) >= 1:
            S3_times.append(S3_time)

    for ecostress_time, group in ecostress_groups:
        if len(group) >= 1:
            ecostress_times.append(ecostress_time)

    #if there are two or more groups for which the time difference of the group name (S3_time) is less than 10 minutes, merge them
    for i in range(len(S3_times)):
        for j in range(i+1, len(S3_times)):
            if abs(pd.to_datetime(S3_times[i]) - pd.to_datetime(S3_times[j])) < pd.Timedelta(minutes=10):
                df.loc[df['S3_time'] == S3_times[j], 'S3_time'] = S3_times[i]

    #do the same for the ecostress times
    for i in range(len(ecostress_times)):
        for j in range(i+1, len(ecostress_times)):
            if abs(pd.to_datetime(ecostress_times[i]) - pd.to_datetime(ecostress_times[j])) < pd.Timedelta(minutes=10):
                df.loc[df['validation_time'] == ecostress_times[j], 'validation_time'] = ecostress_times[i]
    return df


def time_subdfs(df, time = True, season = True):        # Add a column that indicates whether the observation is in the morning or evening
    df.loc[:,"morning"] = df["S3_time"].str[9:11].astype(int) < 12
    # Add a column that indicates whether the observation is in the summer or winter
    df.loc[:,"summer"] = (df["S3_time"].str[4:6].astype(int) > 3) & (df["S3_time"].str[4:6].astype(int) < 10)
    df_dictionary = {}

    if time:

        # Get the morning and evening subsets
        df_morning = df[df["morning"]]
        df_evening = df[~df["morning"]]
        df_dictionary["Morning"] = df_morning
        df_dictionary["Evening"] = df_evening

    if season:

        # Get the summer and winter subsets
        df_summer = df[df["summer"]]
        df_winter = df[~df["summer"]]
        df_dictionary["Summer"] = df_summer
        df_dictionary["Winter"] = df_winter

    if time and season:
        # get the morning summer subset, morning winter subset, evening summer subset and the evening winter subset
        df_morning_summer = df_morning[df_morning["summer"]]
        df_morning_winter = df_morning[~df_morning["summer"]]
        df_evening_summer = df_evening[df_evening["summer"]]
        df_evening_winter = df_evening[~df_evening["summer"]]

        df_dictionary["Morning Summer"] = df_morning_summer
        df_dictionary["Morning Winter"] = df_morning_winter
        df_dictionary["Evening Summer"] = df_evening_summer
        df_dictionary["Evening Winter"] = df_evening_winter

    return df_dictionary


def lc_subdfs(df, pure_land_cover_pixel=False):
    if pure_land_cover_pixel:
        df = df[df["pure land cover pixel"] == True]

    df_dict={
        "Tree Cover":               df[df["land_cover"] == 10],
        "Schrubland":               df[df["land_cover"] == 20],
        "Grassland":                df[df["land_cover"] == 30],
        "Cropland":                 df[df["land_cover"] == 40],
        "Built-up":                 df[df["land_cover"] == 50],
        "Bare/Sparse Vegetation":   df[df["land_cover"] == 60],
        "Snow and Ice":             df[df["land_cover"] == 70],
        "Permanent Water Bodies":   df[df["land_cover"] == 80],
        "Herbaceous Wetland":       df[df["land_cover"] == 90]}

    return df_dict


def lai_subdfs(df, lai_intervals =None):
    # create a dictionary with the different LAI intervals with keys: [0:1], [1:2], [2:3], [3:4], [4:5], [5:6], [6:7], [7:8]
    # only include natural landcover types (10, 20, 30, 40, 60, 90)
    # natural_land_covers = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    natural_land_covers = [10, 20, 30, 40, 60, 90]
    # natural_land_covers = [30,40]
    df_dict = {}

    if lai_intervals is None:
        lai_intervals = [
            (0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1),
            (1, 1.5), (1.5, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8)
        ]
    for interval in lai_intervals:
        lower, upper = interval
        key = f"{lower}:{upper}"
        df_dict[key] = df[
            (df["LAI"] >= lower) & (df["LAI"] < upper) &
            (df["land_cover"].isin(natural_land_covers)) &
            (df["pure land cover pixel"] == True)
        ]
    return df_dict


def time_and_lc_subdfs(df, pure_land_cover_pixel=False, time = True, season = True ):
    df_dict = time_subdfs(df, time=time, season=season)

    if time and season:
        # remove the time and season keys from the dictionary
        df_dict.pop("Morning")
        df_dict.pop("Evening")
        df_dict.pop("Winter")
        df_dict.pop("Summer")

    for key, sub_df in df_dict.items():
        df_dict[key] = lc_subdfs(sub_df, pure_land_cover_pixel=pure_land_cover_pixel)

    return df_dict

    # if time and season:
    #     for key, sub_df in df_dict.items():
    #         df_dict[key] = lc_subdfs(sub_df, pure_land_cover_pixel=pure_land_cover_pixel)
    #     return df_dict
    #
    # if time and not season:
    #     for key, sub_df in df_dict.items():
    #         if key in ["Morning", "Evening"]:
    #             new_dict[key] = lc_subdfs(sub_df, pure_land_cover_pixel=pure_land_cover_pixel)
    #     return new_dict
    #
    # if not time and season:
    #     for key, sub_df in df_dict.items():
    #         if key in ["Summer", "Winter"]:
    #             new_dict[key] = lc_subdfs(sub_df, pure_land_cover_pixel=pure_land_cover_pixel)
    #     return new_dict
    #
    # if not time and not season:
    #     return None

