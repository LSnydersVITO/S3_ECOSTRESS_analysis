import pandas as pd
import matplotlib.pyplot as plt
from dataframes import dataframes
import figures
import os
import json
from dataframes import directional_correction, cross_calibration
from figures import plot_satellite_earth_sun_angle, gap_effect_2dplot, sat_angular_sampling
from statistics import general_dataframe_stats, df_land_cover_stats, df_time_subset_stats, caldatastats_for_varying_vaa
from dataframes.sub_dataframes import lc_subdfs, lai_subdfs

class Results:
    def __init__(self, dataframe, sample_data = False):
        """
        Initialize the Results object.

        :param dataframe: The input dataframe.
        :param sample_data: Boolean indicating whether to sample data.
        """
        self.initialize_data(dataframe, sample_data)
        self.landcover_dfs = lc_subdfs(self.data, pure_land_cover_pixel=True)
        self.lai_dfs = lai_subdfs(self.data)

        gain, offset, r_squared, std_after_cross_cal, gain_std, offset_std = cross_calibration.get_cross_calibration_parameters(self.data, return_parstd=True)
        self.gain = gain
        self.offset = offset
        self.gain_std = gain_std
        self.offset_std = offset_std

        self.r_squared = r_squared
        self.std_after_cross_cal = std_after_cross_cal
        self.data = dataframe

        self.vinnikov_coefficient = None
        self.vin_std = None
        self.rl_hotspot_magnitude_coefficient = None
        self.rl_hotspot_width_coefficient = None
        self.rl_mag_std = None
        self.rl_width_std = None

        self.landcover_dfs = lc_subdfs(dataframe, pure_land_cover_pixel=True)
        self.lai_dfs = lai_subdfs(dataframe)

        # self.figures = self.Figures(self.data, self.gain, self.offset)

    def initialize_data(self, data, sample_data):
        """
        Initialize the data by removing NaN values and optionally sampling the data.
        """
        data = data.dropna()
        # drop rows where original_S3_vza = 0.0 and original_S3_vaa =0.0 en original_S3_sza = 0.0 en original_S3_saa =0
        data = data[(data["original_S3_vza"] != 0.0) & (data["original_S3_vaa"] != 0.0) & (data["original_S3_sza"] != 0.0) & (data["original_S3_saa"] != 0.0)]

        if sample_data:
            data = dataframes.sample_data(data)
        self.data = data
        return

    def numbers(self,excl_m_observation_pairs=False,
                                   excl_m_dir_effects=False,
                                   excl_r_cross_calibration=False,
                                   excl_r_dir_effects=False):

        def sec_M_selected_observation_pairs(self):
            general_dataframe_stats(self.data)
            df_time_subset_stats(self.data)

            return

        def sec_M_directional_effects_identification_and_characterization(self):
            df_land_cover_stats(self.data)
            return

        def sec_R_cross_calibration(self):
            print(
                f"Gain: {self.gain} ({self.gain_std}), Offset: {self.offset} ({self.offset_std}), R²: {self.r_squared}, "
                f"Standard deviation after cross calibration: {self.std_after_cross_cal}")

        def sec_R_directional_effects(self):
            print("############################## General directional effects ########################################")
            popt, std = directional_correction.get_dir_parameters(self.data, self.gain, self.offset)
            print(f"Vinnikov coefficient: {popt[0]} +- {std[0]}")
            print(f"RL hotspot magnitude coefficient: {popt[1]} +- {std[1]}")
            print(f"RL hotspot width coefficient: {popt[2]} +- {std[2]}")
            self.vinnikov_coefficient = popt[0]
            self.rl_hotspot_magnitude_coefficient = popt[1]
            self.rl_hotspot_width_coefficient = popt[2]
            self.vin_std = std[0]
            self.rl_mag_std = std[1]
            self.rl_width_std = std[2]


            popt, std = directional_correction.get_baseshape_parameter(self.data, self.gain, self.offset)
            print(f"Directional kernel coefficient: {popt[0]} +- {std[0]}")

            print(
                "############################## Time dependent directional effects ########################################")
            print("Whole dataset")
            retrieve_directional_coefficients_subsets(self.data, gain=self.gain, offset=self.offset)

            print(
                "############################## Land cover specific directional effects ########################################")
            for lc_class, df in self.landcover_dfs.items():
                print(f"Land cover class: {lc_class}")
                try:
                    retrieve_directional_coefficients_subsets(df, gain=self.gain, offset=self.offset)
                except:
                    print(f"Land cover class {lc_class} is not present in the dataset")

            print(
                "############################## LAI specific directional effects ########################################")
            self.lai_base_shape_parameters = {}
            for lai_interval, df in self.lai_dfs.items():
                print(f"LAI interval: {lai_interval}")
                try:
                    retrieve_directional_coefficients_subsets(df, gain=self.gain, offset=self.offset)
                    self.lai_base_shape_parameters[lai_interval] = directional_correction.get_baseshape_parameter(df,
                                                                                                                  self.gain,
                                                                                                                  self.offset)
                except:
                    print(f"LAI interval {lai_interval} is not present in the dataset")

        if not excl_m_observation_pairs:
            sec_M_selected_observation_pairs(self)
        if not excl_m_dir_effects:
            sec_M_directional_effects_identification_and_characterization(self)
        if not excl_r_cross_calibration:
            sec_R_cross_calibration(self)
        if not excl_r_dir_effects:
            sec_R_directional_effects(self)
        return

    def figures(self):
        def sec_validation(self):
            # figures.loocross_validation(self.data , boxplot=True)
            figures.cross_validation(self.data, evaluations=100, error_type="ME", boxplot=True)
            figures.cross_validation(self.data, evaluations=100, error_type="MAE", boxplot=True)

            return

        def sec_dir_effects(self, offset, gain):
            figures.plot_satellite_earth_sun_angle(self.data, gain=gain, offset=offset)
            figures.directional_effects(self.data, offset=offset, gain=gain, add_trendlines=True)

            gap_effect_2dplot([-1.84, -2.10, -3.39, -3.77], ["Evening", "Winter", "Morning", "Summer"])
            gap_effect_2dplot([-0.36, -1.80, -2.28, -3.53, -7.61],
                              ["Water", "Grassland", "Tree cover", "Cropland", "Built-up"])
            gap_effect_2dplot([0.46, -2.83, -3.33, -4.40, -9.81],
                              ["Water", "Tree cover", "Grassland", "Cropland", "Built-up"])
            return

        def sec_cross_calibration(self):
            figures.satellite_comparison(self.data, use_gain_offset=True)
            return

        # sec_cross_calibration(self)
        # sec_validation(self)
        sec_dir_effects(self, self.offset, self.gain)
        plt.show()


def retrieve_directional_coefficients_subsets(df, gain=None, offset=None):
    if gain is None or offset is None:
        gain, offset, general_dir_effects, dir_par_std = dataframes.get_gain_offset_dir_parameters(df)
    general_dir_effects, dir_par_std = directional_correction.get_baseshape_parameter(df, gain, offset)
    # Add a column that indicates whether the observation is in the morning or evening
    df["morning"] = df["S3_time"].str[9:11].astype(int) < 12
    # Add a column that indicates whether the observation is in the summer or winter
    df["summer"] = (df["S3_time"].str[4:6].astype(int) > 3) & (df["S3_time"].str[4:6].astype(int) < 10)

    # Get the morning and evening subsets
    df_morning = df[df["morning"]]
    df_evening = df[~df["morning"]]

    # Get the summer and winter subsets
    df_summer = df[df["summer"]]
    df_winter = df[~df["summer"]]

    # get the morning summer subset and the morning winter subset
    df_morning_summer = df_morning[df_morning["summer"]]
    df_morning_winter = df_morning[~df_morning["summer"]]

    # get the evening summer subset and the evening winter subset
    df_evening_summer = df_evening[df_evening["summer"]]
    df_evening_winter = df_evening[~df_evening["summer"]]

    # figures.directional_effects(df_winter, add_trendlines=False, region="winter",
    #                             gain=0.9750585707561806, offset=9.484735725950202, land_cover_specific=False,
    #                             as_cosine_difference=True)
    # figures.directional_effects(df_summer, add_trendlines=False, region="summer",
    #                             gain=0.9750585707561806, offset=9.484735725950202, land_cover_specific=False,
    #                             as_cosine_difference=True)

    # Get for each subset the directional coefficients
    directional_correction.get_baseshape_parameter(df, gain, offset)
    dir_morning, std_dir_morning = directional_correction.get_baseshape_parameter(df_morning, gain, offset)
    dir_evening, std_dir_evening = directional_correction.get_baseshape_parameter(df_evening, gain, offset)
    dir_summer, std_dir_summer = directional_correction.get_baseshape_parameter(df_summer, gain, offset)
    dir_winter, std_dir_winter = directional_correction.get_baseshape_parameter(df_winter, gain, offset)

    dir_morning_summer, std_dir_morning_summer = directional_correction.get_baseshape_parameter(df_morning_summer, gain,
                                                                                                offset)
    dir_morning_winter, std_dir_morning_winter = directional_correction.get_baseshape_parameter(df_morning_winter, gain,
                                                                                                offset)
    dir_evening_summer, std_dir_evening_summer = directional_correction.get_baseshape_parameter(df_evening_summer, gain,
                                                                                                offset)
    dir_evening_winter, std_dir_evening_winter = directional_correction.get_baseshape_parameter(df_evening_winter, gain,
                                                                                                offset)

    # # Print coefficients for each subset
    # print(f"General subset: {general_dir_effects} +- {dir_par_std}")
    # print(f"Morning subset: {general_dir_effects_morning} +- {dir_par_std_morning}")
    # print(f"Evening subset: {general_dir_effects_evening} +- {dir_par_std_evening}")
    # print(f"Summer subset: {general_dir_effects_summer} +- {dir_par_std_summer}")
    # print(f"Winter subset: {general_dir_effects_winter} +- {dir_par_std_winter}")
    # print(f"Morning summer subset: {general_dir_effects_morning_summer} +- {dir_par_std_morning_summer}")
    # print(f"Morning winter subset: {general_dir_effects_morning_winter} +- {dir_par_std_morning_winter}")
    # print(f"Evening summer subset: {general_dir_effects_evening_summer} +- {dir_par_std_evening_summer}")
    # print(f"Evening winter subset: {general_dir_effects_evening_winter} +- {dir_par_std_evening_winter}")
    #

    # dir_morning, std_dir_morning = directional_correction.get_baseshape_parameter(df_morning, gain, offset)
    # dir_evening, std_dir_evening = directional_correction.get_baseshape_parameter(df_evening, gain, offset)
    # dir_summer, std_dir_summer = directional_correction.get_baseshape_parameter(df_summer, gain, offset)
    # dir_winter, std_dir_winter = directional_correction.get_baseshape_parameter(df_winter, gain, offset)
    # dir_morning_summer, std_dir_morning_summer = directional_correction.get_baseshape_parameter(df_morning_summer, gain, offset)
    # dir_morning_winter, std_dir_morning_winter = directional_correction.get_baseshape_parameter(df_morning_winter, gain, offset)
    # dir_evening_summer, std_dir_evening_summer = directional_correction.get_baseshape_parameter(df_evening_summer, gain, offset)
    # # dir_evening_winter, std_dir_evening_winter = directional_correction.get_baseshape_parameter(df_evening_winter, gain, offset)
    #
    # # Print directional coefficients for general. Shpw the A, B and k value with std.
    #
    print(f"General subset: {general_dir_effects} +- {dir_par_std}")
    # Print the directional coefficient for each subset
    print(f"Morning subset: {dir_morning} +- {std_dir_morning}")
    print(f"Evening subset: {dir_evening} +- {std_dir_evening}")
    print(f"Summer subset: {dir_summer} +- {std_dir_summer}")
    print(f"Winter subset: {dir_winter} +- {std_dir_winter}")
    print(f"Morning summer subset: {dir_morning_summer} +- {std_dir_morning_summer}")
    print(f"Morning winter subset: {dir_morning_winter} +- {std_dir_morning_winter}")
    print(f"Evening summer subset: {dir_evening_summer} +- {std_dir_evening_summer}")
    print(f"Evening winter subset: {dir_evening_winter} +- {std_dir_evening_winter}")


def generate_paper_results(df, show_numbers=True, show_figures=True):
    results = Results(df)

    if show_numbers:
        results.numbers()

    if show_figures:
        results.figures()


def main(config):
    def cloud_removal_v001(df):
        #  if the cloud mask value "validation_CloudMask" is 1,3,33 or 35 the pixel is cloud free and should be kept
        df = df[(df["validation_CloudMask"] == 1) | (df["validation_CloudMask"] == 3) | (df["validation_CloudMask"] == 33) | (df["validation_CloudMask"] == 35)]
        df = df.drop(columns=["validation_CloudMask"])

        return df
    def remove_angle_empty_rows(df):
        df = df[(df["original_S3_vza"] != 0.0) & (df["original_S3_vaa"] != 0.0) & (df["original_S3_sza"] != 0.0) & (df["original_S3_saa"] != 0.0)]
        return df
    def print_memory_usage(df):
        memory = df.memory_usage(deep=True).sum()
        print(f"DataFrame memory usage: {memory / 1024 ** 2:.2f} MB")

    dataframe = pd.read_pickle(config.get("pickle_file"))
    dataframe = remove_angle_empty_rows(dataframe)
    print_memory_usage(dataframe)

    # try:
    #     dataframe = cloud_removal_v001(dataframe)
    # except:
    #     print("Cloud mask column not present in the dataframe")

    print(dataframe.dtypes)
    print_memory_usage(dataframe)

    # dataframe = dataframe.astype({
    #     'lst_S3hr': 'float16',
    #     'original_S3_vza': 'float16',
    #     'original_S3_vaa': 'float16',
    #     'original_S3_sza': 'float16',
    #     'original_S3_saa': 'float16',
    #     'validation_LST': 'float16',
    #     'validation_vza': 'float16',
    #     'validation_vaa': 'float16',
    #     'validation_sza': 'float16',
    #     'validation_saa': 'float16',
    #     'LAI': 'float16',
    #     'land_cover': 'int8',
    # })
    print(dataframe.dtypes)
    print_memory_usage(dataframe)


    dataframe = dataframe.dropna()
    print_memory_usage(dataframe)
    # dataframe = dataframe.sample(frac=0.001, random_state=1)
    #
    # sat_angular_sampling(dataframe)
    #
    # caldatastats_for_varying_saa(dataframe)
    # plt.show()
    generate_paper_results(dataframe, show_numbers=False, show_figures=True)



    # generate_paper_results()
    # df = pd.read_pickle(config.get("pickle_file"))
    # remove rows with NaN values
    # df = df.dropna()
    # # create dataframe with rows from df that contain NaN values
    # sampled_nan_df = dataframes.sample_data(df)
    # # gain, offset, r_squared, std_after_cross_cal =cross_calibration.get_cross_calibration_parameters(sampled_nan_df)
    # print(f"Gain: {gain}, Offset: {offset}, R²: {r_squared}, Standard deviation after cross calibration: {std_after_cross_cal}")
    # Gain: [0.95073129], Offset: 16.489157697972303, R²: 0.9798139886479446, Standard deviation after cross calibration: 1.4230079462443184

    # df = df.dropna() #todo find out to what these nan values correspond. This is the result of the cubic spline resampling (edge effects)
    #
    # df = dataframes.sample_data(df)
    # paper_numbers(df)
    # plot_s3_earth_sun_angle(df)
    # print(df.columns)
    # print(sampled_nan_df.get_gain_offset_dir_parameters(df))

    # df = dataframes.load_csv_as_pd(config.get("csv_file"))
    # general_dataframe_stats(df)
    # df_water, df_buildup, df_trees, df_crop, df_grassland,df_bare,df_wetland, df_vegetation = get_landcover_subdfs(df)
    # retrieve_directional_coefficients_subsets(df_crop, gain=0.96488967, offset=12.28884530769642)

    # df_stats(df)
    # df_stats(df)
    # figures.directional_effects(df, add_trendlines=False, region=config.get("region"), gain= 0.96488967, offset= 12.28884530769642, land_cover_specific=False, as_cosine_difference=True)

    # print(dataframes.get_gain_offset_dir_parameters(df,gain= 0.96488967, offset= 12.28884530769642))

    # df.groupby
    # retrieve_directional_coefficients_subsets(df)

    # figures.trd_plot(vinnikov_parameter= -3.6160921140759292)

    # figures.satellite_comparison(df)
    # figures.directional_effects(df, add_trendlines=False, region=config.get("region"), gain=  0.9750585707561806, offset=9.484735725950202, land_cover_specific=False, as_cosine_difference=True)


    return


if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, '..', "config.json")
    with open(config_path, "r") as config_file:
        config = json.load(config_file)

    main(config)
