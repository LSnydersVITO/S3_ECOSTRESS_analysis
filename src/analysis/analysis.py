import os
import json

from PIL.ImageChops import offset

import statistics
from dataframes import sub_dataframes
import figures
from dataframes.directional_correction import get_dir_parameters
from dataframes.sub_dataframes import time_subdfs
from figures import directional_effects
from statistics import caldatastats_for_varying_vaa
import pandas as pd
from dataframes import cross_calibration
import matplotlib.pyplot as plt
from dataframes import directional_correction
from matplotlib import ticker as tick
from dataframes import dataframes
import numpy as np
from validation import Validation
from observation_dataframe import ObservationDataframe, ObservationStats
from calibration import CalibrationFigure
from directional_effects import DirectionalFigures
from directional_modelling import GeneralPolarPlot, directional_anisotropy_index, directional_anisotropy_list
from matplotlib.colors import LogNorm


class VaaAnalysis(ObservationDataframe):
    def __init__(self, dataframe):
        super().__init__(dataframe)

    def get_caldatastats_for_varying_vaa(self):
        return caldatastats_for_varying_vaa(self.dataframe)

    def get_gain_offset_for_varying_vaa(self):
        df = self.dataframe
        df_vzadiff_below10 = df[abs(df['original_S3_vza'] - df['validation_vza']) < 10]

        for max_vaa_diff in range(10, 181, 10):
            df_vaadiff_belowX = df[(abs(df['original_S3_vaa'] - df['validation_vaa']) < max_vaa_diff)|
                                   (abs(df['original_S3_vaa'] - df['validation_vaa']) > 360 - max_vaa_diff)]
            df_vzadiff_below10_vaadiff_belowX = pd.merge(df_vzadiff_below10, df_vaadiff_belowX, how='inner')
            gain, offset, r_squared, std_after_cross_cal, gain_std, offset_std =\
                cross_calibration.get_cross_calibration_parameters(df_vzadiff_below10_vaadiff_belowX, return_parstd=True)
            print('For view azimuth angle difference below', max_vaa_diff, 'degrees:')
            print(f"Gain: {gain} +/- {gain_std}, Offset: {offset} +/- {offset_std}, "
                  f"R^2: {r_squared}, std after cross-cal: {std_after_cross_cal}")

        # gain, offset, r_squared, std_after_cross_cal, gain_std, offset_std = cross_calibration.get_cross_calibration_parameters(self.data, return_parstd=True)

    def get_dir_coefs_for_varying_vaa(self):
        df = self.dataframe
        gain, offset, r_squared, std_after_cross_cal, gain_std, offset_std = cross_calibration.get_cross_calibration_parameters(df, return_parstd=True)

        # for max_vaa_diff in range(10, 181, 10):
        #     df_vaadiff_belowX = df[(abs(df['original_S3_vaa'] - df['validation_vaa']) < max_vaa_diff)|
        #                            (abs(df['original_S3_vaa'] - df['validation_vaa']) > 360 - max_vaa_diff)]
        #
        #     dir_par, dir_par_std = get_dir_parameters(df_vaadiff_belowX, gain, offset)
        #     print('For view azimuth angle difference below', max_vaa_diff, 'degrees:')
        #     print(f"Directional parameter: {dir_par} +/- {dir_par_std}")


        vaa_diff_ranges = [[0,45], [45,135], [135, 225]]
        for vaa_range in vaa_diff_ranges:
            # if the angle between S3 and validation sensor is within the range of vaa_diff_range it should be kept.
            # note, if the angle is larger than 180°, the angle between the sensors is the complement of the angle
            # between the sensors and 360° should be added to the angle between the sensors.
            df_vaa_range = df[(abs(df['original_S3_vaa'] - df['validation_vaa']) < vaa_range[1]) &
                     (abs(df['original_S3_vaa'] - df['validation_vaa']) > vaa_range[0]) |
                     (abs(df['original_S3_vaa'] - df['validation_vaa']) > 360 - vaa_range[1]) &
                     (abs(df['original_S3_vaa'] - df['validation_vaa']) < 360 - vaa_range[0])]

            dir_par, dir_par_std = get_dir_parameters(df_vaa_range, gain, offset)
            print('For view azimuth angle difference in range', vaa_range, 'degrees:')
            print(f"Directional parameter: {dir_par} +/- {dir_par_std}")





        # gain, offset, r_squared, std_after_cross_cal, gain_std, offset_std = cross_calibration.get_cross_calibration_parameters(self.data, return_parstd=True)

    def dir_effects_for_vaa_ranges(self):
        df = self.dataframe

        gain, offset, r_squared, std_after_cross_cal, gain_std, offset_std = cross_calibration.get_cross_calibration_parameters(df, return_parstd=True)
        figures.directional_effects(df, offset, gain, add_trendlines=True)
        vaa_diff_ranges = [[0,45], [45,135], [135, 225]]
        for vaa_range in vaa_diff_ranges:
            df_vaa_range = df[(abs(df['original_S3_vaa'] - df['validation_vaa']) < vaa_range[1]) &
                     (abs(df['original_S3_vaa'] - df['validation_vaa']) > vaa_range[0]) |
                     (abs(df['original_S3_vaa'] - df['validation_vaa']) > 360 - vaa_range[1]) &
                     (abs(df['original_S3_vaa'] - df['validation_vaa']) < 360 - vaa_range[0])]
            figures.directional_effects(df_vaa_range, offset, gain, add_trendlines=False)

        plt.show()

class TimeAnalysis(ObservationDataframe):
    def __init__(self, dataframe, remove_observation_with_large_spread=True  , restrictive_cloud_layer=True):
        super().__init__(dataframe, remove_observation_with_large_spread=remove_observation_with_large_spread, restrictive_cloud_layer=restrictive_cloud_layer)
        self.subsets = sub_dataframes.time_subdfs(self.dataframe)

    def dir_effects(self, subset_name, add_trendlines=False):
        """
        Generate directional effects for a given subset.

        Parameters:
        subset_name (str): The name of the subset to analyze.
                           Valid options are: None, 'Morning', 'Evening', 'Summer', 'Winter',
                           'Morning Summer', 'Morning Winter', 'Evening Summer', 'Evening Winter'.
        """
        if subset_name == "combined":
            # Create new subdictionary with the 4 desired subsets
            df_subset = {"Morning Winter": self.subsets["Morning Winter"],
                         "Morning Summer": self.subsets["Morning Summer"],
                         "Evening Winter": self.subsets["Evening Winter"],
                         "Evening Summer": self.subsets["Evening Summer"]}

            total_pixels = len(self.dataframe)
            figures.combine_dir_effects_figures(df_subset, self.offset, self.gain, add_trendlines=add_trendlines, total_pixels=total_pixels)
            return

        elif subset_name is None:
            df_subset = self.dataframe
            subset_name = ""
        else:
            df_subset = self.subsets[subset_name]
        figures.directional_effects(df_subset, self.offset, self.gain, add_trendlines=add_trendlines, as_density_plot=True,
                                    subtitle=subset_name)

    def polar_plot(self, time=None):
        if time is None:
            df = self.dataframe
            time = "None"
        else:
            df = self.subsets[time]
        popt, std, r2 = directional_correction.get_dir_parameters(df, self.gain, self.offset, return_r2=True)
        print(f"R^2 for {time}: {r2}")

        if len(popt) == 3:
            vin, rl, k = popt[0], popt[1], popt[2]
        else:
            vin, rl, k = popt[0], 0, 1
        if "Summer" in time:
            figures.trd_plot(vin, rl, k, season = "Summer")
        elif "Winter" in time:
            figures.trd_plot(vin, rl, k, season = "Winter")
        else:
            figures.trd_plot(vin, rl, k)
        # plt.tight_layout()
        sza = 65 if "Winter" in time else 45 if "Summer" in time else 55
        dai_max = directional_anisotropy_index(vin, rl, k, sza)
        dai_list = directional_anisotropy_list(vin, rl, k, sza)
        print(f"Directional parameters for {time}: Vinnikov: {vin}, Roujean-Lagouarde: {rl}, k: {k}")
        print(f"sza for {time}: {sza}")
        # print the dai_max and dai_list with two decimals
        print(f"DAI max for {time}: {[f'{dai_m:.2f}' for dai_m in dai_max]}")
        print(f"DAI list for {time}: {[f'{dai:.2f}' for dai in dai_list]}")
        print(f"Parameter uncertainties for {time}: {std}")
        print(
            f"95% Confidence interval for {time}: Vinnikov: [{vin - 1.96 * std[0]:.2f}, {vin + 1.96 * std[0]:.2f}], "
            f"Roujean-Lagouarde: [{rl - 1.96 * std[1]:.2f}, {rl + 1.96 * std[1]:.2f}], "
            f"k: [{k - 1.96 * std[2]:.2f}, {k + 1.96 * std[2]:.2f}]")
        print(f"95% confidence interval for {time} parameter k as lognormal distributed: "
              f"[{np.exp(np.log(std[2]-1.96*np.log(std[2])))}, {np.exp(np.log(std[2]+1.96*np.log(std[2])))}] ")

        plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/general_model_low_res', dpi=300)
        plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/general_model_high_res', dpi=600)


    def tod_polar_plots(self):
        #generate a figure with a subplot for each landcover type
        fig, axs = plt.subplots(1, 2, subplot_kw={'projection': 'polar'})

        tods = ["Morning", "Evening"]
        contourfs = []

        for i, tod in enumerate(tods):
            ax = axs[i]
            df = self.subsets[tod]

            if tod == 'Morning':
                popt, std,r2 = directional_correction.get_dir_parameters(df, self.gain, self.offset, return_r2=True)
                vin, rl, k = popt[0], popt[1], popt[2]

            else:
                tod = "Night"
                # popt, std = directional_correction.get_baseshape_parameter(df, self.gain, self.offset)
                popt, std,r2 = directional_correction.get_dir_parameters(df, self.gain, self.offset, return_r2=True)

                vin, rl, k = popt[0], 0, 1
            print(f"R^2 for {tod}: {r2}")
            contourf = figures.trd_plot(vin, rl, k, ax=ax, title=tod, minimum_cbar=-3, maximum_cbar=1, tod=tod)
            contourfs.append(contourf)

            sza = 55
            dai_max = directional_anisotropy_index(vin, rl, k, sza)
            dai_list = directional_anisotropy_list(vin, rl, k, sza)
            print(f"Directional parameters for {tod}: Vinnikov: {vin}, Roujean-Lagouarde: {rl}, k: {k}")
            print(f"sza for {tod}: {sza}")
            # print the dai_max and dai_list with two decimals
            print(f"DAI max for {tod}: {[f'{dai_m:.2f}' for dai_m in dai_max]}")
            print(f"DAI list for {tod}: {[f'{dai:.2f}' for dai in dai_list]}")
            print(f"Parameter uncertainties for {tod}: {std}")
            print(f"95% Confidence interval for {tod}: Vinnikov: [{vin - 1.96*std[0]:.2f}, {vin + 1.96*std[0]:.2f}], "
                  f"Roujean-Lagouarde: [{rl - 1.96*std[1]:.2f}, {rl + 1.96*std[1]:.2f}], "
                  f"k: [{k - 1.96*std[2]:.2f}, {k + 1.96*std[2]:.2f}]")
        # cbar_ax = fig.add_axes([0.85, 0.15, 0.05, 0.7])
        fig.tight_layout(rect=[0, 0, 0.86, 1])

        cbar_ax = fig.add_axes([0.84, 0.23, 0.02, 0.6])
        cbar = fig.colorbar(contourfs[0], cax=cbar_ax)
        integer_locator = tick.MaxNLocator(integer=True)
        cbar.ax.yaxis.set_major_locator(integer_locator)
        # cbar.ax.tick_params(labelsize=10)
        cbar.ax.set_title(r"LST($\theta$, $\phi$) - LST$_{\text{nadir}}$ [K]")

        plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/tod_model_low_res', dpi=300)
        plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/tod_model_high_res', dpi=600)


    def season_polar_plots(self):
        from matplotlib.colors import Normalize

        class PartlyLogNormUpper(Normalize):
            def __init__(self, linthresh, vmin=None, vmax=None, clip=False, linear_percentage=0.9, exp_start=None):
                super().__init__(vmin, vmax, clip)
                self.linthresh = linthresh
                self.linear_percentage = linear_percentage
                self.exp_start = exp_start if exp_start is not None else linthresh

            def __call__(self, value, clip=None):
                c_interval = self.vmax - self.vmin
                cbar_percentage = (self.linthresh - self.vmin)/ c_interval
                linear_values = np.linspace(0, self.linear_percentage, int(100*cbar_percentage))

                exp_values = np.zeros(int(100*(1-cbar_percentage)))

                exp_values =(self.linear_percentage +
                             (np.log10(1 + (np.linspace(0, self.vmax - self.exp_start, len(exp_values)))) /
                              np.log10(1 + self.vmax - self.exp_start)) * (1 - self.linear_percentage))

                result = np.concatenate((linear_values, exp_values))

                return result

        class PartlyLogNormLower(Normalize):
            def __init__(self, linthresh, vmin=None, vmax=None, clip=False, linear_percentage=0.9, exp_start=None):
                super().__init__(vmin, vmax, clip)
                self.linthresh = linthresh
                self.linear_percentage = linear_percentage
                self.exp_start = exp_start if exp_start is not None else linthresh

            def __call__(self, value, clip=None):
                c_interval = self.vmax - self.vmin
                cbar_percentage = (self.linthresh - self.vmin) / c_interval
                linear_mask = value <= self.linthresh
                result = np.zeros_like(value, dtype=float)
                # Linear part: from vmin to linthresh
                result[linear_mask] = self.linear_percentage * (value[linear_mask] - self.vmin) / (
                            self.linthresh - self.vmin)
                # Log part: from linthresh to vmax
                log_mask = ~linear_mask
                result[log_mask] = self.linear_percentage + (
                        np.log10(1 + (value[log_mask] - self.linthresh)) /
                        np.log10(1 + self.vmax - self.linthresh)
                ) * (1 - self.linear_percentage)
                return result


        norm = PartlyLogNormLower(linthresh=-3, vmin=-7, vmax=2.3, linear_percentage=0.2)  # Adjust linthresh, vmin, and vmax as needed

        #generate a figure with a subplot for each landcover type
        fig, axs = plt.subplots(1, 2, subplot_kw={'projection': 'polar'})

        seasons = ["Summer", "Winter"]
        contourfs = []

        for i, season in enumerate(seasons):
            ax = axs[i]
            df = self.subsets[season]
            # if season == 'Winter':
            #     only_gap = True
            # else:
            #     only_gap = False
            popt, std, r2 = directional_correction.get_dir_parameters(df, self.gain, self.offset,return_r2=True)
            print(f"R^2 for {season}: {r2}")
            vin, rl, k = popt[0], popt[1], popt[2]
            # if season == 'Winter':
            #     vin, rl, k = popt[0], 0,1
            # else:
            #     vin, rl, k = popt[0], popt[1], popt[2]
            contourf = figures.trd_plot(vin, rl, k, ax=ax, title=season, minimum_cbar=-7, maximum_cbar=2.3, season=season, norm=norm)
            contourfs.append(contourf)

            if season == "Winter":
                sza = 65
            elif season == "Summer":
                sza = 45
            else:
                sza = 55
            dai_max = directional_anisotropy_index(vin, rl, k, sza)
            dai_list = directional_anisotropy_list(vin, rl, k, sza)
            print(f"Directional parameters for {season}: Vinnikov: {vin}, Roujean-Lagouarde: {rl}, k: {k}")
            print(f"sza for {season}: {sza}")
            # print the dai_max and dai_list with two decimals
            print(f"DAI max for {season}: {[f'{dai_m:.2f}' for dai_m in dai_max]}")
            print(f"DAI list for {season}: {[f'{dai:.2f}' for dai in dai_list]}")
            print(f"Parameter uncertainties for {season}: {std}")
            print(f"95% Confidence interval for {season}: Vinnikov: [{vin - 1.96*std[0]:.2f}, {vin + 1.96*std[0]:.2f}], "
                  f"Roujean-Lagouarde: [{rl - 1.96*std[1]:.2f}, {rl + 1.96*std[1]:.2f}], "
                  f"k: [{k - 1.96*std[2]:.2f}, {k + 1.96*std[2]:.2f}]")
        # cbar_ax = fig.add_axes([0.85, 0.15, 0.05, 0.7])
        fig.tight_layout(rect=[0, 0, 0.86, 1])

        cbar_ax = fig.add_axes([0.84, 0.23, 0.02, 0.6])
        cbar = fig.colorbar(contourfs[0], cax=cbar_ax, norm = LogNorm(vmin=-7, vmax=2.3, clip=False))
        integer_locator = tick.MaxNLocator(integer=True)
        cbar.ax.yaxis.set_major_locator(integer_locator)
        # cbar.ax.tick_params(labelsize=10)
        cbar.ax.set_title(r"LST($\theta$, $\phi$) - LST$_{\text{nadir}}$ [K]")
        # cbar.ax.yaxis.set_ticks([-3, -2, -1, 0, 1, 2, 3, 5, 9])

        plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/seasonal_model_low_res', dpi=300)
        plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/seasonal_model_high_res', dpi=600)


    def all_polar_plots(self, hotspot=True):
        #generate a figure with a subplot for each landcover type
        fig, axs = plt.subplots(2, 2, subplot_kw={'projection': 'polar'}, figsize=(7.48, 5.61))

        times = ["Morning Summer", "Evening Summer", "Morning Winter", "Evening Winter"]
        contourfs = []

        for i, time in enumerate(times):
            ax = axs[i//2, i%2]
            if time == "General":
                df = self.dataframe
            else:
                df = self.subsets[time]

            if hotspot and 'Morning' in time:
                popt, std = directional_correction.get_dir_parameters(df, self.gain, self.offset)
                vin, rl, k = popt[0], popt[1], popt[2]
                print(f"{time} + {str(popt)}")
                print(f"{time} + {str(std)}")
            else:
                popt, std = directional_correction.get_baseshape_parameter(df, self.gain, self.offset)
                vin, rl, k = popt[0], 0, 1
                print(f"{time} +  + {str(popt)}")

            # contourfs.append(figures.trd_plot(vin, rl, k, ax=ax, title=landcover))
            season = None
            if "Summer" in time:
                season = "Summer"
            elif "Winter" in time:
                season = "Winter"
            if "Morning" in time:
                time = time.replace("Morning ","")
                time += " morning"
            elif "Evening" in time:
                time = time.replace("Evening ", "")
                time += " night"
            contourf= figures.trd_plot(vin, rl, k, ax=ax, title=time, minimum_cbar=-2.5, maximum_cbar=2.5, season=season)
            contourfs.append(contourf)

            if "Winter" in time:
                sza = 65
            elif "Summer" in time:
                sza = 45
            else:
                sza = 55
            dai_max = directional_anisotropy_index(vin, rl, k, sza)
            dai_list = directional_anisotropy_list(vin, rl, k, sza)
            print(f"Directional parameters for {time}: Vinnikov: {vin}, Roujean-Lagouarde: {rl}, k: {k}")
            print(f"sza for {time}: {sza}")
            # print the dai_max and dai_list with two decimals
            print(f"DAI max for {time}: {[f'{dai_m:.2f}' for dai_m in dai_max]}")
            print(f"DAI list for {time}: {[f'{dai:.2f}' for dai in dai_list]}")

        cbar_ax = fig.add_axes([0.84, 0.12, 0.02, 0.8])
        cbar = fig.colorbar(contourfs[0], cax=cbar_ax)

        integer_locator = tick.MaxNLocator(integer=True)
        cbar.ax.yaxis.set_major_locator(integer_locator)
        cbar.ax.tick_params(labelsize=10)
        cbar.ax.set_title(r"LST($\theta$, $\phi$) - LST$_{\text{nadir}}$ [K]")

        plt.tight_layout(rect=[0, 0, 0.86, 1])
        plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/season_time_model_low_res', dpi=300)
        plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/season_time_model_high_res', dpi=600)

        plt.show()

class LandCoverAnalysis(ObservationDataframe):
    def __init__(self, dataframe, only_world_cover_years=False, pure_land_cover_pixel=False):
        super().__init__(dataframe)
        if only_world_cover_years:
            dataframe = self.dataframe[(self.dataframe["S3_time"].str[0:4].astype(int) == 2020) |
                                        (self.dataframe["S3_time"].str[0:4].astype(int) == 2021)]
        self.subsets = sub_dataframes.lc_subdfs(self.dataframe, pure_land_cover_pixel=pure_land_cover_pixel)
    def polar_plot(self, landcover=False, hotspot= True):
        if landcover is False:
            df = self.dataframe
        else:
            df = self.subsets[landcover]
        if hotspot:
            popt, std = directional_correction.get_dir_parameters(df, self.gain, self.offset)
            vin, rl, k = popt[0], popt[1], popt[2]

        else:
            popt, std = directional_correction.get_baseshape_parameter(df, self.gain, self.offset)
            vin, rl, k = popt[0], 0, 1
        figures.trd_plot(vin, rl, k)

    def all_polar_plots(self, hotspot=True):
        #generate a figure with a subplot for each landcover type
        fig, axs = plt.subplots(2, 3, subplot_kw={'projection': 'polar'}, figsize=(7.48, 5.61))
        axs[-1, -1].remove()  # Remove the last subplot to have only 5 plots

        # landcovers = ["General", "Permanent Water Bodies", "Built-up","Tree Cover", "Grassland", "Cropland"]
        landcovers = ["Permanent Water Bodies", "Grassland", "Built-up", "Tree Cover", "Cropland"]
        contourfs = []
        min_cbars = []
        max_cbars = []

        for i, landcover in enumerate(landcovers):
            ax = axs[i//3, i%3]
            if landcover == "General":
                df = self.dataframe
            else:
                df = self.subsets[landcover]
            if hotspot:
                popt, std = directional_correction.get_dir_parameters(df, self.gain, self.offset)
                vin, rl, k = popt[0], popt[1], popt[2]
            else:
                popt, std = directional_correction.get_baseshape_parameter(df, self.gain, self.offset)
                vin, rl, k = popt[0], 0, 1
            # contourfs.append(figures.trd_plot(vin, rl, k, ax=ax, title=landcover))
            if hotspot:
                max_cbar= 3
            else:
                max_cbar = 1.5
            if landcover == 'Permanent Water Bodies':
                landcover = "Water Bodies"
            contourf= figures.trd_plot(vin, rl, k, ax=ax, title=landcover, minimum_cbar=-4, maximum_cbar=max_cbar)
            contourfs.append(contourf)

            sza = 55
            dai_max = directional_anisotropy_index(vin, rl, k, sza)
            dai_list = directional_anisotropy_list(vin, rl, k, sza)
            print(f"Directional parameters for {landcover}: Vinnikov: {vin}, Roujean-Lagouarde: {rl}, k: {k}")
            print(f"sza for {landcover}: {sza}")
            # print the dai_max and dai_list with two decimals
            print(f"DAI max for {landcover}: {[f'{dai_m:.2f}' for dai_m in dai_max]}")
            print(f"DAI list for {landcover}: {[f'{dai:.2f}' for dai in dai_list]}")
            print(f"Parameter uncertainties for {landcover}: {std}")
            print(f"95% Confidence interval for {landcover}: Vinnikov: [{vin - 1.96*std[0]:.2f}, {vin + 1.96*std[0]:.2f}], "
                  f"Roujean-Lagouarde: [{rl - 1.96*std[1]:.2f}, {rl + 1.96*std[1]:.2f}], "
                  f"k: [{k - 1.96*std[2]:.2f}, {k + 1.96*std[2]:.2f}]")
        cbar_ax = fig.add_axes([0.82, 0.14, 0.03, 0.28])
        cbar = fig.colorbar(contourfs[0], cax=cbar_ax)

        integer_locator = tick.MaxNLocator(integer=True)
        cbar.ax.yaxis.set_major_locator(integer_locator)
        cbar.ax.tick_params()
        cbar.ax.set_title(r"LST($\theta$, $\phi$) - LST$_{\text{nadir}}$ [K]")
        plt.tight_layout()
        plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/landcover_model_low_res', dpi=300)
        plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/landcover_model_high_res', dpi=600)

    def spp_directional_effects(self):
        trd_coefficients = []
        labels = []

        landcovers = ["Permanent Water Bodies", "Grassland", "Built-up", "Tree Cover", "Cropland"]

        for i, landcover in enumerate(landcovers):
            if landcover == "General":
                df = self.dataframe
            else:
                df = self.subsets[landcover]

            popt, std, r2 = directional_correction.get_dir_parameters(df, self.gain, self.offset,return_r2=True)
            print(f"{landcover} + Vinnikov {popt[0]} + Roujean-Lagouarde {popt[1]} + k {popt[2]}")
            print(f"R^2 for {landcover}: {r2}")
            trd_coefficients.append(popt)
            labels.append(landcover)

        figures.trd_model_2dplot(trd_coefficients,labels)
        plt.tight_layout()
        plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/landcover_SPP_model_low_res', dpi=300)
        plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/landcover_SPP_model_high_res', dpi=600)

    def dir_effects(self, add_trendlines=True):
        # Create new subdictionary with the 4 desired subsets
        df_subset = {"Built-up": self.dataframe[(self.dataframe["land_cover"] == 50) & self.dataframe["pure land cover pixel"] == True],
                        "Permanent Water Bodies": self.dataframe[(self.dataframe["land_cover"] == 80) & self.dataframe["pure land cover pixel"] == True],
                        "Cropland": self.dataframe[(self.dataframe["land_cover"] == 40) & self.dataframe["pure land cover pixel"] == True],
                        "Grassland": self.dataframe[(self.dataframe["land_cover"] == 30) & self.dataframe["pure land cover pixel"] == True],
                        "Tree Cover": self.dataframe[(self.dataframe["land_cover"] == 10) & self.dataframe["pure land cover pixel"] == True]
                     }
        # df = df[(df["land_cover"]==80) & (df["pure land cover pixel"]==True)]

        total_pixels = len(self.dataframe)
        figures.combine_dir_effects_figures(df_subset, self.offset, self.gain, add_trendlines=add_trendlines,
                                            total_pixels=total_pixels)
        return

class LaiAnalysis(ObservationDataframe):
    def __init__(self, dataframe, lai_intervals=False):
        super().__init__(dataframe)
        if lai_intervals is False:
            self.lai_intervals = [(0, 0.5), (0.5, 1),(1, 1.5), (1.5, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6,10)]
        else:
            self.lai_intervals = lai_intervals
        self.subsets = sub_dataframes.lai_subdfs(self.dataframe, lai_intervals=self.lai_intervals)

    def all_polar_plots(self, hotspot=True, include_dir_par_lai_relation=False):
        #generate a figure with a subplot for each landcover type
        lai_intervals= list(self.subsets.keys())
        nr_intervals = len(lai_intervals)
        cols = 3
        rows = -(-nr_intervals // cols)
        fig, axs = plt.subplots(rows, cols, subplot_kw={'projection': 'polar'}, figsize=(7.48, 5.61))

        contourfs = []
        vinnikov_parameters = []
        rls = []
        ks = []
        v_uncertainty = []
        r_uncertainty = []
        k_uncertainty = []


        for i, lai_interval in enumerate(lai_intervals):
            print(i)
            ax = axs[i//3, i%3]
            if lai_interval == "General":
                df = self.dataframe
            else:
                df = self.subsets[lai_interval]
            if hotspot:
                popt, std = directional_correction.get_dir_parameters(df, self.gain, self.offset)
                vin, rl, k = popt[0], popt[1], popt[2]
                vin_std, rl_std, k_std = std[0], std[1], std[2]
                vinnikov_parameters.append(vin)
                v_uncertainty.append(vin_std)
                rls.append(rl)
                r_uncertainty.append(rl_std)
                ks.append(k)
                k_uncertainty.append(k_std)


            else:
                popt, std = directional_correction.get_baseshape_parameter(df, self.gain, self.offset)
                vin, rl, k = popt[0], 0, 1
                vin_std, rl_std, k_std = std[0][0], 0, 0

                vinnikov_parameters.append(vin)
                v_uncertainty.append(vin_std)

            # contourfs.append(figures.trd_plot(vin, rl, k, ax=ax, title=landcover))
            contourf= figures.trd_plot(vin, rl, k, ax=ax, title=f'[{lai_interval}]', minimum_cbar=-1.5, maximum_cbar=3)
            contourfs.append(contourf)

            sza = 55
            dai_max = directional_anisotropy_index(vin, rl, k, sza)
            dai_list = directional_anisotropy_list(vin, rl, k, sza)
            print(f"Directional parameters for {lai_interval}: Vinnikov: {vin}, Roujean-Lagouarde: {rl}, k: {k}")
            print(f"sza for {lai_interval}: {sza}")
            # print the dai_max and dai_list with two decimals
            print(f"DAI max for {lai_interval}: {[f'{dai_m:.2f}' for dai_m in dai_max]}")
            print(f"DAI list for {lai_interval}: {[f'{dai:.2f}' for dai in dai_list]}")
            print(f"Parameter uncertainties for {lai_interval}: Vinnikov: {vin_std}, Roujean-Lagouarde: {rl_std}, k: {k_std}")
            # print the 95% confidence interval for each parameter by adding and subtracting 1.96*std to the parameter
            print(f"95% Confidence interval for {lai_interval}: Vinnikov: [{vin - 1.96*vin_std:.2f}, {vin + 1.96*vin_std:.2f}], "
                  f"Roujean-Lagouarde: [{rl - 1.96*rl_std:.2f}, {rl + 1.96*rl_std:.2f}], "
                  f"k: [{k - 1.96*k_std:.2f}, {k + 1.96*k_std:.2f}]")

        cbar_ax = fig.add_axes([0.875, 0.16, 0.02, 0.73])
        cbar = fig.colorbar(contourfs[0], cax=cbar_ax)

        integer_locator = tick.MaxNLocator(integer=True)
        cbar.ax.yaxis.set_major_locator(integer_locator)
        cbar.ax.set_title(r"LST($\theta$, $\phi$) - LST$_{\text{nadir}}$ [K]")
        plt.text(0.45,0,s='LAI interval [-]', ha='center', va='bottom', transform=plt.gcf().transFigure)

        plt.tight_layout(rect=[0.0, 0.0, 0.88, 1])
        plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/lai_model_low_res', dpi=300)
        plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/lai_model_high_res', dpi=600)

        if include_dir_par_lai_relation:
            plt.figure(figsize=(5.61, 2.81))

            x_ticks = np.array(range(len(lai_intervals)))
            if hotspot:
                # fig, ax = plt.subplots()
                # plt.errorbar(x_ticks[:], rls[:], yerr=r_uncertainty[:], fmt='-o', label="Roujean-Lagouarde [K]", capsize=2)
                # plt.errorbar(x_ticks[:], ks[:], yerr=k_uncertainty[:], fmt='-o', label = "k [-]", capsize=2)
                plt.plot(x_ticks[:], rls[:], '-o', label="Roujean-Lagouarde [K]")
                plt.plot(x_ticks[:], ks[:], '-o', label = "k [-]")

            x_tick_labels = [f"[{lai_interval[0]} - {lai_interval[1]}]" for lai_interval in self.lai_intervals]
            # plt.errorbar(x_ticks, vinnikov_parameters, yerr=v_uncertainty, fmt='-o', label="Vinnikov [K]", capsize=2)
            plt.plot(x_ticks, vinnikov_parameters, '-o', label="Vinnikov [K]")
            plt.xticks(x_ticks, x_tick_labels)
            plt.hlines(0, -1, len(lai_intervals)+2, colors='k', linestyles='--')
            plt.xlim([-0.5, len(lai_intervals)-0.5])
            plt.xlabel("LAI interval [-]")
            plt.ylabel("Directional Coefficient")
            # ax.set_ylabel("Vin")

            plt.ylim([-4,7.5])
            handles, labels = plt.gca().get_legend_handles_labels()
            handles = [handles[0], handles[2], handles[1]]
            labels = [labels[0], labels[2], labels[1]]

            # Create legend with reversed order
            plt.legend(handles, labels,loc='upper left', ncol = 2)
            plt.tight_layout()
            plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/lai_model_dir_par_lineplot_low_res', dpi=300)
            plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/lai_model_dir_par_lineplot_high_res', dpi=600)

    def spp_directional_effects(self):
        trd_coefficients = []
        labels = []
        lai_intervals = list(self.subsets.keys())

        for i, lai_interval in enumerate(lai_intervals):
            print(i)
            if lai_interval == "General":
                df = self.dataframe
            else:
                df = self.subsets[lai_interval]

            popt, std, r2 = directional_correction.get_dir_parameters(df, self.gain, self.offset, return_r2=True)
            print(f"{lai_interval} + Vinnikov {popt[0]} + Roujean-Lagouarde {popt[1]} + k {popt[2]}")
            print(f"R^2 for {lai_interval}: {r2}")
            trd_coefficients.append(popt)
            labels.append("["+lai_interval+"]")

        figures.trd_model_2dplot(trd_coefficients,labels, lai = True)
        plt.legend(loc='lower center',  ncol=2)

        plt.tight_layout()
        plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/lai_SPP_model_low_res', dpi=300)
        plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/lai_SPP_model_high_res', dpi=600)



def paper_results():
    paper_sample = "/data/tir_vol1/louis/Sen_ET/flanders_earthdata_2019_2024/Ecostress/large_sample.pkl"
    df = pd.read_pickle(paper_sample)

    # observations = ObservationStats(df)
    # RESULTS: DATASETS: TIMESERIES OBSERVATION PAIRS
    # # observations.boxplot_timeseries(use_violin_plot=False, cross_calibrated=False)
    #
    # # RESULTS: DATASETS: OBSERVATIONS TABLE
    # observations.general_dataframe_stats()
    # #
    # # # RESULTS: DATASETS: SAMPLING polar plots
    # observations.polar_plot_observations()
    # #
    # # # RESULTS: DATASETS: SAMPLING histogram of angles
    # # # observations.plot_satellite_angle_distributions()
    # #
    # # # RESULTS: CALIBRATION: CALIBRATION FIGURE
    # cal = CalibrationFigure(df)
    # cal.get_figure()
    # #
    # # # RESULTS: DIRECTIONAL EFFECTS: DIRECTIONAL EFFECTS GENERAL
    #
    # dir_effects = DirectionalFigures(df)
    # dir_effects.vza_effects()
    # # # dir_effects.hotspot_effects(combine_images=True)
    # # #
    # # # # # RESULTS: DIRECTIONAL EFFECTS: TIME ANALYSIS
    # time = TimeAnalysis(df)
    # time.dir_effects("combined",  add_trendlines=True)
    # #
    # # # # RESULTS: DIRECTIONAL MODELS: POLAR PLOTS
    time = TimeAnalysis(df, remove_observation_with_large_spread=True, restrictive_cloud_layer=True)
    # # # # # GENERAL
    time.polar_plot()
    # # # # # # # WINTER VS SUMMER
    time.season_polar_plots()
    # # # # # # # MORNING VS EVENING
    time.tod_polar_plots()
    # # # MORNING WINTER VS MORNING SUMMER VS EVENING WINTER VS EVENING SUMMER
    # time.all_polar_plots()
    # #
    # # RESULTS: DIRECTIONAL MODELS: POLAR PLOTS Land Cover
    # lc = LandCoverAnalysis(df, only_world_cover_years= False, pure_land_cover_pixel=True)
    # lc.all_polar_plots()
    # lc.dir_effects(add_trendlines=True)
    # lc.spp_directional_effects()
    # #
    # # RESULTS: DIRECTIONAL MODELS: POLAR PLOTS LAI
    # lai = LaiAnalysis(df, lai_intervals=[(0.0, 0.25), (0.25, 0.5),(0.5, 0.75), (0.75, 1), (1, 2), (2,8)])
    # lai.all_polar_plots(include_dir_par_lai_relation= True)
    # lai.spp_directional_effects()

    # # # RESULTS: VALIDATION: GENERAL CORRECTION
    # val = Validation(df, validation_year=2023, only_directional_valdata=True)
    # # print("General correction")
    # # val.general_correction()
    # # print("Morning/Night correction")
    # # val.case_specific_correction(time= True, season=False, land_cover=False)
    # print("season correction")
    # val.case_specific_correction(time= False, season=True, land_cover=False)
    # print("season and tod correction")
    # val.case_specific_correction(time= True, season=True, land_cover=False)
    # # print("land cover correction")
    # # val.case_specific_correction(time=False, season=False,land_cover=True)
    # # print("land cover and tod correction")
    # # val.case_specific_correction( time=True, season=False, land_cover=True)
    # print("land cover and season correction")
    # val.case_specific_correction(time=False, season=True, land_cover=True)
    # print("land cover, season and tod correction")
    # val.case_specific_correction(time=True, season=True, land_cover=True)
    #
    # #
    # # print("LAI correction")
    # # val.lai_based_correction()
    #
    # #
    # #
    plt.show()
    return


def main(config):
    df= pd.read_pickle(config.get("pickle_file"))
    observations = ObservationStats(df,remove_observation_with_large_spread=True, restrictive_cloud_layer=True)
    #
    # # OBSERVATION TIMESERIES
    observations.boxplot_timeseries(include_angles_spread=True, use_violin_plot=False, cross_calibrated=False)

    # CALIBRATION
    # cal = CalibrationFigure(df)
    # cal.get_figure()

    # # DIRECTIONAL EFFECTS
    # time = TimeAnalysis(df, remove_observation_with_large_spread=True, restrictive_cloud_layer=True)
    # time.dir_effects(None,  add_trendlines=True)
    # time.dir_effects("Morning", add_trendlines=True)
    # time.dir_effects("Evening", add_trendlines=True)
    # time.dir_effects("Morning Winter", add_trendlines=True)
    # time.dir_effects("Evening Winter", add_trendlines=True)
    # time.dir_effects("Morning Summer", add_trendlines=True)
    # time.dir_effects("Evening Summer",  add_trendlines=True)


    # DIRECTIONAL MODELS
    time = TimeAnalysis(df, remove_observation_with_large_spread=True, restrictive_cloud_layer=True)
    time.all_polar_plots(hotspot=True)
    # time.polar_plot()
    # time.polar_plot(time="Morning")
    # time.polar_plot(time = "Evening")
    # time.polar_plot(time = "Winter")
    # time.polar_plot(time ="Summer")
    #
    lc = LandCoverAnalysis(df, only_world_cover_years=False, pure_land_cover_pixel=True)
    lc.all_polar_plots(hotspot=True)
    # lai = LaiAnalysis(df, lai_intervals=[(0, 0.5), (0.5, 1),(1, 1.5), (1.5, 2), (2, 4), (4,10)])
    # lai.all_polar_plots(hotspot=True, include_dir_par_lai_relation=True)



    # cal = CalibrationFigure(df)
    # cal.boxplot_timeseries()
    # obs = ObservationStats(df, group_by_observation=True)
    # obs.boxplot_timeseries()
    # plt.show()

    #VALIDATION
    # val = Validation(df, validation_year=2023)
    # print("General correction")
    # val.general_correction()
    # val.lai_based_correction()
    # val.case_specific_correction(land_cover = True)
    #
    # print("LAI based correction")
    # # val.lai_based_correction()
    # #
    # print("Time correction")
    # val.case_specific_correction(time= True,season=False, land_cover=False)
    # print("Season correction")
    # val.case_specific_correction(time= False,season=True, land_cover=False)
    # print("Time and season correction")
    # val.case_specific_correction(time= True,season=True, land_cover=False)
    # print("Land cover correction")
    # val.case_specific_correction(time= False,season=False, land_cover=True)
    # print("Time and land cover correction")
    # val.case_specific_correction(time= True,season=False, land_cover=True)
    # print("Season and land cover correction")
    # val.case_specific_correction(time= False,season=True, land_cover=True)
    # print("Time, season and land cover correction")
    # val.case_specific_correction(time= True,season=True, land_cover=True)
    #
    # # val.calibration_figure()
    # # val.directional_effects()
    # # val.lai_based_correction()
    # # val.case_specific_correction(time= True, season=True, land_cover=True)

    plt.show()


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, '../..', "config.json")
    with open(config_path, "r") as config_file:
        config = json.load(config_file)
    # main(config)
    paper_results()
