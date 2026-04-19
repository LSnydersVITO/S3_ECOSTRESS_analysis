from numpy.core.function_base import linspace
from numpy.distutils.misc_util import blue_text
from scipy.constants import point

from src.dataframes import sub_dataframes
from src.dataframes import cross_calibration
from src import figures
from src  import statistics
from src.analysis.QA import remove_ecostress_line_pattern, z_score_screening, ecostress_qc_screening, iqr_screening

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib import ticker
from matplotlib.patches import Patch

plt.style.use("/home/louis_snyders/Private/PycharmProjects/aries_data_analysis/scienctific_paper.mplstyle")

class ObservationDataframe:
    """
    A class to represent an observation dataframe.
    """
    def __init__(self, dataframe, remove_observation_with_large_spread=True, restrictive_cloud_layer =True):
        self.dataframe = dataframe
        self.prepare_df(remove_observation_with_large_spread= remove_observation_with_large_spread, restrictive_cloud_layer=restrictive_cloud_layer)
        self.gain, self.offset, _,_ = cross_calibration.get_cross_calibration_parameters(self.dataframe, only_bias=False)

    def prepare_df(self, remove_observation_with_large_spread=True, restrictive_cloud_layer =True):
        self.dataframe = self.dataframe.dropna()
        self.dataframe = ecostress_qc_screening(self.dataframe)
        try:
            self.cloud_removal_v001() # TODO: check if this is still necessary after the ecostress_qc_screening
        except KeyError:
            pass
        self.remove_angle_empty_rows()
        self.group_by_observation()
        self.remove_wrong_solar_angles()
        if restrictive_cloud_layer:
            self.remove_cloud_holes() # TODO: check if this is still necessary after the ecostress_qc_screening
        if remove_observation_with_large_spread:
            self.remove_observation_with_large_spread()
        # self.dataframe = z_score_screening(self.dataframe, z_score=2)
        self.dataframe = iqr_screening(self.dataframe)

    def group_by_observation(self):
        self.dataframe = sub_dataframes.group_by_observation(self.dataframe)

    def remove_observation_with_large_spread(self, temperature_offset = 5):
        # get median lst difference for the whole dataframe
        lst_differences = self.dataframe["lst_S3hr"] - self.dataframe["validation_LST"]
        med = np.median(lst_differences)
        print("Median of of all observations: ", med)
        print("upper bound: ", med + temperature_offset)
        print("lower bound: ", med - temperature_offset)
        observations = self.dataframe.groupby("S3_time")
        for observation in observations:
            # get Q1 and Q3 from dataframe difference between S3 and validation LST for each observation
            T_differences = list(observation[1]["lst_S3hr"] - observation[1]["validation_LST"])
            Q1 = np.percentile(T_differences, 25)
            Q2 = np.percentile(T_differences, 50)
            Q3 = np.percentile(T_differences, 75)
            IQR = Q3 - Q1
            # if IQR > 5 or Q2 < -2 or Q2 > 7:
            if  Q2 < med - temperature_offset or Q2 > med + temperature_offset:
                # remove the observation from the dataframe
                self.dataframe = self.dataframe[self.dataframe["S3_time"] != observation[0]]

    def remove_angle_empty_rows(self):
        df = self.dataframe
        df = df[(df["original_S3_vza"] != 0.0) & (df["original_S3_vaa"] != 0.0) & (df["original_S3_sza"] != 0.0) & (
                    df["original_S3_saa"] != 0.0)]
        self.dataframe = df

    def remove_wrong_solar_angles(self):
        df = self.dataframe
        bad_indices = df[(df["validation_saa"] > 270)&((df["validation_sza"] < 90))|(df["validation_saa"] < 90)&((df["validation_sza"] < 90))].index
        df.drop(bad_indices, inplace=True)
        self.dataframe = df

    def remove_cloud_holes(self):
        df = self.dataframe
        df = df[(df["validation_CloudMask_restricted"] == True)]
        self.dataframe = df

    def cloud_removal_v001(self):
        df = self.dataframe
        #  if the cloud mask value "validation_CloudMask" is 1,3,33 or 35 the pixel is cloud free and should be kept
        df = df[(df["validation_CloudMask"] == 1) | (df["validation_CloudMask"] == 3) | (
                    df["validation_CloudMask"] == 33) | (df["validation_CloudMask"] == 35)]
        df = df.drop(columns=["validation_CloudMask"])

        self.dataframe = df

    def polar_plot_observations(self, combine_into_one_figure=False):
        combine_into_one_figure = True
        if not combine_into_one_figure:
            figures.sampling_polar_plot(self.dataframe, object="Sentinel-3", ax=None)
            figures.sampling_polar_plot(self.dataframe, object="ECOSTRESS", ax=None)
            figures.sampling_polar_plot(self.dataframe, object="Sun", ax=None)

        else:
            fig, ax = plt.subplots(1, 3, subplot_kw={'projection': 'polar'})
            figures.sampling_polar_plot(self.dataframe, object="Sentinel-3", ax=ax[0])
            figures.sampling_polar_plot(self.dataframe, object="ECOSTRESS", ax=ax[1])
            figures.sampling_polar_plot(self.dataframe, object="Sun", ax=ax[2])
            # add legend that contains two items, one for the morning and one for the evening. It should be points

            legend_handles = [
                plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='r', markersize=5, label='Morning'),
                plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='b', markersize=5, label='Night')]
            fig.legend(handles=legend_handles, loc='upper right', bbox_to_anchor=(0.985, 0.97))

            plt.tight_layout()
            plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/polar_plot_sampling_low_res', dpi=300)
            plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/polar_plot_sampling_high_res', dpi=600)
            # plt.subplots_adjust(top=0.85)

    def plot_satellite_angle_distributions(self):
        figures.sat_angular_sampling(self.dataframe)

class ObservationStats(ObservationDataframe):
    """
    A class to represent the statistics of an observation dataframe.
    """
    def __init__(self, dataframe, group_by_observation=False, remove_observation_with_large_spread=True, restrictive_cloud_layer =False):
        super().__init__(dataframe, remove_observation_with_large_spread=remove_observation_with_large_spread, restrictive_cloud_layer=restrictive_cloud_layer)
        if group_by_observation:
            self.dataframe = sub_dataframes.group_by_observation(self.dataframe)
        else:
            self.dataframe = self.dataframe

    def combine_observations(self, dict):
        s3times = []
        for s3time, value in dict.items():
            s3times.append(s3time)

        new_dict = {}
        for i in range(len(s3times)):
            if " (2)" in s3times[i]:
                idx = s3times.index(s3times[i][:-4])
                new_dict[s3times[idx]] = {"Number of pixel pairs": dict[s3times[i]]["Number of pixel pairs"] + dict[s3times[idx]]["Number of pixel pairs"],
                                            "Ecostress time": dict[s3times[i]]["Ecostress time"]}
            else:
                new_dict[s3times[i]] = dict[s3times[i]]

        s3times = []
        for s3time, value in new_dict.items():
            s3times.append(s3time)

        newest_dict = {}
        break_next = False
        for i in range(len(s3times)):
            if break_next:
                break_next = False
                continue
            # create 10 minute time interval
            time_range = pd.Interval(pd.to_datetime(s3times[i])-pd.Timedelta(minutes=10), pd.to_datetime(s3times[i]) + pd.Timedelta(minutes=10))
            # check if any of the other times are within the time range
            for j in range(i+1, len(s3times)):

                if pd.to_datetime(s3times[j]) in time_range:
                    newest_dict[s3times[i]] = {"Number of pixel pairs": new_dict[s3times[i]]["Number of pixel pairs"] + new_dict[s3times[j]]["Number of pixel pairs"],
                                            "Ecostress time": new_dict[s3times[i]]["Ecostress time"]}
                    break_next = True
                    break
            else:
                newest_dict[s3times[i]] = new_dict[s3times[i]]


        return newest_dict

    def general_dataframe_stats(self, combine_tiles=False):
        # if combine_tiles:
        #     dataframe = sub_dataframes.group_by_observation(self.dataframe)
        # else:
        #     dataframe = self.dataframe

        # groups = dataframe.groupby(dataframe['S3_time'])
        # del dataframe
        # dic={}
        # for name, group in groups:
        #     pixel_pairs = len(group)
        #     val_time = group['validation_time'].unique()[0].split("T")[1]
        #     val_time = f"{val_time[0:2]}:{val_time[2:4]}:{val_time[4:6]}"
        #
        #     if name not in dic:
        #         dic[name] = {"Number of pixel pairs": pixel_pairs,
        #                      "Ecostress time": val_time}
        #     else:
        #         if dic[name]["Ecostress time"] != val_time:
        #             name_2 = name + " (2)"
        #             dic[name_2] = {"Number of pixel pairs": pixel_pairs,
        #                            "Ecostress time": val_time}
        #         else:
        #
        #             dic[name]["Number of pixel pairs"] += pixel_pairs
        # del groups

        #
        # # order the dictionary by date
        # dic = dict(sorted(dic.items()))
        # combined_dict = self.combine_observations(dic)
        # print("After combining observations")
        # print(f"Total observations: {len(combined_dict)}")
        # print(f"Total number of pixel pairs: {sum([value['Number of pixel pairs'] for key, value in combined_dict.items()])}")
        # for key, value in combined_dict.items():
        #     print(f"statistics for {key} - Number of pixel pairs: {value['Number of pixel pairs']} - Ecostress time: {value['Ecostress time']}")
        # statistics.df_time_subset_stats(self.dataframe)
        statistics.general_dataframe_stats(self.dataframe)

    def general_dataframe_stats_multiple_df(self, paths):
        dic = {}
        for path in paths:
            df = pd.read_pickle(path)
            df = df.dropna()
            groups = df.groupby(df['S3_time'])
            del df
            for name, group in groups:
                pixel_pairs = len(group)
                val_time = group['validation_time'].unique()[0].split("T")[1]
                val_time = f"{val_time[0:2]}:{val_time[2:4]}:{val_time[4:6]}"

                if name not in dic:
                    dic[name] = {"Number of pixel pairs": pixel_pairs,
                                 "Ecostress time": val_time}
                else:
                    if dic[name]["Ecostress time"] != val_time:
                        name_2 = name + " (2)"
                        dic[name_2] = {"Number of pixel pairs": pixel_pairs,
                                          "Ecostress time": val_time}
                    else:

                        dic[name]["Number of pixel pairs"] += pixel_pairs
            del groups

        print(f"Total observations: {len(dic)}")
        print(f"Total number of pixel pairs: {sum([value['Number of pixel pairs'] for key, value in dic.items()])}")
        # order the dictionary by date
        dic = dict(sorted(dic.items()))
        for key, value in dic.items():
            print(f"statistics for {key} - Number of pixel pairs: {value['Number of pixel pairs']} - Ecostress time: {value['Ecostress time']}")

        combined_dict = self.combine_observations(dic)
        print("After combining observations")
        print(f"Total observations: {len(combined_dict)}")
        print(f"Total number of pixel pairs: {sum([value['Number of pixel pairs'] for key, value in combined_dict.items()])}")
        for key, value in combined_dict.items():
            print(f"statistics for {key} - Number of pixel pairs: {value['Number of pixel pairs']} - Ecostress time: {value['Ecostress time']}")

    def time_stats(self):
        statistics.df_time_subset_stats(self.dataframe)

    def boxplot_timeseries(self, show_title = False, include_angles_spread=False, use_violin_plot=False, cross_calibrated=False):
        def get_data():
            for name, group in groups:
                year = name[0:4]
                if year not in errors_by_year:
                    # if cross_calibrated:
                    #     errors_by_year[year] = [list((group["lst_S3hr"] - self.offset)/self.gain - group["validation_LST"])]
                    errors_by_year[year] = [list(group["lst_S3hr"] - group["validation_LST"])]
                    vza_eco_by_year[year] = [list(group["validation_vza"])]
                    vza_s3_by_year[year] = [list(group["original_S3_vza"])]
                    vaa_eco_by_year[year] = [list(group["validation_vaa"])]
                    vaa_s3_by_year[year] = [list(group["original_S3_vaa"])]

                    dates_by_year[year] = [name[6:8] + "/" + name[4:6]]
                    # set morning color to red and evening color to blue
                    colors_by_year[year] = ["r" if int(name[9:11]) < 12 else "b"]
                else:
                    # errors_by_year[year].append(list((group["lst_S3hr"] - self.offset)/self.gain - group["validation_LST"]))
                    errors_by_year[year].append(list(group["lst_S3hr"] - group["validation_LST"]))
                    vza_eco_by_year[year].append(list(group["validation_vza"]))
                    vza_s3_by_year[year].append(list(group["original_S3_vza"]))
                    vaa_eco_by_year[year].append(list(group["validation_vaa"]))
                    vaa_s3_by_year[year].append(list(group["original_S3_vaa"]))

                    dates_by_year[year].append(name[6:8] + "/" + name[4:6])
                    colors_by_year[year].append("r" if int(name[9:11]) < 12 else "b")

        groups = self.dataframe.groupby("S3_time")
        errors_by_year = {}
        dates_by_year = {}
        colors_by_year = {}
        vza_s3_by_year = {}
        vza_eco_by_year = {}
        vaa_s3_by_year = {}
        vaa_eco_by_year = {}

        get_data()

        # for each year, create a subplot with the boxplot timeseries and place the years in two columns
        # fig, ax = plt.subplots(len(errors_by_year) // 2, 2, figsize=(10, 6), frameon=False)
        fig, ax = plt.subplots(len(errors_by_year) // 2, 2, figsize= (7.48, 5.61*1.05), frameon=False, constrained_layout=True,
                               )

        for i, (year, errors) in enumerate(errors_by_year.items()):
            row = i // 2
            col = i % 2
            if use_violin_plot:
                vplot = ax[row, col].violinplot(errors, showmedians=True)
                ax[row, col].set_xticks(range(1, len(dates_by_year[year]) + 1))
                ax[row, col].set_xticklabels(dates_by_year[year])
            else:
                bplot = ax[row, col].boxplot(errors, labels=dates_by_year[year], showfliers=False, patch_artist=True)
                for patch, color in zip(bplot['boxes'], colors_by_year[year]):
                    patch.set_facecolor(color)
                for median in bplot['medians']:
                    median.set(color='k', linewidth=1)
                # ax[row, col].spines['top'].set_visible(False)
                # ax[row, col].spines['right'].set_visible(Fals
                # ax[row, col].set_xticklabels(dates_by_year[year])

                ax[row, col].xaxis.set_major_locator(ticker.MultipleLocator(2))
                ax[row, col].xaxis.set_minor_locator(ticker.MultipleLocator(1))
                ax[row, col].xaxis.set_minor_locator(ticker.FixedLocator(range(1, len(dates_by_year[year])+1,2)))
                print(list(range(0, len(dates_by_year[year]), 2)))
                ax[row, col].xaxis.set_major_locator(ticker.FixedLocator(range(2, len(dates_by_year[year])+1,2)))
                print(list(range(1, len(dates_by_year[year]), 2)))
                print(dates_by_year[year][::2])
                print(dates_by_year[year][1::2])
                ax[row, col].xaxis.set_minor_formatter(ticker.FixedFormatter(dates_by_year[year][::2]))
                ax[row, col].xaxis.set_major_formatter(ticker.FixedFormatter(dates_by_year[year][1::2]))
                ax[row, col].tick_params(axis='x', which='minor', length=15)
                ax[row, col].tick_params(axis='x', which='major', length=4)

            ax[row, col].set_xlabel(f"{year}")
            ax[row, col].axhline(0, color="k", linestyle="--")
            ax[row, col].set_yticks(linspace(-9, 9, 7))
            ax[row, col].set_ylim(-7.5, 8.9)

        # Add a title to the figure
        if show_title:
            fig.suptitle("Boxplot timeseries of  $\Delta$ LST between S3 and ECOSTRESS")
        # add one legend for all years that shows the morning and evening colors
        legend_handles = [
            Patch(color="red", label='Morning'),
            Patch(color="blue", label='Night')
        ]
        fig.legend(handles=legend_handles,loc='lower center', bbox_to_anchor=(0.5, 0))
            # plt.box(None, edgecolor='k', label='Morning', lw=4, marker='s', markersize=10),
            #                 plt.Line2D([0], [0], color='b', lw=4, label='Night', marker='s', markersize=10)],
            #        loc='lower center', bbox_to_anchor=(0.5, 0))

        fig.text(0.00, 0.5, '$\Delta$ LST [K]', va='center', rotation='vertical')

        plt.tight_layout(rect=[0, 0.05, 1, 1])
        fig.savefig('/data/tir_vol1/louis/Sen_ET/paper results/boxplot_timeseries_low_res', dpi=300)
        fig.savefig('/data/tir_vol1/louis/Sen_ET/paper results/boxplot_timeseries_high_res', dpi=600)

        if include_angles_spread:
            fig, ax = plt.subplots(len(errors_by_year) // 2, 2, figsize=(10, 6))
            for i, (year, errors) in enumerate(errors_by_year.items()):
                row = i // 2
                col = i % 2
                bplot_vza_eco = ax[row, col].boxplot(vza_eco_by_year[year], labels=dates_by_year[year], showfliers=False, patch_artist=True)
                bplot_vza_s3 = ax[row, col].boxplot(vza_s3_by_year[year], labels=dates_by_year[year], showfliers=False, patch_artist=True)
                for patch, color in zip(bplot_vza_eco['boxes'], colors_by_year[year]):
                    patch.set_facecolor('k')
                for patch, color in zip(bplot_vza_s3['boxes'], colors_by_year[year]):
                    patch.set_facecolor('r')

                ax[row, col].set_title(f"{year}")
                ax[row, col].set_ylabel("VZA [degrees]")
                # ax[row, col].set_xlabel("Day of year")
                ax[row, col].axhline(0, color="k", linestyle="--")
            # Add a title to the figure
            if show_title:
                fig.suptitle("Boxplot timeseries of VZA between S3 and ECOSTRESS")
            plt.tight_layout()

            fig, ax = plt.subplots(len(errors_by_year) // 2, 2, figsize=(10, 6))
            for i, (year, errors) in enumerate(errors_by_year.items()):
                row = i // 2
                col = i % 2
                bplot_vaa_eco = ax[row, col].boxplot(vaa_eco_by_year[year], labels=dates_by_year[year], showfliers=False, patch_artist=True)
                bplot_vaa_s3 = ax[row, col].boxplot(vaa_s3_by_year[year], labels=dates_by_year[year], showfliers=False, patch_artist=True)
                for path in bplot_vaa_eco['boxes']:
                    path.set_facecolor('k')
                for path in bplot_vaa_s3['boxes']:
                    path.set_facecolor('r')



                ax[row, col].set_title(f"{year}")
                ax[row, col].set_ylabel("VAA [degrees]")
                # ax[row, col].set_xlabel("Day of year")
                ax[row, col].axhline(0, color="k", linestyle="--")
