import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import Patch
from observation_dataframe import ObservationDataframe
from dataframes import cross_calibration
from dataframes import directional_correction
from dataframes import sub_dataframes
from dataframes import dataframes




class Validation(ObservationDataframe):
    def __init__(self, dataframe, validation_year=2023, only_directional_valdata = False):
        super().__init__(dataframe)

        self.validation_year = validation_year
        # put the years 2019-2022 in a dataframe as training data and put the year 2023 in a dataframe as validation data
        self.train_df = self.dataframe[self.dataframe["S3_time"].str[:4].astype(int) != validation_year]
        self.gain, self.offset,_,_ = cross_calibration.get_cross_calibration_parameters(self.train_df, only_bias=False)

        self.val_df = self.dataframe[self.dataframe["S3_time"].str[:4].astype(int) == validation_year]

        if only_directional_valdata: # remove datapoints for which the absolute differce between the vza of S3 and the validation satellite are less than 10
            self.val_df = self.val_df[np.abs(self.val_df["original_S3_vza"] - self.val_df["validation_vza"]) > 0]

    def general_correction(self):
        def create_boxplot(ax, groups, orig_errors, cal_errors, dir_corr_errors, x_labels, x_label, y_label, add_general_boxplot = False):
            colors = ['darkslategrey', 'teal', 'mediumseagreen']
            ax.boxplot(orig_errors,positions=[i - 0.2 for i in range(len(groups))], widths = 0.15 ,showfliers = False, patch_artist =True,boxprops = {"facecolor":colors[0]}, medianprops={"color":"black"})
            ax.boxplot(cal_errors, positions=[i for i in range(len(groups))], widths=0.15,showfliers = False, patch_artist =True,boxprops = {"facecolor":colors[1]}, medianprops={"color":"black"})
            ax.boxplot(dir_corr_errors, positions=[i + 0.2 for i in range(len(groups))],widths = 0.15, showfliers = False, patch_artist =True,boxprops = {"facecolor":colors[2]} , medianprops={"color":"black"})

            if add_general_boxplot:
                orig_errors_one_box = [item for sublist in orig_errors for item in sublist]
                cal_errors_one_box = [item for sublist in cal_errors for item in sublist]
                dir_corr_errors_one_box = [item for sublist in dir_corr_errors for item in sublist]
                ax.boxplot([orig_errors_one_box], positions= [-2], widths=0.15, showfliers = False, patch_artist =True,boxprops = {"facecolor":colors[0]}, medianprops = {"color":'black'})
                ax.boxplot([cal_errors_one_box], positions=[-1.8], widths=0.15, showfliers = False, patch_artist =True,boxprops = {"facecolor":colors[1]}, medianprops = {"color":'black'})
                ax.boxplot([dir_corr_errors_one_box], positions=[-1.6], widths=0.15, showfliers = False, patch_artist =True,boxprops = {"facecolor":colors[2]}, medianprops = {"color":'black'})
                # add vertical lines to separate the general boxplot from the other boxplots
                # ax.vlines(-0.7, -6, 6, colors='black', linestyles='dashed')
                x_labels = ["All observations"] + x_labels

            tick_pos = [-1.8* add_general_boxplot] + [i for i in range(len(groups))] if add_general_boxplot else [i for i in range(len(groups))]
            ax.set_xticks(tick_pos)
            ax.set_xticklabels(x_labels)
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label, rotation='vertical')
            legend_handles = [
                Patch(color=colors[0], label='Original'),
                Patch(color=colors[1], label='Cross-calibrated'),
                Patch(color=colors[2], label='Directionally corrected')
            ]
            ax.legend(handles=legend_handles, loc='lower center', ncols=3)
            ax.hlines(0, -3, len(groups)+1, colors='black')
            # set the x-axis limits
            ax.set_xlim(-2.5, len(groups))
            ax.set_ylim(-6.9,6.9)

        def boxplot_timeseries(groups):
            fig, ax = plt.subplots(figsize=(7.48,3.74))
            orig_errors = [list(group["lst_S3hr"] - group["validation_LST"]) for name, group in groups]
            cal_errors = [list(group["S3 cross-calibrated"] - group["validation_LST"]) for name, group in groups]
            dir_corr_errors = [
                list(group["directionally corrected lst_S3hr"] - group["directionally corrected validation_LST"]) for
                name, group in groups]
            x_labels = [name[6:8]+'/'+ name[4:6] for name, group in groups]
            y_label = "$\mathregular{LST_{S3} - LST_{ECOSTRESS}}$ [K]"
            create_boxplot(ax, groups, orig_errors, cal_errors, dir_corr_errors, x_labels, "Date", y_label, add_general_boxplot=True)

        def boxplot_vza(df, degrees=5):
            df["vza_diff"] = df["original_S3_vza"] - df["validation_vza"]
            df["vza_diff"] = df["vza_diff"].apply(
                lambda x: int((x + 5) / degrees) * degrees if x >= 0 else int((x - 5) / degrees) * degrees)
            groups = df.groupby("vza_diff")
            fig, ax = plt.subplots()
            orig_errors = [list(group["lst_S3hr"] - group["validation_LST"]) for name, group in groups]
            cal_errors = [list(group["S3 cross-calibrated"] - group["validation_LST"]) for name, group in groups]
            dir_corr_errors = [
                list(group["directionally corrected lst_S3hr"] - group["directionally corrected validation_LST"]) for
                name, group in groups]
            x_labels = [f"[{name - 5}:{name + 5}]" for name, group in groups]
            create_boxplot(ax, groups, orig_errors, cal_errors, dir_corr_errors, x_labels, "VZA S3 - VZA ECOSTRESS [°]",
                           "LST S3 - LST ECOSTRESS [K]")
            ax.set_xlim(-1, len(groups))

        def boxplot_land_cover(df):
            groups = df.groupby("land_cover")
            fig, ax = plt.subplots()
            orig_errors = [list(group["lst_S3hr"] - group["validation_LST"]) for name, group in groups]
            cal_errors = [list(group["S3 cross-calibrated"] - group["validation_LST"]) for name, group in groups]
            dir_corr_errors = [
                list(group["directionally corrected lst_S3hr"] - group["directionally corrected validation_LST"]) for
                name, group in groups]
            x_labels = [name for name, group in groups]
            create_boxplot(ax, groups, orig_errors, cal_errors, dir_corr_errors, x_labels, "Land cover",
                           "LST difference [K]")

        def boxplot_lai(df, lai_intervals=None):
            if lai_intervals is None:
                lai_intervals = [(0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7),(7, 8), (8, 9), (9, 10)]
            df["LAI interval"] = df["LAI"].apply(lambda x: [
                [i for i, lai_interval in enumerate(lai_intervals) if lai_interval[0] <= x < lai_interval[1]] + [-1]][
                0][0])
            groups = df.groupby("LAI interval")
            groups = [(name, group) for name, group in groups if name != -1]
            fig, ax = plt.subplots()
            orig_errors = [list(group["lst_S3hr"] - group["validation_LST"]) for name, group in groups]
            cal_errors = [list(group["S3 cross-calibrated"] - group["validation_LST"]) for name, group in groups]
            dir_corr_errors = [
                list(group["directionally corrected lst_S3hr"] - group["directionally corrected validation_LST"]) for
                name, group in groups]
            x_labels = [lai_interval for lai_interval in lai_intervals]
            create_boxplot(ax, groups, orig_errors, cal_errors, dir_corr_errors, x_labels, "LAI", "LST difference [K]")
            return

        (original_lst_differences, cross_cal_lst_differences, dir_corr_lst_differences), test_correct =(
            dataframes.test_training_validation(self.dataframe, traindf=self.train_df, testdf=self.val_df))

        me_original, mae_original= np.mean(original_lst_differences), np.mean(np.abs(original_lst_differences))
        me_cross_cal, mae_cross_cal = np.mean(cross_cal_lst_differences), np.mean(np.abs(cross_cal_lst_differences))
        me_dir_corr, mae_dir_corr = np.mean(dir_corr_lst_differences), np.mean(np.abs(dir_corr_lst_differences))
        rmse_original = np.sqrt(np.mean((test_correct["lst_S3hr"] - test_correct["validation_LST"])**2))
        rmse_cross_cal = np.sqrt(np.mean((test_correct["S3 cross-calibrated"] - test_correct["validation_LST"])**2))
        rmse_dir_corr = np.sqrt(np.mean((test_correct["directionally corrected lst_S3hr"] - test_correct["directionally corrected validation_LST"])**2))

        print("Mean error original: ", me_original)
        print("Mean absolute error original: ", mae_original)
        print("Mean error cross-calibrated: ", me_cross_cal)
        print("Mean absolute error cross-calibrated: ", mae_cross_cal)
        print("Mean error directional corrected: ", me_dir_corr)
        print("Mean absolute error directional corrected: ", mae_dir_corr)
        print("Percentage of MAE improvement: ", (mae_original- mae_dir_corr) / mae_original * 100)
        print("RMSE original: ", rmse_original)
        print("RMSE cross-calibrated: ", rmse_cross_cal)
        print("RMSE directional corrected: ", rmse_dir_corr)


        groups = test_correct.groupby("S3_time")
        boxplot_timeseries(groups)
        # boxplot_vza(test_correct, degrees=10)
        # boxplot_land_cover(test_correct)
        # boxplot_lai(test_correct, lai_intervals=[(0, 0.5),(0.5, 1),(1, 2),(2,4),(4, 6),(6, 10)])
        plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/validation_results_low_res', dpi=300)
        plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/validation_results_high_res', dpi=600)

    def case_specific_correction(self, season = True, time = True, land_cover = False, lai = False):
        train_df = self.train_df
        val_df = self.val_df

        if (season or time) & land_cover:
            train_subdfs = sub_dataframes.time_and_lc_subdfs(train_df, time=time, season=season)
            val_subdfs = sub_dataframes.time_and_lc_subdfs(val_df, time=time, season=season)
        elif not season and not time and land_cover:
            train_subdfs = {"All observations": sub_dataframes.lc_subdfs(train_df, pure_land_cover_pixel=False)}
            val_subdfs = {"All observations": sub_dataframes.lc_subdfs(val_df, pure_land_cover_pixel=False)}
        elif not (season or time or land_cover):
            print("Please specify either season or time or land_cover")
            return
        else:
            train_subdfs = sub_dataframes.time_subdfs(train_df, time=time, season=season)
            val_subdfs = sub_dataframes.time_subdfs(val_df, time=time, season=season)

        updated_train_dict = {}
        updated_val_dict = {}
        if land_cover:
            relevant_land_cover_classes = ["Permanent Water Bodies", "Built-up", "Tree Cover", "Grassland", "Cropland"]
            # remove the land cover dfs that are not in the relevant_land_cover_classes
            for time_key, lc_dict in train_subdfs.items():
                updated_train_dict[time_key], updated_val_dict[time_key] = {}, {}
                # only keep the relevant land cover classes
                for lc in relevant_land_cover_classes:
                    updated_train_dict[time_key][lc] = lc_dict[lc]
                    updated_val_dict[time_key][lc] = val_subdfs[time_key][lc]
        else:
            updated_train_dict = train_subdfs
            updated_val_dict = val_subdfs
        #     # concatenate the dataframes for each time_key
        #     for time_key, lc_dict in train_subdfs.items():
        #         updated_train_dict[time_key] = pd.concat(list(lc_dict.values()))
        #         updated_val_dict[time_key] = pd.concat(list(val_subdfs[time_key].values()))

        result = []
        test_correct_all = []
        for time_key, time_df in updated_train_dict.items():
            if type(time_df) is dict:
                for lc_key, lc_df in time_df.items():
                    (original_lst_differences, cross_cal_lst_differences, dir_corr_lst_differences), test_correct = (
                        dataframes.test_training_validation(lc_df, traindf=lc_df, testdf=updated_val_dict[time_key][lc_key], gain= self.gain, offset=self.offset))
                    result.append((original_lst_differences, cross_cal_lst_differences, dir_corr_lst_differences))
                    test_correct_all.append(test_correct)
            else:
                (original_lst_differences, cross_cal_lst_differences, dir_corr_lst_differences), test_correct = (
                    dataframes.test_training_validation(time_df, traindf=time_df, testdf=updated_val_dict[time_key],
                                                        gain=self.gain, offset=self.offset))
                result.append((original_lst_differences, cross_cal_lst_differences, dir_corr_lst_differences))
                test_correct_all.append(test_correct)

        # concatenate the dataframes
        test_correct_all = pd.concat(test_correct_all)
        me_original, mae_original = np.mean(test_correct_all["lst_S3hr"] - test_correct_all["validation_LST"]), np.mean(np.abs(test_correct_all["lst_S3hr"] - test_correct_all["validation_LST"]))
        me_cross_cal, mae_cross_cal = np.mean(test_correct_all["S3 cross-calibrated"] - test_correct_all["validation_LST"]), np.mean(np.abs(test_correct_all["S3 cross-calibrated"] - test_correct_all["validation_LST"]))
        me_dir_corr, mae_dir_corr = np.mean(test_correct_all["directionally corrected lst_S3hr"] - test_correct_all["directionally corrected validation_LST"]), np.mean(np.abs(test_correct_all["directionally corrected lst_S3hr"] - test_correct_all["directionally corrected validation_LST"]))
        rmse_original = np.sqrt(np.mean((test_correct_all["lst_S3hr"] - test_correct_all["validation_LST"])**2))
        rmse_cross_cal = np.sqrt(np.mean((test_correct_all["S3 cross-calibrated"] - test_correct_all["validation_LST"])**2))
        rmse_dir_corr = np.sqrt(np.mean((test_correct_all["directionally corrected lst_S3hr"] - test_correct_all["directionally corrected validation_LST"])**2))


        print("Mean error original: ", me_original)
        print("Mean absolute error original: ", mae_original)
        print("Mean error cross-calibrated: ", me_cross_cal)
        print("Mean absolute error cross-calibrated: ", mae_cross_cal)
        print("Mean error directional corrected: ", me_dir_corr)
        print("Mean absolute error directional corrected: ", mae_dir_corr)
        print("Percentage of MAE improvement: ", (mae_original- mae_dir_corr) / mae_original * 100)
        print("RMSE original: ", rmse_original)
        print("RMSE cross-calibrated: ", rmse_cross_cal)
        print("RMSE directional corrected: ", rmse_dir_corr)


        groups = test_correct_all.groupby("S3_time")
        # boxplot_timeseries(groups)
        # boxplot_vza(test_correct_all, degrees=10)
        # boxplot_land_cover(test_correct_all)
        # boxplot_lai(test_correct_all, lai_intervals=[(0, 0.5),(0.5, 1),(1, 2),(2,4),(4, 6),(6, 10)])

    def lai_based_correction(self, lai_intervals=[(0, 0.25),(0.25, 0.5),(0.5, 0.75),(0.75, 1),(1, 2),(2, 8)]):
        df = self.dataframe

        # exclude LAI values < 0 and land cover =40
        # df = df[df["LAI"] >= 0 & (df["land_cover"] == 40)]
        df = df[df["LAI"] >= 0]

        training_df = df[df["S3_time"].str[:4].astype(int) != self.validation_year]
        validation_df = df[df["S3_time"].str[:4].astype(int) == self.validation_year]
        gain, offset,_,_ = cross_calibration.get_cross_calibration_parameters(training_df, only_bias=False)
        dir_par_general, std_general = directional_correction.get_dir_parameters(training_df, gain, offset)

        df["LAI interval"] = df["LAI"].apply(lambda x: [[i for i, lai_interval in enumerate(lai_intervals) if lai_interval[0] <= x < lai_interval[1]] + [-1]][0][0])
        groups = df.groupby("LAI interval")
        # drop the -1 group
        groups = [(name, group) for name, group in groups if name != -1]
        errors_dict = {}
        original_errors =[]
        cross_cal_errors = []
        dir_corr_general_errors = []
        dir_corr_lai_errors = []
        for name, group_df in groups:
            training = group_df[group_df["S3_time"].str[:4].astype(int) != self.validation_year]
            validation = group_df[group_df["S3_time"].str[:4].astype(int) == self.validation_year]
            # create copy of validation dataframe and make sure the dataframes are not linked
            validation_general_correction = validation.copy()
            test_general_correction = cross_calibration.apply_cross_calibration(validation_general_correction, gain, offset)
            test_general_correction = directional_correction.apply_directional_correction(test_general_correction, dir_par_general)

            dir_par, std = directional_correction.get_dir_parameters(training, gain, offset)
            test = cross_calibration.apply_cross_calibration(validation, gain, offset)
            test = directional_correction.apply_directional_correction(test, dir_par)
            original_lst_differences = list(test["lst_S3hr"] - test["validation_LST"])
            cross_cal_lst_differences = list(test["S3 cross-calibrated"] - test["validation_LST"])
            dir_corr_lst_differences = list(test["directionally corrected lst_S3hr"] - test[
                "directionally corrected validation_LST"])
            dir_corr_general_errors = list(test_general_correction["directionally corrected lst_S3hr"] - test_general_correction[
                "directionally corrected validation_LST"])

            errors_dict[name]= (original_lst_differences, cross_cal_lst_differences, dir_corr_general_errors, dir_corr_lst_differences)
            original_errors.extend(original_lst_differences)
            cross_cal_errors.extend(cross_cal_lst_differences)
            dir_corr_lai_errors.extend(dir_corr_lst_differences)
            dir_corr_general_errors.extend(dir_corr_general_errors)

        fig, ax = plt.subplots()
        for name, errors in errors_dict.items():
            ax.boxplot(errors[0], positions=[name-0.3], showfliers = False, patch_artist =True,boxprops = {"facecolor":"white","edgecolor": "blue"}, whiskerprops = {"color":"blue"}, medianprops = {"color":"blue"}, capprops={"color":"blue"})
            ax.boxplot(errors[1], positions=[name -0.1], showfliers = False, patch_artist =True,boxprops = {"facecolor":"white","edgecolor": "red"}, whiskerprops = {"color":"red"}, medianprops = {"color":"red"}, capprops={"color":"red"})
            ax.boxplot(errors[2], positions=[name+0.1], showfliers = False, patch_artist =True,boxprops = {"facecolor":"white","edgecolor": "green"}, whiskerprops = {"color":"green"}, medianprops = {"color":"green"}, capprops={"color":"green"})
            ax.boxplot(errors[3], positions=[name+0.3], showfliers = False, patch_artist =True,boxprops = {"facecolor":"white","edgecolor": "purple"}, whiskerprops = {"color":"purple"}, medianprops = {"color":"purple"}, capprops={"color":"purple"})

        ax.set_xticks(range(len(errors_dict)))
        ax.hlines(0, -1,len(errors_dict), linestyles='dashed', color ="k")
        ax.set_xticklabels([str(lai_interval) for lai_interval in lai_intervals])
        ax.set_xlabel("LAI [-]")
        ax.set_ylabel("LST S3 - LST ECOSTRESS [K]")

        ax.set_xlim(-0.5,len(errors_dict)-0.5)
        # add a legend
        legend_handles = [
            Patch(color='blue', alpha=0.2, label='Original'),
            Patch(color='red', alpha=0.4, label='Cross-calibrated'),
            Patch(color='green', alpha=0.3, label='Directionally corrected (general)'),
            Patch(color='purple', alpha=0.3, label='Directionally corrected (LAI)')
        ]
        ax.legend(handles=legend_handles, loc='upper right')
        plt.show()

        print("Mean error original: ", np.mean(original_errors))
        print("Mean absolute error original: ", np.mean(np.abs(original_errors)))
        print("Mean error cross-calibrated: ", np.mean(cross_cal_errors))
        print("Mean absolute error cross-calibrated: ", np.mean(np.abs(cross_cal_errors)))
        print("Mean error directional corrected general: ", np.mean(dir_corr_general_errors))
        print("Mean absolute error directional corrected general: ", np.mean(np.abs(dir_corr_general_errors)))
        print("Mean error directional corrected: ", np.mean(dir_corr_lai_errors))
        print("Mean absolute error directional corrected: ", np.mean(np.abs(dir_corr_lai_errors)))
