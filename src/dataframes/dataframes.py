import pandas as pd
import numpy as np
import dataframes.cross_calibration as cross_calibration
import dataframes.directional_correction as directional_correction




def load_csv_as_pd(csv_file):
    data = []
    for chunk in pd.read_csv(csv_file, chunksize=10000):  # Adjust chunk size as needed
        data.append(chunk)
    combined_data = pd.concat(data)

    return combined_data


def calculate_error(dataframe):
    return


def sample_data(dataframe):
    sampled_data =[]
    groups = dataframe.groupby(dataframe['S3_time'])
    for name, group in groups:
        pixel_pairs = len(group)
        if pixel_pairs > 10000:
            number_of_pixels = (1 + np.log10(pixel_pairs / 10000)) * 10000
        else:
            number_of_pixels = pixel_pairs
        sampled_data.append(group.sample(n=int(number_of_pixels),random_state=1))
    sampled_data = pd.concat(sampled_data)
    return sampled_data


def retrieve_correction_parameters(dataframe, cross_cal_time_specific = False, dir_cor_time_specific =False, include_hotspot=False):
    if cross_cal_time_specific:
        morning_set, evening_set = cross_calibration.get_cross_calibation_parameters_morning_and_evening(
            dataframe, conf_int_low=0.1, conf_int_up=0.9)
        gain_m, offset_m = morning_set[0], morning_set[1]
        gain_n, offset_n =  evening_set[0], evening_set[1]

        if dir_cor_time_specific:
            dir_par_morning, dir_par_evening = directional_correction.get_baseshape_parameter_morning_and_evening(
                dataframe, gain_m, offset_m, gain_n, offset_n)
            return gain_m, offset_m,  gain_n, offset_n, dir_par_morning, dir_par_evening

        else:
            dir_par, _ = directional_correction.get_baseshape_parameter(dataframe, gain_m, offset_m, gain_n, offset_n)
            return gain_m, offset_m, gain_n, offset_n, dir_par

    else:
        gain, offset,_,_ = cross_calibration.get_cross_calibration_parameters(dataframe)

        if dir_cor_time_specific:
            dir_par_morning, dir_par_evening= directional_correction.get_baseshape_parameter_morning_and_evening(dataframe,
                                                                                                                gain_morning=gain,
                                                                                                                 offset_morning=offset,
                                                                                                                 gain_evening=gain,
                                                                                                                 offset_evening=offset)
            return gain, offset, dir_par_morning, dir_par_evening

        else:
            if include_hotspot:
                dir_par, _ = directional_correction.get_dir_parameters(dataframe, gain=gain, offset=offset)

            else:
                dir_par,_ = directional_correction.get_baseshape_parameter(dataframe,gain= gain, offset = offset)
            return gain, offset, dir_par
    #
    #
    # if time_specific:
    #     morning_set, evening_set = cross_calibration.get_cross_calibation_parameters_morning_and_evening(
    #         dataframe, conf_int_low=0.1, conf_int_up=0.9)
    #
    #     dir_par_morning, dir_par_evening = directional_correction.get_baseshape_parameter_morning_and_evening(
    #         dataframe,morning_set[0], morning_set[1],evening_set[0], evening_set[1])
    #     return morning_set[0], morning_set[1], dir_par_morning, evening_set[0], evening_set[1], dir_par_evening
    #
    # else:
    #     gain, offset, _ = cross_calibration.get_cross_calibration_parameters(dataframe, conf_int_low=0.1, conf_int_up=0.9)
    #     dir_par, dir_par_std = directional_correction.get_baseshape_parameter(dataframe, gain=gain, offset=offset)
    #     return gain, offset, dir_par


def test_training_validation(dataframe, seed=1, type_of_error='ME', traindf=None, testdf=None, gain=None, offset=None, only_gap_effect=False):
    def get_test_training_df():
        # Get the unique samples
        unique_sample_times = dataframe["S3_time"].unique()

        # Shuffle the unique sample times
        np.random.seed(seed)
        np.random.shuffle(unique_sample_times)

        # Calculate the number of samples for the training set (80%)
        train_samples = int(0.8 * len(unique_sample_times))

        # Split the unique samples into training and test sets
        train_sample_times = unique_sample_times[:train_samples]
        test_sample_times = unique_sample_times[train_samples:]

        # Filter the DataFrame based on the sample times
        train_df = dataframe[dataframe["S3_time"].isin(train_sample_times)]
        test_df = dataframe[dataframe["S3_time"].isin(test_sample_times)]

        return train_df, test_df, train_samples, len(unique_sample_times) - train_samples

    def mean_error():
        original_lst_differences = test["lst_S3hr"] - test["validation_LST"]
        cross_cal_lst_differences = test["S3 cross-calibrated"] - test["validation_LST"]
        dir_corr_lst_differences = test["directionally corrected lst_S3hr"] - test[
            "directionally corrected validation_LST"]
        return original_lst_differences, cross_cal_lst_differences, dir_corr_lst_differences

    def mean_absolute_error():
        original_lst_abs_differences = np.abs(test["lst_S3hr"] - test["validation_LST"])
        cross_cal_lst_abs_differences = np.abs(test["S3 cross-calibrated"] - test["validation_LST"])
        dir_corr_lst_abs_differences = np.abs(
            test["directionally corrected lst_S3hr"] - test["directionally corrected validation_LST"])
        return original_lst_abs_differences, cross_cal_lst_abs_differences, dir_corr_lst_abs_differences

    def root_mean_squared_error():
        original_lst_squared_differences = np.power(test["lst_S3hr"] - test["validation_LST"], 2)
        cross_cal_lst_squared_differences = np.power(test["S3 cross-calibrated"] - test["validation_LST"], 2)
        dir_corr_lst_squared_differences = np.power(
            test["directionally corrected lst_S3hr"] - test["directionally corrected validation_LST"], 2)
        return original_lst_squared_differences, cross_cal_lst_squared_differences, dir_corr_lst_squared_differences

    if traindf is None and testdf is None:
        # Divide data in train and test group
        train, test, nr_train_samples, nr_test_samples = get_test_training_df()
    else:
        train, test = traindf, testdf

    # Apply corrections
    if gain and offset:
        dir_par, _ = directional_correction.get_dir_parameters(train, gain=gain, offset=offset, only_gap_effect=only_gap_effect)

        if only_gap_effect:
            dir_par = [dir_par[0], 0, 1]

        test = cross_calibration.apply_cross_calibration(test, gain, offset)
        test = directional_correction.apply_directional_correction(test, dir_par)

    else:
        gain, offset, dir_par = retrieve_correction_parameters(train, include_hotspot=True)
        test = cross_calibration.apply_cross_calibration(test, gain, offset)
        test = directional_correction.apply_directional_correction(test, dir_par)

    # Calculate differences

    if type_of_error == "ME":
        return mean_error(), test

    elif type_of_error == "MAE":
        return mean_absolute_error(), test

    elif type_of_error == "RMSE":
        return root_mean_squared_error(), test

    else:
        print('type_of_error is not well defined.')
        return False


def get_multiple_test_training_validation_stats(dataframe, evaluations=1000, type_of_error="ME"):
    or_lst_dif_means, cross_cal_lst_dif_means, dir_cor_lst_dif_means = [], [], []

    for i in range(evaluations):
        original_lst_differences, cross_cal_lst_differences, dir_corr_lst_differences, test_df \
            = test_training_validation(dataframe, i, type_of_error=type_of_error)

        if type_of_error is not "RMSE":
            or_lst_dif_means.append(np.nanmean(original_lst_differences))
            cross_cal_lst_dif_means.append(np.nanmean(cross_cal_lst_differences))
            dir_cor_lst_dif_means.append(np.nanmean(dir_corr_lst_differences))

        else:
            or_lst_dif_means.append(np.sqrt(np.nanmean(original_lst_differences)))
            cross_cal_lst_dif_means.append(np.sqrt(np.nanmean(cross_cal_lst_differences)))
            dir_cor_lst_dif_means.append(np.sqrt(np.nanmean(dir_corr_lst_differences)))

    return or_lst_dif_means, cross_cal_lst_dif_means, dir_cor_lst_dif_means


def get_loocv_stats(dataframe, type_of_error="ME", cross_cal_time_specific = False, dir_cor_time_specific=False):
    def mean_error(test):
        original_lst_differences = test["lst_S3hr"] - test["validation_LST"]
        cross_cal_lst_differences = test["S3 cross-calibrated"] - test["validation_LST"]
        dir_corr_lst_differences = test["directionally corrected lst_S3hr"] - test[
            "directionally corrected validation_LST"]
        return original_lst_differences, cross_cal_lst_differences, dir_corr_lst_differences

    def mean_absolute_error(test):
        original_lst_abs_differences = np.abs(test["lst_S3hr"] - test["validation_LST"])
        cross_cal_lst_abs_differences = np.abs(test["S3 cross-calibrated"] - test["validation_LST"])
        dir_corr_lst_abs_differences = np.abs(
            test["directionally corrected lst_S3hr"] - test["directionally corrected validation_LST"])
        return original_lst_abs_differences, cross_cal_lst_abs_differences, dir_corr_lst_abs_differences

    def root_mean_squared_error(test):
        original_lst_squared_differences = np.power(test["lst_S3hr"] - test["validation_LST"], 2)
        cross_cal_lst_squared_differences = np.power(test["S3 cross-calibrated"] - test["validation_LST"], 2)
        dir_corr_lst_squared_differences = np.power(
            test["directionally corrected lst_S3hr"] - test["directionally corrected validation_LST"], 2)
        return original_lst_squared_differences, cross_cal_lst_squared_differences, dir_corr_lst_squared_differences

    def get_metrics():
        def get_corrected_dataset():
            correction_parameters = retrieve_correction_parameters(train_df, cross_cal_time_specific,  dir_cor_time_specific)

            if cross_cal_time_specific:
                test_cross_cal = cross_calibration.apply_cross_calibration_morning_and_evening(
                    test_df,
                       gain_morning=correction_parameters[0],
                       offset_morning=correction_parameters[1],
                       gain_night=correction_parameters[2],
                       offset_night=correction_parameters[3])
                dir_cor_par = correction_parameters[4:]
            else:
                test_cross_cal = cross_calibration.apply_cross_calibration(test_df,gain =correction_parameters[0],
                                                                           offset = correction_parameters[1])
                dir_cor_par = correction_parameters[2:]

            if dir_cor_time_specific:
                test_corrected = directional_correction.apply_directional_correction_morning_and_evening(test_cross_cal,
                                                                                        baseshape_par_m=dir_cor_par[0],
                                                                                        baseshape_par_n=dir_cor_par[1])
            else:
                test_corrected = directional_correction.apply_directional_correction(test_cross_cal,
                                                                                     baseshape_par=dir_cor_par[0])

            return test_corrected


        test_df = dataframe[dataframe["S3_time"].isin([test_sample_time])]
        train_df = dataframe[~dataframe["S3_time"].isin([test_sample_time])]

        test_corrected = get_corrected_dataset()

        if type_of_error == "ME":
            or_metric, cc_metric, cor_metric = mean_error(test_corrected)

        elif type_of_error == "MAE":
            or_metric, cc_metric, cor_metric = mean_absolute_error(test_corrected)

        elif type_of_error == "RMSE":
            or_metric, cc_metric, cor_metric = root_mean_squared_error(test_corrected)

        else:
            print('type_of_error is not well defined.')
            return False

        return or_metric, cc_metric, cor_metric

    sample_times, original_metrics, cross_cal_metrics, dir_corr_metrics = [],[],[],[]
    original_std, cc_std, dir_std = [], [], []

    # Get the unique samples
    unique_sample_times = dataframe["S3_time"].unique()

    for test_sample_time in unique_sample_times:
        sample_times.append(test_sample_time)
        metrics = get_metrics()
        original_metrics.append(np.nanmean(metrics[0])) , original_std.append(np.nanstd(metrics[0]))
        cross_cal_metrics.append(np.nanmean(metrics[1])), cc_std.append(np.nanstd(metrics[1]))
        dir_corr_metrics.append(np.nanmean(metrics[2])), dir_std.append(np.nanstd(metrics[2]))

    return sample_times, original_metrics, original_std, cross_cal_metrics, cc_std, dir_corr_metrics, dir_std


def get_gain_offset_dir_parameters(df, gain=None, offset=None):
    if gain is None and offset is None:
        gain, offset,_ = cross_calibration.get_cross_calibration_parameters(df, conf_int_low=0.1, conf_int_up=0.9)

    dir_par, dir_par_std = directional_correction.get_dir_parameters(df, gain=gain, offset=offset)

    return gain, offset, dir_par, dir_par_std