from sklearn.linear_model import LinearRegression
import pandas as pd
import numpy as np
import statsmodels.api as sm

def apply_cross_calibration(dataframe, gain, offset):
    dataframe.loc[:,"S3 cross-calibrated"] = (dataframe['lst_S3hr'] - offset) / gain
    return dataframe


def get_cross_calibration_parameters(dataframe, conf_int_low=0.1, conf_int_up=0.9, return_parstd=False, only_bias=False):
    def hotspot_mask(vza, vaa, sza, saa):
        vza = np.radians(vza)
        vaa = np.radians(vaa)
        sza = np.radians(sza)
        saa = np.radians(saa)
        angle_between_vectors = np.degrees(np.arccos(np.cos(vza) * np.cos(sza) + np.sin(vza) * np.sin(sza) * np.cos(vaa - saa)))
        hotspot_msk = (sza < np.radians(90)) & (angle_between_vectors < 10)
        return hotspot_msk

    # Only keep vza differences of 10°
    df_no_dir_effects = dataframe[abs(dataframe['original_S3_vza'].values - dataframe['validation_vza'].values) < 10].copy()

    # remove the hotspot effect
    hotspot_msk_S3 = hotspot_mask(df_no_dir_effects['original_S3_vza'].values, df_no_dir_effects['original_S3_vaa'].values,
                                 df_no_dir_effects['original_S3_sza'].values, df_no_dir_effects['original_S3_saa'].values)
    hotspot_msk_validation = hotspot_mask(df_no_dir_effects['validation_vza'].values, df_no_dir_effects['validation_vaa'].values,
                                    df_no_dir_effects['validation_sza'].values, df_no_dir_effects['validation_saa'].values)
    hotspot_msk = hotspot_msk_S3 | hotspot_msk_validation
    df_no_dir_effects = df_no_dir_effects[~hotspot_msk]

    df_no_dir_effects['T difference'] = df_no_dir_effects['lst_S3hr'] - df_no_dir_effects['validation_LST']

    grouped_data = df_no_dir_effects.groupby('S3_time')
    # Filter each group to select only the [10% : 90%] interval
    filtered_data = grouped_data.apply(lambda x: x[(x['T difference'] >= x['T difference'].quantile(conf_int_low)) &
                                                   (x['T difference'] <= x['T difference'].quantile(conf_int_up))])

    # Use the filtered data for further calculations
    df_no_dir_effects = filtered_data.reset_index(drop=True)

    # Calculate the cross-calibration parameters
    ############################################
    # model = LinearRegression()
    # model.fit(df_no_dir_effects[["validation_LST"]], df_no_dir_effects["lst_S3hr"])
    # gain, offset, r_squared = model.coef_[0], model.intercept_, model.score(df_no_dir_effects[["validation_LST"]],
    #                                                                      df_no_dir_effects["lst_S3hr"])
    ############################################
    # Prepare the data for WLS
    if only_bias:
        y = df_no_dir_effects["lst_S3hr"] - df_no_dir_effects["validation_LST"]
        X = np.ones_like(y)  # No independent variable, only bias

        model = sm.WLS(y, X)
        results = model.fit()
        r_squared = results.rsquared
        offset = results.params[0]
        offset_uncertainty = results.bse[0]
        gain = 1
        gain_uncertainty = 0
    else:
        X = sm.add_constant(df_no_dir_effects["validation_LST"])
        y = df_no_dir_effects["lst_S3hr"]
        model = sm.WLS(y, X)

        results = model.fit()
        gain, offset = results.params.iloc[1], results.params.iloc[0]
        r_squared = results.rsquared
        gain_uncertainty, offset_uncertainty = results.bse.iloc[1], results.bse.iloc[0]


    # Calculate standard deviation of the temperature differences after cross-calibration
    df_corrected = apply_cross_calibration(df_no_dir_effects, gain, offset)

    group = df_corrected.groupby('S3_time')
    mean_observation_error_per_pixel = []
    for name, group in group:
        mean_observation_error_per_pixel.extend([np.nanmean(group['S3 cross-calibrated'] - group['validation_LST'])] * len(group))
    std_after_cross_cal = np.std(mean_observation_error_per_pixel)

    if return_parstd:
        return gain, offset, r_squared,  std_after_cross_cal, gain_uncertainty, offset_uncertainty
    else:

        return gain, offset, r_squared, std_after_cross_cal


def get_cross_calibation_parameters_morning_and_evening(dataframe, conf_int_low=0.1, conf_int_up=0.9):
    df_morning = dataframe[(dataframe["S3_time"].str[9:11].astype(int) < 12)]
    df_night = dataframe[(dataframe["S3_time"].str[9:11].astype(int) > 12)]

    gain_m, offset_m, r_squared_n = get_cross_calibration_parameters(df_morning, conf_int_low, conf_int_up)
    gain_n, offset_n, r_squared_n = get_cross_calibration_parameters(df_night, conf_int_low, conf_int_up)

    return (gain_m, offset_m, r_squared_n), (gain_n, offset_n, r_squared_n)


def apply_cross_calibration_morning_and_evening(dataframe, gain_morning, offset_morning, gain_night, offset_night):
    df_morning = dataframe[(dataframe["S3_time"].str[9:11].astype(int) < 12)]
    df_night = dataframe[(dataframe["S3_time"].str[9:11].astype(int) > 12)]

    df_morning_corrected = apply_cross_calibration(df_morning, gain_morning, offset_morning, get_new_dataframe=True)
    df_night_corrected = apply_cross_calibration(df_night.copy(), gain_night, offset_night, get_new_dataframe=True)

    # Combine corrected morning and night data
    df_combined_corrected = pd.concat([df_morning_corrected, df_night_corrected])

    return df_combined_corrected


