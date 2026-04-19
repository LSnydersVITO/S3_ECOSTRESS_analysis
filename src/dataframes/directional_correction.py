import pandas as pd
from scipy.optimize import curve_fit
import numpy as np


def vinnikov_function(vza):
    return 1 - np.cos(vza)


def vinnikov_model(data, A=-1):
    A_ = -np.exp(A)
    vza_S3, vza_val = np.radians(data[0]), np.radians(data[2])
    kernel_s3 = vinnikov_function(vza_S3)
    kernel_val = vinnikov_function(vza_val)
    return A_ * (kernel_s3 - kernel_val)


def rl_function(vza, sza, raa, k):
    f = np.sqrt((np.tan(sza) ** 2) + (np.tan(vza) ** 2) - 2 * np.tan(sza) * np.tan(vza) * np.cos(raa))
    f_n = np.tan(sza)
    result = (np.exp(-k * f) - np.exp(-k * f_n)) / (1 - np.exp(-k * f_n))
    result[sza >= np.pi / 2] = 0
    return result

def rl_model(data, B=1, k=0.1):
    def kernel(vza, sza, raa, k):
        f = np.sqrt((np.tan(sza) ** 2) + (np.tan(vza) ** 2) - 2 * np.tan(sza) * np.tan(vza) * np.cos(raa))
        f_n = np.tan(sza)
        result = (np.exp(-k * f) - np.exp(-k * f_n)) / (1 - np.exp(-k * f_n))
        result[sza >= np.pi / 2] = 0
        return result
    B_ =  np.exp(B)
    k_ = 10 ** (-12) + np.exp(k)

    vza_S3, vza_val = np.radians(data[0]), np.radians(data[2])
    vaa_S3, vaa_val = np.radians(data[1]), np.radians(data[3])
    sza_S3, sza_val = np.radians(data[4]), np.radians(data[6])
    saa_S3, saa_val = np.radians(data[5]), np.radians(data[7])

    raa_S3 = np.abs(vaa_S3 - saa_S3)
    raa_val = np.abs(vaa_val - saa_val)

    kernel_S3 = kernel(vza_S3, sza_S3, raa_S3, k_)
    kernel_val = kernel(vza_val, sza_val, raa_val, k_)
    return B_ * (kernel_S3 - kernel_val)


def vinnikov_rl_model(data, vinnikov =-np.log(3), rl =np.log(3), k=np.log(3)):
    # B_ =  np.exp(B)
    # k_ = 10 ** (-6) + np.exp(k)
    return vinnikov_model(data, vinnikov) + rl_model(data,rl, k)


def get_dir_parameters(dataframe, gain=1, offset=0, return_r2 = False, only_gap_effect = False):
    dataframe.loc[:,"T difference"] = (dataframe['lst_S3hr'] - offset) / gain - dataframe['validation_LST']
    df_angles = (list(dataframe["original_S3_vza"]), list(dataframe["original_S3_vaa"]),
                 list(dataframe["validation_vza"]), list(dataframe["validation_vaa"]),
                 list(dataframe["original_S3_sza"]), list(dataframe["original_S3_saa"]),
                 list(dataframe["validation_sza"]), list(dataframe["validation_saa"]))

    # if there are no sza angles below 90°, the vinnikov model is used
    if dataframe["original_S3_sza"].min() > 90 or only_gap_effect:
        model = vinnikov_model
        bounds =([-np.inf], [np.inf])
        p0 = [-np.log(0.0001)]
    else:
        model = vinnikov_rl_model
        bounds = ([-np.inf, -np.inf, -np.inf], [np.inf, np.log(6), np.inf])
        p0 = [-np.log(3), np.log(3), np.log(3)]

    # dataframe["directional kernel difference"] = model(df_angles)
    #
    # Perform curve fitting for all data TODO check if absolute sigma should be used or not.
    #number of different observations
    observations = dataframe["S3_time"].nunique()
    sigma = np.sqrt(
        2 ** 2 +
        dataframe["validation_LST_err"] ** 2 +
        dataframe["original_S3_LST_uncertainty"] ** 2
    )
    popt_trans, pcov = curve_fit(model, df_angles, list(dataframe["T difference"]), sigma = sigma, absolute_sigma=True, p0=p0, bounds=bounds)    # get the standard devation for the parameter values
    if pcov[0, 0] == np.inf:
        popt_trans,pcov = curve_fit(model, df_angles, list(dataframe["T difference"]), sigma = sigma, absolute_sigma=True, p0=p0, bounds=([-10**10,-np.inf,-np.inf],[10**10,np.inf,np.inf]))

    if return_r2:
        cut_off_delta_vza = 30
        # only include points for which delta VZA > 20
        mask = dataframe["original_S3_vza"] - dataframe["validation_vza"] > cut_off_delta_vza
        filtered_dataframe = dataframe[mask]
        filtered_angles = tuple(np.array(angle)[mask] for angle in df_angles)

        residuals = dataframe["T difference"] - model(df_angles, *popt_trans)
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((dataframe["T difference"]-np.mean(dataframe["T difference"]))**2)
        r_squared = 1 - (ss_res / ss_tot)

        res_cut_off = filtered_dataframe["T difference"] - model(filtered_angles, *popt_trans)
        ss_res_cut_off = np.sum(res_cut_off**2)
        ss_tot_cut_off = np.sum((filtered_dataframe["T difference"]-np.mean(filtered_dataframe["T difference"]))**2)
        # ss_tot = np.sum((dataframe["T difference"] - dataframe["T difference"].mean())**2)
        r_squared_cut_off = 1 - (ss_res_cut_off / ss_tot_cut_off)
        r_squareds = [r_squared, r_squared_cut_off]
        mae = [np.mean(np.abs(dataframe["T difference"])), np.mean(np.abs(residuals)),
               np.mean(np.abs(filtered_dataframe["T difference"])),  np.mean(np.abs(res_cut_off))]
        relative_mae = mae[1]/mae[0], mae[3]/mae[2]
        r_squareds = mae, relative_mae

    std = np.sqrt(np.diag(pcov))
    if model == vinnikov_model:
        popt = [-np.exp(popt_trans[0])]
        # propagate the uncertainty
        std = np.exp(popt_trans[0]) * std[0]

    elif model == vinnikov_rl_model:
        popt = -np.exp(popt_trans[ 0]), np.exp(popt_trans[1]), 10 ** (-12) + np.exp(popt_trans[2])
        std = np.exp(popt_trans[0]) * std[0], np.exp(popt_trans[1]) * std[1], np.exp(popt_trans[2]) * std[2]

    else:
        raise ValueError("Model not recognized")

    if return_r2:
        return popt, std, r_squareds
    else:
        return popt, std



def get_baseshape_parameter(dataframe, gain=1, offset=0, gain_night=None, offset_night=None, apply_weighting=False):
    if gain_night is not None:
        df_morning = dataframe[(dataframe["S3_time"].str[9:11].astype(int) < 12)]
        df_evening = dataframe[(dataframe["S3_time"].str[9:11].astype(int) < 12)]
        df_morning["T difference"] = (df_morning['lst_S3hr'] - offset) / gain - df_morning['validation_LST']
        df_evening["T difference"] = (df_evening['lst_S3hr'] - offset) / gain - df_evening['validation_LST']
        dataframe = pd.concat([df_morning, df_evening])

    else:
        dataframe.loc[:,"T difference"] = (dataframe['lst_S3hr'] - offset) / gain - dataframe['validation_LST']
    model = vinnikov_model

    df_angles = (dataframe["original_S3_vza"], dataframe["original_S3_vaa"],
                 dataframe["validation_vza"], dataframe["validation_vaa"],
                 dataframe["original_S3_sza"], dataframe["original_S3_saa"],
                 dataframe["validation_sza"], dataframe["validation_saa"])

    dataframe.loc[:,"directional kernel difference"] = model(df_angles)
    observations = dataframe["S3_time"].nunique()

    sigma = [np.sqrt(2**2 +  i**2) for i in dataframe["validation_LST_err"]]
    # Perform curve fitting for all data
    if apply_weighting:
        popt, pcov = curve_fit(model, df_angles, dataframe["T difference"], sigma=sigma)
    else:
        popt, pcov = curve_fit(model, df_angles, dataframe["T difference"], sigma=sigma, absolute_sigma=True)
    std = pcov ** (1 / 2)

    return popt, std


def get_baseshape_parameter_morning_and_evening(dataframe, gain_morning=1, offset_morning=0, gain_evening=1,
                                                offset_evening=0):
    df_morning = dataframe[(dataframe["S3_time"].str[9:11].astype(int) < 12)]
    df_evening = dataframe[(dataframe["S3_time"].str[9:11].astype(int) < 12)]

    baseshape_par_morning, _ = get_baseshape_parameter(df_morning, gain_morning, offset_morning)
    baseshape_par_evening, _ = get_baseshape_parameter(df_evening, gain_evening, offset_evening)

    return baseshape_par_morning, baseshape_par_evening


def apply_directional_correction(df, dir_par, dir_function=vinnikov_function, hotspot_function=rl_function):
    if len(dir_par) == 1:
        baseshape_par, hotspot_par, hotspot_width = dir_par[0], 0, 1
    else:
        baseshape_par, hotspot_par, hotspot_width = dir_par

    df.loc[:,"directionally corrected lst_S3hr"] = df["S3 cross-calibrated"] - baseshape_par * dir_function(
        np.radians(df["original_S3_vza"])) - hotspot_par * hotspot_function(np.radians(df["original_S3_vza"]), np.radians(df["original_S3_sza"]),np.radians(np.abs(df["original_S3_vaa"] - df["original_S3_saa"])), hotspot_width)

    df.loc[:,"directionally corrected validation_LST"] = df["validation_LST"] - baseshape_par * dir_function(
        np.radians(df["validation_vza"])) - hotspot_par * hotspot_function(np.radians(df["validation_vza"]), np.radians(df["validation_sza"]),np.radians(np.abs(df["validation_vaa"] - df["validation_saa"])), hotspot_width)
    return df


def apply_directional_correction_morning_and_evening(dataframe, baseshape_par_m, baseshape_par_n,
                                                     dir_function=vinnikov_function):
    df_morning = dataframe[(dataframe["S3_time"].str[9:11].astype(int) < 12)]
    df_night = dataframe[(dataframe["S3_time"].str[9:11].astype(int) > 12)]

    df_m_corrected = apply_directional_correction(df_morning, baseshape_par_m, dir_function=dir_function)
    df_n_corrected = apply_directional_correction(df_night, baseshape_par_n, dir_function=dir_function)

    df_combined = pd.concat([df_m_corrected, df_n_corrected])
    return df_combined


def extract_hotspot_region(df):
    # calculate angle between S3 and sun based on the vza, vaa, sza and saa and keep if below 10°
    df["angle_sun_S3"] = np.degrees(np.arccos(
        np.cos(np.radians(df["original_S3_vza"])) * np.cos(np.radians(df["original_S3_sza"])) +
        np.sin(np.radians(df["original_S3_vza"])) * np.sin(np.radians(df["original_S3_sza"])) *
        np.cos(np.radians(df["original_S3_vaa"]) - np.radians(df["original_S3_saa"]))))
    df_hotspot = df[df["angle_sun_S3"] < 20]
    return df_hotspot