from bootstrapping import plot_bootstrap_distribution
from samples import dataframe_equal_observationpair_pixels
import pandas as pd
from src.analysis.observation_dataframe import ObservationDataframe
import numpy as np
from src.dataframes.directional_correction import vinnikov_model, vinnikov_rl_model
from scipy.optimize import curve_fit
from src.dataframes.sub_dataframes import time_subdfs, lc_subdfs


def plot_bootstrap_distribution(bootstrapped_params):
    """
    Plot the distribution of bootstrapped parameters.

    Parameters:
    - bootstrapped_params: Array of bootstrapped parameters.
    - model_name: Name of the model used for bootstrapping.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    if isinstance(bootstrapped_params, tuple):
        bootstrapped_params = np.column_stack(bootstrapped_params)

    gap_coef = bootstrapped_params[:, 0]
    hotspot_coef = bootstrapped_params[:, 1] if bootstrapped_params.shape[1] > 1 else None
    hotspot_width = bootstrapped_params[:, 2] if bootstrapped_params.shape[1] > 2 else None

    fig, axes = plt.subplots(3, 1, figsize=(8, 5))
    params = [gap_coef, hotspot_coef, hotspot_width]
    titles = ['Gap Coefficient', 'Hotspot Coefficient', 'Hotspot Width']

    bounds = [(-10, 0), (0 , 10), (0.01, 100)]
    for i, (param, title) in enumerate(zip(params, titles)):
        # remove outliers from the parameters
        if param is not None:
            z_scores = (param - np.mean(param)) / np.std(param)
            mask = np.abs(z_scores) < 3
            param = param[mask]
        if param is not None:
            if title == "Gap Coefficient":
                sns.histplot(param, kde=True, stat="probability",  ax=axes[i])
            elif title == "Hotspot Width":
                sns.histplot(param, kde=True, stat="probability",  ax=axes[i], log_scale=True, binwidth=0.1)
            else:
                sns.histplot(param, kde=True, stat="probability",  ax=axes[i])
            axes[i].set_title(f'{title}')
            axes[i].set_xlabel('Parameter Value')

            axes[i].set_ylabel('Probabilty')
            axes[i].grid()
            axes[i].set_xlim(bounds[i])

    plt.tight_layout()
    plt.show()


def bootstrapping(clean_dataframe):
    bootstrapped_parameters = []

    for i in range(iterations):
        equal_dataframe = dataframe_equal_observationpair_pixels(clean_dataframe, random_state=i + 1, number_of_pixels_per_sample=100)

        equal_dataframe.loc[:, "T difference"] = (equal_dataframe['lst_S3hr'] - offset) / gain - equal_dataframe[
            'validation_LST']

        angles = (list(equal_dataframe["original_S3_vza"]), list(equal_dataframe["original_S3_vaa"]),
                  list(equal_dataframe["validation_vza"]), list(equal_dataframe["validation_vaa"]),
                  list(equal_dataframe["original_S3_sza"]), list(equal_dataframe["original_S3_saa"]),
                  list(equal_dataframe["validation_sza"]), list(equal_dataframe["validation_saa"]))
        t_differences = list(equal_dataframe["T difference"])
        sigma = list(np.sqrt(2 ** 2 +
                             equal_dataframe["validation_LST_err"] ** 2 +
                             equal_dataframe["original_S3_LST_uncertainty"] ** 2))

        popt_trans, pcov = curve_fit(model, angles, t_differences, sigma=sigma, absolute_sigma=True,
                                     p0=p0)  # get the standard devation for the parameter values

        if pcov[0, 0] == np.inf:
            popt_trans, pcov = curve_fit(model, angles, t_differences, sigma=sigma, absolute_sigma=True, p0=p0,
                                         bounds=([-10 ** 10, -np.inf, -np.inf], [10 ** 10, np.inf, np.inf]))

        bootstrapped_parameters.append(popt_trans)

    bootstrapped_parameters = np.array(bootstrapped_parameters)
    bootstrapped_parameters = -np.exp(bootstrapped_parameters[:, 0]), np.exp(bootstrapped_parameters[:, 1]), 10 ** (
        -12) + np.exp(bootstrapped_parameters[:, 2])
    return bootstrapped_parameters


iterations = 100
dataframe = None
paper_sample = "/data/tir_vol1/louis/Sen_ET/flanders_earthdata_2019_2024/Ecostress/large_sample.pkl"
df = pd.read_pickle(paper_sample)
obs = ObservationDataframe(df)
dataframe_upd = obs.dataframe
gain = obs.gain
offset = obs.offset
model = vinnikov_rl_model
p0 = [-np.log(3), np.log(3), np.log(3)]
df_time = time_subdfs(dataframe_upd, time=False, season=True)
# df_lc = lc_subdfs(dataframe_upd, pure_land_cover_pixel=True)


pars = bootstrapping(df_time["Winter"])
plot_bootstrap_distribution(pars)


