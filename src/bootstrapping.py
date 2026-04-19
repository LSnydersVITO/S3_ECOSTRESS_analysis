import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pandas.core.internals.construction import nested_data_to_arrays
from sklearn.utils import resample
import pandas as pd
from scipy.optimize import curve_fit
from src.analysis.observation_dataframe import ObservationDataframe
import pickle
import os
from src.dataframes.sub_dataframes import time_subdfs, lc_subdfs, lai_subdfs


from src.dataframes.directional_correction import vinnikov_model, vinnikov_rl_model

def get_dirpar_distribution(dataframe, num_iterations=1000, obs_pair_as_sample =True, gain=1, offset=0, save_as = False, n_datapoints_per_sample=None, winter =False):
    """
    Perform bootstrapping on the given data using the specified model.

    Parameters:
    - data: The dataset to bootstrap.
    - model: The model to fit on the bootstrapped samples.
    - num_iterations: Number of bootstrap iterations.

    Returns:
    - List of fitted models from each bootstrap sample.
    """
    dataframe.loc[:,"T difference"] = (dataframe['lst_S3hr'] - offset) / gain - dataframe['validation_LST']
    if obs_pair_as_sample:
        # generate a nested list of angles and T differences where each inner list contains the angles and T difference for one observation pair that is specific to one S3 time
        groups = dataframe.groupby("S3_time")
        angles = []
        t_differences = []
        sigma = []
        for name, group in groups:
            angles.append((list(group["original_S3_vza"]), list(group["original_S3_vaa"]),
                           list(group["validation_vza"]), list(group["validation_vaa"]),
                           list(group["original_S3_sza"]), list(group["original_S3_saa"]),
                           list(group["validation_sza"]), list(group["validation_saa"])))
            t_differences.append(list(group["T difference"]))
            sigma.append(list(np.sqrt(2 ** 2 +
                            group["validation_LST_err"] ** 2 +
                            group["original_S3_LST_uncertainty"] ** 2)))

    else:
        angles = (list(dataframe["original_S3_vza"]), list(dataframe["original_S3_vaa"]),
                     list(dataframe["validation_vza"]), list(dataframe["validation_vaa"]),
                     list(dataframe["original_S3_sza"]), list(dataframe["original_S3_saa"]),
                     list(dataframe["validation_sza"]), list(dataframe["validation_saa"]))
        t_differences = list(dataframe["T difference"])
        sigma = list(np.sqrt(2 ** 2 +
                        dataframe["validation_LST_err"] ** 2 +
                        dataframe["original_S3_LST_uncertainty"] ** 2))

    # if there are no sza angles below 90°, the vinnikov model is used
    if dataframe["original_S3_sza"].min() > 90:
        model = vinnikov_model
        # bounds =([-10], [0])
        p0 = [-np.log(3)]

    else:
        model = vinnikov_rl_model
        # bounds = ([-10, 0, 0.00001], [0, 10, 20])
        p0 = [-np.log(3), np.log(3), np.log(3)]

    observations = dataframe["S3_time"].nunique()

    if obs_pair_as_sample is False:
        combined = list(zip(*angles, t_differences,sigma))
    else:
        combined = list(zip(angles, t_differences, sigma))


    bootstrapped_parameters = []

    import time
    start_time = time.time()
    for _, idx in enumerate(range(num_iterations)):
        # Resample the data with replacement
        if (idx)%10 == 0:
            print(f"Bootstrapping iteration {idx}/{num_iterations}...")

        sample = resample(combined, n_samples = n_datapoints_per_sample)
        if obs_pair_as_sample is False:
            *angles, t_differences, sigma = zip(*sample)
        else:
            angles = []
            t_differences = []
            sigma = []
            for obs_pair in sample:
                for i, angle_list in enumerate(obs_pair[0]):
                    if len(angles) <= i:
                        angles.append([])
                    angles[i].extend(angle_list)  # angles is a tuple of lists
                t_differences.extend(obs_pair[1])  # t_differences is a list
                sigma.extend(obs_pair[2])

        if winter:
            bounds = ([-np.inf, -np.inf, -np.inf], [np.inf, np.log(6), np.inf])
            popt_trans, pcov = curve_fit(model, angles,t_differences, sigma=sigma, absolute_sigma=True, p0=p0, bounds=bounds)  # get the standard devation for the parameter values
        else:
            popt_trans, pcov = curve_fit(model, angles,t_differences, sigma=sigma, absolute_sigma=True, p0=p0)  # get the standard devation for the parameter values
        if pcov[0, 0] == np.inf:
            popt_trans, pcov = curve_fit(model, angles, t_differences, sigma=sigma, absolute_sigma=True, p0=p0,
                                         bounds=([-10 ** 10, -np.inf, -np.inf], [10 ** 10, np.inf, np.inf]))

        bootstrapped_parameters.append(popt_trans)

    bootstrapped_parameters = np.array(bootstrapped_parameters)
    if model == vinnikov_model:
        #convert the parameters to the original scale
        bootstrapped_parameters = -np.exp(bootstrapped_parameters[:, 0])

    elif model == vinnikov_rl_model:
        #convert the parameters to the original scale
        bootstrapped_parameters = -np.exp(bootstrapped_parameters[:, 0]), np.exp(bootstrapped_parameters[:, 1]), 10 ** (-12) + np.exp(bootstrapped_parameters[:, 2])

    print(f"Bootstrapping completed in {time.time() - start_time:.2f} seconds.")

    return bootstrapped_parameters

def plot_bootstrap_distribution(bootstrapped_params, save_to=None):
    """
    Plot the distribution of bootstrapped parameters.

    Parameters:
    - bootstrapped_params: Array of bootstrapped parameters.
    - model_name: Name of the model used for bootstrapping.
    """


    if isinstance(bootstrapped_params, tuple):
        bootstrapped_params = np.column_stack(bootstrapped_params)

    gap_coef = bootstrapped_params[:, 0]
    hotspot_coef = bootstrapped_params[:, 1] if bootstrapped_params.shape[1] > 1 else None
    hotspot_width = bootstrapped_params[:, 2] if bootstrapped_params.shape[1] > 2 else None

    fig, axes = plt.subplots(3, 1, figsize=(8, 5))
    params = [gap_coef, hotspot_coef, hotspot_width]
    titles = ['Gap coefficient, A [K]', 'Hotspot magnitude coefficient, B [K]', 'Hotspot width coefficient, k [-]']

    bounds = [(-1.8, 0), (0 , 1.8), (10^(-9), 10^(-1))]
    for i, (param, title) in enumerate(zip(params, titles)):
        # remove outliers from the parameters
        if param is not None:
            z_scores = (param - np.mean(param)) / np.std(param)
            # mask = np.abs(z_scores) < 3
            # param = param[mask]
        if param is not None:
            if title == "Gap coefficient, A [K]":
                sns.histplot(param, kde=True,  ax=axes[i])
                axes[i].set_ylabel("")

            elif title =='Hotspot width coefficient, k [-]':
                sns.histplot(param, kde=True,   ax=axes[i], log_scale=True)
                axes[i].set_ylabel("")

            else:
                sns.histplot(param, kde=True,  ax=axes[i])
                axes[i].set_ylabel("")

            # axes[i].set_title(f'{title}')
            axes[i].set_xlabel(title)
            # axes[i].set_ylabel('Probabilty')
            axes[i].grid()
            axes[i].set_xlim(bounds[i])

    fig.supylabel('Count')
    plt.tight_layout()

    if save_to is not None:
        plt.savefig(save_to, dpi=300)
        plt.close()


def get_bootstrap_stats(bootstrapped_params):
    """
    Calculate statistics from bootstrapped parameters.

    Parameters:
    - bootstrapped_params: Array of bootstrapped parameters.

    Returns:
    - List of dictionaries with mean, standard deviation, and confidence intervals for each parameter.
    """
    import numpy as np

    stats = []
    params = bootstrapped_params
    if isinstance(params, tuple):
        params = np.column_stack(params)

    for i, param in enumerate(params.T):
        # Remove outliers from the parameters
        z_scores = (param - np.mean(param)) / np.std(param)
        # mask = np.abs(z_scores) < 3
        # param = param[mask]

        if i == 2:  # Hotspot width, assumed lognormal
            mean = np.exp(np.mean(np.log(param)))
            std_dev = np.exp(np.std(np.log(param))) * mean
        else:
            mean = np.mean(param)
            std_dev = np.std(param)
        median = np.median(param)
        lower_ci = np.percentile(param, 2.5)
        upper_ci = np.percentile(param, 97.5)

        labels = ["Gap Coefficient", "Hotspot Coefficient", "Hotspot Width"]

        if i == 2:  # Hotspot width, assumed lognormal
            print(f"{labels[i]} : Median = {median}, Mean = {mean}, Std Dev = {std_dev}, "
                  f"95% CI = [{lower_ci:.2e}, {upper_ci:.2e}]")
        else:
            print(f"{labels[i]}: Median = {median}, Mean = {mean:.4f}, Std Dev = {std_dev:.4f}, "
                  f"95% CI = [{lower_ci:.2e}, {upper_ci:.2e}]")
            stats.append({
                "mean": mean,
                "std_dev": std_dev,
                "95%_CI": (lower_ci, upper_ci)
            })
    return stats


# def bootstrap(pkl_path):
#     paper_sample = "/data/tir_vol1/louis/Sen_ET/flanders_earthdata_2019_2024/Ecostress/large_sample.pkl"
#     df = pd.read_pickle(paper_sample)
#     obs = ObservationDataframe(df)
#     dataframe = obs.dataframe
#
#     num_iterations = 1000


#

# main()

def create_dirpar_distribution_file(dataframe, gain,offset, num_iterations=1000, obs_pair_as_sample =False, save_as = None, n_datapoints_per_sample=None, winter =False):
    # iterate in steps of 100 to allow regular saving of the dataframe
    iterations_per_save = 100
    for i in range(num_iterations // iterations_per_save):
        print(f"Bootstrapping iteration {i * iterations_per_save}/{num_iterations}...")

        bootstrapped_params = get_dirpar_distribution(dataframe, num_iterations=iterations_per_save, obs_pair_as_sample=obs_pair_as_sample,
                                                      gain=gain,
                                                      offset=offset, save_as=False, n_datapoints_per_sample=n_datapoints_per_sample, winter = winter)

        if len(bootstrapped_params) != 3:
            bstrp_par_dict = {"Gap Coefficient": bootstrapped_params, "Hotspot Coefficient": np.array([]),
                              "Hotspot Width": np.array([])}
        else:
            bstrp_par_dict = {"Gap Coefficient": bootstrapped_params[0],
                              "Hotspot Coefficient": bootstrapped_params[1],
                              "Hotspot Width": bootstrapped_params[2]}

        # save the dictionary to a file
        save_path = save_as
        if os.path.exists(save_path):
            with open(save_path, 'rb') as f:
                existing_dict = pickle.load(f)
            for key in bstrp_par_dict:
                if bstrp_par_dict[key].size > 0:
                    existing_dict[key] = np.concatenate([existing_dict[key], bstrp_par_dict[key]])
            with open(save_path, 'wb') as f:
                pickle.dump(existing_dict, f)
        else:
            with open(save_path, 'wb') as f:
                pickle.dump(bstrp_par_dict, f)


    return

def create_dirpar_distributions():

    sample_size = "large_sample"
    num_iterations = 1000
    obs_pair_sampling = False
    ###################PARAMETER TO LIMIT THE NUMBER OF SELECTED PIXELS/OBSERVATIONS PER BOOTSTRAP SAMPLE#####################
    n_datapoints_per_sample = 10000

    general_processing = False
    lc_processing = True
    lai_processing = True
    time_processing = True
    season_processing = True


    paper_sample = f"/data/tir_vol1/louis/Sen_ET/flanders_earthdata_2019_2024/Ecostress/{sample_size}.pkl"
    df = pd.read_pickle(paper_sample)
    obs = ObservationDataframe(df)


    gain = obs.gain
    offset = obs.offset
    dataframe = obs.dataframe

    # check if n_datapoints is not exceeding the number of observations in case of obs_pair_sampling = True
    if obs_pair_sampling:
        n_observations = dataframe["S3_time"].nunique()
        if n_datapoints_per_sample is None:
            pass
        elif n_datapoints_per_sample > n_observations:
            print(f"Warning: n_datapoints_per_sample ({n_datapoints_per_sample}) is greater than the number of observations ({n_observations}). Setting n_datapoints_per_sample to {n_observations}.")
            n_datapoints_per_sample = n_observations


    label = "observation" if obs_pair_sampling else "pixel"

    save_as_general = f"/data/tir_vol1/louis/Sen_ET/paper results/data/{label}_bootstrapped_params_{sample_size}_{num_iterations}iterations_{n_datapoints_per_sample}number_of_samples_per_bootstrap.pkl"
    save_as_landcover = f"/data/tir_vol1/louis/Sen_ET/paper results/data/{label}_bootstrapped_params_{sample_size}_landcover_{num_iterations}iterations_{n_datapoints_per_sample}number_of_samples_per_bootstrap.pkl"
    save_as_time = f"/data/tir_vol1/louis/Sen_ET/paper results/data/{label}_bootstrapped_params_{sample_size}_time_{num_iterations}iterations_{n_datapoints_per_sample}number_of_samples_per_bootstrap.pkl"
    save_as_season = f"/data/tir_vol1/louis/Sen_ET/paper results/data/{label}_bootstrapped_params_{sample_size}_season_{num_iterations}iterations_{n_datapoints_per_sample}number_of_samples_per_bootstrap.pkl"
    save_as_lai = f"/data/tir_vol1/louis/Sen_ET/paper results/data/{label}_bootstrapped_params_{sample_size}_LAI_{num_iterations}iterations_{n_datapoints_per_sample}number_of_samples_per_bootstrap.pkl"

    ###################GENERAL BOOTSTRAP FOR THE FULL SAMPLE#####################
    if general_processing:
        create_dirpar_distribution_file(dataframe, gain, offset,num_iterations = num_iterations,
                                        obs_pair_as_sample = False, save_as= save_as_general, n_datapoints_per_sample=n_datapoints_per_sample)


    ####################BOOTSTRAP FOR MORNING AND EVENING SAMPLES#####################
    if time_processing:
        df_time = time_subdfs(dataframe, time= True, season=False)
        for time in df_time:
            try:
                print(f"Processing time: {time}")
                save_path = save_as_time.replace("time", f"{time}")
                create_dirpar_distribution_file(df_time[time], gain, offset,num_iterations = num_iterations,
                                                obs_pair_as_sample = False, save_as= save_path, n_datapoints_per_sample=n_datapoints_per_sample)
            except Exception as e:
                print(f"Error processing land cover {df_time}: {e}")
                continue

    ####################BOOTSTRAP FOR WINTER AND SUMMER SAMPLES#####################
    if season_processing:
        df_season = time_subdfs(dataframe, time=False, season=True)
        for season in df_season:
            try:
                print(f"Processing season: {season}")
                save_path = save_as_season.replace("season", f"{season}")
                create_dirpar_distribution_file(df_season[season], gain, offset,num_iterations = num_iterations,
                                                obs_pair_as_sample = False, save_as= save_path, n_datapoints_per_sample=n_datapoints_per_sample,
                                                winter = True if season == "Winter" else False)
            except Exception as e:
                print(f"Error processing land cover {df_season}: {e}")
                continue

    ####################BOOTSTRAP FOR LAND COVER SAMPLES#####################
    if lc_processing:
        df_lc = lc_subdfs(dataframe, pure_land_cover_pixel=True)

        for lc in df_lc:
            try:
                print(f"Processing land cover: {lc}")
                save_path = save_as_landcover.replace("landcover", f"{lc}")
                create_dirpar_distribution_file(df_lc[lc], gain, offset,num_iterations = num_iterations,
                                                obs_pair_as_sample = False, save_as= save_path, n_datapoints_per_sample=n_datapoints_per_sample)
            except Exception as e:
                print(f"Error processing land cover {lc}: {e}")
                continue

    ###################BOOTSTRAP FOR LAI SAMPLES#####################
    if lai_processing:
        lai_intervals = [
            (0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1),
            (1, 2), (2, 8)
        ]
        df_lai = lai_subdfs(dataframe, lai_intervals = lai_intervals)

        for lai in df_lai:
            try:
                print(f"Processing LAI: {lai}")
                save_path = save_as_lai.replace("LAI", f"LAI_{lai}")
                create_dirpar_distribution_file(df_lai[lai], gain, offset,num_iterations = num_iterations,
                                                obs_pair_as_sample = False, save_as= save_path, n_datapoints_per_sample=n_datapoints_per_sample)
            except Exception as e:
                print(f"Error processing LAI {lai}: {e}")
                continue



def show_figure(path, save_to=None):
    with open(path, 'rb') as f:
        existing_dict = pickle.load(f)
    # # #

    # get_dirpar_distribution(existing_dict, obs_pair_as_sample=False)
    print(len(existing_dict["Gap Coefficient"]))
    if len(existing_dict["Hotspot Coefficient"]) > 0:
        params = np.column_stack([existing_dict["Gap Coefficient"], existing_dict["Hotspot Coefficient"], existing_dict["Hotspot Width"]])
    else:
        params = np.column_stack([existing_dict["Gap Coefficient"], np.zeros(len(existing_dict["Gap Coefficient"])),
                                 np.zeros(len(existing_dict["Gap Coefficient"]))])
    get_bootstrap_stats(params)
    plot_bootstrap_distribution(params, save_to= save_to)
    print("Done")

    # def archived_main():
    #     def bootstrap():
    #         # iterate in steps of 100 to allow regular saving of the dataframe
    #         for i in range(num_iterations // 10):
    #             print(f"Bootstrapping iteration {i * 10}/{num_iterations}...")
    #
    #             bootstrapped_params = get_dirpar_distribution(dataframe, num_iterations=10, obs_pair_as_sample=False,
    #                                                           gain=obs.gain,
    #                                                           offset=obs.offset, save_as=False)
    #
    #             if bootstrapped_params.ndim == 1:
    #                 bstrp_par_dict = {"Gap Coefficient": bootstrapped_params, "Hotspot Coefficient": np.array([]),
    #                                   "Hotspot Width": np.array([])}
    #             else:
    #                 bstrp_par_dict = {"Gap Coefficient": bootstrapped_params[0],
    #                                   "Hotspot Coefficient": bootstrapped_params[1],
    #                                   "Hotspot Width": bootstrapped_params[2]}
    #
    #             # save the dictionary to a file
    #             save_path = f'/data/tir_vol1/louis/Sen_ET/paper results/data/pixels_bootstrapped_params_large_sample_{time}.pkl'
    #             if os.path.exists(save_path):
    #                 with open(save_path, 'rb') as f:
    #                     existing_dict = pickle.load(f)
    #                 for key in bstrp_par_dict:
    #                     if bstrp_par_dict[key].size > 0:
    #                         existing_dict[key] = np.concatenate([existing_dict[key], bstrp_par_dict[key]])
    #                 with open(save_path, 'wb') as f:
    #                     pickle.dump(existing_dict, f)
    #             else:
    #                 with open(save_path, 'wb') as f:
    #                     pickle.dump(bstrp_par_dict, f)
    #
    #
    #
    #     paper_sample = "/data/tir_vol1/louis/Sen_ET/flanders_earthdata_2019_2024/Ecostress/small_sample.pkl"
    #     df = pd.read_pickle(paper_sample)
    #     obs = ObservationDataframe(df)
    #     dataframe = obs.dataframe
    #
    #     num_iterations = 1000
    #
    #     from src.dataframes.sub_dataframes import time_subdfs, lc_subdfs
    #     # # df_lc = lc_subdfs(dataframe, pure_land_cover_pixel=True)
    #     # df_lc = {}
    #     df_time = time_subdfs(df, time= True, season=False)
    #     # df_season = time_subdfs(df, time=False, season=True)
    #     # df_season ={}
    #     # for lc in df_lc:
    #     #     try:
    #     #         print(f"Processing land cover: {lc}")
    #     #         dataframe = df_lc[lc]
    #     #         # dataframe= df_dict["Winter"]
    #     #
    #     #         num_iterations = 1000
    #     #         # get sample of the dataframe
    #     #         dataframe = dataframe.sample(frac=1, random_state=1).reset_index(drop=True)
    #     #         bootstrap()
    #     #
    #     #     except Exception as e:
    #     #         print(f"Error processing land cover {lc}: {e}")
    #     #         continue
    #
    #
    #         # # check if the file was saved correctly
    #
    #     for time in df_time:
    #         if time == "Morning":
    #             continue
    #         try:
    #             print(f"Processing time: {time}")
    #             dataframe = df_time[time]
    #             # dataframe= df_dict["Winter"]
    #
    #             num_iterations = 1000
    #             # get sample of the dataframe
    #             dataframe = dataframe.sample(frac=1, random_state=1).reset_index(drop=True)
    #             bootstrap()
    #
    #         except Exception as e:
    #             print(f"Error processing time {time}: {e}")
    #             continue
    #
    #     # for season in df_season:
    #     #     try:
    #     #         print(f"Processing season: {season}")
    #     #         dataframe = df_season[season]
    #     #         # dataframe= df_dict["Winter"]
    #     #
    #     #         num_iterations = 1000
    #     #         # get sample of the dataframe
    #     #         dataframe = dataframe.sample(frac=1, random_state=1).reset_index(drop=True)
    #     #         bootstrap()
    #     #
    #     #     except Exception as e:
    #     #         print(f"Error processing season {season}: {e}")
    #     #         continue
    #
    #     # with open("/data/tir_vol1/louis/Sen_ET/paper results/data/bootstrapped_params.pkl", "rb") as f:
    #     #     loaded_bstrp_par_dict = pickle.load(f)
    #     # # print the loaded dictionary
    #     # print("Loaded bootstrapped parameters:")
    #     # for key, value in loaded_bstrp_par_dict.items():
    #     #     print(f"{key}: {value[:5]}...")  # Print first 5 values for brevity
    #
    #     #
    #     # get_bootstrap_stats(bootstrapped_params)
    #     # plot_bootstrap_distribution(bootstrapped_params)
# create_dirpar_distributions()
path =f"/data/tir_vol1/louis/Sen_ET/paper results/data/pixel_bootstrapped_params_large_sample_1000iterations_10000number_of_samples_per_bootstrap.pkl"
lc_path_template =f"/data/tir_vol1/louis/Sen_ET/paper results/data/pixel_bootstrapped_params_large_sample_LANDCOVER_1000iterations_10000number_of_samples_per_bootstrap.pkl"
lai_path_template =f"/data/tir_vol1/louis/Sen_ET/paper results/data/pixel_bootstrapped_params_large_sample_LAI_1000iterations_10000number_of_samples_per_bootstrap.pkl"
temporal_template = f"/data/tir_vol1/louis/Sen_ET/paper results/data/pixel_bootstrapped_params_large_sample_TIME_1000iterations_10000number_of_samples_per_bootstrap.pkl"


landcovers = ["Permanent Water Bodies", "Tree Cover", "Cropland", "Grassland", "Built-up"]
lais = ["0:0.25", "0.25:0.5","0.5:0.75", "0.75:1", "1:2", "2:8"]
temps = ["Evening","Morning", "Winter", "Summer"]
#

print("General sample:")
show_figure(path, save_to = f'/data/tir_vol1/louis/Sen_ET/paper results/pixel_bootstrapped_params_large_sample_1000iterations_10000number_of_samples_per_bootstrap.png')

# for time in temps:
#     path = temporal_template.replace("TIME", time)
#     print(f"Time/Season: {time}")
#     show_figure(path)
#
# for lc in landcovers:
#     path = lc_path_template.replace("LANDCOVER", lc)
#     print(f"Land cover: {lc}")
#     show_figure(path)
#
# for lai in lais:
#     path = lai_path_template.replace("LAI", f"LAI_{lai}")
#     print(f"LAI: {lai}")
#     show_figure(path)
plt.show()
