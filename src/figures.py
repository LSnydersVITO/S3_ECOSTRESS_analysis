import matplotlib.pyplot as plt
import matplotlib.ticker as tick
import seaborn as sns
import numpy as np
from matplotlib.pyplot import contourf, savefig
from sklearn.metrics import r2_score

import dataframes.dataframes as dataframes
import landcover as landcover

THRESHOLD = 0.0001 # threshold for the density plot
VMAX = 0.008  # maximum value for the density plot
XLIM = [-20, 60]  # x-axis limits for the density plot
YLIM = [-8, 8]  # y-axis limits for the density plot
WINDOW_SIZE = 10  # window size for the moving average in degrees

def trd_plot(vinnikov_parameter, rl_magn=None, rl_width=None, ax = None, title=None, minimum_cbar=None, maximum_cbar=None, season = None, tod = None, norm = None):
    def gap_effect(vza,vinnikov):
        return vinnikov * (1 - np.cos(np.radians(vza)))

    def hotspot_effect(vza, sza, raa, rl_magn, rl_width):
        def rl_kernel(vza, sza, raa, k):
            sza = np.radians(sza)
            vza = np.radians(vza)
            raa = np.radians(raa)

            f = np.sqrt((np.tan(sza) ** 2) + (np.tan(vza) ** 2) - 2 * np.tan(sza) * np.tan(vza) * np.cos(raa))
            f_n = np.tan(sza)
            return (np.exp(-k * f) - np.exp(-k * f_n)) / (1 - np.exp(-k * f_n))

        return rl_magn * rl_kernel(vza, sza, raa, rl_width)

    saa = 150
    if season == "Winter":
        sza = 65
    elif season == "Summer":
        sza = 45
    else:
        sza = 55

    theta = np.linspace(1, 60  , 600)
    phi = np.linspace(0, 360, 361)
    theta_mesh, phi_mesh = np.meshgrid(theta, phi)
    sza_mesh = np.ones_like(theta_mesh) * sza
    rel_phi_mesh = phi_mesh - saa

    gap_effect = gap_effect(theta_mesh, vinnikov_parameter)
    hotspot_effect = hotspot_effect(theta_mesh, sza_mesh, rel_phi_mesh, rl_magn, rl_width)
    temperatures = gap_effect + hotspot_effect

    if minimum_cbar is None:
        minimum_cbar = np.nanpercentile(temperatures, 1) - 0.1 * (
                np.nanmean(temperatures) - np.nanpercentile(temperatures, 1))
    if maximum_cbar is None:
        maximum_cbar = np.nanmax(temperatures)

    if minimum_cbar == maximum_cbar:
        minimum_cbar = -1
        maximum_cbar = 1
    phi_mesh = np.radians(phi_mesh)

    if ax is None:
        fig = plt.figure(figsize=(5.61, 2.81))
        ax = fig.add_subplot(projection='polar')
        ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2])

        clb = plt.colorbar(
            ax.contourf(phi_mesh, theta_mesh, temperatures, np.linspace(minimum_cbar, maximum_cbar, 100)),
            ax=plt.gca(), format=tick.FormatStrFormatter('%.1f'), pad=0.1, norm = norm)

        # Create a custom ticker that only shows integers
        integer_locator = tick.MaxNLocator(integer=True)
        clb.ax.yaxis.set_major_locator(integer_locator)
        clb.ax.yaxis.set_major_locator(tick.MultipleLocator(0.5))
        # clb.ax.tick_params(labelsize=9)
        clb.ax.set_title(r"LST($\theta$,$\phi$) - LST$_{\text{nadir}}$ [K]")
        contourf = None


    else:
        # contourf = ax.contourf(phi_mesh, np.radians(theta_mesh), temperatures, np.linspace(minimum_cbar, maximum_cbar, 100))
        contourf = ax.contourf(phi_mesh,theta_mesh, temperatures, np.linspace(minimum_cbar, maximum_cbar, 100), norm = norm)
        ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2])

        if tod is not None:
            ax.set_xlabel(tod)
        else:
            ax.set_xlabel(title)

    # North at top
    ax.set_theta_zero_location('N')
    # Clockwise rotation
    ax.set_theta_direction(-1)
    ax.set_yticks(np.linspace(15, 60, 4))
    ax.set_ylim(top=60)
    if tod != "Night":
        sun_theta = np.radians(saa)  # Convert solar azimuth angle to radians
        sun_radius = sza  # Solar zenith angle
        ax.scatter(sun_theta, sun_radius, color='r', s=100, marker='*', label='Sun')


    # ax.set_title(title if title is not None else "Modelled Directional Effects", fontsize=12)
    # plt.title("Modelled Directional Effects", fontsize=14)

    if contourf is not None:
        return contourf

def plot_satellite_earth_sun_angle(dataframe, gain, offset, satellite = "S3" ,histogram = True,as_density_plot=False, add_trendlines=True, ax=None):
    def plot_moving_average():
        dataframe = sunpresent_dataframe
        window_size = 20
        adapt_edge_window = False

        organised_dataframe = dataframe.sort_values(by="angle_sun_sat", ascending=True)
        sesa_range = [organised_dataframe["angle_sun_sat"].min(), organised_dataframe["angle_sun_sat"].max()]
        sesa_values = np.linspace(sesa_range[0], sesa_range[1], 1000)
        temp_moving_average = []
        tem_moving_average_std = []
        temp_uncertainty_moving_average = []
        sharpening_uncertainty = 2
        for sesa in sesa_values:
            upper_bound = sesa + window_size / 2
            lower_bound = sesa - window_size / 2
            if adapt_edge_window:
                if upper_bound > sesa_range[1]:
                    upper_bound = sesa_range[1]
                    lower_bound = sesa - (upper_bound - sesa)
                elif lower_bound < sesa_range[0]:
                    lower_bound = sesa_range[0]
                    upper_bound = sesa + (sesa - lower_bound)

            filtered_range = dataframe[(dataframe['angle_sun_sat'] >= lower_bound)
                                       & (dataframe['angle_sun_sat'] <= upper_bound)]
            n_observations = filtered_range['validation_time'].nunique()
            temp_moving_average.append(filtered_range['y_data'].mean())
            tem_moving_average_std.append(filtered_range['y_data'].std())
            average_std = np.sqrt(np.sum(filtered_range['validation_LST_err']**2 + filtered_range['original_S3_LST_uncertainty']**2 + sharpening_uncertainty**2) / len(filtered_range))
            temp_uncertainty_moving_average.append(average_std / np.sqrt(n_observations))

        ax.plot(sesa_values, temp_moving_average, color='r', linewidth=2, label=f"Moving average [+/-{int(window_size/2)}°]")
        ax.fill_between(sesa_values, np.array(temp_moving_average) -  np.array(temp_uncertainty_moving_average),
                            np.array(temp_moving_average) +  np.array(temp_uncertainty_moving_average), color='r', alpha=0.5, label=r'1$\sigma$ interval')
        ax.fill_between(sesa_values, np.array(temp_moving_average) - 2 * np.array(temp_uncertainty_moving_average),
                         np.array(temp_moving_average) + 2 * np.array(temp_uncertainty_moving_average), color='r', alpha=0.25, label=r'2$\sigma$ interval')



        # plt.fill_between(vza_values,np.array(temp_moving_average) - np.array(tem_moving_average_std),
        #                  np.array(temp_moving_average) + np.array(tem_moving_average_std), color='b', alpha=0.15, label=r'1$\sigma$ interval')
        return

    def angle_between_vectors(vza, vaa, sza, saa):
        vza = np.radians(vza)
        vaa = np.radians(vaa)
        sza = np.radians(sza)
        saa = np.radians(saa)
        return np.degrees(np.arccos(np.cos(vza) * np.cos(sza) + np.sin(vza) * np.sin(sza) * np.cos(vaa - saa)))

    def remove_sunless_pixels(dataframe):
        return dataframe[(dataframe["original_S3_sza"] > 0) & (dataframe["original_S3_sza"] < 90)]

    # create sunpresent dataframe without affecting the original dataframe
    sunpresent_dataframe = remove_sunless_pixels(dataframe)
    if satellite == "S3":
        sunpresent_dataframe["angle_sun_sat"] = angle_between_vectors(sunpresent_dataframe["original_S3_vza"], sunpresent_dataframe["original_S3_vaa"],
                                                        sunpresent_dataframe["original_S3_sza"], sunpresent_dataframe["original_S3_saa"])
    elif satellite == "ECOSTRESS":
        sunpresent_dataframe["angle_sun_sat"] = angle_between_vectors(sunpresent_dataframe["validation_vza"], sunpresent_dataframe["validation_vaa"],
                                                        sunpresent_dataframe["validation_sza"], sunpresent_dataframe["validation_saa"])
    else:
        raise ValueError("Satellite must be either 'S3' or 'ECOSTRESS'")

    if histogram is True:
        # Plot histogram of the angle between the sun and the S3 satellite. plot y axis in log scale. put thicks every 10°
        plt.hist(sunpresent_dataframe["angle_sun_sat"], bins=200, color='b', alpha=0.7)
        plt.yscale('log')
        plt.xticks(np.arange(0, 90, 5))
        plt.xlabel(f"Angle between the Sun and the {satellite} satellite [°]")
        plt.ylabel("Pixel pair count [log scale]")
        plt.title(f"Distribution of the angle between the Sun and the {satellite} satellite")

    if ax is None:
        plt.figure()

    if as_density_plot:
        y = list((sunpresent_dataframe["lst_S3hr"] - offset) / gain - sunpresent_dataframe["validation_LST"])
        sunpresent_dataframe["y_data"] = (sunpresent_dataframe["lst_S3hr"] - offset) / gain - sunpresent_dataframe[
            "validation_LST"]
        if satellite is "ECOSTRESS":
            sunpresent_dataframe["y_data"] *= -1
        sns.kdeplot(data=sunpresent_dataframe, x="angle_sun_sat", y="y_data", fill=True, cmap="turbo",
                    thresh=0.02, levels=500, cut=0, ax = ax)
        if add_trendlines:
            plot_moving_average()


    else:
        ax.scatter(sunpresent_dataframe["angle_sun_sat"], (sunpresent_dataframe["lst_S3hr"]-offset)/gain- sunpresent_dataframe["validation_LST"], s=0.0005, color='k')
    #plot zero line
    ax.set_xticks(np.arange(0, 90, 5))
    ax.set_ylim([-15,15])

    if satellite == "S3":
        satellite = "Sentinel-3"
        ax.set_ylabel("$\mathregular{LST_{S3} - LST_{ECOSTRESS}}$ [K]")
    else:
        ax.set_ylabel("$\mathregular{LST_{ECOSTRESS} - LST_{S3}}$ [K]")
    ax.axhline(y=0, color='k')
    ax.set_xlabel(rf"$\mathregular{{\alpha_{{{satellite}}}\ [°]}}$")
    ax.set_ylim([-7,7])
    # legend = ax.legend(loc='upper right')

    return

def sat_angular_sampling(dataframe, combine_figures=True):
    if combine_figures:
        fig, axs = plt.subplots(2, 2)
        axs = axs.flatten()
    else:
        fig, axs = None, [None] * 4

    # create histograms of the viewing zenith and azimuth angles of the S3 satellite
    if not combine_figures:
        plt.figure()
        axs[0].set_xlabel("Viewing zenith angle S3 [°]")
        axs[0].set_ylabel("Pixel count")
        axs[0].set_title("Distribution of the viewing zenith angle of the S3 satellite")

    axs[0].hist(dataframe["original_S3_vza"], bins=1000, color='b', alpha=0.7)
    axs[0].set_xlabel(r"$\mathregular{\theta_{S3}\ [°]}$")
    axs[0].set_xlim([0, 60])
    axs[0].set_ylim([0, 10000])
    axs[0].set_yticks(np.arange(0, 10001, 2500))

    if not combine_figures:
        plt.figure()
        axs[1].set_xlabel(r"$\mathregular{\phi_{S3}\ [°]}$")
        axs[1].set_ylabel("Pixel count")
        axs[1].set_title("Distribution of the viewing azimuth angle of the S3 satellite")

    axs[1].hist(dataframe["original_S3_vaa"], bins=1000, color='b', alpha=0.7)
    axs[1].set_xlabel(r"$\mathregular{\phi_{S3}\ [°]}$")
    axs[1].set_xlim([0, 360])
    axs[1].set_xticks(np.arange(0, 361, 60))
    axs[1].set_ylim([0, 60000])
    axs[1].set_yticks(np.arange(0, 60001, 15000))


    # create histograms of the viewing zenith and azimuth angles of the ECOSTRESS satellite
    if not combine_figures:
        plt.figure()
        axs[2].set_xlabel(r"$\mathregular{\theta_{ECOSTRESS}\ [°]}$")
        axs[2].set_title("Distribution of the viewing zenith angle of the ECOSTRESS satellite")

    axs[2].hist(dataframe["validation_vza"], bins=1000, color='b', alpha=0.7)
    axs[2].set_xlabel(r"$\mathregular{\theta_{ECOSTRESS}\ [°]}$")
    axs[2].set_xlim([0, 60])
    axs[2].set_yticks(np.arange(0, 15001, 3500))

    if not combine_figures:
        plt.figure()
        axs[3].set_xlabel(r"$\mathregular{\phi_{ECOSTRESS}\ [°]}$")
        axs[3].set_ylabel("Pixel count")
        axs[3].set_title("Distribution of the viewing azimuth angle of the ECOSTRESS satellite")

    axs[3].hist(dataframe["validation_vaa"], bins=1000, color='b', alpha=0.7)
    axs[3].set_xlabel(r"$\mathregular{\phi_{ECOSTRESS}\ [°]}$")
    axs[3].set_xlim([0, 360])
    axs[3].set_xticks(np.arange(0, 361, 60))
    axs[3].set_yticks(np.arange(0, 18001, 4000))


    # set font size of labels
    for ax in axs:
        ax.tick_params(axis='both', which='major', labelsize=10)

    if combine_figures:
        fig.text(0.015, 0.5, 'Pixel count', ha='center', va='center', rotation='vertical')
        # plt.tight_layout()
        plt.tight_layout(rect=[0.01, 0, 1, 1])
    savefig('/data/tir_vol1/louis/Sen_ET/paper results/sat_angular_sampling_low_res', dpi=300)
    savefig('/data/tir_vol1/louis/Sen_ET/paper results/sat_angular_sampling_high_res', dpi=600)
    return

# def sat_angular_sampling(dataframe, combine_figures = True):
#     # create two histograms of the viewing zenith and azimuth angles of the S3 satellite
#     plt.figure()
#     plt.hist(dataframe["original_S3_vza"], bins=1000, color='b', alpha=0.7)
#     plt.xlabel("Viewing zenith angle (VZA) S3 [°]")
#     plt.ylabel("Pixel pair count")
#     plt.title("Distribution of the viewing zenith angle of the S3 satellite")
#
#     plt.figure()
#     plt.hist(dataframe["original_S3_vaa"], bins=1000, color='b', alpha=0.7)
#     plt.xlabel("Viewing azimuth angle (VAA) S3 [°]")
#     plt.ylabel("Pixel pair count")
#     plt.title("Distribution of the viewing azimuth angle of the S3 satellite")
#
#     # create two histograms of the viewing zenith and azimuth angles of the ECOSTRESS satellite
#     plt.figure()
#     plt.hist(dataframe["validation_vza"], bins=1000, color='b', alpha=0.7)
#     plt.xlabel("Viewing zenith angle (VZA) ECOSTRESS [°]")
#     plt.ylabel("Pixel pair count")
#     plt.title("Distribution of the viewing zenith angle of the ECOSTRESS satellite")
#
#     plt.figure()
#     plt.hist(dataframe["validation_vaa"], bins=1000, color='b', alpha=0.7)
#     plt.xlabel("Viewing azimuth angle (VAA) ECOSTRESS [°]")
#     plt.ylabel("Pixel pair count")
#     plt.title("Distribution of the viewing azimuth angle of the ECOSTRESS satellite")
#
#     return
def combine_dir_effects_figures(df_dict, offset, gain, add_trendlines = True, total_pixels= None):
    def plot_moving_average(df, ax, legend = False):
        window_size = WINDOW_SIZE
        adapt_edge_window = False

        organised_dataframe = df.sort_values(by="VZA difference", ascending=True)
        vza_range = [organised_dataframe["VZA difference"].min(), organised_dataframe["VZA difference"].max()]
        vza_values = np.linspace(vza_range[0], vza_range[1], 1000)
        temp_moving_average = []
        tem_moving_average_std = []
        temp_uncertainty_moving_average = []
        sharpening_uncertainty = 2
        for vza in vza_values:
            upper_bound = vza + window_size / 2
            lower_bound = vza - window_size / 2
            if adapt_edge_window:
                if upper_bound > vza_range[1]:
                    upper_bound = vza_range[1]
                    lower_bound = vza - (upper_bound - vza)
                elif lower_bound < vza_range[0]:
                    lower_bound = vza_range[0]
                    upper_bound = vza + (vza - lower_bound)

            filtered_range = df[(df['VZA difference'] >= lower_bound)
                                       & (df['VZA difference'] <= upper_bound)]
            n_observations = filtered_range['validation_time'].nunique()
            temp_moving_average.append(filtered_range['T difference'].mean())
            tem_moving_average_std.append(filtered_range['T difference'].std())
            average_std = np.sqrt(np.sum(filtered_range['validation_LST_err']**2 + filtered_range['original_S3_LST_uncertainty']**2 + sharpening_uncertainty**2) / len(filtered_range))
            temp_uncertainty_moving_average.append(average_std / np.sqrt(n_observations))

        ax.plot(vza_values, temp_moving_average, color='r', linewidth=2, label=f"Moving average [+/-{int(window_size/2)}°]")
        ax.plot(vza_values, np.array(temp_moving_average) - np.array(temp_uncertainty_moving_average), color='r', linestyle='--', linewidth=1, label=r'+/- $\sigma$')
        ax.plot(vza_values, np.array(temp_moving_average) + np.array(temp_uncertainty_moving_average), color='r', linestyle='--', linewidth=1)

        # ax.fill_between(vza_values, np.array(temp_moving_average) -  np.array(temp_uncertainty_moving_average),
        #                     np.array(temp_moving_average) +  np.array(temp_uncertainty_moving_average), color='r', alpha=0.5, label=r'1$\sigma$ interval')
        # ax.fill_between(vza_values, np.array(temp_moving_average) - 2 * np.array(temp_uncertainty_moving_average),
        #                  np.array(temp_moving_average) + 2 * np.array(temp_uncertainty_moving_average), color='r', alpha=0.25, label=r'2$\sigma$ interval')
        ax.set_ylim(YLIM)
        ax.set_xlim(XLIM)
        ax.grid(True, alpha=0.3)
        if legend:
            ax.legend()

    def subfigure(df, ax, legend= False):
        df.loc[:, "T difference"] = (df.loc[:, 'lst_S3hr'] - offset) / gain - df.loc[:,'validation_LST']
        df.loc[:, "VZA difference"] = df.loc[:, "original_S3_vza"] - df.loc[:, "validation_vza"]
        if total_pixels is not None:
            correction_factor = total_pixels/ len(df)
            vmax = VMAX * correction_factor
            threshold = THRESHOLD * correction_factor
        else:
            vmax = VMAX
            threshold = THRESHOLD
        ax.hlines(0, -25, 60, color='k')

        sns.kdeplot(data=df, x="VZA difference", y="T difference", fill=True, cmap="turbo",
                    thresh=threshold, levels=50, ax=ax, norm=plt.Normalize(vmax=vmax), cut = 0)


        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.set_xlim(XLIM)
        ax.set_ylim(YLIM)
        plot_moving_average(df, ax, legend)
        return

    cols = 2
    rows = (len(df_dict) + 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(7.48, 5.61*1.05))
    axs = axs.flatten()
    for i, (title, df) in enumerate(df_dict.items()):
        # switch the position of the two words in the title

        if i ==1:
            legend = True
            legend = False
        else:
            legend = False
        subfigure(df, axs[i], legend)
        if "Morning" in title:
            title  = title.replace("Morning ", "")
            title += " morning"
        if "Evening" in title:
            title = title.replace("Evening ", "")
            title += " night"
        axs[i].set_xlabel(title)

    # set common labels
    fig.text(0.5075, 0.015, r"$\mathregular{\theta_{S3} - \theta_{ECOSTRESS}}$ [°]", ha='center', va='center')
    fig.text(0.015, 0.5, "$\mathregular{LST_{S3} - LST_{ECOSTRESS}}$ [K]", ha='center', va='center', rotation='vertical')

    fig.legend(loc='upper center', bbox_to_anchor=(0.5, 1), ncol=3,
               handles=axs[0].get_legend_handles_labels()[0][:3], labels=axs[0].get_legend_handles_labels()[1][:3])
    plt.tight_layout(rect=[0.015, 0.015, 1, 0.95])
    plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/directional_effects_time_low_res', dpi=300)
    plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/directional_effects_time_high_res', dpi=600)
    plt.show()

    return


def directional_effects(dataframe, offset=0, gain=1, add_trendlines=False, region=None, land_cover_specific=False, as_cosine_difference=False, as_density_plot=False, subtitle=""):
    def plot_moving_average():
        window_size = WINDOW_SIZE
        adapt_edge_window = False

        organised_dataframe = dataframe.sort_values(by="VZA difference", ascending=True)
        vza_range = [organised_dataframe["VZA difference"].min(), organised_dataframe["VZA difference"].max()]
        vza_values = np.linspace(vza_range[0], vza_range[1], 1000)
        temp_moving_average = []
        tem_moving_average_std = []
        temp_uncertainty_moving_average = []
        sharpening_uncertainty = 2
        for vza in vza_values:
            upper_bound = vza + window_size / 2
            lower_bound = vza - window_size / 2
            if adapt_edge_window:
                if upper_bound > vza_range[1]:
                    upper_bound = vza_range[1]
                    lower_bound = vza - (upper_bound - vza)
                elif lower_bound < vza_range[0]:
                    lower_bound = vza_range[0]
                    upper_bound = vza + (vza - lower_bound)

            filtered_range = dataframe[(dataframe['VZA difference'] >= lower_bound)
                                       & (dataframe['VZA difference'] <= upper_bound)]
            n_observations = filtered_range['validation_time'].nunique()
            temp_moving_average.append(filtered_range['T difference'].mean())
            tem_moving_average_std.append(filtered_range['T difference'].std())
            individual_uncertainty = np.sqrt(filtered_range['validation_LST_err']**2 + filtered_range['original_S3_LST_uncertainty']**2 + sharpening_uncertainty**2)
            average_std = np.sum(individual_uncertainty) / len(filtered_range)
            # np.sqrt(np.sum(filtered_range['validation_LST_err']**2 + filtered_range['original_S3_LST_uncertainty']**2 + sharpening_uncertainty**2) / len(filtered_range))
            temp_uncertainty_moving_average.append(average_std / np.sqrt(n_observations))

        plt.plot(vza_values, temp_moving_average, color='r', linewidth=2, label=f"Moving average [+/-{int(window_size/2)}°]")
        plt.plot(vza_values, np.array(temp_moving_average) - np.array(temp_uncertainty_moving_average), color='r', linestyle='--', linewidth=1, label=r'+/- $\sigma$')
        plt.plot(vza_values, np.array(temp_moving_average) + np.array(temp_uncertainty_moving_average), color='r', linestyle='--', linewidth=1)

        # plt.fill_between(vza_values, np.array(temp_moving_average) -  np.array(temp_uncertainty_moving_average),
        #                     np.array(temp_moving_average) +  np.array(temp_uncertainty_moving_average), color='r', alpha=0.25, label=r'1$\sigma$ interval')
        # plt.fill_between(vza_values, np.array(temp_moving_average) - 2 * np.array(temp_uncertainty_moving_average),
        #                  np.array(temp_moving_average) + 2 * np.array(temp_uncertainty_moving_average), color='r', alpha=0.25, label=r'2$\sigma$ interval')


        # plt.fill_between(vza_values,np.array(temp_moving_average) - np.array(tem_moving_average_std),
        #                  np.array(temp_moving_average) + np.array(tem_moving_average_std), color='b', alpha=0.15, label=r'1$\sigma$ interval')
        return

    def plot_land_cover_specific_scatter():
        inverse_classes = landcover.inverse_classes_dictionary()

        # Group data by land cover
        grouped = dataframe.groupby("land_cover")

        # Define colors for each land cover
        colors = plt.cm.tab10(np.linspace(0, 1, len(grouped)))

        # Iterate over each group
        for (group_name, group_df), color in zip(grouped, colors):
            # Plot scatter plot for each group with color and trendline
            try:
                plt.scatter(group_df["VZA difference"], group_df["T difference"], s=0.5,
                            label=inverse_classes[group_name], color=color)
            except:
                print('')

    dataframe.loc[:,"T difference"] = (dataframe.loc[:,'lst_S3hr'] - offset) / gain - dataframe.loc[:,'validation_LST']
    dataframe.loc[:,"VZA difference"] = dataframe.loc[:,"original_S3_vza"] - dataframe.loc[:,"validation_vza"]
    plt.figure()
    plt.axhline(y=0, color='k')
    if as_cosine_difference:
        dataframe.loc[:,"cosine difference"] = np.cos(np.radians(dataframe.loc[:,"validation_vza"]))  - np.cos(np.radians(dataframe.loc[:,"original_S3_vza"]))
        plt.scatter(dataframe["cosine difference"], dataframe["T difference"], s=0.01, color='k',
                    label="Cross-calibrated pixel pair")
        # plot the regression line with the offset fixed to zero
        a,_,_,_ = np.linalg.lstsq(dataframe["cosine difference"].values[:, np.newaxis], dataframe["T difference"].values[:, np.newaxis], rcond=None)
        plt.plot(dataframe["cosine difference"].values[:, np.newaxis], a*dataframe["cosine difference"].values[:, np.newaxis], color='r', label='Regression line')

    else:
        if land_cover_specific:
            plot_land_cover_specific_scatter()
        else:
            if not as_density_plot:
                # Plot scatter plot for all data with trendline
                plt.scatter(dataframe["VZA difference"], dataframe["T difference"], s=0.0001, color='k',
                            label="Cross-calibrated pixel pair")
            else:
                sns.kdeplot(data=dataframe, x="VZA difference", y="T difference", fill=True, cmap="turbo", thresh=THRESHOLD,
                            levels=50, norm = plt.Normalize(vmax = VMAX), cut = 0)
            #incresse the size of the scatter point in the legend

        if add_trendlines:
            plot_moving_average()
    #add zero line
    plt.xlim(XLIM)
    plt.grid(True, alpha=0.3)
    plt.ylim(YLIM)
    # plt.ylim([-6,6])
    # plt.xlim([-13,60])
    # plt.xlabel("Viewing zenith angle (VZA) S3 - VZA ECOSTRESS [°]", fontsize=font_size)
    if as_cosine_difference:
        plt.xlabel("cos(VZA) S3 - cos(VZA) ECOSTRESS")
    else:
        plt.xlabel(r"$\mathregular{\theta_{S3} - \theta_{ECOSTRESS}}$ [°]")

    plt.ylabel("$\mathregular{LST_{S3} - LST_{ECOSTRESS}}$ [K]")
    # if region:
    #     plt.title(f"Directional Effects in {region.capitalize()} ")
    # else:
    #     plt.title(f"Directional Effects {subtitle}")


    #position the legend
    legend = plt.legend(loc='upper right')
    plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/gap_effects_low_res', dpi=300)
    plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/gap_effects_high_res', dpi=600)
    # legend.legendHandles[0]._sizes = [1]


def satellite_comparison(dataframe, use_gain_offset =False, density_plot=False):
    def hotspot_mask(vza, vaa, sza, saa):
        vza = np.radians(vza)
        vaa = np.radians(vaa)
        sza = np.radians(sza)
        saa = np.radians(saa)
        angle_between_vectors = np.degrees(np.arccos(np.cos(vza) * np.cos(sza) + np.sin(vza) * np.sin(sza) * np.cos(vaa - saa)))
        hotspot_msk = (sza < np.radians(90)) & (angle_between_vectors < 10)
        return hotspot_msk

    # Only keep vza differences of 10°
    # Filter the DataFrame based on the condition
    filtered_df = dataframe[np.abs(dataframe["original_S3_vza"] - dataframe["validation_vza"]) < 10]

    # remove the hotspot effect
    hotspot_msk_S3 = hotspot_mask(filtered_df ['original_S3_vza'].values, filtered_df ['original_S3_vaa'].values,
                                 filtered_df ['original_S3_sza'].values, filtered_df ['original_S3_saa'].values)
    hotspot_msk_validation = hotspot_mask(filtered_df['validation_vza'].values,filtered_df ['validation_vaa'].values,
                                    filtered_df['validation_sza'].values, filtered_df['validation_saa'].values)
    hotspot_msk = hotspot_msk_S3 | hotspot_msk_validation
    filtered_df = filtered_df[~hotspot_msk]

    plt.figure(figsize=(5.61,2.81))
    if use_gain_offset:
        gain, offset, r2, _ = dataframes.cross_calibration.get_cross_calibration_parameters(filtered_df)

        plt.plot(np.linspace(0, 400, 2), gain*np.linspace(0, 400, 2) + offset, color='r',
                 label=f"Cross-calibration line (R²={r2 % 1:.2f}):\ny = {gain:.3f}x + {offset:.2f} K")


        if density_plot:
            kde = sns.kdeplot(data=filtered_df, x="validation_LST", y="lst_S3hr", fill=True, cmap="turbo",
                              thresh=0.005, levels=50)

        else:
            plt.scatter(filtered_df["validation_LST"], filtered_df["lst_S3hr"], s=0.05, color='k', alpha=0.1)

        # get the spread from the difference between the two cross-calibrated LSTs
        cc_diff = (filtered_df["lst_S3hr"] - offset) / gain - filtered_df["validation_LST"]
        cc_mean, cc_std, cc_mae = np.nanmean(cc_diff), np.nanstd(cc_diff), np.nanmean(np.abs(cc_diff))
        print(f"Cross-calibrated LST difference mean: {cc_mean:.2f} K, std: {cc_std:.2f} K, MAE: {cc_mae:.2f} K")

        # get the spread from the difference between the two cross-calibrated LSTs
        cc_diff_low = ((filtered_df["lst_S3hr"] - offset) / gain - filtered_df["validation_LST"])[
            filtered_df["validation_LST"] < 295]
        cc_mean_low, cc_std_low = np.nanmean(cc_diff_low), np.nanstd(cc_diff_low)
        print(
            f"Cross-calibrated LST difference (validation_LST < 295) mean: {cc_mean_low:.2f} K, std: {cc_std_low:.2f} K")

        cc_diff_high = ((filtered_df["lst_S3hr"] - offset) / gain - filtered_df["validation_LST"])[
            filtered_df["validation_LST"] > 295]
        cc_mean_high, cc_std_high = np.nanmean(cc_diff_high), np.nanstd(cc_diff_high)
        print(
            f"Cross-calibrated LST difference (validation_LST > 295) mean: {cc_mean_high:.2f} K, std: {cc_std_high:.2f} K")

    else:
        if density_plot:
            kde = sns.kdeplot(data=filtered_df, x="validation_LST", y="lst_S3hr", fill=True, cmap="turbo",
                              thresh=0.05, levels=50, label="Pixel pair density", cut = 0)

        else:
            reg = sns.regplot(data=filtered_df, y="lst_S3hr", x="validation_LST", fit_reg=True,
                    scatter_kws={"s": 0.05, 'color': 'k', 'alpha': 0.1},
                    line_kws={'color': 'r'}, ci=None)
            r_squared = reg.get_lines()[0].get_label()
            plt.plot(np.linspace(0, 400, 2), np.linspace(0, 400, 2), color='k', label=f"1:1 line\nR² = {r_squared}")
    plt.plot(np.linspace(0, 400, 2), np.linspace(0, 400, 2), color='k', label="1:1 line")

    # Adjust x-axis and y-axis limits based on scatter points
    # xlim_min, xlim_max = filtered_df['validation_LST'].min(), filtered_df['validation_LST'].max()
    # ylim_min, ylim_max = filtered_df['lst_S3hr'].min(), filtered_df['lst_S3hr'].max()
    plt.xlim(270,315)
    plt.ylim(270, 315)

    plt.legend()
    # plt.legend(labels=["Pixel pair", "Cross-calibration line", "1:1 line"], fontsize=font_size)
    # plt.title("Comparison High-Resolution Sentinel-3 and ECOSTRESS LST")
    plt.xlabel("$\mathregular{LST_{ECOSTRESS}}$ [K]")
    plt.ylabel("$\mathregular{LST_{Sentinel-3}}$ (70 m) [K]")
    plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/satellite_comparison_low_res', dpi=300)
    plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/satellite_comparison_high_res', dpi=600)
    return


def cross_validation(dataframe, evaluations=100, error_type='ME', boxplot = True):
    original_error, cross_calibration_error, directionally_corrected_error = \
        dataframes.get_multiple_test_training_validation_stats(dataframe, evaluations, type_of_error=error_type)
    font_size = 14

    def boxplot_data(error_lists, labels):
        # this function plots the boxplot of the error list
        plt.figure()
        plt.boxplot(error_lists, patch_artist=True, labels=labels)

        return

    def plot_data(error_list, list_color, label):
        list_mean_avg, list_mean_std = np.nanmean(error_list), np.nanstd(error_list)

        # Plot average lines
        plt.plot(list(range(n)), error_list, marker="o", color=list_color, markersize=8, linestyle='none',
                 label=f'{label} ($\mu \pm \sigma$' f' = {"%.2f" % list_mean_avg} K' r'$\pm$'  f'{"%.2f" % list_mean_std} K)')

        plt.axhline(y=list_mean_avg, color=list_color, linestyle='-')
        y_low, y_high = list_mean_avg - list_mean_std, list_mean_avg + list_mean_std

        plt.fill_between(list(range(-100, int(evaluations + 100))), y_low, y_high, color=list_color, alpha=0.15)


    n = len(original_error)

    if boxplot:
        boxplot_data([original_error, cross_calibration_error, directionally_corrected_error], ["Original", "Cross Calibrated (CC)", "Directionally Corrected (+ CC)"])
        plt.ylabel(f"LST {error_type} [K]", fontsize=font_size)
        plt.xlabel(f"Test Set", fontsize=font_size)
        plt.title(f"Performance of Correction Strategy based on {evaluations} Tests", fontsize=font_size)



    else:
        plt.figure()
        plot_data(original_error, "r", "Original")
        plot_data(cross_calibration_error, "g", "Cross-calibrated")
        plot_data(directionally_corrected_error, "b", "Directionally corrected & cross-calibrated")
        plt.xlabel(f"Test set", fontsize=font_size)
        plt.xlim(-10, evaluations + 10)
        plt.ylabel(f"LST {error_type} for all pixel pairs in the test set [K]", fontsize=font_size)

    # plt.ylim(-3, 2.6)
    plt.tick_params(axis='x', bottom=True, labelbottom=True)
    # plt.title(f"Performance of correction stategy")
    plt.legend(fontsize=font_size)

    return


def loocross_validation(dataframe, error_type='ME', cross_cal_time_specific=False, dir_cor_time_specific=False, boxplot=True):
    sample_times, original_error, or_std, cross_calibration_error, cc_std, directionally_corrected_error, dir_std = \
        dataframes.get_loocv_stats(dataframe, error_type, cross_cal_time_specific, dir_cor_time_specific)

    def plot_data(error_list, std_list, list_color, label):
        list_mean_avg, list_mean_std = np.nanmean(error_list), np.nanstd(error_list)

        # Plot average lines
        plt.errorbar(list(range(n)), error_list, yerr=std_list, fmt='o', color=list_color, markersize=8,
                     label=f'{label} ($\mu \pm \sigma$ = {"%.2f" % list_mean_avg} K $\pm$ {"%.2f" % list_mean_std} K)',
                     capsize=5)
        plt.axhline(y=list_mean_avg, color=list_color, linestyle='-')

    font_size = 16
    n = len(sample_times)
    if boxplot:
        plt.figure()
        plt.boxplot([original_error, cross_calibration_error, directionally_corrected_error], patch_artist=True,
                    labels=["Original", "Cross-calibrated", "Directionally corrected & cross-calibrated"])
        plt.ylabel(f"LST {error_type} [K]", fontsize=font_size)
        plt.xlabel(f"Test Set", fontsize=font_size)
        plt.title(f"Performance of Correction Strategy based on LOOCV", fontsize=font_size)
    else:

        plt.figure()
        plot_data(original_error, or_std, "r", "Original")
        plot_data(cross_calibration_error, cc_std, "g", "Cross-calibrated")
        plot_data(directionally_corrected_error, dir_std, "b", "Directionally corrected & cross-calibrated)")

        plt.xlabel(f"Test set", fontsize=font_size)
        # plt.ylim(-3, 2.6)
        plt.ylabel(f"LST {error_type} for all pixel pairs in the test set [K]", fontsize=font_size)
        plt.tick_params(axis='x', bottom=True, labelbottom=True)
        # plt.title(f"Performance of correction stategy")
        plt.legend(fontsize=font_size)
    plt.show()

    return


def trd_model_2dplot(trd_coefficients, labels, season = None, lai = False):
    """
    This function creates a 2D plot of the TRD model
    :param trd_coefficients: list of tuples representing the coefficients of the vinnikov -RL model
    e.g. [(vin1, rl1, k1), (vin2, rl2, k2), ...]
    :param labels: labels of the subplots
    e.g. ["subset1", "subset2", ...]
    :return:
    """
    def gap_effect(vza,vinnikov):
        return vinnikov * (1 - np.cos(np.radians(vza)))

    def hotspot_effect(vza, sza, raa, rl_magn, rl_width):
        def rl_kernel(vza, sza, raa, k):
            sza = np.radians(sza)
            vza = np.radians(vza)
            raa = np.radians(raa)

            f = np.sqrt((np.tan(sza) ** 2) + (np.tan(vza) ** 2) - 2 * np.tan(sza) * np.tan(vza) * np.cos(raa))
            f_n = np.tan(sza)
            return (np.exp(-k * f) - np.exp(-k * f_n)) / (1 - np.exp(-k * f_n))

        return rl_magn * rl_kernel(vza, sza, raa, rl_width)

    if season == "Winter":
        sza = 65
    elif season == "Summer":
        sza = 45
    else:
        sza = 55
    # Change Permanent Water Bodies in  labels to Water Bodies
    labels = [label.replace("Permanent Water Bodies", "Water Bodies") for label in labels]
    zenith = np.linspace(-70, 70, 900)
    # invert labels and trd_coefficients
    if lai:
        labels = labels[::-1]
        trd_coefficients = trd_coefficients[::-1]
        cmap = plt.get_cmap('Greens')
        norm = plt.Normalize(vmin=-1, vmax=len(trd_coefficients))
        i = len(trd_coefficients)
    else:
        # use this order: Water bodies, Tree Cover, Grassland, Cropland, Built-up and change the order of the trd_coefficients
        trd_coefficients = [trd_coefficients[0], trd_coefficients[3], trd_coefficients[1], trd_coefficients[4], trd_coefficients[2]]
        labels = [labels[0], labels[3], labels[1], labels[4], labels[2]]
        colors=["tab:blue","forestgreen","lightgreen","y", "brown"]
        i=0

    # raa is 180 for negative zenith and 0 for positive zenith
    raa = np.where(zenith < 0, 180, 0)
    fig = plt.figure(figsize=(3.74, 3.74))

    for trd, label in zip(trd_coefficients, labels):
        vin, rl, k = trd
        dir_effects = gap_effect(abs(zenith), vin) + hotspot_effect(abs(zenith), sza, raa, rl, k)
        if lai:
            color = cmap(norm(i))
            plt.plot(zenith, dir_effects, label=label, color=color)
            i -= 1
        else:
            plt.plot(zenith, dir_effects, label=label, color=colors[i])
            i+=1

    plt.hlines(y=0, xmin= -80, xmax = 80, color='k', linestyle='--', linewidth=1)
    plt.xticks(np.arange(-80, 81, 20))
    plt.xlim(-60, 60)
    plt.legend(loc='lower center', ncol=1)

    # theta
    plt.xlabel(r"$\mathregular{\theta}$ [°]")
    plt.ylabel(r"$\mathregular{LST(\theta) - LST(0°)}$ [K]")
    plt.tight_layout()
    return plt


def gap_effect_2dplot(vinnikov_parameters, labels):
    cmap = plt.get_cmap('RdBu')
    theta = np.linspace(-60, 60, 600)

    fig = plt.figure()
    ax = fig.add_subplot()
    norm = plt.Normalize(min(vinnikov_parameters), max(vinnikov_parameters))

    # Create a colormap
    cmap = plt.get_cmap('RdBu')
    for vinnikov, label in zip(vinnikov_parameters, labels):

        gap_effect = vinnikov * (1 - np.cos(np.radians(theta)))
        color = cmap(norm(vinnikov))
        norm = plt.Normalize(min(vinnikov_parameters), max(vinnikov_parameters))

        ax.plot(theta, gap_effect, label=label, color=color)
    ax.set_xlim(-60, 60)
    ax.set_xlabel("Viewing zenith angle [°]")
    ax.set_ylabel("$\Delta$T [K]")
    ax.set_title("Gap Effect")
    ax.legend()
    return


def sampling_polar_plot(dataframe, object="S3", ax=None):
    """
    This function creates a polar plot of the observation sampling density of the satellite
    :param dataframe:
    :param satellite:
    :param ax: Matplotlib Axes object
    :return:
    """
    def get_sat_angles(dataframe, object):
        if object == "Sentinel-3":
            vza = dataframe["original_S3_vza"]
            vaa = dataframe["original_S3_vaa"]
        elif object == "ECOSTRESS":
            vza = dataframe["validation_vza"]
            vaa = dataframe["validation_vaa"]
        elif object == "Sun":
            vza = dataframe["original_S3_sza"]
            vaa = dataframe["original_S3_saa"]
        else:
            raise
        return vza, vaa

    day_df = dataframe[dataframe["original_S3_sza"] < 90]
    night_df = dataframe[dataframe["original_S3_sza"] > 90]
    vza_day, vaa_day = get_sat_angles(day_df, object)
    vza_night, vaa_night = get_sat_angles(night_df, object)

    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(projection='polar')
        legend = True
    else:
        legend = False
        fig = None

    # Plot the satellite position
    sizes = {"Sentinel-3": 2, "ECOSTRESS": 0.001, "Sun": 2}
    size = sizes[object]

    ax.scatter(np.radians(vaa_day), vza_day, s=size, color='r', label="Morning")
    if object != "Sun":
        ax.scatter(np.radians(vaa_night), vza_night, s=size, color='b', label="Night")

    # North at top
    ax.set_theta_zero_location('N')
    # Clockwise rotation
    ax.set_theta_direction(-1)
    # set 0,90,180,270 ticks
    ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2])
    ax.set_yticks([15, 30, 45, 60])
    # ax.grid(axis='x', linestyle='-', linewidth=0)  # Remove grid lines for x direction

    # Set the radius limits
    ax.set_ylim(0, 70)

    # show legend and use size 3 for the scatter point
    if legend:
        markerscale = 3 / np.sqrt(size)
        ax.legend(markerscale=markerscale, scatterpoints=1, loc='upper left')
    if fig is not None:
        fig.suptitle(f"{object}", y=0.0, x=0.51)
    else:
        ax.set_title(f"{object}",y=-0.35, x=0.498)

    return ax, fig
