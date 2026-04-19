from pickletools import read_long1

import numpy as np
import matplotlib.pyplot as plt
plt.style.use("/home/louis_snyders/Private/PycharmProjects/aries_data_analysis/scienctific_paper.mplstyle")

from statsmodels.sandbox.distributions.gof_new import ks_2samp


def trd_model_2dplot(vin_rl_coef, lsf_rl_coef):
    """
    This function creates a 2D plot of the TRD model
    :param trd_coefficients: list of tuples representing the coefficients of the vinnikov -RL model
    e.g. [(vin1, rl1, k1), (vin2, rl2, k2), ...]
    :param labels: labels of the subplots
    e.g. ["subset1", "subset2", ...]
    :return:
    """
    def vin_effect(vza,vinnikov):
        return vinnikov * (1 - np.cos(np.radians(vza)))

    def lsf_effect(vza, lsf):
        vza = np.radians(vza)
        kernel =   (
                (1 + 2 * np.cos(vza))  /   (np.sqrt(0.96) + 1.92 * np.cos(vza))
              - 1/4 * np.cos(vza) / (1 + 2 * np.cos(vza))
              + 0.15 * (1 - np.exp( - 0.75 / np.cos(vza)))
              - 1.0304)
        return lsf * kernel

    def hotspot_effect(vza, sza, raa, rl_magn, rl_width):
        def rl_kernel(vza, sza, raa, k):
            sza = np.radians(sza)
            vza = np.radians(vza)
            raa = np.radians(raa)

            f = np.sqrt((np.tan(sza) ** 2) + (np.tan(vza) ** 2) - 2 * np.tan(sza) * np.tan(vza) * np.cos(raa))
            f_n = np.tan(sza)
            return (np.exp(-k * f) - np.exp(-k * f_n)) / (1 - np.exp(-k * f_n))

        return rl_magn * rl_kernel(vza, sza, raa, rl_width)

    sza = 55
    # Change Permanent Water Bodies in  labels to Water Bodies
    zenith = np.linspace(-70, 70, 900)
    # invert labels and trd_coefficients

    # raa is 180 for negative zenith and 0 for positive zenith
    raa = np.where(zenith < 0, 180, 0)
    fig = plt.figure(figsize=(3.74, 2.75))

    vin_1 = vin_rl_coef[0]
    rl_1 = vin_rl_coef[1]
    k_1 = vin_rl_coef[2]

    lsf_2 = lsf_rl_coef[0]
    rl_2 = lsf_rl_coef[1]
    k_2 = lsf_rl_coef[2]

    vin_rl_effects = vin_effect(zenith, vin_1) + hotspot_effect(abs(zenith), sza, raa, rl_1, k_1)
    lsf_effects = lsf_effect(zenith, lsf_2) + hotspot_effect(abs(zenith), sza, raa, rl_2, k_2)
    plt.plot(zenith, vin_rl_effects, label="Vinnikov-RL")
    plt.plot(zenith, lsf_effects, label="LSF-RL (Michel et al., 2023)")



    plt.hlines(y=0, xmin= -80, xmax = 80, color='k', linestyle='--', linewidth=1)
    plt.xticks(np.arange(-80, 81, 20))
    plt.xlim(-60, 60)
    plt.legend(loc='lower center', ncol=1)
    plt.ylim(-6.3,3.5)

    # theta
    plt.xlabel(r"$\mathregular{\theta}$ [°]")
    plt.ylabel(r"$\mathregular{LST(\theta) - LST(0°)}$ [K]")
    plt.tight_layout()
    plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/comparison_michel_lowres', dpi=300)
    plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/comparison_michel_highres', dpi=600)

    return plt


average_T = 290
j_michel_coefficients_rel = (-0.047, 0.0058, 9.7*10**-7)  # (vin, rl, k)
j_michel_coefficients = (average_T * j_michel_coefficients_rel[0],
                         average_T * j_michel_coefficients_rel[1],
                        j_michel_coefficients_rel[2])
vin_rl_coefficients = (-1.34, 1.26, 2.97*10**-9)


trd_model_2dplot(vin_rl_coefficients, j_michel_coefficients)
plt.show()
# (vin, rl, k)