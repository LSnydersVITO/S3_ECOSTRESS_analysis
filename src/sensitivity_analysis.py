import numpy as np
import matplotlib.pyplot as plt

from src.figures import trd_model_2dplot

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
    zenith = np.linspace(-70, 70, 900)

    # raa is 180 for negative zenith and 0 for positive zenith
    raa = np.where(zenith < 0, 180, 0)
    fig = plt.figure(figsize=(3.74, 3.74))
    i = 0
    colors = plt.cm.jet(np.linspace(0, 1, len(trd_coefficients)))

    for trd, label in zip(trd_coefficients, labels):
        vin, rl, k = trd
        dir_effects = gap_effect(abs(zenith), vin) + hotspot_effect(abs(zenith), sza, raa, rl, k)
        plt.plot(zenith, dir_effects, label=label, color=colors[i])
        i+=1

    plt.hlines(y=0, xmin= -80, xmax = 80, color='k', linestyle='--', linewidth=1)
    plt.xticks(np.arange(-80, 81, 20))
    plt.xlim(-60, 60)
    plt.legend(loc='lower right', ncol=2)
    plt.ylim(-2.4,0.8)

    # theta
    plt.xlabel(r"$\mathregular{\theta}$ [°]")
    plt.ylabel(r"$\mathregular{LST(\theta) - LST(0°)}$ [K]")
    plt.tight_layout()
    return plt


n_models = 5
# generate list of hotspot width values
# hotspot_widths = 10 ** np.linspace(-12, 1, n_models)
hotspot_widths = np.array([1e-12,1e-6, 1e-3, 1e-1,0.5, 1, 3, 5, 10])
n_models = len(hotspot_widths)
hotspot_magnitude = 1.26 * np.ones(n_models)
gap_magnitude = -1.34 * np.ones(n_models)

trd_coefficients = list(zip(gap_magnitude, hotspot_magnitude, hotspot_widths))
# labels = [f"k={int(width) if width >= 1 else width}" for width in hotspot_widths]
# labels = [f"k={int(width) if width >= 1 else (f'0.{str(width)[2:]}' if 0.1 <= width < 1 else f'10^{int(np.log10(width))}')}" for width in hotspot_widths]
labels = [f"k={int(width)}" if width >= 1 else (f"k=0.{str(width)[2:]}" if 0.1 <= width < 1 else f"k=$10^{{{int(np.log10(width))}}}$") for width in hotspot_widths]

plot = trd_model_2dplot(trd_coefficients, labels)
# plt.savefig("/data/tir_vol1/louis/Sen_ET/paper results/sensitivity_analysis_hotspot", dpi=300)

plt.show()

