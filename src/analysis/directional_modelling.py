from observation_dataframe import ObservationDataframe
from src import figures
from src.dataframes import directional_correction
import numpy as np

class GeneralPolarPlot(ObservationDataframe):
    def __init__(self, dataframe):
        super().__init__(dataframe)

    def polar_plot(self, hotspot=True):
        if hotspot:
            popt, std = directional_correction.get_dir_parameters(self.dataframe, self.gain, self.offset)
            vin, rl, k = popt[0], popt[1], popt[2]
        else:
            popt, std = directional_correction.get_baseshape_parameter(self.dataframe, self.gain, self.offset)
            vin, rl, k = popt[0], 0, 1
        figures.trd_plot(vin, rl, k)

def get_gap_effect(vza, vinnikov):
    return vinnikov * (1 - np.cos(np.radians(vza)))

def get_hotspot_effect(vza, sza, raa, rl_magn, rl_width):
    def rl_kernel(vza, sza, raa, k):
        sza = np.radians(sza)
        vza = np.radians(vza)
        raa = np.radians(raa)

        f = np.sqrt((np.tan(sza) ** 2) + (np.tan(vza) ** 2) - 2 * np.tan(sza) * np.tan(vza) * np.cos(raa))
        f_n = np.tan(sza)
        return (np.exp(-k * f) - np.exp(-k * f_n)) / (1 - np.exp(-k * f_n))

    return rl_magn * rl_kernel(vza, sza, raa, rl_width)

def directional_anisotropy_index(vin, rl, k, sza):

    evaluate_vza_list = [-50, -35, -20, 20, 35, 50, sza]

    # get the temperatures for the evaluate_vza_list
    temperatures = []
    for vza in evaluate_vza_list:
        raa = np.where(vza < 0, 180, 0)
        vza = np.abs(vza)

        gap_effect = get_gap_effect(vza, vin)
        hotspot_effect = get_hotspot_effect(vza, sza, raa, rl, k)

        temperatures.append(gap_effect + hotspot_effect)

    vza = np.linspace(-55, 55, 550)
    # raa is 180 if vza is negative and 0 if vza is positive
    raa = np.where(vza < 0, 180, 0)
    vza = np.abs(vza)

    gap_effect = get_gap_effect(vza, vin)
    hotspot_effect = get_hotspot_effect(vza, sza, raa, rl, k)

    temperatures = gap_effect + hotspot_effect

    anisotropy_indices = []
    max_vza_list = [20, 35,50]
    for max_vza in max_vza_list:
        temp_within_range = temperatures[(vza >= -max_vza) & (vza <= max_vza)]
        anisotropy_index = np.max(temp_within_range) - np.min(temp_within_range)
        anisotropy_indices.append(anisotropy_index)
    return anisotropy_indices

def directional_anisotropy_list(vin, rl, k, sza):
    vza = [50, 35, 20, 20, 35, 50, sza]
    raa = [180, 180, 180, 0, 0, 0, 0]
    temperatures = []
    for v, r in zip(vza, raa):
        gap_effect = get_gap_effect(v, vin)
        hotspot_effect = get_hotspot_effect(v, sza, r, rl, k)
        temperatures.append(gap_effect + hotspot_effect)
    return temperatures