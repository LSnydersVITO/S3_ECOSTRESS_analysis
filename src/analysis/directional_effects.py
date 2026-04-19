from observation_dataframe import ObservationDataframe
from src import figures
from matplotlib import pyplot as plt

class DirectionalFigures(ObservationDataframe):
    """
    A class to represent the figures of an observation dataframe.
    """
    def __init__(self, dataframe):
        super().__init__(dataframe)

    def vza_effects(self):
        figures.directional_effects(self.dataframe, self.offset, self.gain, add_trendlines=True, as_density_plot=True)

    def hotspot_effects(self, combine_images=False):
        if not combine_images:
            figures.plot_satellite_earth_sun_angle(self.dataframe, self.gain, self.offset, add_trendlines=True, satellite='S3' ,as_density_plot=True)
            figures.plot_satellite_earth_sun_angle(self.dataframe, self.gain, self.offset, add_trendlines=True, satellite="ECOSTRESS",as_density_plot=True)

        else:
            fig, (ax2, ax4) = plt.subplots(2, 1, figsize=(7.48, 5.61*1.05))
            figures.plot_satellite_earth_sun_angle(self.dataframe, self.gain, self.offset,
                                                                add_trendlines=True, satellite='S3', ax=ax2, histogram=False, as_density_plot=True)
            figures.plot_satellite_earth_sun_angle(self.dataframe, self.gain, self.offset,
                                                                add_trendlines=True, satellite="ECOSTRESS", ax=ax4, histogram =False, as_density_plot=True)
            fig.legend(loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=3,
                       handles=ax2.get_legend_handles_labels()[0][:3],
                       labels=ax2.get_legend_handles_labels()[1][:3])
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/hotspot_effects_low_res', dpi=300)
            plt.savefig('/data/tir_vol1/louis/Sen_ET/paper results/hotspot_effects_high_res', dpi=600)


