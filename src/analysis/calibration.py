from dataframes.cross_calibration import apply_cross_calibration
from observation_dataframe import ObservationDataframe
from src import figures
import matplotlib.pyplot as plt

class CalibrationFigure(ObservationDataframe):
    """
    A class to represent the figures of an observation dataframe.
    """
    def __init__(self, dataframe):
        super().__init__(dataframe)

    def get_figure(self):
        figures.satellite_comparison(self.dataframe, density_plot=True, use_gain_offset=True)

    def boxplot_timeseries(self):
        self.dataframe = apply_cross_calibration(self.dataframe, gain=self.gain, offset=self.offset)
        groups = self.dataframe.groupby("S3_time")
        errors_by_year ={}
        dates_by_year = {}
        for name, group in groups:
            year = name[0:4]
            if year not in errors_by_year:
                errors_by_year[year] = [list(group["S3 cross-calibrated"] - group["validation_LST"])]
                dates_by_year[year] = [name[4:8]]
            else:
                errors_by_year[year].append(list(group["S3 cross-calibrated"] - group["validation_LST"]))
                dates_by_year[year].append(name[4:8])

        # for each year, create a subplot with the boxplot timeseries and place the years in two columns
        fig, ax = plt.subplots(len(errors_by_year) // 2 + 1, 2, figsize=(10, 10))

        for i, (year, errors) in enumerate(errors_by_year.items()):
            row = i // 2
            col = i % 2
            ax[row, col].boxplot(errors, labels=dates_by_year[year], showfliers=False)
            ax[row, col].set_title(f"Boxplot of errors for {year}")
            ax[row, col].set_ylabel("Error in K")
            # ax[row, col].set_xlabel("Day of year")
            ax[row, col].axhline(0, color="k", linestyle="--")
        plt.tight_layout()