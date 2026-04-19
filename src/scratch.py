import os
import json
import pandas as pd
from src import figures
from matplotlib import pyplot as plt
from analysis.QA import show_ecostress_line_pattern_in_distribution, show_lst_difference_distribution, z_score_screening
plt.style.use("/home/louis_snyders/Private/PycharmProjects/aries_data_analysis/scienctific_paper.mplstyle")


fig, ax = plt.subplots()
ax.plot([1, 2, 3, 4], [1, 4, 2, 3])
ax.set_title('SIMPLE PLOT- simple plot')
fig.savefig('/data/tir_vol1/louis/Sen_ET/paper results/simple_plot')
plt.show()

def cloud_removal_v001(df):
    #  if the cloud mask value "validation_CloudMask" is 1,3,33 or 35 the pixel is cloud free and should be kept
    df = df[
        (df["validation_CloudMask"] == 1) | (df["validation_CloudMask"] == 3) | (df["validation_CloudMask"] == 33) | (
                    df["validation_CloudMask"] == 35)]
    df = df.drop(columns=["validation_CloudMask"])
    return df

#
# script_dir = os.path.dirname(os.path.abspath(__file__))
# config_path = os.path.join(script_dir, '..', "config.json")
# with open(config_path, "r") as config_file:
#     config = json.load(config_file)
#
# dataframe = pd.read_pickle(config.get("pickle_file"))
# print(len(dataframe))
# dataframe = cloud_removal_v001(dataframe)
# print(len(dataframe))
# dataframe = dataframe.sample(frac=0.1, random_state=1)
#
# pd.DataFrame.to_pickle(dataframe, "/vitodata/aries/validation_data/flanders_earthdata/Ecostress/large_sample.pkl")
#
# print('test')

def create_trd():
    figures.trd_plot(-4.57, 8.4,7.7)

script_dir = os.path.dirname(os.path.abspath(__file__))
config_path = os.path.join(script_dir, '..', "config.json")
with open(config_path, "r") as config_file:
    config = json.load(config_file)
df= pd.read_pickle(config.get("pickle_file"))
# new_df = z_score_screening(df, z_score=2)
# show_ecostress_line_pattern_in_distribution(df)
print('finished')