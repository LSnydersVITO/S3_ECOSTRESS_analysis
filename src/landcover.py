def classes_dictionary():
    classes = {"Tree Cover": 10,
               "Schrubland": 20,
               "Grassland": 30,
               "Cropland": 40,
               "Built-up": 50,
               "Bare/Sparse Vegetation": 60,
               "Snow and Ice": 70,
               "Permanent Water Bodies": 80,
               "Herbaceous Wetland": 90}
    return classes


def inverse_classes_dictionary():
    classes = classes_dictionary()
    inverse_classes = {v: k for k, v in classes.items()}
    return inverse_classes