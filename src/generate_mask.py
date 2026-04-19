from osgeo import gdal
import os
os.environ['PROJ_LIB'] = "/home/louis_snyders/.conda/envs/earth_access_aries/share/proj"

def generate_qc_mask(in_tiff, out_tiff):
    # read infile
    ds = gdal.Open(in_tiff)
    layer = ds.GetRasterBand(3).ReadAsArray()

    # extract layer
    best_quality_mask = (layer.astype(int) & 0b11) == 0b00

    driver = gdal.GetDriverByName('GTiff')
    out_ds = driver.Create(out_tiff, ds.RasterXSize, ds.RasterYSize, 1, gdal.GDT_Byte)
    out_ds.SetProjection(ds.GetProjection())
    out_ds.SetGeoTransform(ds.GetGeoTransform())
    out_ds.GetRasterBand(1).WriteArray(best_quality_mask)
    out_ds.FlushCache()

    return

in_tiff = "/data/tir_vol1/louis/Sen_ET/flanders_earthdata_2019_2024/Ecostress/31UFS/LST/20220614T101137/20220614T101137.tif"
out_tiff = "/data/tir_vol1/louis/Sen_ET/QC_20220614T101137.tif"

generate_qc_mask(in_tiff, out_tiff)