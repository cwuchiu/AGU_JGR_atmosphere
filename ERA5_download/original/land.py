import cdsapi

dataset = "reanalysis-era5-single-levels"
request = {
    "product_type": ["reanalysis"],
    "variable": ["land_sea_mask"],
    "year": ["2010"],
    "month": ["06"],
    "day": ["01"],
    "time": ["00:00"],
    "data_format": "netcdf",
    "download_format": "unarchived",
    "area": [50, 100, 0, 180]
}

client = cdsapi.Client()
client.retrieve(dataset, request).download()

