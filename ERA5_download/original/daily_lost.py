import cdsapi
import numpy as np

date = np.loadtxt('/Dellwork9/cwuchiu/broken_file.txt',dtype=str)
for number in range(date.shape[0]):
    save = date[number]
    i,j,k = save[0:4],save[5:7],save[8:10]
    
    try:
        dataset = "reanalysis-era5-pressure-levels"
        request = {
            "product_type": ["reanalysis"],
            "variable": [
                "geopotential",
                "specific_humidity",
                "temperature",
                "u_component_of_wind",
                "v_component_of_wind"
            ],
            "year": [i],
            "month": [j],
            "day": [k],
            "time": [
                "00:00", "01:00", "02:00",
                "03:00", "04:00", "05:00",
                "06:00", "07:00", "08:00",
                "09:00", "10:00", "11:00",
                "12:00", "13:00", "14:00",
                "15:00", "16:00", "17:00",
                "18:00", "19:00", "20:00",
                "21:00", "22:00", "23:00"
            ],
            "pressure_level": [
                "500", "550", "600",
                "650", "700", "750",
                "775", "800", "825",
                "850", "875", "900",
                "925", "950", "975",
                "1000"
            ],
            "data_format": "netcdf",
            "download_format": "unarchived",
            "area": [50, 100, 0, 180]
        }
        
        client = cdsapi.Client()
        client.retrieve(dataset, request).download(target='Hourly_'+i+'_'+j+'_'+k+'.nc')
    
    except:
        pass
