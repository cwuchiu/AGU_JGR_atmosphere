import cdsapi

for i in range(2025,2026):
    for j in range(7,12):
        for k in range(1,32):
            if j<10:
                jj = "0"+str(j)
            else:
                jj = str(j)
            if k<10:
                kk = "0"+str(k)
            else:
                kk = str(k)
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
                    "year": [str(i)],
                    "month": [jj],
                    "day": [kk],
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
                client.retrieve(dataset, request).download(target='Hourly_'+str(i)+'_'+jj+'_'+kk+'.nc')

            except:
                pass
