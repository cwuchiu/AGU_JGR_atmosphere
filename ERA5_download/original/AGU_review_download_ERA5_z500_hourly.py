"""[review] 下載 ERA5 逐時 500 hPa 位勢 (z)，1979–2024 年 6–11 月，0–50°N、經度 0–360°，0.25° (2026-12-04)
   用途：eddy GPH（Z − 緯向平均）需要繞地球一圈的緯向平均；工作站上既有的逐時資料只有 100–180°E。
   （/Dellwork10/ERA5/pressure/geopotential 為 3 小時一筆、只到 2008 年且缺 109 個 6–11 月份，不能直接用）
   資料集：reanalysis-era5-pressure-levels (DOI 10.24381/cds.bd0915c6)

   CDS 規定：每個請求最多 60000 個場；同一資料集排隊中的請求數有上限（超過會被拒絕，並要求依序下載）。
   一年 JJASON = 4392 個場，所以每個請求下載 2 年（8784 個場，cost 52704），共 23 個請求、23 個檔：
       ERA5_hourly_z500/z500_0-50N_JJASON_YYYY-YYYY.nc（約 3 GB）
   依序送出，同時最多 MAX_INFLIGHT 個請求在 CDS 上（一個處理、一個排隊，避免空檔）；
   被拒絕（排隊數已滿）不算失敗，等待後重送；已完成且完整的檔會跳過；重新啟動時會接回 CDS 上同樣的請求。
   全部完成後自動執行 verify_ERA5_z500_hourly.py。
"""
import calendar
import os
import subprocess
import sys
import time

import cdsapi
import netCDF4 as nc

DATASET = 'reanalysis-era5-pressure-levels'
OUT_DIR = '/Dellwork4/cwuchiu/AGU_review/ERA5_hourly_z500/'
os.makedirs(OUT_DIR, exist_ok=True)
MONTHS = range(6, 12)
AREA = [50, 0, 0, 359.75]
JOBS = [(y, y + 1) for y in range(1979, 2025, 2)]          # 23 組，每組 2 年
MAX_INFLIGHT = 2
MAX_FAILED = 5
POLL = 60


def log(s):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), s, flush=True)


def target(job):
    return OUT_DIR + f'z500_0-50N_JJASON_{job[0]}-{job[1]}.nc'


def n_hours(job):
    return sum(calendar.monthrange(y, m)[1] * 24 for y in job for m in MONTHS)


def request(job):
    return {"product_type": ["reanalysis"], "variable": ["geopotential"], "pressure_level": ["500"],
            "year": [str(y) for y in job], "month": [f"{m:02d}" for m in MONTHS],
            "day": [f"{d:02d}" for d in range(1, 32)],                 # 不存在的日期（如 6/31）CDS 會略過
            "time": [f"{h:02d}:00" for h in range(24)],
            "data_format": "netcdf", "download_format": "unarchived", "area": AREA}


def complete(job):
    path = target(job)
    if not os.path.exists(path):
        return False
    try:
        with nc.Dataset(path) as d:
            return (len(d.variables['valid_time']) == n_hours(job)
                    and len(d.variables['longitude']) == 1440 and len(d.variables['latitude']) == 201)
    except Exception:
        return False


def job_key(q):
    """CDS 上請求內容 → (y0, y1)；不是本腳本的請求傳回 None"""
    try:
        years = tuple(int(y) for y in q['year'])
        ok = (q.get('area') == AREA and [int(m) for m in q['month']] == list(MONTHS)
              and q.get('variable') == ['geopotential'] and q.get('pressure_level') == ['500']
              and len(q.get('time', [])) == 24 and len(years) == 2)
        return years if ok else None
    except Exception:
        return None


if __name__ == '__main__':
    client = cdsapi.Client(quiet=True, progress=False).client
    todo = [j for j in JOBS if not complete(j)]
    log(f'start: {len(JOBS) - len(todo)} of {len(JOBS)} files already complete; {len(todo)} to download, '
        f'at most {MAX_INFLIGHT} requests on CDS at a time')
    inflight, failures = {}, {}
    for st in ('successful', 'running', 'accepted'):                    # 接回 CDS 上已送出的同樣請求
        for j in client.get_jobs(limit=100, status=st).json.get('jobs', []):
            if j.get('processID') != DATASET:
                continue
            r = client.get_remote(j['jobID'])
            k = job_key(r.request)
            if k in todo and k not in inflight:
                inflight[k] = r
                log(f'{k[0]}-{k[1]}: reattached to CDS request {j["jobID"]} ({st})')
    next_submit = 0.0
    while todo:
        waiting = [j for j in todo if j not in inflight]
        while waiting and len(inflight) < MAX_INFLIGHT and time.time() >= next_submit:
            k = waiting.pop(0)
            try:
                inflight[k] = client.submit(DATASET, request(k))
                log(f'{k[0]}-{k[1]}: submitted ({inflight[k].request_id})')
            except Exception as e:
                log(f'{k[0]}-{k[1]}: submit error: {e}')
                next_submit = time.time() + 600
                break
        time.sleep(POLL)
        for k, r in list(inflight.items()):
            try:
                st = r.status
            except Exception as e:
                log(f'{k[0]}-{k[1]}: status error: {e}')
                continue
            if st == 'rejected':                                       # 排隊數已滿：不算失敗，稍後重送
                log(f'{k[0]}-{k[1]}: rejected by CDS queue limit; will resubmit later')
                del inflight[k]
                next_submit = time.time() + 600
            elif st == 'failed':
                failures[k] = failures.get(k, 0) + 1
                log(f'{k[0]}-{k[1]}: failed on CDS (#{failures[k]}): {r.json.get("metadata", {}).get("log", "")}')
                del inflight[k]
                if failures[k] >= MAX_FAILED:
                    todo.remove(k)
                    log(f'{k[0]}-{k[1]}: GIVING UP after {MAX_FAILED} failures')
            elif st == 'successful':
                t0 = time.time()
                path = target(k)
                try:
                    r.download(target=path + '.part')
                    os.replace(path + '.part', path)
                except Exception as e:
                    log(f'{k[0]}-{k[1]}: download error: {e}')
                    continue                                            # 下次輪詢再下載
                del inflight[k]
                if complete(k):
                    todo.remove(k)
                    log(f'{k[0]}-{k[1]} ok: {os.path.getsize(path) / 1e9:.2f} GB, download {time.time() - t0:.0f} s; '
                        f'{len(JOBS) - len(todo)}/{len(JOBS)} files done')
                    try:
                        r.delete()                                      # 釋放 CDS 上的結果
                    except Exception:
                        pass
                else:
                    failures[k] = failures.get(k, 0) + 1
                    log(f'{k[0]}-{k[1]}: downloaded file incomplete (#{failures[k]})')
                    if failures[k] >= MAX_FAILED:
                        todo.remove(k)
    missing = [f'{j[0]}-{j[1]}' for j in JOBS if not complete(j)]
    log(f'finished: {len(JOBS) - len(missing)} of {len(JOBS)} files complete; missing {missing}')
    if not missing:
        log('running verify_ERA5_z500_hourly.py')
        subprocess.run([sys.executable, '/Dellwork4/cwuchiu/AGU_review/verify_ERA5_z500_hourly.py'],
                       cwd='/Dellwork4/cwuchiu/AGU_review')
