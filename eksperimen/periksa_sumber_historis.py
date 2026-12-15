"""Probe the official historical UMA endpoint; preserve bytes and provenance.

This checks accessibility/returned dates, not completeness or publication timing.
It never treats unavailable dates as negative labels and never overwrites P09.
"""
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path
import requests

ROOT=Path(__file__).resolve().parents[1]

def main():
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=ROOT/'data/penelusuran_sumber_historis'/stamp
    out.mkdir(parents=True)
    url='https://www.idx.id/primary/NewsAnnouncement/GetUma'
    params=dict(indexFrom=1,pageSize=250,dateFrom='20200101',dateTo='20231231',lang='id')
    report=dict(started_utc=stamp,endpoint=url,query=params,
                scope='First-page historical coverage probe, not an exhaustive collection or proof of complete negatives')
    try:
        response=requests.get(url,params=params,headers={'User-Agent':'Mozilla/5.0'},timeout=20)
        raw=out/'response.bin';raw.write_bytes(response.content)
        report.update(url=response.url,http_status=response.status_code,bytes=len(response.content),
                      sha256=hashlib.sha256(response.content).hexdigest())
        if response.status_code==200:
            data=response.json()
            if isinstance(data,str):
                data=json.loads(data)
            records=data.get('Results',[])
            dates=sorted(str(r.get('UMADate',''))[:10] for r in records)
            report.update(result_count=data.get('ResultCount'),page_records=len(records),
                          observed_min=min(dates) if dates else None,observed_max=max(dates) if dates else None,
                          complete_history_established=False)
        else:
            report['blocker']='Official endpoint did not return an accessible JSON archive; no bypass attempted.'
    except (requests.RequestException,ValueError) as exc:
        report['blocker']=f'{type(exc).__name__}: {exc}'
    report['finished_utc']=datetime.now(timezone.utc).isoformat()
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    print('Evidence folder:',out)

if __name__=='__main__':
    main()
