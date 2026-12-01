"""Build a self-contained offline HTML dashboard from local CSV files."""
import argparse,json
from pathlib import Path
import pandas as pd

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path('data'));p.add_argument('--out',type=Path,default=Path('.'));a=p.parse_args();t=pd.read_csv(a.data/'test.csv', encoding='utf-8');h=pd.read_csv(a.data/'train.csv', encoding='utf-8');assets=pd.read_csv(a.data/'assets.csv', encoding='utf-8');pred=pd.read_csv(a.out/'predictions.csv', encoding='utf-8'); d=t.merge(assets[['asset_id','workshop']],on='asset_id').merge(pred,on='row_id'); cols=['vibration_high_mm_s','vibration_mean_mm_s','vibration_1x_mm_s','vibration_2x_mm_s','bearing_temp_mean_c','coupling_temp_c','winding_temp_mean_c','load_pct','current_a','pressure_bar','flow_m3_h']; h=pd.concat([h,t],ignore_index=True);h=h[h.date>='2026-07-29']; records=d[['row_id','asset_id','asset_type','workshop','date','risk_7d','fault_type']].to_json(orient='records',double_precision=7); history=h[['asset_id','date']+cols].sort_values('date').to_json(orient='values',double_precision=3);template=(Path(__file__).parent/'demo_template.html').read_text(encoding='utf-8'); (a.out/'demo.html').write_text(template.replace('__RECORDS__',records).replace('__HISTORY__',history).replace('__SENSORS__',json.dumps(cols)),encoding='utf-8')
if __name__=='__main__':main()
