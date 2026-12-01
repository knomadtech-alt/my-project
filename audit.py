"""Independent checks: future invariance, cold-start equipment, held-out workshop."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd,joblib
from model import features,fit,infer,metrics,baseline

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path('data'));p.add_argument('--out',type=Path,default=Path('.'));a=p.parse_args();d=a.data
 train=pd.read_csv(d/'train.csv', encoding='utf-8');test=pd.read_csv(d/'test.csv', encoding='utf-8');assets=pd.read_csv(d/'assets.csv', encoding='utf-8');x,X=features(train,assets); dates=sorted(x.date.unique());start=dates[200];cut=dates[193];y=x.fault_7d
 ids=sorted(x.asset_id.unique());held=set(np.random.default_rng(42).choice(ids,48,replace=False)); workshop=sorted(assets.workshop.unique())[0];report={}
 for name,train_mask,raw in [('cold_start_48_assets',(x.date<cut)&~x.asset_id.isin(held),train[(train.asset_id.isin(held))&(pd.to_datetime(train.date)>=start)]),('heldout_workshop',(x.date<cut)&(x.workshop!=workshop),train[(train.asset_id.isin(assets.loc[assets.workshop==workshop,'asset_id']))&(pd.to_datetime(train.date)>=start)])]:
  z,Z=features(raw,assets); model=fit(X[train_mask],y[train_mask]);p,f=infer(model,Z[X.columns],z.asset_type);b,bf,_=baseline(z);report[name]={'baseline':metrics(z.fault_7d,b,bf),'model':metrics(z.fault_7d,p,f),'positive_rows':int(z.fault_7d.ne('healthy').sum()),'rows':len(z)};print(name,report[name],flush=True)
 # Recompute every feature on a prefix independently. No future rows should change anything.
 raw=pd.concat([train.drop(columns='fault_7d'),test],ignore_index=True);sample=raw[raw.asset_id.isin(sorted(raw.asset_id.unique())[:12])];end='2026-09-20';f,F=features(sample,assets);g,G=features(sample[sample.date<=end],assets);F=F.loc[f.date<=pd.Timestamp(end)].reset_index(drop=True);pd.testing.assert_frame_equal(F,G.reset_index(drop=True),check_exact=True); assert not {'asset_id','row_id','date','fault_7d'}.intersection(X.columns);report['causal_prefix_check']='PASS';print('causal prefix check PASS',flush=True)
 (a.out/'audit.json').write_text(json.dumps(report,indent=2), encoding='utf-8')
 # Native TreeSHAP contributions on raw log-odds, local only.
 bundle=joblib.load(a.out/'model.joblib');z,Z=features(raw,assets);m=z.row_id.isin(test.row_id);v=bundle['models'][0].booster_.predict(Z.loc[m,bundle['columns']],pred_contrib=True); vv=v[:,:-1];idx=np.argsort(-np.abs(vv),axis=1)[:,:3]; names=np.array(bundle['columns']);rows={'row_id':z.loc[m,'row_id'].to_numpy()}
 for j in range(3):rows[f'feature_{j+1}']=names[idx[:,j]];rows[f'contribution_{j+1}']=vv[np.arange(len(vv)),idx[:,j]]
 pd.DataFrame(rows).to_csv(a.out/'explanations.csv',index=False, encoding='utf-8');print('Saved TreeSHAP',flush=True)
if __name__=='__main__':main()
