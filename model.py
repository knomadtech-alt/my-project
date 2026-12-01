from pathlib import Path
import argparse,json
import numpy as np,pandas as pd,lightgbm as lgb,joblib
from sklearn.metrics import average_precision_score,f1_score
CODES=['bearing_wear','imbalance','misalignment','winding_overheat','lubrication_loss','overload','cavitation']
SENSORS=['bearing_temp_mean_c','bearing_temp_max_c','winding_temp_mean_c','winding_temp_max_c','vibration_mean_mm_s','vibration_max_mm_s','vibration_1x_mm_s','vibration_2x_mm_s','vibration_high_mm_s','current_a','load_pct','rpm','pressure_bar','flow_m3_h','ambient_temp_c','coupling_temp_c']
def baseline(x):
 s=pd.DataFrame({'bearing_wear':(x.vibration_high_mm_s-.4)/2+(x.bearing_temp_mean_c-65)/30,'imbalance':(x.vibration_1x_mm_s-.5)/2,'misalignment':(x.vibration_2x_mm_s-.4)/2+(x.coupling_temp_c-60)/30,'winding_overheat':(x.winding_temp_mean_c-75)/35,'lubrication_loss':(x.bearing_temp_mean_c-75)/25-x.vibration_mean_mm_s/3,'overload':(x.load_pct-100)/30+(x.current_a/x.nominal_current_a-1),'cavitation':(8-x.pressure_bar)/5+(.16-x.flow_m3_h)*5+x.vibration_high_mm_s/3}).fillna(-5)
 r=1/(1+np.exp(-4*(s.max(axis=1)-.8)))
 return r.to_numpy(),s.idxmax(axis=1).where(r>=.5,'healthy').to_numpy(),s

def features(raw,assets):
 x=raw.merge(assets,on=['asset_id','asset_type'],validate='many_to_one').sort_values(['asset_id','date']).reset_index(drop=True)
 x['date']=pd.to_datetime(x.date); x['age_days']=(x.date-pd.to_datetime(x.commissioning_date)).dt.days
 x['current_rel']=x.current_a/x.nominal_current_a; x['rpm_rel']=x.rpm/x.nominal_rpm
 for a,b in [('bearing','bearing_temp_mean_c'),('winding','winding_temp_mean_c'),('coupling','coupling_temp_c')]: x[a+'_adj']=x[b]-x.ambient_temp_c
 for k in ['vibration_1x_mm_s','vibration_2x_mm_s','vibration_high_mm_s']: x[k+'_ratio']=x[k]/(x.vibration_mean_mm_s+.1)
 for k in SENSORS: x[k+'_missing']=x[k].isna().astype('int8')
 for k in ['motor','pump','fan','gearbox']: x['type_'+k]=(x.asset_type==k).astype('int8')
 r,_,s=baseline(x)
 for c in s: x['rule_'+c]=s[c]
 x['rule_risk']=r
 g=x.groupby('asset_id',sort=False); reset=(g.days_since_repair.diff()<0)|(g.date.diff().dt.days!=1)
 segment=reset.groupby(x.asset_id).cumsum(); group=[x.asset_id,segment]; out={}
 keys=['bearing_temp_mean_c','winding_temp_mean_c','vibration_mean_mm_s','vibration_1x_mm_s','vibration_2x_mm_s','vibration_high_mm_s','current_rel','load_pct','pressure_bar','flow_m3_h','coupling_temp_c','bearing_adj','winding_adj','coupling_adj']+['rule_'+c for c in CODES]+['rule_risk']
 for k in keys:
  v=x[k]; gg=v.groupby(group,sort=False)
  for w in (3,7,14):
   rr=gg.rolling(w,min_periods=2); mean=rr.mean().reset_index(level=[0,1],drop=True).reindex(x.index)
   out[f'{k}_mean{w}']=mean; out[f'{k}_delta{w}']=v-gg.shift(w)
   if w==7: out[f'{k}_std{w}']=rr.std().reset_index(level=[0,1],drop=True).reindex(x.index)
  history=v.groupby(x.asset_id,sort=False).shift(7)
  norm=history.groupby(x.asset_id,sort=False).rolling(35,min_periods=5).median().reset_index(level=0,drop=True).reindex(x.index)
  out[k+'_dev']=v-norm; out[k+'_dev3']=out[k+'_mean3']-norm
 x=pd.concat([x,pd.DataFrame(out,index=x.index)],axis=1)
 cols=[c for c in x.columns if c not in ['row_id','asset_id','asset_type','date','workshop','commissioning_date','fault_7d']]
 X=x[cols].astype('float32').replace([np.inf,-np.inf],np.nan)
 return x,X

def fit(X,y):
 params=dict(n_estimators=180,learning_rate=.06,num_leaves=15,min_child_samples=25,subsample=.85,subsample_freq=1,colsample_bytree=.7,reg_lambda=2,n_jobs=4,random_state=42,verbosity=-1,max_bin=63)
 risk=lgb.LGBMClassifier(**params); risk.fit(X,y.ne('healthy').astype(int))
 multi=lgb.LGBMClassifier(**{**params,'n_estimators':150,'min_child_samples':8,'num_leaves':12}); multi.fit(X[y.ne('healthy')],y[y.ne('healthy')])
 return risk,multi

def infer(models,X,types):
 risk,multi=models; p=risk.predict_proba(X)[:,1]; q=multi.predict_proba(X); classes=multi.classes_
 for j,c in enumerate(classes):
  if c=='cavitation': q[types.to_numpy()!='pump',j]=0
  if c=='winding_overheat': q[types.to_numpy()=='gearbox',j]=0
 return p,classes[q.argmax(axis=1)]

def metrics(y,p,f):
 m=y.ne('healthy');return {'AP':float(average_precision_score(m,p)),'macro_F1':float(f1_score(y[m],f[m.to_numpy()],labels=CODES,average='macro',zero_division=0))}

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,default=Path('data'));parser.add_argument('--out',type=Path,default=Path('.'));args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 train=pd.read_csv(args.data/'train.csv', encoding='utf-8'); assets=pd.read_csv(args.data/'assets.csv', encoding='utf-8'); test=pd.read_csv(args.data/'test.csv', encoding='utf-8')
 x,X=features(train,assets); y=x.fault_7d; dates=sorted(x.date.unique()); report={}
 for name,start,end in [('last50',200,250),('previous50',150,200),('new_assets_last50',200,250)]:
  tr=x.date<dates[start-7]; va=(x.date>=dates[start])&(x.date<=dates[end-1]);
  if name.startswith('new'):
   ids=sorted(x.asset_id.unique()); held=set(np.random.default_rng(42).choice(ids,48,replace=False)); tr &= ~x.asset_id.isin(held); va &= x.asset_id.isin(held)
  print(name, 'train',tr.sum(),'valid',va.sum(),flush=True)
  model=fit(X[tr],y[tr]); p,f=infer(model,X[va],x.asset_type[va]); b,bf,_=baseline(x[va]); report[name]={'baseline':metrics(y[va],b,bf),'model':metrics(y[va],p,f),'positive_rows':int(y[va].ne('healthy').sum())}; print(report[name],flush=True)
  (args.out/'metrics.json').write_text(json.dumps(report,indent=2), encoding='utf-8')
 model=fit(X,y); joblib.dump({'models':model,'columns':list(X.columns)},args.out/'model.joblib',compress=3)
 both=pd.concat([train.drop(columns='fault_7d'),test],ignore_index=True); z,Z=features(both,assets); mask=z.row_id.isin(test.row_id); p,f=infer(model,Z.loc[mask,X.columns],z.asset_type[mask]); pred=pd.DataFrame({'row_id':z.loc[mask,'row_id'],'risk_7d':p,'fault_type':f}); pred=test[['row_id']].merge(pred,on='row_id',validate='one_to_one'); pred.to_csv(args.out/'predictions.csv',index=False, encoding='utf-8')
 print('Saved',len(pred),flush=True)
if __name__=='__main__':main()
