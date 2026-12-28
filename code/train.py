import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys,json,hashlib,warnings,time,argparse,platform
from pathlib import Path
import numpy as np,pandas as pd,joblib,sklearn,scipy,xgboost
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold,GridSearchCV,RandomizedSearchCV
from sklearn.metrics import roc_auc_score,average_precision_score,precision_recall_curve,auc,brier_score_loss,log_loss,confusion_matrix
from sklearn.exceptions import ConvergenceWarning
from xgboost import XGBClassifier
from model_components import FatFeatures,BRANCHES
SEED=20260913
OUT=Path(__file__).resolve().parents[1];RES=OUT/'results';MOD=OUT/'models'
RES.mkdir(exist_ok=True);MOD.mkdir(exist_ok=True)
def save(obj,name):
 (RES/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)))
def plausible(s,l,h):return s.where(s.between(l,h))
def cohort(root,suffix,tag):
 names=['DEMO','BMX','BPX','DXX','DXXAG','GLU','TRIGLY','HDL','DIQ','BPQ','FASTQX']
 files={n:next(root.rglob(n+'_'+suffix+'.XPT')) for n in names}
 d=None;hashes={}
 for n,p in files.items():
  f=pd.read_sas(p,format='xport');assert not f.SEQN.duplicated().any()
  # pandas already decodes SAS missing values; preserve valid zero values.
  f=f.replace([np.inf,-np.inf],np.nan)
  if d is None:d=f
  else:d=d.merge(f,on='SEQN',how='left',validate='one_to_one',suffixes=('','_'+n))
  hashes[n]={'file':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
 a=pd.DataFrame({'SEQN':d.SEQN.astype(int),'age_years':d.RIDAGEYR,'female':d.RIAGENDR.map({1:0,2:1}),'race_ethnicity':d.RIDRETH3})
 for dst,src,lo,hi,div in [('bmi','BMXBMI',10,100,1),('waist_cm','BMXWAIST',40,250,1),('height_cm','BMXHT',100,250,1),('body_fat_percent','DXDTOPF',1,75,1),('vat_mass_g','DXXVFATM',1,5000,1),('trunk_fat_kg','DXXTRFAT',.1,120,1000),('total_fat_kg','DXDTOFAT',1,200,1000),('glucose','LBXGLU',20,1000,1),('tg','LBXTR',10,3000,1),('hdl','LBDHDD',5,250,1)]:a[dst]=plausible(d[src]/div,lo,hi)
 for kind,lo,hi in [('SY',60,260),('DI',0,160)]:
  cols=[f'BPX{kind}{i}' for i in range(1,5)];v=d[cols].apply(lambda s:plausible(s,lo,hi));a['sbp' if kind=='SY' else 'dbp']=v.iloc[:,1:].mean(axis=1).fillna(v.mean(axis=1))
 # Questionnaire skips follow archived rule: only explicit yes counts as treated/diagnosed.
 a['bp_component']=((a.sbp>=130)|(a.dbp>=85)|d.BPQ050A.eq(1)).astype(int)
 a['glucose_component']=((a.glucose>=100)|d.DIQ010.eq(1)|d.DIQ050.eq(1)|d.DIQ070.eq(1)).astype(int)
 a['tg_component']=(a.tg>=150).astype(int)
 a['hdl_component']=(a.hdl<np.where(a.female.eq(0),40,50)).astype(int)
 a['y']=(a[['bp_component','glucose_component','tg_component','hdl_component']].sum(axis=1)>=2).astype(int)
 a['fasting_weight']=d.WTSAF2YR;a['survey_psu']=d.SDMVPSU;a['survey_stratum']=d.SDMVSTRA
 hours=plausible(d.PHAFSTHR,0,48)+plausible(d.PHAFSTMN,0,59).fillna(0)/60
 masks=[('raw',pd.Series(True,index=d.index)),('age_40_59',a.age_years.between(40,59)),('not_known_pregnant',~d.RIDEXPRG.eq(1)),('valid_anthropometry',a[['female','bmi','waist_cm','height_cm']].notna().all(axis=1)),('complete_valid_DXA',d.DXAEXSTS.eq(1)&d.DXXAGST.eq(1)&a[['body_fat_percent','vat_mass_g','trunk_fat_kg','total_fat_kg']].notna().all(axis=1)&(a.trunk_fat_kg<=a.total_fat_kg)),('complete_outcome_labs',a[['sbp','dbp','glucose','tg','hdl']].notna().all(axis=1)),('positive_fasting_weight',a.fasting_weight.gt(0)),('fasting_8_24h',hours.between(8,24))]
 keep=pd.Series(True,index=d.index);flow=[]
 for name,m in masks:keep&=m;flow.append({'cohort':tag,'step':name,'n':int(keep.sum())})
 a=a.loc[keep].reset_index(drop=True);a.to_csv(RES/f'{tag}_cohort.csv',index=False)
 pd.DataFrame(flow).to_csv(RES/f'{tag}_flow.csv',index=False)
 save(hashes,f'{tag}_source_hashes.json')
 save({'n':len(a),'positive':int(a.y.sum()),'negative':int((1-a.y).sum()),'questionnaire_rule':'Only explicit yes is positive; archived operational rule, not adjudicated diagnosis','pregnancy_rule':'Exclude RIDEXPRG=1; no UCPREG supplied','diastolic_zero':'Valid zero preserved','fasting':'8<=hours+minutes/60<=24'},f'{tag}_audit.json')
 return a

def search(branch,learner,seed):
 if learner=='LR':
  clf=LogisticRegression(solver='lbfgs',max_iter=10000,random_state=seed);grid={'model__C':[.01,.1,1,10,100]}
 elif learner=='EN':
  clf=LogisticRegression(solver='saga',l1_ratio=.5,max_iter=15000,random_state=seed);grid={'model__C':[.01,.1,1,10,100],'model__l1_ratio':[.1,.5,.9]}
 else:
  clf=XGBClassifier(objective='binary:logistic',eval_metric='logloss',tree_method='hist',n_jobs=1,random_state=seed)
  grid={'model__max_depth':[2,3],'model__learning_rate':[.03,.08],'model__n_estimators':[100,250],'model__subsample':[.75,1.],'model__colsample_bytree':[.75,1.],'model__reg_alpha':[0,.1],'model__reg_lambda':[1,5],'model__min_child_weight':[3,10]}
 pipe=Pipeline([('features',FatFeatures(branch)),('scale',StandardScaler()),('model',clf)])
 kw=dict(estimator=pipe,scoring='roc_auc',cv=StratifiedKFold(4,shuffle=True,random_state=seed),n_jobs=4,refit=True,error_score='raise')
 return RandomizedSearchCV(param_distributions=grid,n_iter=8,random_state=SEED,**kw) if learner=='XGB' else GridSearchCV(param_grid=grid,**kw)

def metrics(y,p):
 pr,re,_=precision_recall_curve(y,p);tn,fp,fn,tp=confusion_matrix(y,p>=.5,labels=[0,1]).ravel()
 z=np.log(np.clip(p,1e-6,1-1e-6)/np.clip(1-p,1e-6,1-1e-6)).reshape(-1,1)
 c=LogisticRegression(C=np.inf,solver='lbfgs',max_iter=1000).fit(z,y)
 return dict(auc=roc_auc_score(y,p),ap=average_precision_score(y,p),pr_auc=auc(re,pr),brier=brier_score_loss(y,p),log_loss=log_loss(y,p),calibration_intercept=c.intercept_[0],calibration_slope=c.coef_[0,0],accuracy=(tp+tn)/len(y),sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--raw-root',type=Path,required=True);args=ap.parse_args()
 spec={'train':'2015-2016','test':'2017-2018','seed':SEED,'age':[40,59],'target':'At least 2 of elevated BP, elevated glucose, elevated triglycerides, low HDL; archive operational definition','branches':BRANCHES,'learners':['LR','EN','XGB'],'outer_folds':5,'inner_folds':4,'selection':'highest pooled nested OOF ROC-AUC; primary incremental inference within LR','bootstrap':2000,'test_usage':'Only after all OOF analyses and final training fits; no test-based selection/recalibration','F4':'F0 is the non-DXA simplified model; body fat percent and VAT require DXA here','scope':'New exploratory fat-only cohort. No grip/lean mass requirements. Unweighted prediction; not national prevalence inference','not_executed':'Literature-derived VAT threshold (not frozen in supplied archive); secondary MetS (waist part of target); ethnicity interactions'}
 save(spec,'frozen_analysis_spec.json')
 train=cohort(args.raw_root,'I','train');print('TRAIN',len(train),int(train.y.sum()),flush=True)
 y=train.y.to_numpy();outer=list(StratifiedKFold(5,shuffle=True,random_state=SEED).split(train,y));folds=np.zeros(len(y),int)
 for i,(_,v) in enumerate(outer):folds[v]=i+1
 oof=pd.DataFrame({'SEQN':train.SEQN,'y':y,'outer_fold':folds});rows=[];params=[];coefs=[];warnlog=[]
 for b in BRANCHES:
  for l in ['LR','EN','XGB']:
   key=b+'__'+l;p=np.zeros(len(y));t=time.time()
   for i,(tr,va) in enumerate(outer):
    s=search(b,l,SEED+i)
    with warnings.catch_warnings(record=True) as ws:
     warnings.simplefilter('always',ConvergenceWarning);s.fit(train.iloc[tr],y[tr])
    warnlog.extend([{'model':key,'fold':i+1,'warning':str(w.message)} for w in ws if issubclass(w.category,ConvergenceWarning)])
    p[va]=s.predict_proba(train.iloc[va])[:,1]
    params.append({'model':key,'fold':i+1,'best_params':s.best_params_,'inner_auc':s.best_score_})
    if l!='XGB':
     for name,c in zip(s.best_estimator_.named_steps['features'].get_feature_names_out(),s.best_estimator_.named_steps['model'].coef_[0]):coefs.append({'model':key,'fold':i+1,'feature':name,'standardized_coefficient':c})
   oof[key]=p;rows.append({'dataset':'nested_oof','model':key,**metrics(y,p)})
   oof.to_csv(RES/'oof_predictions.csv',index=False);pd.DataFrame(rows).to_csv(RES/'oof_metrics.csv',index=False)
   save(params,'outer_fold_parameters.json');save(warnlog,'convergence_warnings.json')
   print(key,'OOF_AUC',round(rows[-1]['auc'],5),'seconds',round(time.time()-t,1),flush=True)
 winner=max(rows,key=lambda r:r['auc'])['model'];save({'selected_model':winner,'criterion':'max pooled nested OOF AUC; selection estimate optimistic across candidates'},'selected_model.json')
 pd.DataFrame(coefs).to_csv(RES/'fold_coefficients.csv',index=False)
 final=[]
 for b in BRANCHES:
  for l in ['LR','EN','XGB']:
   key=b+'__'+l;s=search(b,l,SEED+100)
   with warnings.catch_warnings(record=True) as ws:
    warnings.simplefilter('always',ConvergenceWarning);s.fit(train,y)
   warnlog.extend([{'model':key,'fold':'full_train','warning':str(w.message)} for w in ws if issubclass(w.category,ConvergenceWarning)])
   joblib.dump(s.best_estimator_,MOD/(key+'.joblib'));final.append({'model':key,'best_params':s.best_params_,'inner_auc':s.best_score_,'model_sha256':hashlib.sha256((MOD/(key+'.joblib')).read_bytes()).hexdigest()})
 save(final,'frozen_final_models.json');save(warnlog,'convergence_warnings.json');print('ALL MODELS FROZEN; opening temporal test',flush=True)
 test=cohort(args.raw_root,'J','test');assert set(train.SEQN).isdisjoint(test.SEQN)
 pred=pd.DataFrame({'SEQN':test.SEQN,'y':test.y});rows=[]
 for entry in final:
  key=entry['model'];model=joblib.load(MOD/(key+'.joblib'));p=model.predict_proba(test)[:,1];pred[key]=p;rows.append({'dataset':'temporal_test','model':key,**metrics(test.y,p)})
 pred.to_csv(RES/'test_predictions.csv',index=False);pd.DataFrame(rows).to_csv(RES/'test_metrics.csv',index=False)
 save({'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'xgboost':xgboost.__version__,'joblib':joblib.__version__},'environment.json')
 print('DONE TEST',len(test),int(test.y.sum()),'WINNER',winner,flush=True)
if __name__=='__main__':main()
