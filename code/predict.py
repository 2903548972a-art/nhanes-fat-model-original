"""Predict from named feature CSV. See README for units and coding."""
import argparse
from pathlib import Path
import json,joblib,pandas as pd
from model_components import FatFeatures
p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--model',default=None);a=p.parse_args()
root=Path(__file__).resolve().parents[1]
key=a.model or json.loads((root/'results/selected_model.json').read_text())['selected_model']
m=joblib.load(root/'models'/f'{key}.joblib');d=pd.read_csv(a.input)
required=m.named_steps['features'].cols_;missing=set(required)-set(d.columns)
if missing:raise ValueError(f'Missing columns: {sorted(missing)}')
if not d.age_years.between(40,59).all():raise ValueError('Model study population is age 40-59 only')
if not d.female.isin([0,1]).all():raise ValueError('female must be 0=male, 1=female')
z=pd.DataFrame({'probability_high_cardiometabolic_risk':m.predict_proba(d)[:,1]})
if 'SEQN' in d:z.insert(0,'SEQN',d.SEQN)
z.to_csv(a.output,index=False)
