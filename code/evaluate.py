import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import json,base64,io,html,hashlib
import numpy as np,pandas as pd
from scipy.stats import rankdata
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_curve,roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
OUT=Path(__file__).resolve().parents[1];R=OUT/'results';SEED=20260913
winner=json.loads((R/'selected_model.json').read_text())['selected_model']
cirows=[];deltas=[];dcarows=[];subgroups=[];foldrows=[];weighted=[]
allmetrics=pd.concat([pd.read_csv(R/'oof_metrics.csv'),pd.read_csv(R/'test_metrics.csv')],ignore_index=True)
core=['F0__LR','F1a__LR','F1b__LR','F1c__LR'];display=list(dict.fromkeys(core+[winner]));plots=[]
for ds,file,cohort in [('nested_oof','oof_predictions.csv','train'),('temporal_test','test_predictions.csv','test')]:
 d=pd.read_csv(R/file);a=pd.read_csv(R/f'{cohort}_cohort.csv');y=d.y.to_numpy();assert (d.SEQN==a.SEQN).all()
 neg=np.flatnonzero(y==0);pos=np.flatnonzero(y==1);rng=np.random.default_rng(SEED)
 idx=np.concatenate([rng.choice(neg,(2000,len(neg))),rng.choice(pos,(2000,len(pos)))],axis=1)
 aucboots={};brierboots={}
 for key in [c for c in d if '__' in c]:
  p=d[key].to_numpy();v=p[idx];r=rankdata(v,axis=1)
  aa=(r[:,len(neg):].sum(axis=1)-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg));bb=((v-y[idx])**2).mean(axis=1)
  aucboots[key]=aa;brierboots[key]=bb
  for metric,b in [('auc',aa),('brier',bb)]:
   cirows.append({'dataset':ds,'model':key,'metric':metric,'lower':np.quantile(b,.025),'upper':np.quantile(b,.975),'bootstrap':2000})
  weighted.append({'dataset':ds,'model':key,'weighted_auc':roc_auc_score(y,p,sample_weight=a.fasting_weight),'weighted_brier':np.average((y-p)**2,weights=a.fasting_weight)})
  thresholds=np.arange(.05,.81,.01)
  for t in thresholds:
   positive=p>=t;nb=((positive&(y==1)).sum()-(positive&(y==0)).sum()*t/(1-t))/len(y)
   dcarows.append({'dataset':ds,'model':key,'threshold':t,'net_benefit':nb,'treat_all':y.mean()-(1-y.mean())*t/(1-t),'treat_none':0})
  for group,mask in [('male',a.female.eq(0)),('female',a.female.eq(1)),('BMI_lt30',a.bmi.lt(30)),('BMI_ge30',a.bmi.ge(30))]:
   subgroups.append({'dataset':ds,'model':key,'subgroup':group,'n':int(mask.sum()),'positive':int(y[mask].sum()),'auc':roc_auc_score(y[mask],p[mask]) if len(np.unique(y[mask]))==2 else np.nan,'brier':np.mean((y[mask]-p[mask])**2)})
  if ds=='nested_oof':
   for f in sorted(d.outer_fold.unique()):
    mask=d.outer_fold.eq(f);foldrows.append({'model':key,'fold':f,'n':int(mask.sum()),'auc':roc_auc_score(y[mask],p[mask])})
 pairs=[]
 for l in ['LR','EN','XGB']:
  pairs.extend([(f'F0__{l}',f'{b}__{l}') for b in ['F1a','F1b','F1c','F1d','F2_distribution','F3_log','F3_rcs','F_sex_interaction','F_bmi_interaction']])
  pairs.extend([(f'F1b__{l}',f'F1c__{l}'),(f'F1b__{l}',f'F3_rcs__{l}'),(f'F1c__{l}',f'F2_distribution__{l}')])
 for ref,ext in pairs:
  for metric,boots in [('auc',aucboots),('brier',brierboots)]:
   v=boots[ext]-boots[ref];m=allmetrics.set_index(['dataset','model']);point=m.loc[(ds,ext),metric]-m.loc[(ds,ref),metric]
   deltas.append({'dataset':ds,'reference':ref,'extension':ext,'metric':metric,'delta':point,'lower':np.quantile(v,.025),'upper':np.quantile(v,.975),'bootstrap':2000,'interpretation':'Positive AUC / negative Brier means improvement; unadjusted pointwise CI'})
 fig,axs=plt.subplots(1,3,figsize=(15,4.4))
 for k in display:
  p=d[k].to_numpy();fpr,tpr,_=roc_curve(y,p);axs[0].plot(fpr,tpr,label=k.replace('__',' / '));frac,mean=calibration_curve(y,p,n_bins=6,strategy='quantile');axs[1].plot(mean,frac,'o-',label=k)
  dc=pd.DataFrame(dcarows);v=dc[(dc.dataset==ds)&(dc.model==k)];axs[2].plot(v.threshold,v.net_benefit,label=k)
 axs[0].plot([0,1],[0,1],'k--',alpha=.4);axs[1].plot([0,1],[0,1],'k--',alpha=.4)
 axs[2].plot(v.threshold,v.treat_all,'k--',label='Treat all');axs[2].axhline(0,color='gray',ls=':');axs[2].set_ylim(-.1,.6)
 for ax,title,xlabel,ylabel in zip(axs,['ROC','Calibration','Decision curve'],['False positive rate','Mean predicted probability','Threshold probability'],['True positive rate','Observed fraction','Net benefit']):ax.set(title=title,xlabel=xlabel,ylabel=ylabel);ax.grid(alpha=.15)
 axs[0].legend(fontsize=8);fig.suptitle('Nested OOF: 2015-2016' if ds=='nested_oof' else 'Temporal test: 2017-2018');fig.tight_layout()
 fig.savefig(R/f'{ds}_performance.png',dpi=170);fig.savefig(R/f'{ds}_performance.pdf');plt.close(fig)
 plots.append(R/f'{ds}_performance.png')
for fn,rows in [('metric_confidence_intervals.csv',cirows),('paired_incremental_bootstrap.csv',deltas),('decision_curves.csv',dcarows),('subgroup_metrics.csv',subgroups),('outer_fold_auc.csv',foldrows),('survey_weighted_sensitivity.csv',weighted)]:pd.DataFrame(rows).to_csv(R/fn,index=False)
c=pd.read_csv(R/'fold_coefficients.csv');st=c.groupby(['model','feature']).standardized_coefficient.agg(mean='mean',sd='std',min='min',max='max',positive_fraction=lambda s:(s>1e-8).mean(),selected_fraction=lambda s:(s.abs()>1e-8).mean()).reset_index();st.to_csv(R/'coefficient_stability.csv',index=False)
# Joint calibration intercept/slope uncertainty: observed-information Wald CI, conditional on predictions.
cal=[]
for ds,filename in [('nested_oof','oof_predictions.csv'),('temporal_test','test_predictions.csv')]:
 d=pd.read_csv(R/filename);y=d.y.to_numpy()
 for k in display:
  p=np.clip(d[k].to_numpy(),1e-6,1-1e-6);z=np.c_[np.ones(len(p)),np.log(p/(1-p))]
  def obj(b):return np.logaddexp(0,z@b).sum()-y@(z@b)
  opt=minimize(obj,[0,1],jac=lambda b:z.T@(expit(z@b)-y),method='BFGS',options={'gtol':1e-7})
  q=expit(z@opt.x);cov=np.linalg.inv(z.T@((q*(1-q))[:,None]*z));se=np.sqrt(np.diag(cov))
  cal.append({'dataset':ds,'model':k,'intercept':opt.x[0],'intercept_lower':opt.x[0]-1.96*se[0],'intercept_upper':opt.x[0]+1.96*se[0],'slope':opt.x[1],'slope_lower':opt.x[1]-1.96*se[1],'slope_upper':opt.x[1]+1.96*se[1]})
pd.DataFrame(cal).to_csv(R/'calibration_intervals.csv',index=False)
# Reload every fitted object and compare saved test predictions.
import joblib
from model_components import FatFeatures
te=pd.read_csv(R/'test_cohort.csv');tp=pd.read_csv(R/'test_predictions.csv');checks=[]
for p in sorted((OUT/'models').glob('*.joblib')):
 m=joblib.load(p);err=np.max(np.abs(m.predict_proba(te)[:,1]-tp[p.stem]));assert err<1e-7;checks.append({'model':p.stem,'max_reload_prediction_error':err,'tolerance':1e-7})
(R/'reload_validation.json').write_text(json.dumps(checks,indent=2))
train=pd.read_csv(R/'train_cohort.csv');test=pd.read_csv(R/'test_cohort.csv');ci=pd.DataFrame(cirows);de=pd.DataFrame(deltas)
labels={'F0__LR':'F0：年龄、性别、BMI、腰围','F1a__LR':'F1a：F0＋体脂百分比','F1b__LR':'F1b：F0＋VAT','F1c__LR':'F1c：F0＋体脂百分比＋VAT'}
summary=[]
for k in display:
 row={'模型':labels.get(k,k)}
 for ds,lab in [('nested_oof','训练折外'),('temporal_test','独立测试')]:
  m=allmetrics.query('dataset==@ds and model==@k').iloc[0];q=ci.query('dataset==@ds and model==@k and metric=="auc"').iloc[0]
  row[lab+' AUC（95%CI）']=f'{m.auc:.4f}（{q.lower:.4f}–{q.upper:.4f}）';row[lab+' Brier']=f'{m.brier:.4f}'
 summary.append(row)
comp=[]
for ds,lab in [('nested_oof','训练折外'),('temporal_test','独立测试')]:
 for ref,ext in [('F0__LR','F1a__LR'),('F0__LR','F1b__LR'),('F0__LR','F1c__LR'),('F1b__LR','F1c__LR')]:
  v=de.query('dataset==@ds and reference==@ref and extension==@ext and metric=="auc"').iloc[0];comp.append({'数据集':lab,'比较':ref.replace('__LR','')+' → '+ext.replace('__LR',''),'ΔAUC':f'{v.delta:+.4f}','95%CI':f'[{v.lower:+.4f}, {v.upper:+.4f}]'})
sel=allmetrics.query('model==@winner');flows=pd.concat([pd.read_csv(R/'train_flow.csv'),pd.read_csv(R/'test_flow.csv')]);f=flows.pivot(index='step',columns='cohort',values='n').reindex(pd.read_csv(R/'train_flow.csv').step).reset_index()
def table(df):return df.to_html(index=False,border=0,classes='data',float_format=lambda x:f'{x:.4f}')
def image(p):return '<img src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'">'
notes='''<ol><li>主结局沿用归档代码 clean_nhanes.py：血压≥130/85 mmHg 或报告降压药使用；空腹血糖≥100 mg/dL 或自报糖尿病/降糖药使用；甘油三酯≥150 mg/dL；HDL男性&lt;40、女性&lt;50 mg/dL。四项至少两项阳性。该复合结局是研究操作性定义，不等同于确诊糖尿病、心血管疾病或未来发病。</li><li>年龄40–59岁，排除已知妊娠，要求有效完整DXA、体型和结局实验室指标，空腹8–24小时且空腹子样本权重为正。所有分支使用同一批参与者，以保证配对比较。没有因握力或肌肉量缺失而排除参与者。</li><li>与旧清洗脚本的有意差异：保留真实零值（原脚本将绝对值&lt;1e−70全部当缺失，会误伤合法零值）；舒张压0作为有效测量值；空腹时长使用小时＋分钟/60；只用已提供的RIDEXPRG排除已知妊娠，未提供尿妊娠文件；不再要求握力/肌肉变量完整。药物/诊断只有明确回答“是”才记阳性，沿用旧方案，未知回答并未临床核实。</li><li>血压优先取第2–4次读数均值，缺失时回退到所有可用读数。VAT单位g，总脂肪与躯干脂肪单位kg。所有结局组成、诊断、用药、SEQN、权重和抽样设计字段均不进入模型。</li><li>外层5折/内层4折分层交叉验证；每个候选模型在相同外层折上比较。中位数填补、标准化、VAT对BMI回归残差和样条节点均在对应训练折内拟合。完整队列实际无核心特征缺失；推理管线仍包含折内拟合的填补器。</li><li>LR为调C的L2惩罚Logistic（C=0.01、0.1、1、10、100）；EN使用相同C及l1_ratio=0.1、0.5、0.9；XGBoost深度2–3，其余7个参数从冻结离散空间随机搜索8组，随机种子固定。这是有限预算搜索，不代表穷尽最优参数。</li><li>共10个特征分支×3种学习器=30个候选模型。F3限制性立方样条使用训练折VAT的5%、35%、65%、95%分位点，3个自由度；F2残差由VAT对BMI线性回归得到，并加入躯干/总脂肪比例；F_sex与F_bmi分别加入VAT×性别和VAT×中心化BMI。交互与分布分支属于探索分析。</li><li>F4低成本模型直接复用F0，避免把相同变量模型重复命名；本数据的体脂百分比和VAT都来源于DXA，不把它们标为“无DXA”。未执行未冻结的文献VAT阈值，也未将包含腰围的代谢综合征作为主结局。没有将旧2011–2014预测结果混入新数据训练。</li><li>选模依据为训练集嵌套OOF AUC，之后在全部训练集内4折调参并拟合，保存30个模型后才运行2017–2018测试。测试集不参与选模、调参、阈值选择或重新校准。默认分类阈值0.5仅用于补充混淆矩阵；DCA考察0.05–0.80而不从测试集选临床阈值。</li><li>ROC-AUC、AP、梯形PR-AUC、Brier、log loss、校准截距/斜率和决策曲线均已输出。2,000次按结局分层的参与者配对bootstrap给出AUC/Brier及其增量的95%百分位置信区间；重抽样沿用固定预测，不重训模型，未包含模型选择不确定性，且未按调查PSU整群抽样。增量区间未校正多重比较，OOF候选中最高分存在择优偏倚。</li><li>主要结果为未加权的预测性能，仅针对分析队列。附录提供空腹子样本权重加权的AUC/Brier敏感性点估计；没有完成复杂抽样方差估计，不能解读为美国总体患病率或全国代表性临床效用。</li><li>这是不同调查周期的横断面时间外部验证，不是同一批人的纵向随访。完整DXA/空腹实验室筛选可能引入选择偏倚。纳入的仅40–59岁人群，不能外推其他年龄；现有药物规则、检测平台周期差异及临床实用性仍需进一步研究。</li></ol>'''
# Derive conclusions directly from paired primary comparisons.
conclusions=[]
for ref,ext,desc in [('F0__LR','F1a__LR','单独加入体脂百分比'),('F0__LR','F1b__LR','单独加入VAT'),('F0__LR','F1c__LR','联合加入体脂百分比和VAT'),('F1b__LR','F1c__LR','在VAT模型上再加入体脂百分比')]:
 v=de.query('dataset=="temporal_test" and reference==@ref and extension==@ext and metric=="auc"').iloc[0]
 text='测试集支持AUC改善' if v.lower>0 else ('测试集显示AUC下降' if v.upper<0 else '测试集增量区间跨越0，不能确认AUC改善')
 conclusions.append(f'<li>{desc}：ΔAUC={v.delta:+.4f}，95%CI [{v.lower:+.4f}, {v.upper:+.4f}]；{text}。</li>')
report=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>NHANES 脂肪模型训练与独立测试报告</title><style>body{{font-family:Arial,"Microsoft YaHei",sans-serif;max-width:1200px;margin:40px auto;padding:0 25px;color:#203044;line-height:1.65}}h1{{color:#123f59}}h2{{border-bottom:2px solid #d4e6ee;padding-bottom:8px;margin-top:35px}}table{{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0}}td,th{{padding:9px 10px;text-align:left;border-bottom:1px solid #dce4eb}}th{{background:#e9f2f7}}img{{width:100%}}.lead{{background:#edf5f8;padding:20px;border-left:4px solid #27728e}}li{{margin:8px 0}}code{{background:#edf2f5;padding:2px 5px}}@media print{{body{{margin:10px;font-size:11px}}h2{{break-after:avoid}}table,img{{break-inside:avoid}}}}</style><h1>NHANES 脂肪模型训练与独立测试报告</h1><p>训练周期：2015–2016　｜　独立测试周期：2017–2018　｜　人群：40–59岁</p><div class="lead">已完成30个候选模型的嵌套交叉验证、最终训练和独立测试。训练集{len(train)}人（阳性{int(train.y.sum())}人），测试集{len(test)}人（阳性{int(test.y.sum())}人）。训练OOF选出的模型为 <b>{winner}</b>。主结局是四项非脂肪代谢异常中至少两项异常。</div><h2>1. 主要结果</h2>{table(pd.DataFrame(summary))}<p>表中主比较统一使用LR学习器；若OOF选中模型不属于这四个模型，追加显示，不按测试成绩重新排名。AUC越高越好，Brier越低越好。</p><ul>{''.join(conclusions)}</ul><h2>2. 配对增量比较</h2>{table(pd.DataFrame(comp))}<p>置信区间是未经多重比较校正的点对点区间。数值改善不自动等同于稳定增益、因果关系或临床获益。</p><h2>3. ROC、校准和决策曲线</h2>{''.join(image(p) for p in plots)}<h2>4. 队列筛选</h2>{table(f)}<h2>5. 方法、冻结范围与解释边界</h2>{notes}<h2>6. 全部候选模型表现</h2>{table(allmetrics[['dataset','model','auc','ap','pr_auc','brier','log_loss','calibration_intercept','calibration_slope']])}<h2>7. 交付内容与使用</h2><p><code>models/</code>包含30个joblib模型（含预处理与派生特征）；<code>code/</code>包含训练、评价、预测脚本；<code>results/</code>包含逐人OOF/测试概率、置信区间、配对增量、纳排流程、模型参数、系数稳定性、分层结果、加权敏感性、图表与审计记录。<code>README.md</code>说明复现命令。模型重载后与已保存测试概率逐项核对，30个模型全部通过。</p><h2>8. 来源</h2><p>原始数据与各变量本地codebook：用户提供的“训练集+测试集+模型.zip”，NHANES I/J周期XPT文件。特征分支与评价设计：“脂肪模型_优化版.docx”。主结局与年龄依据：“提供的内容.zip”归档中的 <code>01_代码/clean_nhanes.py</code>、<code>05_build_confirmatory_age40_59.py</code>及“同学的解释.docx”。本报告所有性能数值来自本次运行；归档中旧周期性能未作为新周期结果使用。</p></html>'''
(OUT/'训练与测试报告.html').write_text(report,encoding='utf-8')
print(pd.DataFrame(summary).to_string(index=False));print(pd.DataFrame(comp).to_string(index=False));print('REPORT COMPLETE')
