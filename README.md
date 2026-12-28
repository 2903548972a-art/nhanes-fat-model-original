# NHANES脂肪模型：2015–2016训练，2017–2018独立测试

请先打开“训练与测试报告.html”。本包包含实际拟合完成的30个模型，而不仅是模型模板。

## 预测目标和适用数据

40–59岁人群的当前高心代谢风险：血压、血糖、甘油三酯、HDL四项异常中至少两项。
本项目为研究性横断面分类；不是VAT预测、未来发病预测或临床诊断。
详细阈值、纳排标准、方法变化和局限均见报告。

## 文件

- models/：10种特征分支 × LR、EN、XGB三种学习器，包含拟合后的派生特征、中位数填补和标准化。
- code/model_components.py：可序列化的自定义特征变换，必须与预测代码一同保留。
- code/train.py：训练与最终独立测试，默认会覆盖本包结果，建议在复制目录中重现。
- code/evaluate.py：配对bootstrap、置信区间、决策曲线、分层分析、图和HTML报告。
- code/predict.py：对新数据生成概率。
- results/selected_model.json：由嵌套OOF选择的模型名称。
- results/frozen_analysis_spec.json、frozen_final_models.json：方案、参数及模型SHA256。
- results/train_cohort.csv、test_cohort.csv：含结局成分和调查字段的审计队列；**不是可以整体直接输入学习器的特征表**。训练代码通过列白名单限制输入。
- results/oof_predictions.csv、test_predictions.csv：每名参与者的真实标签和各模型概率。
- results/paired_incremental_bootstrap.csv：扩展减参照，正ΔAUC、负ΔBrier表示改善。
- results/coefficient_stability.csv：标准化系数的跨折方向和入选比例，不代表因果效应或交互显著性。
- results/environment.json、requirements.txt：运行环境版本。

## 使用已训练模型

在包目录执行：

```bash
python code/predict.py --input new_people.csv --output probabilities.csv
```

默认使用训练OOF选中的模型。指定模型示例：

```bash
python code/predict.py --input new_people.csv --output probabilities.csv --model F1b__LR
```

输入CSV应使用以下列名和单位，按具体模型保留需要的列：

| 列名 | 含义 |
|---|---|
| age_years | 年龄，40–59岁 |
| female | 男性0、女性1，与NHANES RIAGENDR编码转换一致 |
| bmi | kg/m² |
| waist_cm | 腰围，cm |
| body_fat_percent | DXA总体脂百分比，例如30而不是0.30 |
| vat_mass_g | DXA内脏脂肪质量，g |
| trunk_fat_kg | DXA躯干脂肪质量，kg |
| total_fat_kg | DXA总体脂肪质量，kg |

F0只需前4列；F1a再需体脂百分比；F1b再需VAT；F1c两者都需；F1d需躯干脂肪；F2需VAT、躯干脂肪、总体脂肪；F3与交互分支需VAT。SEQN可选，仅随预测结果输出，不用于预测。

## 复现

Python 3.12，依赖版本见requirements.txt。把最初提供的数据压缩包解压至raw_data目录，其子目录内应含DEMO_I.XPT等I周期文件与DEMO_J.XPT等J周期文件。

```bash
python code/train.py --raw-root /absolute/path/raw_data
python code/evaluate.py
```

本次随机种子20260913，外层5折、内层4折。所有测试预测在最终训练模型冻结后一次性产生。重运行同一冻结流程用于数值复现不构成新的独立验证；不得根据已知测试成绩继续调参后仍将该数据称为未使用测试集。

## 解释提醒

F4非DXA简化方案复用F0；DXA体脂百分比/VAT不属于低成本无DXA测量。主比较使用LR。OOF选中模型为30候选中的最高AUC，存在选择偏倚，最终测试评估单独报告。报告中的bootstrap区间按参与者分层抽样、固定预测，不包含模型重拟合及复杂调查设计不确定性，且没有多重比较校正。

旧研究的508人和2011–2014性能不属于本次结果。本次训练与测试人数分别562与428。年龄、结局来自旧项目，但脂肪研究队列不再要求握力、肌肉变量完整。全部源文件哈希见results。

模型重载验证允许绝对误差1e-7，以容纳XGBoost float32概率写入CSV时的十进制舍入；选中EN模型命令行预测复核误差小于1e-12。
