# 全量校准与稳定写作布局

## 冻结的实验范围

9 名目标被试 × 0/4/8/16/32 条标注校准 × 2026/2027/2028 三个嵌套校准划分。EEGNet 使用 0/1/2 三个模型种子；每个源折/种子最多训练 120 epoch，源验证早停耐心为 25。源骨干只训练一次，再复用到所有校准预算和划分。

```powershell
python calibrate_full.py --data data/bci2a --out runs/full_calibration --subjects all --budgets 0,4,8,16,32 --seeds 0,1,2 --split-seeds 2026,2027,2028 --epochs 120 --device cuda
```

每个外层折留出目标被试，其余 7 人拟合，1 人仅验证。目标 session 0 提供嵌套校准，session 1 固定为测试。全部条件保存 trial 概率和划分；目标测试标签不参与拟合、早停或强度选择。

## 校准优化

1. 源数据逐被试/会话对齐，减少把不同域混合成单一参考造成的漂移。
2. 目标参考只用校准 trial 的协方差，并以 0.2 权重收缩到源参考；0 条校准时完全复用源参考，不读取整个目标测试会话的统计量。
3. 在对数协方差特征和 EEGNet 冻结特征上比较源 ridge 头与源先验约束的标注更新。更新强度从无更新、1000、100、10、1、0.1 中选择，只看源验证被试的校准/验证会话。

EEGNet 原始头、源 ridge 头、校准 ridge 头构成对照；对数协方差特征也有源头和校准头两种条件。该特征是 log-Euclidean 协方差坐标，不声称与 pyRiemann 的标准 Riemannian TangentSpace 实现相同。

网格产生 675 条集成指标，包含 0 校准条件在三个划分下的重复；不能把它们解释为 675 个独立被试。模型层面实际训练 27 个源骨干，完成 405 个种子/预算/划分校准条件。

## 候选和键盘分开评估

新 `writing_stable.py` 固定三个字符分支，根节点的第四指令在有候选时打开“两条候选 + 删除”的菜单；分支内第四指令继续返回。候选不再插到字母表前面，避免所有字符的路径一起变化。

`evaluate_writing.py` 比较纯键盘、旧采样候选插入、整词重排候选插入、整词重排候选独立菜单。每个外层被试/预算的策略只用源验证 EEG 与写作 DEV 选择；写作 TEST 不选阈值。

```powershell
python evaluate_writing.py --calibration runs/full_calibration --candidates ../gpt-lab/runs/word_candidates/candidates.json --legacy ../gpt-lab/runs/legacy_full_candidates.json --out runs/writing_full --simulation-seeds 5 --cap 2000
```

快速 Node 评估器用按类别分开的固定随机流配对不同模式。记录完成率及包含达到上限的失败在内的平均尝试次数。参与者层面的比较以 9 名被试为独立单位；重复句子、划分和条件抽样不是新增参与者。

## 适用边界与检查

数据来自离线预处理；写作是条件抽样和知道目标、立即纠错的理想用户模拟，不是实时采集或思想转文字。缓存只覆盖参考前缀，错误路径使用字符键盘。

```powershell
python -m unittest discover -s tests -v
node tests/test_writing_batch.cjs
```

包括收缩对齐、闭式解与直接解一致、零校准、固定键盘路径、理想候选收益、上限计数和批量模拟对照。
