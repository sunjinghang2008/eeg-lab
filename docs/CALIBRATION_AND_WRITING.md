# 新用户校准与选择写作

本版本新增两个可运行入口：`calibrate.py`（留一被试校准实验）、`writing.py`（离线选择写作模拟与独立 HTML 界面）。

## 校准实验

```powershell
pip install -r requirements.txt
python prepare_data.py --subjects all
python calibrate.py --methods csp --ea --out runs/calibration_csp
python calibrate.py --methods eegnet --device cuda --ea --out runs/calibration_eegnet
python plot_calibration.py --run runs/calibration_csp
```

默认目标为全部 9 人；目标 session 0 提供 0/4/8/16/32 条嵌套、类别均衡的有标签校准样本，session 1 为固定测试集。校准抽样由 `--split-seed` 控制，模型初始化由 `--seeds` 控制。两种随机性分开记录。

CSP 使用其余 8 人拟合。EEGNet 使用其余 7 人训练，剩余 1 个源被试仅用于早停；因此两种方法的训练量不同，不应把本版本结果当作同训练量架构排名。目标测试标签不参与任何拟合或早停。

`--ea` 是**源训练数据的整体白化 + 校准数据估计目标白化**，不是使用完整测试会话的原始离线 EA；校准少于 2 条时复用源变换。测试集不提供协方差。现有 NPZ 使用离线预处理，本实验不声称端到端因果在线性能。

产物：manifest（数据和源码 SHA256、配置）、splits（被试与 trial 索引）、逐 trial 预测概率、results.json 和 summary.csv。输出目录必须不存在，避免覆盖。缩小验证可加：

```powershell
python calibrate.py --subjects 1,5,9 --budgets 0,8,32 --methods eegnet --seeds 0,1,2 --epochs 10 --device cuda --ea --out runs/eegnet_pilot
```

## 连接 gpt-lab

先在 gpt-lab 中用 `tools/export_candidates.py` 导出前缀候选，然后在本仓库执行：

```powershell
python writing.py --predictions runs/calibration_csp/s1_csp_k8_predictions.npz --suggestions ../gpt-lab/runs/writing_candidates.json --target "the little fox went home" --out runs/writing_demo
```

打开 `runs/writing_demo/demo.html` 即可用按钮或键盘 1–4 操作。三个指令选择分支，第四个返回/删除；字符键盘始终保留，不依赖 GPT 恰好猜中。

模拟器对真实留出预测做**按真实类别、有放回的条件抽样**；假设用户知道目标并立即发现错误。它不是按时间回放、在线采集或思想转文字。每次选择默认按 4 秒估算，可通过 `--seconds-per-trial` 改变。重复选择不代表独立的新采样脑电。

报告完成率、选择次数、误指令、拒绝、删除次数和模拟耗时；未完成的任务不会输出虚假的“每个正确字符选择次数”。阈值 0/0.5/0.7 是敏感性分析，不依据测试结果选最佳阈值。默认只演示一个预定被试与句子，不能外推到所有人或真实写作任务。

## 验证

```powershell
python -m unittest discover -s tests -v
```

覆盖校准集合嵌套与均衡、源统计量标准化、白化、基线导入、理想控制器与全拒绝条件。真实试跑证据见 `docs/evidence/`。
