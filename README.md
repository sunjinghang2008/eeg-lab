# eeg-lab

在 8 GB 显存的笔记本上做 **EEG 运动想象解码**的最小工作台。

用公开数据集 BCI Competition IV 2a 走完一条完整链路：下载 → 预处理 → 传统方法基线 → 深度模型 → 评估。
每一行代码都能读懂，不依赖任何高层封装。

---

## 先说结论：EEG 的瓶颈不是算力

| 数据集 | 规模 | 训练一次 |
|---|---|---|
| BCI IV 2a（本仓库） | 9 被试 × 2 会话 × 4 类，约 1 GB | **1 分钟**（EEGNet，约 2.5 K 参数） |
| PhysioNet EEGMMIDB | 109 被试，约 1.5 GB/子集 | 20 分钟 |

你的显卡在这里是过剩的。真正的三个瓶颈：

1. **数据贵**——自己采一小时脑电只有几十个 trial
2. **跨会话/跨被试漂移**——同一个人隔一周戴同一顶帽子，信号分布都会变
3. **预处理决定上限**——滤波、参考、伪迹处理做错，模型再好也没用

本仓库的结果会让第 2 点变得非常具体。

---

## 快速开始

```powershell
git clone https://github.com/sunjinghang2008/eeg-lab
cd eeg-lab
pip install mne moabb scikit-learn

python check_env.py                    # 环境体检
python prepare_data.py --subjects 1    # 先下一个被试（约 100 MB）
python baseline.py --data data/bci2a --subjects 1   # CSP+LDA 基线
python train.py --data data/bci2a --subjects 1      # EEGNet
python eval.py --run runs/<目录名>                  # 每被试准确率 + 混淆矩阵
```

全量（9 个被试，约 1 GB）：

```powershell
python prepare_data.py --subjects all
python baseline.py --subjects all
python train.py --subjects all
```

---

## 流水线

```
prepare_data.py   MOABB 下载 → 带通 8–32 Hz → 重采样 128 Hz → 分段 0.5–3.5 s
      ↓           每个被试存成 subj-N.npz：X (trials, 22, 385), y, session
baseline.py       CSP + LDA（不用 GPU，几秒一个被试）
      ↓
train.py          EEGNet，训练会话 85/15 切训练/验证，测试会话只在最后看一次
      ↓
eval.py           每被试准确率柱状图、混淆矩阵、验证曲线
```

**划分方式很重要**：2a 有两个会话（`0train` / `1test`），按会话切分才是真实的跨会话泛化。
如果用同一会话随机切分，准确率会虚高 5–10 个点——这是 EEG 论文里最常见的坑。

---

## 文件说明

| 文件 | 作用 |
|---|---|
| `prepare_data.py` | 下载 + 预处理，产出 `.npz` |
| `align.py` | 欧氏对齐（EA），按会话白化 |
| `baseline.py` | CSP+LDA，传统方法基线 |
| `models.py` | EEGNet 与 ShallowConvNet，纯 PyTorch |
| `train.py` | 被试内训练与评估，`--ea` 开启对齐 |
| `eval.py` | 画图与汇总表 |
| `summary.py` | 四种方法并排对比 |
| `compare.py` | 两组结果逐被试对比 |
| `configs/` | 两套超参（默认 / 强正则） |
| `check_env.py` | 环境体检 |

---

## 已跑出的结果（全部 9 个被试）

被试内：session 0 训练（245 trial）→ session 1 测试（288 trial）。

| 被试 | CSP | CSP+EA | EEGNet | EEGNet+EA |
|---|---|---|---|---|
| S1 | 0.778 | 0.743 | 0.670 | 0.767 |
| S2 | 0.490 | 0.535 | 0.406 | 0.427 |
| S3 | 0.670 | 0.771 | 0.674 | **0.802** |
| S4 | 0.587 | 0.653 | 0.455 | 0.469 |
| S5 | 0.406 | 0.420 | 0.306 | 0.378 |
| S6 | 0.455 | 0.441 | 0.465 | 0.424 |
| S7 | 0.622 | 0.799 | 0.597 | 0.691 |
| S8 | 0.785 | 0.802 | 0.708 | 0.771 |
| S9 | 0.642 | 0.663 | 0.750 | 0.802 |
| **平均** | 0.604 ± 0.126 | **0.647 ± 0.141** | 0.559 ± 0.146 | 0.615 ± 0.174 |

![四种方法对比](docs/img/ea_summary.png)

（无 EA 的逐被试评估图：[docs/img/eegnet_no_ea.png](docs/img/eegnet_no_ea.png)；
有 EA：[docs/img/eegnet_ea.png](docs/img/eegnet_ea.png)）

### 欧氏对齐是这一轮最大的单项收益

| 方法 | 无 EA | 有 EA | 增益 |
|---|---|---|---|
| CSP+LDA | 0.604 | **0.647** | **+4.4** |
| EEGNet | 0.559 | **0.615** | **+5.6** |

- **9 个被试里 8 个变好**，最大的 S3 从 0.674 → 0.802（+12.8），S7 从 0.597 → 0.691
- 只有 S6 变差（0.465 → 0.424），而 S6 本来就是"学不动"的被试
- 只用了几十行代码、零额外训练成本

原理（`align.py`）：每个会话算一次平均协方差，开方求逆得到白化矩阵，把该会话所有 trial 乘上去。
电极阻抗、头皮厚度这些差异近似是一个线性变换，白化之后就消掉了。**不需要标签**，所以测试集也能用。

### 三个值得记住的观察

1. **CSP 仍然略胜深度模型**（0.647 vs 0.615）。245 个训练 trial 对神经网络太少，
   而 CSP 只有几十个参数。这个领域里「小模型 + 好特征」经常打败「大模型」。

2. **被试间差异远大于方法间差异**。S8 能到 0.80，S5 只有 0.42——差距比方法之间的差距大好几倍。
   S5、S6 的验证曲线从头到尾贴着随机线，说明这两个人的数据模型根本没学进去。

3. **验证集 0.91，测试集 0.77**（S8 + EA）。同一被试、不同会话仍然掉 14 个点。
   EA 缩小了差距（17 → 14 个点），但没有消除——剩下的部分不是线性可对齐的漂移。

> 这三条就是 EEG 领域的真实难点。论文里 70%+ 的数字通常还要叠加：
> 更多训练 trial、多 seed 平均、跨被试迁移学习、精细调参。

---

## 下一步可以做的

- ~~**欧氏对齐（EA）**~~ ✅ 已完成，+4.4 / +5.6 个点
- **多 seed 平均**：同一配置跑 3 个种子取平均，小数据上方差能降 2–3 个点
- **跨被试 LOSO**：训练 8 人、测试第 9 人，准确率会掉到 55% 左右——这是这个领域真正的难点
- **EEG 基础模型微调**：LaBraM / EEGPT，参数量几十 M，8 GB 够用
- **数据增强**：加高斯噪声、通道 dropout、时间平移，对少样本 EEG 很有效

---

## 数据来源

BCI Competition IV 2a（BNCI2014-001），通过 [MOABB](https://moabb.neurotechx.com/) 获取：
9 名被试、2 个会话、4 类运动想象（左手 / 右手 / 双脚 / 舌头）、22 通道、250 Hz。

公开数据集，可自由用于研究。首次下载约 1 GB。
