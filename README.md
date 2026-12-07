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
| `baseline.py` | CSP+LDA，传统方法基线 |
| `models.py` | EEGNet 与 ShallowConvNet，纯 PyTorch |
| `train.py` | 被试内训练与评估 |
| `eval.py` | 画图与汇总表 |
| `configs/` | 两套超参（默认 / 强正则） |
| `check_env.py` | 环境体检 |

---

## 已跑出的结果（全部 9 个被试）

被试内：session 0 训练（245 trial）→ session 1 测试（288 trial）。

| 被试 | CSP+LDA | EEGNet | 差 |
|---|---|---|---|
| S1 | **0.778** | 0.670 | −0.108 |
| S2 | **0.490** | 0.406 | −0.083 |
| S3 | 0.670 | **0.674** | +0.003 |
| S4 | **0.587** | 0.455 | −0.132 |
| S5 | **0.406** | 0.306 | −0.101 |
| S6 | 0.455 | **0.465** | +0.010 |
| S7 | **0.622** | 0.597 | −0.024 |
| S8 | **0.785** | 0.708 | −0.076 |
| S9 | 0.642 | **0.750** | +0.108 |
| **平均** | **0.604 ± 0.126** | 0.559 ± 0.146 | −0.045 |

![评估结果](runs/eegnet_1207_1035/eval.png)

### 三个值得记住的观察

1. **CSP 赢了深度模型**（0.604 vs 0.559，9 个被试里 EEGNet 只在 3 个上更好）。
   245 个训练 trial 对神经网络太少，而 CSP 只有几十个参数。这个领域里
   「小模型 + 好特征」经常打败「大模型」。

2. **被试间差异远大于方法间差异**。同一个人 S8 能到 0.78，S5 只有 0.41——
   差距比 CSP 和 EEGNet 之间的差距大一倍。S5、S6 的验证曲线从头到尾贴着随机线，
   说明这两个人的数据本身就没学到东西。

3. **验证集 0.88，测试集 0.71**（S8）。同一被试、不同会话，掉 17 个点。
   这不是过拟合，是**分布漂移**：换一天戴电极帽，阻抗、头皮状态、注意力都变了。
   强正则（dropout 0.5）也压不住这个差距。

> 这三条就是 EEG 领域的真实难点。论文里 70%+ 的数字通常来自：更多训练 trial、
> 多 seed 平均、欧氏对齐等域适应，以及精细调参——都是本仓库下一步要做的。

---

## 下一步可以做的

- **欧氏对齐（EA）**：对每个会话的协方差矩阵做白化，通常能拉回 3–5 个点，是最便宜的域适应方法
- **跨被试 LOSO**：训练 8 人、测试第 9 人，准确率会掉到 55% 左右——这是这个领域真正的难点
- **EEG 基础模型微调**：LaBraM / EEGPT，参数量几十 M，8 GB 够用
- **数据增强**：加高斯噪声、通道 dropout、时间平移，对少样本 EEG 很有效

---

## 数据来源

BCI Competition IV 2a（BNCI2014-001），通过 [MOABB](https://moabb.neurotechx.com/) 获取：
9 名被试、2 个会话、4 类运动想象（左手 / 右手 / 双脚 / 舌头）、22 通道、250 Hz。

公开数据集，可自由用于研究。首次下载约 1 GB。
