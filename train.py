"""被试内训练：session 0 训练，session 1 测试。

     python train.py --data data/bci2a --subjects 1
     python train.py --data data/bci2a --subjects all --epochs 120

划分方式（很重要）：
    训练会话 85% 训练 / 15% 验证   → 验证集用来选「第几轮最好」
    测试会话 100% 测试            → 只在最后看一次
如果用测试集挑轮数，准确率会虚高 5–10 个点，这是 EEG 论文里最常见的坑。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Dataset

from models import build


class ArrayDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        # (N, C, T) -> (N, 1, C, T)
        self.X = torch.from_numpy(X).unsqueeze(1).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def load_subject(data_dir: Path, s: int):
    d = np.load(data_dir / f"subj-{s}.npz", allow_pickle=True)
    return d["X"], d["y"], d["session"].astype(str)


def split_sessions(sessions: np.ndarray):
    uniq = sorted(set(sessions))
    if len(uniq) < 2:
        raise SystemExit(f"需要两个 session，实际只有 {uniq}")
    return uniq[0], uniq[1]


def normalize(train_X, *others):
    """用训练集每个通道的均值和标准差做 z-score，测试集只用训练集的统计量。"""
    mean = train_X.mean(axis=(0, 2), keepdims=True)
    std = train_X.std(axis=(0, 2), keepdims=True) + 1e-6
    return ([t - mean for t in [train_X]] + [o - mean for o in others],
            [(t - mean) / std for t in [train_X]] + [(o - mean) / std for o in others])[1]


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    preds, gts = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        p = model(x).argmax(1)
        correct += (p == y).sum().item()
        total += y.numel()
        preds.append(p.cpu().numpy())
        gts.append(y.cpu().numpy())
    return correct / max(total, 1), np.concatenate(preds), np.concatenate(gts)


def run_subject(X, y, sessions, cfg, device, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_sess, test_sess = split_sessions(sessions)
    tr = sessions == train_sess
    te = sessions == test_sess

    # 训练会话里再切出 15% 做验证（按 trial 随机切，不按时间，避免顺序泄漏）
    idx = np.where(tr)[0]
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    n_val = max(1, int(len(idx) * 0.15))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    Xtr, Xva, Xte = X[tr_idx], X[val_idx], X[te]
    ytr, yva, yte = y[tr_idx], y[val_idx], y[te]
    Xtr, Xva, Xte = normalize(Xtr, Xva, Xte)

    tl = DataLoader(ArrayDataset(Xtr, ytr), batch_size=cfg["batch_size"], shuffle=True, drop_last=False)
    vl = DataLoader(ArrayDataset(Xva, yva), batch_size=cfg["batch_size"])
    tsl = DataLoader(ArrayDataset(Xte, yte), batch_size=cfg["batch_size"])

    n_ch, n_times = X.shape[1], X.shape[2]
    model = build(cfg["model"]["name"], n_ch, n_times, len(set(y)), cfg["model"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    lossf = nn.CrossEntropyLoss()

    best_val, best_state, best_ep, patience = -1.0, None, 0, 0
    history = []
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        tot, n = 0.0, 0
        for x, yy in tl:
            x, yy = x.to(device), yy.to(device)
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(x), yy)
            loss.backward()
            opt.step()
            tot += loss.item() * yy.numel()
            n += yy.numel()

        va, _, _ = evaluate(model, vl, device)
        history.append({"epoch": ep, "train_loss": tot / max(n, 1), "val_acc": va})
        if va > best_val:
            best_val, best_ep, patience = va, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= cfg.get("patience", 40):
                break

    model.load_state_dict(best_state)
    acc, pred, gt = evaluate(model, tsl, device)
    cm = confusion_matrix(gt, pred, labels=list(range(len(set(y)))))
    return {"acc": acc, "val_acc": best_val, "best_epoch": best_ep,
            "n_train": len(tr_idx), "n_test": int(te.sum()),
            "history": history, "confusion": cm.tolist()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bci2a")
    ap.add_argument("--config", default="configs/bci2a.json")
    ap.add_argument("--subjects", default="1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ea", action="store_true",
                    help="欧氏对齐（每个会话单独白化，无标签，可用测试集）")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    tcfg = {**cfg["train"], **cfg["model"]}
    tcfg["model"] = cfg["model"]
    tcfg.setdefault("patience", 40)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data)
    subjects = list(range(1, 10)) if args.subjects == "all" else [int(s) for s in args.subjects.split(",")]

    out = Path(args.out or Path(cfg["out_dir"]) / f"{cfg['model']['name']}_{time.strftime('%m%d_%H%M')}")
    out.mkdir(parents=True, exist_ok=True)

    results = {}
    print(f"device={device}  model={cfg['model']['name']}  epochs={tcfg['epochs']}")
    for s in subjects:
        X, y, sess = load_subject(data_dir, s)
        if args.ea:
            from align import align_sessions
            X = align_sessions(X, sess)
        r = run_subject(X, y, sess, tcfg, device, seed=tcfg["seed"])
        results[s] = r
        print(f"  被试 {s}: test acc {r['acc']:.3f} "
              f"(val {r['val_acc']:.3f} @ep{r['best_epoch']}, "
              f"train {r['n_train']} / test {r['n_test']})")

    accs = np.array([r["acc"] for r in results.values()])
    print(f"\n平均 {accs.mean():.3f} ± {accs.std():.3f}  （随机猜测 0.250）")
    print(f"最好 {accs.max():.3f}  最差 {accs.min():.3f}")

    (out / "results.json").write_text(
        json.dumps({"config": cfg, "subjects": {str(k): v for k, v in results.items()},
                    "mean_acc": float(accs.mean()), "std_acc": float(accs.std())},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果 -> {out / 'results.json'}")
    print(f"下一步：python eval.py --run {out}  （混淆矩阵、每被试柱状图）")


if __name__ == "__main__":
    main()
