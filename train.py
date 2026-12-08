"""被试内训练：session 0 训练，session 1 测试。

     python train.py --data data/bci2a --subjects 1
     python train.py --data data/bci2a --subjects all --ea --seeds 0,1,2

划分方式（很重要）：
    训练会话 85% 训练 / 15% 验证   → 验证集用来选「第几轮最好」
    测试会话 100% 测试            → 只在最后看一次
如果用测试集挑轮数，准确率会虚高 5–10 个点，这是 EEG 论文里最常见的坑。

多 seed：每个种子训一个模型，把测试集上的**预测概率**平均后取 argmax。
小数据上方差很大，单种子的结果经常是运气；平均概率比平均准确率更稳。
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


def standardize(train_X, *others):
    """用训练集的每通道均值/标准差做 z-score，测试集只用训练集的统计量。"""
    mean = train_X.mean(axis=(0, 2), keepdims=True)
    std = train_X.std(axis=(0, 2), keepdims=True) + 1e-6
    return [(x - mean) / std for x in (train_X, *others)]


@torch.no_grad()
def predict_probs(model, loader, device):
    model.eval()
    probs, gts = [], []
    for x, y in loader:
        x = x.to(device)
        p = torch.softmax(model(x).float(), dim=1)
        probs.append(p.cpu().numpy())
        gts.append(y.numpy())
    return np.concatenate(probs), np.concatenate(gts)


def train_one_seed(Xtr, ytr, Xva, yva, cfg, device, seed: int, n_classes: int):
    torch.manual_seed(seed)
    np.random.seed(seed)

    tl = DataLoader(ArrayDataset(Xtr, ytr), batch_size=cfg["batch_size"], shuffle=True)
    vl = DataLoader(ArrayDataset(Xva, yva), batch_size=cfg["batch_size"])

    n_ch, n_times = Xtr.shape[1], Xtr.shape[2]
    model = build(cfg["model"]["name"], n_ch, n_times, n_classes, cfg["model"]).to(device)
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

        vp, vg = predict_probs(model, vl, device)
        va = float((vp.argmax(1) == vg).mean())
        history.append({"epoch": ep, "train_loss": tot / max(n, 1), "val_acc": va})
        if va > best_val:
            best_val, best_ep, patience = va, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= cfg.get("patience", 40):
                break

    model.load_state_dict(best_state)
    return model, best_val, best_ep, history


def run_subject(X, y, sessions, cfg, device, seeds):
    train_sess, test_sess = split_sessions(sessions)
    tr = sessions == train_sess
    te = sessions == test_sess

    # 训练会话里再切出 15% 做验证（随机切，不按时间）
    idx = np.where(tr)[0]
    rng = np.random.default_rng(cfg["seed"])
    rng.shuffle(idx)
    n_val = max(1, int(len(idx) * 0.15))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    Xtr, Xva, Xte = X[tr_idx], X[val_idx], X[te]
    ytr, yva, yte = y[tr_idx], y[val_idx], y[te]
    Xtr, Xva, Xte = standardize(Xtr, Xva, Xte)

    n_classes = len(set(y))
    tsl = DataLoader(ArrayDataset(Xte, yte), batch_size=cfg["batch_size"])

    all_probs, seed_accs, val_accs, best_eps = [], [], [], []
    history0 = None
    for i, sd in enumerate(seeds):
        model, bv, be, hist = train_one_seed(Xtr, ytr, Xva, yva, cfg, device, sd, n_classes)
        p, g = predict_probs(model, tsl, device)
        all_probs.append(p)
        seed_accs.append(float((p.argmax(1) == g).mean()))
        val_accs.append(bv)
        best_eps.append(be)
        if i == 0:
            history0 = hist

    probs = np.mean(all_probs, axis=0)
    pred = probs.argmax(1)
    acc = float((pred == g).mean())
    cm = confusion_matrix(g, pred, labels=list(range(n_classes)))

    return {
        "acc": acc,
        "seed_accs": seed_accs,
        "seed_mean": float(np.mean(seed_accs)),
        "seed_std": float(np.std(seed_accs)),
        "val_acc": float(np.mean(val_accs)),
        "best_epoch": best_eps,
        "n_train": len(tr_idx),
        "n_test": int(te.sum()),
        "history": history0,
        "confusion": cm.tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bci2a")
    ap.add_argument("--config", default="configs/bci2a.json")
    ap.add_argument("--subjects", default="1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ea", action="store_true",
                    help="欧氏对齐（每个会话单独白化，无标签，可用测试集）")
    ap.add_argument("--seeds", default="0", help="逗号分隔，如 0,1,2；多 seed 平均预测概率")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    tcfg = {**cfg["train"], **cfg["model"]}
    tcfg["model"] = cfg["model"]
    tcfg.setdefault("patience", 40)

    seeds = [int(s) for s in args.seeds.split(",")]
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data)
    subjects = list(range(1, 10)) if args.subjects == "all" else [int(s) for s in args.subjects.split(",")]

    tag = f"{cfg['model']['name']}{'_ea' if args.ea else ''}_{len(seeds)}seed"
    out = Path(args.out or Path(cfg["out_dir"]) / f"{tag}_{time.strftime('%m%d_%H%M')}")
    out.mkdir(parents=True, exist_ok=True)

    results = {}
    print(f"device={device}  model={cfg['model']['name']}  ea={args.ea}  seeds={seeds}")
    for s in subjects:
        X, y, sess = load_subject(data_dir, s)
        if args.ea:
            from align import align_sessions
            X = align_sessions(X, sess)
        r = run_subject(X, y, sess, tcfg, device, seeds)
        results[s] = r
        per = "/".join(f"{a:.3f}" for a in r["seed_accs"])
        print(f"  被试 {s}: 集成 {r['acc']:.3f}  (单种子 {per}, "
              f"均值 {r['seed_mean']:.3f}±{r['seed_std']:.3f})")

    accs = np.array([r["acc"] for r in results.values()])
    single = np.array([r["seed_mean"] for r in results.values()])
    print(f"\n集成平均 {accs.mean():.3f} ± {accs.std():.3f}   单种子平均 {single.mean():.3f}")
    print(f"最好 {accs.max():.3f}  最差 {accs.min():.3f}  （随机猜测 0.250）")

    (out / "results.json").write_text(
        json.dumps({"config": cfg, "ea": args.ea, "seeds": seeds,
                    "subjects": {str(k): v for k, v in results.items()},
                    "mean_acc": float(accs.mean()), "std_acc": float(accs.std()),
                    "mean_single_seed": float(single.mean())},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果 -> {out / 'results.json'}")
    print(f"下一步：python eval.py --run {out}")


if __name__ == "__main__":
    main()
