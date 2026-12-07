"""环境体检：确认 EEG 工具链和显卡都可用。

    python check_env.py
"""

from __future__ import annotations

import sys


def main() -> int:
    print(f"python  {sys.version.split()[0]}")

    ok = True
    for name in ("numpy", "scipy", "sklearn", "mne", "moabb", "torch"):
        try:
            mod = __import__(name)
            print(f"{name:8s} {getattr(mod, '__version__', '?')}")
        except Exception as e:  # noqa: BLE001
            print(f"{name:8s} [缺失] {e}")
            ok = False

    try:
        import torch

        print(f"cuda    {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"gpu     {torch.cuda.get_device_name(0)}")
            free, total = torch.cuda.mem_get_info()
            print(f"vram    {total / 1e9:.1f} GB (空闲 {free / 1e9:.1f} GB)")
    except Exception:
        pass

    if not ok:
        print("\n装依赖：pip install mne moabb scikit-learn")
        return 1
    print("\n[OK] 下一步：python prepare_data.py --subjects 1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
