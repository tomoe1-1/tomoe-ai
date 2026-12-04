"""Vision page-classifier training (phase 1 of the vision line).

Trains a small CNN to predict the OAS `page` class from a screenshot, to
replace/augment the symbolic `page` feature that fails on skins/popups.

Environment: run under vision/.venv (see _setup_env.ps1). Data layout per
LABELING.md: datasets/screenshots/{train,val}/<page_class>/*.png

Usage:
    vision/.venv/Scripts/python.exe vision/train_classifier.py \
        --data datasets/screenshots --epochs 20 --batch 16 --size 640
Outputs:
    vision/page_classifier.pt  (state_dict) + vision/page_classes.json
"""
import json
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8", newline="\n")


def main(argv) -> int:
    data = WORKSPACE / "datasets" / "screenshots"
    epochs, batch, size = 20, 16, 640
    if "--data" in argv:
        data = Path(argv[argv.index("--data") + 1])
    if "--epochs" in argv:
        epochs = int(argv[argv.index("--epochs") + 1])
    if "--batch" in argv:
        batch = int(argv[argv.index("--batch") + 1])
    if "--size" in argv:
        size = int(argv[argv.index("--size") + 1])

    train_dir = data / "train"
    val_dir = data / "val"
    if not train_dir.exists():
        print(f"缺少训练数据: {train_dir}")
        print("请先按 LABELING.md 用 collect_screens.py 采集并标注截图。")
        return 2

    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader
        from torchvision import datasets, transforms, models
    except ImportError as e:
        print(f"依赖未安装: {e}\n请先运行 powershell -File vision/_setup_env.ps1")
        return 3

    print(f"torch {torch.__version__}  cuda={torch.cuda.is_available()}")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    print(f"{len(classes)} 页面类别: {classes[:12]}{'...' if len(classes) > 12 else ''}")

    tfm = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train_ds = datasets.ImageFolder(train_dir, tfm)
    val_ds = datasets.ImageFolder(val_dir, tfm) if val_dir.exists() else None
    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=batch, num_workers=0) if val_ds else None

    # 轻量迁移学习：MobileNetV3 small，适配 8GB 显存
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    crit = nn.CrossEntropyLoss()

    print(f"training {epochs} epochs on {device}...")
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item()
        line = f"epoch {ep+1}/{epochs} train_loss={tot/len(train_dl):.4f}"
        if val_dl:
            model.eval()
            cor = tot_v = 0
            with torch.no_grad():
                for x, y in val_dl:
                    x, y = x.to(device), y.to(device)
                    cor += (model(x).argmax(1) == y).sum().item()
                    tot_v += y.size(0)
            line += f" val_acc={cor/tot_v*100:.1f}%"
        print(line)

    out = WORKSPACE / "vision" / "page_classifier.pt"
    torch.save(model.state_dict(), out)
    (WORKSPACE / "vision" / "page_classes.json").write_text(
        json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {out}  ({len(classes)} classes)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
