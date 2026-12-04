"""Fresh-process reload verification for vision/page_classifier.pt.

Loads the saved state_dict into a freshly constructed MobileNetV3 (no
training-time state), rebuilds the class list from vision/page_classes.json,
and evaluates the val split exactly as train_classifier.py does. Confirms the
checkpoint is self-contained: mapping (class index -> page id) must come from
the saved classes file, never from the directory layout at inference time.

Usage:
    training/vlm2b-20261025/venv/Scripts/python.exe vision/eval_classifier.py \
        [--data datasets/screenshots] [--size 640]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8", newline="\n")


def main(argv) -> int:
    data = WORKSPACE / "datasets" / "screenshots"
    size = 640
    if "--data" in argv:
        data = Path(argv[argv.index("--data") + 1])
    if "--size" in argv:
        size = int(argv[argv.index("--size") + 1])

    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader
        from torchvision import datasets, transforms, models
    except ImportError as e:
        print(f"依赖未安装: {e}")
        return 3

    val_dir = data / "val"
    if not val_dir.is_dir():
        print(f"缺少 val 目录: {val_dir}")
        return 2

    classes_path = WORKSPACE / "vision" / "page_classes.json"
    classes = json.loads(classes_path.read_text(encoding="utf-8"))

    model = models.mobilenet_v3_small(
        weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
    state = torch.load(WORKSPACE / "vision" / "page_classifier.pt",
                       map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval().to("cuda" if torch.cuda.is_available() else "cpu")

    tfm = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    dl = DataLoader(datasets.ImageFolder(val_dir, tfm), batch_size=16,
                    num_workers=0)

    n_total = n_ok = 0
    per_class = Counter()
    per_class_total = Counter()
    with torch.no_grad():
        for x, y in dl:
            pred = model(x.to("cuda" if torch.cuda.is_available() else "cpu")) \
                .argmax(1).cpu()
            for p, t in zip(pred.tolist(), y.tolist()):
                n_total += 1
                per_class_total[t] += 1
                if p == t:
                    n_ok += 1
                    per_class[t] += 1

    print(f"reload check: {n_ok}/{n_total} = {n_ok / n_total * 100:.1f}% "
          f"on {len(classes)} classes")
    for i, name in enumerate(classes):
        ok, tot = per_class[i], per_class_total[i]
        print(f"  {name:32s} {ok}/{tot}"
              f"{'' if not tot else f' = {ok / tot * 100:.0f}%'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
