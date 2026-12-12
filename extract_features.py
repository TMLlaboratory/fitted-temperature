"""Build the frozen-feature caches used by the semi-synthetic experiments.

Run once from this directory before the scripts that train on frozen features
(b0_realfeature_validation, b1_honest_validation, b4_epoch_sweep_cifar100,
b7_column_anatomy, b14_teacher_temperature_sensitivity) and the raw-image CNN
experiment (b8_cnn_rawimage)::

    python extract_features.py

It writes

  results/real_cifar100/cache_resnet50/{train,test}_{feats,labels}.npy
  results/real_cifar10/cache_resnet50/{train,test}_{feats,labels}.npy
      ResNet-50 (torchvision, ImageNet1K_V2 weights), 2048-d avgpool features.
      Images are resized to 256, center-cropped to 224, and ImageNet-normalized.
  results/real_cifar100/cache/cifar100_mobilenet_{train,test}.npy
  results/real_cifar100/cache/cifar100_y_{train,test}.npy
      MobileNetV2 (Keras, ImageNet weights, input 96x96, global average
      pooling), 1280-d features. Used by the cross-backbone condition.

and, as a side effect of the Keras loaders, places the raw CIFAR-10/100 python
batches under ~/.keras/datasets, which b8_cnn_rawimage reads.

The scripts reduce the features with PCA themselves; nothing here is fitted to
labels. Extraction takes a few minutes per dataset on a GPU.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results"
DATA_ROOT = Path.home() / "datasets"


def resnet50_cache(name: str) -> None:
    import torch
    import torchvision.datasets as dsets
    import torchvision.models as models
    import torchvision.transforms as T

    out = ROOT / f"real_{name}" / "cache_resnet50"
    out.mkdir(parents=True, exist_ok=True)
    if all((out / f"{s}_{k}.npy").exists() for s in ("train", "test") for k in ("feats", "labels")):
        print(f"[{name}] ResNet-50 cache exists, skipping")
        return

    tf = T.Compose([
        T.Resize(256), T.CenterCrop(224), T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    cls = dsets.CIFAR100 if name == "cifar100" else dsets.CIFAR10
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Identity()
    model = model.to(device).eval()

    for split, train in (("train", True), ("test", False)):
        ds = cls(root=DATA_ROOT, train=train, download=True, transform=tf)
        loader = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=False,
                                             num_workers=min(4, os.cpu_count() or 1))
        feats, labels = [], []
        with torch.no_grad():
            for x, y in loader:
                feats.append(model(x.to(device)).cpu().numpy())
                labels.append(y.numpy())
        np.save(out / f"{split}_feats.npy", np.concatenate(feats))
        np.save(out / f"{split}_labels.npy", np.concatenate(labels))
        print(f"[{name}] {split}: {sum(len(f) for f in feats)} images")


def mobilenet_cache_cifar100() -> None:
    import tensorflow as tf
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    out = ROOT / "real_cifar100" / "cache"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "cifar100_mobilenet_train.npy").exists():
        print("[cifar100] MobileNetV2 cache exists, skipping")
        return

    (x_tr, y_tr), (x_te, y_te) = tf.keras.datasets.cifar100.load_data(label_mode="fine")
    backbone = MobileNetV2(input_shape=(96, 96, 3), include_top=False,
                           weights="imagenet", pooling="avg")

    def extract(images, batch_size=256):
        feats = []
        for i in range(0, len(images), batch_size):
            b = tf.image.resize(images[i:i + batch_size].astype("float32"), [96, 96]).numpy()
            feats.append(backbone(preprocess_input(b), training=False).numpy())
        return np.concatenate(feats)

    np.save(out / "cifar100_mobilenet_train.npy", extract(x_tr))
    np.save(out / "cifar100_mobilenet_test.npy", extract(x_te))
    np.save(out / "cifar100_y_train.npy", y_tr.flatten())
    np.save(out / "cifar100_y_test.npy", y_te.flatten())
    print("[cifar100] MobileNetV2 features saved")


def raw_cifar_for_cnn() -> None:
    """Download the raw CIFAR python batches into ~/.keras/datasets (read by b8)."""
    import tensorflow as tf
    tf.keras.datasets.cifar10.load_data()
    tf.keras.datasets.cifar100.load_data(label_mode="fine")


if __name__ == "__main__":
    resnet50_cache("cifar100")
    resnet50_cache("cifar10")
    mobilenet_cache_cifar100()
    raw_cifar_for_cnn()
