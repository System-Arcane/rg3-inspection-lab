"""RG3 합성 검사 이미지의 제품 단위 분할, ROI, MLP·CNN 학습 및 시험 결과 내보내기.

python vision_experiment.py --dataset "팀프로젝트 자료" --output .
"""
import argparse
import json
from pathlib import Path
from build_dashboard import prepared_csv

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import torch
from torch import nn
from torch.nn import functional as F


SHAPE = (160, 128)
BATCH = 48
EPOCHS = 12
SEED = 1234
SPLITS = {"random": "단순임의추출", "systematic": "계통추출", "stratified": "층화추출"}


def read_manifest(dataset):
    table = pd.read_csv(prepared_csv(dataset), index_col="_id",
                        usecols=["_id", "image_path", "PassOrFail", "Reason"])
    groups = pd.read_csv(dataset / "RG3_RH_70대30_표본추출" / "제품ID_분할표.csv", index_col="_id")
    if not table.index.is_unique or not groups.index.is_unique or set(table.index) != set(groups.index):
        raise ValueError("제품 ID의 누락 또는 중복이 있습니다.")
    groups = groups.loc[table.index]
    if not table.PassOrFail.isin(["Y", "N"]).all() or not groups.PassOrFail.equals(table.PassOrFail):
        raise ValueError("같은 제품 ID의 검사 기록을 확인하세요.")
    if not groups[list(SPLITS.values())].isin(["train", "test"]).all().all():
        raise ValueError("매핑표의 분할 값은 train 또는 test여야 합니다.")
    return table, groups


def product_roi(rgb):
    """밝은 검사 배경과 어두운 몰딩을 구분하여 모든 전경을 감싼다. 양불 기록은 읽지 않는다."""
    width, height = rgb.size
    gray = rgb.convert("L")
    bounds = gray.point(lambda value: 255 if value < 155 else 0).getbbox()
    if bounds is None:
        return rgb
    x0, y0, x1, y1 = bounds
    # 카메라의 기울기와 얇은 끝단의 안티앨리어싱까지 보존하도록 긴 변의 5%를 남긴다.
    margin = max(8, int(np.ceil(0.05 * max(x1 - x0, y1 - y0))))
    region = (max(0, x0 - margin), max(0, y0 - margin),
              min(width, x1 + margin), min(height, y1 + margin))
    return rgb.crop(region)


def read_images(table, groups, dataset, output):
    views = np.empty((len(table), 3, SHAPE[1], SHAPE[0]), dtype=np.uint8)
    records = {}
    test_union = groups[list(SPLITS.values())].eq("test").any(axis=1)
    directory = output / "assets" / "products"
    directory.mkdir(parents=True, exist_ok=True)
    for i, (uid, row) in enumerate(table.iterrows()):
        path = dataset / row.image_path
        if path.stem != uid:
            raise ValueError(f"사진 파일명과 제품 ID 불일치: {uid}")
        with Image.open(path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            roi = product_roi(rgb)
            padded = ImageOps.pad(roi, SHAPE, method=Image.Resampling.LANCZOS, color=(239, 239, 239))
            views[i] = np.asarray(padded).transpose(2, 0, 1)
            if test_union.iloc[i]:
                filename = f"{i+1:03d}.webp"
                # 사람이 검토하는 사진은 ROI의 실제 주변부와 끝단을 함께 볼 수 있게 원본 비율로 제공한다.
                rgb.thumbnail((960, 768), Image.Resampling.LANCZOS)
                rgb.save(directory / filename, "WEBP", quality=90, method=3)
                records[uid] = {"number": i+1, "reason": row.Reason, "image": f"assets/products/{filename}"}
    return torch.from_numpy(views), records


def make_model(name):
    if name == "mlp":
        return nn.Sequential(nn.Flatten(), nn.Linear(3 * SHAPE[0] * SHAPE[1], 24), nn.ReLU(), nn.Linear(24, 1))
    if name == "cnn":
        return nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 12, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(12, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveMaxPool2d((3, 4)),
            nn.Flatten(), nn.Linear(192, 16), nn.ReLU(), nn.Linear(16, 1),
        )
    raise ValueError(name)


def epoch_rows(positive, negative, generator):
    """모든 양품·불량 원본을 1회 포함한 뒤 부족한 불량만 복원추출한다."""
    extra = len(negative) - len(positive)
    if extra < 0 or len(positive) == 0:
        raise ValueError("불량이 적어도 1개이고 양품보다 적은 데이터가 필요합니다.")
    repeated = positive[torch.randint(len(positive), (extra,), generator=generator)]
    rows = torch.cat([negative, positive, repeated])
    return rows[torch.randperm(len(rows), generator=generator)]


def augment(batch, generator):
    height, width = batch.shape[-2:]
    random = 2 * torch.rand(len(batch), 4, generator=generator) - 1
    angle = torch.deg2rad(2 * random[:, 0])
    scale = 1 + .03 * random[:, 1]
    dx, dy = .025 * random[:, 2], .025 * random[:, 3]
    c, s = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.zeros(len(batch), 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = c, s * height / width
    theta[:, 1, 0], theta[:, 1, 1] = -s * width / height, c
    theta[:, 0, 2] = -theta[:, 0, 0] * dx - theta[:, 0, 1] * dy
    theta[:, 1, 2] = -theta[:, 1, 0] * dx - theta[:, 1, 1] * dy
    grid = F.affine_grid(theta, batch.shape, align_corners=False)
    return F.grid_sample(batch, grid, padding_mode="border", align_corners=False)


def fit_scores(images, y, fit, evaluation, model_name, seed, region_effects=None, defect_regions=None,
               pixel_order=None, error_mask_counts=None, threshold=None, translation_check=None):
    if np.intersect1d(fit, evaluation).size:
        raise ValueError("학습/평가 제품 ID가 겹칩니다.")
    torch.manual_seed(seed)
    model = make_model(model_name)
    if model_name == "cnn":
        model.to(memory_format=torch.channels_last)
    fit = torch.as_tensor(fit)
    evaluation = torch.as_tensor(evaluation)
    labels = y[fit]
    fit_values = images[fit].float().div_(255)
    variance, mean = torch.var_mean(fit_values, dim=(0, 2, 3), correction=0, keepdim=True)
    std = variance.sqrt().clamp_min_(1e-6)
    fit_values.sub_(mean).div_(std)
    positive = torch.nonzero(labels == 1, as_tuple=True)[0]
    negative = torch.nonzero(labels == 0, as_tuple=True)[0]
    sampler = torch.Generator().manual_seed(seed + 1)
    transforms = torch.Generator().manual_seed(seed + 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0001 if model_name == "mlp" else .001,
                                  weight_decay=.001)
    criterion = nn.BCEWithLogitsLoss()

    def classify(batch):
        if pixel_order is not None:
            # The same permutation moves complete RGB pixels in every augmented or test image.
            batch = batch.flatten(2).index_select(2, pixel_order).reshape_as(batch)
        if model_name == "cnn":
            batch = batch.contiguous(memory_format=torch.channels_last)
        return model(batch).flatten()

    model.train()
    for _ in range(EPOCHS):
        for indexes in epoch_rows(positive, negative, sampler).split(BATCH):
            inputs = augment(fit_values[indexes], transforms)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(classify(inputs), labels[indexes])
            loss.backward()
            optimizer.step()
    model.eval()
    scores = []
    # 고정된 시험 모델에서만 입력 영역을 가린 뒤 점수 변화를 측정한다.
    # 모델과 문턱 선택에는 이 값을 사용하지 않는다.
    changes = np.zeros((3, 4)) if any(a is not None for a in (region_effects, defect_regions, error_mask_counts)) else None
    if (error_mask_counts is not None or translation_check is not None) and threshold is None:
        raise ValueError("영상 변경 전후 판정을 비교할 검증 기준이 필요합니다.")
    flips = np.zeros((2, 12), dtype=int)
    with torch.inference_mode():
        for indexes in evaluation.split(BATCH):
            inputs = images[indexes].float().div_(255).sub_(mean).div_(std)
            original = classify(inputs).sigmoid()
            scores.append(original.numpy())
            if translation_check is not None:
                # Move the test photo two pixels horizontally in each direction. Replicate
                # the edge pixels so the new border does not introduce a black stripe.
                margin = 2
                padded = F.pad(inputs, (margin, margin, 0, 0), mode="replicate")
                width = inputs.shape[-1]
                left = classify(padded[..., 2*margin:2*margin+width]).sigmoid() >= threshold
                right = classify(padded[..., :width]).sigmoid() >= threshold
                predicted = original >= threshold
                changed = (left != predicted) | (right != predicted)
                good = y[indexes] == 0
                translation_check["pixels"] = margin
                for key, mask in (("changed", changed), ("goodsChanged", good & changed),
                                  ("falseAlarmsCleared", good & predicted & changed)):
                    translation_check[key] = translation_check.get(key, 0) + int(mask.sum())
            if changes is not None:
                height, width = inputs.shape[-2:]
                defective = y[indexes].bool()
                defect_keys = indexes[defective].tolist() if defect_regions is not None else []
                for row, col in np.ndindex(changes.shape):
                    masked = inputs.clone()
                    masked[:, :, row*height//3:(row+1)*height//3, col*width//4:(col+1)*width//4] = 0
                    masked_scores = classify(masked).sigmoid()
                    distance = (masked_scores - original).abs()
                    changes[row, col] += distance.sum().item()
                    if error_mask_counts is not None:
                        before, after = original >= threshold, masked_scores >= threshold
                        flips[0, row*4+col] += int((~defective & before & ~after).sum())
                        flips[1, row*4+col] += int((defective & ~before & after).sum())
                    if defect_keys:
                        for key, score in zip(defect_keys, masked_scores[defective].tolist()):
                            defect_regions.setdefault(key, []).append(score)
    if region_effects is not None:
        region_effects.extend((changes / len(evaluation)).tolist())
    if error_mask_counts is not None:
        error_mask_counts.update(fpToGood=flips[0].tolist(), fnToFail=flips[1].tolist())
    return np.concatenate(scores)


def spatial_control(images, target, groups, runs):
    """같은 CNN에 픽셀 배치만 바꾼 뒤, 같은 시험 제품의 임계값 독립적 판별력을 비교한다."""
    order = torch.randperm(images.shape[-2] * images.shape[-1], generator=torch.Generator().manual_seed(SEED))
    comparison = {}
    for split, column in SPLITS.items():
        train = np.flatnonzero(groups[column].eq("train"))
        test = np.flatnonzero(groups[column].eq("test"))
        original = next(r for r in runs if r["split"] == split and r["model"] == "cnn")
        if original["ids"] != groups.index[test].tolist() or original["truth"] != target[test].int().tolist():
            raise ValueError("CNN 대조 실험의 시험 ID 또는 양불 라벨이 일치하지 않습니다.")
        scores = fit_scores(images, target, train, test, "cnn", SEED, pixel_order=order)
        comparison[split] = {"originalAuc": float(roc_auc_score(original["truth"], original["scores"])),
                             "permutedAuc": float(roc_auc_score(original["truth"], scores)),
                             "permutedScores": scores.tolist()}
        print(f"{split} CNN AUC: original={comparison[split]['originalAuc']:.3f}, "
              f"permuted={comparison[split]['permutedAuc']:.3f}", flush=True)
    return {"permutationSeed": SEED, "splits": comparison}


def choose_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denominator,
                   out=np.zeros_like(denominator), where=denominator > 0)
    # 검증 F1 동점이면 큰 문턱으로 고정한다.
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def run(dataset, output):
    dataset, output = Path(dataset), Path(output)
    table, groups = read_manifest(dataset)
    images, products = read_images(table, groups, dataset, output)
    labels = table.PassOrFail.eq("N").to_numpy().astype(int)
    target = torch.as_tensor(labels, dtype=torch.float32)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    runs = []
    for split, column in SPLITS.items():
        train = np.flatnonzero(groups[column].eq("train"))
        test = np.flatnonzero(groups[column].eq("test"))
        splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
        for name in ("mlp", "cnn"):
            oof = np.full(len(train), np.nan)
            for fold, (fit, val) in enumerate(splitter.split(train, labels[train])):
                oof[val] = fit_scores(images, target, train[fit], train[val], name, SEED + fold)
            if not np.isfinite(oof).all():
                raise ValueError("검증 점수에 누락 또는 무한값이 있습니다.")
            threshold = choose_threshold(labels[train], oof)
            ap = float(average_precision_score(labels[train], oof))
            effects, masked_defects, flips, translated = [], {}, {}, {}
            scores = fit_scores(images, target, train, test, name, SEED, region_effects=effects,
                                defect_regions=masked_defects, error_mask_counts=flips, threshold=threshold,
                                translation_check=translated)
            pred = (scores >= threshold).astype(int)
            runs.append({"split": split, "model": name, "ap": ap, "threshold": threshold,
                         "ids": table.index[test].tolist(), "truth": labels[test].tolist(),
                         "scores": scores.tolist(), "pred": pred.tolist(), "regionEffects": effects, "errorMaskCounts": flips,
                         "translationCheck": translated,
                         "defectRegionScores": {table.index[k]: v for k, v in masked_defects.items()}})
            print(f"{split} {name}: AP(val)={ap:.3f} TP={int((pred*labels[test]).sum())}"
                  f" FP={int((pred*(1-labels[test])).sum())}", flush=True)
    payload = {"runs": runs, "products": products, "spatialControl": spatial_control(images, target, groups, runs),
               "protocol": {"width": SHAPE[0], "height": SHAPE[1], "epochs": EPOCHS,
                            "oofFolds": 3, "threshold": "OOF F1 maximum; larger threshold on ties",
                            "sampling": "all good images once; defects oversampled to same count",
                            "roi": "gray < 155 foreground bounding box + 5% longest edge margin"}}
    destination = output / "data" / "vision.js"
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = destination.with_suffix(".tmp")
    stage.write_text("window.RG3_VISION=" + json.dumps(payload, ensure_ascii=False, allow_nan=False,
                                                       separators=(",", ":")) + ";\n", encoding="utf-8")
    stage.replace(destination)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    run(args.dataset, args.output)
