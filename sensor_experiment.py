"""RG3 우측 몰딩 공정 센서 36개 실험. Python 3.12, numpy/pandas/scikit-learn/torch.

python sensor_experiment.py --dataset "<df3·분할표가 있는 팀프로젝트 자료>" --output "<사이트 폴더>"
출력 data/sensor.js에는 추론에 필요한 숫자, 선택·시험 지표와 시험 제품 센서값을 담는다.
"""
import argparse
import json
from pathlib import Path
from build_dashboard import prepared_csv
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits
from torch import nn

SEED = 1234
SPLITS = {"random": "단순임의추출", "systematic": "계통추출", "stratified": "층화추출"}
METHODS = ("mean", "median", "tree", "linear")
MODELS = ("dt", "rf", "mlp")
FEATURES = [
    ("Injection_Time", "사출 시간", "s", "시간"),
    ("Filling_Time", "충진 시간", "s", "시간"),
    ("Plasticizing_Time", "가소화 시간", "s", "시간"),
    ("Cycle_Time", "사이클 시간", "s", "시간"),
    ("Clamp_Close_Time", "금형 닫힘 시간", "s", "시간"),
    ("Cushion_Position", "쿠션 위치", "mm", "위치·속도"),
    ("Switch_Over_Position", "보압 전환 위치", "mm", "위치·속도"),
    ("Plasticizing_Position", "가소화 위치", "mm", "위치·속도"),
    ("Max_Injection_Speed", "최대 사출 속도", "mm/s", "위치·속도"),
    ("Max_Screw_RPM", "최대 스크류 속도", "mm/s", "위치·속도"),
    ("Average_Screw_RPM", "평균 스크류 속도", "mm/s", "위치·속도"),
    ("Max_Injection_Pressure", "최대 사출 압력", "MPa", "압력"),
    ("Max_Switch_Over_Pressure", "최대 전환 압력", "MPa", "압력"),
    ("Max_Back_Pressure", "최대 배압", "MPa", "압력"),
    ("Average_Back_Pressure", "평균 배압", "MPa", "압력"),
    *[(f"Barrel_Temperature_{n}", f"배럴 온도 {n}", "°C", "온도") for n in range(1, 7)],
    ("Hopper_Temperature", "호퍼 온도", "°C", "온도"),
    ("Mold_Temperature_3", "금형 온도 3", "°C", "온도"),
    ("Mold_Temperature_4", "금형 온도 4", "°C", "온도"),
]


def tree_data(model, classification=False):
    """sklearn의 이진 트리를 기억 절약형 배열로 내보낸다. 각 행은 분기 또는 잎이다."""
    tree = model.tree_
    rows = []
    for i in range(tree.node_count):
        if tree.children_left[i] == -1:
            values = tree.value[i, 0]
            leaf = values[1] / values.sum() if classification else values[0]
            rows.append([float(leaf)])
        else:
            rows.append([int(tree.feature[i]), float(tree.threshold[i]),
                         int(tree.children_left[i]), int(tree.children_right[i])])
    return rows


class Imputer:
    """각 센서를 다른 관측 센서들로 예측한다. 예측한 값을 다른 열의 입력으로 전파하지 않는다."""
    def __init__(self, method):
        self.method = method
        self.rules = {}

    def fit(self, raw):
        self.fallback = np.nanmean(raw, axis=0) if self.method == "mean" else np.nanmedian(raw, axis=0)
        if not np.isfinite(self.fallback).all():
            raise ValueError("학습 구간에 관측값이 전혀 없는 센서가 있습니다.")
        if self.method in ("mean", "median"):
            return self
        # 새 제품에서 처음 결측이 생기는 열도 똑같은 규칙으로 처리한다.
        for j in range(raw.shape[1]):
            donors = raw[np.isfinite(raw[:, j])]
            cols = [k for k in range(raw.shape[1]) if k != j and len(np.unique(
                donors[np.isfinite(donors[:, k]), k])) > 1]
            if not cols or np.unique(donors[:, j]).size < 2:
                continue
            median = np.nanmedian(donors[:, cols], axis=0)
            x = np.where(np.isfinite(donors[:, cols]), donors[:, cols], median)
            model = (DecisionTreeRegressor(min_samples_leaf=3, random_state=42)
                     if self.method == "tree" else LinearRegression())
            self.rules[j] = (cols, median, model.fit(x, donors[:, j]))
        return self

    def transform(self, raw):
        filled = np.where(np.isfinite(raw), raw, self.fallback)
        for j, (cols, median, model) in self.rules.items():
            missing = np.isnan(raw[:, j])
            if missing.any():
                values = raw[missing][:, cols]
                filled[missing, j] = model.predict(np.where(np.isfinite(values), values, median))
        return filled

    def export(self):
        rules = {}
        for j, (cols, median, model) in self.rules.items():
            rule = {"cols": cols, "medians": median.tolist()}
            if self.method == "tree":
                rule["nodes"] = tree_data(model)
            else:
                rule.update(coef=model.coef_.tolist(), bias=float(model.intercept_))
            rules[j] = rule
        return {"fill": self.fallback.tolist(), "rules": rules}


def smote(x, y, seed):
    """표준화한 학습 제품 중 불량 최근접 이웃 최대 5개 사이를 선형 보간, 양·불 1:1."""
    minority = x[y == 1]
    extra = int((y == 0).sum()) - len(minority)
    if len(minority) < 2 or extra < 0:
        raise ValueError("불량이 두 건 이상이고 소수 클래스인 데이터가 필요합니다.")
    k = min(5, len(minority) - 1)
    neighbors = NearestNeighbors(n_neighbors=k).fit(minority).kneighbors(return_distance=False)
    rng = np.random.RandomState(seed)
    sources, offsets = np.divmod(rng.randint(len(minority) * k, size=extra), k)
    partners = neighbors[sources, offsets]
    weight = rng.uniform(size=(extra, 1))
    synthetic = minority[sources] + weight * (minority[partners] - minority[sources])
    return np.vstack((x, synthetic)), np.concatenate((y, np.ones(extra, dtype=y.dtype)))


def fit_preprocess(x_train, x_eval, y_train, method, seed):
    imputer = Imputer(method).fit(x_train)
    train = imputer.transform(x_train)
    scaler = StandardScaler().fit(train)
    x, y = smote(scaler.transform(train), y_train, seed)
    prep = imputer.export()
    prep.update(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist())
    return x, y, scaler.transform(imputer.transform(x_eval)), prep


def train_classifier(kind, x, y, evaluation, seed):
    if kind == "mlp":
        torch.manual_seed(seed)
        network = nn.Sequential(nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Linear(32, 16),
                                nn.ReLU(), nn.Linear(16, 1))
        tx = torch.as_tensor(x, dtype=torch.float32)
        ty = torch.as_tensor(y, dtype=torch.float32)
        optimizer = torch.optim.Adam(network.parameters(), lr=.01, weight_decay=.001)
        loss_fn = nn.BCEWithLogitsLoss()
        for _ in range(60):
            optimizer.zero_grad()
            loss = loss_fn(network(tx).flatten(), ty)
            loss.backward()
            optimizer.step()
        network.eval()
        with torch.no_grad():
            logits = network(torch.as_tensor(evaluation, dtype=torch.float32)).flatten()
            score = torch.sigmoid(logits).numpy().astype(float)
        layers = [{"weights": layer.weight.detach().tolist(), "bias": layer.bias.detach().tolist()}
                  for layer in network if isinstance(layer, nn.Linear)]
        return score, {"kind": kind, "layers": layers}
    model = (DecisionTreeClassifier(min_samples_leaf=3, random_state=seed) if kind == "dt" else
             RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=seed, n_jobs=1))
    model.fit(x, y)
    forest = [model] if kind == "dt" else model.estimators_
    return model.predict_proba(evaluation)[:, 1], {"kind": kind,
            "forest": [tree_data(tree, True) for tree in forest]}


def get_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    return float(thresholds[np.flatnonzero(f1 == max(f1))[-1]])


def run(dataset, output):
    raw_path = prepared_csv(dataset)
    df = pd.read_csv(raw_path, index_col="_id", na_values=["?", "--", "Na", "NONE"])
    splits = pd.read_csv(dataset / "RG3_RH_70대30_표본추출" / "제품ID_분할표.csv", index_col="_id")
    if not df.index.is_unique or not splits.index.is_unique or set(splits.index) != set(df.index):
        raise ValueError("원본과 분할표의 고유 ID가 일치하지 않습니다.")
    splits = splits.loc[df.index]
    if not df.PassOrFail.isin(["Y", "N"]).all() or not splits.PassOrFail.equals(df.PassOrFail):
        raise ValueError("원본과 분할표의 양불 판정이 일치하지 않습니다.")
    cols = [f[0] for f in FEATURES]
    raw = df[cols].to_numpy(dtype=np.float32).astype(np.float64)
    if np.isinf(raw).any() or np.isnan(raw).all(axis=1).any():
        raise ValueError("무한 센서값 또는 24개 센서가 모두 빈 행이 있습니다.")
    y = df.PassOrFail.eq("N").to_numpy(dtype=int)
    all_test = np.zeros(len(df), dtype=bool)
    runs, exported, transforms = [], {}, {}
    torch.set_num_threads(1)
    for split, column in SPLITS.items():
        if not splits[column].isin(["train", "test"]).all():
            raise ValueError("분할표 값은 train 또는 test여야 합니다.")
        train = np.flatnonzero(splits[column].eq("train"))
        test = np.flatnonzero(splits[column].eq("test"))
        all_test[test] = True
        if len(np.unique(y[test])) != 2 or np.bincount(y[train], minlength=2).min() < 4:
            raise ValueError("학습/시험 분할의 양품 및 불량 수를 확인하세요.")
        validation = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED).split(train, y[train]))
        for method in METHODS:
            oof = {name: np.zeros(len(train)) for name in MODELS}
            for fold, (fit, valid) in enumerate(validation):
                x, target, x_val, _ = fit_preprocess(raw[train[fit]], raw[train[valid]], y[train[fit]],
                                                      method, SEED + fold)
                for name in MODELS:
                    oof[name][valid], _ = train_classifier(name, x, target, x_val, SEED + fold)
            x, target, x_test, prep = fit_preprocess(raw[train], raw[test], y[train], method, SEED)
            prep_key = f"{method}|{split}"
            transforms[prep_key] = prep
            for name in MODELS:
                threshold = get_threshold(y[train], oof[name])
                scores, predictor = train_classifier(name, x, target, x_test, SEED)
                predictor.update(prepKey=prep_key, threshold=threshold)
                exported[f"{prep_key}|{name}"] = predictor
                runs.append({"imputer": method, "split": split, "model": name,
                    "ap": float(average_precision_score(y[train], oof[name])), "threshold": threshold,
                    "ids": df.index[test].tolist(), "truth": y[test].tolist(), "scores": scores.tolist(),
                    "pred": (scores >= threshold).astype(int).tolist()})
            print(f"{split} / {method} 완료", flush=True)
    products = {df.index[i]: [None if np.isnan(x) else float(x) for x in raw[i]] for i in np.flatnonzero(all_test)}
    features = [{"key": key, "label": label, "unit": unit, "group": group,
                 "min": float(np.nanmin(raw[:, j])), "max": float(np.nanmax(raw[:, j])),
                 "median": float(np.nanmedian(raw[:, j]))}
                for j, (key, label, unit, group) in enumerate(FEATURES)]
    bundle = {"features": features, "runs": runs, "products": products, "models": exported, "preprocessors": transforms}
    dest = output / "data" / "sensor.js"
    dest.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=dest.parent, suffix=".tmp", delete=False) as h:
        h.write("window.RG3_SENSOR=")
        json.dump(bundle, h, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        h.write(";\n")
        tmp = Path(h.name)
    tmp.replace(dest)
    return bundle


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, required=True)
    cli.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        run(args.dataset, args.output)
