"""AI 응용제조 3팀. RG3 우측 몰딩 텍스트 36조합·이미지 6조합을 학습해 발표 HTML을 만든다.

실행: python rg3_experiment.py --dataset "팀프로젝트 자료" --output "발표사이트"
필요 패키지: numpy pandas scikit-learn scipy torch Pillow threadpoolctl
웹 화면 리소스만 파일 끝에 압축되어 있다. 두 모델의 실제 Python 학습 코드는 아래에 있다.
"""


import argparse
import base64
import html
import json
import mimetypes
import re
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OFFLINE = "발표용_오프라인.html"


def ensure_split_manifest(dataset):
    """df3에서 세 분할을 재현한다. 기존 분할표가 있으면 제품별 배정을 검증한다."""
    from math import ceil
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split

    source = dataset / "labeled_data_v4_261129_RG3_RH_df3.csv"
    frame = pd.read_csv(source, usecols=["_id", "TimeStamp", "image_path", "PassOrFail"])
    if not frame._id.is_unique or not frame.PassOrFail.isin(["Y", "N"]).all():
        raise ValueError("제품 ID와 합불 라벨을 확인하세요.")
    count = len(frame)
    n_test = ceil(count * 0.30)
    seed = 1234
    _, simple = train_test_split(frame.index, test_size=n_test, random_state=seed)
    _, stratified = train_test_split(frame.index, test_size=n_test, random_state=seed, stratify=frame.PassOrFail)
    ordered = frame.assign(TimeStamp=pd.to_datetime(frame.TimeStamp, errors="raise")).sort_values(["TimeStamp", "_id"]).index
    start = np.random.default_rng(seed).integers(count)
    systematic = ordered.take((np.arange(n_test) * count + start) // n_test)
    columns = {"단순임의추출": simple, "계통추출": systematic, "층화추출": stratified}
    for name, indices in columns.items():
        frame[name] = np.where(frame.index.isin(indices), "test", "train")
    path = dataset / "RG3_RH_70대30_표본추출" / "제품ID_분할표.csv"
    if path.exists():
        original = pd.read_csv(path).set_index("_id")
        reconstructed = frame.set_index("_id").loc[:, list(columns)].sort_index()
        if not reconstructed.equals(original.loc[:, list(columns)].sort_index()):
            raise ValueError("기존 분할표와 df3에서 재현한 분할 결과가 다릅니다.")
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def read_dataset_script(path):
    text = path.read_text(encoding="utf-8-sig").strip()
    return json.loads(text.split("=", 1)[1].strip().removesuffix(";").strip())


def validate(site):
    sensor = read_dataset_script(site / "data" / "sensor.js")
    vision = read_dataset_script(site / "data" / "vision.js")
    analysis = read_dataset_script(site / "data" / "analysis.js")
    if len(sensor["features"]) != 24:
        raise ValueError("센서 24개가 필요합니다.")
    imp = ("mean", "median", "tree", "linear")
    splits = ("random", "systematic", "stratified")
    expected_s = {(i, s, m) for i in imp for s in splits for m in ("dt", "rf", "mlp")}
    expected_v = {(s, m) for s in splits for m in ("mlp", "cnn")}
    got_s = [(r["imputer"], r["split"], r["model"]) for r in sensor["runs"]]
    got_v = [(r["split"], r["model"]) for r in vision["runs"]]
    if len(got_s) != len(expected_s) or set(got_s) != expected_s or len(got_v) != len(expected_v) or set(got_v) != expected_v:
        raise ValueError("필요한 센서 36개 또는 이미지 6개 조합이 누락됐습니다.")
    cohorts = {}
    defect_count = {"random": 5, "systematic": 7, "stratified": 8}
    for r in [*sensor["runs"], *vision["runs"]]:
        if not (len(r["ids"]) == len(r["truth"]) == len(r["scores"]) == len(r["pred"]) == 178):
            raise ValueError("시험 결과 개수가 맞지 않습니다.")
        truth = dict(zip(r["ids"], r["truth"]))
        if len(truth) != 178 or sum(truth.values()) != defect_count[r["split"]] or set(truth.values()) != {0, 1}:
            raise ValueError("시험 제품 ID 또는 불량 수가 다릅니다.")
        if truth != cohorts.setdefault(r["split"], truth):
            raise ValueError("입력 방식별로 짝지어진 제품 ID·양불 판정이 다릅니다.")
        if not all(0 <= v <= 1 for v in r["scores"]) or set(r["pred"]) - {0, 1}:
            raise ValueError("예측 점수 또는 합불 값이 유효하지 않습니다.")
        key = "|".join([r.get("imputer", "image"), r["split"], r["model"]])
        expected = {k: 0 for k in ("tp", "fp", "fn", "tn")}
        for y, p in zip(r["truth"], r["pred"]):
            expected[(("tn", "fp"), ("fn", "tp"))[y][p]] += 1
        entry = analysis["runs"][key]
        if entry["counts"] != expected:
            raise ValueError(f"시험 집계와 결과 해석이 다릅니다: {key}")
        if "trainingFit" in entry:
            fit = entry["trainingFit"]
            good = analysis["overview"]["pass"] - expected["tn"] - expected["fp"]
            bad = analysis["overview"]["fail"] - expected["tp"] - expected["fn"]
            trained = fit["counts"]
            if (trained["tp"] + trained["fn"] != bad or trained["tn"] + trained["fp"] != good
                    or not all(0 <= auc <= 1 for auc in (fit["rocAuc"], entry["validationRocAuc"], entry["testRocAuc"]))):
                raise ValueError(f"학습 원본 집계 또는 ROC AUC가 유효하지 않습니다: {key}")
        if "imputer" not in r and (len(r["regionEffects"]) != 3 or any(
                len(row) != 4 or not all(0 <= value <= 1 for value in row) for row in r["regionEffects"])):
            raise ValueError(f"이미지 구역별 점수 변화가 유효하지 않습니다: {key}")
        if "defectRegionScores" in r:
            masked = r["defectRegionScores"]
            if set(masked) != {uid for uid, y in truth.items() if y} or any(
                    len(scores) != 12 or not all(0 <= s <= 1 for s in scores) for scores in masked.values()):
                raise ValueError(f"불량 제품과 12개 이미지 구역의 점수를 확인하세요: {key}")
    spatial = vision["spatialControl"]["splits"]
    if set(spatial) != set(splits):
        raise ValueError("CNN 픽셀 배치 대조 실험의 추출 방식을 확인하세요.")
    for split, cohort in cohorts.items():
        control = spatial[split]
        if (len(control["permutedScores"]) != len(cohort) or
                not all(0 <= x <= 1 for x in [control["originalAuc"], control["permutedAuc"], *control["permutedScores"]])):
            raise ValueError(f"CNN 픽셀 배치 대조 실험의 시험 결과가 유효하지 않습니다: {split}")
        outside = analysis["outsideTrainingRange"][split]
        if len(outside) != len(set(outside)) or not set(outside).issubset(cohort):
            raise ValueError(f"학습 범위를 벗어난 제품이 시험 ID와 일치하지 않습니다: {split}")
        for uid in cohort:
            pic = site / vision["products"][uid]["image"]
            if not pic.is_file() or len(sensor["products"][uid]) != 24:
                raise ValueError(f"제품 데이터 또는 이미지 누락: {uid}")
    return sensor, vision


def offline_html(site):
    """상대 경로 사진·JS·CSS를 내장해 네트워크 없이 열리는 HTML 한 장을 만든다."""
    @lru_cache(maxsize=None)
    def data_url(rel):
        path = site / rel
        mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        return "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode("ascii")

    asset_pattern = re.compile(r"""(?P<q>["'])(?:\./)?(?P<path>assets/[\w./%-]+\.(?:webp|png|jpe?g|svg|woff2?))(?P=q)""", re.I)
    def local_assets(content):
        return asset_pattern.sub(lambda m: m["q"] + data_url(m["path"]) + m["q"], content)

    page = (site / "index.html").read_text(encoding="utf-8")
    scripts = []
    def collect_script(match):
        src = html.unescape(match["path"]).removeprefix("./")
        source = (site / src).read_text(encoding="utf-8-sig")
        source = local_assets(source).replace("</script", "<\\/script")
        scripts.append("<script>\n" + source + "\n</script>")
        return ""

    page = re.sub(r"""<script\b[^>]*?\bsrc=["'](?P<path>[^"'?#]+)(?:\?[^"']*)?["'][^>]*>\s*</script>""", collect_script, page, flags=re.I)
    def stylesheet(match):
        css = (site / match["path"]).read_text(encoding="utf-8")
        return "<style>\n" + local_assets(css) + "\n</style>"

    page = re.sub(r"""<link\b[^>]*?href=["'](?P<path>[^"'?#]+\.css)(?:\?[^"']*)?["'][^>]*>""", stylesheet, page, flags=re.I)
    page = local_assets(page)
    if (site / "rg3_experiment.py").is_file():
        page = re.sub(r'href="rg3_experiment\.py(?:\?[^"]*)?"',
                      lambda _: 'href="' + data_url("rg3_experiment.py") + '"', page)
    page = page.replace("</body>", "\n".join(scripts) + "\n</body>")
    target = site / OFFLINE
    target.write_text(page, encoding="utf-8")
    return target




def train_sensor_models(dataset, output):
    """RG3 우측 몰딩 공정 센서 36개 실험. Python 3.12, numpy/pandas/scikit-learn/torch.

    python sensor_experiment.py --dataset "<df3·분할표가 있는 팀프로젝트 자료>" --output "<사이트 폴더>"
    출력 data/sensor.js에는 추론에 필요한 숫자, 선택·시험 지표와 시험 제품 센서값을 담는다.
    """
    import argparse
    import json
    from pathlib import Path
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
        raw_path = dataset / "labeled_data_v4_261129_RG3_RH_df3.csv"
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
    from types import SimpleNamespace
    with threadpool_limits(limits=1):
        run(dataset, output)
    return SimpleNamespace(**locals())


def train_image_models(dataset, output):
    """RG3 합성 검사 이미지의 제품 단위 분할, ROI, MLP·CNN 학습 및 시험 결과 내보내기.

    python vision_experiment.py --dataset "팀프로젝트 자료" --output .
    """
    import argparse
    import json
    from pathlib import Path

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
        table = pd.read_csv(dataset / "labeled_data_v4_261129_RG3_RH_df3.csv", index_col="_id",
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
                    records[uid] = {"reason": row.Reason, "image": f"assets/products/{filename}"}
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
                   pixel_order=None):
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
        changes = np.zeros((3, 4)) if region_effects is not None or defect_regions is not None else None
        with torch.inference_mode():
            for indexes in evaluation.split(BATCH):
                inputs = images[indexes].float().div_(255).sub_(mean).div_(std)
                original = classify(inputs).sigmoid()
                scores.append(original.numpy())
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
                        if defect_keys:
                            for key, score in zip(defect_keys, masked_scores[defective].tolist()):
                                defect_regions.setdefault(key, []).append(score)
        if region_effects is not None:
            region_effects.extend((changes / len(evaluation)).tolist())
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
                effects, masked_defects = [], {}
                scores = fit_scores(images, target, train, test, name, SEED, region_effects=effects,
                                    defect_regions=masked_defects)
                pred = (scores >= threshold).astype(int)
                runs.append({"split": split, "model": name, "ap": ap, "threshold": threshold,
                             "ids": table.index[test].tolist(), "truth": labels[test].tolist(),
                             "scores": scores.tolist(), "pred": pred.tolist(), "regionEffects": effects,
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
    return run(dataset, output)


def build_interpretation(dataset, output, sensor_api):
    """RG3 모델별 검증 변수 중요도와 시험 오류 분포를 data/analysis.js에 기록한다."""
    import argparse
    import json
    from pathlib import Path
    from tempfile import NamedTemporaryFile

    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from threadpoolctl import threadpool_limits

    REPEATS = 3
    RECALL_TARGET = 0.8


    def load_bundle(path):
        text = path.read_text(encoding="utf-8-sig").strip()
        return json.loads(text.split("=", 1)[1].removesuffix(";"))


    def counts(y, prediction):
        y = np.asarray(y, dtype=bool)
        prediction = np.asarray(prediction, dtype=bool)
        return {"tp": int(np.sum(y & prediction)), "fp": int(np.sum(~y & prediction)),
                "fn": int(np.sum(y & ~prediction)), "tn": int(np.sum(~y & ~prediction))}


    def describe_test(run, df, missing):
        rows = df.loc[run["ids"]]
        y = rows.PassOrFail.eq("N").to_numpy()
        if not np.array_equal(y, run["truth"]):
            raise ValueError("시험 판정과 예측의 제품 ID가 일치하지 않습니다.")
        pred = np.asarray(run["pred"], dtype=bool)
        any_missing = missing.loc[rows.index].to_numpy()
        reasons = []
        for reason in sorted(df.loc[df.PassOrFail.eq("N"), "Reason"].dropna().unique()):
            subset = y & rows.Reason.eq(reason).to_numpy()
            detected = int(np.sum(pred & subset))
            total = int(subset.sum())
            reasons.append({"reason": reason, "total": total, "detected": detected, "missed": total - detected})
        if sum(item["total"] for item in reasons) != int(y.sum()):
            raise ValueError("시험 불량 제품의 불량 사유가 누락됐습니다.")
        return {"counts": counts(y, pred),
                "missing": {"with": counts(y[any_missing], pred[any_missing]),
                            "without": counts(y[~any_missing], pred[~any_missing])},
                "reasons": reasons}


    def make_permutations(values, seed):
        """대치·표준화한 검증행 안에서 센서 한 열만 제품 간 교환한다."""
        n, width = values.shape
        batches = np.repeat(values[None, :, :], 1 + width * REPEATS, axis=0)
        rng = np.random.default_rng(seed)
        for j in range(width):
            for repeat in range(REPEATS):
                batches[1 + j * REPEATS + repeat, :, j] = values[rng.permutation(n), j]
        return batches.reshape(-1, width)


    def training_interpretation(api, raw, y, train, method):
        # 배열 0은 변경하지 않은 검증 점수, 나머지는 열별 반복 점수이다.
        n, width = len(train), raw.shape[1]
        result = {model: np.zeros((1 + width * REPEATS, n)) for model in api.MODELS}
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=api.SEED)
        for fold, (fit, valid) in enumerate(cv.split(train, y[train])):
            seed = api.SEED + fold
            x, targets, valid_x, _ = api.fit_preprocess(
                raw[train[fit]], raw[train[valid]], y[train[fit]], method, seed)
            permuted = make_permutations(valid_x, seed)
            for model in api.MODELS:
                scores, _ = api.train_classifier(model, x, targets, permuted, seed)
                result[model][:, valid] = scores.reshape(-1, len(valid))
        # Compare the fitted model on real training products with held-out fold predictions.
        # The fitted model sees SMOTE examples during training, but none enter either evaluation.
        x, targets, original_train, _ = api.fit_preprocess(raw[train], raw[train], y[train], method, api.SEED)
        fitted = {model: api.train_classifier(model, x, targets, original_train, api.SEED)[0]
                  for model in api.MODELS}
        return result, fitted


    def describe_validation(api, y_train, run, scores, fitted):
        baseline = float(average_precision_score(y_train, scores[0]))
        if not np.isclose(baseline, run["ap"], atol=1e-7, rtol=1e-6):
            raise ValueError("분석 모델의 검증 AP와 웹 결과가 다릅니다.")
        importance = []
        for j, (key, label, unit, _group) in enumerate(api.FEATURES):
            permutations = scores[1 + j * REPEATS:1 + (j + 1) * REPEATS]
            losses = [baseline - average_precision_score(y_train, perm) for perm in permutations]
            importance.append({"key": key, "label": label, "unit": unit,
                               "deltaAP": float(np.mean(losses))})
        importance.sort(key=lambda item: -item["deltaAP"])
        # 이 대안의 목표 재현율과 선택 규칙은 모든 조합에서 동일하고, 시험 점수를 사용하지 않는다.
        _, recall, thresholds = precision_recall_curve(y_train, scores[0])
        threshold = float(thresholds[np.flatnonzero(recall[:-1] >= RECALL_TARGET)[-1]])
        advisory = {"threshold": threshold, "targetRecall": RECALL_TARGET,
                    "validation": counts(y_train, scores[0] >= threshold),
                    "test": counts(run["truth"], np.asarray(run["scores"]) >= threshold)}
        return {"validationAP": baseline, "importance": importance, "secondaryAdvisory": advisory,
                "trainingFit": {"rocAuc": float(roc_auc_score(y_train, fitted)),
                                "counts": counts(y_train, fitted >= run["threshold"])},
                "validationRocAuc": float(roc_auc_score(y_train, scores[0])),
                "testRocAuc": float(roc_auc_score(run["truth"], run["scores"]))}


    def outside_training_range(training, testing, test_ids):
        """각 열에서 학습 때 관측한 최솟값·최댓값을 벗어난 시험 제품 ID를 찾는다."""
        lower = np.nanmin(training, axis=0)
        upper = np.nanmax(training, axis=0)
        outside = (testing < lower) | (testing > upper)
        return test_ids[outside.any(axis=1)].tolist()


    def run(dataset, output, sensor_api=None):
        if sensor_api is None:
            import sensor_experiment as sensor_api
        sensor_api.torch.set_num_threads(1)
        dataset, output = Path(dataset), Path(output)
        df = pd.read_csv(dataset / "labeled_data_v4_261129_RG3_RH_df3.csv", index_col="_id",
                         na_values=["?", "--", "Na", "NONE"])
        manifest = pd.read_csv(dataset / "RG3_RH_70대30_표본추출" / "제품ID_분할표.csv", index_col="_id")
        manifest = manifest.loc[df.index]
        if not df.PassOrFail.isin(["Y", "N"]).all() or not df.PassOrFail.equals(manifest.PassOrFail):
            raise ValueError("분할표의 제품 또는 실제 검사 결과가 일치하지 않습니다.")
        sensor = load_bundle(output / "data" / "sensor.js")
        vision = load_bundle(output / "data" / "vision.js")
        runs = {(r["imputer"], r["split"], r["model"]): r for r in sensor["runs"]}
        features = df[[item[0] for item in sensor_api.FEATURES]]
        y = df.PassOrFail.eq("N").to_numpy(dtype=int)
        raw = features.to_numpy(dtype=np.float32).astype(np.float64)
        missing = features.isna().any(axis=1)
        pearson = features.corrwith(pd.Series(y, index=df.index))
        strongest = pearson.abs().idxmax()
        bundle = {"method": {"folds": 3, "repeats": REPEATS, "score": "average_precision",
                             "source": "out_of_fold_training_predictions"},
                  "overview": {"total": len(df), "pass": int((y == 0).sum()), "fail": int(y.sum()),
                               "missingPass": int((missing & (y == 0)).sum()),
                               "missingFail": int((missing & (y == 1)).sum()),
                               "strongestPearson": {"key": strongest,
                                   "label": next(title for key, title, *_ in sensor_api.FEATURES if key == strongest),
                                   "rWithFail": float(pearson[strongest])}},
                  "outsideTrainingRange": {}, "runs": {}}
        with threadpool_limits(limits=1):
            for split, column in sensor_api.SPLITS.items():
                train = np.flatnonzero(manifest[column].eq("train"))
                test = np.flatnonzero(manifest[column].eq("test"))
                bundle["outsideTrainingRange"][split] = outside_training_range(raw[train], raw[test], df.index[test])
                for method in sensor_api.METHODS:
                    validation, fitted = training_interpretation(sensor_api, raw, y, train, method)
                    for model in sensor_api.MODELS:
                        trained = runs[method, split, model]
                        entry = describe_test(trained, df, missing)
                        entry.update(describe_validation(sensor_api, y[train], trained, validation[model], fitted[model]))
                        bundle["runs"]["|".join((method, split, model))] = entry
                print(f"{split} 검증 변수 중요도 및 오류 분석 완료", flush=True)
        for model in vision["runs"]:
            bundle["runs"]["|".join(("image", model["split"], model["model"]))] = describe_test(model, df, missing)
        dest = output / "data" / "analysis.js"
        with NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=dest.parent, suffix=".tmp", delete=False) as stream:
            stream.write("window.RG3_ANALYSIS=")
            json.dump(bundle, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            stream.write(";\n")
            temp = Path(stream.name)
        temp.replace(dest)
        return bundle
    return run(dataset, output, sensor_api)


def main():
    import io
    import zipfile
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True, help="df3 CSV와 images 폴더가 있는 위치")
    parser.add_argument("--output", type=Path, default=Path("발표사이트"), help="사이트와 오프라인 HTML을 저장할 위치")
    args = parser.parse_args()
    dataset, site = args.dataset.resolve(), args.output.resolve()
    ensure_split_manifest(dataset)
    site.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(WEB_RESOURCES))) as archive:
        archive.extractall(site)
    source, download = Path(__file__).resolve(), site / "rg3_experiment.py"
    if source != download.resolve():
        shutil.copy2(source, download)
    sensor_api = train_sensor_models(dataset, site)
    train_image_models(dataset, site)
    build_interpretation(dataset, site, sensor_api)
    validate(site)
    print("사이트:", site / "index.html")
    print("오프라인 발표 파일:", offline_html(site))


WEB_RESOURCES = (
    b'UEsDBBQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAALm5vamVreWxsAwBQSwMEFAAAAAgAAAAhXOzwxdlVJAAAAmcAABEAAABhbmFs'
    b'eXNpcy1jYXNlcy5qc618a28cR3bo9wD5D+0O1tPtaQ459ubDpThDeL1WIGRlG5IT4GIwMJqcHnLseWW6qcfl8oKSZx2uSMWUV7Qp'
    b'm2SohFpJDpOlJUqislIC+KfsR3bPf7jnnHp392i12QvYYk931alTVed9TpXjuFalai3/5V9Ylr0UBlYYDVrzkX3mL/8CX833umFk'
    b'9Zai+V4nCK2KdbnVbfQuly78zTtn2/CXf/mFPxe0wzOqRyfww6UB9ajhW8ta/iy4Om2fbbXbre7CJx+3OoHtWW3sN20nTx8m94dW'
    b'sr5zejSE10vdVgRvj9fsFU/vfd6/8sm57qfBfNTqdT/5CODjIBqcJzvxxqqVXD9Mnu5YydZWvH9PgrPOf+TbKwiuriHaXerMBQNA'
    b'sxtcts51o3bpA3pztjfo+JFjf9ab+NsLAGO5419pdZY6Zwc+jf7z1kIrCqffWXE1YEE47/cDABYFVyJc1ouwmN0FB3+6pUHQb/vz'
    b'gTNZe3OmahfqkwueNb+IzZxl+0172n7T7/TP2J49g8/tCB+r+LiAjwW7AI//sNSj9wV8/1fv/K8z9kptfrHuuny/mktdQg82oNHy'
    b'u84lv70UhC7bX8tqNS3nDfau1A66C9Giaw2CaGnQhYVot8+wVrxB2BtEjuN7c0Qh/sScy7/zLW41YKbn/Wix1Gz3egPHgDv5tmjN'
    b'4Rtff/K2Ncvf1ABO3Zq2HPVzolwvah/dybcJ1IoxwX9Y8rtRK7rK+nmC4uRU+bBsN0ut8GwLqCBgrV0YnW18qcn2mb0uciAlpBjA'
    b'yU5O7ib7W6dHX1nJN18kuxt2DiILg1bDWQz8RjAIPWvQuxxyekyjUpiJ/Ll2YPmDlj9BLSp2oUgPxYJdnYkQCPwZVAtFDq/U8fvO'
    b'YqUKXRetcL7XDyr2fK9tY4tiYWYyWqwW3NKnvVbXKRTcIhvOsvDLoIqfGcS5XuMqdEHcCOJ80G6HBHVQ1SDDd4RMX2tTdTGABAs7'
    b'j59KYbsFZFx2CRatHMFqQFP6RR0bBmYMo/Qbwgv+4rJUCzlrCyM1Agd4ny+pZ8GWt2G3gQSjoBuF2TUOmXSw5tt+GFZsWOp5Pwwm'
    b'+v4gsq2GH2m/cfkBNiw++wBtaUBzWxbfgXnRsIgz/RKj4ws+nkLfZMNeI2h/NOg1W+3AGSx1PavrdxSRcrHRjQZXDdn6ybsfvPuL'
    b'/33x3MUS9AlrNfi31Or0lyIQVb/8pWW3Ov4Cyj18H/bbrYg90mh1tsb2L223bjDsctT3rCb+D2hE3RUYkUYuzfeWYDImuy5LZD3W'
    b'CroY3eFvedp6+62oP+ngv8Um/Nd1V3KXIRoEwQXgrV7X6XjWZeDcs36rnVoGHBKRghZh0AXpYy7Jxfc/uPjhBVME4XyhFWvOpm+u'
    b'lqdW6I8vUB8ktIKGvwa9edAxvQEIIuxJ7/42uFr3aEaIK70GIRKEEbCMAa4d+JdIA6JqOQ+sIiUi4tcIsdv7/vyi47QaXkupYQUB'
    b'qKYdNEytC68cGtWTePYaS/NRWENReUYAaAeg26AZdJ7yLKB22ER4nigDJwVNfGz67TCQ7S8vAoVaDk6rhv3qXFJbVavsKrwsBQpb'
    b'ndFEA2Fc+9SbX4q8q0HodXt11IQSoNaWY8B0xwCor+E4bK61T+sTuMglkMRd+OFO0i/Qq+0Af1ozFQsG0GDxSRLIWQsGBrnd7ckG'
    b'K+KBVB/bktKiHzrYz3X5JpXCIKI33jKbn4fwvIVerxFOT3lzfmO6VveaQLPTuHmAU6PWqq+o5WazX4C59AkZArrAgapmiAQCiAZL'
    b'0SJAcFmXEgxQ6i+Fi0AJqjHQcsC/EyLFIv+0Yirieb/baIEAY9ZWqVTiwzMV6rj1Eqwt8IKzgCS2QIPxzX3zTfiN07IqlQrXlY5i'
    b'T/gsf6HcWWCIuHJ8OXLKWFg2Vl2CQHh+SVAQjDjlWm/AH2fOfCmNErMx7O9EGba3LJeIN5vT5jTh6xMEpNUMZgEeTWBijv0FWPxp'
    b'gn9x85cYVrQJi6vmq3hd0FUTx8K/AuUZnB1H0D59dASGRHx9Oz48jm/ctk6P7iS7q1b8dHh6chTfe2Gd/nCUPAebdX9n9NVasju0'
    b'4u8fxLc2ZcPf/HB68utk50V8d8eKD58mN57E62vx+kHJGm3tcDhg8a4l32wmQ4Bz5+T0eDXZPbagTXzvRAN8+uQwfjwcbW1Tj6+P'
    b'4/0nCpptTJtxs2RjbXYgAZuBD3MLlMDkL0LgUwPKwL9sEde+ZfByUedzowNZXxUxADPGkADs0IY9JL8AjTPLLjKD29FbpnijBztG'
    b'KqhipRozG61ow6q9BFCmPQg4u0UEV3Ro1ly8QOPdY1g6Nj4gcvr4hW2OOCA1J1gRRf9FEAMEBOkSTaZWo1LVFNvfn7t47sMPDDle'
    b'YlDclIICAADX4UMIGselKQNyfH78K1AoTo4wteEpfroW//OvYaISFda9aJ8e7dgaMSv2F8Qb319L7q/G938NxAUA5Jri2t09Ov3h'
    b'WNAlkPfaGpDsKjTnhGgXYSgYHUkcCO/pcPT1mka8SKGyPVD5ARBksv0A6PIWkeuqQJhJQMQ12V7N0isirjMfFy58BhrG8UMYUGNG'
    b'GFyyyPAFYIyYxo+PASMgjBunj/cFLmyOo43NeP3BaOuhmIGY4JdD3jAH4zurNFG+WDTlO8nWdnYa48TF+B1Idk/4AiLiBqooJr4x'
    b'FntrLxnuczROn2/gHBkm8c3tV2Kv7WJ8+wiB883cAnBr2+Qd6UNJP8mwAgfBAvyhWAG5IGnjvWYnO8Pk+5fg3+KUvj2Obx7Bc7I1'
    b'jPe28X29prmbCGHyp24dqfBgCChC9zsvoJkVX9vFbvwHCNH4ESzfCb7bxp1+1WvoWq8h6J/8tJ47CVj7S732Ej4LizZlx6Ld2kHD'
    b'3eBdMPjg/YAZfkwfK7tvIC0C1JEDYWDoWrlTivpgjE25rEUjaILjcYFW9OI82p+zJd0CRIbALm7apuwHweCVvoZwLgbcbrY77b6t'
    b'28ymvyDgLrYWFoPBR4NgvhUyeUsYv0UDlpqIOz3Ruw68OJPF62wZur39Fm+HfgV/LHIg/G/XtKgAWpmDBwiwPAge9K8YGd6ksDMs'
    b'WsF0nAGQGNafEL8eDEEcWVxynj56iXJhF6gdWPNoFTiehMcXXwGBJnc3NEbjSltyFGLYL8J6dF1iKYB8CyVC/LsT5MHzv/gImdyW'
    b's8Q2nvXeBx8wAdgR74j/CBsljQAZQ6TaWdNXTJADhIGT7z5Hs2F0+2Xyq1U0CkZbD05/v42CL/7dKgmP74/i2w+RH2jGOwenj1+K'
    b'eY1uPE/ub2G35JvD+J8PLWTb59vC9Dj6L/qEYmEvB7EVRaDICyIMlSJTRmNADu8OBv5Vp/y2i1zTdqbU1oOqthzBXFaviSzm5rIG'
    b'qdRmG/S6q5yuvvC5CBWgT+TOaBGaL/baDZdjAFwIdreVMfU7/hXhwcCjA6qetU9Rpn/FNZcfyOmL36ClJ/UxNgI+V2sxqx4ZtTBT'
    b'0J5Ov0cqAurwrzAdjuqe7xBI5+Sbf3fsoiFyCcESMH5w5cMm4QZdXLIJgZx/e5jsbZrkFR/djlc3TCXCZ0H/s20H+gAMgdhJhf/u'
    b'xenR5mjrmMEElbS3mTw6Jspdf4D6FeAm11+g+nsNKkmT7vXD5P6QzOP1B6ePh6AXoZOVPN1KvtjAQRVpIkq7Nw074/ELYBZOpYgd'
    b'8Bxgd/rk35EVryMit8jWvrYL0IGOAQDZB6PdQ+BUAI9czlfrxr1k+AMtQhb73CCQCn+0wp8FYZRSGtHAb3V/5jfGiObepWBwqRVc'
    b'JmdtAiUr/NPs6j4IqRwR93BNF4x94+EStKTnu11bN48yKi3tYtkZcaX2YvRPL5LHtKpMoHDC4JsDzgYaR6jRD27haySFo6Pku2ti'
    b'czgrJN9txo9PgKLFWoB1s3ePkSINSFA1gy1+PkxuPCNBtruf3L/F9kYXUYyMk90no7016e4cJN/tv66EyixcI1LrZkS1+K4aOp/F'
    b'hYQ5oIMZNE1PqxPML/rdVthBv4d6ifUHpyPe24lvHoy+PIz3AduD0Y0TsgnJOrTKU1NcMyQ3X5CRuOFZF89/+PH7xMH3N+Lf7Auu'
    b'Rg7KLjLaeIwpAGRy57a2IAIJ8CFg13HpmZFsvf1T7IWa4e4RGMPEcLCn38KmbG2YG8p0mDlcngmv8QGtGItN0u9Wd+FsK5otDXrz'
    b'7y7Ne5g5QDdcmBmspXp5gZppvJFOAhBQMqRy0gMcCH2mhhPacFWrpIfDOCHI3QMJPNq6A3P78dnpk02QIKePVpPf7lrv/t17XJ44'
    b'fClKUe9s60rQcN5Gsf2HL76CNVLjGF9dWvffHxCDEXTkvfguuUwk1K7BFqAR8BqyKS1ZFeoOp1b0crnngZx6Yxs4hrwbtpswJlj7'
    b'6DCIXeZezaqgAOEQqJGZt/zFBn0RqANp4jijz1fj6zuCrhg5cd9EUO22yc4kPPb/yGTdMcZ7Bx3E8xQodljc4sJSNyWLye6tyK8i'
    b'ws5Fq/aBvzFDRZQKrSw3omnDjQODujmdw8q2B/b1NLKX7YFUnkZVZ6+MCfBVaoLywODIxMbJgBfOxaBS5RY8CBz6yxwHMQuwOLiq'
    b'8PJh8rDEq2G6rG+d4hrQtFLNZDwcTS3N2qNf3WTztuxpTaeA8cIWrqbC9K6rRRUr1Tmw8id8+MeUsXNAsxUjMAdNPOtyb2C+12KV'
    b'PFBYxpY8b6rRSB8cncjh6SaeLkwZp1GLovIaSL5AHZg/AIXVYR1TRqPfbr/b9gco5BFEKQCtfhU7vYHKHPfnDXISUt0uL2J2SHRW'
    b'jsssBgpQvgjxzRjybFlEVfbuMfeE/HvmK1igBpMDsvlBbiTfPhyBIYZ2H/rDYGfePBGRR/wDqoMHDlHUkANEQuFzI6zAYzUyZjla'
    b'X+UyQ4iIvcPR9jDZQQGICusn4DcwffMfKDfOlimi8PhJ/OUdqwxqnnT85maOIkJVREuH9Nbh1CZ1MC06KVikCpdnG23LTq8o5rVC'
    b'sQsCVIlSc6LPj8+QKB1qwQimWp61LYeh6QL12hkjqTDTaF2qzjSiqkwgzkzCr5lGozoTRoNedwG+0OCUOmRvrJmwA5tbBd+VJ1Cl'
    b'+H+H8qTss56HLcyEfV/PcQKJ2FV07Hb2EfNCEV5QV2hWBRwa+A/gVjCVACfLbngZJAJg39ZAEh+EmBBmHGGDnEVpi6L22yMQ5RR4'
    b'JpKxPVrvbEO+waIVMSVNqdGWqPCgSe9yqLGr2JQa2xUPLV7Qk5PMmY7QmW52XY95xuK18LHxdVlbw7opMYJLrUbQnQ8qLLtss7Sh'
    b'7dl/LZytm2RbgganSBTz5dd3Rt9sK24gZQXW5A3BNrQuGGA7Ank/a0uhSuUBNVssgYjDol5YfwKYJ+sHAJRzCsai9CiE+s5eq/5n'
    b'y3bdo2IDiSHXw9uWPg+ON2giClVrJQL9qpLFYgqr0oEEzXVyF8xtK3m0Da5h/Ij5+2Dzo8iQ0c9kbQf4lcxRqaxleITinor1VZTh'
    b'aDvZBptlG/uhtBoKqcQV/P2D00cvFPfPTParBXMPsaKGafHxclhPmlNQKGNR5lmA48xJN2Xat6ILsPq81oehQkTrLBPBEpAVUFs1'
    b'9VMfmtuyGpV6+eNmW8A8o8y3FI0vBN1gAJD+j7CSOb4iZzDLSytssyHSuzAordEd2HMkWWZ0Irvr5I/2G1Al7DtRxt62CvDnckCa'
    b'2iRg4ZOAkYzjp+xmZAlGw/ij7vGJeBl4yIBpTGEySMDJ7gaFttCJ1GZAkYunw/ge0CyJrBR/XPjwPRwUtVGZFODRKlqm356A8Ivv'
    b'7nKexDEE8RvroLhkqvTXxCKHxxhi2BnKUde2ker3fqVyedqCoI0MvdK+nMrkwVNy58RMqOjLx/eJ0o3XtH5ilfaZsyaTHUpUj4kt'
    b'EiOaIoRAUeDn+ZCiPjTyj8+EvJSqYHTt8PTRBmkE4PKHx8pzoansbifrhzKdoJvyaW/ymAyXr49J/H59IOd1TI4ByJ5NXDb0hDHq'
    b'QHKPnBaQOF/fo7EOcnx/JmMoWZYqhGHa0RNaY1o8FE3W0QpfDJcDIzdtv98HthdWMeX0Q88KBoPeIOV79FmbvLIRLd5Zw5IolP51'
    b'jHt+OIclkSS3WkHIwbua1ar1XGZVASvYDwEYkXC9PJDZpinp6LpUedXqLmVLP/p+a1DhnWWy4EwKuJgelWBgD4Ao32ERBr7zOJJe'
    b'1J2e8qI+/NPEpyY8reggZc8F3tPFhanLQglp55g+LyZmZddMlUS/Uu3XaGsoGdMHi6LY52mEPuUi0PSQPpPhovB+E74AgPUHcwgB'
    b'vJe+O+H4+OzjM3xSE/E5GuC9TMypZ+wuP5W1T+W6KyoQVvRCXfLJPuDG7fIA9GKvA07n+gPU03tD4DLbs8KrYRR0gGjnwUN9PBx9'
    b'8QRfgm6KWk2wdsEtO3kyunObO6Gynhe1CBseo+Z8owdBY2k+cJyoF/lt7xKsAT0VL3lT7qRR8pkuUBURTSfFAE2/02q3TAbw/v96'
    b'1Ro7gI2AnFAb6057Y53iesYtRE1f+R+7u0bi4A2xDKxWCR0TVy4Nq1ZCs6JWT3s2nK4rGTecYMjGvFnJX5qvqOmBVYFtXXyt0ixi'
    b'1AU+qstKlTgIN8+jIDoMK1wwAU+GjiLNVL2E3/0saFQozYPFYB1HDOg5zHYSrFoH6kqt+NzViyxWQ+OR/cXCE1XJ3xpXl2QxoAxf'
    b'pJcPfHcOk4CRKAVbEqifPdNbgtUsu5neuJqv2d1HizLjQC4bE/aaZQ/aedj/bHmawMCw9BusP/YCAQnCXklHTFjPCZ8/mCtPed6P'
    b'QGoir2VX0JFrzeNfyEcGMWgEjeyFGbpuY9xKS3MQGXMcGOTXV4MREzWnAm5u1PLbZvKE8yr/9h7orUGvzcCJ5LVWmkAhBMLrqofZ'
    b'4gx3N1sYUWItpPpQdWCMb7EnKgrejCRCpZJeKF3ncrUMi4sia6WidoWvA6rVKv4rV8Jmgt3QrgxMI4iA4YLGuUZYUT5QuuJAfNBr'
    b'DtgbXneQBQzoIUwNvgOvQDADzukP8CoLIISV+IhVOFUYMK4XYD4sZ0+AUi9ZS1hkeMEa6AuuSg9A1mgDUM4kE8+SJXdkTZZF0uTo'
    b'v8xKHGtagbcsVTaF80Xtj3+aeh5fpul5A5a8z8nuwwTE99yRM/NqBmB4nm+Fkf9ZYE6QLQ2YETMIFGwTKk1TcbibOxSE++0Rw26b'
    b'xwTjm7d5QDAVnNfHTqVc9UKAY4Kc/DBMvtvAAzs87csDA5gM3P6TSgJgUczF1gyV5Ont5OmOrCLDPS6KOcoaDeInvvTN3KXn684/'
    b'momnorHA+SXDxPXpUAJ7mfHpc/iavlaY5DYlh1IF42IDbpaLVHDgtWCOjWFoGtRvpGWagPLH89BIzxN9ox5HxUKVa5j85jibEmTV'
    b'Y/H6c6tQZGUU4DKAsQUIucXC/xUvWW0Fe5neQOEuY3atkEqrYeRUd0tTUQX06Qt5CTfR7/TZSfJ488/JtxWyBMVFIYV9g6wykdY0'
    b'U9+Y66hWMO0x60/PZWwFXu6p7KqaBKz0Zh2nQ5zE58Ciw3rYXPZias8053KzIvla8k+KgWv6MScSPvry16fP9i0KiPOWzIDRt0mP'
    b'hvMQeW5UvFDMUe6vHRvHjGEblNvPScEh4+VYqtKJdGWVUcrq1IQHMk11ij01u6DYpkxbpg3YRmfxcAale8JKBgXDyENnctLBf4vo'
    b'XLoTc/QC/y2i5+m6SmXioZClMPg4uBJVbJHfYYEaFcEC2Rn/9pCpp2F8/cRKB9pkzn91TN2nLMc15pExqJabffDwVyrphpLQFaoK'
    b'OZ6b4jju3eWRb4xXUlGdrh/ie/t6Juz6f/BM2Omjl5jB+GbTKNpV9OTA0hmlenZR6I/xaTA7j3pgBu/5YVApzPQ1sgznB0GAst6W'
    b'HJFeYwqu3nxAObTN/dPnG7OKSQpFvjAqEmdhjH3vkIe7RL0MnQFAmQecjwbHzj4oRSz8f7zvWfEDEGSrFvtMgTd1QuDxfnyPRUu/'
    b'fQgoUHbu0eroi/3cAB2FzgwSfr2EUiHZHyaPji3J7am0pYxGFjzmJAIhe2CzBor3XwOQnoGSgNgflQj26DCUzEwV+b4Zk+JHMiu1'
    b'ggAGiol7uJz/NR/XKzBsCmYFP/iXLPBeQE0KMmuiWS54YgKcv0DusfQTfhkCvzEBHh89TNZFrtdIG5Fx9fULLLiiMrZUKL5ghuLF'
    b'WVW+CKjtm5VqrckybTApjIY0MYve5GKXpfe7laquJ926m4Ne/HgoRMrZMobG+TK8TubpWu5M4+FBfjpqm+eOOCWzgczUtKybB0lF'
    b'JSrZ5VQ1Y1hOdnBLVNYyaNexuv4rLUJvdIZvQzJwjOQgEt+j51jpxkpp2WvkG+RClJzXjzDrzoPuujGek+nCmEKKZOBVhmbQBpJE'
    b'k0n1x0e3T//7NoX6t4ZK6pmpi1RJ/96fQTsYtWDEA1bn/4x6ePIFc4i5JATfUEKNS8xk01Ig+x8eZVMxmRwMI1tBE4xIdJqg9fw8'
    b'kzowK3a63YoR4ygYEYBUa35ip6IfGKoVUIDdOIDdxH7DH0bbW7jpx1jHOAKdC5KZdo7EEPk/YHmcN+1/cVCIinOwdkceK0odLKLs'
    b'ezYElD46UKFxKCrBw4wizpYTqUnbqzXdUiXbFDHXUaRoSTXjQw0q6fkQClcq1Sv8DYxphjfloINZrAdnsYliwZoE5TkoUYh6uvCH'
    b'1duaje565CWyNg49Y+hfLlTqRGB0tY8+ucmY9BJ3Sd9slmVk3s/OPmwjEjnj0GzTY2HTaBWbKZlIJ3B2sZz6MN7TamRSnForGB0L'
    b'6cVm7gMyYbrggH4XeHVBdi5qEmYpAzLSnVXTAsOXKb41lkKIZbRC0EUBuZOqiCCwijlFrYOOFMkzXQKT2uGO295m/K8brGb4EFYN'
    b'tcHDYzEeM5e0r8YpDqAPFBXgPqKXyhCmHaKxeCEkmL9YjYwiZef3CtEcmYAhPMxcGxE+zrPOMouxiigg1g3w57oshTHCsQYfaeXF'
    b'QNx/1+8HAzRfHPdPrJuRIVresj/rlKem3urQYRz5ErwcIcfLYCT/xMaUDNrE4pKMbP1N+lAmVmG2kHE5A9GSTFDODPlH7LIKKjFq'
    b'kgpOHAe4s2MafSrAlaO7BEcYXCdsuUK6LkdI13H8YfSgchd4dbYMfCM2Ws2DEyebDnLwxirWKMAsqEBBj1dRtSsTDibf4ARXdTft'
    b'+3+0yD8BeUGVNHiG8s6qeVqJnQkUhmH8u//WwnA8SU4mCZXl4EoerWplCwJ9017a1moFtYohYeWwSfLCe5p4toQgN3jPy2nSWgiT'
    b'jTmqQzEDdeavS71Ba6HV9dupwpl0M2CQDvjjjVfW0ISLICA/ZgX8nE770LI90fav9pYiJA1JoPzgA1YgoJG6fgDzNhqIUOmxFKNk'
    b'o3DjhIjiy2HyHTuyvbn5CvKVAr2AwbQ9QVdoLKHpJ490JcM9xUT0te5pS62oUy9pM+YhlM29Ewqz4tHXx8N4/57gQ5NA0X4XowNS'
    b'nzOb8tkJEDtVr9zapMO0/GjIhqSbtR1+Kij+6gBxNk4b8Ua0ZkOT1ESxGGiL9R2t8gfA5BGeiPqNrh3/ieU72aoXljX/8RlLlOuR'
    b'anKa9W1h56T2wWcBbHABxsW4qae+ZUbP1JFpRmB00MXYMBKVos4Frf1vDq3kQJ6C0ioVWekiKEBgftFYiBHSZnRqh6xeKgPD009b'
    b'5L3kMfK4Whkl6YuSm4rNchH8gyIZS/nXxcjzze9zQKAfRdG9x/KW9NRoAT/7V881VtIV/L2lwXyQd3+MZ/UXe1EvzE0ViiP4psvO'
    b'7gs4h8fmqCxB3G0mFDMbTF5/QNYptUbXqInZb8xe4V83JwH7M0Bfq3UQk6OsHdUT8pRdDf7KqYtEXVqzstIfrP2IunhjSdSne0vo'
    b'uYnPK3mOhzZ8zWZuBxaaCrcDK/AyboddF15FbeDBcGRST3lYDAl/CM/pqRWFn3ZoInPzTcbRYCc45c0SF7RcpUf1lnSdh/6Zrwdf'
    b'If5Zri+5YPrVKmwY2BFoxQebtRwJedayoz4lxpp4TG7a/NRkn6JupqycrSfAZDSm3eRwRoly3CEqU2JlFMu4r6yRhj0/eRBOm9RH'
    b'a/6pJDn9ygi8HUcrjsIILJtZtsJLuAFYWiI8QkELVFsi0Bm3rTnp3aVOx6dLrAScBQlHb83bMRdMq9PSvmBgs8IPvYtlzwNByMiW'
    b'cuVUU1H7ldLqkU/nipdzqoGorI526PXq6ggW7WVaLDifeNan5lU48jLFuTAYXKIDJKomBHwt8M9BGvECL9hMkUNIl+Blndzl7rQA'
    b'ykOaHr//b5pfAyg+y0oRbVmMgDW7FodjFoJTIA4c8xfNvhyBUZfeuJ9u3FW1X+YQF/woqKTHmKTBBWCjiYA8yQc1AF4O/M9+zt5X'
    b'VN8ZMQ6vs6xozWaRr6eRkU0PjQc1xpdssopNLZuCmWP/sn+1YtuIeAQEWLH1LIioksrUiv0NoFcR0RMsMeSPeMMaHpRU3/rqWzcl'
    b'cDqtMAwaFxd7gwj+iSpq4cNeJ1BUJcMkmlSn42CS4ni9p3OJ5PElaCoG5RTZqmvZYzFt1KJqWRVhgjBNoUYX9+jXfJLnk3NfJ7NO'
    b'hGVG15OwiKUq8722yw8Ispmgubx+QLYVwsy7jkSvMpj+cxGhtIq0GY8tMAWhhXkJg6tGfN3xwCZWZ52Z+0b26tYw+fa2VnyPVuq/'
    b'XNMPNOfc36RppAaQcViR12WmtnWq7gnBxW4M+vGZXRzXuKw1LmtVQozwxxODwIJdV6Pf7UNskC3NkMdQjr4Sxil0lLU48iAxz84p'
    b'/qC3dF7WuLQnZ4f0DdLwM07SjR9J1fmI9KGaSRqp108dsivfltNcxurHHq2pyBM7fcTiEhSwoFQnLihVTbAr9TB0I4Qgxmk8FRvA'
    b'6Ne4LkqEYqfco9qGyuAFnOOO1soDluLejGh+UT/IWssp1Yrv7432sFRZyX9xAlVINKXvVSwge8aEzhi/Gtgb46Glo0R50Jrd10Qt'
    b'Z5Z4EciDsaDSiDFQqRsr/RYYvhRV5AvLrI8aK9QQ9iFWzsoFNz8Zt4Cl3wLryjfsbBMYq0yXYIhSr8Cgygu6JRVvT+W1KS2s2sGE'
    b'L/8t/TX8Ap9YMYpxb5mqzBCXxcICkQ1u/2H1NufaejayGjTeTx3rY2/VCT4ZrqM4FYjf5C7eLqUHs46tvLYkgWDbt2+b55owEqDn'
    b'2A3ZISQPOc/x5g7Mk9surI5pVwSrrXM/p8vRtANwIFWG+6PPdymaoaEnIoOEEOH/itM54tQVTwWy83/gyclkpPoBomW0fYKbYQTn'
    b'bRbKZPSFp7CMsLweNcpDUqywm5YAbJ+JZrVSGu42eJZT497HJaJakzi8S9xzYOTKf81eYl4DvZwmOtE+MT9B+1bPy759jHcQC9Kh'
    b'0IR2VlNlPMSpUHH26F9+Fd/bVhkeFkK6y+PP2UOgxvKmltTWj7QxEY1NpAzir+qeWkB5NE4Qak6mSaVW0qc/WcmIIrW08DRj02p/'
    b'+Zkq7dTaLaJnWFt6XGexLCNTwpMoymjCOyRelTcxdAY5MUQxKZdMXEzvcrGH/hvJtxyJp3vehtArlUrKkWOAQu9TABCWuroVI60i'
    b'EIaEkTKGwF0rwuvuTHaQ2YKoanMKRWhC7G/h5Zwnd115tnu6UDBMxhw42cvIGTm7uTKRo9bBa6rlQWftHcrFZyfxvz6nlDtdvgGQ'
    b'keZRwW3omTRWSCxIbFW1ZhayzC5QPjIrIgtFYceAwEcpiLYiSvk8aSVJ8NVyS7en0dxKtu4w7PMMa60B2q+CliTzaOvwen7BtgbR'
    b'5Cn5ntWTrCXPT0hY/+cqC0uLHWRpGAp88+g42ALsRiw8kilvP0wXn1AJJzENFbR/pe6SVDc4/vhMyACsh3v2INl6Sd7D9y9FJu0e'
    b'XaIkCqTu/5Pozg6Qj+NFGZ0NrvhYkBjiveyhuCPcvPFerysAtwAbEmNhLDSb4G81wopG8Okzg/otcaKWQDA+dcCDxCxHy4hkitia'
    b'6QEm8TPxKj4HunUtXXXbaszMwT9m0a01ZuiMZcMhl8jCYddICAtHfBLKTPdKpXARjcb5Z5S0Hdc65aB5EhlhRs5yHYSn0diNAvVs'
    b'REjOlckN2mAmQ4UkfT1mVXYFV3TMTsow8GQunxnKj40grjzgV/fq9ifLPzFWFg6SsK/okgKWkHz0b/zWz3TNFjDey1tGLZYu57QL'
    b'ESil+gP45Efkf+/T3QXx3d0xuX+zmHhpgLfTCnkcBm0qTJmQN1AwZaxd5cAdD5LRdEJdtCGWpvTRj8+06jjWUSWUmJmSf0MFr+Fi'
    b'OZtUJsc0qYsc8SLvIo9Aa7ZTUdcuRSkjahgn9zCcDmw6aC0sRmkdAyJpDTYDJKnWqYmdmtTpMla9onGk6yHZSeSPLC2dg7UPFOIV'
    b'pxW8TEIJ46ArLh2t/n9QSwMEFAAAAAgAAAAhXG78TFRoHAAAbEoAABMAAABhbmFseXNpcy1leHBsYWluLmpzrVxtcxPZlf6eX3Gn'
    b'UzOSRo0MTLZ211h2EcLsUhtmqGEqW1sqlastte3O6G3VbRtCnDIgKA+2d+wBgQCbERszmFlno7GNkStOUpWfknxTt/7DnnPuvd33'
    b'tmSG3dovRuq+L+ee9/OcK5LJFMuOsxs/YsyYc23menWn4Bnn4HuhWnE9ZrsFq2azLJu3SnM2jr0KQyozSfqeytTtWskq2MmR3Adj'
    b'40YiPzJjssIsjkviorDsB8ao8YFVrp0zTGMMP5c8/DiOH2fwY8JIwMd/n6vS8wQ+//FH/3jOgOmLqVxhNp869yP4PD1XKXhOtcLc'
    b'klO0k57jlWwTqfTsiuemGN+ubntz9QpLjLk2H120POuUY52iWVkjkaaJ6YQxPjb70Xj4dWyEvsnl8IFYYTyB3FjUSPCsqZKdLFlT'
    b'dglJKM2VK67J6tWFQTpoKLPqQAKNRxLoA5HgzdpWEf6p0960TqZs1ZKF7DhMnWVuoVoDquGVgSOQLG92PJHK/LLqVJKJRCpNuzGG'
    b'L+rj+JYvOFUtXocZSBItmMxxajOZTMEuldx8inaojyu7wGDcRVDHd5Lrgz7gNFprnqYW4eU8DStqBHFK4k+IHvgXuTGMo2Xbcufq'
    b'dhmZn3TtilutfzZXMadtC/hoS65ynbwhnrpmrV4tzhU8dxEUdMGpFKsLmc/+6aPJqxc/ufrpZ+eUKZy3MEpOzUzD8EuVon0tOZ0d'
    b'n858YV/PZrPiLX5LqdNn6tW5mgvTc7m8mcvnTTZ1/RfcIFjFXmCXgStiQkh7xinCLtX6Raswm0w6RdMBlt8Q7OTL1q0FWEAeIucU'
    b'8zlOaP6cGOdMs+R7n8yVp+x6xnE/diqOZydhWiolNOyctqAwUsZn4MCMV/3YuWYXkx+lUvpYrz4Hos8qBNOTnBNuzk+do8f5TG3O'
    b'nRVWr1EnOJGZtVzxOiW5k3Ftjz8zBePCqXLEjByR0vZxxMBFTQzurFW3iygGUGOxQh4kWfLgsMmcCSJ1CjbptviYseft+vUknSQ7'
    b'Tv9kSnZlxptNpQQlGTi9B7Mt0yoAjVPmVAEXmCrkzuTF2FOW8oX9+tcMXp5WX55WX1qnpjSqq0BCyaohq4l+8JkgbzuZdOfKpkY0'
    b'PEiLr9F+5mmxmnApN7hYTL6YKVZfHDSpKatet0uf2+WaXSe1ToqZzLNd70J1ruLpdkVyQC3n4zLTJctLpgR/LHMKKIzOhrLnE+TR'
    b'x9hZqZWsMlcqqTwoOyi2y5Y3C6tWq3V96shZjWFlu+hYFRlz5KD3z7IJ8SQHy+XZqCQAv546k08rL1MjZzXzn/Oq09ORYfAdQtv4'
    b'SQqcFPtL50JCnTTlVMjk+WQYEGwd9JuthBk9OFju7R8n8uQVuXcfT97gjnamWi2OnjanLPi7KG1PMlZ6BfpukuIrzgFes6Rq0NVp'
    b'PjNFNOXEIejdOD9KKs/NZyIBGyZGE7h7Ip9O61aEMsMVQKRlGz+BmjuVDA5O4weYC07wdOpEMeZK1QVz1pmZzWdxHfUVqBh6HnhM'
    b'wf/M6dMfiiVHkvFNUqmQ9WeA8+9rbPfqdgWVBbfBwR/CnjQbFAw/4iN6h88ExyZYAoTj7y2zYGWz/6gVPFoPGpv+vQfMv/t1sLXE'
    b'gtaO/1WD9V7v9jqNYKvF/MNl/5sv/RdtmMf8W/8dNFvBvdf+yrK/sp1JiGVHT1yWr9frLIUbfPdH/lZfOdhuBC/hbfOevoHm1ebK'
    b'Zat+HY5MRwe94kvgsok0yQv1KxSXiM/wbpCx6USvswm7bvCZ+IweJSEVAAHhBBiTCqOzyTA+B62lE2jD/IFLVSEiF1JhhgTgJglT'
    b'3TJhhjvmNfO25yETqxTsLE/kEjFeNoLllv98iwUPN/pfL5N4Xv4HcM+/1ZpImGG6UxvnMmFBexPGwXlDrxYxod888FeOmN/p+N8c'
    b'CKH5L45Z0H0etJv95iZM05wMTaUR2xtB83Gv8zWMkPbuPwfp3mr5ywcRt0LN6naAaBL5o7uoISCdkKBT2h5cSKRF7c3gcbf/cDla'
    b'b2ykFiVdPM1MaOQLHfb3G6CU27ACgyV6B0u9vaXg1i7r7XXQJZm5hDY8YSbkaGJr9J3rGnwP9TaRNymTTSu8VpR6ifU6N6UlcZVX'
    b'KUAm9R83g60usldqMhjcUSPY3Ame3dEZR7xu7frf7vqvDsLh3HAeHvj3kU9gQWTKK9v+iy7r7b8G2bHgeaf3/QGoC6jHs+Cww/wH'
    b'HdybawUIPmgeg/xfqXyNBVJheKZUyCExFHIzCMbuZduqYNGDeaEImehL4WvG9ay65/6r480mjZ9SxJ1UQu6kETlTg8uRvMVyCw8F'
    b'Z/fvHKGLgeP19vdV7gAPIm8leIUqQzPRWHrd5X4L+NBcDjaP6eQPj/2Xy6CgLHjWYv2tdVgfnQ8M9u+1IXJxJu6AxKKNjHMnnuZy'
    b'tVQ88Sx8dzyLv/LnoAnK+Gw5oo9ofsSlc3QcNB8pBiPpjo7EDbi/sQkqwM+9T88jCe8fBI92QSfWdKq5PylCjVp3aigv9FUyiv5z'
    b'tQaUqwcYNfqtbn/tmBZ/uu7/dpWcDpfKo3Xm398GnYNnYMxAVYOe7XT93RPkoxyBVkPV7HW/VAhH8bU3gvZNIaLBg0iH9rFTKoGG'
    b'TX7ulIHOt0g5JJKkudZhve+7/rcd1HvcTaEwlASqwrcN8qQru/4WKgUaW3D4KnjZEBPRVci3yzgXBRpJLaTzsnVt8lLll7w0nrxa'
    b's+2iJBfVeYBcIDR49gK0oO2/OOjtrQK7l4B+5jd+yw1hU6r43TWgQaFfahhQ+H0jeNIhPtOgt2qGJPQ85MXWjD35U6vwxeQVqPhc'
    b'0oDg3nb/5q7/okWiBxe4tSoUkIgIDxJsL4HH6jfbzG8i0U9x+/5XX/betFFjgmZzgNWROff22yxoPPshJVZ5enXB8Qqzk58C1Qq1'
    b'w3gAFtzbl54XF202xTNSj0aL1GMZ6aYjvd70VzEDafrtFyrNJH1Siptb/i04Fah5+zVNobHvRPqFklWuTV4oVV1bqu6t3eBwk0he'
    b'AT+zAX5HmFMoUdTD/+pzf/FWDW5sgwyY/9VjWCckh2vxs3UeGFhwC5LyxhCN5Zmv5vFVT5EDd5fHcs3wv9vx17pk0MITNVFvN4kV'
    b'je9JnyOLfr3rH4Z6EXS6IGsczzMKyBdirpXCycgIu1At16BeY9VK6Tr4rXKtZHu2ySz3lEA+ipRrZdgnVeaUa3MePODJfwFKoULd'
    b'xvTaYmULtCSjASf4BDzHFcuBgn+uopd0ElsYho9k5EsdKOGkwYS6wDAIPhL4RfIGfLAK3pxVGq0rkIFZgxPQE/yAD+rWwqiKbCxG'
    b'Bbco2OG82XH4k0GYgtfpMaQjpYMwkGe6WUmgtsp7uAwnS0yBIawGLOHflIqqaE+D88KSauhKykIpNqQgo0IE6zEkJhrBIyg+JAa8'
    b'l83yfehbilBKpzJnnwuHq4CGHIt8kGDGPLF7HsoxWhReAVNTIoM8p+36Hp4TNZmvNo5fM/xziniQvYFrmHwXgRssyjUWfxT9FWYi'
    b'+aanQtPAlmrdTd4oV4uQ+UcYnVMGP4sfio5bK1nXL3FQYt6xFxZ1bZx26vA3y2iFDKh5te5ZkHjlTudNVrHKdpbDzUkayEuMlMnm'
    b'QBf0N/hE040TQBHc6wRgEdfRlvCiRAFxQtonlhIlhiR4iRRUnydCLToaKPJ/qCvjhbV9zUJlDDEi4IiGiCDDPgEGYX5T9CAw7HXA'
    b'3WAxsntgmKw+PWr4zzb9te3+V7t+exmj3L0uvCiXaqPG5Z9fMRZzESm0mrY+aVBW9yXheI1Lv7Lr1QsSTVGgw1mIWbOQMCJ+oPkT'
    b'C9sKWXXeBDN4EQIJ1La/8hrTrOD2TfCiFGs21mXFjKVGtwORGNxwu397ywDGGbzWiJIZqnFESRD6YMws4NUhLLB3FBztaPmiXa8D'
    b'0aAW1YpGWIglGFjJfLslQuzHZygn5XlM/2ZH0ETBYH8HApFaDBKY0BIZo6xgYeD3HUh//DYcd1sCBJhw3b0f7K+bGByRVlH9hKmi'
    b'f+uYogwnRycES2UVUTBCyCJJwgyZDNWgWJjiWrC6RtxpHOPZzv5EVspGWnEbaQMfEyNxw8faTozEYKSizoARy+AhbG42gqMW1agg'
    b'2Nu82IXACBkICvvRXchRTCkiRWwHVCbee4PFCmaoJGuIsjtYI2F6BQw7ag8J9qp8BYh/MTQpYVwRVqTBOXRAglrEOLA9QlfQyaQT'
    b'RDBX12jEmXwE+VI1HzyW4tNHndFGYc6JdPPDI2u/Zn1CNkDilA1twGYvN7BIU3INnkA9pPRsGEbFNH2lRCZiaQMz0eARqSGlLDGt'
    b'0DYiGu69QDmpOr9LifvDHaAheL56AlRkVdwFu55NjBVLrFCyXDdrONapWtUBx2uMjxWdefjjjQe/PQ6ewC77SyDFsRF4MlYsjo+5'
    b'Xr1amRlPpDEMIBj7hvXvrHE/BiwNHSA15uTYEKBwa5gkhZsuzF7HRlZSdekTqoPPSMxtNF7hh34/ldb1iNpYuM84EF3EP3AghYTw'
    b'fK1t0FesCIOtLtAQ+ZeJRGI0wfpPG2DavCs2cHjylsoRTziY4sGGUQV/S+MJPbxgVzNE1CGx0JD7CY7Ml51KMpPJ8HdA4F+X7ifS'
    b'/I11TXsjrAOVjwNfZNNbqzp2aFUgL+AAogC+KZXkq1B+k3MmDA2HMkYNDacyzEF4LmHy44iFYugi7YpbcnTRENbNHR5ahCicbrWg'
    b'fB+wBkMFGONKGYpFd1kC+QjNX7TNdNMXmKxITEK1QdchzDakRFAsHSIQ+viBYnPppPAvE+DHWsvkFgkTeIsHi6LR/48T6zd3en/g'
    b'PviR4oZBv7liD2CYhgbWUojgfkAEIs5Q5u89gNBhmDmDuyTDNEJWhwgTLYFvXm8Gd7+BN6CnVOXeh88GVh5C7zQEEzMmWAqiElb3'
    b'VE2Hdanwk3dXKbDcWQledmG3df/b3d7RKmYjEJV6r9c1oHaIIz2QfBHKRUSD2KP3MnhzQHutFW7dWgYGEV4SSylU3FLWNBclgG4o'
    b'6B2+iOoRLRK62cHaT77Se8LTjl2CGgvbq9jWvmp7yVzoEU1DBalAADoWJFELI5/iDTFsqY9r/Xa11Y4uNtaRxgI4m6M8hAoW+sSr'
    b'Fr4iVWg5UQmE1QY+hvQ6lTKj4m1CDFIO/otLVy99+klY9Ob4rHymTn40NZqQyHiY1+AIrN8mBDaeiMYw4BBnFhEG55Itd17P5sJz'
    b'O3jH4NPp5DRwRenFp/KxwxeqJTerLylLHlEIgUknwS7lQ6qBqJcjF9J0Q7q/vS/973ZAnxTgBPSOEo3IFqVzNExqrHBPIWGQyCvI'
    b'J8JjxXPIhJZDhmxMSCwFHHv3uXSaW8dgi2BRiJVxBIYyee77+qvrYPSUstxWbU4YMe+y4MzB8Z2n5O4fbgDNmO0SZXw3oP93/nev'
    b'YoaIo7FtsRQhN5oDi1zYgMErZxImjK4rclBKWwS+8lMKWg26iQMyjzVbRLsFMsKdLnoeSTJGMHIQ2AX5NoLINHSPZ+v+2gNRF0WP'
    b'g4ddIMtUewRQez1DF74RPHkFcoj6LOTINmizABNG9IkQ3RXPxxHj1SVK8DlYKPtf8ODwAXC33zyQ5d1gNydsEA1J5VWHt6i1hS2n'
    b'8rHllLISXMhMw7dTHEsoYJvNzXg1/ft05Vx8ic+rnqWs4eHXU8PKdG2mLG/j5qUXssh/Xhxi56ADQeCmv86T6s6rYGVLyy76zcdw'
    b'6tAKMU/vMn/3ENIoWQJir7FN7bZoFJ8mTJBabHvLwYNX2Gch2BnUsPs8FqmQLl5D8vag1qkWdSXXJELFOclvK3P1Uy/hEuqJUZFe'
    b'rpqsD8kBKBeKmespgqjLnCGiW4dd2NawFrlmg1oWTcGcThO1fkPJRg3cITU1Nz1RXIaZTqhZ4Vy0VHSQnT+ph243/c6SaPjgjQE6'
    b'ZFScY8f37IfhYiNJhajwqXLz4SPV5rlLlOCBwO1BntxbakkWA/sGg2z09l6RPxZiWopLpUFWx3uLwPtgpa1UfBx5EKLHBeNXIIj9'
    b'o9oFQ1DZp43g7ho6Pe0yRL/VAGdKbiMSuEoM9Y1h053joL0kZA6HM1nvTVfkfNQyUtWSt88iL32A4ojppaoFst+0347co+pLuCFj'
    b'Iu8OQSAzYM8FO3na/Cglo28uFn7NachFSp51/opyb0ivPaL1ovoD/d7DbREsSTF5z0B6XLVZ3nnl7zU1JwEh9cT6NFb3i/a4gFmw'
    b'gHjTRR+NjmRjnbekjqXTCB4doPJy1vk3jyHVlTiBomiiMdKSja/QBJLnr6SoO6kJSCAELxuiukdpnVhDnRBtZazl7NoPhRynALZe'
    b'h4SdSracGA4xdhihytC8SQqgKfX5K9EADhwesKglJG6QKOKLImhMkLxLFjXJmFbZgnQ3g9tbAhgg+cQvMvTvvkaBoHie7QqISjgu'
    b'oSOxSw2Cz9Qo++4Orvkv5y9fYX9bWhVdOOpeYZlz/hJ22vACW6MDBc7fltZIdlsUkw9vsis/+5j9/W/OnDbZmX/8zdmzeJsJHYg8'
    b'4fDwLHAfTKBB32UbABLqGagHLk5j3i4vEZqsZltfZFUwgebBC0qQs/QtTJZxsLbJwqxNsDyIGutDA4l/cgBHwjSr2YBMxsjnlOuF'
    b'tNAI2Cfe0ttugG+GmY+P4VzY7qTc7Fi5sgXOHsPoyy6+aaEd/dBLWiafo33e/4kGpntOCUoufiAOeBDWIVAqum+Ol8CTThovv+Ht'
    b'Mih2g0e/Q8wrkZ5XvEs6YTDXu47jT51y8Ga663jXR2EuMohNsMyZdOYf/u7D+RH6Pgrfcc64usrZCLhS7mTrXgsEpzgsUIrfU+4Z'
    b'WQFG9q0N0kxCdkWdIGp60DXsJDfYmbPBUVdPXmgOPIQMBe8stLuKf4l8A4lXucoufQSPAThLoJf+YQN79xACMEQebmLqCUbQf/yA'
    b'YAlu/eA0gR1qoE3otxGCP3RPSDQIx1MAN5KloV3f58cVMkMPFdIkCNIc5jKmPZxCg35tAOsR9Ic4HbDw9pecv1vRxbfYiUMnzIVA'
    b'TkkgsuK+hiRGbZ1z1wPpXr+5I+H4KO2C9B6FBzk6ZgbPO+90XYoDvOFtqVEVXp3IyMfYiMS0IYqFaQ7JpdXyND2QUadJDYdcwQIl'
    b'LTr4SY4c7EBW5zwX3l0qurGGY2GuXrcrXlYtCkxW9UDdxDPXxvWt+vXzxXkHlrtusop9zcvSmAze4NOvGpFTy4p1od5Iy4/TFVN2'
    b'qOXLSvSypq/iwSp2MYs7Yc0SLWcyq2TVyy5/NR29kisgBgTHLVTLdoT9vCdXZB98IBYYPx2BQWJ8NtHb+yMEKSWDwqzvsEOtKJkN'
    b'K0eT1xTDRCJoLVEeIZFEvlVaoJiML495BaWoT7qauQtseJHZJdcmsiXVw2mNERlRKKdF6Tru9ux5IJJKcI+csInECZRS/sCJFdM1'
    b'mCHEeTB9FeOoMTK0UAmL1cGDjf3Awe5Scv9sncW3Q2cmoHdryhXHCS/3NjBN49VHyJRwrNw7pbGH8v3ttwmD7/HOFEtYfbkV3aam'
    b'lAHkAL721QEhRP+L85xAWpyYyB7E1QgXG3oYozXlDks4qQA0VGxIlSFxZkhxqCY7CTYalWgDe8gaXGBPQzqlCuM6D3p/fiB7vkeb'
    b'g/Y2XQkx+Lg2qKOGW+Ug9xR3I7xjViK6kbfUf6bCHxPEEvsRk7iTIu4AiYH0gx+nmEKfM/gbotQQFIXiwIVZu/CFhE8EBsJLQJLI'
    b'3iMsmG5thjD/iYiJCkISECXbAYjQhf0A0d6MASIDzQjRc1LbOpi5hIChBNQwVg8Qy3vVCkJDoAzVV3dW1XrqaBlTIXmbj/q/SOzV'
    b'y59+fpFypper/v12uNTSO14QN6LmFtGt8BQU7yFUDvqJ9f6K3m6LtePyZi60gJwxsLQhQ2/GdX5ln1JUyFQ+5wkUbQR7B3E6yCrF'
    b'xSQ3L3bKY8ZKKDQQQVzQLriHQKOwLnH5WeN0xNF7LbxaiHDmfldeKHkeXjQXGT5nO+ef/3u0KVOoBCWNB0tBp6PfZg/+8w7kfDIq'
    b'kBLI2PCWUsmDNLIUIfOKLyFfTj6CV+gHkLn56+3e0eoEz7WjXFl4QrVLPEQloua5UsWTp1IhSsgG8UY9gYKkFSqgoAKAbRwn8QnZ'
    b'zBM+DIvtldfRYw360TUoEUKOAhHEH1NF+cYIBnfSBdHoVd3eiOrEE3lzcFURYeqQ5hXpB0giibPqM7b3mV2wSthEeR+tOLh9k5CF'
    b'Q9hEZGFDthdJ2MDeuqIKleLIK7EVI0XIPLz9/YRDdRx8jbL0aGAYr3TPRFdvldvo0gM+o+vmEWQWD1xD0nfSvXTkggcTbYmJ/9wp'
    b'O56bjP3mNrzSpzYTz39y/uf/dvXS1f/LPRDOLlTL5mZvvzFwGyLW2sBPqxJY5u0MuhPzgCzGX9skp/p0NXi+qvxkBLiqoIHvdnFk'
    b'0HSWYjeDo58QYeeHGmB4gQdt+CB2wZq3n3iPhJeBCB2Ja/J48xoykUN+AZ5uSvE7/+jiOI7O002MYb/D/jToEnhzrM8J2pFQ7rA7'
    b'Ue90WwUzjgbeaH/Vf/hiQAR/3WhzcHdXsILx8W+/nyKByNtbwa0Odt6iAKsA0N/tgOfmILDqdMhzix8L0WWIeMkC1SoByK/0Y6oy'
    b'lcQ/Rx/Uv9tGvO2PD6hKIOT67eTLW3stCdD1V3f6DSpruPmBd+bINX8hg0gsc+H42Z/eJo/BezpQNNfB0ML0SOU9LYhg8h+w9ueC'
    b'6DdFiBhya4UDweRAOs3wyH9bWhpUzN7+c1iMOyvS80s/4/f0OgQgHCiNRNThJv3KKmivU6b1cim4uybu7m/JH8IpGKVwj6JNLK2G'
    b'sqP7EmlVrr3oHlBgSfz6hY5OpIecWUYk6uciagqn147OsxB+Dyfq/8m6gM5OfNHVdUmdMS07RYojD/MN0Z178kotiUQ8XG7J2ySQ'
    b'lLS3KZ88MclgwWZb/sDq3mBuwYYZWegW/vIGga572395g79Q7nZ4W0ahSLRoeb08CPgtRfgR5VwC4SNh8NoZLfZd5BGnUmQWNF8V'
    b'jBbY9PYkV2D5+8GwlqLnSD7k/hFNenEw2JhqKTehot4Uxmz+I0I9RSKDaKq6DFavvLu9rB1N6bjIoH+gujwOU8TaPsMQNxFI57yq'
    b'XSlUixBNJTar+zPejwhdgpDKyS6Bc1nlOxhe7/tOzFcTe8hAQe54ivD8UkzcRQpMle5kEJB41MLyFcHFbYp0L455MfT1thl3xRjn'
    b'hEuIihe6TRAcivYg/TxrBW9Cvw6erqPsvmogPiq98A9qHxemZv/kE0XZxdeljeOALb9xTJDyTfphqjAEPORt+WM+CaJG2jFMBYd0'
    b'RHlME9qsdEOp0xuqoqxUQgcZ4yBFqHh07HVu0q9z99uxIHkCi0T8H8IpTbdxK+Ge5eF4XySKTELhQ2YMIGhYMGM1tiucGSGJA2mB'
    b'gPIIQhJBToW1ueLttfxvpPzkBYvQVcfyoYf8sg86Q8U/DvpFn/9+Lm6WbMxis3V7OmvMel7NHR0ZWViAqEF4xzT+dwTV+syIB5aK'
    b'6bU7MmNXEBF35u0RxXx/7M069eKkuFI5aVWqZat0fZJDdZB6G4zXKFljcqpkVb4wIGkvZY1KtVrD9VilChTYUArVIT1pN7F4Cbt5'
    b'5G2ooCHs4Tb+ekL6ObqSNDZijb8LnC9yj7RCd4TGRzn/xWu1kuVUsjfE74FMvWwwB+B6WGQxhf87zv8AUEsDBBQAAAAIAAAAIVxi'
    b'fF+9NgYAAKETAAAMAAAAYW5hbHlzaXMuY3NzpVjbjqM4EH0faf4BKRop2QlZIORmpNX+x2ofDDaJ1QYj2+l0tjX/vmVDwAbS06N5'
    b'SYMpl+ty6lS5F5UglIe4xvyumArev34JgjBkOJRXTtEiKbb5Lsr61eKOa7Q4RYRSPKziKqcSLcpdfjodhuVXJjjVaFEc81OZ2PVC'
    b'cCHRK5ZLkKhfVrD44+uXDQiXrCasPgeXZO2+NvaNvjJC64IGl619bwSrtXIeA0KC9wrLM6tRNNL4fhOShLmk+AW9UNqEmPNMvFJZ'
    b'cnELbxI3CNf324VK6u+EcBCmGo7v6CwZyc4gGUfNG0gtGinItdBhIUBUM1GrUHGhEa0afV/7atAFq6VZ0PeGgqlUY8bVP6Kh9b/r'
    b'wHzgrGJ69GUVLB5pGZ8y2FWL2hj9XHIDC1oKrvrwpM1bEAWTIJnsVKwOb4zoC4qyRiirB0nKsWavNGswMaKo4LhqlvG+eVvHm/3r'
    b'bZ3A4ypwlpNNAsvbBJZt1nNIAAAkhpOV4IwEHQBalK2y9nsoMWFXhY7NW5bj4uUsxbUmaBEVcZpEWYu0oqC1Rv1+g0cXRLjQQoKv'
    b's8ItHledbBfzeVGL6IdkhVk9hgL8hBqSDbGhEHR+rWqFIH4VflvGx8gEIfm2CrqVaB2XcmUB5IapDxLm7FyHDBQqpDSWelIUwXsJ'
    b'iQwV+48+VBxsAnYmAalRwllNwwtl54tG8SbNwFcNUVUNLkzawk2U7miVWT23VmwPtd2W5IKSclcWmaZvuq2JHHMMJddZgmt1oxJA'
    b'5ECk20n2dFtG2cS+nbXPOBkfp/btdp3mroA/E19JG4r1Mll7YW3jGj0AmHSRtUHxz/grIOzV82Hm+3cr00GS01I/x21XEa3Uz48n'
    b'ULgeAT5wt3KCtzmm4yRF0Ti3nd6WT8YOII4VENOFcTJ7pAtthz0fzmjRoK0lOV9AAY0YouiyXsblHvDiG7bdOZ7Em+g4duUQTfVW'
    b'wMe9Wij8EzlltwsUg4UuBY4zeGz1gBcMw9/6WlHJCqRxfuVYmnflI9U8qkJSWlt6a8nPOncCfnGdPRi+adNtXp9m28nRCXLUHTec'
    b'4QfIp6hO+Ha5D0DPuSheMscwQMyjpoodVNV+nPadR/WGI4emB5x+GPbnR6jn1BNv8JnaTrQosKJ9S+2bjT8JrGe3upw0blae1rkO'
    b'ONrgfIcU6+WMzOqDRmds8m0A9KtrBfG4T7bN2D2GxEiq19QSRclsq9dQrH2ITwUhxMU7VM1PCnefFVepYLeFP5XzhyIEvy+GbefZ'
    b'4smui5lphvosyydypSiuCpqhYjmnwbu4amMkSqa4f7BTJxKKslQw0A3s0M9ldnz4TQY3PTFITPcfZoaPK9LJoOFdr6rj1CoaGwoY'
    b'oYWZa+bagDNmuv3WdLLsCXGPm25nUi60FhXaTyM1Gmiv3H8XAxUWCUlI6QLMuPSki/YK/vg+OqH53nhYP0xtmjPC622G2YHKO67Z'
    b'exNkv4uz75x5R824j+f5sZ07CC2ExHbqhMmPSuNr+6V//QCDowZlCLAsxkLQMAzo27zHUfTtQf2wi+NGwfTSPUzId5yJzzak4eyL'
    b'H2ZN+jmjw8uA9EWSbtP02Hpvx0NkMpFBiWtWYN6tQZT7uRxQalpAYP5OkqMvFBP47cODd4bAvMHjMOrWu+NUTS7I3aoZCfZjZAJx'
    b'PzzZRgZsn8iR7icZbEcB16Zj32g14/SXxsT0QTJmxl6n5pLSEo3h6Smtd+A+ONFrj4QpBNjCuZHIc46XcZyuT/t1fNivH9dZUAN3'
    b'pjucMsxI28dM3ebLkAaVNspoF0VBDBn/M+l4rRK1MOT+d0UJw8uBn45pbG5YlmR/rW3+zmXF2yXFTSF81SKAj1mrI3x2n/nxaUOn'
    b'16suHerXdDyuJ9bo1jqUtC6A5Sj+c/t5ff2A4CqLB2VJd11TlJf9bc1JG37r0xZ5aWsdnc+GiaoJ59Hymmdpz8WWdoL44IgMDdhJ'
    b'Sdzy7pxJ+8Q3qZ/X3JvYxxZ2/wEJJveO6cUp8m9I0afGbLeJfxyN7VwgOoJ3uDqZFZvhYpdIU4dIvfNNfPo8DSFuJC2pVKGk5FpQ'
    b'ArVs21gtwvaLOWT17up5xzWr2mYHBEOBP4JNfFQBNXM0TFw/QPnXL/8DUEsDBBQAAAAIAAAAIVysbijalwoAAMYaAAALAAAAYW5h'
    b'bHlzaXMuanOlWX1v28YZ/79Av8OFQCtqUui8/eXYDtIuXYOlyWB3AwbDGGjxbLGlRI2k7HiJATdRAsdOECewEyWVPGWz27gIOtV2'
    b'Ehlztu8jnr7DnudeKJKWmxYDDIs63vP+9ruTrmfJ6Bi58eEHhGhVnxI/8OxCoJ3HhYJb9gPiVxw78MkoueGZZcstDWvh6ku23GCb'
    b'Ndasa3niL/gBLZmBXRjWunu13t3XuBh4sDJjU2tYY53XvWfr2mKcKS0ENjwB20lcJWRSCxYq1AdSjdV+Cle2WXOfsOdttlzvbdS7'
    b'P7XDW3US3vqRNZdI+KANb3s1+F8nvZUDICDhmxqrNTl5q8Z290n4w8vwQYcIZt29Q9ixHP79HmGNVq++QcK9/W6nrU3llXjHLoGd'
    b'yEBQct4bDbCItdZI2H4oWZFuu8FqLVjZYRvLhLUabLWBZL16jW2+UnLFLtiBoll9q3e3xZod9m49fLBO2OpW72n9qA4zZiFwPeGE'
    b'fx6y57Cz/k3vyTbsXAJHCC3qW6z9Eh4b7HaTsG/XgC3p7i6BAOG8Vu92ExQn7EW7t7GDZrDOC9ba6LYfoy69+2vwhXTfHoJTIxVQ'
    b'gykIEH7OVMs8OhCrUsX06ATPAN2nZd/1xqvlPLFL5iyFp6zIHBXVWde1LjqmVxo3A4qxnbchY+aN8d+d/cvEpasT18YNr1r2jRnb'
    b'Caine5h6nhF41aBo0DnqLej6Qt7mGXligdy8CS8rHrUm7alsVsghxCiZFUWJLxUzvSIpK+Tjj8kJyRZJDYeWZ4MiGYpkSZIFIUht'
    b'yJ6P2zJTdZzf0kDkKZiStE2SKKUuRFnXu/OArWz1VjrS/UTLHeMEwSGnQaIQtvUIcqLBc4JnKWvWeCI9WiNs8wXmvIrmEnAcqAvn'
    b'xOpLbOV1uLocrm4ZBIok3LgPqbjENrdV8bAnj3qPlzGNurvvIPys8TJ8WAOu+ulTp37zhQn+Kdll3TCMpJhs1gjcz+zr1NJPZ3Pa'
    b'RwlRmvLE8PGe+FVGsqd32dPlmIBEcBy7zPPr2vRXECCDlqFrUchQnqhZniL65Nd0IV82S3Sq3+L6HILRY3OzbKn8skuVKiQKGR0d'
    b'JVH2R6uQZp5Rci3qpDaINf6aa8RfgzYqwZQOc3Ed/nR54vK1q0d16AtQRfeL+VeKbuB+Dh4ZLdN5MkEDfc6wraj8dNuSJTMXFQty'
    b'nesXXYphQK8HnF8wmE+Q4BNEfFJsYFYUihS4SHaKkW3x+lVaG0XTh7Wsqs8UFxMzE1VJdIEZx5yV2uAj7wXBkV6QYmXRGUgj5JXo'
    b'D5+4rkPN8jFEBRc6FkRktK+wb/+NQi+Q9uU0aDlaLvUaCwTK8l8d9v0Stm32pkFOQeVqEXuPBlWvTDIjgTc2An3LL7gVOqp57rw2'
    b'lslhRuf6vVhkACQAxP9Chuii/Wczw5lMNpcZGQqKwMMCusjZsltkQLlMTlrOd1pyp3Cs3KCLUAuik3J7NrFfOUItDoHeGWnNoop9'
    b'ZJSc/MQyA/OkbZ70HdsC62RjgGkKzYk3hvZ69z+H4KE2DC1tbKR4dmzgnv+uY/fqtp9h1xC7od9Bs6uz+qvuwf0LI0NAmskp72ZG'
    b'KmOwDUfiAfDarYffvQp3NzhAkIjhH3fC7Xq4DcL3WjAqEX7stfIw/jt86K82WeMwfNGIK3KrHi63QItv4A9QwzNoXIKM9B7eA316'
    b'T2K9bGSoklAoMKcdiqGmJvqUR32MvVnH1BACZRxhtXbIag2VN0MIJEAL2U/7u1Rv7+8QXT/a0d17HT58FuOTSkmxESOJT0Kvadda'
    b'AL157zW+cmFGaJrIBP4GPrkdSVdncolBClmVMAxcViOpuELzbx6Gb1CVA3awE3PayJDMHplfiym8gn3TLs+K1k9QbfiWh/IOTNu5'
    b'Yk5TZyqP1RvAwIigy5HMLDim749qkJuSH4HHTA545jIaMT345iAvh1rTC3xfYAcOjbaMjVj2XIxLybTLWsItxTPEtgZRZnJSaXRr'
    b'8Uyak1n256mn8ZrjRhhiBXfDzjHxPy5JmO6LaqNzUGrlAlRbX1W/WiqZHsY15iXkp16kVFA84kqotZgaQux7A1Yy/a+p9QfskJck'
    b'EzHEIWg2PJgLl60UxsQBmUSWyckZR5b96cifVC+yZ4h+gm8XoFPuFs1tnM6CZhMF10PIo7JDS+IPsfWyFcMg4FBfR6aTp6YGsTKg'
    b'Xwd6NsUGy4LC2CNImodhx1WBts5HJz5g9wVb6fVrMzgMp7g5pxNscG72VRLoQczStJFKoO6hrD6oBqh9PL3vluhg8gQd2B33L9oy'
    b'2HkwyNBvnDcH89XyAIBmiy1p+1ND2OfOlVuPen3StqZSFI47T+FjlMSRrmCTheYAZQ3vxPdIrqBJy56mM7BLypZQB08CohlrfNLz'
    b'rqulkcsMB5VKlTHBISiCyKLrWO/h8fPwwFP4EMD6HysV6n1q+lRPQgGic9tnHNf1dLR46Fw2B5g+03tyD0c+Ln10DleUTGgl7Ol+'
    b'bOYL25OwAa36/zDArVfs+5rs/nz+tpfC79rytCwxwMA9r8KdfYUB1Bipy5Mu3iMAUAiX1o9BA9D6VK/BDMtl+JGZy8HZfha9cg7M'
    b'x5EvBz0er8PdZfZ0jT+ygw5b35FzPyKt89n/tsVu35OAIXzwY+JQQ3qPGuHKOuIGoi4d9qMD2g/vJJk8v3XbHIrs3gdz6qz5SErm'
    b'9wuvG4BalMGbd34V0IhGv1ChjxGk9w/6S+zbtXCvI+WkN4aPtxJvBqIHLP5fDB7wZNj3S/Ko2D9C4iURoF6F0uDgCG6DfOBB6ns1'
    b'TpYn3bcd8BBr3ucpE0dR4pzKkwhj3Kt3EE+qM/RBK9zuYIjDFzz9MNjPdxLwjvQdBwmC8RXcOMRstwGZoT69jZfdf0OebXIAiZc7'
    b'+JjAiO+bnh6F/uTpNwZczMTmZ56o+byYHqWui43QcgvVEs7xWRpccig+foK1oPE+AqDDdBZ829eS4xNoYVJ4viL5tGg7/VlNOHNo'
    b'oGXqff7lF1dATCaFJCS48uPQiEQQTl0QwlTJx4Y9djPfwAPHnE3n9Wz250hPJ0gvXQd/2OWI+Aq/70uyEDoiNlNWnwRXWTbnB23K'
    b'DbQjIGuA4DMg+IaAZsOallf+h+fFrAJJUXdMXDqJ+z+cKei+v1Zhck9Qh+KqrhnoNXlDmAQSAD7wJjV1KswfvbTIp68p8qlrhSlZ'
    b'nDcT4ZZSDWzYPg2MyCnkhLx6iAWeZ+VngkJRxuQOTNL+bD1eFBeU9NpRL110HF2T8FPLGjClLpmFoo5XKAAxYCzCsERW8KQkqPBw'
    b'ZKW+nJdTa3DNKesKpme917Rk0anESmLYi1cvXvnzxOWJRFTl1U9EwiHu5OTRoKbjnopxLKZTSeCI2h4VoPF1LR9lhuB6bKIkmZre'
    b'LP+1YKBX4jmX6FGqKocjXdQKvKsGPkQFMGbsrVj70oOShtobN8uzNJ3/U4sJxeRxJeF41RRk1umofFRaENxBJShPYdlEd0seyN7D'
    b'ITpEDeYRJWTUY9INMCqK6NTEFSe5AaYdu1cxH3gIS2VULJtzx/4sEP0qoConrvjFft7fEEXUH0y/h7PTMJlEIC5baP8KV9zeYovJ'
    b'E63iuVa1EPgaD+1ilp+nPvzgf1BLAwQUAAAACAAAACFcGbmx9TggAADcagAABgAAAGFwcC5qc6U8XXMcx3Hvqcp/GK5la8+8O5JS'
    b'Kg+AIRZFkTHLlMgiFPsBdRUv7vZwS+7tXnb3QCIwqmgFVtGiXPqIYEEJyZBVjC2nVBVaoiyqIr/E/8SPuMN/SH/M9+4BlM0H4nan'
    b'p6enp6e/pmfDsCVWXhHbf/s3QgTTMhZlVST9KljGF/08KyvxglgRyQChBnl/Oo6zqrsRVxfSGH++unVpECaDlgVfxlmZF9DpZpIN'
    b'8pvda//w8j+tXnhj9co1C2gzKZM8c4F+fGn10pU3LKBkPJlWcVEC2PY4jrIlERy+98uDrx4ePPkwaItxPEjo5fzxB/O9T/hlVcQx'
    b'vDr4/Mn84d7srf3ZZ0/hbZpkcVQg6O7Dw/29w39/9+Cr28GOTfUkTSoaqYiAojHAzu5+Or9zb/5gd35/f/6Hj+Z/uAeYyq2yisdR'
    b'lfRxlC92D9/+0rRVBTQMk3iAIz378vCTj2SbPVIV36pezwdxSqMNqjq1xRBHf3Bv9qvHh+99Nnt4Z/7O48N3nuGU0wk0vX75qoMx'
    b'GUcbsUFpgNqinyGDzr/xhktCUqUxwSIxyNZf/IrHELP//nT2KxyKkOI87j+d/c+z+W9vm6Yoi9KtMimZ8oMvvhGHe0/nu/clo7HT'
    b'W5/BtMX87r35x0+coccxChiNjS+FiPr9aRH1t5bUCyGyaExIHu4dfrI3e28X8A7isl8kkwqEhlp2558/RfSHH++L+cN7hx/eESAF'
    b'Yv7rD+AnUjT7w53Zf/5yfn9XzH774PDBu2L29e783qfzB7+Y3b0zu/u4G7TVcMU0xeFC7iJwJe5+KU5KZPK5Jf70lVDj0oAGQT9K'
    b'+9M0qgBLuF1NQAizHfgvr6KUdtdaNQF0VSbftcVPwxcAbgdewt9sh3DDL2zc+WmP0e5I9JMi7tNmaWTQ7MntJgbxUsHSKT7c+2b2'
    b'CNZj/8782aPDvXsOz+4+hifNsP3jOeUyCmhfyLr9x8i6Izg1nOwoFgF3kE1D+PFTZg9iNoxCUJ85wJsoTRs48+Czw32cRV107Nna'
    b'bFjAsueVnuN5op6P50lW40m2iCdZnSfDM3V+XDwjYH/P//jR/NdPG3aTFKP5J7eF5hxKwvzRE9BhrHPN3MXsg/cFKITDD+4dPLkN'
    b'e//Tg/8FqXn7Q9ht8zv7s0f3xZn5x+8LaDz4+t35f7w7/+0Hi9j2kvjTx6LOu4bXnlB9K4baTH1JfF/gS/5LAqc4TKMaNluPUv7q'
    b'PMc/tnrrg/FIBjC2reFQQtek0gLus8mtimncaysdWE0jBrLFE01BfhOB4U8XOlQj1YP19pqtuBU3cIu7PUvVS+r0NVupL+622fNn'
    b'V0bjSWpPjckwk+7iC29SViu/UootKkt3CnqBXVpOOHMgbto409QnM59W/XwcX47W2SIaH+NiCn+dZnt2FSA0c9tM4psgoTgjtLxg'
    b'XuFpEhfDvBhHWT8mG0kOCrxnXwR9APQj4AV7EbJjihDpJHCXIQDjjCY6KuOLScp4mEPy7SXwI7JpmvLTFSZbvmJMvCC6t6SV35re'
    b'RXRT/QQyK3RPhlFaxtASb8a4RvRYk+V8mlXlq1vXpuioZfFN8ZM4uvF6NAnZ3UvjCpcIObzWYxqvmcdsOl5n3w17ur2UA3FhMxnE'
    b'wEoACtDlxPbhNOujYhIxe5hhFW0A8hSk5Q1QZm2xGaXTuKVWiUmNU0Ch3dN+EcNKXjD9eWRg/FCEGlMLenX1E/TXvy1oGkycWCH2'
    b'UQ/k8fk8qwA19KH2ZWWMqmmBdNPzjjOZ9WlV5VmYosy12f9qizw7nyb9G7BgMNc+rEvTrBQbAkYByxsEEoOaFlK1NSEuSiDTUMbV'
    b'uQpcLmiIwyAqkqhDRKCvhn9t1igynPk2IACXpCzjQWARbgaMBoMLm0Dw5QQc5SwuwqCPkwz0dFvPwa6cbFMZIrPy9euaL4C/iCdp'
    b'1I/Pj5J0UMRZ2O12r6xfByq6MGiRxGWIHbpjELhwLRm0yQT2SOWiIF4hzGFGogSBS6vVMPwggW0cydBGbCtSA+kuBGAHVmGsbCOU'
    b'Uo4REcK2upNosFpFRRW+DAt1Omgte6jLIrQwcqzULaZZ2R2ClgoLUr5d0iJiZWWFlZJ8/t73oEnqHKtRvaFmUjdWIz3XqNh0qOBg'
    b'7FtR4Q9DKq02zCSZxBgRNEyZEJRra84U2vZAbXsGve71PMnC4GdBq1cbZZRXOa/U4t2TjDcCS0rLoo+7lyc+KfLBtF+VIC49nokl'
    b'ziluc1cgTmJUtA+Oz+/mu78X80+eHTwFx0mZVGvzDeJ+PgAxwZ0ZlVtZP3gO2We1G8Jq6AmR3jLauDuKuL2lENmNKIrYuGwzo0/B'
    b'HsSFp9Ed4j8Z/anwz46iC/qTn9EFK3ch6o/CUNpskXCiQPTX+I04K3AYYF48WEt68BhUk0CAFRpmQQv++q1Dbq2gtXfyJCyiodAQ'
    b'XzLxoPA9NdFv4BTHkj9GFcydbsRbnhCswQaNISrPC/R6s3ycZPwQ3yItBmh6wBoZla4Bgl5X+4+htRRt4k0yKLtpnG1UI1tvnrAw'
    b'6yXZJtMAE/7z7Y/Ql4mAZGK4Qk/OtyEDpUr8+e0PwSPbhVgEPevTIFPgsM9374mDL3bnbz053HsowMMW84/fnr/zpfKpd5yVpoHQ'
    b'6qqJi1P2zB1Ytm4ryDfay8HwTABLRSi6VX4xuRUPwpdpMc+cPg0OM7W0dNMZ2gvf9aSaZy6nfPR8V0iXEvxOwwJPJ+jjXY2Sogy9'
    b'hcVdiboU/AHcyEXoyvsE+oAhM87HJq0dWQU0CizNZB+SXstezMpaZDCEKxJVt0z+JRY/+xkhXAUpJbgWv0Ywu19LVCN0Xi8URQ4G'
    b'0M1TXHpNHHz5GWgOijXvPp79RgeVWubZjaqaaNahHU/0utAUShu0rABwNtDMthxJr3hv435Eijfl4/XeUfRSHPjrDyBOEAfPnkBw'
    b'h2TP738z/3r/cG8fQ4j53juWNJrxlTgg7TTSkniDzGVoCIH1K63XUl3gquq3m/z2OsECcNUt+zkIEcABGLzYVC+u99RW2LGs+qlT'
    b'AjWZICCRlDDXGOiJkgw1MyicF0uMGDr5sDPM04E4d7UrzrHbTpwV4ykGB6MIekcQ8ZBnPMqLqtsQ9pGsomjahh2EH0WwwuWzbC2T'
    b'ChYXvfdwk1otm1vxb3ZlqDWU6bpKZ+c22yICbQ6cizCK3YQ/LdjvL+0ov0Zulnxy7ipQhaOSaUeygKnTfgwKvr1OghUhjldWxDr+'
    b'PQtTXRLrjMQ4L+TuXcqSKolSTjiGGCbpvYnOPdJ4DbUx0Qi/bHcagFnTqBAgaPkSTTxfYZpDl7FGtuQgUvjJKTdyL8dVjbZF3wGb'
    b'W8YeLQRgE2JhYDKsVWuigYFcZ44WteZIKcxybVsuWdvPgbrVNM8alQsJkJj98WU46fiTBli+WbahJEoXoQMhfUQNQc/L7kgwA2Fx'
    b'xYD4PhGIAf4iY28ZgxfQsyPiglZXmTNnGssakCisgdl0IxBxukOE1GDtGQAs83sBrJE6byqjPC/j82pCjl1z57js2j9rG6V5n+wp'
    b'eq5V3s/ZEw9GVTUplwJU9UdALNW33LRIpan8x2uXDfZREQ+NuAEQuGdR0R9djYpoXJKvprnfdph+XC9eira1Asf14NSGE9McRxhu'
    b'6rYTnqgeI4hN82JLxZKrCBOql9SjDUE24G3cH5yaEWxXl+XLIrrpvVFZGO81Z2DgJeVcdHdKxOi3yp/KBnFxFUgPm6LUeDxJwGuN'
    b'0mt53wkXeFEH8RCUdclqX3n1rBVezfM0jrKWdFccz2kjzwdOH+kKdRRC1/HlMUDiTmBH7f3SjF23NLsRK8Rsr9mzod/KuQm35SMj'
    b'XjJkgLUHo6YWsAt7tELTJdh2rTNKIDLiX743CBNYEWvB66cFOLJBb9kyVxNooaiI/0ZTjJVOSwgIg2C7AVhCL+HPD+RUFO9qmwlc'
    b'qbgcoSexIkGBdqZq2YUEv2Yzyaflmzg05qTVi4v4YjjR4ODCnBNVAvzbKPLpREBEi6m1KgeXbwQqTiT4YpKjlw0+TdQv8pL9HIbf'
    b'SDbjUoyidCj6BQogzQsQll01xCA38+DFNbTzYoCTOIG4zQCRyRq67xLraUfcHCVpLMIa0yiH4LKGjZNindmquHTdybQchcFljBVk'
    b'IAKrdUqwxGEcoVs6gturCYU9JJ0tgw0X9+SKCKF7x+J2C3qEdBhglgT9qBAPCWhDfF8jczWC8nGRzCUmlhMVImiRLFlhjUlDw4bF'
    b'3IS1f/3k5wD0idzWnMHyNndRw1CP+THzAkBgqAC6g09IE2X9zGsyWtppR6Au2BzQcJW234VnuwnD8VCIyk0eDiin38cIM+93aVNC'
    b'fGwGJ7xufhWnblbYdAbOugEqhdkeJsyRImXUK7h25TyE0Y/muxBD7+3OHuyL2e+ezh/+nLISbsjz8fsNJ8lP6YgQj74e3MGofO8b'
    b'PyqH9yYOUuvuLCtr9FVSf6EqBKDUgre+GaekNQxMwKobWLKP/FtrmvVKr1l+TATcvwXOySgZDGJ0FU8oPHU/pgbrgaJQnpPH9a8T'
    b'sDcHa3icIntGHZwLYHUX1p6ZdQTEi6FPpwLc3plJySPm6XgcFVsd4/a5iC28qn6EGCQfejjA4d7T2d2vKY1y/92gjlt5ii5mLhEh'
    b'ZPTT4jYs2nBKTCShq3XVYvx/X3lVCyjXbmYJ4Q6e3AucvSzPrNCaW0mpRgKidSLgn6dxsbVKAVtenEvTMFjDLduRmHoAonJ8/ThN'
    b'3dQCvHARAG+qIs82ajNThK1RH6UU1CBuOK4mgydo0zTSh0W2rZVpuxvxVltm5XoiHwovxS/zda2a8YV9NaWMbWNu0LO/MqvLylAd'
    b'ZUihlaLgMzJ8kbnI43R4lJXgRVg0TKKdFC8GvRfNOHIEj2fcuWufHVmgUmsx6q51VO9RT6ejJsE9SDbt3AsYmmgyAXUTGohKHh5J'
    b'1GRW2hYG1M+BXJwOHtAbWHxq6RN2sahTOV0vYQJTJBeVPU/UygBattiSAjbwQLNnXWFZePyOBIblaDj/sTC1LFXl2s8GB5q1scxj'
    b'+PlFpUZUPGfSBRSKuM7tNHM1D53yLNXTkqq+o3Ebe8fUTF2oBZzPow0xpHIBWxyBCxKXSyrnpF7o1SKBptPuJdFoT9bsgxbXuKxZ'
    b'8VNPY5S6tI5Ta1wnGiSdq87GZSepTK0I0KDPM33WTZnpV3zX9IRUB6OovHIzC50Dfd7pKhCxXFMTvEnseCTCTLVtEa0uEiwDSES3'
    b'04jGhHam1cTOUTkSVp7rlDpkCjT0jqccSY1jYnGR5bGZ5VkTMiO4kxwbwoVNXOFBDpSsJmopGyNOKmIce0zzJ+xvfTb/7e7si11Z'
    b'lIH+kEkLX43K8kpxMUpSMXv39vzRE5PAXuznNB23HuVXLDgbh/+rCFzMgrS3Tbzr+eBMPP/G2ZFjVTb5HJ6W05HsrK2A2fCCMmTf'
    b'R9php88ojlBmqElWKbz5Q3gXtrpJVsZFBSpMa4w1e1JYIfrs0fxr8Bs+35/95jP2k6i4VMye/G5+F4svzVH4JqeQeHKtnrb00vmv'
    b'nSJQeGxmMpKGQlYIQDMGaVxh0M/TYJlmogyMOQzz7Px6Ptjyp/sqvNNT9Kx6gyIRSlMYbyVk54Bo6zUdibBhxMEbuPoXzBjwwYwt'
    b'i2omXJuC5LhFLL2xqxAsXdZkPUyrQENyfIGA3B+LagRQg3pH9pw/swdaeo4agIWIlv0JOQeAO03OWKCqfoN6b/ZGnYoZpewCGQ3Y'
    b'z9IV7CqMXSdklJTIP6G/APLIT7K+5TbV8+FWHLHsJbn98FeqeC+vb6NVCXQdTyx7WfEFKO2HWjLZAdU6subD2mU8KwGWIqLbClLb'
    b'n5bhNiZBQKBX+0WepkvYumMj3mmzyFrC56wiBgJltZVS+H+1gF1UVFth0IEB8w0cE2sg7fNkPkSu4bBrs6RSxfeBBYebkvf4eWgB'
    b'NSp3KMIZfDtN+klyxncnSVkd4SxGVX9ExWyuOZI1EStshN3DF8pfelYH0VA6lDv6xzW80TZVglaepZWL4De9TC76zThCJ8urejBq'
    b'4mssMjj4/DYYEaoJd0qjcffIUS1nwr8oMHtv18ZgYlo1QzeYNS4uHmoAH5WXqykeRxPKnMmqE9vbapsynLa8kaI3VpNzZ2fdTZEl'
    b'OWVcZbnsO3PJwARQnHuXTpu1sVxKn3NnnX2OrbWzWOoMGa7U5XqutfkrcTNFmbZkqo5nRdFgQPG8PenzKYWE9MMf7NlF6wzC51lW'
    b'ctmV2GOVkEFXrxFy2qwKIWsdKMGqKlQUOfCs2CbscuA1f7l7a2d6Tq2O4ki3BDy8gVwpWEHisZbPlw7Vc+107ywAUDGI8f59/eBm'
    b'PIgWXAXPXzCUq5JFcm7WZIUoGLV4UpW9Rj+HIkhvYWUHTx9oh8zYVU4zKDPJqORe1fWp0lx+q72FC9N8TlbbUWBHTihBBH1XR8ZO'
    b'h5GFdZ1fqg1pQPysx7r07GiKrdaykqh13yagdEhyamkllTQPF28HK4lJnomTx8Q3aOacSHXNEuaet1KTpNkJOtzbPdx9QvetHt5T'
    b'/mqDY/Mt9SFa1cUqj0NT6NGRcvyt9Z5li6kWyDqLxZn6eUNNWX27yw4LV1ntblmIZaW3ykmkqqeDP30coCjI6XD6CfHW80/etJuy'
    b'T9xoR/HYJxk0g2sKcbsXXlmyqTMlFdSWmqgRN8Cir4Ib7IQ37SZwtzpB7k1QYUHgQaOJctGrlgxF3WnxxhU/EC+5iTEKxTSUHVgk'
    b'A6t8mMlx9DRmA8W2HnsQg8OWNrBUr+8EFzYeT6qtDiHFR6pVe/Tk4PdP8UyH0/6He/uzdz4SXpHbU6+o0miKZSUNcmemfEtEjztM'
    b'NqYFjcbsw2pkbcAIWkkrFyqTzzqwJRMw9KOJzJmSfC4qLW65ZoWZ4meBFSWcfS01LQxd2zqjl+WolvAxiTaNE412mlDK99JrKulE'
    b'oHX3Fsuv2LrTTd9XnKeVFXOnifMbt+dvfSb4OindQ6MKQ1KjtTbwUGWzSpXoi1PMMe7BN4h4jHat1psJ74E8RWWe9druZSp11ZWu'
    b'HrV5QsSWskWgDbdi6cqUDbrZ6vWsRIBU1UNYA/Brp+uNNl2e2R6xnpZvREes/nJaao6TGbYK5DMcJgLZvh4NNkC94c5CTvMjXsyy'
    b'YORdNDJodCgaOCjHaDx4PJiUld93xQ1prYVhx25u2j5tiarJPx7nm/F5QBHmwyEYEKdi3teKXk5Y3p329dMlMIK3nkNJLXIOwwTt'
    b'PFGDjpVPwnf9V72ujjoaDbB3fYSKiq7I6zFob8kEe3EBmyQut7GcQ3l9T+WRrbtjtpfs1qbIwzGCtQyJhFX3dAwID4UiIj3dYZGP'
    b'L0hv13N+JT2u58s3c4bS5eWXfs7HntSw5Z2b9hx76ZHlF/9ZPKj1WWTBFXf/EguumTuMC14gja3BOFrrC5b6GEhaLgTUKf36HG2X'
    b'FVzuRoycrnBGhIinmTuKm2ZCZ81vpG3J8S/srq5/kebRoMPNnmujabRcGz9Gjgar1NWPj5PB0eJLWoIjuRMy02rfBfIUhl3o1wDd'
    b'LdOkH4eufrCKAGGbf/sSQDwaWU0TUAtUEIqPV7UZbdQQwC/gnH3jyjpXhLbQXMpqmynVrm4hU5Ns400QlTCzkMmi/AwvgVzO+1Ea'
    b'y5twwY2886NrYAW2x9GtZDwdXywiQvVaspFU5ZL4u52GQVDhSZTrUdFGh38yrWD/65ztOClLwK9XFsCa7iQStLz/atMub4uqQHfY'
    b'nWYJKuZQ4kULR6dX0tkwLhaTUlMA3i1THOSNfBCHiwZdZCyZEufqiZ6qHHqRaecU9KAzjgq8VxlI8puvMtoC5O4OPiRiFUQi0+Zy'
    b'wfqdXeGfLRu3Zli7l0KbihHRRbVhlx5arfrJRxlLd9BiEb+iczQiu0O9neywhFnsyeohrU6SIqwNls1thciKTr18SX6rwRmTdOGx'
    b'ENfT2TDqci2T4Vyx1Vijwu6RZLCaeFEUJZs0ljrCpBQsv1f3e4so24ghVgfE3VE1Ti/Sl3a4pzcM3otSV2hopflizThBfr+OlYrw'
    b'E3gB/8Nmw5bolm6JbmFLdAtbTHIFhuHu8D/TxX3o/xV6DfsJ/z8pzsSdv4cNBU0MqUzFJj+WVTzh8/GtoBHAsgEWem+OsFFsVvK+'
    b'QV7Cr8X8aVQ7rHMslYjXpOTlKZcF9RvOvIQL0zAKmTBD8mxbNYuAuZEjDcLR9Nvjtblf/YCNbxUMrI1fK28ADGaLw0NbXG8+OiNr'
    b'qG6Le8dc0gYjb1SJlRbr6+5JlWCwrieccoq6DYRUEo/XwZZVJ1du3U7RLa9T07BK9AycB+ZwnPq0ZVfMicgvDawm62BXN9q+sgR0'
    b'Ngl+AszRO1ZwhP8a7b0HBUpKB1nRelsogQD+SJ23YXSePiGDXk3hGOu2BZkuiU4WFyw0NzbBXtWyqs6zzoEYeJFXogkzyYNOPyrI'
    b'gXRzhqauTgWuOqylgNagSpPNWKaI/KMxD4M8CoOo4+K5S5etEBhfXT23uupjVVeBmktSvUorJyToR9k1td/l9YzQdSFb6LGfsPWF'
    b'GZxVRS0pKFEuOyC6utfRMoDbwPsOO0JOy3pZkq27MInz5Pb8X38uE25UPvTs0fzh3sGTD7E+Gr/j8/6nyETPNT5rZZ78KTfVzHJS'
    b'6Iix9OfgHA5zrsmOB+gNWgu+6GJKpB3OYHBgsZJh/d3hpC5tdPUKVROUZ5RpU5/bcXINmgOewVMHEeZ4zRJSKnjw01xWkstK4Wi0'
    b'TKuboPTSkzprZA16VOKInR4nld7k9l9C/Wk0hJvZaOYCcdeEYSCzTcEdRysmJqwlcl00rabATju6GOMPcYmk8geviD71o+f37SM0'
    b'+1qXqx+3ua4T1cOO2l9utkqWhvh3V93sgrr73nDbVhGtgphFVeLY1S4Rj2oufqQVsB6GrwJHTeFZf1rAtKkAeUKXbZe5MiYC0cQc'
    b'3iL4mo06lnJknk35urwfdtRnbNad2yy6tMnOIyHVC4r7+WuKa8QyqwADEGARYGmrXGLVCb+I2Fxi7QyTOB3YPSSmtN5iX2t+Qd53'
    b'7CyAPcGCgwaEpcOamPmiVYeXxuoWcj9QgaF/4gm4NLOcz2K16la7AfHR6LhbYGFSElxDZVjqCzkZ5aw+K9OD7kTZuuUofrS8enG/'
    b'X9NUW66us7ocfRPe+EfnZKsuB2cFdW2aLcnvX6jL01xu7hTJxPL7Wku1L25Z/iNSoxLxqgNMIJ8Y8mtnws6JGBZTFXkqU8X6GrM5'
    b'eMIRWOxq1rBMcw4O6p8EY0GQRdNoc+RDx4zQwe5kgLR4+I3uPBWp3UmE6kU67iQMCN2i/3URmQT2LukfgwdYcDMvbpSTiPaCmXCz'
    b'5gqD72hw8YogZdoZcS4JViEaYo67Rgn/MVJyGQT5LOo40kq3qnAbc2+b+IUILWck7G39TaYlYbvchZEn+QU750tMWqaai5TABY9/'
    b'GJUj357JIninKF6mSc+YUnHKKzIo0hmjESd4usluGowwyNd4Vbuoyp8k1cgoiFOwj85auwqkA2GbzlLi6hpS7lOtcuk/fA7qnXla'
    b'fGg8S7E+d+eLu3tqHoOIlByiu8Qs2hM0TRtU0mlxxftuUcMn+AynDfNALTfoIqUmfhRvld0k66fTAQSEmmxcADMH6whAhzp5hrdW'
    b'G/hgL90p9GdrANZyyj2t0Z1YcfnVep6L/nzg/h2qglKY3OVDTYhnjGUTve6S2DZBd2strsapm7f1qH/DsZQLJGWBxsaaGTWucxDB'
    b'ekC4F2fYc2kTR3HRSAKWXOcE52Iko0zG9GmsQE2KjbYx2e5Rpvl0gayv0qx0Cr6uLCi7Gqo6oOPqj9y7jRKsZyl/fvM8ZZgGtqTW'
    b'S1mV/xiYF26vgya4sRT06fZ9sNNgFhbsoLpxAwXmK4X6XUZQbhtx1bxJ6iIjlkzaqMFf8uq1+ES9ZLYpGVoJXjzpk3XyxaAHdkle'
    b'h7SuNp46JX4SJZWYZlWS0rcG6LQyqyL+KB8MW2A+pcI7QNQObn5BYqjS/uvxEG/+05rgUUxS6c8RSPVxLkvGhO9iEY3jkPOrR7Ux'
    b'z3TZ2dFRKBqeN3Ol1UKneMBREmfpFFsBXpHzsBZMQeNShJ5g1IAcZcSfZWUdZDxBzWVjoxZPJMmSyiVeHmaepescZ9X5OCYyOD3Q'
    b'0FDLyNW+CfYYMzDye++z/fephoouhVEJzL/dwW+tz+//kf7UvlGnyK9/FVZqpBtgSkIvedHiz3y0mj/bhmcM5tNtViWCvhmuP9Bb'
    b'4omAVarA17vb6mqR2+h8AKhtJe8ahnK/ANR2ruVL6LU1840coX9SEZH8Co6QP/idPTw08Q9qcgZrq9DfqTFCxmA1qZusfwE/C9f0'
    b'YdYRnSZhnECRrKr1pc8g4rkKvu7ylpLn5g03Tuq3K4AxqOg78iMA6rMCi78My3vXfDaAenQGSZTm6ASXo/wmMDVKw1ZTRChN5mL0'
    b'/k4/IqxcjMTwyItgWDP67OqnwKYSDw2bNK2lUr0I5YR8XbvAytil4XotHkbTtKrdauPae4nCDU50iiN2HQmjl7AKlpXSdpO6YzPp'
    b'6ypy0pwq7brKaixfPUocvbJzKp+IPUGsl5P7w8hC1uPETpeQdc5g0adX7Prcvc8cVXV07GQ18xpKdmpTd1OltUi+ISHqpEO1RJF1'
    b'+us/VvWX5k+PTZ02XJB264SO2vJqwlZnfQRy3KJue/PkU9k6fX9tUvI56ZA+tpulXHZ97B0tftKS13Gjd6rFTu1SU+BR/7SjFc+6'
    b'EZEdoMqvxq1aH2AzX5Djz7KpzvYHPiYI2cbqvihN85vxgD7zYRtL80tZ8V5b20z9BTmy4NjAtT/SXraN1cY2eZVf/bWsNJYZegpd'
    b'HQbrSdL5KdHrbjUGBP/eDarkfNq89WScpEyqXX1mkmjP890/N69kAkS5B/XeUEd15iM+XFLgamUauwKztS3dx2VwV/tUth3G6PE5'
    b'OZE8BVVAfiC3LS+khgbzdmuNokUke9cU2dec/dc34Es+rfuUdNxF9IBKKUvra4s7LZrl/wNQSwMEFAAAAAgAAAAhXL22AHiZZAAA'
    b'+GQAABQAAABhc3NldHMvc2VvdWx0ZWNoLnBuZ0y4ZVRb0dYFirsEd4fixaW4u7u7Q5Hi7iGUYC3u7i7FoTjF3S1Qirv749437vfe'
    b'jzMyzkmyd/Zca8pKtJqKLDoKMQoUFBS6vJyUBhQUNNLHBYeE8PFknrsi4uMF2l1DVgKqZpL08OMGzlZcWRwKqj4e9cUc/uMe2VVO'
    b'3x0KCqP/Pxf0sEuZFRSUVay8lLiWj8lp19dx7aXk/UczS92ooqFDB+8SdW0QvQrTALHuo/KZnZEOS4uFL0ulddtX3RivjtG8aU6m'
    b'iDCQUUPCHmVGPjg8VA6UqK5ZhkwBwG6CqSeKxFq4gC5/FEtgzsOWbolOICQuT0BNVm6xmnpvyXkX+XIvcr+37j8VmON/3vg+O9vm'
    b'ndt177vmeNq8ZOJ/Wg6O7guLIvc7cJ6ZRaQIuBAssJVmO35nmvGbsXndgj+8D5oJlVIQLNt1m8n/1m7fYldqN9aPKfqSElfpaVSz'
    b'6y4gcvcbFnO9dCuGwu/g2ftBhJOT8x+M6fNZ7gtNmjqYMSfoQv81SLlJGo4mFzcbJ5C2nepJy+M4UZb80Wg4T/SlX/TFCM34JepB'
    b'1e8x+NE7Xa5QxDiznarGXf8m/yDpoM751JhsCQSgjEfpue/Y8oWgBkWAwWABsXiWTx2G4yDeOo0m7fd40OR3MwVCbkICBFUlDFg+'
    b'nENGl6cNxur0Ud/Vhdyz/KT7lIMKpHxPpQj8BoOpy6K4mPOO827B1zIiIqINMTbmoTbTm4I0u8I4WelUKYr+iNO0pPcsRwsVJISu'
    b'TxKFeVGiNALF7aoHPnLD4QlB5zi9ndF3Je4iU9OwpxFX8/3CvQ98mbVbCnKXPdHO32tAZanmY8x2Uk+BqabSMjLAOjE0z/i0hHyY'
    b'fjhCBJvu9LSucbvoFQ2BRyn2o6gK2BLbNHHhY6kxKVXGV8H7reD390nPm1yTZ0WBzwX3OYtq3cHD86hs62fP8noJk/oxVO+pWlO6'
    b'N/7RNcEUkogLr0UHdMXVWME91TRe6DnQ6IjQv183HOi482i1RnZf0NS9Xnpp4l/q4xQbgYkc52KFBJZC1AhmYAzJOZKWU9/BJDdc'
    b'jkVRNonKZSoDZguw6lRHK/zPKSIWubPUCx8DWbQiwxsS5Yj8Ic+c2H0H/BABAntSaSRwIdM9MOcSGS6pcmokjWW6dWGEQjPc9lMo'
    b'+R0TWiKh1Ht/QlpEBNIaTFh459ogLbNx0GUr8TMAjIQBl3GAJ4yagdF3FoYEIZgyDaIovnc39lg1GNUs6DD+KjP0AGOTh6gVDpxx'
    b'aTrmUbZX6pa3zllyOywyfMMi9pv0v83JmcGCREPfaWBjPBkjoQUZZkr45CwKrjL4ZQkYGcsMHUjGekcTv6CQ2Z8sI9pweziiUMRM'
    b'liXupobU9s3WIY67bA+71cpJlqYxDX5yy763Dp1ht2aWuBYr41w3OBLg5JTBQD2YmJerR88qxUpdsFZvEy/dPLfXck6dsoPu6mdT'
    b'XBYp8da2Mw+Kj0SwMUfloF1z/GqVWDkykiZYRrVTKHYe/8u1MFY5Xy16wSd3+rzeqbP9vEPKx/67jemcOUP+/f2BZLzQxX57FABf'
    b'np8bGXWTT7Oh0m362yUYvBJOTK0JrI25QG3V/sWcFDEgjSUCb+mida1Ff7Y4LpEFVA90UMnz16MNfW6NTVnXVCp+6iLYkuxJv12p'
    b'er9vs5MZusgbGiJGJE37PIvkiZZqSVzoz/bvNZ7xa3GcolGVSOdF32kOsljsme84eiFXoUYiyi5Fj2fX3NbTYstOurTq43xW+H3+'
    b'c+9+OONunS6tOJXCFrzh9GQbvhMRDgrP506SlhhXFxX0C5ygTML3Waj0WooMbeOl36WUVS8Czl7frPXqpislfKR+0eS4V8dEhiRM'
    b'CyZG5AWJHmrSwCN/fVHkjZ68jGMZGAMqlyheYgeuS3NyPkURhuUP2Mwkz3Plc7TWi5e1KE1NfIc3XtIf1solTHGksISkqGqHwQ0w'
    b'20EDPLl/HoFtX/7x9fw5Z/2MnzHMDh9xZITivsRTXfmUAgKUjIfR0ritfI6od2/ZHA7//CNRnYywZd5HbzEg2mREWM03y9+gqSJO'
    b'HyktHqgQWPBq0W0byJTXNKjwjNCTfK7+2vMv57IhTji2WpvctrJpPNOSKx95o6Fu+a9FIxVlncvvkc4lz/YgVoO0o7660YvwSAtI'
    b'd40lJKJ4q0pzZebYfzytVK3fKhsG7MeLjMAhOUvo3EtLbcN6xCXQ/YF7xTmU0iHHmz8SGrTgEDkW07sbzxnbcaucx1AsCVBj9/2N'
    b'7CneIbDH8YSk/Z/4UY4ytDlJ35ejf49tiDX7c81QE1K3DZuRK59OpC7fFIgHpb2RYoxpaQqxnMWGq6mkYK+w+r6phiStljKwJt0l'
    b'p5Hf8jXBEbNJopzJLwWHvQi0rMVmdPIb1MvFyPSYlhIklKpuj7lRG+vedp3d5KMgLbRMngutoOg8ar0msN95ixi8Tb7cNWYv+Juo'
    b't4SMElqCqEDAJt0bN4tOjd3eITGxlFVuhIVmuVvRPOCIH1yJOBF94VFBeVKkxlOwfmwGP8B8Pw/6WcTyDg74619o9t+cVjkKNd95'
    b'txKb8pjjz9fl+UhIC5EyTTq4MS0ef33z97Os7aZ5pgdSLpWKXbLBk0LPENoErn+M80h2tFVlLwzICDxpqq/P34lHDPtdm0LbtIJ9'
    b'4L5VF31pzf8RR0aZtmW/LP6doyGIK6tVx4JptK7T757yvvL5Ke64YPPY760vhA8Uomai4+GsFmhnxr6n8MyWpTCu74cfN3jypy7f'
    b'kQpXN2by2qk7vkkomyhe2XM5nXMIzaGoVZqiULxoyF4mUnyTmctqQ+1VsY1cEpGMiDiCfRrLRfEM1UUazZEi8WyonZ51f9GF+Jbx'
    b'LPUaiRPIqP4IlUe+MNZMKYQVs80ajoRkIXhRFbRJedQ7CWmi3f7xdfvGiau4pk1qKiJ4TPtMuWesm5W/v+ugiugnGuEfsOsEhSgH'
    b'vYfGfo7bYr74kri7PrPF001DbbzB2nZA0fuNEwSvbDeywSvvXVD+vs1CoMG0DKMEnkhlsAMQ3gnRDBWHixhlT+JnYZLNs8gnzpg1'
    b'Xxgc1a4JZkLGKj7NQBUM6RY9FsFIWZWadQCYCDYc38FJUry5qRNCsDXbe3dxB+YNprrqjk8chWocGxw4SGulbgrQ8T14dEpEag2R'
    b'6nA704qnv+jEAC+202/889S+Mk1xW2LzD9jaXcCcyoo9kN8fP3w/WmDG7BgrLKDXyoEozfH00QnDtfRMmbyerZXM8hWVu021v32B'
    b'09E0FAdhbMj84IiZRiwe/gS3ps0lxtGtK2ltcI5lW42mZbbQKD7An2w/krNR4XnqUmaEDcg9CG5873cvyOzeb7RuNny/PBmo+9PG'
    b'zJ6regs3/Pvvlx9uN/jg0zl4PzwA47tuz9PCgBnBbS5Io9J365S0k9ThTAB86DhYFeZ/lmNjp+WVR0SfLBtiKSWzBjEZXR1Iubof'
    b'IdQsUw8KByL/bMsvqX+nK65V2n0yyX9Ke2yVMbbZztnI0UbojQyWbOcrYUEOuaJLk3tP35Dbvemjh+a/eZUflbhkEYYp0SSDqyx+'
    b'kyIJaIfuQgXV/cR1pKnjo9UgBuPLaKeZyiJ3bKHRV5kPNHe/nrqUEmXQPL1b2x6iXFWgLW3REtshKOxhzdu+nuwxzmi2Lw1nsVqu'
    b'b2P657+YT4C4s0Kzv2sNP/3YbqsYmr2WoExmborQikfqBWTA90HbzJwTYQgprF3e1gYLX7Ezb/+tUfuSUrYbcUu1dPvcxtEFbr9t'
    b'7dGFhk7ChAaJ30ljCXMMdesVoO+633DJ0rIuyIPRbHwAn/+oKcoJNIFynCSZGn/Rdk7lpd+sEUGhauZQ2WPZ/4o5b/ZLaOeyIToq'
    b'BpGEUF1Z8iVwS7qhf9rubLyL1DK5nQEdIuP8PHUZNss2s4kt1/FbblKRsC97RUza/EaqohpjpvbIfvWljTUp3k20P3qO/RPa32eZ'
    b'1+DNFYMCCmjom81zTZMdexGkn4d8jdyEdpd2Vj74YZn7t1yF3bnaIl5vFgoewOoCEi1g/pr0kbLnsSg49he32nDeFVK1YhCmdOnu'
    b'84QbpyzZk9z9kWVyFK49vpmZp5onCz7HtauQfqMn63rNnBISeC5xZlXcun5n92dovWv8kZtr+h2MLDoF5vhzMmY4MTi4VrX5w1fk'
    b'+22oUkh8+M0OvXUlzXpgJHy9/UEh7GYpB6yjKqJrkhRPXb2ddljmeVId7JqS0lkq6snwbhFVa6cucSF77Rzjl12Fh110kAeS51C/'
    b'YOPab6X5AnpX8cLFdpY1/pO7VlYeISIYqInEQ98TRP7VABFmaAjPK53T2Bdtp33srQ6zZjGfMwD94cuSEsO3+auLcEd4rLddJxHm'
    b'nhGhs2pFhWQwn3Q3l/0lfZEhOm18H9xjoBA3Dkts7cHeLaTbrv8zjq4EDtEr3bdYRKCK9sISofwr+1vNxD7S1lbwwI/fGi/z8eHL'
    b'Cgmt0Kfy4b5waXMqVw8rJNycn9lw34hGe0C8eZZSWHMc6F8A7YGe2ESSESL4QzVNo/WEFEeWt06dzJJ7RDhRknixMYUkFDkpEPsy'
    b'obIJviwVS9vQBbf7rLLzeuxG3TKnVqvjVqVUP91bSkDfHAdHFhE9UE2gZ0zaUfYDzQj0sEPFAhcIqluk/21H6I+QEPPLXwEyS2Y0'
    b'VOAxtGzCey6w5fLMpTDTlPEh+QaGhJ77JAwJxH1GcWWKYSuVKuj6s+fAz7visirqpFxPMkhkOc1UYtxxJUommEqCIkdOdsBSzsTn'
    b'z+ZvsBgdTyueVg5QeResdusMlY8QM1tnXdswNJ8Z1GjFz4MRV544W6jVjWmM+C+EYzmSJDSk/gpf2B4bCV9qHXEzjl0no0BIOdxb'
    b'u7lAFbqXOCXs8lbkDEe4YMtO7Dza7CVNgsWeoFM0bKXuxPgc8ux9kJ6ucUZ8aei7mALHf2oO7IG5z/PzdhN9WTrne1ECxBkqfaWe'
    b'1qHSKlAjYGD7Grn3d16dF3hOung/UgYlQklBInODKG8p7leR84odMmoOkWV9RbJh4aBlYqgn1Ekmhor90kmh/QnNsqAVcwb9THk4'
    b'B2wx2gNvI48G64Y5T2+BD0UyyLSF6vDZ8rFPMNFDV5v5CRcQpdAPizREf3SDssGWgWXp28TWhArEo0Lzxb8/sK3kLN8KHn/5UO4H'
    b'LUMGzG5adaDjUXfKGtvfqlrMOV0UuKKA8U6nUvLgmHn89MjDSlYbNChVQTIvNuOUVcOn5FUHq5t1dvM29etg/W8nMy7z/yy7P+O6'
    b'EQdg2FZ5UCCBcvozZuQUYULJ8ceeHStQHd/QmL8sfaK43/X3myh1kK79YBV7O5As9KVgegBAWLMrcMuBWrildEvN4jNkAZ365uLp'
    b'mX0pMTDnE+9njF9yPrRMyHWvOXTvniRFNiOjSQzTUwhpgZ67r9fB7RdTn7XhMPk3ot0Iz0PqF+PKPstRvlRWAVsNo/V4wezaxd1w'
    b'6zDPBc5UkIWP3fjlGRHGqI1hI12sMq4ASMsp0WJ9WOwLEdBBMSkIaKUtfbZZ1hQEACoEwxaf2gQRqhd80YKpWj0jZizwSuMYHbSR'
    b'UE+gJ8P5mN4YGTc/reoXw2tYiOw4Dd27rlDHSQsyTLm353KTduYLkC8803SaOXlICa/XNt7DJe+v9PuwKMT5UhwRr5Q7LE9HSfIo'
    b'c+Edwl5zINzFe8OKW1LyDoDJy4QQFh9xm+CZFj+XqedHwlm2Qns1d2KiGFviwURDQOfFd2Vy+AD7+0uaDT+pbFumxOdoSArIfIu4'
    b'62ep9BZEOFpPWD5wqdW78jYaQG2s7Q6kHNX1SboynHczRpEw9ZVIMMyLIKiKs44No1LdqlkVKhwlOJ0nG7KOSG+0mkfv8Riq30tV'
    b'OdcyRPJaaC5qW9oXRTfYx4juK/mtnqRjITHHzFRsw+TyYN7qRukKPBIrPOaIk919lGsqTV7URBQq7mCAGfO6JMWlMSNB/hpyHwJ1'
    b'8fybDZJ0lg7FD0Ha68SK1/ToDdsDVR4hHW0Tv2GgHRMvNjaFXQ2y91nbiS5np8XKrTIQD/7u6jrKj424mOXwtLFjsJ6wS0AyI0IO'
    b'YO9ajjm0pv+n+TQ97MVtQ/yz9J+XYLoHOL1oUPgweJm0lf41fqPji2w3AzvtdMwR8RZRitkBQTt9CRORTl5iPcoVDpw05++nV8pl'
    b'QgOznl7TUBVKuKjKQ6Q96xLKwPB+FWfUvVB7/XWZIDiYVfpJF3P/gs+B3d7ZgWZlKlnHca1czEBuv+6cEk0uAUrkqJsfG5Qqs1DZ'
    b'1mXTzcTg+IJpPY+BBYGw6iNCfBcsrDL1bFQ+C7LDFWb9fnq8ILZl7YsHKz0spe+/Qn5fCCoBVyaeTP9MV3XWai6ep2/6Kl59+wqM'
    b'krd3M7BDTXJfKRKmHHHI9lQLbMIx+je21JYSKYVuR0PKrjZpkAXlZ2fKRUQRX/xKcpOYuyDMWTvFTRD0ZL+ezgDWGuXjpi9xC9/c'
    b'z7ZQsJDcXh9qYkUYVZ1hYse+7qngLersDSgAcAbdE8Klpn6VETu07rdHwplZaQjZzsnqYm0N3hs80/xylHaGCsuL4THYLDX+16p2'
    b'LGhGhp80B1XbgAKb4MPIo/v6Tp8HyjxRzbefi+iLICUrGPOj3WQtn4gCVLtyS2/I9UtD3fXG6PZP815aPbiSkONlukO3HtW7Y68p'
    b'f6vOpazn9NkU7YZqrCbSPqyJ+6b9U1Fxi0CqqhpsZ5n0TmKNkMo+e7hGeKrjh+FBjaJxpyJF+zdx/xBEOVSl5N1AZgrHH/pQLYOD'
    b'mjeaEXXes59d94/kJs6soLvAsreKqUMSV4Tgjdwni7NqxSIf2vxABfjnb+iY9/FRS0HAOsWkqnrPKK7ipafR6ulze0BjgllrIk90'
    b'BQAHG0wXe/rTdbtw/PCbgTEFiSQLzb9uKQhgFwiieO+dt6Q7EHW/kV5XfD2v6LNBQ+iytJG2eAWvqQRQ4Gxt42HioPQXxSXv+DFR'
    b'oE2yIG2JtK1zdQwKYKLVGLZPXLh+bcbrdJoLdLMa0VxzWh+QYGMMS02JDC/2kO3H2lXes2zHDKfWsRfRU3WeNIYwKi2Q3C8WKbM4'
    b'VucEeedPRtLgWDrtT7jBAtGa+AIrkb7ToEC2z/HIfwrcyxw+a6MQMYSGY2Ig6AhESf0pSSTsmq1Kbh4LdN4/3NRb1rW/szGRYEOV'
    b'nJxpcJ1OhJcjQ/8xKjk16SN6Z1Ik661fdEVsTeRTo0+BAQlvVK1a9Xjlv66Ly6Pprxz+bq86A/9KPnpmRFSd721sIojzseOsyQN5'
    b'Yk1TjUG2sNGU3kgUu2v2IaGE3MCJNl28yZ7l7aF4S/E8hLLq3y1YV3EZmV5+/qYh7dtRGTyDKZqsguVknkahHTtDSr5j/XpL4UV9'
    b'EdtQc7fovOJQYrJo0RXnsCjzXAPR3LSgLZBmx++pg67fykepvcuDRwlmz3CfNxog5p4nabHoUF0GMineMhb+MqZm8kIb9/iGEtu2'
    b'oXXaGWkyWTKLuO0j/6OrkC/zSkoMW9FThDjHh4Vjk1Zhkl1NUsouj3vox3g018QCL3WT9gJOMQ+s7I3olAwY+qaa2qYsTm2FPX2V'
    b'sCPKc8vExQ9L54GjFb3M/WECt6LmMpiJdRC2LbJQ+xrXkb5s0/WSDRWZDEtMfw7OD2sZVUL6WvFfv+etvm63HvdejpnqY+GBKDOc'
    b'pp6P1lgBlR7zcn9UnffffBUKrX0a6sQjvZoG2MHG8TSyA0OOqn47QqXqc1k7MYFIEbSfELNBNGJrO010g+o3gtvvBej3TLRlH5IJ'
    b'w2o/bYyeg4MJF2oi5bTpAHHVtE9meR0lEYajUEE3G+JOnKS4kh1EFwi4uc2MJ8Jgdqa1Z5U1FIwkGREjmbMaJxcyEgbbHLoYEX56'
    b'pRDYiiGubeioKm+gdwgf+hNcTHC2JiJB4neolpSLwdZ2UOqn83zzEm7KgjYaYwb67dal6h15dbYdbohkBnYKmdVznvjCO942BSbP'
    b'kMTGUDj3ncsCzwC7feGwOcNnSBqH5czTcJvXSctwtLYU5/dzspvpzNMWE5G0ZLE1Y1wr4xfKBc7kDCKCdgdXPIk1fesccTF8n4zt'
    b'oVcHxDHjoBkHPeSYFs5MSKOTejqZzjtNrCAHBe/1n7YojhJq+tGQM68+hfaBw74LPViVvlJyDuEEqJ7PRiozOWkH+Lc0Kii2YXG/'
    b'pXtRolZLec6k1xuRZup+H88+IR64MuMPJ/E2knxPd6YzQe4rrExQ6wgY8yxR+Un3cu1gA1s7sByQkhqSMK04sJRP/w7VJUdq0cf/'
    b'l2B0VAiIqbaaxaczediafUw30dsXmhyuyyq13Hb06zCD6xPy0y/Ito2/ZnHxugOJkiMXrAbLhM5ab5pP1t2PkVPGx1bShXoqqZxZ'
    b'vSFy8OSt/f6Eb0b+Nb9bZEnlrrK3HddRjt4BLNbPhCgVDQLklUbNn1Fomax2YT7pCaKECHSkpRaWBqZcJSobUNR93+R/O+Xcy+T/'
    b'GYAJtC3pvz/scPEwMGSg0IzfZ1UjDsM4Fs1gq1lrogkgT7sa6rWvXDXuV0qfRUIE9MO3zFx7OLh0P9osxYHak96LxuhEyq20yBwP'
    b'imcco8SHlVY4n1y1lykH1WBL6Wh52H7GD1057qAM6HEbK76bXgkbyUgIdgn9W9OyNhGyZKnPGwXofIWS5O1ms+cfTfLv9yib1etW'
    b'saoanmHJMhJ7tEzb5oUPlAvKrYFbCNUk6P+hNVUdbbJcjCj1tEP0px+4Ohhzcxia1/5gFsFlye/WUxM6QQXkCGozwpT4CgYtCDSI'
    b'ITIG/xDqZgMyNg/BjhCKtu5G3+16qf/JO4WIs6ApFr079U6fbzIQso5x0RDeHhtLsFP/PhMbsCfn/BJOSrzYquCZGoUnzx9Rsu2I'
    b'Q/2Gh6XYPIfQY0dOyHeZr7cV08tteZXHG/IJ63SEbLRNRaKvL3ShSzo+Fy6izIWmcNTioihngC+KvubragHaz5JL3B91XmMsMLK3'
    b'KaWcZEJ/87kCWILZgcRs1/W3zz/Ciy3GA0x8OQJMPA28tNL31UjE5EjFxPTkAPuWMgwBLR1pdMzNjd+mplSOApXLO87+MZwZ03jH'
    b'o9+wV31E3vQSUB/+9lxzL9s3Noo/bFzgXJunui8HIx44v5DBSQTawCYABrVEgXE+1UP/zs9EW95/X+YxXGfipLWdJdE0YyZjrwsC'
    b'5fkP+DzErNPOOrcnEcJttsbatHUbT+MIsYXPOzh/TPcXAS7lpVchms3insAo2lvD2WGtEiRJVfauOB97ziqQGbf9qiKbgD1GamaE'
    b'pIyM2CnVi5cdhQeTA5cTtdS6EnAy35yB9TS0tz0WVF7uFVnKLgkObbFWI6vn1B4GGZXQKE4N+3choP2BTfcp0/RrNSiUKFcR2Qyi'
    b'bTU10ndvPWqaJk0CTkA0BCfEZWF66nJEo2im7EJWETJcqzqLqg/vZ5pmsMDHk/F4f9ChvZN1FF8wVY9Lt1vsdpqJHvfhgnwJvTRq'
    b'x5NsTtXdtWz5+3yWbLijhsdvUlmR+ijLueebYv78o7TwLgaaR0ZKDrFAGqeGFAGV1VJiNKvfBZP0PJELK04BdA5lwu1Htuq6TvZ2'
    b'ORafnIXCxw/+/Wz5S09afNlzqtncDw4S6mIJEpTglGC805++LOQmn39HmBDv0Z/m+dEHeYX3rvEN7iV73jKtc52inUHUbAmeiufX'
    b'URPs9RRosvAWGzRhbISucYGobVL6dAKJ2811SgZr5vCxH2qWuumMiJ70BpPKTahhQru4dL73UdpHU6zdMFYv1Fn8vUgHCpyrsr5M'
    b'iWZmPAXMykmw/eokoW/dYIcl4MK1mc8pcMVEweTBSK+dVfrDlEseeGCDXIwnKH5MqJkp4GWUWBI1iJcixtasHFhR0yT8hqdogORt'
    b'KLEcJa4h6xeWyCMHDGk9jcOM+54fp7zBgXXzNn+a+240dX0N7w1eeNA/LVpO4kOOqoNGE8HrFjv96Un+oDaul7yO0v758vOoeOJn'
    b'9SjVeF6PRvOmGQ74XSl4R8FFran48D/Ole9ytouq8xbLM4F1RZ2gBFaLwCGesxj/pDpC+8x+WlTQPcG6CPkdOTJUM04JS3qFkgGs'
    b'5JKngGAdOvyErifZdZVBxKeL8ji1zWVtpWFuwVb3v69eLMhjMriLch7zKLTo6fqgkEaBEipk94mxIz3gBi2tBa81aQTsCIzFGYQ3'
    b'EDl27msGr1Z5aS0I3o66SdGx2V8+U2SBvJ0tBUdqXHmLoPFbIRmGOl/bBjjNQsgjMNGPscrIkBkl1VaUZSCK32hYkiZZe0nfkZHG'
    b'McFJBh/gjinA2JxqRTiQatOmuoDQhGS8GwEvZS0rsaeY+U77NdCDz7bhk5jcZ2dci+AYhcw6GGEWQZpBFW15DcPlvNVbXOl2PAYX'
    b'eePNoMCiRPiBA7FTm1v2CMmwI1t0te/vYoA1ps7wQh2pw0UOGx2psQDnIgC5dTFJceqZoyBHsiVC2N7qvLaJmaf8vl6gfkygBWkC'
    b'/EAnjNAN+VeyryGT44dk+Z1VjEwkLOkcpKzkM/3bGsQVcemP05QIOMnxPHjzun4XUqWeXcsiEyv0+PpiYMwTwmUerZAH2EwEySMi'
    b'32TgnGmGeUeB11ueqieciEy0qRSpLP1y9dIkBQRhYnzhjsQunLvmCpYGHRnpmiqMHhmVgj4o/jsL5RDMzcvAVzNdlh2dXyetddYg'
    b'Nj39l/yr6SDDp1AGMkhiQQFZ2ewMEwV5jhISXDAI5MOj1VM4Oh0rpYbK4ZjhfMhfvYLMZPigRgk3jSsne0RN59mNhLPvCOF8zbGj'
    b'DrezguZ4EqMsex3kLl47QROMXOXut+F9jCXfJIbRPOM6cVDoUMRF7fewKjNZMHsECk4WSY93Bcc7h2kn1ets8PFZWiba5PEis57i'
    b'MHXEEVj+E10kfVPuC73En4mwTCmiZUBCBUJ/KzjB+QAEcf6O0GL4DixQIC91Xv0+Pg2BIhRPUjzFC87lOW2OvZBSIfvMwdD+y3GP'
    b'KuVTBqx1Hqp7dyQFuIYE2UVedFwl1wE5WzYP4JXV+XxjQXFbHjKrE5PWbFaxb0/PJ8GUKjrihlpMiSk/ebSOQjbsT1T10QEPYl8/'
    b'39nns1ZgBuieEuxXNDqnWsem+qSaB08npjcjkMtNt2Un1U+X/52sDnAM7AJ8bo9q8x/WqR79FVUjg5dtunnT52os3Yev7qdFEKeM'
    b'rsnzFH8JvDAddFAzpsDkvhMWs5DNriHBi4k0tKRQo0EFXYaukmYe5BFNIyCzARQbqB4kTxOryb7fobIdiHrBckcQ3cEUq5t+uwhv'
    b'MUD5wVlVn8XsmcV6nIN3AMy9jNWaJQ+5Yl8aUx5WDB+f79SzOM83YAU+3kr0UPWZyT/RdRScOd7V0PaA1P4OZqAm7/PfraVYQ3OY'
    b'qGUyh7WLvSmvmWSDY3dIXiIt+D6vdmffIxVw9zuX3nx7GFCoZ0iu1Tvatsw2yV3YxrO27kHkpT1kgoRcYfehBiPgp+GGSbxTabGb'
    b'MEjAHRI3Ev3lmmvZMDE+rEq2ncuaptQqafi5WEb9cby+++77LraKUzIeUzGpQIV+ZAFOgY4+8kQB2cvJ71dBRArDizJVyMC13oOk'
    b'fE2vlF8XHsePGq/a2TVHsEeCfKbtyC/D/mGjLNrCcCu/g8ME+uKpu9CGTBJMecMscyebNypEoathGU97LGM/uh7Twb+Kshvi5U8M'
    b'1M60EgRaVGzuEwJPptuoabvfSmN9JUg+70XypVVXNtGFn0FYU1FlJclslzo0CJQQ0qfJpcLh/g5Mpw85dyINOTsRhknfpU264GIh'
    b'2Wwnu+8CP5bHcag1XPDCCZ7+hYXworrKmdNnnaO/PXI+UMvC7RBXUdnrpQ4/Gj/xGV9ZI/7goOorEl2vWtVyUwJ/WO9s6XOYCQzx'
    b'n71ZWCpWgqn7LsaGEELVstOdVo+cXye8sXnbI3W+sWVp1nO+4KtnKfN5lks83yWLePfFnLwGwemzwNcVw8PyGKza/Jfp5jI2jZi6'
    b'o09j51HuIlGCMB/CGkAFBOPl2ait8mSbcBgOg2EloYt5MOnN/hkXdHvtKqj5ZjVauDsuPeeoomO2AxynOXC/iSMll+Hv0y70857S'
    b'O821FqcSmCRdE31Qju3gcSHuZ++Pu86+0tm6DGs4KkLsmTfp6tdgvwh6bAx6SOEW2pqt05Mms8e1kiA1+s87tUrB0iPDftjH4sXu'
    b'4KFWqo+qAx8i89059XJUDeqDzpVqVkS89Zt0tCrDc4+Y7+6aEvSONftDPwOuG7oJVVSaa0ITkqw1M+NPhb0G/lz/RwdF5+Na8vA6'
    b'lGVL6cn74obfWD2a+KEW8WOa0YAcFYJoueuwxN+DMIfH9JJxpunQolP8ngMreB+I7ZcqNVVyWj4AeTHviXDHBwyCc5sv8xHZZj15'
    b'S8w7QHRo/Rw6FVcLi6StgEo+xy1TTUwJu1ZHfunyt/D/93ucIdDkm/UJ/Jvn41KiAFWIB56I4tlyy7NWoBwHhUJ/TGMZm4gxSZlm'
    b'mHnxfkRUgVcsTkNIGhrtm7hYKx899d3JdiSB89Jt3FN7P8RYXmznIlWYvuVBawjwISx/xchMlQRLeKTDnzBuYYxrO2WKvoGjR9Ui'
    b'XfTYB/hl5lv2rWQ8P5RVPyR+fmXSbx378rPkvWKxuUygCJZOfFyqNu6M1IAh4cdHEtUJBhqxXlcz4M62bllgU81+j7jxoLMhvf7T'
    b'JJL8sEQiTyoiBZzo0uN0cXXph7hSBUSDtOQZkoaQkTLUWfKLLoYORo/YLQ34lvKC/mLIoL22yJ0b/hC8vpjVfCRuP7yJl22wzfYK'
    b'mrbEcqVemz2V+jupg4zhf7alH+iBjGmt2YntpuhqIScXX2hPPWpNiV2n3TGRBEhuPoaxUHKOIm0SmUlWpN8NOHR4N0cyxYy042MQ'
    b'POuHVX/z9nWIWnCESxOueDeWtLUezwkJsc8s1+4WALU3hhyg7xDtKALsvwO84KzOHFEVwobKWI45fpDt6G2R8Qp3M4HoymuqZj+L'
    b'WrtKMrUI+iZQ2T1Uc1Of3FTHjhOM/wrZFujHxVDDB3T1On5RaXiBIg/7ePtX/IG+XNn4P43SqbCxN6EUOvuLl+8b7cb6U4rS2sNz'
    b'TKk7OxAzPKq9VnHFhhPVGehGVkoRvboLA/ZzQKTUx1rQp2tk3Ob4YQOC9W5JQffjP5musx450tGfUB+KwiA5hwpPqy6ae4sp5DUA'
    b'QM1PngucNmsTY8JfIXJhoU+iae272x9h853inK11t+cTVWKZ9kpQ9FNDSBmCICM5Xi8b/Lsrt2l9QXupXjX253oLAynfsh5rHCa9'
    b'uFcxqJWg+XRtMrgBaedFfS4DszQYao5gNGZa3DiljcdnI80lQx32+usmpi02PE9b6Bm8qiVA7sA/rQvl6B8hy6VOwsigJlelj/Xu'
    b'F4px1XobXvNrlzGx4eD+gtG9PVngIobV/K/BMrbjwJCHxz5B0fftX4Io/tO2mrms02q77zmLTM5jMBZx+So36NdmLE2cl5lN2pOL'
    b'OFoY4bZHL8jSS5lkEvDLEZ94T+vU6883fLm5zStuiG8fxKmq6vtj4/mgCUtCQh7L7/dR8SeRTu/f5ufPA9ibL3pe0GQmYSxUqETM'
    b'a8F6TBjvtBrEzBLPsT4TGN7yP2W3b3jN82CkWQTJDm8Rv5UlIPS+HPvNYCCD9/x+n8TqQ3uiIBE2Ks2N91yI0qAFtCEEsHs+32+a'
    b'1l3I+JZBN1d0EBTEsVD6wb5Qb+qzft3Ji0P0MFqpdYX6JWkU2lMNdYNvqAPPG8OAZDyPvrmrSdQIMkdGOgp/5FB40mCFxpHd1NAv'
    b'037Vjr7SFxtnPQlyRXmTIRG/YGjLYJX8caiiWPHXRNi/48qK24wQhhqdddPU1ZbDaeBsOxddrXvLL/go7j0JSBxtsGCazJALLzVV'
    b'Fqj75fJWpQkxHntZujNDp3bciZNY0DXz6inmi8QGDAwEqpGruLw9ZsJCMHQF3ebLaIZU5VOlBj6gEPrS0zf5TnscSmSBCFM1Kgcz'
    b'+CvB2ZhGBgf/ET5gLqOfLJgV4dR+ZIRleMrFkBC8UXFmwoAKmgl5eGKcGf53eWR+MKKHjQFLwsD1JJsNY5HBSLDJpGp/B2Mj+AN/'
    b'puKtIgl+wE4sYAKh5+QdOdcyquxOOMk3mzVzvNlEvfdknFu2TFEsqSlqoqbdln2tt0qW7P4H/MA6bGa4jyC+88pi61qpgCTRVn+D'
    b'vDjWpIb3o9YQi6UaNDQXfp/4LWlOxtNX3Q2CEuN6klIRQ+MWnI+kwalHubkZ78reQzE8Nru/GibBz1H8OAOrMpUGO09FyTBGXYVZ'
    b'gi8iZGx/TBSjwjD1jf0ZOpyeauaoPfs/pwp98MfpdBZY4skK54Q0S48DaSmv3gjcQeLwUuycQ4NrQZXL+k+NU365nIVKTPfvKsqs'
    b'82rW7zdOI19Za9eiPxyWzA5Uj23S0pUIn475pOXIgPN5EWt5NlLnWWuINI8CGhr2E8p7JDzqfWv7KiVCT9RKAmH7g0H1WTFeIt9/'
    b'QIUbmLtoi4N4VVvuBwrSAdKeWs0h0x3xXjLVYs2qH4y0wHuK5ZonC359m9c6CZ6O/zeNPA5kZ4ZpdO/SuZ+JKzlnRQW1IRCH+wh5'
    b'jc8lAjzGAit4kso7EXaBKEL/NGli2kneyqChQz9BaWoXq70TrL/dV5W68tx2lWoIj39vag/i23kL6t6O692hmqRAqw6MGUa29hZP'
    b'gpPadylQcgRg4APgkg/a0bQc/lyPDh/VtWWePrzqBj/HvK9daZu+rF7xEQSeLojm4u74vn3bc+RQOog9WxYt28jH0Qgc/05J22py'
    b'/Hwg5V2z0vlKLxpwv+G9lUb5NPPr65pDbMuoR5GPYzZfU40tH4vkLSt2fbI0EtLl1edcB3RrJkOeKa9GBybMSXwpYPvKpPZPD+MH'
    b'a7jooK39vwaXW0GvW6IEXK+n86JvS7lbb1Nvp1LT86KvfOKmelcOvQc/Iyhc1u5S39/eV28eBc+dOLq47prs50qm6GgrHnG0InyO'
    b'P89EugRdZ5bPbU6piQ0Xh0u1qqgJy2IB7iL5//5dVANu0FGAahJtPApr+R/G5GfADz/KWBR6xMmnvhvRVY8GOLIxwA1wSyrDbVx2'
    b'BGM3HTgGP9EHjUfDgG8Igi8J2OcHEnJL3dnWEQf40F6Rhb1317bevFAM/LU99AYyvj9DGC+XdQ8iFohEnWMLj5HEfO/0+OGmvA3S'
    b'2sTwKFjkcewTsrU19/Sn0I/5LQVwq0Pzv8NjKCr6/lZ9qHVnzq7Gp4UWn+o4cByjDws6vn/jtvugz5pLj3D4n6H0F6FmVBActx+3'
    b'2+WMF9llmBLCkCP1esmXoafvtcGvx8l3XWpvrNRHIavnv4p/gmUtCFxQQTUVP66cHhZbugeB3ecCjL+lPc6yIoehZzZYaJY42twU'
    b'rxYInD9/5K1wQkZUEDQlOR3SHIeA0TWuoDUVLYgiBvGGQ31JXw6Z+G5Zzmv4umAxcdMDhr4cJGl/dEQ7COgn7oN3TuN+tRlvwunN'
    b't5TsFNyzNYhMtmwGdk59ZChKmVGYAkyQC9LwRftBgaAZkHiNlZ1/Ccc0f4KGlIXyc2XOopeEyzSWSZIa3u1ARh8RKiw4GRyt4sah'
    b'2AzUS3mackI8jGpAmEn/YKIocUkIe3ANTqBd72+F466dOdnsYrayOGs6aDdWzxsuSnmJrHbFSf7wtjXxve5wmbzvosOzDo7MKjrE'
    b'a9wo0MWn1k5FL80Cfz7yURCAxhpaHWtHvqA/N9y7qp4CG9Pzzq8KaeE26+jJ//o19tftEa1mCtaIxnAOWvS4VxmaSVqtONNzq2py'
    b'rwQ7Nyj760KayH8GPXFwEryUNCh3OR+jG61DInu1hTvBVsv2KkdGTOhUM7YuSYFI1DZjoFSG/CORUgzI6YtpRTxgxQ9PhkE+Ut5+'
    b'QHpACQ0tJbnmBpa4iiyQle1Ji4ZwTM4viW/PLvuSTy/kU8gvSou0mcRWrCE+jcQz9Y3msz/p/9sXsw7dArkxVAWFAb2adI3CnPhC'
    b'VoAxyBI7BDlKeXSW487uZ8iD1rvpZbkMJWUS5GeROEgABWTPiKeZdjI/gYs6S4/1Xl/T8KjyJdvXoLPXAd0y9f87kWmauRRUluyc'
    b'9zcx+3E7OPcY7NzijeO0u5NWcbzslqu6Mb5HF208gNyPOJE9fMCwkGHvOvMuDXkYzVxOkbv5bJxhRTGVUnWlVONH2UCJH3kFidvl'
    b'Eg1mW+L6CrGYFb9WBEFf05Y2ZCJMWo/vtiNZuC7kysxfKfNRZ5FSZPE9rsOXHtpcvA78PkfyTerJYcrmJHuThXs2IYy+3JTvtaqy'
    b'HP7/8ITrtMP8i6OExN9GM+AIuSlrMBZ4eoMbmGCCkfB9o0AFIcSKHTKn/VD3WyG55iVnRwU5fPjXwwwAHq5zRSPcDn6v3xylJArS'
    b'ceHmAkP99UBfP7zOyn/zD3Rx7dORbo+CsH827locDWVSCrwU/OhHR9vpxTQPWLI8ilh39KG9FyAMOA1JZmbds0yCReawR7mEoKH7'
    b'1yorxcPVBICYvESscMM3arv5c+s++ICND35dFn5kBsqc6FeHEwa8zuJdjQjEfozXbl2hGNX+N43umkwT9aiyFiqE+eToUroFhxmV'
    b'veoGb4Q4DRblDSqDnSaDhP+WiFsDJswHg/2Bssltd2gq2h0iW0W2wxU2bsLqq8XJDOL4Ia0zTjzEpELmInQzAhtcQ20MC8/I5man'
    b'z7VgLHaAgCKK9FrzC08XtUyIWZJDIePo+sUh8j+zr8Wo+hxlEN2q9eoG4inWq8far69jLyDJ0Adk4Cblm1UrhiUNIQC3KlKg8KZ6'
    b'Z280n/qPIhn5lyYCQI4C4wulRz5ChwRf2bhG8iMX2f3TvxWotEPVOFkP87BhD3SzGcz/UPi3ViE1ZQCF6GV1LPqAqrfiz9+Xrsi/'
    b'gHxbAY2zwHHrG2rKM2ZrKbHOE00yyOUUwqiF6cWoCpIt48GuxlPyLz52qP8sAqL6yPqwO1QCO6meA+LfF7Idb4OLD+zVp9asKsZ3'
    b'K2DR4d4GDuub43+omFUx4DtGMxHyW3yyLEVPBqhorN+4y32aKRTBljxHCpOQ5T0o4zHwwgfsInJY4QOEQ+IeIFEUAYYv7vBB/VMg'
    b'FYKdlq/Y/J8sfld1zmp26n2tT9FOjqGDrp8sXZXwzVHEiyH0b9Z2E4qpn8oYUKFfCvsviCMslEwSL2HKLrWCFk4RES7r1DafiOc/'
    b'kXlH92m24TpDPAnOkfYsWYeVry89F+ZWr2djxOuIErBWtzW/5gtlttprty/Ik+UHTLWfWWaHWd59//8tCoPTz4cG3+e4UorCEIhF'
    b'3BF33nsCWA1VbYm86vxxpdnz1rIZpEqf7sYfa1vURfMxcxpSEhLyHugxesEpjlSjkEkWul79/s9sSwkchymg3uZyREi+G6UzNTja'
    b'LvqlRm6E9yPEzE33ODri0BN3LicRH6DNZGqLvmPGB9zvK9DU+akHNCD5XwXKkC7HnLleDOg9I5pC9Dqgezx3FfesvRI7ATSgOxEF'
    b'Ad88Wso4j7U0WE+pxxo/afrLy5xpNw4EPLLzlG1KMFliSdqeXGZwFv2G9vz/H7cr4Fdv4/sKaLujM1DHVd3VdqucCYgQ2/t5XumA'
    b'FrItIXZQoiKnF7DyUQEJ88jRSDcpa/a4vBLACz5mbRoeBDI7LfGIiNKwgvJfhUj4r+J+Ws8XRh1Rgmiy+mr2iQmNcEbhyrWPSvW/'
    b'/dBwVVqyQ5Kbg7LOK6WniQjXpEu14xCexPeXevDgKgzNk4O2AOBnWXrnGdDI0/3XOSRtoGdgBwQJmWqTBCz8/O1POW7bTJr0paBK'
    b'HfExbJlqXoTiQlwRg37/qc5Hq1TAVzbiO78vV1B7k25/dMmjK8OwMPrsvLdR7IFW4GsKxvjQopMZfiSkPBNyWxkgXH3rd3O4iGkx'
    b'Br3+vPBNZmDP8OAqDKuU75Raqix6ti1N8qW0usFM9JzUsB239m9lObOyCsTcpUtWMsyKs2tPhMGJ/5VW9ffLDk2BDAdsL3CNJW2d'
    b'wYBRJrholz0fLrlDN0KeEp1D4FnlAKbVuOT1zXXkwBcSPbrOJh6yT+v/RoZVP3uCrxGXbCMnVMmVzNKg/V/NQfuwHQBld1+5Q+nT'
    b'X29PJxdX3OmbZPq7q3mso/Hz0RCOv3yZ+0psRNVwxmiCUuBQNU9KRTqYpRxJd7Hw6XPrdcKMyBgM8P/qDITiRrok5EXR8f3s9U3x'
    b'IMBHIobvTzAqfG+pgWT6su41aaSQp/4fOoPHtNFOnSrp3M3HffSZ63XX7L48vP/rP6hLgGR080VaUHCh4QHcnu8fsut6Z9/k0hNa'
    b'T+m9dhe7YvCDb6n5bwjKdRlS8i4amYc7YmBiTSjTkdT/+L7BTpZ0yA4hmbixgyfEu49Z0ovqLZALSDxTCajYql1DLKik5/YtW/LU'
    b'dBmmkhdL96IkZdFOOzrRk9snSmEHh/hl3JahIoGkTf1v3zOfZmNyVV/ngrkAr4W13au/y9ylP+ZA8keRzQ+tw8aXA9QFRaejvlB8'
    b'Pn4vtbunMyQn9keDSJPcPjfNCdYM3Sk48a7Lw+yMzM97Ezx5+DPsEptC0dB1vHppCXpo+iiWlPFuwPQBvJzrRwE9wZFxsFM/QjrO'
    b'n38G30XWsm49DvqbvKqGY4chDL30/VgECxr+p6+wIP88XphnUOZ6jn++OX1oefDfD5+4V/ZnwFFHESS/63yl9nu7sJGx0/MP8RZ0'
    b'Vim+luqOY1SZw8g9QrMeoNpN4UHKyhZw/kZjrhHX2pH+rmCy3UymyII2W4WgARguz/Tq2BQ1HjN7cDpqhNfcCnQ3B7d5nMSUlDg/'
    b'bzynvE8W+Ke8E3BHs7GkGyr/51/cQuVMXjdShelVuzVW4PNOfsfBwKDlgOdvnXpVIW+1gOUZTImX2NxZ64f1TpOvOupEiWp7vzm0'
    b'13lMJcP0r8WYOLp8FXC5qO2/zwFVCxYpaTFo+I0G5baZ73teBlkobRAtiqJxAHA1C/WdBOO/Abns0HWGcKLZ+Nc49xBh7gsMCSgS'
    b'M1nBvCOG4VAzxBqHxH/JRGzDDUe9sN6dhHFEOr4SlA8FZV+kWvNruqjXxd0GJKDMl8oWEh5XbHnm759r37ywATEfncdkVoSMB2i2'
    b'B+zgFPwO/p5qZWGljkazvtJn2jEza1zE6Wr++27b7zKjhpTtjtd607YfngsnueVZY1Ovy95zn1GLAvOLgYTv8mIAQ6jTs4S+WJPZ'
    b'6krRByviP5L9x3QECJLmG48ShNDDQQt3Bc2tNOyfsnbgs4vnQaT37Sc4k4JrI9EG2uOOFCmq0G/ojAXEb9eL2y83Dej6ylF2bfbp'
    b'ShqjP7BAt/hYUkBMqH4wpubuSzk0EiwqFloyR2fqhU9/qWDf0GTjRUvkAHluBQKeWQC2IycL7dNarL8fOQFraD68jEKEuFTb5xUa'
    b'jAPv4dNeG/SPLib+T9LyCEl7pZRERg6N8xIA3u9QwUj3q7L89PlduhomNOqPvvlro67FGpOcabpjKyxxhiGggplQQ6/BXN0655bY'
    b'06ysqe5L5ZM34xSzURSix0ybLD6gEYFDAx9ARimy4ohe4OikB1Xr+72RubHffzTVhumwSFAlejIEpc7pWapBEhT3pIUY4J0/ur0R'
    b'6b6A7ry4R1RAOshg0ctB3B+t82Foi/8dNGAH6AdUQ4NromvbJ9kZTOESFusV6uybHufNc8/ZSWbJmVrJbvuTAWQVhheEWXl3qz3Q'
    b'+WJ6Z/sz2AFBNx9xvuq/4RfRJxM0oHpzxe6paJg3q9/ri6Js/LLo1s+8L6yyf4rx4mpq0IlC3TvqIKcrCFcRU7zsRh9L0BCSxvOf'
    b'nHsAc4n1GXHcbP3KNdxclGS37ufizx2+uzlrjiXoEz+BHdN5N/jSCBhx29EglWQgO1de2ANzRCke3qFN+yqVmnYSwZYruZVHCVvl'
    b'B2P0/zuR4QO2tgNfqgi7XVmng389DaM+4sDBZ9fN6hUoD5PdCZNB2mqyW6+K8lGDFE4GVzzPwSlqkDpJtXTtxMINybVhGACM6RXU'
    b'h8kTMn7Yl+N/Bp8ZmIE07n6u3ahCLY4mAlWsBHwKkKRIfNd50qx3tCyF2684tbd7IXdo4yrslgbW1pUfZAU/dEJKzPdjc4xUWI3+'
    b'LYak/w8rVBCiK8dvZKbBNFra9RQb6LymDjdMQLBOXLOESTIqm/2DQdhenuotonbIEn4F0rynCv4F5WiMePHsfPRVfrnQ2MQRH1vJ'
    b'LqFD2f+VEH1dvwEh3O6Cbx3CWfSb8aitG/w9zOdE/oh5hQIB9bkMRQ/bLxRFePygfU1HWy7MvJayYEJ+RpmEz0UOqXmTxJU34X+/'
    b'DR5ED2rpq9sxks+Mst3OVljToG3N0UKcKxWuhaRBa+MecxodtoUOscDw7YVkpKalyPOdPC15xZjxaP0fULCdbXeOBbgAhL5XM8Vk'
    b'lYW5kuH1Ga7Oss6hChqPSzwbEyARC2rgZimT5N7Zp/GuOBbYHuuvoctvejb92MwVnj2T3SEhD6uVwcayVhWhhxTvx3lsLL6ekefO'
    b'BZQyT4dDsSTh5Z8ifciFdV2OidGa3wkGDfmJZ8e4pOi/40qiLLKQReV7Wv2554GDg6PAilOxN66NBqh3g/RcoDUxe8oLqGebmWtw'
    b'RxaP2VN2xMt39ZvgHdGcAO0YyhIe0/b+/vrRvCyAv/8UTQ27PWd+6Ma3fOflob+5xVN9uvuEYlEkivMqcdOITJ2zP/UCSs6/i1fs'
    b'ncDlghdxLwWPQTHzRC8OzToLaAeQpfWapfVqINhwt68+J+3fzsqFxHWXePFMHNSX18YBHJSXVhBImGtXf/cJ3PXbYclXz7xn50yK'
    b'V7YyoxC14y8u5jvNLWE0D/wcGTmAJRfJ4zEKmVq3N8HDOZ/FsqT79bsDEhMEhJ/oR51ZMQASILfPJGtlAYmf3n+oNkdSPCFhMt7+'
    b'q28A5r27HCKUxzCmWixKYLrmXhXa5FvP/6pX0baiSuRITYD67dqj46ERAPDXBk3jy3UsrfgBH2IBqLoTPbm73duat2J8Y0eTFxVN'
    b'n9TtsyJHz3LhtZYUFEcsEkFBNHRbOIObxN1DVau0AIzIkIeTxi8EuPp6E5gg31ysagbvPIdnpdfGuOjy929qadmjzxGN2sDRZFs2'
    b'wl83v/waSYTYDHMmWkHTF4ejaumpWikQhJg218eIOM1S9FSKaK8DOqFFhVYrKyVsQs6yrtLqJ47lXabXzDjxfn+/4KmnQCty8Ur+'
    b'TyZ++sM1/a5XoGkJBlTzAyfC2SUY7XYlvuR58s83GaraYaM7n/wGV6E/F9gS2iQBiR2fsQSIiHZRBMSbfYHn+/XDbdd0TLdo73DF'
    b'jTOfQ80nDQof0qja/jMU5GcjbmXcLz5rdU3XbTNXZMX6zAHEsGtXx8PRUyjajTj78jjrJdX6+5LA4EeEy96NHVgnl9Qf/Xkg7Swu'
    b'3oIw3SJtwIX1V7y3wpwf/1Rxy2uwSp8QKuLSSVlhaocVdqn2NsLnr5WprXjLnWT3MUwirjZc3qNzhIY4OYewHPbtkCNaVSWdS3j5'
    b'bo6zGEwGD4hypucZqTzqHEo3CTxChz3zG9i8izd8tDB4jloj+lDIDFUSmQI5YGRljeSQf1Iklk/zagUtqVGw0FhK5fH2DGazxzTN'
    b'CqC9UBRx3PxKU3+0dDfBInti5cbMJcbwwEIjr2+rjYTj2/R8kl79nW1dSHPdIMe3wQ65rK/bQe1Fld+lJZV8eI/+iit7xU5riW0W'
    b'LiqCKbhwybO8PoCpJMvZ+aC1n+MVFYBk0ijjhvDpHN8LmoGt06+Bu/MBwBWqionZ3rvXbWbxj0dkAT2iyHIxLLW/YgLkYOkPx0Vi'
    b'h9bhC91J+hrXii3QsClMwsb1CeYOs92J4DD+ghufYvDH19ct2/3eb2X+vBfWo9cRzdGK2gKKe7Z0Xiv8XwSdYdsB5nWu938LADGy'
    b'7TXysuFqmz+DoJHghDi/BFFb5ILTGuo5cGNDA2QzhkxX+CgtT/JV2O8aGRwRCk6pm6LGBET7RaLUAHM4DjXHBgyOjM+Kq/3JOp4Y'
    b'6O3LhkZGBHH1sXbpqp4Ro+aWemOoDbSBU2wMYWMHELcRga9UfWqfhoxIpUlaP79zcQ7hbGVvmvkR2zu+W9rNXIT6P0mGr64N0HNo'
    b'ifOnqd5PHjHZGyf9TqVwgw1iAMIKI9arfcEvN3Mxu0SaE7JlIb1LacbO7o+i5r2aqTdhqwOD9UNWWXmhwedVkyzg2GWc+W43v/8n'
    b'pyNY3ErOTHS4dI59t3OV3WG+pC6GGbPPM7roztJNsD7jaZ/qCSq3UeWpJzlN7Z0xxppeMLbZ5/EE68maO47YunXrt7dt2/aM6Y/e'
    b'fPM/dDVMJby59T98mXLvvvvuj0Q/Mf1A9M+dpW9QR+m+HnZyJfAMKvMvVMcPRW/4+C9//OMf/46zTCyk4b9dmrqc4d9AmxYRg/Ki'
    b'PSvhqz3qjCvFmkxQmWJ3/tR5z8kMYFmN8Y0cRoXy6cqQgFhZUoV2zhAOhvKwXdgVT3tudPLE4c0337xNTAMz/90777zz+TvvbCHG'
    b'wEdirEq+IDCu8v+Ssuw2vWnTpiB+b9sWgU1+WrWuMhA6KruZOqib+Af6/wvu11k6Qnn/QHRSFPeSiP+iX4n+pbNOHDy0huG7brPP'
    b'0JuhNG29ZK/bVFVDRxD1M/wfBtgFnKFAMoTc0MNXXmOOVNOLwCPsOnWo7NZ2L0F5COQZKphnPeoJlzViEON+U4xyoMSAiYl+XYWp'
    b'pXU8obx/R5lp4fIOZf9OdBNBAyEs9F+MXV0j0bUfVpmT3JPrTPdVSUAo3x+8u23r33Lt6fuIOv6Bevjvuvg/kUJC7XWLmf09J3WF'
    b'h/E7zFv7q2gByoejVcRuQUiIRwgyU/+6i6oQg2ONjSg1vqHKUXJV9hnKWThomDHzBahuNv6Nl2S1i7EZOwHxm8UtEzPUgDlEf5OY'
    b'G+aBLCi6ahDf37XrDuX7hQVAonc8VIHB9yShAVMq/U9dtC1cJ4FdrrW5r64CwhrRwSQc9BtBwNDin4v+nega9VpI/ApNxUUnBmqn'
    b'+2i/dIhOqgzxxuPikUpb4+k6m6zNY3eoFGR62Ijt9tyro85U3ohDAoX1GThDzVw8Mm1zwGfigiXvdeaLGX7oN0Ljosdzc6Y+1Qkx'
    b'xg9gEpjOjPc/RDdFlQWEhUAMS8xsf1VmXg8RzlCfz/+skxbBOeXZle7J9xHaiCj97yogdF/YHP4B4eAy7/hUQP9/SPq04HqnkuAa'
    b'N6id7qYdizcqzcIpP/aIXr0msT3ExIGOUCX3g6EDCaebKU+pHK7i6WUhoIdq1ByURog7rL3JaHlU12gYTigN4bFJNBEahJgE7eF/'
    b'uPdnPL5CdLLEVF0FhPL8KxF5U5nNPlVAabsQDj3U+cPSEOCvRH8s+lXpvroKCOX5EeVhfv3+B4ZBPhVAw1G6BFtxnZ/61MRA7Xel'
    b'2zK+P133llGeDaJzKtfDkL1h5gK36jnXHhLQIvaUb07Uc8+O/UHlcJi6bK2BmBGvdYoLofNoE+wd0HXLsVGHGAOhcFBM+03/95i/'
    b'mpFS55cpH3kT8/57nyqgtBAQiVlVpussBPWIdr+5/T/+L5B+/01VAeHhxc+mr1k8RzxfgjWb0yUBcXoShhlibnwcWJG5xJrvSQ+T'
    b'mYVrKySc97Q15Ert2tp4eaiP7WFWQzZ2hKQVMxosJU1aRE9BKVz+MELG5feJOkpahjLKcw6XVb2Q4a5SmyUkZhPzfVGM0pOAUJ5m'
    b'DeIXPhUwc5+erjMExP9s7s1boSwAVOZ/FfUgIGKY8ksY3/nP/OQnP/knPh1wnl+UnvVvuj3rqEPtEmPhebtGx1IEtVF8edIUJiEV'
    b'pQW3tLutdWdLnq6bSFGH8u0130QHzQponx4d6MYKvwiPg1b7VFdQ1r7pqGBoH21dqpGwjOW4jl/2YV1veGvc5wBm5p4ERFlV1zHR'
    b'j7Zv3/57kH5vTulJQKjOP3LxSlCZngQE/g3K81FJQJz84ebdv+3TAQuIo9PPGvf1a57Fp8cO1gCOWgtu2CnOQiJFkIKI2bqSDlKE'
    b'wZ+hxae26a1ysY5wR8lU6C0LiSOVhvizDd0YtoOLFg4QEXorWV9hcOXfpJfVcVGW8mCIOWr1i5eyfhJD0/UjIIDy7ZqeLQhGS/QR'
    b'RD0pfbYEhAXTR+RNAoJn8+lAKwEh+gOfHjcw3N7i9nlBDDsj4pOY/ytq51t1/jqCwsKAvWE+pRydrM7v6mHF5nHKmO8+VtnR3SbB'
    b'e2Bwo5/6Qbf61MBQnRgmk30C9avZfRStYyIWcw0gIGDgg6IYz0MIDG/ock10dNrRKer8u157apXpbYgxbV/4Vek5ZtgXGgWE8mzb'
    b'+rd61gY7xZgA4bDajHqTnt3pAaX/i7Lqj9agfHSK2AuIxYrNjZXLK6tqAOT19dKKzb427Zk16CaL3YN949f1InqOwlsGElf1sMtQ'
    b'krYYJQtmoX79Z0aDmBIQalrfIcJHAf0KCADDKi/elAwpfipiQ5fwh9DxByXm/mWvLs4q048N4jSCys/xK7QKnw6oHuwtYYMgn373'
    b'fF8jAgTEexpi0EbxQ1iTbAxoEvofDkzNgkP57/Sw5C5+O7krJBxY2Bgau3nto1Yay8hBN0pPH+vQPSY61u+YSC+B3bdOeMxGDMvV'
    b'qUH6BRGe6yZaBcKDj5OMQPoQj0UlY4hBBEQzygwMIybN4sfbtv2lkytD5XsSEEB5Dpae41qz1lKu0wLiKA5aPj0WmA5lEMZCVP5N'
    b'MKx7dDo2hsVHkk2i3/BxTUAYJZvfp+az4QSjrRt+Ufvd24dHl6iSwSXBEpVwWdf9YtlIpPCF0G8Cylz0OdbQs6fGMgkFgs2ccDqu'
    b'2WPpJ1GngEhQ+ZgGdX1Qz5ZulelHQLzhvLr2TEcoaztxzgLiRz41FqDXVztj1m0/GjRptEXRFdsiYuGUjmfp1KJQCUp7Xue6+kaU'
    b'gRaiMtgtUid8Jl17LKAXEgurSuoPoelmrGBrB+UlVHea8tzOMMOn0su/7pd/kiGGTwX0ogjUed5lx9LTsl8B4VmDP6aX5jfjfcop'
    b'zS7NRS99hmu4WGWoXD8CgkVacW2XOZOexUbM0Gr8nLhhj42BEs1YbWyH2yJhC4o2Toem/6fRat3Tb/GpAkpbBn/QqVVlcPJRr4hy'
    b'dMAY68fPD0g3T3wHXkwYLHU8UDVohfLiasoGOg07W6tOvDaveRiBltIyxp7ObUeLUPmxDDDTr4BQnj8yk+EOfUZ0WvRremfqsnDA'
    b'QaqSO3wzVLZnAQGUb3OaXfHz4C2KfeSX/C9pDw1u2CMOAr5stKbMPpozIj0pnT0197n90+OvT8NttU12205axpaq9gfatOtL06GV'
    b'F4CNFHTjd4liCkbH8I3QS1zp0z1DdSA0Tlk4HGAY4lMzoOsc9Iuv7IsxSrCA+CWzD3a/vlZRQCxLZZopGHrb1r9VXf/K2XuGe/xf'
    b'U59nRk5WERC6NobIXaKW92ahEd6aLjLySDN2aAg67nXyDMQQZDrvp867D61Xx+MeChNAppLXo9r1k8obHpM6QhfFX5VcCUYSfqBY'
    b'p5GGGlL9+7K06qW+4hdMPMy2sxS+JqrXDV2rCLbRr6F0LmDrPwFV6GWhd6pY9iUgWC7O7MVR0S9NaBJMff6gipDpBE9bptkR6Ac+'
    b'VQnKz1qOgxZU13w8iF1ijAyTGAhXlZg0LVLsqK2qXWJruOyO66o7zrNVGVz5GFqcSh0upGs2aNhjCT3IBtsD0lCD5dr9hKfba+1h'
    b'nZNmQB+BmY2zlsw7nZx81XH/nojVn1WAkEnkpJEBGgXChqOTxgbu/ZOfzxt0XPr/sTuvHV3WDjGjkTQH4qc87lNdUQoEk4YW+1q5'
    b'ao8d9CB36UVghOGhkht2z1v7q8xhS9+WTI5monNpCIIRJ3pLp5+xX/z+yJyR0SfUhrAr7BdtdxJpZcP5bgmLtsNfnWeozKxb5Zk9'
    b'ax/hTi3iGpVWhY4N9IBYdGMxlwVEzw5UqmOrJS9M3uAxqTQ+0EULgQ8RCk7H/fssEtfX7WnD4YyMlohQBTPCFDDzdpU2qrZ6sJ0B'
    b'vVeoThZ+IRBov6O7GGtQ6MGSG+onVpXo5buuVktQGYYJV0WU3YNUlZBZzsegXktvokzFVJOOLAU/VRIOl5LgyMgYBtQWmWVLQY6O'
    b'SmseyICoOhbRvs0vySGqGDpPFOxAdcBDjU983FN16hN4vBf7FVIeoWCt4bpe5EalJUcV1MDjHm6kBWSHy1Jf+bFXvDhOxsuM2QW2'
    b'MrWTJ9XucEyqNNOgvExfpi36Tz/66KN9ryvRtd8wnyThcLouzWQkYaY864ftyx6hD8CyWAJxsJRWTP/Q+rJmwAvkXBqOiHaiRehY'
    b'THnqd2gXItJfdHJGRgG1CzoZ2ldaYcmiqkrOfsq3lPxug0SGqmyMTFA5AjWXZwCvqe0/6tOTC0vj8oPfIM2nK8M9f7MtAgPQAUvv'
    b'o969i2EHY7cw6uh4tz7YQefBT2N855Ezhga1jS3uyDaLdniW4miagdNv/Hxg4paBkZROJ3QsaRKdDJfNUP4InSCibNgdRD0tVxhr'
    b'6GHXIRzEqGmtBi9jIKusyvPBDvNBLO0RFkhyrnG8nMeSHQ2isg0kY/5A7YJFV/T8J5xEGustaEvJxvW6qGOkap2nDRJfdU2PXsTJ'
    b'wTBNaWJ3mIhQBpVge0SKhp2MluxR2Nf4Cums8hE5WMcz+rCxKEa/16XhRbpmyiOaIZDQJiS4Jio6VUbvoK24k0Gtj01v9X+l/mML'
    b'COc7/ccgydRjR+2gbPfqBrfR3eaH5Gtxol++GGvoBTDGS55hyWjJtns9OVGpTOx5aFWuJBziZWOnYEoVu8UOGy3PimYIB+XBAYZA'
    b'NAx5RiYicMbcQG1ghTuTD9WmXtKROCTMohUrhPWbHa9mxHjoF6qHUIpcM63S7GmR48SB3tovgZeRNufdoFOV1SlrD4dEF/SCiy3O'
    b'9YJxkCKGBAIBwUPdF5o1BASS0teJcM1OQWl2+HTGhEMd05fRHP23gNoAHQ/2h9Qu0Rbwftyl4yq1tSf0+2WfK5ym+oXqCg1FlIz3'
    b'XKvjNn3zAnoRDdZav5yeDDLKz7itYX0GL9zMHlv76YgAabACKw1D0n77UBDyC4HSkwtsxvjCnQi7tbXUKgGCQOeSofsqbQpN1O2U'
    b'9gJTswHUdtE6tZ2eY0LqGhjuqYs6k4CYP0bJbrD0jBfjlwOTvuzTvWN6U54DaAQWDleahYPqZ9+CCx52YEhKC3CONI8b6WHQVPw3'
    b'Y9yh9uE2d8lDU9pHW89enUeTYD9YfCIeE63QbwLPIlxIT8Z2OpmeYjOoLLYMylEeIcRxxqZH8x56KRvMoOklXUWy+nRPcM9wyRoE'
    b'AUGLALf6jXcasSpCIOkajPtQJ/c4f8NaD/3H1RWjJk5e4xO1J6Ml3DaYkUjDycNK67jFvvLgd/MxZZ0UUBoaKMx9GOGh9tSTgZv8'
    b'KsvSgGj37szorEZn05tRgY2KRZw9EcfLnSR7O6jcUxY2eFgWKp/+M798xNfA9hHSngai34wxZ4TuUtpu9zLMgWctYozBt9V3PG2t'
    b'EYPjqiqzDMr3mm1Ye6amvrvQyaS/TrraaD+b8uI0SHuj3rTSGffs3Am1AwyolxRDA16ajxf1AXoKQKsySUsotAH9xxIdOxu550A9'
    b'DEmt407bIRqWkrsM6VdE89eaPMZwx3N/6v31e72/P3FFGvxg9P/uVv4Kyo937lmEgdrEQf0mXmramp+ZuJ6YWmXoqE6ndo5wUL1M'
    b'qw4Ur2NeQC8JgyOSNF5ev0IiwR93i4h6INxnL7tHIEz+iyIEAD1K8YF0fWJbfuh8YxmZar5DTEfwoAM6opGeowNyHMkjdBRK3+Ws'
    b'GApZ58NQsqXrvfLGrlh0JJTlCFOLOm721Ay3x+MWUql9tzWSZrSAXaQLbzK/xAt8JGepDASLyhJQFKcXIvAs0DF8HvyRPvZ1fjO1'
    b'OW3kfI95cF2THqPzmLCil1zG7EHfDSPkTQ8n6ADwYwiNwWP/CD+g49qHH37wXX5baLTd7El571bbWS7CbrVM7aYnzcHt+qjbc7I5'
    b'YIPoaAPJaAH34MmRqtAk+hESlGkup7owPiZ7BM5Rha1DedPQAq2i49DC94nRi+FM1/iMGcMH31rf4wbfVr/xW1jaLMSVtkYUs2Zu'
    b'W0wzrhcNZasE1RtrM5rac1+dXoYB8+kFpmhUyXCJkKjFT0F1rbLt4YjUz/DgNMOft3bRdS6a3sQbDx+qYvDKqB8MHcoCQN9ip70g'
    b'97b7Jh5qHEgahtrU0Pa0VP1hc0jt2McZfjkZfSAJCUvcJHlxTGnem7Mn0Kio1zaGaWOmGpnSdnnBV9ehhc6jhaR4EzPvJw89hg59'
    b'p5f17gk+FO/fRsnjfFedmxGKvgy1JaY8GX4wtT4jlKHOPyImLrxz+4HqJQ5lIRzcfs/r3rLmUBeSkGgy7LTci6AqCNtl4cD6i1iy'
    b'S5p+k9awCUo7oD24BzrQ3FPp3jCQYQQdv01NxgiElPc09D4nsV9FCH59n65+NMq70sx7Wb+nDY4S7Cq7XGkMOz7sd7s81cdQ53wS'
    b'Dj6y63e2OdQNhIRebmHgEXHEz6GvvTZsqGI35Tf4bwNSiv23JjJ1gPIkJ5lbqqNRPVUDU3rEpdC5jSTREynt/ir7SGTMhN4dcTye'
    b'ph04KaB0vgPf7ePU2+v3fgvuthHQE6xxpMV++1UHu27jrJT2vDjUj4DQveKpS5hD6kidGtvvZc1hWNALZgr0sCVx8llHWKzvR52n'
    b'PtX1ZY9Hi+Xioq6ebGpIb6WhSPO1de4J3xtenEtcP2owAiX7U/QBvbfkv3BKzNbs0bjJ3y62t9NxlQUEq3m7fkvliQAt/mZXXRbt'
    b'Ya2oa/lm6Psn7YN6kubA989TmcMGDK0XTdjwYnEXJEbdxTln6wlqeMxNH0lDGNffdnMezonwxEQ4Ndge3CMdoMEiREij5xOlVYEN'
    b'Qw79J4hNy6hE8xV6H0wnsoBpp46xOQzvUP9v+RvhF1MMHxAYSmMTZwTyYrUDtE1sC+SdYVtoBdWHH0TSGo7qej339P72zISkb52m'
    b'MnHKy05Qs4BYBq6PyBLtLUk48CGswjHmb8vYnYBwgaFV/oZ7I+IAvNxqIxTyOU872wNChsYa96Ljbhq277Whweo/fv6nVa4nh5tJ'
    b'g94B2uFT+CToeJZ35dmh49bQbuM339lMR5yPYmcp/d/jGakYHuq4xZoA2x60DLhCutpS4T6vvDt0/bd17FlroP3oG+5q0SaJizqW'
    b'u8yPPfTimctmDQUfIqlyfQUJTaCsKAUcvdmsztpWcYlGoHzNU2NsyxZTZwgREpyfPRRTwy4Hz0W1pee7nsa5qhMHH4TGfFBHQ+C7'
    b'540AsdYQ4juKdojQ0MJuQy9v5kN9Dz8HHSN+iN4bBkE0OrwSF8H8On5oIXGgWUhY62hehNdXWDfXlXwcyquSt3TaaStjFqCPwKY5'
    b'ly2tyzMcfW8UTINRHZumNYpGDYFG6kas8e1M7cENI2wPTlvptCs+borMgn6vca8XXpw0Jv0+g5pLXfq9ePoexCR92FhGFWZehCAU'
    b'vbWO7/ldYDh+tpmhgc6hZSAACAewUcdzLrPb59jUmf+hpekYsUac5zjfjrr1e60o7V9BbNK+e3jVyVDogoVD8tVB6Hc1dGfMEvSR'
    b'cKeOHbRKH4neZEepd6gFqnMLDU4NLWY/EhAWSjvoHoteLdL0m/EnWg69IQ1nD+cQBsp/wkIj7Bj6/YD/s5BokYTdI27wbPI64zkc'
    b'2XtkgfpeYsgN+k7LeSd6FmwEeKkWGpoZjWc9EoXbQOdf94zDFtdzyv8PqY63/P6O6dop+nSstSEP3w1GRjBYaBAIpj9NbXqmikhk'
    b'LAOnrqTB9hwTImMWoI+yBAbVkY+EcEhjQHqOvhZ6tYKusauVgNA1XvH1MF6G7UFpTJl9iiDQb9Z/ICCOck5pBAohPz1Y6kXXuFfb'
    b'zX8Ehn5Thl6zoZfz0IU4BAdhFCfPKhAAura0rZnein7ekzAs78tMTIyO0Az0+wDpvDf/T9oBWuC0n8A0Ey7lGvFf4FmVViyuszay'
    b'z50D6byvj0WF8RghpP8s2GMmgaHLUV13RbneXqDyGKn38WwWSKmtnSzuPWP0oA9E4JdN/mhQIdXVIGoJRKu61rlXx1X2GQ8L2Jcx'
    b'be1eqJb6vcGMQdwAlrIzdj7tc1tshJueq59mBnY+R/hENC39xwsPp62LzXPxSlvjumnwbVVkmEP1PS96Sfdbi2uv6mJGAV8BhBtM'
    b'dxhh5tNJsF2ysMPrldkIhkosk07CcLXvv9hKDgOln38r96xzrHHBGNmwtb7StpftPHwDGzeDYc2soamVoTTaB++q7xDyfHPVkbTV'
    b'T0ptjSjt8y/69DhCHys287VwKKac+IjNjNYrVMdiNd4THkpQJ046nyZjWDJK6Xe5R0yxCFA/SaMHYhhBbxcqruokgAjnsZ+ksP0Y'
    b'MUm7VL5v95rnzQgt1VmGH6qHcfo1GrOFGsOvfeW6EFzOB8Oz4jERzNkwhQvEICuU/qmFIT01dAvGiQzTgm6fhQOGu5baja75HX8X'
    b'DIUxzasjgpZ3GsPE9I6VlxWWBVPTSyud6/LuC+Go36+Jrpt5r5PPpwYG2obq3CAqjOJ+/wjwNa20qIwRhhosnosxLZYEhAUGDDrQ'
    b'GJFGrzrwlUhLhlO043JjxUDGOcbUYYXXb5jhAu7BLndAybbkx/Jh0oo9RPU7eQl+VGZq/U/GTY2hWzdMnVuPUPB1cBjCFnIDptO9'
    b'HmwSZBGbk/yJ3Ls3bItowZRCpG3RO37U7xnGjmfXEeGHkRZGnyFgEsgvQkjeRFiQhrAirfSd1nOO9ChUgs6l2aJiqhMonff+Ec+g'
    b'Yy2GQl0DGxfvsFVbavuMGSMON7hNIoxhfNBkwOS4swZt4l414CdVd8NUKNC5CLWvxlUMbZTGVB5aw3kRDFT4ROh3suIXTMn96T8C'
    b'otAg9Jv9RAjfT96WjROm0rmIFK5jsSJV6dg9rtC40xby+g+jMkzBVrJS9JLXpKCFNRjwLAyok+hKLcPv6VzSAhCGbYc+QOd3m5GL'
    b'e2SoEO9BQtRJLaF7eYZvqvtl3UXDvfg+uf+O1+8Glb9LdYVvjAUCz5WExO5B20/GiEAfk16l2DQY8u8zwSg1TyGq3uTf0DA0UGPG'
    b'2zP5QxS2Ax3xpkQQ3FSDLOwEnBfBaDB1qOr6vdbq+wwnrQRdZ2PKo78N423OWXUPQ6jqRXWmJ//7brMiyoNNBOGKXaGl9V/pz/n5'
    b'jictpR10LystINJCK9KeTVpPp/IIBeWNRVlJ2NUJfQeMrK20hkvct7NlTArcGzPvHr2AKGkT/N/TSgvoF2pAGPGouzDAAf3fwPjY'
    b'Y+RYNwD0m16XNLZxK3YWM/NiBAxbhSgECQ1W12jpCgxTKc8pX2OGmzE9r8ufIACr60RAEFmro1U/3Y81nZOq4yWGHT4d4NnNUF01'
    b'CL1zbAk8W2FL4ChCeCLECxuC/qM5oRUUa1n0LNhDiA/S96reZvg6zHgkrSHZsCAiYNfWTjJGEPrINDL8Cmb0DCLmtQdSSwE9MZqA'
    b'6m1eebjGPWbD5jz6v8G9esN+CPpP8F2CmSYB8ZrL0/u3tMRbEGI4w0g3ozGbKTHwxTBBxyQgML6J3+//CnUgDFykAR5+hDu63x/D'
    b'pc3pWfXcqPdc/0o3ZlIeZhUiapjKFVPRSttiDQg7xzN6B9h3kmPTXmdLwnDg7wX8zVhkhXAq2oaegSM2lWIGJmPCoQ+N8Q9t4qaF'
    b'Q9Iqomd1j9T3VFg7qN6X6X3N9Gm6LwkBmKQ5fgGu2zjzMOePloFRjPB4bYOYqGEzxQizw7gzdi9XWXwzOI/HZhIQsfZBR8rAIAjL'
    b'ttsP6hz3wizHVQSWhVvslu46I5y7nuslF2kLbA5pKthJUb/vJ3rvkjBCm6p9xyndJ7aZQ74GVLY17Ncxb+g8H6GGwSrLYE43hhh2'
    b'KA2D3UEajrPWAtUNMzIVV8yi6BppDQFq9gyGVhoL0HAA2t88NGkF1ZfcvU+1GsMjhDivfIzf70RTUF4ED2W4DtOqaCwz/Aiagdag'
    b'fGyDf83DjvWk67jdvf3+yNgByvOin6s8e1MMM0SndM9v+T3V2oOrPmwqdBRoW9xDrKPwb2I3vJynL+c5zCA08ktJm1DDSA5WqMo0'
    b'oKHFcFDd9MYwZoO9IkHpu83wMAvM29E12IxE3tAQnFxA55NhMJjXz8/K1b/38APtiqnKyqq78q63gAg3aTE004Lcw6etDIhK1zi/'
    b'EAYMnXAg410Xz6b7wY7zVKtnGBSql2fEpyG+eXq/FgzXpdW8nWcoMhqghrFUjZKxbjGlRcPx7yuowvo/DFWTYQSGsRnaA1B6TAXS'
    b'y9KTOpn0+xku6GfDUEjpMDcaQDHzUYbS97h3T719+CMgIHTsKy6FyoWRVXWcSDMh+r/TQ4/whNQ5Fp+RDwNgsasZWo7O4SJ/VvkG'
    b'iv/YDbrGvdwL10cYWDAkhye0R/bQyBGfMtpDjYRGjL9CMctBQ3Ijuoyg0HHWokLRoN2QUbljhajuhbUF2AkwdjYsOVcahr/TFigN'
    b'TkQuR2/NECqGT/odAkL0MQbKyNgZDQKJEHoqmxawFdG1lIbH6UHug3M8A4TQ8PO8FhUINqwurnu6OQFBmQSDqNAY0m/dJ3anl4Z1'
    b'/YwJA+qvGs+LNBwakIVDg0Yh2qnzQ+9tdJ27dB12lS78I/Q/Fnp5qDDDKxQnI6v8TAGympIITfr54AkbBA8rW/Lu7ElAUI/yblFd'
    b'OFURu2Jvekc617DeRecQVsTswNDKtCdLudHSGDoU07nDggUiQ4lwu0+CwUcI2wszQ7UPYzLmAWg4atAvw1glQRGWdf+mN96v88/O'
    b'ZiNDgIkZiW2wspVzk+4Jpj9a6q3pOVOkLDSRQgPS7yQgblYUEMupF0IIeRiBRrKxHdOTzvtRvlmYJvzuQt0LQX8QRAjyBo3BxDtY'
    b'XVFjysjoDPU+hKNbrkaX4jekBpd8KBiO4HW3alSMW1bbt4tgfgQZBs4Doobhkf4jIJhB+bQKw1BehB3hkGgfgkHHOV+PoHvgOfBx'
    b'4b6ulzUGUfpmaAz4uuT4kBn1Qw0LlZlGiMocMx0tGiG99XYxDka5OXes0T3AOMwUtGQKtBHdK0url7XTAEYVvndmbRhGhC8Hml36'
    b'JqXvg4/GKlEtTlUZGR2hhoZzE2N7euRrHm6E/wQN0loFMwloFfRY6nXzfHpd0PtlIyXsH/iI4ETW8P79PfAWPaa0l5W/r8AwGRkD'
    b'Q0MPPBNRuVHTG3owfltY0IiJ/rRSadmXvw/o/RExjG32iFURQYMtCMJvhd/+zw5Zu0TS4LJQzhgRuAHTqzH8SJ550YBTY7bgwBZA'
    b'z7daacSczBb0FsA/Qu/nPglgFmShqbETdgiCJIBLQgIfjpOidcozr7cPyBhxMI5XI2UakjgUGMWSITMadmrUbth4DzIMQQN5zgbO'
    b'2teAjAv0DmJ7PQkFfBYQtDEL4XdVvD/eJ0elobXtoIyOeSFVxniBsa8aLrEocNdGWIRh0w2+PB8PMROC8xNOWkRSepbesNV6ikkA'
    b'6r/eBbYEjLlrRaEliCKkG+/I7ycMwCWhgBGY8HgYi1t6n2ZkjB1ozKIkLJiHT7ENC0bgCCNAPg8zECqOWZGV6llZ47Bk7MbW03Eq'
    b'2eMDe82yh6d3r2KYxRTsDYRBEgCJlJ4IwYng2Kt3gA2i41qUjIyxhxo5U4+4dDM9V6jSuCVzbMMoZWY5LmbBEeh1FkPpN45B3xCT'
    b'SWOZG+HBdbGn6B5wa35M98PUKV6U7AeCkAtvTVHDM5WfledPQy+VZ5VtDL1EWVPImJ9Q48e3goVXBCuBmZizvyIGCYNc6lmVFo5Z'
    b'/CatpIIjNLBloG3gzkzPzE5Tm0XrVC9Gvud0fEJlWK3JYi5WM6LR3I1zFMRvEcvRI83/IfItMePrtsK+Qn1sdrtG/zeKEFYMjYjX'
    b'wH3Epji+vwYbAs/V4hm4f4Zge3QeTenRbLzNyGgBMckiMc0DYhTUaXpQel8CuRRTeWWGaybOwXz0xhD5KCvCLwOPSrQVZlKoE6aE'
    b'GPIQ/4BeGyGT0iF6fvLD9DAy9RRMzjUSsyt9xv2QBqX7QkDoP0KEDY0wMIZA0Lnsq5CR0SuYFWF2Q0z0mAgtA6FBbw0jEwoNhi18'
    b'LjoJj2YiXxVqVbZMKR/Xh5zGcAJhxH0i5NCOXtMzPKE890yq8TUjYyTAMEDCgNWKTyE41BO/ARPqSGwFhin00qnHh1ljiCIKIZIE'
    b'STp2opTfjI8GgAGVeqkfIcXQ4oiuvUv3QuwHtIJnRKz8HNoy7oyMjF4hZqR3RmVH8xBjPyKGfVLE1nvYDdaKcP/GQLqFGYVOpDz4'
    b'cxBxa63qQhC9pN8IpQjKy3X0f1H2WszIyMjIyMjIyABTU/8/bwsWV95z5JMAAAAASUVORK5CYIJQSwMEFAAAAAgAAAAhXDjzn9mU'
    b'CQAA8BwAAAgAAABmbG93LmNzc5VZWW+kuBZ+719hTRQpkYq6YLOjkUaan3E1DwbsKm4oKAGVZaL893uOjcEsle5+SdHezv6dpR8u'
    b'bSlqR9btG/ksq/5a8480r9viJXuryuGceq77mBVt3XbpgyilL4tMts3gSH6p6o+0as6iq4avHw/WQ0dZO1feiJp8Xtu+Gqq2STtR'
    b'86F6FVnVt/gFS/pLZO2r6PBeeq7KUjTZhXenqkndLG+7UnSpd30ncLQqyQMNme9H44bT8bK69akXXN+znBcvp669NWWKy7x2Tvgr'
    b'muFJ1HV17QXhA/GjR+L7j4cHz/V8yol7GDre9FfewUHCksfnwze3Y7zN4LYbeQn11rd9uF1XjeDdfNvz3FKc4EbuFh7Qw8uhm3s+'
    b'CdR35JZeRFDJz9mVl2XVnNKi5pfrkxdd3w/0SF/fDsy/vj+TcTlQy1EA6z7FdSX+wkJfP9ACBb8e8LdqrrdBfbW3wXz2VSl69XUR'
    b'A1cfRdsJR1lx9gRZi/eM19WpcapBXPq0AKFEtzU3ECOf/7v1QyU/4CU41AwpaKYQTi6GNwFmPfEreBPwauxLXGKJ6h1jEInCJ2hi'
    b'7TX7BM+UfE7OMmpAUhlIqX20r/4VRpuhIhGg2ihDGurEm6hO5yENqZvVYgDJHOQZjeAcXT8QlwwN6pz1Me/ItGpRZ+RzpMiLPC8K'
    b'i6IHZlndC/T2K+8qDr/N7QJRU6QDz281uAv8u99hwAMGZoJpmgsJNkLCWr9//GG7/UMUFkKyMW7RKUbyKjzad6c/8xKiDPUeQ0g9'
    b'BGFelMU6mDDetVKdTl2Hs5oJ5TM/s/LaHrnH/TLe2gMc4XCM0eTexhxBsDGHrQzNB+w0ac37wSnOVV1O5kiSIi9Dg17J4+ZOyiW8'
    b'vNDiEvhG6Yf2moLXjC9Rf1aot8Sb4tYhAPyN9LMWGR4+0mOoCQMSXM/kc7yphadMBbEKbc+/4/B4uQGltt2LBaM8ByS8AWhWTS8G'
    b'ULOF0oY7/J4w9bXqq7wWQKHCyHXEK7Dap03bLGlA5OdVLebQn08ofZ1UhpBVDd+gp1v3hOCjDyiE6S2I6fc4Rn0ipg9De4EPQ+fU'
    b'VWWGfxx+G1qna9/ACWW3NqCmQT5rIUHsrwUt7aeuddDiZS8HIRRpUyAsHCO0hOehIS5geE3ZHXGvF7UcYS8bxPvgqOUU+VgFOd2i'
    b'lGFhzGSu7TZW7pjgmwN8y1VEog+Ci/VwYDSiChaTeqe0AecIhBIZf+dIRJlGJv0VFmgj73OdntGJDnc2ZVvcemf0LhBwlmudAhOd'
    b'AT1KOYvK0nz5/nMGb+FpO8P7LIrj0Ow4rZTo59RgkLIumFTLvEGoj0veQvrSFhyDTSfMEJGfxWjjZSxutjHnKcUsXRS+AObsLGis'
    b'Vrg8mKxmyxKywIuTlTkh7/9isULjR0IpVAmUU9enoDjPY5SSkEKxYBlRQQFBWI8Q1rkfQw702GEC+sQPA8ldsVBS/3oyigq9CTzw'
    b'c4GG+s7ox7aOR+GjWPgiNzKOi4yGQeT9rphewBiTqjbLaaTEtKn/t+QDV36IC0V7EX/K5h+Lp8P3Z6//7PEvZeEmcsV/mPilz3+X'
    b'f7BNRAvgP/Ji6lv8V61T81zMRIUrIulvkyJFNEpUUgx+ISlCicCgRHk7g1eqRQF++wYJx8QKyHODynQskhyFnYiyxnO5SOKSLwr6'
    b'WwWZoGnVa4e/2wZr9P4wLW159uZErlLZPW7usbLMvUZBoYz2qrh4LhSTSUHfVlULFbI9FQbbMs/TLN+aCjhWYBu4LsGa5T8e6QG2'
    b'ISt0lTTcJlEeF0Fmi6ZKwCUp1+gBSzjHabvcSMWwGPKYqvW9xFVaVIEJkj2pkxNoWSvbDPsvmLwE8KKZ4gGRBpOu+sVkA9XjRacd'
    b'7LueHGxB8M/zT5HubvWA0uwWpvcqFgfC5RcC6/AQ+hHkQhoseqzQV9C3wtMRJboczXWnILpfQa1LpRElr5BdxV7xoAlEyfQ+fm4x'
    b'/ictVLYuo8dlPO6UVScKRRU87HbRvRMWoNvm+dcwikHnyrBzhQTC/Fj3oYUX0JIwavpQTkK1XtLQpyRWbXJIhW/6UyvlOFhouKrU'
    b'eOBBxKRMioNeUxmH0jKWBWcHJ1aLVGWmJAldKVl4GBcDdVSWhQxZaav9tzzKXSl/qou2PrvNmvSITGDOBlhBdqCZi6U86F0Hwpg4'
    b'x0htK25jEFWG47Y/Xk2UGkCHMsyZuRqad5mS0i1iUSbRUsptJ3JPSLZ2MSPlbH+nuvCT2HgBgHweCxkEBCVYRNNRYaj1goJaNtWP'
    b'/cudN02Q2o/5MfqO6yYkZuPX89wNxTNcmBnDnQAwRRV0jTK81zey3b4xxBS5LsmRrOy4CqdvBhs5h0If7qpQsycqUDmZTPR9+24T'
    b'3kkz4TeZeuIv1+nGllglB3b01MBHTUc0Z+qtFdVFsotc3a9YbT8ma/IQ5bknpb/WDTbHW/Lj4CTElLupSZg79fkRjwUX6yeHrm1O'
    b'O48mWHSr9ndT5sxP8iQHbFjAcX/h9VxG5axgZbLxkUS5CHoItqjbCc5fL+IDWLyInuDLQyf4BXjsWviLHL8Ip+T9eWw93C8ytHsb'
    b'DqDiF7x2ERAcT9dOSNH1TifKWyFKcHIVxk3r6B3RFOL5U8WAHheQT95AdKlTMxvBMe6J7qBI1ciqQSNPBx0IHHBeXQSo72d7c8oa'
    b'4wHz7+eZzbm/jVzUPeFNSZ4u/H1cTdDdNJ/LyQXFivRr22RRa9BEzZFtDz5G1deyHLZmZt64qcpEeyOe3tzuueMeFmrLwcXdOZFh'
    b'G6oGa4ZgqobkGDxayprUErlKLT8IuTfnHptwT8E+pg1PTYmWszUUcucNNTwdq8dxPjJpW48ad2Qep3HLnY2zfzMvWw56CLkzJts7'
    b'tnQN5kbTuMFMzcxJM10CNa5nS98Nn3QzoFOfr6uFIJwdreB18YRFCXGgNvHVIErT2xtF6ZFRNk6JzARKNR96JqVtrBbMyBQT4J0J'
    b'laoVTV02reoFPbpSq5BVrlihTRMtw+LEFxJXRKeZmKEezwrcTO/vjZgWme274hLTTop/xvy3OoORiv6Lcb1TthpHZ7q8sYdkCGFD'
    b'cbbnTa49MjP/d2AJtt+9kx2YYRbMsJV6yF63C7RXUbO9MgLRmvQMUHqkQ+0p625FMg6Q9hKOv7Q72fTCS0YN3FmndRu6F4d2L+lR'
    b'DBD0KRUdgQoOOzTm2msXThYJdq25HUhkIZYDn7t4OM3nVOiBSNl2YGfAzaKV3MsB4VYp2j0mNLe8w0ikQGpKXzFgFCD7/wFQSwME'
    b'FAAAAAgAAAAhXG9Tke9pDgAARyIAAAcAAABmbG93LmpzpVnrj9vGtf/ev2IydgBSorh8iHqt6UUSpGkAr3ORFP0iCDVFDSVmKVIl'
    b'KWmVtYDce52L3Dxw0wBpXcBuHSB9oGhRN+nDAfqp/W925f+hZ158aLebttfrXZFnznt+c+bMSFFU5N5GZ99CCC8zgrI8Df0cH34L'
    b'CH4SZznKVtO7byEX4VmeLwYHB+v1Wl/bepJODyzDMA5gHNgld7LM/WRO7nhjEmUg9cb4beLnepAS8g5RzkADvvjT+xc/+1+0e/LZ'
    b'xYd/xBoK4pL28AtOy4G2+9EPn3/6foVvUdI431YtDU+jzWJGLdJQIJjdh4/Onz7AA3xsWsj2+qiPDGTCLzxRUmfVidrIOjY7yJ45'
    b'KwdrQu7Rg93XD//6593/fHzxf0zeRmY3clrABz+9lmkcmw5qz9qrNgxZxszsFrKffXbx5OdSprAJPz1kUKOmQxUdOzA6s+Z2qw9j'
    b'1ryLnJlV6Hj4K2HXBNm27nzP8SxkgSKqqo2MVV93vDZ9oopbba65v+rPnZZpzux5ywbvCn0pVdWmIbRb/VkPYu4fd0HxzDQky1Sy'
    b'zNqRDfFBmCbE2urNbMkyFkF1fsAYOi077yD2KTnyhdBiRQ5y7lgwKIeCmA5B0NbMbFNnnZU9N1BvVQgHCzFR7TtgpD8ze+/woNrA'
    b'Z63Mwkgs/LAimoFuqz9vWajLZgZeMHBtKSSCZeznYRIjEim5N9WQH2UaWnnRkqgCIBw1YU7mgJlJ4i/nJM51PyVeTl6NCH2jogxh'
    b'CIUBUkCHygR0P/Ky7K43JyAK1JKFWUAvuCheRpFgzslp/koS56AQ2BkHF0hJvkxjxkQJ26rfsKheFa57eZ5m/4LXd99S2JKFRVS4'
    b'HySpwkWHJ9pqhJJALkwQSEOSKdyKcDkj+UvwHo6XOVFONPQWPMdTZaWq3+x5CHaUE7Kpe7wIfXCYR4VpxdDOViFZv5ycDjBFtgVL'
    b'sY21IIyiAY6TmGANKlFyQgbYX6YpePlKEiUp1jAnt9bhJJ/hgam3nYIWhTHxPQqlNFnGE1wbeDsJ48qIl4ZeaxZOJgSoebokWxEb'
    b'eKp7iwWJJ4pwd+GBJe1sMuAlZgjBjdD9+6Li6NMtpEWmBKRlRnjgaTyBwJWYV1lBXAHpGLTqWRgrMWqgvql3rT5qItPUbctRgdTu'
    b'2X1Ld7p2oXuFWlwqiBKYzxVY3Zb1L17OS0N3l/MxSZVYz5Nvh6dkolh86opZmkIeFpnCJkELAD3LlGRbOWcMyjDiui4O596UYDlS'
    b'zP1wiOls7J785+6/oW7//sHFg0/g/U080oZQUDR88d7XtZHX2MiYynz529rIy3g04rnfVhAzDmNazWOyhqAXSglkJJAcUBRL10v/'
    b'xG5A43MDnX3SycLnX/0RdpLzp5/iQ8EZBsoL1Io+8zKFMQL+GQHwzwnacKRKdjYylSOqvlhmMyXQI7rTqVX/RYZeSlNvAxtfMleo'
    b'qIaUYQwlo8j2SHVvc0qNrEcknuazJj5/+giXVApfBaO//hlhlftUW3UA1wVw5JkSa2iejMOIaCiMYSuGhSuTc9mxM25sEG815fta'
    b'CB6dlcnhatRixhUlbOqOehCrDbtjlOqP7IHldEeHewAphs2+M+gZDiSgVGD1DDnnl4MJQgDvtZHwSfahLJAUQMLZjoZmz9BM2xgN'
    b'ho4BT21pQ7hUTZLQXCjW5wAyZXiqbUYaR08lGbKGEZ9k7rCIVHhBCxM4IVWhIzTENzyn6wU+oPtG3+xZQUCfvHYnIDZ96va7Y6CN'
    b'hszSCA2oiNMj/cCgw52O7xNapW702r4XOPTJMUjPJ4WI9IFW9ojkiJY41zikH7dMm302m6oMQPr6dphDxlwFqpJiWnaTsjXsJlPZ'
    b'MPtqC6anYcHO4Sp0qNVRDzqHhQ5qB/RATZV73h5SSnPSoOeWMBi0zMM6A9PkDoenzbxh08yzp762aXoNxe41ew3usAojfLKHxqip'
    b'nLaKF7Wh2wbIWJYmaOaoBcJmD4idulydazQqndlCnwC977/tPjgMyvUuC4BaB59sQzrPRhXLbLavCod52+7SDNhq6R5VaDdNR4hU'
    b'JWpMZrcWyN58c7i70lcB8sWpttjQ8gN7hrI4VZsY4SZ73qjq4Z6KiYuPcZMrolnE6BX5qmdR6BPFVGV1wmoNFgyTrttRxdLhJfPe'
    b'LbqhItZDuTiIWl4A0UyjZI2psZtnky1GfOOmb2x5FRS+77vYwShZeH6Yb1ysWw4+uH2vYvsKc9doLhTdPJMeH+m97oBmRDc7TUBY'
    b'gy4Ytqb4UoHJ7JqqesmtigboTAawqW/3XPvn0yL6Howo/Q6r0y42DePKLBUwxTcmju9AbRlAvQmCcdDHl7w09Z5T0CZeNvPojuBi'
    b'aDdQv6uzsU0EelutCYm8zeDmGc1FiyaBxd+01YajbrNDYAhTwqr2oOpEnKRzL6LtFllBKSf4choQy8OLFmTCuKpyBK5utpt6p81y'
    b'b5qNMv1Ny1ShSLtmKzi8JLcm4XQGmB9OG1BT7MYUfgL2GcBnAMTRZSEvd73TMOMrolgtKZksAd9KtpxrC7Y7wlNTGBiGo8ZiSKVG'
    b'mlFdNvvw88PUjwjyT+k8ebliUNj4G/Fm0reUvjC4dZxmHWrNngU1rmtRNtodXwlcvbeXXlkH5Oc1Hp0W3my4J/3rDJkmWPoGBbbe'
    b'vqTiG4VM3XGk1A3SDeBfLSaxhd+7NRVM7JBw++aZCI1XIKxubx1Mb9+TrUVBvqLHINGk6APqfcXaFQ0FtDkDWHGGNpMUCyjQuxxW'
    b'uOGU4NYONmwJD+gSjkm+TtITqK5iizyqUFuchKucdIVCs63Js9E9eja6ebbewp/Z9p62gFaQpCvyUraAVfemB6HI49I/PtGIOr7M'
    b'cveK1k845kCkbadoA0XW97BCIUrhGdLq11iXQC4Heu2O2pjVQd1u8jGzR6FcRXL4og0Vq2+MofWhFWvsebR21Ysyr8M21GGzwRU5'
    b'bVp7KTxqE4zoXOhhHJP0O989vkNPyBA0nKqKhlJ0fTQ7alNQ25IaeNAE1E+4oO8ScpJ0rNTxkoXvEBdwUk03cIW5e/WBt2WaPcT+'
    b'WHaH/l41e1oJI6YLy+mkXdjcS09gl8Dl6Z5SQ2gAw1v9zmEIrd/egQg6mQY7PP7H6wftnganmakbvtij1VeDqYLXIxpG0xqwD0eu'
    b'O2ap6Za76DGfEKbLTzLFUxupSvFZUOmhllOjy7wKtdQZWLqtXilVG6/BgA7o3YFuO2zqqyculqBy4t29KlHskzf6Vj+YTPb3Q71L'
    b'CwmLlJWPK6ULZqhTRTGjhcu0KgZ6ft8g9eakWjFpee1U2Lse6cAOXWG3+5SdOlEkvGUaABer85Jpmoj+8qvAVqeLWr3esWm0ke3s'
    b'DXZ78L8a+HhMF1bFUKco0izKeoE2+MJuseDAaasozeMJHEiCcgLEQmEzcGmpQFM3JlD6oItgF8IagHEJjeNeuU29hUtgmUzCFawE'
    b'2vokKa2CKFvMSErqY5yGa7WNHqAZV7bw4lJFi1nGWulATSpIPeZmXb+kSgvyXV4KUWZ6i4E1HoueL1StYhv+H2BBgezH0zpvUzwF'
    b'sewZeEBSPb8LEDa5FuikIq64dnOODtDuwy92Tx4hTsZSIc2nVMeKlcZNlLdUlOPSZE1Sb634+Wl9ctIkyd3ionFKcnHL+PLm9YmC'
    b'WWZbAe3di4tS5QUqQ+9cXgBterqM5RVCNfn85gkGK7MDfkZhzh+T+A3+TcLWBS1VyTBeLKG/EzdY1OHqKE+vS79oMLQgpn/oUw5P'
    b'W4HYZaxDgaX3aEn6qufPFGXD9jwuOtwcKZQFttoJ9HhH/GI7ADwM6nR2Z50DfQTVturC3Mv9GZm4pSG+1VZ5ACskYsALwukyJRx7'
    b'jCozyV7qV7F8l2A3Tljbu6E7wrvHf7j43bPdL98Fv56/9/Hugy+ef/AM09Pdxa9/dfHxs93jh2j30/cunvz8/Ku/oPOnP9k9fhcg'
    b'9Oj5j4H+5NHzT9+nHM8/+gTwhc6/fApc9WXmi3UKLsMjWyR8rXmLOuOMsdHvIBhqmXWp+PnjTy5+8aDOPye5t7d+KQlXANFkd1/C'
    b'W9wUOea3ZFJXCfuZRuVrNqaA+Vl9qTOSlGYvUp53hxxpYvZEe6BdNcT6iZq1MKqb4vy0piV7I8ky50Ni/Vw35ZdmnM2mvEkdFO/P'
    b'PhdXnephcp0+fP7lu7v/+g06f/b04vPHFBUXH727+/zp888eyVTXcSDCLhYOvQvXmDJe4bQJpD2MRpfuztJkfUVCyvsCKBtcVKWs'
    b'eh7mcP7klL3bNtik9qCSbebjhC4bOiZnsPgaQq3LX7FVhInMh7jLFZf0XrTPGLdYlKKcl2cT8FiYpS7w+1wQh4IL0ylGgEneEovP'
    b'vW9gat+cqtUcc78uJ3XM/INpzeVK5GCCVKCxnm8WsPOL0cOxPvFyD6BAvz1Yi9rqnhSX29egJBLrD4u9a3gyYutOFA108dUfAEB4'
    b'L9Gwgy0hgycUr1BC799nT1BHj8Q2huW3ubguSAts6OdQQPdlF9fIjgVmsNgTcZM7wOuGKEG7h+/D2oCxwsa18U9I5qehKHTCgPr/'
    b'geM+GH8AnZjsJ1jPUoKLZlk9BIZq31EaWcZwItB49Su/oaih8HqQa6C6KjiZvLoCJN4Js5xAG61gPwr9E9hlAHXFXnyksxiSAtTj'
    b'PUjXimgYaZcaQNH/aUm9FcuWY5bdbK/Xg9NwVt8qwvi7bJ7/QSmEuX7ztZfpgXsdxhNYl2++Zn//e6+/9fobd49g607yxAfvWSt/'
    b'/77ZMeju+LcffxP/jF35gIDVUwcVU/w7pbLe0iUCLc+VX+WIZk8GesW0Yk0Et99P7v70SBoU9ZoVZVGsCwDwhkFCwFtohTGNzYs8'
    b'2kJ3pqdkEXk+eWUWRpOUxAqTLW5Jylx8G4qFewYcE5IOaIeo1coUtFRblX4393dQSwMEFAAAAAgAAAAhXFZunYMRDAAAfycAAAoA'
    b'AABpbmRleC5odG1spRpNbxvH9V6g/2HLXFrAK0o2DORAsnADFG3RIkWK9loMd4fkRsvd7e5Slm6yywSO5SC2I9myK7k0ICdxKqC0'
    b'JTsK4KJAf0qO3OF/6Js3M7uzXyTVHmztzs77mPf93rD1E9u34p2AGoN46HZ+/KMW/2u4xOu3G5t+A1coseGvYbSGNCaGNSBhRON2'
    b'YxT3zPcb2hePDGm7seXQm4Efxg3D8r2YerDzpmPHg7ZNtxyLmvhyxfGc2CGuGVnEpe2NMpp4QIfUtHzXDzVM761fX39/Q22Pndil'
    b'nRu/NtjxA/b0JZscsedT49r83q7xn+8MdvuUvT0y2JOL2fmukby9k/z9M4Md3mEXz1tNAYpYXMfbNELqthtRvOPSaEApMD8IaU+t'
    b'rFlR9POtdkRdasXUNkPfaiyH7bn+TQnpeFEAoI7vmdYo3KIrQAfECc0hCRRtp+8RdwU4+EYljOV5ZkhJ5HsrwBFAvxM56qyUhO4O'
    b'aCek1HO8/ioMhzQCHRF+yjoGAJ8TxIZNezQ0otBqN2wSkybARX649jGHiSkZXmt0Wk2xdyHclhNxYh8XaS0Ddjx4pJ5FL0UyCH17'
    b'hEq8PEVkNxUxgoMRmWplOQI0pv8BLjUjhCVedJOGK4ApAqZFIioZLpnEykjoduASx/s/0Vxe6iSQ58577nJFa5a8iGirKWNjq+vb'
    b'OypWAhrLJVEETuLElK9I67edLf2L43k0FJ/gI1GfbvqhPSThpvKr92K6DU5GQoeYLuly56uMePMnd4A5Z9iXZ48gSEfgWv7Ijak1'
    b'WAtA1gZxIYiy8RF7ejE7ezc/eDK7mLI7k+TeLn9+cx8wRHHoe/1SVG11O5xMq9nlEhB7Wk2i2PdIerYhqBpe8ywnb8dsfAxM7icv'
    b'z9Wh8di5U3I/MXkGgQSQHRtiZojhPyB9iJ3zTz5nd0/mdy+M5Ntvks8vMjZ0hM6Qb9YxipUOOz5P/nnBvt5dCJ66mI4h87vZ6ykI'
    b'0JgfnMOxqjHwSJyDxgVQkRIUCMkMRm5E5TEHjm1TD04ejvi+ptNRKWzviD2eatJuAqh67o7i2PcMnsTbDfHSMBwbQsbIdYWbmbHf'
    b'77tARhL+y8ihsan2Im1u8xHlUIQz1GGTMXt9LtQFOsetwoqbYMap7dOQP3KNK9y9ENK3ZvCcE9cnthmBQ41AnKEPCb+h3iSUvqPD'
    b'9k7mjw8NIeLkxTuRu0/Z4Ulyd99gJw/Ys0+SvTvJ3sma4kYjBv6zGQXEguMKgSpB5X2Tq8TkS2l2w00cXWuwgZi4tZlYKFTZ3GCj'
    b'k1FXsAg39G2AI93seNqK7hRFpAZ4Y3L3RcZOnXrRqDhSYJKGPT8cEs+iRVUKO2LjV4DTEA6YU+WqFEJqO1ZcZyigi8mL2fRhWloV'
    b'KOhC0owGXyNRFKHUoMazHf6WiY2XfWAuBalJ84CgNHt1brDxZP7XY02DuAsxOsNgFNPQ7DnUtdFlgT/2PYC+Pky+Ok1eH7REYtB3'
    b'Y4DHVXhAXAXUHfZ2nztlMn3J9o51DFHgOvFS+NREXMVYybZ0nFgaoSbc1VBjlDNzBEoRTyMgaqglBPgyaqpKcZoFmhiglfrQfwLi'
    b'0UIqELaes8tGtRfBCaDuKahfGBwEX4lofu8+mxyw40Njfnw/+WrcKPqlYlblXssPqSkXc76mJ2hZrov0LcPC1Y4gmZyNJftg0Fc7'
    b'rUAa8IC3PUA9kBzk+cgT0KVmQ9vjuDorZa6HJA6dbRSnqwvEpXZ3R0mLWJAqibWjopaOkEfAa5pki3u1o00O5k8Oki/GcLprRRxK'
    b'PcowkS0l8vSrsirxVQXiojzKhlVzdgpoLCmmWhEIvYrDeWkSKrCeqlcVhDSC+qi4NZNVGWmFUDhuV0pF4hUQ0WgIpdxOGb3KNHZc'
    b'CksgJHA/2xb4BAJTC062XSHHAs58iKpCmMaqldBlBiFRYXoQsjOFdqA4kgZ1CazJdHcZVsg3FhrTymifnc4Px+zom4VoAStx3VVx'
    b'/nLDgAjN/rXPHp0vRNvbWIgSVt2iVVZszFkqGqA2NajbyPvCtJ5R5otwysM/+vADY3b2HDIm2nALqiRPh+5Cr8drVHOTghKT03P2'
    b'7AE7GvMQnbw4BFeF/XUHQ1wZxR3hmYBFjl1A13tvkhcT46epfn4mMS46lMCm1ZTLtvJwZm1G1RU1kttQB8H/19eu598XHrOKIoHG'
    b'sIo3LpStvgi4In4JJRq88vyFv91urBvrxsY6/msY2HTC9xs4KfqIN5/QIfg8eYqKGTq7iqCnK1h8tSnvT7viM1erWAgwoPJ3l/ap'
    b'Z1ezzA8I25HrAiwUUOCtz4/YW8i1u9CTnEBnaLBHD+YP77DjsRywsaN3sEfWgvMDiEHfc11fgXx5UQKWIADMnj3n62JzVt7jxvEE'
    b'QbDOQ4yYqHi+h74oaxSgyJmdTa4Y0MvOprdgOxjdfQlctGVeaLOT3VwfASetE0lA4kFe6f3QsaFIbjd+B0r8FSgQ/l5XD/C/fFr/'
    b'E/97XT1wZeNTo7kKKd0nFTEA/i2iqUfRT7XHAfmwB5HqiwDcavarjbYJVltl+Cs7xPZSF1xf6IIby1ywEGu2VawRtmjwPhFjTV18'
    b'qY5ghVAqvMQMofyUkRKdrN3IoqjBDsbJs0MDWmQ2udXo3PjjB4p1VQfp/laKtzzMpru2iCu6fu3slbmhaq12BuAH0P3LGkbWYkIr'
    b'JAr8YBS0G7ZDXF9FFtVwpXWPKDrlns788F3yxZP5o8+SySmfsM/Oxuz2FEoMIzk7B5eq6C6rS7yKwphT0CuuHOWKuOd7vRHWmBWl'
    b'rmz1syxY3CzyH6+/DYjNA99O5dBRsqwelYxiv+dbo6iT7P1DP3CryZF1Cv2t5AYaf5cWGeFrlz0Xx4UTx1YMh4t5lcH/A+cGoXHV'
    b'Wz53A4y9MrjCjkHdDuEvYkeTY2zG6V2PTlIONwv+giykeNFPcmFdUpZ1kj+KLR/vdYJsxpgNEtHoc7VC6gh4wiKWnrcUC0aBHBZ+'
    b'xkscQxdPmYH6Y+TC0OJjxPXHUFjKwigfA5ZKOoI1bmL5NdmlyHqEm+zIJVixugXv5M6gjXAK7f/CcYAYF600CuCNz+RgNn0oy4b5'
    b'wUtQn6weCvO7QvssqHBHcckOCLSukXc86JyiQnxY3ujPzt4AZ0bKoGz0O7LkAPvQyx4+m5y9mia3IRlM9/nIkv1tl319iz0+lXMq'
    b'3Drdn/17H0Il1ELs6f5a/aCgwCIZBi6fWPDe0g+jUlCQcymdNRDleD6e5kZJAk3PcRePufJIBTZRfVVgc+zlmGREzSbBCJrZRuhg'
    b'S9oFb8insE4m3NrkUik4ZNB1bHnXVUg2xXcSwc50fu3z1jCK6y1GGbhFQruhmzxe7+KisHFni09PfWi0y3FcrwUgFgQEEMoyJrsg'
    b'4BhM24/FZUBpWqwGrhVVDpiwkDfHwOfqIuldXdBohmnvKOKPzCJy2i3rM4xQGeZsaqhiWHnAs8iyoSiMB0JmPFmnkRev7Gevd9nt'
    b'U5GqA93m1D0B+o9mXCHdosQt2FBlIu8I3LJzKFYvmQkJeshlYYhVNiq0opqp94JwmV6SrhIvc7dO5fhYWwamRLrE2qy5BpLIfvj0'
    b'vpEjI0JzeayvhCSvxc1sfm9GrrDZ2tsRN3eDnd+GQ75IlEvQ/Jh0C+SKtxuYO9VrSjgXDltyvpUPhnyoOfvuHUToVNVqnw5aGrha'
    b'A7Pro3FeNntMn2DbiaUItKQP7mtdq5hX65NjQcrzhZcuSQoZwJAEVdGtotxWcChQkQCyWxbxDi2tPwoK6VkE/+Tbl8nzY5lRKijm'
    b'YqMwhi4UUlF2u13eiJxIqVWkLz3T4NbKPJOjTPoiemkBASEhOBfuotkx9GtjSamYcsD+s0BQxOWVruITiFjH92pxPdQ6hCU6RQLq'
    b'JmBxzuLTCvSSVQIMTvTqgouKaQVnxrJK3FZLtnUC2qWr58sfQ4BM8QdXx+eQoLAAgpenL+cHh8nkBBpk4zdki/wB9+LXd0dpEZTi'
    b'QIw9H9wgVEmo/pcKvP+s+h2ESlVEnGcHujsPcuhNj5ce6jcVYf/an+l2QKHyoF68FuxU/C7FUEAV29M76t8jfoNbwdNzCJPJl0fG'
    b'D59+ya/qeUuIR+F35fyGHB+wTgffF7+2+y9QSwMEFAAAAAgAAAAhXF+HX7SZBAAAVgoAAAwAAABpbmZlcmVuY2UuanOlVktv20YQ'
    b'vvtXjHUISJuRXz1ZUYIekh6KpkYS9CIYBS2uLMYUKewuI6mOAMNQizR2AaOIErWQWwdIi7bwQUjUVAf3D4n0f+jsgxQpG0GAAo69'
    b'nJ3HNzPfzGZlCbY6vB748auTuDeE6HAcvRtHhxN48NkGxL0LKfzrj+iHSXzag/inSfT+AKLTi/h0HE2Oo1/Po9/PIX71HX7D9J9J'
    b'dHwQvR5CfPTm8uX3l/1hdPSmCEsrC0Yt9KvcDXwwdr1gx/ZM2F8AKISMAOPUrfJCaQEFqRp5YnuhzckjSojhBw5hFggRYcoSwCMc'
    b'mgFzpXoZVktSWgsoGKVSogRQDXzGQXhAJemoklhtl7SOWwMZo+gRf5fXoVwuw5oJlPCQ+tKospoqr6wA2/OITf34dADTt6P4rB8d'
    b'DqLzcfT8BUTve9PJ6LJ/BlH/GOJfvo3OfhOVq3mBzTfWZXFO/0VNURntMZPFFzavF2s0CH3HUOlWdPhtE26pBCpr23BHnda3YVOd'
    b'NjS+7oL4l63kLuFblDRtaotPo4HaXlIeVZwmXmNs1ZgiNv7rh3fvP/zyQVFc0KBKGAsoq0hLKfucdHQ4UblFITKB12nQAp+04C6l'
    b'ATUKCW0GEJ/14rcDwZTpu178bDAdHUjOPP87OnomClEwlTtdceGwdCWRmut5Cr4F1G59lWNDPpPrUs4A/pRSu1N0mfxrZHw9fTrz'
    b'nJBhEckg/BZFfC2c0etK1uufTEdDPTnT0Y9iLi77vfjnF5f9P+ey7aaIZkFZ0CCq81C+rRgvEfih58GNG7B4P2zsEIrg77m+y7Wu'
    b'aX4AUQYLln14hmOJP4B9gGhwIkgrSDx5bYgYJgKOX47j/gV8HGDyhNDOPOKyRvwhWNPxAQaNTuaKdS0vull2zGI37KahQlvw2BTh'
    b'9zMTnS9eOs5SXMptBxp6YjvILoszqzzO7YZFITSz7JRkyGgpP67fDDlDT0K/WA08DRFPFuxJgCn4Cgpxju8o3QZxXNtnlb1tMxtY'
    b'3smllUbPLcbZvaWDp+ZaXUmLlDhhlRgG6rUTKAyWoQ1LCVhSw+iW+tpx7cRT17w6iVgBB1f2/x5GpSdKSRzUvH7As6qM275jU8f9'
    b'JjUgjqoxpuXKtLIr1GjDTdWvBrH9iotLdEV9s6rtESHQ/sVrwqoBJbM1ofbdnus7ks+FhtcszPgsDNSGRiBZXEkD5EsktNABacsX'
    b'Sh9vgXLt2R1Ckz2jL5eXZyGSrKUeOshaVaR2yr9ENQg59ht1pVaxRdzdOtcs1B/zozIz5gG3PbRNrFLShA0LWiltwgYSp4XE0Q+U'
    b'YI0KJ2iDQ2GWMq41D7NdUVVYhjVZ12tqgc+bwrKp7Bp221i1lMzMeO9mzmkvVAmSi67+K3s798CuIRnw17ISknbTuKlTWkVeJPwH'
    b'4uF/Uvbn/CjU2GPCeL5QHAczU6jcvIo7K8cW04JVQcqcP82Iq6tvX4a3oGa73iaop8BQkG4nmHDRElYPPMfsppM7e9rv4cjoySnl'
    b'LrbUTKs1KE6lha5p8E6TBDVoYctwe8sxwMqRmusTp4BtUvaP6i7DXiktrNt/UEsDBBQAAAAIAAAAIVw2TjYg+wsAAKEpAAAIAAAA'
    b'bGluZS5jc3OlGtuOozj2faT+B7ajlio9IYPNJYRoRyvtZ6z6wYCpME0gC6Qujerf9xwbAzbkUjsPXR2Mfe53szrXVXpJ2rwq7SIv'
    b'efflN8uy7aK0efrMoxUNXNdzD2LlzM68jlZOTAhJ5VJe/oxWPMv8LJMLTZW10YoFsZ+EcuW5qtJoFaQ84L5ciRksZFnshekB0SVV'
    b'UdXRC6ufFMz14czSNC+f7bhq2+oUEXp++/Lbx5fftgixztMuzZtzwd4jfDjgH7vlJ1hpuQ3wLqeyiU55eWJvT86GbgM/q9dWv0Ad'
    b'//y22Ya4dnhm58g5xFWdAm/k/GY1VZGn1kANimHdv7drluaXRlBzqF54nRXVa3TM05SXPW1Ny555B4js1zxtjwiaJT+f6+pSphEe'
    b'ZwXQD//zsn3iRZGfG26x1groN8tzvm1WxAOR+xb+dBjxKZXLzg7E7lkh+bY+LMirx15d2vOlvYYe9cvqET1x/ZQ/A0qHMBoCjj0o'
    b'NrFC+m2Qf0Q9YFXJOiv42wH/2Glec2E0kRS2ElDBQf3XpDgVkX3kLN1shVWVvBgfj3nTVvW7WOg0xKzIn4FbUHMTJUA/rw9/XZo2'
    b'z95B4/BYtlFzZgm3Y96+cl4K1aKqZni7gTsXSKVgDZYDm1aGL1hHupmvud2J1c95CbJdVsQCmC4DAu0m/8WjpGCnM5ggWCDdkpfX'
    b'jQs/1wex4ZXnz8c2CnbOAQ8CreKZbCk9FLwFjm3kECm3t47v89MiOneCjuxAfxpw31mA5UlYKKaEnRHWIPu4qJKfB8mzcke/Bxr5'
    b'jmMR0PcfZOv22j5VZbX5d1WCBbBmg09CK8psV7HHKCcmDRoJoKn20gwU5KWQxjUjQDWHQJBSqlCnwpbQJEl3h4lAqCkQ6mhorbyT'
    b'voOS6zWAP/UQ4Dvfpq612iVhxsjU0v6TspbZyAAQ9c+vbX3hX39YGp4pgMDlhMeA5c1ujiyFuOJYjrUHXlaBz70s3u/n0POmuXAF'
    b'+x7CzjBXCMPrvwnS4CHLWLCb8RAiD1m2p4EXhj3CE0uOmG10I5NyJw7Ithc8u7TVYfC3LC+KqKxKfmjauvrJhb3/VcE7QcB0FaxY'
    b'LvYIWVlWQDIYttXyt7aT1uuB9bpovVbDysZueJ1nEsuKu3yf+T3ICGMxIbHCIAl1hdHlYEoye8iXFp5XcoUgyLu2BuBZVZ8i8Qtz'
    b'1FMA/m+TrY++L1ZzEU2HrdbW3TdWconzBOLZr5zXT1u6gTy22bobouktypunXlFH1oDunK8/NtoCMRfo1x9r6zaBNro1hCgw/QFb'
    b'UvPX7gq1tPkwTX9AbhmnDVS+lAUdMSXsJW/fRT6oeZOXXYVhon2PtiSciqtftrYkaBZ8TydAQNpcF9t1KUlyBiIGN4dQBOm8gWRz'
    b'Hl46ykZSBj5Q12DcnrULH4wMSxChUDmwMj8J642GXRaE3MaSOd3KyywvISoOmmJTmdErqvEG1Uy3UxMdvLWAiMbicAqyHJYZPaK2'
    b'zk8j61dV4PaIxHYNeMqLHAopa+t7AzOQZI435JWxokGBfR8hiZciJvHozC4NT/+Rn85V3bISKf3XT/6e1ezEAcWAsnO+jRo9LNml'
    b'54FJbkgAJdDaAikU/Gm7W3/Q8O7B3Q59h0wPhusPn9476IcCI+IdDu7XH3v/3sGd5+FBx9UPYiidWObiSV+eJPrJmdSk0XVt1U3s'
    b'u8qyhreRHdKFA2hUULpqNGyJ/+FPn73gY6rq5m7Jp5KBKNuGnI95BsWtsrRqGx6oRBsLapDyLl6sMkQtBe9BCdMS28ir2AKtb1Uc'
    b'vm/Wd+7h9QjYRDXEIcO91uw8pxFetE8RVFWtDdmzSNdRxDKgrVPl79evKm8SFMUkM0MTR31vIF7JEJMfSM7Ta2RM60uJORgLomAQ'
    b'9UTGq50fevtkoVISeDFx62i2yaWugfC+MlkxH1rJ/cfCDqPQ2IV8lzGFqD89LM6rjx1J91kWJiq9gLzqqrhvbKLXQWVE+GdWaRIs'
    b'NbFDsrCeV7ydOU8/U7uiVT1gQlPwVsML6L9kFRM4qorZ0sdqcL3VFmvgrkd+4lHK6p+a5cjmcEHZbuLFPjeVDbyga/Rm4gYTaaGc'
    b'UHqg0gaIOEPdBiJYYCvKquTS2C95k8cF7yDboAwjOjE0B1ru5NC/sfsw5A5Cyss0Txj0kY0+J1D9otQBh5JR6kQ5kIoxIwfeqNga'
    b'ZwvggrwTJpb/Qqb6kxBwNMbJ1uMnw8m9BSc3FYI1+c1mxXcMG7biC4S6slvQWe8XacKDjHxGg0pj6DvEVGmoSJIUYhFsNKtme7Ws'
    b'cYOB6IgDFdAJA52nGjvUcz1PhgXz0N+2FAOgGEhAkcLqd40EFvMYYksvUZBvAlWSHn7klrtgJZ8a8DTJWJYt8Tc5p2epPqxobRPV'
    b'FUPmPMpCCruhpP2xKOosS3wWKD49Sn2yN/iUWx4CvcBrlnEnSZZ4HSBAnc7bH/2URU6UsA28YjYgEclGT17o7qFX00KYExOXZAYb'
    b'NHR3HlOmmfKMXQpV1Y4jqT9R6rO5lFjtDDe9HsJhLYdC1C4vJ2gwk6hl8aVgNT6rrgV4BvTdMFORUyIMPhtv67+8bnZYn0GEd7x7'
    b'IX4+3Nn5EIv6nI+ShKw48XK7rc4ikymth2RPmDJkOVGUuoHfSXXiWIHnxdhUAeFCQrhqxTemDIuwzqxp5rBwdQ4LR8nruY4Gy2n4'
    b'f3902N7bIqxHNUag66VVXkLWSbRh1yPTZIKjZDGYmCb0GBod9EmR0jHVYerrhb4XVZZrRFZnKFbRi+/VqiOxVnNiRdEJKiVxEfnD'
    b'JvqU9v5kNPhU2TFFD/5XPpu6EaWEOeZEs9qQbQAGTNGAzUzhz6GPgeS55lCRlBAKbifERxQsoUKzmByHhnsBUz9xSEAvSyduGuQV'
    b'ZKpb/QQ2deSWL13BdoaaBuwLDkstXUMx7pshEUYwBNsLZuxH3AO8woJ/yuSxIAabH2xcBJk7tyt3mrax7Hb7gf2ExD/T/OV6OT84'
    b'50JBjzX8bpIrB3C/I8hH7jWGSCp3EROYdFihiuTISohbTe/Dj/ufAhXrYOI+ZVBH9CH/bwuwfLnwcPY6VSnE4rzMqm5+VaRLG1UH'
    b'4fB6Zy8tZWR8hG2NWVc5f+AYpeiHeUSIWa+KFqPekIdZ2nSmDQ+Gh2GbGr317FaNyls1J8Pbu/5WLV5/9opx7DuUsh/xwpqfOWuf'
    b'vI2WrdaabP0ZZOE84ygF2fzMhd4UTJTltZpPdJpfOBpI52PBHe5cORnoRnuQ11D0M9dQhs9Ni80RU1vDiet3FCDgfgZEHWecjYjB'
    b'VG9Cfm9B5s1FtNr5acgz/UIBMuWtOwxNzmV7lFJ+qtJ0bY3kKgRxvFddhXghtqhAOOxymRf4oU7GNpzPsKnl9lRoF7TKU7DgIdK1'
    b'PyabPmGygWmy4vZWd7VFj3nUo8Krd/aKWLvPlHZdvaoiZRfq7W/CiuRJ4pltXlu/W5NLjB4s/gSe23fDkIagEhizOvF9RWJOAW4G'
    b'LSRkcGAMHXIY+sC9PUqZXpGy+N5j/TGi0Jx7MmeDYoS3YOdUzNr8/X5oH+Q51R08dJ4n+3QXTrBO0qdaMNqva0H9E+2XgNtnU6gp'
    b'LdTKA9EEp94nnubsaQwGIQaDdTd8qXLv45TJlylkhx3fdudlvdz7DzqmA0dAqW5gzc8ZxDwSKbccrcMeN5DeNMSfyaC1G0fC+ovb'
    b'g+fhlMBp0ZG6a6kF09qS0EDmKLT+9CNyI4aMtOzyUNn5iapWPtsiJnlG+QKCqlvF99iWzhq0j0mjr72TuCGORHS8655258Eo10nP'
    b'OmsABzDuoIW+fp9upVN0kg/ICZl5vzLEp6k5zUttEcumb6fFrqpZjd09cZOqccZKT8VOpk8tpdzMIq6RRRQuddiM5NT6bt2I5nid'
    b'ZlgGbBiwUWmEPQ5ZOw6u5g1VgLRCp/eroZy7yQg10yESJsyPLDuZURB8ovaKJ6GUTl3YmDAbCWlqH8icNiT250HECNiShv5bo8kr'
    b'ZyRg6ZuNftde7BoDybnmGa8b0EF6SXgKtiWSnHxcd7NvpL7PP+z6roLaeD+NBdt4kTz98EB/c+V6Xbv1vn1/GwQhTkowdhu3sP8D'
    b'UEsDBBQAAAAIAAAAIVw+o9K1+gMAAG4JAAAMAAAAcGFpci1tYXAuY3NzfVXbjoM2EH3fr0CKIiXtOuK6EKNKlfoZVR8MHoi7gJFt'
    b'kmxR/r1jLgkhaR9CsBmP53LOmUPLhCINmItU305PSAWFIaL5ppssO7KiSAlRojxNe3EMMe7lspKKboAXIa4ugpsT9Vx3mwotK2aE'
    b'bOj4BrePw3DDCRgXTamdngvdVuyHlkrw1D6Igbq1tgTddnWjaeBtnSDBn7dNa6ZK0VDXcZ1je00NXA1hlSgbmkNjQKWFbAzR4h+g'
    b'XoAGw/ICNmT6FblpBQatiG5ZjvfTg+tFUL9EhZ8bWgilDclPouJOP6Z4Zmr3qMn+9u5Yxd6fupdtP1+XAZq0UouhQgpsqc6QnsZo'
    b'c1blOy9pr86vzuhhOKTkRe9/CaL2uk9r0ZDJ2nddzLZm13kjsCapPIMqKnmhJ8E5NGnG8u9Sya7hVGHQrCKl/cfS7aCqRKvBYcaJ'
    b'3K39fW68CN0cA/fTKNZgdgoNnSjZ7tNMKo51NLKlHoaI3RXc2XiZfwzYMj99Lhc5sgwNOwOpaDQY6i6xMsVt32cHwEtw+kJUFW1k'
    b'A6k2Sn4DmQ4dgigd4hp9S9tS8+McfP25NLQbU6MGtIxORwu6YWHiA5++i5qVsDIII54U/txpYZx+uoge4nm7FlrPJwhn+sSUQkgH'
    b'h8gJ07t5EC7zmt7q9sS00A+v3nOW/iG4PZu+pIL1QUhTrmRL8GouLztLD0S/s0nCL4/n+7cultn+n4/Az2Ke3FErO5PLGj7HVask'
    b'73LzrsdDbwqpajq8WUrviIWVfcwIWqIngDD/imZoWVx2mn7NJEYOCIb/TVeDEjk1LOsqpuxar2Jz+gXON27m+b6bzkJTVHBNB8kg'
    b'AqVGz8Lxd6eNKH5QdXDZmHm7ZC2NMYaWcUtyG4/jeXNQD6GpRAMz9yw01yEJpx87amk52dnX52yxMkuO5p2ylPvDyghaXqfeDPJn'
    b'lWH5fb5wQMa9EFarqBcdom36VsLm+ycJj45hGB+f6DC5Gj0l4drTQ9ZWrvw4ymN3VYaD0ANb4C6OmyzICj4z6dUM6/aClOeyPMq1'
    b'UKlltax2zHHc8TqkY8s9NzayjU2mxlLRnBBlZtll/6XL/vN4cd0UI9OYVCvFAJ4lDD3PY34+z0ru8hwgvaCiwDCNAMO8KNauAv3T'
    b'oh4XYIvxm1Ed/PXMPHqyGr/aK2TeaXIWWmTVig1e4WdhuOoVixkAn2IbYlqjzULe2cR+nHEeJLeP32vA8bGzA2eCdYIDaN8/T8T+'
    b'uXy3FUsXXy2jLNXCBdWilxNi4lD44FB4N3pI0aKjx2emendrHE79Yn568YKX4+j1/2P0oo/97V4BbE0BShMFeDlwUstpmtvlXA8r'
    b'sv1iVg2IvH38C1BLAwQUAAAACAAAACFc8Srr3SYFAAAkDgAACwAAAHBhaXItbWFwLmpznVfNbttGEL7nKRaLFiBripLtunFtKEYS'
    b'OL0kRhD3YggCvCZX5MIUl+CuJAuGgF4KpCly6TlFewjQopf2ULQ+93Fq+x06s1yKFCXLRn0wqZ1vfjjzzeyu47ik+4RcPiKEjhQn'
    b'Suci0HQffgcyVZqocXR0TLqExlpne+32ZDLxJ9u+zKP2VqfTaYMc0AAfjNJAC5mSnKchz51YKu2RLJfhKNDKI4onPNA8nK+9ZGc8'
    b'8YhMj43ENUGUbqOcZTG4DWUwGvJU+0HOmeaHCcdfDg3FmLr7RsFA/SBhSh2xIcdYMybyVsr1RObntI5SeppwX3H9OpcZz/XUoa2W'
    b'QedyomgVr5/wNNKxdVHEFHMWijRSDwurRK+IrBTZ0AYyJ07hIsGcEDkgPXr77fubdx9v312R699+vX5/BcHRm+8/3vz8gVz/9fb6'
    b'p+8IvN7+8Nas//jn9e9XN798U2L7ZTbL2LXQCV8TuMpYWkZOCrSv+YV+LlMNANA0oZWA+cexLINyO0bBqs9qKTvj4cOyBcAViYJV'
    b'Wq9AELNc32nw6NgxbIWEICvL2qEOlvypBm6fjTR36FjwyTN5ganrkA7ZBCKbf+t0spwrno/5U5UBW98w4DrqpzLl69RYLlgrFmHI'
    b'U4TrfFTBzTcJ6JaLr+UJfJbAVnQE2SD+jkvaTTKSz0yQdWUlQo6asdCoi48DsvW4Q/bI4+0FZMZ0jMxN+YS8YpljY5h3LYPHGHLp'
    b'iLDiTo2ZvXM+9UgiUq76SFBjr0KSQuSDxiELYgfFGBE+i8K+FEr7WkZRgsnE6vJhFjMlsO3AOOl2IQOhOyfhrMameZgQTArpd6Bd'
    b'PSI8k4Am1xM+QJKgyBil6MFkiDyTMuEsRfUeyvtzb4XqBRId1Q/I5s4OZHH38x1woqGuJ9bkiQOmXI9MsWC2do5o2Ck+/36eIq5q'
    b'O5OsRfqEEPrpK/LJ5cUM/hWBzMhzeLdhbm9isb/4slOTe3XxLop3t1A8BckOUB3fTtd5NQVDz0WdwohXFova4WwwAgrmiyUxZBEv'
    b'1tBZwUU78ISucEMBttf7H0OJJTgeDODFdllLBQw4FrVgi5LnvMpa0XV2EKGxuSTnepSnxkF9NM3bqiSrZZNbElZhOLjoC9iuek3O'
    b'AZ+g/kurMMv6bm2c2YhMeO7SpDfsNIMeEw3K/ZVth1lEFM4NjwxYoni/3nXWmGZ69MB9Cf8K/MLALUotRzqQQ6x2vXsWq24xzcKX'
    b'y7XaG4hQpuIwyWenSxEU+7GW2UJztTc7G/RTut/4ylDePfsdKrAoxf553zaHxRul64whx9KonjJjubElTqD/gSRvvtp+kcDTZsCc'
    b'a1TP5kBnJguDlPbr3wPuG8YqVopEw/kpRzbO55WdVqYimCK7JWzQf//4QJfSaqkHCbMpsV/s7teZWYBXztvVLSLmZ8XapJNibSah'
    b'obWsHS0M3tfTzOzyVrooXD4H2HAauDp5apO4wR6LXd6UcUNHWnrkGARpZBvepLg8rLqNuW6SqbrrCn+vX2ODLh6DrW93g5J//ibV'
    b'0Y9uFB57KFcHyKY9w6UCWJ37FoDjGrCZeDyodYv36K7YmjqreLoQ9iKeheHhGMC44/MUqEyHEu4WsMJz6jlu98n8sGH1H2YAOmHM'
    b'GwaWC3WXiQEQVP1P92fJqBn5wx0HiQjOC+3yrrPkuNaVxkx5lLbPZa/1S41VLM/kHlorLyFwCfNzniUs4M9jkYRwOXOMlgFgs1dc'
    b'fg2tBkfD7mVxg5vtP5q5eE78D1BLAwQUAAAACAAAACFcWH0rC1cLAABuLAAAEAAAAHByZXNlbnRhdGlvbi5jc3OtWtmO2zoSfb/A'
    b'/QfNbQRoA5aj1YsMNAaYz7jIAy3RtibahqLanTHy71NcJHHz0skAWbyQxWLVqVOL/HIcqqrPCcaNT9vTqcLetSj7rkI/srKpygb7'
    b'xwp/7FFVnhq/pLjusxw3FJP9v4eelscfft7C24aOH59Ql627j/3lDKv9vkM5zpr2QlC3r8vGP+PydKZZHHQfP//848U6PssO+NgS'
    b'UGOU+9df+0tZ0HMWxiBW7g8jeH1A+fcTaYemyJimiPgngooSNr3mAyHw/7/aqiVL9c3Cq/CRerTtvqbdhxeu4N/lr+zmO71P7iZM'
    b'+V8/fN7+S6dz3Q8tpW39G5eXAn7j/r+jgiZh0kGBgk9whxEFzMlXALN/1rgo0WuNPnwBpU0C+FtcVz1gtGwaTK5dC6/LtskIrhAt'
    b'3/FPG5vzInTo22qgeA++yHZwPlcrC/ZHAK3fl//FWRjCxwriIxYUHSqKsjllgF5vAxHAQ6CkfodOmMyRx0PuRnw5IpGFXJiw4xA5'
    b'lU0WeIHHTsuZybKXIi5yjFXVYhl808mHAezZeFemr7BQvHaof2hJgUkGN/Pg/mXhvcRJsk4PaiS+hGF4iHZyrc9cOvRZMqtzWGN0'
    b'TPacW8ZoVpVLTeWAQzTVwmgL0ij+oD43xmgGLuMdkRLB/81QY1LmGUWHoQJswfsexP5dIIr8HnTHfluX9Nts9KZt8D/KumsJBQGw'
    b'dkVOsQ9qeDNMlvNnR4JqYCmhEij3Gm7WAKpljqr8NQyCL57v5RWqu9eIfZysovfLcgNWXCwWbuHijtIkYmsMN12mq+T9vEwBZvrG'
    b'C1gYPP7du87WE9uYDZchbLsso5Btc2wq69OofbSZiZW91k6R91RUC7Tv30t8gW8Qw7V3HQEu9EiYGqA7Y+sFgJJFqo1fVdw5tG8T'
    b'AVyX8WoDghgqFxPMNT3qFlwK3u5nJeDqP10LVLTfis6dYQYWhaStQLo43RcUlDHTsfhLZEQ79/S4wjldOr5xqbKdVfEPVZt/Zwqp'
    b'go9tSxlcRn3XjEjhL8uPOgHpQMshr/o9aFLyI8U9GINtlMsLm285gFLmO2Zyj/2r+SlyoA7ELCMO1ig1waofvpIvOHDeivI9O5ak'
    b'p35+LqvC4EEVMAcEpgTiEJQXsPvCEp9VFxn7Rz9SOcPr1PvqyOkwgYqjRk2O/QJTVFaacXbSw/KSAbfMhoVWYl6yxhQ4RwoB9mow'
    b'iCLtxZcIURe/AAaOQ88UpCVldZcOrDvL0QGW00JwWTvQvK3xtwkOEjOxsV/qxm4KhKjdMFEAJ987fCeOvUpeZ4Udgwsc40VanKmr'
    b'Kbc9PXvXkenNGBGrc1xVDvqTkR+zyGfGNsIiNK8IEV5BvdpegLYm++vA3kn3AUY5KUmvxhy6jKL5QWYom6Jz1Jn+ik3erCA2Ctzz'
    b'9JVl6MhDVrF6ZG+AAqibbSVVS7huzAbR2gorpguvln2/JYdxi+D/nYjfXWBsMi8DCOoGqlHQ7hEF8ev9qA9tdbU9lqwY6bPctZCl'
    b'u/tLPQoJ1GgiYCH0QafriZSFD2EPVACdBFQPQ930LNVCHfcaLMMjlIPyXbiLmJGiLwseqiZ5lw1csFf4l5KBnsGLpFhaGtgft8UA'
    b'Hx8gkHutBKgRzc/gf1jvRJkwv+Uy8FeOeurN5WRPoeTMuepmfKhKAetKALFlXvDTdaGJ6XhoBt7WQHIP+lUQn2wDKwJ0/605cnjO'
    b'Di2wCTO+WeT9Cb7WY1+oIrJjS/pR8YQrvtNZxVjrVeiAqyun/6IkQqMMXOQqMO6IEQl4eWeFePW5DP3CK0y4kRvDojF5TZYamBdK'
    b'mtlwADE+sgEkZPus3u68c6wQv2CiaOoElFyiFgaJblkhDkw32l/WnqDCah0BFLa8ehM+FHSvV++rKHLK8zhgDDqL+M12DGEWByhb'
    b'uXuXzq8kXykXim5cyOtrVFXqShOCJYL/G2Y98JUMP9e3V1d5FKfjLTztcluWRiIreiZhnigQejUbpObB+B1uASXJjTptfK/XCBBu'
    b'08a/2w4336bYZEjcu+EI4INGPEiP0/TGC01AO0TrBMhFC4nQz/F34IEs/Bo763W3wGNZ0RHamsRoEiLjG6LymOGmeCzT4G9drF6v'
    b's+3duaXt0vUhZ0urRtnxglBUyoHoTj70FSGvGaOI1xwWqXL5jEnNM4eyMEoMHSN8EcH9UNEJnWwcEtzxMhrgGvDCGAbsHfWpKr8H'
    b'mlGjSIsSYXUB6fs5e8PsEAdfprQteM+ZsjtUEv+AC4M9Ui6CVxABry8Uf4SxZqAXgc4adVezuFWSsQI4mQsmY8Z2S/ciwcSrFKBA'
    b'k3r1xqICmFJ0Eu7Vu7XYyN+wtEbQ/YBIgy7n6m8TzAUVGzA4z5qSaMBjeK/0wpBTY+3ysGdsRK/j2FZFkkkC6gY7cTINOoyLBwmT'
    b'm3VrCyYMMA00tmr7zlXwElNrmQHGhTtpUUukFhzc+/E8JYt4rFjDhjWvUVmDkAb66ITffmAFhdE82TbiqzwNSaa3eQ1eNsf2qurj'
    b'WQgigJ3JqalYo3sptJx6Rg20Pr2ppraIEpRPYGNJTCWuyMyTsOFc9lAP/RBg1vSJTNlQjrVKTczqufVNgdC6iPUsX4wKrMV6a3AL'
    b'XComty728R7QD8vOkLSVvkEQkJ54a1Q29wWF24DXRltd0oq9/3ln3PznH57nmPtpAE31sWus+c0xkp4hqMpmd2jQu4fuRaGxRx3k'
    b'3USuxhc6m0zMYJZu0xer/wwlhkQsaNaqylRl7G5Q7TFUApfd1P1KOzIqbeM06fV58MSLeh0WqOkvduQ7lkADplfHSaofd7dMM05+'
    b'okxSuz3joKe6EMs2RiXNp/DFI2Gw1TDqcx2b2K81bXwFJDNC7WmmesA4MDEy5nYqEaLtVmdwOS2RwxJOJabSz48pFYQ/bIyFV40Y'
    b'dQ0L7epe3QKkyayfnVH/OmV865HGYnl7h8ic9panvfqkCo8PVB+72GfYdRM3ydbMNO6iKeEF944PolMriTP91TgWVAh/HrQSWSb7'
    b'tvGR3MwX8oPe7mZl9Gh2c3js5j6lE7yx91bWE75zihXesRtScc+FSmamn/7/SLCOGNPnnLk2POl7qCm81/k54C51ZFWlofeu9jxF'
    b'Ps+w+X+0hNHoTx39WYz71Ud6fFq8vSvN+Zhkx2fNacoZyrl9tL21dS3G1JM6xhwmjW6r0g81YP6HQ2g8XZE1dnduI1GiTbGFDDY1'
    b'FDMdOfbQqyCpYKq4sSXsST/iOaCCT/ocddh0plUFSOByuv1sJPyOYGVo++w8xTqTM4rI3ApB649PjWdU7nJRLQ/10lsTdg4VV0d2'
    b'+tRSncmH9x+qWA01d/gNBrth69Gin3Wjwg6CBtJUIQcFbFPNfb+eeQCaG5fSZrDPYEIWW7E58hXf8weEkazjnzmSjX21idtXP7TC'
    b'TtgniSxD6NnNHEPeXvkmScR41LgeEWD5Zh3ovlGJ2/ZYYCt6acl3/huyp4w89mcs6S8jx6BJ28XmgRmfiE1jsfFJPh+dqDWpKEeN'
    b'SYLuLDX4lq4bvPGHuAV/5KM8jJp/6aJ79Lb06zxd3d989KJW0c6Sm0POdPcNbecTI/1E/fH7XnaF6sT3sfA3pTE4oL7s+XTL+v0T'
    b'3+kfML1A+zu5QvxI0cbtrbNk8zlNk40O46GAcbplPH3QzjYcyswWT6YxLKbEXnhTzjiZnAMrMuYC2o+llHUBP0//gZV1znTVtxUT'
    b'wjnemL4r8/zkDkHcbI+f4hGb/57vxuxWS8n2jh94PHq4vAojY7qTssGRS7/xpw5qaWUM5Vy/idC0l15df3m0qWGPedmW13ghd8Wh'
    b'vUv8oML4NaIRMyZuV/lA3rGPCEbGbxCSaHwqvJH13bN9LPvFqJztw5//AVBLAwQUAAAACAAAACFcWjw2QiQMAACFIQAADwAAAHBy'
    b'ZXNlbnRhdGlvbi5qc51aW2/cxhV+L9D/MGIAgYx2aQlGm3g3lOAENhq0bgI7QNEKehgtZ3dZccktZyhpoxXgtkphOA7gBnbqBFLg'
    b'NG6bFn1wYzdQgfyaPmqp/9Bz5kIO9yIZfYhFzpw5c+7nO9y4rkeCdXLwwx8Q4uScES6yqCOcNi500oQLEqadAP7LBywRvnm4ETP8'
    b'0yDbuRBpUhH0mNl7e/Ru6DrdPI55J2MsaYq014uZ4zWQscjSmC8+BhRhJCIQwPGkLFGXuEvqMjIekyXDwiMZE3mWWALTXKQDKqJO'
    b'AP92+rdYGFHXcQdR0tyLQtFvXVtdHe57hCYhkat9FvX6ovUjaznNIpCFogStGFZ4hw6Zp2XRdon4MKajm6Bg/SK90RykIWtV+pvT'
    b'MROkS+N4m3Z2AnjgrEF4p8/CPGahWYiSkO0Hqw0yzNhulOb8fdpjgeOA7fIsA9GCza0GGdBsB85sblliJXBrwFnMOiLNgvXSwr/J'
    b'WTa6o9ddQ2ArNIQrssolIDQVTHvFdcJoFxRQRH4UBk43Ek355rTVYj8KQ5YEIsuZXuFMXBcQUOA35jrgLuY0nF6W5kNgNY+EZhFt'
    b'xnSbxUB4/vmjyd9fksnH3xTHR5Ovjsnkxcuz0+c1J6B5FoqswgUCLmH74nIqEYmYLSTjQ5roq/FSX4yGLEDG6smwaatNWH8HIhQd'
    b'5fz3Dw+dtqKsL3+qqS+wQXHysnh6RJQp4HrJ5gL6ycfPipMHFb3Uae6BaBedMUzjSDCjl/QIHQ5ZEroomTKJNJ/XXpirQ5Z102xA'
    b'kw6TAeF4/jaDFeZKhra7+pTfLBMicL1g/e0UooImbsm9Shh9CaZ7ubvHtncicXMuTZWPvsxHxvFqvLybJx1MZULhzy57nyYM6p4s'
    b'ekTXD7IgUZzX9tJsB5zfYWSd+KgRKJmwVpIKd1OF/JZJ7cPaZRkDu9+CFOXVZSpjfbDODdrpuywO1lnsZ2yQ7jLLRSEVtMnjKGTN'
    b'dBAJx/Pa9Vyv34RS3WGCuyhZeZcyOXgr4ME67kzXAA8rSDLC7etZRkd+N0sH7izl9TgGYqWiYQuqBa6Muobv+1h0OHjTPVBL8r0l'
    b'//W7USxY5mpHe4eGD9+LwEnquigspYYLKPSh2ahqmf3SZZsghOtM/vHN5JNTcv7gYfH0MTk/eTj565HT6OHWa1iC42Y3TvfAhA2L'
    b'fPLiiBRH/5rc/4sm9XkHIrbJmbQoUG+1p+TJoLx3hJalktYYJEqGueCBYqZeHK+9QObisz9OvrtHiif3itOvjASYMnAXehttiq5B'
    b'uTAKsqaumrA6lFGDbCBypoK1fxVIrCqz4pDiy48mT0FLJVKDxbZqh3UdaULjEY/4HCWx/yqbImkTmhIEfgdzPYVy4dmk07o+PT7/'
    b'9B4a/Ozbu8V3UMb/c3T274dGa5mqze2UZmHpo+Lj4/M/PSHqJBSzx8XJaWklGU7GHnpxmKVhDs7ZztI9Dh3J1tHS0vgKRTaeos0u'
    b'NNso6ZGQCRrFfBN3t2q+Q+WVmlozK11wfTZdJGNjJCgcmzKjI53UwL1hORH34BGO3MFd6aNFkbMofIE19iFe2vD88fHZi6Pi87vk'
    b'7PlxcfTUIowjqCmS0naasvzX3xdfPIJOe7e49wQPF0+eFc+/MflUBkiFz0CjVJSOQHNSNAJ3LoizOEouSeqz53eL3/+WFL/7p4yY'
    b'k+8hAs5efI8hUXz20ugSJ00uZMcxSn/0SXH/2fn9U1KrChZ9mgvIgyrSVIhBFgIZXgAAY/LViXUAUEDIS/1goR9x0G8EqJGGc9Zr'
    b'eoesS/NYtIxuZudwbg2PEgAcsiA20Bu8quQa8+Gi5qAA4i0q+pBB++5qQz1GiSt3UDvuxyzpiX5zbbp299M9gC57BHqGi4Sb8syW'
    b'LuMNAui0tu93YwqdbCgbOvaSHtO0hjGcqDW1g6jrLuE9PrR8FwP6AAK9jkOmm1zDcUyb84c5R0Ze+/CwLrvsL4EttFyBQkecFaX7'
    b'ypoHr1fg3TKCMVvXVZDIKpJLQSB5eGRmS23osxKrAcqg2wjUlQOCYFVhspn1mgMMBxsnS6RfbkAT7MSU859BFPk0BFilLINHwgpe'
    b'1EIGEPhtHFHcqZYPbcSCu9tpOELM9naayzr3ToyjzW2gceum7aapsAeAqd4C5Y4OsJYpOqj8r8JUzVZVoKJsvlpsKEYgICDnQVPu'
    b'iHTYKAUAiJfGUCt6GuXphZ/I0+t7YGmIryhJWKaWyAZ5tbOkRVaNmDo13Vl2zaseRFEp+VpDiT0P6sHk/KsUmsEujfMKgNVdwMUI'
    b'gutDIAsk2XrgX7t2DWR2HJDnDqRF0tMM5twAvr4jEW/l7Kmhse5LnEpraNuFvGb7wzjqRCLA7fHYTKG1kyxRcVxO0QZMj8fmeLtU'
    b'z4pZNd3DlNe7Ch0VslkzMnZW89G8UQTyinMI8oa2gblmqmrp3i7n7TlYnywvk6ULpoja9oIxonYfTPxo+cCIA55yjcXQa2Y8/duX'
    b'xXfPyPljGNSO0ZOWnEh2c20NZ9fizx9Nvn6A+9BzjopvX+rjet2b3nCqgqUtV69YWjqPzO6avTLAqzFkzqRefU9oT0XtdP6Xs49f'
    b'K00bVhCoQWZe7SJljqzV3YoMA3suqxRf0iE0Hi/Jwcb60lN+69GA5D1EdHNmnFcAeIrRDhsFehRZmTMCzeLeDQl8N5xqqQX9a8W1'
    b'JdoooZ0hGo8dx9LQ/roDTgUh7DlIF3NU+l3ZVbSA0F2moLqMbvtmXLCZQ/WhmeC/iETfnTrrVRBsg1w6B84zKEAeH5ekkLL9G0ta'
    b'4NZYAIS3BbNub5GyUZL6dy+wS7mh+qtllfVgFQS3FoDR5Q5UQaBxOYDCTjpgTTVbQGgAwzVsEjZckw6rWu5b/ptvvjHjLez6QX0c'
    b'ryTvuhYoWF/zpjCfhHz1G/FbIR1C/YGCbGwDMMuV60KwwVAAANFPb71pnlZWZsMIpQ4q8W2p5J5qR9424N2dctPcXTZB/40fK6QJ'
    b'MzXIofdflxxeX1tdXfWuyH9LDibrNWXtXr32VgBcaxdX9tZdWTXvX3q11w9SgL2r85ql6YxVr5Rw1PRL76BqnbIGZgxihYvrSTSQ'
    b'n3xvItJxy5YLKHTOHYIN3ZDFgtYu0eVUO7lesi7B7CuSW6POQYJ3q/lX2ko4Ckjxxi5QY/VlgFxcpwPNasdp4Lc1KaJkICHq5bRm'
    b'ULhyhXzQZxg53ZyjsmCWLNqHloiPO4wIGHZkkhEBHREwQ5r3+kSkBC0ZZYxQyAScESXk9TXPnzI2hKOMyG8t5a8AcglBAMjGMvLr'
    b'HMIVwiYk0pOoNqFd3BkwynOECIT2aJRItjiGQG5Pfy0i099zLtb+QLlmrX3YwIBQVtCddeFBykdJR56uyoPGBxAS9U/87Sok2zom'
    b'DuuoS0NvX8dihU3GY1xWiOX29GYduu1HFu7HtykuNvi5UdvWfEQ2qgoH6LMYT83wmwFTHqF7NFJS+R2wRsmtKgIMTCPTZt7H2/rn'
    b'J1eaqGSKLyVX+2uJZFkaX6Z3+RXCum+hYrVrIWgBv5GKiMA4mCY9jrGOYavBXptEgpN0L0EcoXtRSZNgYMZE166KuUFu8mcHZ3L6'
    b'AD9zfPG8eHqX2EiwOLkrhZg8eTi5/4jc4J0KT54/flIcnRZfPPKdSktdQyFbwY5WIEpbHNZnB1NQ1J/SKrMxD3qB9AnAelxXA758'
    b'9BE5ASC5IX8ic5aXyxy4IAUOL79Q/1pY3mcHusIdgbofgA0MohWmUpsmijb8CzHg8nJ9isGaBKWFV3OMZwXEfGi8CBaZO8oPIylE'
    b'Q6ZMJx8B8SlST75KQKltdTgFBKb9ZZWpC2xYxW2nTxPAeg3Dx/o5Z/aYSuiLDuO9Op5nj0Mljz6skS8khQm1P597NX7Oqb+zyljl'
    b'41Xoq1+kyl93Fv8WXZJo5I5fxm5LHd/bhtzfhSvqXeDSkEJ0/n9/5VhZw+M/zwfbcPGiTwzj8Zq3jrBqNtP9VEntlnpVat3K1W/e'
    b'pWIZdPEs5LZ2esnngJj1S7Cu/upchLiWc+by8pKaN0sT1Mgg+WrvMDDAyXn/x8AradE44Pm2gHMtzI1Gpx/FITpAvVLz0YFPvd+U'
    b'mL+16aih2Gk4mIbO1uElUR6nNJybT11QFsoOfjce+ZDXiVsR1dQ49Fz1A+X/AFBLAwQUAAAACAAAACFcAOJRnNsgAAAAVwAADQAA'
    b'AHByb2R1Y3Rpb24uanONfG2THEVy8PeLuP9QNHHeGU3vbL/Nm3ZnFYDhTnHoIBDxhO2NCaKnu2anTz3TQ3fPagesCPkQhM5AcJzR'
    b'Ie6RZBHmfGDzYQ0C5DD+Yv+T+7gz+x+cmVXdXd0zK7g4NN1VlVlZWfle1btzga1+8+Xq23v0c//R2T88Yqt3760+Pmni79nHd9nq'
    b'4b2z399e3b/Lzj68B21sdfve6ta95Z/fwxHL39xd/uuXq7ufrT7+HVv++cHq2xO2uvXw7K37Z3fuLd/9rMku7Pz0J7VanfX32Zs/'
    b'/Qlj2jzhLEnjwEu13Z/+BJu8aJqkbDZ2E56wPjvQTh/fPrt7hy3f/fezB3c1nWmrb79YPbyFT8u3fnt68g/U9t3nQDg9ffL49NHN'
    b'069uwiK0wW6B0p/HbhpEU0TaMgydtVvZPy38p9sy1OHJjHP/pRlCEB2mziwYqTOzNCx0p5LO1R8+BN4QWd/eXv7zb0uTj7ibzmP+'
    b'S74Qg59145iHr73KJzMeU9drJoJecY9fuzz9Nfdw3tdejnmSQN96z1WkDpufW3ghf+3VYMI3zfeiO+ShmHF5crL8Z9jQu58vPyDm'
    b'rb65t3zvZr7ld+4sH/5pQ/s772fjVaE4PblVmm8S+Tz8lTshXrzJ/PQi006/Olk9vINC8eUjQBCPoG354N7y/c/OPvhy+fD26h8/'
    b'O/vHx9AzCWfQdeXFlzV2o7QDYZAWOGN36kcTxPHu5yh2D26BHAJ0skhSPoGt9XDOr2+dvfMNtqa426OA+9C6evzN2ScflbEHk1mB'
    b'e8LdKYw7++C3p989PD35PRLF/YAaV599uLrziWhMY87XVxYGU+7GOBSE/e6dsz++d/rdTTEbzrezw152YzcMechmcSS3kF3jfJYw'
    b'fsTjBZtPg5TB+lg65jCJe8QB5yFwNfTxF0ZjRwL0Mj92r2PbDCWvifhH86nAiF1XXG8M5ICOkYLl+iTmhcXWjvWF/gap4EHbaRw3'
    b'FheabUO3es728YWm5XSwwTG237jQ7Jlii3MkUTBNkWFeFMV+gijEU3PizmozfJfz1JrN5qxOzdP+/rSZRi8Ex9yvmfV689eApabp'
    b'Wv7ItHppmpHriW0RjYwNwRZcPNCeNg3Ltm0AfdoYmi2LnswutDn4ZPdaRtvRBnoGdhREIU8R0G7ZptPFQZZpcrtNww2rbY/wqWd0'
    b'zWFPAQR54iHBmY7d6tA0ntWzh4ShbTsOTdjhPcf1FLiUuwRmWTCCBpuONRTTwbQ9xyIwZ+h5rgLmu/E1Wl4blmLSYMN0LaLXtLI2'
    b'x2w57RKVweFUzOcYHbfjEnG202sJvoxa3bZB8/W4zQFQwN2QrM6FZhaFi5rYRp2NgjAk3YmucZ1dD/x03DfrxU7EHKzKlG3tIdQh'
    b'QaNI9LWthniSmOqNLY2QYQ/+4rtAiy3iqWjbFjNBDz1Ax87+liT0RoXe60HMM3q9KIxiXZKp82PQnL6mnUcvqumPIHgaTblKLE3y'
    b'JFrZVoOmbmydT/UwOhaKp1/XfX2sg73iceCGCq1C+A/SaKYngc91PvV17h/yAagCqcRBBjTQ2d/0jxvX9b/tLxq+/nf9Nxrj3cqS'
    b'aVsPDnDOvxvoB3+T//4t/R7T70DH2XCSeiODZxloeaj4fUOieANABZGbYbNpq7DEAoDN1lY/h13pfMiBXzgMeRafz6+ZCzqe8k08'
    b'isFM9mtuqoM+z5K+ZZDReyaO3UVzFEeT2pshnx6m44vUf0OvvaYH9f7+m8VqxBRuP7hwxU3HzZcvX7B2aPBuMUby+wDmWTRiMdCL'
    b'kppb19/I3hMwc259kEPdqOeP4BxeRdMOzGQgRbDihA15ep1zYfPT6xF0huNoTsuUJjgaUae0ttxnXhB789CNWSK8S7PMJbePzKgd'
    b'1/WheIJ5ChrEGC+OkqQ/AwZISUyO9WQx6JdM+q5cLjqKC8lxI1ns3qjgCaO+2wymPj9+aVRzmzH35x6v1Wb668BcmqQ2q++Jh9fr'
    b'l2YXX69XSRkHPwLF/jkoVAUY6lI+DoxB/mgP6g0hp+5BGA30ofx3HAx0F/8thpplqGLXyQqRnMMeN1st2utmF8YfkNBWWlU0erMr'
    b'53fzVqs0z7k2JEylEUnGrg/G6emh4bV8S1u3It6x7il7J3x+lUVbeyg2IWfeMRm6YzRm3oKeF/gc9zWz2S4sOU37ROvsQZgTzTMy'
    b'02M9XehpkIZc2mo3BK/V15LUjdNzyQZlLhOuM2BqX8D2+xq8aJfS44ZzMT3edtZXdci80AVZ1sLptjudRinF/dr+3gyUkfl97YpY'
    b'LBPrZC/mr7V00eiAL2C/AJs+9cteK3cE0cz1ghT41Gx3S15jZ/9HcNRqtgqOZjgBMgX1ZwSWEhhBpQSFXbASbxzF2EiMgPZ96Efe'
    b'Nrb2dnDI/t7OYXVnMisZg9M72NpLjlTmTESwqEGoxK8/G8HkBjNYt2cxu2cAsRA/9bVgcqgxF2zqdojZRF9b/tN/QNYlE4TVrf+A'
    b'kBdShGaeMdx7uHz3/0MKCIkh5Id3V3++ufzT92z1L9+vHrx9dufu6dcP2fLD3zGZ14m0IhtO2CBbzDPNW2z1X58vv3qIY/7waPkp'
    b'9CgJHoNM5fQxZJn3bq3+8y6lnV8/Wr719vLd25hvwpb7fJTs7wG7wS2wwKdlj90w0pDV223jZ8To7Q4+SM9uWfgy5sHhOIU3B94A'
    b'A/+5O08SSAmeDedgZlP/r/lRQILV12zcvx0xyf6eSAd+Hrt+wKdpNmkMasG3D6EVsCXgdxn+s00CAJrs9noQsiEe6otGo4TD7GBE'
    b'tPLAju32+GhtoFkZ1h5xnw+JrjI9+3v44IZV+kYhBELbh2F0fSN9ZgcCUE9OUihAx/pBSowOhLPDKqRBpJVJgQbarq08xt3a42EY'
    b'zBKhUE6rK7TJgpCYxdhioZhCC6QDmVLN47D2dGlBdTRYmfcFh3sV1AFQ0gB2GAc+pV4inma0TwwzE3KxQZZy66g3kxmmXjjaDxJv'
    b'7MaHWL4gKUikyx1FcQ0sOYjXtm3sHu/1O134afStbl2oYXM2T8a13IFsg5swKDQy6WlAuYnTBmbrzXZL3yqYDfnDVu7osnkWfcCw'
    b'u9jrm/gD8zib5gFawJLiPJ2uRU8/dh5hQIgrfcBjGrppdXV0dPSbPTsdHZIderYNs3i2Hd00O/TcMnrFs43jDXpud538uWMDrNES'
    b'z21bPmd7V10XUaXnO16oWF3T2+qKLJOkA9SzkA+0AnVYaC5s7Adxms1OXVdHPe37o84IskhL3yrMqpCk7QSCuFl5x1hN2mOM4A4I'
    b'CUYm4sHOHlrZQyd76A0G4Cw3+3YRlyms+TFu3S7c+tM9z8diUu7pILumPLuS8JhNNE9b9d0buSK9Oo45Z7EbJBCCTqL5NKXKhAsx'
    b'bFbMwBIGdM4C7vGtBHy0x4MjHAWLOeKLKG6ubS3mSg5w1NStbk/vtUEIdA2TZA3CV+izDQO0BrrNHvxr2NX+VtZvWabec/Re1quq'
    b'juDlMe1Dq2Xr7Y4FLC56FtRj9vRWb1CvUodRCUza1ru63dY1qhcU6KtL6aHK6A4sCQhrdfV1iMJmtAwbbEa720aTYVqbTYZp6y2T'
    b'TEa7i0+oyi2za3WHKKL2JkIkrNMDrrX1lk1q15XPCN/pDkdeD+EtKeJiNM5g4WhYhXjG0T2Xt/2RGF0vDOtLM46Bd5yCHZ0AyxNp'
    b'QpOZrHm9PudzFBhojqHPnYKcsGDighmdcBdLnRN0Sf48VspfmyWkbfcEI3TkaNvRNSy/SBHAzrZ1bieIFPABNsV09LaxYUPWOde2'
    b'W8gt0+giM+Cl3aIX5EbX5+6oA0ag6dQV16VGWonnTjFek/kxkQAW0OgRtrbApryIHRKj5A45Xd/iVHhqc9/mbY0SiS2K+ZQ9eDXg'
    b'bAj+DRVsiiW/EVbeSB8n0ZGsHEKeCXsT0fbkbs3DConPz9FI8BXIb2RcB9Slh5RlbJNqSfKEDqENa9BbuiYqcEp/x9zYv66YQv2s'
    b'FkCU1Y8qAzZQ4YDSLnTHRq4XhFS60Tqo/Rv2lyAccF9Orwv/6bA4XFmJdAe9WVu3SZHbHb3behLGys6HkNrD1gsedGBHe7pNNqtt'
    b'6p1uhYctsBKO7qDt0lsGSkJBSSZZUiJpbFt3Ouhm4bljlJ4h6JIvVrv8AqNQnjzHNTlHHVakVvAPzK4DjhsIwK3eaK5K2wRK1ilZ'
    b'zzeo3WnrvTXrCTks0oFpXcVrqYK8Jnwkb3IDWnrXqfANLP2P5hvKDDkOZAm8dJzyiyMsqme4rRFZxNZ5Wu25RxBfoF7nuC3dAtNj'
    b'EDYw+kCKI59bKDfyGWVI2A7ecf0R2G1ngyrnxz2guSkED6jDLvPmqXvdXaCSxzyEVUFO60K6EgaQfLPEi/l1GjnmWApjb0BimmxW'
    b'actGYQRlsdBcAhdaZT8LHSYJTE/+/3y/ZbfAbXU66LXam50WbEynLZxWT3myesKEOr2W6yGzjda5fpq02W5t8se2RXtq6WCZ7R/W'
    b'd1BDC/5DAScnkAuTUADss3pW1m/k7kP0Qg+aGNGb+5ZywIz7cdw/GOxS1IdMmvaN3SmE6Q78NBp5OOf2pzvQdsHKa4ymsUvQgt6D'
    b'bq8xvQCOFsg1G91mq1Ri7NhFk6wy5gHa+SYJZSSXWpoLfXpnOOImbkG7VRXG6k50waQgv8GQW2DWLQf+6xgbLPWxftywcz6jJa7a'
    b'/HOpjDksSNEtC90imEzSJ6Mrnyl2sfgIg3B7gw694HocC6TjaDbjsS7UhVCzoyAJhhAmp2MIsg/H5AwjjGDiYNJU9xIiWwiADw4w'
    b'GcFVk5k1YVGll46ZvRit7GWgM/DB1xAWlA1CwB4KvmmXn1vZs5U9b0h4UM4lki6FxPh/s5BcEVkQqVhOFA9g1XD+/FdEb5bj2OKU'
    b'qOd6FkR9hX1TsdgZFkNCGzk2xGL6lufQ0VS31Ru5PKOBYMTJXM+mw7Oh53ERLTrVmYBZ4A6RWcQA8BilF5Av+QLD5AslrmbLw8QV'
    b'416YG9ZirhmlAPQt2DO7uwFom1S24z5EfY1a8LNW/UJHX/Rtp0GqQ6WAWrADzd3dqruiaB8ChOBndr/fNy7hyZ/XGfraRZgektdu'
    b'B6W5yIpeiKNpuk0VfW+MxYTUvcYTxmWpPgXxYjBCRF9+dB0Ii7k7eUJGJHllAxHgRaSXBysKtg5jcwe0AbJ6em6hZtgiZsdnCCHp'
    b'2cGAwxFjbAyNu/K5RamJjAks04awgE4Nu2572EW+rscdEF1BqNQlTBAI22B0sxm64rllwEYCIUI/u67nepVsQewH8aLPDg4M3aDq'
    b'RFvfBkuOG96DFkEgmFjsQreJdYsfshuIU9uHpjR2pwlIw6Sv0SOGvbVtYMK21XPquWXB8bjgDu+iEQFHrDZzc0S2BWkX1uW8OCUr'
    b'fZvAckwWHAx0O2gJtFJlFLnrOr2O31b0LgO2IWKwMB6BLXEoW5T3X0iPej1vZGyAajs9EZvDdF08ywcotT4qjoH9ru9vAMb8tI15'
    b'IIQtGONCECCKrwxrru98KoA9w+9uNNra3k5ydLifn+Fnxy80Qhzwy74bynURUXiGrS/dWaALEzgK9ZfqCTrz0mMYNp3jwbQL0dCR'
    b'OOsLE65jJrPAzCVvSIMJhDxi+G6GiO4SQeO2CQMizE37zABkIY/pNgM8T0FK3PA5nFE0BEky58p7zL3oiMegvvlcI3ceptlrMVkU'
    b'iQs3B2D7D9ABePM4iZAoEHJmDASu2M8XNQ4SCO4WOAA6IQMLxPUHfCPSn8czQUnFxA2mYsVGPmXMIa0GN+C/4tJBKCwz8cbcn4dq'
    b'Ezg2TKafCd14onJIbMghx6UkPAQbhcTuC/Y3AXO8uCqba1l/XYGczelWSdalsyM3nHNxxQvRFkBNPKN4DiwfJ67SuN38lkx+hJSA'
    b'AM2K+ysTuQl+5M2xONAEnM+HVCd4dnHZr2mzOPLnBLqNle5cEIMRqz0loP/+7+VyfDcFhqZNsLf+oi5ldVeZqDwCpgXTMedaaUgA'
    b'eXX8i1evvAjdW3t+cKQYH6wm46lDqTFJ3UOuMUS9TTva1wI/5JvHbUPcLlHs7yUzd1rKN2biJEs9e2H/8x175ec2e+UXoIkwfn9v'
    b'bO2fntxcvZWd0bDl/e9X9x/v7UDH3g4hLk9MQufCHiWbaErnSXYWJN/29wJAFEj6aF350H1hcjJaxHQJaFeoxnYgltvTKM24Ipuq'
    b's+wQXIaE/t1i+SlsZkQaa7tAjEzKp1aSFadff7N6iLcJPz/9+paG6ORdQ7qsVJu6E1DtgMR3q7o8PsMaaoAnb5IBWw0EQL9Aq92q'
    b'5xYP2yr0VqkE/UlhwbjQ4TxN8drDYgbLFy+aMnIGvsiNFwWzJKjcAFrmOPB9Pu0Led3/yx++lTQxEIXlB5/QTc4HH+7tCOznTJnh'
    b'B0OLJxwuhMf+/urTk9V/3mWr7z7H0zvc2gwHsVblO91K3F+enKzeeZ/tCc0vGIi9wDL1ZiVxnbaeGB5RqzANyGvsEQed4ul/P97b'
    b'EWNyXm9tEa/FXHjahTT9wPIg/ufqAh/dhmWdffJRsbLNEre154qwLl8xOFAwgBIzvHjRhMvD4KomwWbwMNPusb1/9vb74gYkW/7b'
    b'58v3H7PV3durx5+CltpVxeKvb9SqMn5YFDik0iLhff8vNz/6QUksKrRrii40MDMn6tFrmUZphfdzCqXq4hkC+KtsWDHTfilCgfE0'
    b'sLJy9zDmZOr3Syt/olKBieZxbkCJitVb91e/OcHD6JyuYT4HhQT7Buy9wtcMUlzlzbdmDVgEESXoTXtD12Nh8aNIq6yQevLVCTuZ'
    b'M2sCsoUnyjkzS910P3bNSJKEbuKTvBlUkhjXT4Qwiohv+fUtBusEA3l68nshiBXujl1wfmiythqlK8aK9cQ7VFsqDxUjWWVfruhk'
    b'VElUhxUG4dXYwuxmfDoqR/yQ5FcuMZhWm1m2tsk2FtdATGYZY9NyVFuLl00pjtjJBmZygrNklODhNYa9ks/rdh8tkpDzJwirDP0U'
    b'o7D65t7pd98zKbCgGMtP7xcWIetun57ce5IpkHgLWyAbMnJlOIPRmXZQ8SkDrd50ff/5I9C6FwGMQ7BT07ww8K5pOhN397O4+xKE'
    b'+fMELxtfpLZaniCUUYM7eTLaAHUWuvhmeLLXT8ZAQzLoFMLpytWixD2i4P1X88kQ4MII0p+rwBMIFDCivJzySU2LD+0m7n1TODLl'
    b'UhkGkyW/FUy9cO7zpEaI6/W1KJzas7s4kGyl3hgC4p0LbPnpvdV/fckwgBS3XpYf3GJnd2+tHnzJVrcer96+i99XCB9K918gcPnj'
    b'F2d3HqL9YqsHt+WXFOUbPnL3YOIy64jogXrDGoc1SfFg8NWUrgOWiK+O3cB0MAOHPBeHCquneJEp53RpxjJDn9rMUYSvV4JztsZf'
    b'HJV30oaz0qYm52yqnq1ZTLNb3pzVw5urB39avfMePH0IqgYpMF1FunNv+bt77OyTu6df/bfCe8bmM+A0fzWYIMr85l72kCct6zyk'
    b'6mMAFnxR5SbxJocUtqueadpugfw6hO3R9Q2oZ7D+MZ466QIqT7/LeVYazfC7kbjItXBikUI/1RcpYh2sCndjHIe1AurMtayabFdn'
    b'IJ0ssCsTZmWEcv6+q6Tqu0Wqvquk6rvVVH23kqrnVYhKvr5bydc35sPl1Hy3lJrvVhP53Q3pOFZGwJbVzuE4F+nvcSqET2W7yFTr'
    b'Wfa7MYd9CqGa8XxavMyCGXmrirpIm0CChct5CqsoAAQ/BE/bqyDD9gxV0Zm1ZEhFJabQu7wc82wEQaM7pVU1Rau6AkmHct2zWiUp'
    b'7v8KApuBnzRHUfw8pHi1WuDrIiMjsIPMsMihM9jlg2BQH4h61JswGuzBPB1frAykRhx5QzHseB1sHOGJGS5nDhLn8xFmLeKwjYQF'
    b'5A+FBPQgXOCC6Fscyjfo2osvvuvBO8o+G0bpuHr5GqFxtYJ8U1kt9fNjdzILRc1HjG2OQLVrs/7+TBBd11ml46msZ9AU95pqcg+K'
    b'lWWzAdpshiZMCMauliMjSESXj8it8Kyuur+8KqV8yEYx3zW+wJ2RtuiVn9uvXX3+V1dfeqUpBwqSL+Nd7toIR46aBAIyBr/KFBDq'
    b'Km6LuDrAz7DyD8sOsn0UfYo4i5bzUMkoGpHRh1sQ32I2+xV+qwhxi9aoZZ+C5TNkIOocsu1ciikaH4jvEz+iosvJF6t374sZik/Z'
    b'aA4xNsNOb/WGhNPWuK4qwnGmCTD31sGmGHmwpT9hNw4AxeBSk743g+k1rXRxnsx1HrNwFH2yQFLR/+qvMotduKONdg4U6iqWYKpf'
    b'oVFdJgtRmnllLJuS3vIKXOYLxO8exPSXmKibAU+lD6e+c8Bz35KNlaRvHE1OpBgrfAUwKLNsqreoXo0U8QgfodkANmF8Uts8ixya'
    b'BV3lWAsjpyjlaxEcDhtUPpEDQUoEKwnlXiU6upR9gyoTVywRaqKEov3vx8i/wj/CppZcKigmcTqr+nxya/kv7yGIpikmHSkt1XPR'
    b'aUiq6mytN+8rDmZ/yflM3BAUZTxws9mdQQ8CuWvMTYuPHpF0Hb+VnLKxG47w+kN2autKHueHf9kdS3caTMQHv9FIjgHGPpO1JrU3'
    b'k/mQPujEtBB8QuGecIU5OEnS0PWuEWtxnbRx7JwBorsU52IRCmh47urVV/EcKiCiEJE2B7sI9hFvX8I+FBQHsAB36q1BKTTK4CAT'
    b'cxWcCAIFRGpwFjBfGKVoJZoV/RX/y9X9x6AkcF+rckFBKCPkG2rlvHSa8EwYquYz5TPM8HJbhw1ZJTZfNDY2Kc9FY5obByQpQKGF'
    b'EC0GeSuJq2CUMrAu0IBCPpOCJg7BrNc0qhNk4GDEcQgoneAKjYdoD1TmPJC10D/7PBwrpBCAKUwlUvb7Qsvuf4+F2Yd3Vn++iVSX'
    b'otJCC+UxHgwQlokgH2FJ7vSbL/FbbJmAi6RcQ3xYrvvjI/xQHpkhEWRBatlzUa0PXBcRW6bfS9dTyqJQkAeGYelQpKBk6/wC9duf'
    b'ZgVqlQdbuJCCP0+ALwrc4tMQ/HxElLoRx48CLFXGNxdF8spDVizOZG7PwK2UOUq/iP83Fj4U4KfUHd7oPWUGkWdNhTNVkwIIHCox'
    b'f3lTibJBke3Se3F+Wxor0itlsGio+LmEv75eXeCvF2IALxWjL9MpkMintUZeasC25rQOJsi/it+B1WxdM7T6upgSQvzAqYRKHk5f'
    b'/mt0aQJZ4KsKn0cXsjhfz/2vLNCr6DJ6Rm4QInb8JY2ZgZERRFE1fyPjRIl9oOnn43vhmcsvEr6Xn7l6VeD7y82PKu5cVsVJQAT8'
    b'pWbeVg42uJvQn7AoQEAM5ZyUEcCkSvj3/y5fvfzSr5qyOp8c5AwbNCWqTYxTzgMK5k2oSqLOfImV91TMj9ogMy+FF3VauhT+zdyU'
    b'RJbYifExaA9alMt+LaeekGmbpbkgfkCVxYJa+lsdByqxg0ZNsgG2SkZJBVvqMlAScifPK1affUj7Wb5gcY5iZccXVUryDrmk8no2'
    b'xv1VVyjk4UiRmNi9TuF9KUEpkoRSrR2zhCOIQajQgSIkdgzi4BcCyA147agOZMptPMr/foNVr8Pzi1hn43LvtWvR9i9fWZdsxWzM'
    b'OYQyQKgsp4gzP1xMnNNcB3GEeLQUkgj4aJhgadin6wkCVZa4VmiuQoaQ1vcZ3e+aBFP8TibDVcdbF4fjvNc9LvXmePB2hbxGr1SS'
    b'yrPkfxQjp46OQo509uvyhknDvc5oMPUbZsku0oB2FtXGbFIsxFiNWns7n1R8yt74df2CVXwRmw1fEPNhwfvElEvMMrZrR9v4adwF'
    b's7NTwz56g000zTVwb+LTH/3ISARlEDbtCtCmUo4eVoGWKwDwxnFDA91aKH8IpFGDdvya94qGCMdNUyspQekrebRMhSSXTmIGW/VK'
    b'KOdrutiU4u+LnBOdAf+pMFN2alJMB+WbJJnwCkbjnhF0xeNpIqY4u3N3+cUjppyqUR52+vX3bNNR6ulXJ9AFPfLPKi1/90X2Beuu'
    b'nIaCXizxYr23hoc8fDJLFxiiyiggk5LqeBG3lkDUgTEH4+rx58ZB6EMki4qwpqcVo4OA6o0cL8ar5vJSDvA/OFKLGDC4FLKLk0ey'
    b'qhprgMPMfSV+tJm5XzowRw9cRlR1RnFzkzva4InOd0IScxZolOML8DXr9uwJa6cTTrxHDsYMjHj6hKFDum4uCD0fHwSqCg/WQyw1'
    b'stoQVIF/w4KsUFp0cBvS+gK9JLoaxTXPcV11xQ+iW1SOY2BVVUJlKUJrCDdc3hh0xKVpNPaXd37PJPIMRm7soEI27Z87w32tAYd0'
    b'uQxdVEhzS4rDcjuwuXJVLE4GI3kYLnEIOmRnHkOU3kHq5NqyZlohrQn/atS73xDbwSR8hs+bCfHGUZTwlwWCahktxe+OxVEGJoPg'
    b'vZUzkJ8xh2oLNkxowkRGyeIdxtF8lpeiBaKBtGkAIDGDF9gWjyVgBMphCVP570MlVEOWIw7EcYkc12gAYdgs5yoDQhQAUOtVyzxs'
    b'FZgxbK1Ew4k40ylAX4457n1NPdHQcYL81AoToUYjO8IQJ0sNJWRFlGLLlLMkOhQCk+9fzEnJThlkA73QTHg1NAgvKph0Nr1I8ypR'
    b'4EVxtHBD8THq3NXzKUGEHJwZ6Pk0GQejPIhUUJW9Ffj9dj2HmkXlAyaSoroiQ8AdUfdQCoOSY1U5xRMf+hN05UPEp3LJVGuL+32R'
    b'HonC4yXWBUGz1bpbdkRHccTmg73s2xZZHDY2UlWpxVZ0uMRZrMeUON1XksM8djT1SoV1h1kiO1AaN5Iyn44gzkvG3K9UxCUxeQBq'
    b'qLd9t4GoGK+uYxGwOY2u14BNF8rXejdPVzqOVrckr9xnSGprpBW3u59whplBJ8Fkjjfq/SvJE054qxeRN1fJ5R9o5EAiBtIFZuDz'
    b'+ppZ6Vr0GqMgpiBMlVNqiBqyU+zKrYW1c+xcirNCFh63yjMQeFw7mn+zOJyvxGJK7REES140FTq5bZaKuVlqq1QCKtG0ompKq7pX'
    b'pB9CcxXMNGtu8H6Ypqrv2c3nyJCvl6RYseBcQLK/t3lAUxR/1Uin3dksXaKGXLIkBd+zQ+wK/7EpF+5yRSw/AlJYmS9+z8DFqlwt'
    b'HehXyM+3dH3x+Ypz8MJzVC8IrBf7xP0pdcWbF6PiWtPc3XX9W79cUaW8Skt+Cev8HSgdg1WYrXTJkLPE9/O+P2DVixk/dMGjdLdD'
    b'mWDDTRy5wiI6eFF8dPJmcRMD/e+NOo3/P1BLAwQUAAAACAAAACFcSTwCDiYWAACEUAAACgAAAHN0eWxlcy5jc3OtPNuO6zhy7wvs'
    b'PyjHaKA9kXx0l2xjBpvdAMEimEWQfUkwOA+URLW1LUuOJPdlGv73VJGURFK022dmMZe2KapYLNa9it51bTtYH3/8g2Xlbd12Tp8f'
    b'6JHurIJ0z3scdpwTOdFuZ63cyE09bxpsaI2Dmed5hRjsSNXTAkZhjPhbMVpXDQBc+WHghaEYO54HPjHxoyAWg1XzDEO0LKOyFEP9'
    b'ORtqfJsEWZCPE4vqCEMp2ZJsxCd/Jw2MxTGNSyLGXqq2pgOMZjBzAllWHQIsyyxMR8SfOkoXrx/bpt1ZX/7655+t/6rpm/UzfP9i'
    b'W1/+QvqcFBUZB/7SNn1bk9628I3+RHI6gj0PA+36nZXX5Hh69P3Tmx1u/JdXO4lPb2s2q2wbQDGMXMuDsa/eJrL+2sBb9pe/tUNr'
    b'/Z00vfWf//3F/vIzqZ/OjfUf7XCocvj+b6dTTa2//7sYsf5GAZkepjs97Sq+W3amO+uFdI+MvHzJjOTPT117borxETviGR+nf2+G'
    b'A+0rQL1pG9zO5Y9/+MH6yNo3p69+rZqnXdZ2Be0cGIFHWVu8Wx9H0j1Vzc7dW8eqcV6rYjjs/NQ9ve3lJTukXQ0kh7+0GR5pXVen'
    b'nlpksDz3wXLt7ikjj1Foh6G99eyNF67toYN9nUgH84FUD2vAyunoiZLBljeAmADJ28buaU3zwa6a0xnYm9G4ag5Al2Exh1gfQ3vO'
    b'Dw7Jh6ptdkfSVKdzTfDL3nJeafZcDc5ATs6hejrU8N/gcLpKWE1QrQ/+TKy2t/Jz18P3U1vhqU7zdkXVk6ymhUBj+g4A+BtNOzik'
    b'rttXWuxbYKpqeN9twhQgEH2Rgb4NTkHztmNY7/DMYN6ubPNzD2LQVwDZ+mjPA5NFYEMLOLYqxOmj7Kz/pTqe2m4gzbAX85y2LHuQ'
    b'n+CER/zLoSoK2nyzPgDTU03e2SrzWzDl4NkH3z4E9skuq6dzR2eWkJ5aH6/AOk7WUfK8e6b0hLtEbHecEhUSUeKXVZgHcZLu+ZZf'
    b'D9WAe9v08PdASYFMKTgR6HrcedPmVr7rb0G5yLyHrJXYnmt7qb3ZxusRUtU0IHKbsiNHwJqzLjDxowfaCYQ2J3X+6LnAno7lWz8I'
    b'ugnxXq/Xe75PEDFGYHIeWgUyEAKeHigyzy4OQSJGIpagWfYEuApeHuix3+UU+WT/j3M/VOU7cBp8Be5lasXJ6PAKmmr/RE47P2bn'
    b'skFqwvLP88FwLJxroPFlD3hgz2jpMMhwmK8dOe1BX8IUNoZC7mzcKKLHPVcK1a90xzWZlwBRQFVFoMp84I+1gkh1fBppGOBexb7Z'
    b'5zb7B5wxKOFhh1sjVbMvqxrW3IFCeAfFWtNHb21lHb7S0L5/dNdW1bzQbnjcbEN1oX7o2uaJyzcIKqdu5F7mGZn6MHFdwUcS5yPI'
    b'IyDSkJeZhhLxgC3LHSxFh/zAiMdpkDISJEiBVFBghEKMcG6erxg+tcAzKMIdRQ30QtmCqfmwTqQo8JRcCykr74ubzbV0bh5OkUkR'
    b'Je6eKTC+Hnvb2nhxr2xkd2hfUDCmgV9IVxEHVBRqvR9P5Il+G7XRbGVUEDtSDigC41a/fJm3STKQVfAF9kJ6HW/mF2TRqgENNIqV'
    b'K4uydIB8H2XbHXeMgf4HeEbe2/SY7c+ipKcKhoY9TUgvQHvrPbOCB1K0r0B6B7UpipO1Cr0so2FYIHAA7IAV6am9qeEYnQLdLE1A'
    b's7rNn/dcUOJ53/hR6DS0ked+F7kP17au4OJaW4aHn6V5ud0iHkKjSeonjV8Ol81LRV8d1J8VCtBVbqVNcYcqQs9l4kbh64BWsP1N'
    b'AOIRoHgAbl7EFNbBG82CM7Sn3cSXknoJYKYdsJejEB0lRi6Bv7fxEoOeikc1NeoBnxkdXygACbrvMclNUXK3S+iBAXgYadCjLYMe'
    b'yNBRKWqwQhMsI6KbY1tQ8DKyXjsNpuol8gYTd0imjnMErr3WWIcxk2RM3dSl3lZdcPRcFmAlB0cDG6pg5Ymf6KFA00Ogr6e9RShK'
    b'OEFi18DjZk5HlwvtqQMTQYsfh+6MikggyVFYBW4YR6myfS+CeMMTOK6KbQlxAUJH3u7aWie+QXHjuIPqd8d0MB4Pnvvo6Fjcj1dg'
    b'1iSjtb3pgflq6nAvp+2m8Rz0ERNFPvA5CrjmVlCJaw9XprB/yxiM/Bu7SxQNHKAwlsxGmed7VFdTEpu6Fkg9EsM3EUN4pq8VRC6N'
    b'dmyqZebUUhQY8yPkvR/Jm/iMLtpe9bj3unG6xrdi764saZaqnZgRXUp0YFQO7QmNjw1/cLHT0kqqjOl5Wz9RKCVvXRgJ1KDThJ9G'
    b'uRXatKblMLme/3euwHCKSGdz6iqY9O5kA34hT6j0p7clykZL0yOdaSws3Sf6R96Vi7uaxC2gHi1vKgPP1ZEfPRAF63GQu44OJ7D6'
    b'SNcXfFxXEVGU+Gm04BFEQqKZGo+QmKYQkwkIIAmZH+5VsHzKRYYxrS9ByrMyLjGiWzEdQF8qiLByqthHieD8u4noCxA/9ecjrmx9'
    b'jIfn4Yu6auA+xK0D8d39IoIFDjwC9w/Od+ir9HMPlceZmx7CWNSSLBK0NyyE7+0NaPjh4OSkK5Cd2+IM62dd+9pz9xR8c4gA4alC'
    b'YSQO6eZcg+e5BX2yV2ADIz+w3Af4SIBJiZW6D+vvsatbA7LquaULn4hFTZj9CVwRMIgXufb/7pjB4IiFAi0ZrqZ6rthk1XGJ9tJW'
    b'uN+2OdEOHWEC7OUUFEI36eifuqrY4/8cQBhGIFSBNc/HpscwGhT0I4TcZbe25m+bOIIBKaBC/5CTx0evTCZAP5BukFEaN2rACZ2y'
    b'harVdbjq8UWy+U6Fv0GGrnrjeU5ZB7vzsQ+EpVUk0zNrgZqcerrrKRgXMkyGcjQagIOFmpVBADF6b8/DrqzeaKFDHw53nZ5ifsCj'
    b'WkaLS8CwYNcPTn6oamA+lkNiNN+hIRFhCT+ZCBOXvvdgpyLWX/W0AZ3gcCJZGmBkOni3QXlF4I/BesoHuA/4OqakgD3Nr6t4yXhg'
    b'1tQOogfbQ15ZfwrpBiJTisbwgvUxRqC+LOU5rYETlhF6hdlfNsQ/0T1q+rKGkIznzPYSh9y2tkbnfuWngR9GumFN/GgyrBGNypAx'
    b'AZ4+86GF7sKU9Frdw26XURAa+klEzkJvkAikFIiFK3Yh8q1d+4Sut2LudW275crWz/0wjO1VkARhFK/3v4JIFvQNYn0Vrzs8ehJv'
    b'oyIet126dMvd95tA7ktAdFx2UCi5yhP7lRJY4X2BOS87LEJz9J5WWUbcksaxdiJG3ySNtkkWMF1EgbtzoeAMKml/vxr2ULnam0TT'
    b'xcGoitFrF+rYZ2FyjGEyC8IFdszNNJtIYe74FAUKS5NFk9VDx5YWDpzSuR7skRLn7oXqqnY1TUaHrnYmv2YqNtzS9UvDFt6A+ZNV'
    b'VOYUILdCGXhYCO0OQxxLIeHkBWCS6Nae2PqatvrM85toPnKtmlq5sVoxmC2L0XRcB7KULmv35dYbhXR2ktFh8qf6nq4Ia19QpuFv'
    b'cz5SkIMdaOtzDYoGvvc3VvqlIAMRPOZwEfrxS+l9mRKWKxLRvCTIkl2b35EN+z4G0OGiYyJOR2Q7g3nSCNp5pu/2iomC8+6IDAFO'
    b'qOkTbUBk2lcl5+SZ/WoTWKPev5GSZJHH5Bihy4JmxdWDkYL0BwpWKi22GSlYJCJjP5OTw1YpkIjsAHtD5CrvUWYQ8YtNWIp/qc3H'
    b'+ICZemv6357DcEYpHeWnm1T8J+6Wt9ApYIjv4dPNSJehyp9764OhChjuPLUaxDJMRdVxH37H8f2E5bSc7XI1mA7xiYy3O08iHSUC'
    b'H77azt9L2C1dHgFCFEIw1euFLwfbi1xmKNREUeijoV8JIya0vMoUkoM0UhU/T36UKGEuwJwIemtlBSaU1alfWGbNoWWJJVUYcjBr'
    b'j8eLpaJnOm8Zt2d98NHdKghDP/L2/OuYSxq/IoOTrgNkfSvQBWuGwflfg7Hxl1BCK5TMP9sHV1VMff1YDN/sqw/zBiuwjoMoCCWW'
    b'uNSn21sQu1J/pywykiS33jnWJ/2lPCQBc7dWTB/Jm+fCMs1dq1TwIZwUA/jWP1pQKIw95uN4U4RiYkJFLm5LgGT3uFpdjZCFGlIh'
    b'S5ZHRNcSAMebFfOsd+3V/P0eI4EaBjVmagKm5AriMYL7zNLJCKiJ6HEF0PMQ4ixrhbeqoGPGS7z/vXZi+6mZ0BsOZkZh59Q25ZlF'
    b'cSKgNgTLwbwGK7g5IVtDBIdTdf5fkdjr+2ipL4uaRK2oLnnkE9Pg3xuJLxdnHTSIglAcD6oz7Wp2KlXRwzlGsAWX6fY85O0R4ykR'
    b'1PgPpjhzGyQYZ96q9GCiOvNjpWSzNdLqzo0XShUfE46sgCKHr2O8R9My5ArIBIUZOKUPw2FpI1ae+fzgzGAhpH9USPjjcPpmayPN'
    b't7Wa1/U8P/JzLSeMwW9E712mXCxTLpbxU9+Fo9Ay2iSMwuR37mY8EgFzG9OYkt+JugazLAs3Y9FYe6Jop9EOiTSOoqu9r4436X7R'
    b'i4HZQIkSzPabjlgu5bhzhUcTWb19CkDSjqlw9mT6OjZEgcNHj0bMx0DeVMlayRMd7IFrn+RWoy2mPiOWGmYVLeEIbd2Xw7QPTCpb'
    b'vrEEswpImMWB6nzl6HxpAq1n4oX2N6EHlgCgFV17UhnP9d3EC7Pi2q4w4kEy/BMS2u4c0o4NXkJYhSOI6V/Q63rYAO+6o8VAICyD'
    b'pZ27lhmIllB/UhICn2dXIkxQAiQlu+KPuRU8LLahe4N6VnFzDZvF2H1y0Jnm86/kQeZY2gRGjsVHZ5v7FKR5fz3QjnnMYrrTnWtq'
    b'zBnIk2AIDnU484IIw6Ekx6p+3xk0euFhty+vttGi4kULng7/7bUFH2XI9rcP67k5ZVFMwDW/v7Sk1XNiUbBgbSTMm9ZL/Lc7a8ZC'
    b'vtZTMLItr6D7Y13s3vYBc/y4LKfg6tEV2KI3VgK+rEZv5dpwyB3d7ymhLTwL10t9JoQ9vEhl6t1gAd4G/OjbCi/wo/eZ6+heO3++'
    b'jKgeL0o88kNM3YwOmFBD8UIxzdtf9qLKVJC00Eh+vpYUFgidpSZ2TaXVO8SCZT2QHEiNRG1oCCZjsMqjIqC+ho5ooGbLYJZg53/1'
    b'vjKFI/74ptg9krOfWjsGyRF1Y6+HvDBoAG1l76s/qY243JalqHeEy3rHIq9oBt4fCVZ0TAptUx1PZ5ZSZJ21codFpNnPMd2vpoiE'
    b'SqQgQINUNOoxzH1nJQamlxZGa+yXEfqQaSWMw0dYS8KZHPk8oJFu97fLerSiv/b39ujPTfpBYnvYS+1H9saL1Db9xH9YT835Da3X'
    b'+q40F5FU9berG8U7G2vN0Q23AWzzN2DthYmdunbs/wakrbGhkAUqop8wZd2KIRAyREJ+9Ta+f98lDum6xpXOa4UKCmnWk50YvYRN'
    b'Z8xg3+FlSZnehOmd+1o1xvVU115zQXbg01pYddcrkrPZtU7C0pwrMMGgzYZ3jN0GqqS6gytxnNa5EOmwJ52qdKSthM1jM3nL+qc5'
    b'Sc9csRXgt4xyhgZ32cjRFP6JRIPB7FhoLi5WD1Z8wpHABqZEKNPlSjTgskaCPu/aus7ILB1uFMTE4n1l8bwez3suOkyXPhJvd9cq'
    b'1yJambPvM2BYV4P7uR9yMwwgjGKjlyItH4ULGzajwXwg8BzkZRgi3Oe5ESQ6UwV4hia8Qe5TYSZ8pDxa5/j3uTsuxRL+Yq0rfWph'
    b'HCfFYrK5ZC77VIEfBb6uOdPU3SZ6fZr3sPtB6EVBIC11qIbRCz5WfT9+bs7H7J4YT2p48F3jPQZlqbk2l5ReGV6kladHeQpbTC8a'
    b'IovSmjkiwoZjY4PEhMKY/5R3bcyJGjv3jYlSgdvcY/Bb+/tZE0GYkDjPInfGWkXxdoOr5CdkGWgjT15D3BxTGyvN6uJK0BIrbb+G'
    b'Bs3vuqeUSE5Lcl/76aJ9VRG6wot87w7zZuqWNm0mm7kyBg96dEq3Qp40HjNAMIrwmPDcUhf8XCXn53lFoOf8EjfKtvHlXvCZaqmF'
    b'A8uKMVO493uvhKTLvM1Y69Xj1WtN9rPpAJ/9MjYAL5kR2xz0pmY58Ten5fnppiLZi3h8fx8jq3HaQfqw1ivPcyNjyu6+oEMYjD0v'
    b'bLXTAb1BQwuZpCS9KNV4FriA0NggvqEfuVFu4Hit/0xb3+DrLNaXEpB+6E7NUMsK7cLb0RYrq6ecnHgy6Oqtr5S11WNbkTvHo0EY'
    b'BmGhUKJ0S4/mxXa2w6KPUiWBdt6exHe8G2TyD1g6WTJUY/yvTlav+bB8zOSuimgAeQzvbkdKGCp0YsRVonwyyySbtOL3sGOCTbNy'
    b'9ivEajy6idPINOVWb/ZEUd/U43EziREu6Hsjsjbm3rVIPSPFE5gFEExbfD4RNP9yH1VisgPX7ysFKkvohbo4cZcVLBUVdTemgDSK'
    b'giJIVG2derlHL8ourgXwIxg/CZMo0Wpufhyw1gMlNpLjAHhYtu3wT8q66zmOojouTm46DZbWxrqEgsZ0SX0Fm89oohrU1L2M867W'
    b'TK7XZS6buiUFI8NZ4ovYFYHwn44QsZNHsHol7XpgSvCVWXuYuB3v8Cd4UWLNf/wC7QdlMT/eu38cL7vDU9JUR748PgU/0tp4Kb9E'
    b'ismLC779p2f6zpqXemuc9FF27RECt/HifixdUmWfUJj/95H1U1toFMaZnjSReWMX9uMLYkvzVact7lZgv+O/4jH/4IRoXIZ9SVfQ'
    b'pwsC821nNuTJQ0QPuTkYU+//yClXEEzCGwiK91QElylqcwgpGitkq+UqfZDetP35crzqAIx672K8te5LPr24Zg+wJqp9LkCh/g6Z'
    b'uXQrOiR4aUttB5fOQe2CV5sBOGz1Cq8ijjzCuUjXGqcw2lRLA2A3L5W5l8VNQbFL6b5frIMylAxcPW5fXJKUr34ph+bfZEWjiQSb'
    b'dzH3Tk+aMxKVQbm3+XPrJzhXufuj3eW5kn9YNO3ghq6Xvq7nUS6ieiVfP7mYM86gvfI9N5WO952XdNBrkFw/EZKJ/UtVC+2gtJKa'
    b'nMqeSB9e1RyRe0tzjIyA98jnZdk1YU0kDLZvWl2Eqa5BUDU7J7TNxXBhWs5tyOn1sRi2cEJl6RirdWpnqbjufTFL0agqXPVC+KK0'
    b'rS2lSZX8Zrq8bW1E+8qtvPvKpd6kD1UhGSuQt0UJQDujuuZnZRLp20EbK3VsUl+79uCl8r2HmXLK/S6tHc3n14Iv2tUhW7klZCKh'
    b'Qc4nK2SsMYh4gy9mrtDqt4NNfDCXUyeLPVcKNEQXKX0TX0nJde0XECJV9jH3fl0z6Gx5TZoC7u6PcjpnsafgX8pAz+QIwyUra0ni'
    b'eXKQzk8/TQGaLgZx7NS02YSfMQsmd9Aly/BEdiPUXMVVY8d99zk8FekGObjnJ6QnA/QZcyF3ctOU8HRhxG9Ey+40gUvzomZ+4b86'
    b'xmMXTRtOCiQRnr3JXASSJ3xFj3tm/S3NkDTq+HMzkfqSHH5+qspdowrXMJIE86r/wtlqMus3HB3tKrJcqlAIdyUq4l8FGX+wf5hE'
    b'4Ifphs8cCqk//SX/1o72hNelwDc+kJcKwjtMTCi/GQb//j9QSwECFAAUAAAACAAAACFcAAAAAAIAAAAAAAAACQAAAAAAAAAAAAAA'
    b'gAEAAAAALm5vamVreWxsUEsBAhQAFAAAAAgAAAAhXOzwxdlVJAAAAmcAABEAAAAAAAAAAAAAAIABKQAAAGFuYWx5c2lzLWNhc2Vz'
    b'LmpzUEsBAhQAFAAAAAgAAAAhXG78TFRoHAAAbEoAABMAAAAAAAAAAAAAAIABrSQAAGFuYWx5c2lzLWV4cGxhaW4uanNQSwECFAAU'
    b'AAAACAAAACFcYnxfvTYGAAChEwAADAAAAAAAAAAAAAAAgAFGQQAAYW5hbHlzaXMuY3NzUEsBAhQAFAAAAAgAAAAhXKxuKNqXCgAA'
    b'xhoAAAsAAAAAAAAAAAAAAIABpkcAAGFuYWx5c2lzLmpzUEsBAhQAFAAAAAgAAAAhXBm5sfU4IAAA3GoAAAYAAAAAAAAAAAAAAIAB'
    b'ZlIAAGFwcC5qc1BLAQIUABQAAAAIAAAAIVy9tgB4mWQAAPhkAAAUAAAAAAAAAAAAAACAAcJyAABhc3NldHMvc2VvdWx0ZWNoLnBu'
    b'Z1BLAQIUABQAAAAIAAAAIVw485/ZlAkAAPAcAAAIAAAAAAAAAAAAAACAAY3XAABmbG93LmNzc1BLAQIUABQAAAAIAAAAIVxvU5Hv'
    b'aQ4AAEciAAAHAAAAAAAAAAAAAACAAUfhAABmbG93LmpzUEsBAhQAFAAAAAgAAAAhXFZunYMRDAAAfycAAAoAAAAAAAAAAAAAAIAB'
    b'1e8AAGluZGV4Lmh0bWxQSwECFAAUAAAACAAAACFcX4dftJkEAABWCgAADAAAAAAAAAAAAAAAgAEO/AAAaW5mZXJlbmNlLmpzUEsB'
    b'AhQAFAAAAAgAAAAhXDZONiD7CwAAoSkAAAgAAAAAAAAAAAAAAIAB0QABAGxpbmUuY3NzUEsBAhQAFAAAAAgAAAAhXD6j0rX6AwAA'
    b'bgkAAAwAAAAAAAAAAAAAAIAB8gwBAHBhaXItbWFwLmNzc1BLAQIUABQAAAAIAAAAIVzxKuvdJgUAACQOAAALAAAAAAAAAAAAAACA'
    b'ARYRAQBwYWlyLW1hcC5qc1BLAQIUABQAAAAIAAAAIVxYfSsLVwsAAG4sAAAQAAAAAAAAAAAAAACAAWUWAQBwcmVzZW50YXRpb24u'
    b'Y3NzUEsBAhQAFAAAAAgAAAAhXFo8NkIkDAAAhSEAAA8AAAAAAAAAAAAAAIAB6iEBAHByZXNlbnRhdGlvbi5qc1BLAQIUABQAAAAI'
    b'AAAAIVwA4lGc2yAAAABXAAANAAAAAAAAAAAAAACAATsuAQBwcm9kdWN0aW9uLmpzUEsBAhQAFAAAAAgAAAAhXEk8Ag4mFgAAhFAA'
    b'AAoAAAAAAAAAAAAAAIABQU8BAHN0eWxlcy5jc3NQSwUGAAAAABIAEgAUBAAAj2UBAAAA'
)

if __name__ == "__main__":
    main()
