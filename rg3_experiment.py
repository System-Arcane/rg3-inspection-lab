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
    b'UEsDBBQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAALm5vamVreWxsAwBQSwMEFAAAAAgAAAAhXOuChu4kIwAAR2MAABEAAABhbmFs'
    b'eXNpcy1jYXNlcy5qc608a3PcxpHfU5X/AOPK3oUXXHHl5MNR3GU5jpVSJbJdknNXV1tbLpCLJdfeVwBQj2N4RclrHy1SMSWL1som'
    b'GSqhIsnHnGmRkqizlFT5p+Qjgf0P193zwAyAleUkVbaIHcz09Mz0u3uQz1tGuWIs/PhHhmHO+67hB15zJjBP/PhH2DTT7fiB0Z0P'
    b'Zrpt1zfKxvlmp949Xzzzi9dOtuAvf/MrZ9pt+SfiEW3X8ec9GlHFVsNY+MC9OGGebLZazc7se+82265pGy0cN2FGj+5Hd/tGtLJx'
    b'tNeH5vlOM4DWg2Vz0VZHn3YuvHeq8747EzS7nffeAfg4iQLn4Ua4umREl3ejRxtGtL4ebt+R4IzT7zjmIoKrKYh25tvTrgdodtzz'
    b'xqlO0Cq+RS0nu17bCfLmB92xX54BGAtt50KzPd8+6Tk0+8+bs83An3ht0VKAuf6M03MBWOBeCHBbz8Jmdmbz+NMqem6v5cy4+WPV'
    b'VyYrZq52bNY2ZuawW37BfMWcMF9x2r0Tpm1O4nMrwMcKPs7iY87MweNv5rvUnsP2f3ntX0+Yi9WZuZpl8fNqzHcIPTiAetPp5M85'
    b'rXnXt9j5GkazYeRfYm3FltuZDeYsw3ODea8DG9FqnWC9eAe/6wX5vGNPE4U4Y9MWf8+PuFmHlZ52grlio9XtenkN7rHjojeHr719'
    b'+bgxxVuqAKdmTBj5+OdYqVZQXlrHjhOoRW2Bv5l3OkEzuMjG2YLi5FL5tOw0i03/ZBOowGW9LZidHXyxwc6ZNRc4kCJSDOBkRoe3'
    b'o+31o73rRnTz42hz1cxAZNZr1vNzrlN3Pd82vO55n9NjEpXcZOBMt1zD8ZrOGPUom7kCPRRyZmUyQCDwx6vkChxese308nPlCgyd'
    b'M/yZbs8tmzPdlok9CrnJY8FcJWcV3+82O/lcziqw6QwD33gVfM0gTnfrF2EI4kYQZ9xWyyeoXkWBDO8RMr2tjtfEBBIsnDy+Kvqt'
    b'JpBxySJYtHMEqw5d6RcNrGuYMYySLYQX/MVtqeQy9hZmqrt54H2+pbYBR96C0wYSDNxO4Kf32GfSwZhpOb5fNmGrZxzfHes5XmAa'
    b'dSdQfuP2A2zYfPYC+tKE+rHMvQbromkRZ/olZscGPl+Mvs6G3brbesfrNpotN+/Nd2yj47RjIuVioxN4FzXZ+t7rb73+q/84e+ps'
    b'Ecb41Sr8W2y2e/MBiKrf/tYwm21nFuUetvu9VjNgjzRbje2x+VvTqmkMuxD0bKOB/wMaQWcRZqSZizPdeViMzq4LElmb9YIh2nD4'
    b'W5owjr8a9I7l8d9CA/7rWIuZ2xB4rnsGeKvbybdt4zxw7kmn2UpsA06JSEEP3+2A9NG35Oybb519+4wugnC90It1Z8vXd8uOd+j7'
    b'N6gHEjqGhr+87gzomK4HgghHUtsv3Ys1m1aEuFIzCBHXD4BlNHAt1zlHGhBVy2lgFSkREb+6j8PedGbm8vlm3W7GajiGAFTTcuu6'
    b'1oWmPM1qSzy79fmZwK+iqDwhALRc0G3QDQaP2wZQOxwiPI+VgJPcBj42nJbvyv7n54BCjTwuq4rjalxSGxWjZMV4GTEo7HVCEQ2E'
    b'cfV9e2Y+sC+6vt3p1lATSoBKX44B0x0eUF89n2drrb5fG8NNLoIk7sAP6xj9Ar3acvGnMVk2YAIFFl8kgZwyYGKQ252u7LAoHkj1'
    b'sSMpzjl+HsdZFj+kou8G1GIvsPXZCM+e7Xbr/sS4Pe3UJ6o1uwE0O4GHBzjVq83aYrzdbPWzsJYeIUNAZznQuBsigQACbz6YAwgW'
    b'G1KECYq9eX8OKCHuDLTs8veESKHAXy3qinjG6dSbIMCYtVUsFvn0TIXmrVoR9hZ4IT+LJDZLk/HDfeUV+I3LMsrlMteV+Zg94bX8'
    b'hXJnliFiyfnlzAljYUHbdQkC4TlFQUEw47hlvAR/8tN6ozRK9M5wvmMlON6S3CLebVpZ05ijLhCQjlcwBfBoAWPT7C/A4k9j/I2V'
    b'vcWwow3Y3Hi9Ma8LumrgXPhXoDyJq+MImkcP9sCQCC8Pwt2D8MoN42jvVrS5ZISP+keHe+Gdp8bRN3vRE7BZtzeG15ejzb4RfnUv'
    b'vLYmO372zdHhJ9HG0/D2hhHuPoquPAxXlsOVnaIxXN/gcMDiXY5urkV9gHPr8OhgKdo8MKBPeOdQAXz0cDfc7w/XBzTi84Nw+2EM'
    b'zdSWzbhZsrGyOpCADdeBtbmxwOQNPvCpBsVzzhvEta9qvFxQ+VwbQNZXWUzAjDEkANM34QzJL0DjzDALzODOqz0TvNGFEyMVVDYS'
    b'nZmNVjBh154BKN0eBJytAoIr5GnVXLxA580D2Do2PyBytP/U1Gf0SM0JVkTRfxbEAAFBukSTqVkvVxTF9m+nzp56+y1NjhcZFCuh'
    b'oAAAwM3zKQSN49aUADm+Pv4WKBQXR5ia8BQ+Wg5//wksVKLChhfMo70NUyHmmP0F8YZ3l6O7S+HdT4C4AIDcU9y723tH3xwIugTy'
    b'Xl4Gkl2C7pwQzQJMBbMjiQPhPeoPP19WiBcpVPYHKt8BgowG94AurxG5LgmEmQREXKPBUppeEXGV+bhw4StQMA7vw4QKM8LkkkX6'
    b'TwFjxDTcPwCMgDCuHO1vC1zYGoera+HKveH6fbECscBP+7xjBsa3lmihfLNoybei9UF6GaPExegTiDYP+QYi4hqqKCZuapu9vhX1'
    b'tzkaR09WcY0Mk/Dq4LnYK6cY3thD4Pww1wHc8oC8I3Uq6SdpVqDnzsIfihWQC5I03qtmtNGPvnoG/i0u6YuD8OoePEfr/XBrgO21'
    b'quJuIoRjP7FqSIU7fUARht96Ct2M8NImDuM/QIiGD2D7DrFtgCf9vGYYWqsi6Jd/UstcBOz9uW5rHp+FRZuwY9FubaPhrvEuGHzQ'
    b'7jHDj+nj2O7zpEWAOtITBoaqldvFoAfG2LjFetTdBjgeZ2hHz86g/TlVVC1AZAgcYiVtyp7res/1NYRz4XG72Wy3eqZqM+v+goA7'
    b'15ydc713PHem6TN5Sxi/ShMWG4g7PVFbGxpOpPE6WYJhx1/l/dCv4I8FDoT/7egWFUArcfAAAbYHwYP+FTNDSwI7zaIVTMcZAIlh'
    b'5SHx604fxJHBJefRg2coFzaB2oE195aA40l4fHwdCDS6vaowGlfakqMQw14B9qNjEUsB5GsoEcKvD5EHT//qHWRyU64S+9jGG2+9'
    b'xQRgW7QR/xE2sTQCZDSRaqZNX7FADhAmjr78EM2G4Y1n0UdLaBQM1+8dfTtAwRd+vUTC46u98MZ95Ada8cbO0f4zsa7hlSfR3XUc'
    b'Ft3cDX+/ayDbPhkI02PvL/QKxcJWBmKLMYEiL4gwVIJMGY0BObzuec7FfOm4hVzTyo/HRw+q2sgL5jK6DWQxK5M1SKU2WqDXrdjp'
    b'6gmfi1AB+kTuDOag+1y3Vbc4BsCFYHcbKVO/7VwQHgw85kHVs/4JynQuWPr2Azl9/BlaelIfYyfg83gvpuJHRi3MFDQnku1IRUAd'
    b'zgWmw1Hd8xMC6Rzd/HPeLGgilxAsAuO7F95uEG4wxCKbEMj5T7vR1ppOXuHejXBpVVcifBX0Pzt2oA/AEIidVPjXT4/21obrBwwm'
    b'qKSttejBAVHuyj3UrwA3uvwU1d8LUEmSdC/vRnf7ZB6v3Dva74NehEFG9Gg9+ngVJ41JE1HavKrZGftPgVk4lSJ2wHOA3dHDPyMr'
    b'XkZErpGtfWkToAMdAwCyD4abu8CpAB65nO/WlTtR/xvahDT2mUGgOPzR9H/m+kFCaQSe0+z8zKmPEM3dc653rumeJ2dtDCUr/NPo'
    b'qD4IqRwR97B0F4y94+EStKRnOh1TNY9SKi3pYpkpcRWfxfB3T6N92lUmUDhh8MMBZwONI9ToO9ewGUlhby/68pI4HM4K0Zdr4f4h'
    b'ULTYC7Butu4wUqQJCapisIVP+tGVxyTINreju9fY2agiipFxtPlwuLUs3Z2d6MvtF5VQqY2rB/G+aVEtfqqazmdxIWEOqGC8hu5p'
    b'td2ZOafT9Nvo99Aosf/gdIRbG+HVneGnu+E2YLszvHJINiFZh0ZpfJxrhujqUzISV23j7Om3332TOPjuavjZtuBq5KD0JqONx5gC'
    b'QEa3bigbIpAAHwJOHbeeGcnG8Z/gKNQMt/fAGCaGgzP9Ag5lfVU/UKbD9OmyTHiFD2jHWGySfjc7syebwVTR6868Pj9jY+YA3XBh'
    b'ZrCeceMZ6qbwRjIJQEDJkMpID3Ag9Jo6jinTVYyiGg7jhCBPDyTwcP0WrO27x0cP10CCHD1Yiv60abz+6ze4PMnzrSgG3ZPNC249'
    b'fxzF9t8+vg57FM+jvbVo37/dIQYj6Mh74W1ymUioXYIjQCPgBWRTUrLGqOc5taKXyz0P5NQrA+AY8m7YacKcYO2jwyBOmXs1S4IC'
    b'hEMQz8y85Y9X6Y1AHUgT5xl+uBRe3hB0xciJ+yaCagc6O5Pw2P6exVojjPc2OoinKVCcZ3GLM/OdhCwmu7cs34oIOxetygveooeK'
    b'KBVaXqgHE5obBwZ1YyKDlU0b7OsJZC/TBqk8garOXBwR4CtXBeWBwZGKjZMBL5wLr1zhFjwIHPrLHAexCrA4uKqws2HysMTzYVps'
    b'bI3iGtC1XEllPPKKWpoyhx9dZes2zAlFp4DxwjauGofpLUuJKpYr02Dljznwjy5jp4Fmy1pgDrrYxvmup7crsUoeKCxhT543VWik'
    b'B45OkOfpJp4uTBinQZOi8gpIvkFtWD8Ahd1hAxNGo9Nqvd5yPBTyCKLogla/iINeQmWO5/MSOQmJYefnMDskBseOyxQGClC+CPHN'
    b'GPJkSURVtu4w94T8e+YrGKAGox2y+UFuRF/cH4IhhnYf+sNgZ149FJFH/AOqgwcOUdSQA0RC4UMtrMBjNTJmOVxZ4jJDiIit3eGg'
    b'H22gAESF9TL4DUzf/C/KjZMliijsPww/vWWUQM2Tjl9by1BEqIpo65De2pzapA6mTScFi1Rh8WyjaZjJHcW8li9OQYAqUmpOjPnu'
    b'MRJlnnowgqmUpkwjz9C0gHrNlJGUm6w3z1Um60FFJhAnj8GvyXq9MukHXrczC29ockodshZj0m/D4VbAd+UJVCn+X6M8KXut5mFz'
    b'k37PUXOcQCJmBR27jW3EPFeABhoK3SqAQx3/AdxyuhLgZNnxz4NEAOxbCkjiAx8TwowjTJCzKG1R1H6xB6KcAs9EMqZN+53uyA9Y'
    b'9CKmpCXVWxIVHjTpnvcVdhWHUmWnYqPFC3ryGHOmA3SmGx3LZp6xaBY+NjaXlD2s6RLDPdesu50Zt8yyyyZLG5q2+VPhbF0l2xI0'
    b'OEWimC+/sjG8OYi5gZQVWJNXBNvQvmCAbQ/k/ZQphSqVB1RNsQUiDot6YeUhYB6t7ABQzikYi1KjEPF71hyPP1kyazYVG0gMuR4e'
    b'GOo6ON6giShUrZQI9CqxLBZLWJIOJGiuw9tgbhvRgwG4huED5u+DzY8iQ0Y/o+UN4FcyR6WyluERinvGrB9HGfYG0QBslgGOQ2nV'
    b'F1KJK/i7O0cPnsbcP3msV8npZ4gVNUyLj5bDatKcgkIpizLLAhxlTloJ074ZnIHd57U+DBUi2vwCESwBWQS1VY1/qlNzW1ahUjt7'
    b'3nQPWGeQepeg8Vm343oA6T+FlczxFTmDKV5aYeodkd6FQWkMb8GZI8kyoxPZXSV/tN+AKuHciTK2BnGAP5MDktQmAQufBIxknD9h'
    b'NyNLMBrGHzWbL8ROwUMGTGIKi0ECjjZXKbSFTqSyAopcPOqHd4BmSWQl+OPM22/gpKiNSqQA95bQMv3iEIRfeHuT8yTOIYhf24eY'
    b'S8aLPyUW2T3AEMNGX866PECq3/oozuUpG4I2MoxK+nJxJg+eoluHekJF3T5+TpRuvKSME7u0zZw1meyIRfWI2CIxoi5CCBQFfp70'
    b'KepDM3/3WMhLqQqGl3aPHqySRgAuv38Qey60lM1BtLIr0wmqKZ/0Jg/IcPn8gMTv5ztyXQfkGIDsWcNtQ08Yow4k98hpAYnz+R2a'
    b'ayfD92cyhpJliUIYph1toTUmxENBZx2l8EVzOTBy03J6PWB7YRVTTt+3Ddfzul7C9+ixPlllI0q8s4olUSj9axj3fHsaSyJJbjVd'
    b'n4O3FKtVGbnAqgIWcRwC0CLhankgs00T0tGyqPKq2ZlPl370nKZX5oNlsuBEArhYHpVg4AiAKNuwCAPbbI6kHXQmxu2gB/808KkB'
    b'T4sqSDlylo+0cGNqslBC2jm6z4uJWTk0VSXRK1d6VToaSsb0wKIo9HgaoUe5CDQ9pM+kuSh83JgjAGD9wTRCAO+lZ43lHXx28Ble'
    b'xQtxOBrgvYxNx884XL4qKa9KNUtUICyqhbrkk73FjdsFD/Ritw1O58o91NNbfeAy0zb8i37gtoFoZ8BD3e8PP36IjaCbgmYDrF1w'
    b'yw4fDm/d4E6orOdFLcKmx6g5P2jPrc/PuPl80A2cln0O9oCeCufsceuYVvKZLFAVEc18ggEaTrvZauoMYP9zvWqFHcBGQE6ojnSn'
    b'7ZFOcS3lFqKmL//d7q6WOHhJbAOrVULHxJJbw6qV0Kyo1pKeDafrcsoNJxiyM+9WdOZnyvHywKrAvhY2x2kWMessn9VipUochJXl'
    b'URAd+mUumIAn/XxMmol6CafzgVsvU5oHi8HaeTGhnWe2k2DVGlBXYsenL55lsRqaj+wvFp6oSP5WuLooiwFl+CK5feC7c5gEjEQp'
    b'2JJA/eyZWglWo2SlRuNuvuBwBy3KlAO5oC3YbpRs6Gfj+JOlCQID09JvsP5YAwIShL2YjJiwkWMOf9B3nvK874DURF5L72Be7jWP'
    b'fyEfacSgEDSyF2boOvVROy3NQWTMUWCQX58PRixUXwq4uUHTaenJE86r/N0boLe8bouB87XR024AJPLvzWDu7Byr3+e7wWmHRc9A'
    b'6HFQVWqoFbtec7bZcVpwFkbqZc/12iAD6ug6xCKQGCquh6C4BW3GRRtT1CmR0mhiGIv1kDorLj5jwgJHonbi3UgMlcvJ01EVvSAA'
    b'gHiOQlkxLcjihAU4b5Si6MTAIxB8BX5hqh2moobeJDWgZoxBG/Qu6L3K3tEY+MUGJO0BgUE6CxxjucDIT2BTlmOE7hHEzpAEJcnQ'
    b'rDiixeEtU9MTjorBD8yMH+1v27IejyU8uUuMabCBLCNSkuEUN9/7i1qtxzJkaKqyVFjU36IiA3DzVzakaU4xObPA6VBLBvOqG8r9'
    b'JigXeuzvy+AEumbcF1Hs8PDze1hjpdUr8IlIOnP6LZjRoxvRo40YmojxqQli8HbCr7410Hs7evAs+mIPnQ1gYkxL0/HHpQxYtkQ0'
    b'wCoZbkMr2fIyy0pnMODxAAxbZiWJFE2TqO0lTkn6/Kwx5Xxn8AK9LTMRq3NbLLNHOfGWSlQMXOzFvxDMkcEGRUg59aQcEFC+P2GM'
    b'LDjW0wpn4qBl7MNFnx2kc3eM4MKVJ0auwOodwLYHqwgQsgq5/xKNrAiCNSZTfMKvxTRYLpH/whCn6j8m3H+kjFxWZkyMO3p8GO2v'
    b'/SOJsdyJFEFxrULxWTctgBOiB5MSlTLmJ6aciemUUud1mSqLCcCxgqvhcojj+BpYGFeNb8tRTFXodldm+iJbs/ygYLWiUzJC1sNP'
    b'Pzl6vG1Q5Jr3ZJaGekxq2JrHsjPD17lChkL8Jwexc9F2P3pwYEjEE6kSGQHJ2cwwBV1rBx7eDZOm8/cDUqPeEhD7EyefbLqAkR0N'
    b'59e/ytWcAAK8xa1p7rAq9rSdY1jk9GphsGVZkC+HwgC2faxRytkCcR4fhqNjoW580wftxWgw3LsfrYi8khaiJp33+VMs7qCSmUTY'
    b'L6eH/cS9OL54FFiNcqXaYFF9WBR6Xg3M2DU45bBUYqdcUVndqlkZ6IX7fRHfPlnCMBzfhheJcl/KXGnY38kOfUu9dA+kyhKfSE+D'
    b'yRpdI7pJ6fD0dsb1KVi6snNNVPExaJexkve6Eg3UBsO7PsloLRGBRPfgCZoSrGyPNWN4C20LDK5d3kNrggf41JrjjKg6+i8JkoGm'
    b'FM2gGJdEk0orhns3jv56g8KK6/24LFoPkybKh7f+AdpBD4kRDyjOv496eKAX8xWZJATv0LAZFQROh8DXB+H9vXTYNxXvZWQraIIR'
    b'iUoTtJ8fpsKUenVAp1PW/KmcZvgnevPbAWX1ckI1h4Lryg6cJo7rfzMcrOOhH2DN1PDmcvTFfXZyJIbIims5wWndhBGXEqgQAOsE'
    b'5BWGxCUGyvSl3c1kmXKZ5iFPkIc0hE+f4RUmVW41Zc8i5iqK5CRVUmagV06uh1C4UK5c4C0wpx5KkZN6U1h7GoCMduuFnHEMdKJX'
    b'pHDYRO5vSzcUM8OyyTZmffL0jGFGuVGJ20fBxZ7rJxmTGvGU1MNmGQ1mwG1swzEikTMOTXdFM+g2s/BkdVhCJlK1/yaWbu6GW0o+'
    b'PsGp1Zw2MJfcbGYBIRMmk5v0O8czmem1xIvQ06bISLdkgTUHB40JvtW2QohltC3RygK5k8i+EtiYOUVeVUWK5JkqgUntcNtzay38'
    b'4yqrT9yFXUNtcP9AzMcyEcpbzQMD+kBRARYwGtoMYTohmosXXUU3sTOJlI1vY0QzZALGwjFLVlb9es6z+YRDjTlK/lyTaXct9KPx'
    b'kVLKCMT9617P9d5wfDdv/cAcvQwH8Z69qXxpfPzVNhX+y0bLknK8ZBXMl00M/2IZiriQn871Jy+AYcVXExmXMxBtyRjF55F/xClL'
    b'N55Tk1RwIjZwa0M39sKrN0R1TVp3CY7QuE7YcrlkDYCQrqP4QxtBqXVoOlkCvhEHHa+DEydbDnLw6hIGNGAVlAxVQ21UWceEg843'
    b'uMAlRVuHX/23QQXnIC8oa4/3tW4t6Tcj2P0jYRiGX/9VqbHlCTkySSicgju5t6SkSAX6ur00UOqSlOoEYeWwRfJQBC08na7MDBTy'
    b'1H1SC2GML0N1xMwwKvynJumfEwgcna/3MXzzLisW5nTag56tsZZzsTsfIGlIAtVCSCjBYN1aBxGcOpBiVI0FEVF82o++ZNdD19ae'
    b'Q75SoOcwHrAl6AqNJTT9ZJAMg1iSiehtzVa2OqZOtXxGW4dQNncOKViE1+z2++H2HcGHOoGi/S5mB6Q+ZDbl40MgdsqUX1uji3u8'
    b'DH1V0s3yBr+BEF7fQZy1mw28E+1ZXyc1UZiiB+kITBbhicDF8NLBDywVSGfYWYbuu8csKacG5aicQT0WdidjG3wWwAY3QE38pUaq'
    b'R6aNTFzPZARGRfXagZGoFDl1tPZv7hrRjrxxoVRFsTIpUIDA/KKzECOkzeiGAFm9VHKCNy3WyXvJYuRReflY0hckNxUapQL4BwUy'
    b'lrI/TSHvUr7JAYF+FAW+NouL01O9CfzsXDxVX0xWC3fnvRk361sVttGb6wZdPzMtIa776i47u5t8Cq/oUApUfEdJKGY2mbxqTdYp'
    b'9UbXqIGZNrBP2/jXykj2/AzQV/KqYnF0J5Fql+hCIqh/+CuXLi4jJjUrKzPAPHPQwa8jBD36RgI9N/B5McvxUKavmsztwKI24XZg'
    b'tU/K7TBrwquoejZMRyb1uI2FV/CH8JwYX4zxUwq0U1/ZSDka7LaYvMV+Rvk6g021XfTpAPU13w++Q/y13F9ywdTPOLBp4ESgF59s'
    b'yshLyFOGGfSoQr6BV3Im9FcN9iropEpY2X4CTEZjyq3xE7EoxxOikgiWsl3Ac2WdFOx5lbM/oVMf7fn7kuTU6+n4JQ6lEAPD72xl'
    b'6WoS4QZgGlt4hIIWKI8t0Bl1rOlIuD/fbjv0wRwBZ1bCUXvzfswFU2pClDcwVaHML9iKbc8CQcjInnLn4q6iziSh1QOH7jAuZFQe'
    b'UAkPndCL1fAQLDrLpFjIv2cb7+uf3ZAfbpv2XY9l+OL8M/ha4J+DNOLFJHCYIumXLPdJO7kLnQkBlIcybf6tsQn+yTHxWmallW3R'
    b'IrbsExwcMx+cApHn4g2NnpyBUZfauZfs3NGTrPEUZ5zALSfnOEaTC8BaFwH5GJ9UA3jedT74OWsvx2MnxTy8pqusdJtCvp5ARtY9'
    b'NB7UGF0exqrD+CD8nE/gfOA6552LZdNExAMgwLKsVqM7rLwiI1WX8gtAryyiJ1jOxB/xa054KSt+14vfdRICp930fbd+dq7rBfBP'
    b'UI433u+23ZiqZJhEkep09URSHK8ty58jeXwOuopJOUU2a0oCTCwbtWi8rTFhgjBNoEYfCVE/KUieT8a3AZl1Iiwz+hQCi1jGJYWX'
    b'NvllJLYSNJdXdsi2QphZnz5Q88sT/ygi9BkXaTMeGGAKQg/9wrcVz/ii84FNHN+rZO4b2avr/eiLG0qhL1qpf7ikXp7M+FaMopHq'
    b'QMZ+WX6aL3Gs4zVbCC72dZLvHpuFUZ1LSueSUubECH80MQgs2Kcx1O+IEBuk7x/Kkve968I4hYHyera8tMhT7jF/UCvdzdM+EJJx'
    b'QuoBKfhpt3ZGzxSILLr8nkC8kiRSPXGdc9RtHXkLkH1eaiHJZaxs5MFyHHmK0/88YBHe2WYbSolf9vkuDN0IIYhxGjuODWD0a9SQ'
    b'WITioMyMv6YyeLHYqGt88jKXuKMfzMypl+aqZsY1p7tbwy0si4zlv7jtJiRarO/jWEC6np3uMz4f2EujoSWjRFnQGp0XRC1jlfjR'
    b'gXsjQSURY6ASX8dzmmD4UlSRbyyzPqos1yzsQ6zSkxuuv9K+OJRsBdaVLeweRbOOsUk1e0xZY/oUI36ikefVm1hxgBle/ls6avgm'
    b'zh+Lb0/CHpCZbf5t6QZnzFo6eOrW30zcEmKt8YUgGZGjUBRI2Og2fqxGjVcdGFl9ScjAyQ5u6Nck0Nln8h55BqS1Kh6EcCH/OFzb'
    b'MHIFbp6waotNEY82Tv2cvrWk3KcBwdHfHn64SQELBT0R/COECP/nFPuLSxw828euE4GzJvON8T0NsSUPloeDQ5PFKBnhYBct3q6G'
    b'g7JQE/tqJVmbGRlEjErlKPcHbCNf5W7FOSJH7ctYln2OuwSMDvmvqXPMHaDGCaIO5RVzAJR3tay02rv4IVNBMBRzUC58xakMcbVM'
    b'XGD4w0fhnUGcumGxods8sJy+SabCMxNbaqr3YpjsxS5SuPCmmh1vYOLcMlNIcc4keYVs0I+2dhUCS0pFPegcny+/mKFcfblGVAx7'
    b'S48rLEilpUB4diS2hvAi+vMSIpoyIO+EKCbha4mvW1tcnqFjRoIrQ5SpLrUmzYrFYuyhMUC+/T4A8Isd1TyR5g5IOcIotnLADytA'
    b'c2cyPclUTlTc5HMF6EJMb+AX/g5vW/KC6EQup9mCGXDSXzRm5GxlSkKOWhu/dStvSyptKA0fH4Z/fEK5dLrBD5CR5lFzraopspWl'
    b'8E97ksSW4t7M9JVpA0o0pgVjriAMlEKOZB8agSjbs2SUJMHnSyvVUEY7Klq/xbDPspiVDmiYClqSzKPsw4sZ/AMFos5Tsp0ViixH'
    b'Tw5JRP/fEos3ixNk+RWKaPOwNyh59lkdvNclP6GWrCqh8jJiGvq+5PX4g3TxZ+C+eyxkAH6p6vG9aP0ZuQVfPRMpsjv0JRZR8XT3'
    b'd2I4u4U6ihdl2NW94LR7LeA+vBwgPjSsfzZbLRgAex87EmNhkDOduW/W/bJC8MmLR+qnpkSRgGB8GoC3EVnylRHJOLE10wNM4qcC'
    b'UXwN9OmmZEVgsz45Df/oBYHGiKlTlguHXCQLht1FF+aNeCWUmepuSuEiOo1yvCgbO6p3wvOyJTLCPpziOgivtLBrybV0qEeulckN'
    b'OmAmQ4UkfTFmZWYEbgFXdMw6SjHwsUw+05Qfm0Hcm+bf/1TtS5ZYYqwsPB9hVdFNZ5ZpfPA//NOByWIsYLxn17QiK1XOKbeqKVf6'
    b'DTjbe+RYb9MF6PD25oikvuYDzcx7+IlLIY99t0UVJ2PyGjtTxsp9cO5R7IsycNmHWJryQt89Vsre2MA4U8TMlOxr7rw4iyVjEika'
    b'jmmB95EXJ3UDu6DYTgVVuxSkjKhiANzGODmwqdecnQuSOgZE0jIcBkhSZVADBzVo0HksW0XjSNVDcpBIDBlKngaLGih2Kyqp7VSm'
    b'CAOcixbdz/x/UEsDBBQAAAAIAAAAIVwLafrp0BkAAGdCAAATAAAAYW5hbHlzaXMtZXhwbGFpbi5qc61bbXMbx5H+nl8x3lQMIFiB'
    b'kp2ru1AEVYoj36kuslWWK1dXKBRrBSzEjUEAt7ukpChMQRKkokXyTFqCBEmgDF4oi3LoC0xSFFhhkir/lPgbdvEfrrtnZncGAGXf'
    b'1X2RsLvz0tPTL08/M0wmUyw7zW78iDFj3rOZ57tOwTdOw3OhWvF8ZnsFq2azLFuwyvM2tr0ETSpXkvScyrh2rWwV7ORE7u2paSOR'
    b'n7hissIstkvioDDs28ak8bY1VzttmMYU/i77+HMaf17BnwkjAT//Y75K7xP4/sfv/vy0Ad0XU7nCbD51+kfwuzRfKfhOtcK8slO0'
    b'k77jl20TpfTtiu+lGJ/Otf15t8ISU57NWxct3zrhWCeoV9ZIpKljOmFMT82+Ox09Tk3QkxwOX4gRphOojUVNBN+6XLaTZeuyXUYR'
    b'yvNzFc9kbvXqqBzUlFkuiEDtUQT6QSL4s7ZVhP9cmpvGycxZtWQhOw1dZ5lXqNZAavhkYAsUy5+dTqQyv6k6lWQikUrTbIzhB3ca'
    b'v/IBL1eL16EHikQDJnNc2kwmU7DLZS+fohncaWUWaIyzCOn4THJ8sAfsRmMtUNcifFygZkVNIC7J8BuSB/5HbYzT6JxtefOuPYfK'
    b'T3p2xau6H81XzJJtgR5tqVVukzfEW8+sudXifMH3FsFArzqVYvVq5qN/fnfm0rkPLn340WmlC9cttJJdMyVofr5StK8lS9npUuYT'
    b'+3o2mxVf8Smldr/iVudrHnTP5fJmLp832eXrv+YOwSr2VXYBtCI6RLJnnCLMUnXPWYXZZNIpmg6o/IZQJx/Wta7CAHIROaeYz3FB'
    b'86dFO6fEkm99MD932XYzjve+U3F8OwndUilhYae1AYWTMt4DG2b86vvONbuYfDeV0tv67jxsfVYRmN7knGhyvuocvc5navPerPB6'
    b'TTqhicys5YnPKamdjGf7/J0pFBd1lS2uyBYpbR5HNFzUtsGbtVy7iNsAZixGyMNOln1YbDJnwpY6BZtsW/zM2Au2ez1JK8lO03+Z'
    b'sl254s+mUkKSDKzeh96WaRVAxsvm5QIOcLmQO5UXbU9YygP73e8YfDypfjypfrROXNakroIIZauGqib5IWbCftvJpDc/Z2pCw4u0'
    b'eIznM0+K0URIucG3xeSDmWL0xVGXAruCgbwLtlXBgI02LdwI9w0eM55vub73b44/mzR+YbmuXZ752J6r2S55wYwRWRkzgm43+GI/'
    b'3KizcKkVvqgHz49YcOcw3NgP7j1g/b298NmdYHkpWN7KMHjJ+q92+t1GuNFiYWs7+KyBrXjPfrfO+r2lQavJwuZS2D4KNtssfHgU'
    b'vFgKbkHzZy022FiD8aEtg8bBvc6g2cL+wfJ22GjHExmnj13NhWq5eOxa+Oy4lmD5b2GzAXMuxfKRzI9gqQ0WHB6FzUfhvVdyZVLu'
    b'eEmd9uDzJTZYbwcv9/m69+j9Zrf/DR9jbz98tMPCrVVdam4bRcivrlPD/cLwIsPDv1RrILm6gElj0OoNVo9o8KdrwR9WUI9iVx6t'
    b'seD+VvhwH971e12QqkHvtnvBzjH7oyyBRoMmr/q9TxXBcfs662Hnptii0YWYQtr3nXIZLGzmY2cO5HzDLkdC0m6udln/m17wJci7'
    b'3MbZFAmjnUBT+LKBEgfLO8EGGgVomoUHL8MXDdERFhJ9XcK+uKHxrkVyXrCuzZyv/Ian9ZlLNdsuSnHRnEfEBUHDZ8/BCjrB8/3+'
    b'7gqouw7ys6DxB+4IbWnid1dBBkV+aWEg4TeN8EmX9EyN3mgZUtCz4NPWFXvmF1bhk5mLkK08soDw3tbg5k7wvEVbv7wVbqwIAyQh'
    b'ooWEW/XgsDFodljQRKGf4vSDzz7tv+6gxYTN5oiqY3fu73VY2Hj2fUas6vTSVccvzM58CFIr0o7TAXhwfw9tE/yYBm02xTsyj0aL'
    b'zGMJ5aYlvWoHK6DoZjPoPFdlpt0no7i5EdyCVYGZd15RF2r7g0R/rwyodOa9ctWzpene2gkP2iTyMsSZdYg7wp2iHUU7/OOAx4s3'
    b'WnBjC/aABZ89hnEicbgVP1uD3hjdwlv7Aww/IxbLc58W9tVIkYNwl8dUYwRfbQerPXJoEYmaaLdtUkXjG7Ln2KNf7QQHkV2E3R7s'
    b'NbYPe5thp9nvfj4UWimdTEyw96pzNcg1rFopX4e4NVcr2z5Ab8s7IVBbkaBvhn1QZc5cbd6HFxyJFKwKK7gAqgABszkLrCSjgT58'
    b'A5HjouUAWJmv6DBP4qJx2C4jP+ogj4sGHVyBvwj6CuyVvAE/rII/b5UnXQXuAIqEQIBv8Ae+ANw0qaKyxRgsCLAB681Owz8ZhFgc'
    b'YwyhtJQOIKvVopeVAmqjvIXDcLFEF2jCaqAS/gQQkiVltihB8GLVEhs7kjJQKkolSncUAjuTMHELnkHxJSngrWyWz0NPKaqwnMq8'
    b'fTpqroIx2Rb1IIHYAql7AfA0DQqfQKkpAWdOa7O+hetES+ajTeNjhv9OkQ6yN3AMk88iMM+iHGPxR/G/wk2k3nQoVAK1VF0veWOu'
    b'WoQiKK4vnDmIs/ij6HhQyF4/zwHVgmNfXdStseS48G+W0QgZMHNAjValYAP2M1nFmrOzvFROUsMMFVEpk82DLehf8I1mG8cAOpzr'
    b'mKIIx9GGsK9ZaA8RxASh1M8k8wcgI0KMog+xebcLHg9wCwKnAYVradIInrWD1a3BZztBZwkTzb0efJgr1yaNC7+6aCzm4jKBRtPG'
    b'p03M6u4ctdcE/a3tVt+b96ulkl55zELamAXMBjZzUnNpC1mJrNrvDDPCh+sY68LWVrD8CpFOePsmBDIK9+trFFmb9zBFQ/SGZAiR'
    b'sDO4vWGwSej6uNffr8d4AlMyQB/QhhIGMbnDpwMYYPcwPNzWIJvtuiA07Ey1ogkmbBLE6+/Wwy83RJZ7/xTBQg4lBje7QiaKx3vb'
    b'kAsUeEli0aZQ+qVVUsNvuoBAgg4sd4sFB0vBF58S5rl7P9xbMzE/oaz8Q4zWgltHFOi5OLogwd3Pw2ZrOOMw0FCSNjNScn/vSAxM'
    b'qSVcWSXtNI5wbe/8DFINpNZ1ZqQVz00b+JoUiRM+1mZitA1GKiYWjCEQDZmr3QgPW8Fegzb2dpu0AbkJQABu9qO7ABNMuUXKtoH2'
    b'DhvhvddYLyBIpL2GRLeNZQoiHFDYYWdMvlX3V3AA5yKXEs4V7W8Cs/3gUUtsMC4QVJJIi3bge+kEPKKfpxMkMDfXuMWpfFwxphOY'
    b'rh/L7dNbndJaIexDufniUbWfM1wqWMwm6QiMn4Uv1rFOUtI9xzAPCSFFS05EG55gmr0SlohV2kAwGD4iMyTUMGQV2kQkw73nuE+q'
    b'ze8Qdn64DTKEmyuKDKrarYp31XazialimRXKludlDcc6Uas6EPuM6amiswD/+NPhH47CJzDLXh12cWoC3kwVi9NTnu9WK1emE2mM'
    b'xKD+b1+zwZ1VHsdApVEAJF5Pto2oM6+GOCWa9OrsdeTBhupnHr2xik7rJkJjwgjTIE4R/wFRlcEjyVtbYIlYboUbvUQ6GUeOM4nE'
    b'ZIINnjbAaTldNrIsioOK8MeIrMSmcVLBv+XphJ44kO6U9K4HWZv+l2zGGcD3/mxmzqkkM5kM/wYC/r1+P5HmX6xr2hdh92hWYHXB'
    b'5gZ568aKNqlrVSDpAmKEeXnu4ziNj0LgIeecMUKocDptYWfGpHzmFmiYmqTkHwmTL0cMlMqnRmbFKTl/bAi/5aEMbV1UJbdaUBuP'
    b'2HlUNSSmaiPmFm2LHowErRA5tuDTdKem8JlIi6wfmQ0GBeGQkSRCYhnqQNDHDxRvSidF5DgDEaq1RAGPCu43xKY4z/z/hKdBc7v/'
    b'Zx5dHykBFuybG3Yt9gzOoRs8lqp1LPdwkWK4Qlmw+wCSgmHmDB5sDNOIVB3RNzQEfnnVDu9+AV/ATqmEvA+/DYT1wu4U1rw2jVgI'
    b'hoJ8g6UzlapR0Sci4N0VShl3lsMXPZhtLfhyp3+4gjgD8k3/1drg4ZKaxUdC5L7UizAuEhq2Pf4u0/KL/4RkGay2oqlbS6AgIiOG'
    b'wALpcqhgOLcAlg2YNGso1Bh+iMG+luO87GhhJT/pZHHJsctQwCDvinz3JdtP5qKAaBoqAwQboBMtkhIw8qk8OTpy7dMaEa9y8Bhh'
    b'h6hqrC6zOUIYVA3QL14S8BGp/MkJmB1BeXwNVWAqZcaV0RnRSFn4r89fOv/hB1FFmeO98hmX4mhqMsE3NGFGiAVbYHF0JsF3MBG3'
    b'YaAhriwSDNYluXheLOaidTt4+PBhKVkCrSgkfSo/tPhCtexl9SFlPSGqDHDpJPilfEkFRjqRSkQDabYhw9/up8FX22BPCisBdkcQ'
    b'IvZFGRwNE11FRArJMcRRQb4REWsYHSY0dBipMSGJCgjsvU0ZNDeOwBfBo5CI4vQGYXQe+wYra+D0BEZuqz4nnBj7P7qLPUfbd59S'
    b'uH+4DjIjjiXJ+Gwg/9fBVy+HHBFb39oJNusxLaIFsDiEjTi8sibhwhi64gBFwBRh160deOSrFLIadEQHe543XTVU8WCFWG+7h5FH'
    b'iowZjAIEyBd8GfNPGnXGcXiw+kBUPPHr8GEPxDJVAh6qqmcYwtfDJy9hHzhXRQEWA9k6TRYiFMSYCNldiXycjl2pE3TnTByHARTL'
    b'Dh6AdgfNfVm44fRbDUSm99uCERs8hs3qIUU1AtLVgLeo5HXftZzK+5ZTzsrKPVOCpxO8UC9U5wFAZvya/lyqnB4e4uOqbylj+Ph4'
    b'Qj/NUxkM0VMWrsPupZeoqH9e9iEt34UkcDNY43C5+zJc3tDQxaD5GFYdeSEi8B4Ldg4ARsniDqxgCW38ptKKdxMuiA4Z7C6FD17i'
    b'IQZxumCGvc2hTIVy8eoQHAgMWGIg7tW8YuSWRJQzF/lNBay+6joOoa4YDenFiskGAA7AuHCbuZ0iQ7nEFfKgSwbWaUJBIUt5tYDU'
    b'fFBD0ZTMaTWiokyk450liEIpfky1zF1PlI0R0oksK+qLnooBsvtXddGdZtCti9OU4NZ/80XGZTeMlHznp9FgE0lFqOhtKqUkAcXn'
    b'eUiUtIAgxWE/ebTUQBYD/waHbPR3X1I8FttUH96VBnkdP7gD3YfLHaWW45yC2HocEBc0ov5J7eYBmOzTRnh3FYNeVBfTmUOrAcGU'
    b'wka84aowwfMOTbp9FHbqYs9hcSbrv+4JzEfnMapZ8rOpOErv43YM2aVqBfIwZ68Th0c1lnBHRiDvjaH3MuDPBTt50nw3JbNvbij9'
    b'miXAImXfOnsx2sKfDdUe8Xhx/YFx7+GWSJZkmJyQlxE3ioVtDBLBblMLEm8qT4cqekwMz3uSQMEC4nUPYzQGkvU1ft5zJING+Ggf'
    b'jZerLrh5BFBXMgCKoYlTh5Y8VYpcIHn2YoqO/rQNErX/i4ao23G3jq2hjsm2Mtdyde1FmzwsAUy9BoCdSracaA45dpygStO8SQag'
    b'GfXZi3EDTgnus/i8BfJYsHyobl+cQYc2kh9BxSdQTKtsYXfb4e0NQQzQ/gg+Mjq4Gdx9hRuC2/NsR5BPInAJG9kPm0cg0stoh0jP'
    b'dAr11R0c81/PXrjIvquviCMuOhrCMufseTzGggUNGl0ocL6rr9LebVBOPrjJLv7yffaPvz910mSnfv77d94Jv/oLBRC5wvHpWTA6'
    b'CKDB3iXHDoD6CtQD50qI2yEFly0/mTJZzbY+yapkAvWDDwSQs/QUgWVsrE1yddZ20algq7E+NFD4J/uwJIRZzQYgGSOfo9FL5WrV'
    b'TdJAE+Cf4CUQBiE2Q8/HR7AuPEskbIYP0nUg2GMafdHDLy30o+/7SMPkczTPT36m0eS+U4aSiy+IEx7EdQj+iS6i4e2wpJM+BU4M'
    b'QyOzFj76GtmsRHpBiS7phME8/zq2P3HCwStrnuNfn4S+qCB2hmVOpTP/9A8/XZig50l4xj7T6ijvpCKKSLmspUct2DglYIFR/Imw'
    b'Z+wFmNk31skyibMVdYKo6cHW8Ji2wU69Ex72dPBCfeAlIBS8ENDpKfEljg20vcodNxkjeA7AXoKXDA4aeDAOKQBT5EEboSc4weDx'
    b'A6IluPdD0AR1qIk2oR/1h3/uHQM0iMdTCDfaS0O718eXK/YMI1QkkxBIC5hLCHu4hAZdQ4TxiPpDng5UePtTrl+EzhgyNzeGVxwF'
    b'Yb4JFJQE1youQ0hh1HNpHnoA7g2a25Joj2EXwHvcPMDoiAw2uyORRXVzeSGJU7emLSDwZJzt0px0S6sFaHoEM6fJ0MbcYAIzLDr4'
    b'S7YcPcCrzvsefDtf9IbO6wrzrmtX/KwK+01W9cGgxDvPxvEt9/rZ4oIDw103WcW+5mepTca3PV+/qUNhKyvGhYoiLX+WKqY84JUf'
    b'K/HHmj6KD6PYxSzOhFVJPJzJrLLlznn8Uyn+JEdAlgeWW6jO2TG785Yckb39thhg+mRM94j22UR/9y+QhhSMhLjuoEvHSBLvKksj'
    b'wIuYSkKFsFUnpCC5Qj5VWvCUjA+PyIFA6JOe5tCC/V1kdtmzSWwp9XhZh4SMJZTdYkCOsz3bDAVshADIBTuTOEZSQghcWNFdIxIi'
    b'JgcBqmhHhxpjS5GoHB1d2NT3LOwuwfdna2x4OgxXgly3LntiOSlJFTcQiPH6IlJK1FbOndLUQ4h+602bwef4wRJL4nypRcEnAuW4'
    b'DxBNX+4TB/S/WM8xog0LE/uDuFng4WEcZmHNuKMiTRoANRUTUu1HmhlT/qlwJsEm4yJsZA5ZZQt2acwpp6K47oP+3x7I89rD9qi/'
    b'lSoRyz5sDWqr8V45qj316imPjlnJ2cbRUr+hyl8TiTJ0f1lc6RBXaERDuuvrFFMYc0avD6fG8CSUB96btQufSIJEsBy8yKMd2X2E'
    b'JdGtdkTkH8uJqDQjUU2S8EcOLmL8xdHkEOUxctwgTpXUgxvEJhElKCkzzMYjwvJzZoWDIdqFKqg7K2rFdLiEYEdehqOzWxT20oUP'
    b'Pz5HqOjFSnC/Ew2FxTAYRG8UYo+thyK5FZ2C4T2E2kBfsX6Coh+oDR245c1c5AE5Y2RoQ6bejOf81j6hmJCp/M4T7dkId/eH5SCv'
    b'FPd6vLyYKY+YlHhmEIK0oDClCpUovEvcHdY0HWv0Xgtv5iFhudeTl0E2Jb0jMTxXO9df8Cf0KVOYBMHC/XrY7dKuxszuf90BVCez'
    b'AhmBzA1vKIZ8AIrlmHtXYgnFcooRvAbfB2wWrHX6hytnOJqO0bCIhOo58BiTiA++lTqdIpVKQgLee94TtB9ZhUoZqBRfB9tJBkIe'
    b'14kYhuX08qv4tUbu6BaUiEhFwfklTBVvTGByJ1sQR7lq2JtQg3gib46OKjKMCzCvmDx18uRPBYiz3Cu2/5FdsMp4TPIT9OLw9k3i'
    b'Dg5gEoHCxkwvQNjI3LqhCpPi3CqpFTNFpDy8PP2Ek3GcXo1xeNwwyld6ZKKbq8plbhkBn9Ft7ZgUG05cYwA62V46DsGjQFuy3r9y'
    b'5hzfSw79uU10I049Ljz7wdlf/ful85f+L3c4uLrQLJvt/l5j5L7D0OEF/lqR1DE/sKD7LA/IY4LVNgXVpyvh5kp8WIFaVfi+H3bp'
    b'Y9R16kMXa4npiU6e6YgLL9+gD+8P3U/mB0z8FIQXekgOiVvmeHEZkMgBvz9Ot5z4lXkMcZwp53ATc9jXeAINtgTRHCtwIm8kWTvu'
    b'PtMPuo+CiKOBF8JfDh4+H9mCv693OH27I1TBePs330CRVOPtjfBWF8/W4gSrUMxfbUPk5jSvGnQoctMNrvY2XXcYLlmgHiWK+KW+'
    b'THVPpfCbGIMGdzvIqP3lAVUJxE2/WXx5464lKbjByvagQWUNdz+Izpyb5h9kEhlCLpwh++ub9mP0Jg4UzS44WgSPVN3TgEgX/xmr'
    b'e74Rg6ZIEWPupXCqlwJItxkt+bt6fdQw+3ubMBgPVmTn53/J79h1iSLYV44K0YaRtFluh501Qlov6uHdVXH1nWdlMF6FhRThURwE'
    b'S68hdHRfcqnKxRY9Agq2iF+w0PmH9Jg1y4xEJ7bIi8LqtaVzFMJv2sQnfLIuoLWTXnRzras9SvIsSAnkEd4Q529PXqolkciHSy15'
    b'XwRASWeL8OSxIIOF7Y78+6R7o9iCjXOyKCx8+xqprHtb374O95dA//zgRZFIHMLyenmU0qvHDBFhLsHh0Wbw2hk99ofsx7CUAllQ'
    b'f3VjtMSmH0ByAxYhIa6l6D2KD9g/lkkvDkaPnlrKXaf49Alz9otnSDLoEIkcoqnaMni98u32krY05UxFJv19NeRxmmLoYGccpyYS'
    b'6bxftSuFahGyqWRf9XjGTxyikCB25fiQwLWs6h0cr/9NdyhWk3rIQWHfcRXR+uU28RApWFO6dUFU4WELy1ekD7co0z0/4sXQ51vm'
    b'cCjGPCdCQly80H2B8EAcANJfNy3jLeZX4dM13LvPGsiAyij8vdbHN1Pzf4qJouzi49LEw5Qsvy1MpPHNHazuhCPgIm/Lv4WTNGls'
    b'HeNMcMyZJ89pwpqV8046y41MUVYqUYAc0iBlqOHs2O/exAsBMNxQkjxGRSL/j9GUZts4lQjPcnH85CPOTMLgI2WMMGhYMGM1tiOC'
    b'GTGJI7BAUHlEIYkkpxLX3PB2W8EXcv/kFYooVA/hoYf8Og8GQyU+jsbFgP/52bBbsimLzbp2KWvM+n7Nm5yYuHoVsgbxHaUywOCq'
    b'e2XCB09FeO1NXLEr+LeazoI9objvj/1Zxy3OiEuTM1alOmeVr89wqg6gt8F4jZI1Zi6XrconBoD2ctaoVKs1HI9VqiCBDaWQC/Ck'
    b'08TiJTqvo2hDBQ1xD7fxLx9knKNLR1MT1vQPJOwRe6QVuWM2Psb8567VypZTyd4Qf05j6mWDOULXwyCLKfzD+P8BUEsDBBQAAAAI'
    b'AAAAIVwQT/x1EwYAALQSAAAMAAAAYW5hbHlzaXMuY3NzpVjbjqM4EH1vaf8BKRop2Q4ZIORmpNX+x2ofDDaJ1QYj2+kkG/W/bxlz'
    b'MZee6dG8pBNTLpdPnTpV9KIQhHIfl5g/FFPe88XzfJ9hX145RYso26a7IGkXswcu0eIUEEpxt4iLlEq0yHfp6XToVt+Z4FSjRXZM'
    b'T3lkljPBhUTvWC7BoHxbJS8fLxuwzFlJWHn2LtHa/VnVv+g7I7TMqHfZ1r8rwUqtnK8eId6zwPLMShQMHT5vQhI/lRS/oTdKKx9z'
    b'noh3KnMubv5N4grh8nG7UEkHGwEFwlTF8QOdJSPJGQzDoLp/vCwqKcg1034mwFIzUSpfcaERLSr9WA+coAtWS7OgHxWFMKnGjKt/'
    b'REXLf9eeecBZwfToycpbtLkYH9JHVYoSIv7ccAMLWgquOmTi6u4F3hgfSErBSv/GiL6gIKmEqr0gSTnW7J0mFSbGEmUcF9Uy3Ff3'
    b'dbjZv9/WEXxdec5ytIlgeRvBssl1CsgDKUI4VgnOiNek3fJqldjnvsSEXRU6VvckxdnbWYprSdAiyMI4ChLLriyjpUbdfkPBnjo4'
    b'00LCNWdNLQVX1rQBe96ypnBjWGBWjgkAH76GHAMsFNDm16JUCKAr8H0ZHgNz/+jbymtWgnWYy1VNGxehDh/M2bn0GThUSGks9bgO'
    b'vGcOCfQV+4+2Hg419DsDfWx8cFZS/0LZ+aJRuIkTuKgGQFWFM5MwfxPEO1oktZ+bNdtDIdsaXFCS7/Is0fSubR2kmGOoMhsILtWN'
    b'SuCOw41mI9nTbR4kk/B2dXjmiuFxGt5uZx03FfsVcCWtKNbLaD3A1IIatMSLGlhrSAZH/OUR9j64wfTxa23SMJHTXH9O16YOrNVP'
    b'DydQqgOxawm3coDbHONxfoJgnFbr1grIOHzEsQIhujBOZk90KO0oZXsTLSq0NZI2fK5ANowyNOnOw3wPPBlGtd051wg3wXF8j0Mw'
    b'cVuA9HZeodRP5JTcLlACNWMpKJqhoXUDV2AY/pbXgkqWIY3TK8fS/FbW8e3y6EmUcpG9JVbn6mtBPlq6Zjsg7H6M6s7VTqM7fQMB'
    b'kTz029MjFErsWlf4TGthX2RY0a47ddo97KbruZ1uqY+lf+B0pp2M7J3ngKBeztisPu8aJqJhBEAsdS0Ai8d410zQLWg15qeWSq1R'
    b'58eWX87qnqmhCDpwTxkhxKUS8PEnBbFPsqtUsLumFpWzZyIEn29GwOaLcH7TxQwGPfHzfN4sF9lVQWdRLOXUe4qrNhGiaKocbck3'
    b'Jr7IcwUDUVd03WRj2vBvKqJpMF5k2mjXe+u0fCpoTuqMkCWuLISmgF5GQQIzaGaGgxlRdWY0t3OZppB8ooPj9tXEkwqtRYH2E4xG'
    b'w+CVD3+LXlyyiEQkd2llrjPfj7r9f76ODqheqwG/D5OI5kIYtAkjlKCMjbLs3QGs28TZK2eDg6ZXxxMe2xGobt6EZkLiemiDyYlK'
    b'c0/7pPv5OfFGYm+0Ls9GNiC+huc232EQfGtHN9jEcaVgAmi+TFR2nIMvint/9GWIsCZdt2540tN7EcXbOD7aq9fzFTJJSKCmNcsw'
    b'b9YA4W6mBXYarffM33Fe9IViAp8dNnhn5GrQvg+jtrc7TrykgjxqLyO7bgyLAPPD/C7SM/pEjnQ/zp3tqG5A0IebeYFx+ktTVtxq'
    b'iplP17GZ7a2uGEWeCnhD6UMPnD0RWjnIgzPIy3OKl2EYr0/7dXjYr9t3P/ACbxoPOKSfM7btPGozZWSCyhpgtAsCL4Rcf48aGStE'
    b'KUDG/y4oYXjZ69ExDs1riRHUX2uNvzPlD3ZJcVMIX7Xw4GFiffifvQh8fDXO6WtJkwr1Sy7aub4O2caGInsBiBuF37dfdtfNAK6v'
    b'sPcVNS85ivK8fcfpE4bvXcICN2H2jvN5MHgaII9GxgZRdrpby4wXHnqLvsc6qQhrjZ2JZh8NounmMPfV5cfB2f8SeJNZffqqEQzf'
    b'KYLkK13b7dI/xGE7A0Gj5I4oR3NWM6LrKmbcK+bgcANNm50O2krSnErlS0quGSVQt3WnKoVvn5gTVk/XyxOXrLD9DMSEglZ4m/Co'
    b'PGoGY5ikPj5e/nj5H1BLAwQUAAAACAAAACFcrG4o2pcKAADGGgAACwAAAGFuYWx5c2lzLmpzpVl9b9vGGf+/QL/DhUAralLovP3l'
    b'2A7SLl2DpclgdwMGwxho8WyxpUSNpOx4iQE3UQLHThAnsBMllTxls9u4CDrVdhIZc7bvI56+w57nXiiSlpsWAwyLOt7z/va7k65n'
    b'yegYufHhB4RoVZ8SP/DsQqCdx4WCW/YD4lccO/DJKLnhmWXLLQ1r4epLttxgmzXWrGt54i/4AS2ZgV0Y1rp7td7d17gYeLAyY1Nr'
    b'WGOd171n69pinCktBDY8AdtJXCVkUgsWKtQHUo3VfgpXtllzn7DnbbZc723Uuz+1w1t1Et76kTWXSPigDW97NfhfJ72VAyAg4Zsa'
    b'qzU5eavGdvdJ+MPL8EGHCGbdvUPYsRz+/R5hjVavvkHCvf1up61N5ZV4xy6BnchAUHLeGw2wiLXWSNh+KFmRbrvBai1Y2WEby4S1'
    b'Gmy1gWS9eo1tvlJyxS7YgaJZfat3t8WaHfZuPXywTtjqVu9p/agOM2YhcD3hhH8esuews/5N78k27FwCRwgt6lus/RIeG+x2k7Bv'
    b'14At6e4ugQDhvFbvdhMUJ+xFu7exg2awzgvW2ui2H6Muvftr8IV03x6CUyMVUIMpCBB+zlTLPDoQq1LF9OgEzwDdp2Xf9car5Tyx'
    b'S+YshaesyBwV1VnXtS46plcaNwOKsZ23IWPmjfHfnf3LxKWrE9fGDa9a9o0Z2wmop3uYep4ReNWgaNA56i3o+kLe5hl5YoHcvAkv'
    b'Kx61Ju2pbFbIIcQomRVFiS8VM70iKSvk44/JCckWSQ2HlmeDIhmKZEmSBSFIbciej9syU3Wc39JA5CmYkrRNkiilLkRZ17vzgK1s'
    b'9VY60v1Eyx3jBMEhp0GiELb1CHKiwXOCZylr1ngiPVojbPMF5ryK5hJwHKgL58TqS2zldbi6HK5uGQSKJNy4D6m4xDa3VfGwJ496'
    b'j5cxjbq77yD8rPEyfFgDrvrpU6d+84UJ/inZZd0wjKSYbNYI3M/s69TST2dz2kcJUZryxPDxnvhVRrKnd9nT5ZiARHAcu8zz69r0'
    b'VxAgg5aha1HIUJ6oWZ4i+uTXdCFfNkt0qt/i+hyC0WNzs2yp/LJLlSokChkdHSVR9kerkGaeUXIt6qQ2iDX+mmvEX4M2KsGUDnNx'
    b'Hf50eeLytatHdegLUEX3i/lXim7gfg4eGS3TeTJBA33OsK2o/HTbkiUzFxULcp3rF12KYUCvB5xfMJhPkOATRHxSbGBWFIoUuEh2'
    b'ipFt8fpVWhtF04e1rKrPFBcTMxNVSXSBGcecldrgI+8FwZFekGJl0RlII+SV6A+fuK5DzfIxRAUXOhZEZLSvsG//jUIvkPblNGg5'
    b'Wi71GgsEyvJfHfb9ErZt9qZBTkHlahF7jwZVr0wyI4E3NgJ9yy+4FTqqee68NpbJYUbn+r1YZAAkAMT/Qoboov1nM8OZTDaXGRkK'
    b'isDDArrI2bJbZEC5TE5azndacqdwrNygi1ALopNyezaxXzlCLQ6B3hlpzaKKfWSUnPzEMgPzpG2e9B3bAutkY4BpCs2JN4b2evc/'
    b'h+ChNgwtbWykeHZs4J7/rmP36rafYdcQu6HfQbOrs/qr7sH9CyNDQJrJKe9mRipjsA1H4gHw2q2H370Kdzc4QJCI4R93wu16uA3C'
    b'91owKhF+7LXyMP47fOivNlnjMHzRiCtyqx4ut0CLb+APUMMzaFyCjPQe3gN9ek9ivWxkqJJQKDCnHYqhpib6lEd9jL1Zx9QQAmUc'
    b'YbV2yGoNlTdDCCRAC9lP+7tUb+/vEF0/2tHdex0+fBbjk0pJsREjiU9Cr2nXWgC9ee81vnJhRmiayAT+Bj65HUlXZ3KJQQpZlTAM'
    b'XFYjqbhC828ehm9QlQN2sBNz2siQzB6ZX4spvIJ90y7PitZPUG34lofyDkzbuWJOU2cqj9UbwMCIoMuRzCw4pu+PapCbkh+Bx0wO'
    b'eOYyGjE9+OYgL4da0wt8X2AHDo22jI1Y9lyMS8m0y1rCLcUzxLYGUWZyUml0a/FMmpNZ9uepp/Ga40YYYgV3w84x8T8uSZjui2qj'
    b'c1Bq5QJUW19Vv1oqmR7GNeYl5KdepFRQPOJKqLWYGkLsewNWMv2vqfUH7JCXJBMxxCFoNjyYC5etFMbEAZlElsnJGUeW/enIn1Qv'
    b'smeIfoJvF6BT7hbNbZzOgmYTBddDyKOyQ0viD7H1shXDIOBQX0emk6emBrEyoF8HejbFBsuCwtgjSJqHYcdVgbbORyc+YPcFW+n1'
    b'azM4DKe4OacTbHBu9lUS6EHM0rSRSqDuoaw+qAaofTy975boYPIEHdgd9y/aMth5MMjQb5w3B/PV8gCAZostaftTQ9jnzpVbj3p9'
    b'0ramUhSOO0/hY5TEka5gk4XmAGUN78T3SK6gScuepjOwS8qWUAdPAqIZa3zS866rpZHLDAeVSpUxwSEogsii61jv4fHz8MBT+BDA'
    b'+h8rFep9avpUT0IBonPbZxzX9XS0eOhcNgeYPtN7cg9HPi59dA5XlExoJezpfmzmC9uTsAGt+v8wwK1X7Pua7P58/raXwu/a8rQs'
    b'McDAPa/CnX2FAdQYqcuTLt4jAFAIl9aPQQPQ+lSvwQzLZfiRmcvB2X4WvXIOzMeRLwc9Hq/D3WX2dI0/soMOW9+Rcz8irfPZ/7bF'
    b'bt+TgCF88GPiUEN6jxrhyjriBqIuHfajA9oP7ySZPL912xyK7N4Hc+qs+UhK5vcLrxuAWpTBm3d+FdCIRr9QoY8RpPcP+kvs27Vw'
    b'ryPlpDeGj7cSbwaiByz+Xwwe8GTY90vyqNg/QuIlEaBehdLg4Ahug3zgQep7NU6WJ923HfAQa97nKRNHUeKcypMIY9yrdxBPqjP0'
    b'QSvc7mCIwxc8/TDYz3cS8I70HQcJgvEV3DjEbLcBmaE+vY2X3X9Dnm1yAImXO/iYwIjvm54ehf7k6TcGXMzE5meeqPm8mB6lrouN'
    b'0HIL1RLO8VkaXHIoPn6CtaDxPgKgw3QWfNvXkuMTaGFSeL4i+bRoO/1ZTThzaKBl6n3+5RdXQEwmhSQkuPLj0IhEEE5dEMJUyceG'
    b'PXYz38ADx5xN5/Vs9udITydIL10Hf9jliPgKv+9LshA6IjZTVp8EV1k25wdtyg20IyBrgOAzIPiGgGbDmpZX/ofnxawCSVF3TFw6'
    b'ifs/nCnovr9WYXJPUIfiqq4Z6DV5Q5gEEgA+8CY1dSrMH720yKevKfKpa4UpWZw3E+GWUg1s2D4NjMgp5IS8eogFnmflZ4JCUcbk'
    b'DkzS/mw9XhQXlPTaUS9ddBxdk/BTyxowpS6ZhaKOVygAMWAswrBEVvCkJKjwcGSlvpyXU2twzSnrCqZnvde0ZNGpxEpi2ItXL175'
    b'88TliURU5dVPRMIh7uTk0aCm456KcSymU0ngiNoeFaDxdS0fZYbgemyiJJma3iz/tWCgV+I5l+hRqiqHI13UCryrBj5EBTBm7K1Y'
    b'+9KDkobaGzfLszSd/1OLCcXkcSXheNUUZNbpqHxUWhDcQSUoT2HZRHdLHsjewyE6RA3mESVk1GPSDTAqiujUxBUnuQGmHbtXMR94'
    b'CEtlVCybc8f+LBD9KqAqJ674xX7e3xBF1B9Mv4ez0zCZRCAuW2j/Clfc3mKLyROt4rlWtRD4Gg/tYpafpz784H9QSwMEFAAAAAgA'
    b'AAAhXBm5sfU4IAAA3GoAAAYAAABhcHAuanOlPF1zHMdx76nKfxiuZWvPvDuSUioPgCEWRZExy5TIIhT7AXUVL+72cEvu7V5290Ai'
    b'MKpoBVbRolz6iGBBCcmQVYwtp1QVWqIsqiK/xP/Ej7jDf0h/zPfuAZTNB+J2p6enp6env6Znw7AlVl4R23/7N0IE0zIWZVUk/SpY'
    b'xhf9PCsr8YJYEckAoQZ5fzqOs6q7EVcX0hh/vrp1aRAmg5YFX8ZZmRfQ6WaSDfKb3Wv/8PI/rV54Y/XKNQtoMymTPHOBfnxp9dKV'
    b'NyygZDyZVnFRAtj2OI6yJREcvvfLg68eHjz5MGiLcTxI6OX88QfzvU/4ZVXEMbw6+PzJ/OHe7K392WdP4W2aZHFUIOjuw8P9vcN/'
    b'f/fgq9vBjk31JE0qGqmIgKIxwM7ufjq/c2/+YHd+f3/+h4/mf7gHmMqtsorHUZX0cZQvdg/f/tK0VQU0DJN4gCM9+/Lwk49kmz1S'
    b'Fd+qXs8HcUqjDao6tcUQR39wb/arx4fvfTZ7eGf+zuPDd57hlNMJNL1++aqDMRlHG7FBaYDaop8hg86/8YZLQlKlMcEiMcjWX/yK'
    b'xxCz//509iscipDiPO4/nf3Ps/lvb5umKIvSrTIpmfKDL74Rh3tP57v3JaOx01ufwbTF/O69+cdPnKHHMQoYjY0vhYj6/WkR9beW'
    b'1AshsmhMSB7uHX6yN3tvF/AO4rJfJJMKhIZaduefP0X0hx/vi/nDe4cf3hEgBWL+6w/gJ1I0+8Od2X/+cn5/V8x+++Dwwbti9vXu'
    b'/N6n8we/mN29M7v7uBu01XDFNMXhQu4icCXufilOSmTyuSX+9JVQ49KABkE/SvvTNKoAS7hdTUAIsx34L6+ilHbXWjUBdFUm37XF'
    b'T8MXAG4HXsLfbIdwwy9s3Plpj9HuSPSTIu7TZmlk0OzJ7SYG8VLB0ik+3Ptm9gjWY//O/Nmjw717Ds/uPoYnzbD94znlMgpoX8i6'
    b'/cfIuiM4NZzsKBYBd5BNQ/jxU2YPYjaMQlCfOcCbKE0bOPPgs8N9nEVddOzZ2mxYwLLnlZ7jeaKej+dJVuNJtognWZ0nwzN1flw8'
    b'I2B/z//40fzXTxt2kxSj+Se3heYcSsL80RPQYaxzzdzF7IP3BSiEww/uHTy5DXv/04P/Bal5+0PYbfM7+7NH98WZ+cfvC2g8+Prd'
    b'+X+8O//tB4vY9pL408eizruG155QfSuG2kx9SXxf4Ev+SwKnOEyjGjZbj1L+6jzHP7Z664PxSAYwtq3hUELXpNIC7rPJrYpp3Gsr'
    b'HVhNIwayxRNNQX4TgeFPFzpUI9WD9faarbgVN3CLuz1L1Uvq9DVbqS/uttnzZ1dG40lqT43JMJPu4gtvUlYrv1KKLSpLdwp6gV1a'
    b'TjhzIG7aONPUJzOfVv18HF+O1tkiGh/jYgp/nWZ7dhUgNHPbTOKbIKE4I7S8YF7haRIXw7wYR1k/JhtJDgq8Z18EfQD0I+AFexGy'
    b'Y4oQ6SRwlyEA44wmOirji0nKeJhD8u0l8COyaZry0xUmW75iTLwgurekld+a3kV0U/0EMit0T4ZRWsbQEm/GuEb0WJPlfJpV5atb'
    b'16boqGXxTfGTOLrxejQJ2d1L4wqXCDm81mMar5nHbDpeZ98Ne7q9lANxYTMZxMBKAArQ5cT24TTro2ISMXuYYRVtAPIUpOUNUGZt'
    b'sRml07ilVolJjVNAod3TfhHDSl4w/XlkYPxQhBpTC3p19RP0178taBpMnFgh9lEP5PH5PKsANfSh9mVljKppgXTT844zmfVpVeVZ'
    b'mKLMtdn/aos8O58m/RuwYDDXPqxL06wUGwJGAcsbBBKDmhZStTUhLkog01DG1bkKXC5oiMMgKpKoQ0Sgr4Z/bdYoMpz5NiAAl6Qs'
    b'40FgEW4GjAaDC5tA8OUEHOUsLsKgj5MM9HRbz8GunGxTGSKz8vXrmi+Av4gnadSPz4+SdFDEWdjtdq+sXwcqujBokcRliB26YxC4'
    b'cC0ZtMkE9kjloiBeIcxhRqIEgUur1TD8IIFtHMnQRmwrUgPpLgRgB1ZhrGwjlFKOERHCtrqTaLBaRUUVvgwLdTpoLXuoyyK0MHKs'
    b'1C2mWdkdgpYKC1K+XdIiYmVlhZWSfP7e96BJ6hyrUb2hZlI3ViM916jYdKjgYOxbUeEPQyqtNswkmcQYETRMmRCUa2vOFNr2QG17'
    b'Br3u9TzJwuBnQatXG2WUVzmv1OLdk4w3AktKy6KPu5cnPinywbRflSAuPZ6JJc4pbnNXIE5iVLQPjs/v5ru/F/NPnh08BcdJmVRr'
    b'8w3ifj4AMcGdGZVbWT94DtlntRvCaugJkd4y2rg7iri9pRDZjSiK2LhsM6NPwR7EhafRHeI/Gf2p8M+Oogv6k5/RBSt3IeqPwlDa'
    b'bJFwokD01/iNOCtwGGBePFhLevAYVJNAgBUaZkEL/vqtQ26toLV38iQsoqHQEF8y8aDwPTXRb+AUx5I/RhXMnW7EW54QrMEGjSEq'
    b'zwv0erN8nGT8EN8iLQZoesAaGZWuAYJeV/uPobUUbeJNMii7aZxtVCNbb56wMOsl2SbTABP+8+2P0JeJgGRiuEJPzrchA6VK/Pnt'
    b'D8Ej24VYBD3r0yBT4LDPd++Jgy925289Odx7KMDDFvOP356/86XyqXeclaaB0OqqiYtT9swdWLZuK8g32svB8EwAS0UoulV+MbkV'
    b'D8KXaTHPnD4NDjO1tHTTGdoL3/Wkmmcup3z0fFdIlxL8TsMCTyfo412NkqIMvYXFXYm6FPwB3MhF6Mr7BPqAITPOxyatHVkFNAos'
    b'zWQfkl7LXszKWmQwhCsSVbdM/iUWP/sZIVwFKSW4Fr9GMLtfS1QjdF4vFEUOBtDNU1x6TRx8+RloDoo17z6e/UYHlVrm2Y2qmmjW'
    b'oR1P9LrQFEobtKwAcDbQzLYcSa94b+N+RIo35eP13lH0Uhz46w8gThAHz55AcIdkz+9/M/96/3BvH0OI+d47ljSa8ZU4IO000pJ4'
    b'g8xlaAiB9Sut11Jd4Krqt5v89jrBAnDVLfs5CBHAARi82FQvrvfUVtixrPqpUwI1mSAgkZQw1xjoiZIMNTMonBdLjBg6+bAzzNOB'
    b'OHe1K86x206cFeMpBgejCHpHEPGQZzzKi6rbEPaRrKJo2oYdhB9FsMLls2wtkwoWF733cJNaLZtb8W92Zag1lOm6SmfnNtsiAm0O'
    b'nIswit2EPy3Y7y/tKL9GbpZ8cu4qUIWjkmlHsoCp034MCr69ToIVIY5XVsQ6/j0LU10S64zEOC/k7l3KkiqJUk44hhgm6b2Jzj3S'
    b'eA21MdEIv2x3GoBZ06gQIGj5Ek08X2GaQ5exRrbkIFL4ySk3ci/HVY22Rd8Bm1vGHi0EYBNiYWAyrFVrooGBXGeOFrXmSCnMcm1b'
    b'Llnbz4G61TTPGpULCZCY/fFlOOn4kwZYvlm2oSRKF6EDIX1EDUHPy+5IMANhccWA+D4RiAH+ImNvGYMX0LMj4oJWV5kzZxrLGpAo'
    b'rIHZdCMQcbpDhNRg7RkALPN7AayROm8qozwv4/NqQo5dc+e47No/axuleZ/sKXquVd7P2RMPRlU1KZcCVPVHQCzVt9y0SKWp/Mdr'
    b'lw32UREPjbgBELhnUdEfXY2KaFySr6a533aYflwvXoq2tQLH9eDUhhPTHEcYbuq2E56oHiOITfNiS8WSqwgTqpfUow1BNuBt3B+c'
    b'mhFsV5flyyK66b1RWRjvNWdg4CXlXHR3SsTot8qfygZxcRVID5ui1Hg8ScBrjdJred8JF3hRB/EQlHXJal959awVXs3zNI6ylnRX'
    b'HM9pI88HTh/pCnUUQtfx5TFA4k5gR+390oxdtzS7ESvEbK/Zs6HfyrkJt+UjI14yZIC1B6OmFrALe7RC0yXYdq0zSiAy4l++NwgT'
    b'WBFrweunBTiyQW/ZMlcTaKGoiP9GU4yVTksICINguwFYQi/hzw/kVBTvapsJXKm4HKEnsSJBgXamatmFBL9mM8mn5Zs4NOak1YuL'
    b'+GI40eDgwpwTVQL82yjy6URARIuptSoHl28EKk4k+GKSo5cNPk3UL/KS/RyG30g241KMonQo+gUKIM0LEJZdNcQgN/PgxTW082KA'
    b'kziBuM0Akckauu8S62lH3BwlaSzCGtMoh+Cyho2TYp3Zqrh03cm0HIXBZYwVZCACq3VKsMRhHKFbOoLbqwmFPSSdLYMNF/fkigih'
    b'e8fidgt6hHQYYJYE/agQDwloQ3xfI3M1gvJxkcwlJpYTFSJokSxZYY1JQ8OGxdyEtX/95OcA9Inc1pzB8jZ3UcNQj/kx8wJAYKgA'
    b'uoNPSBNl/cxrMlraaUegLtgc0HCVtt+FZ7sJw/FQiMpNHg4op9/HCDPvd2lTQnxsBie8bn4Vp25W2HQGzroBKoXZHibMkSJl1Cu4'
    b'duU8hNGP5rsQQ+/tzh7si9nvns4f/pyyEm7I8/H7DSfJT+mIEI++HtzBqHzvGz8qh/cmDlLr7iwra/RVUn+hKgSg1IK3vhmnpDUM'
    b'TMCqG1iyj/xba5r1Sq9ZfkwE3L8FzskoGQxidBVPKDx1P6YG64GiUJ6Tx/WvE7A3B2t4nCJ7Rh2cC2B1F9aemXUExIuhT6cC3N6Z'
    b'Sckj5ul4HBVbHeP2uYgtvKp+hBgkH3o4wOHe09ndrymNcv/doI5beYouZi4RIWT00+I2LNpwSkwkoat11WL8f195VQso125mCeEO'
    b'ntwLnL0sz6zQmltJqUYConUi4J+ncbG1SgFbXpxL0zBYwy3bkZh6AKJyfP04Td3UArxwEQBvqiLPNmozU4StUR+lFNQgbjiuJoMn'
    b'aNM00odFtq2Vabsb8VZbZuV6Ih8KL8Uv83WtmvGFfTWljG1jbtCzvzKry8pQHWVIoZWi4DMyfJG5yON0eJSV4EVYNEyinRQvBr0X'
    b'zThyBI9n3Llrnx1ZoFJrMequdVTvUU+noybBPUg27dwLGJpoMgF1ExqISh4eSdRkVtoWBtTPgVycDh7QG1h8aukTdrGoUzldL2EC'
    b'UyQXlT1P1MoAWrbYkgI28ECzZ11hWXj8jgSG5Wg4/7EwtSxV5drPBgeatbHMY/j5RaVGVDxn0gUUirjO7TRzNQ+d8izV05KqvqNx'
    b'G3vH1ExdqAWcz6MNMaRyAVscgQsSl0sq56Re6NUigabT7iXRaE/W7IMW17isWfFTT2OUurSOU2tcJxoknavOxmUnqUytCNCgzzN9'
    b'1k2Z6Vd81/SEVAejqLxyMwudA33e6SoQsVxTE7xJ7Hgkwky1bRGtLhIsA0hEt9OIxoR2ptXEzlE5Elae65Q6ZAo09I6nHEmNY2Jx'
    b'keWxmeVZEzIjuJMcG8KFTVzhQQ6UrCZqKRsjTipiHHtM8yfsb302/+3u7ItdWZSB/pBJC1+NyvJKcTFKUjF79/b80ROTwF7s5zQd'
    b'tx7lVyw4G4f/qwhczIK0t0286/ngTDz/xtmRY1U2+RyeltOR7KytgNnwgjJk30faYafPKI5QZqhJVim8+UN4F7a6SVbGRQUqTGuM'
    b'NXtSWCH67NH8a/AbPt+f/eYz9pOouFTMnvxufheLL81R+CankHhyrZ629NL5r50iUHhsZjKShkJWCEAzBmlcYdDP02CZZqIMjDkM'
    b'8+z8ej7Y8qf7KrzTU/SseoMiEUpTGG8lZOeAaOs1HYmwYcTBG7j6F8wY8MGMLYtqJlybguS4RSy9sasQLF3WZD1Mq0BDcnyBgNwf'
    b'i2oEUIN6R/acP7MHWnqOGoCFiJb9CTkHgDtNzligqn6Dem/2Rp2KGaXsAhkN2M/SFewqjF0nZJSUyD+hvwDyyE+yvuU21fPhVhyx'
    b'7CW5/fBXqngvr2+jVQl0HU8se1nxBSjth1oy2QHVOrLmw9plPCsBliKi2wpS25+W4TYmQUCgV/tFnqZL2LpjI95ps8hawuesIgYC'
    b'ZbWVUvh/tYBdVFRbYdCBAfMNHBNrIO3zZD5EruGwa7OkUsX3gQWHm5L3+HloATUqdyjCGXw7TfpJcsZ3J0lZHeEsRlV/RMVsrjmS'
    b'NRErbITdwxfKX3pWB9FQOpQ7+sc1vNE2VYJWnqWVi+A3vUwu+s04QifLq3owauJrLDI4+Pw2GBGqCXdKo3H3yFEtZ8K/KDB7b9fG'
    b'YGJaNUM3mDUuLh5qAB+Vl6spHkcTypzJqhPb22qbMpy2vJGiN1aTc2dn3U2RJTllXGW57DtzycAEUJx7l06btbFcSp9zZ519jq21'
    b's1jqDBmu1OV6rrX5K3EzRZm2ZKqOZ0XRYEDxvD3p8ymFhPTDH+zZResMwudZVnLZldhjlZBBV68RctqsCiFrHSjBqipUFDnwrNgm'
    b'7HLgNX+5e2tnek6tjuJItwQ8vIFcKVhB4rGWz5cO1XPtdO8sAFAxiPH+ff3gZjyIFlwFz18wlKuSRXJu1mSFKBi1eFKVvUY/hyJI'
    b'b2FlB08faIfM2FVOMygzyajkXtX1qdJcfqu9hQvTfE5W21FgR04oQQR9V0fGToeRhXWdX6oNaUD8rMe69Oxoiq3WspKodd8moHRI'
    b'cmppJZU0DxdvByuJSZ6Jk8fEN2jmnEh1zRLmnrdSk6TZCTrc2z3cfUL3rR7eU/5qg2PzLfUhWtXFKo9DU+jRkXL8rfWeZYupFsg6'
    b'i8WZ+nlDTVl9u8sOC1dZ7W5ZiGWlt8pJpKqngz99HKAoyOlw+gnx1vNP3rSbsk/caEfx2CcZNINrCnG7F15ZsqkzJRXUlpqoETfA'
    b'oq+CG+yEN+0mcLc6Qe5NUGFB4EGjiXLRq5YMRd1p8cYVPxAvuYkxCsU0lB1YJAOrfJjJcfQ0ZgPFth57EIPDljawVK/vBBc2Hk+q'
    b'rQ4hxUeqVXv05OD3T/FMh9P+h3v7s3c+El6R21OvqNJoimUlDXJnpnxLRI87TDamBY3G7MNqZG3ACFpJKxcqk886sCUTMPSjicyZ'
    b'knwuKi1uuWaFmeJngRUlnH0tNS0MXds6o5flqJbwMYk2jRONdppQyvfSayrpRKB19xbLr9i6003fV5ynlRVzp4nzG7fnb30m+Dop'
    b'3UOjCkNSo7U28FBls0qV6ItTzDHuwTeIeIx2rdabCe+BPEVlnvXa7mUqddWVrh61eULElrJFoA23YunKlA262er1rESAVNVDWAPw'
    b'a6frjTZdntkesZ6Wb0RHrP5yWmqOkxm2CuQzHCYC2b4eDTZAveHOQk7zI17MsmDkXTQyaHQoGjgox2g8eDyYlJXfd8UNaa2FYcdu'
    b'bto+bYmqyT8e55vxeUAR5sMhGBCnYt7Xil5OWN6d9vXTJTCCt55DSS1yDsME7TxRg46VT8J3/Ve9ro46Gg2wd32EioquyOsxaG/J'
    b'BHtxAZskLrexnEN5fU/lka27Y7aX7NamyMMxgrUMiYRV93QMCA+FIiI93WGRjy9Ib9dzfiU9rufLN3OG0uXll37Ox57UsOWdm/Yc'
    b'e+mR5Rf/WTyo9VlkwRV3/xILrpk7jAteII2twTha6wuW+hhIWi4E1Cn9+hxtlxVc7kaMnK5wRoSIp5k7iptmQmfNb6RtyfEv7K6u'
    b'f5Hm0aDDzZ5ro2m0XBs/Ro4Gq9TVj4+TwdHiS1qCI7kTMtNq3wXyFIZd6NcA3S3TpB+Hrn6wigBhm3/7EkA8GllNE1ALVBCKj1e1'
    b'GW3UEMAv4Jx948o6V4S20FzKapsp1a5uIVOTbONNEJUws5DJovwML4FczvtRGsubcMGNvPOja2AFtsfRrWQ8HV8sIkL1WrKRVOWS'
    b'+LudhkFQ4UmU61HRRod/Mq1g/+uc7TgpS8CvVxbAmu4kErS8/2rTLm+LqkB32J1mCSrmUOJFC0enV9LZMC4Wk1JTAN4tUxzkjXwQ'
    b'h4sGXWQsmRLn6omeqhx6kWnnFPSgM44KvFcZSPKbrzLaAuTuDj4kYhVEItPmcsH6nV3hny0bt2ZYu5dCm4oR0UW1YZceWq36yUcZ'
    b'S3fQYhG/onM0IrtDvZ3ssIRZ7MnqIa1OkiKsDZbNbYXIik69fEl+q8EZk3ThsRDX09kw6nItk+FcsdVYo8LukWSwmnhRFCWbNJY6'
    b'wqQULL9X93uLKNuIIVYHxN1RNU4v0pd2uKc3DN6LUldoaKX5Ys04QX6/jpWK8BN4Af/DZsOW6JZuiW5hS3QLW0xyBYbh7vA/08V9'
    b'6P8Veg37Cf8/Kc7Enb+HDQVNDKlMxSY/llU84fPxraARwLIBFnpvjrBRbFbyvkFewq/F/GlUO6xzLJWI16Tk5SmXBfUbzryEC9Mw'
    b'CpkwQ/JsWzWLgLmRIw3C0fTb47W5X/2AjW8VDKyNXytvAAxmi8NDW1xvPjoja6hui3vHXNIGI29UiZUW6+vuSZVgsK4nnHKKug2E'
    b'VBKP18GWVSdXbt1O0S2vU9OwSvQMnAfmcJz6tGVXzInILw2sJutgVzfavrIEdDYJfgLM0TtWcIT/Gu29BwVKSgdZ0XpbKIEA/kid'
    b't2F0nj4hg15N4RjrtgWZLolOFhcsNDc2wV7VsqrOs86BGHiRV6IJM8mDTj8qyIF0c4amrk4FrjqspYDWoEqTzVimiPyjMQ+DPAqD'
    b'qOPiuUuXrRAYX109t7rqY1VXgZpLUr1KKyck6EfZNbXf5fWM0HUhW+ixn7D1hRmcVUUtKShRLjsgurrX0TKA28D7DjtCTst6WZKt'
    b'uzCJ8+T2/F9/LhNuVD707NH84d7Bkw+xPhq/4/P+p8hEzzU+a2We/Ck31cxyUuiIsfTn4BwOc67JjgfoDVoLvuhiSqQdzmBwYLGS'
    b'Yf3d4aQubXT1ClUTlGeUaVOf23FyDZoDnsFTBxHmeM0SUip48NNcVpLLSuFotEyrm6D00pM6a2QNelTiiJ0eJ5Xe5PZfQv1pNISb'
    b'2WjmAnHXhGEgs03BHUcrJiasJXJdNK2mwE47uhjjD3GJpPIHr4g+9aPn9+0jNPtal6sft7muE9XDjtpfbrZKlob4d1fd7IK6+95w'
    b'21YRrYKYRVXi2NUuEY9qLn6kFbAehq8CR03hWX9awLSpAHlCl22XuTImAtHEHN4i+JqNOpZyZJ5N+bq8H3bUZ2zWndssurTJziMh'
    b'1QuK+/lrimvEMqsAAxBgEWBpq1xi1Qm/iNhcYu0Mkzgd2D0kprTeYl9rfkHed+wsgD3BgoMGhKXDmpj5olWHl8bqFnI/UIGhf+IJ'
    b'uDSznM9itepWuwHx0ei4W2BhUhJcQ2VY6gs5GeWsPivTg+5E2brlKH60vHpxv1/TVFuurrO6HH0T3vhH52SrLgdnBXVtmi3J71+o'
    b'y9Ncbu4UycTy+1pLtS9uWf4jUqMS8aoDTCCfGPJrZ8LOiRgWUxV5KlPF+hqzOXjCEVjsatawTHMODuqfBGNBkEXTaHPkQ8eM0MHu'
    b'ZIC0ePiN7jwVqd1JhOpFOu4kDAjdov91EZkE9i7pH4MHWHAzL26Uk4j2gplws+YKg+9ocPGKIGXaGXEuCVYhGmKOu0YJ/zFSchkE'
    b'+SzqONJKt6pwG3Nvm/iFCC1nJOxt/U2mJWG73IWRJ/kFO+dLTFqmmouUwAWPfxiVI9+eySJ4pyhepknPmFJxyisyKNIZoxEneLrJ'
    b'bhqMMMjXeFW7qMqfJNXIKIhTsI/OWrsKpANhm85S4uoaUu5TrXLpP3wO6p15WnxoPEuxPnfni7t7ah6DiJQcorvELNoTNE0bVNJp'
    b'ccX7blHDJ/gMpw3zQC036CKlJn4Ub5XdJOun0wEEhJpsXAAzB+sIQIc6eYa3Vhv4YC/dKfRnawDWcso9rdGdWHH51Xqei/584P4d'
    b'qoJSmNzlQ02IZ4xlE73uktg2QXdrLa7GqZu39ah/w7GUCyRlgcbGmhk1rnMQwXpAuBdn2HNpE0dx0UgCllznBOdiJKNMxvRprEBN'
    b'io22MdnuUab5dIGsr9KsdAq+riwouxqqOqDj6o/cu40SrGcpf37zPGWYBrak1ktZlf8YmBdur4MmuLEU9On2fbDTYBYW7KC6cQMF'
    b'5iuF+l1GUG4bcdW8SeoiI5ZM2qjBX/LqtfhEvWS2KRlaCV486ZN18sWgB3ZJXoe0rjaeOiV+EiWVmGZVktK3Bui0Mqsi/igfDFtg'
    b'PqXCO0DUDm5+QWKo0v7r8RBv/tOa4FFMUunPEUj1cS5LxoTvYhGN45Dzq0e1Mc902dnRUSganjdzpdVCp3jAURJn6RRbAV6R87AW'
    b'TEHjUoSeYNSAHGXEn2VlHWQ8Qc1lY6MWTyTJksolXh5mnqXrHGfV+TgmMjg90NBQy8jVvgn2GDMw8nvvs/33qYaKLoVRCcy/3cFv'
    b'rc/v/5H+1L5Rp8ivfxVWaqQbYEpCL3nR4s98tJo/24ZnDObTbVYlgr4Zrj/QW+KJgFWqwNe72+pqkdvofACobSXvGoZyvwDUdq7l'
    b'S+i1NfONHKF/UhGR/AqOkD/4nT08NPEPanIGa6vQ36kxQsZgNambrH8BPwvX9GHWEZ0mYZxAkayq9aXPIOK5Cr7u8paS5+YNN07q'
    b'tyuAMajoO/IjAOqzAou/DMt713w2gHp0BkmU5ugEl6P8JjA1SsNWU0QoTeZi9P5OPyKsXIzE8MiLYFgz+uzqp8CmEg8NmzStpVK9'
    b'COWEfF27wMrYpeF6LR5G07Sq3Wrj2nuJwg1OdIojdh0Jo5ewCpaV0naTumMz6esqctKcKu26ymosXz1KHL2ycyqfiD1BrJeT+8PI'
    b'QtbjxE6XkHXOYNGnV+z63L3PHFV1dOxkNfMaSnZqU3dTpbVIviEh6qRDtUSRdfrrP1b1l+ZPj02dNlyQduuEjtryasJWZ30Ectyi'
    b'bnvz5FPZOn1/bVLyOemQPrabpVx2fewdLX7Sktdxo3eqxU7tUlPgUf+0oxXPuhGRHaDKr8atWh9gM1+Q48+yqc72Bz4mCNnG6r4o'
    b'TfOb8YA+82EbS/NLWfFeW9tM/QU5suDYwLU/0l62jdXGNnmVX/21rDSWGXoKXR0G60nS+SnR6241BgT/3g2q5HzavPVknKRMql19'
    b'ZpJoz/PdPzevZAJEuQf13lBHdeYjPlxS4GplGrsCs7Ut3cdlcFf7VLYdxujxOTmRPAVVQH4gty0vpIYG83ZrjaJFJHvXFNnXnP3X'
    b'N+BLPq37lHTcRfSASilL62uLOy2a5f8DUEsDBBQAAAAIAAAAIVy9tgB4mWQAAPhkAAAUAAAAYXNzZXRzL3Nlb3VsdGVjaC5wbmdM'
    b'uGVUW9HWBYq7BHeH4sWluLu7u0OR4u4hlGAt7u4uxaE4xd0tUIq7++PeN+733o8zMs5Jsnf2XGvKSrSaiiw6CjEKFBQUuryclAYU'
    b'FDTSxwWHhPDxZJ67IuLjBdpdQ1YCqmaS9PDjBs5WXFkcCqo+HvXFHP7jHtlVTt8dCgqj/z8X9LBLmRUUlFWsvJS4lo/JadfXce2l'
    b'5P1HM0vdqKKhQwfvEnVtEL0K0wCx7qPymZ2RDkuLhS9LpXXbV90Yr47RvGlOpogwkFFDwh5lRj44PFQOlKiuWYZMAcBugqknisRa'
    b'uIAufxRLYM7Dlm6JTiAkLk9ATVZusZp6b8l5F/lyL3K/t+4/FZjjf974Pjvb5p3bde+75njavGTif1oOju4LiyL3O3CemUWkCLgQ'
    b'LLCVZjt+Z5rxm7F53YI/vA+aCZVSECzbdZvJ/9Zu32JXajfWjyn6khJX6WlUs+suIHL3GxZzvXQrhsLv4Nn7QYSTk/MfjOnzWe4L'
    b'TZo6mDEn6EL/NUi5SRqOJhc3GyeQtp3qScvjOFGW/NFoOE/0pV/0xQjN+CXqQdXvMfjRO12uUMQ4s52qxl3/Jv8g6aDO+dSYbAkE'
    b'oIxH6bnv2PKFoAZFgMFgAbF4lk8dhuMg3jqNJu33eNDkdzMFQm5CAgRVJQxYPpxDRpenDcbq9FHf1YXcs/yk+5SDCqR8T6UI/AaD'
    b'qcuiuJjzjvNuwdcyIiKiDTE25qE205uCNLvCOFnpVCmK/ojTtKT3LEcLFSSErk8ShXlRojQCxe2qBz5yw+EJQec4vZ3RdyXuIlPT'
    b'sKcRV/P9wr0PfJm1Wwpylz3Rzt9rQGWp5mPMdlJPgamm0jIywDoxNM/4tIR8mH44QgSb7vS0rnG76BUNgUcp9qOoCtgS2zRx4WOp'
    b'MSlVxlfB+63g9/dJz5tck2dFgc8F9zmLat3Bw/OobOtnz/J6CZP6MVTvqVpTujf+0TXBFJKIC69FB3TF1VjBPdU0Xug50OiI0L9f'
    b'NxzouPNotUZ2X9DUvV56aeJf6uMUG4GJHOdihQSWQtQIZmAMyTmSllPfwSQ3XI5FUTaJymUqA2YLsOpURyv8zykiFrmz1AsfA1m0'
    b'IsMbEuWI/CHPnNh9B/wQAQJ7UmkkcCHTPTDnEhkuqXJqJI1lunVhhEIz3PZTKPkdE1oiodR7f0JaRATSGkxYeOfaIC2zcdBlK/Ez'
    b'AIyEAZdxgCeMmoHRdxaGBCGYMg2iKL53N/ZYNRjVLOgw/ioz9ABjk4eoFQ6ccWk65lG2V+qWt85ZcjssMnzDIvab9L/NyZnBgkRD'
    b'32lgYzwZI6EFGWZK+OQsCq4y+GUJGBnLDB1IxnpHE7+gkNmfLCPacHs4olDETJYl7qaG1PbN1iGOu2wPu9XKSZamMQ1+csu+tw6d'
    b'YbdmlrgWK+NcNzgS4OSUwUA9mJiXq0fPKsVKXbBWbxMv3Ty313JOnbKD7upnU1wWKfHWtjMPio9EsDFH5aBdc/xqlVg5MpImWEa1'
    b'Uyh2Hv/LtTBWOV8tesEnd/q83qmz/bxDysf+u43pnDlD/v39gWS80MV+exQAX56fGxl1k0+zodJt+tslGLwSTkytCayNuUBt1f7F'
    b'nBQxII0lAm/ponWtRX+2OC6RBVQPdFDJ89ejDX1ujU1Z11Qqfuoi2JLsSb9dqXq/b7OTGbrIGxoiRiRN+zyL5ImWaklc6M/27zWe'
    b'8WtxnKJRlUjnRd9pDrJY7JnvOHohV6FGIsouRY9n19zW02LLTrq06uN8Vvh9/nPvfjjjbp0urTiVwha84fRkG74TEQ4Kz+dOkpYY'
    b'VxcV9AucoEzC91mo9FqKDG3jpd+llFUvAs5e36z16qYrJXykftHkuFfHRIYkTAsmRuQFiR5q0sAjf31R5I2evIxjGRgDKpcoXmIH'
    b'rktzcj5FEYblD9jMJM9z5XO01ouXtShNTXyHN17SH9bKJUxxpLCEpKhqh8ENMNtBAzy5fx6BbV/+8fX8OWf9jJ8xzA4fcWSE4r7E'
    b'U135lAIClIyH0dK4rXyOqHdv2RwO//wjUZ2MsGXeR28xINpkRFjNN8vfoKkiTh8pLR6oEFjwatFtG8iU1zSo8IzQk3yu/trzL+ey'
    b'IU44tlqb3LayaTzTkisfeaOhbvmvRSMVZZ3L75HOJc/2IFaDtKO+utGL8EgLSHeNJSSieKtKc2Xm2H88rVSt3yobBuzHi4zAITlL'
    b'6NxLS23DesQl0P2Be8U5lNIhx5s/Ehq04BA5FtO7G88Z23GrnMdQLAlQY/f9jewp3iGwx/GEpP2f+FGOMrQ5Sd+Xo3+PbYg1+3PN'
    b'UBNStw2bkSufTqQu3xSIB6W9kWKMaWkKsZzFhquppGCvsPq+qYYkrZYysCbdJaeR3/I1wRGzSaKcyS8Fh70ItKzFZnTyG9TLxcj0'
    b'mJYSJJSqbo+5URvr3nad3eSjIC20TJ4LraDoPGq9JrDfeYsYvE2+3DVmL/ibqLeEjBJagqhAwCbdGzeLTo3d3iExsZRVboSFZrlb'
    b'0TzgiB9ciTgRfeFRQXlSpMZTsH5sBj/AfD8P+lnE8g4O+OtfaPbfnFY5CjXfebcSm/KY48/X5flISAuRMk06uDEtHn998/ezrO2m'
    b'eaYHUi6Vil2ywZNCzxDaBK5/jPNIdrRVZS8MyAg8aaqvz9+JRwz7XZtC27SCfeC+VRd9ac3/EUdGmbZlvyz+naMhiCurVceCabSu'
    b'0++e8r7y+SnuuGDz2O+tL4QPFKJmouPhrBZoZ8a+p/DMlqUwru+HHzd48qcu35EKVzdm8tqpO75JKJsoXtlzOZ1zCM2hqFWaolC8'
    b'aMheJlJ8k5nLakPtVbGNXBKRjIg4gn0ay0XxDNVFGs2RIvFsqJ2edX/RhfiW8Sz1GokTyKj+CJVHvjDWTCmEFbPNGo6EZCF4URW0'
    b'SXnUOwlpot3+8XX7xomruKZNaioieEz7TLlnrJuVv7/roIroJxrhH7DrBIUoB72Hxn6O22K++JK4uz6zxdNNQ228wdp2QNH7jRME'
    b'r2w3ssEr711Q/r7NQqDBtAyjBJ5IZbADEN4J0QwVh4sYZU/iZ2GSzbPIJ86YNV8YHNWuCWZCxio+zUAVDOkWPRbBSFmVmnUAmAg2'
    b'HN/BSVK8uakTQrA123t3cQfmDaa66o5PHIVqHBscOEhrpW4K0PE9eHRKRGoNkepwO9OKp7/oxAAvttNv/PPUvjJNcVti8w/Y2l3A'
    b'nMqKPZDfHz98P1pgxuwYKyyg18qBKM3x9NEJw7X0TJm8nq2VzPIVlbtNtb99gdPRNBQHYWzI/OCImUYsHv4Et6bNJcbRrStpbXCO'
    b'ZVuNpmW20Cg+wJ9sP5KzUeF56lJmhA3IPQhufO93L8js3m+0bjZ8vzwZqPvTxsyeq3oLN/z775cfbjf44NM5eD88AOO7bs/TwoAZ'
    b'wW0uSKPSd+uUtJPU4UwAfOg4WBXmf5ZjY6fllUdEnywbYiklswYxGV0dSLm6HyHULFMPCgci/2zLL6l/pyuuVdp9Msl/SntslTG2'
    b'2c7ZyNFG6I0MlmznK2FBDrmiS5N7T9+Q273po4fmv3mVH5W4ZBGGKdEkg6ssfpMiCWiH7kIF1f3EdaSp46PVIAbjy2inmcoid2yh'
    b'0VeZDzR3v566lBJl0Dy9W9seolxVoC1t0RLbISjsYc3bvp7sMc5oti8NZ7Farm9j+ue/mE+AuLNCs79rDT/92G6rGJq9lqBMZm6K'
    b'0IpH6gVkwPdB28ycE2EIKaxd3tYGC1+xM2//rVH7klK2G3FLtXT73MbRBW6/be3RhYZOwoQGid9JYwlzDHXrFaDvut9wydKyLsiD'
    b'0Wx8AJ//qCnKCTSBcpwkmRp/0XZO5aXfrBFBoWrmUNlj2f+KOW/2S2jnsiE6KgaRhFBdWfIlcEu6oX/a7my8i9QyuZ0BHSLj/Dx1'
    b'GTbLNrOJLdfxW25SkbAve0VM2vxGqqIaY6b2yH71pY01Kd5NtD96jv0T2t9nmdfgzRWDAgpo6JvNc02THXsRpJ+HfI3chHaXdlY+'
    b'+GGZ+7dchd252iJebxYKHsDqAhItYP6a9JGy57EoOPYXt9pw3hVStWIQpnTp7vOEG6cs2ZPc/ZFlchSuPb6ZmaeaJws+x7WrkH6j'
    b'J+t6zZwSEngucWZV3Lp+Z/dnaL1r/JGba/odjCw6Beb4czJmODE4uFa1+cNX5PttqFJIfPjNDr11Jc16YCR8vf1BIexmKQesoyqi'
    b'a5IUT129nXZY5nlSHeyaktJZKurJ8G4RVWunLnEhe+0c45ddhYdddJAHkudQv2Dj2m+l+QJ6V/HCxXaWNf6Tu1ZWHiEiGKiJxEPf'
    b'E0T+1QARZmgIzyud09gXbad97K0Os2YxnzMA/eHLkhLDt/mri3BHeKy3XScR5p4RobNqRYVkMJ90N5f9JX2RITptfB/cY6AQNw5L'
    b'bO3B3i2k267/M46uBA7RK923WESgivbCEqH8K/tbzcQ+0tZW8MCP3xov8/HhywoJrdCn8uG+cGlzKlcPKyTcnJ/ZcN+IRntAvHmW'
    b'UlhzHOhfAO2BnthEkhEi+EM1TaP1hBRHlrdOncySe0Q4UZJ4sTGFJBQ5KRD7MqGyCb4sFUvb0AW3+6yy83rsRt0yp1ar41alVD/d'
    b'W0pA3xwHRxYRPVBNoGdM2lH2A80I9LBDxQIXCKpbpP9tR+iPkBDzy18BMktmNFTgMbRswnsusOXyzKUw05TxIfkGhoSe+yQMCcR9'
    b'RnFlimErlSro+rPnwM+74rIq6qRcTzJIZDnNVGLccSVKJphKgiJHTnbAUs7E58/mb7AYHU8rnlYOUHkXrHbrDJWPEDNbZ13bMDSf'
    b'GdRoxc+DEVeeOFuo1Y1pjPgvhGM5kiQ0pP4KX9geGwlfah1xM45dJ6NASDncW7u5QBW6lzgl7PJW5AxHuGDLTuw82uwlTYLFnqBT'
    b'NGyl7sT4HPLsfZCernFGfGnou5gCx39qDuyBuc/z83YTfVk653tRAsQZKn2lntah0ipQI2Bg+xq593denRd4Trp4P1IGJUJJQSJz'
    b'gyhvKe5XkfOKHTJqDpFlfUWyYeGgZWKoJ9RJJoaK/dJJof0JzbKgFXMG/Ux5OAdsMdoDbyOPBuuGOU9vgQ9FMsi0herw2fKxTzDR'
    b'Q1eb+QkXEKXQD4s0RH90g7LBloFl6dvE1oQKxKNC88W/P7Ct5CzfCh5/+VDuBy1DBsxuWnWg41F3yhrb36pazDldFLiigPFOp1Ly'
    b'4Jh5/PTIw0pWGzQoVUEyLzbjlFXDp+RVB6ubdXbzNvXrYP1vJzMu8/8suz/juhEHYNhWeVAggXL6M2bkFGFCyfHHnh0rUB3f0Ji/'
    b'LH2iuN/195sodZCu/WAVezuQLPSlYHoAQFizK3DLgVq4pXRLzeIzZAGd+ubi6Zl9KTEw5xPvZ4xfcj60TMh1rzl0754kRTYjo0kM'
    b'01MIaYGeu6/Xwe0XU5+14TD5N6LdCM9D6hfjyj7LUb5UVgFbDaP1eMHs2sXdcOswzwXOVJCFj9345RkRxqiNYSNdrDKuAEjLKdFi'
    b'fVjsCxHQQTEpCGilLX22WdYUBAAqBMMWn9oEEaoXfNGCqVo9I2Ys8ErjGB20kVBPoCfD+ZjeGBk3P63qF8NrWIjsOA3du65Qx0kL'
    b'Mky5t+dyk3bmC5AvPNN0mjl5SAmv1zbewyXvr/T7sCjE+VIcEa+UOyxPR0nyKHPhHcJecyDcxXvDiltS8g6AycuEEBYfcZvgmRY/'
    b'l6nnR8JZtkJ7NXdiohhb4sFEQ0DnxXdlcvgA+/tLmg0/qWxbpsTnaEgKyHyLuOtnqfQWRDhaT1g+cKnVu/I2GkBtrO0OpBzV9Um6'
    b'Mpx3M0aRMPWVSDDMiyCoirOODaNS3apZFSocJTidJxuyjkhvtJpH7/EYqt9LVTnXMkTyWmgualvaF0U32MeI7iv5rZ6kYyExx8xU'
    b'bMPk8mDe6kbpCjwSKzzmiJPdfZRrKk1e1EQUKu5ggBnzuiTFpTEjQf4ach8CdfH8mw2SdJYOxQ9B2uvEitf06A3bA1UeIR1tE79h'
    b'oB0TLzY2hV0NsvdZ24kuZ6fFyq0yEA/+7uo6yo+NuJjl8LSxY7CesEtAMiNCDmDvWo45tKb/p/k0PezFbUP8s/Sfl2C6Bzi9aFD4'
    b'MHiZtJX+NX6j44tsNwM77XTMEfEWUYrZAUE7fQkTkU5eYj3KFQ6cNOfvp1fKZUIDs55e01AVSrioykOkPesSysDwfhVn1L1Qe/11'
    b'mSA4mFX6SRdz/4LPgd3e2YFmZSpZx3GtXMxAbr/unBJNLgFK5KibHxuUKrNQ2dZl083E4PiCaT2PgQWBsOojQnwXLKwy9WxUPguy'
    b'wxVm/X56vCC2Ze2LBys9LKXvv0J+XwgqAVcmnkz/TFd11mounqdv+ipeffsKjJK3dzOwQ01yXykSphxxyPZUC2zCMfo3ttSWEimF'
    b'bkdDyq42aZAF5WdnykVEEV/8SnKTmLsgzFk7xU0Q9GS/ns4A1hrl46YvcQvf3M+2ULCQ3F4famJFGFWdYWLHvu6p4C3q7A0oAHAG'
    b'3RPCpaZ+lRE7tO63R8KZWWkI2c7J6mJtDd4bPNP8cpR2hgrLi+Ex2Cw1/teqdixoRoafNAdV24ACm+DDyKP7+k6fB8o8Uc23n4vo'
    b'iyAlKxjzo91kLZ+IAlS7cktvyPVLQ931xuj2T/NeWj24kpDjZbpDtx7Vu2OvKX+rzqWs5/TZFO2Gaqwm0j6sifum/VNRcYtAqqoa'
    b'bGeZ9E5ijZDKPnu4Rniq44fhQY2icaciRfs3cf8QRDlUpeTdQGYKxx/6UC2Dg5o3mhF13rOfXfeP5CbOrKC7wLK3iqlDEleE4I3c'
    b'J4uzasUiH9r8QAX452/omPfxUUtBwDrFpKp6zyiu4qWn0erpc3tAY4JZayJPdAUABxtMF3v603W7cPzwm4ExBYkkC82/bikIYBcI'
    b'onjvnbekOxB1v5FeV3w9r+izQUPosrSRtngFr6kEUOBsbeNh4qD0F8Ul7/gxUaBNsiBtibStc3UMCmCi1Ri2T1y4fm3G63SaC3Sz'
    b'GtFcc1ofkGBjDEtNiQwv9pDtx9pV3rNsxwyn1rEX0VN1njSGMCotkNwvFimzOFbnBHnnT0bS4Fg67U+4wQLRmvgCK5G+06BAts/x'
    b'yH8K3MscPmujEDGEhmNiIOgIREn9KUkk7JqtSm4eC3TeP9zUW9a1v7MxkWBDlZycaXCdToSXI0P/MSo5NekjemdSJOutX3RFbE3k'
    b'U6NPgQEJb1StWvV45b+ui8uj6a8c/m6vOgP/Sj56ZkRUne9tbCKI87HjrMkDeWJNU41BtrDRlN5IFLtr9iGhhNzAiTZdvMme5e2h'
    b'eEvxPISy6t8tWFdxGZlefv6mIe3bURk8gymarILlZJ5GoR07Q0q+Y/16S+FFfRHbUHO36LziUGKyaNEV57Ao81wD0dy0oC2QZsfv'
    b'qYOu38pHqb3Lg0cJZs9wnzcaIOaeJ2mx6FBdBjIp3jIW/jKmZvJCG/f4hhLbtqF12hlpMlkyi7jtI/+jq5Av80pKDFvRU4Q4x4eF'
    b'Y5NWYZJdTVLKLo976Md4NNfEAi91k/YCTjEPrOyN6JQMGPqmmtqmLE5thT19lbAjynPLxMUPS+eBoxW9zP1hArei5jKYiXUQti2y'
    b'UPsa15G+bNP1kg0VmQxLTH8Ozg9rGVVC+lrxX7/nrb5utx73Xo6Z6mPhgSgznKaej9ZYAZUe83J/VJ3333wVCq19GurEI72aBtjB'
    b'xvE0sgNDjqp+O0Kl6nNZOzGBSBG0nxCzQTRiaztNdIPqN4Lb7wXo90y0ZR+SCcNqP22MnoODCRdqIuW06QBx1bRPZnkdJRGGo1BB'
    b'NxviTpykuJIdRBcIuLnNjCfCYHamtWeVNRSMJBkRI5mzGicXMhIG2xy6GBF+eqUQ2Iohrm3oqCpvoHcIH/oTXExwtiYiQeJ3qJaU'
    b'i8HWdlDqp/N88xJuyoI2GmMG+u3WpeodeXW2HW6IZAZ2CpnVc574wjveNgUmz5DExlA4953LAs8Au33hsDnDZ0gah+XM03Cb10nL'
    b'cLS2FOf3c7Kb6czTFhORtGSxNWNcK+MXygXO5AwignYHVzyJNX3rHHExfJ+M7aFXB8Qx46AZBz3kmBbOTEijk3o6mc47TawgBwXv'
    b'9Z+2KI4SavrRkDOvPoX2gcO+Cz1Ylb5Scg7hBKiez0YqMzlpB/i3NCootmFxv6V7UaJWS3nOpNcbkWbqfh/PPiEeuDLjDyfxNpJ8'
    b'T3emM0HuK6xMUOsIGPMsUflJ93LtYANbO7AckJIakjCtOLCUT/8O1SVHatHH/5dgdFQIiKm2msWnM3nYmn1MN9HbF5ocrssqtdx2'
    b'9Oswg+sT8tMvyLaNv2Zx8boDiZIjF6wGy4TOWm+aT9bdj5FTxsdW0oV6KqmcWb0hcvDkrf3+hG9G/jW/W2RJ5a6ytx3XUY7eASzW'
    b'z4QoFQ0C5JVGzZ9RaJmsdmE+6QmihAh0pKUWlgamXCUqG1DUfd/kfzvl3Mvk/xmACbQt6b8/7HDxMDBkoNCM32dVIw7DOBbNYKtZ'
    b'a6IJIE+7Guq1r1w17ldKn0VCBPTDt8xcezi4dD/aLMWB2pPei8boRMqttMgcD4pnHKPEh5VWOJ9ctZcpB9VgS+loedh+xg9dOe6g'
    b'DOhxGyu+m14JG8lICHYJ/VvTsjYRsmSpzxsF6HyFkuTtZrPnH03y7/com9XrVrGqGp5hyTISe7RM2+aFD5QLyq2BWwjVJOj/oTVV'
    b'HW2yXIwo9bRD9KcfuDoYc3MYmtf+YBbBZcnv1lMTOkEF5AhqM8KU+AoGLQg0iCEyBv8Q6mYDMjYPwY4QirbuRt/teqn/yTuFiLOg'
    b'KRa9O/VOn28yELKOcdEQ3h4bS7BT/z4TG7An5/wSTkq82KrgmRqFJ88fUbLtiEP9hoel2DyH0GNHTsh3ma+3FdPLbXmVxxvyCet0'
    b'hGy0TUWiry90oUs6PhcuosyFpnDU4qIoZ4Avir7m62oB2s+SS9wfdV5jLDCytymlnGRCf/O5AliC2YHEbNf1t88/wostxgNMfDkC'
    b'TDwNvLTS99VIxORIxcT05AD7ljIMAS0daXTMzY3fpqZUjgKVyzvO/jGcGdN4x6PfsFd9RN70ElAf/vZccy/bNzaKP2xc4Fybp7ov'
    b'ByMeOL+QwUkE2sAmAAa1RIFxPtVD/87PRFvef1/mMVxn4qS1nSXRNGMmY68LAuX5D/g8xKzTzjq3JxHCbbbG2rR1G0/jCLGFzzs4'
    b'f0z3FwEu5aVXIZrN4p7AKNpbw9lhrRIkSVX2rjgfe84qkBm3/aoim4A9RmpmhKSMjNgp1YuXHYUHkwOXE7XUuhJwMt+cgfU0tLc9'
    b'FlRe7hVZyi4JDm2xViOr59QeBhmV0ChODft3IaD9gU33KdP0azUolChXEdkMom01NdJ3bz1qmiZNAk5ANAQnxGVheupyRKNopuxC'
    b'VhEyXKs6i6oP72eaZrDAx5PxeH/Qob2TdRRfMFWPS7db7HaaiR734YJ8Cb00aseTbE7V3bVs+ft8lmy4o4bHb1JZkfooy7nnm2L+'
    b'/KO08C4GmkdGSg6xQBqnhhQBldVSYjSr3wWT9DyRCytOAXQOZcLtR7bquk72djkWn5yFwscP/v1s+UtPWnzZc6rZ3A8OEupiCRKU'
    b'4JRgvNOfvizkJp9/R5gQ79Gf5vnRB3mF967xDe4le94yrXOdop1B1GwJnorn11ET7PUUaLLwFhs0YWyErnGBqG1S+nQCidvNdUoG'
    b'a+bwsR9qlrrpjIie9AaTyk2oYUK7uHS+91HaR1Os3TBWL9RZ/L1IBwqcq7K+TIlmZjwFzMpJsP3qJKFv3WCHJeDCtZnPKXDFRMHk'
    b'wUivnVX6w5RLHnhgg1yMJyh+TKiZKeBllFgSNYiXIsbWrBxYUdMk/IanaIDkbSixHCWuIesXlsgjBwxpPY3DjPueH6e8wYF18zZ/'
    b'mvtuNHV9De8NXnjQPy1aTuJDjqqDRhPB6xY7/elJ/qA2rpe8jtL++fLzqHjiZ/Uo1Xhej0bzphkO+F0peEfBRa2p+PA/zpXvcraL'
    b'qvMWyzOBdUWdoARWi8AhnrMY/6Q6QvvMflpU0D3Bugj5HTkyVDNOCUt6hZIBrOSSp4BgHTr8hK4n2XWVQcSni/I4tc1lbaVhbsFW'
    b'97+vXizIYzK4i3Ie8yi06On6oJBGgRIqZPeJsSM94AYtrQWvNWkE7AiMxRmENxA5du5rBq9WeWktCN6OuknRsdlfPlNkgbydLQVH'
    b'alx5i6DxWyEZhjpf2wY4zULIIzDRj7HKyJAZJdVWlGUgit9oWJImWXtJ35GRxjHBSQYf4I4pwNicakU4kGrTprqA0IRkvBsBL2Ut'
    b'K7GnmPlO+zXQg8+24ZOY3GdnXIvgGIXMOhhhFkGaQRVteQ3D5bzVW1zpdjwGF3njzaDAokT4gQOxU5tb9gjJsCNbdLXv72KANabO'
    b'8EIdqcNFDhsdqbEA5yIAuXUxSXHqmaMgR7IlQtje6ry2iZmn/L5eoH5MoAVpAvxAJ4zQDflXsq8hk+OHZPmdVYxMJCzpHKSs5DP9'
    b'2xrEFXHpj9OUCDjJ8Tx487p+F1Klnl3LIhMr9Pj6YmDME8JlHq2QB9hMBMkjIt9k4JxphnlHgddbnqonnIhMtKkUqSz9cvXSJAUE'
    b'YWJ84Y7ELpy75gqWBh0Z6ZoqjB4ZlYI+KP47C+UQzM3LwFczXZYdnV8nrXXWIDY9/Zf8q+kgw6dQBjJIYkEBWdnsDBMFeY4SElww'
    b'COTDo9VTODodK6WGyuGY4XzIX72CzGT4oEYJN40rJ3tETefZjYSz7wjhfM2xow63s4LmeBKjLHsd5C5eO0ETjFzl7rfhfYwl3ySG'
    b'0TzjOnFQ6FDERe33sCozWTB7BApOFkmPdwXHO4dpJ9XrbPDxWVom2uTxIrOe4jB1xBFY/hNdJH1T7gu9xJ+JsEwpomVAQgVCfys4'
    b'wfkABHH+jtBi+A4sUCAvdV79Pj4NgSIUT1I8xQvO5Tltjr2QUiH7zMHQ/stxjyrlUwasdR6qe3ckBbiGBNlFXnRcJdcBOVs2D+CV'
    b'1fl8Y0FxWx4yqxOT1mxWsW9PzyfBlCo64oZaTIkpP3m0jkI27E9U9dEBD2JfP9/Z57NWYAbonhLsVzQ6p1rHpvqkmgdPJ6Y3I5DL'
    b'TbdlJ9VPl/+drA5wDOwCfG6PavMf1qke/RVVI4OXbbp50+dqLN2Hr+6nRRCnjK7J8xR/CbwwHXRQM6bA5L4TFrOQza4hwYuJNLSk'
    b'UKNBBV2GrpJmHuQRTSMgswEUG6geJE8Tq8m+36GyHYh6wXJHEN3BFKubfrsIbzFA+cFZVZ/F7JnFepyDdwDMvYzVmiUPuWJfGlMe'
    b'Vgwfn+/UszjPN2AFPt5K9FD1mck/0XUUnDne1dD2gNT+DmagJu/z362lWENzmKhlMoe1i70pr5lkg2N3SF4iLfg+r3Zn3yMVcPc7'
    b'l958exhQqGdIrtU72rbMNsld2Maztu5B5KU9ZIKEXGH3oQYj4Kfhhkm8U2mxmzBIwB0SNxL95Zpr2TAxPqxKtp3LmqbUKmn4uVhG'
    b'/XG8vvvu+y62ilMyHlMxqUCFfmQBToGOPvJEAdnLye9XQUQKw4syVcjAtd6DpHxNr5RfFx7Hjxqv2tk1R7BHgnym7cgvw/5hoyza'
    b'wnArv4PDBPriqbvQhkwSTHnDLHMnmzcqRKGrYRlPeyxjP7oe08G/irIb4uVPDNTOtBIEWlRs7hMCT6bbqGm730pjfSVIPu9F8qVV'
    b'VzbRhZ9BWFNRZSXJbJc6NAiUENKnyaXC4f4OTKcPOXciDTk7EYZJ36VNuuBiIdlsJ7vvAj+Wx3GoNVzwwgme/oWF8KK6ypnTZ52j'
    b'vz1yPlDLwu0QV1HZ66UOPxo/8RlfWSP+4KDqKxJdr1rVclMCf1jvbOlzmAkM8Z+9WVgqVoKp+y7GhhBC1bLTnVaPnF8nvLF52yN1'
    b'vrFladZzvuCrZynzeZZLPN8li3j3xZy8BsHps8DXFcPD8his2vyX6eYyNo2YuqNPY+dR7iJRgjAfwhpABQTj5dmorfJkm3AYDoNh'
    b'JaGLeTDpzf4ZF3R77Sqo+WY1Wrg7Lj3nqKJjtgMcpzlwv4kjJZfh79Mu9POe0jvNtRanEpgkXRN9UI7t4HEh7mfvj7vOvtLZugxr'
    b'OCpC7Jk36erXYL8IemwMekjhFtqardOTJrPHtZIgNfrPO7VKwdIjw37Yx+LF7uChVqqPqgMfIvPdOfVyVA3qg86ValZEvPWbdLQq'
    b'w3OPmO/umhL0jjX7Qz8Drhu6CVVUmmtCE5KsNTPjT4W9Bv5c/0cHRefjWvLwOpRlS+nJ++KG31g9mvihFvFjmtGAHBWCaLnrsMTf'
    b'gzCHx/SScabp0KJT/J4DK3gfiO2XKjVVclo+AHkx74lwxwcMgnObL/MR2WY9eUvMO0B0aP0cOhVXC4ukrYBKPsctU01MCbtWR37p'
    b'8rfw//d7nCHQ5Jv1Cfyb5+NSogBViAeeiOLZcsuzVqAcB4VCf0xjGZuIMUmZZph58X5EVIFXLE5DSBoa7Zu4WCsfPfXdyXYkgfPS'
    b'bdxTez/EWF5s5yJVmL7lQWsI8CEsf8XITJUES3ikw58wbmGMaztlir6Bo0fVIl302Af4ZeZb9q1kPD+UVT8kfn5l0m8d+/Kz5L1i'
    b'sblMoAiWTnxcqjbujNSAIeHHRxLVCQYasV5XM+DOtm5ZYFPNfo+48aCzIb3+0ySS/LBEIk8qIgWc6NLjdHF16Ye4UgVEg7TkGZKG'
    b'kJEy1Fnyiy6GDkaP2C0N+Jbygv5iyKC9tsidG/4QvL6Y1Xwkbj+8iZdtsM32Cpq2xHKlXps9lfo7qYOM4X+2pR/ogYxprdmJ7abo'
    b'aiEnF19oTz1qTYldp90xkQRIbj6GsVByjiJtEplJVqTfDTh0eDdHMsWMtONjEDzrh1V/8/Z1iFpwhEsTrng3lrS1Hs8JCbHPLNfu'
    b'FgC1N4YcoO8Q7SgC7L8DvOCszhxRFcKGyliOOX6Q7ehtkfEKdzOB6MprqmY/i1q7SjK1CPomUNk9VHNTn9xUx44TjP8K2Rbox8VQ'
    b'wwd09Tp+UWl4gSIP+3j7V/yBvlzZ+D+N0qmwsTehFDr7i5fvG+3G+lOK0trDc0ypOzsQMzyqvVZxxYYT1RnoRlZKEb26CwP2c0Ck'
    b'1Mda0KdrZNzm+GEDgvVuSUH34z+ZrrMeOdLRn1AfisIgOYcKT6sumnuLKeQ1AEDNT54LnDZrE2PCXyFyYaFPomntu9sfYfOd4pyt'
    b'dbfnE1VimfZKUPRTQ0gZgiAjOV4vG/y7K7dpfUF7qV419ud6CwMp37IeaxwmvbhXMaiVoPl0bTK4AWnnRX0uA7M0GGqOYDRmWtw4'
    b'pY3HZyPNJUMd9vrrJqYtNjxPW+gZvKolQO7AP60L5egfIculTsLIoCZXpY/17heKcdV6G17za5cxseHg/oLRvT1Z4CKG1fyvwTK2'
    b'48CQh8c+QdH37V+CKP7Ttpq5rNNqu+85i0zOYzAWcfkqN+jXZixNnJeZTdqTizhaGOG2Ry/I0kuZZBLwyxGfeE/r1OvPN3y5uc0r'
    b'bohvH8Spqur7Y+P5oAlLQkIey+/3UfEnkU7v3+bnzwPYmy96XtBkJmEsVKhEzGvBekwY77QaxMwSz7E+Exje8j9lt294zfNgpFkE'
    b'yQ5vEb+VJSD0vhz7zWAgg/f8fp/E6kN7oiARNirNjfdciNKgBbQhBLB7Pt9vmtZdyPiWQTdXdBAUxLFQ+sG+UG/qs37dyYtD9DBa'
    b'qXWF+iVpFNpTDXWDb6gDzxvDgGQ8j765q0nUCDJHRjoKf+RQeNJghcaR3dTQL9N+1Y6+0hcbZz0JckV5kyERv2Boy2CV/HGooljx'
    b'10TYv+PKituMEIYanXXT1NWWw2ngbDsXXa17yy/4KO49CUgcbbBgmsyQCy81VRao++XyVqUJMR57WbozQ6d23ImTWNA18+op5ovE'
    b'BgwMBKqRq7i8PWbCQjB0Bd3my2iGVOVTpQY+oBD60tM3+U57HEpkgQhTNSoHM/grwdmYRgYH/xE+YC6jnyyYFeHUfmSEZXjKxZAQ'
    b'vFFxZsKACpoJeXhinBn+d3lkfjCih40BS8LA9SSbDWORwUiwyaRqfwdjI/gDf6birSIJfsBOLGACoefkHTnXMqrsTjjJN5s1c7zZ'
    b'RL33ZJxbtkxRLKkpaqKm3ZZ9rbdKluz+B/zAOmxmuI8gvvPKYutaqYAk0VZ/g7w41qSG96PWEIulGjQ0F36f+C1pTsbTV90NghLj'
    b'epJSEUPjFpyPpMGpR7m5Ge/K3kMxPDa7vxomwc9R/DgDqzKVBjtPRckwRl2FWYIvImRsf0wUo8Iw9Y39GTqcnmrmqD37P6cKffDH'
    b'6XQWWOLJCueENEuPA2kpr94I3EHi8FLsnEODa0GVy/pPjVN+uZyFSkz37yrKrPNq1u83TiNfWWvXoj8clswOVI9t0tKVCJ+O+aTl'
    b'yIDzeRFreTZS51lriDSPAhoa9hPKeyQ86n1r+yolQk/USgJh+4NB9VkxXiLff0CFG5i7aIuDeFVb7gcK0gHSnlrNIdMd8V4y1WLN'
    b'qh+MtMB7iuWaJwt+fZvXOgmejv83jTwOZGeGaXTv0rmfiSs5Z0UFtSEQh/sIeY3PJQI8xgIreJLKOxF2gShC/zRpYtpJ3sqgoUM/'
    b'QWlqF6u9E6y/3VeVuvLcdpVqCI9/b2oP4tt5C+rejuvdoZqkQKsOjBlGtvYWT4KT2ncpUHIEYOAD4JIP2tG0HP5cjw4f1bVlnj68'
    b'6gY/x7yvXWmbvqxe8REEni6I5uLu+L5923PkUDqIPVsWLdvIx9EIHP9OSdtqcvx8IOVds9L5Si8acL/hvZVG+TTz6+uaQ2zLqEeR'
    b'j2M2X1ONLR+L5C0rdn2yNBLS5dXnXAd0ayZDnimvRgcmzEl8KWD7yqT2Tw/jB2u46KCt/b8Gl1tBr1uiBFyvp/Oib0u5W29Tb6dS'
    b'0/Oir3zipnpXDr0HPyMoXNbuUt/f3ldvHgXPnTi6uO6a7OdKpuhoKx5xtCJ8jj/PRLoEXWeWz21OqYkNF4dLtaqoCctiAe4i+f/+'
    b'XVQDbtBRgGoSbTwKa/kfxuRnwA8/ylgUesTJp74b0VWPBjiyMcANcEsqw21cdgRjNx04Bj/RB41Hw4BvCIIvCdjnBxJyS93Z1hEH'
    b'+NBekYW9d9e23rxQDPy1PfQGMr4/Qxgvl3UPIhaIRJ1jC4+RxHzv9PjhprwN0trE8ChY5HHsE7K1Nff0p9CP+S0FcKtD87/DYygq'
    b'+v5Wfah1Z86uxqeFFp/qOHAcow8LOr5/47b7oM+aS49w+J+h9BehZlQQHLcft9vljBfZZZgSwpAj9XrJl6Gn77XBr8fJd11qb6zU'
    b'RyGr57+Kf4JlLQhcUEE1FT+unB4WW7oHgd3nAoy/pT3OsiKHoWc2WGiWONrcFK8WCJw/f+StcEJGVBA0JTkd0hyHgNE1rqA1FS2I'
    b'IgbxhkN9SV8OmfhuWc5r+LpgMXHTA4a+HCRpf3REOwjoJ+6Dd07jfrUZb8LpzbeU7BTcszWITLZsBnZOfWQoSplRmAJMkAvS8EX7'
    b'QYGgGZB4jZWdfwnHNH+ChpSF8nNlzqKXhMs0lkmSGt7tQEYfESosOBkcreLGodgM1Et5mnJCPIxqQJhJ/2CiKHFJCHtwDU6gXe9v'
    b'heOunTnZ7GK2sjhrOmg3Vs8bLkp5iax2xUn+8LY18b3ucJm876LDsw6OzCo6xGvcKNDFp9ZORS/NAn8+8lEQgMYaWh1rR76gPzfc'
    b'u6qeAhvT886vCmnhNuvoyf/6NfbX7RGtZgrWiMZwDlr0uFcZmklarTjTc6tqcq8EOzco++tCmsh/Bj1xcBK8lDQodzkfoxutQyJ7'
    b'tYU7wVbL9ipHRkzoVDO2LkmBSNQ2Y6BUhvwjkVIMyOmLaUU8YMUPT4ZBPlLefkB6QAkNLSW55gaWuIoskJXtSYuGcEzOL4lvzy77'
    b'kk8v5FPIL0qLtJnEVqwhPo3EM/WN5rM/6f/bF7MO3QK5MVQFhQG9mnSNwpz4QlaAMcgSOwQ5Snl0luPO7mfIg9a76WW5DCVlEuRn'
    b'kThIAAVkz4inmXYyP4GLOkuP9V5f0/Co8iXb16Cz1wHdMvX/O5FpmrkUVJbsnPc3MftxOzj3GOzc4o3jtLuTVnG87JarujG+Rxdt'
    b'PIDcjziRPXzAsJBh7zrzLg15GM1cTpG7+WycYUUxlVJ1pVTjR9lAiR95BYnb5RINZlvi+gqxmBW/VgRBX9OWNmQiTFqP77YjWbgu'
    b'5MrMXynzUWeRUmTxPa7Dlx7aXLwO/D5H8k3qyWHK5iR7k4V7NiGMvtyU77Wqshz+//CE67TD/IujhMTfRjPgCLkpazAWeHqDG5hg'
    b'gpHwfaNABSHEih0yp/1Q91shueYlZ0cFOXz418MMAB6uc0Uj3A5+r98cpSQK0nHh5gJD/fVAXz+8zsp/8w90ce3TkW6PgrB/Nu5a'
    b'HA1lUgq8FPzoR0fb6cU0D1iyPIpYd/ShvRcgDDgNSWZm3bNMgkXmsEe5hKCh+9cqK8XD1QSAmLxErHDDN2q7+XPrPviAjQ9+XRZ+'
    b'ZAbKnOhXhxMGvM7iXY0IxH6M125doRjV/jeN7ppME/WoshYqhPnk6FK6BYcZlb3qBm+EOA0W5Q0qg50mg4T/lohbAybMB4P9gbLJ'
    b'bXdoKtodIltFtsMVNm7C6qvFyQzi+CGtM048xKRC5iJ0MwIbXENtDAvPyOZmp8+1YCx2gIAiivRa8wtPF7VMiFmSQyHj6PrFIfI/'
    b's6/FqPocZRDdqvXqBuIp1qvH2q+vYy8gydAHZOAm5ZtVK4YlDSEAtypSoPCmemdvNJ/6jyIZ+ZcmAkCOAuMLpUc+QocEX9m4RvIj'
    b'F9n9078VqLRD1ThZD/OwYQ90sxnM/1D4t1YhNWUAhehldSz6gKq34s/fl67Iv4B8WwGNs8Bx6xtqyjNmaymxzhNNMsjlFMKohenF'
    b'qAqSLePBrsZT8i8+dqj/LAKi+sj6sDtUAjupngPi3xeyHW+Diw/s1afWrCrGdytg0eHeBg7rm+N/qJhVMeA7RjMR8lt8sixFTwao'
    b'aKzfuMt9mikUwZY8RwqTkOU9KOMx8MIH7CJyWOEDhEPiHiBRFAGGL+7wQf1TIBWCnZav2PyfLH5Xdc5qdup9rU/RTo6hg66fLF2V'
    b'8M1RxIsh9G/WdhOKqZ/KGFChXwr7L4gjLJRMEi9hyi61ghZOEREu69Q2n4jnP5F5R/dptuE6QzwJzpH2LFmHla8vPRfmVq9nY8Tr'
    b'iBKwVrc1v+YLZbbaa7cvyJPlB0y1n1lmh1neff//LQqD08+HBt/nuFKKwhCIRdwRd957AlgNVW2JvOr8caXZ89ayGaRKn+7GH2tb'
    b'1EXzMXMaUhIS8h7oMXrBKY5Uo5BJFrpe/f7PbEsJHIcpoN7mckRIvhulMzU42i76pUZuhPcjxMxN9zg64tATdy4nER+gzWRqi75j'
    b'xgfc7yvQ1PmpBzQg+V8FypAux5y5XgzoPSOaQvQ6oHs8dxX3rL0SOwE0oDsRBQHfPFrKOI+1NFhPqccaP2n6y8ucaTcOBDyy85Rt'
    b'SjBZYknanlxmcBb9hvb8/x+3K+BXb+P7Cmi7ozNQx1Xd1XarnAmIENv7eV7pgBayLSF2UKIipxew8lEBCfPI0Ug3KWv2uLwSwAs+'
    b'Zm0aHgQyOy3xiIjSsILyX4VI+K/iflrPF0YdUYJosvpq9okJjXBG4cq1j0r1v/3QcFVaskOSm4Oyziulp4kI16RLteMQnsT3l3rw'
    b'4CoMzZODtgDgZ1l65xnQyNP91zkkbaBnYAcECZlqkwQs/PztTzlu20ya9KWgSh3xMWyZal6E4kJcEYN+/6nOR6tUwFc24ju/L1dQ'
    b'e5Nuf3TJoyvDsDD67Ly3UeyBVuBrCsb40KKTGX4kpDwTclsZIFx963dzuIhpMQa9/rzwTWZgz/DgKgyrlO+UWqoserYtTfKltLrB'
    b'TPSc1LAdt/ZvZTmzsgrE3KVLVjLMirNrT4TBif+VVvX3yw5NgQwHbC9wjSVtncGAUSa4aJc9Hy65QzdCnhKdQ+BZ5QCm1bjk9c11'
    b'5MAXEj26ziYesk/r/0aGVT97gq8Rl2wjJ1TJlczSoP1fzUH7sB0AZXdfuUPp019vTycXV9zpm2T6u6t5rKPx89EQjr98mftKbETV'
    b'cMZoglLgUDVPSkU6mKUcSXex8Olz63XCjMgYDPD/6gyE4ka6JORF0fH97PVN8SDARyKG708wKnxvqYFk+rLuNWmkkKf+HzqDx7TR'
    b'Tp0q6dzNx330met11+y+PLz/6z+oS4BkdPNFWlBwoeEB3J7vH7Lremff5NITWk/pvXYXu2Lwg2+p+W8IynUZUvIuGpmHO2JgYk0o'
    b'05HU//i+wU6WdMgOIZm4sYMnxLuPWdKL6i2QC0g8Uwmo2KpdQyyopOf2LVvy1HQZppIXS/eiJGXRTjs60ZPbJ0phB4f4ZdyWoSKB'
    b'pE39b98zn2ZjclVf54K5AK+Ftd2rv8vcpT/mQPJHkc0PrcPGlwPUBUWno75QfD5+L7W7pzMkJ/ZHg0iT3D43zQnWDN0pOPGuy8Ps'
    b'jMzPexM8efgz7BKbQtHQdbx6aQl6aPoolpTxbsD0Abyc60cBPcGRcbBTP0I6zp9/Bt9F1rJuPQ76m7yqhmOHIQy99P1YBAsa/qev'
    b'sCD/PF6YZ1Dmeo5/vjl9aHnw3w+fuFf2Z8BRRxEkv+t8pfZ7u7CRsdPzD/EWdFYpvpbqjmNUmcPIPUKzHqDaTeFBysoWcP5GY64R'
    b'19qR/q5gst1MpsiCNluFoAEYLs/06tgUNR4ze3A6aoTX3Ap0Nwe3eZzElJQ4P288p7xPFvinvBNwR7OxpBsq/+df3ELlTF43UoXp'
    b'Vbs1VuDzTn7HwcCg5YDnb516VSFvtYDlGUyJl9jcWeuH9U6TrzrqRIlqe785tNd5TCXD9K/FmDi6fBVwuajtv88BVQsWKWkxaPiN'
    b'BuW2me97XgZZKG0QLYqicQBwNQv1nQTjvwG57NB1hnCi2fjXOPcQYe4LDAkoEjNZwbwjhuFQM8Qah8R/yURsww1HvbDenYRxRDq+'
    b'EpQPBWVfpFrza7qo18XdBiSgzJfKFhIeV2x55u+fa9+8sAExH53HZFaEjAdotgfs4BT8Dv6eamVhpY5Gs77SZ9oxM2tcxOlq/vtu'
    b'2+8yo4aU7Y7XetO2H54LJ7nlWWNTr8vec59RiwLzi4GE7/JiAEOo07OEvliT2epK0Qcr4j+S/cd0BAiS5huPEoTQw0ELdwXNrTTs'
    b'n7J24LOL50Gk9+0nOJOCayPRBtrjjhQpqtBv6IwFxG/Xi9svNw3o+spRdm326Uoaoz+wQLf4WFJATKh+MKbm7ks5NBIsKhZaMkdn'
    b'6oVPf6lg39Bk40VL5AB5bgUCnlkAtiMnC+3TWqy/HzkBa2g+vIxChLhU2+cVGowD7+HTXhv0jy4m/k/S8ghJe6WUREYOjfMSAN7v'
    b'UMFI96uy/PT5XboaJjTqj775a6OuxRqTnGm6YysscYYhoIKZUEOvwVzdOueW2NOsrKnuS+WTN+MUs1EUosdMmyw+oBGBQwMfQEYp'
    b'suKIXuDopAdV6/u9kbmx33801YbpsEhQJXoyBKXO6VmqQRIU96SFGOCdP7q9Eem+gO68uEdUQDrIYNHLQdwfrfNhaIv/HTRgB+gH'
    b'VEODa6Jr2yfZGUzhEhbrFersmx7nzXPP2UlmyZlayW77kwFkFYYXhFl5d6s90Pliemf7M9gBQTcfcb7qv+EX0ScTNKB6c8XuqWiY'
    b'N6vf64uibPyy6NbPvC+ssn+K8eJqatCJQt076iCnKwhXEVO87EYfS9AQksbzn5x7AHOJ9Rlx3Gz9yjXcXJRkt+7n4s8dvrs5a44l'
    b'6BM/gR3TeTf40ggYcdvRIJVkIDtXXtgDc0QpHt6hTfsqlZp2EsGWK7mVRwlb5Qdj9P87keEDtrYDX6oIu11Zp4N/PQ2jPuLAwWfX'
    b'zeoVKA+T3QmTQdpqsluvivJRgxROBlc8z8EpapA6SbV07cTCDcm1YRgAjOkV1IfJEzJ+2JfjfwafGZiBNO5+rt2oQi2OJgJVrAR8'
    b'CpCkSHzXedKsd7QshduvOLW3eyF3aOMq7JYG1taVH2QFP3RCSsz3Y3OMVFiN/i2GpP8PK1QQoivHb2SmwTRa2vUUG+i8pg43TECw'
    b'TlyzhEkyKpv9g0HYXp7qLaJ2yBJ+BdK8pwr+BeVojHjx7Hz0VX650NjEER9byS6hQ9n/lRB9Xb8BIdzugm8dwln0m/GorRv8Pczn'
    b'RP6IeYUCAfW5DEUP2y8URXj8oH1NR1suzLyWsmBCfkaZhM9FDql5k8SVN+F/vw0eRA9q6avbMZLPjLLdzlZY06BtzdFCnCsVroWk'
    b'QWvjHnMaHbaFDrHA8O2FZKSmpcjznTwtecWY8Wj9H1CwnW13jgW4AIS+VzPFZJWFuZLh9RmuzrLOoQoaj0s8GxMgEQtq4GYpk+Te'
    b'2afxrjgW2B7rr6HLb3o2/djMFZ49k90hIQ+rlcHGslYVoYcU78d5bCy+npHnzgWUMk+HQ7Ek4eWfIn3IhXVdjonRmt8JBg35iWfH'
    b'uKTov+NKoiyykEXle1r9ueeBg4OjwIpTsTeujQaod4P0XKA1MXvKC6hnm5lrcEcWj9lTdsTLd/Wb4B3RnADtGMoSHtP2/v760bws'
    b'gL//FE0Nuz1nfujGt3zn5aG/ucVTfbr7hGJRJIrzKnHTiEydsz/1AkrOv4tX7J3A5YIXcS8Fj0Ex80QvDs06C2gHkKX1mqX1aiDY'
    b'cLevPift387KhcR1l3jxTBzUl9fGARyUl1YQSJhrV3/3Cdz122HJV8+8Z+dMile2MqMQteMvLuY7zS1hNA/8HBk5gCUXyeMxCpla'
    b'tzfBwzmfxbKk+/W7AxITBISf6EedWTEAEiC3zyRrZQGJn95/qDZHUjwhYTLe/qtvAOa9uxwilMcwplosSmC65l4V2uRbz/+qV9G2'
    b'okrkSE2A+u3ao+OhEQDw1wZN48t1LK34AR9iAai6Ez25u93bmrdifGNHkxcVTZ/U7bMiR89y4bWWFBRHLBJBQTR0WziDm8TdQ1Wr'
    b'tACMyJCHk8YvBLj6ehOYIN9crGoG7zyHZ6XXxrjo8vdvamnZo88RjdrA0WRbNsJfN7/8GkmE2AxzJlpB0xeHo2rpqVopEISYNtfH'
    b'iDjNUvRUimivAzqhRYVWKyslbELOsq7S6ieO5V2m18w48X5/v+Cpp0ArcvFK/k8mfvrDNf2uV6BpCQZU8wMnwtklGO12Jb7kefLP'
    b'Nxmq2mGjO5/8BlehPxfYEtokAYkdn7EEiIh2UQTEm32B5/v1w23XdEy3aO9wxY0zn0PNJw0KH9Ko2v4zFORnI25l3C8+a3VN120z'
    b'V2TF+swBxLBrV8fD0VMo2o04+/I46yXV+vuSwOBHhMvejR1YJ5fUH/15IO0sLt6CMN0ibcCF9Ve8t8KcH/9UcctrsEqfECri0klZ'
    b'YWqHFXap9jbC56+Vqa14y51k9zFMIq42XN6jc4SGODmHsBz27ZAjWlUlnUt4+W6OsxhMBg+IcqbnGak86hxKNwk8Qoc98xvYvIs3'
    b'fLQweI5aI/pQyAxVEpkCOWBkZY3kkH9SJJZP82oFLalRsNBYSuXx9gxms8c0zQqgvVAUcdz8SlN/tHQ3wSJ7YuXGzCXG8MBCI69v'
    b'q42E49v0fJJe/Z1tXUhz3SDHt8EOuayv20HtRZXfpSWVfHiP/oore8VOa4ltFi4qgim4cMmzvD6AqSTL2fmgtZ/jFRWAZNIo44bw'
    b'6RzfC5qBrdOvgbvzAcAVqoqJ2d67121m8Y9HZAE9oshyMSy1v2IC5GDpD8dFYofW4QvdSfoa14ot0LApTMLG9QnmDrPdieAw/oIb'
    b'n2Lwx9fXLdv93m9l/rwX1qPXEc3RitoCinu2dF4r/F8EnWHbAeZ1rvd/CwAxsu018rLhaps/g6CR4IQ4vwRRW+SC0xrqOXBjQwNk'
    b'M4ZMV/goLU/yVdjvGhkcEQpOqZuixgRE+0Wi1ABzOA41xwYMjozPiqv9yTqeGOjty4ZGRgRx9bF26aqeEaPmlnpjqA20gVNsDGFj'
    b'BxC3EYGvVH1qn4aMSKVJWj+/c3EO4Wxlb5r5Eds7vlvazVyE+j9Jhq+uDdBzaInzp6neTx4x2Rsn/U6lcIMNYgDCCiPWq33BLzdz'
    b'MbtEmhOyZSG9S2nGzu6Poua9mqk3YasDg/VDVll5ocHnVZMs4NhlnPluN7//J6cjWNxKzkx0uHSOfbdzld1hvqQuhhmzzzO66M7S'
    b'TbA+42mf6gkqt1HlqSc5Te2dMcaaXjC22efxBOvJmjuO2Lp167e3bdv2jOmP3nzzP3Q1TCW8ufU/fJly77777o9EPzH9QPTPnaVv'
    b'UEfpvh52ciXwDCrzL1THD0Vv+Pgvf/zjH/+Os0wspOG/XZq6nOHfQJsWEYPyoj0r4as96owrxZpMUJlid/7Uec/JDGBZjfGNHEaF'
    b'8unKkIBYWVKFds4QDobysF3YFU97bnTyxOHNN9+8TUwDM//dO++88/k772whxsBHYqxKviAwrvL/krLsNr1p06Ygfm/bFoFNflq1'
    b'rjIQOiq7mTqom/gH+v8L7tdZOkJ5/0B0UhT3koj/ol+J/qWzThw8tIbhu26zz9CboTRtvWSv21RVQ0cQ9TP8HwbYBZyhQDKE3NDD'
    b'V15jjlTTi8Aj7Dp1qOzWdi9BeQjkGSqYZz3qCZc1YhDjflOMcqDEgImJfl2FqaV1PKG8f0eZaeHyDmX/TnQTQQMhLPRfjF1dI9G1'
    b'H1aZk9yT60z3VUlAKN8fvLtt699y7en7iDr+gXr477r4P5FCQu11i5n9PSd1hYfxO8xb+6toAcqHo1XEbkFIiEcIMlP/uouqEINj'
    b'jY0oNb6hylFyVfYZylk4aJgx8wWobjb+jZdktYuxGTsB8ZvFLRMz1IA5RH+TmBvmgSwoumoQ39+16w7l+4UFQKJ3PFSBwfckoQFT'
    b'Kv1PXbQtXCeBXa61ua+uAsIa0cEkHPQbQcDQ4p+L/p3oGvVaSPwKTcVFJwZqp/tov3SITqoM8cbj4pFKW+PpOpuszWN3qBRketiI'
    b'7fbcq6POVN6IQwKF9Rk4Q81cPDJtc8Bn4oIl73Xmixl+6DdC46LHc3OmPtUJMcYPYBKYzoz3P0Q3RZUFhIVADEvMbH9VZl4PEc5Q'
    b'n8//rJMWwTnl2ZXuyfcR2ogo/e8qIHRf2Bz+AeHgMu/4VED/f0j6tOB6p5LgGjeone6mHYs3Ks3CKT/2iF69JrE9xMSBjlAl94Oh'
    b'AwmnmylPqRyu4ullIaCHatQclEaIO6y9yWh5VNdoGE4oDeGxSTQRGoSYBO3hf7j3Zzy+QnSyxFRdBYTy/CsReVOZzT5VQGm7EA49'
    b'1PnD0hDgr0R/LPpV6b66Cgjl+RHlYX79/geGQT4VQMNRugRbcZ2f+tTEQO13pdsyvj9d95ZRng2icyrXw5C9YeYCt+o51x4S0CL2'
    b'lG9O1HPPjv1B5XCYumytgZgRr3WKC6HzaBPsHdB1y7FRhxgDoXBQTPtN//eYv5qRUueXKR95E/P+e58qoLQQEIlZVabrLAT1iHa/'
    b'uf0//i+Qfv9NVQHh4cXPpq9ZPEc8X4I1m9MlAXF6EoYZYm58HFiRucSa70kPk5mFaysknPe0NeRK7draeHmoj+1hVkM2doSkFTMa'
    b'LCVNWkRPQSlc/jBCxuX3iTpKWoYyynMOl1W9kOGuUpslJGYT831RjNKTgFCeZg3iFz4VMHOfnq4zBMT/bO7NW6EsAFTmfxX1ICBi'
    b'mPJLGN/5z/zkJz/5Jz4dcJ5flJ71b7o966hD7RJj4Xm7RsdSBLVRfHnSFCYhFaUFt7S7rXVnS56um0hRh/LtNd9EB80KaJ8eHejG'
    b'Cr8Ij4NW+1RXUNa+6ahgaB9tXaqRsIzluI5f9mFdb3hr3OcAZuaeBERZVdcx0Y+2b9/+e5B+b07pSUCozj9y8UpQmZ4EBP4NyvNR'
    b'SUCc/OHm3b/t0wELiKPTzxr39WuexafHDtYAjloLbtgpzkIiRZCCiNm6kg5ShMGfocWntumtcrGOcEfJVOgtC4kjlYb4sw3dGLaD'
    b'ixYOEBF6K1lfYXDl36SX1XFRlvJgiDlq9YuXsn4SQ9P1IyCA8u2ani0IRkv0EUQ9KX22BIQF00fkTQKCZ/PpQCsBIfoDnx43MNze'
    b'4vZ5QQw7I+KTmP8raudbdf46gsLCgL1hPqUcnazO7+phxeZxypjvPlbZ0d0mwXtgcKOf+kG3+tTAUJ0YJpN9AvWr2X0UrWMiFnMN'
    b'ICBg4IOiGM9DCAxv6HJNdHTa0Snq/Ltee2qV6W2IMW1f+FXpOWbYFxoFhPJs2/q3etYGO8WYAOGw2ox6k57d6QGl/4uy6o/WoHx0'
    b'itgLiMWKzY2VyyuragDk9fXSis2+Nu2ZNegmi92DfePX9SJ6jsJbBhJX9bDLUJK2GCULZqF+/WdGg5gSEGpa3yHCRwH9CggAwyov'
    b'3pQMKX4qYkOX8IfQ8Qcl5v5lry7OKtOPDeI0gsrP8Su0Cp8OqB7sLWGDIJ9+93xfIwIExHsaYtBG8UNYk2wMaBL6Hw5MzYJD+e/0'
    b'sOQufju5KyQcWNgYGrt57aNWGsvIQTdKTx/r0D0mOtbvmEgvgd23TnjMRgzL1alB+gURnusmWgXCg4+TjED6EI9FJWOIQQREM8oM'
    b'DCMmzeLH27b9pZMrQ+V7EhBAeQ6WnuNas9ZSrtMC4igOWj49FpgOZRDGQlT+TTCse3Q6NobFR5JNot/wcU1AGCWb36fms+EEo60b'
    b'flH73duHR5eoksElwRKVcFnX/WLZSKTwhdBvAspc9DnW0LOnxjIJBYLNnHA6rtlj6SdRp4BIUPmYBnV9UM+WbpXpR0C84by69kxH'
    b'KGs7cc4C4kc+NRag11c7Y9ZtPxo0abRF0RXbImLhlI5n6dSiUAlKe17nuvpGlIEWojLYLVInfCZdeyygFxILq0rqD6HpZqxgawfl'
    b'JVR3mvLczjDDp9LLv+6Xf5Ihhk8F9KII1HneZcfS07JfAeFZgz+ml+Y3433KKc0uzUUvfYZruFhlqFw/AoJFWnFtlzmTnsVGzNBq'
    b'/Jy4YY+NgRLNWG1sh9siYQuKNk6Hpv+n0Wrd02/xqQJKWwZ/0KlVZXDyUa+IcnTAGOvHzw9IN098B15MGCx1PFA1aIXy4mrKBjoN'
    b'O1urTrw2r3kYgZbSMsaezm1Hi1D5sQww06+AUJ4/MpPhDn1GdFr0a3pn6rJwwEGqkjt8M1S2ZwEBlG9zml3x8+Atin3kl/wvaQ8N'
    b'btgjDgK+bLSmzD6aMyI9KZ09Nfe5/dPjr0/DbbVNdttOWsaWqvYH2rTrS9OhlReAjRR043eJYgpGx/CN0Etc6dM9Q3UgNE5ZOBxg'
    b'GOJTM6DrHPSLr+yLMUqwgPglsw92v75WUUAsS2WaKRh629a/VV3/ytl7hnv8X1OfZ0ZOVhEQujaGyF2ilvdmoRHemi4y8kgzdmgI'
    b'Ou518gzEEGQ676fOuw+tV8fjHgoTQKaS16Pa9ZPKGx6TOkIXxV+VXAlGEn6gWKeRhhpS/fuytOqlvuIXTDzMtrMUviaq1w1dqwi2'
    b'0a+hdC5g6z8BVehloXeqWPYlIFguzuzFUdEvTWgSTH3+oIqQ6QRPW6bZEegHPlUJys9ajoMWVNd8PIhdYowMkxgIV5WYNC1S7Kit'
    b'ql1ia7jsjuuqO86zVRlc+RhanEodLqRrNmjYYwk9yAbbA9JQg+Xa/YSn22vtYZ2TZkAfgZmNs5bMO52cfNVx/56I1Z9VgJBJ5KSR'
    b'ARoFwoajk8YG7v2Tn88bdFz6/7E7rx1d1g4xo5E0B+KnPO5TXVEKBJOGFvtauWqPHfQgd+lFYIThoZIbds9b+6vMYUvflkyOZqJz'
    b'aQiCESd6S6efsV/8/sickdEn1IawK+wXbXcSaWXD+W4Ji7bDX51nqMysW+WZPWsf4U4t4hqVVoWODfSAWHRjMZcFRM8OVKpjqyUv'
    b'TN7gMak0PtBFC4EPEQpOx/37LBLX1+1pw+GMjJaIUAUzwhQw83aVNqq2erCdAb1XqE4WfiEQaL+juxhrUOjBkhvqJ1aV6OW7rlZL'
    b'UBmGCVdFlN2DVJWQWc7HoF5Lb6JMxVSTjiwFP1USDpeS4MjIGAbUFpllS0GOjkprHsiAqDoW0b7NL8khqhg6TxTsQHXAQ41PfNxT'
    b'deoTeLwX+xVSHqFgreG6XuRGpSVHFdTA4x5upAVkh8tSX/mxV7w4TsbLjNkFtjK1kyfV7nBMqjTToLxMX6Yt+k8/+uijfa8r0bXf'
    b'MJ8k4XC6Ls1kJGGmPOuH7cseoQ/AslgCcbCUVkz/0PqyZsAL5Fwajoh2okXoWEx56ndoFyLSX3RyRkYBtQs6GdpXWmHJoqpKzn7K'
    b't5T8boNEhqpsjExQOQI1l2cAr6ntP+rTkwtL4/KD3yDNpyvDPX+zLQID0AFL76PevYthB2O3MOroeLc+2EHnwU9jfOeRM4YGtY0t'
    b'7sg2i3Z4luJomoHTb/x8YOKWgZGUTid0LGkSnQyXzVD+CJ0gomzYHUQ9LVcYa+hh1yEcxKhprQYvYyCrrMrzwQ7zQSztERZIcq5x'
    b'vJzHkh0NorINJGP+QO2CRVf0/CecRBrrLWhLycb1uqhjpGqdpw0SX3VNj17EycEwTWlid5iIUAaVYHtEioadjJbsUdjX+ArprPIR'
    b'OVjHM/qwsShGv9el4UW6ZsojmiGQ0CYkuCYqOlVG76CtuJNBrY9Nb/V/pf5jCwjnO/3HIMnUY0ftoGz36ga30d3mh+RrcaJfvhhr'
    b'6AUwxkueYcloybZ7PTlRqUzseWhVriQc4mVjp2BKFbvFDhstz4pmCAflwQGGQDQMeUYmInDG3EBtYIU7kw/Vpl7SkTgkzKIVK4T1'
    b'mx2vZsR46Beqh1CKXDOt0uxpkePEgd7aL4GXkTbn3aBTldUpaw+HRBf0gostzvWCcZAihgQCAcFD3ReaNQQEktLXiXDNTkFpdvh0'
    b'xoRDHdOX0Rz9t4DaAB0P9ofULtEW8H7cpeMqtbUn9PtlnyucpvqF6goNRZSM91yr4zZ98wJ6EQ3WWr+cngwyys+4rWF9Bi/czB5b'
    b'++mIAGmwAisNQ9J++1AQ8guB0pMLbMb4wp0Iu7W11CoBgkDnkqH7Km0KTdTtlPYCU7MB1HbROrWdnmNC6hoY7qmLOpOAmD9GyW6w'
    b'9IwX45cDk77s071jelOeA2gEFg5XmoWD6mffggsedmBISgtwjjSPG+lh0FT8N2PcofbhNnfJQ1PaR1vPXp1Hk2A/WHwiHhOt0G8C'
    b'zyJcSE/GdjqZnmIzqCy2DMpRHiHEccamR/MeeikbzKDpJV1Fsvp0T3DPcMkaBAFBiwC3+o13GrEqQiDpGoz7UCf3OH/DWg/9x9UV'
    b'oyZOXuMTtSejJdw2mJFIw8nDSuu4xb7y4HfzMWWdFFAaGijMfRjhofbUk4Gb/CrL0oBo9+7M6KxGZ9ObUYGNikWcPRHHy50kezuo'
    b'3FMWNnhYFiqf/jO/fMTXwPYR0p4Got+MMWeE7lLabvcyzIFnLWKMwbfVdzxtrRGD46oqswzK95ptWHumpr670Mmkv0662mg/m/Li'
    b'NEh7o9600hn37NwJtQMMqJcUQwNemo8X9QF6CkCrMklLKLQB/ccSHTsbuedAPQxJreNO2yEalpK7DOlXRPPXmjzGcMdzf+r99Xu9'
    b'vz9xRRr8YPT/7lb+CsqPd+5ZhIHaxEH9Jl5q2pqfmbiemFpl6KhOp3aOcFC9TKsOFK9jXkAvCYMjkjReXr9CIsEfd4uIeiDcZy+7'
    b'RyBM/osiBAA9SvGBdH1iW37ofGMZmWq+Q0xH8KADOqKRnqMDchzJI3QUSt/lrBgKWefDULKl673yxq5YdCSU5QhTizpu9tQMt8fj'
    b'FlKpfbc1kma0gF2kC28yv8QLfCRnqQwEi8oSUBSnFyLwLNAxfB78kT72dX4ztTlt5HyPeXBdkx6j85iwopdcxuxB3w0j5E0PJ+gA'
    b'8GMIjcFj/wg/oOPahx9+8F1+W2i03exJee9W21kuwm61TO2mJ83B7fqo23OyOWCD6GgDyWgB9+DJkarQJPoREpRpLqe6MD4mewTO'
    b'UYWtQ3nT0AKtouPQwveJ0YvhTNf4jBnDB99a3+MG31a/8VtY2izElbZGFLNmbltMM64XDWWrBNUbazOa2nNfnV6GAfPpBaZoVMlw'
    b'iZCoxU9Bda2y7eGI1M/w4DTDn7d20XUumt7EGw8fqmLwyqgfDB3KAkDfYqe9IPe2+yYeahxIGoba1ND2tFT9YXNI7djHGX45GX0g'
    b'CQlL3CR5cUxp3puzJ9CoqNc2hmljphqZ0nZ5wVfXoYXOo4WkeBMz7ycPPYYOfaeX9e4JPhTv30bJ43xXnZsRir4MtSWmPBl+MLU+'
    b'I5Shzj8iJi68c/uB6iUOZSEc3H7P696y5lAXkpBoMuy03IugKgjbZeHA+otYskuafpPWsAlKO6A9uAc60NxT6d4wkGEEHb9NTcYI'
    b'hJT3NPQ+J7FfRQh+fZ+ufjTKu9LMe1m/pw2OEuwqu1xpDDs+7He7PNXHUOd8Eg4+sut3tjnUDYSEXm5h4BFxxM+hr702bKhiN+U3'
    b'+G8DUor9tyYydYDyJCeZW6qjUT1VA1N6xKXQuY0k0RMp7f4q+0hkzITeHXE8nqYdOCmgdL4D3+3j1Nvr934L7rYR0BOscaTFfvtV'
    b'B7tu46yU9rw41I+A0L3iqUuYQ+pInRrb72XNYVjQC2YK9LAlcfJZR1is70edpz7V9WWPR4vl4qKunmxqSG+loUjztXXuCd8bXpxL'
    b'XD9qMAIl+1P0Ab235L9wSszW7NG4yd8utrfTcZUFBKt5u35L5YkALf5mV10W7WGtqGv5Zuj7J+2DepLmwPfPU5nDBgytF03Y8GJx'
    b'FyRG3cU5Z+sJanjMTR9JQxjX33ZzHs6J8MREODXYHtwjHaDBIkRIo+cTpVWBDUMO/SeITcuoRPMVeh9MJ7KAaaeOsTkM71D/b/kb'
    b'4RdTDB8QGEpjE2cE8mK1A7RNbAvknWFbaAXVhx9E0hqO6no99/T+9syEpG+dpjJxystOULOAWAauj8gS7S1JOPAhrMIx5m/L2J2A'
    b'cIGhVf6GeyPiALzcaiMU8jlPO9sDQobGGvei424atu+1ocHqP37+p1WuJ4ebSYPeAdrhU/gk6HiWd+XZoePW0G7jN9/ZTEecj2Jn'
    b'Kf3f4xmpGB7quMWaANsetAy4QrraUuE+r7w7dP23dexZa6D96BvuatEmiYs6lrvMjz304pnLZg0FHyKpcn0FCU2grCgFHL3ZrM7a'
    b'VnGJRqB8zVNjbMsWU2cIERKcnz0UU8MuB89FtaXnu57GuaoTBx+ExnxQR0Pgu+eNALHWEOI7inaI0NDCbkMvb+ZDfQ8/Bx0jfoje'
    b'GwZBNDq8EhfB/Dp+aCFxoFlIWOtoXoTXV1g315V8HMqrkrd02mkrYxagj8CmOZctrcszHH1vFEyDUR2bpjWKRg2BRupGrPHtTO3B'
    b'DSNsD05b6bQrPm6KzIJ+r3GvF16cNCb9PoOaS136vXj6HsQkfdhYRhVmXoQgFL21ju/5XWA4fraZoYHOoWUgAAgHsFHHcy6z2+fY'
    b'1Jn/oaXpGLFGnOc434669XutKO1fQWzSvnt41clQ6IKFQ/LVQeh3NXRnzBL0kXCnjh20Sh+J3mRHqXeoBapzCw1ODS1mPxIQFko7'
    b'6B6LXi3S9JvxJ1oOvSENZw/nEAbKf8JCI+wY+v2A/7OQaJGE3SNu8GzyOuM5HNl7ZIH6XmLIDfpOy3knehZsBHipFhqaGY1nPRKF'
    b'20DnX/eMwxbXc8r/D6mOt/z+junaKfp0rLUhD98NRkYwWGgQCKY/TW16popIZCwDp66kwfYcEyJjFqCPsgQG1ZGPhHBIY0B6jr4W'
    b'erWCrrGrlYDQNV7x9TBehu1BaUyZfYog0G/WfyAgjnJOaQQKIT89WOpF17hX281/BIZ+U4Zes6GX89CFOAQHYRQnzyoQALq2tK2Z'
    b'3op+3pMwLO/LTEyMjtAM9PsA6bw3/0/aAVrgtJ/ANBMu5RrxX+BZlVYsrrM2ss+dA+m8r49FhfEYIaT/LNhjJoGhy1Fdd0W53l6g'
    b'8hip9/FsFkiprZ0s7j1j9KAPROCXTf5oUCHV1SBqCUSruta5V8dV9hkPC9iXMW3tXqiW+r3BjEHcAJayM3Y+7XNbbISbnqufZgZ2'
    b'Pkf4RDQt/ccLD6eti81z8Upb47pp8G1VZJhD9T0vekn3W4trr+piRgFfAYQbTHcYYebTSbBdsrDD65XZCIZKLJNOwnC177/YSg4D'
    b'pZ9/K/esc6xxwRjZsLW+0raX7Tx8Axs3g2HNrKGplaE02gfvqu8Q8nxz1ZG01U9KbY0o7fMv+vQ4Qh8rNvO1cCimnPiIzYzWK1TH'
    b'YjXeEx5KUCdOOp8mY1gySul3uUdMsQhQP0mjB2IYQW8XKq7qJIAI57GfpLD9GDFJu1S+b/ea580ILdVZhh+qh3H6NRqzhRrDr33l'
    b'uhBczgfDs+IxEczZMIULxCArlP6phSE9NXQLxokM04Jun4UDhruW2o2u+R1/FwyFMc2rI4KWdxrDxPSOlZcVlgVT00srnevy7gvh'
    b'qN+via6bea+Tz6cGBtqG6twgKozifv8I8DWttKiMEYYaLJ6LMS2WBIQFBgw60BiRRq868JVIS4ZTtONyY8VAxjnG1GGF12+Y4QLu'
    b'wS53QMm25MfyYdKKPUT1O3kJflRmav1Pxk2NoVs3TJ1bj1DwdXAYwhZyA6bTvR5sEmQRm5P8idy7N2yLaMGUQqRt0Tt+1O8Zxo5n'
    b'1xHhh5EWRp8hYBLIL0JI3kRYkIawIq30ndZzjvQoVILOpdmiYqoTKJ33/hHPoGMthkJdAxsX77BVW2r7jBkjDje4TSKMYXzQZMDk'
    b'uLMGbeJeNeAnVXfDVCjQuQi1r8ZVDG2UxlQeWsN5EQxU+ETod7LiF0zJ/ek/AqLQIPSb/UQI30/elo0TptK5iBSuY7EiVenYPa7Q'
    b'uNMW8voPozJMwVayUvSS16SghTUY8CwMqJPoSi3D7+lc0gIQhm2HPkDnd5uRi3tkqBDvQULUSS2he3mGb6r7Zd1Fw734Prn/jtfv'
    b'BpW/S3WFb4wFAs+VhMTuQdtPxohAH5Nepdg0GPLvM8EoNU8hqt7k39AwNFBjxtsz+UMUtgMd8aZEENxUgyzsBJwXwWgwdajq+r3W'
    b'6vsMJ60EXWdjyqO/DeNtzll1D0Oo6kV1pif/+26zIsqDTQThil2hpfVf6c/5+Y4nLaUddC8rLSDSQivSnk1aT6fyCAXljUVZSdjV'
    b'CX0HjKyttIZL3LezZUwK3Bsz7x69gChpE/zf00oL6BdqQBjxqLswwAH938D42GPkWDcA9JtelzS2cSt2FjPzYgQMW4UoBAkNVtdo'
    b'6QoMUynPKV9jhpsxPa/LnyAAq+tEQBBZq6NVP92PNZ2TquMlhh0+HeDZzVBdNQi9c2wJPFthS+AoQngixAsbgv6jOaEVFGtZ9CzY'
    b'Q4gP0veq3mb4Osx4JK0h2bAgImDX1k4yRhD6yDQy/Apm9Awi5rUHUksBPTGagOptXnm4xj1mw+Y8+r/BvXrDfgj6T/BdgpkmAfGa'
    b'y9P7t7TEWxBiOMNIN6Mxmykx8MUwQcckIDC+id/v/wp1IAxcpAEefoQ7ut8fw6XN6Vn13Kj3XP9KN2ZSHmYVImqYyhVT0UrbYg0I'
    b'O8czegfYd5Jj015nS8Jw4O8F/M1YZIVwKtqGnoEjNpViBiZjwqEPjfEPbeKmhUPSKqJndY/U91RYO6jel+l9zfRpui8JAZikOX4B'
    b'rts48zDnj5aBUYzweG2DmKhhM8UIs8O4M3YvV1l8MziPx2YSELH2QUfKwCAIy7bbD+oc98Isx1UEloVb7JbuOiOcu57rJRdpC2wO'
    b'aSrYSVG/7yd675IwQpuqfccp3Se2mUO+BlS2NezXMW/oPB+hhsEqy2BON4YYdigNg91BGo6z1gLVDTMyFVfMougaaQ0BavYMhlYa'
    b'C9BwANrfPDRpBdWX3L1PtRrDI4Q4r3yM3+9EU1BeBA9luA7TqmgsM/wImoHWoHxsg3/Nw471pOu43b39/sjYAcrzop+rPHtTDDNE'
    b'p3TPb/k91dqDqz5sKnQUaFvcQ6yj8G9iN7ycpy/nOcwgNPJLSZtQw0gOVqjKNKChxXBQ3fTGMGaDvSJB6bvN8DALzNvRNdiMRN7Q'
    b'EJxcQOeTYTCY18/PytW/9/AD7Yqpysqqu/Kut4AIN2kxNNOC3MOnrQyIStc4vxAGDJ1wIONdF8+m+8GO81SrZxgUqpdnxKchvnl6'
    b'vxYM16XVvJ1nKDIaoIaxVI2SsW4xpUXD8e8rqML6PwxVk2EEhrEZ2gNQekwF0svSkzqZ9PsZLuhnw1BI6TA3GkAx81GG0ve4d0+9'
    b'ffgjICB07CsuhcqFkVV1nEgzIfq/00OP8ITUORafkQ8DYLGrGVqOzuEif1b5Bor/2A26xr3cC9dHGFgwJIcntEf20MgRnzLaQ42E'
    b'Roy/QjHLQUNyI7qMoNBx1qJC0aDdkFG5Y4Wo7oW1BdgJMHY2LDlXGoa/0xYoDU5ELkdvzRAqhk/6HQJC9DEGysjYGQ0CiRB6KpsW'
    b'sBXRtZSGx+lB7oNzPAOE0PDzvBYVCDasLq57ujkBQZkEg6jQGNJv3Sd2p5eGdf2MCQPqrxrPizQcGpCFQ4NGIdqp80PvbXSdu3Qd'
    b'dpUu/CP0PxZ6eagwwysUJyOr/EwBspqSCE36+eAJGwQPK1vy7uxJQFCP8m5RXThVEbtib3pHOtew3kXnEFbE7MDQyrQnS7nR0hg6'
    b'FNO5w4IFIkOJcLtPgsFHCNsLM0O1D2My5gFoOGrQL8NYJUERlnX/pjfer/PPzmYjQ4CJGYltsLKVc5PuCaY/Wuqt6TlTpCw0kUID'
    b'0u8kIG5WFBDLqRdCCHkYgUaysR3Tk877Ub5ZmCb87kLdC0F/EEQI8gaNwcQ7WF1RY8rI6Az1PoSjW65Gl+I3pAaXfCgYjuB1t2pU'
    b'jFtW27eLYH4EGQbOA6KG4ZH+IyCYQfm0CsNQXoQd4ZBoH4JBxzlfj6B74DnwceG+rpc1BlH6ZmgM+Lrk+JAZ9UMNC5WZRojKHDMd'
    b'LRohvfV2MQ5GuTl3rNE9wDjMFLRkCrQR3StLq5e10wBGFb53Zm0YRoQvB5pd+ial74OPxipRLU5VGRkdoYaGcxNje3rkax5uhP8E'
    b'DdJaBTMJaBX0WOp183x6XdD7ZSMl7B/4iOBE1vD+/T3wFj2mtJeVv6/AMBkZA0NDDzwTUblR0xt6MH5bWNCIif60UmnZl78P6P0R'
    b'MYxt9ohVEUGDLQjCb4Xf/s8OWbtE0uCyUM4YEbgB06sx/EieedGAU2O24MAWQM+3WmnEnMwW9BbAP0Lv5z4JYBZkoamxE3YIgiSA'
    b'S0ICH46TonXKM6+3D8gYcTCOVyNlGpI4FBjFkiEzGnZq1G7YeA8yDEEDec4GztrXgIwL9A5iez0JBXwWELQxC+F3Vbw/3idHpaG1'
    b'7aCMjnkhVcZ4gbGvGi6xKHDXRliEYdMNvjwfDzETgvMTTlpEUnqW3rDVeopJAOq/3gW2BIy5a0WhJYgipBvvyO8nDMAloYARmPB4'
    b'GItbep9mZIwdaMyiJCyYh0+xDQtG4AgjQD4PMxAqjlmRlepZWeOwZOzG1tNxKtnjA3vNsoend69imMUU7A2EQRIAiZSeCMGJ4Nir'
    b'd4ANouNalIyMsYcaOVOPuHQzPVeo0rglc2zDKGVmOS5mwRHodRZD6TeOQd8Qk0ljmRvhwXWxp+gecGt+TPfD1ClelOwHgpALb01R'
    b'wzOVn5XnT0MvlWeVbQy9RFlTyJifUOPHt4KFVwQrgZmYs78iBgmDXOpZlRaOWfwmraSCIzSwZaBt4M5Mz8xOU5tF61QvRr7ndHxC'
    b'ZVityWIuVjOi0dyNcxTEbxHL0SPN/yHyLTHj67bCvkJ9bHa7Rv83ihBWDI2I18B9xKY4vr8GGwLP1eIZuH+GYHt0Hk3p0Wy8zcho'
    b'ATHJIjHNA2IU1Gl6UHpfArkUU3llhmsmzsF89MYQ+Sgrwi8Dj0q0FWZSqBOmhBjyEP+AXhshk9Ihen7yw/QwMvUUTM41ErMrfcb9'
    b'kAal+0JA6D9ChA2NMDCGQNC57KuQkdErmBVhdkNM9JgILQOhQW8NIxMKDYYtfC46CY9mIl8ValW2TCkf14ecxnACYcR9IuTQjl7T'
    b'MzyhPPdMqvE1I2MkwDBAwoDVik8hONQTvwET6khsBYYp9NKpx4dZY4giCiGSBEk6dqKU34yPBoABlXqpHyHF0OKIrr1L90LsB7SC'
    b'Z0Ss/BzaMu6MjIxeIWakd0ZlR/MQYz8ihn1SxNZ72A3WinD/xkC6hRmFTqQ8+HMQcWut6kIQvaTfCKUIyst19H9R9lrMyMjIyMjI'
    b'yMgAU1P/P28LFlfec+STAAAAAElFTkSuQmCCUEsDBBQAAAAIAAAAIVw485/ZlAkAAPAcAAAIAAAAZmxvdy5jc3OVWVlvpLgWfu9f'
    b'YU0UKZGKumCzo5FGmp9xNQ8G7CpuKCgBlWWi/Pd7jo3BLJXufknR3s7+naUfLm0pakfW7Rv5LKv+WvOPNK/b4iV7q8rhnHqu+5gV'
    b'bd126YMopS+LTLbN4Eh+qeqPtGrOoquGrx8P1kNHWTtX3oiafF7bvhqqtkk7UfOhehVZ1bf4BUv6S2Ttq+jwXnquylI02YV3p6pJ'
    b'3Sxvu1J0qXd9J3C0KskDDZnvR+OG0/GyuvWpF1zfs5wXL6euvTVlisu8dk74K5rhSdR1de0F4QPxo0fi+4+HB8/1fMqJexg63vRX'
    b'3sFBwpLH58M3t2O8zeC2G3kJ9da3fbhdV43g3Xzb89xSnOBG7hYe0MPLoZt7PgnUd+SWXkRQyc/ZlZdl1ZzSouaX65MXXd8P9Ehf'
    b'3w7Mv74/k3E5UMtRAOs+xXUl/sJCXz/QAgW/HvC3aq63QX21t8F89lUpevV1EQNXH0XbCUdZcfYEWYv3jNfVqXGqQVz6tAChRLc1'
    b'NxAjn/+79UMlP+AlONQMKWimEE4uhjcBZj3xK3gT8GrsS1xiieodYxCJwidoYu01+wTPlHxOzjJqQFIZSKl9tK/+FUaboSIRoNoo'
    b'QxrqxJuoTuchDamb1WIAyRzkGY3gHF0/EJcMDeqc9THvyLRqUWfkc6TIizwvCouiB2ZZ3Qv09ivvKg6/ze0CUVOkA89vNbgL/Lvf'
    b'YcADBmaCaZoLCTZCwlq/f/xhu/1DFBZCsjFu0SlG8io82nenP/MSogz1HkNIPQRhXpTFOpgw3rVSnU5dh7OaCeUzP7Py2h65x/0y'
    b'3toDHOFwjNHk3sYcQbAxh60MzQfsNGnN+8EpzlVdTuZIkiIvQ4NeyePmTsolvLzQ4hL4RumH9pqC14wvUX9WqLfEm+LWIQD8jfSz'
    b'FhkePtJjqAkDElzP5HO8qYWnTAWxCm3Pv+PweLkBpbbdiwWjPAckvAFoVk0vBlCzhdKGO/yeMPW16qu8FkChwsh1xCuw2qdN2yxp'
    b'QOTnVS3m0J9PKH2dVIaQVQ3foKdb94Tgow8ohOktiOn3OEZ9IqYPQ3uBD0Pn1FVlhn8cfhtap2vfwAlltzagpkE+ayFB7K8FLe2n'
    b'rnXQ4mUvByEUaVMgLBwjtITnoSEuYHhN2R1xrxe1HGEvG8T74KjlFPlYBTndopRhYcxkru02Vu6Y4JsDfMtVRKIPgov1cGA0ogoW'
    b'k3qntAHnCIQSGX/nSESZRib9FRZoI+9znZ7RiQ53NmVb3Hpn9C4QcJZrnQITnQE9SjmLytJ8+f5zBm/haTvD+yyK49DsOK2U6OfU'
    b'YJCyLphUy7xBqI9L3kL60hYcg00nzBCRn8Vo42UsbrYx5ynFLF0UvgDm7CxorFa4PJisZssSssCLk5U5Ie//YrFC40dCKVQJlFPX'
    b'p6A4z2OUkpBCsWAZUUEBQViPENa5H0MO9NhhAvrEDwPJXbFQUv96MooKvQk88HOBhvrO6Me2jkfho1j4IjcyjouMhkHk/a6YXsAY'
    b'k6o2y2mkxLSp/7fkA1d+iAtFexF/yuYfi6fD92ev/+zxL2XhJnLFf5j4pc9/l3+wTUQL4D/yYupb/FetU/NczESFKyLpb5MiRTRK'
    b'VFIMfiEpQonAoER5O4NXqkUBfvsGCcfECshzg8p0LJIchZ2IssZzuUjiki8K+lsFmaBp1WuHv9sGa/T+MC1tefbmRK5S2T1u7rGy'
    b'zL1GQaGM9qq4eC4Uk0lB31ZVCxWyPRUG2zLP0yzfmgo4VmAbuC7BmuU/HukBtiErdJU03CZRHhdBZoumSsAlKdfoAUs4x2m73EjF'
    b'sBjymKr1vcRVWlSBCZI9qZMTaFkr2wz7L5i8BPCimeIBkQaTrvrFZAPV40WnHey7nhxsQfDP80+R7m71gNLsFqb3KhYHwuUXAuvw'
    b'EPoR5EIaLHqs0FfQt8LTESW6HM11pyC6X0GtS6URJa+QXcVe8aAJRMn0Pn5uMf4nLVS2LqPHZTzulFUnCkUVPOx20b0TFqDb5vnX'
    b'MIpB58qwc4UEwvxY96GFF9CSMGr6UE5CtV7S0KckVm1ySIVv+lMr5ThYaLiq1HjgQcSkTIqDXlMZh9IylgVnBydWi1RlpiQJXSlZ'
    b'eBgXA3VUloUMWWmr/bc8yl0pf6qLtj67zZr0iExgzgZYQXagmYulPOhdB8KYOMdIbStuYxBVhuO2P15NlBpAhzLMmbkamneZktIt'
    b'YlEm0VLKbSdyT0i2djEj5Wx/p7rwk9h4AYB8HgsZBAQlWETTUWGo9YKCWjbVj/3LnTdNkNqP+TH6jusmJGbj1/PcDcUzXJgZw50A'
    b'MEUVdI0yvNc3st2+McQUuS7JkazsuAqnbwYbOYdCH+6qULMnKlA5mUz0fftuE95JM+E3mXriL9fpxpZYJQd29NTAR01HNGfqrRXV'
    b'RbKLXN2vWG0/JmvyEOW5J6W/1g02x1vy4+AkxJS7qUmYO/X5EY8FF+snh65tTjuPJlh0q/Z3U+bMT/IkB2xYwHF/4fVcRuWsYGWy'
    b'8ZFEuQh6CLao2wnOXy/iA1i8iJ7gy0Mn+AV47Fr4ixy/CKfk/XlsPdwvMrR7Gw6g4he8dhEQHE/XTkjR9U4nylshSnByFcZN6+gd'
    b'0RTi+VPFgB4XkE/eQHSpUzMbwTHuie6gSNXIqkEjTwcdCBxwXl0EqO9ne3PKGuMB8+/nmc25v41c1D3hTUmeLvx9XE3Q3TSfy8kF'
    b'xYr0a9tkUWvQRM2RbQ8+RtXXshy2ZmbeuKnKRHsjnt7c7rnjHhZqy8HF3TmRYRuqBmuGYKqG5Bg8Wsqa1BK5Si0/CLk35x6bcE/B'
    b'PqYNT02JlrM1FHLnDTU8HavHcT4yaVuPGndkHqdxy52Ns38zL1sOegi5MybbO7Z0DeZG07jBTM3MSTNdAjWuZ0vfDZ90M6BTn6+r'
    b'hSCcHa3gdfGERQlxoDbx1SBK09sbRemRUTZOicwESjUfeialbawWzMgUE+CdCZWqFU1dNq3qBT26UquQVa5YoU0TLcPixBcSV0Sn'
    b'mZihHs8K3Ezv742YFpntu+IS006Kf8b8tzqDkYr+i3G9U7YaR2e6vLGHZAhhQ3G2502uPTIz/3dgCbbfvZMdmGEWzLCVeshetwu0'
    b'V1GzvTIC0Zr0DFB6pEPtKetuRTIOkPYSjr+0O9n0wktGDdxZp3UbuheHdi/pUQwQ9CkVHYEKDjs05tprF04WCXatuR1IZCGWA5+7'
    b'eDjN51TogUjZdmBnwM2ildzLAeFWKdo9JjS3vMNIpEBqSl8xYBQg+/8BUEsDBBQAAAAIAAAAIVxvU5HvaQ4AAEciAAAHAAAAZmxv'
    b'dy5qc6VZ64/bxrX/3r9iMnYAUqK4fIh6relFEqRpAK9zkRT9Igg1RQ0lZilSJSlplbWA3Hudi9w8cNMAaV3Abh0gfaBoUTfpwwH6'
    b'qf1vduX/oWdefGi3m7bX612RZ857fnPmzEhRVOTeRmffQggvM4KyPA39HB9+Cwh+Emc5ylbTu28hF+FZni8GBwfr9Vpf23qSTg8s'
    b'wzAOYBzYJXeyzP1kTu54YxJlIPXG+G3i53qQEvIOUc5AA7740/sXP/tftHvy2cWHf8QaCuKS9vALTsuBtvvRD59/+n6Fb1HSON9W'
    b'LQ1Po81iRi3SUCCY3YePzp8+wAN8bFrI9vqojwxkwi88UVJn1YnayDo2O8ieOSsHa0Lu0YPd1w//+ufd/3x88X9M3kZmN3JawAc/'
    b'vZZpHJsOas/aqzYMWcbM7Bayn3128eTnUqawCT89ZFCjpkMVHTswOrPmdqsPY9a8i5yZVeh4+Cth1wTZtu58z/EsZIEiqqqNjFVf'
    b'd7w2faKKW22uub/qz52Wac7secsG7wp9KVXVpiG0W/1ZD2LuH3dB8cw0JMtUsszakQ3xQZgmxNrqzWzJMhZBdX7AGDotO+8g9ik5'
    b'8oXQYkUOcu5YMCiHgpgOQdDWzGxTZ52VPTdQb1UIBwsxUe07YKQ/M3vv8KDawGetzMJILPywIpqBbqs/b1moy2YGXjBwbSkkgmXs'
    b'52ESIxIpuTfVkB9lGlp50ZKoAiAcNWFO5oCZSeIv5yTOdT8lXk5ejQh9o6IMYQiFAVJAh8oEdD/ysuyuNycgCtSShVlAL7goXkaR'
    b'YM7Jaf5KEuegENgZBxdISb5MY8ZECduq37CoXhWue3meZv+C13ffUtiShUVUuB8kqcJFhyfaaoSSQC5MEEhDkincinA5I/lL8B6O'
    b'lzlRTjT0FjzHU2Wlqt/seQh2lBOyqXu8CH1wmEeFacXQzlYhWb+cnA4wRbYFS7GNtSCMogGOk5hgDSpRckIG2F+mKXj5ShIlKdYw'
    b'J7fW4SSf4YGpt52CFoUx8T0KpTRZxhNcG3g7CePKiJeGXmsWTiYEqHm6JFsRG3iqe4sFiSeKcHfhgSXtbDLgJWYIwY3Q/fui4ujT'
    b'LaRFpgSkZUZ44Gk8gcCVmFdZQVwB6Ri06lkYKzFqoL6pd60+aiLT1G3LUYHU7tl9S3e6dqF7hVpcKogSmM8VWN2W9S9ezktDd5fz'
    b'MUmVWM+Tb4enZKJYfOqKWZpCHhaZwiZBCwA9y5RkWzlnDMow4rouDufelGA5Usz9cIjpbOye/Ofuv6Fu//7BxYNP4P1NPNKGUFA0'
    b'fPHe17WR19jImMp8+dvayMt4NOK531YQMw5jWs1jsoagF0oJZCSQHFAUS9dL/8RuQONzA5190snC51/9EXaS86ef4kPBGQbKC9SK'
    b'PvMyhTEC/hkB8M8J2nCkSnY2MpUjqr5YZjMl0CO606lV/0WGXkpTbwMbXzJXqKiGlGEMJaPI9kh1b3NKjaxHJJ7msyY+f/oIl1QK'
    b'XwWjv/4ZYZX7VFt1ANcFcOSZEmtonozDiGgojGErhoUrk3PZsTNubBBvNeX7WggenZXJ4WrUYsYVJWzqjnoQqw27Y5Tqj+yB5XRH'
    b'h3sAKYbNvjPoGQ4koFRg9Qw555eDCUIA77WR8En2oSyQFEDC2Y6GZs/QTNsYDYaOAU9taUO4VE2S0Fwo1ucAMmV4qm1GGkdPJRmy'
    b'hhGfZO6wiFR4QQsTOCFVoSM0xDc8p+sFPqD7Rt/sWUFAn7x2JyA2fer2u2OgjYbM0ggNqIjTI/3AoMOdju8TWqVu9Nq+Fzj0yTFI'
    b'zyeFiPSBVvaI5IiWONc4pB+3TJt9NpuqDED6+naYQ8ZcBaqSYlp2k7I17CZT2TD7agump2HBzuEqdKjVUQ86h4UOagf0QE2Ve94e'
    b'Ukpz0qDnljAYtMzDOgPT5A6Hp828YdPMs6e+tml6DcXuNXsN7rAKI3yyh8aoqZy2ihe1odsGyFiWJmjmqAXCZg+InbpcnWs0Kp3Z'
    b'Qp8Ave+/7T44DMr1LguAWgefbEM6z0YVy2y2rwqHedvu0gzYaukeVWg3TUeIVCVqTGa3FsjefHO4u9JXAfLFqbbY0PIDe4ayOFWb'
    b'GOEme96o6uGeiomLj3GTK6JZxOgV+apnUegTxVRldcJqDRYMk67bUcXS4SXz3i26oSLWQ7k4iFpeANFMo2SNqbGbZ5MtRnzjpm9s'
    b'eRUUvu+72MEoWXh+mG9crFsOPrh9r2L7CnPXaC4U3TyTHh/pve6AZkQ3O01AWIMuGLam+FKByeyaqnrJrYoG6EwGsKlv91z759Mi'
    b'+h6MKP0Oq9MuNg3jyiwVMMU3Jo7vQG0ZQL0JgnHQx5e8NPWeU9AmXjbz6I7gYmg3UL+rs7FNBHpbrQmJvM3g5hnNRYsmgcXftNWG'
    b'o26zQ2AIU8Kq9qDqRJykcy+i7RZZQSkn+HIaEMvDixZkwriqcgSubrabeqfNcm+ajTL9TctUoUi7Zis4vCS3JuF0BpgfThtQU+zG'
    b'FH4C9hnAZwDE0WUhL3e90zDjK6JYLSmZLAHfSracawu2O8JTUxgYhqPGYkilRppRXTb78PPD1I8I8k/pPHm5YlDY+BvxZtK3lL4w'
    b'uHWcZh1qzZ4FNa5rUTbaHV8JXL23l15ZB+TnNR6dFt5suCf96wyZJlj6BgW23r6k4huFTN1xpNQN0g3gXy0msYXfuzUVTOyQcPvm'
    b'mQiNVyCsbm8dTG/fk61FQb6ixyDRpOgD6n3F2hUNBbQ5A1hxhjaTFAso0LscVrjhlODWDjZsCQ/oEo5Jvk7SE6iuYos8qlBbnISr'
    b'nHSFQrOtybPRPXo2unm23sKf2faetoBWkKQr8lK2gFX3pgehyOPSPz7RiDq+zHL3itZPOOZApG2naANF1vewQiFK4RnS6tdYl0Au'
    b'B3rtjtqY1UHdbvIxs0ehXEVy+KINFatvjKH1oRVr7Hm0dtWLMq/DNtRhs8EVOW1aeyk8ahOM6FzoYRyT9DvfPb5DT8gQNJyqioZS'
    b'dH00O2pTUNuSGnjQBNRPuKDvEnKSdKzU8ZKF7xAXcFJNN3CFuXv1gbdlmj3E/lh2h/5eNXtaCSOmC8vppF3Y3EtPYJfA5emeUkNo'
    b'AMNb/c5hCK3f3oEIOpkGOzz+x+sH7Z4Gp5mpG77Yo9VXg6mC1yMaRtMasA9HrjtmqemWu+gxnxCmy08yxVMbqUrxWVDpoZZTo8u8'
    b'CrXUGVi6rV4pVRuvwYAO6N2Bbjts6qsnLpagcuLdvSpR7JM3+lY/mEz290O9SwsJi5SVjyulC2aoU0Uxo4XLtCoGen7fIPXmpFox'
    b'aXntVNi7HunADl1ht/uUnTpRJLxlGgAXq/OSaZqI/vKrwFani1q93rFptJHt7A12e/C/Gvh4TBdWxVCnKNIsynqBNvjCbrHgwGmr'
    b'KM3jCRxIgnICxEJhM3BpqUBTNyZQ+qCLYBfCGoBxCY3jXrlNvYVLYJlMwhWsBNr6JCmtgihbzEhK6mOchmu1jR6gGVe28OJSRYtZ'
    b'xlrpQE0qSD3mZl2/pEoL8l1eClFmeouBNR6Lni9UrWIb/h9gQYHsx9M6b1M8BbHsGXhAUj2/CxA2uRbopCKuuHZzjg7Q7sMvdk8e'
    b'IU7GUiHNp1THipXGTZS3VJTj0mRNUm+t+PlpfXLSJMnd4qJxSnJxy/jy5vWJgllmWwHt3YuLUuUFKkPvXF4AbXq6jOUVQjX5/OYJ'
    b'BiuzA35GYc4fk/gN/k3C1gUtVckwXiyhvxM3WNTh6ihPr0u/aDC0IKZ/6FMOT1uB2GWsQ4Gl92hJ+qrnzxRlw/Y8LjrcHCmUBbba'
    b'CfR4R/xiOwA8DOp0dmedA30E1bbqwtzL/RmZuKUhvtVWeQArJGLAC8LpMiUce4wqM8le6lexfJdgN05Y27uhO8K7x3+4+N2z3S/f'
    b'Bb+ev/fx7oMvnn/wDNPT3cWvf3Xx8bPd44do99P3Lp78/Pyrv6Dzpz/ZPX4XIPTo+Y+B/uTR80/fpxzPP/oE8IXOv3wKXPVl5ot1'
    b'Ci7DI1skfK15izrjjLHR7yAYapl1qfj5408ufvGgzj8nube3fikJVwDRZHdfwlvcFDnmt2RSVwn7mUblazamgPlZfakzkpRmL1Ke'
    b'd4ccaWL2RHugXTXE+omatTCqm+L8tKYleyPJMudDYv1cN+WXZpzNprxJHRTvzz4XV53qYXKdPnz+5bu7//oNOn/29OLzxxQVFx+9'
    b'u/v86fPPHslU13Egwi4WDr0L15gyXuG0CaQ9jEaX7s7SZH1FQsr7AigbXFSlrHoe5nD+5JS92zbYpPagkm3m44QuGzomZ7D4GkKt'
    b'y1+xVYSJzIe4yxWX9F60zxi3WJSinJdnE/BYmKUu8PtcEIeCC9MpRoBJ3hKLz71vYGrfnKrVHHO/Lid1zPyDac3lSuRgglSgsZ5v'
    b'FrDzi9HDsT7xcg+gQL89WIva6p4Ul9vXoCQS6w+LvWt4MmLrThQNdPHVHwBAeC/RsIMtIYMnFK9QQu/fZ09QR4/ENoblt7m4LkgL'
    b'bOjnUED3ZRfXyI4FZrDYE3GTO8DrhihBu4fvw9qAscLGtfFPSOanoSh0woD6/4HjPhh/AJ2Y7CdYz1KCi2ZZPQSGat9RGlnGcCLQ'
    b'ePUrv6GoofB6kGuguio4mby6AiTeCbOcQButYD8K/RPYZQB1xV58pLMYkgLU4z1I14poGGmXGkDR/2lJvRXLlmOW3Wyv14PTcFbf'
    b'KsL4u2ye/0EphLl+87WX6YF7HcYTWJdvvmZ//3uvv/X6G3ePYOtO8sQH71krf/++2THo7vi3H38T/4xd+YCA1VMHFVP8O6Wy3tIl'
    b'Ai3PlV/liGZPBnrFtGJNBLffT+7+9EgaFPWaFWVRrAsA8IZBQsBbaIUxjc2LPNpCd6anZBF5PnllFkaTlMQKky1uScpcfBuKhXsG'
    b'HBOSDmiHqNXKFLRUW5V+N/d3UEsDBBQAAAAIAAAAIVzToqs6CQwAAG8nAAAKAAAAaW5kZXguaHRtbJ1aX28bxxF/L9DvcGVeWsAn'
    b'SjEM5IFk4QYo2qJFihTta7G8W5IXHe+ud0dZepNdJnAsB7EdyZZdyaUBOYlTAaUt2VEAFwX6UfLIW36Hzs7u3u39Iyk/2Lrb25nZ'
    b'nZ35zZ9l62e2b8U7ATUG8dDt/PQnLf7XcInXbzc2/QaOUGLDX8NoDWlMDGtAwojG7cYo7pkfNLQvHhnSdmPLoTcCP4wbhuV7MfVg'
    b'5g3Hjgdtm245FjXx5YrjObFDXDOyiEvbG2U28YAOqWn5rh9qnN5bv7b+wYaaHjuxSzvXf2uw4/vsyQs2OWLPpsbV+d1d43/fG+zW'
    b'KXtzZLDHF7PzXSN5czv55+cGO7zNLp61moIUubiOt2mE1G03onjHpdGAUlj8IKQ9NbJmRdEvt9oRdakVU9sMfauxnLbn+jckpeNF'
    b'AZA6vmdao3CLrkAdECc0hyRQsp2+R9wV6OAblTSW55khJZHvrUBHgP1O5LzjXoOQRnBAhG+xTnpkhU4QGzbt0dCIQqvdsElMmkAX'
    b'+eHaJ5wmpmR4tdFpNcXchXRbTsSFfVKUtYzY8eCReha9lMgg9O0RnuDlJeJyU/0iOWjVVCPLGaAlvQNdakNIS7zoBg1XIFMCTItE'
    b'NLr8flN6uh24xJEay1vUqjzeQXoQvIvAnAUvEtpqSkBsdX17RwEksLFcEkXgHE5M+Yi0etvZ0r84nkdD8Qk+EvXphh/aQxJuKn96'
    b'L6bb4FwkdIjpki53ukqYmz++DYtzhn259wiQOQKX8kduTK3BWuD1gYsLyMnGR+zJxezs7fzg8exiym5Pkru7/Pn1PeAQxaHv9UtQ'
    b'2up2uJhWs8s1IOa0mkQt3yPp3oZwzvCaX3LyZszGx7DI/eTFudo0bju3S+4fJg8bgPrZtgEoQ8T8gPQBMOeffsHunMzvXBjJd98m'
    b'X1xky9AZOkM+WecoRjrs+Dz59wX7ZncheepaOofM32avpqBAY35wDtuq5sDhN0eNA3BESlGgJDMYuRGV2xw4tk092Hk44vOaTkfF'
    b'rb0j9miqabsJpOq5O4pj3zN45G43xEvDcGyAipHrgqlS6pmx3++7IEYK/tvIobGp5qJsbvMR5VSEL6jDJmP26lwcF5w5ThVW3AQz'
    b'Tm2fhvyRn7ji3QshZmsGz1fi+sQ2I3CoEagz9CHKN9SbpNJndNjeyfzRoSFUnDx/KwL2KTs8Se7sG+zkPnv6abJ3O9k7WVOr0YSB'
    b'/2xGAbFgu0KhSlF53+RHYvIhB/wiOz3OrjXYQE7c2kzMDqpsbrDRyaQrWqQb+jbQkW62PW1Ed4oiUwO8MbnzPFtO3fGiUXGmsEga'
    b'9vxwSDyLFo9S2BEbvwSehnDA3FGuKiGktmPFdYYCZzF5Pps+SPOpggRdSZrR4GskMiHUGiR2tsPfMrXxXA/MpaA1aR4ASrOX5wYb'
    b'T+Z/P9ZOEGchR2cYjGIamj2Huja6LKyP/QCkrw6Tr0+TVwctERj02QjwOAoPyKvAusPe7HOnTKYv2N6xziEKXCdeSp+aiKsWVrIt'
    b'nSemRHgS7mqsEeXMnIAS4mkCRO60RAAfxpOqOjjNAk0EaHV86D8B8WghFAhbz9llo9qLYAeQ7xSOXxgcgK9kNL97j00O2PGhMT++'
    b'l3w9bhT9Ui1WxV7LD6kpB3O+pgdomaOL8C1h4f2OEJmcjeXywaDf77QCacADXuuA9ECuIL+OvABdazbUOo6rL6W86iGJQ2cb1enq'
    b'CnGp3d1R2iIWhEpi7SjU0hlyBLyqabY4V9va5GD++CD5cgy7u1rkoY5HGSYuS6k8/aqsSnxVQFzUR9mwavZOgY0l1VSrAnGuYnNe'
    b'GoQKS0+PVyWENIL8qDg101WZaYVSOG9XakXyFRTRaAip3E6ZvYo0dlyCJVASuJ9tC36CgamBk21X6LHAMw9RVQxTrFqJXWYQkhWG'
    b'B6E7U5wOJEfSoC7BNZnuLuMK8cZCY1qZ7dPT+eGYHX27kC1wJa67Ks9fbxiA0Ow/++zh+UK2vY2FLGHULVplxcScpaIBaq2Cuom8'
    b'HkzzGWW+SKc8/OOPPjRmZ88gYqINtyBL8nTqLtR4PEc1NykcYnJ6zp7eZ0djDtHJ80NwVZhftzHklUncEZ4JXGSvBc5673XyfGL8'
    b'PD2fX0iOizYluGk55bKpHM6szag6o0ZxG2oj+P/62rX8+8JtVkkkUBhWrY0rZasvAFfglzhEg2eev/K32411Y93YWMd/DQOLTvh+'
    b'HdtDH/PiEyoEnwdPkTFDZVcBevoBi6825fVpV3zmxyoGAgRU/u7SPvXs6iXzDcJ0XHWBFhIo8NZnR+wNxNpdqElOoDI02MP78we3'
    b'2fFYdtXY0VuYI3PB+QFg0A/8rK9AvLwoEUsSIGZPn/FxMTlL73HieIIkmOchRwxUPN5DXZQVCpDkzM4mVwyoZWfTmzAdjO6eJC7a'
    b'Mk+02cluro6AndapJCDxIH/o/dCxIUluN/4Ah/gbOED4e009wP/yaf0v/O819cAPG58azVVE6T6phAHx75FNPYt+enqckDd5kKk+'
    b'CMStZr/aaJtgtVWGv7JDbC91wfWFLrixzAULWLOtsEbYosHrRMSaOnypRrAClAovMUNIPyVSopO1GxmKGuxgnDw9NKBEZpObjc71'
    b'P3+olq7yIN3fSnjLYTadtUVcUfVre6+MDVVjtT0AP4DqX+YwMhcTp0KiwA9GQbthO8T1FbKogivNe0TSKed05odvky8fzx9+nkxO'
    b'eVt9djZmt6aQYhjJ2Tm4VEV1WZ3iVSTGXIKeceUkV+Ce7/VGmGNWpLqy1M+iYHGyiH88/zYAmwe+neqho3RZ3SoZxX7Pt0ZRJ9n7'
    b'l77hVpMz6xTqW7kaKPxdWlwIH7vsvjgv7Di2YthczLMM/h84NyiNH73lczdA7JXgCjMGdTOEv4gZTc6xGacXPLpI2dws+AsuIeWL'
    b'fpKDdSlZ5kn+KLZ8vMwJsh5j1khEo8/lCqkj4A6LXHreUi6IAjkufI+X2IaunvIC6reRg6HF24jrt6G4lJVR3gYMlc4IxriJ5cdk'
    b'lSLzEW6yI5dgxuoWvJM7g9bCKZT/C9sBol20UiuAFz6Tg9n0gUwb5gcv4Phk9lDo3xXKZyGFO4pLdkChdYW840HlFBXwYXmhPzt7'
    b'DSsz0gXKQr8jUw6wDz3t4b3J2ctpcguCwXSftyzZP3bZNzfZo1PZp8Kp0/3Zf/cBKiEXYk/21+obBYUlkmHg8o4Fry39MCqBguxL'
    b'6UsDVY7n42mulSTY9Bx3cZsrz1RwE9lXBTfHXs5JImrWCUbSzDZCB0vSLnhDPoR1MuXWBpdKxeECXceWd1yFYFN8JxHMTPvXPi8N'
    b'o7jeYpSBWyS0G7rJ450uDgobd7Z499SHQruM43ouAFgQEGAo05jsgoBzMG0/FpcBpW6xarhWZDlgwkLfnAPvq4ug9/6CQjNMa0eB'
    b'PzKKyG63zM8QoTLOWddQYVi5wbPIsiEpjAdCZzxYp8iL9/SzV7vs1qkI1YFuc+qeAP1HM66QblHiFmyoMpB3BG9ZORSzl8yEhDxc'
    b'ZaGJVTYqtKKarvcCuExvSFfBy9ytUxkfa9PAVEiXWJs110CS2Y+f3TNyYgQ0l9v6SknyOtzM+vdm5Aqbrb0dcXM31/lp2OSLRLoE'
    b'xY9Jt0CveLuBsVO9poJzcNiS/a08GPKm5uz7t4DQ6VGreTppqeFqDcyuj8Z52egxfYxlJ6YiUJLev6dVraJfrXeOhSjPF166JChk'
    b'BEMSVKFbRbqt6FChIgBktyziHUpafxQUwrMA/+S7F8mzYxlRKiTmsFEYQxcSqSi73S5PxJVIrVWELz3S4NTKOJOTTPoCvTRAQEoA'
    b'58JdNDuGem0sJRVDDth/BgRFXl7pKj4BxDq+W8vrgVYhLDlTFKBuAhbHLN6tQC9ZBWCwo1cHLgrTCs6MaZW4rZbL1gVol66eL38M'
    b'ATrFX1kdn0OAwgQIXp68mB8cJpMTKJCN35Et8ieci1/fHqVJUMoDOfZ8cINQBaH6Xyrw+rPqdxAqVBGxnx2o7jyIoTc8nnqo31SE'
    b'/at/pdsBhcyDevFasJP/jYeh5lfMTK+n/4isDW4AT84BIZOvjowfP/uK39LzahB3wa/J+eU4PmCKDm4vfl33f1BLAwQUAAAACAAA'
    b'ACFcX4dftJkEAABWCgAADAAAAGluZmVyZW5jZS5qc6VWS2/bRhC++1eMdQhIm5FfPVlRgh6SHoqmRhL0IhgFLa4sxhQp7C4jqY4A'
    b'w1CLNHYBo4gStZBbB0iLtvBBSNRUB/cPifR/6OyDFCkbQYACjr2cncc3M9/MZmUJtjq8Hvjxq5O4N4TocBy9G0eHE3jw2QbEvQsp'
    b'/OuP6IdJfNqD+KdJ9P4AotOL+HQcTY6jX8+j388hfvUdfsP0n0l0fBC9HkJ89Oby5feX/WF09KYISysLRi30q9wNfDB2vWDH9kzY'
    b'XwAohIwA49St8kJpAQWpGnlie6HNySNKiOEHDmEWCBFhyhLAIxyaAXOlehlWS1JaCygYpVKiBFANfMZBeEAl6aiSWG2XtI5bAxmj'
    b'6BF/l9ehXC7DmgmU8JD60qiymiqvrADb84hN/fh0ANO3o/isHx0OovNx9PwFRO9708nosn8GUf8Y4l++jc5+E5WreYHNN9ZlcU7/'
    b'RU1RGe0xk8UXNq8XazQIfcdQ6VZ0+G0TbqkEKmvbcEed1rdhU502NL7ugviXreQu4VuUNG1qi0+jgdpeUh5VnCZeY2zVmCI2/uuH'
    b'd+8//PJBUVzQoEoYCyirSEsp+5x0dDhRuUUhMoHXadACn7TgLqUBNQoJbQYQn/XitwPBlOm7XvxsMB0dSM48/zs6eiYKUTCVO11x'
    b'4bB0JZGa63kKvgXUbn2VY0M+k+tSzgD+lFK7U3SZ/GtkfD19OvOckGERySD8FkV8LZzR60rW659MR0M9OdPRj2IuLvu9+OcXl/0/'
    b'57LtpohmQVnQIKrzUL6tGC8R+KHnwY0bsHg/bOwQiuDvub7Lta5pfgBRBguWfXiGY4k/gH2AaHAiSCtIPHltiBgmAo5fjuP+BXwc'
    b'YPKE0M484rJG/CFY0/EBBo1O5op1LS+6WXbMYjfspqFCW/DYFOH3MxOdL146zlJcym0HGnpiO8guizOrPM7thkUhNLPslGTIaCk/'
    b'rt8MOUNPQr9YDTwNEU8W7EmAKfgKCnGO7yjdBnFc22eVvW0zG1jeyaWVRs8txtm9pYOn5lpdSYuUOGGVGAbqtRMoDJahDUsJWFLD'
    b'6Jb62nHtxFPXvDqJWAEHV/b/HkalJ0pJHNS8fsCzqozbvmNTx/0mNSCOqjGm5cq0sivUaMNN1a8Gsf2Ki0t0RX2zqu0RIdD+xWvC'
    b'qgElszWh9t2e6zuSz4WG1yzM+CwM1IZGIFlcSQPkSyS00AFpyxdKH2+Bcu3ZHUKTPaMvl5dnIZKspR46yFpVpHbKv0Q1CDn2G3Wl'
    b'VrFF3N061yzUH/OjMjPmAbc9tE2sUtKEDQtaKW3CBhKnhcTRD5RgjQonaINDYZYyrjUPs11RVViGNVnXa2qBz5vCsqnsGnbbWLWU'
    b'zMx472bOaS9UCZKLrv4rezv3wK4hGfDXshKSdtO4qVNaRV4k/Afi4X9S9uf8KNTYY8J4vlAcBzNTqNy8ijsrxxbTglVBypw/zYir'
    b'q29fhregZrveJqinwFCQbieYcNESVg88x+ymkzt72u/hyOjJKeUuttRMqzUoTqWFrmnwTpMENWhhy3B7yzHAypGa6xOngG1S9o/q'
    b'LsNeKS2s239QSwMEFAAAAAgAAAAhXDZONiD7CwAAoSkAAAgAAABsaW5lLmNzc6Ua246jOPZ9pP4HtqOWKj0hg80lhGhHK+1nrPrB'
    b'gKkwTSALpC6N6t/3HBsDNuRSOw9dHYx97nezOtdVeknavCrtIi959+U3y7LtorR5+syjFQ1c13MPYuXMzryOVk5MCEnlUl7+jFY8'
    b'y/wskwtNlbXRigWxn4Ry5bmq0mgVpDzgvlyJGSxkWeyF6QHRJVVR1dELq58UzPXhzNI0L5/tuGrb6hQRen778tvHl9+2CLHO0y7N'
    b'm3PB3iN8OOAfu+UnWGm5DfAup7KJTnl5Ym9PzoZuAz+r11a/QB3//LbZhrh2eGbnyDnEVZ0Cb+T8ZjVVkafWQA2KYd2/t2uW5pdG'
    b'UHOoXnidFdVrdMzTlJc9bU3LnnkHiOzXPG2PCJolP5/r6lKmER5nBdAP//OyfeJFkZ8bbrHWCug3y3O+bVbEA5H7Fv50GPEplcvO'
    b'DsTuWSH5tj4syKvHXl3a86W9hh71y+oRPXH9lD8DSocwGgKOPSg2sUL6bZB/RD1gVck6K/jbAf/YaV5zYTSRFLYSUMFB/dekOBWR'
    b'feQs3WyFVZW8GB+PedNW9btY6DTErMifgVtQcxMlQD+vD39dmjbP3kHj8Fi2UXNmCbdj3r5yXgrVoqpmeLuBOxdIpWANlgObVoYv'
    b'WEe6ma+53YnVz3kJsl1WxAKYLgMC7Sb/xaOkYKczmCBYIN2Sl9eNCz/XB7HhlefPxzYKds4BDwKt4plsKT0UvAWObeQQKbe3ju/z'
    b'0yI6d4KO7EB/GnDfWYDlSVgopoSdEdYg+7iokp8HybNyR78HGvmOYxHQ9x9k6/baPlVltfl3VYIFsGaDT0IrymxXsccoJyYNGgmg'
    b'qfbSDBTkpZDGNSNANYdAkFKqUKfCltAkSXeHiUCoKRDqaGitvJO+g5LrNYA/9RDgO9+mrrXaJWHGyNTS/pOyltnIABD1z69tfeFf'
    b'f1ganimAwOWEx4DlzW6OLIW44liOtQdeVoHPvSze7+fQ86a5cAX7HsLOMFcIw+u/CdLgIctYsJvxECIPWbangReGPcITS46YbXQj'
    b'k3InDsi2Fzy7tNVh8LcsL4qorEp+aNq6+smFvf9VwTtBwHQVrFgu9ghZWVZAMhi21fK3tpPW64H1umi9VsPKxm54nWcSy4q7fJ/5'
    b'PcgIYzEhscIgCXWF0eVgSjJ7yJcWnldyhSDIu7YG4FlVnyLxC3PUUwD+b5Otj74vVnMRTYet1tbdN1ZyifME4tmvnNdPW7qBPLbZ'
    b'uhui6S3Km6deUUfWgO6crz822gIxF+jXH2vrNoE2ujWEKDD9AVtS89fuCrW0+TBNf0BuGacNVL6UBR0xJewlb99FPqh5k5ddhWGi'
    b'fY+2JJyKq1+2tiRoFnxPJ0BA2lwX23UpSXIGIgY3h1AE6byBZHMeXjrKRlIGPlDXYNyetQsfjAxLEKFQObAyPwnrjYZdFoTcxpI5'
    b'3crLLC8hKg6aYlOZ0Suq8QbVTLdTEx28tYCIxuJwCrIclhk9orbOTyPrV1Xg9ojEdg14yoscCilr63sDM5BkjjfklbGiQYF9HyGJ'
    b'lyIm8ejMLg1P/5GfzlXdshIp/ddP/p7V7MQBxYCyc76NGj0s2aXngUluSAAl0NoCKRT8abtbf9Dw7sHdDn2HTA+G6w+f3jvohwIj'
    b'4h0O7tcfe//ewZ3n4UHH1Q9iKJ1Y5uJJX54k+smZ1KTRdW3VTey7yrKGt5Ed0oUDaFRQumo0bIn/4U+fveBjqurmbsmnkoEo24ac'
    b'j3kGxa2ytGobHqhEGwtqkPIuXqwyRC0F70EJ0xLbyKvYAq1vVRy+b9Z37uH1CNhENcQhw73W7DynEV60TxFUVa0N2bNI11HEMqCt'
    b'U+Xv168qbxIUxSQzQxNHfW8gXskQkx9IztNrZEzrS4k5GAuiYBD1RMarnR96+2ShUhJ4MXHraLbJpa6B8L4yWTEfWsn9x8IOo9DY'
    b'hXyXMYWoPz0szquPHUn3WRYmKr2AvOqquG9sotdBZUT4Z1ZpEiw1sUOysJ5XvJ05Tz9Tu6JVPWBCU/BWwwvov2QVEziqitnSx2pw'
    b'vdUWa+CuR37iUcrqn5rlyOZwQdlu4sU+N5UNvKBr9GbiBhNpoZxQeqDSBog4Q90GIlhgK8qq5NLYL3mTxwXvINugDCM6MTQHWu7k'
    b'0L+x+zDkDkLKyzRPGPSRjT4nUP2i1AGHklHqRDmQijEjB96o2BpnC+CCvBMmlv9CpvqTEHA0xsnW4yfDyb0FJzcVgjX5zWbFdwwb'
    b'tuILhLqyW9BZ7xdpwoOMfEaDSmPoO8RUaahIkhRiEWw0q2Z7taxxg4HoiAMV0AkDnacaO9RzPU+GBfPQ37YUA6AYSECRwup3jQQW'
    b'8xhiSy9RkG8CVZIefuSWu2AlnxrwNMlYli3xNzmnZ6k+rGhtE9UVQ+Y8ykIKu6Gk/bEo6ixLfBYoPj1KfbI3+JRbHgK9wGuWcSdJ'
    b'lngdIECdztsf/ZRFTpSwDbxiNiARyUZPXujuoVfTQpgTE5dkBhs0dHceU6aZ8oxdClXVjiOpP1Hqs7mUWO0MN70ewmEth0LULi8n'
    b'aDCTqGXxpWA1PquuBXgG9N0wU5FTIgw+G2/rv7xudlifQYR3vHshfj7c2fkQi/qcj5KErDjxcrutziKTKa2HZE+YMmQ5UZS6gd9J'
    b'deJYgefF2FQB4UJCuGrFN6YMi7DOrGnmsHB1DgtHyeu5jgbLafh/f3TY3tsirEc1RqDrpVVeQtZJtGHXI9NkgqNkMZiYJvQYGh30'
    b'SZHSMdVh6uuFvhdVlmtEVmcoVtGL79WqI7FWc2JF0QkqJXER+cMm+pT2/mQ0+FTZMUUP/lc+m7oRpYQ55kSz2pBtAAZM0YDNTOHP'
    b'oY+B5LnmUJGUEApuJ8RHFCyhQrOYHIeGewFTP3FIQC9LJ24a5BVkqlv9BDZ15JYvXcF2hpoG7AsOSy1dQzHumyERRjAE2wtm7Efc'
    b'A7zCgn/K5LEgBpsfbFwEmTu3K3eatrHsdvuB/YTEP9P85Xo5PzjnQkGPNfxukisHcL8jyEfuNYZIKncRE5h0WKGK5MhKiFtN78OP'
    b'+58CFetg4j5lUEf0If9vC7B8ufBw9jpVKcTivMyqbn5VpEsbVQfh8HpnLy1lZHyEbY1ZVzl/4Bil6Id5RIhZr4oWo96Qh1nadKYN'
    b'D4aHYZsavfXsVo3KWzUnw9u7/lYtXn/2inHsO5SyH/HCmp85a5+8jZat1pps/Rlk4TzjKAXZ/MyF3hRMlOW1mk90ml84GkjnY8Ed'
    b'7lw5GehGe5DXUPQz11CGz02LzRFTW8OJ63cUIOB+BkQdZ5yNiMFUb0J+b0HmzUW02vlpyDP9QgEy5a07DE3OZXuUUn6q0nRtjeQq'
    b'BHG8V12FeCG2qEA47HKZF/ihTsY2nM+wqeX2VGgXtMpTsOAh0rU/Jps+YbKBabLi9lZ3tUWPedSjwqt39opYu8+Udl29qiJlF+rt'
    b'b8KK5EnimW1eW79bk0uMHiz+BJ7bd8OQhqASGLM68X1FYk4BbgYtJGRwYAwdchj6wL09SplekbL43mP9MaLQnHsyZ4NihLdg51TM'
    b'2vz9fmgf5DnVHTx0nif7dBdOsE7Sp1ow2q9rQf0T7ZeA22dTqCkt1MoD0QSn3iee5uxpDAYhBoN1N3ypcu/jlMmXKWSHHd9252W9'
    b'3PsPOqYDR0CpbmDNzxnEPBIptxytwx43kN40xJ/JoLUbR8L6i9uD5+GUwGnRkbprqQXT2pLQQOYotP70I3Ijhoy07PJQ2fmJqlY+'
    b'2yImeUb5AoKqW8X32JbOGrSPSaOvvZO4IY5EdLzrnnbnwSjXSc86awAHMO6ghb5+n26lU3SSD8gJmXm/MsSnqTnNS20Ry6Zvp8Wu'
    b'qlmN3T1xk6pxxkpPxU6mTy2l3MwirpFFFC512Izk1Ppu3YjmeJ1mWAZsGLBRaYQ9Dlk7Dq7mDVWAtEKn96uhnLvJCDXTIRImzI8s'
    b'O5lREHyi9oonoZROXdiYMBsJaWofyJw2JPbnQcQI2JKG/lujyStnJGDpm41+117sGgPJueYZrxvQQXpJeAq2JZKcfFx3s2+kvs8/'
    b'7Pqugtp4P40F23iRPP3wQH9z5Xpdu/W+fX8bBCFOSjB2G7ew/wNQSwMEFAAAAAgAAAAhXD6j0rX6AwAAbgkAAAwAAABwYWlyLW1h'
    b'cC5jc3N9VduOgzYQfd+vQIoiJe064roQo0qV+hlVHwweiLuAkW2SbFH+vWMuCSFpH0KwGY/ncs6ZQ8uEIg2Yi1TfTk9IBYUhovmm'
    b'myw7sqJICVGiPE17cQwx7uWykopugBchri6CmxP1XHebCi0rZoRs6PgGt4/DcMMJGBdNqZ2eC91W7IeWSvDUPoiBurW2BN12daNp'
    b'4G2dIMGft01rpkrRUNdxnWN7TQ1cDWGVKBuaQ2NApYVsDNHiH6BegAbD8gI2ZPoVuWkFBq2IblmO99OD60VQv0SFnxtaCKUNyU+i'
    b'4k4/pnhmaveoyf727ljF3p+6l20/X5cBmrRSi6FCCmypzpCexmhzVuU7L2mvzq/O6GE4pORF738Jova6T2vRkMnad13MtmbXeSOw'
    b'Jqk8gyoqeaEnwTk0acby71LJruFUYdCsIqX9x9LtoKpEq8Fhxoncrf19brwI3RwD99Mo1mB2Cg2dKNnu00wqjnU0sqUehojdFdzZ'
    b'eJl/DNgyP30uFzmyDA07A6loNBjqLrEyxW3fZwfAS3D6QlQVbWQDqTZKfgOZDh2CKB3iGn1L21Lz4xx8/bk0tBtTowa0jE5HC7ph'
    b'YeIDn76LmpWwMggjnhT+3GlhnH66iB7iebsWWs8nCGf6xJRCSAeHyAnTu3kQLvOa3ur2xLTQD6/ec5b+Ibg9m76kgvVBSFOuZEvw'
    b'ai4vO0sPRL+zScIvj+f7ty6W2f6fj8DPYp7cUSs7k8saPsdVqyTvcvOux0NvCqlqOrxZSu+IhZV9zAhaoieAMP+KZmhZXHaafs0k'
    b'Rg4Ihv9NV4MSOTUs6yqm7FqvYnP6Bc43bub5vpvOQlNUcE0HySACpUbPwvF3p40oflB1cNmYebtkLY0xhpZxS3Ibj+N5c1APoalE'
    b'AzP3LDTXIQmnHztqaTnZ2dfnbLEyS47mnbKU+8PKCFpep94M8meVYfl9vnBAxr0QVquoFx2ibfpWwub7JwmPjmEYH5/oMLkaPSXh'
    b'2tND1lau/DjKY3dVhoPQA1vgLo6bLMgKPjPp1Qzr9oKU57I8yrVQqWW1rHbMcdzxOqRjyz03NrKNTabGUtGcEGVm2WX/pcv+83hx'
    b'3RQj05hUK8UAniUMPc9jfj7PSu7yHCC9oKLAMI0Aw7wo1q4C/dOiHhdgi/GbUR389cw8erIav9orZN5pchZaZNWKDV7hZ2G46hWL'
    b'GQCfYhtiWqPNQt7ZxH6ccR4kt4/fa8DxsbMDZ4J1ggNo3z9PxP65fLcVSxdfLaMs1cIF1aKXE2LiUPjgUHg3ekjRoqPHZ6Z6d2sc'
    b'Tv1ifnrxgpfj6PX/Y/Sij/3tXgFsTQFKEwV4OXBSy2ma2+VcDyuy/WJWDYi8ffwLUEsDBBQAAAAIAAAAIVzxKuvdJgUAACQOAAAL'
    b'AAAAcGFpci1tYXAuanOdV81u20YQvucpFosWIGuKku26cW0oRhI4vSRGEPdiCAK8JlfkwhSX4K4kC4aAXgqkKXLpOUV7CNCil/ZQ'
    b'tD73cWr7HTqzXIoUJctGfTCpnW9+OPPN7K7juKT7hFw+IoSOFCdK5yLQdB9+BzJVmqhxdHRMuoTGWmd77fZkMvEn277Mo/ZWp9Np'
    b'gxzQAB+M0kALmZKcpyHPnVgq7ZEsl+Eo0Mojiic80Dycr71kZzzxiEyPjcQ1QZRuo5xlMbgNZTAa8lT7Qc6Z5ocJx18ODcWYuvtG'
    b'wUD9IGFKHbEhx1gzJvJWyvVE5ue0jlJ6mnBfcf06lxnP9dShrZZB53KiaBWvn/A00rF1UcQUcxaKNFIPC6tEr4isFNnQBjInTuEi'
    b'wZwQOSA9evvt+5t3H2/fXZHr3369fn8FwdGb7z/e/PyBXP/19vqn7wi83v7w1qz/+Of171c3v3xTYvtlNsvYtdAJXxO4ylhaRk4K'
    b'tK/5hX4uUw0A0DShlYD5x7Esg3I7RsGqz2opO+Phw7IFwBWJglVar0AQs1zfafDo2DFshYQgK8vaoQ6W/KkGbp+NNHfoWPDJM3mB'
    b'qeuQDtkEIpt/63SynCuej/lTlQFb3zDgOuqnMuXr1FguWCsWYchThOt8VMHNNwnolouv5Ql8lsBWdATZIP6OS9pNMpLPTJB1ZSVC'
    b'jpqx0KiLjwOy9bhD9sjj7QVkxnSMzE35hLximWNjmHctg8cYcumIsOJOjZm9cz71SCJSrvpIUGOvQpJC5IPGIQtiB8UYET6Lwr4U'
    b'SvtaRlGCycTq8mEWMyWw7cA46XYhA6E7J+GsxqZ5mBBMCul3oF09IjyTgCbXEz5AkqDIGKXowWSIPJMy4SxF9R7K+3NvheoFEh3V'
    b'D8jmzg5kcffzHXCioa4n1uSJA6Zcj0yxYLZ2jmjYKT7/fp4irmo7k6xF+oQQ+ukr8snlxQz+FYHMyHN4t2Fub2Kxv/iyU5N7dfEu'
    b'ine3UDwFyQ5QHd9O13k1BUPPRZ3CiFcWi9rhbDACCuaLJTFkES/W0FnBRTvwhK5wQwG21/sfQ4klOB4M4MV2WUsFDDgWtWCLkue8'
    b'ylrRdXYQobG5JOd6lKfGQX00zduqJKtlk1sSVmE4uOgL2K56Tc4Bn6D+S6swy/pubZzZiEx47tKkN+w0gx4TDcr9lW2HWUQUzg2P'
    b'DFiieL/eddaYZnr0wH0J/wr8wsAtSi1HOpBDrHa9exarbjHNwpfLtdobiFCm4jDJZ6dLERT7sZbZQnO1Nzsb9FO63/jKUN49+x0q'
    b'sCjF/nnfNofFG6XrjCHH0qieMmO5sSVOoP+BJG++2n6RwNNmwJxrVM/mQGcmC4OU9uvfA+4bxipWikTD+SlHNs7nlZ1WpiKYIrsl'
    b'bNB///hAl9JqqQcJsymxX+zu15lZgFfO29UtIuZnxdqkk2JtJqGhtawdLQze19PM7PJWuihcPgfYcBq4Onlqk7jBHotd3pRxQ0da'
    b'euQYBGlkG96kuDysuo25bpKpuusKf69fY4MuHoOtb3eDkn/+JtXRj24UHnsoVwfIpj3DpQJYnfsWgOMasJl4PKh1i/fortiaOqt4'
    b'uhD2Ip6F4eEYwLjj8xSoTIcS7hawwnPqOW73yfywYfUfZgA6YcwbBpYLdZeJARBU/U/3Z8moGfnDHQeJCM4L7fKus+S41pXGTHmU'
    b'ts9lr/VLjVUsz+QeWisvIXAJ83OeJSzgz2ORhHA5c4yWAWCzV1x+Da0GR8PuZXGDm+0/mrl4TvwPUEsDBBQAAAAIAAAAIVxYfSsL'
    b'VwsAAG4sAAAQAAAAcHJlc2VudGF0aW9uLmNzc61a2Y7bOhJ9v8D9B81tBGgDlqPViww0BpjPuMgDLdG2JtqGotqdMfLvU1wkcfPS'
    b'yQBZvJDFYtWpU4v8chyqqs8Jxo1P29Opwt61KPuuQj+ysqnKBvvHCn/sUVWeGr+kuO6zHDcUk/2/h56Wxx9+3sLbho4fn1CXrbuP'
    b'/eUMq/2+QznOmvZCULevy8Y/4/J0plkcdB8///zjxTo+yw742BJQY5T711/7S1nQcxbGIFbuDyN4fUD59xNph6bImKaI+CeCihI2'
    b'veYDIfD/v9qqJUv1zcKr8JF6tO2+pt2HF67g3+Wv7OY7vU/uJkz5Xz983v5Lp3PdDy2lbf0bl5cCfuP+v6OCJmHSQYGCT3CHEQXM'
    b'yVcAs3/WuCjRa40+fAGlTQL4W1xXPWC0bBpMrl0Lr8u2yQiuEC3f8U8bm/MidOjbaqB4D77IdnA+VysL9kcArd+X/8VZGMLHCuIj'
    b'FhQdKoqyOWWAXm8DEcBDoKR+h06YzJHHQ+5GfDkikYVcmLDjEDmVTRZ4gcdOy5nJspciLnKMVdViGXzTyYcB7Nl4V6avsFC8dqh/'
    b'aEmBSQY38+D+ZeG9xEmyTg9qJL6EYXiIdnKtz1w69Fkyq3NYY3RM9pxbxmhWlUtN5YBDNNXCaAvSKP6gPjfGaAYu4x2REsH/zVBj'
    b'UuYZRYehAmzB+x7E/l0givwedMd+W5f022z0pm3wP8q6awkFAbB2RU6xD2p4M0yW82dHgmpgKaESKPcabtYAqmWOqvw1DIIvnu/l'
    b'Faq714h9nKyi98tyA1ZcLBZu4eKO0iRiaww3Xaar5P28TAFm+sYLWBg8/t27ztYT25gNlyFsuyyjkG1zbCrr06h9tJmJlb3WTpH3'
    b'VFQLtO/fS3yBbxDDtXcdAS70SJgaoDtj6wWAkkWqjV9V3Dm0bxMBXJfxagOCGCoXE8w1PeoWXAre7mcl4Oo/XQtUtN+Kzp1hBhaF'
    b'pK1AujjdFxSUMdOx+EtkRDv39LjCOV06vnGpsp1V8Q9Vm39nCqmCj21LGVxGfdeMSOEvy486AelAyyGv+j1oUvIjxT0Yg22Uywub'
    b'bzmAUuY7ZnKP/av5KXKgDsQsIw7WKDXBqh++ki84cN6K8j07lqSnfn4uq8LgQRUwBwSmBOIQlBew+8ISn1UXGftHP1I5w+vU++rI'
    b'6TCBiqNGTY79AlNUVppxdtLD8pIBt8yGhVZiXrLGFDhHCgH2ajCIIu3FlwhRF78ABo5DzxSkJWV1lw6sO8vRAZbTQnBZO9C8rfG3'
    b'CQ4SM7GxX+rGbgqEqN0wUQAn3zt8J469Sl5nhR2DCxzjRVqcqasptz09e9eR6c0YEatzXFUO+pORH7PIZ8Y2wiI0rwgRXkG92l6A'
    b'tib768DeSfcBRjkpSa/GHLqMovlBZiibonPUmf6KTd6sIDYK3PP0lWXoyENWsXpkb4ACqJttJVVLuG7MBtHaCiumC6+Wfb8lh3GL'
    b'4P+diN9dYGwyLwMI6gaqUdDuEQXx6/2oD211tT2WrBjps9y1kKW7+0s9CgnUaCJgIfRBp+uJlIUPYQ9UAJ0EVA9D3fQs1UId9xos'
    b'wyOUg/JduIuYkaIvCx6qJnmXDVywV/iXkoGewYukWFoa2B+3xQAfHyCQe60EqBHNz+B/WO9EmTC/5TLwV4566s3lZE+h5My56mZ8'
    b'qEoB60oAsWVe8NN1oYnpeGgG3tZAcg/6VRCfbAMrAnT/rTlyeM4OLbAJM75Z5P0JvtZjX6gismNL+lHxhCu+01nFWOtV6ICrK6f/'
    b'oiRCowxc5Cow7ogRCXh5Z4V49bkM/cIrTLiRG8OiMXlNlhqYF0qa2XAAMT6yASRk+6ze7rxzrBC/YKJo6gSUXKIWBoluWSEOTDfa'
    b'X9aeoMJqHQEUtrx6Ez4UdK9X76socsrzOGAMOov4zXYMYRYHKFu5e5fOryRfKReKblzI62tUVepKE4Ilgv8bZj3wlQw/17dXV3kU'
    b'p+MtPO1yW5ZGIit6JmGeKBB6NRuk5sH4HW4BJcmNOm18r9cIEG7Txr/bDjffpthkSNy74Qjgg0Y8SI/T9MYLTUA7ROsEyEULidDP'
    b'8XfggSz8GjvrdbfAY1nREdqaxGgSIuMbovKY4aZ4LNPgb12sXq+z7d25pe3S9SFnS6tG2fGCUFTKgehOPvQVIa8Zo4jXHBapcvmM'
    b'Sc0zh7IwSgwdI3wRwf1Q0QmdbBwS3PEyGuAa8MIYBuwd9akqvweaUaNIixJhdQHp+zl7w+wQB1+mtC14z5myO1QS/4ALgz1SLoJX'
    b'EAGvLxR/hLFmoBeBzhp1V7O4VZKxAjiZCyZjxnZL9yLBxKsUoECTevXGogKYUnQS7tW7tdjI37C0RtD9gEiDLufqbxPMBRUbMDjP'
    b'mpJowGN4r/TCkFNj7fKwZ2xEr+PYVkWSSQLqBjtxMg06jIsHCZObdWsLJgwwDTS2avvOVfASU2uZAcaFO2lRS6QWHNz78Twli3is'
    b'WMOGNa9RWYOQBvrohN9+YAWF0TzZNuKrPA1Jprd5DV42x/aq6uNZCCKAncmpqVijeym0nHpGDbQ+vammtogSlE9gY0lMJa7IzJOw'
    b'4Vz2UA/9EGDW9IlM2VCOtUpNzOq59U2B0LqI9SxfjAqsxXprcAtcKia3LvbxHtAPy86QtJW+QRCQnnhrVDb3BYXbgNdGW13Sir3/'
    b'eWfc/OcfnueY+2kATfWxa6z5zTGSniGoymZ3aNC7h+5FobFHHeTdRK7GFzqbTMxglm7TF6v/DCWGRCxo1qrKVGXsblDtMVQCl93U'
    b'/Uo7Mipt4zTp9XnwxIt6HRao6S925DuWQAOmV8dJqh93t0wzTn6iTFK7PeOgp7oQyzZGJc2n8MUjYbDVMOpzHZvYrzVtfAUkM0Lt'
    b'aaZ6wDgwMTLmdioRou1WZ3A5LZHDEk4lptLPjykVhD9sjIVXjRh1DQvt6l7dAqTJrJ+dUf86ZXzrkcZieXuHyJz2lqe9+qQKjw9U'
    b'H7vYZ9h1EzfJ1sw07qIp4QX3jg+iUyuJM/3VOBZUCH8etBJZJvu28ZHczBfyg97uZmX0aHZzeOzmPqUTvLH3VtYTvnOKFd6xG1Jx'
    b'z4VKZqaf/v9IsI4Y0+ecuTY86XuoKbzX+TngLnVkVaWh9672PEU+z7D5f7SE0ehPHf1ZjPvVR3p8Wry9K835mGTHZ81pyhnKuX20'
    b'vbV1LcbUkzrGHCaNbqvSDzVg/odDaDxdkTV2d24jUaJNsYUMNjUUMx059tCrIKlgqrixJexJP+I5oIJP+hx12HSmVQVI4HK6/Wwk'
    b'/I5gZWj77DzFOpMzisjcCkHrj0+NZ1TuclEtD/XSWxN2DhVXR3b61FKdyYf3H6pYDTV3+A0Gu2Hr0aKfdaPCDoIG0lQhBwVsU819'
    b'v555AJobl9JmsM9gQhZbsTnyFd/zB4SRrOOfOZKNfbWJ21c/tMJO2CeJLEPo2c0cQ95e+SZJxHjUuB4RYPlmHei+UYnb9lhgK3pp'
    b'yXf+G7KnjDz2ZyzpLyPHoEnbxeaBGZ+ITWOx8Uk+H52oNakoR41Jgu4sNfiWrhu88Ye4BX/kozyMmn/ponv0tvTrPF3d33z0olbR'
    b'zpKbQ8509w1t5xMj/UT98ftedoXqxPex8DelMTigvuz5dMv6/RPf6R8wvUD7O7lC/EjRxu2ts2TzOU2TjQ7joYBxumU8fdDONhzK'
    b'zBZPpjEspsReeFPOOJmcAysy5gLaj6WUdQE/T/+BlXXOdNW3FRPCOd6Yvivz/OQOQdxsj5/iEZv/nu/G7FZLyfaOH3g8eri8CiNj'
    b'upOywZFLv/GnDmppZQzlXL+J0LSXXl1/ebSpYY952ZbXeCF3xaG9S/ygwvg1ohEzJm5X+UDesY8IRsZvEJJofCq8kfXds30s+8Wo'
    b'nO3Dn/8BUEsDBBQAAAAIAAAAIVxaPDZCJAwAAIUhAAAPAAAAcHJlc2VudGF0aW9uLmpznVpbb9zGFX4v0P8wYgCBjHZpCUabeDeU'
    b'4AQ2GrRuAjtA0Qp6GC1nd1lxyS1nKGmjFeC2SmE4DuAGduoEUuA0bpsWfXBjN1CB/Jo+aqn/0HPmQg73Ihl9iEXOnDlz7uc73Liu'
    b'R4J1cvDDHxDi5JwRLrKoI5w2LnTShAsSpp0A/ssHLBG+ebgRM/zTINu5EGlSEfSY2Xt79G7oOt08jnknYyxpirTXi5njNZCxyNKY'
    b'Lz4GFGEkIhDA8aQsUZe4S+oyMh6TJcPCIxkTeZZYAtNcpAMqok4A/3b6t1gYUddxB1HS3ItC0W9dW10d7nuEJiGRq30W9fqi9SNr'
    b'Oc0ikIWiBK0YVniHDpmnZdF2ifgwpqOboGD9Ir3RHKQha1X6m9MxE6RL43ibdnYCeOCsQXinz8I8ZqFZiJKQ7QerDTLM2G6U5vx9'
    b'2mOB44Dt8iwD0YLNrQYZ0GwHzmxuWWIlcGvAWcw6Is2C9dLCv8lZNrqj111DYCs0hCuyyiUgNBVMe8V1wmgXFFBEfhQGTjcSTfnm'
    b'tNViPwpDlgQiy5le4UxcFxBQ4DfmOuAu5jScXpbmQ2A1j4RmEW3GdJvFQHj++aPJ31+SycffFMdHk6+OyeTFy7PT5zUnoHkWiqzC'
    b'BQIuYfvicioRiZgtJONDmuir8VJfjIYsQMbqybBpq01YfwciFB3l/PcPD522oqwvf6qpL7BBcfKyeHpElCngesnmAvrJx8+KkwcV'
    b'vdRp7oFoF50xTONIMKOX9AgdDlkSuiiZMok0n9demKtDlnXTbECTDpMB4Xj+NoMV5kqGtrv6lN8sEyJwvWD97RSigiZuyb1KGH0J'
    b'pnu5u8e2dyJxcy5NlY++zEfG8Wq8vJsnHUxlQuHPLnufJgzqnix6RNcPsiBRnNf20mwHnN9hZJ34qBEombBWkgp3U4X8lkntw9pl'
    b'GQO734IU5dVlKmN9sM4N2um7LA7WWexnbJDuMstFIRW0yeMoZM10EAnH89r1XK/fhFLdYYK7KFl5lzI5eCvgwTruTNcADytIMsLt'
    b'61lGR343SwfuLOX1OAZipaJhC6oFroy6hu/7WHQ4eNM9UEvyvSX/9btRLFjmakd7h4YP34vASeq6KCylhgso9KHZqGqZ/dJlmyCE'
    b'60z+8c3kk1Ny/uBh8fQxOT95OPnrkdPo4dZrWILjZjdO98CEDYt88uKIFEf/mtz/iyb1eQcitsmZtChQb7Wn5MmgvHeElqWS1hgk'
    b'Soa54IFipl4cr71A5uKzP06+u0eKJ/eK06+MBJgycBd6G22KrkG5MAqypq6asDqUUYNsIHKmgrV/FUisKrPikOLLjyZPQUslUoPF'
    b'tmqHdR1pQuMRj/gcJbH/KpsiaROaEgR+B3M9hXLh2aTTuj49Pv/0Hhr87Nu7xXdQxv9zdPbvh0ZrmarN7ZRmYemj4uPj8z89Ieok'
    b'FLPHxclpaSUZTsYeenGYpWEOztnO0j0OHcnW0dLS+ApFNp6izS402yjpkZAJGsV8E3e3ar5D5ZWaWjMrXXB9Nl0kY2MkKBybMqMj'
    b'ndTAvWE5EffgEY7cwV3po0WRsyh8gTX2IV7a8Pzx8dmLo+Lzu+Ts+XFx9NQijCOoKZLSdpqy/NffF188gk57t7j3BA8XT54Vz78x'
    b'+VQGSIXPQKNUlI5Ac1I0AncuiLM4Si5J6rPnd4vf/5YUv/unjJiT7yECzl58jyFRfPbS6BInTS5kxzFKf/RJcf/Z+f1TUqsKFn2a'
    b'C8iDKtJUiEEWAhleAABj8tWJdQBQQMhL/WChH3HQbwSokYZz1mt6h6xL81i0jG5m53BuDY8SAByyIDbQG7yq5Brz4aLmoADiLSr6'
    b'kEH77mpDPUaJK3dQO+7HLOmJfnNtunb30z2ALnsEeoaLhJvyzJYu4w0C6LS273djCp1sKBs69pIe07SGMZyoNbWDqOsu4T0+tHwX'
    b'A/oAAr2OQ6abXMNxTJvzhzlHRl778LAuu+wvgS20XIFCR5wVpfvKmgevV+DdMoIxW9dVkMgqkktBIHl4ZGZLbeizEqsByqDbCNSV'
    b'A4JgVWGymfWaAwwHGydLpF9uQBPsxJTzn0EU+TQEWKUsg0fCCl7UQgYQ+G0cUdyplg9txIK722k4Qsz2dprLOvdOjKPNbaBx66bt'
    b'pqmwB4Cp3gLljg6wlik6qPyvwlTNVlWgomy+WmwoRiAgIOdBU+6IdNgoBQCIl8ZQK3oa5emFn8jT63tgaYivKElYppbIBnm1s6RF'
    b'Vo2YOjXdWXbNqx5EUSn5WkOJPQ/qweT8qxSawS6N8wqA1V3AxQiC60MgCyTZeuBfu3YNZHYckOcOpEXS0wzm3AC+viMRb+XsqaGx'
    b'7kucSmto24W8ZvvDOOpEIsDt8dhMobWTLFFxXE7RBkyPx+Z4u1TPilk13cOU17sKHRWyWTMydlbz0bxRBPKKcwjyhraBuWaqaune'
    b'LuftOVifLC+TpQumiNr2gjGidh9M/Gj5wIgDnnKNxdBrZjz925fFd8/I+WMY1I7Rk5acSHZzbQ1n1+LPH02+foD70HOOim9f6uN6'
    b'3ZvecKqCpS1Xr1haOo/M7pq9MsCrMWTOpF59T2hPRe10/pezj18rTRtWEKhBZl7tImWOrNXdigwDey6rFF/SITQeL8nBxvrSU37r'
    b'0YDkPUR0c2acVwB4itEOGwV6FFmZMwLN4t4NCXw3nGqpBf1rxbUl2iihnSEajx3H0tD+ugNOBSHsOUgXc1T6XdlVtIDQXaaguoxu'
    b'+2ZcsJlD9aGZ4L+IRN+dOutVEGyDXDoHzjMoQB4fl6SQsv0bS1rg1lgAhLcFs25vkbJRkvp3L7BLuaH6q2WV9WAVBLcWgNHlDlRB'
    b'oHE5gMJOOmBNNVtAaADDNWwSNlyTDqta7lv+m2++MeMt7PpBfRyvJO+6FihYX/OmMJ+EfPUb8VshHUL9gYJsbAMwy5XrQrDBUAAA'
    b'0U9vvWmeVlZmwwilDirxbanknmpH3jbg3Z1y09xdNkH/jR8rpAkzNcih91+XHF5fW11d9a7If0sOJus1Ze1evfZWAFxrF1f21l1Z'
    b'Ne9ferXXD1KAvavzmqXpjFWvlHDU9EvvoGqdsgZmDGKFi+tJNJCffG8i0nHLlgsodM4dgg3dkMWC1i7R5VQ7uV6yLsHsK5Jbo85B'
    b'gner+VfaSjgKSPHGLlBj9WWAXFynA81qx2ngtzUpomQgIerltGZQuHKFfNBnGDndnKOyYJYs2oeWiI87jAgYdmSSEQEdETBDmvf6'
    b'RKQELRlljFDIBJwRJeT1Nc+fMjaEo4zIby3lrwByCUEAyMYy8uscwhXCJiTSk6g2oV3cGTDKc4QIhPZolEi2OIZAbk9/LSLT33Mu'
    b'1v5AuWatfdjAgFBW0J114UHKR0lHnq7Kg8YHEBL1T/ztKiTbOiYO66hLQ29fx2KFTcZjXFaI5fb0Zh267UcW7se3KS42+LlR29Z8'
    b'RDaqCgfosxhPzfCbAVMeoXs0UlL5HbBGya0qAgxMI9Nm3sfb+ucnV5qoZIovJVf7a4lkWRpfpnf5FcK6b6FitWshaAG/kYqIwDiY'
    b'Jj2OsY5hq8Fem0SCk3QvQRyhe1FJk2BgxkTXroq5QW7yZwdncvoAP3N88bx4epfYSLA4uSuFmDx5OLn/iNzgnQpPnj9+UhydFl88'
    b'8p1KS11DIVvBjlYgSlsc1mcHU1DUn9IqszEPeoH0CcB6XFcDvnz0ETkBILkhfyJzlpfLHLggBQ4vv1D/WljeZwe6wh2Buh+ADQyi'
    b'FaZSmyaKNvwLMeDycn2KwZoEpYVXc4xnBcR8aLwIFpk7yg8jKURDpkwnHwHxKVJPvkpAqW11OAUEpv1llakLbFjFbadPE8B6DcPH'
    b'+jln9phK6IsO4706nmePQyWPPqyRLySFCbU/n3s1fs6pv7PKWOXjVeirX6TKX3cW/xZdkmjkjl/Gbksd39uG3N+FK+pd4NKQQnT+'
    b'f3/lWFnD4z/PB9tw8aJPDOPxmreOsGo20/1USe2WelVq3crVb96lYhl08SzktnZ6yeeAmPVLsK7+6lyEuJZz5vLykpo3SxPUyCD5'
    b'au8wMMDJef/HwCtp0Tjg+baAcy3MjUanH8UhOkC9UvPRgU+935SYv7XpqKHYaTiYhs7W4SVRHqc0nJtPXVAWyg5+Nx75kNeJWxHV'
    b'1Dj0XPUD5f8AUEsDBBQAAAAIAAAAIVwA4lGc2yAAAABXAAANAAAAcHJvZHVjdGlvbi5qc418bZMcRXLw94u4/1A0cd4ZTe9sv82b'
    b'dmcVgOFOceggEPGE7Y0Joqe7ZqdPPdNDd89qB6wI+RCEzkBwnNEh7pFkEeZ8YPNhDQLkMP5i/5P7uDP7H5yZVd1d3TMruDg03VWV'
    b'WVlZ+V7Vu3OBrX7z5erbe/Rz/9HZPzxiq3fvrT4+aeLv2cd32erhvbPf317dv8vOPrwHbWx1+97q1r3ln9/DEcvf3F3+65eru5+t'
    b'Pv4dW/75werbE7a69fDsrftnd+4t3/2syS7s/PQntVqd9ffZmz/9CWPaPOEsSePAS7Xdn/4Em7xomqRsNnYTnrA+O9BOH98+u3uH'
    b'Ld/997MHdzWdaatvv1g9vIVPy7d+e3ryD9T23edAOD198vj00c3Tr27CIrTBboHSn8duGkRTRNoyDJ21W9k/Lfyn2zLU4cmMc/+l'
    b'GUIQHabOLBipM7M0LHSnks7VHz4E3hBZ395e/vNvS5OPuJvOY/5LvhCDn3XjmIevvconMx5T12smgl5xj1+7PP0193De116OeZJA'
    b'33rPVaQOm59beCF/7dVgwjfN96I75KGYcXlysvxn2NC7ny8/IOatvrm3fO9mvuV37iwf/mlD+zvvZ+NVoTg9uVWabxL5PPyVOyFe'
    b'vMn89CLTTr86WT28g0Lx5SNAEI+gbfng3vL9z84++HL58PbqHz87+8fH0DMJZ9B15cWXNXajtANhkBY4Y3fqRxPE8e7nKHYPboEc'
    b'AnSySFI+ga31cM6vb5298w22prjbo4D70Lp6/M3ZJx+VsQeTWYF7wt0pjDv74Len3z08Pfk9EsX9gBpXn324uvOJaExjztdXFgZT'
    b'7sY4FIT97p2zP753+t1NMRvOt7PDXnZjNwx5yGZxJLeQXeN8ljB+xOMFm0+DlMH6WDrmMIl7xAHnIXA19PEXRmNHAvQyP3avY9sM'
    b'Ja+J+EfzqcCIXVdcbwzkgI6RguX6JOaFxdaO9YX+BqngQdtpHDcWF5ptQ7d6zvbxhabldLDBMbbfuNDsmWKLcyRRME2RYV4UxX6C'
    b'KMRTc+LOajN8l/PUms3mrE7N0/7+tJlGLwTH3K+Z9Xrz14Clpula/si0emmakeuJbRGNjA3BFlw80J42Dcu2bQB92hiaLYuezC60'
    b'Ofhk91pG29EGegZ2FEQhTxHQbtmm08VBlmlyu03DDattj/CpZ3TNYU8BBHniIcGZjt3q0DSe1bOHhKFtOw5N2OE9x/UUuJS7BGZZ'
    b'MIIGm441FNPBtD3HIjBn6HmuAua78TVaXhuWYtJgw3Qtote0sjbHbDntEpXB4VTM5xgdt+MScbbTawm+jFrdtkHz9bjNAVDA3ZCs'
    b'zoVmFoWLmthGnY2CMCTdia5xnV0P/HTcN+vFTsQcrMqUbe0h1CFBo0j0ta2GeJKY6o0tjZBhD/7iu0CLLeKpaNsWM0EPPUDHzv6W'
    b'JPRGhd7rQcwzer0ojGJdkqnzY9CcvqadRy+q6Y8geBpNuUosTfIkWtlWg6ZubJ1P9TA6FoqnX9d9fayDveJx4IYKrUL4D9JopieB'
    b'z3U+9XXuH/IBqAKpxEEGNNDZ3/SPG9f1v+0vGr7+d/03GuPdypJpWw8OcM6/G+gHf5P//i39HtPvQMfZcJJ6I4NnGWh5qPh9Q6J4'
    b'A0AFkZths2mrsMQCgM3WVj+HXel8yIFfOAx5Fp/Pr5kLOp7yTTyKwUz2a26qgz7Pkr5lkNF7Jo7dRXMUR5PamyGfHqbji9R/Q6+9'
    b'pgf1/v6bxWrEFG4/uHDFTcfNly9fsHZo8G4xRvL7AOZZNGIx0IuSmlvX38jeEzBzbn2QQ92o54/gHF5F0w7MZCBFsOKEDXl6nXNh'
    b'89PrEXSG42hOy5QmOBpRp7S23GdeEHvz0I1ZIrxLs8wlt4/MqB3X9aF4gnkKGsQYL46SpD8DBkhJTI71ZDHol0z6rlwuOooLyXEj'
    b'WezeqOAJo77bDKY+P35pVHObMffnHq/VZvrrwFyapDar74mH1+uXZhdfr1dJGQc/AsX+OShUBRjqUj4OjEH+aA/qDSGn7kEYDfSh'
    b'/HccDHQX/y2GmmWoYtfJCpGcwx43Wy3a62YXxh+Q0FZaVTR6syvnd/NWqzTPuTYkTKURScauD8bp6aHhtXxLW7ci3rHuKXsnfH6V'
    b'RVt7KDYhZ94xGbpjNGbegp4X+Bz3NbPZLiw5TftE6+xBmBPNMzLTYz1d6GmQhlzaajcEr9XXktSN03PJBmUuE64zYGpfwPb7Grxo'
    b'l9LjhnMxPd521ld1yLzQBVnWwum2O51GKcX92v7eDJSR+X3tilgsE+tkL+avtXTR6IAvYL8Amz71y14rdwTRzPWCFPjUbHdLXmNn'
    b'/0dw1Gq2Co5mOAEyBfVnBJYSGEGlBIVdsBJvHMXYSIyA9n3oR942tvZ2cMj+3s5hdWcyKxmD0zvY2kuOVOZMRLCoQajErz8bweQG'
    b'M1i3ZzG7ZwCxED/1tWByqDEXbOp2iNlEX1v+039A1iUThNWt/4CQF1KEZp4x3Hu4fPf/QwoIiSHkh3dXf765/NP3bPUv368evH12'
    b'5+7p1w/Z8sPfMZnXibQiG07YIFvMM81bbPVfny+/eohj/vBo+Sn0KAkeg0zl9DFkmfdurf7zLqWdXz9avvX28t3bmG/Clvt8lOzv'
    b'AbvBLbDAp2WP3TDSkNXbbeNnxOjtDj5Iz25Z+DLmweE4hTcH3gAD/7k7TxJICZ4N52BmU/+v+VFAgtXXbNy/HTHJ/p5IB34eu37A'
    b'p2k2aQxqwbcPoRWwJeB3Gf6zTQIAmuz2ehCyIR7qi0ajhMPsYES08sCO7fb4aG2gWRnWHnGfD4muMj37e/jghlX6RiEEQtuHYXR9'
    b'I31mBwJQT05SKEDH+kFKjA6Es8MqpEGklUmBBtqurTzG3drjYRjMEqFQTqsrtMmCkJjF2GKhmEILpAOZUs3jsPZ0aUF1NFiZ9wWH'
    b'exXUAVDSAHYYBz6lXiKeZrRPDDMTcrFBlnLrqDeTGaZeONoPEm/sxodYviApSKTLHUVxDSw5iNe2bewe7/U7Xfhp9K1uXahhczZP'
    b'xrXcgWyDmzAoNDLpaUC5idMGZuvNdkvfKpgN+cNW7uiyeRZ9wLC72Oub+APzOJvmAVrAkuI8na5FTz92HmFAiCt9wGMauml1dXR0'
    b'9Js9Ox0dkh16tg2zeLYd3TQ79NwyesWzjeMNem53nfy5YwOs0RLPbVs+Z3tXXRdRpec7XqhYXdPb6oosk6QD1LOQD7QCdVhoLmzs'
    b'B3GazU5dV0c97fujzgiySEvfKsyqkKTtBIK4WXnHWE3aY4zgDggJRibiwc4eWtlDJ3voDQbgLDf7dhGXKaz5MW7dLtz60z3Px2JS'
    b'7ukgu6Y8u5LwmE00T1v13Ru5Ir06jjlnsRskEIJOovk0pcqECzFsVszAEgZ0zgLu8a0EfLTHgyMcBYs54osobq5tLeZKDnDU1K1u'
    b'T++1QQh0DZNkDcJX6LMNA7QGus0e/GvY1f5W1m9Zpt5z9F7Wq6qO4OUx7UOrZevtjgUsLnoW1GP29FZvUK9Sh1EJTNrWu7rd1jWq'
    b'FxToq0vpocroDiwJCGt19XWIwma0DBtsRrvbRpNhWptNhmnrLZNMRruLT6jKLbNrdYcoovYmQiSs0wOutfWWTWrXlc8I3+kOR14P'
    b'4S0p4mI0zmDhaFiFeMbRPZe3/ZEYXS8M60szjoF3nIIdnQDLE2lCk5mseb0+53MUGGiOoc+dgpywYOKCGZ1wF0udE3RJ/jxWyl+b'
    b'JaRt9wQjdORo29E1LL9IEcDOtnVuJ4gU8AE2xXT0trFhQ9Y517ZbyC3T6CIz4KXdohfkRtfn7qgDRqDp1BXXpUZaiedOMV6T+TGR'
    b'ABbQ6BG2tsCmvIgdEqPkDjld3+JUeGpz3+ZtjRKJLYr5lD14NeBsCP4NFWyKJb8RVt5IHyfRkawcQp4JexPR9uRuzcMKic/P0Ujw'
    b'FchvZFwH1KWHlGVsk2pJ8oQOoQ1r0Fu6JipwSn/H3Ni/rphC/awWQJTVjyoDNlDhgNIudMdGrheEVLrROqj9G/aXIBxwX06vC//p'
    b'sDhcWYl0B71ZW7dJkdsdvdt6EsbKzoeQ2sPWCx50YEd7uk02q23qnW6Fhy2wEo7uoO3SWwZKQkFJJllSImlsW3c66GbhuWOUniHo'
    b'ki9Wu/wCo1CePMc1OUcdVqRW8A/MrgOOGwjArd5orkrbBErWKVnPN6jdaeu9NesJOSzSgWldxWupgrwmfCRvcgNaetep8A0s/Y/m'
    b'G8oMOQ5kCbx0nPKLIyyqZ7itEVnE1nla7blHEF+gXue4Ld0C02MQNjD6QIojn1soN/IZZUjYDt5x/RHYbWeDKufHPaC5KQQPqMMu'
    b'8+ape91doJLHPIRVQU7rQroSBpB8s8SL+XUaOeZYCmNvQGKabFZpy0ZhBGWx0FwCF1plPwsdJglMT/7/fL9lt8BtdTrotdqbnRZs'
    b'TKctnFZPebJ6woQ6vZbrIbON1rl+mrTZbm3yx7ZFe2rpYJntH9Z3UEML/kMBJyeQC5NQAOyzelbWb+TuQ/RCD5oY0Zv7lnLAjPtx'
    b'3D8Y7FLUh0ya9o3dKYTpDvw0Gnk45/anO9B2wcprjKaxS9CC3oNurzG9AI4WyDUb3WarVGLs2EWTrDLmAdr5JgllJJdamgt9emc4'
    b'4iZuQbtVFcbqTnTBpCC/wZBbYNYtB/7rGBss9bF+3LBzPqMlrtr8c6mMOSxI0S0L3SKYTNInoyufKXax+AiDcHuDDr3gehwLpONo'
    b'NuOxLtSFULOjIAmGECanYwiyD8fkDCOMYOJg0lT3EiJbCIAPDjAZwVWTmTVhUaWXjpm9GK3sZaAz8MHXEBaUDULAHgq+aZefW9mz'
    b'lT1vSHhQziWSLoXE+H+zkFwRWRCpWE4UD2DVcP78V0RvluPY4pSo53oWRH2FfVOx2BkWQ0IbOTbEYvqW59DRVLfVG7k8o4FgxMlc'
    b'z6bDs6HncREtOtWZgFngDpFZxADwGKUXkC/5AsPkCyWuZsvDxBXjXpgb1mKuGaUA9C3YM7u7AWibVLbjPkR9jVrws1b9Qkdf9G2n'
    b'QapDpYBasAPN3d2qu6JoHwKE4Gd2v983LuHJn9cZ+tpFmB6S124HpbnIil6Io2m6TRV9b4zFhNS9xhPGZak+BfFiMEJEX350HQiL'
    b'uTt5QkYkeWUDEeBFpJcHKwq2DmNzB7QBsnp6bqFm2CJmx2cIIenZwYDDEWNsDI278rlFqYmMCSzThrCATg27bnvYRb6uxx0QXUGo'
    b'1CVMEAjbYHSzGbriuWXARgIhQj+7rud6lWxB7Afxos8ODgzdoOpEW98GS44b3oMWQSCYWOxCt4l1ix+yG4hT24emNHanCUjDpK/R'
    b'I4a9tW1gwrbVc+q5ZcHxuOAO76IRAUesNnNzRLYFaRfW5bw4JSt9m8ByTBYcDHQ7aAm0UmUUues6vY7fVvQuA7YhYrAwHoEtcShb'
    b'lPdfSI96PW9kbIBqOz0Rm8N0XTzLByi1PiqOgf2u728Axvy0jXkghC0Y40IQIIqvDGuu73wqgD3D72402treTnJ0uJ+f4WfHLzRC'
    b'HPDLvhvKdRFReIatL91ZoAsTOAr1l+oJOvPSYxg2nePBtAvR0JE46wsTrmMms8DMJW9IgwmEPGL4boaI7hJB47YJAyLMTfvMAGQh'
    b'j+k2AzxPQUrc8DmcUTQESTLnynvMveiIx6C++Vwjdx6m2WsxWRSJCzcHYPsP0AF48ziJkCgQcmYMBK7Yzxc1DhII7hY4ADohAwvE'
    b'9Qd8I9KfxzNBScXEDaZixUY+ZcwhrQY34L/i0kEoLDPxxtyfh2oTODZMpp8J3XiickhsyCHHpSQ8BBuFxO4L9jcBc7y4KptrWX9d'
    b'gZzN6VZJ1qWzIzecc3HFC9EWQE08o3gOLB8nrtK43fyWTH6ElIAAzYr7KxO5CX7kzbE40AScz4dUJ3h2cdmvabM48ucEuo2V7lwQ'
    b'gxGrPSWg//7v5XJ8NwWGpk2wt/6iLmV1V5moPAKmBdMx51ppSAB5dfyLV6+8CN1be35wpBgfrCbjqUOpMUndQ64xRL1NO9rXAj/k'
    b'm8dtQ9wuUezvJTN3Wso3ZuIkSz17Yf/zHXvl5zZ75RegiTB+f29s7Z+e3Fy9lZ3RsOX971f3H+/tQMfeDiEuT0xC58IeJZtoSudJ'
    b'dhYk3/b3AkAUSPpoXfnQfWFyMlrEdAloV6jGdiCW29Mozbgim6qz7BBchoT+3WL5KWxmRBpru0CMTMqnVpIVp19/s3qItwk/P/36'
    b'lobo5F1DuqxUm7oTUO2AxHerujw+wxpqgCdvkgFbDQRAv0Cr3arnFg/bKvRWqQT9SWHBuNDhPE3x2sNiBssXL5oycga+yI0XBbMk'
    b'qNwAWuY48H0+7Qt53f/LH76VNDEQheUHn9BNzgcf7u0I7OdMmeEHQ4snHC6Ex/7+6tOT1X/eZavvPsfTO9zaDAexVuU73UrcX56c'
    b'rN55n+0JzS8YiL3AMvVmJXGdtp4YHlGrMA3Ia+wRB53i6X8/3tsRY3Jeb20Rr8VceNqFNP3A8iD+5+oCH92GZZ198lGxss0St7Xn'
    b'irAuXzE4UDCAEjO8eNGEy8PgqibBZvAw0+6xvX/29vviBiRb/tvny/cfs9Xd26vHn4KW2lXF4q9v1KoyflgUOKTSIuF9/y83P/pB'
    b'SSwqtGuKLjQwMyfq0WuZRmmF93MKperiGQL4q2xYMdN+KUKB8TSwsnL3MOZk6vdLK3+iUoGJ5nFuQImK1Vv3V785wcPonK5hPgeF'
    b'BPsG7L3C1wxSXOXNt2YNWAQRJehNe0PXY2Hxo0irrJB68tUJO5kzawKyhSfKOTNL3XQ/ds1IkoRu4pO8GVSSGNdPhDCKiG/59S0G'
    b'6wQDeXryeyGIFe6OXXB+aLK2GqUrxor1xDtUWyoPFSNZZV+u6GRUSVSHFQbh1djC7GZ8OipH/JDkVy4xmFabWba2yTYW10BMZhlj'
    b'03JUW4uXTSmO2MkGZnKCs2SU4OE1hr2Sz+t2Hy2SkPMnCKsM/RSjsPrm3ul33zMpsKAYy0/vFxYh626fntx7kimQeAtbIBsycmU4'
    b'g9GZdlDxKQOt3nR9//kj0LoXAYxDsFPTvDDwrmk6E3f3s7j7EoT58wQvG1+ktlqeIJRRgzt5MtoAdRa6+GZ4stdPxkBDMugUwunK'
    b'1aLEPaLg/VfzyRDgwgjSn6vAEwgUMKK8nPJJTYsP7SbufVM4MuVSGQaTJb8VTL1w7vOkRojr9bUonNqzuziQbKXeGALinQts+em9'
    b'1X99yTCAFLdelh/cYmd3b60efMlWtx6v3r6L31cIH0r3XyBw+eMXZ3ceov1iqwe35ZcU5Rs+cvdg4jLriOiBesMahzVJ8WDw1ZSu'
    b'A5aIr47dwHQwA4c8F4cKq6d4kSnndGnGMkOf2sxRhK9XgnO2xl8clXfShrPSpibnbKqerVlMs1venNXDm6sHf1q98x48fQiqBikw'
    b'XUW6c2/5u3vs7JO7p1/9t8J7xuYz4DR/NZggyvzmXvaQJy3rPKTqYwAWfFHlJvEmhxS2q55p2m6B/DqE7dH1DahnsP4xnjrpAipP'
    b'v8t5VhrN8LuRuMi1cGKRQj/VFyliHawKd2Mch7UC6sy1rJpsV2cgnSywKxNmZYRy/r6rpOq7Raq+q6Tqu9VUfbeSqudViEq+vlvJ'
    b'1zfmw+XUfLeUmu9WE/ndDek4VkbAltXO4TgX6e9xKoRPZbvIVOtZ9rsxh30KoZrxfFq8zIIZeauKukibQIKFy3kKqygABD8ET9ur'
    b'IMP2DFXRmbVkSEUlptC7vBzzbARBozulVTVFq7oCSYdy3bNaJSnu/woCm4GfNEdR/DykeLVa4OsiIyOwg8ywyKEz2OWDYFAfiHrU'
    b'mzAa7ME8HV+sDKRGHHlDMex4HWwc4YkZLmcOEufzEWYt4rCNhAXkD4UE9CBc4ILoWxzKN+jaiy++68E7yj4bRum4evkaoXG1gnxT'
    b'WS3182N3MgtFzUeMbY5AtWuz/v5MEF3XWaXjqaxn0BT3mmpyD4qVZbMB2myGJkwIxq6WIyNIRJePyK3wrK66v7wqpXzIRjHfNb7A'
    b'nZG26JWf269dff5XV196pSkHCpIv413u2ghHjpoEAjIGv8oUEOoqbou4OsDPsPIPyw6yfRR9ijiLlvNQySgakdGHWxDfYjb7FX6r'
    b'CHGL1qhln4LlM2Qg6hyy7VyKKRofiO8TP6Kiy8kXq3fvixmKT9loDjE2w05v9YaE09a4rirCcaYJMPfWwaYYebClP2E3DgDF4FKT'
    b'vjeD6TWtdHGezHUes3AUfbJAUtH/6q8yi124o412DhTqKpZgql+hUV0mC1GaeWUsm5Le8gpc5gvE7x7E9JeYqJsBT6UPp75zwHPf'
    b'ko2VpG8cTU6kGCt8BTAos2yqt6hejRTxCB+h2QA2YXxS2zyLHJoFXeVYCyOnKOVrERwOG1Q+kQNBSgQrCeVeJTq6lH2DKhNXLBFq'
    b'ooSi/e/HyL/CP8KmllwqKCZxOqv6fHJr+S/vIYimKSYdKS3Vc9FpSKrqbK037ysOZn/J+UzcEBRlPHCz2Z1BDwK5a8xNi48ekXQd'
    b'v5WcsrEbjvD6Q3Zq60oe54d/2R1LdxpMxAe/0UiOAcY+k7UmtTeT+ZA+6MS0EHxC4Z5whTk4SdLQ9a4Ra3GdtHHsnAGiuxTnYhEK'
    b'aHju6tVX8RwqIKIQkTYHuwj2EW9fwj4UFAewAHfqrUEpNMrgIBNzFZwIAgVEanAWMF8YpWglmhX9Ff/L1f3HoCRwX6tyQUEoI+Qb'
    b'auW8dJrwTBiq5jPlM8zwcluHDVklNl80NjYpz0VjmhsHJClAoYUQLQZ5K4mrYJQysC7QgEI+k4ImDsGs1zSqE2TgYMRxCCid4AqN'
    b'h2gPVOY8kLXQP/s8HCukEIApTCVS9vtCy+5/j4XZh3dWf76JVJei0kIL5TEeDBCWiSAfYUnu9Jsv8VtsmYCLpFxDfFiu++Mj/FAe'
    b'mSERZEFq2XNRrQ9cFxFbpt9L11PKolCQB4Zh6VCkoGTr/AL1259mBWqVB1u4kII/T4AvCtzi0xD8fESUuhHHjwIsVcY3F0XyykNW'
    b'LM5kbs/ArZQ5Sr+I/zcWPhTgp9Qd3ug9ZQaRZ02FM1WTAggcKjF/eVOJskGR7dJ7cX5bGivSK2WwaKj4uYS/vl5d4K8XYgAvFaMv'
    b'0ymQyKe1Rl5qwLbmtA4myL+K34HVbF0ztPq6mBJC/MCphEoeTl/+a3RpAlngqwqfRxeyOF/P/a8s0KvoMnpGbhAidvwljZmBkRFE'
    b'UTV/I+NEiX2g6efje+GZyy8SvpefuXpV4PvLzY8q7lxWxUlABPylZt5WDja4m9CfsChAQAzlnJQRwKRK+Pf/Ll+9/NKvmrI6nxzk'
    b'DBs0JapNjFPOAwrmTahKos58iZX3VMyP2iAzL4UXdVq6FP7N3JREltiJ8TFoD1qUy34tp56QaZuluSB+QJXFglr6Wx0HKrGDRk2y'
    b'AbZKRkkFW+oyUBJyJ88rVp99SPtZvmBxjmJlxxdVSvIOuaTyejbG/VVXKOThSJGY2L1O4X0pQSmShFKtHbOEI4hBqNCBIiR2DOLg'
    b'FwLIDXjtqA5kym08yv9+g1Wvw/OLWGfjcu+1a9H2L19Zl2zFbMw5hDJAqCyniDM/XEyc01wHcYR4tBSSCPhomGBp2KfrCQJVlrhW'
    b'aK5ChpDW9xnd75oEU/xOJsNVx1sXh+O81z0u9eZ48HaFvEavVJLKs+R/FCOnjo5CjnT26/KGScO9zmgw9RtmyS7SgHYW1cZsUizE'
    b'WI1aezufVHzK3vh1/YJVfBGbDV8Q82HB+8SUS8wytmtH2/hp3AWzs1PDPnqDTTTNNXBv4tMf/chIBGUQNu0K0KZSjh5WgZYrAPDG'
    b'cUMD3VoofwikUYN2/Jr3ioYIx01TKylB6St5tEyFJJdOYgZb9Uoo52u62JTi74ucE50B/6kwU3ZqUkwH5ZskmfAKRuOeEXTF42ki'
    b'pji7c3f5xSOmnKpRHnb69fds01Hq6Vcn0AU98s8qLX/3RfYF666choJeLPFivbeGhzx8MksXGKLKKCCTkup4EbeWQNSBMQfj6vHn'
    b'xkHoQySLirCmpxWjg4DqjRwvxqvm8lIO8D84UosYMLgUsouTR7KqGmuAw8x9JX60mblfOjBHD1xGVHVGcXOTO9rgic53QhJzFmiU'
    b'4wvwNev27AlrpxNOvEcOxgyMePqEoUO6bi4IPR8fBKoKD9ZDLDWy2hBUgX/DgqxQWnRwG9L6Ar0kuhrFNc9xXXXFD6JbVI5jYFVV'
    b'QmUpQmsIN1zeGHTEpWk09pd3fs8k8gxGbuygQjbtnzvDfa0Bh3S5DF1USHNLisNyO7C5clUsTgYjeRgucQg6ZGceQ5TeQerk2rJm'
    b'WiGtCf9q1LvfENvBJHyGz5sJ8cZRlPCXBYJqGS3F747FUQYmg+C9lTOQnzGHags2TGjCREbJ4h3G0XyWl6IFooG0aQAgMYMX2BaP'
    b'JWAEymEJU/nvQyVUQ5YjDsRxiRzXaABh2CznKgNCFABQ61XLPGwVmDFsrUTDiTjTKUBfjjnufU090dBxgvzUChOhRiM7whAnSw0l'
    b'ZEWUYsuUsyQ6FAKT71/MSclOGWQDvdBMeDU0CC8qmHQ2vUjzKlHgRXG0cEPxMerc1fMpQYQcnBno+TQZB6M8iFRQlb0V+P12PYea'
    b'ReUDJpKiuiJDwB1R91AKg5JjVTnFEx/6E3TlQ8SncslUa4v7fZEeicLjJdYFQbPVult2REdxxOaDvezbFlkcNjZSVanFVnS4xFms'
    b'x5Q43VeSwzx2NPVKhXWHWSI7UBo3kjKfjiDOS8bcr1TEJTF5AGqot323gagYr65jEbA5ja7XgE0Xytd6N09XOo5WtySv3GdIamuk'
    b'Fbe7n3CGmUEnwWSON+r9K8kTTnirF5E3V8nlH2jkQCIG0gVm4PP6mlnpWvQaoyCmIEyVU2qIGrJT7MqthbVz7FyKs0IWHrfKMxB4'
    b'XDuaf7M4nK/EYkrtEQRLXjQVOrltloq5WWqrVAIq0bSiakqrulekH0JzFcw0a27wfpimqu/ZzefIkK+XpFix4FxAsr+3eUBTFH/V'
    b'SKfd2SxdooZcsiQF37ND7Ar/sSkX7nJFLD8CUliZL37PwMWqXC0d6FfIz7d0ffH5inPwwnNULwisF/vE/Sl1xZsXo+Ja09zddf1b'
    b'v1xRpbxKS34J6/wdKB2DVZitdMmQs8T3874/YNWLGT90waN0t0OZYMNNHLnCIjp4UXx08mZxEwP97406jf8/UEsDBBQAAAAIAAAA'
    b'IVxJPAIOJhYAAIRQAAAKAAAAc3R5bGVzLmNzc608247rOHLvC+w/KMdooD2RfHSXbGMGm90AwSKYRZB9STA4D5REtbUtS44k92Ua'
    b'/vdUkZREUrTbZ2Yxl7Ypqlgs1r2K3nVtO1gff/yDZeVt3XZOnx/oke6sgnTPexx2nBM50W5nrdzITT1vGmxojYOZ53mFGOxI1dMC'
    b'RmGM+FsxWlcNAFz5YeCFoRg7ngc+MfGjIBaDVfMMQ7Qso7IUQ/05G2p8mwRZkI8Ti+oIQynZkmzEJ38nDYzFMY1LIsZeqramA4xm'
    b'MHMCWVYdAizLLExHxJ86ShevH9um3Vlf/vrnn63/qumb9TN8/2JbX/5C+pwUFRkH/tI2fVuT3rbwjf5EcjqCPQ8D7fqdldfkeHr0'
    b'/dObHW78l1c7iU9vazarbBtAMYxcy4Oxr94msv7awFv2l7+1Q2v9nTS99Z///cX+8jOpn86N9R/tcKhy+P5vp1NNrb//uxix/kYB'
    b'mR6mOz3tKr5bdqY764V0j4y8fMmM5M9PXXtuivERO+IZH6d/b4YD7StAvWkb3M7lj3/4wfrI2jenr36tmqdd1nYF7RwYgUdZW7xb'
    b'H0fSPVXNzt1bx6pxXqtiOOz81D297eUlO6RdDSSHv7QZHmldV6eeWmSwPPfBcu3uKSOPUWiHob317I0Xru2hg32dSAfzgVQPa8DK'
    b'6eiJksGWN4CYAMnbxu5pTfPBrprTGdib0bhqDkCXYTGHWB9De84PDsmHqm12R9JUp3NN8Mvecl5p9lwNzkBOzqF6OtTw3+BwukpY'
    b'TVCtD/5MrLa38nPXw/dTW+GpTvN2RdWTrKaFQGP6DgD4G007OKSu21da7Ftgqmp4323CFCAQfZGBvg1OQfO2Y1jv8Mxg3q5s83MP'
    b'YtBXANn6aM8Dk0VgQws4tirE6aPsrP+lOp7abiDNsBfznLYse5Cf4IRH/MuhKgrafLM+ANNTTd7ZKvNbMOXg2QffPgT2yS6rp3NH'
    b'Z5aQnlofr8A6TtZR8rx7pvSEu0Rsd5wSFRJR4pdVmAdxku75ll8P1YB72/Tw90BJgUwpOBHoetx50+ZWvutvQbnIvIesldiea3up'
    b'vdnG6xFS1TQgcpuyI0fAmrMuMPGjB9oJhDYndf7oucCejuVbPwi6CfFer9d7vk8QMUZgch5aBTIQAp4eKDLPLg5BIkYilqBZ9gS4'
    b'Cl4e6LHf5RT5ZP+Pcz9U5TtwGnwF7mVqxcno8Aqaav9ETjs/ZueyQWrC8s/zwXAsnGug8WUPeGDPaOkwyHCYrx057UFfwhQ2hkLu'
    b'bNwoosc9VwrVr3THNZmXAFFAVUWgynzgj7WCSHV8GmkY4F7FvtnnNvsHnDEo4WGHWyNVsy+rGtbcgUJ4B8Va00dvbWUdvtLQvn90'
    b'11bVvNBueNxsQ3Whfuja5onLNwgqp27kXuYZmfowcV3BRxLnI8gjINKQl5mGEvGALcsdLEWH/MCIx2mQMhIkSIFUUGCEQoxwbp6v'
    b'GD61wDMowh1FDfRC2YKp+bBOpCjwlFwLKSvvi5vNtXRuHk6RSREl7p4pML4ee9vaeHGvbGR3aF9QMKaBX0hXEQdUFGq9H0/kiX4b'
    b'tdFsZVQQO1IOKALjVr98mbdJMpBV8AX2Qnodb+YXZNGqAQ00ipUri7J0gHwfZdsdd4yB/gd4Rt7b9Jjtz6KkpwqGhj1NSC9Ae+s9'
    b's4IHUrSvQHoHtSmKk7UKvSyjYVggcADsgBXpqb2p4RidAt0sTUCzus2f91xQ4nnf+FHoNLSR534XuQ/Xtq7g4lpbhoefpXm53SIe'
    b'QqNJ6ieNXw6XzUtFXx3UnxUK0FVupU1xhypCz2XiRuHrgFaw/U0A4hGgeABuXsQU1sEbzYIztKfdxJeSeglgph2wl6MQHSVGLoG/'
    b't/ESg56KRzU16gGfGR1fKAAJuu8xyU1RcrdL6IEBeBhp0KMtgx7I0FEparBCEywjoptjW1DwMrJeOw2m6iXyBhN3SKaOcwSuvdZY'
    b'hzGTZEzd1KXeVl1w9FwWYCUHRwMbqmDliZ/ooUDTQ6Cvp71FKEo4QWLXwONmTkeXC+2pAxNBix+H7oyKSCDJUVgFbhhHqbJ9L4J4'
    b'wxM4roptCXEBQkfe7tpaJ75BceO4g+p3x3QwHg+e++joWNyPV2DWJKO1vemB+WrqcC+n7abxHPQRE0U+8DkKuOZWUIlrD1emsH/L'
    b'GIz8G7tLFA0coDCWzEaZ53tUV1MSm7oWSD0SwzcRQ3imrxVELo12bKpl5tRSFBjzI+S9H8mb+Iwu2l71uPe6cbrGt2Lvrixplqqd'
    b'mBFdSnRgVA7tCY2PDX9wsdPSSqqM6XlbP1EoJW9dGAnUoNOEn0a5Fdq0puUwuZ7/d67AcIpIZ3PqKpj07mQDfiFPqPSntyXKRkvT'
    b'I51pLCzdJ/pH3pWLu5rELaAeLW8qA8/VkR89EAXrcZC7jg4nsPpI1xd8XFcRUZT4abTgEURCopkaj5CYphCTCQggCZkf7lWwfMpF'
    b'hjGtL0HKszIuMaJbMR1AXyqIsHKq2EeJ4Py7iegLED/15yOubH2Mh+fhi7pq4D7ErQPx3f0iggUOPAL3D8536Kv0cw+Vx5mbHsJY'
    b'1JIsErQ3LITv7Q1o+OHg5KQrkJ3b4gzrZ1372nP3FHxziADhqUJhJA7p5lyD57kFfbJXYAMjP7DcB/hIgEmJlboP6++xq1sDsuq5'
    b'pQufiEVNmP0JXBEwiBe59v/umMHgiIUCLRmupnqu2GTVcYn20la437Y50Q4dYQLs5RQUQjfp6J+6qtjj/xxAGEYgVIE1z8emxzAa'
    b'FPQjhNxlt7bmb5s4ggEpoEL/kJPHR69MJkA/kG6QURo3asAJnbKFqtV1uOrxRbL5ToW/QYaueuN5TlkHu/OxD4SlVSTTM2uBmpx6'
    b'uuspGBcyTIZyNBqAg4WalUEAMXpvz8OurN5ooUMfDnednmJ+wKNaRotLwLBg1w9OfqhqYD6WQ2I036EhEWEJP5kIE5e+92CnItZf'
    b'9bQBneBwIlkaYGQ6eLdBeUXgj8F6yge4D/g6pqSAPc2vq3jJeGDW1A6iB9tDXll/CukGIlOKxvCC9TFGoL4s5TmtgROWEXqF2V82'
    b'xD/RPWr6soaQjOfM9hKH3La2Rud+5aeBH0a6YU38aDKsEY3KkDEBnj7zoYXuwpT0Wt3DbpdREBr6SUTOQm+QCKQUiIUrdiHyrV37'
    b'hK63Yu51bbvlytbP/TCM7VWQBGEUr/e/gkgW9A1ifRWvOzx6Em+jIh63Xbp0y933m0DuS0B0XHZQKLnKE/uVEljhfYE5LzssQnP0'
    b'nlZZRtySxrF2IkbfJI22SRYwXUSBu3Oh4AwqaX+/GvZQudqbRNPFwaiK0WsX6thnYXKMYTILwgV2zM00m0hh7vgUBQpLk0WT1UPH'
    b'lhYOnNK5HuyREufuheqqdjVNRoeudia/Zio23NL1S8MW3oD5k1VU5hQgt0IZeFgI7Q5DHEsh4eQFYJLo1p7Y+pq2+szzm2g+cq2a'
    b'WrmxWjGYLYvRdFwHspQua/fl1huFdHaS0WHyp/qerghrX1Cm4W9zPlKQgx1o63MNiga+9zdW+qUgAxE85nAR+vFL6X2ZEpYrEtG8'
    b'JMiSXZvfkQ37PgbQ4aJjIk5HZDuDedII2nmm7/aKiYLz7ogMAU6o6RNtQGTaVyXn5Jn9ahNYo96/kZJkkcfkGKHLgmbF1YORgvQH'
    b'ClYqLbYZKVgkImM/k5PDVimQiOwAe0PkKu9RZhDxi01Yin+pzcf4gJl6a/rfnsNwRikd5aebVPwn7pa30ClgiO/h081Il6HKn3vr'
    b'g6EKGO48tRrEMkxF1XEffsfx/YTltJztcjWYDvGJjLc7TyIdJQIfvtrO30vYLV0eAUIUQjDV64UvB9uLXGYo1ERR6KOhXwkjJrS8'
    b'yhSSgzRSFT9PfpQoYS7AnAh6a2UFJpTVqV9YZs2hZYklVRhyMGuPx4ulomc6bxm3Z33w0d0qCEM/8vb865hLGr8ig5OuA2R9K9AF'
    b'a4bB+V+DsfGXUEIrlMw/2wdXVUx9/VgM3+yrD/MGK7COgygIJZa41KfbWxC7Un+nLDKSJLfeOdYn/aU8JAFzt1ZMH8mb58IyzV2r'
    b'VPAhnBQD+NY/WlAojD3m43hThGJiQkUubkuAZPe4Wl2NkIUaUiFLlkdE1xIAx5sV86x37dX8/R4jgRoGNWZqAqbkCuIxgvvM0skI'
    b'qInocQXQ8xDiLGuFt6qgY8ZLvP+9dmL7qZnQGw5mRmHn1DblmUVxIqA2BMvBvAYruDkhW0MEh1N1/l+R2Ov7aKkvi5pEragueeQT'
    b'0+DfG4kvF2cdNIiCUBwPqjPtanYqVdHDOUawBZfp9jzk7RHjKRHU+A+mOHMbJBhn3qr0YKI682OlZLM10urOjRdKFR8TjqyAIoev'
    b'Y7xH0zLkCsgEhRk4pQ/DYWkjVp75/ODMYCGkf1RI+ONw+mZrI823tZrX9Tw/8nMtJ4zBb0TvXaZcLFMulvFT34Wj0DLaJIzC5Hfu'
    b'ZjwSAXMb05iS34m6BrMsCzdj0Vh7omin0Q6JNI6iq72vjjfpftGLgdlAiRLM9puOWC7luHOFRxNZvX0KQNKOqXD2ZPo6NkSBw0eP'
    b'RszHQN5UyVrJEx3sgWuf5FajLaY+I5YaZhUt4Qht3ZfDtA9MKlu+sQSzCkiYxYHqfOXofGkCrWfihfY3oQeWAKAVXXtSGc/13cQL'
    b's+LarjDiQTL8ExLa7hzSjg1eQliFI4jpX9DretgA77qjxUAgLIOlnbuWGYiWUH9SEgKfZ1ciTFACJCW74o+5FTwstqF7g3pWcXMN'
    b'm8XYfXLQmebzr+RB5ljaBEaOxUdnm/sUpHl/PdCOecxiutOda2rMGciTYAgOdTjzggjDoSTHqn7fGTR64WG3L6+20aLiRQueDv/t'
    b'tQUfZcj2tw/ruTllUUzANb+/tKTVc2JRsGBtJMyb1kv8tztrxkK+1lMwsi2voPtjXeze9gFz/Lgsp+Dq0RXYojdWAr6sRm/l2nDI'
    b'Hd3vKaEtPAvXS30mhD28SGXq3WAB3gb86NsKL/Cj95nr6F47f76MqB4vSjzyQ0zdjA6YUEPxQjHN21/2ospUkLTQSH6+lhQWCJ2l'
    b'JnZNpdU7xIJlPZAcSI1EbWgIJmOwyqMioL6GjmigZstglmDnf/W+MoUj/vim2D2Ss59aOwbJEXVjr4e8MGgAbWXvqz+pjbjclqWo'
    b'd4TLescir2gG3h8JVnRMCm1THU9nllJknbVyh0Wk2c8x3a+miIRKpCBAg1Q06jHMfWclBqaXFkZr7JcR+pBpJYzDR1hLwpkc+Tyg'
    b'kW73t8t6tKK/9vf26M9N+kFie9hL7Uf2xovUNv3Ef1hPzfkNrdf6rjQXkVT1t6sbxTsba83RDbcBbPM3YO2FiZ26duz/BqStsaGQ'
    b'BSqinzBl3YohEDJEQn71Nr5/3yUO6brGlc5rhQoKadaTnRi9hE1nzGDf4WVJmd6E6Z37WjXG9VTXXnNBduDTWlh11yuSs9m1TsLS'
    b'nCswwaDNhneM3QaqpLqDK3Gc1rkQ6bAnnap0pK2EzWMzecv6pzlJz1yxFeC3jHKGBnfZyNEU/olEg8HsWGguLlYPVnzCkcAGpkQo'
    b'0+VKNOCyRoI+79q6zsgsHW4UxMTifWXxvB7Pey46TJc+Em931yrXIlqZs+8zYFhXg/u5H3IzDCCMYqOXIi0fhQsbNqPBfCDwHORl'
    b'GCLc57kRJDpTBXiGJrxB7lNhJnykPFrn+Pe5Oy7FEv5irSt9amEcJ8VisrlkLvtUgR8Fvq4509TdJnp9mvew+0HoRUEgLXWohtEL'
    b'PlZ9P35uzsfsnhhPanjwXeM9BmWpuTaXlF4ZXqSVp0d5CltMLxoii9KaOSLChmNjg8SEwpj/lHdtzIkaO/eNiVKB29xj8Fv7+1kT'
    b'QZiQOM8id8ZaRfF2g6vkJ2QZaCNPXkPcHFMbK83q4krQEittv4YGze+6p5RITktyX/vpon1VEbrCi3zvDvNm6pY2bSabuTIGD3p0'
    b'SrdCnjQeM0AwivCY8NxSF/xcJefneUWg5/wSN8q28eVe8JlqqYUDy4oxU7j3e6+EpMu8zVjr1ePVa032s+kAn/0yNgAvmRHbHPSm'
    b'ZjnxN6fl+emmItmLeHx/HyOrcdpB+rDWK89zI2PK7r6gQxiMPS9stdMBvUFDC5mkJL0o1XgWuIDQ2CC+oR+5UW7geK3/TFvf4Oss'
    b'1pcSkH7oTs1QywrtwtvRFiurp5yceDLo6q2vlLXVY1uRO8ejQRgGYaFQonRLj+bFdrbDoo9SJYF23p7Ed7wbZPIPWDpZMlRj/K9O'
    b'Vq/5sHzM5K6KaAB5DO9uR0oYKnRixFWifDLLJJu04vewY4JNs3L2K8RqPLqJ08g05VZv9kRR39TjcTOJES7oeyOyNubetUg9I8UT'
    b'mAUQTFt8PhE0/3IfVWKyA9fvKwUqS+iFujhxlxUsFRV1N6aANIqCIkhUbZ16uUcvyi6uBfAjGD8JkyjRam5+HLDWAyU2kuMAeFi2'
    b'7fBPyrrrOY6iOi5ObjoNltbGuoSCxnRJfQWbz2iiGtTUvYzzrtZMrtdlLpu6JQUjw1nii9gVgfCfjhCxk0eweiXtemBK8JVZe5i4'
    b'He/wJ3hRYs1//ALtB2UxP967fxwvu8NT0lRHvjw+BT/S2ngpv0SKyYsLvv2nZ/rOmpd6a5z0UXbtEQK38eJ+LF1SZZ9QmP/3kfVT'
    b'W2gUxpmeNJF5Yxf24wtiS/NVpy3uVmC/47/iMf/ghGhchn1JV9CnCwLzbWc25MlDRA+5ORhT7//IKVcQTMIbCIr3VASXKWpzCCka'
    b'K2Sr5Sp9kN60/flyvOoAjHrvYry17ks+vbhmD7Amqn0uQKH+Dpm5dCs6JHhpS20Hl85B7YJXmwE4bPUKryKOPMK5SNcapzDaVEsD'
    b'YDcvlbmXxU1BsUvpvl+sgzKUDFw9bl9ckpSvfimH5t9kRaOJBJt3MfdOT5ozEpVBubf5c+snOFe5+6Pd5bmSf1g07eCGrpe+rudR'
    b'LqJ6JV8/uZgzzqC98j03lY73nZd00GuQXD8Rkon9S1UL7aC0kpqcyp5IH17VHJF7S3OMjID3yOdl2TVhTSQMtm9aXYSprkFQNTsn'
    b'tM3FcGFazm3I6fWxGLZwQmXpGKt1amepuO59MUvRqCpc9UL4orStLaVJlfxmurxtbUT7yq28+8ql3qQPVSEZK5C3RQlAO6O65mdl'
    b'EunbQRsrdWxSX7v24KXyvYeZcsr9Lq0dzefXgi/a1SFbuSVkIqFBzicrZKwxiHiDL2au0Oq3g018MJdTJ4s9Vwo0RBcpfRNfScl1'
    b'7RcQIlX2Mfd+XTPobHlNmgLu7o9yOmexp+BfykDP5AjDJStrSeJ5cpDOTz9NAZouBnHs1LTZhJ8xCyZ30CXL8ER2I9RcxVVjx333'
    b'OTwV6QY5uOcnpCcD9BlzIXdy05TwdGHEb0TL7jSBS/OiZn7hvzrGYxdNG04KJBGevclcBJInfEWPe2b9Lc2QNOr4czOR+pIcfn6q'
    b'yl2jCtcwkgTzqv/C2Woy6zccHe0qslyqUAh3JSriXwUZf7B/mETgh+mGzxwKqT/9Jf/WjvaE16XANz6QlwrCO0xMKL8ZBv/+P1BL'
    b'AQIUABQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAAAAAAAAAAAACAAQAAAAAubm9qZWt5bGxQSwECFAAUAAAACAAAACFc64KG7iQj'
    b'AABHYwAAEQAAAAAAAAAAAAAAgAEpAAAAYW5hbHlzaXMtY2FzZXMuanNQSwECFAAUAAAACAAAACFcC2n66dAZAABnQgAAEwAAAAAA'
    b'AAAAAAAAgAF8IwAAYW5hbHlzaXMtZXhwbGFpbi5qc1BLAQIUABQAAAAIAAAAIVwQT/x1EwYAALQSAAAMAAAAAAAAAAAAAACAAX09'
    b'AABhbmFseXNpcy5jc3NQSwECFAAUAAAACAAAACFcrG4o2pcKAADGGgAACwAAAAAAAAAAAAAAgAG6QwAAYW5hbHlzaXMuanNQSwEC'
    b'FAAUAAAACAAAACFcGbmx9TggAADcagAABgAAAAAAAAAAAAAAgAF6TgAAYXBwLmpzUEsBAhQAFAAAAAgAAAAhXL22AHiZZAAA+GQA'
    b'ABQAAAAAAAAAAAAAAIAB1m4AAGFzc2V0cy9zZW91bHRlY2gucG5nUEsBAhQAFAAAAAgAAAAhXDjzn9mUCQAA8BwAAAgAAAAAAAAA'
    b'AAAAAIABodMAAGZsb3cuY3NzUEsBAhQAFAAAAAgAAAAhXG9Tke9pDgAARyIAAAcAAAAAAAAAAAAAAIABW90AAGZsb3cuanNQSwEC'
    b'FAAUAAAACAAAACFc06KrOgkMAABvJwAACgAAAAAAAAAAAAAAgAHp6wAAaW5kZXguaHRtbFBLAQIUABQAAAAIAAAAIVxfh1+0mQQA'
    b'AFYKAAAMAAAAAAAAAAAAAACAARr4AABpbmZlcmVuY2UuanNQSwECFAAUAAAACAAAACFcNk42IPsLAAChKQAACAAAAAAAAAAAAAAA'
    b'gAHd/AAAbGluZS5jc3NQSwECFAAUAAAACAAAACFcPqPStfoDAABuCQAADAAAAAAAAAAAAAAAgAH+CAEAcGFpci1tYXAuY3NzUEsB'
    b'AhQAFAAAAAgAAAAhXPEq690mBQAAJA4AAAsAAAAAAAAAAAAAAIABIg0BAHBhaXItbWFwLmpzUEsBAhQAFAAAAAgAAAAhXFh9KwtX'
    b'CwAAbiwAABAAAAAAAAAAAAAAAIABcRIBAHByZXNlbnRhdGlvbi5jc3NQSwECFAAUAAAACAAAACFcWjw2QiQMAACFIQAADwAAAAAA'
    b'AAAAAAAAgAH2HQEAcHJlc2VudGF0aW9uLmpzUEsBAhQAFAAAAAgAAAAhXADiUZzbIAAAAFcAAA0AAAAAAAAAAAAAAIABRyoBAHBy'
    b'b2R1Y3Rpb24uanNQSwECFAAUAAAACAAAACFcSTwCDiYWAACEUAAACgAAAAAAAAAAAAAAgAFNSwEAc3R5bGVzLmNzc1BLBQYAAAAA'
    b'EgASABQEAACbYQEAAAA='
)

if __name__ == "__main__":
    main()
