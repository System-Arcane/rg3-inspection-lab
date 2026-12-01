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
    for split, cohort in cohorts.items():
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
    from sklearn.metrics import average_precision_score, precision_recall_curve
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


    def fit_scores(images, y, fit, evaluation, model_name, seed, region_effects=None, defect_regions=None):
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
        model.train()
        for _ in range(EPOCHS):
            for indexes in epoch_rows(positive, negative, sampler).split(BATCH):
                inputs = augment(fit_values[indexes], transforms)
                if model_name == "cnn":
                    inputs = inputs.contiguous(memory_format=torch.channels_last)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(inputs).flatten(), labels[indexes])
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
                if model_name == "cnn":
                    inputs = inputs.contiguous(memory_format=torch.channels_last)
                original = model(inputs).flatten().sigmoid()
                scores.append(original.numpy())
                if changes is not None:
                    height, width = inputs.shape[-2:]
                    defective = y[indexes].bool()
                    defect_keys = indexes[defective].tolist() if defect_regions is not None else []
                    for row, col in np.ndindex(changes.shape):
                        masked = inputs.clone()
                        masked[:, :, row*height//3:(row+1)*height//3, col*width//4:(col+1)*width//4] = 0
                        masked_scores = model(masked).flatten().sigmoid()
                        distance = (masked_scores - original).abs()
                        changes[row, col] += distance.sum().item()
                        if defect_keys:
                            for key, score in zip(defect_keys, masked_scores[defective].tolist()):
                                defect_regions.setdefault(key, []).append(score)
        if region_effects is not None:
            region_effects.extend((changes / len(evaluation)).tolist())
        return np.concatenate(scores)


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
        payload = {"runs": runs, "products": products,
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
    b'UEsDBBQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAALm5vamVreWxsAwBQSwMEFAAAAAgAAAAhXAvFfGB7HwAAYlgAABEAAABhbmFs'
    b'eXNpcy1jYXNlcy5qc608/W8bx5W/F+j/sNlDwt1yRYlJ+8PJIoUkjQujdRLYvQMOBBGsyKXEhF/dXVn2qTrICRMoltzYjhXTiaTK'
    b'rVzbOfWiWLItX507IH9Kf9Qu/4d7783HziyXjq8tkFjL2Zk3b2be93uzlmUbpbKx/OMfGYa5GHhGEPrNWmie+vGPsKnW7QSh0V0M'
    b'a922FxglY6nZqXeXCud+8drpFvzlb37lznmt4FQyou25waJPIyrYahjLH3iXps3TzVar2Zl/79fNtmc6RgvHTZvx4wfxvb4Rr2+d'
    b'HPShebHTDKH1aM1ccdTRZ92L753pvO/Vwma38967AB8nUeA82oo2Vo34w/348ZYRb25Gu3clOOPsu665guCqCqKdxfac5wOaHW/J'
    b'ONMJW4W3qeV012+7oWV+0J345TmAsdx2Lzbbi+3Tvkuz/7w53wyD6ddWbAWYF9TcngfAQu9iiNt6HjazM2/hT7vge72WW/Osycor'
    b'M2UzV52cd4zaAnazls1XzGnzFbfdO2U65gw+t0J8LOPjPD7mzBw8/maxS+05bP+n1/75lLlSqS1UbZufV2OxQ+jBAdSbbse64LYW'
    b'vcBm52sYzYZhvcTaCi2vMx8u2IbvhYt+Bzai1TrFevEOQdcPLct15ohC3Ik5m7/nR9ysw0rPuuFCodHqdn1Lgzv5qujN4WtvX37V'
    b'mOUtFYBTNaYNK/k5UazmlZf25KsEakVb4G8W3U7YDC+xcY6gOLlUPi07zUIzON0EKvBYbxtmZwdfaLBzZs15DqSAFAM4mfHxnXh3'
    b'8+TghhHf+iTe3jAzEJn3m3VrwXPrnh84ht9dCjg9plHJzYTuXMszXL/pTlCPkpnL00M+Z5ZnQgQCf/xyLs/hFdpuz1oolWHoghHU'
    b'uj2vZNa6LRN75HMzk+FCOWcX3u82O1YuZ+fZdIaBb/wyvmYQ57r1SzAEcSOINa/VCgiqX1Ygw3uETG8rU1UxgQQLJ4+vCkGrCWRc'
    b'tAkW7RzBqkNX+kUD6xpmDKN0C+EFf3FbyrmMvYWZ6p4FvM+31DHgyFtw2kCCodcJg9E9Dph0MGotNwhKJmx1zQ28iZ7rh6ZRd0Pl'
    b'N24/wIbNZy+gL02oH8vCa7AumhZxpl9idmzg8yXo62zYrXutd/1uo9nyLH+x4xgdt50QKRcbndC/pMnW915/+/Vf/dv5M+cLMCao'
    b'VODfQrPdWwxBVP32t4bZbLvzKPewPei1miF7pNmqbI/N35p2VWPY5bDnGA38H9AIOyswI81cqHUXYTE6uy5LZB3WC4Zow+Fvcdp4'
    b'9Sdhb9LCf/MN+K9jr2RuQ+h73jngrW7HajvGEnDuabfZSm0DTolIQY/A64D00bfk/Ftvn3/nnC6CcL3Qi3Vny9d3y0l26Ic3qAcS'
    b'OoGGv/xuDXRM1wdBhCOp7ZfepapDK0JcqRmEiBeEwDIauJbnXiANiKrlLLCKlIiIXz3AYW+5tQXLatadZqKGEwhANS2vrmtdaLJo'
    b'Vkfi2a0v1sKggqLylADQ8kC3QTcYPOUYQO1wiPA8UQRO8hr42HBbgSf7Ly0AhRoWLquC46pcUhtlo2gneBkJKOx1ShENhHHlfae2'
    b'GDqXvMDpdKuoCSVApS/HgOkOH6ivbllsrZX3qxO4yQWQxB34YU/SL9CrLQ9/GjMlAyZQYPFFEshZAyYGud3pyg4r4oFUHzuSwoIb'
    b'WDjOtvkhFQIvpBZnma3PQXjOfLdbD6annDm3Pl2pOg2g2Wk8PMCpXmlWV5LtZqufh7X0CBkCOs+BJt0QCQQQ+ovhAkCw2ZACTFDo'
    b'LQYLQAlJZ6Blj78nRPJ5/mpFV8Q1t1NvggBj1lahUODTMxVq2dUC7C3wgjWPJDZPk/HDfeUV+I3LMkqlEteVVsKe8Fr+QrkzzxCx'
    b'5fxy5pSxsKztugSB8NyCoCCYcco2XoI/1pzeKI0SvTOc70QRjrcot4h3m1PWNOGqCwSkkxXMAjxawMQc+wuw+NMEf2NnbzHsaAM2'
    b'N1lvwuuCrho4F/4VKM/g6jiC5snDAzAkog8H0f5RdOWmcXJwO95eNaLH/ZPjg+juM+Pk24P4Kdisu1vDG2vxdt+Ivr4fXb8mO37+'
    b'7cnxp/HWs+jOlhHtP46vPIrW16L1vYIx3NzicMDiXYtvXYv7AOf28cnRarx9ZECf6O6xAvjk0X502B9uDmjEF0fR7qMEmqktm3Gz'
    b'ZGNldSABG54La/MSgckbAuBTDYrvLhnEtT/ReDmv8rk2gKyvkpiAGWNIAGZgwhmSX4DGmWHmmcFtqT1TvNGFEyMVVDJSnZmNljdh'
    b'174DULo9CDjbeQSXt2jVXLxA5+0j2Do2PyBycvjM1Gf0Sc0JVkTRfx7EAAFBukSTqVkvlRXF9q9nzp95521NjhcYFDuloAAAwLX4'
    b'FILGcWuKgBxfH38LFIqLI0xNeIoer0W//xQWKlFhw/PmycGWqRBzwv6CeKN7a/G91ejep0BcAEDuKe7dnYOTb48EXQJ5r60Bya5C'
    b'd06IZh6mgtmRxIHwHveHX6wpxIsUKvsDle8BQcaD+0CX14lcVwXCTAIirvFgdZReEXGV+bhw4StQMI4ewIQKM8LkkkX6zwBjxDQ6'
    b'PAKMgDCunBzuClzYGocb16L1+8PNB2IFYoGf9XnHDIxvr9JC+WbRkm/Hm4PRZYwTF+NPIN4+5huIiGuoopi4pW325k7c3+VonDzd'
    b'wDUyTKKrg+dir5xidPMAgfPD3ARwawPyjtSppJ+kWYG+Nw9/KFZALkjaeK+Y8VY//vo78G9xSV8eRVcP4Dne7Ec7A2yvVhR3EyFM'
    b'/tSuIhXu9QFFGH77GXQzosvbOIz/ACEaPYTtO8a2AZ7085phaLWCoF/+aTVzEbD3F7qtRXxOLNp6E2xM99KZesqkRRO2jTa8xsZg'
    b'+0G7z2xAppoTE9CXxgGqS1/YGqqCbhfCHthlUzbrUfca4IOco809X0NTdLagGoPIGzhEMeNAyhmWQMboNhAlzcpj75gFQbiOTkJy'
    b'qtECYWmPmIGt7hIYxMLEa4O1DbKQxyKUzsS1rGsZJwkXAO5CtwXbiC5Ws7M4amFyMZnI8xeTpHlFXcjTQnNLxUew35tvv42ih+ve'
    b'4WZ/2Ceix8DSPdCgh4fwHxdw0dN+fOUJKeGv7wMPoYqND/6H/iBn7KgcaOY5bki0BEyKSZU5eKwEFuZdfKfBt8i2kdv7yO3Rn/bj'
    b'nWsoi0BKkJIn4S50vyYEDm5GqxsZzKkZx6mFA8j4q49wTcOb38Ufgx0xUFY3ui239qPf7xvIvE8HAgnYAkXy0CuUtSh8jtdA5O5H'
    b'289IaJKlYgyvPI3vbSL44Wf78cEDKVl21sheerQPI+Odj1NrWElIHLlJxLRSfhRzcIFkXvd995JVfNVGvmtZU8nhZ3PED9B94sH1'
    b'hANHqPQyyBkxAD4GI94Y8Rva7kXJK+5F5BXWX3cc4JWtnxQc/Cefo9kolTt2AkmR7MVs8kjSnNuV5nS6Pd67DuNhODMIkGH4QePe'
    b'3/qzpZMoQ1CSKOIGQ2ydQDlZjqVEg6+C/mfUk1Aa2gPfPDs5uDbcPGIwQb/tXIsfHpEaWr+PypqY8hnq0ix+S1FJmsoZA6KtvX7/'
    b'5LAPShYGGfHjzfiTDZw0oUlEafuqZrQcPkPeY8SO2AGRAnYnj/4Mb0Fxw4/rZLhf3gbowA4AgIyN4fZ+9M0xgI/vbIjdunI37n9L'
    b'mzCKfWZEKUPzOEYzeAPFhK6BQt9tdt5w9SBCEl7qXvD8C01viZzACdQS8E+jo/o2pL9EPMXWXTv2jodh0EKvdTqmanaNqMpEU6ad'
    b'OBM37ptjNErO/upd2k95QMPfPYsPaauZQOLUwk8M3BmUJGgz7F3HZqSPg4P4q8vixDh/xF9diw6PgczFroBE3bnL6JMmlGKKm4SJ'
    b'cB9u78b3NPHHiIPRdrz9aLizJh2qvfir3RchyMwtrIfJDmpxM36+minBIk/CylDB+A3dl2t7tQW30wza6FnRKLH/4NZEO1vR1T2Q'
    b'vNEuYLs3vHJMVifZn0ZxagokApmXV5+RGbrhGOfPvvPrt4it721En+8KVke2Gt1ktCK5tvxwEN++qWyIQAK8FDh10hBkhhuv/hRH'
    b'gTgAuQ/mNnEhnOmXcCibG/qBMjdBny7LSVA4gnaMRT/pd7Mzf7oZzhb8bu31xZqDlg86+sxxFD2TxnPUTeGSdJqBgJJ9lpGA4EDo'
    b'NXWcUKYrGwU14MYJQZ4eiOXh5m1Y2/dPTh5dA7Fy8nA1/tO28fq/vMmFjMW3ohB2TzcvenXrVZTlf/3kBuxRMo/21qZ9/8seMRhB'
    b'R96L7pBTRpLuMhwBem4vILDS4jZB3eLUin40922QU68MgGPIFGCnCXOCP4EuiThl7jetCgoQLkcyM/PHP9mgNwJ1IE2cZ/jRavTh'
    b'lqArRk7c+xFUO9DZmYTH7g8s1h7jHrTRBT1LoWiLRUbOLXaccR4CxaZLsp+I5nNxq7zgLXpYitKupeV6OK25jKbjN6YzmNp02q3e'
    b'NDKa6YCknkZNaK6MCSaWKoIGwR4ZicNTYkJ4L36p7DPMQfTQX+aZiFWAQcLVh5MNkxvuz4dps7FViqFA11J5JLtiKapq1hx+fJWt'
    b'2zCnFe0Ctg3buEqSErBtJYJZKs8VGsUJF/7Rpe0cUG9JCwJCF8dY6vp6uxIX5UHJIvbkOVqFWnrdZie0eGqLpyZTtmvYpAyAApJv'
    b'UBvWD0Bhd9jAlE3ptlqvt1wfxT2CKHig6S/hoJdQweP5wEPYSQ9bWsBMlBicuEazGJRASSMEOWPN00URwdm5C8boDR5LYJ6JAQox'
    b'3lslTbh7Of4SjPoBmYXoe4MZevVYRDnxDygRHqREofPwu+iQiYePtBAGjwvJ+OhwfZVLDyEsdvaHg368haIQVdfL4J0wzfNfKEFO'
    b'Fyl6cfgo+uy2UQSFT9r+2rUMlYRKibYO6a3NqW3UkHFo+0npzpGbxtNLhpneW8ymBeI8BNACJQTFmO+fIHla1IORTrk4axoWQ9gG'
    b'OjZHDKfcTL15oTxTD8sybTkzCb9m6vXyTBD63c48vKHJKWHJWoyZoA3HXD5dNHjaVqqE1yg7y16r2d/cTNBz1cwqEItZRmdxaxcx'
    b'z+WhgYZCtzLgUMd/ALecrhg4gXaCJZANgH1LAUkcEWAamvGGCbIXJTCK3y8PQLxzTxuIx3Rov0c78qMWvYg9aUn1lkSFx2e6S4HC'
    b'uOJQKuxUHLSHQXdOkmOFz8g6NjQ3lOYGNoesuajsYVWXHd6FZt3r1LwSy2mbLFlpOubPhFd2lexN0OoU/yIjM17fGt4aJHzB3Puj'
    b'6IpgINoXDOsdgOSfNaV4paKEiim2QER/UUOsPwLM4/U9AMp5BiNgLPiHgTD1PWtOxp8umlWHShwkhlw3Dwx1HRxv0EkUIFcKE3rl'
    b'RCqLJchIC+qw4ztgghvxwwH4kNFD8r7QD0DhIWOu8doWcC6ZqFKB49JAWX/Wp2hrIgTAedi8f/IXMCYOBvEA7JgBjkO51RfyiSv9'
    b'e3snD58lcmBmslfO6WeIdTxMs4+XyGqqHoRshpWZZRWOMzHtlLnfDM/B7vMKI4YKEa21TARLQFZAgVWSn+rU3L5VqNTJnne0B6wz'
    b'HHmXovF5r+P5AOnfheXM8RWZille0GHqHZHehZFpDG/DmSPJMkMU2V0lf7TpgCrh3IkydgZJWiGTA9LUJgELPwUMZ5w/ZUsjSzAa'
    b'xh9Vhy/EGYGHDJjGFBaDBBxvb2AmgRxLZQUU4njcj+4CzZLISvHHuXfexElRLxVJFR6sorX65TEIv+jONudJnEMQv7YPCZdMFX5G'
    b'LLJ/hLGIrb6cdW2AVC9jaYa2IWg3w6i0f5fkD+Epvn2sp3HU7ePnREnOy8o4sUu7zIGTKZZEVPP8CnCyBp0YURchBIoiRE/7FB6i'
    b'mb9/IuSlVAXDy/snDzdIIwCXPzhKvBlayvYgXt9XQo3KklIe5hGZMF8ckfj9Yk+u64icBZA913Db0DvGSATJPXJkQOJ8cZfm2suI'
    b'BzAZQym6VPkN046O0BrT4iGvs45SbqO5IRjXabm9HrC9sI+pkiBwDM/3u37KC+mxPlnFKkpgtIKFWCj9qxggfWcOCzFJbjW9gIO3'
    b's5MMyyyivYLjEICWa1CLEpmVmpKO9vPSAW7TL/HBsqwnlWJ4SSyPCj9wBECUbVj6gW0OR9IJO9NTTtiDfxr41ICnFRWkHDnPR9q4'
    b'MVVZniHtHN0PxnSwHDpSm9ErlXsVOhrK+/TAosj3wLbgP3r4o2NL70lzVvi4CVcAwKqHOYQAfkzPnrBcfHbxGV4lC3E5GuDHTMwl'
    b'zzhcvioqr4pVW9Q9rKjlweSdvc2N22Uf9GK3De7n+n3U0zt94DLTMYJLQei1gWhr4Kse9oefPMJG0E1hswHWLjhox4+Gt29yd1RW'
    b'EaMWEWmosigi9b36Ys2zrLAbui3nAuwBPeUvOFP2pFZomi6LFfFOa1na7yspXmi47WarqfOC8491tRXOAHMBmaIy1sd2xnrK1RFf'
    b'EZV+6W/2gbVkw0tiG1ixFPoottwaVi6FFkalmnZyOImXRnxzgiE7824Fd7FWSpYHBgb2tbE5Sc2IWef5rDarleIg7CzngkgyKHEZ'
    b'BewZWAmVpgo23M4HXr1EqSGsRmtbYkLHYmaU4NoqEFpqx+cunWcBHJqPTDEWsyhLVlcYvCCrEWVMI7194NBzmASMpCqYlcAI7Jla'
    b'CVajaI+Mxt18weEuGpcjvuSytmCnUXSgn4PjTxenCQxMS7/BEGQNCEgQ9ko6jMJGTrj8QSqVpCSA3Gna8UvOQnN+NHnXaGJ0hfWQ'
    b'AjSpv2LkSp3StjdrHDGCMxLd9LbE1qdPlGzYOGPaHk1/J9b0C8Eca/QrdObW01sgoPxwWgf1xwTpj9Fcdy6xpeLPj0bj6qzII1p/'
    b'Ct69mswHhMCl/g/RyLKWrDEdfhf2JYaoc6nYNIYaVDsuZYajEZzLilqLcSdPjuPDa39P0DqX1tpShFCcxBulPal+GJFjmLBcwojh'
    b'rDs9N8JRvOYgkT4VCTgRB1VczuObdGuF1sDCKWrESY5SIk/EL7r4ywwtZrPX/yt8xPcAxUNGEGn42acnT3YNiiXxnozh1QNTA0k8'
    b'upQZUMrlM6TCPzislIt3+/FD8A8E4qkwpvRJcg7TDyBwnNDHOyJSg/0wIDUOJQGxP0lg2KFC7Oz4FL8GUqrkBBDgMq7UuAmpqDUn'
    b'x7DI6VWDoFKY251DsQDbPtEo5hyBOI/YwNGx4BO+6R8bnBqjgwfxuoj5akEj8mm+eIYpWMp2pxzxnO6Ii/sxfPEouhqlcqXB4myw'
    b'KDSAGhhNb3DKYWH+TqmsMr1dtTPQiw77IuJ0uoiOMd+GF4k7Xc5cadTfyw5GDXjkKLoP8mWVT6SHqGWtnhHfoqTV6HYmWWRMMO9d'
    b'F7WFDNqHWNF3Q/HPtcHwrk/SWgsNItE9fIq5729WKSFNzehwYgwd3d0PDzD6zl1utfYwI86FZkSKZKBphGZQoEuiGQn5Rwc3T/73'
    b'Jjn6m/2kPFIPXKTKCHf+DtpBQ4URD6jQv416eOgFI4iZJATvMK4xLiwzGpTaHEQPDkYDMSMRGEa2giYYkag0Qfv50UjgQM/cdTol'
    b'zVTOJeY+OB+p3rxKuKQWKVdyKLiu7MFp4rj+t8PBJh76EVY2DG+txV8+YCdHYgjmozKos7oxI4qTKUmHOTxZypwqZqbY+6jdnLL+'
    b'eiWaB2wcYe9L0zrDmk4r34qqdknRIuYqiuQylUcMQr+UXg+hcLFUvshbYE7do5GT+rNYNhaCjPbq+ZwxCTrRL5CDOp376+pNxeCw'
    b'HXTxeR+LntHxlxuVuoUQXup5QZoxqRFPST1sFmNkptzWLhwjEjnj0NGuaBDdYbaerOFIyUSq+t1+RmV7O0quLMWplZw2MJfebGYL'
    b'IROm0w30O8dzC6NrSRahJzKQkTDcr4GDxhTfalshxDJamWhvgdxJ5UMIbMKcItOhIkXyTJXApHa4FbpzLfrjBqsiwipH1AYPjsR8'
    b'LDaovL2zoSgPoA8UFWALo8nNEKYTorl4aUR8CzuTSNn6S4KoJhPGxREbxTwIyjxRTfZdPVlc/hYfYy0nZQwG3Tykp7EBlKC76Ne8'
    b'rMt7jtFb6IZd/R55umpXt13YZY0zWGZIIRlxsVyk6thk8u4JsSn1Rh3RQM8fGLWNf1OpFFrIG4C+EucRi6PKbEqrUFk2KJtmPVm6'
    b'KMmupiCyCCiGwMIOXhcLe3RpjJ4b+LySJYGV6Ssmk7+YbxPyFxMRI/LXrArxWvEdmI5ky5SDOSH4Q3hOT60k+ClVJCPXDkckLqt4'
    b'ldd6zinX1RxKO9FdKvU13w++Q/y13F/SReq9NjYNnAj04pPNGpaEPGuYYY8KehpYSzitv2qwV2FnJLvO9hNgMhpTir9PJUIKT4ii'
    b'tSyEtIznyjop2PNSjGBapz7a8/clyalV5ng1UYkRY0SCrWw00C3kIYbVhGoUtEBxNYHOuGMdDQ4Ei+22SzeIBZx5CUftzfsxXaSE'
    b'q5U3MFW+xK8ZiG3PAkHIyJ5y55KuK5kaLAhdqsNezoiEUnaBTujF0gsEi84yLRas9xzjff0eovySxVzg+ReooiaJh4HSAUMFpBGP'
    b'c8NhiqhdOhMxqu2XO9MCKPfpHP7xhWn+DQbxWkbJlG3RXFd2J5FjFoAhIAq0eUOjJ2dg1KV27qU7d5IQuD7FOTf0Suk5JmlyAVjr'
    b'IiBP8kk1gEue+8HPWXspGTsj5uHpppLSbRb5ehoZWQMkrLvxmSuWuOKD8H5z6H7guUvupZJpIuIhEGBJJtKoDp9HiEfi5L8A9ErC'
    b'jMRMC3/E6+1YQ5q86yXvOimB024GgVc/v9D1Q/gnLCUbH3TbXkJV0l5UpDrVx0mK42kv6wLJ4wvQVUzKKbJZVWKCYtmoRZNtVUu1'
    b'rBRqdGtS/cYKZagzPpZCpoZ00+huGHPdkmzn5W1eO8lWgnnP9T28JhchzKy7YAlmVOb79yHCbosIS/XIGH7yCHpo+WLTTmZ80fmi'
    b'extJGTgrPqNi/c1+/OVNpQYB3bs/XFZrvTMuzyoaqQ5kHJTkt0pSxzpVdYTgYtc1v39i5sd1Liqdi0rahRH+eGIQWLC7gurFSmKD'
    b'0XJpWY1zcIP8TnDgYaC8YiJrrPmVkYQ/qJVKibUbkxknpB6Qgp9WWjh+JizKglYnubKYrCSNVE9Un48rKZRFy+y+/XKay0qUNXu4'
    b'lpjgyR0r7oZEd3fZhlIsnH3PoDg19RMhBOFgX3bEspgbMG5IIkJxUGYVu6YyePLqh6uOZe2puHEU1hbUGt+KmVGVeW9nuIO520QT'
    b'iOJcIdsSzV91ElDpUBsVYj8f2EvjoSWO13hojc4LopaxSrxCdX8sqDRiDFTqwyFuE0xgLBAq8Y1ldkiFhd+FpYj5Q7nh+ivtMna6'
    b'FZhYtrBir2Ydi7zUgDoF0ukrNfj1Gp50aGI6BoPemRcfZUhdfJYH9oAMbhO8UM6iqQIvttC3UqWMrDWpWpQ+OsUgQdbGd/Aeb7L1'
    b'4gp0ui+JGzjZwU29lgt9eCb5kXtAbquCQogZqhuLrm0ZuTw3VFgqalu46MaZn9M1dKXoD0RIf3f40TYVlSroDeTdyj7H/zkVSaLS'
    b'jAdAWc0juG0yBJsUk4ktebg2HBybVSchHOyihSDUks8s1MS+2mnWZuYGEaOS0+aegWNYFe5gXCBy1D4aYDsXuHPA6JD/mr3AHANq'
    b'nCbqUF4xV0B5V82KNP4av/EkCIaiD0pVahLdEfWvosrqDx9HdwdJNIuFV+9glXlmuasKz0xtqakW7zEpjF2kcOFNVSfZwNS5ZUbV'
    b'kjBSus510I939hUCS0tFskVSsg2n4NVjSn3edaJi2Ft6XGd31bSoEA8YJXYR3qB5XoxIUwbkpxDFpLwu8eE/m8szdNFIcGWIMtW5'
    b'1qRZoVBIfDUGKHDeBwBBoaMaKtLwASlHGCX2DnhkeWjuzIxOMpsTSUgrl4cuxPQGfvzk+I4tq9incznNKsyAM/qxN0bOdqYk5Ki1'
    b'8TNgsqRbaUNp+OQ4+uNTSi/Q1SOAjDSPmmtDjRqur0Z/OpAktpr0ZkawSLGx2OuoYMzlhamSz5HsQ3MQZXuWjJIk+HxppZrMaFHF'
    b'm7cZ9lm2s9IBTVRBS5J5lH14MdN/oEDUeUq2s9zZWvz0mET0f8OvGyAuxAmyy5dbWIe6QfkwVPLskjAWn8qvS6QTbZR7J6ahT+/c'
    b'SL7VkXwh4/snQgaApRk/uR9vfkcOwtffEeb4KQm6QiqSwPd+J4azUvlxvCgDsN5Ft91rAfdh2ZL4Bpv+RUE1hwKWP3YkxsJw52gy'
    b'o1kPSgrBp6sj1YvzIm8iGJ8GYMk0i0czIpkitmZ6gEn8kZAUXwNdRE+XSzTrM3Pwj14tYYyZesRy4ZALZMGwCzPCvBGvhDJTHU8p'
    b'XESncS4YXesY1zvlgzkSGWEfznIdhMV27O5EdTToI9fK5AYdMJOhQpK+GLMyMwK3gCs6Zh2NMPBkJp9pyo/NIC538E8jqfZlr4y5'
    b'csbKwgcSVhVdx2D3oB/+J/+qSjo/DYz33XUt76zKOeXqB90z/hbc7gNysXfplkZ0Z3tMnkPzhmqLPn79R8jjwGtREm5C3rVhyli5'
    b'tMI9CpLRVIsv+hBLUzLr+ydKJQAbKCvcuZmSfReH56tZBiaVl+GY5nkfWd2tG9h5xXbKq9olL2VEBUPhDkbMgU395vxCmNYxIJLW'
    b'4DBAkiqDGjioQYOWsJIHjSNVD8lBIkVkKBmbN92AlfqKMjNnJGeEoc4Vm4rI/w9QSwMEFAAAAAgAAAAhXAtp+unQGQAAZ0IAABMA'
    b'AABhbmFseXNpcy1leHBsYWluLmpzrVttcxvHkf6eXzHeVAwgWIGSnau7UARViiPfqS6yVZYrV1coFGsFLMSNQQC3u6SkKExBEqSi'
    b'RfJMWoIESaAMXiiLcugLTFIUWGGSKv+U+Bt28R+uu2dmdwYAZd/VfZGwu/PS09MvTz8zTCZTLDvNbvyIMWPes5nnu07BN07Dc6Fa'
    b'8XxmewWrZrMsW7DK8za2vQRNKleS9JzKuHatbBXs5ETu7alpI5GfuGKywiy2S+KgMOzbxqTxtjVXO22YxhT+Lvv4cxp/XsGfCSMB'
    b'P/9jvkrvE/j+x+/+/LQB3RdTucJsPnX6R/C7NF8p+E61wryyU7STvuOXbROl9O2K76UYn861/Xm3whJTns1bFy3fOuFYJ6hX1kik'
    b'qWM6YUxPzb47HT1OTdCTHA5fiBGmE6iNRU0E37pctpNl67JdRhHK83MVz2Ru9eqoHNSUWS6IQO1RBPpBIviztlWE/1yam8bJzFm1'
    b'ZCE7DV1nmVeo1kBq+GRgCxTLn51OpDK/qTqVZCKRStNsjOEHdxq/8gEvV4vXoQeKRAMmc1zaTCZTsMtlL5+iGdxpZRZojLMI6fhM'
    b'cnywB+xGYy1Q1yJ8XKBmRU0gLsnwG5IH/kdtjNPonG158649h8pPenbFq7ofzVfMkm2BHm2pVW6TN8Rbz6y51eJ8wfcWwUCvOpVi'
    b'9Wrmo39+d+bSuQ8uffjRaaUL1y20kl0zJWh+vlK0ryVL2elS5hP7ejabFV/xKaV2v+JW52sedM/l8mYunzfZ5eu/5g7BKvZVdgG0'
    b'IjpEsmecIsxSdc9Zhdlk0imaDqj8hlAnH9a1rsIAchE5p5jPcUHzp0U7p8SSb30wP3fZdjOO975TcXw7Cd1SKWFhp7UBhZMy3gMb'
    b'Zvzq+841u5h8N5XS2/ruPGx9VhGY3uScaHK+6hy9zmdq896s8HpNOqGJzKzlic8pqZ2MZ/v8nSkUF3WVLa7IFiltHkc0XNS2wZu1'
    b'XLuI2wBmLEbIw06WfVhsMmfCljoFm2xb/MzYC7Z7PUkryU7Tf5myXbniz6ZSQpIMrN6H3pZpFUDGy+blAg5wuZA7lRdtT1jKA/vd'
    b'7xh8PKl+PKl+tE5c1qSugghlq4aqJvkhZsJ+28mkNz9nakLDi7R4jOczT4rRREi5wbfF5IOZYvTFUZcCu4KBvAu2VcGAjTYt3Aj3'
    b'DR4znm+5vvdvjj+bNH5hua5dnvnYnqvZLnnBjBFZGTOCbjf4Yj/cqLNwqRW+qAfPj1hw5zDc2A/uPWD9vb3w2Z1geSlY3soweMn6'
    b'r3b63Ua40WJhazv4rIGteM9+t876vaVBq8nC5lLYPgo22yx8eBS8WApuQfNnLTbYWIPxoS2DxsG9zqDZwv7B8nbYaMcTGaePXc2F'
    b'arl47Fr47LiWYPlvYbMBcy7F8pHMj2CpDRYcHoXNR+G9V3JlUu54SZ324PMlNlhvBy/3+br36P1mt/8NH2NvP3y0w8KtVV1qbhtF'
    b'yK+uU8P9wvAiw8O/VGsgubqASWPQ6g1Wj2jwp2vBH1ZQj2JXHq2x4P5W+HAf3vV7XZCqQe+2e8HOMfujLIFGgyav+r1PFcFx+zrr'
    b'Yeem2KLRhZhC2vedchksbOZjZw7kfMMuR0LSbq52Wf+bXvAlyLvcxtkUCaOdQFP4soESB8s7wQYaBWiahQcvwxcN0REWEn1dwr64'
    b'ofGuRXJesK7NnK/8hqf1mUs12y5KcdGcR8QFQcNnz8EKOsHz/f7uCqi7DvKzoPEH7ghtaeJ3V0EGRX5pYSDhN43wSZf0TI3eaBlS'
    b'0LPg09YVe+YXVuGTmYuQrTyygPDe1uDmTvC8RVu/vBVurAgDJCGihYRb9eCwMWh2WNBEoZ/i9IPPPu2/7qDFhM3miKpjd+7vdVjY'
    b'ePZ9Rqzq9NJVxy/MznwIUivSjtMBeHB/D20T/JgGbTbFOzKPRovMYwnlpiW9agcroOhmM+g8V2Wm3SejuLkR3IJVgZl3XlEXavuD'
    b'RH+vDKh05r1y1bOl6d7aCQ/aJPIyxJl1iDvCnaIdRTv844DHizdacGML9oAFnz2GcSJxuBU/W4PeGN3CW/sDDD8jFstznxb21UiR'
    b'g3CXx1RjBF9tB6s9cmgRiZpot21SReMbsufYo1/tBAeRXYTdHuw1tg97m2Gn2e9+PhRaKZ1MTLD3qnM1yDWsWilfh7g1VyvbPkBv'
    b'yzshUFuRoG+GfVBlzlxt3ocXHIkUrAoruACqAAGzOQusJKOBPnwDkeOi5QBYma/oME/ionHYLiM/6iCPiwYdXIG/CPoK7JW8AT+s'
    b'gj9vlSddBe4AioRAgG/wB74A3DSporLFGCwIsAHrzU7DPxmEWBxjDKG0lA4gq9Wil5UCaqO8hcNwsUQXaMJqoBL+BBCSJWW2KEHw'
    b'YtUSGzuSMlAqSiVKdxQCO5MwcQueQfElKeCtbJbPQ08pqrCcyrx9OmqugjHZFvUggdgCqXsB8DQNCp9AqSkBZ05rs76F60RL5qNN'
    b'42OG/06RDrI3cAyTzyIwz6IcY/FH8b/CTaTedChUArVUXS95Y65ahCIori+cOYiz+KPoeFDIXj/PAdWCY19d1K2x5Ljwb5bRCBkw'
    b'c0CNVqVgA/YzWcWas7O8VE5SwwwVUSmTzYMt6F/wjWYbxwA6nOuYogjH0Yawr1loDxHEBKHUzyTzByAjQoyiD7F5twseD3ALAqcB'
    b'hWtp0gietYPVrcFnO0FnCRPNvR58mCvXJo0Lv7poLObiMoFG08anTczq7hy11wT9re1W35v3q6WSXnnMQtqYBcwGNnNSc2kLWYms'
    b'2u8MM8KH6xjrwtZWsPwKkU54+yYEMgr362sUWZv3MEVD9IZkCJGwM7i9YbBJ6Pq419+vx3gCUzJAH9CGEgYxucOnAxhg9zA83NYg'
    b'm+26IDTsTLWiCSZsEsTr79bDLzdElnv/FMFCDiUGN7tCJorHe9uQCxR4SWLRplD6pVVSw2+6gECCDix3iwUHS8EXnxLmuXs/3Fsz'
    b'MT+hrPxDjNaCW0cU6Lk4uiDB3c/DZms44zDQUJI2M1Jyf+9IDEypJVxZJe00jnBt7/wMUg2k1nVmpBXPTRv4mhSJEz7WZmK0DUYq'
    b'JhaMIRANmavdCA9bwV6DNvZ2m7QBuQlAAG72o7sAE0y5Rcq2gfYOG+G911gvIEikvYZEt41lCiIcUNhhZ0y+VfdXcADnIpcSzhXt'
    b'bwKz/eBRS2wwLhBUkkiLduB76QQ8op+nEyQwN9e4xal8XDGmE5iuH8vt01ud0loh7EO5+eJRtZ8zXCpYzCbpCIyfhS/WsU5S0j3H'
    b'MA8JIUVLTkQbnmCavRKWiFXaQDAYPiIzJNQwZBXaRCTDvee4T6rN7xB2frgNMoSbK4oMqtqtinfVdrOJqWKZFcqW52UNxzpRqzoQ'
    b'+4zpqaKzAP/40+EfjsInMMteHXZxagLeTBWL01Oe71YrV6YTaYzEoP5vX7PBnVUex0ClUQAkXk+2jagzr4Y4JZr06ux15MGG6mce'
    b'vbGKTusmQmPCCNMgThH/AVGVwSPJW1tgiVhuhRu9RDoZR44zicRkgg2eNsBpOV02siyKg4rwx4isxKZxUsG/5emEnjiQ7pT0rgdZ'
    b'm/6XbMYZwPf+bGbOqSQzmQz/BgL+vX4/keZfrGvaF2H3aFZgdcHmBnnrxoo2qWtVIOkCYoR5ee7jOI2PQuAh55wxQqhwOm1hZ8ak'
    b'fOYWaJiapOQfCZMvRwyUyqdGZsUpOX9sCL/loQxtXVQlt1pQG4/YeVQ1JKZqI+YWbYsejAStEDm24NN0p6bwmUiLrB+ZDQYF4ZCR'
    b'JEJiGepA0McPFG9KJ0XkOAMRqrVEAY8K7jfEpjjP/P+Ep0Fzu/9nHl0fKQEW7Jsbdi32DM6hGzyWqnUs93CRYrhCWbD7AJKCYeYM'
    b'HmwM04hUHdE3NAR+edUO734BX8BOqYS8D78NhPXC7hTWvDaNWAiGgnyDpTOVqlHRJyLg3RVKGXeWwxc9mG0t+HKnf7iCOAPyTf/V'
    b'2uDhkprFR0LkvtSLMC4SGrY9/i7T8ov/hGQZrLaiqVtLoCAiI4bAAulyqGA4twCWDZg0ayjUGH6Iwb6W47zsaGElP+lkccmxy1DA'
    b'IO+KfPcl20/mooBoGioDBBugEy2SEjDyqTw5OnLt0xoRr3LwGGGHqGqsLrM5QhhUDdAvXhLwEan8yQmYHUF5fA1VYCplxpXRGdFI'
    b'Wfivz186/+EHUUWZ473yGZfiaGoywTc0YUaIBVtgcXQmwXcwEbdhoCGuLBIM1iW5eF4s5qJ1O3j48GEpWQKtKCR9Kj+0+EK17GX1'
    b'IWU9IaoMcOkk+KV8SQVGOpFKRANptiHD3+6nwVfbYE8KKwF2RxAi9kUZHA0TXUVECskxxFFBvhERaxgdJjR0GKkxIYkKCOy9TRk0'
    b'N47AF8GjkIji9AZhdB77Bitr4PQERm6rPiecGPs/uos9R9t3n1K4f7gOMiOOJcn4bCD/18FXL4ccEVvf2gk26zEtogWwOISNOLyy'
    b'JuHCGLriAEXAFGHXrR145KsUshp0RAd7njddNVTxYIVYb7uHkUeKjBmMAgTIF3wZ808adcZxeLD6QFQ88evwYQ/EMlUCHqqqZxjC'
    b'18MnL2EfOFdFARYD2TpNFiIUxJgI2V2JfJyOXakTdOdMHIcBFMsOHoB2B819Wbjh9FsNRKb324IRGzyGzeohRTUC0tWAt6jkdd+1'
    b'nMr7llPOyso9U4KnE7xQL1TnAUBm/Jr+XKqcHh7i46pvKWP4+HhCP81TGQzRUxauw+6ll6iof172IS3fhSRwM1jjcLn7Mlze0NDF'
    b'oPkYVh15ISLwHgt2DgBGyeIOrGAJbfym0op3Ey6IDhnsLoUPXuIhBnG6YIa9zaFMhXLx6hAcCAxYYiDu1bxi5JZElDMX+U0FrL7q'
    b'Og6hrhgN6cWKyQYADsC4cJu5nSJDucQV8qBLBtZpQkEhS3m1gNR8UEPRlMxpNaKiTKTjnSWIQil+TLXMXU+UjRHSiSwr6oueigGy'
    b'+1d10Z1m0K2L05Tg1n/zRcZlN4yUfOen0WATSUWo6G0qpSQBxed5SJS0gCDFYT95tNRAFgP/Bods9HdfUjwW21Qf3pUGeR0/uAPd'
    b'h8sdpZbjnILYehwQFzSi/knt5gGY7NNGeHcVg15UF9OZQ6sBwZTCRrzhqjDB8w5Nun0Udupiz2FxJuu/7gnMR+cxqlnys6k4Su/j'
    b'dgzZpWoF8jBnrxOHRzWWcEdGIO+Nofcy4M8FO3nSfDcls29uKP2aJcAiZd86ezHawp8N1R7xeHH9gXHv4ZZIlmSYnJCXETeKhW0M'
    b'EsFuUwsSbypPhyp6TAzPe5JAwQLidQ9jNAaS9TV+3nMkg0b4aB+Nl6suuHkEUFcyAIqhiVOHljxVilwgefZiio7+tA0Stf+Lhqjb'
    b'cbeOraGOybYy13J17UWbPCwBTL0GgJ1KtpxoDjl2nKBK07xJBqAZ9dmLcQNOCe6z+LwF8liwfKhuX5xBhzaSH0HFJ1BMq2xhd9vh'
    b'7Q1BDND+CD4yOrgZ3H2FG4Lb82xHkE8icAkb2Q+bRyDSy2iHSM90CvXVHRzzX89euMi+q6+IIy46GsIy5+x5PMaCBQ0aXShwvquv'
    b'0t5tUE4+uMku/vJ99o+/P3XSZKd+/vt33gm/+gsFELnC8elZMDoIoMHeJccOgPoK1APnSojbIQWXLT+ZMlnNtj7JqmQC9YMPBJCz'
    b'9BSBZWysTXJ11nbRqWCrsT40UPgn+7AkhFnNBiAZI5+j0UvlatVN0kAT4J/gJRAGITZDz8dHsC48SyRshg/SdSDYYxp90cMvLfSj'
    b'7/tIw+RzNM9PfqbR5L5ThpKLL4gTHsR1CP6JLqLh7bCkkz4FTgxDI7MWPvoa2axEekGJLumEwTz/OrY/ccLBK2ue41+fhL6oIHaG'
    b'ZU6lM//0Dz9dmKDnSXjGPtPqKO+kIopIuaylRy3YOCVggVH8ibBn7AWY2TfWyTKJsxV1gqjpwdbwmLbBTr0THvZ08EJ94CUgFLwQ'
    b'0Okp8SWODbS9yh03GSN4DsBegpcMDhp4MA4pAFPkQRuhJzjB4PEDoiW490PQBHWoiTahH/WHf+4dAzSIx1MIN9pLQ7vXx5cr9gwj'
    b'VCSTEEgLmEsIe7iEBl1DhPGI+kOeDlR4+1OuX4TOGDI3N4ZXHAVhvgkUlATXKi5DSGHUc2keegDuDZrbkmiPYRfAe9w8wOiIDDa7'
    b'I5FFdXN5IYlTt6YtIPBknO3SnHRLqwVoegQzp8nQxtxgAjMsOvhLthw9wKvO+x58O1/0hs7rCvOua1f8rAr7TVb1waDEO8/G8S33'
    b'+tniggPDXTdZxb7mZ6lNxrc9X7+pQ2ErK8aFiiItf5YqpjzglR8r8ceaPooPo9jFLM6EVUk8nMmssuXOefxTKf4kR0CWB5ZbqM7Z'
    b'MbvzlhyRvf22GGD6ZEz3iPbZRH/3L5CGFIyEuO6gS8dIEu8qSyPAi5hKQoWwVSekILlCPlVa8JSMD4/IgUDok57m0IL9XWR22bNJ'
    b'bCn1eFmHhIwllN1iQI6zPdsMBWyEAMgFO5M4RlJCCFxY0V0jEiImBwGqaEeHGmNLkagcHV3Y1Pcs7C7B92drbHg6DFeCXLcue2I5'
    b'KUkVNxCI8foiUkrUVs6d0tRDiH7rTZvB5/jBEkvifKlFwScC5bgPEE1f7hMH9L9YzzGiDQsT+4O4WeDhYRxmYc24oyJNGgA1FRNS'
    b'7UeaGVP+qXAmwSbjImxkDlllC3ZpzCmnorjug/7fHsjz2sP2qL+VKhHLPmwNaqvxXjmqPfXqKY+OWcnZxtFSv6HKXxOJMnR/WVzp'
    b'EFdoREO66+sUUxhzRq8Pp8bwJJQH3pu1C59IgkSwHLzIox3ZfYQl0a12ROQfy4moNCNRTZLwRw4uYvzF0eQQ5TFy3CBOldSDG8Qm'
    b'ESUoKTPMxiPC8nNmhYMh2oUqqDsrasV0uIRgR16Go7NbFPbShQ8/Pkeo6MVKcL8TDYXFMBhEbxRij62HIrkVnYLhPYTaQF+xfoKi'
    b'H6gNHbjlzVzkATljZGhDpt6M5/zWPqGYkKn8zhPt2Qh394flIK8U93q8vJgpj5iUeGYQgrSgMKUKlSi8S9wd1jQda/ReC2/mIWG5'
    b'15OXQTYlvSMxPFc711/wJ/QpU5gEwcL9etjt0q7GzO5/3QFUJ7MCGYHMDW8ohnwAiuWYe1diCcVyihG8Bt8HbBasdfqHK2c4mo7R'
    b'sIiE6jnwGJOID76VOp0ilUpCAt573hO0H1mFShmoFF8H20kGQh7XiRiG5fTyq/i1Ru7oFpSISEXB+SVMFW9MYHInWxBHuWrYm1CD'
    b'eCJvjo4qMowLMK+YPHXy5E8FiLPcK7b/kV2wynhM8hP04vD2TeIODmASgcLGTC9A2MjcuqEKk+LcKqkVM0WkPLw8/YSTcZxejXF4'
    b'3DDKV3pkopurymVuGQGf0W3tmBQbTlxjADrZXjoOwaNAW7Lev3LmHN9LDv25TXQjTj0uPPvB2V/9+6Xzl/4vdzi4utAsm+3+XmPk'
    b'vsPQ4QX+WpHUMT+woPssD8hjgtU2BdWnK+HmSnxYgVpV+L4fdulj1HXqQxdriemJTp7piAsv36AP7w/dT+YHTPwUhBd6SA6JW+Z4'
    b'cRmQyAG/P063nPiVeQxxnCnncBNz2Nd4Ag22BNEcK3AibyRZO+4+0w+6j4KIo4EXwl8OHj4f2YK/r3c4fbsjVMF4+zffQJFU4+2N'
    b'8FYXz9biBKtQzF9tQ+TmNK8adChy0w2u9jZddxguWaAeJYr4pb5MdU+l8JsYgwZ3O8io/eUBVQnETb9ZfHnjriUpuMHK9qBBZQ13'
    b'P4jOnJvmH2QSGUIunCH765v2Y/QmDhTNLjhaBI9U3dOASBf/Gat7vhGDpkgRY+6lcKqXAki3GS35u3p91DD7e5swGA9WZOfnf8nv'
    b'2HWJIthXjgrRhpG0WW6HnTVCWi/q4d1VcfWdZ2UwXoWFFOFRHARLryF0dF9yqcrFFj0CCraIX7DQ+Yf0mDXLjEQntsiLwuq1pXMU'
    b'wm/axCd8si6gtZNedHOtqz1K8ixICeQR3hDnb09eqiWRyIdLLXlfBEBJZ4vw5LEgg4Xtjvz7pHuj2IKNc7IoLHz7Gqmse1vfvg73'
    b'l0D//OBFkUgcwvJ6eZTSq8cMEWEuweHRZvDaGT32h+zHsJQCWVB/dWO0xKYfQHIDFiEhrqXoPYoP2D+WSS8ORo+eWspdp/j0CXP2'
    b'i2dIMugQiRyiqdoyeL3y7faStjTlTEUm/X015HGaYuhgZxynJhLpvF+1K4VqEbKpZF/1eMZPHKKQIHbl+JDAtazqHRyv/013KFaT'
    b'eshBYd9xFdH65TbxEClYU7p1QVThYQvLV6QPtyjTPT/ixdDnW+ZwKMY8J0JCXLzQfYHwQBwA0l83LeMt5lfh0zXcu88ayIDKKPy9'
    b'1sc3U/N/iomi7OLj0sTDlCy/LUyk8c0drO6EI+Aib8u/hZM0aWwd40xwzJknz2nCmpXzTjrLjUxRVipRgBzSIGWo4ezY797ECwEw'
    b'3FCSPEZFIv+P0ZRm2ziVCM9ycfzkI85MwuAjZYwwaFgwYzW2I4IZMYkjsEBQeUQhiSSnEtfc8HZbwRdy/+QViihUD+Ghh/w6DwZD'
    b'JT6OxsWA//nZsFuyKYvNunYpa8z6fs2bnJi4ehWyBvEdpTLA4Kp7ZcIHT0V47U1csSv4t5rOgj2huO+P/VnHLc6IS5MzVqU6Z5Wv'
    b'z3CqDqC3wXiNkjVmLpetyicGgPZy1qhUqzUcj1WqIIENpZAL8KTTxOIlOq+jaEMFDXEPt/EvH2Sco0tHUxPW9A8k7BF7pBW5YzY+'
    b'xvznrtXKllPJ3hB/TmPqZYM5QtfDIIsp/MP4/wFQSwMEFAAAAAgAAAAhXBBP/HUTBgAAtBIAAAwAAABhbmFseXNpcy5jc3OlWNuO'
    b'ozgQfW9p/wEpGinZDhkg5Gak1f7Hah8MNonVBiPb6SQb9b9vGXMxl57p0bykE1Mul0+dOlX0ohCEch+XmD8UU97zxfN8n2FfXjlF'
    b'iyjbprsgaRezBy7R4hQQSnG3iIuUSrTId+npdOhW35ngVKNFdkxPeWSWM8GFRO9YLsGgfFslLx8vG7DMWUlYefYu0dr9WdW/6Dsj'
    b'tMyod9nWvyvBSq2crx4h3rPA8sxKFAwdPm9CEj+VFL+hN0orH3OeiHcqcy5u/k3iCuHycbtQSQcbAQXCVMXxA50lI8kZDMOgun+8'
    b'LCopyDXTfibAUjNRKl9xoREtKv1YD5ygC1ZLs6AfFYUwqcaMq39ERct/1555wFnB9OjJylu0uRgf0kdVihIi/txwAwtaCq46ZOLq'
    b'7gXeGB9ISsFK/8aIvqAgqYSqvSBJOdbsnSYVJsYSZRwX1TLcV/d1uNm/39YRfF15znK0iWB5G8GyyXUKyAMpQjhWCc6I16Td8mqV'
    b'2Oe+xIRdFTpW9yTF2dtZimtJ0CLIwjgKEsuuLKOlRt1+Q8GeOjjTQsI1Z00tBVfWtAF73rKmcGNYYFaOCQAfvoYcAywU0ObXolQI'
    b'oCvwfRkeA3P/6NvKa1aCdZjLVU0bF6EOH8zZufQZOFRIaSz1uA68Zw4J9BX7j7YeDjX0OwN9bHxwVlL/Qtn5olG4iRO4qAZAVYUz'
    b'kzB/E8Q7WiS1n5s120Mh2xpcUJLv8izR9K5tHaSYY6gyGwgu1Y1K4I7DjWYj2dNtHiST8HZ1eOaK4XEa3m5nHTcV+xVwJa0o1sto'
    b'PcDUghq0xIsaWGtIBkf85RH2PrjB9PFrbdIwkdNcf07Xpg6s1U8PJ1CqA7FrCbdygNsc43F+gmCcVuvWCsg4fMSxAiG6ME5mT3Qo'
    b'7ShlexMtKrQ1kjZ8rkA2jDI06c7DfA88GUa13TnXCDfBcXyPQzBxW4D0dl6h1E/klNwuUAI1YykomqGhdQNXYBj+lteCSpYhjdMr'
    b'x9L8Vtbx7fLoSZRykb0lVufqa0E+WrpmOyDsfozqztVOozt9AwGRPPTb0yMUSuxaV/hMa2FfZFjRrjt12j3spuu5nW6pj6V/4HSm'
    b'nYzsneeAoF7O2Kw+7xomomEEQCx1LQCLx3jXTNAtaDXmp5ZKrVHnx5ZfzuqeqaEIOnBPGSHEpRLw8ScFsU+yq1Swu6YWlbNnIgSf'
    b'b0bA5otwftPFDAY98fN83iwX2VVBZ1Es5dR7iqs2EaJoqhxtyTcmvshzBQNRV3TdZGPa8G8qomkwXmTaaNd767R8KmhO6oyQJa4s'
    b'hKaAXkZBAjNoZoaDGVF1ZjS3c5mmkHyig+P21cSTCq1FgfYTjEbD4JUPf4teXLKIRCR3aWWuM9+Puv1/vo4OqF6rAb8Pk4jmQhi0'
    b'CSOUoIyNsuzdAazbxNkrZ4ODplfHEx7bEahu3oRmQuJ6aIPJiUpzT/uk+/k58UZib7Quz0Y2IL6G5zbfYRB8a0c32MRxpWACaL5M'
    b'VHacgy+Ke3/0ZYiwJl23bnjS03sRxds4Ptqr1/MVMklIoKY1yzBv1gDhbqYFdhqt98zfcV70hWICnx02eGfkatC+D6O2tztOvKSC'
    b'PGovI7tuDIsA88P8LtIz+kSOdD/One2obkDQh5t5gXH6S1NW3GqKmU/XsZntra4YRZ4KeEPpQw+cPRFaOciDM8jLc4qXYRivT/t1'
    b'eNiv23c/8AJvGg84pJ8ztu08ajNlZILKGmC0CwIvhFx/jxoZK0QpQMb/LihheNnr0TEOzWuJEdRfa42/M+UPdklxUwhftfDgYWJ9'
    b'+J+9CHx8Nc7pa0mTCvVLLtq5vg7ZxoYiewGIG4Xft192180Arq+w9xU1LzmK8rx9x+kThu9dwgI3YfaO83kweBogj0bGBlF2ulvL'
    b'jBceeou+xzqpCGuNnYlmHw2i6eYw99Xlx8HZ/xJ4k1l9+qoRDN8pguQrXdvt0j/EYTsDQaPkjihHc1YzousqZtwr5uBwA02bnQ7a'
    b'StKcSuVLSq4ZJVC3dacqhW+fmBNWT9fLE5essP0MxISCVnib8Kg8agZjmKQ+Pl7+ePkfUEsDBBQAAAAIAAAAIVwyKKB6lwoAAHUa'
    b'AAALAAAAYW5hbHlzaXMuanOlWH1vE8kZ/x+p32FY6c7r2mx4+yskQdyV66FyUCXXSlUUVRvvON67tdfdXSekIVIODAoJiIASMJyd'
    b'mja5Iyd09SUBHDW038c7/g59nnlZ7zpOeqdKKIxnZ37zvD+/GV1Pk9ExsnCKEK3iU+IHnp0LtEvwO+eW/ID4ZccOfDJKFjyzZLnF'
    b'YS1cfc2W62yzyho1LUv8eT+gRTOwc8NaZ6/avf8WJwMPZvI2tYY11n7bfbGuLcYwaS6wYQSokzBJyKQWzJepDxs1Vv0pXNlmjX3C'
    b'XrbYcq27Uev81Arv1Eh450fWWCLhoxZ87Vbhb410Vw5gAwnfVVm1wbc3q2x3n4Q/vA4ftYkA6+wdworl8G8PCKs3u7UNEu7td9ot'
    b'bSorT3fsIiiJ+8VGDr1RB3VYc42ErccSiXRadVZtwswO21gmrFlnq3Xc1q1V2eYbdaxYBSvwZFbb6t5vskabfVgPH60TtrrVfV47'
    b'IkLezAWuJ0zwj0P2EhbWvuk+24aFS2AGIURti7Vew7DO7jYI+3YNUElndwnwhema3bsNkJuwV63uxg5qwdqvWHOj03qKonQfrsEP'
    b'0nl/CCaNJAABpi6dgr/5Son7BbxULJseneCu131a8l1vvFLKErtozlAYpXnAKHfOuK51xTG94rgZUHTqnA2RMmeM//bCnyeu3pi4'
    b'OW54lZJv5G0noJ7uYcB5RuBVgoJBZ6k3r+vzWZvH4el5cvs2fCx71Jq0p9JpfgwhRtEsq434TWHpZbmxTD7+mJyWqLjTcGhpJiiQ'
    b'oegouWVenKMWpC/FNMlXHOc3NBDhCYokNZM7pEiXo2Dr3nvEVra6K21pd6JljrGAAMhoECCEbT2BWKjzWODByRpVHkBP1gjbfIWh'
    b'rty4BIgDReFIrLbEVt6Gq8vh6pZBIDfCjYcQgktsc1vlDHv2pPt0GeOns/sB/M7qr8PHVUDVz509++svTLBO0S7phmEkj0mnjcD9'
    b'zL5FLf1cOqN9lDhKk4YYPt4Qv0hH9vw+e74cw497xrFLPLRuTn8F3jFoCeoUhdjkIZrm4aFPfk3nsyWzSKeimtYDCEaPjcqSpULL'
    b'LpYrECNkdHSURGEfzUKEeUbRtajTt0DM8c9cIP4ZhJGxpUSYjYvwx2sT127eOCpCD18l28+FLxfcwP0czDFaonNkggb6rGFbUdrp'
    b'tiVzZTbKEgSd7SVbEi+gtwIOFwyGCRIwQQSTRIHOkCtQAJFoCse2eNoqmY2C6cNcWqVlEsTEiERBErmfd8wZKQsOeQUIjlSAJJJF'
    b'8xA/CJUoCp+4rkPN0uA9OReKFPhitCetb/+VQgWQymU0KDNapu8z5gUk4z/b7PslrNLsXZ2chXzVFLpHg4pXIqmRwBsbgVLl59wy'
    b'HdU8d04bS2UwkDO94itcD54Hx19OEV0U+3RqOJVKZ1IjQ0EBMCzYFxlalogUyJbKSL35SkuuFFaVC3ThZbHpjFyeTqxXdlCTQyB3'
    b'SiizKL0eqSRbPLHMwDxjm2d8x7ZAN1kMoHFCPeLFoLXe+fchmKcFDUobGylcGBu45j/rWLA6rRdYKcRqKHFQ32qs9qZz8PDyyBBs'
    b'TWWkaVMj5TFYhd3vAKB2a+F3b8LdDc4EJDX4+71wuxZuw9l7TeiKyDP2mllo9G3e3lcbrH4YvqrH5bhTC5ebIMQ38A/4wQuoVWIb'
    b'6T5+AOJ0n8XK18hQOS5PYE47FN1MTbQn9/gYe7eOUSHOkz6E2eohq9ZVyAwhYwAhZAXtrVLFvLdClPloRWfvbfj4RQynLxrFQvQi'
    b'joRc0641D2Lzcmt85UJT0DQRBfwL/M/1SBg6lUn0TQiohF5gsCrpcypU+8Zh+A4lOWAHOzGTjQzJ0BGhtZggJlgo7dKMqPQERYZf'
    b'WUjqwLSd6+Y0daaymLQB9AfFUY6EZM4xfX9Ug6CUcASGqQxAZlIaMT345SCUQ63peb4usAOHRkvGRix7NoZSNO2SFrdI4TyxrUEb'
    b'UxkpMhq0cL4fyCz5c9TTeKZxFQwxg6th5Zj4GztI6O2LJKOzkGGlHCRZT1C/UiyaHjo0ZiKEUx/6JFAYcRnUXEwKcezJriqa/tfU'
    b'+j2WxKsSQXRrcJcNA3P+mpWkkdgKk+Qx2SPj5LHXB/lIVh87T/TTfLWglXKxKGbjdAbkmsi5HvIaFRZagmWIldesGNMAU/o6Yk6e'
    b'nRqEZEB5DvR0EgUzgUKDI7gzC22NCwJFnPdIHGCtBUXprZt5bHtTXJdzcRRskD2BBEcQTbNfQ3We7uFREWcGIn38dt8t0sG7E/tA'
    b'6ZhpUZGBdoOWhSbjyJypV0pHGZgtVvSrnuy1PreqXHnU3JO2NZXc4LhzFP4bJXEWK1DSUAsgjeGb+B2dKvb0nTxN87BIniy5DJJ8'
    b'UXY13s55fdX6uEmeM0YlyJgACApwYMF1rJMhTqYAniJ/wML/UC5T71PTp3qy3ROdK553XNfTUd2hi+kMkPVU99kDbOs49dFFnJFH'
    b'QuFgz/djbV0onmQGqNP/0+bvvGHfV2WN5z22tRR+15J3X9nmB655E+7sqzavmkVNXlzxUQC4QLi0PrjhQ5VTlQUDK5PiF2B+DLbv'
    b'C2iRi6A7dnXZy/GyHO4us+drfMgO2mx9R7b2aGuNt/f3TXb3geQE4aMfE1cV0n1SD1fWkRoQ9YKwH926fvggt8lLWafF2cbuQ9Cm'
    b'xhpP5Mn8seBtHYiJ0nfz3i/hElF3FxL0aIC0/UFvin27Fu615TH9C8OnW4kvAwkCZvzP5Qd42+tZJXn9610L8bkHOK2iYXAZBKNB'
    b'MHAX9Wwa35YlnfdtsA9rPOTxEudJ4u7JIwg93K21kS+qa/FBM9xuo4PDVzz20NUvdxL8jfTsBuGB3hVonEO2WsC9UJ7uxuvOvyDK'
    b'NjlDxIcaHCZI4Ilt0qNQkzx9YcAjS6xRZonqwot9PdN1sfZZbq5SxGY9Q4OrDsXhJ5gFGq8eQCxMZ963fS3RJ2ErtAXPVzs+LdhO'
    b'1JIJh4aKWaLe519+cR0OSfWRBcme/Bj3IRFDU0980ECysZaOBcw38B4xa9M5fSHScDGdPgHkXALk6i3YY5cimOv89U6PIwhZkYUp'
    b'3c+AwSybw0GVcgOtn04NOPY8HLsgONiwpmWVD2C8mFZ0SFXG+CuSeMrDVoI2/EsFOvUEdSjO6pqBppOPfQnaAEwDH0T7bnzZow8R'
    b'2f6nh2zfW8GUzMzbcYfLMw0s1T4NjMge5LR8Tui5ngflZ2KD2hg7dWCMRu30+IP4MXF7HbXPFcfRNUkwtbQBnemqmSvo+CQCfAI6'
    b'IfRHBIKRwldu4RRK/bgkWtWgZFN65UzP+p9KJbJNxVKSpV65ceX6nyauTcR9KV9xoh2cw05OHnVlv7f7PBvz5FSCHKKoR/E1Pq9l'
    b'o3AQoMdGRwLT9Gb4O/9Ai8TjLFGYVBIOR6KoGfhWCXxwB/DI2Fcx96UHGQzJNm6WZmh/zE8txuWSF5GE0VUJkLGmo+wqmcCtg3JO'
    b'3q7SiZqWvGidDBBdjgZDRGGoCkp/1YvyILoPcalJZoBex66V2ANvV32hFAvizLFP+tGLvsiWuNRXetG+IDKn14Z+B7eiYTKJVFsW'
    b'y94TrHh9xYKSJVrZc61KLvA19OliGi9Kvzr1X1BLAwQUAAAACAAAACFcGbmx9TggAADcagAABgAAAGFwcC5qc6U8XXMcx3Hvqcp/'
    b'GK5la8+8O5JSKg+AIRZFkTHLlMgiFPsBdRUv7vZwS+7tXnb3QCIwqmgFVtGiXPqIYEEJyZBVjC2nVBVaoiyqIr/E/8SPuMN/SH/M'
    b'9+4BlM0H4nanp6enp6e/pmfDsCVWXhHbf/s3QgTTMhZlVST9KljGF/08KyvxglgRyQChBnl/Oo6zqrsRVxfSGH++unVpECaDlgVf'
    b'xlmZF9DpZpIN8pvda//w8j+tXnhj9co1C2gzKZM8c4F+fGn10pU3LKBkPJlWcVEC2PY4jrIlERy+98uDrx4ePPkwaItxPEjo5fzx'
    b'B/O9T/hlVcQxvDr4/Mn84d7srf3ZZ0/hbZpkcVQg6O7Dw/29w39/9+Cr28GOTfUkTSoaqYiAojHAzu5+Or9zb/5gd35/f/6Hj+Z/'
    b'uAeYyq2yisdRlfRxlC92D9/+0rRVBTQMk3iAIz378vCTj2SbPVIV36pezwdxSqMNqjq1xRBHf3Bv9qvHh+99Nnt4Z/7O48N3nuGU'
    b'0wk0vX75qoMxGUcbsUFpgNqinyGDzr/xhktCUqUxwSIxyNZf/IrHELP//nT2KxyKkOI87j+d/c+z+W9vm6Yoi9KtMimZ8oMvvhGH'
    b'e0/nu/clo7HTW5/BtMX87r35x0+coccxChiNjS+FiPr9aRH1t5bUCyGyaExIHu4dfrI3e28X8A7isl8kkwqEhlp2558/RfSHH++L'
    b'+cN7hx/eESAFYv7rD+AnUjT7w53Zf/5yfn9XzH774PDBu2L29e783qfzB7+Y3b0zu/u4G7TVcMU0xeFC7iJwJe5+KU5KZPK5Jf70'
    b'lVDj0oAGQT9K+9M0qgBLuF1NQAizHfgvr6KUdtdaNQF0VSbftcVPwxcAbgdewt9sh3DDL2zc+WmP0e5I9JMi7tNmaWTQ7MntJgbx'
    b'UsHSKT7c+2b2CNZj/8782aPDvXsOz+4+hifNsP3jOeUyCmhfyLr9x8i6Izg1nOwoFgF3kE1D+PFTZg9iNoxCUJ85wJsoTRs48+Cz'
    b'w32cRV107NnabFjAsueVnuN5op6P50lW40m2iCdZnSfDM3V+XDwjYH/P//jR/NdPG3aTFKP5J7eF5hxKwvzRE9BhrHPN3MXsg/cF'
    b'KITDD+4dPLkNe//Tg/8FqXn7Q9ht8zv7s0f3xZn5x+8LaDz4+t35f7w7/+0Hi9j2kvjTx6LOu4bXnlB9K4baTH1JfF/gS/5LAqc4'
    b'TKMaNluPUv7qPMc/tnrrg/FIBjC2reFQQtek0gLus8mtimncaysdWE0jBrLFE01BfhOB4U8XOlQj1YP19pqtuBU3cIu7PUvVS+r0'
    b'NVupL+622fNnV0bjSWpPjckwk+7iC29SViu/UootKkt3CnqBXVpOOHMgbto409QnM59W/XwcX47W2SIaH+NiCn+dZnt2FSA0c9tM'
    b'4psgoTgjtLxgXuFpEhfDvBhHWT8mG0kOCrxnXwR9APQj4AV7EbJjihDpJHCXIQDjjCY6KuOLScp4mEPy7SXwI7JpmvLTFSZbvmJM'
    b'vCC6t6SV35reRXRT/QQyK3RPhlFaxtASb8a4RvRYk+V8mlXlq1vXpuioZfFN8ZM4uvF6NAnZ3UvjCpcIObzWYxqvmcdsOl5n3w17'
    b'ur2UA3FhMxnEwEoACtDlxPbhNOujYhIxe5hhFW0A8hSk5Q1QZm2xGaXTuKVWiUmNU0Ch3dN+EcNKXjD9eWRg/FCEGlMLenX1E/TX'
    b'vy1oGkycWCH2UQ/k8fk8qwA19KH2ZWWMqmmBdNPzjjOZ9WlV5VmYosy12f9qizw7nyb9G7BgMNc+rEvTrBQbAkYByxsEEoOaFlK1'
    b'NSEuSiDTUMbVuQpcLmiIwyAqkqhDRKCvhn9t1igynPk2IACXpCzjQWARbgaMBoMLm0Dw5QQc5SwuwqCPkwz0dFvPwa6cbFMZIrPy'
    b'9euaL4C/iCdp1I/Pj5J0UMRZ2O12r6xfByq6MGiRxGWIHbpjELhwLRm0yQT2SOWiIF4hzGFGogSBS6vVMPwggW0cydBGbCtSA+ku'
    b'BGAHVmGsbCOUUo4REcK2upNosFpFRRW+DAt1Omgte6jLIrQwcqzULaZZ2R2ClgoLUr5d0iJiZWWFlZJ8/t73oEnqHKtRvaFmUjdW'
    b'Iz3XqNh0qOBg7FtR4Q9DKq02zCSZxBgRNEyZEJRra84U2vZAbXsGve71PMnC4GdBq1cbZZRXOa/U4t2TjDcCS0rLoo+7lyc+KfLB'
    b'tF+VIC49noklziluc1cgTmJUtA+Oz+/mu78X80+eHTwFx0mZVGvzDeJ+PgAxwZ0ZlVtZP3gO2We1G8Jq6AmR3jLauDuKuL2lENmN'
    b'KIrYuGwzo0/BHsSFp9Ed4j8Z/anwz46iC/qTn9EFK3ch6o/CUNpskXCiQPTX+I04K3AYYF48WEt68BhUk0CAFRpmQQv++q1Dbq2g'
    b'tXfyJCyiodAQXzLxoPA9NdFv4BTHkj9GFcydbsRbnhCswQaNISrPC/R6s3ycZPwQ3yItBmh6wBoZla4Bgl5X+4+htRRt4k0yKLtp'
    b'nG1UI1tvnrAw6yXZJtMAE/7z7Y/Ql4mAZGK4Qk/OtyEDpUr8+e0PwSPbhVgEPevTIFPgsM9374mDL3bnbz053HsowMMW84/fnr/z'
    b'pfKpd5yVpoHQ6qqJi1P2zB1Ytm4ryDfay8HwTABLRSi6VX4xuRUPwpdpMc+cPg0OM7W0dNMZ2gvf9aSaZy6nfPR8V0iXEvxOwwJP'
    b'J+jjXY2Sogy9hcVdiboU/AHcyEXoyvsE+oAhM87HJq0dWQU0CizNZB+SXstezMpaZDCEKxJVt0z+JRY/+xkhXAUpJbgWv0Ywu19L'
    b'VCN0Xi8URQ4G0M1TXHpNHHz5GWgOijXvPp79RgeVWubZjaqaaNahHU/0utAUShu0rABwNtDMthxJr3hv435Eijfl4/XeUfRSHPjr'
    b'DyBOEAfPnkBwh2TP738z/3r/cG8fQ4j53juWNJrxlTgg7TTSkniDzGVoCIH1K63XUl3gquq3m/z2OsECcNUt+zkIEcABGLzYVC+u'
    b'99RW2LGs+qlTAjWZICCRlDDXGOiJkgw1MyicF0uMGDr5sDPM04E4d7UrzrHbTpwV4ykGB6MIekcQ8ZBnPMqLqtsQ9pGsomjahh2E'
    b'H0WwwuWzbC2TChYXvfdwk1otm1vxb3ZlqDWU6bpKZ+c22yICbQ6cizCK3YQ/LdjvL+0ov0Zulnxy7ipQhaOSaUeygKnTfgwKvr1O'
    b'ghUhjldWxDr+PQtTXRLrjMQ4L+TuXcqSKolSTjiGGCbpvYnOPdJ4DbUx0Qi/bHcagFnTqBAgaPkSTTxfYZpDl7FGtuQgUvjJKTdy'
    b'L8dVjbZF3wGbW8YeLQRgE2JhYDKsVWuigYFcZ44WteZIKcxybVsuWdvPgbrVNM8alQsJkJj98WU46fiTBli+WbahJEoXoQMhfUQN'
    b'Qc/L7kgwA2FxxYD4PhGIAf4iY28ZgxfQsyPiglZXmTNnGssakCisgdl0IxBxukOE1GDtGQAs83sBrJE6byqjPC/j82pCjl1z57js'
    b'2j9rG6V5n+wpeq5V3s/ZEw9GVTUplwJU9UdALNW33LRIpan8x2uXDfZREQ+NuAEQuGdR0R9djYpoXJKvprnfdph+XC9eira1Asf1'
    b'4NSGE9McRxhu6rYTnqgeI4hN82JLxZKrCBOql9SjDUE24G3cH5yaEWxXl+XLIrrpvVFZGO81Z2DgJeVcdHdKxOi3yp/KBnFxFUgP'
    b'm6LUeDxJwGuN0mt53wkXeFEH8RCUdclqX3n1rBVezfM0jrKWdFccz2kjzwdOH+kKdRRC1/HlMUDiTmBH7f3SjF23NLsRK8Rsr9mz'
    b'od/KuQm35SMjXjJkgLUHo6YWsAt7tELTJdh2rTNKIDLiX743CBNYEWvB66cFOLJBb9kyVxNooaiI/0ZTjJVOSwgIg2C7AVhCL+HP'
    b'D+RUFO9qmwlcqbgcoSexIkGBdqZq2YUEv2Yzyaflmzg05qTVi4v4YjjR4ODCnBNVAvzbKPLpREBEi6m1KgeXbwQqTiT4YpKjlw0+'
    b'TdQv8pL9HIbfSDbjUoyidCj6BQogzQsQll01xCA38+DFNbTzYoCTOIG4zQCRyRq67xLraUfcHCVpLMIa0yiH4LKGjZNindmquHTd'
    b'ybQchcFljBVkIAKrdUqwxGEcoVs6gturCYU9JJ0tgw0X9+SKCKF7x+J2C3qEdBhglgT9qBAPCWhDfF8jczWC8nGRzCUmlhMVImiR'
    b'LFlhjUlDw4bF3IS1f/3k5wD0idzWnMHyNndRw1CP+THzAkBgqAC6g09IE2X9zGsyWtppR6Au2BzQcJW234VnuwnD8VCIyk0eDiin'
    b'38cIM+93aVNCfGwGJ7xufhWnblbYdAbOugEqhdkeJsyRImXUK7h25TyE0Y/muxBD7+3OHuyL2e+ezh/+nLISbsjz8fsNJ8lP6YgQ'
    b'j74e3MGofO8bPyqH9yYOUuvuLCtr9FVSf6EqBKDUgre+GaekNQxMwKobWLKP/FtrmvVKr1l+TATcvwXOySgZDGJ0FU8oPHU/pgbr'
    b'gaJQnpPH9a8TsDcHa3icIntGHZwLYHUX1p6ZdQTEi6FPpwLc3plJySPm6XgcFVsd4/a5iC28qn6EGCQfejjA4d7T2d2vKY1y/92g'
    b'jlt5ii5mLhEhZPTT4jYs2nBKTCShq3XVYvx/X3lVCyjXbmYJ4Q6e3AucvSzPrNCaW0mpRgKidSLgn6dxsbVKAVtenEvTMFjDLduR'
    b'mHoAonJ8/ThN3dQCvHARAG+qIs82ajNThK1RH6UU1CBuOK4mgydo0zTSh0W2rZVpuxvxVltm5XoiHwovxS/zda2a8YV9NaWMbWNu'
    b'0LO/MqvLylAdZUihlaLgMzJ8kbnI43R4lJXgRVg0TKKdFC8GvRfNOHIEj2fcuWufHVmgUmsx6q51VO9RT6ejJsE9SDbt3AsYmmgy'
    b'AXUTGohKHh5J1GRW2hYG1M+BXJwOHtAbWHxq6RN2sahTOV0vYQJTJBeVPU/UygBattiSAjbwQLNnXWFZePyOBIblaDj/sTC1LFXl'
    b'2s8GB5q1scxj+PlFpUZUPGfSBRSKuM7tNHM1D53yLNXTkqq+o3Ebe8fUTF2oBZzPow0xpHIBWxyBCxKXSyrnpF7o1SKBptPuJdFo'
    b'T9bsgxbXuKxZ8VNPY5S6tI5Ta1wnGiSdq87GZSepTK0I0KDPM33WTZnpV3zX9IRUB6OovHIzC50Dfd7pKhCxXFMTvEnseCTCTLVt'
    b'Ea0uEiwDSES304jGhHam1cTOUTkSVp7rlDpkCjT0jqccSY1jYnGR5bGZ5VkTMiO4kxwbwoVNXOFBDpSsJmopGyNOKmIce0zzJ+xv'
    b'fTb/7e7si11ZlIH+kEkLX43K8kpxMUpSMXv39vzRE5PAXuznNB23HuVXLDgbh/+rCFzMgrS3Tbzr+eBMPP/G2ZFjVTb5HJ6W05Hs'
    b'rK2A2fCCMmTfR9php88ojlBmqElWKbz5Q3gXtrpJVsZFBSpMa4w1e1JYIfrs0fxr8Bs+35/95jP2k6i4VMye/G5+F4svzVH4JqeQ'
    b'eHKtnrb00vmvnSJQeGxmMpKGQlYIQDMGaVxh0M/TYJlmogyMOQzz7Px6Ptjyp/sqvNNT9Kx6gyIRSlMYbyVk54Bo6zUdibBhxMEb'
    b'uPoXzBjwwYwti2omXJuC5LhFLL2xqxAsXdZkPUyrQENyfIGA3B+LagRQg3pH9pw/swdaeo4agIWIlv0JOQeAO03OWKCqfoN6b/ZG'
    b'nYoZpewCGQ3Yz9IV7CqMXSdklJTIP6G/APLIT7K+5TbV8+FWHLHsJbn98FeqeC+vb6NVCXQdTyx7WfEFKO2HWjLZAdU6subD2mU8'
    b'KwGWIqLbClLbn5bhNiZBQKBX+0WepkvYumMj3mmzyFrC56wiBgJltZVS+H+1gF1UVFth0IEB8w0cE2sg7fNkPkSu4bBrs6RSxfeB'
    b'BYebkvf4eWgBNSp3KMIZfDtN+klyxncnSVkd4SxGVX9ExWyuOZI1EStshN3DF8pfelYH0VA6lDv6xzW80TZVglaepZWL4De9TC76'
    b'zThCJ8urejBq4mssMjj4/DYYEaoJd0qjcffIUS1nwr8oMHtv18ZgYlo1QzeYNS4uHmoAH5WXqykeRxPKnMmqE9vbapsynLa8kaI3'
    b'VpNzZ2fdTZElOWVcZbnsO3PJwARQnHuXTpu1sVxKn3NnnX2OrbWzWOoMGa7U5XqutfkrcTNFmbZkqo5nRdFgQPG8PenzKYWE9MMf'
    b'7NlF6wzC51lWctmV2GOVkEFXrxFy2qwKIWsdKMGqKlQUOfCs2CbscuA1f7l7a2d6Tq2O4ki3BDy8gVwpWEHisZbPlw7Vc+107ywA'
    b'UDGI8f59/eBmPIgWXAXPXzCUq5JFcm7WZIUoGLV4UpW9Rj+HIkhvYWUHTx9oh8zYVU4zKDPJqORe1fWp0lx+q72FC9N8TlbbUWBH'
    b'TihBBH1XR8ZOh5GFdZ1fqg1pQPysx7r07GiKrdaykqh13yagdEhyamkllTQPF28HK4lJnomTx8Q3aOacSHXNEuaet1KTpNkJOtzb'
    b'Pdx9QvetHt5T/mqDY/Mt9SFa1cUqj0NT6NGRcvyt9Z5li6kWyDqLxZn6eUNNWX27yw4LV1ntblmIZaW3ykmkqqeDP30coCjI6XD6'
    b'CfHW80/etJuyT9xoR/HYJxk0g2sKcbsXXlmyqTMlFdSWmqgRN8Cir4Ib7IQ37SZwtzpB7k1QYUHgQaOJctGrlgxF3WnxxhU/EC+5'
    b'iTEKxTSUHVgkA6t8mMlx9DRmA8W2HnsQg8OWNrBUr+8EFzYeT6qtDiHFR6pVe/Tk4PdP8UyH0/6He/uzdz4SXpHbU6+o0miKZSUN'
    b'cmemfEtEjztMNqYFjcbsw2pkbcAIWkkrFyqTzzqwJRMw9KOJzJmSfC4qLW65ZoWZ4meBFSWcfS01LQxd2zqjl+WolvAxiTaNE412'
    b'mlDK99JrKulEoHX3Fsuv2LrTTd9XnKeVFXOnifMbt+dvfSb4OindQ6MKQ1KjtTbwUGWzSpXoi1PMMe7BN4h4jHat1psJ74E8RWWe'
    b'9druZSp11ZWuHrV5QsSWskWgDbdi6cqUDbrZ6vWsRIBU1UNYA/Brp+uNNl2e2R6xnpZvREes/nJaao6TGbYK5DMcJgLZvh4NNkC9'
    b'4c5CTvMjXsyyYORdNDJodCgaOCjHaDx4PJiUld93xQ1prYVhx25u2j5tiarJPx7nm/F5QBHmwyEYEKdi3teKXk5Y3p329dMlMIK3'
    b'nkNJLXIOwwTtPFGDjpVPwnf9V72ujjoaDbB3fYSKiq7I6zFob8kEe3EBmyQut7GcQ3l9T+WRrbtjtpfs1qbIwzGCtQyJhFX3dAwI'
    b'D4UiIj3dYZGPL0hv13N+JT2u58s3c4bS5eWXfs7HntSw5Z2b9hx76ZHlF/9ZPKj1WWTBFXf/EguumTuMC14gja3BOFrrC5b6GEha'
    b'LgTUKf36HG2XFVzuRoycrnBGhIinmTuKm2ZCZ81vpG3J8S/srq5/kebRoMPNnmujabRcGz9Gjgar1NWPj5PB0eJLWoIjuRMy02rf'
    b'BfIUhl3o1wDdLdOkH4eufrCKAGGbf/sSQDwaWU0TUAtUEIqPV7UZbdQQwC/gnH3jyjpXhLbQXMpqmynVrm4hU5Ns400QlTCzkMmi'
    b'/AwvgVzO+1Eay5twwY2886NrYAW2x9GtZDwdXywiQvVaspFU5ZL4u52GQVDhSZTrUdFGh38yrWD/65ztOClLwK9XFsCa7iQStLz/'
    b'atMub4uqQHfYnWYJKuZQ4kULR6dX0tkwLhaTUlMA3i1THOSNfBCHiwZdZCyZEufqiZ6qHHqRaecU9KAzjgq8VxlI8puvMtoC5O4O'
    b'PiRiFUQi0+ZywfqdXeGfLRu3Zli7l0KbihHRRbVhlx5arfrJRxlLd9BiEb+iczQiu0O9neywhFnsyeohrU6SIqwNls1thciKTr18'
    b'SX6rwRmTdOGxENfT2TDqci2T4Vyx1Vijwu6RZLCaeFEUJZs0ljrCpBQsv1f3e4so24ghVgfE3VE1Ti/Sl3a4pzcM3otSV2hopfli'
    b'zThBfr+OlYrwE3gB/8Nmw5bolm6JbmFLdAtbTHIFhuHu8D/TxX3o/xV6DfsJ/z8pzsSdv4cNBU0MqUzFJj+WVTzh8/GtoBHAsgEW'
    b'em+OsFFsVvK+QV7Cr8X8aVQ7rHMslYjXpOTlKZcF9RvOvIQL0zAKmTBD8mxbNYuAuZEjDcLR9Nvjtblf/YCNbxUMrI1fK28ADGaL'
    b'w0NbXG8+OiNrqG6Le8dc0gYjb1SJlRbr6+5JlWCwrieccoq6DYRUEo/XwZZVJ1du3U7RLa9T07BK9AycB+ZwnPq0ZVfMicgvDawm'
    b'62BXN9q+sgR0Ngl+AszRO1ZwhP8a7b0HBUpKB1nRelsogQD+SJ23YXSePiGDXk3hGOu2BZkuiU4WFyw0NzbBXtWyqs6zzoEYeJFX'
    b'ogkzyYNOPyrIgXRzhqauTgWuOqylgNagSpPNWKaI/KMxD4M8CoOo4+K5S5etEBhfXT23uupjVVeBmktSvUorJyToR9k1td/l9YzQ'
    b'dSFb6LGfsPWFGZxVRS0pKFEuOyC6utfRMoDbwPsOO0JOy3pZkq27MInz5Pb8X38uE25UPvTs0fzh3sGTD7E+Gr/j8/6nyETPNT5r'
    b'ZZ78KTfVzHJS6Iix9OfgHA5zrsmOB+gNWgu+6GJKpB3OYHBgsZJh/d3hpC5tdPUKVROUZ5RpU5/bcXINmgOewVMHEeZ4zRJSKnjw'
    b'01xWkstK4Wi0TKuboPTSkzprZA16VOKInR4nld7k9l9C/Wk0hJvZaOYCcdeEYSCzTcEdRysmJqwlcl00rabATju6GOMPcYmk8gev'
    b'iD71o+f37SM0+1qXqx+3ua4T1cOO2l9utkqWhvh3V93sgrr73nDbVhGtgphFVeLY1S4Rj2oufqQVsB6GrwJHTeFZf1rAtKkAeUKX'
    b'bZe5MiYC0cQc3iL4mo06lnJknk35urwfdtRnbNad2yy6tMnOIyHVC4r7+WuKa8QyqwADEGARYGmrXGLVCb+I2Fxi7QyTOB3YPSSm'
    b'tN5iX2t+Qd537CyAPcGCgwaEpcOamPmiVYeXxuoWcj9QgaF/4gm4NLOcz2K16la7AfHR6LhbYGFSElxDZVjqCzkZ5aw+K9OD7kTZ'
    b'uuUofrS8enG/X9NUW66us7ocfRPe+EfnZKsuB2cFdW2aLcnvX6jL01xu7hTJxPL7Wku1L25Z/iNSoxLxqgNMIJ8Y8mtnws6JGBZT'
    b'FXkqU8X6GrM5eMIRWOxq1rBMcw4O6p8EY0GQRdNoc+RDx4zQwe5kgLR4+I3uPBWp3UmE6kU67iQMCN2i/3URmQT2LukfgwdYcDMv'
    b'bpSTiPaCmXCz5gqD72hw8YogZdoZcS4JViEaYo67Rgn/MVJyGQT5LOo40kq3qnAbc2+b+IUILWck7G39TaYlYbvchZEn+QU750tM'
    b'Wqaai5TABY9/GJUj357JIninKF6mSc+YUnHKKzIo0hmjESd4usluGowwyNd4Vbuoyp8k1cgoiFOwj85auwqkA2GbzlLi6hpS7lOt'
    b'cuk/fA7qnXlafGg8S7E+d+eLu3tqHoOIlByiu8Qs2hM0TRtU0mlxxftuUcMn+AynDfNALTfoIqUmfhRvld0k66fTAQSEmmxcADMH'
    b'6whAhzp5hrdWG/hgL90p9GdrANZyyj2t0Z1YcfnVep6L/nzg/h2qglKY3OVDTYhnjGUTve6S2DZBd2strsapm7f1qH/DsZQLJGWB'
    b'xsaaGTWucxDBekC4F2fYc2kTR3HRSAKWXOcE52Iko0zG9GmsQE2KjbYx2e5Rpvl0gayv0qx0Cr6uLCi7Gqo6oOPqj9y7jRKsZyl/'
    b'fvM8ZZgGtqTWS1mV/xiYF26vgya4sRT06fZ9sNNgFhbsoLpxAwXmK4X6XUZQbhtx1bxJ6iIjlkzaqMFf8uq1+ES9ZLYpGVoJXjzp'
    b'k3XyxaAHdkleh7SuNp46JX4SJZWYZlWS0rcG6LQyqyL+KB8MW2A+pcI7QNQObn5BYqjS/uvxEG/+05rgUUxS6c8RSPVxLkvGhO9i'
    b'EY3jkPOrR7Uxz3TZ2dFRKBqeN3Ol1UKneMBREmfpFFsBXpHzsBZMQeNShJ5g1IAcZcSfZWUdZDxBzWVjoxZPJMmSyiVeHmaepesc'
    b'Z9X5OCYyOD3Q0FDLyNW+CfYYMzDye++z/fephoouhVEJzL/dwW+tz+//kf7UvlGnyK9/FVZqpBtgSkIvedHiz3y0mj/bhmcM5tNt'
    b'ViWCvhmuP9Bb4omAVarA17vb6mqR2+h8AKhtJe8ahnK/ANR2ruVL6LU1840coX9SEZH8Co6QP/idPTw08Q9qcgZrq9DfqTFCxmA1'
    b'qZusfwE/C9f0YdYRnSZhnECRrKr1pc8g4rkKvu7ylpLn5g03Tuq3K4AxqOg78iMA6rMCi78My3vXfDaAenQGSZTm6ASXo/wmMDVK'
    b'w1ZTRChN5mL0/k4/IqxcjMTwyItgWDP67OqnwKYSDw2bNK2lUr0I5YR8XbvAytil4XotHkbTtKrdauPae4nCDU50iiN2HQmjl7AK'
    b'lpXSdpO6YzPp6ypy0pwq7brKaixfPUocvbJzKp+IPUGsl5P7w8hC1uPETpeQdc5g0adX7Prcvc8cVXV07GQ18xpKdmpTd1OltUi+'
    b'ISHqpEO1RJF1+us/VvWX5k+PTZ02XJB264SO2vJqwlZnfQRy3KJue/PkU9k6fX9tUvI56ZA+tpulXHZ97B0tftKS13Gjd6rFTu1S'
    b'U+BR/7SjFc+6EZEdoMqvxq1aH2AzX5Djz7KpzvYHPiYI2cbqvihN85vxgD7zYRtL80tZ8V5b20z9BTmy4NjAtT/SXraN1cY2eZVf'
    b'/bWsNJYZegpdHQbrSdL5KdHrbjUGBP/eDarkfNq89WScpEyqXX1mkmjP890/N69kAkS5B/XeUEd15iM+XFLgamUauwKztS3dx2Vw'
    b'V/tUth3G6PE5OZE8BVVAfiC3LS+khgbzdmuNokUke9cU2dec/dc34Es+rfuUdNxF9IBKKUvra4s7LZrl/wNQSwMEFAAAAAgAAAAh'
    b'XL22AHiZZAAA+GQAABQAAABhc3NldHMvc2VvdWx0ZWNoLnBuZ0y4ZVRb0dYFirsEd4fixaW4u7u7Q5Hi7iGUYC3u7i7FoTjF3S1Q'
    b'irv749437vfejzMyzkmyd/Zca8pKtJqKLDoKMQoUFBS6vJyUBhQUNNLHBYeE8PFknrsi4uMF2l1DVgKqZpL08OMGzlZcWRwKqj4e'
    b'9cUc/uMe2VVO3x0KCqP/Pxf0sEuZFRSUVay8lLiWj8lp19dx7aXk/UczS92ooqFDB+8SdW0QvQrTALHuo/KZnZEOS4uFL0ulddtX'
    b'3RivjtG8aU6miDCQUUPCHmVGPjg8VA6UqK5ZhkwBwG6CqSeKxFq4gC5/FEtgzsOWbolOICQuT0BNVm6xmnpvyXkX+XIvcr+37j8V'
    b'mON/3vg+O9vmndt177vmeNq8ZOJ/Wg6O7guLIvc7cJ6ZRaQIuBAssJVmO35nmvGbsXndgj+8D5oJlVIQLNt1m8n/1m7fYldqN9aP'
    b'KfqSElfpaVSz6y4gcvcbFnO9dCuGwu/g2ftBhJOT8x+M6fNZ7gtNmjqYMSfoQv81SLlJGo4mFzcbJ5C2nepJy+M4UZb80Wg4T/Sl'
    b'X/TFCM34JepB1e8x+NE7Xa5QxDiznarGXf8m/yDpoM751JhsCQSgjEfpue/Y8oWgBkWAwWABsXiWTx2G4yDeOo0m7fd40OR3MwVC'
    b'bkICBFUlDFg+nENGl6cNxur0Ud/Vhdyz/KT7lIMKpHxPpQj8BoOpy6K4mPOO827B1zIiIqINMTbmoTbTm4I0u8I4WelUKYr+iNO0'
    b'pPcsRwsVJISuTxKFeVGiNALF7aoHPnLD4QlB5zi9ndF3Je4iU9OwpxFX8/3CvQ98mbVbCnKXPdHO32tAZanmY8x2Uk+BqabSMjLA'
    b'OjE0z/i0hHyYfjhCBJvu9LSucbvoFQ2BRyn2o6gK2BLbNHHhY6kxKVXGV8H7reD390nPm1yTZ0WBzwX3OYtq3cHD86hs62fP8noJ'
    b'k/oxVO+pWlO6N/7RNcEUkogLr0UHdMXVWME91TRe6DnQ6IjQv183HOi482i1RnZf0NS9Xnpp4l/q4xQbgYkc52KFBJZC1AhmYAzJ'
    b'OZKWU9/BJDdcjkVRNonKZSoDZguw6lRHK/zPKSIWubPUCx8DWbQiwxsS5Yj8Ic+c2H0H/BABAntSaSRwIdM9MOcSGS6pcmokjWW6'
    b'dWGEQjPc9lMo+R0TWiKh1Ht/QlpEBNIaTFh459ogLbNx0GUr8TMAjIQBl3GAJ4yagdF3FoYEIZgyDaIovnc39lg1GNUs6DD+KjP0'
    b'AGOTh6gVDpxxaTrmUbZX6pa3zllyOywyfMMi9pv0v83JmcGCREPfaWBjPBkjoQUZZkr45CwKrjL4ZQkYGcsMHUjGekcTv6CQ2Z8s'
    b'I9pweziiUMRMliXupobU9s3WIY67bA+71cpJlqYxDX5yy763Dp1ht2aWuBYr41w3OBLg5JTBQD2YmJerR88qxUpdsFZvEy/dPLfX'
    b'ck6dsoPu6mdTXBYp8da2Mw+Kj0SwMUfloF1z/GqVWDkykiZYRrVTKHYe/8u1MFY5Xy16wSd3+rzeqbP9vEPKx/67jemcOUP+/f2B'
    b'ZLzQxX57FABfnp8bGXWTT7Oh0m362yUYvBJOTK0JrI25QG3V/sWcFDEgjSUCb+mida1Ff7Y4LpEFVA90UMnz16MNfW6NTVnXVCp+'
    b'6iLYkuxJv12per9vs5MZusgbGiJGJE37PIvkiZZqSVzoz/bvNZ7xa3GcolGVSOdF32kOsljsme84eiFXoUYiyi5Fj2fX3NbTYstO'
    b'urTq43xW+H3+c+9+OONunS6tOJXCFrzh9GQbvhMRDgrP506SlhhXFxX0C5ygTML3Waj0WooMbeOl36WUVS8Czl7frPXqpislfKR+'
    b'0eS4V8dEhiRMCyZG5AWJHmrSwCN/fVHkjZ68jGMZGAMqlyheYgeuS3NyPkURhuUP2Mwkz3Plc7TWi5e1KE1NfIc3XtIf1solTHGk'
    b'sISkqGqHwQ0w20EDPLl/HoFtX/7x9fw5Z/2MnzHMDh9xZITivsRTXfmUAgKUjIfR0ritfI6od2/ZHA7//CNRnYywZd5HbzEg2mRE'
    b'WM03y9+gqSJOHyktHqgQWPBq0W0byJTXNKjwjNCTfK7+2vMv57IhTji2WpvctrJpPNOSKx95o6Fu+a9FIxVlncvvkc4lz/YgVoO0'
    b'o7660YvwSAtId40lJKJ4q0pzZebYfzytVK3fKhsG7MeLjMAhOUvo3EtLbcN6xCXQ/YF7xTmU0iHHmz8SGrTgEDkW07sbzxnbcauc'
    b'x1AsCVBj9/2N7CneIbDH8YSk/Z/4UY4ytDlJ35ejf49tiDX7c81QE1K3DZuRK59OpC7fFIgHpb2RYoxpaQqxnMWGq6mkYK+w+r6p'
    b'hiStljKwJt0lp5Hf8jXBEbNJopzJLwWHvQi0rMVmdPIb1MvFyPSYlhIklKpuj7lRG+vedp3d5KMgLbRMngutoOg8ar0msN95ixi8'
    b'Tb7cNWYv+Juot4SMElqCqEDAJt0bN4tOjd3eITGxlFVuhIVmuVvRPOCIH1yJOBF94VFBeVKkxlOwfmwGP8B8Pw/6WcTyDg74619o'
    b'9t+cVjkKNd95txKb8pjjz9fl+UhIC5EyTTq4MS0ef33z97Os7aZ5pgdSLpWKXbLBk0LPENoErn+M80h2tFVlLwzICDxpqq/P34lH'
    b'DPtdm0LbtIJ94L5VF31pzf8RR0aZtmW/LP6doyGIK6tVx4JptK7T757yvvL5Ke64YPPY760vhA8Uomai4+GsFmhnxr6n8MyWpTCu'
    b'74cfN3jypy7fkQpXN2by2qk7vkkomyhe2XM5nXMIzaGoVZqiULxoyF4mUnyTmctqQ+1VsY1cEpGMiDiCfRrLRfEM1UUazZEi8Wyo'
    b'nZ51f9GF+JbxLPUaiRPIqP4IlUe+MNZMKYQVs80ajoRkIXhRFbRJedQ7CWmi3f7xdfvGiau4pk1qKiJ4TPtMuWesm5W/v+ugiugn'
    b'GuEfsOsEhSgHvYfGfo7bYr74kri7PrPF001DbbzB2nZA0fuNEwSvbDeywSvvXVD+vs1CoMG0DKMEnkhlsAMQ3gnRDBWHixhlT+Jn'
    b'YZLNs8gnzpg1Xxgc1a4JZkLGKj7NQBUM6RY9FsFIWZWadQCYCDYc38FJUry5qRNCsDXbe3dxB+YNprrqjk8chWocGxw4SGulbgrQ'
    b'8T14dEpEag2R6nA704qnv+jEAC+202/889S+Mk1xW2LzD9jaXcCcyoo9kN8fP3w/WmDG7BgrLKDXyoEozfH00QnDtfRMmbyerZXM'
    b'8hWVu021v32B09E0FAdhbMj84IiZRiwe/gS3ps0lxtGtK2ltcI5lW42mZbbQKD7An2w/krNR4XnqUmaEDcg9CG5873cvyOzeb7Ru'
    b'Nny/PBmo+9PGzJ6regs3/Pvvlx9uN/jg0zl4PzwA47tuz9PCgBnBbS5Io9J365S0k9ThTAB86DhYFeZ/lmNjp+WVR0SfLBtiKSWz'
    b'BjEZXR1IubofIdQsUw8KByL/bMsvqX+nK65V2n0yyX9Ke2yVMbbZztnI0UbojQyWbOcrYUEOuaJLk3tP35Dbvemjh+a/eZUflbhk'
    b'EYYp0SSDqyx+kyIJaIfuQgXV/cR1pKnjo9UgBuPLaKeZyiJ3bKHRV5kPNHe/nrqUEmXQPL1b2x6iXFWgLW3REtshKOxhzdu+nuwx'
    b'zmi2Lw1nsVqub2P657+YT4C4s0Kzv2sNP/3YbqsYmr2WoExmborQikfqBWTA90HbzJwTYQgprF3e1gYLX7Ezb/+tUfuSUrYbcUu1'
    b'dPvcxtEFbr9t7dGFhk7ChAaJ30ljCXMMdesVoO+633DJ0rIuyIPRbHwAn/+oKcoJNIFynCSZGn/Rdk7lpd+sEUGhauZQ2WPZ/4o5'
    b'b/ZLaOeyIToqBpGEUF1Z8iVwS7qhf9rubLyL1DK5nQEdIuP8PHUZNss2s4kt1/FbblKRsC97RUza/EaqohpjpvbIfvWljTUp3k20'
    b'P3qO/RPa32eZ1+DNFYMCCmjom81zTZMdexGkn4d8jdyEdpd2Vj74YZn7t1yF3bnaIl5vFgoewOoCEi1g/pr0kbLnsSg49he32nDe'
    b'FVK1YhCmdOnu84QbpyzZk9z9kWVyFK49vpmZp5onCz7HtauQfqMn63rNnBISeC5xZlXcun5n92dovWv8kZtr+h2MLDoF5vhzMmY4'
    b'MTi4VrX5w1fk+22oUkh8+M0OvXUlzXpgJHy9/UEh7GYpB6yjKqJrkhRPXb2ddljmeVId7JqS0lkq6snwbhFVa6cucSF77Rzjl12F'
    b'h110kAeS51C/YOPab6X5AnpX8cLFdpY1/pO7VlYeISIYqInEQ98TRP7VABFmaAjPK53T2Bdtp33srQ6zZjGfMwD94cuSEsO3+auL'
    b'cEd4rLddJxHmnhGhs2pFhWQwn3Q3l/0lfZEhOm18H9xjoBA3Dkts7cHeLaTbrv8zjq4EDtEr3bdYRKCK9sISofwr+1vNxD7S1lbw'
    b'wI/fGi/z8eHLCgmt0Kfy4b5waXMqVw8rJNycn9lw34hGe0C8eZZSWHMc6F8A7YGe2ESSESL4QzVNo/WEFEeWt06dzJJ7RDhRknix'
    b'MYUkFDkpEPsyobIJviwVS9vQBbf7rLLzeuxG3TKnVqvjVqVUP91bSkDfHAdHFhE9UE2gZ0zaUfYDzQj0sEPFAhcIqluk/21H6I+Q'
    b'EPPLXwEyS2Y0VOAxtGzCey6w5fLMpTDTlPEh+QaGhJ77JAwJxH1GcWWKYSuVKuj6s+fAz7visirqpFxPMkhkOc1UYtxxJUommEqC'
    b'IkdOdsBSzsTnz+ZvsBgdTyueVg5QeResdusMlY8QM1tnXdswNJ8Z1GjFz4MRV544W6jVjWmM+C+EYzmSJDSk/gpf2B4bCV9qHXEz'
    b'jl0no0BIOdxbu7lAFbqXOCXs8lbkDEe4YMtO7Dza7CVNgsWeoFM0bKXuxPgc8ux9kJ6ucUZ8aei7mALHf2oO7IG5z/PzdhN9WTrn'
    b'e1ECxBkqfaWe1qHSKlAjYGD7Grn3d16dF3hOung/UgYlQklBInODKG8p7leR84odMmoOkWV9RbJh4aBlYqgn1Ekmhor90kmh/QnN'
    b'sqAVcwb9THk4B2wx2gNvI48G64Y5T2+BD0UyyLSF6vDZ8rFPMNFDV5v5CRcQpdAPizREf3SDssGWgWXp28TWhArEo0Lzxb8/sK3k'
    b'LN8KHn/5UO4HLUMGzG5adaDjUXfKGtvfqlrMOV0UuKKA8U6nUvLgmHn89MjDSlYbNChVQTIvNuOUVcOn5FUHq5t1dvM29etg/W8n'
    b'My7z/yy7P+O6EQdg2FZ5UCCBcvozZuQUYULJ8ceeHStQHd/QmL8sfaK43/X3myh1kK79YBV7O5As9KVgegBAWLMrcMuBWrildEvN'
    b'4jNkAZ365uLpmX0pMTDnE+9njF9yPrRMyHWvOXTvniRFNiOjSQzTUwhpgZ67r9fB7RdTn7XhMPk3ot0Iz0PqF+PKPstRvlRWAVsN'
    b'o/V4wezaxd1w6zDPBc5UkIWP3fjlGRHGqI1hI12sMq4ASMsp0WJ9WOwLEdBBMSkIaKUtfbZZ1hQEACoEwxaf2gQRqhd80YKpWj0j'
    b'ZizwSuMYHbSRUE+gJ8P5mN4YGTc/reoXw2tYiOw4Dd27rlDHSQsyTLm353KTduYLkC8803SaOXlICa/XNt7DJe+v9PuwKMT5UhwR'
    b'r5Q7LE9HSfIoc+Edwl5zINzFe8OKW1LyDoDJy4QQFh9xm+CZFj+XqedHwlm2Qns1d2KiGFviwURDQOfFd2Vy+AD7+0uaDT+pbFum'
    b'xOdoSArIfIu462ep9BZEOFpPWD5wqdW78jYaQG2s7Q6kHNX1SboynHczRpEw9ZVIMMyLIKiKs44No1LdqlkVKhwlOJ0nG7KOSG+0'
    b'mkfv8Riq30tVOdcyRPJaaC5qW9oXRTfYx4juK/mtnqRjITHHzFRsw+TyYN7qRukKPBIrPOaIk919lGsqTV7URBQq7mCAGfO6JMWl'
    b'MSNB/hpyHwJ18fybDZJ0lg7FD0Ha68SK1/ToDdsDVR4hHW0Tv2GgHRMvNjaFXQ2y91nbiS5np8XKrTIQD/7u6jrKj424mOXwtLFj'
    b'sJ6wS0AyI0IOYO9ajjm0pv+n+TQ97MVtQ/yz9J+XYLoHOL1oUPgweJm0lf41fqPji2w3AzvtdMwR8RZRitkBQTt9CRORTl5iPcoV'
    b'Dpw05++nV8plQgOznl7TUBVKuKjKQ6Q96xLKwPB+FWfUvVB7/XWZIDiYVfpJF3P/gs+B3d7ZgWZlKlnHca1czEBuv+6cEk0uAUrk'
    b'qJsfG5Qqs1DZ1mXTzcTg+IJpPY+BBYGw6iNCfBcsrDL1bFQ+C7LDFWb9fnq8ILZl7YsHKz0spe+/Qn5fCCoBVyaeTP9MV3XWai6e'
    b'p2/6Kl59+wqMkrd3M7BDTXJfKRKmHHHI9lQLbMIx+je21JYSKYVuR0PKrjZpkAXlZ2fKRUQRX/xKcpOYuyDMWTvFTRD0ZL+ezgDW'
    b'GuXjpi9xC9/cz7ZQsJDcXh9qYkUYVZ1hYse+7qngLersDSgAcAbdE8Klpn6VETu07rdHwplZaQjZzsnqYm0N3hs80/xylHaGCsuL'
    b'4THYLDX+16p2LGhGhp80B1XbgAKb4MPIo/v6Tp8HyjxRzbefi+iLICUrGPOj3WQtn4gCVLtyS2/I9UtD3fXG6PZP815aPbiSkONl'
    b'ukO3HtW7Y68pf6vOpazn9NkU7YZqrCbSPqyJ+6b9U1Fxi0CqqhpsZ5n0TmKNkMo+e7hGeKrjh+FBjaJxpyJF+zdx/xBEOVSl5N1A'
    b'ZgrHH/pQLYODmjeaEXXes59d94/kJs6soLvAsreKqUMSV4Tgjdwni7NqxSIf2vxABfjnb+iY9/FRS0HAOsWkqnrPKK7ipafR6ulz'
    b'e0BjgllrIk90BQAHG0wXe/rTdbtw/PCbgTEFiSQLzb9uKQhgFwiieO+dt6Q7EHW/kV5XfD2v6LNBQ+iytJG2eAWvqQRQ4Gxt42Hi'
    b'oPQXxSXv+DFRoE2yIG2JtK1zdQwKYKLVGLZPXLh+bcbrdJoLdLMa0VxzWh+QYGMMS02JDC/2kO3H2lXes2zHDKfWsRfRU3WeNIYw'
    b'Ki2Q3C8WKbM4VucEeedPRtLgWDrtT7jBAtGa+AIrkb7ToEC2z/HIfwrcyxw+a6MQMYSGY2Ig6AhESf0pSSTsmq1Kbh4LdN4/3NRb'
    b'1rW/szGRYEOVnJxpcJ1OhJcjQ/8xKjk16SN6Z1Ik661fdEVsTeRTo0+BAQlvVK1a9Xjlv66Ly6Pprxz+bq86A/9KPnpmRFSd721s'
    b'IojzseOsyQN5Yk1TjUG2sNGU3kgUu2v2IaGE3MCJNl28yZ7l7aF4S/E8hLLq3y1YV3EZmV5+/qYh7dtRGTyDKZqsguVknkahHTtD'
    b'Sr5j/XpL4UV9EdtQc7fovOJQYrJo0RXnsCjzXAPR3LSgLZBmx++pg67fykepvcuDRwlmz3CfNxog5p4nabHoUF0GMineMhb+MqZm'
    b'8kIb9/iGEtu2oXXaGWkyWTKLuO0j/6OrkC/zSkoMW9FThDjHh4Vjk1Zhkl1NUsouj3vox3g018QCL3WT9gJOMQ+s7I3olAwY+qaa'
    b'2qYsTm2FPX2VsCPKc8vExQ9L54GjFb3M/WECt6LmMpiJdRC2LbJQ+xrXkb5s0/WSDRWZDEtMfw7OD2sZVUL6WvFfv+etvm63Hvde'
    b'jpnqY+GBKDOcpp6P1lgBlR7zcn9UnffffBUKrX0a6sQjvZoG2MHG8TSyA0OOqn47QqXqc1k7MYFIEbSfELNBNGJrO010g+o3gtvv'
    b'Bej3TLRlH5IJw2o/bYyeg4MJF2oi5bTpAHHVtE9meR0lEYajUEE3G+JOnKS4kh1EFwi4uc2MJ8Jgdqa1Z5U1FIwkGREjmbMaJxcy'
    b'EgbbHLoYEX56pRDYiiGubeioKm+gdwgf+hNcTHC2JiJB4neolpSLwdZ2UOqn83zzEm7KgjYaYwb67dal6h15dbYdbohkBnYKmdVz'
    b'nvjCO942BSbPkMTGUDj3ncsCzwC7feGwOcNnSBqH5czTcJvXSctwtLYU5/dzspvpzNMWE5G0ZLE1Y1wr4xfKBc7kDCKCdgdXPIk1'
    b'fesccTF8n4ztoVcHxDHjoBkHPeSYFs5MSKOTejqZzjtNrCAHBe/1n7YojhJq+tGQM68+hfaBw74LPViVvlJyDuEEqJ7PRiozOWkH'
    b'+Lc0Kii2YXG/pXtRolZLec6k1xuRZup+H88+IR64MuMPJ/E2knxPd6YzQe4rrExQ6wgY8yxR+Un3cu1gA1s7sByQkhqSMK04sJRP'
    b'/w7VJUdq0cf/l2B0VAiIqbaaxaczediafUw30dsXmhyuyyq13Hb06zCD6xPy0y/Ito2/ZnHxugOJkiMXrAbLhM5ab5pP1t2PkVPG'
    b'x1bShXoqqZxZvSFy8OSt/f6Eb0b+Nb9bZEnlrrK3HddRjt4BLNbPhCgVDQLklUbNn1Fomax2YT7pCaKECHSkpRaWBqZcJSobUNR9'
    b'3+R/O+Xcy+T/GYAJtC3pvz/scPEwMGSg0IzfZ1UjDsM4Fs1gq1lrogkgT7sa6rWvXDXuV0qfRUIE9MO3zFx7OLh0P9osxYHak96L'
    b'xuhEyq20yBwPimcco8SHlVY4n1y1lykH1WBL6Wh52H7GD1057qAM6HEbK76bXgkbyUgIdgn9W9OyNhGyZKnPGwXofIWS5O1ms+cf'
    b'TfLv9yib1etWsaoanmHJMhJ7tEzb5oUPlAvKrYFbCNUk6P+hNVUdbbJcjCj1tEP0px+4Ohhzcxia1/5gFsFlye/WUxM6QQXkCGoz'
    b'wpT4CgYtCDSIITIG/xDqZgMyNg/BjhCKtu5G3+16qf/JO4WIs6ApFr079U6fbzIQso5x0RDeHhtLsFP/PhMbsCfn/BJOSrzYquCZ'
    b'GoUnzx9Rsu2IQ/2Gh6XYPIfQY0dOyHeZr7cV08tteZXHG/IJ63SEbLRNRaKvL3ShSzo+Fy6izIWmcNTioihngC+KvubragHaz5JL'
    b'3B91XmMsMLK3KaWcZEJ/87kCWILZgcRs1/W3zz/Ciy3GA0x8OQJMPA28tNL31UjE5EjFxPTkAPuWMgwBLR1pdMzNjd+mplSOApXL'
    b'O87+MZwZ03jHo9+wV31E3vQSUB/+9lxzL9s3Noo/bFzgXJunui8HIx44v5DBSQTawCYABrVEgXE+1UP/zs9EW95/X+YxXGfipLWd'
    b'JdE0YyZjrwsC5fkP+DzErNPOOrcnEcJttsbatHUbT+MIsYXPOzh/TPcXAS7lpVchms3insAo2lvD2WGtEiRJVfauOB97ziqQGbf9'
    b'qiKbgD1GamaEpIyM2CnVi5cdhQeTA5cTtdS6EnAy35yB9TS0tz0WVF7uFVnKLgkObbFWI6vn1B4GGZXQKE4N+3choP2BTfcp0/Rr'
    b'NSiUKFcR2QyibTU10ndvPWqaJk0CTkA0BCfEZWF66nJEo2im7EJWETJcqzqLqg/vZ5pmsMDHk/F4f9ChvZN1FF8wVY9Lt1vsdpqJ'
    b'HvfhgnwJvTRqx5NsTtXdtWz5+3yWbLijhsdvUlmR+ijLueebYv78o7TwLgaaR0ZKDrFAGqeGFAGV1VJiNKvfBZP0PJELK04BdA5l'
    b'wu1Htuq6TvZ2ORafnIXCxw/+/Wz5S09afNlzqtncDw4S6mIJEpTglGC805++LOQmn39HmBDv0Z/m+dEHeYX3rvEN7iV73jKtc52i'
    b'nUHUbAmeiufXURPs9RRosvAWGzRhbISucYGobVL6dAKJ2811SgZr5vCxH2qWuumMiJ70BpPKTahhQru4dL73UdpHU6zdMFYv1Fn8'
    b'vUgHCpyrsr5MiWZmPAXMykmw/eokoW/dYIcl4MK1mc8pcMVEweTBSK+dVfrDlEseeGCDXIwnKH5MqJkp4GWUWBI1iJcixtasHFhR'
    b'0yT8hqdogORtKLEcJa4h6xeWyCMHDGk9jcOM+54fp7zBgXXzNn+a+240dX0N7w1eeNA/LVpO4kOOqoNGE8HrFjv96Un+oDaul7yO'
    b'0v758vOoeOJn9SjVeF6PRvOmGQ74XSl4R8FFran48D/Ole9ytouq8xbLM4F1RZ2gBFaLwCGesxj/pDpC+8x+WlTQPcG6CPkdOTJU'
    b'M04JS3qFkgGs5JKngGAdOvyErifZdZVBxKeL8ji1zWVtpWFuwVb3v69eLMhjMriLch7zKLTo6fqgkEaBEipk94mxIz3gBi2tBa81'
    b'aQTsCIzFGYQ3EDl27msGr1Z5aS0I3o66SdGx2V8+U2SBvJ0tBUdqXHmLoPFbIRmGOl/bBjjNQsgjMNGPscrIkBkl1VaUZSCK32hY'
    b'kiZZe0nfkZHGMcFJBh/gjinA2JxqRTiQatOmuoDQhGS8GwEvZS0rsaeY+U77NdCDz7bhk5jcZ2dci+AYhcw6GGEWQZpBFW15DcPl'
    b'vNVbXOl2PAYXeePNoMCiRPiBA7FTm1v2CMmwI1t0te/vYoA1ps7wQh2pw0UOGx2psQDnIgC5dTFJceqZoyBHsiVC2N7qvLaJmaf8'
    b'vl6gfkygBWkC/EAnjNAN+VeyryGT44dk+Z1VjEwkLOkcpKzkM/3bGsQVcemP05QIOMnxPHjzun4XUqWeXcsiEyv0+PpiYMwTwmUe'
    b'rZAH2EwEySMi32TgnGmGeUeB11ueqieciEy0qRSpLP1y9dIkBQRhYnzhjsQunLvmCpYGHRnpmiqMHhmVgj4o/jsL5RDMzcvAVzNd'
    b'lh2dXyetddYgNj39l/yr6SDDp1AGMkhiQQFZ2ewMEwV5jhISXDAI5MOj1VM4Oh0rpYbK4ZjhfMhfvYLMZPigRgk3jSsne0RN59mN'
    b'hLPvCOF8zbGjDrezguZ4EqMsex3kLl47QROMXOXut+F9jCXfJIbRPOM6cVDoUMRF7fewKjNZMHsECk4WSY93Bcc7h2kn1ets8PFZ'
    b'Wiba5PEis57iMHXEEVj+E10kfVPuC73En4mwTCmiZUBCBUJ/KzjB+QAEcf6O0GL4DixQIC91Xv0+Pg2BIhRPUjzFC87lOW2OvZBS'
    b'IfvMwdD+y3GPKuVTBqx1Hqp7dyQFuIYE2UVedFwl1wE5WzYP4JXV+XxjQXFbHjKrE5PWbFaxb0/PJ8GUKjrihlpMiSk/ebSOQjbs'
    b'T1T10QEPYl8/39nns1ZgBuieEuxXNDqnWsem+qSaB08npjcjkMtNt2Un1U+X/52sDnAM7AJ8bo9q8x/WqR79FVUjg5dtunnT52os'
    b'3Yev7qdFEKeMrsnzFH8JvDAddFAzpsDkvhMWs5DNriHBi4k0tKRQo0EFXYaukmYe5BFNIyCzARQbqB4kTxOryb7fobIdiHrBckcQ'
    b'3cEUq5t+uwhvMUD5wVlVn8XsmcV6nIN3AMy9jNWaJQ+5Yl8aUx5WDB+f79SzOM83YAU+3kr0UPWZyT/RdRScOd7V0PaA1P4OZqAm'
    b'7/PfraVYQ3OYqGUyh7WLvSmvmWSDY3dIXiIt+D6vdmffIxVw9zuX3nx7GFCoZ0iu1Tvatsw2yV3YxrO27kHkpT1kgoRcYfehBiPg'
    b'p+GGSbxTabGbMEjAHRI3Ev3lmmvZMDE+rEq2ncuaptQqafi5WEb9cby+++77LraKUzIeUzGpQIV+ZAFOgY4+8kQB2cvJ71dBRArD'
    b'izJVyMC13oOkfE2vlF8XHsePGq/a2TVHsEeCfKbtyC/D/mGjLNrCcCu/g8ME+uKpu9CGTBJMecMscyebNypEoathGU97LGM/uh7T'
    b'wb+Kshvi5U8M1M60EgRaVGzuEwJPptuoabvfSmN9JUg+70XypVVXNtGFn0FYU1FlJclslzo0CJQQ0qfJpcLh/g5Mpw85dyINOTsR'
    b'hknfpU264GIh2Wwnu+8CP5bHcag1XPDCCZ7+hYXworrKmdNnnaO/PXI+UMvC7RBXUdnrpQ4/Gj/xGV9ZI/7goOorEl2vWtVyUwJ/'
    b'WO9s6XOYCQzxn71ZWCpWgqn7LsaGEELVstOdVo+cXye8sXnbI3W+sWVp1nO+4KtnKfN5lks83yWLePfFnLwGwemzwNcVw8PyGKza'
    b'/Jfp5jI2jZi6o09j51HuIlGCMB/CGkAFBOPl2ait8mSbcBgOg2EloYt5MOnN/hkXdHvtKqj5ZjVauDsuPeeoomO2AxynOXC/iSMl'
    b'l+Hv0y70857SO821FqcSmCRdE31Qju3gcSHuZ++Pu86+0tm6DGs4KkLsmTfp6tdgvwh6bAx6SOEW2pqt05Mms8e1kiA1+s87tUrB'
    b'0iPDftjH4sXu4KFWqo+qAx8i89059XJUDeqDzpVqVkS89Zt0tCrDc4+Y7+6aEvSONftDPwOuG7oJVVSaa0ITkqw1M+NPhb0G/lz/'
    b'RwdF5+Na8vA6lGVL6cn74obfWD2a+KEW8WOa0YAcFYJoueuwxN+DMIfH9JJxpunQolP8ngMreB+I7ZcqNVVyWj4AeTHviXDHBwyC'
    b'c5sv8xHZZj15S8w7QHRo/Rw6FVcLi6StgEo+xy1TTUwJu1ZHfunyt/D/93ucIdDkm/UJ/Jvn41KiAFWIB56I4tlyy7NWoBwHhUJ/'
    b'TGMZm4gxSZlmmHnxfkRUgVcsTkNIGhrtm7hYKx899d3JdiSB89Jt3FN7P8RYXmznIlWYvuVBawjwISx/xchMlQRLeKTDnzBuYYxr'
    b'O2WKvoGjR9UiXfTYB/hl5lv2rWQ8P5RVPyR+fmXSbx378rPkvWKxuUygCJZOfFyqNu6M1IAh4cdHEtUJBhqxXlcz4M62bllgU81+'
    b'j7jxoLMhvf7TJJL8sEQiTyoiBZzo0uN0cXXph7hSBUSDtOQZkoaQkTLUWfKLLoYORo/YLQ34lvKC/mLIoL22yJ0b/hC8vpjVfCRu'
    b'P7yJl22wzfYKmrbEcqVemz2V+jupg4zhf7alH+iBjGmt2YntpuhqIScXX2hPPWpNiV2n3TGRBEhuPoaxUHKOIm0SmUlWpN8NOHR4'
    b'N0cyxYy042MQPOuHVX/z9nWIWnCESxOueDeWtLUezwkJsc8s1+4WALU3hhyg7xDtKALsvwO84KzOHFEVwobKWI45fpDt6G2R8Qp3'
    b'M4HoymuqZj+LWrtKMrUI+iZQ2T1Uc1Of3FTHjhOM/wrZFujHxVDDB3T1On5RaXiBIg/7ePtX/IG+XNn4P43SqbCxN6EUOvuLl+8b'
    b'7cb6U4rS2sNzTKk7OxAzPKq9VnHFhhPVGehGVkoRvboLA/ZzQKTUx1rQp2tk3Ob4YQOC9W5JQffjP5musx450tGfUB+KwiA5hwpP'
    b'qy6ae4sp5DUAQM1PngucNmsTY8JfIXJhoU+iae272x9h853inK11t+cTVWKZ9kpQ9FNDSBmCICM5Xi8b/Lsrt2l9QXupXjX253oL'
    b'Aynfsh5rHCa9uFcxqJWg+XRtMrgBaedFfS4DszQYao5gNGZa3DiljcdnI80lQx32+usmpi02PE9b6Bm8qiVA7sA/rQvl6B8hy6VO'
    b'wsigJlelj/XuF4px1XobXvNrlzGx4eD+gtG9PVngIobV/K/BMrbjwJCHxz5B0fftX4Io/tO2mrms02q77zmLTM5jMBZx+So36Ndm'
    b'LE2cl5lN2pOLOFoY4bZHL8jSS5lkEvDLEZ94T+vU6883fLm5zStuiG8fxKmq6vtj4/mgCUtCQh7L7/dR8SeRTu/f5ufPA9ibL3pe'
    b'0GQmYSxUqETMa8F6TBjvtBrEzBLPsT4TGN7yP2W3b3jN82CkWQTJDm8Rv5UlIPS+HPvNYCCD9/x+n8TqQ3uiIBE2Ks2N91yI0qAF'
    b'tCEEsHs+32+a1l3I+JZBN1d0EBTEsVD6wb5Qb+qzft3Ji0P0MFqpdYX6JWkU2lMNdYNvqAPPG8OAZDyPvrmrSdQIMkdGOgp/5FB4'
    b'0mCFxpHd1NAv037Vjr7SFxtnPQlyRXmTIRG/YGjLYJX8caiiWPHXRNi/48qK24wQhhqdddPU1ZbDaeBsOxddrXvLL/go7j0JSBxt'
    b'sGCazJALLzVVFqj75fJWpQkxHntZujNDp3bciZNY0DXz6inmi8QGDAwEqpGruLw9ZsJCMHQF3ebLaIZU5VOlBj6gEPrS0zf5Tnsc'
    b'SmSBCFM1Kgcz+CvB2ZhGBgf/ET5gLqOfLJgV4dR+ZIRleMrFkBC8UXFmwoAKmgl5eGKcGf53eWR+MKKHjQFLwsD1JJsNY5HBSLDJ'
    b'pGp/B2Mj+AN/puKtIgl+wE4sYAKh5+QdOdcyquxOOMk3mzVzvNlEvfdknFu2TFEsqSlqoqbdln2tt0qW7P4H/MA6bGa4jyC+88pi'
    b'61qpgCTRVn+DvDjWpIb3o9YQi6UaNDQXfp/4LWlOxtNX3Q2CEuN6klIRQ+MWnI+kwalHubkZ78reQzE8Nru/GibBz1H8OAOrMpUG'
    b'O09FyTBGXYVZgi8iZGx/TBSjwjD1jf0ZOpyeauaoPfs/pwp98MfpdBZY4skK54Q0S48DaSmv3gjcQeLwUuycQ4NrQZXL+k+NU365'
    b'nIVKTPfvKsqs82rW7zdOI19Za9eiPxyWzA5Uj23S0pUIn475pOXIgPN5EWt5NlLnWWuINI8CGhr2E8p7JDzqfWv7KiVCT9RKAmH7'
    b'g0H1WTFeIt9/QIUbmLtoi4N4VVvuBwrSAdKeWs0h0x3xXjLVYs2qH4y0wHuK5ZonC359m9c6CZ6O/zeNPA5kZ4ZpdO/SuZ+JKzln'
    b'RQW1IRCH+wh5jc8lAjzGAit4kso7EXaBKEL/NGli2kneyqChQz9BaWoXq70TrL/dV5W68tx2lWoIj39vag/i23kL6t6O692hmqRA'
    b'qw6MGUa29hZPgpPadylQcgRg4APgkg/a0bQc/lyPDh/VtWWePrzqBj/HvK9daZu+rF7xEQSeLojm4u74vn3bc+RQOog9WxYt28jH'
    b'0Qgc/05J22py/Hwg5V2z0vlKLxpwv+G9lUb5NPPr65pDbMuoR5GPYzZfU40tH4vkLSt2fbI0EtLl1edcB3RrJkOeKa9GBybMSXwp'
    b'YPvKpPZPD+MHa7jooK39vwaXW0GvW6IEXK+n86JvS7lbb1Nvp1LT86KvfOKmelcOvQc/Iyhc1u5S39/eV28eBc+dOLq47prs50qm'
    b'6GgrHnG0InyOP89EugRdZ5bPbU6piQ0Xh0u1qqgJy2IB7iL5//5dVANu0FGAahJtPApr+R/G5GfADz/KWBR6xMmnvhvRVY8GOLIx'
    b'wA1wSyrDbVx2BGM3HTgGP9EHjUfDgG8Igi8J2OcHEnJL3dnWEQf40F6Rhb1317bevFAM/LU99AYyvj9DGC+XdQ8iFohEnWMLj5HE'
    b'fO/0+OGmvA3S2sTwKFjkcewTsrU19/Sn0I/5LQVwq0Pzv8NjKCr6/lZ9qHVnzq7Gp4UWn+o4cByjDws6vn/jtvugz5pLj3D4n6H0'
    b'F6FmVBActx+32+WMF9llmBLCkCP1esmXoafvtcGvx8l3XWpvrNRHIavnv4p/gmUtCFxQQTUVP66cHhZbugeB3ecCjL+lPc6yIoeh'
    b'ZzZYaJY42twUrxYInD9/5K1wQkZUEDQlOR3SHIeA0TWuoDUVLYgiBvGGQ31JXw6Z+G5Zzmv4umAxcdMDhr4cJGl/dEQ7COgn7oN3'
    b'TuN+tRlvwunNt5TsFNyzNYhMtmwGdk59ZChKmVGYAkyQC9LwRftBgaAZkHiNlZ1/Ccc0f4KGlIXyc2XOopeEyzSWSZIa3u1ARh8R'
    b'Kiw4GRyt4sah2AzUS3mackI8jGpAmEn/YKIocUkIe3ANTqBd72+F466dOdnsYrayOGs6aDdWzxsuSnmJrHbFSf7wtjXxve5wmbzv'
    b'osOzDo7MKjrEa9wo0MWn1k5FL80Cfz7yURCAxhpaHWtHvqA/N9y7qp4CG9Pzzq8KaeE26+jJ//o19tftEa1mCtaIxnAOWvS4Vxma'
    b'SVqtONNzq2pyrwQ7Nyj760KayH8GPXFwEryUNCh3OR+jG61DInu1hTvBVsv2KkdGTOhUM7YuSYFI1DZjoFSG/CORUgzI6YtpRTxg'
    b'xQ9PhkE+Ut5+QHpACQ0tJbnmBpa4iiyQle1Ji4ZwTM4viW/PLvuSTy/kU8gvSou0mcRWrCE+jcQz9Y3msz/p/9sXsw7dArkxVAWF'
    b'Ab2adI3CnPhCVoAxyBI7BDlKeXSW487uZ8iD1rvpZbkMJWUS5GeROEgABWTPiKeZdjI/gYs6S4/1Xl/T8KjyJdvXoLPXAd0y9f87'
    b'kWmauRRUluyc9zcx+3E7OPcY7NzijeO0u5NWcbzslqu6Mb5HF208gNyPOJE9fMCwkGHvOvMuDXkYzVxOkbv5bJxhRTGVUnWlVONH'
    b'2UCJH3kFidvlEg1mW+L6CrGYFb9WBEFf05Y2ZCJMWo/vtiNZuC7kysxfKfNRZ5FSZPE9rsOXHtpcvA78PkfyTerJYcrmJHuThXs2'
    b'IYy+3JTvtaqyHP7/8ITrtMP8i6OExN9GM+AIuSlrMBZ4eoMbmGCCkfB9o0AFIcSKHTKn/VD3WyG55iVnRwU5fPjXwwwAHq5zRSPc'
    b'Dn6v3xylJArSceHmAkP99UBfP7zOyn/zD3Rx7dORbo+CsH827locDWVSCrwU/OhHR9vpxTQPWLI8ilh39KG9FyAMOA1JZmbds0yC'
    b'ReawR7mEoKH71yorxcPVBICYvESscMM3arv5c+s++ICND35dFn5kBsqc6FeHEwa8zuJdjQjEfozXbl2hGNX+N43umkwT9aiyFiqE'
    b'+eToUroFhxmVveoGb4Q4DRblDSqDnSaDhP+WiFsDJswHg/2Bssltd2gq2h0iW0W2wxU2bsLqq8XJDOL4Ia0zTjzEpELmInQzAhtc'
    b'Q20MC8/I5manz7VgLHaAgCKK9FrzC08XtUyIWZJDIePo+sUh8j+zr8Wo+hxlEN2q9eoG4inWq8far69jLyDJ0Adk4Cblm1UrhiUN'
    b'IQC3KlKg8KZ6Z280n/qPIhn5lyYCQI4C4wulRz5ChwRf2bhG8iMX2f3TvxWotEPVOFkP87BhD3SzGcz/UPi3ViE1ZQCF6GV1LPqA'
    b'qrfiz9+Xrsi/gHxbAY2zwHHrG2rKM2ZrKbHOE00yyOUUwqiF6cWoCpIt48GuxlPyLz52qP8sAqL6yPqwO1QCO6meA+LfF7Idb4OL'
    b'D+zVp9asKsZ3K2DR4d4GDuub43+omFUx4DtGMxHyW3yyLEVPBqhorN+4y32aKRTBljxHCpOQ5T0o4zHwwgfsInJY4QOEQ+IeIFEU'
    b'AYYv7vBB/VMgFYKdlq/Y/J8sfld1zmp26n2tT9FOjqGDrp8sXZXwzVHEiyH0b9Z2E4qpn8oYUKFfCvsviCMslEwSL2HKLrWCFk4R'
    b'ES7r1DafiOc/kXlH92m24TpDPAnOkfYsWYeVry89F+ZWr2djxOuIErBWtzW/5gtlttprty/Ik+UHTLWfWWaHWd59//8tCoPTz4cG'
    b'3+e4UorCEIhF3BF33nsCWA1VbYm86vxxpdnz1rIZpEqf7sYfa1vURfMxcxpSEhLyHugxesEpjlSjkEkWul79/s9sSwkchymg3uZy'
    b'REi+G6UzNTjaLvqlRm6E9yPEzE33ODri0BN3LicRH6DNZGqLvmPGB9zvK9DU+akHNCD5XwXKkC7HnLleDOg9I5pC9Dqgezx3Ffes'
    b'vRI7ATSgOxEFAd88Wso4j7U0WE+pxxo/afrLy5xpNw4EPLLzlG1KMFliSdqeXGZwFv2G9vz/H7cr4Fdv4/sKaLujM1DHVd3Vdquc'
    b'CYgQ2/t5XumAFrItIXZQoiKnF7DyUQEJ88jRSDcpa/a4vBLACz5mbRoeBDI7LfGIiNKwgvJfhUj4r+J+Ws8XRh1Rgmiy+mr2iQmN'
    b'cEbhyrWPSvW//dBwVVqyQ5Kbg7LOK6WniQjXpEu14xCexPeXevDgKgzNk4O2AOBnWXrnGdDI0/3XOSRtoGdgBwQJmWqTBCz8/O1P'
    b'OW7bTJr0paBKHfExbJlqXoTiQlwRg37/qc5Hq1TAVzbiO78vV1B7k25/dMmjK8OwMPrsvLdR7IFW4GsKxvjQopMZfiSkPBNyWxkg'
    b'XH3rd3O4iGkxBr3+vPBNZmDP8OAqDKuU75Raqix6ti1N8qW0usFM9JzUsB239m9lObOyCsTcpUtWMsyKs2tPhMGJ/5VW9ffLDk2B'
    b'DAdsL3CNJW2dwYBRJrholz0fLrlDN0KeEp1D4FnlAKbVuOT1zXXkwBcSPbrOJh6yT+v/RoZVP3uCrxGXbCMnVMmVzNKg/V/NQfuw'
    b'HQBld1+5Q+nTX29PJxdX3OmbZPq7q3mso/Hz0RCOv3yZ+0psRNVwxmiCUuBQNU9KRTqYpRxJd7Hw6XPrdcKMyBgM8P/qDITiRrok'
    b'5EXR8f3s9U3xIMBHIobvTzAqfG+pgWT6su41aaSQp/4fOoPHtNFOnSrp3M3HffSZ63XX7L48vP/rP6hLgGR080VaUHCh4QHcnu8f'
    b'sut6Z9/k0hNaT+m9dhe7YvCDb6n5bwjKdRlS8i4amYc7YmBiTSjTkdT/+L7BTpZ0yA4hmbixgyfEu49Z0ovqLZALSDxTCajYql1D'
    b'LKik5/YtW/LUdBmmkhdL96IkZdFOOzrRk9snSmEHh/hl3JahIoGkTf1v3zOfZmNyVV/ngrkAr4W13au/y9ylP+ZA8keRzQ+tw8aX'
    b'A9QFRaejvlB8Pn4vtbunMyQn9keDSJPcPjfNCdYM3Sk48a7Lw+yMzM97Ezx5+DPsEptC0dB1vHppCXpo+iiWlPFuwPQBvJzrRwE9'
    b'wZFxsFM/QjrOn38G30XWsm49DvqbvKqGY4chDL30/VgECxr+p6+wIP88XphnUOZ6jn++OX1oefDfD5+4V/ZnwFFHESS/63yl9nu7'
    b'sJGx0/MP8RZ0Vim+luqOY1SZw8g9QrMeoNpN4UHKyhZw/kZjrhHX2pH+rmCy3UymyII2W4WgARguz/Tq2BQ1HjN7cDpqhNfcCnQ3'
    b'B7d5nMSUlDg/bzynvE8W+Ke8E3BHs7GkGyr/51/cQuVMXjdShelVuzVW4PNOfsfBwKDlgOdvnXpVIW+1gOUZTImX2NxZ64f1TpOv'
    b'OupEiWp7vzm013lMJcP0r8WYOLp8FXC5qO2/zwFVCxYpaTFo+I0G5baZ73teBlkobRAtiqJxAHA1C/WdBOO/Abns0HWGcKLZ+Nc4'
    b'9xBh7gsMCSgSM1nBvCOG4VAzxBqHxH/JRGzDDUe9sN6dhHFEOr4SlA8FZV+kWvNruqjXxd0GJKDMl8oWEh5XbHnm759r37ywATEf'
    b'ncdkVoSMB2i2B+zgFPwO/p5qZWGljkazvtJn2jEza1zE6Wr++27b7zKjhpTtjtd607YfngsnueVZY1Ovy95zn1GLAvOLgYTv8mIA'
    b'Q6jTs4S+WJPZ6krRByviP5L9x3QECJLmG48ShNDDQQt3Bc2tNOyfsnbgs4vnQaT37Sc4k4JrI9EG2uOOFCmq0G/ojAXEb9eL2y83'
    b'Dej6ylF2bfbpShqjP7BAt/hYUkBMqH4wpubuSzk0EiwqFloyR2fqhU9/qWDf0GTjRUvkAHluBQKeWQC2IycL7dNarL8fOQFraD68'
    b'jEKEuFTb5xUajAPv4dNeG/SPLib+T9LyCEl7pZRERg6N8xIA3u9QwUj3q7L89PlduhomNOqPvvlro67FGpOcabpjKyxxhiGggplQ'
    b'Q6/BXN0655bY06ysqe5L5ZM34xSzURSix0ybLD6gEYFDAx9ARimy4ohe4OikB1Xr+72RubHffzTVhumwSFAlejIEpc7pWapBEhT3'
    b'pIUY4J0/ur0R6b6A7ry4R1RAOshg0ctB3B+t82Foi/8dNGAH6AdUQ4NromvbJ9kZTOESFusV6uybHufNc8/ZSWbJmVrJbvuTAWQV'
    b'hheEWXl3qz3Q+WJ6Z/sz2AFBNx9xvuq/4RfRJxM0oHpzxe6paJg3q9/ri6Js/LLo1s+8L6yyf4rx4mpq0IlC3TvqIKcrCFcRU7zs'
    b'Rh9L0BCSxvOfnHsAc4n1GXHcbP3KNdxclGS37ufizx2+uzlrjiXoEz+BHdN5N/jSCBhx29EglWQgO1de2ANzRCke3qFN+yqVmnYS'
    b'wZYruZVHCVvlB2P0/zuR4QO2tgNfqgi7XVmng389DaM+4sDBZ9fN6hUoD5PdCZNB2mqyW6+K8lGDFE4GVzzPwSlqkDpJtXTtxMIN'
    b'ybVhGACM6RXUh8kTMn7Yl+N/Bp8ZmIE07n6u3ahCLY4mAlWsBHwKkKRIfNd50qx3tCyF2684tbd7IXdo4yrslgbW1pUfZAU/dEJK'
    b'zPdjc4xUWI3+LYak/w8rVBCiK8dvZKbBNFra9RQb6LymDjdMQLBOXLOESTIqm/2DQdhenuotonbIEn4F0rynCv4F5WiMePHsfPRV'
    b'frnQ2MQRH1vJLqFD2f+VEH1dvwEh3O6Cbx3CWfSb8aitG/w9zOdE/oh5hQIB9bkMRQ/bLxRFePygfU1HWy7MvJayYEJ+RpmEz0UO'
    b'qXmTxJU34X+/DR5ED2rpq9sxks+Mst3OVljToG3N0UKcKxWuhaRBa+MecxodtoUOscDw7YVkpKalyPOdPC15xZjxaP0fULCdbXeO'
    b'BbgAhL5XM8VklYW5kuH1Ga7Oss6hChqPSzwbEyARC2rgZimT5N7Zp/GuOBbYHuuvoctvejb92MwVnj2T3SEhD6uVwcayVhWhhxTv'
    b'x3lsLL6ekefOBZQyT4dDsSTh5Z8ifciFdV2OidGa3wkGDfmJZ8e4pOi/40qiLLKQReV7Wv2554GDg6PAilOxN66NBqh3g/RcoDUx'
    b'e8oLqGebmWtwRxaP2VN2xMt39ZvgHdGcAO0YyhIe0/b+/vrRvCyAv/8UTQ27PWd+6Ma3fOflob+5xVN9uvuEYlEkivMqcdOITJ2z'
    b'P/UCSs6/i1fsncDlghdxLwWPQTHzRC8OzToLaAeQpfWapfVqINhwt68+J+3fzsqFxHWXePFMHNSX18YBHJSXVhBImGtXf/cJ3PXb'
    b'YclXz7xn50yKV7YyoxC14y8u5jvNLWE0D/wcGTmAJRfJ4zEKmVq3N8HDOZ/FsqT79bsDEhMEhJ/oR51ZMQASILfPJGtlAYmf3n+o'
    b'NkdSPCFhMt7+q28A5r27HCKUxzCmWixKYLrmXhXa5FvP/6pX0baiSuRITYD67dqj46ERAPDXBk3jy3UsrfgBH2IBqLoTPbm73dua'
    b't2J8Y0eTFxVNn9TtsyJHz3LhtZYUFEcsEkFBNHRbOIObxN1DVau0AIzIkIeTxi8EuPp6E5gg31ysagbvPIdnpdfGuOjy929qadmj'
    b'zxGN2sDRZFs2wl83v/waSYTYDHMmWkHTF4ejaumpWikQhJg218eIOM1S9FSKaK8DOqFFhVYrKyVsQs6yrtLqJ47lXabXzDjxfn+/'
    b'4KmnQCty8Ur+TyZ++sM1/a5XoGkJBlTzAyfC2SUY7XYlvuR58s83GaraYaM7n/wGV6E/F9gS2iQBiR2fsQSIiHZRBMSbfYHn+/XD'
    b'bdd0TLdo73DFjTOfQ80nDQof0qja/jMU5GcjbmXcLz5rdU3XbTNXZMX6zAHEsGtXx8PRUyjajTj78jjrJdX6+5LA4EeEy96NHVgn'
    b'l9Qf/Xkg7Swu3oIw3SJtwIX1V7y3wpwf/1Rxy2uwSp8QKuLSSVlhaocVdqn2NsLnr5WprXjLnWT3MUwirjZc3qNzhIY4OYewHPbt'
    b'kCNaVSWdS3j5bo6zGEwGD4hypucZqTzqHEo3CTxChz3zG9i8izd8tDB4jloj+lDIDFUSmQI5YGRljeSQf1Iklk/zagUtqVGw0FhK'
    b'5fH2DGazxzTNCqC9UBRx3PxKU3+0dDfBInti5cbMJcbwwEIjr2+rjYTj2/R8kl79nW1dSHPdIMe3wQ65rK/bQe1Fld+lJZV8eI/+'
    b'iit7xU5riW0WLiqCKbhwybO8PoCpJMvZ+aC1n+MVFYBk0ijjhvDpHN8LmoGt06+Bu/MBwBWqionZ3rvXbWbxj0dkAT2iyHIxLLW/'
    b'YgLkYOkPx0Vih9bhC91J+hrXii3QsClMwsb1CeYOs92J4DD+ghufYvDH19ct2/3eb2X+vBfWo9cRzdGK2gKKe7Z0Xiv8XwSdYdsB'
    b'5nWu938LADGy7TXysuFqmz+DoJHghDi/BFFb5ILTGuo5cGNDA2QzhkxX+CgtT/JV2O8aGRwRCk6pm6LGBET7RaLUAHM4DjXHBgyO'
    b'jM+Kq/3JOp4Y6O3LhkZGBHH1sXbpqp4Ro+aWemOoDbSBU2wMYWMHELcRga9UfWqfhoxIpUlaP79zcQ7hbGVvmvkR2zu+W9rNXIT6'
    b'P0mGr64N0HNoifOnqd5PHjHZGyf9TqVwgw1iAMIKI9arfcEvN3Mxu0SaE7JlIb1LacbO7o+i5r2aqTdhqwOD9UNWWXmhwedVkyzg'
    b'2GWc+W43v/8npyNY3ErOTHS4dI59t3OV3WG+pC6GGbPPM7roztJNsD7jaZ/qCSq3UeWpJzlN7Z0xxppeMLbZ5/EE68maO47YunXr'
    b't7dt2/aM6Y/efPM/dDVMJby59T98mXLvvvvuj0Q/Mf1A9M+dpW9QR+m+HnZyJfAMKvMvVMcPRW/4+C9//OMf/46zTCyk4b9dmrqc'
    b'4d9AmxYRg/KiPSvhqz3qjCvFmkxQmWJ3/tR5z8kMYFmN8Y0cRoXy6cqQgFhZUoV2zhAOhvKwXdgVT3tudPLE4c0337xNTAMz/907'
    b'77zz+TvvbCHGwEdirEq+IDCu8v+Ssuw2vWnTpiB+b9sWgU1+WrWuMhA6KruZOqib+Af6/wvu11k6Qnn/QHRSFPeSiP+iX4n+pbNO'
    b'HDy0huG7brPP0JuhNG29ZK/bVFVDRxD1M/wfBtgFnKFAMoTc0MNXXmOOVNOLwCPsOnWo7NZ2L0F5COQZKphnPeoJlzViEON+U4xy'
    b'oMSAiYl+XYWppXU8obx/R5lp4fIOZf9OdBNBAyEs9F+MXV0j0bUfVpmT3JPrTPdVSUAo3x+8u23r33Lt6fuIOv6Bevjvuvg/kUJC'
    b'7XWLmf09J3WFh/E7zFv7q2gByoejVcRuQUiIRwgyU/+6i6oQg2ONjSg1vqHKUXJV9hnKWThomDHzBahuNv6Nl2S1i7EZOwHxm8Ut'
    b'EzPUgDlEf5OYG+aBLCi6ahDf37XrDuX7hQVAonc8VIHB9yShAVMq/U9dtC1cJ4FdrrW5r64CwhrRwSQc9BtBwNDin4v+nega9VpI'
    b'/ApNxUUnBmqn+2i/dIhOqgzxxuPikUpb4+k6m6zNY3eoFGR62Ijt9tyro85U3ohDAoX1GThDzVw8Mm1zwGfigiXvdeaLGX7oN0Lj'
    b'osdzc6Y+1Qkxxg9gEpjOjPc/RDdFlQWEhUAMS8xsf1VmXg8RzlCfz/+skxbBOeXZle7J9xHaiCj97yogdF/YHP4B4eAy7/hUQP9/'
    b'SPq04HqnkuAaN6id7qYdizcqzcIpP/aIXr0msT3ExIGOUCX3g6EDCaebKU+pHK7i6WUhoIdq1ByURog7rL3JaHlU12gYTigN4bFJ'
    b'NBEahJgE7eF/uPdnPL5CdLLEVF0FhPL8KxF5U5nNPlVAabsQDj3U+cPSEOCvRH8s+lXpvroKCOX5EeVhfv3+B4ZBPhVAw1G6BFtx'
    b'nZ/61MRA7Xel2zK+P133llGeDaJzKtfDkL1h5gK36jnXHhLQIvaUb07Uc8+O/UHlcJi6bK2BmBGvdYoLofNoE+wd0HXLsVGHGAOh'
    b'cFBM+03/95i/mpFS55cpH3kT8/57nyqgtBAQiVlVpussBPWIdr+5/T/+L5B+/01VAeHhxc+mr1k8RzxfgjWb0yUBcXoShhlibnwc'
    b'WJG5xJrvSQ+TmYVrKySc97Q15Ert2tp4eaiP7WFWQzZ2hKQVMxosJU1aRE9BKVz+MELG5feJOkpahjLKcw6XVb2Q4a5SmyUkZhPz'
    b'fVGM0pOAUJ5mDeIXPhUwc5+erjMExP9s7s1boSwAVOZ/FfUgIGKY8ksY3/nP/OQnP/knPh1wnl+UnvVvuj3rqEPtEmPhebtGx1IE'
    b'tVF8edIUJiEVpQW3tLutdWdLnq6bSFGH8u0130QHzQponx4d6MYKvwiPg1b7VFdQ1r7pqGBoH21dqpGwjOW4jl/2YV1veGvc5wBm'
    b'5p4ERFlV1zHRj7Zv3/57kH5vTulJQKjOP3LxSlCZngQE/g3K81FJQJz84ebdv+3TAQuIo9PPGvf1a57Fp8cO1gCOWgtu2CnOQiJF'
    b'kIKI2bqSDlKEwZ+hxae26a1ysY5wR8lU6C0LiSOVhvizDd0YtoOLFg4QEXorWV9hcOXfpJfVcVGW8mCIOWr1i5eyfhJD0/UjIIDy'
    b'7ZqeLQhGS/QRRD0pfbYEhAXTR+RNAoJn8+lAKwEh+gOfHjcw3N7i9nlBDDsj4pOY/ytq51t1/jqCwsKAvWE+pRydrM7v6mHF5nHK'
    b'mO8+VtnR3SbBe2Bwo5/6Qbf61MBQnRgmk30C9avZfRStYyIWcw0gIGDgg6IYz0MIDG/ock10dNrRKer8u157apXpbYgxbV/4Vek5'
    b'ZtgXGgWE8mzb+rd61gY7xZgA4bDajHqTnt3pAaX/i7Lqj9agfHSK2AuIxYrNjZXLK6tqAOT19dKKzb427Zk16CaL3YN949f1InqO'
    b'wlsGElf1sMtQkrYYJQtmoX79Z0aDmBIQalrfIcJHAf0KCADDKi/elAwpfipiQ5fwh9DxByXm/mWvLs4q048N4jSCys/xK7QKnw6o'
    b'HuwtYYMgn373fF8jAgTEexpi0EbxQ1iTbAxoEvofDkzNgkP57/Sw5C5+O7krJBxY2Bgau3nto1Yay8hBN0pPH+vQPSY61u+YSC+B'
    b'3bdOeMxGDMvVqUH6BRGe6yZaBcKDj5OMQPoQj0UlY4hBBEQzygwMIybN4sfbtv2lkytD5XsSEEB5Dpae41qz1lKu0wLiKA5aPj0W'
    b'mA5lEMZCVP5NMKx7dDo2hsVHkk2i3/BxTUAYJZvfp+az4QSjrRt+Ufvd24dHl6iSwSXBEpVwWdf9YtlIpPCF0G8Cylz0OdbQs6fG'
    b'MgkFgs2ccDqu2WPpJ1GngEhQ+ZgGdX1Qz5ZulelHQLzhvLr2TEcoaztxzgLiRz41FqDXVztj1m0/GjRptEXRFdsiYuGUjmfp1KJQ'
    b'CUp7Xue6+kaUgRaiMtgtUid8Jl17LKAXEgurSuoPoelmrGBrB+UlVHea8tzOMMOn0su/7pd/kiGGTwX0ogjUed5lx9LTsl8B4VmD'
    b'P6aX5jfjfcopzS7NRS99hmu4WGWoXD8CgkVacW2XOZOexUbM0Gr8nLhhj42BEs1YbWyH2yJhC4o2Toem/6fRat3Tb/GpAkpbBn/Q'
    b'qVVlcPJRr4hydMAY68fPD0g3T3wHXkwYLHU8UDVohfLiasoGOg07W6tOvDaveRiBltIyxp7ObUeLUPmxDDDTr4BQnj8yk+EOfUZ0'
    b'WvRremfqsnDAQaqSO3wzVLZnAQGUb3OaXfHz4C2KfeSX/C9pDw1u2CMOAr5stKbMPpozIj0pnT0197n90+OvT8NttU12205axpaq'
    b'9gfatOtL06GVF4CNFHTjd4liCkbH8I3QS1zp0z1DdSA0Tlk4HGAY4lMzoOsc9Iuv7IsxSrCA+CWzD3a/vlZRQCxLZZopGHrb1r9V'
    b'Xf/K2XuGe/xfU59nRk5WERC6NobIXaKW92ahEd6aLjLySDN2aAg67nXyDMQQZDrvp867D61Xx+MeChNAppLXo9r1k8obHpM6QhfF'
    b'X5VcCUYSfqBYp5GGGlL9+7K06qW+4hdMPMy2sxS+JqrXDV2rCLbRr6F0LmDrPwFV6GWhd6pY9iUgWC7O7MVR0S9NaBJMff6gipDp'
    b'BE9bptkR6Ac+VQnKz1qOgxZU13w8iF1ijAyTGAhXlZg0LVLsqK2qXWJruOyO66o7zrNVGVz5GFqcSh0upGs2aNhjCT3IBtsD0lCD'
    b'5dr9hKfba+1hnZNmQB+BmY2zlsw7nZx81XH/nojVn1WAkEnkpJEBGgXChqOTxgbu/ZOfzxt0XPr/sTuvHV3WDjGjkTQH4qc87lNd'
    b'UQoEk4YW+1q5ao8d9CB36UVghOGhkht2z1v7q8xhS9+WTI5monNpCIIRJ3pLp5+xX/z+yJyR0SfUhrAr7BdtdxJpZcP5bgmLtsNf'
    b'nWeozKxb5Zk9ax/hTi3iGpVWhY4N9IBYdGMxlwVEzw5UqmOrJS9M3uAxqTQ+0EULgQ8RCk7H/fssEtfX7WnD4YyMlohQBTPCFDDz'
    b'dpU2qrZ6sJ0BvVeoThZ+IRBov6O7GGtQ6MGSG+onVpXo5buuVktQGYYJV0WU3YNUlZBZzsegXktvokzFVJOOLAU/VRIOl5LgyMgY'
    b'BtQWmWVLQY6OSmseyICoOhbRvs0vySGqGDpPFOxAdcBDjU983FN16hN4vBf7FVIeoWCt4bpe5EalJUcV1MDjHm6kBWSHy1Jf+bFX'
    b'vDhOxsuM2QW2MrWTJ9XucEyqNNOgvExfpi36Tz/66KN9ryvRtd8wnyThcLouzWQkYaY864ftyx6hD8CyWAJxsJRWTP/Q+rJmwAvk'
    b'XBqOiHaiRehYTHnqd2gXItJfdHJGRgG1CzoZ2ldaYcmiqkrOfsq3lPxug0SGqmyMTFA5AjWXZwCvqe0/6tOTC0vj8oPfIM2nK8M9'
    b'f7MtAgPQAUvvo969i2EHY7cw6uh4tz7YQefBT2N855Ezhga1jS3uyDaLdniW4miagdNv/Hxg4paBkZROJ3QsaRKdDJfNUP4InSCi'
    b'bNgdRD0tVxhr6GHXIRzEqGmtBi9jIKusyvPBDvNBLO0RFkhyrnG8nMeSHQ2isg0kY/5A7YJFV/T8J5xEGustaEvJxvW6qGOkap2n'
    b'DRJfdU2PXsTJwTBNaWJ3mIhQBpVge0SKhp2MluxR2Nf4Cums8hE5WMcz+rCxKEa/16XhRbpmyiOaIZDQJiS4Jio6VUbvoK24k0Gt'
    b'j01v9X+l/mMLCOc7/ccgydRjR+2gbPfqBrfR3eaH5Gtxol++GGvoBTDGS55hyWjJtns9OVGpTOx5aFWuJBziZWOnYEoVu8UOGy3P'
    b'imYIB+XBAYZANAx5RiYicMbcQG1ghTuTD9WmXtKROCTMohUrhPWbHa9mxHjoF6qHUIpcM63S7GmR48SB3tovgZeRNufdoFOV1Slr'
    b'D4dEF/SCiy3O9YJxkCKGBAIBwUPdF5o1BASS0teJcM1OQWl2+HTGhEMd05fRHP23gNoAHQ/2h9Qu0Rbwftyl4yq1tSf0+2WfK5ym'
    b'+oXqCg1FlIz3XKvjNn3zAnoRDdZav5yeDDLKz7itYX0GL9zMHlv76YgAabACKw1D0n77UBDyC4HSkwtsxvjCnQi7tbXUKgGCQOeS'
    b'ofsqbQpN1O2U9gJTswHUdtE6tZ2eY0LqGhjuqYs6k4CYP0bJbrD0jBfjlwOTvuzTvWN6U54DaAQWDleahYPqZ9+CCx52YEhKC3CO'
    b'NI8b6WHQVPw3Y9yh9uE2d8lDU9pHW89enUeTYD9YfCIeE63QbwLPIlxIT8Z2OpmeYjOoLLYMylEeIcRxxqZH8x56KRvMoOklXUWy'
    b'+nRPcM9wyRoEAUGLALf6jXcasSpCIOkajPtQJ/c4f8NaD/3H1RWjJk5e4xO1J6Ml3DaYkUjDycNK67jFvvLgd/MxZZ0UUBoaKMx9'
    b'GOGh9tSTgZv8KsvSgGj37szorEZn05tRgY2KRZw9EcfLnSR7O6jcUxY2eFgWKp/+M798xNfA9hHSngai34wxZ4TuUtpu9zLMgWct'
    b'YozBt9V3PG2tEYPjqiqzDMr3mm1Ye6amvrvQyaS/TrraaD+b8uI0SHuj3rTSGffs3Am1AwyolxRDA16ajxf1AXoKQKsySUsotAH9'
    b'xxIdOxu550A9DEmt407bIRqWkrsM6VdE89eaPMZwx3N/6v31e72/P3FFGvxg9P/uVv4Kyo937lmEgdrEQf0mXmramp+ZuJ6YWmXo'
    b'qE6ndo5wUL1Mqw4Ur2NeQC8JgyOSNF5ev0IiwR93i4h6INxnL7tHIEz+iyIEAD1K8YF0fWJbfuh8YxmZar5DTEfwoAM6opGeowNy'
    b'HMkjdBRK3+WsGApZ58NQsqXrvfLGrlh0JJTlCFOLOm721Ay3x+MWUql9tzWSZrSAXaQLbzK/xAt8JGepDASLyhJQFKcXIvAs0DF8'
    b'HvyRPvZ1fjO1OW3kfI95cF2THqPzmLCil1zG7EHfDSPkTQ8n6ADwYwiNwWP/CD+g49qHH37wXX5baLTd7El571bbWS7CbrVM7aYn'
    b'zcHt+qjbc7I5YIPoaAPJaAH34MmRqtAk+hESlGkup7owPiZ7BM5Rha1DedPQAq2i49DC94nRi+FM1/iMGcMH31rf4wbfVr/xW1ja'
    b'LMSVtkYUs2ZuW0wzrhcNZasE1RtrM5rac1+dXoYB8+kFpmhUyXCJkKjFT0F1rbLt4YjUz/DgNMOft3bRdS6a3sQbDx+qYvDKqB8M'
    b'HcoCQN9ip70g97b7Jh5qHEgahtrU0Pa0VP1hc0jt2McZfjkZfSAJCUvcJHlxTGnem7Mn0Kio1zaGaWOmGpnSdnnBV9ehhc6jhaR4'
    b'EzPvJw89hg59p5f17gk+FO/fRsnjfFedmxGKvgy1JaY8GX4wtT4jlKHOPyImLrxz+4HqJQ5lIRzcfs/r3rLmUBeSkGgy7LTci6Aq'
    b'CNtl4cD6i1iyS5p+k9awCUo7oD24BzrQ3FPp3jCQYQQdv01NxgiElPc09D4nsV9FCH59n65+NMq70sx7Wb+nDY4S7Cq7XGkMOz7s'
    b'd7s81cdQ53wSDj6y63e2OdQNhIRebmHgEXHEz6GvvTZsqGI35Tf4bwNSiv23JjJ1gPIkJ5lbqqNRPVUDU3rEpdC5jSTREynt/ir7'
    b'SGTMhN4dcTyeph04KaB0vgPf7ePU2+v3fgvuthHQE6xxpMV++1UHu27jrJT2vDjUj4DQveKpS5hD6kidGtvvZc1hWNALZgr0sCVx'
    b'8llHWKzvR52nPtX1ZY9Hi+Xioq6ebGpIb6WhSPO1de4J3xtenEtcP2owAiX7U/QBvbfkv3BKzNbs0bjJ3y62t9NxlQUEq3m7fkvl'
    b'iQAt/mZXXRbtYa2oa/lm6Psn7YN6kubA989TmcMGDK0XTdjwYnEXJEbdxTln6wlqeMxNH0lDGNffdnMezonwxEQ4Ndge3CMdoMEi'
    b'REij5xOlVYENQw79J4hNy6hE8xV6H0wnsoBpp46xOQzvUP9v+RvhF1MMHxAYSmMTZwTyYrUDtE1sC+SdYVtoBdWHH0TSGo7qej33'
    b'9P72zISkb52mMnHKy05Qs4BYBq6PyBLtLUk48CGswjHmb8vYnYBwgaFV/oZ7I+IAvNxqIxTyOU872wNChsYa96Ljbhq277Whweo/'
    b'fv6nVa4nh5tJg94B2uFT+CToeJZ35dmh49bQbuM339lMR5yPYmcp/d/jGakYHuq4xZoA2x60DLhCutpS4T6vvDt0/bd17FlroP3o'
    b'G+5q0SaJizqWu8yPPfTimctmDQUfIqlyfQUJTaCsKAUcvdmsztpWcYlGoHzNU2NsyxZTZwgREpyfPRRTwy4Hz0W1pee7nsa5qhMH'
    b'H4TGfFBHQ+C7540AsdYQ4juKdojQ0MJuQy9v5kN9Dz8HHSN+iN4bBkE0OrwSF8H8On5oIXGgWUhY62hehNdXWDfXlXwcyquSt3Ta'
    b'aStjFqCPwKY5ly2tyzMcfW8UTINRHZumNYpGDYFG6kas8e1M7cENI2wPTlvptCs+borMgn6vca8XXpw0Jv0+g5pLXfq9ePoexCR9'
    b'2FhGFWZehCAUvbWO7/ldYDh+tpmhgc6hZSAACAewUcdzLrPb59jUmf+hpekYsUac5zjfjrr1e60o7V9BbNK+e3jVyVDogoVD8tVB'
    b'6Hc1dGfMEvSRcKeOHbRKH4neZEepd6gFqnMLDU4NLWY/EhAWSjvoHoteLdL0m/EnWg69IQ1nD+cQBsp/wkIj7Bj6/YD/s5BokYTd'
    b'I27wbPI64zkc2XtkgfpeYsgN+k7LeSd6FmwEeKkWGpoZjWc9EoXbQOdf94zDFtdzyv8PqY63/P6O6dop+nSstSEP3w1GRjBYaBAI'
    b'pj9NbXqmikhkLAOnrqTB9hwTImMWoI+yBAbVkY+EcEhjQHqOvhZ6tYKusauVgNA1XvH1MF6G7UFpTJl9iiDQb9Z/ICCOck5pBAoh'
    b'Pz1Y6kXXuFfbzX8Ehn5Thl6zoZfz0IU4BAdhFCfPKhAAura0rZnein7ekzAs78tMTIyO0Az0+wDpvDf/T9oBWuC0n8A0Ey7lGvFf'
    b'4FmVViyuszayz50D6byvj0WF8RghpP8s2GMmgaHLUV13RbneXqDyGKn38WwWSKmtnSzuPWP0oA9E4JdN/mhQIdXVIGoJRKu61rlX'
    b'x1X2GQ8L2Jcxbe1eqJb6vcGMQdwAlrIzdj7tc1tshJueq59mBnY+R/hENC39xwsPp62LzXPxSlvjumnwbVVkmEP1PS96Sfdbi2uv'
    b'6mJGAV8BhBtMdxhh5tNJsF2ysMPrldkIhkosk07CcLXvv9hKDgOln38r96xzrHHBGNmwtb7StpftPHwDGzeDYc2soamVoTTaB++q'
    b'7xDyfHPVkbTVT0ptjSjt8y/69DhCHys287VwKKac+IjNjNYrVMdiNd4THkpQJ046nyZjWDJK6Xe5R0yxCFA/SaMHYhhBbxcqruok'
    b'gAjnsZ+ksP0YMUm7VL5v95rnzQgt1VmGH6qHcfo1GrOFGsOvfeW6EFzOB8Oz4jERzNkwhQvEICuU/qmFIT01dAvGiQzTgm6fhQOG'
    b'u5baja75HX8XDIUxzasjgpZ3GsPE9I6VlxWWBVPTSyud6/LuC+Go36+Jrpt5r5PPpwYG2obq3CAqjOJ+/wjwNa20qIwRhhosnosx'
    b'LZYEhAUGDDrQGJFGrzrwlUhLhlO043JjxUDGOcbUYYXXb5jhAu7BLndAybbkx/Jh0oo9RPU7eQl+VGZq/U/GTY2hWzdMnVuPUPB1'
    b'cBjCFnIDptO9HmwSZBGbk/yJ3Ls3bItowZRCpG3RO37U7xnGjmfXEeGHkRZGnyFgEsgvQkjeRFiQhrAirfSd1nOO9ChUgs6l2aJi'
    b'qhMonff+Ec+gYy2GQl0DGxfvsFVbavuMGSMON7hNIoxhfNBkwOS4swZt4l414CdVd8NUKNC5CLWvxlUMbZTGVB5aw3kRDFT4ROh3'
    b'suIXTMn96T8CotAg9Jv9RAjfT96WjROm0rmIFK5jsSJV6dg9rtC40xby+g+jMkzBVrJS9JLXpKCFNRjwLAyok+hKLcPv6VzSAhCG'
    b'bYc+QOd3m5GLe2SoEO9BQtRJLaF7eYZvqvtl3UXDvfg+uf+O1+8Glb9LdYVvjAUCz5WExO5B20/GiEAfk16l2DQY8u8zwSg1TyGq'
    b'3uTf0DA0UGPG2zP5QxS2Ax3xpkQQ3FSDLOwEnBfBaDB1qOr6vdbq+wwnrQRdZ2PKo78N423OWXUPQ6jqRXWmJ//7brMiyoNNBOGK'
    b'XaGl9V/pz/n5jictpR10LystINJCK9KeTVpPp/IIBeWNRVlJ2NUJfQeMrK20hkvct7NlTArcGzPvHr2AKGkT/N/TSgvoF2pAGPGo'
    b'uzDAAf3fwPjYY+RYNwD0m16XNLZxK3YWM/NiBAxbhSgECQ1W12jpCgxTKc8pX2OGmzE9r8ufIACr60RAEFmro1U/3Y81nZOq4yWG'
    b'HT4d4NnNUF01CL1zbAk8W2FL4ChCeCLECxuC/qM5oRUUa1n0LNhDiA/S96reZvg6zHgkrSHZsCAiYNfWTjJGEPrINDL8Cmb0DCLm'
    b'tQdSSwE9MZqA6m1eebjGPWbD5jz6v8G9esN+CPpP8F2CmSYB8ZrL0/u3tMRbEGI4w0g3ozGbKTHwxTBBxyQgML6J3+//CnUgDFyk'
    b'AR5+hDu63x/Dpc3pWfXcqPdc/0o3ZlIeZhUiapjKFVPRSttiDQg7xzN6B9h3kmPTXmdLwnDg7wX8zVhkhXAq2oaegSM2lWIGJmPC'
    b'oQ+N8Q9t4qaFQ9Iqomd1j9T3VFg7qN6X6X3N9Gm6LwkBmKQ5fgGu2zjzMOePloFRjPB4bYOYqGEzxQizw7gzdi9XWXwzOI/HZhIQ'
    b'sfZBR8rAIAjLttsP6hz3wizHVQSWhVvslu46I5y7nuslF2kLbA5pKthJUb/vJ3rvkjBCm6p9xyndJ7aZQ74GVLY17Ncxb+g8H6GG'
    b'wSrLYE43hhh2KA2D3UEajrPWAtUNMzIVV8yi6BppDQFq9gyGVhoL0HAA2t88NGkF1ZfcvU+1GsMjhDivfIzf70RTUF4ED2W4DtOq'
    b'aCwz/AiagdagfGyDf83DjvWk67jdvf3+yNgByvOin6s8e1MMM0SndM9v+T3V2oOrPmwqdBRoW9xDrKPwb2I3vJynL+c5zCA08ktJ'
    b'm1DDSA5WqMo0oKHFcFDd9MYwZoO9IkHpu83wMAvM29E12IxE3tAQnFxA55NhMJjXz8/K1b/38APtiqnKyqq78q63gAg3aTE004Lc'
    b'w6etDIhK1zi/EAYMnXAg410Xz6b7wY7zVKtnGBSql2fEpyG+eXq/FgzXpdW8nWcoMhqghrFUjZKxbjGlRcPx7yuowvo/DFWTYQSG'
    b'sRnaA1B6TAXSy9KTOpn0+xku6GfDUEjpMDcaQDHzUYbS97h3T719+CMgIHTsKy6FyoWRVXWcSDMh+r/TQ4/whNQ5Fp+RDwNgsasZ'
    b'Wo7O4SJ/VvkGiv/YDbrGvdwL10cYWDAkhye0R/bQyBGfMtpDjYRGjL9CMctBQ3Ijuoyg0HHWokLRoN2QUbljhajuhbUF2AkwdjYs'
    b'OVcahr/TFigNTkQuR2/NECqGT/odAkL0MQbKyNgZDQKJEHoqmxawFdG1lIbH6UHug3M8A4TQ8PO8FhUINqwurnu6OQFBmQSDqNAY'
    b'0m/dJ3anl4Z1/YwJA+qvGs+LNBwakIVDg0Yh2qnzQ+9tdJ27dB12lS78I/Q/Fnp5qDDDKxQnI6v8TAGympIITfr54AkbBA8rW/Lu'
    b'7ElAUI/yblFdOFURu2Jvekc617DeRecQVsTswNDKtCdLudHSGDoU07nDggUiQ4lwu0+CwUcI2wszQ7UPYzLmAWg4atAvw1glQRGW'
    b'df+mN96v88/OZiNDgIkZiW2wspVzk+4Jpj9a6q3pOVOkLDSRQgPS7yQgblYUEMupF0IIeRiBRrKxHdOTzvtRvlmYJvzuQt0LQX8Q'
    b'RAjyBo3BxDtYXVFjysjoDPU+hKNbrkaX4jekBpd8KBiO4HW3alSMW1bbt4tgfgQZBs4Doobhkf4jIJhB+bQKw1BehB3hkGgfgkHH'
    b'OV+PoHvgOfBx4b6ulzUGUfpmaAz4uuT4kBn1Qw0LlZlGiMocMx0tGiG99XYxDka5OXes0T3AOMwUtGQKtBHdK0url7XTAEYVvndm'
    b'bRhGhC8Hml36JqXvg4/GKlEtTlUZGR2hhoZzE2N7euRrHm6E/wQN0loFMwloFfRY6nXzfHpd0PtlIyXsH/iI4ETW8P79PfAWPaa0'
    b'l5W/r8AwGRkDQ0MPPBNRuVHTG3owfltY0IiJ/rRSadmXvw/o/RExjG32iFURQYMtCMJvhd/+zw5Zu0TS4LJQzhgRuAHTqzH8SJ55'
    b'0YBTY7bgwBZAz7daacSczBb0FsA/Qu/nPglgFmShqbETdgiCJIBLQgIfjpOidcozr7cPyBhxMI5XI2UakjgUGMWSITMadmrUbth4'
    b'DzIMQQN5zgbO2teAjAv0DmJ7PQkFfBYQtDEL4XdVvD/eJ0elobXtoIyOeSFVxniBsa8aLrEocNdGWIRh0w2+PB8PMROC8xNOWkRS'
    b'epbesNV6ikkA6r/eBbYEjLlrRaEliCKkG+/I7ycMwCWhgBGY8HgYi1t6n2ZkjB1ozKIkLJiHT7ENC0bgCCNAPg8zECqOWZGV6llZ'
    b'47Bk7MbW03Eq2eMDe82yh6d3r2KYxRTsDYRBEgCJlJ4IwYng2Kt3gA2i41qUjIyxhxo5U4+4dDM9V6jSuCVzbMMoZWY5LmbBEeh1'
    b'FkPpN45B3xCTSWOZG+HBdbGn6B5wa35M98PUKV6U7AeCkAtvTVHDM5WfledPQy+VZ5VtDL1EWVPImJ9Q48e3goVXBCuBmZizvyIG'
    b'CYNc6lmVFo5Z/CatpIIjNLBloG3gzkzPzE5Tm0XrVC9Gvud0fEJlWK3JYi5WM6LR3I1zFMRvEcvRI83/IfItMePrtsK+Qn1sdrtG'
    b'/zeKEFYMjYjXwH3Epji+vwYbAs/V4hm4f4Zge3QeTenRbLzNyGgBMckiMc0DYhTUaXpQel8CuRRTeWWGaybOwXz0xhD5KCvCLwOP'
    b'SrQVZlKoE6aEGPIQ/4BeGyGT0iF6fvLD9DAy9RRMzjUSsyt9xv2QBqX7QkDoP0KEDY0wMIZA0Lnsq5CR0SuYFWF2Q0z0mAgtA6FB'
    b'bw0jEwoNhi18LjoJj2YiXxVqVbZMKR/Xh5zGcAJhxH0i5NCOXtMzPKE890yq8TUjYyTAMEDCgNWKTyE41BO/ARPqSGwFhin00qnH'
    b'h1ljiCIKIZIESTp2opTfjI8GgAGVeqkfIcXQ4oiuvUv3QuwHtIJnRKz8HNoy7oyMjF4hZqR3RmVH8xBjPyKGfVLE1nvYDdaKcP/G'
    b'QLqFGYVOpDz4cxBxa63qQhC9pN8IpQjKy3X0f1H2WszIyMjIyMjIyABTU/8/bwsWV95z5JMAAAAASUVORK5CYIJQSwMEFAAAAAgA'
    b'AAAhXDjzn9mUCQAA8BwAAAgAAABmbG93LmNzc5VZWW+kuBZ+719hTRQpkYq6YLOjkUaan3E1DwbsKm4oKAGVZaL893uOjcEsle5+'
    b'SdHezv6dpR8ubSlqR9btG/ksq/5a8480r9viJXuryuGceq77mBVt3XbpgyilL4tMts3gSH6p6o+0as6iq4avHw/WQ0dZO1feiJp8'
    b'Xtu+Gqq2STtR86F6FVnVt/gFS/pLZO2r6PBeeq7KUjTZhXenqkndLG+7UnSpd30ncLQqyQMNme9H44bT8bK69akXXN+znBcvp669'
    b'NWWKy7x2TvgrmuFJ1HV17QXhA/GjR+L7j4cHz/V8yol7GDre9FfewUHCksfnwze3Y7zN4LYbeQn11rd9uF1XjeDdfNvz3FKc4Ebu'
    b'Fh7Qw8uhm3s+CdR35JZeRFDJz9mVl2XVnNKi5pfrkxdd3w/0SF/fDsy/vj+TcTlQy1EA6z7FdSX+wkJfP9ACBb8e8LdqrrdBfbW3'
    b'wXz2VSl69XURA1cfRdsJR1lx9gRZi/eM19WpcapBXPq0AKFEtzU3ECOf/7v1QyU/4CU41AwpaKYQTi6GNwFmPfEreBPwauxLXGKJ'
    b'6h1jEInCJ2hi7TX7BM+UfE7OMmpAUhlIqX20r/4VRpuhIhGg2ihDGurEm6hO5yENqZvVYgDJHOQZjeAcXT8QlwwN6pz1Me/ItGpR'
    b'Z+RzpMiLPC8Ki6IHZlndC/T2K+8qDr/N7QJRU6QDz281uAv8u99hwAMGZoJpmgsJNkLCWr9//GG7/UMUFkKyMW7RKUbyKjzad6c/'
    b'8xKiDPUeQ0g9BGFelMU6mDDetVKdTl2Hs5oJ5TM/s/LaHrnH/TLe2gMc4XCM0eTexhxBsDGHrQzNB+w0ac37wSnOVV1O5kiSIi9D'
    b'g17J4+ZOyiW8vNDiEvhG6Yf2moLXjC9Rf1aot8Sb4tYhAPyN9LMWGR4+0mOoCQMSXM/kc7yphadMBbEKbc+/4/B4uQGltt2LBaM8'
    b'ByS8AWhWTS8GULOF0oY7/J4w9bXqq7wWQKHCyHXEK7Dap03bLGlA5OdVLebQn08ofZ1UhpBVDd+gp1v3hOCjDyiE6S2I6fc4Rn0i'
    b'pg9De4EPQ+fUVWWGfxx+G1qna9/ACWW3NqCmQT5rIUHsrwUt7aeuddDiZS8HIRRpUyAsHCO0hOehIS5geE3ZHXGvF7UcYS8bxPvg'
    b'qOUU+VgFOd2ilGFhzGSu7TZW7pjgmwN8y1VEog+Ci/VwYDSiChaTeqe0AecIhBIZf+dIRJlGJv0VFmgj73OdntGJDnc2ZVvcemf0'
    b'LhBwlmudAhOdAT1KOYvK0nz5/nMGb+FpO8P7LIrj0Ow4rZTo59RgkLIumFTLvEGoj0veQvrSFhyDTSfMEJGfxWjjZSxutjHnKcUs'
    b'XRS+AObsLGisVrg8mKxmyxKywIuTlTkh7/9isULjR0IpVAmUU9enoDjPY5SSkEKxYBlRQQFBWI8Q1rkfQw702GEC+sQPA8ldsVBS'
    b'/3oyigq9CTzwc4GG+s7ox7aOR+GjWPgiNzKOi4yGQeT9rphewBiTqjbLaaTEtKn/t+QDV36IC0V7EX/K5h+Lp8P3Z6//7PEvZeEm'
    b'csV/mPilz3+Xf7BNRAvgP/Ji6lv8V61T81zMRIUrIulvkyJFNEpUUgx+ISlCicCgRHk7g1eqRQF++wYJx8QKyHODynQskhyFnYiy'
    b'xnO5SOKSLwr6WwWZoGnVa4e/2wZr9P4wLW159uZErlLZPW7usbLMvUZBoYz2qrh4LhSTSUHfVlULFbI9FQbbMs/TLN+aCjhWYBu4'
    b'LsGa5T8e6QG2ISt0lTTcJlEeF0Fmi6ZKwCUp1+gBSzjHabvcSMWwGPKYqvW9xFVaVIEJkj2pkxNoWSvbDPsvmLwE8KKZ4gGRBpOu'
    b'+sVkA9XjRacd7LueHGxB8M/zT5HubvWA0uwWpvcqFgfC5RcC6/AQ+hHkQhoseqzQV9C3wtMRJboczXWnILpfQa1LpRElr5BdxV7x'
    b'oAlEyfQ+fm4x/ictVLYuo8dlPO6UVScKRRU87HbRvRMWoNvm+dcwikHnyrBzhQTC/Fj3oYUX0JIwavpQTkK1XtLQpyRWbXJIhW/6'
    b'UyvlOFhouKrUeOBBxKRMioNeUxmH0jKWBWcHJ1aLVGWmJAldKVl4GBcDdVSWhQxZaav9tzzKXSl/qou2PrvNmvSITGDOBlhBdqCZ'
    b'i6U86F0Hwpg4x0htK25jEFWG47Y/Xk2UGkCHMsyZuRqad5mS0i1iUSbRUsptJ3JPSLZ2MSPlbH+nuvCT2HgBgHweCxkEBCVYRNNR'
    b'Yaj1goJaNtWP/cudN02Q2o/5MfqO6yYkZuPX89wNxTNcmBnDnQAwRRV0jTK81zey3b4xxBS5LsmRrOy4CqdvBhs5h0If7qpQsycq'
    b'UDmZTPR9+24T3kkz4TeZeuIv1+nGllglB3b01MBHTUc0Z+qtFdVFsotc3a9YbT8ma/IQ5bknpb/WDTbHW/Lj4CTElLupSZg79fkR'
    b'jwUX6yeHrm1OO48mWHSr9ndT5sxP8iQHbFjAcX/h9VxG5axgZbLxkUS5CHoItqjbCc5fL+IDWLyInuDLQyf4BXjsWviLHL8Ip+T9'
    b'eWw93C8ytHsbDqDiF7x2ERAcT9dOSNH1TifKWyFKcHIVxk3r6B3RFOL5U8WAHheQT95AdKlTMxvBMe6J7qBI1ciqQSNPBx0IHHBe'
    b'XQSo72d7c8oa4wHz7+eZzbm/jVzUPeFNSZ4u/H1cTdDdNJ/LyQXFivRr22RRa9BEzZFtDz5G1deyHLZmZt64qcpEeyOe3tzuueMe'
    b'FmrLwcXdOZFhG6oGa4ZgqobkGDxayprUErlKLT8IuTfnHptwT8E+pg1PTYmWszUUcucNNTwdq8dxPjJpW48ad2Qep3HLnY2zfzMv'
    b'Ww56CLkzJts7tnQN5kbTuMFMzcxJM10CNa5nS98Nn3QzoFOfr6uFIJwdreB18YRFCXGgNvHVIErT2xtF6ZFRNk6JzARKNR96JqVt'
    b'rBbMyBQT4J0JlaoVTV02reoFPbpSq5BVrlihTRMtw+LEFxJXRKeZmKEezwrcTO/vjZgWme274hLTTop/xvy3OoORiv6Lcb1TthpH'
    b'Z7q8sYdkCGFDcbbnTa49MjP/d2AJtt+9kx2YYRbMsJV6yF63C7RXUbO9MgLRmvQMUHqkQ+0p625FMg6Q9hKOv7Q72fTCS0YN3Fmn'
    b'dRu6F4d2L+lRDBD0KRUdgQoOOzTm2msXThYJdq25HUhkIZYDn7t4OM3nVOiBSNl2YGfAzaKV3MsB4VYp2j0mNLe8w0ikQGpKXzFg'
    b'FCD7/wFQSwMEFAAAAAgAAAAhXG9Tke9pDgAARyIAAAcAAABmbG93LmpzpVnrj9vGtf/ev2IydgBSorh8iHqt6UUSpGkAr3ORFP0i'
    b'CDVFDSVmKVIlKWmVtYDce52L3Dxw0wBpXcBuHSB9oGhRN+nDAfqp/W925f+hZ158aLebttfrXZFnznt+c+bMSFFU5N5GZ99CCC8z'
    b'grI8Df0cH34LCH4SZznKVtO7byEX4VmeLwYHB+v1Wl/bepJODyzDMA5gHNgld7LM/WRO7nhjEmUg9cb4beLnepAS8g5RzkADvvjT'
    b'+xc/+1+0e/LZxYd/xBoK4pL28AtOy4G2+9EPn3/6foVvUdI431YtDU+jzWJGLdJQIJjdh4/Onz7AA3xsWsj2+qiPDGTCLzxRUmfV'
    b'idrIOjY7yJ45KwdrQu7Rg93XD//6593/fHzxf0zeRmY3clrABz+9lmkcmw5qz9qrNgxZxszsFrKffXbx5OdSprAJPz1kUKOmQxUd'
    b'OzA6s+Z2qw9j1ryLnJlV6Hj4K2HXBNm27nzP8SxkgSKqqo2MVV93vDZ9oopbba65v+rPnZZpzux5ywbvCn0pVdWmIbRb/VkPYu4f'
    b'd0HxzDQky1SyzNqRDfFBmCbE2urNbMkyFkF1fsAYOi077yD2KTnyhdBiRQ5y7lgwKIeCmA5B0NbMbFNnnZU9N1BvVQgHCzFR7Ttg'
    b'pD8ze+/woNrAZ63Mwkgs/LAimoFuqz9vWajLZgZeMHBtKSSCZeznYRIjEim5N9WQH2UaWnnRkqgCIBw1YU7mgJlJ4i/nJM51PyVe'
    b'Tl6NCH2jogxhCIUBUkCHygR0P/Ky7K43JyAK1JKFWUAvuCheRpFgzslp/koS56AQ2BkHF0hJvkxjxkQJ26rfsKheFa57eZ5m/4LX'
    b'd99S2JKFRVS4HySpwkWHJ9pqhJJALkwQSEOSKdyKcDkj+UvwHo6XOVFONPQWPMdTZaWq3+x5CHaUE7Kpe7wIfXCYR4VpxdDOViFZ'
    b'v5ycDjBFtgVLsY21IIyiAY6TmGANKlFyQgbYX6YpePlKEiUp1jAnt9bhJJ/hgam3nYIWhTHxPQqlNFnGE1wbeDsJ48qIl4ZeaxZO'
    b'JgSoebokWxEbeKp7iwWJJ4pwd+GBJe1sMuAlZgjBjdD9+6Li6NMtpEWmBKRlRnjgaTyBwJWYV1lBXAHpGLTqWRgrMWqgvql3rT5q'
    b'ItPUbctRgdTu2X1Ld7p2oXuFWlwqiBKYzxVY3Zb1L17OS0N3l/MxSZVYz5Nvh6dkolh86opZmkIeFpnCJkELAD3LlGRbOWcMyjDi'
    b'ui4O596UYDlSzP1wiOls7J785+6/oW7//sHFg0/g/U080oZQUDR88d7XtZHX2MiYynz529rIy3g04rnfVhAzDmNazWOyhqAXSglk'
    b'JJAcUBRL10v/xG5A43MDnX3SycLnX/0RdpLzp5/iQ8EZBsoL1Io+8zKFMQL+GQHwzwnacKRKdjYylSOqvlhmMyXQI7rTqVX/RYZe'
    b'SlNvAxtfMleoqIaUYQwlo8j2SHVvc0qNrEcknuazJj5/+giXVApfBaO//hlhlftUW3UA1wVw5JkSa2iejMOIaCiMYSuGhSuTc9mx'
    b'M25sEG815ftaCB6dlcnhatRixhUlbOqOehCrDbtjlOqP7IHldEeHewAphs2+M+gZDiSgVGD1DDnnl4MJQgDvtZHwSfahLJAUQMLZ'
    b'joZmz9BM2xgNho4BT21pQ7hUTZLQXCjW5wAyZXiqbUYaR08lGbKGEZ9k7rCIVHhBCxM4IVWhIzTENzyn6wU+oPtG3+xZQUCfvHYn'
    b'IDZ96va7Y6CNhszSCA2oiNMj/cCgw52O7xNapW702r4XOPTJMUjPJ4WI9IFW9ojkiJY41zikH7dMm302m6oMQPr6dphDxlwFqpJi'
    b'WnaTsjXsJlPZMPtqC6anYcHO4Sp0qNVRDzqHhQ5qB/RATZV73h5SSnPSoOeWMBi0zMM6A9PkDoenzbxh08yzp762aXoNxe41ew3u'
    b'sAojfLKHxqipnLaKF7Wh2wbIWJYmaOaoBcJmD4idulydazQqndlCnwC977/tPjgMyvUuC4BaB59sQzrPRhXLbLavCod52+7SDNhq'
    b'6R5VaDdNR4hUJWpMZrcWyN58c7i70lcB8sWpttjQ8gN7hrI4VZsY4SZ73qjq4Z6KiYuPcZMrolnE6BX5qmdR6BPFVGV1wmoNFgyT'
    b'rttRxdLhJfPeLbqhItZDuTiIWl4A0UyjZI2psZtnky1GfOOmb2x5FRS+77vYwShZeH6Yb1ysWw4+uH2vYvsKc9doLhTdPJMeH+m9'
    b'7oBmRDc7TUBYgy4Ytqb4UoHJ7JqqesmtigboTAawqW/3XPvn0yL6Howo/Q6r0y42DePKLBUwxTcmju9AbRlAvQmCcdDHl7w09Z5T'
    b'0CZeNvPojuBiaDdQv6uzsU0EelutCYm8zeDmGc1FiyaBxd+01YajbrNDYAhTwqr2oOpEnKRzL6LtFllBKSf4choQy8OLFmTCuKpy'
    b'BK5utpt6p81yb5qNMv1Ny1ShSLtmKzi8JLcm4XQGmB9OG1BT7MYUfgL2GcBnAMTRZSEvd73TMOMrolgtKZksAd9KtpxrC7Y7wlNT'
    b'GBiGo8ZiSKVGmlFdNvvw88PUjwjyT+k8ebliUNj4G/Fm0reUvjC4dZxmHWrNngU1rmtRNtodXwlcvbeXXlkH5Oc1Hp0W3my4J/3r'
    b'DJkmWPoGBbbevqTiG4VM3XGk1A3SDeBfLSaxhd+7NRVM7JBw++aZCI1XIKxubx1Mb9+TrUVBvqLHINGk6APqfcXaFQ0FtDkDWHGG'
    b'NpMUCyjQuxxWuOGU4NYONmwJD+gSjkm+TtITqK5iizyqUFuchKucdIVCs63Js9E9eja6ebbewp/Z9p62gFaQpCvyUraAVfemB6HI'
    b'49I/PtGIOr7McveK1k845kCkbadoA0XW97BCIUrhGdLq11iXQC4Heu2O2pjVQd1u8jGzR6FcRXL4og0Vq2+MofWhFWvsebR21Ysy'
    b'r8M21GGzwRU5bVp7KTxqE4zoXOhhHJP0O989vkNPyBA0nKqKhlJ0fTQ7alNQ25IaeNAE1E+4oO8ScpJ0rNTxkoXvEBdwUk03cIW5'
    b'e/WBt2WaPcT+WHaH/l41e1oJI6YLy+mkXdjcS09gl8Dl6Z5SQ2gAw1v9zmEIrd/egQg6mQY7PP7H6wftnganmakbvtij1VeDqYLX'
    b'IxpG0xqwD0euO2ap6Za76DGfEKbLTzLFUxupSvFZUOmhllOjy7wKtdQZWLqtXilVG6/BgA7o3YFuO2zqqyculqBy4t29KlHskzf6'
    b'Vj+YTPb3Q71LCwmLlJWPK6ULZqhTRTGjhcu0KgZ6ft8g9eakWjFpee1U2Lse6cAOXWG3+5SdOlEkvGUaABer85Jpmoj+8qvAVqeL'
    b'Wr3esWm0ke3sDXZ78L8a+HhMF1bFUKco0izKeoE2+MJuseDAaasozeMJHEiCcgLEQmEzcGmpQFM3JlD6oItgF8IagHEJjeNeuU29'
    b'hUtgmUzCFawE2vokKa2CKFvMSErqY5yGa7WNHqAZV7bw4lJFi1nGWulATSpIPeZmXb+kSgvyXV4KUWZ6i4E1HoueL1StYhv+H2BB'
    b'gezH0zpvUzwFsewZeEBSPb8LEDa5FuikIq64dnOODtDuwy92Tx4hTsZSIc2nVMeKlcZNlLdUlOPSZE1Sb634+Wl9ctIkyd3ionFK'
    b'cnHL+PLm9YmCWWZbAe3di4tS5QUqQ+9cXgBterqM5RVCNfn85gkGK7MDfkZhzh+T+A3+TcLWBS1VyTBeLKG/EzdY1OHqKE+vS79o'
    b'MLQgpn/oUw5PW4HYZaxDgaX3aEn6qufPFGXD9jwuOtwcKZQFttoJ9HhH/GI7ADwM6nR2Z50DfQTVturC3Mv9GZm4pSG+1VZ5ACsk'
    b'YsALwukyJRx7jCozyV7qV7F8l2A3Tljbu6E7wrvHf7j43bPdL98Fv56/9/Hugy+ef/AM09Pdxa9/dfHxs93jh2j30/cunvz8/Ku/'
    b'oPOnP9k9fhcg9Oj5j4H+5NHzT9+nHM8/+gTwhc6/fApc9WXmi3UKLsMjWyR8rXmLOuOMsdHvIBhqmXWp+PnjTy5+8aDOPye5t7d+'
    b'KQlXANFkd1/CW9wUOea3ZFJXCfuZRuVrNqaA+Vl9qTOSlGYvUp53hxxpYvZEe6BdNcT6iZq1MKqb4vy0piV7I8ky50Ni/Vw35Zdm'
    b'nM2mvEkdFO/PPhdXnephcp0+fP7lu7v/+g06f/b04vPHFBUXH727+/zp888eyVTXcSDCLhYOvQvXmDJe4bQJpD2MRpfuztJkfUVC'
    b'yvsCKBtcVKWseh7mcP7klL3bNtik9qCSbebjhC4bOiZnsPgaQq3LX7FVhInMh7jLFZf0XrTPGLdYlKKcl2cT8FiYpS7w+1wQh4IL'
    b'0ylGgEneEovPvW9gat+cqtUcc78uJ3XM/INpzeVK5GCCVKCxnm8WsPOL0cOxPvFyD6BAvz1Yi9rqnhSX29egJBLrD4u9a3gyYutO'
    b'FA108dUfAEB4L9Gwgy0hgycUr1BC799nT1BHj8Q2huW3ubguSAts6OdQQPdlF9fIjgVmsNgTcZM7wOuGKEG7h+/D2oCxwsa18U9I'
    b'5qehKHTCgPr/geM+GH8AnZjsJ1jPUoKLZlk9BIZq31EaWcZwItB49Su/oaih8HqQa6C6KjiZvLoCJN4Js5xAG61gPwr9E9hlAHXF'
    b'XnyksxiSAtTjPUjXimgYaZcaQNH/aUm9FcuWY5bdbK/Xg9NwVt8qwvi7bJ7/QSmEuX7ztZfpgXsdxhNYl2++Zn//e6+/9fobd49g'
    b'607yxAfvWSt//77ZMeju+LcffxP/jF35gIDVUwcVU/w7pbLe0iUCLc+VX+WIZk8GesW0Yk0Et99P7v70SBoU9ZoVZVGsCwDwhkFC'
    b'wFtohTGNzYs82kJ3pqdkEXk+eWUWRpOUxAqTLW5Jylx8G4qFewYcE5IOaIeo1coUtFRblX4393dQSwMEFAAAAAgAAAAhXAOxB2sD'
    b'DAAAgCcAAAoAAABpbmRleC5odG1snVpPb9vIFb8X6HdgtZcWCC07QYA9SCrSBYq2aNFii/ZajMiRxJoiWZJy7JuTahfeOIt1snZi'
    b'p3aqAM7uZmugSuxkvYCLAv0oexRH36Fv3syQQ4qU5BwSk8N5b2ben9/7M2r8xPateCugRi/uu60f/6jB/xou8brN2rpfwxFKbPhr'
    b'GI0+jYlh9UgY0bhZG8Qd88Oa9sUjfdqsbTj0buCHcc2wfC+mHsy869hxr2nTDceiJr7ccDwndohrRhZxaXNtlk3co31qWr7rhxqn'
    b'D1Zvr364pqbHTuzS1p1fG+zkEXv2io2O2YuxcWv6cNv433cGu3/G3h0b7OhycrFtJO92kn9+ZrDDHXb5olEXpMjFdbx1I6RusxbF'
    b'Wy6NepTC5nsh7aiRFSuKfr7RjKhLrZjaZuhbtcW0Hde/KykdLwqA1PE90xqEG3QJ6oA4odkngVrb6XrEXYIOvtH32y+BBbYi5z1P'
    b'G4Q0AhURfshqDpEVOkFs2LRDQyMKrWbNJjGpA2Xkhyt/5VQxJf1btVajLubOpdtwIr4c0vV9m4I9Dfp9Em4tpnc8eKSeRa+1ahD6'
    b'9gAVKcjyR1xqz6mYkQHQmWpkMQM0qfegS40JaYkX3aXhEmRqAdMiEY3e58QpB7oZuMR5L6nlBXZN2iB4H7KcMc+nb9QlPjbavr2l'
    b'8BIYWS6JIvAUJ6Z8RDqA7WzoXxzPo6H4BB+J+nTXD20w43XlXB/EdBM8jYQOMV3S5h5YinrTox3YnNPvytNHANQReJc/cGNq9VYC'
    b'rwtcXABSNjxmzy4n51fTg6PJ5ZjtjJKH2/z57R5wiOLQ97ozyNpot/gyjXqbS0DMadSJ2r5H0rP1Qdfwmt9y8m7Ihiewyf3k1YU6'
    b'NB47d0ruJSaPIhAEsmMDboYYAgLSBfycfvI5e3A6fXBpJN9+k3x+mW1DZ+j0+WSdoxhpsZOL5N+X7OvtueSpg+kcMq+bvBmDAI3p'
    b'wQUcq5wDR+McNQ6AipSgQEhmMHAjKo/Zc2ybenDycMDn1Z2WCmO7x+zpWJN2HUjVc3sQx75n8EDerImXmuHYABgD1wVTpdQzY7/b'
    b'dWEZufDfBg6NTTUX1+ZWH1FORfiGWmw0ZG8uhLpA5zhVWHEdzDi1fRryR65xxbsTQgjXDJ7vxPWJbUbgUgMQZ+hD0K+pN0mlz2ix'
    b'3dPp00NDiDh5eSXi9xk7PE0e7Bvs9BF7/kmyu5Psnq6o3WiLgf+sRwGx4LhCoEpQed/kKjH5kAN+kWmPs2v01pATtzYTk4Uym+ut'
    b'tbLVFS3S8WhkxqSdHU8b0Z2iyNQAb0wevMy2U6VeNCrOFDZJw44f9oln0aIqhR2x4WvgaQgHzKly2RVCajtWXGUooIvRy8n4cZpe'
    b'FVbQhaQZDb5GIjFCqUGeZzv8LRMbT/3AXApSk+YBoDR5fWGw4Wj69xNNgzgLOTr9YBDT0Ow41LXRZWF/7HsgfXOYfHWWvDloCGjX'
    b'ZyPA4yg8IK8C6xZ7t8+dMhm/YrsnOococJ14IX1qIq7a2Ixt6TwxO0JNuMuxRpQzcwvMIJ62gEijFizAh1FTZYrTLNBEgFbqQ/8J'
    b'iEcLoUDYes4ua+VeBCeArKegfmFwAL6S0fThHhsdsJNDY3qyl3w1rBX9Um1WxV7LD6kpB3O+pgdombKL8C1h4WZLLJmcD+X2waBv'
    b'thqBNOAeL31g9UDuIL+P/AK61GwofRxX38rsrvskDp1NFKerC8SldntLSYtYECqJtaVQS2fIEfCWJtniXO1oo4Pp0UHyxRBOd6vI'
    b'Q6lHGSZuS4k8/aqsSnxVQFyUx6xhVZydAhtLiqlSBEKv4nBeGoQKW0/Vq1I6GkF+VJyayWqWaYlQOG9XSkXyLVQkxfkq0tjxDCyB'
    b'kMD9bFvwEwxMDZxsu0SOBZ55iCpjmGLVUuwyg5CsMDwI2ZlCO5AcSYO6BtdkvL2IK8QbC41pabbPz6aHQ3b8zVy2wJW47rI8f7lm'
    b'AEKz/+yzJxdz2XbW5rKEUbdolSUTc5aKBqh1Dqom8qowzWeU+SKd8vCPf/+RMTl/ARETbbgBWZKnU7eh0uM5qrlOQYnJ2QV7/ogd'
    b'DzlEJy8PwVVhftXBkFe24pbwTOAiWy+g6923ycuR8dNUPz+THOcdSnDTcspFUzmcWetReUaNy62pg+D/qyu38+9zj1m2IgkpKdsb'
    b'F8pGVwCuwC+hRINnnr/wN5u1VWPVWFvFfzUDy074fge7RR/z8hMqBJ8HT5ExQ2VXAnq6gsVXm/L6tC0+c7WKgQABlb+7tEs9u3zL'
    b'/IAwHXddoIUECrz1xTF7B7F2G2qSU6gMDfbk0fTxDjsZyiYbO76COTIXnB4ABn3PdX0D4uXlDLEkAWL2/AUfF5Oz9B4nDkdIgnke'
    b'csRAxeM91EVZoQBJzuR8dMOAWnYyvgfTwej2JHHRlnmizU63c3UEnLRKJAGJe3mld0PHhiS5WfsdKPFXoED4e1s9wP/yafXP/O9t'
    b'9cCVjU+1+jJL6T6pFgPi3yKbahbdVHuckLd6kKk+CMSNerfcaOtgtWWGv7RDbC50wdW5Lri2yAULWLOpsEbYosHrRMSaKnwpR7AC'
    b'lAovMUNIPyVSopM1axmKGuxgmDw/NKBEZqN7tdadP32ktq7yIN3fZvCWw2w6a4O4ourXzl4aG8rGKnsAfgDVv8xhZC4mtEKiwA8G'
    b'QbNmO8T1FbKogivNe0TSKee0podXyRdH0yefJaMz3mWfnA/Z/TGkGEZyfgEuVVJdlqd4JYkxX0HPuHIrl+Ce73UGmGOWpLqy1M+i'
    b'YHGyiH88/zYAm3u+ncqhpWRZ3ioZxH7HtwZRK9n9l37gRp0zaxXqW7kbKPxdWtwIH7vuuTgv7Dg2YjhczLMM/h84NwiNq97yuRsg'
    b'9kpwhRm9qhnCX8SMOudYj9P7Hn1J2dws+AtuIeWLfpKDdbmyzJP8QWz5eLcTZD3GrJGIRp/LFVJHwBMWuXS8hVwQBXJc+BmvcQxd'
    b'PLMbqD5GDobmHyOuPobiMiuM2WPA0IyOYIybWH5MVikyH+EmO3AJZqxuwTu5M2gtnEL5P7cdINpFS7UCeOEzOpiMH8u0YXrwCtQn'
    b's4dC/65QPotVuKO4ZAsEWlXIOx5UTlEBHxYX+pPzt7AzI92gLPRbMuUA+9DTHt6bnLweJ/chGIz3ecuS/WObfX2PPT2TfSqcOt6f'
    b'/HcfoBJyIfZsf6W6UVDYIukHLu9Y8NrSD6MZUJB9KX1rIMrhdDjOtZIEm47jzm9z5ZkKbiL7KuHm2Is5SUTNOsFImtlG6GBJ2gZv'
    b'yIewVibcyuBSKjjcoOvY8qarEGyK7ySCmWn/2uelYRRXW4wycIuEdk03ebzixUFh484G7576UGjP4rieCwAWBAQYyjQmuyDgHEzb'
    b'j8VlwEy3WDVcS7IcMGEhb86B99VF0Ls5p9AM09pR4I+MIrLbLfMzRKiMc9Y1VBg22+CZZ9mQFMY9ITMerFPkxWv7yZttdv9MhOpA'
    b'tzl1T4D+oxlXSDcocQs2VBrIW4K3rByK2UtmQmI93GWhiTVrVGhFFV3vOXCZ3pIug5e5W6dZfKxMA9NF2sRar7gGksx++HTPyC0j'
    b'oHm2ra+EJK/Fzax/b0ausNnK2xE3d3+dn4ZNvkikS1D8mHQD5Iq3Gxg71Wu6cA4OG7K/lQdD3tScfHcFCJ2qWs3TSWcarlbPbPto'
    b'nNeNHuMjLDsxFYGS9NGeVrWKfrXeORZLeb7w0gVBISPok6AM3UrSbUWHAhUBILtlEe9Q0vqDoBCeBfgn375KXpzIiFKyYg4bhTG0'
    b'IZGKstvt2Ym4Eym1kvClRxqcWhpnciuTrkAvDRCQEsC5cBfNTqBeG8qViiEH7D8DgiIvb+YqPgHEOnlYyeuxViEs0CkuoG4C5scs'
    b'3q1AL1kGYLCjVwUuCtMKzoxplbitltvWF9AuXT1f/hgCZIo/ujq5gACFCRC8PHs1PThMRqdQIBu/IRvkjzgXv14dp0lQygM5dnxw'
    b'g1AFoepfKvD6s+x3ECpUEXGeLajuPIihdz2eeqjfVITdW3+hmwGFzIN68UqwVfyVh6EoSuamF9R/QOYGN4FnF4CRyZfHxg+ffsnv'
    b'6Xk9iOfgF+X8ehwfMEkHxxc/t/s/UEsDBBQAAAAIAAAAIVxfh1+0mQQAAFYKAAAMAAAAaW5mZXJlbmNlLmpzpVZLb9tGEL77V4x1'
    b'CEibkV89WVGCHpIeiqZGEvQiGAUtrizGFCnsLiOpjgDDUIs0dgGjiBK1kFsHSIu28EFI1FQH9w+J9H/o7IMUKRtBgAKOvZydxzcz'
    b'38xmZQm2Orwe+PGrk7g3hOhwHL0bR4cTePDZBsS9Cyn864/oh0l82oP4p0n0/gCi04v4dBxNjqNfz6PfzyF+9R1+w/SfSXR8EL0e'
    b'Qnz05vLl95f9YXT0pghLKwtGLfSr3A18MHa9YMf2TNhfACiEjADj1K3yQmkBBakaeWJ7oc3JI0qI4QcOYRYIEWHKEsAjHJoBc6V6'
    b'GVZLUloLKBilUqIEUA18xkF4QCXpqJJYbZe0jlsDGaPoEX+X16FcLsOaCZTwkPrSqLKaKq+sANvziE39+HQA07ej+KwfHQ6i83H0'
    b'/AVE73vTyeiyfwZR/xjiX76Nzn4Tlat5gc031mVxTv9FTVEZ7TGTxRc2rxdrNAh9x1DpVnT4bRNuqQQqa9twR53Wt2FTnTY0vu6C'
    b'+Jet5C7hW5Q0bWqLT6OB2l5SHlWcJl5jbNWYIjb+64d37z/88kFRXNCgShgLKKtISyn7nHR0OFG5RSEygddp0AKftOAupQE1Cglt'
    b'BhCf9eK3A8GU6bte/GwwHR1Izjz/Ozp6JgpRMJU7XXHhsHQlkZrreQq+BdRufZVjQz6T61LOAP6UUrtTdJn8a2R8PX0685yQYRHJ'
    b'IPwWRXwtnNHrStbrn0xHQz0509GPYi4u+7345xeX/T/nsu2miGZBWdAgqvNQvq0YLxH4oefBjRuweD9s7BCK4O+5vsu1rml+AFEG'
    b'C5Z9eIZjiT+AfYBocCJIK0g8eW2IGCYCjl+O4/4FfBxg8oTQzjziskb8IVjT8QEGjU7minUtL7pZdsxiN+ymoUJb8NgU4fczE50v'
    b'XjrOUlzKbQcaemI7yC6LM6s8zu2GRSE0s+yUZMhoKT+u3ww5Q09Cv1gNPA0RTxbsSYAp+AoKcY7vKN0GcVzbZ5W9bTMbWN7JpZVG'
    b'zy3G2b2lg6fmWl1Ji5Q4YZUYBuq1EygMlqENSwlYUsPolvrace3EU9e8OolYAQdX9v8eRqUnSkkc1Lx+wLOqjNu+Y1PH/SY1II6q'
    b'MablyrSyK9Row03Vrwax/YqLS3RFfbOq7REh0P7Fa8KqASWzNaH23Z7rO5LPhYbXLMz4LAzUhkYgWVxJA+RLJLTQAWnLF0ofb4Fy'
    b'7dkdQpM9oy+Xl2chkqylHjrIWlWkdsq/RDUIOfYbdaVWsUXc3TrXLNQf86MyM+YBtz20TaxS0oQNC1opbcIGEqeFxNEPlGCNCido'
    b'g0NhljKuNQ+zXVFVWIY1WddraoHPm8KyqewadttYtZTMzHjvZs5pL1QJkouu/it7O/fAriEZ8NeyEpJ207ipU1pFXiT8B+Lhf1L2'
    b'5/wo1Nhjwni+UBwHM1Oo3LyKOyvHFtOCVUHKnD/NiKurb1+Gt6Bmu94mqKfAUJBuJ5hw0RJWDzzH7KaTO3va7+HI6Mkp5S621Eyr'
    b'NShOpYWuafBOkwQ1aGHLcHvLMcDKkZrrE6eAbVL2j+ouw14pLazbf1BLAwQUAAAACAAAACFcpF73S0MMAADxKgAACAAAAGxpbmUu'
    b'Y3NzrRrZrqM49r2l+gdPRSXdVIc0mCWEaFojzWe06sGAuaGLQAbIXRrdf59zvLAYstzpeahbwdhn383qXFfpJWnzqrSKvOTdl18I'
    b'sayitHj6zKMVDVzXcw9i5czOvI5Wduw4TiqX8vJntOJZ5meZXGiqrI1WLIj9JJQrz1WVRqsg5QH35UrMYCHLYi9MD4guqYqqjl5Y'
    b'/aRhrg9nlqZ5+WzFVdtWp8ih57cvv3x8+WWLEOs87dK8ORfsPcKHA/6xWn6ClZZbAO9yKpvolJcn9vZkb+g28LN6TdQCtf3z22Yb'
    b'4trhmZ0j+xBXdQq8Oec30lRFnpKeGhTDWr23apbml0ZQc6heeJ0V1Wt0zNOUl4q2pmXPvANE1muetkcEzZKfz3V1KdMIj7MC6If/'
    b'edk+8aLIzw0nrCUB/UY8+9tm5Xggcp/gT5s5PqVy2d6B2D0SOt/WhwV5KezVpT1f2mvoUb+sHtA7rp/yZ0BpO4yGgGMPik1ISL/1'
    b'8o+oB6xqWWcFfzvgHyvNay6MJpLC1gIqOKj/mhTHIrKOnKWbrbCqkhfD4zFv2qp+FwvdBDEr8mfgFtTcRAnQz+vDn5emzbN30Dg8'
    b'lm3UnFnCrZi3r5yXQrWoqhnerufOBVIpWAOxYdPK8AVypJv5mtudWP2clyDbZUUsgOkyINBq8r94lBTsdAYTBAukW+fldePCz/VB'
    b'bHjl+fOxjYKdfcCDQKt4draUHgreAscWcoiUW1vb9/lpEZ07QufsQH8T4L69AMuTsFBMCTsjrF72cVElPw+SZ+2OvgIa+bZNHND3'
    b'b87WVdo+VWW1+XdVggWwZoNPQivabFexxyh3TBomJICm2kvTU5CXQhrXjADVHAJBWqlCnRpbQpMk3R1GAqGmQKg9QUvyTvoOSk5p'
    b'AH9OQ4Bvfxu71mqXhBlzxpb2R8paZiEDQNQ/v7b1hX/9QSZ4xgAClzs8BixvVnNkKcQVm9hkD7ysAp97Wbzfz6HnTXPhGvY9hJ1h'
    b'rhCG138TpMFDlrFgN+MhRB6ybE8DLwwVwhNLjphtpkYm5e7YIFsleHZpq0Pvb1leFFFZlfzQtHX1kwt7/7OCd4KA8SpYsVxUCFlZ'
    b'VkAyGDZp+VvbSev1wHpdtF7SsLKxGl7nmcSy4i7fZ74CGWEsdpxYY5CEusLocjAlmT3kS4LntVwhCPKurQF4VtWnSPzCHPUUgP9b'
    b'ztZH3xeruYim/VaydfcNSS5xnkA8+yvn9dOWbiCPbbbuxpnoLcqbJ6WoI2tAd/bXH5vJgmMu0K8/1uQ2gRa6NYQoMP0eW1Lz1+4K'
    b'tbT5ME2/R06M0wYqX8qCDpgS9pK37yIf1LzJy67CMNG+R1snHItLLZOtEzQLvjclQEDaXBfbdSlJcnoiejeHUATpvIFkc+5f2tpG'
    b'UgY+UNdg3B7ZhQ9GhiWIUKgcWJmfhPVG/S4CIbchMqeTvMzyEqJiryk2lhm9ohqvV814OzXRwVsCRDSEwynIclhmKERtnZ8G1q+q'
    b'wFWIxPYJ8JQXORRSZOt7PTOQZI435JWxokGBfR8giZciJvHozC4NT/+Rn85V3bISKf3XT/6e1ezEAUWPsrO/DRo9LNml54FJbpwA'
    b'SqA1ASkU/Gm7W3/Q8O7B3Q59xxkfDNcfPr130A8FRsTbH9yvP/b+vYM7z8ODtjs9iKF0ZJmLJ3150pmenElNGl3XVt3Ivqssa3gb'
    b'WSFdOIBGBaXrhIat43/442cv+Birurlb8ulkIMq2PudjnkFx6yyt24YHKtGGQA1S3sWLVYaopeA9KGFcYht5FVug9a2Kw/fN+s49'
    b'vB4Bm6iGOGS415qd5zTCi/YpgqqqtSB7Fuk6ilgGtHW6/P36VedNB0UxyszQxFHf64nXMsTkB5LzpjUypvWlxBwMBVHQi3ok49XO'
    b'D719slApCbyYuKdotsmlroFwVZmsmA+t5P5jYYdRaOxCvsuYRqRO94vz6mPnpPssCxOdXkBedVXcNzbR66AyIvwzqzQdLDWxQyJY'
    b'z2vezpynn6ld0aoeMKExeNLwAvovWcUEtq5itvSxGnzaaos1cNcjP/EoZfXPieXI5nBB2W7ixT43lQ28oGsoM3GDkbRQTig9UGkD'
    b'RJyhbgMRLLAVZVVyaayXvMnjgneQbVCGER0Zmg0td3JQbywVhtxeSHmZ5gmDPrKZzgl0vyh1wKFklDrRDqRjzMCBNyi2xtkCuCDv'
    b'hInlfyFT6iQEnAnjztbjJ8PJvQUnNxWCNfnNZsW3DRsm8QVCXdkt6Ez5RZrwIHM+o0GtMfQdx1RpqEmSFGIRbDSrZnu1rHGDgeiI'
    b'AxXQCQOdpxN2qOd6ngwL5qG/bSkGQDGQgCKF1e8TEljMY4gtSqIg3wSqpGn4kVvugpV8ToCnScaybIm/0blpllJhZdI20alinDmP'
    b'spDCbihpfyyKOssSnwWaT49S39kbfMotD4Fe4DXLuJ0kS7z2EKBO5+0PNWWREyVsA6+YDUhEsqHIC9099GqTEGbHjutkBhs0dHce'
    b'06aZ8oxdCl3VDiOp31Hqs7mUWO0MN70ewmEth0LUKi8naDCTqGXxpWA1PuuuBXgG9F0/U5FTIgw+G2/rv7xudlifQYS3vXshfj7c'
    b'2fkQi1TOR0lCVhx5udVWZ5HJtNZDZ+8wbchyoih1A7+T6sSxAs+LoakCwoWEcJXEN6YMi7DOrGnmsHB1DgtHyVNg5DxM4/6f+lDQ'
    b'e5tUZUhvlaq+FOOJafTz5zbUQ2n4f350OH6wRNqJajxzvfTLS8iKyWQY98i028FRt6BsXHDE0IghpaLkwFSMqVnJbi+qQNeI/HZf'
    b'TGOUuVdLD8SS5sSKohNUSuIi5zfLmU6R709ug0+VRWP0EB/KZ9N2RKljjmHR7DfONgAHo+hgZibz59CHQPdcc6iY0ChuJ+xHFCyh'
    b'QjObHPuBwAImNRFJQC9LJ246zBVkupv+BDZ95JavX8F2hpoL7AsOSy1dQzHsmyERRtAngwtWFI+4B3gFgX/a5LFgB5vvbVwEwTu3'
    b'P3eayqEtcNWFwojE39P85Xq70TvnQsOBPcZulMt7cL8iyEfuXfpIL3c5JjDpsEIVyZGVELca5cOP+58GFU/BxCqlUVv0Sf9ri7J8'
    b'+fFwND9VKcTivMyqbn6VNZU2qg7C4fXJg7SUgfEBNhmqAu38gW2Uyh/mESHmadW2GPX6OoGlTWfacG94GLap0fvPbv2ovPWzM7xd'
    b'VLd+8fqzV6BDX6SV/YgX1vzMWfvkbSbZaj2RrT+DLJxnGPUgm5+5cByDibK81vOTbuIX9gSk/bHgDneuxAx0gz3IazL6mWsyw+fG'
    b'xfCAqa3hxPU7FBCwmlFR2x5mN2JwpkzIVxZk3qxEq52fhjybXnhAprx1xzKRc9kepZSfqjRdk4FcjSCO97rrES/EFh0I+10u8wI/'
    b'nJKxDeczdkpcRcXkAll7ChY8jnTtj9GmT5hsYJqsuF2eutqixzzqUeHVbwo0sZbKlFZdveoiZRdO2/OEFcmTxDPbvCa/ktEliwKL'
    b'P4Hn9t0wpD6oBMYsUXz/kTxSbvdBCwnpHRhDhxzWPvBdAUqZXpGy+B5l/TGgmDj3aA4IxQhvwc6pmAX6+33f3shzunt56DxP9uku'
    b'HGEdpU+9YLSH14L6J9pDAVdlU6gpCWrlgWiizoOgk6JqLjUXZBb5KW8fSe5mb6PDBr7DuKHAj+HhfMDZZ3gdcOJpzp6GKBRiFFp3'
    b'/Sc8977aGX2y4+ywFd7uvEwpXH3pMp7EAkp9NW1+5yEGtSgyYk9GD8MGR9mk+DOaQHfDrHz64vZEvj8lcBI6UHctp2E+XRIaKBuF'
    b'pk4/IjfHkNEkrT1U736inJbPlgiGnlE3gaDqVvM99MOzzvBjNAGZvJO4IYBFdPgIYDy2CJRK+mHAlePufDBGjA571q72h71edarb'
    b'GG+lIxp/8xT7kMMy876qj6djK5y3BiL2jt+Oi3NdYxu7FXmjKnfGjKJip9x2nFVuZj3XyHoalz5sZh5KvpMb2QevJw2Dgg09Nipt'
    b'V+GQtW7voV5ftUjjtZXu+/LzJiPUTN9ImLBaZ9k3jQLmE7ViPAr9dOz5xsTeCLVj+0DmJkN3fx57jAQjaVDfbo1e2QMBS9/AqF17'
    b'sWuIP+eaZ7xuQAfpJeEp2JZIyvJx3c2+Ofs+/1Duu46Fw30/FpjDxfz4Q47pmyufK0y+Irh9Hx4EIU52MOQbt9r/BVBLAwQUAAAA'
    b'CAAAACFcPqPStfoDAABuCQAADAAAAHBhaXItbWFwLmNzc31V246DNhB9369AiiIl7TriuhCjSpX6GVUfDB6Iu4CRbZJsUf69Yy4J'
    b'IWkfQrAZj+dyzplDy4QiDZiLVN9OT0gFhSGi+aabLDuyokgJUaI8TXtxDDHu5bKSim6AFyGuLoKbE/Vcd5sKLStmhGzo+Aa3j8Nw'
    b'wwkYF02pnZ4L3Vbsh5ZK8NQ+iIG6tbYE3XZ1o2ngbZ0gwZ+3TWumStFQ13GdY3tNDVwNYZUoG5pDY0ClhWwM0eIfoF6ABsPyAjZk'
    b'+hW5aQUGrYhuWY7304PrRVC/RIWfG1oIpQ3JT6LiTj+meGZq96jJ/vbuWMXen7qXbT9flwGatFKLoUIKbKnOkJ7GaHNW5Tsvaa/O'
    b'r87oYTik5EXvfwmi9rpPa9GQydp3Xcy2Ztd5I7AmqTyDKip5oSfBOTRpxvLvUsmu4VRh0Kwipf3H0u2gqkSrwWHGidyt/X1uvAjd'
    b'HAP30yjWYHYKDZ0o2e7TTCqOdTSypR6GiN0V3Nl4mX8M2DI/fS4XObIMDTsDqWg0GOousTLFbd9nB8BLcPpCVBVtZAOpNkp+A5kO'
    b'HYIoHeIafUvbUvPjHHz9uTS0G1OjBrSMTkcLumFh4gOfvoualbAyCCOeFP7caWGcfrqIHuJ5uxZazycIZ/rElEJIB4fICdO7eRAu'
    b'85re6vbEtNAPr95zlv4huD2bvqSC9UFIU65kS/BqLi87Sw9Ev7NJwi+P5/u3LpbZ/p+PwM9intxRKzuTyxo+x1WrJO9y867HQ28K'
    b'qWo6vFlK74iFlX3MCFqiJ4Aw/4pmaFlcdpp+zSRGDgiG/01XgxI5NSzrKqbsWq9ic/oFzjdu5vm+m85CU1RwTQfJIAKlRs/C8Xen'
    b'jSh+UHVw2Zh5u2QtjTGGlnFLchuP43lzUA+hqUQDM/csNNchCacfO2ppOdnZ1+dssTJLjuadspT7w8oIWl6n3gzyZ5Vh+X2+cEDG'
    b'vRBWq6gXHaJt+lbC5vsnCY+OYRgfn+gwuRo9JeHa00PWVq78OMpjd1WGg9ADW+AujpssyAo+M+nVDOv2gpTnsjzKtVCpZbWsdsxx'
    b'3PE6pGPLPTc2so1NpsZS0ZwQZWbZZf+ly/7zeHHdFCPTmFQrxQCeJQw9z2N+Ps9K7vIcIL2gosAwjQDDvCjWrgL906IeF2CL8ZtR'
    b'Hfz1zDx6shq/2itk3mlyFlpk1YoNXuFnYbjqFYsZAJ9iG2Jao81C3tnEfpxxHiS3j99rwPGxswNngnWCA2jfP0/E/rl8txVLF18t'
    b'oyzVwgXVopcTYuJQ+OBQeDd6SNGio8dnpnp3axxO/WJ+evGCl+Po9f9j9KKP/e1eAWxNAUoTBXg5cFLLaZrb5VwPK7L9YlYNiLx9'
    b'/AtQSwMEFAAAAAgAAAAhXPEq690mBQAAJA4AAAsAAABwYWlyLW1hcC5qc51XzW7bRhC+5ykWixYga4qS7bpxbShGEji9JEYQ92II'
    b'ArwmV+TCFJfgriQLhoBeCqQpcuk5RXsI0KKX9lC0PvdxavsdOrNcihQly0Z9MKmdb344883sruO4pPuEXD4ihI4UJ0rnItB0H34H'
    b'MlWaqHF0dEy6hMZaZ3vt9mQy8Sfbvsyj9lan02mDHNAAH4zSQAuZkpynIc+dWCrtkSyX4SjQyiOKJzzQPJyvvWRnPPGITI+NxDVB'
    b'lG6jnGUxuA1lMBryVPtBzpnmhwnHXw4NxZi6+0bBQP0gYUodsSHHWDMm8lbK9UTm57SOUnqacF9x/TqXGc/11KGtlkHncqJoFa+f'
    b'8DTSsXVRxBRzFoo0Ug8Lq0SviKwU2dAGMidO4SLBnBA5ID16++37m3cfb99dkevffr1+fwXB0ZvvP978/IFc//X2+qfvCLze/vDW'
    b'rP/45/XvVze/fFNi+2U2y9i10AlfE7jKWFpGTgq0r/mFfi5TDQDQNKGVgPnHsSyDcjtGwarPaik74+HDsgXAFYmCVVqvQBCzXN9p'
    b'8OjYMWyFhCAry9qhDpb8qQZun400d+hY8MkzeYGp65AO2QQim3/rdLKcK56P+VOVAVvfMOA66qcy5evUWC5YKxZhyFOE63xUwc03'
    b'CeiWi6/lCXyWwFZ0BNkg/o5L2k0yks9MkHVlJUKOmrHQqIuPA7L1uEP2yOPtBWTGdIzMTfmEvGKZY2OYdy2Dxxhy6Yiw4k6Nmb1z'
    b'PvVIIlKu+khQY69CkkLkg8YhC2IHxRgRPovCvhRK+1pGUYLJxOryYRYzJbDtwDjpdiEDoTsn4azGpnmYEEwK6XegXT0iPJOAJtcT'
    b'PkCSoMgYpejBZIg8kzLhLEX1Hsr7c2+F6gUSHdUPyObODmRx9/MdcKKhrifW5IkDplyPTLFgtnaOaNgpPv9+niKuajuTrEX6hBD6'
    b'6SvyyeXFDP4VgczIc3i3YW5vYrG/+LJTk3t18S6Kd7dQPAXJDlAd307XeTUFQ89FncKIVxaL2uFsMAIK5oslMWQRL9bQWcFFO/CE'
    b'rnBDAbbX+x9DiSU4HgzgxXZZSwUMOBa1YIuS57zKWtF1dhChsbkk53qUp8ZBfTTN26okq2WTWxJWYTi46AvYrnpNzgGfoP5LqzDL'
    b'+m5tnNmITHju0qQ37DSDHhMNyv2VbYdZRBTODY8MWKJ4v9511phmevTAfQn/CvzCwC1KLUc6kEOsdr17FqtuMc3Cl8u12huIUKbi'
    b'MMlnp0sRFPuxltlCc7U3Oxv0U7rf+MpQ3j37HSqwKMX+ed82h8UbpeuMIcfSqJ4yY7mxJU6g/4Ekb77afpHA02bAnGtUz+ZAZyYL'
    b'g5T2698D7hvGKlaKRMP5KUc2zueVnVamIpgiuyVs0H//+ECX0mqpBwmzKbFf7O7XmVmAV87b1S0i5mfF2qSTYm0moaG1rB0tDN7X'
    b'08zs8la6KFw+B9hwGrg6eWqTuMEei13elHFDR1p65BgEaWQb3qS4PKy6jblukqm66wp/r19jgy4eg61vd4OSf/4m1dGPbhQeeyhX'
    b'B8imPcOlAlid+xaA4xqwmXg8qHWL9+iu2Jo6q3i6EPYinoXh4RjAuOPzFKhMhxLuFrDCc+o5bvfJ/LBh9R9mADphzBsGlgt1l4kB'
    b'EFT9T/dnyagZ+cMdB4kIzgvt8q6z5LjWlcZMeZS2z2Wv9UuNVSzP5B5aKy8hcAnzc54lLODPY5GEcDlzjJYBYLNXXH4NrQZHw+5l'
    b'cYOb7T+auXhO/A9QSwMEFAAAAAgAAAAhXOh2JttuCwAAyiwAABAAAABwcmVzZW50YXRpb24uY3NzrVrnjuM4Ev6/wL6DbhsDtAHL'
    b'o+ggA40D7jEW84OWaJs3SidR7Z4z5t2vGCQxOfTMAR0cWMVi1VeRejkOZdnnHca1T5vTqcTetSB9W6IfGalLUmP/WOKPPSrJqfYJ'
    b'xVWf5bimuNv/e+gpOf7w8wbe1nT8+ITabN1+7C9nWO33LcpxVjeXDrX7itT+GZPTmWZx0H78/POPF2v7LDvgY9OBGCPfv/7aX0hB'
    b'z1kYA1tJH0bw+oDy76euGeoiY5Kizj91qCBA9JoPXQf//9WUTbdU3yy8Eh+pR5v2a9p+eOEK/i5/hZpTep+k7pjwv775TP5Lu3PZ'
    b'Dw2lTfUbh5cMfuP8vyOCxmGSQYGC3+EWIwqYk68AZv+scEHQa4U+fAGlTQL4W1xXPWCU1DXurm0Dr0lTZx0uESXv+KeNzXkROvRN'
    b'OVC8B1tkO9ifi5UF+yOA1u/Jf3EWhvCxgviIOUWLioLUpwzQ623AA7gLEOq36IS72fO4y93wL4cnMpcLE7Yd6k6kzgIv8NhuOVNZ'
    b'9lLERY6xKlosnW/a+TCAPmvvyuQVGorXDvEPTVfgLoOTeXB+UngvcZKs04PqiS9hGB6inVzrM5MOfZbM4hzWGB2TPY8tozerwqWm'
    b'cBBDNNHCaAvcKP6gPlfGqAbO4x11BMH/eqhwR/KMosNQArbgfQ9s/y4QRX4PsmO/qQj9Niu9bmr8D1K1TUeBAaxddafYBzG8GSbL'
    b'+bNjhyqIUkIkEO413KwBVMsclflrGARfPN/LS1S1rxH7OFlF75flBrS4WCzczMUZpUoEaQwnXaar5P28TAFmOuEFNAwW/+5dZ+0J'
    b'MqbDZQhkl2UUMjIHEalOo/TRZg6s7LW2izynIlqgff9O8AW+QQzX3nUEuJAjYWKA7CxaLwCUzFNt/KrszqF9mgjguoxXG2DEULmY'
    b'YK7JUTVgUrB2PwsBR//pWqCi/ZZ37gw1MC/smhK4i919EYIypjrmf4n0aCdNj0uc06XjG5co21kU/1A2+XcmkMr42DSUwWWUd80C'
    b'Kfyy/KgHIB1oOeRVvwdJCN9SnINFsI1yeKHzLQdQymzHVO6xv5qdIgfqgM0y4mCNUhOs+uYr+YID560g79mRdD318zMpCyMOqoA5'
    b'IFAlBA4R8gJ2Xljis+oiY3/0LZU9vFY9r46cFndQcVSozrFfYIpIqSlnJy0sDxlwzWyYayXmIStMIeZIJhC9agysuubiS4Soi18A'
    b'A8ehZwJSQlndpQPrznJ0gOW0ELGsGWjeVPjbBAeJmdigl7Kxk0JA1E6YKICT7x22E9teZVxnhR2DC2zjRZqfqasp1z09e9cx0ps+'
    b'IlbnuCwd4U96fsw8nynbcIvQPCJ4eAn1anOBsDXpXwf2TpoPMMqDkrRqzKHLQjTfyHRlk3WOWtNesRk3S/CNAvc8fWUZOnKXVbQe'
    b'2QRQALWzrqRoCZeN6SBaW27FZOHVsu833WEkEfF/J/x3FxhE5mEAQe1AtRC0exSC+PF+VIemvNoWS1Ys6LPctZClu/tL3Qs7qNGE'
    b'w4Lrg0zXU0cKH9weQgF0ElA9DFXds1QLddxrsAyPUA7Kd+EuYkqKviy4q5rBm9RwwF6Jv7Qb6Bms2BVLSwL746YY4OMDOHKvlQAV'
    b'ovkZ7A/rnSgT6rdMBvbKUU+9uZzsKZScORfd9A9VKIi6EkBsmRf8dB1oinTcNQNvayC5B/lK8E9GwIoA3X5rjhyes0MLbEKNb1bw'
    b'/kS81n1fiCKyY9P1o+AJF3ynRxVjrVeiAy6vPPwXpBMSZWAiV4Fxh41IwMs7K8Srz2XoF15hwoncGBaNyWuy1MC8UNLMhgOIxSMb'
    b'QIK3z+rt1jvHSuAXkSiaOgEll6iFQaJrVrAD1Y36l7UniLBaRwCFLa/ehA1FuNer91UUOfl5HDBGOIv4yXYMYVYMUEi5eZfOr2S8'
    b'Ug4U3TiQ11eoLNWVJgQJgv810x7YSrqf69urqzyK0/EUnna4LUsjkeU9EzNPFAi9mg1Sc2P8DqeAkuRGnTa+12sEcLeJ8O+mxfW3'
    b'yTcZEvduOAL4oBEP0uM0vfFCE9AO1noA5KwFR+jn+DuwQBZ+jZ31upvhkZR0hLbGMZqYSP8GrzxmuC4e8zTit85Wr9cZeXtuaLN0'
    b'fcijpVWj7HhBKCrlQHQnH/qKkNeMUcRrDiuocv4skpp7DqQwSgwdI3xRh/uhpBM62TgkuGNlNMAx4IUxDNg76lOVfw9hRvUizUuE'
    b'1gWk7+fsDdNDHHyZ0raIe86U3SLS+QdcGNEj5Sx4BRHw+kKxRxhrCnoR6KxQezWLWyUZK4CTuWBSZmy3dC8STLxKgRBohl69sSgB'
    b'phSdhHn1bi028jcsrRB0P8DSCJdz9bcJ5oKKDRice01JNOA+vFd6YcipsXZ4oBkb0es4tlWRZAYBlcBOnEyCFuPiQcLkat3ajDsG'
    b'mBoaW7V95yJ4iSm1zADjwp3UqMVScw5u/XiekkXcV6xhw5rXqKxBSAN9dMJPP7CCwmiebB3xVZ6GJNPavAYn9bG5qvJ4FoI6wM5k'
    b'1FSs0a0UWkY9oxpan94UU1tEO5RPYGNJTA1ckZkngeBMeqiHfggwa/JEJm8oxxqlJmb13PomQ2hdxHqWL0YB1o71kMnysumHDuuo'
    b'K0lFqF47BkaBEqd7o1xwDIUhToupsCuyeQ9CG8v8sI3Sk4jgpif1CpH6PqNwG/C6a6tzWrH3P++Msv/8w/McM0UN/Kk+0o01TDjG'
    b'3TO8Vd7sDDV699A9Dzdo1CHhTa/QYpEeqaaoY5aF0xer/wwEQ5IXIdyq+FRh7E5T7V/U5CA7tftVfGRU8cZu0urzUIs3DDosUN1f'
    b'7KjiWALNnQ7sJNW3u1sCGjs/UYKpnaSx0VMdjqUbo0rnE/7iETMgNZT6XDco6LWGkK+ARNlRe1KqbjAOY4xsvJ3Kj2i71bODnMTI'
    b'QQwPJabQz49AFYQ/bLqFVQ0fdQ0i7c5BJYFAyrSfnVH/OlUT1nXJYnmbQmRlm+Rpqz4pwuMN1Ssdew+7JuMq2ZpZzF2QJbyY3/Eh'
    b'd2oVCEx+1Y9FKISfB21KlsmecLzum+OF/KC3O2XpPZreHBa7Sad0mTdob2U9YTsnW2Edu9kV51yowcy00/8fCdYWY/qcM9eGJ30P'
    b'1YX3Ot8x7lJHVlWGBd7VntXIuxI7/o+aMIYI07TgLK4S1OtCPone3uXmvILZ8Tl2mvII5SQfdW+RrsUIfBLHKKHS6LYo/VAB5n84'
    b'mMbTEVnTeOc0EiXahFzwYBNJMS+SIxW9CpICpooZm449RYB4Dijhkz5HLTaNaVUBErg83H7WE36HsTIQfnZWY+3JI4rI3EqA1q9m'
    b'jfsvd7molod6Wa8xO4eKqSM7fWqpzoyH9y9srGadG/xGBLuh61GjnzWjEh1EGEhTJTgoYJtq7vv1zAPQ3DiUNt99BhOy2IrNcbL4'
    b'nl8+RrKOf2ZLNlLWpnlf/dByO6GfJLIUoWc3c8R5e+WbDCLGNeZ6RIBlm3Wg20YN3LbFAlvQS9N958+nPaXksT9jSX8ZOYZYGhWb'
    b'NWZ82jaN3ManBPhYRq1JRTlqTCl0Y6nOt3Sd4I1fEBf8Okm56JqfotEtepv7dZ7c7m9e66hVtLPk5pAzzX1D2nnHSN9Rv9rfy65Q'
    b'nSY/Zv6mNAYH1JOeT86sZ6s4pX/A9ALt72QK8QCkjdtbe8nmc5pUGx3GQwbj5MwaVXg3DcrUFk+qMTSm+F54k8849ZwdKzLmAtqD'
    b'WMq6gO+nP7xl7TMd9W3FmPAYb0z2lbuC5E6AuNkePxVH7Pj3fDdmt1pKtnc8PPLo4noVRsZ0J2WDI5d842MUamllDPxcz1to0kur'
    b'rr88IqrZFTIjeY0XkioObSrxsIbxpKPhMyZuV/nQvWMfdRgZzzck0XjjvJH13bN9LHsaVd4bwM//AFBLAwQUAAAACAAAACFczgVU'
    b'tCAMAAAQIQAADwAAAHByZXNlbnRhdGlvbi5qc51ZX2/cxhF/L9DvsGIAgYx4tISgTXwXSnACGw1aN4EdoGgFPazIvTtWPPLKXUq6'
    b'6A4wCqUwHAdwAzt1AilwGrdNiz64sRuoQD5NH33Ud+jM7pJc3h/J6IPlu93Z2fk/v9mzbYf4m+ToR4RYOWeEiywKhNWB70GacEHC'
    b'NPDhXz5gifDKD9djhv+5ZDcXIk1qgh4r994ZvRfaVjePYx5kjCUtkfZ6MbMcFxmLLI358mNAEUYiAgEsB0WJusReUXeR8ZislBwc'
    b'kjGRZ0ktLs1FOqAiCnz4G/RvsjCitmUPoqR1EIWi3766vj48dAhNQiJX+yzq9UX7J8ZymkUgCcX72zGs8IAOmaMk0UaJ+DCmoxug'
    b'XfMevdEapCFr18rrwzETpEvjeJcGez584MwlPOizMI9ZWC5EScgO/XWXDDO2H6U5/4D2mG9ZYLc8y0Awf3vHJQOa7cGZ7Z1aqATu'
    b'9DmLWSDSzN+sjPu7nGWj23rdLgkMbYZwQVY7AySmgml/2FYY7YP0isiLQt/qRqIlv1kdtdiPwpAlvshyplc4E9cERBK4jNkWeIpZ'
    b'rtXL0nwIrBaR0CyirZjushgIz794OP37CzL95Nvi5Hj69QmZPn/x8uyZ6QC0zVKJVaBApCXsUFxOJSIRs6VkfEgTdTPe6YnRkPnI'
    b'V30quXTUJqy/C6GJTrL++4cHVkdRNpc/09QXWKA4fVE8OSbKEHC7ZHMB/fSTp8Xp/ZpeqrTwQLSPrhimcSSYVku6gw6HLAltFEwZ'
    b'RBrP6SxN0SHLumk2oEnAZDRYjrfLYIXZkqHhqz7lN6pM8G3H33wnhYigiV0xrzNF34FZXu0esN29SNxYSFMnoicTkXG4Ga7u5kmA'
    b'CUwo/LfPPqAJg0qHZY7omkGWJIj12kGa7YHbA0Y2iYfagIIJayepsLdVrO/ohJ6YN2UMDH4T8pJXN6ks9cAs12nQt1nsb7LYy9gg'
    b'3WeGa0IqaIvHUcha6SASluN0GvnduAYFus0Et1Go8iJlafCRz/1N3JjNegdLRjLC7WtZRkdeN0sH9jzltTgGYqlcyRW08m0Zaa7n'
    b'eVhlOPjQPlJL8ntb/vW6USxYZmv3OhPNhh9E4Bl1WRSWIgN7Cg1nPpDaerty1DZIYFvTf3w7/fSMnN9/UDx5RM5PH0z/emy5Pdx6'
    b'Dctt3OrG6QHYzjXIp8+PSXH8r+m9v2hSjwcQoy3OpDGBeqfTlCaDSh4ILUklammLKBnmgvuKlfpiOZ3FAhef/3H6/V1SPL5bnH1d'
    b'Xo8ZAjehj9Ga6BMUCn2ftXSFhNWhjBVkA/EyE5/9N4DEqClrFim++nj6BFRUErksNvSaNPSjCY1HPOLzCmKPVdZEyhb0Hgj0APM6'
    b'hdLgGJSzej45Of/sLlr65Xd3iu+hXP/n+OW/H5Qay7Rs7aY0CyvnFJ+cnP/pMVEnoWw9Kk7PKgvJICptoReHWRrm4JbdLD3g0HkM'
    b'/WoNSyehvKWLaKsLDTVKeiRkgkYx38bdHdNpqLhSUatlJAiuzyeI5FsaCIrEtkzgSOcwMHcN7+EefIQjt3FXOmdJxCyLWeCM3YZX'
    b'9jt/dPLy+XHxxR3y8tlJcfzEIIwjqCCS0vCXMvo3PxRfPoRmeqe4+xjPFo+fFs++LXOoiowafIE+qah8gLakaAJuLQ2vOEouzuLi'
    b'9/+UIXL6A7j85fMfMAaKz1+UCsRJiwvZTUpNP/60uPf0/N4ZaeS/QZ/mAoK+Di0VU5ByQIYXAHKYfn1qHID+HvJKK1joRxy0GgEU'
    b'pOGCdXMJ+k0QpzzPmLkqbW4aJWRdmseiXaquNyYLanmUANqQtdFFN/Gqomuwh2vqtAKGN6noQ04d2uuu+hglttxB9bkXs6Qn+q2N'
    b'mRLeTw8AtRwQaBw20m3LIzu6mrsEQGlj3+vGFHrZUDZz7Cg9pmk1XzjQaGtHUddewWs8aPc2xvgRxH4Tgcy2OdeyykbnDXOOjJzO'
    b'ZNKQXDYZ3xRZrkDNI9aaUnxtw4GvV+C7YQFtsq6toJBRLld8X7JwyNyW2lBHJUQDd9NdxObK9r6/rqDY3HrD9pqBiY0lti/XoQ0G'
    b'MeX8FxBfHg0BTCmj4ImwBBZmmADivoXjiN1s99BJDHi7m4YjRGnvpLkseO/GOMXcAhq7YdFumgoT7s90F6h7dIBFTdFB+X8FnmqI'
    b'qmMTJfPUoqv4gHgAlActuSPSoVvdD5gujaFu9DSs0ws/k6c3D8DCEFRRkrBMLZEt8mpnSZusayl1Htrz3FpvOBA6leAbrpJ6Ht3B'
    b'cPybFDrCPo3zCnY1jc/FCOLpI6DyJdWm7129ehXktSyQ5TbkQdLT5+fYg4tvS3Bb+XhmMGy4EOfOBqy2IYfZ4TCOgkj4uD0el4Om'
    b'eZAlKmyrKbkEzeNxebpTKmbEqBrdYZDrvQHtFBJX89HWVTPQonEDkohziGlXK19e0qxOuqnLaXoBoCerq2TlglGhsb1kVjCvg2ke'
    b'Te6XwoCD7NJY6Kxy/PzbV8X3T8n5IxjFTtCBhphIdmNjA2fT4s8fT7+5j/vQeo6L717o43rdmd2wqsqkzdYsTVo4h8zvlntlSNfT'
    b'xoI5vH4r6DQjdTbdq/nGaxShLcP9al5ZUKVIlRUbDYciO98cvCqdV3TkjMcrcnypn2+qBxwNQ95HELdgkrkc0yk+e2zk64ljbcGc'
    b'Mw9ztyTO3bLqpTb0pzXbFGirQnMl0XhsWbV65pMNOBNkMKYdXbNR4fdk29DiQfuYgeUypM17ccHkDaWGZoL/KhJ9e+asU+GuLXLp'
    b'pLfImIBjPFySMsreXprRALOl+iC7KVd9eZuUfZA0H7LAJuW6ap6GRTb9dZDaWAA2l7tOeV+DcECDQTpgLTVFQEwAww3sBDUCk56q'
    b'W+rb3ltvvTnrJuznfnPSrqTu2ka339xwZlCcBHHmbfjqR4dQa6DwapsAcrLlshBsMBQAK/Snt98qP62tzYUOyuvXghsCyS3Vbpxd'
    b'wLd75V55b9XgvDd/qnAjDMsghN5/XTJ4fWN9fd25Iv+WDMoE14TmpXrpbR94mrdWNtbdVvXkXzuNrx+mAGDX5/tg2fWqNihxZdkK'
    b'naO6K8oylzEIDS6uJdFAvtfeQPBiV80U4OTcBYIN7ZDFgpo36HKpndooS5fA7jXJy20ykPjbaOmlmhJUAuK7vg+0WFsZABHbCqAP'
    b'7VkuPo1J8eRxCTQvp9VI/8oV8mGfYaR0c456gj2y6BCaHX7cY0TANCOTiQjodYAE0rzXJyIlaMIoY4RC0OPoJ4Grp1j+nLEhnGRE'
    b'vppUD/dyCXs7SMYy8tscohMCJSTSgagyoV3cGTAKsxIWF9qjUYJccYqADJ599SGzDzMXq36kvLLRmbgYB9IEumMuPUf5KAnk4aoI'
    b'6K4PkdB8lu/UYdjRsTBpwCiNoD0dfzXeGI9xWaGQW7ObDSh2GBngHb/NMDHxzPXGtmIjslFVIECX5QBpjtscOnIIPaCRkskLwBIV'
    b'tyrfGVhFZsqiF9fGK5ItrVOxxC8VT+PhQzKsrC6TuXxRMC5bqpR5JwQqgDFS0xCY4tKkxzG8MVQ1cuuQSHCSHiQIDnSbqWgSjMaY'
    b'6CJV8S5hmPyNwJqe3ceXiy+fFU/uEBPVFad3pAzTxw+m9x6S6zyoseH5o8fF8Vnx5UPPaj6aTCA7wYBG8EkzTBrwXxcP+bcyx3yM'
    b'g0YgdwLQHNfVPC4/egiEAGFcl79iWaurVdBfEPOTS+/Tv+ZV1xmRrXCEr24HnALzYwWQ1F4ZOFvehXBudbU5hmD5gSrC60HEqcNg'
    b'McBdBnLKK6o3jBRiIFNmkx8BvSlSR36V2FDbadLo7jN+qsvRBcarIzXo0wRAm1tyMX5wmT+msveiw3CtDuD501Cuo48a1EtJYbTs'
    b'L2Rez40Lquy8KkapeBX66hej6geY5b8QVyQKfePb1S2p4Pu7kOn7cEGj0l8aSIiw/+8nibUNPP7LfLAL9y57ExiPN5xNhEpzqe2l'
    b'Sma7UqrS6WaufoeutMqgR2chN1TTKx4H2Ku/+Jvqf519EMtyQFxdXVGDYqV/gwzyrfEdID+cXPQT/quo4B7xfFfAsTZmhBv0ozhE'
    b'46uvtHwo4DPfb0jc3t621DBruRZmnrUzuTi445SGC7OoC6pCncE335EHmZzYNZGpxMTBvz/+0f8AUEsDBBQAAAAIAAAAIVwp+BT7'
    b'riEAABBZAAANAAAAcHJvZHVjdGlvbi5qc408a5Mb1ZXfU5X/cGkqO5LVo+mXXp6RXMBC4goOFKa2NplSUa3uq1HHklp0t8YjWFc5'
    b'wVBOgAKyOJjEduxdssAuH2bBgLeW/bL7T/JxpPkPe8659/ZLGkMqWN33ce655573uT0759jqt1+svrlDP3cfnv7mIVu9fWf10XEd'
    b'f08/us1W9++c/uHm6u5tdvrBHWhjq5t3VjfuLD99B0csf3t7+W9frG5/svrofbb89N7qm2O2unH/9I27p7fuLN/+pM7O7fz4R5VK'
    b'lXV77PUf/4gxbR5zFidR4CXa7o9/hE1eOI0TNhu5MY9Zl+1rJ49unt6+xZZv/8fpvduazrTVN5+v7t/Ap+Ubvzs5/g21ffsZIE5P'
    b'Hz86eXj95MvrsAmtv5uB9OeRmwThFIE2DENnzYb6p4H/tBtGfng849x/YYYzCA9TZxaM1JlZGDZ2pxLP1R8/ANoQWt/cXP7ld4XF'
    b'h9xN5hH/OV+IwU+7UcTHr7zMJzMeUdcrJk695B69cnH6a+7huq+8GPE4hr71nsuIHTY/s/DG/JWXgwnftN7z7oCPxYrL4+PlX+BA'
    b'b3+2fI+It/r6zvKd6+mR37q1vP/XDe1vvavG55ni5PhGYb1J6PPxL9wJ0eJ15ifnmXby5fHq/i1kii8eAoBoCG3Le3eW735y+t4X'
    b'y/s3V7//5PT3j6BnMp5B16XnX9TYtcIJjIMkgxm5Uz+cIIy3P0O2u3cD+BBmx4s44RM4Wg/X/OrG6VtfY2uCpz0MuA+tq0dfn378'
    b'YRF6MJllsCfcncK40/d+d/Lt/ZPjPyBS3A+ocfXJB6tbH4vGJOJ8fWfjYMrdCIcCs9++dfqnd06+vS5Ww/V2dtiLbuSOx3zMZlEo'
    b'j5Bd4XwWM37IowWbT4OEwf5YMuKwiHvIAeYBUHXs4y+Mxo4Y8GV+5F7FthlyXh3hD+dTARG7LrneCNABGSMBS+VJrAubrRzpC/01'
    b'EsH9plM7qi3O1ZuGbnWc7aNzdctpYYNjbL92rt4xxRGnQMJgmiDBvDCM/BhBiKf6xJ1VZvgu16nU6/VZlZqn3d60noTPBUfcr5jV'
    b'av3XAKWi6Vr6yLRqYZmh64ljEY2MDUAXnN/XnjQNy7ZtmPqkMTAbFj2ZbWhz8MnuNIymo/V1Ne0wCMc8wYl2wzadNg6yTJPbTRpu'
    b'WE17iE8do20OOrmJwE98TPNMx260aBnP6tgDgtC0HYcWbPGO43q5eQl3aZplwQgabDrWQCwHy3Yci6Y5A89zc9N8N7pC22vCVkwa'
    b'bJiuRfialmpzzIbTLGAZHEzFeo7RclsuIWc7nYagy7DRbhq0XofbHCaKedckqVOmmYXjRUUco86GwXhMshNe4Tq7GvjJqGtWs5OI'
    b'OGiVKdvaw1kHNBtZoqtt1cSThFStbWkEDHvwF98FWGwRT1nbtlgJeugBOnZ6WxLRayV8rwYRV/h64TiMdImmzo9Acrqadha+KKY/'
    b'AOFpOOV5ZGmRx+HKtmq0dG3rbKwH4ZEQPP2q7usjHfQVjwJ3nMNVMP9+Es70OPC5zqe+zv0D3gdRIJHYV5P6OvvH7lHtqv7L7qLm'
    b'67/qvlYb7Za2TMe6v49r/qqv7/9j+vtL+j2i376Oq+Ei1Zqaz9TU4lDx+5oE8RpMFUhunquWLc8lEsBctbfqGeRK5gMO9MJhSLPo'
    b'bHrNXJDxhG+iUQRqsltxEx3keRZ3LYOU3lNR5C7qwyicVF4f8+lBMjpP/df0yit6UO32Xs92I5Zwu8G5S24yqr948Zy1Q4N3szGS'
    b'3vuwzqIWiYFeGFfcqv6aeo9BzbnVfjrrWjV9BOPwMqp2ICYDLoIdx2zAk6ucC52fXA2hczwK57RNqYLDIXVKbct95gWRNx+7EYuF'
    b'dakXqeR2kRiVo6o+EE+wToaDGONFYRx3Z0AAyYnxkR4v+t2CSt+V20VDcS4+qsWL3WslOOOw69aDqc+PXhhW3HrE/bnHK5WZ/ioQ'
    b'lxapzKp74uHV6oXZ+VerZVRGwQ8A0TsDRF4ABrrkj32jnz7a/WpN8Km7Pw77+kD+Owr6uov/ZkPN4qzs1EkLEZ/DGdcbDTrrehvG'
    b'7xPTllrzYPR6W67vpq1WYZ0zdcg4kUokHrk+KKcnB4bX8C1tXYt4R7qXOzth88sk2tpDthlz5h2RojtCZeYt6HmBz1FXM+vNTJPT'
    b'so/Vzh64OeFcoZkc6clCT4JkzKWudsdgtbpanLhRcibaIMxFxHUGRO2Kud2uBi/aheSo5pxPjrad9V0dMG/sAi9r4+m2O52GCfn9'
    b'Wm9vBsLI/K52SWyWiX2y59PXSrKotcAWsJ+BTp/6RauVGoJw5npBAnSqN9sFq7HT+wEUteqNjKIKJsxMQPwZTUtoGs1KaBZ2wU68'
    b'URhhIxEC2nvQj7Stbe3t4JDe3s5B+WSUlozA6O1v7cWHeeJMhLOogavErz4dwuIGM1i7YzG7YwCy4D91tWByoDEXdOr2GKOJrrb8'
    b'5/+EqEsGCKsb/wkuL4QI9TRiuHN/+fafIQSEwBDiw9urT68v//odW/3rd6t7b57eun3y1X22/OB9JuM6EVao4QQNosU00rzBVv/9'
    b'2fLL+zjmjw+XD6AnF+AxiFROHkGUeefG6r9uU9j51cPlG28u376J8SYcuc+HcW8PyA1mgQU+bXvkjkMNSb3dNH5ChN5u4YO07JaF'
    b'LyMeHIwSeHPgDSDwn7rzOIaQ4OnxHNRs4v89PwyIsbqajee3Ixbp7Ylw4KeR6wd8mqhFIxALvn0ArQAtBrvL8J9tYgCQZLfTAZcN'
    b'4VBfOBzGHFYHJaIVB7Zst8OHawPN0rDmkPt8QHgV8ent4YM7LuM3HIMjtH0wDq9uxM9sgQPqyUUyAWhZ34uJ0QJ3dlCeaRBqRVSg'
    b'gY5rK/Vxt/b4eBzMYiFQTqMtpMkCl5hF2GIhm0ILhANKqObRuPJkYUNVVFjK+oLBvQziACBpADuIAp9CL+FPMzonhpEJmdhAhdw6'
    b'ys1khqEXjvaD2Bu50QGmL4gLYmlyh2FUAU0O7LVtG7tHe91WG35qXatdFWJYn83jUSU1INtgJgxyjUx66lNs4jSB2Hq92dC3MmJD'
    b'/LCVGjq1zqILEHYXe10Tf2AdZ9M6gAtoUlyn1bbo6YeuIxQIUaULcExDN622joaOftWz09Ih2KFn2zCzZ9vRTbNFzw2jkz3bON6g'
    b'52bbSZ9bNsw1GuK5actndXblfRFWenrimYhVNb2Z35FlEneAeGb8gVqgChtNmY19L0yz3qrq+VFP+v6wNYQo0tK3MrUqOGk7Bidu'
    b'VjwxVpH6GD24fQKCnol4sNVDQz201EOn3wdjudm2C78sR5ofYtbtzKw/2fF8TCallg6ia4qzSwGPWUf1tFXdvZYK0sujiHMWuUEM'
    b'LugknE8Tyky44MOqZAamMKBzFnCPb8Vgoz0eHOIo2MwhX4RRfe1oMVZygKKmbrU7eqcJTKBrGCRr4L5Cn20YIDXQbXbgX8Mu9zdU'
    b'v2WZesfRO6o3LzqClkd0Do2GrTdbFpA461lQj9nRG51+tYwdeiWwaFNv63ZT1yhfkIEvb6WDIqM7sCVArNHW12dkOqNh2KAzmu0m'
    b'qgzT2qwyTFtvmKQymm18QlFumG2rPUAWtTchIuc6HaBaU2/YJHZt+YzzW+3B0OvgfEuyuBiNK1g4GnYhnnF0x+VNfyhGVzPF+sKM'
    b'o+MdJaBHJ0DyWKrQeCZzXq/O+RwZBpoj6HOnwCcsmLigRifcxVTnBE2SP49y6a/NHNK0O4IQOlK06egapl8kC2Bn0zqzE1gK6ACH'
    b'Yjp609hwIOuUa9oNpJZptJEY8NJs0AtSo+1zd9gCJVB3qjnTlfe0Ys+dor8m42NCATSg0SFoTQEt9yJOSIySJ+S0fYtT4qnJfZs3'
    b'NQoktsjny53BywFnA7BvKGBTTPkNMfNG8jgJD2XmEOJMOJuQjic1ax5mSHx+hkSCrUB6I+FaIC4dxEyRTYol8RMahCbsQW/omsjA'
    b'5fpb5sb+dcEU4mc1YEZR/CgzYAMWDgjtQndspHqGSKkbtUO+f8P50gwHzJfTacN/OmwOd1ZA3UFr1tRtEuRmS283HgexdPJjCO3h'
    b'6AUNWnCiHd0mndU09Va7RMMGaAlHd1B36Q0DOSHDRHGW5Ega29SdFppZeG4ZhWdwuuSL1Sy+wCjkJ89xTc5RhnNcK+gHatcBww0I'
    b'4FFvVFeFYwIhaxW052vU7jT1zpr2hBgW8cCwrmS18oy8xnzEb/IAGnrbKdENNP0PphvyDBkOJAm8tJziiyM0qme4jSFpxMZZUu25'
    b'h+BfoFynsC3dAtVjEDRQ+oCKI58byDfyGXlI6A7ecv0h6G1ngyin5R6Q3AScB5Rhl3nzxL3qLlDIIz6GXUFM60K4Mg4g+GaxF/Gr'
    b'NHLEMRXGXoPANN4s0paNzAjCYqG6BCo0inYWOkximI78/9l2y26A2Wq10Go1NxstOJhWUxitTu7J6ggV6nQarofENhpn2mmSZrux'
    b'yR7bFp2ppYNmtr9f3kEMLfgPGZyMQMpMQgCwz+pYqt9IzYfohR5UMaI3tS1FhxnP46i7398lrw+JNO0au1Nw0x34qdVSd87tTneg'
    b'7ZyV5hhNY5dmC3z3253a9BwYWkDXrLXrjUKKsWVnTTLLmDpoZ6sk5JGUa2kttOmtwZCbeATNRpkZyyfRBpWC9AZFboFatxz4r2Vs'
    b'0NRH+lHNTumMmris88/EMuKwoZxsWWgWQWWSPBlt+Uy+i8WH6ITbG2ToOdfjmCAdhbMZj3QhLgSaHQZxMAA3ORmBk30wImMYogcT'
    b'BZN6/izBswUHeH8fgxHcNalZEzZVeGmZ6sVoqJe+zsAGX8G5IGzgAnaQ8U27+NxQz5Z63hDwIJ9LIG1yifH/Zsa5wrMgVDGdKB5A'
    b'q+H66a/w3izHsUWVqON6Fnh9mX7LQ7EVFEPONlJoCMX0Lc+h0lS70Rm6XOFAc0RlrmNT8WzgeVx4i055JSAWmEMkFhEALEbhBfhL'
    b'vsAw+UKBq9nwMHBFvxfWhr2Ya0opAHkL9sz2bgDSJoXtqAteX60S/KRRPdfSF13bqZHoUCqgEuxAc3u3bK7I2wcHIfiJ3e12jQtY'
    b'+fNaA187D8tD8NpuITdnUdFzUThNtimj740wmZC4V3jMuEzVJ8BeDEYI78sPrwJiEXcnj4mIJK1sQAKsiLTyoEVB16Fv7oA0QFRP'
    b'zw2UDFv47PgMLiQ9O+hwOGKMja5xWz43KDSRPoFl2uAWUNWw7TYHbaTrut8B3hW4Sm2CBI6wDUpXrdAWzw0DDhIQEfLZdj3XK0UL'
    b'4jyIFl22v2/oBmUnmvo2aHI88A60CARBxWIXmk3MW3yf3kCYWg+aksidxsANk65Gj+j2VraBCNtWx6mmmgXH44ZbvI1KBAxxvpmb'
    b'Q9ItiLvQLmf5KSr1bQLJMVhw0NFtoSbQCplRpK7rdFp+Myd3arINHoOF/ggciUPRorz/QnLU6XhDY8OsptMRvjks18ZaPszK50dF'
    b'Gdhv+/6GyRifNjEOBLcFfVxwAkTylWHO9a0HYrJn+O2NSlvb24kPD3ppDV+VX2iEKPDLvmu56yIi8QxHX7izQBcmcBTKL+UTdOYl'
    b'RzBsOsfCtAve0KGo9Y1jrmMks8DIJW1Iggm4PGL4rgJEd4mgcduEASHGpl1mALAxj+g2AzxPgUvc8TO4omgI4njOc+8R98JDHoH4'
    b'pmsN3fk4Ua/ZYmEoLtzsg+7fRwPgzaM4RKSAyZnRF7AiP93UKIjBuVvgAOiECCwQ1x/wjVB/FmuCEouJG0zFjo10yYhDWA1mwH/J'
    b'pUIobDP2Rtyfj/NNEcckP8x9zg3GBbTFkRxw3EzMx6ClEN2eOIA6wI4Wl2VzRfVXczNnc7pXorp0duiO51xc8kKw2aQ6VimeAd3H'
    b'ia40bje9J5MWkWJgoVl2g2Uij8EPvTmmB+oA89kxZQqeXlz0K9osCv05Td3GXHfKisGQVZ4Qs//pn+R2fDcBkiZ10Lj+oiq5dTe3'
    b'UHEELAvKY861wpAAIuvoZy9feh66t/b84DCnfjCfjHWHQmOcuAdcYwh6m860qwX+mG8etw2euwTR24tn7rQQccxELStffWH/+y17'
    b'6ac2e+lnIIswvrc3suQAtrz73eruo70daNnbIYjFFYnfXDiceBMyyTxWZSD51tsLAFAgEaMNpUN7QtsoJMRyMQjWOO/WAUduT8NE'
    b'kUM2lVfZoXkKCP27xdICrNIftTXyEwXjYsFKkuLkq69X9/Ei4WcnX93QEJy8Zkj3lCpTdwJSHRDfbpW3x2eYPg2w6CYJsFXDCWgS'
    b'aLdb1VTZYVsJ3zKWIDgJbBg3OpgnCd54WMxg++JFy42cgRlyo0VGLDlVHgBtcxT4Pp92BaP2/vbHbyRO7OT4+vK9j+kS570P9nYE'
    b'9DOWVPBBx2JxwwXP2O+tHhyv/us2W337GRbu8GgVDCJtnu50IbG3PD5evfUu2xMinxEQe4Fk+UuVRHU6eiJ4SK1CJyCtsUfUOMXT'
    b'/320tyPGpLTe2iJai7Ww0IU4fc/2wPXn+Q0+vAnbOv34w2xnmzlua88VHl26Y7CdoPkkZHjxwgmXdeCyJMFh8LES65HdO33zXXH5'
    b'kS3//bPlu4/Y6vbN1aMHIKV2WbD4qxulqggfNgW2qLBJeO/97fqHcvgsY595FGGpbfXlf8gaa1pD/QRYZPY4rs0SuWtKQUgr8Nvq'
    b'jd8UK7TF/UhV3Ut3I8UcSw1g1tSwbKVewZGB8TSwRCX3IOJkD3oFKj1WAEGP8yjVsoTF6o27q98eY806xWuQrkGeQ88APsmdgZop'
    b'bvymx7g2WfgahdmbzpFu0cLmh6FW2iH1pLsTOjUl1gT4EAvPKTEL3XSNdk2hEjdvopO8QFTgLtePBeMKjll+dYPBPkGZnhz/QTBt'
    b'ibojFywkqretWuEmck7T4lWrrTwNcwq1TL5UKZACJrYelAiEN2gzFa3odFgMDFyvfNfBtJrMsrVNejS7LWIyyxiZlpPXy3gnlZyN'
    b'HTVQ8QmuojDBGjd6x5LO6zYCtZfg88cwq/QQcwpk9fWdk2+/Y5JhQTCWD+5m2kN1N0+O7zxObUi4md6QDZvYYpabh7XvcUgX03vi'
    b'A4HV3esULYDwn3z9xcnxDXmfoyAXeNVj+QAvg+hMGpbTP+PI5e8/ZOL2/NpItvrT8erGfba698UKPyP4XN7sYJtUzcmXxydffYfQ'
    b'To4/JpTKXy2ogUSw1T11TwT1XmGH42AS5PQpvTLBHj1SktIdRO9W2y+Z5r5Wrbu+/+whKKTngaIcnMWK5o0D74qmM/H1g4pcLkCg'
    b'NI/xuvZ5aqukIVYRNFjlx4MNUJ1BF988n8ze4yHQEDU7gYCkdDkrdg8p/PnFfDKAeeMQAsjLwC7gb6FHfjHhk4oWHdh1FIu68Ady'
    b'1/LQGS+Y/2Dqjec+jysEuFpdi2OoXd1mgnA18UYQUOycY8sHd1b//QVDB1zw2fK9G+z09g1gEra68Wj15m08a+GK0A0i8P/+9Pnp'
    b'rfuo2oGVbspvUYp3pOTpwcJF0hHS/fwddRxWJ50Egy8ndKGygHx57Aaig4Y84Ck7lEg9xatgKaULKxYJ+sRmiuL8aim4YWv0xVFp'
    b'Jx04KxxqfMah6mrPYpnd4uGs7l9f3fvr6q134OkD0EKgFkgAb91Zvn+HnX58++TL/8nRnrH5DCjNXwYRA5Dp3Uf1kAZ96zSk/G0A'
    b'xm1RpibRJp0p5LaqJG03Aw7hsB9e3QB6BvsfYd1OF7PSBEYxTk3CGX55E2WxKi4skhBPdEWAXwW1wt0Ix2G2hTpTKSunK8orkExm'
    b'0HMLqkRMMQOym0t27GbJjt1csmO3nOzYLSU70jxOKeOxW8p4nJFRKKY3dgvpjd1yMmR3Q0oDs0ugzSpn0JyLBMJRItgvT3gR61dV'
    b'/mBjFuAJnFWP5tPsZRbMyJSXBEZqBWIt3M4TmImCSfBD8+mAc8CwXYHKOlWLAiqyWZnkpSmtp0PwqN0p7aouWvM7kHjkrsyWM03Z'
    b'HWqBYD3w4/owjJ6FWLlSCXxdhLY0bV+pFjl0Bue8H/SrfZHTex1Gg0aYJ6PzpYHUiCOv5VQ7XqkbhVh1xO3Mged8PsTwTxQsiS+A'
    b'A91owkASxgvcEH3PRIEbXR3yxbdReM/bZ4MwGZUvsONs3K1A38ztlvr5kTuZjUXeTIytD0G4K7NubyaQruqs1PGE6unXxd2wijyD'
    b'bGdqNQCrVqjDgqDuKikwmong0hGpHp5V8wYwzezlPgYkh/gKX+DJSG300k/tVy4/+4vLL7xUlwMFyhfxPnxliCOHdZoCPAa/uSUg'
    b'DsgZLqJqHz9lSz/O21fnKPpy7CxazgIlQwwERh+/gfOPaYEv8XtP8Fy0WkV9TpeuoKbk15BtZ2JMoUpffOP5IWWvjj9fvX1XrJB9'
    b'DkhriLEKOr1Va3Ketkb1vCAcKUmAtbf2NwUQ/S39MaexDyD6F+r0zR4sr2lr3y+4g1hkOIl/cqeH70oI6+LrEzpGI4NQdD7I80S/'
    b'TRgxAClh76XaUugH2dxDWCWqShhIVbTFD47BjV73joXDrtXog9Z9Aa4PBEX/iZxyupVNfjn43syA2CJzoOV3wtKXx7TT7/+K40/f'
    b'eR8/lPz0Hfm9cObA545IGrnU0+OoLkhrS+X4d3+n7FxmxDfaBlBClzH/V/76kZKCyrGrp/lYtSS9pXlfZUHFL9AZnHSRrQU+lJ4P'
    b'9Z0xPbXIaqxEfeNoMr3ZWLKwpZu3wlnjQ9SoQA103iqbgcmhyiMtOqLoVoZJSoUsMoBh/dIXmCBjsaBY0cZfUN82qzjtf78FjqH8'
    b'nPZ/HyF9NC1ns3C9QsofraKEXWVrvWlfVr3/OeczcY1UJHzBj1AXSyEC9a4wN8m+jEU8dPygdspG7niId2RUad+VlEorxOoirjsN'
    b'JuKr8HAoxwB5nlKtceX1eD6gr34xKQBGL7O/JHVqIB37wPWukG+N+yTyszMGiO6CAGO6EnB45vLll7FYGRBSCEibg+oAFYJXdEES'
    b'MowD2IA79dZm5XCU3o/iyfx0QgikBbHBVUA/oxumFXDOCZv4XyqbPwQkTfe1MhVyAGUQcC1fXCkUnJ4aj/P2IeEzVIapMscGlbNP'
    b'N42NdYrl0VqkkowoBcjCMgVaYFdBqNzAqgADYvVUAvI0ALtV0ShLpKaDPsUhIDqCKjQe3Fnwms+ashbdqL8hgLl08DBzRCVUel1S'
    b'Pqu736F+vX9r9el1xFr44dSRS7loMoUg0goaDscEyZ8e4h9LwL3KWrBysouWlxK5YCQIlyJ6XrIeFGepjtSxHRfKYhkmW2dXKt58'
    b'oCoV+S1u4Uay7T9mflbpEJ8HoQUTNQ+E8YMmFkokm9M6ae5EVQ0US+0ZeFIyyupm8cvG1E1u8hPiADEAkWTaaM5kGJQGf5l1y0c2'
    b'4P2UApfiyRJ6/Sxop/eskF8YK6LE3GDRULq0EfNX15Mk/NWMF+ClpNhlTAhs+aRWSzMm2FafVkHN+Jfxg8CKrWuGVl3nVQKIX7oV'
    b'QMnyxcW/RxskgAV+XqhTcy9LNdXUUspyTR6cwmcoDR3+ktjMQJEIpKi2s5FwouDS1/Sz4T331MXnCd6LT12+LOD97fqH2uaDkAqj'
    b'AFBb/+Ms//Lm8l/fwSSqtMcEf2Nlp2TgZX2FuFEscKGethXdD+7G9DdTsinA83JvFD4Bajlf+R8uXr74wi/qss4T76cH069LUJsO'
    b'KFdZyg5pQkml/MoXWJF3xPooejJMzdG8SiSe8Sl+QrD51CSSBSpjMAGiinJ50a+k2BOwMw4rQ75PidgMW+FL55Ht1yqSDHCg0n3K'
    b'yIKrZOctk9V4euw8K93oOUOAVSGsjEnaIbdU3M/GIKlsVgU/HOY4JnKvUixUiOayiKpQtcGQ6hD8GcoKIQuJEwMH+LkAAileOawC'
    b'mvIYD9M/GGJVq/D8PKYluTx77Uq4/fOX1iUop57mHNwiQFTmnkSlGTcTpThXgR0PeVRwb8T8EEKfSKS6FSgV5ZdwLs8ch1dhEl0o'
    b'nART/DBLwariNZ+DUdrrHhV6Uzh4nUd+t5FLvBVXSf8KS4odFdUOdfbr4oFJA7FOaDApG1ZRN7dAOrPkrFoUs1ZWrdLcThcV0Wvt'
    b'19VzVvYJthq+IOLDhntElAvMMrYrh9v4LeY5s7VTwT56g0M0zbXp3sSnvzKjUARhELrzEuCWxxzNeW623AFMrx3VNJCtRe4vz9Qq'
    b'0I6fj1/SEOCobmoFISj8WQbUTBknF2p6/a1qyS30NV0cSvYHbc7w9ID+lMUqGk/Jpv3ixSXFvILQeGY0u2RZNeHAnN66vfz8IcvV'
    b'Z8kgnHz13WMqZRjHi7h8+X4al+/KZciBxow4pscrWBTjk1myQHdXehuKS8rjhQ9cmJIfGHFQrh5/ZhSMfTByKAhrclpSOjgxfwHM'
    b'i/DbBnkHDOgfHOYzPjC44P6LGjZpVY3VwDCnNhm/ElZmnq5poKUvAiobo6i+yRxtsERnGyEJWTk0RT8GbM26PnvM3qlWjh8ugDID'
    b'JZ48ZuiAvm8QiJ4ND7ziHA3WXbm8B7fBeUtnSnzKjmD9DKtUzZk4tHi5whQgXMZBph9UtqpIc7SxhWU09re3/qBqv2qOPLN+SQfQ'
    b'0bgzPLIKbF6X29BFpjhVkjgsFfHN2ahsc9LPSD15CUPgITtT96DwDgwl96aaaYe0J0ysvf018S5I+yf4vBkRbxSGMX9RACinxhL8'
    b'hl0UdTAmAcOcqwb9hDmUgrBhQRMWMgrK7CAK57M0JS8A9VVW84KCDAp+WzwWJotMqJxLkIp/ayymXLocsS/KRnJcrQaI5TKoxYlg'
    b'4GHWevY29UgFZPRIS45uLKpb2dQXI45nX8lXdnRcIK3fYSxVq6lSjqix1XLeKIIUR5arqlFxDLS5fz5FRVVbZAO90Ep4zTgYn89B'
    b'0tn0PK2bc/DOixLLtXSRYmFOlZY24KM073waj4Jh6h3m7FDRDIFBb1bTWbOwWGYT6cscBwFtRHIkV3OU9CpzKda96I8ZFoupT6R8'
    b'mS9b9roivhIFygusDWxm55NzqlRJDsLmAqf6Skqme42NWJXSriUJLmdHU9eP7lvnq+07zBLOfa5x44Lz6RDctHjE/VImWy6Z+o9G'
    b'/nb4NpvxCD91wHxgfRperQAxzhWvgW9erlB8zxM+zbgrIJU11NJ4v5SZWMvLKwhxMJnjVxj+pfgxNe3y5fXNqW/5Rz05oIm+cAYZ'
    b'aL2+b1a4Sr9GLHALCJKSa1mXB8Ov6valexprlfuUX1XiC7M7sn4Bj2uXEV7PriOU3KlcKhLUv7yhLKRv2yzkdlV0mgvmSw5xTqhy'
    b'rfn6OkmCkNEcZFo1VWzfj1PZxuymayjg69krlm04ZRD1N1r3aYnsL2HpdDqbuUuklAs6I6O7KtqX6I9NKYMXk2dp+SZHynTzewZu'
    b'Nk/VwgWGEvrpka5vPt1xOj2zEOULEet5QXFjLL/jzZvJw1qT3t11+Vu/TvJ9op1eO9uMDx2BtAoFzEpXSb7vSkrhNkruYM7+qGXj'
    b'vSKJfWbhnxcfIb2e3SpBG3qtSuP/H1BLAwQUAAAACAAAACFcSTwCDiYWAACEUAAACgAAAHN0eWxlcy5jc3OtPNuO6zhy7wvsPyjH'
    b'aKA9kXx0l2xjBpvdAMEimEWQfUkwOA+URLW1LUuOJPdlGv73VJGURFK022dmMZe2KapYLNa9it51bTtYH3/8g2Xlbd12Tp8f6JHu'
    b'rIJ0z3scdpwTOdFuZ63cyE09bxpsaI2Dmed5hRjsSNXTAkZhjPhbMVpXDQBc+WHghaEYO54HPjHxoyAWg1XzDEO0LKOyFEP9ORtq'
    b'fJsEWZCPE4vqCEMp2ZJsxCd/Jw2MxTGNSyLGXqq2pgOMZjBzAllWHQIsyyxMR8SfOkoXrx/bpt1ZX/7655+t/6rpm/UzfP9iW1/+'
    b'QvqcFBUZB/7SNn1bk9628I3+RHI6gj0PA+36nZXX5Hh69P3Tmx1u/JdXO4lPb2s2q2wbQDGMXMuDsa/eJrL+2sBb9pe/tUNr/Z00'
    b'vfWf//3F/vIzqZ/OjfUf7XCocvj+b6dTTa2//7sYsf5GAZkepjs97Sq+W3amO+uFdI+MvHzJjOTPT117borxETviGR+nf2+GA+0r'
    b'QL1pG9zO5Y9/+MH6yNo3p69+rZqnXdZ2Be0cGIFHWVu8Wx9H0j1Vzc7dW8eqcV6rYjjs/NQ9ve3lJTukXQ0kh7+0GR5pXVennlpk'
    b'sDz3wXLt7ikjj1Foh6G99eyNF67toYN9nUgH84FUD2vAyunoiZLBljeAmADJ28buaU3zwa6a0xnYm9G4ag5Al2Exh1gfQ3vODw7J'
    b'h6ptdkfSVKdzTfDL3nJeafZcDc5ATs6hejrU8N/gcLpKWE1QrQ/+TKy2t/Jz18P3U1vhqU7zdkXVk6ymhUBj+g4A+BtNOzikrttX'
    b'WuxbYKpqeN9twhQgEH2Rgb4NTkHztmNY7/DMYN6ubPNzD2LQVwDZ+mjPA5NFYEMLOLYqxOmj7Kz/pTqe2m4gzbAX85y2LHuQn+CE'
    b'R/zLoSoK2nyzPgDTU03e2SrzWzDl4NkH3z4E9skuq6dzR2eWkJ5aH6/AOk7WUfK8e6b0hLtEbHecEhUSUeKXVZgHcZLu+ZZfD9WA'
    b'e9v08PdASYFMKTgR6HrcedPmVr7rb0G5yLyHrJXYnmt7qb3ZxusRUtU0IHKbsiNHwJqzLjDxowfaCYQ2J3X+6LnAno7lWz8Iugnx'
    b'Xq/Xe75PEDFGYHIeWgUyEAKeHigyzy4OQSJGIpagWfYEuApeHuix3+UU+WT/j3M/VOU7cBp8Be5lasXJ6PAKmmr/RE47P2bnskFq'
    b'wvLP88FwLJxroPFlD3hgz2jpMMhwmK8dOe1BX8IUNoZC7mzcKKLHPVcK1a90xzWZlwBRQFVFoMp84I+1gkh1fBppGOBexb7Z5zb7'
    b'B5wxKOFhh1sjVbMvqxrW3IFCeAfFWtNHb21lHb7S0L5/dNdW1bzQbnjcbEN1oX7o2uaJyzcIKqdu5F7mGZn6MHFdwUcS5yPIIyDS'
    b'kJeZhhLxgC3LHSxFh/zAiMdpkDISJEiBVFBghEKMcG6erxg+tcAzKMIdRQ30QtmCqfmwTqQo8JRcCykr74ubzbV0bh5OkUkRJe6e'
    b'KTC+Hnvb2nhxr2xkd2hfUDCmgV9IVxEHVBRqvR9P5Il+G7XRbGVUEDtSDigC41a/fJm3STKQVfAF9kJ6HW/mF2TRqgENNIqVK4uy'
    b'dIB8H2XbHXeMgf4HeEbe2/SY7c+ipKcKhoY9TUgvQHvrPbOCB1K0r0B6B7UpipO1Cr0so2FYIHAA7IAV6am9qeEYnQLdLE1As7rN'
    b'n/dcUOJ53/hR6DS0ked+F7kP17au4OJaW4aHn6V5ud0iHkKjSeonjV8Ol81LRV8d1J8VCtBVbqVNcYcqQs9l4kbh64BWsP1NAOIR'
    b'oHgAbl7EFNbBG82CM7Sn3cSXknoJYKYdsJejEB0lRi6Bv7fxEoOeikc1NeoBnxkdXygACbrvMclNUXK3S+iBAXgYadCjLYMeyNBR'
    b'KWqwQhMsI6KbY1tQ8DKyXjsNpuol8gYTd0imjnMErr3WWIcxk2RM3dSl3lZdcPRcFmAlB0cDG6pg5Ymf6KFA00Ogr6e9RShKOEFi'
    b'18DjZk5HlwvtqQMTQYsfh+6MikggyVFYBW4YR6myfS+CeMMTOK6KbQlxAUJH3u7aWie+QXHjuIPqd8d0MB4Pnvvo6Fjcj1dg1iSj'
    b'tb3pgflq6nAvp+2m8Rz0ERNFPvA5CrjmVlCJaw9XprB/yxiM/Bu7SxQNHKAwlsxGmed7VFdTEpu6Fkg9EsM3EUN4pq8VRC6Ndmyq'
    b'ZebUUhQY8yPkvR/Jm/iMLtpe9bj3unG6xrdi764saZaqnZgRXUp0YFQO7QmNjw1/cLHT0kqqjOl5Wz9RKCVvXRgJ1KDThJ9GuRXa'
    b'tKblMLme/3euwHCKSGdz6iqY9O5kA34hT6j0p7clykZL0yOdaSws3Sf6R96Vi7uaxC2gHi1vKgPP1ZEfPRAF63GQu44OJ7D6SNcX'
    b'fFxXEVGU+Gm04BFEQqKZGo+QmKYQkwkIIAmZH+5VsHzKRYYxrS9ByrMyLjGiWzEdQF8qiLByqthHieD8u4noCxA/9ecjrmx9jIfn'
    b'4Yu6auA+xK0D8d39IoIFDjwC9w/Od+ir9HMPlceZmx7CWNSSLBK0NyyE7+0NaPjh4OSkK5Cd2+IM62dd+9pz9xR8c4gA4alCYSQO'
    b'6eZcg+e5BX2yV2ADIz+w3Af4SIBJiZW6D+vvsatbA7LquaULn4hFTZj9CVwRMIgXufb/7pjB4IiFAi0ZrqZ6rthk1XGJ9tJWuN+2'
    b'OdEOHWEC7OUUFEI36eifuqrY4/8cQBhGIFSBNc/HpscwGhT0I4TcZbe25m+bOIIBKaBC/5CTx0evTCZAP5BukFEaN2rACZ2yharV'
    b'dbjq8UWy+U6Fv0GGrnrjeU5ZB7vzsQ+EpVUk0zNrgZqcerrrKRgXMkyGcjQagIOFmpVBADF6b8/DrqzeaKFDHw53nZ5ifsCjWkaL'
    b'S8CwYNcPTn6oamA+lkNiNN+hIRFhCT+ZCBOXvvdgpyLWX/W0AZ3gcCJZGmBkOni3QXlF4I/BesoHuA/4OqakgD3Nr6t4yXhg1tQO'
    b'ogfbQ15ZfwrpBiJTisbwgvUxRqC+LOU5rYETlhF6hdlfNsQ/0T1q+rKGkIznzPYSh9y2tkbnfuWngR9GumFN/GgyrBGNypAxAZ4+'
    b'86GF7sKU9Frdw26XURAa+klEzkJvkAikFIiFK3Yh8q1d+4Sut2LudW275crWz/0wjO1VkARhFK/3v4JIFvQNYn0Vrzs8ehJvoyIe'
    b't126dMvd95tA7ktAdFx2UCi5yhP7lRJY4X2BOS87LEJz9J5WWUbcksaxdiJG3ySNtkkWMF1EgbtzoeAMKml/vxr2ULnam0TTxcGo'
    b'itFrF+rYZ2FyjGEyC8IFdszNNJtIYe74FAUKS5NFk9VDx5YWDpzSuR7skRLn7oXqqnY1TUaHrnYmv2YqNtzS9UvDFt6A+ZNVVOYU'
    b'ILdCGXhYCO0OQxxLIeHkBWCS6Nae2PqatvrM85toPnKtmlq5sVoxmC2L0XRcB7KULmv35dYbhXR2ktFh8qf6nq4Ia19QpuFvcz5S'
    b'kIMdaOtzDYoGvvc3VvqlIAMRPOZwEfrxS+l9mRKWKxLRvCTIkl2b35EN+z4G0OGiYyJOR2Q7g3nSCNp5pu/2iomC8+6IDAFOqOkT'
    b'bUBk2lcl5+SZ/WoTWKPev5GSZJHH5Bihy4JmxdWDkYL0BwpWKi22GSlYJCJjP5OTw1YpkIjsAHtD5CrvUWYQ8YtNWIp/qc3H+ICZ'
    b'emv6357DcEYpHeWnm1T8J+6Wt9ApYIjv4dPNSJehyp9764OhChjuPLUaxDJMRdVxH37H8f2E5bSc7XI1mA7xiYy3O08iHSUCH77a'
    b'zt9L2C1dHgFCFEIw1euFLwfbi1xmKNREUeijoV8JIya0vMoUkoM0UhU/T36UKGEuwJwIemtlBSaU1alfWGbNoWWJJVUYcjBrj8eL'
    b'paJnOm8Zt2d98NHdKghDP/L2/OuYSxq/IoOTrgNkfSvQBWuGwflfg7Hxl1BCK5TMP9sHV1VMff1YDN/sqw/zBiuwjoMoCCWWuNSn'
    b'21sQu1J/pywykiS33jnWJ/2lPCQBc7dWTB/Jm+fCMs1dq1TwIZwUA/jWP1pQKIw95uN4U4RiYkJFLm5LgGT3uFpdjZCFGlIhS5ZH'
    b'RNcSAMebFfOsd+3V/P0eI4EaBjVmagKm5AriMYL7zNLJCKiJ6HEF0PMQ4ixrhbeqoGPGS7z/vXZi+6mZ0BsOZkZh59Q25ZlFcSKg'
    b'NgTLwbwGK7g5IVtDBIdTdf5fkdjr+2ipL4uaRK2oLnnkE9Pg3xuJLxdnHTSIglAcD6oz7Wp2KlXRwzlGsAWX6fY85O0R4ykR1PgP'
    b'pjhzGyQYZ96q9GCiOvNjpWSzNdLqzo0XShUfE46sgCKHr2O8R9My5ArIBIUZOKUPw2FpI1ae+fzgzGAhpH9USPjjcPpmayPNt7Wa'
    b'1/U8P/JzLSeMwW9E712mXCxTLpbxU9+Fo9Ay2iSMwuR37mY8EgFzG9OYkt+JugazLAs3Y9FYe6Jop9EOiTSOoqu9r4436X7Ri4HZ'
    b'QIkSzPabjlgu5bhzhUcTWb19CkDSjqlw9mT6OjZEgcNHj0bMx0DeVMlayRMd7IFrn+RWoy2mPiOWGmYVLeEIbd2Xw7QPTCpbvrEE'
    b'swpImMWB6nzl6HxpAq1n4oX2N6EHlgCgFV17UhnP9d3EC7Pi2q4w4kEy/BMS2u4c0o4NXkJYhSOI6V/Q63rYAO+6o8VAICyDpZ27'
    b'lhmIllB/UhICn2dXIkxQAiQlu+KPuRU8LLahe4N6VnFzDZvF2H1y0Jnm86/kQeZY2gRGjsVHZ5v7FKR5fz3QjnnMYrrTnWtqzBnI'
    b'k2AIDnU484IIw6Ekx6p+3xk0euFhty+vttGi4kULng7/7bUFH2XI9rcP67k5ZVFMwDW/v7Sk1XNiUbBgbSTMm9ZL/Lc7a8ZCvtZT'
    b'MLItr6D7Y13s3vYBc/y4LKfg6tEV2KI3VgK+rEZv5dpwyB3d7ymhLTwL10t9JoQ9vEhl6t1gAd4G/OjbCi/wo/eZ6+heO3++jKge'
    b'L0o88kNM3YwOmFBD8UIxzdtf9qLKVJC00Eh+vpYUFgidpSZ2TaXVO8SCZT2QHEiNRG1oCCZjsMqjIqC+ho5ooGbLYJZg53/1vjKF'
    b'I/74ptg9krOfWjsGyRF1Y6+HvDBoAG1l76s/qY243JalqHeEy3rHIq9oBt4fCVZ0TAptUx1PZ5ZSZJ21codFpNnPMd2vpoiESqQg'
    b'QINUNOoxzH1nJQamlxZGa+yXEfqQaSWMw0dYS8KZHPk8oJFu97fLerSiv/b39ujPTfpBYnvYS+1H9saL1Db9xH9YT835Da3X+q40'
    b'F5FU9berG8U7G2vN0Q23AWzzN2DthYmdunbs/wakrbGhkAUqop8wZd2KIRAyREJ+9Ta+f98lDum6xpXOa4UKCmnWk50YvYRNZ8xg'
    b'3+FlSZnehOmd+1o1xvVU115zQXbg01pYddcrkrPZtU7C0pwrMMGgzYZ3jN0GqqS6gytxnNa5EOmwJ52qdKSthM1jM3nL+qc5Sc9c'
    b'sRXgt4xyhgZ32cjRFP6JRIPB7FhoLi5WD1Z8wpHABqZEKNPlSjTgskaCPu/aus7ILB1uFMTE4n1l8bwez3suOkyXPhJvd9cq1yJa'
    b'mbPvM2BYV4P7uR9yMwwgjGKjlyItH4ULGzajwXwg8BzkZRgi3Oe5ESQ6UwV4hia8Qe5TYSZ8pDxa5/j3uTsuxRL+Yq0rfWphHCfF'
    b'YrK5ZC77VIEfBb6uOdPU3SZ6fZr3sPtB6EVBIC11qIbRCz5WfT9+bs7H7J4YT2p48F3jPQZlqbk2l5ReGV6kladHeQpbTC8aIovS'
    b'mjkiwoZjY4PEhMKY/5R3bcyJGjv3jYlSgdvcY/Bb+/tZE0GYkDjPInfGWkXxdoOr5CdkGWgjT15D3BxTGyvN6uJK0BIrbb+GBs3v'
    b'uqeUSE5Lcl/76aJ9VRG6wot87w7zZuqWNm0mm7kyBg96dEq3Qp40HjNAMIrwmPDcUhf8XCXn53lFoOf8EjfKtvHlXvCZaqmFA8uK'
    b'MVO493uvhKTLvM1Y69Xj1WtN9rPpAJ/9MjYAL5kR2xz0pmY58Ten5fnppiLZi3h8fx8jq3HaQfqw1ivPcyNjyu6+oEMYjD0vbLXT'
    b'Ab1BQwuZpCS9KNV4FriA0NggvqEfuVFu4Hit/0xb3+DrLNaXEpB+6E7NUMsK7cLb0RYrq6ecnHgy6Oqtr5S11WNbkTvHo0EYBmGh'
    b'UKJ0S4/mxXa2w6KPUiWBdt6exHe8G2TyD1g6WTJUY/yvTlav+bB8zOSuimgAeQzvbkdKGCp0YsRVonwyyySbtOL3sGOCTbNy9ivE'
    b'ajy6idPINOVWb/ZEUd/U43EziREu6Hsjsjbm3rVIPSPFE5gFEExbfD4RNP9yH1VisgPX7ysFKkvohbo4cZcVLBUVdTemgDSKgiJI'
    b'VG2derlHL8ourgXwIxg/CZMo0Wpufhyw1gMlNpLjAHhYtu3wT8q66zmOojouTm46DZbWxrqEgsZ0SX0Fm89oohrU1L2M867WTK7X'
    b'ZS6buiUFI8NZ4ovYFYHwn44QsZNHsHol7XpgSvCVWXuYuB3v8Cd4UWLNf/wC7QdlMT/eu38cL7vDU9JUR748PgU/0tp4Kb9EismL'
    b'C779p2f6zpqXemuc9FF27RECt/HifixdUmWfUJj/95H1U1toFMaZnjSReWMX9uMLYkvzVact7lZgv+O/4jH/4IRoXIZ9SVfQpwsC'
    b'821nNuTJQ0QPuTkYU+//yClXEEzCGwiK91QElylqcwgpGitkq+UqfZDetP35crzqAIx672K8te5LPr24Zg+wJqp9LkCh/g6ZuXQr'
    b'OiR4aUttB5fOQe2CV5sBOGz1Cq8ijjzCuUjXGqcw2lRLA2A3L5W5l8VNQbFL6b5frIMylAxcPW5fXJKUr34ph+bfZEWjiQSbdzH3'
    b'Tk+aMxKVQbm3+XPrJzhXufuj3eW5kn9YNO3ghq6Xvq7nUS6ieiVfP7mYM86gvfI9N5WO952XdNBrkFw/EZKJ/UtVC+2gtJKanMqe'
    b'SB9e1RyRe0tzjIyA98jnZdk1YU0kDLZvWl2Eqa5BUDU7J7TNxXBhWs5tyOn1sRi2cEJl6RirdWpnqbjufTFL0agqXPVC+KK0rS2l'
    b'SZX8Zrq8bW1E+8qtvPvKpd6kD1UhGSuQt0UJQDujuuZnZRLp20EbK3VsUl+79uCl8r2HmXLK/S6tHc3n14Iv2tUhW7klZCKhQc4n'
    b'K2SsMYh4gy9mrtDqt4NNfDCXUyeLPVcKNEQXKX0TX0nJde0XECJV9jH3fl0z6Gx5TZoC7u6PcjpnsafgX8pAz+QIwyUra0nieXKQ'
    b'zk8/TQGaLgZx7NS02YSfMQsmd9Aly/BEdiPUXMVVY8d99zk8FekGObjnJ6QnA/QZcyF3ctOU8HRhxG9Ey+40gUvzomZ+4b86xmMX'
    b'TRtOCiQRnr3JXASSJ3xFj3tm/S3NkDTq+HMzkfqSHH5+qspdowrXMJIE86r/wtlqMus3HB3tKrJcqlAIdyUq4l8FGX+wf5hE4Ifp'
    b'hs8cCqk//SX/1o72hNelwDc+kJcKwjtMTCi/GQb//j9QSwECFAAUAAAACAAAACFcAAAAAAIAAAAAAAAACQAAAAAAAAAAAAAAgAEA'
    b'AAAALm5vamVreWxsUEsBAhQAFAAAAAgAAAAhXAvFfGB7HwAAYlgAABEAAAAAAAAAAAAAAIABKQAAAGFuYWx5c2lzLWNhc2VzLmpz'
    b'UEsBAhQAFAAAAAgAAAAhXAtp+unQGQAAZ0IAABMAAAAAAAAAAAAAAIAB0x8AAGFuYWx5c2lzLWV4cGxhaW4uanNQSwECFAAUAAAA'
    b'CAAAACFcEE/8dRMGAAC0EgAADAAAAAAAAAAAAAAAgAHUOQAAYW5hbHlzaXMuY3NzUEsBAhQAFAAAAAgAAAAhXDIooHqXCgAAdRoA'
    b'AAsAAAAAAAAAAAAAAIABEUAAAGFuYWx5c2lzLmpzUEsBAhQAFAAAAAgAAAAhXBm5sfU4IAAA3GoAAAYAAAAAAAAAAAAAAIAB0UoA'
    b'AGFwcC5qc1BLAQIUABQAAAAIAAAAIVy9tgB4mWQAAPhkAAAUAAAAAAAAAAAAAACAAS1rAABhc3NldHMvc2VvdWx0ZWNoLnBuZ1BL'
    b'AQIUABQAAAAIAAAAIVw485/ZlAkAAPAcAAAIAAAAAAAAAAAAAACAAfjPAABmbG93LmNzc1BLAQIUABQAAAAIAAAAIVxvU5HvaQ4A'
    b'AEciAAAHAAAAAAAAAAAAAACAAbLZAABmbG93LmpzUEsBAhQAFAAAAAgAAAAhXAOxB2sDDAAAgCcAAAoAAAAAAAAAAAAAAIABQOgA'
    b'AGluZGV4Lmh0bWxQSwECFAAUAAAACAAAACFcX4dftJkEAABWCgAADAAAAAAAAAAAAAAAgAFr9AAAaW5mZXJlbmNlLmpzUEsBAhQA'
    b'FAAAAAgAAAAhXKRe90tDDAAA8SoAAAgAAAAAAAAAAAAAAIABLvkAAGxpbmUuY3NzUEsBAhQAFAAAAAgAAAAhXD6j0rX6AwAAbgkA'
    b'AAwAAAAAAAAAAAAAAIABlwUBAHBhaXItbWFwLmNzc1BLAQIUABQAAAAIAAAAIVzxKuvdJgUAACQOAAALAAAAAAAAAAAAAACAAbsJ'
    b'AQBwYWlyLW1hcC5qc1BLAQIUABQAAAAIAAAAIVzodibbbgsAAMosAAAQAAAAAAAAAAAAAACAAQoPAQBwcmVzZW50YXRpb24uY3Nz'
    b'UEsBAhQAFAAAAAgAAAAhXM4FVLQgDAAAECEAAA8AAAAAAAAAAAAAAIABphoBAHByZXNlbnRhdGlvbi5qc1BLAQIUABQAAAAIAAAA'
    b'IVwp+BT7riEAABBZAAANAAAAAAAAAAAAAACAAfMmAQBwcm9kdWN0aW9uLmpzUEsBAhQAFAAAAAgAAAAhXEk8Ag4mFgAAhFAAAAoA'
    b'AAAAAAAAAAAAAIABzEgBAHN0eWxlcy5jc3NQSwUGAAAAABIAEgAUBAAAGl8BAAAA'
)

if __name__ == "__main__":
    main()
