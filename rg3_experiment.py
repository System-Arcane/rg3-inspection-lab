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
    b'UEsDBBQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAALm5vamVreWxsAwBQSwMEFAAAAAgAAAAhXH8N+shFGgAA5kUAABEAAABhbmFs'
    b'eXNpcy1jYXNlcy5qc6U7XW8b15XvBfofJrNIOFOOKNFpH5YWKaRpXBitk8DuLrAgiGBEDqVxyCE7M5TsVQXICROoltzIrhXTiaTK'
    b'Xbl2smqrWLItb+V9yE/po2b4H/accz/mzpByDCxgi8M795577rnn+xwahqmVK9rSj3+kaXovcLQg9N16qJ//8Y9wqN7xglDr9MJ6'
    b'p+0EWllbdL1GZ7Fw+ZdvX2jBJ3/za3vWaQXnkxVtxw56Pq2o4qimLX3sXC/pF9xWy/XmPvqN23Z0S2vhupIeP/smftTX4rWt04M+'
    b'DPc8N4TRo1V92VJXX7KvfXTRu+rUQ7fjffQhwMdNFDhPt6L1FS3+ZD9+tqXFm5vR7kMJTrv0oa0vI7iagqjXa886PqDpOYvaRS9s'
    b'Fd6nkQsdv22Hhv5xZ+JXlwHGUtu+5rZ77Qu+Tbv/wp1zw6D09rKpAHOCut11AFjoXAuRrFeAmN6cgV/Ngu90W3bdMSarb01X9Fxt'
    b'cs7S6vM4zVjS39JL+lt2u3tet/RpfG6F+FjBxzl8zOk5ePxtr0PjORz/l7f/9by+XK3P10yT31ez5xF6cAEN1/aMBbvVcwKT3a+m'
    b'uU3NeIONFVqONxfOm5rvhD3fA0K0WufZLD4h6PihYdjWLHGIPTFr8vf8it0GnPSSHc4Xmq1OxzdScCfPidkcfurtm+e0GT5SBTg1'
    b'raQZydeJYi2vvDQnzxGo5dQBf9uzvdANr7N1luA4eVS+LbvNghtccIELHDbbhN3ZxRea7J7ZcJ4DKSDHAE56fPwg3t08Pbijxfc+'
    b'j7fX9TGIzPluw5h37IbjB5bmdxYDzo9ZVHLToT3bcjTbd+0JmlHWc3l6yOf0ynSIQODDr+TyHF6hbXeN+XIFls5rQb3Tdcp6vdPS'
    b'cUY+Nz0ZzldyZuFqx/WMXM7Ms+00Dd/4FXzNIM52GtdhCeJGEOtOqxUQVL+iQIb3CJneVqdqYgMJFm4eXxWClgtsXDQJFlGOYDVg'
    b'Kn2jhY0UZgyj7AjhBZ9IlkpuDG1hp4ZjgOxzkloaXHkLbhtYMHS8MBilccC0g1Zv2UFQ1oHUdTtwJrq2H+paww6V70h+gA3EZy9g'
    b'Lm2Yvpb5t+FctC3iTN/E7jjA90vQT4thp+G0PvQ7TbflGH7PszTPbidMytWGF/rXU7r1o3fef+fX/3Hl4pUCrAmqVfhbcNvdXgiq'
    b'6ne/03S3bc+h3sPxoNtyQ/ZIu9UYjfXf6WYtJbBLYdfSmvgf0Ai9ZdiRdi7UOz04TFpclySyFpsFS1LL4bNY0s79JOxOGvg334R/'
    b'nrk8lgyh7ziXQbY6ntG2tEWQ3Au228qQAbdEpGBG4HigfdIkufLe+1c+uJxWQXhemMWms+OnqWUlFPphAnVBQyfQ8JvfqYON6fig'
    b'iHAljf3KuV6z6ESIKw2DEnGCEEQmBa7l2AtkAdG0XAJRkRoR8WsEuOw9uz5vGG7DchMznEAArmk5jbTVhSGDdrUknp1Grx4GVVSV'
    b'5wWAlgO2DabB4ilLA26HS4TniSJIktPEx6bdChw5f3EeOFQz8FhVXFfjmlqraEUzwUtLQOGs84pqIIyrV616L7SuO4HldWpoCSVA'
    b'ZS7HgNkOH7ivYRjsrNWrtQkkcgE0sQdfzEn6Bna15eBXbbqswQYKLH5IAjmjwcagt72OnLAsHsj0sSspzNuBgetMk19SIXBCGrGW'
    b'2PkshGfNdTqNoDRlzdqNUrVmNYFnS3h5gFOj6taWE3Kz08/BWbqEDAGd40CTaYgEAgj9XjgPEEy2pAAbFLq9YB44IZkMvOzw94RI'
    b'Ps9fLacNcd32Gi4oMOZtFQoFvj0zoYZZKwBtQRaMOWSxOdqMX+5bb8F3PJZWLpe5rTQS8YTX8hvqnTmGiCn3lztnnIWlFNUlCIRn'
    b'FwQHwY5TpvYGfBiz6UHplKQnw/1OFOF6i5JEfNqscqYJWz0gIJ2cYAbg0QEmZtknwOJPE/yNOZ7EQNEmEDc5byLrgq+auBd+CpSn'
    b'8XQcQf30yQE4EtEng2j/KLp5Vzs9uB9vr2jRs/7p8UH08EQ7/e4gfgE+6+7W8M5qvN3Xom8fR7c35MQ/fnd6/Pt46yR6sKVF+8/i'
    b'm0+jtdVoba+gDTe3OBzweFfjextxH+DcPz49Wom3jzSYEz08VgCfPt2PDvvDzQGt+PIo2n2aQNNTx2bSLMVYOR1owKZjw9mcRGHy'
    b'gQDkNAXFtxc1ktqfpGQ5r8p5agF5X2WxAXPGkAH0QIc7pLgAnTNNzzOH21BnZmSjAzdGJqisZSYzHy2vA9VeAqi0Pwg4m3kElzfo'
    b'1Fy9wOTtIyAd2x8QOT080dM7+mTmhCii6r8CaoCAIF+iy+Q2yhXFsP37xSsXP3g/pccLDIqZMVAAAOAafAvB40iaIiDHz8ffAofi'
    b'4QhTHZ6iZ6vRn34PB5WosOV5/fRgS1eYORF/wbzRo9X40Ur06PfAXABA0hRp9+Dg9LsjwZfA3qurwLIrMJ0zop6HrWB3ZHFgvGf9'
    b'4ZerCvMih8r5wOV7wJDx4DHw5W1i1xWBMNOAiGs8WBnlV0RcFT6uXPgJFIyjb2BDRRhhcyki/RPAGDGNDo8AI2CMm6eHuwIXdsbh'
    b'+ka09ni4+Y04gTjgF30+cQzG91fooJxYdOT78eZg9BhnqYuzbyDePuYERMRTqKKauJci9uZO3N/laJy+WMczMkyiW4NXYq/cYnT3'
    b'AIHzy9wEcKsDio7UrWSclPICfWcOPihXQCFI1nmv6vFWP/72JcS3eKSvjqJbB/Acb/ajnQGO16pKuIkQJn9q1pAL9/qAIiy/fwLT'
    b'tOjGNi7jX0CJRk+AfMc4NsCbftUwLK1VEfSbP62NPQTQfqHT6uFz4tE2XPAx7esXGxmXFl3YNvrwKTEG3w/GfeYDMtOcuIC+dA7Q'
    b'XPrC11ANdLsQdsEvmzLZjIbThBjkMhH3Sh1d0ZmC6gyibOASxY0DLacZAhmt00SUUl4ee8c8CMJ1dBPSU80WKEtzxA1sdRbBIRYu'
    b'Xhu8bdCFPBehTCapZVMruEk4D3DnOy0gI4ZYrtcb9TC5mkz0+etp0rxiLuRtobul4iPE793330fVw23vcLM/7BPTY2LpEVjQw0P4'
    b'xxVc9KIf33xORvjbxyBDaGLjg/+lD5SMHVUC9TzHDZmWgEk1qQoHz5XAwZxrHzQ5iUwTpb2P0h79ZT/e2UBdBFqCjDwpd2H7U0rg'
    b'4G60sj5GOFPOcebgADL++lM80/Duy/gz8CMGyulGyXJvP/rTvobC+2IgkAASKJqHXqGuReVzvAoqdz/aPiGlSZ6KNrz5In60ieCH'
    b'X+zHB99IzbKzSv7S031YGe98ljnDcsLiKE0ip5WJo1iACyzzju/b143iORPlrmVMJZc/XiJ+gO+TCK4rAjhCpTuGnREDkGNw4rWR'
    b'uKFtX5OyYl9DWWHz04EDvDLTNwUX//kf0W2Uxh0ngaZIaDGTPJI2536lXsqOx3u3YT0sZw4BCgy/aKT9vb8aaRZlCEoWRdxgiZlm'
    b'UM6WZ3Kixk9B/xn3JJyG/sDfT04PNoabRwwm2LedjfjJEZmhtcdorEkoT9CWjpO3DJdkuZwJIPraa49PD/tgZGGRFj/bjD9fx00T'
    b'nkSUtm+lnJbDE5Q9xuyIHTApYHf69K/wFgw3fLlNjvuNbYAO4gAAyNkYbu9Hfz8G8PGDdUGtmw/j/ndEhFHsx2aUxlgeS3ODn6Oa'
    b'SFug0Ldd7+d2OomQpJc6C46/4DqLFAROoJWAP01PjW3Ifol8ipkO7dg7noZBD73uebrqdo2YysRSZoM4HQn392N0Si79+kOip7yg'
    b'4R9O4kMiNVNInFv4jUE4g5oEfYa92ziM/HFwEH99Q9wYl4/4643o8BjYXFAFNOrOQ8aftKFUU9wlTJT7cHs3fpRSf4w5GG/H20+H'
    b'O6syoNqLv959HYYcS8JGmFAwlTfj95tyJVjmSXgZKhi/mY7l2k593vbcoI2RFa0S9IewJtrZim7tgeaNdgHbveHNY/I6yf/UilNT'
    b'oBHIvbx1Qm7ouqVdufTBb94jsX60Hv1xV4g6itUokdGL5Nbyk0F8/65CEIEERClw62QhyA3Xzv0UV4E6AL0P7jZJIdzpV3Apm+vp'
    b'C2VhQnq7cUGCIhFEMZb9pO+uN3fBDWcKfqf+Tq9uoeeDgT4LHMXMZPAyTVOkJFtmIKDkn40pQHAg9JomTijbVbSCmnDjjCBvD9Ty'
    b'cPM+nO3756dPN0CtnD5Zif+yrb3zb+9yJWNwUhTCzgX3mtMwzqEu/+fnd4BGyT6ptybR/R97JGAEHWUvekBBGWm6G3AFGLm9hsLK'
    b'qtsEdYNzK8bRPLZBSb05AIkhV4DdJuwJ8QSGJOKWedy0IjhAhBzJziwe/3yd3gjUgTVxn+GnK9EnW4KvGDvx6Edw7SAtzqQ8dn/g'
    b'sOYZ4UEbQ9BLlIo2WGbkcs+zzooQKDddlvNENp+rW+UFH0mnpajsWl5qhKVUyKhbfrM0Rqh1q93qllDQdAs0dQktob58RjKxXBU8'
    b'CP7ISB6eChMievHLFZ9hDqqHPllkIk4BDgk3H9Z4mNxxfzVMk62tUQ4FppYrI9UVQzFVM/rws1vs3JpeUqwL+DaMcNWkJGCaSgaz'
    b'XJktNIsTNvxJa9tZ4N5yKgkIUyxtseOnx5W8KE9KFnEmr9Eq3NLtuF5o8NIWL01mfNfQpQqAApITqA3nB6BAHbYw41PardY7LdtH'
    b'dY8gCg5Y+uu46A008Hg/8BB62WWL81iJEouT0GgGkxKoaYQiZ6J5oSgyODsPwRm9w3MJLDLRwCDGeytkCXdvxF+BUz8gtxBjb3BD'
    b'bx2LLCd+gBHhSUpUOk9eRodMPXyaSmHwvJDMjw7XVrj2EMpiZ3846MdbqArRdL0J0QmzPH9DDXKhSNmLw6fRF/e1Ihh8svYbG2NM'
    b'EholIh3yW5tz26gjYxH5yejOUpjGy0uanqUtVtMCcR8CaIEKgmLN98+RPQ2awVinUpzRNYMhbAIf6yOOU2664S5UphthRZYtpyfh'
    b'23SjUZkOQr/jzcEb2pwKlmxEmw7acM2VC0WNl22lSXibqrPstVr9zU0HXVutrAKz6BUMFrd2EfNcHgZoKUyrAA4N/AO45dKGgTOo'
    b'FyyCbgDsWwpIkogAy9BMNnTQvaiBUf1+dQDqnUfawDy6RfQencivWswi8aQjNVoSFZ6f6SwGiuCKS6myW7HQHwbbOUmBFT6j6Jgw'
    b'3FSGmzgcsuGiQsNaWnc4C27D8epOmdW0dVas1C39ZyIqu0X+Jlh1yn+RkxmvbQ3vDRK5YOH9UXRTCBDRBdN6B6D5Z3SpXqkpoaoL'
    b'EojsL1qItaeAeby2B0C5zGAGjCX/MBGmvmfDyfoLRb1mUYuDxJDb5oGmnoPjDTaJEuRKY0K3kmhlcQSZaUEbdvwAXHAtfjKAGDJ6'
    b'QtEXxgGoPGTONV7dAsklF1UacDwaGOsv+pRtTZQABA+bj0//Ac7EwSAegB8zwHWot/pCP3Gj/2jv9MlJogemJ7uVXPoOsY+HWfaz'
    b'NbJaqgclO8bLHOcVnuVimhl33w0vA/V5hxFDhZjWWCKGJSDLYMCqyVd1a+7fKlxqjd93dAacMxx5l+HxOcdzfID0n8Jz5viKSsUM'
    b'b+jQ0xOR34WTqQ3vw50jyzJHFMVdZX/06YAr4d6JM3YGSVlhrARkuU0CFnEKOM64f8aXRpFgPIxfahY/iDUCDwUwiykcBhk43l7H'
    b'SgIFlsoJKMXxrB89BJ4llZWRj8sfvIubol0qkik8WEFv9atjUH7Rg20uk7iHYP4UHRIpmSr8jERk/whzEVt9uevqALle5tK0FEHQ'
    b'b4ZV2fguqR/CU3z/OF3GUcnH74mKnDeUdYJKuyyAkyWWRFXz+gpIcgo6CWJahRAoyhC96FN6iHb+/rnQl9IUDG/snz5ZJ4sAUv7N'
    b'URLN0FG2B/HavpJqVI6UiTCPyIX58ojU75d78lxHFCyA7tlAsmF0jJkI0nsUyIDG+fIh7bU3Jh/AdAyV6DLtN8w6WsJqlMRDPi06'
    b'SrtNKgzBvE7L7nZB7IV/TJ0EgaU5vt/xM1FIl80Z16yiJEar2IiF2r+GCdIPZrERk/SW6wQcvDm+yLDEMtrLuA4BpGoNalMi81Iz'
    b'2tF8VTnAdv0yXyzbejIlhjfE8ajxA1cARDmGrR84ZnEkrdArTVlhF/408akJT8sqSLlyjq80kTA12Z4h/Zx0HIzlYLl0pDejW650'
    b'q3Q1VPfpgkeR74Jvwb908YtnyugpFazwdRO2AIBdD7MIAeKYrjlh2Phs4zO8Sg5iczQgjpmYTZ5xuXxVVF4Va6boe8iGvbM9t9Uw'
    b'lpJ4V6MWNXqSnvJyNvbt9Py6M67Ly9K6852wk244zpZ30paRVfUvYj6a+Fh0IAufjm0mmxSA7l6DZhvNcqVZgBsED76NnxmbSwf5'
    b'OaCvCIc4HJXwyP5S/Q7srttIji5qd7UMRCYqAG4JWK1aQ17D7iJ6buJzOiRPOgrE9lWqj97cQ8cMYtr+d8PBJlqsI0xBDu+tgrfE'
    b'PTseLANivgXbdUK7hcwNzgN8EJ7A3Al+SrphpD+tXMlEpqw0Ivs/Lit9TRb5J9R0o77m9OAU4q8lfUme1AYotg3cCMzim81ohoQM'
    b'IWnYpcxPE5POpfSrJnsVeiNhGKMnwGQ8plQJzyfOA94QiTXry1rCe2WTFOx5zB6U0txHNL8qWU4tR2IP23K6rMNONqoRRZcH6izR'
    b'DiJ4gZSWQOesax0tywa9dtumVlMBZ07CUWfzeQUCrOg15Q1slS/zerQg+zgQhIycKSlnjujKtIgEoU0Fu6XlM8wQ3dDr2SGCRXeZ'
    b'VQvGR5Z2Nd2wJn/yMBs4/gKlXlgLHslRZ7FcgT9CIcJlCv2dNVmjVeUlrySAcn/Y4l36Jd6sL16bywl1ZENaSoFQ8xrHLADlLip5'
    b'fKDZlTsw7lInd7OTxerz2S0uQ3BTzu4xSZsLwKkpAvIk3zQFcNGxP/4FGy8na6fFPtwvKSvTZlCuSyjImS5dsqHls10c5uHwRdgI'
    b'G9ofO/aifb2s64h4CAxY1tXWIQ5zJPnm/RLQK/O3ZJL5I/ZBY7EheddN3nkZhdN2g8BpXJkHmw1/wnJC+KDTdhKuYoIIZkjR6pRI'
    b'lRzH/SNjgfTxAkwVm3KOdGtKQ4M4NlrRhKxqTs/IoEbtdeqPcSiUGfOrGnKIZSBCTURUg1Pc4hvbPMnOToIO8toe9lNFCHNc01CC'
    b'GdWD/n+IsLYCESJBJPD5U5iRCix0M9nxdfeDcCipF7IsJVV1N/vxV3eVYBU9/j/fUIuCY7osFYvUADYOyvJHLZlrnapZQnGxvr7v'
    b'n+v5syYXlclFpSWcMf7ZzCCwYE1lagceicFoXU2mbQ7uUEYWQjpYKHsRZDGO9xYk8kGjVHNKtdaNuSH1ghT8Ujnos3fC7B2MWklv'
    b'W3KSLFJdUaY8K/csq1usMXspK2VlKjE8WeXJr1QzDk+8RQ93GUGp1YM1vhenpn4ilCBc7JuWOBbGtM+2zlqSqFBcNLbcmTIZvu19'
    b'7DTKP1yekkUK0ZoS1ufVYlBVH5O+f7Qz3BmAbk0sgajiCN2WWP6alYDKZlOoYvdqYG+cDS0p8ZwNDZTu66E25pTYa/P4TFBZxHi1'
    b'Km27IFp0GphJKnPCMj+kykpAwlOsYSQhUEm/SnXtZkdBiOUIywq6DcwGjqTw6edM+DMn3hEHXjf+1ik3vkNOpvTF77eABuRw6/9c'
    b'uctFNJMJZAd9L5PzZqNJeltmpVFlaqBr4wfY8JmQXvTKZueSuoGbHdxNJ/0wOcQ0P0oP6G1VUQg1QwnGaGNLy+W5o5LPiV4DhsnF'
    b'X1C/spIdBhXS3x1+uk3VBwW9gWzC63P8X5G6EilJXhxjyXEI29imYBKTrKMgyZPV4eBYr1kJ4+AUJXefrg2MQ03Q1cyKNnM3iBmp'
    b'Lw5/itMW7eOWZlR5gLFA7JjqLjetBR4cMD7k32YWWGBAgyXiDuUVCwWUdxmeYaB/gz8GFAwTXu86gVK+2NpFT+KwnxRKRDruz59F'
    b'D1n3mJIUfYDlyLF1ERWeniGprmZ5mRbGKVK58KGalRAwc28JHgrKbBldc6YgMujHO/sKg2W1IvkiGd2GW/A0o5LIvU1cDLSlxzXW'
    b'1IQekjBJ4KgcRWsvFL8IWy3W9ihRvPWPBJasfqR7iDBOIY7JRF3iF+Im12cYopHiGqPK1OA6pc0KhUISqzFAgXUVAAQFT3VUpOMD'
    b'Wo4wSvwdiMjyMOxNj24ykxMlTyOXhykk9Br+Sub4gSnLnaVcLuUVjoEz+qtgxs7mWE3IUWvj70Vl7U8ZQ234/Dj6rxfII6xHBSAj'
    b'z6PlWldKCljq/suBZLGVZDZzgk+wHe6TAfXW7myMKsZcXrgq+RzpPnQHUbeP01GSBV+trVSXGT2qePM+w36c76xMQBdV8JIUHoUO'
    b'r+f6DxSIaZmS42Q6XqzGL45JRf8PfLsD6kLcIOvS28KCxfoKlTvAyLNuUqxSyJ8hkI+bCBprMSKhod9o3Ul+1JH8lOL750IHgKcZ'
    b'P38cb76kAOHbl4Q5/uaAeg1F98SjP4jlrKZ6lizKpKtzzW53WyB9wJ2B+LFu+qfnaqEbPH+cSIKF6c7KSNLDbQRlheGzaXS1w1ok'
    b'tYXg0wKsrZF64UwyRWLN7ADT+CMpKX4G6lgGC9erOyKtbRfcxvQs/JmxS7Nj8imZrUc8Fw65QB4M66wQ7o14JYyZGnhK5SImnRWC'
    b'Uf3/rNmZGMySyAj/cIbbIOxMYkX22mjSR56V6Q26YKZDhSZ9PWFlbgSSgBs65h2NCPDkWDlLGT+2g+gC4L+hU/3LbgXLfkyURQwk'
    b'vCqq27OG2Sf/zX9+k+lxQMF7eTv14yhVzyk9AtSQ+h2E3QcUYu9SOT96sD1Gboio4+prJRYWFXi1TTZpiHFZdUv7s3nFVcmryjwv'
    b'RbKKmWcLE9QgFb47Nx9mVTpogFU4OyguZVETFzVp0SK26aAvoqp9uUgW/jSlQvKuHVDtY4nKMThl2aRC3v8BUEsDBBQAAAAIAAAA'
    b'IVznQNdL5BkAAFNCAAATAAAAYW5hbHlzaXMtZXhwbGFpbi5qc61bX3MTV5Z/z6e46amJpKiRIcnW7hjLFJMhs9QuCRVSsw8qlauR'
    b'WrgnsqTtbtswjKdkEJSD7Y0dLBBBJvLGBJN1doRtjFzjzFTNR5l5U7e+w55z7r3dt1syYbf2BdTd98+55+/vnHOdTKZYdpLdfIsx'
    b'bdYxmePaVsHVzsJzoVpxXGY6BaNmsiybM8qzJo69AkMq15L0nMrYZq1sFMzkWO6diUktkR+7prPCNI5L4qKw7DvauPaOMVM7q+na'
    b'BP4uu/hzEn9ew58JLQE//322Su8T+P5n7//irAbTF1K5wnQ+dfYt+F2arRRcq1phTtkqmknXcsumjlS6ZsV1UoxvZ5vurF1hiQnH'
    b'5KOLhmucsoxTNCurJdI0MZ3QJiem358MHifG6Ekuhy/ECpMJ5MZChATXuFo2k2XjqllGEsqzMxVHZ3Z1fpgOGsoMG0ig8UgC/SAS'
    b'3GnTKMJ/Nu1N62RmjFqykJ2EqdPMKVRrQDV80nAEkuVOTyZSmd9WrUoykUilaTfG8IM9iV/5glerxRswA0miBZM5Tm0mkymY5bKT'
    b'T9EO9qSyCwzGXQR1fCe5PugDTqO15mhqET7O0bBihCBOSfwN0QP/IzdGcXTGNJxZ25xB5icds+JU7U9nK3rJNICPpuQq18mb4q2j'
    b'1+xqcbbgOgugoPNWpVidz3z66/enrlz4+Monn55VpnDewig5NVOC4RcrRfN6spSdLGU+N29ks1nxFZ9S6vRrdnW25sD0XC6v5/J5'
    b'nV298RtuEKxizrNLwBUxIaA9YxVhl6p9wShMJ5NWUbeA5TcFO/mytjEPC8hD5KxiPscJzZ8V46wSS7798ezMVdPOWM5HVsVyzSRM'
    b'S6WEhp2NLCiMlPEZODDjVj+yrpvF5PupVHSsa8+C6LMKwfQmZwWb81Pn6HU+U5t1poXVR6gTnMhMG474nJLcyTimy9/pgnHBVDni'
    b'mhyRiuxjiYELETE404ZtFlEMoMZihTxIsuzCYZM5HURqFUzSbfEzY86Z9o0knSQ7Sf9lymblmjudSglKMnB6F2YbulEAGq/qVwu4'
    b'wNVC7kxejD1lKA/s979n8PG0+vG0+tE4dTVCdRVIKBs1ZDXRDz4T5G0mk87sjB4hGl6kxWO4n35arCZcyk0uFp0vpovVF4ZNCvQK'
    b'FnIumUYFHTbqtDAjlBs8ZhzXsF3n3yx3Oqn90rBtszz1mTlTM22ygikt0DKmed2u982Bv1ln/lLLf1b3nh4z786Rv3ng3dtg/f19'
    b'/8kdb3nJW97OMHjJ+i93+92Gv9lifmvH+7KBo/jMfrfO+r2lQavJ/OaS3z72ttrMf3DsPVvybsHwJy022FyD9WEsg8Hevc6g2cL5'
    b'3vKO32iHG2lnTzzNpWq5eOJZ+O54Fm/5L36zAXsuhfQRzQ/hqA3mHR37zYf+vZfyZJLu8Eid9uCrJTZYb3vPD/i59+n9Vrf/gq+x'
    b'f+A/3GX+9mqUaq4bRYivtlVDeaF7ke7hn6s1oFw9wLg2aPUGq8e0+OM179sV5KOQysM15t3f9h8cwLt+rwtUNejdTs/bPUE+yhFo'
    b'NRjyst/7QiEcxddZ9zuLQkTDB9EFtR9Z5TJo2NRn1gzQ+RopB0SSNFe7rP+i530H9C63cTeFwkASqArfNZBib3nX20SlAE4z//C5'
    b'/6whJsJBgq9LOBcFGkotoPOScX3qYuW3PKxPXamZZlGSi+o8RC4Q6j95ClrQ8Z4e9PdWgN11oJ95jW+5IbSlit9dBRoU+qWGAYUv'
    b'Gv7XXeIzDXqtZkhCz4NNG9fMqV8ahc+nLkO0ckgD/Hvbg8Vd72mLRL+87W+uCAUkIoKD+Nt176gxaHaY10SiH+P2gy+/6L/qoMb4'
    b'zeYQq0Nz7u93mN948lNKrPL0yrzlFqanPgGqFWpH8QAsuL+Pugl2TIs2m+IdqUejReqxhHTTkV62vRVgdLPpdZ6qNJP0SSkWN71b'
    b'cCpQ885LmkJj34j0D8uASqc+LFcdU6rurV3/sE0kL4OfWQe/I8wpkCjq4X8NuL94rQY3tkEGzPvyEawTkMO1+MkazEbv5t86GKD7'
    b'GdJYHvsibl/1FDlwd3kMNZr3/Y632iODFp6oiXrbJlY0XpA+hxb9ctc7DPTC7/ZA1jje7235nWa/+1XMtVI4GRtjH1ZnahBrWLVS'
    b'vgF+a6ZWNl2A3oZzSqC2IkHfDPu4yqyZ2qwLLzgSKRgVVrABVAECZjMGaEkmAvrwDXiOy4YFYGW2EoV5EheNwnYZ+TEK8jhpMMEW'
    b'+Iugr8BeyZvwwyi4s0Z53FbgDqBIcAT4Bn/gC8BN4yoqWwjBggAbcN7sJPyTQYjFMUYMpaWiALJaLTpZSWBklbdxGU6WmAJDWA1Y'
    b'wp8AQrKkjBYlcF6sWmIjV1IWSgWhRJmOROBkIiYcwSMoviQGvJ3N8n3oKUUZllWZNc8Gw1UwJsciHyQQmyN2zwGepkXhEzA1JeDM'
    b'2ciub+M5UZP5apP4mOG/U8SD7E1cQ+e7CMyzINdYeCv8V5iJ5FsUCpWALVXbSd6cqRYhCQrzC2sG/Cz+KFoOJLI3LnJANWeZ8wtR'
    b'bSxZNvybZbRCBtQcUKNRKZiA/XRWMWbMLE+VkzQwQ0lUSmezoAvRL/gmohsnADrc64SkCNeJLGFeN1AfAogJRKmfieaPgUaEGEUX'
    b'fPNeFywe4BY4Tg0S19K45j1pe6vbgy93vc4SBpp7PfgwU66Na5f+9bK2kAvTBFotsj4JMRs152B8hNDfmXb1w1m3WipFM49pCBvT'
    b'gNlAZ05HTNrAqkRWnXeOaf6DdfR1fmvbW36JSMe/vQiOjNz9+hp51uY9DNHgvSEYgifsDG5vamwcpj7q9Q/qIZ7AkAzQB7ihuEEM'
    b'7vDpEBbYO/KPdiKQzbRtIBokU61ECBM6CeT19+r+d5siyn10hmAhhxKDxa6gifzx/g7EAgVeElkkFAq/dEoa+KILCMTrwHG3mXe4'
    b'5H3zBWGeu/f9/TUd4xPSyj+EaM27dUyOnpMTJcS7+5XfbMUjDgMOJUmYAZP7+8diYQot/soqcadxjGd77wMINRBa15mWViw3reFr'
    b'YiRu+CiyEyMxaKmwsKDFQDRErnbDP2p5+w0S7O02cQNiE4AAFPbDuwATdCkiRWzAvaOGf+8V5gsIEknWEOh2ME1BhAMMO+qMiLeq'
    b'fEUN4EJgUsK4AvkmMNoPHraEgPGAwJJEWowD20sn4BHtPJ0ggrm6hiPO5MOMMZ3AcP1Iii866kxkFMI+pJsfHln7FcOjgsZsEY9A'
    b'+Zn/bB3zJCXccwzzgBBScOREIPAEi+grYYmQpQ0Eg/5DUkNCDTGtiGxENNx7inJSdX6XsPODHaDB31pRaFDZblScedPOJiaKZVYo'
    b'G46T1SzjVK1qge/TJieK1hz840763x77X8Mu+3WQ4sQYvJkoFicnHNeuVq5NJtLoiYH9f33FBndWuR8DlgYOkOp6cmxQOnNqiFOC'
    b'Teenb2AdLJY/c++NWXQ6qiK0JqwwCeQU8R8gVVk8oLy1DZqI6Za/2Uukk6HnOJdIjCfY4HEDjJaXy4aORX5QIf4EkhXfNIoq+Lc8'
    b'mYgGDix3yvKuA1Gb/pfVjHOA793pzIxVSWYyGf4NCPxb/X4izb8Y1yNfhN6jWoHWeVubZK2bK5FNbaMCQRcQI+zLYx/HaXwVAg85'
    b'65zmQ4bTaQs908blM9dATY9QSvaR0PlxxEKpfGpoV9yS1481YbfclaGui6zkVgty4yE9D7KGxERtSN0CsUSdkSgrBIYt6mlRoyb3'
    b'mUiLqB+oDToFYZABJYJi6eqA0EcbijWlk8JznAMP1Voih0cJ92t8Uxhn/n/c06C50/8T964PFQcL+s0VuxZaBq+ha9yXqnkst3AR'
    b'YjhDmbe3AUFB03MadzaargWsDso3tAR+edn2734DX0BPKYW8D781hPVC75SqeW0SsRAsBfEGU2dKVYOkT3jAuysUMu4s+896sNua'
    b'991u/2gFcQbEm/7LtcGDJTWKD7nIA8kXoVxENIg9/C7D8rP/gGDprbaCrVtLwCAqRsTAAvEyljBcmAPNBkya1ZTSGH4IwX4kxjnZ'
    b'4cRKfooWi0uWWYYEBuuuWO++YrrJXOAQdU2tAIEAooUWWRLQ8qk8GTrW2icjhXi1Bo8eNlaqxuwymyOEQdkA/eIpAV+R0p+cgNkB'
    b'lMfXkAWmUnqYGZ0Tg5SD/+bilYuffBxklDk+K5+xyY+mxhNcoAk9QCw4ApOjcwkuwUQ4hgGHOLOIMDiXrMXzZDEXnNvC5sMnpWQJ'
    b'uKIU6VP52OEL1bKTjS4p8wmRZYBJJ8Eu5UtKMNKJVCJYKKIb0v3tfeF9vwP6pFQlQO8IQoS2KJ2jpqOpCE8hawyhV5BvhMeKo8NE'
    b'BB0GbEzIQgU49t6WdJqbx2CLYFFYiOLlDcLo3PcNVtbA6AmM3FZtThgxzn94F2cOj+8+Jnf/YB1oRhxLlPHdgP4fvO+fxwwRR9/a'
    b'9bbqYVkk4sBCFzZk8MqZhAmj6wodFAFThF23duGRn1LQqlGLDmSe123VVXFnhVhvp4eeR5KMEYwcBNDnfRfWnyKlM47DvdUNkfGE'
    b'r/0HPSBLVwvwkFU9QRe+7n/9HOTAa1XkYNGRrdNmPkJB9IkQ3RXPx8uxK3WC7rwSx2EA+bLDDeDuoHkgEzfcfruByPR+W1TEBo9A'
    b'WD0sUQ2BdNXhLShx3bUNq/KRYZWzMnPPlODpFE/UC9VZAJAZtxZ9LlXOxpf4rOoayhouPp6KdvPUCoaYKRPXuHlFU1TkP0/7sCzf'
    b'hSCw6K1xuNx97i9vRtDFoPkITh1YISLwHvN2DwFGyeQOtGAJdXxRGcWnCRNEg/T2lvyN59jEoJouqGFvKxapkC6eHYIBgQJLDMSt'
    b'mmeMXJOo5MxJfl0CGz11HZdQT4yK9GxFZwMAB6BcKGaup1ihXOIM2eiSgnWakFDIVF5NICM2GEHRFMzpNCKjTKRDyRJEoRA/Ilvm'
    b'pifSxgDpBJoVzEVLRQfZ/bN66E7T69ZFN8W79d/8kGHaDSsl33s3WGwsqRAVvE2llCCg2Dx3ibIsIIriIE/uLSMgi4F9g0E2+nvP'
    b'yR8LMdXjUmmQ1fHGHfDeX+4ouRyvKQjR44J4oCH2j0duHoDKPm74d1fR6QV5MfUcWg1wpuQ2QoGrxHhPO7TpzrHfqQuZw+F01n/V'
    b'E5iP+jGqWvLeVOilD1AcMb1UtUA2c/Y7oXtUfQk3ZATyzojyXgbsuWAmT+vvp2T0zcXCr14CLFJ2jfOXAxF+EMs9wvXC/AP93oNt'
    b'ESxJMXlBXnrcwBe20Ul4e82Ik3hdehrL6DEwPO3JAgomEK966KPRkayv8X7PsXQa/sMDVF7OOm/xGKCurAAoiia6Di3ZVQpMIHn+'
    b'copafxEBidz/WUPk7SitE3OoE6KtjLWcXfuBkOMUwNZrANgpZcuJ4RBjRxGqDM3rpAARpT5/ORzAS4IHLOy3QBzzlo9U8YURNCZI'
    b'3oIKO1AsktmCdNv+7U1RGCD5iHpk0LgZ3H2JAkHxPNkVxSfhuISOHPjNYyDpeSAh4jN1ob6/g2v+y/lLl9nf6yuixUWtIUxzzl/E'
    b'NhYcaNDoQoLz9/oqyW6TYvLhIrv8q4/YP/7hzGmdnfnFH957z//+R3Ig8oSjw7Oo6CCABn2XNXYA1NcgH7hQQtwOIbhsuMmUzmqm'
    b'8XlWLSbQPPhAADlLTwFYxsGRTeanTRuNCkSN+aGGxH99AEdCmNVsAJLR8jlavVSuVu0kLTQG9glWAm4QfDPMfHQM58JeImEzfJCm'
    b'A84ew+izHn5poR391EdaJp+jfX7+QaRM7lplSLn4gXjBg2odov5EF9HwdljSSp8BI4alsbLmP/wBq1mJ9JziXdIJjTnuDRx/6pSF'
    b'V9Ycy70xDnORQewcy5xJZ/7pH96dG6PncXjGOZPqKu+lghKRclkr6rVAcIrDAqX4I2HP0Aowsm+uk2ZSzVbkCSKnB13DNm2DnXnP'
    b'P+pFwQvNgZeAUPBCQKen+JfQN5B4lTtu0kfwGICzRF3SO2xgYxxCAIbIwzZCTzCCwaMNKktw6wenCexQA20i2ur3/9Q7AWhQHU8p'
    b'uJEstci9Pn5cITP0UAFNgqCIw1xC2MMp1OgaIqxHpT+s0wELb3/B+YvQGV3m1mb8xIET5kIgpyRqreIyhCRG7Utz1wNwb9DckYX2'
    b'EHYBvEfhAUZHZLDVHfIsqpnLC0m8dKubAgKPh9EuzYtuaTUBTQ9h5jQp2ogbTGVrxnJHdO0kSNers64Da1wsOrFuXWHWts2Km1VB'
    b'v86qLqiTeOeYMLJo2DfOF+csWPeGzirmdTdLYzKu6bjRezrktLJiXcgn0vJnqaLL9q78WAk/1qKruLCKWcziTpiThMvpzCgb9ozD'
    b'P5XCT3IFrPHAcQvVGTOs7bwtV2TvvCMWmDwdFnvE+Gyiv/cjBCEFISGqO+xSE0miXeVoBHcRUUmg4LfqhBNkpZBvlRZVSsaXR9xA'
    b'EPTrXsScRe13gZllxySyJdWjaY0RGVIop4VwHHd7suUL0AjujxN2LnECpYQPOLFieqSMENRxEJ6KcdTSGJmIBMno8MEmfuJgdwm8'
    b'P1lj8e3QWYnSunHVEcdJyUJxA2EYzy4CpgRj5d6pCHsIz2+/Thh8jzemWJbNl1rkegJIjnIAX/r8gCpA/4vznEBanJjQHsS9Agdb'
    b'cRiDI8odpGhSAWio2JAyP+LMiORPBTMJNh6mYEN7yBxb1JZG9DgVxnU3+n/ZkN3ao/awvZUqQY09rg3qqNFWOcw99eIp945ZWbEN'
    b'vWX0fip/TSWU2O1lcaFDXKARA+mmr1VMoc8ZvjycGlUlwSz3l0YxVqERTlXn338NggoH1CDQniLZ/V+ahFTroHDbhGS5MdRQi1XH'
    b'8NeKrE3wihg1TDc2COettqkv8HjF31oJq2GoaEpC+WZdxbApKcN3PXZzi1KJoLVBNVTs7qLJH8QuwPEKJi+zcSSB2Ye4xog340DZ'
    b'D/kFRWqj8zuZWI7jpRju0RAk/IAtjs4ipBIMIR5lB7IaMKph/kYNT1TqBt44fD548HRIBH9b7/D6wK5gBePjX9/ilLns7U3/VheL'
    b't6LU2lGrA1jXbh/zOoKaCF+59MlnF+iKQHuH+mnxqAiAh2oQz6PHVGUqid9CKx3c7WDK9uMGBSIqfryefHmloyVzvMHKzqBBkZOX'
    b'7wBv8eIH/yAzjb2HqI632mpRUK1BvUmrF1CZDeYlC5QR3tOCWI/4E8JHLohBs9M/Wjk3svHJawmMHHwzOPLf6/WwsIwKiRB/ue13'
    b'1pDbeKH37qq4KBm5jSjUCyto2DAe0u3+/hbQQzRyU7n4K34PpEswNkh6RWgSRxK3M0C4WweyFyHtikoc97H4+aP/dZcaGbyRF8W5'
    b'6RFHF/6bdwYw/wYmRDgAWRJkbvxosiHCNTRW2K2HQSpwgOTk9VgJEjwnDxEhjBfSI40Oe7jRaxlnxs/ILuWzJ/7hUzU4bQVlTsxa'
    b'xO0YlGYD6xqIkg7qfrdLxScxrt2Rl+ZDOAQB9I912XyI22XgSf76CtOre9t/feUfLMHuvBioQAdqDPCbyOtvIAI4Obdrle+R8res'
    b'rJB+CouX0fjPPeoPRUqEIqCfXKTEIjYysSuivuo0VI+BRaLBY7y3tKQwgxdEwy5WsC6xTvC30xSdAuQvWnsrVgdU94gl4vUwr8Oe'
    b'ksy8Cd8Q9uDZHT/06GROuSTx4bRZ+DzwE1xpeTGW1CTmjF7Tu1DbgdQSko158geyMy+cQaw1MXQtQNz+UC9YoHoGrTvZ2kIODhHL'
    b'74MpvRJqj5AbuLOiVjaPlrAoIS+t0x0rJJYbGkrr2Yp3v6PacAegW2+4FDaybhnQrfAUlPIBBt7IiaM3HaIXX2IXY/J6LsCqOW1o'
    b'aU0myRnH+p15SgF7uvI7T+3Jhr93EKeDMJi4f+vkxU55rB1RPxiIIC4oHU2l5SesRPyNT4TTIUfvtfAGPTYW93vy0mbgn6RBc7Zz'
    b'/nGfowuVIMWOeStSmP+84z1tyfyNlEC6rdcVLWfdqlkpVIsAM2XdKxroea03iJXCpE6OlVwiqqsCheq/6MZADAmXFBJsF71QYO7S'
    b'pjh2EPUq6ndTkeaohfELCzfbBAGfHnP1/mpbj2MU9LIiEobqSJ1a/1C0XujvSpbx/uhL//EadsR4VJbw5CedM/ePkYhIYEEYEl+X'
    b'No4Xw/g9TSrXLe6ivQp1wkPeln+FJAtUYdB/Q0fOwZ6IA0qnibpogXeXukd+lbxUlIME3eKwsd9dxFYsLBdDjyewSADjEZyKRA3c'
    b'SsQLeThecw4hG0D2iKoMVS/QBaJ97QrVpyrOEF4WZRRK3wX6U0uGXPH2Wt43Un6yeS2WqMcThQf8IgWGfAUFDEd/j//hz1CEmzDY'
    b'tG2Wstq069ac8bGx+fn5jEu5Zqlcnc9U7WtjLliqbRllZ+yaWcG/krPmzDHFfH/mTlt2cUpcV5syKtUZo3xjipdJrGpFA9dsXzPd'
    b'rDZ1tWxUPteYjVXcSrVaw/VYpQoUmJB924DbIc+/vRh2SsidgeKAWmI0uY13zsX9V37dY2LMmBx2Li7SG17AUdSI8jsqFfBG3AEY'
    b'uLcmnEr0yqEoiKiXQUfEm+FEsxWDLqhNAAsAtfHeP4UcNV1S+/wdHCfbkPLOXgS5hK8j4CkanhLBzQLR+E/oatlxDGt8FGjEfU61'
    b'+jGm1nISeX14VVFosquzlWLyzOnT74paLon5U7NglPGu1M+F5MhzHMImohg7YntRix3aOxoFhc8QRQdhpCo+5EbalncsQssKBwZl'
    b'qyjsoT9fU/6iU4aCJ/Qnm2FnPF6/esMqPeaDacVk0qSg6RAEhjX58L7cheu1MiQl2Zvij2p0XqWHoQsp/CP4/wFQSwMEFAAAAAgA'
    b'AAAhXI25FvzYBQAA8hEAAAwAAABhbmFseXNpcy5jc3OlV9uO4ygQfW9p/8FSNFKyHWdsx7lhabX/sdoHbHCCGhsLSNLZqP99C+ML'
    b'vvRMj+bFiXFRFKcOp4pFIQjlPi4xfyimvOeL5/k+w768cooWUbZNd0HSDmYPXKLFKSCU4m4QFymVaJHv0tPp0I3emOBUo0V2TE95'
    b'ZIYzwYVENyyXYFC+rZKXj5cNWOasJKw8e5do7b5W9Ru9MULLjHqXbf1eCVZq5fz1CPGeBZZnVqJg6PB5F5L4qaT4Db1RWvmY80Tc'
    b'qMy5uPt3iSuEy8f9QiUdTAQUCFMVxw90lowkZzAMg+p95B22VLDSvzOiLyhIKqGYZqJEknKs2Y0mFSbGEmUcF9Uy3Ffv63Czv93X'
    b'Efxdec5wtIlgeBvBsEEqhbgB0rB695TgjHgNaDYrq8R+9yUm7KrQsXpPUpy9naW4lgQtgiyMoyCxuckyWmrUzTcJ7IHHmRYSdjtr'
    b'ahO4sqacFUx/ZlkToDEsMCvH8MHD17SAEU19YMG1KBUC6Ar8vgyPgdl/9G3lNSPBOszlqgbdRajDB3N2Ln0GDhVSGks9ZpH3zEWp'
    b'fcX+o62HQw39zkAfGx+cldS/UHa+aBRu4gQ2qgFQVeHMJMzfBPGOFknt527N9nAMLIMXlOS7PEs0fdeWRSnmGDhqA8GlulMJnHS4'
    b'0Uwke7rNg2QS3q4Oz2wxPE7D2+2s44bvXwFX0opivYzWA0wtqEFLvKiBtYZksMRfHmG3wQ6mn19rk4aJnOb6c7o258Ba/XRxor3n'
    b'QCpawq0c4DbHeJyfIBin1brVj4oqbxw+4lhpP7swTmZXdCjt6Ey7Ey0qtG0Fof+utBRGGZp052G+B54Mo9runG2Em+A43schmLgt'
    b'QLg6r3DUT+SU3C9wBGrGUlQKQ0PrBrbAMPyW14JKliGN0yvH0rwr6/h+efQkSrnI3hKrn/W2IB8tXbMdEHY/RhXYuGjLhW90p5df'
    b'L/AO/fT0CAcldq0rfKbogtVykWFFO23/R1S0/HflLYa1aD030z3qhGrMuOqmD5yuB4pezx3ZO98BQb2csVn1QJWipOO9DCMAYqlr'
    b'AVg8xrNmgm5BqzE/jWtL58cev5wBVSG5cAg6cE8ZIcSlEvDxJwdin2RXqWB2TS0qZ9dECJ5vRsDmD+H8pIspqz3x83zeLBfZVUFl'
    b'USzl1HuKqzYRomiqHO2Rb0x8kecK2onu0HV9gSnDv6mIpsB4kSmjXe2t0/KpoDmpM0KWuLIQmgP0MgoSmEEz0xzMiKrT4biVyxSF'
    b'5BMdHJevJp5UaC0KtJ9gNGqlrnz4LnpxySISkdylldnOfD3q5v/5Olqgeq0G/D5MIpoLYVAmjFCCMjbKYhIE6jJywtkrZ4OFplvH'
    b'Ex7bFqgu3oRmQuK6aYPOiUqzT/ule/2ceCOxN1qXZyMbEF/Dc5vvMAi+ta0bTOK4UtABNH8mKjvOwRfFvV/6MkRYk65aNzzp6b2I'
    b'4m0cH+3W6/4KmSQkcKY1yzBvxgDhrqcFdhqt98zvOC/6QjGBZ4cN3hm5GpTvw6js7Y4TL6kgj9rLyK5rwyLA/DA/i/SMPpEj3Y9z'
    b'ZyuqGxDU4aZfYJz+UpcVt5pi+tN1bHp7qytGkacC3lD60ANnV4RSDvLgNPLynOJlGMbr034dHvbr9uYEXuCm8YBF+j5j2/ajNlNG'
    b'JqisAUa7IPBCyPX3qJGxQpQCZPzvghKGl70eHePQXEuMoP5aafydLn8wS4q7QviqhQcfE+vD/+wi8PHVOKfXkiYV6pdctH19HbKN'
    b'DUV2AxA3Cr9vv+yu6wFcX2HvK2ouOYryvL3j9AnD713CAjdhdo/zeTB4GiCPRsYGUXa6W8uMFx56i77GOqkIa42diWYfDaLp+jD3'
    b'6vLj4Owd25v06tOrRjC8UwTJV6q2W6V/iMN2BoJGyR1RjuasZkTXVcy4V8zB4gaaNjsdtJWkOZXKl5RcM0rg3NaVqhS+/WJWWD1d'
    b'L09cssLWMxATClrhbcKj8qhpjKGT+vh4+ePlf1BLAwQUAAAACAAAACFcrX7vhfAJAACdFwAACwAAAGFuYWx5c2lzLmpzpVj/b9vG'
    b'Ff89wP6HC4FW1KTQ+faTYzlIt6wNliaD3Q0YDGGgxZPFliI1krKjJQbcRAkcO0GcwE6UVPKUzW7jIuhU20lk1Nn+H/H0P/S9u6NI'
    b'ynLQYkAik8d37963e5/PnaqmSW6S3DxBiFL1KPF81yz4ygV4Lzi25xOvYpm+R3LkpqvbhlMeV4LVV2y5yTbrrNVQssSreT4t675Z'
    b'GFd6e/X+vTc46LswUjSpMa6w7pv+83VlMaaTFnwTnkDrDAwSMqP4tQr1YKLC6j8GK9ustU/Yiw5bbvQ3Gr0fO8HtBglu/8BaSyR4'
    b'2IGv/Tr8Nkh/5QAmkOBtndVbOD34/lXwsBvs1YlQ1Ns7JGy12X/WIKzd7D9ZJsHefq/bUfJZuXJRL/iOK9b+9yF7sU5Y4+v+020Q'
    b'XIL1SdB5BCNbrPMKHpvsTouwb9ZYq0t6u0v9e20+b3ULlBPWfcnaG73OE1y0/2ANXkjv3SGYf2RRyyxDVCODuS8bTYgfa6+JJbn5'
    b'pAdL1tswssM2ltEFcAan9Rt1tvmaiNlSCiS4u40tsAssZO/Xg4fgzuoWuh+aABbkL5yA32LV5mmApJQrukuneaZVj9qe405V7Swx'
    b'y/ochac0r48we3OOY1yydLc8pfsUc7hgQmEsaFOfnvvb9OVr09enNLdqe1rRtHzqqi7Wl6v5btUvaXSeujVVrWVNXnYna+TWLfhY'
    b'cakxY+bTab4MIVpZr4QT8VuoS63IiRXy8cfkpNSKMzWL2nN+iYwNlpJTamKdUCB9IeZJsWpZv6e+qEZwJOmZnCFNughpbtfZ7j7p'
    b'333IVrb6K13CXnb6GztEyRwTAaEgo0B6CNt6HBZi8HY5+Od91qrz9D1eI2zzJVa2UIdPSmakKVwTayyxlTfB6nKwuqUR2ArBxgMo'
    b'gCW2uR1uEfb0MVY6FEJv9z3knTVfBY/qoFU9c/r0bz/XITpl01Y1TUsuk05rvvMH8wY11DPpjPJRYilFBmL8+ED8Kh/Zs3vs2XJM'
    b'fzwzlmnz0ro++yVkR6M2tCUKtclLNM3LQ535itaytl6m+UELixT4uWOr0jbC0jLLlSrUCMnlcmRQ9oNRqDBXKzsGtYYExBj/zA3i'
    b'n8EYWVuhCfNxE/5yZfrK9WtHTYj0h5vtl6qvlBzf+QzCkbPpApmmvjqvmcZg26mmIffK/GCXoNL5aLMl9fn0hs/V+aPV+Ak1/kBN'
    b'UgsAQaFEQYnUFuoxDb5tQ5u1ku7BWDrclkklOlYkGpLY+0VLn5O24CPvAP6RDpDUZNAi1A+qSjSFTxzHoro9ek7BgSYFuchF1nrm'
    b'Pyh0AOlcRoE2o2SGPuO+gM34ny77bgmxgb1tktOwX5VQu0v9qmuT1ITvTk5Aq/IKToXmFNdZUCZTGSzkTNR8Reoh85D4iymiQnvv'
    b'32mlU+OpVDqTmhjzS6DDgHmDQMsWkQLbUhnpN5c0pKSIqhRQRZbFpFNSPJ2QD+MQDo6B3SnhzKLM+sAliejE0H39lKmf8izTAN8S'
    b'yMubQWe9999DCE8HkEqZnCidmxwp8791bFi9znPsFEIaWhz0twZrvO4dPLg4MQZTUxkZ2tREZRKkEIAPQNVuI/j2dbC7gWgoEZL9'
    b'626w3Qi2Ye29NgAz0oq9dhZgtsvBdbXFmofBy2bcjtuNYLkNRnwN/wCdn0OvEtNI/9F9MKf/NNa+JsYqcXt8fdaimGaqYzx5xifZ'
    b'23WsCrGezCGM1g9ZvRmWzBiRbEJ00EgqbOaRhGjzA4ne3pvg0fOYnqFqFIKYRXwSds06Rg3M5u1W+9IBUFAUUQX8C/zlfiQCncok'
    b'cBMKKuEXBKxOhpIK3b51GLxFSw7YwU4sZBNjsnREaS0miAk2StOeE52eoMnwloVN7eumdVWfpVY+i5vWB3wIOcqRkixYuuflFChK'
    b'qY7AYyoDKjMpheguvFmoyqLGbI3L+aZv0YHI5IRhzse0lHXTVuIRKZ0lpjFqYiojTcaAls4OK9Jtb4G6Ct9p3AVNjKA0SE6K39hC'
    b'wm9PbDI6DzvMLsAmiwz1quWy7mJCYyFCdeGHIQtCHXEbwrGYFWLZD6eqrHtfUeNP2BIvSw0CrSFdJjzotStGkkYiFCbJYxIj4+Qx'
    b'wkH+JLuPWSTqSS4taKUUFs1sis6BXdMFx0VeE5aFkmAZQvKKEWMaEEpPRZ0zp/OjNGnQnn01ndSCO4ECwBGcmQVY44ZAE+cYiQ/Y'
    b'a8FReuN6EWEvz305E9eCABkZJDiCAM1hD8P1VBeXGnBmINLHT/ecMh09OzEPnI6FFh0ZGTeALAwZ18yZetU+ysBMITHsehJrPR5V'
    b'KXk03DOmkU9OsJwFCn9yJM5ihZY09ALYxvBNvA9WFXOGVp6lRRCSK0sugyRftF2Fwznvr8oQNylyxhgaMikU+CVYsORYxodVfJgC'
    b'uCH5Axb+50qFur/TPaom4Z6o3PGi5Tiuiu6OnU9ngKyn+k/vI6zj0EfncUQuCY2DPduPwbpwPMkM0Kf/B+Zvv2bf1WWP5xjbWQq+'
    b'7ciTp4T5kTKvg539EOZDsGjIszPeAQAXCJbWRwM+dLmws2BhZVI4VSyD8H0OI3IefEdUl1gOR2wS7C6zZ2v8kR102fqOhPbB1AaH'
    b'93dtdue+5ATBwx8SRxXSf9wMVtaRGpDw/L4/OHV9/15Ok4eyXoezjd0H4E2DtR7LlflR/U0TiEno7+bdX8MlBuguLIhogIz9QTTE'
    b'vlkL9rpymWHB4MlW4stIgoA7/pfyAzztRVFJHv+iYyHe7gCnDWkYHAYhaFAMPEVRTOPTsqT3rgvxYa0HvF7iPEmcPeUNz+5yv9FF'
    b'vhgeiw/awXYXExy85LWHqX6xk+BvJIoblAdmV2jjHLLTAe6F9vQ3XvV+girb5AwRr4fwMUECPwiTLoWe5Ko3R1yyxIAyS0IUXhzC'
    b'TMfB3mc4hWoZwXqO+pctio+f4C5QePcAYqFbNc/0lARMhaNJzL107dLVv05fmY5LyjPpYAZH5JmZIyfk7NBpJTt0RM7LirmlpPMJ'
    b'qEOPj+pX+LiSHRyEhdLkufg4nbo7xy8pRwaWz5QDiTDjCWfepAvjA1PCEfhW9T1IAqBi7KsY+8IFDgi8bkq35+jMUBTyi3G7JK3C'
    b'm84o6tjXPW22alqGioYDckUfL98A60xbk/eSxwuIO0TxPYoFrobcJawgksmNJmdDuYtYWlLV2aSq4+4KB1eFEjGgUAF/bep+9sXn'
    b'V8H71BD1lFzcQ9wLr4PFtY58C0/68ggQjoZm4f1FoiFxrhxb/O9VIEzT1KIYxUuWpSqSxyppDQDwsl4oqVjlQFsAcAGG8QIQnhDa'
    b'PBrxYM7UwpcLAhEX4X+Uj0vRxrop9ne0f/8IdHKczCBHSTiJJxpxbYUXO1miVFzHqMIRXMHyWUwjw/zNiZ8BUEsDBBQAAAAIAAAA'
    b'IVwhkghUlSAAAMVtAAAGAAAAYXBwLmpzrT1rbxzXdd8L9D9cTZ14NtpdSXbRD2RoQZalRogsCaKTfCAWzXB3ljvS7Mx2ZpYUyxBQ'
    b'XcZQLAd+1IzpVnIlQE3cQkBVW7Zl1PnS/JN8JJf/oedx3zNL0XYDRNy5j3PPPffc87rnXodhSyy9Irb+8i+ECKZlLMqqSPpVsIgF'
    b'/TwrK/GCWBLJAFsN8v50HGdVdy2uLqQx/nx189IgTAYtq30ZZ2VeQKeNJBvkG93rf/vy3y1fuLJ89brVaD0pkzxzG/380vKlq1es'
    b'Rsl4Mq3iooRmW+M4yhZEcPjub/a/erD/5IOgLcbxIKHC2aP3Z7sfc2FVxDEU7X/2ZPZg9+DNvYPHT6E0TbI4KrDpzoPDvd3Df3ln'
    b'/6vbwbaN9SRNKhqpiACjMbQ9uPvp7M692Sc7s/t7sy8/nH15DyCVm2UVj6Mq6eMon+8cvvWFqasKqBgm8QBHevbF4ccfyjp7pCq+'
    b'Vb2eD+KURhtUdWyLIY7+yb2D3z46fPfxwYM7s7cfHb79DKecTqDq9cvXHIjJOFqLDUjTqC36GRLo/JUrLgpJlcbUFpFBsv76tzyG'
    b'OPjPTw9+i0MRUJzH/acH//Vs9ofbpirKonSzTErGfP/zb8Th7tPZzn1JaOz05mOYtpjdvTf76Ikz9DhGBqOxsVCIqN+fFlF/c0EV'
    b'CJFFYwLyYPfw492Dd3cA7iAu+0UyqYBpqGZn9tlTBH/40Z6YPbh3+MEdAVwgZr97H34iRgdf3jn4t9/M7u+Igz98cvjJO+Lg653Z'
    b'vU9nn/z64O6dg7uPukFbDVdMUxwu5C4CV+LuF+KkBCa/W+JPXwk1Lg1oAPSjtD9NowqghFvVBJgw24Z/8ipKaXetVBMAV2WyrC1+'
    b'Gb4A7bahEP5m2wQbfmHl9i97DHZbgp8UcZ82SyOBDp7cbiIQLxUsnaLDvW8OHsJ67N2ZPXt4uHvPodndR/ClCbb3fEq5hALc55Ju'
    b'7xGS7ghKDSfbikRAHSTTEH78ksmDkA2hsKlPHKBNlKYNlPnk8eEezqLOOvZsbTLMIdlxuef5NFHfz6dJVqNJNo8mWZ0mwzN1elw8'
    b'I2B/z/744ex3Txt2k2Sj2ce3haYccsLs4ROQYSxzzdzFwfvvCRAIh+/f239yG/b+p/v/A1zz1gew22Z39g4e3hdnZh+9J6By/+t3'
    b'Zv/6zuwP788j20viTx+JOu0aij2m+lYEtYn6kviRwEL+SwynKEyjGjJbn5L/6jTHP7Z464PySAYwti3hkENXpNAC6rPKrYpp3Gsr'
    b'GVhNI25ksyeqgnwDG8OfLnSoRqoHy+0VW3ArauAWd3uWqpeU6Su2UJ/fbb3nz66MxpPUnhqjYSbdxQJvUlYtFynBFpWlOwW9wC4u'
    b'J5w5EDVtmGnqo5lPq34+ji9Hq6wRjY1xMYW/TrU9uwoAmrmtJ/EGcCjOCDUvqFf4msTFMC/GUdaPSUeSgQLlbIugDYB2BBSwFSE7'
    b'ptginQTuMgSgnFFFR2V8MUkZDlNIll4COyKbpil/XWW0ZRFD4gXRvSWuXGp6F9GG+gloVmieDKO0jKEmXo9xjeizxsv5NKvKVzev'
    b'T9FQy+IN8Ys4uvl6NAnZ3EvjCpcIKbzSYxyvm89sOl5l2w17ur2UAXFhPRnEQEpoFKDJifXDadZHwSRitjDDKloD4ClwyxUQZm2x'
    b'HqXTuKVWiVGNUwChzdN+EcNKXjD9eWQg/FCEGlILenX1F/TXv63WNJg4sUTkox5I4/N5VgFo6EP1i0oZVdMC8abvbWcyq9OqyrMw'
    b'RZ5rs/3VFnl2Pk36N2HBYK59WJemWSkyBAwCljcIJAQ1LcRqc0JUlI1MRRlX5yowuaAiDoOoSKIOIYG2Gv61SaPQcObbAABMkrKM'
    b'B4GFuBkwGgwurAPClxMwlLO4CIM+TjLQ020dg1w56aYyRGLlqzc0XQB+EU/SqB+fHyXpoIizsNvtXl29AVh0YdAiicsQO3THwHDh'
    b'SjJokwrskchFRrxKkMOMWAkcl1arYfhBAts4kq6N2FKoBtJcCEAPLMNY2VoouRw9Imzb6k6iwXIVFVX4MizU6aC16IEui9CCyL5S'
    b't5hmZXcIUiosSPh2SYqIpaUlFkry+4c/hCopc6xKVULVJG6sSvquYbHuYMHO2LfCwh+GRFptmEkyidEjaJgyAShXVpwptO2B2vYM'
    b'et0beZKFwa+CVq82yiivcl6p+bsnGa8FFpeWRR93L098UuSDab8qgV16PBOLnVPc5i5DnESvaA8Mn/+Y7fy3mH38bP8pGE5KpVqb'
    b'bxD38wGwCe7MqNzM+sExeJ/FbgiroSdEcstI4+4o4vqWAmRXIiti5aJNjD45e+AXnkZziP9k9KfCP9sKL+hPdkYXtNyFqD8KQ6mz'
    b'RcKBAtFf4RJxVuAwQLx4sJL04DOoJoEALTTMghb89WuHXFtBbe/kSVhEg6FBvmTkQeB7YqLfQCn2JX+OIpg73Yw3PSZYgQ0ag1ee'
    b'F2j1Zvk4yfgjvkVSDMD0gDTSK10BAL2uth9DaynaRJtkUHbTOFurRrbcPGFB1kuyRaoBJvzn2x+iLRMBykRwBZ6Mb4MGcpX481sf'
    b'gEW2A74IWtangafAYJ/t3BP7n+/M3nxyuPtAgIUtZh+9NXv7C2VTbzsrTQOh1lUTF6fsmTttWbstId1oLwfDMwEsFYHoVvnF5FY8'
    b'CF+mxTxz+jQYzFTT0lVnaC/8wONqnrmc8tHzXSJZSu23GxZ4OkEb71qUFGXoLSzuSpSlYA/gRi5Cl98n0AcUmTE+1mntSCugUmBu'
    b'Jv2Q9Fr2YlbWIoMiXJKgumXyD7H41a8I4DJwKbVrcTE2s/u1RDVC4/VCUeSgAN04xaXXxP4Xj0FykK9599HB77VTqXmezaiqCWft'
    b'2vFEbwiNodRBi6oBzgaqWZcj6hXvbdyPiPG6/LzROwpf8gN/9z74CWL/2RNw7hDt2f1vZl/vHe7uoQsx233b4kYzvmIHxJ1GWhBX'
    b'SF2GBhFYv9IqluICV1WXrnPpDWoLjatu2c+BiaAdNIOCdVVwo6e2wral1U+dEijJBDUSSQlzjQGfKMlQMoPAebFEj6GTDzvDPB2I'
    b'c9e64hyb7URZMZ6iczCKoHcEHg9ZxqO8qLoNbh/xKrKmrdiB+ZEFK1w+S9cyqqBx0XoP16nW0rkV/2ZThmpDGa6rdHRuvS0ikOZA'
    b'uQi92HX404L9/tK2smvkZskn564BVjgqqXZEC4g67ccg4NurxFgRwnhlSazi37Mw1QWxykCM8ULm3qUsqZIo5YBjiG6S3pto3COO'
    b'11EaE47wyzanoTFLGuUCBC2fo4nmS4xz6BLW8JYcRDI/GeWG7+W4qtLW6Nugc8vYw4Ua2IhYEBgNa9WacOBGrjFHi1ozpBRkubYt'
    b'F62tY4BuNc2zhuVcBCRkf3zpTjr2pGksSxbtVhKkC9BpIW1E3YK+F92RYAbCoopp4ttEwAb4i5S9pQxeQMuOkAtaXaXOnGks6oaE'
    b'Ya2ZjTc2Ikp3CJFaW3sG0JbpPaet4TpvKqM8L+PzakKOXnPnuOjqP2sbpXmf9ClarlXez9kSD0ZVNSkXAhT1R7RYqG+5aZFKVfmz'
    b'65cN9FERDw27QSMwz6KiP7oWFdG4JFtNU7/tEP15vXgp2tYKPK8HhzYcn+Z5iOGmbjvuieoxAt80LzaVL7mMbUJVSD3a4GQD3Mb9'
    b'waEZwXp1URYW0YZXoqIwXjFHYKCQYi66OwVidKmyp7JBXFwD1MMmLzUeTxKwWqP0et533AVe1EE8BGFdsthXVj1LhVfzPI2jrCXN'
    b'FcdyWsvzgdNHmkIdBdA1fHkM4LgT2FFbvzRj1yzNbsYKMOtrtmzotzJuwi35yYAXDBqg7UGpqQXswh6tUHUJ1l2rDBKQjPiXbw3C'
    b'BJbESvD6aQGGbNBbtNTVBGrIK+K/0RR9pdOyBbhBsN2gWUKF8OfHciqKdrXNBKZUXI7QkliSTQF3xmrRbQl2zXqST8s3cGiMSauC'
    b'i1gwnOjmYMKcE1UC9Fsr8ulEgEeLobUqB5NvBCJOJFgwydHKBpsm6hd5yXYOt19L1uNSjKJ0KPoFMiDNCwCWXTXEIDfz4MU1uPNi'
    b'gJE4Ab/NNCKVNXTLEutrW2yMkjQWYY1oFENwScPKSZHObFVcuu5kWo7C4DL6CtIRgdU6JZjj0I/QNR3B9dWE3B7izpaBhot7ckmE'
    b'0L1jUbsFPUI6DDBLgnZUiIcEtCF+pIG5EkHZuIjmAiPLgQoRtIiXtFvjBphAXOCuVWfBc0OAk5hjqLolWGbygH1B2pKtoxW+Aqyj'
    b'N4oW4QkNE7avF1hSnZQ8d/cTRs9KqdklUtap9oJ9IO30w1gQ9gPdWeT9Dn0indJ4DUSdVUHf2pWgdrXAn66lxnOraQdLGQS2Uj5k'
    b'mta2LYyL8SJfpnpbNuNQMRFgpVAWS89rRZFVO/pUTuhwgCYHznbAUUnDujj4WUShCyzjet4UP7BYmGB3wS4ALVRpG6vw7Cu/nQ7t'
    b'LqnIJRLDXmp/BIowy6kaFAPxv1+J61fPi3M/O0+oN+OMrepn8U/pkBUPDz+5g3GN3W/8uAaUN3mScomjyQT+hE7cWioiQKOFxAf5'
    b'N/XFLLLP3OOBK8shW0WnTm1sbHQ3Xu7mxdqpl06fPn2qXF/DNcNNbeMC0Lyg+IDOqvpdbOk1PMY62c2+zTKRjPZr5V5RlIIP04Hk'
    b'NdeDmKs12G4SVGyCLJO+tqRV3dqQGyM8hkho1TeOZXhHMO9bYE2PksEgRt9Gi6m64V1r6zWleI4sapHQfQO/qBva10QRLL6E2J3P'
    b'x5OoSMrcCA/EC+fONn4HJwnDuUdA9pStw0wKdppz1gAVVWYOlxDydDyOis2OcWBcwBZclQlFlJMfPRzgcPfpwd2vKSB4/52gDlv5'
    b'PC5kTnYiYPTTWgZYzeGUqEsCoNZVyy3c4U5ci6SBEyPFdvtP7gWODpCnr6gGrPBqIwLRKiHw99O42FwmDs+Lc2kaBiu4XzoSUg+a'
    b'qGh1P05TN0gGBS4AoE1V5NlabWYKsRXqo3akGsQNLKnJ4FnwNI30sWdd52BIuS3jyz3UPt5hlYw8t+r6KC6ndPbQGOX2RJw8n2AN'
    b'qoSBZFrJCj4hwxeZijxOh0dZCl6ERcNw8EnxYtB70YwjR/Boxp279imo1VRqEAbdtZJOPOzpnN8oy0GybkcR8w0lzkyLSh6DStDI'
    b'lGBGmHqUyIFcnA6mmpi2+NXSuSJiXqdyulrCBKaILop3nqgVy7ZUssUFbKoCzp6dCMvC43dkY1iOhpNMC5ICUDcV9X7ZbhDVMirn'
    b'R8uVKFHRCRP8IsfaddWmmSt96MxyoR5kV9lKjVvZS7pg7ELN5JxdYZChaQE0UM1TIPaCiqCqAr1ixNSUu7HQbH+u2MeGruZZsaIB'
    b'PQ1RytM6TC11ndgGyV2V6SE7SYFqxTMM+DzTmRt0zvKK72idkCJhFJVXN7LQSU/h3a7casvRMqEICR0P+Jiotj6i1UWEZTgEwW03'
    b'gjGBClNrIkFRORJW1PaUOjINdOttT0CSKMcw+TztYxPL0yhsWG54eoTT9DhfiaxmmRvXUnpGnNS+jU2DQFukbz6e/WHn4PMdmWKE'
    b'tqk55LgWleXV4mKUpOLgnduzh0/Mccx8I6hhH/pmhrcTUanZ0o61HEgeNjSk0nP22SiOcHGoSlqvb/wEysJWN8nKuKhAXuituULZ'
    b'xM8ezr4GzfzZ3sHvHwNwkySxzsFFs11aPa09pdtSO2Oi4IlBeCSFr7TDoRpdeM4/6edpsEgIK6FtTGJPd67mg01/Vq9CmZ6JpynV'
    b'bjTaPlxJxhKNXtPZGOsVHKeBTt9hcgAPJmcpJNvc97C1CGzhS0LJTkmxRIEtfL9DXojJyOBftWSRZNxa9Edzjmq3m4yNQOVnB/Xe'
    b'bG05uU1qIwfS2rW/panTVRC7jg8sMZF/Qp869cOJZLzoHTSwY1WPsC/aYBpcDd8uspOclgJM1ERTCJaxPy3DLQwRwSov94s8TRew'
    b'dtseYbvtY0q0x/VwsFUL5ZAVLc+y2kzJw7xWAN8V1WYYdACbfA0RwvRR+yiez99rMOy0NilYsDyw2iEb8644DzUgSiRPYzsDb7u2'
    b'eRvo5xsytKXnicaaq2Ud5fh+3fNzvWy3UuZ8yT12hFigLfa9kp68lfs+m0kKwyP20bH2TRA0bBr3lO0Y26NhDf4fN4e1NQijOiFX'
    b'Xc6ldh3i38AnWFQ46V1Gg0KNRV74eu6OsjaUv59Wa76H9B5tLdHGUSz3Y1XWcqZqLSFiVW+pI8z4qOqPKGnWNR9k7tUSm0duzJfO'
    b'SVwdO0YwFE7ijn6UmPl6XR0EyTP7cl77de/ECL0aHKGT5VU9VGCiH5jMtP/Z7dmX9+juiXMFA3lYjmqZef6FpIN3d2wIJuKgZuiG'
    b'GozzgYenQEflf2iMQVZQhF5mt9l2cNuk+7XlzTe9p5rMbvt0zyRzk7nM2dyLvpmdDCyeoDM+aU5bm9HF9Jjb8Owx9uH2fK4zaLhc'
    b'l+u51uav2M0kf9ucqTqeFUWDIMa8nkSGO2VL3zHFnl2MHwLzeRKAnCnF9piNaMDVcxGdOisT0d+bKhNOoQPfimzCvnaw4i93b+VM'
    b'z8kJVBTplgCHN5DLBUuIPOYM+9yheq6c7p2FBpR0ZvwyXz648SjCBVfB05MGc6UmKS61IjPRQbXEk6rsNepL8u29hZUdPHnQoM04'
    b'CKSUFYOSe1XnwUu99a32Fi5M83l8bUeB2jmhGFFbYTawpSU3praqo3+1IefrBSX0aYog2evS3uIOiU4t6KcOjsL528EKMZN94ESZ'
    b'sQRtQieGsGIxs39SNUmaTfjD3Z3DnSd0r/PBPaXo5loYx5aHaILOF3kcNIAeHcnH31ruObYGVloHyUk9qqsxq2932WHuKqvdLRM+'
    b'2/WzPvz/nz7Cozu1LTk4iHDr0UFv2k2xQa604yvYJxk0N9cY4nYvvOsPJp+dRFBbSqJG2NAW7XncYCe8aTc1d7Og5N4EERYEXmtU'
    b'US54VZMhqzs13rjix+IlN2RJnr5uZdvzycAy5hkdR05jrFZs6bEHcRUlaQNJ9fpOcGHj8aTa7BBQ/KSc2IdP9v/7KV585EOZw929'
    b'g7c/FF4y7VMvedtIikXFDXJnpnwbTY87TNamBY3G5MNbD1qBUWvFrXwhghy8gc2ZAKEfTWREm/hz3hUG77yfieLH6BUmHBsvNS7c'
    b'urZ1Ri/LUS3mYxRtHCca7DShgPyl11Q4kJrWzVtM82TtTi8KvOJ8LS2Zu5MoPNGGfPOx4GvrdN+VMplJjNbqwEKV1Sq2pi9oMsW4'
    b'B99U5DHatTsljHgP+CkCd7fXdi9tqiv1dMWxzRMispQtatpw+56uZtpN11u9nhVjkqJ6CGsAdu10tVGnyzPxI9bTP/Ku+UFGzCkv'
    b'qO4jIRJI9tVoAI4cfhGl+RMvgFpt5J1XUmiUOhA4IMeoPHg8mJTlVbns5pxo+/Js7uam7dOWoJrs43G+Hp8HEGE+HIICcW7m+FLR'
    b'i9bLNxp8+XQJlOCtYwipecZhmKCeJ2zQsPJR+IFf1Otqr6NRAXvX1Ch58aq8hof6llSw5xewSuK0Pss4lNeEVYTfuqNqW8luDpw8'
    b'uqS2liKRbdV9QNOEh0IWkZbusMjHF6S16xm/Eh/X8uUbgENp8nKhH7G0JzVseafaPUdfemj5ScYWDWp95mlwRd3vosE1cYdxwQuk'
    b'oTUoR2t9QVM/pyUtFzbUhy31OdomK5jcjRA5XOGMCB5PM3UUNc2EzprfiNuCY1/YXV37Is2jQYerPdNG42iZNr6PHA2WqavvHyeD'
    b'o9mXpAR7cidkaN++c+gJDDuhuKF1t0yTfhy68sFKNoZt/u1TjTEyu5wmIBYo8Rw/r2k12ighgF5AOftmp3XiC3WhufzZNlOqXRFF'
    b'oibZGh6YhZkFTF7+yfCy2eW8H6WxTIgKbuadn14HLbA1jm4l4+n4YhERqNeStaQqF8RfbzcMggJPgqRYHRj8k2kF+1+fOIyTsgT4'
    b'emUpcFi/+0yt5T17G3d5K105usPuNEtQMIcSLuXO4bmiNDaMicWo1ASAl66Gg1zJB3E4b9B5ypIxca646anKoeepdj7BGHTGUYH3'
    b'twOJfvOVaZuB3N3BR44sgohl2pyWXH8bQPin/sasGdbuv9GmYkB0IXbYpQ87k8Y8SSXNQYtEXERhY0K7Q72doxTZZr4lq4e0OkmM'
    b'8A6CrG4rQJZ36sVL8lsNxpjEC08dW2Rk2W3UJX5Gw0uJbA6RZ7CaeCEdOZskljrIoRAsl6t3BIooW4vBVwfA3VE1Ti/Si17c0xsG'
    b'71+qq3q00nyBb5wgvV/HjGj4CbSAf2GzYU10S9dEt7AmuoU1Tsyeu8O/jBf3oX+XqBj2E/57UpyJO38DGwqquKVSFeuLMvYfTzhz'
    b'YTNobGDpAAu8N0fYKDYped8gLeHXfPo0ih2WOZZIxOuY8pKmS4L6Swq8hHPDMAqYMEPybFs1jYCxkSMVwtH42+O1uV/9eJhvLw2s'
    b'jb/YgLHZ4vDRFjfqB798GWFDE8mt1ToYaaMS4DRb33APfwU363rMKaeo64BJJfJ47XRRdXL51u0U3fI6NQ2rWM+085o5FKc+bdkV'
    b'YyIyZXk5WQW9utb2hSWAs1HwA2CO3LGcI/xfo773WoGQsjKw5ZkXMATQR8q8NSPz9HEy9Go8QmZV0Wz4SnAyVWWuurERdjWOzp20'
    b'zoG48TyrRCNmggedflSQAenGDE3Wo3JctVtLDq0BlSbrsQwR+UdjHgR5FAZex8Vzly5bLjAWXTu3vOxDVVcOmxOGvRw4xyXoR9l1'
    b'td/lNbDQNSFbaLGfsOWFGZxFRS0oKEEuOk10UrYjZQC2ae8b7NhyWtYTxmzZhUGcJ7dn//SPMuBGiV3PHs4e7O4/+QBvEeB7Ye99'
    b'ikT0TOOzVuTJn3JTRjMHhY4YSz876VCYY022P0AlqC34Qp3JbHcog86BRUpuO+9WCxk/Nrh6/rBxyjOKtKlnvZxYg6aAp/DUQYQ5'
    b'XrOYlNIO/DCXFeSyQjgaLOPqBii98KSOGlmDHhU4YqPHv75QM/svofw0EsKNbDRTgahr3DDg2Sbnjr0V4xPWArkumFaTY6cNXfTx'
    b'h7hEUviDVURPiun5fXsPzb4+6srHLc64RfGwrfaXG62SKSP+HXk3uqDe2Gi41a+QVk7MvBx+7Gon8Ec1Ez/SAlgPw08ORE3uWX9a'
    b'wLQrvreDl/rlJY8IWBNjePPa13TUczFH4tmYr8p7qEc9l7Xq3AfSCTB2HAmxnnP1gl9tXSGSWQkYAACzRktb5BKpTvjp3eayfGeY'
    b'xOnA7iEhpfUa+/mEF+S96s6ctieYcVCBMHdYEzMv53V4aaxunMeFIjD0TzwBliaW8/xeq661GwAfDY67BRYkxcE1UIakPpOTUs7q'
    b'szI9sDqwZctR9Gh5mfx+v6aptlxZZ3U5+sUNYx+dk7U6UZ8F1PVptiDf2VGPNPBFACdJJpbv+C3UXvaz7EfERgXiVQeYQD4x6NfO'
    b'hKUgNWheBkqexU1G2+JWFW5h8Gcdn0LREyVqt/XjYwvCtvkKMyH5VKPz5JieVHOWDNiA8U+icuQLVJkf7+TLyzjdGZNFToEtbop4'
    b'xqhFqD092WAqdHK9KsY3CYqq/EVSjQyHnoKFPGstK+hHbNsUzI+r64i5j7UK5v7kGNg787To0BjMt9519BnCPbaNQbqW7CO6yLhk'
    b'OGt/LDhNJZ4WVbwHuhremjSUNsQDudCwGRSf/jTeLLtJ1k+nA/BINNq4AGYOVgxa29p5hpeJG+hgL90pNKhqDazllC/AaXAnllx6'
    b'tY7zogWf+P4VpeEoSO7y4VbEQ66yCV93SWyhpLu15qeD1OXratS/6YjqOZwyR2Rg0oYa14mEsxwQ7p0aVp1toiguGnHAgqsdcS6G'
    b'M8pkTG/ABWpSrDWMznDP0swbHTLBR5PSyTi6OifvZ6gSUZ6XAONefZTNelbUkkuOkwdo2pZUeymr8p8D8cKtVZAENxeCPj0zEZjE'
    b'QfN20pwdFNa4BgSYLxTqVx1BuK3FVfMmqbOMWDBxiwaF7SUM8ZFuyWRTPLQUvHjSR+vki0FPvCLkbUnr5uOpU+IXUVKJaVaBt46P'
    b'atBxWVZF/PokDFugQ1/h9SCqBzuzIDZUcefVeIhPXNCa4FlAUul3N6T4OJclY4J3sYjGccgBvqPqmGY67+loNwgVzxu5kmqhc3rt'
    b'CImzdIyqGl6V87AWTLXGpQg9xqg1coQRvz/MMsiYIprKRkfNn0iSJZWLvDxNO0tp/GfVAS160uyfNlTUQkK1x+8eYQhA/ocNDvbe'
    b'oyQeui9GORj/fAf/owKz+3+kP7XHGBX69eePpUS6Caok9LznFr9n02p+nxCD3OaNQusoXF8c1y9RlxiSts7K+fa3NHX8Suelq7YV'
    b'PWoYyn3qqu1c55etV1bMY1BC/6QsFvnck5A/uMweHqr4B1U5g7WV7+kkuSBhMJ3RjRa/gO8fNr1APKLjDDRUyZVSyab03icG9rG4'
    b'y1tKHtw2XJNovAuDgr4j3whQVybmP4HMe9e8KkA9OuDnpzleSC9H+QYQNUrDVpNLIlXmfPD+Tj/Cr5kPxNDIldJSMvrk6qdAphJP'
    b'rZokrSVSA9cVOCGLa3dbGbpUXK/Fw2iaVrVbe5z8LUF0JxE68TI8rn3s2DUkjFzCNEwWSltN4o7VpC+ryEhz0oTrIqsxf/IodvTy'
    b'nun8PvYYsZ7P7A8jMymfx3Y6h6lzBrMOvWzLY/c+c1Tay3Mnq4nXkDNSm7obq6u5kg0ROScepzmKtNP3f5Xtuwbwnhu7a7g77Saq'
    b'HLXl1YStzjoG/7xF3fLmyceCdfy+b1TsmHhIG9sNky26Nva2Zj+pyeuw0TrVbKd2qckwqL9havmzrkdkO6jyecRl66VB81Qivz+o'
    b'Otvvf0ywZRvTy6I0zTfiAb0CYitL80tp8V5b60z9VCJpcKzg5BOpL9tGa2OdvOWv/lpaGvPcPIGuTiP1JOkAj/B1txo3BPvedark'
    b'fNrymptwVKqd/mTymo/zwCXw70Ze3CwnUd8Jp8k9qPeGOisyj//wmbYrlWnsCtTWljQfF8Fc7VPecBijxefERPIURAHZgVy3OBcb'
    b'GszbrTWM5qHs3ZNjW/Pg378BW/Jp3aak8xbCB0RKWVrPim63aJb/B1BLAwQUAAAACAAAACFcvbYAeJlkAAD4ZAAAFAAAAGFzc2V0'
    b'cy9zZW91bHRlY2gucG5nTLhlVFvR1gWKuwR3h+LFpbi7u7tDkeLuIZRgLe7uLsWhOMXdLVCKu/vj3jfu996PMzLOSbJ39lxrykq0'
    b'moosOgoxChQUFLq8nJQGFBQ00scFh4Tw8WSeuyLi4wXaXUNWAqpmkvTw4wbOVlxZHAqqPh71xRz+4x7ZVU7fHQoKo/8/F/SwS5kV'
    b'FJRVrLyUuJaPyWnX13HtpeT9RzNL3aiioUMH7xJ1bRC9CtMAse6j8pmdkQ5Li4UvS6V121fdGK+O0bxpTqaIMJBRQ8IeZUY+ODxU'
    b'DpSorlmGTAHAboKpJ4rEWriALn8US2DOw5ZuiU4gJC5PQE1WbrGaem/JeRf5ci9yv7fuPxWY43/e+D472+ad23Xvu+Z42rxk4n9a'
    b'Do7uC4si9ztwnplFpAi4ECywlWY7fmea8Zuxed2CP7wPmgmVUhAs23Wbyf/Wbt9iV2o31o8p+pISV+lpVLPrLiBy9xsWc710K4bC'
    b'7+DZ+0GEk5PzH4zp81nuC02aOpgxJ+hC/zVIuUkajiYXNxsnkLad6knL4zhRlvzRaDhP9KVf9MUIzfgl6kHV7zH40TtdrlDEOLOd'
    b'qsZd/yb/IOmgzvnUmGwJBKCMR+m579jyhaAGRYDBYAGxeJZPHYbjIN46jSbt93jQ5HczBUJuQgIEVSUMWD6cQ0aXpw3G6vRR39WF'
    b'3LP8pPuUgwqkfE+lCPwGg6nLoriY847zbsHXMiIiog0xNuahNtObgjS7wjhZ6VQpiv6I07Sk9yxHCxUkhK5PEoV5UaI0AsXtqgc+'
    b'csPhCUHnOL2d0Xcl7iJT07CnEVfz/cK9D3yZtVsKcpc90c7fa0BlqeZjzHZST4GpptIyMsA6MTTP+LSEfJh+OEIEm+70tK5xu+gV'
    b'DYFHKfajqArYEts0ceFjqTEpVcZXwfut4Pf3Sc+bXJNnRYHPBfc5i2rdwcPzqGzrZ8/yegmT+jFU76laU7o3/tE1wRSSiAuvRQd0'
    b'xdVYwT3VNF7oOdDoiNC/Xzcc6LjzaLVGdl/Q1L1eemniX+rjFBuBiRznYoUElkLUCGZgDMk5kpZT38EkN1yORVE2icplKgNmC7Dq'
    b'VEcr/M8pIha5s9QLHwNZtCLDGxLliPwhz5zYfQf8EAECe1JpJHAh0z0w5xIZLqlyaiSNZbp1YYRCM9z2Uyj5HRNaIqHUe39CWkQE'
    b'0hpMWHjn2iAts3HQZSvxMwCMhAGXcYAnjJqB0XcWhgQhmDINoii+dzf2WDUY1SzoMP4qM/QAY5OHqBUOnHFpOuZRtlfqlrfOWXI7'
    b'LDJ8wyL2m/S/zcmZwYJEQ99pYGM8GSOhBRlmSvjkLAquMvhlCRgZywwdSMZ6RxO/oJDZnywj2nB7OKJQxEyWJe6mhtT2zdYhjrts'
    b'D7vVykmWpjENfnLLvrcOnWG3Zpa4FivjXDc4EuDklMFAPZiYl6tHzyrFSl2wVm8TL908t9dyTp2yg+7qZ1NcFinx1rYzD4qPRLAx'
    b'R+WgXXP8apVYOTKSJlhGtVModh7/y7UwVjlfLXrBJ3f6vN6ps/28Q8rH/ruN6Zw5Q/79/YFkvNDFfnsUAF+enxsZdZNPs6HSbfrb'
    b'JRi8Ek5MrQmsjblAbdX+xZwUMSCNJQJv6aJ1rUV/tjgukQVUD3RQyfPXow19bo1NWddUKn7qItiS7Em/Xal6v2+zkxm6yBsaIkYk'
    b'Tfs8i+SJlmpJXOjP9u81nvFrcZyiUZVI50XfaQ6yWOyZ7zh6IVehRiLKLkWPZ9fc1tNiy066tOrjfFb4ff5z7344426dLq04lcIW'
    b'vOH0ZBu+ExEOCs/nTpKWGFcXFfQLnKBMwvdZqPRaigxt46XfpZRVLwLOXt+s9eqmKyV8pH7R5LhXx0SGJEwLJkbkBYkeatLAI399'
    b'UeSNnryMYxkYAyqXKF5iB65Lc3I+RRGG5Q/YzCTPc+VztNaLl7UoTU18hzde0h/WyiVMcaSwhKSoaofBDTDbQQM8uX8egW1f/vH1'
    b'/Dln/YyfMcwOH3FkhOK+xFNd+ZQCApSMh9HSuK18jqh3b9kcDv/8I1GdjLBl3kdvMSDaZERYzTfL36CpIk4fKS0eqBBY8GrRbRvI'
    b'lNc0qPCM0JN8rv7a8y/nsiFOOLZam9y2smk805IrH3mjoW75r0UjFWWdy++RziXP9iBWg7SjvrrRi/BIC0h3jSUkonirSnNl5th/'
    b'PK1Urd8qGwbsx4uMwCE5S+jcS0ttw3rEJdD9gXvFOZTSIcebPxIatOAQORbTuxvPGdtxq5zHUCwJUGP3/Y3sKd4hsMfxhKT9n/hR'
    b'jjK0OUnfl6N/j22INftzzVATUrcNm5Ern06kLt8UiAelvZFijGlpCrGcxYarqaRgr7D6vqmGJK2WMrAm3SWnkd/yNcERs0minMkv'
    b'BYe9CLSsxWZ08hvUy8XI9JiWEiSUqm6PuVEb6952nd3koyAttEyeC62g6DxqvSaw33mLGLxNvtw1Zi/4m6i3hIwSWoKoQMAm3Rs3'
    b'i06N3d4hMbGUVW6EhWa5W9E84IgfXIk4EX3hUUF5UqTGU7B+bAY/wHw/D/pZxPIODvjrX2j235xWOQo133m3EpvymOPP1+X5SEgL'
    b'kTJNOrgxLR5/ffP3s6ztpnmmB1IulYpdssGTQs8Q2gSuf4zzSHa0VWUvDMgIPGmqr8/fiUcM+12bQtu0gn3gvlUXfWnN/xFHRpm2'
    b'Zb8s/p2jIYgrq1XHgmm0rtPvnvK+8vkp7rhg89jvrS+EDxSiZqLj4awWaGfGvqfwzJalMK7vhx83ePKnLt+RClc3ZvLaqTu+SSib'
    b'KF7ZczmdcwjNoahVmqJQvGjIXiZSfJOZy2pD7VWxjVwSkYyIOIJ9GstF8QzVRRrNkSLxbKidnnV/0YX4lvEs9RqJE8io/giVR74w'
    b'1kwphBWzzRqOhGQheFEVtEl51DsJaaLd/vF1+8aJq7imTWoqInhM+0y5Z6yblb+/66CK6Cca4R+w6wSFKAe9h8Z+jttivviSuLs+'
    b's8XTTUNtvMHadkDR+40TBK9sN7LBK+9dUP6+zUKgwbQMowSeSGWwAxDeCdEMFYeLGGVP4mdhks2zyCfOmDVfGBzVrglmQsYqPs1A'
    b'FQzpFj0WwUhZlZp1AJgINhzfwUlSvLmpE0KwNdt7d3EH5g2muuqOTxyFahwbHDhIa6VuCtDxPXh0SkRqDZHqcDvTiqe/6MQAL7bT'
    b'b/zz1L4yTXFbYvMP2NpdwJzKij2Q3x8/fD9aYMbsGCssoNfKgSjN8fTRCcO19EyZvJ6tlczyFZW7TbW/fYHT0TQUB2FsyPzgiJlG'
    b'LB7+BLemzSXG0a0raW1wjmVbjaZlttAoPsCfbD+Ss1HheepSZoQNyD0Ibnzvdy/I7N5vtG42fL88Gaj708bMnqt6Czf8+++XH243'
    b'+ODTOXg/PADju27P08KAGcFtLkij0nfrlLST1OFMAHzoOFgV5n+WY2On5ZVHRJ8sG2IpJbMGMRldHUi5uh8h1CxTDwoHIv9syy+p'
    b'f6crrlXafTLJf0p7bJUxttnO2cjRRuiNDJZs5ythQQ65okuTe0/fkNu96aOH5r95lR+VuGQRhinRJIOrLH6TIgloh+5CBdX9xHWk'
    b'qeOj1SAG48top5nKIndsodFXmQ80d7+eupQSZdA8vVvbHqJcVaAtbdES2yEo7GHN276e7DHOaLYvDWexWq5vY/rnv5hPgLizQrO/'
    b'aw0//dhuqxiavZagTGZuitCKR+oFZMD3QdvMnBNhCCmsXd7WBgtfsTNv/61R+5JSthtxS7V0+9zG0QVuv23t0YWGTsKEBonfSWMJ'
    b'cwx16xWg77rfcMnSsi7Ig9FsfACf/6gpygk0gXKcJJkaf9F2TuWl36wRQaFq5lDZY9n/ijlv9kto57IhOioGkYRQXVnyJXBLuqF/'
    b'2u5svIvUMrmdAR0i4/w8dRk2yzaziS3X8VtuUpGwL3tFTNr8RqqiGmOm9sh+9aWNNSneTbQ/eo79E9rfZ5nX4M0VgwIKaOibzXNN'
    b'kx17EaSfh3yN3IR2l3ZWPvhhmfu3XIXdudoiXm8WCh7A6gISLWD+mvSRsuexKDj2F7facN4VUrViEKZ06e7zhBunLNmT3P2RZXIU'
    b'rj2+mZmnmicLPse1q5B+oyfres2cEhJ4LnFmVdy6fmf3Z2i9a/yRm2v6HYwsOgXm+HMyZjgxOLhWtfnDV+T7bahSSHz4zQ69dSXN'
    b'emAkfL39QSHsZikHrKMqomuSFE9dvZ12WOZ5Uh3smpLSWSrqyfBuEVVrpy5xIXvtHOOXXYWHXXSQB5LnUL9g49pvpfkCelfxwsV2'
    b'ljX+k7tWVh4hIhioicRD3xNE/tUAEWZoCM8rndPYF22nfeytDrNmMZ8zAP3hy5ISw7f5q4twR3ist10nEeaeEaGzakWFZDCfdDeX'
    b'/SV9kSE6bXwf3GOgEDcOS2ztwd4tpNuu/zOOrgQO0Svdt1hEoIr2whKh/Cv7W83EPtLWVvDAj98aL/Px4csKCa3Qp/LhvnBpcypX'
    b'Dysk3Jyf2XDfiEZ7QLx5llJYcxzoXwDtgZ7YRJIRIvhDNU2j9YQUR5a3Tp3MkntEOFGSeLExhSQUOSkQ+zKhsgm+LBVL29AFt/us'
    b'svN67EbdMqdWq+NWpVQ/3VtKQN8cB0cWET1QTaBnTNpR9gPNCPSwQ8UCFwiqW6T/bUfoj5AQ88tfATJLZjRU4DG0bMJ7LrDl8syl'
    b'MNOU8SH5BoaEnvskDAnEfUZxZYphK5Uq6Pqz58DPu+KyKuqkXE8ySGQ5zVRi3HElSiaYSoIiR052wFLOxOfP5m+wGB1PK55WDlB5'
    b'F6x26wyVjxAzW2dd2zA0nxnUaMXPgxFXnjhbqNWNaYz4L4RjOZIkNKT+Cl/YHhsJX2odcTOOXSejQEg53Fu7uUAVupc4JezyVuQM'
    b'R7hgy07sPNrsJU2CxZ6gUzRspe7E+Bzy7H2Qnq5xRnxp6LuYAsd/ag7sgbnP8/N2E31ZOud7UQLEGSp9pZ7WodIqUCNgYPsaufd3'
    b'Xp0XeE66eD9SBiVCSUEic4MobynuV5Hzih0yag6RZX1FsmHhoGViqCfUSSaGiv3SSaH9Cc2yoBVzBv1MeTgHbDHaA28jjwbrhjlP'
    b'b4EPRTLItIXq8NnysU8w0UNXm/kJFxCl0A+LNER/dIOywZaBZenbxNaECsSjQvPFvz+wreQs3woef/lQ7gctQwbMblp1oONRd8oa'
    b'29+qWsw5XRS4ooDxTqdS8uCYefz0yMNKVhs0KFVBMi8245RVw6fkVQerm3V28zb162D9byczLvP/LLs/47oRB2DYVnlQIIFy+jNm'
    b'5BRhQsnxx54dK1Ad39CYvyx9orjf9febKHWQrv1gFXs7kCz0pWB6AEBYsytwy4FauKV0S83iM2QBnfrm4umZfSkxMOcT72eMX3I+'
    b'tEzIda85dO+eJEU2I6NJDNNTCGmBnruv18HtF1OfteEw+Tei3QjPQ+oX48o+y1G+VFYBWw2j9XjB7NrF3XDrMM8FzlSQhY/d+OUZ'
    b'EcaojWEjXawyrgBIyynRYn1Y7AsR0EExKQhopS19tlnWFAQAKgTDFp/aBBGqF3zRgqlaPSNmLPBK4xgdtJFQT6Anw/mY3hgZNz+t'
    b'6hfDa1iI7DgN3buuUMdJCzJMubfncpN25guQLzzTdJo5eUgJr9c23sMl76/0+7AoxPlSHBGvlDssT0dJ8ihz4R3CXnMg3MV7w4pb'
    b'UvIOgMnLhBAWH3Gb4JkWP5ep50fCWbZCezV3YqIYW+LBRENA58V3ZXL4APv7S5oNP6lsW6bE52hICsh8i7jrZ6n0FkQ4Wk9YPnCp'
    b'1bvyNhpAbaztDqQc1fVJujKcdzNGkTD1lUgwzIsgqIqzjg2jUt2qWRUqHCU4nScbso5Ib7SaR+/xGKrfS1U51zJE8lpoLmpb2hdF'
    b'N9jHiO4r+a2epGMhMcfMVGzD5PJg3upG6Qo8Eis85oiT3X2UaypNXtREFCruYIAZ87okxaUxI0H+GnIfAnXx/JsNknSWDsUPQdrr'
    b'xIrX9OgN2wNVHiEdbRO/YaAdEy82NoVdDbL3WduJLmenxcqtMhAP/u7qOsqPjbiY5fC0sWOwnrBLQDIjQg5g71qOObSm/6f5ND3s'
    b'xW1D/LP0n5dgugc4vWhQ+DB4mbSV/jV+o+OLbDcDO+10zBHxFlGK2QFBO30JE5FOXmI9yhUOnDTn76dXymVCA7OeXtNQFUq4qMpD'
    b'pD3rEsrA8H4VZ9S9UHv9dZkgOJhV+kkXc/+Cz4Hd3tmBZmUqWcdxrVzMQG6/7pwSTS4BSuSomx8blCqzUNnWZdPNxOD4gmk9j4EF'
    b'gbDqI0J8FyysMvVsVD4LssMVZv1+erwgtmXtiwcrPSyl779Cfl8IKgFXJp5M/0xXddZqLp6nb/oqXn37CoySt3czsENNcl8pEqYc'
    b'ccj2VAtswjH6N7bUlhIphW5HQ8quNmmQBeVnZ8pFRBFf/Epyk5i7IMxZO8VNEPRkv57OANYa5eOmL3EL39zPtlCwkNxeH2piRRhV'
    b'nWFix77uqeAt6uwNKABwBt0TwqWmfpURO7Tut0fCmVlpCNnOyepibQ3eGzzT/HKUdoYKy4vhMdgsNf7XqnYsaEaGnzQHVduAApvg'
    b'w8ij+/pOnwfKPFHNt5+L6IsgJSsY86PdZC2fiAJUu3JLb8j1S0Pd9cbo9k/zXlo9uJKQ42W6Q7ce1btjryl/q86lrOf02RTthmqs'
    b'JtI+rIn7pv1TUXGLQKqqGmxnmfROYo2Qyj57uEZ4quOH4UGNonGnIkX7N3H/EEQ5VKXk3UBmCscf+lAtg4OaN5oRdd6zn133j+Qm'
    b'zqygu8Cyt4qpQxJXhOCN3CeLs2rFIh/a/EAF+Odv6Jj38VFLQcA6xaSqes8oruKlp9Hq6XN7QGOCWWsiT3QFAAcbTBd7+tN1u3D8'
    b'8JuBMQWJJAvNv24pCGAXCKJ47523pDsQdb+RXld8Pa/os0FD6LK0kbZ4Ba+pBFDgbG3jYeKg9BfFJe/4MVGgTbIgbYm0rXN1DApg'
    b'otUYtk9cuH5txut0mgt0sxrRXHNaH5BgYwxLTYkML/aQ7cfaVd6zbMcMp9axF9FTdZ40hjAqLZDcLxYpszhW5wR5509G0uBYOu1P'
    b'uMEC0Zr4AiuRvtOgQLbP8ch/CtzLHD5roxAxhIZjYiDoCERJ/SlJJOyarUpuHgt03j/c1FvWtb+zMZFgQ5WcnGlwnU6ElyND/zEq'
    b'OTXpI3pnUiTrrV90RWxN5FOjT4EBCW9UrVr1eOW/rovLo+mvHP5urzoD/0o+emZEVJ3vbWwiiPOx46zJA3liTVONQbaw0ZTeSBS7'
    b'a/YhoYTcwIk2XbzJnuXtoXhL8TyEsurfLVhXcRmZXn7+piHt21EZPIMpmqyC5WSeRqEdO0NKvmP9ekvhRX0R21Bzt+i84lBismjR'
    b'FeewKPNcA9HctKAtkGbH76mDrt/KR6m9y4NHCWbPcJ83GiDmnidpsehQXQYyKd4yFv4ypmbyQhv3+IYS27ahddoZaTJZMou47SP/'
    b'o6uQL/NKSgxb0VOEOMeHhWOTVmGSXU1Syi6Pe+jHeDTXxAIvdZP2Ak4xD6zsjeiUDBj6pprapixObYU9fZWwI8pzy8TFD0vngaMV'
    b'vcz9YQK3ouYymIl1ELYtslD7GteRvmzT9ZINFZkMS0x/Ds4PaxlVQvpa8V+/562+brce916Omepj4YEoM5ymno/WWAGVHvNyf1Sd'
    b'9998FQqtfRrqxCO9mgbYwcbxNLIDQ46qfjtCpepzWTsxgUgRtJ8Qs0E0Yms7TXSD6jeC2+8F6PdMtGUfkgnDaj9tjJ6DgwkXaiLl'
    b'tOkAcdW0T2Z5HSURhqNQQTcb4k6cpLiSHUQXCLi5zYwnwmB2prVnlTUUjCQZESOZsxonFzISBtscuhgRfnqlENiKIa5t6Kgqb6B3'
    b'CB/6E1xMcLYmIkHid6iWlIvB1nZQ6qfzfPMSbsqCNhpjBvrt1qXqHXl1th1uiGQGdgqZ1XOe+MI73jYFJs+QxMZQOPedywLPALt9'
    b'4bA5w2dIGoflzNNwm9dJy3C0thTn93Oym+nM0xYTkbRksTVjXCvjF8oFzuQMIoJ2B1c8iTV96xxxMXyfjO2hVwfEMeOgGQc95JgW'
    b'zkxIo5N6OpnOO02sIAcF7/WftiiOEmr60ZAzrz6F9oHDvgs9WJW+UnIO4QSons9GKjM5aQf4tzQqKLZhcb+le1GiVkt5zqTXG5Fm'
    b'6n4fzz4hHrgy4w8n8TaSfE93pjNB7iusTFDrCBjzLFH5Sfdy7WADWzuwHJCSGpIwrTiwlE//DtUlR2rRx/+XYHRUCIiptprFpzN5'
    b'2Jp9TDfR2xeaHK7LKrXcdvTrMIPrE/LTL8i2jb9mcfG6A4mSIxesBsuEzlpvmk/W3Y+RU8bHVtKFeiqpnFm9IXLw5K39/oRvRv41'
    b'v1tkSeWusrcd11GO3gEs1s+EKBUNAuSVRs2fUWiZrHZhPukJooQIdKSlFpYGplwlKhtQ1H3f5H875dzL5P8ZgAm0Lem/P+xw8TAw'
    b'ZKDQjN9nVSMOwzgWzWCrWWuiCSBPuxrqta9cNe5XSp9FQgT0w7fMXHs4uHQ/2izFgdqT3ovG6ETKrbTIHA+KZxyjxIeVVjifXLWX'
    b'KQfVYEvpaHnYfsYPXTnuoAzocRsrvpteCRvJSAh2Cf1b07I2EbJkqc8bBeh8hZLk7Waz5x9N8u/3KJvV61axqhqeYckyEnu0TNvm'
    b'hQ+UC8qtgVsI1STo/6E1VR1tslyMKPW0Q/SnH7g6GHNzGJrX/mAWwWXJ79ZTEzpBBeQIajPClPgKBi0INIghMgb/EOpmAzI2D8GO'
    b'EIq27kbf7Xqp/8k7hYizoCkWvTv1Tp9vMhCyjnHREN4eG0uwU/8+ExuwJ+f8Ek5KvNiq4JkahSfPH1Gy7YhD/YaHpdg8h9BjR07I'
    b'd5mvtxXTy215lccb8gnrdIRstE1Foq8vdKFLOj4XLqLMhaZw1OKiKGeAL4q+5utqAdrPkkvcH3VeYywwsrcppZxkQn/zuQJYgtmB'
    b'xGzX9bfPP8KLLcYDTHw5Akw8Dby00vfVSMTkSMXE9OQA+5YyDAEtHWl0zM2N36amVI4Clcs7zv4xnBnTeMej37BXfUTe9BJQH/72'
    b'XHMv2zc2ij9sXOBcm6e6LwcjHji/kMFJBNrAJgAGtUSBcT7VQ//Oz0Rb3n9f5jFcZ+KktZ0l0TRjJmOvCwLl+Q/4PMSs0846tycR'
    b'wm22xtq0dRtP4wixhc87OH9M9xcBLuWlVyGazeKewCjaW8PZYa0SJElV9q44H3vOKpAZt/2qIpuAPUZqZoSkjIzYKdWLlx2FB5MD'
    b'lxO11LoScDLfnIH1NLS3PRZUXu4VWcouCQ5tsVYjq+fUHgYZldAoTg37dyGg/YFN9ynT9Gs1KJQoVxHZDKJtNTXSd289apomTQJO'
    b'QDQEJ8RlYXrqckSjaKbsQlYRMlyrOouqD+9nmmawwMeT8Xh/0KG9k3UUXzBVj0u3W+x2moke9+GCfAm9NGrHk2xO1d21bPn7fJZs'
    b'uKOGx29SWZH6KMu555ti/vyjtPAuBppHRkoOsUAap4YUAZXVUmI0q98Fk/Q8kQsrTgF0DmXC7Ue26rpO9nY5Fp+chcLHD/79bPlL'
    b'T1p82XOq2dwPDhLqYgkSlOCUYLzTn74s5Caff0eYEO/Rn+b50Qd5hfeu8Q3uJXveMq1znaKdQdRsCZ6K59dRE+z1FGiy8BYbNGFs'
    b'hK5xgahtUvp0AonbzXVKBmvm8LEfapa66YyInvQGk8pNqGFCu7h0vvdR2kdTrN0wVi/UWfy9SAcKnKuyvkyJZmY8BczKSbD96iSh'
    b'b91ghyXgwrWZzylwxUTB5MFIr51V+sOUSx54YINcjCcofkyomSngZZRYEjWIlyLG1qwcWFHTJPyGp2iA5G0osRwlriHrF5bIIwcM'
    b'aT2Nw4z7nh+nvMGBdfM2f5r7bjR1fQ3vDV540D8tWk7iQ46qg0YTwesWO/3pSf6gNq6XvI7S/vny86h44mf1KNV4Xo9G86YZDvhd'
    b'KXhHwUWtqfjwP86V73K2i6rzFsszgXVFnaAEVovAIZ6zGP+kOkL7zH5aVNA9wboI+R05MlQzTglLeoWSAazkkqeAYB06/ISuJ9l1'
    b'lUHEp4vyOLXNZW2lYW7BVve/r14syGMyuItyHvMotOjp+qCQRoESKmT3ibEjPeAGLa0FrzVpBOwIjMUZhDcQOXbuawavVnlpLQje'
    b'jrpJ0bHZXz5TZIG8nS0FR2pceYug8VshGYY6X9sGOM1CyCMw0Y+xysiQGSXVVpRlIIrfaFiSJll7Sd+RkcYxwUkGH+COKcDYnGpF'
    b'OJBq06a6gNCEZLwbAS9lLSuxp5j5Tvs10IPPtuGTmNxnZ1yL4BiFzDoYYRZBmkEVbXkNw+W81Vtc6XY8Bhd5482gwKJE+IEDsVOb'
    b'W/YIybAjW3S17+9igDWmzvBCHanDRQ4bHamxAOciALl1MUlx6pmjIEeyJULY3uq8tomZp/y+XqB+TKAFaQL8QCeM0A35V7KvIZPj'
    b'h2T5nVWMTCQs6RykrOQz/dsaxBVx6Y/TlAg4yfE8ePO6fhdSpZ5dyyITK/T4+mJgzBPCZR6tkAfYTATJIyLfZOCcaYZ5R4HXW56q'
    b'J5yITLSpFKks/XL10iQFBGFifOGOxC6cu+YKlgYdGemaKoweGZWCPij+OwvlEMzNy8BXM12WHZ1fJ6111iA2Pf2X/KvpIMOnUAYy'
    b'SGJBAVnZ7AwTBXmOEhJcMAjkw6PVUzg6HSulhsrhmOF8yF+9gsxk+KBGCTeNKyd7RE3n2Y2Es+8I4XzNsaMOt7OC5ngSoyx7HeQu'
    b'XjtBE4xc5e634X2MJd8khtE84zpxUOhQxEXt97AqM1kwewQKThZJj3cFxzuHaSfV62zw8VlaJtrk8SKznuIwdcQRWP4TXSR9U+4L'
    b'vcSfibBMKaJlQEIFQn8rOMH5AARx/o7QYvgOLFAgL3Ve/T4+DYEiFE9SPMULzuU5bY69kFIh+8zB0P7LcY8q5VMGrHUeqnt3JAW4'
    b'hgTZRV50XCXXATlbNg/gldX5fGNBcVseMqsTk9ZsVrFvT88nwZQqOuKGWkyJKT95tI5CNuxPVPXRAQ9iXz/f2eezVmAG6J4S7Fc0'
    b'Oqdax6b6pJoHTyemNyOQy023ZSfVT5f/nawOcAzsAnxuj2rzH9apHv0VVSODl226edPnaizdh6/up0UQp4yuyfMUfwm8MB10UDOm'
    b'wOS+ExazkM2uIcGLiTS0pFCjQQVdhq6SZh7kEU0jILMBFBuoHiRPE6vJvt+hsh2IesFyRxDdwRSrm367CG8xQPnBWVWfxeyZxXqc'
    b'g3cAzL2M1ZolD7liXxpTHlYMH5/v1LM4zzdgBT7eSvRQ9ZnJP9F1FJw53tXQ9oDU/g5moCbv89+tpVhDc5ioZTKHtYu9Ka+ZZINj'
    b'd0heIi34Pq92Z98jFXD3O5fefHsYUKhnSK7VO9q2zDbJXdjGs7buQeSlPWSChFxh96EGI+Cn4YZJvFNpsZswSMAdEjcS/eWaa9kw'
    b'MT6sSrady5qm1Cpp+LlYRv1xvL777vsutopTMh5TMalAhX5kAU6Bjj7yRAHZy8nvV0FECsOLMlXIwLXeg6R8Ta+UXxcex48ar9rZ'
    b'NUewR4J8pu3IL8P+YaMs2sJwK7+DwwT64qm70IZMEkx5wyxzJ5s3KkShq2EZT3ssYz+6HtPBv4qyG+LlTwzUzrQSBFpUbO4TAk+m'
    b'26hpu99KY30lSD7vRfKlVVc20YWfQVhTUWUlyWyXOjQIlBDSp8mlwuH+DkynDzl3Ig05OxGGSd+lTbrgYiHZbCe77wI/lsdxqDVc'
    b'8MIJnv6FhfCiusqZ02edo789cj5Qy8LtEFdR2eulDj8aP/EZX1kj/uCg6isSXa9a1XJTAn9Y72zpc5gJDPGfvVlYKlaCqfsuxoYQ'
    b'QtWy051Wj5xfJ7yxedsjdb6xZWnWc77gq2cp83mWSzzfJYt498WcvAbB6bPA1xXDw/IYrNr8l+nmMjaNmLqjT2PnUe4iUYIwH8Ia'
    b'QAUE4+XZqK3yZJtwGA6DYSWhi3kw6c3+GRd0e+0qqPlmNVq4Oy4956iiY7YDHKc5cL+JIyWX4e/TLvTzntI7zbUWpxKYJF0TfVCO'
    b'7eBxIe5n74+7zr7S2boMazgqQuyZN+nq12C/CHpsDHpI4Rbamq3Tkyazx7WSIDX6zzu1SsHSI8N+2Mfixe7goVaqj6oDHyLz3Tn1'
    b'clQN6oPOlWpWRLz1m3S0KsNzj5jv7poS9I41+0M/A64buglVVJprQhOSrDUz40+FvQb+XP9HB0Xn41ry8DqUZUvpyfviht9YPZr4'
    b'oRbxY5rRgBwVgmi567DE34Mwh8f0knGm6dCiU/yeAyt4H4jtlyo1VXJaPgB5Me+JcMcHDIJzmy/zEdlmPXlLzDtAdGj9HDoVVwuL'
    b'pK2ASj7HLVNNTAm7Vkd+6fK38P/3e5wh0OSb9Qn8m+fjUqIAVYgHnoji2XLLs1agHAeFQn9MYxmbiDFJmWaYefF+RFSBVyxOQ0ga'
    b'Gu2buFgrHz313cl2JIHz0m3cU3s/xFhebOciVZi+5UFrCPAhLH/FyEyVBEt4pMOfMG5hjGs7ZYq+gaNH1SJd9NgH+GXmW/atZDw/'
    b'lFU/JH5+ZdJvHfvys+S9YrG5TKAIlk58XKo27ozUgCHhx0cS1QkGGrFeVzPgzrZuWWBTzX6PuPGgsyG9/tMkkvywRCJPKiIFnOjS'
    b'43RxdemHuFIFRIO05BmShpCRMtRZ8osuhg5Gj9gtDfiW8oL+YsigvbbInRv+ELy+mNV8JG4/vImXbbDN9gqatsRypV6bPZX6O6mD'
    b'jOF/tqUf6IGMaa3Zie2m6GohJxdfaE89ak2JXafdMZEESG4+hrFQco4ibRKZSVak3w04dHg3RzLFjLTjYxA864dVf/P2dYhacIRL'
    b'E654N5a0tR7PCQmxzyzX7hYAtTeGHKDvEO0oAuy/A7zgrM4cURXChspYjjl+kO3obZHxCnczgejKa6pmP4tau0oytQj6JlDZPVRz'
    b'U5/cVMeOE4z/CtkW6MfFUMMHdPU6flFpeIEiD/t4+1f8gb5c2fg/jdKpsLE3oRQ6+4uX7xvtxvpTitLaw3NMqTs7EDM8qr1WccWG'
    b'E9UZ6EZWShG9ugsD9nNApNTHWtCna2Tc5vhhA4L1bklB9+M/ma6zHjnS0Z9QH4rCIDmHCk+rLpp7iynkNQBAzU+eC5w2axNjwl8h'
    b'cmGhT6Jp7bvbH2HzneKcrXW35xNVYpn2SlD0U0NIGYIgIzleLxv8uyu3aX1Be6leNfbnegsDKd+yHmscJr24VzGolaD5dG0yuAFp'
    b'50V9LgOzNBhqjmA0ZlrcOKWNx2cjzSVDHfb66yamLTY8T1voGbyqJUDuwD+tC+XoHyHLpU7CyKAmV6WP9e4XinHVehte82uXMbHh'
    b'4P6C0b09WeAihtX8r8EytuPAkIfHPkHR9+1fgij+07aauazTarvvOYtMzmMwFnH5Kjfo12YsTZyXmU3ak4s4WhjhtkcvyNJLmWQS'
    b'8MsRn3hP69Trzzd8ubnNK26Ibx/Eqarq+2Pj+aAJS0JCHsvv91HxJ5FO79/m588D2Jsvel7QZCZhLFSoRMxrwXpMGO+0GsTMEs+x'
    b'PhMY3vI/ZbdveM3zYKRZBMkObxG/lSUg9L4c+81gIIP3/H6fxOpDe6IgETYqzY33XIjSoAW0IQSwez7fb5rWXcj4lkE3V3QQFMSx'
    b'UPrBvlBv6rN+3cmLQ/QwWql1hfolaRTaUw11g2+oA88bw4BkPI++uatJ1AgyR0Y6Cn/kUHjSYIXGkd3U0C/TftWOvtIXG2c9CXJF'
    b'eZMhEb9gaMtglfxxqKJY8ddE2L/jyorbjBCGGp1109TVlsNp4Gw7F12te8sv+CjuPQlIHG2wYJrMkAsvNVUWqPvl8lalCTEee1m6'
    b'M0OndtyJk1jQNfPqKeaLxAYMDASqkau4vD1mwkIwdAXd5stohlTlU6UGPqAQ+tLTN/lOexxKZIEIUzUqBzP4K8HZmEYGB/8RPmAu'
    b'o58smBXh1H5khGV4ysWQELxRcWbCgAqaCXl4YpwZ/nd5ZH4wooeNAUvCwPUkmw1jkcFIsMmkan8HYyP4A3+m4q0iCX7ATixgAqHn'
    b'5B051zKq7E44yTebNXO82US992ScW7ZMUSypKWqipt2Wfa23Spbs/gf8wDpsZriPIL7zymLrWqmAJNFWf4O8ONakhvej1hCLpRo0'
    b'NBd+n/gtaU7G01fdDYIS43qSUhFD4xacj6TBqUe5uRnvyt5DMTw2u78aJsHPUfw4A6sylQY7T0XJMEZdhVmCLyJkbH9MFKPCMPWN'
    b'/Rk6nJ5q5qg9+z+nCn3wx+l0FljiyQrnhDRLjwNpKa/eCNxB4vBS7JxDg2tBlcv6T41TfrmchUpM9+8qyqzzatbvN04jX1lr16I/'
    b'HJbMDlSPbdLSlQifjvmk5ciA83kRa3k2UudZa4g0jwIaGvYTynskPOp9a/sqJUJP1EoCYfuDQfVZMV4i339AhRuYu2iLg3hVW+4H'
    b'CtIB0p5azSHTHfFeMtVizaofjLTAe4rlmicLfn2b1zoJno7/N408DmRnhml079K5n4krOWdFBbUhEIf7CHmNzyUCPMYCK3iSyjsR'
    b'doEoQv80aWLaSd7KoKFDP0FpahervROsv91Xlbry3HaVagiPf29qD+LbeQvq3o7r3aGapECrDowZRrb2Fk+Ck9p3KVByBGDgA+CS'
    b'D9rRtBz+XI8OH9W1ZZ4+vOoGP8e8r11pm76sXvERBJ4uiObi7vi+fdtz5FA6iD1bFi3byMfRCBz/TknbanL8fCDlXbPS+UovGnC/'
    b'4b2VRvk08+vrmkNsy6hHkY9jNl9TjS0fi+QtK3Z9sjQS0uXV51wHdGsmQ54pr0YHJsxJfClg+8qk9k8P4wdruOigrf2/BpdbQa9b'
    b'ogRcr6fzom9LuVtvU2+nUtPzoq984qZ6Vw69Bz8jKFzW7lLf395Xbx4Fz504urjumuznSqboaCsecbQifI4/z0S6BF1nls9tTqmJ'
    b'DReHS7WqqAnLYgHuIvn//l1UA27QUYBqEm08Cmv5H8bkZ8APP8pYFHrEyae+G9FVjwY4sjHADXBLKsNtXHYEYzcdOAY/0QeNR8OA'
    b'bwiCLwnY5wcSckvd2dYRB/jQXpGFvXfXtt68UAz8tT30BjK+P0MYL5d1DyIWiESdYwuPkcR87/T44aa8DdLaxPAoWORx7BOytTX3'
    b'9KfQj/ktBXCrQ/O/w2MoKvr+Vn2odWfOrsanhRaf6jhwHKMPCzq+f+O2+6DPmkuPcPifofQXoWZUEBy3H7fb5YwX2WWYEsKQI/V6'
    b'yZehp++1wa/HyXddam+s1Echq+e/in+CZS0IXFBBNRU/rpweFlu6B4Hd5wKMv6U9zrIih6FnNlholjja3BSvFgicP3/krXBCRlQQ'
    b'NCU5HdIch4DRNa6gNRUtiCIG8YZDfUlfDpn4blnOa/i6YDFx0wOGvhwkaX90RDsI6Cfug3dO4361GW/C6c23lOwU3LM1iEy2bAZ2'
    b'Tn1kKEqZUZgCTJAL0vBF+0GBoBmQeI2VnX8JxzR/goaUhfJzZc6il4TLNJZJkhre7UBGHxEqLDgZHK3ixqHYDNRLeZpyQjyMakCY'
    b'Sf9goihxSQh7cA1OoF3vb4Xjrp052exitrI4azpoN1bPGy5KeYmsdsVJ/vC2NfG97nCZvO+iw7MOjswqOsRr3CjQxafWTkUvzQJ/'
    b'PvJREIDGGloda0e+oD833LuqngIb0/POrwpp4Tbr6Mn/+jX21+0RrWYK1ojGcA5a9LhXGZpJWq0403OranKvBDs3KPvrQprIfwY9'
    b'cXASvJQ0KHc5H6MbrUMie7WFO8FWy/YqR0ZM6FQzti5JgUjUNmOgVIb8I5FSDMjpi2lFPGDFD0+GQT5S3n5AekAJDS0lueYGlriK'
    b'LJCV7UmLhnBMzi+Jb88u+5JPL+RTyC9Ki7SZxFasIT6NxDP1jeazP+n/2xezDt0CuTFUBYUBvZp0jcKc+EJWgDHIEjsEOUp5dJbj'
    b'zu5nyIPWu+lluQwlZRLkZ5E4SAAFZM+Ip5l2Mj+BizpLj/VeX9PwqPIl29egs9cB3TL1/zuRaZq5FFSW7Jz3NzH7cTs49xjs3OKN'
    b'47S7k1ZxvOyWq7oxvkcXbTyA3I84kT18wLCQYe868y4NeRjNXE6Ru/lsnGFFMZVSdaVU40fZQIkfeQWJ2+USDWZb4voKsZgVv1YE'
    b'QV/TljZkIkxaj++2I1m4LuTKzF8p81FnkVJk8T2uw5ce2ly8Dvw+R/JN6slhyuYke5OFezYhjL7clO+1qrIc/v/whOu0w/yLo4TE'
    b'30Yz4Ai5KWswFnh6gxuYYIKR8H2jQAUhxIodMqf9UPdbIbnmJWdHBTl8+NfDDAAernNFI9wOfq/fHKUkCtJx4eYCQ/31QF8/vM7K'
    b'f/MPdHHt05Fuj4KwfzbuWhwNZVIKvBT86EdH2+nFNA9YsjyKWHf0ob0XIAw4DUlmZt2zTIJF5rBHuYSgofvXKivFw9UEgJi8RKxw'
    b'wzdqu/lz6z74gI0Pfl0WfmQGypzoV4cTBrzO4l2NCMR+jNduXaEY1f43je6aTBP1qLIWKoT55OhSugWHGZW96gZvhDgNFuUNKoOd'
    b'JoOE/5aIWwMmzAeD/YGyyW13aCraHSJbRbbDFTZuwuqrxckM4vghrTNOPMSkQuYidDMCG1xDbQwLz8jmZqfPtWAsdoCAIor0WvML'
    b'Txe1TIhZkkMh4+j6xSHyP7Ovxaj6HGUQ3ar16gbiKdarx9qvr2MvIMnQB2TgJuWbVSuGJQ0hALcqUqDwpnpnbzSf+o8iGfmXJgJA'
    b'jgLjC6VHPkKHBF/ZuEbyIxfZ/dO/Fai0Q9U4WQ/zsGEPdLMZzP9Q+LdWITVlAIXoZXUs+oCqt+LP35euyL+AfFsBjbPAcesbasoz'
    b'Zmspsc4TTTLI5RTCqIXpxagKki3jwa7GU/IvPnao/ywCovrI+rA7VAI7qZ4D4t8Xsh1vg4sP7NWn1qwqxncrYNHh3gYO65vjf6iY'
    b'VTHgO0YzEfJbfLIsRU8GqGis37jLfZopFMGWPEcKk5DlPSjjMfDCB+wicljhA4RD4h4gURQBhi/u8EH9UyAVgp2Wr9j8nyx+V3XO'
    b'anbqfa1P0U6OoYOunyxdlfDNUcSLIfRv1nYTiqmfyhhQoV8K+y+IIyyUTBIvYcoutYIWThERLuvUNp+I5z+ReUf3abbhOkM8Cc6R'
    b'9ixZh5WvLz0X5lavZ2PE64gSsFa3Nb/mC2W22mu3L8iT5QdMtZ9ZZodZ3n3//y0Kg9PPhwbf57hSisIQiEXcEXfeewJYDVVtibzq'
    b'/HGl2fPWshmkSp/uxh9rW9RF8zFzGlISEvIe6DF6wSmOVKOQSRa6Xv3+z2xLCRyHKaDe5nJESL4bpTM1ONou+qVGboT3I8TMTfc4'
    b'OuLQE3cuJxEfoM1kaou+Y8YH3O8r0NT5qQc0IPlfBcqQLsecuV4M6D0jmkL0OqB7PHcV96y9EjsBNKA7EQUB3zxayjiPtTRYT6nH'
    b'Gj9p+svLnGk3DgQ8svOUbUowWWJJ2p5cZnAW/Yb2/P8ftyvgV2/j+wpou6MzUMdV3dV2q5wJiBDb+3le6YAWsi0hdlCiIqcXsPJR'
    b'AQnzyNFINylr9ri8EsALPmZtGh4EMjst8YiI0rCC8l+FSPiv4n5azxdGHVGCaLL6avaJCY1wRuHKtY9K9b/90HBVWrJDkpuDss4r'
    b'paeJCNekS7XjEJ7E95d68OAqDM2Tg7YA4GdZeucZ0MjT/dc5JG2gZ2AHBAmZapMELPz87U85bttMmvSloEod8TFsmWpehOJCXBGD'
    b'fv+pzkerVMBXNuI7vy9XUHuTbn90yaMrw7Aw+uy8t1HsgVbgawrG+NCikxl+JKQ8E3JbGSBcfet3c7iIaTEGvf688E1mYM/w4CoM'
    b'q5TvlFqqLHq2LU3ypbS6wUz0nNSwHbf2b2U5s7IKxNylS1YyzIqza0+EwYn/lVb198sOTYEMB2wvcI0lbZ3BgFEmuGiXPR8uuUM3'
    b'Qp4SnUPgWeUAptW45PXNdeTAFxI9us4mHrJP6/9GhlU/e4KvEZdsIydUyZXM0qD9X81B+7AdAGV3X7lD6dNfb08nF1fc6Ztk+rur'
    b'eayj8fPREI6/fJn7SmxE1XDGaIJS4FA1T0pFOpilHEl3sfDpc+t1wozIGAzw/+oMhOJGuiTkRdHx/ez1TfEgwEcihu9PMCp8b6mB'
    b'ZPqy7jVppJCn/h86g8e00U6dKunczcd99Jnrddfsvjy8/+s/qEuAZHTzRVpQcKHhAdye7x+y63pn3+TSE1pP6b12F7ti8INvqflv'
    b'CMp1GVLyLhqZhztiYGJNKNOR1P/4vsFOlnTIDiGZuLGDJ8S7j1nSi+otkAtIPFMJqNiqXUMsqKTn9i1b8tR0GaaSF0v3oiRl0U47'
    b'OtGT2ydKYQeH+GXclqEigaRN/W/fM59mY3JVX+eCuQCvhbXdq7/L3KU/5kDyR5HND63DxpcD1AVFp6O+UHw+fi+1u6czJCf2R4NI'
    b'k9w+N80J1gzdKTjxrsvD7IzMz3sTPHn4M+wSm0LR0HW8emkJemj6KJaU8W7A9AG8nOtHAT3BkXGwUz9COs6ffwbfRdaybj0O+pu8'
    b'qoZjhyEMvfT9WAQLGv6nr7Ag/zxemGdQ5nqOf745fWh58N8Pn7hX9mfAUUcRJL/rfKX2e7uwkbHT8w/xFnRWKb6W6o5jVJnDyD1C'
    b'sx6g2k3hQcrKFnD+RmOuEdfakf6uYLLdTKbIgjZbhaABGC7P9OrYFDUeM3twOmqE19wKdDcHt3mcxJSUOD9vPKe8Txb4p7wTcEez'
    b'saQbKv/nX9xC5UxeN1KF6VW7NVbg805+x8HAoOWA52+delUhb7WA5RlMiZfY3Fnrh/VOk6866kSJanu/ObTXeUwlw/SvxZg4unwV'
    b'cLmo7b/PAVULFilpMWj4jQbltpnve14GWShtEC2KonEAcDUL9Z0E478BuezQdYZwotn41zj3EGHuCwwJKBIzWcG8I4bhUDPEGofE'
    b'f8lEbMMNR72w3p2EcUQ6vhKUDwVlX6Ra82u6qNfF3QYkoMyXyhYSHldseebvn2vfvLABMR+dx2RWhIwHaLYH7OAU/A7+nmplYaWO'
    b'RrO+0mfaMTNrXMTpav77btvvMqOGlO2O13rTth+eCye55VljU6/L3nOfUYsC84uBhO/yYgBDqNOzhL5Yk9nqStEHK+I/kv3HdAQI'
    b'kuYbjxKE0MNBC3cFza007J+yduCzi+dBpPftJziTgmsj0Qba444UKarQb+iMBcRv14vbLzcN6PrKUXZt9ulKGqM/sEC3+FhSQEyo'
    b'fjCm5u5LOTQSLCoWWjJHZ+qFT3+pYN/QZONFS+QAeW4FAp5ZALYjJwvt01qsvx85AWtoPryMQoS4VNvnFRqMA+/h014b9I8uJv5P'
    b'0vIISXullERGDo3zEgDe71DBSPersvz0+V26GiY06o+++WujrsUak5xpumMrLHGGIaCCmVBDr8Fc3TrnltjTrKyp7kvlkzfjFLNR'
    b'FKLHTJssPqARgUMDH0BGKbLiiF7g6KQHVev7vZG5sd9/NNWG6bBIUCV6MgSlzulZqkESFPekhRjgnT+6vRHpvoDuvLhHVEA6yGDR'
    b'y0HcH63zYWiL/x00YAfoB1RDg2uia9sn2RlM4RIW6xXq7Jse581zz9lJZsmZWslu+5MBZBWGF4RZeXerPdD5Ynpn+zPYAUE3H3G+'
    b'6r/hF9EnEzSgenPF7qlomDer3+uLomz8sujWz7wvrLJ/ivHiamrQiULdO+ogpysIVxFTvOxGH0vQEJLG85+cewBzifUZcdxs/co1'
    b'3FyUZLfu5+LPHb67OWuOJegTP4Ed03k3+NIIGHHb0SCVZCA7V17YA3NEKR7eoU37KpWadhLBliu5lUcJW+UHY/T/O5HhA7a2A1+q'
    b'CLtdWaeDfz0Noz7iwMFn183qFSgPk90Jk0HaarJbr4ryUYMUTgZXPM/BKWqQOkm1dO3Ewg3JtWEYAIzpFdSHyRMyftiX438GnxmY'
    b'gTTufq7dqEItjiYCVawEfAqQpEh813nSrHe0LIXbrzi1t3shd2jjKuyWBtbWlR9kBT90QkrM92NzjFRYjf4thqT/DytUEKIrx29k'
    b'psE0Wtr1FBvovKYON0xAsE5cs4RJMiqb/YNB2F6e6i2idsgSfgXSvKcK/gXlaIx48ex89FV+udDYxBEfW8kuoUPZ/5UQfV2/ASHc'
    b'7oJvHcJZ9JvxqK0b/D3M50T+iHmFAgH1uQxFD9svFEV4/KB9TUdbLsy8lrJgQn5GmYTPRQ6peZPElTfhf78NHkQPaumr2zGSz4yy'
    b'3c5WWNOgbc3RQpwrFa6FpEFr4x5zGh22hQ6xwPDthWSkpqXI8508LXnFmPFo/R9QsJ1td44FuACEvlczxWSVhbmS4fUZrs6yzqEK'
    b'Go9LPBsTIBELauBmKZPk3tmn8a44Ftge66+hy296Nv3YzBWePZPdISEPq5XBxrJWFaGHFO/HeWwsvp6R584FlDJPh0OxJOHlnyJ9'
    b'yIV1XY6J0ZrfCQYN+Ylnx7ik6L/jSqIsspBF5Xta/bnngYODo8CKU7E3ro0GqHeD9FygNTF7yguoZ5uZa3BHFo/ZU3bEy3f1m+Ad'
    b'0ZwA7RjKEh7T9v7++tG8LIC//xRNDbs9Z37oxrd85+Whv7nFU326+4RiUSSK8ypx04hMnbM/9QJKzr+LV+ydwOWCF3EvBY9BMfNE'
    b'Lw7NOgtoB5Cl9Zql9Wog2HC3rz4n7d/OyoXEdZd48Uwc1JfXxgEclJdWEEiYa1d/9wnc9dthyVfPvGfnTIpXtjKjELXjLy7mO80t'
    b'YTQP/BwZOYAlF8njMQqZWrc3wcM5n8WypPv1uwMSEwSEn+hHnVkxABIgt88ka2UBiZ/ef6g2R1I8IWEy3v6rbwDmvbscIpTHMKZa'
    b'LEpguuZeFdrkW8//qlfRtqJK5EhNgPrt2qPjoREA8NcGTePLdSyt+AEfYgGouhM9ubvd25q3YnxjR5MXFU2f1O2zIkfPcuG1lhQU'
    b'RywSQUE0dFs4g5vE3UNVq7QAjMiQh5PGLwS4+noTmCDfXKxqBu88h2el18a46PL3b2pp2aPPEY3awNFkWzbCXze//BpJhNgMcyZa'
    b'QdMXh6Nq6alaKRCEmDbXx4g4zVL0VIporwM6oUWFVisrJWxCzrKu0uonjuVdptfMOPF+f7/gqadAK3LxSv5PJn76wzX9rlegaQkG'
    b'VPMDJ8LZJRjtdiW+5HnyzzcZqtphozuf/AZXoT8X2BLaJAGJHZ+xBIiIdlEExJt9gef79cNt13RMt2jvcMWNM59DzScNCh/SqNr+'
    b'MxTkZyNuZdwvPmt1TddtM1dkxfrMAcSwa1fHw9FTKNqNOPvyOOsl1fr7ksDgR4TL3o0dWCeX1B/9eSDtLC7egjDdIm3AhfVXvLfC'
    b'nB//VHHLa7BKnxAq4tJJWWFqhxV2qfY2wuevlamteMudZPcxTCKuNlzeo3OEhjg5h7Ac9u2QI1pVJZ1LePlujrMYTAYPiHKm5xmp'
    b'POocSjcJPEKHPfMb2LyLN3y0MHiOWiP6UMgMVRKZAjlgZGWN5JB/UiSWT/NqBS2pUbDQWErl8fYMZrPHNM0KoL1QFHHc/EpTf7R0'
    b'N8Eie2LlxswlxvDAQiOvb6uNhOPb9HySXv2dbV1Ic90gx7fBDrmsr9tB7UWV36UllXx4j/6KK3vFTmuJbRYuKoIpuHDJs7w+gKkk'
    b'y9n5oLWf4xUVgGTSKOOG8Okc3wuaga3Tr4G78wHAFaqKidneu9dtZvGPR2QBPaLIcjEstb9iAuRg6Q/HRWKH1uEL3Un6GteKLdCw'
    b'KUzCxvUJ5g6z3YngMP6CG59i8MfX1y3b/d5vZf68F9aj1xHN0YraAop7tnReK/xfBJ1h2wHmda73fwsAMbLtNfKy4WqbP4OgkeCE'
    b'OL8EUVvkgtMa6jlwY0MDZDOGTFf4KC1P8lXY7xoZHBEKTqmbosYERPtFotQAczgONccGDI6Mz4qr/ck6nhjo7cuGRkYEcfWxdumq'
    b'nhGj5pZ6Y6gNtIFTbAxhYwcQtxGBr1R9ap+GjEilSVo/v3NxDuFsZW+a+RHbO75b2s1chPo/SYavrg3Qc2iJ86ep3k8eMdkbJ/1O'
    b'pXCDDWIAwgoj1qt9wS83czG7RJoTsmUhvUtpxs7uj6LmvZqpN2GrA4P1Q1ZZeaHB51WTLODYZZz5bje//yenI1jcSs5MdLh0jn23'
    b'c5XdYb6kLoYZs88zuujO0k2wPuNpn+oJKrdR5aknOU3tnTHGml4wttnn8QTryZo7jti6deu3t23b9ozpj9588z90NUwlvLn1P3yZ'
    b'cu++++6PRD8x/UD0z52lb1BH6b4ednIl8Awq8y9Uxw9Fb/j4L3/84x//jrNMLKThv12aupzh30CbFhGD8qI9K+GrPeqMK8WaTFCZ'
    b'Ynf+1HnPyQxgWY3xjRxGhfLpypCAWFlShXbOEA6G8rBd2BVPe2508sThzTffvE1MAzP/3TvvvPP5O+9sIcbAR2KsSr4gMK7y/5Ky'
    b'7Da9adOmIH5v2xaBTX5ata4yEDoqu5k6qJv4B/r/C+7XWTpCef9AdFIU95KI/6Jfif6ls04cPLSG4btus8/Qm6E0bb1kr9tUVUNH'
    b'EPUz/B8G2AWcoUAyhNzQw1deY45U04vAI+w6dajs1nYvQXkI5BkqmGc96gmXNWIQ435TjHKgxICJiX5dhamldTyhvH9HmWnh8g5l'
    b'/050E0EDISz0X4xdXSPRtR9WmZPck+tM91VJQCjfH7y7bevfcu3p+4g6/oF6+O+6+D+RQkLtdYuZ/T0ndYWH8TvMW/uraAHKh6NV'
    b'xG5BSIhHCDJT/7qLqhCDY42NKDW+ocpRclX2GcpZOGiYMfMFqG42/o2XZLWLsRk7AfGbxS0TM9SAOUR/k5gb5oEsKLpqEN/ftesO'
    b'5fuFBUCidzxUgcH3JKEBUyr9T120LVwngV2utbmvrgLCGtHBJBz0G0HA0OKfi/6d6Br1Wkj8Ck3FRScGaqf7aL90iE6qDPHG4+KR'
    b'Slvj6TqbrM1jd6gUZHrYiO323KujzlTeiEMChfUZOEPNXDwybXPAZ+KCJe915osZfug3QuOix3Nzpj7VCTHGD2ASmM6M9z9EN0WV'
    b'BYSFQAxLzGx/VWZeDxHOUJ/P/6yTFsE55dmV7sn3EdqIKP3vKiB0X9gc/gHh4DLv+FRA/39I+rTgeqeS4Bo3qJ3uph2LNyrNwik/'
    b'9ohevSaxPcTEgY5QJfeDoQMJp5spT6kcruLpZSGgh2rUHJRGiDusvcloeVTXaBhOKA3hsUk0ERqEmATt4X+492c8vkJ0ssRUXQWE'
    b'8vwrEXlTmc0+VUBpuxAOPdT5w9IQ4K9Efyz6Vem+ugoI5fkR5WF+/f4HhkE+FUDDUboEW3Gdn/rUxEDtd6XbMr4/XfeWUZ4NonMq'
    b'18OQvWHmArfqOdceEtAi9pRvTtRzz479QeVwmLpsrYGYEa91iguh82gT7B3QdcuxUYcYA6FwUEz7Tf/3mL+akVLnlykfeRPz/nuf'
    b'KqC0EBCJWVWm6ywE9Yh2v7n9P/4vkH7/TVUB4eHFz6avWTxHPF+CNZvTJQFxehKGGWJufBxYkbnEmu9JD5OZhWsrJJz3tDXkSu3a'
    b'2nh5qI/tYVZDNnaEpBUzGiwlTVpET0EpXP4wQsbl94k6SlqGMspzDpdVvZDhrlKbJSRmE/N9UYzSk4BQnmYN4hc+FTBzn56uMwTE'
    b'/2zuzVuhLABU5n8V9SAgYpjySxjf+c/85Cc/+Sc+HXCeX5Se9W+6PeuoQ+0SY+F5u0bHUgS1UXx50hQmIRWlBbe0u611Z0uerptI'
    b'UYfy7TXfRAfNCmifHh3oxgq/CI+DVvtUV1DWvumoYGgfbV2qkbCM5biOX/ZhXW94a9znAGbmngREWVXXMdGPtm/f/nuQfm9O6UlA'
    b'qM4/cvFKUJmeBAT+DcrzUUlAnPzh5t2/7dMBC4ij088a9/VrnsWnxw7WAI5aC27YKc5CIkWQgojZupIOUoTBn6HFp7bprXKxjnBH'
    b'yVToLQuJI5WG+LMN3Ri2g4sWDhAReitZX2Fw5d+kl9VxUZbyYIg5avWLl7J+EkPT9SMggPLtmp4tCEZL9BFEPSl9tgSEBdNH5E0C'
    b'gmfz6UArASH6A58eNzDc3uL2eUEMOyPik5j/K2rnW3X+OoLCwoC9YT6lHJ2szu/qYcXmccqY7z5W2dHdJsF7YHCjn/pBt/rUwFCd'
    b'GCaTfQL1q9l9FK1jIhZzDSAgYOCDohjPQwgMb+hyTXR02tEp6vy7XntqleltiDFtX/hV6Tlm2BcaBYTybNv6t3rWBjvFmADhsNqM'
    b'epOe3ekBpf+LsuqP1qB8dIrYC4jFis2Nlcsrq2oA5PX10orNvjbtmTXoJovdg33j1/Uieo7CWwYSV/Wwy1CSthglC2ahfv1nRoOY'
    b'EhBqWt8hwkcB/QoIAMMqL96UDCl+KmJDl/CH0PEHJeb+Za8uzirTjw3iNILKz/ErtAqfDqge7C1hgyCffvd8XyMCBMR7GmLQRvFD'
    b'WJNsDGgS+h8OTM2CQ/nv9LDkLn47uSskHFjYGBq7ee2jVhrLyEE3Sk8f69A9JjrW75hIL4Hdt054zEYMy9WpQfoFEZ7rJloFwoOP'
    b'k4xA+hCPRSVjiEEERDPKDAwjJs3ix9u2/aWTK0PlexIQQHkOlp7jWrPWUq7TAuIoDlo+PRaYDmUQxkJU/k0wrHt0OjaGxUeSTaLf'
    b'8HFNQBglm9+n5rPhBKOtG35R+93bh0eXqJLBJcESlXBZ1/1i2Uik8IXQbwLKXPQ51tCzp8YyCQWCzZxwOq7ZY+knUaeASFD5mAZ1'
    b'fVDPlm6V6UdAvOG8uvZMRyhrO3HOAuJHPjUWoNdXO2PWbT8aNGm0RdEV2yJi4ZSOZ+nUolAJSnte57r6RpSBFqIy2C1SJ3wmXXss'
    b'oBcSC6tK6g+h6WasYGsH5SVUd5ry3M4ww6fSy7/ul3+SIYZPBfSiCNR53mXH0tOyXwHhWYM/ppfmN+N9yinNLs1FL32Ga7hYZahc'
    b'PwKCRVpxbZc5k57FRszQavycuGGPjYESzVhtbIfbImELijZOh6b/p9Fq3dNv8akCSlsGf9CpVWVw8lGviHJ0wBjrx88PSDdPfAde'
    b'TBgsdTxQNWiF8uJqygY6DTtbq068Nq95GIGW0jLGns5tR4tQ+bEMMNOvgFCePzKT4Q59RnRa9Gt6Z+qycMBBqpI7fDNUtmcBAZRv'
    b'c5pd8fPgLYp95Jf8L2kPDW7YIw4Cvmy0psw+mjMiPSmdPTX3uf3T469Pw221TXbbTlrGlqr2B9q060vToZUXgI0UdON3iWIKRsfw'
    b'jdBLXOnTPUN1IDROWTgcYBjiUzOg6xz0i6/sizFKsID4JbMPdr++VlFALEtlmikYetvWv1Vd/8rZe4Z7/F9Tn2dGTlYRELo2hshd'
    b'opb3ZqER3pouMvJIM3ZoCDrudfIMxBBkOu+nzrsPrVfH4x4KE0Cmktej2vWTyhsekzpCF8VflVwJRhJ+oFinkYYaUv37srTqpb7i'
    b'F0w8zLazFL4mqtcNXasIttGvoXQuYOs/AVXoZaF3qlj2JSBYLs7sxVHRL01oEkx9/qCKkOkET1um2RHoBz5VCcrPWo6DFlTXfDyI'
    b'XWKMDJMYCFeVmDQtUuyorapdYmu47I7rqjvOs1UZXPkYWpxKHS6kazZo2GMJPcgG2wPSUIPl2v2Ep9tr7WGdk2ZAH4GZjbOWzDud'
    b'nHzVcf+eiNWfVYCQSeSkkQEaBcKGo5PGBu79k5/PG3Rc+v+xO68dXdYOMaORNAfipzzuU11RCgSThhb7Wrlqjx30IHfpRWCE4aGS'
    b'G3bPW/urzGFL35ZMjmaic2kIghEnekunn7Ff/P7InJHRJ9SGsCvsF213Emllw/luCYu2w1+dZ6jMrFvlmT1rH+FOLeIalVaFjg30'
    b'gFh0YzGXBUTPDlSqY6slL0ze4DGpND7QRQuBDxEKTsf9+ywS19ftacPhjIyWiFAFM8IUMPN2lTaqtnqwnQG9V6hOFn4hEGi/o7sY'
    b'a1DowZIb6idWlejlu65WS1AZhglXRZTdg1SVkFnOx6BeS2+iTMVUk44sBT9VEg6XkuDIyBgG1BaZZUtBjo5Kax7IgKg6FtG+zS/J'
    b'IaoYOk8U7EB1wEONT3zcU3XqE3i8F/sVUh6hYK3hul7kRqUlRxXUwOMebqQFZIfLUl/5sVe8OE7Gy4zZBbYytZMn1e5wTKo006C8'
    b'TF+mLfpPP/roo32vK9G13zCfJOFwui7NZCRhpjzrh+3LHqEPwLJYAnGwlFZM/9D6smbAC+RcGo6IdqJF6FhMeep3aBci0l90ckZG'
    b'AbULOhnaV1phyaKqSs5+yreU/G6DRIaqbIxMUDkCNZdnAK+p7T/q05MLS+Pyg98gzacrwz1/sy0CA9ABS++j3r2LYQdjtzDq6Hi3'
    b'PthB58FPY3znkTOGBrWNLe7INot2eJbiaJqB02/8fGDiloGRlE4ndCxpEp0Ml81Q/gidIKJs2B1EPS1XGGvoYdchHMSoaa0GL2Mg'
    b'q6zK88EO80Es7REWSHKucbycx5IdDaKyDSRj/kDtgkVX9PwnnEQa6y1oS8nG9bqoY6RqnacNEl91TY9exMnBME1pYneYiFAGlWB7'
    b'RIqGnYyW7FHY1/gK6azyETlYxzP6sLEoRr/XpeFFumbKI5ohkNAmJLgmKjpVRu+grbiTQa2PTW/1f6X+YwsI5zv9xyDJ1GNH7aBs'
    b'9+oGt9Hd5ofka3GiX74Ya+gFMMZLnmHJaMm2ez05UalM7HloVa4kHOJlY6dgShW7xQ4bLc+KZggH5cEBhkA0DHlGJiJwxtxAbWCF'
    b'O5MP1aZe0pE4JMyiFSuE9Zsdr2bEeOgXqodQilwzrdLsaZHjxIHe2i+Bl5E2592gU5XVKWsPh0QX9IKLLc71gnGQIoYEAgHBQ90X'
    b'mjUEBJLS14lwzU5BaXb4dMaEQx3Tl9Ec/beA2gAdD/aH1C7RFvB+3KXjKrW1J/T7ZZ8rnKb6heoKDUWUjPdcq+M2ffMCehEN1lq/'
    b'nJ4MMsrPuK1hfQYv3MweW/vpiABpsAIrDUPSfvtQEPILgdKTC2zG+MKdCLu1tdQqAYJA55Kh+yptCk3U7ZT2AlOzAdR20Tq1nZ5j'
    b'QuoaGO6pizqTgJg/RslusPSMF+OXA5O+7NO9Y3pTngNoBBYOV5qFg+pn34ILHnZgSEoLcI40jxvpYdBU/Ddj3KH24TZ3yUNT2kdb'
    b'z16dR5NgP1h8Ih4TrdBvAs8iXEhPxnY6mZ5iM6gstgzKUR4hxHHGpkfzHnopG8yg6SVdRbL6dE9wz3DJGgQBQYsAt/qNdxqxKkIg'
    b'6RqM+1An9zh/w1oP/cfVFaMmTl7jE7UnoyXcNpiRSMPJw0rruMW+8uB38zFlnRRQGhoozH0Y4aH21JOBm/wqy9KAaPfuzOisRmfT'
    b'm1GBjYpFnD0Rx8udJHs7qNxTFjZ4WBYqn/4zv3zE18D2EdKeBqLfjDFnhO5S2m73MsyBZy1ijMG31Xc8ba0Rg+OqKrMMyveabVh7'
    b'pqa+u9DJpL9OutpoP5vy4jRIe6PetNIZ9+zcCbUDDKiXFEMDXpqPF/UBegpAqzJJSyi0Af3HEh07G7nnQD0MSa3jTtshGpaSuwzp'
    b'V0Tz15o8xnDHc3/q/fV7vb8/cUUa/GD0/+5W/grKj3fuWYSB2sRB/SZeatqan5m4nphaZeioTqd2jnBQvUyrDhSvY15ALwmDI5I0'
    b'Xl6/QiLBH3eLiHog3Gcvu0cgTP6LIgQAPUrxgXR9Ylt+6HxjGZlqvkNMR/CgAzqikZ6jA3IcySN0FErf5awYClnnw1Cypeu98sau'
    b'WHQklOUIU4s6bvbUDLfH4xZSqX23NZJmtIBdpAtvMr/EC3wkZ6kMBIvKElAUpxci8CzQMXwe/JE+9nV+M7U5beR8j3lwXZMeo/OY'
    b'sKKXXMbsQd8NI+RNDyfoAPBjCI3BY/8IP6Dj2ocffvBdfltotN3sSXnvVttZLsJutUztpifNwe36qNtzsjlgg+hoA8loAffgyZGq'
    b'0CT6ERKUaS6nujA+JnsEzlGFrUN509ACraLj0ML3idGL4UzX+IwZwwffWt/jBt9Wv/FbWNosxJW2RhSzZm5bTDOuFw1lqwTVG2sz'
    b'mtpzX51ehgHz6QWmaFTJcImQqMVPQXWtsu3hiNTP8OA0w5+3dtF1LprexBsPH6pi8MqoHwwdygJA32KnvSD3tvsmHmocSBqG2tTQ'
    b'9rRU/WFzSO3Yxxl+ORl9IAkJS9wkeXFMad6bsyfQqKjXNoZpY6YamdJ2ecFX16GFzqOFpHgTM+8nDz2GDn2nl/XuCT4U799GyeN8'
    b'V52bEYq+DLUlpjwZfjC1PiOUoc4/IiYuvHP7geolDmUhHNx+z+vesuZQF5KQaDLstNyLoCoI22XhwPqLWLJLmn6T1rAJSjugPbgH'
    b'OtDcU+neMJBhBB2/TU3GCISU9zT0PiexX0UIfn2frn40yrvSzHtZv6cNjhLsKrtcaQw7Pux3uzzVx1DnfBIOPrLrd7Y51A2EhF5u'
    b'YeARccTPoa+9NmyoYjflN/hvA1KK/bcmMnWA8iQnmVuqo1E9VQNTesSl0LmNJNETKe3+KvtIZMyE3h1xPJ6mHTgpoHS+A9/t49Tb'
    b'6/d+C+62EdATrHGkxX77VQe7buOslPa8ONSPgNC94qlLmEPqSJ0a2+9lzWFY0AtmCvSwJXHyWUdYrO9Hnac+1fVlj0eL5eKirp5s'
    b'akhvpaFI87V17gnfG16cS1w/ajACJftT9AG9t+S/cErM1uzRuMnfLra303GVBQSrebt+S+WJAC3+ZlddFu1hrahr+Wbo+yftg3qS'
    b'5sD3z1OZwwYMrRdN2PBicRckRt3FOWfrCWp4zE0fSUMY1992cx7OifDERDg12B7cIx2gwSJESKPnE6VVgQ1DDv0niE3LqETzFXof'
    b'TCeygGmnjrE5DO9Q/2/5G+EXUwwfEBhKYxNnBPJitQO0TWwL5J1hW2gF1YcfRNIajup6Pff0/vbMhKRvnaYyccrLTlCzgFgGro/I'
    b'Eu0tSTjwIazCMeZvy9idgHCBoVX+hnsj4gC83GojFPI5TzvbA0KGxhr3ouNuGrbvtaHB6j9+/qdVrieHm0mD3gHa4VP4JOh4lnfl'
    b'2aHj1tBu4zff2UxHnI9iZyn93+MZqRge6rjFmgDbHrQMuEK62lLhPq+8O3T9t3XsWWug/egb7mrRJomLOpa7zI899OKZy2YNBR8i'
    b'qXJ9BQlNoKwoBRy92azO2lZxiUagfM1TY2zLFlNnCBESnJ89FFPDLgfPRbWl57uexrmqEwcfhMZ8UEdD4LvnjQCx1hDiO4p2iNDQ'
    b'wm5DL2/mQ30PPwcdI36I3hsGQTQ6vBIXwfw6fmghcaBZSFjraF6E11dYN9eVfBzKq5K3dNppK2MWoI/ApjmXLa3LMxx9bxRMg1Ed'
    b'm6Y1ikYNgUbqRqzx7UztwQ0jbA9OW+m0Kz5uisyCfq9xrxdenDQm/T6Dmktd+r14+h7EJH3YWEYVZl6EIBS9tY7v+V1gOH62maGB'
    b'zqFlIAAIB7BRx3Mus9vn2NSZ/6Gl6RixRpznON+OuvV7rSjtX0Fs0r57eNXJUOiChUPy1UHodzV0Z8wS9JFwp44dtEofid5kR6l3'
    b'qAWqcwsNTg0tZj8SEBZKO+gei14t0vSb8SdaDr0hDWcP5xAGyn/CQiPsGPr9gP+zkGiRhN0jbvBs8jrjORzZe2SB+l5iyA36Tst5'
    b'J3oWbAR4qRYamhmNZz0ShdtA51/3jMMW13PK/w+pjrf8/o7p2in6dKy1IQ/fDUZGMFhoEAimP01teqaKSGQsA6eupMH2HBMiYxag'
    b'j7IEBtWRj4RwSGNAeo6+Fnq1gq6xq5WA0DVe8fUwXobtQWlMmX2KINBv1n8gII5yTmkECiE/PVjqRde4V9vNfwSGflOGXrOhl/PQ'
    b'hTgEB2EUJ88qEAC6trStmd6Kft6TMCzvy0xMjI7QDPT7AOm8N/9P2gFa4LSfwDQTLuUa8V/gWZVWLK6zNrLPnQPpvK+PRYXxGCGk'
    b'/yzYYyaBoctRXXdFud5eoPIYqffxbBZIqa2dLO49Y/SgD0Tgl03+aFAh1dUgaglEq7rWuVfHVfYZDwvYlzFt7V6olvq9wYxB3ACW'
    b'sjN2Pu1zW2yEm56rn2YGdj5H+EQ0Lf3HCw+nrYvNc/FKW+O6afBtVWSYQ/U9L3pJ91uLa6/qYkYBXwGEG0x3GGHm00mwXbKww+uV'
    b'2QiGSiyTTsJwte+/2EoOA6Wffyv3rHOsccEY2bC1vtK2l+08fAMbN4NhzayhqZWhNNoH76rvEPJ8c9WRtNVPSm2NKO3zL/r0OEIf'
    b'KzbztXAoppz4iM2M1itUx2I13hMeSlAnTjqfJmNYMkrpd7lHTLEIUD9JowdiGEFvFyqu6iSACOexn6Sw/RgxSbtUvm/3mufNCC3V'
    b'WYYfqodx+jUas4Uaw6995boQXM4Hw7PiMRHM2TCFC8QgK5T+qYUhPTV0C8aJDNOCbp+FA4a7ltqNrvkdfxcMhTHNqyOClncaw8T0'
    b'jpWXFZYFU9NLK53r8u4L4ajfr4mum3mvk8+nBgbahurcICqM4n7/CPA1rbSojBGGGiyeizEtlgSEBQYMOtAYkUavOvCVSEuGU7Tj'
    b'cmPFQMY5xtRhhddvmOEC7sEud0DJtuTH8mHSij1E9Tt5CX5UZmr9T8ZNjaFbN0ydW49Q8HVwGMIWcgOm070ebBJkEZuT/Incuzds'
    b'i2jBlEKkbdE7ftTvGcaOZ9cR4YeRFkafIWASyC9CSN5EWJCGsCKt9J3Wc470KFSCzqXZomKqEyid9/4Rz6BjLYZCXQMbF++wVVtq'
    b'+4wZIw43uE0ijGF80GTA5LizBm3iXjXgJ1V3w1Qo0LkIta/GVQxtlMZUHlrDeREMVPhE6Hey4hdMyf3pPwKi0CD0m/1ECN9P3paN'
    b'E6bSuYgUrmOxIlXp2D2u0LjTFvL6D6MyTMFWslL0ktekoIU1GPAsDKiT6Eotw+/pXNICEIZthz5A53ebkYt7ZKgQ70FC1EktoXt5'
    b'hm+q+2XdRcO9+D65/47X7waVv0t1hW+MBQLPlYTE7kHbT8aIQB+TXqXYNBjy7zPBKDVPIare5N/QMDRQY8bbM/lDFLYDHfGmRBDc'
    b'VIMs7AScF8FoMHWo6vq91ur7DCetBF1nY8qjvw3jbc5ZdQ9DqOpFdaYn//tusyLKg00E4YpdoaX1X+nP+fmOJy2lHXQvKy0g0kIr'
    b'0p5NWk+n8ggF5Y1FWUnY1Ql9B4ysrbSGS9y3s2VMCtwbM+8evYAoaRP839NKC+gXakAY8ai7MMAB/d/A+Nhj5Fg3APSbXpc0tnEr'
    b'dhYz82IEDFuFKAQJDVbXaOkKDFMpzylfY4abMT2vy58gAKvrREAQWaujVT/djzWdk6rjJYYdPh3g2c1QXTUIvXNsCTxbYUvgKEJ4'
    b'IsQLG4L+ozmhFRRrWfQs2EOID9L3qt5m+DrMeCStIdmwICJg19ZOMkYQ+sg0MvwKZvQMIua1B1JLAT0xmoDqbV55uMY9ZsPmPPq/'
    b'wb16w34I+k/wXYKZJgHxmsvT+7e0xFsQYjjDSDejMZspMfDFMEHHJCAwvonf7/8KdSAMXKQBHn6EO7rfH8OlzelZ9dyo91z/Sjdm'
    b'Uh5mFSJqmMoVU9FK22INCDvHM3oH2HeSY9NeZ0vCcODvBfzNWGSFcCrahp6BIzaVYgYmY8KhD43xD23ipoVD0iqiZ3WP1PdUWDuo'
    b'3pfpfc30abovCQGYpDl+Aa7bOPMw54+WgVGM8Hhtg5ioYTPFCLPDuDN2L1dZfDM4j8dmEhCx9kFHysAgCMu22w/qHPfCLMdVBJaF'
    b'W+yW7jojnLue6yUXaQtsDmkq2ElRv+8neu+SMEKbqn3HKd0ntplDvgZUtjXs1zFv6DwfoYbBKstgTjeGGHYoDYPdQRqOs9YC1Q0z'
    b'MhVXzKLoGmkNAWr2DIZWGgvQcADa3zw0aQXVl9y9T7UawyOEOK98jN/vRFNQXgQPZbgO06poLDP8CJqB1qB8bIN/zcOO9aTruN29'
    b'/f7I2AHK86Kfqzx7UwwzRKd0z2/5PdXag6s+bCp0FGhb3EOso/BvYje8nKcv5znMIDTyS0mbUMNIDlaoyjSgocVwUN30xjBmg70i'
    b'Qem7zfAwC8zb0TXYjETe0BCcXEDnk2EwmNfPz8rVv/fwA+2KqcrKqrvyrreACDdpMTTTgtzDp60MiErXOL8QBgydcCDjXRfPpvvB'
    b'jvNUq2cYFKqXZ8SnIb55er8WDNel1bydZygyGqCGsVSNkrFuMaVFw/HvK6jC+j8MVZNhBIaxGdoDUHpMBdLL0pM6mfT7GS7oZ8NQ'
    b'SOkwNxpAMfNRhtL3uHdPvX34IyAgdOwrLoXKhZFVdZxIMyH6v9NDj/CE1DkWn5EPA2Cxqxlajs7hIn9W+QaK/9gNusa93AvXRxhY'
    b'MCSHJ7RH9tDIEZ8y2kONhEaMv0Ixy0FDciO6jKDQcdaiQtGg3ZBRuWOFqO6FtQXYCTB2Niw5VxqGv9MWKA1ORC5Hb80QKoZP+h0C'
    b'QvQxBsrI2BkNAokQeiqbFrAV0bWUhsfpQe6DczwDhNDw87wWFQg2rC6ue7o5AUGZBIOo0BjSb90ndqeXhnX9jAkD6q8az4s0HBqQ'
    b'hUODRiHaqfND7210nbt0HXaVLvwj9D8WenmoMMMrFCcjq/xMAbKakghN+vngCRsEDytb8u7sSUBQj/JuUV04VRG7Ym96RzrXsN5F'
    b'5xBWxOzA0Mq0J0u50dIYOhTTucOCBSJDiXC7T4LBRwjbCzNDtQ9jMuYBaDhq0C/DWCVBEZZ1/6Y33q/zz85mI0OAiRmJbbCylXOT'
    b'7gmmP1rqrek5U6QsNJFCA9LvJCBuVhQQy6kXQgh5GIFGsrEd05PO+1G+WZgm/O5C3QtBfxBECPIGjcHEO1hdUWPKyOgM9T6Eo1uu'
    b'RpfiN6QGl3woGI7gdbdqVIxbVtu3i2B+BBkGzgOihuGR/iMgmEH5tArDUF6EHeGQaB+CQcc5X4+ge+A58HHhvq6XNQZR+mZoDPi6'
    b'5PiQGfVDDQuVmUaIyhwzHS0aIb31djEORrk5d6zRPcA4zBS0ZAq0Ed0rS6uXtdMARhW+d2ZtGEaELweaXfompe+Dj8YqUS1OVRkZ'
    b'HaGGhnMTY3t65GseboT/BA3SWgUzCWgV9FjqdfN8el3Q+2UjJewf+IjgRNbw/v098BY9prSXlb+vwDAZGQNDQw88E1G5UdMbejB+'
    b'W1jQiIn+tFJp2Ze/D+j9ETGMbfaIVRFBgy0Iwm+F3/7PDlm7RNLgslDOGBG4AdOrMfxInnnRgFNjtuDAFkDPt1ppxJzMFvQWwD9C'
    b'7+c+CWAWZKGpsRN2CIIkgEtCAh+Ok6J1yjOvtw/IGHEwjlcjZRqSOBQYxZIhMxp2atRu2HgPMgxBA3nOBs7a14CMC/QOYns9CQV8'
    b'FhC0MQvhd1W8P94nR6Whte2gjI55IVXGeIGxrxousShw10ZYhGHTDb48Hw8xE4LzE05aRFJ6lt6w1XqKSQDqv94FtgSMuWtFoSWI'
    b'IqQb78jvJwzAJaGAEZjweBiLW3qfZmSMHWjMoiQsmIdPsQ0LRuAII0A+DzMQKo5ZkZXqWVnjsGTsxtbTcSrZ4wN7zbKHp3evYpjF'
    b'FOwNhEESAImUngjBieDYq3eADaLjWpSMjLGHGjlTj7h0Mz1XqNK4JXNswyhlZjkuZsER6HUWQ+k3jkHfEJNJY5kb4cF1safoHnBr'
    b'fkz3w9QpXpTsB4KQC29NUcMzlZ+V509DL5VnlW0MvURZU8iYn1Djx7eChVcEK4GZmLO/IgYJg1zqWZUWjln8Jq2kgiM0sGWgbeDO'
    b'TM/MTlObRetUL0a+53R8QmVYrcliLlYzotHcjXMUxG8Ry9Ejzf8h8i0x4+u2wr5CfWx2u0b/N4oQVgyNiNfAfcSmOL6/BhsCz9Xi'
    b'Gbh/hmB7dB5N6dFsvM3IaAExySIxzQNiFNRpelB6XwK5FFN5ZYZrJs7BfPTGEPkoK8IvA49KtBVmUqgTpoQY8hD/gF4bIZPSIXp+'
    b'8sP0MDL1FEzONRKzK33G/ZAGpftCQOg/QoQNjTAwhkDQueyrkJHRK5gVYXZDTPSYCC0DoUFvDSMTCg2GLXwuOgmPZiJfFWpVtkwp'
    b'H9eHnMZwAmHEfSLk0I5e0zM8oTz3TKrxNSNjJMAwQMKA1YpPITjUE78BE+pIbAWGKfTSqceHWWOIIgohkgRJOnailN+MjwaAAZV6'
    b'qR8hxdDiiK69S/dC7Ae0gmdErPwc2jLujIyMXiFmpHdGZUfzEGM/IoZ9UsTWe9gN1opw/8ZAuoUZhU6kPPhzEHFrrepCEL2k3wil'
    b'CMrLdfR/UfZazMjIyMjIyMjIAFNT/z9vCxZX3nPkkwAAAABJRU5ErkJgglBLAwQUAAAACAAAACFcOPOf2ZQJAADwHAAACAAAAGZs'
    b'b3cuY3NzlVlZb6S4Fn7vX2FNFCmRirpgs6ORRpqfcTUPBuwqbigoAZVlovz3e46NwSyV7n5J0d7O/p2lHy5tKWpH1u0b+Syr/lrz'
    b'jzSv2+Ile6vK4Zx6rvuYFW3ddumDKKUvi0y2zeBIfqnqj7RqzqKrhq8fD9ZDR1k7V96Imnxe274aqrZJO1HzoXoVWdW3+AVL+ktk'
    b'7avo8F56rspSNNmFd6eqSd0sb7tSdKl3fSdwtCrJAw2Z70fjhtPxsrr1qRdc37OcFy+nrr01ZYrLvHZO+Cua4UnUdXXtBeED8aNH'
    b'4vuPhwfP9XzKiXsYOt70V97BQcKSx+fDN7djvM3gtht5CfXWt324XVeN4N182/PcUpzgRu4WHtDDy6Gbez4J1Hfkll5EUMnP2ZWX'
    b'ZdWc0qLml+uTF13fD/RIX98OzL++P5NxOVDLUQDrPsV1Jf7CQl8/0AIFvx7wt2qut0F9tbfBfPZVKXr1dREDVx9F2wlHWXH2BFmL'
    b'94zX1alxqkFc+rQAoUS3NTcQI5//u/VDJT/gJTjUDClophBOLoY3AWY98St4E/Bq7EtcYonqHWMQicInaGLtNfsEz5R8Ts4yakBS'
    b'GUipfbSv/hVGm6EiEaDaKEMa6sSbqE7nIQ2pm9ViAMkc5BmN4BxdPxCXDA3qnPUx78i0alFn5HOkyIs8LwqLogdmWd0L9PYr7yoO'
    b'v83tAlFTpAPPbzW4C/y732HAAwZmgmmaCwk2QsJav3/8Ybv9QxQWQrIxbtEpRvIqPNp3pz/zEqIM9R5DSD0EYV6UxTqYMN61Up1O'
    b'XYezmgnlMz+z8toeucf9Mt7aAxzhcIzR5N7GHEGwMYetDM0H7DRpzfvBKc5VXU7mSJIiL0ODXsnj5k7KJby80OIS+Ebph/aagteM'
    b'L1F/Vqi3xJvi1iEA/I30sxYZHj7SY6gJAxJcz+RzvKmFp0wFsQptz7/j8Hi5AaW23YsFozwHJLwBaFZNLwZQs4XShjv8njD1teqr'
    b'vBZAocLIdcQrsNqnTdssaUDk51Ut5tCfTyh9nVSGkFUN36CnW/eE4KMPKITpLYjp9zhGfSKmD0N7gQ9D59RVZYZ/HH4bWqdr38AJ'
    b'Zbc2oKZBPmshQeyvBS3tp6510OJlLwchFGlTICwcI7SE56EhLmB4Tdkdca8XtRxhLxvE++Co5RT5WAU53aKUYWHMZK7tNlbumOCb'
    b'A3zLVUSiD4KL9XBgNKIKFpN6p7QB5wiEEhl/50hEmUYm/RUWaCPvc52e0YkOdzZlW9x6Z/QuEHCWa50CE50BPUo5i8rSfPn+cwZv'
    b'4Wk7w/ssiuPQ7DitlOjn1GCQsi6YVMu8QaiPS95C+tIWHINNJ8wQkZ/FaONlLG62MecpxSxdFL4A5uwsaKxWuDyYrGbLErLAi5OV'
    b'OSHv/2KxQuNHQilUCZRT16egOM9jlJKQQrFgGVFBAUFYjxDWuR9DDvTYYQL6xA8DyV2xUFL/ejKKCr0JPPBzgYb6zujHto5H4aNY'
    b'+CI3Mo6LjIZB5P2umF7AGJOqNstppMS0qf+35ANXfogLRXsRf8rmH4unw/dnr//s8S9l4SZyxX+Y+KXPf5d/sE1EC+A/8mLqW/xX'
    b'rVPzXMxEhSsi6W+TIkU0SlRSDH4hKUKJwKBEeTuDV6pFAX77BgnHxArIc4PKdCySHIWdiLLGc7lI4pIvCvpbBZmgadVrh7/bBmv0'
    b'/jAtbXn25kSuUtk9bu6xssy9RkGhjPaquHguFJNJQd9WVQsVsj0VBtsyz9Ms35oKOFZgG7guwZrlPx7pAbYhK3SVNNwmUR4XQWaL'
    b'pkrAJSnX6AFLOMdpu9xIxbAY8piq9b3EVVpUgQmSPamTE2hZK9sM+y+YvATwopniAZEGk676xWQD1eNFpx3su54cbEHwz/NPke5u'
    b'9YDS7Bam9yoWB8LlFwLr8BD6EeRCGix6rNBX0LfC0xEluhzNdacgul9BrUulESWvkF3FXvGgCUTJ9D5+bjH+Jy1Uti6jx2U87pRV'
    b'JwpFFTzsdtG9Exag2+b51zCKQefKsHOFBML8WPehhRfQkjBq+lBOQrVe0tCnJFZtckiFb/pTK+U4WGi4qtR44EHEpEyKg15TGYfS'
    b'MpYFZwcnVotUZaYkCV0pWXgYFwN1VJaFDFlpq/23PMpdKX+qi7Y+u82a9IhMYM4GWEF2oJmLpTzoXQfCmDjHSG0rbmMQVYbjtj9e'
    b'TZQaQIcyzJm5Gpp3mZLSLWJRJtFSym0nck9ItnYxI+Vsf6e68JPYeAGAfB4LGQQEJVhE01FhqPWCglo21Y/9y503TZDaj/kx+o7r'
    b'JiRm49fz3A3FM1yYGcOdADBFFXSNMrzXN7LdvjHEFLkuyZGs7LgKp28GGzmHQh/uqlCzJypQOZlM9H37bhPeSTPhN5l64i/X6caW'
    b'WCUHdvTUwEdNRzRn6q0V1UWyi1zdr1htPyZr8hDluSelv9YNNsdb8uPgJMSUu6lJmDv1+RGPBRfrJ4eubU47jyZYdKv2d1PmzE/y'
    b'JAdsWMBxf+H1XEblrGBlsvGRRLkIegi2qNsJzl8v4gNYvIie4MtDJ/gFeOxa+Iscvwin5P15bD3cLzK0exsOoOIXvHYREBxP105I'
    b'0fVOJ8pbIUpwchXGTevoHdEU4vlTxYAeF5BP3kB0qVMzG8Ex7onuoEjVyKpBI08HHQgccF5dBKjvZ3tzyhrjAfPv55nNub+NXNQ9'
    b'4U1Jni78fVxN0N00n8vJBcWK9GvbZFFr0ETNkW0PPkbV17IctmZm3ripykR7I57e3O654x4WasvBxd05kWEbqgZrhmCqhuQYPFrK'
    b'mtQSuUotPwi5N+cem3BPwT6mDU9NiZazNRRy5w01PB2rx3E+Mmlbjxp3ZB6nccudjbN/My9bDnoIuTMm2zu2dA3mRtO4wUzNzEkz'
    b'XQI1rmdL3w2fdDOgU5+vq4UgnB2t4HXxhEUJcaA28dUgStPbG0XpkVE2TonMBEo1H3ompW2sFszIFBPgnQmVqhVNXTat6gU9ulKr'
    b'kFWuWKFNEy3D4sQXEldEp5mYoR7PCtxM7++NmBaZ7bviEtNOin/G/Lc6g5GK/otxvVO2Gkdnuryxh2QIYUNxtudNrj0yM/93YAm2'
    b'372THZhhFsywlXrIXrcLtFdRs70yAtGa9AxQeqRD7SnrbkUyDpD2Eo6/tDvZ9MJLRg3cWad1G7oXh3Yv6VEMEPQpFR2BCg47NOba'
    b'axdOFgl2rbkdSGQhlgOfu3g4zedU6IFI2XZgZ8DNopXcywHhVinaPSY0t7zDSKRAakpfMWAUIPv/AVBLAwQUAAAACAAAACFcb1OR'
    b'72kOAABHIgAABwAAAGZsb3cuanOlWeuP28a1/96/YjJ2AFKiuHyIeq3pRRKkaQCvc5EU/SIINUUNJWYpUiUpaZW1gNx7nYvcPHDT'
    b'AGldwG4dIH2gaFE36cMB+qn9b3bl/6FnXnxot5u21+tdkWfOe35z5sxIUVTk3kZn30IILzOCsjwN/RwffgsIfhJnOcpW07tvIRfh'
    b'WZ4vBgcH6/VaX9t6kk4PLMMwDmAc2CV3ssz9ZE7ueGMSZSD1xvht4ud6kBLyDlHOQAO++NP7Fz/7X7R78tnFh3/EGgrikvbwC07L'
    b'gbb70Q+ff/p+hW9R0jjfVi0NT6PNYkYt0lAgmN2Hj86fPsADfGxayPb6qI8MZMIvPFFSZ9WJ2sg6NjvInjkrB2tC7tGD3dcP//rn'
    b'3f98fPF/TN5GZjdyWsAHP72WaRybDmrP2qs2DFnGzOwWsp99dvHk51KmsAk/PWRQo6ZDFR07MDqz5narD2PWvIucmVXoePgrYdcE'
    b'2bbufM/xLGSBIqqqjYxVX3e8Nn2iilttrrm/6s+dlmnO7HnLBu8KfSlV1aYhtFv9WQ9i7h93QfHMNCTLVLLM2pEN8UGYJsTa6s1s'
    b'yTIWQXV+wBg6LTvvIPYpOfKF0GJFDnLuWDAoh4KYDkHQ1sxsU2edlT03UG9VCAcLMVHtO2CkPzN77/Cg2sBnrczCSCz8sCKagW6r'
    b'P29ZqMtmBl4wcG0pJIJl7OdhEiMSKbk31ZAfZRpaedGSqAIgHDVhTuaAmUniL+ckznU/JV5OXo0IfaOiDGEIhQFSQIfKBHQ/8rLs'
    b'rjcnIArUkoVZQC+4KF5GkWDOyWn+ShLnoBDYGQcXSEm+TGPGRAnbqt+wqF4Vrnt5nmb/gtd331LYkoVFVLgfJKnCRYcn2mqEkkAu'
    b'TBBIQ5Ip3IpwOSP5S/Aejpc5UU409BY8x1Nlparf7HkIdpQTsql7vAh9cJhHhWnF0M5WIVm/nJwOMEW2BUuxjbUgjKIBjpOYYA0q'
    b'UXJCBthfpil4+UoSJSnWMCe31uEkn+GBqbedghaFMfE9CqU0WcYTXBt4OwnjyoiXhl5rFk4mBKh5uiRbERt4qnuLBYkninB34YEl'
    b'7Wwy4CVmCMGN0P37ouLo0y2kRaYEpGVGeOBpPIHAlZhXWUFcAekYtOpZGCsxaqC+qXetPmoi09Rty1GB1O7ZfUt3unahe4VaXCqI'
    b'EpjPFVjdlvUvXs5LQ3eX8zFJlVjPk2+Hp2SiWHzqilmaQh4WmcImQQsAPcuUZFs5ZwzKMOK6Lg7n3pRgOVLM/XCI6Wzsnvzn7r+h'
    b'bv/+wcWDT+D9TTzShlBQNHzx3te1kdfYyJjKfPnb2sjLeDTiud9WEDMOY1rNY7KGoBdKCWQkkBxQFEvXS//EbkDjcwOdfdLJwudf'
    b'/RF2kvOnn+JDwRkGygvUij7zMoUxAv4ZAfDPCdpwpEp2NjKVI6q+WGYzJdAjutOpVf9Fhl5KU28DG18yV6iohpRhDCWjyPZIdW9z'
    b'So2sRySe5rMmPn/6CJdUCl8Fo7/+GWGV+1RbdQDXBXDkmRJraJ6Mw4hoKIxhK4aFK5Nz2bEzbmwQbzXl+1oIHp2VyeFq1GLGFSVs'
    b'6o56EKsNu2OU6o/sgeV0R4d7ACmGzb4z6BkOJKBUYPUMOeeXgwlCAO+1kfBJ9qEskBRAwtmOhmbP0EzbGA2GjgFPbWlDuFRNktBc'
    b'KNbnADJleKptRhpHTyUZsoYRn2TusIhUeEELEzghVaEjNMQ3PKfrBT6g+0bf7FlBQJ+8dicgNn3q9rtjoI2GzNIIDaiI0yP9wKDD'
    b'nY7vE1qlbvTavhc49MkxSM8nhYj0gVb2iOSIljjXOKQft0ybfTabqgxA+vp2mEPGXAWqkmJadpOyNewmU9kw+2oLpqdhwc7hKnSo'
    b'1VEPOoeFDmoH9EBNlXveHlJKc9Kg55YwGLTMwzoD0+QOh6fNvGHTzLOnvrZpeg3F7jV7De6wCiN8sofGqKmctooXtaHbBshYliZo'
    b'5qgFwmYPiJ26XJ1rNCqd2UKfAL3vv+0+OAzK9S4LgFoHn2xDOs9GFctstq8Kh3nb7tIM2GrpHlVoN01HiFQlakxmtxbI3nxzuLvS'
    b'VwHyxam22NDyA3uGsjhVmxjhJnveqOrhnoqJi49xkyuiWcToFfmqZ1HoE8VUZXXCag0WDJOu21HF0uEl894tuqEi1kO5OIhaXgDR'
    b'TKNkjamxm2eTLUZ846ZvbHkVFL7vu9jBKFl4fphvXKxbDj64fa9i+wpz12guFN08kx4f6b3ugGZENztNQFiDLhi2pvhSgcnsmqp6'
    b'ya2KBuhMBrCpb/dc++fTIvoejCj9DqvTLjYN48osFTDFNyaO70BtGUC9CYJx0MeXvDT1nlPQJl428+iO4GJoN1C/q7OxTQR6W60J'
    b'ibzN4OYZzUWLJoHF37TVhqNus0NgCFPCqvag6kScpHMvou0WWUEpJ/hyGhDLw4sWZMK4qnIErm62m3qnzXJvmo0y/U3LVKFIu2Yr'
    b'OLwktybhdAaYH04bUFPsxhR+AvYZwGcAxNFlIS93vdMw4yuiWC0pmSwB30q2nGsLtjvCU1MYGIajxmJIpUaaUV02+/Dzw9SPCPJP'
    b'6Tx5uWJQ2Pgb8WbSt5S+MLh1nGYdas2eBTWua1E22h1fCVy9t5deWQfk5zUenRbebLgn/esMmSZY+gYFtt6+pOIbhUzdcaTUDdIN'
    b'4F8tJrGF37s1FUzskHD75pkIjVcgrG5vHUxv35OtRUG+oscg0aToA+p9xdoVDQW0OQNYcYY2kxQLKNC7HFa44ZTg1g42bAkP6BKO'
    b'Sb5O0hOormKLPKpQW5yEq5x0hUKzrcmz0T16Nrp5tt7Cn9n2nraAVpCkK/JStoBV96YHocjj0j8+0Yg6vsxy94rWTzjmQKRtp2gD'
    b'Rdb3sEIhSuEZ0urXWJdALgd67Y7amNVB3W7yMbNHoVxFcviiDRWrb4yh9aEVa+x5tHbVizKvwzbUYbPBFTltWnspPGoTjOhc6GEc'
    b'k/Q73z2+Q0/IEDScqoqGUnR9NDtqU1Dbkhp40ATUT7ig7xJyknSs1PGShe8QF3BSTTdwhbl79YG3ZZo9xP5Ydof+XjV7WgkjpgvL'
    b'6aRd2NxLT2CXwOXpnlJDaADDW/3OYQit396BCDqZBjs8/sfrB+2eBqeZqRu+2KPVV4OpgtcjGkbTGrAPR647ZqnplrvoMZ8QpstP'
    b'MsVTG6lK8VlQ6aGWU6PLvAq11BlYuq1eKVUbr8GADujdgW47bOqrJy6WoHLi3b0qUeyTN/pWP5hM9vdDvUsLCYuUlY8rpQtmqFNF'
    b'MaOFy7QqBnp+3yD15qRaMWl57VTYux7pwA5dYbf7lJ06USS8ZRoAF6vzkmmaiP7yq8BWp4tavd6xabSR7ewNdnvwvxr4eEwXVsVQ'
    b'pyjSLMp6gTb4wm6x4MBpqyjN4wkcSIJyAsRCYTNwaalAUzcmUPqgi2AXwhqAcQmN4165Tb2FS2CZTMIVrATa+iQprYIoW8xISupj'
    b'nIZrtY0eoBlXtvDiUkWLWcZa6UBNKkg95mZdv6RKC/JdXgpRZnqLgTUei54vVK1iG/4fYEGB7MfTOm9TPAWx7Bl4QFI9vwsQNrkW'
    b'6KQirrh2c44O0O7DL3ZPHiFOxlIhzadUx4qVxk2Ut1SU49JkTVJvrfj5aX1y0iTJ3eKicUpyccv48ub1iYJZZlsB7d2Li1LlBSpD'
    b'71xeAG16uozlFUI1+fzmCQYrswN+RmHOH5P4Df5NwtYFLVXJMF4sob8TN1jU4eooT69Lv2gwtCCmf+hTDk9bgdhlrEOBpfdoSfqq'
    b'588UZcP2PC463BwplAW22gn0eEf8YjsAPAzqdHZnnQN9BNW26sLcy/0ZmbilIb7VVnkAKyRiwAvC6TIlHHuMKjPJXupXsXyXYDdO'
    b'WNu7oTvCu8d/uPjds90v3wW/nr/38e6DL55/8AzT093Fr3918fGz3eOHaPfT9y6e/Pz8q7+g86c/2T1+FyD06PmPgf7k0fNP36cc'
    b'zz/6BPCFzr98Clz1ZeaLdQouwyNbJHyteYs644yx0e8gGGqZdan4+eNPLn7xoM4/J7m3t34pCVcA0WR3X8Jb3BQ55rdkUlcJ+5lG'
    b'5Ws2poD5WX2pM5KUZi9SnneHHGli9kR7oF01xPqJmrUwqpvi/LSmJXsjyTLnQ2L9XDfll2aczaa8SR0U788+F1ed6mFynT58/uW7'
    b'u//6DTp/9vTi88cUFRcfvbv7/Onzzx7JVNdxIMIuFg69C9eYMl7htAmkPYxGl+7O0mR9RULK+wIoG1xUpax6HuZw/uSUvds22KT2'
    b'oJJt5uOELhs6Jmew+BpCrctfsVWEicyHuMsVl/RetM8Yt1iUopyXZxPwWJilLvD7XBCHggvTKUaASd4Si8+9b2Bq35yq1Rxzvy4n'
    b'dcz8g2nN5UrkYIJUoLGebxaw84vRw7E+8XIPoEC/PViL2uqeFJfb16AkEusPi71reDJi604UDXTx1R8AQHgv0bCDLSGDJxSvUELv'
    b'32dPUEePxDaG5be5uC5IC2zo51BA92UX18iOBWaw2BNxkzvA64YoQbuH78PagLHCxrXxT0jmp6EodMKA+v+B4z4YfwCdmOwnWM9S'
    b'gotmWT0EhmrfURpZxnAi0Hj1K7+hqKHwepBroLoqOJm8ugIk3gmznEAbrWA/Cv0T2GUAdcVefKSzGJIC1OM9SNeKaBhplxpA0f9p'
    b'Sb0Vy5Zjlt1sr9eD03BW3yrC+Ltsnv9BKYS5fvO1l+mBex3GE1iXb75mf/97r7/1+ht3j2DrTvLEB+9ZK3//vtkx6O74tx9/E/+M'
    b'XfmAgNVTBxVT/Dulst7SJQItz5Vf5YhmTwZ6xbRiTQS330/u/vRIGhT1mhVlUawLAPCGQULAW2iFMY3NizzaQnemp2QReT55ZRZG'
    b'k5TECpMtbknKXHwbioV7BhwTkg5oh6jVyhS0VFuVfjf3d1BLAwQUAAAACAAAACFcVhcP98kLAABZJgAACgAAAGluZGV4Lmh0bWyl'
    b'WltvG8cVfvev2DIvLeAVJRsG8kCycAMUbdGiRYr2tRjuDsmNlrvb3aUub7LLBIrlILYj2ZJLuRQgJ1EqoLQlOwqgokB/Sh65w//Q'
    b'M2dm9r4k7T7Y2p2d+ebMuZ8zbPzEdI1w26NaL+zbrRsN/kezidNt1tbdGh+gxGzd0LRGn4ZEM3rED2jYrA3Cjv5hLfngkD5t1jYs'
    b'uum5fljTDNcJqQMTNy0z7DVNumEZVMeXm5ZjhRax9cAgNm2uFVDCHu1T3XBt108BfbB6Z/XDNTk7tEKbtu7+WmPHj9nzMzYesZOJ'
    b'dnv2cEf77/cau3/O3o40dnQ1vdzRore70T8+19jhLrs6adTFUg5iW8665lO7WQvCbZsGPUqB8p5PO2pkxQiCn280fdfQiUPs7cAK'
    b'aguXdmx3Uy60nMCjRmi5jm4M/A26eLFHLF/vE08CBFYX9l28DL7R9yJWzXyvxZ5PA5AN4QesBAgM3/JCzaQd6muBbzRrJglJHRYG'
    b'rr/yCV8UUtK/XWs16mLuvGUbVsA3w2V916SgRYN+n/jbC5dbDjxSx6Dvsqfnu+YABShWZY+3DMExg999PSrSuy+LVQiXEifYpP7i'
    b'VQpeN0hA34faGIBueTax3odh/weviOe9D6vSCvxJucUmEI26cIaNtmtuS9cISIZNggDMwwopHxFab1ob6Q+W41Afv8A3or5sur4J'
    b'uruu7OmDkG6BcRHfIrpN2tzoSl3c7GgX6LL6XXn2AFxyABblDuyQGr0Vz+kCig1Okw1H7PnV9OJ6dnA0vZqw3XH0cIc/v3kECEHo'
    b'u0634EYb7RbfplFv88OLOY06kdQ7JD5ZH8QMr1mKo7dDNjwGGvejs0t5ZDx05ozcNnQeLsDdJ4cGlvvo7D3SBdbPPv2CPTidPbjS'
    b'ou++jb64iolI41l9PjcNKEZa7Pgy+tcV+2Zn3upYVdIAif5MX0+Aedrs4BLOVArAPW9mMQ6AdBSTgEG6N7ADKs/Ys0yTOnBsf4Da'
    b'ZbVUuNobsWeThNF1WCkf24MwdB2NB+pmTbzUNMsEFzGwbVBPSh09dLtdGzaR2/51YNFQV3NxZ67tAeWrCCenxcZD9vpSCAqEjVNR'
    b'eeugvUrdqQ9PXNAKuONDkE6UnFNhu8TUAzCjAfDRdyGo19SbXJSe0WJ7p7Nnh5rgbfTyWkToc3Z4Gj3Y19jpY/bi02hvN9o7XZGk'
    b'pPYCm1kPPGLASQUnJYuyxshFofMhC0whFhrHavTWEIdrmI65QJme9dZa8dZqKS7jMUcPSTs5WmokbQZ5TA3ML3rwMiamSqqoSRwT'
    b'SKR+x/X7xDFoXoJCedjwFUBqwuLSElx2A5+alhFWqQdIYfxyOnkSp07ZDVIMSlQF3wLhQZFhkL+ZFn9LOMZTOtCSHMOkVoADmr66'
    b'1NhwPPvbcSI6nISAVt8bhNTXOxa1TbRQoI39ACtfH0Zfn0evD2B/GyhIz0Y3jqPwgFhZ5BZ7u89tMJqcsb3jNEDg2Va4aHmsGrYi'
    b'q6BSaUhMfVAG9lLI6ND0DH7BuaXwRY40H5+PopBKRJbSOx0dsRIc2oxHHJrz+ELBM9pYK7UcIB9ympzchZqBl5U4s4eP2PiAHR9q'
    b's+NH0dfDWs4UFakqvBquT3U5mDavdAiWIV3EZ+kHbrXEhtHFUNIOanyr1fCk3vZ4IQN7e3L/DBVZ/DTHTChkLDtFSJHkPgl9aws5'
    b'aaeZYVOzva04RQyIhsTYVk4qhcfd3e0UU/NTU+caH8yODqIvh3C02zkIJRiljkiUYnb8VSmT+Kp8bo4XBX2qODcFEENyqPL4QqDi'
    b'ZI6KNTm6Y7lyzaamDq4Lcp/czIRNRcgiPziyLRkiUXMFRm66CihmWHBCwB6wN9MUcGK9nnJFplnkYA4y65DK8GLPtAxaogcSCcOA'
    b'YJsu5AJ5j9Sj5UGjyc4iUAgrBurQsqgvzmeHQzb6di4qgBLbXhLyl2saOGP273329HIuamdtHiIM2jldLE7LqCeqXVL5V83jNUuc'
    b'rCidxWXKoj/+/Ufa9OIEoiIqbgMyICe9ug1FG0889XUK0ovOL9mLx2w05M44enkIxgnzKw6FUMmG28IWAUS2TUDIe2+il2Ptp7Fk'
    b'fiYB5xxJgCW54qKZ3HcZ60F5joybralT4P+rK3ey7/POWLYh8SkpoYwzZKMrfKvwVkJ8Gs8of+FuNWur2qq2tor/ahoWkPD9LlaN'
    b'H/NCEjJ+l0dIkQdDkVbi4tKyFV9NyqvMtvjMJSoGPHSf/N2mXeqYpRTz48FsJDq3FPIjsNCTEXsLAXUHSoxTqPE09vTx7MkuOx7K'
    b'3hgbXcMcmebNDsDr/MDFfBPC4lVhsVwCi9mLEz4uJic5uwYl5nRyD3QVv+Z08aY2ffMG4cR3kejhphi1Mrk/HKTiwB4Je1mBdn3L'
    b'hOy2WfsdSOhXIB34e0c9wP/yafXP/O8d9cAliU+1+hI7pU1N7QVrf4solQjdWDJ8HXYluqWaVwfVK9HdZVV6a6ENrc61obUFNpTz'
    b'FFvKUwh10nj9hp6iwjuUep+cFxRarvuQJEonh0bSrCUOUGMHw+jFoQZFKxvfq7Xu/ukjRbfKWdL2Upq7VdBTXWe7HlTYMouQmZBg'
    b'Mgk81xt4zZppEdtVtq4qnDjzEAmfnNOaHV5HXx7Nnn4ejc95v3p6MWT3JxDntejiEurEYilXmmAVE1IOn054MtuWuCHX6QwwvSvm'
    b'mLKgTsJRfq4IRDzt1cBT9lwz5kFL8bG8FTEI3Y5rDIJWtPfP9GEbdQ7WytaSkhior22ap4OPveOpOBQ28RohHC3kgZ7/BxYOHONC'
    b'N1yu0OgIpaeDGb2qGULzxYw6R6yH6r4kvaPoF+Y0HwmIUVHjMx5W7isTFXcQGi5ejnhJ4y7pzqH+ZyJ2bMt4vjxKx1mIgtacQeEn'
    b'XP4Uad4U968+RcabzD9FWH0KhVLkReEUMJIXEAxx5coMyeJAZgVcVQc2Qf9iZ02S20DSI8mW2fOqbtGMWari5sXG+GA6eSIj9+zg'
    b'DMQmA3i2MZYrVMUm3Dhssg2MrCiYLQdqlSDrEBbX09OLN0CWFlMn62nQiBG2dsajdNrBG37TV5PoPvjyyT7vA7K/77Bv7rFn57IL'
    b'hFMn+9P/7INfhFyEPd9fqazHcxSSvmfztgAv5Vw/yHsB2fVJEwZcHM6Gk0ynRqB0LHtuDymLKcBEXlMCZpkLgaT7TFqruDJRCt/C'
    b'ArAN+p+NVa2EsVVRpIxnSJ1tmfKeKBtVcq8kgHlxL9jldVgQViqKUmqD+GYtreZ4wYKDQq+tDd6PdKGiLTjsdK0Ddu8RwJOZR9Jl'
    b'5wC66Yaio15ovqoOZjExAb0VjOYAvEMtQtut6qrOjys14WlksJCdY5lPoS9KgJNenPJWhf7JHGWGFC7sCXbxeBx7WLzfnr7eYffP'
    b'RTT20oqm2u1oMSmV8ukGJXZOc0pjdUtgy059PjlJVEfsh1TmOkQFZUL1Ke0gV3vG+GZxGdeYubEpuMLKBC/eo02M9YpLFIn142eP'
    b'tMwuwgkX2uPZxmf6TjJzsYDNsEDkNlBa6HQDOIQtfwx26jW+i067sobsBWUdGW/8Tb+/Bt8ai0zNS60stCSNnt52Ucfe0etPjrDQ'
    b'w7zhphY9fqRKOd7CxWZuurEqdnJcYWjznXkyv0+8EtdUTInVKmSl8NvJxYN4h0rRHXi5gCqcdvTdWXRyLANBcb+MY0Nh6G1IeYL4'
    b'arc4D+mQDCuJOen4gFNLo0NmY9IVzidl0bgSHGvuJpYdQ4U0lDvlIwVocWLJeSyncA8NBTk7fliJ9SSVxc8XJ+KrHvm8WMPLfzSN'
    b'xQ4CO19VzkH5I0VA8pMOXV7VSopT+Mm1o+PK239gJv6u6PgSwgomK/Dy/Gx2cBiNT6EW1X5DNsgfcS5+vR7FCUuMwQE7Lmi+r2JH'
    b'9fU8rwvLLv9VhCHiMNtQeTkQ+DYdnimoHxL43dt/oVsehUSBOuGKt53/YYSmVpTMjS9o/4DgGhf980vwcNFXI+3Hz77iN9S8VsNz'
    b'3GjU+eUw/4tJNFg6/pDsf1BLAwQUAAAACAAAACFcX4dftJkEAABWCgAADAAAAGluZmVyZW5jZS5qc6VWS2/bRhC++1eMdQhIm5Ff'
    b'PVlRgh6SHoqmRhL0IhgFLa4sxhQp7C4jqY4Aw1CLNHYBo4gStZBbB0iLtvBBSNRUB/cPifR/6OyDFCkbQYACjr2cncc3M9/MZmUJ'
    b'tjq8Hvjxq5O4N4TocBy9G0eHE3jw2QbEvQsp/OuP6IdJfNqD+KdJ9P4AotOL+HQcTY6jX8+j388hfvUdfsP0n0l0fBC9HkJ89Oby'
    b'5feX/WF09KYISysLRi30q9wNfDB2vWDH9kzYXwAohIwA49St8kJpAQWpGnlie6HNySNKiOEHDmEWCBFhyhLAIxyaAXOlehlWS1Ja'
    b'CygYpVKiBFANfMZBeEAl6aiSWG2XtI5bAxmj6BF/l9ehXC7DmgmU8JD60qiymiqvrADb84hN/fh0ANO3o/isHx0OovNx9PwFRO97'
    b'08nosn8GUf8Y4l++jc5+E5WreYHNN9ZlcU7/RU1RGe0xk8UXNq8XazQIfcdQ6VZ0+G0TbqkEKmvbcEed1rdhU502NL7ugviXreQu'
    b'4VuUNG1qi0+jgdpeUh5VnCZeY2zVmCI2/uuHd+8//PJBUVzQoEoYCyirSEsp+5x0dDhRuUUhMoHXadACn7TgLqUBNQoJbQYQn/Xi'
    b'twPBlOm7XvxsMB0dSM48/zs6eiYKUTCVO11x4bB0JZGa63kKvgXUbn2VY0M+k+tSzgD+lFK7U3SZ/GtkfD19OvOckGERySD8FkV8'
    b'LZzR60rW659MR0M9OdPRj2IuLvu9+OcXl/0/57LtpohmQVnQIKrzUL6tGC8R+KHnwY0bsHg/bOwQiuDvub7Lta5pfgBRBguWfXiG'
    b'Y4k/gH2AaHAiSCtIPHltiBgmAo5fjuP+BXwcYPKE0M484rJG/CFY0/EBBo1O5op1LS+6WXbMYjfspqFCW/DYFOH3MxOdL146zlJc'
    b'ym0HGnpiO8guizOrPM7thkUhNLPslGTIaCk/rt8MOUNPQr9YDTwNEU8W7EmAKfgKCnGO7yjdBnFc22eVvW0zG1jeyaWVRs8txtm9'
    b'pYOn5lpdSYuUOGGVGAbqtRMoDJahDUsJWFLD6Jb62nHtxFPXvDqJWAEHV/b/HkalJ0pJHNS8fsCzqozbvmNTx/0mNSCOqjGm5cq0'
    b'sivUaMNN1a8Gsf2Ki0t0RX2zqu0RIdD+xWvCqgElszWh9t2e6zuSz4WG1yzM+CwM1IZGIFlcSQPkSyS00AFpyxdKH2+Bcu3ZHUKT'
    b'PaMvl5dnIZKspR46yFpVpHbKv0Q1CDn2G3WlVrFF3N061yzUH/OjMjPmAbc9tE2sUtKEDQtaKW3CBhKnhcTRD5RgjQonaINDYZYy'
    b'rjUPs11RVViGNVnXa2qBz5vCsqnsGnbbWLWUzMx472bOaS9UCZKLrv4rezv3wK4hGfDXshKSdtO4qVNaRV4k/Afi4X9S9uf8KNTY'
    b'Y8J4vlAcBzNTqNy8ijsrxxbTglVBypw/zYirq29fhregZrveJqinwFCQbieYcNESVg88x+ymkzt72u/hyOjJKeUuttRMqzUoTqWF'
    b'rmnwTpMENWhhy3B7yzHAypGa6xOngG1S9o/qLsNeKS2s239QSwMEFAAAAAgAAAAhXOPT8fwEDAAADCoAAAgAAABsaW5lLmNzc61a'
    b'W4+rRhJ+j5T/QI51pHHWODQ3Y6yNVtqfEc1DA82YHAxewHMJmv++VX2BpsGX2exDTsYNXVVd16+qWZ2bOrukXVFXdllUrP/5J8uy'
    b'7bKyWfbC4pUbep7vHfjKmZ5ZE6+chBCSiaWi+hGvWJ4HeS4W2jrv4hUNkyCNxMpLXWfxKsxYyAKxklBYyPPEj7IDskvrsm7iV9o8'
    b'KZrrw5lmWVG92EnddfUpJu75/eefPn/+aYsUmyLrs6I9l/Qjxh8H/Mfu2AlWOmYDvcupauNTUZ3o+5OzcbdhkDdrSy64TnB+32wj'
    b'XDu80HPsHJK6yeBs5PxutXVZZNYgDaphLZ/bDc2KS8ulOdSvrMnL+i0+FlnGKilb29EX1gMj+63IuiOSpumPl6a+VFmM22kJ8sP/'
    b'WdU9sbIszi2zaGeF7nfLd75vVsQHlQcW/ulQEriuWHZ2oHbfisj39WFBX5J7fenOl+4ae7QvbUb2xAsy9gIsHULdCHjswbCpFbnf'
    b'B/3Hrg9HVbrOS/Z+wH/srGgYd5pYKFspqGRg/mta1FVkHxnNNlvuVRUrx5/Hou3q5oMv9BPGtCxe4LRg5jZOQX7WHP68tF2Rf4DF'
    b'4WfVxe2ZpsxOWPfGWMVNi6aa8e2H03kgqgveYDnw0sqIBevobuZrXn+izUtRgW6XDbFAps9BQLst/mJxWtLTGVwQPNDdkte3jQd/'
    b'rg/8hTdWvBy7ONw5B9wIsvLfZOu6h5J1cGIbT4iS21snCNhpkZ2nsSM7sN+EeOAs0PIFLVRTSs9Ia9B9Utbpj4M4swrHQBKNA8ex'
    b'CNj7N7L1pLVPdVVv/l1X4AG03eAvbhXltqvEpy4jpgwTEcBS3aUdJCgqro1rToBmjkAgZVRuTsUtddM02x00hbimQlxnwtYqehE7'
    b'qDlpAfxzmgIC57seWqtdGuWU6J72R0Y7auMBQKh/fuuaC/v2bE346ARCjxGWAJd3uz3SDPKKYznWHs6yCgPm58l+P6detO2FKdr3'
    b'GPaGu0IaXv9NksYZ8pyGu9kZIjxDnu/d0I8iyfBE0yNWm6mTCb0TB3QrFU8vXX0Y4i0vyjKu6ood2q6pfzDu73/W8IwLoK+CF4tF'
    b'yZBWVQ0ig2NbHXvveuG9Pnivh95rtbRq7ZY1RS64rJjH9nkgScaYiwlJFAchqMedrgBXEtVDPLRwv9IrJEHWdw0Qz+vmFPO/sEY9'
    b'hRD/NtkGGPt8teDZdHjV2nr71kovSZFCPvurYM3T1t1AHdtsvQ2Z2C0u2idpqCNtwXbOt+fNZIGYC+6357V1W0AbwxpSFLj+wC1t'
    b'2Ft/RVq3/TRdf2BuGbsNVoHQhTtySulr0X3wetCwtqj6GtNE9xFvSaSrSy5bWxK2C7E3FYBT2lxX23UtCXEGIYYwh1QE5byFYnMe'
    b'HjrKRzIKMdA04Ny+tYsezAxLFAGoHGhVnLj3xsNbFqTc1hI13SqqvKggKw6WorrO3Cum8QfT6K+7Jjt4aoEQrcVgF1Q5hBmSUdcU'
    b'p/HoV03gSUb89QnxjJUFAClrG/jDYaDIHG/oK6dliwr7daTEH/KcxOIzvbQs+6U4neumoxVK+q8f7CNv6IkBi4Fl73wfLXpY8kvf'
    b'B5fckBAg0NoCLZTsabtbf7rR3Y27HcYO0TdG68/AvbcxiDhH5Dts3K8/98G9jTvfx42ON92IqVTzzMWdgdhJpjtnWhNO13d1r/l3'
    b'nect62I7chc2oFMBdJ3IsCXBZ6D/9sNP3dTtXcinigGHbUPNxzqD6lZVWrUNDyDR1gIMUt3liyiDYyl4DkbQIbZRV7EFWt9CHEFg'
    b'4jvv8HYEbhwNMahwbw09z2WEB91TDKiqs6F6ltk6jmkOsvUK/n77puomQVVolRmaODfwB+GVDrH4geb8KUbGsr5UmMMREIWDqjUd'
    b'r3ZB5O/TBaTE+WLhnrLZppemAcElMlnRAFrJ/efCGwbQ2EVsl1PFSO4eFufoY0eyfZ5HqSovoK+mLu87G+910Bgx/jNDmgShJnZI'
    b'FuJ5dbYzY9lXsCt61QMupJO3WlZC/yVQTOgoFLN1H8Pg01abr0G4HtmJxRltfkw8RzSHC8b2Uj8JmGlsOAuGhnQTL9S0hXpC7YFJ'
    b'WxDiDLgNVLBwrDiv00trvxZtkZSsh2qDOoxdzdEcaLnTg3xiyzTkDUoqqqxIKfSR7XROoPpFYQMGkFHYRAWQyjHjCXw0LEcPOFmA'
    b'AGRLMPpmfxE4UwJ/iIHB8yCaFhjKM63kAgms6hcsIb09S1mYk6/YRdkBI4KYhoqU1OIQCG2NFtRsmpbtaBwgPuKYBDRNwZLZ5Diu'
    b'7/m+CHZz09+2v0GQjxkAetDmYyICTVgCGUNqFPSbAvaZJhXxyl2y4pwT4lma0zxfOp+2b1p7ZLKYNEPu1DBkfkYBj7DHSbvnRVXn'
    b'eRrQUJ3Td92A7I1zilceIr1w1jxnTpounXWgAOibdc9ydiLmRNjcXXEb0Ig4hhQv8vbQgU0Sk5MQj+TGMdzI2/lUuWbGcnopFVYd'
    b'B02/o9Zn0ya+2huRfD0xw1oB8NKuLidoG9O4o8mlpA3+Vr0InBnY98OkRMx+MKVs/G3w+rbZIeqCvO349xL3fGSzC9hJVXLUJNQ6'
    b'Lcrtrj7z+qSsHpE9ocqRxZxQ2Ab+TusTQ1xdlGOrBIJzDeGqldyYHSzSOtO2ndPC1TktHBBPiVnnccb2/7SHpD74pAQXg1dK1MiH'
    b'DtPsF8x9aKDSsv889zhUsHkxiRvccx3QFRXUunQyYntkhk1wgM0l02FEAu0VSsqBBBZYLLhSd3uO7Twj8zsDRMYscw8hj8Ja7YmW'
    b'Zc+lFMLF5DebTGfD9+ex4ZfAjs4e8kP1YvoOBzDmcBXdfkO2IQSYiwFmVrJgTn1MdC8NAxyETnG7pj9iYEEVWtT0OLT5C5zknCMF'
    b'uyztuBkwV5ipHvkL3NSWW7F+hdsZkBT4F2wWVrrGYnxvxoQ7wVAMLogoHgkPiAoL/lMujzAcfH7wcZ4E79zp3GkVR7DvyWsCTcTf'
    b's+L1ehMxBOdCG4Gdw06r5QO5fyDJR25Thkwv3iImMRGw3BTpkVaQt1oZw4/HnyKVTMkksqS5Du9+/tfGY/lK4+FsfqozyMVFldf9'
    b'/IJqqm00HaTD6/ME4SnjwUfa1ogKVPCHjgGVP80tXM1T1LaY9QacQLO2N314cDxM267R0c/u8lxxl+fkeGco7/KS9VcvNsc2Vhn7'
    b'kShs2JnR7snfTKrVeqLbYEaZB884wMFjfuUaUScT50WjpiL9JC6cCUnRiRnhcOeiy2A3+oO4/HK/cvllxJwOhkdOXQM7rt+MgILl'
    b'5Ml1nHEiw8dh0oUC6UHmfUm82gVZxPLpNQZUyls3JxM9V91RaPmpzrK1NYqrGCTJXnU9/AF/RSXC4S2P+mEQTcXYRvPJuWt5UorJ'
    b'tbCKFAQ8RIT2p/bSF1w2NF2W3xlPQ20xYh6NqOjqlwJSWPwThOs+DIsP0R8aozz++UX6CC4esgsW4iHSMMbFrPSBa31Uh3tFHfxz'
    b'kPXnyGIShdoYDlAD68AhXT6KC/b7oQ8R+1Sb8dB+lu6zXaRx1eqcWjD6uGvZ9wt9HKcryx6APwut8kDYy/2g6LSs20vDuJhlcSq6'
    b'R6qw2YSo+MZnGOCSvE4PG3myz3Eaf2JZQZ/GdBFhulj3wxc09z6a0b6YITvsWbc7P5cGlx+a6INQYKluhs3PLPicFFVmOZMZwfgC'
    b'kT7J/9EGwP04qp4+uD0QH3ZxnpY7Snet+GDhW1IaGBuVJnc/ojdi6GhSfx4Cpl/AveK3zbOWbwAcUFTTqXOPjeushfvURhWTZ4J3'
    b'AxHojnfw+nwhlCYZuvYr2735BMsyWuFZXzls9gfTybZAf9XVZPzNl8eHYpOb10VDPtW9cI7hee7Vn+ooWoFh420pngZHZ4eRUuxk'
    b'2Oq16mZ58ozypHgJwDhEjz+UfuFYamY9YLibTFyzBoI2hUeR5bgxUMAXAFeipWVXj0pj7G2kQd12eLjJ5DqY5wUj+QsZ5GdN2iNn'
    b'FGDp8xD51p6/NeaGc8Ny1rRgg+ySsgzszgum+LnuZ59j/Tr/huxXlafGq3BEaeOdtf6Nw/TJlZv8yQX77aviMIxwPILp2Ljw/S9Q'
    b'SwMEFAAAAAgAAAAhXD6j0rX6AwAAbgkAAAwAAABwYWlyLW1hcC5jc3N9VduOgzYQfd+vQIoiJe064roQo0qV+hlVHwweiLuAkW2S'
    b'bFH+vWMuCSFpH0KwGY/ncs6ZQ8uEIg2Yi1TfTk9IBYUhovmmmyw7sqJICVGiPE17cQwx7uWykopugBchri6CmxP1XHebCi0rZoRs'
    b'6PgGt4/DcMMJGBdNqZ2eC91W7IeWSvDUPoiBurW2BN12daNp4G2dIMGft01rpkrRUNdxnWN7TQ1cDWGVKBuaQ2NApYVsDNHiH6Be'
    b'gAbD8gI2ZPoVuWkFBq2IblmO99OD60VQv0SFnxtaCKUNyU+i4k4/pnhmaveoyf727ljF3p+6l20/X5cBmrRSi6FCCmypzpCexmhz'
    b'VuU7L2mvzq/O6GE4pORF738Jova6T2vRkMnad13MtmbXeSOwJqk8gyoqeaEnwTk0acby71LJruFUYdCsIqX9x9LtoKpEq8Fhxonc'
    b'rf19brwI3RwD99Mo1mB2Cg2dKNnu00wqjnU0sqUehojdFdzZeJl/DNgyP30uFzmyDA07A6loNBjqLrEyxW3fZwfAS3D6QlQVbWQD'
    b'qTZKfgOZDh2CKB3iGn1L21Lz4xx8/bk0tBtTowa0jE5HC7phYeIDn76LmpWwMggjnhT+3GlhnH66iB7iebsWWs8nCGf6xJRCSAeH'
    b'yAnTu3kQLvOa3ur2xLTQD6/ec5b+Ibg9m76kgvVBSFOuZEvwai4vO0sPRL+zScIvj+f7ty6W2f6fj8DPYp7cUSs7k8saPsdVqyTv'
    b'cvOux0NvCqlqOrxZSu+IhZV9zAhaoieAMP+KZmhZXHaafs0kRg4Ihv9NV4MSOTUs6yqm7FqvYnP6Bc43bub5vpvOQlNUcE0HySAC'
    b'pUbPwvF3p40oflB1cNmYebtkLY0xhpZxS3Ibj+N5c1APoalEAzP3LDTXIQmnHztqaTnZ2dfnbLEyS47mnbKU+8PKCFpep94M8meV'
    b'Yfl9vnBAxr0QVquoFx2ibfpWwub7JwmPjmEYH5/oMLkaPSXh2tND1lau/DjKY3dVhoPQA1vgLo6bLMgKPjPp1Qzr9oKU57I8yrVQ'
    b'qWW1rHbMcdzxOqRjyz03NrKNTabGUtGcEGVm2WX/pcv+83hx3RQj05hUK8UAniUMPc9jfj7PSu7yHCC9oKLAMI0Aw7wo1q4C/dOi'
    b'Hhdgi/GbUR389cw8erIav9orZN5pchZaZNWKDV7hZ2G46hWLGQCfYhtiWqPNQt7ZxH6ccR4kt4/fa8DxsbMDZ4J1ggNo3z9PxP65'
    b'fLcVSxdfLaMs1cIF1aKXE2LiUPjgUHg3ekjRoqPHZ6Z6d2scTv1ifnrxgpfj6PX/Y/Sij/3tXgFsTQFKEwV4OXBSy2ma2+VcDyuy'
    b'/WJWDYi8ffwLUEsDBBQAAAAIAAAAIVzxKuvdJgUAACQOAAALAAAAcGFpci1tYXAuanOdV81u20YQvucpFosWIGuKku26cW0oRhI4'
    b'vSRGEPdiCAK8JlfkwhSX4K4kC4aAXgqkKXLpOUV7CNCil/ZQtD73cWr7HTqzXIoUJctGfTCpnW9+OPPN7K7juKT7hFw+IoSOFCdK'
    b'5yLQdB9+BzJVmqhxdHRMuoTGWmd77fZkMvEn277Mo/ZWp9NpgxzQAB+M0kALmZKcpyHPnVgq7ZEsl+Eo0Mojiic80Dycr71kZzzx'
    b'iEyPjcQ1QZRuo5xlMbgNZTAa8lT7Qc6Z5ocJx18ODcWYuvtGwUD9IGFKHbEhx1gzJvJWyvVE5ue0jlJ6mnBfcf06lxnP9dShrZZB'
    b'53KiaBWvn/A00rF1UcQUcxaKNFIPC6tEr4isFNnQBjInTuEiwZwQOSA9evvt+5t3H2/fXZHr3369fn8FwdGb7z/e/PyBXP/19vqn'
    b'7wi83v7w1qz/+Of171c3v3xTYvtlNsvYtdAJXxO4ylhaRk4KtK/5hX4uUw0A0DShlYD5x7Esg3I7RsGqz2opO+Phw7IFwBWJglVa'
    b'r0AQs1zfafDo2DFshYQgK8vaoQ6W/KkGbp+NNHfoWPDJM3mBqeuQDtkEIpt/63SynCuej/lTlQFb3zDgOuqnMuXr1FguWCsWYchT'
    b'hOt8VMHNNwnolouv5Ql8lsBWdATZIP6OS9pNMpLPTJB1ZSVCjpqx0KiLjwOy9bhD9sjj7QVkxnSMzE35hLximWNjmHctg8cYcumI'
    b'sOJOjZm9cz71SCJSrvpIUGOvQpJC5IPGIQtiB8UYET6Lwr4USvtaRlGCycTq8mEWMyWw7cA46XYhA6E7J+GsxqZ5mBBMCul3oF09'
    b'IjyTgCbXEz5AkqDIGKXowWSIPJMy4SxF9R7K+3NvheoFEh3VD8jmzg5kcffzHXCioa4n1uSJA6Zcj0yxYLZ2jmjYKT7/fp4irmo7'
    b'k6xF+oQQ+ukr8snlxQz+FYHMyHN4t2Fub2Kxv/iyU5N7dfEuine3UDwFyQ5QHd9O13k1BUPPRZ3CiFcWi9rhbDACCuaLJTFkES/W'
    b'0FnBRTvwhK5wQwG21/sfQ4klOB4M4MV2WUsFDDgWtWCLkue8ylrRdXYQobG5JOd6lKfGQX00zduqJKtlk1sSVmE4uOgL2K56Tc4B'
    b'n6D+S6swy/pubZzZiEx47tKkN+w0gx4TDcr9lW2HWUQUzg2PDFiieL/eddaYZnr0wH0J/wr8wsAtSi1HOpBDrHa9exarbjHNwpfL'
    b'tdobiFCm4jDJZ6dLERT7sZbZQnO1Nzsb9FO63/jKUN49+x0qsCjF/nnfNofFG6XrjCHH0qieMmO5sSVOoP+BJG++2n6RwNNmwJxr'
    b'VM/mQGcmC4OU9uvfA+4bxipWikTD+SlHNs7nlZ1WpiKYIrslbNB///hAl9JqqQcJsymxX+zu15lZgFfO29UtIuZnxdqkk2JtJqGh'
    b'tawdLQze19PM7PJWuihcPgfYcBq4Onlqk7jBHotd3pRxQ0daeuQYBGlkG96kuDysuo25bpKpuusKf69fY4MuHoOtb3eDkn/+JtXR'
    b'j24UHnsoVwfIpj3DpQJYnfsWgOMasJl4PKh1i/fortiaOqt4uhD2Ip6F4eEYwLjj8xSoTIcS7hawwnPqOW73yfywYfUfZgA6Ycwb'
    b'BpYLdZeJARBU/U/3Z8moGfnDHQeJCM4L7fKus+S41pXGTHmUts9lr/VLjVUsz+QeWisvIXAJ83OeJSzgz2ORhHA5c4yWAWCzV1x+'
    b'Da0GR8PuZXGDm+0/mrl4TvwPUEsDBBQAAAAIAAAAIVzrmJRyfAsAAK8sAAAQAAAAcHJlc2VudGF0aW9uLmNzc61a2Y7bOhJ9v8D9'
    b'B81tBGgDlqPF8iIDwQDzGRd5oCXa5kTbUFS7M0b+fYqLJG52O8kAWbyQxWLVqVOL/HIaqqovKMZNyNrzucLBrSR9V6HvOWkq0uDw'
    b'VOH3A6rIuQkJw3WfF7hhmB7+PfSMnL6HRQtvGzZ+fEZdvuneD9cLrA77DhU4b9orRd2hJk14weR8YXkade8//vzjxTk+z4/41FJQ'
    b'Y5T711+HKynZJY9TEKv2xwm8PqLi25m2Q1PmXFNEwzNFJYFNr8VAKfz/r7Zq6VJ/swgqfGIBa7vPWfcexCv4d/kru8XO4Cd3U678'
    b'rx8+b/+l04Xux5axtv6NyysBv3H/31HBkDDpoEEhpLjDiAHm1CuA2T9rXBL0WqP3UEJpuwb8LW6rHjBKmgbTW9fCa9I2OcUVYuQN'
    b'/3CxOS9Cx76tBoYP4It8D+cLtfLocALQhj35L87jGD7WEJ/woOhQWZLmnAN6gy1EgAgBwsIOnTGdI0+E3J348kQiD7l4zY9D9Eya'
    b'PAqigJ9WcJPlL2VaFhjrqqUq+KaTjwPYswluXF9poXTjUf/Y0hLTHG4WwP1JGbyk6/UmO+qR+BLH8THZq7Uhd+nQ5+tZneMGo9P6'
    b'ILhljGZducxWDjjEUC1OdiCN4XcWCmOMZhAy3hAlCP5vhhpTUuQMHYcKsAXvexD7d4kYCnvQHYdtTdjX2ehN2+B/kLprKQMBsHZF'
    b'z2kIagQzTJbzZyeKamApqRIo9xpvNwCqZYGq4jWOok9BGBQVqrvXhH+8XiVv1+UWrLhYLPzC5R2VSeTWFG66zFbrt8syA5iZG69g'
    b'YfD4t+A2W09u4zZcxrDtukxivs2zidTnUftkOxMrf22cou6pqRYZ378RfIVvEMd1cBsBLvVYczVAd87WCwAlj1QXv7q4S+zeJgG4'
    b'LtPVFgRxVC4mmBt61C24FLzdz0rA1X/4Fuhovxede8sMPAppW4F0eXooKSjnpuPxt1YR7d3T4woXbOn5xqfKblYlPFZt8Y0rpAs+'
    b'tS3jcBn13XAihb88P5oEZAKtgLwa9qAJEUfKe3AG22qXlzbfCQBl3Hfc5AH/1/BT4kEdiFkmAqxJZoPVPHylXgjgfCnJW34itGdh'
    b'cSFVafGgDpgjAlMCcUjKi/h9YUnIq4uc/2MeqZ0RdPp9TeR0mELFUaOmwGGJGSKVYZy98rC6ZCQss+WhtbYvWWMGnKOEAHs1GETR'
    b'9hoqhOiLXwADp6HnCjLCeN1lAuvBcnSE5ayUXNYOrGhr/HWCg8JMau1XuvGbAiEaN1xrgFPvPb6Tx94Ur/PCjsMFjgkSI8701UzY'
    b'nl2C28j0dozI1QWuKg/9qchPeeRzY1thYQH85Y0I+9QIbvpuMNYYopqapIbkEorjp0ASFUlkGw54o4IquL0CGU5eNcNlr0AByBdU'
    b'p7CSioDgxC/UtwnCFl2gzkZBarNxBRFX4l4kxTxHJ0EEmi8TdwOUVd3sAaXaWujGLZtsnGDluogaPAxbehy3yKyyl6ywj6xN9mUA'
    b'l93ADGLbf0Rs4nrf62Nb3VwcrFc8lfCMuFANgf9LM7YpVH6SBoBQQKfbmZIyBDIBgoH+BGqSoW56nsChOnyNlvEJikz1Lt4n3EjJ'
    b'p4XAj50SSAMX7DVWZ3RgF/AiLZeOBu7HbTnAx0egh94oLAC+xQX8D+u9KJPmd1wG/ipQz4K5SO0ZFLKFUN2OOl0p4HIFIL4siH74'
    b'LjTxpwj4KNhZSO5Bvwqinm/gpYXpv41AjqgEYgds0oxfnJTwE1nAZBSpisy5Le1HxddC8b3JVdbaoEJHXN1EUikJlRrl4CJf2fJA'
    b'jEzrywcr5Kufy/svom6FG/kxLNud1/XSAPNCS15bASDORy6ApOyQV/FdcEm1dCKZKJn6Cy1D6eWGSa9KHJhutL+qaEGF1SYBKOxE'
    b'TSh9KJOI2ROsksQrLxCAsegsETfbc4Q5HKBtFe5der9SfKVdKLlzoaCvUVXpK20IEgT/N9x64CsVfr5vb76iK83GWwTG5XY8jSRO'
    b'9EzCAll29Ho2yOyD8RvcAgqdO9Xf+N6sPCDcpo1/tx1uvk6xyZF48MMRwAftfZSdpplQENuA9og2CVCIlhKhSxTvwAN5/Dn1dgF+'
    b'gSdSsRHahsRkEqLiG6LylOOm/Fimxd+mWLML4Nu7S8vape9DwZZO5bMXZaasvyPZ87ybK2JRiSaJqDkcUhXyOZPaZw6ktEoMEyNi'
    b'EcX9UDGjLIoeeBkNcA14YY0YDp6qV5ffA83oUWREibS6hPTjnL3ldkijT1PalrznTdkdIjQ84tJij0yIEBVEJOoLzR9xahjoRaKz'
    b'Rt3NLpm1ZKwBTuWCyZip2yi+KDCJKgUo0KZes12pAKaM167cvWYPmFr5u+LFMPRUINKiy7n620ZzQcXHFt6zpiQaiRg+aB025NTU'
    b'uDzsGdvb2zgMNgpsu+jTNriJk2vQYVx+kDCFWXeuYMoB00C7rA8FhArB2tZaZYBx4V5Z1BFpBIfwfjrP3hIRK84IYyNqVN4gZJE5'
    b'kBG3H3hBYbVkro3EqsBAku1tUYOT5tTedH0CB0EUsDM5NZNrTC/FjlMvqIHWp7fVNBYxiooJbDyJ6cSV2HkSNlxID/XQdwlmQ5/E'
    b'lg3lWKvVxLye27gCITMVVdsPFJsoqkhNmFkLRlbBkWYHK/17RsfAu3J27GOq4AOq4pkcjtF6DElWZpKuEWkeC4p3kaijdqakFX//'
    b'48HA+88/gsAzeTTAnJmD39TwsWcoPsNVl83v0KC3AD2KWGuPPkq8i3KDW0zmmVjELvOmL1b/GQiGpC0p2angdGXczlHvR3SyV53X'
    b'46o8sapy6zTl9Xn0JRoAExao6a8uS3iWQLNmAnudmcc9LOmsk58oqfTO0DroqY7FsY1VdYvnAOVHwmCrZdTnuju532jwxApIfJS5'
    b'81T9gHG4YmXX3VROJLudyfZqsqIGK4JKbKWfH5RqCP+wiZZetWLUN650OwF9CxApt35+Qf3rVB04D1UWy/s7ZJZ1tzzt1SdV+PhA'
    b'/cGPe4ZbYwmT7Oys5C+w1qI434tReOYkfK6/HseSCuHPB21Hnqseb3woOPOF+qB3O18VPYbdPB67u0/rGu/svZf1pO+8YqV33OZV'
    b'3nOhk5ntp/8/EpwjxvQ5Z66tSPoBasrgdX4Suc88WVVr/oObO3tRT1Rc/h8tYQ0Fpu7/Ih846A8VxWR591Ca90HNXsyls0wwlHf7'
    b'aHtn60aOtCd1rBIqS+6r0g81YP67R2g6XZE3gQ9uo1BiTLylDD5hlPMfNSIxqyClYKa5saX8twZI5IAKPukL1GHbmU4VoIAr6PZn'
    b'I+F3BGsD3mdnL86ZglFk5tYI2nyAaz0l85eLenlolumGsEusuTpx06eR6mw+fPwAxmm+hcPvMNgdW48W/Vk3auwgaSDLNHLQwDbV'
    b'3I/rmQ9Ac+dSxrz2GUyoYiu1x8Pye/GIMlF1/DNH8hGxMZ37HMZO2En7rBPHEGZ2s0eW91d+USRiPezcjAhwfLOJTN/oxO16LHIV'
    b'vbb0m/gV21NGHvsznvSXiWcoZezis8NcTM+mEdr4WwIxZtFrUlmOWlMH01l68C01A7ZAnhz92rOq+ec1phPvC7zNw9fD3SczeuHs'
    b'rbIFyhwPTwrOhyTmIeZj/oPq/fQZsFfeF63iP6Ke9GLE5fy0Svg3PGJ2hb52srH8/aMHkLN41UhOU2SrW/DtGQdZzqQhuOscbo90'
    b'urNlCi104rtyxiHkHBeJ1dYbv7bS1kXiPPMXWs45U4x8WXEhgqKtQbs2ul8/iO+73e1TNODS1/PNlNspacna8wuRj54jr+LEGs5k'
    b'fO7j02/8rYReGVnzN9+PKgztlVc3nz7a1PAnunzLa7pQu9LY3SV/kWH9nNGKDBu3q2KgbzhEFCPr5wbrZHwAvFXl2bNtKP/JqRrj'
    b'w5//AVBLAwQUAAAACAAAACFcyxChlBEMAACnIAAADwAAAHByZXNlbnRhdGlvbi5qc51Z/2/bxhX/vcD+hzMLGGRNMTaCrY1U2kiL'
    b'BCu2rEVSYNgM/3AmT9LNFKmRR9uqJSAYnCFIUiArki4t7CJds60b9kPWZIUH9K/ZjxH9P/S9uyN5lGQ72A9xpLt3797393kn23aI'
    b'v04O3iDEyjNGMpHyQFgd+B4kcSZImAQ+/MsHLBZe+eFaxPA/l2znQiRxTdBj5d57ow9C2+rmUZQFKWNxSyS9XsQsx0XGIk2i7Oxj'
    b'QBFywUEAy0FReJfYS+ouMh6TpZKDQ1Im8jSuxaW5SAZU8MCHv0H/Bgs5tS17wOPWHg9Fv31ldXW47xAah0Su9hnv9UX7p8ZyknKQ'
    b'hOL97QhWsoAOmaMk0Ubh2TCio+ugXfMevdEaJCFr18rrwxETpEujaJsGOz58yJhLsqDPwjxiYbnA45Dt+6suGaZslyd59hHtMd+y'
    b'wG55moJg/uaWSwY03YEzm1u1UDHc6WcsYoFIUn+9Mu7vc5aObul1uyQwtBnCBWntDJCYCqb9YVsh3wXpFZHHQ9/qctGS36yOWuzz'
    b'MGSxL9Kc6ZWMiasCIglcxmwLPMUs1+qlST4EVotIaMppK6LbLALC0y8eTf/xkkzvf1scHU6/PiLTFy9fnTw3HYC2OVNiFSgQaTHb'
    b'FxdTCS4idiZZNqSxuhnv9MRoyHzkqz6VXDpqE9bfh9BEJ1n/++NDq6Mom8ufaepzLFAcvyyeHhJlCLhdsjmHfnr/WXH8oKaXKi08'
    b'wHfRFcMk4oJptaQ76HDI4tBGwZRBpPGcTplpHu0KltqS2PBDn2bXqyj3bcdffy8Bb9PYruxZZ4G2KWZwtbvHtne4uL6Qpk4yTyYZ'
    b'y+BmuLqbxwEmJ6Hw3y77iMYMqhiWMKLrATkj+K0395J0B1waMLJOPNQGQjlm7TgR9qaK4y2drBPzppSBMW9AzmXVTSoDvW6SXqNB'
    b'32aRv84iL2WDZJcZZg+poK0s4iFrJQMuLMfpNHK3cQ0KdIuJzEahyouUpaFE+pm/jhuzGe1gOYhHuH01TenI66bJwJ6nvBpFQCyV'
    b'K7mCVr4to8j1PA8rSAY+tA/Ukvzeln+9Lo8wALR7nYlmk+1x8Iy6jIelyMCeQjOxhiwF+4BwAZMlw2rr7cpRmyCBbU3/+e300xNy'
    b'+uBh8fQxOT1+OP3boeX2cOtNLKVRqxsle2A71yCfvjgkxeG/p/f+qkm9LEhS1sqYNCZQb3Wa0qRQpQOhJalELW3B42EuMl+xUl8s'
    b'p7NY4OLzP02/v0uKJ3eLk6/L60FVBjehj9Ga6BMUCn2ftnT1g9WhjBVkA/EyE5/9y0Bi1IsVixRf3Zk+BRWVRC6LDL0mDf1oTKNR'
    b'xrN5BbF/KmsiZQv6CgR6AAXASyDtHYNyVs+nR6ef3UVLv/rudvE9lOL/Hr76z8NSY5mWre2EpmHlnOL+0emfnxB1EkrS4+L4pLKQ'
    b'DKLSFnpxmCZhDm7ZTpO9DLqKoV+tYekklLd0EW11oVnyuEdCJiiPsk3c3TKdhoorFbVaRoLg+nyCSL6lgaBIbMoE5jqHgblreA/3'
    b'4CMcuYW70jlzEaPjoBZXRwEwcLmjeG0uiGmr+OaH4stH0P1uF3efFF/chnB7Vjz/Fjvk46NXLw5x6dXzo+LwqbW1ybcatzcjI+Lx'
    b'+QlY/OFf0rvHP4C3Xr34Ad1XfP6y9FsUtzKBx0snn975tLj37PTeCWmkrkGf5ALitY4KFQ6QLUCGF0BDn359bByAthtmVVDAQp9n'
    b'4JMRIDQaLlg3l6BVBFGS5SkzVyOuCm4VTiHr0jwS7VJ1vTFZUIZ5DCBAljUXi2RWFWONwXBNnVZ47QYVffDqvr3qqo88tuUOqp95'
    b'EYt7ot9am6m+/WQPwMQegZpvI92mPLKlC7FLACs29r1uRKENDWUfxmbQY5pW84UDjY50wLv2El7jQae2MUAOIGybwGC2Q7mWVfYo'
    b'b5hnyMjpTCYNyWV/8E2R5QqUK2KtKMVX1hz4egm+GxbQJuvaCqEYlW7J9yULh8xtqQ11VCIncDfdRsisbO/7qwohza03bK8ZmJBV'
    b'Qu5yHTpYENEs+yXEl0dDGEOUUfBEWGICM0wACN/EKcFudmpoAgbq3E7CEc437yW5TP73IxwubgKN3bBoN0mEicJnGgOULDrAeqTo'
    b'oIS8Bk8129SxiZJ5atFVfEA8wK+DltwRydCt7gc4lkRQN3oakemFn8vT63tgYQgqHscsVUtkg7zeWdImq1pKnYf2PLfWZQdCpxJ8'
    b'zVVSzwMzmFl/m0Ax36VRXiGmpvEzMYJ4+gSofEm17ntXrlwBeS0LZLkFeRD39Pk59uDiWxKXVj6emdcaLsRxsIGIbchhtj+MeMCF'
    b'j9vjcTn/mQdZrMK2Gl5LvDsel6c7pWJGjKqJGuar3mVoLZC4mo+2rhpNFk0BkERZBjHtauXLS5rVSfdjOeQuwOJkeZksnYPyG9tn'
    b'wHzzOhiy0eR+KQw4yC6Nhc4qp8K/f1V8/4ycPoYJ6QgdaIiJZNfX1nBkLP5yZ/rNA9yH1nNYfPdSH9frzuyGVVUmbbZmadLCOWR+'
    b't9wrQ7oeFBaMx/UI32lG6my6V6OJ1yhCG4b71aixoEqRKivWGg5Fdr45M1U6L+nIGY+X5ORRv6pU7yoaW36I+GvBEHIxHFN8dtjI'
    b'18PCyoIRZR6hbkiIumHVS23oTyu2KdBGBcRKovHYsmr1zJcUcCbIYAwqumajwh/ItqHFg/Yxg6hlSJv34oLJG0oNTUX2ay769sxZ'
    b'p8JdG+TCIW2RMQHHeLgkZZS9vTSjgUNL9UF2U6768jYp+yBpvi+BTcp11TwNi6z7qyC1sQBsLnad8r7Gz4AGg2TAWmoAgJgAhmvY'
    b'CWoEJj1Vt9R3vXfeeXvWTdjP/eaQXEndtY1uv77mzKA4CeLM2/Axjg6h1kDh1TYB5GTLZSHYYCgAVuhP775TflpZmQsdlNevBTcE'
    b'kluq3TjbgG93yr3y3qrBeW//TOFGmHNBCL3/lmTw1trq6qpzSf4tGZQJrgnNS/XSuz7wNG+tbKy7rerJv3EaXz9OAMCuzvfBsutV'
    b'bVDiyrIVOgd1V5RlLmUQGpm4GvOBfEa9juDFrpopwMm5CwQb2jDoC2reoMuldmqjLF0Au1ckL7fJQOJvo6WXakpQCYjv2i7QYm1l'
    b'AERsK4A+tGO5+KolxZPHJdC8mFYj/UuXyMd9hpHSzTPUE+yR8n1odvhxhxEB04xMJiKg1wESSPJen4iEoAl5ygiFoMfncAlcPcXy'
    b'F4wN4SQj8sGjek+XS9jbQTKWkt/lEJ0QKCGRDkSViXzFIwNGYVbC4kJ7lMfIFacIyODZBxsy+6ZyvuoHyitrnYmLcSBNoDvmmedo'
    b'NooDebgqArrrQyQ0X8s7dRh2dCxMGjBKI2hPx1+NN8ZjXFYo5ObsZgOK7XMDvOO3GSYmnrnW2FZsRDqqCgTocjZAmuM2h44cQvco'
    b'VzJ5AVii4lblOwOryExZ9FjaeACypXUqlvil4mm8WUiGldVlMpcvCsZlZypl3gmBCmCM1DQEprgk7mUY3hiqGrl1CBcZSfZiBAe6'
    b'zVQ0MUZjRHSRqniXMEw+3VvTkwf4cvHl8+LpbWKiuuL4tpRh+uTh9N4jci0Lamx4+vhJcXhSfPnIs5qPJhPITjCgEXzSDJMG/NfF'
    b'Q/6tzDEf46ARyB0DNMd1NY/Ljx4CIUAY1+SPS9bychX058T85ML79I9s1XVGZCsc4avbAafA/FgBJLVXBs6Gdy6cW15ujiFYfqCK'
    b'ZPUg4tRhsBjgngVyyiuqN4wEYiBVZpMfAb0pUkd+ldhQ22nS6O4zfqrL0TnGqyM16NMYQJtbcnE65xxT2XveYbhWB/D8aSjX/JMG'
    b'9ZmkMFr2FzKv58YFVXZeFaNUvA599WNP9dvJ2T/cViQKfePb1U2p4IfbkOm7cEGj0l8YSIiw/+8niZU1PP6rfLAN9571JjAerznr'
    b'CJXmUttLlMx2pVSl041c/TxcaZVCj07DzFBNr3gZwF79xV9X/+vsg1iWA+Ly8pIaFCv9G2SQb43vAPnh5KJf1l9HBfcgy7cFHGtj'
    b'RrhBn0chGl99peVDQTbz/brE7e1NSw2zlmth5llbk/ODO0pouDCLuqAq1Bl88x15kMmxXROZSkwc/PuTN34EUEsDBBQAAAAIAAAA'
    b'IVzXcjJ4uCEAADpZAAANAAAAcHJvZHVjdGlvbi5qc408bZMbRXrfr+r+Q3uoy0rWrHbe9OZdyQUE7lyHDwpTqSRbKmo001rNWdKI'
    b'mdF6BXGV7zCU74ACLvgwF9uxEy5AwocNGHAq5EvyT+7jSvsf8jxPd8+btIarw+rpl6effvp57+7dOc9Wv/1y9e1d+rn36PQ3j9jq'
    b'nburj4/r+Hv68R22enD39A+3VvfusNMP70IdW926u7p5d/nZu9hj+ds7y3/7cnXn09XHH7DlZ/dX3x6z1c0Hp2/eO719d/nOp3V2'
    b'fuenP6lUqqzbY2/89CeMafOYsziJAi/Rdn/6E6zywmmcsNnIjXnMumxfO3l86/TObbZ85z9O79/RdKatvv1i9eAmlpZv/u7k+DdU'
    b'993ngDiVPnl88ujGyVc3YBFafzcD6c8jNwnCKQJtGIbOmg31TwP/aTeMfPd4xrn/4gxHEB6mzizoqTOz0G3sTiWeqz9+CLQhtL69'
    b'tfzn3xUmH3I3mUf8l3whOj/jRhEfv/oKn8x4RE2vmjj0snv06qXpr7mH8776UsTjGNrWW64gdlj97MIb81dfCSZ803wvuAM+FjMu'
    b'j4+X/wwbeufz5ftEvNU3d5fv3ki3/Pbt5YM/b6h/+z3VP88UJ8c3C/NNQp+Pf+VOiBZvMD+5wLSTr45XD24jU3z5CABEQ6hb3r+7'
    b'fO/T0/e/XD64tfr9p6e/fwwtk/EMmi6/8JLGrhd2YBwkGczInfrhBGG88zmy3f2bwIcwOl7ECZ/A1no459c3T9/+BmsT3O1hwH2o'
    b'XT3+5vSTj4rQg8ksgz3h7hT6nb7/u5PvHpwc/wGR4n5AlatPP1zd/kRUJhHn6ysbB1PuRtgVmP3O7dM/vXvy3Q0xG863s8NeciN3'
    b'POZjNotCuYXsKuezmPFDHi3YfBokDNbHkhGHSdxDDjAPgKpjH3+hNzbEgC/zI/ca1s2Q8+oIfzifCojYdNn1RoAOyBgJWCpPYl5Y'
    b'bOVIX+ivkwjuN53aUW1xvt40dKvjbB+dr1tOCyscY/v18/WOKbY4BRIG0wQJ5oVh5McIQpTqE3dWmeG3nKdSr9dnVaqednvTehI+'
    b'Hxxxv2JWq/VfA5SKpmtpkWnVwjRD1xPbIioZG4AuuLCvPWUalm3bMPQpY2A2LCqZbahzsGR3GkbT0fq6GnYYhGOe4EC7YZtOGztZ'
    b'psntJnU3rKY9xFLHaJuDTm4g8BMf0zjTsRstmsazOvaAIDRtx6EJW7zjuF5uXMJdGmZZ0IM6m441ENPBtB3HomHOwPPc3DDfja7S'
    b'8pqwFJM6G6ZrEb6mpeocs+E0C1gGB1Mxn2O03JZLyNlOpyHoMmy0mwbN1+E2h4Fi3HVJ6pRpZuF4URHbqLNhMB6T7IRXuc6uBX4y'
    b'6prVbCciDlplyrb2cNQBjUaW6GpbNVGSkKq1LY2AYQv+4rcAizWilNVti5mghQrQsNPbkoheL+F7LYi4wtcLx2GkSzR1fgSS09W0'
    b's/BFMf0RCE/DKc8jS5M8CVe2VaOpa1tnYz0Ij4Tg6dd0Xx/poK94FLjjHK6C+feTcKbHgc91PvV17h/wPogCicS+GtTX2d92j2rX'
    b'9L/rLmq+/vfd12uj3dKSaVv393HOv+/r+3+b/v4d/R7Rb1/H2XCSak2NZ2posav4fV2CeB2GCiQ3j1XTlscSCWCsWlv1DHIl8wEH'
    b'emE3pFl0Nr1mLsh4wjfRKAI12a24iQ7yPIu7lkFK7+kochf1YRROKm+M+fQgGV2g9ut65VU9qHZ7b2SrEVO43eD8ZTcZ1V+6dN7a'
    b'oc67WR9J732YZ1GLREcvjCtuVX9dfceg5txqPx11vZoWwTi8gqodiMmAi2DFMRvw5BrnQucn10JoHI/COS1TquBwSI1S23KfeUHk'
    b'zcduxGJhXepFKrldJEblqKoPRAnmyXAQfbwojOPuDAggOTE+0uNFv1tQ6btyuWgozsdHtXixe70EZxx23Xow9fnRi8OKW4+4P/d4'
    b'pTLTXwPi0iSVWXVPFF6rXpxdeK1aRmUU/AgQvTNA5AVgoEv+2Df6adHuV2uCT939cdjXB/LfUdDXXfw362oWR2W7TlqI+Bz2uN5o'
    b'0F7X29B/n5i2VJsHo9fbcn43rbUK85ypQ8aJVCLxyPVBOT01MLyGb2nrWsQ70r3c3gmbXybR1h6yzZgz74gU3REqM29B5QWWo65m'
    b'1puZJqdpn6idPXBzwrlCMznSk4WeBMmYS13tjsFqdbU4caPkTLRBmIuI6wyI2hVju10NPrSLyVHNuZAcbTvrqzpg3tgFXtbG0213'
    b'Og0T8vu13t4MhJH5Xe2yWCwT62QvpJ+VZFFrgS1gvwCdPvWLVis1BOHM9YIE6FRvtgtWY6f3Iyhq1RsZRRVMGJmA+DMaltAwGpXQ'
    b'KGyClXijMMJKIgTU96AdaVvb2tvBLr29nYPyzigtGYHR29/aiw/zxJkIZ1EDV4lfeyaEyQ1msHbHYnbHAGTBf+pqweRAYy7o1O0x'
    b'RhNdbfmP/wlRlwwQVjf/E1xeCBHqacRw98HynX+CEBACQ4gP76w+u7H88/ds9a/fr+6/dXr7zsnXD9jyww+YjOtEWKG6EzSIFtNI'
    b'8yZb/ffny68eYJ8/Plo+hJZcgMcgUjl5DFHm3Zur/7pDYefXj5ZvvrV85xbGm7DlPh/GvT0gN5gFFvi07JE7DjUk9XbT+BkReruF'
    b'BWnZLQs/Rjw4GCXw5cAXQOA/d+dxDCHBM+M5qNnE/2t+GBBjdTUb929HTNLbE+HAzyPXD/g0UZNGIBZ8+wBqAVoMdpfhP9vEACDJ'
    b'bqcDLhvCobZwOIw5zA5KRCt2bNluhw/XOpqlbs0h9/mA8Cri09vDgjsu4zccgyO0fTAOr23Ez2yBA+rJSTIBaFk/iInRAnd2UB5p'
    b'EGpFVKCCtmsr9XG39vh4HMxiIVBOoy2kyQKXmEVYYyGbQg2EA0qo5tG48lRhQVVUWMr6gsG9AuIAIKkDO4gCn0Iv4U8z2ieGkQmZ'
    b'2ECF3DrKzWSGoRf29oPYG7nRAaYviAtiaXKHYVQBTQ7stW0bu0d73VYbfmpdq10VYlifzeNRJTUg22AmDHKNTCr1KTZxmkBsvd5s'
    b'6FsZsSF+2EoNnZpn0QUIu4u9rok/MI+zaR7ABTQpztNqW1T6sfMIBUJU6QIc09BNq62joaNfVXZaOgQ7VLYNMyvbjm6aLSo3jE5W'
    b'trG/QeVm20nLLRvGGg1RbtqyrPauvC7CSk93PBOxqqY38yuyTOIOEM+MP1ALVGGhKbOxH4Rp1ltVPd/rKd8ftoYQRVr6VqZWBSdt'
    b'x+DEzYo7xipSH6MHt09A0DMRBVsVGqrQUoVOvw/GcrNtF35ZjjQ/xqzbmVl/quP5mExKLR1E1xRnlwIes47qaau6ez0VpFdGEecs'
    b'coMYXNBJOJ8mlJlwwYdVyQxMYUDjLOAe34rBRns8OMResJhDvgij+trWYqzkAEVN3Wp39E4TmEDXMEjWwH2FNtswQGqg2ezAv4Zd'
    b'bm+odssy9Y6jd1RrXnQELY9oHxoNW2+2LCBx1rKgFrOjNzr9ahk79Epg0qbe1u2mrlG+IANfXkoHRUZ3YEmAWKOtr4/IdEbDsEFn'
    b'NNtNVBmmtVllmLbeMEllNNtYQlFumG2rPUAWtTchIsc6HaBaU2/YJHZtWcbxrfZg6HVwvCVZXPTGGSzsDasQZezdcXnTH4re1Uyx'
    b'vjjj6HhHCejRCZA8lio0nsmc12tzPkeGgeoI2twp8AkLJi6o0Ql3MdU5QZPkz6Nc+mszhzTtjiCEjhRtOrqG6RfJAtjYtM5sBJYC'
    b'OsCmmI7eNDZsyDrlmnYDqWUabSQGfDQb9IHUaPvcHbZACdSdas505T2t2HOn6K/J+JhQAA1odAhaU0DLfYgdEr3kDjlt3+KUeGpy'
    b'3+ZNjQKJLfL5cnvwSsDZAOwbCtgUU35DzLyRPE7CQ5k5hDgT9iak7UnNmocZEp+fIZFgK5DeSLgWiEsHMVNkk2JJ/IQGoQlr0Bu6'
    b'JjJwufaWubF9XTCF+FkNGFEUP8oM2ICFA0K70B0bqZ4hUmpG7ZBv37C/NMIB8+V02vCfDovDlRVQd9CaNXWbBLnZ0tuNJ0Es7fwY'
    b'QnvYekGDFuxoR7dJZzVNvdUu0bABWsLRHdRdesNATsgwUZwlOZL6NnWnhWYWyi2jUAanS35YzeIH9EJ+8hzX5BxlOMe1gn6gdh0w'
    b'3IAAbvVGdVXYJhCyVkF7vk71TlPvrGlPiGERDwzrSlYrz8hrzEf8JjegobedEt1A0/9ouiHPkOFAksBHyyl+OEKjeobbGJJGbJwl'
    b'1Z57CP4FynUK29ItUD0GQQOlD6g4stxAvpFl5CGhO3jL9Yegt50Nopwe94DkJuA8oAy7zJsn7jV3gUIe8TGsCmJaF8KVcQDBN4u9'
    b'iF+jniOOqTD2OgSm8WaRtmxkRhAWC9UlUKFRtLPQYBLDdOT/z7ZbdgPMVquFVqu52WjBxrSawmh1ciWrI1So02m4HhLbaJxpp0ma'
    b'7cYme2xbtKeWDprZ/mF5BzG04D9kcDICKTMJAcA2q2OpdiM1H6IVWlDFiNbUthQdZtyPo+5+f5e8PiTStGvsTsFNd+CnVkvdObc7'
    b'3YG681aaYzSNXRot8N1vd2rT82BoAV2z1q43CinGlp1VySxj6qCdrZKQR1KupbnQprcGQ27iFjQbZWYs70QbVArSGxS5BWrdcuC/'
    b'lrFBUx/pRzU7pTNq4rLOPxPLiMOCcrJloVkElUnyZLRlmXwXiw/RCbc3yNDzrscxQToKZzMe6UJcCDQ7DOJgAG5yMgIn+2BExjBE'
    b'DyYKJvX8XoJnCw7w/j4GI7hqUrMmLKrw0TLVh9FQH32dgQ2+imNB2MAF7CDjm3ax3FBlS5U3BDzI5xJIm1xi/L+Zca7wLAhVTCeK'
    b'Amg1nD/9Fd6b5Ti2OCXquJ4FXl+m3/JQbAXFkKONFBpCMX3Lc+hoqt3oDF2ucKAx4mSuY9Ph2cDzuPAWnfJMQCwwh0gsIgBYjMIH'
    b'8Jf8gG7ygwJXs+Fh4Ip+L8wNazHXlFIA8hbsme3dAKRNCttRF7y+WiX4WaN6vqUvurZTI9GhVEAl2IHq9m7ZXJG3Dw5C8DO72+0a'
    b'F/Hkz2sNfO0CTA/Ba7uF3JxFRc9H4TTZpoy+N8JkQuJe5THjMlWfAHsx6CG8Lz+8BohF3J08ISKStLIBCbAi0sqDFgVdh765A9IA'
    b'UT2VGygZtvDZsQwuJJUddDgc0cdG17gtyw0KTaRPYJk2uAV0ath2m4M20nXd7wDvClylNkECR9gGpatmaItyw4CNBESEfLZdz/VK'
    b'0YLYD6JFl+3vG7pB2Ymmvg2aHDe8AzUCQVCx2IRmE/MWP6Q3EKbWg6okcqcxcMOkq1ER3d7KNhBh2+o41VSzYH9ccIu3UYmAIc5X'
    b'c3NIugVxF9rlLD9Fpb5NIDkGCw46ui3UBFohM4rUdZ1Oy2/m5E4NtsFjsNAfgS1xKFqU919Ijjodb2hsGNV0OsI3h+naeJYPo/L5'
    b'UXEM7Ld9f8NgjE+bGAeC24I+LjgBIvnKMOf69kMx2DP89kalre3txIcHvfQMXx2/UA9xwC/brueui4jEM2x94c4CXZjAXii/lE/Q'
    b'mZccQbfpHA+mXfCGDsVZ3zjmOkYyC4xc0ookmIDLI7rvKkB0lwgqt03oEGJs2mUGABvziG4zQHkKXOKOn8UZRUUQx3Oe+464Fx7y'
    b'CMQ3nWvozseJ+swmC0Nx4WYfdP8+GgBvHsUhIgVMzoy+gBX56aJGQQzO3QI7QCNEYIG4/oBfhPpzeCYosZi4wVSs2EinjDiE1WAG'
    b'/JddOgiFZcbeiPvzcb4q4pjkh7HPu8G4gLbYkgOOi4n5GLQUotsTG1AH2NHiiqyuqPZqbuRsTvdKVJPODt3xnItLXgg2G1THU4pn'
    b'Qfdxoiv1203vyaSHSDGw0Cy7wTKR2+CH3hzTA3WA+dyYMgXPLC75FW0Whf6chm5jrjtlxWDIKufE6H/4B7kc302ApEkdNK6/qEpu'
    b'3c1NVOwB04LymHOt0CWAyDr6xSuXX4DmrT0/OMypH8wn47lDoTJO3AOuMQS9TXva1QJ/zDf32wbPXYLo7cUzd1qIOGbiLCt/+sL+'
    b'9zv28s9t9vIvQBahf29vZMkObHnv+9W9x3s7ULO3QxCLMxK/ubA58SZkknmsjoHkV28vAECBRIwWlHbtCW2jkBDTxSBY47xbBxy5'
    b'PQ0TRQ5ZVZwFhML3OcKg4QoW/bvF0nNYpUZqa7tAhIyL51aSIidff7N6gPcJPz/5+qaG4ORtQ7quVJm6ExDugNh3q7xKPsMsaoBn'
    b'b5IOWzUcgJaBFr1VTXUe1pXwLWMJ8pPAupGqg3mS4MWHxQyoID60XM8ZWCM3WmQ0k0PlPtAyBc26gl97f/njtxIndnJ8Y/n+J3SX'
    b'8/6HezsC+hlTKvigavGMwwUH2e+tHh6v/usOW333OZ7f4Q4rGETaPN3pXmJveXy8evs9tickPyMgtgLJ8ncrierEAUTwkGqFakBa'
    b'Y4s46hSl//t4b0f0SWm9tUW0FnPheRfi9APLgwiA5xf46BYs6/STj7KVbea4rT1XOHbpisGEggKUkOHDCydcHgeXBQo2g4+VdI/s'
    b'3ulb74k7kGz5758v33vMVndurR4/BGG1y/LFX9soXEX4sCgwSYVFwnfvLzc+kt1nGfvMowhP3FZf/Yc8ak2PUj8FFpk9iWuzfO6a'
    b'bhDSCvy2evM3xYPa4nqkxu6lq5FijicOYN1Ut2ymXsGfgf7UsUQl9yDiZBZ6BSo9UQBBnfMoVbaExerNe6vfHuPRdYrXIJ2DHIie'
    b'AXyS2wM1Ulz8TbdxbbBwOQqjN+0jXaaFxQ9DrbRCaklXJ1RrSqwJ8CGeP6fELDTTbdo1hUrcvIlO8h5RgbtcPxaMKzhm+fVNBusE'
    b'ZXpy/AfBtCXqjlwwlKjetmqFC8k5TYs3rrbyNMwp1DL5UqVACpjYelAiEF6kzVS0otNhMT5wvfKVB9NqMsvWNunR7NKIySxjZFpO'
    b'Xi/j1VTyOXZUR8UnOIvCBI+60UmWdF63Eai9BJ8/gVmlo5hTIKtv7p589z2TDAuCsXx4L9Meqrl5cnz3SWpDws30hqzYxBaz3Dg8'
    b'Ah+HdD+9J94JrO7doKABhP/kmy9Pjm/Kax0FucAbH8uHeCdEZ9KwnP4T9lz+/iMmLtGv9WSrPx2vbj5gq/tfrvA1wRfyggfbpGpO'
    b'vjo++fp7hHZy/AmhVH68oDoSwVb31XUR1HuFFY6DSZDTp/SZuSaz9K4NOrnafsk097Vq3fX95w5BIb0AFOXgM1Y0bxx4VzWdiUcQ'
    b'KoC5CPHSPMZb2xeorpJGWkXQYJWfDDZAdQZNfPN4MntPhkBd1OgE4pLSHa3YPaQo6FfzyQDGjUOII68Au4C/hY75pYRPKlp0YNdR'
    b'LOrCH8jdzkOfvGD+g6k3nvs8rhDganUtnKF6dakJotbEG0FcsXOeLR/eXf33lwz9cMFny/dvstM7N4FJ2Orm49Vbd3CvhStCF4nA'
    b'//vTF6e3H6BqB1a6JZ+kFK9Kyd2DiYukI6T7+avq2K1OOgk6X0noXmUB+XLfDUQHDXnAU3YokXqKN8JSShdmLBL03GaK4vhqKcZh'
    b'a/TFXmkjbTgrbGp8xqbqas1imt3i5qwe3Fjd//Pq7Xeh9CFoIVALJIC37y4/uMtOP7lz8tX/5GjP2HwGlOavgIgByPQKpCqksd86'
    b'DSmNG4BxW5SpSbRJRwq5rSpJ282AQ1Tsh9c2gJ7B+kd4fKeLUWkeoxiuJuEMH+BEWciKE4tcxLmuiPOroFa4G2E/TLpQYypl5axF'
    b'eQaSyQx6bkKVjykmQnZzOY/dLOexm8t57JZzHrulnEeaziklPnZLiY8zEgvFLMduIcuxW86J7G7IbGCSCbRZ5Qyac5FHOEoE++UJ'
    b'L0L+qkojbEwGnMNR9Wg+zT5mwYxMeUlgpFYg1sLlnMOEFAyCHxpPG5wDhvUKVNaoahRQkdTKJC/NbD0TgkftTmlVdVGbX4HEI3dz'
    b'tpxwyq5SCwTrgR/Xh2H0HMTKlUrg6yK0pWH7SrXIrjPY5/2gX+2L1N4b0Bs0wjwZXSh1pErseT2n2vFm3SjEw0dczhx4zudDDP/E'
    b'uSXxBXCgG00YSMJ4gQuiZ00UuNENIl88kcLr3j4bhMmofI8dR+NqBfpmbrXUzo/cyWws0meib30Iwl2ZdXszgXRVZ6WGc6qlXxdX'
    b'xCpyD7KVqdkArJqhDhOCuqukwGgkgkt7pHp4Vs0bwDTBl3sTSA7xVb7AnZHa6OWf269eee5XV158uS47CpQv4bX4yhB7Dus0BHgM'
    b'fnNTQByQM1xE1T6+aEvf6O2rfRRtOXYWNWeBkiEGAqM3cOD8Y1rgK3z2CZ6LVquoV3XpDGpIfg5ZdybGFKr0xVPPjyiJdfzF6p17'
    b'YobsVSDNIfoq6PRVrclx2hrV84JwpCQB5t7a3xRA9Lf0J+zGPoDoX6zT0z2YXtPWnjG4g1gkOol/cruH30oI6+IRCm2jkUEoOh/k'
    b'eaLfJowYgJSw91JtKfSDrO4hrBJVJQykKtrih8fgRq97x8Jh12r0rnVfgOsDQdF/IqecLmeTXw6+NzMgtsgcaPlcWPrymHb6/Z+x'
    b'/+m7H+B7yc/elc+GMwc+t0XSyKWeHkd1QVpbKse/+itl5zIjvtE2gBK6gvm/8iNISgoqx66epmXVlPSVpn+VBRW/QGdw0kXSFvhQ'
    b'ej7Udsbw1CKrvhL1jb3J9GZ9ycKWLuAKZ40PUaMCNdB5q2wGJrsqj7ToiKJbGSYpFbLIALr1Sw8xQcZiQbGijb+onjirOO1/vwOO'
    b'ofyc9n8fI300LWezcL5C5h+tooRdZWutaZsEQR1Svj9XQCU75/8l5zNx4VTkhMHVUFdQIUj1rjI3yd7QIqo6Pr2dspE7HuJtGnUJ'
    b'wJXETM+S1ZVddxpMxPvxcCj7AAWfVrVx5Y14PqD3wZg3ALuYmWgSTNWROGPgelfJ/UZS0A6xMzqI5oKMY0YTcHj2ypVX8FgzIKQQ'
    b'kDYH7QJaBi/zgrBkGAewAHfqrY3K4SgdJMW2+eGEEAgUYoOzgApHT00r4JyTR/G/VHx/DEga7mtlKuQAyjjhev4YpnA09fR4nDch'
    b'CZ+hvkz1PVaotH66aKysU7iPBiUVdkQpQC6XWdICRwtC5TpWBRiQvKcTELkBmLaKRokkNRxULnYB6RJUof7g8YJjfdaQtQBI/bUB'
    b'TLeDFOSISqj0uqSfVve+RxX84PbqsxuItXDVqSGXldFklkFkHjTsjjmUPz3CP6uAa5WnxsoPLxpnyvWCHSFciuh5yXrcnGVDUt93'
    b'XDhAyzDZOvsw462H6jAjv8QtXEi2/CeMzw5DxEMiNHLiWARh/KiBhVOUzZmfNL2iDhYUS+0ZuFMyEOtmIc7G7E5u8DmxgRijSDJt'
    b'tHgyUkrjw8wA5oMfcJBKsU1xZwm9fhbX03d25F/oKwLJXGdRUbreEfPX1vMo/LWMF+CjpPtl2Ahs+ZRWS5MqWFefVkHN+Ffw6WDF'
    b'1jVDq67zKgHEN3EFUPKE49Jfo5kSwAI/L9SpRyBPc6qpMZUnOnlwCp+htIX4S2IzA0UikKLjn42EE2cyfU0/G97zT196geC99PSV'
    b'KwLeX258pG3eCKkwCgC19T/j8i9vLf/1XcyzSpNN8Dce/pR8AHkEQ9woJrhYT+uKHgp3Y/rrKtkQ4Hm5NoqwALWcO/03l65cevFX'
    b'dXkUFO+nG9OvS1CbNih3+JRt0oTyTvmZL7Ii74j5UfRkJJujeZVIPONTfGywedckkgUqY7wBoopyecmvpNgTsDM2K0O+T7naDFvh'
    b'bueR7dcqkgywodLDysiCs2T7LfPZuHvsAivd/TlDgNVZWRmTtEEuqbiejXFU2awKfjjMcUzkXqNwqRDwZUFX4WAHo65D8GcocYQs'
    b'JHYMfOTnA4i1eOWwCmjKbTxM/7SIVa1C+QXMXHK599rVcPuXL69LUE49zTm4RYCoTE+Jw2hcTJTiXAV2PORRwb0R40OIjiKRDVeg'
    b'VCKghHN55Di8BoPo6uEkmOITLgWriheCDkZpq3tUaE3h4MUf+cIjl5srzpL+vZYUOzp3O9TZr4sbJg3EOqHBpGyYRd3xAunM8rdq'
    b'UkxsWbVKczudVAS4tV9Xz1vZY23VfUHEhwX3iCgXmWVsVw638dXmebO1U8E2+oJNNM214d7Ep79Ho1AEYRC68zLglscczXlutFwB'
    b'DK8d1TSQrUXub9TUKlCPD80vawhwVDe1ghAU/oADaqaMkwvHfv2taskt9DVdbEr2p2/O8PSA/pToKhpPyab94hUnxbyC0LhnNLpk'
    b'WTXhwJzevrP84hHLHeGSQTj5+vsnHKZhqC9C9+UHaei+K6chBxqT5phBr+C5GZ/MkgW6u9LbUFxS7i984MKQfMeIg3L1+LOjYOyD'
    b'kUNBWJPTktLBgfmrYl6EryDkbTGgf3CYTwpB54L7L465SatqrAaGObXJ+J5YmXm6yYGWvgiobIyi+iZztMESnW2EJGTl0BT9GLA1'
    b'6/rsCWun43R84gDKDJR48oSuA3oJIRA9Gx54xTkarLtyeQ9ug/OWjpT4lB3B+hlWqZozcWjxcmdXgHAZB5mhUAmtIs3Rxham0dhf'
    b'3v6DOh5WY+Se9Us6gLbGneGWVWDxulyGLpLJqZLEbqmIb05YZYuTfkbqyUsYAg/ZmLoHhW9gKLk2VU0rpDVh7u2db4h3Qdo/xfJm'
    b'RLxRGMb8JQGgnD1L8LW7OPfBmAQMc+7A6GfMoRSEDROaMJFRUGYHUTifpVl7AaivEp8XFWRQ8NuiWBgskqVyLEEq/lWymNLtsse+'
    b'OFmS/Wo1QCyXZC0OBAMPo9YTvKlHKiCjR1pydGNxAJYNfSniuPeV/OGPjhOkR3wYS9Vq6rRHHMPVct4oghRbljt4o/Mz0Ob+hRQV'
    b'dSAjK+iDZsILycH4Qg6SzqYXaN6cg3dBnMJcTycpnt2p06cN+CjNO5/Go2CYeoc5O1Q0Q2DQm9V01CwsnsSJDGeOg4A2IjmSO5aU'
    b'9CpzKR6N0Z89LJ63nkv5Mn+y2euK+EqcYV5kbWAzO5+cU6eZ5CBsPgNV76lkRtjYiFUpM1uS4HICNXX96GZ2/kB+h1nCuc9Vbpxw'
    b'Ph2CmxaPuF9KdsspU//RyN8j32YzHuGjCMwH1qfhtQoQ43zxwvjm6Qrn83nCp0l5BaSyhloa75cyE2upewUhDiZzfK/hX46fcOxd'
    b'vua+OTsu//wnBzTRF84gA63X180Kl+7XiAVuAUFSci2P7sHwq6P90lWOtcP9lF9V4guzO/KIA4pr9xXeyG4slNypXCoS1L+8xCyk'
    b'b9ss5HZVdJoL5ksOcU6ocrX5I3iSBCGjOcg0a6rYfhinso3ZTedQwNezVyxbcMog6q+57tMU2d/M0ml3NnOXSCkXdEZGd3WuX6I/'
    b'VqUMXkyepSc8OVKmi98zcLF5qhbuOJTQT7d0ffHpitPhmYUo35lYzwuKS2X5FW9eTB7WmvTursvf+o2THxLt9GbaZnxoC6RVKGBW'
    b'um3yQ7dWChdWchtz9vOXjVePJPaZhX9BPFd6I7t4gjb0epX6/z9QSwMEFAAAAAgAAAAhXFsgTx2sFgAA2FIAAAoAAABzdHlsZXMu'
    b'Y3NzrTzbjus4cu8L7D8ox2igPZF8dJdsYwab3QDBIphFkH1JMDgPlES1tS1LjiR3n56G/z1VJCWRFO12zyz2ctoUVSwW615F7bq2'
    b'Haz3P/7BsvK2bjunzw/0SHdWQbrnPQ47zomcaLezVm7kpp43DTa0xsHM87xCDHak6mkBozBG/K0YrasGAK78MPDCUIwdzwOfmPhR'
    b'EIvBqnmGIVqWUVmKof6cDTW+TYIsyMeJRXWEoZRsSTbik7+RBsbimMYlEWMvVVvTAUYzmDmBLKsOAZZlFqYj4k8dpYvXj23T7qwv'
    b'f/3zz9Z/1fS79TP8/mJbX/5C+pwUFRkH/tI2fVuT3rbwjf5EcjqCPQ8D7fqdldfkeHr0/dN3O9z4L692Ep++r9mssm0AxTByLQ/G'
    b'vnqbyPprA2/ZX/7WDq31d9L01n/+9xf7y8+kfjo31n+0w6HK4fe/nU41tf7+72LE+hsFZHqY7vS0q/hu2ZnurBfSPTLy8iUzkj8/'
    b'de25KcZH7IhnfJz+rRkOtK8A9aZtcDuXP/7hB+s9a787ffVr1TztsrYraOfACDzK2uLNej+S7qlqdu7eOlaN81oVw2Hnp+7p+15e'
    b'skPa1UBy+Jc2wyOt6+rUU4sMluc+WK7dPWXkMQrtMLS3nr3xwrU9dLCvE+lgPpDqYQ1YOR09UTLY8gYQEyB529g9rWk+2FVzOgN7'
    b'MxpXzQHoMizmEOt9aM/5wSH5ULXN7kia6nSuCf7YW84rzZ6rwRnIyTlUT4ca/jc4nK4SVhNU650/E6vtrfzc9fD71FZ4qtO8XVH1'
    b'JKtpIdCYfgMA/kbTDg6p6/aVFvsWmKoa3nabMAUIRF9koN8Hp6B52zGsd3hmMG9Xtvm5BzHoK4BsvbfngckisKEFHFsV4vRRdtb/'
    b'Uh1PbTeQZtiLeU5blj3IT3DCI/7lUBUFbb5Z74DpqSZvbJX5LZhy8OyDbx8C+2SX1dO5ozNLSE+t91dgHSfrKHnePVN6wl0itjtO'
    b'iQqJKPHLKsyDOEn3fMuvh2rAvW16+PdASYFMKTgR6HrcedPmVr7rb0G5yLyHrJXYnmt7qb3ZxusRUtU0IHKbsiNHwJqzLjDxowfa'
    b'CYQ2J3X+6LnAno7lWz8IugnxXq/Xe75PEDFGYHIeWgUyEAKeHigyzy4OQSJGIpagWfYEuApeHuix3+UU+WT/j3M/VOUbcBr8BO5l'
    b'asXJ6PAKmmr/RE47P2bnskFqwvLP88FwLJxroPFlD3hgz2jpMMhwmK8dOe1BX8IUNoZC7mzcKKLHPVcK1a90xzWZlwBRQFVFoMp8'
    b'4I+1gkh1fBppGOBexb7Z3232DzhjUMLDDrdGqmZfVjWsuQOF8AaKtaaP3trKOnyloX3/6K6tqnmh3fC42YbqQv3Qtc0Tl28QVE7d'
    b'yL3MMzL1YeK6go8kzkeQR0CkIS8zDSXiAVuWO1iKDvmBEY/TIGUkSJACqaDACIUY4dw8XzF8aoFnUIQ7ihrohbIFU/NhnUhR4Cm5'
    b'FlJW3hc3m2vp3DycIpMiStw9U2B8Pfa2tfHiXtnI7tC+oGBMA7+QriIOqCjUej+eyBP9Nmqj2cqoIHakHFAExq1++TJvk2Qgq+AL'
    b'7IX0Ot7ML8iiVQMaaBQrVxZl6QD5Psq2O+4YA/0P8Iy8t+kx259FSU8VDA17mpBegPbWe2YFD6RoX4H0DmpTFCdrFXpZRsOwQOAA'
    b'2AEr0lN7U8MxOgW6WZqAZnWbP++5oMTzvvFPodPQRp77XeQ+XNu6gotrbRkefpbm5XaLeAiNJqmfNH45XDYvFX11UH9WKEBXuZU2'
    b'xR2qCD2XiRuFrwNawfY3AYhHgOIBuHkRU1gHbzQLztCedhNfSuolgJl2wF6OQnSUGLkE/t7GSwx6Kh7V1KgHfGZ0fKEAJOi+xyQ3'
    b'RcndLqEHBuBhpEGPtgx6IENHpajBCk2wjIhujm1BwcvIeu00mKqXyBtM3CGZOs4RuPZaYx3GTJIxdVOXelt1wdFzWYCVHBwNbKiC'
    b'lSd+oIcCTQ+Bvp72FqEo4QSJXQOPmzkdXS60pw5MBC1+HLozKiKBJEdhFbhhHKXK9r0I4g1P4LgqtiXEBQgdebtra534BsWN4w6q'
    b'3x3TwXg8eO6jo2NxP16BWZOM1vamB+arqcO9nLabxnPQR0wU+cDHKOCaW0Elrj1cmcL+LWMw8m/sLlE0cIDCWDIbZZ7vUV1NSWzq'
    b'WiD1SAzfRAzhmb5WELk02rGplplTS1FgzI+Q934k38Xf6KLtVY97rxuna3wr9u7Kkmap2okZ0aVEB0bl0J7Q+NjwDy52WlpJlTE9'
    b'b+snCqXkrQsjgRp0mvDTKLdCm9a0HCbX8//OFRhOEelsTl0Fk96cbMAf5AmV/vS2RNloaXqkM42FpftA/8i7cnFXk7gF1KPlTWXg'
    b'uTryoweiYD0OctfR4QRWH+n6go/rKiKKEj+NFjyCSEg0U+MREtMUYjIBASQh88O9CpZPucgwpvUlSHlWxiVGdCumA+hLBRFWThX7'
    b'KBGc/zYRfQHip/58xJWt9/HwPHxRVw3ch7h1IL67X0SwwIFH4P7B+YS+Sj/2UHmcuekhjEUtySJBe8NC+N7egIYfDk5OugLZuS3O'
    b'sH7Wta89d0/BN4cIEJ4qFEbikG7ONXieW9AnewU2MPIDy32APwkwKbFS92H9Gbu6NSCrnlu68IlY1ITZn8AVAYN4kWv/T8cMBkcs'
    b'FGjJcDXVc8Umq45LtJe2wv22zYl26AgTYC+noBC6SUf/1FXFHv/PAYRhBEIVWPN8bHoMo0FBP0LIXXZra/61iSMYkAIq9A85eXz0'
    b'ymQC9APpBhmlcaMGnNApW6haXYerHl8km+9U+Btk6KrvPM8p62B3PvaBsLSKZHpmLVCTU093PQXjQobJUI5GA3CwULMyCCBGb+15'
    b'2JXVd1ro0IfDXaenmB/wqJbR4hIwLNj1g5MfqhqYj+WQGM13aEhEWMJPJsLEpe892OkY66uQkMtgcoMCitAeg/WUAHAfrs233sdA'
    b'z5eFKac1EHwZCFeYZGVD/C+6R4Va1hD58NTUXjqI20bN6EOv/DTww0i3X4kfTfYrolEZMlojkZmrKlQEZn7X6h52u4wCb0IAyMcy'
    b'0o1DH8TCLOgFXkRbDgzpio2JTGfXPqHTqxhaXc9tuZrzcz8MY3sVJEEYxev9ryAMBf0OUbaKqsGXBsV7hEDYYZPu8LVJvI2KeKRU'
    b'6dItd6xvLnJfaqDjXI3iwpWRoIeUWgrvC5l5QWARNKNfs8oy4pY0jrVDFN6ERAyzI5FG2yQLmOKgoDhyoY0M+mN/v870UBPam0RT'
    b'nMGoN9HFFrrTZzFtjDEti5gFdswnNNszYZv4FAUKy2lFk4lCL5QWDhzcuR5Gbgan4IXqenE1TUbvq3YmJ2SqDNxSzEsrFN6A+ZNV'
    b'VOZ8HTcZGbhDCO0OqxlL8dtksjGjc2tPbH1N5X3kpk00HxlZzYPcWK0YzGbAqOevA1kKnLX7cuuNQjo7yUIwkVQdRVfEoC8o5vBv'
    b'cz5SkIMd6PxzDboJfvc3VvqlIAMRPOZwEfrxS+l9mbKLKxLRvCTIkl2b35G6+hwD6HDRixCnI1KTwTxpBO080zd7xUTBeXNEOI8T'
    b'avpEGxCZ9lVJEHlmJ9gE1mgqbuQPWZgweTHoX6BxcvXIoSD9gYKtS4ttRgoWNsjYz+TksFUKJCKUZ2+IxOI9ygzCc7EJS3EGtfno'
    b'zLP41Zr+b89hOKOUjvLTTVr/A9/IW+gUMOf38OlmpMtQ5c+99c5QBQx3nlq6Yemgouq4w73j+H7AclqCdbkaTIdgQsbbnSeRjhKB'
    b'D19t5+8l7JaOkwAhqhaYl/XCl4PtRS4zFGpWJ/TRN1gJIya0vMoUkps1UhX/nrwxUW9cgDkR9PkgZK9Z6XD/wtJgDi1LrH/CkIMp'
    b'djxerOs803nLuD3rnY/uVkEY+pG35z/HxM/4ExmcdB0g61uBLlgzDM7/GoyNv4QSWqHkEbB9cFXF1NePxfDNvvowb7Bc6jiIglBi'
    b'iUt9ur0FsSv1d8oiI0ly651jfdJfykMSMA9sxfQRbL4XByBIwEVmemOt0wI84anqnEbjUwT0jxZ0DOOYJXiO1ajjR1dRAe1vZsje'
    b'fMbfFUmbOFsRtttiJRlTrqtXI2Sh21TIkjkT8bUEwPFmbT8rc3s1/77H8qDaQjWcmoAp2YJ4jOE+Mp8yAmoqelwBjAcEX8b4Tzz+'
    b'rG3Zfmha9I6Cma2kZc28cas8K1JxK0CzPPeY0BAhtyGcDmYkWUnOCRmSIoyd6vf/ioexvo/W+rIoPWrNdclDH9gj/95Yfbk467FB'
    b'FISEPqgevKsZx1RFD+cYwRb8WNrzkLdHPBARXPkPphB5GyQYIt+qBWEqO/NjpaizNdLqzo0XSp0fU5KsxCJH3mPcSdMy5FrPBIVZ'
    b'VaVTw2GJJVbA+fjgzGB3Vf+okPDH4fTN1kaab2s18+t5fuTnWtYYg/SI3rtMuVimXCzjp74LR6HlvEkYhcnv3M14JALmNqYxJb8T'
    b'dQ1mWRZuxkLA9kQbHnw7PC2n6nLvq+NNtkF0a2C+UKIEczhMRywXe9y5BqSJrN5gBSBpx1Q8ezL9HFumwMukRyPmY/bAVOtayRMd'
    b'7JJrn+RmpC0mRyOWPGY1L+F9bd2Xw7QPTDtbvrFIswpImMWB6vHl6PFpAq3n6kc1bEAPTAlAK7r2pDKe67uJF2bFtV1hmIVk+Cek'
    b'vN05jh5bwISwCu8TE8Sg1/VYBd51R4uBQFimTTt3LR0RLaH+pGQhPk7pRNhOBpCUlI4/JnTwsNiG7s0ksJqca9gsJgymqIBpPv9K'
    b'8mUO4E1g5ATA6OFzn4M0b68H2jE3XUx3unNNjYkKeRIMwaEOZ14yYTiU5FjVbzuDRi887AdGzDCsAK0yKoDFYaKN4Ryk9VRJuWBg'
    b'du6KSfm8z5xejKen1jEC6VcUicc32+70TPskuqiDvGX3T2gS5hsV1xQ0vlrv0HecKen+OZnDs9rhtax2Rjo9FlSMTRy4YTDGhKxw'
    b'/PkkvrLa7Kh+nOtO/Nglvr3KY0LKUlRwaVHxQhgvsfz2epWPWtf2tw/rueFpUaBiZP50uVKrEcaiCMZakxg19LaR291aoyhofSqj'
    b'ouNdGf5Ya723JcWc5liW6HD16Aps0W8tAV92OGzlfoOQh06fKcsufFEUB6Y+eniRytS7wQK8tfzRtxVe4Efvs2DDvXb+fBnRkbAo'
    b'G8oPMcM4uuzCcMULUzZvf9nfLFNBkveR/HwtKdAUVk6tP5gU1R1iwZJzSA6kRqI2yQST+7DKoyKgvoaOaMpny2Aya+d/9b4yEyX+'
    b'8U0ppkgKQvUWH5Ij6sb+IXlh0ADayt5XfzI0cbktS6EGw2Vxb5H+NgPvjwTLlyYTCCr4dGaZb9atLXftRJrHNRaq1EymMKIUBGiQ'
    b'KqQ9Jk7eWHGM6aWFZRx7sIQ+ZFoJ00UjrCXhTKFfHtBI9xS3yx4HRX/t7733MV/8CBLbw/58P7I3XqRe/Uj8h/V04aOh9VrflRZU'
    b'kKr+dnWjeA9orYVG4TaAbf4GrL0wsVPXjv3fgLQ1Nqmy0Fb0qKasAzYEQoZIyK/exvfvuxgkXQG60s2vUEEhzXqyE6NfuemMhZY7'
    b'/HKpIJEwvXNf+8+4nhoMak7rDqIgo6Mym13rJCzNuQITDNpseMNof6BKRSa4Evlr3TCRDnvSqUqX40rYPDaTX4P4MHXumdsTBPgt'
    b'o5zh0oRs5GgK/4lE08rsWGhBERa5VnzCkcAGJseL6XIlfnRZc0qfd21dgxs2SYcbBTGxeK9iPK/H0/OLruWlj8SvUGhtGiK+nYtE'
    b'M2BYV4P7sR9yM3AkjGKjlyItH4ULGzajwXwg8BzkZRgi3Oe5kVZwpt6FGZrwBrlPhQWbkfJonePf5+64FPtVFmtd6X0M4zgpFpPN'
    b'zR6yTxX4UeDrmjNN3W2id1bwexF+EHpREEhLHaph9IKPVd+PfzfnY3ZPVkCK6HzXeDdGWWouISelV4YXaeXpUZ7CFtOLhsiiAmyO'
    b'obGJ3dgNNKEwNwPNaxvT8MbbIMbcvMBt7o75rXdGWPtLmJA4zyJ3xlpF8XbTtOQnZBloI09eQ9xGVJt1zeriStASK63khqbfT919'
    b'SySnJbmvpXnREq0IXeFFvneHeTN14Js2k81cGYMHPTqlWyFPGo8ZIBhFeEyRb6kLfq4SuHteEehZ4sSNsm18uRd8plpq4cCy8t4U'
    b'7v3ea0bpMtM3tiTo8eq1ixuz6QCf/TI2lS+ZEZMmeqO8nCqeCzn8dFNRHkA8Pt8by0rxdpA+rPUGibk5NmX3qdAhDMbWLLba6YDe'
    b'oKFfUk57RanGs8AFhMYG8Q39yI1yA8cb8jTS+gZfZ7G+lLL2Q3dq41s2Eiy8HW2xsnrKyYmnD6/eJEzZVQ3sfnPneDQIwyAsFEqU'
    b'bunRvNjOdlj05qok0M7bk/iONy1N/gErQEiGaoz/1cnq1TGWj5ncVRENII/h9wAiJQwVOjHiKlE+mWVaVlrxM+yYRFqWM8SmEXQT'
    b'p5Hko0yn3P3OtNaiFelmEiNc0PdGZG2s1miRekaKJzALIJi2+PtE0PzL7X6JyQ5cvwMXqCyhl3bjxF3WPFVU1N2YAtIoCoogUbV1'
    b'6uUevSi7uBbAj2D8JEyiRKvS+nHAOmSU2EiOA+Bh2bbDP6lOo+c4iuq4OLnpNFghBCtZChrThw9WsPmMJqpBTd3LOO9qle16Je+y'
    b'qVtSMDKcJb6IXREI/+kIETt5BKtX0q4HpgRfmXUxii8uOPwJXr5Z8w+qoP2gLObHbzk8jh9QgKekqY58eXwKfqS18VJ+MRmTFxd8'
    b'+0/P9I312GFjDZ/0XnbtEQK3sS0nli4+s79QmP/3kfXoW2gUpjYbaSLzxi7sgx5iS/P1uS3uVmC/41+GmT9iIrr0YV/SZw2mSyfz'
    b'DXo25MlDRA+5ORjTfZKRU64gmIQ3EBTvqQguU9TmEFK06shWy1Xadb1p+/MHF1QHYNR7F+OXEHzJpxefbgBYE9U+FqBQf4fMXLoV'
    b'TTm8GKrefZDOQb3xobaPcNjqtXBFHHmEc5Guyk5htKn6CsBuXlR0L4vbp2KX0h3SWAdlKBm4ety+uHgrXydUDs2/yYpGEwk272Ju'
    b'8Z80ZyRqyXIL/sfWT3Cucp9Mux92Jf+waAPDDV0vfV3Po1xE9Uq+0nQxZ5xBe+V7biod75MXv9BrkFw/EZKJ/UtVC+2gtJKanMqe'
    b'SB9e1RyRe0tzjIyA3yaYl2VXzzWRMNi+aXURproGQdXsnNA2F8MlfDm3IafXx2LYwgmVpWOs1qkN0OITAhezFI2qwlU/MrBohtCW'
    b'0qRKfjNd3uA3on3lpud95VJv0oeqkIwVyNuiBKCdUV3zszKJ9O2gjZU6Nqmv3c7xUvl6zkw55c6g1sDo86vmF+2enK1ciTOR0CDn'
    b'kxUy1hhEvMEXM1do9RvnJj6Yy6mTxZ4rBRqii5S+ia+k5Lr2VY1IlX3MvV/XDDpbXpOmgLv7o5zOWewp+Jcy0DM5wnDJylqSeJ4c'
    b'pPPTD1OApittHDs1bTbhZ8yCyT2XyTI8kd0INVdx1dhx330OT0W6QQ7u+QnpyQB9xlzIndw0JTxdGPEb0bI7TeDSvKiZX/iX7Hjs'
    b'omnDSYEkwrM3mYtA8oSv6HHPrL+lGZJGHT9hFKkvyeHnh6rcNapwDSNJMK/6L5ytJrN+w9HRrrfLpQqFcFeiIv5TkPEH+4dJBH6Y'
    b'LqLNoZD6OTn5+03aE16XAt/4QF4qCO8wMaF8hw7++/9QSwECFAAUAAAACAAAACFcAAAAAAIAAAAAAAAACQAAAAAAAAAAAAAAgAEA'
    b'AAAALm5vamVreWxsUEsBAhQAFAAAAAgAAAAhXH8N+shFGgAA5kUAABEAAAAAAAAAAAAAAIABKQAAAGFuYWx5c2lzLWNhc2VzLmpz'
    b'UEsBAhQAFAAAAAgAAAAhXOdA10vkGQAAU0IAABMAAAAAAAAAAAAAAIABnRoAAGFuYWx5c2lzLWV4cGxhaW4uanNQSwECFAAUAAAA'
    b'CAAAACFcjbkW/NgFAADyEQAADAAAAAAAAAAAAAAAgAGyNAAAYW5hbHlzaXMuY3NzUEsBAhQAFAAAAAgAAAAhXK1+74XwCQAAnRcA'
    b'AAsAAAAAAAAAAAAAAIABtDoAAGFuYWx5c2lzLmpzUEsBAhQAFAAAAAgAAAAhXCGSCFSVIAAAxW0AAAYAAAAAAAAAAAAAAIABzUQA'
    b'AGFwcC5qc1BLAQIUABQAAAAIAAAAIVy9tgB4mWQAAPhkAAAUAAAAAAAAAAAAAACAAYZlAABhc3NldHMvc2VvdWx0ZWNoLnBuZ1BL'
    b'AQIUABQAAAAIAAAAIVw485/ZlAkAAPAcAAAIAAAAAAAAAAAAAACAAVHKAABmbG93LmNzc1BLAQIUABQAAAAIAAAAIVxvU5HvaQ4A'
    b'AEciAAAHAAAAAAAAAAAAAACAAQvUAABmbG93LmpzUEsBAhQAFAAAAAgAAAAhXFYXD/fJCwAAWSYAAAoAAAAAAAAAAAAAAIABmeIA'
    b'AGluZGV4Lmh0bWxQSwECFAAUAAAACAAAACFcX4dftJkEAABWCgAADAAAAAAAAAAAAAAAgAGK7gAAaW5mZXJlbmNlLmpzUEsBAhQA'
    b'FAAAAAgAAAAhXOPT8fwEDAAADCoAAAgAAAAAAAAAAAAAAIABTfMAAGxpbmUuY3NzUEsBAhQAFAAAAAgAAAAhXD6j0rX6AwAAbgkA'
    b'AAwAAAAAAAAAAAAAAIABd/8AAHBhaXItbWFwLmNzc1BLAQIUABQAAAAIAAAAIVzxKuvdJgUAACQOAAALAAAAAAAAAAAAAACAAZsD'
    b'AQBwYWlyLW1hcC5qc1BLAQIUABQAAAAIAAAAIVzrmJRyfAsAAK8sAAAQAAAAAAAAAAAAAACAAeoIAQBwcmVzZW50YXRpb24uY3Nz'
    b'UEsBAhQAFAAAAAgAAAAhXMsQoZQRDAAApyAAAA8AAAAAAAAAAAAAAIABlBQBAHByZXNlbnRhdGlvbi5qc1BLAQIUABQAAAAIAAAA'
    b'IVzXcjJ4uCEAADpZAAANAAAAAAAAAAAAAACAAdIgAQBwcm9kdWN0aW9uLmpzUEsBAhQAFAAAAAgAAAAhXFsgTx2sFgAA2FIAAAoA'
    b'AAAAAAAAAAAAAIABtUIBAHN0eWxlcy5jc3NQSwUGAAAAABIAEgAUBAAAiVkBAAAA'
)

if __name__ == "__main__":
    main()
