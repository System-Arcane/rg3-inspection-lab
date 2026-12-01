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
        if analysis["runs"][key]["counts"] != expected:
            raise ValueError(f"시험 집계와 결과 해석이 다릅니다: {key}")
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
    from sklearn.metrics import average_precision_score, precision_recall_curve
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
        return result


    def describe_validation(api, y_train, run, scores):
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
        return {"validationAP": baseline, "importance": importance, "secondaryAdvisory": advisory}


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
                    validation = training_interpretation(sensor_api, raw, y, train, method)
                    for model in sensor_api.MODELS:
                        trained = runs[method, split, model]
                        entry = describe_test(trained, df, missing)
                        entry.update(describe_validation(sensor_api, y[train], trained, validation[model]))
                        bundle["runs"]["|".join((method, split, model))] = entry
                print(f"{split} 검증 변수 중요도 및 오류 분석 완료", flush=True)
        for model in vision["runs"]:
            bundle["runs"]["|".join(("image", model["split"], model["model"]))] = describe_test(model, df, missing)
        dest = output / "data" / "analysis.js"
        with NamedTemporaryFile("w", encoding="utf-8", dir=dest.parent, suffix=".tmp", delete=False) as stream:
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
    b'UEsDBBQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAALm5vamVreWxsAwBQSwMEFAAAAAgAAAAhXDPB9yUYGQAAY0QAABEAAABhbmFs'
    b'eXNpcy1jYXNlcy5qc6U7XW/bVpbvA8x/YLiYihzRctx2H9YxZbSdZhDMNC2SYoGFIBS0RNlsJEolqXzAI8DtqF1Pk06dTtwoXcfr'
    b'7DqTtpvdcRMncXaSfZifso8m9R/2nHM/eC8luQU2CCzq8t5zzz33fJ8jy7INt2qs//xnhmH2Y9+IkyhoJOaZn/8MhxrdME6Mbj9p'
    b'dDt+bLjGlSBsdq9ULvz6tbNt+ORvfuut+O34TL6i43txP6IVNRw1jPVL/rVF82zQbgfh6gfvBx3fdIw2rls0s6ffZQ+GRnZ95/hg'
    b'CMP9MEhg9HDTHDjq6ne8qx+cCz/0G0nQDT94D+DjJgqcJzvpjQ0j++Rh9nTHyLa30737EpzxznueOUBwdQXRsN9Z8SNAM/SvGOfC'
    b'pF05TyNnu1HHSyzzUnfuNxcAxnrHuxp0+p2zkUe7/ypYDZJ48bWBrQDz44bX8wFY4l9NkKwXgZjhqoVf7Urk99pew7fma68sVc1S'
    b'fX7VMRprOM1aN18xF81XvE7vjOmYS/jcTvCxio+r+FgyS/D4Ub9L4yUc/7vX/uGMOag11uq2ze+r1Q8JPbiAZuCF1mWv3fdjm92v'
    b'YQQtwzrFxiptP1xN1mwj8pN+FAIh2u0zbBafEHejxLI8Z4U4xJtbsfl7fsVBE076jpesVVrtbjeyNLjzr4rZHL729hevGst8pAZw'
    b'6saiYeVf5xbqZeWlPf8qgRpoB/yo74VJkFxj6xzBcfKofFt2m5UgPhsAF/hstg27s4uvtNg9s+EyB1JBjgGczOzoXra3fXzwlZHd'
    b'/iy7e8OcgshqFDStNd9r+lHsGFH3Ssz5sYhKaSnxVtq+4UWBN0czXLNUpodyyawuJQgEPqJqqczhVTpez1pzq7B0zYgb3Z7vmo1u'
    b'28QZ5dLSfLJWLdmVD7tBaJVKdpltZxj4JqriawZxpdu8BksQN4LY8NvtmKBGVQUyvEfI9LZ2ui42kGDh5vFVJW4HwMYLNsEiyhGs'
    b'Jkylb7SwqWHGMCqOEF7wiWSplqbQFnZq+hbIPiepY8CVt+G2gQUTP0ziSRrHTDsYjbYXx64JpG54sT/X86LENJpeonxH8gNsID57'
    b'AXNpQ/1a1l6Dc9G2iDN9E7vjAN8vR18/QKMbMe0oOG99UiqMV15hD0uV06dPLwjRqCTdt6/2uiHsFHht61UbOJIrFMbVlpgGmrAR'
    b'xLCf9bpt21MR6XSbfvu9qNsK2r4V9UPHCL1Ojg4T6fWk57Tgf+gk4cDNVf0Hb5x/47f/dPHcxQqsjGs1+FsJOr1+Aprzd78zzKDj'
    b'rYIaxuG41w4SeqId6+zCzd+Zdr3S6PaBaJoSWfGaLkFrMs60gqYT2G7VWoeHeJEgIgnjWlB3QPP2vTYNJlE/WYOxgW0L7qzA0QAh'
    b'C7jYrcKfCptuK3rMra5U4jmvEiPWHmxaaXcbXtt/q9sBfvCtFRiydS232u0yDBkaYhPrA0LzlIpLQeGtI5WRyI5CVQcO7CBMp7Ww'
    b'+Oovk968hX/LLfgf2gP16ubnjfeD1bXEByxoc6PRT7qtlpGseYnR8JLGGthXeGyD0gJDBvt6baPpt4AhQQUFYaPdbwKzGP5lP7oG'
    b'guM3jV7UbfYbSUVXYIDOG8kFHyjRtjpOWGAKtqvbqQDqtRB0cyXWD9qpIARBGULVrdJH1WWLba72p3NmEMd+8/3I99+MvLCxZnWK'
    b'XAmEHLgdx4j9EO5S5cuLb5+/+O4F3Swh27lsKuNBnWF/jEs1YD2w2QIWPkfdBvgc3QgME66jsd/41+qglwB/lw22kFESUKAaqFrL'
    b'94BcwA1r8Hqt2246bb8FSOAd111cny9BOy3nua7bD+Feg9BvSnNtmhr0yLvyFrsnueyXiBywLfC32LtepjGwcqEc4mAAacPimMag'
    b'AwE5r1U3ui2jVgMG9wnZulNree3Y50jX5UVxjPEMtI7f9ynXXUBRy1/AEaskThJNm3R5EPb9MwIWv0jG4VI9cP4Kmm51XbFINBfe'
    b'tf2mwhnoZ1p0HY68PmJ9UCRNKakKE1vMkYlARTUti8GTNJqbJJs9P4W89lJOfhuuDQkptxrYhQNyUXX5QdUDkrCB4ur4Vs+t9uD8'
    b'AE3RTdyT4xA4tZHS+ggsEsCFtzeD2C3B5fwosTyTg3olhklurVKpoJd80U8ssQ/qbERYkcl/PHfx3LvnNXpXGAhbSpdOArKPLt8m'
    b'Rx0NIfOoLf4OuMcum0b6dDP91z+Y6KDxxwJYdN/cFnlxAMeMTYBE4QQuMcwyh8pm5DQVonX86AC8vvSTUfrwMP38lrqAOXaAQ7b9'
    b'Esa5HZbSB7b4bHDVb1qv2XYZgZct5IFlmH/3cLw9Aq/dADyOH78wbcWtMtP7L4zjxw/Sg1vpPQhcvr45/moz23mBX9Knw/T+aLx9'
    b'6PBx2NbSb3VOv3VA7/hgJ7uzYRwf3MnuQjx07+D4h8Ps7giWKhQvm/K7WEorEZn0sz9lj/ezz5+k1zfT6/sVQeGBpvlN8wSNfoHu'
    b'DAwKiEOUnFe9DWTeTkWqX7yjJnhn4AaxUa6qFfXCvQUyEO4Ui6HJBZsmVSX7WmARiFo73ZBZtQnPIUbBIXt3GqydZr10zwCEVzd+'
    b'YPhOXov48b35PCG9cHoCqZxaElqSsGwiQzKuh9tjkOStSQYhQJIN0tFN4oRDeKM4pAqWZTPb2xIM9/Bp9vWhcXx0kO1viDGQhc0b'
    b'RrY5okDo9uYkZ0jeGKh2Ken2FGo4htf2ok7sFlyOhYLrpBw3u72VDXfEiSHAP368B7ha2klgFziCjSdkaFuFg+oWB6fe3jLS7/9q'
    b'pH850vgcKCSOYzFcSXU8+g+OQXZ3aGS795Ase/vpd4c5ydlsdhVfDo3x9rfHfx0Zxz8cpX9+KUhFISUgicTeHB0/v5E92BCEBsDp'
    b'J/+VPb2lQD1+9DJ9fMhiT/iYwCK/hOlOP/nlzLkNmCz2fPCAmgH4P961c82Co4XiAL7qjEsKbcfoQkQZ6S8IYqg7zU3Ql1Gw4rsk'
    b'UVx5nmAiUOYUM1FWdLTE1WKTCu45cQqgjX42j0tfF3giA7mInv6Wr2/76GLEl1zpSSkuEOyFrg83w7TwNBxyQiGxoMBlDMZU6QV/'
    b'FUh/kV4sV8TRliuttpdYBfvNlqPdJu+jAz4o2Fg2alfdIt/OMt4Ylbs8PgEi+1ffbVlTABb9jytAI9+tmdnOMPv+pekA625k3xym'
    b'XxzAc7Y9THdHOF6vKTke3Gr+dbuOFnB/CNcEy++8gGlG+vFdXMa/3ATxerSZPTjCsdF+ev/opGFYWq8h6F+8nnsIdDmCk/D2yex+'
    b'8jB7MGSmjPCHseMnD7Pb/4kyAQdI//ww291CRYecAW/HN7bAmKP8cNlhCkW3sWB3N27MUGsrwJWXdPOHlxeSh0Imi6s3ctKI3+TA'
    b'BMMEYRJ1XTwa89b46QQMVMRgsIlO33+bfnFEH/ANpX17NA096fF81PffB20bgQmbadSiCcMkTnEqYoaMhY1+bClTNaaVO2GcBgvz'
    b'73h0W7NePCvqRe0A1AZTK0skm8t0PYtSTicdcqKUdPa4ygQLtAPsypwyccPgD3Hlu4D02xk6MCQhswn0Fd/n+4DbhZx/+yGyA0wR'
    b'aIIz8tb58+Yy/gW2AZftnd++B5xlkuv5xS1A5WO8JKackX24m6XrZvxAhHc3TzaXEwdmBmIHuRNtwmdfkQtHx0+fboyHB0Z28D/0'
    b'avuGZmYeIlk4X8MSlUCKcZokDqMNOQu7n57s703DRjojih/yExFkensahoI2Un3PxJS5w0yeLI3FTHEhhzoVyfbDPYJowe3rtpaw'
    b'3wcF82L67S2abDp48PK+R8KeH2wwuA/+SJ7Io+e6Cz0jM9dgyad3KFVhsTDsQj+caaUpd+HKeTyXYXCfWXnBRzR7SfFL7K43k0Ut'
    b'zDGdqLVoprs76Rf74y8fpntw6P3x56CnO+0eSYDpNMJwkURjoIFseGEzaHoJ2MGazMVVKhNZGsodSq2EWoqdBMJk/ERdEgmcMdrl'
    b'MYAzHSZ3IU6GyXODdQpTYSoE1sU0qKXEG8vm+NMv2LkNvOm7h+gegosGos8IV8tTRnYxsdhamPPgj+6frPhx4uYUQn3aWnCMK91I'
    b'H88fRUy3gDN5VUfhll4X9ITFkuFk1ydMDCb6FNCCOh3MKrQWkDS0TOohdISurF3TlDzCqFDekK9Da3eaWbuEnnVFD+tdc7x9B7hd'
    b'2Ne97fH2jnRuD7G4N749Qg8+29sAgeERcQqShjbuT3tC6YF05rKY/l6RPlXD7g1B/TCzODTOLggh3x5m99CrTh/c4IKNzjifzZcz'
    b'm8/8gvHX03WzAZftF09IVEFW6mgpKM0XJadTIR8w5Zvdbtv3QrCoamwLRBQv9KAXi1Oc25QYGUtkTF2eUXcmNxK9dhntzgy+p62b'
    b'Hmyrh0IFrHNT2MRDndJOQ8J7CgJafRe2TyGOIGxh7mQUQW/kQX40eNG2GhRPx/LQrosSOONscIBw+ukikJSlgpywf8ISMvbh/F2M'
    b'q4vhJvJ69vuPOefxqC59dAtdGTQ4//bxeLSRh5IoY9KWjj97AsYGpCd7cTA1ThX/TGmIUV5lIMozOSQSaFnZoblNRSm7vi92Ro/8'
    b'+hOWJ7D4vFZvDsD1WE6JXB/MDTx7kX12A6T3+BGI2fZuNjyYJkUT98LIPj28pMvXlkqnIz9X0st9DDUKn+aXHD/+FpQLif+UGB2N'
    b'9bQYfYKwP2LwycoLjcXZgZTPvQNSgYegDCllc3MkIpT7hzANkDpM955MJ9uA10nB57En/UUerMMFxppKYupBLv3bM7RbTJUzm1Jd'
    b'WDYN6/jxk/TLOzYYOHMi9VlaagaXq0vNpCoroEvz8G2p2awuxeCfhqvwhram2icbMZbiDlxi9eyCUWKCoORBaR69VgvJpaW456lF'
    b'WtCvZhXFZGcPMS9BdHeNlsK0KuDQxD+AW0l3TDlHhfEVEGTAvq2AJFMZY0WbGU0zG/6Qfn6fjNE3B3B/aKBYmGU6pCYmJ2JKBl17'
    b'PovsNh2p2ZaoyJRBrKoSfik1disO411jntxVfEYhtR2UrXy41SPZp+EFhYZ13anwLwdNP2z4LiuPm6zKBSH136OMisDx+fD4yRZF'
    b'9SwJzO2vMLIsCD5MPxehJtGFZBlcwmVT+l3U31AzBQlMGZBtg7IAzLPr+wBUJOUdU1Mm+Xs2nK8/u2DWHeqWMCfS1Oo5ON7grOpZ'
    b'89JSr5q7a+IIMueNzu3Rvew5nPjRCEOPR9vkN3zyMPvmu/H2d7pLQR7Ehow1dx+OR8Ns51sUejwnCO2XlHQAFMd3bo2//MPxs708'
    b'BFma71VL+hWxuueFk3niBJvhTM/TOhOJU1JmZn3a7rHgD/5VvTuKg+5s6HoLL+/HMp0kFN//s4E3BIECqNB0a3Qyw3AGKG5VTOnC'
    b'0IxgERglpyfCUzkZb0XlwBwg3p5gLZ49YGb47pEArLPT8cHHgpGYfGBCbPd+wbqgV3rwL0yklH1FNpdOCZoFGAPQIBAFN1OJ8DmK'
    b'xz+gzLHgcdZenPpwKZ/+QQJiCPAU1+0tJNlUL1wlvSIGKlYaE4sWBqZYHaFwFsVDmbPUYGpE2wXPt+31ekG4KkKt1ajb78WO4UdR'
    b'NyoEtD02J+ZNeO+AkAg81Ko0dgGhvqCi9Lsr2AVY8cMkCvyYg1djEmXlOuslG+A6BKB5g2pHHPPYCx1j9pS0q8TcCyKXL5YdBGcK'
    b'wMXxKmtebOEKgCjHYj+hMYcj6STh4mkn6cGfFj614GmggpQrV/lKGwlTL5dnlGH4TWLtVi5lW1l2XcSGWGOu0dXU0ZPvof/ZA2vE'
    b'v/TwS5g32mhxL1835wkAmIdZQQgr6DfOWR4+e/gMr/KDeBwNUGxzK/kz68zhXxeUVwt1W/RHFPltpR+0m9Z6njphsQM9yXBhUEyj'
    b'dPtRw9c6WnmiwjF6a92kq3e7FmsWmr7ltfJzmHsnPhbtr0Ljs81kcZ3iDJpttdxqqwI3SNVA+CzUN+ggbwL6inCIw000TdXgUx4d'
    b'e1OataBeLzY0kagAuHVgtVodeQ3+tui5hc96dodX3pXta1Qn+HwfVfhfjsBVGo+2UcsfboJ+Gd/eBMXCfQGedwHEIge26yZeG5nb'
    b'v5rAB+EJzJ3jp2SusN2jG73tNdbk4QpZDlZsAbTyVaIPy6H227Ne0NZec3pwCvHXkr4kT0GzWCOBG4FZfLNlw5KQlw0z6VFBrxWa'
    b'2JmnvWqxV0loFgEyegJMxmNKd8SZ3H7iDZFYV3r9eI164fhCBXuHN9Au6txHNP9QspzahlH7sG4P9Gw+O9mkRhTNGKizRPOG4AVS'
    b'WgKdWddqTyjLuN/peBGSU8BZlXDU2XxehQArek15A1uVXd57Icg+DQQhI2dKyk3EVINCUTHxEpKQwQwzRDf00+wQwaK7LKoF6wPH'
    b'+DBvvldJ1V2J/eiyj0JPEJkciUIOV4hwmUJ/F03WZDVlPVwUQHkw6PAW8UXeKS5e24OcOgKQFmxRb4HALAblLnpH+ECrJ3fgzSXK'
    b'5F5xcqg3SORbXACP2S3uMU+bC8DaFAF5nm+qAbzie5d+xdut8rVLYh/ul7jKtGWU60UU5EJDINlQd7aLwzwcpciceJd874p3zTVN'
    b'RDwBBsxrzihsHOZEIjf8Nfae8rdkkvljq+cY4Zue8q6XvwsLCoflAy9iGhD+JG5OeGovk1zFBBGrX7lWp7Se5DjuH1mXSR9fxmIn'
    b'35RzZFBXaszi2GhFc7LmjAnKtIAadVqovwSh8GvKTzrIf5ZZGXTxt4cszbsjIpSP73J/nJ0k3dri/nj6+MX0NhY167P4/0XkztHx'
    b'YV4QPORJPD3ZbOc7/tT90gc3WA4RHX3m1LM81jD75hY6+nndEHOKu5snJ5qkRcI24diVv6goXOvpuiMUFytR/+2ZWZ41eUGZvKA0'
    b'WjLGn80MAgssgB9pRUISA1b0G20oUZQI9A++olrj40NcmBcjQT54znL/JnzP5UOm/7QWgGk3pF6Qgp/WkTR7J56rVNr28pMUkWJT'
    b'Tyh9yHpsoTCRKxesVj3a5OkSrcmBp2rS+3uMoNTOwRpdF06f/qVQgnCxv3DEsY4fbQDbzVqSq1BcpF2LOc1kRF54CYtSP1rplPUu'
    b'vQVY1hVr5mRrRPpgd7w7At2aW4Ji60Nu+etODqqYPcK07Y8AOzUbWl4tnA0NlO5PQ23KKT/7U/b825mgiojxwqduuyBa9JuUkxL9'
    b'o+SH1Fg1UXiKdYwkZHFQe6V2iZrFURBiOUJwwW0dAKyJpC/9lgZ/Y8NbvMDrxh/alCZbvrDdSyaBxY+HgAbkcJv/u3GLi2gh/cUO'
    b'+nYhS8pG84SozIWhyjRA12b3sPEpJz0V8afMJXUDNzu6pee9MIXEND9KD+htVVEINXNnG9RUurVjlETrbbmEon9XJLSMc7+ibmCl'
    b'/RJUyHBv/Pu7lK9W0BvJ5qYhx38yoyMTXDwrJ+pWLJ0KYRvbFEyiWcisYafWeHRk1p2ccWQyTycIP+gU1ARd7aJoM3eDmPGNKPKu'
    b'Yet9R/R5O4ZV4wHGZWJHrQ3cdi7z4IDxIf+2fJkFBjS4SNyhvGKhgPKuwDMM9Pv4SzTBMMm1nq8mTXf20JN4PMxT62hav94HW/tp'
    b'en+Eh9ZTp9szEqMqPLNAUsyCSr3EtDBOkcqFD9WdnIBTMqITKLNldM2FFPpomO0+VBisqBXJFynoNtyCcZDShzO+SVwMtKXH6+Sk'
    b'5JV/NG7j7cP0+nPFLwIvDNZSfWznr1MS6poxoDiFOKYQdYmfJ9tcn2GIRopriipTg2tNm2GfpIzVGKDY+RAAxJVQdVSk4wNajjDK'
    b'/R2IyMowHC5NbrJcEkUyq1SGKST0BqiK7OieLQtki6WS5hVOgTP5k1TGzvZUTchR6+CPFWW1SBlDbfjsKP3358gj2fAFiDFARp5H'
    b'y3VDyVKPr2+kfz6QLLaRz2ZO8Iv0wSblsK8/THe3JhVjqSxclXKJdB+6g6jbp+koyYInayvVZUaPKtu+w7Cf5jsrE9BFFbwkhUeh'
    b'w09z/UcKRF2m5DiZjueb2fMjUtH/Dd++AnUhbpD1CO5ghfjGBvWhgpHfHonWOdmOSz5uLmiAR3pvgxWVtwx+AxR8jNIvRtzp+9sz'
    b'oQPA08yefZttv6QA4fuXhDn23rL6NS9xPPijWM6qcLNkUSZd/atep9cG6QPujNmvSYu/e1ZLo+D540QSLEx3Tv6GK2jGrsLwxTQ6'
    b'5gQLP1mvCcGnBVg+IvXCmeQ0iTWzA0zjT6Sk+BlchA0Wrt/wRVobfxy6hD8HXfYWV6bkUwpbT3guHDI1rJdZLV64N+KVMGZq4CmV'
    b'i5g0KwSjivGs2YUYzJHICP9QtEbKdkaFNoOJpgCmN+iCmQ4VmvSnCStzI5AEshCI3tGEAM9PlTPN+LEdRN2Y/xZL9S9ZDY+JsiyB'
    b'ca+KWofJCaMiJ7WhF6riKHgvb2qN1qqeU6rK1IHyA4TdBxRi7w3RYUvv3Z1RFNaLMbystsjCogovssmyvhiXxTbdny0rrkpZVeZl'
    b'KZI1zDw7mKAGqaDfahZVOmiATTg7KC5lUQsXtWjRFWzsQF9EVftykSz7GUqF5C0vptrHOpVjcMrApkLe/wFQSwMEFAAAAAgAAAAh'
    b'XHdW6tjIFgAAtjsAABMAAABhbmFseXNpcy1leHBsYWluLmpzlVttbxtHkv6+v6Iziw3J5YiSkyxwJ4s0dnNOENzmBfZhvxCEMSKH'
    b'0lwoDndmKEXrNSDbjKG15Yv8QptOJEW6yJEdaHcZm7ZlRMEB+Sl33zjD/3BV1d0z3UPKTr7Iw5nu6urqenmqqp3N5lixxC7+ijGj'
    b'7dvMDzynGhin4XfVbfoBs/2q1bJZkS1bjbaNY8/DkOZCln7nCp7dalhVOztdfnOuZGQq0wsmqy7iuCwSBbJvGrPGm9ZS67RhGnP4'
    b'3AjwsYSPC/iYMTLw+Oe2S+8z+P7Xb//raQOmX8qVq4uV3OlfwXO93awGjttkfsOp2dnACRq2iVwGdjPwc4wv59lB22uyzJxv89E1'
    b'K7CmHGuKZhWNTJ4m5jNGaW7x7VL8c26afkly+EJQKGVQGpc0FgJrvmFnG9a83UAWGu2lpm8yz10Z54OGMssDFmg8skAPxEKwaFs1'
    b'+MejtYlOYclqZavFEkxdZH7VbQHX8MnAEchWsFjK5Ar/6TrNbCaTy9NqjOEHr4RfOcF5t7YKM5AlIpgtc24LhULVbjT8So5W8ErK'
    b'KjAYVxHc8ZUkfdAHnEa0lmlqDT4u07CaxhDnJP2G+IF/URqTJLpkW37bs5dQ+Fnfbvqud67dNOu2BXK0pVS5Tl4Ub32z5bm1djXw'
    b'L4GCrjjNmrtSOPf+2xfOn/3o/MfnTitTuGxhlJxaqMPwD5o1+7NsvViqFz61V4vFoviKv3Lq9AXPbbd8mF4uV8xypWKy+dU/cYNg'
    b'TXuFfQhSERNi3gtODVZxvbNWdTGbdWqmAyK/KMTJyXrWChCQmyg7tUqZM1o5LcY5dZZ946P20rztFRz/PafpBHYWpuVyQsNOawSF'
    b'kTI+AwcWAvc95zO7ln07l9PHBl4bjr6oMExvyk68ON91mV5XCq22vyisXuNOSKKwaPnic05Kp+DbAX9nCsHFU+WIBTkip63jiIGX'
    b'tGPwFy3PruExgBoLChU4yUYAm82WTThSp2qTbovHgr1se6tZ2kmxRP8UGnZzIVjM5QQnBdh9ALMt06oCj/PmfBUJzFfLpypi7JSl'
    b'/GB//SuDjzPqxxn1ozU1r3HtAgsNq4WiJv7BZ8J529ms314yNabhRV78TNYzZwQ14VIu8mMxOTFTUL8Um9T0NPt3226BXlreVLAI'
    b'ur7oNmpo4/DIao4fgPtuOzB9Hh0oCKjJQE0ZeA7mL1mNhg08f/jHT8SMguZ68ZU4L2GSqAP0AsxnBrcvf5ySKqpHDG0v9GquMDMz'
    b'c4qd4b9AYc9+1nKb4AgcqwFqy2YlAaHVctgnnl11fGAr+7scV27dpdieB9b3GYQe2FLWA28Cm4dotfpBzVxyfB9I6n4FnSWckids'
    b'l9ymsNvsRXiwqkHbasx6iqmAB7Jr9AYf8IVPv7js4PelnKYLK57bXMA10C8LxYXnYgn+EIk3ikV85EvlhG5a5jzwIPT1QytYLFjz'
    b'ftYq+FPEizzj3FT8bX7sG2km7KvQcKtWw37XXWqB/sBAp6azaAuJoZkRu+QqEy4Fa2b62xvKx9go/+C6DdtqagtgRAbich2SM1Eo'
    b'c7CRjY8JXxN/pth7ssQZMVbx+n/64PwHH39UiN0pn1wBc7N8t5mbNaJ7t0a31w2TazF+9nOmFPwZI3y+Hn79NyMeV9G4XrK8T20P'
    b'jZjP1oTLBzZslB6w3rRIAYssE373KLx5FG2vsahzHHW22FvvDPtb4d4W46uxaHczWu+FD49ZeLA/POoPn+6yTJ4vls/AVxZtD6Kr'
    b'l+Fv+HjAhk9+DJ8OaPjVz8Mb6+GN/QLLnI4tUWMLLTKncpQvEkN3dsWyw/4am0kWiO4NkEW+/ej+ZvhFBwZ2wudrYl0cH315FO4e'
    b'RdefidXF4nYD0GNqqWt3opdyoygC2F60v4b839hXOAiv/CPq9mDjJot2euF3P4jVRt2Yl3iywuz99TEmhI05weL7VssvCiMv4AuE'
    b'aahuga29dtuBOtVqWN6SX8zwwxr2b8NCLHy5rvCRyWflAoV6Kx8/B00AOnC2LNq/BYPUMRKiwVcTqUUvj5BudP9aeP2uTloyidPi'
    b'5xRpdQy+hpNSzie8cjgmF+FtOXA2RjfWwm/7cABbtG6PjTY2o92uOBHA43MtgHbqWQKAayVQMIsGLOPdGYGFDUGEHxOx1F8bvtyI'
    b'vtoNb/ZY1NuHAWJNwywb0Y2t0f1e/MIYPlmLrhzCPsACjuE3N5yYJ/mbr2JUTOQhl4BT5HnYv4zrhA+B7NbuqNcFLlCfuWx0zqKd'
    b'h2kG16MdaVG0XYg7SJVOipjl5OjIaDfiDDVFpJkKKEexcaUSQpwQp+rg0VzPz15ccmuA0BPw6yxZC/Y5NW5d0gNW3fHgb5HRxIKz'
    b'1IJoYTWrNuARkzWtJbsovCQNLBCwz5msDShS/4JvNG93AsjAtU4A6khnUhyJYQ8wxT8DQHkPYAabt6qfssAl4FFvw4vAJqS+CLtg'
    b'K4sAS5quXK4moK1brbY9nzlNNu+C9lUblu9zjBL7aRtBgp8EGFBR8QSYCg61PGMCtsKgQ0EcUJeG2NWo7+RkHHPUYTL4g3+lRz1+'
    b'lhdct+abNbsO+aNfIZERS1oMBPutBoRlxcCJKwlQkRPWNu6qYD4t90tnN9wVEPa/0dLnMaABIQIPS5CzAbiWTKE0NJoxsNE33W5a'
    b'y65To1z3VSzF00vFMRYm8Rl4Vs1263Ugqi5xhmXIM/MYmslLdjkB8ooUI8Fp3AKvs7MXbR2Hu/sUQfsPKJy8OAq/eYnej/tfinXP'
    b'tqJrG0BOWYpooV8VXiTcWOPxh4Wbj6WXZbPS4MknkE8L7+wnDkNEXRkKe2r0EwGZc8FjY3jtNkTExKuwUa8T7RymPBksBbtg4DYp'
    b'HOI+12Gx6GCNjR50o+2jURforvfw/QmhkhzHR+AoQL4Xa8EsuOE++NfwSi88HBgm8+qzRrizFd7cH31xGO4Cmf3R9SP4sNRozRqQ'
    b'JBiXysnhErWKSv8vtue+2w74ASoGpCIULU23sAhVVOedYUaMWbY4LlFR0JUBylcLPkZ8HLrKGNH2MWIZHd/c2Ae64mTCg43R5WMS'
    b'PyK2BJo9h7hxCHSZocG26AGc38EOSjzqXh9nRK9AkF9T3RJ66HyGYazl/mmmQj/RG8NDtNcffj8QQYzCkRY0EZpFT+LvY77hHMHe'
    b'tDAz2gYIAL4KZIJ4v+iEe9swvjvqDkwpLy5DRCw89lTdNsQDQCp57Xe9lUsbo7ABsEcAwVxco3uqfsanxyWWz7zKygUkku40zzFW'
    b'zB13ROPjZUjW0BNH1SeZitX0V2yvmJmrNXjYKRqONdVyHdinUZqrOcvwJyhF3xxHX4LBP10D8c5Nw5u5Wq005weYLQEYEGf+0ws2'
    b'+vwmNyfE+9IOqe4ox8Yowm9ZTWXRlcVVA3EJoBwkhNDp223pdi4fh98eMvJDEsSCWsOPHQQq2x0WdjdMXe1RBGM6Dxshz3X9Ybj7'
    b'kHwNR02jy4fDJxssvPcI04W9DRX7IJ8l2HQN/4BAlC3E8untR/1HLPoK4NPRBPmQB1Ck8Jq9i6Pkuk7TUizA30Ypo+MSrPDKirZf'
    b'LPF/E0CrxkH+DZT4f9fuZPL8i/WZ9kUYLNonmD3ZCoDC7Q1tUc9qApTj9QUOrTjQ4FQIbJSdM4Z2LJiJqtZmmBqnpL0Zk29HEMrp'
    b'OSutiksK5C9iX5LdcN8B7j7qPRKrAPyW65sKjE1rcHxALDraAxsWuRIPQUlgFiXEuJilGqEAlWp6JBhKOJHRWmRiwOiDu4qB5rOC'
    b'yJkM4zp6m426PYxfBxvcxxBe16Iy2MDw2WH4vAMj4cRgtUG4+0yhOiuK1krOI5IczQFTHOfmLpJ7LgoWPrkbbXUwy+HrQPoSC0lK'
    b'KE58CHR8DV9Aw+A53LgDz5DgxBqjZRMYn4HUS26i33eiL/u0hd0OlxEEtGsbFPM/vxEdADjY2QR3gGkOxKjwZWf4bFPztmOHjqIa'
    b'dR8Nf+hJtSCm4cCS78IThAf/BSgFkye5NORQN6i4MXz6KNzZTKdFWikXEd/ZZVBLyFcUDdUQjggSt9ckjBHJF3gQ8B7AxhlNRyFG'
    b'40QOuUA3RFg98+o4C5SkchxswNnzsMpSR91BlZgowaTEQ7UdoQt4PkKOCNC+fDzqPlaFoR6qZvUkaynhK/9AuloujHtLjJEXo8ah'
    b'NJWOYhtNMtvXhcaEchoDx8SoCEQGtUmnMrEgAwtI6J6yJNLip8/AGoSxJ1gVd93ZJw/1/HF0AKHqiw4wRXZ2cEDvu12IRhhdR+AH'
    b'lF3x87vxUs6E0xv2O6jWZFNyJtfeB1G3Q9gvfkdlgwGinW/7oLzHyB0K/sY+2VkaQ0u3JBBanEQoZiQcGbEB64dP5XJAfi/q7BJr'
    b'QP7wmGmlDwIhkGPs9QFuRd1jJg2uQ47rFcB+3MZQ7/0J5YECGFvVzs6Yb+coCtWT0mtdFgnqkAI2Auv3n8QNpHdSwSWhl5gvutJ7'
    b'+4oJRP2j4dNdMJhUYgLa3n8cPulq9qsBGakdXWlRKGYBZuhcpNXiSxJ8/+7wfxB5DfTcKRW5kn6pDGDCe9H8RwIhxVY9iP1eR8dI'
    b'BJq+e4Q+6pfCpAlxhQsMlETIYPTF34YvMOXphv011NVhfxM8O0XlshgOwSM9LPv7T3LK0IpJKqBFEF7P2sd6Fu4FXDbEE0we7/TR'
    b'E4Y3HomjQ0HeP4z2b8aOLs5eQ4jUV7cFiFPVsieTbDLw2D468nAgieV+VSh3yilq+mVh3R5US1bBCp694LjNs3VRLmlYQTZnspZt'
    b'fVpUgRnNgw8ONneL9KtAzx/XszhY78cs2lT7AJlixDbw9L4chDf7GJnBS+z0jEqZqNcbrutlidA0mALmZ/sdcHMw88Fx9N2PLLy8'
    b'jZPohwRWmO88WYdAjF/Qxxy97iORqZRpnd+8oyXTgdMAuMo3xMEj4UaRHtA9BrxckHXyp8D/A2mEOdH9v3OcvKwYcj5jMD9YxfFT'
    b'Uw7eePCdYHUW5qKAAAIXTuUL//K73y5P0+9Z+I1zSiqVt3Ix3FZ6/bqDgINTfAMkl/88IhyS2FYftPAW2fhWB1ANLz7L0Atx86CD'
    b'2nPqLSyZczSA2G59l/sFeHn3MVqc1pFQLJ6Od9zkCQLyWZq5K1mxsKxMHiWgNNEpsApWUqYOQele2h9rCZCSxtBZGtq1EJnV067F'
    b'0aFHiG2cwi0PfQZdXAESeAaU5sQoYrS9SyYOnvju3aQkhE5KBBohV7D50a0tBGybWCOHePNInAKVNdQY9CozdWp/JP6D1RZEexaX'
    b'qovFoiFL3AaoVPwB1Cnr1PCGUEZsOZN3aqkeN8+2TVsAxFkNLuZ5XpPXG7xK3ZyzZPK4J1u9+SRg5Uk1L42X4hvOkhNMqMRjlrHs'
    b'2Cum2w58YOKDmp8qxVfbngd5WFEtf5jMDUABxTvfhpE1y1v9fW3ZAbqrJmtC8lakMQWsfesFYnJzRUG3ELTy8rHeNHmFNfnYTD62'
    b'JpWZi7gS0JhKyJmy2UWf6sknncIKqD+w9p7lNIpqYpwu6ca3MC6QUxovlp9YLy6eSIrnxW+M02Jvvsn8UlHhTa8dYyMWTqrqLtlJ'
    b'a/SNuOYOs/neSzPyEJkcX8ykiqwdQuHP+xiE47RWORUqb6FxvThCnLe3FfXWsIkbA+3JtSZEMTfvntRNvcT7qci25Hoyrykm1Yq4'
    b'UhGjcI6r7ezJTiv4es7YmcwJnBLqSApjMF0vjs3KiRC7xDgCQj1RDtVQmPQZEzY295qNIegaQB7L0suhmxY1GboOQdzHndIO5iPg'
    b'91DQUijxWLl2ThMPNqyf7r/qMPgaP5tjmSYAWkTUFANJ0ZB4zNvtv2A/J7CWZiYxZfDC5Cqo8ntrU+8gxP0RLScUC1Lfnxe/X12w'
    b'VZJBUW7hcYaSFJk9U0Vg+zi8IrKpVNs0KfqyCXzKVIDWjlM4FeMrwiegScaqXj9QbLbe5Br+YG1Mo9RRky17/ATUi148OBTxRuB5'
    b'O8gmwUK/D8Zfk0tN3RYUjk+0H8VAulkHEZK83rhfndw1c5p/sGpFGbcKdVhsSsQUk39/Hw47GdACZDJF55+4UF6Csv12IyhiZwsh'
    b'ZdwKp25H9wEIRNS7SFee3EfgcWUrVRVMH3fileUefecvdmJVonzJl1bkhWosqofazCllTC5u2WnV07ErI1iwlb252AhOuFjCdFlo'
    b'+waVu0clAK05k8mr/PFabZ5vaFxxfmZvATDv8GlnrGieKh9dOQz31mj7u5f5pZon4H4Qn5KDVrsCElInGS5kf9jomVgX/eWdCS4n'
    b'nl0O4uMQPmEt8TuxPor+TWyzUpG5xSb1nkxeOY9JZf8JnQek0NkVdYdxIfL+K0QLzjTmsuKmx7VdzHJ/vAshgqp6X3WiazdlDs0l'
    b'CHuKuusqTP6ZohJK10uORdwQowT8GWTYyAhvwcWM8VO9uq5XSmAspKtxNYQmk/0BcayXUnyBXIV3+CgTEM1s4dopGdD28NpeCp3C'
    b'u4t29dOivFz0CpcgSt5KMUKM1vcR10Li0nhcx7sjajWQHaVi0FhhXiib6oYwZxx1/x5+9xidGUQjrAFiFjrGbA+FlAQvqlc9Ie2I'
    b'Pt9Qa7/iMleH1+IHUvrnP/z4P86SaR1sKK1rKh5B5Dk6OVHUCkIx32Pu5oilLlCpvQa9aZRqKlXMchxqy8YYacM8ya+aynMFi1AT'
    b'6uSGqV9+EStVsFbQQm0HJkgKD46GgzVZ+KSuGR2rWvbXJZ1I9HoPi7SgreHTI3kxcG+g112F2Ln8wn9i8JY9T0rcB2tRv0+nmtzI'
    b'+O/Pw4c9CWFJCSSQfUWJ1WoHLqSkkOB50gImuAwqi/6ARQJe3gNoNHy5cWZig42fSOxA/m8Nsonj4ffgjq9uR1f60faxcmkFFTLV'
    b'XZDaIlyLqFRQ24jsnaf3aOz7WEngfQoQxO19M+3t0GGoPQ3Z5ul2o+dd7oewFAsacKKvOrHnEftdah8I/KjuGr397sNJ3iwuiKxT'
    b'YZ98G0k5LYmJ9WSI7jhodwz8RVtU/BXxj1wsv1aDNzwgtZJ6RpUi8ki6tKg+nc4dh/3LeC0RyBHd14pDBCkOdTVxoLtXNUDmFvGl'
    b'GKonisoabuOyLoyxZA3dHdrSoVBzSlq1awEICETWSNkK49yNdZMAYIRfy0MKN3tJB5iaKIjDk37FPV4iv77/0wssB3a+H/W6P72I'
    b'BusgNH444i7O0w5FJVFZjvcxZ7FFz64XjcUgaPmz09MrKyuFgGBxveGuFFxvYToAq/Qcq+FPL9hN27MCZ9meVkz118Gi49UuiHbg'
    b'BavpLlmN1Qs8K6R6VWB5C3ZQNC7MN6zmpwZA0UbRaLpuC+mxpgsc2JAoeBDCISUBBQ5vwsEMRp0+uS7RE4PIcXUTxBuDCeyPzk1b'
    b'pXFHEiC/xUldUMpgKavh/ZABGHO4KRyI3poX+Z96fWJCbEkunkh16bGx27vh3T62WOR93LLOE13Ypd/JBV2O2dDmnmNrIq1veuDJ'
    b'CGvi5DLiSv6EG2I5U621TMeXgMTtBzVdm1YT2EzFVFfjnkAvBHhuu1nLnpqZ+a0owdGZn7OrVgOTiN+IYxRbkjyKsQl/orQ2gTlR'
    b'WRvjLBUVeQBN2n+iv7S+JeG5dLEDsAEz1RtWLqn1v6IXky609TZlIptcMJw4WSZBP6cRrKXDpDDb/BZE6sa0vL0Y1wjG7m2+8sKm'
    b'6CmOudbRVYijA8JwQtVOur6ZviCfhMpb1FWkgoOguxbHz53N8BsIr10ZOcBb0c2qVPlDNeWTqtcJTM4rXihPNp9UoZP/ynIW7947'
    b'zeJFcTXc5HVpGHoph//P8P8BUEsDBBQAAAAIAAAAIVyNuRb82AUAAPIRAAAMAAAAYW5hbHlzaXMuY3NzpVfbjuMoEH1vaf/BUjRS'
    b'sh1nbMe5YWm1/7HaB2xwghobC0jS2aj/fQvjC770TI/mxYlxURSnDqeKRSEI5T4uMX8oprzni+f5PsO+vHKKFlG2TXdB0g5mD1yi'
    b'xSkglOJuEBcplWiR79LT6dCN3pjgVKNFdkxPeWSGM8GFRDcsl2BQvq2Sl4+XDVjmrCSsPHuXaO2+VvUbvTFCy4x6l239XglWauX8'
    b'9QjxngWWZ1aiYOjweReS+Kmk+A29UVr5mPNE3KjMubj7d4krhMvH/UIlHUwEFAhTFccPdJaMJGcwDIPqfeQdtlSw0r8zoi8oSCqh'
    b'mGaiRJJyrNmNJhUmxhJlHBfVMtxX7+tws7/d1xH8XXnOcLSJYHgbwbBBKoW4AdKweveU4Ix4DWg2K6vEfvclJuyq0LF6T1KcvZ2l'
    b'uJYELYIsjKMgsbnJMlpq1M03CeyBx5kWEnY7a2oTuLKmnBVMf2ZZE6AxLDArx/DBw9e0gBFNfWDBtSgVAugK/L4Mj4HZf/Rt5TUj'
    b'wTrM5aoG3UWowwdzdi59Bg4VUhpLPWaR98xFqX3F/qOth0MN/c5AHxsfnJXUv1B2vmgUbuIENqoBUFXhzCTM3wTxjhZJ7eduzfZw'
    b'DCyDF5TkuzxLNH3XlkUp5hg4agPBpbpTCZx0uNFMJHu6zYNkEt6uDs9sMTxOw9vtrOOG718BV9KKYr2M1gNMLahBS7yogbWGZLDE'
    b'Xx5ht8EOpp9fa5OGiZzm+nO6NufAWv10caK950AqWsKtHOA2x3icnyAYp9W61Y+KKm8cPuJYaT+7ME5mV3Qo7ehMuxMtKrRtBaH/'
    b'rrQURhmadOdhvgeeDKPa7pxthJvgON7HIZi4LUC4Oq9w1E/klNwvcARqxlJUCkND6wa2wDD8lteCSpYhjdMrx9K8K+v4fnn0JEq5'
    b'yN4Sq5/1tiAfLV2zHRB2P0YV2Lhoy4VvdKeXXy/wDv309AgHJXatK3ym6ILVcpFhRTtt/0dUtPx35S2GtWg9N9M96oRqzLjqpg+c'
    b'rgeKXs8d2TvfAUG9nLFZ9UCVoqTjvQwjAGKpawFYPMazZoJuQasxP41rS+fHHr+cAVUhuXAIOnBPGSHEpRLw8ScHYp9kV6lgdk0t'
    b'KmfXRAieb0bA5g/h/KSLKas98fN83iwX2VVBZVEs5dR7iqs2EaJoqhztkW9MfJHnCtqJ7tB1fYEpw7+piKbAeJEpo13trdPyqaA5'
    b'qTNClriyEJoD9DIKEphBM9MczIiq0+G4lcsUheQTHRyXryaeVGgtCrSfYDRqpa58+C56cckiEpHcpZXZznw96ub/+TpaoHqtBvw+'
    b'TCKaC2FQJoxQgjI2ymISBOoycsLZK2eDhaZbxxMe2xaoLt6EZkLiummDzolKs0/7pXv9nHgjsTdal2cjGxBfw3Ob7zAIvrWtG0zi'
    b'uFLQATR/Jio7zsEXxb1f+jJEWJOuWjc86em9iOJtHB/t1uv+CpkkJHCmNcswb8YA4a6nBXYarffM7zgv+kIxgWeHDd4ZuRqU78Oo'
    b'7O2OEy+pII/ay8iua8MiwPwwP4v0jD6RI92Pc2crqhsQ1OGmX2Cc/lKXFbeaYvrTdWx6e6srRpGnAt5Q+tADZ1eEUg7y4DTy8pzi'
    b'ZRjG69N+HR726/bmBF7gpvGARfo+Y9v2ozZTRiaorAFGuyDwQsj196iRsUKUAmT874IShpe9Hh3j0FxLjKD+Wmn8nS5/MEuKu0L4'
    b'qoUHHxPrw//sIvDx1Tin15ImFeqXXLR9fR2yjQ1FdgMQNwq/b7/srusBXF9h7ytqLjmK8ry94/QJw+9dwgI3YXaP83kweBogj0bG'
    b'BlF2ulvLjBceeou+xjqpCGuNnYlmHw2i6fow9+ry4+DsHdub9OrTq0YwvFMEyVeqtlulf4jDdgaCRskdUY7mrGZE11XMuFfMweIG'
    b'mjY7HbSVpDmVypeUXDNK4NzWlaoUvv1iVlg9XS9PXLLC1jMQEwpa4W3Co/KoaYyhk/r4ePnj5X9QSwMEFAAAAAgAAAAhXHUybk0+'
    b'CgAATxgAAAsAAABhbmFseXNpcy5qc6VYbW8bxxH+HqD/YX1AwmNJn/z2SZZkOK3bGHXsQEoLFAJRnHhL8ZLjHXt3lMzaAhSbMWTJ'
    b'gmVDsmiHdOVW8kthpIwk2xSqtP+lH3nL/9CZ3b03ihISFLCpvd1525nZmWdXVbNkfILc+ogQpeZR4vmuWfSVi/BddGzPJ17VMn2P'
    b'jJNbrm4bTmVUCVZes6UWe95g7aaSJ17d82lF983iqNLba/TvvcNJ34WZkkmNUYV13/WfrisLCZm06JswAqnTMEnItOLXq9QDRoU1'
    b'fgiWd1h7n7BnHbbU7G80ez90gjtNEtz5nrUXSbDagdV+A36bpL98AAwkeN9gjTayB/94Hax2g70GYVtrwM6eLhK20upvNmGi1X+8'
    b'RIK9/V63oxTyUnNJL/qOK3T//ZA9Wyes+U3/yQ4QLoIAEnQewsw267yGYYvdbRP23Rprd0lvd7F/b4vzrWyDcMK6L9jWRq/zuLd3'
    b'SPoP1uCD9D4cgvlHlFpmBbwaG8z3stEC/4HZQiX3A+mBysYWzLxhG0u4BdgMsvU3nrLldyTYXWetBt9kcxusAbvYj+vB6jpax162'
    b'kTHY3Yj0g/rCxY/gt1SzeQwgIpWq7tIpHmbVo7bnuJM1O0/Mij5LYZTlyRGGbtZxjMuW7lYmdZ9iAOdNyIp5bfK35/80deX61I1J'
    b'za3ZnlYyLZ+6qovJ5Wq+W/PLGp2jbl1V63mT59ypOrl9GxarLjWmzUI2y9UQolX0asiIa6EstSoZq+STT8gpKRU5NYvas36ZjESq'
    b'JEtd6AkJshcTOynVLOvX1BepCBtJ70xySJMuQYy3Gmx3n/S/XWXL2/3lLmEvOv2NN0TJHeMBISCnQAQJ234UZmHwfin4633WbhCM'
    b'/KM1wp6/wLQW4nCk5IaawiWx5iKEPVhZCla2NQLnINh4ADmyyJ7vhOeDPXmEaQ750Nv9EeLOWq+Dhw2Qqp49c+aXn+vgnYppq5qm'
    b'pdVks5rv/Ma8SQ31bDanfJxSpUhHjB7viJ+1R7Z5j20uJeQnI2OZNk+tGzNfQXQ0akNNopCbPEWzPD3U6a9pPW/rFVqI6lcswB8/'
    b'NittI0wts1KtQY6Q8fFxEqV9NAsZ5moVx6DWAIGY48vcIL4MxsjcCk2YS5rwh6tTV29cP2pCLD88bD9VfLXs+M5n4I5xm86TKeqr'
    b'c5ppRMdONQ15VuaiU4JC5+LDlpbn05s+F+cPF+OnxPiRmLQU6ALFMgUhUlooxzT4sQ1t1sq6B3PZ8FimheiYkWhI6uyXLH1W2oJD'
    b'XgH8IxUgLcmgJcgfFJUqCp86jkV1ezhP0YEiBbEYj631zL9QqAByczkFyoySG1jGcwGH8Z9d9mqRl973LXIGzqsSSnepX3Ntkhnz'
    b'3YkxKFVe0anSccV15pWJTA4TORcXXxF6iDwE/lKGqNAB+nfb2cxoJpPNZcZG/DLIMIAvcrQsERmwLZOT++aUhqQUXpUEqoiyYDot'
    b'ybMp+tAP4eQI2J0Rm1mQUY+2JNs5MXRfP23qpz3LNGBvqbbLi0FnvffvQ3BPBxqkMjFWPj8xlOY/61iwep2nWCkENZQ4qG9N1nzb'
    b'O3hwaWwEWDM56drMWHUCqLD7HoCo3Wbw8i30PGzCorkS9rdvg51msAO697agKyOm2NvKQ4/t8s660matw+BFK2nHnWawtAVGfAP/'
    b'iOi2go30H94Hc/pPEuVrbKSatMfXZyyKYaY6+pNHfIK9X8esEPpkDGG2ccgarTBlRoiEEqKCxlRhMY8pRJmPKHp774KHTxNyBrJR'
    b'EGIUcSTsmnGMOpjNy632lQNNQVFEFvAV+Mv3kXJ0Jpfqm5BQqX2BwxpkIKhQ7duHwXu05IAdvEm4bGxEpo5IrYUUMMFCadqzotIT'
    b'NBm+8nCofd20rukz1Crk8dD60B9CjHIkJYuW7nnjCiSlFEdgmMmByFxGIboLXxaKsqgxU+d0vulbNCKZGDPMuYSUim7aStIj5XPE'
    b'NIYxZnLSZHRo+dygIN325qmr8JPGt6CJGaQGygnxm1Ak9u2JQ0bn4ITZRThksaFerVLRXQxowkUoLlwYsCCUkbQhnEtYIdSeHKqK'
    b'7n1NjS+wJF6REkS3hnCZMNDrV400jMRWmAaP6R6ZBI9xH+QjWX3MElFPcWoBKyWxKGaTdBbsmio6LuKaMC2UFMoQlFeNBNIAV3oq'
    b'ypw+UxgmSYPy7KvZtBQ8CRQaHEHOPLQ1bggUcd4jcYC1FjZKb94oYdsr8L2cTUrBBhkbJDCCaJqDOwz1qS6qijAzAOnj2T2nQodz'
    b'p/hg0wnX4kaG+q1UgWCQOd2qURQ5BeAMTun1WmUGQsanAUd+4dKi6YHn1AvZbMph0PHQ49wwDvRr9lEAZwqKQc+lW7XHgyIpj0Zr'
    b'2jQKaQbLmaceGp8EwUJKFkoJVAFYE9+RVsEzoHmGloBIapZQCO8IomorHA3w8qwMQJsSB5yhIRNCgF8GhWXHMk4WcTKCcEPsCM7/'
    b'fbVK3V/pHlXTaAEip6YUplu+1ENISOdJPxaAjvz33mMiREiXpHiJyn1ashzHVdGTIxeyObhGZPpP7iPgwKmPL+BMpCXDNvcTEoRP'
    b'I0XcVf8P+Ljzlr1qyM7DO39nMXjZwe4JvUmCj6E0b4M3+yH4CFtYU17n8VkCEEqwuD4chkDtDesd5msug6xCDYKK8+iNC7BvxBoc'
    b'YTQ4DoGbP9zkl9jmGh+yg27w6oEEHRF7kwOPD1vs7n2JVoLV71OXKNJ/1AqW1xG0SOQDEhFdiKSSLyIIpRI3xo0G98FBl6MeuC5u'
    b'voWr3OrPATYR1BBKY0wiIEuv22HbizGW+W4t2OvyMIcx4XbFbHL2oHsCj4jHCagG68xPBTV4RQ3fYfYH7qzxXRbfowCIh9gRbrAQ'
    b'BsgVHr2IO8WWJ70PXfAjaz/g6ZQEd+LCLN+kdpf6zW4yMgdbwU4XYx+84KmJWfDsTQp0kthREGcMvJDGgW+nA95He/obr3v/giR8'
    b'zmEtPmjhMIVcT+ztLoVK6Kq3hrwMJbp7noTQYWGg0TsOVlzDKdYqiDBmqX/Fojj8FA+JwmsWoCHdqnump6RaRTibBgqXr1++9sep'
    b'q1NJSnmRjjg4jJiePnKtzw9csfID9/qCzJjbSraQ6s+446PyFT6v5KPbuxCavswfJ1N3Z/mz6lDHck45kXIzXsvmTDo/GpkSzsBa'
    b'zfcgCNDKE6ti7ksXgCv06UndnqXTA14oLCTtklgQ32Zjr2M38bSZmmkZKhoO/TJevHITrDNtTb6kHk8gXj3FeuwL1IaAK8wgkhsf'
    b'jigHYhdDy7Soc2lRxz1wRu+bsqFAokLXt6n72ZefX4PdZwbwsrxAeNhtwwds8RYlv8LnCXlvCWdDs/DRJVWQOMBPKP9zDVDeFLUo'
    b'evGyZamKBN9KVoPeeEUvllXMcgBL0Oah+eOrJYyw83k0Bu8cXoYfF0XDXID/cTwuxwfrljjf8fn9HWDgUTKNyCi1SbyGibc2fI3K'
    b'E6XqOkat6HsKps9CFmHxLz76H1BLAwQUAAAACAAAACFcQ2DZrVohAADsbwAABgAAAGFwcC5qc609a28c13XfC/Q/XE2daDbaXZF2'
    b'0A9kaEGWpVqIbAmi63wgFs1wd1YcaXZmMzPLRxkCissYiu3Aj5ox3UquDKiJUwioYsu2jDpfmn+Sj+TyP/Q87ntmKdpuAIs793Hu'
    b'ueeee1733JswbIml58X23/6NEMGkjEVZFUm/ChaxoJ9nZSWeEUsiGWCrQd6fjOKs6t6Iq4tpjD9f2Lo8CJNBy2pfxlmZF9BpI8kG'
    b'+Ub3+j8890/LF19ZvnrdarSelEmeuY1eu7x8+eorVqNkNJ5UcVFCs+1RHGULIjh65zcHX90/ePR+0BajeJBQ4fTBe9O9j7iwKuIY'
    b'ig4+ezS9v3f4+v7hw8dQmiZZHBXYdPf+0f7e0b+9ffDV7WDHxnqcJhWNVESA0QjaHr716fTO3enHu9N7+9MvP5h+eRcglVtlFY+i'
    b'KunjKJ/vHr3xhamrCqgYJvEAR3ryxdFHH8g6e6Qq3qxezgdxSqMNqjq2xRBH//ju4W8fHL3z8PD+nembD47efIJTTsdQ9fKVaw7E'
    b'ZBTdiA1I06gt+hkS6MIrr7goJFUaU1tEBsn669/yGOLwvz49/C0ORUBxHvceH/73k+kfbpuqKIvSrTIpGfODz78RR3uPp7v3JKGx'
    b'0+sPYdpi+tbd6YePnKFHMTIYjY2FQkT9/qSI+lsLqkCILBoRkPt7Rx/tHb6zC3AHcdkvknEFTEM1u9PPHiP4ow/3xfT+3aP37wjg'
    b'AjH93XvwEzE6/PLO4X/8ZnpvVxz+4eOjj98Wh1/vTu9+Ov3414dv3Tl860E3aKvhikmKw4XcReBKvPWFOCOBye+W+MtXQo1LAxoA'
    b'/SjtT9KoAijhdjUGJsx24J+8ilLaXSvVGMBVmSxri5+Hz0C7HSiEv9kOwYZfWLnz8x6D3ZHgx0Xcp83SSKDDR7ebCMRLBUun6HD3'
    b'm8NPYD3270yffHK0d9eh2VsP4EsTbP/plHIJBbjPJN3+AyTdMZQajncUiYA6SKYh/Pg5kwchG0JhU584QJsoTRso8/HDo32cRZ11'
    b'7NnaZJhBspNyz9Npor6fTpOsRpNsFk2yOk2G83V6XJoXsL+nf/5g+rvHDbtJstH0o9tCUw45YfrJI5BhLHPN3MXhe+8KEAhH7909'
    b'eHQb9v6nB/8DXPPG+7Dbpnf2Dz+5J+anH74roPLg67en//729A/vzSLbs+IvH4o67RqKPab6VgS1ifqs+JHAQv5LDKcoTKMaMluf'
    b'kv/qNMc/tnjrg/JIBjC2LeGQQ1ek0ALqs8qtikncaysZWE0ibmSzJ6qCfAMbw58udKjWVA+W2yu24FbUwC3u9ixVLynTV2yhPrvb'
    b'es+fXRmNxqk9NUbDTLqLBd6krFouUoItKkt3CnqBXVxOOXMgatow09RHM59U/XwUX4lWWSMaG+NSCn+dant2FQA0c1tP4g3gUJwR'
    b'al5Qr/A1jothXoyirB+TjiQDBcrZFkEbAO0IKGArQnZMsUU6DtxlCEA5o4qOyvhSkjIcppAsvQx2RDZJU/66ymjLIobEC6J7S1y5'
    b'1PQuog31E9Cs0DwZRmkZQ028HuMa0WeNl/NJVpUvbF2foKGWxRviZ3F06+VoHLK5l8YVLhFSeKXHOF43n9lktMq2G/Z0eykD4uJ6'
    b'MoiBlNAoQJMT64eTrI+CScRsYYZVdAOAp8Atr4Awa4v1KJ3ELbVKjGqcAghtnvaLGFbyounPIwPhhyLUkFrQq6u/oL/+bbWmwcSp'
    b'JSIf9UAaX8izCkBDH6pfVMqomhSIN33vOJNZnVRVnoUp8lyb7a+2yLMLadK/BQsGc+3DujTNSpEhYBCwvEEgIahpIVZbY6KibGQq'
    b'yrg6X4HJBRVxGERFEnUICbTV8K9NGoWGM98GAGCSlGU8CCzEzYDRYHBxHRC+koChnMVFGPRxkoGebusE5MpJN5UhEitfvanpAvCL'
    b'eJxG/fjCWpIOijgLu93u1dWbgEUXBi2SuAyxQ3cEDBeuJIM2qcAeiVxkxKsEOcyIlcBxabUahh8ksI0j6dqIbYVqIM2FAPTAMoyV'
    b'3Qgll6NHhG1b3XE0WK6iogqfg4WaC1qLHuiyCC2I7Ct1i0lWdocgpcKChG+XpIhYWlpioSS/f/hDqJIyx6pUJVRN4saqpO8aFusO'
    b'FuyMfSss/GFIpNWGGSfjGD2ChikTgHJlxZlC2x6obc+g172ZJ1kY/DJo9WqjrOVVzis1e/ckoxuBxaVl0cfdyxMfF/lg0q9KYJce'
    b'z8Ri5xS3ucsQZ9Ar2gfD54/T3T+J6UdPDh6D4aRUqrX5BnE/HwCb4M6Myq2sH5yA98t+XsQseMBSS26wW/qcnh3u1FOvEN91k/JS'
    b'koFE5+atlubUv97+IKiJMVyuOfHLXwrzOa+7SIZmQC6a3Pwnojs3Ny/O8We3yi9ujvMMiJtEafhsSyzoikvJZjwIGfWm7cWKJQR+'
    b'cyZl6ZvuWsT1Gj27EjcbVi7ay90ndxY83zk0+PhPRn8q/LOjpgT9yZLqgh6/GPXXwlBaJSLhUIjor3AJTBWHAfaIBytJDz6DahzA'
    b'PINhFuB8/doh11ZQ2ztzBtjUYGiQLxl5UGkelfsNlGJv+TWkK3e6FW95bL4CIiguoiov0K7P8lGS8Ue8SXIawPSANNLvXgEAva62'
    b'kENrKdpEm2RQdtM4u1Gt2ZrhlAVZL8k2rfcCMxtaGYAyEVyBJ/fCoIH7Rvz1jffB5twFbwt9hznYNeCSTHfvioPPd6evPzrauy/A'
    b'hxDTD9+YvvmF8hp2nJWmgdCuUBMXZ+2ZO20lpyPdiN+D4XwAS0UgNKc+R4s5PzcHLgHVtHTVPO32H3j7dlvuTmp8/HyXSFtQ+52G'
    b'BZ6M0Yq9FiVFGXoLi3IHtQVYPCiqitDl9zH0AVVtzKt1WjvSe6j2mJtJAya9lr2YlbXIoOqXJKhumfxzjNIBAS4Dl1K7FhdjM7tf'
    b'S1RraJ5fLIocVLwbibn8ojj44iHIRvKm33pw+HvtNmueZ0OxasJZO6880ZtCYyi17KJqgLOBarZWEPWK9zbuR8R4XX7e7B2HL3m6'
    b'v3sPPCFx8OQRuK+I9vTeN9Ov94/29tFJmu69aXGjGV+xA+JOIy0IFsyhQQTWr7SKpbjAVdWl61x6k9pC46pLOgD0EdjR61Cwrgpu'
    b'9tRW2LEE69mzAiUZaw6RlDDXGPCJQDWA7gGBc7pEn6iTDzvDPB2I89e64jw7JkRZMZqg+7MWQe8IfDqy/dfyouo2OLbEq8iatukC'
    b'zI8sWOHyWdYEowo2Bfon4TrVWlZFxb/ZWKPaUAYkKx1/XG+LCKQ5UC5CP30d/rRgvz+7oyw3uVny8flrgBWOSsYLogVEnfRjEPDt'
    b'VWKsCGE8vyRW8e85mOqCWGUgRvmSQXsZdCpoNQ6phugI6r2J7gvieB2lMeEIv2xNC41Z0ignJ2j5HE00X2KcQ5ewhrfkIJL5ye0w'
    b'fC/HVZW2zbIDVkUZe7hQAxsRCwKjYa1aEw7cyDVXaVFrpqKCLNe25aK1fQLQraZ51rCciYCE7I8vHWbHYjaNZcmi3UqCdAE6LaQV'
    b'rFvQ96I7EsxAWFQxTXybCNgAf5Gyt5TBM2i7EnJBq6vUmTONRd2QMKw1s/HGRkTpDiFSa2vPANoyvWe0NVznTWUtz8v4gpqQo9fc'
    b'OS66+s/aRmneJ32KtnmV93P2NYK1qhqXCwGK+mNaLNS33KRIpar8x+tXDPS1Ih4adoNGYJ5FRX/tWlREo5JsNU39tkP0p/XipWhb'
    b'K/C0Hhy8cby2pyGGm7rtOGCqxxp433mxpbzlZWwTqkLq0Q6CNsBt3B8cfBKsVxdlYRFteCUqzuQVc4wJCimqpLtTqEmXKnsqG8TF'
    b'NUA9bPTDYcxL8xcmxXrseAvKDsxu0Thot7KCZFOCrTM2JkJlqw3iIUj2BeMAgHYFJdKFvVDZKoKad1a7jiPEAzKIUo4ovQiWQi/k'
    b'eRpHWUuaR65nQjb2+erCpMqHQ+WmSGDsrPBUZOeOrqoy48coxY8KaC25sYZaGtw5Z6S1GCqwOGwypNBTIB/B8ge6w/maN6Awbbto'
    b'uWYXegTaE6DVdwdTogLGPAtNLcZUqL8cAflG0WYoi9oOxbVxxWZ5ON9xqm1qgGUvZ65FCBaPAT7UsN1PBiK4aOSgvTxHRvmW1XgC'
    b'fDhMsnhwqchHfq856DQvG4PXCNIJeiRLc4si+YlDosWa3OmrNed2wHNdO2TItNwiY5UjboT1GRBkLyGK3N1prCCy875axNEtXQ+G'
    b'4HlpBca/QA+2yskWlH3KKoH5oK2ZIBtfOn/5Sle8nK/H1GhjDVhYVEksbhT5ZCyiSuRZP+4q4IPcTI5RMXNijsUoj8tC3Wrc6Sz6'
    b'hcOMvGMDjE2DWrOmvpXfN4Fv9bUDk0hgEqG3LhSzchcA6MdUMQzXwEdqfZb0+mzXWEWukVwKg5peyddsZtsxOq552ecDZ0tHm0n5'
    b'aj6290t3vk2/+3GSqs3zo/m51ln4z6juPkrNDkbfQHG7QVyM3OKAJ2sNjkRW4qFH0ObfJCrmcGO2gNmiNA7nRXAmnD8rcW2dAf1r'
    b't+xg06A2WpZXONpaMgABARP0CIsMPqOLG4Nv6Ke3ujzeOnr73en9PXTvpg9uo3uHS8KBNqd3+8fk7x9+/hg8PXH0q4eHf3wsLs1j'
    b'GsFx8Ql5dGE2fVEwarX4DcYfXKWyqdQJ2CIlbMEBLOWcP2/mscaFDF4Ozjj9zwRi7jWA4Y0ziopbZPJqoFyim/GnWQ45i64JFtpR'
    b'Rdm6rLbSGHbZEGe7ecZESpz6ihgYcPoRyHEFl4InFs/orhpB2FAYPa0teIAn1B8/lMtpraVDB7mW4n+/ghUULE2tGR0zGJ6t0DB7'
    b'H8Eii4PPbk9/f2/64bsYpsKklL27LkMRcGdsh/JV0r+lzyL1IdUvJnGxtUzuZl6cT9Mw6DIiWx3sUIpyHGV6cQyMlbmeRw4ZuVWU'
    b'rPeYP77H2We17eVYX2ycLZNhFaqsJYoSeoZYxudnug3sPivJacHOT2qtFMoJ6tVdkgjw2rRFwikFp+6S1Np6TSnSJYtaZEm+il/U'
    b'DT0P0jlYfBmxu5CPxlGRlOiuWHjh3Nn76eAka5xoT9k6yCbRY87YA2TEzBwsIuTJCHbIVse4di5gC67KgiPKyY8eDnC0B1LqaxJF'
    b'994O6rCVN+hC5kQ3AkY/rWWA1RxOiLq0BWpdaZ3llnIjfmoDWIFFaHfw6K6rzOTJO+4DK/DciEC0SgjUd8kKOIxRR0LqQRMVx+/H'
    b'YNw4Vi8UuACANlWRN0gUhdgK9cERQNCqRAFFoR1XoKJKBLNZH3nbBqI0uG/FW22pA3oiHwrvoFLa4K2a1QgbbpI26g+M/3uWtjyb'
    b'YsmuDmQl00pW8AkZnmYq8jgdHmUpOA2LhoHyM+J00DttxpEjeDTjzp45q5tKGcqgu1bCkYc95XiYY7pBsm7HV/ONbjQegxwKTYtK'
    b'HoFL0MiUrbYFgZSiXJwOphmZtvjV0nlCYlancrIKpnI1QXTxYIMnakX5WwZFiwu640m5FgLOnk8Ny8Ljd2RjWI6GU2wLkgLg+78N'
    b'LjILaRmp9E8QlBBRERsTEKRgg3uqMslcuUMn1Qv1gweVo9a4ib1UG8Yu1OzNOTUGGdImAC2OwNeLywUVVVYFeq2InUmdLYhGNbNi'
    b'Hxa7OmfFipD0NEQpSeswtbx14j0kcVV+j+wkRakV4zHg80zn69DZ0/O+83RKCoO1qLy6kYVOUhLvc+VeL5qOJjwjoWM0gYlqayJa'
    b'XURYhogQ3E4jGBO8MbUmOhaVa8KKZJ9VB+WBbr3jiUYS4nh0MEvv2MTydAkpEdxHjgbh5Ew247FFKDMiW56GOcZamRFZsu0Bb+Og'
    b'9rHFEqsjEBFsEUjt5MVeIqQlVckMpFdfgrKw1U2yMi4q2Nh6J61QyveTT6Zfgwr9bP/w9w8BuMlkWef4qOHuVk+rOcraaYjuULDD'
    b'ILwmpaRM8oFqDJFxklA/T4NFQlhJV+MLekpuNR9s+bN6Acr0TDyVpjaPUcvhSjKSaPSaolKsAHCcBjp9h8kBPJicpTnsyJWHrUVg'
    b'C1+SIXbekLVzbVn5HZJ3TNoM/6pl9CSj1qI/mnPavNPoVaok+qDem80iJwFN7btAmqX2t4oLKohd3UCfY7fVn9CnTv18JRktemcl'
    b'fMJQPyRYtME0+AS+AWNnoi0FmE2LNgssY39ShttjDDdn1XK/yNN0AWt37BF22j6mRHtcDwdbtVAOWdFEZL8WjMRrBfBdUW2FQQew'
    b'yW8gQpjja2cTcApBDYadeygFC5YHVjtkY94VF6AGRInkaWxn4O3UNm8D/XyLg7b0LNFY84ms0yjfAXt6Qp7t/8nEPLnHjhELtMW+'
    b'V2aat3LfZzNJYXjMPjrRvgmChk3jHhSeYHs0rMH/4+awtgZhVCfkqsu51K5D/Bv4BIsKJwfPaFCoscgLX0/dUdaG8vfTas1JkG6e'
    b'rSXaOIrlJ6zKWpk55x87rOotdYzVHVX9Ncpsds0HmT62xNaMe05Np0Z+ZA7A0EEWd/RPtpmv19XZkkw7KGe1X/cOodD9wBGag6cm'
    b'TIH5WBjq+vIuXRBy7skgD8tRLavMvzV2+M6uDcGEBtQMXYvN+Ap4/gt0VO6CxhhkRQALpxL0bLO1bXIy2/J6ot5TTVayfUBpMu7J'
    b'uuWU+0XfKk4GFk/QMaW0fq3N6GJ6wm147gT7cGc21xk0XK7L9Vxr81fsZjL0bc5UHc+JokEQy+Mi4k/Z0vcjsWcXA33AfJ4EIN9H'
    b'sT0mVBpw9XRKp85KpvT3pkrmU+jAtyKbsO+GrPjL3VuZ7zlpjYoi3RLg8AZyuWAJkcfEbp87VM+Vud45aEB5c8aN8uWDGzgiXHAV'
    b'PD1pMFdqkgJIK/K6AKiWeFyVvUZ9Sa64t7CygycPGrQZR2uUsmJQcq/qywpSb32rvYUL05xSUNtRoHZOKUbUVpgNbGnJDX6t6jBd'
    b'bcjZekEJfZoiSPa6tLe4Q6JTi85JD0w3aNgOViyY7AMnHIwlaBM6Lv+Kxcw9b6XGSbMJf7S3e7T7iC7f3r+rFN1MC+PE8hBN0Nki'
    b'j3186NGRfPyt5Z5ja2ClKcCZ+uFXjVl9u8sOM1dZ7W6ZwGBpfzpc4VbBXz4MkBXkdDiKh3DrYTxv2k1BPK60wyHYJxk0N9cY4nYv'
    b'vDsq5tIBiaC2lESNsKEt2vO4wU55025q7iZyyb0JIiwIvNaoolzwqiZDVndqvHHFT8SzboSRPH3dyrbnk4FlzDM6jpzGoKrY1mMP'
    b'4ipK0gaS6vUd48LGo3G11SGg+ElpvZ88OvjTY7ydyqcnR3v7h29+ILx84Mfe+a6RFPp8X+7MlK8M6nGHyY1JQaMx+fBqilZg1Fpx'
    b'K99aIQdvYHMmQOhHYxl6Jv6cdc+k5aoVJoofTFeYcBC71Lhw69rWWXtOjmoxH6No4zjWYCcJRc4vv6iid9RURbn0fVbGHW3D1x/y'
    b'xU62CNq1KzgMogcrG4Hj2Wu7d1zVCwR0IxSX9P67eBpvnQBjRdmifg0vF9C11ln91qFfz4oDSXE6BDqB7TlZbdS7mDJxPM0t+wUb'
    b'130VI4qUp1L3YxAJ1Cur0QCcLfwipcKfeJPWaiMvD5PSoRu1gQNyhAKex4NJWZ6PyxKIa1Nc4fgNSCzelqCabNhRvh5fABBhPhyC'
    b'kHdvNfkC2w2Ay8cufBlyGRTV5gkEySwDLkxQFxM2aPz4KPzAL+p1tWfQqCS921yUI3lV3mdEnUhq0rPdWW1wMqNlwMn71ipobl32'
    b'tS1ZbaevJ/mklOeA1NYS9rKtulhpmvBQyCLSGh0W+eiitEg9A1Xi41qnfJVyKM1SLvSjivakhi3viLjn6DQPLT+X2aJBrc8sLauo'
    b'+120rCbuMC54gTS0BgVmrS9o06e0pOXChmoDhvU52mYlmMWNEDmk4IwIXkkzdRQ1zYTOmd+I24JjA9hdXRsgzaNBh6s980PjaJkf'
    b'vh8bDZapq+/DJoPj2ZekBHtbp2T43b686QkMO2+5oXW3TJN+HLrywcpphm3+7TOaMXq6nCYgFii/HT+vsVtrwnguNYBeQDn7iqx1'
    b'iAp1oblF2zZTqt21lflLeKgVZhYweccowzttV3JM15PZP8GtvPPT66AFtkfRZjKajC4VEYF6kS5uLogf7zQMggJPgqR4Ghjl40kF'
    b'+1+fCoySsgT4emUpuFe/RE6t5YMFNu7yer9yRofdSZagYA4lXNRw4vDt29Ov90nFGTOIUakJAO9ZABzklXwAKn/GoLOUJWPi3KTT'
    b'U5VDz1LtfMowoIw7/JboN989txnI3R18LMgiiFimzam69UcWhH+QbsyaYe2aHW0qBkT3bodd+rDTUszbXoykZfDIIgrtEtod6u0c'
    b'd8g2s61NPaTVSWKEVx1kdVsBsjxIL6aRbzYYYxIvPBlskZFlt1GvITAazpsIs8LYGawm3uxHziaJpQ5bKEzK5epBhiLKbsTgTwPg'
    b'7lo1Si/R02jc0xsGr3mqG4G00nxPcJRkOvs3yYAW8C9sNqyJNu284CH+izVOXJ27w7+MF/ehf5eoGPYT/ntGzMedv4cNBVXcUqmK'
    b'9UUZn4/HnAywFTQ2sHSABd6bI2wUm5S8b5CW8Gs2fRrFDsscSyTirU+VUO2QoP4kBS/hzFCJAibMkOo+iK8RMH5xrEI4Hn97vDb3'
    b'qx/h8iWpgbXxFxswNlscPtriZv1wlnP2N4RJZrdrtQ5G2qhsMs3WN90DWsHNuh5zyinqOmBSiTzebl1UnVy+dTtFm16npmEV65l2'
    b'XjOH4tSnLbti3EI+DbOcrIJevdH2hSWAs1Hwg1SO3LGcI/xfo773WoGQ0k5WtCrPpYAhgD5S5t0wMk8f+UKvxmNeVhXNhq8EJ9NJ'
    b'ZqobG2HvipVKRLTOarjxLKvE7q3Toc1OwqQykyZtzWOscej0o4LsTTcMaDIOlZ+rvWDyfw2oNFmPZdTHP+3yIMjTLcwQP3/5iuUx'
    b'Y9G188vLNah0yllLbeIQAsOmj7b4Maym6qXnO6OnSVnHbu6IuOMx759ORzeSAWXCyLNQa0DnlYJnMEVGgmSbQwGQifrc3yyP3Vlf'
    b'976upJm82xa6BnIL/ZFTtjQ0o7MgrIUlJchFp4nO33ZkKMA27X13BFtOyjoxbcl8Dn3L29N/+ZUM+VGe2ZNPpvf3Dh69j1c48Fm5'
    b'dz/FNfcM/3NW7MufclPyM7HNcWPp10ndzUEnYra3QyWoC/lmoUmCdyiDro9FSm7r730neGqDq6cam5BDRrE+9fqbE0nRFPDUuToK'
    b'MQd81p6ixAc/vGcF96wAlQbLuLohUi9AqmNi1qDHhcXYpHOC+U1OzWXUDkb+uXGbZioQdY2TCTzb5LqyL2Y83loo2QXTanJbtRmP'
    b'EYwhLpGUp2Dz0ctzen7f3v+07+C60n+bU3Qx/WNH7S83FieTVvyHBtzYiXqopOFpBIX07EsxnKiOXe1c/6jmwERaX+hh+N2GqMn5'
    b'lDeB0Owf08sI8j5IBKyJEcpZ7Wsa+KmYI/FszFcR89XjX1UzR5sjyt6WKTh2lAyxnnFLgx/3XSGSWSkgAADzVktb5BKpTvn54ObF'
    b'AdA+MWkt3UNCSus19hsUz8jL6Z0ZbU8x46ACYe6wJmYeWOzw0ljdOJMMRWDon7kCLE0s55XGVt3IaAB8PDjuZt9gVBxcA2VI6jM5'
    b'afSsPivTg65f2rLlOHq0vNR/v1/TVFuurLO6HP9sibH+zstandnPAur6JFuQjxWply745oCTphPL5x4Xag9AWtYxYqOOGVQHmEA+'
    b'NujXTqWlIDVoXgFKnsNNRttiswq3MbS1ju/J6IkStdv6jboFYVu0hZmQfNHTeZlOT6o5TwdM1vilqFzzBapMqHcS7GUUcl7NRYbt'
    b'uCniGaMWofb07oWp0Nn4qhgfdiiq8mdJtWY49Cws5DlrWUE/Ytumo4q4uo6Y+1irUPVLJ8DemadFh8ajCuv5T58h3IPjGKRryR6w'
    b'i4xLhnP2x4LTVOJpUcV71aDhSVJDaUM8kAsNm0Hx6U/jrbKbZP10MgB/S6ONC2DmYEXYta2dZ0mfbO0aGtbSnUWDqtbAWk75QIAG'
    b'd2rJpVfrJM+C8Jnz31EikILkLh9uRTzCK5vwdZfEFkq6W2t2Qkpdvq5G/VuOqJ7BKTNEBqaNqHGdOD/LAeFewmHV2SaK4qIRByy4'
    b'2hHnYjijTEb0dEagJsVaw+gM96TQPHQiU4w0KZ2cp6szMo+GKhXmaSk47i1J2axnxWS55CSZiKZtSbWXsyp/DYgXbq+CJLi1EPSh'
    b'Y1wEJnXRPEA1YweFNa4BAeYLhfqtSBBuN+KqeZPUWUYsmKhMg8L2Upb4wLpksikeWgpOn/HROnM66InnhbxYaV2SPHtW/CxK8CWR'
    b'KknpQQ06DMyqiB8phWELdNkrvKBE9WBnFsSGKqq+Gg/Rlac1wZOOpNKPb0jxcT5LRgTvUhGN4pDDl8fVMc105tXxbhAqnldzJdVC'
    b'52zeERLn6JBYNbwq52EtmGqNSxF6jFFr5AgjfqaaZZAxRTSVjY6aPRF8EdVFXp4VnqOLBOfU8TN60uyfNlTUAl61FwQfYAhA/v9f'
    b'HO6/S2lE9HI5pZv86x18NGJ678/0p/ZihEK//kq2lEi3QJWEnvcsHytqNT/yiCF889CjddCv75jrB8tLDLhbmQB8UVyaOn6l81xY'
    b'27py2TCU+15Y27n5L1uvrJgXtYT+SQk78s0sIX9wmT08VPEPqnIGayvf00nhQcJgQqUbC38GH5Fseqh6jQ5r0FAlV0qlu9KjqXhs'
    b'gcVd3lLyWLrhokbjbRwU9B35nIC6tDH7pWzeu+YBAurRAT8/zfHuermWbwBRozRsNbkkUmXOBu/v9GP8mtlADI1cKS0lo0+ufgpk'
    b'KvFMrknSWiI1cF2BU7K4dhmWoUvF9WI8jCZpVbs3yOnnEkR3HKETL4P/2seOXUPCyCVMBGWhtN0k7lhN+rKKjDQnUbkushozOI9j'
    b'Ry/zmrITYo8R6xnV/jAyl/NpbKcztDrzLQ5i2/meJ+49f1xSz1Mnq4nXkBFTm7obq6u5kg0ROScepzmKtNP3f9ruuwbwnhq7a7hs'
    b'7abhHLfl1YStzjoG/7RF3fbmyYeedfy+b1TshHhIG9sNky26NvaOZj+pyeuw0TrVbKd2qcmfqD8Ea/mzrkdkO6jyjcll67lG894k'
    b'P+KoOttPhYyxZRuT56I0zTfiAT0YYitL80tp8V5b60z93iRpcKzg1BqpL9tGa2OdfBZA/bW0NGbxeQJdnbXqSdLxJOHrbjVuCPa9'
    b'61TJ+bTVE/WOSrWTu0xm9UleCQX+3ciLW+U46jvhNLkH9d5QZ0XmnSA+sXelMo1dgdralubjIpirfby/I8IYLT4nJpKnIArIDuS6'
    b'xZnY0GDebq1hNAtl76Ye25qH//kN2JKP6zYlnbcQPiBSytJ6m3WnRbP8P1BLAwQUAAAACAAAACFcvbYAeJlkAAD4ZAAAFAAAAGFz'
    b'c2V0cy9zZW91bHRlY2gucG5nTLhlVFvR1gWKuwR3h+LFpbi7u7tDkeLuIZRgLe7uLsWhOMXdLVCKu/vj3jfu996PMzLOSbJ39lxr'
    b'ykq0moosOgoxChQUFLq8nJQGFBQ00scFh4Tw8WSeuyLi4wXaXUNWAqpmkvTw4wbOVlxZHAqqPh71xRz+4x7ZVU7fHQoKo/8/F/Sw'
    b'S5kVFJRVrLyUuJaPyWnX13HtpeT9RzNL3aiioUMH7xJ1bRC9CtMAse6j8pmdkQ5Li4UvS6V121fdGK+O0bxpTqaIMJBRQ8IeZUY+'
    b'ODxUDpSorlmGTAHAboKpJ4rEWriALn8US2DOw5ZuiU4gJC5PQE1WbrGaem/JeRf5ci9yv7fuPxWY43/e+D472+ad23Xvu+Z42rxk'
    b'4n9aDo7uC4si9ztwnplFpAi4ECywlWY7fmea8Zuxed2CP7wPmgmVUhAs23Wbyf/Wbt9iV2o31o8p+pISV+lpVLPrLiBy9xsWc710'
    b'K4bC7+DZ+0GEk5PzH4zp81nuC02aOpgxJ+hC/zVIuUkajiYXNxsnkLad6knL4zhRlvzRaDhP9KVf9MUIzfgl6kHV7zH40TtdrlDE'
    b'OLOdqsZd/yb/IOmgzvnUmGwJBKCMR+m579jyhaAGRYDBYAGxeJZPHYbjIN46jSbt93jQ5HczBUJuQgIEVSUMWD6cQ0aXpw3G6vRR'
    b'39WF3LP8pPuUgwqkfE+lCPwGg6nLoriY847zbsHXMiIiog0xNuahNtObgjS7wjhZ6VQpiv6I07Sk9yxHCxUkhK5PEoV5UaI0AsXt'
    b'qgc+csPhCUHnOL2d0Xcl7iJT07CnEVfz/cK9D3yZtVsKcpc90c7fa0BlqeZjzHZST4GpptIyMsA6MTTP+LSEfJh+OEIEm+70tK5x'
    b'u+gVDYFHKfajqArYEts0ceFjqTEpVcZXwfut4Pf3Sc+bXJNnRYHPBfc5i2rdwcPzqGzrZ8/yegmT+jFU76laU7o3/tE1wRSSiAuv'
    b'RQd0xdVYwT3VNF7oOdDoiNC/Xzcc6LjzaLVGdl/Q1L1eemniX+rjFBuBiRznYoUElkLUCGZgDMk5kpZT38EkN1yORVE2icplKgNm'
    b'C7DqVEcr/M8pIha5s9QLHwNZtCLDGxLliPwhz5zYfQf8EAECe1JpJHAh0z0w5xIZLqlyaiSNZbp1YYRCM9z2Uyj5HRNaIqHUe39C'
    b'WkQE0hpMWHjn2iAts3HQZSvxMwCMhAGXcYAnjJqB0XcWhgQhmDINoii+dzf2WDUY1SzoMP4qM/QAY5OHqBUOnHFpOuZRtlfqlrfO'
    b'WXI7LDJ8wyL2m/S/zcmZwYJEQ99pYGM8GSOhBRlmSvjkLAquMvhlCRgZywwdSMZ6RxO/oJDZnywj2nB7OKJQxEyWJe6mhtT2zdYh'
    b'jrtsD7vVykmWpjENfnLLvrcOnWG3Zpa4FivjXDc4EuDklMFAPZiYl6tHzyrFSl2wVm8TL908t9dyTp2yg+7qZ1NcFinx1rYzD4qP'
    b'RLAxR+WgXXP8apVYOTKSJlhGtVModh7/y7UwVjlfLXrBJ3f6vN6ps/28Q8rH/ruN6Zw5Q/79/YFkvNDFfnsUAF+enxsZdZNPs6HS'
    b'bfrbJRi8Ek5MrQmsjblAbdX+xZwUMSCNJQJv6aJ1rUV/tjgukQVUD3RQyfPXow19bo1NWddUKn7qItiS7Em/Xal6v2+zkxm6yBsa'
    b'IkYkTfs8i+SJlmpJXOjP9u81nvFrcZyiUZVI50XfaQ6yWOyZ7zh6IVehRiLKLkWPZ9fc1tNiy066tOrjfFb4ff5z7344426dLq04'
    b'lcIWvOH0ZBu+ExEOCs/nTpKWGFcXFfQLnKBMwvdZqPRaigxt46XfpZRVLwLOXt+s9eqmKyV8pH7R5LhXx0SGJEwLJkbkBYkeatLA'
    b'I399UeSNnryMYxkYAyqXKF5iB65Lc3I+RRGG5Q/YzCTPc+VztNaLl7UoTU18hzde0h/WyiVMcaSwhKSoaofBDTDbQQM8uX8egW1f'
    b'/vH1/Dln/YyfMcwOH3FkhOK+xFNd+ZQCApSMh9HSuK18jqh3b9kcDv/8I1GdjLBl3kdvMSDaZERYzTfL36CpIk4fKS0eqBBY8GrR'
    b'bRvIlNc0qPCM0JN8rv7a8y/nsiFOOLZam9y2smk805IrH3mjoW75r0UjFWWdy++RziXP9iBWg7SjvrrRi/BIC0h3jSUkonirSnNl'
    b'5th/PK1Urd8qGwbsx4uMwCE5S+jcS0ttw3rEJdD9gXvFOZTSIcebPxIatOAQORbTuxvPGdtxq5zHUCwJUGP3/Y3sKd4hsMfxhKT9'
    b'n/hRjjK0OUnfl6N/j22INftzzVATUrcNm5Ern06kLt8UiAelvZFijGlpCrGcxYarqaRgr7D6vqmGJK2WMrAm3SWnkd/yNcERs0mi'
    b'nMkvBYe9CLSsxWZ08hvUy8XI9JiWEiSUqm6PuVEb6952nd3koyAttEyeC62g6DxqvSaw33mLGLxNvtw1Zi/4m6i3hIwSWoKoQMAm'
    b'3Rs3i06N3d4hMbGUVW6EhWa5W9E84IgfXIk4EX3hUUF5UqTGU7B+bAY/wHw/D/pZxPIODvjrX2j235xWOQo133m3EpvymOPP1+X5'
    b'SEgLkTJNOrgxLR5/ffP3s6ztpnmmB1IulYpdssGTQs8Q2gSuf4zzSHa0VWUvDMgIPGmqr8/fiUcM+12bQtu0gn3gvlUXfWnN/xFH'
    b'Rpm2Zb8s/p2jIYgrq1XHgmm0rtPvnvK+8vkp7rhg89jvrS+EDxSiZqLj4awWaGfGvqfwzJalMK7vhx83ePKnLt+RClc3ZvLaqTu+'
    b'SSibKF7ZczmdcwjNoahVmqJQvGjIXiZSfJOZy2pD7VWxjVwSkYyIOIJ9GstF8QzVRRrNkSLxbKidnnV/0YX4lvEs9RqJE8io/giV'
    b'R74w1kwphBWzzRqOhGQheFEVtEl51DsJaaLd/vF1+8aJq7imTWoqInhM+0y5Z6yblb+/66CK6Cca4R+w6wSFKAe9h8Z+jttivviS'
    b'uLs+s8XTTUNtvMHadkDR+40TBK9sN7LBK+9dUP6+zUKgwbQMowSeSGWwAxDeCdEMFYeLGGVP4mdhks2zyCfOmDVfGBzVrglmQsYq'
    b'Ps1AFQzpFj0WwUhZlZp1AJgINhzfwUlSvLmpE0KwNdt7d3EH5g2muuqOTxyFahwbHDhIa6VuCtDxPXh0SkRqDZHqcDvTiqe/6MQA'
    b'L7bTb/zz1L4yTXFbYvMP2NpdwJzKij2Q3x8/fD9aYMbsGCssoNfKgSjN8fTRCcO19EyZvJ6tlczyFZW7TbW/fYHT0TQUB2FsyPzg'
    b'iJlGLB7+BLemzSXG0a0raW1wjmVbjaZlttAoPsCfbD+Ss1HheepSZoQNyD0Ibnzvdy/I7N5vtG42fL88Gaj708bMnqt6Czf8+++X'
    b'H243+ODTOXg/PADju27P08KAGcFtLkij0nfrlLST1OFMAHzoOFgV5n+WY2On5ZVHRJ8sG2IpJbMGMRldHUi5uh8h1CxTDwoHIv9s'
    b'yy+pf6crrlXafTLJf0p7bJUxttnO2cjRRuiNDJZs5ythQQ65okuTe0/fkNu96aOH5r95lR+VuGQRhinRJIOrLH6TIgloh+5CBdX9'
    b'xHWkqeOj1SAG48top5nKIndsodFXmQ80d7+eupQSZdA8vVvbHqJcVaAtbdES2yEo7GHN276e7DHOaLYvDWexWq5vY/rnv5hPgLiz'
    b'QrO/aw0//dhuqxiavZagTGZuitCKR+oFZMD3QdvMnBNhCCmsXd7WBgtfsTNv/61R+5JSthtxS7V0+9zG0QVuv23t0YWGTsKEBonf'
    b'SWMJcwx16xWg77rfcMnSsi7Ig9FsfACf/6gpygk0gXKcJJkaf9F2TuWl36wRQaFq5lDZY9n/ijlv9kto57IhOioGkYRQXVnyJXBL'
    b'uqF/2u5svIvUMrmdAR0i4/w8dRk2yzaziS3X8VtuUpGwL3tFTNr8RqqiGmOm9sh+9aWNNSneTbQ/eo79E9rfZ5nX4M0VgwIKaOib'
    b'zXNNkx17EaSfh3yN3IR2l3ZWPvhhmfu3XIXdudoiXm8WCh7A6gISLWD+mvSRsuexKDj2F7facN4VUrViEKZ06e7zhBunLNmT3P2R'
    b'ZXIUrj2+mZmnmicLPse1q5B+oyfres2cEhJ4LnFmVdy6fmf3Z2i9a/yRm2v6HYwsOgXm+HMyZjgxOLhWtfnDV+T7bahSSHz4zQ69'
    b'dSXNemAkfL39QSHsZikHrKMqomuSFE9dvZ12WOZ5Uh3smpLSWSrqyfBuEVVrpy5xIXvtHOOXXYWHXXSQB5LnUL9g49pvpfkCelfx'
    b'wsV2ljX+k7tWVh4hIhioicRD3xNE/tUAEWZoCM8rndPYF22nfeytDrNmMZ8zAP3hy5ISw7f5q4twR3ist10nEeaeEaGzakWFZDCf'
    b'dDeX/SV9kSE6bXwf3GOgEDcOS2ztwd4tpNuu/zOOrgQO0Svdt1hEoIr2whKh/Cv7W83EPtLWVvDAj98aL/Px4csKCa3Qp/LhvnBp'
    b'cypXDysk3Jyf2XDfiEZ7QLx5llJYcxzoXwDtgZ7YRJIRIvhDNU2j9YQUR5a3Tp3MkntEOFGSeLExhSQUOSkQ+zKhsgm+LBVL29AF'
    b't/ussvN67EbdMqdWq+NWpVQ/3VtKQN8cB0cWET1QTaBnTNpR9gPNCPSwQ8UCFwiqW6T/bUfoj5AQ88tfATJLZjRU4DG0bMJ7LrDl'
    b'8sylMNOU8SH5BoaEnvskDAnEfUZxZYphK5Uq6Pqz58DPu+KyKuqkXE8ySGQ5zVRi3HElSiaYSoIiR052wFLOxOfP5m+wGB1PK55W'
    b'DlB5F6x26wyVjxAzW2dd2zA0nxnUaMXPgxFXnjhbqNWNaYz4L4RjOZIkNKT+Cl/YHhsJX2odcTOOXSejQEg53Fu7uUAVupc4Jezy'
    b'VuQMR7hgy07sPNrsJU2CxZ6gUzRspe7E+Bzy7H2Qnq5xRnxp6LuYAsd/ag7sgbnP8/N2E31ZOud7UQLEGSp9pZ7WodIqUCNgYPsa'
    b'ufd3Xp0XeE66eD9SBiVCSUEic4MobynuV5Hzih0yag6RZX1FsmHhoGViqCfUSSaGiv3SSaH9Cc2yoBVzBv1MeTgHbDHaA28jjwbr'
    b'hjlPb4EPRTLItIXq8NnysU8w0UNXm/kJFxCl0A+LNER/dIOywZaBZenbxNaECsSjQvPFvz+wreQs3woef/lQ7gctQwbMblp1oONR'
    b'd8oa29+qWsw5XRS4ooDxTqdS8uCYefz0yMNKVhs0KFVBMi8245RVw6fkVQerm3V28zb162D9byczLvP/LLs/47oRB2DYVnlQIIFy'
    b'+jNm5BRhQsnxx54dK1Ad39CYvyx9orjf9febKHWQrv1gFXs7kCz0pWB6AEBYsytwy4FauKV0S83iM2QBnfrm4umZfSkxMOcT72eM'
    b'X3I+tEzIda85dO+eJEU2I6NJDNNTCGmBnruv18HtF1OfteEw+Tei3QjPQ+oX48o+y1G+VFYBWw2j9XjB7NrF3XDrMM8FzlSQhY/d'
    b'+OUZEcaojWEjXawyrgBIyynRYn1Y7AsR0EExKQhopS19tlnWFAQAKgTDFp/aBBGqF3zRgqlaPSNmLPBK4xgdtJFQT6Anw/mY3hgZ'
    b'Nz+t6hfDa1iI7DgN3buuUMdJCzJMubfncpN25guQLzzTdJo5eUgJr9c23sMl76/0+7AoxPlSHBGvlDssT0dJ8ihz4R3CXnMg3MV7'
    b'w4pbUvIOgMnLhBAWH3Gb4JkWP5ep50fCWbZCezV3YqIYW+LBRENA58V3ZXL4APv7S5oNP6lsW6bE52hICsh8i7jrZ6n0FkQ4Wk9Y'
    b'PnCp1bvyNhpAbaztDqQc1fVJujKcdzNGkTD1lUgwzIsgqIqzjg2jUt2qWRUqHCU4nScbso5Ib7SaR+/xGKrfS1U51zJE8lpoLmpb'
    b'2hdFN9jHiO4r+a2epGMhMcfMVGzD5PJg3upG6Qo8Eis85oiT3X2UaypNXtREFCruYIAZ87okxaUxI0H+GnIfAnXx/JsNknSWDsUP'
    b'QdrrxIrX9OgN2wNVHiEdbRO/YaAdEy82NoVdDbL3WduJLmenxcqtMhAP/u7qOsqPjbiY5fC0sWOwnrBLQDIjQg5g71qOObSm/6f5'
    b'ND3sxW1D/LP0n5dgugc4vWhQ+DB4mbSV/jV+o+OLbDcDO+10zBHxFlGK2QFBO30JE5FOXmI9yhUOnDTn76dXymVCA7OeXtNQFUq4'
    b'qMpDpD3rEsrA8H4VZ9S9UHv9dZkgOJhV+kkXc/+Cz4Hd3tmBZmUqWcdxrVzMQG6/7pwSTS4BSuSomx8blCqzUNnWZdPNxOD4gmk9'
    b'j4EFgbDqI0J8FyysMvVsVD4LssMVZv1+erwgtmXtiwcrPSyl779Cfl8IKgFXJp5M/0xXddZqLp6nb/oqXn37CoySt3czsENNcl8p'
    b'EqYcccj2VAtswjH6N7bUlhIphW5HQ8quNmmQBeVnZ8pFRBFf/Epyk5i7IMxZO8VNEPRkv57OANYa5eOmL3EL39zPtlCwkNxeH2pi'
    b'RRhVnWFix77uqeAt6uwNKABwBt0TwqWmfpURO7Tut0fCmVlpCNnOyepibQ3eGzzT/HKUdoYKy4vhMdgsNf7XqnYsaEaGnzQHVduA'
    b'Apvgw8ij+/pOnwfKPFHNt5+L6IsgJSsY86PdZC2fiAJUu3JLb8j1S0Pd9cbo9k/zXlo9uJKQ42W6Q7ce1btjryl/q86lrOf02RTt'
    b'hmqsJtI+rIn7pv1TUXGLQKqqGmxnmfROYo2Qyj57uEZ4quOH4UGNonGnIkX7N3H/EEQ5VKXk3UBmCscf+lAtg4OaN5oRdd6zn133'
    b'j+Qmzqygu8Cyt4qpQxJXhOCN3CeLs2rFIh/a/EAF+Odv6Jj38VFLQcA6xaSqes8oruKlp9Hq6XN7QGOCWWsiT3QFAAcbTBd7+tN1'
    b'u3D88JuBMQWJJAvNv24pCGAXCKJ47523pDsQdb+RXld8Pa/os0FD6LK0kbZ4Ba+pBFDgbG3jYeKg9BfFJe/4MVGgTbIgbYm0rXN1'
    b'DApgotUYtk9cuH5txut0mgt0sxrRXHNaH5BgYwxLTYkML/aQ7cfaVd6zbMcMp9axF9FTdZ40hjAqLZDcLxYpszhW5wR5509G0uBY'
    b'Ou1PuMEC0Zr4AiuRvtOgQLbP8ch/CtzLHD5roxAxhIZjYiDoCERJ/SlJJOyarUpuHgt03j/c1FvWtb+zMZFgQ5WcnGlwnU6ElyND'
    b'/zEqOTXpI3pnUiTrrV90RWxN5FOjT4EBCW9UrVr1eOW/rovLo+mvHP5urzoD/0o+emZEVJ3vbWwiiPOx46zJA3liTVONQbaw0ZTe'
    b'SBS7a/YhoYTcwIk2XbzJnuXtoXhL8TyEsurfLVhXcRmZXn7+piHt21EZPIMpmqyC5WSeRqEdO0NKvmP9ekvhRX0R21Bzt+i84lBi'
    b'smjRFeewKPNcA9HctKAtkGbH76mDrt/KR6m9y4NHCWbPcJ83GiDmnidpsehQXQYyKd4yFv4ypmbyQhv3+IYS27ahddoZaTJZMou4'
    b'7SP/o6uQL/NKSgxb0VOEOMeHhWOTVmGSXU1Syi6Pe+jHeDTXxAIvdZP2Ak4xD6zsjeiUDBj6pprapixObYU9fZWwI8pzy8TFD0vn'
    b'gaMVvcz9YQK3ouYymIl1ELYtslD7GteRvmzT9ZINFZkMS0x/Ds4PaxlVQvpa8V+/562+brce916Omepj4YEoM5ymno/WWAGVHvNy'
    b'f1Sd9998FQqtfRrqxCO9mgbYwcbxNLIDQ46qfjtCpepzWTsxgUgRtJ8Qs0E0Yms7TXSD6jeC2+8F6PdMtGUfkgnDaj9tjJ6DgwkX'
    b'aiLltOkAcdW0T2Z5HSURhqNQQTcb4k6cpLiSHUQXCLi5zYwnwmB2prVnlTUUjCQZESOZsxonFzISBtscuhgRfnqlENiKIa5t6Kgq'
    b'b6B3CB/6E1xMcLYmIkHid6iWlIvB1nZQ6qfzfPMSbsqCNhpjBvrt1qXqHXl1th1uiGQGdgqZ1XOe+MI73jYFJs+QxMZQOPedywLP'
    b'ALt94bA5w2dIGoflzNNwm9dJy3C0thTn93Oym+nM0xYTkbRksTVjXCvjF8oFzuQMIoJ2B1c8iTV96xxxMXyfjO2hVwfEMeOgGQc9'
    b'5JgWzkxIo5N6OpnOO02sIAcF7/WftiiOEmr60ZAzrz6F9oHDvgs9WJW+UnIO4QSons9GKjM5aQf4tzQqKLZhcb+le1GiVkt5zqTX'
    b'G5Fm6n4fzz4hHrgy4w8n8TaSfE93pjNB7iusTFDrCBjzLFH5Sfdy7WADWzuwHJCSGpIwrTiwlE//DtUlR2rRx/+XYHRUCIiptprF'
    b'pzN52Jp9TDfR2xeaHK7LKrXcdvTrMIPrE/LTL8i2jb9mcfG6A4mSIxesBsuEzlpvmk/W3Y+RU8bHVtKFeiqpnFm9IXLw5K39/oRv'
    b'Rv41v1tkSeWusrcd11GO3gEs1s+EKBUNAuSVRs2fUWiZrHZhPukJooQIdKSlFpYGplwlKhtQ1H3f5H875dzL5P8ZgAm0Lem/P+xw'
    b'8TAwZKDQjN9nVSMOwzgWzWCrWWuiCSBPuxrqta9cNe5XSp9FQgT0w7fMXHs4uHQ/2izFgdqT3ovG6ETKrbTIHA+KZxyjxIeVVjif'
    b'XLWXKQfVYEvpaHnYfsYPXTnuoAzocRsrvpteCRvJSAh2Cf1b07I2EbJkqc8bBeh8hZLk7Waz5x9N8u/3KJvV61axqhqeYckyEnu0'
    b'TNvmhQ+UC8qtgVsI1STo/6E1VR1tslyMKPW0Q/SnH7g6GHNzGJrX/mAWwWXJ79ZTEzpBBeQIajPClPgKBi0INIghMgb/EOpmAzI2'
    b'D8GOEIq27kbf7Xqp/8k7hYizoCkWvTv1Tp9vMhCyjnHREN4eG0uwU/8+ExuwJ+f8Ek5KvNiq4JkahSfPH1Gy7YhD/YaHpdg8h9Bj'
    b'R07Id5mvtxXTy215lccb8gnrdIRstE1Foq8vdKFLOj4XLqLMhaZw1OKiKGeAL4q+5utqAdrPkkvcH3VeYywwsrcppZxkQn/zuQJY'
    b'gtmBxGzX9bfPP8KLLcYDTHw5Akw8Dby00vfVSMTkSMXE9OQA+5YyDAEtHWl0zM2N36amVI4Clcs7zv4xnBnTeMej37BXfUTe9BJQ'
    b'H/72XHMv2zc2ij9sXOBcm6e6LwcjHji/kMFJBNrAJgAGtUSBcT7VQ//Oz0Rb3n9f5jFcZ+KktZ0l0TRjJmOvCwLl+Q/4PMSs0846'
    b'tycRwm22xtq0dRtP4wixhc87OH9M9xcBLuWlVyGazeKewCjaW8PZYa0SJElV9q44H3vOKpAZt/2qIpuAPUZqZoSkjIzYKdWLlx2F'
    b'B5MDlxO11LoScDLfnIH1NLS3PRZUXu4VWcouCQ5tsVYjq+fUHgYZldAoTg37dyGg/YFN9ynT9Gs1KJQoVxHZDKJtNTXSd289apom'
    b'TQJOQDQEJ8RlYXrqckSjaKbsQlYRMlyrOouqD+9nmmawwMeT8Xh/0KG9k3UUXzBVj0u3W+x2moke9+GCfAm9NGrHk2xO1d21bPn7'
    b'fJZsuKOGx29SWZH6KMu555ti/vyjtPAuBppHRkoOsUAap4YUAZXVUmI0q98Fk/Q8kQsrTgF0DmXC7Ue26rpO9nY5Fp+chcLHD/79'
    b'bPlLT1p82XOq2dwPDhLqYgkSlOCUYLzTn74s5Caff0eYEO/Rn+b50Qd5hfeu8Q3uJXveMq1znaKdQdRsCZ6K59dRE+z1FGiy8BYb'
    b'NGFshK5xgahtUvp0AonbzXVKBmvm8LEfapa66YyInvQGk8pNqGFCu7h0vvdR2kdTrN0wVi/UWfy9SAcKnKuyvkyJZmY8BczKSbD9'
    b'6iShb91ghyXgwrWZzylwxUTB5MFIr51V+sOUSx54YINcjCcofkyomSngZZRYEjWIlyLG1qwcWFHTJPyGp2iA5G0osRwlriHrF5bI'
    b'IwcMaT2Nw4z7nh+nvMGBdfM2f5r7bjR1fQ3vDV540D8tWk7iQ46qg0YTwesWO/3pSf6gNq6XvI7S/vny86h44mf1KNV4Xo9G86YZ'
    b'DvhdKXhHwUWtqfjwP86V73K2i6rzFsszgXVFnaAEVovAIZ6zGP+kOkL7zH5aVNA9wboI+R05MlQzTglLeoWSAazkkqeAYB06/ISu'
    b'J9l1lUHEp4vyOLXNZW2lYW7BVve/r14syGMyuItyHvMotOjp+qCQRoESKmT3ibEjPeAGLa0FrzVpBOwIjMUZhDcQOXbuawavVnlp'
    b'LQjejrpJ0bHZXz5TZIG8nS0FR2pceYug8VshGYY6X9sGOM1CyCMw0Y+xysiQGSXVVpRlIIrfaFiSJll7Sd+RkcYxwUkGH+COKcDY'
    b'nGpFOJBq06a6gNCEZLwbAS9lLSuxp5j5Tvs10IPPtuGTmNxnZ1yL4BiFzDoYYRZBmkEVbXkNw+W81Vtc6XY8Bhd5482gwKJE+IED'
    b'sVObW/YIybAjW3S17+9igDWmzvBCHanDRQ4bHamxAOciALl1MUlx6pmjIEeyJULY3uq8tomZp/y+XqB+TKAFaQL8QCeM0A35V7Kv'
    b'IZPjh2T5nVWMTCQs6RykrOQz/dsaxBVx6Y/TlAg4yfE8ePO6fhdSpZ5dyyITK/T4+mJgzBPCZR6tkAfYTATJIyLfZOCcaYZ5R4HX'
    b'W56qJ5yITLSpFKks/XL10iQFBGFifOGOxC6cu+YKlgYdGemaKoweGZWCPij+OwvlEMzNy8BXM12WHZ1fJ6111iA2Pf2X/KvpIMOn'
    b'UAYySGJBAVnZ7AwTBXmOEhJcMAjkw6PVUzg6HSulhsrhmOF8yF+9gsxk+KBGCTeNKyd7RE3n2Y2Es+8I4XzNsaMOt7OC5ngSoyx7'
    b'HeQuXjtBE4xc5e634X2MJd8khtE84zpxUOhQxEXt97AqM1kwewQKThZJj3cFxzuHaSfV62zw8VlaJtrk8SKznuIwdcQRWP4TXSR9'
    b'U+4LvcSfibBMKaJlQEIFQn8rOMH5AARx/o7QYvgOLFAgL3Ve/T4+DYEiFE9SPMULzuU5bY69kFIh+8zB0P7LcY8q5VMGrHUeqnt3'
    b'JAW4hgTZRV50XCXXATlbNg/gldX5fGNBcVseMqsTk9ZsVrFvT88nwZQqOuKGWkyJKT95tI5CNuxPVPXRAQ9iXz/f2eezVmAG6J4S'
    b'7Fc0Oqdax6b6pJoHTyemNyOQy023ZSfVT5f/nawOcAzsAnxuj2rzH9apHv0VVSODl226edPnaizdh6/up0UQp4yuyfMUfwm8MB10'
    b'UDOmwOS+ExazkM2uIcGLiTS0pFCjQQVdhq6SZh7kEU0jILMBFBuoHiRPE6vJvt+hsh2IesFyRxDdwRSrm367CG8xQPnBWVWfxeyZ'
    b'xXqcg3cAzL2M1ZolD7liXxpTHlYMH5/v1LM4zzdgBT7eSvRQ9ZnJP9F1FJw53tXQ9oDU/g5moCbv89+tpVhDc5ioZTKHtYu9Ka+Z'
    b'ZINjd0heIi34Pq92Z98jFXD3O5fefHsYUKhnSK7VO9q2zDbJXdjGs7buQeSlPWSChFxh96EGI+Cn4YZJvFNpsZswSMAdEjcS/eWa'
    b'a9kwMT6sSrady5qm1Cpp+LlYRv1xvL777vsutopTMh5TMalAhX5kAU6Bjj7yRAHZy8nvV0FECsOLMlXIwLXeg6R8Ta+UXxcex48a'
    b'r9rZNUewR4J8pu3IL8P+YaMs2sJwK7+DwwT64qm70IZMEkx5wyxzJ5s3KkShq2EZT3ssYz+6HtPBv4qyG+LlTwzUzrQSBFpUbO4T'
    b'Ak+m26hpu99KY30lSD7vRfKlVVc20YWfQVhTUWUlyWyXOjQIlBDSp8mlwuH+DkynDzl3Ig05OxGGSd+lTbrgYiHZbCe77wI/lsdx'
    b'qDVc8MIJnv6FhfCiusqZ02edo789cj5Qy8LtEFdR2eulDj8aP/EZX1kj/uCg6isSXa9a1XJTAn9Y72zpc5gJDPGfvVlYKlaCqfsu'
    b'xoYQQtWy051Wj5xfJ7yxedsjdb6xZWnWc77gq2cp83mWSzzfJYt498WcvAbB6bPA1xXDw/IYrNr8l+nmMjaNmLqjT2PnUe4iUYIw'
    b'H8IaQAUE4+XZqK3yZJtwGA6DYSWhi3kw6c3+GRd0e+0qqPlmNVq4Oy4956iiY7YDHKc5cL+JIyWX4e/TLvTzntI7zbUWpxKYJF0T'
    b'fVCO7eBxIe5n74+7zr7S2boMazgqQuyZN+nq12C/CHpsDHpI4Rbamq3Tkyazx7WSIDX6zzu1SsHSI8N+2Mfixe7goVaqj6oDHyLz'
    b'3Tn1clQN6oPOlWpWRLz1m3S0KsNzj5jv7poS9I41+0M/A64buglVVJprQhOSrDUz40+FvQb+XP9HB0Xn41ry8DqUZUvpyfviht9Y'
    b'PZr4oRbxY5rRgBwVgmi567DE34Mwh8f0knGm6dCiU/yeAyt4H4jtlyo1VXJaPgB5Me+JcMcHDIJzmy/zEdlmPXlLzDtAdGj9HDoV'
    b'VwuLpK2ASj7HLVNNTAm7Vkd+6fK38P/3e5wh0OSb9Qn8m+fjUqIAVYgHnoji2XLLs1agHAeFQn9MYxmbiDFJmWaYefF+RFSBVyxO'
    b'Q0gaGu2buFgrHz313cl2JIHz0m3cU3s/xFhebOciVZi+5UFrCPAhLH/FyEyVBEt4pMOfMG5hjGs7ZYq+gaNH1SJd9NgH+GXmW/at'
    b'ZDw/lFU/JH5+ZdJvHfvys+S9YrG5TKAIlk58XKo27ozUgCHhx0cS1QkGGrFeVzPgzrZuWWBTzX6PuPGgsyG9/tMkkvywRCJPKiIF'
    b'nOjS43RxdemHuFIFRIO05BmShpCRMtRZ8osuhg5Gj9gtDfiW8oL+YsigvbbInRv+ELy+mNV8JG4/vImXbbDN9gqatsRypV6bPZX6'
    b'O6mDjOF/tqUf6IGMaa3Zie2m6GohJxdfaE89ak2JXafdMZEESG4+hrFQco4ibRKZSVak3w04dHg3RzLFjLTjYxA864dVf/P2dYha'
    b'cIRLE654N5a0tR7PCQmxzyzX7hYAtTeGHKDvEO0oAuy/A7zgrM4cURXChspYjjl+kO3obZHxCnczgejKa6pmP4tau0oytQj6JlDZ'
    b'PVRzU5/cVMeOE4z/CtkW6MfFUMMHdPU6flFpeIEiD/t4+1f8gb5c2fg/jdKpsLE3oRQ6+4uX7xvtxvpTitLaw3NMqTs7EDM8qr1W'
    b'ccWGE9UZ6EZWShG9ugsD9nNApNTHWtCna2Tc5vhhA4L1bklB9+M/ma6zHjnS0Z9QH4rCIDmHCk+rLpp7iynkNQBAzU+eC5w2axNj'
    b'wl8hcmGhT6Jp7bvbH2HzneKcrXW35xNVYpn2SlD0U0NIGYIgIzleLxv8uyu3aX1Be6leNfbnegsDKd+yHmscJr24VzGolaD5dG0y'
    b'uAFp50V9LgOzNBhqjmA0ZlrcOKWNx2cjzSVDHfb66yamLTY8T1voGbyqJUDuwD+tC+XoHyHLpU7CyKAmV6WP9e4XinHVehte82uX'
    b'MbHh4P6C0b09WeAihtX8r8EytuPAkIfHPkHR9+1fgij+07aauazTarvvOYtMzmMwFnH5Kjfo12YsTZyXmU3ak4s4WhjhtkcvyNJL'
    b'mWQS8MsRn3hP69Trzzd8ubnNK26Ibx/Eqarq+2Pj+aAJS0JCHsvv91HxJ5FO79/m588D2Jsvel7QZCZhLFSoRMxrwXpMGO+0GsTM'
    b'Es+xPhMY3vI/ZbdveM3zYKRZBMkObxG/lSUg9L4c+81gIIP3/H6fxOpDe6IgETYqzY33XIjSoAW0IQSwez7fb5rWXcj4lkE3V3QQ'
    b'FMSxUPrBvlBv6rN+3cmLQ/QwWql1hfolaRTaUw11g2+oA88bw4BkPI++uatJ1AgyR0Y6Cn/kUHjSYIXGkd3U0C/TftWOvtIXG2c9'
    b'CXJFeZMhEb9gaMtglfxxqKJY8ddE2L/jyorbjBCGGp1109TVlsNp4Gw7F12te8sv+CjuPQlIHG2wYJrMkAsvNVUWqPvl8lalCTEe'
    b'e1m6M0OndtyJk1jQNfPqKeaLxAYMDASqkau4vD1mwkIwdAXd5stohlTlU6UGPqAQ+tLTN/lOexxKZIEIUzUqBzP4K8HZmEYGB/8R'
    b'PmAuo58smBXh1H5khGV4ysWQELxRcWbCgAqaCXl4YpwZ/nd5ZH4wooeNAUvCwPUkmw1jkcFIsMmkan8HYyP4A3+m4q0iCX7ATixg'
    b'AqHn5B051zKq7E44yTebNXO82US992ScW7ZMUSypKWqipt2Wfa23Spbs/gf8wDpsZriPIL7zymLrWqmAJNFWf4O8ONakhvej1hCL'
    b'pRo0NBd+n/gtaU7G01fdDYIS43qSUhFD4xacj6TBqUe5uRnvyt5DMTw2u78aJsHPUfw4A6sylQY7T0XJMEZdhVmCLyJkbH9MFKPC'
    b'MPWN/Rk6nJ5q5qg9+z+nCn3wx+l0FljiyQrnhDRLjwNpKa/eCNxB4vBS7JxDg2tBlcv6T41TfrmchUpM9+8qyqzzatbvN04jX1lr'
    b'16I/HJbMDlSPbdLSlQifjvmk5ciA83kRa3k2UudZa4g0jwIaGvYTynskPOp9a/sqJUJP1EoCYfuDQfVZMV4i339AhRuYu2iLg3hV'
    b'W+4HCtIB0p5azSHTHfFeMtVizaofjLTAe4rlmicLfn2b1zoJno7/N408DmRnhml079K5n4krOWdFBbUhEIf7CHmNzyUCPMYCK3iS'
    b'yjsRdoEoQv80aWLaSd7KoKFDP0FpahervROsv91Xlbry3HaVagiPf29qD+LbeQvq3o7r3aGapECrDowZRrb2Fk+Ck9p3KVByBGDg'
    b'A+CSD9rRtBz+XI8OH9W1ZZ4+vOoGP8e8r11pm76sXvERBJ4uiObi7vi+fdtz5FA6iD1bFi3byMfRCBz/TknbanL8fCDlXbPS+Uov'
    b'GnC/4b2VRvk08+vrmkNsy6hHkY9jNl9TjS0fi+QtK3Z9sjQS0uXV51wHdGsmQ54pr0YHJsxJfClg+8qk9k8P4wdruOigrf2/Bpdb'
    b'Qa9bogRcr6fzom9LuVtvU2+nUtPzoq984qZ6Vw69Bz8jKFzW7lLf395Xbx4Fz504urjumuznSqboaCsecbQifI4/z0S6BF1nls9t'
    b'TqmJDReHS7WqqAnLYgHuIvn//l1UA27QUYBqEm08Cmv5H8bkZ8APP8pYFHrEyae+G9FVjwY4sjHADXBLKsNtXHYEYzcdOAY/0QeN'
    b'R8OAbwiCLwnY5wcSckvd2dYRB/jQXpGFvXfXtt68UAz8tT30BjK+P0MYL5d1DyIWiESdYwuPkcR87/T44aa8DdLaxPAoWORx7BOy'
    b'tTX39KfQj/ktBXCrQ/O/w2MoKvr+Vn2odWfOrsanhRaf6jhwHKMPCzq+f+O2+6DPmkuPcPifofQXoWZUEBy3H7fb5YwX2WWYEsKQ'
    b'I/V6yZehp++1wa/HyXddam+s1Echq+e/in+CZS0IXFBBNRU/rpweFlu6B4Hd5wKMv6U9zrIih6FnNlholjja3BSvFgicP3/krXBC'
    b'RlQQNCU5HdIch4DRNa6gNRUtiCIG8YZDfUlfDpn4blnOa/i6YDFx0wOGvhwkaX90RDsI6Cfug3dO4361GW/C6c23lOwU3LM1iEy2'
    b'bAZ2Tn1kKEqZUZgCTJAL0vBF+0GBoBmQeI2VnX8JxzR/goaUhfJzZc6il4TLNJZJkhre7UBGHxEqLDgZHK3ixqHYDNRLeZpyQjyM'
    b'akCYSf9goihxSQh7cA1OoF3vb4Xjrp052exitrI4azpoN1bPGy5KeYmsdsVJ/vC2NfG97nCZvO+iw7MOjswqOsRr3CjQxafWTkUv'
    b'zQJ/PvJREIDGGloda0e+oD833LuqngIb0/POrwpp4Tbr6Mn/+jX21+0RrWYK1ojGcA5a9LhXGZpJWq0403OranKvBDs3KPvrQprI'
    b'fwY9cXASvJQ0KHc5H6MbrUMie7WFO8FWy/YqR0ZM6FQzti5JgUjUNmOgVIb8I5FSDMjpi2lFPGDFD0+GQT5S3n5AekAJDS0lueYG'
    b'lriKLJCV7UmLhnBMzi+Jb88u+5JPL+RTyC9Ki7SZxFasIT6NxDP1jeazP+n/2xezDt0CuTFUBYUBvZp0jcKc+EJWgDHIEjsEOUp5'
    b'dJbjzu5nyIPWu+lluQwlZRLkZ5E4SAAFZM+Ip5l2Mj+BizpLj/VeX9PwqPIl29egs9cB3TL1/zuRaZq5FFSW7Jz3NzH7cTs49xjs'
    b'3OKN47S7k1ZxvOyWq7oxvkcXbTyA3I84kT18wLCQYe868y4NeRjNXE6Ru/lsnGFFMZVSdaVU40fZQIkfeQWJ2+USDWZb4voKsZgV'
    b'v1YEQV/TljZkIkxaj++2I1m4LuTKzF8p81FnkVJk8T2uw5ce2ly8Dvw+R/JN6slhyuYke5OFezYhjL7clO+1qrIc/v/whOu0w/yL'
    b'o4TE30Yz4Ai5KWswFnh6gxuYYIKR8H2jQAUhxIodMqf9UPdbIbnmJWdHBTl8+NfDDAAernNFI9wOfq/fHKUkCtJx4eYCQ/31QF8/'
    b'vM7Kf/MPdHHt05Fuj4KwfzbuWhwNZVIKvBT86EdH2+nFNA9YsjyKWHf0ob0XIAw4DUlmZt2zTIJF5rBHuYSgofvXKivFw9UEgJi8'
    b'RKxwwzdqu/lz6z74gI0Pfl0WfmQGypzoV4cTBrzO4l2NCMR+jNduXaEY1f43je6aTBP1qLIWKoT55OhSugWHGZW96gZvhDgNFuUN'
    b'KoOdJoOE/5aIWwMmzAeD/YGyyW13aCraHSJbRbbDFTZuwuqrxckM4vghrTNOPMSkQuYidDMCG1xDbQwLz8jmZqfPtWAsdoCAIor0'
    b'WvMLTxe1TIhZkkMh4+j6xSHyP7Ovxaj6HGUQ3ar16gbiKdarx9qvr2MvIMnQB2TgJuWbVSuGJQ0hALcqUqDwpnpnbzSf+o8iGfmX'
    b'JgJAjgLjC6VHPkKHBF/ZuEbyIxfZ/dO/Fai0Q9U4WQ/zsGEPdLMZzP9Q+LdWITVlAIXoZXUs+oCqt+LP35euyL+AfFsBjbPAcesb'
    b'asozZmspsc4TTTLI5RTCqIXpxagKki3jwa7GU/IvPnao/ywCovrI+rA7VAI7qZ4D4t8Xsh1vg4sP7NWn1qwqxncrYNHh3gYO65vj'
    b'f6iYVTHgO0YzEfJbfLIsRU8GqGis37jLfZopFMGWPEcKk5DlPSjjMfDCB+wicljhA4RD4h4gURQBhi/u8EH9UyAVgp2Wr9j8nyx+'
    b'V3XOanbqfa1P0U6OoYOunyxdlfDNUcSLIfRv1nYTiqmfyhhQoV8K+y+IIyyUTBIvYcoutYIWThERLuvUNp+I5z+ReUf3abbhOkM8'
    b'Cc6R9ixZh5WvLz0X5lavZ2PE64gSsFa3Nb/mC2W22mu3L8iT5QdMtZ9ZZodZ3n3//y0Kg9PPhwbf57hSisIQiEXcEXfeewJYDVVt'
    b'ibzq/HGl2fPWshmkSp/uxh9rW9RF8zFzGlISEvIe6DF6wSmOVKOQSRa6Xv3+z2xLCRyHKaDe5nJESL4bpTM1ONou+qVGboT3I8TM'
    b'Tfc4OuLQE3cuJxEfoM1kaou+Y8YH3O8r0NT5qQc0IPlfBcqQLsecuV4M6D0jmkL0OqB7PHcV96y9EjsBNKA7EQUB3zxayjiPtTRY'
    b'T6nHGj9p+svLnGk3DgQ8svOUbUowWWJJ2p5cZnAW/Yb2/P8ftyvgV2/j+wpou6MzUMdV3dV2q5wJiBDb+3le6YAWsi0hdlCiIqcX'
    b'sPJRAQnzyNFINylr9ri8EsALPmZtGh4EMjst8YiI0rCC8l+FSPiv4n5azxdGHVGCaLL6avaJCY1wRuHKtY9K9b/90HBVWrJDkpuD'
    b'ss4rpaeJCNekS7XjEJ7E95d68OAqDM2Tg7YA4GdZeucZ0MjT/dc5JG2gZ2AHBAmZapMELPz87U85bttMmvSloEod8TFsmWpehOJC'
    b'XBGDfv+pzkerVMBXNuI7vy9XUHuTbn90yaMrw7Aw+uy8t1HsgVbgawrG+NCikxl+JKQ8E3JbGSBcfet3c7iIaTEGvf688E1mYM/w'
    b'4CoMq5TvlFqqLHq2LU3ypbS6wUz0nNSwHbf2b2U5s7IKxNylS1YyzIqza0+EwYn/lVb198sOTYEMB2wvcI0lbZ3BgFEmuGiXPR8u'
    b'uUM3Qp4SnUPgWeUAptW45PXNdeTAFxI9us4mHrJP6/9GhlU/e4KvEZdsIydUyZXM0qD9X81B+7AdAGV3X7lD6dNfb08nF1fc6Ztk'
    b'+rureayj8fPREI6/fJn7SmxE1XDGaIJS4FA1T0pFOpilHEl3sfDpc+t1wozIGAzw/+oMhOJGuiTkRdHx/ez1TfEgwEcihu9PMCp8'
    b'b6mBZPqy7jVppJCn/h86g8e00U6dKunczcd99Jnrddfsvjy8/+s/qEuAZHTzRVpQcKHhAdye7x+y63pn3+TSE1pP6b12F7ti8INv'
    b'qflvCMp1GVLyLhqZhztiYGJNKNOR1P/4vsFOlnTIDiGZuLGDJ8S7j1nSi+otkAtIPFMJqNiqXUMsqKTn9i1b8tR0GaaSF0v3oiRl'
    b'0U47OtGT2ydKYQeH+GXclqEigaRN/W/fM59mY3JVX+eCuQCvhbXdq7/L3KU/5kDyR5HND63DxpcD1AVFp6O+UHw+fi+1u6czJCf2'
    b'R4NIk9w+N80J1gzdKTjxrsvD7IzMz3sTPHn4M+wSm0LR0HW8emkJemj6KJaU8W7A9AG8nOtHAT3BkXGwUz9COs6ffwbfRdaybj0O'
    b'+pu8qoZjhyEMvfT9WAQLGv6nr7Ag/zxemGdQ5nqOf745fWh58N8Pn7hX9mfAUUcRJL/rfKX2e7uwkbHT8w/xFnRWKb6W6o5jVJnD'
    b'yD1Csx6g2k3hQcrKFnD+RmOuEdfakf6uYLLdTKbIgjZbhaABGC7P9OrYFDUeM3twOmqE19wKdDcHt3mcxJSUOD9vPKe8Txb4p7wT'
    b'cEezsaQbKv/nX9xC5UxeN1KF6VW7NVbg805+x8HAoOWA52+delUhb7WA5RlMiZfY3Fnrh/VOk6866kSJanu/ObTXeUwlw/SvxZg4'
    b'unwVcLmo7b/PAVULFilpMWj4jQbltpnve14GWShtEC2KonEAcDUL9Z0E478BuezQdYZwotn41zj3EGHuCwwJKBIzWcG8I4bhUDPE'
    b'GofEf8lEbMMNR72w3p2EcUQ6vhKUDwVlX6Ra82u6qNfF3QYkoMyXyhYSHldseebvn2vfvLABMR+dx2RWhIwHaLYH7OAU/A7+nmpl'
    b'YaWORrO+0mfaMTNrXMTpav77btvvMqOGlO2O13rTth+eCye55VljU6/L3nOfUYsC84uBhO/yYgBDqNOzhL5Yk9nqStEHK+I/kv3H'
    b'dAQIkuYbjxKE0MNBC3cFza007J+yduCzi+dBpPftJziTgmsj0Qba444UKarQb+iMBcRv14vbLzcN6PrKUXZt9ulKGqM/sEC3+FhS'
    b'QEyofjCm5u5LOTQSLCoWWjJHZ+qFT3+pYN/QZONFS+QAeW4FAp5ZALYjJwvt01qsvx85AWtoPryMQoS4VNvnFRqMA+/h014b9I8u'
    b'Jv5P0vIISXullERGDo3zEgDe71DBSPersvz0+V26GiY06o+++WujrsUak5xpumMrLHGGIaCCmVBDr8Fc3TrnltjTrKyp7kvlkzfj'
    b'FLNRFKLHTJssPqARgUMDH0BGKbLiiF7g6KQHVev7vZG5sd9/NNWG6bBIUCV6MgSlzulZqkESFPekhRjgnT+6vRHpvoDuvLhHVEA6'
    b'yGDRy0HcH63zYWiL/x00YAfoB1RDg2uia9sn2RlM4RIW6xXq7Jse581zz9lJZsmZWslu+5MBZBWGF4RZeXerPdD5Ynpn+zPYAUE3'
    b'H3G+6r/hF9EnEzSgenPF7qlomDer3+uLomz8sujWz7wvrLJ/ivHiamrQiULdO+ogpysIVxFTvOxGH0vQEJLG85+cewBzifUZcdxs'
    b'/co13FyUZLfu5+LPHb67OWuOJegTP4Ed03k3+NIIGHHb0SCVZCA7V17YA3NEKR7eoU37KpWadhLBliu5lUcJW+UHY/T/O5HhA7a2'
    b'A1+qCLtdWaeDfz0Noz7iwMFn183qFSgPk90Jk0HaarJbr4ryUYMUTgZXPM/BKWqQOkm1dO3Ewg3JtWEYAIzpFdSHyRMyftiX438G'
    b'nxmYgTTufq7dqEItjiYCVawEfAqQpEh813nSrHe0LIXbrzi1t3shd2jjKuyWBtbWlR9kBT90QkrM92NzjFRYjf4thqT/DytUEKIr'
    b'x29kpsE0Wtr1FBvovKYON0xAsE5cs4RJMiqb/YNB2F6e6i2idsgSfgXSvKcK/gXlaIx48ex89FV+udDYxBEfW8kuoUPZ/5UQfV2/'
    b'ASHc7oJvHcJZ9JvxqK0b/D3M50T+iHmFAgH1uQxFD9svFEV4/KB9TUdbLsy8lrJgQn5GmYTPRQ6peZPElTfhf78NHkQPaumr2zGS'
    b'z4yy3c5WWNOgbc3RQpwrFa6FpEFr4x5zGh22hQ6xwPDthWSkpqXI8508LXnFmPFo/R9QsJ1td44FuACEvlczxWSVhbmS4fUZrs6y'
    b'zqEKGo9LPBsTIBELauBmKZPk3tmn8a44Ftge66+hy296Nv3YzBWePZPdISEPq5XBxrJWFaGHFO/HeWwsvp6R584FlDJPh0OxJOHl'
    b'nyJ9yIV1XY6J0ZrfCQYN+Ylnx7ik6L/jSqIsspBF5Xta/bnngYODo8CKU7E3ro0GqHeD9FygNTF7yguoZ5uZa3BHFo/ZU3bEy3f1'
    b'm+Ad0ZwA7RjKEh7T9v7++tG8LIC//xRNDbs9Z37oxrd85+Whv7nFU326+4RiUSSK8ypx04hMnbM/9QJKzr+LV+ydwOWCF3EvBY9B'
    b'MfNELw7NOgtoB5Cl9Zql9Wog2HC3rz4n7d/OyoXEdZd48Uwc1JfXxgEclJdWEEiYa1d/9wnc9dthyVfPvGfnTIpXtjKjELXjLy7m'
    b'O80tYTQP/BwZOYAlF8njMQqZWrc3wcM5n8WypPv1uwMSEwSEn+hHnVkxABIgt88ka2UBiZ/ef6g2R1I8IWEy3v6rbwDmvbscIpTH'
    b'MKZaLEpguuZeFdrkW8//qlfRtqJK5EhNgPrt2qPjoREA8NcGTePLdSyt+AEfYgGouhM9ubvd25q3YnxjR5MXFU2f1O2zIkfPcuG1'
    b'lhQURywSQUE0dFs4g5vE3UNVq7QAjMiQh5PGLwS4+noTmCDfXKxqBu88h2el18a46PL3b2pp2aPPEY3awNFkWzbCXze//BpJhNgM'
    b'cyZaQdMXh6Nq6alaKRCEmDbXx4g4zVL0VIporwM6oUWFVisrJWxCzrKu0uonjuVdptfMOPF+f7/gqadAK3LxSv5PJn76wzX9rleg'
    b'aQkGVPMDJ8LZJRjtdiW+5HnyzzcZqtphozuf/AZXoT8X2BLaJAGJHZ+xBIiIdlEExJt9gef79cNt13RMt2jvcMWNM59DzScNCh/S'
    b'qNr+MxTkZyNuZdwvPmt1TddtM1dkxfrMAcSwa1fHw9FTKNqNOPvyOOsl1fr7ksDgR4TL3o0dWCeX1B/9eSDtLC7egjDdIm3AhfVX'
    b'vLfCnB//VHHLa7BKnxAq4tJJWWFqhxV2qfY2wuevlamteMudZPcxTCKuNlzeo3OEhjg5h7Ac9u2QI1pVJZ1LePlujrMYTAYPiHKm'
    b'5xmpPOocSjcJPEKHPfMb2LyLN3y0MHiOWiP6UMgMVRKZAjlgZGWN5JB/UiSWT/NqBS2pUbDQWErl8fYMZrPHNM0KoL1QFHHc/EpT'
    b'f7R0N8Eie2LlxswlxvDAQiOvb6uNhOPb9HySXv2dbV1Ic90gx7fBDrmsr9tB7UWV36UllXx4j/6KK3vFTmuJbRYuKoIpuHDJs7w+'
    b'gKkky9n5oLWf4xUVgGTSKOOG8Okc3wuaga3Tr4G78wHAFaqKidneu9dtZvGPR2QBPaLIcjEstb9iAuRg6Q/HRWKH1uEL3Un6GteK'
    b'LdCwKUzCxvUJ5g6z3YngMP6CG59i8MfX1y3b/d5vZf68F9aj1xHN0YraAop7tnReK/xfBJ1h2wHmda73fwsAMbLtNfKy4WqbP4Og'
    b'keCEOL8EUVvkgtMa6jlwY0MDZDOGTFf4KC1P8lXY7xoZHBEKTqmbosYERPtFotQAczgONccGDI6Mz4qr/ck6nhjo7cuGRkYEcfWx'
    b'dumqnhGj5pZ6Y6gNtIFTbAxhYwcQtxGBr1R9ap+GjEilSVo/v3NxDuFsZW+a+RHbO75b2s1chPo/SYavrg3Qc2iJ86ep3k8eMdkb'
    b'J/1OpXCDDWIAwgoj1qt9wS83czG7RJoTsmUhvUtpxs7uj6LmvZqpN2GrA4P1Q1ZZeaHB51WTLODYZZz5bje//yenI1jcSs5MdLh0'
    b'jn23c5XdYb6kLoYZs88zuujO0k2wPuNpn+oJKrdR5aknOU3tnTHGml4wttnn8QTryZo7jti6deu3t23b9ozpj9588z90NUwlvLn1'
    b'P3yZcu++++6PRD8x/UD0z52lb1BH6b4ednIl8Awq8y9Uxw9Fb/j4L3/84x//jrNMLKThv12aupzh30CbFhGD8qI9K+GrPeqMK8Wa'
    b'TFCZYnf+1HnPyQxgWY3xjRxGhfLpypCAWFlShXbOEA6G8rBd2BVPe2508sThzTffvE1MAzP/3TvvvPP5O+9sIcbAR2KsSr4gMK7y'
    b'/5Ky7Da9adOmIH5v2xaBTX5ata4yEDoqu5k6qJv4B/r/C+7XWTpCef9AdFIU95KI/6Jfif6ls04cPLSG4btus8/Qm6E0bb1kr9tU'
    b'VUNHEPUz/B8G2AWcoUAyhNzQw1deY45U04vAI+w6dajs1nYvQXkI5BkqmGc96gmXNWIQ435TjHKgxICJiX5dhamldTyhvH9HmWnh'
    b'8g5l/050E0EDISz0X4xdXSPRtR9WmZPck+tM91VJQCjfH7y7bevfcu3p+4g6/oF6+O+6+D+RQkLtdYuZ/T0ndYWH8TvMW/uraAHK'
    b'h6NVxG5BSIhHCDJT/7qLqhCDY42NKDW+ocpRclX2GcpZOGiYMfMFqG42/o2XZLWLsRk7AfGbxS0TM9SAOUR/k5gb5oEsKLpqEN/f'
    b'tesO5fuFBUCidzxUgcH3JKEBUyr9T120LVwngV2utbmvrgLCGtHBJBz0G0HA0OKfi/6d6Br1Wkj8Ck3FRScGaqf7aL90iE6qDPHG'
    b'4+KRSlvj6TqbrM1jd6gUZHrYiO323KujzlTeiEMChfUZOEPNXDwybXPAZ+KCJe915osZfug3QuOix3Nzpj7VCTHGD2ASmM6M9z9E'
    b'N0WVBYSFQAxLzGx/VWZeDxHOUJ/P/6yTFsE55dmV7sn3EdqIKP3vKiB0X9gc/gHh4DLv+FRA/39I+rTgeqeS4Bo3qJ3uph2LNyrN'
    b'wik/9ohevSaxPcTEgY5QJfeDoQMJp5spT6kcruLpZSGgh2rUHJRGiDusvcloeVTXaBhOKA3hsUk0ERqEmATt4X+492c8vkJ0ssRU'
    b'XQWE8vwrEXlTmc0+VUBpuxAOPdT5w9IQ4K9Efyz6Vem+ugoI5fkR5WF+/f4HhkE+FUDDUboEW3Gdn/rUxEDtd6XbMr4/XfeWUZ4N'
    b'onMq18OQvWHmArfqOdceEtAi9pRvTtRzz479QeVwmLpsrYGYEa91iguh82gT7B3QdcuxUYcYA6FwUEz7Tf/3mL+akVLnlykfeRPz'
    b'/nufKqC0EBCJWVWm6ywE9Yh2v7n9P/4vkH7/TVUB4eHFz6avWTxHPF+CNZvTJQFxehKGGWJufBxYkbnEmu9JD5OZhWsrJJz3tDXk'
    b'Su3a2nh5qI/tYVZDNnaEpBUzGiwlTVpET0EpXP4wQsbl94k6SlqGMspzDpdVvZDhrlKbJSRmE/N9UYzSk4BQnmYN4hc+FTBzn56u'
    b'MwTE/2zuzVuhLABU5n8V9SAgYpjySxjf+c/85Cc/+Sc+HXCeX5Se9W+6PeuoQ+0SY+F5u0bHUgS1UXx50hQmIRWlBbe0u611Z0ue'
    b'rptIUYfy7TXfRAfNCmifHh3oxgq/CI+DVvtUV1DWvumoYGgfbV2qkbCM5biOX/ZhXW94a9znAGbmngREWVXXMdGPtm/f/nuQfm9O'
    b'6UlAqM4/cvFKUJmeBAT+DcrzUUlAnPzh5t2/7dMBC4ij088a9/VrnsWnxw7WAI5aC27YKc5CIkWQgojZupIOUoTBn6HFp7bprXKx'
    b'jnBHyVToLQuJI5WG+LMN3Ri2g4sWDhAReitZX2Fw5d+kl9VxUZbyYIg5avWLl7J+EkPT9SMggPLtmp4tCEZL9BFEPSl9tgSEBdNH'
    b'5E0Cgmfz6UArASH6A58eNzDc3uL2eUEMOyPik5j/K2rnW3X+OoLCwoC9YT6lHJ2szu/qYcXmccqY7z5W2dHdJsF7YHCjn/pBt/rU'
    b'wFCdGCaTfQL1q9l9FK1jIhZzDSAgYOCDohjPQwgMb+hyTXR02tEp6vy7XntqleltiDFtX/hV6Tlm2BcaBYTybNv6t3rWBjvFmADh'
    b'sNqMepOe3ekBpf+LsuqP1qB8dIrYC4jFis2Nlcsrq2oA5PX10orNvjbtmTXoJovdg33j1/Uieo7CWwYSV/Wwy1CSthglC2ahfv1n'
    b'RoOYEhBqWt8hwkcB/QoIAMMqL96UDCl+KmJDl/CH0PEHJeb+Za8uzirTjw3iNILKz/ErtAqfDqge7C1hgyCffvd8XyMCBMR7GmLQ'
    b'RvFDWJNsDGgS+h8OTM2CQ/nv9LDkLn47uSskHFjYGBq7ee2jVhrLyEE3Sk8f69A9JjrW75hIL4Hdt054zEYMy9WpQfoFEZ7rJloF'
    b'woOPk4xA+hCPRSVjiEEERDPKDAwjJs3ix9u2/aWTK0PlexIQQHkOlp7jWrPWUq7TAuIoDlo+PRaYDmUQxkJU/k0wrHt0OjaGxUeS'
    b'TaLf8HFNQBglm9+n5rPhBKOtG35R+93bh0eXqJLBJcESlXBZ1/1i2Uik8IXQbwLKXPQ51tCzp8YyCQWCzZxwOq7ZY+knUaeASFD5'
    b'mAZ1fVDPlm6V6UdAvOG8uvZMRyhrO3HOAuJHPjUWoNdXO2PWbT8aNGm0RdEV2yJi4ZSOZ+nUolAJSnte57r6RpSBFqIy2C1SJ3wm'
    b'XXssoBcSC6tK6g+h6WasYGsH5SVUd5ry3M4ww6fSy7/ul3+SIYZPBfSiCNR53mXH0tOyXwHhWYM/ppfmN+N9yinNLs1FL32Ga7hY'
    b'ZahcPwKCRVpxbZc5k57FRszQavycuGGPjYESzVhtbIfbImELijZOh6b/p9Fq3dNv8akCSlsGf9CpVWVw8lGviHJ0wBjrx88PSDdP'
    b'fAdeTBgsdTxQNWiF8uJqygY6DTtbq068Nq95GIGW0jLGns5tR4tQ+bEMMNOvgFCePzKT4Q59RnRa9Gt6Z+qycMBBqpI7fDNUtmcB'
    b'AZRvc5pd8fPgLYp95Jf8L2kPDW7YIw4Cvmy0psw+mjMiPSmdPTX3uf3T469Pw221TXbbTlrGlqr2B9q060vToZUXgI0UdON3iWIK'
    b'RsfwjdBLXOnTPUN1IDROWTgcYBjiUzOg6xz0i6/sizFKsID4JbMPdr++VlFALEtlmikYetvWv1Vd/8rZe4Z7/F9Tn2dGTlYRELo2'
    b'hshdopb3ZqER3pouMvJIM3ZoCDrudfIMxBBkOu+nzrsPrVfH4x4KE0Cmktej2vWTyhsekzpCF8VflVwJRhJ+oFinkYYaUv37srTq'
    b'pb7iF0w8zLazFL4mqtcNXasIttGvoXQuYOs/AVXoZaF3qlj2JSBYLs7sxVHRL01oEkx9/qCKkOkET1um2RHoBz5VCcrPWo6DFlTX'
    b'fDyIXWKMDJMYCFeVmDQtUuyorapdYmu47I7rqjvOs1UZXPkYWpxKHS6kazZo2GMJPcgG2wPSUIPl2v2Ep9tr7WGdk2ZAH4GZjbOW'
    b'zDudnHzVcf+eiNWfVYCQSeSkkQEaBcKGo5PGBu79k5/PG3Rc+v+xO68dXdYOMaORNAfipzzuU11RCgSThhb7Wrlqjx30IHfpRWCE'
    b'4aGSG3bPW/urzGFL35ZMjmaic2kIghEnekunn7Ff/P7InJHRJ9SGsCvsF213Emllw/luCYu2w1+dZ6jMrFvlmT1rH+FOLeIalVaF'
    b'jg30gFh0YzGXBUTPDlSqY6slL0ze4DGpND7QRQuBDxEKTsf9+ywS19ftacPhjIyWiFAFM8IUMPN2lTaqtnqwnQG9V6hOFn4hEGi/'
    b'o7sYa1DowZIb6idWlejlu65WS1AZhglXRZTdg1SVkFnOx6BeS2+iTMVUk44sBT9VEg6XkuDIyBgG1BaZZUtBjo5Kax7IgKg6FtG+'
    b'zS/JIaoYOk8U7EB1wEONT3zcU3XqE3i8F/sVUh6hYK3hul7kRqUlRxXUwOMebqQFZIfLUl/5sVe8OE7Gy4zZBbYytZMn1e5wTKo0'
    b'06C8TF+mLfpPP/roo32vK9G13zCfJOFwui7NZCRhpjzrh+3LHqEPwLJYAnGwlFZM/9D6smbAC+RcGo6IdqJF6FhMeep3aBci0l90'
    b'ckZGAbULOhnaV1phyaKqSs5+yreU/G6DRIaqbIxMUDkCNZdnAK+p7T/q05MLS+Pyg98gzacrwz1/sy0CA9ABS++j3r2LYQdjtzDq'
    b'6Hi3PthB58FPY3znkTOGBrWNLe7INot2eJbiaJqB02/8fGDiloGRlE4ndCxpEp0Ml81Q/gidIKJs2B1EPS1XGGvoYdchHMSoaa0G'
    b'L2Mgq6zK88EO80Es7REWSHKucbycx5IdDaKyDSRj/kDtgkVX9PwnnEQa6y1oS8nG9bqoY6RqnacNEl91TY9exMnBME1pYneYiFAG'
    b'lWB7RIqGnYyW7FHY1/gK6azyETlYxzP6sLEoRr/XpeFFumbKI5ohkNAmJLgmKjpVRu+grbiTQa2PTW/1f6X+YwsI5zv9xyDJ1GNH'
    b'7aBs9+oGt9Hd5ofka3GiX74Ya+gFMMZLnmHJaMm2ez05UalM7HloVa4kHOJlY6dgShW7xQ4bLc+KZggH5cEBhkA0DHlGJiJwxtxA'
    b'bWCFO5MP1aZe0pE4JMyiFSuE9Zsdr2bEeOgXqodQilwzrdLsaZHjxIHe2i+Bl5E2592gU5XVKWsPh0QX9IKLLc71gnGQIoYEAgHB'
    b'Q90XmjUEBJLS14lwzU5BaXb4dMaEQx3Tl9Ec/beA2gAdD/aH1C7RFvB+3KXjKrW1J/T7ZZ8rnKb6heoKDUWUjPdcq+M2ffMCehEN'
    b'1lq/nJ4MMsrPuK1hfQYv3MweW/vpiABpsAIrDUPSfvtQEPILgdKTC2zG+MKdCLu1tdQqAYJA55Kh+yptCk3U7ZT2AlOzAdR20Tq1'
    b'nZ5jQuoaGO6pizqTgJg/RslusPSMF+OXA5O+7NO9Y3pTngNoBBYOV5qFg+pn34ILHnZgSEoLcI40jxvpYdBU/Ddj3KH24TZ3yUNT'
    b'2kdbz16dR5NgP1h8Ih4TrdBvAs8iXEhPxnY6mZ5iM6gstgzKUR4hxHHGpkfzHnopG8yg6SVdRbL6dE9wz3DJGgQBQYsAt/qNdxqx'
    b'KkIg6RqM+1An9zh/w1oP/cfVFaMmTl7jE7UnoyXcNpiRSMPJw0rruMW+8uB38zFlnRRQGhoozH0Y4aH21JOBm/wqy9KAaPfuzOis'
    b'RmfTm1GBjYpFnD0Rx8udJHs7qNxTFjZ4WBYqn/4zv3zE18D2EdKeBqLfjDFnhO5S2m73MsyBZy1ijMG31Xc8ba0Rg+OqKrMMyvea'
    b'bVh7pqa+u9DJpL9OutpoP5vy4jRIe6PetNIZ9+zcCbUDDKiXFEMDXpqPF/UBegpAqzJJSyi0Af3HEh07G7nnQD0MSa3jTtshGpaS'
    b'uwzpV0Tz15o8xnDHc3/q/fV7vb8/cUUa/GD0/+5W/grKj3fuWYSB2sRB/SZeatqan5m4nphaZeioTqd2jnBQvUyrDhSvY15ALwmD'
    b'I5I0Xl6/QiLBH3eLiHog3Gcvu0cgTP6LIgQAPUrxgXR9Ylt+6HxjGZlqvkNMR/CgAzqikZ6jA3IcySN0FErf5awYClnnw1Cypeu9'
    b'8sauWHQklOUIU4s6bvbUDLfH4xZSqX23NZJmtIBdpAtvMr/EC3wkZ6kMBIvKElAUpxci8CzQMXwe/JE+9nV+M7U5beR8j3lwXZMe'
    b'o/OYsKKXXMbsQd8NI+RNDyfoAPBjCI3BY/8IP6Dj2ocffvBdfltotN3sSXnvVttZLsJutUztpifNwe36qNtzsjlgg+hoA8loAffg'
    b'yZGq0CT6ERKUaS6nujA+JnsEzlGFrUN509ACraLj0ML3idGL4UzX+IwZwwffWt/jBt9Wv/FbWNosxJW2RhSzZm5bTDOuFw1lqwTV'
    b'G2szmtpzX51ehgHz6QWmaFTJcImQqMVPQXWtsu3hiNTP8OA0w5+3dtF1LprexBsPH6pi8MqoHwwdygJA32KnvSD3tvsmHmocSBqG'
    b'2tTQ9rRU/WFzSO3Yxxl+ORl9IAkJS9wkeXFMad6bsyfQqKjXNoZpY6YamdJ2ecFX16GFzqOFpHgTM+8nDz2GDn2nl/XuCT4U799G'
    b'yeN8V52bEYq+DLUlpjwZfjC1PiOUoc4/IiYuvHP7geolDmUhHNx+z+vesuZQF5KQaDLstNyLoCoI22XhwPqLWLJLmn6T1rAJSjug'
    b'PbgHOtDcU+neMJBhBB2/TU3GCISU9zT0PiexX0UIfn2frn40yrvSzHtZv6cNjhLsKrtcaQw7Pux3uzzVx1DnfBIOPrLrd7Y51A2E'
    b'hF5uYeARccTPoa+9NmyoYjflN/hvA1KK/bcmMnWA8iQnmVuqo1E9VQNTesSl0LmNJNETKe3+KvtIZMyE3h1xPJ6mHTgpoHS+A9/t'
    b'49Tb6/d+C+62EdATrHGkxX77VQe7buOslPa8ONSPgNC94qlLmEPqSJ0a2+9lzWFY0AtmCvSwJXHyWUdYrO9Hnac+1fVlj0eL5eKi'
    b'rp5sakhvpaFI87V17gnfG16cS1w/ajACJftT9AG9t+S/cErM1uzRuMnfLra303GVBQSrebt+S+WJAC3+ZlddFu1hrahr+Wbo+yft'
    b'g3qS5sD3z1OZwwYMrRdN2PBicRckRt3FOWfrCWp4zE0fSUMY1992cx7OifDERDg12B7cIx2gwSJESKPnE6VVgQ1DDv0niE3LqETz'
    b'FXofTCeygGmnjrE5DO9Q/2/5G+EXUwwfEBhKYxNnBPJitQO0TWwL5J1hW2gF1YcfRNIajup6Pff0/vbMhKRvnaYyccrLTlCzgFgG'
    b'ro/IEu0tSTjwIazCMeZvy9idgHCBoVX+hnsj4gC83GojFPI5TzvbA0KGxhr3ouNuGrbvtaHB6j9+/qdVrieHm0mD3gHa4VP4JOh4'
    b'lnfl2aHj1tBu4zff2UxHnI9iZyn93+MZqRge6rjFmgDbHrQMuEK62lLhPq+8O3T9t3XsWWug/egb7mrRJomLOpa7zI899OKZy2YN'
    b'BR8iqXJ9BQlNoKwoBRy92azO2lZxiUagfM1TY2zLFlNnCBESnJ89FFPDLgfPRbWl57uexrmqEwcfhMZ8UEdD4LvnjQCx1hDiO4p2'
    b'iNDQwm5DL2/mQ30PPwcdI36I3hsGQTQ6vBIXwfw6fmghcaBZSFjraF6E11dYN9eVfBzKq5K3dNppK2MWoI/ApjmXLa3LMxx9bxRM'
    b'g1Edm6Y1ikYNgUbqRqzx7UztwQ0jbA9OW+m0Kz5uisyCfq9xrxdenDQm/T6Dmktd+r14+h7EJH3YWEYVZl6EIBS9tY7v+V1gOH62'
    b'maGBzqFlIAAIB7BRx3Mus9vn2NSZ/6Gl6RixRpznON+OuvV7rSjtX0Fs0r57eNXJUOiChUPy1UHodzV0Z8wS9JFwp44dtEofid5k'
    b'R6l3qAWqcwsNTg0tZj8SEBZKO+gei14t0vSb8SdaDr0hDWcP5xAGyn/CQiPsGPr9gP+zkGiRhN0jbvBs8jrjORzZe2SB+l5iyA36'
    b'Tst5J3oWbAR4qRYamhmNZz0ShdtA51/3jMMW13PK/w+pjrf8/o7p2in6dKy1IQ/fDUZGMFhoEAimP01teqaKSGQsA6eupMH2HBMi'
    b'Yxagj7IEBtWRj4RwSGNAeo6+Fnq1gq6xq5WA0DVe8fUwXobtQWlMmX2KINBv1n8gII5yTmkECiE/PVjqRde4V9vNfwSGflOGXrOh'
    b'l/PQhTgEB2EUJ88qEAC6trStmd6Kft6TMCzvy0xMjI7QDPT7AOm8N/9P2gFa4LSfwDQTLuUa8V/gWZVWLK6zNrLPnQPpvK+PRYXx'
    b'GCGk/yzYYyaBoctRXXdFud5eoPIYqffxbBZIqa2dLO49Y/SgD0Tgl03+aFAh1dUgaglEq7rWuVfHVfYZDwvYlzFt7V6olvq9wYxB'
    b'3ACWsjN2Pu1zW2yEm56rn2YGdj5H+EQ0Lf3HCw+nrYvNc/FKW+O6afBtVWSYQ/U9L3pJ91uLa6/qYkYBXwGEG0x3GGHm00mwXbKw'
    b'w+uV2QiGSiyTTsJwte+/2EoOA6Wffyv3rHOsccEY2bC1vtK2l+08fAMbN4NhzayhqZWhNNoH76rvEPJ8c9WRtNVPSm2NKO3zL/r0'
    b'OEIfKzbztXAoppz4iM2M1itUx2I13hMeSlAnTjqfJmNYMkrpd7lHTLEIUD9JowdiGEFvFyqu6iSACOexn6Sw/RgxSbtUvm/3mufN'
    b'CC3VWYYfqodx+jUas4Uaw6995boQXM4Hw7PiMRHM2TCFC8QgK5T+qYUhPTV0C8aJDNOCbp+FA4a7ltqNrvkdfxcMhTHNqyOClnca'
    b'w8T0jpWXFZYFU9NLK53r8u4L4ajfr4mum3mvk8+nBgbahurcICqM4n7/CPA1rbSojBGGGiyeizEtlgSEBQYMOtAYkUavOvCVSEuG'
    b'U7TjcmPFQMY5xtRhhddvmOEC7sEud0DJtuTH8mHSij1E9Tt5CX5UZmr9T8ZNjaFbN0ydW49Q8HVwGMIWcgOm070ebBJkEZuT/Inc'
    b'uzdsi2jBlEKkbdE7ftTvGcaOZ9cR4YeRFkafIWASyC9CSN5EWJCGsCKt9J3Wc470KFSCzqXZomKqEyid9/4Rz6BjLYZCXQMbF++w'
    b'VVtq+4wZIw43uE0ijGF80GTA5LizBm3iXjXgJ1V3w1Qo0LkIta/GVQxtlMZUHlrDeREMVPhE6Hey4hdMyf3pPwKi0CD0m/1ECN9P'
    b'3paNE6bSuYgUrmOxIlXp2D2u0LjTFvL6D6MyTMFWslL0ktekoIU1GPAsDKiT6Eotw+/pXNICEIZthz5A53ebkYt7ZKgQ70FC1Ekt'
    b'oXt5hm+q+2XdRcO9+D65/47X7waVv0t1hW+MBQLPlYTE7kHbT8aIQB+TXqXYNBjy7zPBKDVPIare5N/QMDRQY8bbM/lDFLYDHfGm'
    b'RBDcVIMs7AScF8FoMHWo6vq91ur7DCetBF1nY8qjvw3jbc5ZdQ9DqOpFdaYn//tusyLKg00E4YpdoaX1X+nP+fmOJy2lHXQvKy0g'
    b'0kIr0p5NWk+n8ggF5Y1FWUnY1Ql9B4ysrbSGS9y3s2VMCtwbM+8evYAoaRP839NKC+gXakAY8ai7MMAB/d/A+Nhj5Fg3APSbXpc0'
    b'tnErdhYz82IEDFuFKAQJDVbXaOkKDFMpzylfY4abMT2vy58gAKvrREAQWaujVT/djzWdk6rjJYYdPh3g2c1QXTUIvXNsCTxbYUvg'
    b'KEJ4IsQLG4L+ozmhFRRrWfQs2EOID9L3qt5m+DrMeCStIdmwICJg19ZOMkYQ+sg0MvwKZvQMIua1B1JLAT0xmoDqbV55uMY9ZsPm'
    b'PPq/wb16w34I+k/wXYKZJgHxmsvT+7e0xFsQYjjDSDejMZspMfDFMEHHJCAwvonf7/8KdSAMXKQBHn6EO7rfH8OlzelZ9dyo91z/'
    b'SjdmUh5mFSJqmMoVU9FK22INCDvHM3oH2HeSY9NeZ0vCcODvBfzNWGSFcCrahp6BIzaVYgYmY8KhD43xD23ipoVD0iqiZ3WP1PdU'
    b'WDuo3pfpfc30abovCQGYpDl+Aa7bOPMw54+WgVGM8Hhtg5ioYTPFCLPDuDN2L1dZfDM4j8dmEhCx9kFHysAgCMu22w/qHPfCLMdV'
    b'BJaFW+yW7jojnLue6yUXaQtsDmkq2ElRv+8neu+SMEKbqn3HKd0ntplDvgZUtjXs1zFv6DwfoYbBKstgTjeGGHYoDYPdQRqOs9YC'
    b'1Q0zMhVXzKLoGmkNAWr2DIZWGgvQcADa3zw0aQXVl9y9T7UawyOEOK98jN/vRFNQXgQPZbgO06poLDP8CJqB1qB8bIN/zcOO9aTr'
    b'uN29/f7I2AHK86Kfqzx7UwwzRKd0z2/5PdXag6s+bCp0FGhb3EOso/BvYje8nKcv5znMIDTyS0mbUMNIDlaoyjSgocVwUN30xjBm'
    b'g70iQem7zfAwC8zb0TXYjETe0BCcXEDnk2EwmNfPz8rVv/fwA+2KqcrKqrvyrreACDdpMTTTgtzDp60MiErXOL8QBgydcCDjXRfP'
    b'pvvBjvNUq2cYFKqXZ8SnIb55er8WDNel1bydZygyGqCGsVSNkrFuMaVFw/HvK6jC+j8MVZNhBIaxGdoDUHpMBdLL0pM6mfT7GS7o'
    b'Z8NQSOkwNxpAMfNRhtL3uHdPvX34IyAgdOwrLoXKhZFVdZxIMyH6v9NDj/CE1DkWn5EPA2Cxqxlajs7hIn9W+QaK/9gNusa93AvX'
    b'RxhYMCSHJ7RH9tDIEZ8y2kONhEaMv0Ixy0FDciO6jKDQcdaiQtGg3ZBRuWOFqO6FtQXYCTB2Niw5VxqGv9MWKA1ORC5Hb80QKoZP'
    b'+h0CQvQxBsrI2BkNAokQeiqbFrAV0bWUhsfpQe6DczwDhNDw87wWFQg2rC6ue7o5AUGZBIOo0BjSb90ndqeXhnX9jAkD6q8az4s0'
    b'HBqQhUODRiHaqfND7210nbt0HXaVLvwj9D8WenmoMMMrFCcjq/xMAbKakghN+vngCRsEDytb8u7sSUBQj/JuUV04VRG7Ym96RzrX'
    b'sN5F5xBWxOzA0Mq0J0u50dIYOhTTucOCBSJDiXC7T4LBRwjbCzNDtQ9jMuYBaDhq0C/DWCVBEZZ1/6Y33q/zz85mI0OAiRmJbbCy'
    b'lXOT7gmmP1rqrek5U6QsNJFCA9LvJCBuVhQQy6kXQgh5GIFGsrEd05PO+1G+WZgm/O5C3QtBfxBECPIGjcHEO1hdUWPKyOgM9T6E'
    b'o1uuRpfiN6QGl3woGI7gdbdqVIxbVtu3i2B+BBkGzgOihuGR/iMgmEH5tArDUF6EHeGQaB+CQcc5X4+ge+A58HHhvq6XNQZR+mZo'
    b'DPi65PiQGfVDDQuVmUaIyhwzHS0aIb31djEORrk5d6zRPcA4zBS0ZAq0Ed0rS6uXtdMARhW+d2ZtGEaELweaXfompe+Dj8YqUS1O'
    b'VRkZHaGGhnMTY3t65GseboT/BA3SWgUzCWgV9FjqdfN8el3Q+2UjJewf+IjgRNbw/v098BY9prSXlb+vwDAZGQNDQw88E1G5UdMb'
    b'ejB+W1jQiIn+tFJp2Ze/D+j9ETGMbfaIVRFBgy0Iwm+F3/7PDlm7RNLgslDOGBG4AdOrMfxInnnRgFNjtuDAFkDPt1ppxJzMFvQW'
    b'wD9C7+c+CWAWZKGpsRN2CIIkgEtCAh+Ok6J1yjOvtw/IGHEwjlcjZRqSOBQYxZIhMxp2atRu2HgPMgxBA3nOBs7a14CMC/QOYns9'
    b'CQV8FhC0MQvhd1W8P94nR6Whte2gjI55IVXGeIGxrxousShw10ZYhGHTDb48Hw8xE4LzE05aRFJ6lt6w1XqKSQDqv94FtgSMuWtF'
    b'oSWIIqQb78jvJwzAJaGAEZjweBiLW3qfZmSMHWjMoiQsmIdPsQ0LRuAII0A+DzMQKo5ZkZXqWVnjsGTsxtbTcSrZ4wN7zbKHp3ev'
    b'YpjFFOwNhEESAImUngjBieDYq3eADaLjWpSMjLGHGjlTj7h0Mz1XqNK4JXNswyhlZjkuZsER6HUWQ+k3jkHfEJNJY5kb4cF1safo'
    b'HnBrfkz3w9QpXpTsB4KQC29NUcMzlZ+V509DL5VnlW0MvURZU8iYn1Djx7eChVcEK4GZmLO/IgYJg1zqWZUWjln8Jq2kgiM0sGWg'
    b'beDOTM/MTlObRetUL0a+53R8QmVYrcliLlYzotHcjXMUxG8Ry9Ejzf8h8i0x4+u2wr5CfWx2u0b/N4oQVgyNiNfAfcSmOL6/BhsC'
    b'z9XiGbh/hmB7dB5N6dFsvM3IaAExySIxzQNiFNRpelB6XwK5FFN5ZYZrJs7BfPTGEPkoK8IvA49KtBVmUqgTpoQY8hD/gF4bIZPS'
    b'IXp+8sP0MDL1FEzONRKzK33G/ZAGpftCQOg/QoQNjTAwhkDQueyrkJHRK5gVYXZDTPSYCC0DoUFvDSMTCg2GLXwuOgmPZiJfFWpV'
    b'tkwpH9eHnMZwAmHEfSLk0I5e0zM8oTz3TKrxNSNjJMAwQMKA1YpPITjUE78BE+pIbAWGKfTSqceHWWOIIgohkgRJOnailN+MjwaA'
    b'AZV6qR8hxdDiiK69S/dC7Ae0gmdErPwc2jLujIyMXiFmpHdGZUfzEGM/IoZ9UsTWe9gN1opw/8ZAuoUZhU6kPPhzEHFrrepCEL2k'
    b'3wilCMrLdfR/UfZazMjIyMjIyMjIAFNT/z9vCxZX3nPkkwAAAABJRU5ErkJgglBLAwQUAAAACAAAACFcOPOf2ZQJAADwHAAACAAA'
    b'AGZsb3cuY3NzlVlZb6S4Fn7vX2FNFCmRirpgs6ORRpqfcTUPBuwqbigoAZVlovz3e46NwSyV7n5J0d7O/p2lHy5tKWpH1u0b+Syr'
    b'/lrzjzSv2+Ile6vK4Zx6rvuYFW3ddumDKKUvi0y2zeBIfqnqj7RqzqKrhq8fD9ZDR1k7V96Imnxe274aqrZJO1HzoXoVWdW3+AVL'
    b'+ktk7avo8F56rspSNNmFd6eqSd0sb7tSdKl3fSdwtCrJAw2Z70fjhtPxsrr1qRdc37OcFy+nrr01ZYrLvHZO+Cua4UnUdXXtBeED'
    b'8aNH4vuPhwfP9XzKiXsYOt70V97BQcKSx+fDN7djvM3gtht5CfXWt324XVeN4N182/PcUpzgRu4WHtDDy6Gbez4J1Hfkll5EUMnP'
    b'2ZWXZdWc0qLml+uTF13fD/RIX98OzL++P5NxOVDLUQDrPsV1Jf7CQl8/0AIFvx7wt2qut0F9tbfBfPZVKXr1dREDVx9F2wlHWXH2'
    b'BFmL94zX1alxqkFc+rQAoUS3NTcQI5//u/VDJT/gJTjUDClophBOLoY3AWY98St4E/Bq7EtcYonqHWMQicInaGLtNfsEz5R8Ts4y'
    b'akBSGUipfbSv/hVGm6EiEaDaKEMa6sSbqE7nIQ2pm9ViAMkc5BmN4BxdPxCXDA3qnPUx78i0alFn5HOkyIs8LwqLogdmWd0L9PYr'
    b'7yoOv83tAlFTpAPPbzW4C/y732HAAwZmgmmaCwk2QsJav3/8Ybv9QxQWQrIxbtEpRvIqPNp3pz/zEqIM9R5DSD0EYV6UxTqYMN61'
    b'Up1OXYezmgnlMz+z8toeucf9Mt7aAxzhcIzR5N7GHEGwMYetDM0H7DRpzfvBKc5VXU7mSJIiL0ODXsnj5k7KJby80OIS+Ebph/aa'
    b'gteML1F/Vqi3xJvi1iEA/I30sxYZHj7SY6gJAxJcz+RzvKmFp0wFsQptz7/j8Hi5AaW23YsFozwHJLwBaFZNLwZQs4XShjv8njD1'
    b'teqrvBZAocLIdcQrsNqnTdssaUDk51Ut5tCfTyh9nVSGkFUN36CnW/eE4KMPKITpLYjp9zhGfSKmD0N7gQ9D59RVZYZ/HH4bWqdr'
    b'38AJZbc2oKZBPmshQeyvBS3tp6510OJlLwchFGlTICwcI7SE56EhLmB4Tdkdca8XtRxhLxvE++Co5RT5WAU53aKUYWHMZK7tNlbu'
    b'mOCbA3zLVUSiD4KL9XBgNKIKFpN6p7QB5wiEEhl/50hEmUYm/RUWaCPvc52e0YkOdzZlW9x6Z/QuEHCWa50CE50BPUo5i8rSfPn+'
    b'cwZv4Wk7w/ssiuPQ7DitlOjn1GCQsi6YVMu8QaiPS95C+tIWHINNJ8wQkZ/FaONlLG62MecpxSxdFL4A5uwsaKxWuDyYrGbLErLA'
    b'i5OVOSHv/2KxQuNHQilUCZRT16egOM9jlJKQQrFgGVFBAUFYjxDWuR9DDvTYYQL6xA8DyV2xUFL/ejKKCr0JPPBzgYb6zujHto5H'
    b'4aNY+CI3Mo6LjIZB5P2umF7AGJOqNstppMS0qf+35ANXfogLRXsRf8rmH4unw/dnr//s8S9l4SZyxX+Y+KXPf5d/sE1EC+A/8mLq'
    b'W/xXrVPzXMxEhSsi6W+TIkU0SlRSDH4hKUKJwKBEeTuDV6pFAX77BgnHxArIc4PKdCySHIWdiLLGc7lI4pIvCvpbBZmgadVrh7/b'
    b'Bmv0/jAtbXn25kSuUtk9bu6xssy9RkGhjPaquHguFJNJQd9WVQsVsj0VBtsyz9Ms35oKOFZgG7guwZrlPx7pAbYhK3SVNNwmUR4X'
    b'QWaLpkrAJSnX6AFLOMdpu9xIxbAY8piq9b3EVVpUgQmSPamTE2hZK9sM+y+YvATwopniAZEGk676xWQD1eNFpx3su54cbEHwz/NP'
    b'ke5u9YDS7Bam9yoWB8LlFwLr8BD6EeRCGix6rNBX0LfC0xEluhzNdacgul9BrUulESWvkF3FXvGgCUTJ9D5+bjH+Jy1Uti6jx2U8'
    b'7pRVJwpFFTzsdtG9Exag2+b51zCKQefKsHOFBML8WPehhRfQkjBq+lBOQrVe0tCnJFZtckiFb/pTK+U4WGi4qtR44EHEpEyKg15T'
    b'GYfSMpYFZwcnVotUZaYkCV0pWXgYFwN1VJaFDFlpq/23PMpdKX+qi7Y+u82a9IhMYM4GWEF2oJmLpTzoXQfCmDjHSG0rbmMQVYbj'
    b'tj9eTZQaQIcyzJm5Gpp3mZLSLWJRJtFSym0nck9ItnYxI+Vsf6e68JPYeAGAfB4LGQQEJVhE01FhqPWCglo21Y/9y503TZDaj/kx'
    b'+o7rJiRm49fz3A3FM1yYGcOdADBFFXSNMrzXN7LdvjHEFLkuyZGs7LgKp28GGzmHQh/uqlCzJypQOZlM9H37bhPeSTPhN5l64i/X'
    b'6caWWCUHdvTUwEdNRzRn6q0V1UWyi1zdr1htPyZr8hDluSelv9YNNsdb8uPgJMSUu6lJmDv1+RGPBRfrJ4eubU47jyZYdKv2d1Pm'
    b'zE/yJAdsWMBxf+H1XEblrGBlsvGRRLkIegi2qNsJzl8v4gNYvIie4MtDJ/gFeOxa+Iscvwin5P15bD3cLzK0exsOoOIXvHYREBxP'
    b'105I0fVOJ8pbIUpwchXGTevoHdEU4vlTxYAeF5BP3kB0qVMzG8Ex7onuoEjVyKpBI08HHQgccF5dBKjvZ3tzyhrjAfPv55nNub+N'
    b'XNQ94U1Jni78fVxN0N00n8vJBcWK9GvbZFFr0ETNkW0PPkbV17IctmZm3ripykR7I57e3O654x4WasvBxd05kWEbqgZrhmCqhuQY'
    b'PFrKmtQSuUotPwi5N+cem3BPwT6mDU9NiZazNRRy5w01PB2rx3E+Mmlbjxp3ZB6nccudjbN/My9bDnoIuTMm2zu2dA3mRtO4wUzN'
    b'zEkzXQI1rmdL3w2fdDOgU5+vq4UgnB2t4HXxhEUJcaA28dUgStPbG0XpkVE2TonMBEo1H3ompW2sFszIFBPgnQmVqhVNXTat6gU9'
    b'ulKrkFWuWKFNEy3D4sQXEldEp5mYoR7PCtxM7++NmBaZ7bviEtNOin/G/Lc6g5GK/otxvVO2Gkdnuryxh2QIYUNxtudNrj0yM/93'
    b'YAm2372THZhhFsywlXrIXrcLtFdRs70yAtGa9AxQeqRD7SnrbkUyDpD2Eo6/tDvZ9MJLRg3cWad1G7oXh3Yv6VEMEPQpFR2BCg47'
    b'NObaaxdOFgl2rbkdSGQhlgOfu3g4zedU6IFI2XZgZ8DNopXcywHhVinaPSY0t7zDSKRAakpfMWAUIPv/AVBLAwQUAAAACAAAACFc'
    b'b1OR72kOAABHIgAABwAAAGZsb3cuanOlWeuP28a1/96/YjJ2AFKiuHyIeq3pRRKkaQCvc5EU/SIINUUNJWYpUiUpaZW1gNx7nYvc'
    b'PHDTAGldwG4dIH2gaFE36cMB+qn9b3bl/6FnXnxot5u21+tdkWfOe35z5sxIUVTk3kZn30IILzOCsjwN/RwffgsIfhJnOcpW07tv'
    b'IRfhWZ4vBgcH6/VaX9t6kk4PLMMwDmAc2CV3ssz9ZE7ueGMSZSD1xvht4ud6kBLyDlHOQAO++NP7Fz/7X7R78tnFh3/EGgrikvbw'
    b'C07Lgbb70Q+ff/p+hW9R0jjfVi0NT6PNYkYt0lAgmN2Hj86fPsADfGxayPb6qI8MZMIvPFFSZ9WJ2sg6NjvInjkrB2tC7tGD3dcP'
    b'//rn3f98fPF/TN5GZjdyWsAHP72WaRybDmrP2qs2DFnGzOwWsp99dvHk51KmsAk/PWRQo6ZDFR07MDqz5narD2PWvIucmVXoePgr'
    b'YdcE2bbufM/xLGSBIqqqjYxVX3e8Nn2iilttrrm/6s+dlmnO7HnLBu8KfSlV1aYhtFv9WQ9i7h93QfHMNCTLVLLM2pEN8UGYJsTa'
    b'6s1syTIWQXV+wBg6LTvvIPYpOfKF0GJFDnLuWDAoh4KYDkHQ1sxsU2edlT03UG9VCAcLMVHtO2CkPzN77/Cg2sBnrczCSCz8sCKa'
    b'gW6rP29ZqMtmBl4wcG0pJIJl7OdhEiMSKbk31ZAfZRpaedGSqAIgHDVhTuaAmUniL+ckznU/JV5OXo0IfaOiDGEIhQFSQIfKBHQ/'
    b'8rLsrjcnIArUkoVZQC+4KF5GkWDOyWn+ShLnoBDYGQcXSEm+TGPGRAnbqt+wqF4Vrnt5nmb/gtd331LYkoVFVLgfJKnCRYcn2mqE'
    b'kkAuTBBIQ5Ip3IpwOSP5S/Aejpc5UU409BY8x1Nlparf7HkIdpQTsql7vAh9cJhHhWnF0M5WIVm/nJwOMEW2BUuxjbUgjKIBjpOY'
    b'YA0qUXJCBthfpil4+UoSJSnWMCe31uEkn+GBqbedghaFMfE9CqU0WcYTXBt4OwnjyoiXhl5rFk4mBKh5uiRbERt4qnuLBYkninB3'
    b'4YEl7Wwy4CVmCMGN0P37ouLo0y2kRaYEpGVGeOBpPIHAlZhXWUFcAekYtOpZGCsxaqC+qXetPmoi09Rty1GB1O7ZfUt3unahe4Va'
    b'XCqIEpjPFVjdlvUvXs5LQ3eX8zFJlVjPk2+Hp2SiWHzqilmaQh4WmcImQQsAPcuUZFs5ZwzKMOK6Lg7n3pRgOVLM/XCI6Wzsnvzn'
    b'7r+hbv/+wcWDT+D9TTzShlBQNHzx3te1kdfYyJjKfPnb2sjLeDTiud9WEDMOY1rNY7KGoBdKCWQkkBxQFEvXS//EbkDjcwOdfdLJ'
    b'wudf/RF2kvOnn+JDwRkGygvUij7zMoUxAv4ZAfDPCdpwpEp2NjKVI6q+WGYzJdAjutOpVf9Fhl5KU28DG18yV6iohpRhDCWjyPZI'
    b'dW9zSo2sRySe5rMmPn/6CJdUCl8Fo7/+GWGV+1RbdQDXBXDkmRJraJ6Mw4hoKIxhK4aFK5Nz2bEzbmwQbzXl+1oIHp2VyeFq1GLG'
    b'FSVs6o56EKsNu2OU6o/sgeV0R4d7ACmGzb4z6BkOJKBUYPUMOeeXgwlCAO+1kfBJ9qEskBRAwtmOhmbP0EzbGA2GjgFPbWlDuFRN'
    b'ktBcKNbnADJleKptRhpHTyUZsoYRn2TusIhUeEELEzghVaEjNMQ3PKfrBT6g+0bf7FlBQJ+8dicgNn3q9rtjoI2GzNIIDaiI0yP9'
    b'wKDDnY7vE1qlbvTavhc49MkxSM8nhYj0gVb2iOSIljjXOKQft0ybfTabqgxA+vp2mEPGXAWqkmJadpOyNewmU9kw+2oLpqdhwc7h'
    b'KnSo1VEPOoeFDmoH9EBNlXveHlJKc9Kg55YwGLTMwzoD0+QOh6fNvGHTzLOnvrZpeg3F7jV7De6wCiN8sofGqKmctooXtaHbBshY'
    b'liZo5qgFwmYPiJ26XJ1rNCqd2UKfAL3vv+0+OAzK9S4LgFoHn2xDOs9GFctstq8Kh3nb7tIM2GrpHlVoN01HiFQlakxmtxbI3nxz'
    b'uLvSVwHyxam22NDyA3uGsjhVmxjhJnveqOrhnoqJi49xkyuiWcToFfmqZ1HoE8VUZXXCag0WDJOu21HF0uEl894tuqEi1kO5OIha'
    b'XgDRTKNkjamxm2eTLUZ846ZvbHkVFL7vu9jBKFl4fphvXKxbDj64fa9i+wpz12guFN08kx4f6b3ugGZENztNQFiDLhi2pvhSgcns'
    b'mqp6ya2KBuhMBrCpb/dc++fTIvoejCj9DqvTLjYN48osFTDFNyaO70BtGUC9CYJx0MeXvDT1nlPQJl428+iO4GJoN1C/q7OxTQR6'
    b'W60JibzN4OYZzUWLJoHF37TVhqNus0NgCFPCqvag6kScpHMvou0WWUEpJ/hyGhDLw4sWZMK4qnIErm62m3qnzXJvmo0y/U3LVKFI'
    b'u2YrOLwktybhdAaYH04bUFPsxhR+AvYZwGcAxNFlIS93vdMw4yuiWC0pmSwB30q2nGsLtjvCU1MYGIajxmJIpUaaUV02+/Dzw9SP'
    b'CPJP6Tx5uWJQ2Pgb8WbSt5S+MLh1nGYdas2eBTWua1E22h1fCVy9t5deWQfk5zUenRbebLgn/esMmSZY+gYFtt6+pOIbhUzdcaTU'
    b'DdIN4F8tJrGF37s1FUzskHD75pkIjVcgrG5vHUxv35OtRUG+oscg0aToA+p9xdoVDQW0OQNYcYY2kxQLKNC7HFa44ZTg1g42bAkP'
    b'6BKOSb5O0hOormKLPKpQW5yEq5x0hUKzrcmz0T16Nrp5tt7Cn9n2nraAVpCkK/JStoBV96YHocjj0j8+0Yg6vsxy94rWTzjmQKRt'
    b'p2gDRdb3sEIhSuEZ0urXWJdALgd67Y7amNVB3W7yMbNHoVxFcviiDRWrb4yh9aEVa+x5tHbVizKvwzbUYbPBFTltWnspPGoTjOhc'
    b'6GEck/Q73z2+Q0/IEDScqoqGUnR9NDtqU1Dbkhp40ATUT7ig7xJyknSs1PGShe8QF3BSTTdwhbl79YG3ZZo9xP5Ydof+XjV7Wgkj'
    b'pgvL6aRd2NxLT2CXwOXpnlJDaADDW/3OYQit396BCDqZBjs8/sfrB+2eBqeZqRu+2KPVV4OpgtcjGkbTGrAPR647ZqnplrvoMZ8Q'
    b'pstPMsVTG6lK8VlQ6aGWU6PLvAq11BlYuq1eKVUbr8GADujdgW47bOqrJy6WoHLi3b0qUeyTN/pWP5hM9vdDvUsLCYuUlY8rpQtm'
    b'qFNFMaOFy7QqBnp+3yD15qRaMWl57VTYux7pwA5dYbf7lJ06USS8ZRoAF6vzkmmaiP7yq8BWp4tavd6xabSR7ewNdnvwvxr4eEwX'
    b'VsVQpyjSLMp6gTb4wm6x4MBpqyjN4wkcSIJyAsRCYTNwaalAUzcmUPqgi2AXwhqAcQmN4165Tb2FS2CZTMIVrATa+iQprYIoW8xI'
    b'SupjnIZrtY0eoBlXtvDiUkWLWcZa6UBNKkg95mZdv6RKC/JdXgpRZnqLgTUei54vVK1iG/4fYEGB7MfTOm9TPAWx7Bl4QFI9vwsQ'
    b'NrkW6KQirrh2c44O0O7DL3ZPHiFOxlIhzadUx4qVxk2Ut1SU49JkTVJvrfj5aX1y0iTJ3eKicUpyccv48ub1iYJZZlsB7d2Li1Ll'
    b'BSpD71xeAG16uozlFUI1+fzmCQYrswN+RmHOH5P4Df5NwtYFLVXJMF4sob8TN1jU4eooT69Lv2gwtCCmf+hTDk9bgdhlrEOBpfdo'
    b'Sfqq588UZcP2PC463BwplAW22gn0eEf8YjsAPAzqdHZnnQN9BNW26sLcy/0ZmbilIb7VVnkAKyRiwAvC6TIlHHuMKjPJXupXsXyX'
    b'YDdOWNu7oTvCu8d/uPjds90v3wW/nr/38e6DL55/8AzT093Fr3918fGz3eOHaPfT9y6e/Pz8q7+g86c/2T1+FyD06PmPgf7k0fNP'
    b'36cczz/6BPCFzr98Clz1ZeaLdQouwyNbJHyteYs644yx0e8gGGqZdan4+eNPLn7xoM4/J7m3t34pCVcA0WR3X8Jb3BQ55rdkUlcJ'
    b'+5lG5Ws2poD5WX2pM5KUZi9SnneHHGli9kR7oF01xPqJmrUwqpvi/LSmJXsjyTLnQ2L9XDfll2aczaa8SR0U788+F1ed6mFynT58'
    b'/uW7u//6DTp/9vTi88cUFRcfvbv7/Onzzx7JVNdxIMIuFg69C9eYMl7htAmkPYxGl+7O0mR9RULK+wIoG1xUpax6HuZw/uSUvds2'
    b'2KT2oJJt5uOELhs6Jmew+BpCrctfsVWEicyHuMsVl/RetM8Yt1iUopyXZxPwWJilLvD7XBCHggvTKUaASd4Si8+9b2Bq35yq1Rxz'
    b'vy4ndcz8g2nN5UrkYIJUoLGebxaw84vRw7E+8XIPoEC/PViL2uqeFJfb16AkEusPi71reDJi604UDXTx1R8AQHgv0bCDLSGDJxSv'
    b'UELv32dPUEePxDaG5be5uC5IC2zo51BA92UX18iOBWaw2BNxkzvA64YoQbuH78PagLHCxrXxT0jmp6EodMKA+v+B4z4YfwCdmOwn'
    b'WM9SgotmWT0EhmrfURpZxnAi0Hj1K7+hqKHwepBroLoqOJm8ugIk3gmznEAbrWA/Cv0T2GUAdcVefKSzGJIC1OM9SNeKaBhplxpA'
    b'0f9pSb0Vy5Zjlt1sr9eD03BW3yrC+Ltsnv9BKYS5fvO1l+mBex3GE1iXb75mf/97r7/1+ht3j2DrTvLEB+9ZK3//vtkx6O74tx9/'
    b'E/+MXfmAgNVTBxVT/Dulst7SJQItz5Vf5YhmTwZ6xbRiTQS330/u/vRIGhT1mhVlUawLAPCGQULAW2iFMY3NizzaQnemp2QReT55'
    b'ZRZGk5TECpMtbknKXHwbioV7BhwTkg5oh6jVyhS0VFuVfjf3d1BLAwQUAAAACAAAACFc7n2iiFALAACYJQAACgAAAGluZGV4Lmh0'
    b'bWydWltvG8cVfs+v2DKvWVGyYSAPJIv0oWgLBChaoK/FcHdITrTc3e4uKelNdZlAsRxEdiSbckmXBuQkSgWUtmlbBVQU6E/JI3f4'
    b'H3rmtjt74UV+EXdnZ75z5sy5j2q/sD0rOvCx0Ym6TuOjGvsxHOS265Vdr8IGMLIbHxlGrYsjZFgdFIQ4qld6Ucv8tJJ+cFEX1yt9'
    b'gvd8L4gqhuW5EXZh4h6xo07dxn1iYZO/fEJcEhHkmKGFHFzfKaBEHdzFpuU5XqABfbx9b/vTHTk7IpGDG5/91qDjR/TZJZ2M6Iup'
    b'cXfx8ND433uD3r+i70YGPb+ezw6N+N1R/I+vDTo8otcvalWxlIE4xN01AuzUK2F04OCwgzFw3glwS41sWWH4y36969kY2O11uyg4'
    b'qKxd23K8PbmSuKGPrYh4rmn1gj5ev9hHJDC7yJcAIWm7yFm/DL7hD6aJgMRBSMIPZzrAIRwSYmuWyyy0AuJHho1bODDCwKpXbBSh'
    b'KqwMvWDrC7Yqwqh7t9KoVcXcVcv6JGTUvightmY5ceERuxa+DU0/8OweF4pYVRTSJkwnkuYYLeLaxG2Ha9dyjfowsok+8eXIDfdw'
    b'sJ6g4tO0UIjDDxFygoD3fQcR95Y7zgrqlqR9/0OWZZR4rbBrVeEZa03PPpB+EpAsB4UhmAiJMBsRim+Tvv6BuC4O+Bf4htSXPS+w'
    b'gc9dZVMfR3gfDAwFBJkOajLDK/V3i/Mj4It023LzIfjnEIzK6zkRtjpbvtsGFAc8KB2M6LPr+Zubxdn5/HpKjybxw0P2/PYEEMIo'
    b'8Nx2wafWmg1GplZtss2LObUqkty7KNlZFw4ZXrMcx+8GdDAGHk/jy5ncMt90Zo/MNEwWO8D3p5sGkQfc8/uoDaJffPkNfXCxeHBt'
    b'xD/9GH9znTCh45Eum6sDipEGHc/if13THw5XrVZKlwFIBhvz11MQnrE4m8GeSgGYF84s5gNwOkpIICDT7zkhlnvsENvGLmw76HHt'
    b'Ig0Vu45H9Ok0FXQVVsrHZi+KPNdgUbteES8Vg9jgJXqOA+qJsWtGXrvtABFJ9i89giNTzeWUmbaHmK1CjJ0GnQzo65k4KDhsPpUr'
    b'bxW0V6k7DuCJHbQCbgUQsVMlZ1w4HrLNEMyoB3IMPIjwFfUmF+kzGvT4YvF0aAjZxi9vRLi+osOL+MGpQS8e0edfxsdH8fHFlmRF'
    b'owU2sxv6yIKdCklKEWWNkR2FyYbA86Q6yLBqnR2OwzTM5IlBmZ51dhoJabWUL2P+xYxQM92aNqKbQR7TAPOLH7xMmFl2qlyTGCaw'
    b'iIOWF3SRa+H8CQrloYNXAGkIi9NPcFMCAbaJFS1TDziFycv59HGSR2UJaAJKVYW/hcKDcoFBMmcT9pZKjOV3oCU5gUmtAAc0fzUz'
    b'6GCy+Ns4PTo+iQOSrt+LcGC2CHZsbqHAG/03rHw9jL+/il+fAX0HONBnczfOR+GBY2WRG/TdKbPBeHpJj8c6QOg7JFq3PFENR7FV'
    b'UCkdkmc//AycjZC5QzMz+AXnpuGLNGk1Phvlh1RyZJremdwRq4PjNuMjF+c8vlDwjDZWSi0H2Ie0JnfuQs3Ay0qcxcMTOjmj46Gx'
    b'GJ/E3w8qOVNUrKrwankBNuWgbl56CJYhXcRn6QfuNATB+M1A8g5qfKdR86XedlhVA7R9ST/DRRZfl5gNVQ1xNEaKLHdRFJB9LklH'
    b'F4aD7eaBkhSyIBoi60A5KQ2Pubu7mlDzU7V9Tc4W52fxtwPY2t0chDoYpY6cKSXs5KtSJvFV+dycLAr6tGTfGEAsKaGl2xcHKnbm'
    b'qliT4zs5V6bZ2DbBdUHuk5uZiqkIWZQHQ3akQCRqsaDJL+CSigpOCMQD9mbbAk6sNzVXZNtFCeYgsw6pDC/xTJugpXogkXgYEGIz'
    b'xblA3iP1aHPQeHq4DhTCisV1aFPU51eL4YCOflyJCqDIcTaE/PWOAc6Y/ueUPpmtRG3trEKEQSeni8VpGfXkapcW1Jl5UjX5V2W4'
    b'OqPG/P11/Hy4OC2x3SwZAZHmZetmMj9h7Ybl+SjkVsy8xU/xZVu9LRd5lhgKMCrhijmHflv4MOEVhJgMlrn9ytuvV7aNbWPH2Nne'
    b'rhi8TIOvn/Ha7A+sXIO82mNxSGSbUAqVOBJNtIZ43hff5Vwbs8quqU8ORMoop7teVCZRzr2Pok52p+2A2JBe1SufA+u/2YG/98QP'
    b'7IH/bv8Jnj7fuicfdsRvpbqKQqoivK7YcK7Vi7xWq3w2HGC/XfqBaAisLAVftaxkKR78pvqwv1b5trMKt3Uv876zRgHZR20f6sQb'
    b'siUokguWjNOLQwlVNPMS2/c10EAVFjw50L9wjUmDpL/eXSwt7TwfijoZuGTwFSJDoe/5Pb9esQlyPKX4KqlOgp3IMeScxmJ4E397'
    b'vnjydTy5Yv3S+ZsBvT+F0GLEb2YgjWL1UBrTizkQg9djbIZsiU16bqvHM4piWiNruEbiGvNzuSOssUzLAKfR8exEBg0lx/Lql5mD'
    b'Z/XCRnz8T32ztSoDa2TLF8kMlHTgN3J8sLFb7opB8b5RLYKtRSy2sD9gryAxduiWB+opSizZuIYZnWUz6JNHi8dHYkaVIVYj1a/X'
    b'KYoWVU6HOQMJagCZOKvF6WSUpStjo9eLLI835/20V5Q2hLjpqEY7ZALHbxPL5PvLo7TctSjDizwK2+Hmu9BlU6S/fBdiXRn9oiyW'
    b'70KhFGVR2AWM5A8IhphyZYZkPioDJFPVnoN4huJkTZLZQFqWZyu7VYWeqP83KvJYfjs5m08f09FN/GJkLM4u4dhkayDbi8nVRoII'
    b'Mw4HHYAgl9RoxIX0OMw6hPUl3PzNW+bPE+5kCQcaMeLdhMkIzoSOB2mPaf5qGt8fQmJ9ylpP9O+H9Ie/0qdXsvHAp05P5/89Bb9I'
    b'B9f02enW0hIwxyHq+g6rRFn14AVh3gvIRoPOGEhxsBhMM80BgdIizsq2RRZTgImeSQkYsdcCSfeZdvP4ylQpAsJrjibofzZWNVLB'
    b'LosiZTLj3DnEljcT2aiSe0UhzEvajx5L/cNoqaIopbZQYFd0Nec9fT4o9Jr0WQvMgyKq4LB5EpF0q7o+AjyZR6SNXQZg2l4kMqJC'
    b'v081zYopBuitEDQDYE1REdruLC8k2qjXFk3lZB0oiCMo15p8NOpAltzxHJvnbuxTsyxJ0mHTPCbrzE/o0TBJuriL0/hlYb6iXwzc'
    b'hkRZ+lUgkexkFZmVpgjpZNQRh82yiSQ+8Nvh+etDev9K5BK+biaqP83tXTOIAPcxcnJ6X5ppNAS2bG3nU6tU8QU9zmWupVIwBa78'
    b'pS3X5X49uYjbxLFnrjgKjnxpeprQaCJrd8mtg8T6+asTI0NFhJBCPznbKUwvYXKdeN49CkVmhkJs4j5IiPfIeahWr8n9re6Ia7J5'
    b'knXDrFM2f38DkSE5MjVPW1no4Vkds+lxHbtlzJqe07H6J4VPjPjRifQZvOfJLUTvRApKohZdF4rS+V3klzjWYkKvVnFRiqiTdurF'
    b'O1S2Xs/PpQMi5MQ/XcYvxjKMFell3DI/DLMJCVuY3IUW53E+pMBKIqYe3fjU0tiWIYzawgFpFs1XQljIXV3S8YxOBpJSPs6BFqeW'
    b'nMdyCxe3Mbic8cOlWI+1GmT1cXJ81VReFSnhRZjGegfBeglLnYPyR4qB9N8gTHm3KTnW8NN7OteT1+UgTP5fOeMZBEWeasHLs8vF'
    b'2TCeXMSXM+N3qI/+yOfyrzejJN1KMBhgywPND1SOvfw+m1W1ZbflKsogsZkDqBtdCNt7Lstz1M170L77Z7zvY0hzsBtt+QeFfyUw'
    b'1JKSycmV5u85usHO/tkMXFz83cj4+avv2J0uKzX5Rj6qVdl1KvvlNQCYOv8/rP8DUEsDBBQAAAAIAAAAIVxfh1+0mQQAAFYKAAAM'
    b'AAAAaW5mZXJlbmNlLmpzpVZLb9tGEL77V4x1CEibkV89WVGCHpIeiqZGEvQiGAUtrizGFCnsLiOpjgDDUIs0dgGjiBK1kFsHSIu2'
    b'8EFI1FQH9w+J9H/o7IMUKRtBgAKOvZydxzcz38xmZQm2Orwe+PGrk7g3hOhwHL0bR4cTePDZBsS9Cyn864/oh0l82oP4p0n0/gCi'
    b'04v4dBxNjqNfz6PfzyF+9R1+w/SfSXR8EL0eQnz05vLl95f9YXT0pghLKwtGLfSr3A18MHa9YMf2TNhfACiEjADj1K3yQmkBBaka'
    b'eWJ7oc3JI0qI4QcOYRYIEWHKEsAjHJoBc6V6GVZLUloLKBilUqIEUA18xkF4QCXpqJJYbZe0jlsDGaPoEX+X16FcLsOaCZTwkPrS'
    b'qLKaKq+sANvziE39+HQA07ej+KwfHQ6i83H0/AVE73vTyeiyfwZR/xjiX76Nzn4Tlat5gc031mVxTv9FTVEZ7TGTxRc2rxdrNAh9'
    b'x1DpVnT4bRNuqQQqa9twR53Wt2FTnTY0vu6C+Jet5C7hW5Q0bWqLT6OB2l5SHlWcJl5jbNWYIjb+64d37z/88kFRXNCgShgLKKtI'
    b'Syn7nHR0OFG5RSEygddp0AKftOAupQE1CgltBhCf9eK3A8GU6bte/GwwHR1Izjz/Ozp6JgpRMJU7XXHhsHQlkZrreQq+BdRufZVj'
    b'Qz6T61LOAP6UUrtTdJn8a2R8PX0685yQYRHJIPwWRXwtnNHrStbrn0xHQz0509GPYi4u+7345xeX/T/nsu2miGZBWdAgqvNQvq0Y'
    b'LxH4oefBjRuweD9s7BCK4O+5vsu1rml+AFEGC5Z9eIZjiT+AfYBocCJIK0g8eW2IGCYCjl+O4/4FfBxg8oTQzjziskb8IVjT8QEG'
    b'jU7minUtL7pZdsxiN+ymoUJb8NgU4fczE50vXjrOUlzKbQcaemI7yC6LM6s8zu2GRSE0s+yUZMhoKT+u3ww5Q09Cv1gNPA0RTxbs'
    b'SYAp+AoKcY7vKN0GcVzbZ5W9bTMbWN7JpZVGzy3G2b2lg6fmWl1Ji5Q4YZUYBuq1EygMlqENSwlYUsPolvrace3EU9e8OolYAQdX'
    b'9v8eRqUnSkkc1Lx+wLOqjNu+Y1PH/SY1II6qMablyrSyK9Row03Vrwax/YqLS3RFfbOq7REh0P7Fa8KqASWzNaH23Z7rO5LPhYbX'
    b'LMz4LAzUhkYgWVxJA+RLJLTQAWnLF0ofb4Fy7dkdQpM9oy+Xl2chkqylHjrIWlWkdsq/RDUIOfYbdaVWsUXc3TrXLNQf86MyM+YB'
    b'tz20TaxS0oQNC1opbcIGEqeFxNEPlGCNCidog0NhljKuNQ+zXVFVWIY1WddraoHPm8KyqewadttYtZTMzHjvZs5pL1QJkouu/it7'
    b'O/fAriEZ8NeyEpJ207ipU1pFXiT8B+Lhf1L25/wo1Nhjwni+UBwHM1Oo3LyKOyvHFtOCVUHKnD/NiKurb1+Gt6Bmu94mqKfAUJBu'
    b'J5hw0RJWDzzH7KaTO3va7+HI6Mkp5S621EyrNShOpYWuafBOkwQ1aGHLcHvLMcDKkZrrE6eAbVL2j+ouw14pLazbf1BLAwQUAAAA'
    b'CAAAACFcqQI9HlgMAACeKwAACAAAAGxpbmUuY3NzrVpbk6s2En6fX8Ee16kanzUO4maMa1Op2p+RmgcBYkwOBhbwXEL5v2+3hEAI'
    b'fJkkDzkZC9Td6uvXLVZVXSbnuM3KwsyzgnVPhmGaeWGy5JWFK9t3HNc58JWKVqwOV1ZECEnEUlb8DFcsTb00FQtNmbbhivqRFwdi'
    b'5bUsk3DlJ8xnnliJKCykaeQGyQG4xWVe1uEbrZ8lyfWhokmSFa9mVLZteQqJXX08XZ62SK7Oki7JmiqnnyH+OOA/ZstOsNIyE6id'
    b'T0UTnrLiRD+erY299b20Xhv9gm151cdmG+Da4ZVWoXWIyjqBg5Hqw2jKPEuMQRbUwbp/btY0yc4Nl+VQvrE6zcv38JglCSuEaE1L'
    b'X1kHfMz3LGmPSJnGP1/r8lwkIe6mOYgP/2dF+8zyPKsaZtDW8O3vhmt936yIC+r2DPzTosSzbbFs7UDlrhGQ7+vDgrIE8/LcVuf2'
    b'Gne0LK1H7sTxEvYKHC1C7QBY7MGmsRHY3wfdh7YLB5WaTnP2ccB/zCSrGXeXUKhaqidnYPlrOlQUZB4ZTTZb7k8Fy8efx6xpy/qT'
    b'L3QTvjTPXuGsYOMmjEF8Vh/+ODdtln6CueFn0YZNRWNmRqx9Z6zgdkU76Wy74WwOCGqDJxjW5WmlhYBxtDfzNac70fo1K0Cxi0ZY'
    b'oNKlIJ3ZZH+yMM7pqQLnA9+zt+TtfePAn+sDf+GdZa/HNvR31gE3gqT8N9na9iFnLRzXxOOh3ObW8jx2WuLmKNzIDkw3oe1ZC6Rc'
    b'TgpVFNMKSQ1qj/Iy/nkQB5ZB6PU0Q8+yDAKW/oVsnd7Op7IoN/8tC7A9bTb4ixtE+usqcqnNiC6CKgEYqT03gwBZwVVxzfxo4ADk'
    b'kfbklpTMYjuOk91BUYetq8O2VK5G1omYQbX12sc/p4HvWd/VkFrt4iClRHGx3xPaUhPFB5H+862tz+zbizFho+73HUZYBEw+zOZI'
    b'E0gmlmEZezjJyveYm0b7/Yx41jRnJknf49dpfgp5d/33KGonSFPq72YnCPAEabq3fTcIBL8TjY9YW6buJXROLNBrr3R6bsvDEGZp'
    b'ludhURbs0LR1+ZNxR/+jhGecv7oK/isWBT9aFCUIDB5ttOyj7YTbuuC2Drqt0dCiMRtWZ6lgsmIO26deTzHE7EtIJBkIOR3ubhk4'
    b'kSgX4qGB+3ulQtpjXVsD7bSsTyH/C2vSsw9Rb5KthxHPVzOeP4dXja2zb4z4HGUxpLA/M1Y/b+0N1K3N1tkQ1WZh1jz3RjrSBuxm'
    b'fXvZTBaIvmB/e1kbt+UzMZohL4HPS2Zxzd67K7LazUX3+YG3oe3WOHlCE/bAKKZvWfvJ83/NmqzoSswN7We4JYGqq37Z2BK/mYfc'
    b'lD0ntLmus+sqEtIMMsjghvQDpbuB0lINzyzpHQkF369r8GrX2AWPpYMlggBJDrTITtxtw+EtA5JsY4j6bWRFmhWQCKWRqKov+4pV'
    b'3MEq6uu2zg2eGiBDYzDYBTUNEYXg09bZaTz3Ne07PRv+9oR0wvIM8JKx9dzhJFBTjtd1ldK8QWX9GAnxhzwNsbCi54Yl/8pOVVm3'
    b'tAAxf/vJPtOanhgwGBh21vfRlIcld3Rd8MQN8QHprA3QQM6et7v1xQ7ubtztMGKIujFYXzz73kYv4ByR77Bxv77svXsbd66LGy1n'
    b'uhGzp+KTizs9sZNMd+pKE+7WtWWnOHaZpg1rQzOw5++jOwE8nUiwJd7FU3+7/kUxc3MX18nkz8HZUN6xrKCuZUWWbcF9tNkYADaK'
    b'u2wRT3DMBM/BACqK1oooNjjrW9jC83QY5xzej8CNwx4GBe29ptVMRFhvn0NAT60JtTJP1mFIUxCtkwj32zdZJQkqQinD0KHZnjvI'
    b'LjWItQ705k5gMJbwpSrsj8jHH/SsKHi18wJ3Hy9AIs4Wq/SEyzY+1zWI3WOQFfWgS9xfFt7QMMUuYLuUSj797mFxDjR2JNmnaRD3'
    b'5QSUVZf5fT/jrQwaIsR/ZniSIKDEBshAyN6frGIs+QpARYd6wHsU6kbDcmiuBF7xLYlXtvZjMHvaQ/M1CNMjO7EwofXPidOIzm/B'
    b'0E7sRh7TDQ1HwaDoXcTxFV2hllB3YM8GhKgAoIEG5qcK0zI+N+Zb1mRRzjooL6jB0FZ8zIJmOj70T8w++ThSRVmRZDGFHrGZDgBk'
    b'LygMwAAZCoPIyJGpZZTfRaNyqIAjA4g8toSVb3YQnjUl8LuYBLwMoo0hIZ3SiM6QtopuwQy9nycx81PyFaNII2AsEN1KgRRanAER'
    b'rNZg6l3RohE1+cMjTj9AzxTMmExOY7uO64oo1zf9XeNr9Pj8AJAGrT8nEtCIRZApen2CdmMAOtNkIl65R1WcckI7iVOapkunU/ZN'
    b'602fJSb9jj21CpmdUIAhbGPi9mVRz2kae9SXp3Rt2yN77ZTilUcoL5w0TZkVx0snHSgAyGbtSz8TEcMf7N6WPQbUIQ7RCxc4e2ix'
    b'JvnIiohDUu0QduDsXCqdMmEpPec9KB2HR7+ixmcTJL7aaRF8PRvDWgZI0izOJ2gL47Cl0TmnNf7u+w04MDDvhgmImOhgJtm4W+/t'
    b'fbNDgAXJ2nLvZev5JGbnsZOs3KhGqG5KdJttWfGSJC0ekD2hVB38CbvA33F5Ygigs3zshkBurh9cNaLrY4FFUhVtmjkpXJ2Twlnv'
    b'hJZRjVOzf9AWPfHBGXsoMbhjjw/5OGGa8byZ9wxEGva/lw7HBSYvH2GNW65Ct6yA2hZPhmaPTKMJjqK5XCpoiKCDQjk5bMB6ivW1'
    b'V9yeozhHy/XWAIUxtdxBwqOsRnOied5xIYVsIfnFJNMx7/3Zqv8VZKNyh6xQvOpew9GKPipFd9+QrQ+BZWNg6ZXLmxEfk9trzQDz'
    b'oD/cruAPGFcQhRY0Pg4t/AKjfoARg02WdtwKlCu8ZAv8BWZyy40Iv8KsAtAEngV7hYWucRjfm/Hg9pdzibJmMhnLkJQp7DJ749ck'
    b'e/sH5v3uAz451NqJAH1QLCF7SXipgxjJWkvHElSH0TJHX33Mcl1AxGKHDfB4Rd29FdNFyd5eHx2afsjg8MmYPEQLaMmqfEbJH8lX'
    b'kKYM+E+SwSYI6egHuHVddqdHH1stR9zCKBLe9oghWS70cNi27UZANVD7N1J85KJqKLniLaLREkbl4REfaQFFpOm95+F0KClFUypR'
    b'jyxsi/edf7XpW74verSunsoEymJWpGU3v/ibahqttl+ODDXih2OPpI0RmclU7Ftan3LRt3AdTyN5MdolVqNJ0+nOO3gcFlBbm6LM'
    b'bkhtcUNqpXgR29+QRuuvXhYP0wNp6Eeir2YVo+2zu5nAhvVBT6UTwjxoxoEZHvILV7MqlTDNajmG6ibxYE0oig5Yi4M7N4hTbqMr'
    b'iEtF+yuXilqsqZ3IwKitYcP1DIpZU/y0LWucgPHZY+89Xu88+mVUuNp5ScDS6SURAJYb11ITJRftUaj4uUyStTFKK+lH0V62m/wB'
    b'f0Umv+Eth7q+F0yl2AbzywnbcIQQk2t2GSKIOYmI6Ivy0hec1dedld/BT2NsMVQeDaXg2mcXvaz4J8jWfmrmHqLe18am/DuW+JG2'
    b'RCYVxENDiGFoi6H0A99IoDLsK8rgn9WsLyOLSfwpM08Ab6wFZ7T53NPb72ULKLbJDu+h7SzeJ7tAYapUNrmgNdDXUu7jDTQn2xc6'
    b'gN8GmuSBeBfbQctxXjbnmnEh8+yUtY9UXb0BlIGNz0ZspJLD2QnZp5en304syejzmCUCzBLrbvgO6d6nR8p3R2SHk4Ltzk17W/cf'
    b'7KgT58uTvGvXv1fh82hUl2FNpjLjC6T3Rv6PMmfvxvuA6YPbtw7DLs7TsAfhrpUbLHQLGgMzo8bE3kd0RjT9TArOQ/jzC/BW/DZ5'
    b'qtJhPmipbvtDj+OCWet8UWZDk2eCdQ2BZ4+fNKgDHb83xzApubLdmXUwhjaAmLXzw1533pfceNtTEYa/3NRAQ6IO0Xun6DsLlbSt'
    b'KOAXt1ctFK9Uv+obMrTq3vM+gGdz9amKxSWm1t4W0imodnb2XohdnwvU2nez3DlauetZCeA5BKU74AjhsrJRHMDgTR62XlJBl8JX'
    b'yWI4apDiC9AtUvK8rcS6dnGhJVbVbni0yd2DN082WjERIvQfnmndtOC/9BlP/xIClach31Q1S1ndgPqTc8wSsDgvvuLnupt9LPdj'
    b'/n3fD5n5xk8XEO2NHxmoX6NMn1z57mLyQcTty33fD3DahQl+ekX/f1BLAwQUAAAACAAAACFcPqPStfoDAABuCQAADAAAAHBhaXIt'
    b'bWFwLmNzc31V246DNhB9369AiiIl7TriuhCjSpX6GVUfDB6Iu4CRbZJsUf69Yy4JIWkfQrAZj+dyzplDy4QiDZiLVN9OT0gFhSGi'
    b'+aabLDuyokgJUaI8TXtxDDHu5bKSim6AFyGuLoKbE/Vcd5sKLStmhGzo+Aa3j8NwwwkYF02pnZ4L3Vbsh5ZK8NQ+iIG6tbYE3XZ1'
    b'o2ngbZ0gwZ+3TWumStFQ13GdY3tNDVwNYZUoG5pDY0ClhWwM0eIfoF6ABsPyAjZk+hW5aQUGrYhuWY7304PrRVC/RIWfG1oIpQ3J'
    b'T6LiTj+meGZq96jJ/vbuWMXen7qXbT9flwGatFKLoUIKbKnOkJ7GaHNW5Tsvaa/Or87oYTik5EXvfwmi9rpPa9GQydp3Xcy2Ztd5'
    b'I7AmqTyDKip5oSfBOTRpxvLvUsmu4VRh0Kwipf3H0u2gqkSrwWHGidyt/X1uvAjdHAP30yjWYHYKDZ0o2e7TTCqOdTSypR6GiN0V'
    b'3Nl4mX8M2DI/fS4XObIMDTsDqWg0GOousTLFbd9nB8BLcPpCVBVtZAOpNkp+A5kOHYIoHeIafUvbUvPjHHz9uTS0G1OjBrSMTkcL'
    b'umFh4gOfvoualbAyCCOeFP7caWGcfrqIHuJ5uxZazycIZ/rElEJIB4fICdO7eRAu85re6vbEtNAPr95zlv4huD2bvqSC9UFIU65k'
    b'S/BqLi87Sw9Ev7NJwi+P5/u3LpbZ/p+PwM9intxRKzuTyxo+x1WrJO9y867HQ28KqWo6vFlK74iFlX3MCFqiJ4Aw/4pmaFlcdpp+'
    b'zSRGDgiG/01XgxI5NSzrKqbsWq9ic/oFzjdu5vm+m85CU1RwTQfJIAKlRs/C8XenjSh+UHVw2Zh5u2QtjTGGlnFLchuP43lzUA+h'
    b'qUQDM/csNNchCacfO2ppOdnZ1+dssTJLjuadspT7w8oIWl6n3gzyZ5Vh+X2+cEDGvRBWq6gXHaJt+lbC5vsnCY+OYRgfn+gwuRo9'
    b'JeHa00PWVq78OMpjd1WGg9ADW+AujpssyAo+M+nVDOv2gpTnsjzKtVCpZbWsdsxx3PE6pGPLPTc2so1NpsZS0ZwQZWbZZf+ly/7z'
    b'eHHdFCPTmFQrxQCeJQw9z2N+Ps9K7vIcIL2gosAwjQDDvCjWrgL906IeF2CL8ZtRHfz1zDx6shq/2itk3mlyFlpk1YoNXuFnYbjq'
    b'FYsZAJ9iG2Jao81C3tnEfpxxHiS3j99rwPGxswNngnWCA2jfP0/E/rl8txVLF18toyzVwgXVopcTYuJQ+OBQeDd6SNGio8dnpnp3'
    b'axxO/WJ+evGCl+Po9f9j9KKP/e1eAWxNAUoTBXg5cFLLaZrb5VwPK7L9YlYNiLx9/AtQSwMEFAAAAAgAAAAhXPEq690mBQAAJA4A'
    b'AAsAAABwYWlyLW1hcC5qc51XzW7bRhC+5ykWixYga4qS7bpxbShGEji9JEYQ92IIArwmV+TCFJfgriQLhoBeCqQpcuk5RXsI0KKX'
    b'9lC0PvdxavsdOrNcihQly0Z9MKmdb344883sruO4pPuEXD4ihI4UJ0rnItB0H34HMlWaqHF0dEy6hMZaZ3vt9mQy8Sfbvsyj9lan'
    b'02mDHNAAH4zSQAuZkpynIc+dWCrtkSyX4SjQyiOKJzzQPJyvvWRnPPGITI+NxDVBlG6jnGUxuA1lMBryVPtBzpnmhwnHXw4NxZi6'
    b'+0bBQP0gYUodsSHHWDMm8lbK9UTm57SOUnqacF9x/TqXGc/11KGtlkHncqJoFa+f8DTSsXVRxBRzFoo0Ug8Lq0SviKwU2dAGMidO'
    b'4SLBnBA5ID16++37m3cfb99dkevffr1+fwXB0ZvvP978/IFc//X2+qfvCLze/vDWrP/45/XvVze/fFNi+2U2y9i10AlfE7jKWFpG'
    b'Tgq0r/mFfi5TDQDQNKGVgPnHsSyDcjtGwarPaik74+HDsgXAFYmCVVqvQBCzXN9p8OjYMWyFhCAry9qhDpb8qQZun400d+hY8Mkz'
    b'eYGp65AO2QQim3/rdLKcK56P+VOVAVvfMOA66qcy5evUWC5YKxZhyFOE63xUwc03CeiWi6/lCXyWwFZ0BNkg/o5L2k0yks9MkHVl'
    b'JUKOmrHQqIuPA7L1uEP2yOPtBWTGdIzMTfmEvGKZY2OYdy2Dxxhy6Yiw4k6Nmb1zPvVIIlKu+khQY69CkkLkg8YhC2IHxRgRPovC'
    b'vhRK+1pGUYLJxOryYRYzJbDtwDjpdiEDoTsn4azGpnmYEEwK6XegXT0iPJOAJtcTPkCSoMgYpejBZIg8kzLhLEX1Hsr7c2+F6gUS'
    b'HdUPyObODmRx9/MdcKKhrifW5IkDplyPTLFgtnaOaNgpPv9+niKuajuTrEX6hBD66SvyyeXFDP4VgczIc3i3YW5vYrG/+LJTk3t1'
    b'8S6Kd7dQPAXJDlAd307XeTUFQ89FncKIVxaL2uFsMAIK5oslMWQRL9bQWcFFO/CErnBDAbbX+x9DiSU4HgzgxXZZSwUMOBa1YIuS'
    b'57zKWtF1dhChsbkk53qUp8ZBfTTN26okq2WTWxJWYTi46AvYrnpNzgGfoP5LqzDL+m5tnNmITHju0qQ37DSDHhMNyv2VbYdZRBTO'
    b'DY8MWKJ4v9511phmevTAfQn/CvzCwC1KLUc6kEOsdr17FqtuMc3Cl8u12huIUKbiMMlnp0sRFPuxltlCc7U3Oxv0U7rf+MpQ3j37'
    b'HSqwKMX+ed82h8UbpeuMIcfSqJ4yY7mxJU6g/4Ekb77afpHA02bAnGtUz+ZAZyYLg5T2698D7hvGKlaKRMP5KUc2zueVnVamIpgi'
    b'uyVs0H//+ECX0mqpBwmzKbFf7O7XmVmAV87b1S0i5mfF2qSTYm0moaG1rB0tDN7X08zs8la6KFw+B9hwGrg6eWqTuMEei13elHFD'
    b'R1p65BgEaWQb3qS4PKy6jblukqm66wp/r19jgy4eg61vd4OSf/4m1dGPbhQeeyhXB8imPcOlAlid+xaA4xqwmXg8qHWL9+iu2Jo6'
    b'q3i6EPYinoXh4RjAuOPzFKhMhxLuFrDCc+o5bvfJ/LBh9R9mADphzBsGlgt1l4kBEFT9T/dnyagZ+cMdB4kIzgvt8q6z5LjWlcZM'
    b'eZS2z2Wv9UuNVSzP5B5aKy8hcAnzc54lLODPY5GEcDlzjJYBYLNXXH4NrQZHw+5lcYOb7T+auXhO/A9QSwMEFAAAAAgAAAAhXP1o'
    b'IF+dCwAASS0AABAAAABwcmVzZW50YXRpb24uY3NzrVrZjts6En2/wP0HzW0EaAOWo8XyIgPBAPMZF3mgJdrmRNtQVLszRv59iosk'
    b'bnY7yQBZum2yWKw6dWqRXk5DVfUFxbgJWXs+Vzi4laTvKvQ9J01FGhyeKvx+QBU5NyFhuO7zAjcM08O/h56R0/ewaOHXho0fn1GX'
    b'b7r3w/UCq8O+QwXOm/ZKUXeoSRNeMDlfWJ5G3fuPP/94cY7P8yM+tRTUGOX+9dfhSkp2yeMUxKr9cQI/H1Hx7UzboSlzrimi4Zmi'
    b'ksCm12KgFP7/V1u1dKn/sggqfGIBa7vPWfcexCv4d/kru8XO4Cd3U678rx8+b/+l04Xux5axtv6NyysBv3H/31HBkDDpoEEhpLjD'
    b'iAHm1E8As3/WuCTotUbvoYTSdg34W9xWPWCUNA2mt66Fn0nb5BRXiJE3/MPF5rwIHfu2Ghg+gC/yPZwv1MqjwwlAG/bkvziPY/hY'
    b'Q3zCg6JDZUmacw7oDbYQASIECAs7dMZ0jjwRcnfiyxOJPOTiNT8O0TNp8iiIAn5awU2Wv5RpWWCsq5aq4JtOPg5gzya4cX2lhdKN'
    b'R/1jS0tMc7hZAPcnZfCSrteb7KhH4kscx8dkr9aG3KVDn69ndY4bjE7rg+CWMZp15TJbOeAQQ7U42YE0ht9ZKIwxmkHIeEOUIPi/'
    b'GWpMSZEzdBwqwBb83oPYv0vEUNiD7jhsa8K+zkZv2gb/g9RdSxkIgLUrek5DUCOYYbKcPztRVANLSZVAudd4uwFQLQtUFa9xFH0K'
    b'wqCoUN29Jvzj9Sp5uy63YMXFYuEXLu+oTCK3pnDTZbZav12WGcDM3HgFC4PHvwW32XpyG7fhMoZt12US822eTaQ+j9on25lY+c/G'
    b'KeqemmqR8f0bwVf4BnFcB7cR4FKPNVcDdOdsvQBQ8kh18auLu8TubRKA6zJdbUEQR+VigrmhR92CS8Hb/awEXP2Hb4GO9nvRubfM'
    b'wKOQthVIl6eHkoJybjoef2sV0d49Pa5wwZaeb3yq7GZVwmPVFt+4QrrgU9syDpdR3w0nUvjL86NJQCbQCsirYQ+aEHGkvAdnsK12'
    b'eWnznQBQxn3HTR7wfw0/JR7UgZhlIsCaZDZYzcNX6gcBnC8lectPhPYsLC6kKi0e1AFzRGBKIA5JeRG/LywJeXWR83/MI7Uzgk6/'
    b'r4mcDlOoOGrUFDgsMUOkMoyzVx5Wl4yEZbY8tNb2JWvMgHOUEGCvBoMo2l5DhRB98Qtg4DT0XEFGGK+7TGA9WI6OsJyVksvagRVt'
    b'jb9OcFCYSa39Sjd+UyBE44ZrDXDqd4/v5LE3xeu8sONwgWOCxIgzfTUTtmeX4DYyvR0jcnWBq8pDfyryUx753NhWWFgAf3kjwj41'
    b'gpu+G4w1hqimJqkhuYTi+CmQREUS2YYD3qigCm6vQIaTV81w2StQAPIF1SmspCIgOPEL9W2CsEUXqLNRkNpsXEHElbgXSTHP0UkQ'
    b'gebLxN0AZVU3e0Cptha6ccsmGydYuS6iBg/Dlh7HLTKr7CUr7CNrk30ZwGU3MIPY9h8Rm7je9/rYVjcXB+sVTyU8Iy5UQ+D/0oxt'
    b'CpWfpAEgFNDpdqakDIFMgGCgP4GaZKibnidwqA5fo2V8giJT/RbvE26k5NNC4MdOCaSBC/YaqzM6sAt4kZZLRwP347Yc4OMj0ENv'
    b'FBYA3+IC/of1XpRJ8zsuA38VqGfBXKT2DArZQqhuR52uFHC5AhBfFkQ/fBea+FMEfBTsLIFnNJyxISaILee+9HCHCpiBC+Xlh+nj'
    b'jUCXqBZiB5DS1F+ctPETmcJkHamKzMst7UfN10Lzvcln1tqgQkdc3UTiKQmVGuXgRl9p80CMTP3LByvkTz9XG7yI2hZu5Me5bIle'
    b'10sD8AstwW0FyDhnuSCTskNe6XfBJdVSjmSrZOpBtCymlyQmBStxYLrR/qrqBRVWmwSgsBN1o/ShTDRm37BKEq+8QADGorxE3GzP'
    b'EebwhLZVuHfp/Upxmnah5M6Fgr5GVaWvtCFIEPzfcOuBr1SI+r69+QqzNBtvERiX2/FUkzjRMwkLZGnS6xkjsw/Gb3ALKIbuVIjj'
    b'72Z1AuE2bfy77XDzdYpNjsSDH44AviBeRdlpmhu5tOERbZKkEC0lQicpfgMP5PHn1Nsp+AWeSMVGaBsSk0mIim+IylOOm/JjmRbH'
    b'm2LNToFv7y4ta5e+DwVbOtXRXpSiskaPZF/0bq6IRbWaJKIucUhVyOdMap85kNIqQ0yMiEUU90PFjNIpeuBlNMA14AdrDHHwVMa6'
    b'/B5oRo8iI0qk1SWkH+f1LbdDGn2aUrvkPW9a7xCh4RGXFntkQoSoMiJRg2j+iFPDQC8SnTXqbnZZrSVsDXAqF0zGTN1m8kWBSVQy'
    b'QIE29ZotTQUwZby+5e41+8TUyvEVL5ih7wKRFl3OFeI2mosuPtrwnjUlUZn6D1oXDjk1NS4Pe8YW+DYOjI0i3C4MtQ1u4uQadBiX'
    b'HyRMYVa7cIG9lAOmgZZaHxwIFYK1rbXKAOPCvbKoYxDR1VxID3n8u9Vq/bi/MujfIM7nKE43Hm2NuBNC03n0l4gwdCYoG1Ei8/4k'
    b'i8x5kK3C0rL5wMsY+waOZ8SqwMCvjTHRHZDm1N50VQMHtxQQO0Epk2tMbMQOlC6ogaasf2hoRlExQZynTp0uEzs7wwZlEBlChj6J'
    b'LRuKwFar1nkV6fEc5MOiavuBYtPIFakJMyvQyCpz0uxgFR2eoTawvZxq+/gx+IAgef0Ax2jdj6RIszSoEWkeC4p3kajedqakFf/9'
    b'x4NR/J9/BIFnJmrgPDNH0qnhY8+4foarLpvfoUFvAXrEE9Yefch5F+UGo5l8N3GXXVxOX6z+MxAMpYJMBE7dqCvj9rR6F6SnGNUT'
    b'Pu4FEqsXsE5TXp+HcqLtMGGBmv7qsoRnCbSRJrDXmXncw0LSOvmJQk7vWa2DnuqTHNtYtb54QlF+JAy2WkZ9rqeU+422UqyAdEuZ'
    b'O+nVDxjHPlZO301FTLLbmYlAzXzUyEdQia308yNcDeEftu7Sq1aM+gapbv+hbwEi5dbPL6h/nWoS53HPYnl/h8zt7panvfqkCh8f'
    b'qD+Scs9wKzthkp2dlfxl3Vq0BHsxpM+cWoDrr8expEL480Gzk+eqsxwfV858oT7o3X5bRY9hN4/H7u7TetU7e+9lPek7r1jpHbdl'
    b'lvdc6GRm++n/jwTniDF9zplrK5J+gJoyeJ2fke4zT1bVRg7BzZ34qGc9Lv+PlrBGEdPM4SIfheiPO8XMe/dQmvcR0l5MzLNMMJR3'
    b'+2h7Z+tGDtsndawSKkvuq9IPNWD+u0doOl2Rt54PbqNQYszipQw+15RTJzWYMasgpWCmubGl/C0IJHJABZ/0Beqw7UynClDAFXT7'
    b's5HwO4K10fOzEx/nTMEoMnNrBG0+Wrae3/nLRb08NMt0Q9gl1lyduOnTSHU2Hz5+NOS0/MLhdxjsjq1Hi/6sGzV2kDSQZRo5aGCb'
    b'au7H9cwHoLlzKWNK/AwmVLGV2kNp+b14eJqoOv6ZI/lg2pgJfg5jJ+ykfdaJYwgzu9mD0vsrvygSsR7DbkYEOL7ZRKZvdOJ2PRa5'
    b'il5b+k28X/eUkcf+jCf9ZeIZhRm7+MQyFzO7aXA3vuUghjt6TSrLUWsgYTpLD76lZsAWyJOjX3uKNr/4YzrxvsDbPPI93H0epBfO'
    b'3ipboMzx8KTgfEhiHmK+gHBQvZ8+efbK+6JV/EfUk14M1pyXvoR/wyNmV+hrJxvLNzM9gJzFq0Zyml1b3YJvzzg+cyYNwV3ncHuk'
    b'050tU2ihE9+VM44+57hIrLbeeA9MWxeJ88x3x5xzphj5suJCBEVb433tgcH6QXzf7W6fogGXvp5vptxOSUvWnndXPnrCvYoTaziT'
    b'8bmPT7/xLQ69MrLmb77XPQztlVc3nz7a1PBnzXzLa7pQu9LY3SXfFbFetLQiw8btqhjoGw4Rxch6EWKdjI+dt6o8e7YN5S/DqocH'
    b'8Od/UEsDBBQAAAAIAAAAIVzLEKGUEQwAAKcgAAAPAAAAcHJlc2VudGF0aW9uLmpznVn/b9vGFf+9wP6HMwsYZE0xNoKtjVTaSIsE'
    b'K7asRVJg2Az/cCZP0s0UqZFH26olIBicIUhSICuSLi3sIl2zrRv2Q9ZkhQf0r9mPEf0/9L27I3mUZDvYD3Gku3fv3vf3eSfbdoi/'
    b'Tg7eIMTKM0YykfJAWB34HiRxJkiYBD78ywcsFl754VrE8D+XbOdCJHFN0GPl3nujD0Lb6uZRlAUpY3FLJL1exCzHRcYiTaLs7GNA'
    b'EXLBQQDLQVF4l9hL6i4yHpOlkoNDUibyNK7FpblIBlTwwIe/Qf8GCzm1LXvA49YeD0W/fWV1dbjvEBqHRK72Ge/1RfunxnKScpCE'
    b'4v3tCFaygA6ZoyTRRuHZMKKj66Bd8x690RokIWvXyuvDEROkS6NomwY7PnzImEuyoM/CPGJhucDjkO37qy4ZpmyXJ3n2Ee0x37LA'
    b'bnmagmD+5pZLBjTdgTObW7VQMdzpZyxigUhSf70y7u9zlo5u6XW7JDC0GcIFae0MkJgKpv1hWyHfBekVkcdD3+py0ZLfrI5a7PMw'
    b'ZLEv0pzplYyJqwIiCVzGbAs8xSzX6qVJPgRWi0hoymkrotssAsLTLx5N//GSTO9/WxwdTr8+ItMXL1+dPDcdgLY5U2IVKBBpMdsX'
    b'F1MJLiJ2Jlk2pLG6Ge/0xGjIfOSrPpVcOmoT1t+H0EQnWf/740Oroyiby59p6nMsUBy/LJ4eEmUIuF2yOYd+ev9ZcfygppcqLTzA'
    b'd9EVwyTigmm1pDvocMji0EbBlEGk8ZxOmWke7QqW2pLY8EOfZterKPdtx19/LwFv09iu7FlngbYpZnC1u8e2d7i4vpCmTjJPJhnL'
    b'4Ga4upvHASYnofDfLvuIxgyqGJYwousBOSP4rTf3knQHXBowsk481AZCOWbtOBH2porjLZ2sE/OmlIExb0DOZdVNKgO9bpJeo0Hf'
    b'ZpG/ziIvZYNklxlmD6mgrSziIWslAy4sx+k0crdxDQp0i4nMRqHKi5SloUT6mb+OG7MZ7WA5iEe4fTVN6cjrpsnAnqe8GkVALJUr'
    b'uYJWvi2jyPU8DytIBj60D9SS/N6Wf70ujzAAtHudiWaT7XHwjLqMh6XIwJ5CM7GGLAX7gHABkyXDauvtylGbIIFtTf/57fTTE3L6'
    b'4GHx9DE5PX44/duh5fZw600spVGrGyV7YDvXIJ++OCTF4b+n9/6qSb0sSFLWypg0JlBvdZrSpFClA6ElqUQtbcHjYS4yX7FSXyyn'
    b's1jg4vM/Tb+/S4ond4uTr8vrQVUGN6GP0ZroExQKfZ+2dPWD1aGMFWQD8TITn/3LQGLUixWLFF/dmT4FFZVELosMvSYN/WhMo1HG'
    b's3kFsX8qayJlC/oKBHoABcBLIO0dg3JWz6dHp5/dRUu/+u528T2U4v8evvrPw1JjmZat7YSmYeWc4v7R6Z+fEHUSStLj4vikspAM'
    b'otIWenGYJmEObtlOk70MuoqhX61h6SSUt3QRbXWhWfK4R0ImKI+yTdzdMp2GiisVtVpGguD6fIJIvqWBoEhsygTmOoeBuWt4D/fg'
    b'Ixy5hbvSOXMRo+OgFldHATBwuaN4bS6Iaav45ofiy0fQ/W4Xd58UX9yGcHtWPP8WO+Tjo1cvDnHp1fOj4vCptbXJtxq3NyMj4vH5'
    b'CVj84V/Su8c/gLdevfgB3Vd8/rL0WxS3MoHHSyef3vm0uPfs9N4JaaSuQZ/kAuK1jgoVDpAtQIYXQEOffn1sHIC2G2ZVUMBCn2fg'
    b'kxEgNBouWDeXoFUEUZLlKTNXI64KbhVOIevSPBLtUnW9MVlQhnkMIECWNReLZFYVY43BcE2dVnjtBhV98Oq+veqqjzy25Q6qn3kR'
    b'i3ui31qbqb79ZA/AxB6Bmm8j3aY8sqULsUsAKzb2vW5EoQ0NZR/GZtBjmlbzhQONjnTAu/YSXuNBp7YxQA4gbJvAYLZDuZZV9ihv'
    b'mGfIyOlMJg3JZX/wTZHlCpQrYq0oxVfWHPh6Cb4bFtAm69oKoRiVbsn3JQuHzG2pDXVUIidwN91GyKxs7/urCiHNrTdsrxmYkFVC'
    b'7nIdOlgQ0Sz7JcSXR0MYQ5RR8ERYYgIzTAAI38QpwW52amgCBurcTsIRzjfvJblM/vcjHC5uAo3dsGg3SYSJwmcaA5QsOsB6pOig'
    b'hLwGTzXb1LGJknlq0VV8QDzAr4OW3BHJ0K3uBziWRFA3ehqR6YWfy9Pre2BhCCoexyxVS2SDvN5Z0iarWkqdh/Y8t9ZlB0KnEnzN'
    b'VVLPAzOYWX+bQDHfpVFeIaam8TMxgnj6BKh8SbXue1euXAF5LQtkuQV5EPf0+Tn24OJbEpdWPp6Z1xouxHGwgYhtyGG2P4x4wIWP'
    b'2+NxOf+ZB1mswrYaXku8Ox6XpzulYkaMqoka5qveZWgtkLiaj7auGk0WTQGQRFkGMe1q5ctLmtVJ92M55C7A4mR5mSydg/Ib22fA'
    b'fPM6GLLR5H4pDDjILo2Fziqnwr9/VXz/jJw+hgnpCB1oiIlk19fWcGQs/nJn+s0D3IfWc1h891If1+vO7IZVVSZttmZp0sI5ZH63'
    b'3CtDuh4UFozH9QjfaUbqbLpXo4nXKEIbhvvVqLGgSpEqK9YaDkV2vjkzVTov6cgZj5fk5FG/qlTvKhpbfoj4a8EQcjEcU3x22MjX'
    b'w8LKghFlHqFuSIi6YdVLbehPK7Yp0EYFxEqi8diyavXMlxRwJshgDCq6ZqPCH8i2ocWD9jGDqGVIm/figskbSg1NRfZrLvr2zFmn'
    b'wl0b5MIhbZExAcd4uCRllL29NKOBQ0v1QXZTrvryNin7IGm+L4FNynXVPA2LrPurILWxAGwudp3yvsbPgAaDZMBaagCAmACGa9gJ'
    b'agQmPVW31He9d955e9ZN2M/95pBcSd21jW6/vubMoDgJ4szb8DGODqHWQOHVNgHkZMtlIdhgKABW6E/vvlN+WlmZCx2U168FNwSS'
    b'W6rdONuAb3fKvfLeqsF5b/9M4UaYc0EIvf+WZPDW2urqqnNJ/i0ZlAmuCc1L9dK7PvA0b61srLut6sm/cRpfP04AwK7O98Gy61Vt'
    b'UOLKshU6B3VXlGUuZRAambga84F8Rr2O4MWuminAybkLBBvaMOgLat6gy6V2aqMsXQC7VyQvt8lA4m+jpZdqSlAJiO/aLtBibWUA'
    b'RGwrgD60Y7n4qiXFk8cl0LyYViP9S5fIx32GkdLNM9QT7JHyfWh2+HGHEQHTjEwmIqDXARJI8l6fiISgCXnKCIWgx+dwCVw9xfIX'
    b'jA3hJCPywaN6T5dL2NtBMpaS3+UQnRAoIZEORJWJfMUjA0ZhVsLiQnuUx8gVpwjI4NkHGzL7pnK+6gfKK2udiYtxIE2gO+aZ52g2'
    b'igN5uCoCuutDJDRfyzt1GHZ0LEwaMEojaE/HX403xmNcVijk5uxmA4rtcwO847cZJiaeudbYVmxEOqoKBOhyNkCa4zaHjhxC9yhX'
    b'MnkBWKLiVuU7A6vITFn0WNp4ALKldSqW+KXiabxZSIaV1WUyly8KxmVnKmXeCYEKYIzUNASmuCTuZRjeGKoauXUIFxlJ9mIEB7rN'
    b'VDQxRmNEdJGqeJcwTD7dW9OTB/hy8eXz4ultYqK64vi2lGH65OH03iNyLQtqbHj6+ElxeFJ8+cizmo8mE8hOMKARfNIMkwb818VD'
    b'/q3MMR/joBHIHQM0x3U1j8uPHgIhQBjX5I9L1vJyFfTnxPzkwvv0j2zVdUZkKxzhq9sBp8D8WAEktVcGzoZ3LpxbXm6OIVh+oIpk'
    b'9SDi1GGwGOCeBXLKK6o3jARiIFVmkx8BvSlSR36V2FDbadLo7jN+qsvROcarIzXo0xhAm1tycTrnHFPZe95huFYH8PxpKNf8kwb1'
    b'maQwWvYXMq/nxgVVdl4Vo1S8Dn31Y0/128nZP9xWJAp949vVTangh9uQ6btwQaPSXxhIiLD/7yeJlTU8/qt8sA33nvUmMB6vOesI'
    b'leZS20uUzHalVKXTjVz9PFxplUKPTsPMUE2veBnAXv3FX1f/6+yDWJYD4vLykhoUK/0bZJBvje8A+eHkol/WX0cF9yDLtwUca2NG'
    b'uEGfRyEaX32l5UNBNvP9usTt7U1LDbOWa2HmWVuT84M7Smi4MIu6oCrUGXzzHXmQybFdE5lKTBz8+5M3fgRQSwMEFAAAAAgAAAAh'
    b'XPvrqOU0JAAAk14AAA0AAABwcm9kdWN0aW9uLmpzjXxrkyNFduh3fkVSxLqlUbW6Xnp1tzQBGHYnlgGCIW7Y7lAQ1VWpVu1IKlFV'
    b'6pbAEzG7DMTsAgGsmWVYz+AhDHfhmgi3YXg4jL/Y/2Q/ttT/4Z5zMrNeUg9sLNNZ+Th58uR5Z6Z2LrHV775afXeP/tx/eP7bh2z1'
    b'9r3VR6d1/Hv+0V22enDv/I+3V/fvsvMP7kEdW92+t7p1b/mXd7DH8nd3l//3q9Xdz1Yfvc+Wf/lk9d0pW916cP7G/fM795Zvf1Zn'
    b'l3Yeq1SqrNtjrz/GmDaLOYuTKPASbe8xqPDCSZyw6dCNecy67EA7++H2+d07bPn2v51/clfTmbb67svVg1tYWr7x+7PT31Ld918A'
    b'0lT6+IezhzfPvr4JC9D6eylEfxa5SRBOEGbDMHTWbKh/GvhPu2HkesdTzv0XpjiAsDB1ZkFHnZn5XiN3IpFc/ekDIArh9N3t5b/8'
    b'Pj/zgLvJLOK/5gvR9yk3ivjolZf5eMojanrFxJFX3fkrVya/4R7O+sqLEY9jaFtvuYa4YfXTC2/EX3k5GPMN0z3nHvKRmHB5err8'
    b'F9jHu18s3yO6rb69t3znZrrTd+4sH3y+of6td1X/PC+cnd7KTzcOfT563h0TIV5nfrLLtLOvT1cP7iArfPUQxkcDqFt+cm/57mfn'
    b'7321fHB79YfPzv/wA7SMR1Nouvrcixq7kSf+KEgykJE78cMxgnj7C+S1T24B88HgeBEnfAyb6uGU39w6f+tbrE1wnwcB96F29cO3'
    b'5x9/WAAejKcZ6DF3J9Dt/L3fn33/4Oz0j4gS9wOqXH32werOx6IyiThfX9comHA3wq7A4HfvnP/5nbPvb9JkMNvODnvRjdzRiI/Y'
    b'NArl5rHrnE9jxo95tGCzSZAwWBxLhhymcI85QDwCio58/Au9sSEGbJkfuSdYN0WWqwP4wWwiAGLLVdcbAi4gVShSqQyJWWGhlbm+'
    b'0F8jmTtoOrV5bXGp3jR0q+Nszy/VLaeFFY6x/dqlesekvU1hhMEkQVp5YRj5MUIQpfrYnVam+C2nqdTr9WmVqifd3qSehM8Gc+5X'
    b'zGq1/huAUtF0LS0yrZqfZeB6YkOojrFDEP7dA+0J07Bs24aBTxiHZsOiktmGOgdLdqdhNB2tr8tRx0E44gmOsxu26bSxj2Wa3G5S'
    b'b8Nq2gMsdYy2edjJxgEX8RENMx270aJJPKtjHxKApu04NF2LdxzXy4Yl3KVRlgUdqK/pWIdiMpi041g0yjn0PDcb5bvRdVpaE5Zh'
    b'Ul/DdC1C1rRUnWM2nGYexeBoImZzjJbbcgkz2+k0BEkGjXbToNk63OYwjobdECROOWUajhYVsXs6GwSjEQlLeJ3r7CTwk2HXrKY7'
    b'EHHQIRO2tY+DjmgwMkJX26qJkgRUrW1pBAtb8C9+C6hYI0pZ3baYCFqoAA07vS2B5o0isidBxBWyXjgKI13iqPM5iEpX0y5AFoXy'
    b'Z2A7CSc8jynN8ShE2VaNZq5tXYTyYTgXgqaf6L4+1EE18ShwRxmigtsPknCqx4HPdT7xde4f8T7wPsnAgRrT19nfdee1E/3vu4ua'
    b'r/9D97XacK+4XNrOgwOc8R/6+sHfpX//nv7O6W9fx8lwjmpNDmdqZLGn+PuahPAajBQobhyqJi0PpeXDULWw6kZCJbNDDpTCTkit'
    b'6EJKTV0Q6IRvok4E2rBbcRMdpHcady2DtNuTUeQu6oMoHFdeH/HJUTLcpfYbeuUVPah2e6+nKxEzuN3g0lU3GdZfvHLJ2qG+e2kX'
    b'SegDmGVRi0Q/L4wrblV/TX3HoM7cal8NulFVJdD/L6P2BiIyYBxYbMwOeXLCuVDryUkIjaNhOKMlSkUbDqhR6lTuMy+IvNnIjVgs'
    b'DEj9sSL6SIfKvKofihJMk2IgunhRGMfdKSxdcl881+NFv1tQ23tyqWgLLsXzWrzYu1EEMwq7bj2Y+Hz+wqDi1iPuzzxeqUz1V4Gq'
    b'NEdlWt0XhVerl6e7r1ZLiAyDnwGhtxlCnuUPdckWB0Y/Ldr9ak3wpnswCvv6ofx3GPR1F//NuprFUeluk8Yh1oa9rTcatMf1NnQ/'
    b'IE4t1eah6PW2nN5Na63CNBcojFEiNUY8dH3QQ08cGl7Dt7Q1leHNdS+3acKe75X1HzLLiDNvThptjlrLW1B5geWoq5n1ZqavadJH'
    b'6GAPvJdwplBM5nqy0JMgGXGpkd0RmKWuFidulFyEMshuEWmdATW7Ymi3q8GHdjmZ15zdZL7trK3oiHkjF/hXG0223ckkTMiH13r7'
    b'UxA+5ne1q2KhTKyRPZd+VpJFrQUKn/0KFPfEL9qlVNuHU9cLEqBRvdkumIad3s+gplVvZNRUMGFkAgLPaFhCw2hUQqOwCVbiDcMI'
    b'K4kOUN+DdqRsbWt/B7v09neOiruiNGIEdu1gaz8+zpNmLBxADXwgfvJUCFMbzGDtjsXsjgGogmPU1YLxkcZc0J/bI4wNutryn/4D'
    b'wifp7q9u/Qf4sODw11P//96D5dv/DHEcRHcQ5N1d/eXm8vMf2epff1x98ub5nbtn3zxgyw/eZzJAE0GC6k7QIORLw8VbbPVfXyy/'
    b'foB9/vRw+Sm05CI1BnHH2Q8QKt67tfrPuxQ7fvNw+caby7dvY9AIG+7zQdzbB2KDCWCBT8seuqNQQ0JvN41fEJm3W1iQxtuy8GPI'
    b'g6NhAl8OfAEE/kt3Fsfg4z81moFaTfy/5ccBsVVXs3H3dsQkvX3h3/8ycv2ATxI1aQQiwbePoBagxWBeGf6zTdsPEux2OuCPIRxq'
    b'CweDmMPsoDq0YseW7Xb4YK2jWerWHHCfHxJeRXx6+1hwR2X8BiPwdbaPRuHJRvzMFjiXnpwkY/+W9ZOYGC1wVQ/LIw1CrYgKVNB2'
    b'bSn/dWufj0bBNBbS5DTaQpQs8HZZhDUWcinUgJevJGoWjSpPFNZTRU0lTS2Y12sgDACR2tlRFPgUSwlXmdEuMYw2yKAGKnrWUWrG'
    b'U4ylsLcfxN7QjY4wB0E8EAsDOwijCihv4K1t29ib73dbbfhT61rtqpDB+nQWDyupzdgGy2CQA2RSqU8Rh9MESuv1ZkPfyigNccGW'
    b'smxqmkUXAOwt9rsm/oFpnE3TACqgQnGaVtui0s+cRugOIkkXwJiGblptHS0b/VVlp6VDCENl2zCzsu3optmicsPoZGUb+xtUbrad'
    b'tNyyYazREOWmLcty38qrIqT0dLMz4apqejO/HsskxgDBzFgD5b8Ky1Rsxn4SpFlvVfV8ryd8f9AaQFxo6VuZPhVMtB2DtzYt7Bar'
    b'SD2MntoBwUA3RBRsVWioQksVOv0+GMjNxlx4YDnC/BxDbmeG/ImO52NGKLVvEC1T3FyKZcw6qqWt6t4NJUEvDyPOWeQGMXia43A2'
    b'SSjH4IKrqtISmIyAxmnAPb4Vg2H2eHCMvWAtx3wRRvXytmIY5AA5Td1qd/ROE/Zf1zDs1cBLhTbbMEBcoNnswL+GXW5vqHbLMvWO'
    b'o3dUa05mBCHntAmNhq03WxbQN2tZUIvZ0RudfrWMHPohMGdTb+t2U9co/E+hlxfSQVnRHVgQoNVo62sDMk3RMGzQFM12ExWFaW1W'
    b'FKatN0xSFM02llCCG2bbah8ic9ob0JBDnQ5QrKk3bJK2tizj8Fb7cOB1cLgleVv0xgks7A1rEGXs3XF50x+I3tVUl74w5eheRwmo'
    b'zjFQO5ZaM57KvNWrMz5DVoHqCNrcCXAIC8YuaM4xdzFROUYb5M+iXAprI2807Y6ggo7UbDq6hpkUufnY2LQubARmAirAhpiO3jTW'
    b'N2OdbE27gaQyjTZSAj6aDfpAUrR97g5aIPp1p5pZqrxfFXvuBH0zGfYSAqD0jA4BawpguQ+xO6KX3B2n7VucEkhN7tu8qVGwsEX+'
    b'XUb/lwPODsGcoVhNMGk3wOQZSeE4PJaZPwgiYV9C2prUinmY8fD5ZjkE24C0RqK1QEo6iJcimRRG4iS0AE1Ygd7QNZFGy7W3zI3t'
    b'a+IohM5qwICi0FG8bwMSDojqQndspHiGR6kZVUK+fX1raYAD1srptOE/HZaG6yog7qDxauo2iW+zpbcbjwBY2vQRxOyw64IALdjM'
    b'jm6TmmqaeqtdImADVIOjO6iu9IaBTJAh8lghsqSuTd1poU2FcssolMG5kh9Ws/gBvZCTPMc1OUfJzdhV0A70rANGGqbHXd6koQo7'
    b'BKLVKqjL16jeaeqdNXUJESpigZFbyUblGHiN64jRJO0betsp0QwU+8+lGTILmQkkB3y0nOKHI1SoZ7iNAenAxgWi7LnH4EigMKeg'
    b'Ld0CbWMQMNDxgIgjyw1kGFlG5hH6grdcfwB62lmX3/R0BsQ1ATcBBddl3ixxT9wFSnbER7AmiFldCEhGAYTWLPYifkI9hxwTW+w1'
    b'CDzjjXJs2ciEICIW6kcgQaNoUqHBJE7pyP9faKTsBtioVgtNVHOzhYI9aTWFherkSlZH6Eyn03A9JLTRuMgikwTbjU2W17ZoOy0d'
    b'NLH9kzIOsmfBf8jXpPJTLhJ8j21Wx1LtRmosRCu0oFYRraklKbjEuBXz7kF/j1w7pNCka+xNwA934E+tlvpsbneyA3WXrDRbaBp7'
    b'NFqge9Du1CaXwKYCtmatXW8UsoUtO6uSCUPlhV2shZA7UnalqdB6tw4H3ETyNxslLizvQhu0CNIa9LYFWtxy4L+WsUEzz/V5zU6J'
    b'jJq3pOIvxDHisJqcSFloAkFHkhgZbVkmH8XiA/Sy7XXRedb1OGY6h+F0yiNdSAlBZsdBHByCH5wMwYs+GpLhC9FTiYJxPbeN4LqC'
    b'g3twgJEGLpnUqgkrKny0TPVhNNRHX2dgbq/jWJAxcPM6yPCmXSw3VNlS5fVoBvlbwmiTz4v/NzOWFS4EYYq5QVEARYbTp3+Fi2Y5'
    b'ji1OdjquZ4Frl6q0PBBbATHkYCMFhkBM3/IcOkxqNzoDlysUaIw4R+vYdNh16HlceIROaSKgFJg+pBStHgxE4QM4S35AN/lBEanZ'
    b'8DAiRc8WpoaVmGVFFICYBftmey8AIZMyNu+CZ1erBL9oVC+19EXXdmokMRTgV4IdqG7vlY0TOfPgCgS/sLvdrnEZz+m81qGv7cLs'
    b'EJW2W8jGacTzbBROkm1KyntDzBAk7nUeMy6z7QkwFoMewsfywxPAK+Lu+OJoRxLKBhTAaEh7DnoT1Bv63g5IAcTqVG6gRNjCJ8cy'
    b'uIlUdtCzcEQfG53ftiw3KPCQ1t8ybXAA6JCv7TYP20jUNQcDfCjwiNoECFxdG9SsmqAtyg0DNhHwEGLZdj3XKwYDYi+IEF12cGDo'
    b'BmUcmvo2qG7c6w7UCPRAqWIT2kjMRfyEskCQWg+qksidxMAI465GRXRsK9tAgW2r41RTdYL9cbUt3kbNAUY3X83NASkUxFyolAsc'
    b'EpXENoHcGAs46Mq2UP61Qp4TKes6nZbfzMRNjbXBN7DQ8YDdcCgMlLdSSHw6HW9grA9qOh3he8NkbTxsh0H5XKc4r/Xbvr8+FsPO'
    b'JgZ44J6gEwvmXuRRGaZP3/pUjPUMv71JSWv7O/HxUU+dsavDE+ogzt9F043sEofIH8OOF64T7D2GNxlQXik5oDMvmUOfyQzPjl3w'
    b'd47F2dwo5joGKAsMSNKKJBiDUyO670k4dK8H6rZNaA8x2uwyA2CNeETXDKA8Ac5wR0/jhKIiiOMZz31H3AuPeQTimk41cGejRH2m'
    b'c4WhuABzAFr+AFW9N4viEFECtmZGX4CK/HRJwyAG522BHaARwqpA3EvAL8L8GTzFk0iM3WAi1muoGSMOYTIofP8ll04tYZGxN+T+'
    b'bJSvijhm6WHos24wyiMt9uKI40piPgKVhMj2BPHrADpaXJPVFdVezQZOZ3TXQ7Xo7Ngdzbi4aYVQszF1PGJ4GvQcJ5pSvz15byU9'
    b'/YmBbabplZKxpL8fejOM9OsA8JkRBf1PLa74FW0ahf6MRm5jnloxXzBglcfF4H/8R7kS302AlkkdNKu/qEr+3MumKXaASUFPzLiW'
    b'7xFAlBz96uWrz0Hr1r4fHOcUDaaC8cCgUBkn7hHXGELepq3saoE/4pv7bYNDLkH09uOpOynEEVNxBJU/NmH/8z176Zc2e+lXIHrQ'
    b'v7c/tGQHtrz/4+r+D/s7ULO/QxCLMxKbubAt8SZkklmszm/kV28/AECBRIwWlHbtCdWikBDTxSBOo7zXBpy4PQkTRQ5ZVZwFZMH3'
    b'OcKg4QoW/bvF1Kmp0hu1tU0gOsbF8yZJkLNvvl09wAt9X5x9c0tDaPK6H10eqkzcMUh0QHy7VV4kn2IWNMATM0mGrRoOQBNAa96q'
    b'pioO64rolpEEuUlg1UjTw1mS4NWExRRoID60XM8pWB03WmQUk0PlLtAqBcW6gll7f/3TdxIldnZ6c/nex3SP8pMP9ncE9AumVPBB'
    b'u+LhhAvur99bfXq6+s+7bPX9F3jshvurYBBl82Snu4G95enp6q132b6Q+Ix+2AoUy99uJKLT/hO9Q6oVKgFJjS3ifFKU/vej/R3R'
    b'JyX11haRWsyFx1SI008sD/x7nl/gw9uwrPOPP8xWtpHftvZd4bulCwZrCXpPAoYPLxxzeYRblibYCz5Soj20e+dvvisuIrLl//ti'
    b'+e4PbHX39uqHT0FS7bJw8Vc3SlYRPqwJrFBhjfDd++vND2X3acY9syjCc7LV1/8mD0jTA9DPgEOmj+DZLCe7pheEpAK3rd74bfF0'
    b'tbgcqap76WKkiONxARg01S2bqVdwXKA/dSwRyT2KONmDXoFIF68kBtsLqlbY3Ly27a2+vXf2/Y9MXKUFAr2/un1XAZW4CuE/f+d9'
    b'VCWA1OqzmyVVhSfkKb2H4PwUD8ctq80anQvPxtVV2I++Wt3699yd59Xbn8FHyjHf3Vs++FxiqPWE37WROTw0WzxKl0mYrt64v/rd'
    b'KROrE7gfpjiTe9QzQCJyENVIRRrJsWuDhUNVGL0JK7q8Cxs9CLXSblJLr0D0jDHGIHJ4QJ4yTqGZru+uGQ4S3A08Ie81FeTI9WMh'
    b'ooLuy29uMVgm7PTZ6R+FeJaIO3TBH0A9vlUrXH/OWRS8/bWVJ2HOcJSpl2o/MjQkwIcl+uDd3cwUKTIdFwMe1ytfyTCtJrNsbZPB'
    b'yK60mMwyhqbl5A0QXoklv2pHdVRsgrMoTHYKLLjBFqKaFiJ9sVxKicxpSimPkl1B2paf3s/UpGpunp3ee5R+VJKeoi4rNjDFNDcM'
    b'j+hHIV2F74mnCKv7NykOAi139u1XZ6e35KWTglDgfZTlp3hjRWfSfp7/M/Zc/uFDJq7rr/Vkqz+frm49YKtPvlrhg4Uv5fUTtkmn'
    b'nn19evbNjwjt7PRjQqn8PkJ1JHqtPlGXWVC/F1Y4CsZBzm7QZ+Z/TdU9IHThtYOSA9LXqnXX9585BsX7HNCTg19c0bxR4F3XdCbe'
    b'WajI7DLEgLMYr4nvUl1FxY5FyOB6PBpqgJoMmvjG4WTaHw2AusjBCcRbxZtjsXtMsd3zs/EhjBqFEBVfA0YBhxKjjisJH1e06Miu'
    b'ozzUhceTXRXEgKPg3wQTbzTzeVwhuNXqWpRG9fKqFUTgiTeEeGnnElt+em/1X18xjDIEgy3fu8XO794C7mCrWz+s3ryLmyxcLbrf'
    b'BO7tn788v/MAFTrw0G353KVwgUtuG0xbpBqh3M9di8dedVJE0PdaQrc7C5iXum6gNmjFI55yQZHIE7yiltK4MF+BlI9vpiUOrxZD'
    b'N7ZGWOyk2mibWWEv4wv2UlfLFZPsFXdl9eDm6pPPV2+9A6UPQO2AIiCRu3Nv+f49dv7x3bOv/zsjOmOzKZCYvwwyBRDVPUz5Nw1m'
    b'14lHqecADNmiTEYiSzpSiGlVSdZeChsCfD882QB5Cmsf4gmjLgbJVEwh9E7CKT7ridLwG+cU+ZTHuyJbUQUFwt0Iu2HGiBqVSJUS'
    b'L0XgJHwp4NxUMo9UTOPs5VI2e1nKZi+Xstkrp2z2SikblYYqpW32SmmbCxIjxSTNXiFJs1dO6eytJ2YwNQYaq7KJzlxkQeaJ4LUc'
    b'sUXOoqqyIJuSGY/jmHo0m2Qf02BKVrooGVLyiY9wHY9jGg3GwB8aTluag4X1ClLWqGokTJGJSyUszcY9FYJD605oQXVRm8NeIpFd'
    b'1i0nydI72wK3euDH9UEYPQOBfqUS+LqIy2nUgVIesusU9vYg6Ff7Igv5OvQGsZ8lw91SR6rEnjcytY33+YYhHofiUmbAZT4fYOwq'
    b'TlKJFYDn3GjMgOtHC1wNvY6iqJOuL/nipRVeK/fZYZgMS3flcTAuVSBvZkulZj53x9ORSPeJrvUBiHBl2u1NBcZVnZUaHlct/bq4'
    b'mlaR1E+XpeYCqGqCOswH+qySwqKBCC3tkarZaTVn2NJ0ZO5BITm41/kCN0VqnJd+ab9y7Znnr73wUl12FAhfwav3lQH2HNRpCHAW'
    b'/M1mAK8+Z5GIoH18EZe+8DtQOyjacjwsai6AJOMFhEVP6MCVx2zG1/hSFFwRrVZRj/LSCdSQ/BSy7iJ8KezoiweiH1Li7fTL1dv3'
    b'xQTZk0KaQvRVwOmrWpPjtDLF8/w/VwIAU28dbAoG+lv6I3biAED0L9fp5R/MrmnlVxLuYSySssQ5uY3DbyV6dfG2hXbQSAEUHQry'
    b'ItENExYKIErQ+0otCo0ga3sIqURRCQIpikb201PwiNcdXeF7azV6DHsgwPWBmOgRkX9Nt8DJxQY3mhkQJWS+sHxcLN1yTJT94XPs'
    b'LwJ7fFMsHhlnvni2PdKQKc+No4YgDS114d/8jTJmmXleNwGgdK5hrrL0eJLyl8pLq6cJZDkbfaRpamUhxV+gL3jaIrsMzCd9GWrb'
    b'PDo1uKqrRHpTZzKsWVcyoMVLvsL14gNUnkAFdMUqG0HJnsq1LHiU6CCGSbr+zLeHXv3i200QqViQqmi+L6un0CrK+p/vgUkoiaj9'
    b'70dIGU3L7BLOVjiVQLMnQVfZWmvaJiBQe8rnjxcQSe8Z/JrzqbjSKpLW4EKoS64QX3rXmZtk720RTx2f6U7Y0B0N8BKPuoTgSjqq'
    b'82x1JdidBGPxwjwcyC5AvCdVbVx5PZ4d0kNijPfB9KU2mMRQ9SN+OHS96+REIxloa9gFHURzXqAx4QoYPH3t2st4uhoQSghHm4Ei'
    b'AYWCV4VBNjJ8A0DfnXhrozIMpeujWDU/mtABCUJccBLQ1Oh9aQWMM+kT/0tl9edApNG+ViZBBk+4+jdyx0OFs7InR6O8mUj4FNVi'
    b'qtSxQp03qPViXZ0CdLQZqWgjOgFytszf5rlYkCjXryqggKg9mYCMHYLtqmiU91GjQbFiF5AnQRDqD/4ruMkXDSkFMOpnCPAQABg/'
    b'R01CpNclVbS6/yOq2Qd3Vn+5iSgLt5sackkUTWYFRKZAw+6Y8vjzQ/yxBVyoPLaWPnXR9lIKGkwFoVJAzkvWg90sd6Gc2VHhRC9D'
    b'Y+vi85U3P1XnK/n1beEqsrU/Ynx2PiOeJKEVEyc1CONnDSwc7GzM0qTJEHXUoXhp38BdkvFUNw1VNmZicmMfF3uHAYck0rpJk+GO'
    b'CvAyA5cLYsDtKcYoxf0kvPpZJE7f6U2DQlcRB+b6ioridZKYv7qe8eCvpgwA5ZJ+l0EfMOITWi1Nf2BdfVIFheJfw1eHFVvXDK26'
    b'xp0ED9/TFSDJk5Yrf4uGSMAK/JwIp7ZeHipVU1spD5by0BQ2A2ns8C+JyRS0hkCJTqE20UycDPU1/WJwzz555TkC9+KT164JcH+9'
    b'+aG2cQukcijA0wqHJ7BgvHDjJtfwzEXNRQcw4PeiaRZHKKV+acA2BIyH4cgnPDYeWhWdAnl0RCwrJrtcT+sK7gp3Y/pNlmwEiIXE'
    b'j2IrWEvOnf4/V65deeH5ujzBig/SbezXJagN25k7Msu2dEwppfzEl1mRz8T0KJwyfs1tUZUoMeUTfOawcY8lioVNQXqCMKPkXvEr'
    b'Ke4Ea/PWZqj3KfGa4Src7Tyq/VpF0gC2X7pbGU1wkow7ZGoaN47tstLFpM1yro73yoikDXJBhdXgdSLipV+JrE2qhDaFViUjLDjk'
    b'OMdCAIwCqHwAmEVhhVMbDMOOwe2hpBHylNhDcKCfDSD44pXjKuAuN/Y4/bUSq1qF8nOYpuSSG7Tr4favX1oTwZxqm3FwngBNmZkS'
    b'J+q4kijFuArsecyjvBckhocQL0Ui360gqZRACePSwFF4AmPoguQ4mOAjMgWqiheZjoZpqzsvtCoweGFJvjbJ5eQKc6S//pKiRudp'
    b'xzr7TWGnpFFZJzEYoQ1zqBtpIKhpmlZNiVktq1ZpbqdTili39pvqJSt9H656L4jqsNYe0eMys4ztyvE2vhW9ZLZ2KthGX7B5plke'
    b'7Y19+mUbhR/IhdC5VwGxPNpo+LPBEnsYXZuD8tRqi9yP3dQqUI8P269qCG9YN7W8POR/IQL1U8a9hXO8/la15Dj6mi52I/sFnY2+'
    b'INCdklxFWys5s1+4laXYVRAYt4oGlwyxJpyc8zt3l18+ZLkDWYrqzr758RGHYxjvi/h9+X4av+/Jaci9xrQ45sgreA7Gx9Nkgd6w'
    b'dEwkc5S7Cw+5MCLXL+KgXj3+9DAY+WAVkfXX5LKoYXBc/mabF+FzDHm5DSgfHOdSQtC3EBiIA2tSqxqrgRlPLTg+XVY+Ad0+Qbeg'
    b'AKdsiqL6JmO0wQ5daIIkYOX6FD0esDRrqusR66ZTcXxrAXoLlHXyiK6H9CRDoHkxPHCZMwKse3x5R2+Dj6cGSmzK7mL9ApNUzZk3'
    b'tHbZeRRgW8ZAZipULqtIbjSvhVk09te3/qgOedUYuV39otDTrrhT3KwKrFyXi9BF9jhViNhNCfWGXNW6MS2krMQll7VYC2v7uEHK'
    b'acpZqngEVriyZpwkexxjUqoCsYPOXNBE8QbrTHHn5h1//lpFGybJdHdn5+TkpH5i18PoaMcyDAOvKOCPqrlHKYFyeZSD63yhky3v'
    b'YyblhUO8m18HgFHA44pApAoTFxUkDlIiI04xyz+PwmUq6EZ+jeLHIdDCIV1xfQ2LbTOnyS5lttXUU0Nq6MJpLsbfdGDflcA2eM2F'
    b'fBm9ru2yg7qh1/FhPKmlEWzAqNsDwuABYTLU9Nf9Xe2qDXwloVIPcNaHlmVpunjZvas9YbVsx8HfHMu/9dZ26+30bIUmFEcym8AT'
    b'8mtgO157gG8MSmDNtMJ3Y2CsyF1ou5rNHO1GkSSp56CYTngOU7qGc9BAA5+2SAMfVC85ti5XO5XBST81WBVp/pS1WluW/O0vWJro'
    b'uSsH0A/V4SHOpl+hy1bcdr1D7mo6vqnfFaHb2urrrXSZKfapBzst/MCU/NHJkHgL8RNP+gE7by4xOwj6+GbHW+S+zb4e7Qag60vU'
    b'2TYv2/XmrlVvCgSnpJMua08MBodOm167NJu8OXC1GyU/UdkCQoI+AAfoJBryGrCLGnhan9Rk8JCPBNV+KNiwMKXPCA7Ay20ItJad'
    b'E9RCm2wzjdqg6/KTz/MHs3N85oMJECyYKomhRH9efPMw71GaZb5fNwwTVPYcPLVn5lPY3EkSuCPw10BPz1P3zd6ASGZL5JYoZOQU'
    b'Qu3LtjQQK3wDotKUqGoyKGRC8JTj7W/JSQCX6jMsb0DCG4ZhzF8Uo0tqP8GfLxGn6JgaguXmTt9/wRzK/dowmQmTGHkhPYrC2TQ9'
    b'EBVw+ups6bICDJ7ztigWBZwusYihBKjwu5ExnWTKDgfikF52q9UAq9wpVmEcWDgYtH5+lgb8AjAG/MU0QixuEmQjX4w4mthK/jBd'
    b'R/jqkgSmtGo1eXouLjPUcqE+AhT7pDhK3kIAN9nfTdFQR9yygj5oGl2YlF0JiT7woUow2s0B19lklzDJxdS74rD7hpq3eClCne+v'
    b'Y6iM+mwSD4NBGo5nHn/R4YeYqVlNB03Dwi0HcbCU4ySglEhS5+56COoVORWvHdDv0haurjye8mb+qkivK9Je4lbIZdYGXrNz5yLq'
    b'egiFXxvvlMg3tPL8zVhHp3QOVhTd8oFVzuCX7jLtMEvkT3KV65PNJgMIfOMh94sninK6nBORe020zaY8Im2Hwe4kPKkABS4V3w1t'
    b'mKpwqylH6fTEUwGorGGlcq7FxHDpWFSNjoPxDB/o+VfjC68Mld84bTx8lAaRA35ojTKwQNy1xbLCc6s1AkGgRYCkJMvrTuAPqttQ'
    b'xRtv5ftQKVeqcwZMp8tDYyiu3e16PbvdVYxMc2c+aLLFIxZlsPOnZyrVl0uLFnMKObHJKnP3lojZhQBmUGlCpcJ+GpuyFdlLJ1Cg'
    b'184KWLrQlCHU72gf0ATpLxvqtCEbOEkc1eV1QUZpdRGqRHGsSvm4cEiRHpVn1EvXvG/gGvOELNwFK+GttnBtyelC08GpAShdLCuf'
    b'uoirtbmFblxDHsyaaO6tCdj6fbxHym16NXcjJkRzqdrzOJXu4f3Udb7CVb5sJy5817jpEiahnVnr58Tr09ezG3lg/m5Use//B1BL'
    b'AwQUAAAACAAAACFc2lpVL3UWAACsUQAACgAAAHN0eWxlcy5jc3OtPNuO67iR7wHyD8oxGmjPWj66W5Yxg+xmgUUQTLDYvGQxmAdK'
    b'otqaY0teSe7LNPrft4oXiaToS88EmZy2KapYLNa9is66th2c9z/+wXGK9tB2bl/s6ZFmTkm6bzscdt0TOdEucxZe7KW+Pw429ICD'
    b'ue/7pRjsSN3TEkZhjARbMXqoGwC4CKLQjyIxdjwPfOImiMNEDNbNNxiiVRVXlRjqz/lwwLdJmIeFnFjWRxhKyZbkEp/ijTQwliQ0'
    b'qYgYe67bAx1gNIeZI8iq7hBgVeVRKhF/6iidvX5smzZzvvz1P350/vtAX50f4fuXlfPlL6QvSFkTOfCXtunbA+lXDr7Rn0hBJdjz'
    b'MNCuz5ziQI6nxyA4va6idfD8stokp9clm1W1DaAYxZ7jw9hXfx07f23grdWXv7dD6/yDNL3zt//5svryIzk8nRvnv9phXxfw/d9P'
    b'pwN1/vGfYsT5OwVkepju9rSr+W7ZmWbOM+keGXn5kjkpvj117bkp5SN2xBM+bv/WDHva14B60za4nY8//uE75z1vX92+/rVunrK8'
    b'7UrauTACj/K2fHPej6R7qpvM2znHunFf6nLYZ0HqnV536pId0u4AJIe/tBke6eFQn3rqkMHxvQfHW3VPOXmMo1UUrbb+au1Hy9XQ'
    b'wb5OpIP5QKqHJWDldvREybBSN4CYAMnbZtXTAy2GVd2czsDejMZ1swe6DLM5xHkf2nOxd0kx1G2THUlTn84Hgl92jvtC82/14A7k'
    b'5O7rp/0B/j+4nK4KViNU550/E6vtnOLc9fD91NZ4quO8rKx7kh9oKdAYvwMA/kbTDi45HNoXWu5aYKp6eMvWUQoQiLnIQF8Ht6RF'
    b'2zGsMzwzmJdVbXHuQQz6GiA77+15YLIIbOgAx9alOH2UneWf6uOp7QbSDDsxz22rqgf5CU94xD/t67Kkzc/OO2B6OpA3tsr0FkzZ'
    b'+6t9sNqHq9Oqqp/OHZ1YQnnqvL8A67h5R8m37BulJ9wlYptxStRIRIVfFlERJpt0x7f8sq8H3Nu6h797SkpkSsGJQNdj5o+bWwRe'
    b'sAXlovIestZm5XsrP12tt8lSQqqbBkRuXXXkCFhz1gUmfvRBO4HQFuRQPPoesKfrBM53gm5CvJfL5Y7vE0SMEZich1aDDISAp3uK'
    b'zJMlEUiEJGIFmmVHgKvg5YEe+6ygyCe7X879UFdvwGnwFbiXqRU3p8MLaKrdEzllQcLOZY3UhOW/TQfDsXAvgcaXfeCBHaOlyyDD'
    b'Yb505LQDfQlT2BgKubv24pged1wp1L/SjGsyfwNEAVUVgyoLgD+WGiL18UnSMMS9in2zz23+C5wxKOEhw62RutlV9QHWzEAhvIFi'
    b'PdBHf+nkHb7S0L5/9JZO3TzTbnhcbyN9oX7o2uaJyzcIKqdu7H1MM3L94cbzBB8pnI8gj4BIQ54nGirEA7asMliKDsWeEY/TIGUk'
    b'2CAFUkEBCYVY4Vw9XzF8aoFnUIQ7ihrombIFU/thnUhZ4il5DlJW3Rc3m0vl3HycopIi3ng7psD4euxtZ+0nvbaRbN8+o2CMAz+R'
    b'riYuqCjUet+fyBP9WWqjycroIDJSDSgCcqtfvkzbJDnIKvgCOyG9rj/xC7Jo3YAGkmLlqaKsHCDfR9V2x4wx0D+BZ9S9jY/Z/hxK'
    b'eqphaNnTiPQMtL/cMSu4J2X7AqR3UZuiODmLyM9zGkUlAgfALliRnq7WBzhGt0Q3yxDQ/NAW33ZcUJJp3/hR6DS0kec+i72HS1vX'
    b'cPGcLcMjyNOi2m4RD6HRFPWTJs/7j/VzTV9c1J81CtBFbqVNeYcqQs9l5Ebh64BWWAXrEMQjRPEA3PyYKay9L82CO7SnbORLRb2E'
    b'MHMVspfjCB0lRi6Bv7/2NxY9lUg1JfVAwIxOIBSAAj3wmeSmKLnbOfTQAjyKDejxlkEPVeioFA1YkQ2WFdH1sS0peBl5b5wGU/UK'
    b'ecOROxRTxzkC114arMOYSTGmXupRf6svKD2XGVjFwTHARjpYdeINPRQaegj09bi3GEUJJyjsGvrczJnocqE9dWAiaPn90J1REQkk'
    b'OQqL0IuSONW278cQb/gCx0W5rSAuQOjI2117MIlvUdw47qL6zZgOxuPBc5eOjsP9eA3mgeT0sFr3wHwH6nIvp+3G8QL0ERNFPnAb'
    b'BVxzK6jEtYenUji4Zgwk/ybeHEULB2iMpbJR7gc+NdWUwqaeA1KPxAhsxBCe6UsNkUtjHJtumTm1NAXG/Ah170fyKj6ji7bTPe6d'
    b'aZwu8a3Yu6dKmqNrJ2ZE5xIdWpVDe0Ljs4I/uNhpbiV1xvT9bbDRKKVuXRgJ1KDjhB+k3ApteqDVMLqe/3euwXCKSGd96mqY9Obm'
    b'A34hT6j0x7cVysZz06OcaSIs3Q39o+7Kw12N4hZSn1ZXlYHvmchLD0TDWg5y19HlBNYfmfqCj5sqIo43QRrPeASRUGimxyMkoSnE'
    b'ZAICSEIeRDsdLJ/yocIY11cgFXmVVBjRLZgOoM81RFgF1eyjQnD+3Ub0GYgf+vMRV3be5eH5+KKpGrgPce1AAm83i2CBA4/A/YP7'
    b'CX2V3vZQeZy57iGMRS3JIsHVmoXw/WoNGn7YuwXpSmTntjzD+nnXvvTcPQXfHCJAeKpRGIlDuinX4PteSZ9WC7CBcRA63gN8JMCk'
    b'xEm9h+Vn7OrWgqx+bunMJ2JRE2Z/Qk8EDOJFrv0/HTNYHLFIoKXCNVTPBZusOy7xTtkK99vWJ9qhI0yAvdySQuimHP1TV5c7/McF'
    b'hGEEQhVY83xsegyjQUE/QshddUtn+rZOYhhQAir0Dzl5AvTKVAL0A+kGFSW5UQtO6JTNVK2pw3WPL1bNdyr8DTJ09SvPc6o62JuO'
    b'fSAsraKYnkkLHMipp1lPwbiQYTSU0mgADg5qVgYBxOitPQ9ZVb/S0oQ+7O86Pc38gEc1jxbngGHBrh/cYl8fgPlYDonRPENDIsIS'
    b'fjIxJi4D/2GVylhfh4RcBpMbFFCE9hguxwSA93BpvvMuA71AFaaCHoDg80C4xiQrG+Kf6A4VanWAyIenpnbKQVw3alYfehGkYRDF'
    b'pv3aBPFov2IaVxGjNRKZuapCRWDmd6nvIctyCrwJASAfy0knh27EwizoBV5EWw4M6YmNiUxn1z6h06sZWlPPbbmaC4ogipLVItyE'
    b'UZwsd7+CMJT0FaJsHVWLLw2K9wiBsMsm3eFrk2Qbl4mkVOXRLXesry5yX2qg41yN4sKVkaCHklqK7guZeUFgFjSjX7PIc+JVNEmM'
    b'QxTehEIMuyORxttNHjLFQUFxFEIbWfTH7n6d6aMmXK03huIMpd5EF1vozoDFtAnGtCxiFtgxn9Buz4Rt4lM0KCynFY8mCr1QWrpw'
    b'cOfDILkZnIJnaurFxTgZva+DOzohY2XgmmKeW6HoCswfnLK25+u4ycjBHUJod1jNRInfRpONGZ1re2LrGyrvlps20lwysp4HubJa'
    b'OdjNgFXPXwYyFzgn+3LtjVI5O8VCMJHUHUVPxKDPKObwtzkfKchBBjr/fADdBN/7Kyv9VJKBCB5zuQh9/6Xyv4zZxQWJaVER5uki'
    b'78FckbwSCMYs3pQstgCKlHqwgc6vfQ+3cNYWtCrx+zN74sgnpXZVby22PmjSgDndDAmRz7tHh0BULDB0NB/MmI8+NAsbnfGfHYfh'
    b'SuGQbNuNyvaGS+LPRBms6D2kFrt8c4e6+NY77wxVwDDz9YoJy8KUdcf93Izje0PUjbzmfDWYDj68irc3TSJw/AIfvloW7BTs5v6K'
    b'AME1a4LVgu3zfuV7KVPPei4lCtAiL4TpELpVblhlJubcSKLi59EHElW+GZgTQU8LAuUDK9jtnlnyyaVVhVVHGHIxsY2ni9WUb3Ta'
    b'Me7Oeeej2SKMoiD2d/yrTLfIryUBc9p1gGzghJPEICknCJuoLGiqQwjkV5z6C0SYGSPKBKIAdqyqCUiZFH5V3UQjVNHAShAqvblr'
    b'wd/fTBKKH6eUP/uEQvLoglyu8B9LkCgO8IYgE3Adq2InomgI1IFBe1mpFRR/1dh+ZDON86/zuGJQeDi9kJBFrK5DVtShiDEVAK6v'
    b'QmjaYarnhkLXGiJv0QoMQNtU5x7jURExWaKhcLLBrKLi4qD0fKfy6785THzu09rGsigHeslsvv0bei24N9SaL85aJBAFwbMPugPm'
    b'GUo21dHDOVawJTecED8W7RHdcuEbBw+2CGcbbjDCuZbKx0xkHiRaTn5rpdWdGy+1Mi1mlFiGXA2cpM2mKchIdQkK085aod1leQEm'
    b'tLcPzg4WgslHjYTfD6efV8ZI8/NST9z5fhAHhZH0wxgrpvcuU82WqWbLBGngwVEYKUsSxdHmd+5GHomAuU1oQsnvRN2AWVWllzMP'
    b'vj3RhsdOLs+q6GrI/+r6o1oTxXZM9yiUYJbLdsRqrt6bUvg2r0/pjwGQtGPBAXsyfpUdL+Ct0KMVcxn82UoVC3Wii01O7ZPaS7LF'
    b'3FbMcn+sZCFMztZ73o/7wKyhE1hz7IuQRHkS6q5DYbE8ZqpVJLRt6IEvC9DKrj3pjOcF3saP8vLSrjCDg2T4F2Qsvcknlh08QliF'
    b'G4OWGPS66fPCu560GAjEtEfBPJqM51B/0ILI2xF5jN1AAEmLyAMZj+NhsQ3dGwiykopn2SzGe6N3yTRfcCF2nuIvGxg1fpOuIq9e'
    b'kubtZU875n2I6W53PlBrnKlOgiE41OHMM94Mh4oc68NbZtHopY/tnIgZ+qegVaQCmB0m2hjOQUZLjJLKA2bnmUIlHfOZ00vw9PQ0'
    b'dKh8i2Px+GrXlJkoHUUXdZA/b96IbMJ8pWCWgsbX09XmjnMtWzvFsTwpGV1KSuakM4MKzdgkoReF0hFmdb/P52C11aZI+XaqchMk'
    b'HglWiyIhpKpEAY6WNa9j8Az5by83BKh1V8H2YTn1q8zqC4zMn642GSWeRNQwWGcJo4ZZ9b/ebCNFwWgzkIqOF9UDWSq7t6PAHi7P'
    b'Kyy4enwBtmiXVYDPC9RbtVyMjJh+rltl5ouiODD10cOLVKXeFRbgncGPwUrjBX70AQs2vEvnz5cRBeVZ1Ud9iGUm6bILw5XMTNm0'
    b'/Xl7qkoFRd4l+flawHKjBudWTk8f2xTVHWLBkjxIDqTGRu9xCEf3YVHEZUgDAx3RU82WwaRIFnz1vzITJf4EtlzFlO3MzIryjhSI'
    b'urX9Q10YNICxsv81GA1NUm2rSqjBaF6bmWX+7MD7I8Hqk80Eggo+nVnikjXbqk0XseFxyTqDHh4LI0pBgAYlGdFjzP/GahtML80s'
    b'o2yhEfqQaSXn3XUlrDnhbKFfEdLY9BS38xK1pr9297btT3374WblY3t1EK/Wfqx37m+Ch+XYr9/Qw9LclRFUkPrw88WN4jWOpREa'
    b'RdsQtvkbsPajzSr1VknwG5B2ZI8hC21Fi2HKGhgjIGSEhPzqr4Pgvnsdyg2OC83YGhU00ixHOyH9yvUTOT/RsdJqdgOyhMDWYugl'
    b'HJ7oCQT3cmC16UWo+chZzc3EUOnLZWrCAYr3E/D8cpouEBVAl2fNeb9wbOyowjSbZ8vh/fMRE1rs+Dpr3+sdwUowabENU8b3tbTI'
    b'9fQI2fDkMwgNrd7b5Is4J2F+zzX4JaDihzdMgWBizqrAdbyMDo/YhD0aGq1zbyEcATaTt/bfTEz79pK7AL9llLNcBFDPkabwv1g0'
    b'YkzelhEpYqflgk84EtjA6I0yA6cF1R5ruOiLrj0cwDcdVYYXhwlxeP9dMq3Hk9+zTty548ivBRitByLonyowE2BY14B72zm7Gk0T'
    b'RjHpuinLx9HMsE9oMMcQ3Cl1GYYIdwSv5Fqm0tUETbjI3NHEaoikPLosye/zAT2KPRiztS7080VJsilnk+0NDKqjGQZxGJjmJE29'
    b'7cbsFuC9/kEY+XEYKkvt60GGBse67+Xn5nzM70mVKGFu4Fnve2hLTWXRTeVX0Yey8vioSGGL6YeBiC5CprKY1FFyocNlRGFqcJnW'
    b'thZHrXVQa8X0c8XRK/cgWEtHtCFJkcfehLWO4vVGYMV5ynPQRr66hqzbaA2odnVxIZJLtPZoSyPrp+5zbRRPbnNfm+6szVcTutKP'
    b'A/8O82brKrdtJp+4MoGwQnrqWyFPBo9ZIFhFWNYNttQD51/zbHy/DM3U+caL823ycS/4XLfUwqtn5boxBv69V2fSefpzIzrmzSD+'
    b'0mWEyXRAIPMhG6XnzIiZJLP5W82fT9UtfrqpqJkgHp/v9/RjTLmE6cPS7D6YGj5TdkcIveRQthux1U57dJEtPYBqLjBODZ4FLiA0'
    b'sYhvFMReXFg43pK8Uta3+Dqz9ZU8fhB5Y2vavEw/83aMxar6qSAnnlO9eDsuZdcPsKPLm4L0MIrCqNSdYK/yaVFuJzss+k11Ehjn'
    b'7St8xxtxRv+AVWUUQyWTIvpk/ToUS1KN7qoIkZDH8I57rMXmWgePr57MPFetrPgZdtzERuo3wgtq6CaOI5tb6V+1o5tpLe92on+e'
    b'yVU3cDndcKtxCSHlpHwCswCCuRKfTwTNv9rCtrHZgcv3ukKdJcx6d7Lx5oVgHRV9N7YoPY7DMtzo2jr1C59+aLu4lNWQYIJNtIk3'
    b'Ruk6SELWhKnFRmocAA+rth3+RcUrM/FT1sfZyY2nwapDWN7T0Bgv8y9g8znd6AY19T7kvIulx8vlzY/1oSUlI8NZ4YvEE9mBPx9p'
    b'WZNHsHoV7XpgSvCVWWee+BUBlz/BCyVL/iMhaD8oS4Tg7xM8yh8FgKekqY98eXwKfiQE9im/bIsZnQ98+8/f6BtrYOsdOem96toj'
    b'BG7yBw4SW+j+v4+s79xBoyBn+spE5o19sB+pEFuaroRtcbcC+4z/2sn0wxyi8xz2pVzVHy9STLfC2ZCvDhEz5OZgbHckJKdcQHAT'
    b'XUFQvKcjOM/b20NIXNi4TelpLaj+uP3pRwR0B0DqvQ/r7f5A8enFzxEArJFqtwUoMt8hE5dueVcQL6ga/fzKOei3GPSeGg5bv+qs'
    b'iSOPcD6U659jGG0rSQOwq5fvvI/ZjUqxS+VeZGKCstRRPDNun10mVa/IaYcWXGVFq4kEm/dhb1sfNadsrlXbym9bP8G52h0p487T'
    b'hfyDHjSJDV2uB17Oo3yIkp56TefDnoYH7VXsuKl0/U9eZkKvQXH9REgm9q+UcoyDMuqMan5/JH10UXPE3jXNIRkB79tPy7Lr1IZI'
    b'WGzfuLoIUz2LoBp2TmibD8vFcjW3odYcZIVw5oSq0iFLmHqrobgW/2GXIqkqvNOr0SJkk5QRhCFV6pvp/Fa6Fe0LtxfvqyH7oz7U'
    b'hUSWZa+LEoB2pbrmZ2UT6etBG6v/rNPAuHHip+qVk4ly2j04o6sz4NenP4y7XyvtmpeNhBY5H62QtfAi4g2+mL1sbd6itvHBVGMe'
    b'LfZUKTAQnaX0bXylJNeNX4qIddnH3PtlzWCy5SVpCrm7L+V0ymKPwb+SgZ7IEUVzVjaSxNPkMJ2e3kwB2q5pcez0tNmInzULpjai'
    b'bubhiepG6LmKi8aO++5TeCrSDWpwz0/ITAaYM6bq9uimaeHpzIhfiZa9cQKX5lkjwQf/dTYeuxjacFQgG+HZ28xFqHjCF/S4b9ff'
    b'ygxFo8qf5Yn1l9Tw86Yq96wq3MBIEcyL/gtnq9GsX3F0jCvbaqlCI9yFqIh/FWT8bvXdKALfjZerplBI/4k0tfZpPOF1KfCN9+S5'
    b'hvAOExPab6vBf/8PUEsBAhQAFAAAAAgAAAAhXAAAAAACAAAAAAAAAAkAAAAAAAAAAAAAAIABAAAAAC5ub2pla3lsbFBLAQIUABQA'
    b'AAAIAAAAIVwzwfclGBkAAGNEAAARAAAAAAAAAAAAAACAASkAAABhbmFseXNpcy1jYXNlcy5qc1BLAQIUABQAAAAIAAAAIVx3VurY'
    b'yBYAALY7AAATAAAAAAAAAAAAAACAAXAZAABhbmFseXNpcy1leHBsYWluLmpzUEsBAhQAFAAAAAgAAAAhXI25FvzYBQAA8hEAAAwA'
    b'AAAAAAAAAAAAAIABaTAAAGFuYWx5c2lzLmNzc1BLAQIUABQAAAAIAAAAIVx1Mm5NPgoAAE8YAAALAAAAAAAAAAAAAACAAWs2AABh'
    b'bmFseXNpcy5qc1BLAQIUABQAAAAIAAAAIVxDYNmtWiEAAOxvAAAGAAAAAAAAAAAAAACAAdJAAABhcHAuanNQSwECFAAUAAAACAAA'
    b'ACFcvbYAeJlkAAD4ZAAAFAAAAAAAAAAAAAAAgAFQYgAAYXNzZXRzL3Nlb3VsdGVjaC5wbmdQSwECFAAUAAAACAAAACFcOPOf2ZQJ'
    b'AADwHAAACAAAAAAAAAAAAAAAgAEbxwAAZmxvdy5jc3NQSwECFAAUAAAACAAAACFcb1OR72kOAABHIgAABwAAAAAAAAAAAAAAgAHV'
    b'0AAAZmxvdy5qc1BLAQIUABQAAAAIAAAAIVzufaKIUAsAAJglAAAKAAAAAAAAAAAAAACAAWPfAABpbmRleC5odG1sUEsBAhQAFAAA'
    b'AAgAAAAhXF+HX7SZBAAAVgoAAAwAAAAAAAAAAAAAAIAB2+oAAGluZmVyZW5jZS5qc1BLAQIUABQAAAAIAAAAIVypAj0eWAwAAJ4r'
    b'AAAIAAAAAAAAAAAAAACAAZ7vAABsaW5lLmNzc1BLAQIUABQAAAAIAAAAIVw+o9K1+gMAAG4JAAAMAAAAAAAAAAAAAACAARz8AABw'
    b'YWlyLW1hcC5jc3NQSwECFAAUAAAACAAAACFc8Srr3SYFAAAkDgAACwAAAAAAAAAAAAAAgAFAAAEAcGFpci1tYXAuanNQSwECFAAU'
    b'AAAACAAAACFc/WggX50LAABJLQAAEAAAAAAAAAAAAAAAgAGPBQEAcHJlc2VudGF0aW9uLmNzc1BLAQIUABQAAAAIAAAAIVzLEKGU'
    b'EQwAAKcgAAAPAAAAAAAAAAAAAACAAVoRAQBwcmVzZW50YXRpb24uanNQSwECFAAUAAAACAAAACFc++uo5TQkAACTXgAADQAAAAAA'
    b'AAAAAAAAgAGYHQEAcHJvZHVjdGlvbi5qc1BLAQIUABQAAAAIAAAAIVzaWlUvdRYAAKxRAAAKAAAAAAAAAAAAAACAAfdBAQBzdHls'
    b'ZXMuY3NzUEsFBgAAAAASABIAFAQAAJRYAQAAAA=='
)

if __name__ == "__main__":
    main()
