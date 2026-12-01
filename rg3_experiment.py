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


    def fit_scores(images, y, fit, evaluation, model_name, seed, region_effects=None):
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
        changes = np.zeros((3, 4)) if region_effects is not None else None
        with torch.inference_mode():
            for indexes in evaluation.split(BATCH):
                inputs = images[indexes].float().div_(255).sub_(mean).div_(std)
                if model_name == "cnn":
                    inputs = inputs.contiguous(memory_format=torch.channels_last)
                original = model(inputs).flatten().sigmoid()
                scores.append(original.numpy())
                if changes is not None:
                    height, width = inputs.shape[-2:]
                    for row, col in np.ndindex(changes.shape):
                        masked = inputs.clone()
                        masked[:, :, row*height//3:(row+1)*height//3, col*width//4:(col+1)*width//4] = 0
                        distance = (model(masked).flatten().sigmoid() - original).abs()
                        changes[row, col] += distance.sum().item()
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
                effects = []
                scores = fit_scores(images, target, train, test, name, SEED, region_effects=effects)
                pred = (scores >= threshold).astype(int)
                runs.append({"split": split, "model": name, "ap": ap, "threshold": threshold,
                             "ids": table.index[test].tolist(), "truth": labels[test].tolist(),
                             "scores": scores.tolist(), "pred": pred.tolist(), "regionEffects": effects})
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
    b'UEsDBBQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAALm5vamVreWxsAwBQSwMEFAAAAAgAAAAhXEBRIo4SEgAAKi4AABEAAABhbmFs'
    b'eXNpcy1jYXNlcy5qc6Va4W/bRpb/3r9iysNG5IqW4wb3YR1LRndbL4Jr0iBZLLAQhICWKJuJRHFJyk7gCnBatfDGyTbpxo0S2D7n'
    b'zmmSXnCrJk7ibNMv/VPuo0n9D/femxlySMnbHA4wLHLmzZs3b977zXtvqOsGK1fY2nuMad3AZkHoO/VQO/0eNNQ7bhCyTjesd9p2'
    b'wMps1XEbndXShd+fWmjBr+j5xFq0W8HpZEDbtoKuTwOq0MjY2hX72qy24LRajrt06Q9O29ZM1sJRs1r86mn8uM/ize2jYR+au64T'
    b'QuvBhtYzlcFnrauXzriX7XrodNxL54E7TqGwebkd3Vxn8efP4lfbLN7aivYeJdzY2fOW1gNutVRIt9tetH0Q0bVX2Rk3bJXOUctC'
    b'x29boa5d6Uz92wXgsNa2rjrtbnvBt2juj5wlJwxmT/WMlJcd1C3PBl6hfTVEbV4EJbpLOr4aJd/2Wlbd1qerJ+YqWqE2vWSy+jKS'
    b'6WvaCW1WO2G1vdOaqc3hcyvExwo+LuFjQSvA45+7HWovYPu/nPrNaa1XrS/XDIP2qdl1STbQfMOxXH3FanXtwKBNZcxpMv193lRq'
    b'2e5SuGww3w67vgtKaLVOE5HoDzp+qOuWuUhGYU0tGrxbbKzTgEWetcLlUrPV6fh6huv0B4JYMM90/uoDNi9aqsCmxmaZnr5OzdSK'
    b'Sqcx/QFy6qlL+3PXckMnvMZHmdLI5CLFnHwPS06w4MDO25zYgKn5dpeafHd5c1HwKKGVgEBafPgw3ts6Gn7D4ntfxTs3tTEplnyn'
    b'oS/bVsP2A5P5ndVAWGBOjsJcaC22bGb5jjVFBGWtUKSHYkGrzIXIA378SqEo2JXalqcvlyswdJkF9Y5nl7V6p6UhRbEwNx0uVwpG'
    b'6XLHcfVCwSjSbIxhh1/BXs5wsdO4BiNQMmJYt1utgJj6FYUx9CNj6q2erEn+kitsOPaUgpYDhjtjECtSGrFqACW90bhGRi4uUL6F'
    b'xIJfVEqlMKZWmKdh6+DoQpsmg61uwS6D3YW2GwZj6g04ErB6ywqCsgZarluBPeVZfqixhhUq76h5YA165x1AS/Nld2T5FCyKZkWB'
    b'6U1Ojg1iPim7KjxAIExjn+00AAX1wHbBiS50XSkyd53AazlhOeks0bvJnLbXDW1f6RAtqtvVLbfhgOh2UK6KDapqoy9vxTf2RzcO'
    b'2dHzIVht9PkgenagmWK8qTVCrWZmCKPd7ejW/ujrZ9HeBm9SyP1mnvzsJ+eV/nbLA4Jk+njnIPr7Yfx4nZNpTttaAjgWZBmC3507'
    b'pxDUXVerEZsaWZVeda22bV6Bk8VsowprRrmyJubh6wew77bCcnr4XPrw3Ief/OnimYslv+sG1SoN5hrlLLjxaZ9pRu10htVa6JlN'
    b'+HPN0O2VOeNSvdOFXc4SNmy303ZcK+z45Q9+HXrFJvy5kkaY4RqJrrA0fUAUGD8rOItXszkzqzAEOEKW02rTLDvZ49x7hoLC5cpi'
    b'qTkzZcE/DvWK3XmwxlDn/gJunWKhXEPo2I1yajylptOCrdTb5Uob+JXLZT4qu/B2GYcBJpiggyZYfVBul2D9MMQ12VKn08CGJjaE'
    b'iT5adshWl6/JVzpxcFQqkWRvtSy/HdActP1+ueIjN+1ouK0J0IBTV0ukYsi4rMWb+/HeNotebUT//hemFYVsNC569JaNtgboAV9D'
    b'JLH7EK0u+v7H0bdg5i+jzY1oc7/E4m/vjL7ZYPFgP9p8Ge+sAxOdxOAHVGVmHnhdhz8GZ6xmFLmkRS0erKdcNClWj4Gz27RSYmKv'
    b'2P41uRpQLSmKnTjB4N2F95OGqgtaUvT9k+hvewyWBXLFO32xuHj7bfRwm41u3gavHm0dsF9aOvK5c5vWvTWApUePb5pytVqRBCHa'
    b'+N5t0s9eP3q1DqjxU/TigMZ/sfEOC+RagpXMjG9qeM2z0SqEuUtDI2007BCktRuG3G4eLOm+oDaKGkiZ0mUt4efXqiXw2TwbTssJ'
    b'dk3Thah8ND2he+/9MpnrRC7cAWBAygwMH3wDPJRmKUGsMAULnuWv0JmyQc1gq6oOubOTtorF+3egiZxJbp3Ys9RIj4b30TTjjYHs'
    b'JkPFeUoINmCOO4NJpkwUwo9g93cOyCxuHR5D3pa0k6072f6xpf0zYxQrJGsoapPXR1aHridBxTOy2hFyRTfu5uU+iO9NMlQeSkyU'
    b'GSXOIk2qQ7ECPDk3X5IF4r5MZ1dkZmUgsjxYsWlAq6KmeE4GT3HGPN5hWzL859c4Pg9FTD968TL6+r5BYJQ7dwpzDWelMtcIK0kE'
    b'MzcNb3MNCAEhgeu4S9BDM1PswlvYXNC2Wq3KwgwrFMnyS2FnwblqN/RTFKXxbiUIhDDLs9QYCxSqVXAntvdQ7kIRGmgkkEF4h9NP'
    b'o2gFcZQpQcyiHYRjfmay1Y6fbVf8mmsDcgOgVOMhyw1WwXlBCy1FNjoOA4xq+cGoxf0fohuP0BXiB0PwqNHWtnAKzURpjHHC6PP/'
    b'Rv+QVCQcqaah6KUw5ynTLlqBA7NGb/pHL2+zo8NhvL+OupGevLk9ujcQII96TwO9hlxhsYCOmNrkwkyJRV/9LX4j/ezoxdu8M/Th'
    b'xHty9COMGQ7iwfXR1lPhF3PTnlS/iJ4gFVDREq0QQoBqm8zQ5HiERpz6pGuY3BFlszjuqXlGsZpaJj20VyCqdut2mYfzGsViAcR8'
    b'/4oOzpXKuKKgcZKC4IiK+4AF3x5EN24nCAYbuLUb94dwwM9rMgSlTKyqya3Ssv48nT01oT/ryEk/b07HL8xA+Ep5XSLgw+HRDwe4'
    b'PeoyhNgQe8PmaEo65lWUgFssYF1aA4bqkGO+gfU+H0TfPYueb+FWYtXiwdN0D1NDIGsUK9t9Nhr04+0nZA2wzOE6HOeE7w+Ho/t3'
    b'R1//5ej1Xrz7ZRLw3HuG5tjnWMrlRY59sQcYMj0dAsR9cT3afMLil9tHL/bYh+dZ9Lw/uvEWpx5t3QfEZdGtIezCqD8EBzngwcN6'
    b'/N2O2C25yj6D8dF3X6qGmK0IrHHPNaWh9MaTqQ7EUS3L8xx36bzfgZPd1pf8TteDPNv2/Y6fzao8ThKIMs5ZMG0xIyT6TOdEVcwr'
    b'cUtrrNNkny5iEakEeZ3v2IFgrgRnysA1XpLo4TAcr570alGFx3650gOwxPzRcbv2WOhhOX5ZjE0SlWxg8b5cWWnZCnQcAPyStsAO'
    b'qc0UEkLmMXsS8hD418SnJjz1FI7JwCUx0ECd1IrF7JHVU/eqWiqVknF8Gt2oyVjLK1e8Km1IDQMtD8Ch6AFMiBcPX1xDcM/mM2LY'
    b'lCXHf/YZ0xeRwSJGA1O6hc8WPkNXsgZLCAEHx9Ri+oyjk64ZpWumZohwLWtgi12n1dDXEhzGHBwyU3pqOJBEWtfONHq55L3T9et2'
    b'pv556eLH5y5+esFk3nIn7GRro5f+eObimU/Pofoa3brMLDmrpm2Beu0zbsO+SnYri6USl/lcJUGHwa3bIGq9Wa40S7BvFODCr5EB'
    b'X1rFb0F2xRfkyuisoWTbaZgObEIVfpN1g5yQ8Dm1WpYh9wzgtgbWVa2hecH/Jj038bmXOWV46K9MXgUAhdhyH7H174dwxo4GW4jD'
    b'BxuASiMI5R48FeBck5FR1Tdhtk5otdCc7ash/JCUYM6JdNkTFNz1Y6u+nKwsmwHzWA6ESgeFfjdchtWaVKxdsJxWplvoQmhHdCe6'
    b'JQdyGrmUGfYCiMRc80xPGM8zLfQ0rCw2XQ2ziExXk3eFrpbjx3UJLLltwWbVRLJ0Ojn8cG/IiUteN1jW13BDOY0iuikqrrNZqyN1'
    b'X05MTZopzlO9XDNS5EAk4ssagz6Z6iE8iUTOkEZA+CSFOW4/xxKyoNtuWz5qUrJZStgoxIKsRGxTBFM6YJ5imaNxou8JDEiQhDDR'
    b'mZHDxIxPBKEVkkv0Jp8ytC/vdMwQJ9rAPAbol0x2ObmTUTXUWQxsf8VGDyd+3G06q5BSAPAI3IMNlCCdP5FSHST1q1nJU4SiprhC'
    b'mBU3CbLb6CVqMcZje17sEFIFAN8ysBUNTS9hL7IrhdjLE8vRp3MzXIDwtZyfYprmlnwzJJLxtJhT5bdqW1c+EuWtdOicnEYEG2WF'
    b'bB59eBadVuUjTsjy8WELj1r4GCyThdYV21q1IJXWUOoQTA4eTyc3NYJjvpbn/h5EK4tOOm3FY9MzmftbS+nz0j43CyxtJwjsxsVl'
    b'OI7hX1hONR502nZqStzp4JxRkJvqKYmZiZhHXyHQXQFSOacwQyfBa5YsGQ/JVKGJMQJi5gRDdMzcC1LIO+GGj3IDiuCRAoPsrT6v'
    b'cfGaGmR013eO3tzEgiBfR3T7NgSnGOhGyHNjQFc9mcKCUvKY/f/Kcf/w6EBG8Eg0+uolUGQKk5rx3v91uujxTV4lxMiel1TgrIVo'
    b'vR8/uItpblpTjP/j+mgXT1xKqvZeTiigJIdOA6w3KCcXbbkdPVkzJU7Bs1HE2lzxOOIZhXimllgCt/dj7UDKgBWaQ6FQXq8i8x8v'
    b'WCV51fAbymteHODApDiFfqFWl1K/oFbUmZhE1Fwn7I6yOYp4IvP5pYlCL1tGUheSl8mTRdpfKM3mqlwpnuCNy/MNkeklmTTPeikr'
    b'jh7tcW3SDS74vtvQZ06e/LVEPdjTX5lyUZjivdo+bkiKmThoUhFRPR98y72CVxHHXJSJiw2BUVZYX87cdGFxWxYPeKk7erw72h0A'
    b'fqZQL2vAEsLS81y5tMpn5uBHv8Tr/WOZpRdcxzMDZH0nwSYsEes/T47llBeLX6hlTiZI8+zGBSz+CJWK6zZ+YSSDPrxtk6rO9shj'
    b'mYqd+VYskMsWYgsBaA9Y5UuHdKGKF62i6g+xM962Ju9JxoU9RlJKLKg3QQiL/7N+l3tituLEF/lxru7EW9MSU1IaohocoGn8cIhZ'
    b'yR21xDSJljAFtnRwN1N6wiIPR3Z0EgBmFQ0klNzfAiiKbm+zQlJRlmU+IciZj9DFecWQjwKc6O+NvtihSqUi3UDcBpE8JH4Go6jS'
    b'IitQoi7GB8j6FKRdfE448PAlU5QE0BgNDrWamZqMmavzZ6pzkySTWjWyzswDCTLCD33fulZq+p22Lm9FmV4VWcIKmaG8GeIhv7ki'
    b'YnxugOJtfoUH+NQ4S3ahdPGYXunLmgvn/Af8CEHaCl1WKOXD7T0MEl700zolnpvf7sNB+mX0aJBWaelwpeuNiWVJlZ2WUye8q7f3'
    b'iLNIkuCJaKqZqfpye6ZeYCQS82G0xdl65KAf7z5TTCsPgxRm5NAMZ+DGo1QUR3fIfkGx9LjJK4sY+8gzB2KQg2jzjRLxQHgFY5Ew'
    b'2v4x5SWrgyryU8pBxpLLnuQXaIaAMEy1CKzG0UvNjDMAViqV0pyL8wnMyzA+KLlKCJIENIBrJE8ax0BmVYRmd258jvmCvFzRC0Ug'
    b'IVdnABDx4UMjuViZLRTUWG8Cm/EvkLgZGxOwT8jVxi9Ukoq70ob49/ow+s83aBtx/y24LvBFU8dD6qawJNz70eZ69N0wMa31lJrH'
    b'tW+jxxtg5CzafBbt3h6DwkJRxiDFAqEdxngI5RNQKbG8f45PahCMcVK8dZ/LPikaVggw6pRGlLiMooV3i+UHCseMJyXNdFK82Yjf'
    b'UNk7+ge8fQMQITePsGFjG0vvN9fxNMDTfGtAtFs3GdbFHhxEt4YUtyoF+8+fRQ/XyVUAYoX6KZkYRLfkNe7Pr6XjQ/gYv34Sb/1E'
    b'Ef/3P5Hgg31AKQxscZLdR3B8/VUO5/cYkz0wKY/aV6221wKfA7MEhKYrouwXbuq9EkTySEfuhJXJSr5k4TSCsmLnuSJ3egWWfJFY'
    b'lb5O9ACUHE+EeZwkV+aoz/E9X0US8peRNRxm3botC89WyWnMLcK/eWt2cbwWkpt4LD4RjEsUp/BbWxnEyC55cCkJZAInkua4ZIpu'
    b'2o6jzmVTZiKLDADnxYEDcCEutGr5ek2yUA4VtLEcMiVwvpuH8mgB1y/ONB4DjXnt9ETnypxzfAZ538aNTL189ir4NQ53X5nPyNAJ'
    b'3YtHWvHz/0Kh4seHubtE9Laf7mS/P1CQTbmNo08VfoDkeUiJ8l4fo7Lo4c64s5BGJ1xpzfIUpyQuuJKrUNku34vZiLWoRCRFFbyL'
    b'iR9WsUBsYh0ZvMF3lpbDPISD02/AygGqlEFNHNSkQat4+48xhwrzyaCe/Bgzvb/4nRXQ1cQa3ZUAQc/Aa7X/BVBLAwQUAAAACAAA'
    b'ACFcd1bq2MgWAAC2OwAAEwAAAGFuYWx5c2lzLWV4cGxhaW4uanOVW21vG0eS/r6/ojOLDcnliJKTLHAnizR2c04Q3OYF9mG/EIQx'
    b'IofSXCgOd2YoRes1INuMobXli/xCm04kRbrIkR1odxmbtmVEwQH5KXffOMP/cFXV3TPdQ8pOvsjDme7q6up6eaqqnc3mWLHELv6K'
    b'MaPt28wPPKcaGKfhd9Vt+gGz/arVslmRLVuNto1jz8OQ5kKWfucKnt1qWFU7O11+c65kZCrTCyarLuK4LBIFsm8as8ab1lLrtGEa'
    b'c/jcCPCxhI8L+JgxMvD457ZL7zP4/tdv/+tpA6ZfypWri5Xc6V/Bc73drAaO22R+w6nZ2cAJGraJXAZ2M/BzjC/n2UHba7LMnG/z'
    b'0TUrsKYca4pmFY1MnibmM0ZpbvHtUvxzbpp+SXL4QlAoZVAalzQWAmu+YWcb1rzdQBYa7aWmbzLPXRnng4YyywMWaDyyQA/EQrBo'
    b'WzX4x6O1iU5hyWplq8USTF1kftVtAdfwycARyFawWMrkCv/pOs1sJpPL02qM4QevhF85wXm3tgozkCUimC1zbguFQtVuNPxKjlbw'
    b'SsoqMBhXEdzxlSR90AecRrSWaWoNPi7TsJrGEOck/Yb4gX9RGpMkumRbftuzl1D4Wd9u+q53rt0067YFcrSlVLlOXhRvfbPlubV2'
    b'NfAvgYKuOM2au1I49/7bF86f/ej8x+dOK1O4bGGUnFqow/APmjX7s2y9WKoXPrVXi8Wi+Iq/cur0Bc9tt3yYXi5XzHKlYrL51T9x'
    b'g2BNe4V9CFIRE2LeC04NVnG9s1Z1MZt1aqYDIr8oxMnJetYKEJCbKDu1SpkzWjktxjl1ln3jo/bSvO0VHP89p+kEdham5XJCw05r'
    b'BIWRMj4DBxYC9z3nM7uWfTuX08cGXhuOvqgwTG/KTrw433WZXlcKrba/KKxe405IorBo+eJzTkqn4NsBf2cKwcVT5YgFOSKnreOI'
    b'gZe0Y/AXLc+u4TGAGgsKFTjJRgCbzZZNOFKnapNui8eCvWx7q1naSbFE/xQadnMhWMzlBCcF2H0Asy3TqgKP8+Z8FQnMV8unKmLs'
    b'lKX8YH/9K4OPM+rHGfWjNTWvce0CCw2rhaIm/sFnwnnb2azfXjI1puFFXvxM1jNnBDXhUi7yYzE5MVNQvxSb1PQ0+3fbboFeWt5U'
    b'sAi6vug2amjj8Mhqjh+A+247MH0eHSgIqMlATRl4DuYvWY2GDTx/+MdPxIyC5nrxlTgvYZKoA/QCzGcGty9/nJIqqkcMbS/0aq4w'
    b'MzNzip3hv0Bhz37WcpvgCByrAWrLZiUBodVy2CeeXXV8YCv7uxxXbt2l2J4H1vcZhB7YUtYDbwKbh2i1+kHNXHJ8H0jqfgWdJZyS'
    b'J2yX3Kaw2+xFeLCqQdtqzHqKqYAHsmv0Bh/whU+/uOzg96WcpgsrnttcwDXQLwvFhediCf4QiTeKRXzkS+WEblrmPPAg9PVDK1gs'
    b'WPN+1ir4U8SLPOPcVPxtfuwbaSbsq9Bwq1bDftddaoH+wECnprNoC4mhmRG75CoTLgVrZvrbG8rH2Cj/4LoN22pqC2BEBuJyHZIz'
    b'UShzsJGNjwlfE3+m2HuyxBkxVvH6f/rg/Acff1SI3SmfXAFzs3y3mZs1onu3RrfXDZNrMX72c6YU/BkjfL4efv03Ix5X0bhesrxP'
    b'bQ+NmM/WhMsHNmyUHrDetEgBiywTfvcovHkUba+xqHMcdbbYW+8M+1vh3hbjq7FodzNa74UPj1l4sD886g+f7rJMni+Wz8BXFm0P'
    b'oquX4W/4eMCGT34Mnw5o+NXPwxvr4Y39Asucji1RYwstMqdylC8SQ3d2xbLD/hqbSRaI7g2QRb796P5m+EUHBnbC52tiXRwffXkU'
    b'7h5F15+J1cXidgPQY2qpa3eil3KjKALYXrS/hvzf2Fc4CK/8I+r2YOMmi3Z64Xc/iNVG3ZiXeLLC7P31MSaEjTnB4vtWyy8KIy/g'
    b'C4RpqG6Brb1224E61WpY3pJfzPDDGvZvw0IsfLmu8JHJZ+UChXorHz8HTQA6cLYs2r8Fg9QxEqLBVxOpRS+PkG50/1p4/a5OWjKJ'
    b'0+LnFGl1DL6Gk1LOJ7xyOCYX4W05cDZGN9bCb/twAFu0bo+NNjaj3a44EcDjcy2AdupZAoBrJVAwiwYs490ZgYUNQYQfE7HUXxu+'
    b'3Ii+2g1v9ljU24cBYk3DLBvRja3R/V78whg+WYuuHMI+wAKO4Tc3nJgn+ZuvYlRM5CGXgFPkedi/jOuED4Hs1u6o1wUuUJ+5bHTO'
    b'op2HaQbXox1pUbRdiDtIlU6KmOXk6MhoN+IMNUWkmQooR7FxpRJCnBCn6uDRXM/PXlxya4DQE/DrLFkL9jk1bl3SA1bd8eBvkdHE'
    b'grPUgmhhNas24BGTNa0luyi8JA0sELDPmawNKFL/gm80b3cCyMC1TgDqSGdSHIlhDzDFPwNAeQ9gBpu3qp+ywCXgUW/Di8AmpL4I'
    b'u2AriwBLmq5criagrVuttj2fOU0274L2VRuW73OMEvtpG0GCnwQYUFHxBJgKDrU8YwK2wqBDQRxQl4bY1ajv5GQcc9RhMviDf6VH'
    b'PX6WF1y35ps1uw75o18hkRFLWgwE+60GhGXFwIkrCVCRE9Y27qpgPi33S2c33BUQ9r/R0ucxoAEhAg9LkLMBuJZMoTQ0mjGw0Tfd'
    b'blrLrlOjXPdVLMXTS8UxFibxGXhWzXbrdSCqLnGGZcgz8xiayUt2OQHyihQjwWncAq+zsxdtHYe7+xRB+w8onLw4Cr95id6P+1+K'
    b'dc+2omsbQE5ZimihXxVeJNxY4/GHhZuPpZdls9LgySeQTwvv7CcOQ0RdGQp7avQTAZlzwWNjeO02RMTEq7BRrxPtHKY8GSwFu2Dg'
    b'Nikc4j7XYbHoYI2NHnSj7aNRF+iu9/D9CaGSHMdH4ChAvhdrwSy44T741/BKLzwcGCbz6rNGuLMV3twffXEY7gKZ/dH1I/iw1GjN'
    b'GpAkGJfKyeEStYpK/y+2577bDvgBKgakIhQtTbewCFVU551hRoxZtjguUVHQlQHKVws+RnwcusoY0fYxYhkd39zYB7riZMKDjdHl'
    b'YxI/IrYEmj2HuHEIdJmhwbboAZzfwQ5KPOpeH2dEr0CQX1PdEnrofIZhrOX+aaZCP9Ebw0O01x9+PxBBjMKRFjQRmkVP4u9jvuEc'
    b'wd60MDPaBggAvgpkgni/6IR72zC+O+oOTCkvLkNELDz2VN02xANAKnntd72VSxujsAGwRwDBXFyje6p+xqfHJZbPvMrKBSSS7jTP'
    b'MVbMHXdE4+NlSNbQE0fVJ5mK1fRXbK+Ymas1eNgpGo411XId2KdRmqs5y/AnKEXfHEdfgsE/XQPxzk3Dm7larTTnB5gtARgQZ/7T'
    b'Czb6/CY3J8T70g6p7ijHxijCb1lNZdGVxVUDcQmgHCSE0Onbbel2Lh+H3x4y8kMSxIJaw48dBCrbHRZ2N0xd7VEEYzoPGyHPdf1h'
    b'uPuQfA1HTaPLh8MnGyy89wjThb0NFfsgnyXYdA3/gECULcTy6e1H/Ucs+grg09EE+ZAHUKTwmr2Lo+S6TtNSLMDfRimj4xKs8MqK'
    b'tl8s8X8TQKvGQf4NlPh/1+5k8vyL9Zn2RRgs2ieYPdkKgMLtDW1Rz2oClOP1BQ6tONDgVAhslJ0zhnYsmImq1maYGqekvRmTb0cQ'
    b'yuk5K62KSwrkL2Jfkt1w3wHuPuo9EqsA/JbrmwqMTWtwfEAsOtoDGxa5Eg9BSWAWJcS4mKUaoQCVanokGEo4kdFaZGLA6IO7ioHm'
    b's4LImQzjOnqbjbo9jF8HG9zHEF7XojLYwPDZYfi8AyPhxGC1Qbj7TKE6K4rWSs4jkhzNAVMc5+YuknsuChY+uRttdTDL4etA+hIL'
    b'SUooTnwIdHwNX0DD4DncuAPPkODEGqNlExifgdRLbqLfd6Iv+7SF3Q6XEQS0axsU8z+/ER0AONjZBHeAaQ7EqPBlZ/hsU/O2Y4eO'
    b'ohp1Hw1/6Em1IKbhwJLvwhOEB/8FKAWTJ7k05FA3qLgxfPoo3NlMp0VaKRcR39llUEvIVxQN1RCOCBK31ySMEckXeBDwHsDGGU1H'
    b'IUbjRA65QDdEWD3z6jgLlKRyHGzA2fOwylJH3UGVmCjBpMRDtR2hC3g+Qo4I0L58POo+VoWhHqpm9SRrKeEr/0C6Wi6Me0uMkRej'
    b'xqE0lY5iG00y29eFxoRyGgPHxKgIRAa1SacysSADC0jonrIk0uKnz8AahLEnWBV33dknD/X8cXQAoeqLDjBFdnZwQO+7XYhGGF1H'
    b'4AeUXfHzu/FSzoTTG/Y7qNZkU3Im194HUbdD2C9+R2WDAaKdb/ugvMfIHQr+xj7ZWRpDS7ckEFqcRChmJBwZsQHrh0/lckB+L+rs'
    b'EmtA/vCYaaUPAiGQY+z1AW5F3WMmDa5DjusVwH7cxlDv/QnlgQIYW9XOzphv5ygK1ZPSa10WCeqQAjYC6/efxA2kd1LBJaGXmC+6'
    b'0nv7iglE/aPh010wmFRiAtrefxw+6Wr2qwEZqR1daVEoZgFm6Fyk1eJLEnz/7vB/EHkN9NwpFbmSfqkMYMJ70fxHAiHFVj2I/V5H'
    b'x0gEmr57hD7ql8KkCXGFCwyURMhg9MXfhi8w5emG/TXU1WF/Ezw7ReWyGA7BIz0s+/tPcsrQikkqoEUQXs/ax3oW7gVcNsQTTB7v'
    b'9NEThjceiaNDQd4/jPZvxo4uzl5DiNRXtwWIU9WyJ5NsMvDYPjrycCCJ5X5VKHfKKWr6ZWHdHlRLVsEKnr3guM2zdVEuaVhBNmey'
    b'lm19WlSBGc2DDw42d4v0q0DPH9ezOFjvxyzaVPsAmWLENvD0vhyEN/sYmcFL7PSMSpmo1xuu62WJ0DSYAuZn+x1wczDzwXH03Y8s'
    b'vLyNk+iHBFaY7zxZh0CMX9DHHL3uI5GplGmd37yjJdOB0wC4yjfEwSPhRpEe0D0GvFyQdfKnwP8DaYQ50f2/c5y8rBhyPmMwP1jF'
    b'8VNTDt548J1gdRbmooAAAhdO5Qv/8rvfLk/T71n4jXNKKpW3cjHcVnr9uoOAg1N8AySX/zwiHJLYVh+08BbZ+FYHUA0vPsvQC3Hz'
    b'oIPac+otLJlzNIDYbn2X+wV4efcxWpzWkVAsno533OQJAvJZmrkrWbGwrEweJaA00SmwClZSpg5B6V7aH2sJkJLG0Fka2rUQmdXT'
    b'rsXRoUeIbZzCLQ99Bl1cARJ4BpTmxChitL1LJg6e+O7dpCSETkoEGiFXsPnRrS0EbJtYI4d480icApU11Bj0KjN1an8k/oPVFkR7'
    b'Fpeqi8WiIUvcBqhU/AHUKevU8IZQRmw5k3dqqR43z7ZNWwDEWQ0u5nlek9cbvErdnLNk8rgnW735JGDlSTUvjZfiG86SE0yoxGOW'
    b'sezYK6bbDnxg4oOanyrFV9ueB3lYUS1/mMwNQAHFO9+GkTXLW/19bdkBuqsma0LyVqQxBax96wVicnNFQbcQtPLysd40eYU1+dhM'
    b'PrYmlZmLuBLQmErImbLZRZ/qySedwgqoP7D2nuU0impinC7pxrcwLpBTGi+Wn1gvLp5IiufFb4zTYm++yfxSUeFNrx1jIxZOquou'
    b'2Ulr9I245g6z+d5LM/IQmRxfzKSKrB1C4c/7GITjtFY5FSpvoXG9OEKct7cV9dawiRsD7cm1JkQxN++e1E29xPupyLbkejKvKSbV'
    b'irhSEaNwjqvt7MlOK/h6ztiZzAmcEupICmMwXS+OzcqJELvEOAJCPVEO1VCY9BkTNjb3mo0h6BpAHsvSy6GbFjUZug5B3Med0g7m'
    b'I+D3UNBSKPFYuXZOEw82rJ/uv+ow+Bo/m2OZJgBaRNQUA0nRkHjM2+2/YD8nsJZmJjFl8MLkKqjye2tT7yDE/REtJxQLUt+fF79f'
    b'XbBVkkFRbuFxhpIUmT1TRWD7OLwisqlU2zQp+rIJfMpUgNaOUzgV4yvCJ6BJxqpeP1Bstt7kGv5gbUyj1FGTLXv8BNSLXjw4FPFG'
    b'4Hk7yCbBQr8Pxl+TS03dFhSOT7QfxUC6WQcRkrzeuF+d3DVzmn+wakUZtwp1WGxKxBSTf38fDjsZ0AJkMkXnn7hQXoKy/XYjKGJn'
    b'CyFl3Aqnbkf3AQhE1LtIV57cR+BxZStVFUwfd+KV5R595y92YlWifMmXVuSFaiyqh9rMKWVMLm7ZadXTsSsjWLCVvbnYCE64WMJ0'
    b'WWj7BpW7RyUArTmTyav88Vptnm9oXHF+Zm8BMO/waWesaJ4qH105DPfWaPu7l/mlmifgfhCfkoNWuwISUicZLmR/2OiZWBf95Z0J'
    b'LieeXQ7i4xA+YS3xO7E+iv5NbLNSkbnFJvWeTF45j0ll/wmdB6TQ2RV1h3Eh8v4rRAvONOay4qbHtV3Mcn+8CyGCqnpfdaJrN2UO'
    b'zSUIe4q66ypM/pmiEkrXS45F3BCjBPwZZNjICG/BxYzxU726rldKYCykq3E1hCaT/QFxrJdSfIFchXf4KBMQzWzh2ikZ0Pbw2l4K'
    b'ncK7i3b106K8XPQKlyBK3koxQozW9xHXQuLSeFzHuyNqNZAdpWLQWGFeKJvqhjBnHHX/Hn73GJ0ZRCOsAWIWOsZsD4WUBC+qVz0h'
    b'7Yg+31Brv+IyV4fX4gdS+uc//Pg/zpJpHWworWsqHkHkOTo5UdQKQjHfY+7miKUuUKm9Br1plGoqVcxyHGrLxhhpwzzJr5rKcwWL'
    b'UBPq5IapX34RK1WwVtBCbQcmSAoPjoaDNVn4pK4ZHata9tclnUj0eg+LtKCt4dMjeTFwb6DXXYXYufzCf2Lwlj1PStwHa1G/T6ea'
    b'3Mj478/Dhz0JYUkJJJB9RYnVagcupKSQ4HnSAia4DCqL/oBFAl7eA2g0fLlxZmKDjZ9I7ED+bw2yiePh9+COr25HV/rR9rFyaQUV'
    b'MtVdkNoiXIuoVFDbiOydp/do7PtYSeB9ChDE7X0z7e3QYag9Ddnm6Xaj513uh7AUCxpwoq86secR+11qHwj8qO4avf3uw0neLC6I'
    b'rFNhn3wbSTktiYn1ZIjuOGh3DPxFW1T8FfGPXCy/VoM3PCC1knpGlSLySLq0qD6dzh2H/ct4LRHIEd3XikMEKQ51NXGgu1c1QOYW'
    b'8aUYqieKyhpu47IujLFkDd0d2tKhUHNKWrVrAQgIRNZI2Qrj3I11kwBghF/LQwo3e0kHmJooiMOTfsU9XiK/vv/TCywHdr4f9bo/'
    b'vYgG6yA0fjjiLs7TDkUlUVmO9zFnsUXPrheNxSBo+bPT0ysrK4WAYHG94a4UXG9hOgCr9Byr4U8v2E3bswJn2Z5WTPXXwaLj1S6I'
    b'duAFq+kuWY3VCzwrpHpVYHkLdlA0Lsw3rOanBkDRRtFoum4L6bGmCxzYkCh4EMIhJQEFDm/CwQxGnT65LtETg8hxdRPEG4MJ7I/O'
    b'TVulcUcSIL/FSV1QymApq+H9kAEYc7gpHIjemhf5n3p9YkJsSS6eSHXpsbHbu+HdPrZY5H3css4TXdil38kFXY7Z0OaeY2sirW96'
    b'4MkIa+LkMuJK/oQbYjlTrbVMx5eAxO0HNV2bVhPYTMVUV+OeQC8EeG67Wcuempn5rSjB0Zmfs6tWA5OI34hjFFuSPIqxCX+itDaB'
    b'OVFZG+MsFRV5AE3af6K/tL4l4bl0sQOwATPVG1YuqfW/oheTLrT1NmUim1wwnDhZJkE/pxGspcOkMNv8FkTqxrS8vRjXCMbubb7y'
    b'wqboKY651tFViKMDwnBC1U66vpm+IJ+EylvUVaSCg6C7FsfPnc3wGwivXRk5wFvRzapU+UM15ZOq1wlMziteKE82n1Shk//Kchbv'
    b'3jvN4kVxNdzkdWkYeimH/8/w/wFQSwMEFAAAAAgAAAAhXHQsyiCzBQAATBEAAAwAAABhbmFseXNpcy5jc3OtV9uO4zYMfR+g/2Ag'
    b'WCDpxKnt3GVg0f8o+iBbciKMbBmSnEwazL+XsnyRL7M7i/YliWWKIg+PDplFLgjlPi4wfyimvOeL5/k+w76sOEWLKN0m+yBuF9MH'
    b'LtDiHBBKcbeI84RKtMj2yfl87FZvTHCq0SI9JecsMsup4EKiG5ZLMCjeVvHLx8sGLDNWEFZcvGu0dh/L+oneGKFFSr3rtn4uBSu0'
    b'cn56hHjPHMsLK1AwdPi8C0n8RFL8ht4oLX3MeSxuVGZc3P27xCXCxeN+pZIONgIKhKmS4we6SEbiCxiGQfk+8g4p5azw74zoKwri'
    b'UiimmSiQpBxrdqNxiYmxRCnHebkMD+X7Otwcbvd1BD9XnrMcbSJY3kawbJBKIG6ANCzfPSU4I14Dmq3KKrbvfYkJqxQ6le9xgtO3'
    b'ixRVQdAiSMNdFMS2NmlKC426/aaAPfA41UJCtrOmtoAra8pZzvRnljUBGsMcs2IMH3z4muawoqkPLKjyQiGALsfvy/AUmPyjbyuv'
    b'WQnWYSZXNeguQh0+mLNL4TNwqJDSWOoxi7xnJgrtK/YPbT0ca+j3Bvqd8cFZQf0rZZerRuFmF0OiGgBVJU5NwfxNsNvTPK793K3Z'
    b'Aa6BZfCCkmyfpbGm79qyKMEcA0dtILhQdyqBkw43mo3kQLdZEE/C29fhmRTD0zS8/d46bvj+FXAlLSnWy2g9wNSCGrTEixpYa0gG'
    b'R3z3CLsNMpi+fq1NGiZymunP6drcA2v108OJ9p4DqWgJt3KA25x24/oEwbis1q1+lFR54/ARx0r76ZVxMnuiQ2lHZ9pMtCjRthWE'
    b'/r3SUhhlaMqdhdkBeDKMart30gg3wWmcxzGYuM1BuDqvcNXP5Bzfr3AFasZSVAhDQ+sGUmAYvosqp5KlSOOk4liaZ2Ud36+PnkQJ'
    b'F+lbbPWzTgvq0dI13QNhD2NUGzYmuG4XbVCHFBM8KNAWEpstSJPYq+e4cQI4trjaV69u6Wbt2ptPqMaMD43OYyNV5fAaALDEzhiQ'
    b'AIIGerVZJ+eUEOIWCSr9E6od4rSSCnbXcVI5eyZC8PlmpGGe3vObrqZh9ZTKsnmzTKSVAs1WLOHUe4pKmwhRNL2T7WVqTHyRZQoa'
    b'dUfnruOaBvcftcZItxeZBtV1tbosn0qFUzojEbF74UJDzZdRkN89RVPTdmfkypkd3J5g5Db+RGHGjaGJJxFaixwdJhiNhpSKD59F'
    b'f23TiEQkc2ll0plX+m7/76+jA8rXcv4S/DCEgQAbCYKr2YxMpkCBNwaMs1fOBgdNU8cTHtvhom6LhKZC4nocgpmESpOnfdM9fk68'
    b'kYxCu91l6cgGZM3w3NY7DIJv7VAEmzguFfTW5sdEv8Y1+KJs9kdfhwhr0vXBhic9vRfRbrvbnWzq9eSCTBFiuNOapZg3a4BwNy0C'
    b'Oz0oq2e+x3XRV4oJfHbY4L2Rq4HuHkcNZX+aeEkEedReRnbdgBMB5sf5XaRn9Jmc6GFcO9ur3ICgwzWdmHH6S/PLrtUUM/mtd2Zq'
    b'trpiFHkq4A2ljz1w9kRokiAPzogsLwlehuFufT6sw+Nh3f4nAS8wwz/gkL6Db9tJz1bKyASVNcBoHwReCLX+I2pkLBeFABn/M6eE'
    b'4WWvR6ddaAZ+I6iOdkPb1kt0xWrZdK6/REmLv1er/2d+HuyS4q4QrrTw4GVsffifjdgfX41zOvA3pVC/5KKdmOuQbWwosglA3Cj8'
    b'Y/tld90M4PoKe19R8/dBUZ61/x76guH3rmCBWzCb43wdDJ4GyJORsUGUne7WMuOFx96i77FOKcJaY2eiOUSDaNrN7p/gnwRn/716'
    b'kyl4OsQHw2k9iL/Std0u/UMctjMQNEruiHI0ZzUjuq5i7nrFHBxuoGmr00FbSppRqXxJSZVSAve27lSF8O0bc8Lq6Xp54oLltp+B'
    b'mFDQCm8TnpRHsYJGVumPj5ffXv4FUEsDBBQAAAAIAAAAIVxu/rc/dAcAAEcQAAALAAAAYW5hbHlzaXMuanOVV/9v28YV/z3A/ofr'
    b'Aa3ISaHT9DdHUuBuWWsgTQC7GDAIwkCLJ4sdRWrkyY7qGHBTNXDtBEkKO5E7KXNWu02KYlPtxLMBd/t/xOP/0HdfSJGyXbRAIpN3'
    b'733uffm8946apqNSGa1cQgi3A4IC6ts1iq/Be81zA4qClmPTAJXQim+6ltecxuHmS7beZ8+7bNDDBRR0AkqaJrVr03h02I3uv+GL'
    b'1IeVuk2sacyO30Q7W3g1hUlq1IYnQK3AIkIVTDstEoAiZt0fw419NniN2NdDtt6LtnujH4fhvR4K7/2bDdZQ+HAIu1EXfnso2jgB'
    b'BRQedVl3wNXD71+GD4/Dwy5iu49Bne2sIbbZj571YKEffbWOwsPXo+MhrhbUyXWzRj1fnv3NKft6C7HeZ9HTfRBcAwAUDh/Byh4b'
    b'voTHPvt8gNg/HrPBMRodrEX3d4Xe5h6AI3b8gu1uj4ZfjQ5PUfTgMbyg0X9Pwfwzhzp2E6I6Nlj4st2H+IHZ8kgRBzSCI7u7sPKK'
    b'ba9zF8AZrhZt77CNNyg82GL9rnCytwfWgF3sp63w4Ra3jn074IrhwXZyPhxfvXYJfuttV+QAMtJsmT6ZF2nWAuIGnj/XdgvIbpqL'
    b'BJ50QY44dYueZ804pt+cMynhCVy2gRXLxtwH7/11/sat+dtzht92A6NuO5T4ms/J5RvUb9OGQZaI39G0TsEWnHurg+7ehc2WT6yK'
    b'XdV1cQxCRtNsxYp8L8bSWkqxhd55B72lULmm4RB3kTbQVHKUUunIc2IB/VrKk3rbcf5IqKQiOJL1TGkok65Djne77OA1ir54yDb2'
    b'oo1jxF4Mo+1XCOcviIAEyGPIIGJ7T2IWhkfr4T+/ZIMu4pl/8hix5y84rSUcf8L5c00RSKy3BmkPN9fDzT0DQR2E2w+AI2vs+X5c'
    b'H+zpE05z4MPo4CfIO+u/DB91AVV798qV339kQnSatqsZhpE9RtcN6v3JvkMs7V09j9/OHIVVIKYvDsRv8pE9u8+erafw05lxbFdQ'
    b'6/bCJ5Adg7jQkwhwU1BUF/TQKn8jnYJrNkk16V9jAFq6kJWuFVPLbrbawBFUKpVQQvtkFRjmG03PIs6EgFwT28IgsQ3GKG7FJiyl'
    b'Tfjz7Pzs7VtnTRjjx8X2a+FbDY96H0I4Si5ZRvOEakuGbSVlp9mWqpWlpEo46NK42LJ4lNyhAo6eD0MzMDSByaLAFKg1CIAotBjH'
    b'tkTZxjYbDTOANT0uyyyIyRnJDcnUft0xF5Ut/FF0AHqmA2SRLFIH/nCoTFN43/McYrrn69Q8aFKQi9LY2sD+lEAHUM7lMbQZnJ/Y'
    b'5nUBxfifY/bdmmi9R310BeoVx+g+oW3fRbki9ctFaFVBzWuREva9ZVzO5TmR8+PmK1MPmYfEX88hDSZA9PlAz03ncno+V5yiDcCw'
    b'QC8JtGoRObAtl1d+C0lLScqoKgFNZlkqXVbiekY+jkO8OAV256QzqyrriUtqnCPLpOZl27wcOLYFvmXGrmgGw63R/04hPEMYkLhc'
    b'bLxXPlfm/1u8YY2GO7xTSGlocdDfeqz3w+jkwfXiFKjm8iq0uWKrDFJ8+p4A1EEv/PYHmHl8CMvhiti/vgj3e+E+nH24C1OZ3ykO'
    b'dwswY4/FZN0csP5p+KKftuNeL1zfBSM+g39ITluphqJHX4I50dNU+ypOtdL2UHPBITzNxOTxFBkvs6Mtzgp5nsohrHZPWbcfU2YK'
    b'qauE7KBjqbiZjyVkm08kRodvwkc7KZwJNkpBnkX+JO1a8KwOmC3arfGJB0MBY8kCsQN/hR+ZQOfymbkJhMr4BQHroomkQrcfnIZH'
    b'3JITdvIqFbLilKKOpNZq5mLCG6XtLspOj7jJ8FaAoqam7dw0F4hTLfCipTAf4jvKGUrWHDMIShhIqeAQPObyAJnPYWT68OZwKIdY'
    b'Cx0hR23qkESkXLTspRRK07RdnI5I4yqyrfMUc3llMg9o4+okkOkGy8THotKEC4Zc4dIgWZa/qYOk34EsMrIEFebWoMjGhgbtZtP0'
    b'eUJTIeJw8caEBTFG2oZ4LWWFPPaXU+UT14LGunLO7RESZkM3Mzuz1mr2Jul7Hkw3ZHm1dpOfvUjoDYfwx/dBWMNiEkKcTKcT2AHO'
    b'3N3i1ez9c+bWzM2/zM/OpyXViE00xBCuVM4M/MJE8y1MTPyqKpC7WK+m8YWfZ/GxWMeFZK5L0OyYvwjT9BfFB9e54RSaaiEV3ALi'
    b'DXvJJsvTiSnxCuy1aQCZnbWC1K5c+9gHSgNN50x3kVQmolBdTdulWMK/2sZR/4MZQPdYaNuOpXHD9UIqJTfugHW2a6hvrIsF5PeQ'
    b'3B/Hgp9WuVpNaInypQu/V5LPlbTFMGP51T6+I834vtkx6r7X1Dj7jL+34YNknjiEWzfjOBpWdK9wxSoGUzl5yvBr8LoLyLhE4huU'
    b'ALJdl/gffvzRTTgsN1FnqvEEvM7iD195h1Vv8bVG9bt4NfafX9Yy3Vk0htThF3qBdaPu+TfMWkOTbqyAHyok/I+4h53n2jU54lfh'
    b'/zhVM+OaW5EFD+RY1TUQ/d2lnwFQSwMEFAAAAAgAAAAhXCB4CEmWIQAAInEAAAYAAABhcHAuanOlPdtyHMd17/mK4Vq2ZqPFipRc'
    b'eQAMoyiKtFihSBZhOw9bW/FgdxYYcnZmMzMLEqFRxSiwihal0sWiBSYkQ1XRtpxSVWiJkqiKnAf7T/wILP4h59KX0z2zACm5SsRO'
    b'X06fPn363Pp0OwzbwfKPg+t/FwStaRkHZVUkg6q1BN+DPCur4LlgOUiG2GaYD6bjOKu663F1Oo3x5ytbZ4dhMmzb5mWclXkBfa4m'
    b'2TC/2r30k5f/efX0+dULl2ybzaRM8sxt8/Ozq2cvnLdtkvFkWsVFCa2uj+MoWwxaB+/+eu+rB3uPPmh1gnE8TKhw9vD92e07XFgV'
    b'cQxFe589mj24vf/G7v6nj6E0TbI4KrDpzoOD3dsH//H23lc3WtsC5UmaVDRQEQE+Y2i6f+uT2c27s/s7s3u7sy8/nH15FwCVW2UV'
    b'j6MqGeAgn+8cvPmFrasKqBgl8RAHevLFwZ0PVZ0YqIqvVa/nwzilwYZVHddihIPfv7v/zsODdz/df3Bz9tbDg7ee4ITTCVS9fu6i'
    b'BJiMo/XYQrRtOsEgQ+qcOn/eQSCp0piaIipI0l+9wyME+//9yf47OBDBxEnce7z/P09mf7hhq6IsSrfKpGS89z7/Jji4/Xi2c08R'
    b'GTu98SnMOZjdujv76JEceRwjX9HQUBYE0WAwLaLB1qL6DoIsGhOEB7cP7tzef3cHgA7jclAkkwqYhWp2Zp89RtgHH+0Gswd3Dz64'
    b'GcDyB7Pfvg8/EZ39L2/u/9evZ/d2gv0/3D+4/3aw//XO7O4ns/u/2r91c//Ww26ro0YrpimOFnKPANfg1hfBCwqW+m4Hf/0q0MPS'
    b'eMhkcTEGCvRa1QS+WqOM/qXfVdbq6wEGUTqYplEFo4TXqwn0y7bhn7yKUtpwvWoCw1WZKusEvwifg3bbUAh/s20aG35h5fYv+gR1'
    b'm4FPinhAO6iJePuPbjQRj9cQ1lTT6O43+x/DQu3enD35+OD2XYeetx7ClyHm7pFUdIkIeM8l6+5DJGsDFSeHUG402dYkg45IthH8'
    b'+AWTC0ezhMOmLrGAVlGa1il1/9ODXZxVnc3k7CVZ5pDwKTntaBrp77k0Ooy7RlmNRtk8GmU+jUYnavQ5cyIAwTD784ez3z5u2ImK'
    b'zWZ3bgSGksgps48fgeRjQW1pEey//14AkuTg/bt7j26A0Phk73+Bq978AHbq7Obu/sf3ghOzj94LoHLv67dn//n27A/vzyHjS8Ff'
    b'PwrqtGwo9pjuaQj8FGSWpH4p+PsAC/kvsaWmO+FjiS8+FZfWVgL+FeJyAIooGcLAQmIiF/eUFAREWW9XxTRW6EaDahpxG8nCqFXy'
    b'q9gW/nShfbWhOrAO6EkloCmEUsHtWKpOSj30pH6Y32uz786rjMaTVEyKUbCz7WKBOx1RyUVKCEZl6SJvlttF45jEnogoIaapi2A+'
    b'rQb5OD4XrbFOtRbKmRT+OtViWhVAM5PaTOKrwKo4FVTcoJ7haxIXo7wYR9kgJiVL1g2UsyGDFgRaIVDANojqmGKLdNJyaN8C3U4m'
    b'EKpU+NS6FIEM8iL+OY+/XkSTDbQEojI+k6Q8HJNQlZ4FYyWbpil/XeC5qSIakJfLdFYz4lLbuYiu6p8wmQpNoFGUljHUxJsxriF9'
    b'ehyeT7OqfGXr0hQNwSy+GvxTHF15PZqEZEymcYULiEvQ6zN+l+xnNh2vsW2IHVUn6DWaZgOUUUHM5mlYRevQOQVeOQ9yrRNsRuk0'
    b'bqt1YkTiFMAY03ZQxLCUp213wgZIPwpCA6cNnbrmC7qb37YxjRQcWybCUAek3qk8qwAwdKH6JaWiqmmBOOPntpzG2rSq8ixMkd06'
    b'bL11gjw7lSaDK7AOMMsBkLthPnr+LYaAcq2lAKgJIUJbE0RetzHlZVydrIC3oDwOW1GRRAuEAZp5+FeQRKPgTLShP5gsZRkPWwJp'
    b'M1w0HJ7eBGTPJWBeZ3ERtgY4v5aZafsoMuWkmMoQiZSvXdb0ANhFPEmjQXxqI0mHRZyF3W73wtplQKALAxZJXIbYvjsGDgp7ybBD'
    b'6q9PkhU56wIBDjPiHXBz2u3a2MMENm6k3KDgusaypQyHFgj6VRgpWw8V06L3hG3b3Uk0XK2iogpfhuU53movuZDLIhQA2a/qFtOs'
    b'7I5AKIUFydguiY1geXmZhZD6/sEPoEoJGVGpS6ia5IuopG8fiU0HCXbcngkJfxSSYf4ok2QSowfRMGHqX/Z6zgQ6cpyOxL/fvZwn'
    b'Wdj6Zavd9wfZyKucV2nudknG6y3LmWUxwJ3Kk54U+XA6qEpgkz7PwnJwijva5YQX0IPaBVvnj7OdPwWzO0/2HoOtpHWm3WzDeJAP'
    b'gT1wI0blVjZoHcXtJONZvoBhlqyz7/qynhZuy2Pnide6SXkmyUAic+t223Dn32582PJlFa7R8eCXvwzs5wnTQ/Eww3Ew5NY/CrrH'
    b'j58IVvizW+Wnr03yDGiaRGn4UjtYNBVnkmvxMGS869uJ1UIIHCbnI5RFdyPiaoOarMS9hZVLYoUH5O+CZ3wc7Tf+k9GfCv9sq9lA'
    b'bzKOuqCmT0eDjTBU5kaQcIQkGPS4BGaJgwBHxMNe0odPNCBhimg74lT92hHXgnvY7r/wArClwc9iXjLmoK1c8g5qJGK9/3Mkp6QT'
    b'T7YHUiYuoiov0GjP8nGS8Ud8jWQwAOgDPZQ7rnYVf/W7xtwNxTJ0iDTJsOymcbZebQjpf0yMYJbjOi30IvMYGgeANFFbQycfwqKD'
    b'OyX425sfgBm5Ay4WOgjHYZ+A3zHbuRvsfb4ze+PRwe0HATgKweyjN2dvfaFdg225yjQOGgR6/sGLkgCyqeLvQE6e2L01OtGC9SJQ'
    b'hlNfphU9cfw4WPlU0zZVJ2ibf9/dsdfVzqS2h896mdQDtd+uLfN0gibqxSgpytBdYxQ2qBzAnEHxVIQOu0+gByhkaxpt0uKRikMN'
    b'x9xMyi7pt8VqVmKRQZ8vK0jdMvnXGMUCwlsFLqV2bS7GZrJfO6g20O4+XRQ5KHI3VnP21WDvi09BHJIPfevh/u+Ns6x5nk28qglj'
    b'7aDyLC8HBj+lT5dUPU4FatkeQbwr3te4FxHdTfV5uX8YsuTM/vZ9cG2CvSePwENFnGf3vpl9vXtwexe9ntnttwQvmuE1FyDiNNBi'
    b'wMI4tHjAypWiWEkKXE9Tusmll6ktNK66JPZB+4D5uwkFm7rgcl/tg20jTV98MUAJxpoiSEqYZwzIRKALQNGApHm+REdnIR8tjPJ0'
    b'GJy82A1Osr9BRA3GU3RqNiLoHYGPRub6Rl5U3bqDSgyKDCntE+B35LwK103YDIQmGA7oToSbVClMh4p/szVGtaEKU1YmKrnZCSIQ'
    b'4UC0CH3tTfjTho3+0rYyzdQGyScnLwJOOCYZKIgUkHM6iEGqd9aInyIE8ePlYA3/rsA8F4M1gmEVbRwVg43VQT4BBQo+ldRI+M0y'
    b'gzBrWdXK366KNI11BBXFTAtJzYoB/Sq9eDqMjmYyWrWer3w9W5Sk5m3X4fAIRZOffAw8Gsw+293//af7n93+y1cchw72H/1xduve'
    b'X77yQ74ULYVf778HTT7c+78nIHnBbLkDzB3sfXZj9vt7wB/7v/sGI1x7X7wHBo2Rv45XCohJ89BFzMEBI7V+dPk7Y4HEJCRczjya'
    b'QJ3AQa5Dwao6Ut6wwd6jO7N7N3Q0+uyriNvsN4/23/owmL39DgcMoZ8/BZIrbzya3XyggmQgVkDlze7/juNhNyiEBkYjDL33+QMh'
    b'Ik2ECF1j7UW9skWMjqLOY12sfwV2LnEqhu4zUOkDz/ctkbdp83qcLhVKUiIlsRW3Rj4m1pWN1lBILPPOC1WPFV9KLEoQvE/QYrRc'
    b'gy0scztYIHQDF0cjf9oFSftIVQeLhipG79dAEA5z0KoBka7NMoggMpXbXCC0KFDYdbZIn/HvJemqUAX9Wtq2cqUt/SRU76oJo+Au'
    b'u15UwJZnYNH1jGpYBvxFRqM1J55Dh4cQa7W7rlWkEdbtaJa1VmLu2IaWboHwrTUVs4CmvOZzmhrnyp3ERp6X8Sk9FWkTuZNbck0n'
    b'uzRpPiA7DF25Kh/k7Ja2NqpqUi62cDkPabHYansmyLRIlZX1s0vnLPCNIh4ZawDadHlzXYyKaFySmW+I3nFofUQnXoGOIPwRHTha'
    b'5/j2R2CFnN9x3HTVYSMpwYbe0uGUVWwS6kLq0Gm1OgBW9dgWG4YDjVpIqcIiuuqV6KCiV8wBRSikEKLpTnFFU6p0bTaMi4uAdlh3'
    b'K9eSbPjTaK0MU0AaA0urtJM8uxoaAMyTRRFtdUdFPqbW3X+ZxsUWt8+Lk2kaPt8r8jRebkH7Vv95bUKD24iOqgIU5COCZ5kGvg4J'
    b'dYWOjetAK5O1FO22GkSiMVd2oeYszP8abiLVnmwqwGQFvPrFYOHEUkO3hlCdljGAlHL6PYDttoW0bX5pkobYQjfYdviBqFknwZV4'
    b'a5hfxRhlvEmxUd/WT9TEcPZd+rgwCqktTLsA89+x/bn1j4Lj2iRbcoBN8jIxdhUsdX71XDwCu0r1e4FHUV7QAkZAvi+LOmbC1PdS'
    b'sr4hO9eaB69RSB3c39PZcNEHvi0RP6YikxtReeFqFhpEFV26QKe2PyeumRT099V4FE3TKmy7M85QTzL1egZoz8Ds93VzbNgd5YNp'
    b'aUFQGTGpLtNuhtxevPdW0d14Na6iJA11qgNFD9xtph3u5iCEVNgktTCsTk6hggj8LPIoFmUOhOxbbuRXf4InIFZZ6bMRFup8PGI0'
    b'Eg+/QKULaAOBWtpIhsMYjyeOGWh++3EEf67VOtTbq+ggDwBN3dMAhtbFQDNFBva+erJ/f/fgwx0RpTMwfUWUJmMySebFM1rH/3bj'
    b'NyfI06Bfx4/rkEV95nREUEMvFMTXiTluRLZPaO+/fQNt6798FdBoLYyPcHZNT+gtbkuNXmDkXYZlt00uuBv8JvdRRZ6PiHE3Bqbb'
    b'Zg8vehFtCbm5a51ua1FRAsEaThoIKDqzoMLGrnjniTqhom3DBhzaw05C0irS4JmmDVcPk0082rGYLECDluiFZ59gC4EKrozRiYCl'
    b'Oea3M2c6y1oBMP7L5FB7wMtqK41RjVwswAAtqq2wtbAA1tM6xrlQr8nAGUfLapOiQyU5rXJCJ6JyXvoAyoqEnp1HX4AkFSDxZfBN'
    b'mm4wLWClKsrcKaZxHbGqiAZXjkCM2siuVNA0HAuHptG4SzSZgBgN7VmENxKwJ9jKHv1VJ31CiIA64vTPA0H81tLHoBIUByoAolXd'
    b'XkhLanLgfqDQaEpGfLPIEAuF8WNeJ73x3bggigE3xozt9h7ddTxMdfSOkkFEp5ca8InWCJ+a3dbqIYsvKEB9aKJD/YM4TR27A77d'
    b'/rD2VZFn67V5arR61EfvIT3GkgSoK6el3FxK9FMuClg3g3Q6BC+mCVrb0cBSBmFmwTSN/EmHra6qWcDwx5Fah+PRqhR7PPs45XSt'
    b'BIaYolkwZzx7ctEVwfFDjYpaBFyrBi2cbYTNxNKexdywM0RaHEYnv/0wHuEJ2/zZdkXqlN95wG2h57wj9zQerm2JTYzrI/G3nKCd'
    b'b7JHHNtFE6vmfNeaui0pmqFK2sEQXLaf4hf1Qi8bDK6Yis+iBXYqH08A7xI9c+mQNRuFUrfjCfMiHWPU/TaGwdbdd+CBYpp5BoUd'
    b'VLbTqXRNMsbLBGLMQi0xOOfHIkJ2L8CKI5CdcWniWrpA+xEkFymdaLHZwu0JB77vmrs94aqblDVl/tRBzrPbFik1hKwb1anBYtPQ'
    b'88xkCYHr4No0DT6Mky7VCZo8GBkmULDRM2N6CvRVcG9RR+gI2nYTFBtDMJU2OBOVG4GMwxt150tWPvCobepDrFml1Eib5Vc9VcYB'
    b'YU6UwxahytFsu6rOlXm17eBvQj98kcbSWmFFCMKDPB+tFyW/b8TRkF1DMOI49emnr0FZ2AZNVII5dym/qndIrxY8B9A2n2aTo2+W'
    b'cdt9o16Vgef79dWGg+2GylJSOUZQ3dXxaViNtLVE6GqLxxxEbzszWsuHW/6MXoEyPQsv+0dvCmsKhL1krHDoN5w7sgGOo9Qp9C3m'
    b'heb6kjTkzLRqqArKCmRJLsi0Jd/HYNH3LbKHbOIO/6qlFCV19+RQh8Z1HtQxIhleTp6bdA6NZaK+m9MWTCtzmt7Rf/ywWi2ELmON'
    b'NmCfjP1IPftL9SC0CIV1fDBEI6SbA0oTVNICjb3v6EkhCJmSqDY9lrdsM+Q05ttTUAHbXLEdNqtH7eZbF763S/utWV7VrAN7+OAb'
    b'Ikdn6wntp7P21A6Yv2NpA3ynzDV3vZ6R1ZVcOoTLn56rWw2R4kMZms+QjmJewbrUoTblNZe1qNkCMVjLm2ZUOOl0VvtAjeVX+DiS'
    b'3wW7e9y+VnOVlW8m5WwHB/Fd4brrqxzfNc3xc03QqBpsUKKxo3NVQtgya3w3gETZHo5yGiMQ8v24nx9xYr7bbJvgMRG6nNfeNLR+'
    b'BQ6wkOVV3Yex+fqYYYXn0V/epXs/znUX5DU1qLBb/JSB/Xd3JATrxesJOjaNNZzxRA5oqG1ngzBs5BYsmM63k6Zcx6ZVdtQ1RM36'
    b'TXaj5H6b904WHye+L/mGYjK0rEAHSCrN0+4OF03P832+J/Oblzm003++vaIC6ddVbH51UORpuojVrnht4DWLgsNruZllbeaKyWyS'
    b'vGRH3W8lKOrSEbOMEhXtUw19Rwo7djHSDhzn7nZyATSnY1akhVbPiXTqREaktxMJ5rJFBr4VuQJ5c6Pnr3G/d0KHAckR0cTolgCF'
    b'd4y78hge7GIets8RumfveH8FGlDqm/EmfGkgtzfTG8nvaS2LtlZaMKtO0FMJ/dFgEE+qst+kvcgN9RZUtXd3f4OiIfBGhTAktTPN'
    b'ZQKlTZ5pL+GSNB/u1rYQaJZjmv+MISSBLRM4Idp1zKs24lzhryU7TRAEeE2mW67QgTT/AEUFoMP5O0DcM9KnGzaFCUvQJHPc3Z7g'
    b'4L67RpOk2eo9uL1zsPOILtU+uKs1WYPGfzbBhwbgXOHGvi50WFDc+8wSTloRWGe+cZZ+CNOgVdveqv3cxdXbWeWZdupBefzvrx9h'
    b'hFzvxO5kWm6ECNc5h67PuMHwVJUiIIBdkmFza4Mebu/Cuz5iLwaQwOkoudMEGpqiJY076pg35YbWbtqM2osgrlottzHqIBe4rsHj'
    b'XbfGGzX4UfCSE0kj/9c0kqZ0MhR2NCMjBTL0xNsdeuQhhQQbqGnWlW5jxuNJtbVAMPGTsnA/frT3p8d4XxQ2yv6trw9u71LWnZu+'
    b'+9hLFreCYUmxgdqLKV/dM8OOkvVpQYMx7fDWiNZS1FjzKN8nIY9qKPkRAAwiWnnNlfMugbQd9cEUaTjeIzxg+03TqtSYcOPadtl4'
    b'WY0peI4RlBhODNRpgnkerbOv6rAVNVUBH3ORlBFHi++NT/liJav8Tu1uDEPow6JG4Ov1O+7tUv2OAB0c4mo+eA+z+imoTZdaqKJs'
    b'U7+G9wfoRum8fpvQry8iI0p4joBMYFJO15q0K945Opzg1j7BtnXHw8oe7XbUnRJEAVXIWjQEtwm/SH/wJ95jFW3UnV3SL3SfteWA'
    b'HKM05/FgStaNcdkBUa378IdvO2LtjgJUt0zH+WZ8CgCE+WgE8ty5bOTLZifCq1J4fKFByUpHS455plmYoLolVNC08RH4vl/U72o7'
    b'v0kRuterKBHtgrpSiGqvIVWMtQMJTGmZqevNOjwsbs8K89QY3ptJPi1ZGHNTIdW5qb7YaFvwQMgUysbEPLXTys70zE6FjWtz8l3G'
    b'kTI2udAPs8kpjdremWxfai4PKz89VBDA7zJPk2rKfgtNagg7igteGwOsQU+JlQWVeURLWipsqPZbWJ+gtBfB1G0EyCEBZ0DwMhpJ'
    b'oylpp7NifyNmi1LNy56umk/zaLjA1Z59YTC09oXnjEbDVeroOaLJ8FCmJZnAftMxFXeWdydd8SDTQRsad8s0GcShIw1Epihs6mfO'
    b'E8WY5GqagBCgXGH8vMiuqYmJOWTAtIt4KG+mipNAqAvt5dWOnY5/wxWJmWTreHgTZgKWuu6T4aWyc/kgSmOVFtC6ki/84yWQ89fH'
    b'0bVkPB2fKSIC9SrdnFwMfrhdHwNFm4JI0S+wsifTCra7CYiPk7IE8HpBKRBXP3umxuq2v8RcXZ/XLuWoO80SFMChAosaTCWBqQQw'
    b'tXKMSG2/e9fucYzz+RD0+Zwx5+lCRkReZjPzVCPPU9wcrB8ujKMC03BbCvmmi96Sb5z9wEdfLG6IVTrBepFPJ977BMTB7imwNVdG'
    b'/jU32kUMhq68jrr00W7XTnhKvijk5ClxEUVfCeUF6iwPDFST+RakGdD2Uehgtriq7Wg41gt0oxH5tQb7SuFEuWpkOMk2OtOLcZAP'
    b'DswLMmewhHh7HpmZZJM+rqBoJpfrtw6KKMPbWThod6Map2forTLu6Y6Ct0X0ZTxaYL6iN06Q0q9H1UYXfgId4F/YXVgTXTM10TWs'
    b'ia5hjQx6c2/4l7HiLvTvMhXDBsJ/XwhOxAv/ADsIqrilVgebSyp4Hk/4HHur1dhACHoB3p0hbA1JR94pSEj4NZc4jUKGJYwQf3jZ'
    b'Ul3BdOZfz/7m1ZsX5NCgAjtgV91B9wU/xh4Ok/uHIy+H63C32mElXysZio2+VEfXbmn46ASXaweQuLFJ3+kXM2SlTXmf0OLYozfk'
    b'5ctiQAKFrboeR6rZmTrgTIU43iZd0p1cZnU7Rde8Tg2jan6zzdxWDqmpS0f1xJiDemBllW8WdHy5CNAkAl5gSYoZ6+Hg/5qUudsG'
    b'BJLImVSHRMAEQBgl3datdDPHo9Cr4UyUlUGzGauAqayIOepEoupoFPY9A/n8kGo7z9oQnasN6L6B93rNtsF0p64pt1OYGAQWBlFB'
    b'xqMbr0P/hnDpagfVuK/kuBpIabIZqzCNf/LkAVAnTeBqnDl59pzwdLHo4snVVR8oHTPW8nDY72fQ9NEJfgiLqHuZyc7paeqpmzMg'
    b'59mq88mryZDSOdRppBhPXv1/DtM8FEA2JXT/NB5VprtdGdHX3Ke+pIXWK3mexlEWuuZuG72KY1LombFZ3NXChwriktPEXlGQkhJA'
    b'2/aeU4ENp2WdjlL8rqBveGP27/+monOUD/Xk49mD23uPPsCnG/BRtvc+wdX2jPgVEaryJ9yULUwMc9hY5j1QZ0/QCZX0WqgElR0/'
    b'+iGueki6oA8jCMlt/e0uo5wSmn/MUNhoQUZxOf1KmhP/MNN3lbU+o7CnbWInUYqAH4oTgTgRTtJQGVE3lOkFMk0AS4x5WAyLbTUR'
    b'am/wTs6iCjDSzo21NM6fqGq9RGDUJs+TPSrrr/qxXhdKu8ntNDY5Bh5GuDRKeIIhR2+06Zk9qwMpLyY6Uv46J4piqsW23lBO0Exf'
    b'AfbeGnCiHfq1j4Y3BhS62sealw+PPWUyfOS7IZHRCmYQfg4hOuJWxYReRlCZwhHwIkYR57X3FOyRaCPZJNpriPba4Y+PrTmXYUyi'
    b'iwhoIcpzbjTw47k9IpfNuIDumFlZStFKZDrmZSLby9agYWJSTKaDApTWa8RDU8+pK7oLc5oeY35BLcFcIflk7k3/jiqiOv3mRI+a'
    b'i8AU1SzglfiGxBJ+IJei8QSqS6/b8DsGJJy/uLv3+QNOe1X8uqJfcw5OXiRBAn/a84ajY2yNuriXoFJwJudzOsGBjtFkwUxCpcFw'
    b'U24klJ9MmsKVogkLieN08AV5hb4h2VQReMCJfoUHvrR0Vd1dSom5e69CBEgmkWaDpKo2zTtDP2RVCP+IdzPIuXXbGDsY2uKLSsH+'
    b'u3dm976hByYwjYcpTusQwhywP72e0q6NhOiozs7rGPR8xZz1Vq9enJjd3YEltbjUJksIMLOuIPUWYa7NKMwZivKSmL3MiN4Br3hu'
    b'c4HFkNgoanBQ7qF/0g+7x4gG583Ods1qboB7ODTuJvhcS+oaJCtAPGFONmpWn5LtgNXi0uixw2jR9u5XeN2aptl29bjt0aB/7Lax'
    b'bsxJVWnuT7D2vTTNFtWbVrQ29L1J38Y8tE4cjqcPtOJN0MS0QF3YwQY/P9OBGcPicYnuA0RpvGIx4QdY3ZcFj8JOChKNoB3lHCzG'
    b'CqokEgLXqvA6xnA38SEjQy5asI55AnExkB5eYUeuo9eUQAZ+W/xaVG54poa69+Dcg1Cx9RPmug4FpLklIhajZUXN6W0MW6FNTMqL'
    b'sS8aLVKT+nlaXF1CrDyM9KHKa0dj5kxBzNAyH9UdE0c12KD9NM9W8AH991DCIJAmmJKh56beCESRDfGoFMO/lmiWTiAUQtfFE/Do'
    b'bMiljUNymcykx7H77BCj6XtsNWg01EFv2UMo0ozSWQj44KE6VcYm9mTFfdNhzjbEDB+Nnjy7YbYP3FtCbFh1eAGAp4hoi47xZBaE'
    b'qFEmY3qm0CwIC1krYp2jXvMiiEc2NyHtQnNq2EgnLB2VJuVeLlXN+jbizgVPkRZqm5ZUeTarcny1ILy+BpvkymJrAP3iorU9z9HC'
    b'+4ihc0DPUmyFst9X9HEuurbsMzZU1OJOtbfyHqJLrv5fIPZ336MMHHp5m9I1fnMTH7Ca3fsz/am93KhQrz/jrBjjSrxVhp5D2+7C'
    b'HGBizS8ZYsjcvGYojs3N+0bmze0SA9ziXJ0fNlLy1a90XjTqiGt59ZHcJ4068qKeTagxL/8E5iclu6jHfQL1g8vk4HgFlH5QlTNW'
    b'R/uFTvoLUgUzD53483P4UGLTKzQbdCwiX2CZf60AcwYwJC9fYFHnvw1XDPzLJOYlHnsNlt2nDj1WQ3LHfciCXs4xfhsV6nxGc1Gu'
    b'ETxfPECRUxtC0aP2MIgzlil3IzFPd/H0W99/9e7dSE/oyOeDxLNv8ioqR88PWZwGKV4fq8rX1+k+YVg7qPTp4Ci7Z7XUmvIiD2NZ'
    b'L4GZEgNijy/ricneKCpF8igKmzSohRNtjjbLNMqn7n3ikBSaI6fq8q6TgVKbtxtg8w3ohjCaE0RTrSl8c/27P9P1baNuR0bcapd3'
    b'3aSX+ctiZ2v7mkj50bvNnSQfQNaR+44BradEQ5lAboRrybWBzJseSr3XQaONZdhNW+6OGU6vHUSpEpeN1rjTRD6RKsSTucUtj1qJ'
    b'0RohSBNcADHFDXBkO5XKItu8+GKwio/vAy3A5sEHcjnczY/djidRRsk/eQF1YC7zdfBgmlVgHGNrSh9DQwz8tcGVMoiyHIqLIM/i'
    b'7tGU8OJJgX45c/5DR83PEZk9+sxPTvKWaSa57/Vc9wbhsDRj/KwPKLWd8Z0zT9gYZWWerv7ZpXOr4o1C+8AiR4LUzMU7eb0JNuxg'
    b'RmOUpvnVeNjHN/Ok1WV/aWOw3zHGl3lhkQxBrGC2UYZXxxp/WKf4V/8V1h6mVrrrq8/KzRTpkJnQdUQytwOV6fpHajYd/Yi/Y4WJ'
    b'xDtDzad4DxME3dW8uFJOooETSFKS2shQffZn3wjhNAvj1Gt/vyq2wHJj3wPMsWCAV6SCMEZ/QXr+4Pd2qVBVLc1FhUZyJXoNm3no'
    b'eiFq9lPoid6PHtf9EQowEjqgdMrSvD663cb5/T9QSwMEFAAAAAgAAAAhXL22AHiZZAAA+GQAABQAAABhc3NldHMvc2VvdWx0ZWNo'
    b'LnBuZ0y4ZVRb0dYFirsEd4fixaW4u7u7Q5Hi7iGUYC3u7i7FoTjF3S1Qirv749437vfejzMyzkmyd/Zca8pKtJqKLDoKMQoUFBS6'
    b'vJyUBhQUNNLHBYeE8PFknrsi4uMF2l1DVgKqZpL08OMGzlZcWRwKqj4e9cUc/uMe2VVO3x0KCqP/Pxf0sEuZFRSUVay8lLiWj8lp'
    b'19dx7aXk/UczS92ooqFDB+8SdW0QvQrTALHuo/KZnZEOS4uFL0ulddtX3RivjtG8aU6miDCQUUPCHmVGPjg8VA6UqK5ZhkwBwG6C'
    b'qSeKxFq4gC5/FEtgzsOWbolOICQuT0BNVm6xmnpvyXkX+XIvcr+37j8VmON/3vg+O9vmndt177vmeNq8ZOJ/Wg6O7guLIvc7cJ6Z'
    b'RaQIuBAssJVmO35nmvGbsXndgj+8D5oJlVIQLNt1m8n/1m7fYldqN9aPKfqSElfpaVSz6y4gcvcbFnO9dCuGwu/g2ftBhJOT8x+M'
    b'6fNZ7gtNmjqYMSfoQv81SLlJGo4mFzcbJ5C2nepJy+M4UZb80Wg4T/SlX/TFCM34JepB1e8x+NE7Xa5QxDiznarGXf8m/yDpoM75'
    b'1JhsCQSgjEfpue/Y8oWgBkWAwWABsXiWTx2G4yDeOo0m7fd40OR3MwVCbkICBFUlDFg+nENGl6cNxur0Ud/Vhdyz/KT7lIMKpHxP'
    b'pQj8BoOpy6K4mPOO827B1zIiIqINMTbmoTbTm4I0u8I4WelUKYr+iNO0pPcsRwsVJISuTxKFeVGiNALF7aoHPnLD4QlB5zi9ndF3'
    b'Je4iU9OwpxFX8/3CvQ98mbVbCnKXPdHO32tAZanmY8x2Uk+BqabSMjLAOjE0z/i0hHyYfjhCBJvu9LSucbvoFQ2BRyn2o6gK2BLb'
    b'NHHhY6kxKVXGV8H7reD390nPm1yTZ0WBzwX3OYtq3cHD86hs62fP8noJk/oxVO+pWlO6N/7RNcEUkogLr0UHdMXVWME91TRe6DnQ'
    b'6IjQv183HOi482i1RnZf0NS9Xnpp4l/q4xQbgYkc52KFBJZC1AhmYAzJOZKWU9/BJDdcjkVRNonKZSoDZguw6lRHK/zPKSIWubPU'
    b'Cx8DWbQiwxsS5Yj8Ic+c2H0H/BABAntSaSRwIdM9MOcSGS6pcmokjWW6dWGEQjPc9lMo+R0TWiKh1Ht/QlpEBNIaTFh459ogLbNx'
    b'0GUr8TMAjIQBl3GAJ4yagdF3FoYEIZgyDaIovnc39lg1GNUs6DD+KjP0AGOTh6gVDpxxaTrmUbZX6pa3zllyOywyfMMi9pv0v83J'
    b'mcGCREPfaWBjPBkjoQUZZkr45CwKrjL4ZQkYGcsMHUjGekcTv6CQ2Z8sI9pweziiUMRMliXupobU9s3WIY67bA+71cpJlqYxDX5y'
    b'y763Dp1ht2aWuBYr41w3OBLg5JTBQD2YmJerR88qxUpdsFZvEy/dPLfXck6dsoPu6mdTXBYp8da2Mw+Kj0SwMUfloF1z/GqVWDky'
    b'kiZYRrVTKHYe/8u1MFY5Xy16wSd3+rzeqbP9vEPKx/67jemcOUP+/f2BZLzQxX57FABfnp8bGXWTT7Oh0m362yUYvBJOTK0JrI25'
    b'QG3V/sWcFDEgjSUCb+mida1Ff7Y4LpEFVA90UMnz16MNfW6NTVnXVCp+6iLYkuxJv12per9vs5MZusgbGiJGJE37PIvkiZZqSVzo'
    b'z/bvNZ7xa3GcolGVSOdF32kOsljsme84eiFXoUYiyi5Fj2fX3NbTYstOurTq43xW+H3+c+9+OONunS6tOJXCFrzh9GQbvhMRDgrP'
    b'506SlhhXFxX0C5ygTML3Waj0WooMbeOl36WUVS8Czl7frPXqpislfKR+0eS4V8dEhiRMCyZG5AWJHmrSwCN/fVHkjZ68jGMZGAMq'
    b'lyheYgeuS3NyPkURhuUP2Mwkz3Plc7TWi5e1KE1NfIc3XtIf1solTHGksISkqGqHwQ0w20EDPLl/HoFtX/7x9fw5Z/2MnzHMDh9x'
    b'ZITivsRTXfmUAgKUjIfR0ritfI6od2/ZHA7//CNRnYywZd5HbzEg2mREWM03y9+gqSJOHyktHqgQWPBq0W0byJTXNKjwjNCTfK7+'
    b'2vMv57IhTji2WpvctrJpPNOSKx95o6Fu+a9FIxVlncvvkc4lz/YgVoO0o7660YvwSAtId40lJKJ4q0pzZebYfzytVK3fKhsG7MeL'
    b'jMAhOUvo3EtLbcN6xCXQ/YF7xTmU0iHHmz8SGrTgEDkW07sbzxnbcaucx1AsCVBj9/2N7CneIbDH8YSk/Z/4UY4ytDlJ35ejf49t'
    b'iDX7c81QE1K3DZuRK59OpC7fFIgHpb2RYoxpaQqxnMWGq6mkYK+w+r6phiStljKwJt0lp5Hf8jXBEbNJopzJLwWHvQi0rMVmdPIb'
    b'1MvFyPSYlhIklKpuj7lRG+vedp3d5KMgLbRMngutoOg8ar0msN95ixi8Tb7cNWYv+Juot4SMElqCqEDAJt0bN4tOjd3eITGxlFVu'
    b'hIVmuVvRPOCIH1yJOBF94VFBeVKkxlOwfmwGP8B8Pw/6WcTyDg74619o9t+cVjkKNd95txKb8pjjz9fl+UhIC5EyTTq4MS0ef33z'
    b'97Os7aZ5pgdSLpWKXbLBk0LPENoErn+M80h2tFVlLwzICDxpqq/P34lHDPtdm0LbtIJ94L5VF31pzf8RR0aZtmW/LP6doyGIK6tV'
    b'x4JptK7T757yvvL5Ke64YPPY760vhA8Uomai4+GsFmhnxr6n8MyWpTCu74cfN3jypy7fkQpXN2by2qk7vkkomyhe2XM5nXMIzaGo'
    b'VZqiULxoyF4mUnyTmctqQ+1VsY1cEpGMiDiCfRrLRfEM1UUazZEi8WyonZ51f9GF+JbxLPUaiRPIqP4IlUe+MNZMKYQVs80ajoRk'
    b'IXhRFbRJedQ7CWmi3f7xdfvGiau4pk1qKiJ4TPtMuWesm5W/v+ugiugnGuEfsOsEhSgHvYfGfo7bYr74kri7PrPF001DbbzB2nZA'
    b'0fuNEwSvbDeywSvvXVD+vs1CoMG0DKMEnkhlsAMQ3gnRDBWHixhlT+JnYZLNs8gnzpg1Xxgc1a4JZkLGKj7NQBUM6RY9FsFIWZWa'
    b'dQCYCDYc38FJUry5qRNCsDXbe3dxB+YNprrqjk8chWocGxw4SGulbgrQ8T14dEpEag2R6nA704qnv+jEAC+202/889S+Mk1xW2Lz'
    b'D9jaXcCcyoo9kN8fP3w/WmDG7BgrLKDXyoEozfH00QnDtfRMmbyerZXM8hWVu021v32B09E0FAdhbMj84IiZRiwe/gS3ps0lxtGt'
    b'K2ltcI5lW42mZbbQKD7An2w/krNR4XnqUmaEDcg9CG5873cvyOzeb7RuNny/PBmo+9PGzJ6regs3/Pvvlx9uN/jg0zl4PzwA47tu'
    b'z9PCgBnBbS5Io9J365S0k9ThTAB86DhYFeZ/lmNjp+WVR0SfLBtiKSWzBjEZXR1IubofIdQsUw8KByL/bMsvqX+nK65V2n0yyX9K'
    b'e2yVMbbZztnI0UbojQyWbOcrYUEOuaJLk3tP35Dbvemjh+a/eZUflbhkEYYp0SSDqyx+kyIJaIfuQgXV/cR1pKnjo9UgBuPLaKeZ'
    b'yiJ3bKHRV5kPNHe/nrqUEmXQPL1b2x6iXFWgLW3REtshKOxhzdu+nuwxzmi2Lw1nsVqub2P657+YT4C4s0Kzv2sNP/3YbqsYmr2W'
    b'oExmborQikfqBWTA90HbzJwTYQgprF3e1gYLX7Ezb/+tUfuSUrYbcUu1dPvcxtEFbr9t7dGFhk7ChAaJ30ljCXMMdesVoO+633DJ'
    b'0rIuyIPRbHwAn/+oKcoJNIFynCSZGn/Rdk7lpd+sEUGhauZQ2WPZ/4o5b/ZLaOeyIToqBpGEUF1Z8iVwS7qhf9rubLyL1DK5nQEd'
    b'IuP8PHUZNss2s4kt1/FbblKRsC97RUza/EaqohpjpvbIfvWljTUp3k20P3qO/RPa32eZ1+DNFYMCCmjom81zTZMdexGkn4d8jdyE'
    b'dpd2Vj74YZn7t1yF3bnaIl5vFgoewOoCEi1g/pr0kbLnsSg49he32nDeFVK1YhCmdOnu84QbpyzZk9z9kWVyFK49vpmZp5onCz7H'
    b'tauQfqMn63rNnBISeC5xZlXcun5n92dovWv8kZtr+h2MLDoF5vhzMmY4MTi4VrX5w1fk+22oUkh8+M0OvXUlzXpgJHy9/UEh7GYp'
    b'B6yjKqJrkhRPXb2ddljmeVId7JqS0lkq6snwbhFVa6cucSF77Rzjl12Fh110kAeS51C/YOPab6X5AnpX8cLFdpY1/pO7VlYeISIY'
    b'qInEQ98TRP7VABFmaAjPK53T2Bdtp33srQ6zZjGfMwD94cuSEsO3+auLcEd4rLddJxHmnhGhs2pFhWQwn3Q3l/0lfZEhOm18H9xj'
    b'oBA3Dkts7cHeLaTbrv8zjq4EDtEr3bdYRKCK9sISofwr+1vNxD7S1lbwwI/fGi/z8eHLCgmt0Kfy4b5waXMqVw8rJNycn9lw34hG'
    b'e0C8eZZSWHMc6F8A7YGe2ESSESL4QzVNo/WEFEeWt06dzJJ7RDhRknixMYUkFDkpEPsyobIJviwVS9vQBbf7rLLzeuxG3TKnVqvj'
    b'VqVUP91bSkDfHAdHFhE9UE2gZ0zaUfYDzQj0sEPFAhcIqluk/21H6I+QEPPLXwEyS2Y0VOAxtGzCey6w5fLMpTDTlPEh+QaGhJ77'
    b'JAwJxH1GcWWKYSuVKuj6s+fAz7visirqpFxPMkhkOc1UYtxxJUommEqCIkdOdsBSzsTnz+ZvsBgdTyueVg5QeResdusMlY8QM1tn'
    b'XdswNJ8Z1GjFz4MRV544W6jVjWmM+C+EYzmSJDSk/gpf2B4bCV9qHXEzjl0no0BIOdxbu7lAFbqXOCXs8lbkDEe4YMtO7Dza7CVN'
    b'gsWeoFM0bKXuxPgc8ux9kJ6ucUZ8aei7mALHf2oO7IG5z/PzdhN9WTrne1ECxBkqfaWe1qHSKlAjYGD7Grn3d16dF3hOung/UgYl'
    b'QklBInODKG8p7leR84odMmoOkWV9RbJh4aBlYqgn1Ekmhor90kmh/QnNsqAVcwb9THk4B2wx2gNvI48G64Y5T2+BD0UyyLSF6vDZ'
    b'8rFPMNFDV5v5CRcQpdAPizREf3SDssGWgWXp28TWhArEo0Lzxb8/sK3kLN8KHn/5UO4HLUMGzG5adaDjUXfKGtvfqlrMOV0UuKKA'
    b'8U6nUvLgmHn89MjDSlYbNChVQTIvNuOUVcOn5FUHq5t1dvM29etg/W8nMy7z/yy7P+O6EQdg2FZ5UCCBcvozZuQUYULJ8ceeHStQ'
    b'Hd/QmL8sfaK43/X3myh1kK79YBV7O5As9KVgegBAWLMrcMuBWrildEvN4jNkAZ365uLpmX0pMTDnE+9njF9yPrRMyHWvOXTvniRF'
    b'NiOjSQzTUwhpgZ67r9fB7RdTn7XhMPk3ot0Iz0PqF+PKPstRvlRWAVsNo/V4wezaxd1w6zDPBc5UkIWP3fjlGRHGqI1hI12sMq4A'
    b'SMsp0WJ9WOwLEdBBMSkIaKUtfbZZ1hQEACoEwxaf2gQRqhd80YKpWj0jZizwSuMYHbSRUE+gJ8P5mN4YGTc/reoXw2tYiOw4Dd27'
    b'rlDHSQsyTLm353KTduYLkC8803SaOXlICa/XNt7DJe+v9PuwKMT5UhwRr5Q7LE9HSfIoc+Edwl5zINzFe8OKW1LyDoDJy4QQFh9x'
    b'm+CZFj+XqedHwlm2Qns1d2KiGFviwURDQOfFd2Vy+AD7+0uaDT+pbFumxOdoSArIfIu462ep9BZEOFpPWD5wqdW78jYaQG2s7Q6k'
    b'HNX1SboynHczRpEw9ZVIMMyLIKiKs44No1LdqlkVKhwlOJ0nG7KOSG+0mkfv8Riq30tVOdcyRPJaaC5qW9oXRTfYx4juK/mtnqRj'
    b'ITHHzFRsw+TyYN7qRukKPBIrPOaIk919lGsqTV7URBQq7mCAGfO6JMWlMSNB/hpyHwJ18fybDZJ0lg7FD0Ha68SK1/ToDdsDVR4h'
    b'HW0Tv2GgHRMvNjaFXQ2y91nbiS5np8XKrTIQD/7u6jrKj424mOXwtLFjsJ6wS0AyI0IOYO9ajjm0pv+n+TQ97MVtQ/yz9J+XYLoH'
    b'OL1oUPgweJm0lf41fqPji2w3AzvtdMwR8RZRitkBQTt9CRORTl5iPcoVDpw05++nV8plQgOznl7TUBVKuKjKQ6Q96xLKwPB+FWfU'
    b'vVB7/XWZIDiYVfpJF3P/gs+B3d7ZgWZlKlnHca1czEBuv+6cEk0uAUrkqJsfG5Qqs1DZ1mXTzcTg+IJpPY+BBYGw6iNCfBcsrDL1'
    b'bFQ+C7LDFWb9fnq8ILZl7YsHKz0spe+/Qn5fCCoBVyaeTP9MV3XWai6ep2/6Kl59+wqMkrd3M7BDTXJfKRKmHHHI9lQLbMIx+je2'
    b'1JYSKYVuR0PKrjZpkAXlZ2fKRUQRX/xKcpOYuyDMWTvFTRD0ZL+ezgDWGuXjpi9xC9/cz7ZQsJDcXh9qYkUYVZ1hYse+7qngLers'
    b'DSgAcAbdE8Klpn6VETu07rdHwplZaQjZzsnqYm0N3hs80/xylHaGCsuL4THYLDX+16p2LGhGhp80B1XbgAKb4MPIo/v6Tp8HyjxR'
    b'zbefi+iLICUrGPOj3WQtn4gCVLtyS2/I9UtD3fXG6PZP815aPbiSkONlukO3HtW7Y68pf6vOpazn9NkU7YZqrCbSPqyJ+6b9U1Fx'
    b'i0CqqhpsZ5n0TmKNkMo+e7hGeKrjh+FBjaJxpyJF+zdx/xBEOVSl5N1AZgrHH/pQLYODmjeaEXXes59d94/kJs6soLvAsreKqUMS'
    b'V4Tgjdwni7NqxSIf2vxABfjnb+iY9/FRS0HAOsWkqnrPKK7ipafR6ulze0BjgllrIk90BQAHG0wXe/rTdbtw/PCbgTEFiSQLzb9u'
    b'KQhgFwiieO+dt6Q7EHW/kV5XfD2v6LNBQ+iytJG2eAWvqQRQ4Gxt42HioPQXxSXv+DFRoE2yIG2JtK1zdQwKYKLVGLZPXLh+bcbr'
    b'dJoLdLMa0VxzWh+QYGMMS02JDC/2kO3H2lXes2zHDKfWsRfRU3WeNIYwKi2Q3C8WKbM4VucEeedPRtLgWDrtT7jBAtGa+AIrkb7T'
    b'oEC2z/HIfwrcyxw+a6MQMYSGY2Ig6AhESf0pSSTsmq1Kbh4LdN4/3NRb1rW/szGRYEOVnJxpcJ1OhJcjQ/8xKjk16SN6Z1Ik661f'
    b'dEVsTeRTo0+BAQlvVK1a9Xjlv66Ly6Pprxz+bq86A/9KPnpmRFSd721sIojzseOsyQN5Yk1TjUG2sNGU3kgUu2v2IaGE3MCJNl28'
    b'yZ7l7aF4S/E8hLLq3y1YV3EZmV5+/qYh7dtRGTyDKZqsguVknkahHTtDSr5j/XpL4UV9EdtQc7fovOJQYrJo0RXnsCjzXAPR3LSg'
    b'LZBmx++pg67fykepvcuDRwlmz3CfNxog5p4nabHoUF0GMineMhb+MqZm8kIb9/iGEtu2oXXaGWkyWTKLuO0j/6OrkC/zSkoMW9FT'
    b'hDjHh4Vjk1Zhkl1NUsouj3vox3g018QCL3WT9gJOMQ+s7I3olAwY+qaa2qYsTm2FPX2VsCPKc8vExQ9L54GjFb3M/WECt6LmMpiJ'
    b'dRC2LbJQ+xrXkb5s0/WSDRWZDEtMfw7OD2sZVUL6WvFfv+etvm63HvdejpnqY+GBKDOcpp6P1lgBlR7zcn9UnffffBUKrX0a6sQj'
    b'vZoG2MHG8TSyA0OOqn47QqXqc1k7MYFIEbSfELNBNGJrO010g+o3gtvvBej3TLRlH5IJw2o/bYyeg4MJF2oi5bTpAHHVtE9meR0l'
    b'EYajUEE3G+JOnKS4kh1EFwi4uc2MJ8Jgdqa1Z5U1FIwkGREjmbMaJxcyEgbbHLoYEX56pRDYiiGubeioKm+gdwgf+hNcTHC2JiJB'
    b'4neolpSLwdZ2UOqn83zzEm7KgjYaYwb67dal6h15dbYdbohkBnYKmdVznvjCO942BSbPkMTGUDj3ncsCzwC7feGwOcNnSBqH5czT'
    b'cJvXSctwtLYU5/dzspvpzNMWE5G0ZLE1Y1wr4xfKBc7kDCKCdgdXPIk1fesccTF8n4ztoVcHxDHjoBkHPeSYFs5MSKOTejqZzjtN'
    b'rCAHBe/1n7YojhJq+tGQM68+hfaBw74LPViVvlJyDuEEqJ7PRiozOWkH+Lc0Kii2YXG/pXtRolZLec6k1xuRZup+H88+IR64MuMP'
    b'J/E2knxPd6YzQe4rrExQ6wgY8yxR+Un3cu1gA1s7sByQkhqSMK04sJRP/w7VJUdq0cf/l2B0VAiIqbaaxaczediafUw30dsXmhyu'
    b'yyq13Hb06zCD6xPy0y/Ito2/ZnHxugOJkiMXrAbLhM5ab5pP1t2PkVPGx1bShXoqqZxZvSFy8OSt/f6Eb0b+Nb9bZEnlrrK3HddR'
    b'jt4BLNbPhCgVDQLklUbNn1Fomax2YT7pCaKECHSkpRaWBqZcJSobUNR93+R/O+Xcy+T/GYAJtC3pvz/scPEwMGSg0IzfZ1UjDsM4'
    b'Fs1gq1lrogkgT7sa6rWvXDXuV0qfRUIE9MO3zFx7OLh0P9osxYHak96LxuhEyq20yBwPimcco8SHlVY4n1y1lykH1WBL6Wh52H7G'
    b'D1057qAM6HEbK76bXgkbyUgIdgn9W9OyNhGyZKnPGwXofIWS5O1ms+cfTfLv9yib1etWsaoanmHJMhJ7tEzb5oUPlAvKrYFbCNUk'
    b'6P+hNVUdbbJcjCj1tEP0px+4Ohhzcxia1/5gFsFlye/WUxM6QQXkCGozwpT4CgYtCDSIITIG/xDqZgMyNg/BjhCKtu5G3+16qf/J'
    b'O4WIs6ApFr079U6fbzIQso5x0RDeHhtLsFP/PhMbsCfn/BJOSrzYquCZGoUnzx9Rsu2IQ/2Gh6XYPIfQY0dOyHeZr7cV08tteZXH'
    b'G/IJ63SEbLRNRaKvL3ShSzo+Fy6izIWmcNTioihngC+KvubragHaz5JL3B91XmMsMLK3KaWcZEJ/87kCWILZgcRs1/W3zz/Ciy3G'
    b'A0x8OQJMPA28tNL31UjE5EjFxPTkAPuWMgwBLR1pdMzNjd+mplSOApXLO87+MZwZ03jHo9+wV31E3vQSUB/+9lxzL9s3Noo/bFzg'
    b'XJunui8HIx44v5DBSQTawCYABrVEgXE+1UP/zs9EW95/X+YxXGfipLWdJdE0YyZjrwsC5fkP+DzErNPOOrcnEcJttsbatHUbT+MI'
    b'sYXPOzh/TPcXAS7lpVchms3insAo2lvD2WGtEiRJVfauOB97ziqQGbf9qiKbgD1GamaEpIyM2CnVi5cdhQeTA5cTtdS6EnAy35yB'
    b'9TS0tz0WVF7uFVnKLgkObbFWI6vn1B4GGZXQKE4N+3choP2BTfcp0/RrNSiUKFcR2QyibTU10ndvPWqaJk0CTkA0BCfEZWF66nJE'
    b'o2im7EJWETJcqzqLqg/vZ5pmsMDHk/F4f9ChvZN1FF8wVY9Lt1vsdpqJHvfhgnwJvTRqx5NsTtXdtWz5+3yWbLijhsdvUlmR+ijL'
    b'ueebYv78o7TwLgaaR0ZKDrFAGqeGFAGV1VJiNKvfBZP0PJELK04BdA5lwu1Htuq6TvZ2ORafnIXCxw/+/Wz5S09afNlzqtncDw4S'
    b'6mIJEpTglGC805++LOQmn39HmBDv0Z/m+dEHeYX3rvEN7iV73jKtc52inUHUbAmeiufXURPs9RRosvAWGzRhbISucYGobVL6dAKJ'
    b'2811SgZr5vCxH2qWuumMiJ70BpPKTahhQru4dL73UdpHU6zdMFYv1Fn8vUgHCpyrsr5MiWZmPAXMykmw/eokoW/dYIcl4MK1mc8p'
    b'cMVEweTBSK+dVfrDlEseeGCDXIwnKH5MqJkp4GWUWBI1iJcixtasHFhR0yT8hqdogORtKLEcJa4h6xeWyCMHDGk9jcOM+54fp7zB'
    b'gXXzNn+a+240dX0N7w1eeNA/LVpO4kOOqoNGE8HrFjv96Un+oDaul7yO0v758vOoeOJn9SjVeF6PRvOmGQ74XSl4R8FFran48D/O'
    b'le9ytouq8xbLM4F1RZ2gBFaLwCGesxj/pDpC+8x+WlTQPcG6CPkdOTJUM04JS3qFkgGs5JKngGAdOvyErifZdZVBxKeL8ji1zWVt'
    b'pWFuwVb3v69eLMhjMriLch7zKLTo6fqgkEaBEipk94mxIz3gBi2tBa81aQTsCIzFGYQ3EDl27msGr1Z5aS0I3o66SdGx2V8+U2SB'
    b'vJ0tBUdqXHmLoPFbIRmGOl/bBjjNQsgjMNGPscrIkBkl1VaUZSCK32hYkiZZe0nfkZHGMcFJBh/gjinA2JxqRTiQatOmuoDQhGS8'
    b'GwEvZS0rsaeY+U77NdCDz7bhk5jcZ2dci+AYhcw6GGEWQZpBFW15DcPlvNVbXOl2PAYXeePNoMCiRPiBA7FTm1v2CMmwI1t0te/v'
    b'YoA1ps7wQh2pw0UOGx2psQDnIgC5dTFJceqZoyBHsiVC2N7qvLaJmaf8vl6gfkygBWkC/EAnjNAN+VeyryGT44dk+Z1VjEwkLOkc'
    b'pKzkM/3bGsQVcemP05QIOMnxPHjzun4XUqWeXcsiEyv0+PpiYMwTwmUerZAH2EwEySMi32TgnGmGeUeB11ueqieciEy0qRSpLP1y'
    b'9dIkBQRhYnzhjsQunLvmCpYGHRnpmiqMHhmVgj4o/jsL5RDMzcvAVzNdlh2dXyetddYgNj39l/yr6SDDp1AGMkhiQQFZ2ewMEwV5'
    b'jhISXDAI5MOj1VM4Oh0rpYbK4ZjhfMhfvYLMZPigRgk3jSsne0RN59mNhLPvCOF8zbGjDrezguZ4EqMsex3kLl47QROMXOXut+F9'
    b'jCXfJIbRPOM6cVDoUMRF7fewKjNZMHsECk4WSY93Bcc7h2kn1ets8PFZWiba5PEis57iMHXEEVj+E10kfVPuC73En4mwTCmiZUBC'
    b'BUJ/KzjB+QAEcf6O0GL4DixQIC91Xv0+Pg2BIhRPUjzFC87lOW2OvZBSIfvMwdD+y3GPKuVTBqx1Hqp7dyQFuIYE2UVedFwl1wE5'
    b'WzYP4JXV+XxjQXFbHjKrE5PWbFaxb0/PJ8GUKjrihlpMiSk/ebSOQjbsT1T10QEPYl8/39nns1ZgBuieEuxXNDqnWsem+qSaB08n'
    b'pjcjkMtNt2Un1U+X/52sDnAM7AJ8bo9q8x/WqR79FVUjg5dtunnT52os3Yev7qdFEKeMrsnzFH8JvDAddFAzpsDkvhMWs5DNriHB'
    b'i4k0tKRQo0EFXYaukmYe5BFNIyCzARQbqB4kTxOryb7fobIdiHrBckcQ3cEUq5t+uwhvMUD5wVlVn8XsmcV6nIN3AMy9jNWaJQ+5'
    b'Yl8aUx5WDB+f79SzOM83YAU+3kr0UPWZyT/RdRScOd7V0PaA1P4OZqAm7/PfraVYQ3OYqGUyh7WLvSmvmWSDY3dIXiIt+D6vdmff'
    b'IxVw9zuX3nx7GFCoZ0iu1Tvatsw2yV3YxrO27kHkpT1kgoRcYfehBiPgp+GGSbxTabGbMEjAHRI3Ev3lmmvZMDE+rEq2ncuaptQq'
    b'afi5WEb9cby+++77LraKUzIeUzGpQIV+ZAFOgY4+8kQB2cvJ71dBRArDizJVyMC13oOkfE2vlF8XHsePGq/a2TVHsEeCfKbtyC/D'
    b'/mGjLNrCcCu/g8ME+uKpu9CGTBJMecMscyebNypEoathGU97LGM/uh7Twb+Kshvi5U8M1M60EgRaVGzuEwJPptuoabvfSmN9JUg+'
    b'70XypVVXNtGFn0FYU1FlJclslzo0CJQQ0qfJpcLh/g5Mpw85dyINOTsRhknfpU264GIh2Wwnu+8CP5bHcag1XPDCCZ7+hYXworrK'
    b'mdNnnaO/PXI+UMvC7RBXUdnrpQ4/Gj/xGV9ZI/7goOorEl2vWtVyUwJ/WO9s6XOYCQzxn71ZWCpWgqn7LsaGEELVstOdVo+cXye8'
    b'sXnbI3W+sWVp1nO+4KtnKfN5lks83yWLePfFnLwGwemzwNcVw8PyGKza/Jfp5jI2jZi6o09j51HuIlGCMB/CGkAFBOPl2ait8mSb'
    b'cBgOg2EloYt5MOnN/hkXdHvtKqj5ZjVauDsuPeeoomO2AxynOXC/iSMll+Hv0y70857SO821FqcSmCRdE31Qju3gcSHuZ++Pu86+'
    b'0tm6DGs4KkLsmTfp6tdgvwh6bAx6SOEW2pqt05Mms8e1kiA1+s87tUrB0iPDftjH4sXu4KFWqo+qAx8i89059XJUDeqDzpVqVkS8'
    b'9Zt0tCrDc4+Y7+6aEvSONftDPwOuG7oJVVSaa0ITkqw1M+NPhb0G/lz/RwdF5+Na8vA6lGVL6cn74obfWD2a+KEW8WOa0YAcFYJo'
    b'ueuwxN+DMIfH9JJxpunQolP8ngMreB+I7ZcqNVVyWj4AeTHviXDHBwyCc5sv8xHZZj15S8w7QHRo/Rw6FVcLi6StgEo+xy1TTUwJ'
    b'u1ZHfunyt/D/93ucIdDkm/UJ/Jvn41KiAFWIB56I4tlyy7NWoBwHhUJ/TGMZm4gxSZlmmHnxfkRUgVcsTkNIGhrtm7hYKx899d3J'
    b'diSB89Jt3FN7P8RYXmznIlWYvuVBawjwISx/xchMlQRLeKTDnzBuYYxrO2WKvoGjR9UiXfTYB/hl5lv2rWQ8P5RVPyR+fmXSbx37'
    b'8rPkvWKxuUygCJZOfFyqNu6M1IAh4cdHEtUJBhqxXlcz4M62bllgU81+j7jxoLMhvf7TJJL8sEQiTyoiBZzo0uN0cXXph7hSBUSD'
    b'tOQZkoaQkTLUWfKLLoYORo/YLQ34lvKC/mLIoL22yJ0b/hC8vpjVfCRuP7yJl22wzfYKmrbEcqVemz2V+jupg4zhf7alH+iBjGmt'
    b'2YntpuhqIScXX2hPPWpNiV2n3TGRBEhuPoaxUHKOIm0SmUlWpN8NOHR4N0cyxYy042MQPOuHVX/z9nWIWnCESxOueDeWtLUezwkJ'
    b'sc8s1+4WALU3hhyg7xDtKALsvwO84KzOHFEVwobKWI45fpDt6G2R8Qp3M4HoymuqZj+LWrtKMrUI+iZQ2T1Uc1Of3FTHjhOM/wrZ'
    b'FujHxVDDB3T1On5RaXiBIg/7ePtX/IG+XNn4P43SqbCxN6EUOvuLl+8b7cb6U4rS2sNzTKk7OxAzPKq9VnHFhhPVGehGVkoRvboL'
    b'A/ZzQKTUx1rQp2tk3Ob4YQOC9W5JQffjP5musx450tGfUB+KwiA5hwpPqy6ae4sp5DUAQM1PngucNmsTY8JfIXJhoU+iae272x9h'
    b'853inK11t+cTVWKZ9kpQ9FNDSBmCICM5Xi8b/Lsrt2l9QXupXjX253oLAynfsh5rHCa9uFcxqJWg+XRtMrgBaedFfS4DszQYao5g'
    b'NGZa3DiljcdnI80lQx32+usmpi02PE9b6Bm8qiVA7sA/rQvl6B8hy6VOwsigJlelj/XuF4px1XobXvNrlzGx4eD+gtG9PVngIobV'
    b'/K/BMrbjwJCHxz5B0fftX4Io/tO2mrms02q77zmLTM5jMBZx+So36NdmLE2cl5lN2pOLOFoY4bZHL8jSS5lkEvDLEZ94T+vU6883'
    b'fLm5zStuiG8fxKmq6vtj4/mgCUtCQh7L7/dR8SeRTu/f5ufPA9ibL3pe0GQmYSxUqETMa8F6TBjvtBrEzBLPsT4TGN7yP2W3b3jN'
    b'82CkWQTJDm8Rv5UlIPS+HPvNYCCD9/x+n8TqQ3uiIBE2Ks2N91yI0qAFtCEEsHs+32+a1l3I+JZBN1d0EBTEsVD6wb5Qb+qzft3J'
    b'i0P0MFqpdYX6JWkU2lMNdYNvqAPPG8OAZDyPvrmrSdQIMkdGOgp/5FB40mCFxpHd1NAv037Vjr7SFxtnPQlyRXmTIRG/YGjLYJX8'
    b'caiiWPHXRNi/48qK24wQhhqdddPU1ZbDaeBsOxddrXvLL/go7j0JSBxtsGCazJALLzVVFqj75fJWpQkxHntZujNDp3bciZNY0DXz'
    b'6inmi8QGDAwEqpGruLw9ZsJCMHQF3ebLaIZU5VOlBj6gEPrS0zf5TnscSmSBCFM1Kgcz+CvB2ZhGBgf/ET5gLqOfLJgV4dR+ZIRl'
    b'eMrFkBC8UXFmwoAKmgl5eGKcGf53eWR+MKKHjQFLwsD1JJsNY5HBSLDJpGp/B2Mj+AN/puKtIgl+wE4sYAKh5+QdOdcyquxOOMk3'
    b'mzVzvNlEvfdknFu2TFEsqSlqoqbdln2tt0qW7P4H/MA6bGa4jyC+88pi61qpgCTRVn+DvDjWpIb3o9YQi6UaNDQXfp/4LWlOxtNX'
    b'3Q2CEuN6klIRQ+MWnI+kwalHubkZ78reQzE8Nru/GibBz1H8OAOrMpUGO09FyTBGXYVZgi8iZGx/TBSjwjD1jf0ZOpyeauaoPfs/'
    b'pwp98MfpdBZY4skK54Q0S48DaSmv3gjcQeLwUuycQ4NrQZXL+k+NU365nIVKTPfvKsqs82rW7zdOI19Za9eiPxyWzA5Uj23S0pUI'
    b'n475pOXIgPN5EWt5NlLnWWuINI8CGhr2E8p7JDzqfWv7KiVCT9RKAmH7g0H1WTFeIt9/QIUbmLtoi4N4VVvuBwrSAdKeWs0h0x3x'
    b'XjLVYs2qH4y0wHuK5ZonC359m9c6CZ6O/zeNPA5kZ4ZpdO/SuZ+JKzlnRQW1IRCH+wh5jc8lAjzGAit4kso7EXaBKEL/NGli2kne'
    b'yqChQz9BaWoXq70TrL/dV5W68tx2lWoIj39vag/i23kL6t6O692hmqRAqw6MGUa29hZPgpPadylQcgRg4APgkg/a0bQc/lyPDh/V'
    b'tWWePrzqBj/HvK9daZu+rF7xEQSeLojm4u74vn3bc+RQOog9WxYt28jH0Qgc/05J22py/Hwg5V2z0vlKLxpwv+G9lUb5NPPr65pD'
    b'bMuoR5GPYzZfU40tH4vkLSt2fbI0EtLl1edcB3RrJkOeKa9GBybMSXwpYPvKpPZPD+MHa7jooK39vwaXW0GvW6IEXK+n86JvS7lb'
    b'b1Nvp1LT86KvfOKmelcOvQc/Iyhc1u5S39/eV28eBc+dOLq47prs50qm6GgrHnG0InyOP89EugRdZ5bPbU6piQ0Xh0u1qqgJy2IB'
    b'7iL5//5dVANu0FGAahJtPApr+R/G5GfADz/KWBR6xMmnvhvRVY8GOLIxwA1wSyrDbVx2BGM3HTgGP9EHjUfDgG8Igi8J2OcHEnJL'
    b'3dnWEQf40F6Rhb1317bevFAM/LU99AYyvj9DGC+XdQ8iFohEnWMLj5HEfO/0+OGmvA3S2sTwKFjkcewTsrU19/Sn0I/5LQVwq0Pz'
    b'v8NjKCr6/lZ9qHVnzq7Gp4UWn+o4cByjDws6vn/jtvugz5pLj3D4n6H0F6FmVBActx+32+WMF9llmBLCkCP1esmXoafvtcGvx8l3'
    b'XWpvrNRHIavnv4p/gmUtCFxQQTUVP66cHhZbugeB3ecCjL+lPc6yIoehZzZYaJY42twUrxYInD9/5K1wQkZUEDQlOR3SHIeA0TWu'
    b'oDUVLYgiBvGGQ31JXw6Z+G5Zzmv4umAxcdMDhr4cJGl/dEQ7COgn7oN3TuN+tRlvwunNt5TsFNyzNYhMtmwGdk59ZChKmVGYAkyQ'
    b'C9LwRftBgaAZkHiNlZ1/Ccc0f4KGlIXyc2XOopeEyzSWSZIa3u1ARh8RKiw4GRyt4sah2AzUS3mackI8jGpAmEn/YKIocUkIe3AN'
    b'TqBd72+F466dOdnsYrayOGs6aDdWzxsuSnmJrHbFSf7wtjXxve5wmbzvosOzDo7MKjrEa9wo0MWn1k5FL80Cfz7yURCAxhpaHWtH'
    b'vqA/N9y7qp4CG9Pzzq8KaeE26+jJ//o19tftEa1mCtaIxnAOWvS4VxmaSVqtONNzq2pyrwQ7Nyj760KayH8GPXFwEryUNCh3OR+j'
    b'G61DInu1hTvBVsv2KkdGTOhUM7YuSYFI1DZjoFSG/CORUgzI6YtpRTxgxQ9PhkE+Ut5+QHpACQ0tJbnmBpa4iiyQle1Ji4ZwTM4v'
    b'iW/PLvuSTy/kU8gvSou0mcRWrCE+jcQz9Y3msz/p/9sXsw7dArkxVAWFAb2adI3CnPhCVoAxyBI7BDlKeXSW487uZ8iD1rvpZbkM'
    b'JWUS5GeROEgABWTPiKeZdjI/gYs6S4/1Xl/T8KjyJdvXoLPXAd0y9f87kWmauRRUluyc9zcx+3E7OPcY7NzijeO0u5NWcbzslqu6'
    b'Mb5HF208gNyPOJE9fMCwkGHvOvMuDXkYzVxOkbv5bJxhRTGVUnWlVONH2UCJH3kFidvlEg1mW+L6CrGYFb9WBEFf05Y2ZCJMWo/v'
    b'tiNZuC7kysxfKfNRZ5FSZPE9rsOXHtpcvA78PkfyTerJYcrmJHuThXs2IYy+3JTvtaqyHP7/8ITrtMP8i6OExN9GM+AIuSlrMBZ4'
    b'eoMbmGCCkfB9o0AFIcSKHTKn/VD3WyG55iVnRwU5fPjXwwwAHq5zRSPcDn6v3xylJArSceHmAkP99UBfP7zOyn/zD3Rx7dORbo+C'
    b'sH827locDWVSCrwU/OhHR9vpxTQPWLI8ilh39KG9FyAMOA1JZmbds0yCReawR7mEoKH71yorxcPVBICYvESscMM3arv5c+s++ICN'
    b'D35dFn5kBsqc6FeHEwa8zuJdjQjEfozXbl2hGNX+N43umkwT9aiyFiqE+eToUroFhxmVveoGb4Q4DRblDSqDnSaDhP+WiFsDJswH'
    b'g/2Bssltd2gq2h0iW0W2wxU2bsLqq8XJDOL4Ia0zTjzEpELmInQzAhtcQ20MC8/I5manz7VgLHaAgCKK9FrzC08XtUyIWZJDIePo'
    b'+sUh8j+zr8Wo+hxlEN2q9eoG4inWq8far69jLyDJ0Adk4Cblm1UrhiUNIQC3KlKg8KZ6Z280n/qPIhn5lyYCQI4C4wulRz5ChwRf'
    b'2bhG8iMX2f3TvxWotEPVOFkP87BhD3SzGcz/UPi3ViE1ZQCF6GV1LPqAqrfiz9+Xrsi/gHxbAY2zwHHrG2rKM2ZrKbHOE00yyOUU'
    b'wqiF6cWoCpIt48GuxlPyLz52qP8sAqL6yPqwO1QCO6meA+LfF7Idb4OLD+zVp9asKsZ3K2DR4d4GDuub43+omFUx4DtGMxHyW3yy'
    b'LEVPBqhorN+4y32aKRTBljxHCpOQ5T0o4zHwwgfsInJY4QOEQ+IeIFEUAYYv7vBB/VMgFYKdlq/Y/J8sfld1zmp26n2tT9FOjqGD'
    b'rp8sXZXwzVHEiyH0b9Z2E4qpn8oYUKFfCvsviCMslEwSL2HKLrWCFk4RES7r1DafiOc/kXlH92m24TpDPAnOkfYsWYeVry89F+ZW'
    b'r2djxOuIErBWtzW/5gtlttprty/Ik+UHTLWfWWaHWd59//8tCoPTz4cG3+e4UorCEIhF3BF33nsCWA1VbYm86vxxpdnz1rIZpEqf'
    b'7sYfa1vURfMxcxpSEhLyHugxesEpjlSjkEkWul79/s9sSwkchymg3uZyREi+G6UzNTjaLvqlRm6E9yPEzE33ODri0BN3LicRH6DN'
    b'ZGqLvmPGB9zvK9DU+akHNCD5XwXKkC7HnLleDOg9I5pC9Dqgezx3FfesvRI7ATSgOxEFAd88Wso4j7U0WE+pxxo/afrLy5xpNw4E'
    b'PLLzlG1KMFliSdqeXGZwFv2G9vz/H7cr4Fdv4/sKaLujM1DHVd3VdqucCYgQ2/t5XumAFrItIXZQoiKnF7DyUQEJ88jRSDcpa/a4'
    b'vBLACz5mbRoeBDI7LfGIiNKwgvJfhUj4r+J+Ws8XRh1Rgmiy+mr2iQmNcEbhyrWPSvW//dBwVVqyQ5Kbg7LOK6WniQjXpEu14xCe'
    b'xPeXevDgKgzNk4O2AOBnWXrnGdDI0/3XOSRtoGdgBwQJmWqTBCz8/O1POW7bTJr0paBKHfExbJlqXoTiQlwRg37/qc5Hq1TAVzbi'
    b'O78vV1B7k25/dMmjK8OwMPrsvLdR7IFW4GsKxvjQopMZfiSkPBNyWxkgXH3rd3O4iGkxBr3+vPBNZmDP8OAqDKuU75Raqix6ti1N'
    b'8qW0usFM9JzUsB239m9lObOyCsTcpUtWMsyKs2tPhMGJ/5VW9ffLDk2BDAdsL3CNJW2dwYBRJrholz0fLrlDN0KeEp1D4FnlAKbV'
    b'uOT1zXXkwBcSPbrOJh6yT+v/RoZVP3uCrxGXbCMnVMmVzNKg/V/NQfuwHQBld1+5Q+nTX29PJxdX3OmbZPq7q3mso/Hz0RCOv3yZ'
    b'+0psRNVwxmiCUuBQNU9KRTqYpRxJd7Hw6XPrdcKMyBgM8P/qDITiRrok5EXR8f3s9U3xIMBHIobvTzAqfG+pgWT6su41aaSQp/4f'
    b'OoPHtNFOnSrp3M3HffSZ63XX7L48vP/rP6hLgGR080VaUHCh4QHcnu8fsut6Z9/k0hNaT+m9dhe7YvCDb6n5bwjKdRlS8i4amYc7'
    b'YmBiTSjTkdT/+L7BTpZ0yA4hmbixgyfEu49Z0ovqLZALSDxTCajYql1DLKik5/YtW/LUdBmmkhdL96IkZdFOOzrRk9snSmEHh/hl'
    b'3JahIoGkTf1v3zOfZmNyVV/ngrkAr4W13au/y9ylP+ZA8keRzQ+tw8aXA9QFRaejvlB8Pn4vtbunMyQn9keDSJPcPjfNCdYM3Sk4'
    b'8a7Lw+yMzM97Ezx5+DPsEptC0dB1vHppCXpo+iiWlPFuwPQBvJzrRwE9wZFxsFM/QjrOn38G30XWsm49DvqbvKqGY4chDL30/VgE'
    b'Cxr+p6+wIP88XphnUOZ6jn++OX1oefDfD5+4V/ZnwFFHESS/63yl9nu7sJGx0/MP8RZ0Vim+luqOY1SZw8g9QrMeoNpN4UHKyhZw'
    b'/kZjrhHX2pH+rmCy3UymyII2W4WgARguz/Tq2BQ1HjN7cDpqhNfcCnQ3B7d5nMSUlDg/bzynvE8W+Ke8E3BHs7GkGyr/51/cQuVM'
    b'XjdShelVuzVW4PNOfsfBwKDlgOdvnXpVIW+1gOUZTImX2NxZ64f1TpOvOupEiWp7vzm013lMJcP0r8WYOLp8FXC5qO2/zwFVCxYp'
    b'aTFo+I0G5baZ73teBlkobRAtiqJxAHA1C/WdBOO/Abns0HWGcKLZ+Nc49xBh7gsMCSgSM1nBvCOG4VAzxBqHxH/JRGzDDUe9sN6d'
    b'hHFEOr4SlA8FZV+kWvNruqjXxd0GJKDMl8oWEh5XbHnm759r37ywATEfncdkVoSMB2i2B+zgFPwO/p5qZWGljkazvtJn2jEza1zE'
    b'6Wr++27b7zKjhpTtjtd607YfngsnueVZY1Ovy95zn1GLAvOLgYTv8mIAQ6jTs4S+WJPZ6krRByviP5L9x3QECJLmG48ShNDDQQt3'
    b'Bc2tNOyfsnbgs4vnQaT37Sc4k4JrI9EG2uOOFCmq0G/ojAXEb9eL2y83Dej6ylF2bfbpShqjP7BAt/hYUkBMqH4wpubuSzk0Eiwq'
    b'FloyR2fqhU9/qWDf0GTjRUvkAHluBQKeWQC2IycL7dNarL8fOQFraD68jEKEuFTb5xUajAPv4dNeG/SPLib+T9LyCEl7pZRERg6N'
    b'8xIA3u9QwUj3q7L89PlduhomNOqPvvlro67FGpOcabpjKyxxhiGggplQQ6/BXN0655bY06ysqe5L5ZM34xSzURSix0ybLD6gEYFD'
    b'Ax9ARimy4ohe4OikB1Xr+72RubHffzTVhumwSFAlejIEpc7pWapBEhT3pIUY4J0/ur0R6b6A7ry4R1RAOshg0ctB3B+t82Foi/8d'
    b'NGAH6AdUQ4NromvbJ9kZTOESFusV6uybHufNc8/ZSWbJmVrJbvuTAWQVhheEWXl3qz3Q+WJ6Z/sz2AFBNx9xvuq/4RfRJxM0oHpz'
    b'xe6paJg3q9/ri6Js/LLo1s+8L6yyf4rx4mpq0IlC3TvqIKcrCFcRU7zsRh9L0BCSxvOfnHsAc4n1GXHcbP3KNdxclGS37ufizx2+'
    b'uzlrjiXoEz+BHdN5N/jSCBhx29EglWQgO1de2ANzRCke3qFN+yqVmnYSwZYruZVHCVvlB2P0/zuR4QO2tgNfqgi7XVmng389DaM+'
    b'4sDBZ9fN6hUoD5PdCZNB2mqyW6+K8lGDFE4GVzzPwSlqkDpJtXTtxMINybVhGACM6RXUh8kTMn7Yl+N/Bp8ZmIE07n6u3ahCLY4m'
    b'AlWsBHwKkKRIfNd50qx3tCyF2684tbd7IXdo4yrslgbW1pUfZAU/dEJKzPdjc4xUWI3+LYak/w8rVBCiK8dvZKbBNFra9RQb6Lym'
    b'DjdMQLBOXLOESTIqm/2DQdhenuotonbIEn4F0rynCv4F5WiMePHsfPRVfrnQ2MQRH1vJLqFD2f+VEH1dvwEh3O6Cbx3CWfSb8ait'
    b'G/w9zOdE/oh5hQIB9bkMRQ/bLxRFePygfU1HWy7MvJayYEJ+RpmEz0UOqXmTxJU34X+/DR5ED2rpq9sxks+Mst3OVljToG3N0UKc'
    b'KxWuhaRBa+MecxodtoUOscDw7YVkpKalyPOdPC15xZjxaP0fULCdbXeOBbgAhL5XM8VklYW5kuH1Ga7Oss6hChqPSzwbEyARC2rg'
    b'ZimT5N7Zp/GuOBbYHuuvoctvejb92MwVnj2T3SEhD6uVwcayVhWhhxTvx3lsLL6ekefOBZQyT4dDsSTh5Z8ifciFdV2OidGa3wkG'
    b'DfmJZ8e4pOi/40qiLLKQReV7Wv2554GDg6PAilOxN66NBqh3g/RcoDUxe8oLqGebmWtwRxaP2VN2xMt39ZvgHdGcAO0YyhIe0/b+'
    b'/vrRvCyAv/8UTQ27PWd+6Ma3fOflob+5xVN9uvuEYlEkivMqcdOITJ2zP/UCSs6/i1fsncDlghdxLwWPQTHzRC8OzToLaAeQpfWa'
    b'pfVqINhwt68+J+3fzsqFxHWXePFMHNSX18YBHJSXVhBImGtXf/cJ3PXbYclXz7xn50yKV7YyoxC14y8u5jvNLWE0D/wcGTmAJRfJ'
    b'4zEKmVq3N8HDOZ/FsqT79bsDEhMEhJ/oR51ZMQASILfPJGtlAYmf3n+oNkdSPCFhMt7+q28A5r27HCKUxzCmWixKYLrmXhXa5FvP'
    b'/6pX0baiSuRITYD67dqj46ERAPDXBk3jy3UsrfgBH2IBqLoTPbm73duat2J8Y0eTFxVNn9TtsyJHz3LhtZYUFEcsEkFBNHRbOIOb'
    b'xN1DVau0AIzIkIeTxi8EuPp6E5gg31ysagbvPIdnpdfGuOjy929qadmjzxGN2sDRZFs2wl83v/waSYTYDHMmWkHTF4ejaumpWikQ'
    b'hJg218eIOM1S9FSKaK8DOqFFhVYrKyVsQs6yrtLqJ47lXabXzDjxfn+/4KmnQCty8Ur+TyZ++sM1/a5XoGkJBlTzAyfC2SUY7XYl'
    b'vuR58s83GaraYaM7n/wGV6E/F9gS2iQBiR2fsQSIiHZRBMSbfYHn+/XDbdd0TLdo73DFjTOfQ80nDQof0qja/jMU5GcjbmXcLz5r'
    b'dU3XbTNXZMX6zAHEsGtXx8PRUyjajTj78jjrJdX6+5LA4EeEy96NHVgnl9Qf/Xkg7Swu3oIw3SJtwIX1V7y3wpwf/1Rxy2uwSp8Q'
    b'KuLSSVlhaocVdqn2NsLnr5WprXjLnWT3MUwirjZc3qNzhIY4OYewHPbtkCNaVSWdS3j5bo6zGEwGD4hypucZqTzqHEo3CTxChz3z'
    b'G9i8izd8tDB4jloj+lDIDFUSmQI5YGRljeSQf1Iklk/zagUtqVGw0FhK5fH2DGazxzTNCqC9UBRx3PxKU3+0dDfBInti5cbMJcbw'
    b'wEIjr2+rjYTj2/R8kl79nW1dSHPdIMe3wQ65rK/bQe1Fld+lJZV8eI/+iit7xU5riW0WLiqCKbhwybO8PoCpJMvZ+aC1n+MVFYBk'
    b'0ijjhvDpHN8LmoGt06+Bu/MBwBWqionZ3rvXbWbxj0dkAT2iyHIxLLW/YgLkYOkPx0Vih9bhC91J+hrXii3QsClMwsb1CeYOs92J'
    b'4DD+ghufYvDH19ct2/3eb2X+vBfWo9cRzdGK2gKKe7Z0Xiv8XwSdYdsB5nWu938LADGy7TXysuFqmz+DoJHghDi/BFFb5ILTGuo5'
    b'cGNDA2QzhkxX+CgtT/JV2O8aGRwRCk6pm6LGBET7RaLUAHM4DjXHBgyOjM+Kq/3JOp4Y6O3LhkZGBHH1sXbpqp4Ro+aWemOoDbSB'
    b'U2wMYWMHELcRga9UfWqfhoxIpUlaP79zcQ7hbGVvmvkR2zu+W9rNXIT6P0mGr64N0HNoifOnqd5PHjHZGyf9TqVwgw1iAMIKI9ar'
    b'fcEvN3Mxu0SaE7JlIb1LacbO7o+i5r2aqTdhqwOD9UNWWXmhwedVkyzg2GWc+W43v/8npyNY3ErOTHS4dI59t3OV3WG+pC6GGbPP'
    b'M7roztJNsD7jaZ/qCSq3UeWpJzlN7Z0xxppeMLbZ5/EE68maO47YunXrt7dt2/aM6Y/efPM/dDVMJby59T98mXLvvvvuj0Q/Mf1A'
    b'9M+dpW9QR+m+HnZyJfAMKvMvVMcPRW/4+C9//OMf/46zTCyk4b9dmrqc4d9AmxYRg/KiPSvhqz3qjCvFmkxQmWJ3/tR5z8kMYFmN'
    b'8Y0cRoXy6cqQgFhZUoV2zhAOhvKwXdgVT3tudPLE4c0337xNTAMz/90777zz+TvvbCHGwEdirEq+IDCu8v+Ssuw2vWnTpiB+b9sW'
    b'gU1+WrWuMhA6KruZOqib+Af6/wvu11k6Qnn/QHRSFPeSiP+iX4n+pbNOHDy0huG7brPP0JuhNG29ZK/bVFVDRxD1M/wfBtgFnKFA'
    b'MoTc0MNXXmOOVNOLwCPsOnWo7NZ2L0F5COQZKphnPeoJlzViEON+U4xyoMSAiYl+XYWppXU8obx/R5lp4fIOZf9OdBNBAyEs9F+M'
    b'XV0j0bUfVpmT3JPrTPdVSUAo3x+8u23r33Lt6fuIOv6Bevjvuvg/kUJC7XWLmf09J3WFh/E7zFv7q2gByoejVcRuQUiIRwgyU/+6'
    b'i6oQg2ONjSg1vqHKUXJV9hnKWThomDHzBahuNv6Nl2S1i7EZOwHxm8UtEzPUgDlEf5OYG+aBLCi6ahDf37XrDuX7hQVAonc8VIHB'
    b'9yShAVMq/U9dtC1cJ4FdrrW5r64CwhrRwSQc9BtBwNDin4v+nega9VpI/ApNxUUnBmqn+2i/dIhOqgzxxuPikUpb4+k6m6zNY3eo'
    b'FGR62Ijt9tyro85U3ohDAoX1GThDzVw8Mm1zwGfigiXvdeaLGX7oN0Ljosdzc6Y+1Qkxxg9gEpjOjPc/RDdFlQWEhUAMS8xsf1Vm'
    b'Xg8RzlCfz/+skxbBOeXZle7J9xHaiCj97yogdF/YHP4B4eAy7/hUQP9/SPq04HqnkuAaN6id7qYdizcqzcIpP/aIXr0msT3ExIGO'
    b'UCX3g6EDCaebKU+pHK7i6WUhoIdq1ByURog7rL3JaHlU12gYTigN4bFJNBEahJgE7eF/uPdnPL5CdLLEVF0FhPL8KxF5U5nNPlVA'
    b'absQDj3U+cPSEOCvRH8s+lXpvroKCOX5EeVhfv3+B4ZBPhVAw1G6BFtxnZ/61MRA7Xel2zK+P133llGeDaJzKtfDkL1h5gK36jnX'
    b'HhLQIvaUb07Uc8+O/UHlcJi6bK2BmBGvdYoLofNoE+wd0HXLsVGHGAOhcFBM+03/95i/mpFS55cpH3kT8/57nyqgtBAQiVlVpuss'
    b'BPWIdr+5/T/+L5B+/01VAeHhxc+mr1k8RzxfgjWb0yUBcXoShhlibnwcWJG5xJrvSQ+TmYVrKySc97Q15Ert2tp4eaiP7WFWQzZ2'
    b'hKQVMxosJU1aRE9BKVz+MELG5feJOkpahjLKcw6XVb2Q4a5SmyUkZhPzfVGM0pOAUJ5mDeIXPhUwc5+erjMExP9s7s1boSwAVOZ/'
    b'FfUgIGKY8ksY3/nP/OQnP/knPh1wnl+UnvVvuj3rqEPtEmPhebtGx1IEtVF8edIUJiEVpQW3tLutdWdLnq6bSFGH8u0130QHzQpo'
    b'nx4d6MYKvwiPg1b7VFdQ1r7pqGBoH21dqpGwjOW4jl/2YV1veGvc5wBm5p4ERFlV1zHRj7Zv3/57kH5vTulJQKjOP3LxSlCZngQE'
    b'/g3K81FJQJz84ebdv+3TAQuIo9PPGvf1a57Fp8cO1gCOWgtu2CnOQiJFkIKI2bqSDlKEwZ+hxae26a1ysY5wR8lU6C0LiSOVhviz'
    b'Dd0YtoOLFg4QEXorWV9hcOXfpJfVcVGW8mCIOWr1i5eyfhJD0/UjIIDy7ZqeLQhGS/QRRD0pfbYEhAXTR+RNAoJn8+lAKwEh+gOf'
    b'Hjcw3N7i9nlBDDsj4pOY/ytq51t1/jqCwsKAvWE+pRydrM7v6mHF5nHKmO8+VtnR3SbBe2Bwo5/6Qbf61MBQnRgmk30C9avZfRSt'
    b'YyIWcw0gIGDgg6IYz0MIDG/ock10dNrRKer8u157apXpbYgxbV/4Vek5ZtgXGgWE8mzb+rd61gY7xZgA4bDajHqTnt3pAaX/i7Lq'
    b'j9agfHSK2AuIxYrNjZXLK6tqAOT19dKKzb427Zk16CaL3YN949f1InqOwlsGElf1sMtQkrYYJQtmoX79Z0aDmBIQalrfIcJHAf0K'
    b'CADDKi/elAwpfipiQ5fwh9DxByXm/mWvLs4q048N4jSCys/xK7QKnw6oHuwtYYMgn373fF8jAgTEexpi0EbxQ1iTbAxoEvofDkzN'
    b'gkP57/Sw5C5+O7krJBxY2Bgau3nto1Yay8hBN0pPH+vQPSY61u+YSC+B3bdOeMxGDMvVqUH6BRGe6yZaBcKDj5OMQPoQj0UlY4hB'
    b'BEQzygwMIybN4sfbtv2lkytD5XsSEEB5Dpae41qz1lKu0wLiKA5aPj0WmA5lEMZCVP5NMKx7dDo2hsVHkk2i3/BxTUAYJZvfp+az'
    b'4QSjrRt+Ufvd24dHl6iSwSXBEpVwWdf9YtlIpPCF0G8Cylz0OdbQs6fGMgkFgs2ccDqu2WPpJ1GngEhQ+ZgGdX1Qz5ZulelHQLzh'
    b'vLr2TEcoaztxzgLiRz41FqDXVztj1m0/GjRptEXRFdsiYuGUjmfp1KJQCUp7Xue6+kaUgRaiMtgtUid8Jl17LKAXEgurSuoPoelm'
    b'rGBrB+UlVHea8tzOMMOn0su/7pd/kiGGTwX0ogjUed5lx9LTsl8B4VmDP6aX5jfjfcopzS7NRS99hmu4WGWoXD8CgkVacW2XOZOe'
    b'xUbM0Gr8nLhhj42BEs1YbWyH2yJhC4o2Toem/6fRat3Tb/GpAkpbBn/QqVVlcPJRr4hydMAY68fPD0g3T3wHXkwYLHU8UDVohfLi'
    b'asoGOg07W6tOvDaveRiBltIyxp7ObUeLUPmxDDDTr4BQnj8yk+EOfUZ0WvRremfqsnDAQaqSO3wzVLZnAQGUb3OaXfHz4C2KfeSX'
    b'/C9pDw1u2CMOAr5stKbMPpozIj0pnT0197n90+OvT8NttU12205axpaq9gfatOtL06GVF4CNFHTjd4liCkbH8I3QS1zp0z1DdSA0'
    b'Tlk4HGAY4lMzoOsc9Iuv7IsxSrCA+CWzD3a/vlZRQCxLZZopGHrb1r9VXf/K2XuGe/xfU59nRk5WERC6NobIXaKW92ahEd6aLjLy'
    b'SDN2aAg67nXyDMQQZDrvp867D61Xx+MeChNAppLXo9r1k8obHpM6QhfFX5VcCUYSfqBYp5GGGlL9+7K06qW+4hdMPMy2sxS+JqrX'
    b'DV2rCLbRr6F0LmDrPwFV6GWhd6pY9iUgWC7O7MVR0S9NaBJMff6gipDpBE9bptkR6Ac+VQnKz1qOgxZU13w8iF1ijAyTGAhXlZg0'
    b'LVLsqK2qXWJruOyO66o7zrNVGVz5GFqcSh0upGs2aNhjCT3IBtsD0lCD5dr9hKfba+1hnZNmQB+BmY2zlsw7nZx81XH/nojVn1WA'
    b'kEnkpJEBGgXChqOTxgbu/ZOfzxt0XPr/sTuvHV3WDjGjkTQH4qc87lNdUQoEk4YW+1q5ao8d9CB36UVghOGhkht2z1v7q8xhS9+W'
    b'TI5monNpCIIRJ3pLp5+xX/z+yJyR0SfUhrAr7BdtdxJpZcP5bgmLtsNfnWeozKxb5Zk9ax/hTi3iGpVWhY4N9IBYdGMxlwVEzw5U'
    b'qmOrJS9M3uAxqTQ+0EULgQ8RCk7H/fssEtfX7WnD4YyMlohQBTPCFDDzdpU2qrZ6sJ0BvVeoThZ+IRBov6O7GGtQ6MGSG+onVpXo'
    b'5buuVktQGYYJV0WU3YNUlZBZzsegXktvokzFVJOOLAU/VRIOl5LgyMgYBtQWmWVLQY6OSmseyICoOhbRvs0vySGqGDpPFOxAdcBD'
    b'jU983FN16hN4vBf7FVIeoWCt4bpe5EalJUcV1MDjHm6kBWSHy1Jf+bFXvDhOxsuM2QW2MrWTJ9XucEyqNNOgvExfpi36Tz/66KN9'
    b'ryvRtd8wnyThcLouzWQkYaY864ftyx6hD8CyWAJxsJRWTP/Q+rJmwAvkXBqOiHaiRehYTHnqd2gXItJfdHJGRgG1CzoZ2ldaYcmi'
    b'qkrOfsq3lPxug0SGqmyMTFA5AjWXZwCvqe0/6tOTC0vj8oPfIM2nK8M9f7MtAgPQAUvvo969i2EHY7cw6uh4tz7YQefBT2N855Ez'
    b'hga1jS3uyDaLdniW4miagdNv/Hxg4paBkZROJ3QsaRKdDJfNUP4InSCibNgdRD0tVxhr6GHXIRzEqGmtBi9jIKusyvPBDvNBLO0R'
    b'FkhyrnG8nMeSHQ2isg0kY/5A7YJFV/T8J5xEGustaEvJxvW6qGOkap2nDRJfdU2PXsTJwTBNaWJ3mIhQBpVge0SKhp2MluxR2Nf4'
    b'Cums8hE5WMcz+rCxKEa/16XhRbpmyiOaIZDQJiS4Jio6VUbvoK24k0Gtj01v9X+l/mMLCOc7/ccgydRjR+2gbPfqBrfR3eaH5Gtx'
    b'ol++GGvoBTDGS55hyWjJtns9OVGpTOx5aFWuJBziZWOnYEoVu8UOGy3PimYIB+XBAYZANAx5RiYicMbcQG1ghTuTD9WmXtKROCTM'
    b'ohUrhPWbHa9mxHjoF6qHUIpcM63S7GmR48SB3tovgZeRNufdoFOV1SlrD4dEF/SCiy3O9YJxkCKGBAIBwUPdF5o1BASS0teJcM1O'
    b'QWl2+HTGhEMd05fRHP23gNoAHQ/2h9Qu0Rbwftyl4yq1tSf0+2WfK5ym+oXqCg1FlIz3XKvjNn3zAnoRDdZav5yeDDLKz7itYX0G'
    b'L9zMHlv76YgAabACKw1D0n77UBDyC4HSkwtsxvjCnQi7tbXUKgGCQOeSofsqbQpN1O2U9gJTswHUdtE6tZ2eY0LqGhjuqYs6k4CY'
    b'P0bJbrD0jBfjlwOTvuzTvWN6U54DaAQWDleahYPqZ9+CCx52YEhKC3CONI8b6WHQVPw3Y9yh9uE2d8lDU9pHW89enUeTYD9YfCIe'
    b'E63QbwLPIlxIT8Z2OpmeYjOoLLYMylEeIcRxxqZH8x56KRvMoOklXUWy+nRPcM9wyRoEAUGLALf6jXcasSpCIOkajPtQJ/c4f8Na'
    b'D/3H1RWjJk5e4xO1J6Ml3DaYkUjDycNK67jFvvLgd/MxZZ0UUBoaKMx9GOGh9tSTgZv8KsvSgGj37szorEZn05tRgY2KRZw9EcfL'
    b'nSR7O6jcUxY2eFgWKp/+M798xNfA9hHSngai34wxZ4TuUtpu9zLMgWctYozBt9V3PG2tEYPjqiqzDMr3mm1Ye6amvrvQyaS/Trra'
    b'aD+b8uI0SHuj3rTSGffs3Am1AwyolxRDA16ajxf1AXoKQKsySUsotAH9xxIdOxu550A9DEmt407bIRqWkrsM6VdE89eaPMZwx3N/'
    b'6v31e72/P3FFGvxg9P/uVv4Kyo937lmEgdrEQf0mXmramp+ZuJ6YWmXoqE6ndo5wUL1Mqw4Ur2NeQC8JgyOSNF5ev0IiwR93i4h6'
    b'INxnL7tHIEz+iyIEAD1K8YF0fWJbfuh8YxmZar5DTEfwoAM6opGeowNyHMkjdBRK3+WsGApZ58NQsqXrvfLGrlh0JJTlCFOLOm72'
    b'1Ay3x+MWUql9tzWSZrSAXaQLbzK/xAt8JGepDASLyhJQFKcXIvAs0DF8HvyRPvZ1fjO1OW3kfI95cF2THqPzmLCil1zG7EHfDSPk'
    b'TQ8n6ADwYwiNwWP/CD+g49qHH37wXX5baLTd7El571bbWS7CbrVM7aYnzcHt+qjbc7I5YIPoaAPJaAH34MmRqtAk+hESlGkup7ow'
    b'PiZ7BM5Rha1DedPQAq2i49DC94nRi+FM1/iMGcMH31rf4wbfVr/xW1jaLMSVtkYUs2ZuW0wzrhcNZasE1RtrM5rac1+dXoYB8+kF'
    b'pmhUyXCJkKjFT0F1rbLt4YjUz/DgNMOft3bRdS6a3sQbDx+qYvDKqB8MHcoCQN9ip70g97b7Jh5qHEgahtrU0Pa0VP1hc0jt2McZ'
    b'fjkZfSAJCUvcJHlxTGnem7Mn0Kio1zaGaWOmGpnSdnnBV9ehhc6jhaR4EzPvJw89hg59p5f17gk+FO/fRsnjfFedmxGKvgy1JaY8'
    b'GX4wtT4jlKHOPyImLrxz+4HqJQ5lIRzcfs/r3rLmUBeSkGgy7LTci6AqCNtl4cD6i1iyS5p+k9awCUo7oD24BzrQ3FPp3jCQYQQd'
    b'v01NxgiElPc09D4nsV9FCH59n65+NMq70sx7Wb+nDY4S7Cq7XGkMOz7sd7s81cdQ53wSDj6y63e2OdQNhIRebmHgEXHEz6GvvTZs'
    b'qGI35Tf4bwNSiv23JjJ1gPIkJ5lbqqNRPVUDU3rEpdC5jSTREynt/ir7SGTMhN4dcTyeph04KaB0vgPf7ePU2+v3fgvuthHQE6xx'
    b'pMV++1UHu27jrJT2vDjUj4DQveKpS5hD6kidGtvvZc1hWNALZgr0sCVx8llHWKzvR52nPtX1ZY9Hi+Xioq6ebGpIb6WhSPO1de4J'
    b'3xtenEtcP2owAiX7U/QBvbfkv3BKzNbs0bjJ3y62t9NxlQUEq3m7fkvliQAt/mZXXRbtYa2oa/lm6Psn7YN6kubA989TmcMGDK0X'
    b'TdjwYnEXJEbdxTln6wlqeMxNH0lDGNffdnMezonwxEQ4Ndge3CMdoMEiREij5xOlVYENQw79J4hNy6hE8xV6H0wnsoBpp46xOQzv'
    b'UP9v+RvhF1MMHxAYSmMTZwTyYrUDtE1sC+SdYVtoBdWHH0TSGo7qej339P72zISkb52mMnHKy05Qs4BYBq6PyBLtLUk48CGswjHm'
    b'b8vYnYBwgaFV/oZ7I+IAvNxqIxTyOU872wNChsYa96Ljbhq277Whweo/fv6nVa4nh5tJg94B2uFT+CToeJZ35dmh49bQbuM339lM'
    b'R5yPYmcp/d/jGakYHuq4xZoA2x60DLhCutpS4T6vvDt0/bd17FlroP3oG+5q0SaJizqWu8yPPfTimctmDQUfIqlyfQUJTaCsKAUc'
    b'vdmsztpWcYlGoHzNU2NsyxZTZwgREpyfPRRTwy4Hz0W1pee7nsa5qhMHH4TGfFBHQ+C7540AsdYQ4juKdojQ0MJuQy9v5kN9Dz8H'
    b'HSN+iN4bBkE0OrwSF8H8On5oIXGgWUhY62hehNdXWDfXlXwcyquSt3TaaStjFqCPwKY5ly2tyzMcfW8UTINRHZumNYpGDYFG6kas'
    b'8e1M7cENI2wPTlvptCs+borMgn6vca8XXpw0Jv0+g5pLXfq9ePoexCR92FhGFWZehCAUvbWO7/ldYDh+tpmhgc6hZSAACAewUcdz'
    b'LrPb59jUmf+hpekYsUac5zjfjrr1e60o7V9BbNK+e3jVyVDogoVD8tVB6Hc1dGfMEvSRcKeOHbRKH4neZEepd6gFqnMLDU4NLWY/'
    b'EhAWSjvoHoteLdL0m/EnWg69IQ1nD+cQBsp/wkIj7Bj6/YD/s5BokYTdI27wbPI64zkc2XtkgfpeYsgN+k7LeSd6FmwEeKkWGpoZ'
    b'jWc9EoXbQOdf94zDFtdzyv8PqY63/P6O6dop+nSstSEP3w1GRjBYaBAIpj9NbXqmikhkLAOnrqTB9hwTImMWoI+yBAbVkY+EcEhj'
    b'QHqOvhZ6tYKusauVgNA1XvH1MF6G7UFpTJl9iiDQb9Z/ICCOck5pBAohPz1Y6kXXuFfbzX8Ehn5Thl6zoZfz0IU4BAdhFCfPKhAA'
    b'ura0rZnein7ekzAs78tMTIyO0Az0+wDpvDf/T9oBWuC0n8A0Ey7lGvFf4FmVViyuszayz50D6byvj0WF8RghpP8s2GMmgaHLUV13'
    b'RbneXqDyGKn38WwWSKmtnSzuPWP0oA9E4JdN/mhQIdXVIGoJRKu61rlXx1X2GQ8L2Jcxbe1eqJb6vcGMQdwAlrIzdj7tc1tshJue'
    b'q59mBnY+R/hENC39xwsPp62LzXPxSlvjumnwbVVkmEP1PS96Sfdbi2uv6mJGAV8BhBtMdxhh5tNJsF2ysMPrldkIhkosk07CcLXv'
    b'v9hKDgOln38r96xzrHHBGNmwtb7StpftPHwDGzeDYc2soamVoTTaB++q7xDyfHPVkbTVT0ptjSjt8y/69DhCHys287VwKKac+IjN'
    b'jNYrVMdiNd4THkpQJ046nyZjWDJK6Xe5R0yxCFA/SaMHYhhBbxcqruokgAjnsZ+ksP0YMUm7VL5v95rnzQgt1VmGH6qHcfo1GrOF'
    b'GsOvfeW6EFzOB8Oz4jERzNkwhQvEICuU/qmFIT01dAvGiQzTgm6fhQOGu5baja75HX8XDIUxzasjgpZ3GsPE9I6VlxWWBVPTSyud'
    b'6/LuC+Go36+Jrpt5r5PPpwYG2obq3CAqjOJ+/wjwNa20qIwRhhosnosxLZYEhAUGDDrQGJFGrzrwlUhLhlO043JjxUDGOcbUYYXX'
    b'b5jhAu7BLndAybbkx/Jh0oo9RPU7eQl+VGZq/U/GTY2hWzdMnVuPUPB1cBjCFnIDptO9HmwSZBGbk/yJ3Ls3bItowZRCpG3RO37U'
    b'7xnGjmfXEeGHkRZGnyFgEsgvQkjeRFiQhrAirfSd1nOO9ChUgs6l2aJiqhMonff+Ec+gYy2GQl0DGxfvsFVbavuMGSMON7hNIoxh'
    b'fNBkwOS4swZt4l414CdVd8NUKNC5CLWvxlUMbZTGVB5aw3kRDFT4ROh3suIXTMn96T8CotAg9Jv9RAjfT96WjROm0rmIFK5jsSJV'
    b'6dg9rtC40xby+g+jMkzBVrJS9JLXpKCFNRjwLAyok+hKLcPv6VzSAhCGbYc+QOd3m5GLe2SoEO9BQtRJLaF7eYZvqvtl3UXDvfg+'
    b'uf+O1+8Glb9LdYVvjAUCz5WExO5B20/GiEAfk16l2DQY8u8zwSg1TyGq3uTf0DA0UGPG2zP5QxS2Ax3xpkQQ3FSDLOwEnBfBaDB1'
    b'qOr6vdbq+wwnrQRdZ2PKo78N423OWXUPQ6jqRXWmJ//7brMiyoNNBOGKXaGl9V/pz/n5jictpR10LystINJCK9KeTVpPp/IIBeWN'
    b'RVlJ2NUJfQeMrK20hkvct7NlTArcGzPvHr2AKGkT/N/TSgvoF2pAGPGouzDAAf3fwPjYY+RYNwD0m16XNLZxK3YWM/NiBAxbhSgE'
    b'CQ1W12jpCgxTKc8pX2OGmzE9r8ufIACr60RAEFmro1U/3Y81nZOq4yWGHT4d4NnNUF01CL1zbAk8W2FL4ChCeCLECxuC/qM5oRUU'
    b'a1n0LNhDiA/S96reZvg6zHgkrSHZsCAiYNfWTjJGEPrINDL8Cmb0DCLmtQdSSwE9MZqA6m1eebjGPWbD5jz6v8G9esN+CPpP8F2C'
    b'mSYB8ZrL0/u3tMRbEGI4w0g3ozGbKTHwxTBBxyQgML6J3+//CnUgDFykAR5+hDu63x/Dpc3pWfXcqPdc/0o3ZlIeZhUiapjKFVPR'
    b'SttiDQg7xzN6B9h3kmPTXmdLwnDg7wX8zVhkhXAq2oaegSM2lWIGJmPCoQ+N8Q9t4qaFQ9Iqomd1j9T3VFg7qN6X6X3N9Gm6LwkB'
    b'mKQ5fgGu2zjzMOePloFRjPB4bYOYqGEzxQizw7gzdi9XWXwzOI/HZhIQsfZBR8rAIAjLttsP6hz3wizHVQSWhVvslu46I5y7nusl'
    b'F2kLbA5pKthJUb/vJ3rvkjBCm6p9xyndJ7aZQ74GVLY17Ncxb+g8H6GGwSrLYE43hhh2KA2D3UEajrPWAtUNMzIVV8yi6BppDQFq'
    b'9gyGVhoL0HAA2t88NGkF1ZfcvU+1GsMjhDivfIzf70RTUF4ED2W4DtOqaCwz/AiagdagfGyDf83DjvWk67jdvf3+yNgByvOin6s8'
    b'e1MMM0SndM9v+T3V2oOrPmwqdBRoW9xDrKPwb2I3vJynL+c5zCA08ktJm1DDSA5WqMo0oKHFcFDd9MYwZoO9IkHpu83wMAvM29E1'
    b'2IxE3tAQnFxA55NhMJjXz8/K1b/38APtiqnKyqq78q63gAg3aTE004Lcw6etDIhK1zi/EAYMnXAg410Xz6b7wY7zVKtnGBSql2fE'
    b'pyG+eXq/FgzXpdW8nWcoMhqghrFUjZKxbjGlRcPx7yuowvo/DFWTYQSGsRnaA1B6TAXSy9KTOpn0+xku6GfDUEjpMDcaQDHzUYbS'
    b'97h3T719+CMgIHTsKy6FyoWRVXWcSDMh+r/TQ4/whNQ5Fp+RDwNgsasZWo7O4SJ/VvkGiv/YDbrGvdwL10cYWDAkhye0R/bQyBGf'
    b'MtpDjYRGjL9CMctBQ3Ijuoyg0HHWokLRoN2QUbljhajuhbUF2AkwdjYsOVcahr/TFigNTkQuR2/NECqGT/odAkL0MQbKyNgZDQKJ'
    b'EHoqmxawFdG1lIbH6UHug3M8A4TQ8PO8FhUINqwurnu6OQFBmQSDqNAY0m/dJ3anl4Z1/YwJA+qvGs+LNBwakIVDg0Yh2qnzQ+9t'
    b'dJ27dB12lS78I/Q/Fnp5qDDDKxQnI6v8TAGympIITfr54AkbBA8rW/Lu7ElAUI/yblFdOFURu2Jvekc617DeRecQVsTswNDKtCdL'
    b'udHSGDoU07nDggUiQ4lwu0+CwUcI2wszQ7UPYzLmAWg4atAvw1glQRGWdf+mN96v88/OZiNDgIkZiW2wspVzk+4Jpj9a6q3pOVOk'
    b'LDSRQgPS7yQgblYUEMupF0IIeRiBRrKxHdOTzvtRvlmYJvzuQt0LQX8QRAjyBo3BxDtYXVFjysjoDPU+hKNbrkaX4jekBpd8KBiO'
    b'4HW3alSMW1bbt4tgfgQZBs4Doobhkf4jIJhB+bQKw1BehB3hkGgfgkHHOV+PoHvgOfBx4b6ulzUGUfpmaAz4uuT4kBn1Qw0LlZlG'
    b'iMocMx0tGiG99XYxDka5OXes0T3AOMwUtGQKtBHdK0url7XTAEYVvndmbRhGhC8Hml36JqXvg4/GKlEtTlUZGR2hhoZzE2N7euRr'
    b'Hm6E/wQN0loFMwloFfRY6nXzfHpd0PtlIyXsH/iI4ETW8P79PfAWPaa0l5W/r8AwGRkDQ0MPPBNRuVHTG3owfltY0IiJ/rRSadmX'
    b'vw/o/RExjG32iFURQYMtCMJvhd/+zw5Zu0TS4LJQzhgRuAHTqzH8SJ550YBTY7bgwBZAz7daacSczBb0FsA/Qu/nPglgFmShqbET'
    b'dgiCJIBLQgIfjpOidcozr7cPyBhxMI5XI2UakjgUGMWSITMadmrUbth4DzIMQQN5zgbO2teAjAv0DmJ7PQkFfBYQtDEL4XdVvD/e'
    b'J0elobXtoIyOeSFVxniBsa8aLrEocNdGWIRh0w2+PB8PMROC8xNOWkRSepbesNV6ikkA6r/eBbYEjLlrRaEliCKkG+/I7ycMwCWh'
    b'gBGY8HgYi1t6n2ZkjB1ozKIkLJiHT7ENC0bgCCNAPg8zECqOWZGV6llZ47Bk7MbW03Eq2eMDe82yh6d3r2KYxRTsDYRBEgCJlJ4I'
    b'wYng2Kt3gA2i41qUjIyxhxo5U4+4dDM9V6jSuCVzbMMoZWY5LmbBEeh1FkPpN45B3xCTSWOZG+HBdbGn6B5wa35M98PUKV6U7AeC'
    b'kAtvTVHDM5WfledPQy+VZ5VtDL1EWVPImJ9Q48e3goVXBCuBmZizvyIGCYNc6lmVFo5Z/CatpIIjNLBloG3gzkzPzE5Tm0XrVC9G'
    b'vud0fEJlWK3JYi5WM6LR3I1zFMRvEcvRI83/IfItMePrtsK+Qn1sdrtG/zeKEFYMjYjXwH3Epji+vwYbAs/V4hm4f4Zge3QeTenR'
    b'bLzNyGgBMckiMc0DYhTUaXpQel8CuRRTeWWGaybOwXz0xhD5KCvCLwOPSrQVZlKoE6aEGPIQ/4BeGyGT0iF6fvLD9DAy9RRMzjUS'
    b'syt9xv2QBqX7QkDoP0KEDY0wMIZA0Lnsq5CR0SuYFWF2Q0z0mAgtA6FBbw0jEwoNhi18LjoJj2YiXxVqVbZMKR/Xh5zGcAJhxH0i'
    b'5NCOXtMzPKE890yq8TUjYyTAMEDCgNWKTyE41BO/ARPqSGwFhin00qnHh1ljiCIKIZIESTp2opTfjI8GgAGVeqkfIcXQ4oiuvUv3'
    b'QuwHtIJnRKz8HNoy7oyMjF4hZqR3RmVH8xBjPyKGfVLE1nvYDdaKcP/GQLqFGYVOpDz4cxBxa63qQhC9pN8IpQjKy3X0f1H2WszI'
    b'yMjIyMjIyABTU/8/bwsWV95z5JMAAAAASUVORK5CYIJQSwMEFAAAAAgAAAAhXO7uH81hCgAAkh8AAAgAAABmbG93LmNzc5VZ2W7r'
    b'OBJ9z1cQHQRIAMsjkdqNAQbozxj0AyWRtiayZEhyljb871NFihK1OPf2S6JwLdZy6lTl+dwUonJk1XySW1F2l4p/p1nV5O+Hz7Lo'
    b'T6nnui+HvKmaNn0WhfRlfpBN3TuSn8vqOy3rk2jL/v70bB20l5Vz4bWoyO3SdGVfNnXaior35Yc4lF2DXzCkv8Sh+RAt7ktPZVGI'
    b'+nDm7bGsU/eQNW0h2tS7fBFYWhbkmYbM96Nhwml5UV671AsuX4eM5+/HtrnWRYrDvHKO+FvU/auoqvLSCcJ74kcvxPdfds+e6/mU'
    b'E3fXt7zuLryFhYQlL2+7H3bHuJvBbjfyEuotd/uwuyprwdtpt+e5hTjCjszNPbgPN4du5vkkUN+RW3gRQSW/HS68KMr6mOYVP19e'
    b'vejytaN7+vG5Y/7l640Mw4EajgIY9ymOq+fPLHR/Qgvk/LLD35U4irro1HdZX669+mquvfnsykLo6bPoufrIm1Y4yqKTV8hKfB14'
    b'VR5rp+zFuUtzeKBo16aHi8ntf9euL+U3nASL6j4FLeXCyUT/KcDER34BzwK5ja2JS6xne/sYnkfhE7Sy9KDtC0+U3EbHGbQhqQyk'
    b'1P7alX8Lo9lQXRGgCinDO9SKT1EeT30aUvdQiR5e5qDMaBBn7/qBOB/QuM5JL/P2TKsZdUZuw408z7I8t270wESLfYGe/uBtyeF3'
    b'fT1DBOVpz7NrBa4Df3cbAnggwHRhmmZCgo3wYq3fP/6wQ+A5CnMh2RDD6CDD9SpUmi+nO/ECIg71HkN4PQdhlhf5MrAw9rVSnVZt'
    b'h7VaCOUzv7Ly0h6Zx/0iXtsDHGG3j9Hk3socQbAyh60MLQfM1GnFu97JT2VVjOZIkjwrQoNkyctqT8olnDzT4hwEh9f3zSUFrxlO'
    b'ov6kUG+OPfm1RTD4E+8/NChw/53uQ30xoMLlRG7DTv14ylRAqzD3/AcOj5trUGrTvluQyjNAxSsAaFl3ogc1W4htpMPvEV8/yq7M'
    b'KgE3lBi5jvgAUbu0bur5HRD5WVmJKfSnFUpfR5UtZFnBN+jp2r4iEOkFCmE6C2K6LYlRn4jvfd+c4cPcc2zL4oA/HH7tG6dtPsEJ'
    b'Zbs0oL6D3Coh4dn32V3aT11roSXLVj5CKNKmQFjYR2gJz0NDnMHw+mZ3wL1OVHKAvUMvvnpHDacoxyLI6RqljAhDVnNtt7HyyAjl'
    b'HKBcLiISfRBcrIMFgxFVsJg0PKYQWEcglMjwe4pEfNMgpL/AAm3kbanTEzrR7sGkbPJr5wzeBQ+c3rVMh4nOhh6lnEVFYb58/+0A'
    b'Z+FqO9v7LIrj0Mw4jZTo59RgkLIumFS/eYVQ3+esgfSlLTgEm06eISI/i9HG81hcTWPOU4qZuyh8AczZWdBYLXd5MFrNfkvIAi9O'
    b'FuYEDvCbxIXGL4RSYAyUU9enoDjPY5SSkAJxsIyooIAgrEcI69yPIQd6bDcCfeKHgeSumCmp+zgaRYXeCB74OUNDvWfwY1vHw+Oj'
    b'WPgiM28cBhkNg8j7p8/0AsaYVDwto5F6pn37fwvec+WHOJA3Z/FvWf9lybT7ee3lry35pczdRC7kDxO/8Pk/lR9sE9Ec5I+8mPqW'
    b'/GXjVDwT06XCFZH010mRIholKikGv5EUgSIwoCifJ/BKNSjAbz8h4ZhYgfdcgaUOJMlR2IkoazyXiyQu+IzcX0vIBHWjTtv92dTI'
    b'17vdOLSW2ZsSuUplj6R5JMo89xoFhTLaYnHxRBSTUUE/sqqZCtmWCoM1zfO0yNe6BIkV2AauS5Cz/MsjHcA2ZIW2lEbaJMriPDjY'
    b'T1MUcH6Va/SAFM5xmjYzr2JIhjymeL+XuEqLKjDhZa9q5Qha1sg6w/4NJi8AvOhByYBIg0lX/cZkA+zxrNMO1mCvDpYj+OPtl0j3'
    b'kD3gazaJ6SPG4kC4/EZg7Z5DP4JcSINZvRX6CvoWeDqgRJuhuR4QoscMakmVBpS8QHYVW+RBXxAl4/n4ucb4X5RQhyWNHoZxuVOU'
    b'rcjVreBh17OunZCArgvp38MoBlUswyoWEgjzY12T5l5AC8KoqUk5CdV4QUOfkliVzCEVvqlVrZTjINFwFdV45kHEpEzynR5TGYfS'
    b'IpY5ZzsnVoNUZaYkCV0pWbgbBgO1VBa5DFlhq/0feZS7UP7Ii9Y+u86adI9CYM4GWEFxoJiLpdzpWQfCmDj7SE0raWN4qgyHaX/Y'
    b'mig1gA5lmDGzNTTnMvVKN49FkUTzV64rkUePZEsXM6+c7O+UZ34UKy8AkM9iIYOA4Atm0bRXGGqdoKCWjfyxe39wpglS+zA/Rt9x'
    b'3YTEbPh6m6qheIIL02N4EACGVEHVKMNHdSPbrBtDTJFLSo7XyparcPqhsZFxIPqwV4Wa3V0B5mQy0c/lu33xRpoJf8jUo3yZTjf2'
    b'i1VyYHtPNX9Ud0RLps5a3DpLdpGr6xWr7MdkTZ6jLPOk9Je6weJ4ff3QOAkx5a44CXPHOj/iseBieWTfNvVx49AESbcqf1c0ZzqS'
    b'JxlgwwyOuzOvJhqVsZwVycpHEuUi6CFYom53cNDcUxmBWRIz9oMyXC1WfPlht3RWUzCmTIYPDJSTbqeYoUlnqkMlhd339Jnr+yPH'
    b'SHieU91EQ/e0RQfgehQokxY2u0vbygHrXXm1CcJGAWWtdmo9wOv6MgeA0KUxHZsmVs/EV4XnMknOGk3+vK0C1Dzz4yEv8K+ye8xj'
    b'4yQRWXB/+s+7+AbnO4uOoM/0reBn8L62gZ/oi+/CKXh3GopK9076ZmvCAZPe4bSzANh7vbRCirZzWlFcc1EAfCkXqRtHz4g6F283'
    b'hW66EURuvAbcVKsmMYJ93BFdG5OylmWN4TsudAASQa2a3qnvN3ty5APDAvP32yTm1LmIXIwqwuuCvJ751zCaIJBoOec9KYr+dF+X'
    b'z9RqIVKzZN1dGfDyPi90rG6oN0yqAsCeiMcz13PuMIcUfN6SetgBNGIDH7S6Q4YPJvvgxVLWqJbIVWp5IuTRfzOG9oqnEjoSAs9b'
    b'+bJ65MYZqi0+eO3Q+Rq1rZvIG28e+qzzmVWk/tAJnbfwCHnQAN1aNncN5kZjI8n0Q81K0zcENS67hj+1FTViaFLjax4YhJOjAYrk'
    b'r4ioxAHW6asWo75vq8mom4GHof9neosKGXS3UdtYDZhmOFKbB71HBdGGcY+jekA3JdUo8IULcu+xV2lEHOXCy9WlY7fT3B5PClz9'
    b'X+ZR83DGWX4qG5BQpPhjYDaLNRip6L8Y1xsFiXF0pomr3f5ECOvzk91JdO1mqPmvkPWw7b4M2YAZZsEMW6iHbPUx4O5F1Ky3DEC0'
    b'vHoCKN2so3YO30yhQ2twi0r4c7uTVZdjLqiBO2u1bjBsxaHdJfAoBgj6lIqOQAWHHRoTq96Ekxl12tacYThjTjDCjhwFnSeZ8Yxk'
    b'WIKp+TYfftoAWhYifbxtouxIxFRAxxa9mRq8BjJvawlW2SNcq1o73ZgjLJ8zelLQNykAkO+uuQfQm6LMgfY3vRhNO5SwU6EgWR5y'
    b'uz+G9cny34DBAUCxcDJgBO/puxAXCKDq/vR/UEsDBBQAAAAIAAAAIVxv3pYSgBEAAGwqAAAHAAAAZmxvdy5qc6U6bY/jxnnf8yvG'
    b'c+eUlEiuSIl62+MtbMNxDNzagW3kQwUhR0lDiV6KVEhKu+s9AW57Dq52jFwMOLkC6/YM2G1QtOjVjh0H8Kfkn/TjSfcf+jwzwzdp'
    b'vW7S29sV+cwzzzxv87zMSFFU4twmFz8ghC4TRpI09scpPfwBAMZRmKQkWU1fe5M4hM7SdNE/ODg9PTVOm0YUTw+sRqNxAOOAnmFH'
    b'y3Qczdkdd8SCBGa9PnqbjVPDixl7hykXQIFuvn6w+Zd/JNvHH28++IpqxAsL2KPPBCwF2PY3v3720YMS3qKACby1Wiw8Dc4XM1wR'
    b'RQFhth9cPn1yn/bpsWmRptsjPdIgJvzCE4Laq3bQItax2SbNmb2yqSbnXd7f/vHRn/6w/cWHm1/x+U1idgJbBzz46epm49i0SWvW'
    b'WrVgyGrMzE4+9+OPN48/z+bka8JPlzRwUdNGQsc2jM6seVPvwZg17xB7ZuU0Hv1OrmvC3JZh/9R2LWIBISTVIo1Vz7DdFj4hYb0l'
    b'KPdWvbmtm+asOdebwF1OL0ZSLRShpfdmXZC5d9wBwjOzkaFMM5RZK2iCfCCmCbLq3VkzQxlJodo/5whtvZm2Cf/MMNKFpGIFNrHv'
    b'WDCYDXkhDoHQ1sxsIbP2qjlvkO4qn+wtpKFad2CR3szsviOEagGetTLzRULJhxWgBjp6b65bpMMtAy8UsNboEt4yHKd+FBIWKKk7'
    b'1cg4SDSycoMlU6WDCK/xUzYHn5lE4+WchakxjpmbspcDhm84lXsYIb5HFKCh8gnGOHCT5DV3zmAqQAsUvgJ5ziHhMggkcsrO0pei'
    b'MAWCgM4xxISYpcs45EgIWJf5hk31smTdTdM4+Qu4fu1NhW9Z2EQ5+14UK2Lq4ERbDUnkZRsTJsQ+SxSximQ5YekL8O6PlilTTjTy'
    b'JjyHU2Wlqt/PuQ/rKCfsvMrxwh8Dw0IqihFDu1j57PTF6KxP0bMt2Iotqnl+EPRpGIWMahCJohPWp+NlHAOXL0VBFFONCrB+6k/S'
    b'Ge2bRsvOYYEfsrGLrhRHy3BCKwNvR35YGnFj39Vn/mTCAJrGS7aWsgGnhrtYsHCiSHYXLqykXUz6IsQMQLghuXdPRhxjuga1ZCqB'
    b'2ZlGhOBxOAHBlVBEWQlcAegYqBqJHyohqZGeaXSsHqkT0zSalq0CqNVt9izD7jRz2iuii1leEIE9V7Dquoh/4XJeLPTacj5isRIa'
    b'afQj/4xNFEuYLrfSFPSwSBRuBM0D71nGLFlnNuOuDCOO41B/7k4ZzUZy2w8GFK2xffx323+AuP3f9zf3H8L7G3SoDSCgaHTz3h8r'
    b'I6/wkRHO+eI/KyMv0uFQ6H5d8piRH2I0D9kpCL1QCkcm0pM99OKM9YI/mQ1QPscz+Ccaiz798ivIJE+ffEQPJabvKc/hKsbMTRSO'
    b'CP7PAeD/AqANhmqGzkem2YhqLJbJTPGMADOdWuZfauiFOHbPIfFFcwWnakQZhBAycm0PVee2gFTARsDCaTqr06dPLmkBRfdVKPnT'
    b'HwhVBU+VXQfuugCMNFFCjcyjkR8wjfghpGLYuJly9hm7EIv1w7Wm/EzzgaOLQjmCjJpbXFH8umGrB6Faa7YbBfmjZt+yO8PDHQfJ'
    b'h82e3e82bFBAQcDqNjKb7wvj+eC810oijDyGsMBicBKBdjQwuw3NbDaG/YHdgKdWtoZkqawkSTknbMzByZTBmXY+1IT3lJSRxTA2'
    b'ZokzyCWVXGBgAiYyUuSIDOgN1+643hi8+0bP7Fqeh09uq+2xJj51ep0RwIYDvtKQ9HGK3WU9r4HD7fZ4zDBK3ei2xq5n45PdYN0x'
    b'y6dkPGBkD1hKMMQ5jUP8uGU2+We9rmYCZLy+7aegMUeBqKSYVrOOaLVmnZOsmT1VB/PULMgcjoJDels9aB/mNHAdoAMxNct5O55S'
    b'LJct6DqFG/R187CKwCk5g8FZPa01UfP8qaed192a0uzWuzXBsAojwtiDxrCunOn5i1ozmg2YY1mahJlDHSabXQC2q/OqWMNhwcwa'
    b'6gSoff9q9oFhIG50uAC4OvDUbGTM81HFMuutq8Th3LY6qIGmWrCHBJt105ZTyjMqSGanIsiOvYW7Oxmv0skXZ9riHMMP5AxlcabW'
    b'KaF1/nyuqoc7JCYOPaZ1QQi1SMlL2auRBP6YKaaaRSeqVtyC+6TjtFW5dUTIvHsLEyrhNZRDvUB3PZBmGkSnFBe7eTFZUyISN77x'
    b'7ZVDRN53qE1JtHDHfnruUMOy6cHtu6W1r1juGso5oZsXGcdHRrfTR40YZrsOHlbDDcP3lNgqYMyOqap7bJUoQGXSh6S+3mHt/64W'
    b'WfdQgvA7PE471Gw0rtRS7qb0xsQe2xBb+hBvPG/k9egel6bRtXPYxE1mLmYEh0K5QXodg4+dB0BX1ycscM/7Ny9QFzoqgctfb6o1'
    b'W10nh4Dgx4xH7X6ZiTCK526A5RZbQShndF8NhOvheQs00bgqcniOYbbqRrvFdW+atUL9dctUIUg7pu4d7s07Zf50Bj4/mNYgpjRr'
    b'U/jx+KcHnx4Ah/uT3NRxz/xE7Ih8t8RssgT/VpLlXFvw7AhPdbnAwB/WFgOcNdQa5W2z635jPx4HjIzP0E5uqjTQbcbn8s3Etxhf'
    b'uLu17XrV1epdC2Jcx0I0rI6vdFyju6PeLA5kn9dwdJZzcy446V23kGnCSt9DoGm09kh87yTTsO1s1g3W8eBfRSaZwu/emkok3iTc'
    b'vnkhRRMRiKrrWwfT23ez0iIHX1FjsGCS1wHVuuLUkQUFlDl92HENbZZBLIBA7XJYwoYuwak0NnwL93ELhyw9jeITiK4yRR6VoLoA'
    b'0TIm7lAotrWsN7qLvdHNi9M1/Jmt72oLKAVZvGIvJAvYdW+4IErWLn13RyPj+DJJnStKP8mYDZK27LwMlFrf8RV0UXRPH6Nf7bRw'
    b'5GKg22qrtVnVqVt1MWZ20ZXLnuw/34SI1WuMoPTBiDVyXYxd1aAs4nAT4rBZE4TsFsZedI+KgQnawvDDkMU/fuv4DnbIIDR0VXlB'
    b'Kas+1I5al9BWBvVcKAKqHS7Q2/OcKB4pVX9J/HeYA35SVjdg+alzdcOrm2aX8D9Ws42/V1lPK9yI06KZObEKm7vxCWQJWnT3CPWh'
    b'APRv9dqHPpR+Ow0RVDI13jz+5NWDVleDbmbq+M93MfpqYCp4PUIx6laff9jZvuMr1Z0iix4Lg3Ba4yhRXLUWq+ifORSbWgEN9nEV'
    b'XKndt4ymeuWsynjFDXDA6PSNps1NX+64uIIKwzs7USLPkzd6Vs+bTHbzodHBQMIl5eHjytk5MsSpPJhh4DKt0gLdca/BqsVJOWJi'
    b'eG2X0Dsua0OGLqE3e4iOTOQK180GuIvVfsE0TYK/4ihQb3eI3u0em40Wado7g50u/C8LPhrhxiot1M6DNJeyGqAbYmPrXDhg2spD'
    b'82gCDYlXGEBuFG6Bva0CRd2IQeiDKoIfCGvgjEsoHHfCbewuHAbbZOKvYCdg6RPFGAVJspixmFXHBIxWYhs20BwrWbhhQULnK1Ot'
    b'YKAyy4tdzmaVfgbNVsjes0MhRMZTDKoJWYx0oWqlteH/AZUQ0H44reLW5ZMXZjWDECgjL84C5JqCClRSgSBcOTknB2T7wWfbx5dE'
    b'gGlGEPWZkePBShNLFKdUiLF/5Igqe4tBhoCdyF8SjR9u5OY6OCAvQzl3ThZxBO7ACLyk7Ayo8rwEYhFwJZIy7DziCIqnVCMnbAGR'
    b'KSTpDNx/Gf5NQhiegboylk5YbJRscuYomH5Mq+7Xep32AQ8Nc/dMMTXBkjwe0c2KKVNQ2IkjMXiTk/A0NsDwcgYkVQ2fmi09qVkt'
    b'dViZjBvN4RRkf+RqoyGfrvhH9A6eOFO17vIuabSbcb6jBqgcbmIJQWyL/nXpG7T+E8hTOMNfMcLGs4glxI0ZiTwv4S051EAJnoah'
    b'jqGACFN/7AYkGvHFJsKymdGMIomwZLaXQ+Lo1Okcwt/bkEzgQ9fVaiKRLeWuvjJl241GXXF1+IBYbupAoWY0Gh1pgF4dAZbRrisj'
    b'vVfCsG1VLY7ass5Ttpl/uVUIF66ctkTDdFVSWMaBcoMHFtBwvJyrlawD7B2JAgTk6iC3UMM0rI7ah1r9iv4P8WGkbxqmVcpTouNB'
    b'5fLGT3B3tXi8JqL9SsZ1MVWO1nduXnC9Q+8BrTjC8ldzuL5WpJ0k1q6kqPZVtVT5MHbm5yb3Ajc9rnIsogRwcbTb7eQF4kgUhJDW'
    b'80wCzWmrO8GV+4PhtYUcmHHCvOT2LWyL3PiV2J34eJviTxxakpKSM5OnrjML0jIl5+Lt3MKP27eSNFoQ/KPzngQ4cFlnwnOZGBPb'
    b'CTM8z+glRLsHiOYeormLZrIW6/L8XeUUAEKAwhvxaU3u9LpdiAw/Nq2/zfRynTsaDbQUlCrgPmvoCMAq67vfW7BOYvdUGadn1awb'
    b'R1Hq5DdIU5bK66MXz1+dKJSnTN3DQ5n8Bkx5DufgYfpzQM2AYJ6dDZdDobhSgMFS2oUEFPipeIzC18UV8doBKuWZfrhYgpvJqwlk'
    b'uDwq8qaDN8gNzQvxDz6l8LSWKliGBmgML0ii+GV3PFOUc+6fYurg/EhBFAjCE/RVcWPpQaLvV+H8MjIF+BDK6DILczcdz9jEKRYS'
    b'yaiaTEIW8IrC86fLmImigkMzTfKX6h2biP58H1Ft5+rliG4/+f3mv77Z/tu7wNez9z7cvv/Zs/e/oXhst/n3320+/Gb7ySOy/ef3'
    b'No8/f/rlt+Tpk3/afvIu1AaXz34L8MeXzz56gBjPfvkQCgfy9IsngFVNX2NZgAHL8MirH1FEuYsq4oyj4eUyL0f46hnhZ5883Pzr'
    b'/Sr+nKXuTmGGIFpyiDq/1JDc0rrUsbj+yGgV9cxMw/mVNaZQzMyqNRwHZbP5SzZftP3C06T1ZN+nXTXEG8XKan5QXUrgY7Ea7YxE'
    b'y1QMyf1zncn3LM6tmV2R9fP3bz6Vd1jqYXQdPfr0i3e3f/8f5Ok3TzaffoJesfnlu9tPnzz7+DJTddUPpNj5xsFLTlH9idJVm4Da'
    b'/WC4dymCKW1fIUUehrAhpqqIaqR+GjBHQHauUSBx7LhKcj4fRbhtcCyzYH6/vFMtXNED+FGmD3lJJ29f3WAXMdS5lLJOLw6dgGO5'
    b'LLIgLupgOlTSYE45giVB+SqL7F6tV74So5Z1LPjaV+qI8wdmTbOdKJwJVEFGRnq+gBwvRw9HxsRNXXAFvBY+lbHVOclvLa/xkkDu'
    b'PyqbksHJkO87GTTI5svfgwPRHUVDa7IEDZ6gv0IIvXePP0EcPZL9Cc2+pkOrEzHA+uMUAuju3MU1c0fSZ6hsdmhdMCDihgxB20cP'
    b'YG/AWL7GtfJPWDKOfRno5ALq/8cdd53x55Cts0aRN6OFc6GW1UNAKDeUxSLL0E9x/2L0K66eK154vZNrQLo8cTKBni1M7/hJyqCe'
    b'Uug48McnkGXA6/JcfGRwGaLcqUc7Ll0Jon6g7XX2srHXomqPnSxHXLvJThMPXUpSTRV++Ba383eEQrD1G6+8iCepp344gX35xivN'
    b'n/301Tdfff21I0jdURpBFWbw8vbePbPdwOz4599+H/6Mn+XDBKur9ktLiS8LFPEWtwiUPFfe0cuCNRP0CrNSTQq3e1Cw/foyW1DG'
    b'ax6UZbCm1cwzgk1e1SJCQIn4kX9lpdzEY50iG/m8ZKnSDNgUZu0YRwIz88jXK+WilSpj8+V9kh9RPNw+eETVHWcVW5fPq5xc7KKd'
    b'+ckucbJ9cLm9f0n+5xcf5YopSy7ZrNRY2a5xF1puH427culrXbLiILehU//hD8n+Sc0C3FEiFaeqlQWQ+4VgfcViDEB6GKVsT4Rq'
    b'ebP5/Fsev379UOphe/nt5tNLGcye/ebB9v2vNh882HzwmZGd9MivP9KCN0HpV/dhifubr9+tUhKV2ebhw4JSrrv1vp5Qndn5N1T6'
    b'RswWgTtmL838YBKzUOHI+VVKsa9+BInHuQCMCYv72G1olZQH5flaxS/w/C9QSwMEFAAAAAgAAAAhXC3fvsAOCwAAWCUAAAoAAABp'
    b'bmRleC5odG1srVpbbxvHFX43kP+wZV6zomWhQB4oFnkp0D4F6A8ohrtD7sbL3e3sULLeFIcJZMuBJUeyJYd0aUBOokBAaYt2VEBF'
    b'gf6UPHKH/6FnbnvnLciDLXJ3zmXOnPOdy7DxBzuw6F6IDYd2veadBv9jeMjvbNfuBzX+ACO7eccwGl1MkWE5iESYbtd6tG1+Wktf'
    b'+KiLt2s7Lt4NA0JrhhX4FPuwcNe1qbNt4x3Xwqb48onru9RFnhlZyMPbmyUu1MFdbFqBF5AMo4/v/vHup5tqNXWph5uf/cVgw2P2'
    b'8pKNBuz12NiaPdk3/veLwR5esQ8Dg53fTCf7RvzhIP7nI4OdHbCb1426JOVMPNe/bxDsbdciuufhyMEYNHcIbusnG1YU/WlnG3Qj'
    b'rmWGyMdebSlp2wt2FeEOJrZr0eU0IXKJ2UWhoovcjo9WEAXvsCIhmBt/OQkCxnuRq7fWdn3b9TvRckKCqBsA8boCQ4IjOEBBPdee'
    b'kUXckBo2bmNiRMTartmIojoQRgHZ+IITUYy6W7Vmoy7XLiLbcSMubA0y14eP2LfwOkQhCeyeRRNR2iKrqJgcwxf5U1hCK3xLkCA/'
    b'2sVkOUXiWWtRafVMC0VYKdkNbOyZFLXWIMcPQg+5/pq7zBtnDbmpj65zIChU1sn75dLTz/j1QvJGXYJooxXYewpSgYvloSiCiHEp'
    b'5k9kINjuTvaF6/uYiDfwDuk3uwGxu4jc1yH2McUPIN4QcZHpoRaPw0ponJ0fgF5ut6P2HQGURxBkQc+j2HI2Qr8DXDwAW9YfsJc3'
    b'0+vb2en59GbMDkbxk33++f0RcIgoCfxOCX4brSYX06i3+OblmkYdKe19lOysCy4BX/Maxx/6rD8EHU/iy4nasth0bo88eEx+qpAm'
    b'0k1bPUJEkghRB9eas6+/ZY8vZo9vjPjnn+JvbxIlsvzcLl+bZSifNNlwEv/rhv24v4hau2iOQfKwOX03BuMZs9MJ7Ikz+KjEgWN3'
    b'jlo8gOPRVgILmWHPi7DapOPaNvZh36TH19Xdps5zhwP2Ypxaug6U6mOrR2ngGzzDb9fkl5rh2gAkPc8D/8TYN2nQ6XggRIn9R8/F'
    b'1NRrhWTu6hHmVIir02SjPns3kScFpy2WCu+tg/tqf8cEPvGT1ozbBLJ76uVcCy9AthlBDPXAkCSAaqCmvymi7IomO7yYvTgzpHHj'
    b'N7cytV+xs4v48YnBLo7Zq6/jw4P48GJDqZKRBUFzPwqRBTuVllQmykcjPwqTPwKgSp2Q82o4m4IPdzFTFBFVjuZsNhPRmlSQcRST'
    b'IJZEQfokGwdFngbEX/z4TaLMvFMVnsR5goqYtAPSRb6FiyconYf13wJLQ4Zc9gRXFUCwqGvmuAecwujNdPwsqbnyAjIGSl1FfIuw'
    b'SKfCYFD42S7/llqM14LgJQWDKa8ABJq+nRisP5p9NUyPTiwSDN1u2KOYmG0Xe7YIUdCN/Rso353FP1zF705BvgcaZFcLHBdP4YPg'
    b'lefcZB9OeAzG40t2OMwyiELPpcvIE9fwtFoll8qyFOWQOANvJc4C0cwc/xK6ZfjLumkp/7mgItebLRzRajhRyMHPanZ6KUr194Pp'
    b'9cj47POSkyyRwhXddfYWwZaDojAIeyGUXNBuBB2dLJQXgeExdQLbVG8hKkZsdGpMf7mdvh2X9AHskI6JQjNVwQ8oLkKXghewH5Bo'
    b'P1euXeHomWg1Rf7SWxJIw6uJQqKUsJCL4Vol3sChQ71YiBYZnJCcFJ/ZkyPYNRueGbPhUfxDv1YAMK2qrkqsgGBTPcyCUrZyUcaR'
    b'ZY1Cz3tNKTC+7ivdIfjvNRuhinaH940gO8zLz29KVlgSNKXR4bPnRoXqZ/b00XS8b4CXz44HtSyrRY6luCMLyglk7WUkaPATC8AD'
    b'khVCqPSGBF0rvIyzVY0sj4HT2flp/LRfBt6V9AO4tUSgzlcws6SgoYRoA0igGMcPtmvm5ioKx+P9364wKIM8b762+v3voeqrq9lZ'
    b'nw1++o2qtjfnq9ne/F1U/POmAQDP/nPCnk+qtCx4f/FrIRQ021Rr2X5kwsHDdmuv7N3VoatWQT8cQDC2sqJ8Ub6J6j7BQvUK2iIx'
    b'1El9UpdsCgSrdqFRLgN/NqbI9SRkpM0CiHiQdFV6/zoXircas5K3OpPJtykii0UleEGRa+OCBaQqmRlFBRxJLBQl43qQZLCvvmR9'
    b'SPHXE6juCuxTN+UybBcKCbRndggKnVrBc4uumiq0XVME1d4oXoqF1RiWghSkw5v41dnsZE70V2urDb+6upqiWl/lBJUKVwVhc3Z2'
    b'Gz89nz1/FI+ueJ0xve6zh2NeolUDQ9EnypGWNdnSYCueWqLb3fJhO1tlMaq/gAy51Swq0kJygFPWePkmcnZceRfJaWa2kWuiyruB'
    b'E2z3RAxmt1JczCMFF9fzZxXKlDgWmHF2Ys7SoAT+wd86/486BrgZ90IrgECWHYmaCcMKZ94K9vx49uxArqhzjnWqR+FFqXKsU3zO'
    b'35AsdwKlGG9h2WiQl2/LaAh61ArE/DtMZyzpIEXgqJ5lQ0Y+fJ9gq9hnkUvbX8oF+uYCF77T9XaStVNZh/k7kXRVOpTtMX8nmkvZ'
    b'HpU7gadVhwWPudOVHheCh6epnodqKv/psYZ8apKedHOpg9SyuCbqtSLw3p6snTNDsuWx3KiLLDW/MMgV7YV2Y1H3IVv5lToP3i+P'
    b'TqGxZ4Pb+PXAgB4OXEl1+UVEyOV4KYQHL+AJHOyc6sP1oemOcqG9Ql8xvX7P+7ZEO9VXgIcOxGBgNAAfYcN+Oi6C/i5+eAZN+wmf'
    b'IrHv99mPX7IXV2qGIJaOT6b/PYH8DGmavTzZSPuS6u5Ea4i6oYdVcgpIVKwc1MwgqxhYsT/rj3N9vuTSdr2FE4g8T8lMjj8qmLn2'
    b'UkaZPC7HboIydQridhHZM1sQj/nE3kwNe1NqnKu9OSmhPHDqinxW/Jor0SCcoGWI6FxH0U5tIWLXsm7OvUc+lH7t7vBpVuC5tJhQ'
    b'cjEOOBQi4Ceslp3RcgamHVA5jy2N7vT8Kx0EJOyde9LQnAEvlmWKvFeRvpWoDup15Hw4oQMH8aRkValTh+DICTzbFNcDslifUxUo'
    b'tkTPOgsJ5ogdnBXALNWX121L8Gu+CDlw4GNNdrE/T0Syk0ViFoYi1LHUkYcNKLGV5CtxKTx9t88eXsnyKsyGSdq3QLxnAoLgHYy8'
    b'YkFbOeOSvNWUWpX4SVCkji/lCS0XNygF5M9NT+fjenIFtwqw564rKoE8HSmllxyFQbdomCJZzaEIm3gHtOYj6MxWol6XY0geAflE'
    b'SA7dEmvpdRnK/BgKSlLLMVuBON4108X4nA31zwI+MeLjIxWuYgYmnDM7mZKSxJyvuSwLpOu7KKzAtNxx5aiExSTgp/Nu+R1agqAX'
    b'FjKxRPv458v49VBlkLK8HCKKu2qzBbVblFwpltcJPZTBKpJVNrGIpZVpJScYdWTsZ4JJUAIiF24A2XDCRn0lqZhifv3mKA2iIi+/'
    b'dP8ZQ7QPn8zl9SzlteQ4Bf9kLrGw5lIRsDw2+U3f3LjUUKAVSH9lYKobQqVxhn962+UH6tYZjCl+BzOcQD4SVQ58eXk5Oz2LRxfx'
    b'5cT4K9pBfxNrxdvbQVLpJDw4w3YAnk90uT3/Wpg32VWXzhrgkdzMHnVgI3aw6/MSI/ltSWfr7/hBiKHCwD7dCPeKt+mGpqhYm9wL'
    b'fi6YG/zoX06gPo2/Gxi/fvMdvxht1NU+7jTq/E4S/sqpv67vM/cAlaMz/j75dUHa00oSzlX0FYAb/GdUH935P1BLAwQUAAAACAAA'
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
    b'LsNeKS2s239QSwMEFAAAAAgAAAAhXIlZqN2cCwAAFigAAAgAAABsaW5lLmNzc61a25KjOBJ9r69g29ER5VnjQdyMcezEROxnTPSD'
    b'AKnMNAYH4LoM4X/fTAmBELjs2pmHrrYFykzl9WTKq3NdZZe0zavSLvKSdU+WZdtFabPshcUrN/Q83zuIlTM9szpeOQkhJJNLefkz'
    b'XjHOA87lQlPxNl7RMAnSSK68VFUWr8KMhSyQKwmFBc4TP8oOwC2tiqqOX2n9rEiuD2eaZXn5YidV21anmLjn96fr0xbJ1XnWZXlz'
    b'LuhHjF8O+Mdu2QlWWmYDtcupbOJTXp7o+7OzcbdhwOu11S+4TnB+32wjXDu80HPsHJKqzuBg5PxuNVWRZ9YgC+pg3T+3a5rll0bI'
    b'cqheWc2L6i0+5lnGSila09IX1gEf+y3P2iNSpunPl7q6lFmMu2kB4sP/rGyfWVHk54ZZtLVC97vlO983K+KDugMLPzqUBK4rl50d'
    b'qNy3IvJ9fVhQlmReXdrzpb3FHS1L65E78YKMvQBHh1A3AhZ7sGlqRe73Qfex68NBlaZ5wd4P+MfO8poJd4mlqpV6CgaWv6VDTUH2'
    b'kdFssxX+VLJi/HrMm7aqP8RCN+FLi/wFzgo2buIUxGf14c9L0+b8A8wNX8s2bs40ZXbC2jfGSmFXtJPJthvO5oGgLniC5VyfVkYI'
    b'WEd3M1/zuhOtX/ISFLtohAUqHQfp7Cb/i8VpQU9ncD7wPXdLXt82HnxcH8QLbyx/ObZxuHMOuBEkFd/J1nUPBWvhuDYeD+W2t04Q'
    b'sNMSN0/jRnZgugntwFkg5QtSqKKUnpHUoPakqNKfB3lgFYRBTzMOHMciYOlfydbr7Xyqymrz36oE29Nmg9+EQZS/rhKfuoyYIugS'
    b'gJHaSzMIkJdCFbfMjwaOQB5lT2FJxSx10zTbHTR1uKY6XEfnauWdjBlUW699/DgN/MD5rofUapdGnBLNxf7IaEttFB9E+s+3tr6w'
    b'bz+sCRt9f+gxwhJg8m43R5pBMnEsx9rDSVZhwHye7Pcz4nnTXJgifY9fZ/gp5N3136NonIBzGu5mJ4jwBJzv3dCPIsnvRNMj1pap'
    b'e0mdEwf02iudXtrqMIQZz4siLquSHZq2rn4y4eh/VvBM8NdXwX/louRHy7ICgcGjrZa9t510Wx/c1kO3tRpaNnbD6pxLJivmsT0P'
    b'eooxZl9CEsVAyukJd8vBiWS5kA8t3N8rFdIe69oaaPOqPsXiE9ak5xCi3ibbACNerOYifw6vWltv31jpJclTSGF/5ax+3robqFub'
    b'rbchus3ivHnujXSkDdjN+fZjM1kg5oL77cfa+lw+G6MZ8hL4vGKW1uytuyGr21xNnx94W8Zug1MgNeEOjFL6mrcfIv/XrMnLrsLc'
    b'0H7EWxLpuuqXrS0Jm3nITdkLQpvbOrutIinNIIMKbkg/ULobKC3n4ZmjvCOj4Pt1DV7tW7vosXSwRBAgyYGW+Um4bTy8ZUGSbSxZ'
    b'v6285HkJiVAZier6cm9YxRusor/umtzgqbUNGovBJihpCCgkm7bOT+OxbylfcRFvTyhnrMgBLgFxfzgIlJTjbVVxWjSoq19GQuKh'
    b'yEIsPtNLw7J/5adzVbe0BDF//8k+eE1PDBgMDDvn+2jJw5I3+j444oaEAHTWFiigYM/b3frqRnc37nYYMETfGK2vgXtvYxAJjsh3'
    b'2LhfX/fBvY0738eNjjfdiMlTc8nFnYHcSaY7TaVJb+vaqtP8uuK8YW1sR+78ffQmQKcTCbYkuAb6dz+8amZu7sI6lfsFNhuqO1YV'
    b'1LUqyKoruA82GwuwRnmXLcIJAZngORhAB9FGDcX+Zv0ZtAgCE8V5h7cjcBOoh0E9e6vpeSYirLfPMYCn1oZSWWTrOKYcROsUwP32'
    b'TRVJgorQqjA0aG7gD7IrDWKpA735ExSMFXypCIcj8AkHPWsKXu2CyN+nC4hIsMUiPeGyTS91DWL3EGRFA2gS99eFNwxIsYvYjlPF'
    b'p989LM5xxo5ke86jtK8moKy6Ku77mehk0BAx/pnBSYJ4EvsfCxF7f7IzY9lX8Ck61APeo1G3GlZAbyXhSugouLJ1H0PZ0xZarEGY'
    b'HtmJxRmtf06cRjZ+C4b2Uj8JmGloOAoGRe8iXqjpCrWEugN7NiDEGfAZaGB+qphX6aWxX/MmTwrWQXlBDcau5mMO9NLpoX9i98nH'
    b'UyrKyyxPKbSIzbT/V62gNAADYCgNoiJHpZZRfh+NKpACTgwg8tgSVP60gQicKYE/5CDgxyDaGBLKKa3kAmmr7BbM0Pt5lrKQk68Y'
    b'RRkBY4GYVoqU0PIMCGCN/tJsihaNaMgfH3H4AXqmYMZschrX93xfRrm56e8a36AnxgeANGj9MZGAJiyBTNHrE7SbAs6ZJhP5yj2q'
    b'8pQT2lnKKedLp9P2TetNnyUm7Y47tQqZnVCCIexi0vbHop45TwMaqlP6rhuQvXFK+cojlBdOyjlz0nTppAMFwNis/dGPROTsB5u3'
    b'ZY8BdchD9MJF3h46rEk+chLiEW4cwo28nU+VU2aM00vRg9JxdvQbanw2QBKrnRHBt7MxrOWAJO3ycoKuMI1bmlwKWuP3vt2AAwPz'
    b'bhiAyIEOZpKNvw1e3zY7BFiQrB3/XraeD2J2ATupyo1qhOqmRbfdVmdRkpTFI7InlOpzP2kX+JxWJ4YAOi/GZgjkFvrBVSu5PRVY'
    b'JHWmTTMnhatzUjjqndCyzuPQ7B+0RU98cMYeSgzu2ONDMU2YZrxAdU5VzZS/qF1Ky9fZG79l+es/MJH0HwAEQzqYCGA1J1oUi+BD'
    b'EV4COSNZZ+lYkuow/BIFog9AoQtIztgEQAVfUX/vpHRRsteXR8c678oOIULY3jEkSnVU4rig5I/M9wmvLfinyCBOQzrmAT4b6N9p'
    b'I0Y06Mk5sSbh5x6RQEeMFlqCmYgsd2POH6j9Gyk+MkofsoJ8ixi0pFFFkKZHWkKWbHrveRiLKkrJlErSJz/XEdD4/8WlyxPtR0P/'
    b'VEF3D4R41c2vJqaaRqvtlyNDj/jh2CNpayweChuFjgGlruYWoeNpJC9GuyonNGs603kHj0M85xqN3uwOx5V3OA7Hq6L+DidZf/U6'
    b'a2hwlKEfib6anRltn/3NcM0GsbheH8xUOiEsgmbs6fGQX7g80qnEPK9Vp9xN4sGZUJQg3YiDO3ccU26jK8hrD/cr1x5GrOlgaWDU'
    b'1rDhdgbFrCm/uo4zNuliPNJ7T9A7jzkuh745yCLGp2Nssg0/GZxPlFy2R6ni5yrL1tYoraKfJHuFiMUD8YpKfsNbHvXDIJpKsY3m'
    b'41PX8qQQk4tAFSLYZhIZ0VftpS84a2g6q7glnMbYYqg8GkrRrYvhXlb8CLK1H4a5h6gPjcmOuGlPH0FOKqlAaR4vOTG05dzsgVtc'
    b'VIZ7Qxni4n99HVlM4k8by+QldAXgjK4YzQT7vUKpcpsCoQ9tZ+k+20UaU62yqQUD499KuY9jfEG2L3TQ41tokgfiXW4HLadF1Vxq'
    b'JoQs8lPePlJ1TYyqAhufjdhIJ4ftHdnz69PvJ5bl9HnMEhFmiXU3/FLi3o8jtF9GkB02M9udz3tb9z8p0Idi1yd1G2jeqIuRGarL'
    b'ciaN4/gC6b1R/NFGgd04spw++HwwOuwSPC13EO5WucFCt6AxMDNqTO59RGfE0M+k4DyEP78Ab+V3W6QqE+aDluq2P/TYD0vx5b6Y'
    b'/GqTq9a+Tp5J1jUEnjteuuo9Z9ibY2jmbmz3Zh2MNe+yTLHG7f4Mjy23Gfr0rjd13y/otF3tWL/6vcKgJHHzjmHIu7rTztG9yNH6'
    b'Ux1hK6RsvC2l07Dq7PC9ELs+wvWK9mkR84wi1rOScHIINX9AB1Knqv0bIN6nPFyzUIIupQeSxSAzgMIXAFmiZW9Xi2BjYmqkS91u'
    b'eLTJ0DOYpxCjREgR+h+8GD2y5L/084H+JYQfT0MWOdeMs7oB9WeXlGVgcVFS5dd1N/uRzi/z3xX9ovLZeGeKGG683dRvwadP7tz3'
    b'Tu5tl28VwzDCu0FM29O7wf8BUEsDBBQAAAAIAAAAIVw+o9K1+gMAAG4JAAAMAAAAcGFpci1tYXAuY3NzfVXbjoM2EH3fr0CKIiXt'
    b'OuK6EKNKlfoZVR8MHoi7gJFtkmxR/r1jLgkhaR9CsBmP53LOmUPLhCINmItU305PSAWFIaL5ppssO7KiSAlRojxNe3EMMe7lspKK'
    b'boAXIa4ugpsT9Vx3mwotK2aEbOj4BrePw3DDCRgXTamdngvdVuyHlkrw1D6Igbq1tgTddnWjaeBtnSDBn7dNa6ZK0VDXcZ1je00N'
    b'XA1hlSgbmkNjQKWFbAzR4h+gXoAGw/ICNmT6FblpBQatiG5ZjvfTg+tFUL9EhZ8bWgilDclPouJOP6Z4Zmr3qMn+9u5Yxd6fupdt'
    b'P1+XAZq0UouhQgpsqc6QnsZoc1blOy9pr86vzuhhOKTkRe9/CaL2uk9r0ZDJ2nddzLZm13kjsCapPIMqKnmhJ8E5NGnG8u9Sya7h'
    b'VGHQrCKl/cfS7aCqRKvBYcaJ3K39fW68CN0cA/fTKNZgdgoNnSjZ7tNMKo51NLKlHoaI3RXc2XiZfwzYMj99Lhc5sgwNOwOpaDQY'
    b'6i6xMsVt32cHwEtw+kJUFW1kA6k2Sn4DmQ4dgigd4hp9S9tS8+McfP25NLQbU6MGtIxORwu6YWHiA5++i5qVsDIII54U/txpYZx+'
    b'uoge4nm7FlrPJwhn+sSUQkgHh8gJ07t5EC7zmt7q9sS00A+v3nOW/iG4PZu+pIL1QUhTrmRL8GouLztLD0S/s0nCL4/n+7cultn+'
    b'n4/Az2Ke3FErO5PLGj7HVask73LzrsdDbwqpajq8WUrviIWVfcwIWqIngDD/imZoWVx2mn7NJEYOCIb/TVeDEjk1LOsqpuxar2Jz'
    b'+gXON27m+b6bzkJTVHBNB8kgAqVGz8Lxd6eNKH5QdXDZmHm7ZC2NMYaWcUtyG4/jeXNQD6GpRAMz9yw01yEJpx87amk52dnX52yx'
    b'MkuO5p2ylPvDyghaXqfeDPJnlWH5fb5wQMa9EFarqBcdom36VsLm+ycJj45hGB+f6DC5Gj0l4drTQ9ZWrvw4ymN3VYaD0ANb4C6O'
    b'myzICj4z6dUM6/aClOeyPMq1UKlltax2zHHc8TqkY8s9NzayjU2mxlLRnBBlZtll/6XL/vN4cd0UI9OYVCvFAJ4lDD3PY34+z0ru'
    b'8hwgvaCiwDCNAMO8KNauAv3Toh4XYIvxm1Ed/PXMPHqyGr/aK2TeaXIWWmTVig1e4WdhuOoVixkAn2IbYlqjzULe2cR+nHEeJLeP'
    b'32vA8bGzA2eCdYIDaN8/T8T+uXy3FUsXXy2jLNXCBdWilxNi4lD44FB4N3pI0aKjx2emendrHE79Yn568YKX4+j1/2P0oo/97V4B'
    b'bE0BShMFeDlwUstpmtvlXA8rsv1iVg2IvH38C1BLAwQUAAAACAAAACFc8Srr3SYFAAAkDgAACwAAAHBhaXItbWFwLmpznVfNbttG'
    b'EL7nKRaLFiBripLtunFtKEYSOL0kRhD3YggCvCZX5MIUl+CuJAuGgF4KpCly6TlFewjQopf2ULQ+93Fq+x06s1yKFCXLRn0wqZ1v'
    b'fjjzzeyu47ik+4RcPiKEjhQnSuci0HQffgcyVZqocXR0TLqExlpne+32ZDLxJ9u+zKP2VqfTaYMc0AAfjNJAC5mSnKchz51YKu2R'
    b'LJfhKNDKI4onPNA8nK+9ZGc88YhMj43ENUGUbqOcZTG4DWUwGvJU+0HOmeaHCcdfDg3FmLr7RsFA/SBhSh2xIcdYMybyVsr1RObn'
    b'tI5SeppwX3H9OpcZz/XUoa2WQedyomgVr5/wNNKxdVHEFHMWijRSDwurRK+IrBTZ0AYyJ07hIsGcEDkgPXr77fubdx9v312R699+'
    b'vX5/BcHRm+8/3vz8gVz/9fb6p+8IvN7+8Nas//jn9e9XN798U2L7ZTbL2LXQCV8TuMpYWkZOCrSv+YV+LlMNANA0oZWA+cexLINy'
    b'O0bBqs9qKTvj4cOyBcAViYJVWq9AELNc32nw6NgxbIWEICvL2qEOlvypBm6fjTR36FjwyTN5ganrkA7ZBCKbf+t0spwrno/5U5UB'
    b'W98w4DrqpzLl69RYLlgrFmHIU4TrfFTBzTcJ6JaLr+UJfJbAVnQE2SD+jkvaTTKSz0yQdWUlQo6asdCoi48DsvW4Q/bI4+0FZMZ0'
    b'jMxN+YS8YpljY5h3LYPHGHLpiLDiTo2ZvXM+9UgiUq76SFBjr0KSQuSDxiELYgfFGBE+i8K+FEr7WkZRgsnE6vJhFjMlsO3AOOl2'
    b'IQOhOyfhrMameZgQTArpd6BdPSI8k4Am1xM+QJKgyBil6MFkiDyTMuEsRfUeyvtzb4XqBRId1Q/I5s4OZHH38x1woqGuJ9bkiQOm'
    b'XI9MsWC2do5o2Ck+/36eIq5qO5OsRfqEEPrpK/LJ5cUM/hWBzMhzeLdhbm9isb/4slOTe3XxLop3t1A8BckOUB3fTtd5NQVDz0Wd'
    b'wohXFova4WwwAgrmiyUxZBEv1tBZwUU78ISucEMBttf7H0OJJTgeDODFdllLBQw4FrVgi5LnvMpa0XV2EKGxuSTnepSnxkF9NM3b'
    b'qiSrZZNbElZhOLjoC9iuek3OAZ+g/kurMMv6bm2c2YhMeO7SpDfsNIMeEw3K/ZVth1lEFM4NjwxYoni/3nXWmGZ69MB9Cf8K/MLA'
    b'LUotRzqQQ6x2vXsWq24xzcKXy7XaG4hQpuIwyWenSxEU+7GW2UJztTc7G/RTut/4ylDePfsdKrAoxf553zaHxRul64whx9KonjJj'
    b'ubElTqD/gSRvvtp+kcDTZsCca1TP5kBnJguDlPbr3wPuG8YqVopEw/kpRzbO55WdVqYimCK7JWzQf//4QJfSaqkHCbMpsV/s7teZ'
    b'WYBXztvVLSLmZ8XapJNibSahobWsHS0M3tfTzOzyVrooXD4H2HAauDp5apO4wR6LXd6UcUNHWnrkGARpZBvepLg8rLqNuW6Sqbrr'
    b'Cn+vX2ODLh6DrW93g5J//ibV0Y9uFB57KFcHyKY9w6UCWJ37FoDjGrCZeDyodYv36K7YmjqreLoQ9iKeheHhGMC44/MUqEyHEu4W'
    b'sMJz6jlu98n8sGH1H2YAOmHMGwaWC3WXiQEQVP1P92fJqBn5wx0HiQjOC+3yrrPkuNaVxkx5lLbPZa/1S41VLM/kHlorLyFwCfNz'
    b'niUs4M9jkYRwOXOMlgFgs1dcfg2tBkfD7mVxg5vtP5q5eE78D1BLAwQUAAAACAAAACFcbLZmRyQMAABdLwAAEAAAAHByZXNlbnRh'
    b'dGlvbi5jc3OtWtuO2zwOvp+n8P6DAhMgTn2Ic3CAYoF9jB+9UGwl0daxvT7MTDeYd1/qYFuU5Eza7kWnSSxRFPWR/Ej5+dQXRZs1'
    b'lJZ+V53PBfVuOWvrgvxMWVmwkvqngr4fSMHOpc86em3TjJYdbQ7/7tuOnX76WQVfy274+UzqdFO/H94uMNpva5LRtKzeGlIfrqz0'
    b'L5SdL10aB/X7x9OztXqaHumpakCLQexffx3eWN5d0jAGqWp6GMHnI8l+nJuqL/OUK0oa/9yQnMGkl6xvGvj/X1VRNUv9y8Ir6Knz'
    b'uqr+mtTvXriCv8vfmS1mer84u+HK//7i0/TfWl3ofqy6rrr+weaVgD/Y/5+ogCSMOmhQ8BtaU9IB5NSnj6d/XmnOyMuVvPsSSds1'
    b'oG9xW7WAUFaWtLnVFXxmVZk2tCAde6UfNjSnQeTYVkXf0QMcRbqH5YVWaXA4AWb9lv2XpmEIP2t4j7hL1CTPWXlOAbzeFvDPHYB1'
    b'fk3OtJncTvjbjHM53JD7W7jmq5HmzMo08AKPL5Zxg6XPeZxnlOqaxdLzxoWPPRiz9G5cW2mfeONQ/lg1OW1S2JcHu2e59xyv15vk'
    b'qLvhcxiGx2ivxvr8PPs2XU/aHDeUnNYHEVcGV9Z1SwzdIHwgzcJoB8I6+t75whSDEYSIV9IwAv+X/ZU2LEs7cuwLwBV8bz+e/s5J'
    b'R/wWNKd+dWXd98niZVXSf7BrXTUdzP94WjXn2AclvAkhy+m3U0OuEJ+kQqDaS7jdAJ6WGSmylzAIvni+lxXkWr9E/Of1Knp9W27B'
    b'hIvFwilbblCZQ86MYZvLZLV+vSwTABia9wbGhbP+4d0mw8lZ3HzLEGa9LaOQz3JMYtfzoHu0nQIq/6wvojapKRboj18ZfYMHhMPZ'
    b'uw24llqsuRKgOI/RCwAj908bt5q0S2hvJQKULuPVFuRwNC5GdOtaXCs4SzjldlIBtv3hGqCDfM4l99gE3PWaqgDhcm1fRp2UW407'
    b'3Vp5sWtKSwuadUvHE5ciu0kR/1hU2Q+ujib3VFUdh8mg7IZHTvjHEyIOOQhfGeRRvwU9mFhQboKHrK22cWnunQBOwk+NW9vjf/UT'
    b'ihxgAynLSEA0SgyI4qVX6oMAzLecvaYn1rSdn11YkRtxTwfKkYAZIVLIEBfwzcIQn1OJlP9BK2pLeLW+2UDHA+0gMPisPFWjMcGI'
    b'3m4Kn/xUEchq2gAhuZIyo35OO8IK78YVUlYIhOW23OXWhhXUanISBLSSqqkYNc9qnIbTCTjP0pTC3xCQMV7WTomQUOuL37GuoJpE'
    b'gOKpb7mxxBMT3oYobTQ5wugul4G06rusutLvpiaxUxNuQYjFCIVrDfXqu40huehNJRTOJoczi5Cn66M7AYLu4t2GFLN1ic5oUThC'
    b'r4o8MY88/EQNz8RO9vzKhG2uBLb5jsLlECM0JdkVkpovVh/hJ1hQYBgNwlYBvLt6g0A8Igd77F7hDrxPxFkFx1g4Jc84QnnPhBqW'
    b'nJHaPP7YyAMF+HxOW5GJ05ScRCDSTjGyxgvUjbZXeq2FYtyo0caMFlwRQfl9v2qOwwyZzPYyKO0Dew4PD177ejaX2gkT8GmxY6WC'
    b'nmmZtzcdeTE6JRj0SpucZcAkIO6qzQrMIYYX3TUt+EfddyjM7z8J88LYP6/HqrjZiFyveE7lvGCh6iH3QxS6Gsq3wQEKARY0up0b'
    b'lvsQXCHgQnEGpKy/li0nMUCOX4JleAKKrb6F+4gbMvqyEEg2kiMrYXetluC6pu8uAKgmX1oK2D9XeQ8/H5vqrUXcCvwouwAUYbwT'
    b'7xIM5qkCeDLSdt7E0NsOWHx2sIMtUgny2nC6WxH2XdsZs4lEAM8Vurwz6c8USfFMZLSgfwHBiYvk/Auf7kbgXBCm0MSrtPI3K4H+'
    b'Qs5EcU8qIslJ1bQ3PecJ+jM/1ivIkRY3kYFz1kiFUjhAF7e7I8ZMcPYI+emXCNKzoPWwITe+ZSH4sl4ioEtcy0PYCnTxsGmhS4r2'
    b'eYVTe5dYy3cyYEYjd9AyqB4ncA5Q4sBwg/UV4wcNVpsIYLATtFkeoMxzuF5aRZFTnifQYgTDSGxsz9FlRgdtpjjbpfORimNG3HMO'
    b'ba+kKPSRBvwYgf9Lbrt2pEGupzcXN42TYQ8e2tqOp7rI9JtRlifZV6unrMRcl77CHoDfzXDk4fvMXtILaV/UMn9XNS2/L/TnUF12'
    b'L44xC1R+6mAmJSl+tqwVNbCY+QzhjY5qDouolDMMX94V4bDJKAdJF/oOj2Z1dCg0juVOeHB7IvidF66C5DT2Ca1o6ZD8re2vcDQ/'
    b'pXtLWWn41Q8PWd+0VZPWFTNqSpcYnF6QLKkugDiNvq5dtaZb3okV3RAbkMBolKHCIwS1UwrE41ORRm7EUlGtyWfXl6qrlq4fRaKx'
    b'yO1elCuyzgtkWf2OR4SiookiQSzNfCTE8yRkLtmz3OCR2MnEoIa2fdEh5hvcwQnpYRfwwehdjbza1EuKbyFG6zEIBRlpcgn/+1xo'
    b'y60QB19GOiRzhosK1YQ1/pHmRuRNhATBywLB2rTDCGNknmeJyyupb2ZBpLEcDWsqi6Ia1mD6CkeC+0H2MLMWKnELwGfHSxN+tLjL'
    b'EBu8qOC1DhTuINFINBPB3wYTSeX9MNdSI/eQdOmg9W+AimBCDnOG9sltuF1A5ZNBo7XxNt3gCtSU5p/QjKEtYMhtOFREVaArzBXw'
    b'1qbOKnMOA/fKnKY1RC16YS1wn59GefwxP5IXPjfNeeONrStyt6HQGQJTZJQzqprYiGqCl5VJgDuIpgZLw+A9j8DmBsxTEYM8hFsT'
    b'XSKniQ6NrqlnArYBqI4gSuQQjIrQAtGFlFBJt3et3DUkG7EdysbQaOUosPakrCFdB6kTmaKBNFdaXcNZt31qkESzomr7hmIDF+zK'
    b'OkzYA4MXxolVnlpXHxDe5d2HKyR6n8REzrhgFa1IlFERs6krYeV9QeEuEGx3hyWt+PeP+fuaJ89zdM8RwBN8cRGj43Vc6Yw41UXz'
    b'DZTk1SP3ggOeovfDZ9GNghgOcWO8Mpn4+GD1n55RoAUy8JskW9fFrvr1alHPKKpuvl81RUbVhBdT5z0RRVGeYUCQsn2zQ4NjCJTa'
    b'GNHrBK12l3UaCz9A2PSyHq/zUDlpGcYoigT3zj8TBlOxRR8rvOV0VHuLEZBcm866FNDlDx06s2s20pVot8ORX/XnVHtOBBBD5cfb'
    b'/Rq0P21uyBPFrulqqVtlmmMGTyjezYyXeChEWX5GslwaiIp1bbhYzs+QKd+e8ujZP6jB5+vhss1YwuZ6wnQ7M1+5id5a1Ad7ce2T'
    b'WBSBq697uoiUH0/3q540VRXpcN09hRP1Q2s1LpR3IZM5zmpumlb1z0ydS4bi0JxSP6uztUA3V1f/3xBgrjDk1CmhbQUR8EiZey/T'
    b'Bfs+sVOt1uvQr76Gnpm6M7TywmAFo50z9m0u8sZMvysX9xa7e8KcN5F72fFPRPByzR6sbs3cyOuSURmDUSXRrCKqJeGQGY/748Xn'
    b'/FYUOtBtihTBO8KyZycbW4gSKeUS7fiqhr82Q0RiKOCXNiM1NQ7RYgUKrSII/yL6/0Su1q1/tF9kLikiiMzkWizGrySgC+AZ4qgT'
    b'RUzWkaxLqJ1xZOVTlPzM0Hf/Ts+q9p9mw9yMmQdj/uIBatFAun2SaMFAA9lAvO9Tm/tgmdkR6qs/ggVFu2Kziy+f+zwwRZLLP7Ii'
    b'7+Sb7UTD06Rp1pFpA5zCzM7y7MCxi4lvMjby3K0j2QT4SPT4bB9UYCn5VjU/xNuXDxl3qMx4Sl9Gjr4XmsV7k6noz41NuuGNGNHN'
    b'0WmpZKTmdevTTPGE31PIxW2eds04vRqGD29W3m1s7IaH2UsznTk7abbAlnm2o3rTGhFeA7+uclBln9Zedor7phH+I2lZK5po1huB'
    b'4mz9I+3eoJ4d7Svf2bWBOElXFeTYnzZqBdecoVdmdhe0BUitKhYeoUSDzCpRZw+RWy4erWMYTfOucE7M0A6dnCcyCn/0QqE2LhDL'
    b'4XcQzWVGR/q24jJE6Daa/RPIvq7nA8BsBfxQnLBC2+NFl1VRmVKG92Z0NmP0z1wv2KA1lOGTL59NKvnFOp/yEi/UrDi0Z8nXc4w3'
    b'ag2YGygcir0jkReSBmAFxEzPsF++mgpKtcrGvYq7COXvSMsbgo+n/wFQSwMEFAAAAAgAAAAhXMsQoZQRDAAApyAAAA8AAABwcmVz'
    b'ZW50YXRpb24uanOdWf9v28YV/73A/oczCxhkTTE2gq2NVNpIiwQrtqxFUmDYDP9wJk/SzRSpkUfbqiUgGJwhSFIgK5IuLewiXbOt'
    b'G/ZD1mSFB/Sv2Y8R/T/0vbsjeZRkO9gPcaS7d+/e9/d5J9t2iL9ODt4gxMozRjKR8kBYHfgeJHEmSJgEPvzLBywWXvnhWsTwP5ds'
    b'50IkcU3QY+Xee6MPQtvq5lGUBSljcUskvV7ELMdFxiJNouzsY0ARcsFBAMtBUXiX2EvqLjIek6WSg0NSJvI0rsWluUgGVPDAh79B'
    b'/wYLObUte8Dj1h4PRb99ZXV1uO8QGodErvYZ7/VF+6fGcpJykITi/e0IVrKADpmjJNFG4dkwoqProF3zHr3RGiQha9fK68MRE6RL'
    b'o2ibBjs+fMiYS7Kgz8I8YmG5wOOQ7furLhmmbJcnefYR7THfssBueZqCYP7mlksGNN2BM5tbtVAx3OlnLGKBSFJ/vTLu73OWjm7p'
    b'dbskMLQZwgVp7QyQmAqm/WFbId8F6RWRx0Pf6nLRkt+sjlrs8zBksS/SnOmVjImrAiIJXMZsCzzFLNfqpUk+BFaLSGjKaSui2ywC'
    b'wtMvHk3/8ZJM739bHB1Ovz4i0xcvX508Nx2AtjlTYhUoEGkx2xcXUwkuInYmWTaksboZ7/TEaMh85Ks+lVw6ahPW34fQRCdZ//vj'
    b'Q6ujKJvLn2nqcyxQHL8snh4SZQi4XbI5h356/1lx/KCmlyotPMB30RXDJOKCabWkO+hwyOLQRsGUQaTxnE6ZaR7tCpbaktjwQ59m'
    b'16so923HX38vAW/T2K7sWWeBtilmcLW7x7Z3uLi+kKZOMk8mGcvgZri6m8cBJieh8N8u+4jGDKoYljCi6wE5I/itN/eSdAdcGjCy'
    b'TjzUBkI5Zu04EfamiuMtnawT86aUgTFvQM5l1U0qA71ukl6jQd9mkb/OIi9lg2SXGWYPqaCtLOIhayUDLizH6TRyt3ENCnSLicxG'
    b'ocqLlKWhRPqZv44bsxntYDmIR7h9NU3pyOumycCep7waRUAslSu5gla+LaPI9TwPK0gGPrQP1JL83pZ/vS6PMAC0e52JZpPtcfCM'
    b'uoyHpcjAnkIzsYYsBfuAcAGTJcNq6+3KUZsggW1N//nt9NMTcvrgYfH0MTk9fjj926Hl9nDrTSylUasbJXtgO9cgn744JMXhv6f3'
    b'/qpJvSxIUtbKmDQmUG91mtKkUKUDoSWpRC1tweNhLjJfsVJfLKezWODi8z9Nv79Liid3i5Ovy+tBVQY3oY/RmugTFAp9n7Z09YPV'
    b'oYwVZAPxMhOf/ctAYtSLFYsUX92ZPgUVlUQuiwy9Jg39aEyjUcazeQWxfyprImUL+goEegAFwEsg7R2DclbPp0enn91FS7/67nbx'
    b'PZTi/x6++s/DUmOZlq3thKZh5Zzi/tHpn58QdRJK0uPi+KSykAyi0hZ6cZgmYQ5u2U6TvQy6iqFfrWHpJJS3dBFtdaFZ8rhHQiYo'
    b'j7JN3N0ynYaKKxW1WkaC4Pp8gki+pYGgSGzKBOY6h4G5a3gP9+AjHLmFu9I5cxGj46AWV0cBMHC5o3htLohpq/jmh+LLR9D9bhd3'
    b'nxRf3IZwe1Y8/xY75OOjVy8OcenV86Pi8Km1tcm3Grc3IyPi8fkJWPzhX9K7xz+At169+AHdV3z+svRbFLcygcdLJ5/e+bS49+z0'
    b'3glppK5Bn+QC4rWOChUOkC1AhhdAQ59+fWwcgLYbZlVQwEKfZ+CTESA0Gi5YN5egVQRRkuUpM1cjrgpuFU4h69I8Eu1Sdb0xWVCG'
    b'eQwgQJY1F4tkVhVjjcFwTZ1WeO0GFX3w6r696qqPPLblDqqfeRGLe6LfWpupvv1kD8DEHoGabyPdpjyypQuxSwArNva9bkShDQ1l'
    b'H8Zm0GOaVvOFA42OdMC79hJe40GntjFADiBsm8BgtkO5llX2KG+YZ8jI6UwmDcllf/BNkeUKlCtirSjFV9Yc+HoJvhsW0Cbr2gqh'
    b'GJVuyfclC4fMbakNdVQiJ3A33UbIrGzv+6sKIc2tN2yvGZiQVULuch06WBDRLPslxJdHQxhDlFHwRFhiAjNMAAjfxCnBbnZqaAIG'
    b'6txOwhHON+8luUz+9yMcLm4Cjd2waDdJhInCZxoDlCw6wHqk6KCEvAZPNdvUsYmSeWrRVXxAPMCvg5bcEcnQre4HOJZEUDd6GpHp'
    b'hZ/L0+t7YGEIKh7HLFVLZIO83lnSJqtaSp2H9jy31mUHQqcSfM1VUs8DM5hZf5tAMd+lUV4hpqbxMzGCePoEqHxJte57V65cAXkt'
    b'C2S5BXkQ9/T5Ofbg4lsSl1Y+npnXGi7EcbCBiG3IYbY/jHjAhY/b43E5/5kHWazCthpeS7w7HpenO6ViRoyqiRrmq95laC2QuJqP'
    b'tq4aTRZNAZBEWQYx7Wrly0ua1Un3YznkLsDiZHmZLJ2D8hvbZ8B88zoYstHkfikMOMgujYXOKqfCv39VfP+MnD6GCekIHWiIiWTX'
    b'19ZwZCz+cmf6zQPch9ZzWHz3Uh/X687shlVVJm22ZmnSwjlkfrfcK0O6HhQWjMf1CN9pRupsulejidcoQhuG+9WosaBKkSor1hoO'
    b'RXa+OTNVOi/pyBmPl+TkUb+qVO8qGlt+iPhrwRByMRxTfHbYyNfDwsqCEWUeoW5IiLph1Utt6E8rtinQRgXESqLx2LJq9cyXFHAm'
    b'yGAMKrpmo8IfyLahxYP2MYOoZUib9+KCyRtKDU1F9msu+vbMWafCXRvkwiFtkTEBx3i4JGWUvb00o4FDS/VBdlOu+vI2Kfsgab4v'
    b'gU3KddU8DYus+6sgtbEAbC52nfK+xs+ABoNkwFpqAICYAIZr2AlqBCY9VbfUd7133nl71k3Yz/3mkFxJ3bWNbr++5sygOAnizNvw'
    b'MY4OodZA4dU2AeRky2Uh2GAoAFboT+++U35aWZkLHZTXrwU3BJJbqt0424Bvd8q98t6qwXlv/0zhRphzQQi9/5Zk8Nba6uqqc0n+'
    b'LRmUCa4JzUv10rs+8DRvrWysu63qyb9xGl8/TgDArs73wbLrVW1Q4sqyFToHdVeUZS5lEBqZuBrzgXxGvY7gxa6aKcDJuQsEG9ow'
    b'6Atq3qDLpXZqoyxdALtXJC+3yUDib6Oll2pKUAmI79ou0GJtZQBEbCuAPrRjufiqJcWTxyXQvJhWI/1Ll8jHfYaR0s0z1BPskfJ9'
    b'aHb4cYcRAdOMTCYioNcBEkjyXp+IhKAJecoIhaDH53AJXD3F8heMDeEkI/LBo3pPl0vY20EylpLf5RCdECghkQ5ElYl8xSMDRmFW'
    b'wuJCe5THyBWnCMjg2QcbMvumcr7qB8ora52Ji3EgTaA75pnnaDaKA3m4KgK660MkNF/LO3UYdnQsTBowSiNoT8dfjTfGY1xWKOTm'
    b'7GYDiu1zA7zjtxkmJp651thWbEQ6qgoE6HI2QJrjNoeOHEL3KFcyeQFYouJW5TsDq8hMWfRY2ngAsqV1Kpb4peJpvFlIhpXVZTKX'
    b'LwrGZWcqZd4JgQpgjNQ0BKa4JO5lGN4Yqhq5dQgXGUn2YgQHus1UNDFGY0R0kap4lzBMPt1b05MH+HLx5fPi6W1iorri+LaUYfrk'
    b'4fTeI3ItC2psePr4SXF4Unz5yLOajyYTyE4woBF80gyTBvzXxUP+rcwxH+OgEcgdAzTHdTWPy48eAiFAGNfkj0vW8nIV9OfE/OTC'
    b'+/SPbNV1RmQrHOGr2wGnwPxYASS1VwbOhncunFtebo4hWH6gimT1IOLUYbAY4J4FcsorqjeMBGIgVWaTHwG9KVJHfpXYUNtp0uju'
    b'M36qy9E5xqsjNejTGECbW3JxOuccU9l73mG4Vgfw/Gko1/yTBvWZpDBa9hcyr+fGBVV2XhWjVLwOffVjT/Xbydk/3FYkCn3j29VN'
    b'qeCH25Dpu3BBo9JfGEiIsP/vJ4mVNTz+q3ywDfee9SYwHq856wiV5lLbS5TMdqVUpdONXP08XGmVQo9Ow8xQTa94GcBe/cVfV//r'
    b'7INYlgPi8vKSGhQr/RtkkG+N7wD54eSiX9ZfRwX3IMu3BRxrY0a4QZ9HIRpffaXlQ0E28/26xO3tTUsNs5ZrYeZZW5PzgztKaLgw'
    b'i7qgKtQZfPMdeZDJsV0TmUpMHPz7kzd+BFBLAwQUAAAACAAAACFcGI9+xjoiAADbVwAADQAAAHByb2R1Y3Rpb24uanONfGuTG0WW'
    b'6Hd+RVGO2ZasanW99OputQNYmCEGDwTmw+4qFESpKtWqcUklqkrdEl5HeAZDeAYIYC4emlnba+LCDrNLxPaAAW8s98vuP5mPLfV/'
    b'uOeczKyX1IaJwarKPHny5MnzzqzeuaysfvvV6rt79HP/0flvHimrd++tPjmt4+/5JyfK6uG98z/cWd0/Uc4/ugdtyurOvdXte8s/'
    b'v4cQy9+eLP/tq9XJ56tPPlSWf36w+u5UWd1+eP7W/fO795bvfl5XLu88ValUle6BcuMpRVFnMVPiJPLdRN17ChrccBInynTkxCxW'
    b'ukpPPXt85/zkrrJ89z/OH5yomqKuvvvL6uFtfFq+9buz099Q2/dfAtFqfy/F4M0iJ/HDCeJo6LqmNBvyn0ZDzwHGU8a8l6cISxMa'
    b'mmICjKYYeajAmQh6Vn/8CNZP0393Z/mvv8tPOmROMovYL9mCwz7rRBELXn+Njacsoq7XDRx51Zm//uLk18zFWV9/JWJxDH3rPdeQ'
    b'Nmx+buEG7PXX/DHbMN1LzoAFfMLl6enyX2HLTr5cfkAsWn17b/nerXRT795dPvxiQ/s770v4/Lafnd7OTzcOPRb8yhkTI24oXrKr'
    b'qGdfn64e3sVd/+oRjI+G0LZ8cG/5/ufnH3y1fHhn9fvPz3//GHrGwRS6rr70iqrczDM/8JMMZeRMvHCMKN79EsXqwW2QMxgcL+KE'
    b'jWE/XZzym9vn73yLrQlu8dBnHrSuHn97/unHBeT+eJqhHjNnAmDnH/zu7PuHZ6d/QJKY51Pj6vOPVnc/5Y1JxNj6ugJ/wpwIQUGW'
    b'T+6e/+m9s+9v0WQw286O8ooTOUHAAmUahWLzlOuMTWOFHbFoocwmfqLA4pRkxGAK54gBxkPgaODhL0BjRwzUKl7kHGPbFEWuDuiH'
    b'swlHiD1XHXcEtIACofak6sJnhYVW5tpCe5PUq9e0a/Pa4nK9qWtmx96eX66bdgsbbH37zcv1jkF7m+II/UmCvHLDMPJixMCf6mNn'
    b'Wpniu5imUq/Xp1VqnnQPJvUkfMGfM69iVKv1XwOWiqqp6aOiVvOzDB2Xbwi1KcoA9Hy3p14ydNOyLBh4SR8YDZOejDa02fhkdRp6'
    b'01b7mhh15IcBS3Cc1bAMu40wpmEwq0nQutm0hvjU0dvGoJONAyliAQ0zbKvRoklcs2MNCEHTsm2arsU6tuNmwxLm0CjTBACCNWxz'
    b'wCeDSTu2SaPsges62SjPia7T0pqwDINgdcMxiVjDlG220bCbeRL9wwmfzdZbTsshyiy70+AsGTbaTZ1m6zCLwTgadpOzOJWUaRgs'
    b'Knz3NGXoBwEpS3idacqx7yWjrlFNdyBiYEMmytY+DjqkwSgIXXWrxp8EomptSyVc2IO/+M6xYgt/ytq2+UTQQw/QsXOwxcm8WST2'
    b'2I+YJNYNgzDSBI0am4OqdFX1AmJRKX8CtZNwwvKU0hxPIlTZqtHMta2LSB6Ec65o2rHmaSMNTBOLfCfICOXS3kvCqRb7HtPYxNOY'
    b'd8j6IPukAz05pq8p/9Cd1461f+wuap72T903a6O94nJpO3s9nPGf+lrvH9Lff6TfOf32NZwM56jWxHBFjixC8t83BYY3YSQnceNQ'
    b'OWl5KC0fhsqFVTcyKpkNGHAKgZBb0YWcmjqg0AnbxJ0IrGG34iQaaO807po6WbdnoshZ1IdROK7cCNjkMBntUv9NrfK65le7BzfS'
    b'lfAZnK5/+aqTjOqvvHjZ3CHYvRREMLoHsyxqEYdzw7jiVLU35XsM5syp9uWgm1X5BPb/NbTewEQFBAcWGysDlhwzxs16chxCZzAK'
    b'Z7REYWjDIXUKm8o8xfUjdxY4kRJzB1J/qkg+8qEyr2oD/gTTpBRwEDcK47g7haUL6YvnWrzodwtme08sFX3B5Xheixd7N4togrDr'
    b'1P2Jx+YvDytOPWLezGWVylR7A7hKc1Sm1X3+8Eb1ynT3jWqJkJH/EzAcbMaQF/mBJsSip/fTR6tfrXHZdHpB2NcG4t+R39cc/DcD'
    b'NYqj0t0mi0OiDXtbbzRoj+ttAO+RpJZa81i0eltM76StZmGaCwxGkAiLEY8cD+zQpYHuNjxTXTMZ7lxzc5vG/fle2f6hsARMcedk'
    b'0eZotdwFPS/wOeqqRr2Z2Wua9Ak22IXoJZxJEpO5liy0xE8CJiyyE4Bb6qpx4kTJRSSD7haJ1hTgZpcP7XZVeFGvJPOavZvMt+21'
    b'FR0qbuCA/KrBZNuZTMKEwnf1YH8Kyqd4XfUqX6jC16i8lL5WkkWtBQZf+QUY7olX9EuptQ+njusnwKN6s11wDTsHP4GbZr2RcVPi'
    b'hJEJKLxCwxIaRqMSGoVdsBJ3FEbYSHyA9gPoR87WtvZ3EORgf+ewuCvSIkbg13pb+/FRnjVjHgCqEAOx42dDmFpXdKXdMRWrowOp'
    b'EBh1VX98qCoO2M/tAHODrrr8P3+FTEmE+6vbf4UYFgL+ehr/33u4fPdfIGWDRA7yuZPVn28tv/hBWf3fH1YP3j6/e3L2zUNl+dGH'
    b'isjFeJIgwQkbZHdpZnhbWf33l8uvHyLMHx8tP4OeTx+fPbp19vUtGKlA3nH2GLLCe7dX/3VCaeI3j5Zvvb189w7mh7DhHhvGB/vA'
    b'bHABiu/RskdOEKrI6O2m/jNi83YLH4TzNk18GTH/cJTAmw1vgIH93JnFMcT4zwYzMKuJ9/fsyCex6qoW7t4On+Rgn8f3P48cz2eT'
    b'RE4agUqw7UNoBWwxuFcF/9mm7QcNdjodiMcQD/WFw2HMYHYwHWoRsGU5HTZcAzRKYM0h89iA6CrSc7CPD05Qpm8YQKyzfRiExxvp'
    b'M1oQXLpikkz8W+aPUqK3IFQdlEfqRFqRFGig7dqS8evWPgsCfxpzbbIbba5KJkS7SoQtJkoptECULzVqFgWVS4X1VNFSCVcL7vUa'
    b'KANgpH7lMPI9yqV4qKzQLimYbZBD9WX2rKHWjKeYSyG058fuyIkOsdxAMhBzBzsMowoYb5CtbUvfm+93W234qXXNdpXrYH06i0eV'
    b'1Gdsg2fQKQAy6KlPGYfdBE5r9WZD28o4DXnBlvRscppFFxDsLfa7Bv7ANPamaYAUMKE4Tatt0tNPnIbbDmJJF9AYumaYbQ09G/3K'
    b'Z7ulQQpDz5ZuZM+WrRlGi54beid7thBep+dm206fWxaM1Rv8uWmJZ7Fv5VURUVq62ZlyVVWtmV+PaZBggGJmooH6X4VlSjFTfhSl'
    b'UW9VtTzUJc8btoaQF5raVmZPuRBtxxCtTQu7pVSEHcZIrUc4MAzhD5Z8aMiHlnzo9PvgIDc7cx6B5RjzUxy5lTnySx3Xw4pQ6t8g'
    b'W6a8uZTLGHU0S1vVvZtSg14bRYwpkePHEGmOw9kkoRqDA6GqLEtgMQI6pz5z2VYMjtll/hFCwVqO2CKM6uVtxTTIBnYamtnuaJ0m'
    b'7L+mYtqrQpQKfZaug7pAt9GBf3Wr3N+Q/aZpaB1b68jenM5wRs5pExoNS2u2TOBv1rOgHqOjNTr9apk4jENgzqbW1qymplL6n2Iv'
    b'L6SDuqLZsCAgq9HW1gZklqKhW2Apmu0mGgrD3GwoDEtrGGQomm18Qg1uGG2zPUDhtDaQIYbaHeBYU2tYpG1t8YzDW+3B0O3gcFPI'
    b'NofGCUyEhjXwZ4TuOKzpDTl0NbWlL08ZhtdRAqZzDNyOhdWMp6Ju9caMzVBUoDmCPmcCEqL4Ywcs55g5WKgcow/yZlGuhLVRNppW'
    b'h3NBQ242bU3FSorYfOxsmhd2gjABF2BDDFtr6uubsc62ptVAVhl6GzkBL80GvSAr2h5zhi1Q/bpdzTxVPq6KXWeCsZlIe4kAMHp6'
    b'h5A1ObLcC98dDiV2x257JqMCUpN5FmuqlCxsUXyX8f81nykDcGeoVhMs2g2xeEZaOA6PROUPkkjYl5C2JvViLlY8PLZZD8E3IK+R'
    b'aS3Qkg7SJVkmlJEkCT1AE1agNTSVl9Fy/S1jY/+aOnKlMxswoKh0lO9bQIQNqrrQbAs5ntFR6kaTkO9f31oaYIO3sjtt+E+DpeG6'
    b'CoTb6LyamkXq22xp7cYTEJY2PYCcHXadM6AFm9nRLDJTTUNrtUsMbIBpsDUbzZXW0FEIMkKeKmSWBNrU7Bb6VHhu6YVnCK7Ei9ks'
    b'vgAUSpJrOwZjqLmZuHLegZ21wUnD9LjLmyxUYYdAtVoFc/kmtdtNrbNmLiFDRSowcyv5qJwAr0kdCZrgfUNr2yWegWH/qTxDYSE3'
    b'geyAl5ZdfLG5CXV1pzEkG9i4QJVd5wgCCVTmFLWpmWBtdEIGNh4IscVzAwVGPKPwcHvBWo43BDttr+tvejoD6ppAmICK6yjuLHGO'
    b'nQVqdsQCWBPkrA4kJIEPqbUSuxE7JsgRw8KW8iYknvFGPTYtFEJQERPtI7CgUXSp0GGQpHTE/y90UlYDfFSrhS6qudlDwZ60mtxD'
    b'dXJPZofbTLvTcFxktN64yCOTBluNTZ7XMmk7TQ0ssfWjOg66Z8J/KNdk8lMp4nKPfWbHlP166ix4L/SgVeG9qScphMS4FfNur79H'
    b'oR1yaNLV9yYQh9vwU6ulMZvTnexA22UzrRYa+h6N5uT22p3a5DL4VKDWqLXrjUK1sGVlTaJgKKOwi60QSkcqrjQVeu/WYMgMZH+z'
    b'UZLC8i60wYogr8Fum2DFTRv+a+kbLPNcm9eslMloeUsm/kIaIwaryamUiS4QbCSpkd4WzxSjmGyIUba1rjovOC7DSuconE5ZpHEt'
    b'IczKkR/7A4iDkxFE0YcjcnwhRiqRP67nthFCVwhwez3MNHDJZFYNWFHhpWXIF70hX/qaAu72Oo4FHYMwr4MCb1jF54Z8NuXzejaD'
    b'8i1wtCnmxf8bmcjyEIIoxdogfwBDhtOnvzxEM23b4ic7Hcc1IbRLTVoeiSWR6GKwniJDJIZnujYdJrUbnaHDJAk0hp+jdSw67Bq4'
    b'LuMRoV2aCDgFrg85RasHB1F4AckSLwAmXigjNRouZqQY2cLUsBKjbIh8UDN/32jv+aBkQsfmXYjsahX/Z43q5Za26Fp2jTSGEvyK'
    b'vwPN7b2yc6JgHkIB/2dWt9vVr+A5ndsaeOouzA5ZabuFYpxmPC9E4STZpqK8O8IKQeJcZ7HCRLU9AcFSAILHWF54DHRFzBlfnO0I'
    b'RllAAjgN4c/BboJ5w9jbBi2AXJ2eG6gRFo/J8RnCRHq2MbKwOYyFwW9bPDco8RDe3zQsCADokK/tNAdtZOpagAExFEREbUIEoa4F'
    b'ZlZO0ObPDR02Eejgatl2XMctJgN8L4gRXaXX0zWdKg5NbRtMN+51B1o4eWBUsQt9JNYifsRYIEr1AJqSyJnEIAjjrkqPGNhWtoED'
    b'22bHrqbmBOFxtS3WRssBTjffzIwhGRSknJuUCwISWcQ2gN2YC9gYyrZQ/9VCnRM569idltfM1E2OtSA2MDHwgN2wKQ0UF1BIfTod'
    b'd6ivD2raHR57w2RtPGyHQflaJz+v9dqetz4W084mJngQnmAQC+6e11EVLJ++8xkf6+pee5ORVvd34qPDA3nGLg9PCICfv/Oum9kl'
    b'Dl4/hh0vXCfYewpvMqC+UnFAU9xkDjCTGZ4dOxDvHPGzuSBmGiYoC0xI0obEH0NQw8H3BB66wgNt2wb0h5htdhUdcAUsomsG8DwB'
    b'yXCC53BC3uDH8Yzl3iPmhkcsAnVNpxo6syCRr+lcYcgvwPTAyvfQ1LuzKA6RJBBrRe9zVJGXLmnkxxC8LRAAOiGt8vm9BHwjyp/H'
    b'UzxBxNjxJ3y9upwxYpAmg8H3XnXo1BIWGbsj5s2CfFPEsEoPQ19w/CBPNN+LQ4YriVkAJgmJPeDMrwPqaHFNNFdkfzUbOJ3RXQ/Z'
    b'oylHTjBj/FIVYs3G1PGI4Tmwc4x4SnB74t5KevoTg9hM0yslY8F/L3RnmOnXAeHzASX9zy5e9CrqNAq9GY3cxjq1FD5/qFSe5oP/'
    b'+Z/FSjwnAV4mdbCs3qIq5HMvm6YIAJOCnZgxNQ/hQ5Yc/eK1qy9B79a+5x/lDA2WgvHAoNAYJ84hUxXEvE1b2VV9L2Cb4bYhIBco'
    b'DvbjqTMp5BFTfgSVPzZR/ud75dWfW8qrvwDVA/iD/ZEpAJTl/R9W9x/v70DL/g5hLM5IYubAtsSbiElmsTy/EW8H+z4g8gVhtKAU'
    b'9ICbFkkEny4GdQryURtI4vYkTCQ7RFNxFtAFz2OIg4ZLXPTvliJPTaXdqK1tAvExLp43CYacffPt6iHe3fvy7JvbKmITN/vo8lBl'
    b'4oxBo32S263yItkUq6A+npgJNmzVcAC6AFrzVjU1cdhWJLdMJOhNAqtGng5mSYJXExZT4AF/UXOQU/A6TrTIOCaGil2gVXKOdbmw'
    b'Hvztj98JkpSz01vLDz6lK5MPPtrf4dgvmFLiB+uKhxMOhL/eweqz09V/nSir77/EYzfcX4mDOJtnO90NPFienq7eeV/Z5xqf8Q97'
    b'gWP5243EdNp/4ndIrdwkIKuxh59P8qf//WR/h8OkrN7aIlbzufCYCmn6keVBfM/yC3x0B5Z1/unH2co2ytvWvsNjt3TB4C3B7gnE'
    b'8OKGYyaOcMvaBHvBAqnaI+vg/O33+UVEZfnvXy7ff6ysTu6sHn8GmmqVlYu9sVGzivhhTeCFCmuE94O/3fpYgE8z6ZlFEZ6Trb7+'
    b'D3FAmh6Afg4SMl0zBOCmwCpx95Q3TAerb++dff+Dwm+dAq4PV3dOJJFCc7menL/3IWodzLH6/FZJq/EwOSVtBHFC8RzZNNtKo3Ph'
    b'MbK8NfrJV6vb/5m7Cbx693N4SZn73b3lwy8EheoBD1E28tFFC8+idJlE6eqt+6vfnip8dZz2QUozRRIHOghPDqMcKVkjNndtMI89'
    b'CqM3UUX3XMFYD0O1JB3Uc1Bgek5yEjxTidfsKMnxBvkW13wKYuV4MZdYztvlN7cVWArs5tnpH7i0lhg4csA9olnbqhVuA+cMLF6G'
    b'2sqzKWdHyxxKjQHZXZLnQYkHeJU1s8ySFUfF+B8S/dINBcNsKqalbrKf2Q0PQzH1kWHaeXuMN0QpzNiRgFIUcBZJyU5BzDa4BrRa'
    b'LjdmFzoJoXU5wyF0TogkaNTys/uZ1ZDdzbPTe08yF1KbU9JFwwahmOaG4Yl1ENLN8IPS5XsQiwdfrfBS/cny9x+LK/qrB/ISBeUO'
    b'b/1GOfv2q7PT26tPPkSggnbgHY7lZ3jLQ1OEzzn/FwnJr7ivQSqrP52ubj8U9/7P7/5FzEZWLE944I/9nHWk1yzKmMrbLhioqr2S'
    b'm+2r1brjec8fgdF8CdjEIPqrqG7gu9dVTeEfDsj84wpkOrMYL0PvUltFZkhFzOBgn4zVRyMEXWzjcHJgT0ZAIGJwAllF8X5U7BxR'
    b'BvOr2XgAo4IQcr9rsP8QNmFs/WLCxhU1OrTqKOZ17tezC3EYVhe8uD9xg5nH4grhrVbXchFqFxeKIM9M3BFkBTuXleVn91b//ZWC'
    b'sTS/u7P84LZyfnIbRElZ3X68evsEbTkPKEjEIIj701/O7z5EWwwCd0d8v1G4piS2DaYtco1I7ucufyNUnewLwF5L6A5jgfIS6AZu'
    b'g7E7ZKkUFJk8wYtYKY8L8xVY+fRmXuLwajFBUdYYi0Cyj7ZZKexlfMFeanK5fJK94q6sHt5aPfhi9c578PQRWBNQXVLzu/eWH95T'
    b'zj89Ofv6/2VMV5TZFFjMXgOdAozytqH4TVO2deZRgdUP/GRRZiOxJR3J1bQqNWsvxQ1prBceb8A8hbWP8BxN44NEwaGQYCbhFD9e'
    b'idIkE+fkVYOnuzwnr4IBYU6EYFgXoU6pUqXyQhE5KV+KODeVqJYUixV7ucLEXlaY2MsVJvbKhYm9UmFCFltKxYm9UnHigvS/WIrY'
    b'K5Qi9sqFi7318gMWgMBiVTbxmfFcf55wWcsxm2fmVZnrb0rZn8Yx9Wg2yV6m/pScb1EzhOaTHOE6nsZiEYyBHxpOW5rDhe0SU9Yp'
    b'WwROXm9KNSytOT0bQizqTGhBdd6ao14QkV1JLZeC0pvJnLa678X1YRg9D+lspeJ7Gs8+aVRPGg8BOoW97fn9ap/X2m4ANKj9LBnt'
    b'lgCpESFv5sx2WlLKfRRGUdl1tsAphT69+nPr9WvP/+ray6/WBSDQB10v4vXpyhAhh3UaAnyD32wGSIZy9pZC0z5+1ZR+pdWT9PG+'
    b'3A7xlgswyUAWkVXkN1QpLmiYgbcsYBNt1ZqKuQ3GEv/zvaLWKtnXXTScXtOB9AZDVt99jJ/ulRmX36S53CWgc6u3KRDtb2lPYGgP'
    b'UPSv1OkjLJhdVcsX1p1BzOtjJAc5/uO7lI86/8yANkJPERS9HoU6GCtwMwoYBep9qbtcbEXrAWIqsV+gwG/x0BN8dgqB1ur+rdLn'
    b'l/zurVqj7xJ7HF0fmIlum8I2upBLkdvZ6S1Fhwg1Hx7yeJFHe1iz+P0XCM8TR/ySsxziZdsjrK0MLyDVYNyMCIX9u7+TFjfzIet2'
    b'ahQeX8OyUek7NiolyVCintbyxGz0klYMpRnnv8BfCAd5oQ+iQeFwqW/z6NQrSFBB9CZgsv4ZKFn54n1LHh+w4ZARFzBeqGxEJSBl'
    b'/FMIezCKCRO2FkohVL/4GR2oVMxZVfQxV+RXqRA43F3df8wVkeo56v9+gpxR1cx44myFAjHaZoG6qqz1pn0cA/Wncv50gZD0yPeX'
    b'jE357UJePwQ/J+8bQm7jXlecJPv0EenU8IvJiTJygiHep5DnwY7gY/l2pjPxx/w733AoQIB5z8jWuHIjng3om07MNcE+p46C1FDC'
    b'kTwMHPc6RXrIBtoa5QIA3p1XaKx9AQXPXbv2Gh50+UQS4lFnYEjAoOCtTdCNjF4fyHcm7tqojELhn6Wo5kcTOaBBSAtOAlYYQwS1'
    b'QHGmffx/qa7+FIw02lPLLMjw8Xj0Zq5SXzi2eCYI8j4lYVM0i6lRxwZZ+pXrxbY6ZZHoM1LVRnJ8lGxRSstLMWdRDq7KsYCqPZOA'
    b'jg3AL1VUqjnI0WBYEQT0iTOE4CHIgljuoiGlKFt+EY71WBD8HDeJkIMumaLV/R/QzD68u/rzLSSZx4bUkcvNVZG68nRWRXDoW/3p'
    b'EX7ijgsVJ4gi8Cs6aqrfg6sgUgrEucl6RpYl2DLiCgqHKxkZWxeXut/+TJa68+vbwlVka3/C+KxUzr8OQS/Gi+aI4ycNLNTYN5YS'
    b'0oxdVp2lLO3ruEsi6O+m8fTGckFu7NN87zAqFkxad2kiJpdZSObgcpE2hD3FQLq4n0RXP0sX6T099C2A8mQlB8sbNgPH7A2E5MsG'
    b'Ibuk1gozgKXwruGXXRVLU3W1mhO7fEGkntXgq6k/E3V4ckSU1VxRKvypPhQOCX9JlKeg2Rw7Fe03kcoL6X1VuxjdC8+8+BKhe+WZ'
    b'a9c4ur/d+ljduHKhwAV8aqGADt4R7yc4yTWsu8u5qAiP4Sy4T15GL8Glkf8IKB6FgUd0bKzxS8rwuJ0G/4Lne6lkbIp3S5aRK/VR'
    b'yuUrEEccU1SbD+Gz0LhQxsXY+Ah8EaWbKP88e4Go5gXIK8HYHVWBLSKlOUq/5jerVXh+CQscTIiLej3c/uWrazxPozcsl4BHAzJF'
    b'TstPnHAlUUpxFYwtpM1518SHhxDERrxSJjHV+WcglRLFpYFBeAxj6ALR2J/gRxYSVRUP+iF6kL3OvNAr0eCBvriNncvmC3Okfx0h'
    b'JY0K7Eea8uvCTglNX2cxWIYNc8gbG+DP0gKPnBLzYbNWaW6nU/IEpPbr6mXT3itBL4jrsNYD4scVxdS3K0fb+C3VZaO1U8E+eoPN'
    b'M4zyaHfs0V9+kPSBmnAluwqE5clGa5wNFtTD6NoctEWtLXJ/DKJWgXb88POqivhGdYN77iyCKCRRmfQWCvv9rWrJm3uqxncj+wsT'
    b'Gx008H0cr3lBIZn9wq0FKa6cwbhVNLgU/arc82DN/S+PlNwJDSVcZ9/8IM/BVn/8CIwMpm88j1p+mOZRewIzhTlYQ8OCWgWL5mw8'
    b'TRYYlQgHIeShDM4jlcKIHFzEwEG57LmRH3hg+VDa11SxaFRwXP6yhxvhDWVx3wOY7R/lUnOALQRo/NCKDKuq1MBUp1Yav+aTdp8O'
    b'ZNH0F/DQR7CIQ1jMF/8eM5W6760ZlSeQRwdYeEsYLAqY0eQJoAO6TIyVmifhgwgjoxPmLotA5juj+mTNc8qBgprS4OgCH5aVlIG4'
    b'8oRCpGSmH/FiU7/ASmc6ZROvAuRqYmaNoFJhIjCpIxvy8XXfVEjL+UHxWjyJrX3kqrgQFOcMfxyAU6us2Xqxp0eYeFcgPtIg/0ui'
    b'eIOzo9h68zb96lpFHSXJdHdn5/j4uH5s1cPocMfUdR2PADHScQ7Trcjlir3rbKGRa+xjtvjyAK+C1gFh5LO4wgmpwsRFe4ODZJTF'
    b'jxPKX+Mzke7ezK+Rf4uMDgP5iutrmMq2YjeVy5mrMrTUL+kaDzqKOQadnHUFsg1RR6EmQB9zdZVeXdfq+B0mqXwAGxB0D4AxWKlP'
    b'Rqp2w9tVr1ogUQIrQUCwMzJNU9X4h4S76iWzZdk2/omb/KeF6m69nRY5aUJeG92EnohfQ9tx20O80lpCa6QNnhODYEXOQt1VLcVW'
    b'bxZZkjpiKXTcEU/pmLvXQH+Z9gh/6Vcv25YmVjsVwV0/tf8V4U2k8V9blvhTM7A0DrkrBtDfReoeTDf+0aNsxW3HHTBH1fATzl0e'
    b'+q6tvt5Kl5lSnwaE08LfMxF/3iwk2UL6+BekQJ07F5T1/D5eEXcXuXejr0W7PrjjEne2jStWvblr1pucwCkZqSvqpeFwYLfpcnWz'
    b'yZpDR71ZCrukASci6AVoACDekbdjXTSb0/qEB9TFSFruh8QNC5P2jPAAvtyGQG/Z16MV2uT3aNQGW5effJ4/IZnjrXJM8vDBkIma'
    b'VP158Yrt/IBSyfl+XdcNMOlzCHyen09hcyeJ7wQQ/oB5n6fRkLWBEHcUhjF7hW9HyeIm+KE6P0nCzBNmyp1A/UyxqbRkwbwGTKPn'
    b'9eMwCmdTWcnucTx9Wbq+IhFDDLjNH4u6RQe5fCghKvyFsNgZT2nHEaDHD6oEWK0GVOWK5IVx4Fxg0Hp5XkpijyMG118cRrlgYeQr'
    b'EUPvVskfKGmIXx4UYj5bq4kTJH6gV0sPhTlCku90M8VJHAR83m5KhjzmEQ30QtNo3JrvCkz0gleS/WA3h1xTJrs82b4ppymeA8oj'
    b'rXWCpPucTeKRP0xEPpoLVYuRKgT7zWo6aBoWDvZ4mTonOMAYXvLKHW9yZhUFE0/a6A8OFk5rn05FMX86etDlCTo/CL2itEG0rFyV'
    b'VZ6IUt6w8RhVfBwlqvn6OjmlqrpALfSwXP7OudbS8f2OYqJOFhrXJ5tNhpCxxSPmFc8nxHQ5d527Jr6tTFlEdgWztEl4XAEOXC5e'
    b'CN8wVeEgP8fp9PxEIqisUSXPFoplptIhixwd++MZfnnhXY0vPCUvX17feJQhXA8D+tDuZ2iBuWuLVQr36NcYBOkCIRKKK074IfKS'
    b'FwCKlzzKVwBSqZRVSyzOiSMoeFy7znAju9BQzK9yFWR0jvx2snSNlLQXzfReXj320qN4eRR2g68aVS2/Oelk6abIv0/aI/j0z0Zp'
    b'xJQNu8mL73l9zFYrz99Lq8amVJYKZcf08CtL51Mu7Ou46sIi81cQSnTLla0VPNOFpoNTm1u6z1Cuo/IbXbmFblxDHs2aeuytCfn6'
    b'NZAn6k56I2wjJcRzYV7zNJWuf/zYLZLCDZJsJy78aGTT3R8iO3OQL/FPe25kF0HABd2sIuz/B1BLAwQUAAAACAAAACFcZrCXNrkE'
    b'AACgDAAADQAAAHJhdGlvbmFsZS5jc3ONVluPszYQfc+vQIo+KSstKzAkIUat+j+qPhh7CO4ajIxzK8p/75hLAmx225ckxJ7bmTNn'
    b'WJdgCy18IZnSx5ZrpQ1dg8jjPE8zxj+PRp8qQdcBDyMSpJk2AgwN66vXaCWFt47i+LAjw4FvmJCnhoakvqYXKWxBS1ltttugvr5z'
    b'pvgmDILzxfO9CP95e0Ozq9/If2R1pIMH/CctmTnKirKT1WnNhHDHXLGy3oQ7dEQ+kvPlnezRA169+gXIY2Hp6F+cCwxAYnesz2By'
    b'pS+9ry5awQQ+Bx7ZYhGJ+1gHJNgGmTjcV+sZHpQ6CITRdTvDorvO9/fVx6W4YXiGib93vy3Lmv5Xw7WBphWyqRW70VzBNWVKHitf'
    b'WigbyqGyYGYu2r9PjZX5zecazypLm5px8DOwF4AqPbK6A/Y+MfEK0g5oBWmOZg5NGMAiYQcWcWAlDg0FFmP6zq2D1P8ItlAOKWgj'
    b'0Uv79NH1cCDEgQvIydgXh1ngBYMhV7qBZ/VedrJWV1PArGEVxjRY0isCHeLdNlsQaPuMzQ9iB9uuOCqrAoy0k0rDyN08mQav1lpO'
    b'MO3yakf6uJzDcATPJdo6PJFOY1VhX1a4n14aqxnd7J0b14PV8sqfzEjmN6CAWxC/WXOCv2asCaMojMRY51BcfEiyAxtLZSwneb5k'
    b'oUdzzU+Nf5aNzBS0+mSVrICSJ4ZJJDjs0+HE13negKWRy3Pt8qxZBcoroml7D8/SsZkejssLfsRQjslBnm+75J4O677tudbWQ6MZ'
    b'ezp/LplhOsOP3aOjhOcC0gsi4WcG2Cf9BKh9ptRjXv2Lwe6w6nbBhsN9GvPB91kq2AmEppcc1IBfS4pYuFq/mz+qILeTNihWNzgx'
    b'w4/e7uyaid/VqUS+cYreT4oZ99zMwnJWW4n8GL4xoABqdf0l3jhIO8Y5pIspGxlIOgYu22aL9+mTmHI6fagmcrCcjhXZRSTeLxyh'
    b'ZuBn36ZL3xfU5gf9CMt50JOfFzg91bgQEgawWAhhSOIoGuZgIXZHI0XqPnyUOvzHggP6VFYNNVADs5voPczNWydpyQMAH4GjYTLO'
    b'X+/0dyHPj4oPj4pnpbIoifkLBcHd4/eUCKYuvaZErn0jdYxkEU/SsZRMaf45M87apc66lEedjZzOzoz/m1GP0AdgOGHTYFAO0exN'
    b'Aa20wcyX7BmssTmR6HXy0dtgFGk3ov+nPW6dDtvHww71OyeYUDTutX9cy33LgicRu+dZa3bx7j6RCWt0dVxiPxeK/VMoGOT7+1xk'
    b'psPQnaBYIqILl/dvbk2Ylkz3GwMe31d/lICau3Eo9LyJ9+49pZ0L8oOObmVM29WtlPgH/u7mZ1+JGPy0fHbuhWW80HX0dRPHxkVz'
    b'GHqJnAQLF+c/6IxHZqtzJlg/9Kdu5zJ8n+lR709r1Xhtl5yP7MQdRnN5BTFSLunXMlmo4sQY+5RL01gULamEN2yBKPj1g0Fli/76'
    b'hryNFoR8b4FuX++mpdJ/9aBkZpi5+ZW24C0AmSrfflEh1wLvj6MQigNMF8fHIcLd/M2+fEHk2BHZa1ee9+RX695Ke1P3kY70xUuL'
    b'V5AlJ73lBE85uh9cvESSymaDTLPizVtwMV3ybXVf/QtQSwMEFAAAAAgAAAAhXKXnHkcfDwAAJCQAAAwAAAByYXRpb25hbGUuanOt'
    b'WetPG1cW/75/xc1IrceLMXlUu5LBRkmatpHIQxBtt0JoNfaMYdrxjHdmDEEJkknciAbSQIoTp2uoo4UAXVd1eSRES770X9lvnvH/'
    b'sOfce+dlOwkr7YfE9r3nnvf5nXMvohgn6Qy58wdChJKlEMs21ZwtDMPvnKFbNrGKmmpbJE1JCDElXTYKKTIpOMu77lLd3ay4GzX3'
    b'1br7qi4kiOA26p0nS+Tqp872CXGah+7mmluvOC/qxLlXc5YaCeIcVJzHFeK+aLV/OyTuswfuxiHprNWdg2N3o0Kct2tutUa/VVeA'
    b'NWkft9ytMnErvzkPt3G987zqbhx3qnvO8pKzvJUkzqsl56fviLtUcx6uI4PO5orH8dkqcdZbzgYos9yED3dnjR8TphLUImvespWC'
    b'ZKs5tKp9UOk8OArZc3/Dvdci7nK93VokaHCljta4jarTaHaqYNeTLeIC40aVtFuV9v6eWz+hFMv1zrMaYQ7xLHt45CntMW5UnBY1'
    b't33QcLYP2/ug+mNgvNsBL+yUnZ0Vn/SfJ+iL5+ALqp4nDtzX3n/jvqk5e+DIh29QE+Zd3HJ+bjkvD9E5xN1cChTwzbdNsD2vKjKa'
    b'7x4fdZ6vh8x/ugbatw9OuJOpoq1F9EWn+hy4/f6a2cmNZkFGq9z9Qy8wzpuKW9+lLlhbJTQCuxiYdqvcfrOBFrv1BtjaE1LU320s'
    b'uhtg8sahs79EnEct+NaptOA8RALoKp1qw4vy9jEPOzXXOSg7j5+jWHer4j5rwscj33iwfSFIclu5bV8zZEULEl22U5AN+y0MNBjV'
    b'PKTuqO1C7oLNVYj+NhjwHHVrHxwBVbv1hMqinsckD7nj6RoYRH131KQq+4a6Tw+dp5BAxy88FpDx+28hDbmFnZVV2KGRbK075RVI'
    b'cXAVce8ddr4HMYeQEuA+YHno5c3TPlE282CNs1l3Hm0BldMAkq3Ow2NqE0tooA78RwN+UMaKgi0Wacz1sD/IubNn2606KgzJAu6g'
    b'tfn4u/brRsg+yGIgRyJ2CmJO3AcrwJkeZMWB4fv1pN1aBWpMB1oRa3gU67l5DGQIJxhGSAPmAEiq9tFqIMmztKAVwdRrYzfRtvOf'
    b'gIY8PmEfg6LV3fa/sSS+Bc3Ree7SLs2z4yMvtSBrK41OjRYTyGGnmCeC8D1rOj9BZlVO8EhQdbQgGwhhxPmhDiRoPRrDoWqn2vlH'
    b'BW2CaLitPWYqmtUNbt2ZqhakaaUrVUMmCzwlO4tNSAwa151N9xUYeq/p7iBUk/HPLxHfCXV0Ko3x9yfuwWofAynOOat1HqsQo876'
    b'W/fbMvcO4JSHe5DR6+vtNytojpfvDQ+AusykTuEI7/y86zw6xohEI5rTdTDv8vXrYB62EzSvWgEMoDlB1eGAg4mEGQJVD6B0b8vZ'
    b'ayHIuJvb7uaq87L5+2tMb0BJSETnYdOv36NfICUpdO5U+4YZQXR9jziLGwhdaHut6t5fRFn3alTEQ6jhzVXktF9zfjrBjuC8AufU'
    b'Ft1nv9AEv1fr3C/zNOis7HYqh2FAOH38izTwBUXSUwIrN4imkCgosopL7hb0z+d0yTYVJdWFYZqqK5IJZDS1Oz+utF+XhTASSlnK'
    b'n7Z9IGOdxmntucsbwBFwEqR++4jBBw+ZkKBZCdTgj1+PaXXyDdswNAt0OGp2agD/j6Fmm0ycptgoEjkmCKiuGdMJlA7CBSo8NIPk'
    b'DRMaNOzMSlpJwXmFfknaxmfqbUUWP4kHtDCgfAOUopUzTMVKMEo645wjA4StJvOqZiumaOGyRTi7eFJT9Gl7JuBVNBXYUfScghx1'
    b'0M+wJY0y04GZQIbg3wBbpb9F/CkCMP5RH2K0vo7n4kjxURzMAv75kp6zVUNn49VNSVc0GMRYOTPZLAIJS9Etwxwv6czH8GUBdOGO'
    b'Gw7RM0LYm1NhQptLjn9+4W8TV65P3BhPmiUdHaFaKDBC8JerE1dvXKcEYV53qO6JvKRqC9EDF69fHPtq4upE0phVzFlVmYuoQJ0L'
    b'B5guybwm2dekomjTiFHxnudn05nZJLUwnU7b7Fs8WQBi2BHtpFQcmIX/4kPn4/GwCAnEghtogD3PAB241nMPOxU+gylvpW9kv1Zy'
    b'dlLRYcBVLJGNtUykOPmNMp+Y1KWCMjXlj8MBA3BP2jMJXCGa6YzpKw9HuYYeuZ6GA0nbLNkzPKMSJCvJoVXuhEtQHFDG4byjvVqx'
    b'S6ZOYiO2GRsQgT9IodJGYySnSZaVFuZm5gdzMwYoJcRSsVh8IJYZsWcwAEUlLZjGnJCJDaA9A7GRIXsGNmVYCNJZxNAOglIJGulB'
    b'PU4J5V5CpAl2h2wzE2N6LsSTXxuqLgoCN99Xe+YCsGD+naQfU5Nnp5ADbIwUe/bO0T1c5/aD4VJWUzIjOamINZIJ5nsoOK8NwY/f'
    b'X0cHTWe7QcBjWH5oX28FDsQ+GhnyuILDFAktNsO+yxmakImgHndglIJ1iL5bbB5mW+gv/MYEZQ15Hsyk+Ug9Shfgk5obsl9WZ8OR'
    b'zhuGLWRGYFI39OkMztC8VeKseHAE7Y4gnN8HVTnNiFWU9Axvb/wiwq5k7g8tbEB/Pu+uPGKzZtl9uUEu3qT3tYA1dtLGEg5i0Pew'
    b'wW2t4ZTUPXVBI6y4m00+96G02ABDa5GXKjgdAxUbQGD2UDnYg9E16PigP+o9MgQOYHm2EAHLAs49/w+wVK1bsAJ74HqoLgH3hTAB'
    b'1CrsMrJRn23KY9tFipgncuIe+E314G28B3Ap9iRMRbIMfSrtsQpuJanQ2BefRCChrpiKoG8payloEzL3ICYCVQxlsYsV05TIVOQS'
    b'1LgoJbLxdEYC6Myks/D/qJTKRmAX1buRR97pDK9ezpbWtoARFgY8vXFGgX34KIEOuO2slOF+SqlSABgDH7SQ2wfMI0hu5CRtHPIo'
    b'zZKJWkwhnNoJyJ8wWQdIEEkLUVJr+9H1gy4PNz24YmFhINVdmiyfBboOVVcAqRleEn5lQVbT9ZFsxi8OLh6ZZnm+h1n0w0/iVpfY'
    b'1STC0PcJrSUyohQyQ1Bt3Dess6AYWO8vCwv+hwaJYF4fOdyfUSnUr++Swar4lKjGgdw9qrcPGhHfhRGNBedGXoQU9oGFuxSWPJeG'
    b'UGSkGJZZUPB5S8hcvCkyxKL3m1YZBtN4cD2jLxUPnlDsbKziVRXR8OmJs7OE4767WUOUdIOZHVi1wq8X+ExUr9BBn/aJ4NkCrgGH'
    b'eC+4ABdEbqV3bWpUIzd32hJ7IRCKSlMKMMVI+DOKheE05u8K+OIFQ/nxCl5BXzZDt/mnaMsoy3LagMJ+omO70NUiM6w1eE0v08Xb'
    b'X++srMC6+6hJ2Nj/nlYYdHwmIbhZhG8t/ghj5dRvVHsQhiZT98eVkRxAReZTJUcHzFtw57mMhuCTlgndHjdDw8t7RPY+j5xG8Dh9'
    b'EP0MYcDuEYwJGnktOZ0mcJX3Rd+cv2WYuZkuqbqeHKM3uZCgi7JUeB//4HZ2Kv6fwfRuKzoXkCDvF/zl6STDLf7Dki8b+ux52Rfc'
    b'eVJ2dhb7CHrPBBWpek3NmpI5P6gbthJCnOVGe/+ts7NB3Aer7vJWp7oLpe4Dzn/KZbdyTAIqzH58vqRvefjw6GzX3B/3uF8uXb7y'
    b'pWrPjBnTANtjhmVx9b03ih/3eqv7f1IXC+L4BXZRfGF4iRy7iiRQ3HmzFH7tKpPeGhlXpiFjYazx9EQIqi3BqXehUAiEipKq210j'
    b'WLZk2/R6qcrpjGzkSghSyWnFvsLw6tL8VVlk4CJlB4UBVY5MGEVEMjj93pOUyLtvAOwTkY9zMjHyhN/w4MJkifiMEY/79zimnAgy'
    b'k9AVL9rQBWBJEQXJVKVBS9HgoCILiQnY0KeBDm+lUjbu3+xCDGD9qi4rt9Me1ejZ1OA5fimi/1M1+wnSpKyiaYqcnRcSIVegpOHQ'
    b'SVXXFfOLW9fG/PmUPYiQ0ehzQcofXylcw3b/7pCKDM7R2VXDu/Sd7nedC3/Cd1P2skdg9A8aMjkHnU1IkJ4Xnw+egKQxU0JwxWB3'
    b'EErLe3HXkYVJPrknvQBdmr94MzrzGiWTPs6wB6Tk30uKOT9BqQ1TFJLoY8NUp1Xdyxp2IjmjyrKC2XoGXRDZQomXUbDOhmnw0CgR'
    b'8AHRv2excZdupYgg9OnSuhrUB9Mt/c7MhqFkxpAHGZkQiQ+kz/S0Yr77LPMMiBwEU72zal48w7jdvXuGs4h700Fe0ixuMHfahxKV'
    b'62fSnJI0ZdBWbU3xhHEmQc72DHrY8hUTkGzmPILDu/hlwLf0j2ivT9q/tWAwOQ+DJwMVex5v1+yHEHkD0QxLEUigc1qIcCHO8r/a'
    b'xy0hwz5hOKU8+s6GPE8IS41Mv2kfUUUgpqGBNthyVMuOCudS3To+rgoBwnc9PlF04k9Pqpygh6fgBhbrbzA6zUOLGADnQEwgsmRL'
    b'g3wxLXirvmpcLSwgWOPqM/jEOwMKpHcP5o5Y8JaDq+xyoPBUlsOHAwn8N3xTKRoKZyHCQ/yU90jEsphGKS2CgTxZ6IIYTaB+pcvC'
    b'G09KsnxlFpw3Bg5XIM9EIaepuW+EBCWI8ulHi1wSKJ8XQzIP9WSJd/CdC0gncmCVlrLNkrIQ/zA3KpkeTGe8BgMlR1egO5hQowDK'
    b'jEHQgvw+adzme1jMl4ySLkPLuaypcHocjBf9nhPimqPbfx2Bw3Ddytt370bWM7gOps10bXxFD8DFqGuZ0mcNiH0hHomF18EWIiiU'
    b'lcz0e6JEq8Jryh4C5mYM5AsN0/cAZqoqD/PhYfh0MwIPVTzcX0GfDwfGmwzS4bgksWzwXgwybknZYXAwyAh0HfYM7y8CRgvZmNN7'
    b'os9k4eCR7hlCEio+EVtJWiV4c/WbvXdOhpuDqlM0xF580TSNuXEMZgoPTorqwLn4R5QHu2lPJSjJGOSBTxHaHuym/sIoKIzw7FTi'
    b'ii6z75ETUwuTzE2wOjUc5HRItfgdRsFr5lMlL5U0jCP3Xph0OJpFXtW9M2ZYmqFKOsP7fpy1rKi38I8OQT+M5mNsksIikkxNMgAs'
    b'mSaGSijCuCJMxeKjfgoEf71gqUkZe2+Bd+96P+mgI4ziz1ToD1NsWuOZzPvojDF3zZAl7XTJjYnQld3R5yjEI2/0Dt4Qx722mb4D'
    b'lkFjFXV01Z2uzv/xx2fYEBJxIndsWvffQzHITH2jqOhxzyQUuzD8h4U4fv8vUEsDBBQAAAAIAAAAIVzlcu08nhUAAJ9OAAAKAAAA'
    b'c3R5bGVzLmNzc61cW4/jupF+n1+hnUYD7VnJR3fLMk6Q3SywCBYnCJKXLA7mgZKotjKy5JXkvpyG//tWkZREUvSlkyA4GZuWyGKx'
    b'6qsrO+3adrA+vlhW3tZt5/T5nh5oahWk+7GDUcc5kiPtUuvBjdzE88axhtY4lnmeV/CxjlQ9LWAQhoi/5YN11cBkD34YeGHIhw6n'
    b'gT+28aMg5mNV8wNGaFlGZclH+lM21PgqCbIgF48V1QFGErIlmSAkfycNDMUxjUvCh16qtqYDDGbw3DhdWXU4WVlmYSLofe4o1d89'
    b'tE2bWl//+J+/WH+u6Zv1C3z/altf/0D6nBQVGQf+0DZ9W5PetvCN/khyKiY9DQPt+tTKa3I4Pvn+8c0O1/7Lq72Jj28rfKhsG6Au'
    b'jFzLg6GfvHVk/bGBl+yvf2qH1voraXrrf/7y1f76C6mfT4313+2wr3L4/h/HY02tv/6XGLH+RIGUHh53etpVbKPsDFPrhXRPjKls'
    b'wYzkP5679tQU4y/sSCdinP69Gfa0r4Dspm1gJ+cv36yPrH1z+uq3qnlOs7YraOfAyPlL1hbv1seBdM9Vk7o761A1zmtVDPvUT9zj'
    b'205erkOe1cBp+Jc2wxOt6+rYU4sMluc+Wq7dPWfkKQrtMLS3nr32wpU9dLCjI+ngeWDS4wpIcjp6pGSwZeKBEGB129g9rWk+2FVz'
    b'PIEcM+ZWzR4YMuiPEOtjaE/53iH5ULVNeiBNdTzVBL/sLOeVZj+qwRnI0dlXz/sa/hsczlCJpnFS64P/JNbaWfmp6+H7sa3wMMfH'
    b'0qLqSVbTQhAxfYf3+QtNOzikrttXWuxaEKRqeE/XYXL+QvQlBvo2OAXN246RnOJZnb+kZZufepD6voJ5rY/2NDClA8mzQEarQpw5'
    b'asrq36rDse0G0gw78ZzTlmUP6hIc4Wx/3VdFQZvv1geQeazJO1tjfun8Ze/Ze9/eB/bRLqvnU0dnUZh/tD5eQWCcrKPkR/qD0iNu'
    b'EChNOQ8q5J4kJQ9hHsSbZMd3+7qvBtjWuod/9pQUKIhC+oChh9Sb9vXgu/4WEEQWOJSnje25tpfY6228EhNVTQMKti47cgCKubiC'
    b'4D55gECgoTmp8yfPBZF0LN/6JjgmdHm1Wu34HkGjGGvJaWjliYEH8OOeosSkcQhKMLKvBBDZERAleHeghz7NKUrH7u+nfqjKdxAv'
    b'+AoSyxDEyejwCpi0eybH1I/xQNbISFj8x3winAbn0sz4rgdnv2N8dNjEcIqvHTnuABbhETaGWu2s3Siihx3HgOo3mnLQ8jbAEoCl'
    b'CFDLB7lYyXRUh+eRgQHuVOyafW6zv8PxAtYOKW6MVM2urGpYMgUEeAcEremTt7KyDl9paN8/uSural5oNzytt6GyTj90bfPMFRpU'
    b'k7M2cs/zE5n648Z1hQRJ8g4zHoCMhrzMDJQ4B/JYprASHfI94xxnQML2v8HtJ3z74yTEOM3VoxXDxxbEBbW2o4g4L5Stl5gP6kiK'
    b'Ak/ItZCt8q64WVxJZ+bhIzIjoo27Y4DF12NvW2sv7uV9pPv2BTViGviVdBVxAJMQ5H4+kmf6fcSf2ZooM6SkHFD2x41+/TpvkmSg'
    b'omDnd0JpHW8WFRTOqgHMGdXJlTVYOjy+i7LtDimTnb+BuMg7m35mu7Mo6alMoGFHE82Lmb3Vjtm7PSnaV+C7g/CJemQ9hF6W0TAs'
    b'YG6Y1wGL0VN7XcMROgW6TppiZnWb/9hxDYnnXeNHAWRoDU99GrmPlzaukOJaW0aGnyV5ud0CGQLGJNBJ4pf9ef1S0VcHMbNCzbko'
    b'qLQp7gAgdE4mQRTeDICB7a8DUIwAFQNI8yKEqb03mgFnaI/pJJESqATwoB2wd6MQPSHGLEG+t/Y2BnSKR3Aa9d9HI+MLvZcm9z2m'
    b'sQlq7HY5eWCYO4y0yaMtTh7IkyMQalOFpqlMZK4PbUHBmch67SQYuEusDSbBkEwbFwZceqVJDZMjyXa6iUu9rbLe6KAsZpXcGG3W'
    b'UJ1VfvAG+gQa+gBGT1uLUIfwAUlSA4/ZNZ1arqzHDowCLX4euhPCj6CRU/AQuGEcJcrmvQhCCE+Q+FBsS/D3YXIU6q6tdc4bwBrH'
    b'HYTclOEung2e+ejSWNxHl6esSUZre92D2NXU4Q5N203jOYAQU0E+cJsCXHIrWMRBw5XZ61/D/1FyY3dBoeH0FZmSJSjzfI/q4CRJ'
    b'qGuBsiMrfAMrhPv5WkFI0mhHphhizioFtZjTIG/8QN7EZ3TGdqpLvdOt0SWJFTt3ZRWzVExiRnOpyYEJE9ojWhsb/sG1jkurqIqk'
    b'5239jcwmeePCLCBoTg/8btRXgaA1LYfRxfy/UwV2UoQx62NXwTPvTjbgF/KMMD+9LLE1Wtoa6ThjYdluoI68Jxf3NKlZQD1aXsUA'
    b'z9VoH90NhehxkPuIDueu+pMOE3xcR4Yo2vhJtJAPoEHimBpykJgmEHCJCUAFMj/cqbPyR87yHNPy0kx5VsYlhGsP/JzBhvaD8sQl'
    b'MB1NvbymnwHGhdNkIHfO6/5dFQ3g7QPEqPMTEEGCN8CgLCMYxTPl0UBEs4gjtx6ybZ4VOUzJkIu+VBD/5VQx55Kw8O8mgdFn+F1/'
    b'OiDbrI9R7jx8T8czzoRrsuS7Oz20BtU5gNIOzicwNrntSLMQeN1DfI3Aznhrr1leobfXYJKGvZOTrkA9bIsTHnXXvvbci4YAAgJU'
    b'+FU5euQM6eb8h+e5BX22H8BkR35guY/wkYB2EStxH1efcQO2S1rVM0sW3hsL6zATFbg8qBHvcXP16bjG4DGGnCh5Wg0uLzgQqnBG'
    b'O2kjzL98ONChq3KGBPYD3zVzdlX/6lJoLEd4PjPvipkZ2XQbE297YolKrICtJc0jbC/DQtkeftKDU/yuS57DBWS6eiIAF7pOLqNW'
    b'484FkF/Y/4in1y2q7xV+Zpyde40cCSW3UXrZT3wfqNfsRRFmm2xEwNKlAbqNF2i8vYYX+mSxRuBGQRxOKEvKqMwNa3woiQjSDRfp'
    b'mIE0xON1VX+Gu2aCQ1VTtlcUGowExfPlSuvN/i4qMPp5W0mWEtVb4CZozi0+bII43mbqgQVgTcm09SInBbmh8ZFGfGZ9GNIiowNS'
    b'Fj7z84+0wxiegLlxCjqQSrIFz11V7PD/HNgzjMBc8Prp0PSY+AMEeHLtqOxW1vRtA9+kJBA6/hwufYwoVTxhB4Ww31VvvBgi+3fu'
    b'BM0DYTlZCWxmKanJsadpT0EByTD536M3ikeBXhubAQzde3sa0rJ6o4U2+bC/C2IVtzYy6682LyzX9YOT76sa7APLPjMupCgDIsPB'
    b'eRVhmcP3Hu1EpAvVidAQIJljAsiXjFdO69oEgxXWV9gQ/0R3CBVl3b6mPEm9k5h63fk1RtiADIEfRrqfu/Enz6iIaFSGjHHIMRbJ'
    b'CnOARZ+VsoU0zSjIIrXFWEa6cehGhoylwiDGQo8flM8V+xK1jq59xphYQUTdq9hyp8LP/TCM7YdgE4RRvNr9BqpU0LfU8RRKDZE2'
    b'eDkH8gzSgA/dEYmTeBsVsYSfW6aOV9e4L13YcflEuee2X3BDyjSH9yXSeBVwkUrD4Ochy4hb0jhWT1CEHBIrzNFGEm03WTADFkce'
    b'AwqoVQDmnxdVx72jlIPRpTz0AnHNDokAaf6IgK1QwJZIXY9WE6TluHeGCrDBfoAzKE89OmlsYK7hWCzWX0baV9LNsevOq4DY9zoG'
    b'E+HErednHHCc74LqeO3TwwzRHgJ2PPIITaDBUZXAAIsoo5jmYPVpsPT3JapEOKHlVsxQKb0GblQuFWh4AlhQgKZUBy5Ven3VjeSl'
    b'TnaoRjWXy6Ou8o0VsfwIa1ggLSsbE2ZeFFwc97G4+oCRfbBRNwQBeX1hPwxuTQhlswBGAlMMybdbbbNTKXPO4rPJrLWX8Ay+A3ZO'
    b'peaF1Ceq2B+GEgKYt0ZgVkXt14IMCxducfD2Z98ShAn52haliy7eZ2fhzL4N74GbJFuA9yRAs8Ti7VmLuZthcCGC2btjJQ2HuXij'
    b'8Z7Knv+Oai/U/AXBG/5tTgc4qzyFyU81EATfe8OqaNjVepV0UkIlb/gn/p3+yXJt1oyAFAhn4FGFxCkF6HDDkqjU4TOmWQt+aCCJ'
    b'eXtA8yeMkP9o8iO2wSaMDNGYlhXM/FgJ0LZGTt237UIpj2I8xvLUshKMsEeTMmTRjWkSsFlT1kAEz8y3ZUnw24dmnBX8tSeFfz8P'
    b'x++2NtJ8X/GRU38hpvL8yM/1mAr8mojeuWq5WLW8uSpEiy4ckxYtkjAKN//avY7HN2JHTGNK/rUb05Yoy8LNwtlSY+AEan1PmHg9'
    b'82MooQRazHgxaSgnejZz0Dl9vwM3tPJcNFlbThNp3l/B5GBhWOwYJ4L9DCeeM2PTleRQ1e+prD6aizMFBR42qQEbsd8GjomHgAaX'
    b'Zzs5J1ojgOSeeCGPhCSX8zMBbIwRqqfEsIH0LYrEz1fbRPSwbsrWskNcVq1DUzB1pXCQgD6p3qO24eyiaceYK7wQc4Hl1D0URZFj'
    b'cHKC0Wlh1Y/PR5jyYnMwd9tSb/zYJT542TEhZcnLELSoeFaUR/Kfy1PIZ+xj9tb2t4+ruUpvyk18Pm+tZYvH9AcrqCMr9Irn9QaD'
    b'UQc0eBgzTbyi6IuU+73F1GsxlLR9KeZYTC16AaW5l/W5rVwuQwlMPpcZXlh/VAMEjR7eo8sIyXj6PBB48m1FDPip+8y10+Of8ej5'
    b'KqKepqel5N+w22GEXNGoE0/+4jgy733ZgSezQFJywXq+FAv1xmN3mfep7N4ETneoA6ZLGC+QFRs1GRooUV9AfZUa0SrKVoHQiaT+'
    b'T95PzBcS//hybmnE6kjqC9Ar0yRHyk1Vb3ld0HttYe8nfzIscbktS4F84TKo2ekgaZy7PxCMJgx28wyge8TOa4e3E8oVxUgztWPu'
    b'RGIp79pABATFGaSEHZjS/Mc7S9cwLFoYQpGaFhDIkMj6cJxxqiXTTD52DkGPtyyB6RUuBbOUqPpaI/LciRxsbA97R/3IXnuR2ou8'
    b'8R9XUwdyQ+uVtinNJSNV/f3iPrEbXS/9htsAdvkPEO2FGztx7dj/PM3W2EzFQgjRS5WwRq0Q2BgiG3/y1r5/X4e61It+odVUYYLC'
    b'mdVkGjCQQah6JqdnOiWN9WobC7u2BrM+ThNwC8MFl89VXUtqLDKIOn2GnEXUT3Nnkk5M6UzRFy/SmQ5PTfOGyEjbTwlBfelKLY/s'
    b'EwLg356wexKPrjO29t1RmPVn7NowBL6rEj4up0YSWlYwjQKjmzb7HdZRWNtTBT4IoPrwjlEm61kwYbZKlaFQJE89mRa5RelBWH32'
    b'IO9YVs/dAO+euW4gZt8yrhn6m+UjpAn8L+J1odmtUq0payd74A8cCJA/+ZzMoE3eN98O0tTnXVvXmCkagQIri8TinUbxtBwCrqHV'
    b'cOkf8iyzVj0RLfHkbRSjaV5YVZv2thd2tWWAMHaNPpq0ehQuzPhEBXMAp3IpX4XRwR0+k+SoqZ9Imkz4wdyfTL2Z6+iexP+cr+dS'
    b'rCHpS13oWwrjeFPoz5oLMEp91Y8CXzcfSeJuN3q5g3cw+wEmfIN5pX01jM7/oer78XNzOmS0u90KImfYXWMHu7zSlIIgm9Irw7O0'
    b'8PRTnsAGk7NGh6o6OkLMEBSbq3MTBXNxbl7aWJ0zdm0b+7sFaXO96h/t7WYFqXBD4jyL3IlolcLrfY6Sn5RlAEGevAS/I6S22JlB'
    b'4kKgFsutn4ZOvU9dTJFyPMwQ3dGGuGhjVJSt8CLfu8OaGfplTXvJZoGMIXIopRqDvxAvwwRG1R0TsVvqgoOv+DCeVwR6unHjRtk2'
    b'Pt87fabaZeG6Y4/cFOD+szcBkkVMiK1kyhIiPr/UYT0bC4hVzmMX6FIOMTukN7bKTbxzpYCfbMJz0EjG5/s/vAgzKUHyuFILjHIP'
    b'SMIuPKAvjH0FE1uPe/SDLzRvTQFjokkrSAChsUFtQz9yo9wg68uElLS8wa9ZLI8GfUTq0J3K6Yrng5+Xno26Vlk95+TIM6YXL/kk'
    b'rKcai9XuHIAHYRiEherquqVH82I7213R67IsjC4iUEYTKMCpHtTmKck0jdkO9WH1agfLPE1uqQiCULzwPm6kBN4CCSMOhPKxLFLM'
    b'0oKfkcRNpCVyQ7xogw7hNLK5lcyV+z0ZWLm3s++LvKxM/+VUgp6CN2QmMlI8gykAjbTF5yNBcy+1WrKkzScaHIOj3vCm5ujx1pte'
    b'TlMoUfdiCsGjKCiCjQrRiZd79Kxs4mYT9ybcRBut/ufHAfaMKOGP7O2fv5RtO9zjfd0R7+kJnaI6LE5tOgpkPmvNlqmYLh8/wM4z'
    b'ulENaOKex+dMLZzi9p52XRkYQTsUvPO6bknBmHCSZCJ2eeD/+wMtKvIEZq6kXQ/iCE4xpq1acenZ4b9gk/mK/eECtBiUJTjwMvXT'
    b'eIkZfiRNdeCL46/gMep9Bpb1+x/0nd2n663xmY+yaw8QmY2XsWNTVP6/T6zVzUI7MD7pSQ8yx+v8ZdrO3HO8xY1yylP+xxfmPxvA'
    b'W+NgS9Ld4qm1er7KOjZuzkNED6bZLKYGyVFAjLRtwsu08ZdU2papd3NwKKqCsoFylWqfN258vvCs2vkR5M7Gq8i+5LPzm9Mw1cSu'
    b'2xoTaq+QWSy3vIuCd9xqjYYS/9VmSbULgU2tXs5UtI9HL2fp3toUHKtu18ikq1eH3PPiLpjYonSjK9ZmMlRBXD0WX1yCk2/4KOfl'
    b'X5M/oyUE03Y2N9RNIMkN8GTWRIPH7XspKLHKPQnt4sOFlIIaD/HtXC7jXU6MnEUpTu4CPpsz6QBV+Y5bRMf7TFFQOK6ScyeiLb57'
    b'qRCjHZJWHpRT9BPfwwtYEblXsEJIAF4Mnpdkdz81RTAYuGllEXu6S+XUbJmAl7PhEqycq5ArBmNZT/cwZZ2Q+wGnR8ZbJGez7ozo'
    b'4B6VK76WfqtTXUlTJfnFZHl/1kT0hWtL95V8vRH/VM0Yy6jX9QdmdkZwhjmUaxqyzBvubywycNHypubIK7179ELD6MV20ZjJhwlh'
    b'RKlaXoXfoBhTFhc8pw3v4jqrvf5aE57Pd3TWWuJtpf3dcJ4GrJksoLGEI+Iavpa56q3fQTWweS5RT37CXHbQyFwUCAynJuXqtbv1'
    b'kQo/mMq/DE66glzS6oDHFQIu5rT4lFyQctozL8JwqVNa3nl+OEjmX2/mFk3d64w4NSE3kWdMsMnKYRBHyX9RUyEXLS0PEuYIWKQz'
    b'5OwBPx4926A/MRfHR99QiYAX/sOVeNydHuCosmhCOLO/VsVDJA2RJxjb8AjCYKyC2em+YEc8s/2QnpAgffzTJZH6khzf3jIlrtGE'
    b'aARJ6njRbWLiNLkTV9wr7baoXPWQeHYh7uJfOQe/2d8msf82XeyYgy31j0bJhVPtF17bAk98T14qCB8x5SH/tanzl/8HUEsBAhQA'
    b'FAAAAAgAAAAhXAAAAAACAAAAAAAAAAkAAAAAAAAAAAAAAIABAAAAAC5ub2pla3lsbFBLAQIUABQAAAAIAAAAIVxAUSKOEhIAACou'
    b'AAARAAAAAAAAAAAAAACAASkAAABhbmFseXNpcy1jYXNlcy5qc1BLAQIUABQAAAAIAAAAIVx3VurYyBYAALY7AAATAAAAAAAAAAAA'
    b'AACAAWoSAABhbmFseXNpcy1leHBsYWluLmpzUEsBAhQAFAAAAAgAAAAhXHQsyiCzBQAATBEAAAwAAAAAAAAAAAAAAIABYykAAGFu'
    b'YWx5c2lzLmNzc1BLAQIUABQAAAAIAAAAIVxu/rc/dAcAAEcQAAALAAAAAAAAAAAAAACAAUAvAABhbmFseXNpcy5qc1BLAQIUABQA'
    b'AAAIAAAAIVwgeAhJliEAACJxAAAGAAAAAAAAAAAAAACAAd02AABhcHAuanNQSwECFAAUAAAACAAAACFcvbYAeJlkAAD4ZAAAFAAA'
    b'AAAAAAAAAAAAgAGXWAAAYXNzZXRzL3Nlb3VsdGVjaC5wbmdQSwECFAAUAAAACAAAACFc7u4fzWEKAACSHwAACAAAAAAAAAAAAAAA'
    b'gAFivQAAZmxvdy5jc3NQSwECFAAUAAAACAAAACFcb96WEoARAABsKgAABwAAAAAAAAAAAAAAgAHpxwAAZmxvdy5qc1BLAQIUABQA'
    b'AAAIAAAAIVwt377ADgsAAFglAAAKAAAAAAAAAAAAAACAAY7ZAABpbmRleC5odG1sUEsBAhQAFAAAAAgAAAAhXF+HX7SZBAAAVgoA'
    b'AAwAAAAAAAAAAAAAAIABxOQAAGluZmVyZW5jZS5qc1BLAQIUABQAAAAIAAAAIVyJWajdnAsAABYoAAAIAAAAAAAAAAAAAACAAYfp'
    b'AABsaW5lLmNzc1BLAQIUABQAAAAIAAAAIVw+o9K1+gMAAG4JAAAMAAAAAAAAAAAAAACAAUn1AABwYWlyLW1hcC5jc3NQSwECFAAU'
    b'AAAACAAAACFc8Srr3SYFAAAkDgAACwAAAAAAAAAAAAAAgAFt+QAAcGFpci1tYXAuanNQSwECFAAUAAAACAAAACFcbLZmRyQMAABd'
    b'LwAAEAAAAAAAAAAAAAAAgAG8/gAAcHJlc2VudGF0aW9uLmNzc1BLAQIUABQAAAAIAAAAIVzLEKGUEQwAAKcgAAAPAAAAAAAAAAAA'
    b'AACAAQ4LAQBwcmVzZW50YXRpb24uanNQSwECFAAUAAAACAAAACFcGI9+xjoiAADbVwAADQAAAAAAAAAAAAAAgAFMFwEAcHJvZHVj'
    b'dGlvbi5qc1BLAQIUABQAAAAIAAAAIVxmsJc2uQQAAKAMAAANAAAAAAAAAAAAAACAAbE5AQByYXRpb25hbGUuY3NzUEsBAhQAFAAA'
    b'AAgAAAAhXKXnHkcfDwAAJCQAAAwAAAAAAAAAAAAAAIABlT4BAHJhdGlvbmFsZS5qc1BLAQIUABQAAAAIAAAAIVzlcu08nhUAAJ9O'
    b'AAAKAAAAAAAAAAAAAACAAd5NAQBzdHlsZXMuY3NzUEsFBgAAAAAUABQAiQQAAKRjAQAAAA=='
)

if __name__ == "__main__":
    main()
