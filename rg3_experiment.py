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
    b'UEsDBBQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAALm5vamVreWxsAwBQSwMEFAAAAAgAAAAhXDxtohmKEQAA/ywAABEAAABhbmFs'
    b'eXNpcy1jYXNlcy5qc6Va4W/bRpb/3r9iysNG5Iqm4wb34RxLRnfbLIJr0iJZHHAQhICWKJuJRHJJyk7gCnC7buGNk6vTjRslsH3O'
    b'nbNpe8GdmziNc5t+6Z9yH03qf7j33syQQ0re5nCAIJEzb968efPeb957I103WK3OVt9hTOtHDovi0G3F2vl3oKHle1HM/H7c8ntO'
    b'xGpsxfXa/op15XfnLnThV/R8ZC843eh8NqDn2FE/pAENaGRs9YZza1a74Ha7rrd47fduz9FM1sVRs1r643fp03WWbu6cHK5Dc99z'
    b'Y2g92tAGpjL4kn3z2kXvutOKXd+79glwxykUNi93kjtrLP38WfrjDku3t5P9Jxk3dukTWxsAt2YupNfvLTghiOg5K+yiF3ety9Ry'
    b'wQ97dqxrN/ypf7wCHFZ79k231+9dCG2a+wN30Y2j2XMDI+flRC07cIBX7NyMUZtXQYneoo6vhhU6QdduOfp048xcXas0pxdN1lpC'
    b'Mn1VO6PNamfsXnBeM7U5fO7G+FjHx0V8rGgVePxD36f2Crb/3bl/OK8NGq2lpmHQPnX6HskGmm+7tqcv292+Exm0qYy5Haa/y5us'
    b'ruMtxksGC524H3qghG73PBGJ/sgPY123zQUyCntqweDdYmPdNizykh0vWZ2u74d6gev0e4JYMC90/uo9Ni9aGsCmyWaZnr9OzTSr'
    b'Sqcx/R5yGqhL+0Pf9mI3vsVHmdLI5CLFnHwPLTe64MLOO5zYgKn5dlsdvru8uSp4WGglIJCWHj9O97dPDr9m6YMv09072pgUi6Hb'
    b'1pccu+2EkclCfyUSFliSozIX2wtdh9mha08RQU2rVOmhWtHqczHygJ+wXqkKdlbPDvSlWh2GLrGo5QdOTWv5XQ0pqpW56XipXjGs'
    b'677r6ZWKUaXZGMOOsI69nOGC374FI1AyYthyut2ImIZ1hTH0I2PqbZxtSv6SK2w49lhR1wXDnTGIFSmNWLWBkt5oXLsgFxeo3EJi'
    b'wS8qpV4ZUyvM03Z0cHShTZPBVndhl8HuYseLozH1RhwJWKtrR1FNAy237MiZCuww1ljbjpV31DywBr3zDqCl+Yo7snQOFkWzosD0'
    b'JifHBjGflF0VHiAQpnEu+W1AQT1yPHCiK31PisxdJwq6blzLOi16N5nbC/qxEyodokV1u5bttV0Q3YlqDbFBDW30xd309sHo9jE7'
    b'eX4IVpt8PkyeHWmmGG9q7VhrmgXCZG8nuXsw+upZsr/BmxTysFMmv/TRJ0p/rxsAQTZ9unuU/Ndx+nSNk2luz14EOBZkBYLfXr6s'
    b'ELQ8T2sSmyZZld7w7J5j3oCTxeyhCptGrb4q5uHrB7Dvd+Nafvhce//y+x/989WLV62w70WNBg3mGuUsuPFpn2pG83yB1WocmB34'
    b'eGbsDWqcsdXy+7DLRcK24/k917NjP6y99+s4qHbg40kaYYarJLrC0gwBUWD8rOAsXs3OzKzCEOAIWU6rTbPs7IBzHxgKCtfqC1Zn'
    b'ZsqGLw71it0FsMZY5/4Cbp1joVxD7DrtWm48VsftwlbqvVq9B/xqtRofVVx4r4bDABNM0EEHrD6q9SxYPwzxTLbo+21s6GBDnOmj'
    b'68RsZemWfKUTB0flEkn2dtcOexHNQdsf1uohctNODnc0ARpw6mqZVAwZ17R08yDd32HJjxvJv/6JaVUhG41Lnrxho+0hesBXEEns'
    b'PUarS77/6+gbMPOXyeZGsnlgsfSbe6OvN1g6PEg2X6a7a8BEJzH4AVWfmQden8GHwRmrGVUuaVVLh2s5F02KNWDg7A6tlJg4y054'
    b'S64GVEuKYmfOMHj34P2soeqClpR8/23y530GywK50t11sbh0503yeIeN7myBV4+2j9gvLR353NuidW8PYenJ0zumXK1WJUGINn2w'
    b'RfrZX09+XAPU+Cl5cUTj/7jxFgvkWoKVzIxvanwrcNAqhLlLQyNttJ0YpHXahtxuHizpoaA2qhpImdMVLeHnV6ol8NkCB07LCXZN'
    b'08WofDQ9ofvg3RqZ60Qu3AFgQM4MDB98AzyUZrEgVpiCBc/yV+jM2aBmsFVVh9zZSVvF0oN70ETOJLdO7FlupCeHD9E0042h7CZD'
    b'xXksBBswx93hJFMmCuFHsPu7R2QWd49PIe9J2snWnW3/2NL+ljGKFZI1VLXJ6yOrQ9eToBIYRe0IuZLb98tyH6UPJhkqDyUmyowS'
    b'F5Em16FYAZ6cmy/JAnFfposrMosyEFkZrNg0oFVVUzyngKc4YxnvsC0b/vMrHF+GIqafvHiZfPXQIDAqnTuVuba7XJ9rx/Usgpmb'
    b'hre5NoSAkMD53iL00MwUu/AWNhf17G63fmGGVapk+VbsX3BvOm39HEVpvFsJAiHMCmw1xgKFanXciZ19lLtShQYaCWQQ3uH00yha'
    b'RRxlShCz4ETxmJ+ZbMUPi+2KX3NtQG4AlGo8ZHvRCjgvaKGryEbHYYRRLT8YtXT9h+T2E3SF9NEheNRoe0c4hWaiNMY4YfL5f6J/'
    b'SCoSjlTT7so1iZAE4msVgnBr4Vxt9GhvTe7kaBm5oXuGya1bNoszlJpnlK1oFnIuZxlCVa/l1HiMrFGAE0Eg9ffoNVxSlrxeP3m5'
    b'BY0SPzZ3Rg+G8mh5sJWug4N9c5Tc3spgAbSyvZeuH8KpOa/JuI7Sm4Ym168VnWS6eBRBf9E7sn7enI+/MAMxISVLmYCPD09+OEI/'
    b'VJchxIaA9uTFG03JcYK6EsWKBaxJsMT4FxK317De58PkL8+S59t4mmIp4NF3o+3vJPZkwtAWi5XtPRsN19Odb2FCWubhGpyRBJqP'
    b'D0cP74+++tPJq/107wvBZG46gNymkOaucnM05UYNxjMEH4KDrh0Errf4SejDceXoi6HfDyB5dMLQD4upQsBJIlGbuASmJWaE7JXp'
    b'nKiByRKqtMn8Dvt4ASsjFiQroetEgrkScSgDV3mePcBhOF49vtRKAQ9oSvk0sMSkyPX6zth5arthTYzNou/iafmuXJm1ZEc6DgB+'
    b'WVvkxNRmCgkhnJ49C8E1fHXwqQNPA4VjNnBRDDRQJ81qtYjDA3WvGpZlZeP4NLrRlAFEUKsHDdqQJkYPAThnNQA3FS8BvniG4F4M'
    b'0sWwKVuO//RTpi8ggwU84qZ0G59tfIaubA22EALQcGohf8bRWdeM0jXTNEQMUjSwhb7bbeurWRaJiSWkW/TUdiEzsm9dbA9KGanf'
    b'D1tOoah37eqHl69+fMVkwZIf+8WC37V/unj14seXUX3tfkumS5xVx7FBvc5Fr+3cJLuVFUCJi3wuS9BhxOa1iVrv1OodC/aNojb4'
    b'NQrgR6v4Dciu+IJcmeW2OX/dbZsubEIDfrN1g5yQxbjNZpEh9wzgtgrW1WiiecF3h547+DwooDyPZ5XJGwBgEDAdILZBdrv+w2i4'
    b'jTh4tHFyfDiC+OTRdwIcm/K4b4QmzObHdhfN2bkZww9JCeacSafk/7AqcNcP7dZStrJiWscDFBAqHxSH/XgJVmtSBfKC7XYL3UIX'
    b'QjuiO9MtOZDbLuWBsBdAJOaaZ3rGeJ5pcaBhuazjaRgaF7o6vCv2tBI/rktgyW0LNqspMoDz2eGDe0NObAX9aElfxQ3lNIropigj'
    b'zhatjtR9PTM1aaY4T+N608iRA5GIL2sM+mT+gvAkshNDGgHhkxTmtP0cyzKifq9nh6hJyWYxY6MQCzKL2OYIpnTAPNUaR+NM3xMY'
    b'kCAZYaYzo4SJBZ+IYjsmlxhMPmVoX97qmCFOtIFlDNCvmex6dtGgashfiJxw2UEPJ37cbfwViJMBeATuwQZKkC6fSLkOsqLMrOQp'
    b'IkhT1MVnRXlcdhuDTC3GeMDKM3ghVQTwLbhVRUMnyNiLlEEhDsrEcvT50gxXIHyslaeYprkl3wKJZDwt5lT5rTj2jQ9EzSYfOien'
    b'EcFGTSGbRx+eRadV+YgTsnZ62MKjFj4Gaz+xfcOxV2zIDzWUOgaTg8fz2fWD4FguUHm/A9FqopNOW/HYCUzm/cZW+oK8zysCS8+N'
    b'Iqd9dQmOY/iKa7nGI7/n5KbEnQ7OGQW5qUiQmZmIefRlAt1lIJVzCjN0M7xm2ZLxkMwVmhkjIGZJMETHwmUXhZwTrq0oNqcIGikw'
    b'yN1e54UbXiiCNOWz3ZPXd7DKxdeRbG1BcHryYp8lyHNjSPcXhWxZyeNn/79yPDw+OZIRNBKNvnwJFIVqm2a883+dLnl6h5e+MPXn'
    b'dQI4a9loez19dB9zt7xQlv7bZ6M9PHEpqdl/OaEqkB06bbDeqJbdHpV29GzTlDgFz5DG//xKq55GPKMQzzQzS+D2fqodSBmw7HAs'
    b'FMqLMGT+41WYLK85/Jqqgi+OcGBWcUG/UEsmuV9QK+pMTCIKiRN2R9kcRTyeJ/7iRHFQrI2oCynLFMjK4y/UG0ulmxxP8Brh+YbI'
    b'DLNMlmedlJUmT/a5NulaEnzfa+szZ8/+WqIe7OmvTLmok+drYHCnDckxEwdNqoyp50Noezewvn7K7Y+o1guMsuPWUuH6Biu2Mnnn'
    b'9dvk6d5obwj4mUO9LGxKCMvPc+UmppwZgx/9Eq93T2WW39qczgyQ9a0Em7DEL/+cvv72VE5lsfgtUeFkgjTPaV/B4otQqbhD4rcg'
    b'MujDKySp6mKPPJapglduxaqvbCG2EIAOgFW5Hka3hHh7KErZEDvjFWL2nmVc2GNk9bGKer2BsPg/a/e5JxYrPnyRH5bqPrw1L/Fk'
    b'pRkERQZomj4+xKzknlrimURLmAJbOrxfKP1gkYUjOzoJALOKBhJKHm4DFCVbO6ySlUkr6N+7stbELn6ALg7QnB6s8VGAE+v7oz/u'
    b'UvlNkW4orjhIHhK/gFFUaZEVIFGX4gNkfQjSLj4nHHj4ota8GIDGaHisNc3cZMxS8bpQHZskmdSqUXRmHkiQEb4fhvYtqxP6PV1e'
    b'9TG9IbKEZTJDed3BQ35zWcT43ADF2/wyD/CpcZbsQuniMb3SVzQXzvn3eLMubYUq8Er5bmcfg4QX63mdEM/Nbw7gIP0ieTLMy+F0'
    b'uFLNfmJZUGWnldQJ7+qVNOIskmR4IpqaZq6+0p6pVflMYj6MtrhYDxyup3vPFNMqwyCFGSU0wxm48eQVPTa6R/YLiqXHTX71gLGP'
    b'PHMgBjlKNl8rEQ+EVzAWCZOdv45XB1Xkp5SDjKWUPcm/VRkCwjDVIrAaRy81My4AmGVZec7F+UTmdRgfWZ4SgmQBDeAayZPHMZBZ'
    b'VaHZmxufY74ibwz0ShVIyNUZAER6/NjIbgtmKxU11pvAZvxvNdyMjQnYJ+Tq4d8usoq30ob49+o4+ffXaBvp+htwXeCLpo6H1B1h'
    b'Sbj3o8215C+HmWmt5dQ8rn2TPN0AI2fJ5rNkb2sMCitVGYNUK4R2GOMhlE9Apczy/jY+qUEwxknp9kMu+6RoWCHAqFMaUeYyihbe'
    b'LpYfKhwLnpQ100nxeiN9fUyQ/N/w9jVAhNw8woaNHdAhcMfTAE/z7SHRbt9hWBd7dJTcPaS4NXcvECN5vEauAhAr1E/JxDC5K+8m'
    b'f34lHR/Cx/TVt+n2TxTxf/8TCT48AJTCwBYn2XsCx9e/yOH8HmGyB2blUeem3Qu64HNgloDQdEVT/NuWeq8DkTzSkTthZbJeLlm4'
    b'7aim2HmpyI0FvNLf7BrS14kegJLjiTCPs+TKHPU5vperSEL+GrKGw6zfcmTh2bbc9twCfM3bswvjtZDSxGPxiWBsUZzCryJlECO7'
    b'5MGlJJAZnEia05Ipuuk6jbqUTZmZLDIAnBcHDsCFuFBqlus12UI5VNDGcsiUwPl2HsqjBVy/ONN4DDTmtdMTnatwzvEZ5H0XNzL1'
    b'RjWo419MuPvKfEaGTuhePNJKn/8HCpU+PS7d5aG3/XSveKmuIJtyG0b37z9A8nxIifL+OkZlyePdyZdZhWsScaU1y1McS1xwZVeR'
    b'sl2+V4sRa1WJSKoqeFczP2xggdjEOjJ4Q+guLsVlCAen34CVA1Qpgzo4qEODVvBKG2MOFeazQQP5D8P8/uK3dkRXE6t0VwIEAwOv'
    b'1f4XUEsDBBQAAAAIAAAAIVx3VurYyBYAALY7AAATAAAAYW5hbHlzaXMtZXhwbGFpbi5qc5VbbW8bR5L+vr+iM4sNyeWIkpMscCeL'
    b'NHZzThDc5gX2Yb8QhDEih9JcKA53ZihF6zUg24yhteWL/EKbTiRFusiRHWh3GZu2ZUTBAfkpd984w/9wVdXdM91Dyk6+yMOZ7urq'
    b'6np5qqqdzeZYscQu/ooxo+3bzA88pxoYp+F31W36AbP9qtWyWZEtW422jWPPw5DmQpZ+5wqe3WpYVTs7XX5zrmRkKtMLJqsu4rgs'
    b'EgWybxqzxpvWUuu0YRpz+NwI8LGEjwv4mDEy8PjntkvvM/j+12//62kDpl/KlauLldzpX8Fzvd2sBo7bZH7DqdnZwAkatolcBnYz'
    b'8HOML+fZQdtrssycb/PRNSuwphxrimYVjUyeJuYzRmlu8e1S/HNumn5JcvhCUChlUBqXNBYCa75hZxvWvN1AFhrtpaZvMs9dGeeD'
    b'hjLLAxZoPLJAD8RCsGhbNfjHo7WJTmHJamWrxRJMXWR+1W0B1/DJwBHIVrBYyuQK/+k6zWwmk8vTaozhB6+EXznBebe2CjOQJSKY'
    b'LXNuC4VC1W40/EqOVvBKyiowGFcR3PGVJH3QB5xGtJZpag0+LtOwmsYQ5yT9hviBf1EakyS6ZFt+27OXUPhZ3276rneu3TTrtgVy'
    b'tKVUuU5eFG99s+W5tXY18C+Bgq44zZq7Ujj3/tsXzp/96PzH504rU7hsYZScWqjD8A+aNfuzbL1Yqhc+tVeLxaL4ir9y6vQFz223'
    b'fJheLlfMcqVisvnVP3GDYE17hX0IUhETYt4LTg1Wcb2zVnUxm3VqpgMivyjEycl61goQkJsoO7VKmTNaOS3GOXWWfeOj9tK87RUc'
    b'/z2n6QR2FqblckLDTmsEhZEyPgMHFgL3Peczu5Z9O5fTxwZeG46+qDBMb8pOvDjfdZleVwqttr8orF7jTkiisGj54nNOSqfg2wF/'
    b'ZwrBxVPliAU5Iqet44iBl7Rj8Bctz67hMYAaCwoVOMlGAJvNlk04Uqdqk26Lx4K9bHurWdpJsUT/FBp2cyFYzOUEJwXYfQCzLdOq'
    b'Ao/z5nwVCcxXy6cqYuyUpfxgf/0rg48z6scZ9aM1Na9x7QILDauFoib+wWfCedvZrN9eMjWm4UVe/EzWM2cENeFSLvJjMTkxU1C/'
    b'FJvU9DT7d9tugV5a3lSwCLq+6DZqaOPwyGqOH4D7bjswfR4dKAioyUBNGXgO5i9ZjYYNPH/4x0/EjILmevGVOC9hkqgD9ALMZwa3'
    b'L3+ckiqqRwxtL/RqrjAzM3OKneG/QGHPftZym+AIHKsBastmJQGh1XLYJ55ddXxgK/u7HFdu3aXYngfW9xmEHthS1gNvApuHaLX6'
    b'Qc1ccnwfSOp+BZ0lnJInbJfcprDb7EV4sKpB22rMeoqpgAeya/QGH/CFT7+47OD3pZymCyue21zANdAvC8WF52IJ/hCJN4pFfORL'
    b'5YRuWuY88CD09UMrWCxY837WKvhTxIs849xU/G1+7BtpJuyr0HCrVsN+111qgf7AQKems2gLiaGZEbvkKhMuBWtm+tsbysfYKP/g'
    b'ug3bamoLYEQG4nIdkjNRKHOwkY2PCV8Tf6bYe7LEGTFW8fp/+uD8Bx9/VIjdKZ9cAXOzfLeZmzWie7dGt9cNk2sxfvZzphT8GSN8'
    b'vh5+/TcjHlfRuF6yvE9tD42Yz9aEywc2bJQesN60SAGLLBN+9yi8eRRtr7Gocxx1tthb7wz7W+HeFuOrsWh3M1rvhQ+PWXiwPzzq'
    b'D5/uskyeL5bPwFcWbQ+iq5fhb/h4wIZPfgyfDmj41c/DG+vhjf0Cy5yOLVFjCy0yp3KULxJDd3bFssP+GptJFojuDZBFvv3o/mb4'
    b'RQcGdsLna2JdHB99eRTuHkXXn4nVxeJ2A9Bjaqlrd6KXcqMoAthetL+G/N/YVzgIr/wj6vZg4yaLdnrhdz+I1UbdmJd4ssLs/fUx'
    b'JoSNOcHi+1bLLwojL+ALhGmoboGtvXbbgTrValjekl/M8MMa9m/DQix8ua7wkcln5QKFeisfPwdNADpwtizavwWD1DESosFXE6lF'
    b'L4+QbnT/Wnj9rk5aMonT4ucUaXUMvoaTUs4nvHI4JhfhbTlwNkY31sJv+3AAW7Ruj402NqPdrjgRwONzLYB26lkCgGslUDCLBizj'
    b'3RmBhQ1BhB8TsdRfG77ciL7aDW/2WNTbhwFiTcMsG9GNrdH9XvzCGD5Zi64cwj7AAo7hNzecmCf5m69iVEzkIZeAU+R52L+M64QP'
    b'gezW7qjXBS5Qn7lsdM6inYdpBtejHWlRtF2IO0iVToqY5eToyGg34gw1RaSZCihHsXGlEkKcEKfq4NFcz89eXHJrgNAT8OssWQv2'
    b'OTVuXdIDVt3x4G+R0cSCs9SCaGE1qzbgEZM1rSW7KLwkDSwQsM+ZrA0oUv+CbzRvdwLIwLVOAOpIZ1IciWEPMMU/A0B5D2AGm7eq'
    b'n7LAJeBRb8OLwCakvgi7YCuLAEuarlyuJqCtW622PZ85TTbvgvZVG5bvc4wS+2kbQYKfBBhQUfEEmAoOtTxjArbCoENBHFCXhtjV'
    b'qO/kZBxz1GEy+IN/pUc9fpYXXLfmmzW7DvmjXyGREUtaDAT7rQaEZcXAiSsJUJET1jbuqmA+LfdLZzfcFRD2v9HS5zGgASECD0uQ'
    b'swG4lkyhNDSaMbDRN91uWsuuU6Nc91UsxdNLxTEWJvEZeFbNdut1IKoucYZlyDPzGJrJS3Y5AfKKFCPBadwCr7OzF20dh7v7FEH7'
    b'DyicvDgKv3mJ3o/7X4p1z7aiaxtATlmKaKFfFV4k3Fjj8YeFm4+ll2Wz0uDJJ5BPC+/sJw5DRF0ZCntq9BMBmXPBY2N47TZExMSr'
    b'sFGvE+0cpjwZLAW7YOA2KRziPtdhsehgjY0edKPto1EX6K738P0JoZIcx0fgKEC+F2vBLLjhPvjX8EovPBwYJvPqs0a4sxXe3B99'
    b'cRjuApn90fUj+LDUaM0akCQYl8rJ4RK1ikr/L7bnvtsO+AEqBqQiFC1Nt7AIVVTnnWFGjFm2OC5RUdCVAcpXCz5GfBy6yhjR9jFi'
    b'GR3f3NgHuuJkwoON0eVjEj8itgSaPYe4cQh0maHBtugBnN/BDko86l4fZ0SvQJBfU90Seuh8hmGs5f5ppkI/0RvDQ7TXH34/EEGM'
    b'wpEWNBGaRU/i72O+4RzB3rQwM9oGCAC+CmSCeL/ohHvbML476g5MKS8uQ0QsPPZU3TbEA0Aqee13vZVLG6OwAbBHAMFcXKN7qn7G'
    b'p8clls+8ysoFJJLuNM8xVswdd0Tj42VI1tATR9UnmYrV9Fdsr5iZqzV42CkajjXVch3Yp1GaqznL8CcoRd8cR1+CwT9dA/HOTcOb'
    b'uVqtNOcHmC0BGBBn/tMLNvr8JjcnxPvSDqnuKMfGKMJvWU1l0ZXFVQNxCaAcJITQ6dtt6XYuH4ffHjLyQxLEglrDjx0EKtsdFnY3'
    b'TF3tUQRjOg8bIc91/WG4+5B8DUdNo8uHwycbLLz3CNOFvQ0V+yCfJdh0Df+AQJQtxPLp7Uf9Ryz6CuDT0QT5kAdQpPCavYuj5LpO'
    b'01IswN9GKaPjEqzwyoq2XyzxfxNAq8ZB/g2U+H/X7mTy/Iv1mfZFGCzaJ5g92QqAwu0NbVHPagKU4/UFDq040OBUCGyUnTOGdiyY'
    b'iarWZpgap6S9GZNvRxDK6TkrrYpLCuQvYl+S3XDfAe4+6j0SqwD8luubCoxNa3B8QCw62gMbFrkSD0FJYBYlxLiYpRqhAJVqeiQY'
    b'SjiR0VpkYsDog7uKgeazgsiZDOM6epuNuj2MXwcb3McQXteiMtjA8Nlh+LwDI+HEYLVBuPtMoToritZKziOSHM0BUxzn5i6Sey4K'
    b'Fj65G211MMvh60D6EgtJSihOfAh0fA1fQMPgOdy4A8+Q4MQao2UTGJ+B1Etuot93oi/7tIXdDpcRBLRrGxTzP78RHQA42NkEd4Bp'
    b'DsSo8GVn+GxT87Zjh46iGnUfDX/oSbUgpuHAku/CE4QH/wUoBZMnuTTkUDeouDF8+ijc2UynRVopFxHf2WVQS8hXFA3VEI4IErfX'
    b'JIwRyRd4EPAewMYZTUchRuNEDrlAN0RYPfPqOAuUpHIcbMDZ87DKUkfdQZWYKMGkxEO1HaELeD5CjgjQvnw86j5WhaEeqmb1JGsp'
    b'4Sv/QLpaLox7S4yRF6PGoTSVjmIbTTLb14XGhHIaA8fEqAhEBrVJpzKxIAMLSOiesiTS4qfPwBqEsSdYFXfd2ScP9fxxdACh6osO'
    b'MEV2dnBA77tdiEYYXUfgB5Rd8fO78VLOhNMb9juo1mRTcibX3gdRt0PYL35HZYMBop1v+6C8x8gdCv7GPtlZGkNLtyQQWpxEKGYk'
    b'HBmxAeuHT+VyQH4v6uwSa0D+8JhppQ8CIZBj7PUBbkXdYyYNrkOO6xXAftzGUO/9CeWBAhhb1c7OmG/nKArVk9JrXRYJ6pACNgLr'
    b'95/EDaR3UsEloZeYL7rSe/uKCUT9o+HTXTCYVGIC2t5/HD7pavarARmpHV1pUShmAWboXKTV4ksSfP/u8H8QeQ303CkVuZJ+qQxg'
    b'wnvR/EcCIcVWPYj9XkfHSASavnuEPuqXwqQJcYULDJREyGD0xd+GLzDl6Yb9NdTVYX8TPDtF5bIYDsEjPSz7+09yytCKSSqgRRBe'
    b'z9rHehbuBVw2xBNMHu/00ROGNx6Jo0NB3j+M9m/Gji7OXkOI1Fe3BYhT1bInk2wy8Ng+OvJwIInlflUod8opavplYd0eVEtWwQqe'
    b'veC4zbN1US5pWEE2Z7KWbX1aVIEZzYMPDjZ3i/SrQM8f17M4WO/HLNpU+wCZYsQ28PS+HIQ3+xiZwUvs9IxKmajXG67rZYnQNJgC'
    b'5mf7HXBzMPPBcfTdjyy8vI2T6IcEVpjvPFmHQIxf0Mccve4jkamUaZ3fvKMl04HTALjKN8TBI+FGkR7QPQa8XJB18qfA/wNphDnR'
    b'/b9znLysGHI+YzA/WMXxU1MO3njwnWB1FuaigAACF07lC//yu98uT9PvWfiNc0oqlbdyMdxWev26g4CDU3wDJJf/PCIckthWH7Tw'
    b'Ftn4VgdQDS8+y9ALcfOgg9pz6i0smXM0gNhufZf7BXh59zFanNaRUCyejnfc5AkC8lmauStZsbCsTB4loDTRKbAKVlKmDkHpXtof'
    b'awmQksbQWRratRCZ1dOuxdGhR4htnMItD30GXVwBEngGlObEKGK0vUsmDp747t2kJIROSgQaIVew+dGtLQRsm1gjh3jzSJwClTXU'
    b'GPQqM3VqfyT+g9UWRHsWl6qLxaIhS9wGqFT8AdQp69TwhlBGbDmTd2qpHjfPtk1bAMRZDS7meV6T1xu8St2cs2TyuCdbvfkkYOVJ'
    b'NS+Nl+IbzpITTKjEY5ax7NgrptsOfGDig5qfKsVX254HeVhRLX+YzA1AAcU734aRNctb/X1t2QG6qyZrQvJWpDEFrH3rBWJyc0VB'
    b'txC08vKx3jR5hTX52Ew+tiaVmYu4EtCYSsiZstlFn+rJJ53CCqg/sPae5TSKamKcLunGtzAukFMaL5afWC8unkiK58VvjNNib77J'
    b'/FJR4U2vHWMjFk6q6i7ZSWv0jbjmDrP53ksz8hCZHF/MpIqsHULhz/sYhOO0VjkVKm+hcb04Qpy3txX11rCJGwPtybUmRDE3757U'
    b'Tb3E+6nItuR6Mq8pJtWKuFIRo3COq+3syU4r+HrO2JnMCZwS6kgKYzBdL47NyokQu8Q4AkI9UQ7VUJj0GRM2NveajSHoGkAey9LL'
    b'oZsWNRm6DkHcx53SDuYj4PdQ0FIo8Vi5dk4TDzasn+6/6jD4Gj+bY5kmAFpE1BQDSdGQeMzb7b9gPyewlmYmMWXwwuQqqPJ7a1Pv'
    b'IMT9ES0nFAtS358Xv19dsFWSQVFu4XGGkhSZPVNFYPs4vCKyqVTbNCn6sgl8ylSA1o5TOBXjK8InoEnGql4/UGy23uQa/mBtTKPU'
    b'UZMte/wE1ItePDgU8UbgeTvIJsFCvw/GX5NLTd0WFI5PtB/FQLpZBxGSvN64X53cNXOaf7BqRRm3CnVYbErEFJN/fx8OOxnQAmQy'
    b'ReefuFBegrL9diMoYmcLIWXcCqduR/cBCETUu0hXntxH4HFlK1UVTB934pXlHn3nL3ZiVaJ8yZdW5IVqLKqH2swpZUwubtlp1dOx'
    b'KyNYsJW9udgITrhYwnRZaPsGlbtHJQCtOZPJq/zxWm2eb2hccX5mbwEw7/BpZ6xoniofXTkM99Zo+7uX+aWaJ+B+EJ+Sg1a7AhJS'
    b'JxkuZH/Y6JlYF/3lnQkuJ55dDuLjED5hLfE7sT6K/k1ss1KRucUm9Z5MXjmPSWX/CZ0HpNDZFXWHcSHy/itEC8405rLipse1Xcxy'
    b'f7wLIYKqel91oms3ZQ7NJQh7irrrKkz+maISStdLjkXcEKME/Blk2MgIb8HFjPFTvbquV0pgLKSrcTWEJpP9AXGsl1J8gVyFd/go'
    b'ExDNbOHaKRnQ9vDaXgqdwruLdvXTorxc9AqXIEreSjFCjNb3EddC4tJ4XMe7I2o1kB2lYtBYYV4om+qGMGccdf8efvcYnRlEI6wB'
    b'YhY6xmwPhZQEL6pXPSHtiD7fUGu/4jJXh9fiB1L65z/8+D/OkmkdbCitayoeQeQ5OjlR1ApCMd9j7uaIpS5Qqb0GvWmUaipVzHIc'
    b'asvGGGnDPMmvmspzBYtQE+rkhqlffhErVbBW0EJtByZICg+OhoM1Wfikrhkdq1r21yWdSPR6D4u0oK3h0yN5MXBvoNddhdi5/MJ/'
    b'YvCWPU9K3AdrUb9Pp5rcyPjvz8OHPQlhSQkkkH1FidVqBy6kpJDgedICJrgMKov+gEUCXt4DaDR8uXFmYoONn0jsQP5vDbKJ4+H3'
    b'4I6vbkdX+tH2sXJpBRUy1V2Q2iJci6hUUNuI7J2n92js+1hJ4H0KEMTtfTPt7dBhqD0N2ebpdqPnXe6HsBQLGnCirzqx5xH7XWof'
    b'CPyo7hq9/e7DSd4sLoisU2GffBtJOS2JifVkiO44aHcM/EVbVPwV8Y9cLL9Wgzc8ILWSekaVIvJIurSoPp3OHYf9y3gtEcgR3deK'
    b'QwQpDnU1caC7VzVA5hbxpRiqJ4rKGm7jsi6MsWQN3R3a0qFQc0patWsBCAhE1kjZCuPcjXWTAGCEX8tDCjd7SQeYmiiIw5N+xT1e'
    b'Ir++/9MLLAd2vh/1uj+9iAbrIDR+OOIuztMORSVRWY73MWexRc+uF43FIGj5s9PTKysrhYBgcb3hrhRcb2E6AKv0HKvhTy/YTduz'
    b'AmfZnlZM9dfBouPVLoh24AWr6S5ZjdULPCukelVgeQt2UDQuzDes5qcGQNFG0Wi6bgvpsaYLHNiQKHgQwiElAQUOb8LBDEadPrku'
    b'0RODyHF1E8Qbgwnsj85NW6VxRxIgv8VJXVDKYCmr4f2QARhzuCkciN6aF/mfen1iQmxJLp5Idemxsdu74d0+tljkfdyyzhNd2KXf'
    b'yQVdjtnQ5p5jayKtb3rgyQhr4uQy4kr+hBtiOVOttUzHl4DE7Qc1XZtWE9hMxVRX455ALwR4brtZy56amfmtKMHRmZ+zq1YDk4jf'
    b'iGMUW5I8irEJf6K0NoE5UVkb4ywVFXkATdp/or+0viXhuXSxA7ABM9UbVi6p9b+iF5MutPU2ZSKbXDCcOFkmQT+nEaylw6Qw2/wW'
    b'ROrGtLy9GNcIxu5tvvLCpugpjrnW0VWIowPCcELVTrq+mb4gn4TKW9RVpIKDoLsWx8+dzfAbCK9dGTnAW9HNqlT5QzXlk6rXCUzO'
    b'K14oTzafVKGT/8pyFu/eO83iRXE13OR1aRh6KYf/z/D/AVBLAwQUAAAACAAAACFcjbkW/NgFAADyEQAADAAAAGFuYWx5c2lzLmNz'
    b'c6VX247jKBB9b2n/wVI0UrIdZ2zHuWFptf+x2gdscIIaGwtI0tmo/30L4wu+9EyP5sWJcVEUpw6nikUhCOU+LjF/KKa854vn+T7D'
    b'vrxyihZRtk13QdIOZg9cosUpIJTibhAXKZVoke/S0+nQjd6Y4FSjRXZMT3lkhjPBhUQ3LJdgUL6tkpePlw1Y5qwkrDx7l2jtvlb1'
    b'G70xQsuMepdt/V4JVmrl/PUI8Z4FlmdWomDo8HkXkvippPgNvVFa+ZjzRNyozLm4+3eJK4TLx/1CJR1MBBQIUxXHD3SWjCRnMAyD'
    b'6n3kHbZUsNK/M6IvKEgqoZhmokSScqzZjSYVJsYSZRwX1TLcV+/rcLO/3dcR/F15znC0iWB4G8GwQSqFuAHSsHr3lOCMeA1oNiur'
    b'xH73JSbsqtCxek9SnL2dpbiWBC2CLIyjILG5yTJaatTNNwnsgceZFhJ2O2tqE7iyppwVTH9mWROgMSwwK8fwwcPXtIARTX1gwbUo'
    b'FQLoCvy+DI+B2X/0beU1I8E6zOWqBt1FqMMHc3YufQYOFVIaSz1mkffMRal9xf6jrYdDDf3OQB8bH5yV1L9Qdr5oFG7iBDaqAVBV'
    b'4cwkzN8E8Y4WSe3nbs32cAwsgxeU5Ls8SzR915ZFKeYYOGoDwaW6UwmcdLjRTCR7us2DZBLerg7PbDE8TsPb7azjhu9fAVfSimK9'
    b'jNYDTC2oQUu8qIG1hmSwxF8eYbfBDqafX2uThomc5vpzujbnwFr9dHGivedAKlrCrRzgNsd4nJ8gGKfVutWPiipvHD7iWGk/uzBO'
    b'Zld0KO3oTLsTLSq0bQWh/660FEYZmnTnYb4Hngyj2u6cbYSb4DjexyGYuC1AuDqvcNRP5JTcL3AEasZSVApDQ+sGtsAw/JbXgkqW'
    b'IY3TK8fSvCvr+H559CRKucjeEquf9bYgHy1dsx0Qdj9GFdi4aMuFb3Snl18v8A799PQIByV2rSt8puiC1XKRYUU7bf9HVLT8d+Ut'
    b'hrVoPTfTPeqEasy46qYPnK4Hil7PHdk73wFBvZyxWfVAlaKk470MIwBiqWsBWDzGs2aCbkGrMT+Na0vnxx6/nAFVIblwCDpwTxkh'
    b'xKUS8PEnB2KfZFepYHZNLSpn10QInm9GwOYP4fykiymrPfHzfN4sF9lVQWVRLOXUe4qrNhGiaKoc7ZFvTHyR5wraie7QdX2BKcO/'
    b'qYimwHiRKaNd7a3T8qmgOakzQpa4shCaA/QyChKYQTPTHMyIqtPhuJXLFIXkEx0cl68mnlRoLQq0n2A0aqWufPguenHJIhKR3KWV'
    b'2c58Perm//k6WqB6rQb8PkwimgthUCaMUIIyNspiEgTqMnLC2Stng4WmW8cTHtsWqC7ehGZC4rppg86JSrNP+6V7/Zx4I7E3Wpdn'
    b'IxsQX8Nzm+8wCL61rRtM4rhS0AE0fyYqO87BF8W9X/oyRFiTrlo3POnpvYjibRwf7dbr/gqZJCRwpjXLMG/GAOGupwV2Gq33zO84'
    b'L/pCMYFnhw3eGbkalO/DqOztjhMvqSCP2svIrmvDIsD8MD+L9Iw+kSPdj3NnK6obENThpl9gnP5SlxW3mmL603VsenurK0aRpwLe'
    b'UPrQA2dXhFIO8uA08vKc4mUYxuvTfh0e9uv25gRe4KbxgEX6PmPb9qM2U0YmqKwBRrsg8ELI9feokbFClAJk/O+CEoaXvR4d49Bc'
    b'S4yg/lpp/J0ufzBLirtC+KqFBx8T68P/7CLw8dU4p9eSJhXql1y0fX0dso0NRXYDEDcKv2+/7K7rAVxfYe8rai45ivK8veP0CcPv'
    b'XcICN2F2j/N5MHgaII9GxgZRdrpby4wXHnqLvsY6qQhrjZ2JZh8Noun6MPfq8uPg7B3bm/Tq06tGMLxTBMlXqrZbpX+Iw3YGgkbJ'
    b'HVGO5qxmRNdVzLhXzMHiBpo2Ox20laQ5lcqXlFwzSuDc1pWqFL79YlZYPV0vT1yywtYzEBMKWuFtwqPyqGmMoZP6+Hj54+V/UEsD'
    b'BBQAAAAIAAAAIVwr5x3dcwcAACgQAAALAAAAYW5hbHlzaXMuanOVV31v28YZ/z9Av8P1gJXkpNBp+p8jKXC3dDWWJoBdDBgEoaDF'
    b's8WOIlXyZEdLDLipGrh2giSFncidlDmb3SVDsal24tqAu30f8fgd9twLKVK2hw1IZPLueX73e96Pum6gcgXdvYQQbocEhTRw6hRf'
    b'g/e674UUhS3XoSEqo7uB5dl+cxpHm6/Yep+96LJBDxdR2AkpaVrUqU/j0WE3fvCWL9IAVhYdYk9jdvw23tnCqxlMUqcOPAFqFRYR'
    b'qmLaaZEQFDHr/hht7LPBG8S+G7L1XrzdG/04jO73UHT/H2ywhqJHQ9iNu/DbQ/HGCSig6KjLugOuHv39VfToODrsIrb7BNTZzhpi'
    b'm/34eQ8W+vG36yg6fDM6HuJaUZ28aNWpH8iz/3rKvttCrPdl/GwfBNcAAEXDx7Cyx4av4LHPvhog9qcnbHCMRgdr8YNdobe5B+CI'
    b'Hb9ku9uj4bejw1MUP3wCL2j00ynQP3Oo6zTBq2PCwpbtPvgPaMsjhR/QCI7s7sLKa7a9zk0AY7havL3DNt6i6GCL9bvCyN4esAFe'
    b'7Oet6NEWZ8e+H3DF6GA7PR+Or127BL+LbU/EACLSbFkBmRdh1kPihX4w1/aKyGlaSwSeDJEcSeiWfN+eca2gOWdRwgO44kBWrJhz'
    b'v/ngs/kbt+Zvz5lB2wvNRcelJNADnlyBSYM2bZhkmQQdXe8UHZFz73bQvXuw2QqIXXVqhiGOQchsWq1Eke8lWHpLKbbQe++hdxUq'
    b'1zRd4i3RBppKj1IqHXlOImBcy1iy2HbdXxMqUxEMyVumNBSl6xDj3S47eIPirx+xjb144xixl8N4+zXChQs8IAEKGCKI2N7TJAuj'
    b'o/Xoz9+wQRfxyD99gtiLlzytJRx/woVzqQgk1luDsEeb69HmnomgDqLth5Aja+zFflIf7NlTnuaQD6ODnyHurP8qetwFVP39K1d+'
    b'+YkF3mk6nm6aZv4YwzCp/5Fzh9j6+0YB/yJ3FFaOmL7YEf+Xjez5A/Z8PYOfjYzreCK1bi98DtExiQc9iUBuihQ1RHro1T+QTtGz'
    b'mqSW9q8xAC1fmJWenaSW02y1IUdQuVxGadqnq5Bhgdn0beJOCMg1sS0IiW0go3IrobCcpfC72fnZ27fOUhjjJ8X2v8K3Gj71PwZ3'
    b'lD2yguYJ1ZdNx07LTndsVSvLaZVw0OVxseXxKLlDBRw9H4bmYGgKk0eBKVBvEABRaAmOY4uyTTibDSuENSMpyzyIxTOSE8nV/qJr'
    b'LSku/FF0AHqmA+SRbLII+cOhck3hQ993ieWdr1P3oUlBLMpjtqHzRwIdQBlXwNBmcGFim9cFFOM/j9nf1kTrPeqjK1CvOEEPCG0H'
    b'HtJKNKiUoFWFdb9FyjjwV3BFK/BELoybrww9RB4Cf11DOkyA+KuBoU1rmlHQSlO0ARg26KWOVi1CA25aQdktJG0lKb2qBHQZZal0'
    b'WYkbOfnED8niFPDWpDGrKuqpSWqcI9ui1mXHuhy6jg225cauaAbDrdG/TsE9QxiQuFJqfFA5V+bfW7xhjYY7vFNIaWhx0N96rPfD'
    b'6OTh9dIUqGoF5Vqt1KqAFJ++JwB10Iu+/wFmHh/Ccrgi9pevo/1etA9nH+7CVOZ3isPdIszYYzFZNwesfxq97Gd53O9F67tA4kv4'
    b'h+S0lWoofvwN0ImfZdpXaaqV5UOtBZfwMBOL+1NEvMKOtnhWyPNUDGG1e8q6/SRlppC6SsgOOpZKmvlYQrb5VGJ0+DZ6vJPBmchG'
    b'KcijyJ8krwXf7gBt0W7Nz30YChjLLBA78FfYkXO0VsjNTUionF3gsC6aCCp0+8FpdMSZnLCT1xmXlaZU6sjUWs1dTHijdLwl2ekR'
    b'pwxvRShqajnuTWuBuLUiL1oK8yG5o5xJybprhWEZQ1IqOASPWgEgCxpGVgBvLodyib3QEXLUoS5JRSol21nOoDQtx8NZjzSuIsc+'
    b'T1ErKMrcoY2rk0CWF66QAItKEyaYcoVLg2RF/mYOknaHssjIMlSYV4ciGxMN282mFfCAZlzE4ZKNCQYJRpZDspZhIY/976EKiGdD'
    b'Y717zu0RAuZAN7M6s3YRJfCr+Ttl4Psw55Dt19tNzmKJ0Bsu4Y8fgpqOxUwEj1luJ3RCnLvFJav5m+jMrZmbv5+fnc9KqmGbaohx'
    b'XK2eGf3FiTZcnJj9NVUq97BRy+ILi8/iY7GOi+mEl6D5gX8RphUsiU+vcx0rNNVCzs28dS87ZGU6pZKswF6bhhCEWTvM7Mq1TwNI'
    b'bkjYOctbItUJL9RWs7xUvvDvt7HXf2WF0EcW2o5r65y4UcyE5MYdYOd4pvraulhAfhnJ/bEv+GnVq7U0QVGhfOGXS/rhosYUZJfp'
    b'eB4JPv70k5tAWZsoBNUZQl4IyZepvGSqt+TeoRpSsprQ4repXPsUlZs5/Is2fPfME5dw02dcV8eqqrBhLvrBDave0HlqwjWWuCbc'
    b'C/jnCDzxUg/JuCrFXTB5uSbH8Cr8HztxZlwNd2VRjovut6QTTqMq3PvzRvL+Ki/R/JoJn5atwLfbcCHAPOarhg7nvHPpP1BLAwQU'
    b'AAAACAAAACFcvzsJGcsiAABTdAAABgAAAGFwcC5qc6U923Icx3Xv/orhRLZmzd0lIDl5AASjKIq0WKZEFqHID1tb8WB3ljvk7Mx6'
    b'ZhaXwKhiFFhFi3LpEsGCEpKhqmhbTrEqjExJVEV+if/Ej9jFP+Rc+j6zAEm7ysTOzOnTp0+fPrc+3QqChrfyY2/ne57nT4rIK8o8'
    b'7pX+Mjz3srQovRe8FS/uI0w/601GUVq2r0Xl+STCn69uX+wHcb+hwYsoLbIc2mzGaT/bbF/9ycv/tHb+zbXLVzXMRlzEWWrDvH1x'
    b'7eLlNzVMPBpPyigvAGpnFIXpkucfffDrw2/uHz762G96o6gf08vZg49m+5/xyzKPInh1+OWj2f396TsH04eP4W0Sp1GYI+je/aOD'
    b'/aN/f//wm5v+rkHyOIlL6igPgZ4RgE5vfzG7dWd2b29292D29Sezr+8AomK7KKNRWMY97ORPe0fvfqW/lTl8GMRRHzt68tXRZ5+I'
    b'b0ZHZbRVvpH1o4Q665dVWvMBdn7vzvQ3D44+eDi9f2v23oOj957ggJMxfHrj0hUTYTwKr0Uao4Zper0UuXPuzTctAuIyiQgUSUGW'
    b'/uo33IM3/a8vpr/BjggnDuLu4+l/P5n94ab+FKZhsl3EBdN9+KfvvKP9x7O9u4LJ2OidhzBmb3b7zuzTR2bPowjlirqGd54X9nqT'
    b'POxtL4lnz0vDEWG4v3/02f70gz1A2o+KXh6PSxAW+rI3+/Ix4j769MCb3b9z9PEtD6bfm/32I/iJ5Ey/vjX9z1/P7u550z/cO7r3'
    b'vjf9dm9254vZvV9Nb9+a3n7Q9puit3ySYG8Bt/BwDm5/5Z0WuMRzw/vLN57slvpDIYvyEXCg45djePIHKf1Lv8vU78oOemHSmyRh'
    b'Cb0EO+UY2qW78E9WhgktuE45hu7KVLxrej8PXgC4XXgJf9Nd6ht+4cfdn3cJ6y4jH+dRj1ZQHfOmj27WMY/nEOZU8ujOd9PPYaIO'
    b'bs2efH60f8fi5+0H8KSYeXAiF20mAt1z2XrwANlaw8XxMZwbjHcly6Ahsm0AP37O7MLeNOMQ1GYW8CpMkiqn7j08OsBRVcXMHL3J'
    b'ljksfEpJO5lH8nkuj46TrkFa4VE6j0epy6PBYoU/FxY9UAyzP38y++3jmpUoxGz22U1PcRIlZfb5I9B8rKg1L7zpRx96oEmOPrpz'
    b'+OgmKI0vDv8XpOrdj2Glzm4dTD+/6y3OPv3Qg4+H374/+4/3Z3/4aA4bX/L+8qlX5WXNa0fonobBT8Fmk9UveT/08CX/JbGUfCd6'
    b'NPONRyGllZmAfw112QNDFPehY0NjohR3hBYEQtlul/kkEuSGvXISMowpwmhVsk2EhT9tgC+HogHbgI5pBCSHUCvYDQvRSJiHjmkf'
    b'5rfa6NrjKsLRODEGxSTo0bbxhT0c4yO/EkowLAqbeDXdNhmnTOqJiSbGJLEJzCZlLxtFl8J1tqnaQ7mQwF/rszGsErCpQW3E0SaI'
    b'Kg4FDTeYZ3gaR/kgy0dh2ovIyJJ3A+/ZkUEPAr0QeME+iGiYIEQy9i3e+2DbyQVCkwqP0pYikl6WR29z/9fycDxETyAsogtxwt0x'
    b'C8Xbi+CspJMk4afLPDbxijrk6VKNxYj4rW6ch5vyJwymRBdoECZFBF+ijQjnkB4dCc8maVm8un11go5gGm16P4vCG2+E44CcySQq'
    b'cQJxCjpdpu+qfkwno3X2DbGh1Uj6KOc34n4EzAYYH7xZ+DqYpD1UYF7EvmtQhtcAcwKC9CYovaa3ESaTqCEmkamMEmiv/N5eHsE8'
    b'n9fNqVeYl4EXKDwNaNRWT9Bc/dbA1JN3aoW4Rg2QteeytATE0IS+Lwv7VU5ypBkfd81hrE/KMkuDBGWxya5d08vSc0ncuwGTBKPs'
    b'wVzUjEeO32cMqPR8gUAMCAnaHhPvBIx6X0Tl2RIED95HgR/mcdgiCtAHxL8GSyQJ1kBr2oM/UxRR3zeIVt2F/f75DSD2Ugy+dxrl'
    b'gd/D8flqpI2T2JSR1SoCZFK2fl3yA3Dn0TgJe9G5YZz08ygN2u325fXrQEAbOszjqAgQvj0C8Qo6cb9JtrFLahfF7jIhDlKSHYiB'
    b'Go1K3/0YVnUoYiRvR1LpC6/CByuwBj2l1wIh0RhaIWyjPQ77a2WYl8HLMD0LfmPZxlzkgYGQg652PkmL9gA0VpCTAm6TTvFWVlZY'
    b'Q4nnH/wAPgkNZHyUb+gzKR/jIz27RGxYRHBU90xEuL2QgnN7GcfjCMOLmgFT+6LTsQbQNPtpmvR329ezOA38X/qNrtvJMCsznqW5'
    b'yyUeXfO1ZBZ5D1cqD3qcZ/1JryxATLo8Ci3BCa5oWxJOY3h1AI7QH2d7/+PNPnty+BgcKWlQ9WLrR72sD+KBCzEsttOef5K0kwFg'
    b'/QJeW3yNA9uX5bBwWZ56k2StHRcX4hTUNUM3Gko6/3rzE9/VVThHC94vf+npx0XVQsgw47EoZOhXvPbCwqK3yo/tMju/Nc5S4Gkc'
    b'JsFLDW9JfbgQb0X9gOmuLie2GQFImDkew5K0hyF/VqSZH3Ft4cdlY4Z7FAxD2LyAzh3/SelPiX92xWigNXlObbDh58PeMAiEL+LF'
    b'nD7xeh1+A6PETkAion4n7sIjepcwRHQscaju1wF/hdix0T19GsRS0acpL5hysFY2e3sVFrFT8Day0+QTD7YDWibKwzLL0aNPs1Gc'
    b'8kO0RToYEHSBHyJWF6uKn7pt5QsHxjQ0iTVxv2gnUXqtHBra/5TRg5qOHZroJZYx9ByAaOK2xE4BhiYHV4r313c/Bh9zD+IvjB4W'
    b'YJ1AUDLbu+Md/mlv9s6jo/37HkQR3uzTd2fvfSXjhl1zlqkf9Bbk+L0zJgNMUCHfnjl4End/sOjDfBEqJakv04wuLixACEBfGurT'
    b'Ii3z79srdkesTII9ftQrZB4IfrcyzZMx+q9XwjgvAnuOUdmgcQB3BtVTHljiPoYWYJC137RBk0cmDi0cSzMZu7jbMGazNCYZ7PmK'
    b'wNQu4n+OUC0gvjWQUoJr8GsEM9s1vHKITvn5PM/AkNuJnIuveYdfPQR1SAH27QfT36tIWso8+39lHcUyeuVRXvcUfcKeLovvOBT4'
    b'yv4I0l3yusa1iORuiMfr3eOIpUj3tx9B3OMdPnkE4SvSPLv73ezbg6P9AwyJZvvvGbKoupdSgIRTR0seK+NA0wEzVxivhabA+VRv'
    b'N/jtdYIF4LJNah+sD/jGG/BiQ7643hXrYFdp0zNnPNRgbCm8uIBxRkBMCLYADA1omhcLjIJa2aA1yJK+d/ZK2zvLwQgx1RtNMOIZ'
    b'htA6hACOfPlhlpftavRKAooCafonIO8oeSXOm+EzEJngOGCsEWzQR8N1KPk3e2P0NRA5zFKlLDeaXggqHJgWYiC+AX8asNBf2hWu'
    b'mVgg2fjsFaAJ+yQHBYkCdk56EWj15jrJU4gofrzirePfVRjnkrdOOLShJVf1IhhQMGKcgg0w8JOrEWMRJPAqqm0iEH4ZVhVAWa3I'
    b'gMVvOFJMzF5hegObpUqgRA9C3imKUKIu+pTfDK9kFzyHInLooO8GEUZ7JsGYq5r+GcZ2RGkqK16gRCxmtGHRtHMy4kbNCCsUzu1d'
    b'IHY652jXcoM1qHizbAAJfDY2E0B4tgqAnpetboB4z+CGgnBcHph3/EUmXSv7F9AdJbL8Rtu2WRa5AEe0VaAMihGG2NsiGiqgBu0A'
    b'ykyeA6qEzB7EMMuK6Jwcimmx7MEt24ZNL5ck65GVREe7zHoZBw3+sCzHxZKPivwYiKXK0prkibCB/3j1kkY+zKOBki6AAb8rzHvD'
    b'K2EejgpywhTTmxavT2jEM9A0GH9CA060WJHXCVTh2m1aQZRoMITAOcu3ZbC7hiCBfEkNmhD9A9qapcA5Io+t5bJ4mYebzhuZD3Je'
    b'cy4IXlL2RzWnlJB6K5yjtB/lV4DsoOr0r0Mo+Va4XgQJEI1h/xppXsfrAQDAeTbPw+32IM9GBN3+xSTKtxk+y88mSfBiJ8+SaMUH'
    b'eL/7olz+4NRjGCEQedmA8GmhgadjEhGB5YFY2Ip4PUGrWsFIPOaPbfhyEca/hYtIwJOiAkpWIeZa8lqLyzXNahIpMn0CRImQzEHY'
    b'aGhMu+qXZGmAEBJg15IH4maVBTei7X62iRmkaIMyV64nFouB4ejb9HB5EBAsDDsH58zyzBj6FW9BxgvLFrJxVpC2oPQxTHW2eSka'
    b'gAcg2p3mXoSP2sL49Pvmq6YaMLW9Gl8bmo0r4N7rlA2F4OR82l9yke+ahJ8SeSMIPy9vpoEiVPClDXxquGPiL+Oc/r4WDcJJUgYN'
    b'e8Qp6AHBvY5C2lE4u10JjoAQm/YmhUZB70hI5TvpBFopKljPb4HiK4bg7J2b5BsRR5oc+TTVnrW93vIwvUFrG8M/9jXZJef4hp3y'
    b'QEY7/WgA3FnSYTQ4quCUtcHklKbPReCt9baZSOD+GEMhOhShOFv4VzNY0WHaEHNjBfcUqJ4tz03KbDCQkb7AxfE+D0S0balPZapT'
    b'AWKm0aEbgsygw7viLZj9DCOUJXgb1AQjGHRTuK1D60osLUls2vRYiwPjaRVHk561upF2GHo7A5Ba/UuK3wiBZ6NwKxCvmiaXVWjC'
    b'oWyw2DK/GhzYBkw8XClU+HYMuOHDNukZCq1WPZ/SGm8sUBi7rWEnsN4GcRr1L4Cadhuhuls0lDI2iFcWlr34FYszy65F78kpZjAQ'
    b'sLaRRGcOblOIx5loovg0OAivI3nc2oSV+DjPtZ5H4Q35GQKosyJ6in6BGZ8yoxhKNCnKGIaCAVqMEnvh7MVLbe+NbCMioE1YZvAr'
    b'jrxreTYZe2EJ6rcXtQXufmaYCKRDD4dlE3Ogtsy0y3Grtey+HKSUS1K42LmuQNU1LZ2mMTxKowD0x0B/4EwHZXNtxgPnmCFKwqqi'
    b'I6dlRU3LTkU8xNSIKVBkqfl72xCv3e9pnHVTveibqzbciou3svExuR61ZNqLTfrdi+JErp8fLi40zsD/tcSCc9xDBdrCbDW4xraF'
    b'RquMpDSeBhji8bTA/UK/yb9JWSzg8myA7IVJFCx6/ulg8YwYReM0OLkmZAtBfbczxd1Kj1tAnsX7p2+6GfdL3GhcbB2LIM1KHOgw'
    b'7oN+Aq47M40rrb6FvTdW00xpGyw/2ruPiaTDR3uzuzfr04YoMUIR4+YNZds4lSiKOwB++t7vjvb/KBM4tH+oVU2eMylustWUri1p'
    b'q6RtBXlZcMbHsl0rKf4b/mmr+WnfW3gbUPhWL6Mwv0GxqsLJbyQUP2meC9rbOotvZPsFcFFuJxEs7AEOceu0SmFan0taOEDPD8FW'
    b'SKyU1TQkUrZUxMEaxu2Mypz6WEFy7yFm02YPbtIE8UaGxYLmjyil6v3fN7VTyIrcGN/8znGrk7rd/2z23lfe4Zc3Z7+/O/v0Q5QO'
    b'LEDbv+Mdvf8h/DIpsmhxcOtYXLH6lPSc5oLaPJDgKMxYFfjk89m3B97sy4Pp7x+ibAMFsiayk+usRBe/uXyWIb/DZa5I9KaP/ji7'
    b'fVfg5OJHwkg/uw6qbbG96yIzuG8KZAnupiqeUBvnlTjMb0vs2KAAKsJUyqxG0VnoOr3O09Qi3JGih2MD2ZTyZ2BcfD6MZ2iXyv97'
    b'gdJ2oTl8XUOBfS0qQzARci5pe8T2nGVP9bss1trGwB/rBgpbOowq0iWzAtRsCzK6+ROs/9D5HlkZwoPk4hA119x9i962MCdoSbLC'
    b'5sKPQvizVWlQhRfbn9zBcbLEyvibJ9N7B0ef7BnbkAqn9vyeOnSxfVzTV0Axz9LBhFJapBaqxKlpoEXCG8lSD9l7GFJLGFslAHf4'
    b'6I7ld4gaIpxVYydtuYaecJ3oqa6eTj8sw5ZA1AUQuS3Zi8D3NEMQeLbbB35R5lmNDpZkdagNdgBWSRY8qUDT+jgpKAYUS0XMIhXV'
    b'QazfSyb9qAjqsDWseNQUKHR5IDByBw36QnxpYR3giQK0YhoIbPHs/RSTdfDkywmu8Dn9acPfNjbyjtUPld06uazlMtX5eMoBLj+j'
    b'5tAjRF6crLQ1PDlV8TGjbRs1oG7jHsNWPBldHpRE/XUsUJMtyPQY9GtJkKloUi3HG1SZiq6A2pC0f6nSGKQ18IlaYc6ZYiN8fRGV'
    b'6blsNAa6C8xTm+nJev1u6GUqyVmiLddqFpNxiH2i55eBfJLaxsDo1ISTNcF1OsYpaWTKAqkxuHhRE0ImDHBFIejOqFiSe3nyhcyq'
    b'kV4kI7tUb6w6ZiGObbk6RuJa1d4K/6aKUnlBVgqe/SBRRikaCd/GyLsr7Fmqyh1vRNt2Arcmo2fVfTa9unyemTQXuDHjxPw0nTua'
    b'VKRWZO0R224dFp1RVx/1VkVYDD1j9/CMrEDyVazuqljepa2s7homOdaNzFq26dg0ronn0l+ECETVecO2ebbyq6wLdzW6WX3y01UF'
    b'FltE0CLkzUgDaafiwj5nTCFI4XrNt16Hd0EDTFIR5eXVbFMulU7FzwbUughwgzeltAQ3usrOkk6r5vooC6apHYrSSlEYCZ/RDeO6'
    b'yl6W+MtEbjscj4FJgUoN7FojWs/62+6IXoV3chROyaJcHdonCDrxSNDQrclPUpk09VLl0HOMC9DBuLDm2h1WhVSDswaxpCDMWku9'
    b'ME0d+Bwlj7rakH9V6iDjUWPZ6cwq2NmdG/PrBuyBWcW5ZtCqXBQriHVrrayYVlAg/ri7TdVt63i07GxC8wZudRvW2AxqumiIHcgi'
    b'C5XknTlsdPA4KQDG/0oOcpCX24HfaoFKuoYVTbhHZpZIcV2Ui8IsmRbrG9/7GgyFikX0HHyAFS0kDMGq+1bzPQq37peWVr1qqngE'
    b'evvddT5OriY2LJ6sKhbCPn9xkqz/TZW19nw9o1QLFXSMQD+9APs1e6V2LcRJcmpIKTWojG7dliICa5Es+c6Iwtyq7NU2Bb5o0YSH'
    b'E0XbkGxHsNelgKp+ROhlas8mdtI0avLFV1GU62zPrEvhnuthhmVvSAciLEsqalNX2I7btTG0m+ZkFQEJhXbczi2mYRHbaKidUmJ0'
    b'MQ9+w96bw7ABO6hP7+pzRZi1xczc13fofKJ1LI+zYdSp4Y24p1mnH+yZGHSQLgdoeSraL8byE+ChdI0VwbBmfZgwWfprempNXeHd'
    b'FMelpZTXuYVmnYQ+n0MOHR/QWXb9wLivRYGqJYS/p1eHTaYT2L7YMY9arPh4bgwrIFbFrvGO2Ihe6+VZkizhZ1uT1siaJsGStUyN'
    b'sjJyIWT6MI8pjrLdqpdXFaHYTyOhFIBunIQN25gTA4mzVzt5+FLSsUBbY6uWZ1vfjOJsZyUSzhVNDDwLdnnmCbOOO8fdzmLXrJKW'
    b'zGgXgIVXjD3zK0g5HglxJUK27Cx0VwGAqnBVsOBqA3N5M7+R/Y6B0mRL+wSjanodcbYo7PWicVl06wwVRZnOhAp4e/XX2BROx6sU'
    b'PmESK1OdaxKG45nWEk5JfSVTZQmBZTkl5U/5PCayFUJnqHaZ0qr0OFf5S81OAwQFXtHpWipknsxhsog61PeaFWCchyQDbR3kxzfo'
    b'fVnRbMeQ4K49R+O43pc92t872ntEh//v35GWbJ5xf2rFh77eXOXGESw0aAnpfWYNZ3oR+E094yjdDKUiq7K8BfzcyZXLWVRwGJad'
    b'9jgYyv/Lpz5KgBhLezwphgHitYquqiOu8THFRyPMxyZxvx5akYfLO3dOsukzSqRwmkLv1KEGUHSacUWdcoZcA23XiIq1COrK3LdC'
    b'YLRBNnL5BWuZ7C9Or94r3ktWooyiWgVkes1x33CZmRhTIUNLrEOQPfcp41fDTTWvdGo8Go3L7RbhxEc6EPD5o8P/eYzn2mGhTG9/'
    b'e7R/MH3vE885SfDYObeiFYMsdhBrMeEjxqrbQXxtklNnzDs8wCatFAFLGeWjbRQ89U15BAS9kGZeSuW882gNy3wwR0xS+vGGogOW'
    b'3yQpC0kJA1eWy/Bl0achc0ygSeFYYZ3EtCl+8TWZjCJQkcZRB96ZcPT43nnIB8DZ5Dcrx/QYQxcmNYSwrtu0T8HL+07o5DjO5v0P'
    b'8YCRsS2NH4oGtau5J4VOvs9rtwHtuka+QyjPAbAJXMrJep11xRqR4xmu/ROErQYeWvfIsKMalCAJaELWwz6ETfhE9oMf8by9ASPu'
    b'FiD7QufufQvlCLU59wdD0mGMLQ5IajVcP37ZkWg3BaKqZzrKNqJzgCDIBgPQ59a5R1c3WwlcUa/qKg2qzD1Zc8xzzYIYzS2Rgq6N'
    b'S8D33VfdtvTz6wyhfdKTqq4vi9PNaPZq6qLZOnClpuGZiWsYZNLXOOVvuKfK8d6Is0nByphBDa3OoPKMtYbgjlAohI+JRdnnhZ/p'
    b'uJ2CGtvn5GPVA+Fs8ks3eWYOadBwtly7puVyqHLPQhgMcJvMs6SSs89hSRVjB1HOc6OQ1dgpY2bBZJ4ASVOFgGK9BdUBmv4iuLq1'
    b'CDklYHUIUUYtayQn9XBW9W+kzCpPMVvaZj7Jwn6LPzv+haJQ+xdOMBr216ihE4jG/WOFlnQCx02nRDbZPMZtqwfz7EMNcLtI4l4U'
    b'WNrAOBYBi/qZD0Vg+nEtiUEJ0MEYfLzCoanKiVlsADYBw8xD8sZGH3wL9Dn6ph6Oe9heFEnhlkyQGrjEycMUz7deyrAAUez6+zey'
    b'1k+vgp7fGYVb8WgyupCHhOo1OsS95P1ot9oHqjaBkbJf4GWPJyUsd5XmHsVFAejlhFIirrq1TMDiVhKTcnGThwwpB+1JGqMCDgRa'
    b'tGDe9P2bs28PyIQpD4cJqax35wYQ7OPNrA/2fE6f82whE2Keq1XjFD3PM9ycl+9TeR8+C+Lr7pww5cZaD7yhxeqGRKXJRciVe1Q8'
    b'd5NXuysD98QtrSJGQ6fvB216aDQq+zZFxAQafox4RdlXIrlFjc29AQEy34NUHeo2ghw8GiW+NiUeHQXa2Yhsq8a/EjThllaDHCcT'
    b'Rt56wjSYd5/MSzKnMIV4kQcKM+kmuTNB2Ux+L69dycP0WgTxMOBtD8tRcoHuVOSWdi94zFueC6YJ5tPCozhVRf9xCnyAf2F14Zdw'
    b'yzwOMMB/8YuZ9ObW8C9TxU3o3xV6DQsI/z3tLUatf4AVBJ8YUpqDjWWRPI/GvE297dcCGIreQG+PEJaGyUdeKchI+DWXObVKhjWM'
    b'of7w3LcsFDfHXz3qxLM3L8khUXm6Q3mKxVX8mHs4Tu8fT7zZXZObVbYg+Qxl31joy1Vy9ZKGh6Z3vbKtyKcPNj1dm2981Oe7xjQ5'
    b'epcNZfm60SGhQqi2I5FidOobSKYgHA+2L8tGtrDajcItp1FNr1LeNJgNZbGamjRFS8w5iLue1vgYXdPVi4DNJMBJLJlqRkc4+L86'
    b'Y27DgEJSUVK4LjaJQAiAMUK7XdPaTe2EQqua7U82BvVurEAmah3mmBOTVPsYGMWennlNmoCd520YjVUttV42WM2ka6z1EMaKgFYv'
    b'zMl5tPN1GN8QLW0ZoKrwlQJXhSmJsTya0jTuzpODQOw0QaiBR3iMSBdfXTm7tuYipW3GSnUNx/2Mmh6a3o9gEmUrNdg5LXXxOzaz'
    b'OsTFjRV3tD9JZzC8FbkbafRn3kLyAhZvCITsSsj2otyfm+uZMdqqqx2uSqUlTt4FtrvbwKjilKn0VN+s7irpQ4Fx2QLRxcSmpgTU'
    b'Gt4JKhBwUlT5aKpfrK1/dHP2r/8isnNU5fTk89n9/cNHH+MtMnh55Idf4Gw7TvyqkapyB1xXDEwCc1xf6t5ia03QDpUZtdAbNHZ8'
    b'6NEoyjb5gjGMwUiGdZe7meU0sbnbDLnOFqSUl5O3OVr5DzV821jLPQq922asJKoGcFNxRiLOSCdJrEyoncp0EpkqgWX0eVwOi301'
    b'I9VeE51cRBOgtJ2da6kdP3FVR4kgqHWRJ0dUOl51c702lkZd2Kl8ckw8DHBqhPIER47ukpQje9YA0jyFb2n5Ha4DxVKLXbmgrKSZ'
    b'KN9w7xKxsh3y4qGai08EufMPi3C5O7Y0a91DNwwJlVVQnfCNLGFd7CiOCqEHP6abT0QhcAiyiFnEefCOgT2RbGSbSfY6kr1+/D2I'
    b'entxRIXBotDFSGghyXMOLPAl3x1il664gOZYL1mYqpXYdMopNNY3i4CFicgwqQYCUVL9Ytwu84K4j6I1B/QUywtaCZYKPSh9R2qL'
    b'58RoxeVTqOkCd9sTUCk+WRetNiouRA3e47FxM+MgpRTbCibNTUeyyWCn1SHpBnQG1NAjx/Gi4dSSO83qhtmwlZpucewtRNqnOys+'
    b'qlpxVkVXJ+mSuGtM3mLDlehWMUwkLmJdqlzNqr1dpEVm/iU8UJ+NNe3uljDrS03jJWDhKq4qWghbZbCDaagNvBZKDZLY3FQXSi55'
    b'ppOa69GIq3itayTViOrKYcALjV4Pi6GjOEWRtlW0LTKFi+psAaXXGBJpjNBOEDhda6M/qAJv+Rpvb8nL4mdxOdRSeQYmcNWYTjB+'
    b'CFvdPYjKq0i1Q7FMIb9+MuXWEA0O1G0eGJfxukJgbdpGoEQLDl1tSmwGrJoPSxaoINLgh32XQs31wJrFmmugA2rEX4rmT6Nt44ST'
    b'oho5r4eg897Kc87SuEeec4UKY8rOoJNUAdDTKO4nUNhOrdjMajzNlT+83/t3VG8jMVkzh0sP99GKOmrt6TAUkGrVmF/8UdGj62Hv'
    b'hqWR60Vkjn7AGg3Zq5l951Xv2cc42DQ2iZc4WzT1S5b5w3FoiSjiEd3T4csBsWXQdsHarFMXGIkqHsVDq6Tocn1xz0CWnJxU6GKf'
    b'/hNgXZ0z5RdPUdinQQv6eDEtMzwhGuysw8K/seT3oF2U+6oQUF8bN2fNBBVRAV3lKoGGO3K+Cah+WVQFxVtSaZQaa+zUBPE2ccEc'
    b'k5Kz4r942iXq9It+1/uxV0xGEBZvv6g4dOaM97MwxltLyjihGzxoPy4tQ742GHrNMdwu8XwLfQfXMSfhk/nu9WiAYThNB+49xKW8'
    b'7UMoi7NpPCJ0F/JwFAWcYTzuGzNMFTYdE8qgcXkrkwosMLfDLYWwSvuzEu6yGIKeKAmMUxDY4uCCWFqHb4VnZaNdDMlcbYTmDABP'
    b'JFpEi426VaqFX5U7vhj9clhZ86GSmqrc7PkAo3bxH7SZHnxIRTr0HxGgio5/u4X/PZnZ3T/Tn8o9s4L06o30QvPcAFsRODGvuPmo'
    b'UX/vKmbV1d2rxs66ujhA/ecDCsyBG1vvfOpf+C/uR+uGv6ZxMK/ak33FX9M8qqdrbtRNeJ76SfUw4rI7T/zgd2bneAiUftAnq6+m'
    b'DB2tChnkChYnWinqF/Ba17pb2Ya0c2LeSEYSjhUEmKA3Lx8Tu8E1Bw7cUyTqEjp95pWDqSbd00Y3QNs3CdClcSqKo5eyulEdhqtF'
    b'z8cQcPlVupDLxj3Qb/Wl3tt5mac7Zfrch12tjLNr2uffnedqqPlh1nwcc66eE6rcnfJeAlNd4B5fnWkwbIBvRSenxNvnucWNy88F'
    b'gvY4xDSC2FhQsxZZvo7WplgZyqp0p05Dsz13NSy5kGa5ckXR1tV0HreWnOJrKmqInFVULap2ehHlnSfdpKhKuFqLDc6UmyWgT916'
    b'8ZjynxOHaq80q3qmMm47OejGtDUpQCsBKOWITOnffp/m82YMT8wWVo4T2wU7xy1xOVrdVmX5T7xV0xkkb55Wifsbk3FPSYZw/u3s'
    b'3LLt/e9KsRN+RxU1+s5K3OTKVHUX1VuljdjaCtHMaFlcZbtm3Ayrr7Xl+2JFW+N20s4YAZtYWhcmSbYZ9bt4U6lp2/Uv6XJ0m8rE'
    b'q3ttyd3AD1yKI8x7U7sY+E2cdpd/DZ8Ca/xs3S03bdUQabeTyLXWF8NB4GGHeWI0TfkftrAcAKMCTNVXP8UtxCC1m1l+oxiHPSuJ'
    b'J5adWhByE0rfRcH7/ZYGxo5LsE07wsMFTwDi8LI39IIIvVIzKZMlsPTJVeVPy3NJoZ7s5VmhZh65ziE89oanv/sOvN3HVa+XNnKI'
    b'HNAgRaHufN5t4Pj+H1BLAwQUAAAACAAAACFcvbYAeJlkAAD4ZAAAFAAAAGFzc2V0cy9zZW91bHRlY2gucG5nTLhlVFvR1gWKuwR3'
    b'h+LFpbi7u7tDkeLuIZRgLe7uLsWhOMXdLVCKu/vj3jfu996PMzLOSbJ39lxrykq0moosOgoxChQUFLq8nJQGFBQ00scFh4Tw8WSe'
    b'uyLi4wXaXUNWAqpmkvTw4wbOVlxZHAqqPh71xRz+4x7ZVU7fHQoKo/8/F/SwS5kVFJRVrLyUuJaPyWnX13HtpeT9RzNL3aiioUMH'
    b'7xJ1bRC9CtMAse6j8pmdkQ5Li4UvS6V121fdGK+O0bxpTqaIMJBRQ8IeZUY+ODxUDpSorlmGTAHAboKpJ4rEWriALn8US2DOw5Zu'
    b'iU4gJC5PQE1WbrGaem/JeRf5ci9yv7fuPxWY43/e+D472+ad23Xvu+Z42rxk4n9aDo7uC4si9ztwnplFpAi4ECywlWY7fmea8Zux'
    b'ed2CP7wPmgmVUhAs23Wbyf/Wbt9iV2o31o8p+pISV+lpVLPrLiBy9xsWc710K4bC7+DZ+0GEk5PzH4zp81nuC02aOpgxJ+hC/zVI'
    b'uUkajiYXNxsnkLad6knL4zhRlvzRaDhP9KVf9MUIzfgl6kHV7zH40TtdrlDEOLOdqsZd/yb/IOmgzvnUmGwJBKCMR+m579jyhaAG'
    b'RYDBYAGxeJZPHYbjIN46jSbt93jQ5HczBUJuQgIEVSUMWD6cQ0aXpw3G6vRR39WF3LP8pPuUgwqkfE+lCPwGg6nLoriY847zbsHX'
    b'MiIiog0xNuahNtObgjS7wjhZ6VQpiv6I07Sk9yxHCxUkhK5PEoV5UaI0AsXtqgc+csPhCUHnOL2d0Xcl7iJT07CnEVfz/cK9D3yZ'
    b'tVsKcpc90c7fa0BlqeZjzHZST4GpptIyMsA6MTTP+LSEfJh+OEIEm+70tK5xu+gVDYFHKfajqArYEts0ceFjqTEpVcZXwfut4Pf3'
    b'Sc+bXJNnRYHPBfc5i2rdwcPzqGzrZ8/yegmT+jFU76laU7o3/tE1wRSSiAuvRQd0xdVYwT3VNF7oOdDoiNC/Xzcc6LjzaLVGdl/Q'
    b'1L1eemniX+rjFBuBiRznYoUElkLUCGZgDMk5kpZT38EkN1yORVE2icplKgNmC7DqVEcr/M8pIha5s9QLHwNZtCLDGxLliPwhz5zY'
    b'fQf8EAECe1JpJHAh0z0w5xIZLqlyaiSNZbp1YYRCM9z2Uyj5HRNaIqHUe39CWkQE0hpMWHjn2iAts3HQZSvxMwCMhAGXcYAnjJqB'
    b'0XcWhgQhmDINoii+dzf2WDUY1SzoMP4qM/QAY5OHqBUOnHFpOuZRtlfqlrfOWXI7LDJ8wyL2m/S/zcmZwYJEQ99pYGM8GSOhBRlm'
    b'SvjkLAquMvhlCRgZywwdSMZ6RxO/oJDZnywj2nB7OKJQxEyWJe6mhtT2zdYhjrtsD7vVykmWpjENfnLLvrcOnWG3Zpa4FivjXDc4'
    b'EuDklMFAPZiYl6tHzyrFSl2wVm8TL908t9dyTp2yg+7qZ1NcFinx1rYzD4qPRLAxR+WgXXP8apVYOTKSJlhGtVModh7/y7UwVjlf'
    b'LXrBJ3f6vN6ps/28Q8rH/ruN6Zw5Q/79/YFkvNDFfnsUAF+enxsZdZNPs6HSbfrbJRi8Ek5MrQmsjblAbdX+xZwUMSCNJQJv6aJ1'
    b'rUV/tjgukQVUD3RQyfPXow19bo1NWddUKn7qItiS7Em/Xal6v2+zkxm6yBsaIkYkTfs8i+SJlmpJXOjP9u81nvFrcZyiUZVI50Xf'
    b'aQ6yWOyZ7zh6IVehRiLKLkWPZ9fc1tNiy066tOrjfFb4ff5z7344426dLq04lcIWvOH0ZBu+ExEOCs/nTpKWGFcXFfQLnKBMwvdZ'
    b'qPRaigxt46XfpZRVLwLOXt+s9eqmKyV8pH7R5LhXx0SGJEwLJkbkBYkeatLAI399UeSNnryMYxkYAyqXKF5iB65Lc3I+RRGG5Q/Y'
    b'zCTPc+VztNaLl7UoTU18hzde0h/WyiVMcaSwhKSoaofBDTDbQQM8uX8egW1f/vH1/Dln/YyfMcwOH3FkhOK+xFNd+ZQCApSMh9HS'
    b'uK18jqh3b9kcDv/8I1GdjLBl3kdvMSDaZERYzTfL36CpIk4fKS0eqBBY8GrRbRvIlNc0qPCM0JN8rv7a8y/nsiFOOLZam9y2smk8'
    b'05IrH3mjoW75r0UjFWWdy++RziXP9iBWg7SjvrrRi/BIC0h3jSUkonirSnNl5th/PK1Urd8qGwbsx4uMwCE5S+jcS0ttw3rEJdD9'
    b'gXvFOZTSIcebPxIatOAQORbTuxvPGdtxq5zHUCwJUGP3/Y3sKd4hsMfxhKT9n/hRjjK0OUnfl6N/j22INftzzVATUrcNm5Ern06k'
    b'Lt8UiAelvZFijGlpCrGcxYarqaRgr7D6vqmGJK2WMrAm3SWnkd/yNcERs0minMkvBYe9CLSsxWZ08hvUy8XI9JiWEiSUqm6PuVEb'
    b'6952nd3koyAttEyeC62g6DxqvSaw33mLGLxNvtw1Zi/4m6i3hIwSWoKoQMAm3Rs3i06N3d4hMbGUVW6EhWa5W9E84IgfXIk4EX3h'
    b'UUF5UqTGU7B+bAY/wHw/D/pZxPIODvjrX2j235xWOQo133m3EpvymOPP1+X5SEgLkTJNOrgxLR5/ffP3s6ztpnmmB1IulYpdssGT'
    b'Qs8Q2gSuf4zzSHa0VWUvDMgIPGmqr8/fiUcM+12bQtu0gn3gvlUXfWnN/xFHRpm2Zb8s/p2jIYgrq1XHgmm0rtPvnvK+8vkp7rhg'
    b'89jvrS+EDxSiZqLj4awWaGfGvqfwzJalMK7vhx83ePKnLt+RClc3ZvLaqTu+SSibKF7ZczmdcwjNoahVmqJQvGjIXiZSfJOZy2pD'
    b'7VWxjVwSkYyIOIJ9GstF8QzVRRrNkSLxbKidnnV/0YX4lvEs9RqJE8io/giVR74w1kwphBWzzRqOhGQheFEVtEl51DsJaaLd/vF1'
    b'+8aJq7imTWoqInhM+0y5Z6yblb+/66CK6Cca4R+w6wSFKAe9h8Z+jttivviSuLs+s8XTTUNtvMHadkDR+40TBK9sN7LBK+9dUP6+'
    b'zUKgwbQMowSeSGWwAxDeCdEMFYeLGGVP4mdhks2zyCfOmDVfGBzVrglmQsYqPs1AFQzpFj0WwUhZlZp1AJgINhzfwUlSvLmpE0Kw'
    b'Ndt7d3EH5g2muuqOTxyFahwbHDhIa6VuCtDxPXh0SkRqDZHqcDvTiqe/6MQAL7bTb/zz1L4yTXFbYvMP2NpdwJzKij2Q3x8/fD9a'
    b'YMbsGCssoNfKgSjN8fTRCcO19EyZvJ6tlczyFZW7TbW/fYHT0TQUB2FsyPzgiJlGLB7+BLemzSXG0a0raW1wjmVbjaZlttAoPsCf'
    b'bD+Ss1HheepSZoQNyD0Ibnzvdy/I7N5vtG42fL88Gaj708bMnqt6Czf8+++XH243+ODTOXg/PADju27P08KAGcFtLkij0nfrlLST'
    b'1OFMAHzoOFgV5n+WY2On5ZVHRJ8sG2IpJbMGMRldHUi5uh8h1CxTDwoHIv9syy+pf6crrlXafTLJf0p7bJUxttnO2cjRRuiNDJZs'
    b'5ythQQ65okuTe0/fkNu96aOH5r95lR+VuGQRhinRJIOrLH6TIgloh+5CBdX9xHWkqeOj1SAG48top5nKIndsodFXmQ80d7+eupQS'
    b'ZdA8vVvbHqJcVaAtbdES2yEo7GHN276e7DHOaLYvDWexWq5vY/rnv5hPgLizQrO/aw0//dhuqxiavZagTGZuitCKR+oFZMD3QdvM'
    b'nBNhCCmsXd7WBgtfsTNv/61R+5JSthtxS7V0+9zG0QVuv23t0YWGTsKEBonfSWMJcwx16xWg77rfcMnSsi7Ig9FsfACf/6gpygk0'
    b'gXKcJJkaf9F2TuWl36wRQaFq5lDZY9n/ijlv9kto57IhOioGkYRQXVnyJXBLuqF/2u5svIvUMrmdAR0i4/w8dRk2yzaziS3X8Vtu'
    b'UpGwL3tFTNr8RqqiGmOm9sh+9aWNNSneTbQ/eo79E9rfZ5nX4M0VgwIKaOibzXNNkx17EaSfh3yN3IR2l3ZWPvhhmfu3XIXdudoi'
    b'Xm8WCh7A6gISLWD+mvSRsuexKDj2F7facN4VUrViEKZ06e7zhBunLNmT3P2RZXIUrj2+mZmnmicLPse1q5B+oyfres2cEhJ4LnFm'
    b'Vdy6fmf3Z2i9a/yRm2v6HYwsOgXm+HMyZjgxOLhWtfnDV+T7bahSSHz4zQ69dSXNemAkfL39QSHsZikHrKMqomuSFE9dvZ12WOZ5'
    b'Uh3smpLSWSrqyfBuEVVrpy5xIXvtHOOXXYWHXXSQB5LnUL9g49pvpfkCelfxwsV2ljX+k7tWVh4hIhioicRD3xNE/tUAEWZoCM8r'
    b'ndPYF22nfeytDrNmMZ8zAP3hy5ISw7f5q4twR3ist10nEeaeEaGzakWFZDCfdDeX/SV9kSE6bXwf3GOgEDcOS2ztwd4tpNuu/zOO'
    b'rgQO0Svdt1hEoIr2whKh/Cv7W83EPtLWVvDAj98aL/Px4csKCa3Qp/LhvnBpcypXDysk3Jyf2XDfiEZ7QLx5llJYcxzoXwDtgZ7Y'
    b'RJIRIvhDNU2j9YQUR5a3Tp3MkntEOFGSeLExhSQUOSkQ+zKhsgm+LBVL29AFt/ussvN67EbdMqdWq+NWpVQ/3VtKQN8cB0cWET1Q'
    b'TaBnTNpR9gPNCPSwQ8UCFwiqW6T/bUfoj5AQ88tfATJLZjRU4DG0bMJ7LrDl8sylMNOU8SH5BoaEnvskDAnEfUZxZYphK5Uq6Pqz'
    b'58DPu+KyKuqkXE8ySGQ5zVRi3HElSiaYSoIiR052wFLOxOfP5m+wGB1PK55WDlB5F6x26wyVjxAzW2dd2zA0nxnUaMXPgxFXnjhb'
    b'qNWNaYz4L4RjOZIkNKT+Cl/YHhsJX2odcTOOXSejQEg53Fu7uUAVupc4JezyVuQMR7hgy07sPNrsJU2CxZ6gUzRspe7E+Bzy7H2Q'
    b'nq5xRnxp6LuYAsd/ag7sgbnP8/N2E31ZOud7UQLEGSp9pZ7WodIqUCNgYPsaufd3Xp0XeE66eD9SBiVCSUEic4MobynuV5Hzih0y'
    b'ag6RZX1FsmHhoGViqCfUSSaGiv3SSaH9Cc2yoBVzBv1MeTgHbDHaA28jjwbrhjlPb4EPRTLItIXq8NnysU8w0UNXm/kJFxCl0A+L'
    b'NER/dIOywZaBZenbxNaECsSjQvPFvz+wreQs3woef/lQ7gctQwbMblp1oONRd8oa29+qWsw5XRS4ooDxTqdS8uCYefz0yMNKVhs0'
    b'KFVBMi8245RVw6fkVQerm3V28zb162D9byczLvP/LLs/47oRB2DYVnlQIIFy+jNm5BRhQsnxx54dK1Ad39CYvyx9orjf9febKHWQ'
    b'rv1gFXs7kCz0pWB6AEBYsytwy4FauKV0S83iM2QBnfrm4umZfSkxMOcT72eMX3I+tEzIda85dO+eJEU2I6NJDNNTCGmBnruv18Ht'
    b'F1OfteEw+Tei3QjPQ+oX48o+y1G+VFYBWw2j9XjB7NrF3XDrMM8FzlSQhY/d+OUZEcaojWEjXawyrgBIyynRYn1Y7AsR0EExKQho'
    b'pS19tlnWFAQAKgTDFp/aBBGqF3zRgqlaPSNmLPBK4xgdtJFQT6Anw/mY3hgZNz+t6hfDa1iI7DgN3buuUMdJCzJMubfncpN25guQ'
    b'LzzTdJo5eUgJr9c23sMl76/0+7AoxPlSHBGvlDssT0dJ8ihz4R3CXnMg3MV7w4pbUvIOgMnLhBAWH3Gb4JkWP5ep50fCWbZCezV3'
    b'YqIYW+LBRENA58V3ZXL4APv7S5oNP6lsW6bE52hICsh8i7jrZ6n0FkQ4Wk9YPnCp1bvyNhpAbaztDqQc1fVJujKcdzNGkTD1lUgw'
    b'zIsgqIqzjg2jUt2qWRUqHCU4nScbso5Ib7SaR+/xGKrfS1U51zJE8lpoLmpb2hdFN9jHiO4r+a2epGMhMcfMVGzD5PJg3upG6Qo8'
    b'Eis85oiT3X2UaypNXtREFCruYIAZ87okxaUxI0H+GnIfAnXx/JsNknSWDsUPQdrrxIrX9OgN2wNVHiEdbRO/YaAdEy82NoVdDbL3'
    b'WduJLmenxcqtMhAP/u7qOsqPjbiY5fC0sWOwnrBLQDIjQg5g71qOObSm/6f5ND3sxW1D/LP0n5dgugc4vWhQ+DB4mbSV/jV+o+OL'
    b'bDcDO+10zBHxFlGK2QFBO30JE5FOXmI9yhUOnDTn76dXymVCA7OeXtNQFUq4qMpDpD3rEsrA8H4VZ9S9UHv9dZkgOJhV+kkXc/+C'
    b'z4Hd3tmBZmUqWcdxrVzMQG6/7pwSTS4BSuSomx8blCqzUNnWZdPNxOD4gmk9j4EFgbDqI0J8FyysMvVsVD4LssMVZv1+erwgtmXt'
    b'iwcrPSyl779Cfl8IKgFXJp5M/0xXddZqLp6nb/oqXn37CoySt3czsENNcl8pEqYcccj2VAtswjH6N7bUlhIphW5HQ8quNmmQBeVn'
    b'Z8pFRBFf/Epyk5i7IMxZO8VNEPRkv57OANYa5eOmL3EL39zPtlCwkNxeH2piRRhVnWFix77uqeAt6uwNKABwBt0TwqWmfpURO7Tu'
    b't0fCmVlpCNnOyepibQ3eGzzT/HKUdoYKy4vhMdgsNf7XqnYsaEaGnzQHVduAApvgw8ij+/pOnwfKPFHNt5+L6IsgJSsY86PdZC2f'
    b'iAJUu3JLb8j1S0Pd9cbo9k/zXlo9uJKQ42W6Q7ce1btjryl/q86lrOf02RTthmqsJtI+rIn7pv1TUXGLQKqqGmxnmfROYo2Qyj57'
    b'uEZ4quOH4UGNonGnIkX7N3H/EEQ5VKXk3UBmCscf+lAtg4OaN5oRdd6zn133j+Qmzqygu8Cyt4qpQxJXhOCN3CeLs2rFIh/a/EAF'
    b'+Odv6Jj38VFLQcA6xaSqes8oruKlp9Hq6XN7QGOCWWsiT3QFAAcbTBd7+tN1u3D88JuBMQWJJAvNv24pCGAXCKJ47523pDsQdb+R'
    b'Xld8Pa/os0FD6LK0kbZ4Ba+pBFDgbG3jYeKg9BfFJe/4MVGgTbIgbYm0rXN1DApgotUYtk9cuH5txut0mgt0sxrRXHNaH5BgYwxL'
    b'TYkML/aQ7cfaVd6zbMcMp9axF9FTdZ40hjAqLZDcLxYpszhW5wR5509G0uBYOu1PuMEC0Zr4AiuRvtOgQLbP8ch/CtzLHD5roxAx'
    b'hIZjYiDoCERJ/SlJJOyarUpuHgt03j/c1FvWtb+zMZFgQ5WcnGlwnU6ElyND/zEqOTXpI3pnUiTrrV90RWxN5FOjT4EBCW9UrVr1'
    b'eOW/rovLo+mvHP5urzoD/0o+emZEVJ3vbWwiiPOx46zJA3liTVONQbaw0ZTeSBS7a/YhoYTcwIk2XbzJnuXtoXhL8TyEsurfLVhX'
    b'cRmZXn7+piHt21EZPIMpmqyC5WSeRqEdO0NKvmP9ekvhRX0R21Bzt+i84lBismjRFeewKPNcA9HctKAtkGbH76mDrt/KR6m9y4NH'
    b'CWbPcJ83GiDmnidpsehQXQYyKd4yFv4ypmbyQhv3+IYS27ahddoZaTJZMou47SP/o6uQL/NKSgxb0VOEOMeHhWOTVmGSXU1Syi6P'
    b'e+jHeDTXxAIvdZP2Ak4xD6zsjeiUDBj6pprapixObYU9fZWwI8pzy8TFD0vngaMVvcz9YQK3ouYymIl1ELYtslD7GteRvmzT9ZIN'
    b'FZkMS0x/Ds4PaxlVQvpa8V+/562+brce916Omepj4YEoM5ymno/WWAGVHvNyf1Sd9998FQqtfRrqxCO9mgbYwcbxNLIDQ46qfjtC'
    b'pepzWTsxgUgRtJ8Qs0E0Yms7TXSD6jeC2+8F6PdMtGUfkgnDaj9tjJ6DgwkXaiLltOkAcdW0T2Z5HSURhqNQQTcb4k6cpLiSHUQX'
    b'CLi5zYwnwmB2prVnlTUUjCQZESOZsxonFzISBtscuhgRfnqlENiKIa5t6Kgqb6B3CB/6E1xMcLYmIkHid6iWlIvB1nZQ6qfzfPMS'
    b'bsqCNhpjBvrt1qXqHXl1th1uiGQGdgqZ1XOe+MI73jYFJs+QxMZQOPedywLPALt94bA5w2dIGoflzNNwm9dJy3C0thTn93Oym+nM'
    b'0xYTkbRksTVjXCvjF8oFzuQMIoJ2B1c8iTV96xxxMXyfjO2hVwfEMeOgGQc95JgWzkxIo5N6OpnOO02sIAcF7/WftiiOEmr60ZAz'
    b'rz6F9oHDvgs9WJW+UnIO4QSons9GKjM5aQf4tzQqKLZhcb+le1GiVkt5zqTXG5Fm6n4fzz4hHrgy4w8n8TaSfE93pjNB7iusTFDr'
    b'CBjzLFH5Sfdy7WADWzuwHJCSGpIwrTiwlE//DtUlR2rRx/+XYHRUCIiptprFpzN52Jp9TDfR2xeaHK7LKrXcdvTrMIPrE/LTL8i2'
    b'jb9mcfG6A4mSIxesBsuEzlpvmk/W3Y+RU8bHVtKFeiqpnFm9IXLw5K39/oRvRv41v1tkSeWusrcd11GO3gEs1s+EKBUNAuSVRs2f'
    b'UWiZrHZhPukJooQIdKSlFpYGplwlKhtQ1H3f5H875dzL5P8ZgAm0Lem/P+xw8TAwZKDQjN9nVSMOwzgWzWCrWWuiCSBPuxrqta9c'
    b'Ne5XSp9FQgT0w7fMXHs4uHQ/2izFgdqT3ovG6ETKrbTIHA+KZxyjxIeVVjifXLWXKQfVYEvpaHnYfsYPXTnuoAzocRsrvpteCRvJ'
    b'SAh2Cf1b07I2EbJkqc8bBeh8hZLk7Waz5x9N8u/3KJvV61axqhqeYckyEnu0TNvmhQ+UC8qtgVsI1STo/6E1VR1tslyMKPW0Q/Sn'
    b'H7g6GHNzGJrX/mAWwWXJ79ZTEzpBBeQIajPClPgKBi0INIghMgb/EOpmAzI2D8GOEIq27kbf7Xqp/8k7hYizoCkWvTv1Tp9vMhCy'
    b'jnHREN4eG0uwU/8+ExuwJ+f8Ek5KvNiq4JkahSfPH1Gy7YhD/YaHpdg8h9BjR07Id5mvtxXTy215lccb8gnrdIRstE1Foq8vdKFL'
    b'Oj4XLqLMhaZw1OKiKGeAL4q+5utqAdrPkkvcH3VeYywwsrcppZxkQn/zuQJYgtmBxGzX9bfPP8KLLcYDTHw5Akw8Dby00vfVSMTk'
    b'SMXE9OQA+5YyDAEtHWl0zM2N36amVI4Clcs7zv4xnBnTeMej37BXfUTe9BJQH/72XHMv2zc2ij9sXOBcm6e6LwcjHji/kMFJBNrA'
    b'JgAGtUSBcT7VQ//Oz0Rb3n9f5jFcZ+KktZ0l0TRjJmOvCwLl+Q/4PMSs0846tycRwm22xtq0dRtP4wixhc87OH9M9xcBLuWlVyGa'
    b'zeKewCjaW8PZYa0SJElV9q44H3vOKpAZt/2qIpuAPUZqZoSkjIzYKdWLlx2FB5MDlxO11LoScDLfnIH1NLS3PRZUXu4VWcouCQ5t'
    b'sVYjq+fUHgYZldAoTg37dyGg/YFN9ynT9Gs1KJQoVxHZDKJtNTXSd289apomTQJOQDQEJ8RlYXrqckSjaKbsQlYRMlyrOouqD+9n'
    b'mmawwMeT8Xh/0KG9k3UUXzBVj0u3W+x2moke9+GCfAm9NGrHk2xO1d21bPn7fJZsuKOGx29SWZH6KMu555ti/vyjtPAuBppHRkoO'
    b'sUAap4YUAZXVUmI0q98Fk/Q8kQsrTgF0DmXC7Ue26rpO9nY5Fp+chcLHD/79bPlLT1p82XOq2dwPDhLqYgkSlOCUYLzTn74s5Caf'
    b'f0eYEO/Rn+b50Qd5hfeu8Q3uJXveMq1znaKdQdRsCZ6K59dRE+z1FGiy8BYbNGFshK5xgahtUvp0AonbzXVKBmvm8LEfapa66YyI'
    b'nvQGk8pNqGFCu7h0vvdR2kdTrN0wVi/UWfy9SAcKnKuyvkyJZmY8BczKSbD96iShb91ghyXgwrWZzylwxUTB5MFIr51V+sOUSx54'
    b'YINcjCcofkyomSngZZRYEjWIlyLG1qwcWFHTJPyGp2iA5G0osRwlriHrF5bIIwcMaT2Nw4z7nh+nvMGBdfM2f5r7bjR1fQ3vDV54'
    b'0D8tWk7iQ46qg0YTwesWO/3pSf6gNq6XvI7S/vny86h44mf1KNV4Xo9G86YZDvhdKXhHwUWtqfjwP86V73K2i6rzFsszgXVFnaAE'
    b'VovAIZ6zGP+kOkL7zH5aVNA9wboI+R05MlQzTglLeoWSAazkkqeAYB06/ISuJ9l1lUHEp4vyOLXNZW2lYW7BVve/r14syGMyuIty'
    b'HvMotOjp+qCQRoESKmT3ibEjPeAGLa0FrzVpBOwIjMUZhDcQOXbuawavVnlpLQjejrpJ0bHZXz5TZIG8nS0FR2pceYug8VshGYY6'
    b'X9sGOM1CyCMw0Y+xysiQGSXVVpRlIIrfaFiSJll7Sd+RkcYxwUkGH+COKcDYnGpFOJBq06a6gNCEZLwbAS9lLSuxp5j5Tvs10IPP'
    b'tuGTmNxnZ1yL4BiFzDoYYRZBmkEVbXkNw+W81Vtc6XY8Bhd5482gwKJE+IEDsVObW/YIybAjW3S17+9igDWmzvBCHanDRQ4bHamx'
    b'AOciALl1MUlx6pmjIEeyJULY3uq8tomZp/y+XqB+TKAFaQL8QCeM0A35V7KvIZPjh2T5nVWMTCQs6RykrOQz/dsaxBVx6Y/TlAg4'
    b'yfE8ePO6fhdSpZ5dyyITK/T4+mJgzBPCZR6tkAfYTATJIyLfZOCcaYZ5R4HXW56qJ5yITLSpFKks/XL10iQFBGFifOGOxC6cu+YK'
    b'lgYdGemaKoweGZWCPij+OwvlEMzNy8BXM12WHZ1fJ6111iA2Pf2X/KvpIMOnUAYySGJBAVnZ7AwTBXmOEhJcMAjkw6PVUzg6HSul'
    b'hsrhmOF8yF+9gsxk+KBGCTeNKyd7RE3n2Y2Es+8I4XzNsaMOt7OC5ngSoyx7HeQuXjtBE4xc5e634X2MJd8khtE84zpxUOhQxEXt'
    b'97AqM1kwewQKThZJj3cFxzuHaSfV62zw8VlaJtrk8SKznuIwdcQRWP4TXSR9U+4LvcSfibBMKaJlQEIFQn8rOMH5AARx/o7QYvgO'
    b'LFAgL3Ve/T4+DYEiFE9SPMULzuU5bY69kFIh+8zB0P7LcY8q5VMGrHUeqnt3JAW4hgTZRV50XCXXATlbNg/gldX5fGNBcVseMqsT'
    b'k9ZsVrFvT88nwZQqOuKGWkyJKT95tI5CNuxPVPXRAQ9iXz/f2eezVmAG6J4S7Fc0Oqdax6b6pJoHTyemNyOQy023ZSfVT5f/nawO'
    b'cAzsAnxuj2rzH9apHv0VVSODl226edPnaizdh6/up0UQp4yuyfMUfwm8MB10UDOmwOS+ExazkM2uIcGLiTS0pFCjQQVdhq6SZh7k'
    b'EU0jILMBFBuoHiRPE6vJvt+hsh2IesFyRxDdwRSrm367CG8xQPnBWVWfxeyZxXqcg3cAzL2M1ZolD7liXxpTHlYMH5/v1LM4zzdg'
    b'BT7eSvRQ9ZnJP9F1FJw53tXQ9oDU/g5moCbv89+tpVhDc5ioZTKHtYu9Ka+ZZINjd0heIi34Pq92Z98jFXD3O5fefHsYUKhnSK7V'
    b'O9q2zDbJXdjGs7buQeSlPWSChFxh96EGI+Cn4YZJvFNpsZswSMAdEjcS/eWaa9kwMT6sSrady5qm1Cpp+LlYRv1xvL777vsutopT'
    b'Mh5TMalAhX5kAU6Bjj7yRAHZy8nvV0FECsOLMlXIwLXeg6R8Ta+UXxcex48ar9rZNUewR4J8pu3IL8P+YaMs2sJwK7+DwwT64qm7'
    b'0IZMEkx5wyxzJ5s3KkShq2EZT3ssYz+6HtPBv4qyG+LlTwzUzrQSBFpUbO4TAk+m26hpu99KY30lSD7vRfKlVVc20YWfQVhTUWUl'
    b'yWyXOjQIlBDSp8mlwuH+DkynDzl3Ig05OxGGSd+lTbrgYiHZbCe77wI/lsdxqDVc8MIJnv6FhfCiusqZ02edo789cj5Qy8LtEFdR'
    b'2eulDj8aP/EZX1kj/uCg6isSXa9a1XJTAn9Y72zpc5gJDPGfvVlYKlaCqfsuxoYQQtWy051Wj5xfJ7yxedsjdb6xZWnWc77gq2cp'
    b'83mWSzzfJYt498WcvAbB6bPA1xXDw/IYrNr8l+nmMjaNmLqjT2PnUe4iUYIwH8IaQAUE4+XZqK3yZJtwGA6DYSWhi3kw6c3+GRd0'
    b'e+0qqPlmNVq4Oy4956iiY7YDHKc5cL+JIyWX4e/TLvTzntI7zbUWpxKYJF0TfVCO7eBxIe5n74+7zr7S2boMazgqQuyZN+nq12C/'
    b'CHpsDHpI4Rbamq3Tkyazx7WSIDX6zzu1SsHSI8N+2Mfixe7goVaqj6oDHyLz3Tn1clQN6oPOlWpWRLz1m3S0KsNzj5jv7poS9I41'
    b'+0M/A64buglVVJprQhOSrDUz40+FvQb+XP9HB0Xn41ry8DqUZUvpyfviht9YPZr4oRbxY5rRgBwVgmi567DE34Mwh8f0knGm6dCi'
    b'U/yeAyt4H4jtlyo1VXJaPgB5Me+JcMcHDIJzmy/zEdlmPXlLzDtAdGj9HDoVVwuLpK2ASj7HLVNNTAm7Vkd+6fK38P/3e5wh0OSb'
    b'9Qn8m+fjUqIAVYgHnoji2XLLs1agHAeFQn9MYxmbiDFJmWaYefF+RFSBVyxOQ0gaGu2buFgrHz313cl2JIHz0m3cU3s/xFhebOci'
    b'VZi+5UFrCPAhLH/FyEyVBEt4pMOfMG5hjGs7ZYq+gaNH1SJd9NgH+GXmW/atZDw/lFU/JH5+ZdJvHfvys+S9YrG5TKAIlk58XKo2'
    b'7ozUgCHhx0cS1QkGGrFeVzPgzrZuWWBTzX6PuPGgsyG9/tMkkvywRCJPKiIFnOjS43RxdemHuFIFRIO05BmShpCRMtRZ8osuhg5G'
    b'j9gtDfiW8oL+YsigvbbInRv+ELy+mNV8JG4/vImXbbDN9gqatsRypV6bPZX6O6mDjOF/tqUf6IGMaa3Zie2m6GohJxdfaE89ak2J'
    b'XafdMZEESG4+hrFQco4ibRKZSVak3w04dHg3RzLFjLTjYxA864dVf/P2dYhacIRLE654N5a0tR7PCQmxzyzX7hYAtTeGHKDvEO0o'
    b'Auy/A7zgrM4cURXChspYjjl+kO3obZHxCnczgejKa6pmP4tau0oytQj6JlDZPVRzU5/cVMeOE4z/CtkW6MfFUMMHdPU6flFpeIEi'
    b'D/t4+1f8gb5c2fg/jdKpsLE3oRQ6+4uX7xvtxvpTitLaw3NMqTs7EDM8qr1WccWGE9UZ6EZWShG9ugsD9nNApNTHWtCna2Tc5vhh'
    b'A4L1bklB9+M/ma6zHjnS0Z9QH4rCIDmHCk+rLpp7iynkNQBAzU+eC5w2axNjwl8hcmGhT6Jp7bvbH2HzneKcrXW35xNVYpn2SlD0'
    b'U0NIGYIgIzleLxv8uyu3aX1Be6leNfbnegsDKd+yHmscJr24VzGolaD5dG0yuAFp50V9LgOzNBhqjmA0ZlrcOKWNx2cjzSVDHfb6'
    b'6yamLTY8T1voGbyqJUDuwD+tC+XoHyHLpU7CyKAmV6WP9e4XinHVehte82uXMbHh4P6C0b09WeAihtX8r8EytuPAkIfHPkHR9+1f'
    b'gij+07aauazTarvvOYtMzmMwFnH5Kjfo12YsTZyXmU3ak4s4WhjhtkcvyNJLmWQS8MsRn3hP69Trzzd8ubnNK26Ibx/Eqarq+2Pj'
    b'+aAJS0JCHsvv91HxJ5FO79/m588D2Jsvel7QZCZhLFSoRMxrwXpMGO+0GsTMEs+xPhMY3vI/ZbdveM3zYKRZBMkObxG/lSUg9L4c'
    b'+81gIIP3/H6fxOpDe6IgETYqzY33XIjSoAW0IQSwez7fb5rWXcj4lkE3V3QQFMSxUPrBvlBv6rN+3cmLQ/QwWql1hfolaRTaUw11'
    b'g2+oA88bw4BkPI++uatJ1AgyR0Y6Cn/kUHjSYIXGkd3U0C/TftWOvtIXG2c9CXJFeZMhEb9gaMtglfxxqKJY8ddE2L/jyorbjBCG'
    b'Gp1109TVlsNp4Gw7F12te8sv+CjuPQlIHG2wYJrMkAsvNVUWqPvl8lalCTEee1m6M0OndtyJk1jQNfPqKeaLxAYMDASqkau4vD1m'
    b'wkIwdAXd5stohlTlU6UGPqAQ+tLTN/lOexxKZIEIUzUqBzP4K8HZmEYGB/8RPmAuo58smBXh1H5khGV4ysWQELxRcWbCgAqaCXl4'
    b'YpwZ/nd5ZH4wooeNAUvCwPUkmw1jkcFIsMmkan8HYyP4A3+m4q0iCX7ATixgAqHn5B051zKq7E44yTebNXO82US992ScW7ZMUSyp'
    b'KWqipt2Wfa23Spbs/gf8wDpsZriPIL7zymLrWqmAJNFWf4O8ONakhvej1hCLpRo0NBd+n/gtaU7G01fdDYIS43qSUhFD4xacj6TB'
    b'qUe5uRnvyt5DMTw2u78aJsHPUfw4A6sylQY7T0XJMEZdhVmCLyJkbH9MFKPCMPWN/Rk6nJ5q5qg9+z+nCn3wx+l0FljiyQrnhDRL'
    b'jwNpKa/eCNxB4vBS7JxDg2tBlcv6T41TfrmchUpM9+8qyqzzatbvN04jX1lr16I/HJbMDlSPbdLSlQifjvmk5ciA83kRa3k2UudZ'
    b'a4g0jwIaGvYTynskPOp9a/sqJUJP1EoCYfuDQfVZMV4i339AhRuYu2iLg3hVW+4HCtIB0p5azSHTHfFeMtVizaofjLTAe4rlmicL'
    b'fn2b1zoJno7/N408DmRnhml079K5n4krOWdFBbUhEIf7CHmNzyUCPMYCK3iSyjsRdoEoQv80aWLaSd7KoKFDP0FpahervROsv91X'
    b'lbry3HaVagiPf29qD+LbeQvq3o7r3aGapECrDowZRrb2Fk+Ck9p3KVByBGDgA+CSD9rRtBz+XI8OH9W1ZZ4+vOoGP8e8r11pm76s'
    b'XvERBJ4uiObi7vi+fdtz5FA6iD1bFi3byMfRCBz/TknbanL8fCDlXbPS+UovGnC/4b2VRvk08+vrmkNsy6hHkY9jNl9TjS0fi+Qt'
    b'K3Z9sjQS0uXV51wHdGsmQ54pr0YHJsxJfClg+8qk9k8P4wdruOigrf2/BpdbQa9bogRcr6fzom9LuVtvU2+nUtPzoq984qZ6Vw69'
    b'Bz8jKFzW7lLf395Xbx4Fz504urjumuznSqboaCsecbQifI4/z0S6BF1nls9tTqmJDReHS7WqqAnLYgHuIvn//l1UA27QUYBqEm08'
    b'Cmv5H8bkZ8APP8pYFHrEyae+G9FVjwY4sjHADXBLKsNtXHYEYzcdOAY/0QeNR8OAbwiCLwnY5wcSckvd2dYRB/jQXpGFvXfXtt68'
    b'UAz8tT30BjK+P0MYL5d1DyIWiESdYwuPkcR87/T44aa8DdLaxPAoWORx7BOytTX39KfQj/ktBXCrQ/O/w2MoKvr+Vn2odWfOrsan'
    b'hRaf6jhwHKMPCzq+f+O2+6DPmkuPcPifofQXoWZUEBy3H7fb5YwX2WWYEsKQI/V6yZehp++1wa/HyXddam+s1Echq+e/in+CZS0I'
    b'XFBBNRU/rpweFlu6B4Hd5wKMv6U9zrIih6FnNlholjja3BSvFgicP3/krXBCRlQQNCU5HdIch4DRNa6gNRUtiCIG8YZDfUlfDpn4'
    b'blnOa/i6YDFx0wOGvhwkaX90RDsI6Cfug3dO4361GW/C6c23lOwU3LM1iEy2bAZ2Tn1kKEqZUZgCTJAL0vBF+0GBoBmQeI2VnX8J'
    b'xzR/goaUhfJzZc6il4TLNJZJkhre7UBGHxEqLDgZHK3ixqHYDNRLeZpyQjyMakCYSf9goihxSQh7cA1OoF3vb4Xjrp052exitrI4'
    b'azpoN1bPGy5KeYmsdsVJ/vC2NfG97nCZvO+iw7MOjswqOsRr3CjQxafWTkUvzQJ/PvJREIDGGloda0e+oD833LuqngIb0/POrwpp'
    b'4Tbr6Mn/+jX21+0RrWYK1ojGcA5a9LhXGZpJWq0403OranKvBDs3KPvrQprIfwY9cXASvJQ0KHc5H6MbrUMie7WFO8FWy/YqR0ZM'
    b'6FQzti5JgUjUNmOgVIb8I5FSDMjpi2lFPGDFD0+GQT5S3n5AekAJDS0lueYGlriKLJCV7UmLhnBMzi+Jb88u+5JPL+RTyC9Ki7SZ'
    b'xFasIT6NxDP1jeazP+n/2xezDt0CuTFUBYUBvZp0jcKc+EJWgDHIEjsEOUp5dJbjzu5nyIPWu+lluQwlZRLkZ5E4SAAFZM+Ip5l2'
    b'Mj+BizpLj/VeX9PwqPIl29egs9cB3TL1/zuRaZq5FFSW7Jz3NzH7cTs49xjs3OKN47S7k1ZxvOyWq7oxvkcXbTyA3I84kT18wLCQ'
    b'Ye868y4NeRjNXE6Ru/lsnGFFMZVSdaVU40fZQIkfeQWJ2+USDWZb4voKsZgVv1YEQV/TljZkIkxaj++2I1m4LuTKzF8p81FnkVJk'
    b'8T2uw5ce2ly8Dvw+R/JN6slhyuYke5OFezYhjL7clO+1qrIc/v/whOu0w/yLo4TE30Yz4Ai5KWswFnh6gxuYYIKR8H2jQAUhxIod'
    b'Mqf9UPdbIbnmJWdHBTl8+NfDDAAernNFI9wOfq/fHKUkCtJx4eYCQ/31QF8/vM7Kf/MPdHHt05Fuj4KwfzbuWhwNZVIKvBT86EdH'
    b'2+nFNA9YsjyKWHf0ob0XIAw4DUlmZt2zTIJF5rBHuYSgofvXKivFw9UEgJi8RKxwwzdqu/lz6z74gI0Pfl0WfmQGypzoV4cTBrzO'
    b'4l2NCMR+jNduXaEY1f43je6aTBP1qLIWKoT55OhSugWHGZW96gZvhDgNFuUNKoOdJoOE/5aIWwMmzAeD/YGyyW13aCraHSJbRbbD'
    b'FTZuwuqrxckM4vghrTNOPMSkQuYidDMCG1xDbQwLz8jmZqfPtWAsdoCAIor0WvMLTxe1TIhZkkMh4+j6xSHyP7Ovxaj6HGUQ3ar1'
    b'6gbiKdarx9qvr2MvIMnQB2TgJuWbVSuGJQ0hALcqUqDwpnpnbzSf+o8iGfmXJgJAjgLjC6VHPkKHBF/ZuEbyIxfZ/dO/Fai0Q9U4'
    b'WQ/zsGEPdLMZzP9Q+LdWITVlAIXoZXUs+oCqt+LP35euyL+AfFsBjbPAcesbasozZmspsc4TTTLI5RTCqIXpxagKki3jwa7GU/Iv'
    b'Pnao/ywCovrI+rA7VAI7qZ4D4t8Xsh1vg4sP7NWn1qwqxncrYNHh3gYO65vjf6iYVTHgO0YzEfJbfLIsRU8GqGis37jLfZopFMGW'
    b'PEcKk5DlPSjjMfDCB+wicljhA4RD4h4gURQBhi/u8EH9UyAVgp2Wr9j8nyx+V3XOanbqfa1P0U6OoYOunyxdlfDNUcSLIfRv1nYT'
    b'iqmfyhhQoV8K+y+IIyyUTBIvYcoutYIWThERLuvUNp+I5z+ReUf3abbhOkM8Cc6R9ixZh5WvLz0X5lavZ2PE64gSsFa3Nb/mC2W2'
    b'2mu3L8iT5QdMtZ9ZZodZ3n3//y0Kg9PPhwbf57hSisIQiEXcEXfeewJYDVVtibzq/HGl2fPWshmkSp/uxh9rW9RF8zFzGlISEvIe'
    b'6DF6wSmOVKOQSRa6Xv3+z2xLCRyHKaDe5nJESL4bpTM1ONou+qVGboT3I8TMTfc4OuLQE3cuJxEfoM1kaou+Y8YH3O8r0NT5qQc0'
    b'IPlfBcqQLsecuV4M6D0jmkL0OqB7PHcV96y9EjsBNKA7EQUB3zxayjiPtTRYT6nHGj9p+svLnGk3DgQ8svOUbUowWWJJ2p5cZnAW'
    b'/Yb2/P8ftyvgV2/j+wpou6MzUMdV3dV2q5wJiBDb+3le6YAWsi0hdlCiIqcXsPJRAQnzyNFINylr9ri8EsALPmZtGh4EMjst8YiI'
    b'0rCC8l+FSPiv4n5azxdGHVGCaLL6avaJCY1wRuHKtY9K9b/90HBVWrJDkpuDss4rpaeJCNekS7XjEJ7E95d68OAqDM2Tg7YA4GdZ'
    b'eucZ0MjT/dc5JG2gZ2AHBAmZapMELPz87U85bttMmvSloEod8TFsmWpehOJCXBGDfv+pzkerVMBXNuI7vy9XUHuTbn90yaMrw7Aw'
    b'+uy8t1HsgVbgawrG+NCikxl+JKQ8E3JbGSBcfet3c7iIaTEGvf688E1mYM/w4CoMq5TvlFqqLHq2LU3ypbS6wUz0nNSwHbf2b2U5'
    b's7IKxNylS1YyzIqza0+EwYn/lVb198sOTYEMB2wvcI0lbZ3BgFEmuGiXPR8uuUM3Qp4SnUPgWeUAptW45PXNdeTAFxI9us4mHrJP'
    b'6/9GhlU/e4KvEZdsIydUyZXM0qD9X81B+7AdAGV3X7lD6dNfb08nF1fc6Ztk+rureayj8fPREI6/fJn7SmxE1XDGaIJS4FA1T0pF'
    b'OpilHEl3sfDpc+t1wozIGAzw/+oMhOJGuiTkRdHx/ez1TfEgwEcihu9PMCp8b6mBZPqy7jVppJCn/h86g8e00U6dKunczcd99Jnr'
    b'ddfsvjy8/+s/qEuAZHTzRVpQcKHhAdye7x+y63pn3+TSE1pP6b12F7ti8INvqflvCMp1GVLyLhqZhztiYGJNKNOR1P/4vsFOlnTI'
    b'DiGZuLGDJ8S7j1nSi+otkAtIPFMJqNiqXUMsqKTn9i1b8tR0GaaSF0v3oiRl0U47OtGT2ydKYQeH+GXclqEigaRN/W/fM59mY3JV'
    b'X+eCuQCvhbXdq7/L3KU/5kDyR5HND63DxpcD1AVFp6O+UHw+fi+1u6czJCf2R4NIk9w+N80J1gzdKTjxrsvD7IzMz3sTPHn4M+wS'
    b'm0LR0HW8emkJemj6KJaU8W7A9AG8nOtHAT3BkXGwUz9COs6ffwbfRdaybj0O+pu8qoZjhyEMvfT9WAQLGv6nr7Ag/zxemGdQ5nqO'
    b'f745fWh58N8Pn7hX9mfAUUcRJL/rfKX2e7uwkbHT8w/xFnRWKb6W6o5jVJnDyD1Csx6g2k3hQcrKFnD+RmOuEdfakf6uYLLdTKbI'
    b'gjZbhaABGC7P9OrYFDUeM3twOmqE19wKdDcHt3mcxJSUOD9vPKe8Txb4p7wTcEezsaQbKv/nX9xC5UxeN1KF6VW7NVbg805+x8HA'
    b'oOWA52+delUhb7WA5RlMiZfY3Fnrh/VOk6866kSJanu/ObTXeUwlw/SvxZg4unwVcLmo7b/PAVULFilpMWj4jQbltpnve14GWSht'
    b'EC2KonEAcDUL9Z0E478BuezQdYZwotn41zj3EGHuCwwJKBIzWcG8I4bhUDPEGofEf8lEbMMNR72w3p2EcUQ6vhKUDwVlX6Ra82u6'
    b'qNfF3QYkoMyXyhYSHldseebvn2vfvLABMR+dx2RWhIwHaLYH7OAU/A7+nmplYaWORrO+0mfaMTNrXMTpav77btvvMqOGlO2O13rT'
    b'th+eCye55VljU6/L3nOfUYsC84uBhO/yYgBDqNOzhL5Yk9nqStEHK+I/kv3HdAQIkuYbjxKE0MNBC3cFza007J+yduCzi+dBpPft'
    b'JziTgmsj0Qba444UKarQb+iMBcRv14vbLzcN6PrKUXZt9ulKGqM/sEC3+FhSQEyofjCm5u5LOTQSLCoWWjJHZ+qFT3+pYN/QZONF'
    b'S+QAeW4FAp5ZALYjJwvt01qsvx85AWtoPryMQoS4VNvnFRqMA+/h014b9I8uJv5P0vIISXullERGDo3zEgDe71DBSPersvz0+V26'
    b'GiY06o+++WujrsUak5xpumMrLHGGIaCCmVBDr8Fc3TrnltjTrKyp7kvlkzfjFLNRFKLHTJssPqARgUMDH0BGKbLiiF7g6KQHVev7'
    b'vZG5sd9/NNWG6bBIUCV6MgSlzulZqkESFPekhRjgnT+6vRHpvoDuvLhHVEA6yGDRy0HcH63zYWiL/x00YAfoB1RDg2uia9sn2RlM'
    b'4RIW6xXq7Jse581zz9lJZsmZWslu+5MBZBWGF4RZeXerPdD5Ynpn+zPYAUE3H3G+6r/hF9EnEzSgenPF7qlomDer3+uLomz8sujW'
    b'z7wvrLJ/ivHiamrQiULdO+ogpysIVxFTvOxGH0vQEJLG85+cewBzifUZcdxs/co13FyUZLfu5+LPHb67OWuOJegTP4Ed03k3+NII'
    b'GHHb0SCVZCA7V17YA3NEKR7eoU37KpWadhLBliu5lUcJW+UHY/T/O5HhA7a2A1+qCLtdWaeDfz0Noz7iwMFn183qFSgPk90Jk0Ha'
    b'arJbr4ryUYMUTgZXPM/BKWqQOkm1dO3Ewg3JtWEYAIzpFdSHyRMyftiX438GnxmYgTTufq7dqEItjiYCVawEfAqQpEh813nSrHe0'
    b'LIXbrzi1t3shd2jjKuyWBtbWlR9kBT90QkrM92NzjFRYjf4thqT/DytUEKIrx29kpsE0Wtr1FBvovKYON0xAsE5cs4RJMiqb/YNB'
    b'2F6e6i2idsgSfgXSvKcK/gXlaIx48ex89FV+udDYxBEfW8kuoUPZ/5UQfV2/ASHc7oJvHcJZ9JvxqK0b/D3M50T+iHmFAgH1uQxF'
    b'D9svFEV4/KB9TUdbLsy8lrJgQn5GmYTPRQ6peZPElTfhf78NHkQPaumr2zGSz4yy3c5WWNOgbc3RQpwrFa6FpEFr4x5zGh22hQ6x'
    b'wPDthWSkpqXI8508LXnFmPFo/R9QsJ1td44FuACEvlczxWSVhbmS4fUZrs6yzqEKGo9LPBsTIBELauBmKZPk3tmn8a44Ftge66+h'
    b'y296Nv3YzBWePZPdISEPq5XBxrJWFaGHFO/HeWwsvp6R584FlDJPh0OxJOHlnyJ9yIV1XY6J0ZrfCQYN+Ylnx7ik6L/jSqIsspBF'
    b'5Xta/bnngYODo8CKU7E3ro0GqHeD9FygNTF7yguoZ5uZa3BHFo/ZU3bEy3f1m+Ad0ZwA7RjKEh7T9v7++tG8LIC//xRNDbs9Z37o'
    b'xrd85+Whv7nFU326+4RiUSSK8ypx04hMnbM/9QJKzr+LV+ydwOWCF3EvBY9BMfNELw7NOgtoB5Cl9Zql9Wog2HC3rz4n7d/OyoXE'
    b'dZd48Uwc1JfXxgEclJdWEEiYa1d/9wnc9dthyVfPvGfnTIpXtjKjELXjLy7mO80tYTQP/BwZOYAlF8njMQqZWrc3wcM5n8WypPv1'
    b'uwMSEwSEn+hHnVkxABIgt88ka2UBiZ/ef6g2R1I8IWEy3v6rbwDmvbscIpTHMKZaLEpguuZeFdrkW8//qlfRtqJK5EhNgPrt2qPj'
    b'oREA8NcGTePLdSyt+AEfYgGouhM9ubvd25q3YnxjR5MXFU2f1O2zIkfPcuG1lhQURywSQUE0dFs4g5vE3UNVq7QAjMiQh5PGLwS4'
    b'+noTmCDfXKxqBu88h2el18a46PL3b2pp2aPPEY3awNFkWzbCXze//BpJhNgMcyZaQdMXh6Nq6alaKRCEmDbXx4g4zVL0VIporwM6'
    b'oUWFVisrJWxCzrKu0uonjuVdptfMOPF+f7/gqadAK3LxSv5PJn76wzX9rlegaQkGVPMDJ8LZJRjtdiW+5HnyzzcZqtphozuf/AZX'
    b'oT8X2BLaJAGJHZ+xBIiIdlEExJt9gef79cNt13RMt2jvcMWNM59DzScNCh/SqNr+MxTkZyNuZdwvPmt1TddtM1dkxfrMAcSwa1fH'
    b'w9FTKNqNOPvyOOsl1fr7ksDgR4TL3o0dWCeX1B/9eSDtLC7egjDdIm3AhfVXvLfCnB//VHHLa7BKnxAq4tJJWWFqhxV2qfY2wuev'
    b'lamteMudZPcxTCKuNlzeo3OEhjg5h7Ac9u2QI1pVJZ1LePlujrMYTAYPiHKm5xmpPOocSjcJPEKHPfMb2LyLN3y0MHiOWiP6UMgM'
    b'VRKZAjlgZGWN5JB/UiSWT/NqBS2pUbDQWErl8fYMZrPHNM0KoL1QFHHc/EpTf7R0N8Eie2LlxswlxvDAQiOvb6uNhOPb9HySXv2d'
    b'bV1Ic90gx7fBDrmsr9tB7UWV36UllXx4j/6KK3vFTmuJbRYuKoIpuHDJs7w+gKkky9n5oLWf4xUVgGTSKOOG8Okc3wuaga3Tr4G7'
    b'8wHAFaqKidneu9dtZvGPR2QBPaLIcjEstb9iAuRg6Q/HRWKH1uEL3Un6GteKLdCwKUzCxvUJ5g6z3YngMP6CG59i8MfX1y3b/d5v'
    b'Zf68F9aj1xHN0YraAop7tnReK/xfBJ1h2wHmda73fwsAMbLtNfKy4WqbP4OgkeCEOL8EUVvkgtMa6jlwY0MDZDOGTFf4KC1P8lXY'
    b'7xoZHBEKTqmbosYERPtFotQAczgONccGDI6Mz4qr/ck6nhjo7cuGRkYEcfWxdumqnhGj5pZ6Y6gNtIFTbAxhYwcQtxGBr1R9ap+G'
    b'jEilSVo/v3NxDuFsZW+a+RHbO75b2s1chPo/SYavrg3Qc2iJ86ep3k8eMdkbJ/1OpXCDDWIAwgoj1qt9wS83czG7RJoTsmUhvUtp'
    b'xs7uj6LmvZqpN2GrA4P1Q1ZZeaHB51WTLODYZZz5bje//yenI1jcSs5MdLh0jn23c5XdYb6kLoYZs88zuujO0k2wPuNpn+oJKrdR'
    b'5aknOU3tnTHGml4wttnn8QTryZo7jti6deu3t23b9ozpj9588z90NUwlvLn1P3yZcu++++6PRD8x/UD0z52lb1BH6b4ednIl8Awq'
    b'8y9Uxw9Fb/j4L3/84x//jrNMLKThv12aupzh30CbFhGD8qI9K+GrPeqMK8WaTFCZYnf+1HnPyQxgWY3xjRxGhfLpypCAWFlShXbO'
    b'EA6G8rBd2BVPe2508sThzTffvE1MAzP/3TvvvPP5O+9sIcbAR2KsSr4gMK7y/5Ky7Da9adOmIH5v2xaBTX5ata4yEDoqu5k6qJv4'
    b'B/r/C+7XWTpCef9AdFIU95KI/6Jfif6ls04cPLSG4btus8/Qm6E0bb1kr9tUVUNHEPUz/B8G2AWcoUAyhNzQw1deY45U04vAI+w6'
    b'dajs1nYvQXkI5BkqmGc96gmXNWIQ435TjHKgxICJiX5dhamldTyhvH9HmWnh8g5l/050E0EDISz0X4xdXSPRtR9WmZPck+tM91VJ'
    b'QCjfH7y7bevfcu3p+4g6/oF6+O+6+D+RQkLtdYuZ/T0ndYWH8TvMW/uraAHKh6NVxG5BSIhHCDJT/7qLqhCDY42NKDW+ocpRclX2'
    b'GcpZOGiYMfMFqG42/o2XZLWLsRk7AfGbxS0TM9SAOUR/k5gb5oEsKLpqEN/ftesO5fuFBUCidzxUgcH3JKEBUyr9T120LVwngV2u'
    b'tbmvrgLCGtHBJBz0G0HA0OKfi/6d6Br1Wkj8Ck3FRScGaqf7aL90iE6qDPHG4+KRSlvj6TqbrM1jd6gUZHrYiO323KujzlTeiEMC'
    b'hfUZOEPNXDwybXPAZ+KCJe915osZfug3QuOix3Nzpj7VCTHGD2ASmM6M9z9EN0WVBYSFQAxLzGx/VWZeDxHOUJ/P/6yTFsE55dmV'
    b'7sn3EdqIKP3vKiB0X9gc/gHh4DLv+FRA/39I+rTgeqeS4Bo3qJ3uph2LNyrNwik/9ohevSaxPcTEgY5QJfeDoQMJp5spT6kcruLp'
    b'ZSGgh2rUHJRGiDusvcloeVTXaBhOKA3hsUk0ERqEmATt4X+492c8vkJ0ssRUXQWE8vwrEXlTmc0+VUBpuxAOPdT5w9IQ4K9Efyz6'
    b'Vem+ugoI5fkR5WF+/f4HhkE+FUDDUboEW3Gdn/rUxEDtd6XbMr4/XfeWUZ4NonMq18OQvWHmArfqOdceEtAi9pRvTtRzz479QeVw'
    b'mLpsrYGYEa91iguh82gT7B3QdcuxUYcYA6FwUEz7Tf/3mL+akVLnlykfeRPz/nufKqC0EBCJWVWm6ywE9Yh2v7n9P/4vkH7/TVUB'
    b'4eHFz6avWTxHPF+CNZvTJQFxehKGGWJufBxYkbnEmu9JD5OZhWsrJJz3tDXkSu3a2nh5qI/tYVZDNnaEpBUzGiwlTVpET0EpXP4w'
    b'Qsbl94k6SlqGMspzDpdVvZDhrlKbJSRmE/N9UYzSk4BQnmYN4hc+FTBzn56uMwTE/2zuzVuhLABU5n8V9SAgYpjySxjf+c/85Cc/'
    b'+Sc+HXCeX5Se9W+6PeuoQ+0SY+F5u0bHUgS1UXx50hQmIRWlBbe0u611Z0uerptIUYfy7TXfRAfNCmifHh3oxgq/CI+DVvtUV1DW'
    b'vumoYGgfbV2qkbCM5biOX/ZhXW94a9znAGbmngREWVXXMdGPtm/f/nuQfm9O6UlAqM4/cvFKUJmeBAT+DcrzUUlAnPzh5t2/7dMB'
    b'C4ij088a9/VrnsWnxw7WAI5aC27YKc5CIkWQgojZupIOUoTBn6HFp7bprXKxjnBHyVToLQuJI5WG+LMN3Ri2g4sWDhAReitZX2Fw'
    b'5d+kl9VxUZbyYIg5avWLl7J+EkPT9SMggPLtmp4tCEZL9BFEPSl9tgSEBdNH5E0Cgmfz6UArASH6A58eNzDc3uL2eUEMOyPik5j/'
    b'K2rnW3X+OoLCwoC9YT6lHJ2szu/qYcXmccqY7z5W2dHdJsF7YHCjn/pBt/rUwFCdGCaTfQL1q9l9FK1jIhZzDSAgYOCDohjPQwgM'
    b'b+hyTXR02tEp6vy7XntqleltiDFtX/hV6Tlm2BcaBYTybNv6t3rWBjvFmADhsNqMepOe3ekBpf+LsuqP1qB8dIrYC4jFis2Nlcsr'
    b'q2oA5PX10orNvjbtmTXoJovdg33j1/Uieo7CWwYSV/Wwy1CSthglC2ahfv1nRoOYEhBqWt8hwkcB/QoIAMMqL96UDCl+KmJDl/CH'
    b'0PEHJeb+Za8uzirTjw3iNILKz/ErtAqfDqge7C1hgyCffvd8XyMCBMR7GmLQRvFDWJNsDGgS+h8OTM2CQ/nv9LDkLn47uSskHFjY'
    b'GBq7ee2jVhrLyEE3Sk8f69A9JjrW75hIL4Hdt054zEYMy9WpQfoFEZ7rJloFwoOPk4xA+hCPRSVjiEEERDPKDAwjJs3ix9u2/aWT'
    b'K0PlexIQQHkOlp7jWrPWUq7TAuIoDlo+PRaYDmUQxkJU/k0wrHt0OjaGxUeSTaLf8HFNQBglm9+n5rPhBKOtG35R+93bh0eXqJLB'
    b'JcESlXBZ1/1i2Uik8IXQbwLKXPQ51tCzp8YyCQWCzZxwOq7ZY+knUaeASFD5mAZ1fVDPlm6V6UdAvOG8uvZMRyhrO3HOAuJHPjUW'
    b'oNdXO2PWbT8aNGm0RdEV2yJi4ZSOZ+nUolAJSnte57r6RpSBFqIy2C1SJ3wmXXssoBcSC6tK6g+h6WasYGsH5SVUd5ry3M4ww6fS'
    b'y7/ul3+SIYZPBfSiCNR53mXH0tOyXwHhWYM/ppfmN+N9yinNLs1FL32Ga7hYZahcPwKCRVpxbZc5k57FRszQavycuGGPjYESzVht'
    b'bIfbImELijZOh6b/p9Fq3dNv8akCSlsGf9CpVWVw8lGviHJ0wBjrx88PSDdPfAdeTBgsdTxQNWiF8uJqygY6DTtbq068Nq95GIGW'
    b'0jLGns5tR4tQ+bEMMNOvgFCePzKT4Q59RnRa9Gt6Z+qycMBBqpI7fDNUtmcBAZRvc5pd8fPgLYp95Jf8L2kPDW7YIw4Cvmy0psw+'
    b'mjMiPSmdPTX3uf3T469Pw221TXbbTlrGlqr2B9q060vToZUXgI0UdON3iWIKRsfwjdBLXOnTPUN1IDROWTgcYBjiUzOg6xz0i6/s'
    b'izFKsID4JbMPdr++VlFALEtlmikYetvWv1Vd/8rZe4Z7/F9Tn2dGTlYRELo2hshdopb3ZqER3pouMvJIM3ZoCDrudfIMxBBkOu+n'
    b'zrsPrVfH4x4KE0Cmktej2vWTyhsekzpCF8VflVwJRhJ+oFinkYYaUv37srTqpb7iF0w8zLazFL4mqtcNXasIttGvoXQuYOs/AVXo'
    b'ZaF3qlj2JSBYLs7sxVHRL01oEkx9/qCKkOkET1um2RHoBz5VCcrPWo6DFlTXfDyIXWKMDJMYCFeVmDQtUuyorapdYmu47I7rqjvO'
    b's1UZXPkYWpxKHS6kazZo2GMJPcgG2wPSUIPl2v2Ep9tr7WGdk2ZAH4GZjbOWzDudnHzVcf+eiNWfVYCQSeSkkQEaBcKGo5PGBu79'
    b'k5/PG3Rc+v+xO68dXdYOMaORNAfipzzuU11RCgSThhb7Wrlqjx30IHfpRWCE4aGSG3bPW/urzGFL35ZMjmaic2kIghEnekunn7Ff'
    b'/P7InJHRJ9SGsCvsF213Emllw/luCYu2w1+dZ6jMrFvlmT1rH+FOLeIalVaFjg30gFh0YzGXBUTPDlSqY6slL0ze4DGpND7QRQuB'
    b'DxEKTsf9+ywS19ftacPhjIyWiFAFM8IUMPN2lTaqtnqwnQG9V6hOFn4hEGi/o7sYa1DowZIb6idWlejlu65WS1AZhglXRZTdg1SV'
    b'kFnOx6BeS2+iTMVUk44sBT9VEg6XkuDIyBgG1BaZZUtBjo5Kax7IgKg6FtG+zS/JIaoYOk8U7EB1wEONT3zcU3XqE3i8F/sVUh6h'
    b'YK3hul7kRqUlRxXUwOMebqQFZIfLUl/5sVe8OE7Gy4zZBbYytZMn1e5wTKo006C8TF+mLfpPP/roo32vK9G13zCfJOFwui7NZCRh'
    b'pjzrh+3LHqEPwLJYAnGwlFZM/9D6smbAC+RcGo6IdqJF6FhMeep3aBci0l90ckZGAbULOhnaV1phyaKqSs5+yreU/G6DRIaqbIxM'
    b'UDkCNZdnAK+p7T/q05MLS+Pyg98gzacrwz1/sy0CA9ABS++j3r2LYQdjtzDq6Hi3PthB58FPY3znkTOGBrWNLe7INot2eJbiaJqB'
    b'02/8fGDiloGRlE4ndCxpEp0Ml81Q/gidIKJs2B1EPS1XGGvoYdchHMSoaa0GL2Mgq6zK88EO80Es7REWSHKucbycx5IdDaKyDSRj'
    b'/kDtgkVX9PwnnEQa6y1oS8nG9bqoY6RqnacNEl91TY9exMnBME1pYneYiFAGlWB7RIqGnYyW7FHY1/gK6azyETlYxzP6sLEoRr/X'
    b'peFFumbKI5ohkNAmJLgmKjpVRu+grbiTQa2PTW/1f6X+YwsI5zv9xyDJ1GNH7aBs9+oGt9Hd5ofka3GiX74Ya+gFMMZLnmHJaMm2'
    b'ez05UalM7HloVa4kHOJlY6dgShW7xQ4bLc+KZggH5cEBhkA0DHlGJiJwxtxAbWCFO5MP1aZe0pE4JMyiFSuE9Zsdr2bEeOgXqodQ'
    b'ilwzrdLsaZHjxIHe2i+Bl5E2592gU5XVKWsPh0QX9IKLLc71gnGQIoYEAgHBQ90XmjUEBJLS14lwzU5BaXb4dMaEQx3Tl9Ec/beA'
    b'2gAdD/aH1C7RFvB+3KXjKrW1J/T7ZZ8rnKb6heoKDUWUjPdcq+M2ffMCehEN1lq/nJ4MMsrPuK1hfQYv3MweW/vpiABpsAIrDUPS'
    b'fvtQEPILgdKTC2zG+MKdCLu1tdQqAYJA55Kh+yptCk3U7ZT2AlOzAdR20Tq1nZ5jQuoaGO6pizqTgJg/RslusPSMF+OXA5O+7NO9'
    b'Y3pTngNoBBYOV5qFg+pn34ILHnZgSEoLcI40jxvpYdBU/Ddj3KH24TZ3yUNT2kdbz16dR5NgP1h8Ih4TrdBvAs8iXEhPxnY6mZ5i'
    b'M6gstgzKUR4hxHHGpkfzHnopG8yg6SVdRbL6dE9wz3DJGgQBQYsAt/qNdxqxKkIg6RqM+1An9zh/w1oP/cfVFaMmTl7jE7UnoyXc'
    b'NpiRSMPJw0rruMW+8uB38zFlnRRQGhoozH0Y4aH21JOBm/wqy9KAaPfuzOisRmfTm1GBjYpFnD0Rx8udJHs7qNxTFjZ4WBYqn/4z'
    b'v3zE18D2EdKeBqLfjDFnhO5S2m73MsyBZy1ijMG31Xc8ba0Rg+OqKrMMyveabVh7pqa+u9DJpL9OutpoP5vy4jRIe6PetNIZ9+zc'
    b'CbUDDKiXFEMDXpqPF/UBegpAqzJJSyi0Af3HEh07G7nnQD0MSa3jTtshGpaSuwzpV0Tz15o8xnDHc3/q/fV7vb8/cUUa/GD0/+5W'
    b'/grKj3fuWYSB2sRB/SZeatqan5m4nphaZeioTqd2jnBQvUyrDhSvY15ALwmDI5I0Xl6/QiLBH3eLiHog3Gcvu0cgTP6LIgQAPUrx'
    b'gXR9Ylt+6HxjGZlqvkNMR/CgAzqikZ6jA3IcySN0FErf5awYClnnw1Cypeu98sauWHQklOUIU4s6bvbUDLfH4xZSqX23NZJmtIBd'
    b'pAtvMr/EC3wkZ6kMBIvKElAUpxci8CzQMXwe/JE+9nV+M7U5beR8j3lwXZMeo/OYsKKXXMbsQd8NI+RNDyfoAPBjCI3BY/8IP6Dj'
    b'2ocffvBdfltotN3sSXnvVttZLsJutUztpifNwe36qNtzsjlgg+hoA8loAffgyZGq0CT6ERKUaS6nujA+JnsEzlGFrUN509ACraLj'
    b'0ML3idGL4UzX+IwZwwffWt/jBt9Wv/FbWNosxJW2RhSzZm5bTDOuFw1lqwTVG2szmtpzX51ehgHz6QWmaFTJcImQqMVPQXWtsu3h'
    b'iNTP8OA0w5+3dtF1LprexBsPH6pi8MqoHwwdygJA32KnvSD3tvsmHmocSBqG2tTQ9rRU/WFzSO3Yxxl+ORl9IAkJS9wkeXFMad6b'
    b'syfQqKjXNoZpY6YamdJ2ecFX16GFzqOFpHgTM+8nDz2GDn2nl/XuCT4U799GyeN8V52bEYq+DLUlpjwZfjC1PiOUoc4/IiYuvHP7'
    b'geolDmUhHNx+z+vesuZQF5KQaDLstNyLoCoI22XhwPqLWLJLmn6T1rAJSjugPbgHOtDcU+neMJBhBB2/TU3GCISU9zT0PiexX0UI'
    b'fn2frn40yrvSzHtZv6cNjhLsKrtcaQw7Pux3uzzVx1DnfBIOPrLrd7Y51A2EhF5uYeARccTPoa+9NmyoYjflN/hvA1KK/bcmMnWA'
    b'8iQnmVuqo1E9VQNTesSl0LmNJNETKe3+KvtIZMyE3h1xPJ6mHTgpoHS+A9/t49Tb6/d+C+62EdATrHGkxX77VQe7buOslPa8ONSP'
    b'gNC94qlLmEPqSJ0a2+9lzWFY0AtmCvSwJXHyWUdYrO9Hnac+1fVlj0eL5eKirp5sakhvpaFI87V17gnfG16cS1w/ajACJftT9AG9'
    b't+S/cErM1uzRuMnfLra303GVBQSrebt+S+WJAC3+ZlddFu1hrahr+Wbo+yftg3qS5sD3z1OZwwYMrRdN2PBicRckRt3FOWfrCWp4'
    b'zE0fSUMY1992cx7OifDERDg12B7cIx2gwSJESKPnE6VVgQ1DDv0niE3LqETzFXofTCeygGmnjrE5DO9Q/2/5G+EXUwwfEBhKYxNn'
    b'BPJitQO0TWwL5J1hW2gF1YcfRNIajup6Pff0/vbMhKRvnaYyccrLTlCzgFgGro/IEu0tSTjwIazCMeZvy9idgHCBoVX+hnsj4gC8'
    b'3GojFPI5TzvbA0KGxhr3ouNuGrbvtaHB6j9+/qdVrieHm0mD3gHa4VP4JOh4lnfl2aHj1tBu4zff2UxHnI9iZyn93+MZqRge6rjF'
    b'mgDbHrQMuEK62lLhPq+8O3T9t3XsWWug/egb7mrRJomLOpa7zI899OKZy2YNBR8iqXJ9BQlNoKwoBRy92azO2lZxiUagfM1TY2zL'
    b'FlNnCBESnJ89FFPDLgfPRbWl57uexrmqEwcfhMZ8UEdD4LvnjQCx1hDiO4p2iNDQwm5DL2/mQ30PPwcdI36I3hsGQTQ6vBIXwfw6'
    b'fmghcaBZSFjraF6E11dYN9eVfBzKq5K3dNppK2MWoI/ApjmXLa3LMxx9bxRMg1Edm6Y1ikYNgUbqRqzx7UztwQ0jbA9OW+m0Kz5u'
    b'isyCfq9xrxdenDQm/T6Dmktd+r14+h7EJH3YWEYVZl6EIBS9tY7v+V1gOH62maGBzqFlIAAIB7BRx3Mus9vn2NSZ/6Gl6RixRpzn'
    b'ON+OuvV7rSjtX0Fs0r57eNXJUOiChUPy1UHodzV0Z8wS9JFwp44dtEofid5kR6l3qAWqcwsNTg0tZj8SEBZKO+gei14t0vSb8Sda'
    b'Dr0hDWcP5xAGyn/CQiPsGPr9gP+zkGiRhN0jbvBs8jrjORzZe2SB+l5iyA36Tst5J3oWbAR4qRYamhmNZz0ShdtA51/3jMMW13PK'
    b'/w+pjrf8/o7p2in6dKy1IQ/fDUZGMFhoEAimP01teqaKSGQsA6eupMH2HBMiYxagj7IEBtWRj4RwSGNAeo6+Fnq1gq6xq5WA0DVe'
    b'8fUwXobtQWlMmX2KINBv1n8gII5yTmkECiE/PVjqRde4V9vNfwSGflOGXrOhl/PQhTgEB2EUJ88qEAC6trStmd6Kft6TMCzvy0xM'
    b'jI7QDPT7AOm8N/9P2gFa4LSfwDQTLuUa8V/gWZVWLK6zNrLPnQPpvK+PRYXxGCGk/yzYYyaBoctRXXdFud5eoPIYqffxbBZIqa2d'
    b'LO49Y/SgD0Tgl03+aFAh1dUgaglEq7rWuVfHVfYZDwvYlzFt7V6olvq9wYxB3ACWsjN2Pu1zW2yEm56rn2YGdj5H+EQ0Lf3HCw+n'
    b'rYvNc/FKW+O6afBtVWSYQ/U9L3pJ91uLa6/qYkYBXwGEG0x3GGHm00mwXbKww+uV2QiGSiyTTsJwte+/2EoOA6Wffyv3rHOsccEY'
    b'2bC1vtK2l+08fAMbN4NhzayhqZWhNNoH76rvEPJ8c9WRtNVPSm2NKO3zL/r0OEIfKzbztXAoppz4iM2M1itUx2I13hMeSlAnTjqf'
    b'JmNYMkrpd7lHTLEIUD9JowdiGEFvFyqu6iSACOexn6Sw/RgxSbtUvm/3mufNCC3VWYYfqodx+jUas4Uaw6995boQXM4Hw7PiMRHM'
    b'2TCFC8QgK5T+qYUhPTV0C8aJDNOCbp+FA4a7ltqNrvkdfxcMhTHNqyOClncaw8T0jpWXFZYFU9NLK53r8u4L4ajfr4mum3mvk8+n'
    b'BgbahurcICqM4n7/CPA1rbSojBGGGiyeizEtlgSEBQYMOtAYkUavOvCVSEuGU7TjcmPFQMY5xtRhhddvmOEC7sEud0DJtuTH8mHS'
    b'ij1E9Tt5CX5UZmr9T8ZNjaFbN0ydW49Q8HVwGMIWcgOm070ebBJkEZuT/Incuzdsi2jBlEKkbdE7ftTvGcaOZ9cR4YeRFkafIWAS'
    b'yC9CSN5EWJCGsCKt9J3Wc470KFSCzqXZomKqEyid9/4Rz6BjLYZCXQMbF++wVVtq+4wZIw43uE0ijGF80GTA5LizBm3iXjXgJ1V3'
    b'w1Qo0LkIta/GVQxtlMZUHlrDeREMVPhE6Hey4hdMyf3pPwKi0CD0m/1ECN9P3paNE6bSuYgUrmOxIlXp2D2u0LjTFvL6D6MyTMFW'
    b'slL0ktekoIU1GPAsDKiT6Eotw+/pXNICEIZthz5A53ebkYt7ZKgQ70FC1EktoXt5hm+q+2XdRcO9+D65/47X7waVv0t1hW+MBQLP'
    b'lYTE7kHbT8aIQB+TXqXYNBjy7zPBKDVPIare5N/QMDRQY8bbM/lDFLYDHfGmRBDcVIMs7AScF8FoMHWo6vq91ur7DCetBF1nY8qj'
    b'vw3jbc5ZdQ9DqOpFdaYn//tusyLKg00E4YpdoaX1X+nP+fmOJy2lHXQvKy0g0kIr0p5NWk+n8ggF5Y1FWUnY1Ql9B4ysrbSGS9y3'
    b's2VMCtwbM+8evYAoaRP839NKC+gXakAY8ai7MMAB/d/A+Nhj5Fg3APSbXpc0tnErdhYz82IEDFuFKAQJDVbXaOkKDFMpzylfY4ab'
    b'MT2vy58gAKvrREAQWaujVT/djzWdk6rjJYYdPh3g2c1QXTUIvXNsCTxbYUvgKEJ4IsQLG4L+ozmhFRRrWfQs2EOID9L3qt5m+DrM'
    b'eCStIdmwICJg19ZOMkYQ+sg0MvwKZvQMIua1B1JLAT0xmoDqbV55uMY9ZsPmPPq/wb16w34I+k/wXYKZJgHxmsvT+7e0xFsQYjjD'
    b'SDejMZspMfDFMEHHJCAwvonf7/8KdSAMXKQBHn6EO7rfH8OlzelZ9dyo91z/SjdmUh5mFSJqmMoVU9FK22INCDvHM3oH2HeSY9Ne'
    b'Z0vCcODvBfzNWGSFcCrahp6BIzaVYgYmY8KhD43xD23ipoVD0iqiZ3WP1PdUWDuo3pfpfc30abovCQGYpDl+Aa7bOPMw54+WgVGM'
    b'8Hhtg5ioYTPFCLPDuDN2L1dZfDM4j8dmEhCx9kFHysAgCMu22w/qHPfCLMdVBJaFW+yW7jojnLue6yUXaQtsDmkq2ElRv+8neu+S'
    b'MEKbqn3HKd0ntplDvgZUtjXs1zFv6DwfoYbBKstgTjeGGHYoDYPdQRqOs9YC1Q0zMhVXzKLoGmkNAWr2DIZWGgvQcADa3zw0aQXV'
    b'l9y9T7UawyOEOK98jN/vRFNQXgQPZbgO06poLDP8CJqB1qB8bIN/zcOO9aTruN29/f7I2AHK86Kfqzx7UwwzRKd0z2/5PdXag6s+'
    b'bCp0FGhb3EOso/BvYje8nKcv5znMIDTyS0mbUMNIDlaoyjSgocVwUN30xjBmg70iQem7zfAwC8zb0TXYjETe0BCcXEDnk2EwmNfP'
    b'z8rVv/fwA+2KqcrKqrvyrreACDdpMTTTgtzDp60MiErXOL8QBgydcCDjXRfPpvvBjvNUq2cYFKqXZ8SnIb55er8WDNel1bydZygy'
    b'GqCGsVSNkrFuMaVFw/HvK6jC+j8MVZNhBIaxGdoDUHpMBdLL0pM6mfT7GS7oZ8NQSOkwNxpAMfNRhtL3uHdPvX34IyAgdOwrLoXK'
    b'hZFVdZxIMyH6v9NDj/CE1DkWn5EPA2Cxqxlajs7hIn9W+QaK/9gNusa93AvXRxhYMCSHJ7RH9tDIEZ8y2kONhEaMv0Ixy0FDciO6'
    b'jKDQcdaiQtGg3ZBRuWOFqO6FtQXYCTB2Niw5VxqGv9MWKA1ORC5Hb80QKoZP+h0CQvQxBsrI2BkNAokQeiqbFrAV0bWUhsfpQe6D'
    b'czwDhNDw87wWFQg2rC6ue7o5AUGZBIOo0BjSb90ndqeXhnX9jAkD6q8az4s0HBqQhUODRiHaqfND7210nbt0HXaVLvwj9D8Wenmo'
    b'MMMrFCcjq/xMAbKakghN+vngCRsEDytb8u7sSUBQj/JuUV04VRG7Ym96RzrXsN5F5xBWxOzA0Mq0J0u50dIYOhTTucOCBSJDiXC7'
    b'T4LBRwjbCzNDtQ9jMuYBaDhq0C/DWCVBEZZ1/6Y33q/zz85mI0OAiRmJbbCylXOT7gmmP1rqrek5U6QsNJFCA9LvJCBuVhQQy6kX'
    b'Qgh5GIFGsrEd05PO+1G+WZgm/O5C3QtBfxBECPIGjcHEO1hdUWPKyOgM9T6Eo1uuRpfiN6QGl3woGI7gdbdqVIxbVtu3i2B+BBkG'
    b'zgOihuGR/iMgmEH5tArDUF6EHeGQaB+CQcc5X4+ge+A58HHhvq6XNQZR+mZoDPi65PiQGfVDDQuVmUaIyhwzHS0aIb31djEORrk5'
    b'd6zRPcA4zBS0ZAq0Ed0rS6uXtdMARhW+d2ZtGEaELweaXfompe+Dj8YqUS1OVRkZHaGGhnMTY3t65GseboT/BA3SWgUzCWgV9Fjq'
    b'dfN8el3Q+2UjJewf+IjgRNbw/v098BY9prSXlb+vwDAZGQNDQw88E1G5UdMbejB+W1jQiIn+tFJp2Ze/D+j9ETGMbfaIVRFBgy0I'
    b'wm+F3/7PDlm7RNLgslDOGBG4AdOrMfxInnnRgFNjtuDAFkDPt1ppxJzMFvQWwD9C7+c+CWAWZKGpsRN2CIIkgEtCAh+Ok6J1yjOv'
    b'tw/IGHEwjlcjZRqSOBQYxZIhMxp2atRu2HgPMgxBA3nOBs7a14CMC/QOYns9CQV8FhC0MQvhd1W8P94nR6Whte2gjI55IVXGeIGx'
    b'rxousShw10ZYhGHTDb48Hw8xE4LzE05aRFJ6lt6w1XqKSQDqv94FtgSMuWtFoSWIIqQb78jvJwzAJaGAEZjweBiLW3qfZmSMHWjM'
    b'oiQsmIdPsQ0LRuAII0A+DzMQKo5ZkZXqWVnjsGTsxtbTcSrZ4wN7zbKHp3evYpjFFOwNhEESAImUngjBieDYq3eADaLjWpSMjLGH'
    b'GjlTj7h0Mz1XqNK4JXNswyhlZjkuZsER6HUWQ+k3jkHfEJNJY5kb4cF1safoHnBrfkz3w9QpXpTsB4KQC29NUcMzlZ+V509DL5Vn'
    b'lW0MvURZU8iYn1Djx7eChVcEK4GZmLO/IgYJg1zqWZUWjln8Jq2kgiM0sGWgbeDOTM/MTlObRetUL0a+53R8QmVYrcliLlYzotHc'
    b'jXMUxG8Ry9Ejzf8h8i0x4+u2wr5CfWx2u0b/N4oQVgyNiNfAfcSmOL6/BhsCz9XiGbh/hmB7dB5N6dFsvM3IaAExySIxzQNiFNRp'
    b'elB6XwK5FFN5ZYZrJs7BfPTGEPkoK8IvA49KtBVmUqgTpoQY8hD/gF4bIZPSIXp+8sP0MDL1FEzONRKzK33G/ZAGpftCQOg/QoQN'
    b'jTAwhkDQueyrkJHRK5gVYXZDTPSYCC0DoUFvDSMTCg2GLXwuOgmPZiJfFWpVtkwpH9eHnMZwAmHEfSLk0I5e0zM8oTz3TKrxNSNj'
    b'JMAwQMKA1YpPITjUE78BE+pIbAWGKfTSqceHWWOIIgohkgRJOnailN+MjwaAAZV6qR8hxdDiiK69S/dC7Ae0gmdErPwc2jLujIyM'
    b'XiFmpHdGZUfzEGM/IoZ9UsTWe9gN1opw/8ZAuoUZhU6kPPhzEHFrrepCEL2k3wilCMrLdfR/UfZazMjIyMjIyMjIAFNT/z9vCxZX'
    b'3nPkkwAAAABJRU5ErkJgglBLAwQUAAAACAAAACFcOPOf2ZQJAADwHAAACAAAAGZsb3cuY3NzlVlZb6S4Fn7vX2FNFCmRirpgs6OR'
    b'RpqfcTUPBuwqbigoAZVlovz3e46NwSyV7n5J0d7O/p2lHy5tKWpH1u0b+Syr/lrzjzSv2+Ile6vK4Zx6rvuYFW3ddumDKKUvi0y2'
    b'zeBIfqnqj7RqzqKrhq8fD9ZDR1k7V96Imnxe274aqrZJO1HzoXoVWdW3+AVL+ktk7avo8F56rspSNNmFd6eqSd0sb7tSdKl3fSdw'
    b'tCrJAw2Z70fjhtPxsrr1qRdc37OcFy+nrr01ZYrLvHZO+Cua4UnUdXXtBeED8aNH4vuPhwfP9XzKiXsYOt70V97BQcKSx+fDN7dj'
    b'vM3gtht5CfXWt324XVeN4N182/PcUpzgRu4WHtDDy6Gbez4J1Hfkll5EUMnP2ZWXZdWc0qLml+uTF13fD/RIX98OzL++P5NxOVDL'
    b'UQDrPsV1Jf7CQl8/0AIFvx7wt2qut0F9tbfBfPZVKXr1dREDVx9F2wlHWXH2BFmL94zX1alxqkFc+rQAoUS3NTcQI5//u/VDJT/g'
    b'JTjUDClophBOLoY3AWY98St4E/Bq7EtcYonqHWMQicInaGLtNfsEz5R8Ts4yakBSGUipfbSv/hVGm6EiEaDaKEMa6sSbqE7nIQ2p'
    b'm9ViAMkc5BmN4BxdPxCXDA3qnPUx78i0alFn5HOkyIs8LwqLogdmWd0L9PYr7yoOv83tAlFTpAPPbzW4C/y732HAAwZmgmmaCwk2'
    b'QsJav3/8Ybv9QxQWQrIxbtEpRvIqPNp3pz/zEqIM9R5DSD0EYV6UxTqYMN61Up1OXYezmgnlMz+z8toeucf9Mt7aAxzhcIzR5N7G'
    b'HEGwMYetDM0H7DRpzfvBKc5VXU7mSJIiL0ODXsnj5k7KJby80OIS+Ebph/aagteML1F/Vqi3xJvi1iEA/I30sxYZHj7SY6gJAxJc'
    b'z+RzvKmFp0wFsQptz7/j8Hi5AaW23YsFozwHJLwBaFZNLwZQs4XShjv8njD1teqrvBZAocLIdcQrsNqnTdssaUDk51Ut5tCfTyh9'
    b'nVSGkFUN36CnW/eE4KMPKITpLYjp9zhGfSKmD0N7gQ9D59RVZYZ/HH4bWqdr38AJZbc2oKZBPmshQeyvBS3tp6510OJlLwchFGlT'
    b'ICwcI7SE56EhLmB4Tdkdca8XtRxhLxvE++Co5RT5WAU53aKUYWHMZK7tNlbumOCbA3zLVUSiD4KL9XBgNKIKFpN6p7QB5wiEEhl/'
    b'50hEmUYm/RUWaCPvc52e0YkOdzZlW9x6Z/QuEHCWa50CE50BPUo5i8rSfPn+cwZv4Wk7w/ssiuPQ7DitlOjn1GCQsi6YVMu8QaiP'
    b'S95C+tIWHINNJ8wQkZ/FaONlLG62MecpxSxdFL4A5uwsaKxWuDyYrGbLErLAi5OVOSHv/2KxQuNHQilUCZRT16egOM9jlJKQQrFg'
    b'GVFBAUFYjxDWuR9DDvTYYQL6xA8DyV2xUFL/ejKKCr0JPPBzgYb6zujHto5H4aNY+CI3Mo6LjIZB5P2umF7AGJOqNstppMS0qf+3'
    b'5ANXfogLRXsRf8rmH4unw/dnr//s8S9l4SZyxX+Y+KXPf5d/sE1EC+A/8mLqW/xXrVPzXMxEhSsi6W+TIkU0SlRSDH4hKUKJwKBE'
    b'eTuDV6pFAX77BgnHxArIc4PKdCySHIWdiLLGc7lI4pIvCvpbBZmgadVrh7/bBmv0/jAtbXn25kSuUtk9bu6xssy9RkGhjPaquHgu'
    b'FJNJQd9WVQsVsj0VBtsyz9Ms35oKOFZgG7guwZrlPx7pAbYhK3SVNNwmUR4XQWaLpkrAJSnX6AFLOMdpu9xIxbAY8piq9b3EVVpU'
    b'gQmSPamTE2hZK9sM+y+YvATwopniAZEGk676xWQD1eNFpx3su54cbEHwz/NPke5u9YDS7Bam9yoWB8LlFwLr8BD6EeRCGix6rNBX'
    b'0LfC0xEluhzNdacgul9BrUulESWvkF3FXvGgCUTJ9D5+bjH+Jy1Uti6jx2U87pRVJwpFFTzsdtG9Exag2+b51zCKQefKsHOFBML8'
    b'WPehhRfQkjBq+lBOQrVe0tCnJFZtckiFb/pTK+U4WGi4qtR44EHEpEyKg15TGYfSMpYFZwcnVotUZaYkCV0pWXgYFwN1VJaFDFlp'
    b'q/23PMpdKX+qi7Y+u82a9IhMYM4GWEF2oJmLpTzoXQfCmDjHSG0rbmMQVYbjtj9eTZQaQIcyzJm5Gpp3mZLSLWJRJtFSym0nck9I'
    b'tnYxI+Vsf6e68JPYeAGAfB4LGQQEJVhE01FhqPWCglo21Y/9y503TZDaj/kx+o7rJiRm49fz3A3FM1yYGcOdADBFFXSNMrzXN7Ld'
    b'vjHEFLkuyZGs7LgKp28GGzmHQh/uqlCzJypQOZlM9H37bhPeSTPhN5l64i/X6caWWCUHdvTUwEdNRzRn6q0V1UWyi1zdr1htPyZr'
    b'8hDluSelv9YNNsdb8uPgJMSUu6lJmDv1+RGPBRfrJ4eubU47jyZYdKv2d1PmzE/yJAdsWMBxf+H1XEblrGBlsvGRRLkIegi2qNsJ'
    b'zl8v4gNYvIie4MtDJ/gFeOxa+Iscvwin5P15bD3cLzK0exsOoOIXvHYREBxP105I0fVOJ8pbIUpwchXGTevoHdEU4vlTxYAeF5BP'
    b'3kB0qVMzG8Ex7onuoEjVyKpBI08HHQgccF5dBKjvZ3tzyhrjAfPv55nNub+NXNQ94U1Jni78fVxN0N00n8vJBcWK9GvbZFFr0ETN'
    b'kW0PPkbV17IctmZm3ripykR7I57e3O654x4WasvBxd05kWEbqgZrhmCqhuQYPFrKmtQSuUotPwi5N+cem3BPwT6mDU9NiZazNRRy'
    b'5w01PB2rx3E+Mmlbjxp3ZB6nccudjbN/My9bDnoIuTMm2zu2dA3mRtO4wUzNzEkzXQI1rmdL3w2fdDOgU5+vq4UgnB2t4HXxhEUJ'
    b'caA28dUgStPbG0XpkVE2TonMBEo1H3ompW2sFszIFBPgnQmVqhVNXTat6gU9ulKrkFWuWKFNEy3D4sQXEldEp5mYoR7PCtxM7++N'
    b'mBaZ7bviEtNOin/G/Lc6g5GK/otxvVO2Gkdnuryxh2QIYUNxtudNrj0yM/93YAm2372THZhhFsywlXrIXrcLtFdRs70yAtGa9AxQ'
    b'eqRD7SnrbkUyDpD2Eo6/tDvZ9MJLRg3cWad1G7oXh3Yv6VEMEPQpFR2BCg47NObaaxdOFgl2rbkdSGQhlgOfu3g4zedU6IFI2XZg'
    b'Z8DNopXcywHhVinaPSY0t7zDSKRAakpfMWAUIPv/AVBLAwQUAAAACAAAACFcb1OR72kOAABHIgAABwAAAGZsb3cuanOlWeuP28a1'
    b'/96/YjJ2AFKiuHyIeq3pRRKkaQCvc5EU/SIINUUNJWYpUiUpaZW1gNx7nYvcPHDTAGldwG4dIH2gaFE36cMB+qn9b3bl/6FnXnxo'
    b't5u21+tdkWfOe35z5sxIUVTk3kZn30IILzOCsjwN/RwffgsIfhJnOcpW07tvIRfhWZ4vBgcH6/VaX9t6kk4PLMMwDmAc2CV3ssz9'
    b'ZE7ueGMSZSD1xvht4ud6kBLyDlHOQAO++NP7Fz/7X7R78tnFh3/EGgrikvbwC07Lgbb70Q+ff/p+hW9R0jjfVi0NT6PNYkYt0lAg'
    b'mN2Hj86fPsADfGxayPb6qI8MZMIvPFFSZ9WJ2sg6NjvInjkrB2tC7tGD3dcP//rn3f98fPF/TN5GZjdyWsAHP72WaRybDmrP2qs2'
    b'DFnGzOwWsp99dvHk51KmsAk/PWRQo6ZDFR07MDqz5narD2PWvIucmVXoePgrYdcE2bbufM/xLGSBIqqqjYxVX3e8Nn2iilttrrm/'
    b'6s+dlmnO7HnLBu8KfSlV1aYhtFv9WQ9i7h93QfHMNCTLVLLM2pEN8UGYJsTa6s1syTIWQXV+wBg6LTvvIPYpOfKF0GJFDnLuWDAo'
    b'h4KYDkHQ1sxsU2edlT03UG9VCAcLMVHtO2CkPzN77/Cg2sBnrczCSCz8sCKagW6rP29ZqMtmBl4wcG0pJIJl7OdhEiMSKbk31ZAf'
    b'ZRpaedGSqAIgHDVhTuaAmUniL+ckznU/JV5OXo0IfaOiDGEIhQFSQIfKBHQ/8rLsrjcnIArUkoVZQC+4KF5GkWDOyWn+ShLnoBDY'
    b'GQcXSEm+TGPGRAnbqt+wqF4Vrnt5nmb/gtd331LYkoVFVLgfJKnCRYcn2mqEkkAuTBBIQ5Ip3IpwOSP5S/Aejpc5UU409BY8x1Nl'
    b'parf7HkIdpQTsql7vAh9cJhHhWnF0M5WIVm/nJwOMEW2BUuxjbUgjKIBjpOYYA0qUXJCBthfpil4+UoSJSnWMCe31uEkn+GBqbed'
    b'ghaFMfE9CqU0WcYTXBt4OwnjyoiXhl5rFk4mBKh5uiRbERt4qnuLBYkninB34YEl7Wwy4CVmCMGN0P37ouLo0y2kRaYEpGVGeOBp'
    b'PIHAlZhXWUFcAekYtOpZGCsxaqC+qXetPmoi09Rty1GB1O7ZfUt3unahe4VaXCqIEpjPFVjdlvUvXs5LQ3eX8zFJlVjPk2+Hp2Si'
    b'WHzqilmaQh4WmcImQQsAPcuUZFs5ZwzKMOK6Lg7n3pRgOVLM/XCI6Wzsnvzn7r+hbv/+wcWDT+D9TTzShlBQNHzx3te1kdfYyJjK'
    b'fPnb2sjLeDTiud9WEDMOY1rNY7KGoBdKCWQkkBxQFEvXS//EbkDjcwOdfdLJwudf/RF2kvOnn+JDwRkGygvUij7zMoUxAv4ZAfDP'
    b'CdpwpEp2NjKVI6q+WGYzJdAjutOpVf9Fhl5KU28DG18yV6iohpRhDCWjyPZIdW9zSo2sRySe5rMmPn/6CJdUCl8Fo7/+GWGV+1Rb'
    b'dQDXBXDkmRJraJ6Mw4hoKIxhK4aFK5Nz2bEzbmwQbzXl+1oIHp2VyeFq1GLGFSVs6o56EKsNu2OU6o/sgeV0R4d7ACmGzb4z6BkO'
    b'JKBUYPUMOeeXgwlCAO+1kfBJ9qEskBRAwtmOhmbP0EzbGA2GjgFPbWlDuFRNktBcKNbnADJleKptRhpHTyUZsoYRn2TusIhUeEEL'
    b'EzghVaEjNMQ3PKfrBT6g+0bf7FlBQJ+8dicgNn3q9rtjoI2GzNIIDaiI0yP9wKDDnY7vE1qlbvTavhc49MkxSM8nhYj0gVb2iOSI'
    b'ljjXOKQft0ybfTabqgxA+vp2mEPGXAWqkmJadpOyNewmU9kw+2oLpqdhwc7hKnSo1VEPOoeFDmoH9EBNlXveHlJKc9Kg55YwGLTM'
    b'wzoD0+QOh6fNvGHTzLOnvrZpeg3F7jV7De6wCiN8sofGqKmctooXtaHbBshYliZo5qgFwmYPiJ26XJ1rNCqd2UKfAL3vv+0+OAzK'
    b'9S4LgFoHn2xDOs9GFctstq8Kh3nb7tIM2GrpHlVoN01HiFQlakxmtxbI3nxzuLvSVwHyxam22NDyA3uGsjhVmxjhJnveqOrhnoqJ'
    b'i49xkyuiWcToFfmqZ1HoE8VUZXXCag0WDJOu21HF0uEl894tuqEi1kO5OIhaXgDRTKNkjamxm2eTLUZ846ZvbHkVFL7vu9jBKFl4'
    b'fphvXKxbDj64fa9i+wpz12guFN08kx4f6b3ugGZENztNQFiDLhi2pvhSgcnsmqp6ya2KBuhMBrCpb/dc++fTIvoejCj9DqvTLjYN'
    b'48osFTDFNyaO70BtGUC9CYJx0MeXvDT1nlPQJl428+iO4GJoN1C/q7OxTQR6W60JibzN4OYZzUWLJoHF37TVhqNus0NgCFPCqvag'
    b'6kScpHMvou0WWUEpJ/hyGhDLw4sWZMK4qnIErm62m3qnzXJvmo0y/U3LVKFIu2YrOLwktybhdAaYH04bUFPsxhR+AvYZwGcAxNFl'
    b'IS93vdMw4yuiWC0pmSwB30q2nGsLtjvCU1MYGIajxmJIpUaaUV02+/Dzw9SPCPJP6Tx5uWJQ2Pgb8WbSt5S+MLh1nGYdas2eBTWu'
    b'a1E22h1fCVy9t5deWQfk5zUenRbebLgn/esMmSZY+gYFtt6+pOIbhUzdcaTUDdIN4F8tJrGF37s1FUzskHD75pkIjVcgrG5vHUxv'
    b'35OtRUG+oscg0aToA+p9xdoVDQW0OQNYcYY2kxQLKNC7HFa44ZTg1g42bAkP6BKOSb5O0hOormKLPKpQW5yEq5x0hUKzrcmz0T16'
    b'Nrp5tt7Cn9n2nraAVpCkK/JStoBV96YHocjj0j8+0Yg6vsxy94rWTzjmQKRtp2gDRdb3sEIhSuEZ0urXWJdALgd67Y7amNVB3W7y'
    b'MbNHoVxFcviiDRWrb4yh9aEVa+x5tHbVizKvwzbUYbPBFTltWnspPGoTjOhc6GEck/Q73z2+Q0/IEDScqoqGUnR9NDtqU1Dbkhp4'
    b'0ATUT7ig7xJyknSs1PGShe8QF3BSTTdwhbl79YG3ZZo9xP5Ydof+XjV7WgkjpgvL6aRd2NxLT2CXwOXpnlJDaADDW/3OYQit396B'
    b'CDqZBjs8/sfrB+2eBqeZqRu+2KPVV4OpgtcjGkbTGrAPR647ZqnplrvoMZ8QpstPMsVTG6lK8VlQ6aGWU6PLvAq11BlYuq1eKVUb'
    b'r8GADujdgW47bOqrJy6WoHLi3b0qUeyTN/pWP5hM9vdDvUsLCYuUlY8rpQtmqFNFMaOFy7QqBnp+3yD15qRaMWl57VTYux7pwA5d'
    b'Ybf7lJ06USS8ZRoAF6vzkmmaiP7yq8BWp4tavd6xabSR7ewNdnvwvxr4eEwXVsVQpyjSLMp6gTb4wm6x4MBpqyjN4wkcSIJyAsRC'
    b'YTNwaalAUzcmUPqgi2AXwhqAcQmN4165Tb2FS2CZTMIVrATa+iQprYIoW8xISupjnIZrtY0eoBlXtvDiUkWLWcZa6UBNKkg95mZd'
    b'v6RKC/JdXgpRZnqLgTUei54vVK1iG/4fYEGB7MfTOm9TPAWx7Bl4QFI9vwsQNrkW6KQirrh2c44O0O7DL3ZPHiFOxlIhzadUx4qV'
    b'xk2Ut1SU49JkTVJvrfj5aX1y0iTJ3eKicUpyccv48ub1iYJZZlsB7d2Li1LlBSpD71xeAG16uozlFUI1+fzmCQYrswN+RmHOH5P4'
    b'Df5NwtYFLVXJMF4sob8TN1jU4eooT69Lv2gwtCCmf+hTDk9bgdhlrEOBpfdoSfqq588UZcP2PC463BwplAW22gn0eEf8YjsAPAzq'
    b'dHZnnQN9BNW26sLcy/0ZmbilIb7VVnkAKyRiwAvC6TIlHHuMKjPJXupXsXyXYDdOWNu7oTvCu8d/uPjds90v3wW/nr/38e6DL55/'
    b'8AzT093Fr3918fGz3eOHaPfT9y6e/Pz8q7+g86c/2T1+FyD06PmPgf7k0fNP36cczz/6BPCFzr98Clz1ZeaLdQouwyNbJHyteYs6'
    b'44yx0e8gGGqZdan4+eNPLn7xoM4/J7m3t34pCVcA0WR3X8Jb3BQ55rdkUlcJ+5lG5Ws2poD5WX2pM5KUZi9SnneHHGli9kR7oF01'
    b'xPqJmrUwqpvi/LSmJXsjyTLnQ2L9XDfll2aczaa8SR0U788+F1ed6mFynT58/uW7u//6DTp/9vTi88cUFRcfvbv7/Onzzx7JVNdx'
    b'IMIuFg69C9eYMl7htAmkPYxGl+7O0mR9RULK+wIoG1xUpax6HuZw/uSUvds22KT2oJJt5uOELhs6Jmew+BpCrctfsVWEicyHuMsV'
    b'l/RetM8Yt1iUopyXZxPwWJilLvD7XBCHggvTKUaASd4Si8+9b2Bq35yq1Rxzvy4ndcz8g2nN5UrkYIJUoLGebxaw84vRw7E+8XIP'
    b'oEC/PViL2uqeFJfb16AkEusPi71reDJi604UDXTx1R8AQHgv0bCDLSGDJxSvUELv32dPUEePxDaG5be5uC5IC2zo51BA92UX18iO'
    b'BWaw2BNxkzvA64YoQbuH78PagLHCxrXxT0jmp6EodMKA+v+B4z4YfwCdmOwnWM9SgotmWT0EhmrfURpZxnAi0Hj1K7+hqKHwepBr'
    b'oLoqOJm8ugIk3gmznEAbrWA/Cv0T2GUAdcVefKSzGJIC1OM9SNeKaBhplxpA0f9pSb0Vy5Zjlt1sr9eD03BW3yrC+Ltsnv9BKYS5'
    b'fvO1l+mBex3GE1iXb75mf/97r7/1+ht3j2DrTvLEB+9ZK3//vtkx6O74tx9/E/+MXfmAgNVTBxVT/Dulst7SJQItz5Vf5YhmTwZ6'
    b'xbRiTQS330/u/vRIGhT1mhVlUawLAPCGQULAW2iFMY3NizzaQnemp2QReT55ZRZGk5TECpMtbknKXHwbioV7BhwTkg5oh6jVyhS0'
    b'VFuVfjf3d1BLAwQUAAAACAAAACFczVLqjiIMAACpKQAACgAAAGluZGV4Lmh0bWytGltv29b5Pb+CY142oLSsGMH6IGnoHoZtWLFh'
    b'Rfc6HJFHEmeK5EjKtt7cVC3cOEWc1E7kTMocwGnrwsCUxEk8wMOA/ZQ+ikf/Yd+5kYcXXWz0IbFInu96vvs5tZ9Znhn1fax1oq7T'
    b'uFWjfzQHue26vunp9AVGVuOWptW6OEKa2UFBiKO63otaxod6+sFFXVzXt2y87XtBpGum50bYhYXbthV16hbesk1ssIcPbNeObOQY'
    b'oYkcXK8WsEQd3MWG6TleoCC6vX53/cOqWB3ZkYMbH/1OI+NH5NkZORmRFxNtY/ZgV/vfe43cOyfvRho5vpxe7Grxu734n19pZLhH'
    b'Ll/UKhyUInFsd1MLsFPXw6jv4LCDMXDeCXBLvlkzw/BXW3XbDX1sRrbnGmYv2ML6UvCW423fGNhHdmB0kS8QhHbbRc5yMPiGb0wT'
    b'AYl+aN9cYj/AIewTojALkYRmYPuRZuEWDrQwMOu6hSJUAeDQC9b+RgEjjLobeqNW4WsXgW3ZISV4DTDbhZ/YNfF1gPzAs3pMFA5V'
    b'FG0VZhMlMxwt27Vstx0uhWXGdDOyiSkxcOSG2zhYTlDyaZgoxOENSSdI8I7vINu9ptBZXV2fuu/fVGWqIS9FUavwAFlrelZfhEvA'
    b'ZDooDMFN7AjTN9zyLXtL/WC7Lg7YF/iG5JdtL7C6KNiUfnU7wjvgZCiwkeGgJnW+0rA3O94DvuxuW8gfQpgOwau8nhNhs7Pmu23A'
    b'4kAgJYMReXY5fXM1OzqeXk7I3kn8YJf+fnsAGMIo8Nx2IbTWmg1KplZpUuH5mloFCe5dlEjWha2GxyzH8bsBGYyBx8P47EKIzITO'
    b'yEh9xKApBFJAKjSoPGAJwEdtUP3si6/J/dPZ/Ust/uH7+OvLhAkVn92la1WE/E2DjC/if12S73YXQUvTyyBIXjamryegPG12dAEy'
    b'lSKgkTgDzF7A7kglgYIMv+eEWMjYsS0LuyB20GPWZTdkCtsfkaeTVNEVgBQ/m70o8lyNJu+6zh90zbYgXPQcB8wTY9eIvHbbASKC'
    b'7N97No4MuZZRptYeYgqFKDsNcjIgry/4RsFms6XMeCtgvdLccQC/6EZLxK0AEndq5JQLx0OWEYIb9UCPgQeJXpdPAkhd0SD7p7On'
    b'Q43rNn55xbP2ORmexvcPNXL6iDz/It7fi/dP1wQrCi3wmc3QRyZIyjUpVJR1RroVBn0F8Se1QYqr1qkyPNTCDFYflNlZp9pISEtQ'
    b'Btb1LABDzVQ05Y3qBnmcGrhffP9lwsy8XWWWRHECizhoeUEXuSbO7yA3HjJ4BSg17nHqDq5KIMCWbUbzzAN24eTldPI4KaeyBBQF'
    b'pabCnkIeQZnCoKazbPqUaoyWeWAlOYUJq4AANH11oZHByezzcbp1bBFDaHf9XoQDo2Vjx2IeCryRfwPk62H87Xn8+gjoO8CBupqF'
    b'cfYWfjBcWcwN8u6Q+mA8OSP7YxVB6Dt2tAw8MQ1HslUwKRUlK3/YHjgrYWYBzcjgLwQ3BT+vkxbjp2/ZJpVsmWJ3BgvEcuOYz/jI'
    b'xbmIzw08Y416qecA+1Df5PadmxlEWYFn9uCAnByR8VCbjQ/ibwd6zhUlqzK9ml6ADfFSdS81BYuUzvOziAN3Gpxg/GYgeAczvtOo'
    b'+cJuO7S5Adp+ln5WKBwFtincn0c++O3YYS6Nzx5+NZ3sarBfs0cjXUW1KLoL7MiEvIjMvkJBujFbAAkrWcGI8g1P4oTIrcLrErSi'
    b'26J54Gh2fBQ/HBRDyEr8QeAwmcnNZ1BZkuOQBxsNQKBaxDt13aiuwnA82b05w8AMcpz53MrvPwWrz89nwwEZfX9DVlvV+Wy2qj8J'
    b'i7+pahCqyH8OyZOLMi5z1p9/zLmCRJtyTQOGo7qDg61mv2jd5a4rVkEn54EzNlVSLitEWJkKFYGrfoIan00eUpuUxQcEPlibd2mV'
    b'ohr+LBwh2+EhI616gcSOwcVqJPLLqM6+ypiVfJUxmX+VpYtYVAgvKLQtnNMAZ0WSzVpRwgOLhaz4uV5I0sjnn5EBJKs3F1Cn5NCn'
    b'ZkppWDakRNQ32gHyO3rOcvOmmjJU1wVAuTWyj2xheQxLg5Q2fX8ZPx/ODud4fzm3UvGrsyshyvkVRlDKcJkTNmbDq/jh8ezJV/HJ'
    b'OZ1bTd8MyL0JLTbKA0PeJoqepqpsqbPldy3hbb242Yqtsx7YSNrakoUFhkRNnbokx6EWYswBc9/TOqvEPROKOaBAVvgCLC9JGZai'
    b'eGlHk6fGel+FXp/rVE/74nKlZND3QSXmZlje/glpU5VkH9aX6KNADIFKSkShwmy1M3GaTTc0aj6/9qgdaOtaVauur+sam4rA14/Y'
    b'KOTPdDoCbaxHyz5uZ3a3XWJiGRVp/GlHKIyvtjAdpTTV5WIHxXLXi8o2gvHvo6iTlbUd2BY4bl3/GJj/bRX+v8v/gBTs7/pf4NfH'
    b'a3fFjyr/q1fmUAhkAc3R91yWRTDQ6FM/0TrYbneius6U1LIdCKK9wPn5beEkKDI7v5iLHHCFDSoEOIFqwgxM1/joXF9bv/NLlRBs'
    b'Bof4FLIZCN6DjfmEdr9/dD+lPRrXCldBdf0PFFxb13PeSykYbCxRoeUsR0hNirK0QNkpkwJ4pbVmL/JarfLVYM1bJT4DH2wFAx2J'
    b'QaSYNy4pesGqzrGz1BPXs963djfzXL1edJLG3xCnEryxoYMAcrp7nYjlK0iZi6T1g3/ttJHJXCvnjSR/KokjM4BRCHY2ZOff6rGq'
    b'R6aESmejsJjWJji/nr4rizB5jMUtiNiIthYF8A/+Vuh/YJ6Q2GneNz3YDT7NEEdFsKIzbwV58mj2eI+vqFCMlUiekOWp8olw/j39'
    b'EqjYA2h+6fiLnIyy9C1ef3i9yPTYsZifjmfTGSyzGHnEBT3Q/tvEIJmceSwtdymW4WkeC5X0epKoeiryMF8SDlfGQ1Ef8yWRWIr6'
    b'KJUE3pZtFrymRldaLKjtGDQGPQfJ8kaORPlbI+hxMxchg1cPuTVhrxmC9fb4tEKZrxcdt9AWVFhfML8Vy4xJcgOeRfMePgZcadZD'
    b'Z20nR9PJYzK6il+MtNnRGZiSmBDmI0Kmq+JEqPNCPIGNndPv2S7UiWHGtVeY5EzfvKWhNeFOTHLAQkdsqHgyAhsh40E6ap6+msT3'
    b'hlo8OaQTaPKPXfLdZ+TpuZg/sqWTw+l/D6EjgsaIPDtcSydB5fMgySHq+g4W7YAXhPleTcwbVcZAi4PZYJKZEXIsUGUsnF5mcXJk'
    b'fHRagsy2liJSOic+smeQqVEENiTnvtEEf8y2Uo1UsZeTFaYIatPqgFHzk8qFg4ZMUwzuhE0URnMNRRq1iQJLV82cHe2xl9yu7S06'
    b'Cfeg+8gnlIyPQxyCuitKGoDkfIciMCwv4sVJYewvZ+fFbA92yxVNEdDxBE+Rd0rStyDVRr02P1tK4GgZyimL2UjUgeq94zkWK6PE'
    b'eGROVSDQpl1UNsEckL1hLpil/NJOeUn8mk+irBIqkEgkWURmoStCZRd1+GZDlNhI8hW7KzJ9vUvunbOaRBRY0nOTSRH4u+IQAd7C'
    b'yMmPEMqO2xoctzjhEkOVxClSw+f0GJeLR0K5yJ85eZkf15NT+VUCe+aksxDI544pExpNZG7OOXwUuH788kDLUOEppHCslD0wSM9i'
    b'cwdybBwW8soRhdjAW6AhdlTGSgf5mNznUANxLex1aSDLhmF6EDB9fwWZIdkyuU6BzJ4+dFlz1fSYjV0zZ02OyVheWfpAix8diJjB'
    b'jj6Yh6gHEpwS75CXpaJ0fRf5JYE1YzMZKKZKnnXSAzv+DP221/Nz5QBPOfEPZ/GLsUhjRXqZsMw2w2hCARkmVyKK6xgfQmElGVPN'
    b'bmxpaW7LEEZtHoAUj2aQkBZyNxjI+IKcDASlfJ4DK049OY/LLdzfiCHkjB/MxfU4xbVkOxn+ZBy9sPATrrE8QNC2fm5wkPFIMpBe'
    b'izLEFQfBsYI/Pa53PXFrBpTJ7uiNLyApslILHp6dzY6G8clpfHah/R5toU/YWvb1apSUWwkOirDlgeUHsuaff62FzlbLLs3ILIO4'
    b'MP2oA4JY3rZL6xx5ASdob/wV7/gYyhzsRmt+v+xGkCahStYnlxv+xAhodPufXUCUi78ZaT9++Q293VGrCFlu1Sr0YgX9y1oS8HZ2'
    b'MfP/UEsDBBQAAAAIAAAAIVxfh1+0mQQAAFYKAAAMAAAAaW5mZXJlbmNlLmpzpVZLb9tGEL77V4x1CEibkV89WVGCHpIeiqZGEvQi'
    b'GAUtrizGFCnsLiOpjgDDUIs0dgGjiBK1kFsHSIu28EFI1FQH9w+J9H/o7IMUKRtBgAKOvZydxzcz38xmZQm2Orwe+PGrk7g3hOhw'
    b'HL0bR4cTePDZBsS9Cyn864/oh0l82oP4p0n0/gCi04v4dBxNjqNfz6PfzyF+9R1+w/SfSXR8EL0eQnz05vLl95f9YXT0pghLKwtG'
    b'LfSr3A18MHa9YMf2TNhfACiEjADj1K3yQmkBBakaeWJ7oc3JI0qI4QcOYRYIEWHKEsAjHJoBc6V6GVZLUloLKBilUqIEUA18xkF4'
    b'QCXpqJJYbZe0jlsDGaPoEX+X16FcLsOaCZTwkPrSqLKaKq+sANvziE39+HQA07ej+KwfHQ6i83H0/AVE73vTyeiyfwZR/xjiX76N'
    b'zn4Tlat5gc031mVxTv9FTVEZ7TGTxRc2rxdrNAh9x1DpVnT4bRNuqQQqa9twR53Wt2FTnTY0vu6C+Jet5C7hW5Q0bWqLT6OB2l5S'
    b'HlWcJl5jbNWYIjb+64d37z/88kFRXNCgShgLKKtISyn7nHR0OFG5RSEygddp0AKftOAupQE1CgltBhCf9eK3A8GU6bte/GwwHR1I'
    b'zjz/Ozp6JgpRMJU7XXHhsHQlkZrreQq+BdRufZVjQz6T61LOAP6UUrtTdJn8a2R8PX0685yQYRHJIPwWRXwtnNHrStbrn0xHQz05'
    b'09GPYi4u+7345xeX/T/nsu2miGZBWdAgqvNQvq0YLxH4oefBjRuweD9s7BCK4O+5vsu1rml+AFEGC5Z9eIZjiT+AfYBocCJIK0g8'
    b'eW2IGCYCjl+O4/4FfBxg8oTQzjziskb8IVjT8QEGjU7minUtL7pZdsxiN+ymoUJb8NgU4fczE50vXjrOUlzKbQcaemI7yC6LM6s8'
    b'zu2GRSE0s+yUZMhoKT+u3ww5Q09Cv1gNPA0RTxbsSYAp+AoKcY7vKN0GcVzbZ5W9bTMbWN7JpZVGzy3G2b2lg6fmWl1Ji5Q4YZUY'
    b'Buq1EygMlqENSwlYUsPolvrace3EU9e8OolYAQdX9v8eRqUnSkkc1Lx+wLOqjNu+Y1PH/SY1II6qMablyrSyK9Row03Vrwax/YqL'
    b'S3RFfbOq7REh0P7Fa8KqASWzNaH23Z7rO5LPhYbXLMz4LAzUhkYgWVxJA+RLJLTQAWnLF0ofb4Fy7dkdQpM9oy+Xl2chkqylHjrI'
    b'WlWkdsq/RDUIOfYbdaVWsUXc3TrXLNQf86MyM+YBtz20TaxS0oQNC1opbcIGEqeFxNEPlGCNCidog0NhljKuNQ+zXVFVWIY1Wddr'
    b'aoHPm8KyqewadttYtZTMzHjvZs5pL1QJkouu/it7O/fAriEZ8NeyEpJ207ipU1pFXiT8B+Lhf1L25/wo1Nhjwni+UBwHM1Oo3LyK'
    b'OyvHFtOCVUHKnD/NiKurb1+Gt6Bmu94mqKfAUJBuJ5hw0RJWDzzH7KaTO3va7+HI6Mkp5S621EyrNShOpYWuafBOkwQ1aGHLcHvL'
    b'McDKkZrrE6eAbVL2j+ouw14pLazbf1BLAwQUAAAACAAAACFcqQI9HlgMAACeKwAACAAAAGxpbmUuY3NzrVpbk6s2En6fX8Ee16ka'
    b'nzUO4maMa1Op2p+RmgcBYkwOBhbwXEL5v2+3hEAIfJkkDzkZC9Td6uvXLVZVXSbnuM3KwsyzgnVPhmGaeWGy5JWFK9t3HNc58JWK'
    b'VqwOV1ZECEnEUlb8DFcsTb00FQtNmbbhivqRFwdi5bUsk3DlJ8xnnliJKCykaeQGyQG4xWVe1uEbrZ8lyfWhokmSFa9mVLZteQqJ'
    b'XX08XZ62SK7Oki7JmiqnnyH+OOA/ZstOsNIyE6idT0UTnrLiRD+erY299b20Xhv9gm151cdmG+Da4ZVWoXWIyjqBg5Hqw2jKPEuM'
    b'QRbUwbp/btY0yc4Nl+VQvrE6zcv38JglCSuEaE1LX1kHfMz3LGmPSJnGP1/r8lwkIe6mOYgP/2dF+8zyPKsaZtDW8O3vhmt936yI'
    b'C+r2DPzTosSzbbFs7UDlrhGQ7+vDgrIE8/LcVuf2Gne0LK1H7sTxEvYKHC1C7QBY7MGmsRHY3wfdh7YLB5WaTnP2ccB/zCSrGXeX'
    b'UKhaqidnYPlrOlQUZB4ZTTZb7k8Fy8efx6xpy/qTL3QTvjTPXuGsYOMmjEF8Vh/+ODdtln6CueFn0YZNRWNmRqx9Z6zgdkU76Wy7'
    b'4WwOCGqDJxjW5WmlhYBxtDfzNac70fo1K0Cxi0ZYoNKlIJ3ZZH+yMM7pqQLnA9+zt+TtfePAn+sDf+GdZa/HNvR31gE3gqT8N9na'
    b'9iFnLRzXxOOh3ObW8jx2WuLmKNzIDkw3oe1ZC6RcTgpVFNMKSQ1qj/Iy/nkQB5ZB6PU0Q8+yDAKW/oVsnd7Op7IoN/8tC7A9bTb4'
    b'ixtE+usqcqnNiC6CKgEYqT03gwBZwVVxzfxo4ADkkfbklpTMYjuOk91BUYetq8O2VK5G1omYQbX12sc/p4HvWd/VkFrt4iClRHGx'
    b'3xPaUhPFB5H+862tz+zbizFho+73HUZYBEw+zOZIE0gmlmEZezjJyveYm0b7/Yx41jRnJknf49dpfgp5d/33KGonSFPq72YnCPAE'
    b'abq3fTcIBL8TjY9YW6buJXROLNBrr3R6bsvDEGZpludhURbs0LR1+ZNxR/+jhGecv7oK/isWBT9aFCUIDB5ttOyj7YTbuuC2Drqt'
    b'0dCiMRtWZ6lgsmIO26deTzHE7EtIJBkIOR3ubhk4kSgX4qGB+3ulQtpjXVsD7bSsTyH/C2vSsw9Rb5KthxHPVzOeP4dXja2zb4z4'
    b'HGUxpLA/M1Y/b+0N1K3N1tkQ1WZh1jz3RjrSBuxmfXvZTBaIvmB/e1kbt+UzMZohL4HPS2Zxzd67K7LazUX3+YG3oe3WOHlCE/bA'
    b'KKZvWfvJ83/NmqzoSswN7We4JYGqq37Z2BK/mYfclD0ntLmus+sqEtIMMsjghvQDpbuB0lINzyzpHQkF369r8GrX2AWPpYMlggBJ'
    b'DrTITtxtw+EtA5JsY4j6bWRFmhWQCKWRqKov+4pV3MEq6uu2zg2eGiBDYzDYBTUNEYXg09bZaTz3Ne07PRv+9oR0wvIM8JKx9dzh'
    b'JFBTjtd1ldK8QWX9GAnxhzwNsbCi54Yl/8pOVVm3tAAxf/vJPtOanhgwGBh21vfRlIcld3Rd8MQN8QHprA3QQM6et7v1xQ7ubtzt'
    b'MGKIujFYXzz73kYv4ByR77Bxv77svXsbd66LGy1nuhGzp+KTizs9sZNMd+pKE+7WtWWnOHaZpg1rQzOw5++jOwE8nUiwJd7FU3+7'
    b'/kUxc3MX18nkz8HZUN6xrKCuZUWWbcF9tNkYADaKu2wRT3DMBM/BACqK1oooNjjrW9jC83QY5xzej8CNwx4GBe29ptVMRFhvn0NA'
    b'T60JtTJP1mFIUxCtkwj32zdZJQkqQinD0KHZnjvILjWItQ705k5gMJbwpSrsj8jHH/SsKHi18wJ3Hy9AIs4Wq/SEyzY+1zWI3WOQ'
    b'FfWgS9xfFt7QMMUuYLuUSj797mFxDjR2JNmnaRD35QSUVZf5fT/jrQwaIsR/ZniSIKDEBshAyN6frGIs+QpARYd6wHsU6kbDcmiu'
    b'BF7xLYlXtvZjMHvaQ/M1CNMjO7EwofXPidOIzm/B0E7sRh7TDQ1HwaDoXcTxFV2hllB3YM8GhKgAoIEG5qcK0zI+N+Zb1mRRzjoo'
    b'L6jB0FZ8zIJmOj70T8w++ThSRVmRZDGFHrGZDgBkLygMwAAZCoPIyJGpZZTfRaNyqIAjA4g8toSVb3YQnjUl8LuYBLwMoo0hIZ3S'
    b'iM6QtopuwQy9nycx81PyFaNII2AsEN1KgRRanAERrNZg6l3RohE1+cMjTj9AzxTMmExOY7uO64oo1zf9XeNr9Pj8AJAGrT8nEtCI'
    b'RZApen2CdmMAOtNkIl65R1WcckI7iVOapkunU/ZN602fJSb9jj21CpmdUIAhbGPi9mVRz2kae9SXp3Rt2yN77ZTilUcoL5w0TZkV'
    b'x0snHSgAyGbtSz8TEcMf7N6WPQbUIQ7RCxc4e2ixJvnIiohDUu0QduDsXCqdMmEpPec9KB2HR7+ixmcTJL7aaRF8PRvDWgZI0izO'
    b'J2gL47Cl0TmnNf7u+w04MDDvhgmImOhgJtm4W+/tfbNDgAXJ2nLvZev5JGbnsZOs3KhGqG5KdJttWfGSJC0ekD2hVB38CbvA33F5'
    b'Ygigs3zshkBurh9cNaLrY4FFUhVtmjkpXJ2TwlnvhJZRjVOzf9AWPfHBGXsoMbhjjw/5OGGa8byZ9wxEGva/lw7HBSYvH2GNW65C'
    b't6yA2hZPhmaPTKMJjqK5XCpoiKCDQjk5bMB6ivW1V9yeozhHy/XWAIUxtdxBwqOsRnOied5xIYVsIfnFJNMx7/3Zqv8VZKNyh6xQ'
    b'vOpew9GKPipFd9+QrQ+BZWNg6ZXLmxEfk9trzQDzoD/cruAPGFcQhRY0Pg4t/AKjfoARg02WdtwKlCu8ZAv8BWZyy40Iv8KsAtAE'
    b'ngV7hYWucRjfm/Hg9pdzibJmMhnLkJQp7DJ749cke/sH5v3uAz451NqJAH1QLCF7SXipgxjJWkvHElSH0TJHX33Mcl1AxGKHDfB4'
    b'Rd29FdNFyd5eHx2afsjg8MmYPEQLaMmqfEbJH8lXkKYM+E+SwSYI6egHuHVddqdHH1stR9zCKBLe9oghWS70cNi27UZANVD7N1J8'
    b'5KJqKLniLaLREkbl4REfaQFFpOm95+F0KClFUypRjyxsi/edf7XpW74verSunsoEymJWpGU3v/ibahqttl+ODDXih2OPpI0RmclU'
    b'7Ftan3LRt3AdTyN5MdolVqNJ0+nOO3gcFlBbm6LMbkhtcUNqpXgR29+QRuuvXhYP0wNp6Eeir2YVo+2zu5nAhvVBT6UTwjxoxoEZ'
    b'HvILV7MqlTDNajmG6ibxYE0oig5Yi4M7N4hTbqMriEtF+yuXilqsqZ3IwKitYcP1DIpZU/y0LWucgPHZY+89Xu88+mVUuNp5ScDS'
    b'6SURAJYb11ITJRftUaj4uUyStTFKK+lH0V62m/wBf0Umv+Eth7q+F0yl2AbzywnbcIQQk2t2GSKIOYmI6Ivy0hec1dedld/BT2Ns'
    b'MVQeDaXg2mcXvaz4J8jWfmrmHqLe18am/DuW+JG2RCYVxENDiGFoi6H0A99IoDLsK8rgn9WsLyOLSfwpM08Ab6wFZ7T53NPb72UL'
    b'KLbJDu+h7SzeJ7tAYapUNrmgNdDXUu7jDTQn2xc6gN8GmuSBeBfbQctxXjbnmnEh8+yUtY9UXb0BlIGNz0ZspJLD2QnZp5en304s'
    b'yejzmCUCzBLrbvgO6d6nR8p3R2SHk4Ltzk17W/cf7KgT58uTvGvXv1fh82hUl2FNpjLjC6T3Rv6PMmfvxvuA6YPbtw7DLs7TsAfh'
    b'rpUbLHQLGgMzo8bE3kd0RjT9TArOQ/jzC/BW/DZ5qtJhPmipbvtDj+OCWet8UWZDk2eCdQ2BZ4+fNKgDHb83xzApubLdmXUwhjaA'
    b'mLXzw1533pfceNtTEYa/3NRAQ6IO0Xun6DsLlbStKOAXt1ctFK9Uv+obMrTq3vM+gGdz9amKxSWm1t4W0imodnb2XohdnwvU2nez'
    b'3DlauetZCeA5BKU74AjhsrJRHMDgTR62XlJBl8JXyWI4apDiC9AtUvK8rcS6dnGhJVbVbni0yd2DN082WjERIvQfnmndtOC/9BlP'
    b'/xIClach31Q1S1ndgPqTc8wSsDgvvuLnupt9LPdj/n3fD5n5xk8XEO2NHxmoX6NMn1z57mLyQcTty33fD3DahQl+ekX/f1BLAwQU'
    b'AAAACAAAACFcPqPStfoDAABuCQAADAAAAHBhaXItbWFwLmNzc31V246DNhB9369AiiIl7TriuhCjSpX6GVUfDB6Iu4CRbZJsUf69'
    b'Yy4JIWkfQrAZj+dyzplDy4QiDZiLVN9OT0gFhSGi+aabLDuyokgJUaI8TXtxDDHu5bKSim6AFyGuLoKbE/Vcd5sKLStmhGzo+Aa3'
    b'j8NwwwkYF02pnZ4L3Vbsh5ZK8NQ+iIG6tbYE3XZ1o2ngbZ0gwZ+3TWumStFQ13GdY3tNDVwNYZUoG5pDY0ClhWwM0eIfoF6ABsPy'
    b'AjZk+hW5aQUGrYhuWY7304PrRVC/RIWfG1oIpQ3JT6LiTj+meGZq96jJ/vbuWMXen7qXbT9flwGatFKLoUIKbKnOkJ7GaHNW5Tsv'
    b'aa/Or87oYTik5EXvfwmi9rpPa9GQydp3Xcy2Ztd5I7AmqTyDKip5oSfBOTRpxvLvUsmu4VRh0Kwipf3H0u2gqkSrwWHGidyt/X1u'
    b'vAjdHAP30yjWYHYKDZ0o2e7TTCqOdTSypR6GiN0V3Nl4mX8M2DI/fS4XObIMDTsDqWg0GOousTLFbd9nB8BLcPpCVBVtZAOpNkp+'
    b'A5kOHYIoHeIafUvbUvPjHHz9uTS0G1OjBrSMTkcLumFh4gOfvoualbAyCCOeFP7caWGcfrqIHuJ5uxZazycIZ/rElEJIB4fICdO7'
    b'eRAu85re6vbEtNAPr95zlv4huD2bvqSC9UFIU65kS/BqLi87Sw9Ev7NJwi+P5/u3LpbZ/p+PwM9intxRKzuTyxo+x1WrJO9y867H'
    b'Q28KqWo6vFlK74iFlX3MCFqiJ4Aw/4pmaFlcdpp+zSRGDgiG/01XgxI5NSzrKqbsWq9ic/oFzjdu5vm+m85CU1RwTQfJIAKlRs/C'
    b'8XenjSh+UHVw2Zh5u2QtjTGGlnFLchuP43lzUA+hqUQDM/csNNchCacfO2ppOdnZ1+dssTJLjuadspT7w8oIWl6n3gzyZ5Vh+X2+'
    b'cEDGvRBWq6gXHaJt+lbC5vsnCY+OYRgfn+gwuRo9JeHa00PWVq78OMpjd1WGg9ADW+AujpssyAo+M+nVDOv2gpTnsjzKtVCpZbWs'
    b'dsxx3PE6pGPLPTc2so1NpsZS0ZwQZWbZZf+ly/7zeHHdFCPTmFQrxQCeJQw9z2N+Ps9K7vIcIL2gosAwjQDDvCjWrgL906IeF2CL'
    b'8ZtRHfz1zDx6shq/2itk3mlyFlpk1YoNXuFnYbjqFYsZAJ9iG2Jao81C3tnEfpxxHiS3j99rwPGxswNngnWCA2jfP0/E/rl8txVL'
    b'F18toyzVwgXVopcTYuJQ+OBQeDd6SNGio8dnpnp3axxO/WJ+evGCl+Po9f9j9KKP/e1eAWxNAUoTBXg5cFLLaZrb5VwPK7L9YlYN'
    b'iLx9/AtQSwMEFAAAAAgAAAAhXPEq690mBQAAJA4AAAsAAABwYWlyLW1hcC5qc51XzW7bRhC+5ykWixYga4qS7bpxbShGEji9JEYQ'
    b'92IIArwmV+TCFJfgriQLhoBeCqQpcuk5RXsI0KKX9lC0PvdxavsdOrNcihQly0Z9MKmdb344883sruO4pPuEXD4ihI4UJ0rnItB0'
    b'H34HMlWaqHF0dEy6hMZaZ3vt9mQy8Sfbvsyj9lan02mDHNAAH4zSQAuZkpynIc+dWCrtkSyX4SjQyiOKJzzQPJyvvWRnPPGITI+N'
    b'xDVBlG6jnGUxuA1lMBryVPtBzpnmhwnHXw4NxZi6+0bBQP0gYUodsSHHWDMm8lbK9UTm57SOUnqacF9x/TqXGc/11KGtlkHncqJo'
    b'Fa+f8DTSsXVRxBRzFoo0Ug8Lq0SviKwU2dAGMidO4SLBnBA5ID16++37m3cfb99dkevffr1+fwXB0ZvvP978/IFc//X2+qfvCLze'
    b'/vDWrP/45/XvVze/fFNi+2U2y9i10AlfE7jKWFpGTgq0r/mFfi5TDQDQNKGVgPnHsSyDcjtGwarPaik74+HDsgXAFYmCVVqvQBCz'
    b'XN9p8OjYMWyFhCAry9qhDpb8qQZun400d+hY8MkzeYGp65AO2QQim3/rdLKcK56P+VOVAVvfMOA66qcy5evUWC5YKxZhyFOE63xU'
    b'wc03CeiWi6/lCXyWwFZ0BNkg/o5L2k0yks9MkHVlJUKOmrHQqIuPA7L1uEP2yOPtBWTGdIzMTfmEvGKZY2OYdy2Dxxhy6Yiw4k6N'
    b'mb1zPvVIIlKu+khQY69CkkLkg8YhC2IHxRgRPovCvhRK+1pGUYLJxOryYRYzJbDtwDjpdiEDoTsn4azGpnmYEEwK6XegXT0iPJOA'
    b'JtcTPkCSoMgYpejBZIg8kzLhLEX1Hsr7c2+F6gUSHdUPyObODmRx9/MdcKKhrifW5IkDplyPTLFgtnaOaNgpPv9+niKuajuTrEX6'
    b'hBD66SvyyeXFDP4VgczIc3i3YW5vYrG/+LJTk3t18S6Kd7dQPAXJDlAd307XeTUFQ89FncKIVxaL2uFsMAIK5oslMWQRL9bQWcFF'
    b'O/CErnBDAbbX+x9DiSU4HgzgxXZZSwUMOBa1YIuS57zKWtF1dhChsbkk53qUp8ZBfTTN26okq2WTWxJWYTi46AvYrnpNzgGfoP5L'
    b'qzDL+m5tnNmITHju0qQ37DSDHhMNyv2VbYdZRBTODY8MWKJ4v9511phmevTAfQn/CvzCwC1KLUc6kEOsdr17FqtuMc3Cl8u12huI'
    b'UKbiMMlnp0sRFPuxltlCc7U3Oxv0U7rf+MpQ3j37HSqwKMX+ed82h8UbpeuMIcfSqJ4yY7mxJU6g/4Ekb77afpHA02bAnGtUz+ZA'
    b'ZyYLg5T2698D7hvGKlaKRMP5KUc2zueVnVamIpgiuyVs0H//+ECX0mqpBwmzKbFf7O7XmVmAV87b1S0i5mfF2qSTYm0moaG1rB0t'
    b'DN7X08zs8la6KFw+B9hwGrg6eWqTuMEei13elHFDR1p65BgEaWQb3qS4PKy6jblukqm66wp/r19jgy4eg61vd4OSf/4m1dGPbhQe'
    b'eyhXB8imPcOlAlid+xaA4xqwmXg8qHWL9+iu2Jo6q3i6EPYinoXh4RjAuOPzFKhMhxLuFrDCc+o5bvfJ/LBh9R9mADphzBsGlgt1'
    b'l4kBEFT9T/dnyagZ+cMdB4kIzgvt8q6z5LjWlcZMeZS2z2Wv9UuNVSzP5B5aKy8hcAnzc54lLODPY5GEcDlzjJYBYLNXXH4NrQZH'
    b'w+5lcYOb7T+auXhO/A9QSwMEFAAAAAgAAAAhXIQf43quCwAAPC0AABAAAABwcmVzZW50YXRpb24uY3NzrVrZjuM6Dn2vr/DcoIEK'
    b'EKe9xFkcoDHAfMZFPyi2kmja23ipVE9Q/z7UYluU7FS6ex5u30oiURR5SB7SXpy7LGuSmtLCbcvLJaPOPWVNlZGfMSsyVlD3nNH3'
    b'I8nYpXBZS/MmTmjR0vr4765p2fmnm5TwsWj7ry+kirfV+/F2hdVuU5GExkV5q0l1zFnhXim7XNs49Kr3j5eFdXocn+i5rEGLXuxf'
    b'fx1vLG2vsR+CVLXdD+DvE0l+XOqyK9KYK0pq91KTlMGm16Sra/j/v8qsrFf6h6WT0XPrtGX1NareHX8N/65+Z7fY6fzi7por//uH'
    b'j9t/63Sh+6ls2zL/g8srAX9w/z9RAUkYdNCg4Na0oqQFyKm/Pl7+mdOUkdecvLsSSbsNoG95XzeAUFYUtL5XJfzNyiKuaUZa9kY/'
    b'bGiOi8ipKbOupUdwRXyA44VWsXc8A2bdhv2Xxr4PX2t4D3hIVCRNWXGJAbzODvDPA4C1bkUutB7DTsTbTHBNhCGPN3/DTyP1hRWx'
    b'53gOPyzhBosXaZgmlOqahTLyhoNPHRizcO5cW2mfcDuh/KmsU1rHcC8Hbs9SZxFuNtvopIfhwvf9U3BQa13uz66JN6M2py0l581R'
    b'5JU+lHXdIkM3SB9IMz/Yg7CWvreuMEVvBCHijdSMwP+LLqc1S+KWnLoMcAWfm4+Xv1PSErcBzalb5qz9Plq8KAv6D5ZXZd3C/o+X'
    b'dX0JXVDCGRGyGr871ySH/CQVAtVe/d0W8LRKSJa8+p73xXGdJCN59Rrwrzfr4O222oEJl8vlpGx5QWUOuTOEa66i9ebtuooAYGjf'
    b'DYwLvv7h3EfDyV3cfCsfdt1Wgc93TWxi+aXXPdiNCZX/rR+iLqkp5uk/vzF6gx8Ih7Nz73EttdhwJUBxnqOXAEYenzZuNWlX375K'
    b'AChdhesdyOFoXA7o1rXIS/AleLkZVYBrf0wt0EE+F5IHbAIeenWZgXB5tiuzTsytxoNuo6J4aktDM5q0q4lfphTZj4q4p6xMfnB1'
    b'NLnnsmw5THpltzxzwn+8IOKUg/CVQB11G9CDiQPlJXjK2mkXl+beC+BE3Gvc2g7/V/dQMAE2kLIKBESDyIAoPnqt/hCA+Zayt/jM'
    b'6qZ1kyvLUiPv6UA5ETAjZAqZ4jx+WVjicioR83/QidoRTqVf1tPxQFtIDC4rzuVgTDCisx/TJ/cqAllFayAkOSkS6qa0JSxz7lwh'
    b'ZQVPWG7HQ25jWEGdJjdBQiuo2opRs1DrNJyOwFlIU4p4Q0DGeNlgiYC2c9dwe7Ss5ZQOI3h+NTnB6jaVubLs2qTM6XfzsHBSfW4k'
    b'SLcIaBsN2OqzDRN56F3VDE4Ye7cEKJj11a3wc3t17n0V2U2JTmiWTWRXlVxCnly404zgw3G0eGPCNjmBa76jjNinAU1JlkPdcsXp'
    b'A8IE0fEMo0FmyoBalzfItQM4cFAeFLQgwEQqVYgLRdzxoiKUd0w0YckJqUz3h0aqzyCsU9qIYhvH5CxyjebFwFoPTK0aba/02gjF'
    b'uFGDrZkQuCKC1btuWZ/6HbJeHWTeOXh4j3kRQGPVtShvHj7Jm+JqP/NTmd1t/2/WvEjxQrtUDcb0jygX1MAkZaKBjAUa3S81S13I'
    b'VpDBoNsBltPlRcNZAbDNV2/ln4Gzqk/+IeAGCr4sBW6MasMKuF2jVYy27toruK9OV5YC9tdl2sHXp7q8NYisAGqTKzge1k+iS5re'
    b'9Ba4KiFN64yUt2mBFidHO3shlaBQKODwVY6eesfrDOlZxLjHk68u70K6C0VSHB+7ddGA/hmkAi6SExrs3a1AlWAgvolDaeVvVkX6'
    b'hSKEsoxURFb7sm7uehERfGJ+rZORE83uoqSlrJYKxeDAKbL0QIxZMewV8q9fYhwLwZPhQtP4lp3V62aFgC5xLZ2wE+jiScpClxTt'
    b'8pahcq6hVl1kegqGYqzVK53n4IyrxIHheusrCg0arLcBwGAveKh0oKwquAFZB8GkPEegxchygbjYgaPLzA7aTuHb1eRPKo9p9wlm'
    b'7uM0OckyfaUBP0bg/wW3XTPwiqlf71NkL4z6OzjoanteWAIzbgZZjqQzjV4gIvNc+gZ3AMI0Qzr7z4iEQJwN+/4uK1p8H4KSg/A4'
    b'jUTAneOvveg8DJ6sbDEhGedFIVkKhG5UfALrx/7XcKrrmJZ3ZlnbgxoJDAYZKq4hGs8xLdJPRRpJHUtFXQffXV3LtlxNfSkypMWB'
    b'DoK4SsbvyQbrHa/wBbcNAsE/zEQqxPPsaR7ZsdSgGxgdYlFNmy5rEUHyHjiYdHAL+MOYYgz0y9RLim8guejBg6JDmlxi+XER33Er'
    b'hN6XoY7LZDdVwyvCavdEUyNlREKCIBSeoBuaM/wQmWchcZmT6m7yZq08a1hT6R91M0ZkKRwJ0gJpz0y3qNnJAJ8tZ7DctbjfDI2C'
    b'nnFKDC0cSDQy5MgDd97IrvhkZOqooWjKOn/UOnmooSG6OezpG+l7P2dGLNvgf9p6u05yBSpK00/qY98gGnJrDpUC+nJ99CAUcDam'
    b'zirl9wsPypymNUTLcmUNFO2fRhf1Mb/Sad4gvMfgDbe2rijchMxw7HgDEX3WAGYraDDvPiIPz5JMDVaGwTtOWcwLmF4RixyEWxNd'
    b'gv+LXl3X1DEBWwNUBxBFcglGhW+B6EoKaLiah1Zua5IM2PbliGCwcuBZd1LWkKGD1AlM0cD2So2Qc7poew2qX5KVTVdTbOCM5azF'
    b'TNMzCE0YHQ1+YQ/BIb3LKfhUSnQ+yYmcKsApWncjsyKmATlhxWNB/t4TNG2PJa3554/5yf2L40zMURHAIzzCDpF7J4b7A0510fwC'
    b'BXlzyKPkgLfok9FZdKMkhlPckK9MCjn8sP5PxyjQApn4TXao62K3q3qbo1cU1fA9pvuBQffxYcrf4zxP9BUYEKRobnZqmFgCPSJG'
    b'9CZCpz2ki8bBTxA2vR/F5zzVB1mGMdi8eJiRfiYMtmKLPtcxyu2oaRQroLjWrTUe1uX3gxyjfu8HuhLs9zjzqzGOmuKIBGKo/Pzg'
    b'V4P2p1259CgOzanhqtVfTOzgBcW5m/kSL4Usy30UX0nzOhAV6wHScjW/Q5Z8e8uzvn9Sg8/P059xWUfYXE+Ybm/Wq2mitxH9wUE8'
    b'AIgsisDV1yNdZMqPl8ddTxyr9rJ/8DmmE/VFY3XcKrqQySZ8NbdNa1dnts4VQ+G0SanSLXbTLC+51BOd4aD/PwLME/qaOha0nSAC'
    b'DilS53V81HqI7FKrDRz0hyD9sEc9PbLqQm8FYw4xDByu8tmJ/tRUjLf3j4RNPpM6iNl4FInkNbW7t7q1cyun6oMyBqOKgllFmi4H'
    b'mP+ckBkO9+PN5/xVFDrQ0F2K4KNMOWySExlEiZRykea+suYvUBBRGDL4pklIRQ0nWqxAoVUk4V9E/5/I1cbMzw56zCNFBpGVXMvF'
    b'+OE0ehQ4Qxx1oojJOpJ19TUfB1Y9RcXPTH2PH/1Y3f7LbJqbMXNvzF90oJYNZNhHkZYMNJD1xPsxtXkMlpkboYHwM1hQtCs0x8/y'
    b'd5cnpkBy+WdO5CNoNAL86vpGpEnTbALTBriEmSPR2YXfVMownqtupd8tl2w97BI9P9uO8iwlb2X9Q7yH95Rx+86Ml/RVMDH3Qrv4'
    b'bDIW87lhSNe/GyGmOTotlYzUmEIgJ+nRpj0Dh9KfisdQ2vOx8SUh7LxZefdxsHucfdqjM+dJmi2wZfp2UG88I8Bn4BcXjqrt08bL'
    b'k+K+aYT/RBrWiCGa9W6Y8K17ou0N+tnBvvLtTRuIo3TVQQ7zaaNXmNrTz8rM6YIz6xdujHC4sGEHLWD8OTH9hHOMh8Do5dHbYto6'
    b'TxyHXzAzjxli49uayxDZ2Jjfaw8ENvMxPdvUPhX6VrZ6vo+ymiRTSv/GhE5QjJHY1KsV6Axl+OjLZ5sK/pCXb3kNl2pX6Nu75IsZ'
    b'xuuSBnINYK2Trn6jLqkpMd482AT9A9+dZEmaj+x3a8YuUZ2zNc552FnyV2Dl2P/j5X9QSwMEFAAAAAgAAAAhXMsQoZQRDAAApyAA'
    b'AA8AAABwcmVzZW50YXRpb24uanOdWf9v28YV/73A/oczCxhkTTE2gq2NVNpIiwQrtqxFUmDYDP9wJk/SzRSpkUfbqiUgGJwhSFIg'
    b'K5IuLewiXbOtG/ZD1mSFB/Sv2Y8R/T/0vbsjeZRkO9gPcaS7d+/e9/d5J9t2iL9ODt4gxMozRjKR8kBYHfgeJHEmSJgEPvzLBywW'
    b'XvnhWsTwP5ds50IkcU3QY+Xee6MPQtvq5lGUBSljcUskvV7ELMdFxiJNouzsY0ARcsFBAMtBUXiX2EvqLjIek6WSg0NSJvI0rsWl'
    b'uUgGVPDAh79B/wYLObUte8Dj1h4PRb99ZXV1uO8QGodErvYZ7/VF+6fGcpJykITi/e0IVrKADpmjJNFG4dkwoqProF3zHr3RGiQh'
    b'a9fK68MRE6RLo2ibBjs+fMiYS7Kgz8I8YmG5wOOQ7furLhmmbJcnefYR7THfssBueZqCYP7mlksGNN2BM5tbtVAx3OlnLGKBSFJ/'
    b'vTLu73OWjm7pdbskMLQZwgVp7QyQmAqm/WFbId8F6RWRx0Pf6nLRkt+sjlrs8zBksS/SnOmVjImrAiIJXMZsCzzFLNfqpUk+BFaL'
    b'SGjKaSui2ywCwtMvHk3/8ZJM739bHB1Ovz4i0xcvX508Nx2AtjlTYhUoEGkx2xcXUwkuInYmWTaksboZ7/TEaMh85Ks+lVw6ahPW'
    b'34fQRCdZ//vjQ6ujKJvLn2nqcyxQHL8snh4SZQi4XbI5h356/1lx/KCmlyotPMB30RXDJOKCabWkO+hwyOLQRsGUQaTxnE6ZaR7t'
    b'CpbaktjwQ59m16so923HX38vAW/T2K7sWWeBtilmcLW7x7Z3uLi+kKZOMk8mGcvgZri6m8cBJieh8N8u+4jGDKoYljCi6wE5I/it'
    b'N/eSdAdcGjCyTjzUBkI5Zu04EfamiuMtnawT86aUgTFvQM5l1U0qA71ukl6jQd9mkb/OIi9lg2SXGWYPqaCtLOIhayUDLizH6TRy'
    b't3ENCnSLicxGocqLlKWhRPqZv44bsxntYDmIR7h9NU3pyOumycCep7waRUAslSu5gla+LaPI9TwPK0gGPrQP1JL83pZ/vS6PMAC0'
    b'e52JZpPtcfCMuoyHpcjAnkIzsYYsBfuAcAGTJcNq6+3KUZsggW1N//nt9NMTcvrgYfH0MTk9fjj926Hl9nDrTSylUasbJXtgO9cg'
    b'n744JMXhv6f3/qpJvSxIUtbKmDQmUG91mtKkUKUDoSWpRC1tweNhLjJfsVJfLKezWODi8z9Nv79Liid3i5Ovy+tBVQY3oY/RmugT'
    b'FAp9n7Z09YPVoYwVZAPxMhOf/ctAYtSLFYsUX92ZPgUVlUQuiwy9Jg39aEyjUcazeQWxfyprImUL+goEegAFwEsg7R2DclbPp0en'
    b'n91FS7/67nbxPZTi/x6++s/DUmOZlq3thKZh5Zzi/tHpn58QdRJK0uPi+KSykAyi0hZ6cZgmYQ5u2U6TvQy6iqFfrWHpJJS3dBFt'
    b'daFZ8rhHQiYoj7JN3N0ynYaKKxW1WkaC4Pp8gki+pYGgSGzKBOY6h4G5a3gP9+AjHLmFu9I5cxGj46AWV0cBMHC5o3htLohpq/jm'
    b'h+LLR9D9bhd3nxRf3IZwe1Y8/xY75OOjVy8OcenV86Pi8Km1tcm3Grc3IyPi8fkJWPzhX9K7xz+At169+AHdV3z+svRbFLcygcdL'
    b'J5/e+bS49+z03glppK5Bn+QC4rWOChUOkC1AhhdAQ59+fWwcgLYbZlVQwEKfZ+CTESA0Gi5YN5egVQRRkuUpM1cjrgpuFU4h69I8'
    b'Eu1Sdb0xWVCGeQwgQJY1F4tkVhVjjcFwTZ1WeO0GFX3w6r696qqPPLblDqqfeRGLe6LfWpupvv1kD8DEHoGabyPdpjyypQuxSwAr'
    b'Nva9bkShDQ1lH8Zm0GOaVvOFA42OdMC79hJe40GntjFADiBsm8BgtkO5llX2KG+YZ8jI6UwmDcllf/BNkeUKlCtirSjFV9Yc+HoJ'
    b'vhsW0Cbr2gqhGJVuyfclC4fMbakNdVQiJ3A33UbIrGzv+6sKIc2tN2yvGZiQVULuch06WBDRLPslxJdHQxhDlFHwRFhiAjNMAAjf'
    b'xCnBbnZqaAIG6txOwhHON+8luUz+9yMcLm4Cjd2waDdJhInCZxoDlCw6wHqk6KCEvAZPNdvUsYmSeWrRVXxAPMCvg5bcEcnQre4H'
    b'OJZEUDd6GpHphZ/L0+t7YGEIKh7HLFVLZIO83lnSJqtaSp2H9jy31mUHQqcSfM1VUs8DM5hZf5tAMd+lUV4hpqbxMzGCePoEqHxJ'
    b'te57V65cAXktC2S5BXkQ9/T5Ofbg4lsSl1Y+npnXGi7EcbCBiG3IYbY/jHjAhY/b43E5/5kHWazCthpeS7w7HpenO6ViRoyqiRrm'
    b'q95laC2QuJqPtq4aTRZNAZBEWQYx7Wrly0ua1Un3YznkLsDiZHmZLJ2D8hvbZ8B88zoYstHkfikMOMgujYXOKqfCv39VfP+MnD6G'
    b'CekIHWiIiWTX19ZwZCz+cmf6zQPch9ZzWHz3Uh/X687shlVVJm22ZmnSwjlkfrfcK0O6HhQWjMf1CN9pRupsulejidcoQhuG+9Wo'
    b'saBKkSor1hoORXa+OTNVOi/pyBmPl+TkUb+qVO8qGlt+iPhrwRByMRxTfHbYyNfDwsqCEWUeoW5IiLph1Utt6E8rtinQRgXESqLx'
    b'2LJq9cyXFHAmyGAMKrpmo8IfyLahxYP2MYOoZUib9+KCyRtKDU1F9msu+vbMWafCXRvkwiFtkTEBx3i4JGWUvb00o4FDS/VBdlOu'
    b'+vI2Kfsgab4vgU3KddU8DYus+6sgtbEAbC52nfK+xs+ABoNkwFpqAICYAIZr2AlqBCY9VbfUd7133nl71k3Yz/3mkFxJ3bWNbr++'
    b'5sygOAnizNvwMY4OodZA4dU2AeRky2Uh2GAoAFboT+++U35aWZkLHZTXrwU3BJJbqt0424Bvd8q98t6qwXlv/0zhRphzQQi9/5Zk'
    b'8Nba6uqqc0n+LRmUCa4JzUv10rs+8DRvrWysu63qyb9xGl8/TgDArs73wbLrVW1Q4sqyFToHdVeUZS5lEBqZuBrzgXxGvY7gxa6a'
    b'KcDJuQsEG9ow6Atq3qDLpXZqoyxdALtXJC+3yUDib6Oll2pKUAmI79ou0GJtZQBEbCuAPrRjufiqJcWTxyXQvJhWI/1Ll8jHfYaR'
    b'0s0z1BPskfJ9aHb4cYcRAdOMTCYioNcBEkjyXp+IhKAJecoIhaDH53AJXD3F8heMDeEkI/LBo3pPl0vY20EylpLf5RCdECghkQ5E'
    b'lYl8xSMDRmFWwuJCe5THyBWnCMjg2QcbMvumcr7qB8ora52Ji3EgTaA75pnnaDaKA3m4KgK660MkNF/LO3UYdnQsTBowSiNoT8df'
    b'jTfGY1xWKOTm7GYDiu1zA7zjtxkmJp651thWbEQ6qgoE6HI2QJrjNoeOHEL3KFcyeQFYouJW5TsDq8hMWfRY2ngAsqV1Kpb4peJp'
    b'vFlIhpXVZTKXLwrGZWcqZd4JgQpgjNQ0BKa4JO5lGN4Yqhq5dQgXGUn2YgQHus1UNDFGY0R0kap4lzBMPt1b05MH+HLx5fPi6W1i'
    b'orri+LaUYfrk4fTeI3ItC2psePr4SXF4Unz5yLOajyYTyE4woBF80gyTBvzXxUP+rcwxH+OgEcgdAzTHdTWPy48eAiFAGNfkj0vW'
    b'8nIV9OfE/OTC+/SPbNV1RmQrHOGr2wGnwPxYASS1VwbOhncunFtebo4hWH6gimT1IOLUYbAY4J4FcsorqjeMBGIgVWaTHwG9KVJH'
    b'fpXYUNtp0ujuM36qy9E5xqsjNejTGECbW3JxOuccU9l73mG4Vgfw/Gko1/yTBvWZpDBa9hcyr+fGBVV2XhWjVLwOffVjT/Xbydk/'
    b'3FYkCn3j29VNqeCH25Dpu3BBo9JfGEiIsP/vJ4mVNTz+q3ywDfee9SYwHq856wiV5lLbS5TMdqVUpdONXP08XGmVQo9Ow8xQTa94'
    b'GcBe/cVfV//r7INYlgPi8vKSGhQr/RtkkG+N7wD54eSiX9ZfRwX3IMu3BRxrY0a4QZ9HIRpffaXlQ0E28/26xO3tTUsNs5ZrYeZZ'
    b'W5PzgztKaLgwi7qgKtQZfPMdeZDJsV0TmUpMHPz7kzd+BFBLAwQUAAAACAAAACFc++uo5TQkAACTXgAADQAAAHByb2R1Y3Rpb24u'
    b'anONfGuTI0V26Hd+RVLEuqVRtbpeenW3NAEYdieWAYIhbtjuUBDVValW7UgqUVXqlsATMbsMxOwCAayZZVjP4CEMd+GaCLdheDiM'
    b'v9j/ZD+21P/hnnMys15SD2ws01n5OHny5HlnpnYusdXvvlp9d4/+3H94/tuHbPX2vdVHp3X8e/7RXbZ6cO/8j7dX9++y8w/uQR1b'
    b'3b63unVv+Zd3sMfyd3eX//er1d3PVh+9z5Z/+WT13Slb3Xpw/sb98zv3lm9/VmeXdh6rVKqs22OvP8aYNos5i5Mo8BJt7zGo8MJJ'
    b'nLDp0I15zLrsQDv74fb53Tts+fa/nX9yV9OZtvruy9WDW1havvH7s9PfUt33XwDSVPr4h7OHN8++vgkL0Pp7KUR/FrlJEE4QZsMw'
    b'dNZsqH8a+E+7YeR6x1PO/RemOICwMHVmQUedmfleI3cikVz96QMgCuH03e3lv/w+P/OAu8ks4r/mC9H3KTeK+OiVl/l4yiNqesXE'
    b'kVfd+StXJr/hHs76yosRj2NoW2+5hrhh9dMLb8RfeTkY8w3TPece8pGYcHl6uvwX2Me7XyzfI7qtvr23fOdmutN37iwffL6h/q13'
    b'Vf88L5yd3spPNw59PnreHRMhXmd+ssu0s69PVw/uICt89RDGRwOoW35yb/nuZ+fvfbV8cHv1h8/O//ADtIxHU2i6+tyLGruRJ/4o'
    b'SDKQkTvxwzGCePsL5LVPbgHzweB4ESd8DJvq4ZTf3Dp/61usTXCfBwH3oXb1w7fnH39YAB6MpxnoMXcn0O38vd+fff/g7PSPiBL3'
    b'A6pcffbB6s7HojKJOF9f1yiYcDfCrsDgd++c//mds+9v0mQw284Oe9GN3NGIj9g0CuXmseucT2PGj3m0YLNJkDBYHEuGHKZwjzlA'
    b'PAKKjnz8C72xIQZsmR+5J1g3RZarA/jBbCIAYstV1xsCLiBVKFKpDIlZYaGVub7QXyOZO2g6tXltcaneNHSr42zPL9Utp4UVjrH9'
    b'2qV6x6S9TWGEwSRBWnlhGPkxQhCl+tidVqb4Laep1Ov1aZWqJ93epJ6EzwZz7lfMarX+G4BS0XQtLTKtmp9l4HpiQ6iOsUMQ/t0D'
    b'7QnTsGzbhoFPGIdmw6KS2YY6B0t2p2E0Ha2vy1HHQTjiCY6zG7bptLGPZZrcblJvw2raAyx1jLZ52MnGARfxEQ0zHbvRokk8q2Mf'
    b'EoCm7Tg0XYt3HNfLhiXcpVGWBR2or+lYh2IymLTjWDTKOfQ8Nxvlu9F1WloTlmFSX8N0LULWtFSdYzacZh7F4GgiZnOMlttyCTPb'
    b'6TQESQaNdtOg2Trc5jCOht0QJE45ZRqOFhWxezobBKMRCUt4nevsJPCTYdespjsQcdAhE7a1j4OOaDAyQlfbqomSBFStbWkEC1vw'
    b'L34LqFgjSlndtpgIWqgADTu9LYHmjSKyJ0HEFbJeOAojXeKo8zmISlfTLkAWhfJnYDsJJzyPKc3xKETZVo1mrm1dhPJhOBeCpp/o'
    b'vj7UQTXxKHBHGaKC2w+ScKrHgc91PvF17h/xPvA+ycCBGtPX2d9157UT/e+7i5qv/0P3tdpwr7hc2s6DA5zxH/r6wd+lf/+e/s7p'
    b'b1/HyXCOak0OZ2pksaf4+5qE8BqMFChuHKomLQ+l5cNQtbDqRkIls0MOlMJOSK3oQkpNXRDohG+iTgTasFtxEx2kdxp3LYO025NR'
    b'5C7qgygcV14f8clRMtyl9ht65RU9qHZ7r6crETO43eDSVTcZ1l+8csnaob57aRdJ6AOYZVGLRD8vjCtuVX9NfcegztxqXw26UVUl'
    b'0P8vo/YGIjJgHFhszA55csK5UOvJSQiNo2E4oyVKRRsOqFHqVO4zL4i82ciNWCwMSP2xIvpIh8q8qh+KEkyTYiC6eFEYx90pLF1y'
    b'XzzX40W/W1Dbe3KpaAsuxfNavNi7UQQzCrtuPZj4fP7CoOLWI+7PPF6pTPVXgao0R2Va3ReFV6uXp7uvVkuIDIOfAaG3GUKe5Q91'
    b'yRYHRj8t2v1qTfCmezAK+/qh/HcY9HUX/826msVR6W6TxiHWhr2tNxq0x/U2dD8gTi3V5qHo9bac3k1rrcI0FyiMUSI1Rjx0fdBD'
    b'TxwaXsO3tDWV4c11L7dpwp7vlfUfMsuIM29OGm2OWstbUHmB5airmfVmpq9p0kfoYA+8l3CmUEzmerLQkyAZcamR3RGYpa4WJ26U'
    b'XIQyyG4RaZ0BNbtiaLerwYd2OZnXnN1kvu2sreiIeSMX+FcbTbbdySRMyIfXevtTED7md7WrYqFMrJE9l35WkkWtBQqf/QoU98Qv'
    b'2qVU24dT1wsSoFG92S6Yhp3ez6CmVW9k1FQwYWQCAs9oWELDaFRCo7AJVuINwwgriQ5Q34N2pGxta38Hu/T2d46Ku6I0YgR27WBr'
    b'Pz7Ok2YsHEANfCB+8lQIUxvMYO2OxeyOAaiCY9TVgvGRxlzQn9sjjA262vKf/gPCJ+nur279B/iw4PDXU///3oPl2/8McRxEdxDk'
    b'3V395eby8x/Z6l9/XH3y5vmdu2ffPGDLD95nMkATQYLqTtAg5EvDxVts9V9fLL9+gH3+9HD5KbTkIjUGccfZDxAq3ru1+s+7FDt+'
    b'83D5xpvLt29j0Agb7vNB3NsHYoMJYIFPyx66o1BDQm83jV8QmbdbWJDG27LwY8iDo2ECXw58AQT+S3cWx+DjPzWagVpN/L/lxwGx'
    b'VVezcfd2xCS9feHf/zJy/YBPEjVpBCLBt4+gFqDFYF4Z/rNN2w8S7HY64I8hHGoLB4OYw+ygOrRix5btdvhgraNZ6tYccJ8fEl5F'
    b'fHr7WHBHZfwGI/B1to9G4clG/MwWOJeenCRj/5b1k5gYLXBVD8sjDUKtiApU0HZtKf91a5+PRsE0FtLkNNpClCzwdlmENRZyKdSA'
    b'l68kahaNKk8U1lNFTSVNLZjXayAMAJHa2VEU+BRLCVeZ0S4xjDbIoAYqetZRasZTjKWwtx/E3tCNjjAHQTwQCwM7CKMKKG/grW3b'
    b'2Jvvd1tt+FPrWu2qkMH6dBYPK6nN2AbLYJADZFKpTxGH0wRK6/VmQ9/KKA1xwZaybGqaRRcA7C32uyb+gWmcTdMAKqBCcZpW26LS'
    b'z5xG6A4iSRfAmIZuWm0dLRv9VWWnpUMIQ2XbMLOy7eim2aJyw+hkZRv7G1Rutp203LJhrNEQ5aYty3LfyqsipPR0szPhqmp6M78e'
    b'yyTGAMHMWAPlvwrLVGzGfhKkWW9V9XyvJ3x/0BpAXGjpW5k+FUy0HYO3Ni3sFqtIPYye2gHBQDdEFGxVaKhCSxU6/T4YyM3GXHhg'
    b'OcL8HENuZ4b8iY7nY0YotW8QLVPcXIplzDqqpa3q3g0lQS8PI85Z5AYxeJrjcDZJKMfggquq0hKYjIDGacA9vhWDYfZ4cIy9YC3H'
    b'fBFG9fK2YhjkADlN3Wp39E4T9l/XMOzVwEuFNtswQFyg2ezAv4Zdbm+odssy9Y6jd1RrTmYEIee0CY2GrTdbFtA3a1lQi9nRG51+'
    b'tYwc+iEwZ1Nv63ZT1yj8T6GXF9JBWdEdWBCg1WjrawMyTdEwbNAUzXYTFYVpbVYUpq03TFIUzTaWUIIbZttqHyJz2hvQkEOdDlCs'
    b'qTdskra2LOPwVvtw4HVwuCV5W/TGCSzsDWsQZezdcXnTH4je1VSXvjDl6F5HCajOMVA7lloznsq81aszPkNWgeoI2twJcAgLxi5o'
    b'zjF3MVE5Rhvkz6JcCmsjbzTtjqCCjtRsOrqGmRS5+djYtC5sBGYCKsCGmI7eNNY3Y51sTbuBpDKNNlICPpoN+kBStH3uDlog+nWn'
    b'mlmqvF8Ve+4EfTMZ9hICoPSMDgFrCmC5D7E7opfcHaftW5wSSE3u27ypUbCwRf5dRv+XA84OwZyhWE0waTfA5BlJ4Tg8lpk/CCJh'
    b'X0LamtSKeZjx8PlmOQTbgLRGorVASjqIlyKZFEbiJLQATViB3tA1kUbLtbfMje1r4iiEzmrAgKLQUbxvAxIOiOpCd2ykeIZHqRlV'
    b'Qr59fWtpgAPWyum04T8dlobrKiDuoPFq6jaJb7OltxuPAFja9BHE7LDrggAt2MyObpOaapp6q10iYANUg6M7qK70hoFMkCHyWCGy'
    b'pK5N3WmhTYVyyyiUwbmSH1az+AG9kJM8xzU5R8nN2FXQDvSsA0Yapsdd3qShCjsEotUqqMvXqN5p6p01dQkRKmKBkVvJRuUYeI3r'
    b'iNEk7Rt62ynRDBT7z6UZMguZCSQHfLSc4ocjVKhnuI0B6cDGBaLsucfgSKAwp6At3QJtYxAw0PGAiCPLDWQYWUbmEfqCt1x/AHra'
    b'WZff9HQGxDUBNwEF12XeLHFP3AVKdsRHsCaIWV0ISEYBhNYs9iJ+Qj2HHBNb7DUIPOONcmzZyIQgIhbqRyBBo2hSocEkTunI/19o'
    b'pOwG2KhWC01Uc7OFgj1pNYWF6uRKVkfoTKfTcD0ktNG4yCKTBNuNTZbXtmg7LR00sf2TMg6yZ8F/yNek8lMuEnyPbVbHUu1GaixE'
    b'K7SgVhGtqSUpuMS4FfPuQX+PXDuk0KRr7E3AD3fgT62W+mxud7IDdZesNFtoGns0WqB70O7UJpfApgK2Zq1dbxSyhS07q5IJQ+WF'
    b'XayFkDtSdqWp0Hq3DgfcRPI3GyUuLO9CG7QI0hr0tgVa3HLgv5axQTPP9XnNTomMmrek4i/EMeKwmpxIWWgCQUeSGBltWSYfxeID'
    b'9LLtddF51vU4ZjqH4XTKI11ICUFmx0EcHIIfnAzBiz4akuEL0VOJgnE9t43guoKDe3CAkQYumdSqCSsqfLRM9WE01EdfZ2Bur+NY'
    b'kDFw8zrI8KZdLDdU2VLl9WgG+VvCaJPPi/83M5YVLgRhirlBUQBFhtOnf4WLZjmOLU52Oq5ngWuXqrQ8EFsBMeRgIwWGQEzf8hw6'
    b'TGo3OgOXKxRojDhH69h02HXoeVx4hE5pIqAUmD6kFK0eDEThAzhLfkA3+UERqdnwMCJFzxamhpWYZUUUgJgF+2Z7LwAhkzI274Jn'
    b'V6sEv2hUL7X0Rdd2aiQxFOBXgh2obu+VjRM58+AKBL+wu92ucRnP6bzWoa/twuwQlbZbyMZpxPNsFE6SbUrKe0PMECTudR4zLrPt'
    b'CTAWgx7Cx/LDE8Ar4u744mhHEsoGFMBoSHsOehPUG/reDkgBxOpUbqBE2MInxzK4iVR20LNwRB8bnd+2LDco8JDW3zJtcADokK/t'
    b'Ng/bSNQ1BwN8KPCI2gQIXF0b1KyaoC3KDQM2EfAQYtl2PdcrBgNiL4gQXXZwYOgGZRya+jaobtzrDtQI9ECpYhPaSMxF/ISyQJBa'
    b'D6qSyJ3EwAjjrkZFdGwr20CBbavjVFN1gv1xtS3eRs0BRjdfzc0BKRTEXKiUCxwSlcQ2gdwYCzjoyrZQ/rVCnhMp6zqdlt/MxE2N'
    b'tcE3sNDxgN1wKAyUt1JIfDodb2CsD2o6HeF7w2RtPGyHQflcpziv9du+vz4Ww84mBnjgnqATC+Ze5FEZpk/f+lSM9Qy/vUlJa/s7'
    b'8fFRT52xq8MT6iDO30XTjewSh8gfw44XrhPsPYY3GVBeKTmgMy+ZQ5/JDM+OXfB3jsXZ3CjmOgYoCwxI0ookGINTI7rvSTh0rwfq'
    b'tk1oDzHa7DIDYI14RNcMoDwBznBHT+OEoiKI4xnPfUfcC495BOKaTjVwZ6NEfaZzhaG4AHMAWv4AVb03i+IQUQK2ZkZfgIr8dEnD'
    b'IAbnbYEdoBHCqkDcS8AvwvwZPMWTSIzdYCLWa6gZIw5hMih8/yWXTi1hkbE35P5slK+KOGbpYeizbjDKIy324ojjSmI+ApWEyPYE'
    b'8esAOlpck9UV1V7NBk5ndNdDtejs2B3NuLhphVCzMXU8Ynga9BwnmlK/PXlvJT39iYFtpumVkrGkvx96M4z06wDwmREF/U8trvgV'
    b'bRqF/oxGbmOeWjFfMGCVx8Xgf/xHuRLfTYCWSR00q7+oSv7cy6YpdoBJQU/MuJbvEUCUHP3q5avPQevWvh8c5xQNpoLxwKBQGSfu'
    b'EdcYQt6mrexqgT/im/ttg0MuQfT246k7KcQRU3EElT82Yf/zPXvplzZ76VcgetC/tz+0ZAe2vP/j6v4P+ztQs79DEIszEpu5sC3x'
    b'JmSSWazOb+RXbz8AQIFEjBaUdu0J1aKQENPFIE6jvNcGnLg9CRNFDllVnAVkwfc5wqDhChb9u8XUqanSG7W1TSA6xsXzJkmQs2++'
    b'XT3AC31fnH1zS0No8rofXR6qTNwxSHRAfLtVXiSfYhY0wBMzSYatGg5AE0Br3qqmKg7riuiWkQS5SWDVSNPDWZLg1YTFFGggPrRc'
    b'zylYHTdaZBSTQ+Uu0CoFxbqCWXt//dN3EiV2dnpz+d7HdI/ykw/2dwT0C6ZU8EG74uGEC+6v31t9err6z7ts9f0XeOyG+6tgEGXz'
    b'ZKe7gb3l6enqrXfZvpD4jH7YChTL324kotP+E71DqhUqAUmNLeJ8UpT+96P9HdEnJfXWFpFazIXHVIjTTywP/HueX+DD27Cs848/'
    b'zFa2kd+29l3hu6ULBmsJek8Chg8vHHN5hFuWJtgLPlKiPbR752++Ky4isuX/+2L57g9sdff26odPQVLtsnDxVzdKVhE+rAmsUGGN'
    b'8N37680PZfdpxj2zKMJzstXX/yYPSNMD0M+AQ6aP4NksJ7umF4SkAret3vht8XS1uBypqnvpYqSI43EBGDTVLZupV3BcoD91LBHJ'
    b'PYo42YNegUgXryQG2wuqVtjcvLbtrb69d/b9j0xcpQUCvb+6fVcBlbgK4T9/531UJYDU6rObJVWFJ+QpvYfg/BQPxy2rzRqdC8/G'
    b'1VXYj75a3fr33J3n1dufwUfKMd/dWz74XGKo9YTftZE5PDRbPEqXSZiu3ri/+t0pE6sTuB+mOJN71DNAInIQ1UhFGsmxa4OFQ1UY'
    b'vQkrurwLGz0ItdJuUkuvQPSMMcYgcnhAnjJOoZmu764ZDhLcDTwh7zUV5Mj1YyGigu7Lb24xWCbs9NnpH4V4log7dMEfQD2+VStc'
    b'f85ZFLz9tZUnYc5wlKmXaj8yNCTAhyX64N3dzBQpMh0XAx7XK1/JMK0ms2xtk8HIrrSYzDKGpuXkDRBeiSW/akd1VGyCsyhMdgos'
    b'uMEWopoWIn2xXEqJzGlKKY+SXUHalp/ez9Skam6end57lH5Ukp6iLis2MMU0NwyP6EchXYXviacIq/s3KQ4CLXf27Vdnp7fkpZOC'
    b'UOB9lOWneGNFZ9J+nv8z9lz+4UMmruuv9WSrP5+ubj1gq0++WuGDhS/l9RO2SaeefX169s2PCO3s9GNCqfw+QnUkeq0+UZdZUL8X'
    b'VjgKxkHObtBn5n9N1T0gdOG1g5ID0teqddf3nzkGxfsc0JODX1zRvFHgXdd0Jt5ZqMjsMsSAsxivie9SXUXFjkXI4Ho8GmqAmgya'
    b'+MbhZNofDYC6yMEJxFvFm2Oxe0yx3fOz8SGMGoUQFV8DRgGHEqOOKwkfV7ToyK6jPNSFx5NdFcSAo+DfBBNvNPN5XCG41epalEb1'
    b'8qoVROCJN4R4aecSW356b/VfXzGMMgSDLd+7xc7v3gLuYKtbP6zevIubLFwtut8E7u2fvzy/8wAVOvDQbfncpXCBS24bTFukGqHc'
    b'z12Lx151UkTQ91pCtzsLmJe6bqA2aMUjnnJBkcgTvKKW0rgwX4GUj2+mJQ6vFkM3tkZY7KTaaJtZYS/jC/ZSV8sVk+wVd2X14Obq'
    b'k89Xb70DpQ9A7YAiIJG7c2/5/j12/vHds6//OyM6Y7MpkJi/DDIFENU9TPk3DWbXiUep5wAM2aJMRiJLOlKIaVVJ1l4KGwJ8PzzZ'
    b'AHkKax/iCaMuBslUTCH0TsIpPuuJ0vAb5xT5lMe7IltRBQXC3Qi7YcaIGpVIlRIvReAkfCng3FQyj1RM4+zlUjZ7WcpmL5ey2Sun'
    b'bPZKKRuVhiqlbfZKaZsLEiPFJM1eIUmzV07p7K0nZjA1BhqrsonOXGRB5ongtRyxRc6iqrIgm5IZj+OYejSbZB/TYEpWuigZUvKJ'
    b'j3Adj2MaDcbAHxpOW5qDhfUKUtaoaiRMkYlLJSzNxj0VgkPrTmhBdVGbw14ikV3WLSfJ0jvbArd64Mf1QRg9A4F+pRL4uojLadSB'
    b'Uh6y6xT29iDoV/siC/k69AaxnyXD3VJHqsSeNzK1jff5hiEeh+JSZsBlPh9g7CpOUokVgOfcaMyA60cLXA29jqKok64v+eKlFV4r'
    b'99lhmAxLd+VxMC5VIG9mS6VmPnfH05FI94mu9QGIcGXa7U0FxlWdlRoeVy39uriaVpHUT5el5gKoaoI6zAf6rJLCooEILe2Rqtlp'
    b'NWfY0nRk7kEhObjX+QI3RWqcl35pv3LtmeevvfBSXXYUCF/Bq/eVAfYc1GkIcBb8zWYArz5nkYigfXwRl77wO1A7KNpyPCxqLoAk'
    b'4wWERU/owJXHbMbX+FIUXBGtVlGP8tIJ1JD8FLLuInwp7OiLB6IfUuLt9MvV2/fFBNmTQppC9FXA6atak+O0MsXz/D9XAgBTbx1s'
    b'Cgb6W/ojduIAQPQv1+nlH8yuaeVXEu5hLJKyxDm5jcNvJXp18baFdtBIARQdCvIi0Q0TFgogStD7Si0KjSBrewipRFEJAimKRvbT'
    b'U/CI1x1d4XtrNXoMeyDA9YGY6BGRf023wMnFBjeaGRAlZL6wfFws3XJMlP3hc+wvAnt8UyweGWe+eLY90pApz42jhiANLXXh3/yN'
    b'MmaZeV43AaB0rmGusvR4kvKXykurpwlkORt9pGlqZSHFX6AveNoiuwzMJ30Zats8OjW4qqtEelNnMqxZVzKgxUu+wvXiA1SeQAV0'
    b'xSobQcmeyrUseJToIIZJuv7Mt4de/eLbTRCpWJCqaL4vq6fQKsr6n++BSSiJqP3vR0gZTcvsEs5WOJVAsydBV9laa9omIFB7yueP'
    b'FxBJ7xn8mvOpuNIqktbgQqhLrhBfeteZm2TvbRFPHZ/pTtjQHQ3wEo+6hOBKOqrzbHUl2J0EY/HCPBzILkC8J1VtXHk9nh3SQ2KM'
    b'98H0pTaYxFD1I344dL3r5EQjGWhr2AUdRHNeoDHhChg8fe3ay3i6GhBKCEebgSIBhYJXhUE2MnwDQN+deGujMgyl66NYNT+a0AEJ'
    b'QlxwEtDU6H1pBYwz6RP/S2X150Ck0b5WJkEGT7j6N3LHQ4WzsidHo7yZSPgU1WKq1LFCnTeo9WJdnQJ0tBmpaCM6AXK2zN/muViQ'
    b'KNevKqCAqD2ZgIwdgu2qaJT3UaNBsWIXkCdBEOoP/iu4yRcNKQUw6mcI8BAAGD9HTUKk1yVVtLr/I6rZB3dWf7mJKAu3mxpySRRN'
    b'ZgVEpkDD7pjy+PND/LEFXKg8tpY+ddH2UgoaTAWhUkDOS9aD3Sx3oZzZUeFEL0Nj6+LzlTc/Vecr+fVt4SqytT9ifHY+I54koRUT'
    b'JzUI42cNLBzsbMzSpMkQddSheGnfwF2S8VQ3DVU2ZmJyYx8Xe4cBhyTSukmT4Y4K8DIDlwtiwO0pxijF/SS8+lkkTt/pTYNCVxEH'
    b'5vqKiuJ1kpi/up7x4K+mDADlkn6XQR8w4hNaLU1/YF19UgWF4l/DV4cVW9cMrbrGnQQP39MVIMmTlit/i4ZIwAr8nAintl4eKlVT'
    b'WykPlvLQFDYDaezwL4nJFLSGQIlOoTbRTJwM9TX9YnDPPnnlOQL34pPXrglwf735obZxC6RyKMDTCocnsGC8cOMm1/DMRc1FBzDg'
    b'96JpFkcopX5pwDYEjIfhyCc8Nh5aFZ0CeXRELCsmu1xP6wruCndj+k2WbASIhcSPYitYS86d/j9Xrl154fm6PMGKD9Jt7NclqA3b'
    b'mTsyy7Z0TCml/MSXWZHPxPQonDJ+zW1RlSgx5RN85rBxjyWKhU1BeoIwo+Re8Ssp7gRr89ZmqPcp8ZrhKtztPKr9WkXSALZfulsZ'
    b'TXCSjDtkaho3ju2y0sWkzXKujvfKiKQNckGF1eB1IuKlX4msTaqENoVWJSMsOOQ4x0IAjAKofACYRWGFUxsMw47B7aGkEfKU2ENw'
    b'oJ8NIPjileMq4C439jj9tRKrWoXyc5im5JIbtOvh9q9fWhPBnGqbcXCeAE2ZmRIn6riSKMW4Cux5zKO8FySGhxAvRSLfrSCplEAJ'
    b'49LAUXgCY+iC5DiY4CMyBaqKF5mOhmmrOy+0KjB4YUm+Nsnl5ApzpL/+kqJG52nHOvtNYaekUVknMRihDXOoG2kgqGmaVk2JWS2r'
    b'Vmlup1OKWLf2m+olK30frnoviOqw1h7R4zKzjO3K8Ta+Fb1ktnYq2EZfsHmmWR7tjX36ZRuFH8iF0LlXAbE82mj4s8ESexhdm4Py'
    b'1GqL3I/d1CpQjw/br2oIb1g3tbw85H8hAvVTxr2Fc7z+VrXkOPqaLnYj+wWdjb4g0J2SXEVbKzmzX7iVpdhVEBi3igaXDLEmnJzz'
    b'O3eXXz5kuQNZiurOvvnxEYdjGO+L+H35fhq/78lpyL3GtDjmyCt4DsbH02SB3rB0TCRzlLsLD7kwItcv4qBePf70MBj5YBWR9dfk'
    b'sqhhcFz+ZpsX4XMMebkNKB8c51JC0LcQGIgDa1KrGquBGU8tOD5dVj4B3T5Bt6AAp2yKovomY7TBDl1ogiRg5foUPR6wNGuq6xHr'
    b'plNxfGsBeguUdfKIrof0JEOgeTE8cJkzAqx7fHlHb4OPpwZKbMruYv0Ck1TNmTe0dtl5FGBbxkBmKlQuq0huNK+FWTT217f+qA55'
    b'1Ri5Xf2i0NOuuFPcrAqsXJeL0EX2OFWI2E0J9YZc1boxLaSsxCWXtVgLa/u4QcppylmqeARWuLJmnCR7HGNSqgKxg85c0ETxButM'
    b'cefmHX/+WkUbJsl0d2fn5OSkfmLXw+hoxzIMA68o4I+quUcpgXJ5lIPrfKGTLe9jJuWFQ7ybXweAUcDjikCkChMXFSQOUiIjTjHL'
    b'P4/CZSroRn6N4sch0MIhXXF9DYttM6fJLmW21dRTQ2rowmkuxt90YN+VwDZ4zYV8Gb2u7bKDuqHX8WE8qaURbMCo2wPC4AFhMtT0'
    b'1/1d7aoNfCWhUg9w1oeWZWm6eNm9qz1htWzHwd8cy7/11nbr7fRshSYURzKbwBPya2A7XnuAbwxKYM20wndjYKzIXWi7ms0c7UaR'
    b'JKnnoJhOeA5TuoZz0EADn7ZIAx9ULzm2Llc7lcFJPzVYFWn+lLVaW5b87S9Ymui5KwfQD9XhIc6mX6HLVtx2vUPuajq+qd8Vodva'
    b'6uutdJkp9qkHOy38wJT80cmQeAvxE0/6ATtvLjE7CPr4Zsdb5L7Nvh7tBqDrS9TZNi/b9eauVW8KBKekky5rTwwGh06bXrs0m7w5'
    b'cLUbJT9R2QJCgj4AB+gkGvIasIsaeFqf1GTwkI8E1X4o2LAwpc8IDsDLbQi0lp0T1EKbbDON2qDr8pPP8wezc3zmgwkQLJgqiaFE'
    b'f1588zDvUZplvl83DBNU9hw8tWfmU9jcSRK4I/DXQE/PU/fN3oBIZkvklihk5BRC7cu2NBArfAOi0pSoajIoZELwlOPtb8lJAJfq'
    b'MyxvQMIbhmHMXxSjS2o/wZ8vEafomBqC5eZO33/BHMr92jCZCZMYeSE9isLZND0QFXD66mzpsgIMnvO2KBYFnC6xiKEEqPC7kTGd'
    b'ZMoOB+KQXnar1QCr3ClWYRxYOBi0fn6WBvwCMAb8xTRCLG4SZCNfjDia2Er+MF1H+OqSBKa0ajV5ei4uM9RyoT4CFPukOEreQgA3'
    b'2d9N0VBH3LKCPmgaXZiUXQmJPvChSjDazQHX2WSXMMnF1LvisPuGmrd4KUKd769jqIz6bBIPg0Eajmcef9Hhh5ipWU0HTcPCLQdx'
    b'sJTjJKCUSFLn7noI6hU5Fa8d0O/SFq6uPJ7yZv6qSK8r0l7iVshl1gZes3PnIup6CIVfG++UyDe08vzNWEendA5WFN3ygVXO4Jfu'
    b'Mu0wS+RPcpXrk80mAwh84yH3iyeKcrqcE5F7TbTNpjwibYfB7iQ8qQAFLhXfDW2YqnCrKUfp9MRTAaisYaVyrsXEcOlYVI2Og/EM'
    b'H+j5V+MLrwyV3zhtPHyUBpEDfmiNMrBA3LXFssJzqzUCQaBFgKQky+tO4A+q21DFG2/l+1ApV6pzBkyny0NjKK7d7Xo9u91VjExz'
    b'Zz5ossUjFmWw86dnKtWXS4sWcwo5sckqc/eWiNmFAGZQaUKlwn4am7IV2UsnUKDXzgpYutCUIdTvaB/QBOkvG+q0IRs4SRzV5XVB'
    b'Rml1EapEcaxK+bhwSJEelWfUS9e8b+Aa84Qs3AUr4a22cG3J6ULTwakBKF0sK5+6iKu1uYVuXEMezJpo7q0J2Pp9vEfKbXo1dyMm'
    b'RHOp2vM4le7h/dR1vsJVvmwnLnzXuOkSJqGdWevnxOvT17MbeWD+blSx7/8HUEsDBBQAAAAIAAAAIVy9SAhCIRYAAOZQAAAKAAAA'
    b'c3R5bGVzLmNzc608a4/jOHLf51co02igPZE8eluWsYdLLkBwCPYQ5L5csNgPlES1tSNLjiT3Yxv+76kiKYmk6EffHRY7bdFUsVis'
    b'dxWddm07WB9fLCtv67Zz+nxPDzS1CtL92MGo4xzJkXap9eBGbuJ541hDaxzLPM8r+FhHqp4WMAhDxN/ywbpqANiDHwZeGPKhw2ng'
    b'0zZ+FMR8rGp+wAgty6gs+Uh/yoYaXyVBFuRiWlEdYCQhW5IJRPJ30sBQHNO4JHzopWprOsBgBvNGcGXVIbCyzMJE4PvcUaq/e2ib'
    b'NrW+/vnff7b+u6Zv1s/w/NW2vv6J9DkpKjIO/Klt+rYmvW3hG/2R5FQAPQ0D7frUymtyOD75/vHNDtf+y6u9iY9vK5xUtg1gF0au'
    b'5cHQd28dWX9u4CX761/aobX+Spre+q//+Wp//ZnUz6fG+s922Fc5PP/b8VhT66//IUasv1BApYfpTk+7im2UnWFqvZDuiRGVLZiR'
    b'/Mdz156aYvyGHemEjNO/N8Oe9hWg3bQN7OT85Zv1kbVvTl/9XjXPadZ2Be0cGDl/ydri3fo4kO65alJ3Zx2qxnmtimGf+ol7fNvJ'
    b'y3VIsxooDX9pMzzRuq6OPbXIYHnuo+Xa3XNGnqLQDkN769lrL1zZQwc7OpIO5gORHleAktPRIyWDLSMPiACp28buaU3zwa6a4wn4'
    b'mBG3avZAkEGfQqyPoT3le4fkQ9U26YE01fFUE3zYWc4rzX5UgzOQo7Ovnvc1/D84nKASTiNQ64N/JdbaWfmp6+H52FZ4mOO0tKh6'
    b'ktW0EEhMz/A+f6FpB4fUdftKi10LjFQN7+k6TM5fiL7EQN8Gp6B52zGUUzyr85e0bPNTD1zfVwDX+mhPAxM64DwLeLQqxJmjpKz+'
    b'pToc224gzbAT85y2LHsQl+AIZ/vLvioK2vxqfQCax5q8szXml85f9p699+19YB/tsno+dXRmhflL6+MVGMbJOkp+pD8oPeIGAdOU'
    b'06BC6klc8hDmQbxJdny3r/tqgG2te/izp6RARhTcBwQ9pN60rwff9begQWSGQ37a2J5re4m93sYrAahqGhCwddmRA2DM2RUY98kD'
    b'DQQSmpM6f/JcYEnH8q1vgmJCller1Y7vESSKkZachlYGDDSAL/cUOSaNQxCCkXwlKJEdAVaCdwd66NOcInfsfjv1Q1W+A3vBI3As'
    b'0yBORodX0Em7Z3JM/RgPZI2EhMV/zCfCcXAuQcZ3PTj7HaOjwwDDKb525LgDtQhT2BhKtbN2o4gedlwHVL/TlCstbwMkAbUUgdby'
    b'gS9WMh7V4XkkYIA7Fbtmn9vsNzhe0LVDihsjVbMrqxqWTEEDvIMGremTt7KyDl9paN8/uSural5oNzytt6GyTj90bfPMBRpEk5M2'
    b'cs/zjEz9cuO6goMkfgeIB0CjIS8zASXKAT+WKaxEh3zPKMcJkLD9b3D7Cd/+CIQYwVw9WjF8bIFdUGo7ihrnhbL1EvNBHUlR4Am5'
    b'FpJV3hU3iyvpzDycIhMi2rg7prD4euxta+3FvbyPdN++oERMA7+QriIO6CRUcj8dyTP9ddQ/szVRIKSkHJD3x41+/TpvkmQgomDn'
    b'd0JoHW9mFWTOqgGdM4qTK0uwdHh8F2XbHVLGO38DdpF3Nn3NdmdR0lMZQcOOJpwXkL3Vjtm7PSnaV6C7g+oT5ch6CL0so2FYAGyA'
    b'64DF6Km9ruEInQJdJ00ws7rNf+y4hMTzrvGjUGRoDU99GrmPlzauoOJaW4aGnyV5ud0CGkKNSUoniV/25/VLRV8d1JkVSs5FRqVN'
    b'cYcCQudkYkThzYAysP11AIIRoGAAal6EamrvjWbAGdpjOnGkpFQCmGgH7N0oRE+IEUug7629jUE7xaNyGuXfRyPjC7mXgPsek9gE'
    b'JXa7BB4YYIeRBjzaIvBABo6KUAMVmkCZ0Fwf2oKCM5H12kkw5S6RNpgYQzJtnBlw6ZXGNYyPJNvpJi71tsp6o4OygCq5MRrUUIUq'
    b'T7yhfQJN+4COnrYWoQzhBIlTA4/ZNR1bLqzHDowCLX4auhOqH4Ejx+AhcMM4SpTNexGEEJ5A8aHYluDvA3Bk6q6tdcoblDWOO6hy'
    b'U6Z38WzwzEeXxuI+ugyyJhmt7XUPbFdThzs0bTeN56CEmAjygdsY4JJbQSKuNFyZvP41/T9ybuwuMDScvsJTMgdlnu9RXTlJHOpa'
    b'IOxICt9ACuF+vlYQkjTakSmGmJNK0VrMaZA3fiBv4jM6YzvVpd7p1ugSx4qdu7KIWapOYkZzKcmBSSe0R7Q2NvzBtY5Lq6iypOdt'
    b'/Y1MJnnjwiyg0pwm/GGUV6FBa1oOo4v5f6cK7KQIY9bHroI570424AN5RjU/vSyRNVraGuk4Y2HZbmgdeU8u7mkSs4B6tLyqAzxX'
    b'w310NxSkx0HuIzqcuupXuprg47pmiKKNn0QL/gAcJIqpIQeJaQIBlwAAIpD54U6FyqecZRjT8hKkPCvjEsK1Byb69KWCACqnij2U'
    b'qM2fTRTXIfyhPx1wXetjPDgP39MVAncYrh2G7+702BR47wBcPzifUFLJbU+UxZDrHgJU1Iws0LPXLDDv7TXo9GHv5KQrkJHb4gTL'
    b'Z1372nM3FDxwiPDgW4W6SBnSzQkEz3ML+mw/gM2L/MByH+EjAfYkVuI+rj5jR7dLXNUzSxbuD4uLMJUTuDwqEO9xff/pwMDgcoUc'
    b'KRmspm8uWGDVSYl20kaYg/ZwoENX5UyU7Ae+a+Ytqg7KpdhSDpF8Zh8VPT2S6bZSue3KJCqyQu6XOI96bxlXyQblky6Q4rhcMr0X'
    b'rM7VEwmihUwuwz7jzoUmvLD/USFdN0m+V/iZETp3u7iFkvwu6WU/8X3AXlO4RZhtslF7li4N0O+6gOPtNbzQJ4s1AjcK4nBcIyNl'
    b'VOaGNT6USJ50w0U8ZkUa4vG6qkPAfRtBoaop2ysCnYGexvPlQuvNDiMKMDpKW4mXEtXccvM+J+ceNkEcbzP1wAIwR2TaepGTgtyQ'
    b'+EhDPrM+DHmF0YKXhc8c5SPtMAgmYG6cgg6kkmzBc1cVO/zHgT3DCMCC10+HpsfMGWiAJ9eOym5lTU8beJKyKOg5c3XpY0im6hN2'
    b'UKj2u+qNVxNkB8mdVPNAWFJTUjYzl9Tk2NO0pyCAZJgc2NGdw6NAt4dBAEP33p6GtKzeaKEBH/Z3qVjFL4zM8qvBheW6fnDyfVWD'
    b'fWDpW0aFFHlApAg4rSKsE/jeo52IfJsKCA0BojlmUHzJeOW0rk1qsMICBRvin+gOVUVZt68pz/LuJKJe9x6NISpohsAPI91R3PjR'
    b'xGYRjcqQEQ4pxkJBYQ6warJStpCmGQVepLYYy0g3Dt1IMbFcEgQp6DKD8LliX6JY0LXPGFQqGlH3KrbcqfBzPwxj+yHYBGEUr3a/'
    b'gygV9C11PAVTQ6gKXs6BPAM34KQ7QlkSb6MilvTnlonj1TXuy7d1nD+R77ntF9SQUrXhfZkoXkZb5KIwenjIMuKWNI7VExQ+u0QK'
    b's7ueRNtNFswKi2segxZQ0+gsVi+qjntHKVdGlxK5C41rdkiEkuZThNoKhdoSud8HoHd56tEhG6qhlgoeFguMl2Hpldxs7LJQ/dS9'
    b'0Fte4+0snSF5EYyWTTiAIv0a3fbdfdlNBMk47sftqgaBsPDlwqZn9Yh0Y7vsxnTkyPo5Lcbo8QW5HP42pwOFZVNQd6caBBOeex2A'
    b'URncn3oV9JjF46oEPGw9EEl/OiqRcL3HNIJnLBCcDaPHDKMyHwMfFuRb6j87DshBOksJWIH4HdUAb+Eb+NEnqP0+hoQMXY5M6n13'
    b'PI2jDBZxotY7cE7+oxcwYKepf48kX2d2TTQWi8Fs8PDknc8IgYNO1B35Owm3pe0UELhCiLEctH3Z256LGkHPnYW+NwsOW29mFJkh'
    b'mZ0dDwU/T+ZYlG51KEeCJr+sQLOyqvwLyzQ6tCyxjgxDDtYukDmwVvaDTtvFrVkffBD86DD0I2/HH8eobXwsCKj2rgNUfSuYNROL'
    b'xpGWM5iwiINNrIGZ2EaduwmLnCbqXH98xKm/taA/GQknCDkwf1nOMIo498ryJtoBoi1AYFUQrc3SKvLXN7NKwI9zDYh9QrF8ckAR'
    b'2PiPIZcgDvuG5iDg8pT5TqRaHPoCrNyLUr0g75siHxNHKiJyXRik8J7lXB5GwAbh9XeS4ylSEdL7jicBaNphtm8Bi2VcXbkY9I9q'
    b'JLnHbvDGgzlQYuU1h0VLox88leD/1WJidpfO0lZFgVFrp8u937aDd7n6y7VZYwxiIJj1UfUuXE2XJyp2OMcEtfilIANxIHjJ2wN6'
    b'ksKf8x9NLvk22ISRIbGhZagzP1ZyHVsjpe7bdqGU6jG1wWomsqM/Oro0AdkoLwBh+lvps3BYmMhk9S7nZQkVQp8nhX4/DcdfbW2k'
    b'+XXFR079hfSE50d+rqcnIESI6J2rlotVy5ur+onvwjFpiRcSRuHmn7vX8fjEEtuYxpT8czemLVGWhZuFs71DJQxifU/G5e/ziO/J'
    b'v8tKcSN5XuPzHXpDKxVHk4nnOJHm/XVPOzQEYscICPYznHj6mYEryaGq31NZfLQIYoqvPWyYBDKiAwHHxLMpBocdxZtTU2tKkcJ+'
    b'MG0sqSBFb5/JBcWY7PGUdFAgPUWR+Ppqy5KeIZkKH+wQlx0UcyR7XxErAXlSgzNtw5mSpWF6WkpfhBfSFxnpdJdPEeQ4cMNg9DxY'
    b'Je7zyRp5sTkUup3T2PixS3z7IY8JKUteEqNFxQsMPCn2uZSffMY+FkJsf/u4mjtGTGm+z5eAtMLLmElkzR1ICr36fj2MHmVAUw9j'
    b'0pZXt31Rvbq3sH8tHSFtny0emUGLvlQJ9rJWvJVLt8iByeeKLAvrj2KASqOH96hMuiunz/tvn3xbYQN+6j5z7dwLR89XEbVdPcMr'
    b'f4edN6PKFTGmFLeLkXnvy25QmQSSkAvS86WA1yb3FtMk1pxiYrs3Kac7xIEF7kgLJMVGrSsEk+l4yKMioL6KjWhbZqtgmJr6373v'
    b'zBcSf3xT+BhJPSp6lwTJEXNTB4a8Lsi9trD33Z8MS1xuy1JovnCZuN3pStIIuz8QzEyb4gVQuke8BeDw1la58UFPVY1pSDUK4SaU'
    b'guAMUrzXY1z1zjKfTBctM1fcxgkVyDSR9eE4I6gl0Uw+dh7QSI8C5YKPSWcpPcrXmuLnrvhgY3vYx+xH9tqL1L74jf+4mrrhG1qv'
    b'tE1pLhmp6l8v7hNvRqw0NzPcBrDLvwNpL9zYiWvH/udxtsbGPhZCiL6+hDUNhkDGEMn43Vv7/n23JaR7ERfanhUiKJRZTaYBAxlU'
    b'Vc/k9Eyn+oteuGZh19Zg1kcwPJT2OeNyWJXuMsipoUUyXsdP6oJl6sECcvcT7OxyDsQXlQGH50B5c26k7afEHIZrSpD87QnzBXh0'
    b'nbHN9I4eB3/WXRumge9qKhmXUyMJLf+cRoHRTZv9DusorO2pAh8EtPrwjlEmZj2MOlvFylBzlUFPpkVul3sQVp9N5N3zN7ODnrkE'
    b'J6BvGdUMvfbyEdIE/ot4iXV2q1RrylobH/iEAwH0J5+TGbTJ++bbQZz6vGvrGlzQSVFgkZ5YvOstnpbjGchF2+vSP+QFG60QKa5n'
    b'zJn0CS6sqoG97YVd7b4hjFyjjyatHoULMz5hwRzAqfOAr8Lw4A6fiXPU1E8kARN+MPcnU2+mOron8T/m67kUy7H6Uhd66MI43hT6'
    b'XHMtU2lV8KPA181HkrjbjV455N30fhB6URDMK+2rYXT+D1Xfj5+b0yGj3e2uKimE9V3jbQp5pbkMtSm9MjxLC09f5QlsMDlreCzL'
    b'H2YVFJsL3RMGc517XtpY2zKWsYwFr8/Vtq7cM2C13XBD4jxj5RwThtd7biU/KctABXnyEiIJrrR7mpXEhUAtltuQDV2jn7okJeV4'
    b'mCG6oyV20VKrCFvhRb53hzUz9G6b9pLNDBlD5DC641shSCp7GQAYRXdMxG6pCw6+4sN4XhHo6caNG2Xb+Hwv+Ey1y8J1x7rHFOD+'
    b'o7dSkkVMiF2ZyhIiPr/U7T8bC4hVzmNH8pIPMTukN1nLDeVzpYCfbMJz0IjG51upvAgzKUHyuNKrxnM7VcIu36AvjC06E1mPe/SD'
    b'L/RBTgFjonErcAChsUFsQz9yo9zA68uElLS8wa9ZLI8GfdTUoTt1pizrogvPRl2rrJ5zcuQZ04sXzhLW3499H+4cgAdhGISF6uq6'
    b'pUfzYjvbXdE2phJAO2tvZjkQgFM9qH2Ikmkasx3qZPWaEcs8TW6pCIKQvfBueKQE3kITRlwRyseySDFLC36GEzeRlsgN8dIXOoTT'
    b'yOZWMldunWbKyr2dfV/kZWX8L6cS9BS8ITORkeIZTAFIpC0+Hwmae6lrmSVtPtErHBz13lE1R483MPVymoKJuhdTCB5FQRFsVBWd'
    b'eLlHz8omLmUsRjD+JtxEG63+58cBFvuV8Ef29s9fyrYd7vG+7oj39IROUR0WpzYdBRKf3XKQsZguwj/AzjO6UQ1o4p7HeaZuaHGT'
    b'VLs6D4SgHTLeeV23pGBEOEk8Ebs88P/jgRYVeQIzV9KuB3YEpxjTVq24gO/wb/C+xor9iAZaDMoSHHix/2m8UA9fkqY68MXxW/AY'
    b'IWZP+K1VzNSc4eU//qDvrNWot8Y5H2XXHiAyG38YIDZF5f/7xLpGLbQD40xPmsgcr/OXaTtz+/4WN8oxT/kPgcw/YcG7TGFL0j33'
    b'6ZbCfK167IGeh4geTDMopl7jkUGMuG3Cy7jxl1Tclql3c3AoqoKygXKVap83bny+fK/a+VHJnY3X4n3JZ+e3+AHURK7bEhNqr5CZ'
    b'Lbe8i0K0+Kk9uxL91b5jtQuBgVYvCivSx6OXs3SHcgqOVbdrJNLVa2zueXEvUWxRul0Ya5AMVRBXj8UXFzLl22bKefnX+M9oCcG0'
    b'nc29qZOSjERvjNxhetvIcY5Vrhxpd4gupBTUeIhv53IZ73Ji5CxKcXJD/dmcSQdVle+4RXS8zxQFheMqOXci2uK7lwox2iFp5UE5'
    b'RT/RPbygKyL3iq4QHICX1Ocl2T1kTRAMBm5aWcSe7lI4NVsm1MvZcCFbzlXIFYOxrKd7mLJMjFVHtRlLXMg6m2Vn1A7uUblubuk3'
    b'jNWVNFGSX0yOi7vcJqQv3AC8r+TrjfpPlYyxjHpdfgCyMypngKHceJJ53nAVapGBi5a3hkdaGZWDqDLLE/g9ojHbcMHp2fAGrLN6'
    b'40Xrn/M5MmftYoitXAIxHIVBTUzGy1h9ESEJX8tcsNavMhsoNFeXJxM/Vww0NBe5fQPBpTS79hMNkao5MAt/Wa/ovH1JIAMeEghJ'
    b'nzPaU15ASkfPtAjDpThoKeN5cpDM395MC5rucDDk1FzahJ4xNybztYEdJddDzWJcNJLcv5+DV5GJkAN/fjx6okCfMde1R7dOCV4X'
    b'pv9KKO1OE7hCWPQPnNmPnvHoRlOmkwbacOffYGeC2V++YAI8s+qXZkjaePwFnEh9SQ5Nb1kB16j9NYQkcbzo8TB2mjyBK56Rdmda'
    b'LlhINLsQMvFHTsFv9reJ7b9N15vmOEn97TG55ql9w8tS4ETvyUsFkR9mK+QfLTt/+X9QSwECFAAUAAAACAAAACFcAAAAAAIAAAAA'
    b'AAAACQAAAAAAAAAAAAAAgAEAAAAALm5vamVreWxsUEsBAhQAFAAAAAgAAAAhXDxtohmKEQAA/ywAABEAAAAAAAAAAAAAAIABKQAA'
    b'AGFuYWx5c2lzLWNhc2VzLmpzUEsBAhQAFAAAAAgAAAAhXHdW6tjIFgAAtjsAABMAAAAAAAAAAAAAAIAB4hEAAGFuYWx5c2lzLWV4'
    b'cGxhaW4uanNQSwECFAAUAAAACAAAACFcjbkW/NgFAADyEQAADAAAAAAAAAAAAAAAgAHbKAAAYW5hbHlzaXMuY3NzUEsBAhQAFAAA'
    b'AAgAAAAhXCvnHd1zBwAAKBAAAAsAAAAAAAAAAAAAAIAB3S4AAGFuYWx5c2lzLmpzUEsBAhQAFAAAAAgAAAAhXL87CRnLIgAAU3QA'
    b'AAYAAAAAAAAAAAAAAIABeTYAAGFwcC5qc1BLAQIUABQAAAAIAAAAIVy9tgB4mWQAAPhkAAAUAAAAAAAAAAAAAACAAWhZAABhc3Nl'
    b'dHMvc2VvdWx0ZWNoLnBuZ1BLAQIUABQAAAAIAAAAIVw485/ZlAkAAPAcAAAIAAAAAAAAAAAAAACAATO+AABmbG93LmNzc1BLAQIU'
    b'ABQAAAAIAAAAIVxvU5HvaQ4AAEciAAAHAAAAAAAAAAAAAACAAe3HAABmbG93LmpzUEsBAhQAFAAAAAgAAAAhXM1S6o4iDAAAqSkA'
    b'AAoAAAAAAAAAAAAAAIABe9YAAGluZGV4Lmh0bWxQSwECFAAUAAAACAAAACFcX4dftJkEAABWCgAADAAAAAAAAAAAAAAAgAHF4gAA'
    b'aW5mZXJlbmNlLmpzUEsBAhQAFAAAAAgAAAAhXKkCPR5YDAAAnisAAAgAAAAAAAAAAAAAAIABiOcAAGxpbmUuY3NzUEsBAhQAFAAA'
    b'AAgAAAAhXD6j0rX6AwAAbgkAAAwAAAAAAAAAAAAAAIABBvQAAHBhaXItbWFwLmNzc1BLAQIUABQAAAAIAAAAIVzxKuvdJgUAACQO'
    b'AAALAAAAAAAAAAAAAACAASr4AABwYWlyLW1hcC5qc1BLAQIUABQAAAAIAAAAIVyEH+N6rgsAADwtAAAQAAAAAAAAAAAAAACAAXn9'
    b'AABwcmVzZW50YXRpb24uY3NzUEsBAhQAFAAAAAgAAAAhXMsQoZQRDAAApyAAAA8AAAAAAAAAAAAAAIABVQkBAHByZXNlbnRhdGlv'
    b'bi5qc1BLAQIUABQAAAAIAAAAIVz766jlNCQAAJNeAAANAAAAAAAAAAAAAACAAZMVAQBwcm9kdWN0aW9uLmpzUEsBAhQAFAAAAAgA'
    b'AAAhXL1ICEIhFgAA5lAAAAoAAAAAAAAAAAAAAIAB8jkBAHN0eWxlcy5jc3NQSwUGAAAAABIAEgAUBAAAO1ABAAAA'
)

if __name__ == "__main__":
    main()
