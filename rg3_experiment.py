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
    b'/zhVM+OaW5EFD+RY1TUQ/d2lnwFQSwMEFAAAAAgAAAAhXFaT5JO2IQAATW0AAAYAAABhcHAuanOlPW1vHMd53wP0P6w2drJrHU+k'
    b'5MbNMQwhy1ItRJYEMXE/EIdiebfHW+nu9rK7x5cqBFSXMRRLriXHiqmWUiVAiZ1CQBlZsmXUaYH0n+QjefwPfV7mffdIyfYH8Xbm'
    b'mZlnnnnmeZtnxkEQenM/9a5+z/P8UR57eZElrcKfhe9WOsgL7xVvzkvaCNNOW6N+PCjqy3FxuhfjzzfXz7aDpB1q8Dwe5GkGbVaT'
    b'QTtdrV/6+xP/uHD6/MKFSxpmJcmTdGDDvHt24eyF8xom6Q9HRZzlAHW1H0eDhufvf/Sb3a8e7O587Ne8ftxOqHD86Pb4zl0uLLI4'
    b'hqLdJzvjB3f23tvae/wUSnvJII4yBN18sL91Z//fbu5+dc3fMFAe9pKCBsoiwKcPoHs3Ph9f3x7f3xzf2xp/+cn4y23oKF/Pi7gf'
    b'FUkLB/lic//9Z7quyKCik8RtHOj5s/27n4g6Y6AiXiveSdtxjwZrF2Vcsw4Ofn9778NH+x893ntwffzBo/0PnuOEe0OoeufcRbPD'
    b'pB8tx7pHDVPzWgOkzqnz5y0EkqIXEyiigiT99Yc8grf3n5/vfYgDUZ84iXtP9/7r+fiza7oqGkS99TzJGe/dL77x9u88HW/eE0TG'
    b'Ru89hjl74xvb4093zJH7MfIVDQ1lnteOi7hVILUW/b0vr+/9x288pMONZ974+hb0549vPBo/2PZk3aPbAo29jzZF4Xj7m72HMNbW'
    b'9fHzh/t34NeD7f2Pr2MH4/u/3rtxfe/GozrAbmLDDz7xcEJPriNu+59uwbp6zhBmM79ZIzSzuBX1eojk+P7j/a3N8fbnByEHQ9jI'
    b'7d+8BdNC5Pa+xsblEYYwBG0HGgRIsHMNpoiDHNqlnC8MzwhhtYC993ziiJ0ZHOrMDLS/JYktxx3fveapmRKNHu4AK/POM6l6+5YH'
    b'rLF/e3t35xpwwee7/73l7b3/8fjeJnS59/CeNzP+9JYHlbtf3xz/+83xZ7cdLKJWa5RFrXUx7f27d8S0xw82x0+eimWy5vi72/AT'
    b'uU7OETjhs/v792+WpipgiXaf/SsS7o9PzVbv/3b8xS3ipPc/3n0C7d/bGm89UxgCggbrtkAoJO2oiDX3Sp4gVAFplqFFNorV7IpR'
    b'xDAmq+AOT1cRFv7UAb7oiga8HxfNDSmYi9jbbpiLRmKrLpp7dXKrFWdeedQf9oxJMQp6tnUssKdjVHKR4OEoz23kmf4lNI6Y2BMR'
    b'zR57PRvBdFS00n58Llpi+aa1xZke/LWqjWkV0Jua1EoSr4JcwqmgEAVRCV/DOOukWT8atGISeKRpoJyVCkpz1AhQwPpANOwhRG/o'
    b'W7T3Qc6SOkLxBp9SrqEEjvL4TNLjrplcovQsiL3BqNfjrws8D1FEnfPSqMYCey7VjbNoVf4ExEmYdqJeHkNNvBLjetGnw83paFDk'
    b'b65fGqECHsSr3j/E0ZV3omFASrwXF7hYSO7FJuN3SX8ORv0l1snYUDSCVp3RoFWgSo/ZLAiKaBka94Avzkd9QGgl6o3iUKwJIxL3'
    b'oBtlUrSyGJbttG5O2ACZO16g+gmhUV19QXP1WwPTSN6ROSIMNUDqnUoHBXQMTah+Vgj3YpQhzvi5YU5jaVQU6SDoIWvVWGvWvHRw'
    b'qpe0rsA6wCxxjSvmI+fvcw8oz3zRgZgQIrQ+ROQljCrP4+JkAXwE5XHgR1kSTREGqF7xr0ESiYI10Yr2oF3ynLhRIa2Gi9rt0yuA'
    b'7LkEzJpBnAV+C+fnq5mGh5EpHeKfPEAipUuXJT2g7ywe9qJWfKqb9NpZPAjq9fqFpcuAQB0GzJI4DxC+3gcOChaTNnAWLGKTpChy'
    b'1gXqOBgQ74B5GYalsdsJbNJImJ/eVYmlLxSG7x31FmCkwXIgmBatVoQN68OovVBEWRGcgOWZ9sNZu+c8C4wO2Z6tZ6NBXu+AAAoy'
    b'kqd1EhHe3NwcCxzx/YMfQJUQKEalLKFqkiVGJX27SKxYSLDB/FJIuKOQvHJHGSbDGC23iglT+3xx0ZpAzRynZuLfrF9Ok0Hg/8oP'
    b'm+4g3bRIeZUmbpekv+xrzsyzFu5UnvQwS9ujVpEDmzR5FpqDe7ijbU44ipbrFpgkfxxv/skb332++/Sap/Sj3mztuJW2gT1wI0b5'
    b'+qDlH8bteSvNYpYvNRh0mX2GE3JauC2PnCdeqyf5mWQAEpmhw1Bx51+vfeK7sgrXaNr71a88/TmjWgge5n4sDBn6J159enrGm+fP'
    b'epGeXhumA6BpEvWC46HXUBVnkrW4HTDe5e3EaiEADjPnYyiLejfiaoWaWYl7CytnjRVukZ8BHsl0zeuIPwP6U+CfDTEbaE2GUB1U'
    b'8umo1Q0CYVp4CXumXmuRS2CWOAhwRNxeTJrw6RdDH6bodwY+TtWt7XBtAbXNo0eBLRV+GvOcMQdtZZO3VSIR6/h3kZwmnXiyMFGc'
    b'JU4R57eBykmT1CTLIgC0m8pAsVwh7KQYAg93Bs2adj7sYtNj0DVDYVUJ+/6495qHlfyXAGR7w/KmmgIQQsIl7bzeiwfLYJNSTxti'
    b'7/O8m+Yc0NdNcesBlQfeMfgLC2oCCFb2zB6Is7WBRE1ht0JzFNbQhcD/CPZKOwV6LXfQmcGmhIHi6hO0+jPT0zBbqglV1QyJhFft'
    b'3X1V7GKC3Sit9GiIFunFKMnywF5mlDeoH8CiQQmVBdbSDqEF6GRtHa0QUUnLoZJjhiZ9lzRDQ50XBvFBpc+Jnup58k8xSgbsbwEY'
    b'leBCLkYws13oFV00s09nWQq63Pafzr7l7T57DBKRXKIbj/b+oLxCyfZs5RVVGEtO5Vle9hR+QqXOinqcCtSySYJ4F7y1cTsiuivi'
    b'83LzIGTJ7fzdbfBkvN3nO+BLIs7je9+Mv97av7OFTs74zgfjD545E9CLi4jTQA2P5XGg8YCVy41iISxwPVXpCpdeJlgALuok+UEB'
    b'weZZgYIVWXC5KYTYhhKox455KMRYWXhJDvOMAZkI1AHoGhA2P8zRr5lKO1OdtNf2Tl6seyfZvSCiev0R+jDdCFpH4JKRxd5Ns6Je'
    b'9keJQZEhTROlFxXIeQWum2E2EJpgO6BHEaxQpWE9FPybDTKqDUSEqFABoRWQHCDFgWgRSo0V+BPC3j2+IawzsUHS4cmLgBOOSTYK'
    b'IgXkHLViEOy1JeKnCLv46Zy3hH/nYZ4Nb4n60Lo2jrJWd6GVDkGHggtnKiX8ZlFAmPlau/K3rSUVsAxeofTwkdSsG9C1kosnI5ho'
    b'KaNh67jGVwcNk9S87VB29uIGBfKePwQe9cZPtvb+8HjvyZ2/fMUhQG9v54/jG/f+8pUbbaNYBPy6fQtAPtn9n+fj3z0Fy+UuMLe3'
    b'++Ta+A/3gD/2fv8Nxjd2n90Cm0by/IblhAJipoVoI2bhgNETN7D3nbFAYhISNmceTqCaZyFXo7BSGSlnWG935+743jUZITr7FuI2'
    b'/u0OxfhufsjhOGjnToHkyns74+sPRDgLxMruzrXx/d9z5OoaBbvAboShd794YIjIDelCo3csHak314nRUdQ5rIv1b8LOJU7FqOkA'
    b'LIGW4/7myNu0eR1ONxVKkiMlEYqhkY+JdU2gJRQSc7zzAtFi3pUSDbML3idoNGquQQjN3BYW2LvqF0cjl9rukvaRqPYaiirKHih1'
    b'QThMQKvUiendzIEIIms55AJDiwKFbX+L9Bn/njW9FaqgX7MbWq6EpquE6l2AMAr2sstFBWx5Bhpdx66GZcBfZDdqc+IV9HkIMT+s'
    b'29aSRFjC0SxLUMbcEYaWborwLYEaswBQXvMJoIZ/BaBsdpX7o+LyVLtpmsen5IRNy8kmwaxtYOkF7KUtNMjI5yvSVsr+q98timHe'
    b'8HHRD4Bo+KFjqIyynrDFfnHpnO68m8UdZTMATJ234MUoi/o5+QNqaWrWihzSiNepZizPIQ04rGcFAQ7BCvdHzfLnRYNukhdpti7j'
    b'LgsIEshCalDz/Rp0K1psGNuKI5JSlInCLFp1SmT00SnmyCMUUqxRNacApCoVGnnQjrOLgHZQEc6BAS9Kx+YSOT5lJ2vYS3H/A2cO'
    b'syn88C05la8siwAiCQkMQUYyHpbLGFrZngVzbGIk8vxCwMx17Njq6mp99UQ9zZaPHZ+enj4Go2FoT0UqPc+JcOmxQ+3bLl6J12u0'
    b'nTjaBYPbcTusF+FSy64m7HW4D9vZgU0CcExhgBLrbXtvgyu0ZOj1sSnLFj97RWzzB9JHascdmFVDO+pgB4PNVwd5U2iTbollxFRU'
    b'N0MVJd/Y8Ytl7+R5DI92BmazNcSQOAEHOHECjM7jf/t3r3FRzVtHN0RyDEK8cdyb8n50/DVVaLlmwJERGCQtFGNi0GNMCGGnmND9'
    b'KLtCMW9BTs1ZsGsxmAsrf3Wj5vl8GId+yvjRNbJZwIL638/p152b9gkjFo7vP0RDg8+rAnXSFqJdtvvkz3tfPDWO8+RhjoSWh3Sh'
    b'H9YqEBtGRRfxajf8d4BaM9PvvnH87eM/nvFrFCZv4KaJ1sAA3niR5v7R9UATLTzqu10tgdjA2OGE7sSZxdW1xnRtvTFzHKk1U5+u'
    b'Rl0DzyD0G69vcGT2YNgTJwD2xzMvBHv8jWkF/AJovH4ckZ7eMM9GD0WdGvEQ+rQ4pDYieoLe4S8xksW7zmtlaS5cRNBKeRc9wiIF'
    b'r7obZ3V2JMUOSGCbZ7AY3iiHdprvIzASYftkyXK38EDADlOArNNgaKx2OUg5XfNweTHWyawhDEgQSyBZAC6Zm571kp/YG8LVp61R'
    b'kXY6uCsJDORA3ThN8UCEeld5xKMmDO826J5CcN5qN+nFXuAMRkFru1vQ7DyikoM0B+jbfxe5E0c6luhIz3FkUv/oGleIPW5Wm6qP'
    b'dnh9OMq7QfUmwF8GtwtON2M2IK+GLomI/HNmj60ka7G8aK011qCVwqzWWm+sY4HoKqxljRP1HxmDUm/+hp4/LW40HMJCB5NlEjDe'
    b'/cdCJnl/+Uof6MOmxiDZawYSRpzsqP8qQUt+N6Alhja0rzWUQU5C0qI1auqqEyFqFCprEyYMyg+sTVuv+ZimsPnAk/4eC8W93z+Q'
    b'+BlSypkNTgehCPt5/6+ffuQJ4lhy229Imlmn59707s62XzZV2I7hrBs3PCgSfJSprMMPKtCgtDAdwKoW83zu1CgFFVl7VkeUnRNx'
    b'xiyQLMln3xoRCvNCX2DfjEDaKIdPFkjxRrYoHas3TPx09tKiefADKBtpSIuGdaoi0sJ+Lncpk7zsUybs0pen8KIR52gtGsa16j0d'
    b'qBN04B/TvhOHMsIu60b5hdVBYKUN1LCJOtKYVe20ZSz6xlAQ09NAX3i9Dem6Um8bVb1os1lVan8kykkyqwCVhNkwYou0QzgSWNoh'
    b'FbShwDpuZt4zGGDHAK8UtlALvM2REmZ5hAjEGUMo6n3HEZzC89jS6CKzyz4sWJxuuo1B4uCZGMz4BbuY0V1I9zaCmjVo3k3a7Ri3'
    b'zxG5GrOma1sCU1BaeouSkDyPn+MXtULvFPgipuKzuKqn0v4wypIcPdrZv6EOJjkrljOCGv5nyI8Wx+Q58ctKbssCZZHjIuW9pAU+'
    b'krKwPWFiL8o+m2DoRvpLMwgVTWFvMPsKiStULhn7WXV0H4WydTKL2Tts+CP+2MMUKw+aiG+pgDopIvS+EuAhPnoZb28iJ9IZjzqp'
    b'zerirFZWBcYYdsoUjiJKOKvIVw05gY3a8+FsViKKcoUQPRmsr3Y/TSawpXq0RJNSNKECzO1gevOntfrdOMLlpBrhUf78bSiDVU0G'
    b'eZwVl9JVKeYXS6FR6FonTKxw1ERL37Cp3El2CktrSJaexrYr0lBEEglU12X0EURKz58ldKVdUXSl8rZmtJS2190ZvQllchaO8ysl'
    b'u+n6Jn2BQ7OC7yhDjEYpU+hbzAu6g3lhupk7rRKqBmUNZEm5mXkpWqmY+vtbpIfozAz+VcoZSfrhrDOYfWCpRKY+jHYbtGJ0m61E'
    b'JnO74bTM70lCnGAQQIwv/gQORUrhUTNCpIOxSd+NwnJoshw61NPZqLndEIWQalZXkpwmJYAG9bxYB4bN4+JiBqyRFeuBPzU1zNJl'
    b'zIzC1E3z1JiPit0uzIwzseWx3NdgyGfMtaegAja5YDoEU71tOPuqQq+5Ipt2W7W0KukmHVh21eDhyViGASeTsgT/T96vxP7fKTHJ'
    b'Xq+XZHQhlQ7g8Rflad8vM/SB7MynA4exrsG41KA04SWbsQhsitjLdyYZZa5GFmwINZpb4eNQbjeY3eH1Jcmzapy8yNLBsiVjazhI'
    b'zchyFLVOvFKo3KXJ+lb4UFHR6lIWqaVvRbaPsIbEmbVgLDISLMXUx07IeOJ2ToOcuW4lVMeRROh8ErwC1PYrDjA1SIuy7asTrzEN'
    b'Hk8av9ymzHwrfoe8JgY1DG/3MBg9bqMHncYoJ2gZ5drzw1MUoKF0/hTCsI39sObJZCrTF6lpS6wm7vZI1q9yfEzu10nN5LJwVvOs'
    b'6+kkbc0KFPQXOXx6d9ho1n85irP1Bdp0aRb8cNFMXp3zMbHeb/4wnAf93BrlwVV0+WEFFlpZ2us1sNoWrhW8plGweC1VsyzNXDCZ'
    b'zoA22VG2m/eysmzE/JGkxcciAtCNBGDDOh66AsfZu518WMPkDnRv5YQ3q85Id3N2IvU5p5GBb0Euz0zBX3TXGJ0wI+R1RBIDXJN+'
    b'zDvGXvk5xByTbF2OkC1B/s4DACU1KXfYlQbm9mZ6I/kdnaXRliqLjk4WRbZ21GrFwyJvVukuiqM4Cyrg7d1foWbYw5EqhHsSO1Nl'
    b'igtt8lJ7CZek+kCutIVAsxyR/KfMILOzOerOEO1AJqguyiNOFP5SstMEQYCXZLrmCoGKGwoVvomqr9gBxoUR0tnWrTMsQYPMitcs'
    b'GhzctNdomFRbvPt3Nvc3d+im2oNtqckqNP7LCT40/yYKNw7WQIMpwb0vLeFMKwLrdAgYZqmWUxBDoVXa3gJ+4uLK7SwyCA3Nng8j'
    b'eXvB/79PMdIrd6KI8iY9+yy5POMKs1NUGhEtbJK0q6EVeri9M+dugBNLqAm5U9U1gKIdjTvqiDPlCmg710HsRRBXvm8Dow6yO5c1'
    b'A2Rvq8YZ1fuJd9wK/5Dvq4BMQzppG1Y0I2MKZGiJqfty5HZcREmvgppqXYe4oHF/WKxPUZ904w7zKx/u7P7pKd7Zg42yd+Pr/Ttb'
    b'lE9lJ2YC3Kfvm6mXSjDMCjaQB/V8B0sN20mWRxkNxrTDKwFSSxGw5FG+LED+VNvkR+igFdHKS66clOEfWuqDKWKi0k5WFB6w/Ua9'
    b'IpeYMHBpu3RPiDENnmMETQyHqtdRghdu/LNvybgrgYpgj7oRyIijxffeY74hxyq/Vrr4wD00YVEj8PSaNfuaoLycS1franxcYgfF'
    b'sCIPqV3FpV66Gjip3Qq0axpRESE8O0AmMClHS1XaFY/KDia4tk8Qtux4aNkj3Y6yU4IooApZitrgNuEX6Q/+xAuJBowZSRQhRLPL'
    b'PkpzHg+mpN0Ymx0Q1bIHf/C2I9auiY7Klmk/XYlPQQdB2umAPLdukriy2TqiENmBrtA4C+po7XDJMck0o6Ato4KmjYvAq25Rsy7t'
    b'/CpFaN+doeShC+K+GKo90oS2Lc7aQcfBhWUm7qnK8w3jaqRhnuosjyQd5SyMGdSQ6gwqb61pCB4ImULYmJ0s7Z8WdqZjdgpsbJuT'
    b'L6p1hLHJhW6IzZxSJ7RPYvymqbkcrNzEP4MAbpNJmlRS9ltoUkXYTpzx2qjOKvSUsbKgMg+BpKVCQLHfgvIETXsRTN3KDjkkYA1o'
    b'Hj+VuIDzhsR05vVvxKxhqnmzpa3me2nUnuJqx75QGGr7wnFGo/YCNXQc0aR9INOSTGC/6YiIOZsX42zxYKbwVQDLAyYT2Mjug039'
    b'0rl9GJFc6CUgBCi/UxyQoWuqYmIWGYBMQDDz2qFxlA11gb6ZWNPTca8vIjGTwTIe3AQDoy9xkWOA+QDn0lbUi8U1Ov9KOvWzS5go'
    b'0Y/Wkv6ofyaLqKu36Fpcw3t9ozwGijbRI0W/wMoejgrY7ioc3k/yHLqXC0qBuPJdXAIW6UIm5uJutHQpO/XRIEEBHIhuUYN5ezev'
    b'jb/eEkduYuUYkdJ+dzIZcYzzaRv0+YQxJ+lCRsRMeVHzFCNPUtwcqm9P4ZkbvWTByE84d1N8Y+0HPvZicUOsUvOWs3Q0dC6fEwfb'
    b'aQzaXOm4R5y0i7gbus/YqdNHGJZOd3K+AmLaMaKIoq+E8hQ1No8LBMhkC1INqNsIdDDDV9TWZD/aC7SjEelahX0lcMKDr5AMJxNG'
    b'3iNnHMzb5JOCzANYQrwajcxMskkeVlA0k8vlRfYsGuC9Gxy03i36vTP0ABC3tEfBewDymhUtMF++6idI6XeioluHn0AH+Bd2F9ZE'
    b'a6omWsOaaA1rzKA3t4Z/GStuQv/OUTFsIPz3qDcTT/0IdhBUMaRUByuzIngeDzkRY92vBDAEvdG9PUPOJlZ05J2ChMSM3UnEqRQy'
    b'LGEM8YfX6MTlOmv+5Yv8vHqTghyyK08PKLN2XcGPsYeD5P7ByJvD1bhZ6aCSrwK0jY0+W0ZXb2n4qHmXS8ePuLFJ38n8aLNSqVik'
    b'itCympcvGwNSVwhVdzhSzE7VAWcKxPGe4KxsZDOr3ShacxpVjCr5TYPZUBapqUlNtMSYg0gHXEiWQHMu11y5CL2ZCDiBJVPMaA8H'
    b'/6tS5jYMCCTlJUVL4pAImAAII6TbspZu6nAUWlWciLIyqDZjRWciI2KCOjFRtTQK+56e+Y6MgJ1kbRiNdX6u2jaYr1dX5WYeo0Rg'
    b'qhVlZDza8TrKa0dc6tJBVe4rOa6qp16yEoswjXvy5HQgTprA1Thz8uw5w9PFoosnFxbcTumYsZRIxn4/d00fNe/1cFa1UpOd0FLV'
    b'UzNrQNzc0IrPJ1eTNqVyiNNIYzzzrvYrmOIhOmRTQrbvxZ1CNdcrY7RVN2UvSaH1Zpr24mgQ2OZuiF7FEVPoqbFZ3JXCh6LHWQtE'
    b'JZpZkhK61vCOU4GAo7xMR1P8zqNveG38L/8sonOU8vT84fjBnd2dj+m9sgd39m59rq/JKyN+3ghVuRO2MwM5skcMc9BY6pE9a0/Q'
    b'CZXptVAJKjt+0UGn6Vl0QR/GICTDutvdjHKavbnHDJmOFgwoLiefu7LiH2r6trKWZxRG8pneSZQi4IbijECcEU6SvTKidijTCWSq'
    b'AJYx5kExLLbVjFB7hXdyFlWAknZ2rKVy/kRV7SUCo1Z5nuxRaX/VjfXavYRVbqeyyTHw0MGlEcITDDl6bEvO7GUdSPMymf0QB2c6'
    b'Y6rFhtxQVtBMXu50bpFb0Q75jkPF7XGBrvSxrGOdk+C4+oso7aewZdPXCWWR64ZESiuoQfiie1TlO7ZGGcwYTTpQEXjnXWSpRsCL'
    b'GEWcBO8o2EPRRrKZaC/x3a4DX5bSx4t9Sn0XiS5GQAtRnuI7Cq7A4xcpF4lcOuMCmmNWZW6KViLTESeVXl+jBQ0Tk2JSDURHvXKN'
    b'fcuVE28mgB5hfkEtwVxh8snEO9w1UUR18jWBRQI3k5qxZgovO1ddeqBXECkaT13V6bEUvqFOwvnZ9u4XDzh3VvDrvHwi1Tt5kQQJ'
    b'/AknDScSdUXneEXfnFk0PJ/SCQ40jIZTahIiDYZBGchQfmbSFK4UTdiQOFYDV5AX6BuSTRWBB5zI91XgS0pX0dymlDF3574/X//Q'
    b'JyVIqmJFXRF5nVUh/GO8iEDOrQ2j7GCA/ev7H3ve3kd3x/e+oacDMI2HKU7rEMAcsD29ixGWRkJ0RGPr3QN6mGDCeov3DGbG25u+'
    b'eiHHq5gsIcDMOo/Ua8Bcq1GYMBTlJTF7qRGdA17j3cQpFkPGRhGDg3IP3JN+2D1KNFiPL4Ylq7mi34N742YGn0tJXepJCxBHmJON'
    b'OihPSTeg218GIx9Ei9C5IOQ0q5pmaOtx3aJC/+hto92Yk6JSXQBi7XtpNGiI14pobeh7hb6VeaidOBxPHmjFK6CJaYHqsIMVfm6m'
    b'AzOGxuMSXWiJevG8xoRf0rSfjTsMO1OQSAT1KOdgMeZRJZEQWCuCqxjDXcEnahS5aMFq6n27hmd6eJkeuYxeVQIZ+G3x21HedUwN'
    b'cXHHusgjYuszoTwYo4A0QyJieFVtROD0noGukCYm5cXot2oaBFI+T4uLS4iVg5E8VHn7cMysKRgz1MxHdUeMoxoECF/kqQE+oP8+'
    b'ShjspKpPk6Enpt4YiCIb4lEphn810TSdQCgEtotn9EdnQzZtLJKbyUxyHL3PDjCavs9Wg0RDHPTmi9iLaUbJLAR8zU6cKiOIPlnZ'
    b'CB1RW7UNMcNHomee3TDbe/Y1NzasarwAwFNEtIZlPKkFIWrkSX/Uo1CDkVjvGSLWOupVrzg4ZLMT0i5Up4Z1ZMLSYWlSwioVcRMB'
    b'1tQRdy54gbRQDZpT5dlBkb4LZAuuLsEmudLwWzFesPY3JjlaeHUtsA7oWYrNU+77vDzORdeWfcaKilLcqfQK2iN0ycXT6ntbtygD'
    b'h++iYrrGb6/TEwL3/kx/rm+5yTiMevmNXsEYV+L1PHAcWnHJLKx+ow5D5uqdOuPYXL1cox5PzjHAbZyr85M1Qr66ldZbNTXjXml5'
    b'JPuxmpp507QMLJ+reZFjfHE5wD7G58sO5iG+uP5gZO+op2E89ZMya8TrL574wWXmTKGKf1CVNbGadEKtXBtcAkxztILdr+B7e1VP'
    b'93bpDKbm0Q7g9NOJdxhwbhj/J9h6EWXLsYg9V91nqLi3oh4GOggRIwdWvt/oxc5ojqkkh6B3CeT/KwK4OO0AyYZAdLp/6DdDgx5+'
    b'3k1Xp/yj5Hgd8KixexZijME8dMAoPBKDHfXJuTcNRdH+iPDhZ61WEj8GCg/2pcU5tehQBQXM+1BO9F1pDNu/O5QOxjNl5g1xPhM4'
    b'gAsqdFN5rCJdXqYbkkHp+NW9F2+p8Je1P6uyPV+QJVX6UzVLmunWzigi8fMwCqvkrqmZkGPoZnLoC7eeOSAx6NCpCrpX5dWU5m2H'
    b'DV23oCI4aIUGBTQFpa5+9wejvm0s8dA4YulOvZ3KM3lZ9Gx1WxX/P3y32ZPkY9Uyct8xTPeCaAjDzo7bzdqWnXrqRBgt5a7RclTs'
    b'Jv0Ry7mg6/5R7102Tyt9DAvEfNLTEE/qcQXzAJkYrbIH07EwOlHFFf2YcCJBx4Q5dsyj9+KBFmDJ4Ws9HMTnx1n7w2hAKU2gTwrw'
    b'g8R7rd5oUIDJj9CUFIfmJXihrSu5Fw1SfODHSwdx/XBKOFEyT770aN88tq68VV2+1DrkpZ9I5C1TTXLXl7vqDMLBdsbYviz6Ahhb'
    b'41snubAx8kI9tfyLS+cWjNfy9FN/HN8qGxWLQwSsoYkX9XrpatxukvY3zDv9S5q4zZqy8tRbf2TeYgWzjbDwatqkxTrBv/KvYcM2'
    b'm+76ygwANUU6Oid0LZHMcKAyba9PzKYm3523zD0jnVBR8wVeZgRBt5pmV/Jh1LLCY0JSKxkqTzT1qxucPKJCFTKKUWTr4AezR4Uv'
    b'QrXw4pcXxOgFmfEM8ObrVCiqZieiQiPZEr2EzSR0ncA7e1/0pOynT8teFoVNCR1QOnkuzhE2vrcR4vz+H1BLAwQUAAAACAAAACFc'
    b'vbYAeJlkAAD4ZAAAFAAAAGFzc2V0cy9zZW91bHRlY2gucG5nTLhlVFvR1gWKuwR3h+LFpbi7u7tDkeLuIZRgLe7uLsWhOMXdLVCK'
    b'u/vj3jfu996PMzLOSbJ39lxrykq0moosOgoxChQUFLq8nJQGFBQ00scFh4Tw8WSeuyLi4wXaXUNWAqpmkvTw4wbOVlxZHAqqPh71'
    b'xRz+4x7ZVU7fHQoKo/8/F/SwS5kVFJRVrLyUuJaPyWnX13HtpeT9RzNL3aiioUMH7xJ1bRC9CtMAse6j8pmdkQ5Li4UvS6V121fd'
    b'GK+O0bxpTqaIMJBRQ8IeZUY+ODxUDpSorlmGTAHAboKpJ4rEWriALn8US2DOw5ZuiU4gJC5PQE1WbrGaem/JeRf5ci9yv7fuPxWY'
    b'43/e+D472+ad23Xvu+Z42rxk4n9aDo7uC4si9ztwnplFpAi4ECywlWY7fmea8Zuxed2CP7wPmgmVUhAs23Wbyf/Wbt9iV2o31o8p'
    b'+pISV+lpVLPrLiBy9xsWc710K4bC7+DZ+0GEk5PzH4zp81nuC02aOpgxJ+hC/zVIuUkajiYXNxsnkLad6knL4zhRlvzRaDhP9KVf'
    b'9MUIzfgl6kHV7zH40TtdrlDEOLOdqsZd/yb/IOmgzvnUmGwJBKCMR+m579jyhaAGRYDBYAGxeJZPHYbjIN46jSbt93jQ5HczBUJu'
    b'QgIEVSUMWD6cQ0aXpw3G6vRR39WF3LP8pPuUgwqkfE+lCPwGg6nLoriY847zbsHXMiIiog0xNuahNtObgjS7wjhZ6VQpiv6I07Sk'
    b'9yxHCxUkhK5PEoV5UaI0AsXtqgc+csPhCUHnOL2d0Xcl7iJT07CnEVfz/cK9D3yZtVsKcpc90c7fa0BlqeZjzHZST4GpptIyMsA6'
    b'MTTP+LSEfJh+OEIEm+70tK5xu+gVDYFHKfajqArYEts0ceFjqTEpVcZXwfut4Pf3Sc+bXJNnRYHPBfc5i2rdwcPzqGzrZ8/yegmT'
    b'+jFU76laU7o3/tE1wRSSiAuvRQd0xdVYwT3VNF7oOdDoiNC/Xzcc6LjzaLVGdl/Q1L1eemniX+rjFBuBiRznYoUElkLUCGZgDMk5'
    b'kpZT38EkN1yORVE2icplKgNmC7DqVEcr/M8pIha5s9QLHwNZtCLDGxLliPwhz5zYfQf8EAECe1JpJHAh0z0w5xIZLqlyaiSNZbp1'
    b'YYRCM9z2Uyj5HRNaIqHUe39CWkQE0hpMWHjn2iAts3HQZSvxMwCMhAGXcYAnjJqB0XcWhgQhmDINoii+dzf2WDUY1SzoMP4qM/QA'
    b'Y5OHqBUOnHFpOuZRtlfqlrfOWXI7LDJ8wyL2m/S/zcmZwYJEQ99pYGM8GSOhBRlmSvjkLAquMvhlCRgZywwdSMZ6RxO/oJDZnywj'
    b'2nB7OKJQxEyWJe6mhtT2zdYhjrtsD7vVykmWpjENfnLLvrcOnWG3Zpa4FivjXDc4EuDklMFAPZiYl6tHzyrFSl2wVm8TL908t9dy'
    b'Tp2yg+7qZ1NcFinx1rYzD4qPRLAxR+WgXXP8apVYOTKSJlhGtVModh7/y7UwVjlfLXrBJ3f6vN6ps/28Q8rH/ruN6Zw5Q/79/YFk'
    b'vNDFfnsUAF+enxsZdZNPs6HSbfrbJRi8Ek5MrQmsjblAbdX+xZwUMSCNJQJv6aJ1rUV/tjgukQVUD3RQyfPXow19bo1NWddUKn7q'
    b'ItiS7Em/Xal6v2+zkxm6yBsaIkYkTfs8i+SJlmpJXOjP9u81nvFrcZyiUZVI50XfaQ6yWOyZ7zh6IVehRiLKLkWPZ9fc1tNiy066'
    b'tOrjfFb4ff5z7344426dLq04lcIWvOH0ZBu+ExEOCs/nTpKWGFcXFfQLnKBMwvdZqPRaigxt46XfpZRVLwLOXt+s9eqmKyV8pH7R'
    b'5LhXx0SGJEwLJkbkBYkeatLAI399UeSNnryMYxkYAyqXKF5iB65Lc3I+RRGG5Q/YzCTPc+VztNaLl7UoTU18hzde0h/WyiVMcaSw'
    b'hKSoaofBDTDbQQM8uX8egW1f/vH1/Dln/YyfMcwOH3FkhOK+xFNd+ZQCApSMh9HSuK18jqh3b9kcDv/8I1GdjLBl3kdvMSDaZERY'
    b'zTfL36CpIk4fKS0eqBBY8GrRbRvIlNc0qPCM0JN8rv7a8y/nsiFOOLZam9y2smk805IrH3mjoW75r0UjFWWdy++RziXP9iBWg7Sj'
    b'vrrRi/BIC0h3jSUkonirSnNl5th/PK1Urd8qGwbsx4uMwCE5S+jcS0ttw3rEJdD9gXvFOZTSIcebPxIatOAQORbTuxvPGdtxq5zH'
    b'UCwJUGP3/Y3sKd4hsMfxhKT9n/hRjjK0OUnfl6N/j22INftzzVATUrcNm5Ern06kLt8UiAelvZFijGlpCrGcxYarqaRgr7D6vqmG'
    b'JK2WMrAm3SWnkd/yNcERs0minMkvBYe9CLSsxWZ08hvUy8XI9JiWEiSUqm6PuVEb6952nd3koyAttEyeC62g6DxqvSaw33mLGLxN'
    b'vtw1Zi/4m6i3hIwSWoKoQMAm3Rs3i06N3d4hMbGUVW6EhWa5W9E84IgfXIk4EX3hUUF5UqTGU7B+bAY/wHw/D/pZxPIODvjrX2j2'
    b'35xWOQo133m3EpvymOPP1+X5SEgLkTJNOrgxLR5/ffP3s6ztpnmmB1IulYpdssGTQs8Q2gSuf4zzSHa0VWUvDMgIPGmqr8/fiUcM'
    b'+12bQtu0gn3gvlUXfWnN/xFHRpm2Zb8s/p2jIYgrq1XHgmm0rtPvnvK+8vkp7rhg89jvrS+EDxSiZqLj4awWaGfGvqfwzJalMK7v'
    b'hx83ePKnLt+RClc3ZvLaqTu+SSibKF7ZczmdcwjNoahVmqJQvGjIXiZSfJOZy2pD7VWxjVwSkYyIOIJ9GstF8QzVRRrNkSLxbKid'
    b'nnV/0YX4lvEs9RqJE8io/giVR74w1kwphBWzzRqOhGQheFEVtEl51DsJaaLd/vF1+8aJq7imTWoqInhM+0y5Z6yblb+/66CK6Cca'
    b'4R+w6wSFKAe9h8Z+jttivviSuLs+s8XTTUNtvMHadkDR+40TBK9sN7LBK+9dUP6+zUKgwbQMowSeSGWwAxDeCdEMFYeLGGVP4mdh'
    b'ks2zyCfOmDVfGBzVrglmQsYqPs1AFQzpFj0WwUhZlZp1AJgINhzfwUlSvLmpE0KwNdt7d3EH5g2muuqOTxyFahwbHDhIa6VuCtDx'
    b'PXh0SkRqDZHqcDvTiqe/6MQAL7bTb/zz1L4yTXFbYvMP2NpdwJzKij2Q3x8/fD9aYMbsGCssoNfKgSjN8fTRCcO19EyZvJ6tlczy'
    b'FZW7TbW/fYHT0TQUB2FsyPzgiJlGLB7+BLemzSXG0a0raW1wjmVbjaZlttAoPsCfbD+Ss1HheepSZoQNyD0Ibnzvdy/I7N5vtG42'
    b'fL88Gaj708bMnqt6Czf8+++XH243+ODTOXg/PADju27P08KAGcFtLkij0nfrlLST1OFMAHzoOFgV5n+WY2On5ZVHRJ8sG2IpJbMG'
    b'MRldHUi5uh8h1CxTDwoHIv9syy+pf6crrlXafTLJf0p7bJUxttnO2cjRRuiNDJZs5ythQQ65okuTe0/fkNu96aOH5r95lR+VuGQR'
    b'hinRJIOrLH6TIgloh+5CBdX9xHWkqeOj1SAG48top5nKIndsodFXmQ80d7+eupQSZdA8vVvbHqJcVaAtbdES2yEo7GHN276e7DHO'
    b'aLYvDWexWq5vY/rnv5hPgLizQrO/aw0//dhuqxiavZagTGZuitCKR+oFZMD3QdvMnBNhCCmsXd7WBgtfsTNv/61R+5JSthtxS7V0'
    b'+9zG0QVuv23t0YWGTsKEBonfSWMJcwx16xWg77rfcMnSsi7Ig9FsfACf/6gpygk0gXKcJJkaf9F2TuWl36wRQaFq5lDZY9n/ijlv'
    b'9kto57IhOioGkYRQXVnyJXBLuqF/2u5svIvUMrmdAR0i4/w8dRk2yzaziS3X8VtuUpGwL3tFTNr8RqqiGmOm9sh+9aWNNSneTbQ/'
    b'eo79E9rfZ5nX4M0VgwIKaOibzXNNkx17EaSfh3yN3IR2l3ZWPvhhmfu3XIXdudoiXm8WCh7A6gISLWD+mvSRsuexKDj2F7facN4V'
    b'UrViEKZ06e7zhBunLNmT3P2RZXIUrj2+mZmnmicLPse1q5B+oyfres2cEhJ4LnFmVdy6fmf3Z2i9a/yRm2v6HYwsOgXm+HMyZjgx'
    b'OLhWtfnDV+T7bahSSHz4zQ69dSXNemAkfL39QSHsZikHrKMqomuSFE9dvZ12WOZ5Uh3smpLSWSrqyfBuEVVrpy5xIXvtHOOXXYWH'
    b'XXSQB5LnUL9g49pvpfkCelfxwsV2ljX+k7tWVh4hIhioicRD3xNE/tUAEWZoCM8rndPYF22nfeytDrNmMZ8zAP3hy5ISw7f5q4tw'
    b'R3ist10nEeaeEaGzakWFZDCfdDeX/SV9kSE6bXwf3GOgEDcOS2ztwd4tpNuu/zOOrgQO0Svdt1hEoIr2whKh/Cv7W83EPtLWVvDA'
    b'j98aL/Px4csKCa3Qp/LhvnBpcypXDysk3Jyf2XDfiEZ7QLx5llJYcxzoXwDtgZ7YRJIRIvhDNU2j9YQUR5a3Tp3MkntEOFGSeLEx'
    b'hSQUOSkQ+zKhsgm+LBVL29AFt/ussvN67EbdMqdWq+NWpVQ/3VtKQN8cB0cWET1QTaBnTNpR9gPNCPSwQ8UCFwiqW6T/bUfoj5AQ'
    b'88tfATJLZjRU4DG0bMJ7LrDl8sylMNOU8SH5BoaEnvskDAnEfUZxZYphK5Uq6Pqz58DPu+KyKuqkXE8ySGQ5zVRi3HElSiaYSoIi'
    b'R052wFLOxOfP5m+wGB1PK55WDlB5F6x26wyVjxAzW2dd2zA0nxnUaMXPgxFXnjhbqNWNaYz4L4RjOZIkNKT+Cl/YHhsJX2odcTOO'
    b'XSejQEg53Fu7uUAVupc4JezyVuQMR7hgy07sPNrsJU2CxZ6gUzRspe7E+Bzy7H2Qnq5xRnxp6LuYAsd/ag7sgbnP8/N2E31ZOud7'
    b'UQLEGSp9pZ7WodIqUCNgYPsaufd3Xp0XeE66eD9SBiVCSUEic4MobynuV5Hzih0yag6RZX1FsmHhoGViqCfUSSaGiv3SSaH9Cc2y'
    b'oBVzBv1MeTgHbDHaA28jjwbrhjlPb4EPRTLItIXq8NnysU8w0UNXm/kJFxCl0A+LNER/dIOywZaBZenbxNaECsSjQvPFvz+wreQs'
    b'3woef/lQ7gctQwbMblp1oONRd8oa29+qWsw5XRS4ooDxTqdS8uCYefz0yMNKVhs0KFVBMi8245RVw6fkVQerm3V28zb162D9bycz'
    b'LvP/LLs/47oRB2DYVnlQIIFy+jNm5BRhQsnxx54dK1Ad39CYvyx9orjf9febKHWQrv1gFXs7kCz0pWB6AEBYsytwy4FauKV0S83i'
    b'M2QBnfrm4umZfSkxMOcT72eMX3I+tEzIda85dO+eJEU2I6NJDNNTCGmBnruv18HtF1OfteEw+Tei3QjPQ+oX48o+y1G+VFYBWw2j'
    b'9XjB7NrF3XDrMM8FzlSQhY/d+OUZEcaojWEjXawyrgBIyynRYn1Y7AsR0EExKQhopS19tlnWFAQAKgTDFp/aBBGqF3zRgqlaPSNm'
    b'LPBK4xgdtJFQT6Anw/mY3hgZNz+t6hfDa1iI7DgN3buuUMdJCzJMubfncpN25guQLzzTdJo5eUgJr9c23sMl76/0+7AoxPlSHBGv'
    b'lDssT0dJ8ihz4R3CXnMg3MV7w4pbUvIOgMnLhBAWH3Gb4JkWP5ep50fCWbZCezV3YqIYW+LBRENA58V3ZXL4APv7S5oNP6lsW6bE'
    b'52hICsh8i7jrZ6n0FkQ4Wk9YPnCp1bvyNhpAbaztDqQc1fVJujKcdzNGkTD1lUgwzIsgqIqzjg2jUt2qWRUqHCU4nScbso5Ib7Sa'
    b'R+/xGKrfS1U51zJE8lpoLmpb2hdFN9jHiO4r+a2epGMhMcfMVGzD5PJg3upG6Qo8Eis85oiT3X2UaypNXtREFCruYIAZ87okxaUx'
    b'I0H+GnIfAnXx/JsNknSWDsUPQdrrxIrX9OgN2wNVHiEdbRO/YaAdEy82NoVdDbL3WduJLmenxcqtMhAP/u7qOsqPjbiY5fC0sWOw'
    b'nrBLQDIjQg5g71qOObSm/6f5ND3sxW1D/LP0n5dgugc4vWhQ+DB4mbSV/jV+o+OLbDcDO+10zBHxFlGK2QFBO30JE5FOXmI9yhUO'
    b'nDTn76dXymVCA7OeXtNQFUq4qMpDpD3rEsrA8H4VZ9S9UHv9dZkgOJhV+kkXc/+Cz4Hd3tmBZmUqWcdxrVzMQG6/7pwSTS4BSuSo'
    b'mx8blCqzUNnWZdPNxOD4gmk9j4EFgbDqI0J8FyysMvVsVD4LssMVZv1+erwgtmXtiwcrPSyl779Cfl8IKgFXJp5M/0xXddZqLp6n'
    b'b/oqXn37CoySt3czsENNcl8pEqYcccj2VAtswjH6N7bUlhIphW5HQ8quNmmQBeVnZ8pFRBFf/Epyk5i7IMxZO8VNEPRkv57OANYa'
    b'5eOmL3EL39zPtlCwkNxeH2piRRhVnWFix77uqeAt6uwNKABwBt0TwqWmfpURO7Tut0fCmVlpCNnOyepibQ3eGzzT/HKUdoYKy4vh'
    b'MdgsNf7XqnYsaEaGnzQHVduAApvgw8ij+/pOnwfKPFHNt5+L6IsgJSsY86PdZC2fiAJUu3JLb8j1S0Pd9cbo9k/zXlo9uJKQ42W6'
    b'Q7ce1btjryl/q86lrOf02RTthmqsJtI+rIn7pv1TUXGLQKqqGmxnmfROYo2Qyj57uEZ4quOH4UGNonGnIkX7N3H/EEQ5VKXk3UBm'
    b'Cscf+lAtg4OaN5oRdd6zn133j+Qmzqygu8Cyt4qpQxJXhOCN3CeLs2rFIh/a/EAF+Odv6Jj38VFLQcA6xaSqes8oruKlp9Hq6XN7'
    b'QGOCWWsiT3QFAAcbTBd7+tN1u3D88JuBMQWJJAvNv24pCGAXCKJ47523pDsQdb+RXld8Pa/os0FD6LK0kbZ4Ba+pBFDgbG3jYeKg'
    b'9BfFJe/4MVGgTbIgbYm0rXN1DApgotUYtk9cuH5txut0mgt0sxrRXHNaH5BgYwxLTYkML/aQ7cfaVd6zbMcMp9axF9FTdZ40hjAq'
    b'LZDcLxYpszhW5wR5509G0uBYOu1PuMEC0Zr4AiuRvtOgQLbP8ch/CtzLHD5roxAxhIZjYiDoCERJ/SlJJOyarUpuHgt03j/c1FvW'
    b'tb+zMZFgQ5WcnGlwnU6ElyND/zEqOTXpI3pnUiTrrV90RWxN5FOjT4EBCW9UrVr1eOW/rovLo+mvHP5urzoD/0o+emZEVJ3vbWwi'
    b'iPOx46zJA3liTVONQbaw0ZTeSBS7a/YhoYTcwIk2XbzJnuXtoXhL8TyEsurfLVhXcRmZXn7+piHt21EZPIMpmqyC5WSeRqEdO0NK'
    b'vmP9ekvhRX0R21Bzt+i84lBismjRFeewKPNcA9HctKAtkGbH76mDrt/KR6m9y4NHCWbPcJ83GiDmnidpsehQXQYyKd4yFv4ypmby'
    b'Qhv3+IYS27ahddoZaTJZMou47SP/o6uQL/NKSgxb0VOEOMeHhWOTVmGSXU1Syi6Pe+jHeDTXxAIvdZP2Ak4xD6zsjeiUDBj6ppra'
    b'pixObYU9fZWwI8pzy8TFD0vngaMVvcz9YQK3ouYymIl1ELYtslD7GteRvmzT9ZINFZkMS0x/Ds4PaxlVQvpa8V+/562+brce916O'
    b'mepj4YEoM5ymno/WWAGVHvNyf1Sd9998FQqtfRrqxCO9mgbYwcbxNLIDQ46qfjtCpepzWTsxgUgRtJ8Qs0E0Yms7TXSD6jeC2+8F'
    b'6PdMtGUfkgnDaj9tjJ6DgwkXaiLltOkAcdW0T2Z5HSURhqNQQTcb4k6cpLiSHUQXCLi5zYwnwmB2prVnlTUUjCQZESOZsxonFzIS'
    b'BtscuhgRfnqlENiKIa5t6Kgqb6B3CB/6E1xMcLYmIkHid6iWlIvB1nZQ6qfzfPMSbsqCNhpjBvrt1qXqHXl1th1uiGQGdgqZ1XOe'
    b'+MI73jYFJs+QxMZQOPedywLPALt94bA5w2dIGoflzNNwm9dJy3C0thTn93Oym+nM0xYTkbRksTVjXCvjF8oFzuQMIoJ2B1c8iTV9'
    b'6xxxMXyfjO2hVwfEMeOgGQc95JgWzkxIo5N6OpnOO02sIAcF7/WftiiOEmr60ZAzrz6F9oHDvgs9WJW+UnIO4QSons9GKjM5aQf4'
    b'tzQqKLZhcb+le1GiVkt5zqTXG5Fm6n4fzz4hHrgy4w8n8TaSfE93pjNB7iusTFDrCBjzLFH5Sfdy7WADWzuwHJCSGpIwrTiwlE//'
    b'DtUlR2rRx/+XYHRUCIiptprFpzN52Jp9TDfR2xeaHK7LKrXcdvTrMIPrE/LTL8i2jb9mcfG6A4mSIxesBsuEzlpvmk/W3Y+RU8bH'
    b'VtKFeiqpnFm9IXLw5K39/oRvRv41v1tkSeWusrcd11GO3gEs1s+EKBUNAuSVRs2fUWiZrHZhPukJooQIdKSlFpYGplwlKhtQ1H3f'
    b'5H875dzL5P8ZgAm0Lem/P+xw8TAwZKDQjN9nVSMOwzgWzWCrWWuiCSBPuxrqta9cNe5XSp9FQgT0w7fMXHs4uHQ/2izFgdqT3ovG'
    b'6ETKrbTIHA+KZxyjxIeVVjifXLWXKQfVYEvpaHnYfsYPXTnuoAzocRsrvpteCRvJSAh2Cf1b07I2EbJkqc8bBeh8hZLk7Waz5x9N'
    b'8u/3KJvV61axqhqeYckyEnu0TNvmhQ+UC8qtgVsI1STo/6E1VR1tslyMKPW0Q/SnH7g6GHNzGJrX/mAWwWXJ79ZTEzpBBeQIajPC'
    b'lPgKBi0INIghMgb/EOpmAzI2D8GOEIq27kbf7Xqp/8k7hYizoCkWvTv1Tp9vMhCyjnHREN4eG0uwU/8+ExuwJ+f8Ek5KvNiq4Jka'
    b'hSfPH1Gy7YhD/YaHpdg8h9BjR07Id5mvtxXTy215lccb8gnrdIRstE1Foq8vdKFLOj4XLqLMhaZw1OKiKGeAL4q+5utqAdrPkkvc'
    b'H3VeYywwsrcppZxkQn/zuQJYgtmBxGzX9bfPP8KLLcYDTHw5Akw8Dby00vfVSMTkSMXE9OQA+5YyDAEtHWl0zM2N36amVI4Clcs7'
    b'zv4xnBnTeMej37BXfUTe9BJQH/72XHMv2zc2ij9sXOBcm6e6LwcjHji/kMFJBNrAJgAGtUSBcT7VQ//Oz0Rb3n9f5jFcZ+KktZ0l'
    b'0TRjJmOvCwLl+Q/4PMSs0846tycRwm22xtq0dRtP4wixhc87OH9M9xcBLuWlVyGazeKewCjaW8PZYa0SJElV9q44H3vOKpAZt/2q'
    b'IpuAPUZqZoSkjIzYKdWLlx2FB5MDlxO11LoScDLfnIH1NLS3PRZUXu4VWcouCQ5tsVYjq+fUHgYZldAoTg37dyGg/YFN9ynT9Gs1'
    b'KJQoVxHZDKJtNTXSd289apomTQJOQDQEJ8RlYXrqckSjaKbsQlYRMlyrOouqD+9nmmawwMeT8Xh/0KG9k3UUXzBVj0u3W+x2moke'
    b'9+GCfAm9NGrHk2xO1d21bPn7fJZsuKOGx29SWZH6KMu555ti/vyjtPAuBppHRkoOsUAap4YUAZXVUmI0q98Fk/Q8kQsrTgF0DmXC'
    b'7Ue26rpO9nY5Fp+chcLHD/79bPlLT1p82XOq2dwPDhLqYgkSlOCUYLzTn74s5Caff0eYEO/Rn+b50Qd5hfeu8Q3uJXveMq1znaKd'
    b'QdRsCZ6K59dRE+z1FGiy8BYbNGFshK5xgahtUvp0AonbzXVKBmvm8LEfapa66YyInvQGk8pNqGFCu7h0vvdR2kdTrN0wVi/UWfy9'
    b'SAcKnKuyvkyJZmY8BczKSbD96iShb91ghyXgwrWZzylwxUTB5MFIr51V+sOUSx54YINcjCcofkyomSngZZRYEjWIlyLG1qwcWFHT'
    b'JPyGp2iA5G0osRwlriHrF5bIIwcMaT2Nw4z7nh+nvMGBdfM2f5r7bjR1fQ3vDV540D8tWk7iQ46qg0YTwesWO/3pSf6gNq6XvI7S'
    b'/vny86h44mf1KNV4Xo9G86YZDvhdKXhHwUWtqfjwP86V73K2i6rzFsszgXVFnaAEVovAIZ6zGP+kOkL7zH5aVNA9wboI+R05MlQz'
    b'TglLeoWSAazkkqeAYB06/ISuJ9l1lUHEp4vyOLXNZW2lYW7BVve/r14syGMyuItyHvMotOjp+qCQRoESKmT3ibEjPeAGLa0FrzVp'
    b'BOwIjMUZhDcQOXbuawavVnlpLQjejrpJ0bHZXz5TZIG8nS0FR2pceYug8VshGYY6X9sGOM1CyCMw0Y+xysiQGSXVVpRlIIrfaFiS'
    b'Jll7Sd+RkcYxwUkGH+COKcDYnGpFOJBq06a6gNCEZLwbAS9lLSuxp5j5Tvs10IPPtuGTmNxnZ1yL4BiFzDoYYRZBmkEVbXkNw+W8'
    b'1Vtc6XY8Bhd5482gwKJE+IEDsVObW/YIybAjW3S17+9igDWmzvBCHanDRQ4bHamxAOciALl1MUlx6pmjIEeyJULY3uq8tomZp/y+'
    b'XqB+TKAFaQL8QCeM0A35V7KvIZPjh2T5nVWMTCQs6RykrOQz/dsaxBVx6Y/TlAg4yfE8ePO6fhdSpZ5dyyITK/T4+mJgzBPCZR6t'
    b'kAfYTATJIyLfZOCcaYZ5R4HXW56qJ5yITLSpFKks/XL10iQFBGFifOGOxC6cu+YKlgYdGemaKoweGZWCPij+OwvlEMzNy8BXM12W'
    b'HZ1fJ6111iA2Pf2X/KvpIMOnUAYySGJBAVnZ7AwTBXmOEhJcMAjkw6PVUzg6HSulhsrhmOF8yF+9gsxk+KBGCTeNKyd7RE3n2Y2E'
    b's+8I4XzNsaMOt7OC5ngSoyx7HeQuXjtBE4xc5e634X2MJd8khtE84zpxUOhQxEXt97AqM1kwewQKThZJj3cFxzuHaSfV62zw8Vla'
    b'Jtrk8SKznuIwdcQRWP4TXSR9U+4LvcSfibBMKaJlQEIFQn8rOMH5AARx/o7QYvgOLFAgL3Ve/T4+DYEiFE9SPMULzuU5bY69kFIh'
    b'+8zB0P7LcY8q5VMGrHUeqnt3JAW4hgTZRV50XCXXATlbNg/gldX5fGNBcVseMqsTk9ZsVrFvT88nwZQqOuKGWkyJKT95tI5CNuxP'
    b'VPXRAQ9iXz/f2eezVmAG6J4S7Fc0Oqdax6b6pJoHTyemNyOQy023ZSfVT5f/nawOcAzsAnxuj2rzH9apHv0VVSODl226edPnaizd'
    b'h6/up0UQp4yuyfMUfwm8MB10UDOmwOS+ExazkM2uIcGLiTS0pFCjQQVdhq6SZh7kEU0jILMBFBuoHiRPE6vJvt+hsh2IesFyRxDd'
    b'wRSrm367CG8xQPnBWVWfxeyZxXqcg3cAzL2M1ZolD7liXxpTHlYMH5/v1LM4zzdgBT7eSvRQ9ZnJP9F1FJw53tXQ9oDU/g5moCbv'
    b'89+tpVhDc5ioZTKHtYu9Ka+ZZINjd0heIi34Pq92Z98jFXD3O5fefHsYUKhnSK7VO9q2zDbJXdjGs7buQeSlPWSChFxh96EGI+Cn'
    b'4YZJvFNpsZswSMAdEjcS/eWaa9kwMT6sSrady5qm1Cpp+LlYRv1xvL777vsutopTMh5TMalAhX5kAU6Bjj7yRAHZy8nvV0FECsOL'
    b'MlXIwLXeg6R8Ta+UXxcex48ar9rZNUewR4J8pu3IL8P+YaMs2sJwK7+DwwT64qm70IZMEkx5wyxzJ5s3KkShq2EZT3ssYz+6HtPB'
    b'v4qyG+LlTwzUzrQSBFpUbO4TAk+m26hpu99KY30lSD7vRfKlVVc20YWfQVhTUWUlyWyXOjQIlBDSp8mlwuH+DkynDzl3Ig05OxGG'
    b'Sd+lTbrgYiHZbCe77wI/lsdxqDVc8MIJnv6FhfCiusqZ02edo789cj5Qy8LtEFdR2eulDj8aP/EZX1kj/uCg6isSXa9a1XJTAn9Y'
    b'72zpc5gJDPGfvVlYKlaCqfsuxoYQQtWy051Wj5xfJ7yxedsjdb6xZWnWc77gq2cp83mWSzzfJYt498WcvAbB6bPA1xXDw/IYrNr8'
    b'l+nmMjaNmLqjT2PnUe4iUYIwH8IaQAUE4+XZqK3yZJtwGA6DYSWhi3kw6c3+GRd0e+0qqPlmNVq4Oy4956iiY7YDHKc5cL+JIyWX'
    b'4e/TLvTzntI7zbUWpxKYJF0TfVCO7eBxIe5n74+7zr7S2boMazgqQuyZN+nq12C/CHpsDHpI4Rbamq3Tkyazx7WSIDX6zzu1SsHS'
    b'I8N+2Mfixe7goVaqj6oDHyLz3Tn1clQN6oPOlWpWRLz1m3S0KsNzj5jv7poS9I41+0M/A64buglVVJprQhOSrDUz40+FvQb+XP9H'
    b'B0Xn41ry8DqUZUvpyfviht9YPZr4oRbxY5rRgBwVgmi567DE34Mwh8f0knGm6dCiU/yeAyt4H4jtlyo1VXJaPgB5Me+JcMcHDIJz'
    b'my/zEdlmPXlLzDtAdGj9HDoVVwuLpK2ASj7HLVNNTAm7Vkd+6fK38P/3e5wh0OSb9Qn8m+fjUqIAVYgHnoji2XLLs1agHAeFQn9M'
    b'YxmbiDFJmWaYefF+RFSBVyxOQ0gaGu2buFgrHz313cl2JIHz0m3cU3s/xFhebOciVZi+5UFrCPAhLH/FyEyVBEt4pMOfMG5hjGs7'
    b'ZYq+gaNH1SJd9NgH+GXmW/atZDw/lFU/JH5+ZdJvHfvys+S9YrG5TKAIlk58XKo27ozUgCHhx0cS1QkGGrFeVzPgzrZuWWBTzX6P'
    b'uPGgsyG9/tMkkvywRCJPKiIFnOjS43RxdemHuFIFRIO05BmShpCRMtRZ8osuhg5Gj9gtDfiW8oL+YsigvbbInRv+ELy+mNV8JG4/'
    b'vImXbbDN9gqatsRypV6bPZX6O6mDjOF/tqUf6IGMaa3Zie2m6GohJxdfaE89ak2JXafdMZEESG4+hrFQco4ibRKZSVak3w04dHg3'
    b'RzLFjLTjYxA864dVf/P2dYhacIRLE654N5a0tR7PCQmxzyzX7hYAtTeGHKDvEO0oAuy/A7zgrM4cURXChspYjjl+kO3obZHxCncz'
    b'gejKa6pmP4tau0oytQj6JlDZPVRzU5/cVMeOE4z/CtkW6MfFUMMHdPU6flFpeIEiD/t4+1f8gb5c2fg/jdKpsLE3oRQ6+4uX7xvt'
    b'xvpTitLaw3NMqTs7EDM8qr1WccWGE9UZ6EZWShG9ugsD9nNApNTHWtCna2Tc5vhhA4L1bklB9+M/ma6zHjnS0Z9QH4rCIDmHCk+r'
    b'Lpp7iynkNQBAzU+eC5w2axNjwl8hcmGhT6Jp7bvbH2HzneKcrXW35xNVYpn2SlD0U0NIGYIgIzleLxv8uyu3aX1Be6leNfbnegsD'
    b'Kd+yHmscJr24VzGolaD5dG0yuAFp50V9LgOzNBhqjmA0ZlrcOKWNx2cjzSVDHfb66yamLTY8T1voGbyqJUDuwD+tC+XoHyHLpU7C'
    b'yKAmV6WP9e4XinHVehte82uXMbHh4P6C0b09WeAihtX8r8EytuPAkIfHPkHR9+1fgij+07aauazTarvvOYtMzmMwFnH5Kjfo12Ys'
    b'TZyXmU3ak4s4WhjhtkcvyNJLmWQS8MsRn3hP69Trzzd8ubnNK26Ibx/Eqarq+2Pj+aAJS0JCHsvv91HxJ5FO79/m588D2Jsvel7Q'
    b'ZCZhLFSoRMxrwXpMGO+0GsTMEs+xPhMY3vI/ZbdveM3zYKRZBMkObxG/lSUg9L4c+81gIIP3/H6fxOpDe6IgETYqzY33XIjSoAW0'
    b'IQSwez7fb5rWXcj4lkE3V3QQFMSxUPrBvlBv6rN+3cmLQ/QwWql1hfolaRTaUw11g2+oA88bw4BkPI++uatJ1AgyR0Y6Cn/kUHjS'
    b'YIXGkd3U0C/TftWOvtIXG2c9CXJFeZMhEb9gaMtglfxxqKJY8ddE2L/jyorbjBCGGp1109TVlsNp4Gw7F12te8sv+CjuPQlIHG2w'
    b'YJrMkAsvNVUWqPvl8lalCTEee1m6M0OndtyJk1jQNfPqKeaLxAYMDASqkau4vD1mwkIwdAXd5stohlTlU6UGPqAQ+tLTN/lOexxK'
    b'ZIEIUzUqBzP4K8HZmEYGB/8RPmAuo58smBXh1H5khGV4ysWQELxRcWbCgAqaCXl4YpwZ/nd5ZH4wooeNAUvCwPUkmw1jkcFIsMmk'
    b'an8HYyP4A3+m4q0iCX7ATixgAqHn5B051zKq7E44yTebNXO82US992ScW7ZMUSypKWqipt2Wfa23Spbs/gf8wDpsZriPIL7zymLr'
    b'WqmAJNFWf4O8ONakhvej1hCLpRo0NBd+n/gtaU7G01fdDYIS43qSUhFD4xacj6TBqUe5uRnvyt5DMTw2u78aJsHPUfw4A6sylQY7'
    b'T0XJMEZdhVmCLyJkbH9MFKPCMPWN/Rk6nJ5q5qg9+z+nCn3wx+l0FljiyQrnhDRLjwNpKa/eCNxB4vBS7JxDg2tBlcv6T41Tfrmc'
    b'hUpM9+8qyqzzatbvN04jX1lr16I/HJbMDlSPbdLSlQifjvmk5ciA83kRa3k2UudZa4g0jwIaGvYTynskPOp9a/sqJUJP1EoCYfuD'
    b'QfVZMV4i339AhRuYu2iLg3hVW+4HCtIB0p5azSHTHfFeMtVizaofjLTAe4rlmicLfn2b1zoJno7/N408DmRnhml079K5n4krOWdF'
    b'BbUhEIf7CHmNzyUCPMYCK3iSyjsRdoEoQv80aWLaSd7KoKFDP0FpahervROsv91Xlbry3HaVagiPf29qD+LbeQvq3o7r3aGapECr'
    b'DowZRrb2Fk+Ck9p3KVByBGDgA+CSD9rRtBz+XI8OH9W1ZZ4+vOoGP8e8r11pm76sXvERBJ4uiObi7vi+fdtz5FA6iD1bFi3byMfR'
    b'CBz/TknbanL8fCDlXbPS+UovGnC/4b2VRvk08+vrmkNsy6hHkY9jNl9TjS0fi+QtK3Z9sjQS0uXV51wHdGsmQ54pr0YHJsxJfClg'
    b'+8qk9k8P4wdruOigrf2/BpdbQa9bogRcr6fzom9LuVtvU2+nUtPzoq984qZ6Vw69Bz8jKFzW7lLf395Xbx4Fz504urjumuznSqbo'
    b'aCsecbQifI4/z0S6BF1nls9tTqmJDReHS7WqqAnLYgHuIvn//l1UA27QUYBqEm08Cmv5H8bkZ8APP8pYFHrEyae+G9FVjwY4sjHA'
    b'DXBLKsNtXHYEYzcdOAY/0QeNR8OAbwiCLwnY5wcSckvd2dYRB/jQXpGFvXfXtt68UAz8tT30BjK+P0MYL5d1DyIWiESdYwuPkcR8'
    b'7/T44aa8DdLaxPAoWORx7BOytTX39KfQj/ktBXCrQ/O/w2MoKvr+Vn2odWfOrsanhRaf6jhwHKMPCzq+f+O2+6DPmkuPcPifofQX'
    b'oWZUEBy3H7fb5YwX2WWYEsKQI/V6yZehp++1wa/HyXddam+s1Echq+e/in+CZS0IXFBBNRU/rpweFlu6B4Hd5wKMv6U9zrIih6Fn'
    b'Nlholjja3BSvFgicP3/krXBCRlQQNCU5HdIch4DRNa6gNRUtiCIG8YZDfUlfDpn4blnOa/i6YDFx0wOGvhwkaX90RDsI6Cfug3dO'
    b'4361GW/C6c23lOwU3LM1iEy2bAZ2Tn1kKEqZUZgCTJAL0vBF+0GBoBmQeI2VnX8JxzR/goaUhfJzZc6il4TLNJZJkhre7UBGHxEq'
    b'LDgZHK3ixqHYDNRLeZpyQjyMakCYSf9goihxSQh7cA1OoF3vb4Xjrp052exitrI4azpoN1bPGy5KeYmsdsVJ/vC2NfG97nCZvO+i'
    b'w7MOjswqOsRr3CjQxafWTkUvzQJ/PvJREIDGGloda0e+oD833LuqngIb0/POrwpp4Tbr6Mn/+jX21+0RrWYK1ojGcA5a9LhXGZpJ'
    b'Wq0403OranKvBDs3KPvrQprIfwY9cXASvJQ0KHc5H6MbrUMie7WFO8FWy/YqR0ZM6FQzti5JgUjUNmOgVIb8I5FSDMjpi2lFPGDF'
    b'D0+GQT5S3n5AekAJDS0lueYGlriKLJCV7UmLhnBMzi+Jb88u+5JPL+RTyC9Ki7SZxFasIT6NxDP1jeazP+n/2xezDt0CuTFUBYUB'
    b'vZp0jcKc+EJWgDHIEjsEOUp5dJbjzu5nyIPWu+lluQwlZRLkZ5E4SAAFZM+Ip5l2Mj+BizpLj/VeX9PwqPIl29egs9cB3TL1/zuR'
    b'aZq5FFSW7Jz3NzH7cTs49xjs3OKN47S7k1ZxvOyWq7oxvkcXbTyA3I84kT18wLCQYe868y4NeRjNXE6Ru/lsnGFFMZVSdaVU40fZ'
    b'QIkfeQWJ2+USDWZb4voKsZgVv1YEQV/TljZkIkxaj++2I1m4LuTKzF8p81FnkVJk8T2uw5ce2ly8Dvw+R/JN6slhyuYke5OFezYh'
    b'jL7clO+1qrIc/v/whOu0w/yLo4TE30Yz4Ai5KWswFnh6gxuYYIKR8H2jQAUhxIodMqf9UPdbIbnmJWdHBTl8+NfDDAAernNFI9wO'
    b'fq/fHKUkCtJx4eYCQ/31QF8/vM7Kf/MPdHHt05Fuj4KwfzbuWhwNZVIKvBT86EdH2+nFNA9YsjyKWHf0ob0XIAw4DUlmZt2zTIJF'
    b'5rBHuYSgofvXKivFw9UEgJi8RKxwwzdqu/lz6z74gI0Pfl0WfmQGypzoV4cTBrzO4l2NCMR+jNduXaEY1f43je6aTBP1qLIWKoT5'
    b'5OhSugWHGZW96gZvhDgNFuUNKoOdJoOE/5aIWwMmzAeD/YGyyW13aCraHSJbRbbDFTZuwuqrxckM4vghrTNOPMSkQuYidDMCG1xD'
    b'bQwLz8jmZqfPtWAsdoCAIor0WvMLTxe1TIhZkkMh4+j6xSHyP7Ovxaj6HGUQ3ar16gbiKdarx9qvr2MvIMnQB2TgJuWbVSuGJQ0h'
    b'ALcqUqDwpnpnbzSf+o8iGfmXJgJAjgLjC6VHPkKHBF/ZuEbyIxfZ/dO/Fai0Q9U4WQ/zsGEPdLMZzP9Q+LdWITVlAIXoZXUs+oCq'
    b't+LP35euyL+AfFsBjbPAcesbasozZmspsc4TTTLI5RTCqIXpxagKki3jwa7GU/IvPnao/ywCovrI+rA7VAI7qZ4D4t8Xsh1vg4sP'
    b'7NWn1qwqxncrYNHh3gYO65vjf6iYVTHgO0YzEfJbfLIsRU8GqGis37jLfZopFMGWPEcKk5DlPSjjMfDCB+wicljhA4RD4h4gURQB'
    b'hi/u8EH9UyAVgp2Wr9j8nyx+V3XOanbqfa1P0U6OoYOunyxdlfDNUcSLIfRv1nYTiqmfyhhQoV8K+y+IIyyUTBIvYcoutYIWThER'
    b'LuvUNp+I5z+ReUf3abbhOkM8Cc6R9ixZh5WvLz0X5lavZ2PE64gSsFa3Nb/mC2W22mu3L8iT5QdMtZ9ZZodZ3n3//y0Kg9PPhwbf'
    b'57hSisIQiEXcEXfeewJYDVVtibzq/HGl2fPWshmkSp/uxh9rW9RF8zFzGlISEvIe6DF6wSmOVKOQSRa6Xv3+z2xLCRyHKaDe5nJE'
    b'SL4bpTM1ONou+qVGboT3I8TMTfc4OuLQE3cuJxEfoM1kaou+Y8YH3O8r0NT5qQc0IPlfBcqQLsecuV4M6D0jmkL0OqB7PHcV96y9'
    b'EjsBNKA7EQUB3zxayjiPtTRYT6nHGj9p+svLnGk3DgQ8svOUbUowWWJJ2p5cZnAW/Yb2/P8ftyvgV2/j+wpou6MzUMdV3dV2q5wJ'
    b'iBDb+3le6YAWsi0hdlCiIqcXsPJRAQnzyNFINylr9ri8EsALPmZtGh4EMjst8YiI0rCC8l+FSPiv4n5azxdGHVGCaLL6avaJCY1w'
    b'RuHKtY9K9b/90HBVWrJDkpuDss4rpaeJCNekS7XjEJ7E95d68OAqDM2Tg7YA4GdZeucZ0MjT/dc5JG2gZ2AHBAmZapMELPz87U85'
    b'bttMmvSloEod8TFsmWpehOJCXBGDfv+pzkerVMBXNuI7vy9XUHuTbn90yaMrw7Aw+uy8t1HsgVbgawrG+NCikxl+JKQ8E3JbGSBc'
    b'fet3c7iIaTEGvf688E1mYM/w4CoMq5TvlFqqLHq2LU3ypbS6wUz0nNSwHbf2b2U5s7IKxNylS1YyzIqza0+EwYn/lVb198sOTYEM'
    b'B2wvcI0lbZ3BgFEmuGiXPR8uuUM3Qp4SnUPgWeUAptW45PXNdeTAFxI9us4mHrJP6/9GhlU/e4KvEZdsIydUyZXM0qD9X81B+7Ad'
    b'AGV3X7lD6dNfb08nF1fc6Ztk+rureayj8fPREI6/fJn7SmxE1XDGaIJS4FA1T0pFOpilHEl3sfDpc+t1wozIGAzw/+oMhOJGuiTk'
    b'RdHx/ez1TfEgwEcihu9PMCp8b6mBZPqy7jVppJCn/h86g8e00U6dKunczcd99Jnrddfsvjy8/+s/qEuAZHTzRVpQcKHhAdye7x+y'
    b'63pn3+TSE1pP6b12F7ti8INvqflvCMp1GVLyLhqZhztiYGJNKNOR1P/4vsFOlnTIDiGZuLGDJ8S7j1nSi+otkAtIPFMJqNiqXUMs'
    b'qKTn9i1b8tR0GaaSF0v3oiRl0U47OtGT2ydKYQeH+GXclqEigaRN/W/fM59mY3JVX+eCuQCvhbXdq7/L3KU/5kDyR5HND63DxpcD'
    b'1AVFp6O+UHw+fi+1u6czJCf2R4NIk9w+N80J1gzdKTjxrsvD7IzMz3sTPHn4M+wSm0LR0HW8emkJemj6KJaU8W7A9AG8nOtHAT3B'
    b'kXGwUz9COs6ffwbfRdaybj0O+pu8qoZjhyEMvfT9WAQLGv6nr7Ag/zxemGdQ5nqOf745fWh58N8Pn7hX9mfAUUcRJL/rfKX2e7uw'
    b'kbHT8w/xFnRWKb6W6o5jVJnDyD1Csx6g2k3hQcrKFnD+RmOuEdfakf6uYLLdTKbIgjZbhaABGC7P9OrYFDUeM3twOmqE19wKdDcH'
    b't3mcxJSUOD9vPKe8Txb4p7wTcEezsaQbKv/nX9xC5UxeN1KF6VW7NVbg805+x8HAoOWA52+delUhb7WA5RlMiZfY3Fnrh/VOk686'
    b'6kSJanu/ObTXeUwlw/SvxZg4unwVcLmo7b/PAVULFilpMWj4jQbltpnve14GWShtEC2KonEAcDUL9Z0E478BuezQdYZwotn41zj3'
    b'EGHuCwwJKBIzWcG8I4bhUDPEGofEf8lEbMMNR72w3p2EcUQ6vhKUDwVlX6Ra82u6qNfF3QYkoMyXyhYSHldseebvn2vfvLABMR+d'
    b'x2RWhIwHaLYH7OAU/A7+nmplYaWORrO+0mfaMTNrXMTpav77btvvMqOGlO2O13rTth+eCye55VljU6/L3nOfUYsC84uBhO/yYgBD'
    b'qNOzhL5Yk9nqStEHK+I/kv3HdAQIkuYbjxKE0MNBC3cFza007J+yduCzi+dBpPftJziTgmsj0Qba444UKarQb+iMBcRv14vbLzcN'
    b'6PrKUXZt9ulKGqM/sEC3+FhSQEyofjCm5u5LOTQSLCoWWjJHZ+qFT3+pYN/QZONFS+QAeW4FAp5ZALYjJwvt01qsvx85AWtoPryM'
    b'QoS4VNvnFRqMA+/h014b9I8uJv5P0vIISXullERGDo3zEgDe71DBSPersvz0+V26GiY06o+++WujrsUak5xpumMrLHGGIaCCmVBD'
    b'r8Fc3TrnltjTrKyp7kvlkzfjFLNRFKLHTJssPqARgUMDH0BGKbLiiF7g6KQHVev7vZG5sd9/NNWG6bBIUCV6MgSlzulZqkESFPek'
    b'hRjgnT+6vRHpvoDuvLhHVEA6yGDRy0HcH63zYWiL/x00YAfoB1RDg2uia9sn2RlM4RIW6xXq7Jse581zz9lJZsmZWslu+5MBZBWG'
    b'F4RZeXerPdD5Ynpn+zPYAUE3H3G+6r/hF9EnEzSgenPF7qlomDer3+uLomz8sujWz7wvrLJ/ivHiamrQiULdO+ogpysIVxFTvOxG'
    b'H0vQEJLG85+cewBzifUZcdxs/co13FyUZLfu5+LPHb67OWuOJegTP4Ed03k3+NIIGHHb0SCVZCA7V17YA3NEKR7eoU37KpWadhLB'
    b'liu5lUcJW+UHY/T/O5HhA7a2A1+qCLtdWaeDfz0Noz7iwMFn183qFSgPk90Jk0HaarJbr4ryUYMUTgZXPM/BKWqQOkm1dO3Ewg3J'
    b'tWEYAIzpFdSHyRMyftiX438GnxmYgTTufq7dqEItjiYCVawEfAqQpEh813nSrHe0LIXbrzi1t3shd2jjKuyWBtbWlR9kBT90QkrM'
    b'92NzjFRYjf4thqT/DytUEKIrx29kpsE0Wtr1FBvovKYON0xAsE5cs4RJMiqb/YNB2F6e6i2idsgSfgXSvKcK/gXlaIx48ex89FV+'
    b'udDYxBEfW8kuoUPZ/5UQfV2/ASHc7oJvHcJZ9JvxqK0b/D3M50T+iHmFAgH1uQxFD9svFEV4/KB9TUdbLsy8lrJgQn5GmYTPRQ6p'
    b'eZPElTfhf78NHkQPaumr2zGSz4yy3c5WWNOgbc3RQpwrFa6FpEFr4x5zGh22hQ6xwPDthWSkpqXI8508LXnFmPFo/R9QsJ1td44F'
    b'uACEvlczxWSVhbmS4fUZrs6yzqEKGo9LPBsTIBELauBmKZPk3tmn8a44Ftge66+hy296Nv3YzBWePZPdISEPq5XBxrJWFaGHFO/H'
    b'eWwsvp6R584FlDJPh0OxJOHlnyJ9yIV1XY6J0ZrfCQYN+Ylnx7ik6L/jSqIsspBF5Xta/bnngYODo8CKU7E3ro0GqHeD9FygNTF7'
    b'yguoZ5uZa3BHFo/ZU3bEy3f1m+Ad0ZwA7RjKEh7T9v7++tG8LIC//xRNDbs9Z37oxrd85+Whv7nFU326+4RiUSSK8ypx04hMnbM/'
    b'9QJKzr+LV+ydwOWCF3EvBY9BMfNELw7NOgtoB5Cl9Zql9Wog2HC3rz4n7d/OyoXEdZd48Uwc1JfXxgEclJdWEEiYa1d/9wnc9dth'
    b'yVfPvGfnTIpXtjKjELXjLy7mO80tYTQP/BwZOYAlF8njMQqZWrc3wcM5n8WypPv1uwMSEwSEn+hHnVkxABIgt88ka2UBiZ/ef6g2'
    b'R1I8IWEy3v6rbwDmvbscIpTHMKZaLEpguuZeFdrkW8//qlfRtqJK5EhNgPrt2qPjoREA8NcGTePLdSyt+AEfYgGouhM9ubvd25q3'
    b'YnxjR5MXFU2f1O2zIkfPcuG1lhQURywSQUE0dFs4g5vE3UNVq7QAjMiQh5PGLwS4+noTmCDfXKxqBu88h2el18a46PL3b2pp2aPP'
    b'EY3awNFkWzbCXze//BpJhNgMcyZaQdMXh6Nq6alaKRCEmDbXx4g4zVL0VIporwM6oUWFVisrJWxCzrKu0uonjuVdptfMOPF+f7/g'
    b'qadAK3LxSv5PJn76wzX9rlegaQkGVPMDJ8LZJRjtdiW+5HnyzzcZqtphozuf/AZXoT8X2BLaJAGJHZ+xBIiIdlEExJt9gef79cNt'
    b'13RMt2jvcMWNM59DzScNCh/SqNr+MxTkZyNuZdwvPmt1TddtM1dkxfrMAcSwa1fHw9FTKNqNOPvyOOsl1fr7ksDgR4TL3o0dWCeX'
    b'1B/9eSDtLC7egjDdIm3AhfVXvLfCnB//VHHLa7BKnxAq4tJJWWFqhxV2qfY2wuevlamteMudZPcxTCKuNlzeo3OEhjg5h7Ac9u2Q'
    b'I1pVJZ1LePlujrMYTAYPiHKm5xmpPOocSjcJPEKHPfMb2LyLN3y0MHiOWiP6UMgMVRKZAjlgZGWN5JB/UiSWT/NqBS2pUbDQWErl'
    b'8fYMZrPHNM0KoL1QFHHc/EpTf7R0N8Eie2LlxswlxvDAQiOvb6uNhOPb9HySXv2dbV1Ic90gx7fBDrmsr9tB7UWV36UllXx4j/6K'
    b'K3vFTmuJbRYuKoIpuHDJs7w+gKkky9n5oLWf4xUVgGTSKOOG8Okc3wuaga3Tr4G78wHAFaqKidneu9dtZvGPR2QBPaLIcjEstb9i'
    b'AuRg6Q/HRWKH1uEL3Un6GteKLdCwKUzCxvUJ5g6z3YngMP6CG59i8MfX1y3b/d5vZf68F9aj1xHN0YraAop7tnReK/xfBJ1h2wHm'
    b'da73fwsAMbLtNfKy4WqbP4OgkeCEOL8EUVvkgtMa6jlwY0MDZDOGTFf4KC1P8lXY7xoZHBEKTqmbosYERPtFotQAczgONccGDI6M'
    b'z4qr/ck6nhjo7cuGRkYEcfWxdumqnhGj5pZ6Y6gNtIFTbAxhYwcQtxGBr1R9ap+GjEilSVo/v3NxDuFsZW+a+RHbO75b2s1chPo/'
    b'SYavrg3Qc2iJ86ep3k8eMdkbJ/1OpXCDDWIAwgoj1qt9wS83czG7RJoTsmUhvUtpxs7uj6LmvZqpN2GrA4P1Q1ZZeaHB51WTLODY'
    b'ZZz5bje//yenI1jcSs5MdLh0jn23c5XdYb6kLoYZs88zuujO0k2wPuNpn+oJKrdR5aknOU3tnTHGml4wttnn8QTryZo7jti6deu3'
    b't23b9ozpj9588z90NUwlvLn1P3yZcu++++6PRD8x/UD0z52lb1BH6b4ednIl8Awq8y9Uxw9Fb/j4L3/84x//jrNMLKThv12aupzh'
    b'30CbFhGD8qI9K+GrPeqMK8WaTFCZYnf+1HnPyQxgWY3xjRxGhfLpypCAWFlShXbOEA6G8rBd2BVPe2508sThzTffvE1MAzP/3Tvv'
    b'vPP5O+9sIcbAR2KsSr4gMK7y/5Ky7Da9adOmIH5v2xaBTX5ata4yEDoqu5k6qJv4B/r/C+7XWTpCef9AdFIU95KI/6Jfif6ls04c'
    b'PLSG4btus8/Qm6E0bb1kr9tUVUNHEPUz/B8G2AWcoUAyhNzQw1deY45U04vAI+w6dajs1nYvQXkI5BkqmGc96gmXNWIQ435TjHKg'
    b'xICJiX5dhamldTyhvH9HmWnh8g5l/050E0EDISz0X4xdXSPRtR9WmZPck+tM91VJQCjfH7y7bevfcu3p+4g6/oF6+O+6+D+RQkLt'
    b'dYuZ/T0ndYWH8TvMW/uraAHKh6NVxG5BSIhHCDJT/7qLqhCDY42NKDW+ocpRclX2GcpZOGiYMfMFqG42/o2XZLWLsRk7AfGbxS0T'
    b'M9SAOUR/k5gb5oEsKLpqEN/ftesO5fuFBUCidzxUgcH3JKEBUyr9T120LVwngV2utbmvrgLCGtHBJBz0G0HA0OKfi/6d6Br1Wkj8'
    b'Ck3FRScGaqf7aL90iE6qDPHG4+KRSlvj6TqbrM1jd6gUZHrYiO323KujzlTeiEMChfUZOEPNXDwybXPAZ+KCJe915osZfug3QuOi'
    b'x3Nzpj7VCTHGD2ASmM6M9z9EN0WVBYSFQAxLzGx/VWZeDxHOUJ/P/6yTFsE55dmV7sn3EdqIKP3vKiB0X9gc/gHh4DLv+FRA/39I'
    b'+rTgeqeS4Bo3qJ3uph2LNyrNwik/9ohevSaxPcTEgY5QJfeDoQMJp5spT6kcruLpZSGgh2rUHJRGiDusvcloeVTXaBhOKA3hsUk0'
    b'ERqEmATt4X+492c8vkJ0ssRUXQWE8vwrEXlTmc0+VUBpuxAOPdT5w9IQ4K9Efyz6Vem+ugoI5fkR5WF+/f4HhkE+FUDDUboEW3Gd'
    b'n/rUxEDtd6XbMr4/XfeWUZ4NonMq18OQvWHmArfqOdceEtAi9pRvTtRzz479QeVwmLpsrYGYEa91iguh82gT7B3QdcuxUYcYA6Fw'
    b'UEz7Tf/3mL+akVLnlykfeRPz/nufKqC0EBCJWVWm6ywE9Yh2v7n9P/4vkH7/TVUB4eHFz6avWTxHPF+CNZvTJQFxehKGGWJufBxY'
    b'kbnEmu9JD5OZhWsrJJz3tDXkSu3a2nh5qI/tYVZDNnaEpBUzGiwlTVpET0EpXP4wQsbl94k6SlqGMspzDpdVvZDhrlKbJSRmE/N9'
    b'UYzSk4BQnmYN4hc+FTBzn56uMwTE/2zuzVuhLABU5n8V9SAgYpjySxjf+c/85Cc/+Sc+HXCeX5Se9W+6PeuoQ+0SY+F5u0bHUgS1'
    b'UXx50hQmIRWlBbe0u611Z0uerptIUYfy7TXfRAfNCmifHh3oxgq/CI+DVvtUV1DWvumoYGgfbV2qkbCM5biOX/ZhXW94a9znAGbm'
    b'ngREWVXXMdGPtm/f/nuQfm9O6UlAqM4/cvFKUJmeBAT+DcrzUUlAnPzh5t2/7dMBC4ij088a9/VrnsWnxw7WAI5aC27YKc5CIkWQ'
    b'gojZupIOUoTBn6HFp7bprXKxjnBHyVToLQuJI5WG+LMN3Ri2g4sWDhAReitZX2Fw5d+kl9VxUZbyYIg5avWLl7J+EkPT9SMggPLt'
    b'mp4tCEZL9BFEPSl9tgSEBdNH5E0Cgmfz6UArASH6A58eNzDc3uL2eUEMOyPik5j/K2rnW3X+OoLCwoC9YT6lHJ2szu/qYcXmccqY'
    b'7z5W2dHdJsF7YHCjn/pBt/rUwFCdGCaTfQL1q9l9FK1jIhZzDSAgYOCDohjPQwgMb+hyTXR02tEp6vy7XntqleltiDFtX/hV6Tlm'
    b'2BcaBYTybNv6t3rWBjvFmADhsNqMepOe3ekBpf+LsuqP1qB8dIrYC4jFis2Nlcsrq2oA5PX10orNvjbtmTXoJovdg33j1/Uieo7C'
    b'WwYSV/Wwy1CSthglC2ahfv1nRoOYEhBqWt8hwkcB/QoIAMMqL96UDCl+KmJDl/CH0PEHJeb+Za8uzirTjw3iNILKz/ErtAqfDqge'
    b'7C1hgyCffvd8XyMCBMR7GmLQRvFDWJNsDGgS+h8OTM2CQ/nv9LDkLn47uSskHFjYGBq7ee2jVhrLyEE3Sk8f69A9JjrW75hIL4Hd'
    b't054zEYMy9WpQfoFEZ7rJloFwoOPk4xA+hCPRSVjiEEERDPKDAwjJs3ix9u2/aWTK0PlexIQQHkOlp7jWrPWUq7TAuIoDlo+PRaY'
    b'DmUQxkJU/k0wrHt0OjaGxUeSTaLf8HFNQBglm9+n5rPhBKOtG35R+93bh0eXqJLBJcESlXBZ1/1i2Uik8IXQbwLKXPQ51tCzp8Yy'
    b'CQWCzZxwOq7ZY+knUaeASFD5mAZ1fVDPlm6V6UdAvOG8uvZMRyhrO3HOAuJHPjUWoNdXO2PWbT8aNGm0RdEV2yJi4ZSOZ+nUolAJ'
    b'Snte57r6RpSBFqIy2C1SJ3wmXXssoBcSC6tK6g+h6WasYGsH5SVUd5ry3M4ww6fSy7/ul3+SIYZPBfSiCNR53mXH0tOyXwHhWYM/'
    b'ppfmN+N9yinNLs1FL32Ga7hYZahcPwKCRVpxbZc5k57FRszQavycuGGPjYESzVhtbIfbImELijZOh6b/p9Fq3dNv8akCSlsGf9Cp'
    b'VWVw8lGviHJ0wBjrx88PSDdPfAdeTBgsdTxQNWiF8uJqygY6DTtbq068Nq95GIGW0jLGns5tR4tQ+bEMMNOvgFCePzKT4Q59RnRa'
    b'9Gt6Z+qycMBBqpI7fDNUtmcBAZRvc5pd8fPgLYp95Jf8L2kPDW7YIw4Cvmy0psw+mjMiPSmdPTX3uf3T469Pw221TXbbTlrGlqr2'
    b'B9q060vToZUXgI0UdON3iWIKRsfwjdBLXOnTPUN1IDROWTgcYBjiUzOg6xz0i6/sizFKsID4JbMPdr++VlFALEtlmikYetvWv1Vd'
    b'/8rZe4Z7/F9Tn2dGTlYRELo2hshdopb3ZqER3pouMvJIM3ZoCDrudfIMxBBkOu+nzrsPrVfH4x4KE0Cmktej2vWTyhsekzpCF8Vf'
    b'lVwJRhJ+oFinkYYaUv37srTqpb7iF0w8zLazFL4mqtcNXasIttGvoXQuYOs/AVXoZaF3qlj2JSBYLs7sxVHRL01oEkx9/qCKkOkE'
    b'T1um2RHoBz5VCcrPWo6DFlTXfDyIXWKMDJMYCFeVmDQtUuyorapdYmu47I7rqjvOs1UZXPkYWpxKHS6kazZo2GMJPcgG2wPSUIPl'
    b'2v2Ep9tr7WGdk2ZAH4GZjbOWzDudnHzVcf+eiNWfVYCQSeSkkQEaBcKGo5PGBu79k5/PG3Rc+v+xO68dXdYOMaORNAfipzzuU11R'
    b'CgSThhb7Wrlqjx30IHfpRWCE4aGSG3bPW/urzGFL35ZMjmaic2kIghEnekunn7Ff/P7InJHRJ9SGsCvsF213Emllw/luCYu2w1+d'
    b'Z6jMrFvlmT1rH+FOLeIalVaFjg30gFh0YzGXBUTPDlSqY6slL0ze4DGpND7QRQuBDxEKTsf9+ywS19ftacPhjIyWiFAFM8IUMPN2'
    b'lTaqtnqwnQG9V6hOFn4hEGi/o7sYa1DowZIb6idWlejlu65WS1AZhglXRZTdg1SVkFnOx6BeS2+iTMVUk44sBT9VEg6XkuDIyBgG'
    b'1BaZZUtBjo5Kax7IgKg6FtG+zS/JIaoYOk8U7EB1wEONT3zcU3XqE3i8F/sVUh6hYK3hul7kRqUlRxXUwOMebqQFZIfLUl/5sVe8'
    b'OE7Gy4zZBbYytZMn1e5wTKo006C8TF+mLfpPP/roo32vK9G13zCfJOFwui7NZCRhpjzrh+3LHqEPwLJYAnGwlFZM/9D6smbAC+Rc'
    b'Go6IdqJF6FhMeep3aBci0l90ckZGAbULOhnaV1phyaKqSs5+yreU/G6DRIaqbIxMUDkCNZdnAK+p7T/q05MLS+Pyg98gzacrwz1/'
    b'sy0CA9ABS++j3r2LYQdjtzDq6Hi3PthB58FPY3znkTOGBrWNLe7INot2eJbiaJqB02/8fGDiloGRlE4ndCxpEp0Ml81Q/gidIKJs'
    b'2B1EPS1XGGvoYdchHMSoaa0GL2Mgq6zK88EO80Es7REWSHKucbycx5IdDaKyDSRj/kDtgkVX9PwnnEQa6y1oS8nG9bqoY6RqnacN'
    b'El91TY9exMnBME1pYneYiFAGlWB7RIqGnYyW7FHY1/gK6azyETlYxzP6sLEoRr/XpeFFumbKI5ohkNAmJLgmKjpVRu+grbiTQa2P'
    b'TW/1f6X+YwsI5zv9xyDJ1GNH7aBs9+oGt9Hd5ofka3GiX74Ya+gFMMZLnmHJaMm2ez05UalM7HloVa4kHOJlY6dgShW7xQ4bLc+K'
    b'ZggH5cEBhkA0DHlGJiJwxtxAbWCFO5MP1aZe0pE4JMyiFSuE9Zsdr2bEeOgXqodQilwzrdLsaZHjxIHe2i+Bl5E2592gU5XVKWsP'
    b'h0QX9IKLLc71gnGQIoYEAgHBQ90XmjUEBJLS14lwzU5BaXb4dMaEQx3Tl9Ec/beA2gAdD/aH1C7RFvB+3KXjKrW1J/T7ZZ8rnKb6'
    b'heoKDUWUjPdcq+M2ffMCehEN1lq/nJ4MMsrPuK1hfQYv3MweW/vpiABpsAIrDUPSfvtQEPILgdKTC2zG+MKdCLu1tdQqAYJA55Kh'
    b'+yptCk3U7ZT2AlOzAdR20Tq1nZ5jQuoaGO6pizqTgJg/RslusPSMF+OXA5O+7NO9Y3pTngNoBBYOV5qFg+pn34ILHnZgSEoLcI40'
    b'jxvpYdBU/Ddj3KH24TZ3yUNT2kdbz16dR5NgP1h8Ih4TrdBvAs8iXEhPxnY6mZ5iM6gstgzKUR4hxHHGpkfzHnopG8yg6SVdRbL6'
    b'dE9wz3DJGgQBQYsAt/qNdxqxKkIg6RqM+1An9zh/w1oP/cfVFaMmTl7jE7UnoyXcNpiRSMPJw0rruMW+8uB38zFlnRRQGhoozH0Y'
    b'4aH21JOBm/wqy9KAaPfuzOisRmfTm1GBjYpFnD0Rx8udJHs7qNxTFjZ4WBYqn/4zv3zE18D2EdKeBqLfjDFnhO5S2m73MsyBZy1i'
    b'jMG31Xc8ba0Rg+OqKrMMyveabVh7pqa+u9DJpL9OutpoP5vy4jRIe6PetNIZ9+zcCbUDDKiXFEMDXpqPF/UBegpAqzJJSyi0Af3H'
    b'Eh07G7nnQD0MSa3jTtshGpaSuwzpV0Tz15o8xnDHc3/q/fV7vb8/cUUa/GD0/+5W/grKj3fuWYSB2sRB/SZeatqan5m4nphaZeio'
    b'Tqd2jnBQvUyrDhSvY15ALwmDI5I0Xl6/QiLBH3eLiHog3Gcvu0cgTP6LIgQAPUrxgXR9Ylt+6HxjGZlqvkNMR/CgAzqikZ6jA3Ic'
    b'ySN0FErf5awYClnnw1Cypeu98sauWHQklOUIU4s6bvbUDLfH4xZSqX23NZJmtIBdpAtvMr/EC3wkZ6kMBIvKElAUpxci8CzQMXwe'
    b'/JE+9nV+M7U5beR8j3lwXZMeo/OYsKKXXMbsQd8NI+RNDyfoAPBjCI3BY/8IP6Dj2ocffvBdfltotN3sSXnvVttZLsJutUztpifN'
    b'we36qNtzsjlgg+hoA8loAffgyZGq0CT6ERKUaS6nujA+JnsEzlGFrUN509ACraLj0ML3idGL4UzX+IwZwwffWt/jBt9Wv/FbWNos'
    b'xJW2RhSzZm5bTDOuFw1lqwTVG2szmtpzX51ehgHz6QWmaFTJcImQqMVPQXWtsu3hiNTP8OA0w5+3dtF1LprexBsPH6pi8MqoHwwd'
    b'ygJA32KnvSD3tvsmHmocSBqG2tTQ9rRU/WFzSO3Yxxl+ORl9IAkJS9wkeXFMad6bsyfQqKjXNoZpY6YamdJ2ecFX16GFzqOFpHgT'
    b'M+8nDz2GDn2nl/XuCT4U799GyeN8V52bEYq+DLUlpjwZfjC1PiOUoc4/IiYuvHP7geolDmUhHNx+z+vesuZQF5KQaDLstNyLoCoI'
    b'22XhwPqLWLJLmn6T1rAJSjugPbgHOtDcU+neMJBhBB2/TU3GCISU9zT0PiexX0UIfn2frn40yrvSzHtZv6cNjhLsKrtcaQw7Pux3'
    b'uzzVx1DnfBIOPrLrd7Y51A2EhF5uYeARccTPoa+9NmyoYjflN/hvA1KK/bcmMnWA8iQnmVuqo1E9VQNTesSl0LmNJNETKe3+KvtI'
    b'ZMyE3h1xPJ6mHTgpoHS+A9/t49Tb6/d+C+62EdATrHGkxX77VQe7buOslPa8ONSPgNC94qlLmEPqSJ0a2+9lzWFY0AtmCvSwJXHy'
    b'WUdYrO9Hnac+1fVlj0eL5eKirp5sakhvpaFI87V17gnfG16cS1w/ajACJftT9AG9t+S/cErM1uzRuMnfLra303GVBQSrebt+S+WJ'
    b'AC3+ZlddFu1hrahr+Wbo+yftg3qS5sD3z1OZwwYMrRdN2PBicRckRt3FOWfrCWp4zE0fSUMY1992cx7OifDERDg12B7cIx2gwSJE'
    b'SKPnE6VVgQ1DDv0niE3LqETzFXofTCeygGmnjrE5DO9Q/2/5G+EXUwwfEBhKYxNnBPJitQO0TWwL5J1hW2gF1YcfRNIajup6Pff0'
    b'/vbMhKRvnaYyccrLTlCzgFgGro/IEu0tSTjwIazCMeZvy9idgHCBoVX+hnsj4gC83GojFPI5TzvbA0KGxhr3ouNuGrbvtaHB6j9+'
    b'/qdVrieHm0mD3gHa4VP4JOh4lnfl2aHj1tBu4zff2UxHnI9iZyn93+MZqRge6rjFmgDbHrQMuEK62lLhPq+8O3T9t3XsWWug/egb'
    b'7mrRJomLOpa7zI899OKZy2YNBR8iqXJ9BQlNoKwoBRy92azO2lZxiUagfM1TY2zLFlNnCBESnJ89FFPDLgfPRbWl57uexrmqEwcf'
    b'hMZ8UEdD4LvnjQCx1hDiO4p2iNDQwm5DL2/mQ30PPwcdI36I3hsGQTQ6vBIXwfw6fmghcaBZSFjraF6E11dYN9eVfBzKq5K3dNpp'
    b'K2MWoI/ApjmXLa3LMxx9bxRMg1Edm6Y1ikYNgUbqRqzx7UztwQ0jbA9OW+m0Kz5uisyCfq9xrxdenDQm/T6Dmktd+r14+h7EJH3Y'
    b'WEYVZl6EIBS9tY7v+V1gOH62maGBzqFlIAAIB7BRx3Mus9vn2NSZ/6Gl6RixRpznON+OuvV7rSjtX0Fs0r57eNXJUOiChUPy1UHo'
    b'dzV0Z8wS9JFwp44dtEofid5kR6l3qAWqcwsNTg0tZj8SEBZKO+gei14t0vSb8SdaDr0hDWcP5xAGyn/CQiPsGPr9gP+zkGiRhN0j'
    b'bvBs8jrjORzZe2SB+l5iyA36Tst5J3oWbAR4qRYamhmNZz0ShdtA51/3jMMW13PK/w+pjrf8/o7p2in6dKy1IQ/fDUZGMFhoEAim'
    b'P01teqaKSGQsA6eupMH2HBMiYxagj7IEBtWRj4RwSGNAeo6+Fnq1gq6xq5WA0DVe8fUwXobtQWlMmX2KINBv1n8gII5yTmkECiE/'
    b'PVjqRde4V9vNfwSGflOGXrOhl/PQhTgEB2EUJ88qEAC6trStmd6Kft6TMCzvy0xMjI7QDPT7AOm8N/9P2gFa4LSfwDQTLuUa8V/g'
    b'WZVWLK6zNrLPnQPpvK+PRYXxGCGk/yzYYyaBoctRXXdFud5eoPIYqffxbBZIqa2dLO49Y/SgD0Tgl03+aFAh1dUgaglEq7rWuVfH'
    b'VfYZDwvYlzFt7V6olvq9wYxB3ACWsjN2Pu1zW2yEm56rn2YGdj5H+EQ0Lf3HCw+nrYvNc/FKW+O6afBtVWSYQ/U9L3pJ91uLa6/q'
    b'YkYBXwGEG0x3GGHm00mwXbKww+uV2QiGSiyTTsJwte+/2EoOA6Wffyv3rHOsccEY2bC1vtK2l+08fAMbN4NhzayhqZWhNNoH76rv'
    b'EPJ8c9WRtNVPSm2NKO3zL/r0OEIfKzbztXAoppz4iM2M1itUx2I13hMeSlAnTjqfJmNYMkrpd7lHTLEIUD9JowdiGEFvFyqu6iSA'
    b'COexn6Sw/RgxSbtUvm/3mufNCC3VWYYfqodx+jUas4Uaw6995boQXM4Hw7PiMRHM2TCFC8QgK5T+qYUhPTV0C8aJDNOCbp+FA4a7'
    b'ltqNrvkdfxcMhTHNqyOClncaw8T0jpWXFZYFU9NLK53r8u4L4ajfr4mum3mvk8+nBgbahurcICqM4n7/CPA1rbSojBGGGiyeizEt'
    b'lgSEBQYMOtAYkUavOvCVSEuGU7TjcmPFQMY5xtRhhddvmOEC7sEud0DJtuTH8mHSij1E9Tt5CX5UZmr9T8ZNjaFbN0ydW49Q8HVw'
    b'GMIWcgOm070ebBJkEZuT/Incuzdsi2jBlEKkbdE7ftTvGcaOZ9cR4YeRFkafIWASyC9CSN5EWJCGsCKt9J3Wc470KFSCzqXZomKq'
    b'Eyid9/4Rz6BjLYZCXQMbF++wVVtq+4wZIw43uE0ijGF80GTA5LizBm3iXjXgJ1V3w1Qo0LkIta/GVQxtlMZUHlrDeREMVPhE6Hey'
    b'4hdMyf3pPwKi0CD0m/1ECN9P3paNE6bSuYgUrmOxIlXp2D2u0LjTFvL6D6MyTMFWslL0ktekoIU1GPAsDKiT6Eotw+/pXNICEIZt'
    b'hz5A53ebkYt7ZKgQ70FC1EktoXt5hm+q+2XdRcO9+D65/47X7waVv0t1hW+MBQLPlYTE7kHbT8aIQB+TXqXYNBjy7zPBKDVPIare'
    b'5N/QMDRQY8bbM/lDFLYDHfGmRBDcVIMs7AScF8FoMHWo6vq91ur7DCetBF1nY8qjvw3jbc5ZdQ9DqOpFdaYn//tusyLKg00E4Ypd'
    b'oaX1X+nP+fmOJy2lHXQvKy0g0kIr0p5NWk+n8ggF5Y1FWUnY1Ql9B4ysrbSGS9y3s2VMCtwbM+8evYAoaRP839NKC+gXakAY8ai7'
    b'MMAB/d/A+Nhj5Fg3APSbXpc0tnErdhYz82IEDFuFKAQJDVbXaOkKDFMpzylfY4abMT2vy58gAKvrREAQWaujVT/djzWdk6rjJYYd'
    b'Ph3g2c1QXTUIvXNsCTxbYUvgKEJ4IsQLG4L+ozmhFRRrWfQs2EOID9L3qt5m+DrMeCStIdmwICJg19ZOMkYQ+sg0MvwKZvQMIua1'
    b'B1JLAT0xmoDqbV55uMY9ZsPmPPq/wb16w34I+k/wXYKZJgHxmsvT+7e0xFsQYjjDSDejMZspMfDFMEHHJCAwvonf7/8KdSAMXKQB'
    b'Hn6EO7rfH8OlzelZ9dyo91z/SjdmUh5mFSJqmMoVU9FK22INCDvHM3oH2HeSY9NeZ0vCcODvBfzNWGSFcCrahp6BIzaVYgYmY8Kh'
    b'D43xD23ipoVD0iqiZ3WP1PdUWDuo3pfpfc30abovCQGYpDl+Aa7bOPMw54+WgVGM8Hhtg5ioYTPFCLPDuDN2L1dZfDM4j8dmEhCx'
    b'9kFHysAgCMu22w/qHPfCLMdVBJaFW+yW7jojnLue6yUXaQtsDmkq2ElRv+8neu+SMEKbqn3HKd0ntplDvgZUtjXs1zFv6DwfoYbB'
    b'KstgTjeGGHYoDYPdQRqOs9YC1Q0zMhVXzKLoGmkNAWr2DIZWGgvQcADa3zw0aQXVl9y9T7UawyOEOK98jN/vRFNQXgQPZbgO06po'
    b'LDP8CJqB1qB8bIN/zcOO9aTruN29/f7I2AHK86Kfqzx7UwwzRKd0z2/5PdXag6s+bCp0FGhb3EOso/BvYje8nKcv5znMIDTyS0mb'
    b'UMNIDlaoyjSgocVwUN30xjBmg70iQem7zfAwC8zb0TXYjETe0BCcXEDnk2EwmNfPz8rVv/fwA+2KqcrKqrvyrreACDdpMTTTgtzD'
    b'p60MiErXOL8QBgydcCDjXRfPpvvBjvNUq2cYFKqXZ8SnIb55er8WDNel1bydZygyGqCGsVSNkrFuMaVFw/HvK6jC+j8MVZNhBIax'
    b'GdoDUHpMBdLL0pM6mfT7GS7oZ8NQSOkwNxpAMfNRhtL3uHdPvX34IyAgdOwrLoXKhZFVdZxIMyH6v9NDj/CE1DkWn5EPA2Cxqxla'
    b'js7hIn9W+QaK/9gNusa93AvXRxhYMCSHJ7RH9tDIEZ8y2kONhEaMv0Ixy0FDciO6jKDQcdaiQtGg3ZBRuWOFqO6FtQXYCTB2Niw5'
    b'VxqGv9MWKA1ORC5Hb80QKoZP+h0CQvQxBsrI2BkNAokQeiqbFrAV0bWUhsfpQe6DczwDhNDw87wWFQg2rC6ue7o5AUGZBIOo0BjS'
    b'b90ndqeXhnX9jAkD6q8az4s0HBqQhUODRiHaqfND7210nbt0HXaVLvwj9D8WenmoMMMrFCcjq/xMAbKakghN+vngCRsEDytb8u7s'
    b'SUBQj/JuUV04VRG7Ym96RzrXsN5F5xBWxOzA0Mq0J0u50dIYOhTTucOCBSJDiXC7T4LBRwjbCzNDtQ9jMuYBaDhq0C/DWCVBEZZ1'
    b'/6Y33q/zz85mI0OAiRmJbbCylXOT7gmmP1rqrek5U6QsNJFCA9LvJCBuVhQQy6kXQgh5GIFGsrEd05PO+1G+WZgm/O5C3QtBfxBE'
    b'CPIGjcHEO1hdUWPKyOgM9T6Eo1uuRpfiN6QGl3woGI7gdbdqVIxbVtu3i2B+BBkGzgOihuGR/iMgmEH5tArDUF6EHeGQaB+CQcc5'
    b'X4+ge+A58HHhvq6XNQZR+mZoDPi65PiQGfVDDQuVmUaIyhwzHS0aIb31djEORrk5d6zRPcA4zBS0ZAq0Ed0rS6uXtdMARhW+d2Zt'
    b'GEaELweaXfompe+Dj8YqUS1OVRkZHaGGhnMTY3t65GseboT/BA3SWgUzCWgV9FjqdfN8el3Q+2UjJewf+IjgRNbw/v098BY9prSX'
    b'lb+vwDAZGQNDQw88E1G5UdMbejB+W1jQiIn+tFJp2Ze/D+j9ETGMbfaIVRFBgy0Iwm+F3/7PDlm7RNLgslDOGBG4AdOrMfxInnnR'
    b'gFNjtuDAFkDPt1ppxJzMFvQWwD9C7+c+CWAWZKGpsRN2CIIkgEtCAh+Ok6J1yjOvtw/IGHEwjlcjZRqSOBQYxZIhMxp2atRu2HgP'
    b'MgxBA3nOBs7a14CMC/QOYns9CQV8FhC0MQvhd1W8P94nR6Whte2gjI55IVXGeIGxrxousShw10ZYhGHTDb48Hw8xE4LzE05aRFJ6'
    b'lt6w1XqKSQDqv94FtgSMuWtFoSWIIqQb78jvJwzAJaGAEZjweBiLW3qfZmSMHWjMoiQsmIdPsQ0LRuAII0A+DzMQKo5ZkZXqWVnj'
    b'sGTsxtbTcSrZ4wN7zbKHp3evYpjFFOwNhEESAImUngjBieDYq3eADaLjWpSMjLGHGjlTj7h0Mz1XqNK4JXNswyhlZjkuZsER6HUW'
    b'Q+k3jkHfEJNJY5kb4cF1safoHnBrfkz3w9QpXpTsB4KQC29NUcMzlZ+V509DL5VnlW0MvURZU8iYn1Djx7eChVcEK4GZmLO/IgYJ'
    b'g1zqWZUWjln8Jq2kgiM0sGWgbeDOTM/MTlObRetUL0a+53R8QmVYrcliLlYzotHcjXMUxG8Ry9Ejzf8h8i0x4+u2wr5CfWx2u0b/'
    b'N4oQVgyNiNfAfcSmOL6/BhsCz9XiGbh/hmB7dB5N6dFsvM3IaAExySIxzQNiFNRpelB6XwK5FFN5ZYZrJs7BfPTGEPkoK8IvA49K'
    b'tBVmUqgTpoQY8hD/gF4bIZPSIXp+8sP0MDL1FEzONRKzK33G/ZAGpftCQOg/QoQNjTAwhkDQueyrkJHRK5gVYXZDTPSYCC0DoUFv'
    b'DSMTCg2GLXwuOgmPZiJfFWpVtkwpH9eHnMZwAmHEfSLk0I5e0zM8oTz3TKrxNSNjJMAwQMKA1YpPITjUE78BE+pIbAWGKfTSqceH'
    b'WWOIIgohkgRJOnailN+MjwaAAZV6qR8hxdDiiK69S/dC7Ae0gmdErPwc2jLujIyMXiFmpHdGZUfzEGM/IoZ9UsTWe9gN1opw/8ZA'
    b'uoUZhU6kPPhzEHFrrepCEL2k3wilCMrLdfR/UfZazMjIyMjIyMjIAFNT/z9vCxZX3nPkkwAAAABJRU5ErkJgglBLAwQUAAAACAAA'
    b'ACFc7u4fzWEKAACSHwAACAAAAGZsb3cuY3NzlVnZbus4En3PVxAdBEgAyyOR2o0BBujPGPQDJZG2JrJkSHKWNvzvU0WKErU49/ZL'
    b'onAt1nLqVOX53BSicmTVfJJbUXaXin+nWdXk74fPsuhPqee6L4e8qZo2fRaF9GV+kE3dO5Kfy+o7LeuTaMv+/vRsHbSXlXPhtajI'
    b'7dJ0ZV82ddqKivflhziUXYNfMKS/xKH5EC3uS09lUYj6cObtsaxT95A1bSHa1Lt8EVhaFuSZhsz3o2HCaXlRXrvUCy5fh4zn78e2'
    b'udZFisO8co74W9T9q6iq8tIJwnviRy/E9192z57r+ZQTd9e3vO4uvIWFhCUvb7sfdse4m8FuN/IS6i13+7C7KmvB22m357mFOMKO'
    b'zM09uA83h27m+SRQ35FbeBFBJb8dLrwoyvqY5hU/X1696PK1o3v68blj/uXrjQzDgRqOAhj3KY6r588sdH9CC+T8ssPflTiKuujU'
    b'd1lfrr36aq69+ezKQujps+i5+sibVjjKopNXyEp8HXhVHmun7MW5S3N4oGjXpoeLye1/164v5TecBIvqPgUt5cLJRP8pwMRHfgHP'
    b'ArmNrYlLrGd7+xieR+ETtLL0oO0LT5TcRscZtCGpDKTU/tqVfwuj2VBdEaAKKcM71IpPUR5PfRpS91CJHl7moMxoEGfv+oE4H9C4'
    b'zkkv8/ZMqxl1Rm7DjTzPsjy3bvTARIt9gZ7+4G3J4Xd9PUME5WnPs2sFrgN/dxsCeCDAdGGaZkKCjfBird8//rBD4DkKcyHZEMPo'
    b'IMP1KlSaL6c78QIiDvUeQ3g9B2GWF/kysDD2tVKdVm2HtVoI5TO/svLSHpnH/SJe2wMcYbeP0eTeyhxBsDKHrQwtB8zUacW73slP'
    b'ZVWM5kiSPCtCg2TJy2pPyiWcPNPiHASH1/fNJQWvGU6i/qRQb449+bVFMPgT7z80KHD/ne5DfTGgwuVEbsNO/XjKVECrMPf8Bw6P'
    b'm2tQatO+W5DKM0DFKwBoWXeiBzVbiG2kw+8RXz/KrswqATeUGLmO+ABRu7Ru6vkdEPlZWYkp9KcVSl9HlS1kWcE36OnaviIQ6QUK'
    b'YToLYrotiVGfiO9935zhw9xzbMvigD8cfu0bp20+wQlluzSgvoPcKiHh2ffZXdpPXWuhJctWPkIo0qZAWNhHaAnPQ0OcwfD6ZnfA'
    b'vU5UcoC9Qy++ekcNpyjHIsjpGqWMCENWc223sfLICOUcoFwuIhJ9EFysgwWDEVWwmDQ8phBYRyCUyPB7ikR80yCkv8ACbeRtqdMT'
    b'OtHuwaRs8mvnDN4FD5zetUyHic6GHqWcRUVhvnz/7QBn4Wo72/ssiuPQzDiNlOjn1GCQsi6YVL95hVDf56yB9KUtOASbTp4hIj+L'
    b'0cbzWFxNY85Tipm7KHwBzNlZ0Fgtd3kwWs1+S8gCL04W5gQO8JvEhcYvhFJgDJRT16egOM9jlJKQAnGwjKiggCCsRwjr3I8hB3ps'
    b'NwJ94oeB5K6YKan7OBpFhd4IHvg5Q0O9Z/BjW8fD46NY+CIzbxwGGQ2DyPunz/QCxphUPC2jkXqmfft/C95z5Yc4kDdn8W9Z/2XJ'
    b'tPt57eWvLfmlzN1ELuQPE7/w+T+VH2wT0Rzkj7yY+pb8ZeNUPBPTpcIVkfTXSZEiGiUqKQa/kRSBIjCgKJ8n8Eo1KMBvPyHhmFiB'
    b'91yBpQ4kyVHYiShrPJeLJC74jNxfS8gEdaNO2/3Z1MjXu904tJbZmxK5SmWPpHkkyjz3GgWFMtpicfFEFJNRQT+yqpkK2ZYKgzXN'
    b'87TI17oEiRXYBq5LkLP8yyMdwDZkhbaURtokyuI8ONhPUxRwfpVr9IAUznGaNjOvYkiGPKZ4v5e4SosqMOFlr2rlCFrWyDrD/g0m'
    b'LwC86EHJgEiDSVf9xmQD7PGs0w7WYK8OliP44+2XSPeQPeBrNonpI8biQLj8RmDtnkM/glxIg1m9FfoK+hZ4OqBEm6G5HhCixwxq'
    b'SZUGlLxAdhVb5EFfECXj+fi5xvhflFCHJY0ehnG5U5StyNWt4GHXs66dkICuC+nfwygGVSzDKhYSCPNjXZPmXkALwqipSTkJ1XhB'
    b'Q5+SWJXMIRW+qVWtlOMg0XAV1XjmQcSkTPKdHlMZh9IiljlnOydWg1RlpiQJXSlZuBsGA7VUFrkMWWGr/R95lLtQ/siL1j67zpp0'
    b'j0JgzgZYQXGgmIul3OlZB8KYOPtITStpY3iqDIdpf9iaKDWADmWYMbM1NOcy9Uo3j0WRRPNXriuRR49kSxczr5zs75RnfhQrLwCQ'
    b'z2Ihg4DgC2bRtFcYap2goJaN/LF7f3CmCVL7MD9G33HdhMRs+HqbqqF4ggvTY3gQAIZUQdUow0d1I9usG0NMkUtKjtfKlqtw+qGx'
    b'kXEg+rBXhZrdXQHmZDLRz+W7ffFGmgl/yNSjfJlON/aLVXJge081f1R3REumzlrcOkt2kavrFavsx2RNnqMs86T0l7rB4nh9/dA4'
    b'CTHlrjgJc8c6P+Kx4GJ5ZN829XHj0ARJtyp/VzRnOpInGWDDDI67M68mGpWxnBXJykcS5SLoIViibndw0NxTGYFZEjP2gzJcLVZ8'
    b'+WG3dFZTMKZMhg8MlJNup5ihSWeqQyWF3ff0mev7I8dIeJ5T3URD97RFB+B6FCiTFja7S9vKAetdebUJwkYBZa12aj3A6/oyB4DQ'
    b'pTEdmyZWz8RXhecySc4aTf68rQLUPPPjIS/wr7J7zGPjJBFZcH/6z7v4Buc7i46gz/St4GfwvraBn+iL78IpeHcaikr3Tvpma8IB'
    b'k97htLMA2Hu9tEKKtnNaUVxzUQB8KRepG0fPiDoXbzeFbroRRG68BtxUqyYxgn3cEV0bk7KWZY3hOy50ABJBrZreqe83e3LkA8MC'
    b'8/fbJObUuYhcjCrC64K8nvnXMJogkGg55z0piv50X5fP1GohUrNk3V0Z8PI+L3Ssbqg3TKoCwJ6IxzPXc+4whxR83pJ62AE0YgMf'
    b'tLpDhg8m++DFUtaolshVanki5NF/M4b2iqcSOhICz1v5snrkxhmqLT547dD5GrWtm8gbbx76rPOZVaT+0Amdt/AIedAA3Vo2dw3m'
    b'RmMjyfRDzUrTNwQ1LruGP7UVNWJoUuNrHhiEk6MBiuSviKjEAdbpqxajvm+ryaibgYeh/2d6iwoZdLdR21gNmGY4UpsHvUcF0YZx'
    b'j6N6QDcl1SjwhQty77FXaUQc5cLL1aVjt9PcHk8KXP1f5lHzcMZZfiobkFCk+GNgNos1GKnovxjXGwWJcXSmiavd/kQI6/OT3Ul0'
    b'7Wao+a+Q9bDtvgzZgBlmwQxbqIds9THg7kXUrLcMQLS8egIo3ayjdg7fTKFDa3CLSvhzu5NVl2MuqIE7a7VuMGzFod0l8CgGCPqU'
    b'io5ABYcdGhOr3oSTGXXa1pxhOGNOMMKOHAWdJ5nxjGRYgqn5Nh9+2gBaFiJ9vG2i7EjEVEDHFr2ZGrwGMm9rCVbZI1yrWjvdmCMs'
    b'nzN6UtA3KQCQ7665B9CbosyB9je9GE07lLBToSBZHnK7P4b1yfLfgMEBQLFwMmAE7+m7EBcIoOr+9H9QSwMEFAAAAAgAAAAhXG/e'
    b'lhKAEQAAbCoAAAcAAABmbG93LmpzpTptj+PGed/zK8Zz55SUSK5IiXrb4y1sw3EM3NqBbeRDBSFHSUOJXopUSEq76z0BbnsOrnaM'
    b'XAw4uQLr9gzYbVC06NWOHQfwp+Sf9ONJ9x/6PDPDN2m9btLb2xX5zDPPPG/zvMxIUVTi3CYXPyCELhNGkjT2xyk9/AEAxlGYpCRZ'
    b'TV97kziEztJ00T84OD09NU6bRhRPD6xGo3EA44CeYUfLdBzN2R13xIIEZr0+epuNU8OLGXuHKRdAgW6+frD5l38k28cfbz74imrE'
    b'CwvYo88ELAXY9je/fvbRgxLeooAJvLVaLDwNzhczXBFFAWG2H1w+fXKf9umxaZGm2yM90iAm/MITgtqrdtAi1rHZJs2ZvbKpJudd'
    b'3t/+8dGf/rD9xYebX/H5TWJ2AlsHPPjp6mbj2LRJa9ZatWDIaszMTj734483jz/P5uRrwk+XNHBR00ZCxzaMzqx5U+/BmDXvEHtm'
    b'5TQe/U6ua8LclmH/1HYtYgEhJNUijVXPsN0WPiFhvSUo91a9ua2b5qw515vAXU4vRlItFKGl92ZdkLl33AHCM7ORoUwzlFkraIJ8'
    b'IKYJsurdWTNDGUmh2j/nCG29mbYJ/8ww0oWkYgU2se9YMJgNeSEOgdDWzGwhs/aqOW+Q7iqf7C2koVp3YJHezOy+I4RqAZ61MvNF'
    b'QsmHFaAGOnpvrlukwy0DLxSw1ugS3jIcp34UEhYoqTvVyDhINLJygyVTpYMIr/FTNgefmUTj5ZyFqTGOmZuylwOGbziVexghvkcU'
    b'oKHyCcY4cJPkNXfOYCpACxS+AnnOIeEyCCRyys7Sl6IwBYKAzjHEhJilyzjkSAhYl/mGTfWyZN1N0zj5C7h+7U2Fb1nYRDn7XhQr'
    b'YurgRFsNSeRlGxMmxD5LFLGKZDlh6Qvw7o+WKVNONPImPIdTZaWq38+5D+soJ+y8yvHCHwPDQiqKEUO7WPns9MXorE/Rsy3Yii2q'
    b'eX4Q9GkYhYxqEImiE9an42UcA5cvRUEUU40KsH7qT9IZ7ZtGy85hgR+ysYuuFEfLcEIrA29HflgacWPf1Wf+ZMIAmsZLtpayAaeG'
    b'u1iwcKJIdhcurKRdTPoixAxAuCG5d09GHGO6BrVkKoHZmUaE4HE4AcGVUERZCVwB6BioGokfKiGpkZ5pdKweqRPTNJqWrQKo1W32'
    b'LMPuNHPaK6KLWV4QgT1XsOq6iH/hcl4s9NpyPmKxEhpp9CP/jE0US5gut9IU9LBIFG4EzQPvWcYsWWc2464MI47jUH/uThnNRnLb'
    b'DwYUrbF9/Hfbf4C4/d/3N/cfwvsbdKgNIKBodPPeHysjr/CREc754j8rIy/S4VDofl3ymJEfYjQP2SkIvVAKRybSkz304oz1gj+Z'
    b'DVA+xzP4JxqLPv3yK8gkT598RA8lpu8pz+EqxsxNFI4I/s8B4P8CoA2GaobOR6bZiGoslslM8YwAM51a5l9q6IU4ds8h8UVzBadq'
    b'RBmEEDJybQ9V57aAVMBGwMJpOqvTp08uaQFF91Uo+dMfCFUFT5VdB+66AIw0UUKNzKORHzCN+CGkYti4mXL2GbsQi/XDtab8TPOB'
    b'o4tCOYKMmltcUfy6YasHoVprthsF+aNm37I7w8MdB8mHzZ7d7zZsUEBBwOo2MpvvC+P54LzXSiKMPIawwGJwEoF2NDC7Dc1sNob9'
    b'gd2Ap1a2hmSprCRJOSdszMHJlMGZdj7UhPeUlJHFMDZmiTPIJZVcYGACJjJS5IgM6A3X7rjeGLz7Rs/sWp6HT26r7bEmPnV6nRHA'
    b'hgO+0pD0cYrdZT2vgcPt9njMMErd6LbGrmfjk91g3THLp2Q8YGQPWEowxDmNQ/y4ZTb5Z72uZgJkvL7tp6AxR4GopJhWs45otWad'
    b'k6yZPVUH89QsyByOgkN6Wz1oH+Y0cB2gAzE1y3k7nlIsly3oOoUb9HXzsIrAKTmDwVk9rTVR8/ypp53X3ZrS7Na7NcGwCiPC2IPG'
    b'sK6c6fmLWjOaDZhjWZqEmUMdJptdALar86pYw2HBzBrqBKh9/2r2gWEgbnS4ALg68NRsZMzzUcUy662rxOHctjqogaZasIcEm3XT'
    b'llPKMypIZqciyI69hbs7Ga/SyRdn2uIcww/kDGVxptYpoXX+fK6qhzskJg49pnVBCLVIyUvZq5EE/pgppppFJ6pW3IL7pOO0Vbl1'
    b'RMi8ewsTKuE1lEO9QHc9kGYaRKcUF7t5MVlTIhI3vvHtlUNE3neoTUm0cMd+eu5Qw7Lpwe27pbWvWO4ayjmhmxcZx0dGt9NHjRhm'
    b'uw4eVsMNw/eU2CpgzI6pqntslShAZdKHpL7eYe3/rhZZ91CC8Ds8TjvUbDSu1FLupvTGxB7bEFv6EG88b+T16B6XptG1c9jETWYu'
    b'ZgSHQrlBeh2Dj50HQFfXJyxwz/s3L1AXOiqBy19vqjVbXSeHgODHjEftfpmJMIrnboDlFltBKGd0Xw2E6+F5CzTRuCpyeI5htupG'
    b'u8V1b5q1Qv11y1QhSDum7h3uzTtl/nQGPj+Y1iCmNGtT+PH4pwefHgCH+5Pc1HHP/ETsiHy3xGyyBP9WkuVcW/DsCE91ucDAH9YW'
    b'A5w11BrlbbPrfmM/HgeMjM/QTm6qNNBtxufyzcS3GF+4u7XtetXV6l0LYlzHQjSsjq90XKO7o94sDmSf13B0lnNzLjjpXbeQacJK'
    b'30OgabT2SHzvJNOw7WzWDdbx4F9FJpnC796aSiTeJNy+eSFFExGIqutbB9Pbd7PSIgdfUWOwYJLXAdW64tSRBQWUOX3YcQ1tlkEs'
    b'gEDtcljChi7BqTQ2fAv3cQuHLD2N4hOIrjJFHpWgugDRMibuUCi2taw3uou90c2L0zX8ma3vagsoBVm8Yi8kC9h1b7ggStYufXdH'
    b'I+P4MkmdK0o/yZgNkrbsvAyUWt/xFXRRdE8fo1/ttHDkYqDbaqu1WdWpW3UxZnbRlcue7D/fhIjVa4yg9MGINXJdjF3VoCzicBPi'
    b'sFkThOwWxl50j4qBCdrC8MOQxT9+6/gOdsggNHRVeUEpqz7UjlqX0FYG9VwoAqodLtDb85woHilVf0n8d5gDflJWN2D5qXN1w6ub'
    b'ZpfwP1azjb9XWU8r3IjTopk5sQqbu/EJZAladPcI9aEA9G/12oc+lH47DRFUMjXePP7k1YNWV4NuZur4z3cx+mpgKng9QjHqVp9/'
    b'2Nm+4yvVnSKLHguDcFrjKFFctRar6J85FJtaAQ32cRVcqd23jKZ65azKeMUNcMDo9I2mzU1f7ri4ggrDOztRIs+TN3pWz5tMdvOh'
    b'0cFAwiXl4ePK2TkyxKk8mGHgMq3SAt1xr8GqxUk5YmJ4bZfQOy5rQ4YuoTd7iI5M5ArXzQa4i9V+wTRNgr/iKFBvd4je7R6bjRZp'
    b'2juDnS78Lws+GuHGKi3UzoM0l7IaoBtiY+tcOGDaykPzaAINiVcYQG4UboG9rQJF3YhB6IMqgh8Ia+CMSygcd8Jt7C4cBttk4q9g'
    b'J2DpE8UYBUmymLGYVccEjFZiGzbQHCtZuGFBQucrU61goDLLi13OZpV+Bs1WyN6zQyFExlMMqglZjHShaqW14f8BlRDQfjit4tbl'
    b'kxdmNYMQKCMvzgLkmoIKVFKBIFw5OScHZPvBZ9vHl0SAaUYQ9ZmR48FKE0sUp1SIsX/kiCp7i0GGgJ3IXxKNH27k5jo4IC9DOXdO'
    b'FnEE7sAIvKTsDKjyvARiEXAlkjLsPOIIiqdUIydsAZEpJOkM3H8Z/k1CGJ6BujKWTlhslGxy5iiYfkyr7td6nfYBDw1z90wxNcGS'
    b'PB7RzYopU1DYiSMxeJOT8DQ2wPByBiRVDZ+aLT2pWS11WJmMG83hFGR/5GqjIZ+u+Ef0Dp44U7Xu8i5ptJtxvqMGqBxuYglBbIv+'
    b'dekbtP4TyFM4w18xwsaziCXEjRmJPC/hLTnUQAmehqGOoYAIU3/sBiQa8cUmwrKZ0YwiibBktpdD4ujU6RzC39uQTOBD19VqIpEt'
    b'5a6+MmXbjUZdcXX4gFhu6kChZjQaHWmAXh0BltGuKyO9V8KwbVUtjtqyzlO2mX+5VQgXrpy2RMN0VVJYxoFygwcW0HC8nKuVrAPs'
    b'HYkCBOTqILdQwzSsjtqHWv2K/g/xYaRvGqZVylOi40Hl8sZPcHe1eLwmov1KxnUxVY7Wd25ecL1D7wGtOMLyV3O4vlaknSTWrqSo'
    b'9lW1VPkwdubnJvcCNz2uciyiBHBxtNvt5AXiSBSEkNbzTALNaas7wZX7g+G1hRyYccK85PYtbIvc+JXYnfh4m+JPHFqSkpIzk6eu'
    b'MwvSMiXn4u3cwo/bt5I0WhD8o/OeBDhwWWfCc5kYE9sJMzzP6CVEuweI5h6iuYtmshbr8vxd5RQAQoDCG/FpTe70ul2IDD82rb/N'
    b'9HKdOxoNtBSUKuA+a+gIwCrru99bsE5i91QZp2fVrBtHUerkN0hTlsrroxfPX50olKdM3cNDmfwGTHkO5+Bh+nNAzYBgnp0Nl0Oh'
    b'uFKAwVLahQQU+Kl4jMLXxRXx2gEq5Zl+uFiCm8mrCWS4PCrypoM3yA3NC/EPPqXwtJYqWIYGaAwvSKL4ZXc8U5Rz7p9i6uD8SEEU'
    b'CMIT9FVxY+lBou9X4fwyMgX4EMroMgtzNx3P2MQpFhLJqJpMQhbwisLzp8uYiaKCQzNN8pfqHZuI/nwfUW3n6uWIbj/5/ea/vtn+'
    b'27vA17P3Pty+/9mz97+heGy3+fffbT78ZvvJI7L95/c2jz9/+uW35OmTf9p+8i7UBpfPfgvwx5fPPnqAGM9++RAKB/L0iyeAVU1f'
    b'Y1mAAcvwyKsfUUS5iyrijKPh5TIvR/jqGeFnnzzc/Ov9Kv6cpe5OYYYgWnKIOr/UkNzSutSxuP7IaBX1zEzD+ZU1plDMzKo1HAdl'
    b's/lLNl+0/cLTpPVk36ddNcQbxcpqflBdSuBjsRrtjETLVAzJ/XOdyfcszq2ZXZH18/dvPpV3WOphdB09+vSLd7d//x/k6TdPNp9+'
    b'gl6x+eW720+fPPv4MlN11Q+k2PnGwUtOUf2J0lWbgNr9YLh3KYIpbV8hRR6GsCGmqohqpH4aMEdAdq5RIHHsuEpyPh9FuG1wLLNg'
    b'fr+8Uy1c0QP4UaYPeUknb1/dYBcx1LmUsk4vDp2AY7kssiAu6mA6VNJgTjmCJUH5KovsXq1XvhKjlnUs+NpX6ojzB2ZNs50onAlU'
    b'QUZGer6AHC9HD0fGxE1dcAW8Fj6VsdU5yW8tr/GSQO4/KpuSwcmQ7zsZNMjmy9+DA9EdRUNrsgQNnqC/Qgi9d48/QRw9kv0Jzb6m'
    b'Q6sTMcD64xQC6O7cxTVzR9JnqGx2aF0wIOKGDEHbRw9gb8BYvsa18k9YMo59GejkAur/xx13nfHnkK2zRpE3o4VzoZbVQ0AoN5TF'
    b'IsvQT3H/YvQrrp4rXni9k2tAujxxMoGeLUzv+EnKoJ5S6DjwxyeQZcDr8lx8ZHAZotypRzsuXQmifqDtdfaysdeiao+dLEdcu8lO'
    b'Ew9dSlJNFX74Frfzd4RCsPUbr7yIJ6mnfjiBffnGK82f/fTVN199/bUjSN1RGkEVZvDy9t49s93A7Pjn334f/oyf5cMEq6v2S0uJ'
    b'LwsU8Ra3CJQ8V97Ry4I1E/QKs1JNCrd7ULD9+jJbUMZrHpRlsKbVzDOCTV7VIkJAifiRf2Wl3MRjnSIb+bxkqdIM2BRm7RhHAjPz'
    b'yNcr5aKVKmPz5X2SH1E83D54RNUdZxVbl8+rnFzsop35yS5xsn1wub1/Sf7nFx/liilLLtms1FjZrnEXWm4fjbty6WtdsuIgt6FT'
    b'/+EPyf5JzQLcUSIVp6qVBZD7hWB9xWIMQHoYpWxPhGp5s/n8Wx6/fv1Q6mF7+e3m00sZzJ795sH2/a82HzzYfPCZkZ30yK8/0oI3'
    b'QelX92GJ+5uv361SEpXZ5uHDglKuu/W+nlCd2fk3VPpGzBaBO2YvzfxgErNQ4cj5VUqxr34Eice5AIwJi/vYbWiVlAfl+VrFL/D8'
    b'L1BLAwQUAAAACAAAACFcgvNEti0KAAA5HwAACgAAAGluZGV4Lmh0bWyVWVtv28gVfg+w/4HVvi4tJ0aLLSCr2L708rTY/oDFiByL'
    b's6ZIlhzJ0ZuaagNvnMU6iY04rpwqgLO7XhitYjuJCgQo0J+SR3H0H3rmRg6pm/Vii8M5l5nzne+cGdZ+5YYO7UbY8mjLr9+p8X+W'
    b'j4LmdmU3rPABjNz6HcuqtTBFluOhOMF0u9KmO/bnlfxFgFp4u9IheC8KY1qxnDCgOICJe8Sl3raLO8TBtnj4jASEEuTbiYN8vH13'
    b'Rgv1cAvbTuiHsaHo081fb35+V82mhPq4/sWfLHb2hJ1esOGAvRpZW9PHPet/7y324JK9G1jsxXhy07PSd/vpP7+z2Mk+G7+qVaUo'
    b'V+KTYNeKsb9dSWjXx4mHMXjuxXhHj2w4SfK7znaM+cIqK4V2/HBPiXRw7BKHrpaJEIntFoqUXEKaAfJXi8E7vKZ3CBR3E6IXtUMC'
    b'lwTNZLVgjCgJQXhdg1GMEwidkFairdDFvk1RQ5lNnJhE1HLxDo6tJHa2Ky6iqApiSRhvfMNFKEatrUq9VpVzl4l1SMJNrSFGAviJ'
    b'AwevIxTFodt2aGZK78dtXMyC8E0xBitkBbKECAqSPRyvlshwtZaUds92UIKVk2bMbiuO70c+IsGaqyxuzhp2c4SuExAURWtbKmB6'
    b'iXCtKomz1gjdrqJR0OH4KEkgVwjFfEQmgUs65gsSBDgWb+Ad0m/2wthtoXhXJ9enFN+HTEMxQbaPGjwD59Lh9MU++EVaTbXmBOg7'
    b'gQQL2z7FjrcRBU3Q4gPBsv6AnY4n1x+mxy8m4xHbH6aPe/z320PQkNA4DJozlFtr1LmZWrXBFy/n1KpIeR+gbGUtgAM8Fj1O3/VZ'
    b'/wx8PEovbtSSxaILa+SJY/OIQmnIF+2041gUhgg1caU+/fZ79uh8+mhspb/8nH4/zpww9ZEWn2sqlCN1dnaT/nvMfuotk9bwLCjI'
    b'BuuTqxFsnjU9voE1cQWfzGjgrF2QFgMQHr1LsEN21PYTrBbpEdfFAaw7bvN5VVLXte1gwJ6P8p2ugqT62WhTGgYWr+rbFflQsYgL'
    b'JNL2fcAnxoFNw2bTByPK7F/bBFNbzxWWOdATzKUQd6fOhn12dSMjBdEWUwV6qwBfjXccwy8eaa14J4aKnqOce+GHyLUTyKA2bGQc'
    b'QgdQ0U9KyJxRZwfn0+cnltzc9PUHWc4v2cl5+ujIYudP2Mtv04P99OB8Q7li2IKk2U0i5MBK5U6qLSpmIw+FzYeApHIQcl21SM8R'
    b'bQhgr/7VH7asr/5YA60BRzz/x45fssEw/fHSYqcj6DFE/wGAejYANI3So4taNarXvLvCJY5WW/Qg8zDr3a1nq9BeCDHOMpJksoTK'
    b'R8yUKuu0IJXTR6+zdS0CiAAl1wku4ngnjFsocHAZDBKHrP8GVFoye00w3NZAjEVztABpENDh68noadayFQ0YG5SjTjwlWFRlsWEQ'
    b'MJfwp3zHeAwBcKUNUwADMpu8ubFYfzj9+1mOAjFJKCStqE1xbO8Q7Lsi28E39h+QvDqB2KdXx2DfBw/M2aIkiFH4IXQVNdfZuyOe'
    b'zunogh2cmQqSyCd0lXgGDV+7NQMpU6XoqkQM/FtpFuRoF/TPEKWhX7ZfK/Uv5Cc5327ghM5nJkVCPFbT4wvR6b8dTK6H1hdfzoBk'
    b'hRXu6J7XXcaAHkqiMGpH0LnBaSVs6rqjUAQbj6kXurZ6C1kxZMNja/L+w+TNaMYfzhTCPors3IUgpLjMgoqpFLkonCtozwG6ka22'
    b'KIV6SYJpQAUu1VxJC4UcrszlGwg6tJ2lbJHJCXVO6Zk+PoRVs7MTa3p2mP7Yr5QITLuqGxwnjLGtBk1SMpsgtTmyQ5JE7N2rS4Pp'
    b'dV/5Dsl/jzO0zHaPHzvrgmlN+waiNW9iGhNHxQAS5ofvJqOeBYiePhmYaJbz1OpdzBu7BnYb3UwDdIXiJMvXsQjsBbYqr1PpgTMI'
    b'nLRrDcOqHYiyKbqqDDizZovA0YhZYtHEigsHbuLL/c2bNDBxX4BGvzGJQ7zVAc7e6rSXb3P4ikkzsUAJcbG2F6NgV1szJhWdFpOS'
    b'PUIdT6+4GYftqEzjA0Hjw8H06T78O2T70DW8H6cvT6ZH/TKvLy9VYs1euAelaSbpo1i0bgsK4/A4HfXSH/ofe8/Yy8vpSZ8Nfp4t'
    b'kLeyzZc9Y13sxTz7qnbquw65fLY/YIP+fPszkTGSX68RwNdp6pHID4GW+fjvw/vblU1r09ra3LR++xsdFDhjLAkJZ4i522NNrl9B'
    b'dAR8O02d0GBwF3cXJLThqrEhGnhl6PCbpYrMo3r68Ck7e2x9fPjUSh/8C37qnJF/iWyxD87BZ3VvVEiqPCMEjRkhKpGr2H/OK8Jg'
    b'T0SiP0hfgdbrsVXYmMrCVKmKXFlAJeWSsKxCyHbrVtWB9zTDY2i+2OADdxfqLOyD6sSKXXSJWqQRzgQ+6oZtuoDcSQCNUVJIxFtw'
    b'/+T6La+tmXeK++sliPXz0wHU4PTBCTRWR/zQwP7RYz/9jT2/VH2emDo6mvz3KL2G49qYnR5t5FCbDYXpIWpFPlb1I4yTMnOpvq5A'
    b'R9Pj/rQ/KvRiUssO8Zd2iUWditsElc1RRtyVihTl5OcwIZmDIoaWL+7aDQpMVOCler6x45nmZi6f5LniA4rl3VOxMJUeC5UByhR2'
    b'UEIXAkWD2kGxWzFhztEjByWuSYefOELopnE5VKK0ZoeDFhwUqcwD80jOFdhuSOXxe+Z4pc8oebOWqffuyY3mCniNFhUdcLuw0jVR'
    b'uymvAzI5AIgvLasGgXpA+V7ou7a4DZI9wgKC1Cyoj7aKA80akfGfuLox/OUEVzHvdNYxIZtCfvRk571FJrKVLDOzNBWh6FJPBhtY'
    b'YksTt7z3n1z14BwOG76la4rO3Kxdgnw3EiLGHYz8Eu7nn0OkbnUpAZR+YyZFDnxpT3i5vC8qUX3hhLuY17Pb1tsQe+F2ai6R521/'
    b'fqdVuowQLWMiO26UYBt3wGt+TWAsJWm3OIcUGZB37fJglO2WnmdIFo8K0FA6nt0IRXjXLBejF7zqSqR/ZqVPDlW6inOKAKd5epCW'
    b'xFmsvqoK5PNbKJrDaYVwFaTEjknCz+8k5LM9r6GVbJ/+cpG+OlMVZNZegRHFZwm7EYd7SXaDPDtP+KE2bE6xMguLmDq3rBQMo6bM'
    b'fSOZhCQwcunCl53dwBledz6lEvPx4WGeRGVdwcx1dwrZDr3cIl1Pc10rwin0Z8ehJUUKHmQGrM5NfrG7MC/NTlVWLv1ByVYXwspj'
    b'Q39+uRmE6iMDbKa6aoR6JLoceDi9mB6fpMPz9OLG+jPqoL+IueLth0HW6WQ6uMKdEJAfK+pe8hWAX7jM+8agCR7JxXSpBwtxw72A'
    b'txjZR8Tm1tf4PhxASQsHdCPqFj+dWHr+nJnZJfCXQrXFA396A90pv2H9+PAZvwWvVdUq7tSq/AIa/st7GX10Nm5qDBT52Ymev88+'
    b'I+kLWr7pXIRrFR9ygDX4d/JP7vwfUEsDBBQAAAAIAAAAIVxfh1+0mQQAAFYKAAAMAAAAaW5mZXJlbmNlLmpzpVZLb9tGEL77V4x1'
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
    b'NShOpYWuafBOkwQ1aGHLcHvLMcDKkZrrE6eAbVL2j+ouw14pLazbf1BLAwQUAAAACAAAACFciVmo3ZwLAAAWKAAACAAAAGxpbmUu'
    b'Y3NzrVrbkqM4En2vr2Db0RHlWeNB3Ixx7MRE7GdM9IMAqcw0Bgfgugzhf99MCYEQuOzamYeutgXKTOX1ZMqrc11ll7TNq9Iu8pJ1'
    b'T5Zl20Vps+yFxSs39DzfO4iVMz2zOl45CSEkk0t5+TNeMc4DzuVCU/E2XtEwCdJIrrxUVRavwoyFLJArCYUFzhM/yg7ALa2Kqo5f'
    b'af2sSK4PZ5plefliJ1XbVqeYuOf3p+vTFsnVedZleXMu6EeMXw74x27ZCVZaZgO1y6ls4lNenuj7s7Nxt2HA67XVL7hOcH7fbCNc'
    b'O7zQc+wckqrO4GDk/G41VZFn1iAL6mDdP7drmuWXRshyqF5ZzYvqLT7mWcZKKVrT0hfWAR/7Lc/aI1Km6c+XurqUWYy7aQHiw/+s'
    b'bJ9ZUeTnhlm0tUL3u+U73zcr4oO6Aws/OpQEriuXnR2o3Lci8n19WFCWZF5d2vOlvcUdLUvrkTvxgoy9AEeHUDcCFnuwaWpF7vdB'
    b'97Hrw0GVpnnB3g/4x87ymgl3iaWqlXoKBpa/pUNNQfaR0WyzFf5UsmL8esybtqo/xEI34UuL/AXOCjZu4hTEZ/Xhz0vT5vwDzA1f'
    b'yzZuzjRldsLaN8ZKYVe0k8m2G87mgaAueILlXJ9WRghYR3czX/O6E61f8hIUu2iEBSodB+nsJv+LxWlBT2dwPvA9d0te3zYefFwf'
    b'xAtvLH85tnG4cw64ESQV38nWdQ8Fa+G4Nh4P5ba3ThCw0xI3T+NGdmC6Ce3AWSDlC1KoopSekdSg9qSo0p8HeWAVhEFPMw4cxyJg'
    b'6V/J1uvtfKrKavPfqgTb02aD34RBlL+uEp+6jJgi6BKAkdpLMwiQl0IVt8yPBo5AHmVPYUnFLHXTNNsdNHW4pjpcR+dq5Z2MGVRb'
    b'r338OA38wPmuh9Rql0acEs3F/shoS20UH0T6z7e2vrBvP6wJG31/6DHCEmDybjdHmkEycSzH2sNJVmHAfJ7s9zPiedNcmCJ9j19n'
    b'+Cnk3fXfo2icgHMa7mYniPAEnO/d0I8iye9E0yPWlql7SZ0TB/TaK51e2uowhBnPiyIuq5IdmraufjLh6H9W8Ezw11fBf+Wi5EfL'
    b'sgKBwaOtlr23nXRbH9zWQ7e1Glo2dsPqnEsmK+axPQ96ijFmX0ISxUDK6Ql3y8GJZLmQDy3c3ysV0h7r2hpo86o+xeIT1qTnEKLe'
    b'JtsAI16s5iJ/Dq9aW2/fWOklyVNIYX/lrH7euhuoW5uttyG6zeK8ee6NdKQN2M359mMzWSDmgvvtx9r6XD4boxnyEvi8YpbW7K27'
    b'IavbXE2fH3hbxm6DUyA14Q6MUvqatx8i/9esycuuwtzQfsRbEum66petLQmbechN2QtCm9s6u60iKc0ggwpuSD9QuhsoLefhmaO8'
    b'I6Pg+3UNXu1bu+ixdLBEECDJgZb5SbhtPLxlQZJtLFm/rbzkeQmJUBmJ6vpyb1jFG6yiv+6a3OCptQ0ai8EmKGkIKCSbts5P47Fv'
    b'KV9xEW9PKGesyAEuAXF/OAiUlONtVXFaNKirX0ZC4qHIQiw+00vDsn/lp3NVt7QEMX//yT54TU8MGAwMO+f7aMnDkjf6PjjihoQA'
    b'dNYWKKBgz9vd+upGdzfudhgwRN8Yra+Be29jEAmOyHfYuF9f98G9jTvfx42ON92IyVNzycWdgdxJpjtNpUlv69qq0/y64rxhbWxH'
    b'7vx99CZApxMJtiS4Bvp3P7xqZm7uwjqV+wU2G6o7VhXUtSrIqiu4DzYbC7BGeZctwgkBmeA5GEAH0UYNxf5m/Rm0CAITxXmHtyNw'
    b'E6iHQT17q+l5JiKst88xgKfWhlJZZOs4phxE6xTA/fZNFUmCitCqMDRobuAPsisNYqkDvfkTFIwVfKkIhyPwCQc9awpe7YLI36cL'
    b'iEiwxSI94bJNL3UNYvcQZEUDaBL314U3DEixi9iOU8Wn3z0sznHGjmR7zqO0ryagrLoq7vuZ6GTQEDH+mcFJgngS+x8LEXt/sjNj'
    b'2VfwKTrUA96jUbcaVkBvJeFK6Ci4snUfQ9nTFlqsQZge2YnFGa1/TpxGNn4LhvZSPwmYaWg4CgZF7yJeqOkKtYS6A3s2IMQZ8Blo'
    b'YH6qmFfppbFf8yZPCtZBeUENxq7mYw700umhf2L3ycdTKsrLLE8ptIjNtP9XraA0AANgKA2iIkelllF+H40qkAJODCDy2BJU/rSB'
    b'CJwpgT/kIODHINoYEsopreQCaavsFszQ+3mWspCTrxhFGQFjgZhWipTQ8gwIYI3+0myKFo1oyB8fcfgBeqZgxmxyGtf3fF9Gubnp'
    b'7xrfoCfGB4A0aP0xkYAmLIFM0esTtJsCzpkmE/nKParylBPaWcop50un0/ZN602fJSbtjju1CpmdUIIh7GLS9seinjlPAxqqU/qu'
    b'G5C9cUr5yiOUF07KOXPSdOmkAwXA2Kz90Y9E5OwHm7dljwF1yEP0wkXeHjqsST5yEuIRbhzCjbydT5VTZozTS9GD0nF29BtqfDZA'
    b'EqudEcG3szGs5YAk7fJygq4wjVuaXApa4/e+3YADA/NuGIDIgQ5mko2/DV7fNjsEWJCsHf9etp4PYnYBO6nKjWqE6qZFt91WZ1GS'
    b'lMUjsieU6nM/aRf4nFYnhgA6L8ZmCOQW+sFVK7k9FVgkdaZNMyeFq3NSOOqd0LLO49DsH7RFT3xwxh5KDO7Y40MxTZhmvEB1TlXN'
    b'lL+oXUrL19kbv2X56z8wkfQfAARDOpgIYDUnWhSL4EMRXgI5I1ln6ViS6jD8EgWiD0ChC0jO2ARABV9Rf++kdFGy15dHxzrvyg4h'
    b'QtjeMSRKdVTiuKDkj8z3Ca8t+KfIIE5DOuYBPhvo32kjRjToyTmxJuHnHpFAR4wWWoKZiCx3Y84fqP0bKT4ySh+ygnyLGLSkUUWQ'
    b'pkdaQpZseu95GIsqSsmUStInP9cR0Pj/xaXLE+1HQ/9UQXcPhHjVza8mpppGq+2XI0OP+OHYI2lrLB4KG4WOAaWu5hah42kkL0a7'
    b'Kic0azrTeQePQzznGo3e7A7HlXc4Dserov4OJ1l/9TpraHCUoR+JvpqdGW2f/c1wzQaxuF4fzFQ6ISyCZuzp8ZBfuDzSqcQ8r1Wn'
    b'3E3iwZlQlCDdiIM7dxxTbqMryGsP9yvXHkas6WBpYNTWsOF2BsWsKb+6jjM26WI80ntP0DuPOS6HvjnIIsanY2yyDT8ZnE+UXLZH'
    b'qeLnKsvW1iitop8ke4WIxQPxikp+w1se9cMgmkqxjebjU9fypBCTi0AVIthmEhnRV+2lLzhraDqruCWcxthiqDwaStGti+FeVvwI'
    b'srUfhrmHqA+NyY64aU8fQU4qqUBpHi85MbTl3OyBW1xUhntDGeLif30dWUziTxvL5CV0BeCMrhjNBPu9QqlymwKhD21n6T7bRRpT'
    b'rbKpBQPj30q5j2N8QbYvdNDjW2iSB+Jdbgctp0XVXGomhCzyU94+UnVNjKoCG5+N2Egnh+0d2fPr0+8nluX0ecwSEWaJdTf8UuLe'
    b'jyO0X0aQHTYz253Pe1v3PynQh2LXJ3UbaN6oi5EZqstyJo3j+ALpvVH80UaB3TiynD74fDA67BI8LXcQ7la5wUK3oDEwM2pM7n1E'
    b'Z8TQz6TgPIQ/vwBv5XdbpCoT5oOW6rY/9NgPS/Hlvpj8apOr1r5OnknWNQSeO1666j1n2JtjaOZubPdmHYw177JMscbt/gyPLbcZ'
    b'+vSuN3XfL+i0Xe1Yv/q9wqAkcfOOYci7utPO0b3I0fpTHWErpGy8LaXTsOrs8L0Quz7C9Yr2aRHzjCLWs5Jwcgg1f0AHUqeq/Rsg'
    b'3qc8XLNQgi6lB5LFIDOAwhcAWaJlb1eLYGNiaqRL3W54tMnQM5inEKNESBH6H7wYPbLkv/Tzgf4lhB9PQxY514yzugH1Z5eUZWBx'
    b'UVLl13U3+5HOL/PfFf2i8tl4Z4oYbrzd1G/Bp0/u3PdO7m2XbxXDMMK7QUzb07vB/wFQSwMEFAAAAAgAAAAhXD6j0rX6AwAAbgkA'
    b'AAwAAABwYWlyLW1hcC5jc3N9VduOgzYQfd+vQIoiJe064roQo0qV+hlVHwweiLuAkW2SbFH+vWMuCSFpH0KwGY/ncs6ZQ8uEIg2Y'
    b'i1TfTk9IBYUhovmmmyw7sqJICVGiPE17cQwx7uWykopugBchri6CmxP1XHebCi0rZoRs6PgGt4/DcMMJGBdNqZ2eC91W7IeWSvDU'
    b'PoiBurW2BN12daNp4G2dIMGft01rpkrRUNdxnWN7TQ1cDWGVKBuaQ2NApYVsDNHiH6BegAbD8gI2ZPoVuWkFBq2IblmO99OD60VQ'
    b'v0SFnxtaCKUNyU+i4k4/pnhmaveoyf727ljF3p+6l20/X5cBmrRSi6FCCmypzpCexmhzVuU7L2mvzq/O6GE4pORF738Jova6T2vR'
    b'kMnad13MtmbXeSOwJqk8gyoqeaEnwTk0acby71LJruFUYdCsIqX9x9LtoKpEq8Fhxoncrf19brwI3RwD99Mo1mB2Cg2dKNnu00wq'
    b'jnU0sqUehojdFdzZeJl/DNgyP30uFzmyDA07A6loNBjqLrEyxW3fZwfAS3D6QlQVbWQDqTZKfgOZDh2CKB3iGn1L21Lz4xx8/bk0'
    b'tBtTowa0jE5HC7phYeIDn76LmpWwMggjnhT+3GlhnH66iB7iebsWWs8nCGf6xJRCSAeHyAnTu3kQLvOa3ur2xLTQD6/ec5b+Ibg9'
    b'm76kgvVBSFOuZEvwai4vO0sPRL+zScIvj+f7ty6W2f6fj8DPYp7cUSs7k8saPsdVqyTvcvOux0NvCqlqOrxZSu+IhZV9zAhaoieA'
    b'MP+KZmhZXHaafs0kRg4Ihv9NV4MSOTUs6yqm7FqvYnP6Bc43bub5vpvOQlNUcE0HySACpUbPwvF3p40oflB1cNmYebtkLY0xhpZx'
    b'S3Ibj+N5c1APoalEAzP3LDTXIQmnHztqaTnZ2dfnbLEyS47mnbKU+8PKCFpep94M8meVYfl9vnBAxr0QVquoFx2ibfpWwub7JwmP'
    b'jmEYH5/oMLkaPSXh2tND1lau/DjKY3dVhoPQA1vgLo6bLMgKPjPp1Qzr9oKU57I8yrVQqWW1rHbMcdzxOqRjyz03NrKNTabGUtGc'
    b'EGVm2WX/pcv+83hx3RQj05hUK8UAniUMPc9jfj7PSu7yHCC9oKLAMI0Aw7wo1q4C/dOiHhdgi/GbUR389cw8erIav9orZN5pchZa'
    b'ZNWKDV7hZ2G46hWLGQCfYhtiWqPNQt7ZxH6ccR4kt4/fa8DxsbMDZ4J1ggNo3z9PxP65fLcVSxdfLaMs1cIF1aKXE2LiUPjgUHg3'
    b'ekjRoqPHZ6Z6d2scTv1ifnrxgpfj6PX/Y/Sij/3tXgFsTQFKEwV4OXBSy2ma2+VcDyuy/WJWDYi8ffwLUEsDBBQAAAAIAAAAIVzx'
    b'KuvdJgUAACQOAAALAAAAcGFpci1tYXAuanOdV81u20YQvucpFosWIGuKku26cW0oRhI4vSRGEPdiCAK8JlfkwhSX4K4kC4aAXgqk'
    b'KXLpOUV7CNCil/ZQtD73cWr7HTqzXIoUJctGfTCpnW9+OPPN7K7juKT7hFw+IoSOFCdK5yLQdB9+BzJVmqhxdHRMuoTGWmd77fZk'
    b'MvEn277Mo/ZWp9NpgxzQAB+M0kALmZKcpyHPnVgq7ZEsl+Eo0Mojiic80Dycr71kZzzxiEyPjcQ1QZRuo5xlMbgNZTAa8lT7Qc6Z'
    b'5ocJx18ODcWYuvtGwUD9IGFKHbEhx1gzJvJWyvVE5ue0jlJ6mnBfcf06lxnP9dShrZZB53KiaBWvn/A00rF1UcQUcxaKNFIPC6tE'
    b'r4isFNnQBjInTuEiwZwQOSA9evvt+5t3H2/fXZHr3369fn8FwdGb7z/e/PyBXP/19vqn7wi83v7w1qz/+Of171c3v3xTYvtlNsvY'
    b'tdAJXxO4ylhaRk4KtK/5hX4uUw0A0DShlYD5x7Esg3I7RsGqz2opO+Phw7IFwBWJglVar0AQs1zfafDo2DFshYQgK8vaoQ6W/KkG'
    b'bp+NNHfoWPDJM3mBqeuQDtkEIpt/63SynCuej/lTlQFb3zDgOuqnMuXr1FguWCsWYchThOt8VMHNNwnolouv5Ql8lsBWdATZIP6O'
    b'S9pNMpLPTJB1ZSVCjpqx0KiLjwOy9bhD9sjj7QVkxnSMzE35hLximWNjmHctg8cYcumIsOJOjZm9cz71SCJSrvpIUGOvQpJC5IPG'
    b'IQtiB8UYET6Lwr4USvtaRlGCycTq8mEWMyWw7cA46XYhA6E7J+GsxqZ5mBBMCul3oF09IjyTgCbXEz5AkqDIGKXowWSIPJMy4SxF'
    b'9R7K+3NvheoFEh3VD8jmzg5kcffzHXCioa4n1uSJA6Zcj0yxYLZ2jmjYKT7/fp4irmo7k6xF+oQQ+ukr8snlxQz+FYHMyHN4t2Fu'
    b'b2Kxv/iyU5N7dfEuine3UDwFyQ5QHd9O13k1BUPPRZ3CiFcWi9rhbDACCuaLJTFkES/W0FnBRTvwhK5wQwG21/sfQ4klOB4M4MV2'
    b'WUsFDDgWtWCLkue8ylrRdXYQobG5JOd6lKfGQX00zduqJKtlk1sSVmE4uOgL2K56Tc4Bn6D+S6swy/pubZzZiEx47tKkN+w0gx4T'
    b'Dcr9lW2HWUQUzg2PDFiieL/eddaYZnr0wH0J/wr8wsAtSi1HOpBDrHa9exarbjHNwpfLtdobiFCm4jDJZ6dLERT7sZbZQnO1Nzsb'
    b'9FO63/jKUN49+x0qsCjF/nnfNofFG6XrjCHH0qieMmO5sSVOoP+BJG++2n6RwNNmwJxrVM/mQGcmC4OU9uvfA+4bxipWikTD+SlH'
    b'Ns7nlZ1WpiKYIrslbNB///hAl9JqqQcJsymxX+zu15lZgFfO29UtIuZnxdqkk2JtJqGhtawdLQze19PM7PJWuihcPgfYcBq4Onlq'
    b'k7jBHotd3pRxQ0daeuQYBGlkG96kuDysuo25bpKpuusKf69fY4MuHoOtb3eDkn/+JtXRj24UHnsoVwfIpj3DpQJYnfsWgOMasJl4'
    b'PKh1i/fortiaOqt4uhD2Ip6F4eEYwLjj8xSoTIcS7hawwnPqOW73yfywYfUfZgA6YcwbBpYLdZeJARBU/U/3Z8moGfnDHQeJCM4L'
    b'7fKus+S41pXGTHmUts9lr/VLjVUsz+QeWisvIXAJ83OeJSzgz2ORhHA5c4yWAWCzV1x+Da0GR8PuZXGDm+0/mrl4TvwPUEsDBBQA'
    b'AAAIAAAAIVzFvbrZlAsAADItAAAQAAAAcHJlc2VudGF0aW9uLmNzc61a2Y7jOg59r6/w3MIFKoCd9hJncYDGAPMZF/dBsZVE097G'
    b'S6Vqgvr3ISUv2pyq7p6Hrk5siaKoQ/KQyvO5z/M2bSgtva66XHLq3DPW1jl5T1iZs5J655y+HUnOLqXHOlq0SUrLjjbHf/dtx87v'
    b'XlrB17IbH19InWzrt+PtCqO9tiYpTcrq1pD6WLDSu1J2uXZJ5NdvH0/PxupJcqLnqgEtRrF//HG8say7JkEEUofpQQifTyT9cWmq'
    b'vswSVJQ03qUhGYNJL2nfNPD/v6q8alz5y8rJ6blzuqr+FtdvTrCGv+6vzOYznZ+c3aDyv774PP2XVue6n6quq4rf2Pwg4Df2/zsq'
    b'KBImHSQoeA2tKekAcsOnj6d/FjRj5KUgb55A0m4D6Fvd1y0glJUlbe51BZ9ZVSYNzUnHXumHCc15EDm1Vd539AhHkRxgea5V4h/P'
    b'gFmvZf+lSRDAYwnvIbpETbKMlZcEwOvsAP/oAKzzanKhzex23N8WnMvihuhvwQZXI82FlYnv+A4ulqLBkucsylJKZc0i4XnTwqce'
    b'jFk6d9RW2CfaWpQ/VU1GmwT25cDuWeY8R5vNNj7JbvgcBMEpPAxjPTzPvk02szanLSXnzZHHldGVZd1iTTcIH4pmQbgHYR196zxu'
    b'itEIXMQraRiB/8u+oA1Lk46c+hxwBd/bj6e/MtIRrwXNqVcVrPt7tnhZlfQfrKirpoP5H0/r5hJ5oIQzI8Sdn50bUkB8EgqBai/B'
    b'bgt4clOSpy+B7//peE6ak6J+CfHxZh2+3twdmHC1Wllliw0O5hAzI9imG683r1c3BoAp825gXDjrH859NpyYheZzA5h1c8MAZ1km'
    b'seIy6h7u5oCKn+VFhk1Kivny61dGb/CCIJyd+4hrocUGlQDFMUavAIzonyZuJWnXwNxKCCh1o/UO5CAaVxO6l7T4nrHX5MyatvPS'
    b'K8sz1Z3k9U+kpQjA2XNwiIcZKsE/i/tcc2d865z74AryyKICXAHi2tkccAQftgGywy2Fh4N6HLhyU+UgXNjBExEwwRPEbWyGiGKb'
    b'Arulaeda3ghFpDcF7cBxPDFjmKjquZ/19E55lf5AbaVlz1XVIaLHvWwxyMM/zN1qdFRcIYWUD8umGF6nPWJ03Ul2EcjYc4zHCDAE'
    b'hoN/ZTCFFr8AKW7IvSmMNW9Sl14PH/iZI6Scr+LIf4gjWaxTyxv0Pwzzs/JcTQYEwzn7ObrjQSs+UNMG+FJBypR6Ge0Iy537UpbY'
    b'26wOkETSN4Rs5GvjsqGCX3l0x/fRXZ37GMR3NtEpzXNLcBt8O0Lf3qBvq4BSsfH8ylq0XEHANm9KQBqRLynJCkgbHl99siDnGb4q'
    b'FJ0xB2Zb3SDU5ZBsSprrcezAgYYRKOSRbMBSxLGEMZ0rr7mdLjklte6zkRZpc4BqRlue65KEnLn/SAgJjfFAlOrZ9oNeG64YGjXc'
    b'6iBHRTip9ryqOY0zRLo4CF86+OYcRLjTvl70pfbcBDgtsqyU0wsts3a0Jt9DpJwSDHqlTcZSyNUQLobNcswpHCp8aNqq7+q+U6LT'
    b'4ZPoxI39Xpyq/G4icrPGrIWZdzVUHPaXivc1FLeBAIUYARrdLw3LPPA8iBlQ/gDt6YuyRZoA9PPFd4MzkNjhW3AI0ZDhnyuOZC3k'
    b'sxJ210rBuWv67gqAajLXUMB8XGU9PD411a1V2Av4UXoFKMJ4K94FGPRTBfCkpIVcMHHgtgOenHLFNd+XVYJwPJ7ujkcu23amgCgQ'
    b'4Ghh6kL6C1WkODoyWtA/h+CEIpHhqKe75TjnlCTQ8Sqs/N2I+z8R9pW4JxQRmbNq2rsctnlSXx7r5ORE8ztPIhlrhEIJHKCNPT0Q'
    b'Y2R1Y4T49FN5/ZkTZ9iQHd+i1HrZuArQBa7FIew4ujBsGugSoj2sIWrnGk1xeAyY4ZT+xicblU2oOWAQB4YbrT9watBgvQ0BBntO'
    b'TMUBijynViTrMLTKczhatGAY8o0dEF16dJBm8rN1ra+GOKbFPevQtiB5Lo/U4McI/F+i7eCgBs+0vb3bKFUUj3twlK3tMdWFut9M'
    b'shzBOlo5ZcX6uvQV9gAUZYHajd8X9pJcSfsyLPNXVdPy75X8Huq37sUyZqUUeDKYSUny95a1vMrkM58hvNFJzXGRIeWMw92HIiw2'
    b'meQo0rm+46tFHS0KTWPRCY92TwS/c4K1H5+nTpwRLS2Sv7d9AUfzLtxbyEqCb15wTPumhcq9rphWtdnEqOlFkSXUBRAn4beNrZqz'
    b'yzuzvBtjgyIwnGQM4RGC2jkB4vGpSC03qlKVCgpn19eqq1zbQ55oDHKLPMoNRHnii8L1TR0RoNdC2ufEUs9HXDwmIX3JnmUaj1Sd'
    b'jA9qaNvnncJ8/Qc4IT3sAj5o3aGJV+t6CfEtxGg5BilBRphcwP8xF9qhFSL/z4kOiZxho0I1YY13opkWeWMugfMyn7M26TCCSDHP'
    b's8BlQWqFlqqJQ8bakEWVMkxj+gOOOPeD7KFnLaVKywGfHZYmeLRqcRxpvCjHWie9okQt0cwEf+fPJBU7TralJu4h6NJR6koAFVEJ'
    b'OcwZmwL3sX+vlE8ajZbGm3QDFagpzT6hGWNlq8ltECq8KpAVRgWcja7zkDnHgYfBnLo1eC16ZS1wn3c5ARnylJFY+Nwl5422pq6K'
    b'u42FzhiYQq2cGaqJLa8msKyMfbVHp2vgagbvMQLrG9BPhQ9yFNzq6OI5jTcZZE0dHbANQHUCUSyGqKgIDBBdSQmVdPvQyl1D0gnb'
    b'gehtTFYOfWNPgzWE6yjqhLpoIM2VVNcg6zZPDZJomldt31DVwDkrWKcSdl/jhVFslKfG5QKEd3G7YAuJzicxERkXrCIViSIqqmyq'
    b'IKx8LCjY+5zt7lVJa/z+sXwj8uQ4lv60AvBYvRqIlOO1XJpMOJVF4wZK8uqQR8FBTm6i8apxJVmi3KhdBL8S48wVeDjTifr0Yv2f'
    b'nlFgDSIv6Bxc1sVsCsjFpJxwhrL6cVEVakWVutgAh5lH8upNxQsp25sZOSxDoBJXAb+JldUeklJt4S/wObnqV9f5UrVpGEarmTg1'
    b'zz4TBlNVi36tLhfTldKcj4Dc23RGq1uWPzbw9KbaxGbC/V5NDEP7buje8fiiqfy4iS3B+dN+hzhFRTrERjSdKHJGemFcp63c5Rki'
    b'UZtTvnokX9Tg8/WWA4iVoXFf2etZxk7PNpzVH/gdQ2wkdlRfdkBOUz6eHtcqSTLUkeM18Ozlw4PWaDcMoFdMZjmrpWlSrb4wdSmF'
    b'8UOzSv2sOpbiz1I1/H9DgL7CmAnnNLTj6dshZea8zBfPh9hMkFKHwrmbna7hgsoI16MVtCbM1G0BAG3mJgy/Q+a3DftHwqzXXgfR'
    b'p495TLHNHq1uzNyKS45JGY0HxeGiIkMjwSIzmvaHJePyVgZ0KHcgQgT2cUWnTbSjFCIzKBdLx1c1+HMSwuN1Dk/alNRUO0QjWQ9o'
    b'5XHyJ9H/O3KlHvtXuzz6kjyCiAQrxWL1ql65eVygezK9Uym2IusaSGccGmlOyUl66Ht8E2fU6E+LYW7BzKMxf/IApWgg3D6OpWAg'
    b'gWyky48Zx2OwLOxI6YZ/BQsDG4r03rt472FgCgUD/8qK2H/Xm4CapwnTbELdBmoK0/vBiwOn3qN6/7AV524cydZXj0SOz+ZB+YaS'
    b't6r5wX+V+CXjjvUUpnQ3tHSrlFnYUUx4V21qrY2/zuA9GJktCqKoX5I+LdQ0rmS8CuIkIl66HJx/MqUe3qK8+9SODY6LV10yobWy'
    b'X46tB1ovVm623cwqhapK6s8qjkPxJvWQreK+S7T9RFrW8k6Z8cM6DgXvRLsbFK3TcYifvpq4naUPdeDUhNYYv23O2BDTWwjSAqQe'
    b'6g4MaLwLZhSai2eOlosm62hGk5wxWBIz9jxnXwu16l75XZ40zufLqT/l05eZ/O77GmXwSK919GdMftssx4vFOvZLYcWIhI9LJ70u'
    b'+nj6H1BLAwQUAAAACAAAACFc/dKoVZILAACkHwAADwAAAHByZXNlbnRhdGlvbi5qc51Z3W4bxxW+D9B3GG0AYTdariUYbWIyK8EJ'
    b'bDRA3QR2gaIVdDHaHZIDLXfZnaFkxiRgFEphOA7gBnbqBFLgNG6bFr1wYzdQgTxNL83VO/TM786SlGT0QhR35syZ83++s/T9AMWb'
    b'6M4bCHkjRhDjJU2414HnpMgZR2mRxPA3GpCcR+bLtYyIfyHaHXFe5DVBj5i998YfpL7XHWUZS0pC8hYver2MeEEoGPOyyNjZx4Ai'
    b'pZyCAF4gRKFd5K+ou9BkglYMhwCVhI/KvBYXj3gxwJwmMXwm/Rskpdj3/AHNWwc05f32lfX14e0A4TxFcrVPaK/P2z91louSgiRY'
    b'3N/OYIUleEgCJYk2CmXDDI+vg3bNe/RGa1CkpF0rrw9nhKMuzrJdnOzF8IWRELGkT9JRRlKzQPOU3I7XQzQsyT4tRuwj3COx54Hd'
    b'RmUJgsXbOyEa4HIPzmzv1ELlcGfMSEYSXpTxpjXu70akHN/S674hcLQZwgVl7QyQGHOi/eF7Kd0H6RVRRNPY61Lekk9eRy32aZqS'
    b'PObliOgVRvhVDpEELiO+B54iXuj1ymI0BFbLSHBJcSvDuyQDwtMvH83+/hLNPv2uOjqcfXOEZi9evjp57jpA2OZMiVWgQKTl5Da/'
    b'mIpTnpEzydgQ5+pmcWfEx0MSC77qm+HSUZuw/j6EpnCS998/PPQ6irK5/LmmPscC1fHL6ukhUoaA2yWbc+hnnz6rjh/U9FKlpQfo'
    b'vnDFsMgoJ1ot6Q48HJI89YVgyiDSeEHHZFqEu5yUviR2/NDH7LqN8tgP4s33CvA2zn1rzzoLtE1FBtvdA7K7R/n1pTR1kkUyyQiD'
    b'm+Hq7ihPRHIiDP/2yUc4J1DFRAlDuh6gM4Lfe/OgKPfApQlBmygS2kAo56SdF9zfVnG8o5N16t5UEjDmDcg5Zm9SGRh1i/IaTvo+'
    b'yeJNkkUlGRT7xDF7ijlusYympFUMKPeCoNPI3cY1QqBbhDNfCGUuUpaGEhmzeFNszGd0IMpBPhbbV8sSj6NuWQz8RcqrWQbEUjnD'
    b'FbSKfRlFYRRFooIw8KF/Ry3J57b8jLo0EwGg3RtMNRt2QMEz6jKaGpGBPYZm4g1JCfYB4RIiS4bX1tvWUdsgge/N/vHd7LMTdPrg'
    b'YfX0MTo9fjj766EX9sTWm6KUZq1uVhyA7UKHfPbiEFWH/5rd/4smjVhSlKTFiDQmUO90mtKUUKUTriWxohpb0Hw44ixWrNSDF3SW'
    b'C1x98cfZD/dQ9eRedfKNuR5UJXCT8LGwpvCJEEr4vmzp6gerQxkrgg3Ey1x89i8DiVMv1jxUff3J7CmoqCQKSeboNW3oh3OcjRll'
    b'iwqK/qmsKShb0Fcg0BMoAFEBaR84lPN6Pj06/fyesPSr7+9WP0Ap/s/hq38/NBrLtGztFrhMrXOqT49O//QEqZNQkh5XxyfWQjKI'
    b'jC304rAs0hG4ZbcsDhh0FUe/WkPjJCGvcRFudaFZ0ryHUsIxzdi22N1xnSYUVypqtZwEEeuLCSL5GgNBkdiWCUx1DgPz0PGe2IOv'
    b'cOSW2JXOWYgYHQe1uDoKgEFIA8Vre0lMe9W3P1ZfPYLud7e696T68i6E27Pq+XeiQz4+evXiUCy9en5UHT71drbpTuP2ZmRkND8/'
    b'Aavf/1N69/hH8NarFz8K91VfvDR+y/IW4+K4cfLpJ59V95+d3j9BjdR16IsRh3ito0KFA2QLkIkLoKHPvjl2DkDbTZkNCljoUwY+'
    b'GQNCw+mSdXcJWkWSFWxUEnc1o6rg2nBKSRePMt42quuN6ZIyTHMAAbKshaJIMluMNQYTa+q0wms3MO+DV2/766H6SnNf7gj1WZSR'
    b'vMf7rY256tsvDgBMHCCo+b6g25ZHdnQhDhFgxcZ+1M0wtKGh7MOiGfSIptV84UCjI92hXX9FXBNBp/ZFgNyBsG0Cg/kOFXqe6VHR'
    b'cMQEo6AznTYkl/0hdkWWK1CukLemFF/bCODxEjw7FtAm6/oKoTiVbiWOJYsALWypDXVUIidwN94VkFnZPo7XFUJaWG/YXjNwIauE'
    b'3GYdOliSYcZ+AfEV4RTGEGUUcSI1mMANEwDCN8WU4Dc7NTQBB3XuFulYzDfvFSOZ/O9nYri4CTR+w6LdouAuCp9rDFCy8EDUI0UH'
    b'JeQ1eKrZpo5NIVmkFkPFB8QD/DpoyR1eDEN7P8CxIoO60dOITC/8XJ7ePAALQ1DRPCelWkJb6PXOojZa11LqPPQXubUuBxA6VvCN'
    b'UEm9CMxgZv1tAcV8H2cji5iaxmd8DPH0MVDFkmozjq5cuQLyeh7IcgvyIO/p8wvswcW3JC61Pp6b1xouFONgAxH7kMPk9jCjCeWx'
    b'2J5MzPznHiS5Cls7vBq8O5mY0x2jmBOjaqKG+ap3GVoLJK7mo62rRpNlUwAkEWMQ06FW3lzSrE66H8shdwkWR6uraOUclN/YPgPm'
    b'u9fBkC1MHhthwEG+MZZwlpkK//Z19cMzdPoYJqQj4UBHTEF2fWNDjIzVnz+ZfftA7EPrOay+f6mP6/VgfsOzlUmbrVmatHABWtw1'
    b'eyak60FhyXhcj/CdZqTOp7sdTaJGEdpy3K9GjSVVCtms2Gg4VLCL3ZnJ6ryiI2cyWZGTR/1Wxb5X0djyQ4G/lgwhF8MxxWePjGM9'
    b'LKwtGVEWEeqWhKhbXr3Uhv605rsCbVkgZogmE8+r1XPfpIAzQQZnUNE1Wyj8gWwbWjxoH3OIWoa0e69YcHlDqcElZ7+mvO/PnQ0s'
    b'7tpCFw5py4wJOCYSS1JG2duNGR0catQH2V256svbyPRB1Hy/BDYx66p5OhbZjNdBamcB2FzsOuV9jZ8BDSbFgLTUAAAxAQw3RCeo'
    b'EZj0VN1S343eeefteTeJfh43h2Qrddd3uv3mRjCH4iSIc28TL+PwEGoNFF5tE0BOvlzmnAyGHGCF/vbuO+bb2tpC6Ah541pwRyC5'
    b'pdpNsAv4ds/smXttg4ve/pnCjTDnghB6/y3J4K2N9fX14JL8NAxMgmtC91K99G4MPN1brY11t1U9+TdB4/FXBQDY9cU+aLqebYMS'
    b'V5pWGNypu6IscyWB0GD8ak4H8jXqdQFefNtMAU4uXMDJ0IdBn2P3Bl0utVMbZekC2L0meYVNBhJ/Oy3dqClBJSC+a/tAK2orASDi'
    b'ewn0oT0vFG+1pHjyuASaF9NqpK/bxZn0mI3zRByyOpuWB2Zoviru1D7oaENMGxhCw8dIG79utpOJWFYt+Ob8ZgOH3KYOchVPc0zc'
    b'Zn6tsa3Y8HJsswN0ORsdLHBbgAYBwgeYKpmiBCxhudlgJ2AVGSbL3hQ23n740jqWpXiwPJ2BXTK0VpeRbMZp57IzlXLvvHQJARJB'
    b'NQ2CEabIewzxAvE+MbClgyhnqDjIRWfUNdbS5OLdWYZ0hlreBoPI99be7OSBGNu/el49vYtcSFMd35UyzJ48nN1/hK6xpAZGp4+f'
    b'VIcn1VePIq/5xmAKOAwM6ASfNMO0gX115shPa47FGAeNQO4ccKlYV8Oo/BoJFADt9Zr8ZcVbXbVBf07MTy+8T//CZK9zIls10Vjd'
    b'Dk0ahieLDtSeCZyt6Fwss7raxODi/TimOatReFCHwXJ0d1aHN1fYAb6AGCiV2eRXgC6KNJCPEhhpO00brW3OT6Fw4UXGqyM16eMc'
    b'EEtouASdc46p7D3vMFyrA3jxNKBl+nGD+kxSmKv6S5nXQ9OSKruoilMqXofe/tJhfzg4+1dLS6Kgp3hxc1Mq+OEuZPo+XNCo9BcG'
    b'koCX//c8vrYhjv9yNNiFe88aiCeTjWBT4ISF1I4KJbNvlbI63Rip30atViVJijJljmp6JWKA+fRDvKn+6+yDWJbT0erqipqSrP4N'
    b'Msi3xjPgXTi57Gfl11EhvMNGuxyOtUVGhEmfZqkwvnrEZkpmc8/XJWhtb3tqkvNCT2SetzM9P7izAqdLs6gLqkKdES88xxFkcu7X'
    b'RK4S00B8/uSN/wFQSwMEFAAAAAgAAAAhXBiPfsY6IgAA21cAAA0AAABwcm9kdWN0aW9uLmpzjXxrkxtFluh3fkVRjtmWrGp1vfTq'
    b'brUDWJghBg8E5sPuKhREqSrVqnFJJapK3RJeR3gGQ3gGCGAuHppZ22viwg6zS8T2gAFvLPfL7j+Zjy31f7jnnMysl9SGicGqyjx5'
    b'8uTJ886s3rmsrH771eq7e/Rz/9H5bx4pq3fvrT45rePv+ScnyurhvfM/3FndP1HOP7oHbcrqzr3V7XvLP7+HEMvfniz/7avVyeer'
    b'Tz5Uln9+sPruVFndfnj+1v3zu/eW735eVy7vPFWpVJXugXLjKUVRZzFT4iTy3UTdewoa3HASJ8p05MQsVrpKTz17fOf85K6yfPc/'
    b'zh+cqJqirr77y+rhbXxavvW7s9PfUNv3XwLRan8vxeDNIifxwwniaOi6pjQb8p9GQ88BxlPGvJenCEsTGppiAoymGHmowJkIelZ/'
    b'/AjWT9N/d2f5r7/LTzpkTjKL2C/ZgsM+60QRC15/jY2nLKKu1w0cedWZv/7i5NfMxVlffyVicQx96z3XkDZsfm7hBuz11/wx2zDd'
    b'S86ABXzC5enp8l9hy06+XH5ALFp9e2/53q10U+/eXT78YkP7O+9L+Py2n53ezk83Dj0W/MoZEyNuKF6yq6hnX5+uHt7FXf/qEYyP'
    b'htC2fHBv+f7n5x98tXx4Z/X7z89//xh6xsEUuq6+9Iqq3MwzP/CTDGXkTLxwjCje/RLF6sFtkDMYHC/ihI1hP12c8pvb5+98i60J'
    b'bvHQZx60rh5/e/7pxwXk/niaoR4zZwJg5x/87uz7h2enf0CSmOdT4+rzj1Z3P+WNScTY+roCf8KcCEFBlk/unv/pvbPvb9FkMNvO'
    b'jvKKEzlBwAJlGoVi85TrjE1jhR2xaKHMJn6iwOKUZMRgCueIAcZD4Gjg4S9AY0cM1Cpe5Bxj2xRFrg7oh7MJR4g9Vx13BLSAAqH2'
    b'pOrCZ4WFVubaQnuT1KvXtGvz2uJyvalrZsfenl+um3YLG2x9+83L9Y5Be5viCP1JgrxywzDyYsTAn+pjZ1qZ4ruYplKv16dVap50'
    b'Dyb1JHzBnzOvYlSr9V8Dloqqqemjolbzswwdl28ItSnKAPR8t6deMnTTsiwYeEkfGA2Tnow2tNn4ZHUaetNW+5oYdeSHAUtwnNWw'
    b'DLuNMKZhMKtJ0LrZtIb41NHbxqCTjQMpYgENM2yr0aJJXLNjDQhB07Jtmq7FOrbjZsMS5tAo0wQAgjVsc8Ang0k7tkmj7IHrOtko'
    b'z4mu09KasAyDYHXDMYlYw5RtttGwm3kS/cMJn83WW07LIcosu9PgLBk22k2dZuswi8E4GnaTsziVlGkYLCp89zRl6AcBKUt4nWnK'
    b'se8lo65RTXcgYmBDJsrWPg46pMEoCF11q8afBKJqbUslXNiDv/jOsWILf8ratvlE0EMP0LFzsMXJvFkk9tiPmCTWDYMw0gSNGpuD'
    b'qnRV9QJiUSl/ArWTcMLylNIcTyJU2arRzLWti0gehHOuaNqx5mkjDUwTi3wnyAjl0t5LwqkW+x7T2MTTmHfI+iD7pAM9OaavKf/Q'
    b'ndeOtX/sLmqe9k/dN2ujveJyaTt7PZzxn/pa7x/S33+k3zn99jWcDOeo1sRwRY4sQvLfNwWGN2EkJ3HjUDlpeSgtH4bKhVU3MiqZ'
    b'DRhwCoGQW9GFnJo6oNAJ28SdCKxht+IkGmjvNO6aOlm3Z6LIWdSHUTiu3AjY5DAZ7VL/Ta3yuuZXuwc30pXwGZyuf/mqk4zqr7x4'
    b'2dwh2L0URDC6B7MsahGHc8O44lS1N+V7DObMqfbloJtV+QT2/zW03sBEBQQHFhsrA5YcM8bNenIcQmcwCme0RGFowyF1CpvKPMX1'
    b'I3cWOJEScwdSf6pIPvKhMq9qA/4E06QUcBA3CuO4O4WlC+mL51q86HcLZntPLBV9weV4XosXezeLaIKw69T9icfmLw8rTj1i3sxl'
    b'lcpUewO4SnNUptV9/vBG9cp0941qiZCR/xMwHGzGkBf5gSbEoqf300erX61x2XR6QdjXBuLfkd/XHPw3AzWKo9LdJotDog17W280'
    b'aI/rbQDvkaSWWvNYtHpbTO+krWZhmgsMRpAIixGPHA/s0KWB7jY8U10zGe5cc3Obxv35Xtn+obAETHHnZNHmaLXcBT0v8Dnqqka9'
    b'mdlrmvQJNtiF6CWcSRKTuZYstMRPAiYsshOAW+qqceJEyUUkg+4WidYU4GaXD+12VXhRryTzmr2bzLfttRUdKm7ggPyqwWTbmUzC'
    b'hMJ39WB/CsqneF31Kl+owteovJS+VpJFrQUGX/kFGO6JV/RLqbUPp47rJ8CjerNdcA07Bz+Bm2a9kXFT4oSRCSi8QsMSGkajEhqF'
    b'XbASdxRG2Eh8gPYD6EfO1rb2dxDkYH/nsLgr0iJG4Nd6W/vxUZ41Yx4AqhADseNnQ5haV3Sl3TEVq6MDqRAYdVV/fKgqDtjP7QBz'
    b'g666/D9/hUxJhPur23+FGBYC/noa/997uHz3XyBlg0QO8rmT1Z9vLb/4QVn93x9WD94+v3ty9s1DZfnRh4rIxXiSIMEJG2R3aWZ4'
    b'W1n995fLrx8izB8fLT+Dnk8fnz26dfb1LRipQN5x9hiywnu3V/91QmniN4+Wb729fPcO5oew4R4bxgf7wGxwAYrv0bJHThCqyOjt'
    b'pv4zYvN2Cx+E8zZNfBkx/3CUwJsNb4CB/dyZxTHE+M8GMzCriff37MgnseqqFu7eDp/kYJ/H9z+PHM9nk0ROGoFKsO1DaAVsMbhX'
    b'Bf/Zpu0HDXY6HYjHEA/1hcNhzGB2MB1qEbBlOR02XAM0SmDNIfPYgOgq0nOwjw9OUKZvGECss30YhMcb6TNaEFy6YpJM/Fvmj1Ki'
    b'tyBUHZRH6kRakRRooO3akvHr1j4LAn8ac22yG22uSiZEu0qELSZKKbRAlC81ahYFlUuF9VTRUglXC+71GigDYKR+5TDyPcqleKis'
    b'0C4pmG2QQ/Vl9qyh1oynmEshtOfH7siJDrHcQDIQcwc7DKMKGG+QrW1L35vvd1tt+Kl1zXaV62B9OotHldRnbINn0CkAMuipTxmH'
    b'3QROa/VmQ9vKOA15wZb0bHKaRRcQ7C32uwb+wDT2pmmAFDChOE2rbdLTT5yG2w5iSRfQGLpmmG0NPRv9yme7pUEKQ8+WbmTPlq0Z'
    b'RoueG3one7YQXqfnZttOn1sWjNUb/LlpiWexb+VVEVFautmZclVVrZlfj2mQYIBiZqKB+l+FZUoxU34UpVFvVbU81CXPG7aGkBea'
    b'2lZmT7kQbccQrU0Lu6VUhB3GSK1HODAM4Q+WfGjIh5Z86PT74CA3O3MegeUY81McuZU58ksd18OKUOrfIFumvLmUyxh1NEtb1b2b'
    b'UoNeG0WMKZHjxxBpjsPZJKEagwOhqixLYDECOqc+c9lWDI7ZZf4RQsFajtgijOrlbcU0yAZ2GprZ7midJuy/pmLaq0KUCn2WroO6'
    b'QLfRgX91q9zfkP2maWgdW+vI3pzOcEbOaRMaDUtrtkzgb9azoB6jozU6/WqZOIxDYM6m1taspqZS+p9iLy+kg7qi2bAgIKvR1tYG'
    b'ZJaioVtgKZrtJhoKw9xsKAxLaxhkKJptfEINbhhtsz1A4bQ2kCGG2h3gWFNrWKRtbfGMw1vtwdDt4HBTyDaHxglMhIY18GeE7jis'
    b'6Q05dDW1pS9PGYbXUQKmcwzcjoXVjKeibvXGjM1QVKA5gj5nAhKi+GMHLOeYOVioHKMP8mZRroS1UTaaVodzQUNuNm1NxUqK2Hzs'
    b'bJoXdoIwARdgQwxba+rrm7HOtqbVQFYZehs5AS/NBr0gK9oec4YtUP26Xc08VT6uil1ngrGZSHuJADB6eoeQNTmy3AvfHQ4ldsdu'
    b'eyajAlKTeRZrqpQsbFF8l/H/NZ8pA3BnqFYTLNoNsXhGWjgOj0TlD5JI2JeQtib1Yi5WPDy2WQ/BNyCvkWkt0JIO0iVZJpSRJAk9'
    b'QBNWoDU0lZfRcv0tY2P/mjpypTMbMKCodJTvW0CEDaq60GwLOZ7RUepGk5DvX99aGmCDt7I7bfhPg6XhugqE2+i8mppF6ttsae3G'
    b'ExCWNj2AnB12nTOgBZvZ0SwyU01Da7VLDGyAabA1G82V1tBRCDJCnipklgTa1OwW+lR4bumFZwiuxIvZLL4AFEqSazsGY6i5mbhy'
    b'3oGdtcFJw/S4y5ssVGGHQLVaBXP5JrXbTa2zZi4hQ0UqMHMr+aicAK9JHQma4H1Da9slnoFh/6k8Q2EhN4HsgJeWXXyxuQl1dacx'
    b'JBvYuECVXecIAglU5hS1qZlgbXRCBjYeCLHFcwMFRjyj8HB7wVqONwQ7ba/rb3o6A+qaQJiAiuso7ixxjp0FanbEAlgT5KwOJCSB'
    b'D6m1ErsROybIEcPClvImJJ7xRj02LRRCUBET7SOwoFF0qdBhkKR0xP8vdFJWA3xUq4UuqrnZQ8GetJrcQ3VyT2aH20y703BcZLTe'
    b'uMgjkwZbjU2e1zJpO00NLLH1ozoOumfCfyjXZPJTKeJyj31mx5T9euoseC/0oFXhvaknKYTEuBXzbq+/R6EdcmjS1fcmEIfb8FOr'
    b'pTGb053sQNtlM60WGvoejebk9tqd2uQy+FSg1qi1641CtbBlZU2iYCijsIutEEpHKq40FXrv1mDIDGR/s1GSwvIutMGKIK/Bbptg'
    b'xU0b/mvpGyzzXJvXrJTJaHlLJv5CGiMGq8mplIkuEGwkqZHeFs8Uo5hsiFG2ta46Lzguw0rnKJxOWaRxLSHMypEf+wOIg5MRRNGH'
    b'I3J8IUYqkT+u57YRQlcIcHs9zDRwyWRWDVhR4aVlyBe9IV/6mgLu9jqOBR2DMK+DAm9YxeeGfDbl83o2g/ItcLQp5sX/G5nI8hCC'
    b'KMXaIH8AQ4bTp788RDNt2+InOx3HNSG0S01aHoklkehisJ4iQySGZ7o2HSa1G52hwyQJNIafo3UsOuwauC7jEaFdmgg4Ba4POUWr'
    b'BwdReAHJEi8AJl4oIzUaLmakGNnC1LASo2yIfFAzf99o7/mgZELH5l2I7GoV/2eN6uWWtuhado00hhL8ir8Dze29snOiYB5CAf9n'
    b'Vrfb1a/gOZ3bGnjqLswOWWm7hWKcZjwvROEk2aaivDvCCkHiXGexwkS1PQHBUgCCx1heeAx0RcwZX5ztCEZZQAI4DeHPwW6CecPY'
    b'2wYtgFydnhuoERaPyfEZwkR6tjGysDmMhcFvWzw3KPEQ3t80LAgA6JCv7TQHbWTqWoABMRRERG1CBKGuBWZWTtDmzw0dNhHo4GrZ'
    b'dlzHLSYDfC+IEV2l19M1nSoOTW0bTDfudQdaOHlgVLELfSTWIn7EWCBK9QCaksiZxCAI465KjxjYVraBA9tmx66m5gThcbUt1kbL'
    b'AU4338yMIRkUpJyblAsCElnENoDdmAvYGMq2UP/VQp0TOevYnZbXzNRNjrUgNjAx8IDdsCkNFBdQSH06HXeorw9q2h0ee8NkbTxs'
    b'h0H5Wic/r/Xanrc+FtPOJiZ4EJ5gEAvuntdRFSyfvvMZH+vqXnuTkVb3d+KjwwN5xi4PTwiAn7/zrpvZJQ5eP4YdL1wn2HsKbzKg'
    b'vlJxQFPcZA4wkxmeHTsQ7xzxs7kgZhomKAtMSNKGxB9DUMPB9wQeusIDbdsG9IeYbXYVHXAFLKJrBvA8AclwgudwQt7gx/GM5d4j'
    b'5oZHLAJ1TacaOrMgka/pXGHIL8D0wMr30NS7sygOkSQQa0Xvc1SRly5p5McQvC0QADohrfL5vQR8I8qfx1M8QcTY8Sd8vbqcMWKQ'
    b'JoPB91516NQSFhm7I+bNgnxTxLBKD0NfcPwgTzTfi0OGK4lZACYJiT3gzK8D6mhxTTRXZH81Gzid0V0P2aMpR04wY/xSFWLNxtTx'
    b'iOE5sHOMeEpwe+LeSnr6E4PYTNMrJWPBfy90Z5jp1wHh8wEl/c8uXvQq6jQKvRmN3MY6tRQ+f6hUnuaD//mfxUo8JwFeJnWwrN6i'
    b'KuRzL5umCACTgp2YMTUP4UOWHP3itasvQe/Wvucf5QwNloLxwKDQGCfOIVMVxLxNW9lVfS9gm+G2ISAXKA7246kzKeQRU34ElT82'
    b'Uf7ne+XVn1vKq78A1QP4g/2RKQCU5f0fVvcf7+9Ay/4OYSzOSGLmwLbEm4hJZrE8vxFvB/s+IPIFYbSgFPSAmxZJBJ8uBnUK8lEb'
    b'SOL2JEwkO0RTcRbQBc9jiIOGS1z075YiT02l3aitbQLxMS6eNwmGnH3z7eoh3t378uyb2ypiEzf76PJQZeKMQaN9ktut8iLZFKug'
    b'Pp6YCTZs1XAAugBa81Y1NXHYViS3TCToTQKrRp4OZkmCVxMWU+ABf1FzkFPwOk60yDgmhopdoFVyjnW5sB787Y/fCZKUs9Nbyw8+'
    b'pSuTDz7a3+HYL5hS4gfriocTDoS/3sHqs9PVf50oq++/xGM33F+JgzibZzvdDTxYnp6u3nlf2ecan/EPe4Fj+duNxHTaf+J3SK3c'
    b'JCCrsYefT/Kn//1kf4fDpKze2iJW87nwmApp+pHlQXzP8gt8dAeWdf7px9nKNsrb1r7DY7d0weAtwe4JxPDihmMmjnDL2gR7wQKp'
    b'2iPr4Pzt9/lFRGX5718u33+srE7urB5/BppqlZWLvbFRs4r4YU3ghQprhPeDv936WIBPM+mZRRGek62+/g9xQJoegH4OEjJdMwTg'
    b'psAqcfeUN0wHq2/vnX3/g8JvnQKuD1d3TiSRQnO5npy/9yFqHcyx+vxWSavxMDklbQRxQvEc2TTbSqNz4TGyvDX6yVer2/+Zuwm8'
    b'evdzeEmZ+9295cMvBIXqAQ9RNvLRRQvPonSZROnqrfur354qfHWc9kFKM0USBzoITw6jHClZIzZ3bTCPPQqjN1FF91zBWA9DtSQd'
    b'1HNQYHpOchI8U4nX7CjJ8Qb5Ftd8CmLleDGXWM7b5Te3FVgK7ObZ6R+4tJYYOHLAPaJZ26oVbgPnDCxehtrKsylnR8scSo0B2V2S'
    b'50GJB3iVNbPMkhVHxfgfEv3SDQXDbCqmpW6yn9kND0Mx9ZFh2nl7jDdEKczYkYBSFHAWSclOQcw2uAa0Wi43Zhc6CaF1OcMhdE6I'
    b'JGjU8rP7mdWQ3c2z03tPMhdSm1PSRcMGoZjmhuGJdRDSzfCD0uV7EIsHX63wUv3J8vcfiyv6qwfyEgXlDm/9Rjn79quz09urTz5E'
    b'oIJ24B2O5Wd4y0NThM85/xcJya+4r0Eqqz+drm4/FPf+z+/+RcxGVixPeOCP/Zx1pNcsypjK2y4YqKq9kpvtq9W643nPH4HRfAnY'
    b'xCD6q6hu4LvXVU3hHw7I/OMKZDqzGC9D71JbRWZIRczgYJ+M1UcjBF1s43ByYE9GQCBicAJZRfF+VOwcUQbzq9l4AKOCEHK/a7D/'
    b'EDZhbP1iwsYVNTq06ijmde7XswtxGFYXvLg/cYOZx+IK4a1W13IRahcXiiDPTNwRZAU7l5XlZ/dW//2VgrE0v7uz/OC2cn5yG0RJ'
    b'Wd1+vHr7BG05DyhIxCCI+9Nfzu8+RFsMAndHfL9RuKYktg2mLXKNSO7nLn8jVJ3sC8BeS+gOY4HyEugGboOxO2SpFBSZPMGLWCmP'
    b'C/MVWPn0Zl7i8GoxQVHWGItAso+2WSnsZXzBXmpyuXySveKurB7eWj34YvXOe/D0EVgTUF1S87v3lh/eU84/PTn7+v9lTFeU2RRY'
    b'zF4DnQKM8rah+E1TtnXmUYHVD/xkUWYjsSUdydW0KjVrL8UNaawXHm/APIW1j/AcTeODRMGhkGAm4RQ/XonSJBPn5FWDp7s8J6+C'
    b'AWFOhGBYF6FOqVKl8kIROSlfijg3laiWFIsVe7nCxF5WmNjLFSb2yoWJvVJhQhZbSsWJvVJx4oL0v1iK2CuUIvbKhYu99fIDFoDA'
    b'YlU28ZnxXH+ecFnLMZtn5lWZ629K2Z/GMfVoNslepv6UnG9RM4TmkxzhOp7GYhGMgR8aTluaw4XtElPWKVsETl5vSjUsrTk9G0Is'
    b'6kxoQXXemqNeEJFdSS2XgtKbyZy2uu/F9WEYPQ/pbKXiexrPPmlUTxoPATqFve35/Wqf19puADSo/SwZ7ZYAqREhb+bMdlpSyn0U'
    b'RlHZdbbAKYU+vfpz6/Vrz//q2suv1gUg0AddL+L16coQIYd1GgJ8g99sBkiGcvaWQtM+ftWUfqXVk/TxvtwO8ZYLMMlAFpFV5DdU'
    b'KS5omIG3LGATbdWairkNxhL/872i1irZ1100nF7TgfQGQ1bffYyf7pUZl9+kudwloHOrtykQ7W9pT2BoD1D0r9TpIyyYXVXLF9ad'
    b'QczrYyQHOf7ju5SPOv/MgDZCTxEUvR6FOhgrcDMKGAXqfam7XGxF6wFiKrFfoMBv8dATfHYKgdbq/q3S55f87q1ao+8SexxdH5iJ'
    b'bpvCNrqQS5Hb2ektRYcINR8e8niRR3tYs/j9FwjPE0f8krMc4mXbI6ytDC8g1WDcjAiF/bu/kxY38yHrdmoUHl/DslHpOzYqJclQ'
    b'op7W8sRs9JJWDKUZ57/AXwgHeaEPokHhcKlv8+jUK0hQQfQmYLL+GShZ+eJ9Sx4fsOGQERcwXqhsRCUgZfxTCHswigkTthZKIVS/'
    b'+BkdqFTMWVX0MVfkV6kQONxd3X/MFZHqOer/foKcUdXMeOJshQIx2maBuqqs9aZ9HAP1p3L+dIGQ9Mj3l4xN+e1CXj8EPyfvG0Ju'
    b'415XnCT79BHp1PCLyYkycoIh3qeQ58GO4GP5dqYz8cf8O99wKECAec/I1rhyI54N6JtOzDXBPqeOgtRQwpE8DBz3OkV6yAbaGuUC'
    b'AN6dV2isfQEFz1279hoedPlEEuJRZ2BIwKDgrU3QjYxeH8h3Ju7aqIxC4Z+lqOZHEzmgQUgLTgJWGEMEtUBxpn38f6mu/hSMNNpT'
    b'yyzI8PF49GauUl84tngmCPI+JWFTNIupUccGWfqV68W2OmWR6DNS1UZyfJRsUUrLSzFnUQ6uyrGAqj2TgI4NwC9VVKo5yNFgWBEE'
    b'9IkzhOAhyIJY7qIhpShbfhGO9VgQ/Bw3iZCDLpmi1f0f0Mw+vLv68y0kmceG1JHLzVWRuvJ0VkVw6Fv96RF+4o4LFSeIIvArOmqq'
    b'34OrIFIKxLnJekaWJdgy4goKhysZGVsXl7rf/kyWuvPr28JVZGt/wvisVM6/DkEvxovmiOMnDSzU2DeWEtKMXVadpSzt67hLIujv'
    b'pvH0xnJBbuzTfO8wKhZMWndpIiaXWUjm4HKRNoQ9xUC6uJ9EVz9LF+k9PfQtgPJkJQfLGzYDx+wNhOTLBiG7pNYKM4Cl8K7hl10V'
    b'S1N1tZoTu3xBpJ7V4KupPxN1eHJElNVcUSr8qT4UDgl/SZSnoNkcOxXtN5HKC+l9VbsY3QvPvPgSoXvlmWvXOLq/3fpY3bhyocAF'
    b'fGqhgA7eEe8nOMk1rLvLuagIj+EsuE9eRi/BpZH/CCgehYFHdGys8UvK8LidBv+C53upZGyKd0uWkSv1UcrlKxBHHFNUmw/hs9C4'
    b'UMbF2PgIfBGlmyj/PHuBqOYFyCvB2B1VgS0ipTlKv+Y3q1V4fgkLHEyIi3o93P7lq2s8T6M3LJeARwMyRU7LT5xwJVFKcRWMLaTN'
    b'edfEh4cQxEa8UiYx1flnIJUSxaWBQXgMY+gC0dif4EcWElUVD/ohepC9zrzQK9Hggb64jZ3L5gtzpH8dISWNCuxHmvLrwk4JTV9n'
    b'MViGDXPIGxvgz9ICj5wS82GzVmlup1PyBKT26+pl094rQS+I67DWA+LHFcXUtytH2/gt1WWjtVPBPnqDzTOM8mh37NFffpD0gZpw'
    b'JbsKhOXJRmucDRbUw+jaHLRFrS1yfwyiVoF2/PDzqor4RnWDe+4sgigkUZn0Fgr7/a1qyZt7qsZ3I/sLExsdNPB9HK95QSGZ/cKt'
    b'BSmunMG4VTS4FP2q3PNgzf0vj5TcCQ0lXGff/CDPwVZ//AiMDKZvPI9afpjmUXsCM4U5WEPDgloFi+ZsPE0WGJUIByHkoQzOI5XC'
    b'iBxcxMBBuey5kR94YPlQ2tdUsWhUcFz+socb4Q1lcd8DmO0f5VJzgC0EaPzQigyrqtTAVKdWGr/mk3afDmTR9Bfw0EewiENYzBf/'
    b'HjOVuu+tGZUnkEcHWHhLGCwKmNHkCaADukyMlZon4YMII6MT5i6LQOY7o/pkzXPKgYKa0uDoAh+WlZSBuPKEQqRkph/xYlO/wEpn'
    b'OmUTrwLkamJmjaBSYSIwqSMb8vF131RIy/lB8Vo8ia195Kq4EBTnDH8cgFOrrNl6sadHmHhXID7SIP9LoniDs6PYevM2/epaRR0l'
    b'yXR3Z+f4+Lh+bNXD6HDH1HUdjwAx0nEO063I5Yq962yhkWvsY7b48gCvgtYBYeSzuMIJqcLERXuDg2SUxY8Tyl/jM5Hu3syvkX+L'
    b'jA4D+Yrra5jKtmI3lcuZqzK01C/pGg86ijkGnZx1BbINUUehJkAfc3WVXl3X6vgdJql8ABsQdA+AMVipT0aqdsPbVa9aIFECK0FA'
    b'sDMyTVPV+IeEu+ols2XZNv6Jm/ynhepuvZ0WOWlCXhvdhJ6IX0PbcdtDvNJaQmukDZ4Tg2BFzkLdVS3FVm8WWZI6Yil03BFP6Zi7'
    b'10B/mfYIf+lXL9uWJlY7FcFdP7X/FeFNpPFfW5b4UzOwNA65KwbQ30XqHkw3/tGjbMVtxx0wR9XwE85dHvqurb7eSpeZUp8GhNPC'
    b'3zMRf94sJNlC+vgXpECdOxeU9fw+XhF3F7l3o69Fuz644xJ3to0rVr25a9abnMApGakr6qXhcGC36XJ1s8maQ0e9WQq7pAEnIugF'
    b'aAAg3pG3Y100m9P6hAfUxUha7ofEDQuT9ozwAL7chkBv2dejFdrk92jUBluXn3yePyGZ461yTPLwwZCJmlT9efGK7fyAUsn5fl3X'
    b'DTDpcwh8np9PYXMnie8EEP6AeZ+n0ZC1gRB3FIYxe4VvR8niJvihOj9JwswTZsqdQP1Msam0ZMG8Bkyj5/XjMApnU1nJ7nE8fVm6'
    b'viIRQwy4zR+LukUHuXwoISr8hbDYGU9pxxGgxw+qBFitBlTliuSFceBcYNB6eV5KYo8jBtdfHEa5YGHkKxFD71bJHyhpiF8eFGI+'
    b'W6uJEyR+oFdLD4U5QpLvdDPFSRwEfN5uSoY85hEN9ELTaNya7wpM9IJXkv1gN4dcUya7PNm+KacpngPKI611gqT7nE3ikT9MRD6a'
    b'C1WLkSoE+81qOmgaFg72eJk6JzjAGF7yyh1vcmYVBRNP2ugPDhZOa59ORTF/OnrQ5Qk6Pwi9orRBtKxclVWeiFLesPEYVXwcJar5'
    b'+jo5paq6QC30sFz+zrnW0vH9jmKiThYa1yebTYaQscUj5hXPJ8R0OXeduya+rUxZRHYFs7RJeFwBDlwuXgjfMFXhID/H6fT8RCKo'
    b'rFElzxaKZabSIYscHfvjGX554V2NLzwlL19e33iUIVwPA/rQ7mdogblri1UK9+jXGATpAiESiitO+CHykhcAipc8ylcAUqmUVUss'
    b'zokjKHhcu85wI7vQUMyvchVkdI78drJ0jZS0F830Xl499tKjeHkUdoOvGlUtvznpZOmmyL9P2iP49M9GacSUDbvJi+95fcxWK8/f'
    b'S6vGplSWCmXH9PArS+dTLuzruOrCIvNXEEp0y5WtFTzThaaDU5tbus9QrqPyG125hW5cQx7NmnrsrQn5+jWQJ+pOeiNsIyXEc2Fe'
    b'8zSVrn/82C2Swg2SbCcu/Ghk090fIjtzkC/xT3tuZBdBwAXdrCLs/wdQSwMEFAAAAAgAAAAhXGawlza5BAAAoAwAAA0AAAByYXRp'
    b'b25hbGUuY3NzjVZbj7M2EH3Pr0CKPikrLSswJCFGrfo/qj4YewjuGoyMcyvKf++YSwJsdtuXJMSe25kzZ1iXYAstfCGZ0seWa6UN'
    b'XYPI4zxPM8Y/j0afKkHXAQ8jEqSZNgIMDeur12glhbeO4viwI8OBb5iQp4aGpL6mFylsQUtZbbbboL6+c6b4JgyC88XzvQj/eXtD'
    b's6vfyH9kdaSDB/wnLZk5yoqyk9VpzYRwx1yxst6EO3REPpLz5Z3s0QNevfoFyGNh6ehfnAsMQGJ3rM9gcqUvva8uWsEEPgce2WIR'
    b'iftYByTYBpk43FfrGR6UOgiE0XU7w6K7zvf31celuGF4hom/d78ty5r+V8O1gaYVsqkVu9FcwTVlSh4rX1ooG8qhsmBmLtq/T42V'
    b'+c3nGs8qS5uacfAzsBeAKj2yugP2PjHxCtIOaAVpjmYOTRjAImEHFnFgJQ4NBRZj+s6tg9T/CLZQDiloI9FL+/TR9XAgxIELyMnY'
    b'F4dZ4AWDIVe6gWf1XnayVldTwKxhFcY0WNIrAh3i3TZbEGj7jM0PYgfbrjgqqwKMtJNKw8jdPJkGr9ZaTjDt8mpH+ricw3AEzyXa'
    b'OjyRTmNVYV9WuJ9eGqsZ3eydG9eD1fLKn8xI5jeggFsQv1lzgr9mrAmjKIzEWOdQXHxIsgMbS2UsJ3m+ZKFHc81PjX+WjcwUtPpk'
    b'layAkieGSSQ47NPhxNd53oClkctz7fKsWQXKK6Jpew/P0rGZHo7LC37EUI7JQZ5vu+SeDuu+7bnW1kOjGXs6fy6ZYTrDj92jo4Tn'
    b'AtILIuFnBtgn/QSofabUY179i8HusOp2wYbDfRrzwfdZKtgJhKaXHNSAX0uKWLhav5s/qiC3kzYoVjc4McOP3u7smonf1alEvnGK'
    b'3k+KGffczMJyVluJ/Bi+MaAAanX9Jd44SDvGOaSLKRsZSDoGLttmi/fpk5hyOn2oJnKwnI4V2UUk3i8coWbgZ9+mS98X1OYH/QjL'
    b'edCTnxc4PdW4EBIGsFgIYUjiKBrmYCF2RyNF6j58lDr8x4ID+lRWDTVQA7Ob6D3MzVsnackDAB+Bo2Eyzl/v9Hchz4+KD4+KZ6Wy'
    b'KIn5CwXB3eP3lAimLr2mRK59I3WMZBFP0rGUTGn+OTPO2qXOupRHnY2czs6M/5tRj9AHYDhh02BQDtHsTQGttMHMl+wZrLE5keh1'
    b'8tHbYBRpN6L/pz1unQ7bx8MO9TsnmFA07rV/XMt9y4InEbvnWWt28e4+kQlrdHVcYj8Xiv1TKBjk+/tcZKbD0J2gWCKiC5f3b25N'
    b'mJZM9xsDHt9Xf5SAmrtxKPS8iffuPaWdC/KDjm5lTNvVrZT4B/7u5mdfiRj8tHx27oVlvNB19HUTx8ZFcxh6iZwECxfnP+iMR2ar'
    b'cyZYP/SnbucyfJ/pUe9Pa9V4bZecj+zEHUZzeQUxUi7p1zJZqOLEGPuUS9NYFC2phDdsgSj49YNBZYv++oa8jRaEfG+Bbl/vpqXS'
    b'f/WgZGaYufmVtuAtAJkq335RIdcC74+jEIoDTBfHxyHC3fzNvnxB5NgR2WtXnvfkV+veSntT95GO9MVLi1eQJSe95QRPObofXLxE'
    b'kspmg0yz4s1bcDFd8m11X/0LUEsDBBQAAAAIAAAAIVyl5x5HHw8AACQkAAAMAAAAcmF0aW9uYWxlLmpzrVnrTxtXFv++f8XNSK3H'
    b'izF5VLuSwUZJmraRyEMQbbdCaDX2jGHa8Yx3ZgxBCZJJ3IgG0kCKE6drqKOFAF1XdXkkREu+9F/Zb57x/7Dn3HvnZTsJK+2HxPa9'
    b'5573+Z1zL6IYJ+kMufMHQoSSpRDLNtWcLQzD75yhWzaxippqWyRNSQgxJV02CikyKTjLu+5S3d2suBs199W6+6ouJIjgNuqdJ0vk'
    b'6qfO9glxmofu5ppbrzgv6sS5V3OWGgniHFScxxXivmi1fzsk7rMH7sYh6azVnYNjd6NCnLdrbrVGv1VXgDVpH7fcrTJxK785D7dx'
    b'vfO86m4cd6p7zvKSs7yVJM6rJeen74i7VHMeriODzuaKx/HZKnHWW84GKLPchA93Z40fE6YS1CJr3rKVgmSrObSqfVDpPDgK2XN/'
    b'w73XIu5yvd1aJGhwpY7WuI2q02h2qmDXky3iAuNGlbRblfb+nls/oRTL9c6zGmEO8Sx7eOQp7TFuVJwWNbd90HC2D9v7oPpjYLzb'
    b'AS/slJ2dFZ/0nyfoi+fgC6qeJw7c195/476pOXvgyIdvUBPmXdxyfm45Lw/ROcTdXAoU8M23TbA9ryoymu8eH3Wer4fMf7oG2rcP'
    b'TriTqaKtRfRFp/ocuP3+mtnJjWZBRqvc/UMvMM6bilvfpS5YWyU0ArsYmHar3H6zgRa79QbY2hNS1N9tLLobYPLGobO/RJxHLfjW'
    b'qbTgPEQC6CqdasOL8vYxDzs11zkoO4+fo1h3q+I+a8LHI994sH0hSHJbuW1fM2RFCxJdtlOQDfstDDQY1Tyk7qjtQu6CzVWI/jYY'
    b'8Bx1ax8cAVW79YTKop7HJA+54+kaGER9d9SkKvuGuk8PnaeQQMcvPBaQ8ftvIQ25hZ2VVdihkWytO+UVSHFwFXHvHXa+BzGHkBLg'
    b'PmB56OXN0z5RNvNgjbNZdx5tAZXTAJKtzsNjahNLaKAO/EcDflDGioItFmnM9bA/yLmzZ9utOioMyQLuoLX5+Lv260bIPshiIEci'
    b'dgpiTtwHK8CZHmTFgeH79aTdWgVqTAdaEWt4FOu5eQxkCCcYRkgD5gBIqvbRaiDJs7SgFcHUa2M30bbzn4CGPD5hH4Oi1d32v7Ek'
    b'vgXN0Xnu0i7Ns+MjL7UgayuNTo0WE8hhp5gngvA9azo/QWZVTvBIUHW0IBsIYcT5oQ4kaD0aw6Fqp9r5RwVtgmi4rT1mKprVDW7d'
    b'maoWpGmlK1VDJgs8JTuLTUgMGtedTfcVGHqv6e4gVJPxzy8R3wl1dCqN8fcn7sFqHwMpzjmrdR6rEKPO+lv32zL3DuCUh3uQ0evr'
    b'7TcraI6X7w0PgLrMpE7hCO/8vOs8OsaIRCOa03Uw7/L162AethM0r1oBDKA5QdXhgIOJhBkCVQ+gdG/L2WshyLib2+7mqvOy+ftr'
    b'TG9ASUhE52HTr9+jXyAlKXTuVPuGGUF0fY84ixsIXWh7rereX0RZ92pUxEOo4c1V5LRfc346wY7gvALn1BbdZ7/QBL9X69wv8zTo'
    b'rOx2KodhQDh9/Is08AVF0lMCKzeIppAoKLKKS+4W9M/ndMk2FSXVhWGaqiuSCWQ0tTs/rrRfl4UwEkpZyp+2fSBjncZp7bnLG8AR'
    b'cBKkfvuIwQcPmZCgWQnU4I9fj2l18g3bMDQLdDhqdmoA/4+hZptMnKbYKBI5JgiorhnTCZQOwgUqPDSD5A0TGjTszEpaScF5hX5J'
    b'2sZn6m1FFj+JB7QwoHwDlKKVM0zFSjBKOuOcIwOErSbzqmYrpmjhskU4u3hSU/RpeybgVTQV2FH0nIIcddDPsCWNMtOBmUCG4N8A'
    b'W6W/RfwpAjD+UR9itL6O5+JI8VEczAL++ZKes1VDZ+PVTUlXNBjEWDkz2SwCCUvRLcMcL+nMx/BlAXThjhsO0TNC2JtTYUKbS45/'
    b'fuFvE1euT9wYT5olHR2hWigwQvCXqxNXb1ynBGFed6juibykagvRAxevXxz7auLqRNKYVcxZVZmLqECdCweYLsm8JtnXpKJo04hR'
    b'8Z7nZ9OZ2SS1MJ1O2+xbPFkAYtgR7aRUHJiF/+JD5+PxsAgJxIIbaIA9zwAduNZzDzsVPoMpb6VvZL9WcnZS0WHAVSyRjbVMpDj5'
    b'jTKfmNSlgjI15Y/DAQNwT9ozCVwhmumM6SsPR7mGHrmehgNJ2yzZMzyjEiQryaFV7oRLUBxQxuG8o71asUumTmIjthkbEIE/SKHS'
    b'RmMkp0mWlRbmZuYHczMGKCXEUrFYfCCWGbFnMABFJS2YxpyQiQ2gPQOxkSF7BjZlWAjSWcTQDoJSCRrpQT1OCeVeQqQJdodsMxNj'
    b'ei7Ek18bqi4KAjffV3vmArBg/p2kH1OTZ6eQA2yMFHv2ztE9XOf2g+FSVlMyIzmpiDWSCeZ7KDivDcGP319HB01nu0HAY1h+aF9v'
    b'BQ7EPhoZ8riCwxQJLTbDvssZmpCJoB53YJSCdYi+W2weZlvoL/zGBGUNeR7MpPlIPUoX4JOaG7JfVmfDkc4bhi1kRmBSN/TpDM7Q'
    b'vFXirHhwBO2OIJzfB1U5zYhVlPQMb2/8IsKuZO4PLWxAfz7vrjxis2bZfblBLt6k97WANXbSxhIOYtD3sMFtreGU1D11QSOsuJtN'
    b'PvehtNgAQ2uRlyo4HQMVG0Bg9lA52IPRNej4oD/qPTIEDmB5thABywLOPf8PsFStW7ACe+B6qC4B94UwAdQq7DKyUZ9tymPbRYqY'
    b'J3LiHvhN9eBtvAdwKfYkTEWyDH0q7bEKbiWp0NgXn0Qgoa6YiqBvKWspaBMy9yAmAlUMZbGLFdOUyFTkEtS4KCWy8XRGAujMpLPw'
    b'/6iUykZgF9W7kUfe6QyvXs6W1raAERYGPL1xRoF9+CiBDrjtrJThfkqpUgAYAx+0kNsHzCNIbuQkbRzyKM2SiVpMIZzaCcifMFkH'
    b'SBBJC1FSa/vR9YMuDzc9uGJhYSDVXZosnwW6DlVXAKkZXhJ+ZUFW0/WRbMYvDi4emWZ5vodZ9MNP4laX2NUkwtD3Ca0lMqIUMkNQ'
    b'bdw3rLOgGFjvLwsL/ocGiWBeHzncn1Ep1K/vksGq+JSoxoHcPaq3DxoR34URjQXnRl6EFPaBhbsUljyXhlBkpBiWWVDweUvIXLwp'
    b'MsSi95tWGQbTeHA9oy8VD55Q7Gys4lUV0fDpibOzhOO+u1lDlHSDmR1YtcKvF/hMVK/QQZ/2ieDZAq4Bh3gvuAAXRG6ld21qVCM3'
    b'd9oSeyEQikpTCjDFSPgzioXhNObvCvjiBUP58QpeQV82Q7f5p2jLKMty2oDCfqJju9DVIjOsNXhNL9PF21/vrKzAuvuoSdjY/55W'
    b'GHR8JiG4WYRvLf4IY+XUb1R7EIYmU/fHlZEcQEXmUyVHB8xbcOe5jIbgk5YJ3R43Q8PLe0T2Po+cRvA4fRD9DGHA7hGMCRp5LTmd'
    b'JnCV90XfnL9lmLmZLqm6nhyjN7mQoIuyVHgf/+B2dir+n8H0bis6F5Ag7xf85ekkwy3+w5IvG/rsedkX3HlSdnYW+wh6zwQVqXpN'
    b'zZqSOT+oG7YSQpzlRnv/rbOzQdwHq+7yVqe6C6XuA85/ymW3ckwCKsx+fL6kb3n48Ohs19wf97hfLl2+8qVqz4wZ0wDbY4ZlcfW9'
    b'N4of93qr+39SFwvi+AV2UXxheIkcu4okUNx5sxR+7SqT3hoZV6YhY2Gs8fRECKotwal3oVAIhIqSqttdI1i2ZNv0eqnK6Yxs5EoI'
    b'Uslpxb7C8OrS/FVZZOAiZQeFAVWOTBhFRDI4/d6TlMi7bwDsE5GPczIx8oTf8ODCZIn4jBGP+/c4ppwIMpPQFS/a0AVgSREFyVSl'
    b'QUvR4KAiC4kJ2NCngQ5vpVI27t/sQgxg/aouK7fTHtXo2dTgOX4pov9TNfsJ0qSsommKnJ0XEiFXoKTh0ElV1xXzi1vXxvz5lD2I'
    b'kNHoc0HKH18pXMN2/+6QigzO0dlVw7v0ne53nQt/wndT9rJHYPQPGjI5B51NSJCeF58PnoCkMVNCcMVgdxBKy3tx15GFST65J70A'
    b'XZq/eDM68xolkz7OsAek5N9Lijk/QakNUxSS6GPDVKdV3csadiI5o8qygtl6Bl0Q2UKJl1GwzoZp8NAoEfAB0b9nsXGXbqWIIPTp'
    b'0roa1AfTLf3OzIahZMaQBxmZEIkPpM/0tGK++yzzDIgcBFO9s2pePMO43b17hrOIe9NBXtIsbjB32ocSletn0pySNGXQVm1N8YRx'
    b'JkHO9gx62PIVE5Bs5jyCw7v4ZcC39I9or0/av7VgMDkPgycDFXseb9fshxB5A9EMSxFIoHNaiHAhzvK/2sctIcM+YTilPPrOhjxP'
    b'CEuNTL9pH1FFIKahgTbYclTLjgrnUt06Pq4KAcJ3PT5RdOJPT6qcoIen4AYW628wOs1DixgA50BMILJkS4N8MS14q75qXC0sIFjj'
    b'6jP4xDsDCqR3D+aOWPCWg6vscqDwVJbDhwMJ/Dd8UykaCmchwkP8lPdIxLKYRiktgoE8WeiCGE2gfqXLwhtPSrJ8ZRacNwYOVyDP'
    b'RCGnqblvhAQliPLpR4tcEiifF0MyD/VkiXfwnQtIJ3JglZayzZKyEP8wNyqZHkxnvAYDJUdXoDuYUKMAyoxB0IL8Pmnc5ntYzJeM'
    b'ki5Dy7msqXB6HIwX/Z4T4pqj238dgcNw3crbd+9G1jO4DqbNdG18RQ/AxahrmdJnDYh9IR6JhdfBFiIolJXM9HuiRKvCa8oeAuZm'
    b'DOQLDdP3AGaqKg/z4WH4dDMCD1U83F9Bnw8HxpsM0uG4JLFs8F4MMm5J2WFwMMgIdB32DO8vAkYL2ZjTe6LPZOHgke4ZQhIqPhFb'
    b'SVoleHP1m713Toabg6pTNMRefNE0jblxDGYKD06K6sC5+EeUB7tpTyUoyRjkgU8R2h7spv7CKCiM8OxU4oous++RE1MLk8xNsDo1'
    b'HOR0SLX4HUbBa+ZTJS+VNIwj916YdDiaRV7VvTNmWJqhSjrD+36ctayot/CPDkE/jOZjbJLCIpJMTTIALJkmhkoowrgiTMXio34K'
    b'BH+9YKlJGXtvgXfvej/poCOM4s9U6A9TbFrjmcz76Iwxd82QJe10yY2J0JXd0ecoxCNv9A7eEMe9tpm+A5ZBYxV1dNWdrs7/8cdn'
    b'2BAScSJ3bFr330MxyEx9o6jocc8kFLsw/IeFOH7/L1BLAwQUAAAACAAAACFcQp9TqZYUAADlRwAACgAAAHN0eWxlcy5jc3OlXFuP'
    b'67iRfj+/QtvGAdoHlkd3yTYmyG4CLILFBIvNSxaDeaAkqq20bHkluS/T8H/fKl4kkqLb7gTBpG2aIovFunx10dl2bTs4H98cp2ib'
    b'tnP7Yk8PdOuUpHvewajrnsiJdltn4cVe5vty7EgbHMt93y/5WEfqnpYwCEMk2PDBpj7CYosgCv0o4kOH88CnpUEcJnysPj7DCK2q'
    b'uKr4SH/OhwYfJWEeFmJaWR9gJCMbkgtCindyhKEkoUlF+NBL3TZ0gMEc5snlqrrDxaoqjzJB71NHqfnsoT22W+fhL//xi/PfDX1z'
    b'foHvDyvn4U+kL0hZEznwp/bYtw3pVw4+0Z9IQcWi52GgXb91ioYcTo9BcHpbRevg5XWVJqe3JU6q2iNQF8We48PQT/46dv5yhIdW'
    b'D39th9b5Gzn2zn/9z8Pq4RfSPJ2Pzn+2w74u4Pu/n04Ndf72ZzHi/JUCKT1Md3va1eyg7A63zgvpHhlT2YY5KZ6fuvZ8LOUv7EpH'
    b'Ytz+/TjsaV8D2cf2CCe5fPvhfOTtm9vXv9fHp23ediXtXBi5fMvb8t35OJDuqT5uvZ1zqI/ua10O+22Qeae3nbpdhzxrgNPwlx6H'
    b'R9o09amnDhkc3/vueKvuKSePcbSKotXGX639aLkaOjjRiXQwH5j0fQkkuR09UTKsVOKBEGB1e1z1tKHFsKqPpzPIMWNufdwDQwZz'
    b'CnE+hvZc7F1SDHV73B7IsT6dG4Jfdo77SvPnenAHcnL39dO+gf8GlzNUoUku6nzwn8ReO6c4dz18P7U1Xqacti3rnuQNLQUR43d4'
    b'nj9wbAeXNE37SstdC4JUD+/bdZRdvhFzi4G+DW5Ji7ZjJG/xri7ftlVbnHuQ+r6GdZ2P9jwwpQPJc0BG61LcOWrK8t/qw6ntBnIc'
    b'dmKe21ZVD+oSnuBuf93XZUmPvzkfQOapIe9sj+mhy7e9v9oHq324Oq2q+unc0UkUph+dj1cQGDfvKHnePlN6wgMCpVvOgxq5p0jJ'
    b'IirCJM12/LSv+3qAY617+LOnpERBFNIHDD1s/fFci8ALNmBBVIFDeUpXvrfys9V6kyzFQvXxCAq2rjpyAIq5uILgPvpggUBDC9IU'
    b'j74HIuk6gfNDcEzo8nK53PEzgkYx1pLz0KoLAw/gxz1FidkmESiBZF8FRmRHQJTg2YEe+m1BUTp2/zj3Q129g3jBV5BYZkHcnA6v'
    b'YJN2T+S0DRK8kDUyEjZ/nm6E0+BeWxmf9eHud4yPLlsYbvG1I6cdmEWYwsZQq921F8f0sOM2oP6dbrnR8lNgCZilGKxWAHKxVOmo'
    b'D0+SgSGeVJyafW7zf8D1gq0dtngwUh93Vd3AlluwAO9gQRv66C+dvMNHjrTvH72lUx9faDc8rjeRtk8/dO3xiSs0qCZnbexdphm5'
    b'/mPqeUKCFHmHFQ9AxpG8TAxUOAfyWG1hJzoUe8Y5zoCMnT/F42f8+HIRYl3m06sVw6cWxAW1tqNocV4o2y+zX9SJlCXekOcgW9VT'
    b'cbe4VO7MxykqI+LU2zGDxfdjTztrP+nVc2z37QtqxDjwK+lq4oJNQiP384k80d+k/Zm8ibbCllQDyr486MPDdEiSg4qCn98JpXX9'
    b'SVRQOOsj2BypTp6qwcrl8VNUbXfYMtn5O4iLerLxZ3Y6h5KeqgRaTjTSPFvZX+6Yv9uTsn0FvrtoPlGPnEXk5zmNohLWhnVd8Bg9'
    b'Xa0buEK3ROhkKGbetMXzjmtIMp0aPwpDht7w3G9j7/u1g2ukeM6GkRHkWVFtNkCGMGOK0cmSl/1l/VLTVxdtZo2ac1VQ6bG8wwAh'
    b'OBkFUaAZMAarYB2CYoSoGECaHzMzxZZ5G25rB668kQLL5Te4IuKGtVp74WispKR7nrI3TAS/IhiCe/A7QMnTnE0eJ8kGnZV0Xe7Q'
    b'nraRRhQ/bwiHW4XsvHGE6I1dsNjBX/upxaImBo1JgI4xELZKWTzwmZXJ0Mps5ouHlrWjGQM2uHioLo7G21gqsi1lI3N9aEsKACjv'
    b'jYtkDkkRh3AUZsUd89vDrZeGpCfGFXiZR/2Ntp8EVbNVFehlrBrpq6oTb1jM0LCY4FfGo8Wo9zhB0a7QZ0JuUssNzKkDR0bLn4fu'
    b'jCZT0MgpWIRelMSZdng/hrDHFyQuyk0FMYqQ4q5tTM5bVAjHXXQTW+Yr8G7wziUMc3hcoS7ZkJw2YOvp0NWFK9DwugcpbKj42nbj'
    b'tALsKLMifOB+nZ4iAe8e/dYEOfFuEWyRDU3iVPnK/cCnprlV5NdzwHwhowILowSgfq0hyDoaRGi/GZetwQ5JsypFkcGjA3kTnxF6'
    b'7vQAYmf63muyLrjiqcrp6NaMQYS5DQht1qQ9oW9dwR/c6zTHALow+/4mSFUWqgcXThBdxDjhD1LThe1taDVIQP1/5xpQgQja1qeu'
    b'hjnvbj7gF/KETm18WGFrPPesylUnwo/fsFfqmTw806igIfVp9an18D2DdgmuNKLlIEfELueu/pNpYPi4aVPiOA2yeCYfQIPCMT3A'
    b'IgnNILwUC4B65EG001flUy7qGuP2ykpFXiUVBKcLfs+AGPpBm3HNDEtgo+4Z5GAdo3ExkDv3df+uiwbwdgER+TQD4mXAPswI5gRz'
    b'Fkx5DHtj+FLJrUW+KfKygCWZkaMvNUS7BdWAgCIs/LtNYMwV/tCfD8g250PKnY/PmaaPM+EzWQq8nZlIANU5gNIO7hfMcXY7bGAB'
    b'/7ov2g59AOPtas2yKP1qDc5s2LsF6UrUw7Y841V37WvPYwYIlyAch1+1q0fOkG7K9vi+V9Kn1QKcfRyEjvcdPhLQLuJk3vflVwDE'
    b'Zk6rfmfZDKuyIBbzbqHHQzjxHPdsX47iLPg44kSpyxrm8gr00IUz3ikH4Wja8HtM1vt9h0lSzxIuTk/Ux6r95GygLxQ35/T7E2jA'
    b's6A73ChszHTDybVxSiot0hBgdK5bzhAMCxl1rSxISW4cPjaIh6DeEg9LW1yVAQNLJ9ph8EZA89ySDqRW1OKpq8sd/p8LZ4YRWAse'
    b'Px+OPWZ8wOc+egi7q27piO9B5CEUhxElB4AiBbEOwvMokkkAoPON575VB+eNsjkQloJTnPpk8Bpy6um2p2AbyTCCE+mO8QLQbbEV'
    b'QNPf2zOAjfqNlsbiw/4uGdP8enxFavR1YbuuH9xiXzegICzZyIRnizcvg6n0++w5FHykSob3gaKsBW2AVfPcR43ZczbEP9Edupqq'
    b'gYCXpyB3Cg8/d/bWWGQRZGEQxaZfT4PRE5QxjauI8QkZxDC/sECY0l9qR9hucwoCB2E/H8tJJ4du5D9YogPwJiIc0DBPnEtksrv2'
    b'CaMHDX+YVnTDjWhQBFGUrBZhGkZxstz9DvpS0ret62uUWmISsOoH8gSXj5PuiFlIsonLRPKp8uiG6dyne9yXDOq4OKKYc1snuKHk'
    b'EaP70iS8xjNLlCDYW+Q58SqaJPoNCoilsMKOrrJ4k+YhPAs45tmi69I+cnuo2grpazSDafdumoVm5r2sO+5IttxYXUkjSrrAZJqp'
    b'yNseazMZ/HQMf27BBK7N06b1pwmvdLrJVA/P+QZYhhuz6aM4yA16iKuKvXEuS7ibjAeRRYH5IjJSUAtCJko0cwBSATZ5VXo34i3F'
    b'1oRZ7CfEkvOQrhSNO0NkJrKbE6zr1gMq18OYiAXKaF4Z6YSI10D0EMHPsk0OIPXUuadGTVKql8WMq7gtkfhmmf/gZb/yIybKo1UW'
    b'5SVlyRNBow/RTMOKRLsXlkVwaVVhnAxDLqZWUVMwlf+sPspThezRBYkBJ+T8KipyqJt322157H7hefJW984HXxHOGUEw4mPQ4kps'
    b'M/1YRaRMNzv+1S0J2ImuAxZETigHBR/WKV9cfz5NyowW86k4k12hPEJVVWEhJ0J4lfoZxI/GczE//zN917J1/qiBiyIsw7KUGhoy'
    b'DfV2ih+WJmDBzRoKz12wh1dPH4NwNQEgADsc7bBU15iIiD3GaXWHevTsmZHGC+Iwi0y592fPcykvacWTOHaTYBhytE+LqiSblEYY'
    b'IKL4gURxBGYeWpg2jnSNsouCHUBTmBQpLuArqDFJBEh0Ri6Gyrc4lhjys6KciarGaBGv25/XCCIbuPkkcZEFiZH3MQ6ca8iOWWAF'
    b'A0VXMBDgHdOEaIKQhF4USlPCsi9fR3zqZhO4ug2M0iDxSLBaFAkhVcXTILSseVTGgfQXgwM1NECPvgo235dTTUS9334g3YAs/nLc'
    b'bESriUAQrBSArDCTs5+Xc8ayiu4sZXjHs52BCPnvzfvagcns+Gzz2L60zDVPa8/zg5vY4iq/kBww6gBcDdDc9vAcVVl3h420mcgA'
    b'iUJBsF4930Xk88yoUP0N6zQSPArYMgcy09nn/Q4qCxQlF6znW4GsjR0Z6DXBg2intxmnO9QBwxfGC2RFqieXQ8WFxWVIA50a0ZjD'
    b'dgEERbbBT/5PrFYn/gQWOIKHGisaZmacFEi5Leuu7gt6b2zs/xSM0V9SQVQjLF80j/52ppG0rt0fCIa3FgR9AaN7wj43lzdvqBnN'
    b'2ADdMpbRUQGWecECguIMSgANEL94fmfhE7NFM0co8LowgcwSOR/gZMVSc6bZYucipLE/T8GZGTbNZu3ubfua+r7CdOVjp04Qr9Z+'
    b'rHd+pcH35djvBTHY0jjUryUZiAv3ULQH+nNF6ua3q+eUCENFyNEmhFP+E0T7UbrKvFUSfJ1mR5aBMc0rGwQzVmKOMM2EbPzJXwfB'
    b'ff2ASufflcYejQkaZ5aja8CQGU3VEzk/0RHqmRVbiDHSaGNx63IZDlcDLrh8rdqEDFK3PVtEb9Kn9Hkw8+AAu/tx7VzRiTG9ILoQ'
    b'RXrB5aki3n4SG+ep4iqqPKXBhH1CA/j3R+xVwavrrI0UdySGAyPOvi8TL7eTjU+zuhs3VqEVpk24wzkJb3uuAYOAVR/eIQAjrGZi'
    b's9lGz8U8O6suPboWtXy6EF6fTeT9YbeiTd+35/HE6hvGNUs3mXqFNIP/xTwtO8Eq3ZuyQviCTzgQIH/EnMyhjeibHwdp6ouubRqA'
    b'oKOh8OIwIQ6vdCbjdmhwLU0Sc3zIe8uMbKZoQISwS4jRuC7sast/fIrCPi1ZEMYuidGU3eNo5sZHKhgABOCk7sKrEAzw2SRHIhs1'
    b'qcMXEziY48mtP3Ed4Unyr2E9j2JO19zqSt00SpK0NOfaE6JaUQPi3MB0H1nmbVIzauX9YkEY+XEYTjvt60GC/0Pd9/Lz8XzIaXe7'
    b'FKWEsIFn7RdUd5pyRWnlV9FF2Xj8qcjggNnFoENXHdNCTCYosWfLRwqmZPm0tTVbbu2RsyYXzYThP91JxxLEUUqSIo+9kWidwrvz'
    b'fnkOJshXt+Ad2XqJ324krgRqidqWYukU+FIbcKpAtvS+NohZG4WmbKUfB/4d3szS2mM7Sz4JZAKRg4TjG6FIunhZFrCqrliRbqgH'
    b'AF/DML5fzjKlqRfnm+Ry7/K57pcFdMca/Rjg/qt9l9ksJsRStraFiM+v9YZNzgJilYvsQpnLIWaHzMYatYloypHzm82Yt2dkfL3o'
    b'6seYSQmz70r+zF5yRSyMdb6Rrac94mBLFVFN7sVmdhIkgNDEorZREHtxYZH1eUJK2d6Ca2bbo0OXljrypg5UFfng5zmy0feq6qeC'
    b'nHiXw9WW6oz1dGGJyZsC8DCKwqjUoa5X+bQoN5PfFaVmnQHGXfuTyIECnJthRAOsZ15xTTLboU/Wm1JZ5mmEpSIIQvHCt59iLfAW'
    b'ljDmhlC9Fm4uyfH9dU87qlP3FUlMYyORG2FbMwLCcSS9lcxV+02YsfJutgzN87Iq/ddTCWbRypKZyEn5BK4ANHIlPp8IuntJYSCS'
    b'Nl9org1Psx5trVqWWisTCiX6WWwheByHZZjqJjrzC59etEPcbCJLozTWl/H9IAmxhquFPyrav3yr2na4B33dEe+ZCZ2yPsxubbwK'
    b'ZD5rDVOpGF/1WsDJc5rqDjTzLnKeRLZzppgvhwEjaIeCd1k3LSkZE86KTCQeD/z/eKBlTR7BzVW060EcARRj2qoVr5i5/Bdscluy'
    b'10TRY1CW4MBX1x7lK2PwIznWB745/gqIEWL2jL+XgZmaCzz8x2f6zt5e6B0556Pq2gNEZvLVt8QWlf/vI3sPyUE/IGf6ykQGvC7f'
    b'xuNMFa0NHpRTvuWvuk4vafJWFTiS8ibX2No1vTgku6WmIWIG02wVW1cSexavWusn0HoIuHu3kJ5G10nnWV+d9Hlm3h47jmW/yX9N'
    b'bQ2yBZItPr19psMAaQMv1vfCAgXS89fYYKmRm7cVKjIeIZPUYmaAQRPP6NCPtevRW5k0bntsaf1NGU05eXBzURryx9hZR2WSSZ92'
    b'NnsXo7ucLxdpzeiJsZKlSOKZofqt7n61H1m7vuAzabX6TXCEVvFlQsiK1GrHy21PiNtrNWyjEf7TCg36aUROslCD5+G1Gn6q67W/'
    b'69mUi6jfqZ17F3v6HexbseNu1PW/UkkUaFc9Jg/RuBYr1RvjroyaoprXH+8humJBWDn/mgURgoDvQU1bslddDPWweMVxZxGwelIi'
    b'eWeH0bih67LhGYU1ulheBlIzH2r9QRYJTbyqqpCsYeqtFuJFpotd1aQx8fRXnRzzdRZ9J0PV1Aez+XtENqKvNGHfV0D2pbnUG5xl'
    b'UXbWTKwzZDJCPIOfaDeiPWpZIbC9J4W3rbYjy1TEFUSEmQns79ZbaI322IC/03IxWk9XWpuphbMWczC6LmtpRsQrfC97Ndt8t8Ui'
    b'HFPpWQLEy1ROMMicJf4tsqbk4I23/WLdQmCK/rr9MEX1mn6FPF4Qijulu8ekgZKrnngRRXPpNvLJ0+Qwm369mTO0dYky4vRE20ie'
    b'NXGmvuBnEUcFeOgpjqs+kYP/KbIVaQo1K8Cvx8wimDOmorcEdVpkO3P8n8TZ3jiBW4FZc8GF/ZsfPPS5Ygr8lEcGFn8STmD6ikX3'
    b'7ZZc9wgj2BQvgMf6Q2rcesuoj45HM+YGQYo6XgU4TJxGj/8JEDLeQlGrGQrPrsRT/Cvn4I/Vj1Hsf4wN1FMQpf/TG2pB1PiF16wA'
    b'Qu/JSw1hIUIk9d/suHz7f1BLAQIUABQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAAAAAAAAAAAACAAQAAAAAubm9qZWt5bGxQSwEC'
    b'FAAUAAAACAAAACFcQFEijhISAAAqLgAAEQAAAAAAAAAAAAAAgAEpAAAAYW5hbHlzaXMtY2FzZXMuanNQSwECFAAUAAAACAAAACFc'
    b'd1bq2MgWAAC2OwAAEwAAAAAAAAAAAAAAgAFqEgAAYW5hbHlzaXMtZXhwbGFpbi5qc1BLAQIUABQAAAAIAAAAIVx0LMogswUAAEwR'
    b'AAAMAAAAAAAAAAAAAACAAWMpAABhbmFseXNpcy5jc3NQSwECFAAUAAAACAAAACFcbv63P3QHAABHEAAACwAAAAAAAAAAAAAAgAFA'
    b'LwAAYW5hbHlzaXMuanNQSwECFAAUAAAACAAAACFcVpPkk7YhAABNbQAABgAAAAAAAAAAAAAAgAHdNgAAYXBwLmpzUEsBAhQAFAAA'
    b'AAgAAAAhXL22AHiZZAAA+GQAABQAAAAAAAAAAAAAAIABt1gAAGFzc2V0cy9zZW91bHRlY2gucG5nUEsBAhQAFAAAAAgAAAAhXO7u'
    b'H81hCgAAkh8AAAgAAAAAAAAAAAAAAIABgr0AAGZsb3cuY3NzUEsBAhQAFAAAAAgAAAAhXG/elhKAEQAAbCoAAAcAAAAAAAAAAAAA'
    b'AIABCcgAAGZsb3cuanNQSwECFAAUAAAACAAAACFcgvNEti0KAAA5HwAACgAAAAAAAAAAAAAAgAGu2QAAaW5kZXguaHRtbFBLAQIU'
    b'ABQAAAAIAAAAIVxfh1+0mQQAAFYKAAAMAAAAAAAAAAAAAACAAQPkAABpbmZlcmVuY2UuanNQSwECFAAUAAAACAAAACFciVmo3ZwL'
    b'AAAWKAAACAAAAAAAAAAAAAAAgAHG6AAAbGluZS5jc3NQSwECFAAUAAAACAAAACFcPqPStfoDAABuCQAADAAAAAAAAAAAAAAAgAGI'
    b'9AAAcGFpci1tYXAuY3NzUEsBAhQAFAAAAAgAAAAhXPEq690mBQAAJA4AAAsAAAAAAAAAAAAAAIABrPgAAHBhaXItbWFwLmpzUEsB'
    b'AhQAFAAAAAgAAAAhXMW9utmUCwAAMi0AABAAAAAAAAAAAAAAAIAB+/0AAHByZXNlbnRhdGlvbi5jc3NQSwECFAAUAAAACAAAACFc'
    b'/dKoVZILAACkHwAADwAAAAAAAAAAAAAAgAG9CQEAcHJlc2VudGF0aW9uLmpzUEsBAhQAFAAAAAgAAAAhXBiPfsY6IgAA21cAAA0A'
    b'AAAAAAAAAAAAAIABfBUBAHByb2R1Y3Rpb24uanNQSwECFAAUAAAACAAAACFcZrCXNrkEAACgDAAADQAAAAAAAAAAAAAAgAHhNwEA'
    b'cmF0aW9uYWxlLmNzc1BLAQIUABQAAAAIAAAAIVyl5x5HHw8AACQkAAAMAAAAAAAAAAAAAACAAcU8AQByYXRpb25hbGUuanNQSwEC'
    b'FAAUAAAACAAAACFcQp9TqZYUAADlRwAACgAAAAAAAAAAAAAAgAEOTAEAc3R5bGVzLmNzc1BLBQYAAAAAFAAUAIkEAADMYAEAAAA='
)

if __name__ == "__main__":
    main()
