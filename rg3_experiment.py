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
    for cohort in cohorts.values():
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
        page = page.replace('href="rg3_experiment.py"', 'href="' + data_url("rg3_experiment.py") + '"')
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
    """RG3 합성 검사 이미지의 제품 단위 분할, ROI, MLP·2D CNN 학습 및 시험 결과 내보내기.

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
                  "runs": {}}
        with threadpool_limits(limits=1):
            for split, column in sensor_api.SPLITS.items():
                train = np.flatnonzero(manifest[column].eq("train"))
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
    b'UEsDBBQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAALm5vamVreWxsAwBQSwMEFAAAAAgAAAAhXDc0emTsBQAAkxAAAAwAAABhbmFs'
    b'eXNpcy5jc3ONV9uuqzYQfe9XIB1V2rsKKXcIqEfnN6qqDwaGxN3cZJudnUb5946NDYZ96XlJwJfxeM2aNcO3bqihdUlP2hun3LlX'
    b'Qzuw/Jtfhn5AHr8cKXGroRdsaHGypnxsyS1vWngrzmTM4/GtkC/uleGb/Ck6ws60zz3Hc/xsfNuZKCchht65NziQ0/4CjIpCvric'
    b'/gu5H0mD8vUK9HwReRJ7hXYp8uI0qouSVC9nNkx9nX9rmqYoB1YDy/3xzeFDS2vnW5lWaeXpCZeRmk48T9DwSOqa9ucc3XLUSdXE'
    b'OJoeB9oLYDtX/yIMX0cGnEP9h2AT/G3guV6ogI0nfhamgXHGNSCqwQ8RyJuhmrj7SjktW3DuwyRa2kMerteI/dMpOxV6xh2ahoOQ'
    b'C2aDZ4aLlojIt0L+uAI6HBEgnZi6nuf+MWyY4zdMRcyXQJCWnnsX79DxnAvChPaRMDT5/wDXBPy63AHsBxbCVUu68UmedQiO4ev1'
    b'EHrj23PR0d690lpccs868RIc1ufQuVsMOhk6KHZoqxi+g3/MYjQbJNJsCwLD5/KRVPJw9+jFMXSFgu0y8whBsE6cH0ZBh14d3Q8C'
    b'1IO4YLgvzjiPwptw6nomq8VPw8c68eJsd0oSF1eExS0ZkJf8BWB0Sdt+fPTmpipXjC/LjEQQJz01g8jhjAryHNvc/931LduCKC7t'
    b'3J0B9z3vV4ueLRk5AqofZoxfJeHxv586TMsqR3NTS5h85+9OEZfDfgSREgiZq9iVt9CIhQ8+ht9J0RntQTlgEnQ2pyCEDKLiFZig'
    b'FWm1kY7WdQv24Rcg8ndzy2AvGt4iGnGapHFTqIRVBIG8H6ROmayccFtJmET8zV2g2tDOD3Vo1tVoqV+Tr2yH6mW3otx4mKxCaBZQ'
    b'hR8j/Qt3qHPXDJIB25jdqAzEUEO2SzypwQPi1rTDNb8gYNDvfIHOOgu65TDFic9P88vMT/3daVqz97eBTr7TjpxhqyBpkIRlZCLY'
    b'tihnht2uGFCPMks2ZCRnZdaHShJtNDEj2SndYtI0SePva8g+K2cHuMqgzR3ToAxSwxYgTQLvVFwteSz79+KxDPJqYODwDm+51NEy'
    b'qk6VztF5fltEbSUuCQfpd/HPxAVtbqpmANZJxVu3BHEF6GcVD1aMFIorRGEae9FphTSWCmI5kLeEC7e60BbzVa+y8vGxLPw+k3xX'
    b'ja35mr7aCc/kEvumHAtef7bzYBbwQAp4hOodhV+otwYwTWqoIt1VuOqMtQZuEN8SeZu+hcW4wOye8+HeUsSDi1srpQHRN8h5ppWR'
    b'hDIQznta+lOVN5CqhzUPpeXpFMmq1bBnMyADczimciQ67WpyBbIfUZE+Lc5rP3ZMfxiv9oJoBDBLw4TYzpfOu6j9hP5bYmXkYxG1'
    b'oaraiauK9im59ZV2zaLisql8grbAfwpYBiMQ8RQdNJZhoMF9VhZlwDdJ7gVZYBpCKbEmVzYTRuHS93pqNS5+FJtrz/5aWTKD75vi'
    b'8RWehRUCDY0tWQEmQfFJr8nOJXkK44Pvx4dTesBTnlxXNrA9p+L2/LyLiUxTK+e///ZR3VojuJWvJEqjpNwtMaXty/tpA0GCBnTr'
    b'RXt1xZeR8i1PPiKFjJJsGu3MXfhuWdIqYwUgCNZdqn4kazYEWVxGup9Q7d3SaAVWoyVnlLp9rLDIiKiGbdHabrTw3kvsutCpxUZc'
    b'U88ojllr+g7diC7toqaf7lXN8Nwq+uHaaiCJVT3+pNzOA59XEn3PD/RmMc2nDo3fkC+bL6n9J9x20yg1d9c0b3rqxy8/OqgpeVp7'
    b'skx2kM938+Fz/+RTp2FLp7xplMkkhscHZqNoMbv7QNvLqf3teDIwYEd6twvtMvpFk7xsOEmGv9+zO9ia1q3vTmsedlm6y9yRurzc'
    b'Fb9fG2DcZVBPFdRuN8jGBSudO89AX4GFK+mxh1MrcETpknMMIuwasTdxZe+G1Lw8frzArWGkQ/kzy+4NG7r7IIu4uOXHsBDoE28G'
    b'1uXqScbpzyck0PNDDMs631omi+8DHf8PUEsDBBQAAAAIAAAAIVwxzG6kwg8AAHkkAAALAAAAYW5hbHlzaXMuanOdWm1v29YV/t5f'
    b'ccu5LVUrlBN3WxeLCrKt7QL0bckwYNCEmRIpmTNFaiQlx1AEKK0auImDOmmcyKnsKajTJIWLqbGT2Ji3D/0p/ShS/2Hn3BeKlO1s'
    b'XYFGl/fl3PN2z3nOvZblFFFzpPkKIVLdM4jnu2bJl+bgu+TYnk9847JPVNLQrLqBMy/BBLsi0++U4ho1SysZcib/ejYnvVHIVNKk'
    b'hNPkpvS6dFZ6XavW5qS0lMW25WMzh80KNt+Q3oDm3+oO7X8D+382+6s5qZUvFVKpMQulBccsGR5w0fSXa4Z3VgqerwR//5yEvf6o'
    b'ux7sdkjY+T64/lBKk7JW8h0Xp+y2w5VuuNEmYXc7HDyGMcusmj4MjdZ7w90ODg0HvbDTl1rjvVxD86ABe+Wl4aAdXt+GhVLwj33Y'
    b'AfbCj3BvZbg/GN1bCe8/YYxIBSRgGT7xDMso+YYO6yXKKywAwqjEuVdgTrlul3zTsfk+H2pVg6uSmiCS2DI0G2jElU2uXCGSFFP5'
    b'nz3UNnTN0ZWu4dddQdhTyqatyy6aghJTTLtk1XXDk91UCkmxLZBm+MkOKJKAjCBW8GCTGr8VZ7bk1G1fduu24FLsVbcV3637C8CU'
    b'XgeeZK1USi+nzcinxiKZ3m+NMugGpPqwXi0arrwMs1SVnAajWVqlQpXGh5BwDWjmzQKfNMeJwQb5iNQ5Ioul50DfNYmcJVLZllLw'
    b'Gx8psxEfRgrT04IUFwIosp5WGvyrdnYmXbbxH2z50GqljuhDp9v/QStahuy5adJwk+YzGyCKbSyRD7Sa3HAVU/eUKjRlU+e6yWOL'
    b'O7lYVXGdes2LrRSmxKWLdNViuom8+fB/AziLCHhsj7LjvqOVFmL7CBuYZSK/CrOotahWmfRzCRuxDYGDmHcugR85S8rF92b/8scL'
    b'ly589CEYxgFj+x7IUFDYzNRcfB8miLKgeVwE8Dje5xk+70tKkkoyUgEe+IpKtCKaU1FssCL8+NMqdxgQTfgLDjSigYYYaFBKpp4q'
    b'cDqthPKLGpwVIttpPb1INYeOM5/VwZQlS/M8VTK1U/QcnIKpUi7r1TQ7ly3mppp2K5sp5kiGTDV1aLIBM5c1qmLpVHOxJUFoXbYM'
    b'VVoydX/h7FTz9MzMm3ZGb70GxDJGFf6BNRnYMDePzvpj+44UZ9B1ltA3zruutqyUXacqMwWlmGfluVYrBcr9fNZ3c1l/gXglpwab'
    b'wmoJWMU4JLQJrPoLMEeHftBoC2Ih9Oi8B4SUQcFpGEmj6LhSomuSMxrRDLOqVYxoSgb2n08pf3VMW45CFM8oKosnnptKN3gbTlC6'
    b'4ji66iu+Pe0r5RpbETtyXsk1i4ZcdXTDSpNFYzk1EWGcome4DRpGjtFS2bR88Ac5jypSc8B1bibhtmK5YjQMd3k8MQ9bFSAGzaTE'
    b'oSGUh2mJBN8+Dm7uh5tt2vqyzxNSuNklLDGEmx0SXPsy3N0O7+6F9+8o0k/ZEXh82Z7h5l7wdIWEN3qje126J2NivHW49SBc705u'
    b'zbRVNT2P6iriYlJDY8ETLoZjx5x6Rk+xDLviL5zI9R6B5EuG3+8FXzD2HqHu/omdQndtIk1zYrgtOp7wox9eSKlpKdz6LLixEtzY'
    b'nhRpwawsGJ6vRhIxtm0IY0wkuUnb9ln02QXEAkzIViqleI7rQ/5KF2FeUcHBTFGxT2msqSlJaflW3HKX1dxlNu+yYoPG+Gh+psB6'
    b'Y98vsahwmhisGT5th897wcM+am442DjRmm5sz7mTXUaaZhFAQT2gKu+thR2wBwCdrYfgqbdxUmxT8N7dvbDbZpvK0rRLBZqWMti0'
    b'pwEi9VKCl1YcGsxnPYODh3H41FydYCwBYARBb+FMDugGd7ePeuxmZ3iwei6bgSnZWoJCDWlKOdQFHgHq+yTs90a3V7gwow1won30'
    b'qB/bXSYLASQI8Tm8sQ0zIy2vdH9sb2QztRzXZNbHhI5R09AwyCUCaMmxpFzCPjx8Jmcktjh2xuizmwAqR9f3uZ6PJwNHGyDno3Zi'
    b'EsZUbDH2io6+DGEY8wLGXPoJv1QGIdFE+tIsy6n7mAiicCpF/AAExwhP4oMRHzDYoLEd8xPkOGbbaJ+Tbe2ZemTrW2gktNrdw+DR'
    b'SvAJGG6rS4bPdoLnndFd7HiZyblqGRngEtMFJi0CqDXcbqMhp5p5zhEB+B6TzC+k83FhGoWCCA7pEkaGyUwPxnANkeVZimd5ncoP'
    b'RZJjV6C/BNkKh9g3MsPZG62uhf11UEwVdB75TXd7+PRfcKIIrizXWMplU4Rmaf4f583WWNfzR2Aor3UQgjbctGZr1rJnekkoCkga'
    b'YrwYU+DTy+cRLlZrdYj2aWh6Ncv0sUHjRYHvfQWwcjxrwwLEH4jMoQnBUrNLhuJZUJnJM+nZRIavapdh6gcaFAbQlGeUGfzvdFpR'
    b'cC0DtKaaoxO0oiebCmzsa+c/TiURsavZi7hptEguc1w7n7VMZp2Y0XA6Orc5fTqyFzcgDXtlxdKKhpWaAGkTuCziqhxx9SZgtQxI'
    b'ksRqiP2iOTl15pw0DSWs1Ir1Kr7zrnnZ0OXZFAWJ2QywfQIsgnqFFtouYOoKmPedMhYZAOqhX06lSc3QFtVIp6BKHEhNQESE7J4K'
    b'vt7rwJHFuH5/L7g5gHa43gm2ulIB61ErmrZxGH77LxylDRJu3wrXN/C7ux083D++S0r4heWUVLCl2DtPOSxbjuPKZuYtqLck8sML'
    b'SDxi17z52lsJAkVM2SgLlKi6cfmjsoySJgRzIMs2TGNJjfxY9CS8TkXnROgANXOaLJn+wntqVcFfBJW8Va6xIQiEYhSa4wn4IdDn'
    b'f8llLK6NA/o4kYdfH0K+JOwO4iUxbbS+EV5/hjqmgf6bzWQqY+sBMnUhNgYPD0nY2QrvrdC8vL6KG42++Hz4AnBnfz0YtAFTyeCt'
    b'kM7XwmurNAGNk5tjTZwUD48KbYBrOlaSQ9vxDcyytylku7oHbAQPNhFykvDBYLT+hErZXQn3HzBQtxfcOOD8AvMkuHkHJnfDB3sQ'
    b'2DlkAe57wQMIkfcGw712sCbkC67D3O7V0d2HVDCQdKVPIcmjFZq4wy1BAeX5X5MPTzpRIh0j0OAfh6AhBjk74cHL7CPwhaBCVY4A'
    b'9tlOeO87ZBf4DPr73CIRtOivAeMwxO0T9q+GvUOUPRjcCdproNEdyFpx8yTTj1MqWXWPsjAx4puW4UlEc6FNo5lK728eAXS6dhM0'
    b'vI+7zIYH+2nKGny8BR8JV0HeUPWjjTvoAvTo0eDagOCKqZCGVd/0MSpONeGAyybgAjjFU81GFNHeSo1L2lOnTNs3bM/0lyGA4vHF'
    b'qxnl9Jlp5e3ZNxsZeqChqIWeFm45pnImCsbJpIdpMKaaHE+kHKiOrg64AFH6jFIysoshJTXOyzRSIw/xcAx6YBF5nHePOQHhp5+L'
    b'8u4mHPABQNNbVJnUgHgAqGMzaDJ8CifjMfcqPK6AAoIvPsPj298OnuzxERodOpvs3HSAAJyen+rdCK2WxtCK3nCS8Ks1QL5k9FUH'
    b'MQbYi0MuOI/ho1sQZPDMAZNwaJnPJ13LtC3TNk4t1kxPIB82mZ76rZXgZlfAm7G6RSAWcfdjoNaidyHRSA27xsaIJ+Yj9PkBOpn+'
    b'u5ppTdAvY9cR+idaNFE185LhSAhvk5NEn2rSxEKRJ8btqWaUWLAvHV9479qRhZh2jqxlOQe70Wt4NcQCBpgWvCgeRDf30Y3GEaXz'
    b'dZzdbiyUikoocr+v1gACEJzXX8fYzigkaikayQbdYPcZeuX6ITnWOY9iUXq3rmGT4tETwaj6f0LRNClqnjG+OYonflvFMcWvTdPf'
    b'sh0f1Cyf4gJg3bF1zV0+rzdMKPaX2SS8tNfw3sMG5hsQy3gxa5Zl6J68YtJU6FR8CC9XrmCLsuPRdnRBHSM2WVX4C67hLeCZnc3x'
    b'CoEVL0zrd4b/3gc7YRE0C64r0AFDBgIS8AyztTPqdsLeY/L2zGuYn8JPr1Ii3z4Z3aJZ9ih9CFI3eggVMIMFt7fT5NgqGqvw78HB'
    b'Yk4XS1THV8lJaURJK+qeZKHLC8FxNXRicSuIB4MeCCWCMMS1d08nd2LXkdQFWGywkxeV6BS18QUn3YrTHisyvD8IO/2jhLXjqWpH'
    b'SU4U4byY+wmXIxxQAj9bO3iih7uHHHEMdzs8ZMdhnI2Xsrwm1X2hbnSA3X3KL+UPRrK6flzgo8iLWl1gTIw4QiMYwqaaMtY+dipK'
    b'nadTrddqDMesipgErgWlAQk/3Qw/GYSbhz+8AEIQTicuQr99DEWI8EPm1ZNBRtdF5BZCDZ+thb0H4f0nBFFn53vC4M5YLH7j8unn'
    b'w8FVzH0k3NvBGIj4jk4FLdLdPtkh7IGL4Tbm+kz6C7+loZQxSPX/kD8pxuPof2MVt+t3IljcRV1TmCFYhfHNPUDTODAcdGiOoMGY'
    b'guHb25ip2Uniu3CVsgJh0Au34mDi+RPYDVS9C3yt872GB6sIdoFj6KYquNEfdfeDR6siXTDts9ByskgZ3fpJWCQW9RDgxT5bx+Rg'
    b'puGxD+IV+UEvchVwmgPARU/QcCJYbO1wE7IhkbrYdco4yFHVdYe7/TQGReoNVIPB847I9fcfA12KziKzJkNcVjd8gBRe4uEHwAY+'
    b'bwBuqVerkEVyoPvwaTf4ZkcE5oM+ReE8iLYhioupEMovvjdLLv6O/OLM2yL3X/j9RRG3D2ip8EscGa1/ByE8Cuj7ZPbn0C1zLczO'
    b'wscPL9i7tEgFZ/AOlhaH/V64sR+DCmjrzdVE/kBti6KTccoUCdxMqo9SI8FqGziJxOqOb4fxBj+4M6AhgzrxcYCBq/Kl0EF3tSV5'
    b'Aig4jq/qTqleNWwfH+7esQxs/nr5gi5LFBycEkBC3KLQp0dciI/ar/JH93OQ923I9hfrdrxboY9VF/FBO/4Oyjb3XFVMixanG+NO'
    b'sTYCOWrsjfT8h+ff/9OlC5diPMWwELKnIJHfIC3bVyUW5anSOptQNg/QbTuDCAdCKNthVfC9a2C16OGDs92KX6RA8iFq9CcIqqry'
    b'P0GAYmzixRofrM8mZvK7RJx70rXi2RNBHr8tQeFM2zbc3/3hg/eBk6PPpzZgdAs2gX8BatGnuWQty/XAjgFGko+KfwUeFdCVaxqe'
    b'zP8URLxImXqaLmRXuMW674M/odCqxD4koms+lDbaqRoYDctZU2/xLWsAxjyQnnaCDoQ6aIlKyeKdHSVzTHU6IVvFNXVch0ZoJTI/'
    b'Vcvf6oa7fIlu4LjnLUuW8nHGClIqerxnO6o59qtouv5OA8R/3/TAYwxXlkqWWVqU0jLILNBpZEm+CGl7BlhD+xioz/EjNncML/J8'
    b'flJDYz0U5pGtUt2Tozfz6I8hxj5/XhyDpmvYOnCIsCTV5MdFxa+Ig1Zr7pVWCsn9B1BLAwQUAAAACAAAACFcV/oj1T4ZAAB7UgAA'
    b'BgAAAGFwcC5qc6U8XW8cR3LvB+Q/jAa+w0y8uxGtQx7EowlZlu6EsyVBPFweiEUw3J0lR5qd2czMrsjIBBSHZ+gsOZZ85plOKEUC'
    b'FH8EAqKzJVtGnJf8lDxyl/8h9dHfM0vK9ou4013dXVVdXV9drSAIvaXXvRs/8zx/XMZeWRVJr/IX4buXZ2XlveIteUkfYfp5bzyM'
    b's6qzHlfn0hh/vrF1oR8k/VCDl3FW5gWMuZ5k/fx658qvT/39yrmLK5euaJhJUiZ5ZsP8/sLKhUsXNUwyHI2ruCgB6sYwjrLTnn/4'
    b'4R8Pvn148PQjv+UN435CjbPH92a7n3JjVcQxNB189XT2cHf67t70yTNoTZMsjgoE3Xl4uLd7+K93Dr696W8bKI/SpKKFigjwGQLo'
    b'9PYXs1v7swc7s/t7s28+nn2zDxOVW2UVD6Mq6eEiX+8cvvdc91UFdAySuI8LvXh++OnHos9YqIo3q7fzfpzSYv2qjmsxwMUf7E8/'
    b'eHz44ZPpw1uz9x8fvv8CCU5H0PX2W5fNCZNhtB7rGTVMy+tlyJ3X3vTOXrxo4ZBUaUzQiA1y9Q8f8CLe9D+/mH6Aa9G0SMf9Z9P/'
    b'ejH7/KbuGhV5f9yrSux9uH/40a3p1zve4Z27QAT0RlmUbpVJyYQdfP29d7j7bLZzX+wCDnr3CTDFm93en33y1MRrGKPgEWLQ5nn9'
    b'uIp7FbJz1Z9+c2v673/0Dr66SWNv7cF8/uz2Y8DAE30gBgJJQNqbPXg0u3/TYwxxQAfgdrD//Y89pOqrW4jC4Sd7sL+eM9OtvdmD'
    b'P0xv35reftzxuy3Cpoh7UZoiLrMHTw73dmb7XxyHAzfO9r+fPtoXHDrcBdjvcHB9hREsQceCFgGReHpz+uEOLnLslJJMWJ4Rwm4B'
    b'e//F3BUHC7jU+QUYf1fyVK47+xS4JyklHj16CiLNJ1BP5U3v3fVAPg7v7R88vQmb/cXBf+950/c+mt3fgSmnj+57C7NP7nrQefDd'
    b'ndm/3Zl9fs/BIur1xkXU2xJkH366K8iePdyZffVMbJNF45/vwU8ULknjjjf9/MHhgzs1UgUs8e7zf0HGffnMHPXen2Zf34X1EOWD'
    b'r2D8u3uzvecKQ0DQkNAeKIekH1WxFlIpE4QqIM26tCrGsaKuGkcMY4oKnvT8OsLCnw7AVxtiAB/KVfNUCuHauzV78cgeWIpB4ryu'
    b'mgd2/qiJQ1cZDUepQRSjoKntYINNjtHJTUKGo7K0kWf+19A4YWJPTDRnTFMHwQraFXqTJL4OigSRQrUIyg++RnExyIthlPVi0l9k'
    b'O6CdzQTqZ9Tx0MAaXgxMESId+RYXfdCcZGBQH8GnVESoU6MyPp+kPDUTLlovgJ7KxqngA3NUQQpUuVVBekV0Xf4ELEnVDaK0jKEn'
    b'nsTIZvp0hDAfZ1X5xtaVMdrPLL7u/V0cXXs7GgVkg9O4Qh7jZq52GbUr+jMbD9fYpOJAMQhGDcZZr0KLHLNVD6poHQansJ0XoyEg'
    b'NInScRyKDWBE4hSmUR5Br4hhj87p4YQN8HTgBWqeEAZ11BcMV781MK3knVgixtAA5N7ZPKtgYhhC/YtCJ1fjAnHGz22TjLVxVeVZ'
    b'kEZrMTCXLF7Ly7OzadK7BvsAVOKGNtAj6fd5BlRDvphAEIQIbY0QeQmj2su4OlOB0EB7HPhRkURtwgCNH/41WCJRsAhtGA9GoSxJ'
    b'9BTSarmo3z83AWTfSsAryeIi8HtIn68oDY9jUz7CP2WATMrXrkp+wNxFPEqjXnx2I0n7RZwFnU7n0tpVQKADCxZJXAYI3xmCBAWr'
    b'SR8kCzaxS8oPJesSTRxkJDvgHYZhbe1+AicyEt6jd0NiKZwKz/de9VZgpWw9EEKLTifChp1R1F+poqIKTsH2nPTDRXvmsgiMCdkd'
    b'7RTjrOwMwNsMClKDHdIH3tLSEmsX8f2LX0CX0B5Gp2yhblIcRid9u0hMLCTY3/1BSLirkHJyVxkloxj9qgaCaXy5umoR0DLXaZn4'
    b'dztX8yQL/Hf8sOsuspFXOe/S3OOSDNd9LZll0cOTykRLhxHEpMtUaAlO8UTbkvAqep174El8Odv5izf79MXBs5ueMmv6sPXjXt4H'
    b'8cCDGJVbWc8/TtrLXl7ErF9asOg6u/ynJFl4LE9cJFnrJOX5JAONzNBhqKTz/25+7Lu6CvfopPfOO57+XFAjhAzzPBaGDP0rr3Py'
    b'5IK3zJ+dKj+3Ocoz4GkSpcFroXdadZxPNuN+wHjXjxObhQAkzKTHMBadjYi7FWpmJ54t7Fw0drhHMQIEFCdb3kD8yehPhX+2BTUw'
    b'mvyXDtjfc1FvIwiER+AlHFh6vVVuASpxEZCIuL+adOHTr0Y+kOgPMh9JdXsH3FtBb/fVV0EsFX4a85IxB2tls7dXYxEb9N8jO00+'
    b'MbFAKFKJJCJ922icNEtNtqwCQL+rvBErUMFJqhHI8CDrtnTMYDebjr7uGQlnSLjlr3l/7WEn/yUAOd5wmKmnAoSQcUm/7KRxtg6u'
    b'JM20Lc4+0901acBQNcejB1zOvL+Bv7ChJoAQZc+cgSRbe0M0FE4rDEdlDVMI/E/grHRSYNb6BIMFHEoYKKk+Rbu/cPIkUEs9oepa'
    b'IJXwc/t03xCnmGC3azs9HqEjeTlKijKwtxn1DdoH8GhQQxWBtbUjGAE2WXtHE2IqWTk0cizQZO+SbmiY88pgPpj0JTFTp0z+MUbN'
    b'gPOtgKASXMjNCGaOC71qA73jc0WRgy23w54Lb3oHz5+ARqRI5vbj6WcqmJNiz15e1YSxlFSm8qqn8BMmdVH0IynQyy4J4l3x0cbj'
    b'iOhOxOfV7lHIUrT453sQgHgHL55CCEgB+f3vZ9/tHe7uYWwy231/9v5zhwC9uYg4LXTaY30caDxg50qjWSgL3E/VOuHWqwQLwFWH'
    b'ND8YIDg8E2iYyIarXaHEtusKlf2tN+KyCtZy3B1TjNagGbiI9pwMOdt19PaPtOwh+FVgC2NQkS1vjbYm6kQj7/Ulbw3/LnsRnIM1'
    b'Q7BwadwIngQjH9oIn+yoHzo7izghaoHh9IDLYPswJCP8e9H0AKiDfgme1JBYFcuC1yWNOv6WOR8fzHvWS8d98A41vmBvDAdGImg4'
    b'RKFe1LFoEBDiL9LY+iC/gt4Goe+HHVtPSbIkHDG9BkWtGoZY1SYcaqAGOwCUkZ4Dang2AMoKrz4fNddJ3cjzMj4rCTZ1ls2CRVu1'
    b'8XI8NQehHp9dubEQYTotMgZ1mjn+hEaKONVwCkNVq9DAWT8uLgOxQf3QcCfnI13NK1KfihckzGQRKDy2zBPFtmrEMrv0p2v62jDa'
    b'jQYbNgI8j2QSqz2zY0ljBZ2ZXTW9YjJw//stWTiZkLZdagaZ3rkJ6g0NnpGRXTUkQ800x6MFVHvReH2jqiM5WsTetajfJgIbAMgz'
    b'UPMM0mh9HQy0CxcIP4IM6sHTfZ/mpa1tR2lUDGsjyOdgUHN34gHqPrA3RixjsLJgZc1hTAkssRomIaoSZ7SAUF2rJy13pTmeADw6'
    b'TkyB2gpo2oiLvC1UJNo4I6qGqUBtog6FX6HnAvNK8K/iptXtBiyMggparvz6lHflN8fELrjT+UZe1DeSryFWDS2lpYYNLIohsU64'
    b'Grw7nHfmfB9CiI3OQnv3lFpqY1xeW13k322nUW2EHtyPBxgbwVa85BQL3ZqyjaBnE4ZvJP1+jGf9hJSfRVPR1sAUlPa8REvo9UHZ'
    b'/Q6/aBTqSjiCMTVfwO07mw9HUZGUqF8X/8qULnQGfhtv2QrBL0sKPialLfxRdo0UJW1DmSZgzUFsYDsNo762Kufsem0v0l9aL1FT'
    b'G2fzw6ZsC6/DjlzR7McNo+KaFYNjelUctWVKdF7DzQIvhgjRfhYO7FBOC7VCAlLCTvZsf0fqOkPEpYDLrsBYw85p4yqihdO+vhrI'
    b'Nww0nsPwosYU5f8hetIta8gbOdtsG5lojYhSPKEGdFKY3/xp2ZCNOMLtpB6Rxfzdb6ANdjXJyrioruTXpdVZpdu6F49A1Xuzr/am'
    b'nz2BqXVqbMJWWpuSsKuCYkoA1vcQ2GhiuyESjiJdCN3oqnK2sZenoLERXXAVR2BoA1CYpvuqnNO8v+VS9Aa0SSqcRJ40a6EO4FeT'
    b'ocCh2yB3lMKnVeoc+hF0wXRAF94HuGTVUDU4ayBLltrMQEp0bXfiRyQCdQ6Of9Wyg8lQoap8Eis0VUpRpx3cAb04RRfLTFmbxw3J'
    b'Mr/nqWmCQQCxvvgTOBzxatFAMnTDAPZ6616pxny75U5DzEAGWVNJzplEA7mdstoC2Szj6nIBUlBUW4HfboNhX8d0N16jmakAjv/d'
    b'KcxrBHG6sd3XYChSLKBnoQPOs5AvBFOzbTtHqMFIudqZDlazYqoZGh2zuDbt+Ay74UnKTLsQ9flHkyT9J2Wb7f36gTItFNAR4vyy'
    b'4uv7ddm148jjpNSQURpQo23NliECa5Mk+Q49UeHaWSFx0KMFEz6OFWxDrh2xXpPiqdYpqyLP1i3N2cJFWsYtlegVaWrHkK7Nt6Ii'
    b'UIuq3gbdAlpWVGRrlY9v5jXYTzfNzRAnIZeIx7mJEOn2C59VFJeU8+AVoPY7cYF2lld1n1Xfd2P1AZeHUEGEVZbBwRstajjMbtkL'
    b'VgEYM+hrKElgQyh0vYhGpmj0kwnuCGO8XiR929egTSznDgALz4vxtWEpB/NXXT5GkbygFLdmfmjIhtmtaJ0LoaMUkBaiS67HqwtU'
    b'5JYJ41vUVZBx+Oc4kZrxwp0s0ZVk1pMPCYiIL+0/qroGMWYyf8xRykNf4NO9Ed/gL7opFER3UWY6RLjZoFgk/BKPmKdY3M0VAax/'
    b'xMkXGyMkn9Kafst1ykX00T4V6pO/CtzEKGCiPc8N1Pmvz18F+5flWvBB7OSvYUJKS0A0c1uvbQrNWt2siimjUYPxw6HzlJTeAKmk'
    b'dE2DqaB0Acmqu9cYgxpJ1RNyBojbhjELcfOOhq5kyJFgsZYBgHL7mEYzUmNaqZpHn5FEnB0rr9GWRv5avNXyVkXRQtTrxaOq7DZZ'
    b'e0oHOVwQ8LYSbTibHP5Jo8szCQWnCibEEWo4OYBi7dBwOrF2aKzTIidYoimMAwMMgO6qvsrcMyJNH6GOOss1ekZerYzbgv/Njpfo'
    b'dIag9m6CVtKD21U4JQ/OGW0JOWqaGkDRk0TeaYl0bJ+GthPJgusgfr5vA4+KeGJPLnsyTLNaPc6q3q+816xcBwV6Csh0JZO+4Ucy'
    b'MuYBg5FYkSBX7sdVlKQN3FS7OcLdjIejaqtNcwqThFWHB395hhWEh7vPpre/O9zdowpO+74J4D55z7xRUuKwKK4xxP1eynVkatlB'
    b'sj4uaDHmHVY6SKtLwFLsuAaCIoq+aUJhgl5EO69M7ZzkX2ipA+ZIgydAeICzOE4rZf8ZuHYCNk6JNQ2ZYwRNDEdq1nGCdUT+hTdl'
    b'GpFARWZD1Scy4qjd333C9Xrs87Xq+VeaoQubGkGs023ZRYuyXpgK/chDcTNA2FGGNK6hzpgKFeeNm8C4rpECEIVeA2ATqJvxWpO2'
    b'xDqZoxmunXGEPcrfkt543VdHFNBYrkV9iCbwiwwmf2J5pAFjps1EvsycchilqVgPSNJ21hYHRLVubI8+diTaLTFR3e4O80l8FiYI'
    b'8sEAlLJVIOOoDFlMYsp24iqNC2ASNo/XHPNMLWUoGRU0VS4CP3ebuui9mXdVlgdnX/LSbdglUQaHxXZ062uHQ2wddNJXWFpRNSvT'
    b'9UbFp+FuCL0DOjnJxyUrYwY1tDqDymI8DcELoVAIn2FQ5MNzwm9w3AiBje1DcP3dQDgP3Ojmk0ySBqF9seB3TcvlYOXeqhoMcIfM'
    b's6SSsz/CkirGDuKC90ZN1mCnjJ0Fk3kMJG0VAorzFtQJNO4tMbxtnJAjZWtB8zalJgXekkHOsv6NmJ02zbw50jbzaR7129zt+BcK'
    b'Q+1fOK521F+hgU4uIOkfKbSkE9gPPiESrGa9n60ezDvpBmB5m2ICG9fVGJL90MtqzMmtpAkoAbo8x8/LwIWkp1NFFhuATcAws5pS'
    b'P1CCnU8DXXDZ0uS4VZnIzCRbx1uKIDPmEvUpGRY3vZX3ojQW1YH+tbz92yug528Mo81kOB6eLyKa6k2q9jvt/XK7vgaqNjEjJYXy'
    b'cTUaV3DcVe4XwzeYXm4o5afqJcYELCrUTcxFybcMEQadcZagAg7EtGjBjHtvX3k4jEjtvDul4rjGxbwP9nzOmvNsISNiVl8pOsXK'
    b'8ww3J6v7bbxgonc1jPycSyYlN9Z54DseVjckKi1vvcjHI6emniSYRXwA1IKTWWp3ZeDe59Ep4mmoTHPQoY8wrF1llDEjaPgxoomS'
    b'koRymwabCXMBMt+DVAvqMQIdLK8UvS05j86E2NFlvtngXwmc8JYnJMfJhJHl8YyDWSQ/L/eawRZixTcKM+kmma6nJB+3y/r8IsrW'
    b'Y38RF+1sVMP0PD1L5JH2KlgMKKvHaIO5pmyYIKchoN/owE/gA/wLpwt7ok3VE21iT7SJPWYumEfDv4wVD6F/l6gZDhD++6q3ELf/'
    b'Fk4QdDGkNAeTRZFTjkeUrcq2/EYAQ9Eb09sUwtEw+cgnBRkJv+Yyp1HJsIYx1B9WB4qaQYv++vsE3r15uTk5lacX7Ii6aVfx4wOr'
    b'o/T+0ciby7V4WO1Wjuus+sZBX6yjq480fLS8q7W7NjzYZO/kKw+zU5lY5IqwslqWrxoL0lQI1XEkUlCn+kAyBeJY/rgoB9nCag+K'
    b'Np1BDatKedNgNpTFahrSEiMx5yAeBa0ka2A511uuXoTZTASo9DO20NhWv7eN9iZjbsOAQjKS2OLuBIQAGCO027rWbup6EEY13Amy'
    b'MWh2Y8Vk4vp/jjkxUbUsCseenvkWWsDO8zaMwdUGDN/I074+Nlgr11HtmoSRQqDdiwpyHkXSDVjSyylXzbh0ZICqwlcKXNVMKVbU'
    b'cZrGvZBxJhAXMBBqnD9z4S0j0sWmy2dWVtxJ6fatVhfFcT9PTR8t75fhohqliJ0zUvXTMGtBPNxY9kXXdteTPtUtiEs6Yz2zBP0V'
    b'rGcQE7IrIcen8aBSw/XOGGPVO9IrUmm9kedpHGWB7e6GGFWcMJWeWpvVXS19KGZctEBU3ZSlKWFqDe8EFQg4Lut8NNUvXgU8vTn7'
    b'538S2Tm6n3nxaPZw9+DpR/R6+uHu9O4XuvpfOfHLRqrKJdgudBP3WSgwR62lnv5bZ4Kqk8yohVrQ2PFDFV11ZvEFYxiDkQzrHncz'
    b'y2nO5pZiF3aJpH58a+U/FPm2sRbFQmY1lz5JdEnupuKMRJyRTpKzMqJ2KtNJZKoElrHmUTks9tWkomy+ubmAJkBpOzvX0kg/cVVH'
    b'iSCoTZEnR1Q6XnVzvfYsYVPYqXxyTDwMcGuE8gRHjh4MS8p+aABpVkfb74uw3JkfHW/LA2UlzURVg66K5ppTK9shn6doIFV7T+/P'
    b'VLMqzxdUyNDrH8ZxsbVCmZC8OAPxrL+KRqCNI7u+LqqK3OgkUsZCLULF/V7UFFL2xgUwoqKHAlQ4K2oxIxBRTC7Og3fs7rFoIzdN'
    b'tNf4ovPId7T6rmlI1eiiLMTIcyHKbboCq5da0/+dsUrs0hebMBwrC0tT4+qnGkZ1u366AIYnJnulBoiJ0nqP/bKAy1TmgJ5gMULj'
    b'wcKi9Ttxr42PL2pUCbkSV7yf3ffOXPZmz/cPvn5I/+vD7pesh90+karXfNNP8Nu87QZiXM2EUho4hf+IrdoK6x1/WHNeGuY9ejYe'
    b'5psT8cmozaQ3zDk8+IhAnLIjBqmDaPgXWZ0PegB2G09JTxzFwNB5WOEMa+JNaOtgPaJBSYRzSh1scEVhaHiqZ0TjcoenCG6I/2fB'
    b'fmdMWvfKODstHt+RMNA3PumQ511P+xYwZxnPMQnpZhXc4Hccpw0dRwxsqSfQpz3TWy70WnWEGl97VVdyVBe21t6ISvQk0rwXUQIF'
    b'v0WacsHKUzJaMk8PYJeuizv2skWzhHC8aLbTlkZAFvMiSFKZDMcpudVGGaVnyLF1rdH8BAdr8wPryoa5v0z1gMsywY/ODnsRDR21'
    b'SKT23O8xOmnif/iZ7t2lO1n6Lz5IK/zpFv7nKrP7/0N/bu2517NMRv0/oxDsuxZvlYHj4oga+7D5MSYmUdSDTOMiRT0UU/8lCL6H'
    b'M29a+IWYkBK303oa1jLeCNVXst+GtcxnQHVg+TrsZS52RMGkfbHDBaDmtY4oCTXucyXtKvFZ+HTXyiRjZo5+cJtJKRYe0Q/qsghr'
    b'SbfEun3FLbiGhfym1/AKPixt+j8qNigrB67nhKyPLDBBMjD5Q82dKirWY5F4aKrxbCjbVU/ujlrTKGiRb5K92FnN0bVWZbBpROf/'
    b'/xuycEY/IRVJpiMosYo9XpIEdVfaTIJZheOsIqpEjiNB3QS3F0IOuM1KkpcevXDELeKxpAp5arqEq9FtxxjWu+bmSMKKIwQ0uao3'
    b'fvpzyR8beBwbdGy7om/f+83fFk2tHquSBceLs00k52DryP1E5/0l0RCW0fbmF23TuB3ajkV9ajS9StykD6Cub9Tp5YzkSz7HBZ5e'
    b'z4tr5SjqWa6fEAq1XTLToh+3cVJbeSLStFfFFkS8bNchxvV6WGDoBTHaYtNdyVMQTDLQ3LU4FxVayRaeGjbz0HUKsNkHmP7H92Dj'
    b'n9VtPWUrCB2Q77IUgcz2z7ZDpO//AVBLAwQUAAAACAAAACFcvbYAeJlkAAD4ZAAAFAAAAGFzc2V0cy9zZW91bHRlY2gucG5nTLhl'
    b'VFvR1gWKuwR3h+LFpbi7u7tDkeLuIZRgLe7uLsWhOMXdLVCKu/vj3jfu996PMzLOSbJ39lxrykq0moosOgoxChQUFLq8nJQGFBQ0'
    b'0scFh4Tw8WSeuyLi4wXaXUNWAqpmkvTw4wbOVlxZHAqqPh71xRz+4x7ZVU7fHQoKo/8/F/SwS5kVFJRVrLyUuJaPyWnX13HtpeT9'
    b'RzNL3aiioUMH7xJ1bRC9CtMAse6j8pmdkQ5Li4UvS6V121fdGK+O0bxpTqaIMJBRQ8IeZUY+ODxUDpSorlmGTAHAboKpJ4rEWriA'
    b'Ln8US2DOw5ZuiU4gJC5PQE1WbrGaem/JeRf5ci9yv7fuPxWY43/e+D472+ad23Xvu+Z42rxk4n9aDo7uC4si9ztwnplFpAi4ECyw'
    b'lWY7fmea8Zuxed2CP7wPmgmVUhAs23Wbyf/Wbt9iV2o31o8p+pISV+lpVLPrLiBy9xsWc710K4bC7+DZ+0GEk5PzH4zp81nuC02a'
    b'OpgxJ+hC/zVIuUkajiYXNxsnkLad6knL4zhRlvzRaDhP9KVf9MUIzfgl6kHV7zH40TtdrlDEOLOdqsZd/yb/IOmgzvnUmGwJBKCM'
    b'R+m579jyhaAGRYDBYAGxeJZPHYbjIN46jSbt93jQ5HczBUJuQgIEVSUMWD6cQ0aXpw3G6vRR39WF3LP8pPuUgwqkfE+lCPwGg6nL'
    b'oriY847zbsHXMiIiog0xNuahNtObgjS7wjhZ6VQpiv6I07Sk9yxHCxUkhK5PEoV5UaI0AsXtqgc+csPhCUHnOL2d0Xcl7iJT07Cn'
    b'EVfz/cK9D3yZtVsKcpc90c7fa0BlqeZjzHZST4GpptIyMsA6MTTP+LSEfJh+OEIEm+70tK5xu+gVDYFHKfajqArYEts0ceFjqTEp'
    b'VcZXwfut4Pf3Sc+bXJNnRYHPBfc5i2rdwcPzqGzrZ8/yegmT+jFU76laU7o3/tE1wRSSiAuvRQd0xdVYwT3VNF7oOdDoiNC/Xzcc'
    b'6LjzaLVGdl/Q1L1eemniX+rjFBuBiRznYoUElkLUCGZgDMk5kpZT38EkN1yORVE2icplKgNmC7DqVEcr/M8pIha5s9QLHwNZtCLD'
    b'GxLliPwhz5zYfQf8EAECe1JpJHAh0z0w5xIZLqlyaiSNZbp1YYRCM9z2Uyj5HRNaIqHUe39CWkQE0hpMWHjn2iAts3HQZSvxMwCM'
    b'hAGXcYAnjJqB0XcWhgQhmDINoii+dzf2WDUY1SzoMP4qM/QAY5OHqBUOnHFpOuZRtlfqlrfOWXI7LDJ8wyL2m/S/zcmZwYJEQ99p'
    b'YGM8GSOhBRlmSvjkLAquMvhlCRgZywwdSMZ6RxO/oJDZnywj2nB7OKJQxEyWJe6mhtT2zdYhjrtsD7vVykmWpjENfnLLvrcOnWG3'
    b'Zpa4FivjXDc4EuDklMFAPZiYl6tHzyrFSl2wVm8TL908t9dyTp2yg+7qZ1NcFinx1rYzD4qPRLAxR+WgXXP8apVYOTKSJlhGtVMo'
    b'dh7/y7UwVjlfLXrBJ3f6vN6ps/28Q8rH/ruN6Zw5Q/79/YFkvNDFfnsUAF+enxsZdZNPs6HSbfrbJRi8Ek5MrQmsjblAbdX+xZwU'
    b'MSCNJQJv6aJ1rUV/tjgukQVUD3RQyfPXow19bo1NWddUKn7qItiS7Em/Xal6v2+zkxm6yBsaIkYkTfs8i+SJlmpJXOjP9u81nvFr'
    b'cZyiUZVI50XfaQ6yWOyZ7zh6IVehRiLKLkWPZ9fc1tNiy066tOrjfFb4ff5z7344426dLq04lcIWvOH0ZBu+ExEOCs/nTpKWGFcX'
    b'FfQLnKBMwvdZqPRaigxt46XfpZRVLwLOXt+s9eqmKyV8pH7R5LhXx0SGJEwLJkbkBYkeatLAI399UeSNnryMYxkYAyqXKF5iB65L'
    b'c3I+RRGG5Q/YzCTPc+VztNaLl7UoTU18hzde0h/WyiVMcaSwhKSoaofBDTDbQQM8uX8egW1f/vH1/Dln/YyfMcwOH3FkhOK+xFNd'
    b'+ZQCApSMh9HSuK18jqh3b9kcDv/8I1GdjLBl3kdvMSDaZERYzTfL36CpIk4fKS0eqBBY8GrRbRvIlNc0qPCM0JN8rv7a8y/nsiFO'
    b'OLZam9y2smk805IrH3mjoW75r0UjFWWdy++RziXP9iBWg7SjvrrRi/BIC0h3jSUkonirSnNl5th/PK1Urd8qGwbsx4uMwCE5S+jc'
    b'S0ttw3rEJdD9gXvFOZTSIcebPxIatOAQORbTuxvPGdtxq5zHUCwJUGP3/Y3sKd4hsMfxhKT9n/hRjjK0OUnfl6N/j22INftzzVAT'
    b'UrcNm5Ern06kLt8UiAelvZFijGlpCrGcxYarqaRgr7D6vqmGJK2WMrAm3SWnkd/yNcERs0minMkvBYe9CLSsxWZ08hvUy8XI9JiW'
    b'EiSUqm6PuVEb6952nd3koyAttEyeC62g6DxqvSaw33mLGLxNvtw1Zi/4m6i3hIwSWoKoQMAm3Rs3i06N3d4hMbGUVW6EhWa5W9E8'
    b'4IgfXIk4EX3hUUF5UqTGU7B+bAY/wHw/D/pZxPIODvjrX2j235xWOQo133m3EpvymOPP1+X5SEgLkTJNOrgxLR5/ffP3s6ztpnmm'
    b'B1IulYpdssGTQs8Q2gSuf4zzSHa0VWUvDMgIPGmqr8/fiUcM+12bQtu0gn3gvlUXfWnN/xFHRpm2Zb8s/p2jIYgrq1XHgmm0rtPv'
    b'nvK+8vkp7rhg89jvrS+EDxSiZqLj4awWaGfGvqfwzJalMK7vhx83ePKnLt+RClc3ZvLaqTu+SSibKF7ZczmdcwjNoahVmqJQvGjI'
    b'XiZSfJOZy2pD7VWxjVwSkYyIOIJ9GstF8QzVRRrNkSLxbKidnnV/0YX4lvEs9RqJE8io/giVR74w1kwphBWzzRqOhGQheFEVtEl5'
    b'1DsJaaLd/vF1+8aJq7imTWoqInhM+0y5Z6yblb+/66CK6Cca4R+w6wSFKAe9h8Z+jttivviSuLs+s8XTTUNtvMHadkDR+40TBK9s'
    b'N7LBK+9dUP6+zUKgwbQMowSeSGWwAxDeCdEMFYeLGGVP4mdhks2zyCfOmDVfGBzVrglmQsYqPs1AFQzpFj0WwUhZlZp1AJgINhzf'
    b'wUlSvLmpE0KwNdt7d3EH5g2muuqOTxyFahwbHDhIa6VuCtDxPXh0SkRqDZHqcDvTiqe/6MQAL7bTb/zz1L4yTXFbYvMP2NpdwJzK'
    b'ij2Q3x8/fD9aYMbsGCssoNfKgSjN8fTRCcO19EyZvJ6tlczyFZW7TbW/fYHT0TQUB2FsyPzgiJlGLB7+BLemzSXG0a0raW1wjmVb'
    b'jaZlttAoPsCfbD+Ss1HheepSZoQNyD0Ibnzvdy/I7N5vtG42fL88Gaj708bMnqt6Czf8+++XH243+ODTOXg/PADju27P08KAGcFt'
    b'Lkij0nfrlLST1OFMAHzoOFgV5n+WY2On5ZVHRJ8sG2IpJbMGMRldHUi5uh8h1CxTDwoHIv9syy+pf6crrlXafTLJf0p7bJUxttnO'
    b'2cjRRuiNDJZs5ythQQ65okuTe0/fkNu96aOH5r95lR+VuGQRhinRJIOrLH6TIgloh+5CBdX9xHWkqeOj1SAG48top5nKIndsodFX'
    b'mQ80d7+eupQSZdA8vVvbHqJcVaAtbdES2yEo7GHN276e7DHOaLYvDWexWq5vY/rnv5hPgLizQrO/aw0//dhuqxiavZagTGZuitCK'
    b'R+oFZMD3QdvMnBNhCCmsXd7WBgtfsTNv/61R+5JSthtxS7V0+9zG0QVuv23t0YWGTsKEBonfSWMJcwx16xWg77rfcMnSsi7Ig9Fs'
    b'fACf/6gpygk0gXKcJJkaf9F2TuWl36wRQaFq5lDZY9n/ijlv9kto57IhOioGkYRQXVnyJXBLuqF/2u5svIvUMrmdAR0i4/w8dRk2'
    b'yzaziS3X8VtuUpGwL3tFTNr8RqqiGmOm9sh+9aWNNSneTbQ/eo79E9rfZ5nX4M0VgwIKaOibzXNNkx17EaSfh3yN3IR2l3ZWPvhh'
    b'mfu3XIXdudoiXm8WCh7A6gISLWD+mvSRsuexKDj2F7facN4VUrViEKZ06e7zhBunLNmT3P2RZXIUrj2+mZmnmicLPse1q5B+oyfr'
    b'es2cEhJ4LnFmVdy6fmf3Z2i9a/yRm2v6HYwsOgXm+HMyZjgxOLhWtfnDV+T7bahSSHz4zQ69dSXNemAkfL39QSHsZikHrKMqomuS'
    b'FE9dvZ12WOZ5Uh3smpLSWSrqyfBuEVVrpy5xIXvtHOOXXYWHXXSQB5LnUL9g49pvpfkCelfxwsV2ljX+k7tWVh4hIhioicRD3xNE'
    b'/tUAEWZoCM8rndPYF22nfeytDrNmMZ8zAP3hy5ISw7f5q4twR3ist10nEeaeEaGzakWFZDCfdDeX/SV9kSE6bXwf3GOgEDcOS2zt'
    b'wd4tpNuu/zOOrgQO0Svdt1hEoIr2whKh/Cv7W83EPtLWVvDAj98aL/Px4csKCa3Qp/LhvnBpcypXDysk3Jyf2XDfiEZ7QLx5llJY'
    b'cxzoXwDtgZ7YRJIRIvhDNU2j9YQUR5a3Tp3MkntEOFGSeLExhSQUOSkQ+zKhsgm+LBVL29AFt/ussvN67EbdMqdWq+NWpVQ/3VtK'
    b'QN8cB0cWET1QTaBnTNpR9gPNCPSwQ8UCFwiqW6T/bUfoj5AQ88tfATJLZjRU4DG0bMJ7LrDl8sylMNOU8SH5BoaEnvskDAnEfUZx'
    b'ZYphK5Uq6Pqz58DPu+KyKuqkXE8ySGQ5zVRi3HElSiaYSoIiR052wFLOxOfP5m+wGB1PK55WDlB5F6x26wyVjxAzW2dd2zA0nxnU'
    b'aMXPgxFXnjhbqNWNaYz4L4RjOZIkNKT+Cl/YHhsJX2odcTOOXSejQEg53Fu7uUAVupc4JezyVuQMR7hgy07sPNrsJU2CxZ6gUzRs'
    b'pe7E+Bzy7H2Qnq5xRnxp6LuYAsd/ag7sgbnP8/N2E31ZOud7UQLEGSp9pZ7WodIqUCNgYPsaufd3Xp0XeE66eD9SBiVCSUEic4Mo'
    b'bynuV5Hzih0yag6RZX1FsmHhoGViqCfUSSaGiv3SSaH9Cc2yoBVzBv1MeTgHbDHaA28jjwbrhjlPb4EPRTLItIXq8NnysU8w0UNX'
    b'm/kJFxCl0A+LNER/dIOywZaBZenbxNaECsSjQvPFvz+wreQs3woef/lQ7gctQwbMblp1oONRd8oa29+qWsw5XRS4ooDxTqdS8uCY'
    b'efz0yMNKVhs0KFVBMi8245RVw6fkVQerm3V28zb162D9byczLvP/LLs/47oRB2DYVnlQIIFy+jNm5BRhQsnxx54dK1Ad39CYvyx9'
    b'orjf9febKHWQrv1gFXs7kCz0pWB6AEBYsytwy4FauKV0S83iM2QBnfrm4umZfSkxMOcT72eMX3I+tEzIda85dO+eJEU2I6NJDNNT'
    b'CGmBnruv18HtF1OfteEw+Tei3QjPQ+oX48o+y1G+VFYBWw2j9XjB7NrF3XDrMM8FzlSQhY/d+OUZEcaojWEjXawyrgBIyynRYn1Y'
    b'7AsR0EExKQhopS19tlnWFAQAKgTDFp/aBBGqF3zRgqlaPSNmLPBK4xgdtJFQT6Anw/mY3hgZNz+t6hfDa1iI7DgN3buuUMdJCzJM'
    b'ubfncpN25guQLzzTdJo5eUgJr9c23sMl76/0+7AoxPlSHBGvlDssT0dJ8ihz4R3CXnMg3MV7w4pbUvIOgMnLhBAWH3Gb4JkWP5ep'
    b'50fCWbZCezV3YqIYW+LBRENA58V3ZXL4APv7S5oNP6lsW6bE52hICsh8i7jrZ6n0FkQ4Wk9YPnCp1bvyNhpAbaztDqQc1fVJujKc'
    b'dzNGkTD1lUgwzIsgqIqzjg2jUt2qWRUqHCU4nScbso5Ib7SaR+/xGKrfS1U51zJE8lpoLmpb2hdFN9jHiO4r+a2epGMhMcfMVGzD'
    b'5PJg3upG6Qo8Eis85oiT3X2UaypNXtREFCruYIAZ87okxaUxI0H+GnIfAnXx/JsNknSWDsUPQdrrxIrX9OgN2wNVHiEdbRO/YaAd'
    b'Ey82NoVdDbL3WduJLmenxcqtMhAP/u7qOsqPjbiY5fC0sWOwnrBLQDIjQg5g71qOObSm/6f5ND3sxW1D/LP0n5dgugc4vWhQ+DB4'
    b'mbSV/jV+o+OLbDcDO+10zBHxFlGK2QFBO30JE5FOXmI9yhUOnDTn76dXymVCA7OeXtNQFUq4qMpDpD3rEsrA8H4VZ9S9UHv9dZkg'
    b'OJhV+kkXc/+Cz4Hd3tmBZmUqWcdxrVzMQG6/7pwSTS4BSuSomx8blCqzUNnWZdPNxOD4gmk9j4EFgbDqI0J8FyysMvVsVD4LssMV'
    b'Zv1+erwgtmXtiwcrPSyl779Cfl8IKgFXJp5M/0xXddZqLp6nb/oqXn37CoySt3czsENNcl8pEqYcccj2VAtswjH6N7bUlhIphW5H'
    b'Q8quNmmQBeVnZ8pFRBFf/Epyk5i7IMxZO8VNEPRkv57OANYa5eOmL3EL39zPtlCwkNxeH2piRRhVnWFix77uqeAt6uwNKABwBt0T'
    b'wqWmfpURO7Tut0fCmVlpCNnOyepibQ3eGzzT/HKUdoYKy4vhMdgsNf7XqnYsaEaGnzQHVduAApvgw8ij+/pOnwfKPFHNt5+L6Isg'
    b'JSsY86PdZC2fiAJUu3JLb8j1S0Pd9cbo9k/zXlo9uJKQ42W6Q7ce1btjryl/q86lrOf02RTthmqsJtI+rIn7pv1TUXGLQKqqGmxn'
    b'mfROYo2Qyj57uEZ4quOH4UGNonGnIkX7N3H/EEQ5VKXk3UBmCscf+lAtg4OaN5oRdd6zn133j+Qmzqygu8Cyt4qpQxJXhOCN3CeL'
    b's2rFIh/a/EAF+Odv6Jj38VFLQcA6xaSqes8oruKlp9Hq6XN7QGOCWWsiT3QFAAcbTBd7+tN1u3D88JuBMQWJJAvNv24pCGAXCKJ4'
    b'7523pDsQdb+RXld8Pa/os0FD6LK0kbZ4Ba+pBFDgbG3jYeKg9BfFJe/4MVGgTbIgbYm0rXN1DApgotUYtk9cuH5txut0mgt0sxrR'
    b'XHNaH5BgYwxLTYkML/aQ7cfaVd6zbMcMp9axF9FTdZ40hjAqLZDcLxYpszhW5wR5509G0uBYOu1PuMEC0Zr4AiuRvtOgQLbP8ch/'
    b'CtzLHD5roxAxhIZjYiDoCERJ/SlJJOyarUpuHgt03j/c1FvWtb+zMZFgQ5WcnGlwnU6ElyND/zEqOTXpI3pnUiTrrV90RWxN5FOj'
    b'T4EBCW9UrVr1eOW/rovLo+mvHP5urzoD/0o+emZEVJ3vbWwiiPOx46zJA3liTVONQbaw0ZTeSBS7a/YhoYTcwIk2XbzJnuXtoXhL'
    b'8TyEsurfLVhXcRmZXn7+piHt21EZPIMpmqyC5WSeRqEdO0NKvmP9ekvhRX0R21Bzt+i84lBismjRFeewKPNcA9HctKAtkGbH76mD'
    b'rt/KR6m9y4NHCWbPcJ83GiDmnidpsehQXQYyKd4yFv4ypmbyQhv3+IYS27ahddoZaTJZMou47SP/o6uQL/NKSgxb0VOEOMeHhWOT'
    b'VmGSXU1Syi6Pe+jHeDTXxAIvdZP2Ak4xD6zsjeiUDBj6pprapixObYU9fZWwI8pzy8TFD0vngaMVvcz9YQK3ouYymIl1ELYtslD7'
    b'GteRvmzT9ZINFZkMS0x/Ds4PaxlVQvpa8V+/562+brce916Omepj4YEoM5ymno/WWAGVHvNyf1Sd9998FQqtfRrqxCO9mgbYwcbx'
    b'NLIDQ46qfjtCpepzWTsxgUgRtJ8Qs0E0Yms7TXSD6jeC2+8F6PdMtGUfkgnDaj9tjJ6DgwkXaiLltOkAcdW0T2Z5HSURhqNQQTcb'
    b'4k6cpLiSHUQXCLi5zYwnwmB2prVnlTUUjCQZESOZsxonFzISBtscuhgRfnqlENiKIa5t6Kgqb6B3CB/6E1xMcLYmIkHid6iWlIvB'
    b'1nZQ6qfzfPMSbsqCNhpjBvrt1qXqHXl1th1uiGQGdgqZ1XOe+MI73jYFJs+QxMZQOPedywLPALt94bA5w2dIGoflzNNwm9dJy3C0'
    b'thTn93Oym+nM0xYTkbRksTVjXCvjF8oFzuQMIoJ2B1c8iTV96xxxMXyfjO2hVwfEMeOgGQc95JgWzkxIo5N6OpnOO02sIAcF7/Wf'
    b'tiiOEmr60ZAzrz6F9oHDvgs9WJW+UnIO4QSons9GKjM5aQf4tzQqKLZhcb+le1GiVkt5zqTXG5Fm6n4fzz4hHrgy4w8n8TaSfE93'
    b'pjNB7iusTFDrCBjzLFH5Sfdy7WADWzuwHJCSGpIwrTiwlE//DtUlR2rRx/+XYHRUCIiptprFpzN52Jp9TDfR2xeaHK7LKrXcdvTr'
    b'MIPrE/LTL8i2jb9mcfG6A4mSIxesBsuEzlpvmk/W3Y+RU8bHVtKFeiqpnFm9IXLw5K39/oRvRv41v1tkSeWusrcd11GO3gEs1s+E'
    b'KBUNAuSVRs2fUWiZrHZhPukJooQIdKSlFpYGplwlKhtQ1H3f5H875dzL5P8ZgAm0Lem/P+xw8TAwZKDQjN9nVSMOwzgWzWCrWWui'
    b'CSBPuxrqta9cNe5XSp9FQgT0w7fMXHs4uHQ/2izFgdqT3ovG6ETKrbTIHA+KZxyjxIeVVjifXLWXKQfVYEvpaHnYfsYPXTnuoAzo'
    b'cRsrvpteCRvJSAh2Cf1b07I2EbJkqc8bBeh8hZLk7Waz5x9N8u/3KJvV61axqhqeYckyEnu0TNvmhQ+UC8qtgVsI1STo/6E1VR1t'
    b'slyMKPW0Q/SnH7g6GHNzGJrX/mAWwWXJ79ZTEzpBBeQIajPClPgKBi0INIghMgb/EOpmAzI2D8GOEIq27kbf7Xqp/8k7hYizoCkW'
    b'vTv1Tp9vMhCyjnHREN4eG0uwU/8+ExuwJ+f8Ek5KvNiq4JkahSfPH1Gy7YhD/YaHpdg8h9BjR07Id5mvtxXTy215lccb8gnrdIRs'
    b'tE1Foq8vdKFLOj4XLqLMhaZw1OKiKGeAL4q+5utqAdrPkkvcH3VeYywwsrcppZxkQn/zuQJYgtmBxGzX9bfPP8KLLcYDTHw5Akw8'
    b'Dby00vfVSMTkSMXE9OQA+5YyDAEtHWl0zM2N36amVI4Clcs7zv4xnBnTeMej37BXfUTe9BJQH/72XHMv2zc2ij9sXOBcm6e6Lwcj'
    b'Hji/kMFJBNrAJgAGtUSBcT7VQ//Oz0Rb3n9f5jFcZ+KktZ0l0TRjJmOvCwLl+Q/4PMSs0846tycRwm22xtq0dRtP4wixhc87OH9M'
    b'9xcBLuWlVyGazeKewCjaW8PZYa0SJElV9q44H3vOKpAZt/2qIpuAPUZqZoSkjIzYKdWLlx2FB5MDlxO11LoScDLfnIH1NLS3PRZU'
    b'Xu4VWcouCQ5tsVYjq+fUHgYZldAoTg37dyGg/YFN9ynT9Gs1KJQoVxHZDKJtNTXSd289apomTQJOQDQEJ8RlYXrqckSjaKbsQlYR'
    b'MlyrOouqD+9nmmawwMeT8Xh/0KG9k3UUXzBVj0u3W+x2moke9+GCfAm9NGrHk2xO1d21bPn7fJZsuKOGx29SWZH6KMu555ti/vyj'
    b'tPAuBppHRkoOsUAap4YUAZXVUmI0q98Fk/Q8kQsrTgF0DmXC7Ue26rpO9nY5Fp+chcLHD/79bPlLT1p82XOq2dwPDhLqYgkSlOCU'
    b'YLzTn74s5Caff0eYEO/Rn+b50Qd5hfeu8Q3uJXveMq1znaKdQdRsCZ6K59dRE+z1FGiy8BYbNGFshK5xgahtUvp0AonbzXVKBmvm'
    b'8LEfapa66YyInvQGk8pNqGFCu7h0vvdR2kdTrN0wVi/UWfy9SAcKnKuyvkyJZmY8BczKSbD96iShb91ghyXgwrWZzylwxUTB5MFI'
    b'r51V+sOUSx54YINcjCcofkyomSngZZRYEjWIlyLG1qwcWFHTJPyGp2iA5G0osRwlriHrF5bIIwcMaT2Nw4z7nh+nvMGBdfM2f5r7'
    b'bjR1fQ3vDV540D8tWk7iQ46qg0YTwesWO/3pSf6gNq6XvI7S/vny86h44mf1KNV4Xo9G86YZDvhdKXhHwUWtqfjwP86V73K2i6rz'
    b'FsszgXVFnaAEVovAIZ6zGP+kOkL7zH5aVNA9wboI+R05MlQzTglLeoWSAazkkqeAYB06/ISuJ9l1lUHEp4vyOLXNZW2lYW7BVve/'
    b'r14syGMyuItyHvMotOjp+qCQRoESKmT3ibEjPeAGLa0FrzVpBOwIjMUZhDcQOXbuawavVnlpLQjejrpJ0bHZXz5TZIG8nS0FR2pc'
    b'eYug8VshGYY6X9sGOM1CyCMw0Y+xysiQGSXVVpRlIIrfaFiSJll7Sd+RkcYxwUkGH+COKcDYnGpFOJBq06a6gNCEZLwbAS9lLSux'
    b'p5j5Tvs10IPPtuGTmNxnZ1yL4BiFzDoYYRZBmkEVbXkNw+W81Vtc6XY8Bhd5482gwKJE+IEDsVObW/YIybAjW3S17+9igDWmzvBC'
    b'HanDRQ4bHamxAOciALl1MUlx6pmjIEeyJULY3uq8tomZp/y+XqB+TKAFaQL8QCeM0A35V7KvIZPjh2T5nVWMTCQs6RykrOQz/dsa'
    b'xBVx6Y/TlAg4yfE8ePO6fhdSpZ5dyyITK/T4+mJgzBPCZR6tkAfYTATJIyLfZOCcaYZ5R4HXW56qJ5yITLSpFKks/XL10iQFBGFi'
    b'fOGOxC6cu+YKlgYdGemaKoweGZWCPij+OwvlEMzNy8BXM12WHZ1fJ6111iA2Pf2X/KvpIMOnUAYySGJBAVnZ7AwTBXmOEhJcMAjk'
    b'w6PVUzg6HSulhsrhmOF8yF+9gsxk+KBGCTeNKyd7RE3n2Y2Es+8I4XzNsaMOt7OC5ngSoyx7HeQuXjtBE4xc5e634X2MJd8khtE8'
    b'4zpxUOhQxEXt97AqM1kwewQKThZJj3cFxzuHaSfV62zw8VlaJtrk8SKznuIwdcQRWP4TXSR9U+4LvcSfibBMKaJlQEIFQn8rOMH5'
    b'AARx/o7QYvgOLFAgL3Ve/T4+DYEiFE9SPMULzuU5bY69kFIh+8zB0P7LcY8q5VMGrHUeqnt3JAW4hgTZRV50XCXXATlbNg/gldX5'
    b'fGNBcVseMqsTk9ZsVrFvT88nwZQqOuKGWkyJKT95tI5CNuxPVPXRAQ9iXz/f2eezVmAG6J4S7Fc0Oqdax6b6pJoHTyemNyOQy023'
    b'ZSfVT5f/nawOcAzsAnxuj2rzH9apHv0VVSODl226edPnaizdh6/up0UQp4yuyfMUfwm8MB10UDOmwOS+ExazkM2uIcGLiTS0pFCj'
    b'QQVdhq6SZh7kEU0jILMBFBuoHiRPE6vJvt+hsh2IesFyRxDdwRSrm367CG8xQPnBWVWfxeyZxXqcg3cAzL2M1ZolD7liXxpTHlYM'
    b'H5/v1LM4zzdgBT7eSvRQ9ZnJP9F1FJw53tXQ9oDU/g5moCbv89+tpVhDc5ioZTKHtYu9Ka+ZZINjd0heIi34Pq92Z98jFXD3O5fe'
    b'fHsYUKhnSK7VO9q2zDbJXdjGs7buQeSlPWSChFxh96EGI+Cn4YZJvFNpsZswSMAdEjcS/eWaa9kwMT6sSrady5qm1Cpp+LlYRv1x'
    b'vL777vsutopTMh5TMalAhX5kAU6Bjj7yRAHZy8nvV0FECsOLMlXIwLXeg6R8Ta+UXxcex48ar9rZNUewR4J8pu3IL8P+YaMs2sJw'
    b'K7+DwwT64qm70IZMEkx5wyxzJ5s3KkShq2EZT3ssYz+6HtPBv4qyG+LlTwzUzrQSBFpUbO4TAk+m26hpu99KY30lSD7vRfKlVVc2'
    b'0YWfQVhTUWUlyWyXOjQIlBDSp8mlwuH+DkynDzl3Ig05OxGGSd+lTbrgYiHZbCe77wI/lsdxqDVc8MIJnv6FhfCiusqZ02edo789'
    b'cj5Qy8LtEFdR2eulDj8aP/EZX1kj/uCg6isSXa9a1XJTAn9Y72zpc5gJDPGfvVlYKlaCqfsuxoYQQtWy051Wj5xfJ7yxedsjdb6x'
    b'ZWnWc77gq2cp83mWSzzfJYt498WcvAbB6bPA1xXDw/IYrNr8l+nmMjaNmLqjT2PnUe4iUYIwH8IaQAUE4+XZqK3yZJtwGA6DYSWh'
    b'i3kw6c3+GRd0e+0qqPlmNVq4Oy4956iiY7YDHKc5cL+JIyWX4e/TLvTzntI7zbUWpxKYJF0TfVCO7eBxIe5n74+7zr7S2boMazgq'
    b'QuyZN+nq12C/CHpsDHpI4Rbamq3Tkyazx7WSIDX6zzu1SsHSI8N+2Mfixe7goVaqj6oDHyLz3Tn1clQN6oPOlWpWRLz1m3S0KsNz'
    b'j5jv7poS9I41+0M/A64buglVVJprQhOSrDUz40+FvQb+XP9HB0Xn41ry8DqUZUvpyfviht9YPZr4oRbxY5rRgBwVgmi567DE34Mw'
    b'h8f0knGm6dCiU/yeAyt4H4jtlyo1VXJaPgB5Me+JcMcHDIJzmy/zEdlmPXlLzDtAdGj9HDoVVwuLpK2ASj7HLVNNTAm7Vkd+6fK3'
    b'8P/3e5wh0OSb9Qn8m+fjUqIAVYgHnoji2XLLs1agHAeFQn9MYxmbiDFJmWaYefF+RFSBVyxOQ0gaGu2buFgrHz313cl2JIHz0m3c'
    b'U3s/xFhebOciVZi+5UFrCPAhLH/FyEyVBEt4pMOfMG5hjGs7ZYq+gaNH1SJd9NgH+GXmW/atZDw/lFU/JH5+ZdJvHfvys+S9YrG5'
    b'TKAIlk58XKo27ozUgCHhx0cS1QkGGrFeVzPgzrZuWWBTzX6PuPGgsyG9/tMkkvywRCJPKiIFnOjS43RxdemHuFIFRIO05BmShpCR'
    b'MtRZ8osuhg5Gj9gtDfiW8oL+YsigvbbInRv+ELy+mNV8JG4/vImXbbDN9gqatsRypV6bPZX6O6mDjOF/tqUf6IGMaa3Zie2m6Goh'
    b'JxdfaE89ak2JXafdMZEESG4+hrFQco4ibRKZSVak3w04dHg3RzLFjLTjYxA864dVf/P2dYhacIRLE654N5a0tR7PCQmxzyzX7hYA'
    b'tTeGHKDvEO0oAuy/A7zgrM4cURXChspYjjl+kO3obZHxCnczgejKa6pmP4tau0oytQj6JlDZPVRzU5/cVMeOE4z/CtkW6MfFUMMH'
    b'dPU6flFpeIEiD/t4+1f8gb5c2fg/jdKpsLE3oRQ6+4uX7xvtxvpTitLaw3NMqTs7EDM8qr1WccWGE9UZ6EZWShG9ugsD9nNApNTH'
    b'WtCna2Tc5vhhA4L1bklB9+M/ma6zHjnS0Z9QH4rCIDmHCk+rLpp7iynkNQBAzU+eC5w2axNjwl8hcmGhT6Jp7bvbH2HzneKcrXW3'
    b'5xNVYpn2SlD0U0NIGYIgIzleLxv8uyu3aX1Be6leNfbnegsDKd+yHmscJr24VzGolaD5dG0yuAFp50V9LgOzNBhqjmA0ZlrcOKWN'
    b'x2cjzSVDHfb66yamLTY8T1voGbyqJUDuwD+tC+XoHyHLpU7CyKAmV6WP9e4XinHVehte82uXMbHh4P6C0b09WeAihtX8r8EytuPA'
    b'kIfHPkHR9+1fgij+07aauazTarvvOYtMzmMwFnH5Kjfo12YsTZyXmU3ak4s4WhjhtkcvyNJLmWQS8MsRn3hP69Trzzd8ubnNK26I'
    b'bx/Eqarq+2Pj+aAJS0JCHsvv91HxJ5FO79/m588D2Jsvel7QZCZhLFSoRMxrwXpMGO+0GsTMEs+xPhMY3vI/ZbdveM3zYKRZBMkO'
    b'bxG/lSUg9L4c+81gIIP3/H6fxOpDe6IgETYqzY33XIjSoAW0IQSwez7fb5rWXcj4lkE3V3QQFMSxUPrBvlBv6rN+3cmLQ/QwWql1'
    b'hfolaRTaUw11g2+oA88bw4BkPI++uatJ1AgyR0Y6Cn/kUHjSYIXGkd3U0C/TftWOvtIXG2c9CXJFeZMhEb9gaMtglfxxqKJY8ddE'
    b'2L/jyorbjBCGGp1109TVlsNp4Gw7F12te8sv+CjuPQlIHG2wYJrMkAsvNVUWqPvl8lalCTEee1m6M0OndtyJk1jQNfPqKeaLxAYM'
    b'DASqkau4vD1mwkIwdAXd5stohlTlU6UGPqAQ+tLTN/lOexxKZIEIUzUqBzP4K8HZmEYGB/8RPmAuo58smBXh1H5khGV4ysWQELxR'
    b'cWbCgAqaCXl4YpwZ/nd5ZH4wooeNAUvCwPUkmw1jkcFIsMmkan8HYyP4A3+m4q0iCX7ATixgAqHn5B051zKq7E44yTebNXO82US9'
    b'92ScW7ZMUSypKWqipt2Wfa23Spbs/gf8wDpsZriPIL7zymLrWqmAJNFWf4O8ONakhvej1hCLpRo0NBd+n/gtaU7G01fdDYIS43qS'
    b'UhFD4xacj6TBqUe5uRnvyt5DMTw2u78aJsHPUfw4A6sylQY7T0XJMEZdhVmCLyJkbH9MFKPCMPWN/Rk6nJ5q5qg9+z+nCn3wx+l0'
    b'FljiyQrnhDRLjwNpKa/eCNxB4vBS7JxDg2tBlcv6T41TfrmchUpM9+8qyqzzatbvN04jX1lr16I/HJbMDlSPbdLSlQifjvmk5ciA'
    b'83kRa3k2UudZa4g0jwIaGvYTynskPOp9a/sqJUJP1EoCYfuDQfVZMV4i339AhRuYu2iLg3hVW+4HCtIB0p5azSHTHfFeMtVizaof'
    b'jLTAe4rlmicLfn2b1zoJno7/N408DmRnhml079K5n4krOWdFBbUhEIf7CHmNzyUCPMYCK3iSyjsRdoEoQv80aWLaSd7KoKFDP0Fp'
    b'ahervROsv91Xlbry3HaVagiPf29qD+LbeQvq3o7r3aGapECrDowZRrb2Fk+Ck9p3KVByBGDgA+CSD9rRtBz+XI8OH9W1ZZ4+vOoG'
    b'P8e8r11pm76sXvERBJ4uiObi7vi+fdtz5FA6iD1bFi3byMfRCBz/TknbanL8fCDlXbPS+UovGnC/4b2VRvk08+vrmkNsy6hHkY9j'
    b'Nl9TjS0fi+QtK3Z9sjQS0uXV51wHdGsmQ54pr0YHJsxJfClg+8qk9k8P4wdruOigrf2/BpdbQa9bogRcr6fzom9LuVtvU2+nUtPz'
    b'oq984qZ6Vw69Bz8jKFzW7lLf395Xbx4Fz504urjumuznSqboaCsecbQifI4/z0S6BF1nls9tTqmJDReHS7WqqAnLYgHuIvn//l1U'
    b'A27QUYBqEm08Cmv5H8bkZ8APP8pYFHrEyae+G9FVjwY4sjHADXBLKsNtXHYEYzcdOAY/0QeNR8OAbwiCLwnY5wcSckvd2dYRB/jQ'
    b'XpGFvXfXtt68UAz8tT30BjK+P0MYL5d1DyIWiESdYwuPkcR87/T44aa8DdLaxPAoWORx7BOytTX39KfQj/ktBXCrQ/O/w2MoKvr+'
    b'Vn2odWfOrsanhRaf6jhwHKMPCzq+f+O2+6DPmkuPcPifofQXoWZUEBy3H7fb5YwX2WWYEsKQI/V6yZehp++1wa/HyXddam+s1Ech'
    b'q+e/in+CZS0IXFBBNRU/rpweFlu6B4Hd5wKMv6U9zrIih6FnNlholjja3BSvFgicP3/krXBCRlQQNCU5HdIch4DRNa6gNRUtiCIG'
    b'8YZDfUlfDpn4blnOa/i6YDFx0wOGvhwkaX90RDsI6Cfug3dO4361GW/C6c23lOwU3LM1iEy2bAZ2Tn1kKEqZUZgCTJAL0vBF+0GB'
    b'oBmQeI2VnX8JxzR/goaUhfJzZc6il4TLNJZJkhre7UBGHxEqLDgZHK3ixqHYDNRLeZpyQjyMakCYSf9goihxSQh7cA1OoF3vb4Xj'
    b'rp052exitrI4azpoN1bPGy5KeYmsdsVJ/vC2NfG97nCZvO+iw7MOjswqOsRr3CjQxafWTkUvzQJ/PvJREIDGGloda0e+oD833Luq'
    b'ngIb0/POrwpp4Tbr6Mn/+jX21+0RrWYK1ojGcA5a9LhXGZpJWq0403OranKvBDs3KPvrQprIfwY9cXASvJQ0KHc5H6MbrUMie7WF'
    b'O8FWy/YqR0ZM6FQzti5JgUjUNmOgVIb8I5FSDMjpi2lFPGDFD0+GQT5S3n5AekAJDS0lueYGlriKLJCV7UmLhnBMzi+Jb88u+5JP'
    b'L+RTyC9Ki7SZxFasIT6NxDP1jeazP+n/2xezDt0CuTFUBYUBvZp0jcKc+EJWgDHIEjsEOUp5dJbjzu5nyIPWu+lluQwlZRLkZ5E4'
    b'SAAFZM+Ip5l2Mj+BizpLj/VeX9PwqPIl29egs9cB3TL1/zuRaZq5FFSW7Jz3NzH7cTs49xjs3OKN47S7k1ZxvOyWq7oxvkcXbTyA'
    b'3I84kT18wLCQYe868y4NeRjNXE6Ru/lsnGFFMZVSdaVU40fZQIkfeQWJ2+USDWZb4voKsZgVv1YEQV/TljZkIkxaj++2I1m4LuTK'
    b'zF8p81FnkVJk8T2uw5ce2ly8Dvw+R/JN6slhyuYke5OFezYhjL7clO+1qrIc/v/whOu0w/yLo4TE30Yz4Ai5KWswFnh6gxuYYIKR'
    b'8H2jQAUhxIodMqf9UPdbIbnmJWdHBTl8+NfDDAAernNFI9wOfq/fHKUkCtJx4eYCQ/31QF8/vM7Kf/MPdHHt05Fuj4KwfzbuWhwN'
    b'ZVIKvBT86EdH2+nFNA9YsjyKWHf0ob0XIAw4DUlmZt2zTIJF5rBHuYSgofvXKivFw9UEgJi8RKxwwzdqu/lz6z74gI0Pfl0WfmQG'
    b'ypzoV4cTBrzO4l2NCMR+jNduXaEY1f43je6aTBP1qLIWKoT55OhSugWHGZW96gZvhDgNFuUNKoOdJoOE/5aIWwMmzAeD/YGyyW13'
    b'aCraHSJbRbbDFTZuwuqrxckM4vghrTNOPMSkQuYidDMCG1xDbQwLz8jmZqfPtWAsdoCAIor0WvMLTxe1TIhZkkMh4+j6xSHyP7Ov'
    b'xaj6HGUQ3ar16gbiKdarx9qvr2MvIMnQB2TgJuWbVSuGJQ0hALcqUqDwpnpnbzSf+o8iGfmXJgJAjgLjC6VHPkKHBF/ZuEbyIxfZ'
    b'/dO/Fai0Q9U4WQ/zsGEPdLMZzP9Q+LdWITVlAIXoZXUs+oCqt+LP35euyL+AfFsBjbPAcesbasozZmspsc4TTTLI5RTCqIXpxagK'
    b'ki3jwa7GU/IvPnao/ywCovrI+rA7VAI7qZ4D4t8Xsh1vg4sP7NWn1qwqxncrYNHh3gYO65vjf6iYVTHgO0YzEfJbfLIsRU8GqGis'
    b'37jLfZopFMGWPEcKk5DlPSjjMfDCB+wicljhA4RD4h4gURQBhi/u8EH9UyAVgp2Wr9j8nyx+V3XOanbqfa1P0U6OoYOunyxdlfDN'
    b'UcSLIfRv1nYTiqmfyhhQoV8K+y+IIyyUTBIvYcoutYIWThERLuvUNp+I5z+ReUf3abbhOkM8Cc6R9ixZh5WvLz0X5lavZ2PE64gS'
    b'sFa3Nb/mC2W22mu3L8iT5QdMtZ9ZZodZ3n3//y0Kg9PPhwbf57hSisIQiEXcEXfeewJYDVVtibzq/HGl2fPWshmkSp/uxh9rW9RF'
    b'8zFzGlISEvIe6DF6wSmOVKOQSRa6Xv3+z2xLCRyHKaDe5nJESL4bpTM1ONou+qVGboT3I8TMTfc4OuLQE3cuJxEfoM1kaou+Y8YH'
    b'3O8r0NT5qQc0IPlfBcqQLsecuV4M6D0jmkL0OqB7PHcV96y9EjsBNKA7EQUB3zxayjiPtTRYT6nHGj9p+svLnGk3DgQ8svOUbUow'
    b'WWJJ2p5cZnAW/Yb2/P8ftyvgV2/j+wpou6MzUMdV3dV2q5wJiBDb+3le6YAWsi0hdlCiIqcXsPJRAQnzyNFINylr9ri8EsALPmZt'
    b'Gh4EMjst8YiI0rCC8l+FSPiv4n5azxdGHVGCaLL6avaJCY1wRuHKtY9K9b/90HBVWrJDkpuDss4rpaeJCNekS7XjEJ7E95d68OAq'
    b'DM2Tg7YA4GdZeucZ0MjT/dc5JG2gZ2AHBAmZapMELPz87U85bttMmvSloEod8TFsmWpehOJCXBGDfv+pzkerVMBXNuI7vy9XUHuT'
    b'bn90yaMrw7Aw+uy8t1HsgVbgawrG+NCikxl+JKQ8E3JbGSBcfet3c7iIaTEGvf688E1mYM/w4CoMq5TvlFqqLHq2LU3ypbS6wUz0'
    b'nNSwHbf2b2U5s7IKxNylS1YyzIqza0+EwYn/lVb198sOTYEMB2wvcI0lbZ3BgFEmuGiXPR8uuUM3Qp4SnUPgWeUAptW45PXNdeTA'
    b'FxI9us4mHrJP6/9GhlU/e4KvEZdsIydUyZXM0qD9X81B+7AdAGV3X7lD6dNfb08nF1fc6Ztk+rureayj8fPREI6/fJn7SmxE1XDG'
    b'aIJS4FA1T0pFOpilHEl3sfDpc+t1wozIGAzw/+oMhOJGuiTkRdHx/ez1TfEgwEcihu9PMCp8b6mBZPqy7jVppJCn/h86g8e00U6d'
    b'Kunczcd99Jnrddfsvjy8/+s/qEuAZHTzRVpQcKHhAdye7x+y63pn3+TSE1pP6b12F7ti8INvqflvCMp1GVLyLhqZhztiYGJNKNOR'
    b'1P/4vsFOlnTIDiGZuLGDJ8S7j1nSi+otkAtIPFMJqNiqXUMsqKTn9i1b8tR0GaaSF0v3oiRl0U47OtGT2ydKYQeH+GXclqEigaRN'
    b'/W/fM59mY3JVX+eCuQCvhbXdq7/L3KU/5kDyR5HND63DxpcD1AVFp6O+UHw+fi+1u6czJCf2R4NIk9w+N80J1gzdKTjxrsvD7IzM'
    b'z3sTPHn4M+wSm0LR0HW8emkJemj6KJaU8W7A9AG8nOtHAT3BkXGwUz9COs6ffwbfRdaybj0O+pu8qoZjhyEMvfT9WAQLGv6nr7Ag'
    b'/zxemGdQ5nqOf745fWh58N8Pn7hX9mfAUUcRJL/rfKX2e7uwkbHT8w/xFnRWKb6W6o5jVJnDyD1Csx6g2k3hQcrKFnD+RmOuEdfa'
    b'kf6uYLLdTKbIgjZbhaABGC7P9OrYFDUeM3twOmqE19wKdDcHt3mcxJSUOD9vPKe8Txb4p7wTcEezsaQbKv/nX9xC5UxeN1KF6VW7'
    b'NVbg805+x8HAoOWA52+delUhb7WA5RlMiZfY3Fnrh/VOk6866kSJanu/ObTXeUwlw/SvxZg4unwVcLmo7b/PAVULFilpMWj4jQbl'
    b'tpnve14GWShtEC2KonEAcDUL9Z0E478BuezQdYZwotn41zj3EGHuCwwJKBIzWcG8I4bhUDPEGofEf8lEbMMNR72w3p2EcUQ6vhKU'
    b'DwVlX6Ra82u6qNfF3QYkoMyXyhYSHldseebvn2vfvLABMR+dx2RWhIwHaLYH7OAU/A7+nmplYaWORrO+0mfaMTNrXMTpav77btvv'
    b'MqOGlO2O13rTth+eCye55VljU6/L3nOfUYsC84uBhO/yYgBDqNOzhL5Yk9nqStEHK+I/kv3HdAQIkuYbjxKE0MNBC3cFza007J+y'
    b'duCzi+dBpPftJziTgmsj0Qba444UKarQb+iMBcRv14vbLzcN6PrKUXZt9ulKGqM/sEC3+FhSQEyofjCm5u5LOTQSLCoWWjJHZ+qF'
    b'T3+pYN/QZONFS+QAeW4FAp5ZALYjJwvt01qsvx85AWtoPryMQoS4VNvnFRqMA+/h014b9I8uJv5P0vIISXullERGDo3zEgDe71DB'
    b'SPersvz0+V26GiY06o+++WujrsUak5xpumMrLHGGIaCCmVBDr8Fc3TrnltjTrKyp7kvlkzfjFLNRFKLHTJssPqARgUMDH0BGKbLi'
    b'iF7g6KQHVev7vZG5sd9/NNWG6bBIUCV6MgSlzulZqkESFPekhRjgnT+6vRHpvoDuvLhHVEA6yGDRy0HcH63zYWiL/x00YAfoB1RD'
    b'g2uia9sn2RlM4RIW6xXq7Jse581zz9lJZsmZWslu+5MBZBWGF4RZeXerPdD5Ynpn+zPYAUE3H3G+6r/hF9EnEzSgenPF7qlomDer'
    b'3+uLomz8sujWz7wvrLJ/ivHiamrQiULdO+ogpysIVxFTvOxGH0vQEJLG85+cewBzifUZcdxs/co13FyUZLfu5+LPHb67OWuOJegT'
    b'P4Ed03k3+NIIGHHb0SCVZCA7V17YA3NEKR7eoU37KpWadhLBliu5lUcJW+UHY/T/O5HhA7a2A1+qCLtdWaeDfz0Noz7iwMFn183q'
    b'FSgPk90Jk0HaarJbr4ryUYMUTgZXPM/BKWqQOkm1dO3Ewg3JtWEYAIzpFdSHyRMyftiX438GnxmYgTTufq7dqEItjiYCVawEfAqQ'
    b'pEh813nSrHe0LIXbrzi1t3shd2jjKuyWBtbWlR9kBT90QkrM92NzjFRYjf4thqT/DytUEKIrx29kpsE0Wtr1FBvovKYON0xAsE5c'
    b's4RJMiqb/YNB2F6e6i2idsgSfgXSvKcK/gXlaIx48ex89FV+udDYxBEfW8kuoUPZ/5UQfV2/ASHc7oJvHcJZ9JvxqK0b/D3M50T+'
    b'iHmFAgH1uQxFD9svFEV4/KB9TUdbLsy8lrJgQn5GmYTPRQ6peZPElTfhf78NHkQPaumr2zGSz4yy3c5WWNOgbc3RQpwrFa6FpEFr'
    b'4x5zGh22hQ6xwPDthWSkpqXI8508LXnFmPFo/R9QsJ1td44FuACEvlczxWSVhbmS4fUZrs6yzqEKGo9LPBsTIBELauBmKZPk3tmn'
    b'8a44Ftge66+hy296Nv3YzBWePZPdISEPq5XBxrJWFaGHFO/HeWwsvp6R584FlDJPh0OxJOHlnyJ9yIV1XY6J0ZrfCQYN+Ylnx7ik'
    b'6L/jSqIsspBF5Xta/bnngYODo8CKU7E3ro0GqHeD9FygNTF7yguoZ5uZa3BHFo/ZU3bEy3f1m+Ad0ZwA7RjKEh7T9v7++tG8LIC/'
    b'/xRNDbs9Z37oxrd85+Whv7nFU326+4RiUSSK8ypx04hMnbM/9QJKzr+LV+ydwOWCF3EvBY9BMfNELw7NOgtoB5Cl9Zql9Wog2HC3'
    b'rz4n7d/OyoXEdZd48Uwc1JfXxgEclJdWEEiYa1d/9wnc9dthyVfPvGfnTIpXtjKjELXjLy7mO80tYTQP/BwZOYAlF8njMQqZWrc3'
    b'wcM5n8WypPv1uwMSEwSEn+hHnVkxABIgt88ka2UBiZ/ef6g2R1I8IWEy3v6rbwDmvbscIpTHMKZaLEpguuZeFdrkW8//qlfRtqJK'
    b'5EhNgPrt2qPjoREA8NcGTePLdSyt+AEfYgGouhM9ubvd25q3YnxjR5MXFU2f1O2zIkfPcuG1lhQURywSQUE0dFs4g5vE3UNVq7QA'
    b'jMiQh5PGLwS4+noTmCDfXKxqBu88h2el18a46PL3b2pp2aPPEY3awNFkWzbCXze//BpJhNgMcyZaQdMXh6Nq6alaKRCEmDbXx4g4'
    b'zVL0VIporwM6oUWFVisrJWxCzrKu0uonjuVdptfMOPF+f7/gqadAK3LxSv5PJn76wzX9rlegaQkGVPMDJ8LZJRjtdiW+5HnyzzcZ'
    b'qtphozuf/AZXoT8X2BLaJAGJHZ+xBIiIdlEExJt9gef79cNt13RMt2jvcMWNM59DzScNCh/SqNr+MxTkZyNuZdwvPmt1TddtM1dk'
    b'xfrMAcSwa1fHw9FTKNqNOPvyOOsl1fr7ksDgR4TL3o0dWCeX1B/9eSDtLC7egjDdIm3AhfVXvLfCnB//VHHLa7BKnxAq4tJJWWFq'
    b'hxV2qfY2wuevlamteMudZPcxTCKuNlzeo3OEhjg5h7Ac9u2QI1pVJZ1LePlujrMYTAYPiHKm5xmpPOocSjcJPEKHPfMb2LyLN3y0'
    b'MHiOWiP6UMgMVRKZAjlgZGWN5JB/UiSWT/NqBS2pUbDQWErl8fYMZrPHNM0KoL1QFHHc/EpTf7R0N8Eie2LlxswlxvDAQiOvb6uN'
    b'hOPb9HySXv2dbV1Ic90gx7fBDrmsr9tB7UWV36UllXx4j/6KK3vFTmuJbRYuKoIpuHDJs7w+gKkky9n5oLWf4xUVgGTSKOOG8Okc'
    b'3wuaga3Tr4G78wHAFaqKidneu9dtZvGPR2QBPaLIcjEstb9iAuRg6Q/HRWKH1uEL3Un6GteKLdCwKUzCxvUJ5g6z3YngMP6CG59i'
    b'8MfX1y3b/d5vZf68F9aj1xHN0YraAop7tnReK/xfBJ1h2wHmda73fwsAMbLtNfKy4WqbP4OgkeCEOL8EUVvkgtMa6jlwY0MDZDOG'
    b'TFf4KC1P8lXY7xoZHBEKTqmbosYERPtFotQAczgONccGDI6Mz4qr/ck6nhjo7cuGRkYEcfWxdumqnhGj5pZ6Y6gNtIFTbAxhYwcQ'
    b'txGBr1R9ap+GjEilSVo/v3NxDuFsZW+a+RHbO75b2s1chPo/SYavrg3Qc2iJ86ep3k8eMdkbJ/1OpXCDDWIAwgoj1qt9wS83czG7'
    b'RJoTsmUhvUtpxs7uj6LmvZqpN2GrA4P1Q1ZZeaHB51WTLODYZZz5bje//yenI1jcSs5MdLh0jn23c5XdYb6kLoYZs88zuujO0k2w'
    b'PuNpn+oJKrdR5aknOU3tnTHGml4wttnn8QTryZo7jti6deu3t23b9ozpj9588z90NUwlvLn1P3yZcu++++6PRD8x/UD0z52lb1BH'
    b'6b4ednIl8Awq8y9Uxw9Fb/j4L3/84x//jrNMLKThv12aupzh30CbFhGD8qI9K+GrPeqMK8WaTFCZYnf+1HnPyQxgWY3xjRxGhfLp'
    b'ypCAWFlShXbOEA6G8rBd2BVPe2508sThzTffvE1MAzP/3TvvvPP5O+9sIcbAR2KsSr4gMK7y/5Ky7Da9adOmIH5v2xaBTX5ata4y'
    b'EDoqu5k6qJv4B/r/C+7XWTpCef9AdFIU95KI/6Jfif6ls04cPLSG4btus8/Qm6E0bb1kr9tUVUNHEPUz/B8G2AWcoUAyhNzQw1de'
    b'Y45U04vAI+w6dajs1nYvQXkI5BkqmGc96gmXNWIQ435TjHKgxICJiX5dhamldTyhvH9HmWnh8g5l/050E0EDISz0X4xdXSPRtR9W'
    b'mZPck+tM91VJQCjfH7y7bevfcu3p+4g6/oF6+O+6+D+RQkLtdYuZ/T0ndYWH8TvMW/uraAHKh6NVxG5BSIhHCDJT/7qLqhCDY42N'
    b'KDW+ocpRclX2GcpZOGiYMfMFqG42/o2XZLWLsRk7AfGbxS0TM9SAOUR/k5gb5oEsKLpqEN/ftesO5fuFBUCidzxUgcH3JKEBUyr9'
    b'T120LVwngV2utbmvrgLCGtHBJBz0G0HA0OKfi/6d6Br1Wkj8Ck3FRScGaqf7aL90iE6qDPHG4+KRSlvj6TqbrM1jd6gUZHrYiO32'
    b'3KujzlTeiEMChfUZOEPNXDwybXPAZ+KCJe915osZfug3QuOix3Nzpj7VCTHGD2ASmM6M9z9EN0WVBYSFQAxLzGx/VWZeDxHOUJ/P'
    b'/6yTFsE55dmV7sn3EdqIKP3vKiB0X9gc/gHh4DLv+FRA/39I+rTgeqeS4Bo3qJ3uph2LNyrNwik/9ohevSaxPcTEgY5QJfeDoQMJ'
    b'p5spT6kcruLpZSGgh2rUHJRGiDusvcloeVTXaBhOKA3hsUk0ERqEmATt4X+492c8vkJ0ssRUXQWE8vwrEXlTmc0+VUBpuxAOPdT5'
    b'w9IQ4K9Efyz6Vem+ugoI5fkR5WF+/f4HhkE+FUDDUboEW3Gdn/rUxEDtd6XbMr4/XfeWUZ4NonMq18OQvWHmArfqOdceEtAi9pRv'
    b'TtRzz479QeVwmLpsrYGYEa91iguh82gT7B3QdcuxUYcYA6FwUEz7Tf/3mL+akVLnlykfeRPz/nufKqC0EBCJWVWm6ywE9Yh2v7n9'
    b'P/4vkH7/TVUB4eHFz6avWTxHPF+CNZvTJQFxehKGGWJufBxYkbnEmu9JD5OZhWsrJJz3tDXkSu3a2nh5qI/tYVZDNnaEpBUzGiwl'
    b'TVpET0EpXP4wQsbl94k6SlqGMspzDpdVvZDhrlKbJSRmE/N9UYzSk4BQnmYN4hc+FTBzn56uMwTE/2zuzVuhLABU5n8V9SAgYpjy'
    b'Sxjf+c/85Cc/+Sc+HXCeX5Se9W+6PeuoQ+0SY+F5u0bHUgS1UXx50hQmIRWlBbe0u611Z0uerptIUYfy7TXfRAfNCmifHh3oxgq/'
    b'CI+DVvtUV1DWvumoYGgfbV2qkbCM5biOX/ZhXW94a9znAGbmngREWVXXMdGPtm/f/nuQfm9O6UlAqM4/cvFKUJmeBAT+DcrzUUlA'
    b'nPzh5t2/7dMBC4ij088a9/VrnsWnxw7WAI5aC27YKc5CIkWQgojZupIOUoTBn6HFp7bprXKxjnBHyVToLQuJI5WG+LMN3Ri2g4sW'
    b'DhAReitZX2Fw5d+kl9VxUZbyYIg5avWLl7J+EkPT9SMggPLtmp4tCEZL9BFEPSl9tgSEBdNH5E0Cgmfz6UArASH6A58eNzDc3uL2'
    b'eUEMOyPik5j/K2rnW3X+OoLCwoC9YT6lHJ2szu/qYcXmccqY7z5W2dHdJsF7YHCjn/pBt/rUwFCdGCaTfQL1q9l9FK1jIhZzDSAg'
    b'YOCDohjPQwgMb+hyTXR02tEp6vy7XntqleltiDFtX/hV6Tlm2BcaBYTybNv6t3rWBjvFmADhsNqMepOe3ekBpf+LsuqP1qB8dIrY'
    b'C4jFis2Nlcsrq2oA5PX10orNvjbtmTXoJovdg33j1/Uieo7CWwYSV/Wwy1CSthglC2ahfv1nRoOYEhBqWt8hwkcB/QoIAMMqL96U'
    b'DCl+KmJDl/CH0PEHJeb+Za8uzirTjw3iNILKz/ErtAqfDqge7C1hgyCffvd8XyMCBMR7GmLQRvFDWJNsDGgS+h8OTM2CQ/nv9LDk'
    b'Ln47uSskHFjYGBq7ee2jVhrLyEE3Sk8f69A9JjrW75hIL4Hdt054zEYMy9WpQfoFEZ7rJloFwoOPk4xA+hCPRSVjiEEERDPKDAwj'
    b'Js3ix9u2/aWTK0PlexIQQHkOlp7jWrPWUq7TAuIoDlo+PRaYDmUQxkJU/k0wrHt0OjaGxUeSTaLf8HFNQBglm9+n5rPhBKOtG35R'
    b'+93bh0eXqJLBJcESlXBZ1/1i2Uik8IXQbwLKXPQ51tCzp8YyCQWCzZxwOq7ZY+knUaeASFD5mAZ1fVDPlm6V6UdAvOG8uvZMRyhr'
    b'O3HOAuJHPjUWoNdXO2PWbT8aNGm0RdEV2yJi4ZSOZ+nUolAJSnte57r6RpSBFqIy2C1SJ3wmXXssoBcSC6tK6g+h6WasYGsH5SVU'
    b'd5ry3M4ww6fSy7/ul3+SIYZPBfSiCNR53mXH0tOyXwHhWYM/ppfmN+N9yinNLs1FL32Ga7hYZahcPwKCRVpxbZc5k57FRszQavyc'
    b'uGGPjYESzVhtbIfbImELijZOh6b/p9Fq3dNv8akCSlsGf9CpVWVw8lGviHJ0wBjrx88PSDdPfAdeTBgsdTxQNWiF8uJqygY6DTtb'
    b'q068Nq95GIGW0jLGns5tR4tQ+bEMMNOvgFCePzKT4Q59RnRa9Gt6Z+qycMBBqpI7fDNUtmcBAZRvc5pd8fPgLYp95Jf8L2kPDW7Y'
    b'Iw4Cvmy0psw+mjMiPSmdPTX3uf3T469Pw221TXbbTlrGlqr2B9q060vToZUXgI0UdON3iWIKRsfwjdBLXOnTPUN1IDROWTgcYBji'
    b'UzOg6xz0i6/sizFKsID4JbMPdr++VlFALEtlmikYetvWv1Vd/8rZe4Z7/F9Tn2dGTlYRELo2hshdopb3ZqER3pouMvJIM3ZoCDru'
    b'dfIMxBBkOu+nzrsPrVfH4x4KE0Cmktej2vWTyhsekzpCF8VflVwJRhJ+oFinkYYaUv37srTqpb7iF0w8zLazFL4mqtcNXasIttGv'
    b'oXQuYOs/AVXoZaF3qlj2JSBYLs7sxVHRL01oEkx9/qCKkOkET1um2RHoBz5VCcrPWo6DFlTXfDyIXWKMDJMYCFeVmDQtUuyorapd'
    b'Ymu47I7rqjvOs1UZXPkYWpxKHS6kazZo2GMJPcgG2wPSUIPl2v2Ep9tr7WGdk2ZAH4GZjbOWzDudnHzVcf+eiNWfVYCQSeSkkQEa'
    b'BcKGo5PGBu79k5/PG3Rc+v+xO68dXdYOMaORNAfipzzuU11RCgSThhb7Wrlqjx30IHfpRWCE4aGSG3bPW/urzGFL35ZMjmaic2kI'
    b'ghEnekunn7Ff/P7InJHRJ9SGsCvsF213Emllw/luCYu2w1+dZ6jMrFvlmT1rH+FOLeIalVaFjg30gFh0YzGXBUTPDlSqY6slL0ze'
    b'4DGpND7QRQuBDxEKTsf9+ywS19ftacPhjIyWiFAFM8IUMPN2lTaqtnqwnQG9V6hOFn4hEGi/o7sYa1DowZIb6idWlejlu65WS1AZ'
    b'hglXRZTdg1SVkFnOx6BeS2+iTMVUk44sBT9VEg6XkuDIyBgG1BaZZUtBjo5Kax7IgKg6FtG+zS/JIaoYOk8U7EB1wEONT3zcU3Xq'
    b'E3i8F/sVUh6hYK3hul7kRqUlRxXUwOMebqQFZIfLUl/5sVe8OE7Gy4zZBbYytZMn1e5wTKo006C8TF+mLfpPP/roo32vK9G13zCf'
    b'JOFwui7NZCRhpjzrh+3LHqEPwLJYAnGwlFZM/9D6smbAC+RcGo6IdqJF6FhMeep3aBci0l90ckZGAbULOhnaV1phyaKqSs5+yreU'
    b'/G6DRIaqbIxMUDkCNZdnAK+p7T/q05MLS+Pyg98gzacrwz1/sy0CA9ABS++j3r2LYQdjtzDq6Hi3PthB58FPY3znkTOGBrWNLe7I'
    b'Not2eJbiaJqB02/8fGDiloGRlE4ndCxpEp0Ml81Q/gidIKJs2B1EPS1XGGvoYdchHMSoaa0GL2Mgq6zK88EO80Es7REWSHKucbyc'
    b'x5IdDaKyDSRj/kDtgkVX9PwnnEQa6y1oS8nG9bqoY6RqnacNEl91TY9exMnBME1pYneYiFAGlWB7RIqGnYyW7FHY1/gK6azyETlY'
    b'xzP6sLEoRr/XpeFFumbKI5ohkNAmJLgmKjpVRu+grbiTQa2PTW/1f6X+YwsI5zv9xyDJ1GNH7aBs9+oGt9Hd5ofka3GiX74Ya+gF'
    b'MMZLnmHJaMm2ez05UalM7HloVa4kHOJlY6dgShW7xQ4bLc+KZggH5cEBhkA0DHlGJiJwxtxAbWCFO5MP1aZe0pE4JMyiFSuE9Zsd'
    b'r2bEeOgXqodQilwzrdLsaZHjxIHe2i+Bl5E2592gU5XVKWsPh0QX9IKLLc71gnGQIoYEAgHBQ90XmjUEBJLS14lwzU5BaXb4dMaE'
    b'Qx3Tl9Ec/beA2gAdD/aH1C7RFvB+3KXjKrW1J/T7ZZ8rnKb6heoKDUWUjPdcq+M2ffMCehEN1lq/nJ4MMsrPuK1hfQYv3MweW/vp'
    b'iABpsAIrDUPSfvtQEPILgdKTC2zG+MKdCLu1tdQqAYJA55Kh+yptCk3U7ZT2AlOzAdR20Tq1nZ5jQuoaGO6pizqTgJg/RslusPSM'
    b'F+OXA5O+7NO9Y3pTngNoBBYOV5qFg+pn34ILHnZgSEoLcI40jxvpYdBU/Ddj3KH24TZ3yUNT2kdbz16dR5NgP1h8Ih4TrdBvAs8i'
    b'XEhPxnY6mZ5iM6gstgzKUR4hxHHGpkfzHnopG8yg6SVdRbL6dE9wz3DJGgQBQYsAt/qNdxqxKkIg6RqM+1An9zh/w1oP/cfVFaMm'
    b'Tl7jE7UnoyXcNpiRSMPJw0rruMW+8uB38zFlnRRQGhoozH0Y4aH21JOBm/wqy9KAaPfuzOisRmfTm1GBjYpFnD0Rx8udJHs7qNxT'
    b'FjZ4WBYqn/4zv3zE18D2EdKeBqLfjDFnhO5S2m73MsyBZy1ijMG31Xc8ba0Rg+OqKrMMyveabVh7pqa+u9DJpL9OutpoP5vy4jRI'
    b'e6PetNIZ9+zcCbUDDKiXFEMDXpqPF/UBegpAqzJJSyi0Af3HEh07G7nnQD0MSa3jTtshGpaSuwzpV0Tz15o8xnDHc3/q/fV7vb8/'
    b'cUUa/GD0/+5W/grKj3fuWYSB2sRB/SZeatqan5m4nphaZeioTqd2jnBQvUyrDhSvY15ALwmDI5I0Xl6/QiLBH3eLiHog3Gcvu0cg'
    b'TP6LIgQAPUrxgXR9Ylt+6HxjGZlqvkNMR/CgAzqikZ6jA3IcySN0FErf5awYClnnw1Cypeu98sauWHQklOUIU4s6bvbUDLfH4xZS'
    b'qX23NZJmtIBdpAtvMr/EC3wkZ6kMBIvKElAUpxci8CzQMXwe/JE+9nV+M7U5beR8j3lwXZMeo/OYsKKXXMbsQd8NI+RNDyfoAPBj'
    b'CI3BY/8IP6Dj2ocffvBdfltotN3sSXnvVttZLsJutUztpifNwe36qNtzsjlgg+hoA8loAffgyZGq0CT6ERKUaS6nujA+JnsEzlGF'
    b'rUN509ACraLj0ML3idGL4UzX+IwZwwffWt/jBt9Wv/FbWNosxJW2RhSzZm5bTDOuFw1lqwTVG2szmtpzX51ehgHz6QWmaFTJcImQ'
    b'qMVPQXWtsu3hiNTP8OA0w5+3dtF1LprexBsPH6pi8MqoHwwdygJA32KnvSD3tvsmHmocSBqG2tTQ9rRU/WFzSO3Yxxl+ORl9IAkJ'
    b'S9wkeXFMad6bsyfQqKjXNoZpY6YamdJ2ecFX16GFzqOFpHgTM+8nDz2GDn2nl/XuCT4U799GyeN8V52bEYq+DLUlpjwZfjC1PiOU'
    b'oc4/IiYuvHP7geolDmUhHNx+z+vesuZQF5KQaDLstNyLoCoI22XhwPqLWLJLmn6T1rAJSjugPbgHOtDcU+neMJBhBB2/TU3GCISU'
    b'9zT0PiexX0UIfn2frn40yrvSzHtZv6cNjhLsKrtcaQw7Pux3uzzVx1DnfBIOPrLrd7Y51A2EhF5uYeARccTPoa+9NmyoYjflN/hv'
    b'A1KK/bcmMnWA8iQnmVuqo1E9VQNTesSl0LmNJNETKe3+KvtIZMyE3h1xPJ6mHTgpoHS+A9/t49Tb6/d+C+62EdATrHGkxX77VQe7'
    b'buOslPa8ONSPgNC94qlLmEPqSJ0a2+9lzWFY0AtmCvSwJXHyWUdYrO9Hnac+1fVlj0eL5eKirp5sakhvpaFI87V17gnfG16cS1w/'
    b'ajACJftT9AG9t+S/cErM1uzRuMnfLra303GVBQSrebt+S+WJAC3+ZlddFu1hrahr+Wbo+yftg3qS5sD3z1OZwwYMrRdN2PBicRck'
    b'Rt3FOWfrCWp4zE0fSUMY1992cx7OifDERDg12B7cIx2gwSJESKPnE6VVgQ1DDv0niE3LqETzFXofTCeygGmnjrE5DO9Q/2/5G+EX'
    b'UwwfEBhKYxNnBPJitQO0TWwL5J1hW2gF1YcfRNIajup6Pff0/vbMhKRvnaYyccrLTlCzgFgGro/IEu0tSTjwIazCMeZvy9idgHCB'
    b'oVX+hnsj4gC83GojFPI5TzvbA0KGxhr3ouNuGrbvtaHB6j9+/qdVrieHm0mD3gHa4VP4JOh4lnfl2aHj1tBu4zff2UxHnI9iZyn9'
    b'3+MZqRge6rjFmgDbHrQMuEK62lLhPq+8O3T9t3XsWWug/egb7mrRJomLOpa7zI899OKZy2YNBR8iqXJ9BQlNoKwoBRy92azO2lZx'
    b'iUagfM1TY2zLFlNnCBESnJ89FFPDLgfPRbWl57uexrmqEwcfhMZ8UEdD4LvnjQCx1hDiO4p2iNDQwm5DL2/mQ30PPwcdI36I3hsG'
    b'QTQ6vBIXwfw6fmghcaBZSFjraF6E11dYN9eVfBzKq5K3dNppK2MWoI/ApjmXLa3LMxx9bxRMg1Edm6Y1ikYNgUbqRqzx7UztwQ0j'
    b'bA9OW+m0Kz5uisyCfq9xrxdenDQm/T6Dmktd+r14+h7EJH3YWEYVZl6EIBS9tY7v+V1gOH62maGBzqFlIAAIB7BRx3Mus9vn2NSZ'
    b'/6Gl6RixRpznON+OuvV7rSjtX0Fs0r57eNXJUOiChUPy1UHodzV0Z8wS9JFwp44dtEofid5kR6l3qAWqcwsNTg0tZj8SEBZKO+ge'
    b'i14t0vSb8SdaDr0hDWcP5xAGyn/CQiPsGPr9gP+zkGiRhN0jbvBs8jrjORzZe2SB+l5iyA36Tst5J3oWbAR4qRYamhmNZz0ShdtA'
    b'51/3jMMW13PK/w+pjrf8/o7p2in6dKy1IQ/fDUZGMFhoEAimP01teqaKSGQsA6eupMH2HBMiYxagj7IEBtWRj4RwSGNAeo6+Fnq1'
    b'gq6xq5WA0DVe8fUwXobtQWlMmX2KINBv1n8gII5yTmkECiE/PVjqRde4V9vNfwSGflOGXrOhl/PQhTgEB2EUJ88qEAC6trStmd6K'
    b'ft6TMCzvy0xMjI7QDPT7AOm8N/9P2gFa4LSfwDQTLuUa8V/gWZVWLK6zNrLPnQPpvK+PRYXxGCGk/yzYYyaBoctRXXdFud5eoPIY'
    b'qffxbBZIqa2dLO49Y/SgD0Tgl03+aFAh1dUgaglEq7rWuVfHVfYZDwvYlzFt7V6olvq9wYxB3ACWsjN2Pu1zW2yEm56rn2YGdj5H'
    b'+EQ0Lf3HCw+nrYvNc/FKW+O6afBtVWSYQ/U9L3pJ91uLa6/qYkYBXwGEG0x3GGHm00mwXbKww+uV2QiGSiyTTsJwte+/2EoOA6Wf'
    b'fyv3rHOsccEY2bC1vtK2l+08fAMbN4NhzayhqZWhNNoH76rvEPJ8c9WRtNVPSm2NKO3zL/r0OEIfKzbztXAoppz4iM2M1itUx2I1'
    b'3hMeSlAnTjqfJmNYMkrpd7lHTLEIUD9JowdiGEFvFyqu6iSACOexn6Sw/RgxSbtUvm/3mufNCC3VWYYfqodx+jUas4Uaw6995boQ'
    b'XM4Hw7PiMRHM2TCFC8QgK5T+qYUhPTV0C8aJDNOCbp+FA4a7ltqNrvkdfxcMhTHNqyOClncaw8T0jpWXFZYFU9NLK53r8u4L4ajf'
    b'r4mum3mvk8+nBgbahurcICqM4n7/CPA1rbSojBGGGiyeizEtlgSEBQYMOtAYkUavOvCVSEuGU7TjcmPFQMY5xtRhhddvmOEC7sEu'
    b'd0DJtuTH8mHSij1E9Tt5CX5UZmr9T8ZNjaFbN0ydW49Q8HVwGMIWcgOm070ebBJkEZuT/Incuzdsi2jBlEKkbdE7ftTvGcaOZ9cR'
    b'4YeRFkafIWASyC9CSN5EWJCGsCKt9J3Wc470KFSCzqXZomKqEyid9/4Rz6BjLYZCXQMbF++wVVtq+4wZIw43uE0ijGF80GTA5Liz'
    b'Bm3iXjXgJ1V3w1Qo0LkIta/GVQxtlMZUHlrDeREMVPhE6Hey4hdMyf3pPwKi0CD0m/1ECN9P3paNE6bSuYgUrmOxIlXp2D2u0LjT'
    b'FvL6D6MyTMFWslL0ktekoIU1GPAsDKiT6Eotw+/pXNICEIZthz5A53ebkYt7ZKgQ70FC1EktoXt5hm+q+2XdRcO9+D65/47X7waV'
    b'v0t1hW+MBQLPlYTE7kHbT8aIQB+TXqXYNBjy7zPBKDVPIare5N/QMDRQY8bbM/lDFLYDHfGmRBDcVIMs7AScF8FoMHWo6vq91ur7'
    b'DCetBF1nY8qjvw3jbc5ZdQ9DqOpFdaYn//tusyLKg00E4YpdoaX1X+nP+fmOJy2lHXQvKy0g0kIr0p5NWk+n8ggF5Y1FWUnY1Ql9'
    b'B4ysrbSGS9y3s2VMCtwbM+8evYAoaRP839NKC+gXakAY8ai7MMAB/d/A+Nhj5Fg3APSbXpc0tnErdhYz82IEDFuFKAQJDVbXaOkK'
    b'DFMpzylfY4abMT2vy58gAKvrREAQWaujVT/djzWdk6rjJYYdPh3g2c1QXTUIvXNsCTxbYUvgKEJ4IsQLG4L+ozmhFRRrWfQs2EOI'
    b'D9L3qt5m+DrMeCStIdmwICJg19ZOMkYQ+sg0MvwKZvQMIua1B1JLAT0xmoDqbV55uMY9ZsPmPPq/wb16w34I+k/wXYKZJgHxmsvT'
    b'+7e0xFsQYjjDSDejMZspMfDFMEHHJCAwvonf7/8KdSAMXKQBHn6EO7rfH8OlzelZ9dyo91z/SjdmUh5mFSJqmMoVU9FK22INCDvH'
    b'M3oH2HeSY9NeZ0vCcODvBfzNWGSFcCrahp6BIzaVYgYmY8KhD43xD23ipoVD0iqiZ3WP1PdUWDuo3pfpfc30abovCQGYpDl+Aa7b'
    b'OPMw54+WgVGM8Hhtg5ioYTPFCLPDuDN2L1dZfDM4j8dmEhCx9kFHysAgCMu22w/qHPfCLMdVBJaFW+yW7jojnLue6yUXaQtsDmkq'
    b'2ElRv+8neu+SMEKbqn3HKd0ntplDvgZUtjXs1zFv6DwfoYbBKstgTjeGGHYoDYPdQRqOs9YC1Q0zMhVXzKLoGmkNAWr2DIZWGgvQ'
    b'cADa3zw0aQXVl9y9T7UawyOEOK98jN/vRFNQXgQPZbgO06poLDP8CJqB1qB8bIN/zcOO9aTruN29/f7I2AHK86Kfqzx7UwwzRKd0'
    b'z2/5PdXag6s+bCp0FGhb3EOso/BvYje8nKcv5znMIDTyS0mbUMNIDlaoyjSgocVwUN30xjBmg70iQem7zfAwC8zb0TXYjETe0BCc'
    b'XEDnk2EwmNfPz8rVv/fwA+2KqcrKqrvyrreACDdpMTTTgtzDp60MiErXOL8QBgydcCDjXRfPpvvBjvNUq2cYFKqXZ8SnIb55er8W'
    b'DNel1bydZygyGqCGsVSNkrFuMaVFw/HvK6jC+j8MVZNhBIaxGdoDUHpMBdLL0pM6mfT7GS7oZ8NQSOkwNxpAMfNRhtL3uHdPvX34'
    b'IyAgdOwrLoXKhZFVdZxIMyH6v9NDj/CE1DkWn5EPA2Cxqxlajs7hIn9W+QaK/9gNusa93AvXRxhYMCSHJ7RH9tDIEZ8y2kONhEaM'
    b'v0Ixy0FDciO6jKDQcdaiQtGg3ZBRuWOFqO6FtQXYCTB2Niw5VxqGv9MWKA1ORC5Hb80QKoZP+h0CQvQxBsrI2BkNAokQeiqbFrAV'
    b'0bWUhsfpQe6DczwDhNDw87wWFQg2rC6ue7o5AUGZBIOo0BjSb90ndqeXhnX9jAkD6q8az4s0HBqQhUODRiHaqfND7210nbt0HXaV'
    b'Lvwj9D8WenmoMMMrFCcjq/xMAbKakghN+vngCRsEDytb8u7sSUBQj/JuUV04VRG7Ym96RzrXsN5F5xBWxOzA0Mq0J0u50dIYOhTT'
    b'ucOCBSJDiXC7T4LBRwjbCzNDtQ9jMuYBaDhq0C/DWCVBEZZ1/6Y33q/zz85mI0OAiRmJbbCylXOT7gmmP1rqrek5U6QsNJFCA9Lv'
    b'JCBuVhQQy6kXQgh5GIFGsrEd05PO+1G+WZgm/O5C3QtBfxBECPIGjcHEO1hdUWPKyOgM9T6Eo1uuRpfiN6QGl3woGI7gdbdqVIxb'
    b'Vtu3i2B+BBkGzgOihuGR/iMgmEH5tArDUF6EHeGQaB+CQcc5X4+ge+A58HHhvq6XNQZR+mZoDPi65PiQGfVDDQuVmUaIyhwzHS0a'
    b'Ib31djEORrk5d6zRPcA4zBS0ZAq0Ed0rS6uXtdMARhW+d2ZtGEaELweaXfompe+Dj8YqUS1OVRkZHaGGhnMTY3t65GseboT/BA3S'
    b'WgUzCWgV9FjqdfN8el3Q+2UjJewf+IjgRNbw/v098BY9prSXlb+vwDAZGQNDQw88E1G5UdMbejB+W1jQiIn+tFJp2Ze/D+j9ETGM'
    b'bfaIVRFBgy0Iwm+F3/7PDlm7RNLgslDOGBG4AdOrMfxInnnRgFNjtuDAFkDPt1ppxJzMFvQWwD9C7+c+CWAWZKGpsRN2CIIkgEtC'
    b'Ah+Ok6J1yjOvtw/IGHEwjlcjZRqSOBQYxZIhMxp2atRu2HgPMgxBA3nOBs7a14CMC/QOYns9CQV8FhC0MQvhd1W8P94nR6Whte2g'
    b'jI55IVXGeIGxrxousShw10ZYhGHTDb48Hw8xE4LzE05aRFJ6lt6w1XqKSQDqv94FtgSMuWtFoSWIIqQb78jvJwzAJaGAEZjweBiL'
    b'W3qfZmSMHWjMoiQsmIdPsQ0LRuAII0A+DzMQKo5ZkZXqWVnjsGTsxtbTcSrZ4wN7zbKHp3evYpjFFOwNhEESAImUngjBieDYq3eA'
    b'DaLjWpSMjLGHGjlTj7h0Mz1XqNK4JXNswyhlZjkuZsER6HUWQ+k3jkHfEJNJY5kb4cF1safoHnBrfkz3w9QpXpTsB4KQC29NUcMz'
    b'lZ+V509DL5VnlW0MvURZU8iYn1Djx7eChVcEK4GZmLO/IgYJg1zqWZUWjln8Jq2kgiM0sGWgbeDOTM/MTlObRetUL0a+53R8QmVY'
    b'rcliLlYzotHcjXMUxG8Ry9Ejzf8h8i0x4+u2wr5CfWx2u0b/N4oQVgyNiNfAfcSmOL6/BhsCz9XiGbh/hmB7dB5N6dFsvM3IaAEx'
    b'ySIxzQNiFNRpelB6XwK5FFN5ZYZrJs7BfPTGEPkoK8IvA49KtBVmUqgTpoQY8hD/gF4bIZPSIXp+8sP0MDL1FEzONRKzK33G/ZAG'
    b'pftCQOg/QoQNjTAwhkDQueyrkJHRK5gVYXZDTPSYCC0DoUFvDSMTCg2GLXwuOgmPZiJfFWpVtkwpH9eHnMZwAmHEfSLk0I5e0zM8'
    b'oTz3TKrxNSNjJMAwQMKA1YpPITjUE78BE+pIbAWGKfTSqceHWWOIIgohkgRJOnailN+MjwaAAZV6qR8hxdDiiK69S/dC7Ae0gmdE'
    b'rPwc2jLujIyMXiFmpHdGZUfzEGM/IoZ9UsTWe9gN1opw/8ZAuoUZhU6kPPhzEHFrrepCEL2k3wilCMrLdfR/UfZazMjIyMjIyMjI'
    b'AFNT/z9vCxZX3nPkkwAAAABJRU5ErkJgglBLAwQUAAAACAAAACFcP+3gs5sJAAAwHAAACgAAAGluZGV4Lmh0bWydWVtv28gVfjeQ'
    b'/8DVvrTA0kLsh20BmUWeenkKtj+gGJEjkTVFssORHb+pqTbw2gnWduyN7cqpAji7dWG0iu1ktUCKAv0peRRH/6FnbuRQN9t9SCxy'
    b'zpw5cy7f+WZY+8yLXbqVYMunrdBZqvE/Voii5lplPa7wFxh5zpJl1VqYIsv1EUkxXau0acP+RaUYiFALr1U2AryZxIRWLDeOKI5A'
    b'cDPwqL/m4Y3AxbZ4+CKIAhqg0E5dFOK1h1NaqI9b2HbjMCaGos8ffrnyy5VVKU0DGmLn0W8tdrbPTi9Yv8feDKzV8fOO9d8fLfb0'
    b'kn3oWexkOLrpWNmH7exv31jseJsN39SqcipXEgbRukVwuFZJ6VaIUx9jsNwnuKHfLLtp+quNNYpRSy28aA6M4fvNQBEKt9Jgxjqp'
    b'S4KEWh5uYGKlxF2reIiiaoqjNCbLfzSka1Upu2jaRpAGcXSfaUEEP3Hk4vtMSkjstV16z6WEhbkn7jHx/5qTJHPEa1WZ6rV67G2p'
    b'xIdZbojSFGIXUMzfyOh4wYY5EEQRJmIExpAe2YyJ10JkXQf7c4qfQOQRCZAdojrPiJkJPD7ZBruCVlNZnELBpRD5uB1S7PrLSdQE'
    b'LSGUBOv22OlwdP1xfHQyGg7Ydj973uG/3++BhpSSOGpOFUmt7vBlatU637yUqVWRsj5C+c5aCPaFNsoWZx+6rHsGNh5mFzdqy2LT'
    b'pT3ykNocDKCYi027bUJEKSeoiSvO+OsXbOd8vDO0sn/8PXsxzI0w9QUtLmsqlG8cdnaT/WvIfugsmq0SMi0pyF864JHxwXZ23bXG'
    b'z/dY/2imDp1lJR35S2d0NYAAWOOjG/ALV/BgSgPHhdJs8QJCrD0NXraTdphi5Sg/8Dwcge9Im8tVA0cj2m6PvRoU0arCTJGQVchI'
    b'ncKYwC8ePK2+QQBWi8QNPLAgRp6dUkTbsC8SAwxX9JOaZEo4bPd8/OrYknvN3n6UmHrJjs+znUOLne+z119nu9vZ7vmyMsVYC+pg'
    b'PU2QC7uTG1PGlwuMe8bmrwJI7zwKXFct0TKiF0A6OV/9etX66jc10BrxJOZ/2NFr1utn319a7HQAQC+aAOTIyx4kyCA7vKhVE6fm'
    b'PxQm8QS0RSOYlYb+QyffhbZCTGvFHkxD9cJLxhuzSiZ1WlCd2c7bfF+gs96mNI4s3nvXKvJB5QjXCSZi0ohJC0WuzoqEYIACT6cF'
    b'674DlZYsSKhmoeI+CxDsBS6dVN5APA8dHtD+29HgIO+b5QUMBxVZJ55SLDqAcBgEzAv4U+ExHkNIuAmHqQQDfBq9u7FYtz/+y1mR'
    b'BUJIKAxaSZtiYjcCHHqi+MA29hPMvDqG2GdXR7B+CBaY0gLlxVv4IXSVNTvswyGvrmxwwXbPTAVpEgb0tul5aoTarKmUMlWKDi5i'
    b'EN5Js8A7u6R/CvsM/bLV36p/ZnZI+7i8XccpzWP2p3aA4ZWSEnUDOX50wnbeW9mLAZgz7sL/x9bq6OonQIkO+x5axLffjH7sWwCr'
    b'2aCTfdv92aPHPx8NOhb8Y68hb58dsLMOj/j46IJHUkx69Nhi73uj674aKKcd341IrhmpZtSLLfqLNl7UOiAEnmhksjBLVVTCHT0/'
    b'3sCEg5NZvDOGbWBMsSFTlnLjFiAglYub0B8GG9j2YiphXiCa2A4I85EijBLqDFSaa4iLEu4VgdrQ4TT/5R7+0FuowsckBt7djmhO'
    b'H2QZo3bTh3efOi8LyiAsqmrL6kKwDj1DzReyQDHSFgpDZzSAleXP2y3gXaeiFiiRd0st0whRs4k97pd67hvZBb7bh44O4uejq39n'
    b'1zf5DI5qNgoRaZVnlY2ZfGwEzTbBOdVLsBu0cDQ3yvWwjRMSRHROHxfdjBM7bpLYqqI3gs3JpjavffHygoKAfNXnmhwFyvaAzSoD'
    b'ICq6U4pI8A3PUZG7w5hteEX6YQb2G0WoneTGBNvq5ZyaUaO2JNSyyfsrjixJTsdkVUJjWeHdX3YSn58rHdHFpzJIoqXuyZiSwLUl'
    b'kAEYAw4B7MAmx/s9EymlnAqVh/k5oI69+lauAY4N4qjK9zEPSKdzxtin0iORQWWiehcJSpbHxRwyli1Ts3lJa6xooqAHJ+oglP4t'
    b'OD0s8UTAoR4xm5IYzTNVj+qWIkc1iVNC8n+UBl5eJwRF6/kS/mpew/09tg2dervHel2I7WrJMjGJXwLklc8bxHPr07MDK3v6T/hZ'
    b'KvRaIHmxCXEl9xR7EwnJ1c9uAMIqniG6I4F93V72BrReDznjFsREnBRyz1TFfidY4kRzWtSrJPW6U5/i/KZ/BESM9T5yo6CAYbcK'
    b'EMuMeiIV5CI8ciHaitt0TjEGEZCkdC6mzanV0fV7MMvKrVO16pT8xc66xUlh9G6QPT0GknXIDxDsrx32w5/Zq0vF+YTo4HD0n0NA'
    b'bdYdstPD5aLWF/aMFLWSEKt6j0l5KwXHMw0DL3aBspR4mdTSCMKFjLGsUyqTdHWGssC7VZHiYcWZTMwskoJAhyBbdp1y4mWSNadw'
    b'7HAwTf+ncMk4xqQhJC9JK7d1v1JRA6xgF6V0bqLopHYR8SpmmvPskS9lXgOvgbEYmDWeDJWAwvtRpqmjlj6vCCwoq/dXpKO5Ao6p'
    b'AoEhb8tSxp6aQHzkST2fBwkSKrImAZ3CKT/149CzxWWPYhcTvi+rJfqYW+Y4AolylCvol7SXw1jFvLK5zxLyfoMfQ9l5Z94S+U4W'
    b'LbOwFIHoUF8GWyC/gmfJNjgBfXopgT8xy6Rob1DvRkEQvIFROJH3M88kjtStLigAuG/MoigSX64nrJzZx4xSkAg/67S7CNflzdLd'
    b'gH3i8mkKyyeIFbRf17frsXDufWjVaHDC+5rMsi+sbH9PlYqglOriq2Bacp0oltUxB4GLKxEh3UJJZWE3NGYAiGiYLW4F5LPdJHE7'
    b'meUmsPgie3OmcHtyrRIKiRDYdRJvpvml7KSUsEG5aUZ7MKFciM4E8tKyqCmrzUhfMRMwcOIGFTg363c1o5gA9U/P9oq0ndQVTd0f'
    b'Z1BfwJHm6ToodC0MotCe08VyGO+U+Po6dG7i61ozb9JCu7hF1fbpJR5Mr8EvTe+sv/gSYavL1okFloy91aJYfQSA2KiDFzQUQVPg'
    b'4fRifHSc9c+zixvrd2gD/V7IitGPvZyq5Dq4wkYM5UP0mXT+LT3/WDXrG4BGaCQ3s0V92IgXb0acI+jvCaS5+gf8BBg/P5PS5WSr'
    b'YmmRWYP6Evex0Gbx1Dm9AUbJj5ifnr3kl8pw0JOGL9Wq/AKZ/xVfQwAf+OfBB0v/A1BLAwQUAAAACAAAACFcX4dftJkEAABWCgAA'
    b'DAAAAGluZmVyZW5jZS5qc6VWS2/bRhC++1eMdQhIm5FfPVlRgh6SHoqmRhL0IhgFLa4sxhQp7C4jqY4Aw1CLNHYBo4gStZBbB0iL'
    b'tvBBSNRUB/cPifR/6OyDFCkbQYACjr2cncc3M9/MZmUJtjq8Hvjxq5O4N4TocBy9G0eHE3jw2QbEvQsp/OuP6IdJfNqD+KdJ9P4A'
    b'otOL+HQcTY6jX8+j388hfvUdfsP0n0l0fBC9HkJ89Oby5feX/WF09KYISysLRi30q9wNfDB2vWDH9kzYXwAohIwA49St8kJpAQWp'
    b'Gnlie6HNySNKiOEHDmEWCBFhyhLAIxyaAXOlehlWS1JaCygYpVKiBFANfMZBeEAl6aiSWG2XtI5bAxmj6BF/l9ehXC7DmgmU8JD6'
    b'0qiymiqvrADb84hN/fh0ANO3o/isHx0OovNx9PwFRO9708nosn8GUf8Y4l++jc5+E5WreYHNN9ZlcU7/RU1RGe0xk8UXNq8XazQI'
    b'fcdQ6VZ0+G0TbqkEKmvbcEed1rdhU502NL7ugviXreQu4VuUNG1qi0+jgdpeUh5VnCZeY2zVmCI2/uuHd+8//PJBUVzQoEoYCyir'
    b'SEsp+5x0dDhRuUUhMoHXadACn7TgLqUBNQoJbQYQn/XitwPBlOm7XvxsMB0dSM48/zs6eiYKUTCVO11x4bB0JZGa63kKvgXUbn2V'
    b'Y0M+k+tSzgD+lFK7U3SZ/GtkfD19OvOckGERySD8FkV8LZzR60rW659MR0M9OdPRj2IuLvu9+OcXl/0/57LtpohmQVnQIKrzUL6t'
    b'GC8R+KHnwY0bsHg/bOwQiuDvub7Lta5pfgBRBguWfXiGY4k/gH2AaHAiSCtIPHltiBgmAo5fjuP+BXwcYPKE0M484rJG/CFY0/EB'
    b'Bo1O5op1LS+6WXbMYjfspqFCW/DYFOH3MxOdL146zlJcym0HGnpiO8guizOrPM7thkUhNLPslGTIaCk/rt8MOUNPQr9YDTwNEU8W'
    b'7EmAKfgKCnGO7yjdBnFc22eVvW0zG1jeyaWVRs8txtm9pYOn5lpdSYuUOGGVGAbqtRMoDJahDUsJWFLD6Jb62nHtxFPXvDqJWAEH'
    b'V/b/HkalJ0pJHNS8fsCzqozbvmNTx/0mNSCOqjGm5cq0sivUaMNN1a8Gsf2Ki0t0RX2zqu0RIdD+xWvCqgElszWh9t2e6zuSz4WG'
    b'1yzM+CwM1IZGIFlcSQPkSyS00AFpyxdKH2+Bcu3ZHUKTPaMvl5dnIZKspR46yFpVpHbKv0Q1CDn2G3WlVrFF3N061yzUH/OjMjPm'
    b'Abc9tE2sUtKEDQtaKW3CBhKnhcTRD5RgjQonaINDYZYyrjUPs11RVViGNVnXa2qBz5vCsqnsGnbbWLWUzMx472bOaS9UCZKLrv4r'
    b'ezv3wK4hGfDXshKSdtO4qVNaRV4k/Afi4X9S9uf8KNTYY8J4vlAcBzNTqNy8ijsrxxbTglVBypw/zYirq29fhregZrveJqinwFCQ'
    b'bieYcNESVg88x+ymkzt72u/hyOjJKeUuttRMqzUoTqWFrmnwTpMENWhhy3B7yzHAypGa6xOngG1S9o/qLsNeKS2s239QSwMEFAAA'
    b'AAgAAAAhXG4JuvucCgAAhyQAAAgAAABsaW5lLmNzc61a2Y7bOBZ9z1dwyijAzliOSC2WVeigB/0TDQzqgZKoMrtkSdBSlepG/n0u'
    b'N4laXHaj5yGJTFF3Xw4vs6mbKuvTjlelU/CSob++IOQ4Remw7IXFaJNFDGfZk1mtac0aWM7zfFjj5Sus4CM5EW9YbKu8g9XAC6Ng'
    b'3PpSVRmsuvSIA39YTahYpNSLSCIW06qogMkbbbaGwU6s1zTLePniJFXXVZcYYVL/ePry88tBUG54hv5CGW/rgn7ESPx+kn87HbvA'
    b'WsccoNtfyjZGF15e6I+tuycHL8ibnVkgOKh/7A+RWIOPaQ08fOCBFI+2oy9sj8Rj1Xd136nnhtGsBd5J1WTCOLj+gdqqAHkGDYQx'
    b'gaLa4TQ04z2IIbg9oeqNNXlRvcfozLOMlRNuQFZbY8OyPGQ5EKHp60tT9aUwGnYJIWygbPaSwMd+MqHknEFMJXBNS1ZYv8+87arm'
    b'Q67YNswLBvLRgr+AD8CKIHLKyo41T+iPvu14/gEM4XcJnm5rmjInYd07Eyoo25GZ7QwH7cgYERdsRTz4yxUbN/NoPJM9Wi56QOJC'
    b'mxdexuI7rTQvz6zh3RU68EkOsjot/xPCOi3opd4K7hACwdv73oNHcJDc8s74yxlUOvpAvGAdKOwI9aTEzsEN2WWdiTdlgo9C/SlJ'
    b'b51koEgKQ6W0FiQ1qRgFroswhNQ3fPB0QLW0bPf/aTgt9uLRaUHvfDcYYpPgNErYkhHwsRiBR7q+tf3NS6GHs3S78brwqlTKOBAC'
    b'WApnAjAeY38TuGES+vOgx64rtitRRXVJGH6yrKZixjZaGLozkTkI/c6z7qyEOat9x1EMwyxwHyf5sqFuElA2icn/ZrSjjjAAKPTL'
    b'Q9f07OEZzbjZNMKAuanU64fTnmkGmesiF0WguX53PK5w4G3bM0P/JlOT9lBo05TOE3xDT8cTlNV/ymWuWp6fkiNZVw3ekdAPAsP0'
    b'QtOzbBjaFeBYMLaJpaSo0tcnk6XuxAvCObSAig3/QmBtWVHwumWIdijwH1FAHvcbnHqJj5ErHmWJQ0fyuDO8ZTkXKdI1EP951Vxi'
    b'+SSWf9+Ksgpb5QoXuRSP+9DBO7aI0XYaBDFvt9paZ3j3y4P78LyfLOD5Anl43qHbwjgnKYzmlTbs3exUotmSBe1aZA780YLEnFlo'
    b'8UrpG+8+TIdquZCwEpWg+4gPmEzso9fRgdwjgqS2R9eNd91WSihLEjy4lLOUWS/c63J4Wg7zCS35hUo9RKf9g6UdOgR+i9I+4Sm0'
    b'pD85a7YHEu4Pob8/+Mc93kGEd+c7NQUObddUr8zJKCRF00B4Yxd5T1PGvFScCWmRKKO0gXqa8xIq6J31JmFFN1cH+usbA8f4wd+i'
    b'mtOiFWS/Wm66tiWOEwaBNLGk3CarBItr2rcs+xe/1FXT0VI22F9f2Ufe0AsDqYzNBXJ0Hye+XQnSrXcCRLXHHtT5HWoqwWIbuRl7'
    b'kZGLkEdu0/BFz9nj0Ldo4GikEUR30IhcSQNbNCwxTv5tEqE/klBfiSI4CeLVz4JgkF58NjenjiTI8Woae1Wet6yLHQyx93PhBR0q'
    b'n3wWqc+GiLCb//Wmb2o4IsRu/aIxYM/quRqVWwjAiwLXn8ZpK4BieRdfATZCCQZgiygUANId1WsG0LdJXGgU6Q0A4QrQJZCNRgqA'
    b'pJ7Q+xnYSWzE4rJ6b2i9Iii86bZxQdvOgW5XZLs4pjlIJ/uzQr4PDwMCUUDI6qcBDgERWBoYUwohwX7eDB+rjjzroZ8iHdvcp5BS'
    b'6q5iIClAWZVzZxzSvmlAixFvJH5+yqJr2+aAIcpZkERzdGJWdSMCQzVVcV+wiTeOcEasPLJAnOI8JiNRw+sZj6SHICynUsrMq6lQ'
    b'YIgb5kLvCNasGLpHL6RzK4a2DAIPqdAXIamd4o1oX8Wh3DANOzILzEgEct+0IFFdcWWBVYXiszglxqykScGymRM83z/57rUv8yrt'
    b'W+eNtxw+FbWp74RQsTeqHIVZlMBpWb9ydMEgV+0ru28DvaL5mMmSRHmUeYOZceBRks7jw2y6RVtpPeOQ4TxnwR2CzQqNPtxMksqq'
    b'FVbtmFFWfRNWaNo9X3EBoPSMZoPagU9O2J2rbTbdQ39VdVDcTcMrqg9kALSw7nk4IjsFy7uY9l11LULAQkanASD6pyEyM5bTvujM'
    b'12ryMZVsmHPI8dBuzBR1vpdWnea+zPOMN0yen2M1mRmw4DCfQN+lG1fGFN+Nfz+t/N7QKQYRxWDKnPRhkQOiccr+AkfoNO5o0he0'
    b'Eb8HHAzm7CUuk8fxI5zG1fDAEzDGP3hv7/tQYBk4n7tHfUC/VGW1/60qIb9ouxe/ZJ/ZLY7kcPQ/yiO57gzCTaYvmGlXV9VaNR1H'
    b'x1OURt7UH8r78JxWFybAHS9GDAvy78WjWEXJUOsHkyQ0231KrqZtuyQnVtfIiSHfjB6qx5GNu8y4f+gizWPIAN2trBzQ2GSaBX2p'
    b'OrmJTDkyXJ8Y4rxB8GfwE45k/x5TXDrp1txvgZDm+4Ym55qJmCXp94y/zXvoSgudddABRS1o/VvR07LJKnFTMr3NXRBE7YUWhQyL'
    b'9ExLyN9WLS3Dw/buStVV5BKV8gOtxCRgGLpyYAjpRm5m24yznCOvpKBvTcUuVQa1B85Y1QKvzLHJNdAqOutJogMdLK4JlgWLZQ3z'
    b'FjXsGKx9eK9t8WhbM6c2YvlGrCm2EtLicAZlFxVeu8v4Z5ZFVwbvDasZ7bb+fhjAQ1LtdsZSKovs4NLkdeiPRw81lb8vdJek4pw3'
    b'BtGPZBUdd0rWXWhqLL866TIp7i11sH0dy6EumQx1745i7WO7u1t3FAB25VBk9RChZnRgeX2OwoFrHSuIZwWtZ4Ij50Whjw7qTBlv'
    b'SBCxEza/Da1DOKwIpJVCJsjYmUomBx20ZeqyyZCc+2xC+RA9LScwBA0dcHZ9YcL7JOIY/ljHBL3z70VruIjW4VAyoSoegUT3sbT+'
    b'kGDh7OQm9GG37omiNZC6HhQm0VMgMN5I3XshFd2N04QF8OJIRObnX3FLOJEpLruzyrst3o3NR+Q9GYTU7fs3oeEUBh3tYiZ1VG0H'
    b'2SuLkor/DxBDE09sHCi8KdpQcDODFQ2wbFpUbd/oO8SCX3h3d3+cniSDq91lSnVzzPyQyCnrrxeWcbods/8oJmA7ObezblDXc2FM'
    b'AXU7am5McaRuTIcL05NyEbJuSa3KjT379eqdoNgib0aVSmqnNUOYYCRFT/ANFoStVmcmVbP3NyY8w8dSGIRtClc7k9Z/xdxyWnin'
    b'uSXWnEi7t26dl5fO4+2aLeR4RTNCb2tigXG06qx7auMAiNWCIwuCbEM2KgLJm27kYJ3rtOLq6xh/c/C4bThxTbZoSZrqPSb2xZJd'
    b'H4IVfepPCHlrUMlEnDke2B8TW4pvvtEW2lm+mJeOxTGcB/MantetYs7fwtUGGl//aAJelwbWkgVjwUBo2hY/bYTeohGOHlPBOOQm'
    b'GZGEdMxpLXdu8SMLfmB2Z1FkJshu7C9Vlu3uAXdo/aChYoLMYmI+ZZwXadvjKhftCaF/pQattCurgtQNy1nTgpGzPmUZOFm2YvVT'
    b'1ZPFf0X4uvLfJr6OlW28YhLAzr7asS4F568mgn96IWdd7q3dfwQBmVyb/Pzy5X9QSwMEFAAAAAgAAAAhXKzpeYerFQAAyDcAAA0A'
    b'AABwcm9kdWN0aW9uLmpztTtdcxtVlu/8iptO7VjCltzfkmJbKWDDhJqEoQgzLy5Xqq2+cje0WqK7pdhkUhXATAUSikARMKydCbVh'
    b'CTt58Ew+yFblaX/KPFrt/7Dn3Hu7+3ZLDrwsVVjq2+ece+75Pucqyy+T9KOH6dN99nHw+PjDxyS9uZ9+e9jEz+Nv90h6b//4qxvp'
    b'wR45/nIf1kh6Yz/d3Z/+dAshph/tTf/rYbp3P/32Npn+dDd9ekjS3XvHHx8c39mf3rzfJC8vv1Sr1clal1x9iRBlHFMSJ5HfS5SV'
    b'l2ChNwzjhIw8J6YxWSPrytGzG8d7d8j05t+P7+4pS0RJn/6c3tvFb9OPPz06/JCt/fIAmFY2VnIK7jhyEn8YIg1LVZeIbWV/LEuV'
    b'AAMnFDul33wJJ2OEn96Y/u1TmVyfOsk4on+gOxz2VSeKaHD5HToY0Yi9uqwh5kVn+/Ib4bu0h3tffiuicQzvZt9cGlHq4vJrO72A'
    b'Xn7HH9A5211wNmnAN5weHk7/BsrYezD9gh0+fbI/vXU9V9edO9N7P85Z/+vnGbys0KPDXXm7wdClwZvOgAniKnGTM0Q5+udheu8O'
    b'6vPhY8CP+rA2vbs//fz+8RcPp/dupJ/dP/7sGbwZBCN4dfHCWwq5VpCMR4GfFCQjJ3SHAyRx8wEazN1dsCBAjnfihA5AUz3c8tHu'
    b'8V+f4GqCyuv71IXV9NmT4+++LhH3B6OC9IA6IYAdf/Hp0S/3jg6/Qpao67PF9P6X6Z3v+GISUTp7rsAPqRMhKFjp3p3j728d/XKd'
    b'bQa7LS+TdzwK4pn44RYZBU5CQ+LHJBmSBNYjf8tLyLDPHvr+NnUFTJOhxb2IXgFVUjcmYAh+SPrRcMCAA9pPmoX4nZ4HbMBpFlbj'
    b'yRbpBU4crylB2BBvFDLx6ZVXh9trikpU0jJVoluqQqJhQNcUf7ClECfynUaA9rKmHO89O/78+RJBFX34cPqfD5YI9yJYYo5y9OTh'
    b'9Mfn5Ogfh+mj27lHPyYgFXDd6WdfC/NJd/8BWEfPDsH9Hkx/BoD/fpDePECL6i6QRTgAAZZd2o+7qyMnSWgE4nEZ571oGMeek/Q8'
    b'hVzx3cRbU1oK8SiKjH0V8H8K/QTOCmEgujRyevSP4Z9imr99B+wm7g+jwZoSDRMQbc3U6wrbzCOw0UUQxwSIgcEM3wNRnDZ6lm4b'
    b'2UJD7Kw1TWW5u7osqM4wi5qiYc6oZhec4vcXstpd7fkR+DDpgXY0hfR22Ee0pjTbClhFECBbptkBhZV44Jb3+8hxfRomOSsJpYFC'
    b'tnVQtUJ2dCTWXY2T4Yjgn0ZvGAyB9mnLtmmrgxTZu2G/H1Ngt2mYShnQsGBrawZQq4DpmmEYLuOwzNhJjA5okMzlTOu0Oy33Vzds'
    b'G32r58zdcJlZVGFgEQTN3IhMtVAOcwIu4nEU1E7nqqwD3QJ/S8CEQ3Sl3FZMy+rZ5oytyOZl6ERrd8631Db7amme3bJzDNcBC48i'
    b'BzRukBYeJUfUrDaxtD8bmtcw2xdNtUPszp+NttcwrItWxySa3ZpYlmfpiJXxd7rXcnVXL1jkDPeHYdKI/Q9gQdPEY98Z+AHsG4N/'
    b'NMAg/T6wndDthIAVtiywHODJVLo8FKwu46sCAFTNIEw4LI8MVQjb0hiErttKlwcIAikIYkIGubzF/pelnEu2ozuW48x6oZUvocrf'
    b'Hfoh+vU4dGWZm22QuepZqh00WiDz85b1gexIbe5IObxlE61jeWZHm3TOW3YBq1twzs0SbEcjumpONN3T7cBsaPoA3AMiKigElyaw'
    b'UqAbhsnQZw0pNzZ01lI8AmqaantWa9JSz1vmB6XdzQ7RtLbXmZi61+iU37UsQDQnDdvT9Ul70NBNsJiJxZhi3sucAEMMsogxRusU'
    b'AaulF05hQNiJUMnMt2QNFdZpqMRWPVsNGrpGTGOiWV5Da8HxC1FXzlgybkMjdtuzrKCh2cTQEbcQu61vdhzgbQgx0k+A06bdLqPr'
    b'LWK1PduC4zVsSbkO7YFHzpX4aY0azPVzG2vZbbdjy7IHiYAaLU+ztYlun4fHsoj1tgbvNU9rBzrYjOHBidvIO0iBPTe0dgWjg+uq'
    b'1wk0YHkCBgmfNtNdflrV6XV6M6KWkzirA8qMgokbLU+zLOlAnf4m/Fd1GlNmaKAho+AgnYZuDGyiG/8v3ySm2kbP2XSrTBnoyVJM'
    b'PdHQ9BYKsO21IEcXAmHFkDI3KGdWh9mlPk8WczYxwJrBA0CdxqR1Hp4K7ViG7bSskk4Ns0U6KHttYp2Hhw8G4AuG9Fwg05bZVk/Y'
    b'09RIRwVTm7TRbuzf4jaGBeFMVT0D/E0PGpAgwEyDNmlhPGoYhrSzbtstvYIMxq0ang42K3A7DLflNfTWzPZF+VVNhYUaeK1aCr2q'
    b'mXEIIgGWICIYQcNuQGjQrQA+JcO3Wp22UY5vqp3xaNnI1qTRCRpmow3YBoTbX2NTomSAksBTIRRidNF/i3hNDK86MG9NNBUTLWoW'
    b'AlvxLPPutq05Tvtr4d3sqKSjM7VrXO2lTITn1zQ4f6BppD0xNAgYYCdcQyc6idHWMS8E7YZFMMzoJiY+u9FuoFkV+uo5E4in+SHa'
    b'OrV7muSrDlRUrnWCvbaBNdv2QJ0YJQ3P6AS62gDBaBYI+TwYOvCKAoSCRcqhpm61ba1EM0tEZqvNExHWUMJDddWSqjOVJyJNlXOq'
    b'xavMrSKAtlptXT6GtWnPxkGtXGib7Y4otVsmK7YxbcgAdkubA4BFi6QusPaWia4/v6SzZelvYr1b0jbkAq0N6tI8dA9tAKqHbiR7'
    b'LERoWi2rP6sWyRF92oMYiAGetXcNzGFoQlZDJwYoqWGc71wwiBQhOibo2pSk1mv3W9SaLbnKusPzF9Wm6mquWparrQqpabyH0ati'
    b'zd631LnvDdPmAB2LvcearwxhdloCwpYhWDkJzW93gXXeAcWpxDhMlkgv2YbOOBwHwRJxeok/wUa57wQxXcJ2ewdb83wh8Qc0EuAr'
    b'gg4bJsFaQ4P30EUG8F0FWgGNkph/D6HFdILXcEO+4MfxmErPYPTDCY2gw8+36jvjIMke872GQz6wWd9YIusb8Kc3juIhsrQOZNQN'
    b'Tipy8yN5PrRF0Q4CwEs/dP0en0fBE+P8XOjGGRMDxw/5edViGrJFkY2YBuCYuFOXS675/phGO5fEci17Xy8QR2NEzN8skYkTjCmf'
    b'zSHVAqeJNf9r0HhQJhAGtyKGJP1xyGZawEEyHtXqbK5HOA8A6w574wGgNYHguYDi11d33nBryigaumOGyboBhTFGiN8ntVMc+S9/'
    b'ESdxnQQEkTQj6rg7dZBDMo7ClWKbMgBsqiTRmCoyhB+GNDr/zsULbMri+hPJ/7YiHzuQ8mKcOFvolEC5wfSwpvhuQOfDNTzYmL+C'
    b'tnfkhKWwPcJDQhslzVTI//5C3v69Qd4+D1YP8N1VTxcAZHrwPD14troMK9AKI8WZHZNxnE1/xFN31QdoX+zOuM5Bu9Nb14+eHWY7'
    b'cZrsbxYZSD6DWpyRDjtgXJ4wCU6PHj1J7+Fs9sHRIz4SEpPb5sAZ1WqhMwA/8ZlBLVQZo6M1ZWHRX1zIWV9YRITFBcHnQr2JHWJN'
    b'Ueq4Vma3yiQYNAS+AOWwOU4SsMZkZwTS4Q9yHB9F/sCJdpScFYEqJMdO6fmuS6E3ZVbU/dc3TwVL5Ojw+vSL79hI/O6Xq8uc+glb'
    b'ZvQhZhHXj53NgLrd9IfD9H/2cAx3fGeP6eQ30YCKmcpUHt8A3OPvvi7Q5yp1YdWJfZdKpx+OE/B6QRgeesNBNmeomhkcmAaZYXtG'
    b'9/iTz/nMF6eA08+fkXTvRvrsB7BTo2p19P25JlemD2eCAFo6Izx3/3X9awE+KlQ0jiKcDKX//DvJhhGMPknvgxpGVdI9dHka5Q4J'
    b'sT3oph8fpB8Bxo094IqtrG7mO7C80FVBnhKzGSa/DsjPO4PMM0kJe96B2ZS94Yf9oVIRGHvTzYTF6EvCTBII+XE331jswFQ7R+Ux'
    b'v2IoSdpxY65ELr3po10CRwHfPTr8iiuwIkDPgXiJ7rSwWLqLkBzbr691F2QxSf5blRBLGLm/MxVvVmQwDv2kiAiZKErT8CRyetVZ'
    b'OHbE2LHO8Vup4SbQF2i6WarnIE6xvJPXdJkp4C4ZJ8uiKhFing1J8JrL+wXBSaR4yZfSJ/tHvzwnwiTBkKc/HBSOlL22jw73X+RB'
    b'gm7hQmJhjlGMJDQII71gyO6lupVLPTCLuw9TvKzbY7cA7OovvfvJ9OYNdnmXHjxOP/6QHD15eHS4m357G4FK3oEXB9Mfrk9/xOsH'
    b'HuuO/yOD5BdsM5Ak/f4w3b0n7hOP7/wsdmOOLTMe+ANfChjskXCd42AdS0c8LVYuynolvG8o9abjuucmEEcugJgolAM1pRf4vfeU'
    b'JcIvJLNq8iwZOeOYwuIZtlar1+dRhsD+Yqo+BiF4Reeis5j+YgIMRCDnddQs+MSP/U0/gOYQ/XaL5ge6yqqpHJOLqp6dDgo4QfsK'
    b'lJ3DK3MojyD1AxZSZEgM/lq56kuGI7y+jPLKD/fkdfipNV7l1kGJ1IkQDHIOfym2rhbsZeJMADlhaSuOXCn/V6RSf6Uo9VekUn+l'
    b'WuqvVEp9Tnim3F+plPvlKn6lVMWvVGv+ldnKHXiHhaQ2T6CUV9rbSS2EP7JUeV1czyrteQXzKcRpRuOweBj5IxbpyoUzbwG4weA5'
    b'TmGfBTjwwdCZ7iRauJ5RKl5mK4Imb9XgBX/O27VXoS2iTsgO1OSrEveCieykZKaLWhHrgrem78bN/jA6BzVrrea7S7zEZFjrb44H'
    b'm2AhGegIlLjub9Q3mqNx7NWuAjSB9JB4ZyqAbBEhr2XeTqRuTLr/ZynwPbqDWwrHgUr+8qVzb17649tNAQj8was3Qpdu1/oI2W8y'
    b'FJAbfBY7QDEmhQRWB2zgBXZ+Ib+e8cffSRriKydQyqoGJFbLrstzWrAwhtBUoibW6osK1lYYuKFFURZrxUU+Q2ePOSJ7ApT06df4'
    b'+4uq4GQlbWdaAj4X1udl/Y2FpRcIdB1IbJxtIgLuDik4342bsrMZ8+6U2YEkf3zO7KMZ0HALkj0qQs0JlAMzyysYmHm8BIqC9Grm'
    b'u9xsxWoXKVXEL0jgzy4OHmMihKyWHlyv/Ibm29vp7j7ImP0EZZ2T2wBhYhpmOfL4zr5Ik9B4EBXKATkX8+TMUys2Jp/9iPDHt27j'
    b'7xt+ujWTTwv1iLDKH68RqOsoDyPCYX/3uyy0FsliNk55wyuXsDfM47P45QeugdCYUJt5Jy12Yw95v57Fa/4J8oXcy9tsSL2Xkgg4'
    b'qLF387Hz8J+BCqbnAbMwX4CycF6XJwSlcckrQSB7E3SraBC5OeNC1tlmQQvXmqxYQW/JD4WW5uOxRBODJ1MU2Y4kuDqnAvy+kgCf'
    b'0NzRmsJK2wwbTApBQJxcbQwe0gukq5NQMj3X5cDPGnkM+5kQUefISHeNKSE9eI4Gdu9O+tN1ZJmnP/ZCKgEVUSHxqklBcHiXfv8Y'
    b'f6GFB+VtmjhuJUSx2QQ4CWOlxFwvCTIDmlPHZbkmKA11CjYWTu7kP/kh6+Tl8y3gKYqzvwC/mASgGL55jP7LZwJI4zchlkYIcyvW'
    b'vDDM+v3MllZV1JKoa9bySmJuVSrhnuK6w3pACGnWmUU1khVahWtLNQYE/HIJUdYn4wtjnvAw9pwF6TIor8ckWL4wHzim7yMkPzYY'
    b'2WllsbRDc+S4wGyU1IwlRVXqktnJdXezmH7U86AgJiAgJFHPnSU1/q3Zd3y2HX4yUx6BZ3PqbFwyj1U+wthQlk4m9/orb1xg5N56'
    b'5dIlTg7aYWXuyYUDl+gpWbt173Z6Yw+SB/46ykkuwWua7RXjAyZyyOAghvT+9QpcXvN4wLE3DFzGx9zpSj6WnZfRKxGQO+8kl+bZ'
    b'ZuRcYXlbLlKK5F+aCmD2n0BhyQpqtHNen0Hcfh0qZwhqkzocXxRtk2YyfB1/cFfT63X4fmHYAxMSZqG8N2z84e0Z2eb5iUKkD3uo'
    b'dFG1s4qODc6jnOM6BFXoAOLcBTL0IaRpaOpcNnLnlKDWCKB0qlU4riAGwyuAc9FJvObAD2vNZjMjVcdbgC0vf+tsl95mZPB+AUiF'
    b'kKCkxqS0x2gIbhzLrLF5zWSJvFvSlPDoWRFDBJizh/B6zFsQNzISfEus+PXFmt3It+Ql1uK79Zd1c6UCvcOkDmftMnmcJbraqE0a'
    b'8L3+stZaruE79gTK07Qqdm+APBX8gTtwZ7oIjMlsY9QtkAX3gL24DV6hLO7k5qPVF2uwDtEUaCA9r6nxDJ2L/VqpTCystzQn2lio'
    b'V7K2qyxxbYiREckL1nIiBrkP4plsJyxzo3QrkpkrFzCqiiFXLmcUnmFwhPPzYyIN/FhJefToOeSe+7CM4xgIJlig8kpxejuvFFcE'
    b'ZVbO4DgAZwM1nMHQwSjZwepDJAJhD1VwXpGUMCS4iEIi6tHXPD9wIcKhtc+4YjmoIJ58mdSLoC2g4j4JhO1PpOYDYEuFGJ+BsgCq'
    b'kEUIyXk0hhd5fGcjbwzxJTqJnwSMhoiMb/w72A+4jDsTVF7AHpuHKuDmEFEgjCYvAN1EMNaLvogeVBIFn7B31QSKHBk1w5kMmSEK'
    b'birI0Qm5KsNizFU3FCaV9TIRb6c3SqJ0RiMaujVgd0nsvMSgcmNiYJmPzOk45BS2Lc9FtsF/VSxw8IuWFSlZcbFdz4Y6bHW7y8qo'
    b'7dWmqmpwzG0IBue2R5DTw8R3AggJcOTtPEIYcxjpecNhTN/iF5iV9gfkzC9kedUFO0kDpn8jJpudGLCvBtuociTYiobjUda/rnM6'
    b'G1nDejYjDHGxwb/KuLzHFaiM0Ib8OnYGI2bGCLDOx1MCbHERuJJa4xIeZENAmm3Kxd1tvM4JgzuU0VgdVMJ8K6Ko8Zo8RlpC+tkc'
    b'EGu5xUUxN+LzusW1LN9zgswwc2WK+RsEQfdMzkY23BEL7IFts0RYVXRGUGIPeIfvB2ck4kskPMMLzWt8mywsjcPY8/uJqLCkoFyO'
    b'yZDW7HqONBqWhnS85ZTMAY7LmzhpJslFUDY3nJqxfydSGrGeyg1MHml213jJyaeXZ0kbDMaoF6O1bIzJMuTc2ScP6Flnrs5p/Hse'
    b'dcfAjUuhnTh5OCv9eGFEI+a8WB6EwytwjkXCsMtDYMig2Yy4VqpXqlPiXAZZ14fNjRhewNeZiffVYuZdzltSBw6hQ1xec102NFYM'
    b'lV19RVbGSj7EzYYoV/mpUbFyD5VvVohO/POkdQa/kVUGS1ykc/ozdg0ha784bTa5rZwal/IpTqlty8cmRZmUS2FVrZeOOL8fzM9R'
    b'DLaRgbmHmpl9VztPftUiHW0u1zKZvEzWVPlHMo1ZO8tHQYVxzt4aVI5X5i+/xJnLI5O/cGyZ28ptwa9dOpQuHAqtzGOsCKkX+L8Z'
    b'ulpcGEDQulZH2P8DUEsDBBQAAAAIAAAAIVzWqE3HhRUAAKhMAAAKAAAAc3R5bGVzLmNzc61cWY/rOHZ+r1+hXKMwVQ3LLVG7jR5k'
    b'kAGCPGQwwADBBI1+oCSqrLm25UhyLS3ov+dwk0iKXm4mL/daEsVzSJ7lO4tq2zZNPzw5TtEcmtbtij05ku2hftv3O9c94zNpt6sK'
    b'VVEVwHV9+r5d+QnKEL3qLnl/INtVmEZFFMGNQ32CyzIsyzKFy+OlJ+V2RVJCCN4BDdctvvBpu4oj4hUhjHhrCYFrH0VlmMF1Vbd0'
    b'Ai8Og5KRP5EDPPb80i/oBFVz6t0KH+vD1/Y/Tj1p19/+2pKenErcls5/4bbG+YF8W88319/+Ex/eLifn35t+Xxff1t/+dD4fiPO3'
    b'P4s7zl9I8239J3jzsO7wqXM70tbVRKz7OvV70tXd9tScyI7t0vYdty9sM153OS6+v7XN5VSKu2zLXnfs5Q9C93Ebed7uaXz6acib'
    b'T7erf69Pb9u8aUvSunBnzJvyazji9q0+bb3dsT65H3XZ77co9c7w9NL3zWndkQMp+nV9Ol/6gU6+rU974LQ3BuChby7F3sVFXzen'
    b'7RGf6vPlgOnF+CSGYjF4cIDD/Hvduz0+u3vglZ27yxfZt7AbZ9ySU+8IIgN/IijvikvbweW5qelRjNh43JPP3i1J0bSMPNvA8enX'
    b'fV2W5PTbUNbd+YC/2O1/qY/npu3xSS5nC0/pUZaC1el6aM64qPuv7SZMJQOnpnfx4dB8kHJ82lZNcenc97qrYfzQXHomlcH50+ma'
    b'Q106K4SSsshnkjsxxm2qqiM9HTru/fUerffB+ryu6rdLS6YDGp82Xd2TPcHloBz+qqqq3XSosITj1p9IcsmgNF7F6/XpBMK7qVp8'
    b'JAM/bjj4Fx95cObrAh+KF9/znh3XyeLz5+vrjpMHmWOrwZe+UWcaqNTsubQlwP9Obm51IJ87DMcKr/bk2G0LQs9q949L19fVFxw1'
    b'XIIwwUEXxM1J/wEKuXvD522AYBueNh+wJKD9fTouzoHLJqbjfBhno/Cxh0uXzQsH9NHiM9cJkH+yRfSlA+lhIBtCNcL1NzpJpz6+'
    b'ib0JUhgv1sd+N/k/QCrAXvRbugRcn8b5vXxQ1ZTZmFflcde3zeltUDU09ei5HmGaE34fLJsHUlht4UXSF3u2bMR5Fa842Lo/yqlE'
    b'nn2bzIMQtykJOPjdGZcl3RzPCeGKL2sVxXEYkd25gfOnitUSquDvRDM6CfKUDffp65YjYUrOZ2GTOxs/7tR1/UptqguKRu3AL2f8'
    b'Rn4Tu7vySJgF2TiP3W5xBcwPci3fvs084hxUAfzBTiiHNx0nMKbqkR/HSViBcFQ9DGrZGI/zWTXtcduBcpC/v3ivKu/TY2eDOofg'
    b'jtxZg2R1Ma//qi5o37yz9fD1Jn7uh+MGHrlgUzuy3hxg190SHCgX02SWUvpTmIMWl/WlAwl43hlCkh+a4vvShQiJfRLmQZGiNHrf'
    b'j5v3mny41ACBZNiElQsY+L8H1Bx5ipRR1XI8B0VMttlLn/11CoqsZpN08iVwaPCqSiBVeVVA48gzTcDGQ+Q4U3bg/mkQS/cpo3yb'
    b'fUNkcJQnGE5cGu2BqrqbtwR/334n5EydA1j0YWamOODj+SUA2VsHm+z9Yx3Bkl8XFmnjAVI57thZSTY2CElj3Ddnds4LS7JHC1oI'
    b'mF4joIRiO6WIUtIUOPVMyhFMHShT+4nFjG68cMFzEFF9aEoCnj7v9BNlxt7YURKTgqSTXIQLYQZBGecJHQEPFEkNQkWuYMmOH0+T'
    b'gD4bqqGTV5CHKkCBsdVJ4E0W0YuDKFXXKFjiqn9uSdeR8pe+vYD5Mr32EtNRmLbHZfMBdpd6cVgLwIY4SAPfL4R8ts2hu6sa9L5L'
    b'De2WWVu61alq1aUkScSQTopHp3cOOCeH9eZI+rYuXIHwNh3I04GIy6adhhVg9phZ4DeWp5zaXdCMOD1TX6+qtNThwLvH7yDO3IqG'
    b'duZZzP6O6jvYIsaGLi0J3SQx+Q08voSxBmBV3TMDFZN0qnKv7s4Rf4rfFJyZ7nWpiGih00jbL7GImQTFbuP0/I9SrbiQMJcokN//'
    b'XGrSuwLPb85tDWO+3LynFxgGv9lUcumTVIiRUCUN5m2wH9gdfVTOk6ENg1XuUA0ehZcVnAmNTqKsTItRXZqmuH4SloGMxxipnT4B'
    b'H6BNIAkp06AwjsIKuKRPqF+dtOatrcsd/ccFXYE7gJxg5svx1FGkDpLwgqifXAfx86sj7nhrv4LYT9lz5KeLTWcbR+lVELJseThk'
    b'iyMh9n3d1XAEPHziv+SSV5VXpVW0BIHKWkAjqkY3A8wglRBlFxLzwYqugVApGdRlOcyg/w5TluRz66v8UsHALaAWWB68+OL7Xkne'
    b'1jRPkKME/veQ71evTPCPoBy9a7FPV3BFaoKG+IqNWuUZCcoEiEyYbLGlNPlgWHduYJxVFBIfkzQY580r8Jnu0WBouSBXEOKVqYoE'
    b'fGaXNhD7NrCRl9MN4JSDpaa7xgMoX67xnTor+P90OUIAXWzBj0Ho3tLrznDoXiZIbxE3k3Z8r/GjBT5aEmWR/TDRC41e1tEmAfyS'
    b'pBS/3AFyYPsSavvEZmFUpWWhMfNHhu1YIiPwPCZdDmNDvhN7SZH4o8p//mOsB5HVKC+AVhR7GpnuCHhxMAydPPa4zAoiV9L1uF+6'
    b'WZ/SNTy/fN0rgyI1JHicJ5NLXNClvlF1Azz67M6kqI/kNCxDwaXdUK0SzTLcMkFUlfFhVmlyONTnjjjAIVfO9Qp5QYAqx3sGBfd9'
    b'4pdOhOhvD4Ik7GTeM1X4/HAhYIBBF5aBYH2iyRbVZbhgqd/Iwp6ssirPce4HFIut1bQUXL+uzeEZtz43X1KJclmhakT/gV3uvl9h'
    b'hM+szLVeeSC7fvDMf2TRs/r0VTkhEW+ulRs5gbiT3A6WmV3h6JsDxHAKghS/wsJIxV+vMg+TLE89jQFBT7zDpMjyCg+8KZ3RZF6+'
    b'ymNy27viSagJJ0vjLJem4Chp1WL4TVfsBv6zTAAsEz27qj4AN+Cg8RcL2iFmd+oTCHNPfzHwhDv4vYlfnZyxdAL4/7LJEHXNn7Bd'
    b'EBq7NFKAoJ+G2kp2oW1AC8lLBgf96ojZN16gHqVT1W/SN1xNb7Boh29H4Jn5uBtYXDqztCiKQLUT3tKWbTw/YuGyhTNhSKht5kj6'
    b'D//WXNqatM5fyMcf1sfm1DA/sZjTV6x2UqEypvMXIDhgXhlmWG9YDrpbbyCa6vfgJtsSID/uiz2EMezi3DblBQ4tb5uPbpKbByMA'
    b'AysJQ6dyMEy4hDoNRHErRWKaL2bxqRjPYqK7aON+qkTyoszqnIc7WQ9qw3XXHUUqpzzVokdMzHd0+5ZWWzybV9fHyzBCpzoNWoLA'
    b'61DEW3JrLkYIR4iiPPL0pEFZhZUttJfnlckIQ0AX6igdb14+5RQE15KmFESRF8UhOOszOC7QVnyCEyoJGIXDD8B2b40ABABOl6gd'
    b'UaDAkTvLiEVs8zCw9MlRuBKgeZMw9rQcMShWbA4/Dhh85bYj4AbwHJdIFaNCSzeBTQBQ+Ku59Nuq/iTlAhcolJx+P5igSx5FHiMQ'
    b'Kiv602egEgvzSBRgoQGMtF3vFvv6UA6sgMOEZUutsTTZ6fM0cQHAQN0DMwG00PxVmQJML3S5qaoA5OYRDKPLVmgBMbfi09B7AGdL'
    b'UcuCMkDaQqULXYt7OW4f8+IC6Tg0dges7omNFHFe27zR9JRuCcuQFGU1xVuur3FizWpp0S9oCglTNdZhTFDqDs9pySEyuZ0HKYr1'
    b'9YpgnYEhl90XEbQsqinnGkVpEOfjbSYfKhBQqxhO3nMGPNGcXI+syXUtrveSMKLHB579u9BiYYYEgFbmMLCQ6p3+78GzbjNmNhw9'
    b'g8uMDXsKRhDrdvq2S7KlG+d5fcVUp7EXyVQjy8VyTCDZooSd2ixg8drEjDVlBcLIFBckzsMpIz6d2fi04pJAKTxinFtyJrgHW7zW'
    b'cimvU3p6zr0FmWcQAO4Fe5nBHpibsCxNUAGva2/zfShJxfKV6uqiOApKoEXLyeDzuVfQ18PPwXL60odGdM9EkWRUtck2j54BueXH'
    b'Yum15uxToFxRqrNTY5kS6YeVVLyaCPwhmGb6Bj1LAqKlrPNuEt6rAGpanAVC1ERpewb4QCHN5O2+UZ/MGpjsadMXxTcqLAh8kyLp'
    b'P+6TLLm90eIvVLJhkKYxBh5hh8qag0sOC34I1aiigEKasEHZszj92Ig2uh63/WhF8gZ416D9jLxpOwVNC9KdNcoR9+sOzI7S8qSG'
    b'Ax3kL/ImlumvVTsWy7tirilDoZVxRxZY5qkXCfosOmtl/eC+4lyFwxQIJoa9AkXIqoQaN5iHKJv5gOk0LedyR2TB10FiBxgRlxI/'
    b'ayBXe2J4LKUYeKvRRS5TDornCE3cSVQeQNpkiw0rQu/+KdsotIECLmMglWpWRBEPuXdxIokVZ/Stsubwvis2FW4J3qKf/Z9pBtMR'
    b'/6EdLihjE/6KExQVtiRHqMQ/bKFGF5VGFmyATtf/GemY1nsE05oWc1zSEFlPSzRLze+ZdvK5rA9IzUIq+XCUx5Gem+cIg1o70Ccl'
    b'AQiYpvj+tZNhun7QU5wtjSGzSstUvqiOLJMFOzU5IJkjPrh22qAouZHHlJVVxFIcKrVfS9xjF7alaI7klwqiy9+G5atVlfuZr/Pp'
    b'7JG2g/o7PC9Aj8wRPQExrR+9f6xDmpP8mRb4HdHVaDQtKvltS48COS4i6jd8eSOWtPAVmBR6URCaMEmN1ENuodnJsLkVwMgd6dSm'
    b'oSNx+0YorTtMRZyNH3YGednfKOjlV3OI9NRZ2lBJlPLfqmGNKh98+5zpY7+oSfj7i0u3n6JhW0vNbRBu1KI0CyZzeUGR5uUoZ5dV'
    b'GClGqMqr6CEIM3vpyQ/7DFLOD5yz8F6XGlw52Lz+i9UVyGAwastamWkqfWJpnRMlflgJF8rGsTyvLhMW8+fF1u49/az8yiemNM4Z'
    b'Ps4Ca/CakYnRSEHDqhV/fsTnYUJkzOhPu8drZ6Ho5KODqRG6niyTDYBGxkP0b0KAIoREtu9N08J2P1KHfTgtidlOSSyjMMHaDPUw'
    b'cBQ8MJjUDQsgxqHBA81bCpVIWZsAjCxrqReGV1UIeCa0AHuCCCaB1h8USTRkxiWjTud+7iPAcRbpjJAMJCqbWN7XvcS1x7rr5G/Q'
    b's1zvpdUc1NUmHz0tp1KRWu4jnricaconiR+UKB91DiY/Qfcd/IJ/LX2v0prTUzOVKd6wBvdKGsaM34WIx3PgHxsGFeWpF0fLNMxo'
    b'I3+luWspGLhMEOvH4EUeAU2tEYVRYZWeKp3ahkZtEtkQY+vTvdJ8sOiOQT8G9o0t410qNxKUXHgsTOtlYbORMonUPrgySqwLvxeE'
    b'+3mIA3yroYYNeHTuqQl7lSeVX5S0+0OGVfcjxPu9qxZ7/7SICQ0rC2jXctSj6EZacsWKoHo7lRq7+YatZfHMivHww0UJRMOydYgW'
    b'vURKrzmb+bxv+sYC7FSjFXsm+KEOtbLZ4YhkJDTENrGkMFTqSl++7tqpOwQnKMsLrKdO4yux+34NNOikHqm1Zqw0SlO4SjsQ7esK'
    b'M9MVirlBUC+HvptOM2CAQnumB72I+VGJrLQ2lLmUKixQMDfkyF3kZgqfvj4A0hKdix8QksTM+IX0BoU0051piM2miWNmkZfVfJlG'
    b'j1WOfV3KA3Mbr0eOi7hzUeDKcfkGNhh0ZS1+n3E3nwuyYoJwEaurhCxOmXddzrSkZUrzIPb1WlRVkLgsRpUZGeCiKA+NgieqPBKP'
    b'Gs6eWGcAuWoaWu/4f6g9R8rnH0XixYG5BVqzni8a9iQHDp6WEURBUOpuJ/NGOUwUeMxPt2C5pKUyMm4ODS7ZWi/zOSWeQOT02woW'
    b'm9Nvsl7kp16vAz7VRz5Ttwd1oCOcDQr4pxo01FaaTbQ3ma1R3haDXPaRl7OJUOcUl7wuYLN+B3j0skFovUnWG7T2IaL71+/ki31D'
    b'0TkT3aFqm6PyFZktJPzvl5BGhGBo5ThfGca+Y9Mn19gyKPjR7f6STZZdJXW1HQXIH0lZ45cZlPsRBf+vg/55iMzCsV4DKpNzp6va'
    b'EEYtiTLpVGvJQj7nlW/W1A/VQtoYOH08MzCpZR50+oRMsaeMk/nzNSni1tL+vUzfJlFMok8/mlTqHnN9zVIEpHlxtRLE+EDqJvHu'
    b'iUm31MyUkqa/y6HWbuBLDm0bHqdsw5+cR7Yc8S23fgboPRBjKvEfXbmnnJUyUyjrV6lueDP1cBVQgLI5aqC/R1iMlAoFNjye2Y5s'
    b'NUHEI0P5+Z2Zk79iHW2dqjE5Kh91DbZqM12CTa2YRFBvbxZY9BbmcfqWyujoknmCvT8oPUG6gwuQ9q0Nk9H5E4XA+iGOfEqDauPU'
    b'fKOA4fHVTZ+00OmVbioJsJH6YYKA19rHibALsVgR0il62qvLZiVkcKTnGkLl+OTnr771Kwl9UVqZZbkHdM02S+jHbBW3FNqnLK3D'
    b'cIHVdZiSXbcj3C7e6jSfk4kcronvQtT2eYsoCUlVWtAlotNPM5uajpeN4WxG5g4srdfceIf6w7mVWzw3X140VPta07NtJaI2drU1'
    b'2lf7U7Xz405Oaz6dSi+B6C/102eZw/M90WrqRs+jtcdTNLWiObmcneev5h40sjSgndlPNRYXXZt8UGZpwbX0D9MFZRpvy8bdVib9'
    b'x+X7bPEpF5wrjZ63mjvX1rT0skEnm3vNZBunKt9IMKD3Vi4SmVqbpDQ1NjNkmp97DZMWG6Q3UBpjpV7pOfMw0vJFmVJAEQjZudW7'
    b'yONfC1qRFXLZXDl/QHk9lpOEuYPyxustSKEBgoyv3G665iA2fPNobctJ9C4nLVKO+dFfb364njCHCBRsaAdRyVRmVBhXKo4QPRSP'
    b'AA4FsiGts2YClMmyNml+GLvTzbxZINSzCvo5TVWiwRRgXtATgzMlx8mVVFm3VraxNJtpRR1Tw5SH2od7w3UEweCe6mzFgT7auLGw'
    b'6mY/iQRJ1xo21O8njZQcsr62XBIfN3ciGDxN3RhTUAPr0zLUOmqSWpdeS0LfwWdT8lEpShn3aEXJAEkLm6eWfeaxQTQ/vFc2ELPP'
    b'WHjuXhC1Am64taynXbVAg5TqvpLLVJ235+kPdfdt9N6oo1laedleciOl52s+z9r/PPc7WzuxVZmdu6FVL+LbpFHpHjc6w/leipyR'
    b'AYommyL+RENg9hJOAyz5OqN9UY0SxydLEBokIYv65/BK5WYTacH7jfDUY+Hprc+ZPeOvWUgUawmYMmukY98mGShEC9Txz6Aa7wF1'
    b'1nCtzWfdAd4q8FjAFO8hIKOYq2uaON6zwpNQgPeqYCrQIdgf2gPUiLoDvXwdflr/NBmQnyTcnPN1+t92Uts+jCddARJycHOyx+91'
    b'07I6vfJHocan/wVQSwECFAAUAAAACAAAACFcAAAAAAIAAAAAAAAACQAAAAAAAAAAAAAAgAEAAAAALm5vamVreWxsUEsBAhQAFAAA'
    b'AAgAAAAhXDc0emTsBQAAkxAAAAwAAAAAAAAAAAAAAIABKQAAAGFuYWx5c2lzLmNzc1BLAQIUABQAAAAIAAAAIVwxzG6kwg8AAHkk'
    b'AAALAAAAAAAAAAAAAACAAT8GAABhbmFseXNpcy5qc1BLAQIUABQAAAAIAAAAIVxX+iPVPhkAAHtSAAAGAAAAAAAAAAAAAACAASoW'
    b'AABhcHAuanNQSwECFAAUAAAACAAAACFcvbYAeJlkAAD4ZAAAFAAAAAAAAAAAAAAAgAGMLwAAYXNzZXRzL3Nlb3VsdGVjaC5wbmdQ'
    b'SwECFAAUAAAACAAAACFcP+3gs5sJAAAwHAAACgAAAAAAAAAAAAAAgAFXlAAAaW5kZXguaHRtbFBLAQIUABQAAAAIAAAAIVxfh1+0'
    b'mQQAAFYKAAAMAAAAAAAAAAAAAACAARqeAABpbmZlcmVuY2UuanNQSwECFAAUAAAACAAAACFcbgm6+5wKAACHJAAACAAAAAAAAAAA'
    b'AAAAgAHdogAAbGluZS5jc3NQSwECFAAUAAAACAAAACFcrOl5h6sVAADINwAADQAAAAAAAAAAAAAAgAGfrQAAcHJvZHVjdGlvbi5q'
    b'c1BLAQIUABQAAAAIAAAAIVzWqE3HhRUAAKhMAAAKAAAAAAAAAAAAAACAAXXDAABzdHlsZXMuY3NzUEsFBgAAAAAKAAoAOwIAACLZ'
    b'AAAAAA=='
)

if __name__ == "__main__":
    main()
