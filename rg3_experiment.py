"""RG3 우측 몰딩 외관 불량 예측. 센서 36종·이미지 6종을 학습해 발표 HTML을 만든다.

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

    page = re.sub(r"""<script\b[^>]*?\bsrc=["'](?P<path>[^"'?#]+)["'][^>]*>\s*</script>""", collect_script, page, flags=re.I)
    def stylesheet(match):
        css = (site / match["path"]).read_text(encoding="utf-8")
        return "<style>\n" + local_assets(css) + "\n</style>"

    page = re.sub(r"""<link\b[^>]*?href=["'](?P<path>[^"']+\.css)["'][^>]*>""", stylesheet, page, flags=re.I)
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
    with threadpool_limits(limits=1):
        return run(dataset, output)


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


    def fit_scores(images, y, fit, evaluation, model_name, seed):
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
        with torch.inference_mode():
            for indexes in evaluation.split(BATCH):
                inputs = images[indexes].float().div_(255).sub_(mean).div_(std)
                if model_name == "cnn":
                    inputs = inputs.contiguous(memory_format=torch.channels_last)
                scores.append(model(inputs).flatten().sigmoid().numpy())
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
                scores = fit_scores(images, target, train, test, name, SEED)
                pred = (scores >= threshold).astype(int)
                runs.append({"split": split, "model": name, "ap": ap, "threshold": threshold,
                             "ids": table.index[test].tolist(), "truth": labels[test].tolist(),
                             "scores": scores.tolist(), "pred": pred.tolist()})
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
    train_sensor_models(dataset, site)
    train_image_models(dataset, site)
    validate(site)
    print("사이트:", site / "index.html")
    print("오프라인 발표 파일:", offline_html(site))


WEB_RESOURCES = (
    b'UEsDBBQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAALm5vamVreWxsAwBQSwMEFAAAAAgAAAAhXG0brfRJGgAACE4AAAYAAABhcHAu'
    b'anOtPO9z3MZ13/1XgGisAUzcmbTTTHsXiOMfUqqpLWvMjPvh5qYDHvZIUDjgCuCOZCTOKA6TUSxnbKdmTCWSKrdK4nQ0U8WRYnnq'
    b'fMmf0o888H/oe29/YBcAadmtxyKB3bdv3759+34u6Diu5Z+3rj1nWfYsZ1ZeZNGosPvwPkqTvLC+Y/lWFCJMmI5mE5YU3U1WXIgZ'
    b'Pr66dyl0otCtwJM0ZDDCKYJNzxrFQZ5fDibMswq2W6iZJDDjWABe4R5lLCiYQI9YCLdlRWPLUehcObKrmgCHeq5G4KzWkm8lsziu'
    b'BmHra2lS8KnxjY/IWDHLEgmGbfvVwnKW5GkG8DtREqY73bd/8PI/r1+4vP7W2xXMPMqjNDFh3rm0fumtyxVMNJnOCpblAHVtwoKk'
    b'Z5988PPjL+4fP/ql7VkTFkbYVj74qDy8zduKjLGeffz5o/L+4eLdo8XDx9AYRwkLMgA8uH9ydHjy6/ePv7hh6+RO46igSbIAaJn0'
    b'7MWtz8qbd8p7B+Xdo/LPH5d/vgNo8r28YJOgiEYww58OTn72pOoqMmgfRyyEWZ4+Obn9sehqMAV5TlOFRYPObAwz37uz+MWDkw8e'
    b'Lu7fLN97cPLeU1xpPO3Zb75xRUcXTYJNprARRHn38eK/npa/v2EhLIhUAtx56XXrtcuX9ZEThnLLiWAFGxVI9eLPNxf/9nPr+PMb'
    b'QLZV3jxCetgoiGPAe+/hydFBeeczaJtCI+0cNAPpj24sPjiA5vFqz764Cg/BaDTLgtEedZ/cPsRunQkFSCzOzMWO72/Pxs1FNuJG'
    b'9Gy+C7huOCAwf1jAM623Z8OaaOtxCdAj6IemecR2oDudTIOM2R4/OUHOfpCls2kPhdqj90uheMmDyTSuv14II2THOIhzhgyYsyBW'
    b'b8EOwUpZj1lhZekOMnIw5Mjfrl6T2WSDi27Cdqw3g6lDp3M8S0YFCn46xV+5k8MRGhVAfxDPWO4KzvDWbsamcTBir21FcZixxOl2'
    b'u29tbGMPHLosYrkjhnUnMIEzoDeuQIakQXDut2gmOt9iGtclWvZ1evJRmrEfAgxHCYTIM36ZVtKN8otRAtxx+LsAc601y2joFunF'
    b'aJeFzsuu1bPs/7nxsd03ZwqFBK3jjGo2TdVx1vkGWqmnnKU6ORzadQW1fEYJLVD5/op1/bql3lYl9DpwMdmUOAzVxtus71vdlZVV'
    b'WCV/h+Vd2J2mCfA/CmLnJVyk6uEL/26TuVOWjVBHAyQDTZFmHnAhSSdRgi8ar7VWmNJZXVmxXrDUKOtFY5iacdW1li37efsUhtP4'
    b'aOTsahPtSlVvnTt32g7vgpiYmMBosAKNWIWI6/HuNEvD2ajIB1E4RFZf26/vegSnOxA2sBoOauLOyS9vWjaswNiMHE0nwQK2Fbc7'
    b'DcL1IsgK52XPXrHrhOWZoyHlqrabzZK8Owbz4mR4FrIu6RcL9p/rIfEODMi6pGq0Lv5OXUJLaZ2ipU7E3CBCMOb/QgTpvMZSSTWw'
    b'8Eo0ZWjZWhZOePLBwKDW06bztEUOu9tplDj2ddsd1qYapbOkyB1YgnlAM5bPYvQHrhXT3gpof/4zwZ8F/NwXB2mWdItsVmx1x2l2'
    b'IRhtOU4wKmYBaNtI828k1qtsD1AK2eOAqF2kNCI2sD7hIBpis11MSd7HiY1n8DSoMYcqAKovZuPUD2C64fIyb9w3jz6HaJxibnWa'
    b'7AAueGP4P/GKZB+dq4ptlXslOE4oaIsr4+XKea+hju4V02UbTrq97MDTOHHR8hQMml/kDXggVl3BY07BIPHg2KEDw032ACgi2KFX'
    b'GWzZOB16YK4HL70A7/gDWghSmW4AXC4Sj36Kzv2BTv/Q4Ban2moucLxq4/6F+CN5MWwzDfiglKMXyrXiEBgBnVyWzG0IrrJXZ0UB'
    b'Ni0ONlgsjBpa4DjeCEZX0QsponnNqmzQELTHIPWOzV/BcbBtaRX5qnhHt9iboqMi4fqyHRTgKwWsEV4BS5BFQYeoQD8Tf2tbzqmo'
    b'fOrTMcAmgWZFN0boQLEAk6QgDC/MgVNvROCIJiDs9iiORlftauWmGPNhDf6F4Mj8MNiImQOMKQJQIWCOtlgQwsS5Z22k4R76MSb3'
    b'ChygmEdvtmeTAunwN1cXSESH8QL2iDjlh/8AbY7bjZKcZQXM4IgRcmqlJSgSQfUgpt6q5t0SG0YhUh+6uuC3TJkPjl8Me4SousF0'
    b'ykDdFltuf98gCldWJ+pVaJOEwPyWIw6UkKwRi+N8aKXjBlsUYzDOwU59YV4r0UI+NKrBfbT7RaaTLJBrtAjBBRqIGhemFHO9Bu/A'
    b'UTGawwkM+3LdfIMbniQxoemozKYhcOVKEGW5YwoANy1vz/AEobUVHjlvQMtXyf1SBQuqaknCAeFbsGDrQpalILsYjf3k7skhRBu3'
    b'Hpx8cgSxx6PjP311/OiGVX7ys/K9J4tbNxe3HnRNwQJDGo2Y7lZL9N0ozLkbHIXSwIA34oEh0NWwJI3AY5Zswk4tgbYSiLt59CNG'
    b'viKgXwcPxBjg8m6Eb0NUXyF3bS69bh0/eVge/BHiM6u8+1X55dHJ4RGGaeXhe811ipDCxC/X1WY3t31Ju/CYMAwGqysd6AoTNaNl'
    b'lFKGHNkGZc09QVg1QdD6xGDFXT52G5hZ38avyoM75W1YjQo/y1t3cEP5+p9t1ZU1wd2jySAm6zWWIG076OxenUTq28a+PO9VQyiy'
    b'AccUgrJ53lPQonl7uK/7AKartZeMMPmRpXF1HL7j2MKjst0uGQ7f8LP6CEFeVq2f2ngv0dYh7VkDora+nIj7kK2AtA7Cxk1uHQ81'
    b'NlYERz9k2fpsMgmyvfoJ94XjgscbGSzf5/x9Iwj9vAteAWjqRJFYMDBGYQf8Kz1X5KMUi1PRl2AdyjqxvAZql7/6iEKAZQcwI/oi'
    b'ccEF+usXlshK2Mswt5pRcA/8PxMP0qazd1wHkBOVRw+OP//L4k+PATHNaB8/umPXmd7AP5f4BcAz4Z/X8EtLBMeTWDSO4gLd1nTH'
    b'Pw8/+DGjaABecvkwdyUvJZGIoUkitnIQlST8lxnL9tYpZkizV8Be2F1gZgfiSBgrLS6L/fMsNhfzIme7q6bkXnEHuAsAI9ZY/K0H'
    b'cOCNLaOFW+WDjyyuJVC3I8sLzpLFb7+yyncflvcPRN7p5Fc3K81Q6RMcJgDAWiBPBQIN9eKDA6u892l594ZSOzgXMoRAy3s/lRpH'
    b'LWgSwBnZ7cizasgSpQQH2sEdcom0l0X6rOkQtxy0N2mG2jlDZ8GvpXFkplMmcqKJcBeGrn9eOCO1IVo+UY4iPeFZCbThONNMQDji'
    b'NwNjkDq+PvDY2+NR6GgGw9AYTZTqFnlFXwuQzK4Nv+60S24irWdyFjqhhzbHE78EastycJFmTA5k9TVNyknvc7eGnwLMhWFMjQ6M'
    b'WrSM8WGNctEaFrWajW5e7IHzCC78lQw8uKzYc+xOB9zOArzhrTx2Xlr9rvV3K8+jMvv773Vg/7e6E4iuJ12Ma7xV94XVvwXd9rzb'
    b'sHsb0gpJ61y56ZrFIHmyXW9AueOnn4JVtcrPjxa/e2h7VXKQJwUNCRl6KHaGKxVDGOFzFzWM5kC/0GvYLslriKlMOle6Q4rdKVLn'
    b'N/Igc//8vCla8zYxPFXCzpKvbyRS4JeTFGlG9VSZ2fd0KEG7JhuqqOJLVo62UnDM7P6G9NE5u/MpprthaiTV9URASi2cLPBYcReU'
    b'Z+/qLorhGQiBaPj3OLyCHs07SVo0VTa54NbiPz9b/OJpeffIOjm8DQrYevn48y9J4/7urvXKFeQkV7KovFWaGL0EINClZEXl++kg'
    b'cwHS0I6wa+MZ5YCnbORgqC1VJFWiKPTGDMIUAhEjQSJ4jXFe3hsI51OfH5io+aH3D8uf/Nho4ubJBl8wq8ZXcPxdAYnpSGP1nMjb'
    b'Rm08sJFhH31oLX72r+WXn+noF79/X1gqGCzRa42efXL42fF/HymgIbil4ILKibg30EN3wOOzKZ8As9bnzpFXgMqXP87hcZuLhn6y'
    b'r7I9H5kIvUJz2Gt2bvfsud0XKXaU0gYIp9fWKkm2melRfOe2Hvh+dBO0ELKAHizuAVXvNXbzYRWQ7jKcwm79NAPrpYt1/3Bx6wmi'
    b'qLlcxHfhg8ASFN+N+tY35Hsk3DBKGSLHmzkpbu5fk2JdD543giQ0VC3P/eEJxi4zxMXd02ERogONJtQm1rVY6A8Gq95qXa488g+R'
    b'F6veitcmh8KgpEm8h2AriKNNjD2btJ0GCPjq8p+wqNiCeGg4VIkUmUcBbnrcfSHLSakUQbprWorEdIjRMdEFX4k9F3rTIea1Hvea'
    b'TFVs+rqipZndPjQL8z2O2a4vqw28o4iKmPnSNQG/RDjtyHyphgEOjIBBdFSwiT6X28cWU9tHkgKvVrlHHXkZQRrTgv6HDZdoEKWR'
    b'1gGNzjUjSE+Wt2h/pNoDDM3EFulW2IOBPPXS7MOD0LbDeoorByXtt6jsmg1GtxZBuxl3R2E76T5DhEpTvlgoakMC2K58hVNlgPDJ'
    b'VzqacuM966o/QDKwVath9GsoDdeA0BG3SbvoLPeUPJBDAB7ea7J67Fz1QBLRUGMat5pAt/gDJ+KCuk3lxTV7C2KKnuNIHSt4a61Z'
    b'CLfC4VasnhUtoTSv2ZMoRw0Nvh13MlTtGuCurtk8IYwAcq2WbZByVlZZLK0FsavhMB1R3RU1nVFc0rLdQYFAapGlZBd0D3O/UQGF'
    b'9b9BjB/HwaZWssJXLNQIBe1cDKLYpZqNUO3OFeCxW69p4qZe2UqLlLJ9QVyYCpe7aOL8TTaxXkhN3Twb+aqKyT05zHvZtgQAVD78'
    b'o0YIPMEvIFX47kOrbhQ5fJxS9tq34+BHewpLyEYpbw4wiQTtYrk8bdNINOnSRurRs/JRlmLVQFwIqO0dAfWr1ktgX0A6+01DJJsA'
    b'KNeztBI/uocBz8rwpktJkb4TsR3n2gbbCuZRmvXAzRxtvYn3bRzbAbEaQ6jaAXmejUAHTVJcQ8/i7xDZdAmc5Wt2BHsRJHAQ7HyS'
    b'okXyNuJ0dLVnY8EHDEZLzs2gVnMKawyo66hKFfg1SB5JkG7wvl6ViUscZ+shmXh05dO2Wx0kwc8Oh27kFZQCakMiHR1JhtB1egJp'
    b'32JxzqxrJqV5DHEG7O6Zk9vl/YPy88dmepZPmDUm26/S+YqaPJ0wbpmjUAVqXPpc1zKEUY4ZrAzXAHptjaTzOZ1BUdhiuSCIVdOh'
    b'kYDZtDss1SUCJMH16KfrtuDVc6GcpLU1224BBJSo10J/qcZ0ExaEfq5D14C//5IJngDbnwFcxMjpTgVQpWWaPNZKLDAGlaicD/xJ'
    b'0Jst/OQqcArWnU2mxR4PVqzy00fHf3xcfvIhRHyPF7e+PDk8Wrz3cT1vf8NaMTNnLioTVGP9fY38nSyYGg4rUTQSlwZBWYAZ2sIo'
    b'zrOiZJw2QbHVdG6nqNn9SsejNw56Xtt+aoDzglHraWpa8gvQmx7Z1ssUazfQyVBcxOdR2MHjA0+XXudnhICMrRO1y+ai9CyKXlgk'
    b'PYVGz+N7Rh7xQMVGfBG2p+IPj1srMTnsb5CnyfXrlT1VkG4Vcqq4jOJF2PP7H5Y3j4zYnHpyPqYKmLVh81OHzWFYw0nUPGHkQpsj'
    b'nE+COCbOk86VzC6yNNm0iSdgMfLOGCW5h09TWLvt1VwHNU5h44wk4RSV5NMcZ10UJLDbRwGWrSR5HsJVyvTUw4UDmxZsks4Z2i8w'
    b'WWyaVzbMqWsYcQnNKG+aiuAS2MLds7VBu9Z1omWavW5J3OdrDUNA3PQQWmNbulmpbHKtktQ3E97P5IfUZgExX48mjunxyFua3LvR'
    b'2/hVTZ8uZ4oOfl9TNGlIwHmVqe8xBF4zmIuMy9g/L2zvuMtvE7ddjGQFeUN4wdSkDVt8/KHvYB5NZnGAI6mL8iu8idlfW5oZhEER'
    b'dHDcUKvObFSBEkjRRheBgKquwE+EtQYAo1kGTC8otNvEGxrkOmwAn1BGT4NuJhvFrdoOx9LdisKQJX61UjwpcpE1oCUTiicT+LWR'
    b'ccTisBVdFeQCMEXmdTdKwa4pjcdN2p2vFp/eAav2B4gnpDrD69pPyvuHf/2ivP30+PENkfC0yoM/Lt77rbX48uD4yYe2OWvIwBmO'
    b'yOs4a+53H9J1afh19/HJj8Gw/vtPF//xPhpS1J1gm2Th65eCMk6BNFVU+cJbD1QKI2qRdGFuge5Ht7WK1icf4kL5Wiyt7s4XdUq5'
    b'jMdV5d0Da/H+DWCShl+6E061JFeeazyIfe5q1s6/LuxCZHSeNEWh15AggYIP5kE03mkScomVRuUz9OdpFCrQdDwGMf+nKAT3rDk8'
    b'CENzbCPtvBUkm+wK0GCcZnSoxFmqDrahnCFoodV1t4J8Sx35lpszWrlAqgrjDkHfuGDTr0d1mpLTgzq1T4ZKPHduKTvVK5dAeC9a'
    b'KtYaHqme5J15t77R2u6r8S1XUV/deyeIozAwli2yTenU8rHymNPdV14CqvJ7bRWfLg8jHWeD5YWXuf75JXy6fh1vSZ3HR/i9lvWo'
    b'W0vIiGwPtK6Tpvdhbkerd+IFBui8RIkB7NPqUoYplYXECpW62aEXFrVuXi/Sa0Nqpuo+R92mAEfXaY9qLIM9xCNEXVooQ58fSCOm'
    b'X7bWYoJXsizY60Y5/XYA3jWEuLKF8E9FjDUzC97ANzayZ4kIZ11YW+Q0mkJw1rjIbBQb0EcE17j6POhiFGPF0Ja4MZlm9jqI11Pr'
    b'xMul6oXnJHcpG6ndiF/b7dU8g0E0lM5Ay74h6Du4Ic688YkENHWL9A3QFTETKTf7atr5x7dt79ok2AWtOLmYBYTp9WgzKvLed/fr'
    b't7sFL+E8scYVPDg6GEsqlnoWHlRQvygwfERLjQBiE/0DFMuqe0KqkCtaiEWmc0+IfNHfpbfr123DEtlaJn6JT4zakmezXJXrr7LF'
    b'uzJvzhUm1iRoDR0aAQsBkNawTWDsi0kwOuIpMxigsjBmmh4jbD1CEzPh9UuXLlqIXnGTFyaRa6WW69fla5VT186rLKbYy1EtJR5k'
    b'MgeZwJ7hmoKMbhb7+JHTJlaGA1LbcOxgpu5WMYkvgu6CV+yQjh7H72tEmPPwZId0ZUlK6JafqJpHia8uIkgggQqaXI/ffvYskFEB'
    b'GOw2AINdCagK3kAh4haijqiIakQj2+DR96FnDf4tr7LO93qISMeAYYpvB8ke5wVfihgu5iNWyEyKQmmyIJ3JuwzwxHkNDzpDDfCd'
    b'DPQanWPfSTzMvcN8rl6QwNH1eO+0+o2uFujqmt0MUiUjZ0kExsy29cw7HBlJAs3bdllgJ8g7AgjLmeDLfXlkICFmNmMA4iFPYzTJ'
    b'XHYaZC1LUtZsi8+CX1b2dIL35UPFRb5VleoF8fN9o1yC5DUvsPNzwa9gqJUYWIQcKtlw2+wTlmdONU81ShUmj2AaBSPlQFaKtt8k'
    b'rdKa8EIV44p+2lC0s778wGp7yfcjV4dQcouFU7+64WMvb2vTkSAihHkuFIl427UN+tnlwEDFRaJuD7eHmnToQtE6NWY+xSfJ69EG'
    b'2PXNb3WMGnQ1T9RZdHrf7OxU9qKKe/E/bo2vgEsayUtAz9WhMCMmDiyocA/Ey4MzrMzTpjRP6p4+pm7NEJub8bZcuEAiLnS1ZCea'
    b'FDYcLfStWpwtT3zm5Fc+lEDjyFGaK6W7FcUWbk0ah+qGOd7zUa1V3iCO5qxDOOq3g2nmLmb61mTl769fWBdfufQG3j7hhT9ouPLK'
    b'+rptopN3oXV08vak+cHbUAkrr3Fo1+EGmic/rJGLqc4afvOLVUE8AVKSkMap5Z859jQmodHGAhxdT9jB+NbHjz9fkF+16VPi/cGK'
    b'KQpjZxJkVxWOmI0LjqKashonovcgeZtry1fTNGZBUgswUXMtNbWtfiMYR9eKKAJnX+8XKR5zGt577pwaUiEW4Q/CzerXxRU4uP9V'
    b'Br8W9fLCQPmbDxf3jlRZQ88QiWSLfuHYtnriSDvNRa/Z5c0j/KT98I6sNwh8qjwipxPJHZHYaZZVDiyAhjaemnlYHj1Y/OGxdXL7'
    b'sLz79OTwPn58b5X3dMLgSDRQ6GPFZauT3xxYRhlBSy6dhd483HTnptoDegcQ/iGnyuppO0gf+VT7zgHrukz7gFvHVLsDhH56dmoV'
    b'TO2uVL0ck1Crz1ItauTK7HoVQlVTvqYUUVVdZM3WaS/U2HIrnj5afHrXVtXKxg0JLYrWSgaVBq7ncYSChz2I0lnemjSon6fTKq7Z'
    b't6i2oovTkn2S9LhuG0Gq20gcyGC3325uzXwCWHiTQaTV1yiPsyaKGtevL/HsTr25kVMQcy3paQUlk+Z3TvpHatbJ++/jN01wEMu7'
    b'f6FfeKr0z9asxaNHJx88tE4+eLz4xceojTCaw3xtlIxZhl9QdLdz/WgelQdPy19/rM4jd0nE1/AqiBc3siEGzJ3at/eg+9MMuKN9'
    b'Leafp0/gllfVR3Dy707onzF56vODvtYtvovw+LcQZpfxAZOnXzRvzGJ+w+RpV8h1jPIjJk/c2BZ4BgNFpaeesGbJifPEb2rRaRKf'
    b'plKHQYC4z2gPh9oF9oguy+mX179D14NaPrilDLLtMXllnN8JZd0iyDaZuHnfdnW8WVRRn209wyzi5np9nlrN7f/5kxaNVvAfdjoB'
    b'uSinfoTcuDVHf1eFx1i1GxriMsWZqFQVtbPqVqVYca/i2Uautt4MeRZ2i+R7K7tlAVNjD94B63BldxZxetZX4y2JSQdTxl+3smtt'
    b'CfczpE13wb4GsR47UzTdooslWqE+mxixOiKZKcSBSqdm+QR07d+okuhaVR2t/nqP3LdvUyndOHulWgnILKQqw9bK4zOrOO2WGYLh'
    b'FGToWfQ1eTtgPs+3/DEV+UdApMHjaN1rsLf42OHqzNUuNgoI8YVoHU54cDw/oq4T76TZVQiWRw0IJd3SFRe9JCOCX99yk6VtL7K9'
    b'a9ys9/dHeHPQYfwmNwQLXUbWl8dZLUQSGafReMoKjCtxWvn1k8ctVtxeRoWY58jK/ef2Xdzj/wVQSwMEFAAAAAgAAAAhXO3Q3/yh'
    b'CQAAxRwAAAoAAABpbmRleC5odG1srVndbhvHFb7PU0w3t10zknLRC2qBoAHaFG1gpA9QDHeH2qmXu4vdoWQBvWAaJpAtFZEdKZYU'
    b'MqUAO7YKA6Vt2qFRXeVRcskdvkPP/OzPLElJdXolcX7OnDnnO985Z7b5Ky9y2W5MkM86gfNeU/xBAQ63Nq07kSUGCPac9xBqdgjD'
    b'yPVxkhK2aXVZ2/6NVU6EuEM2rW1KduIoYRZyo5CREBbuUI/5mx7Zpi6x5Y9f05AyigM7dXFANtcWpDCfdIjtRkGUVAS9v/bBWntj'
    b'Q61mlAXE+ex3G4ifTmeT3uxlj//9Ofob+ugTPnzAzy74aMDPx82GWii2BDS8gxISbFop2w1I6hMCevoJaecjt9w0VeJTN6ExQx5p'
    b'kwSlibtpeZjhRkrCNEpu/RVWNRtqzVXLt2lKo/Amy2kI/5LQJTdZjOO4tqzZUF5qtiJvV+4Sv2G9G+A0BYNGcQsn8mow59HtygQN'
    b'Q5JPwSTOp3aixOvg5E5uovfdqBPjhFgIJxTbAW4JUwoPKNvz/ceI919k95+g7G1/9voQFKS5MCVIbvSp55EQjk66BJa04Bqt+p8G'
    b'dZCQ3ExjHDqFfLiw+N1s4ELdEG8b+mRv+rw/RPPTo+xiIsR3GYtCJBC+aakfFhLOsQVUNy3zUm43SSTWYrwFyhnXAcXk9utlprTT'
    b'DTCTAi55f4D4yR6fnpcCGqB1cQNxpdxMbtSF6LIcE8QI7LjMdMJK84Pe/KifnQ/4aDi/P9UWUn5ugKMlGBoKDSrMMC2OaycQbjkq'
    b'UuIyQGvpsZRVXR0Qr7WrDGPLmCohU8GT2OVG8S5oVxlNuy29xbitFzEJYqGxdPdnvzfNkcIf33Ia+Rp+/D0fjLIfniN+NgaLIgGL'
    b'4ST7ZoCyf42zowt15aa/hqhn6jp79ZqPjn/6UbEFLH+W/WOKag7215xmXG71iIovsAoIGJ/yYQ+BR+YP9/ijQ+FXJRQpL/PTnuYi'
    b'JHT695Q/7c3GPRkdbwbzY9DxzV72z3t82EfZQQ/8Oj++yPb3sv3Ht5qN2CncJW3aplvdhFTNGvsRi0RMdbakij5JIpt2BFARDpgK'
    b'xRV2QaAI/+JzHamlfhDbElKmX9wkSlPkrhXOWTa7fuXsxpWzH5azcE8XSxM7K3RsNipr5A8wTI5wDdoKsQnTBBH27JRh1k0tlESQ'
    b'Y6z8V44s9dMBUpk/OoEzx7NXl9mTS+Wj5/zkcXb/CPHHD/j3XxY+KvxTHAQceQfu4ZLCkEVUm9EkkhgokprkqU8HKMxeTABGo/kX'
    b'wyKsRMYSy4D+hE/5W1j48gTAn708BvEBHCB1oJ24y4DBFQMxkrLqqDC0XAv/KHF18fzNEeATZeMLvj+sCk7jgLKaWDV2A6GK+FSY'
    b'GUJlBrU7kUeCuuzq1LVH6LuLOJU77DYlgQcezXGz5HCVj5cebkytPLwGuAoSdB6xVeIoda3hIO12IBXu1mAgHS8Ygu8PJCAUyQxP'
    b'NEFVBJp0q8XZAfB7jVzJLoGCR+Sgqsw87CRNpgDJUJGJMAPxbOC5n3tHsEjOODr9jgdF4lX7OjgIim22PJCoekTMmEyWq7xKOw0U'
    b'SY2aK1cpqQHC4iVa5oJbEPkQhyXB1FXWQtrxO+pbwusmKmtY/TKVtZB3VTl7cKhjAZRH8+Nns/+cXKN2K2L+uyvtZF9DrrzUkEOf'
    b'fIxm0zF/3Fuh/EJQ1TCuJm1fYVwl+HVH3Sh71dcxAtl7HbK3w7/siQybx5S48CTbf4tUvpUxpQKi5Pz56TEfTufHJ7w/5WdHlWxs'
    b'ljYsoXdtLLVJV5WWCmKCO+wWERVUfouoDSNMFBJg+R+G6KPbiL8ezF6NtGZldajoTe+joXCi7foRtE+WM//6nqgpAH/zB4MqtUH3'
    b'lFC3Rmp6cJHO9O1qfli87FZCPZN8anwGrpd8Wdkqh2xoLGDY3zBRE5AtEgJwIoZUHBb4MRNGo9gor6GUKXNPBXA5/+bJQy61igsu'
    b'IOv/eQUVl+UV6pmnuIXzpz/eRj/9iNY/Rr/99NPlF8gTkHkBVY2623YYQT9h6ieHHAXWxQha7dtVAVUNWhEniiJ0nOjwkuokJO0G'
    b'zAaTM9Gy5jqsgpSqp2kC+QWa0LRyi8pYrSwCLXKCLRUqQ16rxvdOrKtQDFVXuyvNejMgo2KDcrwBSjQ/uQQbzb+9l42eK9/WwCd2'
    b'/+/QWzi0BqMrztWY+aXnIuUJfXzV+BIGrw/5+FmRMKrnaw9ec/4NoYhcnBL5Hw23KrhU/hdenx8cQruVE33VLJLW305la7XXz55M'
    b'oPkviF/tf3qAgDKB+7PDxa4r5/I6WSvv+tGODXnLMqkeFOvzl5M8y2WvJpDlKj2+eencAzKcsSiXCpCKX0ixkBkGxcWNjKXT1cqa'
    b'UJqx6DecxSmfxlahB5TNge4TpCF0+a7upJJoNc3ILRBKZp7JR5ckGoNVt5RnVyZOKSdOyHbNEMMJ2FobGmqSr657iylkheQuM2WB'
    b'3/nwoCLrYc1lSyurUqJHGKbBIussNAZGN18QhX4ZUm1CrWdc0i2o5csJrBpGtGPTEBo+DaPqOnOlkdnWi/cpaHJHuoKSuWn9Qyj6'
    b'keg6R8ez8UMjY62UTe7iThwY2NNoMjqQajOoNizgqRxfgijt8bLPl4trwblYdhlKlG3+FTEr7xdXbezTEAqQbHwkqkb+XY8//Vyw'
    b'9cUElS1cXmmfaLoSNfds/ILvj0ziWTSjvHlAPSLyoWkPPboEnAsDOIW1VaWjLgNkXIUJ4HAK9aqLE0/Fjh6RuUUOqgii22DgOIIq'
    b'jJi8stDN6dc1/eypmVy5DITIpxlZNgjAFY82Yka35nkVKht7JXqxIN/CXWj+dxIcW4vj8vG5EAskF6gH02ZLNa4+FDF+FHi2fJnW'
    b'r87LT9jGQVe2tzIIPqi+azlFjXIItYgxs2aWeQuykyLRXSGo7MiU3dwokabIO7LrpCoIlu3XUqmFLRYlXx3wLOlCmygQkvNOpYCo'
    b'fpZRVUNcjfn8AU7m4JUkDqmA4BIPcULlc4cOaHmOfi7UubGehYu4UqdKjctHzxWE35AxdDNyr/4bRvp7DFQn2fQgG16K59hRT5DB'
    b'H/A2/rOcldxxOZCsUX99zDvRkShtgZb3+P3XRrFSHKFObEfQAyS5Sx3jY0z9FUfbaTrOzofCVEV3LhV6NAYtBH+Jcm9wzs8ukGiX'
    b'+y+qD7EKP1hxxC7zgR+8aCcUNJx/JUq2Nv5C7sYEPAXtwa14F6hML1k2mT/A3pbSkMjOZ5PsfCCern/+6hvxpafZ0LeUXzLE5wvx'
    b'vUt+6AJcyY+W/wVQSwMEFAAAAAgAAAAhXF+HX7SZBAAAVgoAAAwAAABpbmZlcmVuY2UuanOlVktv20YQvvtXjHUISJuRXz1ZUYIe'
    b'kh6KpkYS9CIYBS2uLMYUKewuI6mOAMNQizR2AaOIErWQWwdIi7bwQUjUVAf3D4n0f+jsgxQpG0GAAo69nJ3HNzPfzGZlCbY6vB74'
    b'8auTuDeE6HAcvRtHhxN48NkGxL0LKfzrj+iHSXzag/inSfT+AKLTi/h0HE2Oo1/Po9/PIX71HX7D9J9JdHwQvR5CfPTm8uX3l/1h'
    b'dPSmCEsrC0Yt9KvcDXwwdr1gx/ZM2F8AKISMAOPUrfJCaQEFqRp5YnuhzckjSojhBw5hFggRYcoSwCMcmgFzpXoZVktSWgsoGKVS'
    b'ogRQDXzGQXhAJemoklhtl7SOWwMZo+gRf5fXoVwuw5oJlPCQ+tKospoqr6wA2/OITf34dADTt6P4rB8dDqLzcfT8BUTve9PJ6LJ/'
    b'BlH/GOJfvo3OfhOVq3mBzTfWZXFO/0VNURntMZPFFzavF2s0CH3HUOlWdPhtE26pBCpr23BHnda3YVOdNjS+7oL4l63kLuFblDRt'
    b'aotPo4HaXlIeVZwmXmNs1ZgiNv7rh3fvP/zyQVFc0KBKGAsoq0hLKfucdHQ4UblFITKB12nQAp+04C6lATUKCW0GEJ/14rcDwZTp'
    b'u178bDAdHUjOPP87OnomClEwlTtdceGwdCWRmut5Cr4F1G59lWNDPpPrUs4A/pRSu1N0mfxrZHw9fTrznJBhEckg/BZFfC2c0etK'
    b'1uufTEdDPTnT0Y9iLi77vfjnF5f9P+ey7aaIZkFZ0CCq81C+rRgvEfih58GNG7B4P2zsEIrg77m+y7WuaX4AUQYLln14hmOJP4B9'
    b'gGhwIkgrSDx5bYgYJgKOX47j/gV8HGDyhNDOPOKyRvwhWNPxAQaNTuaKdS0vull2zGI37KahQlvw2BTh9zMTnS9eOs5SXMptBxp6'
    b'YjvILoszqzzO7YZFITSz7JRkyGgpP67fDDlDT0K/WA08DRFPFuxJgCn4Cgpxju8o3QZxXNtnlb1tMxtY3smllUbPLcbZvaWDp+Za'
    b'XUmLlDhhlRgG6rUTKAyWoQ1LCVhSw+iW+tpx7cRT17w6iVgBB1f2/x5GpSdKSRzUvH7As6qM275jU8f9JjUgjqoxpuXKtLIr1GjD'
    b'TdWvBrH9iotLdEV9s6rtESHQ/sVrwqoBJbM1ofbdnus7ks+FhtcszPgsDNSGRiBZXEkD5EsktNABacsXSh9vgXLt2R1Ckz2jL5eX'
    b'ZyGSrKUeOshaVaR2yr9ENQg59ht1pVaxRdzdOtcs1B/zozIz5gG3PbRNrFLShA0LWiltwgYSp4XE0Q+UYI0KJ2iDQ2GWMq41D7Nd'
    b'UVVYhjVZ12tqgc+bwrKp7Bp221i1lMzMeO9mzmkvVAmSi67+K3s798CuIRnw17ISknbTuKlTWkVeJPwH4uF/Uvbn/CjU2GPCeL5Q'
    b'HAczU6jcvIo7K8cW04JVQcqcP82Iq6tvX4a3oGa73iaop8BQkG4nmHDRElYPPMfsppM7e9rv4cjoySnlLrbUTKs1KE6lha5p8E6T'
    b'BDVoYctwe8sxwMqRmusTp4BtUvaP6i7DXiktrNt/UEsDBBQAAAAIAAAAIVzy7otwtxEAALg7AAAKAAAAc3R5bGVzLmNzc61bWY/r'
    b'uJV+v8D8B+YWLlDultzaNyODTBIgaAQdDCYvMwjyQEmUrZQsGZJcSwT/9xxuEknJdavS81AFW+J6lu9855DO+q4bJ9uu26fswQ29'
    b'0E8Ott3iZ/jmeK4fwbfzdSRl9hB6URBj+N7ULckeSrcsCH19wRfSZw+VX0VVCt9fTvUI76uqgi95c4XPnhOWpce6Hk8jf0ZK6EGb'
    b'jAQ32YPjxGWcyib8GUmruArgGT7ndIoUB9jJ6RS4b7MHHAUBW+6A2yH7uR1Jb339BTfHa4v+1I2nuvhqff2vy6Uh6K9/FE/QX0gH'
    b'T//SjR36K3RDf/6frxbtbw+kr+lyzl3bZV9//v0v6L8b8op+ga9frT907dA1eLDo2+GCC3L78sOUd6/2UP+zbo9Z3vUl6W14ckN/'
    b'O9VlSdq/T2U9XBr8lrVdS35Tny9dP+J2vJ3GczMNRd81jZ2TE36uuz4bzqCI06Homq63h+JEziRjorjlXfk2nXF/rNvMOeS4eDr2'
    b'3bUts2fcPwrx73hH8QiUuTtUXTtmbnh5/cndhyHib+hOd4cXWKyd9wQ/ZU+EXGzcNIfumfRV073YLz2+ZOylTdvdUH4dx661BtKQ'
    b'YrTq9nIdJzZ43Z5AZrBAtcFUXPsBVnLpaqoQ8XLiy9N7ZFVXXAf7uR7qvCGiv/GQTWc8w/r3qbuOzCT9yysCLdUlevCjOCflQbyx'
    b'u6oayEgbyKlBNRj6lnK5JanwtRkPHei2Ht+yfXg7udbJs06+dbGq+njtyawEY8djD1KtxxqGXbRjsx2jvRsMljCO5cnty37sLjnu'
    b'p5U6wfWkMqkL3WjDum1JD7O/2i91OZ4y10+Cy+vhgsuS2p6DwueXg1gcvo7d4Vy39olQ68miCFpKQ6zAog8YzKq1wUfPQ1YQqqTD'
    b'EVQewJC3PVU5jPQ0jeR1tEtSdD1mO6M2LNbFHJzZl/3CJ0kch38HbyCZ58KUDQEnBkum8oQ12nsnJOd5IXXL9PLeeui62UxsDAIL'
    b'oJa5rBDB43ZaZnVj6KAuKgwdKUhwx5BUQkR2QyrwDLpbtlMuUy+B7kJmniqzDyzVg+bMCKquP2fDE3n530fbTUty3Mk5e64MOSnK'
    b'xbSRMiuYp+reD0meh4CQciF50xVPsnvWjie7ONVN+ejtJjECE4E6QlikbuVv9PGXPq7Rh5AqVO0OgUVOGwYExl9lw9iTsThxKSR0'
    b'd2o3AR0Tt38KXtwRelzW12H5nnfQ7Kz4LxPmBfcgYnVt6mOh2TwuwjKeXQE0gRzkaHYQa8bpBndW+Tfc19gGOKDD//aCj+Tvk2rv'
    b'2lptMX1U4JgKq+gARiRAcANjjiiaFWkZkVBdhfdBr3Qdulw+PKqF0biL0bCBNJW7kRvHADBVj8/kE6BBrWQYZ00f+7o80H8Qn8/w'
    b'BPwQNnM9Q6QFdIFhHx3LrfodEt88ulLLi7/t7m3F95TpfZ9pykvp9oZrPtYjILkhIAND9o5PMcTUrZBxEIZFHH5IqGzSEngPl0y8'
    b'iJM5kGakofNtHXMpg9nBuoERnISRPKQ5TvOcSxGdXGUvRYPPl0fqHpa/d0HsVgDz7DYgMobtMbSR2t17odQRlS9ILOUQMoxFd3lD'
    b'F2s/QAgCgIYuuESXSeUBjLjtVsZPe19OwIBmDAhCqppOBLGegLrrZzJzgowTGh0mYkIjrHBtdwm9RVL6JTGkmGjzovp8lKbsgHzl'
    b'MujnLv8HbMiu6jEr6Pzywbw6rkcUpN/WyCjHh3hd4AttPs39cA4LvDJHZmgTMQOrhAsJJfpl6ES+KjHHiCqR44A/9t0wzDtQvNFR'
    b'5ajMyIQkBBSXSZGCoRTuBDDE+/CFOIv1zY5O4QyxYFV4U7/MMndddRCdoIM/qeOyXa+7iPHFHIE6xzt95okAaQoQD5DZ4SPY0ZML'
    b'weNjYGkgsuNYFxlYRlOIlYFx06ZesjOMjEtfAAw1deTSoC5AWW4m4YDKl5yd8PD4UJ8B7YH4l6QBwyNNKRn8bnp3F76xi1uDc9KY'
    b'KHYPr/wwikodr+g/u6x77tIZn47JBhz0JugmvsDkEAkZJwJSpkA8dSDlo8lGuURXmcLah/OiyMvUEC/VjkIs/ViRNrxDPgUo+oFR'
    b'Ch10dBcK1TTGZtLPqEJxbx/pZODhj0EI9MlSIj4CJLYewjx2k5h+3llmF9dnfZQ2Zv+dOu+CKLgpHqnAkI3oYnco9L9Z2lNHPFX7'
    b's81RKws0s7W5cYBuxCeht+xE4WxScwGI1n7sp8VN50kfsXXDVRhFkbnN1kRxmkY5hpA14vE6WHvgzmCpv9LZ5HDTTL88Hs7P4HNv'
    b'vwYOvpcWbXm+Ea3mdfxnWT9P6+A2AwU1WY/aLk2WmYULkNNG+BH+spwAwycTRQ+wqOzr1w2wZ5DrMHz2FBBlnxf6pkrex0EeLbMh'
    b'+QF4JC7XGaIkH1ut1VWq1YfbnrwRqsbvgdOKcnmUckkamwCNTW/ajEiObOmPhzNuGsmNSERYLivXDGlD1x55FQECKuIMiRJEy5f0'
    b'6CcgP4kwQFp12eJLkbI4dQKqMPZn5ojROprPmURZOiTRcsRQsWY6XFbV/TDyFGoZXu4xhMxJ3SMTgCFuXZBfNPKmJ1n/uA5jXb3Z'
    b'0tZYEmznZHwhwMRUYkvakofPJdhllFfTuM79UWWIJw8UVZ9tVliBb8oKWQKq089gK48Hod9M2inERq2eVln2ImsuTl1dgNHpca3v'
    b'Xu5R8+RO1q+Nh0QkXHzV9URqPfb1q02x5nOJzD4K1VwmorkMRSIuWMaaOWLOqBFTwEjnF3Tn/64C9e2LAdHJt/Zjf6UpO+5Bb75p'
    b'x2vNsPTIUKCyvpU3uItFhkmUJ4BBDTmCPdlLcqSURZLN5MiokzAurlc9KFEAbB5rCKk223gm7LIduo0SmAA4Wt6jQdF8TWvD8JrT'
    b'tZFW8dRcYgl7Db4MJBsIhH9Q+oG1tGGlHS0o1q9z8jJLMFjIIrVjnrMss6DxZLozK5LxHQkl3ku/FupjjqmCyqQMSBFIBqm5ZCUi'
    b'iOd9M4YpZ8s0JhDUYiUhJcirZRWV4Bn1KL4p8PfREsX7OSK7qU/iiJecYYuMRf3kauAtlxdSYDLMKDAlrVZkLj0ZBlL+FnzBrMhs'
    b'Gs5BJz5uGpQ43Rp+iydtGCCwH7MsohiJS4VEPTemexA9BOp9AIEAYxArFG3gwffz8TvWwksFq/AeLfVQrwjy0NlK3uMyLWM9CUur'
    b'osqNvW2pZkOQzFUP7JjkhEtYeN0OZES89qM10QuQSRXKpTpOiMPEmB7lk2ZrqqVJwGu7kahhSY2/AYmCODDqcSwrrK5smo9GkDuJ'
    b'IA8bvjYm4lClrsg1GpTSW6UHpmZttqy8Kp6LFT7njRsj7MFBNHZfpiSdc78H1wkqSDs2e57rYTATA5eksmsaBqV3Z1JcUDOVaYxn'
    b'ZBHCq5SOvQl/HKV89xtVItCFUl+IC4YRG/6d52VYENn+PQl4BJNglgDE+ICxtRy1BlUWLIIZ0Ha0jLzYT2IVB5j7D1012vnYQnrV'
    b'14wKw5cZmBPqlIGeGvsbFFyF4EQdVjJNLw7iyHDSuMIVlYIy70fgUX2hQKs2kMRJZTrXC3IMrQo8kCX7c9YpGG1gr+pD92qzM35R'
    b'02GHGZJ+mYiUV3P0lnWdrZxVLuBUX6bvSH1GxtCPKlaIyVxj/UiUdz5EZrdIrD6aILEiMicOp35gUEddUOxwbnkpMWIhv36wcDTf'
    b'MDBml/O8sLRP8GJe0vfDbzsEqKZtUpz76EPfKet6PDtX67rtiOvWRDan8sR4dVt1OtP2nHkf9KXBhtkm2UZexdE0dVaNfujH27h9'
    b'ezmRnmzQNTHLOuh/PgAkOp90o3kPdHREyxLChlmxYLPoIgngTEiX/izBtNQHPKs2quJGh3v8P4iiGN/WoynNwyW/ZBH8tgdpjG9b'
    b'Rw5zQYil0PVgV7hutIb0CseOvbpgCDgSlt0oD1liXJ+vDTt5/jeyOTWV80Nqw7T0N5eYdUPG/XhjGTHkBfRqw0y7IH0rnt4OUnUH'
    b'fQlzgCevGBbyEZSbE3VnESRjLw4Kt0ZS8IZiEV3jqW7H7ZqCJn7V6nidDuyK0FJpd9Vydc8131LX+gCyzoYpGiU67ISLZUG0SqJk'
    b'ngTg8hPKdKkBQXruKSoFbKEnjXtVzTGowtpHNGO/d5Dq6eXrIFiy2dVGH0gFRCtUF41WtX3fkD2tpWs9hEHNVS7aQwMlhb+zTHkz'
    b'aKwGXPuxozATH5hJoPXiN3Y2cJnqDBdURltsQL/Gow64f8GDTWliLWt4LOFQbxip47HLWzutsMYcB7KHsoaQQMsb0zsnOZ63lYcq'
    b'BeGZsizj6YUtcQCbsgNYdv4abJ+/snqi8MyQV9DMlSKRSbJiqizn+UAuPYPXmd16gstVbP90kUgtIAYmk1QcmwGKmFIvt9KUKTQM'
    b'UZPjEV+PhMVJeeHJ40eKPM6y1zJDSVclIZOs+ZBoRuk6mRUDoXrjhFYpoTuyfq7dfHtI/DxYnQIE8/IgP1yPSoezFarECKaop2yd'
    b'pghBPGPwh+EzapsLykVRFuZZsllgUkp8K456F9kzUd71jRE0/r94vNbGIGn09FAKJP0IUSOQhgVbR4MioHlLQFNmXbMJyoaqDnKs'
    b'/le6hMKh3g1V7AgGOaoGKDk43EnxkjhNcrFCuXxZPojCMvaApfSk6slwgjwVtyB4bm99D+aN9l4wIELZFKA2AiM+3X73RN7YrZwB'
    b'8UZT1Xfnab5yGCfKLTL2iYbE/3sELe9uYzc3dJVmLGO9/e4MSIMflXp4ENIjy4nfArKWS4RaQTFSLgTJG2rUiebx5pPlJA7ZcHIc'
    b'S1wv0obzvNVw/EBQLct/txLvry4V7RNanF+VZ+Z6+fx80hLIVKPLkzxF148FZQd/uWalVwPWsoiEaN+VhbsWrX7zbFK4SBiKVJfT'
    b'Ze3mnWStytVMxWAT9cXqRmQob93ckTqtPkoCFVNO5UmarMVfX0H/1d2hJNQeq1dvzKqKeS+KXbM0rjt5EkcinmFsXQ1zhLTmmflV'
    b'qGmjnMd4tPX/dN3D20ryUvXOiatOK3m2ZJfa2finJrpjs6zK65tnlOolz+2j4O3W7Y/+btrE0gc/DfLI3Ty+FZpkvmYeBG8mnBoa'
    b'WGaeZ62c/J7hrg7kgo0K7ielLGqOrBdvnLk/2e4mwjjmyeq0SivVSOPJc4L0Uyeyq1k2zNw4ap3fOmw+5/tnp46jR0FPAuegHirp'
    b'pTz5IhXbYgfrtDDG6itquYvV3uibHA/1IPjIvbrauuamV8n0zrSc9Y6BrGpTEmYivZqkhY17tQCw0YLnqpACQQi+j6h3a2VqPqCe'
    b'7U46ftzPY7yF4Wr8nHMuLcV+N8zGoTjelugf8ixbOwQPE5ZSh/IUPFQqBXM+bN3Jd1V/XxVIhL3cq5cb5Q31ilmqH5gYJ6nWvcr9'
    b'2ouWmvrdOu2dIhjjR18EKQBVVaQfbNDYtSAlxBSR49Cvu+kH64dMQDD9hCtKds0f/tDjv+XHQYeFSOq/GjoovzIxfk8ERHQz/iq0'
    b'vT/m+NELQ0v+7ZNoIcaMrhuUnsaVL1KgmInu+wV8k7szv9fKXiZG6BMoerl30zAUFwwlWgOs9DLU8ruszIlLMgp957g1rtbcvc4Q'
    b'rW+RablPGZSExObgjHb9yLiXGI6zYSMX4b/Tuu1pKqAdpvhuGGFfXoewu7Z5095HSZqSEmCc0ZbVaxcylQRgsyX1eDLOafK4cAvo'
    b'SpdpQ/bxXQUyPcUrPamRLNpOTE2vl1PySydbP6YRoLKxjKX3/JOHd+/ou3MqibDM0UCqeRKtjnm2ftY09xUnXWYbECXp6bpnv18n'
    b'A4aj3HWErXqwf7lz8/eD7uGsklhF40LK3GdEvi0PJwxn5G/FLSE9Yh/4ka4/Qx+6h32o7Wz+irSAgWj6gtBDA8kuUO2mQRNScAwx'
    b'GSI3cc5LrnxAN9plPNHMumtgYJra6P2og213E07E5YZG+ttJCz2IywPiqXqxAwZeEBcJcfNfGGyNr6TwWlu6S4RoOg8Dyjwd7ePo'
    b'gJZcHSk5vUcLkGxIhAC1lU7uvS6O6HD7cvuPL/8CUEsBAhQAFAAAAAgAAAAhXAAAAAACAAAAAAAAAAkAAAAAAAAAAAAAAIABAAAA'
    b'AC5ub2pla3lsbFBLAQIUABQAAAAIAAAAIVxtG630SRoAAAhOAAAGAAAAAAAAAAAAAACAASkAAABhcHAuanNQSwECFAAUAAAACAAA'
    b'ACFc7dDf/KEJAADFHAAACgAAAAAAAAAAAAAAgAGWGgAAaW5kZXguaHRtbFBLAQIUABQAAAAIAAAAIVxfh1+0mQQAAFYKAAAMAAAA'
    b'AAAAAAAAAACAAV8kAABpbmZlcmVuY2UuanNQSwECFAAUAAAACAAAACFc8u6LcLcRAAC4OwAACgAAAAAAAAAAAAAAgAEiKQAAc3R5'
    b'bGVzLmNzc1BLBQYAAAAABQAFABUBAAABOwAAAAA='
)

if __name__ == "__main__":
    main()
