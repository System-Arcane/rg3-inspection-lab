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
    b'1uXqScbpzyck0PNDDMs631omi+8DHf8PUEsDBBQAAAAIAAAAIVxOrxrp5w4AAPYhAAALAAAAYW5hbHlzaXMuanOdWetv29YV/96/'
    b'4pZzUqpmaCfuti4WFWTrK0BfS4oBg2fMtEjJrClSJSk5hiPASdXATRzU6aJETmVPQZ0mKVxUjZ3EBtx96J/SjyL1P+yc++BDttt1'
    b'AWJd3se553V/55x7ZTlHtAJZeokQqeabxA88qxhIk/BddB0/IIF5OSAaqet2zcSZl2CCU5bpd071zKqtF015bOpkviC9Mj1WVkgR'
    b'p8lL0knprHRSr1QnJUXKY9sOsFnAZhmbr0ivQPOTmkv7X8H+3038aVJqTBWnc7mEheKcaxVNH7hYCharpn9WCp+vhP/+nESd7qDd'
    b'CneaJGr+EN54KCmkpBcD18MpO8vRSjtaXyZReyvqPYYx26pYAQwNWp3+ThOH+r1O1OxKjWQvz9R9aMBeU1K/txzd2IKFUvj9HuwA'
    b'e+FHtLvS3+sN7q1E958wRqRpJGCbAfFN2ywGpgHrJcorLADCqMTJl2BOqeYUA8t1+D7v6xWTq5KaIJbYNnUHaKSVTa5cIZKUUvk/'
    b'fNQ2dE3SlZ4Z1DxB2FdLlmPIHpqCElMtp2jXDNOXvVwOSbEtkGZ0bRsUSUBGECt8sEGN30gzW3RrTiB7NUdwKfaqOWrg1YI5YMqo'
    b'AU+yXiwqi4oV+1QikuW/YZZANyDV+7XKrOnJizBL08hpMJqtl8tUaXwICVeB5pQ1zSdNcmKwwVRM6hyRxdJzoO+qRM4SqeRIOfhN'
    b'j5TYSAAj06OjghQXAiiynoYC/lU9O66UHPyDrQBajdwhfRh0+4/0WduUfU8hdS9rPqsOojjmAnlPr8p1T7UMX61AU7YMrpspbHEn'
    b'F6vKnlur+qmVwpS4dJ6umleWkLcA/teBs5iAz/Youd6benEutY+wgVUi8sswi1qLapVJP5mxEdsQOEh55wL4kbugXnx74p9/u3Dp'
    b'wgfvg2FcMHbggwzTKpuZm0zvwwRR53SfiwAex/t8M+B9WUlyWUbKwANfUY5XxHPKqgNWhJ9gVOMOA6IJf8GBejxQFwN1SskyctOc'
    b'TiOj/FkdzgqRHcVQ5qnm0HFm8gaYsmjrvq9Jln6KnoNTMFUq5P2q7hTys4WRJaeRH5stkDEysmRAkw1YhbxZEUtHluYbEkDrom1q'
    b'0oJlBHNnR5ZOj4+/6owZjRNAbMyswB9YMwYbFmbQWX9eviOlGfTcBfSN856nL6olz63ITEE55llTXKvlacr9TD7wCvlgjvhFtwqb'
    b'wmoJWEUcEtoEVoM5mGNAP2i0AVgIPQbvASFlULACIwqKjisluiY7ox7PsCp62YynjMH+Mzn1Y9dy5BiieETRGJ74Xk6p8zacIKXs'
    b'uoYWqIEzGqilasY4LkiixV5u2QFYNnHylF+TkydJ4gv4dZQDqLbplIO5DG7O5H2To11ib90zCAoPSA5WmjtTiO7uhne3CIP9aAMC'
    b'z+aDqNWGVn9/9Vx+DKbkqxkKVaQpFfq99WgDYtHNzuBem0TdzuDLlejeWtTskMF6K9rYg6BEfl5u958uR887BEIXOFR0cwtmEhHt'
    b'Vto/L6/nx6oFfg7yASIQmtnU0SoZixddWypk4iS3d3ZGZosjZww+uwVRcHBjjzDejiazsYsx8tFyZhI6AbYYe7OusQh+g46MTkI/'
    b'4ZfKICQaOm+6bbu1AD23rgZVPJHJRuG3j8Nbe/BNbUB1m9ZWHjIZ1ynzpcy7eReJtm6TRCxGKPyiGRNi1oFWQgRdMENExVN6JDtM'
    b'A2jPDEc4NI4Jx71ttHp/51n4xTqfTML9ZtR5jA6Fmcm13qDVpT4Q3bsOLhfdv6PONBg4AAPMT2OdHe+3vmXEfnubixTdPQgfrYTX'
    b'gPZmm/SfbYfPm4O72PFL7sslYWQA6PCsojoIpAzR1jI65cjSFOeIQO4Uq1dSgmllSooVJSn16WmOWY4CiZ5WGIZZcCzPFBDL8JWB'
    b'KpU/NkkRoKIR2wOZ4ewNVteibgsUUwH/ic9Ae6v/9MdwZ5fgypLwCDpFaJaCbwJajUTXM4dyAJ5oYvyve4ru6Paib/nZPADSGIAt'
    b'MabCpz81hShWqdYAwhRo+lXbCrBRcQ3TnuZ7X4FEJQ2AsADBH9MiaLpeoDtFU/VtSIvlcWUiA68V/TJMfU+HrAya8rg6jv9OK6qK'
    b'a1k2YWkFOkGf9WVLhY0D/fyHuWw64unOPG4aL5JLHG9n8rbFrJMyGk7Hg2qNno7txQ1Io05JtfVZ084NRcihoBhzVYq5ehUC5RhI'
    b'kg2UGHjjOQVt/Jw0CvWD1Ej1qoH7lnXZNOSJHI3Q+TFg+5iYBMkirXI8SGjKYN43S5jhQayBfjmnkKqpz2uxTkGVOJAbis+YL/ka'
    b'+HqnCfUMVg/3d8NbPWhHrWa42ZamsRiw42nrB9G3P+IobSAqRa11/G5vhQ/3ju6SMn5hu0UNbCn2nqIclmzX9WRr7DVIdiXy0wsi'
    b'jYpdp6wTr2UIzJp+oKEsUB8Y5uUPSjJKmhHMrZte3TIXtNiPRU/G6zR0zorl+1CwKGTBCube1ioq/mJE561SlQ0BqItRaCYT8EOE'
    b'/l+JywzXhlE82gBc+/oAAJOwAvAXMG3QWo9uPKPBAFH4m41sWGbryaDVBmwMHx5AjbkZQdEHGB22VnGjwRef918ATndbYW8Z4ocM'
    b'3gol5Vp0fZUG0yRQu/bQSfHxqNAGuKZrZzl03MDEjOFLDBmDq7vABpRlhIa6BxAanlAp2yvR3gM6o7Ub3tzn/ALzJLx1Bya3owe7'
    b'AOw8fAD3nfABQOS9Xn93OVwT8oU3YG776uDuQyoYSLrSJei6j1ZYANoUFFCe/zX48KBzRHAMvz8ADdHg2GlG+79kH5ErCSpU5bAQ'
    b'YlZ07zsaK0Ht3T1ukThN6q4B4zDE7RN1r0adA5Q97N0Jl9dAo9sQtdLmyYYftwiVsk9ZGBoJLBsqeqJ70KZoptHi+RFkDtdvgYb3'
    b'cJeJaH9PoazBx2vwkXEV5A1VP1i/gy5Ajx4F1zqAK4ZCCquBFSAqjizBAZetXANPMU1kOKK9lkvqiVOnLCcwHd8KFgFA8fhiXaye'
    b'PjOqvj7xan2MHmjIVaCnwTMpTuVMDMbZoIdhMKWaAg+k6BWbD0F9PS5AHD7jkIzsIqTkkrhMkRp5SMMx6IEhchJ3jzgB0aefY8bC'
    b'nAesB2n2bapMakA8ANSxWWrSfwon4zH3KjyukAWEX3yGx7e7FT7Z5SMUHZob7Nw0gQCcnt/q3ZhaLSSpFb1eItFXa5DFk8FXTcwx'
    b'wF485YLzGD26DSCDZw6YhEPLfD7rWpZjW455ar5q+SLzYZNZgrsS3mqL9CZRtwBigbsfArUGLUTjkSp2JcZIB+ZD9A9lzsP039It'
    b'e4h+CbsO0T/WonCWn67wKkiUP4cgfJkcJ/rIEg0sNPNE3B5ZigML9inphfeuH1qIYefQWhZzsBu9hufqDDDAtOBFaRDd2EM3ShCl'
    b'+XWa3XYKSkVVF7vfV2uQAhCc120htjMKmbqQIlmvHe48Q69sHZAjnfNwLkovNnVs0nz02GRU+z9TUYXM6r6ZlO3pwO9oOAYl1ij9'
    b'LTnpQd0OaF4ArLuOoXuL54265bveIpuEN6Y6FvMOMF8HLOM3HlZJhu7c0A2irkGnGgC8XLmCLcqOT9vx7WCK2HBVEcx5pj+HZ3ai'
    b'wCsEVrwwrd/p/2cP7IRF0AS4rsgOWGYgUgIeYTa3B22s18jr4ycwPkWfXqVEvn0yuE2j7GH6AFI3O5gqYAQLv9xSyJE3Anij8AM4'
    b'WMrpUoHq6Io/K40oz0Xdky3aeSGYVEPHFuqCeNjrgFAChAHX3jqd3YndBVEXYNjgZG+J0Cmqye0S3YrTThQZ3e9Fze5hwvrRVPXD'
    b'JIcuFHgxx6/6fkNCCfxsbuOJ7u8c8IwDSnIO2ek0zsEbMV6TGoFQNzrAzh7ll/IHI3nDOAr4aOZFrS5yTEQcoRGEsJElGWsfJxeH'
    b'ztO5xokqy2NWBSaBa0FpQKJPN6JrvWjj4KcXQAjgFJlP7qnAflCECD9kXj0MMoYhkFsI1X+2FnUeRPefEMw6mz8Qlu4kYvELjk8/'
    b'7/euYuwj0e42YiDmd3QqaJHudm2bsNcFlretJ/cs5MIbFEoZg1T/D/l7ThpHf41V3K7bjNPiNuqaphmCVRjf2IVsGgf6vSaNERSM'
    b'aTL85RZGanaS+C5cpaxA6HWizXQy8fwJ7Aaq3gG+Wnyv/v4qJrvAMXSz+5/uoL0XPloV4YJpn0HL8SKNGfZvykVSqIcJXuqzcUQM'
    b'ZhpOfDC8/q9oP7mkatO7qPtP0HACLDa3uQnZkAhd7DolATmqunZ/p6sgKFJvoBoMnzdFrL//GOjS7Cw2axbi8oYZQErhZ27dIdnA'
    b'u2XIW2qVCkSRAug+etoOv9kWwLzfpVm4uLgDFBdTAcovvj1BLr5D/nDmdRH7L/z1osDtfVoq/BFHBq3vAMJjQN8jE7+HbplrYWIC'
    b'Pn56wR4FRSg4A305Whx2O9H6XipVQFtvrGbiB2pbFJ2MU6ZI4GZYfZQaCVeXgZNYrDYH8/BhF28rwzs9ChnUiY9KGLgqfzF1MDx9'
    b'QR5KFFw30Ay3WKuYToCX5m/aJjb/vHjBkCWaHJwSiYS4RaHvPrgQXxRf5i+e5yDuOxDtL9acdLdKXwou4mti+hGKbe57mpgWL1bq'
    b'SadYGyc5WuqB6vz759/9+6ULl1I8pXIhZE9FIn9BWk6gSQzlqdKaG1A299Btm704DwQo246vYW88C2+ugFVVaZKz3cg8URiL+ETB'
    b'3381TePvv1CMDT0X4mvh2cxMfpeIc4+7Vjx7bJLHb0tQOMtxTO+dj957Fzg5/HblQI5uwybwF1It+nqUrWW5HtgxQCT5YPZj4FEF'
    b'XXmW6cv8HV68OFmGQheyK9zZWhCAP6HQmsQ+JGLoAZQ2+qkqGA3LWcto8C2rkIz5ID3tBB0IddASlZLFOztK5ojqdEi2smcZEr2k'
    b'NxYbmchP1fJJzfQWL9ENXO+8bcvSVJqxaSkXv5yyHbUC+1V1w3izDuK/a/ngMaYnS0XbKs5Ligwyi+w0tiRfhLR9E6yhfwjUJ/kR'
    b'mzyCF3lmalhDiR6mZ5CtYs2X4wfL+CU68fnz4hgseaZjAIeYluSW+HHR8CvmoNGYfKmRQ3L/BVBLAwQUAAAACAAAACFcV/oj1T4Z'
    b'AAB7UgAABgAAAGFwcC5qc6U8XW8cR3LvB+Q/jAa+w0y8uxGtQx7EowlZlu6EsyVBPFweiEUw3J0lR5qd2czMrsjIBBSHZ+gsOZZ8'
    b'5plOKEUCFH8EAqKzJVtGnJf8lDxyl/8h9dHfM0vK9ou4013dXVVdXV9drSAIvaXXvRs/8zx/XMZeWRVJr/IX4buXZ2XlveIteUkf'
    b'Yfp5bzyMs6qzHlfn0hh/vrF1oR8k/VCDl3FW5gWMuZ5k/fx658qvT/39yrmLK5euaJhJUiZ5ZsP8/sLKhUsXNUwyHI2ruCgB6sYw'
    b'jrLTnn/44R8Pvn148PQjv+UN435CjbPH92a7n3JjVcQxNB189XT2cHf67t70yTNoTZMsjgoE3Xl4uLd7+K93Dr696W8bKI/SpKKF'
    b'igjwGQLo9PYXs1v7swc7s/t7s28+nn2zDxOVW2UVD6Mq6eEiX+8cvvdc91UFdAySuI8LvXh++OnHos9YqIo3q7fzfpzSYv2qjmsx'
    b'wMUf7E8/eHz44ZPpw1uz9x8fvv8CCU5H0PX2W5fNCZNhtB7rGTVMy+tlyJ3X3vTOXrxo4ZBUaUzQiA1y9Q8f8CLe9D+/mH6Aa9G0'
    b'SMf9Z9P/ejH7/KbuGhV5f9yrSux9uH/40a3p1zve4Z27QAT0RlmUbpVJyYQdfP29d7j7bLZzX+wCDnr3CTDFm93en33y1MRrGKPg'
    b'EWLQ5nn9uIp7FbJz1Z9+c2v673/0Dr66SWNv7cF8/uz2Y8DAE30gBgJJQNqbPXg0u3/TYwxxQAfgdrD//Y89pOqrW4jC4Sd7sL+e'
    b'M9OtvdmDP0xv35reftzxuy3Cpoh7UZoiLrMHTw73dmb7XxyHAzfO9r+fPtoXHDrcBdjvcHB9hREsQceCFgGReHpz+uEOLnLslJJM'
    b'WJ4Rwm4Be//F3BUHC7jU+QUYf1fyVK47+xS4JyklHj16CiLNJ1BP5U3v3fVAPg7v7R88vQmb/cXBf+950/c+mt3fgSmnj+57C7NP'
    b'7nrQefDdndm/3Zl9fs/BIur1xkXU2xJkH366K8iePdyZffVMbJNF45/vwU8ULknjjjf9/MHhgzs1UgUs8e7zf0HGffnMHPXen2Zf'
    b'34X1EOWDr2D8u3uzvecKQ0DQkNAeKIekH1WxFlIpE4QqIM26tCrGsaKuGkcMY4oKnvT8OsLCnw7AVxtiAB/KVfNUCuHauzV78cge'
    b'WIpB4ryumgd2/qiJQ1cZDUepQRSjoKntYINNjtHJTUKGo7K0kWf+19A4YWJPTDRnTFMHwQraFXqTJL4OigSRQrUIyg++RnExyIth'
    b'lPVi0l9kO6CdzQTqZ9Tx0MAaXgxMESId+RYXfdCcZGBQH8GnVESoU6MyPp+kPDUTLlovgJ7KxqngA3NUQQpUuVVBekV0Xf4ELEnV'
    b'DaK0jKEnnsTIZvp0hDAfZ1X5xtaVMdrPLL7u/V0cXXs7GgVkg9O4Qh7jZq52GbUr+jMbD9fYpOJAMQhGDcZZr0KLHLNVD6poHQan'
    b'sJ0XoyEgNInScRyKDWBE4hSmUR5Br4hhj87p4YQN8HTgBWqeEAZ11BcMV781MK3knVgixtAA5N7ZPKtgYhhC/YtCJ1fjAnHGz22T'
    b'jLVxVeVZkEZrMTCXLF7Ly7OzadK7BvsAVOKGNtAj6fd5BlRDvphAEIQIbY0QeQmj2su4OlOB0EB7HPhRkURtwgCNH/41WCJRsAht'
    b'GA9GoSxJ9BTSarmo3z83AWTfSsAryeIi8HtIn68oDY9jUz7CP2WATMrXrkp+wNxFPEqjXnx2I0n7RZwFnU7n0tpVQKADCxZJXAYI'
    b'3xmCBAWrSR8kCzaxS8oPJesSTRxkJDvgHYZhbe1+AicyEt6jd0NiKZwKz/de9VZgpWw9EEKLTifChp1R1F+poqIKTsH2nPTDRXvm'
    b'sgiMCdkd7RTjrOwMwNsMClKDHdIH3tLSEmsX8f2LX0CX0B5Gp2yhblIcRid9u0hMLCTY3/1BSLirkHJyVxkloxj9qgaCaXy5umoR'
    b'0DLXaZn4dztX8yQL/Hf8sOsuspFXOe/S3OOSDNd9LZll0cOTykRLhxHEpMtUaAlO8UTbkvAqep174El8Odv5izf79MXBs5ueMmv6'
    b'sPXjXt4H8cCDGJVbWc8/TtrLXl7ErF9asOg6u/ynJFl4LE9cJFnrJOX5JAONzNBhqKTz/25+7Lu6CvfopPfOO57+XFAjhAzzPBaG'
    b'DP0rr3Py5IK3zJ+dKj+3Ocoz4GkSpcFroXdadZxPNuN+wHjXjxObhQAkzKTHMBadjYi7FWpmJ54t7Fw0drhHMQIEFCdb3kD8yehP'
    b'hX+2BTUwmvyXDtjfc1FvIwiER+AlHFh6vVVuASpxEZCIuL+adOHTr0Y+kOgPMh9JdXsH3FtBb/fVV0EsFX4a85IxB2tls7dXYxEb'
    b'9N8jO00+MbFAKFKJJCJ922icNEtNtqwCQL+rvBErUMFJqhHI8CDrtnTMYDebjr7uGQlnSLjlr3l/7WEn/yUAOd5wmKmnAoSQcUm/'
    b'7KRxtg6uJM20Lc4+0901acBQNcejB1zOvL+Bv7ChJoAQZc+cgSRbe0M0FE4rDEdlDVMI/E/grHRSYNb6BIMFHEoYKKk+Rbu/cPIk'
    b'UEs9oepaIJXwc/t03xCnmGC3azs9HqEjeTlKijKwtxn1DdoH8GhQQxWBtbUjGAE2WXtHE2IqWTk0cizQZO+SbmiY88pgPpj0JTFT'
    b'p0z+MUbNgPOtgKASXMjNCGaOC71qA73jc0WRgy23w54Lb3oHz5+ARqRI5vbj6WcqmJNiz15e1YSxlFSm8qqn8BMmdVH0IynQyy4J'
    b'4l3x0cbjiOhOxOfV7lHIUrT453sQgHgHL55CCEgB+f3vZ9/tHe7uYWwy231/9v5zhwC9uYg4LXTaY30caDxg50qjWSgL3E/VOuHW'
    b'qwQLwFWHND8YIDg8E2iYyIarXaHEtusKlf2tN+KyCtZy3B1TjNagGbiI9pwMOdt19PaPtOwh+FVgC2NQkS1vjbYm6kQj7/Ulbw3/'
    b'LnsRnIM1Q7BwadwIngQjH9oIn+yoHzo7izghaoHh9IDLYPswJCP8e9H0AKiDfgme1JBYFcuC1yWNOv6WOR8fzHvWS8d98A41vmBv'
    b'DAdGImg4RKFe1LFoEBDiL9LY+iC/gt4Goe+HHVtPSbIkHDG9BkWtGoZY1SYcaqAGOwCUkZ4Dang2AMoKrz4fNddJ3cjzMj4rCTZ1'
    b'ls2CRVu18XI8NQehHp9dubEQYTotMgZ1mjn+hEaKONVwCkNVq9DAWT8uLgOxQf3QcCfnI13NK1KfihckzGQRKDy2zBPFtmrEMrv0'
    b'p2v62jDajQYbNgI8j2QSqz2zY0ljBZ2ZXTW9YjJw//stWTiZkLZdagaZ3rkJ6g0NnpGRXTUkQ800x6MFVHvReH2jqiM5WsTetajf'
    b'JgIbAMgzUPMM0mh9HQy0CxcIP4IM6sHTfZ/mpa1tR2lUDGsjyOdgUHN34gHqPrA3RixjsLJgZc1hTAkssRomIaoSZ7SAUF2rJy13'
    b'pTmeADw6TkyB2gpo2oiLvC1UJNo4I6qGqUBtog6FX6HnAvNK8K/iptXtBiyMggparvz6lHflN8fELrjT+UZe1DeSryFWDS2lpYYN'
    b'LIohsU64Grw7nHfmfB9CiI3OQnv3lFpqY1xeW13k322nUW2EHtyPBxgbwVa85BQL3ZqyjaBnE4ZvJP1+jGf9hJSfRVPR1sAUlPa8'
    b'REvo9UHZ/Q6/aBTqSjiCMTVfwO07mw9HUZGUqF8X/8qULnQGfhtv2QrBL0sKPialLfxRdo0UJW1DmSZgzUFsYDsNo762Kufsem0v'
    b'0l9aL1FTG2fzw6ZsC6/DjlzR7McNo+KaFYNjelUctWVKdF7DzQIvhgjRfhYO7FBOC7VCAlLCTvZsf0fqOkPEpYDLrsBYw85p4yqi'
    b'hdO+vhrINww0nsPwosYU5f8hetIta8gbOdtsG5lojYhSPKEGdFKY3/xp2ZCNOMLtpB6Rxfzdb6ANdjXJyrioruTXpdVZpdu6F49A'
    b'1Xuzr/amnz2BqXVqbMJWWpuSsKuCYkoA1vcQ2GhiuyESjiJdCN3oqnK2sZenoLERXXAVR2BoA1CYpvuqnNO8v+VS9Aa0SSqcRJ40'
    b'a6EO4FeTocCh2yB3lMKnVeoc+hF0wXRAF94HuGTVUDU4ayBLltrMQEp0bXfiRyQCdQ6Of9Wyg8lQoap8Eis0VUpRpx3cAb04RRfL'
    b'TFmbxw3JMr/nqWmCQQCxvvgTOBzxatFAMnTDAPZ6616pxny75U5DzEAGWVNJzplEA7mdstoC2Szj6nIBUlBUW4HfboNhX8d0N16j'
    b'makAjv/dKcxrBHG6sd3XYChSLKBnoQPOs5AvBFOzbTtHqMFIudqZDlazYqoZGh2zuDbt+Ay74UnKTLsQ9flHkyT9J2Wb7f36gTIt'
    b'FNAR4vyy4uv7ddm148jjpNSQURpQo23NliECa5Mk+Q49UeHaWSFx0KMFEz6OFWxDrh2xXpPiqdYpqyLP1i3N2cJFWsYtlegVaWrH'
    b'kK7Nt6IiUIuq3gbdAlpWVGRrlY9v5jXYTzfNzRAnIZeIx7mJEOn2C59VFJeU8+AVoPY7cYF2lld1n1Xfd2P1AZeHUEGEVZbBwRst'
    b'ajjMbtkLVgEYM+hrKElgQyh0vYhGpmj0kwnuCGO8XiR929egTSznDgALz4vxtWEpB/NXXT5GkbygFLdmfmjIhtmtaJ0LoaMUkBai'
    b'S67HqwtU5JYJ41vUVZBx+Oc4kZrxwp0s0ZVk1pMPCYiIL+0/qroGMWYyf8xRykNf4NO9Ed/gL7opFER3UWY6RLjZoFgk/BKPmKdY'
    b'3M0VAax/xMkXGyMkn9Kafst1ykX00T4V6pO/CtzEKGCiPc8N1Pmvz18F+5flWvBB7OSvYUJKS0A0c1uvbQrNWt2siimjUYPxw6Hz'
    b'lJTeAKmkdE2DqaB0Acmqu9cYgxpJ1RNyBojbhjELcfOOhq5kyJFgsZYBgHL7mEYzUmNaqZpHn5FEnB0rr9GWRv5avNXyVkXRQtTr'
    b'xaOq7DZZe0oHOVwQ8LYSbTibHP5Jo8szCQWnCibEEWo4OYBi7dBwOrF2aKzTIidYoimMAwMMgO6qvsrcMyJNH6GOOss1ekZerYzb'
    b'gv/NjpfodIag9m6CVtKD21U4JQ/OGW0JOWqaGkDRk0TeaYl0bJ+GthPJgusgfr5vA4+KeGJPLnsyTLNaPc6q3q+816xcBwV6Csh0'
    b'JZO+4UcyMuYBg5FYkSBX7sdVlKQN3FS7OcLdjIejaqtNcwqThFWHB395hhWEh7vPpre/O9zdowpO+74J4D55z7xRUuKwKK4xxP1e'
    b'ynVkatlBsj4uaDHmHVY6SKtLwFLsuAaCIoq+aUJhgl5EO69M7ZzkX2ipA+ZIgydAeICzOE4rZf8ZuHYCNk6JNQ2ZYwRNDEdq1nGC'
    b'dUT+hTdlGpFARWZD1Scy4qjd333C9Xrs87Xq+VeaoQubGkGs023ZRYuyXpgK/chDcTNA2FGGNK6hzpgKFeeNm8C4rpECEIVeA2AT'
    b'qJvxWpO2xDqZoxmunXGEPcrfkt543VdHFNBYrkV9iCbwiwwmf2J5pAFjps1EvsycchilqVgPSNJ21hYHRLVubI8+diTaLTFR3e4O'
    b'80l8FiYI8sEAlLJVIOOoDFlMYsp24iqNC2ASNo/XHPNMLWUoGRU0VS4CP3ebuui9mXdVlgdnX/LSbdglUQaHxXZ062uHQ2wddNJX'
    b'WFpRNSvT9UbFp+FuCL0DOjnJxyUrYwY1tDqDymI8DcELoVAIn2FQ5MNzwm9w3AiBje1DcP3dQDgP3Ojmk0ySBqF9seB3TcvlYOXe'
    b'qhoMcIfMs6SSsz/CkirGDuKC90ZN1mCnjJ0Fk3kMJG0VAorzFtQJNO4tMbxtnJAjZWtB8zalJgXekkHOsv6NmJ02zbw50jbzaR71'
    b'29zt+BcKQ+1fOK521F+hgU4uIOkfKbSkE9gPPiESrGa9n60ezDvpBmB5m2ICG9fVGJL90MtqzMmtpAkoAbo8x8/LwIWkp1NFFhuA'
    b'TcAws5pSP1CCnU8DXXDZ0uS4VZnIzCRbx1uKIDPmEvUpGRY3vZX3ojQW1YH+tbz92yug528Mo81kOB6eLyKa6k2q9jvt/XK7vgaq'
    b'NjEjJYXycTUaV3DcVe4XwzeYXm4o5afqJcYELCrUTcxFybcMEQadcZagAg7EtGjBjHtvX3k4jEjtvDul4rjGxbwP9nzOmvNsISNi'
    b'Vl8pOsXK8ww3J6v7bbxgonc1jPycSyYlN9Z54DseVjckKi1vvcjHI6emniSYRXwA1IKTWWp3ZeDe59Ep4mmoTHPQoY8wrF1llDEj'
    b'aPgxoomSkoRymwabCXMBMt+DVAvqMQIdLK8UvS05j86E2NFlvtngXwmc8JYnJMfJhJHl8YyDWSQ/L/eawRZixTcKM+kmma6nJB+3'
    b'y/r8IsrWY38RF+1sVMP0PD1L5JH2KlgMKKvHaIO5pmyYIKchoN/owE/gA/wLpwt7ok3VE21iT7SJPWYumEfDv4wVD6F/l6gZDhD+'
    b'+6q3ELf/Fk4QdDGkNAeTRZFTjkeUrcq2/EYAQ9Eb09sUwtEw+cgnBRkJv+Yyp1HJsIYx1B9WB4qaQYv++vsE3r15uTk5lacX7Ii6'
    b'aVfx4wOro/T+0ciby7V4WO1Wjuus+sZBX6yjq480fLS8q7W7NjzYZO/kKw+zU5lY5IqwslqWrxoL0lQI1XEkUlCn+kAyBeJY/rgo'
    b'B9nCag+KNp1BDatKedNgNpTFahrSEiMx5yAeBa0ka2A511uuXoTZTASo9DO20NhWv7eN9iZjbsOAQjKS2OLuBIQAGCO027rWbup6'
    b'EEY13AmyMWh2Y8Vk4vp/jjkxUbUsCseenvkWWsDO8zaMwdUGDN/I074+Nlgr11HtmoSRQqDdiwpyHkXSDVjSyylXzbh0ZICqwlcK'
    b'XNVMKVbUcZrGvZBxJhAXMBBqnD9z4S0j0sWmy2dWVtxJ6fatVhfFcT9PTR8t75fhohqliJ0zUvXTMGtBPNxY9kXXdteTPtUtiEs6'
    b'Yz2zBP0VrGcQE7IrIcen8aBSw/XOGGPVO9IrUmm9kedpHGWB7e6GGFWcMJWeWpvVXS19KGZctEBU3ZSlKWFqDe8EFQg4Lut8NNUv'
    b'XgU8vTn7538S2Tm6n3nxaPZw9+DpR/R6+uHu9O4XuvpfOfHLRqrKJdgudBP3WSgwR62lnv5bZ4Kqk8yohVrQ2PFDFV11ZvEFYxiD'
    b'kQzrHnczy2nO5pZiF3aJpH58a+U/FPm2sRbFQmY1lz5JdEnupuKMRJyRTpKzMqJ2KtNJZKoElrHmUTks9tWkomy+ubmAJkBpOzvX'
    b'0kg/cVVHiSCoTZEnR1Q6XnVzvfYsYVPYqXxyTDwMcGuE8gRHjh4MS8p+aABpVkfb74uw3JkfHW/LA2UlzURVg66K5ppTK9shn6do'
    b'IFV7T+/PVLMqzxdUyNDrH8ZxsbVCmZC8OAPxrL+KRqCNI7u+LqqK3OgkUsZCLULF/V7UFFL2xgUwoqKHAlQ4K2oxIxBRTC7Og3fs'
    b'7rFoIzdNtNf4ovPId7T6rmlI1eiiLMTIcyHKbboCq5da0/+dsUrs0hebMBwrC0tT4+qnGkZ1u366AIYnJnulBoiJ0nqP/bKAy1Tm'
    b'gJ5gMULjwcKi9Ttxr42PL2pUCbkSV7yf3ffOXPZmz/cPvn5I/+vD7pesh90+karXfNNP8Nu87QZiXM2EUho4hf+IrdoK6x1/WHNe'
    b'GuY9ejYe5psT8cmozaQ3zDk8+IhAnLIjBqmDaPgXWZ0PegB2G09JTxzFwNB5WOEMa+JNaOtgPaJBSYRzSh1scEVhaHiqZ0Tjcoen'
    b'CG6I/2fBfmdMWvfKODstHt+RMNA3PumQ511P+xYwZxnPMQnpZhXc4Hccpw0dRwxsqSfQpz3TWy70WnWEGl97VVdyVBe21t6ISvQk'
    b'0rwXUQIFv0WacsHKUzJaMk8PYJeuizv2skWzhHC8aLbTlkZAFvMiSFKZDMcpudVGGaVnyLF1rdH8BAdr8wPryoa5v0z1gMsywY/O'
    b'DnsRDR21SKT23O8xOmnif/iZ7t2lO1n6Lz5IK/zpFv7nKrP7/0N/bu2517NMRv0/oxDsuxZvlYHj4oga+7D5MSYmUdSDTOMiRT0U'
    b'U/8lCL6HM29a+IWYkBK303oa1jLeCNVXst+GtcxnQHVg+TrsZS52RMGkfbHDBaDmtY4oCTXucyXtKvFZ+HTXyiRjZo5+cJtJKRYe'
    b'0Q/qsghrSbfEun3FLbiGhfym1/AKPixt+j8qNigrB67nhKyPLDBBMjD5Q82dKirWY5F4aKrxbCjbVU/ujlrTKGiRb5K92FnN0bVW'
    b'ZbBpROf//xuycEY/IRVJpiMosYo9XpIEdVfaTIJZheOsIqpEjiNB3QS3F0IOuM1KkpcevXDELeKxpAp5arqEq9FtxxjWu+bmSMKK'
    b'IwQ0uao3fvpzyR8beBwbdGy7om/f+83fFk2tHquSBceLs00k52DryP1E5/0l0RCW0fbmF23TuB3ajkV9ajS9StykD6Cub9Tp5Yzk'
    b'Sz7HBZ5ez4tr5SjqWa6fEAq1XTLToh+3cVJbeSLStFfFFkS8bNchxvV6WGDoBTHaYtNdyVMQTDLQ3LU4FxVayRaeGjbz0HUKsNkH'
    b'mP7H92Djn9VtPWUrCB2Q77IUgcz2z7ZDpO//AVBLAwQUAAAACAAAACFcvbYAeJlkAAD4ZAAAFAAAAGFzc2V0cy9zZW91bHRlY2gu'
    b'cG5nTLhlVFvR1gWKuwR3h+LFpbi7u7tDkeLuIZRgLe7uLsWhOMXdLVCKu/vj3jfu996PMzLOSbJ39lxrykq0moosOgoxChQUFLq8'
    b'nJQGFBQ00scFh4Tw8WSeuyLi4wXaXUNWAqpmkvTw4wbOVlxZHAqqPh71xRz+4x7ZVU7fHQoKo/8/F/SwS5kVFJRVrLyUuJaPyWnX'
    b'13HtpeT9RzNL3aiioUMH7xJ1bRC9CtMAse6j8pmdkQ5Li4UvS6V121fdGK+O0bxpTqaIMJBRQ8IeZUY+ODxUDpSorlmGTAHAboKp'
    b'J4rEWriALn8US2DOw5ZuiU4gJC5PQE1WbrGaem/JeRf5ci9yv7fuPxWY43/e+D472+ad23Xvu+Z42rxk4n9aDo7uC4si9ztwnplF'
    b'pAi4ECywlWY7fmea8Zuxed2CP7wPmgmVUhAs23Wbyf/Wbt9iV2o31o8p+pISV+lpVLPrLiBy9xsWc710K4bC7+DZ+0GEk5PzH4zp'
    b'81nuC02aOpgxJ+hC/zVIuUkajiYXNxsnkLad6knL4zhRlvzRaDhP9KVf9MUIzfgl6kHV7zH40TtdrlDEOLOdqsZd/yb/IOmgzvnU'
    b'mGwJBKCMR+m579jyhaAGRYDBYAGxeJZPHYbjIN46jSbt93jQ5HczBUJuQgIEVSUMWD6cQ0aXpw3G6vRR39WF3LP8pPuUgwqkfE+l'
    b'CPwGg6nLoriY847zbsHXMiIiog0xNuahNtObgjS7wjhZ6VQpiv6I07Sk9yxHCxUkhK5PEoV5UaI0AsXtqgc+csPhCUHnOL2d0Xcl'
    b'7iJT07CnEVfz/cK9D3yZtVsKcpc90c7fa0BlqeZjzHZST4GpptIyMsA6MTTP+LSEfJh+OEIEm+70tK5xu+gVDYFHKfajqArYEts0'
    b'ceFjqTEpVcZXwfut4Pf3Sc+bXJNnRYHPBfc5i2rdwcPzqGzrZ8/yegmT+jFU76laU7o3/tE1wRSSiAuvRQd0xdVYwT3VNF7oOdDo'
    b'iNC/Xzcc6LjzaLVGdl/Q1L1eemniX+rjFBuBiRznYoUElkLUCGZgDMk5kpZT38EkN1yORVE2icplKgNmC7DqVEcr/M8pIha5s9QL'
    b'HwNZtCLDGxLliPwhz5zYfQf8EAECe1JpJHAh0z0w5xIZLqlyaiSNZbp1YYRCM9z2Uyj5HRNaIqHUe39CWkQE0hpMWHjn2iAts3HQ'
    b'ZSvxMwCMhAGXcYAnjJqB0XcWhgQhmDINoii+dzf2WDUY1SzoMP4qM/QAY5OHqBUOnHFpOuZRtlfqlrfOWXI7LDJ8wyL2m/S/zcmZ'
    b'wYJEQ99pYGM8GSOhBRlmSvjkLAquMvhlCRgZywwdSMZ6RxO/oJDZnywj2nB7OKJQxEyWJe6mhtT2zdYhjrtsD7vVykmWpjENfnLL'
    b'vrcOnWG3Zpa4FivjXDc4EuDklMFAPZiYl6tHzyrFSl2wVm8TL908t9dyTp2yg+7qZ1NcFinx1rYzD4qPRLAxR+WgXXP8apVYOTKS'
    b'JlhGtVModh7/y7UwVjlfLXrBJ3f6vN6ps/28Q8rH/ruN6Zw5Q/79/YFkvNDFfnsUAF+enxsZdZNPs6HSbfrbJRi8Ek5MrQmsjblA'
    b'bdX+xZwUMSCNJQJv6aJ1rUV/tjgukQVUD3RQyfPXow19bo1NWddUKn7qItiS7Em/Xal6v2+zkxm6yBsaIkYkTfs8i+SJlmpJXOjP'
    b'9u81nvFrcZyiUZVI50XfaQ6yWOyZ7zh6IVehRiLKLkWPZ9fc1tNiy066tOrjfFb4ff5z7344426dLq04lcIWvOH0ZBu+ExEOCs/n'
    b'TpKWGFcXFfQLnKBMwvdZqPRaigxt46XfpZRVLwLOXt+s9eqmKyV8pH7R5LhXx0SGJEwLJkbkBYkeatLAI399UeSNnryMYxkYAyqX'
    b'KF5iB65Lc3I+RRGG5Q/YzCTPc+VztNaLl7UoTU18hzde0h/WyiVMcaSwhKSoaofBDTDbQQM8uX8egW1f/vH1/Dln/YyfMcwOH3Fk'
    b'hOK+xFNd+ZQCApSMh9HSuK18jqh3b9kcDv/8I1GdjLBl3kdvMSDaZERYzTfL36CpIk4fKS0eqBBY8GrRbRvIlNc0qPCM0JN8rv7a'
    b'8y/nsiFOOLZam9y2smk805IrH3mjoW75r0UjFWWdy++RziXP9iBWg7SjvrrRi/BIC0h3jSUkonirSnNl5th/PK1Urd8qGwbsx4uM'
    b'wCE5S+jcS0ttw3rEJdD9gXvFOZTSIcebPxIatOAQORbTuxvPGdtxq5zHUCwJUGP3/Y3sKd4hsMfxhKT9n/hRjjK0OUnfl6N/j22I'
    b'NftzzVATUrcNm5Ern06kLt8UiAelvZFijGlpCrGcxYarqaRgr7D6vqmGJK2WMrAm3SWnkd/yNcERs0minMkvBYe9CLSsxWZ08hvU'
    b'y8XI9JiWEiSUqm6PuVEb6952nd3koyAttEyeC62g6DxqvSaw33mLGLxNvtw1Zi/4m6i3hIwSWoKoQMAm3Rs3i06N3d4hMbGUVW6E'
    b'hWa5W9E84IgfXIk4EX3hUUF5UqTGU7B+bAY/wHw/D/pZxPIODvjrX2j235xWOQo133m3EpvymOPP1+X5SEgLkTJNOrgxLR5/ffP3'
    b's6ztpnmmB1IulYpdssGTQs8Q2gSuf4zzSHa0VWUvDMgIPGmqr8/fiUcM+12bQtu0gn3gvlUXfWnN/xFHRpm2Zb8s/p2jIYgrq1XH'
    b'gmm0rtPvnvK+8vkp7rhg89jvrS+EDxSiZqLj4awWaGfGvqfwzJalMK7vhx83ePKnLt+RClc3ZvLaqTu+SSibKF7ZczmdcwjNoahV'
    b'mqJQvGjIXiZSfJOZy2pD7VWxjVwSkYyIOIJ9GstF8QzVRRrNkSLxbKidnnV/0YX4lvEs9RqJE8io/giVR74w1kwphBWzzRqOhGQh'
    b'eFEVtEl51DsJaaLd/vF1+8aJq7imTWoqInhM+0y5Z6yblb+/66CK6Cca4R+w6wSFKAe9h8Z+jttivviSuLs+s8XTTUNtvMHadkDR'
    b'+40TBK9sN7LBK+9dUP6+zUKgwbQMowSeSGWwAxDeCdEMFYeLGGVP4mdhks2zyCfOmDVfGBzVrglmQsYqPs1AFQzpFj0WwUhZlZp1'
    b'AJgINhzfwUlSvLmpE0KwNdt7d3EH5g2muuqOTxyFahwbHDhIa6VuCtDxPXh0SkRqDZHqcDvTiqe/6MQAL7bTb/zz1L4yTXFbYvMP'
    b'2NpdwJzKij2Q3x8/fD9aYMbsGCssoNfKgSjN8fTRCcO19EyZvJ6tlczyFZW7TbW/fYHT0TQUB2FsyPzgiJlGLB7+BLemzSXG0a0r'
    b'aW1wjmVbjaZlttAoPsCfbD+Ss1HheepSZoQNyD0Ibnzvdy/I7N5vtG42fL88Gaj708bMnqt6Czf8+++XH243+ODTOXg/PADju27P'
    b'08KAGcFtLkij0nfrlLST1OFMAHzoOFgV5n+WY2On5ZVHRJ8sG2IpJbMGMRldHUi5uh8h1CxTDwoHIv9syy+pf6crrlXafTLJf0p7'
    b'bJUxttnO2cjRRuiNDJZs5ythQQ65okuTe0/fkNu96aOH5r95lR+VuGQRhinRJIOrLH6TIgloh+5CBdX9xHWkqeOj1SAG48top5nK'
    b'IndsodFXmQ80d7+eupQSZdA8vVvbHqJcVaAtbdES2yEo7GHN276e7DHOaLYvDWexWq5vY/rnv5hPgLizQrO/aw0//dhuqxiavZag'
    b'TGZuitCKR+oFZMD3QdvMnBNhCCmsXd7WBgtfsTNv/61R+5JSthtxS7V0+9zG0QVuv23t0YWGTsKEBonfSWMJcwx16xWg77rfcMnS'
    b'si7Ig9FsfACf/6gpygk0gXKcJJkaf9F2TuWl36wRQaFq5lDZY9n/ijlv9kto57IhOioGkYRQXVnyJXBLuqF/2u5svIvUMrmdAR0i'
    b'4/w8dRk2yzaziS3X8VtuUpGwL3tFTNr8RqqiGmOm9sh+9aWNNSneTbQ/eo79E9rfZ5nX4M0VgwIKaOibzXNNkx17EaSfh3yN3IR2'
    b'l3ZWPvhhmfu3XIXdudoiXm8WCh7A6gISLWD+mvSRsuexKDj2F7facN4VUrViEKZ06e7zhBunLNmT3P2RZXIUrj2+mZmnmicLPse1'
    b'q5B+oyfres2cEhJ4LnFmVdy6fmf3Z2i9a/yRm2v6HYwsOgXm+HMyZjgxOLhWtfnDV+T7bahSSHz4zQ69dSXNemAkfL39QSHsZikH'
    b'rKMqomuSFE9dvZ12WOZ5Uh3smpLSWSrqyfBuEVVrpy5xIXvtHOOXXYWHXXSQB5LnUL9g49pvpfkCelfxwsV2ljX+k7tWVh4hIhio'
    b'icRD3xNE/tUAEWZoCM8rndPYF22nfeytDrNmMZ8zAP3hy5ISw7f5q4twR3ist10nEeaeEaGzakWFZDCfdDeX/SV9kSE6bXwf3GOg'
    b'EDcOS2ztwd4tpNuu/zOOrgQO0Svdt1hEoIr2whKh/Cv7W83EPtLWVvDAj98aL/Px4csKCa3Qp/LhvnBpcypXDysk3Jyf2XDfiEZ7'
    b'QLx5llJYcxzoXwDtgZ7YRJIRIvhDNU2j9YQUR5a3Tp3MkntEOFGSeLExhSQUOSkQ+zKhsgm+LBVL29AFt/ussvN67EbdMqdWq+NW'
    b'pVQ/3VtKQN8cB0cWET1QTaBnTNpR9gPNCPSwQ8UCFwiqW6T/bUfoj5AQ88tfATJLZjRU4DG0bMJ7LrDl8sylMNOU8SH5BoaEnvsk'
    b'DAnEfUZxZYphK5Uq6Pqz58DPu+KyKuqkXE8ySGQ5zVRi3HElSiaYSoIiR052wFLOxOfP5m+wGB1PK55WDlB5F6x26wyVjxAzW2dd'
    b'2zA0nxnUaMXPgxFXnjhbqNWNaYz4L4RjOZIkNKT+Cl/YHhsJX2odcTOOXSejQEg53Fu7uUAVupc4JezyVuQMR7hgy07sPNrsJU2C'
    b'xZ6gUzRspe7E+Bzy7H2Qnq5xRnxp6LuYAsd/ag7sgbnP8/N2E31ZOud7UQLEGSp9pZ7WodIqUCNgYPsaufd3Xp0XeE66eD9SBiVC'
    b'SUEic4MobynuV5Hzih0yag6RZX1FsmHhoGViqCfUSSaGiv3SSaH9Cc2yoBVzBv1MeTgHbDHaA28jjwbrhjlPb4EPRTLItIXq8Nny'
    b'sU8w0UNXm/kJFxCl0A+LNER/dIOywZaBZenbxNaECsSjQvPFvz+wreQs3woef/lQ7gctQwbMblp1oONRd8oa29+qWsw5XRS4ooDx'
    b'TqdS8uCYefz0yMNKVhs0KFVBMi8245RVw6fkVQerm3V28zb162D9byczLvP/LLs/47oRB2DYVnlQIIFy+jNm5BRhQsnxx54dK1Ad'
    b'39CYvyx9orjf9febKHWQrv1gFXs7kCz0pWB6AEBYsytwy4FauKV0S83iM2QBnfrm4umZfSkxMOcT72eMX3I+tEzIda85dO+eJEU2'
    b'I6NJDNNTCGmBnruv18HtF1OfteEw+Tei3QjPQ+oX48o+y1G+VFYBWw2j9XjB7NrF3XDrMM8FzlSQhY/d+OUZEcaojWEjXawyrgBI'
    b'yynRYn1Y7AsR0EExKQhopS19tlnWFAQAKgTDFp/aBBGqF3zRgqlaPSNmLPBK4xgdtJFQT6Anw/mY3hgZNz+t6hfDa1iI7DgN3buu'
    b'UMdJCzJMubfncpN25guQLzzTdJo5eUgJr9c23sMl76/0+7AoxPlSHBGvlDssT0dJ8ihz4R3CXnMg3MV7w4pbUvIOgMnLhBAWH3Gb'
    b'4JkWP5ep50fCWbZCezV3YqIYW+LBRENA58V3ZXL4APv7S5oNP6lsW6bE52hICsh8i7jrZ6n0FkQ4Wk9YPnCp1bvyNhpAbaztDqQc'
    b'1fVJujKcdzNGkTD1lUgwzIsgqIqzjg2jUt2qWRUqHCU4nScbso5Ib7SaR+/xGKrfS1U51zJE8lpoLmpb2hdFN9jHiO4r+a2epGMh'
    b'McfMVGzD5PJg3upG6Qo8Eis85oiT3X2UaypNXtREFCruYIAZ87okxaUxI0H+GnIfAnXx/JsNknSWDsUPQdrrxIrX9OgN2wNVHiEd'
    b'bRO/YaAdEy82NoVdDbL3WduJLmenxcqtMhAP/u7qOsqPjbiY5fC0sWOwnrBLQDIjQg5g71qOObSm/6f5ND3sxW1D/LP0n5dgugc4'
    b'vWhQ+DB4mbSV/jV+o+OLbDcDO+10zBHxFlGK2QFBO30JE5FOXmI9yhUOnDTn76dXymVCA7OeXtNQFUq4qMpDpD3rEsrA8H4VZ9S9'
    b'UHv9dZkgOJhV+kkXc/+Cz4Hd3tmBZmUqWcdxrVzMQG6/7pwSTS4BSuSomx8blCqzUNnWZdPNxOD4gmk9j4EFgbDqI0J8FyysMvVs'
    b'VD4LssMVZv1+erwgtmXtiwcrPSyl779Cfl8IKgFXJp5M/0xXddZqLp6nb/oqXn37CoySt3czsENNcl8pEqYcccj2VAtswjH6N7bU'
    b'lhIphW5HQ8quNmmQBeVnZ8pFRBFf/Epyk5i7IMxZO8VNEPRkv57OANYa5eOmL3EL39zPtlCwkNxeH2piRRhVnWFix77uqeAt6uwN'
    b'KABwBt0TwqWmfpURO7Tut0fCmVlpCNnOyepibQ3eGzzT/HKUdoYKy4vhMdgsNf7XqnYsaEaGnzQHVduAApvgw8ij+/pOnwfKPFHN'
    b't5+L6IsgJSsY86PdZC2fiAJUu3JLb8j1S0Pd9cbo9k/zXlo9uJKQ42W6Q7ce1btjryl/q86lrOf02RTthmqsJtI+rIn7pv1TUXGL'
    b'QKqqGmxnmfROYo2Qyj57uEZ4quOH4UGNonGnIkX7N3H/EEQ5VKXk3UBmCscf+lAtg4OaN5oRdd6zn133j+Qmzqygu8Cyt4qpQxJX'
    b'hOCN3CeLs2rFIh/a/EAF+Odv6Jj38VFLQcA6xaSqes8oruKlp9Hq6XN7QGOCWWsiT3QFAAcbTBd7+tN1u3D88JuBMQWJJAvNv24p'
    b'CGAXCKJ47523pDsQdb+RXld8Pa/os0FD6LK0kbZ4Ba+pBFDgbG3jYeKg9BfFJe/4MVGgTbIgbYm0rXN1DApgotUYtk9cuH5txut0'
    b'mgt0sxrRXHNaH5BgYwxLTYkML/aQ7cfaVd6zbMcMp9axF9FTdZ40hjAqLZDcLxYpszhW5wR5509G0uBYOu1PuMEC0Zr4AiuRvtOg'
    b'QLbP8ch/CtzLHD5roxAxhIZjYiDoCERJ/SlJJOyarUpuHgt03j/c1FvWtb+zMZFgQ5WcnGlwnU6ElyND/zEqOTXpI3pnUiTrrV90'
    b'RWxN5FOjT4EBCW9UrVr1eOW/rovLo+mvHP5urzoD/0o+emZEVJ3vbWwiiPOx46zJA3liTVONQbaw0ZTeSBS7a/YhoYTcwIk2XbzJ'
    b'nuXtoXhL8TyEsurfLVhXcRmZXn7+piHt21EZPIMpmqyC5WSeRqEdO0NKvmP9ekvhRX0R21Bzt+i84lBismjRFeewKPNcA9HctKAt'
    b'kGbH76mDrt/KR6m9y4NHCWbPcJ83GiDmnidpsehQXQYyKd4yFv4ypmbyQhv3+IYS27ahddoZaTJZMou47SP/o6uQL/NKSgxb0VOE'
    b'OMeHhWOTVmGSXU1Syi6Pe+jHeDTXxAIvdZP2Ak4xD6zsjeiUDBj6pprapixObYU9fZWwI8pzy8TFD0vngaMVvcz9YQK3ouYymIl1'
    b'ELYtslD7GteRvmzT9ZINFZkMS0x/Ds4PaxlVQvpa8V+/562+brce916Omepj4YEoM5ymno/WWAGVHvNyf1Sd9998FQqtfRrqxCO9'
    b'mgbYwcbxNLIDQ46qfjtCpepzWTsxgUgRtJ8Qs0E0Yms7TXSD6jeC2+8F6PdMtGUfkgnDaj9tjJ6DgwkXaiLltOkAcdW0T2Z5HSUR'
    b'hqNQQTcb4k6cpLiSHUQXCLi5zYwnwmB2prVnlTUUjCQZESOZsxonFzISBtscuhgRfnqlENiKIa5t6Kgqb6B3CB/6E1xMcLYmIkHi'
    b'd6iWlIvB1nZQ6qfzfPMSbsqCNhpjBvrt1qXqHXl1th1uiGQGdgqZ1XOe+MI73jYFJs+QxMZQOPedywLPALt94bA5w2dIGoflzNNw'
    b'm9dJy3C0thTn93Oym+nM0xYTkbRksTVjXCvjF8oFzuQMIoJ2B1c8iTV96xxxMXyfjO2hVwfEMeOgGQc95JgWzkxIo5N6OpnOO02s'
    b'IAcF7/WftiiOEmr60ZAzrz6F9oHDvgs9WJW+UnIO4QSons9GKjM5aQf4tzQqKLZhcb+le1GiVkt5zqTXG5Fm6n4fzz4hHrgy4w8n'
    b'8TaSfE93pjNB7iusTFDrCBjzLFH5Sfdy7WADWzuwHJCSGpIwrTiwlE//DtUlR2rRx/+XYHRUCIiptprFpzN52Jp9TDfR2xeaHK7L'
    b'KrXcdvTrMIPrE/LTL8i2jb9mcfG6A4mSIxesBsuEzlpvmk/W3Y+RU8bHVtKFeiqpnFm9IXLw5K39/oRvRv41v1tkSeWusrcd11GO'
    b'3gEs1s+EKBUNAuSVRs2fUWiZrHZhPukJooQIdKSlFpYGplwlKhtQ1H3f5H875dzL5P8ZgAm0Lem/P+xw8TAwZKDQjN9nVSMOwzgW'
    b'zWCrWWuiCSBPuxrqta9cNe5XSp9FQgT0w7fMXHs4uHQ/2izFgdqT3ovG6ETKrbTIHA+KZxyjxIeVVjifXLWXKQfVYEvpaHnYfsYP'
    b'XTnuoAzocRsrvpteCRvJSAh2Cf1b07I2EbJkqc8bBeh8hZLk7Waz5x9N8u/3KJvV61axqhqeYckyEnu0TNvmhQ+UC8qtgVsI1STo'
    b'/6E1VR1tslyMKPW0Q/SnH7g6GHNzGJrX/mAWwWXJ79ZTEzpBBeQIajPClPgKBi0INIghMgb/EOpmAzI2D8GOEIq27kbf7Xqp/8k7'
    b'hYizoCkWvTv1Tp9vMhCyjnHREN4eG0uwU/8+ExuwJ+f8Ek5KvNiq4JkahSfPH1Gy7YhD/YaHpdg8h9BjR07Id5mvtxXTy215lccb'
    b'8gnrdIRstE1Foq8vdKFLOj4XLqLMhaZw1OKiKGeAL4q+5utqAdrPkkvcH3VeYywwsrcppZxkQn/zuQJYgtmBxGzX9bfPP8KLLcYD'
    b'THw5Akw8Dby00vfVSMTkSMXE9OQA+5YyDAEtHWl0zM2N36amVI4Clcs7zv4xnBnTeMej37BXfUTe9BJQH/72XHMv2zc2ij9sXOBc'
    b'm6e6LwcjHji/kMFJBNrAJgAGtUSBcT7VQ//Oz0Rb3n9f5jFcZ+KktZ0l0TRjJmOvCwLl+Q/4PMSs0846tycRwm22xtq0dRtP4wix'
    b'hc87OH9M9xcBLuWlVyGazeKewCjaW8PZYa0SJElV9q44H3vOKpAZt/2qIpuAPUZqZoSkjIzYKdWLlx2FB5MDlxO11LoScDLfnIH1'
    b'NLS3PRZUXu4VWcouCQ5tsVYjq+fUHgYZldAoTg37dyGg/YFN9ynT9Gs1KJQoVxHZDKJtNTXSd289apomTQJOQDQEJ8RlYXrqckSj'
    b'aKbsQlYRMlyrOouqD+9nmmawwMeT8Xh/0KG9k3UUXzBVj0u3W+x2moke9+GCfAm9NGrHk2xO1d21bPn7fJZsuKOGx29SWZH6KMu5'
    b'55ti/vyjtPAuBppHRkoOsUAap4YUAZXVUmI0q98Fk/Q8kQsrTgF0DmXC7Ue26rpO9nY5Fp+chcLHD/79bPlLT1p82XOq2dwPDhLq'
    b'YgkSlOCUYLzTn74s5Caff0eYEO/Rn+b50Qd5hfeu8Q3uJXveMq1znaKdQdRsCZ6K59dRE+z1FGiy8BYbNGFshK5xgahtUvp0Aonb'
    b'zXVKBmvm8LEfapa66YyInvQGk8pNqGFCu7h0vvdR2kdTrN0wVi/UWfy9SAcKnKuyvkyJZmY8BczKSbD96iShb91ghyXgwrWZzylw'
    b'xUTB5MFIr51V+sOUSx54YINcjCcofkyomSngZZRYEjWIlyLG1qwcWFHTJPyGp2iA5G0osRwlriHrF5bIIwcMaT2Nw4z7nh+nvMGB'
    b'dfM2f5r7bjR1fQ3vDV540D8tWk7iQ46qg0YTwesWO/3pSf6gNq6XvI7S/vny86h44mf1KNV4Xo9G86YZDvhdKXhHwUWtqfjwP86V'
    b'73K2i6rzFsszgXVFnaAEVovAIZ6zGP+kOkL7zH5aVNA9wboI+R05MlQzTglLeoWSAazkkqeAYB06/ISuJ9l1lUHEp4vyOLXNZW2l'
    b'YW7BVve/r14syGMyuItyHvMotOjp+qCQRoESKmT3ibEjPeAGLa0FrzVpBOwIjMUZhDcQOXbuawavVnlpLQjejrpJ0bHZXz5TZIG8'
    b'nS0FR2pceYug8VshGYY6X9sGOM1CyCMw0Y+xysiQGSXVVpRlIIrfaFiSJll7Sd+RkcYxwUkGH+COKcDYnGpFOJBq06a6gNCEZLwb'
    b'AS9lLSuxp5j5Tvs10IPPtuGTmNxnZ1yL4BiFzDoYYRZBmkEVbXkNw+W81Vtc6XY8Bhd5482gwKJE+IEDsVObW/YIybAjW3S17+9i'
    b'gDWmzvBCHanDRQ4bHamxAOciALl1MUlx6pmjIEeyJULY3uq8tomZp/y+XqB+TKAFaQL8QCeM0A35V7KvIZPjh2T5nVWMTCQs6Ryk'
    b'rOQz/dsaxBVx6Y/TlAg4yfE8ePO6fhdSpZ5dyyITK/T4+mJgzBPCZR6tkAfYTATJIyLfZOCcaYZ5R4HXW56qJ5yITLSpFKks/XL1'
    b'0iQFBGFifOGOxC6cu+YKlgYdGemaKoweGZWCPij+OwvlEMzNy8BXM12WHZ1fJ6111iA2Pf2X/KvpIMOnUAYySGJBAVnZ7AwTBXmO'
    b'EhJcMAjkw6PVUzg6HSulhsrhmOF8yF+9gsxk+KBGCTeNKyd7RE3n2Y2Es+8I4XzNsaMOt7OC5ngSoyx7HeQuXjtBE4xc5e634X2M'
    b'Jd8khtE84zpxUOhQxEXt97AqM1kwewQKThZJj3cFxzuHaSfV62zw8VlaJtrk8SKznuIwdcQRWP4TXSR9U+4LvcSfibBMKaJlQEIF'
    b'Qn8rOMH5AARx/o7QYvgOLFAgL3Ve/T4+DYEiFE9SPMULzuU5bY69kFIh+8zB0P7LcY8q5VMGrHUeqnt3JAW4hgTZRV50XCXXATlb'
    b'Ng/gldX5fGNBcVseMqsTk9ZsVrFvT88nwZQqOuKGWkyJKT95tI5CNuxPVPXRAQ9iXz/f2eezVmAG6J4S7Fc0Oqdax6b6pJoHTyem'
    b'NyOQy023ZSfVT5f/nawOcAzsAnxuj2rzH9apHv0VVSODl226edPnaizdh6/up0UQp4yuyfMUfwm8MB10UDOmwOS+ExazkM2uIcGL'
    b'iTS0pFCjQQVdhq6SZh7kEU0jILMBFBuoHiRPE6vJvt+hsh2IesFyRxDdwRSrm367CG8xQPnBWVWfxeyZxXqcg3cAzL2M1ZolD7li'
    b'XxpTHlYMH5/v1LM4zzdgBT7eSvRQ9ZnJP9F1FJw53tXQ9oDU/g5moCbv89+tpVhDc5ioZTKHtYu9Ka+ZZINjd0heIi34Pq92Z98j'
    b'FXD3O5fefHsYUKhnSK7VO9q2zDbJXdjGs7buQeSlPWSChFxh96EGI+Cn4YZJvFNpsZswSMAdEjcS/eWaa9kwMT6sSrady5qm1Cpp'
    b'+LlYRv1xvL777vsutopTMh5TMalAhX5kAU6Bjj7yRAHZy8nvV0FECsOLMlXIwLXeg6R8Ta+UXxcex48ar9rZNUewR4J8pu3IL8P+'
    b'YaMs2sJwK7+DwwT64qm70IZMEkx5wyxzJ5s3KkShq2EZT3ssYz+6HtPBv4qyG+LlTwzUzrQSBFpUbO4TAk+m26hpu99KY30lSD7v'
    b'RfKlVVc20YWfQVhTUWUlyWyXOjQIlBDSp8mlwuH+DkynDzl3Ig05OxGGSd+lTbrgYiHZbCe77wI/lsdxqDVc8MIJnv6FhfCiusqZ'
    b'02edo789cj5Qy8LtEFdR2eulDj8aP/EZX1kj/uCg6isSXa9a1XJTAn9Y72zpc5gJDPGfvVlYKlaCqfsuxoYQQtWy051Wj5xfJ7yx'
    b'edsjdb6xZWnWc77gq2cp83mWSzzfJYt498WcvAbB6bPA1xXDw/IYrNr8l+nmMjaNmLqjT2PnUe4iUYIwH8IaQAUE4+XZqK3yZJtw'
    b'GA6DYSWhi3kw6c3+GRd0e+0qqPlmNVq4Oy4956iiY7YDHKc5cL+JIyWX4e/TLvTzntI7zbUWpxKYJF0TfVCO7eBxIe5n74+7zr7S'
    b'2boMazgqQuyZN+nq12C/CHpsDHpI4Rbamq3Tkyazx7WSIDX6zzu1SsHSI8N+2Mfixe7goVaqj6oDHyLz3Tn1clQN6oPOlWpWRLz1'
    b'm3S0KsNzj5jv7poS9I41+0M/A64buglVVJprQhOSrDUz40+FvQb+XP9HB0Xn41ry8DqUZUvpyfviht9YPZr4oRbxY5rRgBwVgmi5'
    b'67DE34Mwh8f0knGm6dCiU/yeAyt4H4jtlyo1VXJaPgB5Me+JcMcHDIJzmy/zEdlmPXlLzDtAdGj9HDoVVwuLpK2ASj7HLVNNTAm7'
    b'Vkd+6fK38P/3e5wh0OSb9Qn8m+fjUqIAVYgHnoji2XLLs1agHAeFQn9MYxmbiDFJmWaYefF+RFSBVyxOQ0gaGu2buFgrHz313cl2'
    b'JIHz0m3cU3s/xFhebOciVZi+5UFrCPAhLH/FyEyVBEt4pMOfMG5hjGs7ZYq+gaNH1SJd9NgH+GXmW/atZDw/lFU/JH5+ZdJvHfvy'
    b's+S9YrG5TKAIlk58XKo27ozUgCHhx0cS1QkGGrFeVzPgzrZuWWBTzX6PuPGgsyG9/tMkkvywRCJPKiIFnOjS43RxdemHuFIFRIO0'
    b'5BmShpCRMtRZ8osuhg5Gj9gtDfiW8oL+YsigvbbInRv+ELy+mNV8JG4/vImXbbDN9gqatsRypV6bPZX6O6mDjOF/tqUf6IGMaa3Z'
    b'ie2m6GohJxdfaE89ak2JXafdMZEESG4+hrFQco4ibRKZSVak3w04dHg3RzLFjLTjYxA864dVf/P2dYhacIRLE654N5a0tR7PCQmx'
    b'zyzX7hYAtTeGHKDvEO0oAuy/A7zgrM4cURXChspYjjl+kO3obZHxCnczgejKa6pmP4tau0oytQj6JlDZPVRzU5/cVMeOE4z/CtkW'
    b'6MfFUMMHdPU6flFpeIEiD/t4+1f8gb5c2fg/jdKpsLE3oRQ6+4uX7xvtxvpTitLaw3NMqTs7EDM8qr1WccWGE9UZ6EZWShG9ugsD'
    b'9nNApNTHWtCna2Tc5vhhA4L1bklB9+M/ma6zHjnS0Z9QH4rCIDmHCk+rLpp7iynkNQBAzU+eC5w2axNjwl8hcmGhT6Jp7bvbH2Hz'
    b'neKcrXW35xNVYpn2SlD0U0NIGYIgIzleLxv8uyu3aX1Be6leNfbnegsDKd+yHmscJr24VzGolaD5dG0yuAFp50V9LgOzNBhqjmA0'
    b'ZlrcOKWNx2cjzSVDHfb66yamLTY8T1voGbyqJUDuwD+tC+XoHyHLpU7CyKAmV6WP9e4XinHVehte82uXMbHh4P6C0b09WeAihtX8'
    b'r8EytuPAkIfHPkHR9+1fgij+07aauazTarvvOYtMzmMwFnH5Kjfo12YsTZyXmU3ak4s4WhjhtkcvyNJLmWQS8MsRn3hP69Trzzd8'
    b'ubnNK26Ibx/Eqarq+2Pj+aAJS0JCHsvv91HxJ5FO79/m588D2Jsvel7QZCZhLFSoRMxrwXpMGO+0GsTMEs+xPhMY3vI/ZbdveM3z'
    b'YKRZBMkObxG/lSUg9L4c+81gIIP3/H6fxOpDe6IgETYqzY33XIjSoAW0IQSwez7fb5rWXcj4lkE3V3QQFMSxUPrBvlBv6rN+3cmL'
    b'Q/QwWql1hfolaRTaUw11g2+oA88bw4BkPI++uatJ1AgyR0Y6Cn/kUHjSYIXGkd3U0C/TftWOvtIXG2c9CXJFeZMhEb9gaMtglfxx'
    b'qKJY8ddE2L/jyorbjBCGGp1109TVlsNp4Gw7F12te8sv+CjuPQlIHG2wYJrMkAsvNVUWqPvl8lalCTEee1m6M0OndtyJk1jQNfPq'
    b'KeaLxAYMDASqkau4vD1mwkIwdAXd5stohlTlU6UGPqAQ+tLTN/lOexxKZIEIUzUqBzP4K8HZmEYGB/8RPmAuo58smBXh1H5khGV4'
    b'ysWQELxRcWbCgAqaCXl4YpwZ/nd5ZH4wooeNAUvCwPUkmw1jkcFIsMmkan8HYyP4A3+m4q0iCX7ATixgAqHn5B051zKq7E44yTeb'
    b'NXO82US992ScW7ZMUSypKWqipt2Wfa23Spbs/gf8wDpsZriPIL7zymLrWqmAJNFWf4O8ONakhvej1hCLpRo0NBd+n/gtaU7G01fd'
    b'DYIS43qSUhFD4xacj6TBqUe5uRnvyt5DMTw2u78aJsHPUfw4A6sylQY7T0XJMEZdhVmCLyJkbH9MFKPCMPWN/Rk6nJ5q5qg9+z+n'
    b'Cn3wx+l0FljiyQrnhDRLjwNpKa/eCNxB4vBS7JxDg2tBlcv6T41TfrmchUpM9+8qyqzzatbvN04jX1lr16I/HJbMDlSPbdLSlQif'
    b'jvmk5ciA83kRa3k2UudZa4g0jwIaGvYTynskPOp9a/sqJUJP1EoCYfuDQfVZMV4i339AhRuYu2iLg3hVW+4HCtIB0p5azSHTHfFe'
    b'MtVizaofjLTAe4rlmicLfn2b1zoJno7/N408DmRnhml079K5n4krOWdFBbUhEIf7CHmNzyUCPMYCK3iSyjsRdoEoQv80aWLaSd7K'
    b'oKFDP0FpahervROsv91Xlbry3HaVagiPf29qD+LbeQvq3o7r3aGapECrDowZRrb2Fk+Ck9p3KVByBGDgA+CSD9rRtBz+XI8OH9W1'
    b'ZZ4+vOoGP8e8r11pm76sXvERBJ4uiObi7vi+fdtz5FA6iD1bFi3byMfRCBz/TknbanL8fCDlXbPS+UovGnC/4b2VRvk08+vrmkNs'
    b'y6hHkY9jNl9TjS0fi+QtK3Z9sjQS0uXV51wHdGsmQ54pr0YHJsxJfClg+8qk9k8P4wdruOigrf2/BpdbQa9bogRcr6fzom9LuVtv'
    b'U2+nUtPzoq984qZ6Vw69Bz8jKFzW7lLf395Xbx4Fz504urjumuznSqboaCsecbQifI4/z0S6BF1nls9tTqmJDReHS7WqqAnLYgHu'
    b'Ivn//l1UA27QUYBqEm08Cmv5H8bkZ8APP8pYFHrEyae+G9FVjwY4sjHADXBLKsNtXHYEYzcdOAY/0QeNR8OAbwiCLwnY5wcSckvd'
    b'2dYRB/jQXpGFvXfXtt68UAz8tT30BjK+P0MYL5d1DyIWiESdYwuPkcR87/T44aa8DdLaxPAoWORx7BOytTX39KfQj/ktBXCrQ/O/'
    b'w2MoKvr+Vn2odWfOrsanhRaf6jhwHKMPCzq+f+O2+6DPmkuPcPifofQXoWZUEBy3H7fb5YwX2WWYEsKQI/V6yZehp++1wa/HyXdd'
    b'am+s1Echq+e/in+CZS0IXFBBNRU/rpweFlu6B4Hd5wKMv6U9zrIih6FnNlholjja3BSvFgicP3/krXBCRlQQNCU5HdIch4DRNa6g'
    b'NRUtiCIG8YZDfUlfDpn4blnOa/i6YDFx0wOGvhwkaX90RDsI6Cfug3dO4361GW/C6c23lOwU3LM1iEy2bAZ2Tn1kKEqZUZgCTJAL'
    b'0vBF+0GBoBmQeI2VnX8JxzR/goaUhfJzZc6il4TLNJZJkhre7UBGHxEqLDgZHK3ixqHYDNRLeZpyQjyMakCYSf9goihxSQh7cA1O'
    b'oF3vb4Xjrp052exitrI4azpoN1bPGy5KeYmsdsVJ/vC2NfG97nCZvO+iw7MOjswqOsRr3CjQxafWTkUvzQJ/PvJREIDGGloda0e+'
    b'oD833LuqngIb0/POrwpp4Tbr6Mn/+jX21+0RrWYK1ojGcA5a9LhXGZpJWq0403OranKvBDs3KPvrQprIfwY9cXASvJQ0KHc5H6Mb'
    b'rUMie7WFO8FWy/YqR0ZM6FQzti5JgUjUNmOgVIb8I5FSDMjpi2lFPGDFD0+GQT5S3n5AekAJDS0lueYGlriKLJCV7UmLhnBMzi+J'
    b'b88u+5JPL+RTyC9Ki7SZxFasIT6NxDP1jeazP+n/2xezDt0CuTFUBYUBvZp0jcKc+EJWgDHIEjsEOUp5dJbjzu5nyIPWu+lluQwl'
    b'ZRLkZ5E4SAAFZM+Ip5l2Mj+BizpLj/VeX9PwqPIl29egs9cB3TL1/zuRaZq5FFSW7Jz3NzH7cTs49xjs3OKN47S7k1ZxvOyWq7ox'
    b'vkcXbTyA3I84kT18wLCQYe868y4NeRjNXE6Ru/lsnGFFMZVSdaVU40fZQIkfeQWJ2+USDWZb4voKsZgVv1YEQV/TljZkIkxaj++2'
    b'I1m4LuTKzF8p81FnkVJk8T2uw5ce2ly8Dvw+R/JN6slhyuYke5OFezYhjL7clO+1qrIc/v/whOu0w/yLo4TE30Yz4Ai5KWswFnh6'
    b'gxuYYIKR8H2jQAUhxIodMqf9UPdbIbnmJWdHBTl8+NfDDAAernNFI9wOfq/fHKUkCtJx4eYCQ/31QF8/vM7Kf/MPdHHt05Fuj4Kw'
    b'fzbuWhwNZVIKvBT86EdH2+nFNA9YsjyKWHf0ob0XIAw4DUlmZt2zTIJF5rBHuYSgofvXKivFw9UEgJi8RKxwwzdqu/lz6z74gI0P'
    b'fl0WfmQGypzoV4cTBrzO4l2NCMR+jNduXaEY1f43je6aTBP1qLIWKoT55OhSugWHGZW96gZvhDgNFuUNKoOdJoOE/5aIWwMmzAeD'
    b'/YGyyW13aCraHSJbRbbDFTZuwuqrxckM4vghrTNOPMSkQuYidDMCG1xDbQwLz8jmZqfPtWAsdoCAIor0WvMLTxe1TIhZkkMh4+j6'
    b'xSHyP7Ovxaj6HGUQ3ar16gbiKdarx9qvr2MvIMnQB2TgJuWbVSuGJQ0hALcqUqDwpnpnbzSf+o8iGfmXJgJAjgLjC6VHPkKHBF/Z'
    b'uEbyIxfZ/dO/Fai0Q9U4WQ/zsGEPdLMZzP9Q+LdWITVlAIXoZXUs+oCqt+LP35euyL+AfFsBjbPAcesbasozZmspsc4TTTLI5RTC'
    b'qIXpxagKki3jwa7GU/IvPnao/ywCovrI+rA7VAI7qZ4D4t8Xsh1vg4sP7NWn1qwqxncrYNHh3gYO65vjf6iYVTHgO0YzEfJbfLIs'
    b'RU8GqGis37jLfZopFMGWPEcKk5DlPSjjMfDCB+wicljhA4RD4h4gURQBhi/u8EH9UyAVgp2Wr9j8nyx+V3XOanbqfa1P0U6OoYOu'
    b'nyxdlfDNUcSLIfRv1nYTiqmfyhhQoV8K+y+IIyyUTBIvYcoutYIWThERLuvUNp+I5z+ReUf3abbhOkM8Cc6R9ixZh5WvLz0X5lav'
    b'Z2PE64gSsFa3Nb/mC2W22mu3L8iT5QdMtZ9ZZodZ3n3//y0Kg9PPhwbf57hSisIQiEXcEXfeewJYDVVtibzq/HGl2fPWshmkSp/u'
    b'xh9rW9RF8zFzGlISEvIe6DF6wSmOVKOQSRa6Xv3+z2xLCRyHKaDe5nJESL4bpTM1ONou+qVGboT3I8TMTfc4OuLQE3cuJxEfoM1k'
    b'aou+Y8YH3O8r0NT5qQc0IPlfBcqQLsecuV4M6D0jmkL0OqB7PHcV96y9EjsBNKA7EQUB3zxayjiPtTRYT6nHGj9p+svLnGk3DgQ8'
    b'svOUbUowWWJJ2p5cZnAW/Yb2/P8ftyvgV2/j+wpou6MzUMdV3dV2q5wJiBDb+3le6YAWsi0hdlCiIqcXsPJRAQnzyNFINylr9ri8'
    b'EsALPmZtGh4EMjst8YiI0rCC8l+FSPiv4n5azxdGHVGCaLL6avaJCY1wRuHKtY9K9b/90HBVWrJDkpuDss4rpaeJCNekS7XjEJ7E'
    b'95d68OAqDM2Tg7YA4GdZeucZ0MjT/dc5JG2gZ2AHBAmZapMELPz87U85bttMmvSloEod8TFsmWpehOJCXBGDfv+pzkerVMBXNuI7'
    b'vy9XUHuTbn90yaMrw7Aw+uy8t1HsgVbgawrG+NCikxl+JKQ8E3JbGSBcfet3c7iIaTEGvf688E1mYM/w4CoMq5TvlFqqLHq2LU3y'
    b'pbS6wUz0nNSwHbf2b2U5s7IKxNylS1YyzIqza0+EwYn/lVb198sOTYEMB2wvcI0lbZ3BgFEmuGiXPR8uuUM3Qp4SnUPgWeUAptW4'
    b'5PXNdeTAFxI9us4mHrJP6/9GhlU/e4KvEZdsIydUyZXM0qD9X81B+7AdAGV3X7lD6dNfb08nF1fc6Ztk+rureayj8fPREI6/fJn7'
    b'SmxE1XDGaIJS4FA1T0pFOpilHEl3sfDpc+t1wozIGAzw/+oMhOJGuiTkRdHx/ez1TfEgwEcihu9PMCp8b6mBZPqy7jVppJCn/h86'
    b'g8e00U6dKunczcd99Jnrddfsvjy8/+s/qEuAZHTzRVpQcKHhAdye7x+y63pn3+TSE1pP6b12F7ti8INvqflvCMp1GVLyLhqZhzti'
    b'YGJNKNOR1P/4vsFOlnTIDiGZuLGDJ8S7j1nSi+otkAtIPFMJqNiqXUMsqKTn9i1b8tR0GaaSF0v3oiRl0U47OtGT2ydKYQeH+GXc'
    b'lqEigaRN/W/fM59mY3JVX+eCuQCvhbXdq7/L3KU/5kDyR5HND63DxpcD1AVFp6O+UHw+fi+1u6czJCf2R4NIk9w+N80J1gzdKTjx'
    b'rsvD7IzMz3sTPHn4M+wSm0LR0HW8emkJemj6KJaU8W7A9AG8nOtHAT3BkXGwUz9COs6ffwbfRdaybj0O+pu8qoZjhyEMvfT9WAQL'
    b'Gv6nr7Ag/zxemGdQ5nqOf745fWh58N8Pn7hX9mfAUUcRJL/rfKX2e7uwkbHT8w/xFnRWKb6W6o5jVJnDyD1Csx6g2k3hQcrKFnD+'
    b'RmOuEdfakf6uYLLdTKbIgjZbhaABGC7P9OrYFDUeM3twOmqE19wKdDcHt3mcxJSUOD9vPKe8Txb4p7wTcEezsaQbKv/nX9xC5Uxe'
    b'N1KF6VW7NVbg805+x8HAoOWA52+delUhb7WA5RlMiZfY3Fnrh/VOk6866kSJanu/ObTXeUwlw/SvxZg4unwVcLmo7b/PAVULFilp'
    b'MWj4jQbltpnve14GWShtEC2KonEAcDUL9Z0E478BuezQdYZwotn41zj3EGHuCwwJKBIzWcG8I4bhUDPEGofEf8lEbMMNR72w3p2E'
    b'cUQ6vhKUDwVlX6Ra82u6qNfF3QYkoMyXyhYSHldseebvn2vfvLABMR+dx2RWhIwHaLYH7OAU/A7+nmplYaWORrO+0mfaMTNrXMTp'
    b'av77btvvMqOGlO2O13rTth+eCye55VljU6/L3nOfUYsC84uBhO/yYgBDqNOzhL5Yk9nqStEHK+I/kv3HdAQIkuYbjxKE0MNBC3cF'
    b'za007J+yduCzi+dBpPftJziTgmsj0Qba444UKarQb+iMBcRv14vbLzcN6PrKUXZt9ulKGqM/sEC3+FhSQEyofjCm5u5LOTQSLCoW'
    b'WjJHZ+qFT3+pYN/QZONFS+QAeW4FAp5ZALYjJwvt01qsvx85AWtoPryMQoS4VNvnFRqMA+/h014b9I8uJv5P0vIISXullERGDo3z'
    b'EgDe71DBSPersvz0+V26GiY06o+++WujrsUak5xpumMrLHGGIaCCmVBDr8Fc3TrnltjTrKyp7kvlkzfjFLNRFKLHTJssPqARgUMD'
    b'H0BGKbLiiF7g6KQHVev7vZG5sd9/NNWG6bBIUCV6MgSlzulZqkESFPekhRjgnT+6vRHpvoDuvLhHVEA6yGDRy0HcH63zYWiL/x00'
    b'YAfoB1RDg2uia9sn2RlM4RIW6xXq7Jse581zz9lJZsmZWslu+5MBZBWGF4RZeXerPdD5Ynpn+zPYAUE3H3G+6r/hF9EnEzSgenPF'
    b'7qlomDer3+uLomz8sujWz7wvrLJ/ivHiamrQiULdO+ogpysIVxFTvOxGH0vQEJLG85+cewBzifUZcdxs/co13FyUZLfu5+LPHb67'
    b'OWuOJegTP4Ed03k3+NIIGHHb0SCVZCA7V17YA3NEKR7eoU37KpWadhLBliu5lUcJW+UHY/T/O5HhA7a2A1+qCLtdWaeDfz0Noz7i'
    b'wMFn183qFSgPk90Jk0HaarJbr4ryUYMUTgZXPM/BKWqQOkm1dO3Ewg3JtWEYAIzpFdSHyRMyftiX438GnxmYgTTufq7dqEItjiYC'
    b'VawEfAqQpEh813nSrHe0LIXbrzi1t3shd2jjKuyWBtbWlR9kBT90QkrM92NzjFRYjf4thqT/DytUEKIrx29kpsE0Wtr1FBvovKYO'
    b'N0xAsE5cs4RJMiqb/YNB2F6e6i2idsgSfgXSvKcK/gXlaIx48ex89FV+udDYxBEfW8kuoUPZ/5UQfV2/ASHc7oJvHcJZ9JvxqK0b'
    b'/D3M50T+iHmFAgH1uQxFD9svFEV4/KB9TUdbLsy8lrJgQn5GmYTPRQ6peZPElTfhf78NHkQPaumr2zGSz4yy3c5WWNOgbc3RQpwr'
    b'Fa6FpEFr4x5zGh22hQ6xwPDthWSkpqXI8508LXnFmPFo/R9QsJ1td44FuACEvlczxWSVhbmS4fUZrs6yzqEKGo9LPBsTIBELauBm'
    b'KZPk3tmn8a44Ftge66+hy296Nv3YzBWePZPdISEPq5XBxrJWFaGHFO/HeWwsvp6R584FlDJPh0OxJOHlnyJ9yIV1XY6J0ZrfCQYN'
    b'+Ylnx7ik6L/jSqIsspBF5Xta/bnngYODo8CKU7E3ro0GqHeD9FygNTF7yguoZ5uZa3BHFo/ZU3bEy3f1m+Ad0ZwA7RjKEh7T9v7+'
    b'+tG8LIC//xRNDbs9Z37oxrd85+Whv7nFU326+4RiUSSK8ypx04hMnbM/9QJKzr+LV+ydwOWCF3EvBY9BMfNELw7NOgtoB5Cl9Zql'
    b'9Wog2HC3rz4n7d/OyoXEdZd48Uwc1JfXxgEclJdWEEiYa1d/9wnc9dthyVfPvGfnTIpXtjKjELXjLy7mO80tYTQP/BwZOYAlF8nj'
    b'MQqZWrc3wcM5n8WypPv1uwMSEwSEn+hHnVkxABIgt88ka2UBiZ/ef6g2R1I8IWEy3v6rbwDmvbscIpTHMKZaLEpguuZeFdrkW8//'
    b'qlfRtqJK5EhNgPrt2qPjoREA8NcGTePLdSyt+AEfYgGouhM9ubvd25q3YnxjR5MXFU2f1O2zIkfPcuG1lhQURywSQUE0dFs4g5vE'
    b'3UNVq7QAjMiQh5PGLwS4+noTmCDfXKxqBu88h2el18a46PL3b2pp2aPPEY3awNFkWzbCXze//BpJhNgMcyZaQdMXh6Nq6alaKRCE'
    b'mDbXx4g4zVL0VIporwM6oUWFVisrJWxCzrKu0uonjuVdptfMOPF+f7/gqadAK3LxSv5PJn76wzX9rlegaQkGVPMDJ8LZJRjtdiW+'
    b'5HnyzzcZqtphozuf/AZXoT8X2BLaJAGJHZ+xBIiIdlEExJt9gef79cNt13RMt2jvcMWNM59DzScNCh/SqNr+MxTkZyNuZdwvPmt1'
    b'TddtM1dkxfrMAcSwa1fHw9FTKNqNOPvyOOsl1fr7ksDgR4TL3o0dWCeX1B/9eSDtLC7egjDdIm3AhfVXvLfCnB//VHHLa7BKnxAq'
    b'4tJJWWFqhxV2qfY2wuevlamteMudZPcxTCKuNlzeo3OEhjg5h7Ac9u2QI1pVJZ1LePlujrMYTAYPiHKm5xmpPOocSjcJPEKHPfMb'
    b'2LyLN3y0MHiOWiP6UMgMVRKZAjlgZGWN5JB/UiSWT/NqBS2pUbDQWErl8fYMZrPHNM0KoL1QFHHc/EpTf7R0N8Eie2LlxswlxvDA'
    b'QiOvb6uNhOPb9HySXv2dbV1Ic90gx7fBDrmsr9tB7UWV36UllXx4j/6KK3vFTmuJbRYuKoIpuHDJs7w+gKkky9n5oLWf4xUVgGTS'
    b'KOOG8Okc3wuaga3Tr4G78wHAFaqKidneu9dtZvGPR2QBPaLIcjEstb9iAuRg6Q/HRWKH1uEL3Un6GteKLdCwKUzCxvUJ5g6z3Yng'
    b'MP6CG59i8MfX1y3b/d5vZf68F9aj1xHN0YraAop7tnReK/xfBJ1h2wHmda73fwsAMbLtNfKy4WqbP4OgkeCEOL8EUVvkgtMa6jlw'
    b'Y0MDZDOGTFf4KC1P8lXY7xoZHBEKTqmbosYERPtFotQAczgONccGDI6Mz4qr/ck6nhjo7cuGRkYEcfWxdumqnhGj5pZ6Y6gNtIFT'
    b'bAxhYwcQtxGBr1R9ap+GjEilSVo/v3NxDuFsZW+a+RHbO75b2s1chPo/SYavrg3Qc2iJ86ep3k8eMdkbJ/1OpXCDDWIAwgoj1qt9'
    b'wS83czG7RJoTsmUhvUtpxs7uj6LmvZqpN2GrA4P1Q1ZZeaHB51WTLODYZZz5bje//yenI1jcSs5MdLh0jn23c5XdYb6kLoYZs88z'
    b'uujO0k2wPuNpn+oJKrdR5aknOU3tnTHGml4wttnn8QTryZo7jti6deu3t23b9ozpj9588z90NUwlvLn1P3yZcu++++6PRD8x/UD0'
    b'z52lb1BH6b4ednIl8Awq8y9Uxw9Fb/j4L3/84x//jrNMLKThv12aupzh30CbFhGD8qI9K+GrPeqMK8WaTFCZYnf+1HnPyQxgWY3x'
    b'jRxGhfLpypCAWFlShXbOEA6G8rBd2BVPe2508sThzTffvE1MAzP/3TvvvPP5O+9sIcbAR2KsSr4gMK7y/5Ky7Da9adOmIH5v2xaB'
    b'TX5ata4yEDoqu5k6qJv4B/r/C+7XWTpCef9AdFIU95KI/6Jfif6ls04cPLSG4btus8/Qm6E0bb1kr9tUVUNHEPUz/B8G2AWcoUAy'
    b'hNzQw1deY45U04vAI+w6dajs1nYvQXkI5BkqmGc96gmXNWIQ435TjHKgxICJiX5dhamldTyhvH9HmWnh8g5l/050E0EDISz0X4xd'
    b'XSPRtR9WmZPck+tM91VJQCjfH7y7bevfcu3p+4g6/oF6+O+6+D+RQkLtdYuZ/T0ndYWH8TvMW/uraAHKh6NVxG5BSIhHCDJT/7qL'
    b'qhCDY42NKDW+ocpRclX2GcpZOGiYMfMFqG42/o2XZLWLsRk7AfGbxS0TM9SAOUR/k5gb5oEsKLpqEN/ftesO5fuFBUCidzxUgcH3'
    b'JKEBUyr9T120LVwngV2utbmvrgLCGtHBJBz0G0HA0OKfi/6d6Br1Wkj8Ck3FRScGaqf7aL90iE6qDPHG4+KRSlvj6TqbrM1jd6gU'
    b'ZHrYiO323KujzlTeiEMChfUZOEPNXDwybXPAZ+KCJe915osZfug3QuOix3Nzpj7VCTHGD2ASmM6M9z9EN0WVBYSFQAxLzGx/VWZe'
    b'DxHOUJ/P/6yTFsE55dmV7sn3EdqIKP3vKiB0X9gc/gHh4DLv+FRA/39I+rTgeqeS4Bo3qJ3uph2LNyrNwik/9ohevSaxPcTEgY5Q'
    b'JfeDoQMJp5spT6kcruLpZSGgh2rUHJRGiDusvcloeVTXaBhOKA3hsUk0ERqEmATt4X+492c8vkJ0ssRUXQWE8vwrEXlTmc0+VUBp'
    b'uxAOPdT5w9IQ4K9Efyz6Vem+ugoI5fkR5WF+/f4HhkE+FUDDUboEW3Gdn/rUxEDtd6XbMr4/XfeWUZ4NonMq18OQvWHmArfqOdce'
    b'EtAi9pRvTtRzz479QeVwmLpsrYGYEa91iguh82gT7B3QdcuxUYcYA6FwUEz7Tf/3mL+akVLnlykfeRPz/nufKqC0EBCJWVWm6ywE'
    b'9Yh2v7n9P/4vkH7/TVUB4eHFz6avWTxHPF+CNZvTJQFxehKGGWJufBxYkbnEmu9JD5OZhWsrJJz3tDXkSu3a2nh5qI/tYVZDNnaE'
    b'pBUzGiwlTVpET0EpXP4wQsbl94k6SlqGMspzDpdVvZDhrlKbJSRmE/N9UYzSk4BQnmYN4hc+FTBzn56uMwTE/2zuzVuhLABU5n8V'
    b'9SAgYpjySxjf+c/85Cc/+Sc+HXCeX5Se9W+6PeuoQ+0SY+F5u0bHUgS1UXx50hQmIRWlBbe0u611Z0uerptIUYfy7TXfRAfNCmif'
    b'Hh3oxgq/CI+DVvtUV1DWvumoYGgfbV2qkbCM5biOX/ZhXW94a9znAGbmngREWVXXMdGPtm/f/nuQfm9O6UlAqM4/cvFKUJmeBAT+'
    b'DcrzUUlAnPzh5t2/7dMBC4ij088a9/VrnsWnxw7WAI5aC27YKc5CIkWQgojZupIOUoTBn6HFp7bprXKxjnBHyVToLQuJI5WG+LMN'
    b'3Ri2g4sWDhAReitZX2Fw5d+kl9VxUZbyYIg5avWLl7J+EkPT9SMggPLtmp4tCEZL9BFEPSl9tgSEBdNH5E0Cgmfz6UArASH6A58e'
    b'NzDc3uL2eUEMOyPik5j/K2rnW3X+OoLCwoC9YT6lHJ2szu/qYcXmccqY7z5W2dHdJsF7YHCjn/pBt/rUwFCdGCaTfQL1q9l9FK1j'
    b'IhZzDSAgYOCDohjPQwgMb+hyTXR02tEp6vy7XntqleltiDFtX/hV6Tlm2BcaBYTybNv6t3rWBjvFmADhsNqMepOe3ekBpf+LsuqP'
    b'1qB8dIrYC4jFis2Nlcsrq2oA5PX10orNvjbtmTXoJovdg33j1/Uieo7CWwYSV/Wwy1CSthglC2ahfv1nRoOYEhBqWt8hwkcB/QoI'
    b'AMMqL96UDCl+KmJDl/CH0PEHJeb+Za8uzirTjw3iNILKz/ErtAqfDqge7C1hgyCffvd8XyMCBMR7GmLQRvFDWJNsDGgS+h8OTM2C'
    b'Q/nv9LDkLn47uSskHFjYGBq7ee2jVhrLyEE3Sk8f69A9JjrW75hIL4Hdt054zEYMy9WpQfoFEZ7rJloFwoOPk4xA+hCPRSVjiEEE'
    b'RDPKDAwjJs3ix9u2/aWTK0PlexIQQHkOlp7jWrPWUq7TAuIoDlo+PRaYDmUQxkJU/k0wrHt0OjaGxUeSTaLf8HFNQBglm9+n5rPh'
    b'BKOtG35R+93bh0eXqJLBJcESlXBZ1/1i2Uik8IXQbwLKXPQ51tCzp8YyCQWCzZxwOq7ZY+knUaeASFD5mAZ1fVDPlm6V6UdAvOG8'
    b'uvZMRyhrO3HOAuJHPjUWoNdXO2PWbT8aNGm0RdEV2yJi4ZSOZ+nUolAJSnte57r6RpSBFqIy2C1SJ3wmXXssoBcSC6tK6g+h6Was'
    b'YGsH5SVUd5ry3M4ww6fSy7/ul3+SIYZPBfSiCNR53mXH0tOyXwHhWYM/ppfmN+N9yinNLs1FL32Ga7hYZahcPwKCRVpxbZc5k57F'
    b'RszQavycuGGPjYESzVhtbIfbImELijZOh6b/p9Fq3dNv8akCSlsGf9CpVWVw8lGviHJ0wBjrx88PSDdPfAdeTBgsdTxQNWiF8uJq'
    b'ygY6DTtbq068Nq95GIGW0jLGns5tR4tQ+bEMMNOvgFCePzKT4Q59RnRa9Gt6Z+qycMBBqpI7fDNUtmcBAZRvc5pd8fPgLYp95Jf8'
    b'L2kPDW7YIw4Cvmy0psw+mjMiPSmdPTX3uf3T469Pw221TXbbTlrGlqr2B9q060vToZUXgI0UdON3iWIKRsfwjdBLXOnTPUN1IDRO'
    b'WTgcYBjiUzOg6xz0i6/sizFKsID4JbMPdr++VlFALEtlmikYetvWv1Vd/8rZe4Z7/F9Tn2dGTlYRELo2hshdopb3ZqER3pouMvJI'
    b'M3ZoCDrudfIMxBBkOu+nzrsPrVfH4x4KE0Cmktej2vWTyhsekzpCF8VflVwJRhJ+oFinkYYaUv37srTqpb7iF0w8zLazFL4mqtcN'
    b'XasIttGvoXQuYOs/AVXoZaF3qlj2JSBYLs7sxVHRL01oEkx9/qCKkOkET1um2RHoBz5VCcrPWo6DFlTXfDyIXWKMDJMYCFeVmDQt'
    b'UuyorapdYmu47I7rqjvOs1UZXPkYWpxKHS6kazZo2GMJPcgG2wPSUIPl2v2Ep9tr7WGdk2ZAH4GZjbOWzDudnHzVcf+eiNWfVYCQ'
    b'SeSkkQEaBcKGo5PGBu79k5/PG3Rc+v+xO68dXdYOMaORNAfipzzuU11RCgSThhb7Wrlqjx30IHfpRWCE4aGSG3bPW/urzGFL35ZM'
    b'jmaic2kIghEnekunn7Ff/P7InJHRJ9SGsCvsF213Emllw/luCYu2w1+dZ6jMrFvlmT1rH+FOLeIalVaFjg30gFh0YzGXBUTPDlSq'
    b'Y6slL0ze4DGpND7QRQuBDxEKTsf9+ywS19ftacPhjIyWiFAFM8IUMPN2lTaqtnqwnQG9V6hOFn4hEGi/o7sYa1DowZIb6idWlejl'
    b'u65WS1AZhglXRZTdg1SVkFnOx6BeS2+iTMVUk44sBT9VEg6XkuDIyBgG1BaZZUtBjo5Kax7IgKg6FtG+zS/JIaoYOk8U7EB1wEON'
    b'T3zcU3XqE3i8F/sVUh6hYK3hul7kRqUlRxXUwOMebqQFZIfLUl/5sVe8OE7Gy4zZBbYytZMn1e5wTKo006C8TF+mLfpPP/roo32v'
    b'K9G13zCfJOFwui7NZCRhpjzrh+3LHqEPwLJYAnGwlFZM/9D6smbAC+RcGo6IdqJF6FhMeep3aBci0l90ckZGAbULOhnaV1phyaKq'
    b'Ss5+yreU/G6DRIaqbIxMUDkCNZdnAK+p7T/q05MLS+Pyg98gzacrwz1/sy0CA9ABS++j3r2LYQdjtzDq6Hi3PthB58FPY3znkTOG'
    b'BrWNLe7INot2eJbiaJqB02/8fGDiloGRlE4ndCxpEp0Ml81Q/gidIKJs2B1EPS1XGGvoYdchHMSoaa0GL2Mgq6zK88EO80Es7REW'
    b'SHKucbycx5IdDaKyDSRj/kDtgkVX9PwnnEQa6y1oS8nG9bqoY6RqnacNEl91TY9exMnBME1pYneYiFAGlWB7RIqGnYyW7FHY1/gK'
    b'6azyETlYxzP6sLEoRr/XpeFFumbKI5ohkNAmJLgmKjpVRu+grbiTQa2PTW/1f6X+YwsI5zv9xyDJ1GNH7aBs9+oGt9Hd5ofka3Gi'
    b'X74Ya+gFMMZLnmHJaMm2ez05UalM7HloVa4kHOJlY6dgShW7xQ4bLc+KZggH5cEBhkA0DHlGJiJwxtxAbWCFO5MP1aZe0pE4JMyi'
    b'FSuE9Zsdr2bEeOgXqodQilwzrdLsaZHjxIHe2i+Bl5E2592gU5XVKWsPh0QX9IKLLc71gnGQIoYEAgHBQ90XmjUEBJLS14lwzU5B'
    b'aXb4dMaEQx3Tl9Ec/beA2gAdD/aH1C7RFvB+3KXjKrW1J/T7ZZ8rnKb6heoKDUWUjPdcq+M2ffMCehEN1lq/nJ4MMsrPuK1hfQYv'
    b'3MweW/vpiABpsAIrDUPSfvtQEPILgdKTC2zG+MKdCLu1tdQqAYJA55Kh+yptCk3U7ZT2AlOzAdR20Tq1nZ5jQuoaGO6pizqTgJg/'
    b'RslusPSMF+OXA5O+7NO9Y3pTngNoBBYOV5qFg+pn34ILHnZgSEoLcI40jxvpYdBU/Ddj3KH24TZ3yUNT2kdbz16dR5NgP1h8Ih4T'
    b'rdBvAs8iXEhPxnY6mZ5iM6gstgzKUR4hxHHGpkfzHnopG8yg6SVdRbL6dE9wz3DJGgQBQYsAt/qNdxqxKkIg6RqM+1An9zh/w1oP'
    b'/cfVFaMmTl7jE7UnoyXcNpiRSMPJw0rruMW+8uB38zFlnRRQGhoozH0Y4aH21JOBm/wqy9KAaPfuzOisRmfTm1GBjYpFnD0Rx8ud'
    b'JHs7qNxTFjZ4WBYqn/4zv3zE18D2EdKeBqLfjDFnhO5S2m73MsyBZy1ijMG31Xc8ba0Rg+OqKrMMyveabVh7pqa+u9DJpL9Outpo'
    b'P5vy4jRIe6PetNIZ9+zcCbUDDKiXFEMDXpqPF/UBegpAqzJJSyi0Af3HEh07G7nnQD0MSa3jTtshGpaSuwzpV0Tz15o8xnDHc3/q'
    b'/fV7vb8/cUUa/GD0/+5W/grKj3fuWYSB2sRB/SZeatqan5m4nphaZeioTqd2jnBQvUyrDhSvY15ALwmDI5I0Xl6/QiLBH3eLiHog'
    b'3Gcvu0cgTP6LIgQAPUrxgXR9Ylt+6HxjGZlqvkNMR/CgAzqikZ6jA3IcySN0FErf5awYClnnw1Cypeu98sauWHQklOUIU4s6bvbU'
    b'DLfH4xZSqX23NZJmtIBdpAtvMr/EC3wkZ6kMBIvKElAUpxci8CzQMXwe/JE+9nV+M7U5beR8j3lwXZMeo/OYsKKXXMbsQd8NI+RN'
    b'DyfoAPBjCI3BY/8IP6Dj2ocffvBdfltotN3sSXnvVttZLsJutUztpifNwe36qNtzsjlgg+hoA8loAffgyZGq0CT6ERKUaS6nujA+'
    b'JnsEzlGFrUN509ACraLj0ML3idGL4UzX+IwZwwffWt/jBt9Wv/FbWNosxJW2RhSzZm5bTDOuFw1lqwTVG2szmtpzX51ehgHz6QWm'
    b'aFTJcImQqMVPQXWtsu3hiNTP8OA0w5+3dtF1LprexBsPH6pi8MqoHwwdygJA32KnvSD3tvsmHmocSBqG2tTQ9rRU/WFzSO3Yxxl+'
    b'ORl9IAkJS9wkeXFMad6bsyfQqKjXNoZpY6YamdJ2ecFX16GFzqOFpHgTM+8nDz2GDn2nl/XuCT4U799GyeN8V52bEYq+DLUlpjwZ'
    b'fjC1PiOUoc4/IiYuvHP7geolDmUhHNx+z+vesuZQF5KQaDLstNyLoCoI22XhwPqLWLJLmn6T1rAJSjugPbgHOtDcU+neMJBhBB2/'
    b'TU3GCISU9zT0PiexX0UIfn2frn40yrvSzHtZv6cNjhLsKrtcaQw7Pux3uzzVx1DnfBIOPrLrd7Y51A2EhF5uYeARccTPoa+9Nmyo'
    b'YjflN/hvA1KK/bcmMnWA8iQnmVuqo1E9VQNTesSl0LmNJNETKe3+KvtIZMyE3h1xPJ6mHTgpoHS+A9/t49Tb6/d+C+62EdATrHGk'
    b'xX77VQe7buOslPa8ONSPgNC94qlLmEPqSJ0a2+9lzWFY0AtmCvSwJXHyWUdYrO9Hnac+1fVlj0eL5eKirp5sakhvpaFI87V17gnf'
    b'G16cS1w/ajACJftT9AG9t+S/cErM1uzRuMnfLra303GVBQSrebt+S+WJAC3+ZlddFu1hrahr+Wbo+yftg3qS5sD3z1OZwwYMrRdN'
    b'2PBicRckRt3FOWfrCWp4zE0fSUMY1992cx7OifDERDg12B7cIx2gwSJESKPnE6VVgQ1DDv0niE3LqETzFXofTCeygGmnjrE5DO9Q'
    b'/2/5G+EXUwwfEBhKYxNnBPJitQO0TWwL5J1hW2gF1YcfRNIajup6Pff0/vbMhKRvnaYyccrLTlCzgFgGro/IEu0tSTjwIazCMeZv'
    b'y9idgHCBoVX+hnsj4gC83GojFPI5TzvbA0KGxhr3ouNuGrbvtaHB6j9+/qdVrieHm0mD3gHa4VP4JOh4lnfl2aHj1tBu4zff2UxH'
    b'nI9iZyn93+MZqRge6rjFmgDbHrQMuEK62lLhPq+8O3T9t3XsWWug/egb7mrRJomLOpa7zI899OKZy2YNBR8iqXJ9BQlNoKwoBRy9'
    b'2azO2lZxiUagfM1TY2zLFlNnCBESnJ89FFPDLgfPRbWl57uexrmqEwcfhMZ8UEdD4LvnjQCx1hDiO4p2iNDQwm5DL2/mQ30PPwcd'
    b'I36I3hsGQTQ6vBIXwfw6fmghcaBZSFjraF6E11dYN9eVfBzKq5K3dNppK2MWoI/ApjmXLa3LMxx9bxRMg1Edm6Y1ikYNgUbqRqzx'
    b'7UztwQ0jbA9OW+m0Kz5uisyCfq9xrxdenDQm/T6Dmktd+r14+h7EJH3YWEYVZl6EIBS9tY7v+V1gOH62maGBzqFlIAAIB7BRx3Mu'
    b's9vn2NSZ/6Gl6RixRpznON+OuvV7rSjtX0Fs0r57eNXJUOiChUPy1UHodzV0Z8wS9JFwp44dtEofid5kR6l3qAWqcwsNTg0tZj8S'
    b'EBZKO+gei14t0vSb8SdaDr0hDWcP5xAGyn/CQiPsGPr9gP+zkGiRhN0jbvBs8jrjORzZe2SB+l5iyA36Tst5J3oWbAR4qRYamhmN'
    b'Zz0ShdtA51/3jMMW13PK/w+pjrf8/o7p2in6dKy1IQ/fDUZGMFhoEAimP01teqaKSGQsA6eupMH2HBMiYxagj7IEBtWRj4RwSGNA'
    b'eo6+Fnq1gq6xq5WA0DVe8fUwXobtQWlMmX2KINBv1n8gII5yTmkECiE/PVjqRde4V9vNfwSGflOGXrOhl/PQhTgEB2EUJ88qEAC6'
    b'trStmd6Kft6TMCzvy0xMjI7QDPT7AOm8N/9P2gFa4LSfwDQTLuUa8V/gWZVWLK6zNrLPnQPpvK+PRYXxGCGk/yzYYyaBoctRXXdF'
    b'ud5eoPIYqffxbBZIqa2dLO49Y/SgD0Tgl03+aFAh1dUgaglEq7rWuVfHVfYZDwvYlzFt7V6olvq9wYxB3ACWsjN2Pu1zW2yEm56r'
    b'n2YGdj5H+EQ0Lf3HCw+nrYvNc/FKW+O6afBtVWSYQ/U9L3pJ91uLa6/qYkYBXwGEG0x3GGHm00mwXbKww+uV2QiGSiyTTsJwte+/'
    b'2EoOA6Wffyv3rHOsccEY2bC1vtK2l+08fAMbN4NhzayhqZWhNNoH76rvEPJ8c9WRtNVPSm2NKO3zL/r0OEIfKzbztXAoppz4iM2M'
    b'1itUx2I13hMeSlAnTjqfJmNYMkrpd7lHTLEIUD9JowdiGEFvFyqu6iSACOexn6Sw/RgxSbtUvm/3mufNCC3VWYYfqodx+jUas4Ua'
    b'w6995boQXM4Hw7PiMRHM2TCFC8QgK5T+qYUhPTV0C8aJDNOCbp+FA4a7ltqNrvkdfxcMhTHNqyOClncaw8T0jpWXFZYFU9NLK53r'
    b'8u4L4ajfr4mum3mvk8+nBgbahurcICqM4n7/CPA1rbSojBGGGiyeizEtlgSEBQYMOtAYkUavOvCVSEuGU7TjcmPFQMY5xtRhhddv'
    b'mOEC7sEud0DJtuTH8mHSij1E9Tt5CX5UZmr9T8ZNjaFbN0ydW49Q8HVwGMIWcgOm070ebBJkEZuT/Incuzdsi2jBlEKkbdE7ftTv'
    b'GcaOZ9cR4YeRFkafIWASyC9CSN5EWJCGsCKt9J3Wc470KFSCzqXZomKqEyid9/4Rz6BjLYZCXQMbF++wVVtq+4wZIw43uE0ijGF8'
    b'0GTA5LizBm3iXjXgJ1V3w1Qo0LkIta/GVQxtlMZUHlrDeREMVPhE6Hey4hdMyf3pPwKi0CD0m/1ECN9P3paNE6bSuYgUrmOxIlXp'
    b'2D2u0LjTFvL6D6MyTMFWslL0ktekoIU1GPAsDKiT6Eotw+/pXNICEIZthz5A53ebkYt7ZKgQ70FC1EktoXt5hm+q+2XdRcO9+D65'
    b'/47X7waVv0t1hW+MBQLPlYTE7kHbT8aIQB+TXqXYNBjy7zPBKDVPIare5N/QMDRQY8bbM/lDFLYDHfGmRBDcVIMs7AScF8FoMHWo'
    b'6vq91ur7DCetBF1nY8qjvw3jbc5ZdQ9DqOpFdaYn//tusyLKg00E4YpdoaX1X+nP+fmOJy2lHXQvKy0g0kIr0p5NWk+n8ggF5Y1F'
    b'WUnY1Ql9B4ysrbSGS9y3s2VMCtwbM+8evYAoaRP839NKC+gXakAY8ai7MMAB/d/A+Nhj5Fg3APSbXpc0tnErdhYz82IEDFuFKAQJ'
    b'DVbXaOkKDFMpzylfY4abMT2vy58gAKvrREAQWaujVT/djzWdk6rjJYYdPh3g2c1QXTUIvXNsCTxbYUvgKEJ4IsQLG4L+ozmhFRRr'
    b'WfQs2EOID9L3qt5m+DrMeCStIdmwICJg19ZOMkYQ+sg0MvwKZvQMIua1B1JLAT0xmoDqbV55uMY9ZsPmPPq/wb16w34I+k/wXYKZ'
    b'JgHxmsvT+7e0xFsQYjjDSDejMZspMfDFMEHHJCAwvonf7/8KdSAMXKQBHn6EO7rfH8OlzelZ9dyo91z/SjdmUh5mFSJqmMoVU9FK'
    b'22INCDvHM3oH2HeSY9NeZ0vCcODvBfzNWGSFcCrahp6BIzaVYgYmY8KhD43xD23ipoVD0iqiZ3WP1PdUWDuo3pfpfc30abovCQGY'
    b'pDl+Aa7bOPMw54+WgVGM8Hhtg5ioYTPFCLPDuDN2L1dZfDM4j8dmEhCx9kFHysAgCMu22w/qHPfCLMdVBJaFW+yW7jojnLue6yUX'
    b'aQtsDmkq2ElRv+8neu+SMEKbqn3HKd0ntplDvgZUtjXs1zFv6DwfoYbBKstgTjeGGHYoDYPdQRqOs9YC1Q0zMhVXzKLoGmkNAWr2'
    b'DIZWGgvQcADa3zw0aQXVl9y9T7UawyOEOK98jN/vRFNQXgQPZbgO06poLDP8CJqB1qB8bIN/zcOO9aTruN29/f7I2AHK86Kfqzx7'
    b'UwwzRKd0z2/5PdXag6s+bCp0FGhb3EOso/BvYje8nKcv5znMIDTyS0mbUMNIDlaoyjSgocVwUN30xjBmg70iQem7zfAwC8zb0TXY'
    b'jETe0BCcXEDnk2EwmNfPz8rVv/fwA+2KqcrKqrvyrreACDdpMTTTgtzDp60MiErXOL8QBgydcCDjXRfPpvvBjvNUq2cYFKqXZ8Sn'
    b'Ib55er8WDNel1bydZygyGqCGsVSNkrFuMaVFw/HvK6jC+j8MVZNhBIaxGdoDUHpMBdLL0pM6mfT7GS7oZ8NQSOkwNxpAMfNRhtL3'
    b'uHdPvX34IyAgdOwrLoXKhZFVdZxIMyH6v9NDj/CE1DkWn5EPA2Cxqxlajs7hIn9W+QaK/9gNusa93AvXRxhYMCSHJ7RH9tDIEZ8y'
    b'2kONhEaMv0Ixy0FDciO6jKDQcdaiQtGg3ZBRuWOFqO6FtQXYCTB2Niw5VxqGv9MWKA1ORC5Hb80QKoZP+h0CQvQxBsrI2BkNAokQ'
    b'eiqbFrAV0bWUhsfpQe6DczwDhNDw87wWFQg2rC6ue7o5AUGZBIOo0BjSb90ndqeXhnX9jAkD6q8az4s0HBqQhUODRiHaqfND7210'
    b'nbt0HXaVLvwj9D8WenmoMMMrFCcjq/xMAbKakghN+vngCRsEDytb8u7sSUBQj/JuUV04VRG7Ym96RzrXsN5F5xBWxOzA0Mq0J0u5'
    b'0dIYOhTTucOCBSJDiXC7T4LBRwjbCzNDtQ9jMuYBaDhq0C/DWCVBEZZ1/6Y33q/zz85mI0OAiRmJbbCylXOT7gmmP1rqrek5U6Qs'
    b'NJFCA9LvJCBuVhQQy6kXQgh5GIFGsrEd05PO+1G+WZgm/O5C3QtBfxBECPIGjcHEO1hdUWPKyOgM9T6Eo1uuRpfiN6QGl3woGI7g'
    b'dbdqVIxbVtu3i2B+BBkGzgOihuGR/iMgmEH5tArDUF6EHeGQaB+CQcc5X4+ge+A58HHhvq6XNQZR+mZoDPi65PiQGfVDDQuVmUaI'
    b'yhwzHS0aIb31djEORrk5d6zRPcA4zBS0ZAq0Ed0rS6uXtdMARhW+d2ZtGEaELweaXfompe+Dj8YqUS1OVRkZHaGGhnMTY3t65Gse'
    b'boT/BA3SWgUzCWgV9FjqdfN8el3Q+2UjJewf+IjgRNbw/v098BY9prSXlb+vwDAZGQNDQw88E1G5UdMbejB+W1jQiIn+tFJp2Ze/'
    b'D+j9ETGMbfaIVRFBgy0Iwm+F3/7PDlm7RNLgslDOGBG4AdOrMfxInnnRgFNjtuDAFkDPt1ppxJzMFvQWwD9C7+c+CWAWZKGpsRN2'
    b'CIIkgEtCAh+Ok6J1yjOvtw/IGHEwjlcjZRqSOBQYxZIhMxp2atRu2HgPMgxBA3nOBs7a14CMC/QOYns9CQV8FhC0MQvhd1W8P94n'
    b'R6Whte2gjI55IVXGeIGxrxousShw10ZYhGHTDb48Hw8xE4LzE05aRFJ6lt6w1XqKSQDqv94FtgSMuWtFoSWIIqQb78jvJwzAJaGA'
    b'EZjweBiLW3qfZmSMHWjMoiQsmIdPsQ0LRuAII0A+DzMQKo5ZkZXqWVnjsGTsxtbTcSrZ4wN7zbKHp3evYpjFFOwNhEESAImUngjB'
    b'ieDYq3eADaLjWpSMjLGHGjlTj7h0Mz1XqNK4JXNswyhlZjkuZsER6HUWQ+k3jkHfEJNJY5kb4cF1safoHnBrfkz3w9QpXpTsB4KQ'
    b'C29NUcMzlZ+V509DL5VnlW0MvURZU8iYn1Djx7eChVcEK4GZmLO/IgYJg1zqWZUWjln8Jq2kgiM0sGWgbeDOTM/MTlObRetUL0a+'
    b'53R8QmVYrcliLlYzotHcjXMUxG8Ry9Ejzf8h8i0x4+u2wr5CfWx2u0b/N4oQVgyNiNfAfcSmOL6/BhsCz9XiGbh/hmB7dB5N6dFs'
    b'vM3IaAExySIxzQNiFNRpelB6XwK5FFN5ZYZrJs7BfPTGEPkoK8IvA49KtBVmUqgTpoQY8hD/gF4bIZPSIXp+8sP0MDL1FEzONRKz'
    b'K33G/ZAGpftCQOg/QoQNjTAwhkDQueyrkJHRK5gVYXZDTPSYCC0DoUFvDSMTCg2GLXwuOgmPZiJfFWpVtkwpH9eHnMZwAmHEfSLk'
    b'0I5e0zM8oTz3TKrxNSNjJMAwQMKA1YpPITjUE78BE+pIbAWGKfTSqceHWWOIIgohkgRJOnailN+MjwaAAZV6qR8hxdDiiK69S/dC'
    b'7Ae0gmdErPwc2jLujIyMXiFmpHdGZUfzEGM/IoZ9UsTWe9gN1opw/8ZAuoUZhU6kPPhzEHFrrepCEL2k3wilCMrLdfR/UfZazMjI'
    b'yMjIyMjIAFNT/z9vCxZX3nPkkwAAAABJRU5ErkJgglBLAwQUAAAACAAAACFcwZkcE5YJAADjGwAACgAAAGluZGV4Lmh0bWyVWd1u'
    b'28gVvjfgd2C1Ny2wtJD4YltAJpCr/lwF2wcoRuRIZE2R7HBkx3dqqg28doK1HbuxXTlVAGe3LoxWsR2vFkhRoI+SS3H0Dj3zRw71'
    b'Z/siscg5c+bMOd/5zplh7Wde7NKtBFs+bYXOUo3/sUIUNdcq63GFv8DIc5Ysq9bCFFmuj0iK6VqlTRv2LyvFQIRaeK2yEeDNJCa0'
    b'YrlxRHEEgpuBR/01D28ELrbFw5dBFNAAhXbqohCvPZrSQn3cwrYbhzExFH3x6KvHv3q8KqVpQEPsPPmtxc722ekF6/fYu4G1On7Z'
    b'sf73o8WeX7LbnsVOhqObjpXdbmd//9Zix9ts+K5WlVO5kjCI1i2Cw7VKSrdCnPoYg+U+wQ39ZsVN08qdsjCGpeTyXaIoQuFWGhiK'
    b'U5cECbU83MDESom7VvEQRdUUR2lMVv4IUrWqlFkkvhGkQRzdRzyI4CeOXHwf4YTEXtul91QtLMl3WJqwPHvGw4STZMKKWlWis1aP'
    b'vS2FVZB2Q5Sm4P2AYv5G+tkLNsyBIIowESMwhvTIZky8FiLrOlxfUPwMYodIgOwQ1XlMZ2JufLINdgWtprI0hRxJIYZxO6TY9VeS'
    b'qAlaQkAx6/bY6XB0/Wl8dDIaDth2P3vZ4b8/7oGGlJI4ak7hulZ3+DK1ap1vXsrUqkhZH6F8Zy0E+0IbZYuz2y7rnoGNh9nFjdqy'
    b'2HRpjzx4Ns9fyL9i026bEJF9CWriijP+5hXbOR/vDK3sn//IXg1zI0x9QYvLmgrlG4ed3WT/HrIfOotmK8ilJQX5Swc8Mj7Yzq67'
    b'1vjlHusfzdShYVXSkb90RlcDCIA1ProBv3AFy1MaeEqXZosXEGLtafCynbTDFCtH+YHn4Qh8R9pcrho4moR2e+zNoIhWFWYKQFYB'
    b'kRrCmMAvHjytvkGACQvgBh5YECPPTimibdgXiYE5K/pJTTIlHLZ7Pn5zbMm9Zu8/SRq8ZMfn2c6hxc732dtvst3tbPd8RZlirAV5'
    b'sJ4myIXdyY0p48sJxj1j81cBwDuPAtdVS7SMoG+Ak/P1r1etr39TA60RBzH/w47esl4/+/7SYqcD4GbB24CR1z0AyCA7vKhVE6fm'
    b'PxImcQDagrtnwdB/5OS70FaIaa3Yg2moXnjJeGNmyaROC7Iz23mf7wt01tuUxpHFy+VaRT4ojHCdYCImjZi0UORqVCQEAxV4Ghas'
    b'+wFUWjIhIZuFiocsQLAXuHRSeQNxHDo8oP33o8FBXurKCxgOKlAnnlIsOF44DALmBfyp8BiPIQBuwmEKYMBPow83Fuv2x385K1Ag'
    b'hITCoJW0KSZ2I8ChJ5IPbGM/wcyrY4h9dnUE64dggSktWF68hR9CV1mzw24PeXZlgwu2e2YqSJMwoHdNz6ERarOmIGWqFLVYxCC8'
    b'l2bBd3ZJ/xT3Gfpl8b5T/0x0SPu4vF3HKc1j9qd2gOGVkhJ5Axg/OmE7H63s1QDMGXfh/2NrdXT1E7BEh30PJeK7b0c/9i2g1WzQ'
    b'yb7r/vzJ01+MBh0L/rG3gNsXB+yswyM+PrrgkRSTnjy12Mfe6LqvBsqw47sR4JoBNSNfbFFftPEi14Eh8EQhk4lZyqIS7+j58QYm'
    b'nJzM5J0xbEMvFBsyZSk3bgEDUrm4Sf1hsIFtL6aS5gWjie2AMB8pwiipzmCluYa4KOFeEawNFU63rNzDt72FKnxMYmiV2xHN2weZ'
    b'xqjd9OHd587romUQFlW1ZXUhWIeaoeYLWWgx0hYKQ2c0gJXlz7st4FWnohYo9duWWqYRomYTe9wv9dw3sgr8dR8qOoifj67+k13f'
    b'5DM4q9koRKRVnlU2ZvKxETTbBOetXoLdoIWjuVGuh22ckCCic+q4qGa8seMmia2q9kZ0c7KozStfPL0gIQCv+iiSs0DZHrBZIQCi'
    b'oiuliATf8BwVuTuM2YZXpB9mcL+RhNpJbkywrV7OyRk1asuGWhZ5/7EjU5K3YzIrobA85tVfVhKfHwUdUcWnECTZUtdkTEng2pLI'
    b'gIyBh4B2YJPj/Z7JlFJOhcrD/BxQx159K9cAxwVxuuT7mEek05gx9qn0SGZQSFTvItGS5XExh4xly63ZPNAaK5os6MEhOAilf4ue'
    b'HpZ4JuhQj5hFSYzmSNWjuqTIUd3EKSH5P0oDL88TgqL1fAl/Nc/h/h7bhkq93WO9LsR2tWSZmMTP7Xnm8wLx0vr84sDKnv8LfpYS'
    b'vRbIvtikuJJ7ir0JQHL1swuAsIojRFcksK/by96B1ush77hFYyJOCrlnqmK/E13iRHFaVKtk63WvOsX7m/4RNGKs94kbBQkMu1WE'
    b'WO6oJ6AgF+GRC9FW3KZzkjGIoElK53LanFwdXX8Es6zcOpWrTslf7KxbnBRGHwbZ82Nosg75AYL9rcN++DN7c6l6PiE6OBz99xBY'
    b'm3WH7PRwpcj1hTUjRa0kxCrfY1LeStHjmYaBF7vQspT6MqmlEYQLO8ayTqlMtqszlAXenYpUH1acycTMAhQEKgTZsuuUN15ms+YU'
    b'jh0Optv/KV4yjjFpCOAlaeWu6ldKaqAV7KKUzgWKBrWLiFcxYc7RI19KXENfA2MxdNZ4MlSCCh/WMk0dtfR5RXBBWb3/WDqaK+Cc'
    b'KhgYcFuWMvbUhMZHntTzeQCQUDVrktApnPJTPw49W1z2qO5iwvdltUQfc8s9jmCinOWK9kvay2msYl7ZPGQJeb/Bj6HsvDNviXwn'
    b'i5ZZmIrQ6FBfBlswv6Jn2W3wBvT5pST+xEyTorxBvhsJQfAGRuEE7meeSRypW11QAHHfmElRAF+uJ6ycWceMVJAMP+u0u4jX5c3S'
    b'/Yh94vJpissnGisov65v12Ph3Ie0VaPBCa9rEmVfWtn+nkoV0VKqi6+i05LrRLHMjjkMXFyJCOkWSioLq6ExA0hE02xxKyCf7SaJ'
    b'28ksN4HFF9m7M8Xbk2uVWEiEwK6TeDPNL2UnpYQNyk0zyoNJ5UJ0JpGXlkVNmW0GfMVM4MCJG1TouVm/qzuKCVL//GKvgO2krmjq'
    b'/jiD/IIeaZ6ug0LXwiAK7Xm7WA7jvYCvr0PnAl/nmnmTFtrFLaq2Ty+xPL0GvzS9t/7iW4OtLlsnFlgy9laLYvURAGKjDl5QUESb'
    b'Ag+nF+Oj46x/nl3cWL9DG+j3QlaMfurlrUqugytsxJA+RJ9J59/S8+9Ls74BaIZGcjNb1IeNePFmxHsE/T2BNFf/gJ9Bx8/PpHQl'
    b'2apYWmTWoL7EfSq0WRw6pzfQUfIj5ucXr/mlMhz0pOFLtSq/QOZ/xdcQ4Af+RW956f9QSwMEFAAAAAgAAAAhXF+HX7SZBAAAVgoA'
    b'AAwAAABpbmZlcmVuY2UuanOlVktv20YQvvtXjHUISJuRXz1ZUYIekh6KpkYS9CIYBS2uLMYUKewuI6mOAMNQizR2AaOIErWQWwdI'
    b'i7bwQUjUVAf3D4n0f+jsgxQpG0GAAo69nJ3HNzPfzGZlCbY6vB748auTuDeE6HAcvRtHhxN48NkGxL0LKfzrj+iHSXzag/inSfT+'
    b'AKLTi/h0HE2Oo1/Po9/PIX71HX7D9J9JdHwQvR5CfPTm8uX3l/1hdPSmCEsrC0Yt9KvcDXwwdr1gx/ZM2F8AKISMAOPUrfJCaQEF'
    b'qRp5YnuhzckjSojhBw5hFggRYcoSwCMcmgFzpXoZVktSWgsoGKVSogRQDXzGQXhAJemoklhtl7SOWwMZo+gRf5fXoVwuw5oJlPCQ'
    b'+tKospoqr6wA2/OITf34dADTt6P4rB8dDqLzcfT8BUTve9PJ6LJ/BlH/GOJfvo3OfhOVq3mBzTfWZXFO/0VNURntMZPFFzavF2s0'
    b'CH3HUOlWdPhtE26pBCpr23BHnda3YVOdNjS+7oL4l63kLuFblDRtaotPo4HaXlIeVZwmXmNs1ZgiNv7rh3fvP/zyQVFc0KBKGAso'
    b'q0hLKfucdHQ4UblFITKB12nQAp+04C6lATUKCW0GEJ/14rcDwZTpu178bDAdHUjOPP87OnomClEwlTtdceGwdCWRmut5Cr4F1G59'
    b'lWNDPpPrUs4A/pRSu1N0mfxrZHw9fTrznJBhEckg/BZFfC2c0etK1uufTEdDPTnT0Y9iLi77vfjnF5f9P+ey7aaIZkFZ0CCq81C+'
    b'rRgvEfih58GNG7B4P2zsEIrg77m+y7WuaX4AUQYLln14hmOJP4B9gGhwIkgrSDx5bYgYJgKOX47j/gV8HGDyhNDOPOKyRvwhWNPx'
    b'AQaNTuaKdS0vull2zGI37KahQlvw2BTh9zMTnS9eOs5SXMptBxp6YjvILoszqzzO7YZFITSz7JRkyGgpP67fDDlDT0K/WA08DRFP'
    b'FuxJgCn4Cgpxju8o3QZxXNtnlb1tMxtY3smllUbPLcbZvaWDp+ZaXUmLlDhhlRgG6rUTKAyWoQ1LCVhSw+iW+tpx7cRT17w6iVgB'
    b'B1f2/x5GpSdKSRzUvH7As6qM275jU8f9JjUgjqoxpuXKtLIr1GjDTdWvBrH9iotLdEV9s6rtESHQ/sVrwqoBJbM1ofbdnus7ks+F'
    b'htcszPgsDNSGRiBZXEkD5EsktNABacsXSh9vgXLt2R1Ckz2jL5eXZyGSrKUeOshaVaR2yr9ENQg59ht1pVaxRdzdOtcs1B/zozIz'
    b'5gG3PbRNrFLShA0LWiltwgYSp4XE0Q+UYI0KJ2iDQ2GWMq41D7NdUVVYhjVZ12tqgc+bwrKp7Bp221i1lMzMeO9mzmkvVAmSi67+'
    b'K3s798CuIRnw17ISknbTuKlTWkVeJPwH4uF/Uvbn/CjU2GPCeL5QHAczU6jcvIo7K8cW04JVQcqcP82Iq6tvX4a3oGa73iaop8BQ'
    b'kG4nmHDRElYPPMfsppM7e9rv4cjoySnlLrbUTKs1KE6lha5p8E6TBDVoYctwe8sxwMqRmusTp4BtUvaP6i7DXiktrNt/UEsDBBQA'
    b'AAAIAAAAIVxuCbr7nAoAAIckAAAIAAAAbGluZS5jc3OtWtmO2zgWfc9XcMoowM5YjkgtllXooAf9Ew0M6oGSqDK7ZEnQUpXqRv59'
    b'LjeJWlx2o+chiUxRd18OL7Opmyrr045XpVPwkqG/viDkOEXpsOyFxWiTRQxn2ZNZrWnNGljO83xY4+UrrOAjORFvWGyrvIPVwAuj'
    b'YNz6UlUZrLr0iAN/WE2oWKTUi0giFtOqqIDJG222hsFOrNc0y3j54iRV11WXGGFS/3j68vPLQVBueIb+Qhlv64J+xEj8fpJ/Ox27'
    b'wFrHHKDbX8o2RhdeXuiPrbsnBy/Im51ZIDiof+wPkViDj2kNPHzggRSPtqMvbI/EY9V3dd+p54bRrAXeSdVkwji4/oHaqgB5Bg2E'
    b'MYGi2uE0NOM9iCG4PaHqjTV5Ub3H6MyzjJUTbkBWW2PDsjxkORCh6etLU/WlMBp2CSFsoGz2ksDHfjKh5JxBTCVwTUtWWL/PvO2q'
    b'5kOu2DbMCwby0YK/gA/AiiByysqONU/oj77teP4BDOF3CZ5ua5oyJ2HdOxMqKNuRme0MB+3IGBEXbEU8+MsVGzfzaDyTPVouekDi'
    b'QpsXXsbiO600L8+s4d0VOvBJDrI6Lf8Twjot6KXeCu4QAsHb+96DR3CQ3PLO+MsZVDr6QLxgHSjsCPWkxM7BDdllnYk3ZYKPQv0p'
    b'SW+dZKBICkOltBYkNakYBa6LMITUN3zwdEC1tGz3/2k4Lfbi0WlB73w3GGKT4DRK2JIR8LEYgUe6vrX9zUuhh7N0u/G68KpUyjgQ'
    b'AlgKZwIwHmN/E7hhEvrzoMeuK7YrUUV1SRh+sqymYsY2Whi6M5E5CP3Os+6shDmrfcdRDMMscB8n+bKhbhJQNonJ/2a0o44wACj0'
    b'y0PX9OzhGc242TTCgLmp1OuH055pBpnrIhdFoLl+dzyucOBt2zND/yZTk/ZQaNOUzhN8Q0/HE5TVf8plrlqen5IjWVcN3pHQDwLD'
    b'9ELTs2wY2hXgWDC2iaWkqNLXJ5Ol7sQLwjm0gIoN/0JgbVlR8LpliHYo8B9RQB73G5x6iY+RKx5liUNH8rgzvGU5FynSNRD/edVc'
    b'Yvkkln/firIKW+UKF7kUj/vQwTu2iNF2GgQxb7faWmd498uD+/C8nyzg+QJ5eN6h28I4JymM5pU27N3sVKLZkgXtWmQO/NGCxJxZ'
    b'aPFK6RvvPkyHarmQsBKVoPuID5hM7KPX0YHcI4KktkfXjXfdVkooSxI8uJSzlFkv3OtyeFoO8wkt+YVKPUSn/YOlHToEfovSPuEp'
    b'tKQ/OWu2BxLuD6G/P/jHPd5BhHfnOzUFDm3XVK/MySgkRdNAeGMXeU9TxrxUnAlpkSijtIF6mvMSKuid9SZhRTdXB/rrGwPH+MHf'
    b'oprTohVkv1puurYljhMGgTSxpNwmqwSLa9q3LPsXv9RV09FSNthfX9lH3tALA6mMzQVydB8nvl0J0q13AkS1xx7U+R1qKsFiG7kZ'
    b'e5GRi5BHbtPwRc/Z49C3aOBopBFEd9CIXEkDWzQsMU7+bRKhP5JQX4kiOAni1c+CYJBefDY3p44kyPFqGntVnresix0Msfdz4QUd'
    b'Kp98FqnPhoiwm//1pm9qOCLEbv2iMWDP6rkalVsIwIsC15/GaSuAYnkXXwE2QgkGYIsoFADSHdVrBtC3SVxoFOkNAOEK0CWQjUYK'
    b'gKSe0PsZ2ElsxOKyem9ovSIovOm2cUHbzoFuV2S7OKY5SCf7s0K+Dw8DAlFAyOqnAQ4BEVgaGFMKIcF+3gwfq44866GfIh3b3KeQ'
    b'UuquYiApQFmVc2cc0r5pQIsRbyR+fsqia9vmgCHKWZBEc3RiVnUjAkM1VXFfsIk3jnBGrDyyQJziPCYjUcPrGY+khyAsp1LKzKup'
    b'UGCIG+ZC7wjWrBi6Ry+kcyuGtgwCD6nQFyGpneKNaF/FodwwDTsyC8xIBHLftCBRXXFlgVWF4rM4JcaspEnBspkTPN8/+e61L/Mq'
    b'7VvnjbccPhW1qe+EULE3qhyFWZTAaVm/cnTBIFftK7tvA72i+ZjJkkR5lHmDmXHgUZLO48NsukVbaT3jkOE8Z8Edgs0KjT7cTJLK'
    b'qhVW7ZhRVn0TVmjaPV9xAaD0jGaD2oFPTtidq2023UN/VXVQ3E3DK6oPZAC0sO55OCI7Bcu7mPZddS1CwEJGpwEg+qchMjOW077o'
    b'zNdq8jGVbJhzyPHQbswUdb6XVp3mvszzjDdMnp9jNZkZsOAwn0DfpRtXxhTfjX8/rfze0CkGEcVgypz0YZEDonHK/gJH6DTuaNIX'
    b'tBG/BxwM5uwlLpPH8SOcxtXwwBMwxj94b+/7UGAZOJ+7R31Av1Rltf+tKiG/aLsXv2Sf2S2O5HD0P8ojue4Mwk2mL5hpV1fVWjUd'
    b'R8dTlEbe1B/K+/CcVhcmwB0vRgwL8u/Fo1hFyVDrB5MkNNt9Sq6mbbskJ1bXyIkh34weqseRjbvMuH/oIs1jyADdrawc0NhkmgV9'
    b'qTq5iUw5MlyfGOK8QfBn8BOOZP8eU1w66dbcb4GQ5vuGJueaiZgl6feMv8176EoLnXXQAUUtaP1b0dOyySpxUzK9zV0QRO2FFoUM'
    b'i/RMS8jfVi0tw8P27krVVeQSlfIDrcQkYBi6cmAI6UZuZtuMs5wjr6Sgb03FLlUGtQfOWNUCr8yxyTXQKjrrSaIDHSyuCZYFi2UN'
    b'8xY17BisfXivbfFoWzOnNmL5RqwpthLS4nAGZRcVXrvL+GeWRVcG7w2rGe22/n4YwENS7XbGUiqL7ODS5HXoj0cPNZW/L3SXpOKc'
    b'NwbRj2QVHXdK1l1oaiy/OukyKe4tdbB9HcuhLpkMde+OYu1ju7tbdxQAduVQZPUQoWZ0YHl9jsKBax0riGcFrWeCI+dFoY8O6kwZ'
    b'b0gQsRM2vw2tQzisCKSVQibI2JlKJgcdtGXqssmQnPtsQvkQPS0nMAQNHXB2fWHC+yTiGP5YxwS98+9Fa7iI1uFQMqEqHoFE97G0'
    b'/pBg4ezkJvRht+6JojWQuh4UJtFTIDDeSN17IRXdjdOEBfDiSETm519xSziRKS67s8q7Ld6NzUfkPRmE1O37N6HhFAYd7WImdVRt'
    b'B9kri5KK/w8QQxNPbBwovCnaUHAzgxUNsGxaVG3f6DvEgl94d3d/nJ4kg6vdZUp1c8z8kMgp668XlnG6HbP/KCZgOzm3s25Q13Nh'
    b'TAF1O2puTHGkbkyHC9OTchGybkmtyo09+/XqnaDYIm9GlUpqpzVDmGAkRU/wDRaErVZnJlWz9zcmPMPHUhiEbQpXO5PWf8Xcclp4'
    b'p7kl1pxIu7dunZeXzuPtmi3keEUzQm9rYoFxtOqse2rjAIjVgiMLgmxDNioCyZtu5GCd67Ti6usYf3PwuG04cU22aEma6j0m9sWS'
    b'XR+CFX3qTwh5a1DJRJw5HtgfE1uKb77RFtpZvpiXjsUxnAfzGp7XrWLO38LVBhpf/2gCXpcG1pIFY8FAaNoWP22E3qIRjh5TwTjk'
    b'JhmRhHTMaS13bvEjC35gdmdRZCbIbuwvVZbt7gF3aP2goWKCzGJiPmWcF2nb4yoX7Qmhf6UGrbQrq4LUDctZ04KRsz5lGThZtmL1'
    b'U9WTxX9F+Lry3ya+jpVtvGISwM6+2rEuBeevJoJ/eiFnXe6t3X8EAZlcm/z88uV/UEsDBBQAAAAIAAAAIVys6XmHqxUAAMg3AAAN'
    b'AAAAcHJvZHVjdGlvbi5qc7U7XXMbVZbv/IqbTu1Ywpbc35JiWylgw4SahKEIMy8uV6qtvnI3tFqiu6XYZFIVwEwFEopAETCsnQm1'
    b'YQk7efBMPshW5Wl/yjxa7f+w59x7u/t2Sw68LFVY6tvnnHvu+T7nKssvk/Sjh+nTffZx8Pj4w8ckvbmffnvYxM/jb/dIem//+Ksb'
    b'6cEeOf5yH9ZIemM/3d2f/nQLIaYf7U3/62G6dz/99jaZ/nQ3fXpI0t17xx8fHN/Zn9683yQvL79Uq9XJWpdcfYkQZRxTEieR30uU'
    b'lZdgoTcM44SMPCemMVkj68rRsxvHe3fI9Obfj+/uKUtESZ/+nN7bxW/Tjz89OvyQrf3yAJhWNlZyCu44chJ/GCINS1WXiG1lfyxL'
    b'lQADJxQ7pd98CSdjhJ/emP7tU5lcnzrJOKJ/oDsc9lUnimhw+R06GNGIvbqsIeZFZ/vyG+G7tId7X34ronEM72bfXBpR6uLyazu9'
    b'gF5+xx/QOdtdcDZpwDecHh5O/wbK2Hsw/YIdPn2yP711PVfXnTvTez/OWf/r5xm8rNCjw115u8HQpcGbzoAJ4ipxkzNEOfrnYXrv'
    b'Durz4WPAj/qwNr27P/38/vEXD6f3bqSf3T/+7Bm8GQQjeHXxwlsKuVaQjEeBnxQkIyd0hwMkcfMBGszdXbAgQI534oQOQFM93PLR'
    b'7vFfn+Bqgsrr+9SF1fTZk+Pvvi4R9wejgvSAOiGAHX/x6dEv944Ov0KWqOuzxfT+l+md7/hiElE6e67AD6kTIShY6d6d4+9vHf1y'
    b'nW0Guy0vk3c8CuKZ+OEWGQVOQkPixyQZkgTWI3/LS8iwzx76/jZ1BUyTocW9iF4BVVI3JmAIfkj60XDAgAPaT5qF+J2eB2zAaRZW'
    b'48kW6QVOHK8pQdgQbxQy8emVV4fba4pKVNIyVaJbqkKiYUDXFH+wpRAn8p1GgPayphzvPTv+/PkSQRV9+HD6nw+WCPciWGKOcvTk'
    b'4fTH5+ToH4fpo9u5Rz8mIBVw3elnXwvzSXf/AVhHzw7B/R5MfwaA/36Q3jxAi+oukEU4AAGWXdqPu6sjJ0loBOJxGee9aBjHnpP0'
    b'PIVc8d3EW1NaCvEoiox9FfB/Cv0EzgphILo0cnr0j+GfYpq/fQfsJu4Po8GaEg0TEG3N1OsK28wjsNFFEMcEiIHBDN8DUZw2epZu'
    b'G9lCQ+ysNU1lubu6LKjOMIuaomHOqGYXnOL3F7LaXe35Efgw6YF2NIX0dthHtKY02wpYRRAgW6bZAYWVeOCW9/vIcX0aJjkrCaWB'
    b'QrZ1ULVCdnQk1l2Nk+GI4J9GbxgMgfZpy7Zpq4MU2bthvx9TYLdpmEoZ0LBga2sGUKuA6ZphGC7jsMzYSYwOaJDM5UzrtDst91c3'
    b'bBt9q+fM3XCZWVRhYBEEzdyITLVQDnMCLuJxFNRO56qsA90Cf0vAhEN0pdxWTMvq2eaMrcjmZehEa3fOt9Q2+2ppnt2ycwzXAQuP'
    b'Igc0bpAWHiVH1Kw2sbQ/G5rXMNsXTbVD7M6fjbbXMKyLVsckmt2aWJZn6YiV8Xe613J1Vy9Y5Az3h2HSiP0PYEHTxGPfGfgB7BuD'
    b'fzTAIP0+sJ3Q7YSAFbYssBzgyVS6PBSsLuOrAgBUzSBMOCyPDFUI29IYhK7bSpcHCAIpCGJCBrm8xf6XpZxLtqM7luPMeqGVL6HK'
    b'3x36Ifr1OHRlmZttkLnqWaodNFog8/OW9YHsSG3uSDm8ZROtY3lmR5t0zlt2AatbcM7NEmxHI7pqTjTd0+3AbGj6ANwDIiooBJcm'
    b'sFKgG4bJ0GcNKTc2dNZSPAJqmmp7VmvSUs9b5gel3c0O0bS215mYutfolN+1LEA0Jw3b0/VJe9DQTbCYicWYYt7LnABDDLKIMUbr'
    b'FAGrpRdOYUDYiVDJzLdkDRXWaajEVj1bDRq6RkxjolleQ2vB8QtRV85YMm5DI3bbs6ygodnE0BG3ELutb3Yc4G0IMdJPgNOm3S6j'
    b'6y1itT3bguM1bEm5Du2BR86V+GmNGsz1cxtr2W23Y8uyB4mAGi1Ps7WJbp+Hx7KI9bYG7zVPawc62IzhwYnbyDtIgT03tHYFo4Pr'
    b'qtcJNGB5AgYJnzbTXX5a1el1ejOilpM4qwPKjIKJGy1PsyzpQJ3+JvxXdRpTZmigIaPgIJ2Gbgxsohv/L98kptpGz9l0q0wZ6MlS'
    b'TD3R0PQWCrDttSBHFwJhxZAyNyhnVofZpT5PFnM2McCawQNAncakdR6eCu1Yhu20rJJODbNFOih7bWKdh4cPBuALhvRcINOW2VZP'
    b'2NPUSEcFU5u00W7s3+I2hgXhTFU9A/xNDxqQIMBMgzZpYTxqGIa0s27bLb2CDMatGp4ONitwOwy35TX01sz2RflVTYWFGnitWgq9'
    b'qplxCCIBliAiGEHDbkBo0K0APiXDt1qdtlGOb6qd8WjZyNak0QkaZqMN2AaE219jU6JkgJLAUyEUYnTRf4t4TQyvOjBvTTQVEy1q'
    b'FgJb8Szz7ratOU77a+Hd7KikozO1a1ztpUyE59c0OH+gaaQ9MTQIGGAnXEMnOonR1jEvBO2GRTDM6CYmPrvRbqBZFfrqOROIp/kh'
    b'2jq1e5rkqw5UVK51gr22gTXb9kCdGCUNz+gEutoAwWgWCPk8GDrwigKEgkXKoaZutW2tRDNLRGarzRMR1lDCQ3XVkqozlSciTZVz'
    b'qsWrzK0igLZabV0+hrVpz8ZBrVxom+2OKLVbJiu2MW3IAHZLmwOARYukLrD2lomuP7+ks2Xpb2K9W9I25AKtDerSPHQPbQCqh24k'
    b'eyxEaFotqz+rFskRfdqDGIgBnrV3DcxhaEJWQycGKKlhnO9cMIgUITom6NqUpNZr91vUmi25yrrD8xfVpupqrlqWq60KqWm8h9Gr'
    b'Ys3et9S57w3T5gAdi73Hmq8MYXZaAsKWIVg5Cc1vd4F13gHFqcQ4TJZIL9mGzjgcB8EScXqJP8FGue8EMV3CdnsHW/N8IfEHNBLg'
    b'K4IOGybBWkOD99BFBvBdBVoBjZKYfw+hxXSC13BDvuDH8ZhKz2D0wwmNoMPPt+o74yDJHvO9hkM+sFnfWCLrG/CnN47iIbK0DmTU'
    b'DU4qcvMjeT60RdEOAsBLP3T9Hp9HwRPj/FzoxhkTA8cP+XnVYhqyRZGNmAbgmLhTl0uu+f6YRjuXxHIte18vEEdjRMzfLJGJE4wp'
    b'n80h1QKniTX/a9B4UCYQBrcihiT9cchmWsBBMh7V6myuRzgPAOsOe+MBoDWB4LmA4tdXd95wa8ooGrpjhsm6AYUxRojfJ7VTHPkv'
    b'fxEncZ0EBJE0I+q4O3WQQzKOwpVimzIAbKok0ZgqMoQfhjQ6/87FC2zK4voTyf+2Ih87kPJinDhb6JRAucH0sKb4bkDnwzU82Ji/'
    b'grZ35ISlsD3CQ0IbJc1UyP/+Qt7+vUHePg9WD/DdVU8XAGR68Dw9eLa6DCvQCiPFmR2TcZxNf8RTd9UHaF/szrjOQbvTW9ePnh1m'
    b'O3Ga7G8WGUg+g1qckQ47YFyeMAlOjx49Se/hbPbB0SM+EhKT2+bAGdVqoTMAP/GZQS1UGaOjNWVh0V9cyFlfWESExQXB50K9iR1i'
    b'TVHquFZmt8okGDQEvgDlsDlOErDGZGcE0uEPchwfRf7AiXaUnBWBKiTHTun5rkuhN2VW1P3XN08FS+To8Pr0i+/YSPzul6vLnPoJ'
    b'W2b0IWYR14+dzYC63fSHw/R/9nAMd3xnj+nkN9GAipnKVB7fANzj774u0OcqdWHViX2XSqcfjhPwekEYHnrDQTZnqJoZHJgGmWF7'
    b'Rvf4k8/5zBengNPPn5F070b67AewU6NqdfT9uSZXpg9nggBaOiM8d/91/WsBPipUNI4inAyl//w7yYYRjD5J74MaRlXSPXR5GuUO'
    b'CbE96KYfH6QfAcaNPeCKraxu5juwvNBVQZ4Ssxkmvw7IzzuDzDNJCXvegdmUveGH/aFSERh7082ExehLwkwSCPlxN99Y7MBUO0fl'
    b'Mb9iKEnacWOuRC696aNdAkcB3z06/IorsCJAz4F4ie60sFi6i5Ac26+vdRdkMUn+W5UQSxi5vzMVb1ZkMA79pIgImShK0/AkcnrV'
    b'WTh2xNixzvFbqeEm0Bdoulmq5yBOsbyT13SZKeAuGSfLoioRYp4NSfCay/sFwUmkeMmX0if7R788J8IkwZCnPxwUjpS9to8O91/k'
    b'QYJu4UJiYY5RjCQ0CCO9YMjupbqVSz0wi7sPU7ys22O3AOzqL737yfTmDXZ5lx48Tj/+kBw9eXh0uJt+exuBSt6BFwfTH65Pf8Tr'
    b'Bx7rjv8jg+QXbDOQJP3+MN29J+4Tj+/8LHZjji0zHvgDXwoY7JFwneNgHUtHPC1WLsp6JbxvKPWm47rnJhBHLoCYKJQDNaUX+L33'
    b'lCXCLySzavIsGTnjmMLiGbZWq9fnUYbA/mKqPgYheEXnorOY/mICDEQg53XULPjEj/1NP4DmEP12i+YHusqqqRyTi6qenQ4KOEH7'
    b'CpSdwytzKI8g9QMWUmRIDP5auepLhiO8vozyyg/35HX4qTVe5dZBidSJEAxyDn8ptq4W7GXiTAA5YWkrjlwp/1ekUn+lKPVXpFJ/'
    b'pVrqr1RKfU54ptxfqZT75Sp+pVTFr1Rr/pXZyh14h4WkNk+glFfa20kthD+yVHldXM8q7XkF8ynEaUbjsHgY+SMW6cqFM28BuMHg'
    b'OU5hnwU48MHQme4kWrieUSpeZiuCJm/V4AV/ztu1V6Etok7IDtTkqxL3gonspGSmi1oR64K3pu/Gzf4wOgc1a63mu0u8xGRY62+O'
    b'B5tgIRnoCJS47m/UN5qjcezVrgI0gfSQeGcqgGwRIa9l3k6kbky6/2cp8D26g1sKx4FK/vKlc29e+uPbTQEI/MGrN0KXbtf6CNlv'
    b'MhSQG3wWO0AxJoUEVgds4AV2fiG/nvHH30ka4isnUMqqBiRWy67Lc1qwMIbQVKIm1uqLCtZWGLihRVEWa8VFPkNnjzkiewKU9OnX'
    b'+PuLquBkJW1nWgI+F9bnZf2NhaUXCHQdSGycbSIC7g4pON+Nm7KzGfPulNmBJH98zuyjGdBwC5I9KkLNCZQDM8srGJh5vASKgvRq'
    b'5rvcbMVqFylVxC9I4M8uDh5jIoSslh5cr/yG5tvb6e4+yJj9BGWdk9sAYWIaZjny+M6+SJPQeBAVygE5F/PkzFMrNiaf/Yjwx7du'
    b'4+8bfro1k08L9Yiwyh+vEajrKA8jwmF/97sstBbJYjZOecMrl7A3zOOz+OUHroHQmFCbeSctdmMPeb+exWv+CfKF3MvbbEi9l5II'
    b'OKixd/Ox8/CfgQqm5wGzMF+AsnBelycEpXHJK0EgexN0q2gQuTnjQtbZZkEL15qsWEFvyQ+FlubjsUQTgydTFNmOJLg6pwL8vpIA'
    b'n9Dc0ZrCStsMG0wKQUCcXG0MHtILpKuTUDI91+XAzxp5DPuZEFHnyEh3jSkhPXiOBnbvTvrTdWSZpz/2QioBFVEh8apJQXB4l37/'
    b'GH+hhQflbZo4biVEsdkEOAljpcRcLwkyA5pTx2W5JigNdQo2Fk7u5D/5Ievk5fMt4CmKs78Av5gEoBi+eYz+y2cCSOM3IZZGCHMr'
    b'1rwwzPr9zJZWVdSSqGvW8kpiblUq4Z7iusN6QAhp1plFNZIVWoVrSzUGBPxyCVHWJ+MLY57wMPacBekyKK/HJFi+MB84pu8jJD82'
    b'GNlpZbG0Q3PkuMBslNSMJUVV6pLZyXV3s5h+1POgICYgICRRz50lNf6t2Xd8th1+MlMegWdz6mxcMo9VPsLYUJZOJvf6K29cYOTe'
    b'euXSJU4O2mFl7smFA5foKVm7de92emMPkgf+OspJLsFrmu0V4wMmcsjgIIb0/vUKXF7zeMCxNwxcxsfc6Uo+lp2X0SsRkDvvJJfm'
    b'2WbkXGF5Wy5SiuRfmgpg9p9AYckKarRzXp9B3H4dKmcIapM6HF8UbZNmMnwdf3BX0+t1+H5h2AMTEmahvDds/OHtGdnm+YlCpA97'
    b'qHRRtbOKjg3Oo5zjOgRV6ADi3AUy9CGkaWjqXDZy55Sg1gigdKpVOK4gBsMrgHPRSbzmwA9rzWYzI1XHW4AtL3/rbJfeZmTwfgFI'
    b'hZCgpMaktMdoCG4cy6yxec1kibxb0pTw6FkRQwSYs4fwesxbEDcyEnxLrPj1xZrdyLfkJdbiu/WXdXOlAr3DpA5n7TJ5nCW62qhN'
    b'GvC9/rLWWq7hO/YEytO0KnZvgDwV/IE7cGe6CIzJbGPULZAF94C9uA1eoSzu5Oaj1RdrsA7RFGggPa+p8Qydi/1aqUwsrLc0J9pY'
    b'qFeytqsscW2IkRHJC9ZyIga5D+KZbCcsc6N0K5KZKxcwqoohVy5nFJ5hcITz82MiDfxYSXn06DnknvuwjOMYCCZYoPJKcXo7rxRX'
    b'BGVWzuA4AGcDNZzB0MEo2cHqQyQCYQ9VcF6RlDAkuIhCIurR1zw/cCHCobXPuGI5qCCefJnUi6AtoOI+CYTtT6TmA2BLhRifgbIA'
    b'qpBFCMl5NIYXeXxnI28M8SU6iZ8EjIaIjG/8O9gPuIw7E1RewB6bhyrg5hBRIIwmLwDdRDDWi76IHlQSBZ+wd9UEihwZNcOZDJkh'
    b'Cm4qyNEJuSrDYsxVNxQmlfUyEW+nN0qidEYjGro1YHdJ7LzEoHJjYmCZj8zpOOQUti3PRbbBf1UscPCLlhUpWXGxXc+GOmx1u8vK'
    b'qO3VpqpqcMxtCAbntkeQ08PEdwIICXDk7TxCGHMY6XnDYUzf4heYlfYH5MwvZHnVBTtJA6Z/IyabnRiwrwbbqHIk2IqG41HWv65z'
    b'OhtZw3o2IwxxscG/yri8xxWojNCG/Dp2BiNmxgiwzsdTAmxxEbiSWuMSHmRDQJptysXdbbzOCYM7lNFYHVTCfCuiqPGaPEZaQvrZ'
    b'HBBrucVFMTfi87rFtSzfc4LMMHNlivkbBEH3TM5GNtwRC+yBbbNEWFV0RlBiD3iH7wdnJOJLJDzDC81rfJssLI3D2PP7iaiwpKBc'
    b'jsmQ1ux6jjQaloZ0vOWUzAGOy5s4aSbJRVA2N5yasX8nUhqxnsoNTB5pdtd4ycmnl2dJGwzGqBejtWyMyTLk3NknD+hZZ67Oafx7'
    b'HnXHwI1LoZ04eTgr/XhhRCPmvFgehMMrcI5FwrDLQ2DIoNmMuFaqV6pT4lwGWdeHzY0YXsDXmYn31WLmXc5bUgcOoUNcXnNdNjRW'
    b'DJVdfUVWxko+xM2GKFf5qVGxcg+Vb1aITvzzpHUGv5FVBktcpHP6M3YNIWu/OG02ua2cGpfyKU6pbcvHJkWZlEthVa2Xjji/H8zP'
    b'UQy2kYG5h5qZfVc7T37VIh1tLtcymbxM1lT5RzKNWTvLR0GFcc7eGlSOV+Yvv8SZyyOTv3BsmdvKbcGvXTqULhwKrcxjrAipF/i/'
    b'GbpaXBhA0LpWR9j/A1BLAwQUAAAACAAAACFc1qhNx4UVAACoTAAACgAAAHN0eWxlcy5jc3OtXFmP6zh2fq9foVyjMFUNyy1Ru40e'
    b'ZJABgjxkMMAAwQSNfqAkqqy5tuVIci0t6L/ncJNIil5uJi/3WhLFc0ie5TuLats2TT88OU7RHJrW7Yo9OZLtoX7b9zvXPeMzaber'
    b'ClVRFcB1ffq+XfkJyhC96i55fyDbVZhGRRTBjUN9gssyLMsyhcvjpSfldkVSQgjeAQ3XLb7wabuKI+IVIYx4awmBax9FZZjBdVW3'
    b'dAIvDoOSkT+RAzz2/NIv6ARVc+rdCh/rw9f2P049adff/tqSnpxK3JbOf+G2xvmBfFvPN9ff/hMf3i4n59+bfl8X39bf/nQ+H4jz'
    b'tz+LO85fSPNt/Sd487Du8KlzO9LW1USs+zr1e9LV3fbUnMiO7dL2HbcvbDNedzkuvr+1zeVUirtsy1537OUPQvdxG3ne7ml8+mnI'
    b'm0+3q3+vT2/bvGlL0rpwZ8yb8ms44vatPm293bE+uR912e+3KPXO8PTS981p3ZEDKfp1fTpf+oFOvq1Pe+C0NwbgoW8uxd7FRV83'
    b'p+0Rn+rz5YDpxfgkhmIxeHCAw/x73bs9Prt74JWdu8sX2bewG2fcklPvCCIDfyIo74pL28HluanpUYzYeNyTz94tSdG0jDzbwPHp'
    b'131dluT021DW3fmAv9jtf6mP56bt8UkuZwtP6VGWgtXpemjOuKj7r+0mTCUDp6Z38eHQfJByfNpWTXHp3Pe6q2H80Fx6JpXB+dPp'
    b'mkNdOiuEkrLIZ5I7McZtqqojPR067v31Hq33wfq8ruq3S0umAxqfNl3dkz3B5aAc/qqqqt10qLCE49afSHLJoDRexev16QTCu6la'
    b'fCQDP244+BcfeXDm6wIfihff854d18ni8+fr646TB5ljq8GXvlFnGqjU7Lm0JcD/Tm5udSCfOwzHCq/25NhtC0LPavePS9fX1Rcc'
    b'NVyCMMFBF8TNSf8BCrl7w+dtgGAbnjYfsCSg/X06Ls6Byyam43wYZ6PwsYdLl80LB/TR4jPXCZB/skX0pQPpYSAbQjXC9Tc6Sac+'
    b'vom9CVIYL9bHfjf5P0AqwF70W7oEXJ/G+b18UNWU2ZhX5XHXt83pbVA1NPXouR5hmhN+HyybB1JYbeFF0hd7tmzEeRWvONi6P8qp'
    b'RJ59m8yDELcpCTj43RmXJd0czwnhii9rFcVxGJHduYHzp4rVEqrg70QzOgnylA336euWI2FKzmdhkzsbP+7Udf1KbaoLikbtwC9n'
    b'/EZ+E7u78kiYBdk4j91ucQXMD3It377NPOIcVAH8wU4ohzcdJzCm6pEfx0lYgXBUPQxq2RiP81k17XHbgXKQv794ryrv02NngzqH'
    b'4I7cWYNkdTGv/6ouaN+8s/Xw9SZ+7ofjBh65YFM7st4cYNfdEhwoF9NkllL6U5iDFpf1pQMJeN4ZQpIfmuL70oUIiX0S5kGRojR6'
    b'34+b95p8uNQAgWTYhJULGPi/B9QceYqUUdVyPAdFTLbZS5/9dQqKrGaTdPIlcGjwqkogVXlVQOPIM03AxkPkOFN24P5pEEv3KaN8'
    b'm31DZHCUJxhOXBrtgaq6m7cEf99+J+RMnQNY9GFmpjjg4/klANlbB5vs/WMdwZJfFxZp4wFSOe7YWUk2NghJY9w3Z3bOC0uyRwta'
    b'CJheI6CEYjuliFLSFDj1TMoRTB0oU/uJxYxuvHDBcxBRfWhKAp4+7/QTZcbe2FESk4Kkk1yEC2EGQRnnCR0BDxRJDUJFrmDJjh9P'
    b'k4A+G6qhk1eQhypAgbHVSeBNFtGLgyhV1yhY4qp/bknXkfKXvr2A+TK99hLTUZi2x2XzAXaXenFYC8CGOEgD3y+EfLbNoburGvS+'
    b'Sw3tlllbutWpatWlJEnEkE6KR6d3Djgnh/XmSPq2LlyB8DYdyNOBiMumnYYVYPaYWeA3lqec2l3QjDg9U1+vqrTU4cC7x+8gztyK'
    b'hnbmWcz+juo72CLGhi4tCd0kMfkNPL6EsQZgVd0zAxWTdKpyr+7OEX+K3xScme51qYhoodNI2y+xiJkExW7j9PyPUq24kDCXKJDf'
    b'/1xq0rsCz2/ObQ1jvty8pxcYBr/ZVHLpk1SIkVAlDeZtsB/YHX1UzpOhDYNV7lANHoWXFZwJjU6irEyLUV2aprh+EpaBjMcYqZ0+'
    b'AR+gTSAJKdOgMI7CCrikT6hfnbTmra3LHf3HBV2BO4CcYObL8dRRpA6S8IKon1wH8fOrI+54a7+C2E/Zc+Sni01nG0fpVRCybHk4'
    b'ZIsjIfZ93dVwBDx84r/kkleVV6VVtASBylpAI6pGNwPMIJUQZRcS88GKroFQKRnUZTnMoP8OU5bkc+ur/FLBwC2gFlgevPji+15J'
    b'3tY0T5CjBP73kO9Xr0zwj6AcvWuxT1dwRWqChviKjVrlGQnKBIhMmGyxpTT5YFh3bmCcVRQSH5M0GOfNK/CZ7tFgaLkgVxDilamK'
    b'BHxmlzYQ+zawkZfTDeCUg6Wmu8YDKF+u8Z06K/j/dDlCAF1swY9B6N7S685w6F4mSG8RN5N2fK/xowU+WhJlkf0w0QuNXtbRJgH8'
    b'kqQUv9wBcmD7Emr7xGZhVKVloTHzR4btWCIj8DwmXQ5jQ74Te0mR+KPKf/5jrAeR1SgvgFYUexqZ7gh4cTAMnTz2uMwKIlfS9bhf'
    b'ulmf0jU8v3zdK4MiNSR4nCeTS1zQpb5RdQM8+uzOpKiP5DQsQ8Gl3VCtEs0y3DJBVJXxYVZpcjjU5444wCFXzvUKeUGAKsd7BgX3'
    b'feKXToTobw+CJOxk3jNV+PxwIWCAQReWgWB9oskW1WW4YKnfyMKerLIqz3HuBxSLrdW0FFy/rs3hGbc+N19SiXJZoWpE/4Fd7r5f'
    b'YYTPrMy1Xnkgu37wzH9k0bP69FU5IRFvrpUbOYG4k9wOlpld4eibA8RwCoIUv8LCSMVfrzIPkyxPPY0BQU+8w6TI8goPvCmd0WRe'
    b'vspjctu74kmoCSdL4yyXpuAoadVi+E1X7Ab+s0wALBM9u6o+ADfgoPEXC9ohZnfqEwhzT38x8IQ7+L2JX52csXQC+P+yyRB1zZ+w'
    b'XRAauzRSgKCfhtpKdqFtQAvJSwYH/eqI2TdeoB6lU9Vv0jdcTW+waIdvR+CZ+bgbWFw6s7QoikC1E97Slm08P2LhsoUzYUiobeZI'
    b'+g//1lzamrTOX8jHH9bH5tQwP7GY01esdlKhMqbzFyA4YF4ZZlhvWA66W28gmur34CbbEiA/7os9hDHs4tw25QUOLW+bj26Smwcj'
    b'AAMrCUOncjBMuIQ6DURxK0Vimi9m8akYz2Kiu2jjfqpE8qLM6pyHO1kPasN11x1FKqc81aJHTMx3dPuWVls8m1fXx8swQqc6DVqC'
    b'wOtQxFtyay5GCEeIojzy9KRBWYWVLbSX55XJCENAF+ooHW9ePuUUBNeSphREkRfFITjrMzgu0FZ8ghMqCRiFww/Adm+NAAQATpeo'
    b'HVGgwJE7y4hFbPMwsPTJUbgSoHmTMPa0HDEoVmwOPw4YfOW2I+AG8ByXSBWjQks3gU0AUPirufTbqv4k5QIXKJScfj+YoEseRR4j'
    b'ECor+tNnoBIL80gUYKEBjLRd7xb7+lAOrIDDhGVLrbE02enzNHEBwEDdAzMBtND8VZkCTC90uamqAOTmEQyjy1ZoATG34tPQewBn'
    b'S1HLgjJA2kKlC12LezluH/PiAuk4NHYHrO6JjRRxXtu80fSUbgnLkBRlNcVbrq9xYs1qadEvaAoJUzXWYUxQ6g7PackhMrmdBymK'
    b'9fWKYJ2BIZfdFxG0LKop5xpFaRDn420mHyoQUKsYTt5zBjzRnFyPrMl1La73kjCixwee/bvQYmGGBIBW5jCwkOqd/u/Bs24zZjYc'
    b'PYPLjA17CkYQ63b6tkuypRvneX3FVKexF8lUI8vFckwg2aKEndosYPHaxIw1ZQXCyBQXJM7DKSM+ndn4tOKSQCk8Ypxbcia4B1u8'
    b'1nIpr1N6es69BZlnEADuBXuZwR6Ym7AsTVABr2tv830oScXylerqojgKSqBFy8ng87lX0NfDz8Fy+tKHRnTPRJFkVLXJNo+eAbnl'
    b'x2LptebsU6BcUaqzU2OZEumHlVS8mgj8IZhm+gY9SwKipazzbhLeqwBqWpwFQtREaXsG+EAhzeTtvlGfzBqY7GnTF8U3KiwIfJMi'
    b'6T/ukyy5vdHiL1SyYZCmMQYeYYfKmoNLDgt+CNWoooBCmrBB2bM4/diINroet/1oRfIGeNeg/Yy8aTsFTQvSnTXKEffrDsyO0vKk'
    b'hgMd5C/yJpbpr1U7Fsu7Yq4pQ6GVcUcWWOapFwn6LDprZf3gvuJchcMUCCaGvQJFyKqEGjeYhyib+YDpNC3nckdkwddBYgcYEZcS'
    b'P2sgV3tieCylGHir0UUuUw6K5whN3ElUHkDaZIsNK0Lv/inbKLSBAi5jIJVqVkQRD7l3cSKJFWf0rbLm8L4rNhVuCd6in/2faQbT'
    b'Ef+hHS4oYxP+ihMUFbYkR6jEP2yhRheVRhZsgE7X/xnpmNZ7BNOaFnNc0hBZT0s0S83vmXbyuawPSM1CKvlwlMeRnpvnCINaO9An'
    b'JQEImKb4/rWTYbp+0FOcLY0hs0rLVL6ojiyTBTs1OSCZIz64dtqgKLmRx5SVVcRSHCq1X0vcYxe2pWiO5JcKosvfhuWrVZX7ma/z'
    b'6eyRtoP6OzwvQI/MET0BMa0fvX+sQ5qT/JkW+B3R1Wg0LSr5bUuPAjkuIuo3fHkjlrTwFZgUelEQmjBJjdRDbqHZybC5FcDIHenU'
    b'pqEjcftGKK07TEWcjR92BnnZ3yjo5VdziPTUWdpQSZTy36phjSoffPuc6WO/qEn4+4tLt5+iYVtLzW0QbtSiNAsmc3lBkeblKGeX'
    b'VRgpRqjKq+ghCDN76ckP+wxSzg+cs/BelxpcOdi8/ovVFchgMGrLWplpKn1iaZ0TJX5YCRfKxrE8ry4TFvPnxdbuPf2s/MonpjTO'
    b'GT7OAmvwmpGJ0UhBw6oVf37E52FCZMzoT7vHa2eh6OSjg6kRup4skw2ARsZD9G9CgCKERLbvTdPCdj9Sh304LYnZTkksozDB2gz1'
    b'MHAUPDCY1A0LIMahwQPNWwqVSFmbAIwsa6kXhldVCHgmtAB7gggmgdYfFEk0ZMYlo07nfu4jwHEW6YyQDCQqm1je173Etce66+Rv'
    b'0LNc76XVHNTVJh89LadSkVruI564nGnKJ4kflCgfdQ4mP0H3HfyCfy19r9Ka01MzlSnesAb3ShrGjN+FiMdz4B8bBhXlqRdHyzTM'
    b'aCN/pblrKRi4TBDrx+BFHgFNrRGFUWGVniqd2oZGbRLZEGPr073SfLDojkE/BvaNLeNdKjcSlFx4LEzrZWGzkTKJ1D64MkqsC78X'
    b'hPt5iAN8q6GGDXh07qkJe5UnlV+UtPtDhlX3I8T7vasWe/+0iAkNKwto13LUo+hGWnLFiqB6O5Uau/mGrWXxzIrx8MNFCUTDsnWI'
    b'Fr1ESq85m/m8b/rGAuxUoxV7JvihDrWy2eGIZCQ0xDaxpDBU6kpfvu7aqTsEJyjLC6ynTuMrsft+DTTopB6ptWasNEpTuEo7EO3r'
    b'CjPTFYq5QVAvh76bTjNggEJ7pge9iPlRiay0NpS5lCosUDA35Mhd5GYKn74+ANISnYsfEJLEzPiF9AaFNNOdaYjNpoljZpGX1XyZ'
    b'Ro9Vjn1dygNzG69Hjou4c1HgynH5BjYYdGUtfp9xN58LsmKCcBGrq4QsTpl3Xc60pGVK8yD29VpUVZC4LEaVGRngoigPjYInqjwS'
    b'jxrOnlhnALlqGlrv+H+oPUfK5x9F4sWBuQVas54vGvYkBw6elhFEQVDqbifzRjlMFHjMT7dguaSlMjJuDg0u2Vov8zklnkDk9NsK'
    b'FpvTb7Je5KderwM+1Uc+U7cHdaAjnA0K+KcaNNRWmk20N5mtUd4Wg1z2kZeziVDnFJe8LmCzfgd49LJBaL1J1hu09iGi+9fv5It9'
    b'Q9E5E92hapuj8hWZLST875eQRoRgaOU4XxnGvmPTJ9fYMij40e3+kk2WXSV1tR0FyB9JWeOXGZT7EQX/r4P+eYjMwrFeAyqTc6er'
    b'2hBGLYky6VRryUI+55Vv1tQP1ULaGDh9PDMwqWUedPqETLGnjJP58zUp4tbS/r1M3yZRTKJPP5pU6h5zfc1SBKR5cbUSxPhA6ibx'
    b'7olJt9TMlJKmv8uh1m7gSw5tGx6nbMOfnEe2HPEtt34G6D0QYyrxH125p5yVMlMo61epbngz9XAVUICyOWqgv0dYjJQKBTY8ntmO'
    b'bDVBxCND+fmdmZO/Yh1tnaoxOSofdQ22ajNdgk2tmERQb28WWPQW5nH6lsro6JJ5gr0/KD1BuoMLkPatDZPR+ROFwPohjnxKg2rj'
    b'1HyjgOHx1U2ftNDplW4qCbCR+mGCgNfax4mwC7FYEdIpetqry2YlZHCk5xpC5fjk56++9SsJfVFamWW5B3TNNkvox2wVtxTapyyt'
    b'w3CB1XWYkl23I9wu3uo0n5OJHK6J70LU9nmLKAlJVVrQJaLTTzObmo6XjeFsRuYOLK3X3HiH+sO5lVs8N19eNFT7WtOzbSWiNna1'
    b'NdpX+1O18+NOTms+nUovgegv9dNnmcPzPdFq6kbPo7XHUzS1ojm5nJ3nr+YeNLI0oJ3ZTzUWF12bfFBmacG19A/TBWUab8vG3VYm'
    b'/cfl+2zxKRecK42et5o719a09LJBJ5t7zWQbpyrfSDCg91YuEplam6Q0NTYzZJqfew2TFhukN1AaY6Ve6TnzMNLyRZlSQBEI2bnV'
    b'u8jjXwtakRVy2Vw5f0B5PZaThLmD8sbrLUihAYKMr9xuuuYgNnzzaG3LSfQuJy1SjvnRX29+uJ4whwgUbGgHUclUZlQYVyqOED0U'
    b'jwAOBbIhrbNmApTJsjZpfhi70828WSDUswr6OU1VosEUYF7QE4MzJcfJlVRZt1a2sTSbaUUdU8OUh9qHe8N1BMHgnupsxYE+2rix'
    b'sOpmP4kESdcaNtTvJ42UHLK+tlwSHzd3Ihg8Td0YU1AD69My1DpqklqXXktC38FnU/JRKUoZ92hFyQBJC5unln3msUE0P7xXNhCz'
    b'z1h47l4QtQJuuLWsp121QIOU6r6Sy1Sdt+fpD3X3bfTeqKNZWnnZXnIjpedrPs/a/zz3O1s7sVWZnbuhVS/i26RR6R43OsP5Xoqc'
    b'kQGKJpsi/kRDYPYSTgMs+TqjfVGNEscnSxAaJCGL+ufwSuVmE2nB+43w1GPh6a3PmT3jr1lIFGsJmDJrpGPfJhkoRAvU8c+gGu8B'
    b'ddZwrc1n3QHeKvBYwBTvISCjmKtrmjjes8KTUID3qmAq0CHYH9oD1Ii6A718HX5a/zQZkJ8k3JzzdfrfdlLbPownXQEScnBzssfv'
    b'ddOyOr3yR6HGp/8FUEsBAhQAFAAAAAgAAAAhXAAAAAACAAAAAAAAAAkAAAAAAAAAAAAAAIABAAAAAC5ub2pla3lsbFBLAQIUABQA'
    b'AAAIAAAAIVw3NHpk7AUAAJMQAAAMAAAAAAAAAAAAAACAASkAAABhbmFseXNpcy5jc3NQSwECFAAUAAAACAAAACFcTq8a6ecOAAD2'
    b'IQAACwAAAAAAAAAAAAAAgAE/BgAAYW5hbHlzaXMuanNQSwECFAAUAAAACAAAACFcV/oj1T4ZAAB7UgAABgAAAAAAAAAAAAAAgAFP'
    b'FQAAYXBwLmpzUEsBAhQAFAAAAAgAAAAhXL22AHiZZAAA+GQAABQAAAAAAAAAAAAAAIABsS4AAGFzc2V0cy9zZW91bHRlY2gucG5n'
    b'UEsBAhQAFAAAAAgAAAAhXMGZHBOWCQAA4xsAAAoAAAAAAAAAAAAAAIABfJMAAGluZGV4Lmh0bWxQSwECFAAUAAAACAAAACFcX4df'
    b'tJkEAABWCgAADAAAAAAAAAAAAAAAgAE6nQAAaW5mZXJlbmNlLmpzUEsBAhQAFAAAAAgAAAAhXG4JuvucCgAAhyQAAAgAAAAAAAAA'
    b'AAAAAIAB/aEAAGxpbmUuY3NzUEsBAhQAFAAAAAgAAAAhXKzpeYerFQAAyDcAAA0AAAAAAAAAAAAAAIABv6wAAHByb2R1Y3Rpb24u'
    b'anNQSwECFAAUAAAACAAAACFc1qhNx4UVAACoTAAACgAAAAAAAAAAAAAAgAGVwgAAc3R5bGVzLmNzc1BLBQYAAAAACgAKADsCAABC'
    b'2AAAAAA='
)

if __name__ == "__main__":
    main()
