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
    b'UEsDBBQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAALm5vamVreWxsAwBQSwMEFAAAAAgAAAAhXI/8PCQ+BgAAWxIAAAwAAABhbmFs'
    b'eXNpcy5jc3OVWNuOqzYUfZ+vQIqOlFSQgw3kQtSj/kfVBwNO4o65yDaTpKP8e7dtLoZhOtOXJGDY3pe1117OqqwLygNSEf6QTHrv'
    b'ec1rkb4RsQ4CVr1uni9bRoK8rpSoOawXTDacPNIzp/fThTRp0txP+iK4CbjSH6eSiAur0tALPQTLMxNZq1Rdee8NKQpWXdJ9c/cQ'
    b'BitZLQoqUgTXsuas8KwXnFV00y0GghSslWmsHyf560XUbVWkq7BACUYn13nZZorDi/r14ErZ5apStI2T0xkcCST7h6ZImzGXN7u+'
    b'C8NFZ9Nr/UbFx+T0Xtn7qwTvkv15ZuFPIuCyEVRKWvyuREv/6g2taFTsz+dJJDhEeRTPDO9xQo8Ha/giIDNDGfTVSX8EipZwR1H9'
    b'TltWMi1ZVZL7OvTRFuOz2HjjDbgytdPVORHOLlXA4H2ZSkWE6gIgAvaBd4IbK9Q1Df9PfY7T+uhHiADXYZVWao1QWNCLv0Ih2uPY'
    b'X4UZQqjwDocfm1MPi5yTslmjXXP38dvNj8LmvnE8u2J//B2BoyPmDrD5tOoRPnGqFPgnG5Jr68E2jBNaOmCw+2HYBhK2T2BLDFFs'
    b'PsGH3tb+aBSrK+NLVStqfqgrVPvqNfYuvSuvgFTOcPc1VvenGyQ1yAQlr+krpU1AOF/efxI/ggQ8e4eGFV1rWAzNCpQUVgxuLFxS'
    b'9DNAjm1FMg5P2NKjMPzhIJKTRkK+uh+L/fSmQQ/fVVtSwfIUzLUcEADX8sMu6urP7xQjPSCoiLcb6CHIaujI8hMUKkh2YACdcnpW'
    b'J+haxXLCu3slKwpOXQeulOjPSXXwjBWSJFys1u0KTWMQRdOq1sznWs7q4jFa7k0dBoJp4W5GhK7PvWsxpEFutk6TMDSk2EVX1lW9'
    b'eU5fhI2rkQgyXuevHfP2OYo7HIzvZJNAdyM39w8wUwpBqlfpMe+9w6Ku63SjCWWRKIr3J02RZ17f0itkmVZzy7R0TNNysG3A9anx'
    b'OXMcLXEkwLPHyLfJyR+k2mw+7qevWUkudLbx1+Z3JCmOu878G6uBPIYNoAfrVvVtFagaaFQzzgSvKBoBq4GY4gGuq312RHk2ySCK'
    b'EcXnDmSrvCgyms/7asoNu8S6I00jO7Z0JID3ISLKOYMu9YjydKa90BeXjKzj2AfK9RE++FuEN76C9ACgBLziHfCPTRc7QIzyLnKZ'
    b'14LOBIA7OzIiqXby9HcrFTs/zAgEe6npkCCj6kZpZedOOKbHJHCxmYeMGuZynEg5kSrIr4yPPNFj3vKbeeyX7ZAJgWN3vWBv3rtD'
    b'GUI/01chK/KchrMquJmQMN+ry1QUGCj2XShsy7stbYdMBGjwI5gwMXTg5ifMZ7fNF0bVgZZu+JW6BmMK1miz6EuH24nLJaB3zhlL'
    b'1OZErZHsYD3qk2D76Z0z8EOqB9ccCMXvixaeJnPHfYezb+kXrHum0yxHbMYycmSMtmuUjJfMVUwOqKPCIO04eN85slhQ7ZcFyiLx'
    b'9pAgh+Mxj91Qss/xU8R5CNrOGk1CQwkTNn9ZYtpBLtd5zltpRvunHdfFOVPfpsEOvR3FOJXfyregDSVqHftdgqM+wVYrRg7HxUtq'
    b'fRWFMU7yqS4nIPGKmTg0iBp0JUpmvo5dOxTjJ97iZFIRJ+tdFnpJfT4nU0lt+O4Y+3vsowT5vXoHapJMPXpeH/KtWcEhmF+/zfrl'
    b'Oa1O11JfNBEem8iZzbNCZ33UiT03ATEcFmC40N2sMtPhtWHzE9oSNjS6Izxta9RrBdeUrcQXoQ2BTN7s+KjbwYzA/Uz0Wq60EePQ'
    b'w7P+WKDBpKdBo6kHYYsdYatXLK8P08MsfzltJm//94AZXSjUh/EyK3PUS/H+FNDr9Kd7UBhu70woY05zLapAwXwqN+wN/J1xulSz'
    b'wb5sS9jhAdVuhYQSNTWz3DKLrpcoMU3O8cxGo6fBVKQsDhcnFNP6f5QUNMt61MEHrQ823vuL540n3mXSAn4aFMUnJxvSqvr5srBN'
    b'HE+2Gf/j0AZH7Tz722LW1e6/GP25yx6dXfny7Pf47qnnqHvUNdcdyKa7O8tLBxk0bjxOXh2cEf5DRhpBz1TIQNCizWkB7aePlDDO'
    b'A7tCq5zOq0EqUNbmMS0Rofe9LTqAvAYNGIA81tb/BVBLAwQUAAAACAAAACFcMcxupMIPAAB5JAAACwAAAGFuYWx5c2lzLmpznVpt'
    b'b9vWFf7eX3HLuS1VK5QTd1sXiwqyre0C9G3JMGDQhJkSKZkzRWokJcdQBCitGriJgzppnMip7Cmo0ySFi6mxk9iYtw/9Kf0oUv9h'
    b'59wXipTtbF2BRpf35dzzds95zr2W5RRRc6T5CiFS3TOI57tmyZfm4Lvk2J5PfOOyT1TS0Ky6gTMvwQS7ItPvlOIaNUsrGXIm/3o2'
    b'J71RyFTSpITT5Kb0unRWel2r1uaktJTFtuVjM4fNCjbfkN6A5t/qDu1/A/t/NvurOamVLxVSqTELpQXHLBkecNH0l2uGd1YKnq8E'
    b'f/+chL3+qLse7HZI2Pk+uP5QSpOyVvIdF6fstsOVbrjRJmF3Oxw8hjHLrJo+DI3We8PdDg4NB72w05da471cQ/OgAXvlpeGgHV7f'
    b'hoVS8I992AH2wo9wb2W4PxjdWwnvP2GMSAUkYBk+8QzLKPmGDuslyissAMKoxLlXYE65bpd807H5Ph9qVYOrkpogktgyNBtoxJVN'
    b'rlwhkhRT+Z891DZ0zdGVruHXXUHYU8qmrcsumoISU0y7ZNV1w5PdVApJsS2QZvjJDiiSgIwgVvBgkxq/FWe25NRtX3brtuBS7FW3'
    b'Fd+t+wvAlF4HnmStVEovp83Ip8Yimd5vjTLoBqT6sF4tGq68DLNUlZwGo1lapUKVxoeQcA1o5s0CnzTHicEG+YjUOSKLpedA3zWJ'
    b'nCVS2ZZS8BsfKbMRH0YK09OCFBcCKLKeVhr8q3Z2Jl228R9s+dBqpY7oQ6fb/0ErWobsuWnScJPmMxsgim0skQ+0mtxwFVP3lCo0'
    b'ZVPnusljizu5WFVxnXrNi60UpsSli3TVYrqJvPnwfwM4iwh4bI+y476jlRZi+wgbmGUivwqzqLWoVpn0cwkbsQ2Bg5h3LoEfOUvK'
    b'xfdm//LHC5cufPQhGMYBY/seyFBQ2MzUXHwfJoiyoHlcBPA43ucZPu9LSpJKMlIBHviKSrQimlNRbLAi/PjTKncYEE34Cw40ooGG'
    b'GGhQSqaeKnA6rYTyixqcFSLbaT29SDWHjjOf1cGUJUvzPFUytVP0HJyCqVIu69U0O5ct5qaadiubKeZIhkw1dWiyATOXNapi6VRz'
    b'sSVBaF22DFVaMnV/4exU8/TMzJt2Rm+9BsQyRhX+gTUZ2DA3j876Y/uOFGfQdZbQN867rraslF2nKjMFpZhn5blWKwXK/XzWd3NZ'
    b'f4F4JacGm8JqCVjFOCS0Caz6CzBHh37QaAtiIfTovAeElEHBaRhJo+i4UqJrkjMa0QyzqlWMaEoG9p9PKX91TFuOQhTPKCqLJ56b'
    b'Sjd4G05QuuI4uuorvj3tK+UaWxE7cl7JNYuGXHV0w0qTRWM5NRFhnKJnuA0aRo7RUtm0fPAHOY8qUnPAdW4m4bZiuWI0DHd5PDEP'
    b'WxUgBs2kxKEhlIdpiQTfPg5u7oebbdr6ss8TUrjZJSwxhJsdElz7MtzdDu/uhffvKNJP2RF4fNme4eZe8HSFhDd6o3tduidjYrx1'
    b'uPUgXO9Obs20VTU9j+oq4mJSQ2PBEy6GY8ecekZPsQy74i+cyPUegeRLht/vBV8w9h6h7v6JnUJ3bSJNc2K4LTqe8KMfXkipaSnc'
    b'+iy4sRLc2J4UacGsLBier0YSMbZtCGNMJLlJ2/ZZ9NkFxAJMyFYqpXiO60P+ShdhXlHBwUxRsU9prKkpSWn5Vtxyl9XcZTbvsmKD'
    b'xvhofqbAemPfL7GocJoYrBk+bYfPe8HDPmpuONg40ZpubM+5k11GmmYRQEE9oCrvrYUdsAcAna2H4Km3cVJsU/De3b2w22abytK0'
    b'SwWaljLYtKcBIvVSgpdWHBrMZz2Dg4dx+NRcnWAsAWAEQW/hTA7oBne3j3rsZmd4sHoum4Ep2VqCQg1pSjnUBR4B6vsk7PdGt1e4'
    b'MKMNcKJ99Kgf210mCwEkCPE5vLENMyMtr3R/bG9kM7Uc12TWx4SOUdPQMMglAmjJsaRcwj48fCZnJLY4dsbos5sAKkfX97mejycD'
    b'Rxsg56N2YhLGVGwx9oqOvgxhGPMCxlz6Cb9UBiHRRPrSLMup+5gIonAqRfwABMcIT+KDER8w2KCxHfMT5Dhm22ifk23tmXpk61to'
    b'JLTa3cPg0UrwCRhuq0uGz3aC553RXex4mcm5ahkZ4BLTBSYtAqg13G6jIaeaec4RAfgek8wvpPNxYRqFgggO6RJGhslMD8ZwDZHl'
    b'WYpneZ3KD0WSY1egvwTZCofYNzLD2RutroX9dVBMFXQe+U13e/j0X3CiCK4s11jKZVOEZmn+H+fN1ljX80dgKK91EII23LRma9ay'
    b'Z3pJKApIGmK8GFPg08vnES5Wa3WI9mloejXL9LFB40WB730FsHI8a8MCxB+IzKEJwVKzS4biWVCZyTPp2USGr2qXYeoHGhQG0JRn'
    b'lBn873RaUXAtA7SmmqMTtKInmwps7GvnP04lEbGr2Yu4abRILnNcO5+1TGadmNFwOjq3OX06shc3IA17ZcXSioaVmgBpE7gs4qoc'
    b'cfUmYLUMSJLEaoj9ojk5deacNA0lrNSK9Sq+86552dDl2RQFidkMsH0CLIJ6hRbaLmDqCpj3nTIWGQDqoV9OpUnN0BbVSKegShxI'
    b'TUBEhOyeCr7e68CRxbh+fy+4OYB2uN4JtrpSAetRK5q2cRh++y8cpQ0Sbt8K1zfwu7sdPNw/vktK+IXllFSwpdg7TzksW47jymbm'
    b'Lai3JPLDC0g8Yte8+dpbCQJFTNkoC5SounH5o7KMkiYEcyDLNkxjSY38WPQkvE5F50ToADVzmiyZ/sJ7alXBXwSVvFWusSEIhGIU'
    b'muMJ+CHQ53/JZSyujQP6OJGHXx9CviTsDuIlMW20vhFef4Y6poH+m81kKmPrATJ1ITYGDw9J2NkK763QvLy+ihuNvvh8+AJwZ389'
    b'GLQBU8ngrZDO18JrqzQBjZObY02cFA+PCm2AazpWkkPb8Q3MsrcpZLu6B2wEDzYRcpLwwWC0/oRK2V0J9x8wULcX3Djg/ALzJLh5'
    b'ByZ3wwd7ENg5ZAHue8EDCJH3BsO9drAm5Auuw9zu1dHdh1QwkHSlTyHJoxWauMMtQQHl+V+TD086USIdI9DgH4egIQY5O+HBy+wj'
    b'8IWgQlWOAPbZTnjvO2QX+Az6+9wiEbTorwHjMMTtE/avhr1DlD0Y3Anaa6DRHchacfMk049TKll1j7IwMeKbluFJRHOhTaOZSu9v'
    b'HgF0unYTNLyPu8yGB/tpyhp8vAUfCVdB3lD1o4076AL06NHg2oDgiqmQhlXf9DEqTjXhgMsm4AI4xVPNRhTR3kqNS9pTp0zbN2zP'
    b'9JchgOLxxasZ5fSZaeXt2TcbGXqgoaiFnhZuOaZyJgrGyaSHaTCmmhxPpByojq4OuABR+oxSMrKLISU1zss0UiMP8XAMemAReZx3'
    b'jzkB4aefi/LuJhzwAUDTW1SZ1IB4AKhjM2gyfAon4zH3KjyugAKCLz7D49vfDp7s8REaHTqb7Nx0gACcnp/q3QitlsbQit5wkvCr'
    b'NUC+ZPRVBzEG2ItDLjiP4aNbEGTwzAGTcGiZzyddy7Qt0zZOLdZMTyAfNpme+q2V4GZXwJuxukUgFnH3Y6DWonch0UgNu8bGiCfm'
    b'I/T5ATqZ/ruaaU3QL2PXEfonWjRRNfOS4UgIb5OTRJ9q0sRCkSfG7almlFiwLx1feO/akYWYdo6sZTkHu9FreDXEAgaYFrwoHkQ3'
    b'99GNxhGl83Wc3W4slIpKKHK/r9YAAhCc11/H2M4oJGopGskG3WD3GXrl+iE51jmPYlF6t65hk+LRE8Go+n9C0TQpap4xvjmKJ35b'
    b'xTHFr03T37IdH9Qsn+ICYN2xdc1dPq83TCj2l9kkvLTX8N7DBuYbEMt4MWuWZeievGLSVOhUfAgvV65gi7Lj0XZ0QR0jNllV+Auu'
    b'4S3gmZ3N8QqBFS9M63eG/94HO2ERNAuuK9ABQwYCEvAMs7Uz6nbC3mPy9sxrmJ/CT69SIt8+Gd2iWfYofQhSN3oIFTCDBbe30+TY'
    b'Khqr8O/BwWJOF0tUx1fJSWlESSvqnmShywvBcTV0YnEriAeDHgglgjDEtXdPJ3di15HUBVhssJMXlegUtfEFJ92K0x4rMrw/CDv9'
    b'o4S146lqR0lOFOG8mPsJlyMcUAI/Wzt4ooe7hxxxDHc7PGTHYZyNl7K8JtV9oW50gN19yi/lD0ayun5c4KPIi1pdYEyMOEIjGMKm'
    b'mjLWPnYqSp2nU63XagzHrIqYBK4FpQEJP90MPxmEm4c/vABCEE4nLkK/fQxFiPBD5tWTQUbXReQWQg2frYW9B+H9JwRRZ+d7wuDO'
    b'WCx+4/Lp58PBVcx9JNzbwRiI+I5OBS3S3T7ZIeyBi+E25vpM+gu/paGUMUj1/5A/Kcbj6H9jFbfrdyJY3EVdU5ghWIXxzT1A0zgw'
    b'HHRojqDBmILh29uYqdlJ4rtwlbICYdALt+Jg4vkT2A1UvQt8rfO9hgerCHaBY+imKrjRH3X3g0erIl0w7bPQcrJIGd36SVgkFvUQ'
    b'4MU+W8fkYKbhsQ/iFflBL3IVcJoDwEVP0HAiWGztcBOyIZG62HXKOMhR1XWHu/00BkXqDVSDwfOOyPX3HwNdis4isyZDXFY3fIAU'
    b'XuLhB8AGPm8AbqlXq5BFcqD78Gk3+GZHBOaDPkXhPIi2IYqLqRDKL743Sy7+jvzizNsi91/4/UURtw9oqfBLHBmtfwchPAro+2T2'
    b'59Atcy3MzsLHDy/Yu7RIBWfwDpYWh/1euLEfgwpo683VRP5AbYuik3HKFAncTKqPUiPBahs4icTqjm+H8QY/uDOgIYM68XGAgavy'
    b'pdBBd7UleQIoOI6v6k6pXjVsHx/u3rEMbP56+YIuSxQcnBJAQtyi0KdHXIiP2q/yR/dzkPdtyPYX63a8W6GPVRfxQTv+Dso291xV'
    b'TIsWpxvjTrE2Ajlq7I30/Ifn3//TpQuXYjzFsBCypyCR3yAt21clFuWp0jqbUDYP0G07gwgHQijbYVXwvWtgtejhg7Pdil+kQPIh'
    b'avQnCKqq8j9BgGJs4sUaH6zPJmbyu0Sce9K14tkTQR6/LUHhTNs23N/94YP3gZOjz6c2YHQLNoF/AWrRp7lkLcv1wI4BRpKPin8F'
    b'HhXQlWsansz/FES8SJl6mi5kV7jFuu+DP6HQqsQ+JKJrPpQ22qkaGA3LWVNv8S1rAMY8kJ52gg6EOmiJSsninR0lc0x1OiFbxTV1'
    b'XIdGaCUyP1XL3+qGu3yJbuC45y1LlvJxxgpSKnq8ZzuqOfaraLr+TgPEf9/0wGMMV5ZKlllalNIyyCzQaWRJvghpewZYQ/sYqM/x'
    b'IzZ3DC/yfH5SQ2M9FOaRrVLdk6M38+iPIcY+f14cg6Zr2DpwiLAk1eTHRcWviINWa+6VVgrJ/QdQSwMEFAAAAAgAAAAhXDcnxzfK'
    b'GQAAIVQAAAYAAABhcHAuanOlPF1zFFd2767Kf2h1eXe749EE2Vt5kFarwhgSajFQaMt5UE2lWjM9UkNP96S7R0jBqiKO1sUaHIPX'
    b'WsuJIFBF/JGiKiwGGyrel+Sf5FEz+g85H/e7eySweUDq+3HuOeeee77uuQqC0Fv8tXftNc/zR2XslVWRdCt/Ab67eVZW3uveopf0'
    b'cEwv744GcVa11+LqdBrjr29vne0FSS/Uw8s4K/MC5lxNsl5+tX3pb976++XT55cvXNJjNpIyyTN7zHtnl89eOK/HJIPhqIqLEkZd'
    b'G8RRNu/5h5/8/uD7+wePP/Vb3iDuJdQ4eXhnsvsFN1ZFHEPTwZPHk/u74w/2xo+eQmuaZHFU4NCd+4d7u4f/euvg++v+toHyME0q'
    b'WqiIAJ8BDB3f/HpyY39yb2dyd2/y3WeT7/YBULlVVvEgqpIuLvLtzuGHz3RfVUBHP4l7uNDzZ4dffCb6jIWqeLN6N+/FKS3Wq+q4'
    b'Fn1c/N7++OOHh588Gt+/Mfno4eFHz5HgdAhd7567aAJMBtFarCHqMS2vmyF33nzHO3X+vIVDUqUxjUZskKu/+5gX8cb/+fX4Y1yL'
    b'wCIdd5+O/+v55KvrumtY5L1Rtyqx9/7+4ac3xt/ueIe3bgMR0BtlUbpVJiUTdvDtD97h7tPJzl2xCzjpg0fAFG9yc3/y+WMTr0GM'
    b'gkeIQZvn9eIq7lbIzhV//N2N8b//3jt4cp3m3tgDeP7k5kPAwBN9IAYCSUDam9x7MLl73WMMcUIbxu1g/0efeUjVkxuIwuHne7C/'
    b'ngPpxt7k3u/GN2+Mbz5s+50WYVPE3ShNEZfJvUeHezuT/a+Pw4EbJ/s/jB/sCw4d7sLYFzi5vsIQlqBjQYuASDy+Pv5kBxc5FqQk'
    b'E5ZnhLBbjL37fOqK/Tlc6swczL8teSrXnXwB3JOUEo8ePAaR5hOoQXnjO7c9kI/DO/sHj6/DZn998N973vjDTyd3dwDk+MFdb27y'
    b'+W0POg9e3Jr8263JV3ccLKJud1RE3S1B9uEXu4Lsyf2dyZOnYpssGv94B35F4ZI07njjr+4d3rtVI1WMJd599S/IuG+emrM+/MPk'
    b'29uwHqJ88ATmf7A32XumMAQEDQntgnJIelEVayGVMkGoAtKsS6tiFCvqqlHEY0xRwZOeX8Wx8KMN46t1MYEP5Yp5KoVw7d2YPH9g'
    b'TyzFJHFeV8wDO33WhkNXGQ2GqUEUo6CpbWODTY7RyU1ChqOytJFn/tfQmDGxJyaaENPURjAfVd18EJ+LVoWeq4bztk4AyP1MteG2'
    b'vsDz2YdxCoOHB0/+PP4Wd6nKdDMI/M1nljGoAAnFi40kvgpaCzmAOhg0LXwN46KfF4Mo68akLMlQQTvbJDQGaFCggc2JmJjiiHTo'
    b'W1vmg5oma4bKDz6l1kMFHpXxmSRl0Mxl0XoWlGI2SlP+usDcEU0EnHdUTRbYc6ueXERX5a+AOKnafpSWMfTEGzFuM306hyAfZVX5'
    b'9talEdrvLL7q/V0cXXk3GgbkA6RxhXuMu7TSYfwu6c9sNFhlk44TxSSY1R9l3Qo9gpi9iqCK1mByCuJ0PhoAQhtROopDsSeMSJwC'
    b'GOWRdIsYtu20nk7YAJv7XqDghDCprb5guvpdD6aVvJlFYgxNQO6dyrMKAMMU6l8QNqEaFYgzfm6bZKyOqirPghQFtsUWt+Xl2ak0'
    b'6V6BfQAqcY8b6JH0+wwB1aAvAAiCEKGtISIvx6j2Mq5OViBH0B4HflQk0SxhgMYXfxoskShYhDbMB6NUliSNCmm1XNTrnd4AZM8l'
    b'4BVlcRH4XaTPV5SGx7EpH+KPMkAm5auXJT8AdhEP06gbn1pP0l4RZ0G73b6wehkQaMOCRRKXAY5vD0CCgpWkB5IFm9gh5YuSdYEA'
    b'BxnJDninYVhbu5fAIY2E9+pdk1gKp8bzvTe8ZVgpWwuE0KLTi2PD9jDqLVdRUQVvwfac8MMFG3JZBAZAdofbxSgr233wdoOC1HCb'
    b'VIS3uLjICkd8//zn0CUUitEpW6ibdInRSd8uEhsWEuxvvxIS7iqkr9xVhskwRr+ugWCaX66sWAS0zHVaJv6d9uU8yQL/fT/suIus'
    b'51XOuzT1uCSDNV9LZll08aQy0dJhBTHpMBVaglM80bYkvIFe7x54Mt9Mdv7kTb54fvD0uqfMqj5svbib90A88CBG5VbW9Y+T9rKb'
    b'FzHrlxYsusYhx1uSLDyWM+dJ1tpJeSbJQCPz6DBU0vl/1z/zXV2Fe3TCe/99T3/OqRlChhmOhSGP/pXXPnFizlviz3aVn94c5hnw'
    b'NInS4M3Qm1cdZ5LNuBcw3vXjxGYhAAkz6TGMRXs94m6FmtmJZws7F4wd7gpL750gQ04/MvpR4Y9tQQ3MJv+pDSb5dNRdDwLhkXgJ'
    b'B7Zed4VbgEpcBCQi7q0kHfj0q6EPJPr9zEdS3d4+91bQ23njDRBLhZ/GvGTMwVrZ7O3WWMQ2/j1kp8knJhYIRSqRRKRvG42TZqnJ'
    b'lhUY0OsoB8UKlBBINQQZ7medlo5Z7GYz0NA9Q+GMibDgTe8vPezknzRAzjccduqpACFkXNIr22mcrYErS5C2xdlnujsmDRgq53j0'
    b'gMuZ91fwEzbUHCBE2TMhkGRrB4mmwmmF6aisAYTAfwah0kkBqHUA/TmcShgoqX6Ldn/uxAmglnpC1TVHKuFn9um+Jk4xjd2u7fRo'
    b'iI7sxSgpysDeZtQ3aB/Ao0ENVQTW1g5hBthk7R1tEFPJyqGRY4Eme5d0QsOcVwbzwaQvCkjtMvnHGDUDwlsGQaVxITfjMHNe6FXr'
    b'6J2fLoocbLkddp19xzt49gg0IkVSNx+Ov1TBpBR79vKqJoylpDKVlz2FnzCpC6IfSYFedkkQ74qPNh5HRHdDfF7uHIUsRat/vAOx'
    b'gHfw/DGEoJQQuPvD5MXe4e4exkaT3Y8mHz1zCNCbi4jTQvMe6+NA4wE7VxrNQlngfqrWDW69TGNhcNUmzQ8GCA7PBjRsyIbLHaHE'
    b'tusKlf2tt+OyClZz3B1TjFahGbiI9pwMOdt19PaPtOwh+FVgC2NQkS1vlbYmakdD79eL3ir+XPIiOAerhmDh0rgRDASDIdoIn+yo'
    b'Hzo7izghaoHh9IDLYPswJCP8+4LpAVAH/SZ4UkNiRSwLXpc06vi7zDn5YN6zbjrqgXeo8QV7YzgwEkHDIQr1oo5Fg4AUfyONrQ/y'
    b'6+htEPp+2Lb1lCRLjiOm10ZRqx5DrJolHGpDDXbAUEZ6ylDDs4GhrPDq8Ki5Tup6npfxKUmwqbNsFizYqo2XY9Acl3p8duXGQoTp'
    b'tMgY1Gnm+BMaKeJU0ykMVa1CA2e9uLgIxAb1Q8OdnA91Na9IvSpekDCTRaDw2DJPFNuqGUvs0s/X9DUb7WZjrTPbZ1L4yZgF8rxw'
    b'WkEjQhYUYEEQOwLNMC+9aNkgbTPtPeVB5k38dF55xfSpAWUjQbxiCIoy9kJk6yBl+t124BGkLxMcYhJnz1cM4VbQ80wlJ67EW6Yp'
    b'EP6uCOrAN7xwNQusPE8LpyhvcUHN0+ImYKMrxPw00OdNRWylzgBo201QtCyqzjTvomEnn3UdHXylbuSYbUNt04Hr5ut5gWfdzhY0'
    b'8IZ8lv/5XuY10XdB2ymtN/QePN7nVDJns3BEINy3UPT7zkmfxVC3trpIqdt+2MqJjju5F/cx3ACKXxLEXKemvyLo2YTp60mvF+Px'
    b'mZG7sWDqrtowNUo7M6Il9HqgP36LXzQL1Q/IRUzNZ3FXT+WDYVQkJaqshb8wDibZ19+gxFkyUZYkERulfdqj7ArpHtqGMk3AQIKP'
    b'BNtp2MnVFQmz4816kf7SIkBNswjND5sSGLwO+0ZFs2s0iIorVliLGVP2PRB/hICbBUeGCNGuC05sU5oIpgcJSAn7rZP9HZQ1cpBV'
    b'mAvxJQe6sisw1rDT1LiKaOGEqa8m8qUBzefItqgxRblUiJ70dBpSMc4223o7WiWiFE+oAe0+85s/LbW8Hke4ndQjEoO//Vtog11N'
    b'sjIuqkv5VanIV+gC7vkDcA69yZO98ZePALTONm2w4dP6NeyoOJNyavU9rNYtbNdFDk9k4KAbvT9O4HXz1F8gdMH7GoKFCMDRW7BU'
    b'i/D38t6WS9Hb0CapcHJjUneHOiZeSQYCh06D3FFWnlapc+hH0AXggC5M8btk1VA1OGsgS+bLTOpps2Fa6B+RW9NpLf6tlnBLBuGC'
    b's5gd7SmlqCN5d0I3TtFrMbPA5nFDsszvaWqaxuAAsb74ETgc8WoOdjJwPWt2JOuOnsZ8u+WCIWYggyxQknMm0UBuu6y2QDbLuLpY'
    b'gBQU1Vbgz86C3VzDDDLejJnRNYfULggzMy9ON7b7ehiKFAvoKeiA8yzkC4cpaNvOEWowUq52poPVrJhqhkaHAa5NOz5pbXhjMnkt'
    b'RH360SRJ/0kJXHu/XlGmhQI6QpxfVnx9vy67dmh2nJQaMkoTarSt2jJEw2ZJknyHnqhw7ayQOOjRggkfxwq2IdeOWK9K8VTrlFWR'
    b'Z2uW5mzhIi3j4kf0isyvY0hXp1tREftEVXedLtYsKyoSoMLHsVMFZPotczNAIOQS8Tw3t8ACthEKn1XUi5TTxquB2u/EBWazvKr7'
    b'rPoKGwsK+HaXahysSgsUK7Go4TC7lSx4sW9A0Dc7kkDLmdYRG4a3wEMZtCmE4cT6YcuT+WUzhmhp/6olqqWklDcFLGbsq+956S6B'
    b'L3oX3Agl6WlRoAhYhCT6dNhotv9hFBdby5RFyovgFyvmfd6ijyUKfucX4RJY3e6oDK4NMdjOquVukafpPHbberRB1jQKlqzlisoa'
    b'5ULI9KWwKY5y3pJX1NUgptSSLucIxEA3gseJIJvzKHH2aafY03CkAw2tfgdg9Rk3AM5JJJiLGhn4FuzyzGKGFXePMXgyEmwzkhkQ'
    b'cAxiPjH2zi8i5njv6EqEnAmqdgkGUJ5XhbGuNjCPN/Mb2e+YJ422tE5AVctbERfYUbcbD6uy02SmKP/hbKgYb5/+BovCcYu0FgxJ'
    b'nEx1eS4MxyudJdyS5uxU7QiBZZmR8qc8HhPYIoEzVDuwCbqr+opTlb/U7EQgKPCaTtdSIVBx86si4lD9DSfAKL0h82wV8WEL+l5W'
    b'nmXFkOCOvUfDpNmPPdzdOdx5TKV99/elJZtm3F9a8aGnN1W5cZIFJswK6X1lDWd6EdinvpFKtZ2CGQqt2vEW46durjzO4lLFsOzl'
    b'MJIFHf7/fu6jBAha2sNRuR4gXKlyX2umuMHDFJ1GJgqnJL3m0Qo9PN6FUy7hZAhaQu80gYah6DLjiZpxSG4YbSehxVkEdeX79mC0'
    b'QTZw2ZOheFs9zqrer7w3raQORbRqkOkzJz3DYWZkTIUMM7GaQa7ci6soSRu4qfZ1iBsaD4bV1izBpNpFvHJ68PjgT0+x+hEOyvjm'
    b'i8PdPao+te+qYNznH5q3UUoxLAgxEGcx5bI0tWw/WRsVtBjzDqskpJWiwVJGuX6CQqeeKY8AoBvRzkupnFb0EFrmgzliotJLNhQe'
    b'cPxGaVVKTHhw7bisvyXWNGSOETQxHCqoowRrkPyz78h8KQ0VKRxVW8mIo8f3wSOuNWST36rVgjCEDmxqBEFdp2UXXMpaZypSpEpU'
    b'N9WFHWVI8xpqpKnIctq8DZjXMXIdQnn2gU3gUo5Wm6wr1tgczXDtn+DYeuChdY8MO+pBCaKAJmQ16kHYhF9kP/gTSzuNMWZ+UCQG'
    b'TZAD1Oa8HpCkwxhbHBDVerB+9LEj0W4JQHXPdJBvxKcAQJD3+6DPreIaVzdbVwuint5VGmfBHG0erzmmuWaUimVU0LVxEfiZ29Rp'
    b'Sz+/yRDaF8R0k3ZBlNCh2SNLaPvibB10dlt4ZqLiV95LGNWihnuqHO+NJB+VrIx5qKHVeags5NMjeCEUCuFj9ot8cFr4mY7bKbCx'
    b'fU6u3esLZ5Mb3cSZSVI/tG9Q/I5puRys3BtZgwHulGmWVHL2R1hSxdh+XPDeKGANdsrYWTCZx4ykrcKB4rwFdQJNfxFc3UaAnBKw'
    b'FjSvjWpS4C0a5Czp3xGzedPMmzNtM5/mUW+Wux3/QmGo/QsnGI16yzTRCUST3pFCSzqB46YZkUk2awVt9WDeZzcMltdG5mDjqhsO'
    b'9StfdGPycTlNQAnQxTt+XuTQVOXELDYAm4BhZiWmcQUNfYEu1mxpctyKTmRmkq3hdUyQGbBEbUuGhVHn8m6UxqKy0L+Sz/7mEuj5'
    b'a4NoMxmMBmeKiEC9Q5WC894vt+troGoTECn7BV72cFTBcVdJ7kFSlgBebigl4urlyTRYVLebmItycRlS9tujLEEFHAiwaMG88a3r'
    b'kxd74iJN7BwjUjvvTpk5rnE+74E9n7LmNFvIiJiVW4pOsfI0w81Z+d4s3qTRmyBGfsptmpIb6zzwZRarGxKVlrdW5KOhU49PEmyX'
    b'H2h3pe9eXNIpYjBU4tlv00cY1u5sypgRNPwY0UTZV0J5liabNwNiyHQPUi2o5wh0sDRT9LYkHB0F2tmIfLPBvxI44XVWSI6TOUaW'
    b'1jMOZoH9tCRzBluI1eIozKSb5L0EZTO5Xdb2F1G2FkM8DHDb69UgPUNPKnmmvQoWEsrKM9pgrkcbJMjpd6NqvQ2/Ah/gfzhd2BNt'
    b'qp5oE3uiTewxk948G/5nrHgK/b9IzXCA8P83vLl49q/hBEEXj5TmYGNBJM/jIQX32ZbfOMBQ9AZ4m0I4GiYf+aQgI+G3qcxpVDKs'
    b'YQz1h5WFot7Qor/+toF3b1qSQ4Ly9IJtUXPtKn7MPRyl949G3lyuxdNq149co9UzDvpCHV19pOGj5V2uXSriwSZ7J1+ImJ3KxCJX'
    b'hJXVsnzZWJBA4ai2I5GCOtUHkikQx9LJBTnJFlZ7UrTpTGpYVcqbHmaPslhNU1piJuYcxIOi5WQVLOday9WLAM1EwEksmWpGRzj4'
    b'r8mY22NAIakoKVoVl0QgBMAYod3WtHZT96Awq+Hyk41BsxsrgIk6hynmxETVsigce3rmO24xdpq3YUyu1mH6ep729LHBOru2atck'
    b'DBUCs92oIOfRztdhfEO4tGWAqsJXClwVpDTZiEWaxr15cgCImyYINc6cPHvOiHSx6eLJ5WUXKF0z1grAOO5n0PTR8n4ZLqhZitgp'
    b'M1U/TbMWxMMNs/h+8mrSowINcRtprGeWr7+OhRsCILsScn4a9ys1Xe+MMVe9gb0kldbbeZ7GURbY7m6IUcWMqfTU2qzuaulDAXHB'
    b'GqIKxCxNCaD1eCeowIGjss5HU/0uYWx4ffLP/ySyc1TI9PzB5P7uweNP6eX3/d3x7a/1ywHlxC8ZqSqXYLuijzN7JDBHraX+bIF1'
    b'JuiGyoxaqAWNHT9y0eV1Fl8whjEYyWPd425mOU1o7jVDobMFGeXl5MNhK/+hyLeNtbyjMErK9EmiagA3FWck4ox0koTKiNqpTCeR'
    b'qRJYxppH5bDYVzNS7Q3RyVk0AUrb2bmWRvqJqzpKBEFtijw5otLxqpvrtaGETWGn8skx8dDHrRHKExw5en8sKXvVANKsrLbfJnGF'
    b'MpZabMsDZSXNRPmGvo3imlsr2yGftuhBqm6f3q6pZqfWVoVe1m3PSYhn/RU0ArM4s+Pr6rHIjU4iZSzUIvQwwIuaQsruqABGVPTI'
    b'gN44iKLTCEQUk4vTxjt291i0kZsm2qtUZXr0G1x96zigSnZR/2LkuRDlWboyrelB/rsfK8QuXYgB07GEsjQ1rn7mYVTG62cPYHhi'
    b'sldqggCU1nvsVwlcjzNl6AyLERoPFhat34l7s/hwo0aVkCvU60+uT76865286E2e7R98e5/+YsXuN6yH3T6Rqtd80y/6Z3nbDcS4'
    b'bAulNHAvXAFbtRXWnwUIa85LA9yjofE03wTEJ6MGSW+Yc3hgkjxlR0xSB9HwL7I6H/QE7Daeoc4cxcDQeZThTGviTWjrYD2jQUmE'
    b'U26M7eGKwtDwVE+KxiX1OEP82Qb7jTJp3UujbF483CNhoG98DiLPuwZ7DpizhOeYhHSzCq5hPmwjnjd0HDGwpZ5Pz3umt1zoteoI'
    b'Nb4Uqy7lqC5srS3eLlhvGUSacs7KUzJanv0Ug7VFi6CEcLwI2rylEZDFvAiSVCaDUUputVEv6hlybF1rqOc74s8ROC9y1PbaxRgX'
    b'mssi+vKy/rgSAaF6RcwghnV0tokbXqIkSg8tqfNsVuXvAfbBtVXg95V5vwvz4sLfnuZk4HOLwLqcYjlbohLPJXmVgW4d+0sNHbWY'
    b'q/Yo8iG6o+LvMI33btPtM/0hFtJ/f7iBfwJncvfP9OPGnnsRzajX/2SHEJQr8VYZOM6ceDYRNj9ZxXSRerZqXBmp53Tqb6ngq0Hz'
    b'Tonf0Ynz4HZaD+haxluo+kr2C7qW+TqqPli+oXuZKyxRA2tfYXFNr3mBJap8jZtrSbtK8RY+3SozyZiDpF+4zaQUuvgX6rIIa0kH'
    b'zLpnxi3AEh8r0fM6Pr9t+kse65R/BCd7g+ysLL1CMjDNRc3tKirWYpFiaSrbbajEVg8Tj1rTKPWSL7e92FnNsSpWsbfpLkz/KyWy'
    b'pEw/tBXptCMoscpaXpIEdSvcTIJZheasIuphjiNB3XnPzoWcWjBrZl569twR96XHkirkqem6sUa3HU1Zr7+bYyYrYhKjySm/9tMf'
    b'lf7YEOvY8Kr2RNC+4Zy+LZpaPVelRY4XZ5tIzjbXkfuJYcpLoiF8ADtuWbCdgO3QdqHqoNHJUOImvR11UaVOL+deX/LRMvD0al5c'
    b'KYdR13JyhVCo7ZI5Jf1ekdP3yueS7lhVbEFsz3Ydonmvi6W3XhCjLTYdszwFwSQDzV0LU1GhlWzhqWEzDV2npp59gPF//AA2/mnd'
    b'1lNehtAB+S5LEbJtv7YdIn3/D1BLAwQUAAAACAAAACFcvbYAeJlkAAD4ZAAAFAAAAGFzc2V0cy9zZW91bHRlY2gucG5nTLhlVFvR'
    b'1gWKuwR3h+LFpbi7u7tDkeLuIZRgLe7uLsWhOMXdLVCKu/vj3jfu996PMzLOSbJ39lxrykq0moosOgoxChQUFLq8nJQGFBQ00scF'
    b'h4Tw8WSeuyLi4wXaXUNWAqpmkvTw4wbOVlxZHAqqPh71xRz+4x7ZVU7fHQoKo/8/F/SwS5kVFJRVrLyUuJaPyWnX13HtpeT9RzNL'
    b'3aiioUMH7xJ1bRC9CtMAse6j8pmdkQ5Li4UvS6V121fdGK+O0bxpTqaIMJBRQ8IeZUY+ODxUDpSorlmGTAHAboKpJ4rEWriALn8U'
    b'S2DOw5ZuiU4gJC5PQE1WbrGaem/JeRf5ci9yv7fuPxWY43/e+D472+ad23Xvu+Z42rxk4n9aDo7uC4si9ztwnplFpAi4ECywlWY7'
    b'fmea8Zuxed2CP7wPmgmVUhAs23Wbyf/Wbt9iV2o31o8p+pISV+lpVLPrLiBy9xsWc710K4bC7+DZ+0GEk5PzH4zp81nuC02aOpgx'
    b'J+hC/zVIuUkajiYXNxsnkLad6knL4zhRlvzRaDhP9KVf9MUIzfgl6kHV7zH40TtdrlDEOLOdqsZd/yb/IOmgzvnUmGwJBKCMR+m5'
    b'79jyhaAGRYDBYAGxeJZPHYbjIN46jSbt93jQ5HczBUJuQgIEVSUMWD6cQ0aXpw3G6vRR39WF3LP8pPuUgwqkfE+lCPwGg6nLoriY'
    b'847zbsHXMiIiog0xNuahNtObgjS7wjhZ6VQpiv6I07Sk9yxHCxUkhK5PEoV5UaI0AsXtqgc+csPhCUHnOL2d0Xcl7iJT07CnEVfz'
    b'/cK9D3yZtVsKcpc90c7fa0BlqeZjzHZST4GpptIyMsA6MTTP+LSEfJh+OEIEm+70tK5xu+gVDYFHKfajqArYEts0ceFjqTEpVcZX'
    b'wfut4Pf3Sc+bXJNnRYHPBfc5i2rdwcPzqGzrZ8/yegmT+jFU76laU7o3/tE1wRSSiAuvRQd0xdVYwT3VNF7oOdDoiNC/Xzcc6Ljz'
    b'aLVGdl/Q1L1eemniX+rjFBuBiRznYoUElkLUCGZgDMk5kpZT38EkN1yORVE2icplKgNmC7DqVEcr/M8pIha5s9QLHwNZtCLDGxLl'
    b'iPwhz5zYfQf8EAECe1JpJHAh0z0w5xIZLqlyaiSNZbp1YYRCM9z2Uyj5HRNaIqHUe39CWkQE0hpMWHjn2iAts3HQZSvxMwCMhAGX'
    b'cYAnjJqB0XcWhgQhmDINoii+dzf2WDUY1SzoMP4qM/QAY5OHqBUOnHFpOuZRtlfqlrfOWXI7LDJ8wyL2m/S/zcmZwYJEQ99pYGM8'
    b'GSOhBRlmSvjkLAquMvhlCRgZywwdSMZ6RxO/oJDZnywj2nB7OKJQxEyWJe6mhtT2zdYhjrtsD7vVykmWpjENfnLLvrcOnWG3Zpa4'
    b'FivjXDc4EuDklMFAPZiYl6tHzyrFSl2wVm8TL908t9dyTp2yg+7qZ1NcFinx1rYzD4qPRLAxR+WgXXP8apVYOTKSJlhGtVModh7/'
    b'y7UwVjlfLXrBJ3f6vN6ps/28Q8rH/ruN6Zw5Q/79/YFkvNDFfnsUAF+enxsZdZNPs6HSbfrbJRi8Ek5MrQmsjblAbdX+xZwUMSCN'
    b'JQJv6aJ1rUV/tjgukQVUD3RQyfPXow19bo1NWddUKn7qItiS7Em/Xal6v2+zkxm6yBsaIkYkTfs8i+SJlmpJXOjP9u81nvFrcZyi'
    b'UZVI50XfaQ6yWOyZ7zh6IVehRiLKLkWPZ9fc1tNiy066tOrjfFb4ff5z7344426dLq04lcIWvOH0ZBu+ExEOCs/nTpKWGFcXFfQL'
    b'nKBMwvdZqPRaigxt46XfpZRVLwLOXt+s9eqmKyV8pH7R5LhXx0SGJEwLJkbkBYkeatLAI399UeSNnryMYxkYAyqXKF5iB65Lc3I+'
    b'RRGG5Q/YzCTPc+VztNaLl7UoTU18hzde0h/WyiVMcaSwhKSoaofBDTDbQQM8uX8egW1f/vH1/Dln/YyfMcwOH3FkhOK+xFNd+ZQC'
    b'ApSMh9HSuK18jqh3b9kcDv/8I1GdjLBl3kdvMSDaZERYzTfL36CpIk4fKS0eqBBY8GrRbRvIlNc0qPCM0JN8rv7a8y/nsiFOOLZa'
    b'm9y2smk805IrH3mjoW75r0UjFWWdy++RziXP9iBWg7SjvrrRi/BIC0h3jSUkonirSnNl5th/PK1Urd8qGwbsx4uMwCE5S+jcS0tt'
    b'w3rEJdD9gXvFOZTSIcebPxIatOAQORbTuxvPGdtxq5zHUCwJUGP3/Y3sKd4hsMfxhKT9n/hRjjK0OUnfl6N/j22INftzzVATUrcN'
    b'm5Ern06kLt8UiAelvZFijGlpCrGcxYarqaRgr7D6vqmGJK2WMrAm3SWnkd/yNcERs0minMkvBYe9CLSsxWZ08hvUy8XI9JiWEiSU'
    b'qm6PuVEb6952nd3koyAttEyeC62g6DxqvSaw33mLGLxNvtw1Zi/4m6i3hIwSWoKoQMAm3Rs3i06N3d4hMbGUVW6EhWa5W9E84Igf'
    b'XIk4EX3hUUF5UqTGU7B+bAY/wHw/D/pZxPIODvjrX2j235xWOQo133m3EpvymOPP1+X5SEgLkTJNOrgxLR5/ffP3s6ztpnmmB1Iu'
    b'lYpdssGTQs8Q2gSuf4zzSHa0VWUvDMgIPGmqr8/fiUcM+12bQtu0gn3gvlUXfWnN/xFHRpm2Zb8s/p2jIYgrq1XHgmm0rtPvnvK+'
    b'8vkp7rhg89jvrS+EDxSiZqLj4awWaGfGvqfwzJalMK7vhx83ePKnLt+RClc3ZvLaqTu+SSibKF7ZczmdcwjNoahVmqJQvGjIXiZS'
    b'fJOZy2pD7VWxjVwSkYyIOIJ9GstF8QzVRRrNkSLxbKidnnV/0YX4lvEs9RqJE8io/giVR74w1kwphBWzzRqOhGQheFEVtEl51DsJ'
    b'aaLd/vF1+8aJq7imTWoqInhM+0y5Z6yblb+/66CK6Cca4R+w6wSFKAe9h8Z+jttivviSuLs+s8XTTUNtvMHadkDR+40TBK9sN7LB'
    b'K+9dUP6+zUKgwbQMowSeSGWwAxDeCdEMFYeLGGVP4mdhks2zyCfOmDVfGBzVrglmQsYqPs1AFQzpFj0WwUhZlZp1AJgINhzfwUlS'
    b'vLmpE0KwNdt7d3EH5g2muuqOTxyFahwbHDhIa6VuCtDxPXh0SkRqDZHqcDvTiqe/6MQAL7bTb/zz1L4yTXFbYvMP2NpdwJzKij2Q'
    b'3x8/fD9aYMbsGCssoNfKgSjN8fTRCcO19EyZvJ6tlczyFZW7TbW/fYHT0TQUB2FsyPzgiJlGLB7+BLemzSXG0a0raW1wjmVbjaZl'
    b'ttAoPsCfbD+Ss1HheepSZoQNyD0Ibnzvdy/I7N5vtG42fL88Gaj708bMnqt6Czf8+++XH243+ODTOXg/PADju27P08KAGcFtLkij'
    b'0nfrlLST1OFMAHzoOFgV5n+WY2On5ZVHRJ8sG2IpJbMGMRldHUi5uh8h1CxTDwoHIv9syy+pf6crrlXafTLJf0p7bJUxttnO2cjR'
    b'RuiNDJZs5ythQQ65okuTe0/fkNu96aOH5r95lR+VuGQRhinRJIOrLH6TIgloh+5CBdX9xHWkqeOj1SAG48top5nKIndsodFXmQ80'
    b'd7+eupQSZdA8vVvbHqJcVaAtbdES2yEo7GHN276e7DHOaLYvDWexWq5vY/rnv5hPgLizQrO/aw0//dhuqxiavZagTGZuitCKR+oF'
    b'ZMD3QdvMnBNhCCmsXd7WBgtfsTNv/61R+5JSthtxS7V0+9zG0QVuv23t0YWGTsKEBonfSWMJcwx16xWg77rfcMnSsi7Ig9FsfACf'
    b'/6gpygk0gXKcJJkaf9F2TuWl36wRQaFq5lDZY9n/ijlv9kto57IhOioGkYRQXVnyJXBLuqF/2u5svIvUMrmdAR0i4/w8dRk2yzaz'
    b'iS3X8VtuUpGwL3tFTNr8RqqiGmOm9sh+9aWNNSneTbQ/eo79E9rfZ5nX4M0VgwIKaOibzXNNkx17EaSfh3yN3IR2l3ZWPvhhmfu3'
    b'XIXdudoiXm8WCh7A6gISLWD+mvSRsuexKDj2F7facN4VUrViEKZ06e7zhBunLNmT3P2RZXIUrj2+mZmnmicLPse1q5B+oyfres2c'
    b'EhJ4LnFmVdy6fmf3Z2i9a/yRm2v6HYwsOgXm+HMyZjgxOLhWtfnDV+T7bahSSHz4zQ69dSXNemAkfL39QSHsZikHrKMqomuSFE9d'
    b'vZ12WOZ5Uh3smpLSWSrqyfBuEVVrpy5xIXvtHOOXXYWHXXSQB5LnUL9g49pvpfkCelfxwsV2ljX+k7tWVh4hIhioicRD3xNE/tUA'
    b'EWZoCM8rndPYF22nfeytDrNmMZ8zAP3hy5ISw7f5q4twR3ist10nEeaeEaGzakWFZDCfdDeX/SV9kSE6bXwf3GOgEDcOS2ztwd4t'
    b'pNuu/zOOrgQO0Svdt1hEoIr2whKh/Cv7W83EPtLWVvDAj98aL/Px4csKCa3Qp/LhvnBpcypXDysk3Jyf2XDfiEZ7QLx5llJYcxzo'
    b'XwDtgZ7YRJIRIvhDNU2j9YQUR5a3Tp3MkntEOFGSeLExhSQUOSkQ+zKhsgm+LBVL29AFt/ussvN67EbdMqdWq+NWpVQ/3VtKQN8c'
    b'B0cWET1QTaBnTNpR9gPNCPSwQ8UCFwiqW6T/bUfoj5AQ88tfATJLZjRU4DG0bMJ7LrDl8sylMNOU8SH5BoaEnvskDAnEfUZxZYph'
    b'K5Uq6Pqz58DPu+KyKuqkXE8ySGQ5zVRi3HElSiaYSoIiR052wFLOxOfP5m+wGB1PK55WDlB5F6x26wyVjxAzW2dd2zA0nxnUaMXP'
    b'gxFXnjhbqNWNaYz4L4RjOZIkNKT+Cl/YHhsJX2odcTOOXSejQEg53Fu7uUAVupc4JezyVuQMR7hgy07sPNrsJU2CxZ6gUzRspe7E'
    b'+Bzy7H2Qnq5xRnxp6LuYAsd/ag7sgbnP8/N2E31ZOud7UQLEGSp9pZ7WodIqUCNgYPsaufd3Xp0XeE66eD9SBiVCSUEic4Mobynu'
    b'V5Hzih0yag6RZX1FsmHhoGViqCfUSSaGiv3SSaH9Cc2yoBVzBv1MeTgHbDHaA28jjwbrhjlPb4EPRTLItIXq8NnysU8w0UNXm/kJ'
    b'FxCl0A+LNER/dIOywZaBZenbxNaECsSjQvPFvz+wreQs3woef/lQ7gctQwbMblp1oONRd8oa29+qWsw5XRS4ooDxTqdS8uCYefz0'
    b'yMNKVhs0KFVBMi8245RVw6fkVQerm3V28zb162D9byczLvP/LLs/47oRB2DYVnlQIIFy+jNm5BRhQsnxx54dK1Ad39CYvyx9orjf'
    b'9febKHWQrv1gFXs7kCz0pWB6AEBYsytwy4FauKV0S83iM2QBnfrm4umZfSkxMOcT72eMX3I+tEzIda85dO+eJEU2I6NJDNNTCGmB'
    b'nruv18HtF1OfteEw+Tei3QjPQ+oX48o+y1G+VFYBWw2j9XjB7NrF3XDrMM8FzlSQhY/d+OUZEcaojWEjXawyrgBIyynRYn1Y7AsR'
    b'0EExKQhopS19tlnWFAQAKgTDFp/aBBGqF3zRgqlaPSNmLPBK4xgdtJFQT6Anw/mY3hgZNz+t6hfDa1iI7DgN3buuUMdJCzJMubfn'
    b'cpN25guQLzzTdJo5eUgJr9c23sMl76/0+7AoxPlSHBGvlDssT0dJ8ihz4R3CXnMg3MV7w4pbUvIOgMnLhBAWH3Gb4JkWP5ep50fC'
    b'WbZCezV3YqIYW+LBRENA58V3ZXL4APv7S5oNP6lsW6bE52hICsh8i7jrZ6n0FkQ4Wk9YPnCp1bvyNhpAbaztDqQc1fVJujKcdzNG'
    b'kTD1lUgwzIsgqIqzjg2jUt2qWRUqHCU4nScbso5Ib7SaR+/xGKrfS1U51zJE8lpoLmpb2hdFN9jHiO4r+a2epGMhMcfMVGzD5PJg'
    b'3upG6Qo8Eis85oiT3X2UaypNXtREFCruYIAZ87okxaUxI0H+GnIfAnXx/JsNknSWDsUPQdrrxIrX9OgN2wNVHiEdbRO/YaAdEy82'
    b'NoVdDbL3WduJLmenxcqtMhAP/u7qOsqPjbiY5fC0sWOwnrBLQDIjQg5g71qOObSm/6f5ND3sxW1D/LP0n5dgugc4vWhQ+DB4mbSV'
    b'/jV+o+OLbDcDO+10zBHxFlGK2QFBO30JE5FOXmI9yhUOnDTn76dXymVCA7OeXtNQFUq4qMpDpD3rEsrA8H4VZ9S9UHv9dZkgOJhV'
    b'+kkXc/+Cz4Hd3tmBZmUqWcdxrVzMQG6/7pwSTS4BSuSomx8blCqzUNnWZdPNxOD4gmk9j4EFgbDqI0J8FyysMvVsVD4LssMVZv1+'
    b'erwgtmXtiwcrPSyl779Cfl8IKgFXJp5M/0xXddZqLp6nb/oqXn37CoySt3czsENNcl8pEqYcccj2VAtswjH6N7bUlhIphW5HQ8qu'
    b'NmmQBeVnZ8pFRBFf/Epyk5i7IMxZO8VNEPRkv57OANYa5eOmL3EL39zPtlCwkNxeH2piRRhVnWFix77uqeAt6uwNKABwBt0TwqWm'
    b'fpURO7Tut0fCmVlpCNnOyepibQ3eGzzT/HKUdoYKy4vhMdgsNf7XqnYsaEaGnzQHVduAApvgw8ij+/pOnwfKPFHNt5+L6IsgJSsY'
    b'86PdZC2fiAJUu3JLb8j1S0Pd9cbo9k/zXlo9uJKQ42W6Q7ce1btjryl/q86lrOf02RTthmqsJtI+rIn7pv1TUXGLQKqqGmxnmfRO'
    b'Yo2Qyj57uEZ4quOH4UGNonGnIkX7N3H/EEQ5VKXk3UBmCscf+lAtg4OaN5oRdd6zn133j+Qmzqygu8Cyt4qpQxJXhOCN3CeLs2rF'
    b'Ih/a/EAF+Odv6Jj38VFLQcA6xaSqes8oruKlp9Hq6XN7QGOCWWsiT3QFAAcbTBd7+tN1u3D88JuBMQWJJAvNv24pCGAXCKJ47523'
    b'pDsQdb+RXld8Pa/os0FD6LK0kbZ4Ba+pBFDgbG3jYeKg9BfFJe/4MVGgTbIgbYm0rXN1DApgotUYtk9cuH5txut0mgt0sxrRXHNa'
    b'H5BgYwxLTYkML/aQ7cfaVd6zbMcMp9axF9FTdZ40hjAqLZDcLxYpszhW5wR5509G0uBYOu1PuMEC0Zr4AiuRvtOgQLbP8ch/CtzL'
    b'HD5roxAxhIZjYiDoCERJ/SlJJOyarUpuHgt03j/c1FvWtb+zMZFgQ5WcnGlwnU6ElyND/zEqOTXpI3pnUiTrrV90RWxN5FOjT4EB'
    b'CW9UrVr1eOW/rovLo+mvHP5urzoD/0o+emZEVJ3vbWwiiPOx46zJA3liTVONQbaw0ZTeSBS7a/YhoYTcwIk2XbzJnuXtoXhL8TyE'
    b'surfLVhXcRmZXn7+piHt21EZPIMpmqyC5WSeRqEdO0NKvmP9ekvhRX0R21Bzt+i84lBismjRFeewKPNcA9HctKAtkGbH76mDrt/K'
    b'R6m9y4NHCWbPcJ83GiDmnidpsehQXQYyKd4yFv4ypmbyQhv3+IYS27ahddoZaTJZMou47SP/o6uQL/NKSgxb0VOEOMeHhWOTVmGS'
    b'XU1Syi6Pe+jHeDTXxAIvdZP2Ak4xD6zsjeiUDBj6pprapixObYU9fZWwI8pzy8TFD0vngaMVvcz9YQK3ouYymIl1ELYtslD7GteR'
    b'vmzT9ZINFZkMS0x/Ds4PaxlVQvpa8V+/562+brce916Omepj4YEoM5ymno/WWAGVHvNyf1Sd9998FQqtfRrqxCO9mgbYwcbxNLID'
    b'Q46qfjtCpepzWTsxgUgRtJ8Qs0E0Yms7TXSD6jeC2+8F6PdMtGUfkgnDaj9tjJ6DgwkXaiLltOkAcdW0T2Z5HSURhqNQQTcb4k6c'
    b'pLiSHUQXCLi5zYwnwmB2prVnlTUUjCQZESOZsxonFzISBtscuhgRfnqlENiKIa5t6Kgqb6B3CB/6E1xMcLYmIkHid6iWlIvB1nZQ'
    b'6qfzfPMSbsqCNhpjBvrt1qXqHXl1th1uiGQGdgqZ1XOe+MI73jYFJs+QxMZQOPedywLPALt94bA5w2dIGoflzNNwm9dJy3C0thTn'
    b'93Oym+nM0xYTkbRksTVjXCvjF8oFzuQMIoJ2B1c8iTV96xxxMXyfjO2hVwfEMeOgGQc95JgWzkxIo5N6OpnOO02sIAcF7/WftiiO'
    b'Emr60ZAzrz6F9oHDvgs9WJW+UnIO4QSons9GKjM5aQf4tzQqKLZhcb+le1GiVkt5zqTXG5Fm6n4fzz4hHrgy4w8n8TaSfE93pjNB'
    b'7iusTFDrCBjzLFH5Sfdy7WADWzuwHJCSGpIwrTiwlE//DtUlR2rRx/+XYHRUCIiptprFpzN52Jp9TDfR2xeaHK7LKrXcdvTrMIPr'
    b'E/LTL8i2jb9mcfG6A4mSIxesBsuEzlpvmk/W3Y+RU8bHVtKFeiqpnFm9IXLw5K39/oRvRv41v1tkSeWusrcd11GO3gEs1s+EKBUN'
    b'AuSVRs2fUWiZrHZhPukJooQIdKSlFpYGplwlKhtQ1H3f5H875dzL5P8ZgAm0Lem/P+xw8TAwZKDQjN9nVSMOwzgWzWCrWWuiCSBP'
    b'uxrqta9cNe5XSp9FQgT0w7fMXHs4uHQ/2izFgdqT3ovG6ETKrbTIHA+KZxyjxIeVVjifXLWXKQfVYEvpaHnYfsYPXTnuoAzocRsr'
    b'vpteCRvJSAh2Cf1b07I2EbJkqc8bBeh8hZLk7Waz5x9N8u/3KJvV61axqhqeYckyEnu0TNvmhQ+UC8qtgVsI1STo/6E1VR1tslyM'
    b'KPW0Q/SnH7g6GHNzGJrX/mAWwWXJ79ZTEzpBBeQIajPClPgKBi0INIghMgb/EOpmAzI2D8GOEIq27kbf7Xqp/8k7hYizoCkWvTv1'
    b'Tp9vMhCyjnHREN4eG0uwU/8+ExuwJ+f8Ek5KvNiq4JkahSfPH1Gy7YhD/YaHpdg8h9BjR07Id5mvtxXTy215lccb8gnrdIRstE1F'
    b'oq8vdKFLOj4XLqLMhaZw1OKiKGeAL4q+5utqAdrPkkvcH3VeYywwsrcppZxkQn/zuQJYgtmBxGzX9bfPP8KLLcYDTHw5Akw8Dby0'
    b'0vfVSMTkSMXE9OQA+5YyDAEtHWl0zM2N36amVI4Clcs7zv4xnBnTeMej37BXfUTe9BJQH/72XHMv2zc2ij9sXOBcm6e6LwcjHji/'
    b'kMFJBNrAJgAGtUSBcT7VQ//Oz0Rb3n9f5jFcZ+KktZ0l0TRjJmOvCwLl+Q/4PMSs0846tycRwm22xtq0dRtP4wixhc87OH9M9xcB'
    b'LuWlVyGazeKewCjaW8PZYa0SJElV9q44H3vOKpAZt/2qIpuAPUZqZoSkjIzYKdWLlx2FB5MDlxO11LoScDLfnIH1NLS3PRZUXu4V'
    b'WcouCQ5tsVYjq+fUHgYZldAoTg37dyGg/YFN9ynT9Gs1KJQoVxHZDKJtNTXSd289apomTQJOQDQEJ8RlYXrqckSjaKbsQlYRMlyr'
    b'OouqD+9nmmawwMeT8Xh/0KG9k3UUXzBVj0u3W+x2moke9+GCfAm9NGrHk2xO1d21bPn7fJZsuKOGx29SWZH6KMu555ti/vyjtPAu'
    b'BppHRkoOsUAap4YUAZXVUmI0q98Fk/Q8kQsrTgF0DmXC7Ue26rpO9nY5Fp+chcLHD/79bPlLT1p82XOq2dwPDhLqYgkSlOCUYLzT'
    b'n74s5Caff0eYEO/Rn+b50Qd5hfeu8Q3uJXveMq1znaKdQdRsCZ6K59dRE+z1FGiy8BYbNGFshK5xgahtUvp0AonbzXVKBmvm8LEf'
    b'apa66YyInvQGk8pNqGFCu7h0vvdR2kdTrN0wVi/UWfy9SAcKnKuyvkyJZmY8BczKSbD96iShb91ghyXgwrWZzylwxUTB5MFIr51V'
    b'+sOUSx54YINcjCcofkyomSngZZRYEjWIlyLG1qwcWFHTJPyGp2iA5G0osRwlriHrF5bIIwcMaT2Nw4z7nh+nvMGBdfM2f5r7bjR1'
    b'fQ3vDV540D8tWk7iQ46qg0YTwesWO/3pSf6gNq6XvI7S/vny86h44mf1KNV4Xo9G86YZDvhdKXhHwUWtqfjwP86V73K2i6rzFssz'
    b'gXVFnaAEVovAIZ6zGP+kOkL7zH5aVNA9wboI+R05MlQzTglLeoWSAazkkqeAYB06/ISuJ9l1lUHEp4vyOLXNZW2lYW7BVve/r14s'
    b'yGMyuItyHvMotOjp+qCQRoESKmT3ibEjPeAGLa0FrzVpBOwIjMUZhDcQOXbuawavVnlpLQjejrpJ0bHZXz5TZIG8nS0FR2pceYug'
    b'8VshGYY6X9sGOM1CyCMw0Y+xysiQGSXVVpRlIIrfaFiSJll7Sd+RkcYxwUkGH+COKcDYnGpFOJBq06a6gNCEZLwbAS9lLSuxp5j5'
    b'Tvs10IPPtuGTmNxnZ1yL4BiFzDoYYRZBmkEVbXkNw+W81Vtc6XY8Bhd5482gwKJE+IEDsVObW/YIybAjW3S17+9igDWmzvBCHanD'
    b'RQ4bHamxAOciALl1MUlx6pmjIEeyJULY3uq8tomZp/y+XqB+TKAFaQL8QCeM0A35V7KvIZPjh2T5nVWMTCQs6RykrOQz/dsaxBVx'
    b'6Y/TlAg4yfE8ePO6fhdSpZ5dyyITK/T4+mJgzBPCZR6tkAfYTATJIyLfZOCcaYZ5R4HXW56qJ5yITLSpFKks/XL10iQFBGFifOGO'
    b'xC6cu+YKlgYdGemaKoweGZWCPij+OwvlEMzNy8BXM12WHZ1fJ6111iA2Pf2X/KvpIMOnUAYySGJBAVnZ7AwTBXmOEhJcMAjkw6PV'
    b'Uzg6HSulhsrhmOF8yF+9gsxk+KBGCTeNKyd7RE3n2Y2Es+8I4XzNsaMOt7OC5ngSoyx7HeQuXjtBE4xc5e634X2MJd8khtE84zpx'
    b'UOhQxEXt97AqM1kwewQKThZJj3cFxzuHaSfV62zw8VlaJtrk8SKznuIwdcQRWP4TXSR9U+4LvcSfibBMKaJlQEIFQn8rOMH5AARx'
    b'/o7QYvgOLFAgL3Ve/T4+DYEiFE9SPMULzuU5bY69kFIh+8zB0P7LcY8q5VMGrHUeqnt3JAW4hgTZRV50XCXXATlbNg/gldX5fGNB'
    b'cVseMqsTk9ZsVrFvT88nwZQqOuKGWkyJKT95tI5CNuxPVPXRAQ9iXz/f2eezVmAG6J4S7Fc0Oqdax6b6pJoHTyemNyOQy023ZSfV'
    b'T5f/nawOcAzsAnxuj2rzH9apHv0VVSODl226edPnaizdh6/up0UQp4yuyfMUfwm8MB10UDOmwOS+ExazkM2uIcGLiTS0pFCjQQVd'
    b'hq6SZh7kEU0jILMBFBuoHiRPE6vJvt+hsh2IesFyRxDdwRSrm367CG8xQPnBWVWfxeyZxXqcg3cAzL2M1ZolD7liXxpTHlYMH5/v'
    b'1LM4zzdgBT7eSvRQ9ZnJP9F1FJw53tXQ9oDU/g5moCbv89+tpVhDc5ioZTKHtYu9Ka+ZZINjd0heIi34Pq92Z98jFXD3O5fefHsY'
    b'UKhnSK7VO9q2zDbJXdjGs7buQeSlPWSChFxh96EGI+Cn4YZJvFNpsZswSMAdEjcS/eWaa9kwMT6sSrady5qm1Cpp+LlYRv1xvL77'
    b'7vsutopTMh5TMalAhX5kAU6Bjj7yRAHZy8nvV0FECsOLMlXIwLXeg6R8Ta+UXxcex48ar9rZNUewR4J8pu3IL8P+YaMs2sJwK7+D'
    b'wwT64qm70IZMEkx5wyxzJ5s3KkShq2EZT3ssYz+6HtPBv4qyG+LlTwzUzrQSBFpUbO4TAk+m26hpu99KY30lSD7vRfKlVVc20YWf'
    b'QVhTUWUlyWyXOjQIlBDSp8mlwuH+DkynDzl3Ig05OxGGSd+lTbrgYiHZbCe77wI/lsdxqDVc8MIJnv6FhfCiusqZ02edo789cj5Q'
    b'y8LtEFdR2eulDj8aP/EZX1kj/uCg6isSXa9a1XJTAn9Y72zpc5gJDPGfvVlYKlaCqfsuxoYQQtWy051Wj5xfJ7yxedsjdb6xZWnW'
    b'c77gq2cp83mWSzzfJYt498WcvAbB6bPA1xXDw/IYrNr8l+nmMjaNmLqjT2PnUe4iUYIwH8IaQAUE4+XZqK3yZJtwGA6DYSWhi3kw'
    b'6c3+GRd0e+0qqPlmNVq4Oy4956iiY7YDHKc5cL+JIyWX4e/TLvTzntI7zbUWpxKYJF0TfVCO7eBxIe5n74+7zr7S2boMazgqQuyZ'
    b'N+nq12C/CHpsDHpI4Rbamq3Tkyazx7WSIDX6zzu1SsHSI8N+2Mfixe7goVaqj6oDHyLz3Tn1clQN6oPOlWpWRLz1m3S0KsNzj5jv'
    b'7poS9I41+0M/A64buglVVJprQhOSrDUz40+FvQb+XP9HB0Xn41ry8DqUZUvpyfviht9YPZr4oRbxY5rRgBwVgmi567DE34Mwh8f0'
    b'knGm6dCiU/yeAyt4H4jtlyo1VXJaPgB5Me+JcMcHDIJzmy/zEdlmPXlLzDtAdGj9HDoVVwuLpK2ASj7HLVNNTAm7Vkd+6fK38P/3'
    b'e5wh0OSb9Qn8m+fjUqIAVYgHnoji2XLLs1agHAeFQn9MYxmbiDFJmWaYefF+RFSBVyxOQ0gaGu2buFgrHz313cl2JIHz0m3cU3s/'
    b'xFhebOciVZi+5UFrCPAhLH/FyEyVBEt4pMOfMG5hjGs7ZYq+gaNH1SJd9NgH+GXmW/atZDw/lFU/JH5+ZdJvHfvys+S9YrG5TKAI'
    b'lk58XKo27ozUgCHhx0cS1QkGGrFeVzPgzrZuWWBTzX6PuPGgsyG9/tMkkvywRCJPKiIFnOjS43RxdemHuFIFRIO05BmShpCRMtRZ'
    b'8osuhg5Gj9gtDfiW8oL+YsigvbbInRv+ELy+mNV8JG4/vImXbbDN9gqatsRypV6bPZX6O6mDjOF/tqUf6IGMaa3Zie2m6GohJxdf'
    b'aE89ak2JXafdMZEESG4+hrFQco4ibRKZSVak3w04dHg3RzLFjLTjYxA864dVf/P2dYhacIRLE654N5a0tR7PCQmxzyzX7hYAtTeG'
    b'HKDvEO0oAuy/A7zgrM4cURXChspYjjl+kO3obZHxCnczgejKa6pmP4tau0oytQj6JlDZPVRzU5/cVMeOE4z/CtkW6MfFUMMHdPU6'
    b'flFpeIEiD/t4+1f8gb5c2fg/jdKpsLE3oRQ6+4uX7xvtxvpTitLaw3NMqTs7EDM8qr1WccWGE9UZ6EZWShG9ugsD9nNApNTHWtCn'
    b'a2Tc5vhhA4L1bklB9+M/ma6zHjnS0Z9QH4rCIDmHCk+rLpp7iynkNQBAzU+eC5w2axNjwl8hcmGhT6Jp7bvbH2HzneKcrXW35xNV'
    b'Ypn2SlD0U0NIGYIgIzleLxv8uyu3aX1Be6leNfbnegsDKd+yHmscJr24VzGolaD5dG0yuAFp50V9LgOzNBhqjmA0ZlrcOKWNx2cj'
    b'zSVDHfb66yamLTY8T1voGbyqJUDuwD+tC+XoHyHLpU7CyKAmV6WP9e4XinHVehte82uXMbHh4P6C0b09WeAihtX8r8EytuPAkIfH'
    b'PkHR9+1fgij+07aauazTarvvOYtMzmMwFnH5Kjfo12YsTZyXmU3ak4s4WhjhtkcvyNJLmWQS8MsRn3hP69Trzzd8ubnNK26Ibx/E'
    b'qarq+2Pj+aAJS0JCHsvv91HxJ5FO79/m588D2Jsvel7QZCZhLFSoRMxrwXpMGO+0GsTMEs+xPhMY3vI/ZbdveM3zYKRZBMkObxG/'
    b'lSUg9L4c+81gIIP3/H6fxOpDe6IgETYqzY33XIjSoAW0IQSwez7fb5rWXcj4lkE3V3QQFMSxUPrBvlBv6rN+3cmLQ/QwWql1hfol'
    b'aRTaUw11g2+oA88bw4BkPI++uatJ1AgyR0Y6Cn/kUHjSYIXGkd3U0C/TftWOvtIXG2c9CXJFeZMhEb9gaMtglfxxqKJY8ddE2L/j'
    b'yorbjBCGGp1109TVlsNp4Gw7F12te8sv+CjuPQlIHG2wYJrMkAsvNVUWqPvl8lalCTEee1m6M0OndtyJk1jQNfPqKeaLxAYMDASq'
    b'kau4vD1mwkIwdAXd5stohlTlU6UGPqAQ+tLTN/lOexxKZIEIUzUqBzP4K8HZmEYGB/8RPmAuo58smBXh1H5khGV4ysWQELxRcWbC'
    b'gAqaCXl4YpwZ/nd5ZH4wooeNAUvCwPUkmw1jkcFIsMmkan8HYyP4A3+m4q0iCX7ATixgAqHn5B051zKq7E44yTebNXO82US992Sc'
    b'W7ZMUSypKWqipt2Wfa23Spbs/gf8wDpsZriPIL7zymLrWqmAJNFWf4O8ONakhvej1hCLpRo0NBd+n/gtaU7G01fdDYIS43qSUhFD'
    b'4xacj6TBqUe5uRnvyt5DMTw2u78aJsHPUfw4A6sylQY7T0XJMEZdhVmCLyJkbH9MFKPCMPWN/Rk6nJ5q5qg9+z+nCn3wx+l0Flji'
    b'yQrnhDRLjwNpKa/eCNxB4vBS7JxDg2tBlcv6T41TfrmchUpM9+8qyqzzatbvN04jX1lr16I/HJbMDlSPbdLSlQifjvmk5ciA83kR'
    b'a3k2UudZa4g0jwIaGvYTynskPOp9a/sqJUJP1EoCYfuDQfVZMV4i339AhRuYu2iLg3hVW+4HCtIB0p5azSHTHfFeMtVizaofjLTA'
    b'e4rlmicLfn2b1zoJno7/N408DmRnhml079K5n4krOWdFBbUhEIf7CHmNzyUCPMYCK3iSyjsRdoEoQv80aWLaSd7KoKFDP0Fpaher'
    b'vROsv91Xlbry3HaVagiPf29qD+LbeQvq3o7r3aGapECrDowZRrb2Fk+Ck9p3KVByBGDgA+CSD9rRtBz+XI8OH9W1ZZ4+vOoGP8e8'
    b'r11pm76sXvERBJ4uiObi7vi+fdtz5FA6iD1bFi3byMfRCBz/TknbanL8fCDlXbPS+UovGnC/4b2VRvk08+vrmkNsy6hHkY9jNl9T'
    b'jS0fi+QtK3Z9sjQS0uXV51wHdGsmQ54pr0YHJsxJfClg+8qk9k8P4wdruOigrf2/BpdbQa9bogRcr6fzom9LuVtvU2+nUtPzoq98'
    b'4qZ6Vw69Bz8jKFzW7lLf395Xbx4Fz504urjumuznSqboaCsecbQifI4/z0S6BF1nls9tTqmJDReHS7WqqAnLYgHuIvn//l1UA27Q'
    b'UYBqEm08Cmv5H8bkZ8APP8pYFHrEyae+G9FVjwY4sjHADXBLKsNtXHYEYzcdOAY/0QeNR8OAbwiCLwnY5wcSckvd2dYRB/jQXpGF'
    b'vXfXtt68UAz8tT30BjK+P0MYL5d1DyIWiESdYwuPkcR87/T44aa8DdLaxPAoWORx7BOytTX39KfQj/ktBXCrQ/O/w2MoKvr+Vn2o'
    b'dWfOrsanhRaf6jhwHKMPCzq+f+O2+6DPmkuPcPifofQXoWZUEBy3H7fb5YwX2WWYEsKQI/V6yZehp++1wa/HyXddam+s1Echq+e/'
    b'in+CZS0IXFBBNRU/rpweFlu6B4Hd5wKMv6U9zrIih6FnNlholjja3BSvFgicP3/krXBCRlQQNCU5HdIch4DRNa6gNRUtiCIG8YZD'
    b'fUlfDpn4blnOa/i6YDFx0wOGvhwkaX90RDsI6Cfug3dO4361GW/C6c23lOwU3LM1iEy2bAZ2Tn1kKEqZUZgCTJAL0vBF+0GBoBmQ'
    b'eI2VnX8JxzR/goaUhfJzZc6il4TLNJZJkhre7UBGHxEqLDgZHK3ixqHYDNRLeZpyQjyMakCYSf9goihxSQh7cA1OoF3vb4Xjrp05'
    b'2exitrI4azpoN1bPGy5KeYmsdsVJ/vC2NfG97nCZvO+iw7MOjswqOsRr3CjQxafWTkUvzQJ/PvJREIDGGloda0e+oD833LuqngIb'
    b'0/POrwpp4Tbr6Mn/+jX21+0RrWYK1ojGcA5a9LhXGZpJWq0403OranKvBDs3KPvrQprIfwY9cXASvJQ0KHc5H6MbrUMie7WFO8FW'
    b'y/YqR0ZM6FQzti5JgUjUNmOgVIb8I5FSDMjpi2lFPGDFD0+GQT5S3n5AekAJDS0lueYGlriKLJCV7UmLhnBMzi+Jb88u+5JPL+RT'
    b'yC9Ki7SZxFasIT6NxDP1jeazP+n/2xezDt0CuTFUBYUBvZp0jcKc+EJWgDHIEjsEOUp5dJbjzu5nyIPWu+lluQwlZRLkZ5E4SAAF'
    b'ZM+Ip5l2Mj+BizpLj/VeX9PwqPIl29egs9cB3TL1/zuRaZq5FFSW7Jz3NzH7cTs49xjs3OKN47S7k1ZxvOyWq7oxvkcXbTyA3I84'
    b'kT18wLCQYe868y4NeRjNXE6Ru/lsnGFFMZVSdaVU40fZQIkfeQWJ2+USDWZb4voKsZgVv1YEQV/TljZkIkxaj++2I1m4LuTKzF8p'
    b'81FnkVJk8T2uw5ce2ly8Dvw+R/JN6slhyuYke5OFezYhjL7clO+1qrIc/v/whOu0w/yLo4TE30Yz4Ai5KWswFnh6gxuYYIKR8H2j'
    b'QAUhxIodMqf9UPdbIbnmJWdHBTl8+NfDDAAernNFI9wOfq/fHKUkCtJx4eYCQ/31QF8/vM7Kf/MPdHHt05Fuj4KwfzbuWhwNZVIK'
    b'vBT86EdH2+nFNA9YsjyKWHf0ob0XIAw4DUlmZt2zTIJF5rBHuYSgofvXKivFw9UEgJi8RKxwwzdqu/lz6z74gI0Pfl0WfmQGypzo'
    b'V4cTBrzO4l2NCMR+jNduXaEY1f43je6aTBP1qLIWKoT55OhSugWHGZW96gZvhDgNFuUNKoOdJoOE/5aIWwMmzAeD/YGyyW13aCra'
    b'HSJbRbbDFTZuwuqrxckM4vghrTNOPMSkQuYidDMCG1xDbQwLz8jmZqfPtWAsdoCAIor0WvMLTxe1TIhZkkMh4+j6xSHyP7Ovxaj6'
    b'HGUQ3ar16gbiKdarx9qvr2MvIMnQB2TgJuWbVSuGJQ0hALcqUqDwpnpnbzSf+o8iGfmXJgJAjgLjC6VHPkKHBF/ZuEbyIxfZ/dO/'
    b'Fai0Q9U4WQ/zsGEPdLMZzP9Q+LdWITVlAIXoZXUs+oCqt+LP35euyL+AfFsBjbPAcesbasozZmspsc4TTTLI5RTCqIXpxagKki3j'
    b'wa7GU/IvPnao/ywCovrI+rA7VAI7qZ4D4t8Xsh1vg4sP7NWn1qwqxncrYNHh3gYO65vjf6iYVTHgO0YzEfJbfLIsRU8GqGis37jL'
    b'fZopFMGWPEcKk5DlPSjjMfDCB+wicljhA4RD4h4gURQBhi/u8EH9UyAVgp2Wr9j8nyx+V3XOanbqfa1P0U6OoYOunyxdlfDNUcSL'
    b'IfRv1nYTiqmfyhhQoV8K+y+IIyyUTBIvYcoutYIWThERLuvUNp+I5z+ReUf3abbhOkM8Cc6R9ixZh5WvLz0X5lavZ2PE64gSsFa3'
    b'Nb/mC2W22mu3L8iT5QdMtZ9ZZodZ3n3//y0Kg9PPhwbf57hSisIQiEXcEXfeewJYDVVtibzq/HGl2fPWshmkSp/uxh9rW9RF8zFz'
    b'GlISEvIe6DF6wSmOVKOQSRa6Xv3+z2xLCRyHKaDe5nJESL4bpTM1ONou+qVGboT3I8TMTfc4OuLQE3cuJxEfoM1kaou+Y8YH3O8r'
    b'0NT5qQc0IPlfBcqQLsecuV4M6D0jmkL0OqB7PHcV96y9EjsBNKA7EQUB3zxayjiPtTRYT6nHGj9p+svLnGk3DgQ8svOUbUowWWJJ'
    b'2p5cZnAW/Yb2/P8ftyvgV2/j+wpou6MzUMdV3dV2q5wJiBDb+3le6YAWsi0hdlCiIqcXsPJRAQnzyNFINylr9ri8EsALPmZtGh4E'
    b'Mjst8YiI0rCC8l+FSPiv4n5azxdGHVGCaLL6avaJCY1wRuHKtY9K9b/90HBVWrJDkpuDss4rpaeJCNekS7XjEJ7E95d68OAqDM2T'
    b'g7YA4GdZeucZ0MjT/dc5JG2gZ2AHBAmZapMELPz87U85bttMmvSloEod8TFsmWpehOJCXBGDfv+pzkerVMBXNuI7vy9XUHuTbn90'
    b'yaMrw7Aw+uy8t1HsgVbgawrG+NCikxl+JKQ8E3JbGSBcfet3c7iIaTEGvf688E1mYM/w4CoMq5TvlFqqLHq2LU3ypbS6wUz0nNSw'
    b'Hbf2b2U5s7IKxNylS1YyzIqza0+EwYn/lVb198sOTYEMB2wvcI0lbZ3BgFEmuGiXPR8uuUM3Qp4SnUPgWeUAptW45PXNdeTAFxI9'
    b'us4mHrJP6/9GhlU/e4KvEZdsIydUyZXM0qD9X81B+7AdAGV3X7lD6dNfb08nF1fc6Ztk+rureayj8fPREI6/fJn7SmxE1XDGaIJS'
    b'4FA1T0pFOpilHEl3sfDpc+t1wozIGAzw/+oMhOJGuiTkRdHx/ez1TfEgwEcihu9PMCp8b6mBZPqy7jVppJCn/h86g8e00U6dKunc'
    b'zcd99Jnrddfsvjy8/+s/qEuAZHTzRVpQcKHhAdye7x+y63pn3+TSE1pP6b12F7ti8INvqflvCMp1GVLyLhqZhztiYGJNKNOR1P/4'
    b'vsFOlnTIDiGZuLGDJ8S7j1nSi+otkAtIPFMJqNiqXUMsqKTn9i1b8tR0GaaSF0v3oiRl0U47OtGT2ydKYQeH+GXclqEigaRN/W/f'
    b'M59mY3JVX+eCuQCvhbXdq7/L3KU/5kDyR5HND63DxpcD1AVFp6O+UHw+fi+1u6czJCf2R4NIk9w+N80J1gzdKTjxrsvD7IzMz3sT'
    b'PHn4M+wSm0LR0HW8emkJemj6KJaU8W7A9AG8nOtHAT3BkXGwUz9COs6ffwbfRdaybj0O+pu8qoZjhyEMvfT9WAQLGv6nr7Ag/zxe'
    b'mGdQ5nqOf745fWh58N8Pn7hX9mfAUUcRJL/rfKX2e7uwkbHT8w/xFnRWKb6W6o5jVJnDyD1Csx6g2k3hQcrKFnD+RmOuEdfakf6u'
    b'YLLdTKbIgjZbhaABGC7P9OrYFDUeM3twOmqE19wKdDcHt3mcxJSUOD9vPKe8Txb4p7wTcEezsaQbKv/nX9xC5UxeN1KF6VW7NVbg'
    b'805+x8HAoOWA52+delUhb7WA5RlMiZfY3Fnrh/VOk6866kSJanu/ObTXeUwlw/SvxZg4unwVcLmo7b/PAVULFilpMWj4jQbltpnv'
    b'e14GWShtEC2KonEAcDUL9Z0E478BuezQdYZwotn41zj3EGHuCwwJKBIzWcG8I4bhUDPEGofEf8lEbMMNR72w3p2EcUQ6vhKUDwVl'
    b'X6Ra82u6qNfF3QYkoMyXyhYSHldseebvn2vfvLABMR+dx2RWhIwHaLYH7OAU/A7+nmplYaWORrO+0mfaMTNrXMTpav77btvvMqOG'
    b'lO2O13rTth+eCye55VljU6/L3nOfUYsC84uBhO/yYgBDqNOzhL5Yk9nqStEHK+I/kv3HdAQIkuYbjxKE0MNBC3cFza007J+yduCz'
    b'i+dBpPftJziTgmsj0Qba444UKarQb+iMBcRv14vbLzcN6PrKUXZt9ulKGqM/sEC3+FhSQEyofjCm5u5LOTQSLCoWWjJHZ+qFT3+p'
    b'YN/QZONFS+QAeW4FAp5ZALYjJwvt01qsvx85AWtoPryMQoS4VNvnFRqMA+/h014b9I8uJv5P0vIISXullERGDo3zEgDe71DBSPer'
    b'svz0+V26GiY06o+++WujrsUak5xpumMrLHGGIaCCmVBDr8Fc3TrnltjTrKyp7kvlkzfjFLNRFKLHTJssPqARgUMDH0BGKbLiiF7g'
    b'6KQHVev7vZG5sd9/NNWG6bBIUCV6MgSlzulZqkESFPekhRjgnT+6vRHpvoDuvLhHVEA6yGDRy0HcH63zYWiL/x00YAfoB1RDg2ui'
    b'a9sn2RlM4RIW6xXq7Jse581zz9lJZsmZWslu+5MBZBWGF4RZeXerPdD5Ynpn+zPYAUE3H3G+6r/hF9EnEzSgenPF7qlomDer3+uL'
    b'omz8sujWz7wvrLJ/ivHiamrQiULdO+ogpysIVxFTvOxGH0vQEJLG85+cewBzifUZcdxs/co13FyUZLfu5+LPHb67OWuOJegTP4Ed'
    b'03k3+NIIGHHb0SCVZCA7V17YA3NEKR7eoU37KpWadhLBliu5lUcJW+UHY/T/O5HhA7a2A1+qCLtdWaeDfz0Noz7iwMFn183qFSgP'
    b'k90Jk0HaarJbr4ryUYMUTgZXPM/BKWqQOkm1dO3Ewg3JtWEYAIzpFdSHyRMyftiX438GnxmYgTTufq7dqEItjiYCVawEfAqQpEh8'
    b'13nSrHe0LIXbrzi1t3shd2jjKuyWBtbWlR9kBT90QkrM92NzjFRYjf4thqT/DytUEKIrx29kpsE0Wtr1FBvovKYON0xAsE5cs4RJ'
    b'Miqb/YNB2F6e6i2idsgSfgXSvKcK/gXlaIx48ex89FV+udDYxBEfW8kuoUPZ/5UQfV2/ASHc7oJvHcJZ9JvxqK0b/D3M50T+iHmF'
    b'AgH1uQxFD9svFEV4/KB9TUdbLsy8lrJgQn5GmYTPRQ6peZPElTfhf78NHkQPaumr2zGSz4yy3c5WWNOgbc3RQpwrFa6FpEFr4x5z'
    b'Gh22hQ6xwPDthWSkpqXI8508LXnFmPFo/R9QsJ1td44FuACEvlczxWSVhbmS4fUZrs6yzqEKGo9LPBsTIBELauBmKZPk3tmn8a44'
    b'Ftge66+hy296Nv3YzBWePZPdISEPq5XBxrJWFaGHFO/HeWwsvp6R584FlDJPh0OxJOHlnyJ9yIV1XY6J0ZrfCQYN+Ylnx7ik6L/j'
    b'SqIsspBF5Xta/bnngYODo8CKU7E3ro0GqHeD9FygNTF7yguoZ5uZa3BHFo/ZU3bEy3f1m+Ad0ZwA7RjKEh7T9v7++tG8LIC//xRN'
    b'Dbs9Z37oxrd85+Whv7nFU326+4RiUSSK8ypx04hMnbM/9QJKzr+LV+ydwOWCF3EvBY9BMfNELw7NOgtoB5Cl9Zql9Wog2HC3rz4n'
    b'7d/OyoXEdZd48Uwc1JfXxgEclJdWEEiYa1d/9wnc9dthyVfPvGfnTIpXtjKjELXjLy7mO80tYTQP/BwZOYAlF8njMQqZWrc3wcM5'
    b'n8WypPv1uwMSEwSEn+hHnVkxABIgt88ka2UBiZ/ef6g2R1I8IWEy3v6rbwDmvbscIpTHMKZaLEpguuZeFdrkW8//qlfRtqJK5EhN'
    b'gPrt2qPjoREA8NcGTePLdSyt+AEfYgGouhM9ubvd25q3YnxjR5MXFU2f1O2zIkfPcuG1lhQURywSQUE0dFs4g5vE3UNVq7QAjMiQ'
    b'h5PGLwS4+noTmCDfXKxqBu88h2el18a46PL3b2pp2aPPEY3awNFkWzbCXze//BpJhNgMcyZaQdMXh6Nq6alaKRCEmDbXx4g4zVL0'
    b'VIporwM6oUWFVisrJWxCzrKu0uonjuVdptfMOPF+f7/gqadAK3LxSv5PJn76wzX9rlegaQkGVPMDJ8LZJRjtdiW+5HnyzzcZqtph'
    b'ozuf/AZXoT8X2BLaJAGJHZ+xBIiIdlEExJt9gef79cNt13RMt2jvcMWNM59DzScNCh/SqNr+MxTkZyNuZdwvPmt1TddtM1dkxfrM'
    b'AcSwa1fHw9FTKNqNOPvyOOsl1fr7ksDgR4TL3o0dWCeX1B/9eSDtLC7egjDdIm3AhfVXvLfCnB//VHHLa7BKnxAq4tJJWWFqhxV2'
    b'qfY2wuevlamteMudZPcxTCKuNlzeo3OEhjg5h7Ac9u2QI1pVJZ1LePlujrMYTAYPiHKm5xmpPOocSjcJPEKHPfMb2LyLN3y0MHiO'
    b'WiP6UMgMVRKZAjlgZGWN5JB/UiSWT/NqBS2pUbDQWErl8fYMZrPHNM0KoL1QFHHc/EpTf7R0N8Eie2LlxswlxvDAQiOvb6uNhOPb'
    b'9HySXv2dbV1Ic90gx7fBDrmsr9tB7UWV36UllXx4j/6KK3vFTmuJbRYuKoIpuHDJs7w+gKkky9n5oLWf4xUVgGTSKOOG8Okc3wua'
    b'ga3Tr4G78wHAFaqKidneu9dtZvGPR2QBPaLIcjEstb9iAuRg6Q/HRWKH1uEL3Un6GteKLdCwKUzCxvUJ5g6z3YngMP6CG59i8MfX'
    b'1y3b/d5vZf68F9aj1xHN0YraAop7tnReK/xfBJ1h2wHmda73fwsAMbLtNfKy4WqbP4OgkeCEOL8EUVvkgtMa6jlwY0MDZDOGTFf4'
    b'KC1P8lXY7xoZHBEKTqmbosYERPtFotQAczgONccGDI6Mz4qr/ck6nhjo7cuGRkYEcfWxdumqnhGj5pZ6Y6gNtIFTbAxhYwcQtxGB'
    b'r1R9ap+GjEilSVo/v3NxDuFsZW+a+RHbO75b2s1chPo/SYavrg3Qc2iJ86ep3k8eMdkbJ/1OpXCDDWIAwgoj1qt9wS83czG7RJoT'
    b'smUhvUtpxs7uj6LmvZqpN2GrA4P1Q1ZZeaHB51WTLODYZZz5bje//yenI1jcSs5MdLh0jn23c5XdYb6kLoYZs88zuujO0k2wPuNp'
    b'n+oJKrdR5aknOU3tnTHGml4wttnn8QTryZo7jti6deu3t23b9ozpj9588z90NUwlvLn1P3yZcu++++6PRD8x/UD0z52lb1BH6b4e'
    b'dnIl8Awq8y9Uxw9Fb/j4L3/84x//jrNMLKThv12aupzh30CbFhGD8qI9K+GrPeqMK8WaTFCZYnf+1HnPyQxgWY3xjRxGhfLpypCA'
    b'WFlShXbOEA6G8rBd2BVPe2508sThzTffvE1MAzP/3TvvvPP5O+9sIcbAR2KsSr4gMK7y/5Ky7Da9adOmIH5v2xaBTX5ata4yEDoq'
    b'u5k6qJv4B/r/C+7XWTpCef9AdFIU95KI/6Jfif6ls04cPLSG4btus8/Qm6E0bb1kr9tUVUNHEPUz/B8G2AWcoUAyhNzQw1deY45U'
    b'04vAI+w6dajs1nYvQXkI5BkqmGc96gmXNWIQ435TjHKgxICJiX5dhamldTyhvH9HmWnh8g5l/050E0EDISz0X4xdXSPRtR9WmZPc'
    b'k+tM91VJQCjfH7y7bevfcu3p+4g6/oF6+O+6+D+RQkLtdYuZ/T0ndYWH8TvMW/uraAHKh6NVxG5BSIhHCDJT/7qLqhCDY42NKDW+'
    b'ocpRclX2GcpZOGiYMfMFqG42/o2XZLWLsRk7AfGbxS0TM9SAOUR/k5gb5oEsKLpqEN/ftesO5fuFBUCidzxUgcH3JKEBUyr9T120'
    b'LVwngV2utbmvrgLCGtHBJBz0G0HA0OKfi/6d6Br1Wkj8Ck3FRScGaqf7aL90iE6qDPHG4+KRSlvj6TqbrM1jd6gUZHrYiO323Kuj'
    b'zlTeiEMChfUZOEPNXDwybXPAZ+KCJe915osZfug3QuOix3Nzpj7VCTHGD2ASmM6M9z9EN0WVBYSFQAxLzGx/VWZeDxHOUJ/P/6yT'
    b'FsE55dmV7sn3EdqIKP3vKiB0X9gc/gHh4DLv+FRA/39I+rTgeqeS4Bo3qJ3uph2LNyrNwik/9ohevSaxPcTEgY5QJfeDoQMJp5sp'
    b'T6kcruLpZSGgh2rUHJRGiDusvcloeVTXaBhOKA3hsUk0ERqEmATt4X+492c8vkJ0ssRUXQWE8vwrEXlTmc0+VUBpuxAOPdT5w9IQ'
    b'4K9Efyz6Vem+ugoI5fkR5WF+/f4HhkE+FUDDUboEW3Gdn/rUxEDtd6XbMr4/XfeWUZ4NonMq18OQvWHmArfqOdceEtAi9pRvTtRz'
    b'z479QeVwmLpsrYGYEa91iguh82gT7B3QdcuxUYcYA6FwUEz7Tf/3mL+akVLnlykfeRPz/nufKqC0EBCJWVWm6ywE9Yh2v7n9P/4v'
    b'kH7/TVUB4eHFz6avWTxHPF+CNZvTJQFxehKGGWJufBxYkbnEmu9JD5OZhWsrJJz3tDXkSu3a2nh5qI/tYVZDNnaEpBUzGiwlTVpE'
    b'T0EpXP4wQsbl94k6SlqGMspzDpdVvZDhrlKbJSRmE/N9UYzSk4BQnmYN4hc+FTBzn56uMwTE/2zuzVuhLABU5n8V9SAgYpjySxjf'
    b'+c/85Cc/+Sc+HXCeX5Se9W+6PeuoQ+0SY+F5u0bHUgS1UXx50hQmIRWlBbe0u611Z0uerptIUYfy7TXfRAfNCmifHh3oxgq/CI+D'
    b'VvtUV1DWvumoYGgfbV2qkbCM5biOX/ZhXW94a9znAGbmngREWVXXMdGPtm/f/nuQfm9O6UlAqM4/cvFKUJmeBAT+DcrzUUlAnPzh'
    b'5t2/7dMBC4ij088a9/VrnsWnxw7WAI5aC27YKc5CIkWQgojZupIOUoTBn6HFp7bprXKxjnBHyVToLQuJI5WG+LMN3Ri2g4sWDhAR'
    b'eitZX2Fw5d+kl9VxUZbyYIg5avWLl7J+EkPT9SMggPLtmp4tCEZL9BFEPSl9tgSEBdNH5E0Cgmfz6UArASH6A58eNzDc3uL2eUEM'
    b'OyPik5j/K2rnW3X+OoLCwoC9YT6lHJ2szu/qYcXmccqY7z5W2dHdJsF7YHCjn/pBt/rUwFCdGCaTfQL1q9l9FK1jIhZzDSAgYOCD'
    b'ohjPQwgMb+hyTXR02tEp6vy7XntqleltiDFtX/hV6Tlm2BcaBYTybNv6t3rWBjvFmADhsNqMepOe3ekBpf+LsuqP1qB8dIrYC4jF'
    b'is2Nlcsrq2oA5PX10orNvjbtmTXoJovdg33j1/Uieo7CWwYSV/Wwy1CSthglC2ahfv1nRoOYEhBqWt8hwkcB/QoIAMMqL96UDCl+'
    b'KmJDl/CH0PEHJeb+Za8uzirTjw3iNILKz/ErtAqfDqge7C1hgyCffvd8XyMCBMR7GmLQRvFDWJNsDGgS+h8OTM2CQ/nv9LDkLn47'
    b'uSskHFjYGBq7ee2jVhrLyEE3Sk8f69A9JjrW75hIL4Hdt054zEYMy9WpQfoFEZ7rJloFwoOPk4xA+hCPRSVjiEEERDPKDAwjJs3i'
    b'x9u2/aWTK0PlexIQQHkOlp7jWrPWUq7TAuIoDlo+PRaYDmUQxkJU/k0wrHt0OjaGxUeSTaLf8HFNQBglm9+n5rPhBKOtG35R+93b'
    b'h0eXqJLBJcESlXBZ1/1i2Uik8IXQbwLKXPQ51tCzp8YyCQWCzZxwOq7ZY+knUaeASFD5mAZ1fVDPlm6V6UdAvOG8uvZMRyhrO3HO'
    b'AuJHPjUWoNdXO2PWbT8aNGm0RdEV2yJi4ZSOZ+nUolAJSnte57r6RpSBFqIy2C1SJ3wmXXssoBcSC6tK6g+h6WasYGsH5SVUd5ry'
    b'3M4ww6fSy7/ul3+SIYZPBfSiCNR53mXH0tOyXwHhWYM/ppfmN+N9yinNLs1FL32Ga7hYZahcPwKCRVpxbZc5k57FRszQavycuGGP'
    b'jYESzVhtbIfbImELijZOh6b/p9Fq3dNv8akCSlsGf9CpVWVw8lGviHJ0wBjrx88PSDdPfAdeTBgsdTxQNWiF8uJqygY6DTtbq068'
    b'Nq95GIGW0jLGns5tR4tQ+bEMMNOvgFCePzKT4Q59RnRa9Gt6Z+qycMBBqpI7fDNUtmcBAZRvc5pd8fPgLYp95Jf8L2kPDW7YIw4C'
    b'vmy0psw+mjMiPSmdPTX3uf3T469Pw221TXbbTlrGlqr2B9q060vToZUXgI0UdON3iWIKRsfwjdBLXOnTPUN1IDROWTgcYBjiUzOg'
    b'6xz0i6/sizFKsID4JbMPdr++VlFALEtlmikYetvWv1Vd/8rZe4Z7/F9Tn2dGTlYRELo2hshdopb3ZqER3pouMvJIM3ZoCDrudfIM'
    b'xBBkOu+nzrsPrVfH4x4KE0Cmktej2vWTyhsekzpCF8VflVwJRhJ+oFinkYYaUv37srTqpb7iF0w8zLazFL4mqtcNXasIttGvoXQu'
    b'YOs/AVXoZaF3qlj2JSBYLs7sxVHRL01oEkx9/qCKkOkET1um2RHoBz5VCcrPWo6DFlTXfDyIXWKMDJMYCFeVmDQtUuyorapdYmu4'
    b'7I7rqjvOs1UZXPkYWpxKHS6kazZo2GMJPcgG2wPSUIPl2v2Ep9tr7WGdk2ZAH4GZjbOWzDudnHzVcf+eiNWfVYCQSeSkkQEaBcKG'
    b'o5PGBu79k5/PG3Rc+v+xO68dXdYOMaORNAfipzzuU11RCgSThhb7Wrlqjx30IHfpRWCE4aGSG3bPW/urzGFL35ZMjmaic2kIghEn'
    b'ekunn7Ff/P7InJHRJ9SGsCvsF213Emllw/luCYu2w1+dZ6jMrFvlmT1rH+FOLeIalVaFjg30gFh0YzGXBUTPDlSqY6slL0ze4DGp'
    b'ND7QRQuBDxEKTsf9+ywS19ftacPhjIyWiFAFM8IUMPN2lTaqtnqwnQG9V6hOFn4hEGi/o7sYa1DowZIb6idWlejlu65WS1AZhglX'
    b'RZTdg1SVkFnOx6BeS2+iTMVUk44sBT9VEg6XkuDIyBgG1BaZZUtBjo5Kax7IgKg6FtG+zS/JIaoYOk8U7EB1wEONT3zcU3XqE3i8'
    b'F/sVUh6hYK3hul7kRqUlRxXUwOMebqQFZIfLUl/5sVe8OE7Gy4zZBbYytZMn1e5wTKo006C8TF+mLfpPP/roo32vK9G13zCfJOFw'
    b'ui7NZCRhpjzrh+3LHqEPwLJYAnGwlFZM/9D6smbAC+RcGo6IdqJF6FhMeep3aBci0l90ckZGAbULOhnaV1phyaKqSs5+yreU/G6D'
    b'RIaqbIxMUDkCNZdnAK+p7T/q05MLS+Pyg98gzacrwz1/sy0CA9ABS++j3r2LYQdjtzDq6Hi3PthB58FPY3znkTOGBrWNLe7INot2'
    b'eJbiaJqB02/8fGDiloGRlE4ndCxpEp0Ml81Q/gidIKJs2B1EPS1XGGvoYdchHMSoaa0GL2Mgq6zK88EO80Es7REWSHKucbycx5Id'
    b'DaKyDSRj/kDtgkVX9PwnnEQa6y1oS8nG9bqoY6RqnacNEl91TY9exMnBME1pYneYiFAGlWB7RIqGnYyW7FHY1/gK6azyETlYxzP6'
    b'sLEoRr/XpeFFumbKI5ohkNAmJLgmKjpVRu+grbiTQa2PTW/1f6X+YwsI5zv9xyDJ1GNH7aBs9+oGt9Hd5ofka3GiX74Ya+gFMMZL'
    b'nmHJaMm2ez05UalM7HloVa4kHOJlY6dgShW7xQ4bLc+KZggH5cEBhkA0DHlGJiJwxtxAbWCFO5MP1aZe0pE4JMyiFSuE9Zsdr2bE'
    b'eOgXqodQilwzrdLsaZHjxIHe2i+Bl5E2592gU5XVKWsPh0QX9IKLLc71gnGQIoYEAgHBQ90XmjUEBJLS14lwzU5BaXb4dMaEQx3T'
    b'l9Ec/beA2gAdD/aH1C7RFvB+3KXjKrW1J/T7ZZ8rnKb6heoKDUWUjPdcq+M2ffMCehEN1lq/nJ4MMsrPuK1hfQYv3MweW/vpiABp'
    b'sAIrDUPSfvtQEPILgdKTC2zG+MKdCLu1tdQqAYJA55Kh+yptCk3U7ZT2AlOzAdR20Tq1nZ5jQuoaGO6pizqTgJg/RslusPSMF+OX'
    b'A5O+7NO9Y3pTngNoBBYOV5qFg+pn34ILHnZgSEoLcI40jxvpYdBU/Ddj3KH24TZ3yUNT2kdbz16dR5NgP1h8Ih4TrdBvAs8iXEhP'
    b'xnY6mZ5iM6gstgzKUR4hxHHGpkfzHnopG8yg6SVdRbL6dE9wz3DJGgQBQYsAt/qNdxqxKkIg6RqM+1An9zh/w1oP/cfVFaMmTl7j'
    b'E7UnoyXcNpiRSMPJw0rruMW+8uB38zFlnRRQGhoozH0Y4aH21JOBm/wqy9KAaPfuzOisRmfTm1GBjYpFnD0Rx8udJHs7qNxTFjZ4'
    b'WBYqn/4zv3zE18D2EdKeBqLfjDFnhO5S2m73MsyBZy1ijMG31Xc8ba0Rg+OqKrMMyveabVh7pqa+u9DJpL9OutpoP5vy4jRIe6Pe'
    b'tNIZ9+zcCbUDDKiXFEMDXpqPF/UBegpAqzJJSyi0Af3HEh07G7nnQD0MSa3jTtshGpaSuwzpV0Tz15o8xnDHc3/q/fV7vb8/cUUa'
    b'/GD0/+5W/grKj3fuWYSB2sRB/SZeatqan5m4nphaZeioTqd2jnBQvUyrDhSvY15ALwmDI5I0Xl6/QiLBH3eLiHog3Gcvu0cgTP6L'
    b'IgQAPUrxgXR9Ylt+6HxjGZlqvkNMR/CgAzqikZ6jA3IcySN0FErf5awYClnnw1Cypeu98sauWHQklOUIU4s6bvbUDLfH4xZSqX23'
    b'NZJmtIBdpAtvMr/EC3wkZ6kMBIvKElAUpxci8CzQMXwe/JE+9nV+M7U5beR8j3lwXZMeo/OYsKKXXMbsQd8NI+RNDyfoAPBjCI3B'
    b'Y/8IP6Dj2ocffvBdfltotN3sSXnvVttZLsJutUztpifNwe36qNtzsjlgg+hoA8loAffgyZGq0CT6ERKUaS6nujA+JnsEzlGFrUN5'
    b'09ACraLj0ML3idGL4UzX+IwZwwffWt/jBt9Wv/FbWNosxJW2RhSzZm5bTDOuFw1lqwTVG2szmtpzX51ehgHz6QWmaFTJcImQqMVP'
    b'QXWtsu3hiNTP8OA0w5+3dtF1LprexBsPH6pi8MqoHwwdygJA32KnvSD3tvsmHmocSBqG2tTQ9rRU/WFzSO3Yxxl+ORl9IAkJS9wk'
    b'eXFMad6bsyfQqKjXNoZpY6YamdJ2ecFX16GFzqOFpHgTM+8nDz2GDn2nl/XuCT4U799GyeN8V52bEYq+DLUlpjwZfjC1PiOUoc4/'
    b'IiYuvHP7geolDmUhHNx+z+vesuZQF5KQaDLstNyLoCoI22XhwPqLWLJLmn6T1rAJSjugPbgHOtDcU+neMJBhBB2/TU3GCISU9zT0'
    b'PiexX0UIfn2frn40yrvSzHtZv6cNjhLsKrtcaQw7Pux3uzzVx1DnfBIOPrLrd7Y51A2EhF5uYeARccTPoa+9NmyoYjflN/hvA1KK'
    b'/bcmMnWA8iQnmVuqo1E9VQNTesSl0LmNJNETKe3+KvtIZMyE3h1xPJ6mHTgpoHS+A9/t49Tb6/d+C+62EdATrHGkxX77VQe7buOs'
    b'lPa8ONSPgNC94qlLmEPqSJ0a2+9lzWFY0AtmCvSwJXHyWUdYrO9Hnac+1fVlj0eL5eKirp5sakhvpaFI87V17gnfG16cS1w/ajAC'
    b'JftT9AG9t+S/cErM1uzRuMnfLra303GVBQSrebt+S+WJAC3+ZlddFu1hrahr+Wbo+yftg3qS5sD3z1OZwwYMrRdN2PBicRckRt3F'
    b'OWfrCWp4zE0fSUMY1992cx7OifDERDg12B7cIx2gwSJESKPnE6VVgQ1DDv0niE3LqETzFXofTCeygGmnjrE5DO9Q/2/5G+EXUwwf'
    b'EBhKYxNnBPJitQO0TWwL5J1hW2gF1YcfRNIajup6Pff0/vbMhKRvnaYyccrLTlCzgFgGro/IEu0tSTjwIazCMeZvy9idgHCBoVX+'
    b'hnsj4gC83GojFPI5TzvbA0KGxhr3ouNuGrbvtaHB6j9+/qdVrieHm0mD3gHa4VP4JOh4lnfl2aHj1tBu4zff2UxHnI9iZyn93+MZ'
    b'qRge6rjFmgDbHrQMuEK62lLhPq+8O3T9t3XsWWug/egb7mrRJomLOpa7zI899OKZy2YNBR8iqXJ9BQlNoKwoBRy92azO2lZxiUag'
    b'fM1TY2zLFlNnCBESnJ89FFPDLgfPRbWl57uexrmqEwcfhMZ8UEdD4LvnjQCx1hDiO4p2iNDQwm5DL2/mQ30PPwcdI36I3hsGQTQ6'
    b'vBIXwfw6fmghcaBZSFjraF6E11dYN9eVfBzKq5K3dNppK2MWoI/ApjmXLa3LMxx9bxRMg1Edm6Y1ikYNgUbqRqzx7UztwQ0jbA9O'
    b'W+m0Kz5uisyCfq9xrxdenDQm/T6Dmktd+r14+h7EJH3YWEYVZl6EIBS9tY7v+V1gOH62maGBzqFlIAAIB7BRx3Mus9vn2NSZ/6Gl'
    b'6RixRpznON+OuvV7rSjtX0Fs0r57eNXJUOiChUPy1UHodzV0Z8wS9JFwp44dtEofid5kR6l3qAWqcwsNTg0tZj8SEBZKO+gei14t'
    b'0vSb8SdaDr0hDWcP5xAGyn/CQiPsGPr9gP+zkGiRhN0jbvBs8jrjORzZe2SB+l5iyA36Tst5J3oWbAR4qRYamhmNZz0ShdtA51/3'
    b'jMMW13PK/w+pjrf8/o7p2in6dKy1IQ/fDUZGMFhoEAimP01teqaKSGQsA6eupMH2HBMiYxagj7IEBtWRj4RwSGNAeo6+Fnq1gq6x'
    b'q5WA0DVe8fUwXobtQWlMmX2KINBv1n8gII5yTmkECiE/PVjqRde4V9vNfwSGflOGXrOhl/PQhTgEB2EUJ88qEAC6trStmd6Kft6T'
    b'MCzvy0xMjI7QDPT7AOm8N/9P2gFa4LSfwDQTLuUa8V/gWZVWLK6zNrLPnQPpvK+PRYXxGCGk/yzYYyaBoctRXXdFud5eoPIYqffx'
    b'bBZIqa2dLO49Y/SgD0Tgl03+aFAh1dUgaglEq7rWuVfHVfYZDwvYlzFt7V6olvq9wYxB3ACWsjN2Pu1zW2yEm56rn2YGdj5H+EQ0'
    b'Lf3HCw+nrYvNc/FKW+O6afBtVWSYQ/U9L3pJ91uLa6/qYkYBXwGEG0x3GGHm00mwXbKww+uV2QiGSiyTTsJwte+/2EoOA6Wffyv3'
    b'rHOsccEY2bC1vtK2l+08fAMbN4NhzayhqZWhNNoH76rvEPJ8c9WRtNVPSm2NKO3zL/r0OEIfKzbztXAoppz4iM2M1itUx2I13hMe'
    b'SlAnTjqfJmNYMkrpd7lHTLEIUD9JowdiGEFvFyqu6iSACOexn6Sw/RgxSbtUvm/3mufNCC3VWYYfqodx+jUas4Uaw6995boQXM4H'
    b'w7PiMRHM2TCFC8QgK5T+qYUhPTV0C8aJDNOCbp+FA4a7ltqNrvkdfxcMhTHNqyOClncaw8T0jpWXFZYFU9NLK53r8u4L4ajfr4mu'
    b'm3mvk8+nBgbahurcICqM4n7/CPA1rbSojBGGGiyeizEtlgSEBQYMOtAYkUavOvCVSEuGU7TjcmPFQMY5xtRhhddvmOEC7sEud0DJ'
    b'tuTH8mHSij1E9Tt5CX5UZmr9T8ZNjaFbN0ydW49Q8HVwGMIWcgOm070ebBJkEZuT/Incuzdsi2jBlEKkbdE7ftTvGcaOZ9cR4YeR'
    b'FkafIWASyC9CSN5EWJCGsCKt9J3Wc470KFSCzqXZomKqEyid9/4Rz6BjLYZCXQMbF++wVVtq+4wZIw43uE0ijGF80GTA5LizBm3i'
    b'XjXgJ1V3w1Qo0LkIta/GVQxtlMZUHlrDeREMVPhE6Hey4hdMyf3pPwKi0CD0m/1ECN9P3paNE6bSuYgUrmOxIlXp2D2u0LjTFvL6'
    b'D6MyTMFWslL0ktekoIU1GPAsDKiT6Eotw+/pXNICEIZthz5A53ebkYt7ZKgQ70FC1EktoXt5hm+q+2XdRcO9+D65/47X7waVv0t1'
    b'hW+MBQLPlYTE7kHbT8aIQB+TXqXYNBjy7zPBKDVPIare5N/QMDRQY8bbM/lDFLYDHfGmRBDcVIMs7AScF8FoMHWo6vq91ur7DCet'
    b'BF1nY8qjvw3jbc5ZdQ9DqOpFdaYn//tusyLKg00E4YpdoaX1X+nP+fmOJy2lHXQvKy0g0kIr0p5NWk+n8ggF5Y1FWUnY1Ql9B4ys'
    b'rbSGS9y3s2VMCtwbM+8evYAoaRP839NKC+gXakAY8ai7MMAB/d/A+Nhj5Fg3APSbXpc0tnErdhYz82IEDFuFKAQJDVbXaOkKDFMp'
    b'zylfY4abMT2vy58gAKvrREAQWaujVT/djzWdk6rjJYYdPh3g2c1QXTUIvXNsCTxbYUvgKEJ4IsQLG4L+ozmhFRRrWfQs2EOID9L3'
    b'qt5m+DrMeCStIdmwICJg19ZOMkYQ+sg0MvwKZvQMIua1B1JLAT0xmoDqbV55uMY9ZsPmPPq/wb16w34I+k/wXYKZJgHxmsvT+7e0'
    b'xFsQYjjDSDejMZspMfDFMEHHJCAwvonf7/8KdSAMXKQBHn6EO7rfH8OlzelZ9dyo91z/SjdmUh5mFSJqmMoVU9FK22INCDvHM3oH'
    b'2HeSY9NeZ0vCcODvBfzNWGSFcCrahp6BIzaVYgYmY8KhD43xD23ipoVD0iqiZ3WP1PdUWDuo3pfpfc30abovCQGYpDl+Aa7bOPMw'
    b'54+WgVGM8Hhtg5ioYTPFCLPDuDN2L1dZfDM4j8dmEhCx9kFHysAgCMu22w/qHPfCLMdVBJaFW+yW7jojnLue6yUXaQtsDmkq2ElR'
    b'v+8neu+SMEKbqn3HKd0ntplDvgZUtjXs1zFv6DwfoYbBKstgTjeGGHYoDYPdQRqOs9YC1Q0zMhVXzKLoGmkNAWr2DIZWGgvQcADa'
    b'3zw0aQXVl9y9T7UawyOEOK98jN/vRFNQXgQPZbgO06poLDP8CJqB1qB8bIN/zcOO9aTruN29/f7I2AHK86Kfqzx7UwwzRKd0z2/5'
    b'PdXag6s+bCp0FGhb3EOso/BvYje8nKcv5znMIDTyS0mbUMNIDlaoyjSgocVwUN30xjBmg70iQem7zfAwC8zb0TXYjETe0BCcXEDn'
    b'k2EwmNfPz8rVv/fwA+2KqcrKqrvyrreACDdpMTTTgtzDp60MiErXOL8QBgydcCDjXRfPpvvBjvNUq2cYFKqXZ8SnIb55er8WDNel'
    b'1bydZygyGqCGsVSNkrFuMaVFw/HvK6jC+j8MVZNhBIaxGdoDUHpMBdLL0pM6mfT7GS7oZ8NQSOkwNxpAMfNRhtL3uHdPvX34IyAg'
    b'dOwrLoXKhZFVdZxIMyH6v9NDj/CE1DkWn5EPA2Cxqxlajs7hIn9W+QaK/9gNusa93AvXRxhYMCSHJ7RH9tDIEZ8y2kONhEaMv0Ix'
    b'y0FDciO6jKDQcdaiQtGg3ZBRuWOFqO6FtQXYCTB2Niw5VxqGv9MWKA1ORC5Hb80QKoZP+h0CQvQxBsrI2BkNAokQeiqbFrAV0bWU'
    b'hsfpQe6DczwDhNDw87wWFQg2rC6ue7o5AUGZBIOo0BjSb90ndqeXhnX9jAkD6q8az4s0HBqQhUODRiHaqfND7210nbt0HXaVLvwj'
    b'9D8WenmoMMMrFCcjq/xMAbKakghN+vngCRsEDytb8u7sSUBQj/JuUV04VRG7Ym96RzrXsN5F5xBWxOzA0Mq0J0u50dIYOhTTucOC'
    b'BSJDiXC7T4LBRwjbCzNDtQ9jMuYBaDhq0C/DWCVBEZZ1/6Y33q/zz85mI0OAiRmJbbCylXOT7gmmP1rqrek5U6QsNJFCA9LvJCBu'
    b'VhQQy6kXQgh5GIFGsrEd05PO+1G+WZgm/O5C3QtBfxBECPIGjcHEO1hdUWPKyOgM9T6Eo1uuRpfiN6QGl3woGI7gdbdqVIxbVtu3'
    b'i2B+BBkGzgOihuGR/iMgmEH5tArDUF6EHeGQaB+CQcc5X4+ge+A58HHhvq6XNQZR+mZoDPi65PiQGfVDDQuVmUaIyhwzHS0aIb31'
    b'djEORrk5d6zRPcA4zBS0ZAq0Ed0rS6uXtdMARhW+d2ZtGEaELweaXfompe+Dj8YqUS1OVRkZHaGGhnMTY3t65GseboT/BA3SWgUz'
    b'CWgV9FjqdfN8el3Q+2UjJewf+IjgRNbw/v098BY9prSXlb+vwDAZGQNDQw88E1G5UdMbejB+W1jQiIn+tFJp2Ze/D+j9ETGMbfaI'
    b'VRFBgy0Iwm+F3/7PDlm7RNLgslDOGBG4AdOrMfxInnnRgFNjtuDAFkDPt1ppxJzMFvQWwD9C7+c+CWAWZKGpsRN2CIIkgEtCAh+O'
    b'k6J1yjOvtw/IGHEwjlcjZRqSOBQYxZIhMxp2atRu2HgPMgxBA3nOBs7a14CMC/QOYns9CQV8FhC0MQvhd1W8P94nR6Whte2gjI55'
    b'IVXGeIGxrxousShw10ZYhGHTDb48Hw8xE4LzE05aRFJ6lt6w1XqKSQDqv94FtgSMuWtFoSWIIqQb78jvJwzAJaGAEZjweBiLW3qf'
    b'ZmSMHWjMoiQsmIdPsQ0LRuAII0A+DzMQKo5ZkZXqWVnjsGTsxtbTcSrZ4wN7zbKHp3evYpjFFOwNhEESAImUngjBieDYq3eADaLj'
    b'WpSMjLGHGjlTj7h0Mz1XqNK4JXNswyhlZjkuZsER6HUWQ+k3jkHfEJNJY5kb4cF1safoHnBrfkz3w9QpXpTsB4KQC29NUcMzlZ+V'
    b'509DL5VnlW0MvURZU8iYn1Djx7eChVcEK4GZmLO/IgYJg1zqWZUWjln8Jq2kgiM0sGWgbeDOTM/MTlObRetUL0a+53R8QmVYrcli'
    b'LlYzotHcjXMUxG8Ry9Ejzf8h8i0x4+u2wr5CfWx2u0b/N4oQVgyNiNfAfcSmOL6/BhsCz9XiGbh/hmB7dB5N6dFsvM3IaAExySIx'
    b'zQNiFNRpelB6XwK5FFN5ZYZrJs7BfPTGEPkoK8IvA49KtBVmUqgTpoQY8hD/gF4bIZPSIXp+8sP0MDL1FEzONRKzK33G/ZAGpftC'
    b'QOg/QoQNjTAwhkDQueyrkJHRK5gVYXZDTPSYCC0DoUFvDSMTCg2GLXwuOgmPZiJfFWpVtkwpH9eHnMZwAmHEfSLk0I5e0zM8oTz3'
    b'TKrxNSNjJMAwQMKA1YpPITjUE78BE+pIbAWGKfTSqceHWWOIIgohkgRJOnailN+MjwaAAZV6qR8hxdDiiK69S/dC7Ae0gmdErPwc'
    b'2jLujIyMXiFmpHdGZUfzEGM/IoZ9UsTWe9gN1opw/8ZAuoUZhU6kPPhzEHFrrepCEL2k3wilCMrLdfR/UfZazMjIyMjIyMjIAFNT'
    b'/z9vCxZX3nPkkwAAAABJRU5ErkJgglBLAwQUAAAACAAAACFcJwKqKTQKAAAsHwAACAAAAGZsb3cuY3NzlVnZbuO4En3vryDGCJAA'
    b'lq9EajcGGGA+42IeKIm0dSNLhiRnGSP/fqtIUaIWp7tfEoVrsZZTpyq7S1OIypFV807uRdldK/6ZZlWTvx7fy6I/p57rPh3zpmra'
    b'dCcK6cv8KJu6dyS/lNVnWtZn0Zb914+dddBBVs6V16Ii92vTlX3Z1GkrKt6Xb+JYdg1+wZD+EsfmTbS4Lz2XRSHq44W3p7JO3WPW'
    b'tIVoU+/6QWBpWZAdDZnvR8OE0/KivHWpF1w/jhnPX09tc6uLFId55Zzwt6j7Z1FV5bUThPfEj56I7z/td57r+ZQTd9+3vO6uvIWF'
    b'hCVPL/tvdse4m8FuN/IS6i13+7C7KmvB22m357mFOMGOzM09uA83h27m+SRQ35FbeBFBJb8cr7woyvqU5hW/XJ+96Pqxpwf69r5n'
    b'/vXjhQzDgRqOAhj3KY6r588s9PUDLZDz6x5/V+Ik6qJT32V9vfXqq7n15rMrC6GnL6Ln6iNvWuEoi05eISvxceRVeaqdsheXLs3h'
    b'gaJdmx4uJvf/3bq+lJ9wEiyq+xS0lAsnE/27ABOf+BU8C+Q2tiYusZ7tHWJ4HoVP0MrSg7YvPFNyHx1n0IakMpBS+2tX/iuMZkN1'
    b'RYAqpAzvUCveRXk692lI3WMleniZgzKjQZyD6wfickTjOme9zDswrWbUGbkPN/I8y/LcutEDEy32BXr6jbclh9/17QIRlKc9z24V'
    b'uA783W0I4IEA04VpmgkJNsKLtX7/+MMOgV0U5kKyIYbRQYbrVag0H0535gVEHOo9hvDaBWGWF/kysDD2tVKdVm2HtVoI5TM/s/LS'
    b'HpnH/SJe2wMcYX+I0eTeyhxBsDKHrQwtB8zUacW73snPZVWM5kiSPCtCg2TJ02pPyiWcPNPiHASH1/fNNQWvGU6i/qRQb449+a1F'
    b'MPgb7z82KHD/mR5CfTGgwvVM7sNO/XjKVECrMPf8Bw6Pm2tQatO+WpDKM0DFGwBoWXeiBzVbiG2kw+8RX9/KrswqATeUGLmOeANR'
    b'u7Ru6vkdEPlZWYkp9KcVSl8nlS1kWcE36OnWPiMQ6QUKYToLYrotiVGfiO9931zgw9xzasviiD8cfusbp23ewQlluzSgvoPcKyHh'
    b'2V+zu7SfutZCS5atfIRQpE2BsHCI0BKeh4a4gOH1ze6Ae52o5AB7x1589I4aTlGORZDTNUoZEYas5tpuY+WREco5QLlcRCT6ILhY'
    b'BwsGI6pgMWl4TCGwjkAokeH3FIn4pkFIf4EF2sjbUqdndKL9g0nZ5LfOGbwLHji9a5kOE50NPUo5i4rCfPn+yxHOwtV2tvdZFMeh'
    b'mXEaKdHPqcEgZV0wqX7zCqE+L1kD6UtbcAg2nTxDRH4Wo43nsbiaxpynFDN3UfgCmLOzoLFa7vJgtJr9lpAFXpwszAkc4BeJC42f'
    b'CKXAGCinrk9BcZ7HKCUhBeJgGVFBAUFYjxDWuR9DDvTYfgT6xA8DyV0xU1L3djKKCr0RPPBzhoZ6z+DHto6Hx0ex8EVm3jgMMhoG'
    b'kfe7z/QCxphUPC2jkXqmfft/C95z5Yc4kDcX8aes/7Fk2n+/9vrPlvxS5m4iF/KHiV/4/HflB9tENAf5Iy+mviV/2TgVz8R0qXBF'
    b'JP11UqSIRolKisEvJEWgCAwoyvsZvFINCvDbd0g4JlbgPTdgqQNJchR2Isoaz+UiiQs+I/e3EjJB3ajT9n83NfL1bj8OrWX2pkSu'
    b'UtkjaR6JMs+9RkGhjLZYXDwRxWRU0LesaqZCtqXCYE3zPC3yrS5BYgW2gesS5Cz/8UgHsA1ZoS2lkTaJsjgPjvbTFAWcX+UaPSCF'
    b'c5ymzcyrGJIhjyne7yWu0qIKTHjZs1o5gpY1ss6w/4LJCwAvelQyINJg0lW/MdkAe7zotIM12LOD5Qj+ePkp0j1kD/iaTWL6iLE4'
    b'EC6/EFj7XehHkAtpMKu3Ql9B3wJPB5RoMzTXA0L0mEEtqdKAklfIrmKLPOgLomQ8Hz/XGP+TEuq4pNHDMC53irIVuboVPOx20bUT'
    b'EtB1If1rGMWgimVYxUICYX6sa9LcC2hBGDU1KSehGi9o6FMSq5I5pMI3taqVchwkGq6iGjseREzKJN/rMZVxKC1imXO2d2I1SFVm'
    b'SpLQlZKF+2EwUEtlkcuQFbbaf8uj3IXyR1609tl11qQHFAJzNsAKigPFXCzlXs86EMbEOURqWkkbw1NlOEz7w9ZEqQF0KMOMma2h'
    b'OZepV7p5LIokmr9yXYk8eiRbuph55WR/p7zwk1h5AYB8FgsZBARfMIumg8JQ6wQFtWzkj93rgzNNkNqH+TH6jusmJGbD18tUDcUT'
    b'XJgew4MAMKQKqkYZPqob2WbdGGKKXFJyvFa2XIXTN42NjAPRh70q1OzuCjAnk4m+L9/tizfSTPhNph7ly3S6sV+skgM7eKr5o7oj'
    b'WjJ11uLWWbKLXF2vWGU/Jmuyi7LMk9Jf6gaL4/X1Q+MkxJS74iTMHev8iMeCi+WRfdvUp41DEyTdqvxd0ZzpSJ5kgA0zOO4uvJpo'
    b'VMZyViQrH0mUi6CHYIm63cFBc09lBGZJzNgPynC1WPHlh93SWU3BmDIZPjBQTrqdYoYmnakOlRR239Nnru+PHCPheU51Ew3d0xYd'
    b'gOtRoExa2OwubSsHrHfj1SYIGwWUtdqp9QCv68scAEKXxnRsmlg9E18VnsskOWs0+fO2ClDzzI+HvMA/yu4xj42TRGTB14+/XsUn'
    b'ON9FdAR9pm8Fv4D3tQ38RF98FU7Bu/NQVLpfpG+2Jhww6RecdhEAe8/XVkjRdk4rilsuCoAv5SJ14+gZUefi5a7QTTeCyJ3XgJtq'
    b'1SRGcIg7omtjUtayrDF8x4UOQCKoVdM79f1iT458YFhg/n6ZxJw6F5GLUUV4XZDnC/8YRhMEEi3nvCdF0Z++1uUztVqI1CxZd1cG'
    b'vPyaFzpWN9QbJlUBYE/E45nrOXeYQwo+b0k97AAasYEPWt0hwweTQ/BkKWtUS+Qqtfwg5NF/M4b2iqcSOhICz1v5snrkxhmqLT54'
    b'7dD5GrWtm8gbbx76rPOZVaR+0wmdt/AIedAA3Vo2dw3mRmMjyfRDzUrTNwQ1LruG37UVNWJoUuNrHhiEk6MBiuTPiKjEAdbpqxaj'
    b'vm+ryaibgceh/2d6iwoZdLdR21gNmGY4UpsHvUcF0YZxj6N6QDcl1SjwhSty77FXaUQc5cLL1aVjt9PcHk8KXP1f5lHzcMZZvisb'
    b'kFCk+GNgNos1GKnovxjXGwWJcXSmiavd/kQI6/Oz3Ul07Wao+a+Q9bDtvgzZgBlmwQxbqIds9THg7kXUrLcMQLS8egIo3ayjdg7f'
    b'TKFDa3CLSvhzu5NVl2MuqIE7a7VuMGzFod0l8CgGCPqUio5ABYcdGhOr3oSTGXXa1pxhOGNOMMKOHAWdJ5nxjGRYgqn5Ph/+sQG0'
    b'LET6eN9E2ZGIqYCOLXozNXgNZN7XEqyyR7hWtXa6MUdYPmf0pKBvUgAgH+SL/wNQSwMEFAAAAAgAAAAhXGS3uWHSEAAAXygAAAcA'
    b'AABmbG93LmpzpTrvj+PGdd/zV4znzigpkVySEvVrj7ewDccxcHsObCMfKgg5ShpK9FKkQlLa3awFOM05uMQx6hpwcwX22jPgtEHR'
    b'Ilefm1yA9Ev6n/Tjre5/6HszQ4qU5L0mvbtdkjPvvXm/5v2YOUVRiXubXHyHELpIGUmzJBhl9PA7MDCKozQj6XJy9z3iEjrNsnnv'
    b'4OD09NQ4bRhxMjmwTdM8gHkAz6HjRTaKZywFhD4MEtKn2ZxqhF797sHVP/2cPP/6o/XvLulAgwk/Kk1c/fZZMScRfY64/vu/e/H5'
    b'A7J++NXzr//r6uk3AjeLynOPv1j/9CfkxS8/gzc6APTBhqNJeD6fIj8XnCxdf3L5/Ml92qPHlk0aXpd0iUks+IE3HGotW2GT2MdW'
    b'izSmztKhmsS7vL/+w8M//X79s0+v/pbjN4jVDh0d4OBvR7fMY8shzWlz2YQp25xa7QL3iy+uHv86xynWhL8dYuKiloOEjh2Yndqz'
    b'ht6FOXvWJs7ULmg8/I1c1wLcpuH8wPFsYgMhJNUk5rJrOF4T35Cw3hSUu8vuzNEta9qY6Q3grqCXIKkmitDUu9MOyNw9bgPhqWXm'
    b'IJMcZNoMGyAfiGmBrHpn2shBhlKo1o84QEtvZC3CnzkEmF9QsUOHOHdsmMynwAFgCoS2p1YTmXWWjZlJOssC2Z9LQzXvwCLdqdX5'
    b'sRCqCXD20ioWiSQfdogaaOvdmW6TNrcMfFCAWqFL+ItolAVxRFioZN5EI6Mw1cjSCxdMlQ4ivCbI2Ax8ZhyPFjMWZcYoYV7G3gwZ'
    b'fiGqesihA58oQEPlCMYo9NL0rjdjgAqjGxC+AnnFJdEiDCVwxs6yN+IoA4IAziEEQsKyRRJxIBxYlfmG3famZN3LsiT9M7i++57C'
    b'97JGNuz7caII1P6JthyQ2CfvDD9go8wAhCRgqSJWkSynLHsNvoPhImPKiUbeg/dooixV9eWcB7COcsLOqxzPgxEwLKSiGEq0i2XA'
    b'Tl+Pz3oUPduGrdikmh+EYY9GccSoBiEqPmE9OlokCXD5RhzGCdWoGNZPg3E2pT3LaDrFWBhEbOShKyXxIhrTysQHcRCVZrwk8PRp'
    b'MB4zGM2SBVtJ2YBTw5vPWTRWJLtzD1bSLsY9EWL6INyAfPihjDjGZAVqyVUC2LlGhOBJNAbBlUiEXzm4hKFjoGqkQaREpEa6ltG2'
    b'u6ROLMto2I4KQ81Oo2sbTrtR0F4SXWD5YQz2XMKqq038ixazzUJ3F7MhS5TIyOLvBmdsrNjCdIWVJqCHeapwI2g+eM8iYekqtxl3'
    b'ZZhxXZcGM2/CaD5T2L7fp2iN9eOfrH/6c7L+j/tX9z+D73chbPchoGj06uM/VGbe4jNDxPn63yszr9PBQOh+VfKYYRBhNI/YKQg9'
    b'VzaOTKQn++jFOesb/mQ2QPlc3+BPNBZ9/vQ/IWs8f/I5PZSQga+8gqsYUy9VOCD4Px8A/xcDWn+g5uB8ZpLPqMZ8kU4V3wi9IQvV'
    b'Mv9SQ68liXdu+Ek8UxBVI0o/gpBRaHugurfFSGXYCFk0yaZ1+vzJJd2MovsqlPzp94SqgqfKrgN3nQNEliqRRmbxMAiZRoIIcjRs'
    b'3Fw5u4xdiMV60UpTfqgFwNHFRjmCjFpYXFGCuuGoB5Faa7TMDfmjRs922oPDLQcppq2u0+uYDihgQ8DumLnNd4XxA3DeayURRh5B'
    b'WGAJOIkAO+pbHVOzGuag13dMeGvma0iWykqSlAvCxgycTOmfaedQdwgLb5SRxzA2YqnbLySVXGBgAiZyUuQI6pYbntP2/BF4942u'
    b'1bF9H9+8ZstnDXxrd9tDGBv0+UoD0kMUp8O6vonTrdZoxDBK3eg0R57v4Jtjss6IFSg5DxjZQ5YRDHGueYiPW1aDP+t1NRcg5/WD'
    b'IAONuQpEJcWyG3UEqzXqnGTN6qo6mKdmQ+ZwFZzSW+pB67CggesAHYipec7b8pTNcvmCnrtxg55uHVYBOCW33z+rZ7UGap6/dbXz'
    b'uldTGp16pyYYVmFGGLtvDurKmV58qDWjYQKObWtyzBrogGx1YLBVxatCDQYbZlZQJ0BR/BezDwwDcaPNBcDVgaeGmTPPZxXbqjf3'
    b'icO5bbZRAw11wx4SbNQtR6KUMSpAVrsiyJa9hbu7Oa/Syedn2vwcww/kDGV+ptYpoXX+fq6qh1skxi49pnVBCLVIyRv5p5GGwYgp'
    b'lppHJ6pW3IL7pOu2VLl1RMi8dwsTKuE1lEv9UPd8kGYSxqcUF7t5MV5RIhI3fvHtVYyIvO9Sh5J47o2C7Nylhu3Qg9v3SmvvWe4a'
    b'ygWhmxc5x0dGp91DjRhWqw4eVsMNw/eU2CpgzLalqjtslShAZdKDpL7aYu3/rhZZ91CC43d4nHapZZp7tVS4Kb0xdkYOxJYexBvf'
    b'H/pdusOlZXScYmzspVMPM4JLodwg3bbB585DoKvrYxZ6572bF6gLHZXA5a831JqjrtJDAAgSxqN2r8xEFCczL8Ryiy0hlDO6qwbC'
    b'9fCqDZow90UO3zWsZt1oNbnuLau2UX/dtlQI0q6l+4c7eKcsmEzB5/uTGsSURm0Cf33+9OHpw+BgF8nLXO8sSMWOKHZLwsYL8G8l'
    b'Xcy0Oc+O8FaXC/SDQW3eR6yBZpa3zbb7jYJkFDIyOkM7eZliotuMzuWXhV8JfnB3azn1qqvVOzbEuLaNYFgd73Vco7Ol3jwO5M9r'
    b'ODoruDkXnHSvW8iyYKWXEGgYzR0SL0WyDMfJsW6wtg9/KjLJFH7v1kQC8Sbh9s0LKZqIQFRd3TqY3L6XlxbF8J4ag4Xjog6o1hWn'
    b'riwooMzpwY4ztWk+YsMI1C6HJWjoEtxKY8O3cA+3cMSy0zg5gegqU+RRaVQXQ7QMiTsUim0t743uYW908+J0Bb+mq3vaHEpBlizZ'
    b'a+kcdt27HoiSt0vf3tHIOL5IM3dP6ScZc0DSplOUgVLrW76CLoruGWD0q51uHHkz0Wm21Nq06tTNupizOujKZU8OXm1AxOqaQyh9'
    b'MGINPQ9jVzUoizjcgDhs1QQhp4mxF92jYmCCtjCCKGLJ994/voMdMggNXVVRUMqqD7Wj1uVoMx/1PSgCqh0u0NvxnDgZKlV/SYMf'
    b'Mxf8pKxugAoyd3/Dq1tWh/BfdqOFP/usp23ciNOiuTmxCpt5yQlkCbrp7nE0gAIwuNVtHQZQ+m01RFDJ1Hjz+P23D5odDbqZiRu8'
    b'2sHoq4Gp4PMIxajbPf5w8n3HV6q7myx6LAzCaY3iVPHUWqKifxaj2NSK0XAXVsGVWj3baKh7sSrzFTfACaPdMxoON3254+IK2hje'
    b'3YoSRZ680bW7/ni8nQ+NNgYSLikPH3uxC2CIU0Uww8Bl2aUFOqOuyarFSTliYnhtlcDbHmtBhi6BN7oIjkwUCtctE9zFbr1mWRbB'
    b'H3EUqLfaRO90ji2zSRrO1mS7A//Kgg+HuLFKC7WKIM2lrAZoU2xsnQsHTNtFaB6OoSHxNwaQG4VbYGerQFE3ZBD6oIq4g22yBs64'
    b'gMJxK9wm3txlsE3GwRJ2ApY+cYJRkKTzKUtYdU6M0UpswwaaQ6VzL9qQ0PnKVNswUMHyE4+zWaWfj+Yr5N/5oRAC4ykG1YQsRjZX'
    b'tdLa8O+AyhHQfjSpwtblmx/lNYMQKCcvzgLkmoIKVFKhILz+5Kv140tSPWPP6aAacyo8RmmC8uZwCiF2TxpRU+8zSAywAflHqvEz'
    b'jcJKBwfkTajizsk8icELGIGPjJ0BVZ6OQBoCHkQyhg1HEkPNlGnkhM0hIEUkm4LXL6K/SgnDo09PhtAxS4ySKc5cBbOOZdeDWrfd'
    b'OuARYeadKZYmWJKnIrpVsWAGejpxJQTvbVKevfoYVc6ApKrhW6OppzW7qQ4qyLi/XE5BtkWeNhxwdCU4onfwoJmqdY83R8PtRPMt'
    b'qb9ypomVA3Fs+pdlbdD69yE9IUawZISNpjFLiZcwEvt+yjtxKH1SPARDHUPdEGXByAtJPOSLjYVlc6MZm9zB0ulO6kjiU7d9CL9v'
    b'Qw6Bh66r1fwhO8ltfeXKdkyzrng6PCCEWzpQqBmm2ZYG6NZxwDZadWWod0sQjqOqmxO2vOGU3eWfbxXChStnK9En7csFiyRUbvB4'
    b'AhpOFjO1kmyAvSNRd4BcbeQWShfTbqs9KNH3tH0IDzM9y7DsUnoSjQ4ql/d7grv94vFSiPYqidbDDDlc3bl5wfUOLQd04DhWfFqD'
    b'1bUibeWuViUztfaVUOUz2GlQmNwPvey4yrGIEsDF0XaTU9SFQ1EHQjYvEgj0pM3OGFfu9QfX1m9gxjHz09u3sBvykrcSbxzgJUow'
    b'dmlJSkrOLJ6xzmzIxpSci69zGx+3b6VZPCf4S+etCHDgsfaYpzAxJ7YTJnaeyEuAThcArR1AaxvMYk3W4Wm7yikMCAE23ohvK3Kn'
    b'2+lAZPieZf91rpfr3NEw0VJQoYD7rKARAKus7r20Th0n3qkyys6qyTaJ48wtLo4mLJO3Rq+fvz1WKM+Uuo9nMcXFl/IK4uAZ+itA'
    b'zYBgnh8Jl0OhuEmAyVK2hQQUBpl4jaN3xJXxygUqZcwgmi/AzeSNBDJcnhXp0r3I5j1T8yP8hW8ZvK2kChaRARrDe5E4edMbTRXl'
    b'nPunQO2fHykIAkF4jL4qLip9yO+96ji/g8xgfADVc5mFmZeNpmzsbhYSyaiaTCIW8kLCDyaLhIlago/mmuQf1as1Ef35PqLa1o3L'
    b'EV0/+ubqt8/W//IR8PXi40/Xv/jqxS+eUTytu/rX31x9+mz96CFZ/+PHV49//fzpH8nzJ/+wfvQRWX9y+eJXMP748sXnDxBC3JZD'
    b'sfAEoKrpayTrLmAZXnnRI2onb14FnHIwvFPGKkSsnhN+8eizq3++X4WfsczbqsdwiJYcos7vMiS3tC51LG49clqbemaqIX5ljQkU'
    b'M9Nq6caHcmz+keOLbl94mrSebPe0fVO8P6ysFoTVpQQ81qjx1ky8yMSU3D/XmXzH4tya+c1Yr/h+9qW8ulIP4+voUSwJ/+bfyPNn'
    b'T66+fIRecfXLj9ZfPnnxxWWu6qofSLGLjYN3m6L6ExWrNga1B+Fg5y4EU9quQjZ5GMKGQFUR1MiCLGSuGNm6PYHEseUq6flsGOO2'
    b'wbncgsW18la1sKf0D+JcH/JuTl66euE2YKRzKWV5vjlrAo7lssiCuJ8DdKikwZxyBkuC8g0WKf5PTFmdgoVd/Q05K2DBLN90wm9A'
    b'ajI0svM5pHM5ezg0xl7mgdXx4vdUhlH3pLiXvMYhQrnVqGw7+icDvsVkfCBXT78BX6Hq/8cm2xb5EaSsvEnijdhGw7i+eggA5WZq'
    b's8giCjJ04iebpgbFK5viektrQLqMOB5D4xJld4I0Y1BUKHQUBqMTCLVgjyIhHRlchriw7HDLrpVIEoTaTlcrm1otrvaX6WLI/T7d'
    b'amChVE+r8TKI3ucb5FviAQTKd996HU8RT4NoDM757luNH/7g7ffefufuEeSvOIuhFDF4jffhh1bLxBTx3796GfyUn2MDgt1Re6Wl'
    b'xEX5Juig80De33s/Lau2XNA9ZqWaFG67SYbWNV9QBi0emWTEotXwOwT3r2oRR0CJ+Cj+u0a5k8VkLbvZIm9XaYZsAlhbxpGDuXnk'
    b'5165aCXVXj29n/fl68efrR88pOqWs0JLv/DC7S5+F+wsSLeJk/WDy/X9S/I/P/u8UExZcslmpdDId4031wr7aNyVNUTNzzmhtDOg'
    b'kQ+9EXtjGoTjhEUKJ1AcmW986LsQftwLgIDuvYflJVRgKxX/a8b/AlBLAwQUAAAACAAAACFc9LHdKPQIAAA0GgAACgAAAGluZGV4'
    b'Lmh0bWydWd1u28gVvg+Qd2C5Ny2wtDYxCuyFzCJX/bkKtg9QjMiRNGuKZIcjO75TU23gtROs47UR25WzCuBk68JoldjJaoEABfoo'
    b'uRRH79AzMxxySMmytReWRM7M+ZvvfOfMuP4rP/LYVoytNusE7p26+LICFLbW7PXIFi8w8t07llXvYIYsr41ogtma3WVN50u7GAhR'
    b'B6/ZGwRvxhFltuVFIcMhTNwkPmuv+XiDeNiRD5+TkDCCAifxUIDX7s1IYW3cwY4XBRE1BH32xW+/+PJeNpsRFmD3wR8tfvqcn5zz'
    b'4YC/Glmr06c9638/WfzxBf8wsPjxeHLVs9IP2+kP31r8aJuPX9VraqkQEpBw3aI4WLMTthXgpI0xWN6muKnfrHhJ8ruNtYS0QhTY'
    b'Ny5qBtHmkktiRKjTQfGSy2AML7kEwaythMzzKfEoiZnl4yamVkK9NdtHDNUSHCYRXflaTGcYdVZtt15Tcxct2yAJicJllpEQfuLQ'
    b'w8ssimnkdz2Wq9IO3cbEPBZL6JObu4ymfGuXWfRLLEPxtTrqNZW/9Ubkb2XZDMu8ACUJgIQwLN4oFPhkwxwgYYipHIExpEc2I+p3'
    b'EF3XqPqM4UcAMUQJcgLUENCbm5XT422wi3RamckJsEgCCIu6AcNeeyUOWyAlgDzn/QE/GU8uP04PjyfjEd8epk974vf7PZCQMBqF'
    b'rZnMrzdcoaZeawjn1Zx6DWXWhyj3rIPAL7RRtjj90Of9U7DxID2/ylyWTpd8FMhxBMMBQxVOe11KJT/FqIVtd/rNM75zNt0ZW+m/'
    b'/pk+G+dGmPJIR8w1Bao3Lj+9Sv8z5j/2Fq3OgJ+UBOQvXYjIdH87vexb06d7fHg4V4aGWUlG/tKdvBvBBljTwyuIixBwd0aCYKDS'
    b'avkCtlhHGqLsxN0gwVmg2sT3cQixo10xr0ZcTdO7A/5iVOxWDVZKQNYAkRrCmMIvsXlafJNCrSiAS3ywIEK+kzDEuuAXjaC22Pop'
    b'W2TOcPnu2fTFkaV8TV9/VIXigh+dpTsHFj97zl9+k+5up7tnK5kphi7Ig/UkRh54pxzLjC8nmIiMI14RgHe+C0JWPdZzZIEDOLlf'
    b'/X7V+uoPdZAaChCLL374kg+G6ZsLi5+MoHrJygYY+X4AABmlB+f1WuzW2/ekSQKAjqxu82DYvufmXmgr5LJO5MMy1CiiZLwxs6Qq'
    b'04LsTHde536BzEaXsSi0REOxZquHDCNCJpiIaTOiHRR6GhUxxUAFvoYF778FkZZKSMhmKWIZBRT7xGNV4U0kcOiKDR2+noz282ag'
    b'rMAIUIE6+ZRgWWlkwGDDfCKeioiJPQTAVQKWAQz4afL2yuL94fTvpwUK5CQpkHTiLsPUaRIc+DL5wDb+M6x8dwR7n747BP0BWGDO'
    b'liwv38IPKass2eUfDkR2paNzvntqCkjigLCblufQCLRZM5AyRcpOQe5BcCvJku+ckvwZ7jPkq5biRvlz0aHsE/OdBk5Yvmd/7RIM'
    b'r7JZMm8A44fHfOe9lT4bgTnTPnweWauTdz8DS/T4GygR3307+WloAa2mo176Xf/XDx7+ZjLqWfDHXwJun+zz057Y8enhudhJuejB'
    b'Q4u/H0wuh9lAGXbCGwmuOVAz8sWR9UUbL3MdGAJXCplKzFIW2XMzHsIO/UwFryo9gPgzOaqAiBhMT/fSN327QiHaVN01eBHFTvbS'
    b'pAWzs1Cjjmo7FBW277tKoShaynZIv/uCI1W+tcWRwpVcZ+o3MKWZCzNKPEdtN0AWdgs2BzA1fT4w8aTmZd77WHRLDew3tnIJ0F3J'
    b'U4rw4zq4lfii6mcmBzpbOEXVG4ZWJ5SFS7YqguTNIUNtuYDpgrBAo4kVHw5TJFDxLTofUPFIgkaPmKkrR/UG56M68dSoLnXZJPWJ'
    b'EuJjrYSicD1X0V519dlruMe3gc+2B3zQh71dLVkmF4nzn60i4so0emp9erJvpY//DT+19+qTqO5h9wxanex0VwpP4ZsEpBA/P02k'
    b'VQIhOm/Bvv4gfQVSL8eiL5H0LfupPDI16W8lESopvCijVYG6VTaLKjA8hHLFBx+FUUAd4G1Wu8p9RwUKSonYuQBtRV12TTKSEEpJ'
    b'Ypfy6eZcnVy+B7Os3LosV91SvPhpv+inJm9H6eMjKEUHos3i/+jxH//GX1xklVFOHR1M/nuQXkK/OeYnBytFrs9mvGkh6sQBzvI9'
    b'omVXikpoGgZR7AOxl6qXktIkwcK6WpaphKmiPkcY8W8UlFWronOVKwtQUCiSdMtpMFGezJLmFoEdj2abpBleMqg/CQC8NLFniKTy'
    b'WEpqoBXsoYRdCxQNag9R3zZhLtCjXipckw3Ro0XQf+DqVkkqzNupDrTWTOWBeaYQAhw/Yur8MNOQ6q5OckFZfPu+CrQQIDhVMjDg'
    b'tjzL8KmFui11nsnXAUACpTkjdAZnoaQdBb4jj8SK06uxL4ul+jCQMZ3JjznLyfOrYa+gMds82C6jQhVx0azzs951KnJPFqlZmIrQ'
    b'v7O22mzJ/Bk9qzs40Qg9vlDEH5tpUpQ3yHcjISjewCio4H5u5+Yq2dkxDoj7ykyKAvhKn7Rybh0zUkEx/LwzwSJeV+fv2xF75Yg+'
    b'w+WVxgrKr9d2GpEM7jJt1WR0LOqaQtnnVvp8L0sV2dNl1wNFp6X0hJHKjmsYuGgj5ewOiqttYTlMxgogEU2zxdlJPTstGnXjeWEC'
    b'i8/TV6cZb1d1lVhIboHToNFmkl9dVWdJG7IwzSkPJpXLqXOJvKQWtVS2GfCVK4EDK/dMcKbgw77uKCqk/unJXgHbqqxw5pYthfyC'
    b'Huk6WfuFrIWbKKXn7WJ5G28FfH1pdC3wda6VTx/FXZO2T6u4O6tDXC3dWn5xL+xkV1IVBXcM3+phlF2Vwt5ktytQUGSbAg8n59PD'
    b'o3R4lp5fWX9CG+jPcq4c/TjIW5VchhDYjCB9aMa9C+4yxf8p5t2UaoZGypkt1gZH/GgzFD2CvnWlrdW/4EfQ8ZMODtlKvFVc/lp6'
    b'7pxZ+Z3XQynWEhg6uYLWUlwofXryvbiDq9cyD+7Ua+K+TXzLy2MgCvEvort3/g9QSwMEFAAAAAgAAAAhXF+HX7SZBAAAVgoAAAwA'
    b'AABpbmZlcmVuY2UuanOlVktv20YQvvtXjHUISJuRXz1ZUYIekh6KpkYS9CIYBS2uLMYUKewuI6mOAMNQizR2AaOIErWQWwdIi7bw'
    b'QUjUVAf3D4n0f+jsgxQpG0GAAo69nJ3HNzPfzGZlCbY6vB748auTuDeE6HAcvRtHhxN48NkGxL0LKfzrj+iHSXzag/inSfT+AKLT'
    b'i/h0HE2Oo1/Po9/PIX71HX7D9J9JdHwQvR5CfPTm8uX3l/1hdPSmCEsrC0Yt9KvcDXwwdr1gx/ZM2F8AKISMAOPUrfJCaQEFqRp5'
    b'YnuhzckjSojhBw5hFggRYcoSwCMcmgFzpXoZVktSWgsoGKVSogRQDXzGQXhAJemoklhtl7SOWwMZo+gRf5fXoVwuw5oJlPCQ+tKo'
    b'spoqr6wA2/OITf34dADTt6P4rB8dDqLzcfT8BUTve9PJ6LJ/BlH/GOJfvo3OfhOVq3mBzTfWZXFO/0VNURntMZPFFzavF2s0CH3H'
    b'UOlWdPhtE26pBCpr23BHnda3YVOdNjS+7oL4l63kLuFblDRtaotPo4HaXlIeVZwmXmNs1ZgiNv7rh3fvP/zyQVFc0KBKGAsoq0hL'
    b'KfucdHQ4UblFITKB12nQAp+04C6lATUKCW0GEJ/14rcDwZTpu178bDAdHUjOPP87OnomClEwlTtdceGwdCWRmut5Cr4F1G59lWND'
    b'PpPrUs4A/pRSu1N0mfxrZHw9fTrznJBhEckg/BZFfC2c0etK1uufTEdDPTnT0Y9iLi77vfjnF5f9P+ey7aaIZkFZ0CCq81C+rRgv'
    b'Efih58GNG7B4P2zsEIrg77m+y7WuaX4AUQYLln14hmOJP4B9gGhwIkgrSDx5bYgYJgKOX47j/gV8HGDyhNDOPOKyRvwhWNPxAQaN'
    b'TuaKdS0vull2zGI37KahQlvw2BTh9zMTnS9eOs5SXMptBxp6YjvILoszqzzO7YZFITSz7JRkyGgpP67fDDlDT0K/WA08DRFPFuxJ'
    b'gCn4Cgpxju8o3QZxXNtnlb1tMxtY3smllUbPLcbZvaWDp+ZaXUmLlDhhlRgG6rUTKAyWoQ1LCVhSw+iW+tpx7cRT17w6iVgBB1f2'
    b'/x5GpSdKSRzUvH7As6qM275jU8f9JjUgjqoxpuXKtLIr1GjDTdWvBrH9iotLdEV9s6rtESHQ/sVrwqoBJbM1ofbdnus7ks+Fhtcs'
    b'zPgsDNSGRiBZXEkD5EsktNABacsXSh9vgXLt2R1Ckz2jL5eXZyGSrKUeOshaVaR2yr9ENQg59ht1pVaxRdzdOtcs1B/zozIz5gG3'
    b'PbRNrFLShA0LWiltwgYSp4XE0Q+UYI0KJ2iDQ2GWMq41D7NdUVVYhjVZ12tqgc+bwrKp7Bp221i1lMzMeO9mzmkvVAmSi67+K3s7'
    b'98CuIRnw17ISknbTuKlTWkVeJPwH4uF/Uvbn/CjU2GPCeL5QHAczU6jcvIo7K8cW04JVQcqcP82Iq6tvX4a3oGa73iaop8BQkG4n'
    b'mHDRElYPPMfsppM7e9rv4cjoySnlLrbUTKs1KE6lha5p8E6TBDVoYctwe8sxwMqRmusTp4BtUvaP6i7DXiktrNt/UEsDBBQAAAAI'
    b'AAAAIVxrI448IAsAAN0lAAAIAAAAbGluZS5jc3OtWluPo7gSfu9fwZlopM6ckMXmEkJ0Viudn3E0DwbsDjsEIiB9WZT/fso2BtuQ'
    b'Tlq7D9sbDK4q1/Wr8qzOTZ1fsq6oK7csKto/OY7rlpVL8xearHDk+4F/ECtncqZNsvJShFAul4rqV7KijIWMyYW2Zl2yIlEaZrFc'
    b'eanrPFlFOY1oKFdSAguMpUGcH4BbVpd1k7yS5lmRXB/OJM+L6sVN666rTwnC5/en69OWk2uKvM+L9lySj4Q/HPgft6MnWOmoC9Qu'
    b'p6pNTkV1Iu/P3gZvo5A1a2dYwF54ft9sY752eCHnxDukdZPDwdD53WnrssidURaug/Xw3m1IXlxaIcuhfqUNK+u35FjkOa2kaG1H'
    b'XmgPfNy3Iu+OnDLJfr009aXKE76blCA+/J9W3TMty+LcUod0ToS/O4H3fbNCAag7dPhPj6AQY7ns7UDlgROj7+vDgrIk8/rSnS/d'
    b'Le7csqSZuCM/zOkLcPQQwTGw2INNMyfG30fdJziAgypNs5K+H/gfNy8aKtwlkapW6ikpWP6WDjUFuUdK8s1W+FNFy+nxWLRd3XyI'
    b'hd7gS8riBc4KNm6TDMSnzeHPS9sV7APMDY9Vl7RnklE3pd0bpZWwK7eTzbYfz+aDoBg8wfGuTysrBJwj3szX/P5EmpeiAsUuGmGB'
    b'Ss9AOrct/qJJVpLTGZwPfA9v0evbxoef64P44I0WL8cuiXbegW8EScUz2mJ8KGkHx3X58bjc7tYLQ3pa4uZr3NAOTGfQDr0FUoEg'
    b'xVWUkTMnNao9Levs10EeWAVhONBMQs9zEFj6N7T1Bzuf6qre/LeuwPak3fAnYRDlr6s0IJgiWwRdAjBSd2lHAYpKqOKW+bmBY5BH'
    b'2VNYUjHLcJblu4OmDmyrA3s6V6foZcxwtQ3a5z/NwA+973pIrXZZzAjSXOx/OemIy8UHkf7zrWsu9NtPx2Cj7498imgKTN7d9khy'
    b'SCae4zl7OMkqCmnA0v1+Rrxo2wtVpO/x6y0/hby7/nsUrRMwRqLd7AQxPwFjexwFcSz5nUh25LXFdC+pc+SBXgelk0tXH8YwY0VZ'
    b'JlVd0UPbNfUvKhz9zxreCf76KvivXJT8SFXVIDB4tNPR966XbhuA2/rcbZ2WVK3b0qZgksmK+nTPwoFiwrMvQqliIOX0hbsV4ESy'
    b'XMiXDt8/KBXSHu27Bmizujkl4hevSc8RRL2LtiGPeLFaiPw5fups/X3rZJe0yCCF/VXQ5nmLN1C3Nlt/g3SbJUX7PBjpSFqwm/ft'
    b'58ZYQPYC/vZz7Xwun8ujGfIS+LxiljX0rb8hK26vts+PvB1rt8UplJrAI6OMvBbdh8j/DW2Lqq95bug+ki2KdV0Ny84WRe085Ez2'
    b'gtDmts5uq0hKM8qgghvSD5TuFkrLeXznKe/ICfh+04BXB84ufiwdLBEESHIgVXESbpuMXzmQZFtH1m+nqFhRQSJURiK6vvANq/ij'
    b'VfTPsc0N3jrbsHUobIKSxgGFZNM1xWk69i3lKy7ia4NyTssC4BIQD8aDQEk53lYVI2XLdfVjIiReiixEkzO5tDT/V3E6101HKhDz'
    b'j1/0gzXkRIHByLD3vk+WPCx5YxCAI25QBEBn7YACSvq83a2vOL67cbfjAYP0jfH6GuJ7G8NYcOR8x4379XUf3tu4CwK+0fPNjTx5'
    b'ai65uDOUO5G501aa9La+q3vNr2vGWtolbozn33NvAnRqSLBF4TXUn4Poqpm5vQvrVO4X2Gys7ryqcF2rgqy6gvtgs3UAa1R32XI4'
    b'ISATvAcD6CDaqqG8v1l/Bi3C0EZx/uHtCNwE6qFQz94acp6JCOvdcwLgqXOhVJb5OkkIA9F6BXC/fVNFEnFFaFUYGjQcBqPsSoO8'
    b'1IHeAgMF8wq+VISjCfhEo541Ba92YRzsswVEJNjyIm1w2WaXpgGxBwiyIiE0ifvrwhcWpNjFdMeI4jPsHhfnOGOH8j1jcTZUE1BW'
    b'U5f3/Ux0MtwQCf8zg5OI40ne/zgcsZu0nfQC3lcZUss2SuHPPKMRQwtK9LMgDamtRI0vPxLnLTxwsIcfKw+TDsdxiNUm2Nj2ALpt'
    b'QZIzYCU47aL8yZH3sAmtSFrS3DgNDvwgkMayN7E6u7Tua9EWsKuHEsElSbDmJx70w9lheOMOCcS/oUTRBULBIM2HIQFJaQoGH/QJ'
    b'2s2gXJk+IT+5R1We0qCdZ4wwtnQ6bZ+ZNoZmxECt2LQKmp1Q1jQORrPu56KeGctCEqlTBhiHaG+dUn7yCOWFkzJGvSxbOulIAaAS'
    b'7X4Ona1s4TkGX/YYUIc8xCBc7O8BKBu5yEuRj5h1CBz7u4Aop8wpI5dywBbTCOB3rvHZHECs9la6vZ2SYa0AQOBWlxOA+yzpSHop'
    b'ScOfB9QIBwbm/djHyr484H15sA2hL9/xOgmdrRfca23n/fQOulmVgLkaIUlp0e129VlkFmXxGO0RIfr4RtoFfmf1iXIcVJQTpgW5'
    b'hX74qpPebu4WSZ1J285J8dU5KT6xM2g552n28Q/aYiA+OuNQEUZ3HMq8aArNjBcqAFw3VPmL2qW0fJ198XtevP4Dg6Xg02Nb6cAQ'
    b'wGlPpCwXZxyK8FKtmsh6S8eSVMcZhigQQwAKXUBy5liOQnYmwd7LyKJkry+Pdufvyg4RRyKDY0iw4anEceGSPzKmRaxx4D9Fhpdb'
    b'Tsc+wGdz2TtocCrqvhz3aRJ+7hEpNDbcQktogQOE3ZTzR2r/5hQfmYiOWUF+hSxa0qgiSLMjqSBLtoP3PABITUqpSSUdkh/2BMKB'
    b'VIcfG+KZE/rlweSjoX+qoUkDQqzu5xNmU9PcavvlyNAjfjz2RNqZiofCRpFnQamrvUXo2IzkxWhX5YTkbW877+hxHM9hC6/PRvFY'
    b'juI9xif+wyg+XX/1VmLCqYOhH4m+hp4p6Z6DzXhbArG4Xh/sVGoQFkEztWb8kF+4A9CpJKxoVMPTG/HgGRS960Ic3BlVm9wmV5DT'
    b'a/yV6bUVazpYGhlBv519Mt/kWVM+Ys+bei3R5Q7eEw7OY089of0J85gycxqJttEn809DyVV3lCp+rvN87UzSKvppuleIWLwQn6jk'
    b'N37lkyAKY1OKbTyfgmHHl0IY9zkqRHhPhWREX7WPvuCske2s4rLHjLHFUHk0lOJb93uDrPwnyNZ9WOYeoz6yGnRxYZo9gpxUUoHS'
    b'PN1V8dCW448HLuO4MvANZYj72/V1YmHEn9ZdFxV0BeCMWHTY4X6vUKrcpkDoQ9tpts93scZUq2xqwcL4t1Lu4xhfkB0KXRRCvEcP'
    b'xbvcDlrOyrq9NFQIWRanonuk6toYVQU2fzdhI50cb+/Qnl2f/jjRvCDPU5aIeZZY9+OF9707bu2CG+14M7PdBWyw9XAzrM82rk/q'
    b'Use+GBWTD64uxzMax+kDNHij+KNNdPpp8mS++Hy+Ne4SPB08Cner3PBCt6AxMDPXmNz7iM6QpR+j4DyEP78Ab+WzK1KVDfNBS003'
    b'HHrqh6X4cl+CfnPRVWtfjXeSdQOBh6e7M73njAZzjM3cje3+rINx5l2WLda0PZjhseU2Y4iQwJtMPfQLOm2sHeu3YFAYlCRmj4rH'
    b'vKs77Rzdixytv9URtkLK1tdSOg2rzg4/CLEbIlyvaJ8WMd8qYgMrCSfHUAtGdCB1qtq/EeJ9ygPbhRJ0KT0QLQaZBRS+AMhSLXtj'
    b'LYKtiamVLnW78aMZQ89wnkKsEiFFGP7dgtUjS/5Lt8DDRxx+PI1Z5NxQRpsW1J9fMpqDxUVJlY/rfvZvLX7M/3nID5XPpqsvjuGm'
    b'Syr9MtN8c+fazrh+W74ciqKYX/HwtG1e8fwfUEsDBBQAAAAIAAAAIVw+o9K1+gMAAG4JAAAMAAAAcGFpci1tYXAuY3NzfVXbjoM2'
    b'EH3fr0CKIiXtOuK6EKNKlfoZVR8MHoi7gJFtkmxR/r1jLgkhaR9CsBmP53LOmUPLhCINmItU305PSAWFIaL5ppssO7KiSAlRojxN'
    b'e3EMMe7lspKKboAXIa4ugpsT9Vx3mwotK2aEbOj4BrePw3DDCRgXTamdngvdVuyHlkrw1D6Igbq1tgTddnWjaeBtnSDBn7dNa6ZK'
    b'0VDXcZ1je00NXA1hlSgbmkNjQKWFbAzR4h+gXoAGw/ICNmT6FblpBQatiG5ZjvfTg+tFUL9EhZ8bWgilDclPouJOP6Z4Zmr3qMn+'
    b'9u5Yxd6fupdtP1+XAZq0UouhQgpsqc6QnsZoc1blOy9pr86vzuhhOKTkRe9/CaL2uk9r0ZDJ2nddzLZm13kjsCapPIMqKnmhJ8E5'
    b'NGnG8u9Sya7hVGHQrCKl/cfS7aCqRKvBYcaJ3K39fW68CN0cA/fTKNZgdgoNnSjZ7tNMKo51NLKlHoaI3RXc2XiZfwzYMj99Lhc5'
    b'sgwNOwOpaDQY6i6xMsVt32cHwEtw+kJUFW1kA6k2Sn4DmQ4dgigd4hp9S9tS8+McfP25NLQbU6MGtIxORwu6YWHiA5++i5qVsDII'
    b'I54U/txpYZx+uoge4nm7FlrPJwhn+sSUQkgHh8gJ07t5EC7zmt7q9sS00A+v3nOW/iG4PZu+pIL1QUhTrmRL8GouLztLD0S/s0nC'
    b'L4/n+7cultn+n4/Az2Ke3FErO5PLGj7HVask73LzrsdDbwqpajq8WUrviIWVfcwIWqIngDD/imZoWVx2mn7NJEYOCIb/TVeDEjk1'
    b'LOsqpuxar2Jz+gXON27m+b6bzkJTVHBNB8kgAqVGz8Lxd6eNKH5QdXDZmHm7ZC2NMYaWcUtyG4/jeXNQD6GpRAMz9yw01yEJpx87'
    b'amk52dnX52yxMkuO5p2ylPvDyghaXqfeDPJnlWH5fb5wQMa9EFarqBcdom36VsLm+ycJj45hGB+f6DC5Gj0l4drTQ9ZWrvw4ymN3'
    b'VYaD0ANb4C6OmyzICj4z6dUM6/aClOeyPMq1UKlltax2zHHc8TqkY8s9NzayjU2mxlLRnBBlZtll/6XL/vN4cd0UI9OYVCvFAJ4l'
    b'DD3PY34+z0ru8hwgvaCiwDCNAMO8KNauAv3Toh4XYIvxm1Ed/PXMPHqyGr/aK2TeaXIWWmTVig1e4WdhuOoVixkAn2IbYlqjzULe'
    b'2cR+nHEeJLeP32vA8bGzA2eCdYIDaN8/T8T+uXy3FUsXXy2jLNXCBdWilxNi4lD44FB4N3pI0aKjx2emendrHE79Yn568YKX4+j1'
    b'/2P0oo/97V4BbE0BShMFeDlwUstpmtvlXA8rsv1iVg2IvH38C1BLAwQUAAAACAAAACFcfi0NwxYFAADqDQAACwAAAHBhaXItbWFw'
    b'LmpznVfNbttGEL7nKRZEC5A1Rcl23bg2FCMxjF4SI4h7MQwBXpMrcmGKS3BXkgVDQC4F0hS59JyiPQRo0UuLokh97uPE9jt0Zrmk'
    b'VpQsG/XBpHa++dmZb2aXruuR7hNy+YgQZygZkargoXJ24XcoMqmIHMWHR6RLnESpfKfdHo/HwXgzEEXc3uh0Om2QAxrg/WEWKi4y'
    b'UrAsYoWbCKl8khciGoZK+kSylIWKRfXac3rGUp+I7EhLPB1E5TYuaJ6A20iEwwHLVBAWjCp2kDL85ToRHznerlbQ0CBMqZSHdMAw'
    b'1pzyopUxNRbFuWOjpJqkLJBMvSxEzgo1cZ1WS6MLMZbOLN4gZVmsEuOijClhNOJZLB8WVoVeElklMqH1RUHc0kWKOSGiT06c2+/e'
    b'3bz9cPv2ilz//tv1uysIzrn54cPNL+/J9cc31z9/T+D19sc3ev2nv6//uLr59XWF7VXZrGJXXKVsReAyp1kVOSnRgWIXal9kCgCg'
    b'qUOrAPXmaJ5DuV2tYNSnVsrOWPSwbAFwSaJg1bErECa0UHcaPDxyNVshIcjKqnaogyV/qoDbZ0PFXGfE2fiZuMDUdUiHrAOR9b9V'
    b'OnnBJCtG7KnMga2vKHAd9TORsVVqtOC0lfAoYhnCVTGcwfWeOHTLxbfiGLbFsRVdTtZIsOWRdpOM5AsdpK0secRQM+EKdfGxRzYe'
    b'd8gOebw5h8ypSpC5GRuTFzR3TQx111J4jCCXLo9m3LGYeXLOJj5JecZkDwmq7c2QpBQFoHFAw8RFMUaEz7Kwz7lUgRJxnGIysbps'
    b'kCdUcmw7ME66XchA5NUknFpsqsOEYDJIvwvt6hPu6wQ0uZ6yPpIERdqogx50hsgzIVJGM1Q/QXmv9laqXiDRUX2PrG9tQRa3v9wC'
    b'JwrqemxMHrtgyvPJBAtmaufyhp1y+/fzFHGzttPJmqdPBKGfviCfXV5M4V8ZyJTsw7sJc3Mdi/3V1x1L7tvibRRvb6B4ApItoDq+'
    b'na7yqguGnss6RTGbWSxrh7NBCxwwXy7xAY1ZuYbOSi6agcfVDDfgYHu1/xGUWIDjfh9eTJe1ZEiBY3ELjihxzmZZK7vODCI0VksK'
    b'poZFph3Yo6luq4qshk1eRViJ4eBiwOG4OmlyDvgE9V9YhVnW86xxZiLS4XkLk16zUw96TDQo95a2HWYRUTg3fNKnqWQ9u+uMMUXV'
    b'8IHnEv6V+LmBW5ZaDFUoBlhtu3vmq24wzcJXy1btNYRLXXGY5NPThQjK81iJfK652uudNedzZ7exy0jcPftdh2NRyvPzvmMOizfM'
    b'VhlDjmWxnTJtuXEkmm1++uv1zcf3erNwCptfdvDgq6E5oyBPFVyWCqRePZzMaNLpx3yY+b/mfPrTNmxyaHgG2TH7N9vzdm0aluCl'
    b'w3V5P/D6YmiNNcFXpg26VwnrHqHxgZrk+kg30nnh4qFvwmngbKZYY7dBFYNdPIHx9EYO+uQIBFlsulunuLqZet69ZnR+nfkrrDHl'
    b'rTnk33/I7NrmrGmJ3KsIsmPRw6BnFzeDHi1HNzOK161u+R7fFWVTZxkB5zYwj6dRdDACMJ7bLAOOOgMBXwiwwgrHd73uk/rKYPQf'
    b'ZgAoPmINA3dVYNFEH5gn/6f7s3TYjPzhjsOUh+eldvXFsuDYajdtproQm+eiV/vTxChWN2sfrVWfEvApFRQsT2nI9hOeRvCJ5Wot'
    b'DcAuHkNPQDSvvtl8CT0EF7zuZfkdNt19NPXwtvcfUEsDBBQAAAAIAAAAIVwCFuRNOh8AAAlPAAANAAAAcHJvZHVjdGlvbi5qc418'
    b'W5Mbx3Xwu37FaFjOAsTs7Nxw212AJTmSrYpoq0w9JEGhVIOZxmLMAQaaGewCYlhFW7SLtuyy5IgW5ZAKVZFjOVHVx1jUJfXpKT8l'
    b'jwvsf8g5p7vnBiylKomY6e5z+vTpc++ePbiqbH7+2ebLh/Tz6OnFz54qm3cebj54ouPvxQcPlM3jhxe/v7d59EC5eO8htCmbew83'
    b'dx+u//wbHLH++YP1v3+2efDJ5oN3lfWfP9p8+UTZ3H188faji/sP1+98oitXD56r1epKr6/cek5R1EXClCSNAy9Vj56DBi+aJaky'
    b'n7gJS5SeMlDPv7538eC+sn7nPy8+eqBqirr58i+bx3fxaf32r86f/IzavvoUiFaHRxkGfxG7aRDNEEfTMDSl1ZT/NJtGYWDozsRM'
    b'mz+8BysjxF/eW//rr4roxsxNFzH7O7biY19045iFb7zOpnMWU9cbJkJed5dvvDL7KfNw7jdei1mSQN92z405Yz42f3/lheyN14Mp'
    b'2zHdq+6IhXzC9ZMn63+FzXjw6fp3tPjNFw/Xv7mTbdf9++vHf9rR/svfyvHFDT1/crc43TTyWfgjd0qMuKX46aGinv/1yebxfdzP'
    b'z54CfDyGtvVHD9e//eTid5+tH9/b/PqTi19/DT3TcA5d1199TVVu5yiTeRikOcrYnfnRFFG88ykKzEd3QYIAOFklKZvCTnk45ed3'
    b'L375BbamuHnjgPnQuvn6i4sP3y8hD6bzHPWUuTMYdvG7X51/9fj8ye+RJOYH1Lj55L3N/Q95Yxoztr2uMJgxN8ahIKUP7l/88Tfn'
    b'X92hyWC2gwPlNTd2w5CFyjyOxOYpNxmbJwo7ZfFKWcyCVIHFKemEwRTuKQOMJ8DR0MdfGI0dCVCr+LF7hm1zFDkd0I8XM44Qe667'
    b'3gRoAdVAvcgUgc8KC60ttZX2FinOoOU0lo3VVb1laFbX2V9e1S2njQ2Osf/WVb1r0t5mOKJgliKvvCiK/QQx8Cd96s5rc3wX09R0'
    b'XZ/XqXnW68/0NHo5WDK/Ztbr+k8BS03V1OxRUevFWcauxzeE2hRlBBp8OFCvmIZl2zYAXjFGZtOiJ7MDbQ4+2d2m0XLUoSagToMo'
    b'ZCnC2U3bdDo4xjJNZrdotGG17DE+dY2OOermcCBFLCQw07GbbZrEs7r2iBC0bMeh6dqs67heDpYyl6AsCwbQWNOxRnwymLTrWATl'
    b'jDzPzaF8N75JS2vBMkwaa5iuRcSalmxzzKbTKpIYnMz4bI7RdtsuUWY73SZnybjZaRk0W5fZDOAI7DZncSYp8yhc1fjuaco4CENS'
    b'lugm05SzwE8nPbOe7UDMwIbMlL1jBDohYBSEnrrX4E8CUb2xpxIu7MFffOdYsYU/5W37fCLooQfoOOjvcTJvl4k9C2ImifWiMIo1'
    b'QaPGlqAqPVW9hFhUyu9A7SyasSKlNMezCFX2GjRzY+8ykkfRkiuadqb52kQD08TiwA1zQrm0D9JoriWBzzQ28zXmn7AhyD7pwEDC'
    b'DDXl73vLxpn2D71Vw9f+sfdWY3JUXi5t52CAM/7jUBv8ffb7D/S7pN+hhpPhHPWGAFckZHkk/31LYHgLIDmJO0HlpFVQWj6AyoXV'
    b'dzIqXYwYcAoHIbfiSzk1d0GhU7aLOzFYw17NTTXQ3nnSswyybi/EsbvSx3E0rd0K2ewknRxS/22t9oYW1Hv9W9lK+AxuL7h63U0n'
    b'+muvXLUOaOxRNkQwegCzrBoxH+dFSc2ta2/J9wTMmVsfSqDbdfkE9v91tN7ARAUEBxabKCOWnjHGzXp6FkFnOIkWtERhaKMxdQqb'
    b'ynzFC2JvEbqxknAHoj9XJh/5UFvWtRF/gmkyCvgQL46SpDeHpQvpS5Zashr2Smb7SCwVfcHVZNlIVke3y2jCqOfqwcxnyx+Pa64e'
    b'M3/hsVptrr0JXKU5avP6MX94s35tfvhmvULIJPgOGPq7MRRFfqQJsRgYw+zRHtYbXDbdQRgNtZH4dxIMNRf/zYeaZahst8nikGjD'
    b'3urNJu2x3oHhA5LUSmsRi6Z3xPRu1mqVprnEYISpsBjJxPXBDl0ZGV7Tt9Qtk+EtNa+wadyfH1XtHwpLyBRvSRZtiVbLW9HzCp/j'
    b'nmrqrdxe06TPsMEeRC/RQpKYLrV0paVBGjJhkd0Q3FJPTVI3Ti8jGXS3TLSmADd7HLTXU+FFvZYuG85hutx3tlZ0onihC/KrhrN9'
    b'dzaLUgrM1f7xHJRP8Xvqdb5Qha9ReTV7raWrRhsMvvJDMNwzv+yXMmsfzV0vSIFHeqtTcg0H/e/ATUtv5tyUOAEyBYVXCCwlMIJK'
    b'CQq7YCXeJIqxkfgA7X3oR8429o4PcEj/+OCkvCvSIsbg1wZ7x8lpkTVTHgCqEAOxsxcjmNpQDKXTtRS7awCpEBj11GB6oiou2M/9'
    b'EHODnrr+5/+CHEiE+5u7/wUxLAT8ehb/P3y8fudfIBmDFA0ytQebP99Z/+kbZfNv32w++sXF/Qfnnz9W1u+9q4gsiycJcjhhg7wt'
    b'y/nuKpv//+n6r49xzB+erj+Gng+/Pn965/yvdwBSgbzj/GvI9x7e3fz3A0oAP3+6fvsX63fuYeYHG+6zcdI/BmaDC1ACn5Y9ccNI'
    b'RUbvt4zvEZv32/ggnLdl4cuEBSeTFN4ceAMM7AfuIkkgxn8xXIBZTf2/ZacBiVVPtXH3Dvgk/WMe3/8gdv2AzVI5aQwqwfZPoBWw'
    b'JeBeFfxnn7YfNNjtdiEeQzzUF43HCYPZwXSo5YFt2+2y8dZAszKsNWY+GxFdZXr6x/jghlX6xiHEOvsnYXS2kz6zDcGlJybJxb9t'
    b'fSslRhtC1VEV0iDSyqRAA23Xnoxf945ZGAbzhGuT0+xwVbIg2lVibLFQSqEFonypUYs4rF0praeOlkq4WnCvN0AZACP1Kydx4FMu'
    b'xUNlhXZJwWyDHGogs2cNtWY6x1wKR/tB4k3c+AQLCSQDCXew4yiugfEG2dq3jaPlca/dgZ9Gz+rUuQ7q80UyqWU+Yx88g0EBkElP'
    b'Q8o4nBZwWtNbTW0v5zTkBXvSs8lpVj1AcLQ67pn4A9M4u6YBUsCE4jTtjkVP33EabjuIJT1AYxqaaXU09Gz0K5+dtgYpDD3bhpk/'
    b'245mmm16bhrd/NnG8QY9tzpO9ty2AdZo8ueWLZ7FvlVXRURp2WbnylVXtVZxPZZJggGKmYsG6n8dlinFTPlWlKbermvFUVd8f9we'
    b'Q15oaXu5PeVCtJ9AtDYv7ZZSE3YYI7UB4cAwhD/Y8qEpH9ryoTscgoPc7cx5BFZgzHdx5HbuyK90PR8rQpl/g2yZ8uZKLmPqaJb2'
    b'6ke3pQa9PokZU2I3SCDSnEaLWUo1BhdCVVmWwGIEdM4D5rG9BByzx4JTHAVrOWWrKNar24ppkAPsNDWr09W6Ldh/TcW0V4UoFfps'
    b'wwB1gW6zC/8adrW/Kfsty9S6jtaVvQWd4Yxc0iY0m7bWalvA37xnRT1mV2t2h/UqcRiHwJwtraPZLU2l9D/DXl1IF3VFc2BBQFaz'
    b'o20B5JaiadhgKVqdFhoK09ptKExba5pkKFodfEINbpodqzNC4bR3kCFAnS5wrKU1bdK2jnhG8HZnNPa6CG4J2eajcQILR8Ma+DOO'
    b'7rqs5Y/56HpmS388ZxhexymYzilwOxFWM5mLutWbC7ZAUYHmGPrcGUiIEkxdsJxT5mKhcoo+yF/EhRLWTtlo2V3OBQ252XI0FSsp'
    b'YvOxs2Vd2gnCBFyADTEdrWVsb8Y221p2E1llGh3kBLy0mvSCrOj4zB23QfV1p557qmJclXjuDGMzkfYSAWD0jC4ha3FkhRe+O3yU'
    b'2B2n41uMCkgt5tuspVKysEfxXc7/1wOmjMCdoVrNsGg3xuIZaeE0OhWVP0giYV8i2prMi3lY8fDZbj0E34C8Rqa1QUu6SJdkmVBG'
    b'kiT0AC1YgdbUVF5GK/S3zZ39W+rIlc5qAkBZ6Sjft4EIB1R1pTk2cjyno9KNJqHYv721BOCAt3K6Hfhfg6XhukqEO+i8WppN6ttq'
    b'a53mMxBWNj2EnB12nTOgDZvZ1WwyUy1Ta3cqDGyCaXA0B82V1jRQCHJCnitlljS0pTlt9Knw3DZKzxBciRerVX6BUShJnuOajKHm'
    b'5uLKeQd21gEnDdPjLu+yUKUdAtVql8zlW9TutLTulrmEDBWpwMyt4qMKArwldSRogvdNreNUeAaG/bvyDIWF3ASyA17aTvnF4SbU'
    b'M9zmmGxg8xJV9txTCCRQmTPUlmaBtTEIGdh4IMQRz00UGPGMwsPtBWu7/hjstLOtv9npDKhrCmECKq6reIvUPXNXqNkxC2FNkLO6'
    b'kJCEAaTWSuLF7IxGThgWtpS3IPFMduqxZaMQgopYaB+BBc2yS4UOkySlK/671EnZTfBR7Ta6qNZuDwV70m5xD9UtPFldbjOdbtP1'
    b'kNFG8zKPTBpsN3d5Xtui7bQ0sMT2t+o46J4F/6Nck8nPpIjLPfZZXUv2G5mz4L3Qg1aF92aepBQS41Yse4PhEYV2yKFZzziaQRzu'
    b'wE+jkcVsbm92AG1XraxaaBpHBM3JHXS6jdlV8KlArdno6M1StbBt502iYCijsMutEEpHJq40FXrv9mjMTGR/q1mRwuoudMCKIK/B'
    b'bltgxS0H/m8bOyzzUls27IzJaHkrJv5SGmMGqymolIUuEGwkqZHREc8Uo1hsjFG2va06L7sew0rnJJrPWaxxLSHMymmQBCOIg9MJ'
    b'RNEnE3J8EUYqcTDVC9sIoSsEuIMBZhq4ZDKrJqyo9NI25YvRlC9DTQF3exNhQccgzOuiwJt2+bkpny35vJ3NoHwLHB2KefE/MxdZ'
    b'HkIQpVgb5A9gyHD67JeHaJbj2Pxkp+t6FoR2mUkrIrElEkMAGxkyRGL6lufQYVKn2R27TJJAMPwcrWvTYdfI8xiPCJ3KRMApcH3I'
    b'KVo9OIjSC0iWeIFh4oUyUrPpYUaKkS1MDSsxq4YoADULjs3OUQBKJnRs2YPIrlELvtesX21rq57tNEhjKMGvBQfQ3DmqOicK5iEU'
    b'CL5n93o94xqe03ntka8ewuyQlXbaKMZZxvNyHM3SfSrKexOsEKTuTZYoTFTbUxAsBUbwGMuPzoCumLnTy7MdwSgbSACnIfw52E0w'
    b'bxh7O6AFkKvTcxM1wuYxOT5DmEjPDkYWDh9jY/DbEc9NSjyE97dMGwIAOuTruK1RB5m6FWBADAURUYcQQahrg5mVE3T4c9OATQQ6'
    b'uFp2XM/1yskA3wtiRE8ZDAzNoIpDS9sH04173YUWTh4YVexCH4m1iG8xFohS7UNTGruzBARh2lPpEQPb2j5wYN/qOvXMnOB4XG2b'
    b'ddBygNMtNjNzTAYFKecm5ZKARBaxTWA35gIOhrJt1H+1VOdEzrpOt+23cnWTsDbEBhYGHrAbDqWB4moJqU+3642NbaCW0+WxN0zW'
    b'wcN2ACrWOvl5rd/x/W1YTDtbmOBBeIJBLLh7XkdVsHz6y485rGf4nV1GWj0+SE5P+vKMXR6e0AB+/s67bueXOHj9GHa8dJ3g6Dm8'
    b'yYD6SsUBTfHSJYyZLfDs2IV455SfzYUJ0zBBWWFCkjWkwRSCGj78SOChyznQtm9Cf4TZZk8xAFfIYrpmAM8zkAw3/D5OyBuCJFmw'
    b'wnvMvOiUxaCu2VRjdxGm8jWbK4r4BZgBWPkBmnpvEScRkgRirRhDjir2syVNggSCtxUOgE5IqwJ+LwHfiPKX8BRPEDF1gxlfr5Hf'
    b'LjlhSEbCQrAnOFOfc06H9Dle3RDNNdlfzwHnC7qoIXs05dQNF4zfdUKsOYyO5wPfByPFiCE07khcOsmObhLY83l2H2QqmOdH3gLT'
    b'dB0QvhRSxv7i6hW/ps7jyF8Q5D4WmaXkBGOl9jwH/qd/Eivx3RQYkepgFv1VXQjXUT5NeQBMCkq+YGpxRAApbvzD16+/Cr17x35w'
    b'WrASWMfFan+pMUndE6YqiHmf9qGnBn7Ido/bh2haoOgfJ3N3VkoC5vz8qHjmofzPV8pPfmArP/kh6A2M7x9PLDFAWT/6ZvPo6+MD'
    b'aDk+IIxbM6aLRJ6wiLf+cQCjAzE7UZ0N7XPllzNxnPTvniLPIqU2Nra4QwtMyqc4gtLzz7/YPMa7bp+ef35XRWziJhxdyanN3Cno'
    b'SUACtVcljM2xthjgOZQgfa+BAGhYic69emY4sK1MbpVIEOgU+IF8GC3SFA/8V3PgDn9RCyPnYMvdeKVmpAhQwTla5STwfTbrcSnq'
    b'/+8fvhQkKedP7qx/9yFdMfzoveMDjv2SKSV+sFlY8nchqPT7m4+fbP77gbL56lM8zMI9+U44IDRlRSxP7wHsxYfv5+A7N3Xv2OVh'
    b'R7Z6MPSg9QIxvHjRlInTx6qYwYJZKAV7YvcvfvFbfodOWf/Hp+vffq1sHtzbfP0xyKldlTr25k6RK+OHNYEBLa0R3vv/e+d9MXye'
    b'b9ECctlZ2t/89T/F2V52dvcJbMN8S0PAwoJOcstaVMv+5ouH5199o/ALk4Dr3c29B5LIBFxAKIXx4jfvomjDHJtP7sAI3scJw3PQ'
    b'jLQJuLjyEahldZRm99ITUHnh8YPPNnf/X+F66uadT+AlY+6XD9eP/yQohCWQd93JRw/tG4uzZRKlm7cfbX7+ROGr47SPMprJCfYN'
    b'EJ4CRgkpWSM2dwuYu80S9C6q6IrmfjAbR2pFOqinX2J6QXJSPA5I+hWOH5Ac75BvcUOlJFaun3CJ5bxdf35XgaXAbp4/+T2X1goD'
    b'Jy44B7Qde43SRdaCFcN7PHtFNhWMVZVD5B0z40byPKrwAG9h5uZPsuK0HLpCjlo5XDetlmLZ6i4jlV9OMBXLmJiWUzR6eLmRnOyB'
    b'HChFAWeRlByUxGyH/YVuzu9nWGKhdQXDIXROiCRo1PrjR7nVkN2t8ycPn2UupDZnpIuGHUIxL4DhYWsY0aXmfuVGOIjFR59t8Kb3'
    b'g/Wv3xf3xjcfyfN/Cnvf/ply/sVn50/ubj54FweVtAOvH6w/xgsKmiIM+8W/yJH8dvbWSGXzxyebu4/FZfSL+38Rs5EVKxIeBtOg'
    b'YB3pVeF73sfB4qIGhmnqoOLLhmpdd33/pVMwmq8CmxjEPjXVCwPvpqop/Da7DJ2vQZC+SPAe7yG11WRwX8YMXuzZWAM0QtDFdoKT'
    b'A3s2AhoigLOgcXs41WeCMEhXqLcnLFvQLQodM0jOqrpc3VF2Te4MYuzobAfmOcQ5EyzDaxxI5CulEDeN5nj3Pc7CXJyTJx3P93hI'
    b'X4dNZG6MwzCtok4xdTU7KSMnBmSIC1OJZKuc6xwV8pqjPK85KuQ1R9W85qiS18hcrZLbHFVym3LKclRKWY6qCc7RdpqCiSKIR20X'
    b'QxlPK5ZpbQb/FLnKk4C6TCt2ZQfPI4weL2b5yzyYk6UrZwniWiIJDK7jeUwqAQZ+CJz2roAL2yWmvFO2CJw8L4UO/p7lpi9CDsjc'
    b'GS1I560F6gUR+dW1asqY3WDktOmBn+jjKH4JAvRaLfA1Hk8T1OBHi+kIJEQOncMmDoJhfchz8lswWgH3kE4OKwOpEUfezu875qln'
    b'4eMRcoE32QqnFIoDacsbN1760Y0f/0QXA4E+6HoFr1nWxjhyrBMI8A1+8xkg8iyYBIoDhvj1Q/Y1x0DSx/sKO8RbLsEkowZEVpPf'
    b'WmS4oGEBpqmETbTVGyoGkmi4IR9TG7X8KxACp9cMkN4AZPPl+/jxTpVxxU1ayl0COvcGu7z+cE97BkMHgGJ4TaePNWB2Va1ebHVH'
    b'CU/FSQ4K/Md3KR86v45MG2FkCMqGmfwKGmZuLwGjQH0sdZeLrWjtI6YK+wUK/Gbn0VN0hODVNo/uVD7A4nf01AZ9vzTg6IbATHTD'
    b'5CPp4h65SciyFAPCgaIv5s6Zu1bMwn79JxzPo3T8lqvqT/PtEWZV3GtUIK5j3IwIhf2bv5GmNXcW23ZqEp3dwES48r0LJcfANGKq'
    b'npUNxGz0khUnpL3mv8Bf8L28pgCu90ZKd6mpbzd0Zv7lUEH0rsFk5vOhZM7rxXJIqTb0QhgWtQlScxSITJyxQabx0mhhm07BCmpL'
    b'tiiUtACXJTI2XJmqFuWoMK7OsQC9L6RAJ2SyrKZSaCuhQaRwCLCTbxuNB/cC7uoyELnPpcoyZV5o9iUTcc+RkH6PNmHz6BsUsMf3'
    b'N3++gyRz90cdhRBQFRESj5pUHA59mz8+xc/7cKGixipcXtlEUSEGlIRIKRHnpaEUoB1xnPQ1YamClZOxd3nZ4hcfy7JFcX17uIp8'
    b'7c+Az8se/P4s6i8vgCCO7wRYqpfsjFizwFAWN6QsHRu4SyKu6WWRxM6otAD7PN87jAcEk7aVWUQjMtDKVbsQY4DBL4cQ5f0kutDm'
    b'CQ2j96wsXhrK47HCWN6we3DC3sSRfNkgZFfURmkGfe76N/Due83WVEOtF8SuGHfreamnnhkFUe4BJol47ppS40/62A1oOvwlUZ6D'
    b'ZnPsVBvaRSqv1wxV7XJ0L7/wyquE7rUXbtzg6CAdVneuXChwCZ9aqtOA88ATHDe9geUdORfVetCRgwfn1ZrKuCzmmQDFkyj0iY6d'
    b'pSRJGR5IEPAPeaSbScYuT1+xjFypTzMuX9MBGfnzYvCSBwWlagFGBacQcFKgjfLP4zaw5y9DRA3G7rQObBHB3Gn2vaNVr8Pzq5EH'
    b'oiXERb0Z7f/dT7Z4nvktBh5g5qEwiGieIj06PYgziutgbCEzSDLVkOARuG9I9nw6d+CYdH5RtlahuAIYRmcAQ0es02CG11Alqjoe'
    b'hZxMsl53WeqVaPCQRdxXKyQspTmy70cz0qiOc6opPy3tlND0bRaDZdgxhzzTAn8mPo/Ip8RMwGrUWvvZlDz0avy0ftXKvjCRo1fE'
    b'dVhrn/hxTbGM/drpPt42v2q2D2rYR2+weaZZhfamPn0bK+kDNeFKdh0IK5KN1njrwzKAbixBW9TGqvC5bKMG7fhpzHUV8U10k3vu'
    b'jO23S+FjLr2l+tFwr17x5r6q8d3Iv8Hd6aCB79NkywsKyRyWjoakuHIG41YRcOWESuWeB0s7f3mqFAqBFGqef/6NLLdu/vAeGBkM'
    b'XHkEuX43iyCPBGYKc7BMgDWDGtZm2HSerjAqEQ5CyEN1OI9UShCFcTEDB+Wx70+C0AfLh9K+pYplo4JwxRM1L8Y7XOJQDZgdnBaS'
    b'EhhbCtB4bZQMq6o0wFRnVhq/d5B2n+r+aPpLeOgzIcQhLOYrfwvyAyrjbxmVZ5BHdVK8RwUWBcxo+oyhI7puhTnqs/BBhJHTCXNX'
    b'RSD3nbE+2/KcElBQUwGOL/FhEoqIq04oRErmODFPs4clVrrzOZv5NSBXEzNrNCoTJhomdWRHJrLtm0oJCT+P2IonsXWIXBWnrknB'
    b'8CchOLXalq0Xe3qKKUcN4iNNcUGxkx3OjmLr3dv0oxs1dZKm88ODg7OzM/3M1qP45MAyDAMrzRjpuCfZVhS+dRjcZCuNXOMQL5b9'
    b'eISXZXRAGAcsqXFC6jBx2d4gkIyy+Fl29XtFFgrWlm/k4dda6DCQr7i+pqXsK05LuZq7KlPL/JKh8aCjnGNQgbYnkO2IOoqD+XX3'
    b'njLQDU3HL1VI5UPYgLDXB8ZgMTKdqNot/1C9boNECaw0AoKdiWVZqsY/tThUr1ht23HwjwAUP75QD/VOVt6hCXlVaBd6In4Lbdfr'
    b'jPHSTwWtmTX4bgKCFbsr9VC1FUe9XWZJ5oil0HFHPKfTlEET/WXWI/xlUL/q2JpY7VwEd8PM/teEN5HGf2tZ4mN8WBofeSgA6C9H'
    b'9PrznX8WIl9xx/VGzFU1/MjlkIe+W6vX29kyM+qzgHBe+uJb/GmXiGQL6ePf2AB13lJQNgiGeInOWxXezaEWHwbgjivc2Tev2Xrr'
    b'0NJbnMA5Galr6pXxeOR06PpZq8VaY1e9XQm7pAEnIugFaIBBvKNox3poNuf6jAfU5Uha7ofEDQuT9ozwAL7ChkBv1dejFdrl9whq'
    b'h60rTr4s1oaXeO8Okzx8MGWiJlV/Wb6EtOxTKrk81g3DBJO+hMDnpeUcNneWBm4I4Q+Y92UWDdk7CPEmUZSw1/h2VCxuip/y8WI5'
    b'Zp4wU6HI/j3FofqxDfOaMI1R1I+TOFrMZQ1vwPEMZdHumkQMMeA+fyzrFtb5BCghKv0NlcSdzmnHccCAl+jFsEYDqCqUB0tw4FwA'
    b'aLswKSVxwBGD6y+DUS5YgnwtZujdasVSuob45VkI5rONhqid8zOLRk/mNhwhyXe2meIMAgI+/zAjQxa4RQO90DQat+aHAhO94KWt'
    b'IDwsINeU2SFPtoVHkE5xMUsmwTgVWWYhAC3HnxDCt+oZ0DwqHVTwsltBHGC5vJBVOJfhLCiLG54c0B9aKh0zPZ8JWPFYp9/jaTc/'
    b'wbmmdEBg7Hp+vCCPcigb2Hn+Iy6Fi+qksaP46U2YvwBqfBa6q8sPqAq31eYsJuXFVGgWncE6GgpBlw/CwHvLc7JaKbConpRlPJCV'
    b'LyzwiAIuPG6d+t3Kz/3KMXqhCokGlt9WkuaVEr+yqh8VN+MoO8iSheRbfNW4scU6UjZZzjrx970GND774wwaZ+mOGhUdxRZ3P1+t'
    b'PL2qrBqbskp2qXSVlY7zlDDjwrFRLy1xd00sW0d+uIcE7FzU1vlftfrGj5sLS9tJdRFNFnqZRvFW5P62nGXl8Fw4t09OK8sr05cd'
    b'ZO+kkfgvFLtIbeXE9NsOXkuHrvmu7CIsN6mv8uuyt/JDUzBat+s49v8AUEsDBBQAAAAIAAAAIVzM6gzCNBMAAJpDAAAKAAAAc3R5'
    b'bGVzLmNzc6VbW6/juJF+71+hbaOB44bl0V2yjVlkNwssgsUEQfKSxWAeKImylWNLXkk+l2n4v28VLxJJ0cc+CQY9x6Ypslis+uqq'
    b'bde2g/Pji+MU7bHt3L440BPdOiXpnncw6rpncqbd1ll4sZf5vhxr6BHHct/3Sz7WkbqnJQzCEAk2fPBYN7DYIohCP4r40Oky8Glp'
    b'EIcJH6ubZxihVRVXFR/pL/lwxEdJmIeFmFbWJxjJyIbkgpDinTQwlCQ0qQgfeqnbIx1gMId5crmq7nCxqsqjTNC77yg1nz21Tbt1'
    b'vv7pP39x/nKkb84v8P3ryvn6R9IXpKyJHPhj2/TtkfQrB5/oz6SgYtHLMNCu3zrFkZzOT0FwfltF6+DldZUm57clTqraBqiLYs/x'
    b'Yegnfx07f2rgodXXP7dD6/yNNL3zP3/9uvr6CznuL43z3+1wqAv4/h/n85E6f/svMeL8mQIpPUx3e9rV7KDsDrfOC+meGFPZhjkp'
    b'nvdde2lK+Qu70pEYt39vhgPtayC7aRs4yfXLd+dH3r65ff173ey3eduVtHNh5Polb8t358eJdPu62Xo751Q37mtdDodtkHnnt526'
    b'XYc8OwKn4S9thid6PNbnnjpkcHzvm+Otun1OnuJoFUWrjb9a+9FyNXRwojPpYD4w6dsSSHI7eqZkWKnEAyHA6rZZ9fRIi2FVN+cL'
    b'yDFjbt0cgCGDOYU4P4b2UhxcUgx122xPpKnPlyPBLzvHfaX5cz24Azm7h3p/OMK/weUMVWiSizo/+E9ir51TXLoevp/bGi9TTtuW'
    b'dU/yIy0FEeN3eJ4/0LSDS47H9pWWuxYEqR7et+sou34h5hYDfRvckhZtx0je4l1dv2yrtrj0IPV9Des6P9rLwJQOJM8BGa1Lceeo'
    b'Kct/q0/nthtIM+zEPLetqh7UJTzD3f56qMuSNr85P4DM85G8sz2mh65fDv7qEKwO4eq8qur9paOTKEw/Oj9eQWDcvKPkeftM6RkP'
    b'CJRuOQ9q5J4iJYuoCJM02/HTvh7qAY617uHPgZISBVFIHzD0tPXHcy0CL9gAgqgCh/KUrnxv5Wer9SZZioXqpgEFW1cdOQHFXFxB'
    b'cJ98QCDQ0IIciyffA5F0ncD5LjgmdHm5XO74GUGjGGvJZWjVhYEH8OOBosRskwiUQLKvAhDZERAleHagp35bUJSO3T8u/VBX7yBe'
    b'8BUkliGIm9PhFTBptyfnbZDghayRkbD583QjnAb31sr4rA93v2N8dNnCcIuvHTnvABZhChtDrXbXXhzT045jQP073XLQ8lNgCcBS'
    b'DKgVgFwsVTrq014yMMSTilOzz23+D7hewNphiwcjdbOr6iNsuQUEeAcEPdInf+nkHT7S0L5/8pZO3bzQbnhabyJtn37o2mbPFRpU'
    b'k7M29q7TjFz/MfU8IUGKvMOKJyCjIS8TAxXOgTxWW9iJDsWBcY4zIGPnT/H4GT++XIRYl/nwasXwuQVxQa3tKCLOC2X7ZfaLOpOy'
    b'xBvyHGSreipuFpfKnfk4RWVEnHo7Blh8P/a0s/aTXj3H9tC+oEaMA7+SriYuYBKC3M9nsqe/SfyZrIm2wpZUA8q+POjXr9MhSQ4q'
    b'CnZ+J5TW9SdRQeGsG8AcqU6eqsHK5fFTVG132jLZ+TuIi3qy8Wd2OoeSnqoEWk400jxb2V/umL07kLJ9Bb67CJ+oR84i8vOcRlEJ'
    b'a8O6LliMnq7WR7hCt0TXyVDM/NgWzzuuIcl0avwogAyt4aXfxt63WwfXSPGcDSMjyLOi2myADAFjCuhkycvhun6p6auLmFmj5twU'
    b'VNqUDwAQOiejIApvBsBgFaxDUIwQFQNI82MGU2yZt+G+duDKGymwXH6DGyJuoNXaC0ewkpLuecreMBHsimAI7sHvACVPMzZ5nCQb'
    b'NFbSdLlDe95GGlH8vCEcbhWy88YRem/sgsUO/tpPLYiaGDQmARrGQGCVsnjgM5TJEGU288VDy9rRjAEbXDxUF0fwNpaKbEvZyFyf'
    b'2pKCA5T3xkUyg6SIQzgKs2KO+e3h1ktD0hPjCrzMo/5G2086VbNVFdfLWDXSV1Un3kHM0EBMsCvj0WLUe5ygaFfoMyE3qeUAc+7A'
    b'kNHy56G7IGQKGjkFi9CLkjjTDu/HEPb4gsRFuakgRhFS3LVHk/MWFcJxF83EltkKvBu8c+mGOTyuUJc8kpweAevp0NWFK7zhdQ9S'
    b'eKTia9uN0wrAUYYifOBxnZ4iAe8R/dYEOfHuEWyRDU3iVPnK/cCnJtwq8us5AF/IqMDCKOFQv9YQZDUGEdpvxmVrboekWZWiyODR'
    b'ibyJz+h67vQAYmfa3luyLrjiqcrp6GjGXIQ5BoQ2NGnPaFtX8Af3Os99AF2YfX8TpCoL1YMLI4gmYpzw71LTBfYeaTVIh/r/LjV4'
    b'BSJoW5+7Gua8u/mAX8gejdr4sMLWeG5ZlatOhB2/g1fqmTw806igIfVp9SF6+J5Bu3SuNKLlIPeIXc5d/ScTYPi4iSlxnAZZPJMP'
    b'oEHhmB5gkYRmEF6KBUA98iDa6avyKVd1jXF7ZaUir5IKgtMFv2fwGPpBm3ELhqVjo+4Z5ICOEZOeE4jl4H4CcLL7jjELadc9xMuI'
    b'cizuXK1ZnqBfrQGuh4NbkK5ESWvLCx6ma1977hVDQAABJ/yqHQ6FhXRTPsP3vZLuVwswZ3EQOt43+EhAfoiTed+WnzGRmzmtmnvi'
    b'ZzNvjIVpmFkKPR6kiOc4dn86TrF4gBEnSl3WAIQbxlX3P+KdchDuLxrIzkxaf+gwDehZAqLpibqp2g/OloPtws05/f5kFvEsCPgb'
    b'hY2ZDg0ciqa0ySINwVHMdWwIQXWIVKS8LEhJ7hw+NoiHsNUS8Um0qcqAuQNn2mF4Qhq4k5JCKK2oxb6ryx3+z4UzwwisBY9fTk2P'
    b'OQ2wKk8eOpZVt3TE9yDy0NmEESXKRZECbx4d0CiSYS7Q+cazuyqEe6NsDoQlmRSzNan0kZx7uu0paD8ZRvMrDQ5eAAIzWwE0/b29'
    b'gDmt32hpLD4cHpIxzXLFN6RGXxe26/rBLQ71ERSEpdOY8Gzx5mW4kH6bPYeCj1TJADZQlLWgR2DVPLqvMT/MhvgnukMwrY4Q0vEk'
    b'207h4cfmzOptL4IsDKLYtFxpEI+yFNO4ihifkEHMqxUIhEnrpXaE7TanIHAQ2PKxnHRy6E6Ez0J58KjQhoOGeeJcIlfbtXv0jzUL'
    b'a6LohoNoUARRlKwWYRpGcbLc/Q76UtK3retrlFq8bkD1E4T3Lpv0gFdOkk1cJpJPlUc3TOc+3OOxdEfHxRHFnGOd4IaSKYseSwTw'
    b'KsYsFYDuzCLPiVfRJNFvUDgRCivs/kMWb9I8hGfBUj9bdF3iI8dDFSukrdEA027dNIRm8F7WHTckWw5WNxJlki6ATDPZdt9ibSbA'
    b'T0cH/56bwLV52rT+MKWTTjeZ6gEo3wALTWO+eBQHdJjYTeE2DyE5L3k8BeFqwnTAbw7gLD4do4fY88wd6hGsMiP2huAzi4ghgf7s'
    b'ec6PklY88rKf0pBNZPmiKskmpRF4dQssSYDfwI2KeWhxW9x4G7lSBQ79iF+PItWfMYRJIuyeM3IxVL7FsTSLH2XSTUMh/QcGqP48'
    b'sRd9MtrIgsQI1owD55qxYkKlwHp0A9YBwidWcRHWBCEJvSiUssxCps8bMXWzyV7cx/o0SDwSrBZFQkhV8diFljV3NLlv8El/R/V2'
    b'EKRWwebbckpkqvfbD6QbkMWfDgUMBzwRoMjyd8gKM6PycQ52zIXqCR3psfIURSCimEeTNXasnR2fbR7bl5YJomnteVC/UWNslMDs'
    b'cylBI3nH1SBGEILnqMq6BzDSBpEBEoWCYL16vosIwk1HV/0Nk6vSHopaRjIaGTkynX1epFRZoCi5YD3fCmRtLKP6Hl77Tju9DZwe'
    b'UAf0yBgvkBWpnhEKR7u4KOIypIFOjaims10glifb4Cf/J5ZgF38C1X2VWB0raUgznUUKpNyWKlP3Bb03NvZ/CkaHNqnAURPIF80d'
    b'2p0Jkta1+xNBj93iFFwBdM/YnOLyiquaoYoNP0K6ZwpLeZIYERAUZ1BiAvBaiud35hEyLJoZQuGCCAhkSOT8ACMrlpozzRYOFCGN'
    b'/XlWwUwaaJi1e7RXY2rWCNOVj+X1IF6t/Vhv10iDb8uxSQPcyqVxqF9LMhAX7qFoT/TnCoLa326eU3oYqucabUI45T9BtB+lq8xb'
    b'JcHnaXZk7QZLJLKrJ2N1oQgjZ2TjT/46CB5r4lHadW5U4zUmaJxZjqYBowCEqj257Ono6plllmATptHGYtblMiG3MFxw+Vq16TJI'
    b'3fZsQYpJn1KcZfDgALv7ce1c0YkxYhKtQyJicnn0y2vGsXGeCsLZylOqwuwTAuDfn7DAjFfXWaufD+S6AiN0eCy5KLeT3QqzZDkH'
    b'q9Dqpk1+h3MW1vZSgw8CqD68u2CqBqpV9sIbsYwl4aQuPZoWteaxEFafTeRNHfq9W+Ddt6cmxOobxjVLC4h6hTSD/2KeaZrcKt2a'
    b'surVgk84ESB/9DmZQRu9b34cpKkvuvZ4BBd0BAovDhPi8PJEMm6HgGupbM79Q94QYiRoRNcQhF1CjMZ1YVdj2fte2IdZWMLYJX00'
    b'Zfc4mpnxkQrmAILjpO7CE6vM4bNJjvRslDhVLCb8YO5Pbv2J6+ieJP+ar+dRTFOZW90odkRJkpbmXHuOR8vTQpwbmOYjy7xNakat'
    b'vMkjCCM/DsNpp0M9SOf/VPe9/NxcTjnt7mfXlRA28KxNPupOEjgWJK38KroqG48/FRkcMLsadOiqYyLEBEGJPQE4UjDl/6atrQlA'
    b'a2OLNV9i5kD+6fYXlvOKUpIUeeyNROsUflwcVfykPAcI8tUteBulXpezg8SNQC1Ra8mW8t6nevdSxWVLH6tdzmqfmrKVfhz4n+2I'
    b'4PV421nySSATiBykO74RiqSLl2UBq+qKFemGeuDgaz6M75fY4qkpcurF+Sa5Prp8rttl4bpj2XEMcP/VZqlsFhNidU7bQsTntxo6'
    b'JmMBscpVlo7ncojZIbMarlb+mbwoN5sxa8/I+HwdyY8xkxJm35T8mb2KhL4wli5Gtp4P6AdbCiNqci82s5MgAYQmFrWNgtiLC4us'
    b'zxNSyvYWv2a2PRp0idSRN7WNqZ4Pfp57NvpeVb0vyJkXbm/2QWasEQOz5t4UgIdRFEal7up6lU+LcjPZXVE90xlg3LU/iRwowOU4'
    b'jN4Aa3RVTJPMduiT9U4ylnka3VIRBKF44SsLsRZ4CySMORCq18LhkjTvrwfaUZ26z0hiGhuJ3Ah7EdEhHEfSe8lctYTOwMqT7GSh'
    b'+b2UTWRy94NUgtn/ZMlM5KTcgykAjVyJz2eC5l5SGIikzSc64sLzrLFSa1TBxuCJkLHeMlGin8UWgsdxWIapDtGZX/j0qh3ibudH'
    b'GqVxarQSBUmIZSkt/FG9/euXqm2HR7yvB+I9M6FT1qfZrY1XgczHf4FKxfh+xgJOntNUN6CZd5XzpGc7Z4r5RgcwgnYoeNf1sSUl'
    b'Y8JFkYnE44H/H060rMkTmLmKdj2IIzjFmLZqxXshLv+FNgVdsne70GJQluDA902e5Hse8CNp6hPfHH8FjxFi9ow3U2Om5goP/+GZ'
    b'vrOW496Rc35UXXuCyEy+r5LYovL/fWIvDzhoB+RMX5nIHK/rl/E4U0VrgwfllG/5+2nTm1W8+g5HUl6/GLtVpm5/2QAyDREzmGar'
    b'2Bot2LN41VqJVCuLcvNuIT2NbpPOs7466fPMvD12HMt+k/2aKrUMvyRfpldGdDdAYuDV+jJHoLj0/N0TWGrk5n2FioxHyCS1mBlg'
    b'rolntNXG2vXo3Rkatz22tN7eriknD26uShftGDvrXplk0oftiN7VaAnly0VaB2lirGQpknhmqH6vJVdtItSuL/hIWq12EwyhVXyZ'
    b'ELI+DbWIf98S4vZaDdvoXv2wQoN2Gj0nWajB8/BaDT/V7drf7WzKVdTv1Gakqz39DvhW7LgZdf3PVBKFt6sek4doXIuV6o1xV0ZN'
    b'Uc3rj/cQ3UAQVs6/hSBCEPDlhWlL1p9uqIfFKo47i4DVkxLJ3txQTuDNddmwjAKNrpYOfjXzodYfZJHQ9FdVFZI1TG2KfPvgalc1'
    b'CSae/n6CY/ag6zsZqqY+mM2b/21E3+grfayA7Eu41Hs2ZVF21h+pM2QCIZ7BT7Qb0R61rBDYXm7A21Y7LGUq4oZHhJkJbFnVuwKN'
    b'jr+AN6JfjW66ldY5Z+GsBQ5G02UtzYh4he9lr2abDekW4ZhKz9JBvE7lBIPMWeLfImtKDt54RSfWEQJT9LfxwxTVW/oV8nhBKO6U'
    b'7h6TBkqueuJFFM2l28gnT5PDbPr1bs7Q1vjGiNMTbSN51sSZ+laORRwVx0NPcdy0idz5nyJbkaZQswL8eswsgjljKnpLp06LbGeG'
    b'/4M42xsncBSYNRdc2Yv6PPS5AQV+yiMDiz0JJ2f6BqL7diTXLcLobIq3NmP9ITVuvQfqo+HRwNwgSFHHmw4OE6fR4n/gCBmN9Wo1'
    b'Q+HZjXiKf+Uc/L76Por997EndAqi9Pfl1YKo8QuvWYELfSAvNYSF6CKpL9pfv/w/UEsBAhQAFAAAAAgAAAAhXAAAAAACAAAAAAAA'
    b'AAkAAAAAAAAAAAAAAIABAAAAAC5ub2pla3lsbFBLAQIUABQAAAAIAAAAIVyP/DwkPgYAAFsSAAAMAAAAAAAAAAAAAACAASkAAABh'
    b'bmFseXNpcy5jc3NQSwECFAAUAAAACAAAACFcMcxupMIPAAB5JAAACwAAAAAAAAAAAAAAgAGRBgAAYW5hbHlzaXMuanNQSwECFAAU'
    b'AAAACAAAACFcNyfHN8oZAAAhVAAABgAAAAAAAAAAAAAAgAF8FgAAYXBwLmpzUEsBAhQAFAAAAAgAAAAhXL22AHiZZAAA+GQAABQA'
    b'AAAAAAAAAAAAAIABajAAAGFzc2V0cy9zZW91bHRlY2gucG5nUEsBAhQAFAAAAAgAAAAhXCcCqik0CgAALB8AAAgAAAAAAAAAAAAA'
    b'AIABNZUAAGZsb3cuY3NzUEsBAhQAFAAAAAgAAAAhXGS3uWHSEAAAXygAAAcAAAAAAAAAAAAAAIABj58AAGZsb3cuanNQSwECFAAU'
    b'AAAACAAAACFc9LHdKPQIAAA0GgAACgAAAAAAAAAAAAAAgAGGsAAAaW5kZXguaHRtbFBLAQIUABQAAAAIAAAAIVxfh1+0mQQAAFYK'
    b'AAAMAAAAAAAAAAAAAACAAaK5AABpbmZlcmVuY2UuanNQSwECFAAUAAAACAAAACFcayOOPCALAADdJQAACAAAAAAAAAAAAAAAgAFl'
    b'vgAAbGluZS5jc3NQSwECFAAUAAAACAAAACFcPqPStfoDAABuCQAADAAAAAAAAAAAAAAAgAGryQAAcGFpci1tYXAuY3NzUEsBAhQA'
    b'FAAAAAgAAAAhXH4tDcMWBQAA6g0AAAsAAAAAAAAAAAAAAIABz80AAHBhaXItbWFwLmpzUEsBAhQAFAAAAAgAAAAhXAIW5E06HwAA'
    b'CU8AAA0AAAAAAAAAAAAAAIABDtMAAHByb2R1Y3Rpb24uanNQSwECFAAUAAAACAAAACFczOoMwjQTAACaQwAACgAAAAAAAAAAAAAA'
    b'gAFz8gAAc3R5bGVzLmNzc1BLBQYAAAAADgAOABkDAADPBQEAAAA='
)

if __name__ == "__main__":
    main()
