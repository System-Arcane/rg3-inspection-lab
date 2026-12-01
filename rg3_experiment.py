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
    b'UEsDBBQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAALm5vamVreWxsAwBQSwMEFAAAAAgAAAAhXBWHRCeGDQAAJCEAABEAAABhbmFs'
    b'eXNpcy1jYXNlcy5qc6UZXW/b1vU9v+KWQyNyomWneZpsyljXpjC2tEVS7EUQAkq6sphQpEpSdgxXgJO5hRcnm9PFjVI4nr0lS9IF'
    b'mJc4jb0mL/0pexSp/7Bz7gd5KTldhgGGTN7zcc893/dQ1w1iVcjqKUK0XkhJGAVOI9JmT8FCw/fCiPi9qOF3aEgshkVI5JWJFj/a'
    b'He3eJMk3t0dfb2gmB3QBkOzuJ/fXSPz9Rvzn3wtAi1F89afkeGcMgBR8Jdl5Fe/vkGR3EH/3A4mfH0negNifTaXpUDvsBUyaKmOx'
    b'eoWulLVzjus63uKlz5wO1Uzi2nXqlrXk+yfJo3WSbO4MD9Zhuec5Eawebmh9UyE+b1+9tOBdpo3I8b1LnwJ33EJh82InvrlGkutP'
    b'k+9Bwu3teO9hyo2c/9TW+sCtlgnp9Tp1GoCIHl0mC17klj5mK+f8oGNHunbFn/r1BeCw2rGvOp1e51xgs70/cBadKCyf7RsZLxo2'
    b'7C4FXhG9GqGpLoKFvEUdX41SQLuu3aD6dPX0XEUr1KYXTdJoI5q+qp3Wytppu9Od1UxtDp/dCB8r+LiIjwWtAI+f93y2XsD1n539'
    b'xazWrzbaNcNgTtDqeUw20HzTsT19yXZ7NDSELzgtor/Dl0ou9RajtkECGvUCD5TgurMMScBDP4h03TbrzOPsqbrBwcKwThMOed6O'
    b'2qWW6/uBnuM6/Z5AFsxzwHffI/NipQpsaqRM9Ox16kytqACN6feQU1892uc924ucaIVTmdLJ5CHFntyGJSc854DlKUc2YGtu7lKL'
    b'W5cvFwWPEnoJwbg42k/2tocHX5Pk7lfJ/ZvahBSLgdPU29Ru0iA0SeAvh8IDx+QozEV23aXEDhx7iiFYWqHIHooFrTIXIQ/4F1QK'
    b'RcGu1LG7etuqAGmbhA2/Sy2t4bsaYhQLc9NRu1IwSpd9x9MLBaPIdiMEAUEFoZxh3W+uAAVKxhg2qOuGjGlQURgDHBkzaHWmJvlL'
    b'rmBwhJRC1wHHPWMwVkxpjFUTMNkbo2vm5OICja8wseA/KqVSmFAr7NOkOgS60KZJwNQuWBn8LqJeFE6oN+SZgDRcOwwtDbTcsEM6'
    b'1bWDSCNNO1LeUfPAGvTOAYDL9stbpH0WDsV2RYHZm9wcF8R+UnZVeH+JBq7d7ULEfxr4Lcel+mLg97rgGjQI/EDKzmOoy1FCkXnO'
    b'g2JF2IBvEp0jVVEVaMMa8VvkkzrmvRKIEjg0FMwNyTZHuMqjqI9kSJ8h5fMABZlX9LFoAZZ4ZMfr0dnMEbjUthNYgpYZVvtCM2bz'
    b'rOXJSm071JEA+KVrIY3YmikkNKFCzZhQjWbMFj5BlZnpKxxTwkVBaKBOasWiROmfyn6FV1RLpVJKx7fRjVoJ3iMa6F2r0q0yg9TI'
    b'6dOkW4q8YrfU6oqXLr54huCuJEKrUhdkU7ak/+ILoteRQR0YGFO6jc82PgMoPYMthIAAm6pnz0idgs4ooDM1A8CTDlbvOW5TXw2p'
    b'B1Jd6HkmcTr2ImVPTSeE6rKy0Ozn3Sz0e0EDS9Ky4zX95dKFj85euvjhxxc/uWCSbtuP/DAP++3CxYVPPkb1NXuNKFSzfovaoF66'
    b'4DXpVea3sr6zrNCxKnyvksALQeFek2HrLavSKoHdLMvq4H8jV07YKd4H2ZVYkCcrOU3OX3eapgNGqML/9NwgJ21WnVotz5BHBjZB'
    b'4F3VGroX/LbYcwuf+yp2AMeAB2XzqjY8WEtuPIBCG//jKFn/52iwDc/QjAyPDkZ3N5Jvn4jWqMZkC0CsAFqEyI9sF90Z6j38Y1KC'
    b'O6fSpZZjp4Jw/dButNOTyQjlUjVpC4IdhMqIoqAXteG0JusvztmOmwMLXQjtCHCqWxZATjMNLb4L2AKQxF7zRE8ZzxMt6mpYDFue'
    b'ZmCVVkEtDoo8bYwf1yWw5L4FxqqV+JrE47ZhQVzq9sK2vooG5TiK6KZoEsp5r2Pqvpy6mnRT3Kd6uWZkmQMzET/WROoT9mbpiT8b'
    b'hnQClp+kMG+ypzGeFcNep2MHqEnJZjFloyALtBJjm2UwBQD7FC2ejVN9n8CACZIipjozxnJiLibCyI5YSPRPrjLMLm9VZhgnZsDx'
    b'HKBfMsnl9I6iasivhzRYohjhjB8PG3/ZqsCPzHtgQJmkxytSpgOR41e9suQpOktTdL1l0fxKsNFP1SLY9NVU4fvNUEoVQvoW3Ipi'
    b'odVN2XN3UpG748iSenZshwt2RK3xLabZ3pJvDkUynhZ7qvyWqX3lA75sZaRzchvRbFgK2jzGcBmDVuUjKqT15raFdy2cxqURiewr'
    b'1F62VyxNQ6kjcDl4nE0vF4Jj5inihvURiGYJIKu24rHVNYn3vq3AuhnMyyeWjhOGtHmxDeUYfiIr03gIF97MlXjQQZ1RMjdW9szN'
    b'RM+jL7GkuwSock/hhk6ar0l6ZCySmUJTZ4SMOSYYZsfcVXb4/BU56VKa3D8Ut2bEGB7cS7bX4z8C1d4OrCE0vnZ/eHwzeQSE7Bzx'
    b'1la8+WD4fA9u3MBzY8BuJ1CNbryINzcAVNJSwQi7xvxfctw7Gh7K2QAijb56ARijb9T9jFP/63bxo5t8ehDfuEOGz17Hzw+h1pLR'
    b'9nry7Z3R9k56fmD0l2ujXay4IN9hvPdC2Xei6DTBe0MrvRuOWXSmZso8Bc9GUfvxpVZ8E/IZBRk6MbkV9/c3+oGUoagl9+U4BGcr'
    b'WpG5fxE6ip1ksJadgakaEOCWiYcFPSAhVzdSQVwwIpI8uA3vWVywVdSZ2ITPYk6yjmIcRby7W8n6zn/fCGIRV02xTe4g4zJxVOAs'
    b'LBo/fEXi321MGKxPqBvSND1k+QT8K362ga4zujsQEop94SIeb76IH+5xbbKhA8S+19TPzMz8XGY9sOm7pjzU8NkaONybSLKciUQ5'
    b'm2iT9YFjf7bS5WMsuFmIEp/eJ/SquVTDTMLremXGyF0abHAiVtin+RPiTNXTxXq6mKvWEWx4gYY9N7IUCXiRrYr+hO2aT7V8wsDH'
    b'UOP9B7/2sV3TuQ+/9mqgJCE9N2/83eP49hZhU8DHmsqA00POFPhvyYlbJOX00zTcufhOfCVH3hcjBY38+JJoOa2xIcBvkCvYSm+4'
    b'oYn+wRqStApbStGEuAUkUhZi6TpiYbVQYtxgl7x3JOSdHAiSfXzrDg5CiRyyfveaycUS4svHyfZrltTEqlGE/cabg/ddv3HFKsw1'
    b'naXKXB3nDekxdE0ObaH3p2yEUq/MdSsiNgpF1kIUC1JtheJEH8NgPDugCIWJxkZQDx7w2J2b7lbmplGWgipo3f5pOeWouGVDhGeC'
    b'FoqZJ+PiibxtL1ymAXAGaBgFvreIdCI5sKELXwTheRYWnIDR+NxHdMhaNsLS1UYoVXdRnqcsH4opjEkvhJy4Jl7wl0Prl0Fgr5Ra'
    b'gd8RQQZdXD4sq/kYNFUH1+TbvOLj0J/9e+2OCuJNvgKr5Xydc/4MB2kWH5tpqOoQ76w8DSY7e9g1PIficrw+fLGFN1gopN88gMr6'
    b'ZfxwkNwfpOUdqu3ufrI9iK8P5sW8n/AhZzXPDplsPoAinX4c0EZf3oK78ujGkYxTk+VzaL+gdRFLNTNTH3LAPJ+WeimGIjEnwyZH'
    b'U0ac3YoommMMQPr1V1AzoJayvgMajkfrojAOD67BHxnd3IJKkquPZHR7BzcH3bLHTdaTsH5I1iHoSw7jzWOlC4KWC2gRMd75Idn9'
    b'UvBCfywYOX/h1xDmLyffqEQ2zy5f6DfirPJDDrtmcbAMV+5CUIiyexjnFJqXgUNY8pS2JG1yoHYwebLeBm5bRVj25lTu8wUyF3Zs'
    b'163ohSIAeXKARjA52jcgEBmoUC4U1M4vx2ByeM69lxPkfVjI0sHhqnRidQ08afjyKP7rMbpEamL0cJFsmf3R5KPNtfhvB6lDrGXY'
    b'vL99FT/aAN8m8ebTeHfrJC/PvJi7CrjgAXBGZ2ZMmS+a+SYXc26yfY/LdFK3qyBgVykdIo0A5XRv16sPFI65wEiX2Qe9443k+Ii1'
    b'lf+Ct68h4qVRWLBs7IBugDvGBxb57QHD3b5JcO717WF864D1pal7k+TZ38no3p34ySGT4frTeH+NBQEU95yqZcE/Ooj378dbA7yu'
    b'8Gr140vlLrH9ePgDWOP6IBk8Jsn+wWj7CZ4Muk21ZrK9Bg8gV2G/i7LtPoRC+wdMVLekGG8IwnRqSq/ana4LYQeRAnnaszt07FtN'
    b'mlLBNNA4IB6LKBxYVsYnGU4ztJQZ1tjsG+d6Y9/WqvlY1kRKEV41w6KZ536e5ceHS0J+C1kHtNlr0LS1LDnNuTr8zNvl+uSIZGxj'
    b'UZHSQbEuGAO9AZ0w60+KAkmCZPlS7pVpRpE4b7pjkWmiXLLGsMcuWWYqi5xlzcuOoixboFQx2fxNHJRnDmZY/tWI/75tYMPNYzQ4'
    b'wvOLyobF5/rTiWCfPjEmc9WO74DVDqOcO1n2LY0XsGsi6uU1hwux8AFGpfiuDsEGQiWPjiYLXfz6NoZrVsSU6MNqe4CRfjzAG1jy'
    b'T7hTH7D78966iMjJYGEaVb+erPJ2zCR0CdTqNWhZaTWKanoupqFVxVGwiRNjcPDAWWxH40ka4ngDDgNJSyFqIVGLES1jh4fNhJrI'
    b'U6K+/FKYfan4FbR7bJ7JvooAQt/AD2j/AVBLAwQUAAAACAAAACFcgquWyTgWAABvOQAAEwAAAGFuYWx5c2lzLWV4cGxhaW4uanOV'
    b'W21zG0dy/n6/YozUGcBhCZKWnUskAiqfI1+54reyri4fUCjXEliQewKxyO6CEkunKoiCHZ5IxZRFSKAMymSZMkkXcweJkETd0bkq'
    b'558k37iL/5DunpndGQCU7S/iYndeenq6n366Z5RKpVkuz67/grFEw7OY57t2yU9cgN8lp+b5zPJKZt1iObZoVhsWtr0MTWpzKfqd'
    b'zrpWvWqWrNRk4fWZfCJZnJwzWGke26VwUBj29cT5xOvmQv1CwkjM4HPVx8c8Ps7hYzKRhMd/bzj0Ponv/+HcP19IQPcb6UJpvpi+'
    b'8At4rjRqJd92asyr2mUr5dt+1TJQSt+q+V6a8elcy2+4NZac8Szeumz65oRtTlCvXCKZoY6ZZCI/M38uH/2cmaRfcjh8IUbIJ1Eb'
    b'NzQRfHO2aqWq5qxVRRGqjYWaZzDXuToqBzVlpgsiUHsUgR5IBH/eMsvwx6W5aZzsgllPlXJ56DrPvJJTB6nhUwJboFj+fD6Zzv7B'
    b'sWupZDKdodkYww9uHr/yAWed8hL0QJFowFSBS5vNZktWteoV0zSDm1dmgcY4i5COzyTHB3vAbjTWInUtw8dFalbWBOKSDL8heeAv'
    b'amOcRhcs02u41gIqP+VZNc9xP2nUjIplgh4tqVVuk9fFW8+ou065UfK9G2CgV+1a2bma/eS35z69fOnDyx99ckHpwnULrWTXbAWa'
    b'v1crW9dSlVy+kr1iLeVyOfEVf6XV7nOu06h70L1QKBqFYtFgs0u/5w7BatZV9gFoRXSIZM/aZZjFcS+ZpflUyi4bNqj8ulAnH9Y1'
    b'r8IAchEFu1wscEGLF0Q7u8JSr33YWJi13KztvWvXbN9KQbd0WljYBW1A4aSM98CGWd95175mlVPn0mm9re82YOtzisD0pmBHk/NV'
    b'F+h1MVtvePPC6zXphCay86YnPqeldrKe5fN3hlBc1FW2mJMt0to8tmh4Q9sGb950rTJuA5ixGKEIO1n1YbGpggFbapcssm3xmLUW'
    b'LXcpRSvJ5elPtmrV5vz5dFpIkoXV+9DbNMwSyDhrzJZwgNlSYboo2k6Yyg/2xz8y+DilfpxSP5oTs5rUDohQNeuoapIfMBP220ql'
    b'vMaCoQkNLzLiZzyfMSVGE5BynW+LwQczxOg3IpeanGT/all1sEvTnfDnwdbnnWoZfRweWdn2fIDvhg3dZxFAQUE1BmbKADmYt2BW'
    b'qxbI/MH7H4seWQ168ZXYL+GSaAP0AtxnCpcvf0xLE9UjhrYWejWTnZqammYX+S8w2EvX6k4NgMA2q2C27LwcQFi1bPaxa5VsD8RK'
    b'vZXmxq1DiuW64H3XIPTAklIuoAksHqLV0ntlY8H2PBhSxxUES9glV/guwabw29R1eDBLfsOsnncVVwEEssr0Bh/whUe/uO7g9420'
    b'ZgtXXac2h3MgLgvDhedcHv6hIV7L5fCRT5UWtmkasyCDsNcPTH8+a856KTPrTZAsco/TE9G32ZFvZJmwrmzVKZlV6x1noQ72Aw3t'
    b'si6iJTSGbkbiElTGUgrRjOFvrykfI6f8jeNULbOmTYARGQaX85CeaYQCJxupaJvwNclniLXHU1wUbRXU//17l9/76MNsBKe8cxHc'
    b'zfScWvp8Irx/d/DlSsLgVoyfvbQhFX8xETxfCb7+UyJqV9SkXjDdK5aLTsx7a8rlDasWag9Er5lkgDmWDL7bD+4ch1tNFrZOwlaX'
    b'vfHmaa8b7HQZn42F2+vhSid4fMKCvd3T497p0TZLZvhkmSR8ZeFWP7x1E/4NDvrs9On3wVGfmt/6LFhdCVZ3syx5IfJETSz0yLQq'
    b'USZHAt3bFtOe9ppsKp4gvN9HEfnywwfrwRctaNgKnjfFvNg+fHgcbB+Ht5+J2cXkVhXY49BUn98LX8qFogpgeeFuE+Vf3VUkCJb/'
    b'HLY7sHCDhY86wXd/E7MN2pEsUWdF2AcrI0IIH7P9+d+adS8nnDyLL5Cmobn5lvbaafhqV7NqugteLsk367T3JUzEgpcrihzJTEpO'
    b'kK3UM9GzXwOiA3vLwt270EhtIykafDVwtPDlMY4bPvg8uL2hDy2FxG7R89DQaht8DTul7E+wfDiiF4G2nDgnBqvN4NsebECX5u2w'
    b'wdp6uN0WOwJ8fKYO1E7dSyBw9ZgKptCBZby7KLhwQgzCt4lE6jVPX66FX20Hdzos7OxCAzFnwigkwtXu4EEnepE4fdoMlw9hHeAB'
    b'J/CbO04kk/zNZ0kUDZQhHZNTlPm0dxPnCR7DsN3tQacNUqA9c93okoWPHg8LuBI+kh5Fy4W4g6PSTpGwfDjaMlqN2EPNEKmnQspR'
    b'bdyohBLHxKkKIJrjeqnrC04ZGHpMfu0Fc876RI1bN/SAVbFd+DfHqGPWXqhDtDBrJQv4iMFq5oKVEyhJDbNE7NMGawCL1L/gGw3t'
    b'ziAZONcZRB3HGRdHItoDQvHPQFDeBZrBZs3SFeY7RDwqDXjhW8TU52EV7Oo80JKaI6crC2rrlEoN12N2jc06YH2lqul5nKNEOG0h'
    b'SfDiAAMmKp6AU8GmFqYM4FYYdCiIA+vSGLsa9e20jGO22kwGf8BXetTjZ2HOccqeUbYqkD96RVIZiaTFQPDfkk9cVjQcO5MgFWnh'
    b'baNQBf1pup/bu+pcBWX/C019GQMaDETkYQFyNiDXUijUhjZmRGz0RTdq5qJjlynXfZVIUfd8bkSEcXJSZqrtZTL85iR8uMGCoyYg'
    b'Q7h1zGY8H6kIeBqaPGXu/AViW3i8A4AhkDxuKS1iqphJAqSi/WsdIb621xhggPRkbVbEgLNnjWAEg2f4VMKHBFwOSslRawAs8Mge'
    b'uGmAdcldiLA2KVhDMqN/ojhArABg8i7g7KMdHlLjFUQW9yOjiCCT0j9NyO7peCoI70e7fI6fLFjcSVu/bc7VHM/29HRU5TEotlS5'
    b'Duiwr1MYJoAgbfF5kN+oHOaM4BjtWKwk1YyVCSWLg63cOkE6FA0Pe7sL+ypITrC3NriJmvmSGF9E7cLdM6aNpxh0WuGjw5FYFfMx'
    b'CIsRlWpJohQsd4KV/rixVfX6rlm2nEoFtDu0QKI3P92kuifB9i7R0N4mcbIXx8E3L8nNSEYijM+64edr5FPRVDQW6l8sL1hrchLH'
    b'gvUDSVUUX0NFk7ME93bjqCu2Viqho1JIddcFwcRdaHdi3bCxKoapYBUMuAdxSlznCkwW7jXZYLMN8DJow7grHXx/Bt9UIuL79oKN'
    b'AZlH1SvWUtbzTdf3/g3YYCrxG9N1reqnv7MW6pZLhaaELEKgU/Z6wdew8M4+qJFYBsj0vAtysrAtYSN81GMIZgrGAAjuNUm5xytA'
    b'elhwcwtpDSwg7J3wpdBoW3JsWuXezXD7LtrP4FYT/qXm7dvKCoVgYKKcDOMYxMhJU4ObfdwB2MjBXc6TW6jRYGdr0D54lWg4Oa5v'
    b'9ZAGW+2S6zbl5uDCth+ThMCsxuvbrHlXLTfHyVUEHYTjFC4yMZxmkoYwCvjIo9Io1El+9moqrVPgV6CUJI6QxQ0ZhkoBY5aE9WZZ'
    b'X/dyef43hnw1KvNvAMH/27yXzPAv5jXtiwhmKAPfD1Lk1pqmQdesAbHk1Q5O9Djt4aMQ9SnYFxMatmFezH/LNFqTlNSXNPhyxEBp'
    b'PYOmWQnieR4iQCTOtbiJozV29kdQL2EopPrM4KvHe+7LMcKJgmZUWlOtQFBcNVkbwV8JeyIvBEE3NxQjzaTEIBeT5G7QDlymgyC9'
    b't4bgudONPDGCN3ScZ4fB8xa0JF+/3w+2nymjnhcldMX8RMql8woERE5SRKmBq4IFTzfCbgtzLj4PJFORkqSGojSM0Ptr+AIWBs/B'
    b'2j14hnQrshgtt4FsDYd6yYPck1b4sEdL2G4xgQkQCgg8P1sN9wBlH60H3x4KdApetk6frQ/uK7A6JtT1QYP7p3/rSLMgoWHD4u8i'
    b'mwv2/hPgHlM5OTVkdKtUajk92g8erQ8naUM007UuLYJZQvakWKgWKmgD2eDLpowHIhUMe/sQJ0CMi5qNhg8OsSNHTrANQTkvcotl'
    b'Z3BQJLTCOPbWYO/HUsitFprEWA3GBSeqNAlbwP0RekT8fngQo7RmWCS36vWka6nh5T/juFpmrjNhXhobJfZUyBpLkF+NzfHIw2Qi'
    b'GoxKUuRQ67QrY8tDMIHkQEOeRFZ89Ay8QTh7HPRx1a1dQqjnB+FeC8MWCEV+trdH79ttCFaYEwwAB1TaT/u3+lL2hN077bXQrMmn'
    b'ZE9uvZthu0XEKXpHRYx+sNzHMg30QulQ8au75GfDZETCUrjTO33Sj9mY4kYCyEgMmD84ktPB8Dtha5tEg+EPAePUQgzxPyBrO71B'
    b'ux+2T5h0uBYB1ysY0qiPod17Y4oVWXC2kpWaMs6lKQpV4kJwRZYsKpCQVn3z7Y+j46w3h4JLPF7svgil93cVFwh7x5B6gMMMMTyw'
    b'9t5B8LSt+S8q4tstPWsjzkLDoZoBaMBJ+b5Ir8WXpPjexunfMV/s6yR0KHLFp7cygAn0ov779ASJaJyAxCmAlmUQrfpuHzEKA97t'
    b'x5F5kesObh6ePoVh7u9jjXdn7QxaI+MKV9hRiwkdDL740+kLLBq3g16TMqreOiA7ReWCaA7BY7hZ6u2P00rTokEmoEUQXl3bxeoa'
    b'rgUgG+IJsr97PUTCYHVfbB0q8sFhuHsnArooDQggUt+CjfoKiOSxapYdma2Qg0f+0ZKbA4ST46ow7iFQ1OzLxFMEMC1Zk8u61hww'
    b'zEsVUbypmn4qbbC6ZV7JqcSM+sEHG4+ac/QrS88fVVLYWD8dmreoEgM6xYidwN172A/u9DAyA0o86iSKBRq9UnUcN0UDTYIrQDAI'
    b'd1sAc9Bz8yT87nuk2tiJfkhihfn30xUIxPgFMeb4xz7SMMUCzfPLN4taUmlXga7yBXHySLwREtq6WWN0qwKvOqTszDTgPwyNNCd8'
    b'8F/shxcg56LiyJlkgnn+ErafmLDx/oVn+0vnoS8qCChwdjqT/ae3frU4Sb/Pw2/sk1dHeYMoEk6t3jzQAQI2TsGGrX7wl2PiIbFv'
    b'9cAK75KPd1vAangpXIZeiJt7LbSe6TewgM/ZACXg2xwX4OXGAXqcdj6ieDxt76jLEwXkvTR3V/Jb4VnJDGpAOdKnwCpEGXJ1CEr3'
    b'h/E4nrtsL/LiaS5hmxO0lwntkopAM75qsXWICJGPU7jloS9B12hgCNwDGDkfs4jB1ja5OCDxxkacWyNIiUAj9Ao+D5kkErZ1rNhD'
    b'vNkXuxBuNvUY9Co3tcvvk/z+Uh2iPYsK55CcJWTBPQEmFX0Ac0rZZbyvlBRLTmbs8tCJO884DUsQxPMaXczwvCajHzcrVXwuksHj'
    b'njx4zsQBK0OmeWP0YKCKSePoucDQIUCp4bqQc+X4+CWnUfM9gzk+GJt451nQsmy6S2+XF20YY8lgNUjUctQmi1V3vRhJkJYT42b9'
    b'ekY+VmoGr+3GH2vxx/q4AncOZ4IxJuLhDHnMRp8q8Sd9hKtg6iDau6ZdzalJ8HAxObr/8SkB0GiZ/sxKde7MoXgO/NroWOz115mX'
    b'zymy6VVrPAJ2Gn7JWbDiQ9nXotor9OZrz0/JTWSyfS45VJlqEeN+3sOAG6Wwyq5QgQ4d6cUxcrqdbthp4vFxRKrHFjaIsdzZOOsc'
    b'9wY/yUWxpdTjZR0SUi0j8m5xARFnkwVpA1MhLtjF5BmSxjVb2T24taJlxKIjxCnRjkhPVMVSGZfEhzELm/mRhSHB6kPOyoanQ0gW'
    b'9Re6iEHSR2e0Lcw9AONQ0VIpUdsxdXRcH5XFX7UZfI6fLLFMCfCEpKPVjamKe8AP+n/Ges4QbViY2JUBcQkqqLR5d10vu0ZFZS3/'
    b'ExPSjQPSDBdb5N108jtULogSP1Fa4TGFEhKZKVP2v3USLIvMaejANi47szFyStpPc0fpmsrnFeUTqSRnVS8+KD5bqXEL32yOWJTa'
    b'arxnj+7AcP2Caow5XtPXcvSdrqwfDNf6X1nklzKeVdAfc7pyMK5eG1VI33E8P3cWGoKZqMpEpwBgedGKOBG4N7CIZWQHt8i2uXiR'
    b'/hQMCf6+HqfjVI89q4AcHb+0u6dHrYiS/V+zKaoZvHCrLWFMCSE6mQKttLbVYUaL8lFRPOztE259sYn1fUzb1XoC5avPN5AYovW3'
    b'N8EABvKazC3Ylltb4TIkSSfyok6EhbidtzvBt4cCDjEmKGkjR2ORAYsSks6o9LMj26zmxtXDCN/I5nlm3AfWFqxvwzIvcuIcE1+B'
    b'DkqddlzaOfjsTnh7d3D7OKLk0dWU+O5GsNHDZFveEynoMtFFEvodXxzhJo/I8ByT1GHPg7S0ECFAgcB0Rw6XFFfFxlT704YaiSd1'
    b'j0oaqjNPqvCWLBrqbDy/1sOECxSunJqemvqVIGimO2f5n1gls1oFUP6lKHKJJUkZRdtYPkG8xggneNeIZEKwIuZSUd4TF4JEpWGl'
    b'K3MfoPirXUbHbSvGUJVQudfW+4pejDso7axLmIvP7MZ2Fnek+j+lJKiBJRnMFq+HD93kic6cIpT8mfBI1aUR0ja4tQXOQC754wA6'
    b'Fj0pE8KwjeFIjNsUEEA19G/WlCNBSGPB19lwcBzNjfA+lyddGTdva01DEVHtweg5phwmFc8xiUKsPEVQ8U4estLZExe7qxZEqQT5'
    b'wwt+Egl/1XooC+494WVrpZgafNcLIK0GAMViEJaGEPx4+7iyB6riyPj8AE8f8Fzx0V02+KolO0bwSlbwtEOLpzorXrrk0Hz65Jgu'
    b'xsXV2q0+DoEV5dsg++d38OSSPIHWc9SivPvZoXrmyc99KAj/5ThsPcF7aCLBf8x5KtW0sFSF8CzqT1H/GZOBC1dyiXnfr3vnJyer'
    b'du1K1qvjBWjwb4DRSdP17VLVmpyeygJI/HrSm5qa/vXUxNQb5yamp+HNxHSCcczIJT6dhU2/koBMFnL6muPUrZrlshoARgXyVctN'
    b'5GWAWu4LBVH1UhVdJt9dUanDCs7brvk/f/2Dw8LNY4O9AVPPTJr5HwmLAsxVa5EnipvHp/0mJ2+ylHF794cXkRhgKP0V2KgBULeH'
    b'B3Ew4yUDRX3yhO7o5PRJT1h38LwlSyQc3MXJCB01i1hDu82NanD7JUwqQiXVhkU0ag1FYe4u2iGhQui4qBTuBaXp3CXp+uSqisVo'
    b'wZzKypy7q4VnjaormU7E5XkwIHGjkzEiUXgs1sKyCd8E9Zhiq49lOY0a8muoKvzRxeOeIApRFQz9+gDVpN+Z1PCm0sArDhJwwJHA'
    b'gdjb70lySugGG73XHI8zZBNxeYigrtcLH/bQiT54/2MNdTg2Ak+kMzluVbLAtN0OVp/BBhtDlXoxtEgvxNZ22TsffkjKw+vYfSUU'
    b'ifMz7sjhS33/RLahnGYTPWp9g+RLmB3ITLWsIco16vKme81ezDru3CRkY5PTb01PZ6fO/eOb536OW0uNEJBDhEV/eKWP8tsmdOw2'
    b'wkNlhk0bp/mvvAzCwocbYft7fooPekZUlTaKWuEHZgqz7f03YileT6DJwMFjdCX8jXkGjzicON9V9DaNB69frYsNC5Y77P3Lv/uA'
    b'pz//wQAw8LZW2LsTXSfvCNI7DLqq6Z5V8iMenKEQmuGGHRfs4v+DcAkvTdu13HVxp9fgJTxoeiON/0Hs/wFQSwMEFAAAAAgAAAAh'
    b'XIurmZHnBQAAthEAAAwAAABhbmFseXNpcy5jc3OdV+2OqzYQ/b9S3wEpulLSDSkmQAhIV30Vg01iLWBknGTTaN+9Y2wIBrJd9Uc+'
    b'jMcez8yZ48Oq4oSWLq5xeW9Z6zzeHMd1GXbFpaTJys/3Weil/cP8jutkdfQIpXh4iKuMimRVhNnxeBieXhkvqUxWeZwdC189znnJ'
    b'RXLFYg0G9ccmfft62ylLKgjLZeeasLYp8T05CUZS9eVKWsETSV1YfqnqNqlYXeHPte95zed2d/ALsXHMM2+LdkcYK2+4ZKfaZbC8'
    b'TXJaSyrSE26SvMRVs0YRrN1fb9sgbj43aYXFidWJ53gOCppPtbzBhLD61NuD2dbf+bBi76sVGRcEgkbNp9PykhFntUehF1Iz4Za0'
    b'kMl+mDVB6wR2xzN2AhN2aRPYPs1w/nES/FKTpGQ1xcI9qVk4+hp5IaGn7QohP9z78Ouh2A+dKP61XXkERb4/S+bZ346HTTcqWK2C'
    b'6if7oZ6kV0ZonVPnvHcefUammzqPgtfSbdk/1KTGV2VAu1ilxlOpgapDst22wblKoLvzgpBWqa7+KosKr4hSFaF7pux0lgna7UPb'
    b'T+M8jHmBiqjI06nTrn5oF4BTv6tHZ3DT+4UHb7L/ZPtWCg5hDz6Kwpq3cvO4QaHcTFD8kXxQ2ri4LFMOlkXJb+5NAKRwfb+dqaB6'
    b'E7MQOsnGMhgiyI9l1EEesOveGJHnxEsb3jLJeJ0ICphnV5pOcKjjjlTc8HfjjB6P4TkAbITQAYOqs3sEvwDgystR4Hup7u9c9U8y'
    b'xbCJBOeSC4h20VSTwEablqxi8pVlRyLGsMKsnqbvf1PBy6YfE0QrsZB2aZawjg5d+kOV/qDDugWz4BX2x+iMgE4N8CgpwiLXbnHd'
    b'3qiAxhuhwZiRiO4Lb94DYXcYVXQUzw8ThtbGNuafae/KYPdPFHvW0ua96QnBlbxJwh7FZl79bWnOa4LFfeiqjBCPmMbKcUvd9lJV'
    b'ncEPCitoQ7Fc+9tnNaGWupheD/pAgb6nHfvEzrsz9zsKIe5DsCx+w/VzfYeP8zBtp3l8yZ9F9K+a7JUP+M6eechKnn/MoGROm3Ep'
    b'eaVynk5Kp9vwiYpdHNHq26jA6/ab6VcQGXXmqOLdJjxrqbhiRVlWfo9w3D6FanxQ9KITpoYvSanHTpxnZMz6uyPqY+v7k1CJWdlO'
    b'3dpGQ+11SxVMAsRAC9RycHXMCSEjVwhubbsdvOl1EqX5RbSwuuFMCYtFn0kC3x+qpZdbbnnRWV0t85tpalbw/NICu7YsK6nz4Bep'
    b'Tpj487z2DW5MXF4ULe2kid55uPV/qL6+60xFsI4fawH1k3KPSof8CWS0EJsc8rcDRGPQ9iTKiZHSL6N6LrROn5Tvey6a5WgilC6l'
    b'PeblULncJz4pxrBS4Swz9LD+z/eJgynzHmYnWjqCxV1KXMENZPScKhCo3MkmJXsvmeVoHjqe4Vjzj6Sf0iXA/qJjgQTUAxUqTj0z'
    b'DF8Db6LG4FIM+ktxsJG4w7muN/K8Xz2bwKISNy3ciebPtKbhtAbdEIJgGH7rS0UFyxPY/1KC4oZxO3V9tjMsifMwzg1ORi8BfrAP'
    b'gliH3umLRBUhhZ6WLMeleQYZHnQdoNOBsjrqd1oXeaaYwPeQGxwqurI4/zCRF2E82yXj5N7tMrEbZIgPOT8sryJPRB9JTKNp7SqQ'
    b'w+Nu28VxT9SSlXSmgr/jlKDnFKVht4HSt5pXFCPPCdxA+vBMnPYI4gvoYSRmxSnDa4SC7THaokO07d9AYRdQ2/fNcO3Ay8YeXjZG'
    b'1TMvjiq+JPTg7RBq/ZdvaKziNQca/7uihOE1HNzwURwogdARaq9mrXexx3IWgEe7aDttopca2rdX98hRaHbQ4Wn9pHK9pdtz8tfb'
    b'wikj3zplv3guEP7juPqlxpnrrZGaGmslL7X4yXu9Vqskm5PRT5OzX8iLYZERIfhLVgsNP+7W4Nmt1kEA60P5hnw3ghZUtK6g5JJT'
    b'ApjpWLLmrp5RHjaP8S4PXLNKcykAmQJOnR2KW4d2eusiv77e/nj7F1BLAwQUAAAACAAAACFcQ6WqkdYJAAB6GAAACwAAAGFuYWx5'
    b'c2lzLmpzlVh9b9PaGf8fad/hYGk3zhJcXv5rm6Deje0icUGi06QpiiY3Pml859iZ7bRkUKkXAuptQZS7hgaWdGUrlzKhLZcWbtC6'
    b'u+8Tn3yHPc85x46dpIgrVal9/Ly//J7HVtU0yeXJ7TOEKHWPEs93zZKvzMF9ybE9n3g1y/Q9kiO3Xd02nOqsEmwdso0O22uyblvJ'
    b'Eq/h+bSq+2ZpVhkcNYcP3uGh78JJ2aTGrML674bPdpS1mExa8k24AqkFOCSkoPiNGvWAUWHN74PNl6x7TNjzHttoD1vtwfe94G6b'
    b'BHf/xbrrJHjUg6fDJvy2yXDzAzCQ4H2TNbvIHrzaG+49JGy/M/x2Y3B0QoZb68F3PXlAgqPjQb+nFLNSbVkv+Y4rFP/jhD3fIaz9'
    b'9fDpSyBcB+Uk6D2GkwPWO4TLDrvXJeyv26zbJ4O368MH+5xv6wCEE9Z/wfZbg963XOnDbbghgx9OwPYJpZZZhZBya/95GDzqc0da'
    b'HQge298WKnkQyABUNvfh5DVrbaALbKuDbKH4fo8drKO+AGzogtdbB8PddqQP1BXnzsBvuW7zgJMV6hqQXtV1Vr00T3qYEoOWISmY'
    b'EXymlU3Lp65aw9qoab5b9yvpuRh52anbBhBLtjF6L61Z1F72K3EWs6ov0y9ELU1nW0moWHL8CpBGbJ+io6xbHl2wdLc61ZOz0hXy'
    b'2WeTEizqE932Vqkr7s0yUYWbmaTcnJQsmMMwEskMeqEkOpgHWXNKJkaeUSCpBPP+ZJvtbkMd/RfSFbyEHN7bYJvvgq0NSKYGFb0R'
    b'/O0b4OUmcC4kYnsvWKvNXq0HryDdT58I+THzBOXjJihvBu/XpRzWOQledGRZDp/GFCnC2TVCQUTkCsbCo7bnyFjEogHun0/Lhzno'
    b'1hPWFP5gHa8T2Q2R+WGmY95zZ3kASPDgL+zoYMIaIqyJ60zK+QkGJOMn9bLej1PCqMbydG5MocgbO3gyJdyQR4z4KalM+hTaHfy7'
    b'H3z3huezG2UJruIGs737YTlIN0UCwWiZUPa+A/gICQWi4PUxQGQ7OOyDXyP/1aQj57h44U6wuUMArgFAsCS66MG9kc7IbiwGwPdS'
    b'JV4LZ0d9Od4HRFDzRrj7hr1qSmMBMuEegI4AfoP/3MzpeUNjkDCsZUgXJ/7PtNqNqhftGjeLt+uFuHECKVyqewCIObJqwlRb1W7+'
    b'5tIffnd18eqN61rNdYw6RKwQySqcL2qmUdQE09yYKBHga/oStXBMDnrrbPMAZiH/Lx1Ssuhw8/thuzWrRJfRQ3a8AYg93N1gz1+L'
    b'MxibE2fKWkFYUCR37kBwn/UHx2GmlbmJ6J8V6HWZgCnPeIg5HuG0kXnZ3YaiwioI+5Q7kVHIhRBuRJ+MIk5mIzVEIPTlKMtcGmfh'
    b'dTxFIqZSFLLoFQTA4WMoicNge/s0LZ8uHhw5VTw2O2GtzaQ7YwU0rYInSvU4bFolM15sI5BIwBL3W/CEKUBuDN9Yn48MGp8pAjfA'
    b'UyUTb0ZB51K/7tokNS8XK1KydM/LKaZ+Tk58JT9fuZgXVsGOEkOQeBFh28WAqdUGPLk8PwOc87V8KiOMyaTmZ2r5+RmpK59CS9YS'
    b'a0bJqdZ0ly7y1VEVpt+s21kxzOEquXssO47B4fSm7lMv2ZOLV64v3ripuXU7GuUujnJXTHKNgoMNVW1kTb7Hnm1ga7jQw9QomMV0'
    b'WsZRq+q1kBGfhbLUmmSs4U5wVkpFzhA/ZiJVkqUh9IQEybWoblm/or7MQm7MM8khTcLG2W+yt8dkeP8RIMVws0/Yi96w9RpyfEoE'
    b'JspMLBqx7Mn5JquNixPVNtUUUX7t9djigQXfekgQvfZehju3HJGwCcvO6hxiUcN0uXD+/C++1CE6VdNWNU1LqkmnNd/5tXmLGuoF'
    b'mDk/T6hSZCBmTw/ET/KR7T5gu5PjQWTGMm1eWjeWvoLsaNSG9xwKtclLNM3LQy38kTaytl6lxeidaCTAz51albYRlpZZrdV97Ndc'
    b'2LFQ7NEpVJirVR0D50SCQJzxx9wg/hiMSc8lTFjJTQ6rCRNG8sNm+1TxtYrjO4hmOZuukkXqqysw9aK2U01D9spK1CUodGXUbEl5'
    b'Pr3lc3H+dDF+QowfiUlK4WBHQYiUFsoxDd62oc1aRffgLJ3c6UMhOl/Wcn6y98uWvixtwUuOAP4EAiQlyW0q5ydB4XPHsahuT+cp'
    b'OQBSkIvcyFrP/DMFBJDOAazPQDONPZ6NTx9cnt53yHno12hIRLDvu/l5gCqv5NRoToEtVgG0xkLOjMBXpB4yD4m/nCIqvFgO73XT'
    b'qdlUKo2Q7ldAhgF8UaAlRKTAtlS4x3NKQ1KKqEoCVWQ5uT2nE/RhHMLDGbA7JeeYzPrEJDN0Xz8Hc8yzTAN8S7xZcTDo7Qx+PIHw'
    b'9GCNxSl3KT+V5n87fEUXi5CgBojDhZm13ww+PMQxdwlslKFNwcADKnyp/wCi3rZhJgZvW/xdm890wv5+P3jZxiVpcLSPb1WtNlxk'
    b'YfL3+Qv7VjecsCM7YDvf2AcjvoY/2G+fAVYJNlhTvgFzEtstTtmYPb6+ZFFMM9UxnjzjefZ+B6tC6JM5rOSjJYiXzExytR5RhWA+'
    b'ohAwH1EMjt4Fj5/F5IxVoyDELOKVsGvJMRpgNodb7SsHhoKiiCrgT+A/9yMR6FQmMTehoBJ+QcCaZCypgPbdE3y/Hbz9wD68joXs'
    b'o4sJAqVpLwukJ2gy3GWhqX3dtPguWcxi0/owH8Id5SPLlRRH4DKVAZGZlEJ0F+4sFGVRY6nB6XzTt2hEkp83zJWYlKpu2ko8IpWL'
    b'xDSmMaYy0mQMKG5lSUFiP1N4p3EXtNHGBpR58RtTJPz2RJPRFegwuwRNNjLUq1eruosJjYUIxYUPxiwIZcRtCM9iVgi1H0+VS20D'
    b'gPX2lO0xy7+/QNpMwDS9cdVYS+6TruP4+JHJKdWraMEy9a9YFC8/B2JV4fMQoqVbDc/0lMQGF54mt9CF6wvXfr94dTFOKQdtxMFH'
    b'caEwMfazYxCcHZv7Rdkmd5R0ceJ72aR8hZ8r2Wi6C6HJYX+aTN1d5p9ypwaVc8qDiRBnCYL3iklXZyODwpO1uAqZdvy0OwrgL3UP'
    b'4GCpblqGijaks7HoXrkFKkxbk99iTycQ303F85FbqK1wsRjVGcnkTn0Bid4/4hbD0MRdPVx6FlxXb2hl16mqWEjan+rwhrFILYrW'
    b'LViWqsj6LSBjUQFTsQ7y8KthI3l0VPPhSsQFmbZN3S9+++U1UJb4EAudkWwjiSsetlH4rVysqPIu3FoknIWnYTRwF0uAL+/7mCmn'
    b'+qSktbLjXtFLFVU4dRu8kgHCf3zNmubonJjg+D46StzCqJlui36GUllLq0D6szP/B1BLAwQUAAAACAAAACFcltV8KMQhAADFbQAA'
    b'BgAAAGFwcC5qc6U9bW8cx3nfA/Q/rLZOsmcdT6Tkxs0xDCHLUiNElgQxcT8Qh2J5t8db6W73srvHlyoEVJcxFEuuZceKqVZSJUCO'
    b'nUJAGFmKZdRpgfSf5CPv+B/6vMz77pGS7Q/i7cwzM88888zzNs+Mg6DmLfzYu/odz/NHeeTlRRa3C38evttpkhfeK96CF3cQppO2'
    b'R4MoKRqrUXG6H+HPNzbPdoK4U9PgeZTkaQZt1uOkk643Lv3DiX9aOn1+6cIlDbMW53Ga2DBvn106e+G8hokHw1ERZTlAXR1EYdL0'
    b'/P0Pfr335YO93Y/8ujeIOjEVTh59OLl9hwuLLIqgaO/J7uTB7fE7O+PHT6G0HydRmCHo9oP9ndv7/35z78tr/paB8rAfFzRQFgI+'
    b'AwAd3/h8cv3u5P725N7O5E8fT/50FzrKN/MiGoRF3MZBvtjef/eZrisyqOjGUQcHev5s/87Hos4YqIg2irfSTtSnwTpFGdesi4Pf'
    b'vzt+/9H+B4/HD65P3nu0/95znHB/CFVvnbtodhgPwtVI96hh6l47QeqcOn/eQiAu+hGBIipI0l+9zyN44//6fPw+DkR94iTuPR3/'
    b'4fnks2u6KloL+yOYZkqE3/7j+L1PPVyU3WtQGSZhfzOPc57U3hdfe/u3n06274kVwBbvPAaCeJMbdyef7JpoDSJkOsILyjyvExVR'
    b'u0BSLvvjP10f/+evvb0n16jt9R3oz5/ceDR5cNcTdcACAkfA2Zvcfzi5d82D+v2PrmODBsBtY/17H3s4qSfXEYX9T3ZgbT2np+s7'
    b'k/u/Gt+4Pr7xqOG36oRNFrXDfh9xmdx/vL+zPbn7+WE4cOHk7tfjh3e9/Zu3YIn3bwPsV9i4PMIQhqAtQYMAO+xeG3+wjYMc2qWc'
    b'JgzPCGG1gL33fOqI3Tkc6swctL8laSrHndwB6smZEo0e7gI78+7TXXnjD295wB77H94FBoDF/nzvv3e88bsfTe5tQ5fjh/e8uckn'
    b'tzyo3Pvq5uQ/bk4++9DBImy3R1nY3hTT3r9zW0x78mB78uSpWCZrjr/9EH4ic8k5bnvjz+7v379ZmqqAJdp99m9IuN8/NVu9+5vJ'
    b'F7dgPER57wm0f2dnsvNMYQgIGhzaBsEQd8Ii0kwqeYJQBaRZjhbZKFKzK0Yhw5isgrs8XUdY+NMA+KInGvCeXDY3pWCuneuT5w/t'
    b'hrloJLbrsrlfp7dac+aVh4Nh35gUo6Bn28ACezpGJRcJHg7z3Eae6V9C44iJPRHR7LHftxFMR0U7HUTnwhUh44ph05YJ0HM3UWW4'
    b'rF/h/uwCnMLg0d6TP4+/wFUqEl0MDH/jmaUICkBC0WItjtZBaiEFUP6ClIWvYZR102wQJu2IZCUpKShnfYSKAJUJFLAqEQ37CNEf'
    b'+taS+SCiSZOh8INPKfVQeId5dCbuc9dMZVF6FoRiMur3+esCU0cUUee8oqqxwJ5LdeMsXJc/AXEStd2wn0dQE61FuMz06WyCdJQU'
    b'+Rubl0aou5No3fvHKLzyVjgMSP/3owLXGFdpucX4XdKfyWiwwuocG4pG0Ko7StqoUbyILYqgCFehcR/Y6Xw4AIRQ50Q1sSaMSNSH'
    b'bpQ10s4iWLbTujlhA2TueoHqpwaNGuoLmqvfGphG8o4sEGGoAVLvVJoU0DE0ofp5oROKUYY44+eWOY2VUVGkSdBHhq2zwq17aXKq'
    b'H7evwDrALHGNK+Yj5+9zDygGfdGBmBAitDlE5CWMKs+j4mQBfATlUeCHWRzOEAaofPGvQRKJgjXRivaglPKcuFEhrYYLO53Ta4Ds'
    b'uRgsoiTKAr+N8/PVTGuHkSkd4p88QCKlK5clPaDvLBr2w3Z0qhf3O1mUBI1G48LKZUCgAQNmcZQHCN8YAAcFy3EHOAsWsUXCFznr'
    b'AnUcJMQ7YJnWaqWxOzFs0lBYrt5ViaUv9IzvHfWWYKRkNRBMiwYvwtYaw7CzVIRZEZyA5Zn1a/N2z3kWGB2yKdzIRkne6IKlG2Qk'
    b'hhskIryFhQUWOOL7e9+DKiFQjEpZQtUkS4xK+naRWLOQYFv7pZBwRyF55Y4yjIcR2nUVE6b2+fKyNYG6OU7dxL/VuJzGSeD/0q+1'
    b'3EF6aZHyKk3dLvFg1decmWdt3Kk86WGWdkbtIgc2afEsNAf3cUfbnHAUjd4dsGR+D7atN7nzfO/pNU+pVb3ZOlE77QB74EYM882k'
    b'7R/G7Xk7zSKWL3UYdJXdjRNyWrgtj5wnXmvE+Zk4AYnM0LWa4s6/XvvYd2UVrtGs98tfevpzTrUQPMz9WBgy9I+8xuzsnLfIn40i'
    b'Pb0xTBOgaRz2g+M1r6kqzsQbUSdgvMvbidVCABxmzsdQFo1eyNUKNbMS9xZWzhsr3Baa3pslRU5/EvpT4J8tMRtoTfZTA1Ty6bDd'
    b'CwJhkXgxO7Vee5lLYJY4CHBE1FmOW/DpF0Mfpuh3Ex+n6tZ2ubaA2tbRo8CWCj+Nec6Yg7ayydsukYh1/NtITpNOPFmYKM4Sp4jz'
    b'20LlpElqkmUZADotZaBYjhJ2UgyBh7tJq659FrvYdDR0zVAYY8ItOO696mEl/yUA2d4w2KmmAISQcHEnb/SjZBVMWeppS+x9nnfL'
    b'nAO6ySluPaBy4h2Dv7CgJoBgZc/sgThbG0jUFHYrNEdhDV0I/I9gr7RToNdyB905bEoYKK4+Qas/NzsLs6WamqqaI5HwXXt3XxW7'
    b'mGC3Sis9GqIhezGMszywlxnlDeoHsGhQQmWBtbRDaAE6WVtHa0RU0nKo5JihSd/FrZqhzguD+KDSF0RPjTz+5wglA/a3BIxKcDUu'
    b'RjCzXc0remidn86yFHS57XadfdPbe/YYJCJ5UjcejX+nnEnJ9mzlFVUYS07lWV72FH5Cpc6LepwK1LJJgngXvLVxOyK6a+Lzcusg'
    b'ZMlb/e2H4At4e893wQWlgMC9rydf7ezf3kHfaHL7vcl7z5wJ6MVFxGmgpsfyONB4wMrlRrEQFrieqnSNSy8TLAAXDZL8oIBg86xB'
    b'wZosuNwSQmxLCdRjxzwUYqwsvDiHeUaATAjqAHQNCJvv5+gOzaTdmW7a73gnLza8k+xeEFG9wQh9mF4IrUPw5Mhi76VZ0Si7scSg'
    b'yJCmidIPC+S8AtfNMBsITbAd0KMI1qjSsB4K/s0GGdUGIrhUqFjSGkgOkOJAtBClxhr8qcHePb4lrDOxQdLhyYuAE45JNgoiBeQc'
    b'tSMQ7PUV4qcQu/jxgreCfxdhnk1vhfrQujYKs3ZvqZ0OQYeCC2cqJfxmUUCY+Vq78re105d9GdLy674OfflgSiTt/qgDlij3DyIH'
    b'6c8KA/0tuaIyIormM1q7jpt9NWma9Oe9iAK1HzUpMPj8ITCuN3myM/7d4/GT23/5kkOK3nj395Mb9/7ypRu9o7gG/PrwFoB8vPc/'
    b'zye/fQrmzB3geHKWf3cPmGb86dcYK9l7dgsMHbkRtizPFBAzzUYbMQsHjMS4gcJvjQUSk5Cw2fVwAtU9C7k6hajKSDnDenu7dyhi'
    b'yJLk7JuI2+Q3uxQvvPk+h/agnTsFEjbv7E6uPxChMZA1e7vXJvc/5SjYNQqcgTEJQ+998cCQm1vSr0aXWXpXb2wS96P8c/gZ69+A'
    b'7UzshoHWBMyDtuMT58jwtKMd9je1TJwjJRGKoXEnEOuaQCsoORZ4OwaixaIrOppmF7x50JLUXIMQmrktLLB31S+ORn623SXtI1Ht'
    b'NRVVlJFQ6oJwmIJWqRPT5VkAuUQmdI0LDNUKFLadMFJy/HvedGGogn7Nb2lhUzP9J9T5AoRRsJddLipgyzPQ6DrGNiwD/iJjUtsY'
    b'r6AjRIj5tYZtQkmEJRzNsgRlzB1haOlmCN8SqDELAOU1nwJqOF0AyrZYuT8qLk+1l6Z5dEpO2DSnbBLM21aXXsB+2iaRjY5gkbZT'
    b'dmr9XlEM86aPi34ARNOvOdbLKOsLA+3nl87pzntZ1FWGBMA0eAteDLNwkJOToJambq3IIY14nerG8hzSgGN9VmTgEKxwf9QtJ180'
    b'6MV5kWabMhizhCCBLKQGdd+vQ7eixZaxrThMKUWZKMzCdadEhiSdYg5HQiEFIFVzikqqUqGmk06UXQS0g4oYDwx4UXo7l8gbKnte'
    b'w36K+x84c5jN4Idvyal8bVVEFUlIYFwylEGyXAbWykYu2GhTw5PnlwJmrmPH1tfXG+snGmm2euz47OzsMRgN430qfOl5TthLj13T'
    b'Du/ylWizTtuJQ2AwuB3Mw3oRQ7WMbcJexwCxnR3tJADHPgYosd62S5dcoSVDV5DtW3YD2FViRyCQjlMn6sKsmtp7B+MYDMEGyJtC'
    b'23krLCNmwoYZvyg5zI6zLHsnd2R4tJuYzTYQQ+IEHODECbBEj//d37/KRXVvE30TyTEI8fpxb8b7wfFXVaHlr2VoEUYosRfkoMeY'
    b'EMJOMaEHYXaFAuGCnJqzYNdihBdW/upW3fP5YA+dl8mja2SzgAX1v5/Tr9s37dNKLBSHnXz2FahTuxraZXzmYRwNyoMhCS0P/Gp+'
    b'rV6B2DAseohXp+m/BdSam3379eM/Of7DOb9OsfMmbppwA6zjrRdp7h/dDDTRakd9t6sVEBsYUJzSnTjIuLrRnK1vNueOI7XmGrPV'
    b'qGvgOYR+/bUtDtceDHviBMD+cO6FYI+/PquAXwCN144j0rNb5jnroahTIx5CnzzXqI0IqaDL+AsMb/Gu89pZmgu/EbRS3kM3sUjB'
    b'1e5FWYO9S7EDYtjmGSyGN8qhneb7EIxE2D5ZvNorPBCwwxQgGzQYGqs9jlzO1j1cXgyAMmsIAxLEEkgWgIsXZue9+Ef2hnD1aXtU'
    b'pN0u7koCAznQMI5YPBCh3lUe8agJw7sNuqe4nLfei/uRFziDUSTb7hY0O4+o5CDNAfr230buxJGOxTr8cxyZ1D+6wRVij5vVpuqj'
    b'Hd4YjvJeUL0J8JfB7YLTzUAOyKuhSyIi/4LZYzvO2iwv2hvNDWilMKu3N5ubWCC6qtWz5onGD4xBqTd/S8+fFjccDmGhg+kyCRjv'
    b'/mMhk7y/fKmTA2BTY+TsVQMJI3h21P8uQUt+N6Alhja0rzWUQU5C0qI1auqqYyJqVFPWJkwYlB9Ym7Ze8zHlYfuBJ/09ForjTx9I'
    b'/Awp5cwGp4NQhP2i/9dPPvAEcSy57TclzayTeG92b/euXzZV2I7hLB43ZigShpSprAMYKtCgtDCdyqoWi3wY1SxFGll7VoeZdT7W'
    b'mT78ZcwCyZJ8IK4Rodgv9AX2zQikjXL4ZIEUb2SL0gl+08RPZ0Mtm6dBgLKR1rRsWKcqTC3s53KXMmnMPnrCLn15NC8acc7XsmFc'
    b'q97TRB2rA/+Y9p04qRF2WS/ML6wngZWhUMcm6pxjXrXTlrHoG0NBTE8DfeH1NqXrSr1tVfWizWZVqf2RMCfJbISsJNSWEXKkPcIB'
    b'wtIeqaAOxdtxO/Ouwbg7xn2luIVa4G6OlTDTI0Qgjh5qot53XMEZPKYtjS7SwewzhOXZltsYZA4eleEEX6yLOd2FdHBDqNmA5r24'
    b'04lwAx2R6zFvOrclMAWl5bcoqZHv8TP8olbonwJnRFR8Ftf1VDoYhlmco087/zfUwTR3xXJHUMf/FDnS4pk8J45Zy21poGxyXKS8'
    b'H7fBS1I2tieM7GXZZwtM3VB/aQahohnsDWZfIXOF0iVzP6sO+qNYtg5sMReITX/EH3uYYfVBE/EtJdAgVYT+Vww8xCcyk7vbyIl0'
    b'9KMOcLOGOMKVVYExhp2AhaOIEk4F8lVDToej9nxmm5WIopwhRE/G8KsdUJMJbLkertCkFE2oAFM+mN78aa1+LwpxOalG+JQ/+wmU'
    b'warGSR5lxaV0XQr65VJwFLrWeRRrHDfR8rfWUg4lu4WlNSRbT2PbE9kpIrcEqhsy/ggipe/PE7rSsih6Un1bM1pJO5vujN6AMjkL'
    b'x/2Vst10fuOBwKFVwXeUb0ajlCn0DeYF3cG8MHnNnVYJVYOyBrKk3sx0Fa1WTA3+DbJGdMIG/yqlksSD2rwzmH2OqUSmPqN2G7Qj'
    b'dJyt/CZzu+G0zO9pQpxgEECML/4EDkVKAVIzRqTDsfHAjcNycLIcPNTT2aq73RCFkGpWV5KcJiWABo282ASGzaPiYgaskRWbgT8z'
    b'M8zSVUyYwkRQ8zCZT5DdLsxENLHlsdzXYMhnzLWnoAI2uWA6BFO9bTn7qkKvuSKbdlu1tCrpJh1adtXg4Tlahgknc7UE/0/fr8T+'
    b'3ypfyV6vl2R0IZUO4PEX5WnfLzP0gezM5wOHsa7BuNSgNOEVm7EIbIbYy3cmGWauRhZsCDWaW+HjUG43mN3h9RXJs2qcvMjSZNWS'
    b'sXUcpG4kP4paJ2IpVO7KdH0rvKiwaPcoudTStyIJSFhD4ihbMBYZCZZiGmAnZDxxO6dBzly3VlMHkkTofBq8AtT2Kw4wk6RF2fbV'
    b'adyYVM8ZzpTnb0XwkNfEoIbh7R4Ho89t9KCzG+UELaNc+354jgI0lO6fQhi2sV+rezLHyvRG6toSq4vbQpL1q1wfk/t1rjPl03Gy'
    b'87zr68QdzQoU9hepfXp32Gg2fjGKss0l2nRpFnx/2cxpXfAxTd9vfb+2CPq5PcqDq+j0wwostbO0329itS1cK3hNo2DxWqpmWZq5'
    b'YDKdGG2yo2y36GVl2YhpJXGbD0YEoBsLwIYNPHYFjrN3O3mxhskd6N7KeXBWnZEF5+xE6nNBIwPfglyemdC/7K4xOmFG0OuIJAa4'
    b'JoOId4y98guIOebeuhwhW4L8XQQAynVSDrErDcztzfRG8js6S6MtVRYdniyLJO6w3Y6GRd6q0l0USXEWVMDbu79CzbCHI1UI9yR2'
    b'pkogF9rkpfYSLkn1kVxpC4FmOSL5T5lBZmcL1J0h2oFMUF2UR5wq/KVkpwmCAC/JdM0VAhU3GCp8E1VfsQOM6yeks617bFiCBpkV'
    b'sVk2OLhlr9EwrrZ4929v72/v0vW2B3elJqvQ+C8n+ND8myrcOFgDDWYE9760hDOtCKzTQWCYpVpOQQyFVml7C/ipiyu3s0gsNDR7'
    b'PgzlpQb//z7BWK/ciSLOG/ft0+TyjCvMTlFpRLSwSdyphlbo4fbOnCsDTiyhLuROVdcAinY07qgjzpQroO1sB7EXQVz5vg2MOsju'
    b'XNYkyN5WjTOq9yPvuBX+Id9XAZmGdNwxrGhGxhTI0BIz+uXInagI434FNdW6DnFBo8Gw2JyhPun+HqZdPtzd++NTvAEIG2V846v9'
    b'2zuUUWXnawLcJ++aGZlKMMwLNpBH9Xw1Sw3bjVdHGQ3GtMObAlJLEbDkUb5DQP5Ux+RH6KAd0spLrpyW+F+z1AdTxESlE68pPGD7'
    b'jfpFLjFh4NJ26Z0QYxo8xwiaGA5Vr6MY7+H4Z9+UcVcCFcEedb+QEUeL753HfN+OVX69dB+Ce2jBoobg6bXq9qVDed2XLurV+cDE'
    b'DophRV6jdhXXhOmi4bR2a9CuZURFhPDsApnApBytVGlXPCw7mODaPkHYsuOhZY90O8pOCaKAKmQl7IDbhF+kP/gTrzcaMGYkUYQQ'
    b'zS4HKM15PJiSdmNsdkBUyx78wduOWLsuOipbpoN0LToFHQRptwvy3Lpg4spm65BC5Ae6QuMsqKONwyXHNNOMgraMCpo2LgLfdYta'
    b'DWnnVylC+0oNpQ9dENfIUO2RJrRtcdYOOg4uLDNx61Webxg3Jg3zVOd5xOkoZ2HMoIZUZ1B5mU1D8EDIFMLG7Gbp4LSwMx2zU2Bj'
    b'25x8f60rjE0udENs5pS6Nfskxm+ZmsvByk39MwjgNpmmSSVlv4EmVYTtRhmvjeqsQk8ZKwsq8xBIWioEFPstKE/QtBfB1K3skEMC'
    b'1oDm8VOJCzhzSExnUf9GzJqmmjdb2mq+n4adGa527AuFobYvHGc07CxRQ8cRjTsHMi3JBPabjoiYs3lfzhYPZhJfBbA8YDKBjfw+'
    b'2NQvnd2HEcmlfgxCgDI8xQEZuqYqJmaRAcgEBDNvIxqH2VAX6AuLdT0d91YjEjNOVvHgJkiMvsT9jgQzAs6l7bAfidt1/pV05qeX'
    b'MFViEG7Eg9HgTBZSV2/Sbbmm99pWeQwUbaJHin6BlT0cFbDdVTh8EOc5dC8XlAJx5Su6BCwShkzMxZVp6VJ2G6MkRgEciG5Rg3nj'
    b'm9cmX+2IIzexcoxIab87uYw4xvm0A/p8ypjTdCEjYia9qHmKkacpbg7Vd2bwzI3exWDkp5y7Kb6x9gMfe7G4IVape6tZOho6d9KJ'
    b'g+1EBm2udN0jTtpF3A1dc+w26KNWK53u5HwJxLRjRBFFXwnlGWpsHhcIkOkWpBpQtxHoYI6vqK3LfrQXaEcj0o0K+0rghAdfNTKc'
    b'TBh5vZxxMC+ZTwsyJ7CEeGMamZlkkzysoGgml8v77VmY4HUcHLTRKwb9M/SkELe0R8GbAPL2FS0w38kaxEjpt8Ki14CfQAf4F3YX'
    b'1oQbqibcwJpwA2vMoDe3hn8ZK25C/y5QMWwg/PeoNxfN/AB2EFQxpFQHa/MieB4NyblPNv1KAEPQG93bM+R8YkVH3ilISMzZnUac'
    b'SiHDEsYQf3i7Tty5s+Zfvt/PqzctyCG78vSAMm/XFfwYezhI7h+MvDlcnZuVDir5MkDH2OjzZXT1loaPune5dPyIG5v0ncyQNiuV'
    b'ikWqCC2refmyMSB1hVANhyPF7FQdcKZAHK8PzstGNrPajcINp1HFqJLfNJgNZZGamtRFS4w5iITApXgFNOdq3ZWL0JuJgBNYMsWM'
    b'9nDwvyplbsOAQFJeUrgiDomACYAwQrqtaummDkehVcWJKCuDajNWdCYyIqaoExNVS6Ow7+mZ75gJ2GnWhtFYZ+iqbYMZew1VbmYy'
    b'SgRm2mFGxqMdr6PMdsSlIR1U5b6S46p66sdrkQjTuCdPTgfipAlcjTMnz54zPF0sunhyacntlI4ZS4lk7Pdz1/RR916rzatWarJT'
    b'Wqp6amYNiJsbWvH55HrcoVQOcRppjGde4X4FUzxEh2xKyPb9qFuo5npljLbqAu0lKbTeSNN+FCaBbe7W0Ks4Ygo9NTaLu1L4UPQ4'
    b'b4GoRDNLUkLXGt5xKhBwlJfpaIrfRfQNr03+9V9EdI5Snp4/nDy4vbf7Eb1+9uD2+Nbn+va8MuIXjVCVO2E7M5Aje8QwB42lnu2z'
    b'9gSdUJleC5WgsuOHHnSankUX9GEMQjKsu93NKKfZm3vMkOloQUJxOfl4lhX/UNO3lbU8ozCSz/ROohQBNxRnBOKMcJLslRG1Q5lO'
    b'IFMFsIwxD4phsa1mhNorvJOzqAKUtLNjLZXzJ6pqLxEYtcrzZI9K+6turNfupVbldiqbHAMPXVwaITzBkKM3uOTMXtaBNK+T2e9z'
    b'cK4zplpsyQ1lBc3k9U7ncrkV7ZDPO2ggdbmcLp+q4lLWrnK+rPOek+DR+suoBmawbcvXmWah65+ESl2oYfjieljlVLZHGZACbT3Q'
    b'HXhHXqSvhsCkGF6cBu9o3kPRRnqaaK/wta8DX6LS544DyooXGTBGpAtRnuHrC64k5Mcvl4lcOhUDmmO6ZW7KXCLTESfLXt+wBdUT'
    b'kcZSDURH/XKNfQGWM3KmgB5hRkL1wexiMtDU6911UUR18qGBZQI3s52xZgbvQVfdh6DHFilMT1016HEVvrxOUvvZ3b0vHnBSrWDk'
    b'Rfkaq3fyIkkY+FObNpzI4BWd4+19c2bh8HxKRzvQMBzOqEmI/BgGZSBDK5rZVLhSNGFDFFkNXAlfoNNIxlYIrnEs32OBLyl2RXOb'
    b'UsbcnacA+GaIPkJBUhVr6vbIa6wj4R/jsQTyem0YZSAD7F/f/cjzxh/cmdz7ml4VwPwepjitQwBzwPb0jkatNBKiIxpbTyLQmwVT'
    b'1ls8dTA3ubvtqxd1vIrJEgLMrItIvSbMtRqFKUNRwhKzlxrROfk13lmcYTFkbBQxOMjNwE0BgN2jRIP1WGOtZE5X9Htwb9zM4HMt'
    b'q0t9aRFSEujI50L2H9BMqQfD6k3KtNAN6EaZsQMOImLNuXTkNKuiT822DHSLStWld5x2jU6ranWxiHX6pVHSFE8j0cLS9xp9ox1W'
    b'V6yIi+Jc+nEuD4keBNDUe0SHXQXSjijOUB7KRWtgTRAvNUDYKIq42RpbFaRRq1kzCHJSFL4kObQlLtHUXV4i+ob9aFF3yg+S2q/v'
    b'HTaQKV/Lo5wDVltETU2ycaMIrmLMew1f+lEzJnasq2cCm57pEWd65DJ6FQl3MNSlFA0CyVd0F5XvOVn3nsRBxJzBnwzGG5gXyuDO'
    b'A+5KvcATCJw28Lcm37ssoEe3dscUlip5lUb2kOiabLGpqUXG+QsvhWdfVmMbqE7zxoeLCL2mZefYWOfxYNSncIGRHO8Z0tA6rlVv'
    b'MYinRp07iwYJ7DSzC9UJX12ZhnRY8pMwKUU0RIC1dBydC14g2VOD5lR5NinStwH/4OoK8NmVpt+O8OK0ukNbcp/wQlpgHbvzXluk'
    b'jPZFeUiLDit7ghUVpWhS6cmzR+hoi1fWxzu3KK+G75hiEsZvrtPTAPf+TH+u77gpNox6+UFewSpXok182cpyU8XVsVr1g3QYCFeP'
    b'0hmH4epFGvVSco5ha+O0nJ+iEVLArbTeoKkbIr88kv0ITd2U/GVg+QzNixzOi5R/+3CerzCYR/PiUoORk6OefPHUT8qXEa+6eOIH'
    b'l5kzhSr+QVXWxOrStbQyaHAJMHnRCmG/go/rVb3T26OTFXzLn4xaTCqdejMB54ZRfYJtFGG2GomIctUthYrbKOrBn4MQMTJb5WON'
    b'XuSM5pgrcgh6b0D+PyWAi9MukGwIRKdbhX6rZtDDz3vp+ox/lLymA14wdk84jDGYhw4YhUdisKM+eeamsSbaHxEO+LzVSuLHQLWD'
    b'HWFx+iw6VB69ecvJiakry9p2zg6lg/H8mHnzmyP9B3BBhYYrj1Wkq6t07zEoHaoeojte1iaryuJ8QaZUaU3VTGmmUTujiITOw2is'
    b'krZm5mocGzeTPl+49dwBCT+HTlVQvipfpjRvOxzomsoVQT8r5CegyY65+u2fgvqmMcJD44Olu/J2is70ZdGz1W1VXP/w/WZPko9L'
    b'y8h9yyjbC6IhjD077DZvW3vqERNhtpS7RmtSsZs05a2zMLrGH/bfZpP1MIvegjYf8zRklXpBwTwjJp7DHpZNcVLXjkFdO2rGK5/G'
    b'eDV7ELOX8kgmpMjSMWGOHfPoLXkgHBh++GgPR/L54dbBMEworwnUTwFuh3jL1RslRdwnaMqMQ2sUXKv2ldwLkxTf+fHSJGocTisn'
    b'IubJBx/t68fWvbeqG5ha5bz0S4m8v/SiHPk2q3LVwYJD8jwl+0rpC0zJQtA674VtlhfqneafXzq3ZLyqp58E5GBX2UhZHiJgHU3G'
    b'sN9P16NOi6wJw1zUv6TJ3Korq1G9CUjmMlYwXwmLsa5NZKwTW0D+NWziVstlAJknoKZIB+yEriXgGQ4UsO1XitnU5aP1lvloJB0q'
    b'ar7AC44gNtfT7Eo+DNtWyEvIfSWR5bmnfpuDU0xUzECGE4ps07sqPDR8OaqN18O8IEKvyjzyAQe8QYWian4qKjSSrR9K2ExD14nC'
    b'szdHT89+8rTstVEMldABFZbn4lBh6ztbNZzf/wNQSwMEFAAAAAgAAAAhXL22AHiZZAAA+GQAABQAAABhc3NldHMvc2VvdWx0ZWNo'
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
    b'yMjIyMjIyABTU/8/bwsWV95z5JMAAAAASUVORK5CYIJQSwMEFAAAAAgAAAAhXIjN9nAVCgAAlCAAAA4AAABldmFsdWF0aW9uLmNz'
    b'c51aW2/rOA5+H2D+gzFFgXYn7vh+C85g9ncMzoNsyYm2vgS208sG+e9LSpZtyU7a2ZceW5FEiiI/fqTPA3sj1ZkMvG3s9o11b5y9'
    b'W5eadAfeZI7lWG50+rj++ssLe7P7I6sq65K3HWVd5p4+rL6tOLUevNRPA7aXP9gdofzcZ65z+tjnpHg9dO25oVnFG0Y6+4A/s2Z4'
    b'cj2HssPuwXXc0It2D07qlG5uhf4jPBPXddnzvmirtsseWFmGZblH/cqqfc+OnFLWjFoV7bHtButCeX+qyGdWVuxjTyp+aGw+sLrP'
    b'CpDGuv1/zv3Ay0+YD6/NkPUnUjA7Z8M7Y83+QE5CY8tDtXEP+72DMfyzPxFKeXPI3AAmFBWpT09olp334r6973xY8bw86YNTuL7n'
    b'KHvk7TC0tWavwHeDQNf/6FmXElSze/5flo1CEhDivkQhSPFA9vNVX5CPS0pS8+ozeyPdk23XbdM+78X4O+OH45BFjrOv2ABGsPHQ'
    b'eBL7xQlCVmsq2LwpW8OOhiE2zIqG8+Fo4rrnA7gwpq4vj4uAJldTEujS/I5/rMtoYLti5TA6jrSdHJgtB37mh2S1Fb7nhFqXUWJZ'
    b'Fk7KxtOBBFb188EOHad7/GPDOWBkYLBXda6bPqt5U5OPJy8CFXYvcVh2z9Y45oiLgIFx15oMxXEn9gevbLuaNAWDyOGN/c7pcMyc'
    b'yW22PWa5DwTV7D4YIKSaAwWCjp96ZpHBSh6tIIT4iKIgSGM33w0dacCEHcyzIufxeb++Pco7VmB8Z/KUmtyjvzrC0d9wxFg4YuCj'
    b'I/ro7hjN9lH6F/zwz/ytY/25GqbbYrQMILyVuUAW4I6zvxnQOekZyhe+JxVE26JlMUJH578VFDDACfzbnGvW8SIbSH6uAJjgvTeO'
    b'5en69kPXNoe1dYIQpIcvAchPnEn+aIww3DJGwmoVHUWcJ3D6gX3ApkdCAd8Qdz2IfeuBBElclr6hSL5bvAhkrkh/XCvmoVnwzlBD'
    b'Qy3HuS53nC4jTVhUetdtAeOcyI3dhC7m2OeGD0v5bjiHP/Fzv4jGE7APuFPeaHPhzgzDR5NxIuqzcP8OaGDnHSOv2StjJ5tU1bif'
    b'GASbNSpp2UN7ysh5aJU/iQHPgyymzy/5oSAnDAxNGW+heJQnBTVdexSMJ+6nTJkInxWLNbdFD8XjqZMpNUZ7wZTM3S8xQ8+h3pR7'
    b'K3ZgDQBcxXvQdPisWNa0EAIqU0/RM8fNHZzr2ImR4cnbzeAGyPYs1I0QzBMdzBdGycuCMkfXquJfp99x6+Vhr4st8un+BOSLC1Tw'
    b'4LGijL8O3lEn2i7IAG+EY+VVW7zupdh0vo50TjSzwSVq9seON6+ZOijkcB2kV2zGCQWbKULilCX4gsDpOGZBGVph+ChTNwa5ts0D'
    b'KRJSBuJHXpMD038Nk6JkoUJs3vd6ohC3KPKmoY0dJEIbL/H9ILYwm6lnH5/9MnSiVHsO55SkJbQbiVhSmA3WQ1Skw9VUGNIE3fKO'
    b'f0xofp+gjd4xkqlkCgwppm4pW6R4DA3lDnJo5RJTeOKVq+DBZ11QPLmIdvrCL0LX8J1Q57sPTu4GnmeokZ9h20a7RhHHowwTAPyF'
    b'ckg+NVoVFSFNzTDVgdQPN+X/jWFknwC8e0Z/DN2Z/dT8zgv9JKBzAJaYoTQcDFVknCqMNxlaruM8qgPA2ooAbcnUw17eFCjRnoes'
    b'5B+MfjumhZBhpFvimU6kEe0+knLMwy8J0gAP851IqcLVMnRffS/QoAMoLY68okp/z3u8LqaA61oY9lB2DLwASib3kp6xSBJxkS9v'
    b'wVXYOTMAXTTuq7iE8kqJUAZ/Niw+3YfDSElMTfuaYHV2c0Nn5Ryhyh6eyF7BFFPkg/dGxN4PThQjy6cl3VKMIgIbsdvVEACJF6ZT'
    b'uh4nzKlPnrH7fej+/NeER5jUF3u4FGrQXLEkTHUVyVllHELVKhjU9w+0CVA6MuAFvR9hiuB1mI5FiXSDQc4qjUUbUgkRzlsmYzEW'
    b'vFdjpayVDE9TYFAUhKYKEzuIZesyahHdr8OH1upwnlZLBOmLrDNikjrGW+jg23K2GHneTUlhlVK3K3epJjd9VhlPgMkClKKSJozO'
    b'bv83JQOxRxP9KEnVs38DbtQ/LW3z5RaMkjgR0dgdfLvkktxO6LIenGFGcgjF+GV5+HbcuWMp91fNoGp7mtmN6zn4k0WA3Ijh8Vgx'
    b'NhieL2tZpptsqbOAjnWNFogaLQGlhIjrlyLQn25LQThZC/GEEHHyCIUsjk4+xqMHiTziNnBruO2PfHgDlBUmp49GHFyMpgRGtUQv'
    b'04RGrGzF00VHyBWomrYWDF71w1gFlTWj9iv7/D4BvhG/SZFAMl8DyoasLMsZEDSG9ZgEr99+G8ltPJPb2KAjNILCzgzONNWJ1P+d'
    b'yQ3YC7+d2qXY0UXGl0Vyx8IKC6hFLhdoZazeyuZu8mhSgL3WaDJI5JcZ/14Gc8NkYgRpnhbFPUaADZLbJe3CCG3PReemY1C+8Tc2'
    b'lcUh9Zgv027oOaon6SIspdiHwPr7+Q/gf1p2ueldo8gvcmwBOZZoK0RZAtS7WpmsBqCvJn1pARkt2moKTT0huY1McXo+UGbN01wn'
    b'WmtG418XW33BsBaA9pLGymbfuaf9otOgYIXbXfsu7PHKm7kRmVColxMjhoX9xPx7FWUq2+MkSXxG3UQ9OdEzOOKHahXxpmeDJQkc'
    b'kICUAG1YS+PflRbGQPaxsTg+3ZMWIaAQQ5rwW71tr1k0cG4aw7y63fa0Ke3XbABM+UHZIGb8nOTSsPDumOFLOfybctIITqhI55FV'
    b'J60HFc7NBSOQvAgq8ehGfwXQI6eO1ryKRx8TIvpzDUIg3xTnrocFp5aL9CIxDxK5YrTzElp9q/l9rykkas9oqo5Vj3Yp40/K3zb4'
    b'drJUng7LDnkY3K5xaDC1IeVKOn+V2uIcrmvQLTmcRK6iIjca9tO3nWhUVHXaUHmkKCrjr0Qm0UxzjE8MAmuui/b+9789SKtb2ptG'
    b'J/qBdMNerrJFA0NRH9XSB91RgpySuX/Y7rKdq/8olQF/z6Sxp/7sjVm+0UXV5nmL3f4IlK9gL8/SPXqmWrdaTc6t2JGfzrbuA7AF'
    b'7+PXX6zJGBsXMql+0RQKBRewNhpXayp3vdl30ppK4/EjESqp0WVahetWlwnS7VaXaSV/o6m0KM++21tKVyBk0N5tsVu9JJUAwjIq'
    b'i73RWYoDoky9uP4JbnHm6UcB04f+51yywJZm8BpLcNq4QqzGJauW4HzDt3pAyeN1OUdRwo1SQhE1szxYcxC9r6PUWHzB3NpixNUN'
    b'H14grgJFvMBlQ32GLylwDhi4qZJ1PcABPRdQUNStoJhNa8tfGFhWopr22Ws3ffS4kIbX4n8MZJg4z10JfNJ68YLeYqRnNhQFFvbL'
    b'r39BrVJ2pAZXmSdeyq6tLy1SwOEzwwbl0E6v7hUj+39QSwMEFAAAAAgAAAAhXFJjPF6kDgAAYCoAAA0AAABldmFsdWF0aW9uLmpz'
    b'pVpfb9zGEX8v0O+wIeCCzFG0FCMvUmghcewkgCMHdtAX4VDwyD2JNY+8kjzJqiNAdZXAiR04bqNaBiTXBmzELQxUiR3bQdI+5KP0'
    b'Ucf7Dp3Z/+RRjoAaQXTcndmZnX/7myVt2yH+aXL1178ixBoVlBRlHoeltYADYZYWJQmDkq5keUwL4pNlHCdk2epl5arlEmuy8/jw'
    b'x11y+N1W9XzP6rpyvqRXSjb/6ZfVFw8nX7wcf3NzmioeBCsUyar9Z+N/vay+2WolG8RFgVTjfz4e3/6KAKUkQYquoWxEizCPh2UM'
    b'T6DuVb5CREsaljSaB0E3Hlb398j4+fXx3z+v9rflr72fxg9g+Jt7k3s3SXV91xLCUXQ7Y/W325O/XJeMn/21+mHPZAySIB8UmlGQ'
    b'3/lKLAG7/Pf46bPxo5/I+NpLkzOnYZAkTZGkenhbWGayA4M/bFd7jyXLEHjiAjYNXLUNVbvXq5cPkAFWAvlslfq69ZX6cyj4/s74'
    b'YGt8a7u6u0Wqe08mu0hS7e+S6sHB5O7Xk1ufH764r3YahqM8CDcY43b13TNTlrCoEIIMm8xd/VEaopcITeiApqVdBisuCYvCRU+W'
    b'MOJI73HPxiUdgEejLBwhvRfmFALzrOZ2Fjh53Cc2rOMwDi9MgqJYCgYUeGHUpOFiyGu+T0ZpRPtxSiPBhdF7Rsz7UqEF6Z5ylKeM'
    b'jo1s1rYzpHkItBDW9lqQjKjahWBbGg16NPfi4lycwhKSaJHYc7Oz5HXCn70yOxdfoZE955AOsU5YBIz7362vrRaJxWgwCPL4j9TO'
    b's/WiYbWVPBsNWSZgws7PugS3hn9Z6uEPjPD52U2xu36WM9MALyxHsj6prcpNB0NemY/KVWO8JhEEIk2B+8Ifa/CDlwzcCKsNDvzS'
    b'c7wQ4CTLdelL/Me3sMz+dDsdNbPJf2ya2wUvQqLjfi/0fg+/PGbOwuZrOF5Oo1FIbRts5qaOfxr+dlJ31qm79iond+Vymy1WH9Cg'
    b'GOWwdDl0+0NXULorWRY1fdBPMW6FZjOkHC7UZufepWmGof0GuL8cgr/77H9pQym5b13MQLSqT/3UVSUH9FFFBBY8KYW7cgmjXLB5'
    b'W4h1XJb/UqVFqdJJNTRPloIltY7OfL4C2z1sEVbCVeWexYQjHNZizTBbzfLyPGSgXWZlkCh7FsMkLs8HPZo0jLpKg4jmvqweFn+2'
    b'XIuuzfDVVBBxhjIuE2rQvwG08N/hwd1qH4rcjb3JnV1ZuBQrY/KC4ZCmka14e4yVKQoWgyX2GrLitJ9pUUNTqxmcU+T4MLV8MQxS'
    b'JsHYvEumpy1+pBCrw402I4zmdLhKyk1NVlCmF0TwQ5wAVkdwMkZiWx2jiompk3y7HcuxHKk9t7nUn9nKxR010omTteVQUIarHwUp'
    b'TUSCSrc3fD1EEm3PgjJ2vhG2RsP8KDBOVwxnnxIGkyjj8ADPtQfoeX2ga6hya5vN7uyOr+0uNn2Ller9uCx8rrOHZa0jfrPJGjmU'
    b'iFFSalWieI0rzicsbSt8nI6FMs/SFWOrMyk7QCzXkN4SHUBewMkHEM062RYJPU7D9FVLqq21L8hVnBnBucUSZ09HAt8rvTJMgjRA'
    b'5/hqLSl60QB5BIHcly/hmVQH/+H5Z0ISq6PYeUgiklDuEdzoJatjOgFJEU9JlPTYs6T0+eNLx/FZWKm686Ta3iOHT78f37or1hQ4'
    b'BqPl8Ol2de1gsnMfoRup7nxW7d/0rJo9gjSFpGHmaBYDZqoYDGvYrG7MfrwC54tm5M8iewH7XI6y9VSFD5+dCh8YDoOhyBZMgIaZ'
    b'zbxHeCd2efjdweHTn5ruRccXLZHMxpUm7MkraPl2Ca1EbwQYxwJ4EsysxlFEUQ9ADrSRVAldAb312qOEL83H9S41OFkOk8JNsDZ2'
    b'EaToJsWAJEBuJxRS1p9diN8SOAL4ugtxp9MCXVB1rUOsd0fgr9UBThOX4ITHTxWmR2OqkM7AB823KX+IjcORp0UmKNMAPzg75VOh'
    b'V5QZarnTp0PCzw2tVOP4MszRqSczEe6QklELObfZFm5suy5nkoSsZksCUZBdXkFcnRcuX6hxYDBefV5wSw0odqaI5Gt9qERD+jRT'
    b'3SPvG/mU7hhhmOMkfYBWuw95M2a0nBw/IY1sfxirQk44I7skNtOfg6Fzc1yAwEWcaHJ3hxE1e9VBFtFEbuhqVM5bkHe46LXd8ZNn'
    b'lpv3563xvb3xlw8nt56M71/n1c9yB8lw3vrw/EeWG6bpvHVmacnimApjfZD14oR+yIz1noDiVpiNUkhRRRRmgyHkZJGlH4IOjGI1'
    b'yFnXX28twEvFuSy/OErtfJSqlME1NNTGpmLI//bZX+nNUcq7BA8S8WwQrto2e3RjfefAQBB0FLKbkMsCzodFOz5vl1C4B6aPluOu'
    b's6BziCYFBZntZCJgG7F1BG7XuiY0XSlXFZaSYVhv8pKsfJ+hGrsBVZgddUKXQS8RNRt5dNVDsrYiybIWA5YfcU+3SS2qx4/uQ2Em'
    b'zbiF6PTI4cGfoNv+fHxzizXqz3fwZJs9MX6+Ndk+INBdnqjufTq+cX1846HXAph8rhNvqz/G3dmOF6cFzcuL2bpdZ1hfNfAtXgRZ'
    b'SmdYGqe9IsyG1IfQS6wFJkAWA5g06rks5zy9XeP+htX15WWraQDEHvyYOlk/uFnqtZgGs1A+ah5OaHW7xkEgOoXV5t6cBQgMc0OS'
    b'AYaPRGyQqGxPZnEe8Jpimfs06i6XX0DloS3nbHAlxmOWzx//hDXNXMbhZWZWaxbI3sT/YWBYYAS+6pG9CHIamuqNMz5nwfQwZHL9'
    b'uKiF1jtZtAHhJPKRTR2ZZBeBAS8JXHKZbrgEgCrNgzLLsTWHdjRO8aGRgmXk47UCD90zNElsgLM5Hje+4j9psMtWL/KioAzArB5d'
    b'Q7k+iKwFvUBSbVgeyEXqqjzhxEf0jkZ/xTRz2k5wpW0HMHzH0LjTBr5LOHAut+jGxqEF6AV5HdvoJhcpjh9PsJBXlBsQLOtxBLli'
    b'G5otst28DjE1Pwu94glrgS8urACsjja3GBSWchlle71lJ+XHWEvtgqYFO5B4t3LROJUE6IYoO6JXBKtDKgyCNGziz+ZtgrYeCp0R'
    b'+EUx1RvfqTZT3ik8ODj89hkW4zexh+HlETuIw++/sqYdji0bjCGYmYHQgxHEHfeekGr7/uTP++zSV1TYuvLFegyNYav6UVxAe7Gh'
    b'FJekDW/nGTulGCRkFaadrOWEAuW+HX/xSOyKjA/+Ud3Ybxh3LabreJkKUgofCjrHGmCmFy/H93YnX3P8JI9KvuDkNkC1rjcIhra9'
    b'jLnPob7jn24U657eNShZZib4XSA9r9zAoi2mcEAn+bvcOEaeQ3B7QRSdXYP1zsdFSVM44a0wgdpnuTYKryMnxlpspKFYCsrapq6R'
    b'yooy+kEhUfV6TXSiEWFbh8WjkM0q27KnX/BjG03NiWBmvPnCJpb7EdpjNH2jtAQ97jgOI9X5i9F9fZd5DytgwTD49vjRrlym5sEU'
    b'kO6xHYjEv+Q/Bm+P7z2GOafgMeMn6EN0aN2B3HzH8J4GzGodDSqwIE1pPaWHPlnB2Aow9/zTvTb/Acjlnc0lGE9X7Gmz+NMiHKdx'
    b'LBu7nsawJsZtRoMJTwyIy3+qCo9Prwq+tqtX9n7s5hYWO33fU23LO5+fXxi3OPgmUNzk7NbrUBu85eocD95i9L0K3+L80QCXx67I'
    b'Ut216i7IKGguidOIXqk3RO0wlBG+dWqR3yVDJs6g6HmFP/BJFj4DpplqwiO/sDBfk6I23aPwW90uPYBudUMKMFeHSWkUR1gP/GWp'
    b'h3wfvA6bAGx28b1Tv7t0dunShYseNF5gmTgpsX3zT8ORg5feEL7qoOcjv/lN7sWDIURRXpsUY46rhrqulireLxtif/vBpQ8uLB0t'
    b'VqIKPuAolNHli3anO5fLsDj2j4Urj29xIyXNMN1gYE1DNpDHDbOo35ODR1WM60ZDywNJ7K0cCGy5wipzH51kRrbL23i/2cwb91Vl'
    b'btQPrAgJU69jzVgd7IwZ/lpoygqg5q1RXxEwv3ALTHGABPUmtrl1rBwzANl5LMfsp8Ea920uyVGrYHXHUm+boKn20lDcrmE2+Pqe'
    b'ZVnp2v3kk6M3NtUA4uU7UtZE6NxiCuPjkbUOPd6xJAS0Omy4I/a1aJGfX5Aa2ANTmPdx7Y2mgo1oTy7DRJW6D+VFAZrYfDrD9a5Z'
    b'v5Wti3uAEjI7BovNdluqJP4T5EbgfAQjxwgeyajjwQyOFkKlM1BlKV3CEws7Emd6D+LWhse6J+8GO/yR3wY2BWCHKSS56tavzu/W'
    b'LoOO4u0HSUHfxqtFyc/vGX/hbon/O/Kc6LotB4QRqhFar97rssPBF8eFy78o4Bbhpd5cBdow7QfG+MrzpclrVA22gRoa01pmoxKq'
    b'tFif6cNb2Hkgx0LQn7MW7fYvIzi5+h7ilDPPvoNw5qc+tGjqZnzD4XMFDAoD5bV/R1AGcWJCcT7A822VJkNVCsTMdHqyzzI2xHsX'
    b'hofJeO9HMn767PDlQbOHi4z3m1FidufmSaNgA54ARshMnTC9JJu+DDCqF5ufUjkqzTcHejhqXlnxQIItROqKn63YfEtgwmLVIjV1'
    b'LVaz9TMMcjaaKwgMdS3NGcxO8v/CyLL18xsyHfMyjtVBfgfiv6a0XBDAVkwY47xdmBqfgty6WWyNoAjwG+sZjJcnNHdlN+kyvVwm'
    b'zGWquGIBdaeG3C2v23NYDeDOVfygx52+RzE+N9hsfmyRFaWvvrxaoaX47OqdjQ/YGQz5x17nzGRrNEcn6Q8c+sR+Ddkd0TzVov5q'
    b'/bX/pt/4lql+zQFpl7Q0x2y8gfjZG6S2TppPKGr+KC199PcI7qtvoNT1Cqqi7rX0Ny24GVH8275scbkazaYlGV6Ahfx3Mujqg9RG'
    b'K3p/GNF84xJDPFAXLE9Uo2XAIWnX+DIDaXMKYRbSM6txEoHvbaad6RgpwiGvWttyPFzdxyNXR5WG1GeV+/2rPMTwbdSmw+L7f1BL'
    b'AwQUAAAACAAAACFc7u4fzWEKAACSHwAACAAAAGZsb3cuY3NzlVnZbus4En3PVxAdBEgAyyOR2o0BBujPGPQDJZG2JrJkSHKWNvzv'
    b'U0WKErU49/ZLonAt1nLqVOX53BSicmTVfJJbUXaXin+nWdXk74fPsuhPqee6L4e8qZo2fRaF9GV+kE3dO5Kfy+o7LeuTaMv+/vRs'
    b'HbSXlXPhtajI7dJ0ZV82ddqKivflhziUXYNfMKS/xKH5EC3uS09lUYj6cObtsaxT95A1bSHa1Lt8EVhaFuSZhsz3o2HCaXlRXrvU'
    b'Cy5fh4zn78e2udZFisO8co74W9T9q6iq8tIJwnviRy/E9192z57r+ZQTd9e3vO4uvIWFhCUvb7sfdse4m8FuN/IS6i13+7C7KmvB'
    b'22m357mFOMKOzM09uA83h27m+SRQ35FbeBFBJb8dLrwoyvqY5hU/X1696PK1o3v68blj/uXrjQzDgRqOAhj3KY6r588sdH9CC+T8'
    b'ssPflTiKuujUd1lfrr36aq69+ezKQujps+i5+sibVjjKopNXyEp8HXhVHmun7MW5S3N4oGjXpoeLye1/164v5TecBIvqPgUt5cLJ'
    b'RP8pwMRHfgHPArmNrYlLrGd7+xieR+ETtLL0oO0LT5TcRscZtCGpDKTU/tqVfwuj2VBdEaAKKcM71IpPUR5PfRpS91CJHl7moMxo'
    b'EGfv+oE4H9C4zkkv8/ZMqxl1Rm7DjTzPsjy3bvTARIt9gZ7+4G3J4Xd9PUME5WnPs2sFrgN/dxsCeCDAdGGaZkKCjfBird8//rBD'
    b'4DkKcyHZEMPoIMP1KlSaL6c78QIiDvUeQ3g9B2GWF/kysDD2tVKdVm2HtVoI5TO/svLSHpnH/SJe2wMcYbeP0eTeyhxBsDKHrQwt'
    b'B8zUacW73slPZVWM5kiSPCtCg2TJy2pPyiWcPNPiHASH1/fNJQWvGU6i/qRQb449+bVFMPgT7z80KHD/ne5DfTGgwuVEbsNO/XjK'
    b'VECrMPf8Bw6Pm2tQatO+W5DKM0DFKwBoWXeiBzVbiG2kw+8RXz/KrswqATeUGLmO+ABRu7Ru6vkdEPlZWYkp9KcVSl9HlS1kWcE3'
    b'6OnaviIQ6QUKYToLYrotiVGfiO9935zhw9xzbMvigD8cfu0bp20+wQlluzSgvoPcKiHh2ffZXdpPXWuhJctWPkIo0qZAWNhHaAnP'
    b'Q0OcwfD6ZnfAvU5UcoC9Qy++ekcNpyjHIsjpGqWMCENWc223sfLICOUcoFwuIhJ9EFysgwWDEVWwmDQ8phBYRyCUyPB7ikR80yCk'
    b'v8ACbeRtqdMTOtHuwaRs8mvnDN4FD5zetUyHic6GHqWcRUVhvnz/7QBn4Wo72/ssiuPQzDiNlOjn1GCQsi6YVL95hVDf56yB9KUt'
    b'OASbTp4hIj+L0cbzWFxNY85Tipm7KHwBzNlZ0Fgtd3kwWs1+S8gCL04W5gQO8JvEhcYvhFJgDJRT16egOM9jlJKQAnGwjKiggCCs'
    b'Rwjr3I8hB3psNwJ94oeB5K6YKan7OBpFhd4IHvg5Q0O9Z/BjW8fD46NY+CIzbxwGGQ2DyPunz/QCxphUPC2jkXqmfft/C95z5Yc4'
    b'kDdn8W9Z/2XJtPt57eWvLfmlzN1ELuQPE7/w+T+VH2wT0Rzkj7yY+pb8ZeNUPBPTpcIVkfTXSZEiGiUqKQa/kRSBIjCgKJ8n8Eo1'
    b'KMBvPyHhmFiB91yBpQ4kyVHYiShrPJeLJC74jNxfS8gEdaNO2/3Z1MjXu904tJbZmxK5SmWPpHkkyjz3GgWFMtpicfFEFJNRQT+y'
    b'qpkK2ZYKgzXN87TI17oEiRXYBq5LkLP8yyMdwDZkhbaURtokyuI8ONhPUxRwfpVr9IAUznGaNjOvYkiGPKZ4v5e4SosqMOFlr2rl'
    b'CFrWyDrD/g0mLwC86EHJgEiDSVf9xmQD7PGs0w7WYK8OliP44+2XSPeQPeBrNonpI8biQLj8RmDtnkM/glxIg1m9FfoK+hZ4OqBE'
    b'm6G5HhCixwxqSZUGlLxAdhVb5EFfECXj+fi5xvhflFCHJY0ehnG5U5StyNWt4GHXs66dkICuC+nfwygGVSzDKhYSCPNjXZPmXkAL'
    b'wqipSTkJ1XhBQ5+SWJXMIRW+qVWtlOMg0XAV1XjmQcSkTPKdHlMZh9IiljlnOydWg1RlpiQJXSlZuBsGA7VUFrkMWWGr/R95lLtQ'
    b'/siL1j67zpp0j0JgzgZYQXGgmIul3OlZB8KYOPtITStpY3iqDIdpf9iaKDWADmWYMbM1NOcy9Uo3j0WRRPNXriuRR49kSxczr5zs'
    b'75RnfhQrLwCQz2Ihg4DgC2bRtFcYap2goJaN/LF7f3CmCVL7MD9G33HdhMRs+HqbqqF4ggvTY3gQAIZUQdUow0d1I9usG0NMkUtK'
    b'jtfKlqtw+qGxkXEg+rBXhZrdXQHmZDLRz+W7ffFGmgl/yNSjfJlON/aLVXJge081f1R3REumzlrcOkt2kavrFavsx2RNnqMs86T0'
    b'l7rB4nh9/dA4CTHlrjgJc8c6P+Kx4GJ5ZN829XHj0ARJtyp/VzRnOpInGWDDDI67M68mGpWxnBXJykcS5SLoIViibndw0NxTGYFZ'
    b'EjP2gzJcLVZ8+WG3dFZTMKZMhg8MlJNup5ihSWeqQyWF3ff0mev7I8dIeJ5T3URD97RFB+B6FCiTFja7S9vKAetdebUJwkYBZa12'
    b'aj3A6/oyB4DQpTEdmyZWz8RXhecySc4aTf68rQLUPPPjIS/wr7J7zGPjJBFZcH/6z7v4Buc7i46gz/St4GfwvraBn+iL78IpeHca'
    b'ikr3Tvpma8IBk97htLMA2Hu9tEKKtnNaUVxzUQB8KRepG0fPiDoXbzeFbroRRG68BtxUqyYxgn3cEV0bk7KWZY3hOy50ABJBrZre'
    b'qe83e3LkA8MC8/fbJObUuYhcjCrC64K8nvnXMJogkGg55z0piv50X5fP1GohUrNk3V0Z8PI+L3Ssbqg3TKoCwJ6IxzPXc+4whxR8'
    b'3pJ62AE0YgMftLpDhg8m++DFUtaolshVanki5NF/M4b2iqcSOhICz1v5snrkxhmqLT547dD5GrWtm8gbbx76rPOZVaT+0Amdt/AI'
    b'edAA3Vo2dw3mRmMjyfRDzUrTNwQ1LruGP7UVNWJoUuNrHhiEk6MBiuSviKjEAdbpqxajvm+ryaibgYeh/2d6iwoZdLdR21gNmGY4'
    b'UpsHvUcF0YZxj6N6QDcl1SjwhQty77FXaUQc5cLL1aVjt9PcHk8KXP1f5lHzcMZZfiobkFCk+GNgNos1GKnovxjXGwWJcXSmiavd'
    b'/kQI6/OT3Ul07Wao+a+Q9bDtvgzZgBlmwQxbqIds9THg7kXUrLcMQLS8egIo3ayjdg7fTKFDa3CLSvhzu5NVl2MuqIE7a7VuMGzF'
    b'od0l8CgGCPqUio5ABYcdGhOr3oSTGXXa1pxhOGNOMMKOHAWdJ5nxjGRYgqn5Nh9+2gBaFiJ9vG2i7EjEVEDHFr2ZGrwGMm9rCVbZ'
    b'I1yrWjvdmCMsnzN6UtA3KQCQ7665B9CbosyB9je9GE07lLBToSBZHnK7P4b1yfLfgMEBQLFwMmAE7+m7EBcIoOr+9H9QSwMEFAAA'
    b'AAgAAAAhXNyUZ5aJEQAAPCoAAAcAAABmbG93LmpzpTrbjuPGle/5ijJnnJASySYpUbceTsM2HMfAtB3YRh5WEDKUVJTopkiFpNTd'
    b'aQtwNuNg4gsyNuBkFmh7x4C9CRa7yKztOBPA+5L9k30caf5hz6kq3iS5J8nOpUlWnXPq3OpcqlqWFeLcJBffI0RaJJQkaeyPUunw'
    b'ezAwisIkJcly8srrxCHSNE3nvYOD09NT/bShR/HkwDIM4wDmATyDjhbpKJrRBBD6MEhIX0rnkkqk9Td31//6a/L4y7c331xKAxUm'
    b'vLA0sf7jo3xOIHoMcfPbD598dJds7n/++Mv/Xn/1NcdNw/Lcg483v/wFefL+PXiTBoA+KDiaBOfzKfJzwchKm/cuHz+8I/WkY9Mi'
    b'DbdLusQgJvyHNxxqLVtBk1jHZos0pvbSllSBd3ln85f7f/3z5lcfrH/D8BvEbAe2BnDwt6OZxrFpk+a0uWzClGVMzXaO+/HH6wdf'
    b'ZDj5mvC3Qwxc1LSR0LENs1Nr1tC6MGfN2sSeWjmN+38Q65qA29Ttn9iuRSwghKSaxFh2ddtt4hsS1pqccnfZndmaaU4bM60B3OX0'
    b'YiTVRBGaWnfaAZm7x20gPDWNDGSSgUybQQPkAzFNkFXrTBsZyFAI1foZA2hpjbRF2DODAPNzKlZgE/uWBZPZFDgATIHQ1tRsIrP2'
    b'sjEzSGeZI3tzYajmLVikOzU7P+dCNQHOWpr5IqHgwwpQA22tO9Ms0maWgQ8JoFboEt4iHKV+FBIayKk7UckoSFSydIMFVYSDcK/x'
    b'UzoDnxlHo8WMhqk+iqmb0hcDil+IqhwyaN8jMtBQGII+CtwkecWdUUCF0QKErUCecUi4CAIBnNKz9IUoTIEggDMIjhDTdBGHDAgH'
    b'VmW+Ybe9KFh30zRO/g6uX3ldZntZJQX7XhTLHLV/oi4HJPLIq8M36SjVASH2aSLzVQTLCU2fg29/uEipfKKS1+E9nMhLRXk65z6s'
    b'I5/Q8yrHc38EDHOpJAwl6sXSp6fPR2c9CT3bgq3YlFTPD4KeFEYhlVQIUdEJ7UmjRRwDly9EQRRLqsSHtVN/nE6lnqk37Xws8EM6'
    b'ctGV4mgRjqXKxJuRH5Zm3Nh3tak/HlMYTeMFXQnZgFPdnc9pOJYFu3MXVlIvxj0eYvog3IC89ZaIOPpkBWrJVALYmUa44HE4BsHl'
    b'kIdfMbiEoWOgqid+KIekRrqm3ra6pE5MU29YtgJDzU6ja+l2u5HTXhKNY3lBBPZcwqqrIv6Fi1mx0CuL2ZDGcqin0Q/9MzqWLW66'
    b'3EoT0MM8kZkRVA+8ZxHTZJXZjLkyzDiOI/kzd0KlbCa3fb8voTU2D36x+eWvyea/7qzv3IPv1yBs9yGgqNL6nb9UZl5iM0PE+fI/'
    b'KzPPS4MB1/2q5DFDP8RoHtJTEHouF45MhCd76MUZ6wV/IhugfI6nsycaS3r81Z8gazx++JF0KCB9T34GV9GnbiIzQPB/NgD+zwfU'
    b'/kDJwNnMJJtR9PkimcqeHrhDGihl/oWGnotj91z34mgmI6pK5H4IISPX9kBxbvKRyrAe0HCSTuvS44eXUjGK7itL5K9/JpLCears'
    b'OnDXOUCkiRyqZBYN/YCqxA8hR8PGzZSzy9gFX6wXrlT5p6oPHF0UyuFklNzisuzXdVs5CJVao2UU5I8aPctuDw63HCSfNrt2r2PY'
    b'oICCgNUxMpvvCuP54LxXSsKNPIKwQGNwEg521Dc7hmo2jEGvbxvw1szWECyVlSQo54T1GTiZ3D9Tz6Hu4BYulJHFMDqiidPPJRVc'
    b'YGACJjJS5Ajqlmuu3Xa9EXj3ta7ZsTwP39xmy6MNfGt320MYG/TZSgPSQxS7Q7uegdOt1mhEMUpd6zRHrmfjm23QzojmKBkPGNkD'
    b'mhIMcY5xiI8bZoM963UlEyDj9U0/BY05MkQl2bQadQSrNeqMZM3sKhqYp2ZB5nBknNJaykHrMKeB6wAdiKlZztvylGK5bEHXKdyg'
    b'p5mHVQBGyen3z+pprYGaZ29d9bzu1uRGp96pcYYVmOHG7huDunym5R9KTW8YgGNZqhgzBxogmx0YbFXxqlCDQcHMCuoEKIr/YfaB'
    b'YSCut5kAuDrw1DAy5tmsbJn15j5xGLfNNmqgoRTsIcFG3bQFShmjAmS2K4Js2Zu7u5PxKpx8fqbOzzH8QM6Q52dKXSJSnb2fK8rh'
    b'FomxIx1LdU4ItSiRF7JPPQn8EZVNJYtOklJxC+aTjtNSxNbhIfP2DUyohNVQjuQFmuuBNJMgOpVwsesX45VEeOLGL7a98hGe9x3J'
    b'lkg0d0d+eu5IumVLBzdvl9bes9wVlHNC1y8yjo/0TruHGtHNVh08rIYbhu0pvlXAmG1TUXbYKlGAyqQHSX21xdrfrhZR90gEx2+x'
    b'OO1IpmHs1VLuptK1sT2yIbb0IN543tDrSjtcmnrHzsfGbjJ1MSM4EpQbpNvW2dx5AHQ1bUwD97x3/QJ1oaESmPz1hlKzlVVyCAB+'
    b'TFnU7pWZCKN45gZYbtElhHIq7aqBMD08a4EmjH2Rw3N0s1nXW02me9OsFeqvW6YCQdoxNe9wB++U+pMp+Hx/UoOY0qhN4K/Hnh48'
    b'PRgc7CK5qeOe+QnfEfluiel4Af4tJ4uZOmfZEd7qYoG+P6jN+4g1UI3yttl2v5EfjwJKRmdoJzeVDXSb0bn4MvErxg/mbi27XnW1'
    b'eseCGNe2EAyr472Oq3e21JvFgex5BUdnOTfnnJPuVQuZJqz0FAINvblD4qlIpm7bGdY12vbgT0UmkcJv35gIINYk3Lx+IUTjEUhS'
    b'VjcOJjdvZ6VFPrynxqDBOK8DqnXFqSMKCihzerDjDHWajVgwArXLYQkaugSn0tiwLdzDLRzS9DSKTyC6ihR5VBrV+JBUhsQdCsW2'
    b'mvVGt7E3un5xuoIf09VtdQ6lII2X9LlkDrvuNRdEydql7+5oRBxfJKmzp/QTjNkgadPOy0Ch9S1fQRdF9/Qx+tVOC0cuJjrNllKb'
    b'Vp26WedzZgdduezJ/rMNiFhdYwilD0asoeti7KoGZR6HGxCHzRonZDcx9qJ7VAxM0Ba6H4Y0/tEbx7ewQwahoavKC0pR9aF2lLoY'
    b'bWajngtFQLXDBXo7nhPFQ7nqL4n/c+qAn5TVDVB+6uxveDXT7BD2w2q08P8+66mFGzFaUmZOrMJmbnwCWUIqunsc9aEA9G90W4c+'
    b'lH5bDRFUMjXWPP745YNmR4VuZuL4z3Yw+qpgKvg8QjHqVo897GzfsZXqTpFFj7lBGK1RlMiuUosV9M98FJtaPhrswsq4Uqtn6Q1l'
    b'L1ZlvuIGOKG3e3rDZqYvd1xMQYXhna0okefJa12r643H2/lQb2MgYZKy8LEXOweGOJUHMwxcplVaoDPqGrRanJQjJobXVgm87dIW'
    b'ZOgSeKOL4MhErnDNNMBdrNZzpmkS/M+PArVWm2idzrFpNEnD3ppsd+BfWfDhEDdWaaFWHqSZlNUAbfCNrTHhgGkrD83DMTQkXmEA'
    b'sVGYBXa2ChR1QwqhD6qIW9gmq+CMCygct8Jt7M4dCttk7C9hJ2DpE8UYBUkyn9KYVuf4mFSJbdhAM6hk7oYFCY2tLKkFAxUsL3YZ'
    b'm1X62Wi2QvadHQohMJ5iSCqXRU/nilpaG/4dSGIEtB9OqrB18eaFWc3ABcrI87MAsSanApVUwAlv3vt88+CSVM/YMzqoxowKi1Eq'
    b'p1wcTiHE7kkjauoNCokBNiD7SFR2ppFb6eCAvAhV3DmZxxF4ASXwkdIzoMrSEUhDwINISrHhiCOomVKVnNA5BKSQpFPw+kX4g4RQ'
    b'PPp0RQgd01gvmeLMkTHrmFbdr3XbrQMWEWbumWyqnCVxKqKZFQumoKcTR0Cw3iZh2auPUeUMSCoqvjWaWlKzmsqggoz7y2EURFvk'
    b'qsMBQ5f9I+kWHjRLSt1lzdFwO9F8R+qvnGli5UBsS/rHsjZo/ceQnhDDX1JCR9OIJsSNKYk8L2GdOJQ+CR6CoY6hbghTf+QGJBqy'
    b'xcbcspnR9CJ30GS6kzri6NRpH8LPm5BD4KFpSjV/iE5yW1+Zsm3DqMuuBg8I4aYGFGq6YbSFAbp1HLD0Vl0eat0ShG0rSnHCljWc'
    b'orv8+61CmHDlbMX7pH25YBEH8jUWT0DD8WKmVJINsHfE6w6Qq43cQuliWG2lByX6nrYP4WGmZ+qmVUpPvNFB5bJ+j3O3XzxWCkm9'
    b'SqJ1MUMOV7euXzC9Q8sBHTiO5Z/mYHWlSFu5q1XJTK19JVT5DHbq5yb3Ajc9rnLMowRwcbTd5OR14ZDXgZDN8wQCPWmzM8aVe/3B'
    b'lfUbmHFMveTmDeyG3Pil2B37eInijx2pJKVEzkyWsc4syMYSOedf5xY+bt5I0mhO8IfGWhHgwKXtMUthfI5vJ0zsLJGXAO0uAJo7'
    b'gOY2mEmbtMPSdpVTGOACFN6Ibytyq9vpQGT4kWn9U6aXq9xRN9BSUKGA+6ygEQCrrG4/tU4dx+6pPErPqsk2jqLUyS+OJjQVt0bP'
    b'n788liWWKTUPz2Lyiy/5GcTBM/RngJoOwTw7Ei6HQn6TAJOlbAsJKPBT/hqFr/Ir45UDVMqYfjhfgJuJGwlkuDzL06Vzkc57huqF'
    b'+APfUnhbCRUsQh00hvciUfyiO5rK8jnzT47aPz+SEQSC8Bh9lV9UepDfe9VxdgeZwvgAqucyCzM3HU3p2CkW4smomkxCGrBCwvMn'
    b'i5jyWoKNZppkH9WrNR792T6S1K0blyNp88nX6z8+2vz+beDryTsfbN79/Mm7jyQ8rVv/+x/WHzzafHKfbD59Z/3gi8dffUseP/yX'
    b'zSdvk817l09+B+MPLp98dBch+G05FAsPAaqavkai7gKW4ZUVPbx2cudVwCkDwztlrEL46hnhJ5/cW//bnSr8jKbuVj2GQ1LJIers'
    b'LkNwK9WFjvmtR0arqGemKuJX1phAMTOtlm5sKMNmHxk+7/a5pwnriXZP3TfF+sPKan5QXYrDY40abc1Ei5RPif1zlcl3LM6smd2M'
    b'9fLvR5+JqyvlMLqKnoQl4T//B3n86OH6s0/QK9bvv7357OGTjy8zVVf9QIidbxy82+TVH69Y1TGo3Q8GO3chmNJ2FVLkYQgbHFVB'
    b'UD3104A6fGTr9gQSx5arJOezYYTbBucyC+bXylvVwp7S348yfYi7OXHp6gbbgKHGpBTleXHWBByLZZEFfj8H6FBJgznFDJYE5Rss'
    b'kv9OTFmdnIVd/Q0ZK2DBNNt03G9AajLU0/M5pHMxezjUx27qgtXx4vdUhFHnJL+XvMIhArHVJNF29E8GbIuJ+EDWX30NvlIx2wk6'
    b'JIbB0pnsUBgwa0DE7+NIdTnra8K8r5krYoXPP8zj1NcCY3P57foz6F9+/+mTT9/PeMh4QyJs+x+W1t0j2pgmo9gX4Upwlguw+n84'
    b'17Zr/Qxyb9btsY6ycBVUpHIIAOWusFhkEfop7saHRXeGwpR96mqXVYF0GXE8hg4sTG/5SUqhOpKlUeCPTiBngGPlmfVIZzJEuYsO'
    b'txy0EhL9QN1pz0V3rkbVRjlZDJmWk61OHHqOpBr4/fAN5ijfEdgg4r/20vPoN6d+OIZd9tpLjZ/+5OXXX371lSNIxFEaQU2ls2L1'
    b'rbfMloG57n9+9zT4KTuQBwSro/RKS/Eb/yJ6oqdBAbP3ol2Un5mge8wqqUK47W4fevBsQRF9WYgVoVeq5pEh7OOqFnEElIiP/PdO'
    b'yi05Vh2iLc8LkCrNgE4Aa8s4YjAzj/jcK5dUqRnWX93JDhg2D+5t7t6XlC1ndUfpwg22jyN2wc78ZJs42dy93Ny5JP/7q49yxZQl'
    b'F2xWKqZs17hzNbePyly59LtZon4gN6Hv/v73ye5xyxzcUQAVka2yAHI/56wvaTz2R6kWRindEaFarKy/+JaFuQ/vCT2IGLe5fxcc'
    b'78lv727e/dP6vbvr9z7XyXb0zHnjlH5zB5a4s/7m7SolXmet790rKOW6W+3qCdWZHWJD3a7HdB64I/rC1A/GMQ1lBpzfhxT76oeQ'
    b'W5wLgBjTuIe9A5TXKwV/7+b/AFBLAwQUAAAACAAAACFcZC2SXlYKAABFIAAACgAAAGluZGV4Lmh0bWydWltv28gVfg+Q/8ByX5eW'
    b'E6PFFpBZbF96eVpsf0AxIsciY4pkyZEcvampNvDGWazj2IjjyqkCOLvrRdAqsZOoQIAC/Sl5FEf/oWdu5JC6WX2JxeGcy8z5znfO'
    b'DFP/hRs5pBtjwyOtwL5VZ3+MAIXNbXM3MtkARq59yzDqLUyQ4XgoSTHZNttkx/rCLF6EqIW3zY6P9+IoIabhRCHBIUzc813ibbu4'
    b'4zvY4g+f+6FPfBRYqYMCvH1nRgvxcAtbThREiabos81fbn5xR84mPgmw/eUfDHr+hJ5d0uGAvhwZW9PHPeO/Hwz64DV9PzDo8/Hk'
    b'umdk7/ezf3xr0NN9On5ZrwlRpiTww10jwcG2mZJugFMPY/DcS/COGtlw0vQ3ne0Es4WZK4V2gmhPinRw4voOWS0TIz+xWiiWcqnf'
    b'DFGwWgze4TW9wx0UtBHxo3BNQQQedVNf7Ybro2YYwfNqyYSbgyivaTFOcApB1511UIqlxdRJ/JgYLt7BiZEmzrbpIoJqIJFGycY9'
    b'Nptg1Noy7XpNzF0m1vFTZmUNMT+Enzh08DpCcRK5bYfkptRW3MTFPABr2ONYvFeC4ioPFRLv6UBcIaSBap1lqRVZPKxCVMPVTaXx'
    b'/ThAfvj/yq8rV8B5rbXGckslhFcCRcP+fLl6TbByvRG5XcnRIO4EKE0hnXyC2YhIFtfv6C/8MMQJfwPvkHqzFyVuCyW7Kv8+I/g+'
    b'JCNKfGQFqMGSdC7XTp/vg19+qylXmkJtSCERo3ZAsONtxGETtATA3rQ/oGfjydXH6cnzyXhE94fZ4x77/e4QNKQkicLmDJ/XGzYz'
    b'U6812OLFnHoNSe9DlK+sBSCAx7LH2fs+7Z+Dj8fZ5bVcMl90aY0swSwWR6g7xaKddpLwqhOjJjbt6Tff0UcX00djI/v5p+y7ce6E'
    b'rs9vsbm6QjFi0/Pr7F9j+mNvmXSRSCUV2rBN+2+yR6+M6fffTka9uUoUsEsq8kF78nYEETCmJ9ewMUzB7RkNrK6UpPkAxFhtNWyz'
    b'FbeDFMud8nzXxSFsXtJm82q+rarvwYA+GxXhqoGk/NloExKFBus7tk3xYBq+C6TVDgIAOcahRaJmMwAj0uxf2j4mlprLLbNESTGT'
    b'Qswdmw779O21CDdAhk/lKVCDHFBJgxP4xeCiFO8k0HMUqcK8CCLkWilkYBs2MomgRzHVkxTSZ9j04GL67NQQm5u9+igajtf09CJ7'
    b'dGzQiyf0xTfZwX52cLEhXdFsQebtpjFyYKViJ+UWlVOahcJiQz4kVB52pqseqzm8UQIA21//bsv4+vd10BqytGF/6MkLOhhmP7w2'
    b'6NkIuiDeIQEqnw4AkqPs+LJei+26d4e7xCBv8S5pHvC9O3a+CuUFF2tFLoihRrFL2oiel1WdBvAB4Dpf1yKAcFAyneAiTnaipIVC'
    b'B1fBIHAoU0VQgA6GmxpIMK+ZC5AGAR2+moyO8qaybEDboAJ1/CnFvAXgGwYBc332VOwYiyEArrJhEmDAiJM31wbtD6d/Oy9QwCdx'
    b'hX4rbhOcWDs+Dlye7eAb/TdIvj2F2GdvT8B+AB7os3ld4aPwg+sqa7bp+2OWztnokh6c6wrSOPDJKvEcGoFyawZSukrewvEYBDfS'
    b'zBnWKumfYVtNv+j1VupfyE9ivtXAKZnPTJKEWKymJ5f8LPJuMLkaGl9+NQOSFVaYo3tedxkDeiiNo7gdQ5sI56moqYqXRBFsPCZe'
    b'5FryLWTFkA5PjMmHj5M3oxl/GFNw+yi2ChfCiOAqC0qmkuQicS6hPQfoWrZavJ6qJXGmARW4UrgFLZRy2JzLNxB0aHMr2SKSE+qc'
    b'1DN9fAirpuenxvT8MPuhb1YITLmquiQnSrAlB3VS0jspuTmizRJE7N21hcHsqi99h+S/yxhaZLvHDsY2Z1rdvoZoxZuYJL4jYwAJ'
    b'w+u9AYiePhnoaBbz5OpdzLrDBnYb3VwDdJX8rM3WsQjsJbaqrlPqgQNPBBoamlUr5GWTt2Y5cGbNloGjELPEoo4VFxPkB2J/i04P'
    b'TNznoFFvdOLgb1WA87cq7cXbAr580kwsUOq7WNlLULirrGmTyk7zSemeTxxPrbiZRO24SuMDTuPDwfRoH/4c0n3oGj6Msxen0+N+'
    b'ldeXlyq+Zi/ag9I0k/Rxwlu3BYVxeJKNetn3/U+9p/TF6+lpnw5+mi2QN7LNlj1jne/FPPuydqrbGLF8uj+gg/58+zOR0ZJfrRHA'
    b'12mqkTiIgJbZ+G+j+9vmprFpbG1uGr/+lQoKHFSWhIQxxNztMSZXLyE6HL6dpkpoMLiLuwsSWnNV2xAFvCp02N2XKfLIzh4e0fPH'
    b'xqeHR0b24J/wU+WM+NcXLfbBBfgsb7ZKSVVkBKcxLUQVcuX7z3iFG+zxSPQH2UvQejU2ShtjLkyVGs+VBVRSLQnLKoRot25UHVhP'
    b'MzyB5osOPjJ3oc7CPshOrNxFV6hFGGFMEKBu1CYLyN0PoTFKS4l4A+6fXL1jtTX3TnK/XYFYvzgdQA3OHpxCY3XMDg307z3641/p'
    b's9eyz+NTR8eT/xxnV3BcG9Oz440CarOh0D1ErTjAsn5ESVplLtnXlehoetKf9kelXkxo2fGDpV1iWafkNk5lc5T57kpFknKKcxiX'
    b'LECRQMuXdK0GASYq8ZJdbOx4prmZyydFrgSA4iQ1ZwpT5bFUGaBMYQelZCFQFKgdlLimDnOGHjEocO132Ikjgm4aV0PFS2t+OGjB'
    b'QZGIPNCP5EyB5UZEHL9njlfqjFI0a7l6767YaKaA1Whe0QG3CytdE7Wb4joglwOABMKybBCIB5TvRYFr8Ssl0SMsIEjFgupoKzlQ'
    b'rxE5//H7H81fRnCmfjG0jgnRFLKjJ73oLTKRr2SZmaWpCEWXeCLYwBJbirjFl4nJ2x6cw2HDt1RNUZmbt0uQ71pCJLiDUVDB/fxz'
    b'iNAtLyWA0q/1pCiAL+xxL5f3RRWqL51wF/N6cXt1M2rXL7jmUnlFadTBibqDLd1J8M4xFY03SrGFO+A8uy3QVpS2W4xKykTImndx'
    b'Pso3Tc3TJMsnBugrHc9qRDzKa1aN0XNWfAXgPzeyJ4cya/lxhWNUP0QIS/xIZq8qBsX8FornUFspaiUpvmOC94urCfFszetrBeln'
    b'P19mL89lIZm1VyJG/inEaiTRXprfRs/O437IDZtTs/T6wqfOrS4lw6gpKEDLKS4JxFy5PKbn13CUVw1QpdJ8enhY5FJVVzhzdZ5B'
    b'0kNLt0jXUaFrRTi5/vxUtKRWwYPIgNUpmn9LWZSgetNanLuLS2XltDJxe9YGu0O+sf7iQ5kl754rBm5pi62HkfwoAgGTt5pQ+nhD'
    b'BQ9nl9OT02x4kV1eG39EHfQnPpe//TjIm6pcB1O4E0F2JbJKLPlqwe525n0TUbUEicV0iQcLcaO9kHUz+XfR5taf8X046/otHJKN'
    b'uFv6DGWo6XMm5tfNX3HNBsPW2TX0wewu99PDp+y+vV6Ti7hVr7GrbvgrboDUIV27E9KAGuR3B+x9/q1LXQWzPWciTCv/7gTExP7P'
    b'wO1b/wNQSwMEFAAAAAgAAAAhXF+HX7SZBAAAVgoAAAwAAABpbmZlcmVuY2UuanOlVktv20YQvvtXjHUISJuRXz1ZUYIekh6KpkYS'
    b'9CIYBS2uLMYUKewuI6mOAMNQizR2AaOIErWQWwdIi7bwQUjUVAf3D4n0f+jsgxQpG0GAAo69nJ3HNzPfzGZlCbY6vB748auTuDeE'
    b'6HAcvRtHhxN48NkGxL0LKfzrj+iHSXzag/inSfT+AKLTi/h0HE2Oo1/Po9/PIX71HX7D9J9JdHwQvR5CfPTm8uX3l/1hdPSmCEsr'
    b'C0Yt9KvcDXwwdr1gx/ZM2F8AKISMAOPUrfJCaQEFqRp5YnuhzckjSojhBw5hFggRYcoSwCMcmgFzpXoZVktSWgsoGKVSogRQDXzG'
    b'QXhAJemoklhtl7SOWwMZo+gRf5fXoVwuw5oJlPCQ+tKospoqr6wA2/OITf34dADTt6P4rB8dDqLzcfT8BUTve9PJ6LJ/BlH/GOJf'
    b'vo3OfhOVq3mBzTfWZXFO/0VNURntMZPFFzavF2s0CH3HUOlWdPhtE26pBCpr23BHnda3YVOdNjS+7oL4l63kLuFblDRtaotPo4Ha'
    b'XlIeVZwmXmNs1ZgiNv7rh3fvP/zyQVFc0KBKGAsoq0hLKfucdHQ4UblFITKB12nQAp+04C6lATUKCW0GEJ/14rcDwZTpu178bDAd'
    b'HUjOPP87OnomClEwlTtdceGwdCWRmut5Cr4F1G59lWNDPpPrUs4A/pRSu1N0mfxrZHw9fTrznJBhEckg/BZFfC2c0etK1uufTEdD'
    b'PTnT0Y9iLi77vfjnF5f9P+ey7aaIZkFZ0CCq81C+rRgvEfih58GNG7B4P2zsEIrg77m+y7WuaX4AUQYLln14hmOJP4B9gGhwIkgr'
    b'SDx5bYgYJgKOX47j/gV8HGDyhNDOPOKyRvwhWNPxAQaNTuaKdS0vull2zGI37KahQlvw2BTh9zMTnS9eOs5SXMptBxp6YjvILosz'
    b'qzzO7YZFITSz7JRkyGgpP67fDDlDT0K/WA08DRFPFuxJgCn4Cgpxju8o3QZxXNtnlb1tMxtY3smllUbPLcbZvaWDp+ZaXUmLlDhh'
    b'lRgG6rUTKAyWoQ1LCVhSw+iW+tpx7cRT17w6iVgBB1f2/x5GpSdKSRzUvH7As6qM275jU8f9JjUgjqoxpuXKtLIr1GjDTdWvBrH9'
    b'iotLdEV9s6rtESHQ/sVrwqoBJbM1ofbdnus7ks+FhtcszPgsDNSGRiBZXEkD5EsktNABacsXSh9vgXLt2R1Ckz2jL5eXZyGSrKUe'
    b'OshaVaR2yr9ENQg59ht1pVaxRdzdOtcs1B/zozIz5gG3PbRNrFLShA0LWiltwgYSp4XE0Q+UYI0KJ2iDQ2GWMq41D7NdUVVYhjVZ'
    b'12tqgc+bwrKp7Bp221i1lMzMeO9mzmkvVAmSi67+K3s798CuIRnw17ISknbTuKlTWkVeJPwH4uF/Uvbn/CjU2GPCeL5QHAczU6jc'
    b'vIo7K8cW04JVQcqcP82Iq6tvX4a3oGa73iaop8BQkG4nmHDRElYPPMfsppM7e9rv4cjoySnlLrbUTKs1KE6lha5p8E6TBDVoYctw'
    b'e8sxwMqRmusTp4BtUvaP6i7DXiktrNt/UEsDBBQAAAAIAAAAIVyJWajdnAsAABYoAAAIAAAAbGluZS5jc3OtWtuSozgSfa+vYNvR'
    b'EeVZ40HcjHHsxETsZ0z0gwCpzDQGB+C6DOF/30wJgRC47NqZh662BcpM5fVkyqtzXWWXtM2r0i7yknVPlmXbRWmz7IXFKzf0PN87'
    b'iJUzPbM6XjkJISSTS3n5M14xzgPO5UJT8TZe0TAJ0kiuvFRVFq/CjIUskCsJhQXOEz/KDsAtrYqqjl9p/axIrg9nmmV5+WInVdtW'
    b'p5i45/en69MWydV51mV5cy7oR4xfDvjHbtkJVlpmA7XLqWziU16e6Puzs3G3YcDrtdUvuE5wft9sI1w7vNBz7BySqs7gYOT8bjVV'
    b'kWfWIAvqYN0/t2ua5ZdGyHKoXlnNi+otPuZZxkopWtPSF9YBH/stz9ojUqbpz5e6upRZjLtpAeLD/6xsn1lR5OeGWbS1Qve75Tvf'
    b'Nyvig7oDCz86lASuK5edHajctyLyfX1YUJZkXl3a86W9xR0tS+uRO/GCjL0AR4dQNwIWe7BpakXu90H3sevDQZWmecHeD/jHzvKa'
    b'CXeJpaqVegoGlr+lQ01B9pHRbLMV/lSyYvx6zJu2qj/EQjfhS4v8Bc4KNm7iFMRn9eHPS9Pm/APMDV/LNm7ONGV2wto3xkphV7ST'
    b'ybYbzuaBoC54guVcn1ZGCFhHdzNf87oTrV/yEhS7aIQFKh0H6ewm/4vFaUFPZ3A+8D13S17fNh58XB/EC28sfzm2cbhzDrgRJBXf'
    b'ydZ1DwVr4bg2Hg/ltrdOELDTEjdP40Z2YLoJ7cBZIOULUqiilJ6R1KD2pKjSnwd5YBWEQU8zDhzHImDpX8nW6+18qspq89+qBNvT'
    b'ZoPfhEGUv64Sn7qMmCLoEoCR2kszCJCXQhW3zI8GjkAeZU9hScUsddM02x00dbimOlxH52rlnYwZVFuvffw4DfzA+a6H1GqXRpwS'
    b'zcX+yGhLbRQfRPrPt7a+sG8/rAkbfX/oMcISYPJuN0eaQTJxLMfaw0lWYcB8nuz3M+J501yYIn2PX2f4KeTd9d+jaJyAcxruZieI'
    b'8ASc793QjyLJ70TTI9aWqXtJnRMH9NornV7a6jCEGc+LIi6rkh2atq5+MuHof1bwTPDXV8F/5aLkR8uyAoHBo62WvbeddFsf3NZD'
    b't7UaWjZ2w+qcSyYr5rE9D3qKMWZfQhLFQMrpCXfLwYlkuZAPLdzfKxXSHuvaGmjzqj7F4hPWpOcQot4m2wAjXqzmIn8Or1pbb99Y'
    b'6SXJU0hhf+Wsft66G6hbm623IbrN4rx57o10pA3Yzfn2YzNZIOaC++3H2vpcPhujGfIS+Lxiltbsrbshq9tcTZ8feFvGboNTIDXh'
    b'DoxS+pq3HyL/16zJy67C3NB+xFsS6brql60tCZt5yE3ZC0Kb2zq7rSIpzSCDCm5IP1C6Gygt5+GZo7wjo+D7dQ1e7Vu76LF0sEQQ'
    b'IMmBlvlJuG08vGVBkm0sWb+tvOR5CYlQGYnq+nJvWMUbrKK/7prc4Km1DRqLwSYoaQgoJJu2zk/jsW8pX3ERb08oZ6zIAS4BcX84'
    b'CJSU421VcVo0qKtfRkLiochCLD7TS8Oyf+Wnc1W3tAQxf//JPnhNTwwYDAw75/toycOSN/o+OOKGhAB01hYooGDP29366kZ3N+52'
    b'GDBE3xitr4F7b2MQCY7Id9i4X1/3wb2NO9/HjY433YjJU3PJxZ2B3EmmO02lSW/r2qrT/LrivGFtbEfu/H30JkCnEwm2JLgG+nc/'
    b'vGpmbu7COpX7BTYbqjtWFdS1KsiqK7gPNhsLsEZ5ly3CCQGZ4DkYQAfRRg3F/mb9GbQIAhPFeYe3I3ATqIdBPXur6XkmIqy3zzGA'
    b'p9aGUllk6zimHETrFMD99k0VSYKK0KowNGhu4A+yKw1iqQO9+RMUjBV8qQiHI/AJBz1rCl7tgsjfpwuISLDFIj3hsk0vdQ1i9xBk'
    b'RQNoEvfXhTcMSLGL2I5TxaffPSzOccaOZHvOo7SvJqCsuiru+5noZNAQMf6ZwUmCeBL7HwsRe3+yM2PZV/ApOtQD3qNRtxpWQG8l'
    b'4UroKLiydR9D2dMWWqxBmB7ZicUZrX9OnEY2fguG9lI/CZhpaDgKBkXvIl6o6Qq1hLoDezYgxBnwGWhgfqqYV+mlsV/zJk8K1kF5'
    b'QQ3GruZjDvTS6aF/YvfJx1MqysssTym0iM20/1etoDQAA2AoDaIiR6WWUX4fjSqQAk4MIPLYElT+tIEInCmBP+Qg4Mcg2hgSyimt'
    b'5AJpq+wWzND7eZaykJOvGEUZAWOBmFaKlNDyDAhgjf7SbIoWjWjIHx9x+AF6pmDGbHIa1/d8X0a5uenvGt+gJ8YHgDRo/TGRgCYs'
    b'gUzR6xO0mwLOmSYT+co9qvKUE9pZyinnS6fT9k3rTZ8lJu2OO7UKmZ1QgiHsYtL2x6KeOU8DGqpT+q4bkL1xSvnKI5QXTso5c9J0'
    b'6aQDBcDYrP3Rj0Tk7Aebt2WPAXXIQ/TCRd4eOqxJPnIS4hFuHMKNvJ1PlVNmjNNL0YPScXb0G2p8NkASq50RwbezMazlgCTt8nKC'
    b'rjCNW5pcClrj977dgAMD824YgMiBDmaSjb8NXt82OwRYkKwd/162ng9idgE7qcqNaoTqpkW33VZnUZKUxSOyJ5Tqcz9pF/icVieG'
    b'ADovxmYI5Bb6wVUruT0VWCR1pk0zJ4Wrc1I46p3Qss7j0OwftEVPfHDGHkoM7tjjQzFNmGa8QHVOVc2Uv6hdSsvX2Ru/ZfnrPzCR'
    b'9B8ABEM6mAhgNSdaFIvgQxFeAjkjWWfpWJLqMPwSBaIPQKELSM7YBEAFX1F/76R0UbLXl0fHOu/KDiFC2N4xJEp1VOK4oOSPzPcJ'
    b'ry34p8ggTkM65gE+G+jfaSNGNOjJObEm4ecekUBHjBZagpmILHdjzh+o/RspPjJKH7KCfIsYtKRRRZCmR1pClmx673kYiypKyZRK'
    b'0ic/1xHQ+P/FpcsT7UdD/1RBdw+EeNXNryammkar7ZcjQ4/44dgjaWssHgobhY4Bpa7mFqHjaSQvRrsqJzRrOtN5B49DPOcajd7s'
    b'DseVdzgOx6ui/g4nWX/1OmtocJShH4m+mp0ZbZ/9zXDNBrG4Xh/MVDohLIJm7OnxkF+4PNKpxDyvVafcTeLBmVCUIN2Igzt3HFNu'
    b'oyvIaw/3K9ceRqzpYGlg1Naw4XYGxawpv7qOMzbpYjzSe0/QO485Loe+OcgixqdjbLINPxmcT5Rctkep4ucqy9bWKK2inyR7hYjF'
    b'A/GKSn7DWx71wyCaSrGN5uNT1/KkEJOLQBUi2GYSGdFX7aUvOGtoOqu4JZzG2GKoPBpK0a2L4V5W/AiytR+GuYeoD43JjrhpTx9B'
    b'TiqpQGkeLzkxtOXc7IFbXFSGe0MZ4uJ/fR1ZTOJPG8vkJXQF4IyuGM0E+71CqXKbAqEPbWfpPttFGlOtsqkFA+PfSrmPY3xBti90'
    b'0ONbaJIH4l1uBy2nRdVcaiaELPJT3j5SdU2MqgIbn43YSCeH7R3Z8+vT7yeW5fR5zBIRZol1N/xS4t6PI7RfRpAdNjPbnc97W/c/'
    b'KdCHYtcndRto3qiLkRmqy3ImjeP4Aum9UfzRRoHdOLKcPvh8MDrsEjwtdxDuVrnBQregMTAzakzufURnxNDPpOA8hD+/AG/ld1uk'
    b'KhPmg5bqtj/02A9L8eW+mPxqk6vWvk6eSdY1BJ47XrrqPWfYm2No5m5s92YdjDXvskyxxu3+DI8ttxn69K43dd8v6LRd7Vi/+r3C'
    b'oCRx845hyLu6087RvcjR+lMdYSukbLwtpdOw6uzwvRC7PsL1ivZpEfOMItazknByCDV/QAdSp6r9GyDepzxcs1CCLqUHksUgM4DC'
    b'FwBZomVvV4tgY2JqpEvdbni0ydAzmKcQo0RIEfofvBg9suS/9POB/iWEH09DFjnXjLO6AfVnl5RlYHFRUuXXdTf7kc4v898V/aLy'
    b'2XhnihhuvN3Ub8GnT+7c907ubZdvFcMwwrtBTNvTu8H/AVBLAwQUAAAACAAAACFcPqPStfoDAABuCQAADAAAAHBhaXItbWFwLmNz'
    b'c31V246DNhB9369AiiIl7TriuhCjSpX6GVUfDB6Iu4CRbZJsUf69Yy4JIWkfQrAZj+dyzplDy4QiDZiLVN9OT0gFhSGi+aabLDuy'
    b'okgJUaI8TXtxDDHu5bKSim6AFyGuLoKbE/Vcd5sKLStmhGzo+Aa3j8NwwwkYF02pnZ4L3Vbsh5ZK8NQ+iIG6tbYE3XZ1o2ngbZ0g'
    b'wZ+3TWumStFQ13GdY3tNDVwNYZUoG5pDY0ClhWwM0eIfoF6ABsPyAjZk+hW5aQUGrYhuWY7304PrRVC/RIWfG1oIpQ3JT6LiTj+m'
    b'eGZq96jJ/vbuWMXen7qXbT9flwGatFKLoUIKbKnOkJ7GaHNW5Tsvaa/Or87oYTik5EXvfwmi9rpPa9GQydp3Xcy2Ztd5I7AmqTyD'
    b'Kip5oSfBOTRpxvLvUsmu4VRh0Kwipf3H0u2gqkSrwWHGidyt/X1uvAjdHAP30yjWYHYKDZ0o2e7TTCqOdTSypR6GiN0V3Nl4mX8M'
    b'2DI/fS4XObIMDTsDqWg0GOousTLFbd9nB8BLcPpCVBVtZAOpNkp+A5kOHYIoHeIafUvbUvPjHHz9uTS0G1OjBrSMTkcLumFh4gOf'
    b'voualbAyCCOeFP7caWGcfrqIHuJ5uxZazycIZ/rElEJIB4fICdO7eRAu85re6vbEtNAPr95zlv4huD2bvqSC9UFIU65kS/BqLi87'
    b'Sw9Ev7NJwi+P5/u3LpbZ/p+PwM9intxRKzuTyxo+x1WrJO9y867HQ28KqWo6vFlK74iFlX3MCFqiJ4Aw/4pmaFlcdpp+zSRGDgiG'
    b'/01XgxI5NSzrKqbsWq9ic/oFzjdu5vm+m85CU1RwTQfJIAKlRs/C8XenjSh+UHVw2Zh5u2QtjTGGlnFLchuP43lzUA+hqUQDM/cs'
    b'NNchCacfO2ppOdnZ1+dssTJLjuadspT7w8oIWl6n3gzyZ5Vh+X2+cEDGvRBWq6gXHaJt+lbC5vsnCY+OYRgfn+gwuRo9JeHa00PW'
    b'Vq78OMpjd1WGg9ADW+AujpssyAo+M+nVDOv2gpTnsjzKtVCpZbWsdsxx3PE6pGPLPTc2so1NpsZS0ZwQZWbZZf+ly/7zeHHdFCPT'
    b'mFQrxQCeJQw9z2N+Ps9K7vIcIL2gosAwjQDDvCjWrgL906IeF2CL8ZtRHfz1zDx6shq/2itk3mlyFlpk1YoNXuFnYbjqFYsZAJ9i'
    b'G2Jao81C3tnEfpxxHiS3j99rwPGxswNngnWCA2jfP0/E/rl8txVLF18toyzVwgXVopcTYuJQ+OBQeDd6SNGio8dnpnp3axxO/WJ+'
    b'evGCl+Po9f9j9KKP/e1eAWxNAUoTBXg5cFLLaZrb5VwPK7L9YlYNiLx9/AtQSwMEFAAAAAgAAAAhXH4tDcMWBQAA6g0AAAsAAABw'
    b'YWlyLW1hcC5qc51XzW7bRhC+5ykWRAuQNUXJdt24NhQjMYxeEiOIezEMAV6TK3JhiktwV5IFQ0AuBdIUufScoj0EaNFLi6JIfe7j'
    b'xPY7dGa5pFaULBv1waR2vvnZmW9ml67rke4TcvmIEGcoGZGq4KFyduF3KDKpiBzFh0ekS5xEqXyn3R6Px8F4MxBF3N7odDptkAMa'
    b'4P1hFiouMlKwLGKFmwipfJIXIhqGSvpEspSFikX12nN6xlKfiOxISzwdROU2LmiegNtIhMMBy1QQFowqdpAy/OU6ER853q5W0NAg'
    b'TKmUh3TAMNac8qKVMTUWxbljo6SapCyQTL0sRM4KNXGdVkujCzGWzizeIGVZrBLjoowpYTTiWSwfFlaFXhJZJTKh9UVB3NJFijkh'
    b'ok9OnNvv3t28/XD79opc//7b9bsrCM65+eHDzS/vyfXHN9c/f0/g9fbHN3r9p7+v/7i6+fV1he1V2axiV1ylbEXgMqdZFTkp0YFi'
    b'F2pfZAoAoKlDqwD15mieQ7ldrWDUp1bKzlj0sGwBcEmiYNWxKxAmtFB3Gjw8cjVbISHIyqp2qIMlf6qA22dDxVxnxNn4mbjA1HVI'
    b'h6wDkfW/VTp5wSQrRuypzIGtryhwHfUzkbFVarTgtJXwKGIZwlUxnMH1njh0y8W34hi2xbEVXU7WSLDlkXaTjOQLHaStLHnEUDPh'
    b'CnXxsUc2HnfIDnm8OYfMqUqQuRkbkxc0d00MdddSeIwgly6PZtyxmHlyziY+SXnGZA8Jqu3NkKQUBaBxQMPERTFGhM+ysM+5VIES'
    b'cZxiMrG6bJAnVHJsOzBOul3IQOTVJJxabKrDhGAySL8L7eoT7usENLmesj6SBEXaqIMedIbIMyFSRjNUP0F5r/ZWql4g0VF9j6xv'
    b'bUEWt7/cAicK6npsTB67YMrzyQQLZmrn8oadcvv38xRxs7bTyZqnTwShn74gn11eTOFfGciU7MO7CXNzHYv91dcdS+7b4m0Ub2+g'
    b'eAKSLaA6vp2u8qoLhp7LOkUxm1ksa4ezQQscMF8u8QGNWbmGzkoumoHH1Qw34GB7tf8RlFiA434fXkyXtWRIgWNxC44occ5mWSu7'
    b'zgwiNFZLCqaGRaYd2KOpbquKrIZNXkVYieHgYsDhuDppcg74BPVfWIVZ1vOscWYi0uF5C5Nes1MPekw0KPeWth1mEVE4N3zSp6lk'
    b'PbvrjDFF1fCB5xL+lfi5gVuWWgxVKAZYbbt75qtuMM3CV8tW7TWES11xmOTT04UIyvNYiXyuudrrnTXnc2e3sctI3D37XYdjUcrz'
    b'875jDos3zFYZQ45lsZ0ybblxJJptfvrr9c3H93qzcAqbX3bw4KuhOaMgTxVclgqkXj2czGjS6cd8mPm/5nz60zZscmh4Btkx+zfb'
    b'83ZtGpbgpcN1eT/w+mJojTXBV6YNulcJ6x6h8YGa5PpIN9J54eKhb8Jp4GymWGO3QRWDXTyB8fRGDvrkCARZbLpbp7i6mXrevWZ0'
    b'fp35K6wx5a055N9/yOza5qxpidyrCLJj0cOgZxc3gx4tRzczitetbvke3xVlU2cZAec2MI+nUXQwAjCe2ywDjjoDAV8IsMIKx3e9'
    b'7pP6ymD0H2YAKD5iDQN3VWDRRB+YJ/+n+7N02Iz84Y7DlIfnpXb1xbLg2Go3baa6EJvnolf708QoVjdrH61VnxLwKRUULE9pyPYT'
    b'nkbwieVqLQ3ALh5DT0A0r77ZfAk9BBe87mX5HTbdfTT18Lb3H1BLAwQUAAAACAAAACFcE1IZWAcNAADqNAAAEAAAAHByZXNlbnRh'
    b'dGlvbi5jc3OtW9lu4zoSfQ/Q/6C5wQViQHJrsbzIQGOA+YyL+0BLtM1pWdJIsp2MkX+fKlILNzlOMg/dbctksVg8dWqh+nl/zvMm'
    b'rSktvLY8HHLq3DLWVDl5S1iRs4J6+5y+bknODoXHWnpqkpQWLa23/z43Ldu/eWkJX4u2f3wgVbKsXrfXI4z2moqkNCnKa02q7YkV'
    b'3pGyw7FNIr96fX96NlZPkh3dlzVo0Yv944/tlWXtMQkikNpND0L4vCPp70NdnossQUVJ7R1qkjGY9JKe6xr+/VeZl7Urf5k5Od23'
    b'TltWP+Pq1Qnm8Lf7ldl8pvPJ2TUq//XFx+lfWp3rvivbtjx9Y/OdgG/s/zsqKBIGHSQoeDWtKGkBct2n96d/nmjGyMuJvHoCSasF'
    b'oG92mzeAUFYUtL5VJXxmZZHUNCctu9B3E5rjILJryvzc0i0cRbKB5blWib/dA2a9hv2XJkEAjyW8h+gSFckyVhwSAK+zAvyjA7DW'
    b'q8iB1qPbcX+bcC6LG6K/BQtcjdQHViS+4zu4WIoGS56zKEsplTWLhOcNC+/OYMzCuaG2wj7R0qL8rqwzWiewLwd2zzLnOVoslvFO'
    b'dsPnIAh24aYb6+F5nptkMWqzW1KyX2w5r/SuLOsWa7oBfSiaBeEahLX0tfW4KXojcBEXUjMC/xbnE61ZmrRkd84BV/C9eX/6KyMt'
    b'8RrQnHrlibV/jxYvyoL+g52qsm5h/vvTvD5EHijhjAhxx2f7mpyAn4RCoNpLsFoCntyU5OlL4Pt/Op6T5uRUvYT4eDEPL1d3BSac'
    b'zWZW2WKDnTnEzAi26cbzxeXoxgAwZd4VjAtn/du5jYYTs9B8bgCzrm4Y4CzLJHY69LqHq5FQ8bO8SLdJSTFf/vnC6BV+IAhn59bj'
    b'WmixQCVAceToGYAR/dPErSTtGJhbCQGlbjRfgRxE42xA95QWvzJ2SfasblovPbI8U91JXn9HGooAHD0Hh3gYoRL8a3Kfc+6Mr61z'
    b'61xBHnkqAVeAuGY0BxzBu22A7HBT9LBRjwNXrsschAs7eIIBEzxB3MaiYxTbFNgtTVvX8otQRPrlRFtwHE/M6Caqeq5HPb1dXqa/'
    b'UVtp2X1Ztojofi9LJHn4g7FbZUfFFVII+bBsivQ67BHZdSXZRSBjzTEeI8AQGA7+LYMptPgFSHFD7k1hrHmTuvS8+8DPHCHlPIoj'
    b'/y6OZLFOJW/QfzfMz4p9ORgQDOesR3bHg1Z8oKI15EsnUqTUy2hLWO7cpqLE2mZ1gCQmfR1lY77WLxsq+JVHt3wf7dG59SS+solO'
    b'aZ5byK3z7Qh9e4G+rQJKxcbzhTVouRMB27wqhNQjX1KSnSBseHz1wYI8z/BVoeiMOWS25RWoLodgU9Bc57ENBxoyUMiZrMNSxLGE'
    b'nM6V19xOl5ySSvfZSGPaHKCa0YbHuiQhe+4/EkJCYzwkStVo+06vBVcMjRoudZCjIjyp9ryy3vUzRLjYCF/a+OYcRLjTXA76Umtu'
    b'ApwWWVbK6YEWWdNbk+8hUk4JBl1onbEUYjXQRbdZjjklhwrvmrY8t9W5Vdhp8wE7cWO/nXZlfjMRuZhj1MLIO+sqDvuPivfVFLeB'
    b'AAWOAI1uh5plHngecAaUP5D2nE9Fg2kCpJ8vvhvsIYntvgWbEA0Z/jnjSNYonxWwu0Yi57Y+t0cAVJ25hgLm4zI7w+NdXV4bJXsB'
    b'P0qPAEUYb8W7AIN+qgCelDQQC4YcuGkhT0654prvyyoBHfenu+LMZdvOQIgCAY5GUwdyPlBFiqMjowH9cyAnFIkZjnq6S45znpIE'
    b'Ol6FlX8ZvP8J2ld4TygiImdZNzeZtnlQnx7r5GRH8xsPIhmrhUIJHKAte7ojxojqxgjx6VNx/ZknzrAhO75FqfWycBWgC1yLQ1hx'
    b'dCFtGugSoj2sISrnGA083BNmOIS//slCzSbUGNCJA8P11u9yatBgvgwBBmuemIoDFHFOrUjmYWiV53C0aGQY8o1tEF06O0gz+dm6'
    b'1p86HtN4zzq0OZE8l0dq8GOkJ1Z7MFtidPClYCaUX2MwC8csW8ouNel7VqBQgEHn97Zfb7aELYp7C02sbV/JETlNIwfEWF+XXsBC'
    b'kABNJI79dzOWkILkbw1rkiNpXiyr/lVWtPh7phpWrhonzMPlWWR0v8PU9sUyZjYl+5leSH4mnKFKUATLkj5H6At+yST0Ao55hGpW'
    b'y8MjfRQPBq7ySMonree47vMheeswr0sMM9f29HhTuUVySJS3UWtVmLerKfmdlddCySI2uv4i1eBgxNChhwXJathO4BZ/hjhGB8T0'
    b'h2Mz8ORhWCQMY5Eet3aOBEZ0grkf74ceqaGwRfKv5nyCg34TxCtkJcFPL9im57op66QqmVZP28SogV+RJdQFeknCnwtbnW2Xt2d5'
    b'27O2IjAcZHSBC8LNPoFz+lCklrWoUpXaFmdXx7ItXdtDngIYZQdmuG4gCkdfkN2rOiJAPgV0c4jrmQIXj+mBvuSZZVqGrxIUH1TT'
    b'5py3Sk3i38EJOcMu4IPWtxsqHl0vIb6B6ClHB4WghckF4dzPUldohcj/c0hURTS3JakVYbW3o5kWE2MugWfMPs+npcMIIsU8zwKX'
    b'J1Iprq6GdBlrXX6jFMgauXc44lk5xHU9n1Dq5xzw2WLRiEdr0KWSseZYhaZHlKilAGPptfLH8gF7gbalmpG5+T2G1C8CKldJGub0'
    b'7Zpbf7OiFLZagSONNxNBVKCiNPsgAex7DprcGqHC6zVZYVTAWeg6dzlNP3DTRx/NGrxLcGQNZKVvcvA25CkjsSS9Sc4bLU1dFXfr'
    b'S9CemEKt0OzqvCWv87Dgj301IukauJrBz8jA+gb0U+GDHAW3Orp4UsLbP7Kmjg5YCI7ZAKJYDFFRERggOpKioGoeZVi5rUk6YDsQ'
    b'XafByqFv7KmzhnAdRZ1QFw3lTClVnFgPmacGQTTNy+ZcU9XAOTuxVi2lfC1jj2KjcWBc+wC9i3sfGyU6H3AiZquwilS+C1ZUM9ET'
    b'YcV9QcHa53XIWpU0x+/v03dVT45juTlQAB6rlzaRcryW66wBp7Jo3EBBLg65Rw5ycBMtcS1XkiXKLfRJ8CscZ67A6UwvoYYf5v85'
    b'MwpZg4gLenUk62K2a+QyXw44XcPjfrkbauWuulgHh7Fg4LmvihdSNFeTOSxDnOqmAn4RK6vdTUq1hR/I5+R+jLrOQ30AwzBaNcvT'
    b'8ewjYTBVtehjHRMxXWma8BEQe+vWuISQ5fetVb3dOWQz4XqtBoausdr1VTm/aCrfv16Q4PxhJ0qcoiIduBFNJ8rXPr0wLjpn7vQM'
    b'EajNKY8eyYMafLzeNIFYMzTuK2s9ytjTswXP6jf89ic2AjuqLzsgT1Pen37cL1aSpCvd+xv60c27B43RCepQz6tsvHAQbQLLcU1N'
    b'lI39iWlSh2Ri6lTw48dtlfpIx6RjrsmGyf8LO/oKfQwdA9iKB36HFJnzMr5MsInN0GppnWjtKkDRQupi8bsQ7GGJ5p8m636DxVhD'
    b'ulgJtTW6TtlichWo/aYXwq6qcSu64asteZVmE2tv6fAk1Wkg9OLVv/UVhJBflmBVNCm0u0BURYt2jvrsSPPKtZwPT5PVH4amkbNn'
    b'h5RU4jLZ0DAaG7Ybm4b0FbDEbDOlvYXWcxCmAedWFRMBi2beb/pmERsMvVl+o/3gOfSGdKy9tU33JgjIXBky5W6m2rlQOrZ2haTJ'
    b'trt2tIwb8ZUj6+S+R+rczMuBqQV7knnMJ/lrNxM+KQmzvikgfCKOebC3ze5JzZi5FPfCgzJagRKHk4p0Hb5JqK4nT1EjX+XaWIhA'
    b'yAqsC8QqFUanXCyxY1njG3i8EZrk8KQBP6IaRxpZdBcMeALzyeDyHbnSteSj7Vd9SR7ZReYreZf6dpPyssZEHSbXXWrtq8g6BtIZ'
    b'h0b+qSSLek6i312oLy8YzbOn9x/37w+EcTuGHcL2ELO+OJmz0rcmcxZtvipCpdpPXKdMShSpml7FTeRadyVzw9pwLCUdU7mSktBN'
    b'OErvDp90QSldEnlRHEvZkkQTfSfifjF3390ndqRcAT/izV2hGekXzuJ3D0NLKJobj6yI6ZF+v/IND6rysv0qgLu9a0j4YTaGFqF+'
    b'HGqdot+YTg4cbpjUPGJ5z3qyopa3myygWvoqqOQU3ISab+ztWta/+X8meAgefbMt5imb5SpDmYXXTQm/chnuXfqXKnmDXm4liC6C'
    b'/m6TbCiZ8V3J5iXEasSA9E7P+KazCr9Jebfhri7YTr6hInc7rK0R7h13tJ5s69l2M6oUqiqpb0Nuu86edMFoFfdL6unsCN7N4zWK'
    b'8T48h4K3o+2V0mI4DvE/Vky4j9K7JuFwQ6m1g2xz+tsSvb8sLUCqLvCgi/MrEqMLOXnmaLlosI5mNMmHgykx/YXY6Guh1vpVXqeX'
    b'xvl8OfUNfH2Zwe9+zVEGD4fade+IyZ+LaZqZbHI+xEYGl9/vq+nRGgj0f1BLAwQUAAAACAAAACFcpb2XRgYMAADtIAAADwAAAHBy'
    b'ZXNlbnRhdGlvbi5qc51ZW2/cxhV+D9D/MGIAgYy4tISgTbwbSnACGw1QN4FdoGgFPYzI2V1CXHLLmZW88S5gFHLhOg7qBnZqG1Iq'
    b'N26bFn1wY8dQAP+aPmqp/5AzVw73Ihl90Go5c+bMuZ/vcF3XQ+E6uvkWQs6AEkRZkUTMacFzlGeUoTiPQvgb9EjGAv3lckr4Px9t'
    b'DxjLs4qgQ/Teh8OPY9dpD9KURgUhWYPlnU5KHM/njFmRp3TxMaCIE5aAAI7HRUnayF2Sd6HRCC1pDh4qCBsUWSUuHrC8h1kShfAZ'
    b'da+SOMGu4/aSrLGXxKzbvLi62r/hIZzFSKx2SdLpsuZPreW8SEASzO9vprBCI9wnnpREGSWh/RQPr4B29XvURqOXx6RZKa8Op4Sh'
    b'Nk7TbRzthPCFEh/RqEviQUpivZBkMbkRrvqoX5DdJB/QT3GHhI4DdhsUBQgWbm75qIeLHTizuVUJlcGdISUpiVhehOvGuL8bkGJ4'
    b'Xa27msDSpg8XFJUzQGLMiPKH68TJLkgviYIkDp12whriyWnJxW4SxyQLWTEgaoUSdolBJIHLiOuAp4jjO50iH/SB1TwSXCS4keJt'
    b'kgLh6eMHk3+9RJPPvy0P9idPD9DkxcuT4+e2A7htFkosAwUiLSM32PlULGEpWUhG+ziTN/M7Azbsk5Dzld80l5bchPWPIDS5k5z/'
    b'/eG+05KU9eUvFfUZFigPX5ZH+0gaAm4XbM6gn3z+rDy8V9ELleYeSHa5K/p5mjCi1BLuwP0+yWKXCyYNIozntXSmBbjNSOEKYssP'
    b'XUyvmCgPXS9c/zAHb+PMNfasskDZlGew2d0j2zsJuzKXpkqyQCQZoXAzXN0eZBFPToTh3y75FGcEqhgvYUjVA7Qg+J239/JiB1wa'
    b'EbSOAq4NhHJGmlnO3E0Zx1sqWcf2TQUBY16FnKPmJpmBQTsvLuOo65I0XCdpUJBevksss8eY4QZNk5g08l7CHM9r1XK3dg0X6Dph'
    b'1OVC6YukpaFEhjRc5xvTGe3xcpAN+falosDDoF3kPXeW8lKaArFQTnMFrUJXRJEfBAGvIBR86N6US+K5KT6DdpLyAFDu9caKDd1L'
    b'wDPysiTWIgN7DM3E6ZMC7APCRUSUDKepto2jNkEC15n8+9vJF8fo9N798ughOj28P/nHvuN3+NbbvJSmjXaa74HtfIt88mIflfv/'
    b'ndz9uyINaJQXpEGJMCZQb7Xq0hRQpSOmJDGialskWX/AaChZyQfHa80XuPzqz5NXd1D56E55/FRfD6oSuIn7mFuT+4QLxX1fNFT1'
    b'g9W+iBXOBuJlKj677wKJVS9WHFR+fXtyBCpKiXySWnqNa/qRXZwORNuaNjbvn9KanLIBfQUCPYICEOSQ9p5limk9jw5Ov7zDLX3y'
    b'3a3yFZTiH/ZPvr+vNRZp2djOcREb55SfH5z+5RGSJ6EkPSwPj42FRBBpW6jFfpHHA3DLdpHvUegqln6VhpYOAdmFrp32N7nsW0Bu'
    b'RN5a5C0oj0cg+6s7k7/+EZ28+H7yp8dKIS0Z8BTKnBtjQGhF9WyQ4QynQ5rQRVHGhdYxhhtt6PZJ1kExYThJqVapVdNa+khpZGU4'
    b'X5/NcMFXexiq3KaoQIkqQsDct8KP78FXOHKd74roak1JvEsKnjaV0GrBmaFU2tBQhX6loAp8uNJPPHn7pqND5O4PYGLe9b55XT55'
    b'AN3+VnnnUfn4FqTXs/L5txwRPDw4ebHPl06eH5T7R87WZrI1JayyjxIObWjf778u9w9UpoLTn0+eHjm+ohJ5qqXeQk2jwfwES5Ps'
    b'7DpW/v4/IkkOX0PQn7x4zbOg/Oqljp00a1DGj+sgO739RXn32endY1SrgBZ9PmCQ9lVySZOBKkDGLwBcNHl6aB0A9BJTk1uw0E0o'
    b'RMYQUgbHc9btJei4UZrTQUHs1TSRfcsEekzaeJCy5lTajed0syQDLCW6g897DTU9TUFZviZPS9h7FbMuRMoNd9WXX5PMFTtcfRqk'
    b'JOuwbmNtqol18z3AZHsIWqfL6TbFkS3Vz3wEkLu2H7RTDN28L+AM76kdomgVXzhQa+w3k7a7xK8JAPC4PO5uQvLU8dV0o/cdR7f6'
    b'oD+gnJHXGo9rkos2G9oiixWo+shZkYqvrHnweAGeLQsok7VdCfSshrEUhoKFh2a25IY8KgAouBtv88lD2j4MVyXQnFmv2V4xsJG/'
    b'mFz0OgCBKMWU/gLiK8AxTHPSKPxErKGVHSYwT1zjXcutAx7opRZ4387jIR8TP8wHIkM/SvmMdg1o3JpF23nO7GFmqr9C4cQ9XhUl'
    b'HZSlN+ApR8QqNrlkgVz0JR8QD8aAXkPssLzvm/sB1eYp1I2OArZq4efi9PoeWBiCKskyUsglqFtvdhaK1aqSUuWhO8ut8a4HoWME'
    b'X/Ol1LP4Fkb/3+bQUjiCMMCzbnzKhhBPnwFVKKjWw+DixYsgr+OALNchD7KOOj/DHlx8XcB74+OpsbfmQj5V1wYLF3KY3OinSZSw'
    b'kG+PRnqMtg+STIateQegx4bRSJ9uacWsGJUvJmBM7bwL7QoSV/FR1pUT3rxhCpKIUohpXymvL6lXJwVrxLuCOSMNWl5GS2cMS7Xt'
    b'BdOSfV2E+9zkoRYGHORqY3Fn6eH6n1+Xr56h04cwaB5wB1picrIra2t88i7/dnvyzT2+D61nv/zupTqu1r3pDcdUJmW2emlSwnlo'
    b'dlfv6ZCu5q05bxmqNyGteqROp7uZ8IJaEdqw3C8ntjlVCpmsWKs5lLML7dHT6LykImc0WhIDXPVyyryeUujwE44C58xy54NCyWeH'
    b'DEM1c63MmfRmgf6GQPobTrXUhP604toCbRg4qIlGI8ep1LNfSIEzQQZr3lM1myv8sWgbSjxoH1OYWIS0fS9fsHlDqcEFo79OWNed'
    b'OusZ3LWBzp115xkTcIwAfEJG0du1GS00rNUH2W25qsubSPdBVH9NBzbR67J5WhZZD1dBamthZQ0Yne886X+F4wEPRnmPNOQkBVEB'
    b'LDmb1QqDCV9VTfWD4P3335t2FO/oYf1tg5G77Vr9fn3Nm8JxAsbZt/G3mrgP1QZKr7IKYCdXLDNGen0GwEJ9++B9/W1lZSZ4uLxh'
    b'JbglkNiSDcfbBoS7o/f0vabFBe/9TCLHdpqDEGr/HcHgnbXV1VXvgvjUDHSKK0L7UrX0QQg87VuNjVW/lV35N17t8Vc5QNjV2U6o'
    b'+55phAJZ6mbo3az6oih0BYHQoOxSlvTEYH+FwxfXtFMAlDMXMNJ3Y5IybN+gCqZyaq0wnQO8VwQvv85AIHCrqWs1BawEzHd5F2h5'
    b'dSUARVwngk604/j89aAQTxwXUPN8WoX1VcNYSI/pMIv4IaOzbnpghvo791blg5YyxLiGIhSADJTxq3Y7GvFl2YSvTW/WkMiNxMKu'
    b'/GmKid3OL9e2JRtWDE12gC6L8cEMtxlw4CG8hxMpUxCBJQw3E+wErCLCZN4rV+sNBpAI6xiW/MHwtGZxwdBYXUSyHqityxYqZd95'
    b'4QICLIIqGgRDTA4jOmI5Yl2igUsLJYyifC/jvVFVWUOT8dc1KVIZanhrFCJ+AHAmx/f44P7keXl0C9mgpjy8JWSYPLo/ufsAXaZR'
    b'BY1OHz4q94/LJw8Cp/7OYAxIDAxoBZ8ww7iGflXmiE9jjtkYB41A7gyQKV+X46j4GnAcAA32sviJylleNkF/RsyPz71P/VRnrrMi'
    b'W7bRUN4ObRrGJ4MP5J4OnI3gTDSzvFxH4fyHBpxktMLhXhUG8/Hdoh6vrzAjfA4xUEizia8AXiSpJx4FNFJ2Gtda25SffO7C84xX'
    b'RWrUxRlgFl9z8VpnHJPZe9ZhuFYF8OxpwMvJZzXqhaQwWXXnMq/GpjlVdlYVq1S8Cb35ycj8ArP4519DIsEnf3VzTSj4yTZk+i5c'
    b'UKv05wYSB5j/90QOKA2O/3LQ24Z7F43Eo9Gat85xwkxqB7mU2TVKGZ2uDuSPzEargkR5EVNLNbUSUMB86iFcl/9V9kEsi/loeXlJ'
    b'zklG/xoZ5FvtGRAvnJz3+/ybqODfpINtBseaPCP8qJukMTe+fMR6TqZTz1cEaG1uOnKWc3yHZ56zNT47uNMcx3OzqA2qQp3hrzyH'
    b'AWRy5lZEthJjj3/+5K0fAVBLAwQUAAAACAAAACFcGI9+xjoiAADbVwAADQAAAHByb2R1Y3Rpb24uanONfGuTG0WW6Hd+RVGO2Zas'
    b'anW99OputQNYmCEGDwTmw+4qFESpKtWqcUklqkrdEl5HeAZDeAYIYC4emlnba+LCDrNLxPaAAW8s98vuP5mPLfV/uOeczKyX1IaJ'
    b'warKPHny5MnzzqzeuaysfvvV6rt79HP/0flvHimrd++tPjmt4+/5JyfK6uG98z/cWd0/Uc4/ugdtyurOvdXte8s/v4cQy9+eLP/t'
    b'q9XJ56tPPlSWf36w+u5UWd1+eP7W/fO795bvfl5XLu88ValUle6BcuMpRVFnMVPiJPLdRN17ChrccBInynTkxCxWukpPPXt85/zk'
    b'rrJ89z/OH5yomqKuvvvL6uFtfFq+9buz099Q2/dfAtFqfy/F4M0iJ/HDCeJo6LqmNBvyn0ZDzwHGU8a8l6cISxMammICjKYYeajA'
    b'mQh6Vn/8CNZP0393Z/mvv8tPOmROMovYL9mCwz7rRBELXn+Njacsoq7XDRx51Zm//uLk18zFWV9/JWJxDH3rPdeQNmx+buEG7PXX'
    b'/DHbMN1LzoAFfMLl6enyX2HLTr5cfkAsWn17b/nerXRT795dPvxiQ/s770v4/Lafnd7OTzcOPRb8yhkTI24oXrKrqGdfn64e3sVd'
    b'/+oRjI+G0LZ8cG/5/ufnH3y1fHhn9fvPz3//GHrGwRS6rr70iqrczDM/8JMMZeRMvHCMKN79EsXqwW2QMxgcL+KEjWE/XZzym9vn'
    b'73yLrQlu8dBnHrSuHn97/unHBeT+eJqhHjNnAmDnH/zu7PuHZ6d/QJKY51Pj6vOPVnc/5Y1JxNj6ugJ/wpwIQUGWT+6e/+m9s+9v'
    b'0WQw286O8ooTOUHAAmUahWLzlOuMTWOFHbFoocwmfqLA4pRkxGAK54gBxkPgaODhL0BjRwzUKl7kHGPbFEWuDuiHswlHiD1XHXcE'
    b'tIACofak6sJnhYVW5tpCe5PUq9e0a/Pa4nK9qWtmx96eX66bdgsbbH37zcv1jkF7m+II/UmCvHLDMPJixMCf6mNnWpniu5imUq/X'
    b'p1VqnnQPJvUkfMGfM69iVKv1XwOWiqqp6aOiVvOzDB2Xbwi1KcoA9Hy3p14ydNOyLBh4SR8YDZOejDa02fhkdRp601b7mhh15IcB'
    b'S3Cc1bAMu40wpmEwq0nQutm0hvjU0dvGoJONAyliAQ0zbKvRoklcs2MNCEHTsm2arsU6tuNmwxLm0CjTBACCNWxzwCeDSTu2SaPs'
    b'ges62SjPia7T0pqwDINgdcMxiVjDlG220bCbeRL9wwmfzdZbTsshyiy70+AsGTbaTZ1m6zCLwTgadpOzOJWUaRgsKnz3NGXoBwEp'
    b'S3idacqx7yWjrlFNdyBiYEMmytY+DjqkwSgIXXWrxp8EomptSyVc2IO/+M6xYgt/ytq2+UTQQw/QsXOwxcm8WST22I+YJNYNgzDS'
    b'BI0am4OqdFX1AmJRKX8CtZNwwvKU0hxPIlTZqtHMta2LSB6Ec65o2rHmaSMNTBOLfCfICOXS3kvCqRb7HtPYxNOYd8j6IPukAz05'
    b'pq8p/9Cd1461f+wuap72T903a6O94nJpO3s9nPGf+lrvH9Lff6TfOf32NZwM56jWxHBFjixC8t83BYY3YSQnceNQOWl5KC0fhsqF'
    b'VTcyKpkNGHAKgZBb0YWcmjqg0AnbxJ0IrGG34iQaaO807po6WbdnoshZ1IdROK7cCNjkMBntUv9NrfK65le7BzfSlfAZnK5/+aqT'
    b'jOqvvHjZ3CHYvRREMLoHsyxqEYdzw7jiVLU35XsM5syp9uWgm1X5BPb/NbTewEQFBAcWGysDlhwzxs16chxCZzAKZ7REYWjDIXUK'
    b'm8o8xfUjdxY4kRJzB1J/qkg+8qEyr2oD/gTTpBRwEDcK47g7haUL6YvnWrzodwtme08sFX3B5Xheixd7N4togrDr1P2Jx+YvDytO'
    b'PWLezGWVylR7A7hKc1Sm1X3+8Eb1ynT3jWqJkJH/EzAcbMaQF/mBJsSip/fTR6tfrXHZdHpB2NcG4t+R39cc/DcDNYqj0t0mi0Oi'
    b'DXtbbzRoj+ttAO+RpJZa81i0eltM76StZmGaCwxGkAiLEY8cD+zQpYHuNjxTXTMZ7lxzc5vG/fle2f6hsARMcedk0eZotdwFPS/w'
    b'OeqqRr2Z2Wua9Ak22IXoJZxJEpO5liy0xE8CJiyyE4Bb6qpx4kTJRSSD7haJ1hTgZpcP7XZVeFGvJPOavZvMt+21FR0qbuCA/KrB'
    b'ZNuZTMKEwnf1YH8Kyqd4XfUqX6jC16i8lL5WkkWtBQZf+QUY7olX9EuptQ+njusnwKN6s11wDTsHP4GbZr2RcVPihJEJKLxCwxIa'
    b'RqMSGoVdsBJ3FEbYSHyA9gPoR87WtvZ3EORgf+ewuCvSIkbg13pb+/FRnjVjHgCqEAOx42dDmFpXdKXdMRWrowOpEBh1VX98qCoO'
    b'2M/tAHODrrr8P3+FTEmE+6vbf4UYFgL+ehr/33u4fPdfIGWDRA7yuZPVn28tv/hBWf3fH1YP3j6/e3L2zUNl+dGHisjFeJIgwQkb'
    b'ZHdpZnhbWf33l8uvHyLMHx8tP4OeTx+fPbp19vUtGKlA3nH2GLLCe7dX/3VCaeI3j5Zvvb189w7mh7DhHhvGB/vAbHABiu/RskdO'
    b'EKrI6O2m/jNi83YLH4TzNk18GTH/cJTAmw1vgIH93JnFMcT4zwYzMKuJ9/fsyCex6qoW7t4On+Rgn8f3P48cz2eTRE4agUqw7UNo'
    b'BWwxuFcF/9mm7QcNdjodiMcQD/WFw2HMYHYwHWoRsGU5HTZcAzRKYM0h89iA6CrSc7CPD05Qpm8YQKyzfRiExxvpM1oQXLpikkz8'
    b'W+aPUqK3IFQdlEfqRFqRFGig7dqS8evWPgsCfxpzbbIbba5KJkS7SoQtJkoptECULzVqFgWVS4X1VNFSCVcL7vUaKANgpH7lMPI9'
    b'yqV4qKzQLimYbZBD9WX2rKHWjKeYSyG058fuyIkOsdxAMhBzBzsMowoYb5CtbUvfm+93W234qXXNdpXrYH06i0eV1Gdsg2fQKQAy'
    b'6KlPGYfdBE5r9WZD28o4DXnBlvRscppFFxDsLfa7Bv7ANPamaYAUMKE4Tatt0tNPnIbbDmJJF9AYumaYbQ09G/3KZ7ulQQpDz5Zu'
    b'ZM+WrRlGi54beid7thBep+dm206fWxaM1Rv8uWmJZ7Fv5VURUVq62ZlyVVWtmV+PaZBggGJmooH6X4VlSjFTfhSlUW9VtTzUJc8b'
    b'toaQF5raVmZPuRBtxxCtTQu7pVSEHcZIrUc4MAzhD5Z8aMiHlnzo9PvgIDc7cx6B5RjzUxy5lTnySx3Xw4pQ6t8gW6a8uZTLGHU0'
    b'S1vVvZtSg14bRYwpkePHEGmOw9kkoRqDA6GqLEtgMQI6pz5z2VYMjtll/hFCwVqO2CKM6uVtxTTIBnYamtnuaJ0m7L+mYtqrQpQK'
    b'fZaug7pAt9GBf3Wr3N+Q/aZpaB1b68jenM5wRs5pExoNS2u2TOBv1rOgHqOjNTr9apk4jENgzqbW1qymplL6n2IvL6SDuqLZsCAg'
    b'q9HW1gZklqKhW2Apmu0mGgrD3GwoDEtrGGQomm18Qg1uGG2zPUDhtDaQIYbaHeBYU2tYpG1t8YzDW+3B0O3gcFPINofGCUyEhjXw'
    b'Z4TuOKzpDTl0NbWlL08ZhtdRAqZzDNyOhdWMp6Ju9caMzVBUoDmCPmcCEqL4Ywcs55g5WKgcow/yZlGuhLVRNppWh3NBQ242bU3F'
    b'SorYfOxsmhd2gjABF2BDDFtr6uubsc62ptVAVhl6GzkBL80GvSAr2h5zhi1Q/bpdzTxVPq6KXWeCsZlIe4kAMHp6h5A1ObLcC98d'
    b'DiV2x257JqMCUpN5FmuqlCxsUXyX8f81nykDcGeoVhMs2g2xeEZaOA6PROUPkkjYl5C2JvViLlY8PLZZD8E3IK+RaS3Qkg7SJVkm'
    b'lJEkCT1AE1agNTSVl9Fy/S1jY/+aOnKlMxswoKh0lO9bQIQNqrrQbAs5ntFR6kaTkO9f31oaYIO3sjtt+E+DpeG6CoTb6LyamkXq'
    b'22xp7cYTEJY2PYCcHXadM6AFm9nRLDJTTUNrtUsMbIBpsDUbzZXW0FEIMkKeKmSWBNrU7Bb6VHhu6YVnCK7Ei9ksvgAUSpJrOwZj'
    b'qLmZuHLegZ21wUnD9LjLmyxUYYdAtVoFc/kmtdtNrbNmLiFDRSowcyv5qJwAr0kdCZrgfUNr2yWegWH/qTxDYSE3geyAl5ZdfLG5'
    b'CXV1pzEkG9i4QJVd5wgCCVTmFLWpmWBtdEIGNh4IscVzAwVGPKPwcHvBWo43BDttr+tvejoD6ppAmICK6yjuLHGOnQVqdsQCWBPk'
    b'rA4kJIEPqbUSuxE7JsgRw8KW8iYknvFGPTYtFEJQERPtI7CgUXSp0GGQpHTE/y90UlYDfFSrhS6qudlDwZ60mtxDdXJPZofbTLvT'
    b'cFxktN64yCOTBluNTZ7XMmk7TQ0ssfWjOg66Z8J/KNdk8lMp4nKPfWbHlP166ix4L/SgVeG9qScphMS4FfNur79HoR1yaNLV9yYQ'
    b'h9vwU6ulMZvTnexA22UzrRYa+h6N5uT22p3a5DL4VKDWqLXrjUK1sGVlTaJgKKOwi60QSkcqrjQVeu/WYMgMZH+zUZLC8i60wYog'
    b'r8Fum2DFTRv+a+kbLPNcm9eslMloeUsm/kIaIwaryamUiS4QbCSpkd4WzxSjmGyIUba1rjovOC7DSuconE5ZpHEtIczKkR/7A4iD'
    b'kxFE0YcjcnwhRiqRP67nthFCVwhwez3MNHDJZFYNWFHhpWXIF70hX/qaAu72Oo4FHYMwr4MCb1jF54Z8NuXzejaD8i1wtCnmxf8b'
    b'mcjyEIIoxdogfwBDhtOnvzxEM23b4ic7Hcc1IbRLTVoeiSWR6GKwniJDJIZnujYdJrUbnaHDJAk0hp+jdSw67Bq4LuMRoV2aCDgF'
    b'rg85RasHB1F4AckSLwAmXigjNRouZqQY2cLUsBKjbIh8UDN/32jv+aBkQsfmXYjsahX/Z43q5Za26Fp2jTSGEvyKvwPN7b2yc6Jg'
    b'HkIB/2dWt9vVr+A5ndsaeOouzA5ZabuFYpxmPC9E4STZpqK8O8IKQeJcZ7HCRLU9AcFSAILHWF54DHRFzBlfnO0IRllAAjgN4c/B'
    b'boJ5w9jbBi2AXJ2eG6gRFo/J8RnCRHq2MbKwOYyFwW9bPDco8RDe3zQsCADokK/tNAdtZOpagAExFEREbUIEoa4FZlZO0ObPDR02'
    b'Eejgatl2XMctJgN8L4gRXaXX0zWdKg5NbRtMN+51B1o4eWBUsQt9JNYifsRYIEr1AJqSyJnEIAjjrkqPGNhWtoED22bHrqbmBOFx'
    b'tS3WRssBTjffzIwhGRSknJuUCwISWcQ2gN2YC9gYyrZQ/9VCnRM569idltfM1E2OtSA2MDHwgN2wKQ0UF1BIfTodd6ivD2raHR57'
    b'w2RtPGyHQflaJz+v9dqetz4W084mJngQnmAQC+6e11EVLJ++8xkf6+pee5ORVvd34qPDA3nGLg9PCICfv/Oum9klDl4/hh0vXCfY'
    b'ewpvMqC+UnFAU9xkDjCTGZ4dOxDvHPGzuSBmGiYoC0xI0obEH0NQw8H3BB66wgNt2wb0h5htdhUdcAUsomsG8DwByXCC53BC3uDH'
    b'8Yzl3iPmhkcsAnVNpxo6syCRr+lcYcgvwPTAyvfQ1LuzKA6RJBBrRe9zVJGXLmnkxxC8LRAAOiGt8vm9BHwjyp/HUzxBxNjxJ3y9'
    b'upwxYpAmg8H3XnXo1BIWGbsj5s2CfFPEsEoPQ19w/CBPNN+LQ4YriVkAJgmJPeDMrwPqaHFNNFdkfzUbOJ3RXQ/ZoylHTjBj/FIV'
    b'Ys3G1PGI4Tmwc4x4SnB74t5KevoTg9hM0yslY8F/L3RnmOnXAeHzASX9zy5e9CrqNAq9GY3cxjq1FD5/qFSe5oP/+Z/FSjwnAV4m'
    b'dbCs3qIq5HMvm6YIAJOCnZgxNQ/hQ5Yc/eK1qy9B79a+5x/lDA2WgvHAoNAYJ84hUxXEvE1b2VV9L2Cb4bYhIBcoDvbjqTMp5BFT'
    b'fgSVPzZR/ud75dWfW8qrvwDVA/iD/ZEpAJTl/R9W9x/v70DL/g5hLM5IYubAtsSbiElmsTy/EW8H+z4g8gVhtKAU9ICbFkkEny4G'
    b'dQryURtI4vYkTCQ7RFNxFtAFz2OIg4ZLXPTvliJPTaXdqK1tAvExLp43CYacffPt6iHe3fvy7JvbKmITN/vo8lBl4oxBo32S263y'
    b'ItkUq6A+npgJNmzVcAC6AFrzVjU1cdhWJLdMJOhNAqtGng5mSYJXExZT4AF/UXOQU/A6TrTIOCaGil2gVXKOdbmwHvztj98JkpSz'
    b'01vLDz6lK5MPPtrf4dgvmFLiB+uKhxMOhL/eweqz09V/nSir77/EYzfcX4mDOJtnO90NPFienq7eeV/Z5xqf8Q97gWP5243EdNp/'
    b'4ndIrdwkIKuxh59P8qf//WR/h8OkrN7aIlbzufCYCmn6keVBfM/yC3x0B5Z1/unH2co2ytvWvsNjt3TB4C3B7gnE8OKGYyaOcMva'
    b'BHvBAqnaI+vg/O33+UVEZfnvXy7ff6ysTu6sHn8GmmqVlYu9sVGzivhhTeCFCmuE94O/3fpYgE8z6ZlFEZ6Trb7+D3FAmh6Afg4S'
    b'Ml0zBOCmwCpx95Q3TAerb++dff+Dwm+dAq4PV3dOJJFCc7menL/3IWodzLH6/FZJq/EwOSVtBHFC8RzZNNtKo3PhMbK8NfrJV6vb'
    b'/5m7Cbx693N4SZn73b3lwy8EheoBD1E28tFFC8+idJlE6eqt+6vfnip8dZz2QUozRRIHOghPDqMcKVkjNndtMI89CqM3UUX3XMFY'
    b'D0O1JB3Uc1Bgek5yEjxTidfsKMnxBvkW13wKYuV4MZdYztvlN7cVWArs5tnpH7i0lhg4csA9olnbqhVuA+cMLF6G2sqzKWdHyxxK'
    b'jQHZXZLnQYkHeJU1s8ySFUfF+B8S/dINBcNsKqalbrKf2Q0PQzH1kWHaeXuMN0QpzNiRgFIUcBZJyU5BzDa4BrRaLjdmFzoJoXU5'
    b'wyF0TogkaNTys/uZ1ZDdzbPTe08yF1KbU9JFwwahmOaG4Yl1ENLN8IPS5XsQiwdfrfBS/cny9x+LK/qrB/ISBeUOb/1GOfv2q7PT'
    b'26tPPkSggnbgHY7lZ3jLQ1OEzzn/FwnJr7ivQSqrP52ubj8U9/7P7/5FzEZWLE944I/9nHWk1yzKmMrbLhioqr2Sm+2r1brjec8f'
    b'gdF8CdjEIPqrqG7gu9dVTeEfDsj84wpkOrMYL0PvUltFZkhFzOBgn4zVRyMEXWzjcHJgT0ZAIGJwAllF8X5U7BxRBvOr2XgAo4IQ'
    b'cr9rsP8QNmFs/WLCxhU1OrTqKOZ17tezC3EYVhe8uD9xg5nH4grhrVbXchFqFxeKIM9M3BFkBTuXleVn91b//ZWCsTS/u7P84LZy'
    b'fnIbRElZ3X68evsEbTkPKEjEIIj701/O7z5EWwwCd0d8v1G4piS2DaYtco1I7ucufyNUnewLwF5L6A5jgfIS6AZug7E7ZKkUFJk8'
    b'wYtYKY8L8xVY+fRmXuLwajFBUdYYi0Cyj7ZZKexlfMFeanK5fJK94q6sHt5aPfhi9c578PQRWBNQXVLzu/eWH95Tzj89Ofv6/2VM'
    b'V5TZFFjMXgOdAozytqH4TVO2deZRgdUP/GRRZiOxJR3J1bQqNWsvxQ1prBceb8A8hbWP8BxN44NEwaGQYCbhFD9eidIkE+fkVYOn'
    b'uzwnr4IBYU6EYFgXoU6pUqXyQhE5KV+KODeVqJYUixV7ucLEXlaY2MsVJvbKhYm9UmFCFltKxYm9UnHigvS/WIrYK5Qi9sqFi731'
    b'8gMWgMBiVTbxmfFcf55wWcsxm2fmVZnrb0rZn8Yx9Wg2yV6m/pScb1EzhOaTHOE6nsZiEYyBHxpOW5rDhe0SU9YpWwROXm9KNSyt'
    b'OT0bQizqTGhBdd6ao14QkV1JLZeC0pvJnLa678X1YRg9D+lspeJ7Gs8+aVRPGg8BOoW97fn9ap/X2m4ANKj9LBntlgCpESFv5sx2'
    b'WlLKfRRGUdl1tsAphT69+nPr9WvP/+ray6/WBSDQB10v4vXpyhAhh3UaAnyD32wGSIZy9pZC0z5+1ZR+pdWT9PG+3A7xlgswyUAW'
    b'kVXkN1QpLmiYgbcsYBNt1ZqKuQ3GEv/zvaLWKtnXXTScXtOB9AZDVt99jJ/ulRmX36S53CWgc6u3KRDtb2lPYGgPUPSv1OkjLJhd'
    b'VcsX1p1BzOtjJAc5/uO7lI86/8yANkJPERS9HoU6GCtwMwoYBep9qbtcbEXrAWIqsV+gwG/x0BN8dgqB1ur+rdLnl/zurVqj7xJ7'
    b'HF0fmIlum8I2upBLkdvZ6S1Fhwg1Hx7yeJFHe1iz+P0XCM8TR/ySsxziZdsjrK0MLyDVYNyMCIX9u7+TFjfzIet2ahQeX8OyUek7'
    b'NiolyVCintbyxGz0klYMpRnnv8BfCAd5oQ+iQeFwqW/z6NQrSFBB9CZgsv4ZKFn54n1LHh+w4ZARFzBeqGxEJSBl/FMIezCKCRO2'
    b'FkohVL/4GR2oVMxZVfQxV+RXqRA43F3df8wVkeo56v9+gpxR1cx44myFAjHaZoG6qqz1pn0cA/Wncv50gZD0yPeXjE357UJePwQ/'
    b'J+8bQm7jXlecJPv0EenU8IvJiTJygiHep5DnwY7gY/l2pjPxx/w733AoQIB5z8jWuHIjng3om07MNcE+p46C1FDCkTwMHPc6RXrI'
    b'Btoa5QIA3p1XaKx9AQXPXbv2Gh50+UQS4lFnYEjAoOCtTdCNjF4fyHcm7tqojELhn6Wo5kcTOaBBSAtOAlYYQwS1QHGmffx/qa7+'
    b'FIw02lPLLMjw8Xj0Zq5SXzi2eCYI8j4lYVM0i6lRxwZZ+pXrxbY6ZZHoM1LVRnJ8lGxRSstLMWdRDq7KsYCqPZOAjg3AL1VUqjnI'
    b'0WBYEQT0iTOE4CHIgljuoiGlKFt+EY71WBD8HDeJkIMumaLV/R/QzD68u/rzLSSZx4bUkcvNVZG68nRWRXDoW/3pEX7ijgsVJ4gi'
    b'8Cs6aqrfg6sgUgrEucl6RpYl2DLiCgqHKxkZWxeXut/+TJa68+vbwlVka3/C+KxUzr8OQS/Gi+aI4ycNLNTYN5YS0oxdVp2lLO3r'
    b'uEsi6O+m8fTGckFu7NN87zAqFkxad2kiJpdZSObgcpE2hD3FQLq4n0RXP0sX6T099C2A8mQlB8sbNgPH7A2E5MsGIbuk1gozgKXw'
    b'ruGXXRVLU3W1mhO7fEGkntXgq6k/E3V4ckSU1VxRKvypPhQOCX9JlKeg2Rw7Fe03kcoL6X1VuxjdC8+8+BKhe+WZa9c4ur/d+ljd'
    b'uHKhwAV8aqGADt4R7yc4yTWsu8u5qAiP4Sy4T15GL8Glkf8IKB6FgUd0bKzxS8rwuJ0G/4Lne6lkbIp3S5aRK/VRyuUrEEccU1Sb'
    b'D+Gz0LhQxsXY+Ah8EaWbKP88e4Go5gXIK8HYHVWBLSKlOUq/5jerVXh+CQscTIiLej3c/uWrazxPozcsl4BHAzJFTstPnHAlUUpx'
    b'FYwtpM1518SHhxDERrxSJjHV+WcglRLFpYFBeAxj6ALR2J/gRxYSVRUP+iF6kL3OvNAr0eCBvriNncvmC3Okfx0hJY0K7Eea8uvC'
    b'TglNX2cxWIYNc8gbG+DP0gKPnBLzYbNWaW6nU/IEpPbr6mXT3itBL4jrsNYD4scVxdS3K0fb+C3VZaO1U8E+eoPNM4zyaHfs0V9+'
    b'kPSBmnAluwqE5clGa5wNFtTD6NoctEWtLXJ/DKJWgXb88POqivhGdYN77iyCKCRRmfQWCvv9rWrJm3uqxncj+wsTGx008H0cr3lB'
    b'IZn9wq0FKa6cwbhVNLgU/arc82DN/S+PlNwJDSVcZ9/8IM/BVn/8CIwMpm88j1p+mOZRewIzhTlYQ8OCWgWL5mw8TRYYlQgHIeSh'
    b'DM4jlcKIHFzEwEG57LmRH3hg+VDa11SxaFRwXP6yhxvhDWVx3wOY7R/lUnOALQRo/NCKDKuq1MBUp1Yav+aTdp8OZNH0F/DQR7CI'
    b'Q1jMF/8eM5W6760ZlSeQRwdYeEsYLAqY0eQJoAO6TIyVmifhgwgjoxPmLotA5juj+mTNc8qBgprS4OgCH5aVlIG48oRCpGSmH/Fi'
    b'U7/ASmc6ZROvAuRqYmaNoFJhIjCpIxvy8XXfVEjL+UHxWjyJrX3kqrgQFOcMfxyAU6us2Xqxp0eYeFcgPtIg/0uieIOzo9h68zb9'
    b'6lpFHSXJdHdn5/j4uH5s1cPocMfUdR2PADHScQ7Trcjlir3rbKGRa+xjtvjyAK+C1gFh5LO4wgmpwsRFe4ODZJTFjxPKX+Mzke7e'
    b'zK+Rf4uMDgP5iutrmMq2YjeVy5mrMrTUL+kaDzqKOQadnHUFsg1RR6EmQB9zdZVeXdfq+B0mqXwAGxB0D4AxWKlPRqp2w9tVr1og'
    b'UQIrQUCwMzJNU9X4h4S76iWzZdk2/omb/KeF6m69nRY5aUJeG92EnohfQ9tx20O80lpCa6QNnhODYEXOQt1VLcVWbxZZkjpiKXTc'
    b'EU/pmLvXQH+Z9gh/6Vcv25YmVjsVwV0/tf8V4U2k8V9blvhTM7A0DrkrBtDfReoeTDf+0aNsxW3HHTBH1fATzl0e+q6tvt5Kl5lS'
    b'nwaE08LfMxF/3iwk2UL6+BekQJ07F5T1/D5eEXcXuXejr0W7PrjjEne2jStWvblr1pucwCkZqSvqpeFwYLfpcnWzyZpDR71ZCruk'
    b'ASci6AVoACDekbdjXTSb0/qEB9TFSFruh8QNC5P2jPAAvtyGQG/Z16MV2uT3aNQGW5effJ4/IZnjrXJM8vDBkImaVP158Yrt/IBS'
    b'yfl+XdcNMOlzCHyen09hcyeJ7wQQ/oB5n6fRkLWBEHcUhjF7hW9HyeIm+KE6P0nCzBNmyp1A/UyxqbRkwbwGTKPn9eMwCmdTWcnu'
    b'cTx9Wbq+IhFDDLjNH4u6RQe5fCghKvyFsNgZT2nHEaDHD6oEWK0GVOWK5IVx4Fxg0Hp5XkpijyMG118cRrlgYeQrEUPvVskfKGmI'
    b'Xx4UYj5bq4kTJH6gV0sPhTlCku90M8VJHAR83m5KhjzmEQ30QtNo3JrvCkz0gleS/WA3h1xTJrs82b4ppymeA8ojrXWCpPucTeKR'
    b'P0xEPpoLVYuRKgT7zWo6aBoWDvZ4mTonOMAYXvLKHW9yZhUFE0/a6A8OFk5rn05FMX86etDlCTo/CL2itEG0rFyVVZ6IUt6w8RhV'
    b'fBwlqvn6OjmlqrpALfSwXP7OudbS8f2OYqJOFhrXJ5tNhpCxxSPmFc8nxHQ5d527Jr6tTFlEdgWztEl4XAEOXC5eCN8wVeEgP8fp'
    b'9PxEIqisUSXPFoplptIhixwd++MZfnnhXY0vPCUvX17feJQhXA8D+tDuZ2iBuWuLVQr36NcYBOkCIRKKK074IfKSFwCKlzzKVwBS'
    b'qZRVSyzOiSMoeFy7znAju9BQzK9yFWR0jvx2snSNlLQXzfReXj320qN4eRR2g68aVS2/Oelk6abIv0/aI/j0z0ZpxJQNu8mL73l9'
    b'zFYrz99Lq8amVJYKZcf08CtL51Mu7Ou46sIi81cQSnTLla0VPNOFpoNTm1u6z1Cuo/IbXbmFblxDHs2aeuytCfn6NZAn6k56I2wj'
    b'JcRzYV7zNJWuf/zYLZLCDZJsJy78aGTT3R8iO3OQL/FPe25kF0HABd2sIuz/B1BLAwQUAAAACAAAACFcZrCXNrkEAACgDAAADQAA'
    b'AHJhdGlvbmFsZS5jc3ONVluPszYQfc+vQIo+KSstKzAkIUat+j+qPhh7CO4ajIxzK8p/75hLAmx225ckxJ7bmTNnWJdgCy18IZnS'
    b'x5ZrpQ1dg8jjPE8zxj+PRp8qQdcBDyMSpJk2AgwN66vXaCWFt47i+LAjw4FvmJCnhoakvqYXKWxBS1ltttugvr5zpvgmDILzxfO9'
    b'CP95e0Ozq9/If2R1pIMH/CctmTnKirKT1WnNhHDHXLGy3oQ7dEQ+kvPlnezRA169+gXIY2Hp6F+cCwxAYnesz2BypS+9ry5awQQ+'
    b'Bx7ZYhGJ+1gHJNgGmTjcV+sZHpQ6CITRdTvDorvO9/fVx6W4YXiGib93vy3Lmv5Xw7WBphWyqRW70VzBNWVKHitfWigbyqGyYGYu'
    b'2r9PjZX5zecazypLm5px8DOwF4AqPbK6A/Y+MfEK0g5oBWmOZg5NGMAiYQcWcWAlDg0FFmP6zq2D1P8ItlAOKWgj0Uv79NH1cCDE'
    b'gQvIydgXh1ngBYMhV7qBZ/VedrJWV1PArGEVxjRY0isCHeLdNlsQaPuMzQ9iB9uuOCqrAoy0k0rDyN08mQav1lpOMO3yakf6uJzD'
    b'cATPJdo6PJFOY1VhX1a4n14aqxnd7J0b14PV8sqfzEjmN6CAWxC/WXOCv2asCaMojMRY51BcfEiyAxtLZSwneb5koUdzzU+Nf5aN'
    b'zBS0+mSVrICSJ4ZJJDjs0+HE13negKWRy3Pt8qxZBcoroml7D8/SsZkejssLfsRQjslBnm+75J4O677tudbWQ6MZezp/LplhOsOP'
    b'3aOjhOcC0gsi4WcG2Cf9BKh9ptRjXv2Lwe6w6nbBhsN9GvPB91kq2AmEppcc1IBfS4pYuFq/mz+qILeTNihWNzgxw4/e7uyaid/V'
    b'qUS+cYreT4oZ99zMwnJWW4n8GL4xoABqdf0l3jhIO8Y5pIspGxlIOgYu22aL9+mTmHI6fagmcrCcjhXZRSTeLxyhZuBn36ZL3xfU'
    b'5gf9CMt50JOfFzg91bgQEgawWAhhSOIoGuZgIXZHI0XqPnyUOvzHggP6VFYNNVADs5voPczNWydpyQMAH4GjYTLOX+/0dyHPj4oP'
    b'j4pnpbIoifkLBcHd4/eUCKYuvaZErn0jdYxkEU/SsZRMaf45M87apc66lEedjZzOzoz/m1GP0AdgOGHTYFAO0exNAa20wcyX7Bms'
    b'sTmR6HXy0dtgFGk3ov+nPW6dDtvHww71OyeYUDTutX9cy33LgicRu+dZa3bx7j6RCWt0dVxiPxeK/VMoGOT7+1xkpsPQnaBYIqIL'
    b'l/dvbk2Ylkz3GwMe31d/lICau3Eo9LyJ9+49pZ0L8oOObmVM29WtlPgH/u7mZ1+JGPy0fHbuhWW80HX0dRPHxkVzGHqJnAQLF+c/'
    b'6IxHZqtzJlg/9Kdu5zJ8n+lR709r1Xhtl5yP7MQdRnN5BTFSLunXMlmo4sQY+5RL01gULamEN2yBKPj1g0Fli/76hryNFoR8b4Fu'
    b'X++mpdJ/9aBkZpi5+ZW24C0AmSrfflEh1wLvj6MQigNMF8fHIcLd/M2+fEHk2BHZa1ee9+RX695Ke1P3kY70xUuLV5AlJ73lBE85'
    b'uh9cvESSymaDTLPizVtwMV3ybXVf/QtQSwMEFAAAAAgAAAAhXKXnHkcfDwAAJCQAAAwAAAByYXRpb25hbGUuanOtWetPG1cW/75/'
    b'xc1IrceLMXlUu5LBRkmatpHIQxBtt0JoNfaMYdrxjHdmDEEJkknciAbSQIoTp2uoo4UAXVd1eSRES770X9lvnvH/sOfce+dlOwkr'
    b'7YfE9r3nnvf5nXMvohgn6Qy58wdChJKlEMs21ZwtDMPvnKFbNrGKmmpbJE1JCDElXTYKKTIpOMu77lLd3ay4GzX31br7qi4kiOA2'
    b'6p0nS+Tqp872CXGah+7mmluvOC/qxLlXc5YaCeIcVJzHFeK+aLV/OyTuswfuxiHprNWdg2N3o0Kct2tutUa/VVeANWkft9ytMnEr'
    b'vzkPt3G987zqbhx3qnvO8pKzvJUkzqsl56fviLtUcx6uI4PO5orH8dkqcdZbzgYos9yED3dnjR8TphLUImvespWCZKs5tKp9UOk8'
    b'OArZc3/Dvdci7nK93VokaHCljta4jarTaHaqYNeTLeIC40aVtFuV9v6eWz+hFMv1zrMaYQ7xLHt45CntMW5UnBY1t33QcLYP2/ug'
    b'+mNgvNsBL+yUnZ0Vn/SfJ+iL5+ALqp4nDtzX3n/jvqk5e+DIh29QE+Zd3HJ+bjkvD9E5xN1cChTwzbdNsD2vKjKa7x4fdZ6vh8x/'
    b'ugbatw9OuJOpoq1F9EWn+hy4/f6a2cmNZkFGq9z9Qy8wzpuKW9+lLlhbJTQCuxiYdqvcfrOBFrv1BtjaE1LU320suhtg8sahs79E'
    b'nEct+NaptOA8RALoKp1qw4vy9jEPOzXXOSg7j5+jWHer4j5rwscj33iwfSFIclu5bV8zZEULEl22U5AN+y0MNBjVPKTuqO1C7oLN'
    b'VYj+NhjwHHVrHxwBVbv1hMqinsckD7nj6RoYRH131KQq+4a6Tw+dp5BAxy88FpDx+28hDbmFnZVV2KGRbK075RVIcXAVce8ddr4H'
    b'MYeQEuA+YHno5c3TPlE282CNs1l3Hm0BldMAkq3Ow2NqE0tooA78RwN+UMaKgi0Wacz1sD/IubNn2606KgzJAu6gtfn4u/brRsg+'
    b'yGIgRyJ2CmJO3AcrwJkeZMWB4fv1pN1aBWpMB1oRa3gU67l5DGQIJxhGSAPmAEiq9tFqIMmztKAVwdRrYzfRtvOfgIY8PmEfg6LV'
    b'3fa/sSS+Bc3Ree7SLs2z4yMvtSBrK41OjRYTyGGnmCeC8D1rOj9BZlVO8EhQdbQgGwhhxPmhDiRoPRrDoWqn2vlHBW2CaLitPWYq'
    b'mtUNbt2ZqhakaaUrVUMmCzwlO4tNSAwa151N9xUYeq/p7iBUk/HPLxHfCXV0Ko3x9yfuwWofAynOOat1HqsQo876W/fbMvcO4JSH'
    b'e5DR6+vtNytojpfvDQ+AusykTuEI7/y86zw6xohEI5rTdTDv8vXrYB62EzSvWgEMoDlB1eGAg4mEGQJVD6B0b8vZayHIuJvb7uaq'
    b'87L5+2tMb0BJSETnYdOv36NfICUpdO5U+4YZQXR9jziLGwhdaHut6t5fRFn3alTEQ6jhzVXktF9zfjrBjuC8AufUFt1nv9AEv1fr'
    b'3C/zNOis7HYqh2FAOH38izTwBUXSUwIrN4imkCgosopL7hb0z+d0yTYVJdWFYZqqK5IJZDS1Oz+utF+XhTASSlnKn7Z9IGOdxmnt'
    b'ucsbwBFwEqR++4jBBw+ZkKBZCdTgj1+PaXXyDdswNAt0OGp2agD/j6Fmm0ycptgoEjkmCKiuGdMJlA7CBSo8NIPkDRMaNOzMSlpJ'
    b'wXmFfknaxmfqbUUWP4kHtDCgfAOUopUzTMVKMEo645wjA4StJvOqZiumaOGyRTi7eFJT9Gl7JuBVNBXYUfScghx10M+wJY0y04GZ'
    b'QIbg3wBbpb9F/CkCMP5RH2K0vo7n4kjxURzMAv75kp6zVUNn49VNSVc0GMRYOTPZLAIJS9Etwxwv6czH8GUBdOGOGw7RM0LYm1Nh'
    b'QptLjn9+4W8TV65P3BhPmiUdHaFaKDBC8JerE1dvXKcEYV53qO6JvKRqC9EDF69fHPtq4upE0phVzFlVmYuoQJ0LB5guybwm2dek'
    b'omjTiFHxnudn05nZJLUwnU7b7Fs8WQBi2BHtpFQcmIX/4kPn4/GwCAnEghtogD3PAB241nMPOxU+gylvpW9kv1ZydlLRYcBVLJGN'
    b'tUykOPmNMp+Y1KWCMjXlj8MBA3BP2jMJXCGa6YzpKw9HuYYeuZ6GA0nbLNkzPKMSJCvJoVXuhEtQHFDG4byjvVqxS6ZOYiO2GRsQ'
    b'gT9IodJGYySnSZaVFuZm5gdzMwYoJcRSsVh8IJYZsWcwAEUlLZjGnJCJDaA9A7GRIXsGNmVYCNJZxNAOglIJGulBPU4J5V5CpAl2'
    b'h2wzE2N6LsSTXxuqLgoCN99Xe+YCsGD+naQfU5Nnp5ADbIwUe/bO0T1c5/aD4VJWUzIjOamINZIJ5nsoOK8NwY/fX0cHTWe7QcBj'
    b'WH5oX28FDsQ+GhnyuILDFAktNsO+yxmakImgHndglIJ1iL5bbB5mW+gv/MYEZQ15Hsyk+Ug9Shfgk5obsl9WZ8ORzhuGLWRGYFI3'
    b'9OkMztC8VeKseHAE7Y4gnN8HVTnNiFWU9Axvb/wiwq5k7g8tbEB/Pu+uPGKzZtl9uUEu3qT3tYA1dtLGEg5i0PewwW2t4ZTUPXVB'
    b'I6y4m00+96G02ABDa5GXKjgdAxUbQGD2UDnYg9E16PigP+o9MgQOYHm2EAHLAs49/w+wVK1bsAJ74HqoLgH3hTAB1CrsMrJRn23K'
    b'Y9tFipgncuIe+E314G28B3Ap9iRMRbIMfSrtsQpuJanQ2BefRCChrpiKoG8payloEzL3ICYCVQxlsYsV05TIVOQS1LgoJbLxdEYC'
    b'6Myks/D/qJTKRmAX1buRR97pDK9ezpbWtoARFgY8vXFGgX34KIEOuO2slOF+SqlSABgDH7SQ2wfMI0hu5CRtHPIozZKJWkwhnNoJ'
    b'yJ8wWQdIEEkLUVJr+9H1gy4PNz24YmFhINVdmiyfBboOVVcAqRleEn5lQVbT9ZFsxi8OLh6ZZnm+h1n0w0/iVpfY1STC0PcJrSUy'
    b'ohQyQ1Bt3Dess6AYWO8vCwv+hwaJYF4fOdyfUSnUr++Swar4lKjGgdw9qrcPGhHfhRGNBedGXoQU9oGFuxSWPJeGUGSkGJZZUPB5'
    b'S8hcvCkyxKL3m1YZBtN4cD2jLxUPnlDsbKziVRXR8OmJs7OE4767WUOUdIOZHVi1wq8X+ExUr9BBn/aJ4NkCrgGHeC+4ABdEbqV3'
    b'bWpUIzd32hJ7IRCKSlMKMMVI+DOKheE05u8K+OIFQ/nxCl5BXzZDt/mnaMsoy3LagMJ+omO70NUiM6w1eE0v08XbX++srMC6+6hJ'
    b'2Nj/nlYYdHwmIbhZhG8t/ghj5dRvVHsQhiZT98eVkRxAReZTJUcHzFtw57mMhuCTlgndHjdDw8t7RPY+j5xG8Dh9EP0MYcDuEYwJ'
    b'GnktOZ0mcJX3Rd+cv2WYuZkuqbqeHKM3uZCgi7JUeB//4HZ2Kv6fwfRuKzoXkCDvF/zl6STDLf7Dki8b+ux52RfceVJ2dhb7CHrP'
    b'BBWpek3NmpI5P6gbthJCnOVGe/+ts7NB3Aer7vJWp7oLpe4Dzn/KZbdyTAIqzH58vqRvefjw6GzX3B/3uF8uXb7ypWrPjBnTANtj'
    b'hmVx9b03ih/3eqv7f1IXC+L4BXZRfGF4iRy7iiRQ3HmzFH7tKpPeGhlXpiFjYazx9EQIqi3BqXehUAiEipKq210jWLZk2/R6qcrp'
    b'jGzkSghSyWnFvsLw6tL8VVlk4CJlB4UBVY5MGEVEMjj93pOUyLtvAOwTkY9zMjHyhN/w4MJkifiMEY/79zimnAgyk9AVL9rQBWBJ'
    b'EQXJVKVBS9HgoCILiQnY0KeBDm+lUjbu3+xCDGD9qi4rt9Me1ejZ1OA5fimi/1M1+wnSpKyiaYqcnRcSIVegpOHQSVXXFfOLW9fG'
    b'/PmUPYiQ0ehzQcofXylcw3b/7pCKDM7R2VXDu/Sd7nedC3/Cd1P2skdg9A8aMjkHnU1IkJ4Xnw+egKQxU0JwxWB3EErLe3HXkYVJ'
    b'PrknvQBdmr94MzrzGiWTPs6wB6Tk30uKOT9BqQ1TFJLoY8NUp1Xdyxp2IjmjyrKC2XoGXRDZQomXUbDOhmnw0CgR8AHRv2excZdu'
    b'pYgg9OnSuhrUB9Mt/c7MhqFkxpAHGZkQiQ+kz/S0Yr77LPMMiBwEU72zal48w7jdvXuGs4h700Fe0ixuMHfahxKV62fSnJI0ZdBW'
    b'bU3xhHEmQc72DHrY8hUTkGzmPILDu/hlwLf0j2ivT9q/tWAwOQ+DJwMVex5v1+yHEHkD0QxLEUigc1qIcCHO8r/axy0hwz5hOKU8'
    b'+s6GPE8IS41Mv2kfUUUgpqGBNthyVMuOCudS3To+rgoBwnc9PlF04k9Pqpygh6fgBhbrbzA6zUOLGADnQEwgsmRLg3wxLXirvmpc'
    b'LSwgWOPqM/jEOwMKpHcP5o5Y8JaDq+xyoPBUlsOHAwn8N3xTKRoKZyHCQ/yU90jEsphGKS2CgTxZ6IIYTaB+pcvCG09KsnxlFpw3'
    b'Bg5XIM9EIaepuW+EBCWI8ulHi1wSKJ8XQzIP9WSJd/CdC0gncmCVlrLNkrIQ/zA3KpkeTGe8BgMlR1egO5hQowDKjEHQgvw+adzm'
    b'e1jMl4ySLkPLuaypcHocjBf9nhPimqPbfx2Bw3Ddytt370bWM7gOps10bXxFD8DFqGuZ0mcNiH0hHomF18EWIiiUlcz0e6JEq8Jr'
    b'yh4C5mYM5AsN0/cAZqoqD/PhYfh0MwIPVTzcX0GfDwfGmwzS4bgksWzwXgwybknZYXAwyAh0HfYM7y8CRgvZmNN7os9k4eCR7hlC'
    b'Eio+EVtJWiV4c/WbvXdOhpuDqlM0xF580TSNuXEMZgoPTorqwLn4R5QHu2lPJSjJGOSBTxHaHuym/sIoKIzw7FTiii6z75ETUwuT'
    b'zE2wOjUc5HRItfgdRsFr5lMlL5U0jCP3Xph0OJpFXtW9M2ZYmqFKOsP7fpy1rKi38I8OQT+M5mNsksIikkxNMgAsmSaGSijCuCJM'
    b'xeKjfgoEf71gqUkZe2+Bd+96P+mgI4ziz1ToD1NsWuOZzPvojDF3zZAl7XTJjYnQld3R5yjEI2/0Dt4Qx722mb4DlkFjFXV01Z2u'
    b'zv/xx2fYEBJxIndsWvffQzHITH2jqOhxzyQUuzD8h4U4fv8vUEsDBBQAAAAIAAAAIVxCn1OplhQAAOVHAAAKAAAAc3R5bGVzLmNz'
    b'c6VcW4/ruJF+P79C28YB2geWR3fJNibIbgIsgsUEi81LFoN5oCSqrbRseSW5L9Pwf98qXiSSotvuBMGkbZoii8W6fHXR2XZtOzgf'
    b'3xynaJu2c/tiTw9065Ske97BqOueyIl2W2fhxV7m+3LsSBscy33fL/lYR+qeljAIQyTY8MGmPsJiiyAK/SjiQ4fzwKelQRwmfKw+'
    b'PsMIraq4qvhIf86HBh8lYR4WYlpZH2AkIxuSC0KKd3KEoSShSUX40EvdNnSAwRzmyeWqusPFqiqPMkHvU0ep+eyhPbZb5+Ev//GL'
    b'898NfXN+ge8PK+fhT6QvSFkTOfCn9ti3DelXDj7Rn0hBxaLnYaBdv3WKhhxOj0FweltF6+DldZUmp7clTqraI1AXxZ7jw9BP/jp2'
    b'/nKEh1YPf22H1vkbOfbOf/3Pw+rhF9I8nY/Of7bDvi7g+7+fTg11/vZnMeL8lQIpPUx3e9rV7KDsDrfOC+keGVPZhjkpnp+69nws'
    b'5S/sSkdi3P79OOxpXwPZx/YIJ7l8++F85O2b29e/18enbd52Je1cGLl8y9vy3fk4kO6pPm69nXOoj+5rXQ77bZB5p7edul2HPGuA'
    b'0/CXHodH2jT1qacOGRzf++54q+4pJ49xtIqi1cZfrf1ouRo6ONGJdDAfmPR9CSS5HT1RMqxU4oEQYHV7XPW0ocWwqo+nM8gxY259'
    b'3ANDBnMKcT6G9lzsXVIMdXvcHsixPp0bgl92jvtK8+d6cAdycvf1076B/waXM1ShSS7qfPCfxF47pzh3PXw/tTVeppy2Leue5A0t'
    b'BRHjd3ieP3BsB5c0TftKy10LglQP79t1lF2+EXOLgb4NbkmLtmMkb/GuLt+2VVuce5D6voZ1nY/2PDClA8lzQEbrUtw5asry3+rD'
    b'qe0Gchx2Yp7bVlUP6hKe4G5/3ddlSY+/OR9A5qkh72yP6aHLt72/2gerfbg6rar66dzRSRSmH52PVxAYN+8oed4+U3rCAwKlW86D'
    b'GrmnSMkiKsIkzXb8tK/7eoBjrXv4s6ekREEU0gcMPWz98VyLwAs2YEFUgUN5Sle+t/Kz1XqTLMVC9fEICrauOnIAirm4guA++mCB'
    b'QEML0hSPvgci6TqB80NwTOjycrnc8TOCRjHWkvPQqgsDD+DHPUWJ2SYRKIFkXwVGZEdAlODZgR76bUFROnb/OPdDXb2DeMFXkFhm'
    b'QdycDq9gk3ZP5LQNEryQNTISNn+eboTT4F5bGZ/14e53jI8uWxhu8bUjpx2YRZjCxlCr3bUXx/Sw4zag/p1uudHyU2AJmKUYrFYA'
    b'crFU6agPT5KBIZ5UnJp9bvN/wPWCrR22eDBSH3dV3cCWW7AA72BBG/roL528w0eOtO8fvaVTH19oNzyuN5G2Tz907fGJKzSoJmdt'
    b'7F2mGbn+Y+p5QoIUeYcVD0DGkbxMDFQ4B/JYbWEnOhR7xjnOgIydP8XjZ/z4chFiXebTqxXDpxbEBbW2o2hxXijbL7Nf1ImUJd6Q'
    b'5yBb1VNxt7hU7szHKSoj4tTbMYPF92NPO2s/6dVzbPftC2rEOPAr6Wrigk1CI/fziTzR36T9mbyJtsKWVAPKvjzow8N0SJKDioKf'
    b'3wmldf1JVFA46yPYHKlOnqrByuXxU1Rtd9gy2fk7iIt6svFndjqHkp6qBFpONNI8W9lf7pi/25OyfQW+u2g+UY+cReTnOY2iEtaG'
    b'dV3wGD1drRu4QrdE6GQoZt60xfOOa0gynRo/CkOG3vDcb2Pv+7WDa6R4zoaREeRZUW02QIYwY4rRyZKX/WX9UtNXF21mjZpzVVDp'
    b'sbzDACE4GQVRoBkwBqtgHYJihKgYQJofMzPFlnkbbmsHrryRAsvlN7gi4oa1WnvhaKykpHuesjdMBL8iGIJ78DtAydOcTR4nyQad'
    b'lXRd7tCetpFGFD9vCIdbhey8cYTojV2w2MFf+6nFoiYGjUmAjjEQtkpZPPCZlcnQymzmi4eWtaMZAza4eKgujsbbWCqyLWUjc31o'
    b'SwoAKO+Ni2QOSRGHcBRmxR3z28Otl4akJ8YVeJlH/Y22nwRVs1UV6GWsGumrqhNvWMzQsJjgV8ajxaj3OEHRrtBnQm5Syw3MqQNH'
    b'Rsufh+6MJlPQyClYhF6UxJl2eD+GsMcXJC7KTQUxipDirm1MzltUCMdddBNb5ivwbvDOJQxzeFyhLtmQnDZg6+nQ1YUr0PC6Byls'
    b'qPjaduO0AuwosyJ84H6dniIB7x791gQ58W4RbJENTeJU+cr9wKemuVXk13PAfCGjAgujBKB+rSHIOhpEaL8Zl63BDkmzKkWRwaMD'
    b'eROfEXru9ABiZ/rea7IuuOKpyuno1oxBhLkNCG3WpD2hb13BH9zrNMcAujD7/iZIVRaqBxdOEF3EOOEPUtOF7W1oNUhA/X/nGlCB'
    b'CNrWp66GOe9uPuAX8oRObXxYYWs896zKVSfCj9+wV+qZPDzTqKAh9Wn1qfXwPYN2Ca40ouUgR8Qu567+k2lg+LhpU+I4DbJ4Jh9A'
    b'g8IxPcAiCc0gvBQLgHrkQbTTV+VTLuoa4/bKSkVeJRUEpwt+z4AY+kGbcc0MS2Cj7hnkYB2jcTGQO/d1/66LBvB2ARH5NAPiZcA+'
    b'zAjmBHMWTHkMe2P4UsmtRb4p8rKAJZmRoy81RLsF1YCAIiz8u01gzBX+0J8PyDbnQ8qdj8+Zpo8z4TNZCrydmUgA1TmA0g7uF8xx'
    b'djtsYAH/ui/aDn0A4+1qzbIo/WoNzmzYuwXpStTDtjzjVXfta89jBgiXIByHX7WrR86Qbsr2+L5X0qfVApx9HISO9x0+EtAu4mTe'
    b'9+VXAMRmTqt+Z9kMq7IgFvNuocdDOPEc92xfjuIs+DjiRKnLGubyCvTQhTPeKQfhaNrwe0zW+32HSVLPEi5OT9THqv3kbKAvFDfn'
    b'9PsTaMCzoDvcKGzMdMPJtXFKKi3SEGB0rlvOEAwLGXWtLEhJbhw+NoiHoN4SD0tbXJUBA0sn2mHwRkDz3JIOpFbU4qmryx3+nwtn'
    b'hhFYCx4/H449ZnzA5z56CLurbumI70HkIRSHESUHgCIFsQ7C8yiSSQCg843nvlUH542yORCWglOc+mTwGnLq6banYBvJMIIT6Y7x'
    b'AtBtsRVA09/bM4CN+o2WxuLD/i4Z0/x6fEVq9HVhu64f3GJfN6AgLNnIhGeLNy+DqfT77DkUfKRKhveBoqwFbYBV89xHjdlzNsQ/'
    b'0R26mqqBgJenIHcKDz939tZYZBFkYRDFpl9Pg9ETlDGNq4jxCRnEML+wQJjSX2pH2G5zCgIHYT8fy0knh27kP1iiA/AmIhzQME+c'
    b'S2Syu/YJowcNf5hWdMONaFAEUZSsFmEaRnGy3P0O+lLSt63ra5RaYhKw6gfyBJePk+6IWUiyictE8qny6Ibp3Kd73JcM6rg4ophz'
    b'Wye4oeQRo/vSJLzGM0uUINhb5DnxKpok+g0KiKWwwo6usniT5iE8Czjm2aLr0j5ye6jaCulrNINp926ahWbmvaw77ki23FhdSSNK'
    b'usBkmqnI2x5rMxn8dAx/bsEErs3TpvWnCa90uslUD8/5BliGG7PpozjIDXqIq4q9cS5LuJuMB5FFgfkiMlJQC0ImSjRzAFIBNnlV'
    b'ejfiLcXWhFnsJ8SS85CuFI07Q2QmspsTrOvWAyrXw5iIBcpoXhnphIjXQPQQwc+yTQ4g9dS5p0ZNUqqXxYyruC2R+GaZ/+Blv/Ij'
    b'JsqjVRblJWXJE0GjD9FMw4pEuxeWRXBpVWGcDEMuplZRUzCV/6w+ylOF7NEFiQEn5PwqKnKom3fbbXnsfuF58lb3zgdfEc4ZQTDi'
    b'Y9DiSmwz/VhFpEw3O/7VLQnYia4DFkROKAcFH9YpX1x/Pk3KjBbzqTiTXaE8QlVVYSEnQniV+hnEj8ZzMT//M33XsnX+qIGLIizD'
    b'spQaGjIN9XaKH5YmYMHNGgrPXbCHV08fg3A1ASAAOxztsFTXmIiIPcZpdYd69OyZkcYL4jCLTLn3Z89zKS9pxZM4dpNgGHK0T4uq'
    b'JJuURhggoviBRHEEZh5amDaOdI2yi4IdQFOYFCku4CuoMUkESHRGLobKtziWGPKzopyJqsZoEa/bn9cIIhu4+SRxkQWJkfcxDpxr'
    b'yI5ZYAUDRVcwEOAd04RogpCEXhRKU8KyL19HfOpmE7i6DYzSIPFIsFoUCSFVxdMgtKx5VMaB9BeDAzU0QI++Cjbfl1NNRL3ffiDd'
    b'gCz+ctxsRKuJQBCsFICsMJOzn5dzxrKK7ixleMeznYEI+e/N+9qByez4bPPYvrTMNU9rz/ODm9jiKr+QHDDqAFwN0Nz28BxVWXeH'
    b'jbSZyACJQkGwXj3fReTzzKhQ/Q3rNBI8CtgyBzLT2ef9DioLFCUXrOdbgayNHRnoNcGDaKe3Gac71AHDF8YLZEWqJ5dDxYXFZUgD'
    b'nRrRmMN2AQRFtsFP/k+sVif+BBY4gocaKxpmZpwUSLkt667uC3pvbOz/FIzRX1JBVCMsXzSP/namkbSu3R8IhrcWBH0Bo3vCPjeX'
    b'N2+oGc3YAN0yltFRAZZ5wQKC4gxKAA0Qv3h+Z+ETs0UzRyjwujCBzBI5H+BkxVJzptli5yKksT9PwZkZNs1m7e5t+5r6vsJ05WOn'
    b'ThCv1n6sd36lwffl2O8FMdjSONSvJRmIC/dQtAf6c0Xq5rer55QIQ0XI0SaEU/4TRPtRusq8VRJ8nWZHloExzSsbBDNWYo4wzYRs'
    b'/MlfB8F9/YBK59+Vxh6NCRpnlqNrwJAZTdUTOT/REeqZFVuIMdJoY3HrchkOVwMuuHyt2oQMUrc9W0Rv0qf0eTDz4AC7+3HtXNGJ'
    b'Mb0guhBFesHlqSLefhIb56niKqo8pcGEfUID+PdH7FXBq+usjRR3JIYDI86+LxMvt5ONT7O6GzdWoRWmTbjDOQlve64Bg4BVH94h'
    b'ACOsZmKz2UbPxTw7qy49uha1fLoQXp9N5P1ht6JN37fn8cTqG8Y1SzeZeoU0g//FPC07wSrdm7JC+IJPOBAgf8SczKGN6JsfB2nq'
    b'i65tGoCgo6Hw4jAhDq90JuN2aHAtTRJzfMh7y4xspmhAhLBLiNG4Luxqy398isI+LVkQxi6J0ZTd42jmxkcqGAAE4KTuwqsQDPDZ'
    b'JEciGzWpwxcTOJjjya0/cR3hSfKvYT2PYk7X3OpK3TRKkrQ059oTolpRA+LcwHQfWeZtUjNq5f1iQRj5cRhOO+3rQYL/Q9338vPx'
    b'fMhpd7sUpYSwgWftF1R3mnJFaeVX0UXZePypyOCA2cWgQ1cd00JMJiixZ8tHCqZk+bS1NVtu7ZGzJhfNhOE/3UnHEsRRSpIij72R'
    b'aJ3Cu/N+eQ4myFe34B3ZeonfbiSuBGqJ2pZi6RT4UhtwqkC29L42iFkbhaZspR8H/h3ezNLaYztLPglkApGDhOMboUi6eFkWsKqu'
    b'WJFuqAcAX8Mwvl/OMqWpF+eb5HLv8rnulwV0xxr9GOD+q32X2SwmxFK2toWIz6/1hk3OAmKVi+xCmcshZofMxhq1iWjKkfObzZi3'
    b'Z2R8vejqx5hJCbPvSv7MXnJFLIx1vpGtpz3iYEsVUU3uxWZ2EiSA0MSitlEQe3FhkfV5QkrZ3oJrZtujQ5eWOvKmDlQV+eDnObLR'
    b'96rqp4KceJfD1ZbqjPV0YYnJmwLwMIrCqNShrlf5tCg3k98VpWadAcZd+5PIgQKcm2FEA6xnXnFNMtuhT9abUlnmaYSlIghC8cK3'
    b'n2It8BaWMOaGUL0Wbi7J8f11TzuqU/cVSUxjI5EbYVszAsJxJL2VzFX7TZix8m62DM3zsir911MJZtHKkpnISfkErgA0ciU+nwi6'
    b'e0lhIJI2X2iuDU+zHm2tWpZaKxMKJfpZbCF4HIdlmOomOvMLn160Q9xsIkujNNaX8f0gCbGGq4U/Ktq/fKvadrgHfd0R75kJnbI+'
    b'zG5tvApkPmsNU6kYX/VawMlzmuoONPMucp5EtnOmmC+HASNoh4J3WTctKRkTzopMJB4P/P94oGVNHsHNVbTrQRwBFGPaqhWvmLn8'
    b'F2xyW7LXRNFjUJbgwFfXHuUrY/AjOdYHvjn+CogRYvaMv5eBmZoLPPzHZ/rO3l7oHTnno+raA0Rm8tW3xBaV/+8jew/JQT8gZ/rK'
    b'RAa8Lt/G40wVrQ0elFO+5a+6Ti9p8lYVOJLyJtfY2jW9OCS7paYhYgbTbBVbVxJ7Fq9a6yfQegi4e7eQnkbXSedZX530eWbeHjuO'
    b'Zb/Jf01tDbIFki0+vX2mwwBpAy/W98ICBdLz19hgqZGbtxUqMh4hk9RiZoBBE8/o0I+169FbmTRue2xp/U0ZTTl5cHNRGvLH2FlH'
    b'ZZJJn3Y2exeju5wvF2nN6ImxkqVI4pmh+q3ufrUfWbu+4DNptfpNcIRW8WVCyIrUasfLbU+I22s1bKMR/tMKDfppRE6yUIPn4bUa'
    b'fqrrtb/r2ZSLqN+pnXsXe/od7Fux427U9b9SSRRoVz0mD9G4FivVG+OujJqimtcf7yG6YkFYOf+aBRGCgO9BTVuyV10M9bB4xXFn'
    b'EbB6UiJ5Z4fRuKHrsuEZhTW6WF4GUjMfav1BFglNvKqqkKxh6q0W4kWmi13VpDHx9FedHPN1Fn0nQ9XUB7P5e0Q2oq80Yd9XQPal'
    b'udQbnGVRdtZMrDNkMkI8g59oN6I9alkhsL0nhbettiPLVMQVRISZCezv1ltojfbYgL/TcjFaT1dam6mFsxZzMLoua2lGxCt8L3s1'
    b'23y3xSIcU+lZAsTLVE4wyJwl/i2ypuTgjbf9Yt1CYIr+uv0wRfWafoU8XhCKO6W7x6SBkqueeBFFc+k28snT5DCbfr2ZM7R1iTLi'
    b'9ETbSJ41caa+4GcRRwV46CmOqz6Rg/8pshVpCjUrwK/HzCKYM6aitwR1WmQ7c/yfxNneOIFbgVlzwYX9mx889LliCvyURwYWfxJO'
    b'YPqKRfftllz3CCPYFC+Ax/pDatx6y6iPjkcz5gZBijpeBThMnEaP/wkQMt5CUasZCs+uxFP8K+fgj9WPUex/jA3UUxCl/9MbakHU'
    b'+IXXrABC78lLDWEhQiT13+y4fPt/UEsBAhQAFAAAAAgAAAAhXAAAAAACAAAAAAAAAAkAAAAAAAAAAAAAAIABAAAAAC5ub2pla3ls'
    b'bFBLAQIUABQAAAAIAAAAIVwVh0Qnhg0AACQhAAARAAAAAAAAAAAAAACAASkAAABhbmFseXNpcy1jYXNlcy5qc1BLAQIUABQAAAAI'
    b'AAAAIVyCq5bJOBYAAG85AAATAAAAAAAAAAAAAACAAd4NAABhbmFseXNpcy1leHBsYWluLmpzUEsBAhQAFAAAAAgAAAAhXIurmZHn'
    b'BQAAthEAAAwAAAAAAAAAAAAAAIABRyQAAGFuYWx5c2lzLmNzc1BLAQIUABQAAAAIAAAAIVxDpaqR1gkAAHoYAAALAAAAAAAAAAAA'
    b'AACAAVgqAABhbmFseXNpcy5qc1BLAQIUABQAAAAIAAAAIVyW1XwoxCEAAMVtAAAGAAAAAAAAAAAAAACAAVc0AABhcHAuanNQSwEC'
    b'FAAUAAAACAAAACFcvbYAeJlkAAD4ZAAAFAAAAAAAAAAAAAAAgAE/VgAAYXNzZXRzL3Nlb3VsdGVjaC5wbmdQSwECFAAUAAAACAAA'
    b'ACFciM32cBUKAACUIAAADgAAAAAAAAAAAAAAgAEKuwAAZXZhbHVhdGlvbi5jc3NQSwECFAAUAAAACAAAACFcUmM8XqQOAABgKgAA'
    b'DQAAAAAAAAAAAAAAgAFLxQAAZXZhbHVhdGlvbi5qc1BLAQIUABQAAAAIAAAAIVzu7h/NYQoAAJIfAAAIAAAAAAAAAAAAAACAARrU'
    b'AABmbG93LmNzc1BLAQIUABQAAAAIAAAAIVzclGeWiREAADwqAAAHAAAAAAAAAAAAAACAAaHeAABmbG93LmpzUEsBAhQAFAAAAAgA'
    b'AAAhXGQtkl5WCgAARSAAAAoAAAAAAAAAAAAAAIABT/AAAGluZGV4Lmh0bWxQSwECFAAUAAAACAAAACFcX4dftJkEAABWCgAADAAA'
    b'AAAAAAAAAAAAgAHN+gAAaW5mZXJlbmNlLmpzUEsBAhQAFAAAAAgAAAAhXIlZqN2cCwAAFigAAAgAAAAAAAAAAAAAAIABkP8AAGxp'
    b'bmUuY3NzUEsBAhQAFAAAAAgAAAAhXD6j0rX6AwAAbgkAAAwAAAAAAAAAAAAAAIABUgsBAHBhaXItbWFwLmNzc1BLAQIUABQAAAAI'
    b'AAAAIVx+LQ3DFgUAAOoNAAALAAAAAAAAAAAAAACAAXYPAQBwYWlyLW1hcC5qc1BLAQIUABQAAAAIAAAAIVwTUhlYBw0AAOo0AAAQ'
    b'AAAAAAAAAAAAAACAAbUUAQBwcmVzZW50YXRpb24uY3NzUEsBAhQAFAAAAAgAAAAhXKW9l0YGDAAA7SAAAA8AAAAAAAAAAAAAAIAB'
    b'6iEBAHByZXNlbnRhdGlvbi5qc1BLAQIUABQAAAAIAAAAIVwYj37GOiIAANtXAAANAAAAAAAAAAAAAACAAR0uAQBwcm9kdWN0aW9u'
    b'LmpzUEsBAhQAFAAAAAgAAAAhXGawlza5BAAAoAwAAA0AAAAAAAAAAAAAAIABglABAHJhdGlvbmFsZS5jc3NQSwECFAAUAAAACAAA'
    b'ACFcpeceRx8PAAAkJAAADAAAAAAAAAAAAAAAgAFmVQEAcmF0aW9uYWxlLmpzUEsBAhQAFAAAAAgAAAAhXEKfU6mWFAAA5UcAAAoA'
    b'AAAAAAAAAAAAAIABr2QBAHN0eWxlcy5jc3NQSwUGAAAAABYAFgAABQAAbXkBAAAA'
)

if __name__ == "__main__":
    main()
