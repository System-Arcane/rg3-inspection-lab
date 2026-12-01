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
    b'UEsDBBQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAALm5vamVreWxsAwBQSwMEFAAAAAgAAAAhXKE0xTlTCwAAHxsAABEAAABhbmFs'
    b'eXNpcy1jYXNlcy5qc41Z/4/TyBX//f6KOVcltmy8C/zUEGfV9o5qhYAToPslipCTOIk5x87Zzi6rVaQtXU5bllPhykIOBQotlEKp'
    b'GmCPW+44Veqf0h9j53/oezPj8TjZrSqhje335jNv3vc3qKpGrCrZ/IgQZRA5JIpDtxkrpz+CD83Aj2ISDOJm0HMiYlEuQmK/TJTk'
    b'+aPZo1skvXdn9s2OYjBCHwjpoyfpwy2SvNtJ/vR7TmjTFV/9MX0/niPgCvYlHX9InoxJ+miUvPyRJG8PMmxgHJ4W0vQcOxqEVJoa'
    b'hdj8wtkoK2dcz3P9zpXLbs9RDOLZDccrK+m7F+nzbZLujqeTbfg88N0Yvu7vKENDWnzOvnZl1b/qNGM38K98Bui4hQTz3Ti5tUXS'
    b'66/SdyDh3l7y+JlAI+c+s5UhoNVzIf1Br+GEIKLvrJNVP/bM8/TLmSDs2bGqfBEcP3sREDZ79jW3N+idCW269ydux42j8qmhlmM5'
    b'UdPuO4AVO9diNNUlsJDfUfFVM0On79lNR12qHatUlVJ9qWOQZhfZ1E3lmFJWjtm9/mnFUCr47MX4WMXHDj6WlBI8fjkI6PcSfv/Z'
    b'qV+cVoa1ZreuadQJ2gOfygaab7m2r67Z3sCJNO4LbpuoH7NPpuf4nbirkdCJB6EPSvC805SJ06MgjFXVNhrU4+zjDY2RuWHdFhzy'
    b'nB13zbYXBKFaQF06yZk5eIH485NkhX+pAUydlImavx4/UdclorZ0EpGG8tG+HNh+7MYbbJWROVl2SL4ns6HpRmdcsLzDmDXYmpnb'
    b'bDPrss86xzDRSwjGxcGT9PHedPINSe9/lT68pSxI0Qndltp17JYTRgYJg/WIe+CcHKVKbDc8h9ihax+nDJZS0umDXlKqlRgx4Ces'
    b'lnQOZ/bsvtq1qrC0S6Jm0HcspRl4CnLopcpS3K2WNPNq4PpqqaTpdDdCkBBWkcoAG0FrA1agZBSw6XheREHDqgQMdASm1NpyPcPP'
    b'UMHgSDEjzwXHPaFRKKo0CtUCTvpG17UKcjGB5r9QseAXlVItLagV9mk5KgQ616ZBwNQeWBn8Lnb8OFpQb8QyAWl6dhRZCmi5aUfO'
    b'8b4dxgpp2bH0jpoHaNA7IwAv3a9oke4pOBTdFQWmb9nm+IHvl8kuC98YuF5L3YwcH6Ln4sA3iNuzOw59arkRBP/GamuYnYBFUhQM'
    b'wiZmjHXXbwXr5sXfnLpy6dPzly5cNEi/G8RBVKR9vnpp9cJ5sx8GrUEzjuSgbDs26MRZ9VvONZpzs/RLjdazqmwvk/NFZhtgKbfa'
    b'tqptE1RjWVYPf7VCtNNT/Apk50nyHMBlJzPdFsNX3Zbhala1Br/i3CCn06q59XoRsBMGgz6tUVCeanUDahH8bdPnNj4PZe4QjgEP'
    b'0uY1ZTrZSm8+hTyY/PMg3X49G+3BM9SK6cFkdn8nffCCV646lS0EsULI4HEQ21552cB0DD9UyvLyUEgnLEdPBSniU7vZFSfb5DHB'
    b'pGo5bfAEECpfFIeDuAunNWj6P2O7XoHMdcG1w8lCt2bHiWEnLkm2C9gCmPheK0QVwCtEifsK5qq2r2iYRGVSm5FiIBXxmC4BkvkW'
    b'GKtusm8ZH7NNDTaum/1B1FU30aCMRxLd4Dm8XPQ6qu6rwtUyN8V9alfr2lCIg7WIHSuLB1GhuL3Nrh2p7FnTMicwI9BSJsxR9hSb'
    b'iCAb9Hp2iJrMYDoCRmLmbCaF1fVDCLCPbrHSIvR9CAAVRDAKnQnOIf0dFmIiiu2YhgT3ffA+ojISGsOgdqmToE0uNLD7MSEhha4T'
    b'qcxgWq5GikQNOJ8D1CsGuSpaSFlDQSNywjUHI5zisbAJ1q0q/DF5RQYDQs7wYjjTXHmVdMAT86ZfzjB54Td4U1LmvUlG1oZCLRxm'
    b'uBD8l2k7BToZ+C0U/5dhaG+Y7TDocStC9VVrmV+s1TEP8Te6ZmWN2q68xmx7nL3WNb5xdiq1ZjSBPcb19KG6zCqewBZk1ullPqQr'
    b'RNEpTYfUNFZ40VPIv78nSjH1BUEryrQcmbHPtaPzD+2+UBcLD5m5P8+crS6kS7fTjQ9ZxM+6kvXwIDHfgcpM0qd3SAUmisDvVBU9'
    b'17sKaQ1aJAVKHyMmzz4QHBz2RunN75LdnWT3qalwdEg6iizMOq7IhREC58IcumXb9qKFPXEmefv00D0L4wpONBnqMpxMgKSjLWm1'
    b'LCbMTNAguCw1zssKUtbmlSnlX0iyBs3C2MrW8KuB+bcu49c8px2fhSimxjnLQjPfdIGV8X2OYVfkpN6IhbqaRzm0bSaLKe5pnpMF'
    b'tE37EksYBfMr4n9sWdjxk2PHSL4T/5gnEiaQt2aJlpvKlqUU2FeDyiCRc6wCUxbfRZkA17LCNZE4VsTwmmmrDo759gP4qSAI9elK'
    b'+nBECiMjOnC69y007XSkffm35M5tyaG9Ncmdip4gRMDO/2hISY5cwPT+7XR7fNQ+xlHCz68Kj5ZuMSfafrROJ9ZSpeWuzXe+vAhB'
    b'JwvEaqVRhSmdZDcAj8cwpVeWGtVKv8pGdlLSaU7SS/NJoKQvJKls1pCjioYmwI/u5kIDKD0tNsx9aPepJFwcGquj6etJcn2U3SBM'
    b'3/yUvN2f7Y2LEpZ0mj/EtvyWYVFCkTX1gmigZp4T+A5U1t/t5IJK4tG/YvBRJWddKVX681qWyDg/Sa/szKUyTDx0Ji9Wsoswj1n/'
    b's3yx6lWsLwYvXKy6ZG+8qrGPZeU/W3dlEmtCJFpdW+yqL+McZrGpS4k3+k6EPTVTWTp+DH118nabJO+3p9/dxg773n5y7ylJ/3wj'
    b'eTbCCMwy7javCGDTFX5dRNiMXCvCIcjuU7CyuFtSZje+hl5+dvMAjLSVvhsjy8N9bOyfb2Wf6kauPkQYz+6PuK/kYkgSs2Uk3Rkp'
    b'0oTcr04n32IozwGA9NsfICAh0DHh4N3R821+xzWd/Bb+kdmt2+njvdk9yXfI7M4YNwfd0sfdcXLzLgHROTx632xvP9l9L9S0j/cJ'
    b'sBYZk/GP6aMbkh/O+QtL6dRfDu/4eGeSN4foN1mqzZIOFghGziKEuZBpmnkFYUiRcRUQItOXUrJI7REvMXlih25Qh89+RUZfKUFw'
    b'9mzPq6olHYgsq0z3t9KDJxrEJSXR2JCSbgFg8e6FeS9bUPRhLksPZ/PMieVv4EnT7w+Sv7xHlxAmRg+X0yGafLa7lfx1IhxiK+em'
    b'Rrv3IXm+g/kq2X2VPLp9mJfnXsxcBVxwAsjozBSU+qJxVH1ByiEXlxJD3cgdQkSAdDoZlzrxIXC0ZgrEQmBAUNKIeDKZ7b3AiEgm'
    b'd6f/upv8AWKJxQyW09neP5KXjExTAvBmwVAolRgxTDa6Za5LkHBnDC8gGgYX1gJoIxFv7xbBof7BfvL1hCCviA3Yayd9f0Bx326n'
    b'1ye8eiY/3C4mchFA4kbGuWb3+h6EDHg55Fjf7jlz13QiHYJaoaIiX95jzU9JbiuypPk4H3ro3Ip3BnPXqrViHCo8HXCPWKaRyPI2'
    b'y9DzgyuX30Lo0IFR2mF3slbVNt1WpQF/VuxyY3H8mtuYVxNxCaVyYFiv4fCCY4rOmTJSVnoENMmzQcbDB8PleqHfA8AlwDuK+4TE'
    b'fQJaSCFLNiev8JIBkc//W6E+PyKKg7Kop4ZlF4bs7/8blMmbndnoAM/PqxIWjuuvFgJ16dB4KlQqtgNWKoxQ5mT5NSorPiIqmAdz'
    b'IVY/waDg/6Xy5u8oVPr8YLFIJT/dKQxdcmBhpZxg6nw/ovPZ6+30wWR6gCkNIvhgkjx5uFht8sYym9pZa2kQZw3U6jedstQm6HJq'
    b'1UVo1egEhHMPODjt+uYTLElHO3AYSDjSorbP5yRDoU0eNgJyEhaLhtklcX4L+mvowOhdCb1xBYahpsJx/gtQSwMEFAAAAAgAAAAh'
    b'XNAbLWEEEQAAFigAABMAAABhbmFseXNpcy1leHBsYWluLmpzjVptcxPZlf6eX3GnU0GtqN22h5nUrrFETWZJitqBoWArX1SqVFtq'
    b'Wb0jdSvdLYOLuEqAIB5sZwzYIBjbETVmbKbYrAYMiIonqZqfkv2mbv2HPefce/tFMjv7Bfd9O/fc8/KcF6GqWZYvsOs/Y0xpeSbz'
    b'fNcq+8oZGJcd2/OZ6ZWNpsnybMmot0zcewW22IsqjbO6azbrRtlUp4un5gtKpjS9qLFyDfepSBTInlLmlFNGo3lG0ZR5/K77+FnA'
    b'z0X8zCgZ+PxDy6H5DM7//PS/nlHg+Eq2WK6Vsmd+Bt/Vll32LcdmXt2qmKpv+XVTQy590/a9LOPXuabfcm2WmfdMvrti+MaUZUzR'
    b'qbySydHBXEYpzNdOF6Lh/DSNJDmcEBQKGZTGSooF31iom2rdWDDryEK91bA9jbnO1Uk+aCszXGCB9iML9EEs+DXTqMAfl+4mOnrD'
    b'aKrlfAGO1phXdprANSwpuAPZ8muFTFb/T8ey1Uwmm6PbGMMFt4CrnOCCU1mGE8gSEVSLnFtd18tmve6VsnSDW0jcApvxFsEdv0nS'
    b'B3vAY0RriY5WYHGJtlVSDHFOxmeIH/iL0jhJog3T8Fqu2UDhq55pe457uWVrVdMAOZpSqtwmr4tZT2u6TqVV9r0VMNCrll1xruqX'
    b'f3v691fOXbzy+eUziSNctrBLHtWrsP28XTGvqdV8oap/YS7n83mxiqNs8vii67SaHhwvFktasVTS2MLy77hDMNu8yi6AVMSBiHfd'
    b'qsAtjnvOKNdU1apoFoj8uhAnJ+saV4GAfETRqpSKnNHSGbHPqjL1g4utxoLp6pb3G8u2fFOFY9mssLAzKYLCSRk/gRt13/mNdc2s'
    b'qKez2fRe322B6vMJhmmmaEWX81cXabqkN1teTXh9ijshCb1meGI5K6Wje6bP57TijDZTig7K9UW5nhW35HJ8y0pK/F7NcM0Kih/M'
    b'V5wtgQbrPjxSLWplpwVmgybNv3RzyXSX1V87Tt007GxW3KrDO33Yb2hGGdS4oC2U8cxCuThbmjLwX/bHPzIYztBwhobG1EKKFwdI'
    b'140mCo64AgQE7Zmq6rUaWpIVGOf4CAhrM4KIwIXrXLYap6EJoiuRX0xPs383zSYYl+FO+TUw2JpTr6CjwierWJ4PGNyy4PgCoiC8'
    b'12Zgawzcn3kNo143gdULn10SJ/QUfuKUELvwK1QkTYAPzOCr5WBW2lka9lNvoal5fWZmZpad5SOwunPXmo4N3mwZdbA9NicJCNOU'
    b'2y65ZtnygC314yy30DQumK4LLnQN4gc8SXUBEuDxEHKWz1e0huV5QDINDoh4oBxXOCBhn3A+9Tp8GGW/ZdTn3IS9A4yYFZrBD5zw'
    b'aMRlB+OVbMoErrqOvYh3ILgKK4TvfAH+IRIf5PP4ya/KCrMztAXgQZjiBcOv6caCpxq6N0W8SB1np6K1hYk1Mkh4l153ykbd/NRp'
    b'NMF+YKNVSbNoComhzxC7hHcxl4I1bXztg8Ri5GHSj5IXYFgF4vIekjNRKPKMQY3UhNPEnybeHl9xVuxNQPfvzl85//lFPcJEfrgE'
    b'XmZ4jp2dU8KH90b3VxWNWzEue1lNCv6sErxZDf7ypRLtK6W4bhjuF6aLvstPp4TLN9ZNlB6wbhtkgHmWCb47DDYG4W6bhZ3jsLPD'
    b'Pvxo2N8Jnu4wfhsLe5vhajd4dsyCg/3hoD981WOZHL8sl4FVFu4ehbduwL/B8yM2fPlD8OqItt+6HaytBmv7OsuciTwxxRZ6ZDbJ'
    b'US5PDD3oiWuH/TabiS8IHx4hi/z54aPN4KsObOwEb9riXtwfPhkEvUF497W4XVxu1iEFHLvqzoPwnXwoigCeF+63kf+1/QQHwc2/'
    b'httdeLjGwr1u8N3fxG2j7YiX6HCC2UerE0wIH7P82m+NppcXTq7jBOZaaG6+mZp2Wn7yqFE33IaXz3BlDfv34SIWvFtN8JHJqfIC'
    b'vdrMRd++DdkK6JaF+/dgU3KPzLNgVUNq4bsB0g0f3QnubqVJSybxWPQ9Rjq5B6dBUwn9BDdfTMhFoC3PfpXRWjv4tg8K2KF7u2y0'
    b'vhn2toVGIKmeb0J+ltQlZGHNOJ9T0YH1umkvQhJwViS0iiDC1UQs9dvDd+vh171go8vC7j5sEHcqWlEJ13ZGj7rRhDJ82Q5vvoB3'
    b'gAccw5g7TsSTHPNblJKGPGTjDBN5HvZv4D3BMyC70xt1t4ELtGcumzRn4d6zcQZXwz3pUfRciDtIlTRFzHJypDJ6jdBhyhDpZCKz'
    b'RrFxoxJCPCFOVQHRHNdTrzecCqTZcQZrNYxF83Iybq2kA1bVcuHfPKODutVoQrQw7LIJ+YfGbKNh5gVK0kadsvOsxlqQCqZXcCaF'
    b'du9JMvCu92TbSOekOBJlO8BUcrnqmn9omXZ5OQ4FYExQfPkYV8gAaRKO5TJg9cgilVZ8XeiWOw+Ld8+W6AC6xeO2BNnU8ixfRl8Z'
    b'bR8O/9YFl+mGj7cSXsPmpAIRdl+uThoAqp4wAu2JMwF2Cyb1mLCKAwdYXPB0N9iMMXDSYFLIZdjeVdPNo9mMbm+Ed/dHdwdMhpAj'
    b'abfBwZ+JUn8AmIkgSde1WSw6VH1SVntxqMhFco/cWcjmbIbxS+6DXLogE4hSAp+A/XC3g/cHz47gVTB3FPReJ14xJ4q1ZiGTtgEs'
    b'iWULwMsX+N8YPChhaUCxB9k5XwMy/2w/yOT4inEttSLsAF2TC5fkubueutQ1bHAbnstxM+apHKdC6VzROgsItA/ow+Koz8cySUhx'
    b'ShaT0fhzBKFsOj+gW/FKgbLCFOJIwg0Wba17mDAZcb+WgIz3KpKFg6cAf8K8wr1V1E9k46Lmmi0lmRYxQzhwMhSlPGjSeCecIqcK'
    b'IpOGcrAe7hxLc0HOCNWDB/tkNa9fBG86sPOnDEcyJwJKKkJgmAq/OQ6fbMlEiouCBS+3wp0ORhR+D4SKSEhSQlGQCV/vhHf+Aitg'
    b'YfAdrD+AbwgmkcWkkBtiEZJ6R9lZ+H0nfNKnJ/Q6Ag+Eg+MjwzvrEKdYeHstPICotbcZfPsCg8sBYNC7zvD15ujhRJRIWg8q2jsB'
    b'yXWwJqgQZ7TTWTLiapwlVyWeV3U44xufXIoK9o/GbDOmF9snauLhvpAmvZDjyUMUGfI9erwd7g4QX4L+8+DldspEMVx/uyuVwy2J'
    b'8jUOiqAtkCzYBYPnBs8GYiNOks33t4b/AMt9dQSJXyyWcQSL+1PS/sk2O/z8IX1trycAUsIszN8hSOTpA2I0bEIbRX+5+yzoPUvg'
    b'6ejGi+FLIPPwEBPgp+tjeho3Sy6wV2DYXAajr74cvsWMejsAfPwKYXITzIGcuii2g+2Nb1M/uZRNbC1pZAIpA+Spxz5GHnwLZChg'
    b'jhhvHvRBMyDaQ6E6FOSjF+H+hhSkFATENnD0W6CoryFdGaBkpFq7QW+fKopXryn5e9offn8UCRecZu8Ft/LRNmjpGLT7/L3Wa2CJ'
    b'BaYlExYouRYhszlXrZpQiOnVuuGrkHc0TeOLfBLX6RwsWNhMy9NIp+/PqypuTpfONdNF+wWZosMrqL0nR8FGHx17uxPsdZVSkahX'
    b'647jqkRoGlwBwka43wEQhJOPj8PvfmDBjV08RAOJy/fARl6ugvfiCmaRg59aJDKlIt3zi49SyY1vQWErHsRjD4UdyG6ahs2ob4zN'
    b'XNXKzQL6YYYB6BU++i/241vgcynhyLmMwjx/GfdPTVnYYfYsf3kOzqKAIILqszn9Xz7+5dI0jedgjGcKSSofEsLi1cneahogQHEJ'
    b'bICs578HBF6xb/XBCu+Rj+90ABR5nSBBGoqOgw5az+yHWN1QNMAQEqz2OC7A5NZzyiCSxWPC40m9ky4v847eIO3uifpReFYmhxJI'
    b'NC2pfBasjLn6q/YkHsd3V6wlVq4bnpdXLGOKdKmk2vACzfirheoQESIfR9bolsdbCv1QACRQB0C5QFKjVGO02yMXByTe2hLBCoSO'
    b'ICXKISFX8PnRvR2QNeaSEJYgbxVaoCR3vQ3e+/9wU6vyGfHvLzdNp8qiqiKfzyuyGlHApKIFMCfVquAvMhnx5EzOqoy1I3nSqplL'
    b'YDoQYeZ4IpRLd98SRQ1nQuORTvbhcnGIypExrkzWSdQR/bSG5FWKeJoNM8k+JM3yrofgDndgHtSm7CYRbNKVcbxNJJ7YQyNqovIG'
    b'f6NhYeZsJrjbTabwkMIAvKRmTijy6lbD8idrvLGCrtxyXcgw81w4vAWsMccH3xBzngk7K4a7/EllyQIay1DoQVqapz26b3qpfkbF'
    b'JATOC7q638zJz6qtsUXHqSQW7XixmabiAxWzksebgMZUTE6TLRNaqsZLYxQsl/8iJvmULar5xE8Icg4kfPOv4ZstiE4gW4rk2PtK'
    b'5fhOyy87UN9GrGHz+dQpyQ2MhDdDSYnoLbpHiB2I5TJlFvJJdVdiUeEsZUZ7T7EtF9Wa8Rtl/4XCfqI1lyzwBCNYsqQaEbsYkiLB'
    b'QJASXKHrv9lJF3RjTLF/3rkPh4U6aCoCTE3yCXFKsAR4MkmqOkmqOkaK2kmbz3+iUoXigisD4+xBezigXlb4eDA8anMYIxnu9GBx'
    b'JPt8ydorkUYHG1uAYI9BepR3xsFHZJG3dsObkPscy+Zk9ESU+t0uJN0YtMLtu6ivOBsEBY4ltSdhZfJ9UOlUrLL/f9hX2rJkopBU'
    b'IcPUE/B5XB9MxK0xREq2HeKeKQFPzMPZjKwredMYXsZ7p5m5BG7x/Uno4jOEXhtb6FUbO1h3Jc7DSKPmYgyy/LFaZvwBuDdtDj4E'
    b'x3peVr7jZo4Z5d8H4MI8Z5C1AxRJ36wnMqz4ACSkpP/7+7IoTReDmAP3boRPnqeiOGZOXG0nF5STLZWo9Rn3BoOtPlqa7EMW06+h'
    b'RiXXYdSYTKoc08MxYUFmX4zalEVsW4RPJbmM+CniBBDMakmfn05DVUZLejEsEpDzpZKWvI2LOsI7shEXVFxRZ2dmfinA2HAXTf+y'
    b'WTbqddDsL0SPXTxJ8jgG3FktQp8J5iIwGeNMMFbCdJSbwRt08ueQ28icZ9wu0BJSOsY8CKtLqFXAA7Cce9UBKODp5uFwcDRhKkTm'
    b'9nhVl0qMsNPtSfOFLeHuegprBGuj7d5JtbDEVnT3g3sRev5Pu53uHmI1lvDrpMyCf2A3mYKMyKSxOfk87HzPolw80cWbgEPsjvC2'
    b'CMfSH98CwgYvjgW5H99yIAbRxlzIJjkl2NzJeI53/t9ImgDFWDTvbpycJMfv5sJJvnvU7UC2Ldvv/c1g7R3KjjokoiUz5iXhDi/n'
    b'D4/DXpv7v8RmMkfsucjXCguhtH4cakCEMXhAnLm1mlZk1I6j3kTnmzhOCHPH9kQqrIS3v3yv3VRb+F8+pOGMvu6EdzbYJ+dliUKg'
    b'BoXHQftke6EQGef4hIP9fvikjxK68NmllEgpKmIBROLj8VNWCb3tYO01cK6NtVsEaV4CxXH104sXKajiD45HiV8gRTuct3nDd7EC'
    b'UIqiDdc+UYQC1YBnKkh4xyvW4LzBADeqeaXm+01vbnracK9ZS7rjLk5DwJqe/Xh2Vp85/auPTiuMg1Fe+f0C+OQXCiToUG/ZjtM0'
    b'bdOFPB3IQGVhukpBSoQckg3fHg+/789PG4X32ilK4w1P88Lt7aD3TFRoooNCYEKKS7kwHNo9Gt0AOT3ZCrd/4J1ckDP2wUWyQVI5'
    b'OMA/McWw/3fCpV1xGbjknQ2cwbU1kF8nXN0RqoFkl35aJQBJyG027B+GX28KhUE5zT678h8XSHff/YmFR6AWMOv+RvSDaVekObJz'
    b'c1It+L66jWJ4jqAwxw07rsHiX9nP4c+Clp2/Ln610nhhA1tXsvj/mP4XUEsDBBQAAAAIAAAAIVzk7b382wUAAIURAAAMAAAAYW5h'
    b'bHlzaXMuY3NznVfrjqs2EP6/Ut8BKTpS0g2pTYAQkI76KgabxFrAyDjJptG+e8fYEG7ZrvojF+O5eGa++TysSkFZ4ZKKFPeGN87j'
    b'zXFclxNXXgoWr7xsnwYo6R5md1LFqyOijJH+ISlTJuNVHqTH46F/euWiYCpeZVF6zD39OBOFkPGVyDUIVB+b5O3rbaclmaQ8U61r'
    b'ypu6IPf4JDlN9JerWAlPFHNB/VJWTVzyqiSfaw+h+nO7O3i53Dj2Gdri3RHW2hsp+KlyOag3ccYqxWRyInWcFaSs1zgE3f31tvWj'
    b'+nOTlESeeBUjBznYrz+1ek0o5dWpkwexrbfzQGPvaY1USApB4/rTaUTBqbPa4wAFzG64BctVvO93bdAmge3xrJwklF+aGMwnKck+'
    b'TlJcKhoXvGJEuie9C0dfYxRQdtquMPaCvQe/CEde4ITRr+0KURx63iyZZ287XNbtKueVDqrb7JZmk105ZVXGnPPeeXQZmRp1Hrmo'
    b'lNvwf5hNjafLgHeRTg3SqYGqQ7LdpiaZTqC7Q37AysRUf5WGOcrDREfonhk/nVWMd/tg7Kd2HlY8x3mYZ8nUaVs/vPPBqdfWoxW4'
    b'GXvBAU3sT8w3SgoIu/eR56P9UW4eNyiUm0pGPuIPxmqXFEUiQDIvxM29SYAUqe63M5PMGLGK0EljLIMghvyMhFrIA3bdG6fqHKOk'
    b'Fg1XXFSxZIB5fmXJBIcm7lDHDX83zuDxEJ49wAYI7TGoO7tD8AsArlCGfQ8lpr8z3T/xFMM2EpIpISHaRVFDAhsjWvCSq1eSLYlY'
    b'wZLwapq+/00FL5t+SBCNIlKNS7OEdXxo0x/o9Pst1kcw819hf4jOEOjUAo/RPMgz45ZUzY1JaLwBGqwYDdk+R/MeCNrD6KLjaH6Y'
    b'IBgZHmP+mfa2DOP+CSM0Uq3f644QXCXqOOhQbPf134ZloqJE3vuuSilF1DZWRhrmNpeybAV+UFjJakbU2ts+qwm1NMVEHeh9DfqO'
    b'dhYc/Ybb5PoOH+dhu8jQ8pL6iLdf9cwrH/CdPsNKC5F9zJBh85cKpUSpU5hMKmG66lnkXRSy8tuowOv2m+1XFR802qCArRGRNkxe'
    b'iWagUcWPcNwuhXp90GxhEqaXLzmmg0KUpXRI4rsj7mLr2o0yRXjRTN2OhXoImQ7JuQLEwNVeqd7VMaOUDlxhuITH6EbT2yFMsots'
    b'QLsWXM8Jiz7jGL4/dIcud9Cy0lnfFPOLZiqWi+zSAFk2PC2Y8xAXpU8Ye/O8dv1qRVyR5w1rJw1jub/EfzhMfddomi8dLzLz0E/K'
    b'PSgd9iaQMXPV5JC/HeANi7Yn702E9DgyqOdC63RJ+b7nwlmOJnPPpRivRdFXLvOoR/MhrHQ4y4Tb6//5PnEwJdLD7ERLRxhxl56V'
    b'4EKx45kuEAytEyMFfy/4yNE8dDLDseEfxT6VS4HMZcsCMQwDTOo4zU6/fA28yXAFd5zf3XG9jCItzk29MUK/OjYBpYLUDVxx9s+0'
    b'psG0Bu0SguAEfqtLySTPYrB/KWCAhnUzdX0eZ1hR52GdW5wMZnrP3/t+ZEJvx4VYFyGBnlY8I4V9BhnuxzRApwNldfTvtC7qzAiF'
    b'7z43JNB0NeL8w2RaCKKZlVTQe2tlItdPFR7k/LCsRZ+IPtKIhdPalTDdDrttF0UdUStesNlQ+x2n+B2n6JF06+tx1fCKZuQ5gVtI'
    b'H56JMx5hlgJ6GMym8pSSNcb+9hhu8SHcdi+UYAWG5/umv3bg3WEP7w6D6tn3QB1fHCB42YNa/+VZGitFJYDG/y4Z5WQNB7d8FPl6'
    b'QGgJtRtOR69Wj+UsAI+20Ua6Q4yqpf2xdoccjWYHH57STyo3Jt2Ok7/eFk4ZeqNTdsrzAeE/jmveURxnpjeYpoazEkpG/IRe65op'
    b'aczJ+KfJ2S/kxbLIgBC8JamFhh92q//s1tFBAOt9+fp815LlTDauZPSSMQqYaVmyEq7Z0R42j6GVB6l4abgUgMwAp84OR43D2nnr'
    b'or6+3v54+xdQSwMEFAAAAAgAAAAhXLEtCMCHCQAAXRcAAAsAAABhbmFseXNpcy5qc51Y627byBX+H6DvMCbQFVUpdC7/bEuBt027'
    b'AbIJEBcFCkEoaHFkcUuRKknZ0ToGtIkSeO0EcbZ2LKeW67T2JimCVomdrIO62/cRR++w58wMKVKSg7SAIZPDcz/fuZCqmia5PFk+'
    b'R4hS9yjxfNcs+co03Jcc2/OJV7NM3yM5suzqtuFUp5Rg/SVb3WV7LdZpK1niNTyfVnXfLE0pvaNW/8E7PPRdOCmb1JhS2Mm7/s6m'
    b'shKTSUu+CVcgtQCHhBQUv1GjHjAqrPUmWDtknWPCnnXZaru/1e696QZ32yS4+0/WaZLgURee9lvw2yb9tQ/AQIL3LdbqIHvwYq+/'
    b'95Cw/d3+d6u9o1PSX28G33flAQmOjnsnXaWYlWrLesl3XKH476fs2SZh7W/6Tw+BsAnKSdB9DCcHrPsSLnfZvQ5hf9lgnRPSe9vs'
    b'P9jnfOsHIJywk+dsf6vX/Y4rfbgBN6T3wynYPqLUMqsQUm7tP14Gj064I1u7EDy2vyFU8iCQHqhs7cPJK7a1ii6w9V1kC8WfdNlB'
    b'E/UFYEMHvF4/6G+3I32grjh9Dn7LdZsHnCxS14D0qq6z5KV50sOUGLQMScGM4DOtbFo+ddUaYqOm+W7dr6SnY+Rlp24bQCzZhui9'
    b'tGZRe8GvxFnMqr5AvxBYGs+2mFAx7/gVII3YPkVHWbc8OmvpbnWsJxPSFfLZZ6MSLOoT3faWqCvuzTJRhZuZpNyclCyYwzASyQx6'
    b'ARK7mAeJOSUTI88okFSCeX+ywbY3AEf/gXQFh5DDe6ts7V2wvgrJ1ADRq8FfvwVebgLnQiK295xttdmLZvAC0v30iZAfM09QPm6B'
    b'8lbwvinlsN3T4PmuhGX/aUyRIpxdIRRERK6EZWp7Djoksw2OXyBXsERPWUs4geBtElkCkc1hemMucw+51yR48Gd2dBAzgUxJteT/'
    b'k03YwZPRSO2c9I6bUKbs7msMBgZbRm/YeZF7aGGlSniAyZ8YQG841URQ81zffc1etGSAhTqoZQItKvjXCSTqLFdYp4VFT8J0dX8U'
    b'xP8el54oQWjXsFk8MRfjxon0uVT3oOZzZMmExr2k3frN5T/87trctZs3tJrrGHWIYiGSVbhQ1EyjqAmm6SFRIujX9Xlq4STodZts'
    b'7QDaPf8vHVKy6HDrTb+9BTMivIwesuNVaEr97VX27JU4g8kwcqasFIQFRXLnDgSXJzGUMT0S/QmBTMBkr7vDQ8xLDhuqzMv2BsAp'
    b'WNuMkMOdyCjkYogTCHwCEzE0EtGErkRZ5tI4C+gaKxFTKSAsKhth138MkHgZbGycpeXTxYMjZ4rHtkDY1tp4iA9VeBzBI1A95pXC'
    b'bRgG26DgEpXK/RY8YQqQG8PHOdje/RGDhtumaDfgqZKJF6Ogc6lfd22SmpG7AylZuuflFFM/L4eakp+pXMoLq2AMQ4OURZkAEZYd'
    b'eBt8/1p2A9gsrsxMAudMLZ/KCGMyqZnJWn5mUurKp9CSlcQkLTnVmu7SOb4dqcL0W3U7K+YVXCXH64LjGLxB39J96iVrcu7qjbmb'
    b'tzS3bkfTysVp5YphpVFwsKGqjazJV7WJBpaGCzVMjYJZTKdlHLWqXgsZ8VkoS61JxhqOvQkpFTnD/jEZqZIsDaEnJEhO/rpl/Yr6'
    b'Mgu5Ic8khzQJCwc679tj0r//CDpFf+2EsOfd/tYryPEZERiBmZilseyJKRKijYsTaBtrioBfuxmbrQj4rYcEu9feYbhWymEKy56s'
    b'rN2XCGolo168cOEXX+oQnappq5qmJdWk05rv/Nq8TQ31Yjqj/DyhSpGBmDo7EP+Tj2z7AdseHQ8iM5Zpc2jdnP8KsqNRG1Z5Ctjk'
    b'EE1zeKiFP9JG1tartBit/QMBfu5MVNpGCC2zWqv7WK+5sGIB7NEpIMzVqo6BcyJBIM74Y24QfwzGpKcTJizmRofViAkD+WGxfar4'
    b'WsXxHexmOZsukTnqq4sw9aKyU01D1spiVCUodHFQbEl5Pr3tc3H+eDF+QowfiUlK4c2OghApLZRjGrxsQ5u1iu7BWTq5toZCdL7+'
    b'5fxk7ZctfUHagpe8A/gjHSApSW5YOT/ZFD53HIvq9niekgNNCnKRG1jrmV9T6ADSOWjrk1BMQ4+n4tMHl6f3u+QC1Gs0JKK277v5'
    b'GWhVXsmp0ZwCC7UC3RqBnBk0X5F6yDwk/kqKqPDu1L/XSaemUqk0tnS/AjIM4IsCLVtECmxLhZslpzQkpYiqJFBFlgXTeUmeTtCH'
    b'cQgPJ8HulJxjMusjk8zQff08zDHPMg3wLfHywJtBd7P34ymEpwuvejjlLufH0vx3ExuWXIQENbQ46G9t1n7d+/AQx9xlsFGGNgUD'
    b'D6jwvfUDiHrbhpkYvN3ir5N8phP2t/vBYRuXpN7RPr44wKv40X4WJv8Jfydd74QTdmDH3Xawug9GfAN/sN/uQK8SbLCmfAvmJLZb'
    b'nLIxe3x93qKYZqpjPHnG8+z9JqJC6JM5rOSjJYhDZjK5Wg+owmY+oBBtPqLoHb0LHu/E5AyhURBiFvFK2DXvGA0wm7db7SsHhoKi'
    b'CBTwJ/Cf+5EIdCqTmJsAqIRfELAWGUoqdPvOKb7C9d5+YB9exUL20cUEG6VpL4hOT9BkuMtCUfu6afFdspjFovVhPoQ7ykeWKymO'
    b'wGUqAyIzKYXoLtxZKMqixnyD0/mmb9GIJD9jmIsxKVXdtJV4RCqXiGmMY0xlpMkYUNzKkoLEfqbwSuMuaIONDSjz4jemSPjtiSKj'
    b'i1BhdgmKbGCoV69WdRcTGgsRigsfDFkQyojbEJ7FrBBqP54ql9oGNNblMdtjln9igLSZ0NP0xjVjJblPuo7j43cUp1SvogUL1L9q'
    b'Ubz8HIhVhc9DiJZuNTzTUxIbXHia3EJnb8xe//3ctbk4pRy0EQcfxYXCyNjPDrXg7NDcL8oyuaOkiyOfhEblK/xcyUbTXQhNDvuz'
    b'ZOruAv9aOTaonFMejIQ4S7B5L5p0aSoyKDxZiauQacevl4MA/lL3oB3M103LUNGGdDYW3au3QYVpa/Jz49kE4tOgeD5wC7UVLhUj'
    b'nJFM7swXkOj9I24xDE3c1cOlZ9Z19YZWdp2qikDS/lSHN4w5alG0btayVEXit4CMRQVMRRzk4VfDQvLoAPPhSsQFmbZN3S9+++V1'
    b'UJb41giVkSwj2Vc8LKPwc7BYUeVduLXIdhaehtHAXSzRfHndx0w50yclrZUd96peqqjCqWXwSgYI//E1a5yj02KC4/voIHGzg2Ja'
    b'FvUMUFlJq0D6s3M/AVBLAwQUAAAACAAAACFcltV8KMQhAADFbQAABgAAAGFwcC5qc6U9bW8cx3nfA/Q/rLZOsmcdT6Tkxs0xDCHL'
    b'UiNElgQxcT8Qh2J5t8db6W73srvHlyoEVJcxFEuuZceKqVZSJUCOnUJAGFmKZdRpgfSf5CPv+B/6vMz77pGS7Q/i7cwzM88888zz'
    b'Ns+Mg6DmLfzYu/odz/NHeeTlRRa3C38evttpkhfeK96CF3cQppO2R4MoKRqrUXG6H+HPNzbPdoK4U9PgeZTkaQZt1uOkk643Lv3D'
    b'iX9aOn1+6cIlDbMW53Ga2DBvn106e+G8hokHw1ERZTlAXR1EYdL0/P0Pfr335YO93Y/8ujeIOjEVTh59OLl9hwuLLIqgaO/J7uTB'
    b'7fE7O+PHT6G0HydRmCHo9oP9ndv7/35z78tr/paB8rAfFzRQFgI+AwAd3/h8cv3u5P725N7O5E8fT/50FzrKN/MiGoRF3MZBvtje'
    b'f/eZrisyqOjGUQcHev5s/87Hos4YqIg2irfSTtSnwTpFGdesi4Pfvzt+/9H+B4/HD65P3nu0/95znHB/CFVvnbtodhgPwtVI96hh'
    b'6l47QeqcOn/eQiAu+hGBIipI0l+9zyN44//6fPw+DkR94iTuPR3/4fnks2u6KloL+yOYZkqE3/7j+L1PPVyU3WtQGSZhfzOPc57U'
    b'3hdfe/u3n06274kVwBbvPAaCeJMbdyef7JpoDSJkOsILyjyvExVRu0BSLvvjP10f/+evvb0n16jt9R3oz5/ceDR5cNcTdcACAkfA'
    b'2Zvcfzi5d82D+v2PrmODBsBtY/17H3s4qSfXEYX9T3ZgbT2np+s7k/u/Gt+4Pr7xqOG36oRNFrXDfh9xmdx/vL+zPbn7+WE4cOHk'
    b'7tfjh3e9/Zu3YIn3bwPsV9i4PMIQhqAtQYMAO+xeG3+wjYMc2qWcJgzPCGG1gL33fOqI3Tkc6swctL8laSrHndwB6smZEo0e7gI7'
    b'8+7TXXnjD295wB77H94FBoDF/nzvv3e88bsfTe5tQ5fjh/e8uckntzyo3Pvq5uQ/bk4++9DBImy3R1nY3hTT3r9zW0x78mB78uSp'
    b'WCZrjr/9EH4ic8k5bnvjz+7v379ZmqqAJdp99m9IuN8/NVu9+5vJF7dgPER57wm0f2dnsvNMYQgIGhzaBsEQd8Ii0kwqeYJQBaRZ'
    b'jhbZKFKzK0Yhw5isgrs8XUdY+NMA+KInGvCeXDY3pWCuneuT5w/thrloJLbrsrlfp7dac+aVh4Nh35gUo6Bn28ACezpGJRcJHg7z'
    b'3Eae6V9C44iJPRHR7LHftxFMR0U7HUTnwhUh44ph05YJ0HM3UWW4rF/h/uwCnMLg0d6TP4+/wFUqEl0MDH/jmaUICkBC0WItjtZB'
    b'aiEFUP6ClIWvYZR102wQJu2IZCUpKShnfYSKAJUJFLAqEQ37CNEf+taS+SCiSZOh8INPKfVQeId5dCbuc9dMZVF6FoRiMur3+esC'
    b'U0cUUee8oqqxwJ5LdeMsXJc/AXEStd2wn0dQE61FuMz06WyCdJQU+Rubl0aou5No3fvHKLzyVjgMSP/3owLXGFdpucX4XdKfyWiw'
    b'wuocG4pG0Ko7StqoUbyILYqgCFehcR/Y6Xw4AIRQ50Q1sSaMSNSHbpQ10s4iWLbTujlhA2TueoHqpwaNGuoLmqvfGphG8o4sEGGo'
    b'AVLvVJoU0DE0ofp5oROKUYY44+eWOY2VUVGkSdBHhq2zwq17aXKqH7evwDrALHGNK+Yj5+9zDygGfdGBmBAitDlE5CWMKs+j4mQB'
    b'fATlUeCHWRzOEAaofPGvQRKJgjXRivaglPKcuFEhrYYLO53Ta4DsuRgsoiTKAr+N8/PVTGuHkSkd4p88QCKlK5clPaDvLBr2w3Z0'
    b'qhf3O1mUBI1G48LKZUCgAQNmcZQHCN8YAAcFy3EHOAsWsUXCFznrAnUcJMQ7YJnWaqWxOzFs0lBYrt5ViaUv9IzvHfWWYKRkNRBM'
    b'iwYvwtYaw7CzVIRZEZyA5Zn1a/N2z3kWGB2yKdzIRkne6IKlG2QkhhskIryFhQUWOOL7e9+DKiFQjEpZQtUkS4xK+naRWLOQYFv7'
    b'pZBwRyF55Y4yjIcR2nUVE6b2+fKyNYG6OU7dxL/VuJzGSeD/0q+13EF6aZHyKk3dLvFg1decmWdt3Kk86WGWdkbtIgc2afEsNAf3'
    b'cUfbnHAUjd4dsGR+D7atN7nzfO/pNU+pVb3ZOlE77QB74EYM882k7R/G7Xk7zSKWL3UYdJXdjRNyWrgtj5wnXmvE+Zk4AYnM0LWa'
    b'4s6/XvvYd2UVrtGs98tfevpzTrUQPMz9WBgy9I+8xuzsnLfIn40iPb0xTBOgaRz2g+M1r6kqzsQbUSdgvMvbidVCABxmzsdQFo1e'
    b'yNUKNbMS9xZWzhsr3Baa3pslRU5/EvpT4J8tMRtoTfZTA1Ty6bDdCwJhkXgxO7Vee5lLYJY4CHBE1FmOW/DpF0Mfpuh3Ex+n6tZ2'
    b'ubaA2tbRo8CWCj+Nec6Yg7ayydsukYh1/NtITpNOPFmYKM4Sp4jz20LlpElqkmUZADotZaBYjhJ2UgyBh7tJq659FrvYdDR0zVAY'
    b'Y8ItOO696mEl/yUA2d4w2KmmAISQcHEnb/SjZBVMWeppS+x9nnfLnAO6ySluPaBy4h2Dv7CgJoBgZc/sgThbG0jUFHYrNEdhDV0I'
    b'/I9gr7RToNdyB905bEoYKK4+Qas/NzsLs6WamqqaI5HwXXt3XxW7mGC3Sis9GqIhezGMszywlxnlDeoHsGhQQmWBtbRDaAE6WVtH'
    b'a0RU0nKo5JihSd/FrZqhzguD+KDSF0RPjTz+5wglA/a3BIxKcDUuRjCzXc0remidn86yFHS57XadfdPbe/YYJCJ5UjcejX+nnEnJ'
    b'9mzlFVUYS07lWV72FH5Cpc6LepwK1LJJgngXvLVxOyK6a+LzcusgZMlb/e2H4At4e893wQWlgMC9rydf7ezf3kHfaHL7vcl7z5wJ'
    b'6MVFxGmgpsfyONB4wMrlRrEQFrieqnSNSy8TLAAXDZL8oIBg86xBwZosuNwSQmxLCdRjxzwUYqwsvDiHeUaATAjqAHQNCJvv5+gO'
    b'zaTdmW7a73gnLza8k+xeEFG9wQh9mF4IrUPw5Mhi76VZ0Si7scSgyJCmidIPC+S8AtfNMBsITbAd0KMI1qjSsB4K/s0GGdUGIrhU'
    b'qFjSGkgOkOJAtBClxhr8qcHePb4lrDOxQdLhyYuAE45JNgoiBeQctSMQ7PUV4qcQu/jxgreCfxdhnk1vhfrQujYKs3ZvqZ0OQYeC'
    b'C2cqJfxmUUCY+Vq78re105d9GdLy674OfflgSiTt/qgDlij3DyIH6c8KA/0tuaIyIormM1q7jpt9NWma9Oe9iAK1HzUpMPj8ITCu'
    b'N3myM/7d4/GT23/5kkOK3nj395Mb9/7ypRu9o7gG/PrwFoB8vPc/zye/fQrmzB3geHKWf3cPmGb86dcYK9l7dgsMHbkRtizPFBAz'
    b'zUYbMQsHjMS4gcJvjQUSk5Cw2fVwAtU9C7k6hajKSDnDenu7dyhiyJLk7JuI2+Q3uxQvvPk+h/agnTsFEjbv7E6uPxChMZA1e7vX'
    b'Jvc/5SjYNQqcgTEJQ+998cCQm1vSr0aXWXpXb2wS96P8c/gZ69+A7UzshoHWBMyDtuMT58jwtKMd9je1TJwjJRGKoXEnEOuaQCso'
    b'ORZ4OwaixaIrOppmF7x50JLUXIMQmrktLLB31S+ORn623SXtI1HtNRVVlJFQ6oJwmIJWqRPT5VkAuUQmdI0LDNUKFLadMFJy/Hve'
    b'dGGogn7Nb2lhUzP9J9T5AoRRsJddLipgyzPQ6DrGNiwD/iJjUtsYr6AjRIj5tYZtQkmEJRzNsgRlzB1haOlmCN8SqDELAOU1nwJq'
    b'OF0AyrZYuT8qLk+1l6Z5dEpO2DSnbBLM21aXXsB+2iaRjY5gkbZTdmr9XlEM86aPi34ARNOvOdbLKOsLA+3nl87pzntZ1FWGBMA0'
    b'eAteDLNwkJOToJambq3IIY14nerG8hzSgGN9VmTgEKxwf9QtJ1806MV5kWabMhizhCCBLKQGdd+vQ7eixZaxrThMKUWZKMzCdadE'
    b'hiSdYg5HQiEFIFVzikqqUqGmk06UXQS0g4oYDwx4UXo7l8gbKntew36K+x84c5jN4Idvyal8bVVEFUlIYFwylEGyXAbWykYu2GhT'
    b'w5PnlwJmrmPH1tfXG+snGmm2euz47OzsMRgN430qfOl5TthLj13TDu/ylWizTtuJQ2AwuB3Mw3oRQ7WMbcJexwCxnR3tJADHPgYo'
    b'sd62S5dcoSVDV5DtW3YD2FViRyCQjlMn6sKsmtp7B+MYDMEGyJtC23krLCNmwoYZvyg5zI6zLHsnd2R4tJuYzTYQQ+IEHODECbBE'
    b'j//d37/KRXVvE30TyTEI8fpxb8b7wfFXVaHlr2VoEUYosRfkoMeYEMJOMaEHYXaFAuGCnJqzYNdihBdW/upW3fP5YA+dl8mja2Sz'
    b'gAX1v5/Tr9s37dNKLBSHnXz2FahTuxraZXzmYRwNyoMhCS0P/Gp+rV6B2DAseohXp+m/BdSam3379eM/Of7DOb9OsfMmbppwA6zj'
    b'rRdp7h/dDDTRakd9t6sVEBsYUJzSnTjIuLrRnK1vNueOI7XmGrPVqGvgOYR+/bUtDtceDHviBMD+cO6FYI+/PquAXwCN144j0rNb'
    b'5jnroahTIx5CnzzXqI0IqaDL+AsMb/Gu89pZmgu/EbRS3kM3sUjB1e5FWYO9S7EDYtjmGSyGN8qhneb7EIxE2D5ZvNorPBCwwxQg'
    b'GzQYGqs9jlzO1j1cXgyAMmsIAxLEEkgWgIsXZue9+Ef2hnD1aXtUpN0u7koCAznQMI5YPBCh3lUe8agJw7sNuqe4nLfei/uRFziD'
    b'USTb7hY0O4+o5CDNAfr230buxJGOxTr8cxyZ1D+6wRVij5vVpuqjHd4YjvJeUL0J8JfB7YLTzUAOyKuhSyIi/4LZYzvO2iwv2hvN'
    b'DWilMKu3N5ubWCC6qtWz5onGD4xBqTd/S8+fFjccDmGhg+kyCRjv/mMhk7y/fKmTA2BTY+TsVQMJI3h21P8uQUt+N6Alhja0rzWU'
    b'QU5C0qI1auqqYyJqVFPWJkwYlB9Ym7Ze8zHlYfuBJ/09ForjTx9I/Awp5cwGp4NQhP2i/9dPPvAEcSy57TclzayTeG92b/euXzZV'
    b'2I7hLB43ZigShpSprAMYKtCgtDCdyqoWi3wY1SxFGll7VoeZdT7WmT78ZcwCyZJ8IK4Rodgv9AX2zQikjXL4ZIEUb2SL0gl+08RP'
    b'Z0Mtm6dBgLKR1rRsWKcqTC3s53KXMmnMPnrCLn15NC8acc7XsmFcq97TRB2rA/+Y9p04qRF2WS/ML6wngZWhUMcm6pxjXrXTlrHo'
    b'G0NBTE8DfeH1NqXrSr1tVfWizWZVqf2RMCfJbISsJNSWEXKkPcIBwtIeqaAOxdtxO/Ouwbg7xn2luIVa4G6OlTDTI0Qgjh5qot53'
    b'XMEZPKYtjS7SwewzhOXZltsYZA4eleEEX6yLOd2FdHBDqNmA5r2404lwAx2R6zFvOrclMAWl5bcoqZHv8TP8olbonwJnRFR8Ftf1'
    b'VDoYhlmco087/zfUwTR3xXJHUMf/FDnS4pk8J45Zy21poGxyXKS8H7fBS1I2tieM7GXZZwtM3VB/aQahohnsDWZfIXOF0iVzP6sO'
    b'+qNYtg5sMReITX/EH3uYYfVBE/EtJdAgVYT+Vww8xCcyk7vbyIl09KMOcLOGOMKVVYExhp2AhaOIEk4F8lVDToej9nxmm5WIopwh'
    b'RE/G8KsdUJMJbLkertCkFE2oAFM+mN78aa1+LwpxOalG+JQ/+wmUwarGSR5lxaV0XQr65VJwFLrWeRRrHDfR8rfWUg4lu4WlNSRb'
    b'T2PbE9kpIrcEqhsy/ggipe/PE7rSsih6Un1bM1pJO5vujN6AMjkLx/2Vst10fuOBwKFVwXeUb0ajlCn0DeYF3cG8MHnNnVYJVYOy'
    b'BrKk3sx0Fa1WTA3+DbJGdMIG/yqlksSD2rwzmH2OqUSmPqN2G7QjdJyt/CZzu+G0zO9pQpxgEECML/4EDkVKAVIzRqTDsfHAjcNy'
    b'cLIcPNTT2aq73RCFkGpWV5KcJiWABo282ASGzaPiYgaskRWbgT8zM8zSVUyYwkRQ8zCZT5DdLsxENLHlsdzXYMhnzLWnoAI2uWA6'
    b'BFO9bTn7qkKvuSKbdlu1tCrpJh1adtXg4Tlahgknc7UE/0/fr8T+3ypfyV6vl2R0IZUO4PEX5WnfLzP0gezM5wOHsa7BuNSgNOEV'
    b'm7EIbIbYy3cmGWauRhZsCDWaW+HjUG43mN3h9RXJs2qcvMjSZNWSsXUcpG4kP4paJ2IpVO7KdH0rvKiwaPcoudTStyIJSFhD4ihb'
    b'MBYZCZZiGmAnZDxxO6dBzly3VlMHkkTofBq8AtT2Kw4wk6RF2fbVadyYVM8ZzpTnb0XwkNfEoIbh7R4Ho89t9KCzG+UELaNc+354'
    b'jgI0lO6fQhi2sV+rezLHyvRG6toSq4vbQpL1q1wfk/t1rjPl03Gy87zr68QdzQoU9hepfXp32Gg2fjGKss0l2nRpFnx/2cxpXfAx'
    b'Td9vfb+2CPq5PcqDq+j0wwostbO0329itS1cK3hNo2DxWqpmWZq5YDKdGG2yo2y36GVl2YhpJXGbD0YEoBsLwIYNPHYFjrN3O3mx'
    b'hskd6N7KeXBWnZEF5+xE6nNBIwPfglyemdC/7K4xOmFG0OuIJAa4JoOId4y98guIOebeuhwhW4L8XQQAynVSDrErDcztzfRG8js6'
    b'S6MtVRYdniyLJO6w3Y6GRd6q0l0USXEWVMDbu79CzbCHI1UI9yR2pkogF9rkpfYSLkn1kVxpC4FmOSL5T5lBZmcL1J0h2oFMUF2U'
    b'R5wq/KVkpwmCAC/JdM0VAhU3GCp8E1VfsQOM6yeks617bFiCBpkVsVk2OLhlr9EwrrZ4929v72/v0vW2B3elJqvQ+C8n+ND8myrc'
    b'OFgDDWYE9760hDOtCKzTQWCYpVpOQQyFVml7C/ipiyu3s0gsNDR7PgzlpQb//z7BWK/ciSLOG/ft0+TyjCvMTlFpRLSwSdyphlbo'
    b'4fbOnCsDTiyhLuROVdcAinY07qgjzpQroO1sB7EXQVz5vg2MOsjuXNYkyN5WjTOq9yPvuBX+Id9XAZmGdNwxrGhGxhTI0BIz+uXI'
    b'nagI434FNdW6DnFBo8Gw2JyhPun+HqZdPtzd++NTvAEIG2V846v92zuUUWXnawLcJ++aGZlKMMwLNpBH9Xw1Sw3bjVdHGQ3GtMOb'
    b'AlJLEbDkUb5DQP5Ux+RH6KAd0spLrpyW+F+z1AdTxESlE68pPGD7jfpFLjFh4NJ26Z0QYxo8xwiaGA5Vr6MY7+H4Z9+UcVcCFcEe'
    b'db+QEUeL753HfN+OVX69dB+Ce2jBoobg6bXq9qVDed2XLurV+cDEDophRV6jdhXXhOmi4bR2a9CuZURFhPDsApnApBytVGlXPCw7'
    b'mODaPkHYsuOhZY90O8pOCaKAKmQl7IDbhF+kP/gTrzcaMGYkUYQQzS4HKM15PJiSdmNsdkBUyx78wduOWLsuOipbpoN0LToFHQRp'
    b'twvy3Lpg4spm65BC5Ae6QuMsqKONwyXHNNOMgraMCpo2LgLfdYtaDWnnVylC+0oNpQ9dENfIUO2RJrRtcdYOOg4uLDNx61Webxg3'
    b'Jg3zVOd5xOkoZ2HMoIZUZ1B5mU1D8EDIFMLG7Gbp4LSwMx2zU2Bj25x8f60rjE0udENs5pS6Nfskxm+ZmsvByk39MwjgNpmmSSVl'
    b'v4EmVYTtRhmvjeqsQk8ZKwsq8xBIWioEFPstKE/QtBfB1K3skEMC1oDm8VOJCzhzSExnUf9GzJqmmjdb2mq+n4adGa527AuFobYv'
    b'HGc07CxRQ8cRjTsHMi3JBPabjoiYs3lfzhYPZhJfBbA8YDKBjfw+2NQvnd2HEcmlfgxCgDI8xQEZuqYqJmaRAcgEBDNvIxqH2VAX'
    b'6AuLdT0d91YjEjNOVvHgJkiMvsT9jgQzAs6l7bAfidt1/pV05qeXMFViEG7Eg9HgTBZSV2/Sbbmm99pWeQwUbaJHin6BlT0cFbDd'
    b'VTh8EOc5dC8XlAJx5Su6BCwShkzMxZVp6VJ2G6MkRgEciG5Rg3njm9cmX+2IIzexcoxIab87uYw4xvm0A/p8ypjTdCEjYia9qHmK'
    b'kacpbg7Vd2bwzI3exWDkp5y7Kb6x9gMfe7G4IVape6tZOho6d9KJg+1EBm2udN0jTtpF3A1dc+w26KNWK53u5HwJxLRjRBFFXwnl'
    b'GWpsHhcIkOkWpBpQtxHoYI6vqK3LfrQXaEcj0o0K+0rghAdfNTKcTBh5vZxxMC+ZTwsyJ7CEeGMamZlkkzysoGgml8v77VmY4HUc'
    b'HLTRKwb9M/SkELe0R8GbAPL2FS0w38kaxEjpt8Ki14CfQAf4F3YX1oQbqibcwJpwA2vMoDe3hn8ZK25C/y5QMWwg/PeoNxfN/AB2'
    b'EFQxpFQHa/MieB4NyblPNv1KAEPQG93bM+R8YkVH3ilISMzZnUacSiHDEsYQf3i7Tty5s+Zfvt/PqzctyCG78vSAMm/XFfwYezhI'
    b'7h+MvDlcnZuVDir5MkDH2OjzZXT1loaPune5dPyIG5v0ncyQNiuVikWqCC2refmyMSB1hVANhyPF7FQdcKZAHK8PzstGNrPajcIN'
    b'p1HFqJLfNJgNZZGamtRFS4w5iITApXgFNOdq3ZWL0JuJgBNYMsWM9nDwvyplbsOAQFJeUrgiDomACYAwQrqtaummDkehVcWJKCuD'
    b'ajNWdCYyIqaoExNVS6Ow7+mZ75gJ2GnWhtFYZ+iqbYMZew1VbmYySgRm2mFGxqMdr6PMdsSlIR1U5b6S46p66sdrkQjTuCdPTgfi'
    b'pAlcjTMnz54zPF0sunhyacntlI4ZS4lk7Pdz1/RR916rzatWarJTWqp6amYNiJsbWvH55HrcoVQOcRppjGde4X4FUzxEh2xKyPb9'
    b'qFuo5npljLbqAu0lKbTeSNN+FCaBbe7W0Ks4Ygo9NTaLu1L4UPQ4b4GoRDNLUkLXGt5xKhBwlJfpaIrfRfQNr03+9V9EdI5Snp4/'
    b'nDy4vbf7Eb1+9uD2+Nbn+va8MuIXjVCVO2E7M5Aje8QwB42lnu2z9gSdUJleC5WgsuOHHnSankUX9GEMQjKsu93NKKfZm3vMkOlo'
    b'QUJxOfl4lhX/UNO3lbU8ozCSz/ROohQBNxRnBOKMcJLslRG1Q5lOIFMFsIwxD4phsa1mhNorvJOzqAKUtLNjLZXzJ6pqLxEYtcrz'
    b'ZI9K+6turNfupVbldiqbHAMPXVwaITzBkKM3uOTMXtaBNK+T2e9zcK4zplpsyQ1lBc3k9U7ncrkV7ZDPO2ggdbmcLp+q4lLWrnK+'
    b'rPOek+DR+suoBmawbcvXmWah65+ESl2oYfjieljlVLZHGZACbT3QHXhHXqSvhsCkGF6cBu9o3kPRRnqaaK/wta8DX6LS544DyooX'
    b'GTBGpAtRnuHrC64k5Mcvl4lcOhUDmmO6ZW7KXCLTESfLXt+wBdUTkcZSDURH/XKNfQGWM3KmgB5hRkL1wexiMtDU6911UUR18qGB'
    b'ZQI3s52xZgbvQVfdh6DHFilMT1016HEVvrxOUvvZ3b0vHnBSrWDkRfkaq3fyIkkY+FObNpzI4BWd4+19c2bh8HxKRzvQMBzOqEmI'
    b'/BgGZSBDK5rZVLhSNGFDFFkNXAlfoNNIxlYIrnEs32OBLyl2RXObUsbcnacA+GaIPkJBUhVr6vbIa6wj4R/jsQTyem0YZSAD7F/f'
    b'/cjzxh/cmdz7ml4VwPwepjitQwBzwPb0jkatNBKiIxpbTyLQmwVT1ls8dTA3ubvtqxd1vIrJEgLMrItIvSbMtRqFKUNRwhKzlxrR'
    b'Ofk13lmcYTFkbBQxOMjNwE0BgN2jRIP1WGOtZE5X9Htwb9zM4HMtq0t9aRFSEujI50L2H9BMqQfD6k3KtNAN6EaZsQMOImLNuXTk'
    b'NKuiT822DHSLStWld5x2jU6ranWxiHX6pVHSFE8j0cLS9xp9ox1WV6yIi+Jc+nEuD4keBNDUe0SHXQXSjijOUB7KRWtgTRAvNUDY'
    b'KIq42RpbFaRRq1kzCHJSFL4kObQlLtHUXV4i+ob9aFF3yg+S2q/vHTaQKV/Lo5wDVltETU2ycaMIrmLMew1f+lEzJnasq2cCm57p'
    b'EWd65DJ6FQl3MNSlFA0CyVd0F5XvOVn3nsRBxJzBnwzGG5gXyuDOA+5KvcATCJw28Lcm37ssoEe3dscUlip5lUb2kOiabLGpqUXG'
    b'+QsvhWdfVmMbqE7zxoeLCL2mZefYWOfxYNSncIGRHO8Z0tA6rlVvMYinRp07iwYJ7DSzC9UJX12ZhnRY8pMwKUU0RIC1dBydC14g'
    b'2VOD5lR5NinStwH/4OoK8NmVpt+O8OK0ukNbcp/wQlpgHbvzXlukjPZFeUiLDit7ghUVpWhS6cmzR+hoi1fWxzu3KK+G75hiEsZv'
    b'rtPTAPf+TH+u77gpNox6+UFewSpXok182cpyU8XVsVr1g3QYCFeP0hmH4epFGvVSco5ha+O0nJ+iEVLArbTeoKkbIr88kv0ITd2U'
    b'/GVg+QzNixzOi5R/+3CerzCYR/PiUoORk6OefPHUT8qXEa+6eOIHl5kzhSr+QVXWxOrStbQyaHAJMHnRCmG/go/rVb3T26OTFXzL'
    b'n4xaTCqdejMB54ZRfYJtFGG2GomIctUthYrbKOrBn4MQMTJb5WONXuSM5pgrcgh6b0D+PyWAi9MukGwIRKdbhX6rZtDDz3vp+ox/'
    b'lLymA14wdk84jDGYhw4YhUdisKM+eeamsSbaHxEO+LzVSuLHQLWDHWFx+iw6VB69ecvJiakry9p2zg6lg/H8mHnzmyP9B3BBhYYr'
    b'j1Wkq6t07zEoHaoeojte1iaryuJ8QaZUaU3VTGmmUTujiITOw2iskrZm5mocGzeTPl+49dwBCT+HTlVQvipfpjRvOxzomsoVQT8r'
    b'5CegyY65+u2fgvqmMcJD44Olu/J2is70ZdGz1W1VXP/w/WZPko9Ly8h9yyjbC6IhjD077DZvW3vqERNhtpS7RmtSsZs05a2zMLrG'
    b'H/bfZpP1MIvegjYf8zRklXpBwTwjJp7DHpZNcVLXjkFdO2rGK5/GeDV7ELOX8kgmpMjSMWGOHfPoLXkgHBh++GgPR/L54dbBMEwo'
    b'rwnUTwFuh3jL1RslRdwnaMqMQ2sUXKv2ldwLkxTf+fHSJGocTisnIubJBx/t68fWvbeqG5ha5bz0S4m8v/SiHPk2q3LVwYJD8jwl'
    b'+0rpC0zJQtA674VtlhfqneafXzq3ZLyqp58E5GBX2UhZHiJgHU3GsN9P16NOi6wJw1zUv6TJ3Korq1G9CUjmMlYwXwmLsa5NZKwT'
    b'W0D+NWziVstlAJknoKZIB+yEriXgGQ4UsO1XitnU5aP1lvloJB0qar7AC44gNtfT7Eo+DNtWyEvIfSWR5bmnfpuDU0xUzECGE4ps'
    b'07sqPDR8OaqN18O8IEKvyjzyAQe8QYWian4qKjSSrR9K2ExD14nCszdHT89+8rTstVEMldABFZbn4lBh6ztbNZzf/wNQSwMEFAAA'
    b'AAgAAAAhXL22AHiZZAAA+GQAABQAAABhc3NldHMvc2VvdWx0ZWNoLnBuZ0y4ZVRb0dYFirsEd4fixaW4u7u7Q5Hi7iGUYC3u7i7F'
    b'oTjF3S1Qirv749437vfejzMyzkmyd/Zca8pKtJqKLDoKMQoUFBS6vJyUBhQUNNLHBYeE8PFknrsi4uMF2l1DVgKqZpL08OMGzlZc'
    b'WRwKqj4e9cUc/uMe2VVO3x0KCqP/Pxf0sEuZFRSUVay8lLiWj8lp19dx7aXk/UczS92ooqFDB+8SdW0QvQrTALHuo/KZnZEOS4uF'
    b'L0ulddtX3RivjtG8aU6miDCQUUPCHmVGPjg8VA6UqK5ZhkwBwG6CqSeKxFq4gC5/FEtgzsOWbolOICQuT0BNVm6xmnpvyXkX+XIv'
    b'cr+37j8VmON/3vg+O9vmndt177vmeNq8ZOJ/Wg6O7guLIvc7cJ6ZRaQIuBAssJVmO35nmvGbsXndgj+8D5oJlVIQLNt1m8n/1m7f'
    b'YldqN9aPKfqSElfpaVSz6y4gcvcbFnO9dCuGwu/g2ftBhJOT8x+M6fNZ7gtNmjqYMSfoQv81SLlJGo4mFzcbJ5C2nepJy+M4UZb8'
    b'0Wg4T/SlX/TFCM34JepB1e8x+NE7Xa5QxDiznarGXf8m/yDpoM751JhsCQSgjEfpue/Y8oWgBkWAwWABsXiWTx2G4yDeOo0m7fd4'
    b'0OR3MwVCbkICBFUlDFg+nENGl6cNxur0Ud/Vhdyz/KT7lIMKpHxPpQj8BoOpy6K4mPOO827B1zIiIqINMTbmoTbTm4I0u8I4WelU'
    b'KYr+iNO0pPcsRwsVJISuTxKFeVGiNALF7aoHPnLD4QlB5zi9ndF3Je4iU9OwpxFX8/3CvQ98mbVbCnKXPdHO32tAZanmY8x2Uk+B'
    b'qabSMjLAOjE0z/i0hHyYfjhCBJvu9LSucbvoFQ2BRyn2o6gK2BLbNHHhY6kxKVXGV8H7reD390nPm1yTZ0WBzwX3OYtq3cHD86hs'
    b'62fP8noJk/oxVO+pWlO6N/7RNcEUkogLr0UHdMXVWME91TRe6DnQ6IjQv183HOi482i1RnZf0NS9Xnpp4l/q4xQbgYkc52KFBJZC'
    b'1AhmYAzJOZKWU9/BJDdcjkVRNonKZSoDZguw6lRHK/zPKSIWubPUCx8DWbQiwxsS5Yj8Ic+c2H0H/BABAntSaSRwIdM9MOcSGS6p'
    b'cmokjWW6dWGEQjPc9lMo+R0TWiKh1Ht/QlpEBNIaTFh459ogLbNx0GUr8TMAjIQBl3GAJ4yagdF3FoYEIZgyDaIovnc39lg1GNUs'
    b'6DD+KjP0AGOTh6gVDpxxaTrmUbZX6pa3zllyOywyfMMi9pv0v83JmcGCREPfaWBjPBkjoQUZZkr45CwKrjL4ZQkYGcsMHUjGekcT'
    b'v6CQ2Z8sI9pweziiUMRMliXupobU9s3WIY67bA+71cpJlqYxDX5yy763Dp1ht2aWuBYr41w3OBLg5JTBQD2YmJerR88qxUpdsFZv'
    b'Ey/dPLfXck6dsoPu6mdTXBYp8da2Mw+Kj0SwMUfloF1z/GqVWDkykiZYRrVTKHYe/8u1MFY5Xy16wSd3+rzeqbP9vEPKx/67jemc'
    b'OUP+/f2BZLzQxX57FABfnp8bGXWTT7Oh0m362yUYvBJOTK0JrI25QG3V/sWcFDEgjSUCb+mida1Ff7Y4LpEFVA90UMnz16MNfW6N'
    b'TVnXVCp+6iLYkuxJv12per9vs5MZusgbGiJGJE37PIvkiZZqSVzoz/bvNZ7xa3GcolGVSOdF32kOsljsme84eiFXoUYiyi5Fj2fX'
    b'3NbTYstOurTq43xW+H3+c+9+OONunS6tOJXCFrzh9GQbvhMRDgrP506SlhhXFxX0C5ygTML3Waj0WooMbeOl36WUVS8Czl7frPXq'
    b'pislfKR+0eS4V8dEhiRMCyZG5AWJHmrSwCN/fVHkjZ68jGMZGAMqlyheYgeuS3NyPkURhuUP2Mwkz3Plc7TWi5e1KE1NfIc3XtIf'
    b'1solTHGksISkqGqHwQ0w20EDPLl/HoFtX/7x9fw5Z/2MnzHMDh9xZITivsRTXfmUAgKUjIfR0ritfI6od2/ZHA7//CNRnYywZd5H'
    b'bzEg2mREWM03y9+gqSJOHyktHqgQWPBq0W0byJTXNKjwjNCTfK7+2vMv57IhTji2WpvctrJpPNOSKx95o6Fu+a9FIxVlncvvkc4l'
    b'z/YgVoO0o7660YvwSAtId40lJKJ4q0pzZebYfzytVK3fKhsG7MeLjMAhOUvo3EtLbcN6xCXQ/YF7xTmU0iHHmz8SGrTgEDkW07sb'
    b'zxnbcaucx1AsCVBj9/2N7CneIbDH8YSk/Z/4UY4ytDlJ35ejf49tiDX7c81QE1K3DZuRK59OpC7fFIgHpb2RYoxpaQqxnMWGq6mk'
    b'YK+w+r6phiStljKwJt0lp5Hf8jXBEbNJopzJLwWHvQi0rMVmdPIb1MvFyPSYlhIklKpuj7lRG+vedp3d5KMgLbRMngutoOg8ar0m'
    b'sN95ixi8Tb7cNWYv+Juot4SMElqCqEDAJt0bN4tOjd3eITGxlFVuhIVmuVvRPOCIH1yJOBF94VFBeVKkxlOwfmwGP8B8Pw/6WcTy'
    b'Dg74619o9t+cVjkKNd95txKb8pjjz9fl+UhIC5EyTTq4MS0ef33z97Os7aZ5pgdSLpWKXbLBk0LPENoErn+M80h2tFVlLwzICDxp'
    b'qq/P34lHDPtdm0LbtIJ94L5VF31pzf8RR0aZtmW/LP6doyGIK6tVx4JptK7T757yvvL5Ke64YPPY760vhA8Uomai4+GsFmhnxr6n'
    b'8MyWpTCu74cfN3jypy7fkQpXN2by2qk7vkkomyhe2XM5nXMIzaGoVZqiULxoyF4mUnyTmctqQ+1VsY1cEpGMiDiCfRrLRfEM1UUa'
    b'zZEi8WyonZ51f9GF+JbxLPUaiRPIqP4IlUe+MNZMKYQVs80ajoRkIXhRFbRJedQ7CWmi3f7xdfvGiau4pk1qKiJ4TPtMuWesm5W/'
    b'v+ugiugnGuEfsOsEhSgHvYfGfo7bYr74kri7PrPF001DbbzB2nZA0fuNEwSvbDeywSvvXVD+vs1CoMG0DKMEnkhlsAMQ3gnRDBWH'
    b'ixhlT+JnYZLNs8gnzpg1Xxgc1a4JZkLGKj7NQBUM6RY9FsFIWZWadQCYCDYc38FJUry5qRNCsDXbe3dxB+YNprrqjk8chWocGxw4'
    b'SGulbgrQ8T14dEpEag2R6nA704qnv+jEAC+202/889S+Mk1xW2LzD9jaXcCcyoo9kN8fP3w/WmDG7BgrLKDXyoEozfH00QnDtfRM'
    b'mbyerZXM8hWVu021v32B09E0FAdhbMj84IiZRiwe/gS3ps0lxtGtK2ltcI5lW42mZbbQKD7An2w/krNR4XnqUmaEDcg9CG5873cv'
    b'yOzeb7RuNny/PBmo+9PGzJ6regs3/Pvvlx9uN/jg0zl4PzwA47tuz9PCgBnBbS5Io9J365S0k9ThTAB86DhYFeZ/lmNjp+WVR0Sf'
    b'LBtiKSWzBjEZXR1IubofIdQsUw8KByL/bMsvqX+nK65V2n0yyX9Ke2yVMbbZztnI0UbojQyWbOcrYUEOuaJLk3tP35Dbvemjh+a/'
    b'eZUflbhkEYYp0SSDqyx+kyIJaIfuQgXV/cR1pKnjo9UgBuPLaKeZyiJ3bKHRV5kPNHe/nrqUEmXQPL1b2x6iXFWgLW3REtshKOxh'
    b'zdu+nuwxzmi2Lw1nsVqub2P657+YT4C4s0Kzv2sNP/3YbqsYmr2WoExmborQikfqBWTA90HbzJwTYQgprF3e1gYLX7Ezb/+tUfuS'
    b'UrYbcUu1dPvcxtEFbr9t7dGFhk7ChAaJ30ljCXMMdesVoO+633DJ0rIuyIPRbHwAn/+oKcoJNIFynCSZGn/Rdk7lpd+sEUGhauZQ'
    b'2WPZ/4o5b/ZLaOeyIToqBpGEUF1Z8iVwS7qhf9rubLyL1DK5nQEdIuP8PHUZNss2s4kt1/FbblKRsC97RUza/EaqohpjpvbIfvWl'
    b'jTUp3k20P3qO/RPa32eZ1+DNFYMCCmjom81zTZMdexGkn4d8jdyEdpd2Vj74YZn7t1yF3bnaIl5vFgoewOoCEi1g/pr0kbLnsSg4'
    b'9he32nDeFVK1YhCmdOnu84QbpyzZk9z9kWVyFK49vpmZp5onCz7HtauQfqMn63rNnBISeC5xZlXcun5n92dovWv8kZtr+h2MLDoF'
    b'5vhzMmY4MTi4VrX5w1fk+22oUkh8+M0OvXUlzXpgJHy9/UEh7GYpB6yjKqJrkhRPXb2ddljmeVId7JqS0lkq6snwbhFVa6cucSF7'
    b'7Rzjl12Fh110kAeS51C/YOPab6X5AnpX8cLFdpY1/pO7VlYeISIYqInEQ98TRP7VABFmaAjPK53T2Bdtp33srQ6zZjGfMwD94cuS'
    b'EsO3+auLcEd4rLddJxHmnhGhs2pFhWQwn3Q3l/0lfZEhOm18H9xjoBA3Dkts7cHeLaTbrv8zjq4EDtEr3bdYRKCK9sISofwr+1vN'
    b'xD7S1lbwwI/fGi/z8eHLCgmt0Kfy4b5waXMqVw8rJNycn9lw34hGe0C8eZZSWHMc6F8A7YGe2ESSESL4QzVNo/WEFEeWt06dzJJ7'
    b'RDhRknixMYUkFDkpEPsyobIJviwVS9vQBbf7rLLzeuxG3TKnVqvjVqVUP91bSkDfHAdHFhE9UE2gZ0zaUfYDzQj0sEPFAhcIqluk'
    b'/21H6I+QEPPLXwEyS2Y0VOAxtGzCey6w5fLMpTDTlPEh+QaGhJ77JAwJxH1GcWWKYSuVKuj6s+fAz7visirqpFxPMkhkOc1UYtxx'
    b'JUommEqCIkdOdsBSzsTnz+ZvsBgdTyueVg5QeResdusMlY8QM1tnXdswNJ8Z1GjFz4MRV544W6jVjWmM+C+EYzmSJDSk/gpf2B4b'
    b'CV9qHXEzjl0no0BIOdxbu7lAFbqXOCXs8lbkDEe4YMtO7Dza7CVNgsWeoFM0bKXuxPgc8ux9kJ6ucUZ8aei7mALHf2oO7IG5z/Pz'
    b'dhN9WTrne1ECxBkqfaWe1qHSKlAjYGD7Grn3d16dF3hOung/UgYlQklBInODKG8p7leR84odMmoOkWV9RbJh4aBlYqgn1Ekmhor9'
    b'0kmh/QnNsqAVcwb9THk4B2wx2gNvI48G64Y5T2+BD0UyyLSF6vDZ8rFPMNFDV5v5CRcQpdAPizREf3SDssGWgWXp28TWhArEo0Lz'
    b'xb8/sK3kLN8KHn/5UO4HLUMGzG5adaDjUXfKGtvfqlrMOV0UuKKA8U6nUvLgmHn89MjDSlYbNChVQTIvNuOUVcOn5FUHq5t1dvM2'
    b'9etg/W8nMy7z/yy7P+O6EQdg2FZ5UCCBcvozZuQUYULJ8ceeHStQHd/QmL8sfaK43/X3myh1kK79YBV7O5As9KVgegBAWLMrcMuB'
    b'WrildEvN4jNkAZ365uLpmX0pMTDnE+9njF9yPrRMyHWvOXTvniRFNiOjSQzTUwhpgZ67r9fB7RdTn7XhMPk3ot0Iz0PqF+PKPstR'
    b'vlRWAVsNo/V4wezaxd1w6zDPBc5UkIWP3fjlGRHGqI1hI12sMq4ASMsp0WJ9WOwLEdBBMSkIaKUtfbZZ1hQEACoEwxaf2gQRqhd8'
    b'0YKpWj0jZizwSuMYHbSRUE+gJ8P5mN4YGTc/reoXw2tYiOw4Dd27rlDHSQsyTLm353KTduYLkC8803SaOXlICa/XNt7DJe+v9Puw'
    b'KMT5UhwRr5Q7LE9HSfIoc+Edwl5zINzFe8OKW1LyDoDJy4QQFh9xm+CZFj+XqedHwlm2Qns1d2KiGFviwURDQOfFd2Vy+AD7+0ua'
    b'DT+pbFumxOdoSArIfIu462ep9BZEOFpPWD5wqdW78jYaQG2s7Q6kHNX1SboynHczRpEw9ZVIMMyLIKiKs44No1LdqlkVKhwlOJ0n'
    b'G7KOSG+0mkfv8Riq30tVOdcyRPJaaC5qW9oXRTfYx4juK/mtnqRjITHHzFRsw+TyYN7qRukKPBIrPOaIk919lGsqTV7URBQq7mCA'
    b'GfO6JMWlMSNB/hpyHwJ18fybDZJ0lg7FD0Ha68SK1/ToDdsDVR4hHW0Tv2GgHRMvNjaFXQ2y91nbiS5np8XKrTIQD/7u6jrKj424'
    b'mOXwtLFjsJ6wS0AyI0IOYO9ajjm0pv+n+TQ97MVtQ/yz9J+XYLoHOL1oUPgweJm0lf41fqPji2w3AzvtdMwR8RZRitkBQTt9CROR'
    b'Tl5iPcoVDpw05++nV8plQgOznl7TUBVKuKjKQ6Q96xLKwPB+FWfUvVB7/XWZIDiYVfpJF3P/gs+B3d7ZgWZlKlnHca1czEBuv+6c'
    b'Ek0uAUrkqJsfG5Qqs1DZ1mXTzcTg+IJpPY+BBYGw6iNCfBcsrDL1bFQ+C7LDFWb9fnq8ILZl7YsHKz0spe+/Qn5fCCoBVyaeTP9M'
    b'V3XWai6ep2/6Kl59+wqMkrd3M7BDTXJfKRKmHHHI9lQLbMIx+je21JYSKYVuR0PKrjZpkAXlZ2fKRUQRX/xKcpOYuyDMWTvFTRD0'
    b'ZL+ezgDWGuXjpi9xC9/cz7ZQsJDcXh9qYkUYVZ1hYse+7qngLersDSgAcAbdE8Klpn6VETu07rdHwplZaQjZzsnqYm0N3hs80/xy'
    b'lHaGCsuL4THYLDX+16p2LGhGhp80B1XbgAKb4MPIo/v6Tp8HyjxRzbefi+iLICUrGPOj3WQtn4gCVLtyS2/I9UtD3fXG6PZP815a'
    b'PbiSkONlukO3HtW7Y68pf6vOpazn9NkU7YZqrCbSPqyJ+6b9U1Fxi0CqqhpsZ5n0TmKNkMo+e7hGeKrjh+FBjaJxpyJF+zdx/xBE'
    b'OVSl5N1AZgrHH/pQLYODmjeaEXXes59d94/kJs6soLvAsreKqUMSV4Tgjdwni7NqxSIf2vxABfjnb+iY9/FRS0HAOsWkqnrPKK7i'
    b'pafR6ulze0BjgllrIk90BQAHG0wXe/rTdbtw/PCbgTEFiSQLzb9uKQhgFwiieO+dt6Q7EHW/kV5XfD2v6LNBQ+iytJG2eAWvqQRQ'
    b'4Gxt42HioPQXxSXv+DFRoE2yIG2JtK1zdQwKYKLVGLZPXLh+bcbrdJoLdLMa0VxzWh+QYGMMS02JDC/2kO3H2lXes2zHDKfWsRfR'
    b'U3WeNIYwKi2Q3C8WKbM4VucEeedPRtLgWDrtT7jBAtGa+AIrkb7ToEC2z/HIfwrcyxw+a6MQMYSGY2Ig6AhESf0pSSTsmq1Kbh4L'
    b'dN4/3NRb1rW/szGRYEOVnJxpcJ1OhJcjQ/8xKjk16SN6Z1Ik661fdEVsTeRTo0+BAQlvVK1a9Xjlv66Ly6Pprxz+bq86A/9KPnpm'
    b'RFSd721sIojzseOsyQN5Yk1TjUG2sNGU3kgUu2v2IaGE3MCJNl28yZ7l7aF4S/E8hLLq3y1YV3EZmV5+/qYh7dtRGTyDKZqsguVk'
    b'nkahHTtDSr5j/XpL4UV9EdtQc7fovOJQYrJo0RXnsCjzXAPR3LSgLZBmx++pg67fykepvcuDRwlmz3CfNxog5p4nabHoUF0GMine'
    b'Mhb+MqZm8kIb9/iGEtu2oXXaGWkyWTKLuO0j/6OrkC/zSkoMW9FThDjHh4Vjk1Zhkl1NUsouj3vox3g018QCL3WT9gJOMQ+s7I3o'
    b'lAwY+qaa2qYsTm2FPX2VsCPKc8vExQ9L54GjFb3M/WECt6LmMpiJdRC2LbJQ+xrXkb5s0/WSDRWZDEtMfw7OD2sZVUL6WvFfv+et'
    b'vm63HvdejpnqY+GBKDOcpp6P1lgBlR7zcn9UnffffBUKrX0a6sQjvZoG2MHG8TSyA0OOqn47QqXqc1k7MYFIEbSfELNBNGJrO010'
    b'g+o3gtvvBej3TLRlH5IJw2o/bYyeg4MJF2oi5bTpAHHVtE9meR0lEYajUEE3G+JOnKS4kh1EFwi4uc2MJ8Jgdqa1Z5U1FIwkGREj'
    b'mbMaJxcyEgbbHLoYEX56pRDYiiGubeioKm+gdwgf+hNcTHC2JiJB4neolpSLwdZ2UOqn83zzEm7KgjYaYwb67dal6h15dbYdbohk'
    b'BnYKmdVznvjCO942BSbPkMTGUDj3ncsCzwC7feGwOcNnSBqH5czTcJvXSctwtLYU5/dzspvpzNMWE5G0ZLE1Y1wr4xfKBc7kDCKC'
    b'dgdXPIk1fesccTF8n4ztoVcHxDHjoBkHPeSYFs5MSKOTejqZzjtNrCAHBe/1n7YojhJq+tGQM68+hfaBw74LPViVvlJyDuEEqJ7P'
    b'RiozOWkH+Lc0Kii2YXG/pXtRolZLec6k1xuRZup+H88+IR64MuMPJ/E2knxPd6YzQe4rrExQ6wgY8yxR+Un3cu1gA1s7sByQkhqS'
    b'MK04sJRP/w7VJUdq0cf/l2B0VAiIqbaaxaczediafUw30dsXmhyuyyq13Hb06zCD6xPy0y/Ito2/ZnHxugOJkiMXrAbLhM5ab5pP'
    b'1t2PkVPGx1bShXoqqZxZvSFy8OSt/f6Eb0b+Nb9bZEnlrrK3HddRjt4BLNbPhCgVDQLklUbNn1Fomax2YT7pCaKECHSkpRaWBqZc'
    b'JSobUNR93+R/O+Xcy+T/GYAJtC3pvz/scPEwMGSg0IzfZ1UjDsM4Fs1gq1lrogkgT7sa6rWvXDXuV0qfRUIE9MO3zFx7OLh0P9os'
    b'xYHak96LxuhEyq20yBwPimcco8SHlVY4n1y1lykH1WBL6Wh52H7GD1057qAM6HEbK76bXgkbyUgIdgn9W9OyNhGyZKnPGwXofIWS'
    b'5O1ms+cfTfLv9yib1etWsaoanmHJMhJ7tEzb5oUPlAvKrYFbCNUk6P+hNVUdbbJcjCj1tEP0px+4Ohhzcxia1/5gFsFlye/WUxM6'
    b'QQXkCGozwpT4CgYtCDSIITIG/xDqZgMyNg/BjhCKtu5G3+16qf/JO4WIs6ApFr079U6fbzIQso5x0RDeHhtLsFP/PhMbsCfn/BJO'
    b'SrzYquCZGoUnzx9Rsu2IQ/2Gh6XYPIfQY0dOyHeZr7cV08tteZXHG/IJ63SEbLRNRaKvL3ShSzo+Fy6izIWmcNTioihngC+Kvubr'
    b'agHaz5JL3B91XmMsMLK3KaWcZEJ/87kCWILZgcRs1/W3zz/Ciy3GA0x8OQJMPA28tNL31UjE5EjFxPTkAPuWMgwBLR1pdMzNjd+m'
    b'plSOApXLO87+MZwZ03jHo9+wV31E3vQSUB/+9lxzL9s3Noo/bFzgXJunui8HIx44v5DBSQTawCYABrVEgXE+1UP/zs9EW95/X+Yx'
    b'XGfipLWdJdE0YyZjrwsC5fkP+DzErNPOOrcnEcJttsbatHUbT+MIsYXPOzh/TPcXAS7lpVchms3insAo2lvD2WGtEiRJVfauOB97'
    b'ziqQGbf9qiKbgD1GamaEpIyM2CnVi5cdhQeTA5cTtdS6EnAy35yB9TS0tz0WVF7uFVnKLgkObbFWI6vn1B4GGZXQKE4N+3choP2B'
    b'Tfcp0/RrNSiUKFcR2QyibTU10ndvPWqaJk0CTkA0BCfEZWF66nJEo2im7EJWETJcqzqLqg/vZ5pmsMDHk/F4f9ChvZN1FF8wVY9L'
    b't1vsdpqJHvfhgnwJvTRqx5NsTtXdtWz5+3yWbLijhsdvUlmR+ijLueebYv78o7TwLgaaR0ZKDrFAGqeGFAGV1VJiNKvfBZP0PJEL'
    b'K04BdA5lwu1Htuq6TvZ2ORafnIXCxw/+/Wz5S09afNlzqtncDw4S6mIJEpTglGC805++LOQmn39HmBDv0Z/m+dEHeYX3rvEN7iV7'
    b'3jKtc52inUHUbAmeiufXURPs9RRosvAWGzRhbISucYGobVL6dAKJ2811SgZr5vCxH2qWuumMiJ70BpPKTahhQru4dL73UdpHU6zd'
    b'MFYv1Fn8vUgHCpyrsr5MiWZmPAXMykmw/eokoW/dYIcl4MK1mc8pcMVEweTBSK+dVfrDlEseeGCDXIwnKH5MqJkp4GWUWBI1iJci'
    b'xtasHFhR0yT8hqdogORtKLEcJa4h6xeWyCMHDGk9jcOM+54fp7zBgXXzNn+a+240dX0N7w1eeNA/LVpO4kOOqoNGE8HrFjv96Un+'
    b'oDaul7yO0v758vOoeOJn9SjVeF6PRvOmGQ74XSl4R8FFran48D/Ole9ytouq8xbLM4F1RZ2gBFaLwCGesxj/pDpC+8x+WlTQPcG6'
    b'CPkdOTJUM04JS3qFkgGs5JKngGAdOvyErifZdZVBxKeL8ji1zWVtpWFuwVb3v69eLMhjMriLch7zKLTo6fqgkEaBEipk94mxIz3g'
    b'Bi2tBa81aQTsCIzFGYQ3EDl27msGr1Z5aS0I3o66SdGx2V8+U2SBvJ0tBUdqXHmLoPFbIRmGOl/bBjjNQsgjMNGPscrIkBkl1VaU'
    b'ZSCK32hYkiZZe0nfkZHGMcFJBh/gjinA2JxqRTiQatOmuoDQhGS8GwEvZS0rsaeY+U77NdCDz7bhk5jcZ2dci+AYhcw6GGEWQZpB'
    b'FW15DcPlvNVbXOl2PAYXeePNoMCiRPiBA7FTm1v2CMmwI1t0te/vYoA1ps7wQh2pw0UOGx2psQDnIgC5dTFJceqZoyBHsiVC2N7q'
    b'vLaJmaf8vl6gfkygBWkC/EAnjNAN+VeyryGT44dk+Z1VjEwkLOkcpKzkM/3bGsQVcemP05QIOMnxPHjzun4XUqWeXcsiEyv0+Ppi'
    b'YMwTwmUerZAH2EwEySMi32TgnGmGeUeB11ueqieciEy0qRSpLP1y9dIkBQRhYnzhjsQunLvmCpYGHRnpmiqMHhmVgj4o/jsL5RDM'
    b'zcvAVzNdlh2dXyetddYgNj39l/yr6SDDp1AGMkhiQQFZ2ewMEwV5jhISXDAI5MOj1VM4Oh0rpYbK4ZjhfMhfvYLMZPigRgk3jSsn'
    b'e0RN59mNhLPvCOF8zbGjDrezguZ4EqMsex3kLl47QROMXOXut+F9jCXfJIbRPOM6cVDoUMRF7fewKjNZMHsECk4WSY93Bcc7h2kn'
    b'1ets8PFZWiba5PEis57iMHXEEVj+E10kfVPuC73En4mwTCmiZUBCBUJ/KzjB+QAEcf6O0GL4DixQIC91Xv0+Pg2BIhRPUjzFC87l'
    b'OW2OvZBSIfvMwdD+y3GPKuVTBqx1Hqp7dyQFuIYE2UVedFwl1wE5WzYP4JXV+XxjQXFbHjKrE5PWbFaxb0/PJ8GUKjrihlpMiSk/'
    b'ebSOQjbsT1T10QEPYl8/39nns1ZgBuieEuxXNDqnWsem+qSaB08npjcjkMtNt2Un1U+X/52sDnAM7AJ8bo9q8x/WqR79FVUjg5dt'
    b'unnT52os3Yev7qdFEKeMrsnzFH8JvDAddFAzpsDkvhMWs5DNriHBi4k0tKRQo0EFXYaukmYe5BFNIyCzARQbqB4kTxOryb7fobId'
    b'iHrBckcQ3cEUq5t+uwhvMUD5wVlVn8XsmcV6nIN3AMy9jNWaJQ+5Yl8aUx5WDB+f79SzOM83YAU+3kr0UPWZyT/RdRScOd7V0PaA'
    b'1P4OZqAm7/PfraVYQ3OYqGUyh7WLvSmvmWSDY3dIXiIt+D6vdmffIxVw9zuX3nx7GFCoZ0iu1Tvatsw2yV3YxrO27kHkpT1kgoRc'
    b'YfehBiPgp+GGSbxTabGbMEjAHRI3Ev3lmmvZMDE+rEq2ncuaptQqafi5WEb9cby+++77LraKUzIeUzGpQIV+ZAFOgY4+8kQB2cvJ'
    b'71dBRArDizJVyMC13oOkfE2vlF8XHsePGq/a2TVHsEeCfKbtyC/D/mGjLNrCcCu/g8ME+uKpu9CGTBJMecMscyebNypEoathGU97'
    b'LGM/uh7Twb+Kshvi5U8M1M60EgRaVGzuEwJPptuoabvfSmN9JUg+70XypVVXNtGFn0FYU1FlJclslzo0CJQQ0qfJpcLh/g5Mpw85'
    b'dyINOTsRhknfpU264GIh2Wwnu+8CP5bHcag1XPDCCZ7+hYXworrKmdNnnaO/PXI+UMvC7RBXUdnrpQ4/Gj/xGV9ZI/7goOorEl2v'
    b'WtVyUwJ/WO9s6XOYCQzxn71ZWCpWgqn7LsaGEELVstOdVo+cXye8sXnbI3W+sWVp1nO+4KtnKfN5lks83yWLePfFnLwGwemzwNcV'
    b'w8PyGKza/Jfp5jI2jZi6o09j51HuIlGCMB/CGkAFBOPl2ait8mSbcBgOg2EloYt5MOnN/hkXdHvtKqj5ZjVauDsuPeeoomO2Axyn'
    b'OXC/iSMll+Hv0y70857SO821FqcSmCRdE31Qju3gcSHuZ++Pu86+0tm6DGs4KkLsmTfp6tdgvwh6bAx6SOEW2pqt05Mms8e1kiA1'
    b'+s87tUrB0iPDftjH4sXu4KFWqo+qAx8i89059XJUDeqDzpVqVkS89Zt0tCrDc4+Y7+6aEvSONftDPwOuG7oJVVSaa0ITkqw1M+NP'
    b'hb0G/lz/RwdF5+Na8vA6lGVL6cn74obfWD2a+KEW8WOa0YAcFYJoueuwxN+DMIfH9JJxpunQolP8ngMreB+I7ZcqNVVyWj4AeTHv'
    b'iXDHBwyCc5sv8xHZZj15S8w7QHRo/Rw6FVcLi6StgEo+xy1TTUwJu1ZHfunyt/D/93ucIdDkm/UJ/Jvn41KiAFWIB56I4tlyy7NW'
    b'oBwHhUJ/TGMZm4gxSZlmmHnxfkRUgVcsTkNIGhrtm7hYKx899d3JdiSB89Jt3FN7P8RYXmznIlWYvuVBawjwISx/xchMlQRLeKTD'
    b'nzBuYYxrO2WKvoGjR9UiXfTYB/hl5lv2rWQ8P5RVPyR+fmXSbx378rPkvWKxuUygCJZOfFyqNu6M1IAh4cdHEtUJBhqxXlcz4M62'
    b'bllgU81+j7jxoLMhvf7TJJL8sEQiTyoiBZzo0uN0cXXph7hSBUSDtOQZkoaQkTLUWfKLLoYORo/YLQ34lvKC/mLIoL22yJ0b/hC8'
    b'vpjVfCRuP7yJl22wzfYKmrbEcqVemz2V+jupg4zhf7alH+iBjGmt2YntpuhqIScXX2hPPWpNiV2n3TGRBEhuPoaxUHKOIm0SmUlW'
    b'pN8NOHR4N0cyxYy042MQPOuHVX/z9nWIWnCESxOueDeWtLUezwkJsc8s1+4WALU3hhyg7xDtKALsvwO84KzOHFEVwobKWI45fpDt'
    b'6G2R8Qp3M4HoymuqZj+LWrtKMrUI+iZQ2T1Uc1Of3FTHjhOM/wrZFujHxVDDB3T1On5RaXiBIg/7ePtX/IG+XNn4P43SqbCxN6EU'
    b'OvuLl+8b7cb6U4rS2sNzTKk7OxAzPKq9VnHFhhPVGehGVkoRvboLA/ZzQKTUx1rQp2tk3Ob4YQOC9W5JQffjP5musx450tGfUB+K'
    b'wiA5hwpPqy6ae4sp5DUAQM1PngucNmsTY8JfIXJhoU+iae272x9h853inK11t+cTVWKZ9kpQ9FNDSBmCICM5Xi8b/Lsrt2l9QXup'
    b'XjX253oLAynfsh5rHCa9uFcxqJWg+XRtMrgBaedFfS4DszQYao5gNGZa3DiljcdnI80lQx32+usmpi02PE9b6Bm8qiVA7sA/rQvl'
    b'6B8hy6VOwsigJlelj/XuF4px1XobXvNrlzGx4eD+gtG9PVngIobV/K/BMrbjwJCHxz5B0fftX4Io/tO2mrms02q77zmLTM5jMBZx'
    b'+So36NdmLE2cl5lN2pOLOFoY4bZHL8jSS5lkEvDLEZ94T+vU6883fLm5zStuiG8fxKmq6vtj4/mgCUtCQh7L7/dR8SeRTu/f5ufP'
    b'A9ibL3pe0GQmYSxUqETMa8F6TBjvtBrEzBLPsT4TGN7yP2W3b3jN82CkWQTJDm8Rv5UlIPS+HPvNYCCD9/x+n8TqQ3uiIBE2Ks2N'
    b'91yI0qAFtCEEsHs+32+a1l3I+JZBN1d0EBTEsVD6wb5Qb+qzft3Ji0P0MFqpdYX6JWkU2lMNdYNvqAPPG8OAZDyPvrmrSdQIMkdG'
    b'Ogp/5FB40mCFxpHd1NAv037Vjr7SFxtnPQlyRXmTIRG/YGjLYJX8caiiWPHXRNi/48qK24wQhhqdddPU1ZbDaeBsOxddrXvLL/go'
    b'7j0JSBxtsGCazJALLzVVFqj75fJWpQkxHntZujNDp3bciZNY0DXz6inmi8QGDAwEqpGruLw9ZsJCMHQF3ebLaIZU5VOlBj6gEPrS'
    b'0zf5TnscSmSBCFM1Kgcz+CvB2ZhGBgf/ET5gLqOfLJgV4dR+ZIRleMrFkBC8UXFmwoAKmgl5eGKcGf53eWR+MKKHjQFLwsD1JJsN'
    b'Y5HBSLDJpGp/B2Mj+AN/puKtIgl+wE4sYAKh5+QdOdcyquxOOMk3mzVzvNlEvfdknFu2TFEsqSlqoqbdln2tt0qW7P4H/MA6bGa4'
    b'jyC+88pi61qpgCTRVn+DvDjWpIb3o9YQi6UaNDQXfp/4LWlOxtNX3Q2CEuN6klIRQ+MWnI+kwalHubkZ78reQzE8Nru/GibBz1H8'
    b'OAOrMpUGO09FyTBGXYVZgi8iZGx/TBSjwjD1jf0ZOpyeauaoPfs/pwp98MfpdBZY4skK54Q0S48DaSmv3gjcQeLwUuycQ4NrQZXL'
    b'+k+NU365nIVKTPfvKsqs82rW7zdOI19Za9eiPxyWzA5Uj23S0pUIn475pOXIgPN5EWt5NlLnWWuINI8CGhr2E8p7JDzqfWv7KiVC'
    b'T9RKAmH7g0H1WTFeIt9/QIUbmLtoi4N4VVvuBwrSAdKeWs0h0x3xXjLVYs2qH4y0wHuK5ZonC359m9c6CZ6O/zeNPA5kZ4ZpdO/S'
    b'uZ+JKzlnRQW1IRCH+wh5jc8lAjzGAit4kso7EXaBKEL/NGli2kneyqChQz9BaWoXq70TrL/dV5W68tx2lWoIj39vag/i23kL6t6O'
    b'692hmqRAqw6MGUa29hZPgpPadylQcgRg4APgkg/a0bQc/lyPDh/VtWWePrzqBj/HvK9daZu+rF7xEQSeLojm4u74vn3bc+RQOog9'
    b'WxYt28jH0Qgc/05J22py/Hwg5V2z0vlKLxpwv+G9lUb5NPPr65pDbMuoR5GPYzZfU40tH4vkLSt2fbI0EtLl1edcB3RrJkOeKa9G'
    b'BybMSXwpYPvKpPZPD+MHa7jooK39vwaXW0GvW6IEXK+n86JvS7lbb1Nvp1LT86KvfOKmelcOvQc/Iyhc1u5S39/eV28eBc+dOLq4'
    b'7prs50qm6GgrHnG0InyOP89EugRdZ5bPbU6piQ0Xh0u1qqgJy2IB7iL5//5dVANu0FGAahJtPApr+R/G5GfADz/KWBR6xMmnvhvR'
    b'VY8GOLIxwA1wSyrDbVx2BGM3HTgGP9EHjUfDgG8Igi8J2OcHEnJL3dnWEQf40F6Rhb1317bevFAM/LU99AYyvj9DGC+XdQ8iFohE'
    b'nWMLj5HEfO/0+OGmvA3S2sTwKFjkcewTsrU19/Sn0I/5LQVwq0Pzv8NjKCr6/lZ9qHVnzq7Gp4UWn+o4cByjDws6vn/jtvugz5pL'
    b'j3D4n6H0F6FmVBActx+32+WMF9llmBLCkCP1esmXoafvtcGvx8l3XWpvrNRHIavnv4p/gmUtCFxQQTUVP66cHhZbugeB3ecCjL+l'
    b'Pc6yIoehZzZYaJY42twUrxYInD9/5K1wQkZUEDQlOR3SHIeA0TWuoDUVLYgiBvGGQ31JXw6Z+G5Zzmv4umAxcdMDhr4cJGl/dEQ7'
    b'COgn7oN3TuN+tRlvwunNt5TsFNyzNYhMtmwGdk59ZChKmVGYAkyQC9LwRftBgaAZkHiNlZ1/Ccc0f4KGlIXyc2XOopeEyzSWSZIa'
    b'3u1ARh8RKiw4GRyt4sah2AzUS3mackI8jGpAmEn/YKIocUkIe3ANTqBd72+F466dOdnsYrayOGs6aDdWzxsuSnmJrHbFSf7wtjXx'
    b've5wmbzvosOzDo7MKjrEa9wo0MWn1k5FL80Cfz7yURCAxhpaHWtHvqA/N9y7qp4CG9Pzzq8KaeE26+jJ//o19tftEa1mCtaIxnAO'
    b'WvS4VxmaSVqtONNzq2pyrwQ7Nyj760KayH8GPXFwEryUNCh3OR+jG61DInu1hTvBVsv2KkdGTOhUM7YuSYFI1DZjoFSG/CORUgzI'
    b'6YtpRTxgxQ9PhkE+Ut5+QHpACQ0tJbnmBpa4iiyQle1Ji4ZwTM4viW/PLvuSTy/kU8gvSou0mcRWrCE+jcQz9Y3msz/p/9sXsw7d'
    b'ArkxVAWFAb2adI3CnPhCVoAxyBI7BDlKeXSW487uZ8iD1rvpZbkMJWUS5GeROEgABWTPiKeZdjI/gYs6S4/1Xl/T8KjyJdvXoLPX'
    b'Ad0y9f87kWmauRRUluyc9zcx+3E7OPcY7NzijeO0u5NWcbzslqu6Mb5HF208gNyPOJE9fMCwkGHvOvMuDXkYzVxOkbv5bJxhRTGV'
    b'UnWlVONH2UCJH3kFidvlEg1mW+L6CrGYFb9WBEFf05Y2ZCJMWo/vtiNZuC7kysxfKfNRZ5FSZPE9rsOXHtpcvA78PkfyTerJYcrm'
    b'JHuThXs2IYy+3JTvtaqyHP7/8ITrtMP8i6OExN9GM+AIuSlrMBZ4eoMbmGCCkfB9o0AFIcSKHTKn/VD3WyG55iVnRwU5fPjXwwwA'
    b'Hq5zRSPcDn6v3xylJArSceHmAkP99UBfP7zOyn/zD3Rx7dORbo+CsH827locDWVSCrwU/OhHR9vpxTQPWLI8ilh39KG9FyAMOA1J'
    b'Zmbds0yCReawR7mEoKH71yorxcPVBICYvESscMM3arv5c+s++ICND35dFn5kBsqc6FeHEwa8zuJdjQjEfozXbl2hGNX+N43umkwT'
    b'9aiyFiqE+eToUroFhxmVveoGb4Q4DRblDSqDnSaDhP+WiFsDJswHg/2Bssltd2gq2h0iW0W2wxU2bsLqq8XJDOL4Ia0zTjzEpELm'
    b'InQzAhtcQ20MC8/I5manz7VgLHaAgCKK9FrzC08XtUyIWZJDIePo+sUh8j+zr8Wo+hxlEN2q9eoG4inWq8far69jLyDJ0Adk4Cbl'
    b'm1UrhiUNIQC3KlKg8KZ6Z280n/qPIhn5lyYCQI4C4wulRz5ChwRf2bhG8iMX2f3TvxWotEPVOFkP87BhD3SzGcz/UPi3ViE1ZQCF'
    b'6GV1LPqAqrfiz9+Xrsi/gHxbAY2zwHHrG2rKM2ZrKbHOE00yyOUUwqiF6cWoCpIt48GuxlPyLz52qP8sAqL6yPqwO1QCO6meA+Lf'
    b'F7Idb4OLD+zVp9asKsZ3K2DR4d4GDuub43+omFUx4DtGMxHyW3yyLEVPBqhorN+4y32aKRTBljxHCpOQ5T0o4zHwwgfsInJY4QOE'
    b'Q+IeIFEUAYYv7vBB/VMgFYKdlq/Y/J8sfld1zmp26n2tT9FOjqGDrp8sXZXwzVHEiyH0b9Z2E4qpn8oYUKFfCvsviCMslEwSL2HK'
    b'LrWCFk4RES7r1DafiOc/kXlH92m24TpDPAnOkfYsWYeVry89F+ZWr2djxOuIErBWtzW/5gtlttprty/Ik+UHTLWfWWaHWd59//8t'
    b'CoPTz4cG3+e4UorCEIhF3BF33nsCWA1VbYm86vxxpdnz1rIZpEqf7sYfa1vURfMxcxpSEhLyHugxesEpjlSjkEkWul79/s9sSwkc'
    b'hymg3uZyREi+G6UzNTjaLvqlRm6E9yPEzE33ODri0BN3LicRH6DNZGqLvmPGB9zvK9DU+akHNCD5XwXKkC7HnLleDOg9I5pC9Dqg'
    b'ezx3FfesvRI7ATSgOxEFAd88Wso4j7U0WE+pxxo/afrLy5xpNw4EPLLzlG1KMFliSdqeXGZwFv2G9vz/H7cr4Fdv4/sKaLujM1DH'
    b'Vd3VdqucCYgQ2/t5XumAFrItIXZQoiKnF7DyUQEJ88jRSDcpa/a4vBLACz5mbRoeBDI7LfGIiNKwgvJfhUj4r+J+Ws8XRh1Rgmiy'
    b'+mr2iQmNcEbhyrWPSvW//dBwVVqyQ5Kbg7LOK6WniQjXpEu14xCexPeXevDgKgzNk4O2AOBnWXrnGdDI0/3XOSRtoGdgBwQJmWqT'
    b'BCz8/O1POW7bTJr0paBKHfExbJlqXoTiQlwRg37/qc5Hq1TAVzbiO78vV1B7k25/dMmjK8OwMPrsvLdR7IFW4GsKxvjQopMZfiSk'
    b'PBNyWxkgXH3rd3O4iGkxBr3+vPBNZmDP8OAqDKuU75Raqix6ti1N8qW0usFM9JzUsB239m9lObOyCsTcpUtWMsyKs2tPhMGJ/5VW'
    b'9ffLDk2BDAdsL3CNJW2dwYBRJrholz0fLrlDN0KeEp1D4FnlAKbVuOT1zXXkwBcSPbrOJh6yT+v/RoZVP3uCrxGXbCMnVMmVzNKg'
    b'/V/NQfuwHQBld1+5Q+nTX29PJxdX3OmbZPq7q3mso/Hz0RCOv3yZ+0psRNVwxmiCUuBQNU9KRTqYpRxJd7Hw6XPrdcKMyBgM8P/q'
    b'DITiRrok5EXR8f3s9U3xIMBHIobvTzAqfG+pgWT6su41aaSQp/4fOoPHtNFOnSrp3M3HffSZ63XX7L48vP/rP6hLgGR080VaUHCh'
    b'4QHcnu8fsut6Z9/k0hNaT+m9dhe7YvCDb6n5bwjKdRlS8i4amYc7YmBiTSjTkdT/+L7BTpZ0yA4hmbixgyfEu49Z0ovqLZALSDxT'
    b'CajYql1DLKik5/YtW/LUdBmmkhdL96IkZdFOOzrRk9snSmEHh/hl3JahIoGkTf1v3zOfZmNyVV/ngrkAr4W13au/y9ylP+ZA8keR'
    b'zQ+tw8aXA9QFRaejvlB8Pn4vtbunMyQn9keDSJPcPjfNCdYM3Sk48a7Lw+yMzM97Ezx5+DPsEptC0dB1vHppCXpo+iiWlPFuwPQB'
    b'vJzrRwE9wZFxsFM/QjrOn38G30XWsm49DvqbvKqGY4chDL30/VgECxr+p6+wIP88XphnUOZ6jn++OX1oefDfD5+4V/ZnwFFHESS/'
    b'63yl9nu7sJGx0/MP8RZ0Vim+luqOY1SZw8g9QrMeoNpN4UHKyhZw/kZjrhHX2pH+rmCy3UymyII2W4WgARguz/Tq2BQ1HjN7cDpq'
    b'hNfcCnQ3B7d5nMSUlDg/bzynvE8W+Ke8E3BHs7GkGyr/51/cQuVMXjdShelVuzVW4PNOfsfBwKDlgOdvnXpVIW+1gOUZTImX2NxZ'
    b'64f1TpOvOupEiWp7vzm013lMJcP0r8WYOLp8FXC5qO2/zwFVCxYpaTFo+I0G5baZ73teBlkobRAtiqJxAHA1C/WdBOO/Abns0HWG'
    b'cKLZ+Nc49xBh7gsMCSgSM1nBvCOG4VAzxBqHxH/JRGzDDUe9sN6dhHFEOr4SlA8FZV+kWvNruqjXxd0GJKDMl8oWEh5XbHnm759r'
    b'37ywATEfncdkVoSMB2i2B+zgFPwO/p5qZWGljkazvtJn2jEza1zE6Wr++27b7zKjhpTtjtd607YfngsnueVZY1Ovy95zn1GLAvOL'
    b'gYTv8mIAQ6jTs4S+WJPZ6krRByviP5L9x3QECJLmG48ShNDDQQt3Bc2tNOyfsnbgs4vnQaT37Sc4k4JrI9EG2uOOFCmq0G/ojAXE'
    b'b9eL2y83Dej6ylF2bfbpShqjP7BAt/hYUkBMqH4wpubuSzk0EiwqFloyR2fqhU9/qWDf0GTjRUvkAHluBQKeWQC2IycL7dNarL8f'
    b'OQFraD68jEKEuFTb5xUajAPv4dNeG/SPLib+T9LyCEl7pZRERg6N8xIA3u9QwUj3q7L89PlduhomNOqPvvlro67FGpOcabpjKyxx'
    b'hiGggplQQ6/BXN0655bY06ysqe5L5ZM34xSzURSix0ybLD6gEYFDAx9ARimy4ohe4OikB1Xr+72RubHffzTVhumwSFAlejIEpc7p'
    b'WapBEhT3pIUY4J0/ur0R6b6A7ry4R1RAOshg0ctB3B+t82Foi/8dNGAH6AdUQ4NromvbJ9kZTOESFusV6uybHufNc8/ZSWbJmVrJ'
    b'bvuTAWQVhheEWXl3qz3Q+WJ6Z/sz2AFBNx9xvuq/4RfRJxM0oHpzxe6paJg3q9/ri6Js/LLo1s+8L6yyf4rx4mpq0IlC3TvqIKcr'
    b'CFcRU7zsRh9L0BCSxvOfnHsAc4n1GXHcbP3KNdxclGS37ufizx2+uzlrjiXoEz+BHdN5N/jSCBhx29EglWQgO1de2ANzRCke3qFN'
    b'+yqVmnYSwZYruZVHCVvlB2P0/zuR4QO2tgNfqgi7XVmng389DaM+4sDBZ9fN6hUoD5PdCZNB2mqyW6+K8lGDFE4GVzzPwSlqkDpJ'
    b'tXTtxMINybVhGACM6RXUh8kTMn7Yl+N/Bp8ZmIE07n6u3ahCLY4mAlWsBHwKkKRIfNd50qx3tCyF2684tbd7IXdo4yrslgbW1pUf'
    b'ZAU/dEJKzPdjc4xUWI3+LYak/w8rVBCiK8dvZKbBNFra9RQb6LymDjdMQLBOXLOESTIqm/2DQdhenuotonbIEn4F0rynCv4F5WiM'
    b'ePHsfPRVfrnQ2MQRH1vJLqFD2f+VEH1dvwEh3O6Cbx3CWfSb8aitG/w9zOdE/oh5hQIB9bkMRQ/bLxRFePygfU1HWy7MvJayYEJ+'
    b'RpmEz0UOqXmTxJU34X+/DR5ED2rpq9sxks+Mst3OVljToG3N0UKcKxWuhaRBa+MecxodtoUOscDw7YVkpKalyPOdPC15xZjxaP0f'
    b'ULCdbXeOBbgAhL5XM8VklYW5kuH1Ga7Oss6hChqPSzwbEyARC2rgZimT5N7Zp/GuOBbYHuuvoctvejb92MwVnj2T3SEhD6uVwcay'
    b'VhWhhxTvx3lsLL6ekefOBZQyT4dDsSTh5Z8ifciFdV2OidGa3wkGDfmJZ8e4pOi/40qiLLKQReV7Wv2554GDg6PAilOxN66NBqh3'
    b'g/RcoDUxe8oLqGebmWtwRxaP2VN2xMt39ZvgHdGcAO0YyhIe0/b+/vrRvCyAv/8UTQ27PWd+6Ma3fOflob+5xVN9uvuEYlEkivMq'
    b'cdOITJ2zP/UCSs6/i1fsncDlghdxLwWPQTHzRC8OzToLaAeQpfWapfVqINhwt68+J+3fzsqFxHWXePFMHNSX18YBHJSXVhBImGtX'
    b'f/cJ3PXbYclXz7xn50yKV7YyoxC14y8u5jvNLWE0D/wcGTmAJRfJ4zEKmVq3N8HDOZ/FsqT79bsDEhMEhJ/oR51ZMQASILfPJGtl'
    b'AYmf3n+oNkdSPCFhMt7+q28A5r27HCKUxzCmWixKYLrmXhXa5FvP/6pX0baiSuRITYD67dqj46ERAPDXBk3jy3UsrfgBH2IBqLoT'
    b'Pbm73duat2J8Y0eTFxVNn9TtsyJHz3LhtZYUFEcsEkFBNHRbOIObxN1DVau0AIzIkIeTxi8EuPp6E5gg31ysagbvPIdnpdfGuOjy'
    b'929qadmjzxGN2sDRZFs2wl83v/waSYTYDHMmWkHTF4ejaumpWikQhJg218eIOM1S9FSKaK8DOqFFhVYrKyVsQs6yrtLqJ47lXabX'
    b'zDjxfn+/4KmnQCty8Ur+TyZ++sM1/a5XoGkJBlTzAyfC2SUY7XYlvuR58s83GaraYaM7n/wGV6E/F9gS2iQBiR2fsQSIiHZRBMSb'
    b'fYHn+/XDbdd0TLdo73DFjTOfQ80nDQof0qja/jMU5GcjbmXcLz5rdU3XbTNXZMX6zAHEsGtXx8PRUyjajTj78jjrJdX6+5LA4EeE'
    b'y96NHVgnl9Qf/Xkg7Swu3oIw3SJtwIX1V7y3wpwf/1Rxy2uwSp8QKuLSSVlhaocVdqn2NsLnr5WprXjLnWT3MUwirjZc3qNzhIY4'
    b'OYewHPbtkCNaVSWdS3j5bo6zGEwGD4hypucZqTzqHEo3CTxChz3zG9i8izd8tDB4jloj+lDIDFUSmQI5YGRljeSQf1Iklk/zagUt'
    b'qVGw0FhK5fH2DGazxzTNCqC9UBRx3PxKU3+0dDfBInti5cbMJcbwwEIjr2+rjYTj2/R8kl79nW1dSHPdIMe3wQ65rK/bQe1Fld+l'
    b'JZV8eI/+iit7xU5riW0WLiqCKbhwybO8PoCpJMvZ+aC1n+MVFYBk0ijjhvDpHN8LmoGt06+Bu/MBwBWqionZ3rvXbWbxj0dkAT2i'
    b'yHIxLLW/YgLkYOkPx0Vih9bhC91J+hrXii3QsClMwsb1CeYOs92J4DD+ghufYvDH19ct2/3eb2X+vBfWo9cRzdGK2gKKe7Z0Xiv8'
    b'XwSdYdsB5nWu938LADGy7TXysuFqmz+DoJHghDi/BFFb5ILTGuo5cGNDA2QzhkxX+CgtT/JV2O8aGRwRCk6pm6LGBET7RaLUAHM4'
    b'DjXHBgyOjM+Kq/3JOp4Y6O3LhkZGBHH1sXbpqp4Ro+aWemOoDbSBU2wMYWMHELcRga9UfWqfhoxIpUlaP79zcQ7hbGVvmvkR2zu+'
    b'W9rNXIT6P0mGr64N0HNoifOnqd5PHjHZGyf9TqVwgw1iAMIKI9arfcEvN3Mxu0SaE7JlIb1LacbO7o+i5r2aqTdhqwOD9UNWWXmh'
    b'wedVkyzg2GWc+W43v/8npyNY3ErOTHS4dI59t3OV3WG+pC6GGbPPM7roztJNsD7jaZ/qCSq3UeWpJzlN7Z0xxppeMLbZ5/EE68ma'
    b'O47YunXrt7dt2/aM6Y/efPM/dDVMJby59T98mXLvvvvuj0Q/Mf1A9M+dpW9QR+m+HnZyJfAMKvMvVMcPRW/4+C9//OMf/46zTCyk'
    b'4b9dmrqc4d9AmxYRg/KiPSvhqz3qjCvFmkxQmWJ3/tR5z8kMYFmN8Y0cRoXy6cqQgFhZUoV2zhAOhvKwXdgVT3tudPLE4c0337xN'
    b'TAMz/90777zz+TvvbCHGwEdirEq+IDCu8v+Ssuw2vWnTpiB+b9sWgU1+WrWuMhA6KruZOqib+Af6/wvu11k6Qnn/QHRSFPeSiP+i'
    b'X4n+pbNOHDy0huG7brPP0JuhNG29ZK/bVFVDRxD1M/wfBtgFnKFAMoTc0MNXXmOOVNOLwCPsOnWo7NZ2L0F5COQZKphnPeoJlzVi'
    b'EON+U4xyoMSAiYl+XYWppXU8obx/R5lp4fIOZf9OdBNBAyEs9F+MXV0j0bUfVpmT3JPrTPdVSUAo3x+8u23r33Lt6fuIOv6Bevjv'
    b'uvg/kUJC7XWLmf09J3WFh/E7zFv7q2gByoejVcRuQUiIRwgyU/+6i6oQg2ONjSg1vqHKUXJV9hnKWThomDHzBahuNv6Nl2S1i7EZ'
    b'OwHxm8UtEzPUgDlEf5OYG+aBLCi6ahDf37XrDuX7hQVAonc8VIHB9yShAVMq/U9dtC1cJ4FdrrW5r64CwhrRwSQc9BtBwNDin4v+'
    b'nega9VpI/ApNxUUnBmqn+2i/dIhOqgzxxuPikUpb4+k6m6zNY3eoFGR62Ijt9tyro85U3ohDAoX1GThDzVw8Mm1zwGfigiXvdeaL'
    b'GX7oN0Ljosdzc6Y+1Qkxxg9gEpjOjPc/RDdFlQWEhUAMS8xsf1VmXg8RzlCfz/+skxbBOeXZle7J9xHaiCj97yogdF/YHP4B4eAy'
    b'7/hUQP9/SPq04HqnkuAaN6id7qYdizcqzcIpP/aIXr0msT3ExIGOUCX3g6EDCaebKU+pHK7i6WUhoIdq1ByURog7rL3JaHlU12gY'
    b'TigN4bFJNBEahJgE7eF/uPdnPL5CdLLEVF0FhPL8KxF5U5nNPlVAabsQDj3U+cPSEOCvRH8s+lXpvroKCOX5EeVhfv3+B4ZBPhVA'
    b'w1G6BFtxnZ/61MRA7Xel2zK+P133llGeDaJzKtfDkL1h5gK36jnXHhLQIvaUb07Uc8+O/UHlcJi6bK2BmBGvdYoLofNoE+wd0HXL'
    b'sVGHGAOhcFBM+03/95i/mpFS55cpH3kT8/57nyqgtBAQiVlVpussBPWIdr+5/T/+L5B+/01VAeHhxc+mr1k8RzxfgjWb0yUBcXoS'
    b'hhlibnwcWJG5xJrvSQ+TmYVrKySc97Q15Ert2tp4eaiP7WFWQzZ2hKQVMxosJU1aRE9BKVz+MELG5feJOkpahjLKcw6XVb2Q4a5S'
    b'myUkZhPzfVGM0pOAUJ5mDeIXPhUwc5+erjMExP9s7s1boSwAVOZ/FfUgIGKY8ksY3/nP/OQnP/knPh1wnl+UnvVvuj3rqEPtEmPh'
    b'ebtGx1IEtVF8edIUJiEVpQW3tLutdWdLnq6bSFGH8u0130QHzQponx4d6MYKvwiPg1b7VFdQ1r7pqGBoH21dqpGwjOW4jl/2YV1v'
    b'eGvc5wBm5p4ERFlV1zHRj7Zv3/57kH5vTulJQKjOP3LxSlCZngQE/g3K81FJQJz84ebdv+3TAQuIo9PPGvf1a57Fp8cO1gCOWgtu'
    b'2CnOQiJFkIKI2bqSDlKEwZ+hxae26a1ysY5wR8lU6C0LiSOVhvizDd0YtoOLFg4QEXorWV9hcOXfpJfVcVGW8mCIOWr1i5eyfhJD'
    b'0/UjIIDy7ZqeLQhGS/QRRD0pfbYEhAXTR+RNAoJn8+lAKwEh+gOfHjcw3N7i9nlBDDsj4pOY/ytq51t1/jqCwsKAvWE+pRydrM7v'
    b'6mHF5nHKmO8+VtnR3SbBe2Bwo5/6Qbf61MBQnRgmk30C9avZfRStYyIWcw0gIGDgg6IYz0MIDG/ock10dNrRKer8u157apXpbYgx'
    b'bV/4Vek5ZtgXGgWE8mzb+rd61gY7xZgA4bDajHqTnt3pAaX/i7Lqj9agfHSK2AuIxYrNjZXLK6tqAOT19dKKzb427Zk16CaL3YN9'
    b'49f1InqOwlsGElf1sMtQkrYYJQtmoX79Z0aDmBIQalrfIcJHAf0KCADDKi/elAwpfipiQ5fwh9DxByXm/mWvLs4q048N4jSCys/x'
    b'K7QKnw6oHuwtYYMgn373fF8jAgTEexpi0EbxQ1iTbAxoEvofDkzNgkP57/Sw5C5+O7krJBxY2Bgau3nto1Yay8hBN0pPH+vQPSY6'
    b'1u+YSC+B3bdOeMxGDMvVqUH6BRGe6yZaBcKDj5OMQPoQj0UlY4hBBEQzygwMIybN4sfbtv2lkytD5XsSEEB5Dpae41qz1lKu0wLi'
    b'KA5aPj0WmA5lEMZCVP5NMKx7dDo2hsVHkk2i3/BxTUAYJZvfp+az4QSjrRt+Ufvd24dHl6iSwSXBEpVwWdf9YtlIpPCF0G8Cylz0'
    b'OdbQs6fGMgkFgs2ccDqu2WPpJ1GngEhQ+ZgGdX1Qz5ZulelHQLzhvLr2TEcoaztxzgLiRz41FqDXVztj1m0/GjRptEXRFdsiYuGU'
    b'jmfp1KJQCUp7Xue6+kaUgRaiMtgtUid8Jl17LKAXEgurSuoPoelmrGBrB+UlVHea8tzOMMOn0su/7pd/kiGGTwX0ogjUed5lx9LT'
    b'sl8B4VmDP6aX5jfjfcopzS7NRS99hmu4WGWoXD8CgkVacW2XOZOexUbM0Gr8nLhhj42BEs1YbWyH2yJhC4o2Toem/6fRat3Tb/Gp'
    b'AkpbBn/QqVVlcPJRr4hydMAY68fPD0g3T3wHXkwYLHU8UDVohfLiasoGOg07W6tOvDaveRiBltIyxp7ObUeLUPmxDDDTr4BQnj8y'
    b'k+EOfUZ0WvRremfqsnDAQaqSO3wzVLZnAQGUb3OaXfHz4C2KfeSX/C9pDw1u2CMOAr5stKbMPpozIj0pnT0197n90+OvT8NttU12'
    b'205axpaq9gfatOtL06GVF4CNFHTjd4liCkbH8I3QS1zp0z1DdSA0Tlk4HGAY4lMzoOsc9Iuv7IsxSrCA+CWzD3a/vlZRQCxLZZop'
    b'GHrb1r9VXf/K2XuGe/xfU59nRk5WERC6NobIXaKW92ahEd6aLjLySDN2aAg67nXyDMQQZDrvp867D61Xx+MeChNAppLXo9r1k8ob'
    b'HpM6QhfFX5VcCUYSfqBYp5GGGlL9+7K06qW+4hdMPMy2sxS+JqrXDV2rCLbRr6F0LmDrPwFV6GWhd6pY9iUgWC7O7MVR0S9NaBJM'
    b'ff6gipDpBE9bptkR6Ac+VQnKz1qOgxZU13w8iF1ijAyTGAhXlZg0LVLsqK2qXWJruOyO66o7zrNVGVz5GFqcSh0upGs2aNhjCT3I'
    b'BtsD0lCD5dr9hKfba+1hnZNmQB+BmY2zlsw7nZx81XH/nojVn1WAkEnkpJEBGgXChqOTxgbu/ZOfzxt0XPr/sTuvHV3WDjGjkTQH'
    b'4qc87lNdUQoEk4YW+1q5ao8d9CB36UVghOGhkht2z1v7q8xhS9+WTI5monNpCIIRJ3pLp5+xX/z+yJyR0SfUhrAr7BdtdxJpZcP5'
    b'bgmLtsNfnWeozKxb5Zk9ax/hTi3iGpVWhY4N9IBYdGMxlwVEzw5UqmOrJS9M3uAxqTQ+0EULgQ8RCk7H/fssEtfX7WnD4YyMlohQ'
    b'BTPCFDDzdpU2qrZ6sJ0BvVeoThZ+IRBov6O7GGtQ6MGSG+onVpXo5buuVktQGYYJV0WU3YNUlZBZzsegXktvokzFVJOOLAU/VRIO'
    b'l5LgyMgYBtQWmWVLQY6OSmseyICoOhbRvs0vySGqGDpPFOxAdcBDjU983FN16hN4vBf7FVIeoWCt4bpe5EalJUcV1MDjHm6kBWSH'
    b'y1Jf+bFXvDhOxsuM2QW2MrWTJ9XucEyqNNOgvExfpi36Tz/66KN9ryvRtd8wnyThcLouzWQkYaY864ftyx6hD8CyWAJxsJRWTP/Q'
    b'+rJmwAvkXBqOiHaiRehYTHnqd2gXItJfdHJGRgG1CzoZ2ldaYcmiqkrOfsq3lPxug0SGqmyMTFA5AjWXZwCvqe0/6tOTC0vj8oPf'
    b'IM2nK8M9f7MtAgPQAUvvo969i2EHY7cw6uh4tz7YQefBT2N855Ezhga1jS3uyDaLdniW4miagdNv/Hxg4paBkZROJ3QsaRKdDJfN'
    b'UP4InSCibNgdRD0tVxhr6GHXIRzEqGmtBi9jIKusyvPBDvNBLO0RFkhyrnG8nMeSHQ2isg0kY/5A7YJFV/T8J5xEGustaEvJxvW6'
    b'qGOkap2nDRJfdU2PXsTJwTBNaWJ3mIhQBpVge0SKhp2MluxR2Nf4Cums8hE5WMcz+rCxKEa/16XhRbpmyiOaIZDQJiS4Jio6VUbv'
    b'oK24k0Gtj01v9X+l/mMLCOc7/ccgydRjR+2gbPfqBrfR3eaH5Gtxol++GGvoBTDGS55hyWjJtns9OVGpTOx5aFWuJBziZWOnYEoV'
    b'u8UOGy3PimYIB+XBAYZANAx5RiYicMbcQG1ghTuTD9WmXtKROCTMohUrhPWbHa9mxHjoF6qHUIpcM63S7GmR48SB3tovgZeRNufd'
    b'oFOV1SlrD4dEF/SCiy3O9YJxkCKGBAIBwUPdF5o1BASS0teJcM1OQWl2+HTGhEMd05fRHP23gNoAHQ/2h9Qu0Rbwftyl4yq1tSf0'
    b'+2WfK5ym+oXqCg1FlIz3XKvjNn3zAnoRDdZav5yeDDLKz7itYX0GL9zMHlv76YgAabACKw1D0n77UBDyC4HSkwtsxvjCnQi7tbXU'
    b'KgGCQOeSofsqbQpN1O2U9gJTswHUdtE6tZ2eY0LqGhjuqYs6k4CYP0bJbrD0jBfjlwOTvuzTvWN6U54DaAQWDleahYPqZ9+CCx52'
    b'YEhKC3CONI8b6WHQVPw3Y9yh9uE2d8lDU9pHW89enUeTYD9YfCIeE63QbwLPIlxIT8Z2OpmeYjOoLLYMylEeIcRxxqZH8x56KRvM'
    b'oOklXUWy+nRPcM9wyRoEAUGLALf6jXcasSpCIOkajPtQJ/c4f8NaD/3H1RWjJk5e4xO1J6Ml3DaYkUjDycNK67jFvvLgd/MxZZ0U'
    b'UBoaKMx9GOGh9tSTgZv8KsvSgGj37szorEZn05tRgY2KRZw9EcfLnSR7O6jcUxY2eFgWKp/+M798xNfA9hHSngai34wxZ4TuUtpu'
    b'9zLMgWctYozBt9V3PG2tEYPjqiqzDMr3mm1Ye6amvrvQyaS/TrraaD+b8uI0SHuj3rTSGffs3Am1AwyolxRDA16ajxf1AXoKQKsy'
    b'SUsotAH9xxIdOxu550A9DEmt407bIRqWkrsM6VdE89eaPMZwx3N/6v31e72/P3FFGvxg9P/uVv4Kyo937lmEgdrEQf0mXmramp+Z'
    b'uJ6YWmXoqE6ndo5wUL1Mqw4Ur2NeQC8JgyOSNF5ev0IiwR93i4h6INxnL7tHIEz+iyIEAD1K8YF0fWJbfuh8YxmZar5DTEfwoAM6'
    b'opGeowNyHMkjdBRK3+WsGApZ58NQsqXrvfLGrlh0JJTlCFOLOm721Ay3x+MWUql9tzWSZrSAXaQLbzK/xAt8JGepDASLyhJQFKcX'
    b'IvAs0DF8HvyRPvZ1fjO1OW3kfI95cF2THqPzmLCil1zG7EHfDSPkTQ8n6ADwYwiNwWP/CD+g49qHH37wXX5baLTd7El571bbWS7C'
    b'brVM7aYnzcHt+qjbc7I5YIPoaAPJaAH34MmRqtAk+hESlGkup7owPiZ7BM5Rha1DedPQAq2i49DC94nRi+FM1/iMGcMH31rf4wbf'
    b'Vr/xW1jaLMSVtkYUs2ZuW0wzrhcNZasE1RtrM5rac1+dXoYB8+kFpmhUyXCJkKjFT0F1rbLt4YjUz/DgNMOft3bRdS6a3sQbDx+q'
    b'YvDKqB8MHcoCQN9ip70g97b7Jh5qHEgahtrU0Pa0VP1hc0jt2McZfjkZfSAJCUvcJHlxTGnem7Mn0Kio1zaGaWOmGpnSdnnBV9eh'
    b'hc6jhaR4EzPvJw89hg59p5f17gk+FO/fRsnjfFedmxGKvgy1JaY8GX4wtT4jlKHOPyImLrxz+4HqJQ5lIRzcfs/r3rLmUBeSkGgy'
    b'7LTci6AqCNtl4cD6i1iyS5p+k9awCUo7oD24BzrQ3FPp3jCQYQQdv01NxgiElPc09D4nsV9FCH59n65+NMq70sx7Wb+nDY4S7Cq7'
    b'XGkMOz7sd7s81cdQ53wSDj6y63e2OdQNhIRebmHgEXHEz6GvvTZsqGI35Tf4bwNSiv23JjJ1gPIkJ5lbqqNRPVUDU3rEpdC5jSTR'
    b'Eynt/ir7SGTMhN4dcTyeph04KaB0vgPf7ePU2+v3fgvuthHQE6xxpMV++1UHu27jrJT2vDjUj4DQveKpS5hD6kidGtvvZc1hWNAL'
    b'Zgr0sCVx8llHWKzvR52nPtX1ZY9Hi+Xioq6ebGpIb6WhSPO1de4J3xtenEtcP2owAiX7U/QBvbfkv3BKzNbs0bjJ3y62t9NxlQUE'
    b'q3m7fkvliQAt/mZXXRbtYa2oa/lm6Psn7YN6kubA989TmcMGDK0XTdjwYnEXJEbdxTln6wlqeMxNH0lDGNffdnMezonwxEQ4Ndge'
    b'3CMdoMEiREij5xOlVYENQw79J4hNy6hE8xV6H0wnsoBpp46xOQzvUP9v+RvhF1MMHxAYSmMTZwTyYrUDtE1sC+SdYVtoBdWHH0TS'
    b'Go7qej339P72zISkb52mMnHKy05Qs4BYBq6PyBLtLUk48CGswjHmb8vYnYBwgaFV/oZ7I+IAvNxqIxTyOU872wNChsYa96Ljbhq2'
    b'77Whweo/fv6nVa4nh5tJg94B2uFT+CToeJZ35dmh49bQbuM339lMR5yPYmcp/d/jGakYHuq4xZoA2x60DLhCutpS4T6vvDt0/bd1'
    b'7FlroP3oG+5q0SaJizqWu8yPPfTimctmDQUfIqlyfQUJTaCsKAUcvdmsztpWcYlGoHzNU2NsyxZTZwgREpyfPRRTwy4Hz0W1pee7'
    b'nsa5qhMHH4TGfFBHQ+C7540AsdYQ4juKdojQ0MJuQy9v5kN9Dz8HHSN+iN4bBkE0OrwSF8H8On5oIXGgWUhY62hehNdXWDfXlXwc'
    b'yquSt3TaaStjFqCPwKY5ly2tyzMcfW8UTINRHZumNYpGDYFG6kas8e1M7cENI2wPTlvptCs+borMgn6vca8XXpw0Jv0+g5pLXfq9'
    b'ePoexCR92FhGFWZehCAUvbWO7/ldYDh+tpmhgc6hZSAACAewUcdzLrPb59jUmf+hpekYsUac5zjfjrr1e60o7V9BbNK+e3jVyVDo'
    b'goVD8tVB6Hc1dGfMEvSRcKeOHbRKH4neZEepd6gFqnMLDU4NLWY/EhAWSjvoHoteLdL0m/EnWg69IQ1nD+cQBsp/wkIj7Bj6/YD/'
    b's5BokYTdI27wbPI64zkc2XtkgfpeYsgN+k7LeSd6FmwEeKkWGpoZjWc9EoXbQOdf94zDFtdzyv8PqY63/P6O6dop+nSstSEP3w1G'
    b'RjBYaBAIpj9NbXqmikhkLAOnrqTB9hwTImMWoI+yBAbVkY+EcEhjQHqOvhZ6tYKusauVgNA1XvH1MF6G7UFpTJl9iiDQb9Z/ICCO'
    b'ck5pBAohPz1Y6kXXuFfbzX8Ehn5Thl6zoZfz0IU4BAdhFCfPKhAAura0rZnein7ekzAs78tMTIyO0Az0+wDpvDf/T9oBWuC0n8A0'
    b'Ey7lGvFf4FmVViyuszayz50D6byvj0WF8RghpP8s2GMmgaHLUV13RbneXqDyGKn38WwWSKmtnSzuPWP0oA9E4JdN/mhQIdXVIGoJ'
    b'RKu61rlXx1X2GQ8L2Jcxbe1eqJb6vcGMQdwAlrIzdj7tc1tshJueq59mBnY+R/hENC39xwsPp62LzXPxSlvjumnwbVVkmEP1PS96'
    b'Sfdbi2uv6mJGAV8BhBtMdxhh5tNJsF2ysMPrldkIhkosk07CcLXvv9hKDgOln38r96xzrHHBGNmwtb7StpftPHwDGzeDYc2soamV'
    b'oTTaB++q7xDyfHPVkbTVT0ptjSjt8y/69DhCHys287VwKKac+IjNjNYrVMdiNd4THkpQJ046nyZjWDJK6Xe5R0yxCFA/SaMHYhhB'
    b'bxcqruokgAjnsZ+ksP0YMUm7VL5v95rnzQgt1VmGH6qHcfo1GrOFGsOvfeW6EFzOB8Oz4jERzNkwhQvEICuU/qmFIT01dAvGiQzT'
    b'gm6fhQOGu5baja75HX8XDIUxzasjgpZ3GsPE9I6VlxWWBVPTSyud6/LuC+Go36+Jrpt5r5PPpwYG2obq3CAqjOJ+/wjwNa20qIwR'
    b'hhosnosxLZYEhAUGDDrQGJFGrzrwlUhLhlO043JjxUDGOcbUYYXXb5jhAu7BLndAybbkx/Jh0oo9RPU7eQl+VGZq/U/GTY2hWzdM'
    b'nVuPUPB1cBjCFnIDptO9HmwSZBGbk/yJ3Ls3bItowZRCpG3RO37U7xnGjmfXEeGHkRZGnyFgEsgvQkjeRFiQhrAirfSd1nOO9ChU'
    b'gs6l2aJiqhMonff+Ec+gYy2GQl0DGxfvsFVbavuMGSMON7hNIoxhfNBkwOS4swZt4l414CdVd8NUKNC5CLWvxlUMbZTGVB5aw3kR'
    b'DFT4ROh3suIXTMn96T8CotAg9Jv9RAjfT96WjROm0rmIFK5jsSJV6dg9rtC40xby+g+jMkzBVrJS9JLXpKCFNRjwLAyok+hKLcPv'
    b'6VzSAhCGbYc+QOd3m5GLe2SoEO9BQtRJLaF7eYZvqvtl3UXDvfg+uf+O1+8Glb9LdYVvjAUCz5WExO5B20/GiEAfk16l2DQY8u8z'
    b'wSg1TyGq3uTf0DA0UGPG2zP5QxS2Ax3xpkQQ3FSDLOwEnBfBaDB1qOr6vdbq+wwnrQRdZ2PKo78N423OWXUPQ6jqRXWmJ//7brMi'
    b'yoNNBOGKXaGl9V/pz/n5jictpR10LystINJCK9KeTVpPp/IIBeWNRVlJ2NUJfQeMrK20hkvct7NlTArcGzPvHr2AKGkT/N/TSgvo'
    b'F2pAGPGouzDAAf3fwPjYY+RYNwD0m16XNLZxK3YWM/NiBAxbhSgECQ1W12jpCgxTKc8pX2OGmzE9r8ufIACr60RAEFmro1U/3Y81'
    b'nZOq4yWGHT4d4NnNUF01CL1zbAk8W2FL4ChCeCLECxuC/qM5oRUUa1n0LNhDiA/S96reZvg6zHgkrSHZsCAiYNfWTjJGEPrINDL8'
    b'Cmb0DCLmtQdSSwE9MZqA6m1eebjGPWbD5jz6v8G9esN+CPpP8F2CmSYB8ZrL0/u3tMRbEGI4w0g3ozGbKTHwxTBBxyQgML6J3+//'
    b'CnUgDFykAR5+hDu63x/Dpc3pWfXcqPdc/0o3ZlIeZhUiapjKFVPRSttiDQg7xzN6B9h3kmPTXmdLwnDg7wX8zVhkhXAq2oaegSM2'
    b'lWIGJmPCoQ+N8Q9t4qaFQ9Iqomd1j9T3VFg7qN6X6X3N9Gm6LwkBmKQ5fgGu2zjzMOePloFRjPB4bYOYqGEzxQizw7gzdi9XWXwz'
    b'OI/HZhIQsfZBR8rAIAjLttsP6hz3wizHVQSWhVvslu46I5y7nuslF2kLbA5pKthJUb/vJ3rvkjBCm6p9xyndJ7aZQ74GVLY17Ncx'
    b'b+g8H6GGwSrLYE43hhh2KA2D3UEajrPWAtUNMzIVV8yi6BppDQFq9gyGVhoL0HAA2t88NGkF1ZfcvU+1GsMjhDivfIzf70RTUF4E'
    b'D2W4DtOqaCwz/AiagdagfGyDf83DjvWk67jdvf3+yNgByvOin6s8e1MMM0SndM9v+T3V2oOrPmwqdBRoW9xDrKPwb2I3vJynL+c5'
    b'zCA08ktJm1DDSA5WqMo0oKHFcFDd9MYwZoO9IkHpu83wMAvM29E12IxE3tAQnFxA55NhMJjXz8/K1b/38APtiqnKyqq78q63gAg3'
    b'aTE004Lcw6etDIhK1zi/EAYMnXAg410Xz6b7wY7zVKtnGBSql2fEpyG+eXq/FgzXpdW8nWcoMhqghrFUjZKxbjGlRcPx7yuowvo/'
    b'DFWTYQSGsRnaA1B6TAXSy9KTOpn0+xku6GfDUEjpMDcaQDHzUYbS97h3T719+CMgIHTsKy6FyoWRVXWcSDMh+r/TQ4/whNQ5Fp+R'
    b'DwNgsasZWo7O4SJ/VvkGiv/YDbrGvdwL10cYWDAkhye0R/bQyBGfMtpDjYRGjL9CMctBQ3Ijuoyg0HHWokLRoN2QUbljhajuhbUF'
    b'2AkwdjYsOVcahr/TFigNTkQuR2/NECqGT/odAkL0MQbKyNgZDQKJEHoqmxawFdG1lIbH6UHug3M8A4TQ8PO8FhUINqwurnu6OQFB'
    b'mQSDqNAY0m/dJ3anl4Z1/YwJA+qvGs+LNBwakIVDg0Yh2qnzQ+9tdJ27dB12lS78I/Q/Fnp5qDDDKxQnI6v8TAGympIITfr54Akb'
    b'BA8rW/Lu7ElAUI/yblFdOFURu2Jvekc617DeRecQVsTswNDKtCdLudHSGDoU07nDggUiQ4lwu0+CwUcI2wszQ7UPYzLmAWg4atAv'
    b'w1glQRGWdf+mN96v88/OZiNDgIkZiW2wspVzk+4Jpj9a6q3pOVOkLDSRQgPS7yQgblYUEMupF0IIeRiBRrKxHdOTzvtRvlmYJvzu'
    b'Qt0LQX8QRAjyBo3BxDtYXVFjysjoDPU+hKNbrkaX4jekBpd8KBiO4HW3alSMW1bbt4tgfgQZBs4Doobhkf4jIJhB+bQKw1BehB3h'
    b'kGgfgkHHOV+PoHvgOfBx4b6ulzUGUfpmaAz4uuT4kBn1Qw0LlZlGiMocMx0tGiG99XYxDka5OXes0T3AOMwUtGQKtBHdK0url7XT'
    b'AEYVvndmbRhGhC8Hml36JqXvg4/GKlEtTlUZGR2hhoZzE2N7euRrHm6E/wQN0loFMwloFfRY6nXzfHpd0PtlIyXsH/iI4ETW8P79'
    b'PfAWPaa0l5W/r8AwGRkDQ0MPPBNRuVHTG3owfltY0IiJ/rRSadmXvw/o/RExjG32iFURQYMtCMJvhd/+zw5Zu0TS4LJQzhgRuAHT'
    b'qzH8SJ550YBTY7bgwBZAz7daacSczBb0FsA/Qu/nPglgFmShqbETdgiCJIBLQgIfjpOidcozr7cPyBhxMI5XI2UakjgUGMWSITMa'
    b'dmrUbth4DzIMQQN5zgbO2teAjAv0DmJ7PQkFfBYQtDEL4XdVvD/eJ0elobXtoIyOeSFVxniBsa8aLrEocNdGWIRh0w2+PB8PMROC'
    b'8xNOWkRSepbesNV6ikkA6r/eBbYEjLlrRaEliCKkG+/I7ycMwCWhgBGY8HgYi1t6n2ZkjB1ozKIkLJiHT7ENC0bgCCNAPg8zECqO'
    b'WZGV6llZ47Bk7MbW03Eq2eMDe82yh6d3r2KYxRTsDYRBEgCJlJ4IwYng2Kt3gA2i41qUjIyxhxo5U4+4dDM9V6jSuCVzbMMoZWY5'
    b'LmbBEeh1FkPpN45B3xCTSWOZG+HBdbGn6B5wa35M98PUKV6U7AeCkAtvTVHDM5WfledPQy+VZ5VtDL1EWVPImJ9Q48e3goVXBCuB'
    b'mZizvyIGCYNc6lmVFo5Z/CatpIIjNLBloG3gzkzPzE5Tm0XrVC9Gvud0fEJlWK3JYi5WM6LR3I1zFMRvEcvRI83/IfItMePrtsK+'
    b'Qn1sdrtG/zeKEFYMjYjXwH3Epji+vwYbAs/V4hm4f4Zge3QeTenRbLzNyGgBMckiMc0DYhTUaXpQel8CuRRTeWWGaybOwXz0xhD5'
    b'KCvCLwOPSrQVZlKoE6aEGPIQ/4BeGyGT0iF6fvLD9DAy9RRMzjUSsyt9xv2QBqX7QkDoP0KEDY0wMIZA0Lnsq5CR0SuYFWF2Q0z0'
    b'mAgtA6FBbw0jEwoNhi18LjoJj2YiXxVqVbZMKR/Xh5zGcAJhxH0i5NCOXtMzPKE890yq8TUjYyTAMEDCgNWKTyE41BO/ARPqSGwF'
    b'hin00qnHh1ljiCIKIZIESTp2opTfjI8GgAGVeqkfIcXQ4oiuvUv3QuwHtIJnRKz8HNoy7oyMjF4hZqR3RmVH8xBjPyKGfVLE1nvY'
    b'DdaKcP/GQLqFGYVOpDz4cxBxa63qQhC9pN8IpQjKy3X0f1H2WszIyMjIyMjIyABTU/8/bwsWV95z5JMAAAAASUVORK5CYIJQSwME'
    b'FAAAAAgAAAAhXIjN9nAVCgAAlCAAAA4AAABldmFsdWF0aW9uLmNzc51aW2/rOA5+H2D+gzFFgXYn7vh+C85g9ncMzoNsyYm2vgS2'
    b'08sG+e9LSpZtyU7a2ZceW5FEiiI/fqTPA3sj1ZkMvG3s9o11b5y9W5eadAfeZI7lWG50+rj++ssLe7P7I6sq65K3HWVd5p4+rL6t'
    b'OLUevNRPA7aXP9gdofzcZ65z+tjnpHg9dO25oVnFG0Y6+4A/s2Z4cj2HssPuwXXc0It2D07qlG5uhf4jPBPXddnzvmirtsseWFmG'
    b'ZblH/cqqfc+OnFLWjFoV7bHtButCeX+qyGdWVuxjTyp+aGw+sLrPCpDGuv1/zv3Ay0+YD6/NkPUnUjA7Z8M7Y83+QE5CY8tDtXEP'
    b'+72DMfyzPxFKeXPI3AAmFBWpT09olp334r6973xY8bw86YNTuL7nKHvk7TC0tWavwHeDQNf/6FmXElSze/5flo1CEhDivkQhSPFA'
    b'9vNVX5CPS0pS8+ozeyPdk23XbdM+78X4O+OH45BFjrOv2ABGsPHQeBL7xQlCVmsq2LwpW8OOhiE2zIqG8+Fo4rrnA7gwpq4vj4uA'
    b'JldTEujS/I5/rMtoYLti5TA6jrSdHJgtB37mh2S1Fb7nhFqXUWJZFk7KxtOBBFb188EOHad7/GPDOWBkYLBXda6bPqt5U5OPJy8C'
    b'FXYvcVh2z9Y45oiLgIFx15oMxXEn9gevbLuaNAWDyOGN/c7pcMycyW22PWa5DwTV7D4YIKSaAwWCjp96ZpHBSh6tIIT4iKIgSGM3'
    b'3w0dacCEHcyzIufxeb++Pco7VmB8Z/KUmtyjvzrC0d9wxFg4YuCjI/ro7hjN9lH6F/zwz/ytY/25GqbbYrQMILyVuUAW4I6zvxnQ'
    b'OekZyhe+JxVE26JlMUJH578VFDDACfzbnGvW8SIbSH6uAJjgvTeO5en69kPXNoe1dYIQpIcvAchPnEn+aIww3DJGwmoVHUWcJ3D6'
    b'gX3ApkdCAd8Qdz2IfeuBBElclr6hSL5bvAhkrkh/XCvmoVnwzlBDQy3HuS53nC4jTVhUetdtAeOcyI3dhC7m2OeGD0v5bjiHP/Fz'
    b'v4jGE7APuFPeaHPhzgzDR5NxIuqzcP8OaGDnHSOv2StjJ5tU1bifGASbNSpp2UN7ysh5aJU/iQHPgyymzy/5oSAnDAxNGW+heJQn'
    b'BTVdexSMJ+6nTJkInxWLNbdFD8XjqZMpNUZ7wZTM3S8xQ8+h3pR7K3ZgDQBcxXvQdPisWNa0EAIqU0/RM8fNHZzr2ImR4cnbzeAG'
    b'yPYs1I0QzBMdzBdGycuCMkfXquJfp99x6+Vhr4st8un+BOSLC1Tw4LGijL8O3lEn2i7IAG+EY+VVW7zupdh0vo50TjSzwSVq9seO'
    b'N6+ZOijkcB2kV2zGCQWbKULilCX4gsDpOGZBGVph+ChTNwa5ts0DKRJSBuJHXpMD038Nk6JkoUJs3vd6ohC3KPKmoY0dJEIbL/H9'
    b'ILYwm6lnH5/9MnSiVHsO55SkJbQbiVhSmA3WQ1Skw9VUGNIE3fKOf0xofp+gjd4xkqlkCgwppm4pW6R4DA3lDnJo5RJTeOKVq+DB'
    b'Z11QPLmIdvrCL0LX8J1Q57sPTu4GnmeokZ9h20a7RhHHowwTAPyFckg+NVoVFSFNzTDVgdQPN+X/jWFknwC8e0Z/DN2Z/dT8zgv9'
    b'JKBzAJaYoTQcDFVknCqMNxlaruM8qgPA2ooAbcnUw17eFCjRnoes5B+MfjumhZBhpFvimU6kEe0+knLMwy8J0gAP851IqcLVMnRf'
    b'fS/QoAMoLY68okp/z3u8LqaA61oY9lB2DLwASib3kp6xSBJxkS9vwVXYOTMAXTTuq7iE8kqJUAZ/Niw+3YfDSElMTfuaYHV2c0Nn'
    b'5Ryhyh6eyF7BFFPkg/dGxN4PThQjy6cl3VKMIgIbsdvVEACJF6ZTuh4nzKlPnrH7fej+/NeER5jUF3u4FGrQXLEkTHUVyVllHELV'
    b'KhjU9w+0CVA6MuAFvR9hiuB1mI5FiXSDQc4qjUUbUgkRzlsmYzEWvFdjpayVDE9TYFAUhKYKEzuIZesyahHdr8OH1upwnlZLBOmL'
    b'rDNikjrGW+jg23K2GHneTUlhlVK3K3epJjd9VhlPgMkClKKSJozObv83JQOxRxP9KEnVs38DbtQ/LW3z5RaMkjgR0dgdfLvkktxO'
    b'6LIenGFGcgjF+GV5+HbcuWMp91fNoGp7mtmN6zn4k0WA3Ijh8VgxNhieL2tZpptsqbOAjnWNFogaLQGlhIjrlyLQn25LQThZC/GE'
    b'EHHyCIUsjk4+xqMHiTziNnBruO2PfHgDlBUmp49GHFyMpgRGtUQv04RGrGzF00VHyBWomrYWDF71w1gFlTWj9iv7/D4BvhG/SZFA'
    b'Ml8DyoasLMsZEDSG9ZgEr99+G8ltPJPb2KAjNILCzgzONNWJ1P+dyQ3YC7+d2qXY0UXGl0Vyx8IKC6hFLhdoZazeyuZu8mhSgL3W'
    b'aDJI5JcZ/14Gc8NkYgRpnhbFPUaADZLbJe3CCG3PReemY1C+8Tc2lcUh9Zgv027oOaon6SIspdiHwPr7+Q/gf1p2ueldo8gvcmwB'
    b'OZZoK0RZAtS7WpmsBqCvJn1pARkt2moKTT0huY1McXo+UGbN01wnWmtG418XW33BsBaA9pLGymbfuaf9otOgYIXbXfsu7PHKm7kR'
    b'mVColxMjhoX9xPx7FWUq2+MkSXxG3UQ9OdEzOOKHahXxpmeDJQkckICUAG1YS+PflRbGQPaxsTg+3ZMWIaAQQ5rwW71tr1k0cG4a'
    b'w7y63fa0Ke3XbABM+UHZIGb8nOTSsPDumOFLOfybctIITqhI55FVJ60HFc7NBSOQvAgq8ehGfwXQI6eO1ryKRx8TIvpzDUIg3xTn'
    b'rocFp5aL9CIxDxK5YrTzElp9q/l9rykkas9oqo5Vj3Yp40/K3zb4drJUng7LDnkY3K5xaDC1IeVKOn+V2uIcrmvQLTmcRK6iIjca'
    b'9tO3nWhUVHXaUHmkKCrjr0Qm0UxzjE8MAmuui/b+9789SKtb2ptGJ/qBdMNerrJFA0NRH9XSB91RgpySuX/Y7rKdq/8olQF/z6Sx'
    b'p/7sjVm+0UXV5nmL3f4IlK9gL8/SPXqmWrdaTc6t2JGfzrbuA7AF7+PXX6zJGBsXMql+0RQKBRewNhpXayp3vdl30ppK4/EjESqp'
    b'0WVahetWlwnS7VaXaSV/o6m0KM++21tKVyBk0N5tsVu9JJUAwjIqi73RWYoDoky9uP4JbnHm6UcB04f+51yywJZm8BpLcNq4QqzG'
    b'JauW4HzDt3pAyeN1OUdRwo1SQhE1szxYcxC9r6PUWHzB3NpixNUNH14grgJFvMBlQ32GLylwDhi4qZJ1PcABPRdQUNStoJhNa8tf'
    b'GFhWopr22Ws3ffS4kIbX4n8MZJg4z10JfNJ68YLeYqRnNhQFFvbLr39BrVJ2pAZXmSdeyq6tLy1SwOEzwwbl0E6v7hUj+39QSwME'
    b'FAAAAAgAAAAhXFJjPF6kDgAAYCoAAA0AAABldmFsdWF0aW9uLmpzpVpfb9zGEX8v0O+wIeCCzFG0FCMvUmghcewkgCMHdtAX4VDw'
    b'yD2JNY+8kjzJqiNAdZXAiR04bqNaBiTXBmzELQxUiR3bQdI+5KP0Ucf7Dp3Z/+RRjoAaQXTcndmZnX/7myVt2yH+aXL1178ixBoV'
    b'lBRlHoeltYADYZYWJQmDkq5keUwL4pNlHCdk2epl5arlEmuy8/jwx11y+N1W9XzP6rpyvqRXSjb/6ZfVFw8nX7wcf3NzmioeBCsU'
    b'yar9Z+N/vay+2WolG8RFgVTjfz4e3/6KAKUkQYquoWxEizCPh2UMT6DuVb5CREsaljSaB0E3Hlb398j4+fXx3z+v9rflr72fxg9g'
    b'+Jt7k3s3SXV91xLCUXQ7Y/W325O/XJeMn/21+mHPZAySIB8UmlGQ3/lKLAG7/Pf46bPxo5/I+NpLkzOnYZAkTZGkenhbWGayA4M/'
    b'bFd7jyXLEHjiAjYNXLUNVbvXq5cPkAFWAvlslfq69ZX6cyj4/s74YGt8a7u6u0Wqe08mu0hS7e+S6sHB5O7Xk1ufH764r3YahqM8'
    b'CDcY43b13TNTlrCoEIIMm8xd/VEaopcITeiApqVdBisuCYvCRU+WMOJI73HPxiUdgEejLBwhvRfmFALzrOZ2Fjh53Cc2rOMwDi9M'
    b'gqJYCgYUeGHUpOFiyGu+T0ZpRPtxSiPBhdF7Rsz7UqEF6Z5ylKeMjo1s1rYzpHkItBDW9lqQjKjahWBbGg16NPfi4lycwhKSaJHY'
    b'c7Oz5HXCn70yOxdfoZE955AOsU5YBIz7362vrRaJxWgwCPL4j9TOs/WiYbWVPBsNWSZgws7PugS3hn9Z6uEPjPD52U2xu36WM9MA'
    b'LyxHsj6prcpNB0NemY/KVWO8JhEEIk2B+8Ifa/CDlwzcCKsNDvzSc7wQ4CTLdelL/Me3sMz+dDsdNbPJf2ya2wUvQqLjfi/0fg+/'
    b'PGbOwuZrOF5Oo1FIbRts5qaOfxr+dlJ31qm79iond+Vymy1WH9CgGOWwdDl0+0NXULorWRY1fdBPMW6FZjOkHC7UZufepWmGof0G'
    b'uL8cgr/77H9pQym5b13MQLSqT/3UVSUH9FFFBBY8KYW7cgmjXLB5W4h1XJb/UqVFqdJJNTRPloIltY7OfL4C2z1sEVbCVeWexYQj'
    b'HNZizTBbzfLyPGSgXWZlkCh7FsMkLs8HPZo0jLpKg4jmvqweFn+2XIuuzfDVVBBxhjIuE2rQvwG08N/hwd1qH4rcjb3JnV1ZuBQr'
    b'Y/KC4ZCmka14e4yVKQoWgyX2GrLitJ9pUUNTqxmcU+T4MLV8MQxSJsHYvEumpy1+pBCrw402I4zmdLhKyk1NVlCmF0TwQ5wAVkdw'
    b'MkZiWx2jiompk3y7HcuxHKk9t7nUn9nKxR010omTteVQUIarHwUpTUSCSrc3fD1EEm3PgjJ2vhG2RsP8KDBOVwxnnxIGkyjj8ADP'
    b'tQfoeX2ga6hya5vN7uyOr+0uNn2Ller9uCx8rrOHZa0jfrPJGjmUiFFSalWieI0rzicsbSt8nI6FMs/SFWOrMyk7QCzXkN4SHUBe'
    b'wMkHEM062RYJPU7D9FVLqq21L8hVnBnBucUSZ09HAt8rvTJMgjRA5/hqLSl60QB5BIHcly/hmVQH/+H5Z0ISq6PYeUgiklDuEdzo'
    b'JatjOgFJEU9JlPTYs6T0+eNLx/FZWKm686Ta3iOHT78f37or1hQ4BqPl8Ol2de1gsnMfoRup7nxW7d/0rJo9gjSFpGHmaBYDZqoY'
    b'DGvYrG7MfrwC54tm5M8iewH7XI6y9VSFD5+dCh8YDoOhyBZMgIaZzbxHeCd2efjdweHTn5ruRccXLZHMxpUm7MkraPl2Ca1EbwQY'
    b'xwJ4EsysxlFEUQ9ADrSRVAldAb312qOEL83H9S41OFkOk8JNsDZ2EaToJsWAJEBuJxRS1p9diN8SOAL4ugtxp9MCXVB1rUOsd0fg'
    b'r9UBThOX4ITHTxWmR2OqkM7AB823KX+IjcORp0UmKNMAPzg75VOhV5QZarnTp0PCzw2tVOP4MszRqSczEe6QklELObfZFm5suy5n'
    b'koSsZksCUZBdXkFcnRcuX6hxYDBefV5wSw0odqaI5Gt9qERD+jRT3SPvG/mU7hhhmOMkfYBWuw95M2a0nBw/IY1sfxirQk44I7sk'
    b'NtOfg6Fzc1yAwEWcaHJ3hxE1e9VBFtFEbuhqVM5bkHe46LXd8ZNnlpv3563xvb3xlw8nt56M71/n1c9yB8lw3vrw/EeWG6bpvHVm'
    b'acnimApjfZD14oR+yIz1noDiVpiNUkhRRRRmgyHkZJGlH4IOjGI1yFnXX28twEvFuSy/OErtfJSqlME1NNTGpmLI//bZX+nNUcq7'
    b'BA8S8WwQrto2e3RjfefAQBB0FLKbkMsCzodFOz5vl1C4B6aPluOus6BziCYFBZntZCJgG7F1BG7XuiY0XSlXFZaSYVhv8pKsfJ+h'
    b'GrsBVZgddUKXQS8RNRt5dNVDsrYiybIWA5YfcU+3SS2qx4/uQ2EmzbiF6PTI4cGfoNv+fHxzizXqz3fwZJs9MX6+Ndk+INBdnqju'
    b'fTq+cX1846HXAph8rhNvqz/G3dmOF6cFzcuL2bpdZ1hfNfAtXgRZSmdYGqe9IsyG1IfQS6wFJkAWA5g06rks5zy9XeP+htX15WWr'
    b'aQDEHvyYOlk/uFnqtZgGs1A+ah5OaHW7xkEgOoXV5t6cBQgMc0OSAYaPRGyQqGxPZnEe8Jpimfs06i6XX0DloS3nbHAlxmOWzx//'
    b'hDXNXMbhZWZWaxbI3sT/YWBYYAS+6pG9CHIamuqNMz5nwfQwZHL9uKiF1jtZtAHhJPKRTR2ZZBeBAS8JXHKZbrgEgCrNgzLLsTWH'
    b'djRO8aGRgmXk47UCD90zNElsgLM5Hje+4j9psMtWL/KioAzArB5dQ7k+iKwFvUBSbVgeyEXqqjzhxEf0jkZ/xTRz2k5wpW0HMHzH'
    b'0LjTBr5LOHAut+jGxqEF6AV5HdvoJhcpjh9PsJBXlBsQLOtxBLliG5otst28DjE1Pwu94glrgS8urACsjja3GBSWchlle71lJ+XH'
    b'WEvtgqYFO5B4t3LROJUE6IYoO6JXBKtDKgyCNGziz+ZtgrYeCp0R+EUx1RvfqTZT3ik8ODj89hkW4zexh+HlETuIw++/sqYdji0b'
    b'jCGYmYHQgxHEHfeekGr7/uTP++zSV1TYuvLFegyNYav6UVxAe7GhFJekDW/nGTulGCRkFaadrOWEAuW+HX/xSOyKjA/+Ud3Ybxh3'
    b'LabreJkKUgofCjrHGmCmFy/H93YnX3P8JI9KvuDkNkC1rjcIhra9jLnPob7jn24U657eNShZZib4XSA9r9zAoi2mcEAn+bvcOEae'
    b'Q3B7QRSdXYP1zsdFSVM44a0wgdpnuTYKryMnxlpspKFYCsrapq6Ryooy+kEhUfV6TXSiEWFbh8WjkM0q27KnX/BjG03NiWBmvPnC'
    b'Jpb7EdpjNH2jtAQ97jgOI9X5i9F9fZd5DytgwTD49vjRrlym5sEUkO6xHYjEv+Q/Bm+P7z2GOafgMeMn6EN0aN2B3HzH8J4GzGod'
    b'DSqwIE1pPaWHPlnB2Aow9/zTvTb/Acjlnc0lGE9X7Gmz+NMiHKdxLBu7nsawJsZtRoMJTwyIy3+qCo9Prwq+tqtX9n7s5hYWO33f'
    b'U23LO5+fXxi3OPgmUNzk7NbrUBu85eocD95i9L0K3+L80QCXx67IUt216i7IKGguidOIXqk3RO0wlBG+dWqR3yVDJs6g6HmFP/BJ'
    b'Fj4DpplqwiO/sDBfk6I23aPwW90uPYBudUMKMFeHSWkUR1gP/GWph3wfvA6bAGx28b1Tv7t0dunShYseNF5gmTgpsX3zT8ORg5fe'
    b'EL7qoOcjv/lN7sWDIURRXpsUY46rhrqulireLxtif/vBpQ8uLB0tVqIKPuAolNHli3anO5fLsDj2j4Urj29xIyXNMN1gYE1DNpDH'
    b'DbOo35ODR1WM60ZDywNJ7K0cCGy5wipzH51kRrbL23i/2cwb91VlbtQPrAgJU69jzVgd7IwZ/lpoygqg5q1RXxEwv3ALTHGABPUm'
    b'trl1rBwzANl5LMfsp8Ea920uyVGrYHXHUm+boKn20lDcrmE2+PqeZVnp2v3kk6M3NtUA4uU7UtZE6NxiCuPjkbUOPd6xJAS0Omy4'
    b'I/a1aJGfX5Aa2ANTmPdx7Y2mgo1oTy7DRJW6D+VFAZrYfDrD9a5Zv5Wti3uAEjI7BovNdluqJP4T5EbgfAQjxwgeyajjwQyOFkKl'
    b'M1BlKV3CEws7Emd6D+LWhse6J+8GO/yR3wY2BWCHKSS56tavzu/WLoOO4u0HSUHfxqtFyc/vGX/hbon/O/Kc6LotB4QRqhFar97r'
    b'ssPBF8eFy78o4Bbhpd5cBdow7QfG+MrzpclrVA22gRoa01pmoxKqtFif6cNb2Hkgx0LQn7MW7fYvIzi5+h7ilDPPvoNw5qc+tGjq'
    b'ZnzD4XMFDAoD5bV/R1AGcWJCcT7A822VJkNVCsTMdHqyzzI2xHsXhofJeO9HMn767PDlQbOHi4z3m1FidufmSaNgA54ARshMnTC9'
    b'JJu+DDCqF5ufUjkqzTcHejhqXlnxQIItROqKn63YfEtgwmLVIjV1LVaz9TMMcjaaKwgMdS3NGcxO8v/CyLL18xsyHfMyjtVBfgfi'
    b'v6a0XBDAVkwY47xdmBqfgty6WWyNoAjwG+sZjJcnNHdlN+kyvVwmzGWquGIBdaeG3C2v23NYDeDOVfygx52+RzE+N9hsfmyRFaWv'
    b'vrxaoaX47OqdjQ/YGQz5x17nzGRrNEcn6Q8c+sR+Ddkd0TzVov5q/bX/pt/4lql+zQFpl7Q0x2y8gfjZG6S2TppPKGr+KC199PcI'
    b'7qtvoNT1Cqqi7rX0Ny24GVH8275scbkazaYlGV6Ahfx3Mujqg9RGK3p/GNF84xJDPFAXLE9Uo2XAIWnX+DIDaXMKYRbSM6txEoHv'
    b'baad6RgpwiGvWttyPFzdxyNXR5WG1GeV+/2rPMTwbdSmw+L7f1BLAwQUAAAACAAAACFc7u4fzWEKAACSHwAACAAAAGZsb3cuY3Nz'
    b'lVnZbus4En3PVxAdBEgAyyOR2o0BBujPGPQDJZG2JrJkSHKWNvzvU0WKErU49/ZLonAt1nLqVOX53BSicmTVfJJbUXaXin+nWdXk'
    b'74fPsuhPqee6L4e8qZo2fRaF9GV+kE3dO5Kfy+o7LeuTaMv+/vRsHbSXlXPhtajI7dJ0ZV82ddqKivflhziUXYNfMKS/xKH5EC3u'
    b'S09lUYj6cObtsaxT95A1bSHa1Lt8EVhaFuSZhsz3o2HCaXlRXrvUCy5fh4zn78e2udZFisO8co74W9T9q6iq8tIJwnviRy/E9192'
    b'z57r+ZQTd9e3vO4uvIWFhCUvb7sfdse4m8FuN/IS6i13+7C7KmvB22m357mFOMKOzM09uA83h27m+SRQ35FbeBFBJb8dLrwoyvqY'
    b'5hU/X1696PK1o3v68blj/uXrjQzDgRqOAhj3KY6r588sdH9CC+T8ssPflTiKuujUd1lfrr36aq69+ezKQujps+i5+sibVjjKopNX'
    b'yEp8HXhVHmun7MW5S3N4oGjXpoeLye1/164v5TecBIvqPgUt5cLJRP8pwMRHfgHPArmNrYlLrGd7+xieR+ETtLL0oO0LT5TcRscZ'
    b'tCGpDKTU/tqVfwuj2VBdEaAKKcM71IpPUR5PfRpS91CJHl7moMxoEGfv+oE4H9C4zkkv8/ZMqxl1Rm7DjTzPsjy3bvTARIt9gZ7+'
    b'4G3J4Xd9PUME5WnPs2sFrgN/dxsCeCDAdGGaZkKCjfBird8//rBD4DkKcyHZEMPoIMP1KlSaL6c78QIiDvUeQ3g9B2GWF/kysDD2'
    b'tVKdVm2HtVoI5TO/svLSHpnH/SJe2wMcYbeP0eTeyhxBsDKHrQwtB8zUacW73slPZVWM5kiSPCtCg2TJy2pPyiWcPNPiHASH1/fN'
    b'JQWvGU6i/qRQb449+bVFMPgT7z80KHD/ne5DfTGgwuVEbsNO/XjKVECrMPf8Bw6Pm2tQatO+W5DKM0DFKwBoWXeiBzVbiG2kw+8R'
    b'Xz/KrswqATeUGLmO+ABRu7Ru6vkdEPlZWYkp9KcVSl9HlS1kWcE36OnaviIQ6QUKYToLYrotiVGfiO9935zhw9xzbMvigD8cfu0b'
    b'p20+wQlluzSgvoPcKiHh2ffZXdpPXWuhJctWPkIo0qZAWNhHaAnPQ0OcwfD6ZnfAvU5UcoC9Qy++ekcNpyjHIsjpGqWMCENWc223'
    b'sfLICOUcoFwuIhJ9EFysgwWDEVWwmDQ8phBYRyCUyPB7ikR80yCkv8ACbeRtqdMTOtHuwaRs8mvnDN4FD5zetUyHic6GHqWcRUVh'
    b'vnz/7QBn4Wo72/ssiuPQzDiNlOjn1GCQsi6YVL95hVDf56yB9KUtOASbTp4hIj+L0cbzWFxNY85Tipm7KHwBzNlZ0Fgtd3kwWs1+'
    b'S8gCL04W5gQO8JvEhcYvhFJgDJRT16egOM9jlJKQAnGwjKiggCCsRwjr3I8hB3psNwJ94oeB5K6YKan7OBpFhd4IHvg5Q0O9Z/Bj'
    b'W8fD46NY+CIzbxwGGQ2DyPunz/QCxphUPC2jkXqmfft/C95z5Yc4kDdn8W9Z/2XJtPt57eWvLfmlzN1ELuQPE7/w+T+VH2wT0Rzk'
    b'j7yY+pb8ZeNUPBPTpcIVkfTXSZEiGiUqKQa/kRSBIjCgKJ8n8Eo1KMBvPyHhmFiB91yBpQ4kyVHYiShrPJeLJC74jNxfS8gEdaNO'
    b'2/3Z1MjXu904tJbZmxK5SmWPpHkkyjz3GgWFMtpicfFEFJNRQT+yqpkK2ZYKgzXN87TI17oEiRXYBq5LkLP8yyMdwDZkhbaURtok'
    b'yuI8ONhPUxRwfpVr9IAUznGaNjOvYkiGPKZ4v5e4SosqMOFlr2rlCFrWyDrD/g0mLwC86EHJgEiDSVf9xmQD7PGs0w7WYK8OliP4'
    b'4+2XSPeQPeBrNonpI8biQLj8RmDtnkM/glxIg1m9FfoK+hZ4OqBEm6G5HhCixwxqSZUGlLxAdhVb5EFfECXj+fi5xvhflFCHJY0e'
    b'hnG5U5StyNWt4GHXs66dkICuC+nfwygGVSzDKhYSCPNjXZPmXkALwqipSTkJ1XhBQ5+SWJXMIRW+qVWtlOMg0XAV1XjmQcSkTPKd'
    b'HlMZh9IiljlnOydWg1RlpiQJXSlZuBsGA7VUFrkMWWGr/R95lLtQ/siL1j67zpp0j0JgzgZYQXGgmIul3OlZB8KYOPtITStpY3iq'
    b'DIdpf9iaKDWADmWYMbM1NOcy9Uo3j0WRRPNXriuRR49kSxczr5zs75RnfhQrLwCQz2Ihg4DgC2bRtFcYap2goJaN/LF7f3CmCVL7'
    b'MD9G33HdhMRs+HqbqqF4ggvTY3gQAIZUQdUow0d1I9usG0NMkUtKjtfKlqtw+qGxkXEg+rBXhZrdXQHmZDLRz+W7ffFGmgl/yNSj'
    b'fJlON/aLVXJge081f1R3REumzlrcOkt2kavrFavsx2RNnqMs86T0l7rB4nh9/dA4CTHlrjgJc8c6P+Kx4GJ5ZN829XHj0ARJtyp/'
    b'VzRnOpInGWDDDI67M68mGpWxnBXJykcS5SLoIViibndw0NxTGYFZEjP2gzJcLVZ8+WG3dFZTMKZMhg8MlJNup5ihSWeqQyWF3ff0'
    b'mev7I8dIeJ5T3URD97RFB+B6FCiTFja7S9vKAetdebUJwkYBZa12aj3A6/oyB4DQpTEdmyZWz8RXhecySc4aTf68rQLUPPPjIS/w'
    b'r7J7zGPjJBFZcH/6z7v4Buc7i46gz/St4GfwvraBn+iL78IpeHcaikr3Tvpma8IBk97htLMA2Hu9tEKKtnNaUVxzUQB8KRepG0fP'
    b'iDoXbzeFbroRRG68BtxUqyYxgn3cEV0bk7KWZY3hOy50ABJBrZreqe83e3LkA8MC8/fbJObUuYhcjCrC64K8nvnXMJogkGg55z0p'
    b'iv50X5fP1GohUrNk3V0Z8PI+L3Ssbqg3TKoCwJ6IxzPXc+4whxR83pJ62AE0YgMftLpDhg8m++DFUtaolshVanki5NF/M4b2iqcS'
    b'OhICz1v5snrkxhmqLT547dD5GrWtm8gbbx76rPOZVaT+0Amdt/AIedAA3Vo2dw3mRmMjyfRDzUrTNwQ1LruGP7UVNWJoUuNrHhiE'
    b'k6MBiuSviKjEAdbpqxajvm+ryaibgYeh/2d6iwoZdLdR21gNmGY4UpsHvUcF0YZxj6N6QDcl1SjwhQty77FXaUQc5cLL1aVjt9Pc'
    b'Hk8KXP1f5lHzcMZZfiobkFCk+GNgNos1GKnovxjXGwWJcXSmiavd/kQI6/OT3Ul07Wao+a+Q9bDtvgzZgBlmwQxbqIds9THg7kXU'
    b'rLcMQLS8egIo3ayjdg7fTKFDa3CLSvhzu5NVl2MuqIE7a7VuMGzFod0l8CgGCPqUio5ABYcdGhOr3oSTGXXa1pxhOGNOMMKOHAWd'
    b'J5nxjGRYgqn5Nh9+2gBaFiJ9vG2i7EjEVEDHFr2ZGrwGMm9rCVbZI1yrWjvdmCMsnzN6UtA3KQCQ7665B9CbosyB9je9GE07lLBT'
    b'oSBZHnK7P4b1yfLfgMEBQLFwMmAE7+m7EBcIoOr+9H9QSwMEFAAAAAgAAAAhXNyUZ5aJEQAAPCoAAAcAAABmbG93LmpzpTrbjuPG'
    b'le/5ijJnnJASySYpUbceTsM2HMfAtB3YRh5WEDKUVJTopkiFpNTdaQtwNuNg4gsyNuBkFmh7x4C9CRa7yKztOBPA+5L9k30caf5h'
    b'z6kq3iS5J8nOpUlWnXPq3OpcqlqWFeLcJBffI0RaJJQkaeyPUunwezAwisIkJcly8srrxCHSNE3nvYOD09NT/bShR/HkwDIM4wDm'
    b'ATyDjhbpKJrRBBD6MEhIX0rnkkqk9Td31//6a/L4y7c331xKAxUmvLA0sf7jo3xOIHoMcfPbD598dJds7n/++Mv/Xn/1NcdNw/Lc'
    b'g483v/wFefL+PXiTBoA+KDiaBOfzKfJzwchKm/cuHz+8I/WkY9MiDbdLusQgJvyHNxxqLVtBk1jHZos0pvbSllSBd3ln85f7f/3z'
    b'5lcfrH/D8BvEbAe2BnDwt6OZxrFpk+a0uWzClGVMzXaO+/HH6wdfZDj5mvC3Qwxc1LSR0LENs1Nr1tC6MGfN2sSeWjmN+38Q65qA'
    b'29Ttn9iuRSwghKSaxFh2ddtt4hsS1pqccnfZndmaaU4bM60B3OX0YiTVRBGaWnfaAZm7x20gPDWNDGSSgUybQQPkAzFNkFXrTBsZ'
    b'yFAI1foZA2hpjbRF2DODAPNzKlZgE/uWBZPZFDgATIHQ1tRsIrP2sjEzSGeZI3tzYajmLVikOzU7P+dCNQHOWpr5IqHgwwpQA22t'
    b'O9Ms0maWgQ8JoFboEt4iHKV+FBIayKk7UckoSFSydIMFVYSDcK/xUzoDnxlHo8WMhqk+iqmb0hcDil+IqhwyaN8jMtBQGII+Ctwk'
    b'ecWdUUCF0QKErUCecUi4CAIBnNKz9IUoTIEggDMIjhDTdBGHDAgHVmW+Ybe9KFh30zRO/g6uX3ldZntZJQX7XhTLHLV/oi4HJPLI'
    b'q8M36SjVASH2aSLzVQTLCU2fg29/uEipfKKS1+E9nMhLRXk65z6sI5/Q8yrHc38EDHOpJAwl6sXSp6fPR2c9CT3bgq3YlFTPD4Ke'
    b'FEYhlVQIUdEJ7UmjRRwDly9EQRRLqsSHtVN/nE6lnqk37Xws8EM6ctGV4mgRjqXKxJuRH5Zm3Nh3tak/HlMYTeMFXQnZgFPdnc9p'
    b'OJYFu3MXVlIvxj0eYvog3IC89ZaIOPpkBWrJVALYmUa44HE4BsHlkIdfMbiEoWOgqid+KIekRrqm3ra6pE5MU29YtgJDzU6ja+l2'
    b'u5HTXhKNY3lBBPZcwqqrIv6Fi1mx0CuL2ZDGcqin0Q/9MzqWLW663EoT0MM8kZkRVA+8ZxHTZJXZjLkyzDiOI/kzd0KlbCa3fb8v'
    b'oTU2D36x+eWvyea/7qzv3IPv1yBs9yGgqNL6nb9UZl5iM0PE+fI/KzPPS4MB1/2q5DFDP8RoHtJTEHouF45MhCd76MUZ6wV/Ihug'
    b'fI6nsycaS3r81Z8gazx++JF0KCB9T34GV9GnbiIzQPB/NgD+zwfU/kDJwNnMJJtR9PkimcqeHrhDGihl/oWGnotj91z34mgmI6pK'
    b'5H4IISPX9kBxbvKRyrAe0HCSTuvS44eXUjGK7itL5K9/JpLCearsOnDXOUCkiRyqZBYN/YCqxA8hR8PGzZSzy9gFX6wXrlT5p6oP'
    b'HF0UyuFklNzisuzXdVs5CJVao2UU5I8aPctuDw63HCSfNrt2r2PYoICCgNUxMpvvCuP54LxXSsKNPIKwQGNwEg521Dc7hmo2jEGv'
    b'bxvw1szWECyVlSQo54T1GTiZ3D9Tz6Hu4BYulJHFMDqiidPPJRVcYGACJjJS5Ajqlmuu3Xa9EXj3ta7ZsTwP39xmy6MNfGt320MY'
    b'G/TZSgPSQxS7Q7uegdOt1mhEMUpd6zRHrmfjm23QzojmKBkPGNkDmhIMcY5xiI8bZoM963UlEyDj9U0/BY05MkQl2bQadQSrNeqM'
    b'ZM3sKhqYp2ZB5nBknNJaykHrMKeB6wAdiKlZztvylGK5bEHXKdygp5mHVQBGyen3z+pprYGaZ29d9bzu1uRGp96pcYYVmOHG7huD'
    b'unym5R9KTW8YgGNZqhgzBxogmx0YbFXxqlCDQcHMCuoEKIr/YfaBYSCut5kAuDrw1DAy5tmsbJn15j5xGLfNNmqgoRTsIcFG3bQF'
    b'ShmjAmS2K4Js2Zu7u5PxKpx8fqbOzzH8QM6Q52dKXSJSnb2fK8rhFomxIx1LdU4ItSiRF7JPPQn8EZVNJYtOklJxC+aTjtNSxNbh'
    b'IfP2DUyohNVQjuQFmuuBNJMgOpVwsesX45VEeOLGL7a98hGe9x3Jlkg0d0d+eu5IumVLBzdvl9bes9wVlHNC1y8yjo/0TruHGtHN'
    b'Vh08rIYbhu0pvlXAmG1TUXbYKlGAyqQHSX21xdrfrhZR90gEx2+xOO1IpmHs1VLuptK1sT2yIbb0IN543tDrSjtcmnrHzsfGbjJ1'
    b'MSM4EpQbpNvW2dx5AHQ1bUwD97x3/QJ1oaESmPz1hlKzlVVyCAB+TFnU7pWZCKN45gZYbtElhHIq7aqBMD08a4EmjH2Rw3N0s1nX'
    b'W02me9OsFeqvW6YCQdoxNe9wB++U+pMp+Hx/UoOY0qhN4K/Hnh48PRgc7CK5qeOe+QnfEfluiel4Af4tJ4uZOmfZEd7qYoG+P6jN'
    b'+4g1UI3yttl2v5EfjwJKRmdoJzeVDXSb0bn4MvErxg/mbi27XnW1eseCGNe2EAyr472Oq3e21JvFgex5BUdnOTfnnJPuVQuZJqz0'
    b'FAINvblD4qlIpm7bGdY12vbgT0UmkcJv35gIINYk3Lx+IUTjEUhSVjcOJjdvZ6VFPrynxqDBOK8DqnXFqSMKCihzerDjDHWajVgw'
    b'ArXLYQkaugSn0tiwLdzDLRzS9DSKTyC6ihR5VBrV+JBUhsQdCsW2mvVGt7E3un5xuoIf09VtdQ6lII2X9LlkDrvuNRdEydql7+5o'
    b'RBxfJKmzp/QTjNkgadPOy0Ch9S1fQRdF9/Qx+tVOC0cuJjrNllKbVp26WedzZgdduezJ/rMNiFhdYwilD0asoeti7KoGZR6HGxCH'
    b'zRonZDcx9qJ7VAxM0Ba6H4Y0/tEbx7ewQwahoavKC0pR9aF2lLoYbWajngtFQLXDBXo7nhPFQ7nqL4n/c+qAn5TVDVB+6uxveDXT'
    b'7BD2w2q08P8+66mFGzFaUmZOrMJmbnwCWUIqunsc9aEA9G90W4c+lH5bDRFUMjXWPP745YNmR4VuZuL4z3Yw+qpgKvg8QjHqVo89'
    b'7GzfsZXqTpFFj7lBGK1RlMiuUosV9M98FJtaPhrswsq4Uqtn6Q1lL1ZlvuIGOKG3e3rDZqYvd1xMQYXhna0okefJa12r643H2/lQ'
    b'b2MgYZKy8LEXOweGOJUHMwxcplVaoDPqGrRanJQjJobXVgm87dIWZOgSeKOL4MhErnDNNMBdrNZzpmkS/M+PArVWm2idzrFpNEnD'
    b'3ppsd+BfWfDhEDdWaaFWHqSZlNUAbfCNrTHhgGkrD83DMTQkXmEAsVGYBXa2ChR1QwqhD6qIW9gmq+CMCygct8Jt7M4dCttk7C9h'
    b'J2DpE8UYBUkyn9KYVuf4mFSJbdhAM6hk7oYFCY2tLKkFAxUsL3YZm1X62Wi2QvadHQohMJ5iSCqXRU/nilpaG/4dSGIEtB9OqrB1'
    b'8eaFWc3ABcrI87MAsSanApVUwAlv3vt88+CSVM/YMzqoxowKi1Eqp1wcTiHE7kkjauoNCokBNiD7SFR2ppFb6eCAvAhV3DmZxxF4'
    b'ASXwkdIzoMrSEUhDwINISrHhiCOomVKVnNA5BKSQpFPw+kX4g4RQPPp0RQgd01gvmeLMkTHrmFbdr3XbrQMWEWbumWyqnCVxKqKZ'
    b'FQumoKcTR0Cw3iZh2auPUeUMSCoqvjWaWlKzmsqggoz7y2EURFvkqsMBQ5f9I+kWHjRLSt1lzdFwO9F8R+qvnGli5UBsS/rHsjZo'
    b'/ceQnhDDX1JCR9OIJsSNKYk8L2GdOJQ+CR6CoY6hbghTf+QGJBqyxcbcspnR9CJ30GS6kzri6NRpH8LPm5BD4KFpSjV/iE5yW1+Z'
    b'sm3DqMuuBg8I4aYGFGq6YbSFAbp1HLD0Vl0eat0ShG0rSnHCljWcorv8+61CmHDlbMX7pH25YBEH8jUWT0DD8WKmVJINsHfE6w6Q'
    b'q43cQuliWG2lByX6nrYP4WGmZ+qmVUpPvNFB5bJ+j3O3XzxWCkm9SqJ1MUMOV7euXzC9Q8sBHTiO5Z/mYHWlSFu5q1XJTK19JVT5'
    b'DHbq5yb3Ajc9rnLMowRwcbTd5OR14ZDXgZDN8wQCPWmzM8aVe/3BlfUbmHFMveTmDeyG3Pil2B37eInijx2pJKVEzkyWsc4syMYS'
    b'Oedf5xY+bt5I0mhO8IfGWhHgwKXtMUthfI5vJ0zsLJGXAO0uAJo7gOY2mEmbtMPSdpVTGOACFN6Ibytyq9vpQGT4kWn9U6aXq9xR'
    b'N9BSUKGA+6ygEQCrrG4/tU4dx+6pPErPqsk2jqLUyS+OJjQVt0bPn788liWWKTUPz2Lyiy/5GcTBM/RngJoOwTw7Ei6HQn6TAJOl'
    b'bAsJKPBT/hqFr/Ir45UDVMqYfjhfgJuJGwlkuDzL06Vzkc57huqF+APfUnhbCRUsQh00hvciUfyiO5rK8jnzT47aPz+SEQSC8Bh9'
    b'lV9UepDfe9VxdgeZwvgAqucyCzM3HU3p2CkW4smomkxCGrBCwvMni5jyWoKNZppkH9WrNR792T6S1K0blyNp88nX6z8+2vz+beDr'
    b'yTsfbN79/Mm7jyQ8rVv/+x/WHzzafHKfbD59Z/3gi8dffUseP/yXzSdvk817l09+B+MPLp98dBch+G05FAsPAaqavkai7gKW4ZUV'
    b'Pbx2cudVwCkDwztlrEL46hnhJ5/cW//bnSr8jKbuVj2GQ1LJIersLkNwK9WFjvmtR0arqGemKuJX1phAMTOtlm5sKMNmHxk+7/a5'
    b'pwnriXZP3TfF+sPKan5QXYrDY40abc1Ei5RPif1zlcl3LM6smd2M9fLvR5+JqyvlMLqKnoQl4T//B3n86OH6s0/QK9bvv7357OGT'
    b'jy8zVVf9QIidbxy82+TVH69Y1TGo3Q8GO3chmNJ2FVLkYQgbHFVBUD3104A6fGTr9gQSx5arJOezYYTbBucyC+bXylvVwp7S348y'
    b'fYi7OXHp6gbbgKHGpBTleXHWBByLZZEFfj8H6FBJgznFDJYE5Rsskv9OTFmdnIVd/Q0ZK2DBNNt03G9AajLU0/M5pHMxezjUx27q'
    b'gtXx4vdUhFHnJL+XvMIhArHVJNF29E8GbIuJ+EDWX30NvlIx2wk6JIbB0pnsUBgwa0DE7+NIdTnra8K8r5krYoXPP8zj1NcCY3P5'
    b'7foz6F9+/+mTT9/PeMh4QyJs+x+W1t0j2pgmo9gX4Upwlguw+n8417Zr/Qxyb9btsY6ycBVUpHIIAOWusFhkEfop7saHRXeGwpR9'
    b'6mqXVYF0GXE8hg4sTG/5SUqhOpKlUeCPTiBngGPlmfVIZzJEuYsOtxy0EhL9QN1pz0V3rkbVRjlZDJmWk61OHHqOpBr4/fAN5ijf'
    b'Edgg4r/20vPoN6d+OIZd9tpLjZ/+5OXXX371lSNIxFEaQU2ls2L1rbfMloG57n9+9zT4KTuQBwSro/RKS/Eb/yJ6oqdBAbP3ol2U'
    b'n5mge8wqqUK47W4fevBsQRF9WYgVoVeq5pEh7OOqFnEElIiP/PdOyi05Vh2iLc8LkCrNgE4Aa8s4YjAzj/jcK5dUqRnWX93JDhg2'
    b'D+5t7t6XlC1ndUfpwg22jyN2wc78ZJs42dy93Ny5JP/7q49yxZQlF2xWKqZs17hzNbePyly59LtZon4gN6Hv/v73ye5xyxzcUQAV'
    b'ka2yAHI/56wvaTz2R6kWRindEaFarKy/+JaFuQ/vCT2IGLe5fxcc78lv727e/dP6vbvr9z7XyXb0zHnjlH5zB5a4s/7m7SolXmet'
    b'790rKOW6W+3qCdWZHWJD3a7HdB64I/rC1A/GMQ1lBpzfhxT76oeQW5wLgBjTuIe9A5TXKwV/7+b/AFBLAwQUAAAACAAAACFc7rcZ'
    b'300KAAAxIAAACgAAAGluZGV4Lmh0bWydWltv28gVfg+Q/8ByX5eWE6PFFpBZbF96eVpsf0AxIsciY4pkh5QcvampNvDGWazj2Ijj'
    b'yqkCOLvrRdAqsZOoQIAC/Sl5FEf/oWdu5JC6WX2JxeGcy5zLd84Zpv4LN3LSbowNL20F9q06+2MEKGxum7uRyRYwcu1bhlFv4RQZ'
    b'jodIgtNts53uWF+YxYsQtfC22fHxXhyR1DScKExxCBv3fDf1tl3c8R1s8YfP/dBPfRRYiYMCvH1nhkvq4Ra2nCiIiMbos81fbn5x'
    b'R+5O/TTA9pd/MOj5E3p2SYcD+nJkbE0f94z/fjDog9f0/cCgz8eT656Rvd/P/vGtQU/36fhlvSZIGZPAD3cNgoNtM0m7AU48jEFz'
    b'j+AdtbLhJMlvOtsEs4OZK4l2gmhPknQwcX0nXU0TI59YLRRLusRvhihYTQbv8Jra4Q4K2ij1o3BNQgQadRNfWcNBCU5WUxEuCjy8'
    b'prSY4AQcriuqSUwc4sep4eIdTIyEONumi1JUA4okIhv32O4Uo9aWaddrYu8yso6fMClrkPkh/MShg9chiknktp00F6VMcRMVc+Ov'
    b'IY/H4b1SGK7SUEXhPT0IVxBpAbXOsdSJLO5WQSo9fFNKfD8OkB/+P7Tr0BQhvNb54ngdIaV4n09XrwkUrjcitysxGcidACUJpJCf'
    b'YrYiEsT1O/oLPwwx4W/gHVJv9iLithDZVTn3WYrvQwIi4iMrQA2WmHOxdfp8H/TyW0150gRqQQLJF7WDFDveRhw2gUsAaE37A3o2'
    b'nlx9nJ48n4xHdH+YPe6x3+8OgUOSkihszuB3vWEzMfVagx1e7KnXkNQ+RPnJWuB8eCxrnL3v0/456HicXV7LI/NDl87IkspifoQ6'
    b'UxzaaRPCq0yMmti0p998Rx9dTB+Njeznn7LvxrkSOj+/xfbqDMWKTc+vs3+N6Y+9ZdRF8pRYaMs27b/JHr0ypt9/Oxn15jJRQV1i'
    b'kS/ak7cj8IAxPbkGwzAGt2c4sDpSouYL4GNlajCzFbeDBEtLeb7r4hCMR9psX823VbU9GNBno8JdNaCUPxvtNI1Cg/UZ26Z4MA3f'
    b'BaBqBwEEOcahlUbNZgBCpNi/tH2cWmovl8wSJcGMCjF1bDrs07fXwt0QMnwrT4Ea5IBKGkzgFwsXxXiHQI9RpArTIoiQayWQgW0w'
    b'JImgJzHVkyTSd9j04GL67NQQxs1efRQNxmt6epE9OjboxRP64pvsYD87uNiQqmiyIPN2kxg5cFJhSWmickozV1hsyYeEyt3OeNVj'
    b'tYc3RhDA9te/2zK+/n0duIYsbdgfevKCDobZD68NejaCrod3RBCVTwcQkqPs+LJei+26d4erxELe4l3RvMD37tj5KZQWnKwVuUCG'
    b'GoWVtBU9L6s8DcADiOv8XIsChAcl4wkqYrITkRYKHVwNBhGHMlUEBOjBcFMBBPM6uSDSwKHDV5PRUd5ElgVoBiqijj8lmJd9bjBw'
    b'mOuzp8JizIcQcBWDyQADRJy8uTZofzj923kRBXwTZ+i34naKibXj48Dl2Q660X8D5dtT8H329gTkB6CBvpvXFb4KPzivMmebvj9m'
    b'6ZyNLunBuc4giQM/XUWeh0ag1JoJKZ0lb9u4D4IbceYIa5X4z6Ctxl/0dyv5L8Qnsd9q4CSdj0wShJivpieXfPZ4N5hcDY0vv5oJ'
    b'khVSmKJ7XncZAnooiaO4HUNrCPNT1FTFS0YRGB6nXuRa8i1kxZAOT4zJh4+TN6MZfRhScPkotgoVwijFVRSUSCXBRca5DO05ga5l'
    b'q8XrqToSRxpggSuFW8BCKYfNuXgDTofWtpItIjmhzkk+08eHcGp6fmpMzw+zH/pmBcCUqqpLciKCLbmog5LeSUnjiDZLALF31xYC'
    b's6u+1B2S/y5DaJHtHhuEbY60unwtohVu4pT4jvQBJAyv9wZE9PTJQI9msU+e3sWsO2xgt9HNOUBXyWdrdo5FwV5Cq+o5JR8YcmD2'
    b'rzc0qVbIyyZvzfLAmRVbDhwVMUsk6rHi4hT5gbBv0emBiPs8aNQbHTj4W+Xg/K1Ke/G2CF++acYXKPFdrOQRFO4qadqmstJ8U7Ln'
    b'p46nTtwkUTuuwviAw/hwMD3ahz+HdB+6hg/j7MXp9LhfxfXlpYqf2Yv2oDTNJH1MeOu2oDAOT7JRL/u+/6n3lL54PT3t08FPswXy'
    b'RrLZsWekc1vMky9rp7p9Ecen+wM66M+XP+MZLfnVGSH4Ok21EgcRwDJb/210f9vcNDaNrc1N49e/Uk6BQWWJSxhCzDWPMbl6Cd7h'
    b'4dtpqoQGgbu4uyChNVU1g6jAq4YOu+syRR7Z2cMjev7Y+PTwyMge/BN+qpwR//qixT64AJ3lTVYpqYqM4DCmuagCrtz+DFe4wB73'
    b'RH+QvQSuV2OjZBhzYarUeK4sgJJqSVhWIUS7daPqwHqa4Qk0X3TwkakLdRbsIDuxchddgRYhhCFBgLpRO10A7n4IjVFSSsQbYP/k'
    b'6h2rrbl2EvvtSoj1i+kAanD24BQaq2M2NNC/9+iPf6XPXss+j28dHU/+c5xdwbg2pmfHG0WozbpC1xC14gDL+hGRpIpcsq8rwdH0'
    b'pD/tj0q9mOCy4wdLu8QyT4ltHMrmMPPdlYwk5BRzGKcsgoJAy0e6ViMFJCrhkl0YdjzT3MzFkyJXAohikpgzhanyWKoMUKawg5J0'
    b'YaCooHYQcU09zFn0iEUR136HTRwRdNO46ipeWvPhoAWDYiryQB/JGQPLjVIxfs+MV2pGKZq1nL13VxiaMWA1mld0iNuFla6J2k1x'
    b'HZDTQYAEQrJsEFIPIN+LAtfiV0qiR1gAkAoF1WgrMVCvETn+8fsfTV8GcKZ+MbSOCNEUstGTXvQWichPskzM0lSEopt6wtmAElsK'
    b'uMWXiMnbHszhYPAtVVNU5ubtEuS7lhAEdzAKKnE/fw4RvOWlBED6tZ4UReALeVzL5X1RBepLE+5iXC9ur24G7foF11worzCNOpio'
    b'O9jSnQTvHBPReKMEW7gDyrPbAu1ESbvFoKQMhKx5F/NRbjS1T6MsTwzQVzqe1Yi4l9esGqPnrPiKgP/cyJ4cyqzl4wqPUX2IEJL4'
    b'SGavKgbF/haK50BbyWslKm4xgfvF1YR4tub1tQL0s58vs5fnspDMyisBI//8YTVItJfkt9Gz+7ge0mBzapZeX/jWudWlJBg1BQRo'
    b'OcUpAZgrl8f0/BpGedUAVSrNp4eHRS5VeYUzV+cZJD20dIt4HRW8VriT88+noiW1Ch5EBqxO0fwbyqIE1ZvWYu4uLpWV0krE7VkZ'
    b'7A75xvyLj2OWvHuuCLilHbYeRvKjCDhM3mpC6eMNFTycXU5PTrPhRXZ5bfwRddCf+F7+9uMgb6pyHozhTgTZRWSVWPLVgt3tzPsm'
    b'omoJEofpph4cxI32QtbN5N9Cm1t/xvdh1vVbOEw34m7+lcdQW+dsyq+av+JcDRZXZ9fQA7N73E8Pn7K79npNHuBWvcauueGvuP1R'
    b'A7p2H6QFaZDfG7D3+XcudQ3M7M1IGFf+zQlAif3/gNu3/gdQSwMEFAAAAAgAAAAhXF+HX7SZBAAAVgoAAAwAAABpbmZlcmVuY2Uu'
    b'anOlVktv20YQvvtXjHUISJuRXz1ZUYIekh6KpkYS9CIYBS2uLMYUKewuI6mOAMNQizR2AaOIErWQWwdIi7bwQUjUVAf3D4n0f+js'
    b'gxQpG0GAAo69nJ3HNzPfzGZlCbY6vB748auTuDeE6HAcvRtHhxN48NkGxL0LKfzrj+iHSXzag/inSfT+AKLTi/h0HE2Oo1/Po9/P'
    b'IX71HX7D9J9JdHwQvR5CfPTm8uX3l/1hdPSmCEsrC0Yt9KvcDXwwdr1gx/ZM2F8AKISMAOPUrfJCaQEFqRp5YnuhzckjSojhBw5h'
    b'FggRYcoSwCMcmgFzpXoZVktSWgsoGKVSogRQDXzGQXhAJemoklhtl7SOWwMZo+gRf5fXoVwuw5oJlPCQ+tKospoqr6wA2/OITf34'
    b'dADTt6P4rB8dDqLzcfT8BUTve9PJ6LJ/BlH/GOJfvo3OfhOVq3mBzTfWZXFO/0VNURntMZPFFzavF2s0CH3HUOlWdPhtE26pBCpr'
    b'23BHnda3YVOdNjS+7oL4l63kLuFblDRtaotPo4HaXlIeVZwmXmNs1ZgiNv7rh3fvP/zyQVFc0KBKGAsoq0hLKfucdHQ4UblFITKB'
    b'12nQAp+04C6lATUKCW0GEJ/14rcDwZTpu178bDAdHUjOPP87OnomClEwlTtdceGwdCWRmut5Cr4F1G59lWNDPpPrUs4A/pRSu1N0'
    b'mfxrZHw9fTrznJBhEckg/BZFfC2c0etK1uufTEdDPTnT0Y9iLi77vfjnF5f9P+ey7aaIZkFZ0CCq81C+rRgvEfih58GNG7B4P2zs'
    b'EIrg77m+y7WuaX4AUQYLln14hmOJP4B9gGhwIkgrSDx5bYgYJgKOX47j/gV8HGDyhNDOPOKyRvwhWNPxAQaNTuaKdS0vull2zGI3'
    b'7KahQlvw2BTh9zMTnS9eOs5SXMptBxp6YjvILoszqzzO7YZFITSz7JRkyGgpP67fDDlDT0K/WA08DRFPFuxJgCn4Cgpxju8o3QZx'
    b'XNtnlb1tMxtY3smllUbPLcbZvaWDp+ZaXUmLlDhhlRgG6rUTKAyWoQ1LCVhSw+iW+tpx7cRT17w6iVgBB1f2/x5GpSdKSRzUvH7A'
    b's6qM275jU8f9JjUgjqoxpuXKtLIr1GjDTdWvBrH9iotLdEV9s6rtESHQ/sVrwqoBJbM1ofbdnus7ks+FhtcszPgsDNSGRiBZXEkD'
    b'5EsktNABacsXSh9vgXLt2R1Ckz2jL5eXZyGSrKUeOshaVaR2yr9ENQg59ht1pVaxRdzdOtcs1B/zozIz5gG3PbRNrFLShA0LWilt'
    b'wgYSp4XE0Q+UYI0KJ2iDQ2GWMq41D7NdUVVYhjVZ12tqgc+bwrKp7Bp221i1lMzMeO9mzmkvVAmSi67+K3s798CuIRnw17ISknbT'
    b'uKlTWkVeJPwH4uF/Uvbn/CjU2GPCeL5QHAczU6jcvIo7K8cW04JVQcqcP82Iq6tvX4a3oGa73iaop8BQkG4nmHDRElYPPMfsppM7'
    b'e9rv4cjoySnlLrbUTKs1KE6lha5p8E6TBDVoYctwe8sxwMqRmusTp4BtUvaP6i7DXiktrNt/UEsDBBQAAAAIAAAAIVyJWajdnAsA'
    b'ABYoAAAIAAAAbGluZS5jc3OtWtuSozgSfa+vYNvREeVZ40HcjHHsxETsZ0z0gwCpzDQGB+C6DOF/30wJgRC47NqZh662BcpM5fVk'
    b'yqtzXWWXtM2r0i7yknVPlmXbRWmz7IXFKzf0PN87iJUzPbM6XjkJISSTS3n5M14xzgPO5UJT8TZe0TAJ0kiuvFRVFq/CjIUskCsJ'
    b'hQXOEz/KDsAtrYqqjl9p/axIrg9nmmV5+WInVdtWp5i45/en69MWydV51mV5cy7oR4xfDvjHbtkJVlpmA7XLqWziU16e6Puzs3G3'
    b'YcDrtdUvuE5wft9sI1w7vNBz7BySqs7gYOT8bjVVkWfWIAvqYN0/t2ua5ZdGyHKoXlnNi+otPuZZxkopWtPSF9YBH/stz9ojUqbp'
    b'z5e6upRZjLtpAeLD/6xsn1lR5OeGWbS1Qve75TvfNyvig7oDCz86lASuK5edHajctyLyfX1YUJZkXl3a86W9xR0tS+uRO/GCjL0A'
    b'R4dQNwIWe7BpakXu90H3sevDQZWmecHeD/jHzvKaCXeJpaqVegoGlr+lQ01B9pHRbLMV/lSyYvx6zJu2qj/EQjfhS4v8Bc4KNm7i'
    b'FMRn9eHPS9Pm/APMDV/LNm7ONGV2wto3xkphV7STybYbzuaBoC54guVcn1ZGCFhHdzNf87oTrV/yEhS7aIQFKh0H6ewm/4vFaUFP'
    b'Z3A+8D13S17fNh58XB/EC28sfzm2cbhzDrgRJBXfydZ1DwVr4bg2Hg/ltrdOELDTEjdP40Z2YLoJ7cBZIOULUqiilJ6R1KD2pKjS'
    b'nwd5YBWEQU8zDhzHImDpX8nW6+18qspq89+qBNvTZoPfhEGUv64Sn7qMmCLoEoCR2kszCJCXQhW3zI8GjkAeZU9hScUsddM02x00'
    b'dbimOlxH52rlnYwZVFuvffw4DfzA+a6H1GqXRpwSzcX+yGhLbRQfRPrPt7a+sG8/rAkbfX/oMcISYPJuN0eaQTJxLMfaw0lWYcB8'
    b'nuz3M+J501yYIn2PX2f4KeTd9d+jaJyAcxruZieI8ASc793QjyLJ70TTI9aWqXtJnRMH9NornV7a6jCEGc+LIi6rkh2atq5+MuHo'
    b'f1bwTPDXV8F/5aLkR8uyAoHBo62WvbeddFsf3NZDt7UaWjZ2w+qcSyYr5rE9D3qKMWZfQhLFQMrpCXfLwYlkuZAPLdzfKxXSHuva'
    b'Gmjzqj7F4hPWpOcQot4m2wAjXqzmIn8Or1pbb99Y6SXJU0hhf+Wsft66G6hbm623IbrN4rx57o10pA3Yzfn2YzNZIOaC++3H2vpc'
    b'PhujGfIS+Lxiltbsrbshq9tcTZ8feFvGboNTIDXhDoxS+pq3HyL/16zJy67C3NB+xFsS6brql60tCZt5yE3ZC0Kb2zq7rSIpzSCD'
    b'Cm5IP1C6Gygt5+GZo7wjo+D7dQ1e7Vu76LF0sEQQIMmBlvlJuG08vGVBkm0sWb+tvOR5CYlQGYnq+nJvWMUbrKK/7prc4Km1DRqL'
    b'wSYoaQgoJJu2zk/jsW8pX3ERb08oZ6zIAS4BcX84CJSU421VcVo0qKtfRkLiochCLD7TS8Oyf+Wnc1W3tAQxf//JPnhNTwwYDAw7'
    b'5/toycOSN/o+OOKGhAB01hYooGDP29366kZ3N+52GDBE3xitr4F7b2MQCY7Id9i4X1/3wb2NO9/HjY433YjJU3PJxZ2B3EmmO02l'
    b'SW/r2qrT/LrivGFtbEfu/H30JkCnEwm2JLgG+nc/vGpmbu7COpX7BTYbqjtWFdS1KsiqK7gPNhsLsEZ5ly3CCQGZ4DkYQAfRRg3F'
    b'/mb9GbQIAhPFeYe3I3ATqIdBPXur6XkmIqy3zzGAp9aGUllk6zimHETrFMD99k0VSYKK0KowNGhu4A+yKw1iqQO9+RMUjBV8qQiH'
    b'I/AJBz1rCl7tgsjfpwuISLDFIj3hsk0vdQ1i9xBkRQNoEvfXhTcMSLGL2I5TxaffPSzOccaOZHvOo7SvJqCsuiru+5noZNAQMf6Z'
    b'wUmCeBL7HwsRe3+yM2PZV/ApOtQD3qNRtxpWQG8l4UroKLiydR9D2dMWWqxBmB7ZicUZrX9OnEY2fguG9lI/CZhpaDgKBkXvIl6o'
    b'6Qq1hLoDezYgxBnwGWhgfqqYV+mlsV/zJk8K1kF5QQ3GruZjDvTS6aF/YvfJx1MqysssTym0iM20/1etoDQAA2AoDaIiR6WWUX4f'
    b'jSqQAk4MIPLYElT+tIEInCmBP+Qg4Mcg2hgSyimt5AJpq+wWzND7eZaykJOvGEUZAWOBmFaKlNDyDAhgjf7SbIoWjWjIHx9x+AF6'
    b'pmDGbHIa1/d8X0a5uenvGt+gJ8YHgDRo/TGRgCYsgUzR6xO0mwLOmSYT+co9qvKUE9pZyinnS6fT9k3rTZ8lJu2OO7UKmZ1QgiHs'
    b'YtL2x6KeOU8DGqpT+q4bkL1xSvnKI5QXTso5c9J06aQDBcDYrP3Rj0Tk7Aebt2WPAXXIQ/TCRd4eOqxJPnIS4hFuHMKNvJ1PlVNm'
    b'jNNL0YPScXb0G2p8NkASq50RwbezMazlgCTt8nKCrjCNW5pcClrj977dgAMD824YgMiBDmaSjb8NXt82OwRYkKwd/162ng9idgE7'
    b'qcqNaoTqpkW33VZnUZKUxSOyJ5Tqcz9pF/icVieGADovxmYI5Bb6wVUruT0VWCR1pk0zJ4Wrc1I46p3Qss7j0OwftEVPfHDGHkoM'
    b'7tjjQzFNmGa8QHVOVc2Uv6hdSsvX2Ru/ZfnrPzCR9B8ABEM6mAhgNSdaFIvgQxFeAjkjWWfpWJLqMPwSBaIPQKELSM7YBEAFX1F/'
    b'76R0UbLXl0fHOu/KDiFC2N4xJEp1VOK4oOSPzPcJry34p8ggTkM65gE+G+jfaSNGNOjJObEm4ecekUBHjBZagpmILHdjzh+o/Rsp'
    b'PjJKH7KCfIsYtKRRRZCmR1pClmx673kYiypKyZRK0ic/1xHQ+P/FpcsT7UdD/1RBdw+EeNXNryammkar7ZcjQ4/44dgjaWssHgob'
    b'hY4Bpa7mFqHjaSQvRrsqJzRrOtN5B49DPOcajd7sDseVdzgOx6ui/g4nWX/1OmtocJShH4m+mp0ZbZ/9zXDNBrG4Xh/MVDohLIJm'
    b'7OnxkF+4PNKpxDyvVafcTeLBmVCUIN2Igzt3HFNuoyvIaw/3K9ceRqzpYGlg1Naw4XYGxawpv7qOMzbpYjzSe0/QO485Loe+Ocgi'
    b'xqdjbLINPxmcT5Rctkep4ucqy9bWKK2inyR7hYjFA/GKSn7DWx71wyCaSrGN5uNT1/KkEJOLQBUi2GYSGdFX7aUvOGtoOqu4JZzG'
    b'2GKoPBpK0a2L4V5W/AiytR+GuYeoD43JjrhpTx9BTiqpQGkeLzkxtOXc7IFbXFSGe0MZ4uJ/fR1ZTOJPG8vkJXQF4IyuGM0E+71C'
    b'qXKbAqEPbWfpPttFGlOtsqkFA+PfSrmPY3xBti900ONbaJIH4l1uBy2nRdVcaiaELPJT3j5SdU2MqgIbn43YSCeH7R3Z8+vT7yeW'
    b'5fR5zBIRZol1N/xS4t6PI7RfRpAdNjPbnc97W/c/KdCHYtcndRto3qiLkRmqy3ImjeP4Aum9UfzRRoHdOLKcPvh8MDrsEjwtdxDu'
    b'VrnBQregMTAzakzufURnxNDPpOA8hD+/AG/ld1ukKhPmg5bqtj/02A9L8eW+mPxqk6vWvk6eSdY1BJ47XrrqPWfYm2No5m5s92Yd'
    b'jDXvskyxxu3+DI8ttxn69K43dd8v6LRd7Vi/+r3CoCRx845hyLu6087RvcjR+lMdYSukbLwtpdOw6uzwvRC7PsL1ivZpEfOMItaz'
    b'knByCDV/QAdSp6r9GyDepzxcs1CCLqUHksUgM4DCFwBZomVvV4tgY2JqpEvdbni0ydAzmKcQo0RIEfofvBg9suS/9POB/iWEH09D'
    b'FjnXjLO6AfVnl5RlYHFRUuXXdTf7kc4v898V/aLy2XhnihhuvN3Ub8GnT+7c907ubZdvFcMwwrtBTNvTu8H/AVBLAwQUAAAACAAA'
    b'ACFcPqPStfoDAABuCQAADAAAAHBhaXItbWFwLmNzc31V246DNhB9369AiiIl7TriuhCjSpX6GVUfDB6Iu4CRbZJsUf69Yy4JIWkf'
    b'QrAZj+dyzplDy4QiDZiLVN9OT0gFhSGi+aabLDuyokgJUaI8TXtxDDHu5bKSim6AFyGuLoKbE/Vcd5sKLStmhGzo+Aa3j8NwwwkY'
    b'F02pnZ4L3Vbsh5ZK8NQ+iIG6tbYE3XZ1o2ngbZ0gwZ+3TWumStFQ13GdY3tNDVwNYZUoG5pDY0ClhWwM0eIfoF6ABsPyAjZk+hW5'
    b'aQUGrYhuWY7304PrRVC/RIWfG1oIpQ3JT6LiTj+meGZq96jJ/vbuWMXen7qXbT9flwGatFKLoUIKbKnOkJ7GaHNW5Tsvaa/Or87o'
    b'YTik5EXvfwmi9rpPa9GQydp3Xcy2Ztd5I7AmqTyDKip5oSfBOTRpxvLvUsmu4VRh0Kwipf3H0u2gqkSrwWHGidyt/X1uvAjdHAP3'
    b'0yjWYHYKDZ0o2e7TTCqOdTSypR6GiN0V3Nl4mX8M2DI/fS4XObIMDTsDqWg0GOousTLFbd9nB8BLcPpCVBVtZAOpNkp+A5kOHYIo'
    b'HeIafUvbUvPjHHz9uTS0G1OjBrSMTkcLumFh4gOfvoualbAyCCOeFP7caWGcfrqIHuJ5uxZazycIZ/rElEJIB4fICdO7eRAu85re'
    b'6vbEtNAPr95zlv4huD2bvqSC9UFIU65kS/BqLi87Sw9Ev7NJwi+P5/u3LpbZ/p+PwM9intxRKzuTyxo+x1WrJO9y867HQ28KqWo6'
    b'vFlK74iFlX3MCFqiJ4Aw/4pmaFlcdpp+zSRGDgiG/01XgxI5NSzrKqbsWq9ic/oFzjdu5vm+m85CU1RwTQfJIAKlRs/C8XenjSh+'
    b'UHVw2Zh5u2QtjTGGlnFLchuP43lzUA+hqUQDM/csNNchCacfO2ppOdnZ1+dssTJLjuadspT7w8oIWl6n3gzyZ5Vh+X2+cEDGvRBW'
    b'q6gXHaJt+lbC5vsnCY+OYRgfn+gwuRo9JeHa00PWVq78OMpjd1WGg9ADW+AujpssyAo+M+nVDOv2gpTnsjzKtVCpZbWsdsxx3PE6'
    b'pGPLPTc2so1NpsZS0ZwQZWbZZf+ly/7zeHHdFCPTmFQrxQCeJQw9z2N+Ps9K7vIcIL2gosAwjQDDvCjWrgL906IeF2CL8ZtRHfz1'
    b'zDx6shq/2itk3mlyFlpk1YoNXuFnYbjqFYsZAJ9iG2Jao81C3tnEfpxxHiS3j99rwPGxswNngnWCA2jfP0/E/rl8txVLF18toyzV'
    b'wgXVopcTYuJQ+OBQeDd6SNGio8dnpnp3axxO/WJ+evGCl+Po9f9j9KKP/e1eAWxNAUoTBXg5cFLLaZrb5VwPK7L9YlYNiLx9/AtQ'
    b'SwMEFAAAAAgAAAAhXH4tDcMWBQAA6g0AAAsAAABwYWlyLW1hcC5qc51XzW7bRhC+5ykWRAuQNUXJdt24NhQjMYxeEiOIezEMAV6T'
    b'K3JhiktwV5IFQ0AuBdIUufScoj0EaNFLi6JIfe7jxPY7dGa5pFaULBv1waR2vvnZmW9ml67rke4TcvmIEGcoGZGq4KFyduF3KDKp'
    b'iBzFh0ekS5xEqXyn3R6Px8F4MxBF3N7odDptkAMa4P1hFiouMlKwLGKFmwipfJIXIhqGSvpEspSFikX12nN6xlKfiOxISzwdROU2'
    b'LmiegNtIhMMBy1QQFowqdpAy/OU6ER853q5W0NAgTKmUh3TAMNac8qKVMTUWxbljo6SapCyQTL0sRM4KNXGdVkujCzGWzizeIGVZ'
    b'rBLjoowpYTTiWSwfFlaFXhJZJTKh9UVB3NJFijkhok9OnNvv3t28/XD79opc//7b9bsrCM65+eHDzS/vyfXHN9c/f0/g9fbHN3r9'
    b'p7+v/7i6+fV1he1V2axiV1ylbEXgMqdZFTkp0YFiF2pfZAoAoKlDqwD15mieQ7ldrWDUp1bKzlj0sGwBcEmiYNWxKxAmtFB3Gjw8'
    b'cjVbISHIyqp2qIMlf6qA22dDxVxnxNn4mbjA1HVIh6wDkfW/VTp5wSQrRuypzIGtryhwHfUzkbFVarTgtJXwKGIZwlUxnMH1njh0'
    b'y8W34hi2xbEVXU7WSLDlkXaTjOQLHaStLHnEUDPhCnXxsUc2HnfIDnm8OYfMqUqQuRkbkxc0d00MdddSeIwgly6PZtyxmHlyziY+'
    b'SXnGZA8Jqu3NkKQUBaBxQMPERTFGhM+ysM+5VIEScZxiMrG6bJAnVHJsOzBOul3IQOTVJJxabKrDhGAySL8L7eoT7usENLmesj6S'
    b'BEXaqIMedIbIMyFSRjNUP0F5r/ZWql4g0VF9j6xvbUEWt7/cAicK6npsTB67YMrzyQQLZmrn8oadcvv38xRxs7bTyZqnTwShn74g'
    b'n11eTOFfGciU7MO7CXNzHYv91dcdS+7b4m0Ub2+geAKSLaA6vp2u8qoLhp7LOkUxm1ksa4ezQQscMF8u8QGNWbmGzkoumoHH1Qw3'
    b'4GB7tf8RlFiA434fXkyXtWRIgWNxC44occ5mWSu7zgwiNFZLCqaGRaYd2KOpbquKrIZNXkVYieHgYsDhuDppcg74BPVfWIVZ1vOs'
    b'cWYi0uF5C5Nes1MPekw0KPeWth1mEVE4N3zSp6lkPbvrjDFF1fCB5xL+lfi5gVuWWgxVKAZYbbt75qtuMM3CV8tW7TWES11xmOTT'
    b'04UIyvNYiXyuudrrnTXnc2e3sctI3D37XYdjUcrz875jDos3zFYZQ45lsZ0ybblxJJptfvrr9c3H93qzcAqbX3bw4KuhOaMgTxVc'
    b'lgqkXj2czGjS6cd8mPm/5nz60zZscmh4Btkx+zfb83ZtGpbgpcN1eT/w+mJojTXBV6YNulcJ6x6h8YGa5PpIN9J54eKhb8Jp4Gym'
    b'WGO3QRWDXTyB8fRGDvrkCARZbLpbp7i6mXrevWZ0fp35K6wx5a055N9/yOza5qxpidyrCLJj0cOgZxc3gx4tRzczitetbvke3xVl'
    b'U2cZAec2MI+nUXQwAjCe2ywDjjoDAV8IsMIKx3e97pP6ymD0H2YAKD5iDQN3VWDRRB+YJ/+n+7N02Iz84Y7DlIfnpXb1xbLg2Go3'
    b'baa6EJvnolf708QoVjdrH61VnxLwKRUULE9pyPYTnkbwieVqLQ3ALh5DT0A0r77ZfAk9BBe87mX5HTbdfTT18Lb3H1BLAwQUAAAA'
    b'CAAAACFcE1IZWAcNAADqNAAAEAAAAHByZXNlbnRhdGlvbi5jc3OtW9lu4zoSfQ/Q/6C5wQViQHJrsbzIQGOA+YyL+0BLtM1pWdJI'
    b'sp2MkX+fKlILNzlOMg/dbctksVg8dWqh+nl/zvMmrSktvLY8HHLq3DLWVDl5S1iRs4J6+5y+bknODoXHWnpqkpQWLa23/z43Ldu/'
    b'eWkJX4u2f3wgVbKsXrfXI4z2moqkNCnKa02q7YkV3pGyw7FNIr96fX96NlZPkh3dlzVo0Yv944/tlWXtMQkikNpND0L4vCPp70Nd'
    b'nossQUVJ7R1qkjGY9JKe6xr+/VeZl7Urf5k5Od23TltWP+Pq1Qnm8Lf7ldl8pvPJ2TUq//XFx+lfWp3rvivbtjx9Y/OdgG/s/zsq'
    b'KBIGHSQoeDWtKGkBct2n96d/nmjGyMuJvHoCSasFoG92mzeAUFYUtL5VJXxmZZHUNCctu9B3E5rjILJryvzc0i0cRbKB5blWib/d'
    b'A2a9hv2XJkEAjyW8h+gSFckyVhwSAK+zAvyjA7DWq8iB1qPbcX+bcC6LG6K/BQtcjdQHViS+4zu4WIoGS56zKEsplTWLhOcNC+/O'
    b'YMzCuaG2wj7R0qL8rqwzWiewLwd2zzLnOVoslvFOdsPnIAh24aYb6+F5nptkMWqzW1KyX2w5r/SuLOsWa7oBfSiaBeEahLX0tfW4'
    b'KXojcBEXUjMC/xbnE61ZmrRkd84BV/C9eX/6KyMt8RrQnHrlibV/jxYvyoL+g52qsm5h/vvTvD5EHijhjAhxx2f7mpyAn4RCoNpL'
    b'sFoCntyU5OlL4Pt/Op6T5uRUvYT4eDEPL1d3BSaczWZW2WKDnTnEzAi26cbzxeXoxgAwZd4VjAtn/du5jYYTs9B8bgCzrm4Y4CzL'
    b'JHY69LqHq5FQ8bO8SLdJSTFf/vnC6BV+IAhn59bjWmixQCVAceToGYAR/dPErSTtGJhbCQGlbjRfgRxE42xA95QWvzJ2Sfasblov'
    b'PbI8U91JXn9HGooAHD0Hh3gYoRL8a3Kfc+6Mr61z61xBHnkqAVeAuGY0BxzBu22A7HBT9LBRjwNXrsschAs7eIIBEzxB3MaiYxTb'
    b'FNgtTVvX8otQRPrlRFtwHE/M6Caqeq5HPb1dXqa/UVtp2X1Ztojofi9LJHn4g7FbZUfFFVII+bBsivQ67BHZdSXZRSBjzTEeI8AQ'
    b'GA7+LYMptPgFSHFD7k1hrHmTuvS8+8DPHCHlPIoj/y6OZLFOJW/QfzfMz4p9ORgQDOesR3bHg1Z8oKI15EsnUqTUy2hLWO7cpqLE'
    b'2mZ1gCQmfR1lY77WLxsq+JVHt3wf7dG59SS+solOaZ5byK3z7Qh9e4G+rQJKxcbzhTVouRMB27wqhNQjX1KSnSBseHz1wYI8z/BV'
    b'oeiMOWS25RWoLodgU9Bc57ENBxoyUMiZrMNSxLGEnM6V19xOl5ySSvfZSGPaHKCa0YbHuiQhe+4/EkJCYzwkStVo+06vBVcMjRou'
    b'dZCjIjyp9ryy3vUzRLjYCF/a+OYcRLjTXA76UmtuApwWWVbK6YEWWdNbk+8hUk4JBl1onbEUYjXQRbdZjjklhwrvmrY8t9W5Vdhp'
    b'8wE7cWO/nXZlfjMRuZhj1MLIO+sqDvuPivfVFLeBAAWOAI1uh5plHngecAaUP5D2nE9Fg2kCpJ8vvhvsIYntvgWbEA0Z/jnjSNYo'
    b'nxWwu0Yi57Y+t0cAVJ25hgLm4zI7w+NdXV4bJXsBP0qPAEUYb8W7AIN+qgCelDQQC4YcuGkhT0654prvyyoBHfenu+LMZdvOQIgC'
    b'AY5GUwdyPlBFiqMjowH9cyAnFIkZjnq6S45znpIEOl6FlX8ZvP8J2ld4TygiImdZNzeZtnlQnx7r5GRH8xsPIhmrhUIJHKAte7oj'
    b'xojqxgjx6VNx/ZknzrAhO75FqfWycBWgC1yLQ1hxdCFtGugSoj2sISrnGA083BNmOIS//slCzSbUGNCJA8P11u9yatBgvgwBBmue'
    b'mIoDFHFOrUjmYWiV53C0aGQY8o1tEF06O0gz+dm61p86HtN4zzq0OZE8l0dq8GOkJ1Z7MFtidPClYCaUX2MwC8csW8ouNel7VqBQ'
    b'gEHn97Zfb7aELYp7C02sbV/JETlNIwfEWF+XXsBCkABNJI79dzOWkILkbw1rkiNpXiyr/lVWtPh7phpWrhonzMPlWWR0v8PU9sUy'
    b'ZjYl+5leSH4mnKFKUATLkj5H6At+yST0Ao55hGpWy8MjfRQPBq7ySMonree47vMheeswr0sMM9f29HhTuUVySJS3UWtVmLerKfmd'
    b'lddCySI2uv4i1eBgxNChhwXJathO4BZ/hjhGB8T0h2Mz8ORhWCQMY5Eet3aOBEZ0grkf74ceqaGwRfKv5nyCg34TxCtkJcFPL9im'
    b'57op66QqmVZP28SogV+RJdQFeknCnwtbnW2Xt2d527O2IjAcZHSBC8LNPoFz+lCklrWoUpXaFmdXx7ItXdtDngIYZQdmuG4gCkdf'
    b'kN2rOiJAPgV0c4jrmQIXj+mBvuSZZVqGrxIUH1TT5py3Sk3i38EJOcMu4IPWtxsqHl0vIb6B6ClHB4WghckF4dzPUldohcj/c0hU'
    b'RTS3JakVYbW3o5kWE2MugWfMPs+npcMIIsU8zwKXJ1Iprq6GdBlrXX6jFMgauXc44lk5xHU9n1Dq5xzw2WLRiEdr0KWSseZYhaZH'
    b'lKilAGPptfLH8gF7gbalmpG5+T2G1C8CKldJGub07Zpbf7OiFLZagSONNxNBVKCiNPsgAex7DprcGqHC6zVZYVTAWeg6dzlNP3DT'
    b'Rx/NGrxLcGQNZKVvcvA25CkjsSS9Sc4bLU1dFXfrS9CemEKt0OzqvCWv87Dgj301IukauJrBz8jA+gb0U+GDHAW3Orp4UsLbP7Km'
    b'jg5YCI7ZAKJYDFFRERggOpKioGoeZVi5rUk6YDsQXafByqFv7KmzhnAdRZ1QFw3lTClVnFgPmacGQTTNy+ZcU9XAOTuxVi2lfC1j'
    b'j2KjcWBc+wC9i3sfGyU6H3AiZquwilS+C1ZUM9ETYcV9QcHa53XIWpU0x+/v03dVT45juTlQAB6rlzaRcryW66wBp7Jo3EBBLg65'
    b'Rw5ycBMtcS1XkiXKLfRJ8CscZ67A6UwvoYYf5v85MwpZg4gLenUk62K2a+QyXw44XcPjfrkbauWuulgHh7Fg4LmvihdSNFeTOSxD'
    b'nOqmAn4RK6vdTUq1hR/I5+R+jLrOQ30AwzBaNcvT8ewjYTBVtehjHRMxXWma8BEQe+vWuISQ5fetVb3dOWQz4XqtBoausdr1VTm/'
    b'aCrfv16Q4PxhJ0qcoiIduBFNJ8rXPr0wLjpn7vQMEajNKY8eyYMafLzeNIFYMzTuK2s9ytjTswXP6jf89ic2AjuqLzsgT1Pen37c'
    b'L1aSpCvd+xv60c27B43RCepQz6tsvHAQbQLLcU1NlI39iWlSh2Ri6lTw48dtlfpIx6RjrsmGyf8LO/oKfQwdA9iKB36HFJnzMr5M'
    b'sInN0GppnWjtKkDRQupi8bsQ7GGJ5p8m636DxVhDulgJtTW6TtlichWo/aYXwq6qcSu64asteZVmE2tv6fAk1Wkg9OLVv/UVhJBf'
    b'lmBVNCm0u0BURYt2jvrsSPPKtZwPT5PVH4amkbNnh5RU4jLZ0DAaG7Ybm4b0FbDEbDOlvYXWcxCmAedWFRMBi2beb/pmERsMvVl+'
    b'o/3gOfSGdKy9tU33JgjIXBky5W6m2rlQOrZ2haTJtrt2tIwb8ZUj6+S+R+rczMuBqQV7knnMJ/lrNxM+KQmzvikgfCKOebC3ze5J'
    b'zZi5FPfCgzJagRKHk4p0Hb5JqK4nT1EjX+XaWIhAyAqsC8QqFUanXCyxY1njG3i8EZrk8KQBP6IaRxpZdBcMeALzyeDyHbnSteSj'
    b'7Vd9SR7ZReYreZf6dpPyssZEHSbXXWrtq8g6BtIZh0b+qSSLek6i312oLy8YzbOn9x/37w+EcTuGHcL2ELO+OJmz0rcmcxZtvipC'
    b'pdpPXKdMShSpml7FTeRadyVzw9pwLCUdU7mSktBNOErvDp90QSldEnlRHEvZkkQTfSfifjF3390ndqRcAT/izV2hGekXzuJ3D0NL'
    b'KJobj6yI6ZF+v/IND6rysv0qgLu9a0j4YTaGFqF+HGqdot+YTg4cbpjUPGJ5z3qyopa3myygWvoqqOQU3ISab+ztWta/+X8meAge'
    b'fbMt5imb5SpDmYXXTQm/chnuXfqXKnmDXm4liC6C/m6TbCiZ8V3J5iXEasSA9E7P+KazCr9Jebfhri7YTr6hInc7rK0R7h13tJ5s'
    b'69l2M6oUqiqpb0Nuu86edMFoFfdL6unsCN7N4zWK8T48h4K3o+2V0mI4DvE/Vky4j9K7JuFwQ6m1g2xz+tsSvb8sLUCqLvCgi/Mr'
    b'EqMLOXnmaLlosI5mNMmHgykx/YXY6Guh1vpVXqeXxvl8OfUNfH2Zwe9+zVEGD4fade+IyZ+LaZqZbHI+xEYGl9/vq+nRGgj0f1BL'
    b'AwQUAAAACAAAACFcpb2XRgYMAADtIAAADwAAAHByZXNlbnRhdGlvbi5qc51ZW2/cxhV+D9D/MGIAgYy4tISgTbwbSnACGw1QN4Fd'
    b'oGgFPYzI2V1CXHLLmZW88S5gFHLhOg7qBnZqG1IqN26bFn1wY8dQAP+aPmqp/5AzVw73Ihl90Go5c+bMuZ/vcF3XQ+E6uvkWQs6A'
    b'EkRZkUTMacFzlGeUoTiPQvgb9EjGAv3lckr4Px9tDxjLs4qgQ/Teh8OPY9dpD9KURgUhWYPlnU5KHM/njFmRp3TxMaCIE5aAAI7H'
    b'RUnayF2Sd6HRCC1pDh4qCBsUWSUuHrC8h1kShfAZda+SOMGu4/aSrLGXxKzbvLi62r/hIZzFSKx2SdLpsuZPreW8SEASzO9vprBC'
    b'I9wnnpREGSWh/RQPr4B29XvURqOXx6RZKa8Op4ShNk7TbRzthPCFEh/RqEviQUpivZBkMbkRrvqoX5DdJB/QT3GHhI4DdhsUBQgW'
    b'bm75qIeLHTizuVUJlcGdISUpiVhehOvGuL8bkGJ4Xa27msDSpg8XFJUzQGLMiPKH68TJLkgviYIkDp12whriyWnJxW4SxyQLWTEg'
    b'aoUSdolBJIHLiOuAp4jjO50iH/SB1TwSXCS4keJtkgLh6eMHk3+9RJPPvy0P9idPD9DkxcuT4+e2A7htFkosAwUiLSM32PlULGEp'
    b'WUhG+ziTN/M7Azbsk5Dzld80l5bchPWPIDS5k5z//eG+05KU9eUvFfUZFigPX5ZH+0gaAm4XbM6gn3z+rDy8V9ELleYeSHa5K/p5'
    b'mjCi1BLuwP0+yWKXCyYNIozntXSmBbjNSOEKYssPXUyvmCgPXS9c/zAHb+PMNfasskDZlGew2d0j2zsJuzKXpkqyQCQZoXAzXN0e'
    b'ZBFPToTh3y75FGcEqhgvYUjVA7Qg+J239/JiB1waEbSOAq4NhHJGmlnO3E0Zx1sqWcf2TQUBY16FnKPmJpmBQTsvLuOo65I0XCdp'
    b'UJBevksss8eY4QZNk5g08l7CHM9r1XK3dg0X6Dph1OVC6YukpaFEhjRc5xvTGe3xcpAN+falosDDoF3kPXeW8lKaArFQTnMFrUJX'
    b'RJEfBAGvIBR86N6US+K5KT6DdpLyAFDu9caKDd1LwDPysiTWIgN7DM3E6ZMC7APCRUSUDKepto2jNkEC15n8+9vJF8fo9N798ugh'
    b'Oj28P/nHvuN3+NbbvJSmjXaa74HtfIt88mIflfv/ndz9uyINaJQXpEGJMCZQb7Xq0hRQpSOmJDGialskWX/AaChZyQfHa80XuPzq'
    b'z5NXd1D56E55/FRfD6oSuIn7mFuT+4QLxX1fNFT1g9W+iBXOBuJlKj677wKJVS9WHFR+fXtyBCpKiXySWnqNa/qRXZwORNuaNjbv'
    b'n9KanLIBfQUCPYICEOSQ9p5limk9jw5Ov7zDLX3y3a3yFZTiH/ZPvr+vNRZp2djOcREb55SfH5z+5RGSJ6EkPSwPj42FRBBpW6jF'
    b'fpHHA3DLdpHvUegqln6VhpYOAdmFrp32N7nsW0BuRN5a5C0oj0cg+6s7k7/+EZ28+H7yp8dKIS0Z8BTKnBtjQGhF9WyQ4QynQ5rQ'
    b'RVHGhdYxhhtt6PZJ1kExYThJqVapVdNa+khpZGU4X5/NcMFXexiq3KaoQIkqQsDct8KP78FXOHKd74roak1JvEsKnjaV0GrBmaFU'
    b'2tBQhX6loAp8uNJPPHn7pqND5O4PYGLe9b55XT55AN3+VnnnUfn4FqTXs/L5txwRPDw4ebHPl06eH5T7R87WZrI1JayyjxIObWjf'
    b'778u9w9UpoLTn0+eHjm+ohJ5qqXeQk2jwfwES5Ps7DpW/v4/IkkOX0PQn7x4zbOg/Oqljp00a1DGj+sgO739RXn32endY1SrgBZ9'
    b'PmCQ9lVySZOBKkDGLwBcNHl6aB0A9BJTk1uw0E0oRMYQUgbHc9btJei4UZrTQUHs1TSRfcsEekzaeJCy5lTajed0syQDLCW6g897'
    b'DTU9TUFZviZPS9h7FbMuRMoNd9WXX5PMFTtcfRqkJOuwbmNtqol18z3AZHsIWqfL6TbFkS3Vz3wEkLu2H7RTDN28L+AM76kdomgV'
    b'XzhQa+w3k7a7xK8JAPC4PO5uQvLU8dV0o/cdR7f6oD+gnJHXGo9rkos2G9oiixWo+shZkYqvrHnweAGeLQsok7VdCfSshrEUhoKF'
    b'h2a25IY8KgAouBtv88lD2j4MVyXQnFmv2V4xsJG/mFz0OgCBKMWU/gLiK8AxTHPSKPxErKGVHSYwT1zjXcutAx7opRZ4387jIR8T'
    b'P8wHIkM/SvmMdg1o3JpF23nO7GFmqr9C4cQ9XhUlHZSlN+ApR8QqNrlkgVz0JR8QD8aAXkPssLzvm/sB1eYp1I2OArZq4efi9Poe'
    b'WBiCKskyUsglqFtvdhaK1aqSUuWhO8ut8a4HoWMEX/Ol1LP4Fkb/3+bQUjiCMMCzbnzKhhBPnwFVKKjWw+DixYsgr+OALNchD7KO'
    b'Oj/DHlx8XcB74+OpsbfmQj5V1wYLF3KY3OinSZSwkG+PRnqMtg+STIateQegx4bRSJ9uacWsGJUvJmBM7bwL7QoSV/FR1pUT3rxh'
    b'CpKIUohpXymvL6lXJwVrxLuCOSMNWl5GS2cMS7XtBdOSfV2E+9zkoRYGHORqY3Fn6eH6n1+Xr56h04cwaB5wB1picrIra2t88i7/'
    b'dnvyzT2+D61nv/zupTqu1r3pDcdUJmW2emlSwnlodlfv6ZCu5q05bxmqNyGteqROp7uZ8IJaEdqw3C8ntjlVCpmsWKs5lLML7dHT'
    b'6LykImc0WhIDXPVyyryeUujwE44C58xy54NCyWeHDEM1c63MmfRmgf6GQPobTrXUhP604toCbRg4qIlGI8ep1LNfSIEzQQZr3lM1'
    b'myv8sWgbSjxoH1OYWIS0fS9fsHlDqcEFo79OWNedOusZ3LWBzp115xkTcIwAfEJG0du1GS00rNUH2W25qsubSPdBVH9NBzbR67J5'
    b'WhZZD1dBamthZQ0Yne886X+F4wEPRnmPNOQkBVEBLDmb1QqDCV9VTfWD4P3335t2FO/oYf1tg5G77Vr9fn3Nm8JxAsbZt/G3mrgP'
    b'1QZKr7IKYCdXLDNGen0GwEJ9++B9/W1lZSZ4uLxhJbglkNiSDcfbBoS7o/f0vabFBe/9TCLHdpqDEGr/HcHgnbXV1VXvgvjUDHSK'
    b'K0L7UrX0QQg87VuNjVW/lV35N17t8Vc5QNjV2U6o+55phAJZ6mbo3az6oih0BYHQoOxSlvTEYH+FwxfXtFMAlDMXMNJ3Y5IybN+g'
    b'CqZyaq0wnQO8VwQvv85AIHCrqWs1BawEzHd5F2h5dSUARVwngk604/j89aAQTxwXUPN8WoX1VcNYSI/pMIv4IaOzbnpghvo791bl'
    b'g5YyxLiGIhSADJTxq3Y7GvFl2YSvTW/WkMiNxMKu/GmKid3OL9e2JRtWDE12gC6L8cEMtxlw4CG8hxMpUxCBJQw3E+wErCLCZN4r'
    b'V+sNBpAI6xiW/MHwtGZxwdBYXUSyHqityxYqZd954QICLIIqGgRDTA4jOmI5Yl2igUsLJYyifC/jvVFVWUOT8dc1KVIZanhrFCJ+'
    b'AHAmx/f44P7keXl0C9mgpjy8JWSYPLo/ufsAXaZRBY1OHz4q94/LJw8Cp/7OYAxIDAxoBZ8ww7iGflXmiE9jjtkYB41A7gyQKV+X'
    b'46j4GnAcAA32sviJylleNkF/RsyPz71P/VRnrrMiW7bRUN4ObRrGJ4MP5J4OnI3gTDSzvFxH4fyHBpxktMLhXhUG8/Hdoh6vrzAj'
    b'fA4xUEizia8AXiSpJx4FNFJ2Gtda25SffO7C84xXRWrUxRlgFl9z8VpnHJPZe9ZhuFYF8OxpwMvJZzXqhaQwWXXnMq/GpjlVdlYV'
    b'q1S8Cb35ycj8ArP4519DIsEnf3VzTSj4yTZk+i5cUKv05wYSB5j/90QOKA2O/3LQ24Z7F43Eo9Gat85xwkxqB7mU2TVKGZ2uDuSP'
    b'zEargkR5EVNLNbUSUMB86iFcl/9V9kEsi/loeXlJzklG/xoZ5FvtGRAvnJz3+/ybqODfpINtBseaPCP8qJukMTe+fMR6TqZTz1cE'
    b'aG1uOnKWc3yHZ56zNT47uNMcx3OzqA2qQp3hrzyHAWRy5lZEthJjj3/+5K0fAVBLAwQUAAAACAAAACFcGI9+xjoiAADbVwAADQAA'
    b'AHByb2R1Y3Rpb24uanONfGuTG0WW6Hd+RVGO2ZasanW99OputQNYmCEGDwTmw+4qFESpKtWqcUklqkrdEl5HeAZDeAYIYC4emlnb'
    b'a+LCDrNLxPaAAW8s98vuP5mPLfV/uOeczKyX1IaJwarKPHny5MnzzqzeuaysfvvV6rt79HP/0flvHimrd++tPjmt4+/5JyfK6uG9'
    b'8z/cWd0/Uc4/ugdtyurOvdXte8s/v4cQy9+eLP/tq9XJ56tPPlSWf36w+u5UWd1+eP7W/fO795bvfl5XLu88ValUle6BcuMpRVFn'
    b'MVPiJPLdRN17ChrccBInynTkxCxWukpPPXt85/zkrrJ89z/OH5yomqKuvvvL6uFtfFq+9buz099Q2/dfAtFqfy/F4M0iJ/HDCeJo'
    b'6LqmNBvyn0ZDzwHGU8a8l6cISxMammICjKYYeajAmQh6Vn/8CNZP0393Z/mvv8tPOmROMovYL9mCwz7rRBELXn+Njacsoq7XDRx5'
    b'1Zm//uLk18zFWV9/JWJxDH3rPdeQNmx+buEG7PXX/DHbMN1LzoAFfMLl6enyX2HLTr5cfkAsWn17b/nerXRT795dPvxiQ/s770v4'
    b'/Lafnd7OTzcOPRb8yhkTI24oXrKrqGdfn64e3sVd/+oRjI+G0LZ8cG/5/ufnH3y1fHhn9fvPz3//GHrGwRS6rr70iqrczDM/8JMM'
    b'ZeRMvHCMKN79EsXqwW2QMxgcL+KEjWE/XZzym9vn73yLrQlu8dBnHrSuHn97/unHBeT+eJqhHjNnAmDnH/zu7PuHZ6d/QJKY51Pj'
    b'6vOPVnc/5Y1JxNj6ugJ/wpwIQUGWT+6e/+m9s+9v0WQw286O8ooTOUHAAmUahWLzlOuMTWOFHbFoocwmfqLA4pRkxGAK54gBxkPg'
    b'aODhL0BjRwzUKl7kHGPbFEWuDuiHswlHiD1XHXcEtIACofak6sJnhYVW5tpCe5PUq9e0a/Pa4nK9qWtmx96eX66bdgsbbH37zcv1'
    b'jkF7m+II/UmCvHLDMPJixMCf6mNnWpniu5imUq/Xp1VqnnQPJvUkfMGfM69iVKv1XwOWiqqp6aOiVvOzDB2Xbwi1KcoA9Hy3p14y'
    b'dNOyLBh4SR8YDZOejDa02fhkdRp601b7mhh15IcBS3Cc1bAMu40wpmEwq0nQutm0hvjU0dvGoJONAyliAQ0zbKvRoklcs2MNCEHT'
    b'sm2arsU6tuNmwxLm0CjTBACCNWxzwCeDSTu2SaPsges62SjPia7T0pqwDINgdcMxiVjDlG220bCbeRL9wwmfzdZbTsshyiy70+As'
    b'GTbaTZ1m6zCLwTgadpOzOJWUaRgsKnz3NGXoBwEpS3idacqx7yWjrlFNdyBiYEMmytY+DjqkwSgIXXWrxp8EomptSyVc2IO/+M6x'
    b'Ygt/ytq2+UTQQw/QsXOwxcm8WST22I+YJNYNgzDSBI0am4OqdFX1AmJRKX8CtZNwwvKU0hxPIlTZqtHMta2LSB6Ec65o2rHmaSMN'
    b'TBOLfCfICOXS3kvCqRb7HtPYxNOYd8j6IPukAz05pq8p/9Cd1461f+wuap72T903a6O94nJpO3s9nPGf+lrvH9Lff6TfOf32NZwM'
    b'56jWxHBFjixC8t83BYY3YSQnceNQOWl5KC0fhsqFVTcyKpkNGHAKgZBb0YWcmjqg0AnbxJ0IrGG34iQaaO807po6WbdnoshZ1IdR'
    b'OK7cCNjkMBntUv9NrfK65le7BzfSlfAZnK5/+aqTjOqvvHjZ3CHYvRREMLoHsyxqEYdzw7jiVLU35XsM5syp9uWgm1X5BPb/NbTe'
    b'wEQFBAcWGysDlhwzxs16chxCZzAKZ7REYWjDIXUKm8o8xfUjdxY4kRJzB1J/qkg+8qEyr2oD/gTTpBRwEDcK47g7haUL6YvnWrzo'
    b'dwtme08sFX3B5Xheixd7N4togrDr1P2Jx+YvDytOPWLezGWVylR7A7hKc1Sm1X3+8Eb1ynT3jWqJkJH/EzAcbMaQF/mBJsSip/fT'
    b'R6tfrXHZdHpB2NcG4t+R39cc/DcDNYqj0t0mi0OiDXtbbzRoj+ttAO+RpJZa81i0eltM76StZmGaCwxGkAiLEY8cD+zQpYHuNjxT'
    b'XTMZ7lxzc5vG/fle2f6hsARMcedk0eZotdwFPS/wOeqqRr2Z2Wua9Ak22IXoJZxJEpO5liy0xE8CJiyyE4Bb6qpx4kTJRSSD7haJ'
    b'1hTgZpcP7XZVeFGvJPOavZvMt+21FR0qbuCA/KrBZNuZTMKEwnf1YH8Kyqd4XfUqX6jC16i8lL5WkkWtBQZf+QUY7olX9EuptQ+n'
    b'jusnwKN6s11wDTsHP4GbZr2RcVPihJEJKLxCwxIaRqMSGoVdsBJ3FEbYSHyA9gPoR87WtvZ3EORgf+ewuCvSIkbg13pb+/FRnjVj'
    b'HgCqEAOx42dDmFpXdKXdMRWrowOpEBh1VX98qCoO2M/tAHODrrr8P3+FTEmE+6vbf4UYFgL+ehr/33u4fPdfIGWDRA7yuZPVn28t'
    b'v/hBWf3fH1YP3j6/e3L2zUNl+dGHisjFeJIgwQkbZHdpZnhbWf33l8uvHyLMHx8tP4OeTx+fPbp19vUtGKlA3nH2GLLCe7dX/3VC'
    b'aeI3j5Zvvb189w7mh7DhHhvGB/vAbHABiu/RskdOEKrI6O2m/jNi83YLH4TzNk18GTH/cJTAmw1vgIH93JnFMcT4zwYzMKuJ9/fs'
    b'yCex6qoW7t4On+Rgn8f3P48cz2eTRE4agUqw7UNoBWwxuFcF/9mm7QcNdjodiMcQD/WFw2HMYHYwHWoRsGU5HTZcAzRKYM0h89iA'
    b'6CrSc7CPD05Qpm8YQKyzfRiExxvpM1oQXLpikkz8W+aPUqK3IFQdlEfqRFqRFGig7dqS8evWPgsCfxpzbbIbba5KJkS7SoQtJkop'
    b'tECULzVqFgWVS4X1VNFSCVcL7vUaKANgpH7lMPI9yqV4qKzQLimYbZBD9WX2rKHWjKeYSyG058fuyIkOsdxAMhBzBzsMowoYb5Ct'
    b'bUvfm+93W234qXXNdpXrYH06i0eV1Gdsg2fQKQAy6KlPGYfdBE5r9WZD28o4DXnBlvRscppFFxDsLfa7Bv7ANPamaYAUMKE4Tatt'
    b'0tNPnIbbDmJJF9AYumaYbQ09G/3KZ7ulQQpDz5ZuZM+WrRlGi54beid7thBep+dm206fWxaM1Rv8uWmJZ7Fv5VURUVq62ZlyVVWt'
    b'mV+PaZBggGJmooH6X4VlSjFTfhSlUW9VtTzUJc8btoaQF5raVmZPuRBtxxCtTQu7pVSEHcZIrUc4MAzhD5Z8aMiHlnzo9PvgIDc7'
    b'cx6B5RjzUxy5lTnySx3Xw4pQ6t8gW6a8uZTLGHU0S1vVvZtSg14bRYwpkePHEGmOw9kkoRqDA6GqLEtgMQI6pz5z2VYMjtll/hFC'
    b'wVqO2CKM6uVtxTTIBnYamtnuaJ0m7L+mYtqrQpQKfZaug7pAt9GBf3Wr3N+Q/aZpaB1b68jenM5wRs5pExoNS2u2TOBv1rOgHqOj'
    b'NTr9apk4jENgzqbW1qymplL6n2IvL6SDuqLZsCAgq9HW1gZklqKhW2Apmu0mGgrD3GwoDEtrGGQomm18Qg1uGG2zPUDhtDaQIYba'
    b'HeBYU2tYpG1t8YzDW+3B0O3gcFPINofGCUyEhjXwZ4TuOKzpDTl0NbWlL08ZhtdRAqZzDNyOhdWMp6Ju9caMzVBUoDmCPmcCEqL4'
    b'Ywcs55g5WKgcow/yZlGuhLVRNppWh3NBQ242bU3FSorYfOxsmhd2gjABF2BDDFtr6uubsc62ptVAVhl6GzkBL80GvSAr2h5zhi1Q'
    b'/bpdzTxVPq6KXWeCsZlIe4kAMHp6h5A1ObLcC98dDiV2x257JqMCUpN5FmuqlCxsUXyX8f81nykDcGeoVhMs2g2xeEZaOA6PROUP'
    b'kkjYl5C2JvViLlY8PLZZD8E3IK+RaS3Qkg7SJVkmlJEkCT1AE1agNTSVl9Fy/S1jY/+aOnKlMxswoKh0lO9bQIQNqrrQbAs5ntFR'
    b'6kaTkO9f31oaYIO3sjtt+E+DpeG6CoTb6LyamkXq22xp7cYTEJY2PYCcHXadM6AFm9nRLDJTTUNrtUsMbIBpsDUbzZXW0FEIMkKe'
    b'KmSWBNrU7Bb6VHhu6YVnCK7Ei9ksvgAUSpJrOwZjqLmZuHLegZ21wUnD9LjLmyxUYYdAtVoFc/kmtdtNrbNmLiFDRSowcyv5qJwA'
    b'r0kdCZrgfUNr2yWegWH/qTxDYSE3geyAl5ZdfLG5CXV1pzEkG9i4QJVd5wgCCVTmFLWpmWBtdEIGNh4IscVzAwVGPKPwcHvBWo43'
    b'BDttr+tvejoD6ppAmICK6yjuLHGOnQVqdsQCWBPkrA4kJIEPqbUSuxE7JsgRw8KW8iYknvFGPTYtFEJQERPtI7CgUXSp0GGQpHTE'
    b'/y90UlYDfFSrhS6qudlDwZ60mtxDdXJPZofbTLvTcFxktN64yCOTBluNTZ7XMmk7TQ0ssfWjOg66Z8J/KNdk8lMp4nKPfWbHlP16'
    b'6ix4L/SgVeG9qScphMS4FfNur79HoR1yaNLV9yYQh9vwU6ulMZvTnexA22UzrRYa+h6N5uT22p3a5DL4VKDWqLXrjUK1sGVlTaJg'
    b'KKOwi60QSkcqrjQVeu/WYMgMZH+zUZLC8i60wYogr8Fum2DFTRv+a+kbLPNcm9eslMloeUsm/kIaIwaryamUiS4QbCSpkd4WzxSj'
    b'mGyIUba1rjovOC7DSuconE5ZpHEtIczKkR/7A4iDkxFE0YcjcnwhRiqRP67nthFCVwhwez3MNHDJZFYNWFHhpWXIF70hX/qaAu72'
    b'Oo4FHYMwr4MCb1jF54Z8NuXzejaD8i1wtCnmxf8bmcjyEIIoxdogfwBDhtOnvzxEM23b4ic7Hcc1IbRLTVoeiSWR6GKwniJDJIZn'
    b'ujYdJrUbnaHDJAk0hp+jdSw67Bq4LuMRoV2aCDgFrg85RasHB1F4AckSLwAmXigjNRouZqQY2cLUsBKjbIh8UDN/32jv+aBkQsfm'
    b'XYjsahX/Z43q5Za26Fp2jTSGEvyKvwPN7b2yc6JgHkIB/2dWt9vVr+A5ndsaeOouzA5ZabuFYpxmPC9E4STZpqK8O8IKQeJcZ7HC'
    b'RLU9AcFSAILHWF54DHRFzBlfnO0IRllAAjgN4c/BboJ5w9jbBi2AXJ2eG6gRFo/J8RnCRHq2MbKwOYyFwW9bPDco8RDe3zQsCADo'
    b'kK/tNAdtZOpagAExFEREbUIEoa4FZlZO0ObPDR02Eejgatl2XMctJgN8L4gRXaXX0zWdKg5NbRtMN+51B1o4eWBUsQt9JNYifsRY'
    b'IEr1AJqSyJnEIAjjrkqPGNhWtoED22bHrqbmBOFxtS3WRssBTjffzIwhGRSknJuUCwISWcQ2gN2YC9gYyrZQ/9VCnRM569idltfM'
    b'1E2OtSA2MDHwgN2wKQ0UF1BIfTodd6ivD2raHR57w2RtPGyHQflaJz+v9dqetz4W084mJngQnmAQC+6e11EVLJ++8xkf6+pee5OR'
    b'Vvd34qPDA3nGLg9PCICfv/Oum9klDl4/hh0vXCfYewpvMqC+UnFAU9xkDjCTGZ4dOxDvHPGzuSBmGiYoC0xI0obEH0NQw8H3BB66'
    b'wgNt2wb0h5htdhUdcAUsomsG8DwByXCC53BC3uDH8Yzl3iPmhkcsAnVNpxo6syCRr+lcYcgvwPTAyvfQ1LuzKA6RJBBrRe9zVJGX'
    b'LmnkxxC8LRAAOiGt8vm9BHwjyp/HUzxBxNjxJ3y9upwxYpAmg8H3XnXo1BIWGbsj5s2CfFPEsEoPQ19w/CBPNN+LQ4YriVkAJgmJ'
    b'PeDMrwPqaHFNNFdkfzUbOJ3RXQ/ZoylHTjBj/FIVYs3G1PGI4Tmwc4x4SnB74t5KevoTg9hM0yslY8F/L3RnmOnXAeHzASX9zy5e'
    b'9CrqNAq9GY3cxjq1FD5/qFSe5oP/+Z/FSjwnAV4mdbCs3qIq5HMvm6YIAJOCnZgxNQ/hQ5Yc/eK1qy9B79a+5x/lDA2WgvHAoNAY'
    b'J84hUxXEvE1b2VV9L2Cb4bYhIBcoDvbjqTMp5BFTfgSVPzZR/ud75dWfW8qrvwDVA/iD/ZEpAJTl/R9W9x/v70DL/g5hLM5IYubA'
    b'tsSbiElmsTy/EW8H+z4g8gVhtKAU9ICbFkkEny4GdQryURtI4vYkTCQ7RFNxFtAFz2OIg4ZLXPTvliJPTaXdqK1tAvExLp43CYac'
    b'ffPt6iHe3fvy7JvbKmITN/vo8lBl4oxBo32S263yItkUq6A+npgJNmzVcAC6AFrzVjU1cdhWJLdMJOhNAqtGng5mSYJXExZT4AF/'
    b'UXOQU/A6TrTIOCaGil2gVXKOdbmwHvztj98JkpSz01vLDz6lK5MPPtrf4dgvmFLiB+uKhxMOhL/eweqz09V/nSir77/EYzfcX4mD'
    b'OJtnO90NPFienq7eeV/Z5xqf8Q97gWP5243EdNp/4ndIrdwkIKuxh59P8qf//WR/h8OkrN7aIlbzufCYCmn6keVBfM/yC3x0B5Z1'
    b'/unH2co2ytvWvsNjt3TB4C3B7gnE8OKGYyaOcMvaBHvBAqnaI+vg/O33+UVEZfnvXy7ff6ysTu6sHn8GmmqVlYu9sVGzivhhTeCF'
    b'CmuE94O/3fpYgE8z6ZlFEZ6Trb7+D3FAmh6Afg4SMl0zBOCmwCpx95Q3TAerb++dff+Dwm+dAq4PV3dOJJFCc7menL/3IWodzLH6'
    b'/FZJq/EwOSVtBHFC8RzZNNtKo3PhMbK8NfrJV6vb/5m7Cbx693N4SZn73b3lwy8EheoBD1E28tFFC8+idJlE6eqt+6vfnip8dZz2'
    b'QUozRRIHOghPDqMcKVkjNndtMI89CqM3UUX3XMFYD0O1JB3Uc1Bgek5yEjxTidfsKMnxBvkW13wKYuV4MZdYztvlN7cVWArs5tnp'
    b'H7i0lhg4csA9olnbqhVuA+cMLF6G2sqzKWdHyxxKjQHZXZLnQYkHeJU1s8ySFUfF+B8S/dINBcNsKqalbrKf2Q0PQzH1kWHaeXuM'
    b'N0QpzNiRgFIUcBZJyU5BzDa4BrRaLjdmFzoJoXU5wyF0TogkaNTys/uZ1ZDdzbPTe08yF1KbU9JFwwahmOaG4Yl1ENLN8IPS5XsQ'
    b'iwdfrfBS/cny9x+LK/qrB/ISBeUOb/1GOfv2q7PT26tPPkSggnbgHY7lZ3jLQ1OEzzn/FwnJr7ivQSqrP52ubj8U9/7P7/5FzEZW'
    b'LE944I/9nHWk1yzKmMrbLhioqr2Sm+2r1brjec8fgdF8CdjEIPqrqG7gu9dVTeEfDsj84wpkOrMYL0PvUltFZkhFzOBgn4zVRyME'
    b'XWzjcHJgT0ZAIGJwAllF8X5U7BxRBvOr2XgAo4IQcr9rsP8QNmFs/WLCxhU1OrTqKOZ17tezC3EYVhe8uD9xg5nH4grhrVbXchFq'
    b'FxeKIM9M3BFkBTuXleVn91b//ZWCsTS/u7P84LZyfnIbRElZ3X68evsEbTkPKEjEIIj701/O7z5EWwwCd0d8v1G4piS2DaYtco1I'
    b'7ucufyNUnewLwF5L6A5jgfIS6AZug7E7ZKkUFJk8wYtYKY8L8xVY+fRmXuLwajFBUdYYi0Cyj7ZZKexlfMFeanK5fJK94q6sHt5a'
    b'Pfhi9c578PQRWBNQXVLzu/eWH95Tzj89Ofv6/2VMV5TZFFjMXgOdAozytqH4TVO2deZRgdUP/GRRZiOxJR3J1bQqNWsvxQ1prBce'
    b'b8A8hbWP8BxN44NEwaGQYCbhFD9eidIkE+fkVYOnuzwnr4IBYU6EYFgXoU6pUqXyQhE5KV+KODeVqJYUixV7ucLEXlaY2MsVJvbK'
    b'hYm9UmFCFltKxYm9UnHigvS/WIrYK5Qi9sqFi7318gMWgMBiVTbxmfFcf55wWcsxm2fmVZnrb0rZn8Yx9Wg2yV6m/pScb1EzhOaT'
    b'HOE6nsZiEYyBHxpOW5rDhe0SU9YpWwROXm9KNSytOT0bQizqTGhBdd6ao14QkV1JLZeC0pvJnLa678X1YRg9D+lspeJ7Gs8+aVRP'
    b'Gg8BOoW97fn9ap/X2m4ANKj9LBntlgCpESFv5sx2WlLKfRRGUdl1tsAphT69+nPr9WvP/+ray6/WBSDQB10v4vXpyhAhh3UaAnyD'
    b'32wGSIZy9pZC0z5+1ZR+pdWT9PG+3A7xlgswyUAWkVXkN1QpLmiYgbcsYBNt1ZqKuQ3GEv/zvaLWKtnXXTScXtOB9AZDVt99jJ/u'
    b'lRmX36S53CWgc6u3KRDtb2lPYGgPUPSv1OkjLJhdVcsX1p1BzOtjJAc5/uO7lI86/8yANkJPERS9HoU6GCtwMwoYBep9qbtcbEXr'
    b'AWIqsV+gwG/x0BN8dgqB1ur+rdLnl/zurVqj7xJ7HF0fmIlum8I2upBLkdvZ6S1Fhwg1Hx7yeJFHe1iz+P0XCM8TR/ySsxziZdsj'
    b'rK0MLyDVYNyMCIX9u7+TFjfzIet2ahQeX8OyUek7NiolyVCintbyxGz0klYMpRnnv8BfCAd5oQ+iQeFwqW/z6NQrSFBB9CZgsv4Z'
    b'KFn54n1LHh+w4ZARFzBeqGxEJSBl/FMIezCKCRO2FkohVL/4GR2oVMxZVfQxV+RXqRA43F3df8wVkeo56v9+gpxR1cx44myFAjHa'
    b'ZoG6qqz1pn0cA/Wncv50gZD0yPeXjE357UJePwQ/J+8bQm7jXlecJPv0EenU8IvJiTJygiHep5DnwY7gY/l2pjPxx/w733AoQIB5'
    b'z8jWuHIjng3om07MNcE+p46C1FDCkTwMHPc6RXrIBtoa5QIA3p1XaKx9AQXPXbv2Gh50+UQS4lFnYEjAoOCtTdCNjF4fyHcm7tqo'
    b'jELhn6Wo5kcTOaBBSAtOAlYYQwS1QHGmffx/qa7+FIw02lPLLMjw8Xj0Zq5SXzi2eCYI8j4lYVM0i6lRxwZZ+pXrxbY6ZZHoM1LV'
    b'RnJ8lGxRSstLMWdRDq7KsYCqPZOAjg3AL1VUqjnI0WBYEQT0iTOE4CHIgljuoiGlKFt+EY71WBD8HDeJkIMumaLV/R/QzD68u/rz'
    b'LSSZx4bUkcvNVZG68nRWRXDoW/3pEX7ijgsVJ4gi8Cs6aqrfg6sgUgrEucl6RpYl2DLiCgqHKxkZWxeXut/+TJa68+vbwlVka3/C'
    b'+KxUzr8OQS/Gi+aI4ycNLNTYN5YS0oxdVp2lLO3ruEsi6O+m8fTGckFu7NN87zAqFkxad2kiJpdZSObgcpE2hD3FQLq4n0RXP0sX'
    b'6T099C2A8mQlB8sbNgPH7A2E5MsGIbuk1gozgKXwruGXXRVLU3W1mhO7fEGkntXgq6k/E3V4ckSU1VxRKvypPhQOCX9JlKeg2Rw7'
    b'Fe03kcoL6X1VuxjdC8+8+BKhe+WZa9c4ur/d+ljduHKhwAV8aqGADt4R7yc4yTWsu8u5qAiP4Sy4T15GL8Glkf8IKB6FgUd0bKzx'
    b'S8rwuJ0G/4Lne6lkbIp3S5aRK/VRyuUrEEccU1SbD+Gz0LhQxsXY+Ah8EaWbKP88e4Go5gXIK8HYHVWBLSKlOUq/5jerVXh+CQsc'
    b'TIiLej3c/uWrazxPozcsl4BHAzJFTstPnHAlUUpxFYwtpM1518SHhxDERrxSJjHV+WcglRLFpYFBeAxj6ALR2J/gRxYSVRUP+iF6'
    b'kL3OvNAr0eCBvriNncvmC3Okfx0hJY0K7Eea8uvCTglNX2cxWIYNc8gbG+DP0gKPnBLzYbNWaW6nU/IEpPbr6mXT3itBL4jrsNYD'
    b'4scVxdS3K0fb+C3VZaO1U8E+eoPNM4zyaHfs0V9+kPSBmnAluwqE5clGa5wNFtTD6NoctEWtLXJ/DKJWgXb88POqivhGdYN77iyC'
    b'KCRRmfQWCvv9rWrJm3uqxncj+wsTGx008H0cr3lBIZn9wq0FKa6cwbhVNLgU/arc82DN/S+PlNwJDSVcZ9/8IM/BVn/8CIwMpm88'
    b'j1p+mOZRewIzhTlYQ8OCWgWL5mw8TRYYlQgHIeShDM4jlcKIHFzEwEG57LmRH3hg+VDa11SxaFRwXP6yhxvhDWVx3wOY7R/lUnOA'
    b'LQRo/NCKDKuq1MBUp1Yav+aTdp8OZNH0F/DQR7CIQ1jMF/8eM5W6760ZlSeQRwdYeEsYLAqY0eQJoAO6TIyVmifhgwgjoxPmLotA'
    b'5juj+mTNc8qBgprS4OgCH5aVlIG48oRCpGSmH/FiU7/ASmc6ZROvAuRqYmaNoFJhIjCpIxvy8XXfVEjL+UHxWjyJrX3kqrgQFOcM'
    b'fxyAU6us2Xqxp0eYeFcgPtIg/0uieIOzo9h68zb96lpFHSXJdHdn5/j4uH5s1cPocMfUdR2PADHScQ7Trcjlir3rbKGRa+xjtvjy'
    b'AK+C1gFh5LO4wgmpwsRFe4ODZJTFjxPKX+Mzke7ezK+Rf4uMDgP5iutrmMq2YjeVy5mrMrTUL+kaDzqKOQadnHUFsg1RR6EmQB9z'
    b'dZVeXdfq+B0mqXwAGxB0D4AxWKlPRqp2w9tVr1ogUQIrQUCwMzJNU9X4h4S76iWzZdk2/omb/KeF6m69nRY5aUJeG92EnohfQ9tx'
    b'20O80lpCa6QNnhODYEXOQt1VLcVWbxZZkjpiKXTcEU/pmLvXQH+Z9gh/6Vcv25YmVjsVwV0/tf8V4U2k8V9blvhTM7A0DrkrBtDf'
    b'ReoeTDf+0aNsxW3HHTBH1fATzl0e+q6tvt5Kl5lSnwaE08LfMxF/3iwk2UL6+BekQJ07F5T1/D5eEXcXuXejr0W7PrjjEne2jStW'
    b'vblr1pucwCkZqSvqpeFwYLfpcnWzyZpDR71ZCrukASci6AVoACDekbdjXTSb0/qEB9TFSFruh8QNC5P2jPAAvtyGQG/Z16MV2uT3'
    b'aNQGW5effJ4/IZnjrXJM8vDBkImaVP158Yrt/IBSyfl+XdcNMOlzCHyen09hcyeJ7wQQ/oB5n6fRkLWBEHcUhjF7hW9HyeIm+KE6'
    b'P0nCzBNmyp1A/UyxqbRkwbwGTKPn9eMwCmdTWcnucTx9Wbq+IhFDDLjNH4u6RQe5fCghKvyFsNgZT2nHEaDHD6oEWK0GVOWK5IVx'
    b'4Fxg0Hp5XkpijyMG118cRrlgYeQrEUPvVskfKGmIXx4UYj5bq4kTJH6gV0sPhTlCku90M8VJHAR83m5KhjzmEQ30QtNo3JrvCkz0'
    b'gleS/WA3h1xTJrs82b4ppymeA8ojrXWCpPucTeKRP0xEPpoLVYuRKgT7zWo6aBoWDvZ4mTonOMAYXvLKHW9yZhUFE0/a6A8OFk5r'
    b'n05FMX86etDlCTo/CL2itEG0rFyVVZ6IUt6w8RhVfBwlqvn6OjmlqrpALfSwXP7OudbS8f2OYqJOFhrXJ5tNhpCxxSPmFc8nxHQ5'
    b'd527Jr6tTFlEdgWztEl4XAEOXC5eCN8wVeEgP8fp9PxEIqisUSXPFoplptIhixwd++MZfnnhXY0vPCUvX17feJQhXA8D+tDuZ2iB'
    b'uWuLVQr36NcYBOkCIRKKK074IfKSFwCKlzzKVwBSqZRVSyzOiSMoeFy7znAju9BQzK9yFWR0jvx2snSNlLQXzfReXj320qN4eRR2'
    b'g68aVS2/Oelk6abIv0/aI/j0z0ZpxJQNu8mL73l9zFYrz99Lq8amVJYKZcf08CtL51Mu7Ou46sIi81cQSnTLla0VPNOFpoNTm1u6'
    b'z1Cuo/IbXbmFblxDHs2aeuytCfn6NZAn6k56I2wjJcRzYV7zNJWuf/zYLZLCDZJsJy78aGTT3R8iO3OQL/FPe25kF0HABd2sIuz/'
    b'B1BLAwQUAAAACAAAACFcZrCXNrkEAACgDAAADQAAAHJhdGlvbmFsZS5jc3ONVluPszYQfc+vQIo+KSstKzAkIUat+j+qPhh7CO4a'
    b'jIxzK8p/75hLAmx225ckxJ7bmTNnWJdgCy18IZnSx5ZrpQ1dg8jjPE8zxj+PRp8qQdcBDyMSpJk2AgwN66vXaCWFt47i+LAjw4Fv'
    b'mJCnhoakvqYXKWxBS1ltttugvr5zpvgmDILzxfO9CP95e0Ozq9/If2R1pIMH/CctmTnKirKT1WnNhHDHXLGy3oQ7dEQ+kvPlnezR'
    b'A169+gXIY2Hp6F+cCwxAYnesz2BypS+9ry5awQQ+Bx7ZYhGJ+1gHJNgGmTjcV+sZHpQ6CITRdTvDorvO9/fVx6W4YXiGib93vy3L'
    b'mv5Xw7WBphWyqRW70VzBNWVKHitfWigbyqGyYGYu2r9PjZX5zecazypLm5px8DOwF4AqPbK6A/Y+MfEK0g5oBWmOZg5NGMAiYQcW'
    b'cWAlDg0FFmP6zq2D1P8ItlAOKWgj0Uv79NH1cCDEgQvIydgXh1ngBYMhV7qBZ/VedrJWV1PArGEVxjRY0isCHeLdNlsQaPuMzQ9i'
    b'B9uuOCqrAoy0k0rDyN08mQav1lpOMO3yakf6uJzDcATPJdo6PJFOY1VhX1a4n14aqxnd7J0b14PV8sqfzEjmN6CAWxC/WXOCv2as'
    b'CaMojMRY51BcfEiyAxtLZSwneb5koUdzzU+Nf5aNzBS0+mSVrICSJ4ZJJDjs0+HE13negKWRy3Pt8qxZBcoroml7D8/SsZkejssL'
    b'fsRQjslBnm+75J4O677tudbWQ6MZezp/LplhOsOP3aOjhOcC0gsi4WcG2Cf9BKh9ptRjXv2Lwe6w6nbBhsN9GvPB91kq2AmEppcc'
    b'1IBfS4pYuFq/mz+qILeTNihWNzgxw4/e7uyaid/VqUS+cYreT4oZ99zMwnJWW4n8GL4xoABqdf0l3jhIO8Y5pIspGxlIOgYu22aL'
    b'9+mTmHI6fagmcrCcjhXZRSTeLxyhZuBn36ZL3xfU5gf9CMt50JOfFzg91bgQEgawWAhhSOIoGuZgIXZHI0XqPnyUOvzHggP6VFYN'
    b'NVADs5voPczNWydpyQMAH4GjYTLOX+/0dyHPj4oPj4pnpbIoifkLBcHd4/eUCKYuvaZErn0jdYxkEU/SsZRMaf45M87apc66lEed'
    b'jZzOzoz/m1GP0AdgOGHTYFAO0exNAa20wcyX7BmssTmR6HXy0dtgFGk3ov+nPW6dDtvHww71OyeYUDTutX9cy33LgicRu+dZa3bx'
    b'7j6RCWt0dVxiPxeK/VMoGOT7+1xkpsPQnaBYIqILl/dvbk2Ylkz3GwMe31d/lICau3Eo9LyJ9+49pZ0L8oOObmVM29WtlPgH/u7m'
    b'Z1+JGPy0fHbuhWW80HX0dRPHxkVzGHqJnAQLF+c/6IxHZqtzJlg/9Kdu5zJ8n+lR709r1Xhtl5yP7MQdRnN5BTFSLunXMlmo4sQY'
    b'+5RL01gULamEN2yBKPj1g0Fli/76hryNFoR8b4FuX++mpdJ/9aBkZpi5+ZW24C0AmSrfflEh1wLvj6MQigNMF8fHIcLd/M2+fEHk'
    b'2BHZa1ee9+RX695Ke1P3kY70xUuLV5AlJ73lBE85uh9cvESSymaDTLPizVtwMV3ybXVf/QtQSwMEFAAAAAgAAAAhXKXnHkcfDwAA'
    b'JCQAAAwAAAByYXRpb25hbGUuanOtWetPG1cW/75/xc1IrceLMXlUu5LBRkmatpHIQxBtt0JoNfaMYdrxjHdmDEEJkknciAbSQIoT'
    b'p2uoo4UAXVd1eSRES770X9lvnvH/sOfce+dlOwkr7YfE9r3nnvf5nXMvohgn6Qy58wdChJKlEMs21ZwtDMPvnKFbNrGKmmpbJE1J'
    b'CDElXTYKKTIpOMu77lLd3ay4GzX31br7qi4kiOA26p0nS+Tqp872CXGah+7mmluvOC/qxLlXc5YaCeIcVJzHFeK+aLV/OyTuswfu'
    b'xiHprNWdg2N3o0Kct2tutUa/VVeANWkft9ytMnErvzkPt3G987zqbhx3qnvO8pKzvJUkzqsl56fviLtUcx6uI4PO5orH8dkqcdZb'
    b'zgYos9yED3dnjR8TphLUImvespWCZKs5tKp9UOk8OArZc3/Dvdci7nK93VokaHCljta4jarTaHaqYNeTLeIC40aVtFuV9v6eWz+h'
    b'FMv1zrMaYQ7xLHt45CntMW5UnBY1t33QcLYP2/ug+mNgvNsBL+yUnZ0Vn/SfJ+iL5+ALqp4nDtzX3n/jvqk5e+DIh29QE+Zd3HJ+'
    b'bjkvD9E5xN1cChTwzbdNsD2vKjKa7x4fdZ6vh8x/ugbatw9OuJOpoq1F9EWn+hy4/f6a2cmNZkFGq9z9Qy8wzpuKW9+lLlhbJTQC'
    b'uxiYdqvcfrOBFrv1BtjaE1LU320suhtg8sahs79EnEct+NaptOA8RALoKp1qw4vy9jEPOzXXOSg7j5+jWHer4j5rwscj33iwfSFI'
    b'clu5bV8zZEULEl22U5AN+y0MNBjVPKTuqO1C7oLNVYj+NhjwHHVrHxwBVbv1hMqinsckD7nj6RoYRH131KQq+4a6Tw+dp5BAxy88'
    b'FpDx+28hDbmFnZVV2KGRbK075RVIcXAVce8ddr4HMYeQEuA+YHno5c3TPlE282CNs1l3Hm0BldMAkq3Ow2NqE0tooA78RwN+UMaK'
    b'gi0Wacz1sD/IubNn2606KgzJAu6gtfn4u/brRsg+yGIgRyJ2CmJO3AcrwJkeZMWB4fv1pN1aBWpMB1oRa3gU67l5DGQIJxhGSAPm'
    b'AEiq9tFqIMmztKAVwdRrYzfRtvOfgIY8PmEfg6LV3fa/sSS+Bc3Ree7SLs2z4yMvtSBrK41OjRYTyGGnmCeC8D1rOj9BZlVO8EhQ'
    b'dbQgGwhhxPmhDiRoPRrDoWqn2vlHBW2CaLitPWYqmtUNbt2ZqhakaaUrVUMmCzwlO4tNSAwa151N9xUYeq/p7iBUk/HPLxHfCXV0'
    b'Ko3x9yfuwWofAynOOat1HqsQo876W/fbMvcO4JSHe5DR6+vtNytojpfvDQ+AusykTuEI7/y86zw6xohEI5rTdTDv8vXrYB62EzSv'
    b'WgEMoDlB1eGAg4mEGQJVD6B0b8vZayHIuJvb7uaq87L5+2tMb0BJSETnYdOv36NfICUpdO5U+4YZQXR9jziLGwhdaHut6t5fRFn3'
    b'alTEQ6jhzVXktF9zfjrBjuC8AufUFt1nv9AEv1fr3C/zNOis7HYqh2FAOH38izTwBUXSUwIrN4imkCgosopL7hb0z+d0yTYVJdWF'
    b'YZqqK5IJZDS1Oz+utF+XhTASSlnKn7Z9IGOdxmntucsbwBFwEqR++4jBBw+ZkKBZCdTgj1+PaXXyDdswNAt0OGp2agD/j6Fmm0yc'
    b'ptgoEjkmCKiuGdMJlA7CBSo8NIPkDRMaNOzMSlpJwXmFfknaxmfqbUUWP4kHtDCgfAOUopUzTMVKMEo645wjA4StJvOqZiumaOGy'
    b'RTi7eFJT9Gl7JuBVNBXYUfScghx10M+wJY0y04GZQIbg3wBbpb9F/CkCMP5RH2K0vo7n4kjxURzMAv75kp6zVUNn49VNSVc0GMRY'
    b'OTPZLAIJS9Etwxwv6czH8GUBdOGOGw7RM0LYm1NhQptLjn9+4W8TV65P3BhPmiUdHaFaKDBC8JerE1dvXKcEYV53qO6JvKRqC9ED'
    b'F69fHPtq4upE0phVzFlVmYuoQJ0LB5guybwm2dekomjTiFHxnudn05nZJLUwnU7b7Fs8WQBi2BHtpFQcmIX/4kPn4/GwCAnEghto'
    b'gD3PAB241nMPOxU+gylvpW9kv1ZydlLRYcBVLJGNtUykOPmNMp+Y1KWCMjXlj8MBA3BP2jMJXCGa6YzpKw9HuYYeuZ6GA0nbLNkz'
    b'PKMSJCvJoVXuhEtQHFDG4byjvVqxS6ZOYiO2GRsQgT9IodJGYySnSZaVFuZm5gdzMwYoJcRSsVh8IJYZsWcwAEUlLZjGnJCJDaA9'
    b'A7GRIXsGNmVYCNJZxNAOglIJGulBPU4J5V5CpAl2h2wzE2N6LsSTXxuqLgoCN99Xe+YCsGD+naQfU5Nnp5ADbIwUe/bO0T1c5/aD'
    b'4VJWUzIjOamINZIJ5nsoOK8NwY/fX0cHTWe7QcBjWH5oX28FDsQ+GhnyuILDFAktNsO+yxmakImgHndglIJ1iL5bbB5mW+gv/MYE'
    b'ZQ15Hsyk+Ug9Shfgk5obsl9WZ8ORzhuGLWRGYFI39OkMztC8VeKseHAE7Y4gnN8HVTnNiFWU9Axvb/wiwq5k7g8tbEB/Pu+uPGKz'
    b'Ztl9uUEu3qT3tYA1dtLGEg5i0PewwW2t4ZTUPXVBI6y4m00+96G02ABDa5GXKjgdAxUbQGD2UDnYg9E16PigP+o9MgQOYHm2EAHL'
    b'As49/w+wVK1bsAJ74HqoLgH3hTAB1CrsMrJRn23KY9tFipgncuIe+E314G28B3Ap9iRMRbIMfSrtsQpuJanQ2BefRCChrpiKoG8p'
    b'ayloEzL3ICYCVQxlsYsV05TIVOQS1LgoJbLxdEYC6Myks/D/qJTKRmAX1buRR97pDK9ezpbWtoARFgY8vXFGgX34KIEOuO2slOF+'
    b'SqlSABgDH7SQ2wfMI0hu5CRtHPIozZKJWkwhnNoJyJ8wWQdIEEkLUVJr+9H1gy4PNz24YmFhINVdmiyfBboOVVcAqRleEn5lQVbT'
    b'9ZFsxi8OLh6ZZnm+h1n0w0/iVpfY1STC0PcJrSUyohQyQ1Bt3Dess6AYWO8vCwv+hwaJYF4fOdyfUSnUr++Swar4lKjGgdw9qrcP'
    b'GhHfhRGNBedGXoQU9oGFuxSWPJeGUGSkGJZZUPB5S8hcvCkyxKL3m1YZBtN4cD2jLxUPnlDsbKziVRXR8OmJs7OE4767WUOUdIOZ'
    b'HVi1wq8X+ExUr9BBn/aJ4NkCrgGHeC+4ABdEbqV3bWpUIzd32hJ7IRCKSlMKMMVI+DOKheE05u8K+OIFQ/nxCl5BXzZDt/mnaMso'
    b'y3LagMJ+omO70NUiM6w1eE0v08XbX++srMC6+6hJ2Nj/nlYYdHwmIbhZhG8t/ghj5dRvVHsQhiZT98eVkRxAReZTJUcHzFtw57mM'
    b'huCTlgndHjdDw8t7RPY+j5xG8Dh9EP0MYcDuEYwJGnktOZ0mcJX3Rd+cv2WYuZkuqbqeHKM3uZCgi7JUeB//4HZ2Kv6fwfRuKzoX'
    b'kCDvF/zl6STDLf7Dki8b+ux52RfceVJ2dhb7CHrPBBWpek3NmpI5P6gbthJCnOVGe/+ts7NB3Aer7vJWp7oLpe4Dzn/KZbdyTAIq'
    b'zH58vqRvefjw6GzX3B/3uF8uXb7ypWrPjBnTANtjhmVx9b03ih/3eqv7f1IXC+L4BXZRfGF4iRy7iiRQ3HmzFH7tKpPeGhlXpiFj'
    b'Yazx9EQIqi3BqXehUAiEipKq210jWLZk2/R6qcrpjGzkSghSyWnFvsLw6tL8VVlk4CJlB4UBVY5MGEVEMjj93pOUyLtvAOwTkY9z'
    b'MjHyhN/w4MJkifiMEY/79zimnAgyk9AVL9rQBWBJEQXJVKVBS9HgoCILiQnY0KeBDm+lUjbu3+xCDGD9qi4rt9Me1ejZ1OA5fimi'
    b'/1M1+wnSpKyiaYqcnRcSIVegpOHQSVXXFfOLW9fG/PmUPYiQ0ehzQcofXylcw3b/7pCKDM7R2VXDu/Sd7nedC3/Cd1P2skdg9A8a'
    b'MjkHnU1IkJ4Xnw+egKQxU0JwxWB3EErLe3HXkYVJPrknvQBdmr94MzrzGiWTPs6wB6Tk30uKOT9BqQ1TFJLoY8NUp1Xdyxp2Ijmj'
    b'yrKC2XoGXRDZQomXUbDOhmnw0CgR8AHRv2excZdupYgg9OnSuhrUB9Mt/c7MhqFkxpAHGZkQiQ+kz/S0Yr77LPMMiBwEU72zal48'
    b'w7jdvXuGs4h700Fe0ixuMHfahxKV62fSnJI0ZdBWbU3xhHEmQc72DHrY8hUTkGzmPILDu/hlwLf0j2ivT9q/tWAwOQ+DJwMVex5v'
    b'1+yHEHkD0QxLEUigc1qIcCHO8r/axy0hwz5hOKU8+s6GPE8IS41Mv2kfUUUgpqGBNthyVMuOCudS3To+rgoBwnc9PlF04k9Pqpyg'
    b'h6fgBhbrbzA6zUOLGADnQEwgsmRLg3wxLXirvmpcLSwgWOPqM/jEOwMKpHcP5o5Y8JaDq+xyoPBUlsOHAwn8N3xTKRoKZyHCQ/yU'
    b'90jEsphGKS2CgTxZ6IIYTaB+pcvCG09KsnxlFpw3Bg5XIM9EIaepuW+EBCWI8ulHi1wSKJ8XQzIP9WSJd/CdC0gncmCVlrLNkrIQ'
    b'/zA3KpkeTGe8BgMlR1egO5hQowDKjEHQgvw+adzme1jMl4ySLkPLuaypcHocjBf9nhPimqPbfx2Bw3Ddytt370bWM7gOps10bXxF'
    b'D8DFqGuZ0mcNiH0hHomF18EWIiiUlcz0e6JEq8Jryh4C5mYM5AsN0/cAZqoqD/PhYfh0MwIPVTzcX0GfDwfGmwzS4bgksWzwXgwy'
    b'bknZYXAwyAh0HfYM7y8CRgvZmNN7os9k4eCR7hlCEio+EVtJWiV4c/WbvXdOhpuDqlM0xF580TSNuXEMZgoPTorqwLn4R5QHu2lP'
    b'JSjJGOSBTxHaHuym/sIoKIzw7FTiii6z75ETUwuTzE2wOjUc5HRItfgdRsFr5lMlL5U0jCP3Xph0OJpFXtW9M2ZYmqFKOsP7fpy1'
    b'rKi38I8OQT+M5mNsksIikkxNMgAsmSaGSijCuCJMxeKjfgoEf71gqUkZe2+Bd+96P+mgI4ziz1ToD1NsWuOZzPvojDF3zZAl7XTJ'
    b'jYnQld3R5yjEI2/0Dt4Qx722mb4DlkFjFXV01Z2uzv/xx2fYEBJxIndsWvffQzHITH2jqOhxzyQUuzD8h4U4fv8vUEsDBBQAAAAI'
    b'AAAAIVxCn1OplhQAAOVHAAAKAAAAc3R5bGVzLmNzc6VcW4/ruJF+P79C28YB2geWR3fJNibIbgIsgsUEi81LFoN5oCSqrbRseSW5'
    b'L9Pwf98qXiSSotvuBMGkbZoii8W6fHXR2XZtOzgf3xynaJu2c/tiTw9065Ske97BqOueyIl2W2fhxV7m+3LsSBscy33fL/lYR+qe'
    b'ljAIQyTY8MGmPsJiiyAK/SjiQ4fzwKelQRwmfKw+PsMIraq4qvhIf86HBh8lYR4WYlpZH2AkIxuSC0KKd3KEoSShSUX40EvdNnSA'
    b'wRzmyeWqusPFqiqPMkHvU0ep+eyhPbZb5+Ev//GL898NfXN+ge8PK+fhT6QvSFkTOfCn9ti3DelXDj7Rn0hBxaLnYaBdv3WKhhxO'
    b'j0FweltF6+DldZUmp7clTqraI1AXxZ7jw9BP/jp2/nKEh1YPf22H1vkbOfbOf/3Pw+rhF9I8nY/Of7bDvi7g+7+fTg11/vZnMeL8'
    b'lQIpPUx3e9rV7KDsDrfOC+keGVPZhjkpnp+69nws5S/sSkdi3P79OOxpXwPZx/YIJ7l8++F85O2b29e/18enbd52Je1cGLl8y9vy'
    b'3fk4kO6pPm69nXOoj+5rXQ77bZB5p7edul2HPGuA0/CXHodH2jT1qacOGRzf++54q+4pJ49xtIqi1cZfrf1ouRo6ONGJdDAfmPR9'
    b'CSS5HT1RMqxU4oEQYHV7XPW0ocWwqo+nM8gxY2593ANDBnMKcT6G9lzsXVIMdXvcHsixPp0bgl92jvtK8+d6cAdycvf1076B/waX'
    b'M1ShSS7qfPCfxF47pzh3PXw/tTVeppy2Leue5A0tBRHjd3ieP3BsB5c0TftKy10LglQP79t1lF2+EXOLgb4NbkmLtmMkb/GuLt+2'
    b'VVuce5D6voZ1nY/2PDClA8lzQEbrUtw5asry3+rDqe0Gchx2Yp7bVlUP6hKe4G5/3ddlSY+/OR9A5qkh72yP6aHLt72/2gerfbg6'
    b'rar66dzRSRSmH52PVxAYN+8oed4+U3rCAwKlW86DGrmnSMkiKsIkzXb8tK/7eoBjrXv4s6ekREEU0gcMPWz98VyLwAs2YEFUgUN5'
    b'Sle+t/Kz1XqTLMVC9fEICrauOnIAirm4guA++mCBQEML0hSPvgci6TqB80NwTOjycrnc8TOCRjHWkvPQqgsDD+DHPUWJ2SYRKIFk'
    b'XwVGZEdAlODZgR76bUFROnb/OPdDXb2DeMFXkFhmQdycDq9gk3ZP5LQNEryQNTISNn+eboTT4F5bGZ/14e53jI8uWxhu8bUjpx2Y'
    b'RZjCxlCr3bUXx/Sw4zag/p1uudHyU2AJmKUYrFYAcrFU6agPT5KBIZ5UnJp9bvN/wPWCrR22eDBSH3dV3cCWW7AA72BBG/roL528'
    b'w0eOtO8fvaVTH19oNzyuN5G2Tz907fGJKzSoJmdt7F2mGbn+Y+p5QoIUeYcVD0DGkbxMDFQ4B/JYbWEnOhR7xjnOgIydP8XjZ/z4'
    b'chFiXebTqxXDpxbEBbW2o2hxXijbL7Nf1ImUJd6Q5yBb1VNxt7hU7szHKSoj4tTbMYPF92NPO2s/6dVzbPftC2rEOPAr6Wrigk1C'
    b'I/fziTzR36T9mbyJtsKWVAPKvjzow8N0SJKDioKf3wmldf1JVFA46yPYHKlOnqrByuXxU1Rtd9gy2fk7iIt6svFndjqHkp6qBFpO'
    b'NNI8W9lf7pi/25OyfQW+u2g+UY+cReTnOY2iEtaGdV3wGD1drRu4QrdE6GQoZt60xfOOa0gynRo/CkOG3vDcb2Pv+7WDa6R4zoaR'
    b'EeRZUW02QIYwY4rRyZKX/WX9UtNXF21mjZpzVVDpsbzDACE4GQVRoBkwBqtgHYJihKgYQJofMzPFlnkbbmsHrryRAsvlN7gi4oa1'
    b'WnvhaKykpHuesjdMBL8iGIJ78DtAydOcTR4nyQadlXRd7tCetpFGFD9vCIdbhey8cYTojV2w2MFf+6nFoiYGjUmAjjEQtkpZPPCZ'
    b'lcnQymzmi4eWtaMZAza4eKgujsbbWCqyLWUjc31oSwoAKO+Ni2QOSRGHcBRmxR3z28Otl4akJ8YVeJlH/Y22nwRVs1UV6GWsGumr'
    b'qhNvWMzQsJjgV8ajxaj3OEHRrtBnQm5Syw3MqQNHRsufh+6MJlPQyClYhF6UxJl2eD+GsMcXJC7KTQUxipDirm1MzltUCMdddBNb'
    b'5ivwbvDOJQxzeFyhLtmQnDZg6+nQ1YUr0PC6BylsqPjaduO0AuwosyJ84H6dniIB7x791gQ58W4RbJENTeJU+cr9wKemuVXk13PA'
    b'fCGjAgujBKB+rSHIOhpEaL8Zl63BDkmzKkWRwaMDeROfEXru9ABiZ/rea7IuuOKpyuno1oxBhLkNCG3WpD2hb13BH9zrNMcAujD7'
    b'/iZIVRaqBxdOEF3EOOEPUtOF7W1oNUhA/X/nGlCBCNrWp66GOe9uPuAX8oRObXxYYWs896zKVSfCj9+wV+qZPDzTqKAh9Wn1qfXw'
    b'PYN2Ca40ouUgR8Qu567+k2lg+LhpU+I4DbJ4Jh9Ag8IxPcAiCc0gvBQLgHrkQbTTV+VTLuoa4/bKSkVeJRUEpwt+z4AY+kGbcc0M'
    b'S2Cj7hnkYB2jcTGQO/d1/66LBvB2ARH5NAPiZcA+zAjmBHMWTHkMe2P4UsmtRb4p8rKAJZmRoy81RLsF1YCAIiz8u01gzBX+0J8P'
    b'yDbnQ8qdj8+Zpo8z4TNZCrydmUgA1TmA0g7uF8xxdjtsYAH/ui/aDn0A4+1qzbIo/WoNzmzYuwXpStTDtjzjVXfta89jBgiXIByH'
    b'X7WrR86Qbsr2+L5X0qfVApx9HISO9x0+EtAu4mTe9+VXAMRmTqt+Z9kMq7IgFvNuocdDOPEc92xfjuIs+DjiRKnLGubyCvTQhTPe'
    b'KQfhaNrwe0zW+32HSVLPEi5OT9THqv3kbKAvFDfn9PsTaMCzoDvcKGzMdMPJtXFKKi3SEGB0rlvOEAwLGXWtLEhJbhw+NoiHoN4S'
    b'D0tbXJUBA0sn2mHwRkDz3JIOpFbU4qmryx3+nwtnhhFYCx4/H449ZnzA5z56CLurbumI70HkIRSHESUHgCIFsQ7C8yiSSQCg843n'
    b'vlUH542yORCWglOc+mTwGnLq6banYBvJMIIT6Y7xAtBtsRVA09/bM4CN+o2WxuLD/i4Z0/x6fEVq9HVhu64f3GJfN6AgLNnIhGeL'
    b'Ny+DqfT77DkUfKRKhveBoqwFbYBV89xHjdlzNsQ/0R26mqqBgJenIHcKDz939tZYZBFkYRDFpl9Pg9ETlDGNq4jxCRnEML+wQJjS'
    b'X2pH2G5zCgIHYT8fy0knh27kP1iiA/AmIhzQME+cS2Syu/YJowcNf5hWdMONaFAEUZSsFmEaRnGy3P0O+lLSt63ra5RaYhKw6gfy'
    b'BJePk+6IWUiyictE8qny6Ibp3Kd73JcM6rg4ophzWye4oeQRo/vSJLzGM0uUINhb5DnxKpok+g0KiKWwwo6usniT5iE8Czjm2aLr'
    b'0j5ye6jaCulrNINp926ahWbmvaw77ki23FhdSSNKusBkmqnI2x5rMxn8dAx/bsEErs3TpvWnCa90uslUD8/5BliGG7PpozjIDXqI'
    b'q4q9cS5LuJuMB5FFgfkiMlJQC0ImSjRzAFIBNnlVejfiLcXWhFnsJ8SS85CuFI07Q2QmspsTrOvWAyrXw5iIBcpoXhnphIjXQPQQ'
    b'wc+yTQ4g9dS5p0ZNUqqXxYyruC2R+GaZ/+Blv/IjJsqjVRblJWXJE0GjD9FMw4pEuxeWRXBpVWGcDEMuplZRUzCV/6w+ylOF7NEF'
    b'iQEn5PwqKnKom3fbbXnsfuF58lb3zgdfEc4ZQTDiY9DiSmwz/VhFpEw3O/7VLQnYia4DFkROKAcFH9YpX1x/Pk3KjBbzqTiTXaE8'
    b'QlVVYSEnQniV+hnEj8ZzMT//M33XsnX+qIGLIizDspQaGjIN9XaKH5YmYMHNGgrPXbCHV08fg3A1ASAAOxztsFTXmIiIPcZpdYd6'
    b'9OyZkcYL4jCLTLn3Z89zKS9pxZM4dpNgGHK0T4uqJJuURhggoviBRHEEZh5amDaOdI2yi4IdQFOYFCku4CuoMUkESHRGLobKtziW'
    b'GPKzopyJqsZoEa/bn9cIIhu4+SRxkQWJkfcxDpxryI5ZYAUDRVcwEOAd04RogpCEXhRKU8KyL19HfOpmE7i6DYzSIPFIsFoUCSFV'
    b'xdMgtKx5VMaB9BeDAzU0QI++Cjbfl1NNRL3ffiDdgCz+ctxsRKuJQBCsFICsMJOzn5dzxrKK7ixleMeznYEI+e/N+9qByez4bPPY'
    b'vrTMNU9rz/ODm9jiKr+QHDDqAFwN0Nz28BxVWXeHjbSZyACJQkGwXj3fReTzzKhQ/Q3rNBI8CtgyBzLT2ef9DioLFCUXrOdbgayN'
    b'HRnoNcGDaKe3Gac71AHDF8YLZEWqJ5dDxYXFZUgDnRrRmMN2AQRFtsFP/k+sVif+BBY4gocaKxpmZpwUSLkt667uC3pvbOz/FIzR'
    b'X1JBVCMsXzSP/namkbSu3R8IhrcWBH0Bo3vCPjeXN2+oGc3YAN0yltFRAZZ5wQKC4gxKAA0Qv3h+Z+ETs0UzRyjwujCBzBI5H+Bk'
    b'xVJzptli5yKksT9PwZkZNs1m7e5t+5r6vsJ05WOnThCv1n6sd36lwffl2O8FMdjSONSvJRmIC/dQtAf6c0Xq5rer55QIQ0XI0SaE'
    b'U/4TRPtRusq8VRJ8nWZHloExzSsbBDNWYo4wzYRs/MlfB8F9/YBK59+Vxh6NCRpnlqNrwJAZTdUTOT/REeqZFVuIMdJoY3HrchkO'
    b'VwMuuHyt2oQMUrc9W0Rv0qf0eTDz4AC7+3HtXNGJMb0guhBFesHlqSLefhIb56niKqo8pcGEfUID+PdH7FXBq+usjRR3JIYDI86+'
    b'LxMvt5ONT7O6GzdWoRWmTbjDOQlve64Bg4BVH94hACOsZmKz2UbPxTw7qy49uha1fLoQXp9N5P1ht6JN37fn8cTqG8Y1SzeZeoU0'
    b'g//FPC07wSrdm7JC+IJPOBAgf8SczKGN6JsfB2nqi65tGoCgo6Hw4jAhDq90JuN2aHAtTRJzfMh7y4xspmhAhLBLiNG4Luxqy398'
    b'isI+LVkQxi6J0ZTd42jmxkcqGAAE4KTuwqsQDPDZJEciGzWpwxcTOJjjya0/cR3hSfKvYT2PYk7X3OpK3TRKkrQ059oTolpRA+Lc'
    b'wHQfWeZtUjNq5f1iQRj5cRhOO+3rQYL/Q9338vPxfMhpd7sUpYSwgWftF1R3mnJFaeVX0UXZePypyOCA2cWgQ1cd00JMJiixZ8tH'
    b'CqZk+bS1NVtu7ZGzJhfNhOE/3UnHEsRRSpIij72RaJ3Cu/N+eQ4myFe34B3ZeonfbiSuBGqJ2pZi6RT4UhtwqkC29L42iFkbhaZs'
    b'pR8H/h3ezNLaYztLPglkApGDhOMboUi6eFkWsKquWJFuqAcAX8Mwvl/OMqWpF+eb5HLv8rnulwV0xxr9GOD+q32X2SwmxFK2toWI'
    b'z6/1hk3OAmKVi+xCmcshZofMxhq1iWjKkfObzZi3Z2R8vejqx5hJCbPvSv7MXnJFLIx1vpGtpz3iYEsVUU3uxWZ2EiSA0MSitlEQ'
    b'e3FhkfV5QkrZ3oJrZtujQ5eWOvKmDlQV+eDnObLR96rqp4KceJfD1ZbqjPV0YYnJmwLwMIrCqNShrlf5tCg3k98VpWadAcZd+5PI'
    b'gQKcm2FEA6xnXnFNMtuhT9abUlnmaYSlIghC8cK3n2It8BaWMOaGUL0Wbi7J8f11TzuqU/cVSUxjI5EbYVszAsJxJL2VzFX7TZix'
    b'8m62DM3zsir911MJZtHKkpnISfkErgA0ciU+nwi6e0lhIJI2X2iuDU+zHm2tWpZaKxMKJfpZbCF4HIdlmOomOvMLn160Q9xsIkuj'
    b'NNaX8f0gCbGGq4U/Ktq/fKvadrgHfd0R75kJnbI+zG5tvApkPmsNU6kYX/VawMlzmuoONPMucp5EtnOmmC+HASNoh4J3WTctKRkT'
    b'zopMJB4P/P94oGVNHsHNVbTrQRwBFGPaqhWvmLn8F2xyW7LXRNFjUJbgwFfXHuUrY/AjOdYHvjn+CogRYvaMv5eBmZoLPPzHZ/rO'
    b'3l7oHTnno+raA0Rm8tW3xBaV/+8jew/JQT8gZ/rKRAa8Lt/G40wVrQ0elFO+5a+6Ti9p8lYVOJLyJtfY2jW9OCS7paYhYgbTbBVb'
    b'VxJ7Fq9a6yfQegi4e7eQnkbXSedZX530eWbeHjuOZb/Jf01tDbIFki0+vX2mwwBpAy/W98ICBdLz19hgqZGbtxUqMh4hk9RiZoBB'
    b'E8/o0I+169FbmTRue2xp/U0ZTTl5cHNRGvLH2FlHZZJJn3Y2exeju5wvF2nN6ImxkqVI4pmh+q3ufrUfWbu+4DNptfpNcIRW8WVC'
    b'yIrUasfLbU+I22s1bKMR/tMKDfppRE6yUIPn4bUafqrrtb/r2ZSLqN+pnXsXe/od7Fux427U9b9SSRRoVz0mD9G4FivVG+OujJqi'
    b'mtcf7yG6YkFYOf+aBRGCgO9BTVuyV10M9bB4xXFnEbB6UiJ5Z4fRuKHrsuEZhTW6WF4GUjMfav1BFglNvKqqkKxh6q0W4kWmi13V'
    b'pDHx9FedHPN1Fn0nQ9XUB7P5e0Q2oq80Yd9XQPaludQbnGVRdtZMrDNkMkI8g59oN6I9alkhsL0nhbettiPLVMQVRISZCezv1lto'
    b'jfbYgL/TcjFaT1dam6mFsxZzMLoua2lGxCt8L3s123y3xSIcU+lZAsTLVE4wyJwl/i2ypuTgjbf9Yt1CYIr+uv0wRfWafoU8XhCK'
    b'O6W7x6SBkqueeBFFc+k28snT5DCbfr2ZM7R1iTLi9ETbSJ41caa+4GcRRwV46CmOqz6Rg/8pshVpCjUrwK/HzCKYM6aitwR1WmQ7'
    b'c/yfxNneOIFbgVlzwYX9mx889LliCvyURwYWfxJOYPqKRfftllz3CCPYFC+Ax/pDatx6y6iPjkcz5gZBijpeBThMnEaP/wkQMt5C'
    b'UasZCs+uxFP8K+fgj9WPUex/jA3UUxCl/9MbakHU+IXXrABC78lLDWEhQiT13+y4fPt/UEsBAhQAFAAAAAgAAAAhXAAAAAACAAAA'
    b'AAAAAAkAAAAAAAAAAAAAAIABAAAAAC5ub2pla3lsbFBLAQIUABQAAAAIAAAAIVyhNMU5UwsAAB8bAAARAAAAAAAAAAAAAACAASkA'
    b'AABhbmFseXNpcy1jYXNlcy5qc1BLAQIUABQAAAAIAAAAIVzQGy1hBBEAABYoAAATAAAAAAAAAAAAAACAAasLAABhbmFseXNpcy1l'
    b'eHBsYWluLmpzUEsBAhQAFAAAAAgAAAAhXOTtvfzbBQAAhREAAAwAAAAAAAAAAAAAAIAB4BwAAGFuYWx5c2lzLmNzc1BLAQIUABQA'
    b'AAAIAAAAIVyxLQjAhwkAAF0XAAALAAAAAAAAAAAAAACAAeUiAABhbmFseXNpcy5qc1BLAQIUABQAAAAIAAAAIVyW1XwoxCEAAMVt'
    b'AAAGAAAAAAAAAAAAAACAAZUsAABhcHAuanNQSwECFAAUAAAACAAAACFcvbYAeJlkAAD4ZAAAFAAAAAAAAAAAAAAAgAF9TgAAYXNz'
    b'ZXRzL3Nlb3VsdGVjaC5wbmdQSwECFAAUAAAACAAAACFciM32cBUKAACUIAAADgAAAAAAAAAAAAAAgAFIswAAZXZhbHVhdGlvbi5j'
    b'c3NQSwECFAAUAAAACAAAACFcUmM8XqQOAABgKgAADQAAAAAAAAAAAAAAgAGJvQAAZXZhbHVhdGlvbi5qc1BLAQIUABQAAAAIAAAA'
    b'IVzu7h/NYQoAAJIfAAAIAAAAAAAAAAAAAACAAVjMAABmbG93LmNzc1BLAQIUABQAAAAIAAAAIVzclGeWiREAADwqAAAHAAAAAAAA'
    b'AAAAAACAAd/WAABmbG93LmpzUEsBAhQAFAAAAAgAAAAhXO63Gd9NCgAAMSAAAAoAAAAAAAAAAAAAAIABjegAAGluZGV4Lmh0bWxQ'
    b'SwECFAAUAAAACAAAACFcX4dftJkEAABWCgAADAAAAAAAAAAAAAAAgAEC8wAAaW5mZXJlbmNlLmpzUEsBAhQAFAAAAAgAAAAhXIlZ'
    b'qN2cCwAAFigAAAgAAAAAAAAAAAAAAIABxfcAAGxpbmUuY3NzUEsBAhQAFAAAAAgAAAAhXD6j0rX6AwAAbgkAAAwAAAAAAAAAAAAA'
    b'AIABhwMBAHBhaXItbWFwLmNzc1BLAQIUABQAAAAIAAAAIVx+LQ3DFgUAAOoNAAALAAAAAAAAAAAAAACAAasHAQBwYWlyLW1hcC5q'
    b'c1BLAQIUABQAAAAIAAAAIVwTUhlYBw0AAOo0AAAQAAAAAAAAAAAAAACAAeoMAQBwcmVzZW50YXRpb24uY3NzUEsBAhQAFAAAAAgA'
    b'AAAhXKW9l0YGDAAA7SAAAA8AAAAAAAAAAAAAAIABHxoBAHByZXNlbnRhdGlvbi5qc1BLAQIUABQAAAAIAAAAIVwYj37GOiIAANtX'
    b'AAANAAAAAAAAAAAAAACAAVImAQBwcm9kdWN0aW9uLmpzUEsBAhQAFAAAAAgAAAAhXGawlza5BAAAoAwAAA0AAAAAAAAAAAAAAIAB'
    b't0gBAHJhdGlvbmFsZS5jc3NQSwECFAAUAAAACAAAACFcpeceRx8PAAAkJAAADAAAAAAAAAAAAAAAgAGbTQEAcmF0aW9uYWxlLmpz'
    b'UEsBAhQAFAAAAAgAAAAhXEKfU6mWFAAA5UcAAAoAAAAAAAAAAAAAAIAB5FwBAHN0eWxlcy5jc3NQSwUGAAAAABYAFgAABQAAonEB'
    b'AAAA'
)

if __name__ == "__main__":
    main()
