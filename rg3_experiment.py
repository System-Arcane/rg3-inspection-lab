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
    b'UEsDBBQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAALm5vamVreWxsAwBQSwMEFAAAAAgAAAAhXPvgoGppDQAA0yAAABEAAABhbmFs'
    b'eXNpcy1jYXNlcy5qc6UZXW/b1vU9v+KWQyNyouWkeZpsyljXpjC2tEVS7EUQAkq8sphQpEpSdgxXgJO5hRcnm9PFjVI4nrMlS9IF'
    b'mJc4jb0mL/0pezSp/7Bz7gd5KTldhgGGfHXv+brn+1zpukGsGlk5QYjWjyiJ4tBtxdrMCdhoBX4Uk6Aft4IujYhFllzfCZYq5z86'
    b'c9aD/+LkN3aTetFMhtCldtQPGUIdNglZuUyXq9pZ1/Ncf+HiZ26XaibxEKuqpd8/SR+tkXRj+2hvDbb7vhvD7v66NjAV5HP2lYvz'
    b'/iXait3Av/gpUEcWCpkX28mNVZJee5p+v03Sra1k92FGjZz71NYGQK2RC+n3u00agog+XSLzfuxVPmY7Z4Owa8e6djmY+vV5oLDS'
    b'ta+43X73bGgz3h+4C24cVc8MjJwWjVp2jwKtmF6JUZsXQIn+go5fjUpIe57dovp0/eRsTSs1phdM0uogmL6indSq2km725vRTG0W'
    b'116MyxouF3BZ0kqw/LwfsP0S7v/szC9mtEG91WkYBrNTu+8z2UDzjmv7+qLt9WlkMKMS4raJ/g7fqnjUX4g7Bglp3A99UILnzTAg'
    b'cR4FYazrttlkTmFPNQ1+LAzrOnDJc3bcqbS9IAj1AtXp9wSwIF44fPc9Mid26kCmQapEz79OnW6UlUNj+j2kNFCv9nnf9mM3XuZY'
    b'pnQyeUnBk9uw4kZnXbA85cAGsObmrrS5dfl2WdCooJeAQFp6cD/d3Tra+5qkd75K793QJqRYCF1H71DboWFkkjBYioQHjslRmo3t'
    b'pkeJHbr2FAOwtFKZLcolrTYbIw34F9ZKZUGu0rV7eseqAWqHRK2gRy2tFXgaQpRLs9Nxp1YyKpcC19dLJaPMuBGCB2ENTznBZuAs'
    b'AwZKxgi2qOdFjGhYUwjDORJmp/VTDUlfUgWD40kl8lxw3NMGI8WUxkg5AMm+MTynIBcXaHyHiQX/USm10oRagY9DdQh0oU2TgKk9'
    b'sDL4XUz9OJpQb8QzAWl5dhRZGmi5ZUd0qmeHsUYcO1a+o+aBNOidHwAs41e0SOcMXIpxRYHZN8kcNwQ/KbsqfLBIQ8/u9SDiPw2D'
    b'tutRfSEM+j1wDRqGQShl5zHU4yCRyDznQLEibMA3ic6B6qgKtGGDBG3ySRPzXgVECV0aCeKGJFtAXOFRNEA0xM+BinmAgszL+li0'
    b'AEm8suv36UzuCFxq2w0tgcsMq32hGTNF0vJmlY4d6YgA9LK9iMZszxQSmrFfPWXGPfho46oNq4FCMUNcEIgG6qRRLkuQwYn8U3hF'
    b'vVKpZHicjW40KvA9pqHes2q9OjNIg5w8SXqV2C/3Ku2e+NLDL74hqCuJ0Ko1BdqULfG/+ILoTSTQBALGlG7j2sY1HGV3sIUQEGBT'
    b'zXyN2NnRaeXodMOA40kHa/Zdz9FXIuqDVOf7vkncrr1A2cpxI6guy/POoOhmUdAPW7RQsi9e+PDjC5+cN0mvE8RBsZxf/O38hflP'
    b'Pkb1Of1WHKlZv01tUC+d9x16hfmtrO8sK3StGudVEXARKNx3GLTetmrtCtjNsqwu/jcK5YTd4n2QXYkFebOK63D6uuuYLhihDv+z'
    b'e4Oc1Km7jUaRII8MoLYC3lVvoHvBZ5ut27geqNAhXAMWCvO6drS3ml5/AIU2+cdBuvbP0XAL1tCMHB3sje6sp98+Sb5fT/78e63B'
    b'ZAtBrBBahDiIbQ/dGeo9/GNSgjtn0mWWY7eCcP3QbnWym8kI5VI5tA3BDkLlSHHYjztwW5P1F2dt1yscC10I7YjjTLcsgFwnCy3O'
    b'BWwBQILXHNEzwnNEi3saFsO2rxlYpdWjNj+KfW2MHtclkOS+BcZqVPiehOO2YUFc6fWjjr6CBuUwiuimaBKqRa9j6r6UuZp0U+RT'
    b'v9Qw8syBmYhfayL1CXuz9MTXhiGdgOUnKcyb7GmMZ8Wo3+3aIWpSklnIyCjAAqzCyOYZTDkAPmWLZ+NM38cQYIJkgJnOjLGcWIiJ'
    b'KLZjFhKD46sMs8tblRlGiRlwPAfoF01yKRsjVA0FzYiGixQjnNHjYRMsWTX4kHkPDCiT9HhFynUgcvyKX5U0RWdpiq63KppfeWwM'
    b'MrUIMgM1VQSBE0mpIkjfglpZbLR7GXnuTipwbxxYYs+McThvx9QaZzHNeEu6BRBJeFrwVOktUfvyB3zbylFnJRvRbFgK2BzGcBWD'
    b'VqUjKqT15raFdy0cx6Mxie3L1F6yly1NQ6ljcDlYzmTDhaCYe4qYsD4C0SxxyKqtWLZ7JvHft5WzXn7mFxNL140i6lzoQDmGj9jK'
    b'NR7B5Jm7Eg86qDNK5sbKnruZ6Hn0RZZ0FwFU8hRu6Gb5mmRXxiKZKzRzRsiYY4JhdiyMskfPX5HjhtL03j5Jv7k1+nodIY727qZb'
    b'a8kfAWt3G/bwNLl67+jwRvoIENk9ks3NZOPB0fNdkiDN9SGbTqAaXX+RbKzDUUXLBCNsjPm/5Lh7cLS/SnidQ6DRVy8AYvSNys84'
    b'8b+ySx7dSLdfJfe3k+u3ydGz18nzfai1ZLS1ln57e7S1nd0fCP3l6mgHKy7It5/svlD4ThQdB7w3srLZcMyipxqmzFOwNsrajy+1'
    b'8puATyvA0IlJVtzf3+gHUoaylt47EApN760SrczcvwwdxXY6XM3vwFQNADBl4mVBD4jI1Y1YEBcMiaQPbsH3PC7YLupMMGHaPNY6'
    b'inEU8e5spmvb/50RxCLumoJN4SLjMnFQoCwsmjx8RZLfrU8YbECoF9EsPeT5BPwrebaOrjO6MxQSCr4wiCcbL5KHu1yb7NEBYt93'
    b'9NOnTv1cZj2w6bumvNTRs1VwuDeh5DkTkQo20SbrA4f+bLnHn7FgshAlPpsn9Lq52MBMwut67ZRRGBpscCJW2Kf5CmGmmtlmM9ss'
    b'VOsYGJ6nUd+LLUUCXmTroj9hXIuplr8w8Geo8f6Dj32Ma/buw8deDZQkpOfmTb57nNzaJMlXf0oPH2sqAY4POVPAvyUlbpGM0k/j'
    b'cOfinPhOAX0gnhQ08uNLohW0xh4B2Csk2EpveZGJ/sEakqwKW0rRhLgFIFIVYuk6QmG1UGLcYEPeO/LkncIRJPvk5m2S7gxJ8mhn'
    b'tHODpN+9ZnKxhPjycbr1miU1sWuUW1403hy87wWty1Zp1nEXa7NNfG/IrqFrPAo0E3p/yp5QmrXZXk3ERqnMWohySaqtVJ7oY9gZ'
    b'zw4oQmmisRHYwwc8dmene7XZaZSlpAratH9aTjEPmW0bIjwXtFTOPRk3j6Vt+9ESDYEynEZxGPgLiCeSA3t04ZsgPM/CghIQGn/3'
    b'ER2ylj9h6WojlKm7LO9TlYtydsakF0JOjInng6XI+mUY2suVdhh0RZBBF1cMy3oxBk3VwTX5bU7xcejP/r16Wz3iTb5y1ij4Oqf8'
    b'GT6kWfzZTENVRziz8jSYbu9i1/Acisvh2tGLTZxgoZB+8wAq65fJw2F6b5iVd6i2O/fTrWFybTinmdmo5jowCxfIIZGNB1CkibS4'
    b'NvryJszKo+sHMk5Nls+h/YLWRWw1zFx9SAHzfFbqpRiKxBwNmxxNeeLs1UTRHCMA0q+9gpoBtZT1HdBwPFoThfFo7yr8kdGNTagk'
    b'hfpIRre2kTnoli03WE/C+iFZh6Av2U82DpUuCFouwEXAZPuHdOdLQQv9sWQU/IWPIcxfxiYq+UOKIfI5jl8sFzLPEbfl75/qtCzC'
    b'lbsQFKJ8DuN0IvMS4EcVX2lLsiYHageTJ+9tYNoqw7Y/O8ljrkRmo67teTW9VAYQniKgHUwP7hsQjuyoVC2V1P7vGDKTD+nckzla'
    b'0Z+FXF18aJUOre6BVx29PEj+eojukZkbvV0kXuYLaP7Rxmryt73MOVZzaN7rvkoerYOfk2TjabKzeZzH5x7N3QbccQ8oo2Mzoswv'
    b'zWLDi/k33brLZTqu81UAsMOUzpFFg3K7t+vbhwrFQpBk23j55HA9PTxgLea/4NvXEP3SKCxw1rdBN0AdYwUL/taQwW7dIPgG9u1+'
    b'cnOP9aiZq5P02d/J6O7t5Mk+k+Ha0+T+KgsIKPQFVcvif7CX3L+XbA5xdOGV68eXylyx9fjoB7DGtWE6fEzS+3ujrSd4M+g81frJ'
    b'eA0fQN7C3hdl23kIRfcPmLRuSjHeEJDZCyq9Ynd7HoQgeCnkbN/u0rHfbbL0CqaBJgLhWHTh42Vt/FXDdSJLcfuxd3B84xv7na0u'
    b'Q5/BQ+rk6UV41SkW2bwO8Iw//tAk5LeQdEidfotmbWbFdWab8DFnV5uTzyVjjEV1yh6NdUEY8A3oilmvUhZA8kiWMmXGzLKLhHnT'
    b'vEWmiTJwjUGPDVxmJot815qT3UVVtkOZYvK3OHFRnjmYYXkGlXn07QIbppDR8ADvL6ocFqJrTyeCffrYmCxUPs4BKx9GOXey/Hc1'
    b'XsyuiqiXIw8XYv4DjEpevjDYQKj00cFk0Ute38JwzQuaEn1Yefcw0g+HOI2l/4T5eo/N0rtrIiIng4VpVP0lZYW3Ziahi6BWv0Wr'
    b'SttRVtNzOQutOj4Lm/h6DA4eugudeDxJQxyvw2UgaSlIbURqM6Ql7PawsVATeYY0kL8a5r9a/ApaP/a2yX4hAYCBgT+m/QdQSwME'
    b'FAAAAAgAAAAhXIKrlsk4FgAAbzkAABMAAABhbmFseXNpcy1leHBsYWluLmpzlVttcxtHcv5+v2KM1BnAYQmSlp1LJAIqnyNfueK3'
    b'sq4uH1Ao1xJYkHsCscjughJLpyqIgh2eSMWURUigDMpkmTJJF3MHiZBE3dG5KuefJN+4i/+Q7p6Z3RkAlO0v4mJ3Xnp6up9+umeU'
    b'SqVZLs+u/4KxRMOzmOe7dslPXIDfJafm+czySmbdYjm2aFYbFra9DE1qcyn6nc66Vr1qlqzUZOH1mXwiWZycM1hpHtulcFAY9vXE'
    b'+cTr5kL9QsJIzOBz1cfHPD7O4WMykYTHf2849D6J7//h3D9fSED3G+lCab6YvvALeK40aiXfdmrMq9plK+XbftUyUErfqvlemvHp'
    b'XMtvuDWWnPEs3rps+uaEbU5Qr1wimaGOmWQiPzN/Lh/9nJmkX3I4fCFGyCdRGzc0EXxztmqlquasVUURqo2Fmmcw17k6Kgc1ZaYL'
    b'IlB7FIEeSAR/3jLL8MeluWmc7IJZT5Vyeeg6z7ySUwep4VMCW6BY/nw+mc7+wbFrqWQynaHZGMMPbh6/8gFnnfIS9ECRaMBUgUub'
    b'zWZLVrXqFdM0g5tXZoHGOIuQjs8kxwd7wG401iJ1LcPHRWpW1gTikgy/IXngL2pjnEYXLNNruNYCKj/lWTXPcT9p1IyKZYIeLalV'
    b'bpPXxVvPqLtOuVHyvRtgoFftWtm5mv3kt+c+vXzpw8sffXJB6cJ1C61k12wFmr9XK1vXUpVcvpK9Yi3lcjnxFX+l1e5zrtOoe9C9'
    b'UCgahWLRYLNLv+cOwWrWVfYBaEV0iGTP2mWYxXEvmaX5VMouGzao/LpQJx/WNa/CAHIRBbtcLHBBixdEO7vCUq992FiYtdys7b1r'
    b'12zfSkG3dFpY2AVtQOGkjPfAhlnfede+ZpVT59Jpva3vNmDrc4rA9KZgR5PzVRfodTFbb3jzwus16YQmsvOmJz6npXaynuXzd4ZQ'
    b'XNRVtpiTLdLaPLZoeEPbBm/edK0ybgOYsRihCDtZ9WGxqYIBW2qXLLJt8Zi1Fi13KUUryeXpT7Zq1eb8+XRaSJKF1fvQ2zTMEsg4'
    b'a8yWcIDZUmG6KNpOmMoP9sc/Mvg4pX6cUj+aE7Oa1A6IUDXrqGqSHzAT9ttKpbzGgqEJDS8y4mc8nzElRhOQcp1vi8EHM8ToNyKX'
    b'mpxk/2pZdbBL053w58HW551qGX0cHlnZ9nyA74YN3WcRQEFBNQZmygA5mLdgVqsWyPzB+x+LHlkNevGV2C/hkmgD9ALcZwqXL39M'
    b'SxPVI4a2Fno1k52amppmF/kvMNhL1+pODYDANqtgtuy8HEBYtWz2sWuVbA/ESr2V5satQ4rluuB91yD0wJJSLqAJLB6i1dJ7ZWPB'
    b'9jwYUscVBEvYJVf4LsGm8NvUdXgwS37DrJ53FVcBBLLK9AYf8IVHv7ju4PeNtGYLV12nNodzIC4Lw4XnXB7+oSFey+XwkU+VFrZp'
    b'GrMgg7DXD0x/PmvOeikz602QLHKP0xPRt9mRb2SZsK5s1SmZVesdZ6EO9gMN7bIuoiU0hm5G4hJUxlIK0Yzhb68pHyOn/I3jVC2z'
    b'pk2AERkGl/OQnmmEAicbqWib8DXJZ4i1x1NcFG0V1P/9e5ff++jDbASnvHMR3M30nFr6fCK8f3fw5UrC4FaMn720IRV/MRE8Xwm+'
    b'/lMialfUpF4w3SuWi07Me2vK5Q2rFmoPRK+ZZIA5lgy+2w/uHIdbTRa2TsJWl73x5mmvG+x0GZ+Nhdvr4UoneHzCgr3d0+Pe6dE2'
    b'S2b4ZJkkfGXhVj+8dRP+DQ767PTp98FRn5rf+ixYXQlWd7MseSHyRE0s9Mi0KlEmRwLd2xbTnvaabCqeILzfRxH58sMH68EXLWjY'
    b'Cp43xbzYPnx4HGwfh7efidnF5FYV2OPQVJ/fC1/KhaIKYHnhbhPlX91VJAiW/xy2O7Bwg4WPOsF3fxOzDdqRLFFnRdgHKyNCCB+z'
    b'/fnfmnUvJ5w8iy+QpqG5+Zb22mn4alezaroLXi7JN+u09yVMxIKXK4ocyUxKTpCt1DPRs18DogN7y8Ldu9BIbSMpGnw1cLTw5TGO'
    b'Gz74PLi9oQ8thcRu0fPQ0GobfA07pexPsHw4oheBtpw4JwarzeDbHmxAl+btsMHaerjdFjsCfHymDtRO3UsgcPWYCqbQgWW8uyi4'
    b'cEIMwreJROo1T1+uhV9tB3c6LOzsQgMxZ8IoJMLV7uBBJ3qROH3aDJcPYR3gASfwmztOJJP8zWdJFA2UIR2TU5T5tHcT5wkew7Dd'
    b'7UGnDVKgPXPd6JKFjx4PC7gSPpIeRcuFuIOj0k6RsHw42jJajdhDzRCpp0LKUW3cqIQSx8SpCiCa43qp6wtOGRh6TH7tBXPO+kSN'
    b'Wzf0gFWxXfg3x6hj1l6oQ7QwayUL+IjBauaClRMoSQ2zROzTBmsAi9S/4BsN7c4gGTjXGUQdxxkXRyLaA0Lxz0BQ3gWawWbN0hXm'
    b'O0Q8Kg144VvE1OdhFezqPNCSmiOnKwtq65RKDddjdo3NOmB9parpeZyjRDhtIUnw4gADJiqegFPBphamDOBWGHQoiAPr0hi7GvXt'
    b'tIxjttpMBn/AV3rU42dhznHKnlG2KpA/ekVSGYmkxUDw35JPXFY0HDuTIBVp4W2jUAX9abqf27vqXAVl/wtNfRkDGgxE5GEBcjYg'
    b'11Io1IY2ZkRs9EU3auaiY5cp132VSFH3fG5EhHFyUmaq7WUy/OYkfLjBgqMmIEO4dcxmPB+pCHgamjxl7vwFYlt4vAOAIZA8bikt'
    b'YqqYSQKkov1rHSG+ttcYYID0ZG1WxICzZ41gBINn+FTChwRcDkrJUWsALPDIHrhpgHXJXYiwNilYQzKjf6I4QKwAYPIu4OyjHR5S'
    b'4xVEFvcjo4ggk9I/Tcju6XgqCO9Hu3yOnyxY3Elbv23O1RzP9vR0VOUxKLZUuQ7osK9TGCaAIG3xeZDfqBzmjOAY7VisJNWMlQkl'
    b'i4Ot3DpBOhQND3u7C/sqSE6wtza4iZr5khhfRO3C3TOmjacYdFrho8ORWBXzMQiLEZVqSaIULHeClf64sVX1+q5ZtpxKBbQ7tECi'
    b'Nz/dpLonwfYu0dDeJnGyF8fBNy/JzUhGIozPuuHna+RT0VQ0FupfLC9Ya3ISx4L1A0lVFF9DRZOzBPd246grtlYqoaNSSHXXBcHE'
    b'XWh3Yt2wsSqGqWAVDLgHcUpc5wpMFu412WCzDfAyaMO4Kx18fwbfVCLi+/aCjQGZR9Ur1lLW803X9/4N2GAq8RvTda3qp7+zFuqW'
    b'S4WmhCxCoFP2esHXsPDOPqiRWAbI9LwLcrKwLWEjfNRjCGYKxgAI7jVJuccrQHpYcHMLaQ0sIOyd8KXQaFtybFrl3s1w+y7az+BW'
    b'E/6l5u3bygqFYGCinAzjGMTISVODm33cAdjIwV3Ok1uo0WBna9A+eJVoODmub/WQBlvtkus25ebgwrYfk4TArMbr26x5Vy03x8lV'
    b'BB2E4xQuMjGcZpKGMAr4yKPSKNRJfvZqKq1T4FeglCSOkMUNGYZKAWOWhPVmWV/3cnn+N4Z8NSrzbwDB/9u8l8zwL+Y17YsIZigD'
    b'3w9S5NaapkHXrAGx5NUOTvQ47eGjEPUp2BcTGrZhXsx/yzRak5TUlzT4csRAaT2DplkJ4nkeIkAkzrW4iaM1dvZHUC9hKKT6zOCr'
    b'x3vuyzHCiYJmVFpTrUBQXDVZG8FfCXsiLwRBNzcUI82kxCAXk+Ru0A5cpoMgvbeG4LnTjTwxgjd0nGeHwfMWtCRfv98Ptp8po54X'
    b'JXTF/ETKpfMKBEROUkSpgauCBU83wm4Lcy4+DyRTkZKkhqI0jND7a/gCFgbPwdo9eIZ0K7IYLbeBbA2HesmD3JNW+LBHS9huMYEJ'
    b'EAoIPD9bDfcAZR+tB98eCnQKXrZOn60P7iuwOibU9UGD+6d/60izIKFhw+LvIpsL9v4T4B5TOTk1ZHSrVGo5PdoPHq0PJ2lDNNO1'
    b'Li2CWUL2pFioFipoA9ngy6aMByIVDHv7ECdAjIuajYYPDrEjR06wDUE5L3KLZWdwUCS0wjj21mDvx1LIrRaaxFgNxgUnqjQJW8D9'
    b'EXpE/H54EKO0Zlgkt+r1pGup4eU/47haZq4zYV4aGyX2VMgaS5Bfjc3xyMNkIhqMSlLkUOu0K2PLQzCB5EBDnkRWfPQMvEE4exz0'
    b'cdWtXUKo5wfhXgvDFghFfra3R+/bbQhWmBMMAAdU2k/7t/pS9oTdO+210KzJp2RPbr2bYbtFxCl6R0WMfrDcxzIN9ELpUPGru+Rn'
    b'w2REwlK40zt90o/ZmOJGAshIDJg/OJLTwfA7YWubRIPhDwHj1EIM8T8gazu9Qbsftk+YdLgWAdcrGNKoj6Hde2OKFVlwtpKVmjLO'
    b'pSkKVeJCcEWWLCqQkFZ98+2Po+OsN4eCSzxe7L4Ipfd3FRcIe8eQeoDDDDE8sPbeQfC0rfkvKuLbLT1rI85Cw6GaAWjASfm+SK/F'
    b'l6T43sbp3zFf7OskdChyxae3MoAJ9KL++/QEiWicgMQpgJZlEK36bh8xCgPe7ceReZHrDm4enj6FYe7vY413Z+0MWiPjClfYUYsJ'
    b'HQy++NPpCywat4NekzKq3jogO0XlgmgOwWO4Wertj9NK06JBJqBFEF5d28XqGq4FIBviCbK/ez1EwmB1X2wdKvLBYbh7JwK6KA0I'
    b'IFLfgo36CojksWqWHZmtkINH/tGSmwOEk+OqMO4hUNTsy8RTBDAtWZPLutYcMMxLFVG8qZp+Km2wumVeyanEjPrBBxuPmnP0K0vP'
    b'H1VS2Fg/HZq3qBIDOsWIncDde9gP7vQwMgNKPOokigUavVJ1HDdFA02CK0AwCHdbAHPQc/Mk/O57pNrYiX5IYoX599MVCMT4BTHm'
    b'+Mc+0jDFAs3zyzeLWlJpV4Gu8gVx8ki8ERLaulljdKsCrzqk7Mw04D8MjTQnfPBf7IcXIOei4siZZIJ5/hK2n5iw8f6FZ/tL56Ev'
    b'KggocHY6k/2nt361OEm/z8Nv7JNXR3mDKBJOrd480AECNk7Bhq1+8Jdj4iGxb/XACu+Sj3dbwGp4KVyGXoibey20nuk3sIDP2QAl'
    b'4NscF+DlxgF6nHY+ong8be+oyxMF5L00d1fyW+FZyQxqQDnSp8AqRBlydQhK94fxOJ67bC/y4mkuYZsTtJcJ7ZKKQDO+arF1iAiR'
    b'j1O45aEvQddoYAjcAxg5H7OIwdY2uTgg8cZGnFsjSIlAI/QKPg+ZJBK2dazYQ7zZF7sQbjb1GPQqN7XL75P8/lIdoj2LCueQnCVk'
    b'wT0BJhV9AHNK2WW8r5QUS05m7PLQiTvPOA1LEMTzGl3M8Lwmox83K1V8LpLB4548eM7EAStDpnlj9GCgiknj6LnA0CFAqeG6kHPl'
    b'+Pglp1HzPYM5PhibeOdZ0LJsuktvlxdtGGPJYDVI1HLUJotVd70YSZCWE+Nm/XpGPlZqBq/txh9r8cf6uAJ3DmeCMSbi4Qx5zEaf'
    b'KvEnfYSrYOog2rumXc2pSfBwMTm6//EpAdBomf7MSnXuzKF4Dvza6Fjs9deZl88psulVazwCdhp+yVmw4kPZ16LaK/Tma89PyU1k'
    b'sn0uOVSZahHjft7DgBulsMquUIEOHenFMXK6nW7YaeLxcUSqxxY2iLHc2TjrHPcGP8lFsaXU42UdElItI/JucQERZ5MFaQNTIS7Y'
    b'xeQZksY1W9k9uLWiZcSiI8Qp0Y5IT1TFUhmXxIcxC5v5kYUhwepDzsqGp0NIFvUXuohB0kdntC3MPQDjUNFSKVHbMXV0XB+VxV+1'
    b'GXyOnyyxTAnwhKSj1Y2pinvAD/p/xnrOEG1YmNiVAXEJKqi0eXddL7tGRWUt/xMT0o0D0gwXW+TddPI7VC6IEj9RWuExhRISmSlT'
    b'9r91EiyLzGnowDYuO7MxckraT3NH6ZrK5xXlE6kkZ1UvPig+W6lxC99sjliU2mq8Z4/uwHD9gmqMOV7T13L0na6sHwzX+l9Z5Jcy'
    b'nlXQH3O6cjCuXhtVSN9xPD93FhqCmajKRKcAYHnRijgRuDewiGVkB7fItrl4kf4UDAn+vh6n41SPPauAHB2/tLunR62Ikv1fsymq'
    b'Gbxwqy1hTAkhOpkCrbS21WFGi/JRUTzs7RNufbGJ9X1M29V6AuWrzzeQGKL1tzfBAAbymswt2JZbW+EyJEkn8qJOhIW4nbc7wbeH'
    b'Ag4xJihpI0djkQGLEpLOqPSzI9us5sbVwwjfyOZ5ZtwH1hasb8MyL3LiHBNfgQ5KnXZc2jn47E54e3dw+zii5NHVlPjuRrDRw2Rb'
    b'3hMp6DLRRRL6HV8c4SaPyPAck9Rhz4O0tBAhQIHAdEcOlxRXxcZU+9OGGokndY9KGqozT6rwliwa6mw8v9bDhAsUrpyanpr6lSBo'
    b'pjtn+Z9YJbNaBVD+pShyiSVJGUXbWD5BvMYIJ3jXiGRCsCLmUlHeExeCRKVhpStzH6D4q11Gx20rxlCVULnX1vuKXow7KO2sS5iL'
    b'z+zGdhZ3pPo/pSSogSUZzBavhw/d5InOnCKU/JnwSNWlEdI2uLUFzkAu+eMAOhY9KRPCsI3hSIzbFBBANfRv1pQjQUhjwdfZcHAc'
    b'zY3wPpcnXRk3b2tNQxFR7cHoOaYcJhXPMYlCrDxFUPFOHrLS2RMXu6sWRKkE+cMLfhIJf9V6KAvuPeFla6WYGnzXCyCtBgDFYhCW'
    b'hhD8ePu4sgeq4sj4/ABPH/Bc8dFdNviqJTtG8EpW8LRDi6c6K1665NB8+uSYLsbF1dqtPg6BFeXbIPvnd/DkkjyB1nPUorz72aF6'
    b'5snPfSgI/+U4bD3Be2giwX/MeSrVtLBUhfAs6k9R/xmTgQtXcol536975ycnq3btStar4wVo8G+A0UnT9e1S1ZqcnsoCSPx60pua'
    b'mv711MTUG+cmpqfhzcR0gnHMyCU+nYVNv5KATBZy+prj1K2a5bIaAEYF8lXLTeRlgFruCwVR9VIVXSbfXVGpwwrO2675P3/9g8PC'
    b'zWODvQFTz0ya+R8JiwLMVWuRJ4qbx6f9JidvspRxe/eHF5EYYCj9FdioAVC3hwdxMOMlA0V98oTu6OT0SU9Yd/C8JUskHNzFyQgd'
    b'NYtYQ7vNjWpw+yVMKkIl1YZFNGoNRWHuLtohoULouKgU7gWl6dwl6frkqorFaMGcysqcu6uFZ42qK5lOxOV5MCBxo5MxIlF4LNbC'
    b'sgnfBPWYYquPZTmNGvJrqCr80cXjniAKURUM/foA1aTfmdTwptLAKw4ScMCRwIHY2+9JckroBhu91xyPM2QTcXmIoK7XCx/20Ik+'
    b'eP9jDXU4NgJPpDM5blWywLTdDlafwQYbQ5V6MbRIL8TWdtk7H35IysPr2H0lFInzM+7I4Ut9/0S2oZxmEz1qfYPkS5gdyEy1rCHK'
    b'NerypnvNXsw67twkZGOT029NT2enzv3jm+d+jltLjRCQQ4RFf3ilj/LbJnTsNsJDZYZNG6f5r7wMwsKHG2H7e36KD3pGVJU2ilrh'
    b'B2YKs+39N2IpXk+gycDBY3Ql/I15Bo84nDjfVfQ2jQevX62LDQuWO+z9y7/7gKc//8EAMPC2Vti7E10n7wjSOwy6qumeVfIjHpyh'
    b'EJrhhh0X7OL/g3AJL03btdx1cafX4CU8aHojjf9B7P8BUEsDBBQAAAAIAAAAIVyLq5mR5wUAALYRAAAMAAAAYW5hbHlzaXMuY3Nz'
    b'nVftjqs2EP2/Ut8BKbpS0g0pJkAISFd9FYNNYi1gZJxk02jfvWNsCAayXfVHPozHHs/MmePDquKEli6ucXlvWes83hzHdRl2xaWk'
    b'ycrP91nopf3D/I7rZHX0CKV4eIirjIpkVYTZ8XgYnl4ZL6lMVnmcHQtfPc55yUVyxWINBvXHJn37etspSyoIy2XnmrC2KfE9OQlG'
    b'UvXlSlrBE0ldWH6p6japWF3hz7Xvec3ndnfwC7FxzDNvi3ZHGCtvuGSn2mWwvE1yWksq0hNukrzEVbNGEazdX2/bIG4+N2mFxYnV'
    b'ied4DgqaT7W8wYSw+tTbg9nW3/mwYu+rFRkXBIJGzafT8pIRZ7VHoRdSM+GWtJDJfpg1QesEdsczdgITdmkT2D7NcP5xEvxSk6Rk'
    b'NcXCPalZOPoaeSGhp+0KIT/c+/DrodgPnSj+tV15BEW+P0vm2d+Oh003Klitguon+6GepFdGaJ1T57x3Hn1Gpps6j4LX0m3ZP9Sk'
    b'xldlQLtYpcZTqYGqQ7LdtsG5SqC784KQVqmu/iqLCq+IUhWhe6bsdJYJ2u1D20/jPIx5gYqoyNOp065+aBeAU7+rR2dw0/uFB2+y'
    b'/2T7VgoOYQ8+isKat3LzuEGh3ExQ/JF8UNq4uCxTDpZFyW/uTQCkcH2/namgehOzEDrJxjIYIsiPZdRBHrDr3hiR58RLG94yyXid'
    b'CAqYZ1eaTnCo445U3PB344wej+E5AGyE0AGDqrN7BL8A4MrLUeB7qe7vXPVPMsWwiQTnkguIdtFUk8BGm5asYvKVZUcixrDCrJ6m'
    b'739TwcumHxNEK7GQdmmWsI4OXfpDlf6gw7oFs+AV9sfojIBODfAoKcIi125x3d6ogMYbocGYkYjuC2/eA2F3GFV0FM8PE4bWxjbm'
    b'n2nvymD3TxR71tLmvekJwZW8ScIexWZe/W1pzmuCxX3oqowQj5jGynFL3fZSVZ3BDworaEOxXPvbZzWhlrqYXg/6QIG+px37xM67'
    b'M/c7CiHuQ7AsfsP1c32Hj/Mwbad5fMmfRfSvmuyVD/jOnnnISp5/zKBkTptxKXmlcp5OSqfb8ImKXRzR6tuowOv2m+lXEBl15qji'
    b'3SY8a6m4YkVZVn6PcNw+hWp8UPSiE6aGL0mpx06cZ2TM+rsj6mPr+5NQiVnZTt3aRkPtdUsVTALEQAvUcnB1zAkhI1cIbm27Hbzp'
    b'dRKl+UW0sLrhTAmLRZ9JAt8fqqWXW2550VldLfObaWpW8PzSAru2LCup8+AXqU6Y+PO89g1uTFxeFC3tpIneebj1f6i+vutMRbCO'
    b'H2sB9ZNyj0qH/AlktBCbHPK3A0Rj0PYkyomR0i+jei60Tp+U73sumuVoIpQupT3m5VC53Cc+KcawUuEsM/Sw/s/3iYMp8x5mJ1o6'
    b'gsVdSlzBDWT0nCoQqNzJJiV7L5nlaB46nuFY84+kn9IlwP6iY4EE1AMVKk49MwxfA2+ixuBSDPpLcbCRuMO5rjfyvF89m8CiEjct'
    b'3Inmz7Sm4bQG3RCCYBh+60tFBcsT2P9SguKGcTt1fbYzLInzMM4NTkYvAX6wD4JYh97pi0QVIYWelizHpXkGGR50HaDTgbI66nda'
    b'F3mmmMD3kBscKrqyOP8wkRdhPNsl4+Te7TKxG2SIDzk/LK8iT0QfSUyjae0qkMPjbtvFcU/UkpV0poK/45Sg5xSlYbeB0reaVxQj'
    b'zwncQPrwTJz2COIL6GEkZsUpw2uEgu0x2qJDtO3fQGEXUNv3zXDtwMvGHl42RtUzL44qviT04O0Qav2Xb2is4jUHGv+7ooThNRzc'
    b'8FEcKIHQEWqvZq13scdyFoBHu2g7baKXGtq3V/fIUWh20OFp/aRyvaXbc/LX28IpI986Zb94LhD+47j6pcaZ662RmhprJS+1+Ml7'
    b'vVarJJuT0U+Ts1/Ii2GRESH4S1YLDT/u1uDZrdZBAOtD+YZ8N4IWVLSuoOSSUwKY6Viy5q6eUR42j/EuD1yzSnMpAJkCTp0diluH'
    b'dnrrIr++3v54+xdQSwMEFAAAAAgAAAAhXEOlqpHWCQAAehgAAAsAAABhbmFseXNpcy5qc5VYfW/T2hn/H2nf4WBpN84SXF7+a5ug'
    b'3o3tInFBotOkKYomNz5pfOfYme20ZFCpFwLqbUGUu4YGlnRlK5cyoS2XFm7QurvvE598hz3POceOnaSIK1Wpffy8v/yex1bVNMnl'
    b'ye0zhCh1jxLPd82Sr8zBfcmxPZ94Ncv0PZIjt13dNpzqrBJsHbKNDttrsm5byRKv4fm0qvtmaVYZHDWHD97hoe/CSdmkxqzC+u+G'
    b'z3aUtZhMWvJNuAKpBTgkpKD4jRr1gFFhze+DzZese0zY8x7baA9b7cH3veBumwR3/8W66yR41IOnwyb8tslw8wMwkOB9kzW7yB68'
    b'2hvuPSRsvzP8dmNwdEKGW+vBdz15QIKj40G/pxSzUm1ZL/mOKxT/44Q93yGs/fXw6UsgXAflJOg9hpMD1juEyw671yXsr9us2yeD'
    b't+vDB/ucb+sAhBPWf8H2W4Pet1zpw224IYMfTsD2CaWWWYWQcmv/eRg86nNHWh0IHtvfFip5EMgAVDb34eQ1a22gC2yrg2yh+H6P'
    b'HayjvgBs6ILXWwfD3XakD9QV587Ab7lu84CTFeoakF7VdVa9NE96mBKDliEpmBF8ppVNy6euWsPaqGm+W/cr6bkYedmp2wYQS7Yx'
    b'ei+tWdRe9itxFrOqL9MvRC1NZ1tJqFhy/AqQRmyfoqOsWx5dsHS3OtWTs9IV8tlnkxIs6hPd9lapK+7NMlGFm5mk3JyULJjDMBLJ'
    b'DHqhJDqYB1lzSiZGnlEgqQTz/mSb7W5DHf0X0hW8hBze22Cb74KtDUimBhW9EfztG+DlJnAuJGJ7L1irzV6tB68g3U+fCPkx8wTl'
    b'4yYobwbv16Uc1jkJXnRkWQ6fxhQpwtk1QkFE5ArGwqO258hYxKIB7p9Py4c56NYT1hT+YB2vE9kNkflhpmPec2d5AEjw4C/s6GDC'
    b'GiKsietMyvkJBiTjJ/Wy3o9TwqjG8nRuTKHIGzt4MiXckEeM+CmpTPoU2h38ux9894bnsxtlCa7iBrO9+2E5SDdFAsFomVD2vgP4'
    b'CAkFouD1MUBkOzjsg18j/9WkI+e4eOFOsLlDAK4BQLAkuujBvZHOyG4sBsD3UiVeC2dHfTneB0RQ80a4+4a9akpjATLhHoCOAH6D'
    b'/9zM6XlDY5AwrGVIFyf+z7TajaoX7Ro3i7frhbhxAilcqnsAiDmyasJUW9Vu/ubSH353dfHqjetazXWMOkSsEMkqnC9qplHUBNPc'
    b'mCgR4Gv6ErVwTA5662zzAGYh/y8dUrLocPP7Ybs1q0SX0UN2vAGIPdzdYM9fizMYmxNnylpBWFAkd+5AcJ/1B8dhppW5ieifFeh1'
    b'mYApz3iIOR7htJF52d2GosIqCPuUO5FRyIUQbkSfjCJOZiM1RCD05SjLXBpn4XU8RSKmUhSy6BUEwOFjKInDYHv7NC2fLh4cOVU8'
    b'Njthrc2kO2MFNK2CJ0r1OGxaJTNebCOQSMAS91vwhClAbgzfWJ+PDBqfKQI3wFMlE29GQedSv+7aJDUvFytSsnTPyymmfk5OfCU/'
    b'X7mYF1bBjhJDkHgRYdvFgKnVBjy5PD8DnPO1fCojjMmk5mdq+fkZqSufQkvWEmtGyanWdJcu8tVRFabfrNtZMczhKrl7LDuOweH0'
    b'pu5TL9mTi1euL964qbl1OxrlLo5yV0xyjYKDDVVtZE2+x55tYGu40MPUKJjFdFrGUavqtZARn4Wy1JpkrOFOcFZKRc4QP2YiVZKl'
    b'IfSEBMm1qG5Zv6K+zEJuzDPJIU3CxtlvsrfHZHj/ESDFcLNP2IvesPUacnxKBCbKTCwasezJ+SarjYsT1TbVFFF+7fXY4oEF33pI'
    b'EL32XoY7txyRsAnLzuocYlHDdLlw/vwvvtQhOlXTVjVNS6pJpzXf+bV5ixrqBZg5P0+oUmQgZk8PxE/yke0+YLuT40FkxjJtXlo3'
    b'lr6C7GjUhvccCrXJSzTNy0Mt/JE2srZepcXonWgkwM+dWpW2EZaWWa3VfezXXNixUOzRKVSYq1UdA+dEgkCc8cfcIP4YjEnPJUxY'
    b'yU0OqwkTRvLDZvtU8bWK4zuIZjmbrpJF6qsrMPWitlNNQ/bKStQlKHRl1GxJeT695XNx/nQxfkKMH4lJSuFgR0GIlBbKMQ3etqHN'
    b'WkX34Cyd3OlDITpf1nJ+svfLlr4sbcFLjgD+BAIkJcltKucnQeFzx7Gobk/nKTkAUpCL3Mhaz/wzBQSQzgGsz0AzjT2ejU8fXJ7e'
    b'd8h56NdoSESw77v5eYAqr+TUaE6BLVYBtMZCzozAV6QeMg+Jv5wiKrxYDu9106nZVCqNkO5XQIYBfFGgJUSkwLZUuMdzSkNSiqhK'
    b'AlVkObk9pxP0YRzCwxmwOyXnmMz6xCQzdF8/B3PMs0wDfEu8WXEw6O0MfjyB8PRgjcUpdyk/leZ/O3xFF4uQoAaIw4WZtd8MPjzE'
    b'MXcJbJShTcHAAyp8qf8Aot62YSYGb1v8XZvPdML+fj942cYlaXC0j29VrTZcZGHy9/kL+1Y3nLAjO2A739gHI76GP9hvnwFWCTZY'
    b'U74BcxLbLU7ZmD2+vmRRTDPVMZ4843n2fgerQuiTOazkoyWIl8xMcrUeUYVgPqIQMB9RDI7eBY+fxeSMVaMgxCzilbBryTEaYDaH'
    b'W+0rB4aCoogq4E/gP/cjEehUJjE3oaASfkHAmmQsqYD23RN8vx28/cA+vI6F7KOLCQKlaS8LpCdoMtxloal93bT4LlnMYtP6MB/C'
    b'HeUjy5UUR+AylQGRmZRCdBfuLBRlUWOpwel807doRJKfN8yVmJSqbtpKPCKVi8Q0pjGmMtJkDChuZUlBYj9TeKdxF7TRxgaUefEb'
    b'UyT89kST0RXoMLsETTYy1KtXq7qLCY2FCMWFD8YsCGXEbQjPYlYItR9PlUttA4D19pTtMcu/v0DaTMA0vXHVWEvuk67j+PiRySnV'
    b'q2jBMvWvWBQvPwdiVeHzEKKlWw3P9JTEBheeJrfQhesL136/eHUxTikHbcTBR3GhMDH2s2MQnB2b+0XZJneUdHHie9mkfIWfK9lo'
    b'uguhyWF/mkzdXeafcqcGlXPKg4kQZwmC94pJV2cjg8KTtbgKmXb8tDsK4C91D+BgqW5ahoo2pLOx6F65BSpMW5PfYk8nEN9NxfOR'
    b'W6itcLEY1RnJ5E59AYneP+IWw9DEXT1cehZcV29oZdepqlhI2p/q8IaxSC2K1i1YlqrI+i0gY1EBU7EO8vCrYSN5dFTz4UrEBZm2'
    b'Td0vfvvlNVCW+BALnZFsI4krHrZR+K1crKjyLtxaJJyFp2E0cBdLgC/v+5gpp/qkpLWy417RSxVVOHUbvJIBwn98zZrm6JyY4Pg+'
    b'OkrcwqiZbot+hlJZS6tA+rMz/wdQSwMEFAAAAAgAAAAhXIYovxS0IQAAp20AAAYAAABhcHAuanOlPf2TFMd1v7sq/8Mwke1dsbfc'
    b'gWIldz5fIQQxZQQUZys/XG2l5nZn7wZ2d9Yzs/cRfFVEwSosUASysI4ECKpClpyiKhiBhCpyUuX8J/7xbu9/yPvoj9c9s3cg6Qdu'
    b'p/t19+vXr99Xv27VavVg/ifB5e8FQTjK4yAvsqRdhHPw3U4HeRG8EswHSQdhOml71I8HRXMlLk72Yvz5xubpTi3p1C14Hg/yNIM2'
    b'68mgk643L/z9sX9cPHl28dwFC7OW5Ek6cGHePr14+txZC5P0h6MiznKAutyPo8FsEO598Judrx7sPP4wbAT9uJNQ4fjhrfHtO1xY'
    b'ZHEMRTtPHo8f3N59Z3v30VMo7SWDOMoQ9OqDve3be/92Y+erK+GWQHnYSwoaKIsAnz6A7l7/fHzt7vj+1fG97fGXH42/vAsd5Zt5'
    b'EfejImnjIF9c3Xv3ma0rMqjoJnEHB3r+bO/OR6pODFTEG8VbaSfu0WCdooxr1sXB79/dff/h3gePdh9cG7/3cO+95zjh3hCq3jpz'
    b'XnaY9KOV2PZoYRpBe4DUOXH2rINAUvRiAkVUkKS/fp9HCHb/8/Pd93Eg6hMnce/p7n89H392xVbFa1FvBNNMifBX/7j73qcBLsrj'
    b'K1AZDaLeZp7kPKmdL74J9m4/HV+9p1YAW7zzCAgSjK/fHX/8WKLVj5HpCC8oC4JOXMTtAkm5FO5+eW33P34TIJGuPwvG17ahv3B8'
    b'/eH4wd1A1z28pXDc/eCqKhzf/Wb3Exhr+9r4+Sd7t+HXg7t7H17DDsb3f717/dru9YdNgL2KDd/7KMDZPrmGuO19vA2LHnhDyGZh'
    b'q0FoZnE76vUQyfH9R3vbV8d3P98PORjCRW7vxk2YFiK3+zU2Lo8whCFor9AgQILHV2CKOMiBXer5wvCMEFYr2HvPJ47YncGhTs1A'
    b'+5ua2Hrc8Z0rgZkp0eiTx8DnvC0lVW/dDIBv9m7dBc4ALvh857+3g913Pxzfuwpd7n5yL5gZf3wzgMqdr2+M//3G+LNbHhZRuz3K'
    b'ovammvbendtq2uMHV8dPnqplcub4u1vwE7lOzxE44bP7e/dvlKaqYIl2n/0rEu4PT2Wrd387/uImcdK7H+48gfbvbI+3nxkMAUHB'
    b'um2QGEknKmLLvZonCFVAmgVskY1iM7tiFDGMZBXc/uk6wsKfJsAXq6oBb9YluVsVcxF7uw1z1Ujt4yW5kSe3WvPmlUf9YU9MilGw'
    b's21igTsdUclFioejPHeRZ/qX0DgksSciyh57PRfBdFS00358Jlpm4WdVyake/HWqxbQK6M1Mai2J10Eu4VRQwoIcha9hnHXTrB8N'
    b'2jFJQ1JDUM4aB0U9qgsoYGWhGvYQojcMHdqHIIRJV6F4g08t11A8R3l8Kulx10wuVXoaxN5g1Ovx1zmehyqiznlpTGOFPZfaxlm0'
    b'rn8C4iRMu1Evj6EmXotxvejT4+Z0NCjyNzYvjFA7D+L14B/i6NJb0bBGGr4XF7hYSO6lFuN3wX4ORv1lVtjYUDWCVt3RoI06I4jZ'
    b'ZqgV0Qo07gFfnI36gBBqlbiu1oQRiXvQjbE32lkMy3bSNidsgMzdoGb6qUOjpvmC5ua3BaaRgkPzRBhqgNQ7kQ4K6BiaUP2cEu7F'
    b'KEOc8XNLTmN5VBTpoNZD1mqwSm0E6eBEL2lfgnWAWeIaV8xHzz/kHlCehaoDNSFEaHOIyGsYU57HxfEC+AjK41oYZUk0RRigesW/'
    b'giQaBWeiFe1Bu+Q5caNB2gwXdTon1wDZMwnYPIM4q4VtnF9oZlo/iEzpEP/kNSRSunxR0wP6zuJhL2rHJ1aTXieLB7Vms3lu+SIg'
    b'0IQBsyTOawjf7AMH1ZaSDnAWLGKLpChy1jnquDYg3gHbs14vjd1JYJNGyjYNLmssQ6UwwuBwsAgjDVZqimnRpEXYenMYdRaLKCtq'
    b'x2B5psP6nNtzntVEh2zsNrPRIG92QQDVMpKnTRIRwfz8PAsc9f2DH0CVEiiiUpdQNckSUUnfPhJrDhJsTb8UEv4oJK/8UYbJMEbL'
    b'rWLC1D5fWnIm0JDjNCT+rebFNBnUwl+F9ZY/yGpapLxKE7dL0l8JLWfmWRt3Kk96mKWdUbvIgU1aPAvLwT3c0S4nHEazdhtMkj+A'
    b'9RqM7zzfeXolMPrRbrZO3E47wB64EaN8c9AOD+L2vJ1mMcuXBgy6wg7FMT0t3JaHzhKvNZP8VDIAiczQ9brhzr9c+Sj0ZRWu0XTw'
    b'q18F9nPGtFA8zP04GDL0j4Pm9PRMsMCfzSI9uTFMB0DTJOrVjtaDWVNxKtmIOzXGu7ydWC3UgMPkfISyaK5GXG1Qk5W4t7ByTqxw'
    b'm5wQcFemG0FX/RnQnwL/bKnZQGsyhJqgkk9G7dVaTZkWQcJua9Be4hKYJQ4CHBF3lpIWfIbFMIQpht1BiFP1a7tcW0Bt6/BhYEuD'
    b'n8U8Z8xBW7nkbZdIxDr+bSSnpBNPFiaKs8Qp4vy2UDlZkkqyLAFAp2UMFMcVwk6KIfBwd9BqWOfDLZYeg60ZKqtK2fdHg1cDrOS/'
    b'BKDbC8ubagpACAmXdPJmLx6sgE1KPW2pvc/zbsk5oCOc4tYDKg+CI/AXFlQCKFYOZA/E2dZAoqawW6E5CmvoQuF/CHulnQK9ljvo'
    b'zmBTwsBw9TFa/ZnpaZgt1dRN1QyJhO+7u/uy2sUEu1Va6dEQLdLzUZLlNXeZUd6gfgCLBiVUVnOWdggtQCdb62iNiEpaDpUcMzTp'
    b'u6RVF+q8EMQHlT6vemrmyT/FKBmwv0VgVIKrczGCyXb1oFhFM/tklqWgy13/6fSbwc6zRyARySW6/nD398Yr1GzPVl5RhbHmVJ7l'
    b'xcDgp1TqnKrHqUAtmySId8FbG7cjorumPi+29kOW3M7f3QJPJth5/hh8ScR5fO+b8dfbe7e30ckZ335v/N4zbwJ2cRFxGmg2YHlc'
    b's3jAyuWiWAkLXE9TusalFwkWgIsmSX5QQLB51qBgTRdcbCkhtmUE6pEjAQoxVhZBksM8Y0AmAnUAugaEzQ9z9Gum0u5UN+11guPn'
    b'm8Fxdi+IqEF/hD7MagStI3DJyGJfTbOiWfZHiUGRIaWJ0osK5LwC102YDYQm2A7oUdTWqFJYDwX/ZoOMamsqfFSYaNEaSA6Q4kC0'
    b'CKXGGvypw949uqWsM7VB0uHx84ATjkk2CiIF5By1YxDsjWXipwi7+Ml8sIx/F2Ces8Ey9WF1bRxl7dXFdjoEHQounFRK+M2igDAL'
    b'rXblb2enL4U6aBU2QhvcCsGUGLR7ow5Yotw/iBykPysM9Lf0iuqYJ5rPaO16/vLlwaykP+9FFKi9eJZCf88/AcYNxk+2d3//aPfJ'
    b'7T9/xUHDYPfxH8bX7/35Kz8+RwEK+HXrJoB8tPM/z8e/ewrmzB3g+GDnyZXx7+8B0+x++g0GPXae3QRDR2+ELcczBcSk2egi5uCA'
    b'IRU/FPidsUBiEhIuux5MoEbgINegWFMZKW/YYOfxnfG9KzpsdPpNxG3828cU+LvxPsfooJ0/BRI27zweX3ugYlwga3YeXxnf/5TD'
    b'WVcoAgbGJAy988UDITe3tF+NLrP2rt7YJO5H+efxM9a/AduZ2A1DqQMwD9qeT5wjw9OO9thfapkkR0oiFEPjTiDWlUDLKDnmeTvW'
    b'VIsFX3TMyi5486AlabkGISxzO1hg76ZfHI38bLdL2keqOpg1VDFGQqkLwmECWqVOpMszD3KJTOg6FwjVChR2nTBScvx7TrowVEG/'
    b'5rassKlL/wl1vgJhFNxl14sK2PIMLLqesQ3LgL/ImLQ2xivoCBFiYb3pmlAaYQ1HsyxBibkjDC3dFOFbAhWzAFBe8wmgwukCULbF'
    b'yv1RcXmqq2maxyf0hKU55ZJgzrW67AL20jaJbHQEi7SdslMbrhbFMJ8NcdH3gZgN6571Msp6ykD7xYUztvPVLO4aQwJgmrwFz0dZ'
    b'1M/JSTBL03BW5IBGvE4NsTwHNOBYnxMZOAAr3B8Nx8lXDVaTvEizTR2MWUSQmi6kBo0wbEC3qsWW2FYcptSiTBVm0bpXokOSXjGH'
    b'I6GQApCmOUUlTalS04NOnJ0HtGsVMR4Y8Lz2di6QN1T2vIa9FPc/cOYwm8KP0JFT+dqKiiqSkMC4ZKSDZLkOrJWNXLDRJoYnzy7W'
    b'mLmOHFlfX2+uH2um2cqRo9PT00dgNIz3mfBlEHhhLzt23Tq8S5fizQZtJw6BweBuMA/rVQzVMbYJexsDxHZutJMAPPsYoNR6uy7d'
    b'4BItGbqCbN+yG8CuEjsCNe04deIuzGrWeu9gHIMh2AR5U1g7b5llxFTUlPGLksPsOcu6d3JHhoe7A9lsAzEkTsABjh0DS/To3/zt'
    b'q1zUCDbRN9EcgxCvHw2mgh8dfdUUOv5ahhZhjBJ7Xg96hAmh7BQJ3Y+ySxQIV+S0nAW7FiO8sPKXtxpByCd06LyMH14hmwUsqP/9'
    b'nH7dvuEeO2Lh+P4naGjwIVbNHL/V0S7befKn3S+eijM+fcKjofXJXT2sNyoQG0bFKuLVmQ3fAmrNTL/9+tGfHv27mbBBsfNZ3DTR'
    b'BljHWy/SPDy8WbNEqx8O/a6WQWxgQHFCd+og4/LG7HRjc3bmKFJrpjldjboFnkHo11/b4nDt/rDHjgHs3828EOzR16cN8Aug8dpR'
    b'RHp6Sx6YHog6NeIh7BFyndqokAq6jL/E8BbvuqCdpbnyG0Er5avoJhYpuNqrcdZk71LtgAS2eQaLEYxyaGf5PgIjEbZPlqysFgEI'
    b'2GEKkE0aDI3VVY5cTjcCXF4MgDJrKAMSxBJIFoBL5qfnguTH7obw9Wl7VKTdLu5KAgM50BRHLAGI0OAyj3hYwvBug+4pLhesrya9'
    b'OKh5g1Ek2+0WNDuPaOQgzQH6Dt9G7sSRjiQ2/HMUmTQ8vMEVao/Laqn6aIc3h6N8tVa9CfCX4HbF6TKQA/Jq6JOIyD8ve2wnWZvl'
    b'RXtjdgNaGcwa7c3ZTSxQXdUb2eyx5o/EoNRbuGXnT4sbDYew0LXJMgkY7/4jJZOCP39lT/lhU2Pk7FWBhAieHQ6/T9Ca3wW0xtCF'
    b'Dq2GEuQkJB1ao6auOiaiRnVjbcKEQfmBtenqtRBzF64+CLS/x0Jx99MHGj8hpbzZ4HQQirBfCP/y8QeBIo4jt8NZTTPnSD2Y3nl8'
    b'NyybKmzHcJ6OHzNUKUHGVLYBDBNoMFqYTmVNiwU+jJotRRpZe1aHmb1jcsasplmSD8QtIhT7hb7AvhmBtDEOny7Q4o1sUTprn5X4'
    b'2XynJXkaBCiLxKUlYZ2aMLWyn8td6rQw9+gJuwz10bxqxFldS8K4Nr2nA3OsDvwj7Tt1UqPsstUoP7c+qDm5BA1sYs455kw7axmr'
    b'vjEUxPQU6Cuvd1a7rtTbVlUv1mw2ldYfiXKSzCJkpaG2RMiR9ggHCEt7pII6FG/H7cy7BuPuGPfV4hZqgbs5VsJMjxA1dfRQV/Wh'
    b'5wpO4TFtaXSV8OWeISxNt/zGIHPwqAwn+GJdzNgutIMbQc0GNF9NOp0YN9AhvR5z0rktgRkoK79VSZ18j5/jF7VC/xQ4I6bi07iu'
    b'J9L+MMqSHH3aub+iDia5K447gjr+Z8iRDs/kOXHMWu5KA2OT4yLlvaQNXpKxsQNlZC/pPltg6kb2yzIIFU1hbzD7CpmrlC6Z+1l1'
    b'0B/FsnNgi0k9bPoj/tjDFKsPmkjoKIEmqSL0vxLgIT6RGd+9ipxIRz/mADdrqiNcXVUTY7iZVDiKKuFko9A05Lw2as9ntlmJKMYZ'
    b'QvR0DL/aAZVM4Mr1aJkmZWhCBZjywfTmT2f1V+MIl5NqlE/5859CGaxqMsjjrLiQrmtBv1QKjkLXNo9ijeMmVv7WW8ahZLewtIZk'
    b'61lsV1V2isotgeqmjj+CSOmFc4SutiyKVa2+nRktp51Nf0ZvQJmehef+atkund+kr3BoVfAdJY7RKGUKfYt5QXcwL8xC86dVQlVQ'
    b'ViBL6k2mq1i1IjX4t8gasQkb/KuUSpL063PeYO45phGZ9ozab9CO0XF28pvkdsNpye9JQpxgEECNr/7UPIqUAqQyRmTDsUnfj8Ny'
    b'cLIcPLTT2Wr43RCFkGpOV5qckhJAg2ZebALD5nFxPgPWyIrNWjg1NczSFUyYwoxOeZjMJ8h+FzIRTW15LA8tGPIZc+0JqIBNrpgO'
    b'wUxvW96+qtBrvsim3VYtrUq6yYaWfTV4cI6WMOF0rpbi/8n7ldj/O+Uruev1koyupNI+PP6iPB2GZYbel535fOAg1hWMSw1KE152'
    b'GYvApoi9Qm+SUeZrZMWGUGO5FT4O5HbB7B6vL2ueNePkRZYOVhwZ28BBGiL5UdV6EUulcpcn61vlRUVFe5WSSx19q5KAlDWkjrIV'
    b'Y5GR4CimPnZCxhO38xrkzHVrdXMgSYTOJ8EbQGu/4gBTg7Qo2742Hxuz4/Gs8cu7lLDvRPCQ19SgwvD2j4PR5xY92OxGPUHHKLe+'
    b'H56jAA21+2cQhm0c1huBzrGS3kjDWmINdR9Is36V6yO53+Y6Uz4dJzvP+b5O0rGsQGF/ldpnd4eLZvOXozjbXKRNl2a1Hy7JnNb5'
    b'EPPtw9YP6wugn9ujvHYZnX5YgcV2lvZ6s1jtCtcKXrMoOLyWmlmWZq6YzCZGS3bU7RaCrCwbMa0kafPBiAL0YwHYsInHrsBx7m4n'
    b'L1aY3DXbWzkPzqkTWXDeTqQ+5y0y8K3IFcjM/CV/jdEJE0GvQ5oY4Jr0Y94x7srPI+aYe+tzhG4J8ncBACjXyTjEvjSQ25vpjeT3'
    b'dJZFW6ssOjxZUkncUbsdD4u8VaW7KJLiLaiCd3d/hZphD0erEO5J7UyTQK60yUvtJVyS6iO50hYCzXJI858xg2Rn89SdEO1AJqgu'
    b'yiNOFP5astMEQYCXZLrlCoWKHwxVvompr9gB4h4J6WznphqWoEHmRGyWBAe33DUaJtUW797tq3tXH9MFtgd3tSar0PgvJ/jQ/Jso'
    b'3DhYAw2mFPe+tISTVgTW2SAwzNIspyKGQau0vRX8xMXV21klFgrNng8jfakh/L+PMdard6KK8yY99zS5POMKs1NViogWNkk61dAG'
    b'PdzemXdlwIslNJTcqeoaQNGOxh11yJtyBbSb7aD2IoirMHSBUQe5neuaAbK3U+ONGvw4OOqEf8j3NUDSkE46wopmZKRAhpaY0a9H'
    b'7sRFlPQqqGnWdYgLGveHxeYU9UkX8TDt8pPHO398ilf5YKPsXv967/Y2ZVS5+ZoA9/G7MiPTCIY5xQb6qJ6vZplhu8nKKKPBmHZ4'
    b'U0BrKQLWPMp3CMif6kh+hA7aEa285spJif91R30wRSQqnWTN4AHbb9Qrco0JA5e2y+oxNabgOUZQYjg0vY4SvIcTnn5Tx10JVAV7'
    b'zEVBRhwtvnce8cU5VvmN0n0I7qEFixqBp9dquLcH9YVeunHX4AMTNyiGFXmd2lVcBKYbg5ParUG7loiKKOHZBTKBSTlartKueFi2'
    b'P8GtfYKwZcfDyh7tdpSdEkQBVchy1AG3Cb9If/An3lMUMDKSqEKIsss+SnMeD6Zk3RiXHRDVsge//7Yj1m6ojsqWaT9di09AB7W0'
    b'2wV57lww8WWzc0ih8gN9oXEa1NHGwZJjkmlGQVtGBU0bH4Hv+0WtprbzqxShe6WG0ofOqWtkqPZIE7q2OGsHGwdXlpm6vqrPN8SN'
    b'SWGe2jyPJB3lLIwZVEh1BtWX2SwED4RMoWzMbpb2Tyo70zM7FTauzcn317rK2ORCP8Qmp9StuycxYUtqLg8rP/VPEMBvMkmTasp+'
    b'C01qCNuNM14b01mFnhIrCyrzAEhaKgRU+61WnqC0F8HUreyQQwLOgPL4qcQFnDmkprNgfyNms1LNy5aumu+lUWeKqz37wmBo7QvP'
    b'GY06i9TQc0STzr5MSzKB/aZDKuYs78u54kEm8VUA6wMmCSzy+2BTv3R2H0YkF3sJCAHK8FQHZOiampiYQwYgExBM3kYUh9lQV7MX'
    b'Fht2Ov6tRiRmMljBg5vaQPSl7ncMMCPgTNqOerG6XRdeSqd+dgFTJfrRRtIf9U9lEXX1Jt2Wmw1e2yqPgaJN9UjRL7Cyh6MCtrsJ'
    b'h/eTPIfu9YJSIK58RZeAVcKQxFxdmdYuZbc5GiQogGuqW9Rgwe6NK+Ovt9WRm1o5RqS0371cRhzjbNoBfT5hzEm6kBGRSS9mnmrk'
    b'SYqbQ/WdKTxzowcuGPkJ526Gb5z9wMdeLG6IVRrBSpaOht6ddOJgN5HBmitd/4iTdhF3Q9ccu036qNdLpzs5XwKRdowqougroTxF'
    b'jeVxgQKZbEGaAW0bhQ7m+Krahu7HeoFuNCLdqLCvFE548FUnw0nC6OvljIO8ZD4pyDyAJcQb08jMJJv0YQVFM7lc32/PogFex8FB'
    b'm6tFv3eKHg3ilu4oeBNA376iBeY7Wf0EKf1WVKw24SfQAf6F3YU10YapiTawJtrAGhn05tbwL2PFTejfeSqGDYT/Hg5m4qkfwQ6C'
    b'KobU6mBtTgXP4yE594PNsBJACHrRvTtDzic2dOSdgoTEnN1JxKkUMixhhPjD23Xqzp0z//L9fl69SUEO3VVgB9R5u77gx9jDfnJ/'
    b'f+TlcA1uVjqo5MsAHbHR58ro2i0NH43gYun4ETc26TudIS0rjYpFqigta3n5ohiQukKopseRanamDjhTIY7XB+d0I5dZ3UbRhteo'
    b'YlTNbxbMhXJITU0aqiXGHFRC4GKyDJpzpeHLRehNIuAFlqSYsR4O/lelzF0YEEjGS4qW1SERMAEQRkm3FSvdzOEotKo4EWVlUG3G'
    b'qs5URsQEdSJRdTQK+56BfF5GwU6yNkRjm6Frtg1m7DVNucxk1AhMtaOMjEc3XkeZ7YhLUzuoxn0lx9X01EvWYhWm8U+evA7USRO4'
    b'GqeOnz4jPF0sOn98cdHvlI4ZS4lk7Pdz1/TRCF6rz5lWZrITWpp6auYMiJsbWvH55HrSoVQOdRopxpNXuF/BFA/VIZsSun0v7ham'
    b'uV0Z0dZcoL2ghdYbadqLo0HNNXfr6FUckkLPjM3irhQ+VD3OOSAm0cyRlNC1hfecCgQc5WU6SvG7gL7hlfG//LOKzlHK0/NPxg9u'
    b'7zz+kJ4xe3B79+bn9va8MeIXRKjKn7CbGciRPWKY/cYyD/M5e4JOqKTXQiWo7PihB5um59AFfRhBSIb1t7uMcsre/GOGzEYLBhSX'
    b'069gOfEPM31XWeszCpF8ZncSpQj4oTgRiBPhJN0rI+qGMr1ApglgiTH3i2GxrSZC7RXeyWlUAUbaubGWyvkTVa2XCIxa5XmyR2X9'
    b'VT/W6/ZSr3I7jU2OgYcuLo0SnmDI0RtcemYv60DK62Tu+xyc64ypFlt6QzlBM32907tc7kQ79PMOFshcLqfLp6a4lLVrnC/nvOc4'
    b'eLThEqqBKWzbCm2mWeT7J5FRF2YYvrgeVTmV7VEGpEBbD3QH3pFX6asRMCmGFyfBe5r3QLSRnhLtZb72te9LVPbcsU9Z8SoDRkS6'
    b'EOUpvr7gS0J+3nKJyGVTMaA5plvmUuYSmQ55Wfb2hi2onpg0lmmgOuqVa9wLsJyRMwH0EDMSqg9mF8lAE693N1QR1emHBpYIXGY7'
    b'Y80U3oOuug9BryZSmJ66atLjKnx5naT2s7s7XzzgpFrFyAv6vdXg+HmSMPCnPmk4lcGrOsfb+3Jm0fBsSkc70DAaTplJqPwYBmUg'
    b'oRVlNhWuFE1YiCKngS/hC3QaydiKwDVO9Hss8KXFrmruUkrM3XsKgG+G2CMUJFWxZm6PvMY6Ev4RjyWQ1+vCGAMZYP/y7odBsPvB'
    b'nfG9b+hVAczvYYrTOtRgDtie3tGol0ZCdFRj50kEerNgwnqrpw5mxnevhuZFnaBisoQAM+sCUm8W5lqNwoShKGGJ2cuM6J38incW'
    b'p1gMiY2iBge5WfNTAGD3GNHgPNZYL5nTFf3u3xs3E3xuZXWpLytCSgId+VzJ/n2aGfUgrN5BmRa2Ad0oEztgPyLWvUtHXrMq+tRd'
    b'y8C2qFRddsdZ1+ikqTYXi1inXxgNZtXTSLSw9L1G32iHNQwr4qJ4l368y0OqBwU08R7RQVeBrCOKM9SHcvEaWBPES00QNoYifrbG'
    b'VgVpzGrWBUGOq8KXJIe1xDWatssLRN+oFy/YTvlBUvf1vYMGkvK1PMoZYLUF1NQkGzeK2mWMea/hSz9mxsSODfNM4GwgPeLMjlxG'
    b'ryLhDoa6kKJBoPmK7qLyPSfn3pM6iJgR/MlgvIF5oQR37nNX6gWeQOC0gb+WfO+zgB3d2R0TWKrkVYrsIdU12WITU4vE+QsvReBe'
    b'VmMbqEHzxoeLCL1Zx85xsc6T/qhH4QKRHB8Iaegc15q3GNRTo96dRUECN83sXHXCV1enIR2U/KRMShUNUWAtG0fnghdI9rSgOVWe'
    b'HhTp24B/7fIy8Nml2bAd48Vpc4e25D7hhbSac+zOe22BMtoX9CEtOqzsCVZUlKJJpSfPHqKjrd5R392+SXk1fMcUkzB+e42eBrj3'
    b'J/pzbdtPsWHUyw/yKla5FG/iy1aOm6qujtWrH6TDQLh5lE4chpsXacxLyTmGrcVpOT9Fo6SAX+m8QdMQIr88kvsITUNK/jKwfobm'
    b'RQ7nVcq/ezjPVxjk0by61CBycsyTL4H5Sfky6lWXQP3gMjlTqOIfVOVMrKFdSyeDBpcAkxedEPYr+Lhe1Tu9q3Sygq/1k1GLSaUT'
    b'bybg3DCqT7DNIspWYhVRrrqlUHEbxTz4sx8iIrNVP9YYxN5onrmih6D3BvT/NQK4OO0CyYZAdLpVGLbqgh5hvpquT4WHyWva5wVj'
    b'/4RDjME8tM8oPBKDHQ7JM5fGmmp/SDngc04rjR8D1fd3hNXps+rQePTylpMXUzeWteucHUgH8fyYvPnNkf59uKBCw5XHKtKVFbr3'
    b'WCsdqh6gO17WJqvK4nxBpjRpTdVMKdOovVFUQudBNDZJW1MzdY6Ny6TPF249s0/Cz4FTVZSvypcpzdsNB/qmckXQzwn5KWiyYy5/'
    b'96egvm2M8MD4YOmuvJuiM3lZ7GxtWxPXP3i/uZPk49Iyct8xyvaCaChjzw27zbnWnnnERJkt5a7RmjTspk155yyMrvFHvbfZZD3I'
    b'oneg5WOeQlaZFxTkGTHxHPawJMVJwzoGDeuoiVc+xXh1dxDZS3kkCamydCTMkSMBvSUPhAPDDx/t4Ug+P9zaH0YDymsC9VOA26He'
    b'cg1GgyLpETRlxqE1Cq5V+1IeRIMU3/kJ0kHcPJhWXkQs0A8+utePnXtvVTcwrcp56ZcSeX/ZRTn0XVblsocFh+R5Su6V0heYkoOg'
    b'c94L2ywvzDvNv7hwZlG8qmefBORgV9lIWRoiYANNxqjXS9fjTousCWEu2l/aZG41jNVo3gQkcxkrmK+UxdiwJjLWqS2g/wqbuNXy'
    b'GUDnCZgp0gE7oesIeIYDBez6lWo2Df1ovWM+iqRDQ80XeMERxOZ6ml3Kh1HbCXkpuW8ksj73tG9zcIqJiRnocEKRbQaXlYeGL0e1'
    b'8XpYUIvRq5JHPuCAN6lQVc1NRIVGcvVDCZtJ6HpRePbm6OnZj5+WvTaKoRI6oMLyXB0qbH1vq47z+39QSwMEFAAAAAgAAAAhXL22'
    b'AHiZZAAA+GQAABQAAABhc3NldHMvc2VvdWx0ZWNoLnBuZ0y4ZVRb0dYFirsEd4fixaW4u7u7Q5Hi7iGUYC3u7i7FoTjF3S1Qirv7'
    b'49437vfejzMyzkmyd/Zca8pKtJqKLDoKMQoUFBS6vJyUBhQUNNLHBYeE8PFknrsi4uMF2l1DVgKqZpL08OMGzlZcWRwKqj4e9cUc'
    b'/uMe2VVO3x0KCqP/Pxf0sEuZFRSUVay8lLiWj8lp19dx7aXk/UczS92ooqFDB+8SdW0QvQrTALHuo/KZnZEOS4uFL0ulddtX3Riv'
    b'jtG8aU6miDCQUUPCHmVGPjg8VA6UqK5ZhkwBwG6CqSeKxFq4gC5/FEtgzsOWbolOICQuT0BNVm6xmnpvyXkX+XIvcr+37j8VmON/'
    b'3vg+O9vmndt177vmeNq8ZOJ/Wg6O7guLIvc7cJ6ZRaQIuBAssJVmO35nmvGbsXndgj+8D5oJlVIQLNt1m8n/1m7fYldqN9aPKfqS'
    b'ElfpaVSz6y4gcvcbFnO9dCuGwu/g2ftBhJOT8x+M6fNZ7gtNmjqYMSfoQv81SLlJGo4mFzcbJ5C2nepJy+M4UZb80Wg4T/SlX/TF'
    b'CM34JepB1e8x+NE7Xa5QxDiznarGXf8m/yDpoM751JhsCQSgjEfpue/Y8oWgBkWAwWABsXiWTx2G4yDeOo0m7fd40OR3MwVCbkIC'
    b'BFUlDFg+nENGl6cNxur0Ud/Vhdyz/KT7lIMKpHxPpQj8BoOpy6K4mPOO827B1zIiIqINMTbmoTbTm4I0u8I4WelUKYr+iNO0pPcs'
    b'RwsVJISuTxKFeVGiNALF7aoHPnLD4QlB5zi9ndF3Je4iU9OwpxFX8/3CvQ98mbVbCnKXPdHO32tAZanmY8x2Uk+BqabSMjLAOjE0'
    b'z/i0hHyYfjhCBJvu9LSucbvoFQ2BRyn2o6gK2BLbNHHhY6kxKVXGV8H7reD390nPm1yTZ0WBzwX3OYtq3cHD86hs62fP8noJk/ox'
    b'VO+pWlO6N/7RNcEUkogLr0UHdMXVWME91TRe6DnQ6IjQv183HOi482i1RnZf0NS9Xnpp4l/q4xQbgYkc52KFBJZC1AhmYAzJOZKW'
    b'U9/BJDdcjkVRNonKZSoDZguw6lRHK/zPKSIWubPUCx8DWbQiwxsS5Yj8Ic+c2H0H/BABAntSaSRwIdM9MOcSGS6pcmokjWW6dWGE'
    b'QjPc9lMo+R0TWiKh1Ht/QlpEBNIaTFh459ogLbNx0GUr8TMAjIQBl3GAJ4yagdF3FoYEIZgyDaIovnc39lg1GNUs6DD+KjP0AGOT'
    b'h6gVDpxxaTrmUbZX6pa3zllyOywyfMMi9pv0v83JmcGCREPfaWBjPBkjoQUZZkr45CwKrjL4ZQkYGcsMHUjGekcTv6CQ2Z8sI9pw'
    b'eziiUMRMliXupobU9s3WIY67bA+71cpJlqYxDX5yy763Dp1ht2aWuBYr41w3OBLg5JTBQD2YmJerR88qxUpdsFZvEy/dPLfXck6d'
    b'soPu6mdTXBYp8da2Mw+Kj0SwMUfloF1z/GqVWDkykiZYRrVTKHYe/8u1MFY5Xy16wSd3+rzeqbP9vEPKx/67jemcOUP+/f2BZLzQ'
    b'xX57FABfnp8bGXWTT7Oh0m362yUYvBJOTK0JrI25QG3V/sWcFDEgjSUCb+mida1Ff7Y4LpEFVA90UMnz16MNfW6NTVnXVCp+6iLY'
    b'kuxJv12per9vs5MZusgbGiJGJE37PIvkiZZqSVzoz/bvNZ7xa3GcolGVSOdF32kOsljsme84eiFXoUYiyi5Fj2fX3NbTYstOurTq'
    b'43xW+H3+c+9+OONunS6tOJXCFrzh9GQbvhMRDgrP506SlhhXFxX0C5ygTML3Waj0WooMbeOl36WUVS8Czl7frPXqpislfKR+0eS4'
    b'V8dEhiRMCyZG5AWJHmrSwCN/fVHkjZ68jGMZGAMqlyheYgeuS3NyPkURhuUP2Mwkz3Plc7TWi5e1KE1NfIc3XtIf1solTHGksISk'
    b'qGqHwQ0w20EDPLl/HoFtX/7x9fw5Z/2MnzHMDh9xZITivsRTXfmUAgKUjIfR0ritfI6od2/ZHA7//CNRnYywZd5HbzEg2mREWM03'
    b'y9+gqSJOHyktHqgQWPBq0W0byJTXNKjwjNCTfK7+2vMv57IhTji2WpvctrJpPNOSKx95o6Fu+a9FIxVlncvvkc4lz/YgVoO0o766'
    b'0YvwSAtId40lJKJ4q0pzZebYfzytVK3fKhsG7MeLjMAhOUvo3EtLbcN6xCXQ/YF7xTmU0iHHmz8SGrTgEDkW07sbzxnbcaucx1As'
    b'CVBj9/2N7CneIbDH8YSk/Z/4UY4ytDlJ35ejf49tiDX7c81QE1K3DZuRK59OpC7fFIgHpb2RYoxpaQqxnMWGq6mkYK+w+r6phiSt'
    b'ljKwJt0lp5Hf8jXBEbNJopzJLwWHvQi0rMVmdPIb1MvFyPSYlhIklKpuj7lRG+vedp3d5KMgLbRMngutoOg8ar0msN95ixi8Tb7c'
    b'NWYv+Juot4SMElqCqEDAJt0bN4tOjd3eITGxlFVuhIVmuVvRPOCIH1yJOBF94VFBeVKkxlOwfmwGP8B8Pw/6WcTyDg74619o9t+c'
    b'VjkKNd95txKb8pjjz9fl+UhIC5EyTTq4MS0ef33z97Os7aZ5pgdSLpWKXbLBk0LPENoErn+M80h2tFVlLwzICDxpqq/P34lHDPtd'
    b'm0LbtIJ94L5VF31pzf8RR0aZtmW/LP6doyGIK6tVx4JptK7T757yvvL5Ke64YPPY760vhA8Uomai4+GsFmhnxr6n8MyWpTCu74cf'
    b'N3jypy7fkQpXN2by2qk7vkkomyhe2XM5nXMIzaGoVZqiULxoyF4mUnyTmctqQ+1VsY1cEpGMiDiCfRrLRfEM1UUazZEi8WyonZ51'
    b'f9GF+JbxLPUaiRPIqP4IlUe+MNZMKYQVs80ajoRkIXhRFbRJedQ7CWmi3f7xdfvGiau4pk1qKiJ4TPtMuWesm5W/v+ugiugnGuEf'
    b'sOsEhSgHvYfGfo7bYr74kri7PrPF001DbbzB2nZA0fuNEwSvbDeywSvvXVD+vs1CoMG0DKMEnkhlsAMQ3gnRDBWHixhlT+JnYZLN'
    b's8gnzpg1Xxgc1a4JZkLGKj7NQBUM6RY9FsFIWZWadQCYCDYc38FJUry5qRNCsDXbe3dxB+YNprrqjk8chWocGxw4SGulbgrQ8T14'
    b'dEpEag2R6nA704qnv+jEAC+202/889S+Mk1xW2LzD9jaXcCcyoo9kN8fP3w/WmDG7BgrLKDXyoEozfH00QnDtfRMmbyerZXM8hWV'
    b'u021v32B09E0FAdhbMj84IiZRiwe/gS3ps0lxtGtK2ltcI5lW42mZbbQKD7An2w/krNR4XnqUmaEDcg9CG5873cvyOzeb7RuNny/'
    b'PBmo+9PGzJ6regs3/Pvvlx9uN/jg0zl4PzwA47tuz9PCgBnBbS5Io9J365S0k9ThTAB86DhYFeZ/lmNjp+WVR0SfLBtiKSWzBjEZ'
    b'XR1IubofIdQsUw8KByL/bMsvqX+nK65V2n0yyX9Ke2yVMbbZztnI0UbojQyWbOcrYUEOuaJLk3tP35Dbvemjh+a/eZUflbhkEYYp'
    b'0SSDqyx+kyIJaIfuQgXV/cR1pKnjo9UgBuPLaKeZyiJ3bKHRV5kPNHe/nrqUEmXQPL1b2x6iXFWgLW3REtshKOxhzdu+nuwxzmi2'
    b'Lw1nsVqub2P657+YT4C4s0Kzv2sNP/3YbqsYmr2WoExmborQikfqBWTA90HbzJwTYQgprF3e1gYLX7Ezb/+tUfuSUrYbcUu1dPvc'
    b'xtEFbr9t7dGFhk7ChAaJ30ljCXMMdesVoO+633DJ0rIuyIPRbHwAn/+oKcoJNIFynCSZGn/Rdk7lpd+sEUGhauZQ2WPZ/4o5b/ZL'
    b'aOeyIToqBpGEUF1Z8iVwS7qhf9rubLyL1DK5nQEdIuP8PHUZNss2s4kt1/FbblKRsC97RUza/EaqohpjpvbIfvWljTUp3k20P3qO'
    b'/RPa32eZ1+DNFYMCCmjom81zTZMdexGkn4d8jdyEdpd2Vj74YZn7t1yF3bnaIl5vFgoewOoCEi1g/pr0kbLnsSg49he32nDeFVK1'
    b'YhCmdOnu84QbpyzZk9z9kWVyFK49vpmZp5onCz7HtauQfqMn63rNnBISeC5xZlXcun5n92dovWv8kZtr+h2MLDoF5vhzMmY4MTi4'
    b'VrX5w1fk+22oUkh8+M0OvXUlzXpgJHy9/UEh7GYpB6yjKqJrkhRPXb2ddljmeVId7JqS0lkq6snwbhFVa6cucSF77Rzjl12Fh110'
    b'kAeS51C/YOPab6X5AnpX8cLFdpY1/pO7VlYeISIYqInEQ98TRP7VABFmaAjPK53T2Bdtp33srQ6zZjGfMwD94cuSEsO3+auLcEd4'
    b'rLddJxHmnhGhs2pFhWQwn3Q3l/0lfZEhOm18H9xjoBA3Dkts7cHeLaTbrv8zjq4EDtEr3bdYRKCK9sISofwr+1vNxD7S1lbwwI/f'
    b'Gi/z8eHLCgmt0Kfy4b5waXMqVw8rJNycn9lw34hGe0C8eZZSWHMc6F8A7YGe2ESSESL4QzVNo/WEFEeWt06dzJJ7RDhRknixMYUk'
    b'FDkpEPsyobIJviwVS9vQBbf7rLLzeuxG3TKnVqvjVqVUP91bSkDfHAdHFhE9UE2gZ0zaUfYDzQj0sEPFAhcIqluk/21H6I+QEPPL'
    b'XwEyS2Y0VOAxtGzCey6w5fLMpTDTlPEh+QaGhJ77JAwJxH1GcWWKYSuVKuj6s+fAz7visirqpFxPMkhkOc1UYtxxJUommEqCIkdO'
    b'dsBSzsTnz+ZvsBgdTyueVg5QeResdusMlY8QM1tnXdswNJ8Z1GjFz4MRV544W6jVjWmM+C+EYzmSJDSk/gpf2B4bCV9qHXEzjl0n'
    b'o0BIOdxbu7lAFbqXOCXs8lbkDEe4YMtO7Dza7CVNgsWeoFM0bKXuxPgc8ux9kJ6ucUZ8aei7mALHf2oO7IG5z/PzdhN9WTrne1EC'
    b'xBkqfaWe1qHSKlAjYGD7Grn3d16dF3hOung/UgYlQklBInODKG8p7leR84odMmoOkWV9RbJh4aBlYqgn1Ekmhor90kmh/QnNsqAV'
    b'cwb9THk4B2wx2gNvI48G64Y5T2+BD0UyyLSF6vDZ8rFPMNFDV5v5CRcQpdAPizREf3SDssGWgWXp28TWhArEo0Lzxb8/sK3kLN8K'
    b'Hn/5UO4HLUMGzG5adaDjUXfKGtvfqlrMOV0UuKKA8U6nUvLgmHn89MjDSlYbNChVQTIvNuOUVcOn5FUHq5t1dvM29etg/W8nMy7z'
    b'/yy7P+O6EQdg2FZ5UCCBcvozZuQUYULJ8ceeHStQHd/QmL8sfaK43/X3myh1kK79YBV7O5As9KVgegBAWLMrcMuBWrildEvN4jNk'
    b'AZ365uLpmX0pMTDnE+9njF9yPrRMyHWvOXTvniRFNiOjSQzTUwhpgZ67r9fB7RdTn7XhMPk3ot0Iz0PqF+PKPstRvlRWAVsNo/V4'
    b'wezaxd1w6zDPBc5UkIWP3fjlGRHGqI1hI12sMq4ASMsp0WJ9WOwLEdBBMSkIaKUtfbZZ1hQEACoEwxaf2gQRqhd80YKpWj0jZizw'
    b'SuMYHbSRUE+gJ8P5mN4YGTc/reoXw2tYiOw4Dd27rlDHSQsyTLm353KTduYLkC8803SaOXlICa/XNt7DJe+v9PuwKMT5UhwRr5Q7'
    b'LE9HSfIoc+Edwl5zINzFe8OKW1LyDoDJy4QQFh9xm+CZFj+XqedHwlm2Qns1d2KiGFviwURDQOfFd2Vy+AD7+0uaDT+pbFumxOdo'
    b'SArIfIu462ep9BZEOFpPWD5wqdW78jYaQG2s7Q6kHNX1SboynHczRpEw9ZVIMMyLIKiKs44No1LdqlkVKhwlOJ0nG7KOSG+0mkfv'
    b'8Riq30tVOdcyRPJaaC5qW9oXRTfYx4juK/mtnqRjITHHzFRsw+TyYN7qRukKPBIrPOaIk919lGsqTV7URBQq7mCAGfO6JMWlMSNB'
    b'/hpyHwJ18fybDZJ0lg7FD0Ha68SK1/ToDdsDVR4hHW0Tv2GgHRMvNjaFXQ2y91nbiS5np8XKrTIQD/7u6jrKj424mOXwtLFjsJ6w'
    b'S0AyI0IOYO9ajjm0pv+n+TQ97MVtQ/yz9J+XYLoHOL1oUPgweJm0lf41fqPji2w3AzvtdMwR8RZRitkBQTt9CRORTl5iPcoVDpw0'
    b'5++nV8plQgOznl7TUBVKuKjKQ6Q96xLKwPB+FWfUvVB7/XWZIDiYVfpJF3P/gs+B3d7ZgWZlKlnHca1czEBuv+6cEk0uAUrkqJsf'
    b'G5Qqs1DZ1mXTzcTg+IJpPY+BBYGw6iNCfBcsrDL1bFQ+C7LDFWb9fnq8ILZl7YsHKz0spe+/Qn5fCCoBVyaeTP9MV3XWai6ep2/6'
    b'Kl59+wqMkrd3M7BDTXJfKRKmHHHI9lQLbMIx+je21JYSKYVuR0PKrjZpkAXlZ2fKRUQRX/xKcpOYuyDMWTvFTRD0ZL+ezgDWGuXj'
    b'pi9xC9/cz7ZQsJDcXh9qYkUYVZ1hYse+7qngLersDSgAcAbdE8Klpn6VETu07rdHwplZaQjZzsnqYm0N3hs80/xylHaGCsuL4THY'
    b'LDX+16p2LGhGhp80B1XbgAKb4MPIo/v6Tp8HyjxRzbefi+iLICUrGPOj3WQtn4gCVLtyS2/I9UtD3fXG6PZP815aPbiSkONlukO3'
    b'HtW7Y68pf6vOpazn9NkU7YZqrCbSPqyJ+6b9U1Fxi0CqqhpsZ5n0TmKNkMo+e7hGeKrjh+FBjaJxpyJF+zdx/xBEOVSl5N1AZgrH'
    b'H/pQLYODmjeaEXXes59d94/kJs6soLvAsreKqUMSV4Tgjdwni7NqxSIf2vxABfjnb+iY9/FRS0HAOsWkqnrPKK7ipafR6ulze0Bj'
    b'gllrIk90BQAHG0wXe/rTdbtw/PCbgTEFiSQLzb9uKQhgFwiieO+dt6Q7EHW/kV5XfD2v6LNBQ+iytJG2eAWvqQRQ4Gxt42HioPQX'
    b'xSXv+DFRoE2yIG2JtK1zdQwKYKLVGLZPXLh+bcbrdJoLdLMa0VxzWh+QYGMMS02JDC/2kO3H2lXes2zHDKfWsRfRU3WeNIYwKi2Q'
    b'3C8WKbM4VucEeedPRtLgWDrtT7jBAtGa+AIrkb7ToEC2z/HIfwrcyxw+a6MQMYSGY2Ig6AhESf0pSSTsmq1Kbh4LdN4/3NRb1rW/'
    b'szGRYEOVnJxpcJ1OhJcjQ/8xKjk16SN6Z1Ik661fdEVsTeRTo0+BAQlvVK1a9Xjlv66Ly6Pprxz+bq86A/9KPnpmRFSd721sIojz'
    b'seOsyQN5Yk1TjUG2sNGU3kgUu2v2IaGE3MCJNl28yZ7l7aF4S/E8hLLq3y1YV3EZmV5+/qYh7dtRGTyDKZqsguVknkahHTtDSr5j'
    b'/XpL4UV9EdtQc7fovOJQYrJo0RXnsCjzXAPR3LSgLZBmx++pg67fykepvcuDRwlmz3CfNxog5p4nabHoUF0GMineMhb+MqZm8kIb'
    b'9/iGEtu2oXXaGWkyWTKLuO0j/6OrkC/zSkoMW9FThDjHh4Vjk1Zhkl1NUsouj3vox3g018QCL3WT9gJOMQ+s7I3olAwY+qaa2qYs'
    b'Tm2FPX2VsCPKc8vExQ9L54GjFb3M/WECt6LmMpiJdRC2LbJQ+xrXkb5s0/WSDRWZDEtMfw7OD2sZVUL6WvFfv+etvm63Hvdejpnq'
    b'Y+GBKDOcpp6P1lgBlR7zcn9UnffffBUKrX0a6sQjvZoG2MHG8TSyA0OOqn47QqXqc1k7MYFIEbSfELNBNGJrO010g+o3gtvvBej3'
    b'TLRlH5IJw2o/bYyeg4MJF2oi5bTpAHHVtE9meR0lEYajUEE3G+JOnKS4kh1EFwi4uc2MJ8Jgdqa1Z5U1FIwkGREjmbMaJxcyEgbb'
    b'HLoYEX56pRDYiiGubeioKm+gdwgf+hNcTHC2JiJB4neolpSLwdZ2UOqn83zzEm7KgjYaYwb67dal6h15dbYdbohkBnYKmdVznvjC'
    b'O942BSbPkMTGUDj3ncsCzwC7feGwOcNnSBqH5czTcJvXSctwtLYU5/dzspvpzNMWE5G0ZLE1Y1wr4xfKBc7kDCKCdgdXPIk1fesc'
    b'cTF8n4ztoVcHxDHjoBkHPeSYFs5MSKOTejqZzjtNrCAHBe/1n7YojhJq+tGQM68+hfaBw74LPViVvlJyDuEEqJ7PRiozOWkH+Lc0'
    b'Kii2YXG/pXtRolZLec6k1xuRZup+H88+IR64MuMPJ/E2knxPd6YzQe4rrExQ6wgY8yxR+Un3cu1gA1s7sByQkhqSMK04sJRP/w7V'
    b'JUdq0cf/l2B0VAiIqbaaxaczediafUw30dsXmhyuyyq13Hb06zCD6xPy0y/Ito2/ZnHxugOJkiMXrAbLhM5ab5pP1t2PkVPGx1bS'
    b'hXoqqZxZvSFy8OSt/f6Eb0b+Nb9bZEnlrrK3HddRjt4BLNbPhCgVDQLklUbNn1Fomax2YT7pCaKECHSkpRaWBqZcJSobUNR93+R/'
    b'O+Xcy+T/GYAJtC3pvz/scPEwMGSg0IzfZ1UjDsM4Fs1gq1lrogkgT7sa6rWvXDXuV0qfRUIE9MO3zFx7OLh0P9osxYHak96LxuhE'
    b'yq20yBwPimcco8SHlVY4n1y1lykH1WBL6Wh52H7GD1057qAM6HEbK76bXgkbyUgIdgn9W9OyNhGyZKnPGwXofIWS5O1ms+cfTfLv'
    b'9yib1etWsaoanmHJMhJ7tEzb5oUPlAvKrYFbCNUk6P+hNVUdbbJcjCj1tEP0px+4Ohhzcxia1/5gFsFlye/WUxM6QQXkCGozwpT4'
    b'CgYtCDSIITIG/xDqZgMyNg/BjhCKtu5G3+16qf/JO4WIs6ApFr079U6fbzIQso5x0RDeHhtLsFP/PhMbsCfn/BJOSrzYquCZGoUn'
    b'zx9Rsu2IQ/2Gh6XYPIfQY0dOyHeZr7cV08tteZXHG/IJ63SEbLRNRaKvL3ShSzo+Fy6izIWmcNTioihngC+KvubragHaz5JL3B91'
    b'XmMsMLK3KaWcZEJ/87kCWILZgcRs1/W3zz/Ciy3GA0x8OQJMPA28tNL31UjE5EjFxPTkAPuWMgwBLR1pdMzNjd+mplSOApXLO87+'
    b'MZwZ03jHo9+wV31E3vQSUB/+9lxzL9s3Noo/bFzgXJunui8HIx44v5DBSQTawCYABrVEgXE+1UP/zs9EW95/X+YxXGfipLWdJdE0'
    b'YyZjrwsC5fkP+DzErNPOOrcnEcJttsbatHUbT+MIsYXPOzh/TPcXAS7lpVchms3insAo2lvD2WGtEiRJVfauOB97ziqQGbf9qiKb'
    b'gD1GamaEpIyM2CnVi5cdhQeTA5cTtdS6EnAy35yB9TS0tz0WVF7uFVnKLgkObbFWI6vn1B4GGZXQKE4N+3choP2BTfcp0/RrNSiU'
    b'KFcR2QyibTU10ndvPWqaJk0CTkA0BCfEZWF66nJEo2im7EJWETJcqzqLqg/vZ5pmsMDHk/F4f9ChvZN1FF8wVY9Lt1vsdpqJHvfh'
    b'gnwJvTRqx5NsTtXdtWz5+3yWbLijhsdvUlmR+ijLueebYv78o7TwLgaaR0ZKDrFAGqeGFAGV1VJiNKvfBZP0PJELK04BdA5lwu1H'
    b'tuq6TvZ2ORafnIXCxw/+/Wz5S09afNlzqtncDw4S6mIJEpTglGC805++LOQmn39HmBDv0Z/m+dEHeYX3rvEN7iV73jKtc52inUHU'
    b'bAmeiufXURPs9RRosvAWGzRhbISucYGobVL6dAKJ2811SgZr5vCxH2qWuumMiJ70BpPKTahhQru4dL73UdpHU6zdMFYv1Fn8vUgH'
    b'Cpyrsr5MiWZmPAXMykmw/eokoW/dYIcl4MK1mc8pcMVEweTBSK+dVfrDlEseeGCDXIwnKH5MqJkp4GWUWBI1iJcixtasHFhR0yT8'
    b'hqdogORtKLEcJa4h6xeWyCMHDGk9jcOM+54fp7zBgXXzNn+a+240dX0N7w1eeNA/LVpO4kOOqoNGE8HrFjv96Un+oDaul7yO0v75'
    b'8vOoeOJn9SjVeF6PRvOmGQ74XSl4R8FFran48D/Ole9ytouq8xbLM4F1RZ2gBFaLwCGesxj/pDpC+8x+WlTQPcG6CPkdOTJUM04J'
    b'S3qFkgGs5JKngGAdOvyErifZdZVBxKeL8ji1zWVtpWFuwVb3v69eLMhjMriLch7zKLTo6fqgkEaBEipk94mxIz3gBi2tBa81aQTs'
    b'CIzFGYQ3EDl27msGr1Z5aS0I3o66SdGx2V8+U2SBvJ0tBUdqXHmLoPFbIRmGOl/bBjjNQsgjMNGPscrIkBkl1VaUZSCK32hYkiZZ'
    b'e0nfkZHGMcFJBh/gjinA2JxqRTiQatOmuoDQhGS8GwEvZS0rsaeY+U77NdCDz7bhk5jcZ2dci+AYhcw6GGEWQZpBFW15DcPlvNVb'
    b'XOl2PAYXeePNoMCiRPiBA7FTm1v2CMmwI1t0te/vYoA1ps7wQh2pw0UOGx2psQDnIgC5dTFJceqZoyBHsiVC2N7qvLaJmaf8vl6g'
    b'fkygBWkC/EAnjNAN+VeyryGT44dk+Z1VjEwkLOkcpKzkM/3bGsQVcemP05QIOMnxPHjzun4XUqWeXcsiEyv0+PpiYMwTwmUerZAH'
    b'2EwEySMi32TgnGmGeUeB11ueqieciEy0qRSpLP1y9dIkBQRhYnzhjsQunLvmCpYGHRnpmiqMHhmVgj4o/jsL5RDMzcvAVzNdlh2d'
    b'XyetddYgNj39l/yr6SDDp1AGMkhiQQFZ2ewMEwV5jhISXDAI5MOj1VM4Oh0rpYbK4ZjhfMhfvYLMZPigRgk3jSsne0RN59mNhLPv'
    b'COF8zbGjDrezguZ4EqMsex3kLl47QROMXOXut+F9jCXfJIbRPOM6cVDoUMRF7fewKjNZMHsECk4WSY93Bcc7h2kn1ets8PFZWiba'
    b'5PEis57iMHXEEVj+E10kfVPuC73En4mwTCmiZUBCBUJ/KzjB+QAEcf6O0GL4DixQIC91Xv0+Pg2BIhRPUjzFC87lOW2OvZBSIfvM'
    b'wdD+y3GPKuVTBqx1Hqp7dyQFuIYE2UVedFwl1wE5WzYP4JXV+XxjQXFbHjKrE5PWbFaxb0/PJ8GUKjrihlpMiSk/ebSOQjbsT1T1'
    b'0QEPYl8/39nns1ZgBuieEuxXNDqnWsem+qSaB08npjcjkMtNt2Un1U+X/52sDnAM7AJ8bo9q8x/WqR79FVUjg5dtunnT52os3Yev'
    b'7qdFEKeMrsnzFH8JvDAddFAzpsDkvhMWs5DNriHBi4k0tKRQo0EFXYaukmYe5BFNIyCzARQbqB4kTxOryb7fobIdiHrBckcQ3cEU'
    b'q5t+uwhvMUD5wVlVn8XsmcV6nIN3AMy9jNWaJQ+5Yl8aUx5WDB+f79SzOM83YAU+3kr0UPWZyT/RdRScOd7V0PaA1P4OZqAm7/Pf'
    b'raVYQ3OYqGUyh7WLvSmvmWSDY3dIXiIt+D6vdmffIxVw9zuX3nx7GFCoZ0iu1Tvatsw2yV3YxrO27kHkpT1kgoRcYfehBiPgp+GG'
    b'SbxTabGbMEjAHRI3Ev3lmmvZMDE+rEq2ncuaptQqafi5WEb9cby+++77LraKUzIeUzGpQIV+ZAFOgY4+8kQB2cvJ71dBRArDizJV'
    b'yMC13oOkfE2vlF8XHsePGq/a2TVHsEeCfKbtyC/D/mGjLNrCcCu/g8ME+uKpu9CGTBJMecMscyebNypEoathGU97LGM/uh7Twb+K'
    b'shvi5U8M1M60EgRaVGzuEwJPptuoabvfSmN9JUg+70XypVVXNtGFn0FYU1FlJclslzo0CJQQ0qfJpcLh/g5Mpw85dyINOTsRhknf'
    b'pU264GIh2Wwnu+8CP5bHcag1XPDCCZ7+hYXworrKmdNnnaO/PXI+UMvC7RBXUdnrpQ4/Gj/xGV9ZI/7goOorEl2vWtVyUwJ/WO9s'
    b'6XOYCQzxn71ZWCpWgqn7LsaGEELVstOdVo+cXye8sXnbI3W+sWVp1nO+4KtnKfN5lks83yWLePfFnLwGwemzwNcVw8PyGKza/Jfp'
    b'5jI2jZi6o09j51HuIlGCMB/CGkAFBOPl2ait8mSbcBgOg2EloYt5MOnN/hkXdHvtKqj5ZjVauDsuPeeoomO2AxynOXC/iSMll+Hv'
    b'0y70857SO821FqcSmCRdE31Qju3gcSHuZ++Pu86+0tm6DGs4KkLsmTfp6tdgvwh6bAx6SOEW2pqt05Mms8e1kiA1+s87tUrB0iPD'
    b'ftjH4sXu4KFWqo+qAx8i89059XJUDeqDzpVqVkS89Zt0tCrDc4+Y7+6aEvSONftDPwOuG7oJVVSaa0ITkqw1M+NPhb0G/lz/RwdF'
    b'5+Na8vA6lGVL6cn74obfWD2a+KEW8WOa0YAcFYJoueuwxN+DMIfH9JJxpunQolP8ngMreB+I7ZcqNVVyWj4AeTHviXDHBwyCc5sv'
    b'8xHZZj15S8w7QHRo/Rw6FVcLi6StgEo+xy1TTUwJu1ZHfunyt/D/93ucIdDkm/UJ/Jvn41KiAFWIB56I4tlyy7NWoBwHhUJ/TGMZ'
    b'm4gxSZlmmHnxfkRUgVcsTkNIGhrtm7hYKx899d3JdiSB89Jt3FN7P8RYXmznIlWYvuVBawjwISx/xchMlQRLeKTDnzBuYYxrO2WK'
    b'voGjR9UiXfTYB/hl5lv2rWQ8P5RVPyR+fmXSbx378rPkvWKxuUygCJZOfFyqNu6M1IAh4cdHEtUJBhqxXlcz4M62bllgU81+j7jx'
    b'oLMhvf7TJJL8sEQiTyoiBZzo0uN0cXXph7hSBUSDtOQZkoaQkTLUWfKLLoYORo/YLQ34lvKC/mLIoL22yJ0b/hC8vpjVfCRuP7yJ'
    b'l22wzfYKmrbEcqVemz2V+jupg4zhf7alH+iBjGmt2YntpuhqIScXX2hPPWpNiV2n3TGRBEhuPoaxUHKOIm0SmUlWpN8NOHR4N0cy'
    b'xYy042MQPOuHVX/z9nWIWnCESxOueDeWtLUezwkJsc8s1+4WALU3hhyg7xDtKALsvwO84KzOHFEVwobKWI45fpDt6G2R8Qp3M4Ho'
    b'ymuqZj+LWrtKMrUI+iZQ2T1Uc1Of3FTHjhOM/wrZFujHxVDDB3T1On5RaXiBIg/7ePtX/IG+XNn4P43SqbCxN6EUOvuLl+8b7cb6'
    b'U4rS2sNzTKk7OxAzPKq9VnHFhhPVGehGVkoRvboLA/ZzQKTUx1rQp2tk3Ob4YQOC9W5JQffjP5musx450tGfUB+KwiA5hwpPqy6a'
    b'e4sp5DUAQM1PngucNmsTY8JfIXJhoU+iae272x9h853inK11t+cTVWKZ9kpQ9FNDSBmCICM5Xi8b/Lsrt2l9QXupXjX253oLAynf'
    b'sh5rHCa9uFcxqJWg+XRtMrgBaedFfS4DszQYao5gNGZa3DiljcdnI80lQx32+usmpi02PE9b6Bm8qiVA7sA/rQvl6B8hy6VOwsig'
    b'Jlelj/XuF4px1XobXvNrlzGx4eD+gtG9PVngIobV/K/BMrbjwJCHxz5B0fftX4Io/tO2mrms02q77zmLTM5jMBZx+So36NdmLE2c'
    b'l5lN2pOLOFoY4bZHL8jSS5lkEvDLEZ94T+vU6883fLm5zStuiG8fxKmq6vtj4/mgCUtCQh7L7/dR8SeRTu/f5ufPA9ibL3pe0GQm'
    b'YSxUqETMa8F6TBjvtBrEzBLPsT4TGN7yP2W3b3jN82CkWQTJDm8Rv5UlIPS+HPvNYCCD9/x+n8TqQ3uiIBE2Ks2N91yI0qAFtCEE'
    b'sHs+32+a1l3I+JZBN1d0EBTEsVD6wb5Qb+qzft3Ji0P0MFqpdYX6JWkU2lMNdYNvqAPPG8OAZDyPvrmrSdQIMkdGOgp/5FB40mCF'
    b'xpHd1NAv037Vjr7SFxtnPQlyRXmTIRG/YGjLYJX8caiiWPHXRNi/48qK24wQhhqdddPU1ZbDaeBsOxddrXvLL/go7j0JSBxtsGCa'
    b'zJALLzVVFqj75fJWpQkxHntZujNDp3bciZNY0DXz6inmi8QGDAwEqpGruLw9ZsJCMHQF3ebLaIZU5VOlBj6gEPrS0zf5TnscSmSB'
    b'CFM1Kgcz+CvB2ZhGBgf/ET5gLqOfLJgV4dR+ZIRleMrFkBC8UXFmwoAKmgl5eGKcGf53eWR+MKKHjQFLwsD1JJsNY5HBSLDJpGp/'
    b'B2Mj+AN/puKtIgl+wE4sYAKh5+QdOdcyquxOOMk3mzVzvNlEvfdknFu2TFEsqSlqoqbdln2tt0qW7P4H/MA6bGa4jyC+88pi61qp'
    b'gCTRVn+DvDjWpIb3o9YQi6UaNDQXfp/4LWlOxtNX3Q2CEuN6klIRQ+MWnI+kwalHubkZ78reQzE8Nru/GibBz1H8OAOrMpUGO09F'
    b'yTBGXYVZgi8iZGx/TBSjwjD1jf0ZOpyeauaoPfs/pwp98MfpdBZY4skK54Q0S48DaSmv3gjcQeLwUuycQ4NrQZXL+k+NU365nIVK'
    b'TPfvKsqs82rW7zdOI19Za9eiPxyWzA5Uj23S0pUIn475pOXIgPN5EWt5NlLnWWuINI8CGhr2E8p7JDzqfWv7KiVCT9RKAmH7g0H1'
    b'WTFeIt9/QIUbmLtoi4N4VVvuBwrSAdKeWs0h0x3xXjLVYs2qH4y0wHuK5ZonC359m9c6CZ6O/zeNPA5kZ4ZpdO/SuZ+JKzlnRQW1'
    b'IRCH+wh5jc8lAjzGAit4kso7EXaBKEL/NGli2kneyqChQz9BaWoXq70TrL/dV5W68tx2lWoIj39vag/i23kL6t6O692hmqRAqw6M'
    b'GUa29hZPgpPadylQcgRg4APgkg/a0bQc/lyPDh/VtWWePrzqBj/HvK9daZu+rF7xEQSeLojm4u74vn3bc+RQOog9WxYt28jH0Qgc'
    b'/05J22py/Hwg5V2z0vlKLxpwv+G9lUb5NPPr65pDbMuoR5GPYzZfU40tH4vkLSt2fbI0EtLl1edcB3RrJkOeKa9GBybMSXwpYPvK'
    b'pPZPD+MHa7jooK39vwaXW0GvW6IEXK+n86JvS7lbb1Nvp1LT86KvfOKmelcOvQc/Iyhc1u5S39/eV28eBc+dOLq47prs50qm6Ggr'
    b'HnG0InyOP89EugRdZ5bPbU6piQ0Xh0u1qqgJy2IB7iL5//5dVANu0FGAahJtPApr+R/G5GfADz/KWBR6xMmnvhvRVY8GOLIxwA1w'
    b'SyrDbVx2BGM3HTgGP9EHjUfDgG8Igi8J2OcHEnJL3dnWEQf40F6Rhb1317bevFAM/LU99AYyvj9DGC+XdQ8iFohEnWMLj5HEfO/0'
    b'+OGmvA3S2sTwKFjkcewTsrU19/Sn0I/5LQVwq0Pzv8NjKCr6/lZ9qHVnzq7Gp4UWn+o4cByjDws6vn/jtvugz5pLj3D4n6H0F6Fm'
    b'VBActx+32+WMF9llmBLCkCP1esmXoafvtcGvx8l3XWpvrNRHIavnv4p/gmUtCFxQQTUVP66cHhZbugeB3ecCjL+lPc6yIoehZzZY'
    b'aJY42twUrxYInD9/5K1wQkZUEDQlOR3SHIeA0TWuoDUVLYgiBvGGQ31JXw6Z+G5Zzmv4umAxcdMDhr4cJGl/dEQ7COgn7oN3TuN+'
    b'tRlvwunNt5TsFNyzNYhMtmwGdk59ZChKmVGYAkyQC9LwRftBgaAZkHiNlZ1/Ccc0f4KGlIXyc2XOopeEyzSWSZIa3u1ARh8RKiw4'
    b'GRyt4sah2AzUS3mackI8jGpAmEn/YKIocUkIe3ANTqBd72+F466dOdnsYrayOGs6aDdWzxsuSnmJrHbFSf7wtjXxve5wmbzvosOz'
    b'Do7MKjrEa9wo0MWn1k5FL80Cfz7yURCAxhpaHWtHvqA/N9y7qp4CG9Pzzq8KaeE26+jJ//o19tftEa1mCtaIxnAOWvS4VxmaSVqt'
    b'ONNzq2pyrwQ7Nyj760KayH8GPXFwEryUNCh3OR+jG61DInu1hTvBVsv2KkdGTOhUM7YuSYFI1DZjoFSG/CORUgzI6YtpRTxgxQ9P'
    b'hkE+Ut5+QHpACQ0tJbnmBpa4iiyQle1Ji4ZwTM4viW/PLvuSTy/kU8gvSou0mcRWrCE+jcQz9Y3msz/p/9sXsw7dArkxVAWFAb2a'
    b'dI3CnPhCVoAxyBI7BDlKeXSW487uZ8iD1rvpZbkMJWUS5GeROEgABWTPiKeZdjI/gYs6S4/1Xl/T8KjyJdvXoLPXAd0y9f87kWma'
    b'uRRUluyc9zcx+3E7OPcY7NzijeO0u5NWcbzslqu6Mb5HF208gNyPOJE9fMCwkGHvOvMuDXkYzVxOkbv5bJxhRTGVUnWlVONH2UCJ'
    b'H3kFidvlEg1mW+L6CrGYFb9WBEFf05Y2ZCJMWo/vtiNZuC7kysxfKfNRZ5FSZPE9rsOXHtpcvA78PkfyTerJYcrmJHuThXs2IYy+'
    b'3JTvtaqyHP7/8ITrtMP8i6OExN9GM+AIuSlrMBZ4eoMbmGCCkfB9o0AFIcSKHTKn/VD3WyG55iVnRwU5fPjXwwwAHq5zRSPcDn6v'
    b'3xylJArSceHmAkP99UBfP7zOyn/zD3Rx7dORbo+CsH827locDWVSCrwU/OhHR9vpxTQPWLI8ilh39KG9FyAMOA1JZmbds0yCReaw'
    b'R7mEoKH71yorxcPVBICYvESscMM3arv5c+s++ICND35dFn5kBsqc6FeHEwa8zuJdjQjEfozXbl2hGNX+N43umkwT9aiyFiqE+eTo'
    b'UroFhxmVveoGb4Q4DRblDSqDnSaDhP+WiFsDJswHg/2Bssltd2gq2h0iW0W2wxU2bsLqq8XJDOL4Ia0zTjzEpELmInQzAhtcQ20M'
    b'C8/I5manz7VgLHaAgCKK9FrzC08XtUyIWZJDIePo+sUh8j+zr8Wo+hxlEN2q9eoG4inWq8far69jLyDJ0Adk4Cblm1UrhiUNIQC3'
    b'KlKg8KZ6Z280n/qPIhn5lyYCQI4C4wulRz5ChwRf2bhG8iMX2f3TvxWotEPVOFkP87BhD3SzGcz/UPi3ViE1ZQCF6GV1LPqAqrfi'
    b'z9+Xrsi/gHxbAY2zwHHrG2rKM2ZrKbHOE00yyOUUwqiF6cWoCpIt48GuxlPyLz52qP8sAqL6yPqwO1QCO6meA+LfF7Idb4OLD+zV'
    b'p9asKsZ3K2DR4d4GDuub43+omFUx4DtGMxHyW3yyLEVPBqhorN+4y32aKRTBljxHCpOQ5T0o4zHwwgfsInJY4QOEQ+IeIFEUAYYv'
    b'7vBB/VMgFYKdlq/Y/J8sfld1zmp26n2tT9FOjqGDrp8sXZXwzVHEiyH0b9Z2E4qpn8oYUKFfCvsviCMslEwSL2HKLrWCFk4RES7r'
    b'1DafiOc/kXlH92m24TpDPAnOkfYsWYeVry89F+ZWr2djxOuIErBWtzW/5gtlttprty/Ik+UHTLWfWWaHWd59//8tCoPTz4cG3+e4'
    b'UorCEIhF3BF33nsCWA1VbYm86vxxpdnz1rIZpEqf7sYfa1vURfMxcxpSEhLyHugxesEpjlSjkEkWul79/s9sSwkchymg3uZyREi+'
    b'G6UzNTjaLvqlRm6E9yPEzE33ODri0BN3LicRH6DNZGqLvmPGB9zvK9DU+akHNCD5XwXKkC7HnLleDOg9I5pC9Dqgezx3FfesvRI7'
    b'ATSgOxEFAd88Wso4j7U0WE+pxxo/afrLy5xpNw4EPLLzlG1KMFliSdqeXGZwFv2G9vz/H7cr4Fdv4/sKaLujM1DHVd3VdqucCYgQ'
    b'2/t5XumAFrItIXZQoiKnF7DyUQEJ88jRSDcpa/a4vBLACz5mbRoeBDI7LfGIiNKwgvJfhUj4r+J+Ws8XRh1Rgmiy+mr2iQmNcEbh'
    b'yrWPSvW//dBwVVqyQ5Kbg7LOK6WniQjXpEu14xCexPeXevDgKgzNk4O2AOBnWXrnGdDI0/3XOSRtoGdgBwQJmWqTBCz8/O1POW7b'
    b'TJr0paBKHfExbJlqXoTiQlwRg37/qc5Hq1TAVzbiO78vV1B7k25/dMmjK8OwMPrsvLdR7IFW4GsKxvjQopMZfiSkPBNyWxkgXH3r'
    b'd3O4iGkxBr3+vPBNZmDP8OAqDKuU75Raqix6ti1N8qW0usFM9JzUsB239m9lObOyCsTcpUtWMsyKs2tPhMGJ/5VW9ffLDk2BDAds'
    b'L3CNJW2dwYBRJrholz0fLrlDN0KeEp1D4FnlAKbVuOT1zXXkwBcSPbrOJh6yT+v/RoZVP3uCrxGXbCMnVMmVzNKg/V/NQfuwHQBl'
    b'd1+5Q+nTX29PJxdX3OmbZPq7q3mso/Hz0RCOv3yZ+0psRNVwxmiCUuBQNU9KRTqYpRxJd7Hw6XPrdcKMyBgM8P/qDITiRrok5EXR'
    b'8f3s9U3xIMBHIobvTzAqfG+pgWT6su41aaSQp/4fOoPHtNFOnSrp3M3HffSZ63XX7L48vP/rP6hLgGR080VaUHCh4QHcnu8fsut6'
    b'Z9/k0hNaT+m9dhe7YvCDb6n5bwjKdRlS8i4amYc7YmBiTSjTkdT/+L7BTpZ0yA4hmbixgyfEu49Z0ovqLZALSDxTCajYql1DLKik'
    b'5/YtW/LUdBmmkhdL96IkZdFOOzrRk9snSmEHh/hl3JahIoGkTf1v3zOfZmNyVV/ngrkAr4W13au/y9ylP+ZA8keRzQ+tw8aXA9QF'
    b'RaejvlB8Pn4vtbunMyQn9keDSJPcPjfNCdYM3Sk48a7Lw+yMzM97Ezx5+DPsEptC0dB1vHppCXpo+iiWlPFuwPQBvJzrRwE9wZFx'
    b'sFM/QjrOn38G30XWsm49DvqbvKqGY4chDL30/VgECxr+p6+wIP88XphnUOZ6jn++OX1oefDfD5+4V/ZnwFFHESS/63yl9nu7sJGx'
    b'0/MP8RZ0Vim+luqOY1SZw8g9QrMeoNpN4UHKyhZw/kZjrhHX2pH+rmCy3UymyII2W4WgARguz/Tq2BQ1HjN7cDpqhNfcCnQ3B7d5'
    b'nMSUlDg/bzynvE8W+Ke8E3BHs7GkGyr/51/cQuVMXjdShelVuzVW4PNOfsfBwKDlgOdvnXpVIW+1gOUZTImX2NxZ64f1TpOvOupE'
    b'iWp7vzm013lMJcP0r8WYOLp8FXC5qO2/zwFVCxYpaTFo+I0G5baZ73teBlkobRAtiqJxAHA1C/WdBOO/Abns0HWGcKLZ+Nc49xBh'
    b'7gsMCSgSM1nBvCOG4VAzxBqHxH/JRGzDDUe9sN6dhHFEOr4SlA8FZV+kWvNruqjXxd0GJKDMl8oWEh5XbHnm759r37ywATEfncdk'
    b'VoSMB2i2B+zgFPwO/p5qZWGljkazvtJn2jEza1zE6Wr++27b7zKjhpTtjtd607YfngsnueVZY1Ovy95zn1GLAvOLgYTv8mIAQ6jT'
    b's4S+WJPZ6krRByviP5L9x3QECJLmG48ShNDDQQt3Bc2tNOyfsnbgs4vnQaT37Sc4k4JrI9EG2uOOFCmq0G/ojAXEb9eL2y83Dej6'
    b'ylF2bfbpShqjP7BAt/hYUkBMqH4wpubuSzk0EiwqFloyR2fqhU9/qWDf0GTjRUvkAHluBQKeWQC2IycL7dNarL8fOQFraD68jEKE'
    b'uFTb5xUajAPv4dNeG/SPLib+T9LyCEl7pZRERg6N8xIA3u9QwUj3q7L89PlduhomNOqPvvlro67FGpOcabpjKyxxhiGggplQQ6/B'
    b'XN0655bY06ysqe5L5ZM34xSzURSix0ybLD6gEYFDAx9ARimy4ohe4OikB1Xr+72RubHffzTVhumwSFAlejIEpc7pWapBEhT3pIUY'
    b'4J0/ur0R6b6A7ry4R1RAOshg0ctB3B+t82Foi/8dNGAH6AdUQ4NromvbJ9kZTOESFusV6uybHufNc8/ZSWbJmVrJbvuTAWQVhheE'
    b'WXl3qz3Q+WJ6Z/sz2AFBNx9xvuq/4RfRJxM0oHpzxe6paJg3q9/ri6Js/LLo1s+8L6yyf4rx4mpq0IlC3TvqIKcrCFcRU7zsRh9L'
    b'0BCSxvOfnHsAc4n1GXHcbP3KNdxclGS37ufizx2+uzlrjiXoEz+BHdN5N/jSCBhx29EglWQgO1de2ANzRCke3qFN+yqVmnYSwZYr'
    b'uZVHCVvlB2P0/zuR4QO2tgNfqgi7XVmng389DaM+4sDBZ9fN6hUoD5PdCZNB2mqyW6+K8lGDFE4GVzzPwSlqkDpJtXTtxMINybVh'
    b'GACM6RXUh8kTMn7Yl+N/Bp8ZmIE07n6u3ahCLY4mAlWsBHwKkKRIfNd50qx3tCyF2684tbd7IXdo4yrslgbW1pUfZAU/dEJKzPdj'
    b'c4xUWI3+LYak/w8rVBCiK8dvZKbBNFra9RQb6LymDjdMQLBOXLOESTIqm/2DQdhenuotonbIEn4F0rynCv4F5WiMePHsfPRVfrnQ'
    b'2MQRH1vJLqFD2f+VEH1dvwEh3O6Cbx3CWfSb8aitG/w9zOdE/oh5hQIB9bkMRQ/bLxRFePygfU1HWy7MvJayYEJ+RpmEz0UOqXmT'
    b'xJU34X+/DR5ED2rpq9sxks+Mst3OVljToG3N0UKcKxWuhaRBa+MecxodtoUOscDw7YVkpKalyPOdPC15xZjxaP0fULCdbXeOBbgA'
    b'hL5XM8VklYW5kuH1Ga7Oss6hChqPSzwbEyARC2rgZimT5N7Zp/GuOBbYHuuvoctvejb92MwVnj2T3SEhD6uVwcayVhWhhxTvx3ls'
    b'LL6ekefOBZQyT4dDsSTh5Z8ifciFdV2OidGa3wkGDfmJZ8e4pOi/40qiLLKQReV7Wv2554GDg6PAilOxN66NBqh3g/RcoDUxe8oL'
    b'qGebmWtwRxaP2VN2xMt39ZvgHdGcAO0YyhIe0/b+/vrRvCyAv/8UTQ27PWd+6Ma3fOflob+5xVN9uvuEYlEkivMqcdOITJ2zP/UC'
    b'Ss6/i1fsncDlghdxLwWPQTHzRC8OzToLaAeQpfWapfVqINhwt68+J+3fzsqFxHWXePFMHNSX18YBHJSXVhBImGtXf/cJ3PXbYclX'
    b'z7xn50yKV7YyoxC14y8u5jvNLWE0D/wcGTmAJRfJ4zEKmVq3N8HDOZ/FsqT79bsDEhMEhJ/oR51ZMQASILfPJGtlAYmf3n+oNkdS'
    b'PCFhMt7+q28A5r27HCKUxzCmWixKYLrmXhXa5FvP/6pX0baiSuRITYD67dqj46ERAPDXBk3jy3UsrfgBH2IBqLoTPbm73duat2J8'
    b'Y0eTFxVNn9TtsyJHz3LhtZYUFEcsEkFBNHRbOIObxN1DVau0AIzIkIeTxi8EuPp6E5gg31ysagbvPIdnpdfGuOjy929qadmjzxGN'
    b'2sDRZFs2wl83v/waSYTYDHMmWkHTF4ejaumpWikQhJg218eIOM1S9FSKaK8DOqFFhVYrKyVsQs6yrtLqJ47lXabXzDjxfn+/4Kmn'
    b'QCty8Ur+TyZ++sM1/a5XoGkJBlTzAyfC2SUY7XYlvuR58s83GaraYaM7n/wGV6E/F9gS2iQBiR2fsQSIiHZRBMSbfYHn+/XDbdd0'
    b'TLdo73DFjTOfQ80nDQof0qja/jMU5GcjbmXcLz5rdU3XbTNXZMX6zAHEsGtXx8PRUyjajTj78jjrJdX6+5LA4EeEy96NHVgnl9Qf'
    b'/Xkg7Swu3oIw3SJtwIX1V7y3wpwf/1Rxy2uwSp8QKuLSSVlhaocVdqn2NsLnr5WprXjLnWT3MUwirjZc3qNzhIY4OYewHPbtkCNa'
    b'VSWdS3j5bo6zGEwGD4hypucZqTzqHEo3CTxChz3zG9i8izd8tDB4jloj+lDIDFUSmQI5YGRljeSQf1Iklk/zagUtqVGw0FhK5fH2'
    b'DGazxzTNCqC9UBRx3PxKU3+0dDfBInti5cbMJcbwwEIjr2+rjYTj2/R8kl79nW1dSHPdIMe3wQ65rK/bQe1Fld+lJZV8eI/+iit7'
    b'xU5riW0WLiqCKbhwybO8PoCpJMvZ+aC1n+MVFYBk0ijjhvDpHN8LmoGt06+Bu/MBwBWqionZ3rvXbWbxj0dkAT2iyHIxLLW/YgLk'
    b'YOkPx0Vih9bhC91J+hrXii3QsClMwsb1CeYOs92J4DD+ghufYvDH19ct2/3eb2X+vBfWo9cRzdGK2gKKe7Z0Xiv8XwSdYdsB5nWu'
    b'938LADGy7TXysuFqmz+DoJHghDi/BFFb5ILTGuo5cGNDA2QzhkxX+CgtT/JV2O8aGRwRCk6pm6LGBET7RaLUAHM4DjXHBgyOjM+K'
    b'q/3JOp4Y6O3LhkZGBHH1sXbpqp4Ro+aWemOoDbSBU2wMYWMHELcRga9UfWqfhoxIpUlaP79zcQ7hbGVvmvkR2zu+W9rNXIT6P0mG'
    b'r64N0HNoifOnqd5PHjHZGyf9TqVwgw1iAMIKI9arfcEvN3Mxu0SaE7JlIb1LacbO7o+i5r2aqTdhqwOD9UNWWXmhwedVkyzg2GWc'
    b'+W43v/8npyNY3ErOTHS4dI59t3OV3WG+pC6GGbPPM7roztJNsD7jaZ/qCSq3UeWpJzlN7Z0xxppeMLbZ5/EE68maO47YunXrt7dt'
    b'2/aM6Y/efPM/dDVMJby59T98mXLvvvvuj0Q/Mf1A9M+dpW9QR+m+HnZyJfAMKvMvVMcPRW/4+C9//OMf/46zTCyk4b9dmrqc4d9A'
    b'mxYRg/KiPSvhqz3qjCvFmkxQmWJ3/tR5z8kMYFmN8Y0cRoXy6cqQgFhZUoV2zhAOhvKwXdgVT3tudPLE4c0337xNTAMz/90777zz'
    b'+TvvbCHGwEdirEq+IDCu8v+Ssuw2vWnTpiB+b9sWgU1+WrWuMhA6KruZOqib+Af6/wvu11k6Qnn/QHRSFPeSiP+iX4n+pbNOHDy0'
    b'huG7brPP0JuhNG29ZK/bVFVDRxD1M/wfBtgFnKFAMoTc0MNXXmOOVNOLwCPsOnWo7NZ2L0F5COQZKphnPeoJlzViEON+U4xyoMSA'
    b'iYl+XYWppXU8obx/R5lp4fIOZf9OdBNBAyEs9F+MXV0j0bUfVpmT3JPrTPdVSUAo3x+8u23r33Lt6fuIOv6Bevjvuvg/kUJC7XWL'
    b'mf09J3WFh/E7zFv7q2gByoejVcRuQUiIRwgyU/+6i6oQg2ONjSg1vqHKUXJV9hnKWThomDHzBahuNv6Nl2S1i7EZOwHxm8UtEzPU'
    b'gDlEf5OYG+aBLCi6ahDf37XrDuX7hQVAonc8VIHB9yShAVMq/U9dtC1cJ4FdrrW5r64CwhrRwSQc9BtBwNDin4v+nega9VpI/ApN'
    b'xUUnBmqn+2i/dIhOqgzxxuPikUpb4+k6m6zNY3eoFGR62Ijt9tyro85U3ohDAoX1GThDzVw8Mm1zwGfigiXvdeaLGX7oN0Ljosdz'
    b'c6Y+1Qkxxg9gEpjOjPc/RDdFlQWEhUAMS8xsf1VmXg8RzlCfz/+skxbBOeXZle7J9xHaiCj97yogdF/YHP4B4eAy7/hUQP9/SPq0'
    b'4HqnkuAaN6id7qYdizcqzcIpP/aIXr0msT3ExIGOUCX3g6EDCaebKU+pHK7i6WUhoIdq1ByURog7rL3JaHlU12gYTigN4bFJNBEa'
    b'hJgE7eF/uPdnPL5CdLLEVF0FhPL8KxF5U5nNPlVAabsQDj3U+cPSEOCvRH8s+lXpvroKCOX5EeVhfv3+B4ZBPhVAw1G6BFtxnZ/6'
    b'1MRA7Xel2zK+P133llGeDaJzKtfDkL1h5gK36jnXHhLQIvaUb07Uc8+O/UHlcJi6bK2BmBGvdYoLofNoE+wd0HXLsVGHGAOhcFBM'
    b'+03/95i/mpFS55cpH3kT8/57nyqgtBAQiVlVpussBPWIdr+5/T/+L5B+/01VAeHhxc+mr1k8RzxfgjWb0yUBcXoShhlibnwcWJG5'
    b'xJrvSQ+TmYVrKySc97Q15Ert2tp4eaiP7WFWQzZ2hKQVMxosJU1aRE9BKVz+MELG5feJOkpahjLKcw6XVb2Q4a5SmyUkZhPzfVGM'
    b'0pOAUJ5mDeIXPhUwc5+erjMExP9s7s1boSwAVOZ/FfUgIGKY8ksY3/nP/OQnP/knPh1wnl+UnvVvuj3rqEPtEmPhebtGx1IEtVF8'
    b'edIUJiEVpQW3tLutdWdLnq6bSFGH8u0130QHzQponx4d6MYKvwiPg1b7VFdQ1r7pqGBoH21dqpGwjOW4jl/2YV1veGvc5wBm5p4E'
    b'RFlV1zHRj7Zv3/57kH5vTulJQKjOP3LxSlCZngQE/g3K81FJQJz84ebdv+3TAQuIo9PPGvf1a57Fp8cO1gCOWgtu2CnOQiJFkIKI'
    b'2bqSDlKEwZ+hxae26a1ysY5wR8lU6C0LiSOVhvizDd0YtoOLFg4QEXorWV9hcOXfpJfVcVGW8mCIOWr1i5eyfhJD0/UjIIDy7Zqe'
    b'LQhGS/QRRD0pfbYEhAXTR+RNAoJn8+lAKwEh+gOfHjcw3N7i9nlBDDsj4pOY/ytq51t1/jqCwsKAvWE+pRydrM7v6mHF5nHKmO8+'
    b'VtnR3SbBe2Bwo5/6Qbf61MBQnRgmk30C9avZfRStYyIWcw0gIGDgg6IYz0MIDG/ock10dNrRKer8u157apXpbYgxbV/4Vek5ZtgX'
    b'GgWE8mzb+rd61gY7xZgA4bDajHqTnt3pAaX/i7Lqj9agfHSK2AuIxYrNjZXLK6tqAOT19dKKzb427Zk16CaL3YN949f1InqOwlsG'
    b'Elf1sMtQkrYYJQtmoX79Z0aDmBIQalrfIcJHAf0KCADDKi/elAwpfipiQ5fwh9DxByXm/mWvLs4q048N4jSCys/xK7QKnw6oHuwt'
    b'YYMgn373fF8jAgTEexpi0EbxQ1iTbAxoEvofDkzNgkP57/Sw5C5+O7krJBxY2Bgau3nto1Yay8hBN0pPH+vQPSY61u+YSC+B3bdO'
    b'eMxGDMvVqUH6BRGe6yZaBcKDj5OMQPoQj0UlY4hBBEQzygwMIybN4sfbtv2lkytD5XsSEEB5Dpae41qz1lKu0wLiKA5aPj0WmA5l'
    b'EMZCVP5NMKx7dDo2hsVHkk2i3/BxTUAYJZvfp+az4QSjrRt+Ufvd24dHl6iSwSXBEpVwWdf9YtlIpPCF0G8Cylz0OdbQs6fGMgkF'
    b'gs2ccDqu2WPpJ1GngEhQ+ZgGdX1Qz5ZulelHQLzhvLr2TEcoaztxzgLiRz41FqDXVztj1m0/GjRptEXRFdsiYuGUjmfp1KJQCUp7'
    b'Xue6+kaUgRaiMtgtUid8Jl17LKAXEgurSuoPoelmrGBrB+UlVHea8tzOMMOn0su/7pd/kiGGTwX0ogjUed5lx9LTsl8B4VmDP6aX'
    b'5jfjfcopzS7NRS99hmu4WGWoXD8CgkVacW2XOZOexUbM0Gr8nLhhj42BEs1YbWyH2yJhC4o2Toem/6fRat3Tb/GpAkpbBn/QqVVl'
    b'cPJRr4hydMAY68fPD0g3T3wHXkwYLHU8UDVohfLiasoGOg07W6tOvDaveRiBltIyxp7ObUeLUPmxDDDTr4BQnj8yk+EOfUZ0WvRr'
    b'emfqsnDAQaqSO3wzVLZnAQGUb3OaXfHz4C2KfeSX/C9pDw1u2CMOAr5stKbMPpozIj0pnT0197n90+OvT8NttU12205axpaq9gfa'
    b'tOtL06GVF4CNFHTjd4liCkbH8I3QS1zp0z1DdSA0Tlk4HGAY4lMzoOsc9Iuv7IsxSrCA+CWzD3a/vlZRQCxLZZopGHrb1r9VXf/K'
    b'2XuGe/xfU59nRk5WERC6NobIXaKW92ahEd6aLjLySDN2aAg67nXyDMQQZDrvp867D61Xx+MeChNAppLXo9r1k8obHpM6QhfFX5Vc'
    b'CUYSfqBYp5GGGlL9+7K06qW+4hdMPMy2sxS+JqrXDV2rCLbRr6F0LmDrPwFV6GWhd6pY9iUgWC7O7MVR0S9NaBJMff6gipDpBE9b'
    b'ptkR6Ac+VQnKz1qOgxZU13w8iF1ijAyTGAhXlZg0LVLsqK2qXWJruOyO66o7zrNVGVz5GFqcSh0upGs2aNhjCT3IBtsD0lCD5dr9'
    b'hKfba+1hnZNmQB+BmY2zlsw7nZx81XH/nojVn1WAkEnkpJEBGgXChqOTxgbu/ZOfzxt0XPr/sTuvHV3WDjGjkTQH4qc87lNdUQoE'
    b'k4YW+1q5ao8d9CB36UVghOGhkht2z1v7q8xhS9+WTI5monNpCIIRJ3pLp5+xX/z+yJyR0SfUhrAr7BdtdxJpZcP5bgmLtsNfnWeo'
    b'zKxb5Zk9ax/hTi3iGpVWhY4N9IBYdGMxlwVEzw5UqmOrJS9M3uAxqTQ+0EULgQ8RCk7H/fssEtfX7WnD4YyMlohQBTPCFDDzdpU2'
    b'qrZ6sJ0BvVeoThZ+IRBov6O7GGtQ6MGSG+onVpXo5buuVktQGYYJV0WU3YNUlZBZzsegXktvokzFVJOOLAU/VRIOl5LgyMgYBtQW'
    b'mWVLQY6OSmseyICoOhbRvs0vySGqGDpPFOxAdcBDjU983FN16hN4vBf7FVIeoWCt4bpe5EalJUcV1MDjHm6kBWSHy1Jf+bFXvDhO'
    b'xsuM2QW2MrWTJ9XucEyqNNOgvExfpi36Tz/66KN9ryvRtd8wnyThcLouzWQkYaY864ftyx6hD8CyWAJxsJRWTP/Q+rJmwAvkXBqO'
    b'iHaiRehYTHnqd2gXItJfdHJGRgG1CzoZ2ldaYcmiqkrOfsq3lPxug0SGqmyMTFA5AjWXZwCvqe0/6tOTC0vj8oPfIM2nK8M9f7Mt'
    b'AgPQAUvvo969i2EHY7cw6uh4tz7YQefBT2N855Ezhga1jS3uyDaLdniW4miagdNv/Hxg4paBkZROJ3QsaRKdDJfNUP4InSCibNgd'
    b'RD0tVxhr6GHXIRzEqGmtBi9jIKusyvPBDvNBLO0RFkhyrnG8nMeSHQ2isg0kY/5A7YJFV/T8J5xEGustaEvJxvW6qGOkap2nDRJf'
    b'dU2PXsTJwTBNaWJ3mIhQBpVge0SKhp2MluxR2Nf4Cums8hE5WMcz+rCxKEa/16XhRbpmyiOaIZDQJiS4Jio6VUbvoK24k0Gtj01v'
    b'9X+l/mMLCOc7/ccgydRjR+2gbPfqBrfR3eaH5Gtxol++GGvoBTDGS55hyWjJtns9OVGpTOx5aFWuJBziZWOnYEoVu8UOGy3PimYI'
    b'B+XBAYZANAx5RiYicMbcQG1ghTuTD9WmXtKROCTMohUrhPWbHa9mxHjoF6qHUIpcM63S7GmR48SB3tovgZeRNufdoFOV1SlrD4dE'
    b'F/SCiy3O9YJxkCKGBAIBwUPdF5o1BASS0teJcM1OQWl2+HTGhEMd05fRHP23gNoAHQ/2h9Qu0Rbwftyl4yq1tSf0+2WfK5ym+oXq'
    b'Cg1FlIz3XKvjNn3zAnoRDdZav5yeDDLKz7itYX0GL9zMHlv76YgAabACKw1D0n77UBDyC4HSkwtsxvjCnQi7tbXUKgGCQOeSofsq'
    b'bQpN1O2U9gJTswHUdtE6tZ2eY0LqGhjuqYs6k4CYP0bJbrD0jBfjlwOTvuzTvWN6U54DaAQWDleahYPqZ9+CCx52YEhKC3CONI8b'
    b'6WHQVPw3Y9yh9uE2d8lDU9pHW89enUeTYD9YfCIeE63QbwLPIlxIT8Z2OpmeYjOoLLYMylEeIcRxxqZH8x56KRvMoOklXUWy+nRP'
    b'cM9wyRoEAUGLALf6jXcasSpCIOkajPtQJ/c4f8NaD/3H1RWjJk5e4xO1J6Ml3DaYkUjDycNK67jFvvLgd/MxZZ0UUBoaKMx9GOGh'
    b'9tSTgZv8KsvSgGj37szorEZn05tRgY2KRZw9EcfLnSR7O6jcUxY2eFgWKp/+M798xNfA9hHSngai34wxZ4TuUtpu9zLMgWctYozB'
    b't9V3PG2tEYPjqiqzDMr3mm1Ye6amvrvQyaS/TrraaD+b8uI0SHuj3rTSGffs3Am1AwyolxRDA16ajxf1AXoKQKsySUsotAH9xxId'
    b'Oxu550A9DEmt407bIRqWkrsM6VdE89eaPMZwx3N/6v31e72/P3FFGvxg9P/uVv4Kyo937lmEgdrEQf0mXmramp+ZuJ6YWmXoqE6n'
    b'do5wUL1Mqw4Ur2NeQC8JgyOSNF5ev0IiwR93i4h6INxnL7tHIEz+iyIEAD1K8YF0fWJbfuh8YxmZar5DTEfwoAM6opGeowNyHMkj'
    b'dBRK3+WsGApZ58NQsqXrvfLGrlh0JJTlCFOLOm721Ay3x+MWUql9tzWSZrSAXaQLbzK/xAt8JGepDASLyhJQFKcXIvAs0DF8HvyR'
    b'PvZ1fjO1OW3kfI95cF2THqPzmLCil1zG7EHfDSPkTQ8n6ADwYwiNwWP/CD+g49qHH37wXX5baLTd7El571bbWS7CbrVM7aYnzcHt'
    b'+qjbc7I5YIPoaAPJaAH34MmRqtAk+hESlGkup7owPiZ7BM5Rha1DedPQAq2i49DC94nRi+FM1/iMGcMH31rf4wbfVr/xW1jaLMSV'
    b'tkYUs2ZuW0wzrhcNZasE1RtrM5rac1+dXoYB8+kFpmhUyXCJkKjFT0F1rbLt4YjUz/DgNMOft3bRdS6a3sQbDx+qYvDKqB8MHcoC'
    b'QN9ip70g97b7Jh5qHEgahtrU0Pa0VP1hc0jt2McZfjkZfSAJCUvcJHlxTGnem7Mn0Kio1zaGaWOmGpnSdnnBV9ehhc6jhaR4EzPv'
    b'Jw89hg59p5f17gk+FO/fRsnjfFedmxGKvgy1JaY8GX4wtT4jlKHOPyImLrxz+4HqJQ5lIRzcfs/r3rLmUBeSkGgy7LTci6AqCNtl'
    b'4cD6i1iyS5p+k9awCUo7oD24BzrQ3FPp3jCQYQQdv01NxgiElPc09D4nsV9FCH59n65+NMq70sx7Wb+nDY4S7Cq7XGkMOz7sd7s8'
    b'1cdQ53wSDj6y63e2OdQNhIRebmHgEXHEz6GvvTZsqGI35Tf4bwNSiv23JjJ1gPIkJ5lbqqNRPVUDU3rEpdC5jSTREynt/ir7SGTM'
    b'hN4dcTyeph04KaB0vgPf7ePU2+v3fgvuthHQE6xxpMV++1UHu27jrJT2vDjUj4DQveKpS5hD6kidGtvvZc1hWNALZgr0sCVx8llH'
    b'WKzvR52nPtX1ZY9Hi+Xioq6ebGpIb6WhSPO1de4J3xtenEtcP2owAiX7U/QBvbfkv3BKzNbs0bjJ3y62t9NxlQUEq3m7fkvliQAt'
    b'/mZXXRbtYa2oa/lm6Psn7YN6kubA989TmcMGDK0XTdjwYnEXJEbdxTln6wlqeMxNH0lDGNffdnMezonwxEQ4Ndge3CMdoMEiREij'
    b'5xOlVYENQw79J4hNy6hE8xV6H0wnsoBpp46xOQzvUP9v+RvhF1MMHxAYSmMTZwTyYrUDtE1sC+SdYVtoBdWHH0TSGo7qej339P72'
    b'zISkb52mMnHKy05Qs4BYBq6PyBLtLUk48CGswjHmb8vYnYBwgaFV/oZ7I+IAvNxqIxTyOU872wNChsYa96Ljbhq277Whweo/fv6n'
    b'Va4nh5tJg94B2uFT+CToeJZ35dmh49bQbuM339lMR5yPYmcp/d/jGakYHuq4xZoA2x60DLhCutpS4T6vvDt0/bd17FlroP3oG+5q'
    b'0SaJizqWu8yPPfTimctmDQUfIqlyfQUJTaCsKAUcvdmsztpWcYlGoHzNU2NsyxZTZwgREpyfPRRTwy4Hz0W1pee7nsa5qhMHH4TG'
    b'fFBHQ+C7540AsdYQ4juKdojQ0MJuQy9v5kN9Dz8HHSN+iN4bBkE0OrwSF8H8On5oIXGgWUhY62hehNdXWDfXlXwcyquSt3TaaStj'
    b'FqCPwKY5ly2tyzMcfW8UTINRHZumNYpGDYFG6kas8e1M7cENI2wPTlvptCs+borMgn6vca8XXpw0Jv0+g5pLXfq9ePoexCR92FhG'
    b'FWZehCAUvbWO7/ldYDh+tpmhgc6hZSAACAewUcdzLrPb59jUmf+hpekYsUac5zjfjrr1e60o7V9BbNK+e3jVyVDogoVD8tVB6Hc1'
    b'dGfMEvSRcKeOHbRKH4neZEepd6gFqnMLDU4NLWY/EhAWSjvoHoteLdL0m/EnWg69IQ1nD+cQBsp/wkIj7Bj6/YD/s5BokYTdI27w'
    b'bPI64zkc2XtkgfpeYsgN+k7LeSd6FmwEeKkWGpoZjWc9EoXbQOdf94zDFtdzyv8PqY63/P6O6dop+nSstSEP3w1GRjBYaBAIpj9N'
    b'bXqmikhkLAOnrqTB9hwTImMWoI+yBAbVkY+EcEhjQHqOvhZ6tYKusauVgNA1XvH1MF6G7UFpTJl9iiDQb9Z/ICCOck5pBAohPz1Y'
    b'6kXXuFfbzX8Ehn5Thl6zoZfz0IU4BAdhFCfPKhAAura0rZnein7ekzAs78tMTIyO0Az0+wDpvDf/T9oBWuC0n8A0Ey7lGvFf4FmV'
    b'Viyuszayz50D6byvj0WF8RghpP8s2GMmgaHLUV13RbneXqDyGKn38WwWSKmtnSzuPWP0oA9E4JdN/mhQIdXVIGoJRKu61rlXx1X2'
    b'GQ8L2Jcxbe1eqJb6vcGMQdwAlrIzdj7tc1tshJueq59mBnY+R/hENC39xwsPp62LzXPxSlvjumnwbVVkmEP1PS96Sfdbi2uv6mJG'
    b'AV8BhBtMdxhh5tNJsF2ysMPrldkIhkosk07CcLXvv9hKDgOln38r96xzrHHBGNmwtb7StpftPHwDGzeDYc2soamVoTTaB++q7xDy'
    b'fHPVkbTVT0ptjSjt8y/69DhCHys287VwKKac+IjNjNYrVMdiNd4THkpQJ046nyZjWDJK6Xe5R0yxCFA/SaMHYhhBbxcqruokgAjn'
    b'sZ+ksP0YMUm7VL5v95rnzQgt1VmGH6qHcfo1GrOFGsOvfeW6EFzOB8Oz4jERzNkwhQvEICuU/qmFIT01dAvGiQzTgm6fhQOGu5ba'
    b'ja75HX8XDIUxzasjgpZ3GsPE9I6VlxWWBVPTSyud6/LuC+Go36+Jrpt5r5PPpwYG2obq3CAqjOJ+/wjwNa20qIwRhhosnosxLZYE'
    b'hAUGDDrQGJFGrzrwlUhLhlO043JjxUDGOcbUYYXXb5jhAu7BLndAybbkx/Jh0oo9RPU7eQl+VGZq/U/GTY2hWzdMnVuPUPB1cBjC'
    b'FnIDptO9HmwSZBGbk/yJ3Ls3bItowZRCpG3RO37U7xnGjmfXEeGHkRZGnyFgEsgvQkjeRFiQhrAirfSd1nOO9ChUgs6l2aJiqhMo'
    b'nff+Ec+gYy2GQl0DGxfvsFVbavuMGSMON7hNIoxhfNBkwOS4swZt4l414CdVd8NUKNC5CLWvxlUMbZTGVB5aw3kRDFT4ROh3suIX'
    b'TMn96T8CotAg9Jv9RAjfT96WjROm0rmIFK5jsSJV6dg9rtC40xby+g+jMkzBVrJS9JLXpKCFNRjwLAyok+hKLcPv6VzSAhCGbYc+'
    b'QOd3m5GLe2SoEO9BQtRJLaF7eYZvqvtl3UXDvfg+uf+O1+8Glb9LdYVvjAUCz5WExO5B20/GiEAfk16l2DQY8u8zwSg1TyGq3uTf'
    b'0DA0UGPG2zP5QxS2Ax3xpkQQ3FSDLOwEnBfBaDB1qOr6vdbq+wwnrQRdZ2PKo78N423OWXUPQ6jqRXWmJ//7brMiyoNNBOGKXaGl'
    b'9V/pz/n5jictpR10LystINJCK9KeTVpPp/IIBeWNRVlJ2NUJfQeMrK20hkvct7NlTArcGzPvHr2AKGkT/N/TSgvoF2pAGPGouzDA'
    b'Af3fwPjYY+RYNwD0m16XNLZxK3YWM/NiBAxbhSgECQ1W12jpCgxTKc8pX2OGmzE9r8ufIACr60RAEFmro1U/3Y81nZOq4yWGHT4d'
    b'4NnNUF01CL1zbAk8W2FL4ChCeCLECxuC/qM5oRUUa1n0LNhDiA/S96reZvg6zHgkrSHZsCAiYNfWTjJGEPrINDL8Cmb0DCLmtQdS'
    b'SwE9MZqA6m1eebjGPWbD5jz6v8G9esN+CPpP8F2CmSYB8ZrL0/u3tMRbEGI4w0g3ozGbKTHwxTBBxyQgML6J3+//CnUgDFykAR5+'
    b'hDu63x/Dpc3pWfXcqPdc/0o3ZlIeZhUiapjKFVPRSttiDQg7xzN6B9h3kmPTXmdLwnDg7wX8zVhkhXAq2oaegSM2lWIGJmPCoQ+N'
    b'8Q9t4qaFQ9Iqomd1j9T3VFg7qN6X6X3N9Gm6LwkBmKQ5fgGu2zjzMOePloFRjPB4bYOYqGEzxQizw7gzdi9XWXwzOI/HZhIQsfZB'
    b'R8rAIAjLttsP6hz3wizHVQSWhVvslu46I5y7nuslF2kLbA5pKthJUb/vJ3rvkjBCm6p9xyndJ7aZQ74GVLY17Ncxb+g8H6GGwSrL'
    b'YE43hhh2KA2D3UEajrPWAtUNMzIVV8yi6BppDQFq9gyGVhoL0HAA2t88NGkF1ZfcvU+1GsMjhDivfIzf70RTUF4ED2W4DtOqaCwz'
    b'/AiagdagfGyDf83DjvWk67jdvf3+yNgByvOin6s8e1MMM0SndM9v+T3V2oOrPmwqdBRoW9xDrKPwb2I3vJynL+c5zCA08ktJm1DD'
    b'SA5WqMo0oKHFcFDd9MYwZoO9IkHpu83wMAvM29E12IxE3tAQnFxA55NhMJjXz8/K1b/38APtiqnKyqq78q63gAg3aTE004Lcw6et'
    b'DIhK1zi/EAYMnXAg410Xz6b7wY7zVKtnGBSql2fEpyG+eXq/FgzXpdW8nWcoMhqghrFUjZKxbjGlRcPx7yuowvo/DFWTYQSGsRna'
    b'A1B6TAXSy9KTOpn0+xku6GfDUEjpMDcaQDHzUYbS97h3T719+CMgIHTsKy6FyoWRVXWcSDMh+r/TQ4/whNQ5Fp+RDwNgsasZWo7O'
    b'4SJ/VvkGiv/YDbrGvdwL10cYWDAkhye0R/bQyBGfMtpDjYRGjL9CMctBQ3Ijuoyg0HHWokLRoN2QUbljhajuhbUF2AkwdjYsOVca'
    b'hr/TFigNTkQuR2/NECqGT/odAkL0MQbKyNgZDQKJEHoqmxawFdG1lIbH6UHug3M8A4TQ8PO8FhUINqwurnu6OQFBmQSDqNAY0m/d'
    b'J3anl4Z1/YwJA+qvGs+LNBwakIVDg0Yh2qnzQ+9tdJ27dB12lS78I/Q/Fnp5qDDDKxQnI6v8TAGympIITfr54AkbBA8rW/Lu7ElA'
    b'UI/yblFdOFURu2Jvekc617DeRecQVsTswNDKtCdLudHSGDoU07nDggUiQ4lwu0+CwUcI2wszQ7UPYzLmAWg4atAvw1glQRGWdf+m'
    b'N96v88/OZiNDgIkZiW2wspVzk+4Jpj9a6q3pOVOkLDSRQgPS7yQgblYUEMupF0IIeRiBRrKxHdOTzvtRvlmYJvzuQt0LQX8QRAjy'
    b'Bo3BxDtYXVFjysjoDPU+hKNbrkaX4jekBpd8KBiO4HW3alSMW1bbt4tgfgQZBs4Doobhkf4jIJhB+bQKw1BehB3hkGgfgkHHOV+P'
    b'oHvgOfBx4b6ulzUGUfpmaAz4uuT4kBn1Qw0LlZlGiMocMx0tGiG99XYxDka5OXes0T3AOMwUtGQKtBHdK0url7XTAEYVvndmbRhG'
    b'hC8Hml36JqXvg4/GKlEtTlUZGR2hhoZzE2N7euRrHm6E/wQN0loFMwloFfRY6nXzfHpd0PtlIyXsH/iI4ETW8P79PfAWPaa0l5W/'
    b'r8AwGRkDQ0MPPBNRuVHTG3owfltY0IiJ/rRSadmXvw/o/RExjG32iFURQYMtCMJvhd/+zw5Zu0TS4LJQzhgRuAHTqzH8SJ550YBT'
    b'Y7bgwBZAz7daacSczBb0FsA/Qu/nPglgFmShqbETdgiCJIBLQgIfjpOidcozr7cPyBhxMI5XI2UakjgUGMWSITMadmrUbth4DzIM'
    b'QQN5zgbO2teAjAv0DmJ7PQkFfBYQtDEL4XdVvD/eJ0elobXtoIyOeSFVxniBsa8aLrEocNdGWIRh0w2+PB8PMROC8xNOWkRSepbe'
    b'sNV6ikkA6r/eBbYEjLlrRaEliCKkG+/I7ycMwCWhgBGY8HgYi1t6n2ZkjB1ozKIkLJiHT7ENC0bgCCNAPg8zECqOWZGV6llZ47Bk'
    b'7MbW03Eq2eMDe82yh6d3r2KYxRTsDYRBEgCJlJ4IwYng2Kt3gA2i41qUjIyxhxo5U4+4dDM9V6jSuCVzbMMoZWY5LmbBEeh1FkPp'
    b'N45B3xCTSWOZG+HBdbGn6B5wa35M98PUKV6U7AeCkAtvTVHDM5WfledPQy+VZ5VtDL1EWVPImJ9Q48e3goVXBCuBmZizvyIGCYNc'
    b'6lmVFo5Z/CatpIIjNLBloG3gzkzPzE5Tm0XrVC9Gvud0fEJlWK3JYi5WM6LR3I1zFMRvEcvRI83/IfItMePrtsK+Qn1sdrtG/zeK'
    b'EFYMjYjXwH3Epji+vwYbAs/V4hm4f4Zge3QeTenRbLzNyGgBMckiMc0DYhTUaXpQel8CuRRTeWWGaybOwXz0xhD5KCvCLwOPSrQV'
    b'ZlKoE6aEGPIQ/4BeGyGT0iF6fvLD9DAy9RRMzjUSsyt9xv2QBqX7QkDoP0KEDY0wMIZA0Lnsq5CR0SuYFWF2Q0z0mAgtA6FBbw0j'
    b'EwoNhi18LjoJj2YiXxVqVbZMKR/Xh5zGcAJhxH0i5NCOXtMzPKE890yq8TUjYyTAMEDCgNWKTyE41BO/ARPqSGwFhin00qnHh1lj'
    b'iCIKIZIESTp2opTfjI8GgAGVeqkfIcXQ4oiuvUv3QuwHtIJnRKz8HNoy7oyMjF4hZqR3RmVH8xBjPyKGfVLE1nvYDdaKcP/GQLqF'
    b'GYVOpDz4cxBxa63qQhC9pN8IpQjKy3X0f1H2WszIyMjIyMjIyABTU/8/bwsWV95z5JMAAAAASUVORK5CYIJQSwMEFAAAAAgAAAAh'
    b'XIjN9nAVCgAAlCAAAA4AAABldmFsdWF0aW9uLmNzc51aW2/rOA5+H2D+gzFFgXYn7vh+C85g9ncMzoNsyYm2vgS208sG+e9LSpZt'
    b'yU7a2ZceW5FEiiI/fqTPA3sj1ZkMvG3s9o11b5y9W5eadAfeZI7lWG50+rj++ssLe7P7I6sq65K3HWVd5p4+rL6tOLUevNRPA7aX'
    b'P9gdofzcZ65z+tjnpHg9dO25oVnFG0Y6+4A/s2Z4cj2HssPuwXXc0It2D07qlG5uhf4jPBPXddnzvmirtsseWFmGZblH/cqqfc+O'
    b'nFLWjFoV7bHtButCeX+qyGdWVuxjTyp+aGw+sLrPCpDGuv1/zv3Ay0+YD6/NkPUnUjA7Z8M7Y83+QE5CY8tDtXEP+72DMfyzPxFK'
    b'eXPI3AAmFBWpT09olp334r6973xY8bw86YNTuL7nKHvk7TC0tWavwHeDQNf/6FmXElSze/5flo1CEhDivkQhSPFA9vNVX5CPS0pS'
    b'8+ozeyPdk23XbdM+78X4O+OH45BFjrOv2ABGsPHQeBL7xQlCVmsq2LwpW8OOhiE2zIqG8+Fo4rrnA7gwpq4vj4uAJldTEujS/I5/'
    b'rMtoYLti5TA6jrSdHJgtB37mh2S1Fb7nhFqXUWJZFk7KxtOBBFb188EOHad7/GPDOWBkYLBXda6bPqt5U5OPJy8CFXYvcVh2z9Y4'
    b'5oiLgIFx15oMxXEn9gevbLuaNAWDyOGN/c7pcMycyW22PWa5DwTV7D4YIKSaAwWCjp96ZpHBSh6tIIT4iKIgSGM33w0dacCEHcyz'
    b'Iufxeb++Pco7VmB8Z/KUmtyjvzrC0d9wxFg4YuCjI/ro7hjN9lH6F/zwz/ytY/25GqbbYrQMILyVuUAW4I6zvxnQOekZyhe+JxVE'
    b'26JlMUJH578VFDDACfzbnGvW8SIbSH6uAJjgvTeO5en69kPXNoe1dYIQpIcvAchPnEn+aIww3DJGwmoVHUWcJ3D6gX3ApkdCAd8Q'
    b'dz2IfeuBBElclr6hSL5bvAhkrkh/XCvmoVnwzlBDQy3HuS53nC4jTVhUetdtAeOcyI3dhC7m2OeGD0v5bjiHP/Fzv4jGE7APuFPe'
    b'aHPhzgzDR5NxIuqzcP8OaGDnHSOv2StjJ5tU1bifGASbNSpp2UN7ysh5aJU/iQHPgyymzy/5oSAnDAxNGW+heJQnBTVdexSMJ+6n'
    b'TJkInxWLNbdFD8XjqZMpNUZ7wZTM3S8xQ8+h3pR7K3ZgDQBcxXvQdPisWNa0EAIqU0/RM8fNHZzr2ImR4cnbzeAGyPYs1I0QzBMd'
    b'zBdGycuCMkfXquJfp99x6+Vhr4st8un+BOSLC1Tw4LGijL8O3lEn2i7IAG+EY+VVW7zupdh0vo50TjSzwSVq9seON6+ZOijkcB2k'
    b'V2zGCQWbKULilCX4gsDpOGZBGVph+ChTNwa5ts0DKRJSBuJHXpMD038Nk6JkoUJs3vd6ohC3KPKmoY0dJEIbL/H9ILYwm6lnH5/9'
    b'MnSiVHsO55SkJbQbiVhSmA3WQ1Skw9VUGNIE3fKOf0xofp+gjd4xkqlkCgwppm4pW6R4DA3lDnJo5RJTeOKVq+DBZ11QPLmIdvrC'
    b'L0LX8J1Q57sPTu4GnmeokZ9h20a7RhHHowwTAPyFckg+NVoVFSFNzTDVgdQPN+X/jWFknwC8e0Z/DN2Z/dT8zgv9JKBzAJaYoTQc'
    b'DFVknCqMNxlaruM8qgPA2ooAbcnUw17eFCjRnoes5B+MfjumhZBhpFvimU6kEe0+knLMwy8J0gAP851IqcLVMnRffS/QoAMoLY68'
    b'okp/z3u8LqaA61oY9lB2DLwASib3kp6xSBJxkS9vwVXYOTMAXTTuq7iE8kqJUAZ/Niw+3YfDSElMTfuaYHV2c0Nn5Ryhyh6eyF7B'
    b'FFPkg/dGxN4PThQjy6cl3VKMIgIbsdvVEACJF6ZTuh4nzKlPnrH7fej+/NeER5jUF3u4FGrQXLEkTHUVyVllHELVKhjU9w+0CVA6'
    b'MuAFvR9hiuB1mI5FiXSDQc4qjUUbUgkRzlsmYzEWvFdjpayVDE9TYFAUhKYKEzuIZesyahHdr8OH1upwnlZLBOmLrDNikjrGW+jg'
    b'23K2GHneTUlhlVK3K3epJjd9VhlPgMkClKKSJozObv83JQOxRxP9KEnVs38DbtQ/LW3z5RaMkjgR0dgdfLvkktxO6LIenGFGcgjF'
    b'+GV5+HbcuWMp91fNoGp7mtmN6zn4k0WA3Ijh8VgxNhieL2tZpptsqbOAjnWNFogaLQGlhIjrlyLQn25LQThZC/GEEHHyCIUsjk4+'
    b'xqMHiTziNnBruO2PfHgDlBUmp49GHFyMpgRGtUQv04RGrGzF00VHyBWomrYWDF71w1gFlTWj9iv7/D4BvhG/SZFAMl8DyoasLMsZ'
    b'EDSG9ZgEr99+G8ltPJPb2KAjNILCzgzONNWJ1P+dyQ3YC7+d2qXY0UXGl0Vyx8IKC6hFLhdoZazeyuZu8mhSgL3WaDJI5JcZ/14G'
    b'c8NkYgRpnhbFPUaADZLbJe3CCG3PReemY1C+8Tc2lcUh9Zgv027oOaon6SIspdiHwPr7+Q/gf1p2ueldo8gvcmwBOZZoK0RZAtS7'
    b'WpmsBqCvJn1pARkt2moKTT0huY1McXo+UGbN01wnWmtG418XW33BsBaA9pLGymbfuaf9otOgYIXbXfsu7PHKm7kRmVColxMjhoX9'
    b'xPx7FWUq2+MkSXxG3UQ9OdEzOOKHahXxpmeDJQkckICUAG1YS+PflRbGQPaxsTg+3ZMWIaAQQ5rwW71tr1k0cG4aw7y63fa0Ke3X'
    b'bABM+UHZIGb8nOTSsPDumOFLOfybctIITqhI55FVJ60HFc7NBSOQvAgq8ehGfwXQI6eO1ryKRx8TIvpzDUIg3xTnrocFp5aL9CIx'
    b'DxK5YrTzElp9q/l9rykkas9oqo5Vj3Yp40/K3zb4drJUng7LDnkY3K5xaDC1IeVKOn+V2uIcrmvQLTmcRK6iIjca9tO3nWhUVHXa'
    b'UHmkKCrjr0Qm0UxzjE8MAmuui/b+9789SKtb2ptGJ/qBdMNerrJFA0NRH9XSB91RgpySuX/Y7rKdq/8olQF/z6Sxp/7sjVm+0UXV'
    b'5nmL3f4IlK9gL8/SPXqmWrdaTc6t2JGfzrbuA7AF7+PXX6zJGBsXMql+0RQKBRewNhpXayp3vdl30ppK4/EjESqp0WVahetWlwnS'
    b'7VaXaSV/o6m0KM++21tKVyBk0N5tsVu9JJUAwjIqi73RWYoDoky9uP4JbnHm6UcB04f+51yywJZm8BpLcNq4QqzGJauW4HzDt3pA'
    b'yeN1OUdRwo1SQhE1szxYcxC9r6PUWHzB3NpixNUNH14grgJFvMBlQ32GLylwDhi4qZJ1PcABPRdQUNStoJhNa8tfGFhWopr22Ws3'
    b'ffS4kIbX4n8MZJg4z10JfNJ68YLeYqRnNhQFFvbLr39BrVJ2pAZXmSdeyq6tLy1SwOEzwwbl0E6v7hUj+39QSwMEFAAAAAgAAAAh'
    b'XNjJ5i7uDgAAQSsAAA0AAABldmFsdWF0aW9uLmpzpVpfb9zGEX8v0O+wIeCCzFG0lCAvUmghcewkgCMHdtAX4VDwjnsSax55JXmS'
    b'VUeA6iqBEzuw3ca1DMiuDdiIWxioEju2g6R9yEfpo473HTqz//nnHAE1gui4O7MzOzM785slbdsh/gly6de/IsQa55TkRRb1C2sJ'
    b'B/ppkhekHxR0Lc0imhOfrOI4IatWLy3WLZdY01uPD3/cI4ff7ZTP962uK+cLerFg8599VX75cPrly8k315pU0TBYo0hW3n02+dfL'
    b'8pudVrJhlOdINfnn48nNGwQoJQlSdA1lQ5r3s2hURPAE6l7iK4S0oP2Chosg6OrD8v4+mTy/Mvn7F+XdXflr/6fJAxj+5t703jVS'
    b'XtmzhHAU3c5Y/u3m9C9XJOPnfy1/2DcZ19I0PJlmGQjW3IKnwd0QG8RBNswbjLdvCAXARv+ePH02efQTmVx+aXKCwCCO6wqT8uFN'
    b'YdfpLRj8YbfcfyxZRsAT5WAy4KqYo9y7Ur58gAywEshnq1TXra40WEDB929NDnYm13fLOzukvPdkuock5d09Uj44mN75enr9i8MX'
    b'99VO+/1xFvS3GONu+d0zU5YwjBCCDNvM2YNx0kcfExrTIU0KuwjWXNLPcxfjoIARR/qex0VU0CHEQ5j2x0jv9TMKYX1KcztLnDwa'
    b'EBvWcRiH14+DPF8JhhR4YdSk4WLIa75PxklIB1FCQ8GFsX9SzPtSoSXpnmKcJYyOjWxXtjOiWR9o4VDYG0E8pmoXgm1lPOzRzIvy'
    b'01ECS0iiZWIvzM+T1wl/9or0dHSRhvaCQzrEOmYRMO5/d762WiTm4+EwyKI/UjtLN/Oa1daydDxi5wiP++K8S3Br+JcdXPyB52Nx'
    b'flvsbpBmzDTAC8uRdEAqq3LTwZBXZONi3RivSASBSJPjvvDHBvzgCQc3wjKLA7/0HE8jOMkyhfQlO4ZsC6vsT7fTUTPb/Me2uV3w'
    b'IpxW3O/Z3u/hl8fMmdt8DcfLaDjuU9sGm7mJ45+Av53EnXeqrr3EyV253HaL1Yc0yMcZLF2M3MHIFZQu5oy6DwYJxq3QbI4Uo6XK'
    b'7MJ7NEkxtN8A9xcj8PeA/S+pKSX3rVMhiFbZbZC41YTFNJkD1VQmwt8yt4Cc41InV65sZBE2bwttHJelBanpstT0uBpaJCvBilpH'
    b'JwS+AlMFdg4r4arSFGLCEX5sMXI/XU+z4gwcTLtIiyBWZs5HcVScCXo0rtl6nQYhzXyZVCz+bLkW3Zjjq6nY4gxFVMTUoH8DaOG/'
    b'w4M75V3IfVf3p7f3ZD5TrIzJC0YjmoS24u0xVqYoWAyW2K/JipJBqkWNTK3mcE6R40Nj+XwUJEyCsXmXNKctXmmI1eFGmxNGczpc'
    b'JeWmOiso0wtC+CEKg9URnIyR2FbHSG5i6jjfbsdyLEdqz20u9We2cnFHtVPGydqOVlD01z8OEhqLcyvdXvP1CEm0PXPK2PlG2Bo1'
    b'86PAKFkznP2mMJiELocHWO4eoOc1StD45/oum721N7m8t1z3LSawD6Ii97nOHma7jvjNJivkkDnGcaFVCaMNrjifsLSt8LEZC0WW'
    b'JmvGVucSVlcs15DeEh1AnkNBBNxnHW+LhB6nYfqqJdXW2hfkKs6NoZyxg7OvI4HvlV4cxUESoHN8tZYUvWwgR4Lo8KuX8EzKg//w'
    b'82ciFauj2HlIIsBQ7hHc6CWrYzoBSRFmSfD02LOk9MWjS8fxeVipvP2k3N0nh0+/n1y/I9YU8Aaj5fDpbnn5YHrrPiI6Ut7+vLx7'
    b'zbMq9giSBA4NM0c9GTBTRWBYw2ZVYw6iNSg7mpE/i9MLkOhCmG4mKnz4bCN8YLgfjMRpwQNQM7N57hH1iV0efndw+PSnunvR8XlL'
    b'JLNxpQl78nJavFNAf9IbA/SxALUEc+tRGFLUAwAFrR2qmK6B3nrtccyX5uN6lxqzrPbj3I0xN3YRu+jOx0AqQG7HFI6sP78UvS3g'
    b'BfB1l6JOpwXRoOpah0jvjsBfqwOcJlzBCY9XFaZHbSqXzsAHzbctf4iNQ8nTImOUaWAinG34VOgVpoZabrM6xLxuaKVq5cswR6d6'
    b'mIlwh5SMWsi57bZwY9t1OZMkZDlbEoiE7PIM4upz4fKFagWD8ep6ISyF+0HAtxklEPreufffPB3D33Rc9NMhZWUyN3vhdJwUH1Hs'
    b'kSvdsERVwkK5V4y6Lu9bjcFBgoMGztLkbIZDLU0+arS3QyYaGxIm3vM8UyPVL3OchkdTdl8Wrq8QGs7IJo3NDBZg6PQC+y3xFyea'
    b'3rnFiBqapCGNpSKXwmLRgvONi17emzx5ZrnZYNGa3NuffPVwev3J5P4VnmUtdxiPFq2Pznxsuf0kWbROrqxYHLvhmRqmvSimfDfv'
    b'i07AYjvMLUUEjhnB2c/T5CPQgVGsBxm7sqh2NhAN+ek0OzdO7GycqKOJa2ikjz3NiP8dsL8yasYJb1I8OPCngv66bbNHN9IXJgxs'
    b'QUMjmxm5LLQZsGjH590aCvfA9OFq1HWW9FkFF1OQ2U4mDkYthme0DVrXmCZrxbrCbDLcqz1mnBYfMPRk1yARs6NOHEXQi0VtQB6d'
    b'XZGsLRmzuEUEyEvp0119WYEVYPLoPhQAcZVByr2H/A4DotMjhwd/gmb/i8m1HXZP8PwWVtD5Y5PnO9PdAwLN7bHy3meTq1cmVx96'
    b'LcDM5zrxrv4T3J3teFGS06w4l27aVYbNdQNH4y2WpXSGpXHay/vpiPoQerG1xATIpAOTRt2QZYMfS9e4fGL1Y3XVqhsAMQ4vh8er'
    b'AIEdvRbT4CmUj5qHE1rdrlFwREeyXt+bswSBYW5IMsDwTGQIB5XtySwCQ55TLHOfRn7n8nPIPLSlngcXIyznfP7oldw0cxH1LzCz'
    b'WvNA9hb+DwPDAiPwVWf2PMhpaKo3zvicJdPDcJKrZakSWu+m4RaEkziPbGrmITsHDHhH4ZILdMslAIhpFhRphjcD0PZGCT7UjmAR'
    b'+nirwUP3JI1jG2BzhmXNV/zHDXbZUoZeGBQBmNWjGyjXB5GVoBeIra1nAHJxdNU54cQzelSjj2OaOW1IQWnbgV6hY2jcaQP5BRSc'
    b'Cy26sXFoNXpBVsVQuplGiqPHEyzk5cUWBMtmFMJZsQ3NltluXoeYWpyHnvSYtcQXF1YAVkebWwwKS7mMsj3fskr5CeZSO6dJzgoS'
    b'74rOGVVJgHuIshk9KVgdjsIwSPp1nFu/tdDWQ6FzAicppmqD3Whn5d3Fg4PDb59hMn4LeyWeHrFTOfz+htV0OLaGMIYYaA5CD0YQ'
    b'd9x7Qsrd+9M/32V3ziLDVpXPNyNoQFvVD6Mc2pgtpbgkrXk7S1mVYtCTZZh2spYKBcp9O/nykdgVmRz8o7x6t2bcjYhu4l0uSMl9'
    b'SOgca4CZXryc3Nubfs3xkyyVfMHpzX1Izd4wGNn2Kp593lI4/olasu7pXYOSRWqC7CXS84otTNpiCgf0IX+PG8c45xDcXhCGpzZg'
    b'vTNRXtAEKrzVjyH3Wa6NwqvIibHmW0lfLAVpbVvnSGVFGf2gkMh6vTo60YiwrZPjUchmlW3Z0y/4sY2m4kQwM96wYbPM/QhtOJq+'
    b'llqCHncch5HAdu0G4FSC0X1lj3kPM2DObq52J4/25DIVDyaAdI/sQCT+Jf8xeHt07zHM2YDHjJ+gD9GhVQdy8x3Bexowq3U0qMCE'
    b'1NC6oYeurGBsBZh7/olem/8A5PK26DyMJ2t20yx+U4Tj1MqysesmhjUxbj0aTHhiQFz+U2V4fHpV8LVd8bLXc9d2MNnpe6VyV94t'
    b'/fzCuC3C15jixmivmofa4C1X52jwFqPvVfgW52cDXB674pTqblN3QUZCcwl0zfRitSFqh6GM8G2zWRW9yjK/xYbxOVRmUSESfJKp'
    b'0ABupuLwyK9KzLe+qF93FqKrWqoHYK5qWgHvqsApCaMQM4S/KvWQr7f1rcHvzp9aOX/2nAetGNgqigts6PwTUITwuh0CWpV+PvKb'
    b'32ReNBxBXGWVSTHmuGqo62qp4nW5Ifa3H57/8OzKbLESZ/ABR+GOLl+02+xlLsDi2FHmrizo4i5MmqHZcmCWQzaQxw2zrF/7g0dV'
    b'1OvWQ8sDSew1IQhsuTwrMh+dZMa6yxt7v97eGzdlRWZkFMwRMVOvY81ZHeyVGSJbqssKIAtuUF8RML9wCzQ4QIJ6NVzfOuaSOQDx'
    b'PJYj9tNgjQY2l+SoVTDfY/K3TRhVeYtp3Fb5+uZlVena/fTT2RtrtIR47Y+UFRH6bDGF8XFm9kOPdywJCq0OG+6IfS1b5OcXpAL/'
    b'wBTmTWB766mAJNqTyzBxpu5MeVKAtjZrnnC9a9aBpZviZqCAkx2Bxea7LXkT/wlyI3A+hpEjBI9k1PFgBkcLodIZqNKErmANwx7F'
    b'ae5B3OPwWPfkJWOHP/LLxboA7DmFJFfdA1b53cr10CzeQRDn9B28kZT8/HryF26b+L+ZlaPrtpQMI1RDtF61+2XFwZ9ZQFz+0QO3'
    b'EU/+5rrQqmnPMPZXVpw6r5FHmNQKYtN6p+MC8rZYn+nD29xFIMfUMFiwlu32jzc4ufpk401nkX2q4Sw2vgWp62Z8ZuJzBQwKAwm2'
    b'f+pQBFFswnU+wE/gOo1HKjmImeaBZV+ObIl3QAwzk8n+j2Ty9Nnhy4N6nxca71rD2OzgzdqjoAXWBCOIGjWnF6fNCwMjn7H5hsph'
    b'Yb7F0MNh/VqLBxJsIVSvG9iK9TcWJnRWbVRd13w93TzJYGmtAYPAUFfXnMHsNv8vHC3bQ78m0zEv7Fhm5Pck/mtKyyUBfsWEMc5b'
    b'isZ4A5brhrI1gkJAdKyvMF7k0MyVHafL9HKZMJep4ooF1L0bcutXOcoLGawGAOgSfnPkNu9ajE8ftusffqR54auPw9ZoIb4Me3fr'
    b'Q1aV4fyxV0tz6QbN0En6Y4sBsV9Ddkc0WJWov1T9BGHbr31uVb0KgWMXtzTQbLzWFbC3WW3dNp9Q1PxRWnr2txHuq2+p1BUMqqLu'
    b'vvT3NbgZmY9bvrJxuRr1xiYenYWF/HdT6PyDxEYren8Y02zrPMNAkBcsT2SjVUAmSdf4SgRpMwph1qcn16M4BN/bTDvTMVKEQ161'
    b'tuV4uLqPRVhHlQbZp5T7/Us8xPCN1bbD4vt/UEsDBBQAAAAIAAAAIVzu7h/NYQoAAJIfAAAIAAAAZmxvdy5jc3OVWdlu6zgSfc9X'
    b'EB0ESADLI5HajQEG6M8Y9AMlkbYmsmRIcpY2/O9TRYoStTj39kuicC3WcupU5fncFKJyZNV8kltRdpeKf6dZ1eTvh8+y6E+p57ov'
    b'h7ypmjZ9FoX0ZX6QTd07kp/L6jst65Noy/7+9GwdtJeVc+G1qMjt0nRlXzZ12oqK9+WHOJRdg18wpL/EofkQLe5LT2VRiPpw5u2x'
    b'rFP3kDVtIdrUu3wRWFoW5JmGzPejYcJpeVFeu9QLLl+HjOfvx7a51kWKw7xyjvhb1P2rqKry0gnCe+JHL8T3X3bPnuv5lBN317e8'
    b'7i68hYWEJS9vux92x7ibwW438hLqLXf7sLsqa8HbabfnuYU4wo7MzT24DzeHbub5JFDfkVt4EUElvx0uvCjK+pjmFT9fXr3o8rWj'
    b'e/rxuWP+5euNDMOBGo4CGPcpjqvnzyx0f0IL5Pyyw9+VOIq66NR3WV+uvfpqrr357MpC6Omz6Ln6yJtWOMqik1fISnwdeFUea6fs'
    b'xblLc3igaNemh4vJ7X/Xri/lN5wEi+o+BS3lwslE/ynAxEd+Ac8CuY2tiUusZ3v7GJ5H4RO0svSg7QtPlNxGxxm0IakMpNT+2pV/'
    b'C6PZUF0RoAopwzvUik9RHk99GlL3UIkeXuagzGgQZ+/6gTgf0LjOSS/z9kyrGXVGbsONPM+yPLdu9MBEi32Bnv7gbcnhd309QwTl'
    b'ac+zawWuA393GwJ4IMB0YZpmQoKN8GKt3z/+sEPgOQpzIdkQw+ggw/UqVJovpzvxAiIO9R5DeD0HYZYX+TKwMPa1Up1WbYe1Wgjl'
    b'M7+y8tIemcf9Il7bAxxht4/R5N7KHEGwMoetDC0HzNRpxbveyU9lVYzmSJI8K0KDZMnLak/KJZw80+IcBIfX980lBa8ZTqL+pFBv'
    b'jj35tUUw+BPvPzQocP+d7kN9MaDC5URuw079eMpUQKsw9/wHDo+ba1Bq075bkMozQMUrAGhZd6IHNVuIbaTD7xFfP8quzCoBN5QY'
    b'uY74AFG7tG7q+R0Q+VlZiSn0pxVKX0eVLWRZwTfo6dq+IhDpBQphOgtiui2JUZ+I733fnOHD3HNsy+KAPxx+7RunbT7BCWW7NKC+'
    b'g9wqIeHZ99ld2k9da6Ely1Y+QijSpkBY2EdoCc9DQ5zB8Ppmd8C9TlRygL1DL756Rw2nKMciyOkapYwIQ1Zzbbex8sgI5RygXC4i'
    b'En0QXKyDBYMRVbCYNDymEFhHIJTI8HuKRHzTIKS/wAJt5G2p0xM60e7BpGzya+cM3gUPnN61TIeJzoYepZxFRWG+fP/tAGfhajvb'
    b'+yyK49DMOI2U6OfUYJCyLphUv3mFUN/nrIH0pS04BJtOniEiP4vRxvNYXE1jzlOKmbsofAHM2VnQWC13eTBazX5LyAIvThbmBA7w'
    b'm8SFxi+EUmAMlFPXp6A4z2OUkpACcbCMqKCAIKxHCOvcjyEHemw3An3ih4Hkrpgpqfs4GkWF3gge+DlDQ71n8GNbx8Pjo1j4IjNv'
    b'HAYZDYPI+6fP9ALGmFQ8LaOReqZ9+38L3nPlhziQN2fxb1n/Zcm0+3nt5a8t+aXM3UQu5A8Tv/D5P5UfbBPRHOSPvJj6lvxl41Q8'
    b'E9OlwhWR9NdJkSIaJSopBr+RFIEiMKAonyfwSjUowG8/IeGYWIH3XIGlDiTJUdiJKGs8l4skLviM3F9LyAR1o07b/dnUyNe73Ti0'
    b'ltmbErlKZY+keSTKPPcaBYUy2mJx8UQUk1FBP7KqmQrZlgqDNc3ztMjXugSJFdgGrkuQs/zLIx3ANmSFtpRG2iTK4jw42E9TFHB+'
    b'lWv0gBTOcZo2M69iSIY8pni/l7hKiyow4WWvauUIWtbIOsP+DSYvALzoQcmASINJV/3GZAPs8azTDtZgrw6WI/jj7ZdI95A94Gs2'
    b'iekjxuJAuPxGYO2eQz+CXEiDWb0V+gr6Fng6oESbobkeEKLHDGpJlQaUvEB2FVvkQV8QJeP5+LnG+F+UUIcljR6GcblTlK3I1a3g'
    b'Ydezrp2QgK4L6d/DKAZVLMMqFhII82Ndk+ZeQAvCqKlJOQnVeEFDn5JYlcwhFb6pVa2U4yDRcBXVeOZBxKRM8p0eUxmH0iKWOWc7'
    b'J1aDVGWmJAldKVm4GwYDtVQWuQxZYav9H3mUu1D+yIvWPrvOmnSPQmDOBlhBcaCYi6Xc6VkHwpg4+0hNK2ljeKoMh2l/2JooNYAO'
    b'ZZgxszU05zL1SjePRZFE81euK5FHj2RLFzOvnOzvlGd+FCsvAJDPYiGDgOALZtG0VxhqnaCglo38sXt/cKYJUvswP0bfcd2ExGz4'
    b'epuqoXiCC9NjeBAAhlRB1SjDR3Uj26wbQ0yRS0qO18qWq3D6obGRcSD6sFeFmt1dAeZkMtHP5bt98UaaCX/I1KN8mU439otVcmB7'
    b'TzV/VHdES6bOWtw6S3aRq+sVq+zHZE2eoyzzpPSXusHieH390DgJMeWuOAlzxzo/4rHgYnlk3zb1cePQBEm3Kn9XNGc6kicZYMMM'
    b'jrszryYalbGcFcnKRxLlIughWKJud3DQ3FMZgVkSM/aDMlwtVnz5Ybd0VlMwpkyGDwyUk26nmKFJZ6pDJYXd9/SZ6/sjx0h4nlPd'
    b'REP3tEUH4HoUKJMWNrtL28oB6115tQnCRgFlrXZqPcDr+jIHgNClMR2bJlbPxFeF5zJJzhpN/rytAtQ88+MhL/CvsnvMY+MkEVlw'
    b'f/rPu/gG5zuLjqDP9K3gZ/C+toGf6Ivvwil4dxqKSvdO+mZrwgGT3uG0swDYe720Qoq2c1pRXHNRAHwpF6kbR8+IOhdvN4VuuhFE'
    b'brwG3FSrJjGCfdwRXRuTspZljeE7LnQAEkGtmt6p7zd7cuQDwwLz99sk5tS5iFyMKsLrgrye+dcwmiCQaDnnPSmK/nRfl8/UaiFS'
    b's2TdXRnw8j4vdKxuqDdMqgLAnojHM9dz7jCHFHzeknrYATRiAx+0ukOGDyb74MVS1qiWyFVqeSLk0X8zhvaKpxI6EgLPW/myeuTG'
    b'GaotPnjt0Pkata2byBtvHvqs85lVpP7QCZ238Ah50ADdWjZ3DeZGYyPJ9EPNStM3BDUuu4Y/tRU1YmhS42seGISTowGK5K+IqMQB'
    b'1umrFqO+b6vJqJuBh6H/Z3qLChl0t1HbWA2YZjhSmwe9RwXRhnGPo3pANyXVKPCFC3LvsVdpRBzlwsvVpWO309weTwpc/V/mUfNw'
    b'xll+KhuQUKT4Y2A2izUYqei/GNcbBYlxdKaJq93+RAjr85PdSXTtZqj5r5D1sO2+DNmAGWbBDFuoh2z1MeDuRdSstwxAtLx6Aijd'
    b'rKN2Dt9MoUNrcItK+HO7k1WXYy6ogTtrtW4wbMWh3SXwKAYI+pSKjkAFhx0aE6vehJMZddrWnGE4Y04wwo4cBZ0nmfGMZFiCqfk2'
    b'H37aAFoWIn28baLsSMRUQMcWvZkavAYyb2sJVtkjXKtaO92YIyyfM3pS0DcpAJDvrrkH0JuizIH2N70YTTuUsFOhIFkecrs/hvXJ'
    b'8t+AwQFAsXAyYATv6bsQFwig6v70f1BLAwQUAAAACAAAACFcb96WEoARAABsKgAABwAAAGZsb3cuanOlOm2P48Z53/MrxnPnlJRI'
    b'rkiJetvjLWzDcQzc2oFt5EMFIUdJQ4leilRISrvrPQFuew6udoxcDDi5Auv2DNhtULTo1Y4dB/Cn5J/040n3H/o8M8M3ab1u0tvb'
    b'FfnMM888b/O8zEhRVOLcJhc/IIQuE0aSNPbHKT38AQDGUZikJFlNX3uTOITO0nTRPzg4PT01TptGFE8PrEajcQDjgJ5hR8t0HM3Z'
    b'HXfEggRmvT56m41Tw4sZe4cpF0CBbr5+sPmXfyTbxx9vPviKasQLC9ijzwQsBdj2N79+9tGDEt6igAm8tVosPA3OFzNcEUUBYbYf'
    b'XD59cp/26bFpkabbIz3SICb8whOC2qt20CLWsdkmzZm9sqkm513e3/7x0Z/+sP3Fh5tf8flNYnYCWwc8+OnqZuPYtElr1lq1YMhq'
    b'zMxOPvfjjzePP8/m5GvCT5c0cFHTRkLHNozOrHlT78GYNe8Qe2blNB79Tq5rwtyWYf/Udi1iASEk1SKNVc+w3RY+IWG9JSj3Vr25'
    b'rZvmrDnXm8BdTi9GUi0UoaX3Zl2QuXfcAcIzs5GhTDOUWStognwgpgmy6t1ZM0MZSaHaP+cIbb2Ztgn/zDDShaRiBTax71gwmA15'
    b'IQ6B0NbMbCGz9qo5b5DuKp/sLaShWndgkd7M7L4jhGoBnrUy80VCyYcVoAY6em+uW6TDLQMvFLDW6BLeMhynfhQSFiipO9XIOEg0'
    b'snKDJVOlgwiv8VM2B5+ZROPlnIWpMY6Zm7KXA4ZvOJV7GCG+RxSgofIJxjhwk+Q1d85gKkALFL4Cec4h4TIIJHLKztKXojAFgoDO'
    b'McSEmKXLOORICFiX+YZN9bJk3U3TOPkLuH7tTYVvWdhEOfteFCti6uBEWw1J5GUbEybEPksUsYpkOWHpC/Duj5YpU0408iY8h1Nl'
    b'parfz7kP6ygn7LzK8cIfA8NCKooRQ7tY+ez0xeisT9GzLdiKLap5fhD0aRiFjGoQiaIT1qfjZRwDly9FQRRTjQqwfupP0hntm0bL'
    b'zmGBH7Kxi64UR8twQisDb0d+WBpxY9/VZ/5kwgCaxku2lrIBp4a7WLBwokh2Fy6spF1M+iLEDEC4Ibl3T0YcY7oGtWQqgdmZRoTg'
    b'cTgBwZVQRFkJXAHoGKgaiR8qIamRnml0rB6pE9M0mpatAqjVbfYsw+40c9orootZXhCBPVew6rqIf+FyXiz02nI+YrESGmn0I/+M'
    b'TRRLmC630hT0sEgUbgTNA+9ZxixZZzbjrgwjjuNQf+5OGc1GctsPBhStsX38d9t/gLj93/c39x/C+xt0qA0goGh0894fKyOv8JER'
    b'zvniPysjL9LhUOh+XfKYkR9iNA/ZKQi9UApHJtKTPfTijPWCP5kNUD7HM/gnGos+/fIryCRPn3xEDyWm7ynP4SrGzE0Ujgj+zwHg'
    b'/wKgDYZqhs5HptmIaiyWyUzxjAAznVrmX2rohTh2zyHxRXMFp2pEGYQQMnJtD1XntoBUwEbAwmk6q9OnTy5pAUX3VSj50x8IVQVP'
    b'lV0H7roAjDRRQo3Mo5EfMI34IaRi2LiZcvYZuxCL9cO1pvxM84Gji0I5goyaW1xR/LphqwehWmu2GwX5o2bfsjvDwx0HyYfNnt3v'
    b'NmxQQEHA6jYym+8L4/ngvNdKIow8hrDAYnASgXY0MLsNzWw2hv2B3YCnVraGZKmsJEk5J2zMwcmUwZl2PtSE95SUkcUwNmaJM8gl'
    b'lVxgYAImMlLkiAzoDdfuuN4YvPtGz+xanodPbqvtsSY+dXqdEcCGA77SkPRxit1lPa+Bw+32eMwwSt3otsauZ+OT3WDdMcunZDxg'
    b'ZA9YSjDEOY1D/LhlNvlnva5mAmS8vu2noDFHgaikmFazjmi1Zp2TrJk9VQfz1CzIHI6CQ3pbPWgf5jRwHaADMTXLeTueUiyXLeg6'
    b'hRv0dfOwisApOYPBWT2tNVHz/KmnndfdmtLs1rs1wbAKI8LYg8awrpzp+YtaM5oNmGNZmoSZQx0mm10AtqvzqljDYcHMGuoEqH3/'
    b'avaBYSBudLgAuDrw1GxkzPNRxTLrravE4dy2OqiBplqwhwSbddOWU8ozKkhmpyLIjr2FuzsZr9LJF2fa4hzDD+QMZXGm1imhdf58'
    b'rqqHOyQmDj2mdUEItUjJS9mrkQT+mCmmmkUnqlbcgvuk47RVuXVEyLx7CxMq4TWUQ71Adz2QZhpEpxQXu3kxWVMiEje+8e2VQ0Te'
    b'd6hNSbRwx3567lDDsunB7bulta9Y7hrKOaGbFxnHR0a300eNGGa7Dh5Www3D95TYKmDMjqmqe2yVKEBl0oekvt5h7f+uFln3UILw'
    b'OzxOO9RsNK7UUu6m9MbEHtsQW/oQbzxv5PXoHpem0bVz2MRNZi5mBIdCuUF6HYOPnQdAV9cnLHDP+zcvUBc6KoHLX2+qNVtdJ4eA'
    b'4MeMR+1+mYkwiudugOUWW0EoZ3RfDYTr4XkLNNG4KnJ4jmG26ka7xXVvmrVC/XXLVCFIO6buHe7NO2X+dAY+P5jWIKY0a1P48fin'
    b'B58eAIf7k9zUcc/8ROyIfLfEbLIE/1aS5Vxb8OwIT3W5wMAf1hYDnDXUGuVts+t+Yz8eB4yMz9BObqo00G3G5/LNxLcYX7i7te16'
    b'1dXqXQtiXMdCNKyOr3Rco7uj3iwOZJ/XcHSWc3MuOOldt5BpwkrfQ6BptPZIfO8k07DtbNYN1vHgX0UmmcLv3ppKJN4k3L55IUUT'
    b'EYiq61sH09t3s9IiB19RY7BgktcB1bri1JEFBZQ5fdhxDW2WQSyAQO1yWMKGLsGpNDZ8C/dxC4csPY3iE4iuMkUelaC6ANEyJu5Q'
    b'KLa1rDe6i73RzYvTNfyZre9qCygFWbxiLyQL2HVvuCBK1i59d0cj4/gySZ0rSj/JmA2Stuy8DJRa3/EVdFF0Tx+jX+20cORioNtq'
    b'q7VZ1albdTFmdtGVy57sP9+EiNVrjKD0wYg1cl2MXdWgLOJwE+KwWROE7BbGXnSPioEJ2sLww5DFP37r+A52yCA0dFV5QSmrPtSO'
    b'WpfQVgb1XCgCqh0u0NvznCgeKVV/Sfx3mAN+UlY3YPmpc3XDq5tml/A/VrONv1dZTyvciNOimTmxCpu78QlkCVp09wj1oQD0b/Xa'
    b'hz6UfjsNEVQyNd48/uTVg1ZXg25m6vjPdzH6amAqeD1CMepWn3/Y2b7jK9WdIoseC4NwWuMoUVy1FqvonzkUm1oBDfZxFVyp3beM'
    b'pnrlrMp4xQ1wwOj0jabNTV/uuLiCCsM7O1Eiz5M3elbPm0x286HRwUDCJeXh48rZOTLEqTyYYeAyrdIC3XGvwarFSTliYnhtl9A7'
    b'LmtDhi6hN3uIjkzkCtfNBriL1X7BNE2Cv+IoUG93iN7tHpuNFmnaO4OdLvwvCz4a4cYqLdTOgzSXshqgG2Jj61w4YNrKQ/NoAg2J'
    b'VxhAbhRugb2tAkXdiEHogyqCHwhr4IxLKBx3wm3sLhwG22Tir2AnYOkTxRgFSbKYsZhVxwSMVmIbNtAcK1m4YUFC5ytTrWCgMsuL'
    b'Xc5mlX4GzVbI3rNDIUTGUwyqCVmMdKFqpbXh/wGVENB+OK3i1uWTF2Y1gxAoIy/OAuSaggpUUoEgXDk5Jwdk+8Fn28eXRIBpRhD1'
    b'mZHjwUoTSxSnVIixf+SIKnuLQYaAnchfEo0fbuTmOjggL0M5d04WcQTuwAi8pOwMqPK8BGIRcCWSMuw84giKp1QjJ2wBkSkk6Qzc'
    b'fxn+TUIYnoG6MpZOWGyUbHLmKJh+TKvu13qd9gEPDXP3TDE1wZI8HtHNiilTUNiJIzF4k5PwNDbA8HIGJFUNn5otPalZLXVYmYwb'
    b'zeEUZH/kaqMhn674R/QOnjhTte7yLmm0m3G+owaoHG5iCUFsi/516Ru0/hPIUzjDXzHCxrOIJcSNGYk8L+EtOdRACZ6GoY6hgAhT'
    b'f+wGJBrxxSbCspnRjCKJsGS2l0Pi6NTpHMLf25BM4EPX1WoikS3lrr4yZduNRl1xdfiAWG7qQKFmNBodaYBeHQGW0a4rI71XwrBt'
    b'VS2O2rLOU7aZf7lVCBeunLZEw3RVUljGgXKDBxbQcLycq5WsA+wdiQIE5Oogt1DDNKyO2oda/Yr+D/FhpG8aplXKU6LjQeXyxk9w'
    b'd7V4vCai/UrGdTFVjtZ3bl5wvUPvAa04wvJXc7i+VqSdJNaupKj2VbVU+TB25ucm9wI3Pa5yLKIEcHG02+3kBeJIFISQ1vNMAs1p'
    b'qzvBlfuD4bWFHJhxwrzk9i1si9z4ldid+Hib4k8cWpKSkjOTp64zC9IyJefi7dzCj9u3kjRaEPyj854EOHBZZ8JzmRgT2wkzPM/o'
    b'JUS7B4jmHqK5i2ayFuvy/F3lFABCgMIb8WlN7vS6XYgMPzatv830cp07Gg20FJQq4D5r6AjAKuu731uwTmL3VBmnZ9WsG0dR6uQ3'
    b'SFOWyuujF89fnSiUp0zdw0OZ/AZMeQ7n4GH6c0DNgGCenQ2XQ6G4UoDBUtqFBBT4qXiMwtfFFfHaASrlmX64WIKbyasJZLg8KvKm'
    b'gzfIDc0L8Q8+pfC0lipYhgZoDC9IovhldzxTlHPun2Lq4PxIQRQIwhP0VXFj6UGi71fh/DIyBfgQyugyC3M3Hc/YxCkWEsmomkxC'
    b'FvCKwvOny5iJooJDM03yl+odm4j+fB9Rbefq5YhuP/n95r++2f7bu8DXs/c+3L7/2bP3v6F4bLf5999tPvxm+8kjsv3n9zaPP3/6'
    b'5bfk6ZN/2n7yLtQGl89+C/DHl88+eoAYz375EAoH8vSLJ4BVTV9jWYABy/DIqx9RRLmLKuKMo+HlMi9H+OoZ4WefPNz86/0q/pyl'
    b'7k5hhiBacog6v9SQ3NK61LG4/shoFfXMTMP5lTWmUMzMqjUcB2Wz+Us2X7T9wtOk9WTfp101xBvFymp+UF1K4GOxGu2MRMtUDMn9'
    b'c53J9yzOrZldkfXz928+lXdY6mF0HT369It3t3//H+TpN082n36CXrH55bvbT588+/gyU3XVD6TY+cbBS05R/YnSVZuA2v1guHcp'
    b'giltXyFFHoawIaaqiGqkfhowR0B2rlEgcey4SnI+H0W4bXAss2B+v7xTLVzRA/hRpg95SSdvX91gFzHUuZSyTi8OnYBjuSyyIC7q'
    b'YDpU0mBOOYIlQfkqi+xerVe+EqOWdSz42lfqiPMHZk2znSicCVRBRkZ6voAcL0cPR8bETV1wBbwWPpWx1TnJby2v8ZJA7j8qm5LB'
    b'yZDvOxk0yObL34MD0R1FQ2uyBA2eoL9CCL13jz9BHD2S/QnNvqZDqxMxwPrjFALo7tzFNXNH0meobHZoXTAg4oYMQdtHD2BvwFi+'
    b'xrXyT1gyjn0Z6OQC6v/HHXed8eeQrbNGkTejhXOhltVDQCg3lMUiy9BPcf9i9CuuniteeL2Ta0C6PHEygZ4tTO/4ScqgnlLoOPDH'
    b'J5BlwOvyXHxkcBmi3KlHOy5dCaJ+oO119rKx16Jqj50sR1y7yU4TD11KUk0VfvgWt/N3hEKw9RuvvIgnqad+OIF9+cYrzZ/99NU3'
    b'X339tSNI3VEaQRVm8PL23j2z3cDs+Offfh/+jJ/lwwSrq/ZLS4kvCxTxFrcIlDxX3tHLgjUT9AqzUk0Kt3tQsP36MltQxmselGWw'
    b'ptXMM4JNXtUiQkCJ+JF/ZaXcxGOdIhv5vGSp0gzYFGbtGEcCM/PI1yvlopUqY/PlfZIfUTzcPnhE1R1nFVuXz6ucXOyinfnJLnGy'
    b'fXC5vX9J/ucXH+WKKUsu2azUWNmucRdabh+Nu3Lpa12y4iC3oVP/4Q/J/knNAtxRIhWnqpUFkPuFYH3FYgxAehilbE+Eanmz+fxb'
    b'Hr9+/VDqYXv57ebTSxnMnv3mwfb9rzYfPNh88JmRnfTIrz/SgjdB6Vf3YYn7m6/frVISldnm4cOCUq679b6eUJ3Z+TdU+kbMFoE7'
    b'Zi/N/GASs1DhyPlVSrGvfgSJx7kAjAmL+9htaJWUB+X5WsUv8PwvUEsDBBQAAAAIAAAAIVxfrliuVQoAAEUgAAAKAAAAaW5kZXgu'
    b'aHRtbJ1aW2/byBV+D5D/wGpfl5YTo8UWkFlsX3p5Wmx/QDEixyLXFMkOR3L05m61gTfOYp3ERhxXThXA2V0vglaJnUQFAhToT8mj'
    b'OPoPPXMjh9TN6kssDudcZs53vnNmmMYvvNilvQRbPm2Hzq0G/2OFKGpt13bjGh/AyHNuWVajjSmyXB+RFNPtWofu2J/VihcRauPt'
    b'WjfAe0lMaM1y44jiCCbuBR71tz3cDVxsi4dPgyigAQrt1EUh3r4zo4X6uI1tNw5jYij6ZPOXm5/dUbNpQEPsfP4Hi50/YmeXbDhg'
    b'L0bW1vThvvXf9xb7+hV7N7DYs/Hket/K3h1k//jWYqcHbPyiUZeiXEkYRLsWweF2LaW9EKc+xuC5T/COHtlw0/Q33W2C+cJqK4V2'
    b'wnhPiXQx8QKXrpZJUEDsNkqUXBq0IhSuFoN3eE3vcBeFHUSDOFpTEIFHvTTQu+EFqBXF8LxakghzEOU1LSYEpxB001kXpVhZTF0S'
    b'JNTy8A4mVkrc7ZqHKKqDRBqTja/4bIpRe6vmNOpy7jKxbpByK2uIBRH8xJGL1xFKSOx1XJqb0ltxExfzAKxhT2BRzEdRuodJutpD'
    b'jcS1pAxUrSWn12SLwP6fsvheEqJAWTZweUP5deUKOK8TQpSsuaUl9H9lgL+Qa9QlLzeasddTLA3ibojSFBIqoJiPyHTxgq75Iogi'
    b'TMQbeIf0m72YeG1EdnUGfkLxPUhHRAJkh6jJ03Qu206fHYBfQbul1ppCdUghFeNOSLHrbyRRC7SEwN+sP2Bn48nVh+nJs8l4xA6G'
    b'2cN9/vvtEWhIKYmj1gyjN5oON9OoN/ni5ZxGHSnvI5SvrA0wgMeyx9m7Puufg4/H2eW1WrJYdGmNPMVsHkmoPMWi3Q4hou4kqIVr'
    b'zvSb79iDi+mDsZX9/FP23Th3wtQXtPlcU6Eccdj5dfavMftxf5l0kUklFcaww/qvswcvren3305G+3OVaGiXVOSDzuTNCCJgTU+u'
    b'YWO4gtszGnhlKUmLAYix3mrYZjvphClWO+UHnocj2DzS4fPqgaPr7+GAPR0V4aqDpPrZ7FAaRxbvPLZr8qFmBR7QVicMAeQYRzaN'
    b'W60QjCizf+kEmNp6rrDMEyXFXApxdxw27LM31zLcABkxVaRAHXJAJw0m8IvDRSveIdB1FKnCvQhj5NkpZGAHNpLE0KXU9JMSMmc4'
    b'7PBi+vTUkpubvfwgW45X7PQie3BssYtH7Pk32eFBdnixoVwxbEHm7aYJcmGlcifVFpVTmofC5kMBJFQedq6rkeg5olUCADtf/m7L'
    b'+vL3DdAa8bThf9jJczYYZj+8stjZCPog0SMBKp8MAJKj7PiyUU+chn9HuMQhb4s+aR7w/TtOvgrthRBrxx6IoWaxS8aImZdVnRbw'
    b'AeA6X9cigAhQcp3gIiY7MWmjyMVVMEgcqlSRFGCC4aYGCBYN3AKkQUCHLyejx3lbWTZgbFCBOvGUYtEEiA2DgHkBfyp2jMcQAFfZ'
    b'MAUwYMTJ62uL9YfTv50XKBCThMKgnXQoJvZOgENPZDv4xv4Nkm9OIfbZmxOwH4IH5mxRV8Qo/BC6ypod9u6Yp3M2umSH56aCNAkD'
    b'uko8h0ao3ZqBlKlSNHEiBuGNNAuGtUv6Z9jW0C+7vZX6F/KTnG83cUrnM5MiIR6r6cmlOI28HUyuhtbnX8yAZIUV7uie31vGgD5K'
    b'kzjpJNAowokqbunipVAEG4+pH3u2egtZMWTDE2vy/sPk9WjGH84Uwj5K7MKFKKa4yoKKqRS5KJwraM8BupGttqinekmCaUAFrhRu'
    b'SQulHK7N5RsIOjS6lWyRyQl1TumZPjyCVbPzU2t6fpT90K9VCEy7qrskNybYVoMmKZmdlNoc2WZJIvbvOtJgdtVXvkPy3+UMLbPd'
    b'50djRzCtad9AtOZNTEngqhhAwoh6bwGip48GJprlPLV6D/PusIm9Zi/XAF2lOG3zdSwCe4mtqutUeuDIE4OGpmHVjkTZFK1ZDpxZ'
    b's2XgaMQssWhixcMUBaHc36LTAxP3BGj0G5M4xFsd4PytTnv5toCvmDQTC5QGHtb2CIp2tTVjUtlpMSndC6jr6xW3SNxJqjQ+EDQ+'
    b'HEwfH8CfI3YAXcP7cfb8dHrcr/L68lIl1uzHe1CaZpI+IaJ1W1AYhyfZaD/7vv9x/wl7/mp62meDn2YL5I1s82XPWBd7Mc++qp36'
    b'PkYunx0M2KA/3/5MZIzk12sE8HVbeiQJY6BlPv7b+N52bdPatLY2N61f/0oHBQ4qS0LCGWLu9liTqxcQHQHfbksnNBjcxb0FCW24'
    b'amyIBl4VOvz2qybzyMnuP2bnD62P9x9b2df/hJ86Z+S/gWyxDy/AZ3W3VUqqIiMEjRkhqpCr2H/OK8LgvohEf5C9AK1XY6u0MbWF'
    b'qVIXubKASqolYVmFkO3WjaoD72mGJ9B8scEH7i7UWdgH1YmVu+gKtUgjnAlC1Is7dAG5BxE0RmkpEW/A/ZOrt7y25t4p7ncqEOsX'
    b'pwOowdnXp9BYHfNDA/v7Pvvxr+zpK9Xniamj48l/jrMrOK6N2dnxRgG12VCYHqJ2EmJVP2KSVplL9XUlOpqe9Kf9UakXk1p2gnBp'
    b'l1jWqbhNUNkcZYG3UpGinOIcJiQLUBBo+UjPblJgohIvOcXGjmeam7l8UuRKCCiWVzPlwlR5LFUGKFPYRSldCBQNahcRr2bCnKNH'
    b'DkpcB11+4oihm8bVUInSmh8O2nBQpDIPzCM5V2B7MZXH75njlT6jFM1art6/KzeaK+A1WlR0wO3CStdCnZa8DsjlACChtKwaBOoD'
    b'5ftx6NniSkn2CAsIUrOgPtoqDjRrRM5/4v7H8JcTXM28GFrHhGwK+dGTXewvMpGvZJmZpakIRZf6MtjAEluauOW3icmbfTiHw4Zv'
    b'6ZqiMzdvlyDfjYQguItRWMH9/HOI1K0uJYDSr82kKIAv7Qkvl/dFFaovnXAX83pxe3UzajcvuOZSeUVp3MVE38KW7iRE55jKxhul'
    b'2MZdcJ7fFhgrSjttTiVlIuTNuzwf5Zum5xmS5RMD9JWubzdjEeU1q8boGS++EvCfWtmjI5W14rgiMGoeIqQlcSRzVhWDYn4bJXOo'
    b'rRS1kpTYMcn7xdWEfLbn9bWS9LOfL7MX56qQzNorEaP4GGI3SbyX5rfRs/OEH2rD5tQss76IqXOrS8kwakkKMHJKSAIxVy6P2fk1'
    b'HOV1A1SpNB/vHxW5VNUVzVydZ5D00NIt0vW40LUinEJ/fipaUqvgQWbA6hTNv6YsSlCzaS3O3cWlsnZam7g9a4PfId9Yf/GpzFZ3'
    b'zxUDt4zFNqJYfRSBgKlbTSh9oqGCh7PL6clpNrzILq+tP6Iu+pOYK95+GORNVa6DK9yJIbuIqhJLvlrwu51530R0LUFyMT3qw0K8'
    b'eC/i3Uz+ZbS19Wd8D866QRtHdCPpGd+HLD15zrT8svkLodfiyDq7hi6Y3+R+vP+E37Y36moJtxp1ftENf+X9jz6iGzdCBkzD/OaA'
    b'v8+/demLYL7jXIRrFV+dgJb4/xm4fet/UEsDBBQAAAAIAAAAIVxfh1+0mQQAAFYKAAAMAAAAaW5mZXJlbmNlLmpzpVZLb9tGEL77'
    b'V4x1CEibkV89WVGCHpIeiqZGEvQiGAUtrizGFCnsLiOpjgDDUIs0dgGjiBK1kFsHSIu28EFI1FQH9w+J9H/o7IMUKRtBgAKOvZyd'
    b'xzcz38xmZQm2Orwe+PGrk7g3hOhwHL0bR4cTePDZBsS9Cyn864/oh0l82oP4p0n0/gCi04v4dBxNjqNfz6PfzyF+9R1+w/SfSXR8'
    b'EL0eQnz05vLl95f9YXT0pghLKwtGLfSr3A18MHa9YMf2TNhfACiEjADj1K3yQmkBBakaeWJ7oc3JI0qI4QcOYRYIEWHKEsAjHJoB'
    b'c6V6GVZLUloLKBilUqIEUA18xkF4QCXpqJJYbZe0jlsDGaPoEX+X16FcLsOaCZTwkPrSqLKaKq+sANvziE39+HQA07ej+KwfHQ6i'
    b'83H0/AVE73vTyeiyfwZR/xjiX76Nzn4Tlat5gc031mVxTv9FTVEZ7TGTxRc2rxdrNAh9x1DpVnT4bRNuqQQqa9twR53Wt2FTnTY0'
    b'vu6C+Jet5C7hW5Q0bWqLT6OB2l5SHlWcJl5jbNWYIjb+64d37z/88kFRXNCgShgLKKtISyn7nHR0OFG5RSEygddp0AKftOAupQE1'
    b'CgltBhCf9eK3A8GU6bte/GwwHR1Izjz/Ozp6JgpRMJU7XXHhsHQlkZrreQq+BdRufZVjQz6T61LOAP6UUrtTdJn8a2R8PX0685yQ'
    b'YRHJIPwWRXwtnNHrStbrn0xHQz0509GPYi4u+7345xeX/T/nsu2miGZBWdAgqvNQvq0YLxH4oefBjRuweD9s7BCK4O+5vsu1rml+'
    b'AFEGC5Z9eIZjiT+AfYBocCJIK0g8eW2IGCYCjl+O4/4FfBxg8oTQzjziskb8IVjT8QEGjU7minUtL7pZdsxiN+ymoUJb8NgU4fcz'
    b'E50vXjrOUlzKbQcaemI7yC6LM6s8zu2GRSE0s+yUZMhoKT+u3ww5Q09Cv1gNPA0RTxbsSYAp+AoKcY7vKN0GcVzbZ5W9bTMbWN7J'
    b'pZVGzy3G2b2lg6fmWl1Ji5Q4YZUYBuq1EygMlqENSwlYUsPolvrace3EU9e8OolYAQdX9v8eRqUnSkkc1Lx+wLOqjNu+Y1PH/SY1'
    b'II6qMablyrSyK9Row03Vrwax/YqLS3RFfbOq7REh0P7Fa8KqASWzNaH23Z7rO5LPhYbXLMz4LAzUhkYgWVxJA+RLJLTQAWnLF0of'
    b'b4Fy7dkdQpM9oy+Xl2chkqylHjrIWlWkdsq/RDUIOfYbdaVWsUXc3TrXLNQf86MyM+YBtz20TaxS0oQNC1opbcIGEqeFxNEPlGCN'
    b'Cidog0NhljKuNQ+zXVFVWIY1WddraoHPm8KyqewadttYtZTMzHjvZs5pL1QJkouu/it7O/fAriEZ8NeyEpJ207ipU1pFXiT8B+Lh'
    b'f1L25/wo1Nhjwni+UBwHM1Oo3LyKOyvHFtOCVUHKnD/NiKurb1+Gt6Bmu94mqKfAUJBuJ5hw0RJWDzzH7KaTO3va7+HI6Mkp5S62'
    b'1EyrNShOpYWuafBOkwQ1aGHLcHvLMcDKkZrrE6eAbVL2j+ouw14pLazbf1BLAwQUAAAACAAAACFciVmo3ZwLAAAWKAAACAAAAGxp'
    b'bmUuY3NzrVrbkqM4En2vr2Db0RHlWeNB3Ixx7MRE7GdM9IMAqcw0Bgfgugzhf99MCYEQuOzamYeutgXKTOX1ZMqrc11ll7TNq9Iu'
    b'8pJ1T5Zl20Vps+yFxSs39DzfO4iVMz2zOl45CSEkk0t5+TNeMc4DzuVCU/E2XtEwCdJIrrxUVRavwoyFLJArCYUFzhM/yg7ALa2K'
    b'qo5faf2sSK4PZ5plefliJ1XbVqeYuOf3p+vTFsnVedZleXMu6EeMXw74x27ZCVZaZgO1y6ls4lNenuj7s7Nxt2HA67XVL7hOcH7f'
    b'bCNcO7zQc+wckqrO4GDk/G41VZFn1iAL6mDdP7drmuWXRshyqF5ZzYvqLT7mWcZKKVrT0hfWAR/7Lc/aI1Km6c+XurqUWYy7aQHi'
    b'w/+sbJ9ZUeTnhlm0tUL3u+U73zcr4oO6Aws/OpQEriuXnR2o3Lci8n19WFCWZF5d2vOlvcUdLUvrkTvxgoy9AEeHUDcCFnuwaWpF'
    b'7vdB97Hrw0GVpnnB3g/4x87ymgl3iaWqlXoKBpa/pUNNQfaR0WyzFf5UsmL8esybtqo/xEI34UuL/AXOCjZu4hTEZ/Xhz0vT5vwD'
    b'zA1fyzZuzjRldsLaN8ZKYVe0k8m2G87mgaAueILlXJ9WRghYR3czX/O6E61f8hIUu2iEBSodB+nsJv+LxWlBT2dwPvA9d0te3zYe'
    b'fFwfxAtvLH85tnG4cw64ESQV38nWdQ8Fa+G4Nh4P5ba3ThCw0xI3T+NGdmC6Ce3AWSDlC1KoopSekdSg9qSo0p8HeWAVhEFPMw4c'
    b'xyJg6V/J1uvtfKrKavPfqgTb02aD34RBlL+uEp+6jJgi6BKAkdpLMwiQl0IVt8yPBo5AHmVPYUnFLHXTNNsdNHW4pjpcR+dq5Z2M'
    b'GVRbr338OA38wPmuh9Rql0acEs3F/shoS20UH0T6z7e2vrBvP6wJG31/6DHCEmDybjdHmkEycSzH2sNJVmHAfJ7s9zPiedNcmCJ9'
    b'j19n+Cnk3fXfo2icgHMa7mYniPAEnO/d0I8iye9E0yPWlql7SZ0TB/TaK51e2uowhBnPiyIuq5IdmraufjLh6H9W8Ezw11fBf+Wi'
    b'5EfLsgKBwaOtlr23nXRbH9zWQ7e1Glo2dsPqnEsmK+axPQ96ijFmX0ISxUDK6Ql3y8GJZLmQDy3c3ysV0h7r2hpo86o+xeIT1qTn'
    b'EKLeJtsAI16s5iJ/Dq9aW2/fWOklyVNIYX/lrH7euhuoW5uttyG6zeK8ee6NdKQN2M359mMzWSDmgvvtx9r6XD4boxnyEvi8YpbW'
    b'7K27IavbXE2fH3hbxm6DUyA14Q6MUvqatx8i/9esycuuwtzQfsRbEum66petLQmbechN2QtCm9s6u60iKc0ggwpuSD9QuhsoLefh'
    b'maO8I6Pg+3UNXu1bu+ixdLBEECDJgZb5SbhtPLxlQZJtLFm/rbzkeQmJUBmJ6vpyb1jFG6yiv+6a3OCptQ0ai8EmKGkIKCSbts5P'
    b'47FvKV9xEW9PKGesyAEuAXF/OAiUlONtVXFaNKirX0ZC4qHIQiw+00vDsn/lp3NVt7QEMX//yT54TU8MGAwMO+f7aMnDkjf6Pjji'
    b'hoQAdNYWKKBgz9vd+upGdzfudhgwRN8Yra+Be29jEAmOyHfYuF9f98G9jTvfx42ON92IyVNzycWdgdxJpjtNpUlv69qq0/y64rxh'
    b'bWxH7vx99CZApxMJtiS4Bvp3P7xqZm7uwjqV+wU2G6o7VhXUtSrIqiu4DzYbC7BGeZctwgkBmeA5GEAH0UYNxf5m/Rm0CAITxXmH'
    b'tyNwE6iHQT17q+l5JiKst88xgKfWhlJZZOs4phxE6xTA/fZNFUmCitCqMDRobuAPsisNYqkDvfkTFIwVfKkIhyPwCQc9awpe7YLI'
    b'36cLiEiwxSI94bJNL3UNYvcQZEUDaBL314U3DEixi9iOU8Wn3z0sznHGjmR7zqO0ryagrLoq7vuZ6GTQEDH+mcFJgngS+x8LEXt/'
    b'sjNj2VfwKTrUA96jUbcaVkBvJeFK6Ci4snUfQ9nTFlqsQZge2YnFGa1/TpxGNn4LhvZSPwmYaWg4CgZF7yJeqOkKtYS6A3s2IMQZ'
    b'8BloYH6qmFfppbFf8yZPCtZBeUENxq7mYw700umhf2L3ycdTKsrLLE8ptIjNtP9XraA0AANgKA2iIkelllF+H40qkAJODCDy2BJU'
    b'/rSBCJwpgT/kIODHINoYEsopreQCaavsFszQ+3mWspCTrxhFGQFjgZhWipTQ8gwIYI3+0myKFo1oyB8fcfgBeqZgxmxyGtf3fF9G'
    b'ubnp7xrfoCfGB4A0aP0xkYAmLIFM0esTtJsCzpkmE/nKParylBPaWcop50un0/ZN602fJSbtjju1CpmdUIIh7GLS9seinjlPAxqq'
    b'U/quG5C9cUr5yiOUF07KOXPSdOmkAwXA2Kz90Y9E5OwHm7dljwF1yEP0wkXeHjqsST5yEuIRbhzCjbydT5VTZozTS9GD0nF29Btq'
    b'fDZAEqudEcG3szGs5YAk7fJygq4wjVuaXApa4/e+3YADA/NuGIDIgQ5mko2/DV7fNjsEWJCsHf9etp4PYnYBO6nKjWqE6qZFt91W'
    b'Z1GSlMUjsieU6nM/aRf4nFYnhgA6L8ZmCOQW+sFVK7k9FVgkdaZNMyeFq3NSOOqd0LLO49DsH7RFT3xwxh5KDO7Y40MxTZhmvEB1'
    b'TlXNlL+oXUrL19kbv2X56z8wkfQfAARDOpgIYDUnWhSL4EMRXgI5I1ln6ViS6jD8EgWiD0ChC0jO2ARABV9Rf++kdFGy15dHxzrv'
    b'yg4hQtjeMSRKdVTiuKDkj8z3Ca8t+KfIIE5DOuYBPhvo32kjRjToyTmxJuHnHpFAR4wWWoKZiCx3Y84fqP0bKT4ySh+ygnyLGLSk'
    b'UUWQpkdaQpZseu95GIsqSsmUStInP9cR0Pj/xaXLE+1HQ/9UQXcPhHjVza8mpppGq+2XI0OP+OHYI2lrLB4KG4WOAaWu5hah42kk'
    b'L0a7Kic0azrTeQePQzznGo3e7A7HlXc4Dserov4OJ1l/9TpraHCUoR+JvpqdGW2f/c1wzQaxuF4fzFQ6ISyCZuzp8ZBfuDzSqcQ8'
    b'r1Wn3E3iwZlQlCDdiIM7dxxTbqMryGsP9yvXHkas6WBpYNTWsOF2BsWsKb+6jjM26WI80ntP0DuPOS6HvjnIIsanY2yyDT8ZnE+U'
    b'XLZHqeLnKsvW1iitop8ke4WIxQPxikp+w1se9cMgmkqxjebjU9fypBCTi0AVIthmEhnRV+2lLzhraDqruCWcxthiqDwaStGti+Fe'
    b'VvwIsrUfhrmHqA+NyY64aU8fQU4qqUBpHi85MbTl3OyBW1xUhntDGeLif30dWUziTxvL5CV0BeCMrhjNBPu9QqlymwKhD21n6T7b'
    b'RRpTrbKpBQPj30q5j2N8QbYvdNDjW2iSB+Jdbgctp0XVXGomhCzyU94+UnVNjKoCG5+N2Egnh+0d2fPr0+8nluX0ecwSEWaJdTf8'
    b'UuLejyO0X0aQHTYz253Pe1v3PynQh2LXJ3UbaN6oi5EZqstyJo3j+ALpvVH80UaB3TiynD74fDA67BI8LXcQ7la5wUK3oDEwM2pM'
    b'7n1EZ8TQz6TgPIQ/vwBv5XdbpCoT5oOW6rY/9NgPS/Hlvpj8apOr1r5OnknWNQSeO1666j1n2JtjaOZubPdmHYw177JMscbt/gyP'
    b'LbcZ+vSuN3XfL+i0Xe1Yv/q9wqAkcfOOYci7utPO0b3I0fpTHWErpGy8LaXTsOrs8L0Quz7C9Yr2aRHzjCLWs5Jwcgg1f0AHUqeq'
    b'/Rsg3qc8XLNQgi6lB5LFIDOAwhcAWaJlb1eLYGNiaqRL3W54tMnQM5inEKNESBH6H7wYPbLkv/Tzgf4lhB9PQxY514yzugH1Z5eU'
    b'ZWBxUVLl13U3+5HOL/PfFf2i8tl4Z4oYbrzd1G/Bp0/u3PdO7m2XbxXDMMK7QUzb07vB/wFQSwMEFAAAAAgAAAAhXD6j0rX6AwAA'
    b'bgkAAAwAAABwYWlyLW1hcC5jc3N9VduOgzYQfd+vQIoiJe064roQo0qV+hlVHwweiLuAkW2SbFH+vWMuCSFpH0KwGY/ncs6ZQ8uE'
    b'Ig2Yi1TfTk9IBYUhovmmmyw7sqJICVGiPE17cQwx7uWykopugBchri6CmxP1XHebCi0rZoRs6PgGt4/DcMMJGBdNqZ2eC91W7IeW'
    b'SvDUPoiBurW2BN12daNp4G2dIMGft01rpkrRUNdxnWN7TQ1cDWGVKBuaQ2NApYVsDNHiH6BegAbD8gI2ZPoVuWkFBq2IblmO99OD'
    b'60VQv0SFnxtaCKUNyU+i4k4/pnhmaveoyf727ljF3p+6l20/X5cBmrRSi6FCCmypzpCexmhzVuU7L2mvzq/O6GE4pORF738Jova6'
    b'T2vRkMnad13MtmbXeSOwJqk8gyoqeaEnwTk0acby71LJruFUYdCsIqX9x9LtoKpEq8Fhxoncrf19brwI3RwD99Mo1mB2Cg2dKNnu'
    b'00wqjnU0sqUehojdFdzZeJl/DNgyP30uFzmyDA07A6loNBjqLrEyxW3fZwfAS3D6QlQVbWQDqTZKfgOZDh2CKB3iGn1L21Lz4xx8'
    b'/bk0tBtTowa0jE5HC7phYeIDn76LmpWwMggjnhT+3GlhnH66iB7iebsWWs8nCGf6xJRCSAeHyAnTu3kQLvOa3ur2xLTQD6/ec5b+'
    b'Ibg9m76kgvVBSFOuZEvwai4vO0sPRL+zScIvj+f7ty6W2f6fj8DPYp7cUSs7k8saPsdVqyTvcvOux0NvCqlqOrxZSu+IhZV9zAha'
    b'oieAMP+KZmhZXHaafs0kRg4Ihv9NV4MSOTUs6yqm7FqvYnP6Bc43bub5vpvOQlNUcE0HySACpUbPwvF3p40oflB1cNmYebtkLY0x'
    b'hpZxS3Ibj+N5c1APoalEAzP3LDTXIQmnHztqaTnZ2dfnbLEyS47mnbKU+8PKCFpep94M8meVYfl9vnBAxr0QVquoFx2ibfpWwub7'
    b'JwmPjmEYH5/oMLkaPSXh2tND1lau/DjKY3dVhoPQA1vgLo6bLMgKPjPp1Qzr9oKU57I8yrVQqWW1rHbMcdzxOqRjyz03NrKNTabG'
    b'UtGcEGVm2WX/pcv+83hx3RQj05hUK8UAniUMPc9jfj7PSu7yHCC9oKLAMI0Aw7wo1q4C/dOiHhdgi/GbUR389cw8erIav9orZN5p'
    b'chZaZNWKDV7hZ2G46hWLGQCfYhtiWqPNQt7ZxH6ccR4kt4/fa8DxsbMDZ4J1ggNo3z9PxP65fLcVSxdfLaMs1cIF1aKXE2LiUPjg'
    b'UHg3ekjRoqPHZ6Z6d2scTv1ifnrxgpfj6PX/Y/Sij/3tXgFsTQFKEwV4OXBSy2ma2+VcDyuy/WJWDYi8ffwLUEsDBBQAAAAIAAAA'
    b'IVzxKuvdJgUAACQOAAALAAAAcGFpci1tYXAuanOdV81u20YQvucpFosWIGuKku26cW0oRhI4vSRGEPdiCAK8JlfkwhSX4K4kC4aA'
    b'XgqkKXLpOUV7CNCil/ZQtD73cWr7HTqzXIoUJctGfTCpnW9+OPPN7K7juKT7hFw+IoSOFCdK5yLQdB9+BzJVmqhxdHRMuoTGWmd7'
    b'7fZkMvEn277Mo/ZWp9NpgxzQAB+M0kALmZKcpyHPnVgq7ZEsl+Eo0Mojiic80Dycr71kZzzxiEyPjcQ1QZRuo5xlMbgNZTAa8lT7'
    b'Qc6Z5ocJx18ODcWYuvtGwUD9IGFKHbEhx1gzJvJWyvVE5ue0jlJ6mnBfcf06lxnP9dShrZZB53KiaBWvn/A00rF1UcQUcxaKNFIP'
    b'C6tEr4isFNnQBjInTuEiwZwQOSA9evvt+5t3H2/fXZHr3369fn8FwdGb7z/e/PyBXP/19vqn7wi83v7w1qz/+Of171c3v3xTYvtl'
    b'NsvYtdAJXxO4ylhaRk4KtK/5hX4uUw0A0DShlYD5x7Esg3I7RsGqz2opO+Phw7IFwBWJglVar0AQs1zfafDo2DFshYQgK8vaoQ6W'
    b'/KkGbp+NNHfoWPDJM3mBqeuQDtkEIpt/63SynCuej/lTlQFb3zDgOuqnMuXr1FguWCsWYchThOt8VMHNNwnolouv5Ql8lsBWdATZ'
    b'IP6OS9pNMpLPTJB1ZSVCjpqx0KiLjwOy9bhD9sjj7QVkxnSMzE35hLximWNjmHctg8cYcumIsOJOjZm9cz71SCJSrvpIUGOvQpJC'
    b'5IPGIQtiB8UYET6Lwr4USvtaRlGCycTq8mEWMyWw7cA46XYhA6E7J+GsxqZ5mBBMCul3oF09IjyTgCbXEz5AkqDIGKXowWSIPJMy'
    b'4SxF9R7K+3NvheoFEh3VD8jmzg5kcffzHXCioa4n1uSJA6Zcj0yxYLZ2jmjYKT7/fp4irmo7k6xF+oQQ+ukr8snlxQz+FYHMyHN4'
    b't2Fub2Kxv/iyU5N7dfEuine3UDwFyQ5QHd9O13k1BUPPRZ3CiFcWi9rhbDACCuaLJTFkES/W0FnBRTvwhK5wQwG21/sfQ4klOB4M'
    b'4MV2WUsFDDgWtWCLkue8ylrRdXYQobG5JOd6lKfGQX00zduqJKtlk1sSVmE4uOgL2K56Tc4Bn6D+S6swy/pubZzZiEx47tKkN+w0'
    b'gx4TDcr9lW2HWUQUzg2PDFiieL/eddaYZnr0wH0J/wr8wsAtSi1HOpBDrHa9exarbjHNwpfLtdobiFCm4jDJZ6dLERT7sZbZQnO1'
    b'Nzsb9FO63/jKUN49+x0qsCjF/nnfNofFG6XrjCHH0qieMmO5sSVOoP+BJG++2n6RwNNmwJxrVM/mQGcmC4OU9uvfA+4bxipWikTD'
    b'+SlHNs7nlZ1WpiKYIrslbNB///hAl9JqqQcJsymxX+zu15lZgFfO29UtIuZnxdqkk2JtJqGhtawdLQze19PM7PJWuihcPgfYcBq4'
    b'Onlqk7jBHotd3pRxQ0daeuQYBGlkG96kuDysuo25bpKpuusKf69fY4MuHoOtb3eDkn/+JtXRj24UHnsoVwfIpj3DpQJYnfsWgOMa'
    b'sJl4PKh1i/fortiaOqt4uhD2Ip6F4eEYwLjj8xSoTIcS7hawwnPqOW73yfywYfUfZgA6YcwbBpYLdZeJARBU/U/3Z8moGfnDHQeJ'
    b'CM4L7fKus+S41pXGTHmUts9lr/VLjVUsz+QeWisvIXAJ83OeJSzgz2ORhHA5c4yWAWCzV1x+Da0GR8PuZXGDm+0/mrl4TvwPUEsD'
    b'BBQAAAAIAAAAIVwTUhlYBw0AAOo0AAAQAAAAcHJlc2VudGF0aW9uLmNzc61b2W7jOhJ9D9D/oLnBBWJAcmuxvMhAY4D5jIv7QEu0'
    b'zWlZ0kiynYyRf58qUgs3OU4yD91ty2SxWDx1aqH6eX/O8yatKS28tjwccurcMtZUOXlLWJGzgnr7nL5uSc4OhcdaemqSlBYtrbf/'
    b'Pjct2795aQlfi7Z/fCBVsqxet9cjjPaaiqQ0KcprTartiRXekbLDsU0iv3p9f3o2Vk+SHd2XNWjRi/3jj+2VZe0xCSKQ2k0PQvi8'
    b'I+nvQ12eiyxBRUntHWqSMZj0kp7rGv79V5mXtSt/mTk53bdOW1Y/4+rVCebwt/uV2Xym88nZNSr/9cXH6V9aneu+K9u2PH1j852A'
    b'b+z/OyooEgYdJCh4Na0oaQFy3af3p3+eaMbIy4m8egJJqwWgb3abN4BQVhS0vlUlfGZlkdQ0Jy270HcTmuMgsmvK/NzSLRxFsoHl'
    b'uVaJv90DZr2G/ZcmQQCPJbyH6BIVyTJWHBIAr7MC/KMDsNaryIHWo9txf5twLosbor8FC1yN1AdWJL7jO7hYigZLnrMoSymVNYuE'
    b'5w0L785gzMK5obbCPtHSovyurDNaJ7AvB3bPMuc5WiyW8U52w+cgCHbhphvr4Xmem2QxarNbUrJfbDmv9K4s6xZrugF9KJoF4RqE'
    b'tfS19bgpeiNwERdSMwL/FucTrVmatGR3zgFX8L15f/orIy3xGtCceuWJtX+PFi/Kgv6DnaqybmH++9O8PkQeKOGMCHHHZ/uanICf'
    b'hEKg2kuwWgKe3JTk6Uvg+386npPm5FS9hPh4MQ8vV3cFJpzNZlbZYoOdOcTMCLbpxvPF5ejGADBl3hWMC2f927mNhhOz0HxuALOu'
    b'bhjgLMskdjr0uoerkVDxs7xIt0lJMV/++cLoFX4gCGfn1uNaaLFAJUBx5OgZgBH908StJO0YmFsJAaVuNF+BHETjbED3lBa/MnZJ'
    b'9qxuWi89sjxT3Ulef0caigAcPQeHeBihEvxrcp9z7oyvrXPrXEEeeSoBV4C4ZjQHHMG7bYDscFP0sFGPA1euyxyECzt4ggETPEHc'
    b'xqJjFNsU2C1NW9fyi1BE+uVEW3AcT8zoJqp6rkc9vV1epr9RW2nZfVm2iOh+L0skefiDsVtlR8UVUgj5sGyK9DrsEdl1JdlFIGPN'
    b'MR4jwBAYDv4tgym0+AVIcUPuTWGseZO69Lz7wM8cIeU8iiP/Lo5ksU4lb9B/N8zPin05GBAM56xHdseDVnygojXkSydSpNTLaEtY'
    b'7tymosTaZnWAJCZ9HWVjvtYvGyr4lUe3fB/t0bn1JL6yiU5pnlvIrfPtCH17gb6tAkrFxvOFNWi5EwHbvCqE1CNfUpKdIGx4fPXB'
    b'gjzP8FWh6Iw5ZLblFaguh2BT0FznsQ0HGjJQyJmsw1LEsYSczpXX3E6XnJJK99lIY9ocoJrRhse6JCF77j8SQkJjPCRK1Wj7Tq8F'
    b'VwyNGi51kKMiPKn2vLLe9TNEuNgIX9r45hxEuNNcDvpSa24CnBZZVsrpgRZZ01uT7yFSTgkGXWidsRRiNdBFt1mOOSWHCu+atjy3'
    b'1blV2GnzATtxY7+ddmV+MxG5mGPUwsg76yoO+4+K99UUt4EABY4AjW6HmmUeeB5wBpQ/kPacT0WDaQKkny++G+whie2+BZsQDRn+'
    b'OeNI1iifFbC7RiLntj63RwBUnbmGAubjMjvD411dXhslewE/So8ARRhvxbsAg36qAJ6UNBALhhy4aSFPTrnimu/LKgEd96e74sxl'
    b'285AiAIBjkZTB3I+UEWKoyOjAf1zICcUiRmOerpLjnOekgQ6XoWVfxm8/wnaV3hPKCIiZ1k3N5m2eVCfHuvkZEfzGw8iGauFQgkc'
    b'oC17uiPGiOrGCPHpU3H9mSfOsCE7vkWp9bJwFaALXItDWHF0IW0a6BKiPawhKucYDTzcE2Y4hL/+yULNJtQY0IkDw/XW73Jq0GC+'
    b'DAEGa56YigMUcU6tSOZhaJXncLRoZBjyjW0QXTo7SDP52brWnzoe03jPOrQ5kTyXR2rwY6QnVnswW2J08KVgJpRfYzALxyxbyi41'
    b'6XtWoFCAQef3tl9vtoQtinsLTaxtX8kROU0jB8RYX5dewEKQAE0kjv13M5aQguRvDWuSI2leLKv+VVa0+HumGlauGifMw+VZZHS/'
    b'w9T2xTJmNiX7mV5IfiacoUpQBMuSPkfoC37JJPQCjnmEalbLwyN9FA8GrvJIyiet57ju8yF56zCvSwwz1/b0eFO5RXJIlLdRa1WY'
    b't6sp+Z2V10LJIja6/iLV4GDE0KGHBclq2E7gFn+GOEYHxPSHYzPw5GFYJAxjkR63do4ERnSCuR/vhx6pobBF8q/mfIKDfhPEK2Ql'
    b'wU8v2KbnuinrpCqZVk/bxKiBX5El1AV6ScKfC1udbZe3Z3nbs7YiMBxkdIELws0+gXP6UKSWtahSldoWZ1fHsi1d20OeAhhlB2a4'
    b'biAKR1+Q3as6IkA+BXRziOuZAheP6YG+5JllWoavEhQfVNPmnLdKTeLfwQk5wy7gg9a3GyoeXS8hvoHoKUcHhaCFyQXh3M9SV2iF'
    b'yP9zSFRFNLclqRVhtbejmRYTYy6BZ8w+z6elwwgixTzPApcnUimuroZ0GWtdfqMUyBq5dzjiWTnEdT2fUOrnHPDZYtGIR2vQpZKx'
    b'5liFpkeUqKUAY+m18sfyAXuBtqWakbn5PYbULwIqV0ka5vTtmlt/s6IUtlqBI403E0FUoKI0+yAB7HsOmtwaocLrNVlhVMBZ6Dp3'
    b'OU0/cNNHH80avEtwZA1kpW9y8DbkKSOxJL1JzhstTV0Vd+tL0J6YQq3Q7Oq8Ja/zsOCPfTUi6Rq4msHPyMD6BvRT4YMcBbc6unhS'
    b'wts/sqaODlgIjtkAolgMUVERGCA6kqKgah5lWLmtSTpgOxBdp8HKoW/sqbOGcB1FnVAXDeVMKVWcWA+ZpwZBNM3L5lxT1cA5O7FW'
    b'LaV8LWOPYqNxYFz7AL2Lex8bJTofcCJmq7CKVL4LVlQz0RNhxX1BwdrndchalTTH7+/Td1VPjmO5OVAAHquXNpFyvJbrrAGnsmjc'
    b'QEEuDrlHDnJwEy1xLVeSJcot9EnwKxxnrsDpTC+hhh/m/zkzClmDiAt6dSTrYrZr5DJfDjhdw+N+uRtq5a66WAeHsWDgua+KF1I0'
    b'V5M5LEOc6qYCfhErq91NSrWFH8jn5H6Mus5DfQDDMFo1y9Px7CNhMFW16GMdEzFdaZrwERB769a4hJDl961Vvd05ZDPheq0Ghq6x'
    b'2vVVOb9oKt+/XpDg/GEnSpyiIh24EU0nytc+vTAuOmfu9AwRqM0pjx7Jgxp8vN40gVgzNO4raz3K2NOzBc/qN/z2JzYCO6ovOyBP'
    b'U96fftwvVpKkK937G/rRzbsHjdEJ6lDPq2y8cBBtAstxTU2Ujf2JaVKHZGLqVPDjx22V+kjHpGOuyYbJ/ws7+gp9DB0D2IoHfocU'
    b'mfMyvkywic3QammdaO0qQNFC6mLxuxDsYYnmnybrfoPFWEO6WAm1NbpO2WJyFaj9phfCrqpxK7rhqy15lWYTa2/p8CTVaSD04tW/'
    b'9RWEkF+WYFU0KbS7QFRFi3aO+uxI88q1nA9Pk9UfhqaRs2eHlFTiMtnQMBobthubhvQVsMRsM6W9hdZzEKYB51YVEwGLZt5v+mYR'
    b'Gwy9WX6j/eA59IZ0rL21TfcmCMhcGTLlbqbauVA6tnaFpMm2u3a0jBvxlSPr5L5H6tzMy4GpBXuSecwn+Ws3Ez4pCbO+KSB8Io55'
    b'sLfN7knNmLkU98KDMlqBEoeTinQdvkmoridPUSNf5dpYiEDICqwLxCoVRqdcLLFjWeMbeLwRmuTwpAE/ohpHGll0Fwx4AvPJ4PId'
    b'udK15KPtV31JHtlF5it5l/p2k/KyxkQdJtddau2ryDoG0hmHRv6pJIt6TqLfXagvLxjNs6f3H/fvD4RxO4YdwvYQs744mbPStyZz'
    b'Fm2+KkKl2k9cp0xKFKmaXsVN5Fp3JXPD2nAsJR1TuZKS0E04Su8On3RBKV0SeVEcS9mSRBN9J+J+MXff3Sd2pFwBP+LNXaEZ6RfO'
    b'4ncPQ0somhuPrIjpkX6/8g0PqvKy/SqAu71rSPhhNoYWoX4cap2i35hODhxumNQ8YnnPerKilrebLKBa+iqo5BTchJpv7O1a1r/5'
    b'fyZ4CB59sy3mKZvlKkOZhddNCb9yGe5d+pcqeYNebiWILoL+bpNsKJnxXcnmJcRqxID0Ts/4prMKv0l5t+GuLthOvqEidzusrRHu'
    b'HXe0nmzr2XYzqhSqKqlvQ267zp50wWgV90vq6ewI3s3jNYrxPjyHgrej7ZXSYjgO8T9WTLiP0rsm4XBDqbWDbHP62xK9vywtQKou'
    b'8KCL8ysSows5eeZouWiwjmY0yYeDKTH9hdjoa6HW+lVep5fG+Xw59Q18fZnB737NUQYPh9p174jJn4tpmplscj7ERgaX3++r6dEa'
    b'CPR/UEsDBBQAAAAIAAAAIVylvZdGBgwAAO0gAAAPAAAAcHJlc2VudGF0aW9uLmpznVlbb9zGFX4P0P8wYgCBjLi0hKBNvBtKcAIb'
    b'DVA3gV2gaAU9jMjZXUJccsuZlbzxLmAUcuE6DuoGdmobUio3bpsWfXBjx1AA/5o+aqn/kDNXDvciGX3Qajlz5sy5n+9wXddD4Tq6'
    b'+RZCzoASRFmRRMxpwXOUZ5ShOI9C+Bv0SMYC/eVySvg/H20PGMuziqBD9N6Hw49j12kP0pRGBSFZg+WdTkocz+eMWZGndPExoIgT'
    b'loAAjsdFSdrIXZJ3odEILWkOHioIGxRZJS4esLyHWRKF8Bl1r5I4wa7j9pKssZfErNu8uLrav+EhnMVIrHZJ0umy5k+t5bxIQBLM'
    b'72+msEIj3CeelEQZJaH9FA+vgHb1e9RGo5fHpFkprw6nhKE2TtNtHO2E8IUSH9GoS+JBSmK9kGQxuRGu+qhfkN0kH9BPcYeEjgN2'
    b'GxQFCBZubvmoh4sdOLO5VQmVwZ0hJSmJWF6E68a4vxuQYnhdrbuawNKmDxcUlTNAYsyI8ofrxMkuSC+JgiQOnXbCGuLJacnFbhLH'
    b'JAtZMSBqhRJ2iUEkgcuI64CniOM7nSIf9IHVPBJcJLiR4m2SAuHp4weTf71Ek8+/LQ/2J08P0OTFy5Pj57YDuG0WSiwDBSItIzfY'
    b'+VQsYSlZSEb7OJM38zsDNuyTkPOV3zSXltyE9Y8gNLmTnP/94b7TkpT15S8V9RkWKA9flkf7SBoCbhdszqCffP6sPLxX0QuV5h5I'
    b'drkr+nmaMKLUEu7A/T7JYpcLJg0ijOe1dKYFuM1I4Qpiyw9dTK+YKA9dL1z/MAdv48w19qyyQNmUZ7DZ3SPbOwm7MpemSrJAJBmh'
    b'cDNc3R5kEU9OhOHfLvkUZwSqGC9hSNUDtCD4nbf38mIHXBoRtI4Crg2EckaaWc7cTRnHWypZx/ZNBQFjXoWco+YmmYFBOy8u46jr'
    b'kjRcJ2lQkF6+Syyzx5jhBk2TmDTyXsIcz2vVcrd2DRfoOmHU5ULpi6SloUSGNFznG9MZ7fFykA359qWiwMOgXeQ9d5byUpoCsVBO'
    b'cwWtQldEkR8EAa8gFHzo3pRL4rkpPoN2kvIAUO71xooN3UvAM/KyJNYiA3sMzcTpkwLsA8JFRJQMp6m2jaM2QQLXmfz728kXx+j0'
    b'3v3y6CE6Pbw/+ce+43f41tu8lKaNdprvge18i3zyYh+V+/+d3P27Ig1olBekQYkwJlBvterSFFClI6YkMaJqWyRZf8BoKFnJB8dr'
    b'zRe4/OrPk1d3UPnoTnn8VF8PqhK4ifuYW5P7hAvFfV80VPWD1b6IFc4G4mUqPrvvAolVL1YcVH59e3IEKkqJfJJaeo1r+pFdnA5E'
    b'25o2Nu+f0pqcsgF9BQI9ggIQ5JD2nmWKaT2PDk6/vMMtffLdrfIVlOIf9k++v681FmnZ2M5xERvnlJ8fnP7lEZInoSQ9LA+PjYVE'
    b'EGlbqMV+kccDcMt2ke9R6CqWfpWGlg4B2YWunfY3uexbQG5E3lrkLSiPRyD7qzuTv/4Rnbz4fvKnx0ohLRnwFMqcG2NAaEX1bJDh'
    b'DKdDmtBFUcaF1jGGG23o9knWQTFhOEmpVqlV01r6SGlkZThfn81wwVd7GKrcpqhAiSpCwNy3wo/vwVc4cp3viuhqTUm8SwqeNpXQ'
    b'asGZoVTa0FCFfqWgCny40k88efumo0Pk7g9gYt71vnldPnkA3f5WeedR+fgWpNez8vm3HBE8PDh5sc+XTp4flPtHztZmsjUlrLKP'
    b'Eg5taN/vvy73D1SmgtOfT54eOb6iEnmqpd5CTaPB/ARLk+zsOlb+/j8iSQ5fQ9CfvHjNs6D86qWOnTRrUMaP6yA7vf1FeffZ6d1j'
    b'VKuAFn0+YJD2VXJJk4EqQMYvAFw0eXpoHQD0ElOTW7DQTShExhBSBsdz1u0l6LhRmtNBQezVNJF9ywR6TNp4kLLmVNqN53SzJAMs'
    b'JbqDz3sNNT1NQVm+Jk9L2HsVsy5Eyg131Zdfk8wVO1x9GqQk67BuY22qiXXzPcBkewhap8vpNsWRLdXPfASQu7YftFMM3bwv4Azv'
    b'qR2iaBVfOFBr7DeTtrvErwkA8Lg87m5C8tTx1XSj9x1Ht/qgP6Cckdcaj2uSizYb2iKLFaj6yFmRiq+sefB4AZ4tCyiTtV0J9KyG'
    b'sRSGgoWHZrbkhjwqACi4G2/zyUPaPgxXJdCcWa/ZXjGwkb+YXPQ6AIEoxZT+AuIrwDFMc9Io/ESsoZUdJjBPXONdy60DHuilFnjf'
    b'zuMhHxM/zAciQz9K+Yx2DWjcmkXbec7sYWaqv0LhxD1eFSUdlKU34ClHxCo2uWSBXPQlHxAPxoBeQ+ywvO+b+wHV5inUjY4Ctmrh'
    b'5+L0+h5YGIIqyTJSyCWoW292ForVqpJS5aE7y63xrgehYwRf86XUs/gWRv/f5tBSOIIwwLNufMqGEE+fAVUoqNbD4OLFiyCv44As'
    b'1yEPso46P8MeXHxdwHvj46mxt+ZCPlXXBgsXcpjc6KdJlLCQb49Geoy2D5JMhq15B6DHhtFIn25pxawYlS8mYEztvAvtChJX8VHW'
    b'lRPevGEKkohSiGlfKa8vqVcnBWvEu4I5Iw1aXkZLZwxLte0F05J9XYT73OShFgYc5GpjcWfp4fqfX5evnqHThzBoHnAHWmJysitr'
    b'a3zyLv92e/LNPb4PrWe//O6lOq7WvekNx1QmZbZ6aVLCeWh2V+/pkK7mrTlvGao3Ia16pE6nu5nwgloR2rDcLye2OVUKmaxYqzmU'
    b'swvt0dPovKQiZzRaEgNc9XLKvJ5S6PATjgLnzHLng0LJZ4cMQzVzrcyZ9GaB/oZA+htOtdSE/rTi2gJtGDioiUYjx6nUs19IgTNB'
    b'BmveUzWbK/yxaBtKPGgfU5hYhLR9L1+weUOpwQWjv05Y15066xnctYHOnXXnGRNwjAB8QkbR27UZLTSs1QfZbbmqy5tI90FUf00H'
    b'NtHrsnlaFlkPV0Fqa2FlDRid7zzpf4XjAQ9GeY805CQFUQEsOZvVCoMJX1VN9YPg/fffm3YU7+hh/W2DkbvtWv1+fc2bwnECxtm3'
    b'8beauA/VBkqvsgpgJ1csM0Z6fQbAQn374H39bWVlJni4vGEluCWQ2JINx9sGhLuj9/S9psUF7/1MIsd2moMQav8dweCdtdXVVe+C'
    b'+NQMdIorQvtStfRBCDztW42NVb+VXfk3Xu3xVzlA2NXZTqj7nmmEAlnqZujdrPqiKHQFgdCg7FKW9MRgf4XDF9e0UwCUMxcw0ndj'
    b'kjJs36AKpnJqrTCdA7xXBC+/zkAgcKupazUFrATMd3kXaHl1JQBFXCeCTrTj+Pz1oBBPHBdQ83xahfVVw1hIj+kwi/gho7NuemCG'
    b'+jv3VuWDljLEuIYiFIAMlPGrdjsa8WXZhK9Nb9aQyI3Ewq78aYqJ3c4v17YlG1YMTXaALovxwQy3GXDgIbyHEylTEIElDDcT7ASs'
    b'IsJk3itX6w0GkAjrGJb8wfC0ZnHB0FhdRLIeqK3LFipl33nhAgIsgioaBENMDiM6YjliXaKBSwsljKJ8L+O9UVVZQ5Px1zUpUhlq'
    b'eGsUIn4AcCbH9/jg/uR5eXQL2aCmPLwlZJg8uj+5+wBdplEFjU4fPir3j8snDwKn/s5gDEgMDGgFnzDDuIZ+VeaIT2OO2RgHjUDu'
    b'DJApX5fjqPgacBwADfay+InKWV42QX9GzI/PvU/9VGeusyJbttFQ3g5tGsYngw/kng6cjeBMNLO8XEfh/IcGnGS0wuFeFQbz8d2i'
    b'Hq+vMCN8DjFQSLOJrwBeJKknHgU0UnYa11rblJ987sLzjFdFatTFGWAWX3PxWmcck9l71mG4VgXw7GnAy8lnNeqFpDBZdecyr8am'
    b'OVV2VhWrVLwJvfnJyPwCs/jnX0MiwSd/dXNNKPjJNmT6LlxQq/TnBhIHmP/3RA4oDY7/ctDbhnsXjcSj0Zq3znHCTGoHuZTZNUoZ'
    b'na4O5I/MRquCRHkRU0s1tRJQwHzqIVyX/1X2QSyL+Wh5eUnOSUb/GhnkW+0ZEC+cnPf7/Juo4N+kg20Gx5o8I/yom6QxN758xHpO'
    b'plPPVwRobW46cpZzfIdnnrM1Pju40xzHc7OoDapCneGvPIcBZHLmVkS2EmOPf/7krR8BUEsDBBQAAAAIAAAAIVwYj37GOiIAANtX'
    b'AAANAAAAcHJvZHVjdGlvbi5qc418a5MbRZbod35FUY7Zlqxqdb306m61A1iYIQYPBObD7ioURKkq1apxSSWqSt0SXkd4BkN4Bghg'
    b'Lh6aWdtr4sIOs0vE9oABbyz3y+4/mY8t9X+455zMrJfUhonBqso8efLkyfPOrN65rKx++9Xqu3v0c//R+W8eKat3760+Oa3j7/kn'
    b'J8rq4b3zP9xZ3T9Rzj+6B23K6s691e17yz+/hxDL354s/+2r1cnnq08+VJZ/frD67lRZ3X54/tb987v3lu9+Xlcu7zxVqVSV7oFy'
    b'4ylFUWcxU+Ik8t1E3XsKGtxwEifKdOTELFa6Sk89e3zn/OSusnz3P84fnKiaoq6++8vq4W18Wr71u7PT31Db918C0Wp/L8XgzSIn'
    b'8cMJ4mjouqY0G/KfRkPPAcZTxryXpwhLExqaYgKMphh5qMCZCHpWf/wI1k/Tf3dn+a+/y086ZE4yi9gv2YLDPutEEQtef42Npyyi'
    b'rtcNHHnVmb/+4uTXzMVZX38lYnEMfes915A2bH5u4Qbs9df8Mdsw3UvOgAV8wuXp6fJfYctOvlx+QCxafXtv+d6tdFPv3l0+/GJD'
    b'+zvvS/j8tp+d3s5PNw49FvzKGRMjbihesquoZ1+frh7exV3/6hGMj4bQtnxwb/n+5+cffLV8eGf1+8/Pf/8YesbBFLquvvSKqtzM'
    b'Mz/wkwxl5Ey8cIwo3v0SxerBbZAzGBwv4oSNYT9dnPKb2+fvfIutCW7x0GcetK4ef3v+6ccF5P54mqEeM2cCYOcf/O7s+4dnp39A'
    b'kpjnU+Pq849Wdz/ljUnE2Pq6An/CnAhBQZZP7p7/6b2z72/RZDDbzo7yihM5QcACZRqFYvOU64xNY4UdsWihzCZ+osDilGTEYArn'
    b'iAHGQ+Bo4OEvQGNHDNQqXuQcY9sURa4O6IezCUeIPVcddwS0gAKh9qTqwmeFhVbm2kJ7k9Sr17Rr89ricr2pa2bH3p5frpt2Cxts'
    b'ffvNy/WOQXub4gj9SYK8csMw8mLEwJ/qY2dameK7mKZSr9enVWqedA8m9SR8wZ8zr2JUq/VfA5aKqqnpo6JW87MMHZdvCLUpygD0'
    b'fLenXjJ007IsGHhJHxgNk56MNrTZ+GR1GnrTVvuaGHXkhwFLcJzVsAy7jTCmYTCrSdC62bSG+NTR28agk40DKWIBDTNsq9GiSVyz'
    b'Yw0IQdOybZquxTq242bDEubQKNMEAII1bHPAJ4NJO7ZJo+yB6zrZKM+JrtPSmrAMg2B1wzGJWMOUbbbRsJt5Ev3DCZ/N1ltOyyHK'
    b'LLvT4CwZNtpNnWbrMIvBOBp2k7M4lZRpGCwqfPc0ZegHASlLeJ1pyrHvJaOuUU13IGJgQybK1j4OOqTBKAhddavGnwSiam1LJVzY'
    b'g7/4zrFiC3/K2rb5RNBDD9Cxc7DFybxZJPbYj5gk1g2DMNIEjRqbg6p0VfUCYlEpfwK1k3DC8pTSHE8iVNmq0cy1rYtIHoRzrmja'
    b'seZpIw1ME4t8J8gI5dLeS8KpFvse09jE05h3yPog+6QDPTmmryn/0J3XjrV/7C5qnvZP3Tdro73icmk7ez2c8Z/6Wu8f0t9/pN85'
    b'/fY1nAznqNbEcEWOLELy3zcFhjdhJCdx41A5aXkoLR+GyoVVNzIqmQ0YcAqBkFvRhZyaOqDQCdvEnQisYbfiJBpo7zTumjpZt2ei'
    b'yFnUh1E4rtwI2OQwGe1S/02t8rrmV7sHN9KV8Bmcrn/5qpOM6q+8eNncIdi9FEQwugezLGoRh3PDuOJUtTflewzmzKn25aCbVfkE'
    b'9v81tN7ARAUEBxYbKwOWHDPGzXpyHEJnMApntERhaMMhdQqbyjzF9SN3FjiREnMHUn+qSD7yoTKvagP+BNOkFHAQNwrjuDuFpQvp'
    b'i+davOh3C2Z7TywVfcHleF6LF3s3i2iCsOvU/YnH5i8PK049Yt7MZZXKVHsDuEpzVKbVff7wRvXKdPeNaomQkf8TMBxsxpAX+YEm'
    b'xKKn99NHq1+tcdl0ekHY1wbi35Hf1xz8NwM1iqPS3SaLQ6INe1tvNGiP620A75GkllrzWLR6W0zvpK1mYZoLDEaQCIsRjxwP7NCl'
    b'ge42PFNdMxnuXHNzm8b9+V7Z/qGwBExx52TR5mi13AU9L/A56qpGvZnZa5r0CTbYheglnEkSk7mWLLTETwImLLITgFvqqnHiRMlF'
    b'JIPuFonWFOBmlw/tdlV4Ua8k85q9m8y37bUVHSpu4ID8qsFk25lMwoTCd/VgfwrKp3hd9SpfqMLXqLyUvlaSRa0FBl/5BRjuiVf0'
    b'S6m1D6eO6yfAo3qzXXANOwc/gZtmvZFxU+KEkQkovELDEhpGoxIahV2wEncURthIfID2A+hHzta29ncQ5GB/57C4K9IiRuDXelv7'
    b'8VGeNWMeAKoQA7HjZ0OYWld0pd0xFaujA6kQGHVVf3yoKg7Yz+0Ac4Ouuvw/f4VMSYT7q9t/hRgWAv56Gv/fe7h8918gZYNEDvK5'
    b'k9Wfby2/+EFZ/d8fVg/ePr97cvbNQ2X50YeKyMV4kiDBCRtkd2lmeFtZ/feXy68fIswfHy0/g55PH589unX29S0YqUDecfYYssJ7'
    b't1f/dUJp4jePlm+9vXz3DuaHsOEeG8YH+8BscAGK79GyR04Qqsjo7ab+M2LzdgsfhPM2TXwZMf9wlMCbDW+Agf3cmcUxxPjPBjMw'
    b'q4n39+zIJ7Hqqhbu3g6f5GCfx/c/jxzPZ5NEThqBSrDtQ2gFbDG4VwX/2abtBw12Oh2IxxAP9YXDYcxgdjAdahGwZTkdNlwDNEpg'
    b'zSHz2IDoKtJzsI8PTlCmbxhArLN9GITHG+kzWhBcumKSTPxb5o9SorcgVB2UR+pEWpEUaKDt2pLx69Y+CwJ/GnNtshttrkomRLtK'
    b'hC0mSim0QJQvNWoWBZVLhfVU0VIJVwvu9RooA2CkfuUw8j3KpXiorNAuKZhtkEP1ZfasodaMp5hLIbTnx+7IiQ6x3EAyEHMHOwyj'
    b'ChhvkK1tS9+b73dbbfipdc12letgfTqLR5XUZ2yDZ9ApADLoqU8Zh90ETmv1ZkPbyjgNecGW9GxymkUXEOwt9rsG/sA09qZpgBQw'
    b'oThNq23S00+chtsOYkkX0Bi6ZphtDT0b/cpnu6VBCkPPlm5kz5atGUaLnht6J3u2EF6n52bbTp9bFozVG/y5aYlnsW/lVRFRWrrZ'
    b'mXJVVa2ZX49pkGCAYmaigfpfhWVKMVN+FKVRb1W1PNQlzxu2hpAXmtpWZk+5EG3HEK1NC7ulVIQdxkitRzgwDOEPlnxoyIeWfOj0'
    b'++AgNztzHoHlGPNTHLmVOfJLHdfDilDq3yBbpry5lMsYdTRLW9W9m1KDXhtFjCmR48cQaY7D2SShGoMDoaosS2AxAjqnPnPZVgyO'
    b'2WX+EULBWo7YIozq5W3FNMgGdhqa2e5onSbsv6Zi2qtClAp9lq6DukC30YF/davc35D9pmloHVvryN6cznBGzmkTGg1La7ZM4G/W'
    b's6Aeo6M1Ov1qmTiMQ2DOptbWrKamUvqfYi8vpIO6otmwICCr0dbWBmSWoqFbYCma7SYaCsPcbCgMS2sYZCiabXxCDW4YbbM9QOG0'
    b'NpAhhtod4FhTa1ikbW3xjMNb7cHQ7eBwU8g2h8YJTISGNfBnhO44rOkNOXQ1taUvTxmG11ECpnMM3I6F1Yynom71xozNUFSgOYI+'
    b'ZwISovhjByznmDlYqByjD/JmUa6EtVE2mlaHc0FDbjZtTcVKith87GyaF3aCMAEXYEMMW2vq65uxzram1UBWGXobOQEvzQa9ICva'
    b'HnOGLVD9ul3NPFU+ropdZ4KxmUh7iQAwenqHkDU5stwL3x0OJXbHbnsmowJSk3kWa6qULGxRfJfx/zWfKQNwZ6hWEyzaDbF4Rlo4'
    b'Do9E5Q+SSNiXkLYm9WIuVjw8tlkPwTcgr5FpLdCSDtIlWSaUkSQJPUATVqA1NJWX0XL9LWNj/5o6cqUzGzCgqHSU71tAhA2qutBs'
    b'Czme0VHqRpOQ71/fWhpgg7eyO234T4Ol4boKhNvovJqaRerbbGntxhMQljY9gJwddp0zoAWb2dEsMlNNQ2u1SwxsgGmwNRvNldbQ'
    b'UQgyQp4qZJYE2tTsFvpUeG7phWcIrsSL2Sy+ABRKkms7BmOouZm4ct6BnbXBScP0uMubLFRhh0C1WgVz+Sa1202ts2YuIUNFKjBz'
    b'K/monACvSR0JmuB9Q2vbJZ6BYf+pPENhITeB7ICXll18sbkJdXWnMSQb2LhAlV3nCAIJVOYUtamZYG10QgY2HgixxXMDBUY8o/Bw'
    b'e8FajjcEO22v6296OgPqmkCYgIrrKO4scY6dBWp2xAJYE+SsDiQkgQ+ptRK7ETsmyBHDwpbyJiSe8UY9Ni0UQlARE+0jsKBRdKnQ'
    b'YZCkdMT/L3RSVgN8VKuFLqq52UPBnrSa3EN1ck9mh9tMu9NwXGS03rjII5MGW41NntcyaTtNDSyx9aM6Drpnwn8o12TyUynico99'
    b'ZseU/XrqLHgv9KBV4b2pJymExLgV826vv0ehHXJo0tX3JhCH2/BTq6Uxm9Od7EDbZTOtFhr6Ho3m5PbandrkMvhUoNaoteuNQrWw'
    b'ZWVNomAoo7CLrRBKRyquNBV679ZgyAxkf7NRksLyLrTBiiCvwW6bYMVNG/5r6Rss81yb16yUyWh5Syb+QhojBqvJqZSJLhBsJKmR'
    b'3hbPFKOYbIhRtrWuOi84LsNK5yicTlmkcS0hzMqRH/sDiIOTEUTRhyNyfCFGKpE/rue2EUJXCHB7Pcw0cMlkVg1YUeGlZcgXvSFf'
    b'+poC7vY6jgUdgzCvgwJvWMXnhnw25fN6NoPyLXC0KebF/xuZyPIQgijF2iB/AEOG06e/PEQzbdviJzsdxzUhtEtNWh6JJZHoYrCe'
    b'IkMkhme6Nh0mtRudocMkCTSGn6N1LDrsGrgu4xGhXZoIOAWuDzlFqwcHUXgByRIvACZeKCM1Gi5mpBjZwtSwEqNsiHxQM3/faO/5'
    b'oGRCx+ZdiOxqFf9njerllrboWnaNNIYS/Iq/A83tvbJzomAeQgH/Z1a329Wv4Dmd2xp46i7MDllpu4VinGY8L0ThJNmmorw7wgpB'
    b'4lxnscJEtT0BwVIAgsdYXngMdEXMGV+c7QhGWUACOA3hz8FugnnD2NsGLYBcnZ4bqBEWj8nxGcJEerYxsrA5jIXBb1s8NyjxEN7f'
    b'NCwIAOiQr+00B21k6lqAATEURERtQgShrgVmVk7Q5s8NHTYR6OBq2XZcxy0mA3wviBFdpdfTNZ0qDk1tG0w37nUHWjh5YFSxC30k'
    b'1iJ+xFggSvUAmpLImcQgCOOuSo8Y2Fa2gQPbZseupuYE4XG1LdZGywFON9/MjCEZFKScm5QLAhJZxDaA3ZgL2BjKtlD/1UKdEznr'
    b'2J2W18zUTY61IDYwMfCA3bApDRQXUEh9Oh13qK8PatodHnvDZG08bIdB+VonP6/12p63PhbTziYmeBCeYBAL7p7XURUsn77zGR/r'
    b'6l57k5FW93fio8MDecYuD08IgJ+/866b2SUOXj+GHS9cJ9h7Cm8yoL5ScUBT3GQOMJMZnh07EO8c8bO5IGYaJigLTEjShsQfQ1DD'
    b'wfcEHrrCA23bBvSHmG12FR1wBSyiawbwPAHJcILncELe4MfxjOXeI+aGRywCdU2nGjqzIJGv6VxhyC/A9MDK99DUu7MoDpEkEGtF'
    b'73NUkZcuaeTHELwtEAA6Ia3y+b0EfCPKn8dTPEHE2PEnfL26nDFikCaDwfdedejUEhYZuyPmzYJ8U8SwSg9DX3D8IE8034tDhiuJ'
    b'WQAmCYk94MyvA+pocU00V2R/NRs4ndFdD9mjKUdOMGP8UhVizcbU8YjhObBzjHhKcHvi3kp6+hOD2EzTKyVjwX8vdGeY6dcB4fMB'
    b'Jf3PLl70Kuo0Cr0ZjdzGOrUUPn+oVJ7mg//5n8VKPCcBXiZ1sKzeoirkcy+bpggAk4KdmDE1D+FDlhz94rWrL0Hv1r7nH+UMDZaC'
    b'8cCg0BgnziFTFcS8TVvZVX0vYJvhtiEgFygO9uOpMynkEVN+BJU/NlH+53vl1Z9byqu/ANUD+IP9kSkAlOX9H1b3H+/vQMv+DmEs'
    b'zkhi5sC2xJuISWaxPL8Rbwf7PiDyBWG0oBT0gJsWSQSfLgZ1CvJRG0ji9iRMJDtEU3EW0AXPY4iDhktc9O+WIk9Npd2orW0C8TEu'
    b'njcJhpx98+3qId7d+/Lsm9sqYhM3++jyUGXijEGjfZLbrfIi2RSroD6emAk2bNVwALoAWvNWNTVx2FYkt0wk6E0Cq0aeDmZJglcT'
    b'FlPgAX9Rc5BT8DpOtMg4JoaKXaBVco51ubAe/O2P3wmSlLPTW8sPPqUrkw8+2t/h2C+YUuIH64qHEw6Ev97B6rPT1X+dKKvvv8Rj'
    b'N9xfiYM4m2c73Q08WJ6ert55X9nnGp/xD3uBY/nbjcR02n/id0it3CQgq7GHn0/yp//9ZH+Hw6Ss3toiVvO58JgKafqR5UF8z/IL'
    b'fHQHlnX+6cfZyjbK29a+w2O3dMHgLcHuCcTw4oZjJo5wy9oEe8ECqdoj6+D87ff5RURl+e9fLt9/rKxO7qwefwaaapWVi72xUbOK'
    b'+GFN4IUKa4T3g7/d+liATzPpmUURnpOtvv4PcUCaHoB+DhIyXTME4KbAKnH3lDdMB6tv7519/4PCb50Crg9Xd04kkUJzuZ6cv/ch'
    b'ah3Msfr8Vkmr8TA5JW0EcULxHNk020qjc+Exsrw1+slXq9v/mbsJvHr3c3hJmfvdveXDLwSF6gEPUTby0UULz6J0mUTp6q37q9+e'
    b'Knx1nPZBSjNFEgc6CE8OoxwpWSM2d20wjz0KozdRRfdcwVgPQ7UkHdRzUGB6TnISPFOJ1+woyfEG+RbXfApi5Xgxl1jO2+U3txVY'
    b'Cuzm2ekfuLSWGDhywD2iWduqFW4D5wwsXobayrMpZ0fLHEqNAdldkudBiQd4lTWzzJIVR8X4HxL90g0Fw2wqpqVusp/ZDQ9DMfWR'
    b'Ydp5e4w3RCnM2JGAUhRwFknJTkHMNrgGtFouN2YXOgmhdTnDIXROiCRo1PKz+5nVkN3Ns9N7TzIXUptT0kXDBqGY5obhiXUQ0s3w'
    b'g9LlexCLB1+t8FL9yfL3H4sr+qsH8hIF5Q5v/UY5+/ars9Pbq08+RKCCduAdjuVneMtDU4TPOf8XCcmvuK9BKqs/na5uPxT3/s/v'
    b'/kXMRlYsT3jgj/2cdaTXLMqYytsuGKiqvZKb7avVuuN5zx+B0XwJ2MQg+quobuC711VN4R8OyPzjCmQ6sxgvQ+9SW0VmSEXM4GCf'
    b'jNVHIwRdbONwcmBPRkAgYnACWUXxflTsHFEG86vZeACjghByv2uw/xA2YWz9YsLGFTU6tOoo5nXu17MLcRhWF7y4P3GDmcfiCuGt'
    b'VtdyEWoXF4ogz0zcEWQFO5eV5Wf3Vv/9lYKxNL+7s/zgtnJ+chtESVndfrx6+wRtOQ8oSMQgiPvTX87vPkRbDAJ3R3y/UbimJLYN'
    b'pi1yjUju5y5/I1Sd7AvAXkvoDmOB8hLoBm6DsTtkqRQUmTzBi1gpjwvzFVj59GZe4vBqMUFR1hiLQLKPtlkp7GV8wV5qcrl8kr3i'
    b'rqwe3lo9+GL1znvw9BFYE1BdUvO795Yf3lPOPz05+/r/ZUxXlNkUWMxeA50CjPK2ofhNU7Z15lGB1Q/8ZFFmI7ElHcnVtCo1ay/F'
    b'DWmsFx5vwDyFtY/wHE3jg0TBoZBgJuEUP16J0iQT5+RVg6e7PCevggFhToRgWBehTqlSpfJCETkpX4o4N5WolhSLFXu5wsReVpjY'
    b'yxUm9sqFib1SYUIWW0rFib1SceKC9L9YitgrlCL2yoWLvfXyAxaAwGJVNvGZ8Vx/nnBZyzGbZ+ZVmetvStmfxjH1aDbJXqb+lJxv'
    b'UTOE5pMc4TqexmIRjIEfGk5bmsOF7RJT1ilbBE5eb0o1LK05PRtCLOpMaEF13pqjXhCRXUktl4LSm8mctrrvxfVhGD0P6Wyl4nsa'
    b'zz5pVE8aDwE6hb3t+f1qn9fabgA0qP0sGe2WAKkRIW/mzHZaUsp9FEZR2XW2wCmFPr36c+v1a8//6trLr9YFINAHXS/i9enKECGH'
    b'dRoCfIPfbAZIhnL2lkLTPn7VlH6l1ZP08b7cDvGWCzDJQBaRVeQ3VCkuaJiBtyxgE23Vmoq5DcYS//O9otYq2dddNJxe04H0BkNW'
    b'332Mn+6VGZffpLncJaBzq7cpEO1vaU9gaA9Q9K/U6SMsmF1VyxfWnUHM62MkBzn+47uUjzr/zIA2Qk8RFL0ehToYK3AzChgF6n2p'
    b'u1xsResBYiqxX6DAb/HQE3x2CoHW6v6t0ueX/O6tWqPvEnscXR+YiW6bwja6kEuR29npLUWHCDUfHvJ4kUd7WLP4/RcIzxNH/JKz'
    b'HOJl2yOsrQwvINVg3IwIhf27v5MWN/Mh63ZqFB5fw7JR6Ts2KiXJUKKe1vLEbPSSVgylGee/wF8IB3mhD6JB4XCpb/Po1CtIUEH0'
    b'JmCy/hkoWfnifUseH7DhkBEXMF6obEQlIGX8Uwh7MIoJE7YWSiFUv/gZHahUzFlV9DFX5FepEDjcXd1/zBWR6jnq/36CnFHVzHji'
    b'bIUCMdpmgbqqrPWmfRwD9ady/nSBkPTI95eMTfntQl4/BD8n7xtCbuNeV5wk+/QR6dTwi8mJMnKCId6nkOfBjuBj+XamM/HH/Dvf'
    b'cChAgHnPyNa4ciOeDeibTsw1wT6njoLUUMKRPAwc9zpFesgG2hrlAgDenVdorH0BBc9du/YaHnT5RBLiUWdgSMCg4K1N0I2MXh/I'
    b'dybu2qiMQuGfpajmRxM5oEFIC04CVhhDBLVAcaZ9/H+prv4UjDTaU8ssyPDxePRmrlJfOLZ4JgjyPiVhUzSLqVHHBln6levFtjpl'
    b'kegzUtVGcnyUbFFKy0sxZ1EOrsqxgKo9k4CODcAvVVSqOcjRYFgRBPSJM4TgIciCWO6iIaUoW34RjvVYEPwcN4mQgy6ZotX9H9DM'
    b'Pry7+vMtJJnHhtSRy81VkbrydFZFcOhb/ekRfuKOCxUniCLwKzpqqt+DqyBSCsS5yXpGliXYMuIKCocrGRlbF5e63/5Mlrrz69vC'
    b'VWRrf8L4rFTOvw5BL8aL5ojjJw0s1Ng3lhLSjF1WnaUs7eu4SyLo76bx9MZyQW7s03zvMCoWTFp3aSIml1lI5uBykTaEPcVAurif'
    b'RFc/SxfpPT30LYDyZCUHyxs2A8fsDYTkywYhu6TWCjOApfCu4ZddFUtTdbWaE7t8QaSe1eCrqT8TdXhyRJTVXFEq/Kk+FA4Jf0mU'
    b'p6DZHDsV7TeRygvpfVW7GN0Lz7z4EqF75Zlr1zi6v936WN24cqHABXxqoYAO3hHvJzjJNay7y7moCI/hLLhPXkYvwaWR/wgoHoWB'
    b'R3RsrPFLyvC4nQb/gud7qWRsindLlpEr9VHK5SsQRxxTVJsP4bPQuFDGxdj4CHwRpZso/zx7gajmBcgrwdgdVYEtIqU5Sr/mN6tV'
    b'eH4JCxxMiIt6Pdz+5atrPE+jNyyXgEcDMkVOy0+ccCVRSnEVjC2kzXnXxIeHEMRGvFImMdX5ZyCVEsWlgUF4DGPoAtHYn+BHFhJV'
    b'FQ/6IXqQvc680CvR4IG+uI2dy+YLc6R/HSEljQrsR5ry68JOCU1fZzFYhg1zyBsb4M/SAo+cEvNhs1ZpbqdT8gSk9uvqZdPeK0Ev'
    b'iOuw1gPixxXF1LcrR9v4LdVlo7VTwT56g80zjPJod+zRX36Q9IGacCW7CoTlyUZrnA0W1MPo2hy0Ra0tcn8MolaBdvzw86qK+EZ1'
    b'g3vuLIIoJFGZ9BYK+/2tasmbe6rGdyP7CxMbHTTwfRyveUEhmf3CrQUprpzBuFU0uBT9qtzzYM39L4+U3AkNJVxn3/wgz8FWf/wI'
    b'jAymbzyPWn6Y5lF7AjOFOVhDw4JaBYvmbDxNFhiVCAch5KEMziOVwogcXMTAQbnsuZEfeGD5UNrXVLFoVHBc/rKHG+ENZXHfA5jt'
    b'H+VSc4AtBGj80IoMq6rUwFSnVhq/5pN2nw5k0fQX8NBHsIhDWMwX/x4zlbrvrRmVJ5BHB1h4SxgsCpjR5AmgA7pMjJWaJ+GDCCOj'
    b'E+Yui0DmO6P6ZM1zyoGCmtLg6AIflpWUgbjyhEKkZKYf8WJTv8BKZzplE68C5GpiZo2gUmEiMKkjG/Lxdd9USMv5QfFaPImtfeSq'
    b'uBAU5wx/HIBTq6zZerGnR5h4VyA+0iD/S6J4g7Oj2HrzNv3qWkUdJcl0d2fn+Pi4fmzVw+hwx9R1HY8AMdJxDtOtyOWKvetsoZFr'
    b'7GO2+PIAr4LWAWHks7jCCanCxEV7g4NklMWPE8pf4zOR7t7Mr5F/i4wOA/mK62uYyrZiN5XLmasytNQv6RoPOoo5Bp2cdQWyDVFH'
    b'oSZAH3N1lV5d1+r4HSapfAAbEHQPgDFYqU9GqnbD21WvWiBRAitBQLAzMk1T1fiHhLvqJbNl2Tb+iZv8p4Xqbr2dFjlpQl4b3YSe'
    b'iF9D23HbQ7zSWkJrpA2eE4NgRc5C3VUtxVZvFlmSOmIpdNwRT+mYu9dAf5n2CH/pVy/bliZWOxXBXT+1/xXhTaTxX1uW+FMzsDQO'
    b'uSsG0N9F6h5MN/7Ro2zFbccdMEfV8BPOXR76rq2+3kqXmVKfBoTTwt8zEX/eLCTZQvr4F6RAnTsXlPX8Pl4Rdxe5d6OvRbs+uOMS'
    b'd7aNK1a9uWvWm5zAKRmpK+ql4XBgt+lydbPJmkNHvVkKu6QBJyLoBWgAIN6Rt2NdNJvT+oQH1MVIWu6HxA0Lk/aM8AC+3IZAb9nX'
    b'oxXa5Pdo1AZbl598nj8hmeOtckzy8MGQiZpU/Xnxiu38gFLJ+X5d1w0w6XMIfJ6fT2FzJ4nvBBD+gHmfp9GQtYEQdxSGMXuFb0fJ'
    b'4ib4oTo/ScLME2bKnUD9TLGptGTBvAZMo+f14zAKZ1NZye5xPH1Zur4iEUMMuM0fi7pFB7l8KCEq/IWw2BlPaccRoMcPqgRYrQZU'
    b'5YrkhXHgXGDQenleSmKPIwbXXxxGuWBh5CsRQ+9WyR8oaYhfHhRiPluriRMkfqBXSw+FOUKS73QzxUkcBHzebkqGPOYRDfRC02jc'
    b'mu8KTPSCV5L9YDeHXFMmuzzZvimnKZ4DyiOtdYKk+5xN4pE/TEQ+mgtVi5EqBPvNajpoGhYO9niZOic4wBhe8sodb3JmFQUTT9ro'
    b'Dw4WTmufTkUxfzp60OUJOj8IvaK0QbSsXJVVnohS3rDxGFV8HCWq+fo6OaWqukAt9LBc/s651tLx/Y5iok4WGtcnm02GkLHFI+YV'
    b'zyfEdDl3nbsmvq1MWUR2BbO0SXhcAQ5cLl4I3zBV4SA/x+n0/EQiqKxRJc8WimWm0iGLHB374xl+eeFdjS88JS9fXt94lCFcDwP6'
    b'0O5naIG5a4tVCvfo1xgE6QIhEoorTvgh8pIXAIqXPMpXAFKplFVLLM6JIyh4XLvOcCO70FDMr3IVZHSO/HaydI2UtBfN9F5ePfbS'
    b'o3h5FHaDrxpVLb856WTppsi/T9oj+PTPRmnElA27yYvveX3MVivP30urxqZUlgplx/TwK0vnUy7s67jqwiLzVxBKdMuVrRU804Wm'
    b'g1ObW7rPUK6j8htduYVuXEMezZp67K0J+fo1kCfqTnojbCMlxHNhXvM0la5//NgtksINkmwnLvxoZNPdHyI7c5Av8U97bmQXQcAF'
    b'3awi7P8HUEsDBBQAAAAIAAAAIVxmsJc2uQQAAKAMAAANAAAAcmF0aW9uYWxlLmNzc41WW4+zNhB9z69Aij4pKy0rMCQhRq36P6o+'
    b'GHsI7hqMjHMryn/vmEsCbHbblyTEntuZM2dYl2ALLXwhmdLHlmulDV2DyOM8TzPGP49GnypB1wEPIxKkmTYCDA3rq9doJYW3juL4'
    b'sCPDgW+YkKeGhqS+phcpbEFLWW2226C+vnOm+CYMgvPF870I/3l7Q7Or38h/ZHWkgwf8Jy2ZOcqKspPVac2EcMdcsbLehDt0RD6S'
    b'8+Wd7NEDXr36BchjYenoX5wLDEBid6zPYHKlL72vLlrBBD4HHtliEYn7WAck2AaZONxX6xkelDoIhNF1O8Oiu87399XHpbhheIaJ'
    b'v3e/Lcua/lfDtYGmFbKpFbvRXME1ZUoeK19aKBvKobJgZi7av0+NlfnN5xrPKkubmnHwM7AXgCo9sroD9j4x8QrSDmgFaY5mDk0Y'
    b'wCJhBxZxYCUODQUWY/rOrYPU/wi2UA4paCPRS/v00fVwIMSBC8jJ2BeHWeAFgyFXuoFn9V52slZXU8CsYRXGNFjSKwId4t02WxBo'
    b'+4zND2IH2644KqsCjLSTSsPI3TyZBq/WWk4w7fJqR/q4nMNwBM8l2jo8kU5jVWFfVrifXhqrGd3snRvXg9Xyyp/MSOY3oIBbEL9Z'
    b'c4K/ZqwJoyiMxFjnUFx8SLIDG0tlLCd5vmShR3PNT41/lo3MFLT6ZJWsgJInhkkkOOzT4cTXed6ApZHLc+3yrFkFyiuiaXsPz9Kx'
    b'mR6Oywt+xFCOyUGeb7vkng7rvu251tZDoxl7On8umWE6w4/do6OE5wLSCyLhZwbYJ/0EqH2m1GNe/YvB7rDqdsGGw30a88H3WSrY'
    b'CYSmlxzUgF9Lili4Wr+bP6ogt5M2KFY3ODHDj97u7JqJ39WpRL5xit5Pihn33MzCclZbifwYvjGgAGp1/SXeOEg7xjmkiykbGUg6'
    b'Bi7bZov36ZOYcjp9qCZysJyOFdlFJN4vHKFm4GffpkvfF9TmB/0Iy3nQk58XOD3VuBASBrBYCGFI4iga5mAhdkcjReo+fJQ6/MeC'
    b'A/pUVg01UAOzm+g9zM1bJ2nJAwAfgaNhMs5f7/R3Ic+Pig+PimelsiiJ+QsFwd3j95QIpi69pkSufSN1jGQRT9KxlExp/jkzztql'
    b'zrqUR52NnM7OjP+bUY/QB2A4YdNgUA7R7E0BrbTBzJfsGayxOZHodfLR22AUaTei/6c9bp0O28fDDvU7J5hQNO61f1zLfcuCJxG7'
    b'51lrdvHuPpEJa3R1XGI/F4r9UygY5Pv7XGSmw9CdoFgioguX929uTZiWTPcbAx7fV3+UgJq7cSj0vIn37j2lnQvyg45uZUzb1a2U'
    b'+Af+7uZnX4kY/LR8du6FZbzQdfR1E8fGRXMYeomcBAsX5z/ojEdmq3MmWD/0p27nMnyf6VHvT2vVeG2XnI/sxB1Gc3kFMVIu6dcy'
    b'WajixBj7lEvTWBQtqYQ3bIEo+PWDQWWL/vqGvI0WhHxvgW5f76al0n/1oGRmmLn5lbbgLQCZKt9+USHXAu+PoxCKA0wXx8chwt38'
    b'zb58QeTYEdlrV5735Ffr3kp7U/eRjvTFS4tXkCUnveUETzm6H1y8RJLKZoNMs+LNW3AxXfJtdV/9C1BLAwQUAAAACAAAACFcpece'
    b'Rx8PAAAkJAAADAAAAHJhdGlvbmFsZS5qc61Z608bVxb/vn/FzUitx4sxeVS7ksFGSZq2kchDEG23Qmg19oxh2vGMd2YMQQmSSdyI'
    b'BtJAihOna6ijhQBdV3V5JERLvvRf2W+e8f+w59x752U7CSvth8T2veee9/mdcy+iGCfpDLnzB0KEkqUQyzbVnC0Mw++coVs2sYqa'
    b'alskTUkIMSVdNgopMik4y7vuUt3drLgbNffVuvuqLiSI4DbqnSdL5OqnzvYJcZqH7uaaW684L+rEuVdzlhoJ4hxUnMcV4r5otX87'
    b'JO6zB+7GIems1Z2DY3ejQpy3a261Rr9VV4A1aR+33K0ycSu/OQ+3cb3zvOpuHHeqe87ykrO8lSTOqyXnp++Iu1RzHq4jg87misfx'
    b'2Spx1lvOBiiz3IQPd2eNHxOmEtQia96ylYJkqzm0qn1Q6Tw4Ctlzf8O91yLucr3dWiRocKWO1riNqtNodqpg15Mt4gLjRpW0W5X2'
    b'/p5bP6EUy/XOsxphDvEse3jkKe0xblScFjW3fdBwtg/b+6D6Y2C82wEv7JSdnRWf9J8n6Ivn4AuqnicO3Nfef+O+qTl74MiHb1AT'
    b'5l3ccn5uOS8P0TnE3VwKFPDNt02wPa8qMprvHh91nq+HzH+6Btq3D064k6mirUX0Raf6HLj9/prZyY1mQUar3P1DLzDOm4pb36Uu'
    b'WFslNAK7GJh2q9x+s4EWu/UG2NoTUtTfbSy6G2DyxqGzv0ScRy341qm04DxEAugqnWrDi/L2MQ87Ndc5KDuPn6NYd6viPmvCxyPf'
    b'eLB9IUhyW7ltXzNkRQsSXbZTkA37LQw0GNU8pO6o7ULugs1ViP42GPAcdWsfHAFVu/WEyqKexyQPuePpGhhEfXfUpCr7hrpPD52n'
    b'kEDHLzwWkPH7byENuYWdlVXYoZFsrTvlFUhxcBVx7x12vgcxh5AS4D5geejlzdM+UTbzYI2zWXcebQGV0wCSrc7DY2oTS2igDvxH'
    b'A35QxoqCLRZpzPWwP8i5s2fbrToqDMkC7qC1+fi79utGyD7IYiBHInYKYk7cByvAmR5kxYHh+/Wk3VoFakwHWhFreBTruXkMZAgn'
    b'GEZIA+YASKr20WogybO0oBXB1GtjN9G285+Ahjw+YR+DotXd9r+xJL4FzdF57tIuzbPjIy+1IGsrjU6NFhPIYaeYJ4LwPWs6P0Fm'
    b'VU7wSFB1tCAbCGHE+aEOJGg9GsOhaqfa+UcFbYJouK09Ziqa1Q1u3ZmqFqRppStVQyYLPCU7i01IDBrXnU33FRh6r+nuIFST8c8v'
    b'Ed8JdXQqjfH3J+7Bah8DKc45q3UeqxCjzvpb99sy9w7glId7kNHr6+03K2iOl+8ND4C6zKRO4Qjv/LzrPDrGiEQjmtN1MO/y9etg'
    b'HrYTNK9aAQygOUHV4YCDiYQZAlUPoHRvy9lrIci4m9vu5qrzsvn7a0xvQElIROdh06/fo18gJSl07lT7hhlBdH2POIsbCF1oe63q'
    b'3l9EWfdqVMRDqOHNVeS0X3N+OsGO4LwC59QW3We/0AS/V+vcL/M06KzsdiqHYUA4ffyLNPAFRdJTAis3iKaQKCiyikvuFvTP53TJ'
    b'NhUl1YVhmqorkglkNLU7P660X5eFMBJKWcqftn0gY53Gae25yxvAEXASpH77iMEHD5mQoFkJ1OCPX49pdfIN2zA0C3Q4anZqAP+P'
    b'oWabTJym2CgSOSYIqK4Z0wmUDsIFKjw0g+QNExo07MxKWknBeYV+SdrGZ+ptRRY/iQe0MKB8A5SilTNMxUowSjrjnCMDhK0m86pm'
    b'K6Zo4bJFOLt4UlP0aXsm4FU0FdhR9JyCHHXQz7AljTLTgZlAhuDfAFulv0X8KQIw/lEfYrS+jufiSPFRHMwC/vmSnrNVQ2fj1U1J'
    b'VzQYxFg5M9ksAglL0S3DHC/pzMfwZQF04Y4bDtEzQtibU2FCm0uOf37hbxNXrk/cGE+aJR0doVooMELwl6sTV29cpwRhXneo7om8'
    b'pGoL0QMXr18c+2ri6kTSmFXMWVWZi6hAnQsHmC7JvCbZ16SiaNOIUfGe52fTmdkktTCdTtvsWzxZAGLYEe2kVByYhf/iQ+fj8bAI'
    b'CcSCG2iAPc8AHbjWcw87FT6DKW+lb2S/VnJ2UtFhwFUskY21TKQ4+Y0yn5jUpYIyNeWPwwEDcE/aMwlcIZrpjOkrD0e5hh65noYD'
    b'Sdss2TM8oxIkK8mhVe6ES1AcUMbhvKO9WrFLpk5iI7YZGxCBP0ih0kZjJKdJlpUW5mbmB3MzBiglxFKxWHwglhmxZzAARSUtmMac'
    b'kIkNoD0DsZEhewY2ZVgI0lnE0A6CUgka6UE9TgnlXkKkCXaHbDMTY3ouxJNfG6ouCgI331d75gKwYP6dpB9Tk2enkANsjBR79s7R'
    b'PVzn9oPhUlZTMiM5qYg1kgnmeyg4rw3Bj99fRwdNZ7tBwGNYfmhfbwUOxD4aGfK4gsMUCS02w77LGZqQiaAed2CUgnWIvltsHmZb'
    b'6C/8xgRlDXkezKT5SD1KF+CTmhuyX1Znw5HOG4YtZEZgUjf06QzO0LxV4qx4cATtjiCc3wdVOc2IVZT0DG9v/CLCrmTuDy1sQH8+'
    b'7648YrNm2X25QS7epPe1gDV20sYSDmLQ97DBba3hlNQ9dUEjrLibTT73obTYAENrkZcqOB0DFRtAYPZQOdiD0TXo+KA/6j0yBA5g'
    b'ebYQAcsCzj3/D7BUrVuwAnvgeqguAfeFMAHUKuwyslGfbcpj20WKmCdy4h74TfXgbbwHcCn2JExFsgx9Ku2xCm4lqdDYF59EIKGu'
    b'mIqgbylrKWgTMvcgJgJVDGWxixXTlMhU5BLUuCglsvF0RgLozKSz8P+olMpGYBfVu5FH3ukMr17Olta2gBEWBjy9cUaBffgogQ64'
    b'7ayU4X5KqVIAGAMftJDbB8wjSG7kJG0c8ijNkolaTCGc2gnInzBZB0gQSQtRUmv70fWDLg83PbhiYWEg1V2aLJ8Fug5VVwCpGV4S'
    b'fmVBVtP1kWzGLw4uHplmeb6HWfTDT+JWl9jVJMLQ9wmtJTKiFDJDUG3cN6yzoBhY7y8LC/6HBolgXh853J9RKdSv75LBqviUqMaB'
    b'3D2qtw8aEd+FEY0F50ZehBT2gYW7FJY8l4ZQZKQYlllQ8HlLyFy8KTLEovebVhkG03hwPaMvFQ+eUOxsrOJVFdHw6Ymzs4TjvrtZ'
    b'Q5R0g5kdWLXCrxf4TFSv0EGf9ong2QKuAYd4L7gAF0RupXdtalQjN3faEnshEIpKUwowxUj4M4qF4TTm7wr44gVD+fEKXkFfNkO3'
    b'+adoyyjLctqAwn6iY7vQ1SIzrDV4TS/Txdtf76yswLr7qEnY2P+eVhh0fCYhuFmEby3+CGPl1G9UexCGJlP3x5WRHEBF5lMlRwfM'
    b'W3DnuYyG4JOWCd0eN0PDy3tE9j6PnEbwOH0Q/QxhwO4RjAkaeS05nSZwlfdF35y/ZZi5mS6pup4coze5kKCLslR4H//gdnYq/p/B'
    b'9G4rOheQIO8X/OXpJMMt/sOSLxv67HnZF9x5UnZ2FvsIes8EFal6Tc2akjk/qBu2EkKc5UZ7/62zs0HcB6vu8lanugul7gPOf8pl'
    b't3JMAirMfny+pG95+PDobNfcH/e4Xy5dvvKlas+MGdMA22OGZXH1vTeKH/d6q/t/UhcL4vgFdlF8YXiJHLuKJFDcebMUfu0qk94a'
    b'GVemIWNhrPH0RAiqLcGpd6FQCISKkqrbXSNYtmTb9HqpyumMbORKCFLJacW+wvDq0vxVWWTgImUHhQFVjkwYRUQyOP3ek5TIu28A'
    b'7BORj3MyMfKE3/DgwmSJ+IwRj/v3OKacCDKT0BUv2tAFYEkRBclUpUFL0eCgIguJCdjQp4EOb6VSNu7f7EIMYP2qLiu30x7V6NnU'
    b'4Dl+KaL/UzX7CdKkrKJpipydFxIhV6Ck4dBJVdcV84tb18b8+ZQ9iJDR6HNByh9fKVzDdv/ukIoMztHZVcO79J3ud50Lf8J3U/ay'
    b'R2D0DxoyOQedTUiQnhefD56ApDFTQnDFYHcQSst7cdeRhUk+uSe9AF2av3gzOvMaJZM+zrAHpOTfS4o5P0GpDVMUkuhjw1SnVd3L'
    b'GnYiOaPKsoLZegZdENlCiZdRsM6GafDQKBHwAdG/Z7Fxl26liCD06dK6GtQH0y39zsyGoWTGkAcZmRCJD6TP9LRivvss8wyIHART'
    b'vbNqXjzDuN29e4aziHvTQV7SLG4wd9qHEpXrZ9KckjRl0FZtTfGEcSZBzvYMetjyFROQbOY8gsO7+GXAt/SPaK9P2r+1YDA5D4Mn'
    b'AxV7Hm/X7IcQeQPRDEsRSKBzWohwIc7yv9rHLSHDPmE4pTz6zoY8TwhLjUy/aR9RRSCmoYE22HJUy44K51LdOj6uCgHCdz0+UXTi'
    b'T0+qnKCHp+AGFutvMDrNQ4sYAOdATCCyZEuDfDEteKu+alwtLCBY4+oz+MQ7Awqkdw/mjljwloOr7HKg8FSWw4cDCfw3fFMpGgpn'
    b'IcJD/JT3SMSymEYpLYKBPFnoghhNoH6ly8IbT0qyfGUWnDcGDlcgz0Qhp6m5b4QEJYjy6UeLXBIonxdDMg/1ZIl38J0LSCdyYJWW'
    b'ss2SshD/MDcqmR5MZ7wGAyVHV6A7mFCjAMqMQdCC/D5p3OZ7WMyXjJIuQ8u5rKlwehyMF/2eE+Kao9t/HYHDcN3K23fvRtYzuA6m'
    b'zXRtfEUPwMWoa5nSZw2IfSEeiYXXwRYiKJSVzPR7okSrwmvKHgLmZgzkCw3T9wBmqioP8+Fh+HQzAg9VPNxfQZ8PB8abDNLhuCSx'
    b'bPBeDDJuSdlhcDDICHQd9gzvLwJGC9mY03uiz2Th4JHuGUISKj4RW0laJXhz9Zu9d06Gm4OqUzTEXnzRNI25cQxmCg9OiurAufhH'
    b'lAe7aU8lKMkY5IFPEdoe7Kb+wigojPDsVOKKLrPvkRNTC5PMTbA6NRzkdEi1+B1GwWvmUyUvlTSMI/demHQ4mkVe1b0zZliaoUo6'
    b'w/t+nLWsqLfwjw5BP4zmY2ySwiKSTE0yACyZJoZKKMK4IkzF4qN+CgR/vWCpSRl7b4F373o/6aAjjOLPVOgPU2xa45nM++iMMXfN'
    b'kCXtdMmNidCV3dHnKMQjb/QO3hDHvbaZvgOWQWMVdXTVna7O//HHZ9gQEnEid2xa999DMchMfaOo6HHPJBS7MPyHhTh+/y9QSwME'
    b'FAAAAAgAAAAhXEKfU6mWFAAA5UcAAAoAAABzdHlsZXMuY3NzpVxbj+u4kX4/v0LbxgHaB5ZHd8k2JshuAiyCxQSLzUsWg3mgJKqt'
    b'tGx5Jbkv0/B/3ypeJJKi2+4EwaRtmiKLxbp8ddHZdm07OB/fHKdom7Zz+2JPD3TrlKR73sGo657IiXZbZ+HFXub7cuxIGxzLfd8v'
    b'+VhH6p6WMAhDJNjwwaY+wmKLIAr9KOJDh/PAp6VBHCZ8rD4+wwitqriq+Eh/zocGHyVhHhZiWlkfYCQjG5ILQop3coShJKFJRfjQ'
    b'S902dIDBHObJ5aq6w8WqKo8yQe9TR6n57KE9tlvn4S//8Yvz3w19c36B7w8r5+FPpC9IWRM58Kf22LcN6VcOPtGfSEHFoudhoF2/'
    b'dYqGHE6PQXB6W0Xr4OV1lSantyVOqtojUBfFnuPD0E/+Onb+coSHVg9/bYfW+Rs59s5//c/D6uEX0jydj85/tsO+LuD7v59ODXX+'
    b'9mcx4vyVAik9THd72tXsoOwOt84L6R4ZU9mGOSmen7r2fCzlL+xKR2Lc/v047GlfA9nH9ggnuXz74Xzk7Zvb17/Xx6dt3nYl7VwY'
    b'uXzL2/Ld+TiQ7qk+br2dc6iP7mtdDvttkHmnt526XYc8a4DT8Jceh0faNPWppw4ZHN/77nir7iknj3G0iqLVxl+t/Wi5Gjo40Yl0'
    b'MB+Y9H0JJLkdPVEyrFTigRBgdXtc9bShxbCqj6czyDFjbn3cA0MGcwpxPob2XOxdUgx1e9weyLE+nRuCX3aO+0rz53pwB3Jy9/XT'
    b'voH/BpczVKFJLup88J/EXjunOHc9fD+1NV6mnLYt657kDS0FEeN3eJ4/cGwHlzRN+0rLXQuCVA/v23WUXb4Rc4uBvg1uSYu2YyRv'
    b'8a4u37ZVW5x7kPq+hnWdj/Y8MKUDyXNARutS3DlqyvLf6sOp7QZyHHZinttWVQ/qEp7gbn/d12VJj785H0DmqSHvbI/pocu3vb/a'
    b'B6t9uDqtqvrp3NFJFKYfnY9XEBg37yh53j5TesIDAqVbzoMauadIySIqwiTNdvy0r/t6gGOte/izp6REQRTSBww9bP3xXIvACzZg'
    b'QVSBQ3lKV7638rPVepMsxUL18QgKtq46cgCKubiC4D76YIFAQwvSFI++ByLpOoHzQ3BM6PJyudzxM4JGMdaS89CqCwMP4Mc9RYnZ'
    b'JhEogWRfBUZkR0CU4NmBHvptQVE6dv8490NdvYN4wVeQWGZB3JwOr2CTdk/ktA0SvJA1MhI2f55uhNPgXlsZn/Xh7neMjy5bGG7x'
    b'tSOnHZhFmMLGUKvdtRfH9LDjNqD+nW650fJTYAmYpRisVgBysVTpqA9PkoEhnlScmn1u83/A9YKtHbZ4MFIfd1XdwJZbsADvYEEb'
    b'+ugvnbzDR4607x+9pVMfX2g3PK43kbZPP3Tt8YkrNKgmZ23sXaYZuf5j6nlCghR5hxUPQMaRvEwMVDgH8lhtYSc6FHvGOc6AjJ0/'
    b'xeNn/PhyEWJd5tOrFcOnFsQFtbajaHFeKNsvs1/UiZQl3pDnIFvVU3G3uFTuzMcpKiPi1Nsxg8X3Y087az/p1XNs9+0LasQ48Cvp'
    b'auKCTUIj9/OJPNHfpP2ZvIm2wpZUA8q+POjDw3RIkoOKgp/fCaV1/UlUUDjrI9gcqU6eqsHK5fFTVG132DLZ+TuIi3qy8Wd2OoeS'
    b'nqoEWk400jxb2V/umL/bk7J9Bb67aD5Rj5xF5Oc5jaIS1oZ1XfAYPV2tG7hCt0ToZChm3rTF845rSDKdGj8KQ4be8NxvY+/7tYNr'
    b'pHjOhpER5FlRbTZAhjBjitHJkpf9Zf1S01cXbWaNmnNVUOmxvMMAITgZBVGgGTAGq2AdgmKEqBhAmh8zM8WWeRtuaweuvJECy+U3'
    b'uCLihrVae+ForKSke56yN0wEvyIYgnvwO0DJ05xNHifJBp2VdF3u0J62kUYUP28Ih1uF7LxxhOiNXbDYwV/7qcWiJgaNSYCOMRC2'
    b'Slk88JmVydDKbOaLh5a1oxkDNrh4qC6OxttYKrItZSNzfWhLCgAo742LZA5JEYdwFGbFHfPbw62XhqQnxhV4mUf9jbafBFWzVRXo'
    b'Zawa6auqE29YzNCwmOBXxqPFqPc4QdGu0GdCblLLDcypA0dGy5+H7owmU9DIKViEXpTEmXZ4P4awxxckLspNBTGKkOKubUzOW1QI'
    b'x110E1vmK/Bu8M4lDHN4XKEu2ZCcNmDr6dDVhSvQ8LoHKWyo+Np247QC7CizInzgfp2eIgHvHv3WBDnxbhFskQ1N4lT5yv3Ap6a5'
    b'VeTXc8B8IaMCC6MEoH6tIcg6GkRovxmXrcEOSbMqRZHBowN5E58Reu70AGJn+t5rsi644qnK6ejWjEGEuQ0IbdakPaFvXcEf3Os0'
    b'xwC6MPv+JkhVFqoHF04QXcQ44Q9S04XtbWg1SED9f+caUIEI2tanroY5724+4BfyhE5tfFhhazz3rMpVJ8KP37BX6pk8PNOooCH1'
    b'afWp9fA9g3YJrjSi5SBHxC7nrv6TaWD4uGlT4jgNsngmH0CDwjE9wCIJzSC8FAuAeuRBtNNX5VMu6hrj9spKRV4lFQSnC37PgBj6'
    b'QZtxzQxLYKPuGeRgHaNxMZA793X/rosG8HYBEfk0A+JlwD7MCOYEcxZMeQx7Y/hSya1FvinysoAlmZGjLzVEuwXVgIAiLPy7TWDM'
    b'Ff7Qnw/INudDyp2Pz5mmjzPhM1kKvJ2ZSADVOYDSDu4XzHF2O2xgAf+6L9oOfQDj7WrNsij9ag3ObNi7BelK1MO2PONVd+1rz2MG'
    b'CJcgHIdftatHzpBuyvb4vlfSp9UCnH0chI73HT4S0C7iZN735VcAxGZOq35n2QyrsiAW826hx0M48Rz3bF+O4iz4OOJEqcsa5vIK'
    b'9NCFM94pB+Fo2vB7TNb7fYdJUs8SLk5P1Meq/eRsoC8UN+f0+xNowLOgO9wobMx0w8m1cUoqLdIQYHSuW84QDAsZda0sSEluHD42'
    b'iIeg3hIPS1tclQEDSyfaYfBGQPPckg6kVtTiqavLHf6fC2eGEVgLHj8fjj1mfMDnPnoIu6tu6YjvQeQhFIcRJQeAIgWxDsLzKJJJ'
    b'AKDzjee+VQfnjbI5EJaCU5z6ZPAacurptqdgG8kwghPpjvEC0G2xFUDT39szgI36jZbG4sP+LhnT/Hp8RWr0dWG7rh/cYl83oCAs'
    b'2ciEZ4s3L4Op9PvsORR8pEqG94GirAVtgFXz3EeN2XM2xD/RHbqaqoGAl6cgdwoPP3f21lhkEWRhEMWmX0+D0ROUMY2riPEJGcQw'
    b'v7BAmNJfakfYbnMKAgdhPx/LSSeHbuQ/WKID8CYiHNAwT5xLZLK79gmjBw1/mFZ0w41oUARRlKwWYRpGcbLc/Q76UtK3retrlFpi'
    b'ErDqB/IEl4+T7ohZSLKJy0TyqfLohuncp3vclwzquDiimHNbJ7ih5BGj+9IkvMYzS5Qg2FvkOfEqmiT6DQqIpbDCjq6yeJPmITwL'
    b'OObZouvSPnJ7qNoK6Ws0g2n3bpqFZua9rDvuSLbcWF1JI0q6wGSaqcjbHmszGfx0DH9uwQSuzdOm9acJr3S6yVQPz/kGWIYbs+mj'
    b'OMgNeoirir1xLku4m4wHkUWB+SIyUlALQiZKNHMAUgE2eVV6N+ItxdaEWewnxJLzkK4UjTtDZCaymxOs69YDKtfDmIgFymheGemE'
    b'iNdA9BDBz7JNDiD11LmnRk1SqpfFjKu4LZH4Zpn/4GW/8iMmyqNVFuUlZckTQaMP0UzDikS7F5ZFcGlVYZwMQy6mVlFTMJX/rD7K'
    b'U4Xs0QWJASfk/Coqcqibd9tteex+4XnyVvfOB18RzhlBMOJj0OJKbDP9WEWkTDc7/tUtCdiJrgMWRE4oBwUf1ilfXH8+TcqMFvOp'
    b'OJNdoTxCVVVhISdCeJX6GcSPxnMxP/8zfdeydf6ogYsiLMOylBoaMg31doofliZgwc0aCs9dsIdXTx+DcDUBIAA7HO2wVNeYiIg9'
    b'xml1h3r07JmRxgviMItMufdnz3MpL2nFkzh2k2AYcrRPi6okm5RGGCCi+IFEcQRmHlqYNo50jbKLgh1AU5gUKS7gK6gxSQRIdEYu'
    b'hsq3OJYY8rOinImqxmgRr9uf1wgiG7j5JHGRBYmR9zEOnGvIjllgBQNFVzAQ4B3ThGiCkIReFEpTwrIvX0d86mYTuLoNjNIg8Uiw'
    b'WhQJIVXF0yC0rHlUxoH0F4MDNTRAj74KNt+XU01Evd9+IN2ALP5y3GxEq4lAEKwUgKwwk7Ofl3PGsoruLGV4x7OdgQj578372oHJ'
    b'7Phs89i+tMw1T2vP84Ob2OIqv5AcMOoAXA3Q3PbwHFVZd4eNtJnIAIlCQbBePd9F5PPMqFD9Des0EjwK2DIHMtPZ5/0OKgsUJRes'
    b'51uBrI0dGeg1wYNop7cZpzvUAcMXxgtkRaonl0PFhcVlSAOdGtGYw3YBBEW2wU/+T6xWJ/4EFjiChxorGmZmnBRIuS3rru4Lem9s'
    b'7P8UjNFfUkFUIyxfNI/+dqaRtK7dHwiGtxYEfQGje8I+N5c3b6gZzdgA3TKW0VEBlnnBAoLiDEoADRC/eH5n4ROzRTNHKPC6MIHM'
    b'Ejkf4GTFUnOm2WLnIqSxP0/BmRk2zWbt7m37mvq+wnTlY6dOEK/Wfqx3fqXB9+XY7wUx2NI41K8lGYgL91C0B/pzRermt6vnlAhD'
    b'RcjRJoRT/hNE+1G6yrxVEnydZkeWgTHNKxsEM1ZijjDNhGz8yV8HwX39gErn35XGHo0JGmeWo2vAkBlN1RM5P9ER6pkVW4gx0mhj'
    b'cetyGQ5XAy64fK3ahAxStz1bRG/Sp/R5MPPgALv7ce1c0YkxvSC6EEV6weWpIt5+EhvnqeIqqjylwYR9QgP490fsVcGr66yNFHck'
    b'hgMjzr4vEy+3k41Ps7obN1ahFaZNuMM5CW97rgGDgFUf3iEAI6xmYrPZRs/FPDurLj26FrV8uhBen03k/WG3ok3ft+fxxOobxjVL'
    b'N5l6hTSD/8U8LTvBKt2bskL4gk84ECB/xJzMoY3omx8HaeqLrm0agKCjofDiMCEOr3Qm43ZocC1NEnN8yHvLjGymaECEsEuI0bgu'
    b'7GrLf3yKwj4tWRDGLonRlN3jaObGRyoYAATgpO7CqxAM8NkkRyIbNanDFxM4mOPJrT9xHeFJ8q9hPY9iTtfc6krdNEqStDTn2hOi'
    b'WlED4tzAdB9Z5m1SM2rl/WJBGPlxGE477etBgv9D3ffy8/F8yGl3uxSlhLCBZ+0XVHeackVp5VfRRdl4/KnI4IDZxaBDVx3TQkwm'
    b'KLFny0cKpmT5tLU1W27tkbMmF82E4T/dSccSxFFKkiKPvZFoncK78355DibIV7fgHdl6id9uJK4EaonalmLpFPhSG3CqQLb0vjaI'
    b'WRuFpmylHwf+Hd7M0tpjO0s+CWQCkYOE4xuhSLp4WRawqq5YkW6oBwBfwzC+X84ypakX55vkcu/yue6XBXTHGv0Y4P6rfZfZLCbE'
    b'Ura2hYjPr/WGTc4CYpWL7EKZyyFmh8zGGrWJaMqR85vNmLdnZHy96OrHmEkJs+9K/sxeckUsjHW+ka2nPeJgSxVRTe7FZnYSJIDQ'
    b'xKK2URB7cWGR9XlCStnegmtm26NDl5Y68qYOVBX54Oc5stH3quqngpx4l8PVluqM9XRhicmbAvAwisKo1KGuV/m0KDeT3xWlZp0B'
    b'xl37k8iBApybYUQDrGdecU0y26FP1ptSWeZphKUiCELxwrefYi3wFpYw5oZQvRZuLsnx/XVPO6pT9xVJTGMjkRthWzMCwnEkvZXM'
    b'VftNmLHybrYMzfOyKv3XUwlm0cqSmchJ+QSuADRyJT6fCLp7SWEgkjZfaK4NT7Meba1allorEwol+llsIXgch2WY6iY68wufXrRD'
    b'3GwiS6M01pfx/SAJsYarhT8q2r98q9p2uAd93RHvmQmdsj7Mbm28CmQ+aw1TqRhf9VrAyXOa6g408y5ynkS2c6aYL4cBI2iHgndZ'
    b'Ny0pGRPOikwkHg/8/3igZU0ewc1VtOtBHAEUY9qqFa+YufwXbHJbstdE0WNQluDAV9ce5Stj8CM51ge+Of4KiBFi9oy/l4GZmgs8'
    b'/Mdn+s7eXugdOeej6toDRGby1bfEFpX/7yN7D8lBPyBn+spEBrwu38bjTBWtDR6UU77lr7pOL2nyVhU4kvIm19jaNb04JLulpiFi'
    b'BtNsFVtXEnsWr1rrJ9B6CLh7t5CeRtdJ51lfnfR5Zt4eO45lv8l/TW0NsgWSLT69fabDAGkDL9b3wgIF0vPX2GCpkZu3FSoyHiGT'
    b'1GJmgEETz+jQj7Xr0VuZNG57bGn9TRlNOXlwc1Ea8sfYWUdlkkmfdjZ7F6O7nC8Xac3oibGSpUjimaH6re5+tR9Zu77gM2m1+k1w'
    b'hFbxZULIitRqx8ttT4jbazVsoxH+0woN+mlETrJQg+fhtRp+quu1v+vZlIuo36mdexd7+h3sW7HjbtT1v1JJFGhXPSYP0bgWK9Ub'
    b'466MmqKa1x/vIbpiQVg5/5oFEYKA70FNW7JXXQz1sHjFcWcRsHpSInlnh9G4oeuy4RmFNbpYXgZSMx9q/UEWCU28qqqQrGHqrRbi'
    b'RaaLXdWkMfH0V50c83UWfSdD1dQHs/l7RDairzRh31dA9qW51BucZVF21kysM2QyQjyDn2g3oj1qWSGwvSeFt622I8tUxBVEhJkJ'
    b'7O/WW2iN9tiAv9NyMVpPV1qbqYWzFnMwui5raUbEK3wvezXbfLfFIhxT6VkCxMtUTjDInCX+LbKm5OCNt/1i3UJgiv66/TBF9Zp+'
    b'hTxeEIo7pbvHpIGSq554EUVz6TbyydPkMJt+vZkztHWJMuL0RNtInjVxpr7gZxFHBXjoKY6rPpGD/ymyFWkKNSvAr8fMIpgzpqK3'
    b'BHVaZDtz/J/E2d44gVuBWXPBhf2bHzz0uWIK/JRHBhZ/Ek5g+opF9+2WXPcII9gUL4DH+kNq3HrLqI+ORzPmBkGKOl4FOEycRo//'
    b'CRAy3kJRqxkKz67EU/wr5+CP1Y9R7H+MDdRTEKX/0xtqQdT4hdesAELvyUsNYSFCJPXf7Lh8+39QSwECFAAUAAAACAAAACFcAAAA'
    b'AAIAAAAAAAAACQAAAAAAAAAAAAAAgAEAAAAALm5vamVreWxsUEsBAhQAFAAAAAgAAAAhXPvgoGppDQAA0yAAABEAAAAAAAAAAAAA'
    b'AIABKQAAAGFuYWx5c2lzLWNhc2VzLmpzUEsBAhQAFAAAAAgAAAAhXIKrlsk4FgAAbzkAABMAAAAAAAAAAAAAAIABwQ0AAGFuYWx5'
    b'c2lzLWV4cGxhaW4uanNQSwECFAAUAAAACAAAACFci6uZkecFAAC2EQAADAAAAAAAAAAAAAAAgAEqJAAAYW5hbHlzaXMuY3NzUEsB'
    b'AhQAFAAAAAgAAAAhXEOlqpHWCQAAehgAAAsAAAAAAAAAAAAAAIABOyoAAGFuYWx5c2lzLmpzUEsBAhQAFAAAAAgAAAAhXIYovxS0'
    b'IQAAp20AAAYAAAAAAAAAAAAAAIABOjQAAGFwcC5qc1BLAQIUABQAAAAIAAAAIVy9tgB4mWQAAPhkAAAUAAAAAAAAAAAAAACAARJW'
    b'AABhc3NldHMvc2VvdWx0ZWNoLnBuZ1BLAQIUABQAAAAIAAAAIVyIzfZwFQoAAJQgAAAOAAAAAAAAAAAAAACAAd26AABldmFsdWF0'
    b'aW9uLmNzc1BLAQIUABQAAAAIAAAAIVzYyeYu7g4AAEErAAANAAAAAAAAAAAAAACAAR7FAABldmFsdWF0aW9uLmpzUEsBAhQAFAAA'
    b'AAgAAAAhXO7uH81hCgAAkh8AAAgAAAAAAAAAAAAAAIABN9QAAGZsb3cuY3NzUEsBAhQAFAAAAAgAAAAhXG/elhKAEQAAbCoAAAcA'
    b'AAAAAAAAAAAAAIABvt4AAGZsb3cuanNQSwECFAAUAAAACAAAACFcX65YrlUKAABFIAAACgAAAAAAAAAAAAAAgAFj8AAAaW5kZXgu'
    b'aHRtbFBLAQIUABQAAAAIAAAAIVxfh1+0mQQAAFYKAAAMAAAAAAAAAAAAAACAAeD6AABpbmZlcmVuY2UuanNQSwECFAAUAAAACAAA'
    b'ACFciVmo3ZwLAAAWKAAACAAAAAAAAAAAAAAAgAGj/wAAbGluZS5jc3NQSwECFAAUAAAACAAAACFcPqPStfoDAABuCQAADAAAAAAA'
    b'AAAAAAAAgAFlCwEAcGFpci1tYXAuY3NzUEsBAhQAFAAAAAgAAAAhXPEq690mBQAAJA4AAAsAAAAAAAAAAAAAAIABiQ8BAHBhaXIt'
    b'bWFwLmpzUEsBAhQAFAAAAAgAAAAhXBNSGVgHDQAA6jQAABAAAAAAAAAAAAAAAIAB2BQBAHByZXNlbnRhdGlvbi5jc3NQSwECFAAU'
    b'AAAACAAAACFcpb2XRgYMAADtIAAADwAAAAAAAAAAAAAAgAENIgEAcHJlc2VudGF0aW9uLmpzUEsBAhQAFAAAAAgAAAAhXBiPfsY6'
    b'IgAA21cAAA0AAAAAAAAAAAAAAIABQC4BAHByb2R1Y3Rpb24uanNQSwECFAAUAAAACAAAACFcZrCXNrkEAACgDAAADQAAAAAAAAAA'
    b'AAAAgAGlUAEAcmF0aW9uYWxlLmNzc1BLAQIUABQAAAAIAAAAIVyl5x5HHw8AACQkAAAMAAAAAAAAAAAAAACAAYlVAQByYXRpb25h'
    b'bGUuanNQSwECFAAUAAAACAAAACFcQp9TqZYUAADlRwAACgAAAAAAAAAAAAAAgAHSZAEAc3R5bGVzLmNzc1BLBQYAAAAAFgAWAAAF'
    b'AACQeQEAAAA='
)

if __name__ == "__main__":
    main()
