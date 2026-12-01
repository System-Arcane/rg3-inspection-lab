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
    b'IzZ3DC/yfH5SQ2M9FOaRrVLdk6M38+iPIcY+f14cg6Zr2DpwiLAk1eTHRcWviINWa+6VVgrJ/QdQSwMEFAAAAAgAAAAhXHP6uhHH'
    b'GQAAHlQAAAYAAABhcHAuanOlPF1zFFd2767Kf2h1eXe749EE2Vt5kFarwhgSajFQaMt5UE2lWjM9UkNP96S7R0jBqiKO1sUaHIPX'
    b'WsuJIFBF/JGiKiwGGyrel+Sf5FEz+g85H/e7eySweUDq+3HuOeeee77uuQqC0Fv8tXftNc/zR2XslVWRdCt/Ab67eVZW3uveopf0'
    b'cEwv744GcVa11+LqdBrjr29vne0FSS/Uw8s4K/MC5lxNsl5+tX3pb976++XT55cvXNJjNpIyyTN7zHtnl89eOK/HJIPhqIqLEkZd'
    b'G8RRNu/5h5/8/uD7+wePP/Vb3iDuJdQ4eXhnsvsFN1ZFHEPTwZPHk/u74w/2xo+eQmuaZHFU4NCd+4d7u4f/euvg++v+toHyME0q'
    b'WqiIAJ8BDB3f/HpyY39yb2dyd2/y3WeT7/YBULlVVvEgqpIuLvLtzuGHz3RfVUBHP4l7uNDzZ4dffCb6jIWqeLN6N+/FKS3Wq+q4'
    b'Fn1c/N7++OOHh588Gt+/Mfno4eFHz5HgdAhd7567aAJMBtFarCHqMS2vmyF3Tp0/byGQVGlMQxEVZOnvPuYVvPF/fj3+GBcimEjE'
    b'3afj/3o++eq67hoWeW/UrUrsvb9/+OmN8bc73uGt20AB9EZZlG6VSclUHXz7g3e4+3Syc1dsAU764BFwxJvc3J98/tjEaxCj1BFi'
    b'0OZ5vbiKuxXycsUff3dj/O+/9w6eXKe5N/YAnj+5+RAw8EQfyIBAEpD2JvceTO5e9xhDnNCGcTvY/9FnHlL15AaicPj5Hmyu50C6'
    b'sTe597vxzRvjmw/bfqdF2BRxN0pTxGVy79Hh3s5k/+vjcODGyf4P4wf7gkOHuzD2BU6urzCEJehM0CIgD4+vjz/ZwUWOBSnJhOUZ'
    b'IewWY+8+n7pifw6XOjMH829Lnsp1J18A9ySlxKMHj0Ge+fhpUN74zm0P5OPwzv7B4+uw2V8f/PeeN/7w08ndHQA5fnDXm5t8ftuD'
    b'zoMXtyb/dmvy1R0Hi6jbHRVRd0uQffjFriB7cn9n8uSp2CaLxj/egV9RuCSNO974q3uH927VSBVjiXdf/Qsy7pun5qwP/zD59jas'
    b'hygfPIH5H+xN9p4pDAFBQ0K7oBmSXlTFWkilTBCqgDQr0qoYxYq6ahTxGFNU8JjnV3Es/GjD+GpdTOBDuWKeSiFcezcmzx/YE0sx'
    b'SZzXFfPATp+14dBVRoNhahDFKGhq29hgk2N0cpOQ4agsbeSZ/zU0ZkzsiYkmxDS1EcxHVTcfxOeiVaHkquG8rRMAcj9TbbitL/B8'
    b'9mGcwuDhwZM/j7/FXaoy3QwCf/OZZQkqQELxYiOJr4LWQg6gAgY1C1/DuOjnxSDKujEpS7JS0M4GCS0BWhNoYFsiJqY4Ih361pb5'
    b'oKPJlKHyg0+p9VB7R2V8JkkZNHNZtJ4FpZiN0pS/LjB3RBMB5x1VkwX23KonF9FV+SsgTqq2H6VlDD3xRozbTJ/OIchHWVW+vXVp'
    b'hMY7i696fxdHV96NhgE5AGlc4R7jLq10GL9L+jMbDVbZnuNEMQlm9UdZt0J3IGaXIqiiNZicgjidjwaA0EaUjuJQ7AkjEqcARrkj'
    b'3SKGbTutpxM2wOa+Fyg4IUxqqy+Yrn7Xg2klb2aRGEMTkHun8qwCwDCF+heETahGBeKMn9smGaujqsqzIEWBbbHFbXl5dipNuldg'
    b'H4BK3OMGeiT9PkNANegLAIIgRGhriMjLMaq9jKuTFcgRtMeBHxVJNEsYoPHFnwZLJAoWoQ3zwSiVJUmjQlotF/V6pzcA2XMJuERZ'
    b'XAR+F+nzFaXhcWzKh/ijDJBJ+eplyQ+AXcTDNOrGp9aTtFfEWdButy+sXgYE2rBgkcRlgOPbA5CgYCXpgWTBJnZI+aJkXSDAQUay'
    b'A65pGNbW7iVwSCPhunrXJJbCqfF87w1vGVbK1gIhtOjx4tiwPYx6y1VUVMFbsD0n/HDBhlwWgQGQfeF2McrKdh9c3aAgNdwmFeEt'
    b'Li6ywhHfP/85dAmFYnTKFuomXWJ00reLxIaFBDvbr4SEuwrpK3eVYTKM0a9rIJjmlysrFgEtc52WiX+nfTlPssB/3w877iLreZXz'
    b'Lk09LslgzdeSWRZdPKlMtHRYQUw6TIWW4BRPtC0Jb6DXuweezDeTnT95ky+eHzy97imzqg9bL+7mPRAPPIhRuZV1/eOkvezmRcz6'
    b'pQWLrnG88ZYkC4/lzHmStXZSnkky0Mg8OgyVdP7f9c98V1fhHp3w3n/f059zaoaQYYZjYcijf+W1T5yY85b4s13lpzeHeQY8TaI0'
    b'eDP05lXHmWQz7gWMd/04sVkIQMJMegxj0V6PuFuhZnbi2cLOBWOHu8LSeyfIkNOPjH5U+GNbUAOzyX9qg0k+HXXXg0B4JF7CUa3X'
    b'XeEWoBIXAYmIeytJBz79augDiX4/85FUt7fPvRX0dt54A8RS4acxLxlzsFY2e7s1FrGNfw/ZafKJiQVCkUokEenbRuOkWWqyZQUG'
    b'9DrKQbECJQRSDUGG+1mnpWMWu9kMNHTPUDhjIix40/tLDzv5Jw2Q8w2HnXoqQAgZl/TKdhpna+DKEqRtcfaZ7o5JA8bJOR494HLm'
    b'/RX8hA01BwhR9kwIJNnaQaKpcFphOiprACHwn0GodFIAah1Afw6nEgZKqt+i3Z87cQKopZ5Qdc2RSviZfbqviVNMY7drOz0aoiN7'
    b'MUqKMrC3GfUN2gfwaFBDFYG1tUOYATZZe0cbxFSycmjkWKDJ3iWd0DDnlcF8MOmLAlK7TP4xRs2A8JZBUGlcyM04zJwXetU6euen'
    b'iyIHW26HXWff8Q6ePQKNSJHUzYfjL1UwKcWevbyqCWMpqUzlZU/hJ0zqguhHUqCXXRLEu+KjjccR0d0Qn5c7RyFL0eof70As4B08'
    b'fwwhKCUE7v4webF3uLuHsdFk96PJR88cAvTmIuK00LzH+jjQeMDOlUazUBa4n6p1g1sv01gYXLVJ84MBgsOzAQ0bsuFyRyix7bpC'
    b'ZX/r7bisgtUcd8cUo1VoBi6iPSdDznYdvf0jLXsIfhXYwhhUZMtbpa2J2tHQ+/Wit4o/l7wIzsGqIVi4NG4EA8FgiDbCJzvqh87O'
    b'Ik6IWmA4PeAy2D4MyQj/vmB6ANRBvwme1JBYEcuC1yWNOv4uc04+mPesm4564B1qfMHeGA6MRNBwiEK9qGPRICDF30hj64P8Onob'
    b'hL4ftm09JcmS44jptVHUqscQq2YJh9pQgx0wlJGeMtTwbGAoK7w6PGquk7qe52V8ShJs6iybBQu2auPlGDTHpR6fXbmxEGE6LTIG'
    b'dZo5/oRGijjVdApDVavQwFkvLi4CsUH90HAnJ0NdzSvyrooXJMxkESg8tswTxbZqxhK79PM1fc1Gu9lY67T2mRR+MmaBPC+cVtCI'
    b'kAUFWBDEjkAzzEsvWjZI20x7T3mQeRM/nVReMX1qQNnIDq8YgqKMvRDZOkiZe7cdeATpywSHmMSp8xVDuBX0PFPJiSvxlmkKhL8r'
    b'gjrwDS9czQIrz9PCKcpbXFDztLgJ2OgKMT8N9HlTEVupMwDadhMULYuqM827aNjJZ11HB1+pGzlm21DbdOC6+Xpe4Fm3swUNvCGf'
    b'5X++l3lN9F3QdkrrDb0Hj/c5lczZLBwRCPctFP2+c9JnMdStrS5S6rYftnKi407uxX0MN4DilwQx16nprwh6NmH6etLrxXh8ZuRu'
    b'LJi6qzZMjdLOjGgJvR7oj9/iF81C9QNyEVPzWdzVU/lgGBVJiSpr4S+Mg0n29TcocZZMlCVJxEZpn/You0K6h7ahTBMwkOAjwXYa'
    b'dnJ1RcLseLNepL+0CFDTLELzw6YEBq/DvlHR7BoNouKKFdZixpR9D8QfIeBmwZEhQrTrghPblCaC6UECUsJ+62R/B2WNHGQV5kJ8'
    b'yYGu7AqMNew0Na4iWjhh6quJfGlA8zmyLWpMUS4Voic9nYZUjLPNtt6OVokoxRNqQLvP/OZPSy2vxxFuJ/WIxOBv/xbaYFeTrIyL'
    b'6lJ+VSryFbp9e/4AnENv8mRv/OUjAK2zTRts+LR+DTsqzqScWn0Pq3UL23WRwxMZOOhG748TeN089RcIXfC+hmAhAnD0FizVIvy9'
    b'vLflUvQ2tEkqnNyY1N2hjolXkoHAodMgd5SVp1XqHPoRdAE4oAtT/C5ZNVQNzhrIkvkyk3rabJgW+kfk1nRai3+rJdySQbjgLGZH'
    b'e0op6kjendCNU/RazCywedyQLPN7mpqmMThArC9+BA5HvJqDnQxcz5odybqjpzHfbrlgiBnIIAuU5JxJNJDbLqstkM0yri4WIAVF'
    b'tRX4s7NgN9cwg4w3Y2Z0zSG1C8LMzIvTje2+HoYixQJ6CjrgPAv5wmEK2rZzhBqMlKud6WA1K6aaodFhgGvTjk9aG96YTF4LUZ9+'
    b'NEnSf1IC196vV5RpoYCOEOeXFV/fr8uuHZodJ6WGjNKEGm2rtgzRsFmSJN+hJypcOyskDnq0YMLHsYJtyLUj1qtSPNU6ZVXk2Zql'
    b'OVu4SMu4+BG9IvPrGNLV6VZUxD5R1V2nizXLiooEqPBx7FQBmX7L3AwQCLlEPM/NLbCAbYTCZxX1IuW08Wqg9jtxgdksr+o+q77C'
    b'xoICvt2lGger0gLFSixqOMxuJQte7BsQ9M2OJNBypnXEhuEt8FAGbQphOLF+2PJkftmMIVrav2qJUikp5U0Bixn76nteukvgi94F'
    b'N0JJeloUKAIWIYk+HTaa7X8YxcXWMmWR8iL4xYp5n7foY4mC3/lFuARWtzsqg2tDDLazarlb5Gk6j922Hm2QNY2CJWu5orJGuRAy'
    b'fSlsiqOct+QVdTWIKbWkyzkCMdCN4HEiyOY8Spx92in2NBzpQEOr3wFYfcYNgHMSCeaiRga+Bbs8s5hhxd1jDJ6MBNuMZAYEHIOY'
    b'T4y984uIOd47uhIhZ4KqXYIBlOdVYayrDczjzfxG9jvmSaMtrRNQ1fJWxAV21O3Gw6rsNJkpyn84GyrG26e/waJw3CKtBUMSJ1Nd'
    b'ngvD8UpnCbekOTtVO0JgWWak/CmPxwS2SOAM1Q5sgu6qvuJU5S81OxEICrym07VUCFTc/KqIOFR/wwkwSm/IPFtFfNiCvpeVZ1kx'
    b'JLhj79EwafZjD3d3DnceU2nf/X1pyaYZ95dWfOjpTVVunGSBCbNCel9Zw5leBPapb6RSbadghkKrdrzF+KmbK4+zuFQxLHs5jGRB'
    b'h/+/n/soAYKW9nBUrgcIV6rc15opbvAwRaeRicIpSa95tEIPj3fhlEs4GYKW0DtNoGEousx4omYckhtG20locRZBXfm+PRhtkA1c'
    b'9mQo3laPs6r3K+9NK6lDEa0aZPrMSc9wmBkZUyHDTKxmkCv34ipK0gZuqn0d4obGg2G1NUswqXYRr5wePD7401OsfoSDMr754nB3'
    b'j6pP7bsqGPf5h+ZtlFIMC0IMxFlMuSxNLdtP1kYFLca8wyoJaaVosJRRrp+g0KlnyiMA6Ea081IqpxU9hJb5YI6YqPSSDYUHHL9R'
    b'WpUSEx5cOy7rb4k1DZljBE0MhwrqKMEaJP/sOzJfSkNFCkfVVjLi6PF98IhrDdnkt2q1IAyhA5saQVDXadkFl7LWmYoUqRLVTXVh'
    b'RxnSvIYaaSqynDZvA+Z1jFyHUJ59YBO4lKPVJuuKNTZHM1z7Jzi2Hnho3SPDjnpQgiigCVmNehA24RfZD/7E0k5jjJkfFIlBE+QA'
    b'tTmvByTpMMYWB0S1HqwffexItFsCUN0zHeQb8SkAEOT9Puhzq7jG1c3W1YIopneVxlkwR5vHa45prhmlYhkVdG1cBH7mNnXa0s9v'
    b'MoT2BTHdpF0QJXRo9sgS2r44Wwed3Raemaj4lfcSRrWo4Z4qx3sjyUclK2Meamh1HioL+fQIXgiFQviY/SIfnBZ+puN2Cmxsn5Nr'
    b'9/rC2eRGN3FmktQP7RsUv2NaLgcr90bWYIA7ZZollZz9EZZUMbYfF7w3CliDnTJ2FkzmMSNpq3CgOG9BnUDTXwRXtxEgpwSsBc1r'
    b'o5oUeIsGOUv6d8Rs3jTz5kzbzKd51Jvlbse/UBhq/8IJRqPeMk10AtGkd6TQkk7guGlGZJLNWkFbPZj32Q2D5bWROdi46oZD/coX'
    b'3Zh8XE4TUAJ08Y6fFzk0VTkxiw3AJmCYWYlpXEFDX6CLNVuaHLeiE5mZZGt4HRNkBixR25JhYdS5vBulsags9K/ks7+5BHr+2iDa'
    b'TAajwZkiIlDvUKXgvPfL7foaqNoERMp+gZc9HFVw3FWSe5CUJYCXG0qJuHp5Mg0W1e0m5qJcXIaU/fYoS1ABBwIsWjBvfOv65MWe'
    b'uEgTO8eI1M67U2aOa5zPe2DPp6w5zRYyImbllqJTrDzNcHNWvjeLN2n0JoiRn3KbpuTGOg98mcXqhkSl5a0V+Wjo1OOTBNvlB9pd'
    b'6bsXl3SKGAyVePbb9BGGtTubMmYEDT9GNFH2lVCepcnmzYAYMt2DVAvqOQIdLM0UvS0JR0eBdjYi32zwrwROeJ0VkuNkjpGl9YyD'
    b'WWA/LcmcwRZitTgKM+kmeS9B2Uxul7X9RZStxRAPA9z2ejVIz9B7Sp5pr4KFhLLyjDaY69EGCXL63ahab8OvwAf4H04X9kSbqifa'
    b'xJ5oE3vMpDfPhv8ZK55C/y9SMxwg/P8Nby6e/Ws4QdDFI6U52FgQyfN4SMF9tuU3DjAUvQHephCOhslHPinISPhtKnMalQxrGEP9'
    b'YWWhqDe06K+/beDdm5bkkKA8vWBb1Fy7ih9zD0fp/aORN5dr8bTa9SPXaPWMg75QR1cfafhoeZdrl4p4sMneyRciZqcyscgVYWW1'
    b'LF82FiRQOKrtSKSgTvWBZArEsXRyQU6yhdWeFG06kxpWlfKmh9mjLFbTlJaYiTkH8aBoOVkFy7nWcvUiQDMRcBJLpprREQ7+azLm'
    b'9hhQSCpKilbFJREIATBGaLc1rd3UPSjMarj8ZGPQ7MYKYKLOYYo5MVG1LArHnp75iFuMneZtGJOrdZi+nqc9fWywzq6t2jUJQ4XA'
    b'bDcqyHm083UY3xAubRmgqvCVAlcFKU02YpGmcW+eHADipglCjTMnz54zIl1sunhyedkFSteMtQIwjvsZNH20vF+GC2qWInbKTNVP'
    b'06wF8XDDLL6fvJr0qEBD3EYa65nl669j4YYAyK6EnJ/G/UpN1ztjzFVvYC9JpfV2nqdxlAW2uxtiVDFjKj21Nqu7WvpQQFywhqgC'
    b'MUtTAmg93gkqcOCorPPRVL9LGBten/zzP4nsHBUyPX8wub978PhTevl9f3d8+2v9ckA58UtGqsol2K7o48weCcxRa6m/WWCdCbqh'
    b'MqMWakFjx49cdHmdxReMYQxG8lj3uJtZThOae81Q6GxBRnk5+XDYyn8o8m1jLe8ojJIyfZKoGsBNxRmJOCOdJKEyonYq00lkqgSW'
    b'seZROSz21YxUe0N0chZNgNJ2dq6lkX7iqo4SQVCbIk+OqHS86uZ6bShhU9ipfHJMPPRxa4TyBEeO3h9Lyl41gDQrq+23SVyhjKUW'
    b'2/JAWUkzUb6hb6O45tbKdsinLXqQqtunt2uq2am1VaGXddtzEuJZfwWNwCzO7Pi6eixyo5NIGQu1CD0M8KKmkLI7KoARFT0yoDcO'
    b'oug0AhHF5OK08Y7dPRZt5KaJ9ipVmR79BlffOg6okl3Uvxh5LkR5lq5Ma3qQ/+7HCrFLF2LAdCyhLE2Nq595GJXx+tkDGJ6Y7JWa'
    b'IACl9R77VQLX40wZOsNihMaDhUXrd+LeLD7cqFEl5Ar1+pPrky/veicvepNn+wff3qe/WLH7Detht0+k6jXf9Iv+Wd52AzEu20Ip'
    b'DdwLV8BWbYX1ZwHCmvPSAPdoaDzNNwHxyahB0hvmHB6YJE/ZEZPUQTT8i6zOBz0Bu41nqDNHMTB0HmU405p4E9o6WM9oUBLhlBtj'
    b'e7iiMDQ81ZOicUk9zhB/tsF+o0xa99IomxcP90gY6Bufg8jzrsGeA+Ys4TkmId2sgmuYD9uI5w0dRwxsqefT857pLRd6rTpCjS/F'
    b'qks5qgtba4u3C9ZbBpGmnLPylIyWZz/FYG3RIighHC+CNm9pBGQxL4IklclglJJbbdSLeoYcW9ca6vmO+HMEzosctb12McaF5rKI'
    b'vrysP65EQKheETOIYR2dbeKGlyiJ0kNL6jybVfl7gH1wbRX4fWXe78K8uPC3pzkZ+NwisC6nWM6WqMRzSV5loFvH/lJDRy3mqj2K'
    b'fIjuqPg7TOO923T7TH+IhfTfH27gn8CZ3P0z/bix515EM+r1P9khBOVKvFUGjjMnnk2EzU9WMV2knq0aV0bqOZ36Wyr4atC8U+J3'
    b'dOI8uJ3WA7qW8RaqvpL9gq5lvo6qD5Zv6F7mCkvUwNpXWFzTa15giSpf4+Za0q5SvIVPt8pMMuYg6RduMymFLv6FuizCWtIBs+6Z'
    b'cQuwxMdK9LyOz2+b/pLHOuUfwcneIDsrS6+QDExzUXO7ioq1WKRYmsp2Gyqx1cPEo9Y0Sr3ky20vdlZzrIpV7G26C9P/SoksKdMP'
    b'bUU67QhKrLKWlyRB3Qo3k2BWoTmriHqY40hQd96zcyGnFsyamZeePXfEfemxpAp5arpurNFtR1PW6+/mmMmKmMRocsqv/fRHpT82'
    b'xDo2vKo9EbRvOKdvi6ZWz1VpkePF2SaSs8115H5imPKSaAgfwI5bFmwnYDu0Xag6aHQylLhJb0ddVKnTy7nXl3y0DDy9mhdXymHU'
    b'tZxcIRRqu2ROSb9X5PS98rmkO1YVWxDbs12HaN7rYumtF8Roi03HLE9BMMlAc9fCVFRoJVt4athMQ9epqWcfYPwfP4CNf1q39ZSX'
    b'IXRAvstShGzbr22HSN//A1BLAwQUAAAACAAAACFcvbYAeJlkAAD4ZAAAFAAAAGFzc2V0cy9zZW91bHRlY2gucG5nTLhlVFvR1gWK'
    b'uwR3h+LFpbi7u7tDkeLuIZRgLe7uLsWhOMXdLVCKu/vj3jfu996PMzLOSbJ39lxrykq0moosOgoxChQUFLq8nJQGFBQ00scFh4Tw'
    b'8WSeuyLi4wXaXUNWAqpmkvTw4wbOVlxZHAqqPh71xRz+4x7ZVU7fHQoKo/8/F/SwS5kVFJRVrLyUuJaPyWnX13HtpeT9RzNL3aii'
    b'oUMH7xJ1bRC9CtMAse6j8pmdkQ5Li4UvS6V121fdGK+O0bxpTqaIMJBRQ8IeZUY+ODxUDpSorlmGTAHAboKpJ4rEWriALn8US2DO'
    b'w5ZuiU4gJC5PQE1WbrGaem/JeRf5ci9yv7fuPxWY43/e+D472+ad23Xvu+Z42rxk4n9aDo7uC4si9ztwnplFpAi4ECywlWY7fmea'
    b'8Zuxed2CP7wPmgmVUhAs23Wbyf/Wbt9iV2o31o8p+pISV+lpVLPrLiBy9xsWc710K4bC7+DZ+0GEk5PzH4zp81nuC02aOpgxJ+hC'
    b'/zVIuUkajiYXNxsnkLad6knL4zhRlvzRaDhP9KVf9MUIzfgl6kHV7zH40TtdrlDEOLOdqsZd/yb/IOmgzvnUmGwJBKCMR+m579jy'
    b'haAGRYDBYAGxeJZPHYbjIN46jSbt93jQ5HczBUJuQgIEVSUMWD6cQ0aXpw3G6vRR39WF3LP8pPuUgwqkfE+lCPwGg6nLoriY847z'
    b'bsHXMiIiog0xNuahNtObgjS7wjhZ6VQpiv6I07Sk9yxHCxUkhK5PEoV5UaI0AsXtqgc+csPhCUHnOL2d0Xcl7iJT07CnEVfz/cK9'
    b'D3yZtVsKcpc90c7fa0BlqeZjzHZST4GpptIyMsA6MTTP+LSEfJh+OEIEm+70tK5xu+gVDYFHKfajqArYEts0ceFjqTEpVcZXwfut'
    b'4Pf3Sc+bXJNnRYHPBfc5i2rdwcPzqGzrZ8/yegmT+jFU76laU7o3/tE1wRSSiAuvRQd0xdVYwT3VNF7oOdDoiNC/Xzcc6LjzaLVG'
    b'dl/Q1L1eemniX+rjFBuBiRznYoUElkLUCGZgDMk5kpZT38EkN1yORVE2icplKgNmC7DqVEcr/M8pIha5s9QLHwNZtCLDGxLliPwh'
    b'z5zYfQf8EAECe1JpJHAh0z0w5xIZLqlyaiSNZbp1YYRCM9z2Uyj5HRNaIqHUe39CWkQE0hpMWHjn2iAts3HQZSvxMwCMhAGXcYAn'
    b'jJqB0XcWhgQhmDINoii+dzf2WDUY1SzoMP4qM/QAY5OHqBUOnHFpOuZRtlfqlrfOWXI7LDJ8wyL2m/S/zcmZwYJEQ99pYGM8GSOh'
    b'BRlmSvjkLAquMvhlCRgZywwdSMZ6RxO/oJDZnywj2nB7OKJQxEyWJe6mhtT2zdYhjrtsD7vVykmWpjENfnLLvrcOnWG3Zpa4Fivj'
    b'XDc4EuDklMFAPZiYl6tHzyrFSl2wVm8TL908t9dyTp2yg+7qZ1NcFinx1rYzD4qPRLAxR+WgXXP8apVYOTKSJlhGtVModh7/y7Uw'
    b'VjlfLXrBJ3f6vN6ps/28Q8rH/ruN6Zw5Q/79/YFkvNDFfnsUAF+enxsZdZNPs6HSbfrbJRi8Ek5MrQmsjblAbdX+xZwUMSCNJQJv'
    b'6aJ1rUV/tjgukQVUD3RQyfPXow19bo1NWddUKn7qItiS7Em/Xal6v2+zkxm6yBsaIkYkTfs8i+SJlmpJXOjP9u81nvFrcZyiUZVI'
    b'50XfaQ6yWOyZ7zh6IVehRiLKLkWPZ9fc1tNiy066tOrjfFb4ff5z7344426dLq04lcIWvOH0ZBu+ExEOCs/nTpKWGFcXFfQLnKBM'
    b'wvdZqPRaigxt46XfpZRVLwLOXt+s9eqmKyV8pH7R5LhXx0SGJEwLJkbkBYkeatLAI399UeSNnryMYxkYAyqXKF5iB65Lc3I+RRGG'
    b'5Q/YzCTPc+VztNaLl7UoTU18hzde0h/WyiVMcaSwhKSoaofBDTDbQQM8uX8egW1f/vH1/Dln/YyfMcwOH3FkhOK+xFNd+ZQCApSM'
    b'h9HSuK18jqh3b9kcDv/8I1GdjLBl3kdvMSDaZERYzTfL36CpIk4fKS0eqBBY8GrRbRvIlNc0qPCM0JN8rv7a8y/nsiFOOLZam9y2'
    b'smk805IrH3mjoW75r0UjFWWdy++RziXP9iBWg7SjvrrRi/BIC0h3jSUkonirSnNl5th/PK1Urd8qGwbsx4uMwCE5S+jcS0ttw3rE'
    b'JdD9gXvFOZTSIcebPxIatOAQORbTuxvPGdtxq5zHUCwJUGP3/Y3sKd4hsMfxhKT9n/hRjjK0OUnfl6N/j22INftzzVATUrcNm5Er'
    b'n06kLt8UiAelvZFijGlpCrGcxYarqaRgr7D6vqmGJK2WMrAm3SWnkd/yNcERs0minMkvBYe9CLSsxWZ08hvUy8XI9JiWEiSUqm6P'
    b'uVEb6952nd3koyAttEyeC62g6DxqvSaw33mLGLxNvtw1Zi/4m6i3hIwSWoKoQMAm3Rs3i06N3d4hMbGUVW6EhWa5W9E84IgfXIk4'
    b'EX3hUUF5UqTGU7B+bAY/wHw/D/pZxPIODvjrX2j235xWOQo133m3EpvymOPP1+X5SEgLkTJNOrgxLR5/ffP3s6ztpnmmB1IulYpd'
    b'ssGTQs8Q2gSuf4zzSHa0VWUvDMgIPGmqr8/fiUcM+12bQtu0gn3gvlUXfWnN/xFHRpm2Zb8s/p2jIYgrq1XHgmm0rtPvnvK+8vkp'
    b'7rhg89jvrS+EDxSiZqLj4awWaGfGvqfwzJalMK7vhx83ePKnLt+RClc3ZvLaqTu+SSibKF7ZczmdcwjNoahVmqJQvGjIXiZSfJOZ'
    b'y2pD7VWxjVwSkYyIOIJ9GstF8QzVRRrNkSLxbKidnnV/0YX4lvEs9RqJE8io/giVR74w1kwphBWzzRqOhGQheFEVtEl51DsJaaLd'
    b'/vF1+8aJq7imTWoqInhM+0y5Z6yblb+/66CK6Cca4R+w6wSFKAe9h8Z+jttivviSuLs+s8XTTUNtvMHadkDR+40TBK9sN7LBK+9d'
    b'UP6+zUKgwbQMowSeSGWwAxDeCdEMFYeLGGVP4mdhks2zyCfOmDVfGBzVrglmQsYqPs1AFQzpFj0WwUhZlZp1AJgINhzfwUlSvLmp'
    b'E0KwNdt7d3EH5g2muuqOTxyFahwbHDhIa6VuCtDxPXh0SkRqDZHqcDvTiqe/6MQAL7bTb/zz1L4yTXFbYvMP2NpdwJzKij2Q3x8/'
    b'fD9aYMbsGCssoNfKgSjN8fTRCcO19EyZvJ6tlczyFZW7TbW/fYHT0TQUB2FsyPzgiJlGLB7+BLemzSXG0a0raW1wjmVbjaZlttAo'
    b'PsCfbD+Ss1HheepSZoQNyD0Ibnzvdy/I7N5vtG42fL88Gaj708bMnqt6Czf8+++XH243+ODTOXg/PADju27P08KAGcFtLkij0nfr'
    b'lLST1OFMAHzoOFgV5n+WY2On5ZVHRJ8sG2IpJbMGMRldHUi5uh8h1CxTDwoHIv9syy+pf6crrlXafTLJf0p7bJUxttnO2cjRRuiN'
    b'DJZs5ythQQ65okuTe0/fkNu96aOH5r95lR+VuGQRhinRJIOrLH6TIgloh+5CBdX9xHWkqeOj1SAG48top5nKIndsodFXmQ80d7+e'
    b'upQSZdA8vVvbHqJcVaAtbdES2yEo7GHN276e7DHOaLYvDWexWq5vY/rnv5hPgLizQrO/aw0//dhuqxiavZagTGZuitCKR+oFZMD3'
    b'QdvMnBNhCCmsXd7WBgtfsTNv/61R+5JSthtxS7V0+9zG0QVuv23t0YWGTsKEBonfSWMJcwx16xWg77rfcMnSsi7Ig9FsfACf/6gp'
    b'ygk0gXKcJJkaf9F2TuWl36wRQaFq5lDZY9n/ijlv9kto57IhOioGkYRQXVnyJXBLuqF/2u5svIvUMrmdAR0i4/w8dRk2yzaziS3X'
    b'8VtuUpGwL3tFTNr8RqqiGmOm9sh+9aWNNSneTbQ/eo79E9rfZ5nX4M0VgwIKaOibzXNNkx17EaSfh3yN3IR2l3ZWPvhhmfu3XIXd'
    b'udoiXm8WCh7A6gISLWD+mvSRsuexKDj2F7facN4VUrViEKZ06e7zhBunLNmT3P2RZXIUrj2+mZmnmicLPse1q5B+oyfres2cEhJ4'
    b'LnFmVdy6fmf3Z2i9a/yRm2v6HYwsOgXm+HMyZjgxOLhWtfnDV+T7bahSSHz4zQ69dSXNemAkfL39QSHsZikHrKMqomuSFE9dvZ12'
    b'WOZ5Uh3smpLSWSrqyfBuEVVrpy5xIXvtHOOXXYWHXXSQB5LnUL9g49pvpfkCelfxwsV2ljX+k7tWVh4hIhioicRD3xNE/tUAEWZo'
    b'CM8rndPYF22nfeytDrNmMZ8zAP3hy5ISw7f5q4twR3ist10nEeaeEaGzakWFZDCfdDeX/SV9kSE6bXwf3GOgEDcOS2ztwd4tpNuu'
    b'/zOOrgQO0Svdt1hEoIr2whKh/Cv7W83EPtLWVvDAj98aL/Px4csKCa3Qp/LhvnBpcypXDysk3Jyf2XDfiEZ7QLx5llJYcxzoXwDt'
    b'gZ7YRJIRIvhDNU2j9YQUR5a3Tp3MkntEOFGSeLExhSQUOSkQ+zKhsgm+LBVL29AFt/ussvN67EbdMqdWq+NWpVQ/3VtKQN8cB0cW'
    b'ET1QTaBnTNpR9gPNCPSwQ8UCFwiqW6T/bUfoj5AQ88tfATJLZjRU4DG0bMJ7LrDl8sylMNOU8SH5BoaEnvskDAnEfUZxZYphK5Uq'
    b'6Pqz58DPu+KyKuqkXE8ySGQ5zVRi3HElSiaYSoIiR052wFLOxOfP5m+wGB1PK55WDlB5F6x26wyVjxAzW2dd2zA0nxnUaMXPgxFX'
    b'njhbqNWNaYz4L4RjOZIkNKT+Cl/YHhsJX2odcTOOXSejQEg53Fu7uUAVupc4JezyVuQMR7hgy07sPNrsJU2CxZ6gUzRspe7E+Bzy'
    b'7H2Qnq5xRnxp6LuYAsd/ag7sgbnP8/N2E31ZOud7UQLEGSp9pZ7WodIqUCNgYPsaufd3Xp0XeE66eD9SBiVCSUEic4MobynuV5Hz'
    b'ih0yag6RZX1FsmHhoGViqCfUSSaGiv3SSaH9Cc2yoBVzBv1MeTgHbDHaA28jjwbrhjlPb4EPRTLItIXq8NnysU8w0UNXm/kJFxCl'
    b'0A+LNER/dIOywZaBZenbxNaECsSjQvPFvz+wreQs3woef/lQ7gctQwbMblp1oONRd8oa29+qWsw5XRS4ooDxTqdS8uCYefz0yMNK'
    b'Vhs0KFVBMi8245RVw6fkVQerm3V28zb162D9byczLvP/LLs/47oRB2DYVnlQIIFy+jNm5BRhQsnxx54dK1Ad39CYvyx9orjf9feb'
    b'KHWQrv1gFXs7kCz0pWB6AEBYsytwy4FauKV0S83iM2QBnfrm4umZfSkxMOcT72eMX3I+tEzIda85dO+eJEU2I6NJDNNTCGmBnruv'
    b'18HtF1OfteEw+Tei3QjPQ+oX48o+y1G+VFYBWw2j9XjB7NrF3XDrMM8FzlSQhY/d+OUZEcaojWEjXawyrgBIyynRYn1Y7AsR0EEx'
    b'KQhopS19tlnWFAQAKgTDFp/aBBGqF3zRgqlaPSNmLPBK4xgdtJFQT6Anw/mY3hgZNz+t6hfDa1iI7DgN3buuUMdJCzJMubfncpN2'
    b'5guQLzzTdJo5eUgJr9c23sMl76/0+7AoxPlSHBGvlDssT0dJ8ihz4R3CXnMg3MV7w4pbUvIOgMnLhBAWH3Gb4JkWP5ep50fCWbZC'
    b'ezV3YqIYW+LBRENA58V3ZXL4APv7S5oNP6lsW6bE52hICsh8i7jrZ6n0FkQ4Wk9YPnCp1bvyNhpAbaztDqQc1fVJujKcdzNGkTD1'
    b'lUgwzIsgqIqzjg2jUt2qWRUqHCU4nScbso5Ib7SaR+/xGKrfS1U51zJE8lpoLmpb2hdFN9jHiO4r+a2epGMhMcfMVGzD5PJg3upG'
    b'6Qo8Eis85oiT3X2UaypNXtREFCruYIAZ87okxaUxI0H+GnIfAnXx/JsNknSWDsUPQdrrxIrX9OgN2wNVHiEdbRO/YaAdEy82NoVd'
    b'DbL3WduJLmenxcqtMhAP/u7qOsqPjbiY5fC0sWOwnrBLQDIjQg5g71qOObSm/6f5ND3sxW1D/LP0n5dgugc4vWhQ+DB4mbSV/jV+'
    b'o+OLbDcDO+10zBHxFlGK2QFBO30JE5FOXmI9yhUOnDTn76dXymVCA7OeXtNQFUq4qMpDpD3rEsrA8H4VZ9S9UHv9dZkgOJhV+kkX'
    b'c/+Cz4Hd3tmBZmUqWcdxrVzMQG6/7pwSTS4BSuSomx8blCqzUNnWZdPNxOD4gmk9j4EFgbDqI0J8FyysMvVsVD4LssMVZv1+erwg'
    b'tmXtiwcrPSyl779Cfl8IKgFXJp5M/0xXddZqLp6nb/oqXn37CoySt3czsENNcl8pEqYcccj2VAtswjH6N7bUlhIphW5HQ8quNmmQ'
    b'BeVnZ8pFRBFf/Epyk5i7IMxZO8VNEPRkv57OANYa5eOmL3EL39zPtlCwkNxeH2piRRhVnWFix77uqeAt6uwNKABwBt0TwqWmfpUR'
    b'O7Tut0fCmVlpCNnOyepibQ3eGzzT/HKUdoYKy4vhMdgsNf7XqnYsaEaGnzQHVduAApvgw8ij+/pOnwfKPFHNt5+L6IsgJSsY86Pd'
    b'ZC2fiAJUu3JLb8j1S0Pd9cbo9k/zXlo9uJKQ42W6Q7ce1btjryl/q86lrOf02RTthmqsJtI+rIn7pv1TUXGLQKqqGmxnmfROYo2Q'
    b'yj57uEZ4quOH4UGNonGnIkX7N3H/EEQ5VKXk3UBmCscf+lAtg4OaN5oRdd6zn133j+Qmzqygu8Cyt4qpQxJXhOCN3CeLs2rFIh/a'
    b'/EAF+Odv6Jj38VFLQcA6xaSqes8oruKlp9Hq6XN7QGOCWWsiT3QFAAcbTBd7+tN1u3D88JuBMQWJJAvNv24pCGAXCKJ47523pDsQ'
    b'db+RXld8Pa/os0FD6LK0kbZ4Ba+pBFDgbG3jYeKg9BfFJe/4MVGgTbIgbYm0rXN1DApgotUYtk9cuH5txut0mgt0sxrRXHNaH5Bg'
    b'YwxLTYkML/aQ7cfaVd6zbMcMp9axF9FTdZ40hjAqLZDcLxYpszhW5wR5509G0uBYOu1PuMEC0Zr4AiuRvtOgQLbP8ch/CtzLHD5r'
    b'oxAxhIZjYiDoCERJ/SlJJOyarUpuHgt03j/c1FvWtb+zMZFgQ5WcnGlwnU6ElyND/zEqOTXpI3pnUiTrrV90RWxN5FOjT4EBCW9U'
    b'rVr1eOW/rovLo+mvHP5urzoD/0o+emZEVJ3vbWwiiPOx46zJA3liTVONQbaw0ZTeSBS7a/YhoYTcwIk2XbzJnuXtoXhL8TyEsurf'
    b'LVhXcRmZXn7+piHt21EZPIMpmqyC5WSeRqEdO0NKvmP9ekvhRX0R21Bzt+i84lBismjRFeewKPNcA9HctKAtkGbH76mDrt/KR6m9'
    b'y4NHCWbPcJ83GiDmnidpsehQXQYyKd4yFv4ypmbyQhv3+IYS27ahddoZaTJZMou47SP/o6uQL/NKSgxb0VOEOMeHhWOTVmGSXU1S'
    b'yi6Pe+jHeDTXxAIvdZP2Ak4xD6zsjeiUDBj6pprapixObYU9fZWwI8pzy8TFD0vngaMVvcz9YQK3ouYymIl1ELYtslD7GteRvmzT'
    b'9ZINFZkMS0x/Ds4PaxlVQvpa8V+/562+brce916Omepj4YEoM5ymno/WWAGVHvNyf1Sd9998FQqtfRrqxCO9mgbYwcbxNLIDQ46q'
    b'fjtCpepzWTsxgUgRtJ8Qs0E0Yms7TXSD6jeC2+8F6PdMtGUfkgnDaj9tjJ6DgwkXaiLltOkAcdW0T2Z5HSURhqNQQTcb4k6cpLiS'
    b'HUQXCLi5zYwnwmB2prVnlTUUjCQZESOZsxonFzISBtscuhgRfnqlENiKIa5t6Kgqb6B3CB/6E1xMcLYmIkHid6iWlIvB1nZQ6qfz'
    b'fPMSbsqCNhpjBvrt1qXqHXl1th1uiGQGdgqZ1XOe+MI73jYFJs+QxMZQOPedywLPALt94bA5w2dIGoflzNNwm9dJy3C0thTn93Oy'
    b'm+nM0xYTkbRksTVjXCvjF8oFzuQMIoJ2B1c8iTV96xxxMXyfjO2hVwfEMeOgGQc95JgWzkxIo5N6OpnOO02sIAcF7/WftiiOEmr6'
    b'0ZAzrz6F9oHDvgs9WJW+UnIO4QSons9GKjM5aQf4tzQqKLZhcb+le1GiVkt5zqTXG5Fm6n4fzz4hHrgy4w8n8TaSfE93pjNB7ius'
    b'TFDrCBjzLFH5Sfdy7WADWzuwHJCSGpIwrTiwlE//DtUlR2rRx/+XYHRUCIiptprFpzN52Jp9TDfR2xeaHK7LKrXcdvTrMIPrE/LT'
    b'L8i2jb9mcfG6A4mSIxesBsuEzlpvmk/W3Y+RU8bHVtKFeiqpnFm9IXLw5K39/oRvRv41v1tkSeWusrcd11GO3gEs1s+EKBUNAuSV'
    b'Rs2fUWiZrHZhPukJooQIdKSlFpYGplwlKhtQ1H3f5H875dzL5P8ZgAm0Lem/P+xw8TAwZKDQjN9nVSMOwzgWzWCrWWuiCSBPuxrq'
    b'ta9cNe5XSp9FQgT0w7fMXHs4uHQ/2izFgdqT3ovG6ETKrbTIHA+KZxyjxIeVVjifXLWXKQfVYEvpaHnYfsYPXTnuoAzocRsrvpte'
    b'CRvJSAh2Cf1b07I2EbJkqc8bBeh8hZLk7Waz5x9N8u/3KJvV61axqhqeYckyEnu0TNvmhQ+UC8qtgVsI1STo/6E1VR1tslyMKPW0'
    b'Q/SnH7g6GHNzGJrX/mAWwWXJ79ZTEzpBBeQIajPClPgKBi0INIghMgb/EOpmAzI2D8GOEIq27kbf7Xqp/8k7hYizoCkWvTv1Tp9v'
    b'MhCyjnHREN4eG0uwU/8+ExuwJ+f8Ek5KvNiq4JkahSfPH1Gy7YhD/YaHpdg8h9BjR07Id5mvtxXTy215lccb8gnrdIRstE1Foq8v'
    b'dKFLOj4XLqLMhaZw1OKiKGeAL4q+5utqAdrPkkvcH3VeYywwsrcppZxkQn/zuQJYgtmBxGzX9bfPP8KLLcYDTHw5Akw8Dby00vfV'
    b'SMTkSMXE9OQA+5YyDAEtHWl0zM2N36amVI4Clcs7zv4xnBnTeMej37BXfUTe9BJQH/72XHMv2zc2ij9sXOBcm6e6LwcjHji/kMFJ'
    b'BNrAJgAGtUSBcT7VQ//Oz0Rb3n9f5jFcZ+KktZ0l0TRjJmOvCwLl+Q/4PMSs0846tycRwm22xtq0dRtP4wixhc87OH9M9xcBLuWl'
    b'VyGazeKewCjaW8PZYa0SJElV9q44H3vOKpAZt/2qIpuAPUZqZoSkjIzYKdWLlx2FB5MDlxO11LoScDLfnIH1NLS3PRZUXu4VWcou'
    b'CQ5tsVYjq+fUHgYZldAoTg37dyGg/YFN9ynT9Gs1KJQoVxHZDKJtNTXSd289apomTQJOQDQEJ8RlYXrqckSjaKbsQlYRMlyrOouq'
    b'D+9nmmawwMeT8Xh/0KG9k3UUXzBVj0u3W+x2moke9+GCfAm9NGrHk2xO1d21bPn7fJZsuKOGx29SWZH6KMu555ti/vyjtPAuBppH'
    b'RkoOsUAap4YUAZXVUmI0q98Fk/Q8kQsrTgF0DmXC7Ue26rpO9nY5Fp+chcLHD/79bPlLT1p82XOq2dwPDhLqYgkSlOCUYLzTn74s'
    b'5Caff0eYEO/Rn+b50Qd5hfeu8Q3uJXveMq1znaKdQdRsCZ6K59dRE+z1FGiy8BYbNGFshK5xgahtUvp0AonbzXVKBmvm8LEfapa6'
    b'6YyInvQGk8pNqGFCu7h0vvdR2kdTrN0wVi/UWfy9SAcKnKuyvkyJZmY8BczKSbD96iShb91ghyXgwrWZzylwxUTB5MFIr51V+sOU'
    b'Sx54YINcjCcofkyomSngZZRYEjWIlyLG1qwcWFHTJPyGp2iA5G0osRwlriHrF5bIIwcMaT2Nw4z7nh+nvMGBdfM2f5r7bjR1fQ3v'
    b'DV540D8tWk7iQ46qg0YTwesWO/3pSf6gNq6XvI7S/vny86h44mf1KNV4Xo9G86YZDvhdKXhHwUWtqfjwP86V73K2i6rzFsszgXVF'
    b'naAEVovAIZ6zGP+kOkL7zH5aVNA9wboI+R05MlQzTglLeoWSAazkkqeAYB06/ISuJ9l1lUHEp4vyOLXNZW2lYW7BVve/r14syGMy'
    b'uItyHvMotOjp+qCQRoESKmT3ibEjPeAGLa0FrzVpBOwIjMUZhDcQOXbuawavVnlpLQjejrpJ0bHZXz5TZIG8nS0FR2pceYug8Vsh'
    b'GYY6X9sGOM1CyCMw0Y+xysiQGSXVVpRlIIrfaFiSJll7Sd+RkcYxwUkGH+COKcDYnGpFOJBq06a6gNCEZLwbAS9lLSuxp5j5Tvs1'
    b'0IPPtuGTmNxnZ1yL4BiFzDoYYRZBmkEVbXkNw+W81Vtc6XY8Bhd5482gwKJE+IEDsVObW/YIybAjW3S17+9igDWmzvBCHanDRQ4b'
    b'HamxAOciALl1MUlx6pmjIEeyJULY3uq8tomZp/y+XqB+TKAFaQL8QCeM0A35V7KvIZPjh2T5nVWMTCQs6RykrOQz/dsaxBVx6Y/T'
    b'lAg4yfE8ePO6fhdSpZ5dyyITK/T4+mJgzBPCZR6tkAfYTATJIyLfZOCcaYZ5R4HXW56qJ5yITLSpFKks/XL10iQFBGFifOGOxC6c'
    b'u+YKlgYdGemaKoweGZWCPij+OwvlEMzNy8BXM12WHZ1fJ6111iA2Pf2X/KvpIMOnUAYySGJBAVnZ7AwTBXmOEhJcMAjkw6PVUzg6'
    b'HSulhsrhmOF8yF+9gsxk+KBGCTeNKyd7RE3n2Y2Es+8I4XzNsaMOt7OC5ngSoyx7HeQuXjtBE4xc5e634X2MJd8khtE84zpxUOhQ'
    b'xEXt97AqM1kwewQKThZJj3cFxzuHaSfV62zw8VlaJtrk8SKznuIwdcQRWP4TXSR9U+4LvcSfibBMKaJlQEIFQn8rOMH5AARx/o7Q'
    b'YvgOLFAgL3Ve/T4+DYEiFE9SPMULzuU5bY69kFIh+8zB0P7LcY8q5VMGrHUeqnt3JAW4hgTZRV50XCXXATlbNg/gldX5fGNBcVse'
    b'MqsTk9ZsVrFvT88nwZQqOuKGWkyJKT95tI5CNuxPVPXRAQ9iXz/f2eezVmAG6J4S7Fc0Oqdax6b6pJoHTyemNyOQy023ZSfVT5f/'
    b'nawOcAzsAnxuj2rzH9apHv0VVSODl226edPnaizdh6/up0UQp4yuyfMUfwm8MB10UDOmwOS+ExazkM2uIcGLiTS0pFCjQQVdhq6S'
    b'Zh7kEU0jILMBFBuoHiRPE6vJvt+hsh2IesFyRxDdwRSrm367CG8xQPnBWVWfxeyZxXqcg3cAzL2M1ZolD7liXxpTHlYMH5/v1LM4'
    b'zzdgBT7eSvRQ9ZnJP9F1FJw53tXQ9oDU/g5moCbv89+tpVhDc5ioZTKHtYu9Ka+ZZINjd0heIi34Pq92Z98jFXD3O5fefHsYUKhn'
    b'SK7VO9q2zDbJXdjGs7buQeSlPWSChFxh96EGI+Cn4YZJvFNpsZswSMAdEjcS/eWaa9kwMT6sSrady5qm1Cpp+LlYRv1xvL777vsu'
    b'topTMh5TMalAhX5kAU6Bjj7yRAHZy8nvV0FECsOLMlXIwLXeg6R8Ta+UXxcex48ar9rZNUewR4J8pu3IL8P+YaMs2sJwK7+DwwT6'
    b'4qm70IZMEkx5wyxzJ5s3KkShq2EZT3ssYz+6HtPBv4qyG+LlTwzUzrQSBFpUbO4TAk+m26hpu99KY30lSD7vRfKlVVc20YWfQVhT'
    b'UWUlyWyXOjQIlBDSp8mlwuH+DkynDzl3Ig05OxGGSd+lTbrgYiHZbCe77wI/lsdxqDVc8MIJnv6FhfCiusqZ02edo789cj5Qy8Lt'
    b'EFdR2eulDj8aP/EZX1kj/uCg6isSXa9a1XJTAn9Y72zpc5gJDPGfvVlYKlaCqfsuxoYQQtWy051Wj5xfJ7yxedsjdb6xZWnWc77g'
    b'q2cp83mWSzzfJYt498WcvAbB6bPA1xXDw/IYrNr8l+nmMjaNmLqjT2PnUe4iUYIwH8IaQAUE4+XZqK3yZJtwGA6DYSWhi3kw6c3+'
    b'GRd0e+0qqPlmNVq4Oy4956iiY7YDHKc5cL+JIyWX4e/TLvTzntI7zbUWpxKYJF0TfVCO7eBxIe5n74+7zr7S2boMazgqQuyZN+nq'
    b'12C/CHpsDHpI4Rbamq3Tkyazx7WSIDX6zzu1SsHSI8N+2Mfixe7goVaqj6oDHyLz3Tn1clQN6oPOlWpWRLz1m3S0KsNzj5jv7poS'
    b'9I41+0M/A64buglVVJprQhOSrDUz40+FvQb+XP9HB0Xn41ry8DqUZUvpyfviht9YPZr4oRbxY5rRgBwVgmi567DE34Mwh8f0knGm'
    b'6dCiU/yeAyt4H4jtlyo1VXJaPgB5Me+JcMcHDIJzmy/zEdlmPXlLzDtAdGj9HDoVVwuLpK2ASj7HLVNNTAm7Vkd+6fK38P/3e5wh'
    b'0OSb9Qn8m+fjUqIAVYgHnoji2XLLs1agHAeFQn9MYxmbiDFJmWaYefF+RFSBVyxOQ0gaGu2buFgrHz313cl2JIHz0m3cU3s/xFhe'
    b'bOciVZi+5UFrCPAhLH/FyEyVBEt4pMOfMG5hjGs7ZYq+gaNH1SJd9NgH+GXmW/atZDw/lFU/JH5+ZdJvHfvys+S9YrG5TKAIlk58'
    b'XKo27ozUgCHhx0cS1QkGGrFeVzPgzrZuWWBTzX6PuPGgsyG9/tMkkvywRCJPKiIFnOjS43RxdemHuFIFRIO05BmShpCRMtRZ8osu'
    b'hg5Gj9gtDfiW8oL+YsigvbbInRv+ELy+mNV8JG4/vImXbbDN9gqatsRypV6bPZX6O6mDjOF/tqUf6IGMaa3Zie2m6GohJxdfaE89'
    b'ak2JXafdMZEESG4+hrFQco4ibRKZSVak3w04dHg3RzLFjLTjYxA864dVf/P2dYhacIRLE654N5a0tR7PCQmxzyzX7hYAtTeGHKDv'
    b'EO0oAuy/A7zgrM4cURXChspYjjl+kO3obZHxCnczgejKa6pmP4tau0oytQj6JlDZPVRzU5/cVMeOE4z/CtkW6MfFUMMHdPU6flFp'
    b'eIEiD/t4+1f8gb5c2fg/jdKpsLE3oRQ6+4uX7xvtxvpTitLaw3NMqTs7EDM8qr1WccWGE9UZ6EZWShG9ugsD9nNApNTHWtCna2Tc'
    b'5vhhA4L1bklB9+M/ma6zHjnS0Z9QH4rCIDmHCk+rLpp7iynkNQBAzU+eC5w2axNjwl8hcmGhT6Jp7bvbH2HzneKcrXW35xNVYpn2'
    b'SlD0U0NIGYIgIzleLxv8uyu3aX1Be6leNfbnegsDKd+yHmscJr24VzGolaD5dG0yuAFp50V9LgOzNBhqjmA0ZlrcOKWNx2cjzSVD'
    b'Hfb66yamLTY8T1voGbyqJUDuwD+tC+XoHyHLpU7CyKAmV6WP9e4XinHVehte82uXMbHh4P6C0b09WeAihtX8r8EytuPAkIfHPkHR'
    b'9+1fgij+07aauazTarvvOYtMzmMwFnH5Kjfo12YsTZyXmU3ak4s4WhjhtkcvyNJLmWQS8MsRn3hP69Trzzd8ubnNK26Ibx/Eqarq'
    b'+2Pj+aAJS0JCHsvv91HxJ5FO79/m588D2Jsvel7QZCZhLFSoRMxrwXpMGO+0GsTMEs+xPhMY3vI/ZbdveM3zYKRZBMkObxG/lSUg'
    b'9L4c+81gIIP3/H6fxOpDe6IgETYqzY33XIjSoAW0IQSwez7fb5rWXcj4lkE3V3QQFMSxUPrBvlBv6rN+3cmLQ/QwWql1hfolaRTa'
    b'Uw11g2+oA88bw4BkPI++uatJ1AgyR0Y6Cn/kUHjSYIXGkd3U0C/TftWOvtIXG2c9CXJFeZMhEb9gaMtglfxxqKJY8ddE2L/jyorb'
    b'jBCGGp1109TVlsNp4Gw7F12te8sv+CjuPQlIHG2wYJrMkAsvNVUWqPvl8lalCTEee1m6M0OndtyJk1jQNfPqKeaLxAYMDASqkau4'
    b'vD1mwkIwdAXd5stohlTlU6UGPqAQ+tLTN/lOexxKZIEIUzUqBzP4K8HZmEYGB/8RPmAuo58smBXh1H5khGV4ysWQELxRcWbCgAqa'
    b'CXl4YpwZ/nd5ZH4wooeNAUvCwPUkmw1jkcFIsMmkan8HYyP4A3+m4q0iCX7ATixgAqHn5B051zKq7E44yTebNXO82US992ScW7ZM'
    b'USypKWqipt2Wfa23Spbs/gf8wDpsZriPIL7zymLrWqmAJNFWf4O8ONakhvej1hCLpRo0NBd+n/gtaU7G01fdDYIS43qSUhFD4xac'
    b'j6TBqUe5uRnvyt5DMTw2u78aJsHPUfw4A6sylQY7T0XJMEZdhVmCLyJkbH9MFKPCMPWN/Rk6nJ5q5qg9+z+nCn3wx+l0FljiyQrn'
    b'hDRLjwNpKa/eCNxB4vBS7JxDg2tBlcv6T41TfrmchUpM9+8qyqzzatbvN04jX1lr16I/HJbMDlSPbdLSlQifjvmk5ciA83kRa3k2'
    b'UudZa4g0jwIaGvYTynskPOp9a/sqJUJP1EoCYfuDQfVZMV4i339AhRuYu2iLg3hVW+4HCtIB0p5azSHTHfFeMtVizaofjLTAe4rl'
    b'micLfn2b1zoJno7/N408DmRnhml079K5n4krOWdFBbUhEIf7CHmNzyUCPMYCK3iSyjsRdoEoQv80aWLaSd7KoKFDP0FpahervROs'
    b'v91Xlbry3HaVagiPf29qD+LbeQvq3o7r3aGapECrDowZRrb2Fk+Ck9p3KVByBGDgA+CSD9rRtBz+XI8OH9W1ZZ4+vOoGP8e8r11p'
    b'm76sXvERBJ4uiObi7vi+fdtz5FA6iD1bFi3byMfRCBz/TknbanL8fCDlXbPS+UovGnC/4b2VRvk08+vrmkNsy6hHkY9jNl9TjS0f'
    b'i+QtK3Z9sjQS0uXV51wHdGsmQ54pr0YHJsxJfClg+8qk9k8P4wdruOigrf2/BpdbQa9bogRcr6fzom9LuVtvU2+nUtPzoq984qZ6'
    b'Vw69Bz8jKFzW7lLf395Xbx4Fz504urjumuznSqboaCsecbQifI4/z0S6BF1nls9tTqmJDReHS7WqqAnLYgHuIvn//l1UA27QUYBq'
    b'Em08Cmv5H8bkZ8APP8pYFHrEyae+G9FVjwY4sjHADXBLKsNtXHYEYzcdOAY/0QeNR8OAbwiCLwnY5wcSckvd2dYRB/jQXpGFvXfX'
    b'tt68UAz8tT30BjK+P0MYL5d1DyIWiESdYwuPkcR87/T44aa8DdLaxPAoWORx7BOytTX39KfQj/ktBXCrQ/O/w2MoKvr+Vn2odWfO'
    b'rsanhRaf6jhwHKMPCzq+f+O2+6DPmkuPcPifofQXoWZUEBy3H7fb5YwX2WWYEsKQI/V6yZehp++1wa/HyXddam+s1Echq+e/in+C'
    b'ZS0IXFBBNRU/rpweFlu6B4Hd5wKMv6U9zrIih6FnNlholjja3BSvFgicP3/krXBCRlQQNCU5HdIch4DRNa6gNRUtiCIG8YZDfUlf'
    b'Dpn4blnOa/i6YDFx0wOGvhwkaX90RDsI6Cfug3dO4361GW/C6c23lOwU3LM1iEy2bAZ2Tn1kKEqZUZgCTJAL0vBF+0GBoBmQeI2V'
    b'nX8JxzR/goaUhfJzZc6il4TLNJZJkhre7UBGHxEqLDgZHK3ixqHYDNRLeZpyQjyMakCYSf9goihxSQh7cA1OoF3vb4Xjrp052exi'
    b'trI4azpoN1bPGy5KeYmsdsVJ/vC2NfG97nCZvO+iw7MOjswqOsRr3CjQxafWTkUvzQJ/PvJREIDGGloda0e+oD833LuqngIb0/PO'
    b'rwpp4Tbr6Mn/+jX21+0RrWYK1ojGcA5a9LhXGZpJWq0403OranKvBDs3KPvrQprIfwY9cXASvJQ0KHc5H6MbrUMie7WFO8FWy/Yq'
    b'R0ZM6FQzti5JgUjUNmOgVIb8I5FSDMjpi2lFPGDFD0+GQT5S3n5AekAJDS0lueYGlriKLJCV7UmLhnBMzi+Jb88u+5JPL+RTyC9K'
    b'i7SZxFasIT6NxDP1jeazP+n/2xezDt0CuTFUBYUBvZp0jcKc+EJWgDHIEjsEOUp5dJbjzu5nyIPWu+lluQwlZRLkZ5E4SAAFZM+I'
    b'p5l2Mj+BizpLj/VeX9PwqPIl29egs9cB3TL1/zuRaZq5FFSW7Jz3NzH7cTs49xjs3OKN47S7k1ZxvOyWq7oxvkcXbTyA3I84kT18'
    b'wLCQYe868y4NeRjNXE6Ru/lsnGFFMZVSdaVU40fZQIkfeQWJ2+USDWZb4voKsZgVv1YEQV/TljZkIkxaj++2I1m4LuTKzF8p81Fn'
    b'kVJk8T2uw5ce2ly8Dvw+R/JN6slhyuYke5OFezYhjL7clO+1qrIc/v/whOu0w/yLo4TE30Yz4Ai5KWswFnh6gxuYYIKR8H2jQAUh'
    b'xIodMqf9UPdbIbnmJWdHBTl8+NfDDAAernNFI9wOfq/fHKUkCtJx4eYCQ/31QF8/vM7Kf/MPdHHt05Fuj4KwfzbuWhwNZVIKvBT8'
    b'6EdH2+nFNA9YsjyKWHf0ob0XIAw4DUlmZt2zTIJF5rBHuYSgofvXKivFw9UEgJi8RKxwwzdqu/lz6z74gI0Pfl0WfmQGypzoV4cT'
    b'BrzO4l2NCMR+jNduXaEY1f43je6aTBP1qLIWKoT55OhSugWHGZW96gZvhDgNFuUNKoOdJoOE/5aIWwMmzAeD/YGyyW13aCraHSJb'
    b'RbbDFTZuwuqrxckM4vghrTNOPMSkQuYidDMCG1xDbQwLz8jmZqfPtWAsdoCAIor0WvMLTxe1TIhZkkMh4+j6xSHyP7Ovxaj6HGUQ'
    b'3ar16gbiKdarx9qvr2MvIMnQB2TgJuWbVSuGJQ0hALcqUqDwpnpnbzSf+o8iGfmXJgJAjgLjC6VHPkKHBF/ZuEbyIxfZ/dO/Fai0'
    b'Q9U4WQ/zsGEPdLMZzP9Q+LdWITVlAIXoZXUs+oCqt+LP35euyL+AfFsBjbPAcesbasozZmspsc4TTTLI5RTCqIXpxagKki3jwa7G'
    b'U/IvPnao/ywCovrI+rA7VAI7qZ4D4t8Xsh1vg4sP7NWn1qwqxncrYNHh3gYO65vjf6iYVTHgO0YzEfJbfLIsRU8GqGis37jLfZop'
    b'FMGWPEcKk5DlPSjjMfDCB+wicljhA4RD4h4gURQBhi/u8EH9UyAVgp2Wr9j8nyx+V3XOanbqfa1P0U6OoYOunyxdlfDNUcSLIfRv'
    b'1nYTiqmfyhhQoV8K+y+IIyyUTBIvYcoutYIWThERLuvUNp+I5z+ReUf3abbhOkM8Cc6R9ixZh5WvLz0X5lavZ2PE64gSsFa3Nb/m'
    b'C2W22mu3L8iT5QdMtZ9ZZodZ3n3//y0Kg9PPhwbf57hSisIQiEXcEXfeewJYDVVtibzq/HGl2fPWshmkSp/uxh9rW9RF8zFzGlIS'
    b'EvIe6DF6wSmOVKOQSRa6Xv3+z2xLCRyHKaDe5nJESL4bpTM1ONou+qVGboT3I8TMTfc4OuLQE3cuJxEfoM1kaou+Y8YH3O8r0NT5'
    b'qQc0IPlfBcqQLsecuV4M6D0jmkL0OqB7PHcV96y9EjsBNKA7EQUB3zxayjiPtTRYT6nHGj9p+svLnGk3DgQ8svOUbUowWWJJ2p5c'
    b'ZnAW/Yb2/P8ftyvgV2/j+wpou6MzUMdV3dV2q5wJiBDb+3le6YAWsi0hdlCiIqcXsPJRAQnzyNFINylr9ri8EsALPmZtGh4EMjst'
    b'8YiI0rCC8l+FSPiv4n5azxdGHVGCaLL6avaJCY1wRuHKtY9K9b/90HBVWrJDkpuDss4rpaeJCNekS7XjEJ7E95d68OAqDM2Tg7YA'
    b'4GdZeucZ0MjT/dc5JG2gZ2AHBAmZapMELPz87U85bttMmvSloEod8TFsmWpehOJCXBGDfv+pzkerVMBXNuI7vy9XUHuTbn90yaMr'
    b'w7Aw+uy8t1HsgVbgawrG+NCikxl+JKQ8E3JbGSBcfet3c7iIaTEGvf688E1mYM/w4CoMq5TvlFqqLHq2LU3ypbS6wUz0nNSwHbf2'
    b'b2U5s7IKxNylS1YyzIqza0+EwYn/lVb198sOTYEMB2wvcI0lbZ3BgFEmuGiXPR8uuUM3Qp4SnUPgWeUAptW45PXNdeTAFxI9us4m'
    b'HrJP6/9GhlU/e4KvEZdsIydUyZXM0qD9X81B+7AdAGV3X7lD6dNfb08nF1fc6Ztk+rureayj8fPREI6/fJn7SmxE1XDGaIJS4FA1'
    b'T0pFOpilHEl3sfDpc+t1wozIGAzw/+oMhOJGuiTkRdHx/ez1TfEgwEcihu9PMCp8b6mBZPqy7jVppJCn/h86g8e00U6dKunczcd9'
    b'9Jnrddfsvjy8/+s/qEuAZHTzRVpQcKHhAdye7x+y63pn3+TSE1pP6b12F7ti8INvqflvCMp1GVLyLhqZhztiYGJNKNOR1P/4vsFO'
    b'lnTIDiGZuLGDJ8S7j1nSi+otkAtIPFMJqNiqXUMsqKTn9i1b8tR0GaaSF0v3oiRl0U47OtGT2ydKYQeH+GXclqEigaRN/W/fM59m'
    b'Y3JVX+eCuQCvhbXdq7/L3KU/5kDyR5HND63DxpcD1AVFp6O+UHw+fi+1u6czJCf2R4NIk9w+N80J1gzdKTjxrsvD7IzMz3sTPHn4'
    b'M+wSm0LR0HW8emkJemj6KJaU8W7A9AG8nOtHAT3BkXGwUz9COs6ffwbfRdaybj0O+pu8qoZjhyEMvfT9WAQLGv6nr7Ag/zxemGdQ'
    b'5nqOf745fWh58N8Pn7hX9mfAUUcRJL/rfKX2e7uwkbHT8w/xFnRWKb6W6o5jVJnDyD1Csx6g2k3hQcrKFnD+RmOuEdfakf6uYLLd'
    b'TKbIgjZbhaABGC7P9OrYFDUeM3twOmqE19wKdDcHt3mcxJSUOD9vPKe8Txb4p7wTcEezsaQbKv/nX9xC5UxeN1KF6VW7NVbg805+'
    b'x8HAoOWA52+delUhb7WA5RlMiZfY3Fnrh/VOk6866kSJanu/ObTXeUwlw/SvxZg4unwVcLmo7b/PAVULFilpMWj4jQbltpnve14G'
    b'WShtEC2KonEAcDUL9Z0E478BuezQdYZwotn41zj3EGHuCwwJKBIzWcG8I4bhUDPEGofEf8lEbMMNR72w3p2EcUQ6vhKUDwVlX6Ra'
    b'82u6qNfF3QYkoMyXyhYSHldseebvn2vfvLABMR+dx2RWhIwHaLYH7OAU/A7+nmplYaWORrO+0mfaMTNrXMTpav77btvvMqOGlO2O'
    b'13rTth+eCye55VljU6/L3nOfUYsC84uBhO/yYgBDqNOzhL5Yk9nqStEHK+I/kv3HdAQIkuYbjxKE0MNBC3cFza007J+yduCzi+dB'
    b'pPftJziTgmsj0Qba444UKarQb+iMBcRv14vbLzcN6PrKUXZt9ulKGqM/sEC3+FhSQEyofjCm5u5LOTQSLCoWWjJHZ+qFT3+pYN/Q'
    b'ZONFS+QAeW4FAp5ZALYjJwvt01qsvx85AWtoPryMQoS4VNvnFRqMA+/h014b9I8uJv5P0vIISXullERGDo3zEgDe71DBSPersvz0'
    b'+V26GiY06o+++WujrsUak5xpumMrLHGGIaCCmVBDr8Fc3TrnltjTrKyp7kvlkzfjFLNRFKLHTJssPqARgUMDH0BGKbLiiF7g6KQH'
    b'Vev7vZG5sd9/NNWG6bBIUCV6MgSlzulZqkESFPekhRjgnT+6vRHpvoDuvLhHVEA6yGDRy0HcH63zYWiL/x00YAfoB1RDg2uia9sn'
    b'2RlM4RIW6xXq7Jse581zz9lJZsmZWslu+5MBZBWGF4RZeXerPdD5Ynpn+zPYAUE3H3G+6r/hF9EnEzSgenPF7qlomDer3+uLomz8'
    b'sujWz7wvrLJ/ivHiamrQiULdO+ogpysIVxFTvOxGH0vQEJLG85+cewBzifUZcdxs/co13FyUZLfu5+LPHb67OWuOJegTP4Ed03k3'
    b'+NIIGHHb0SCVZCA7V17YA3NEKR7eoU37KpWadhLBliu5lUcJW+UHY/T/O5HhA7a2A1+qCLtdWaeDfz0Noz7iwMFn183qFSgPk90J'
    b'k0HaarJbr4ryUYMUTgZXPM/BKWqQOkm1dO3Ewg3JtWEYAIzpFdSHyRMyftiX438GnxmYgTTufq7dqEItjiYCVawEfAqQpEh813nS'
    b'rHe0LIXbrzi1t3shd2jjKuyWBtbWlR9kBT90QkrM92NzjFRYjf4thqT/DytUEKIrx29kpsE0Wtr1FBvovKYON0xAsE5cs4RJMiqb'
    b'/YNB2F6e6i2idsgSfgXSvKcK/gXlaIx48ex89FV+udDYxBEfW8kuoUPZ/5UQfV2/ASHc7oJvHcJZ9JvxqK0b/D3M50T+iHmFAgH1'
    b'uQxFD9svFEV4/KB9TUdbLsy8lrJgQn5GmYTPRQ6peZPElTfhf78NHkQPaumr2zGSz4yy3c5WWNOgbc3RQpwrFa6FpEFr4x5zGh22'
    b'hQ6xwPDthWSkpqXI8508LXnFmPFo/R9QsJ1td44FuACEvlczxWSVhbmS4fUZrs6yzqEKGo9LPBsTIBELauBmKZPk3tmn8a44Ftge'
    b'66+hy296Nv3YzBWePZPdISEPq5XBxrJWFaGHFO/HeWwsvp6R584FlDJPh0OxJOHlnyJ9yIV1XY6J0ZrfCQYN+Ylnx7ik6L/jSqIs'
    b'spBF5Xta/bnngYODo8CKU7E3ro0GqHeD9FygNTF7yguoZ5uZa3BHFo/ZU3bEy3f1m+Ad0ZwA7RjKEh7T9v7++tG8LIC//xRNDbs9'
    b'Z37oxrd85+Whv7nFU326+4RiUSSK8ypx04hMnbM/9QJKzr+LV+ydwOWCF3EvBY9BMfNELw7NOgtoB5Cl9Zql9Wog2HC3rz4n7d/O'
    b'yoXEdZd48Uwc1JfXxgEclJdWEEiYa1d/9wnc9dthyVfPvGfnTIpXtjKjELXjLy7mO80tYTQP/BwZOYAlF8njMQqZWrc3wcM5n8Wy'
    b'pPv1uwMSEwSEn+hHnVkxABIgt88ka2UBiZ/ef6g2R1I8IWEy3v6rbwDmvbscIpTHMKZaLEpguuZeFdrkW8//qlfRtqJK5EhNgPrt'
    b'2qPjoREA8NcGTePLdSyt+AEfYgGouhM9ubvd25q3YnxjR5MXFU2f1O2zIkfPcuG1lhQURywSQUE0dFs4g5vE3UNVq7QAjMiQh5PG'
    b'LwS4+noTmCDfXKxqBu88h2el18a46PL3b2pp2aPPEY3awNFkWzbCXze//BpJhNgMcyZaQdMXh6Nq6alaKRCEmDbXx4g4zVL0VIpo'
    b'rwM6oUWFVisrJWxCzrKu0uonjuVdptfMOPF+f7/gqadAK3LxSv5PJn76wzX9rlegaQkGVPMDJ8LZJRjtdiW+5HnyzzcZqtphozuf'
    b'/AZXoT8X2BLaJAGJHZ+xBIiIdlEExJt9gef79cNt13RMt2jvcMWNM59DzScNCh/SqNr+MxTkZyNuZdwvPmt1TddtM1dkxfrMAcSw'
    b'a1fHw9FTKNqNOPvyOOsl1fr7ksDgR4TL3o0dWCeX1B/9eSDtLC7egjDdIm3AhfVXvLfCnB//VHHLa7BKnxAq4tJJWWFqhxV2qfY2'
    b'wuevlamteMudZPcxTCKuNlzeo3OEhjg5h7Ac9u2QI1pVJZ1LePlujrMYTAYPiHKm5xmpPOocSjcJPEKHPfMb2LyLN3y0MHiOWiP6'
    b'UMgMVRKZAjlgZGWN5JB/UiSWT/NqBS2pUbDQWErl8fYMZrPHNM0KoL1QFHHc/EpTf7R0N8Eie2LlxswlxvDAQiOvb6uNhOPb9HyS'
    b'Xv2dbV1Ic90gx7fBDrmsr9tB7UWV36UllXx4j/6KK3vFTmuJbRYuKoIpuHDJs7w+gKkky9n5oLWf4xUVgGTSKOOG8Okc3wuaga3T'
    b'r4G78wHAFaqKidneu9dtZvGPR2QBPaLIcjEstb9iAuRg6Q/HRWKH1uEL3Un6GteKLdCwKUzCxvUJ5g6z3YngMP6CG59i8MfX1y3b'
    b'/d5vZf68F9aj1xHN0YraAop7tnReK/xfBJ1h2wHmda73fwsAMbLtNfKy4WqbP4OgkeCEOL8EUVvkgtMa6jlwY0MDZDOGTFf4KC1P'
    b'8lXY7xoZHBEKTqmbosYERPtFotQAczgONccGDI6Mz4qr/ck6nhjo7cuGRkYEcfWxdumqnhGj5pZ6Y6gNtIFTbAxhYwcQtxGBr1R9'
    b'ap+GjEilSVo/v3NxDuFsZW+a+RHbO75b2s1chPo/SYavrg3Qc2iJ86ep3k8eMdkbJ/1OpXCDDWIAwgoj1qt9wS83czG7RJoTsmUh'
    b'vUtpxs7uj6LmvZqpN2GrA4P1Q1ZZeaHB51WTLODYZZz5bje//yenI1jcSs5MdLh0jn23c5XdYb6kLoYZs88zuujO0k2wPuNpn+oJ'
    b'KrdR5aknOU3tnTHGml4wttnn8QTryZo7jti6deu3t23b9ozpj9588z90NUwlvLn1P3yZcu++++6PRD8x/UD0z52lb1BH6b4ednIl'
    b'8Awq8y9Uxw9Fb/j4L3/84x//jrNMLKThv12aupzh30CbFhGD8qI9K+GrPeqMK8WaTFCZYnf+1HnPyQxgWY3xjRxGhfLpypCAWFlS'
    b'hXbOEA6G8rBd2BVPe2508sThzTffvE1MAzP/3TvvvPP5O+9sIcbAR2KsSr4gMK7y/5Ky7Da9adOmIH5v2xaBTX5ata4yEDoqu5k6'
    b'qJv4B/r/C+7XWTpCef9AdFIU95KI/6Jfif6ls04cPLSG4btus8/Qm6E0bb1kr9tUVUNHEPUz/B8G2AWcoUAyhNzQw1deY45U04vA'
    b'I+w6dajs1nYvQXkI5BkqmGc96gmXNWIQ435TjHKgxICJiX5dhamldTyhvH9HmWnh8g5l/050E0EDISz0X4xdXSPRtR9WmZPck+tM'
    b'91VJQCjfH7y7bevfcu3p+4g6/oF6+O+6+D+RQkLtdYuZ/T0ndYWH8TvMW/uraAHKh6NVxG5BSIhHCDJT/7qLqhCDY42NKDW+ocpR'
    b'clX2GcpZOGiYMfMFqG42/o2XZLWLsRk7AfGbxS0TM9SAOUR/k5gb5oEsKLpqEN/ftesO5fuFBUCidzxUgcH3JKEBUyr9T120LVwn'
    b'gV2utbmvrgLCGtHBJBz0G0HA0OKfi/6d6Br1Wkj8Ck3FRScGaqf7aL90iE6qDPHG4+KRSlvj6TqbrM1jd6gUZHrYiO323KujzlTe'
    b'iEMChfUZOEPNXDwybXPAZ+KCJe915osZfug3QuOix3Nzpj7VCTHGD2ASmM6M9z9EN0WVBYSFQAxLzGx/VWZeDxHOUJ/P/6yTFsE5'
    b'5dmV7sn3EdqIKP3vKiB0X9gc/gHh4DLv+FRA/39I+rTgeqeS4Bo3qJ3uph2LNyrNwik/9ohevSaxPcTEgY5QJfeDoQMJp5spT6kc'
    b'ruLpZSGgh2rUHJRGiDusvcloeVTXaBhOKA3hsUk0ERqEmATt4X+492c8vkJ0ssRUXQWE8vwrEXlTmc0+VUBpuxAOPdT5w9IQ4K9E'
    b'fyz6Vem+ugoI5fkR5WF+/f4HhkE+FUDDUboEW3Gdn/rUxEDtd6XbMr4/XfeWUZ4NonMq18OQvWHmArfqOdceEtAi9pRvTtRzz479'
    b'QeVwmLpsrYGYEa91iguh82gT7B3QdcuxUYcYA6FwUEz7Tf/3mL+akVLnlykfeRPz/nufKqC0EBCJWVWm6ywE9Yh2v7n9P/4vkH7/'
    b'TVUB4eHFz6avWTxHPF+CNZvTJQFxehKGGWJufBxYkbnEmu9JD5OZhWsrJJz3tDXkSu3a2nh5qI/tYVZDNnaEpBUzGiwlTVpET0Ep'
    b'XP4wQsbl94k6SlqGMspzDpdVvZDhrlKbJSRmE/N9UYzSk4BQnmYN4hc+FTBzn56uMwTE/2zuzVuhLABU5n8V9SAgYpjySxjf+c/8'
    b'5Cc/+Sc+HXCeX5Se9W+6PeuoQ+0SY+F5u0bHUgS1UXx50hQmIRWlBbe0u611Z0uerptIUYfy7TXfRAfNCmifHh3oxgq/CI+DVvtU'
    b'V1DWvumoYGgfbV2qkbCM5biOX/ZhXW94a9znAGbmngREWVXXMdGPtm/f/nuQfm9O6UlAqM4/cvFKUJmeBAT+DcrzUUlAnPzh5t2/'
    b'7dMBC4ij088a9/VrnsWnxw7WAI5aC27YKc5CIkWQgojZupIOUoTBn6HFp7bprXKxjnBHyVToLQuJI5WG+LMN3Ri2g4sWDhAReitZ'
    b'X2Fw5d+kl9VxUZbyYIg5avWLl7J+EkPT9SMggPLtmp4tCEZL9BFEPSl9tgSEBdNH5E0Cgmfz6UArASH6A58eNzDc3uL2eUEMOyPi'
    b'k5j/K2rnW3X+OoLCwoC9YT6lHJ2szu/qYcXmccqY7z5W2dHdJsF7YHCjn/pBt/rUwFCdGCaTfQL1q9l9FK1jIhZzDSAgYOCDohjP'
    b'QwgMb+hyTXR02tEp6vy7XntqleltiDFtX/hV6Tlm2BcaBYTybNv6t3rWBjvFmADhsNqMepOe3ekBpf+LsuqP1qB8dIrYC4jFis2N'
    b'lcsrq2oA5PX10orNvjbtmTXoJovdg33j1/Uieo7CWwYSV/Wwy1CSthglC2ahfv1nRoOYEhBqWt8hwkcB/QoIAMMqL96UDCl+KmJD'
    b'l/CH0PEHJeb+Za8uzirTjw3iNILKz/ErtAqfDqge7C1hgyCffvd8XyMCBMR7GmLQRvFDWJNsDGgS+h8OTM2CQ/nv9LDkLn47uSsk'
    b'HFjYGBq7ee2jVhrLyEE3Sk8f69A9JjrW75hIL4Hdt054zEYMy9WpQfoFEZ7rJloFwoOPk4xA+hCPRSVjiEEERDPKDAwjJs3ix9u2'
    b'/aWTK0PlexIQQHkOlp7jWrPWUq7TAuIoDlo+PRaYDmUQxkJU/k0wrHt0OjaGxUeSTaLf8HFNQBglm9+n5rPhBKOtG35R+93bh0eX'
    b'qJLBJcESlXBZ1/1i2Uik8IXQbwLKXPQ51tCzp8YyCQWCzZxwOq7ZY+knUaeASFD5mAZ1fVDPlm6V6UdAvOG8uvZMRyhrO3HOAuJH'
    b'PjUWoNdXO2PWbT8aNGm0RdEV2yJi4ZSOZ+nUolAJSnte57r6RpSBFqIy2C1SJ3wmXXssoBcSC6tK6g+h6WasYGsH5SVUd5ry3M4w'
    b'w6fSy7/ul3+SIYZPBfSiCNR53mXH0tOyXwHhWYM/ppfmN+N9yinNLs1FL32Ga7hYZahcPwKCRVpxbZc5k57FRszQavycuGGPjYES'
    b'zVhtbIfbImELijZOh6b/p9Fq3dNv8akCSlsGf9CpVWVw8lGviHJ0wBjrx88PSDdPfAdeTBgsdTxQNWiF8uJqygY6DTtbq068Nq95'
    b'GIGW0jLGns5tR4tQ+bEMMNOvgFCePzKT4Q59RnRa9Gt6Z+qycMBBqpI7fDNUtmcBAZRvc5pd8fPgLYp95Jf8L2kPDW7YIw4Cvmy0'
    b'psw+mjMiPSmdPTX3uf3T469Pw221TXbbTlrGlqr2B9q060vToZUXgI0UdON3iWIKRsfwjdBLXOnTPUN1IDROWTgcYBjiUzOg6xz0'
    b'i6/sizFKsID4JbMPdr++VlFALEtlmikYetvWv1Vd/8rZe4Z7/F9Tn2dGTlYRELo2hshdopb3ZqER3pouMvJIM3ZoCDrudfIMxBBk'
    b'Ou+nzrsPrVfH4x4KE0Cmktej2vWTyhsekzpCF8VflVwJRhJ+oFinkYYaUv37srTqpb7iF0w8zLazFL4mqtcNXasIttGvoXQuYOs/'
    b'AVXoZaF3qlj2JSBYLs7sxVHRL01oEkx9/qCKkOkET1um2RHoBz5VCcrPWo6DFlTXfDyIXWKMDJMYCFeVmDQtUuyorapdYmu47I7r'
    b'qjvOs1UZXPkYWpxKHS6kazZo2GMJPcgG2wPSUIPl2v2Ep9tr7WGdk2ZAH4GZjbOWzDudnHzVcf+eiNWfVYCQSeSkkQEaBcKGo5PG'
    b'Bu79k5/PG3Rc+v+xO68dXdYOMaORNAfipzzuU11RCgSThhb7Wrlqjx30IHfpRWCE4aGSG3bPW/urzGFL35ZMjmaic2kIghEnekun'
    b'n7Ff/P7InJHRJ9SGsCvsF213Emllw/luCYu2w1+dZ6jMrFvlmT1rH+FOLeIalVaFjg30gFh0YzGXBUTPDlSqY6slL0ze4DGpND7Q'
    b'RQuBDxEKTsf9+ywS19ftacPhjIyWiFAFM8IUMPN2lTaqtnqwnQG9V6hOFn4hEGi/o7sYa1DowZIb6idWlejlu65WS1AZhglXRZTd'
    b'g1SVkFnOx6BeS2+iTMVUk44sBT9VEg6XkuDIyBgG1BaZZUtBjo5Kax7IgKg6FtG+zS/JIaoYOk8U7EB1wEONT3zcU3XqE3i8F/sV'
    b'Uh6hYK3hul7kRqUlRxXUwOMebqQFZIfLUl/5sVe8OE7Gy4zZBbYytZMn1e5wTKo006C8TF+mLfpPP/roo32vK9G13zCfJOFwui7N'
    b'ZCRhpjzrh+3LHqEPwLJYAnGwlFZM/9D6smbAC+RcGo6IdqJF6FhMeep3aBci0l90ckZGAbULOhnaV1phyaKqSs5+yreU/G6DRIaq'
    b'bIxMUDkCNZdnAK+p7T/q05MLS+Pyg98gzacrwz1/sy0CA9ABS++j3r2LYQdjtzDq6Hi3PthB58FPY3znkTOGBrWNLe7INot2eJbi'
    b'aJqB02/8fGDiloGRlE4ndCxpEp0Ml81Q/gidIKJs2B1EPS1XGGvoYdchHMSoaa0GL2Mgq6zK88EO80Es7REWSHKucbycx5IdDaKy'
    b'DSRj/kDtgkVX9PwnnEQa6y1oS8nG9bqoY6RqnacNEl91TY9exMnBME1pYneYiFAGlWB7RIqGnYyW7FHY1/gK6azyETlYxzP6sLEo'
    b'Rr/XpeFFumbKI5ohkNAmJLgmKjpVRu+grbiTQa2PTW/1f6X+YwsI5zv9xyDJ1GNH7aBs9+oGt9Hd5ofka3GiX74Ya+gFMMZLnmHJ'
    b'aMm2ez05UalM7HloVa4kHOJlY6dgShW7xQ4bLc+KZggH5cEBhkA0DHlGJiJwxtxAbWCFO5MP1aZe0pE4JMyiFSuE9Zsdr2bEeOgX'
    b'qodQilwzrdLsaZHjxIHe2i+Bl5E2592gU5XVKWsPh0QX9IKLLc71gnGQIoYEAgHBQ90XmjUEBJLS14lwzU5BaXb4dMaEQx3Tl9Ec'
    b'/beA2gAdD/aH1C7RFvB+3KXjKrW1J/T7ZZ8rnKb6heoKDUWUjPdcq+M2ffMCehEN1lq/nJ4MMsrPuK1hfQYv3MweW/vpiABpsAIr'
    b'DUPSfvtQEPILgdKTC2zG+MKdCLu1tdQqAYJA55Kh+yptCk3U7ZT2AlOzAdR20Tq1nZ5jQuoaGO6pizqTgJg/RslusPSMF+OXA5O+'
    b'7NO9Y3pTngNoBBYOV5qFg+pn34ILHnZgSEoLcI40jxvpYdBU/Ddj3KH24TZ3yUNT2kdbz16dR5NgP1h8Ih4TrdBvAs8iXEhPxnY6'
    b'mZ5iM6gstgzKUR4hxHHGpkfzHnopG8yg6SVdRbL6dE9wz3DJGgQBQYsAt/qNdxqxKkIg6RqM+1An9zh/w1oP/cfVFaMmTl7jE7Un'
    b'oyXcNpiRSMPJw0rruMW+8uB38zFlnRRQGhoozH0Y4aH21JOBm/wqy9KAaPfuzOisRmfTm1GBjYpFnD0Rx8udJHs7qNxTFjZ4WBYq'
    b'n/4zv3zE18D2EdKeBqLfjDFnhO5S2m73MsyBZy1ijMG31Xc8ba0Rg+OqKrMMyveabVh7pqa+u9DJpL9OutpoP5vy4jRIe6PetNIZ'
    b'9+zcCbUDDKiXFEMDXpqPF/UBegpAqzJJSyi0Af3HEh07G7nnQD0MSa3jTtshGpaSuwzpV0Tz15o8xnDHc3/q/fV7vb8/cUUa/GD0'
    b'/+5W/grKj3fuWYSB2sRB/SZeatqan5m4nphaZeioTqd2jnBQvUyrDhSvY15ALwmDI5I0Xl6/QiLBH3eLiHog3Gcvu0cgTP6LIgQA'
    b'PUrxgXR9Ylt+6HxjGZlqvkNMR/CgAzqikZ6jA3IcySN0FErf5awYClnnw1Cypeu98sauWHQklOUIU4s6bvbUDLfH4xZSqX23NZJm'
    b'tIBdpAtvMr/EC3wkZ6kMBIvKElAUpxci8CzQMXwe/JE+9nV+M7U5beR8j3lwXZMeo/OYsKKXXMbsQd8NI+RNDyfoAPBjCI3BY/8I'
    b'P6Dj2ocffvBdfltotN3sSXnvVttZLsJutUztpifNwe36qNtzsjlgg+hoA8loAffgyZGq0CT6ERKUaS6nujA+JnsEzlGFrUN509AC'
    b'raLj0ML3idGL4UzX+IwZwwffWt/jBt9Wv/FbWNosxJW2RhSzZm5bTDOuFw1lqwTVG2szmtpzX51ehgHz6QWmaFTJcImQqMVPQXWt'
    b'su3hiNTP8OA0w5+3dtF1LprexBsPH6pi8MqoHwwdygJA32KnvSD3tvsmHmocSBqG2tTQ9rRU/WFzSO3Yxxl+ORl9IAkJS9wkeXFM'
    b'ad6bsyfQqKjXNoZpY6YamdJ2ecFX16GFzqOFpHgTM+8nDz2GDn2nl/XuCT4U799GyeN8V52bEYq+DLUlpjwZfjC1PiOUoc4/IiYu'
    b'vHP7geolDmUhHNx+z+vesuZQF5KQaDLstNyLoCoI22XhwPqLWLJLmn6T1rAJSjugPbgHOtDcU+neMJBhBB2/TU3GCISU9zT0Piex'
    b'X0UIfn2frn40yrvSzHtZv6cNjhLsKrtcaQw7Pux3uzzVx1DnfBIOPrLrd7Y51A2EhF5uYeARccTPoa+9NmyoYjflN/hvA1KK/bcm'
    b'MnWA8iQnmVuqo1E9VQNTesSl0LmNJNETKe3+KvtIZMyE3h1xPJ6mHTgpoHS+A9/t49Tb6/d+C+62EdATrHGkxX77VQe7buOslPa8'
    b'ONSPgNC94qlLmEPqSJ0a2+9lzWFY0AtmCvSwJXHyWUdYrO9Hnac+1fVlj0eL5eKirp5sakhvpaFI87V17gnfG16cS1w/ajACJftT'
    b'9AG9t+S/cErM1uzRuMnfLra303GVBQSrebt+S+WJAC3+ZlddFu1hrahr+Wbo+yftg3qS5sD3z1OZwwYMrRdN2PBicRckRt3FOWfr'
    b'CWp4zE0fSUMY1992cx7OifDERDg12B7cIx2gwSJESKPnE6VVgQ1DDv0niE3LqETzFXofTCeygGmnjrE5DO9Q/2/5G+EXUwwfEBhK'
    b'YxNnBPJitQO0TWwL5J1hW2gF1YcfRNIajup6Pff0/vbMhKRvnaYyccrLTlCzgFgGro/IEu0tSTjwIazCMeZvy9idgHCBoVX+hnsj'
    b'4gC83GojFPI5TzvbA0KGxhr3ouNuGrbvtaHB6j9+/qdVrieHm0mD3gHa4VP4JOh4lnfl2aHj1tBu4zff2UxHnI9iZyn93+MZqRge'
    b'6rjFmgDbHrQMuEK62lLhPq+8O3T9t3XsWWug/egb7mrRJomLOpa7zI899OKZy2YNBR8iqXJ9BQlNoKwoBRy92azO2lZxiUagfM1T'
    b'Y2zLFlNnCBESnJ89FFPDLgfPRbWl57uexrmqEwcfhMZ8UEdD4LvnjQCx1hDiO4p2iNDQwm5DL2/mQ30PPwcdI36I3hsGQTQ6vBIX'
    b'wfw6fmghcaBZSFjraF6E11dYN9eVfBzKq5K3dNppK2MWoI/ApjmXLa3LMxx9bxRMg1Edm6Y1ikYNgUbqRqzx7UztwQ0jbA9OW+m0'
    b'Kz5uisyCfq9xrxdenDQm/T6Dmktd+r14+h7EJH3YWEYVZl6EIBS9tY7v+V1gOH62maGBzqFlIAAIB7BRx3Mus9vn2NSZ/6Gl6Rix'
    b'RpznON+OuvV7rSjtX0Fs0r57eNXJUOiChUPy1UHodzV0Z8wS9JFwp44dtEofid5kR6l3qAWqcwsNTg0tZj8SEBZKO+gei14t0vSb'
    b'8SdaDr0hDWcP5xAGyn/CQiPsGPr9gP+zkGiRhN0jbvBs8jrjORzZe2SB+l5iyA36Tst5J3oWbAR4qRYamhmNZz0ShdtA51/3jMMW'
    b'13PK/w+pjrf8/o7p2in6dKy1IQ/fDUZGMFhoEAimP01teqaKSGQsA6eupMH2HBMiYxagj7IEBtWRj4RwSGNAeo6+Fnq1gq6xq5WA'
    b'0DVe8fUwXobtQWlMmX2KINBv1n8gII5yTmkECiE/PVjqRde4V9vNfwSGflOGXrOhl/PQhTgEB2EUJ88qEAC6trStmd6Kft6TMCzv'
    b'y0xMjI7QDPT7AOm8N/9P2gFa4LSfwDQTLuUa8V/gWZVWLK6zNrLPnQPpvK+PRYXxGCGk/yzYYyaBoctRXXdFud5eoPIYqffxbBZI'
    b'qa2dLO49Y/SgD0Tgl03+aFAh1dUgaglEq7rWuVfHVfYZDwvYlzFt7V6olvq9wYxB3ACWsjN2Pu1zW2yEm56rn2YGdj5H+EQ0Lf3H'
    b'Cw+nrYvNc/FKW+O6afBtVWSYQ/U9L3pJ91uLa6/qYkYBXwGEG0x3GGHm00mwXbKww+uV2QiGSiyTTsJwte+/2EoOA6Wffyv3rHOs'
    b'ccEY2bC1vtK2l+08fAMbN4NhzayhqZWhNNoH76rvEPJ8c9WRtNVPSm2NKO3zL/r0OEIfKzbztXAoppz4iM2M1itUx2I13hMeSlAn'
    b'TjqfJmNYMkrpd7lHTLEIUD9JowdiGEFvFyqu6iSACOexn6Sw/RgxSbtUvm/3mufNCC3VWYYfqodx+jUas4Uaw6995boQXM4Hw7Pi'
    b'MRHM2TCFC8QgK5T+qYUhPTV0C8aJDNOCbp+FA4a7ltqNrvkdfxcMhTHNqyOClncaw8T0jpWXFZYFU9NLK53r8u4L4ajfr4mum3mv'
    b'k8+nBgbahurcICqM4n7/CPA1rbSojBGGGiyeizEtlgSEBQYMOtAYkUavOvCVSEuGU7TjcmPFQMY5xtRhhddvmOEC7sEud0DJtuTH'
    b'8mHSij1E9Tt5CX5UZmr9T8ZNjaFbN0ydW49Q8HVwGMIWcgOm070ebBJkEZuT/Incuzdsi2jBlEKkbdE7ftTvGcaOZ9cR4YeRFkaf'
    b'IWASyC9CSN5EWJCGsCKt9J3Wc470KFSCzqXZomKqEyid9/4Rz6BjLYZCXQMbF++wVVtq+4wZIw43uE0ijGF80GTA5LizBm3iXjXg'
    b'J1V3w1Qo0LkIta/GVQxtlMZUHlrDeREMVPhE6Hey4hdMyf3pPwKi0CD0m/1ECN9P3paNE6bSuYgUrmOxIlXp2D2u0LjTFvL6D6My'
    b'TMFWslL0ktekoIU1GPAsDKiT6Eotw+/pXNICEIZthz5A53ebkYt7ZKgQ70FC1EktoXt5hm+q+2XdRcO9+D65/47X7waVv0t1hW+M'
    b'BQLPlYTE7kHbT8aIQB+TXqXYNBjy7zPBKDVPIare5N/QMDRQY8bbM/lDFLYDHfGmRBDcVIMs7AScF8FoMHWo6vq91ur7DCetBF1n'
    b'Y8qjvw3jbc5ZdQ9DqOpFdaYn//tusyLKg00E4YpdoaX1X+nP+fmOJy2lHXQvKy0g0kIr0p5NWk+n8ggF5Y1FWUnY1Ql9B4ysrbSG'
    b'S9y3s2VMCtwbM+8evYAoaRP839NKC+gXakAY8ai7MMAB/d/A+Nhj5Fg3APSbXpc0tnErdhYz82IEDFuFKAQJDVbXaOkKDFMpzylf'
    b'Y4abMT2vy58gAKvrREAQWaujVT/djzWdk6rjJYYdPh3g2c1QXTUIvXNsCTxbYUvgKEJ4IsQLG4L+ozmhFRRrWfQs2EOID9L3qt5m'
    b'+DrMeCStIdmwICJg19ZOMkYQ+sg0MvwKZvQMIua1B1JLAT0xmoDqbV55uMY9ZsPmPPq/wb16w34I+k/wXYKZJgHxmsvT+7e0xFsQ'
    b'YjjDSDejMZspMfDFMEHHJCAwvonf7/8KdSAMXKQBHn6EO7rfH8OlzelZ9dyo91z/SjdmUh5mFSJqmMoVU9FK22INCDvHM3oH2HeS'
    b'Y9NeZ0vCcODvBfzNWGSFcCrahp6BIzaVYgYmY8KhD43xD23ipoVD0iqiZ3WP1PdUWDuo3pfpfc30abovCQGYpDl+Aa7bOPMw54+W'
    b'gVGM8Hhtg5ioYTPFCLPDuDN2L1dZfDM4j8dmEhCx9kFHysAgCMu22w/qHPfCLMdVBJaFW+yW7jojnLue6yUXaQtsDmkq2ElRv+8n'
    b'eu+SMEKbqn3HKd0ntplDvgZUtjXs1zFv6DwfoYbBKstgTjeGGHYoDYPdQRqOs9YC1Q0zMhVXzKLoGmkNAWr2DIZWGgvQcADa3zw0'
    b'aQXVl9y9T7UawyOEOK98jN/vRFNQXgQPZbgO06poLDP8CJqB1qB8bIN/zcOO9aTruN29/f7I2AHK86Kfqzx7UwwzRKd0z2/5PdXa'
    b'g6s+bCp0FGhb3EOso/BvYje8nKcv5znMIDTyS0mbUMNIDlaoyjSgocVwUN30xjBmg70iQem7zfAwC8zb0TXYjETe0BCcXEDnk2Ew'
    b'mNfPz8rVv/fwA+2KqcrKqrvyrreACDdpMTTTgtzDp60MiErXOL8QBgydcCDjXRfPpvvBjvNUq2cYFKqXZ8SnIb55er8WDNel1byd'
    b'ZygyGqCGsVSNkrFuMaVFw/HvK6jC+j8MVZNhBIaxGdoDUHpMBdLL0pM6mfT7GS7oZ8NQSOkwNxpAMfNRhtL3uHdPvX34IyAgdOwr'
    b'LoXKhZFVdZxIMyH6v9NDj/CE1DkWn5EPA2Cxqxlajs7hIn9W+QaK/9gNusa93AvXRxhYMCSHJ7RH9tDIEZ8y2kONhEaMv0Ixy0FD'
    b'ciO6jKDQcdaiQtGg3ZBRuWOFqO6FtQXYCTB2Niw5VxqGv9MWKA1ORC5Hb80QKoZP+h0CQvQxBsrI2BkNAokQeiqbFrAV0bWUhsfp'
    b'Qe6DczwDhNDw87wWFQg2rC6ue7o5AUGZBIOo0BjSb90ndqeXhnX9jAkD6q8az4s0HBqQhUODRiHaqfND7210nbt0HXaVLvwj9D8W'
    b'enmoMMMrFCcjq/xMAbKakghN+vngCRsEDytb8u7sSUBQj/JuUV04VRG7Ym96RzrXsN5F5xBWxOzA0Mq0J0u50dIYOhTTucOCBSJD'
    b'iXC7T4LBRwjbCzNDtQ9jMuYBaDhq0C/DWCVBEZZ1/6Y33q/zz85mI0OAiRmJbbCylXOT7gmmP1rqrek5U6QsNJFCA9LvJCBuVhQQ'
    b'y6kXQgh5GIFGsrEd05PO+1G+WZgm/O5C3QtBfxBECPIGjcHEO1hdUWPKyOgM9T6Eo1uuRpfiN6QGl3woGI7gdbdqVIxbVtu3i2B+'
    b'BBkGzgOihuGR/iMgmEH5tArDUF6EHeGQaB+CQcc5X4+ge+A58HHhvq6XNQZR+mZoDPi65PiQGfVDDQuVmUaIyhwzHS0aIb31djEO'
    b'Rrk5d6zRPcA4zBS0ZAq0Ed0rS6uXtdMARhW+d2ZtGEaELweaXfompe+Dj8YqUS1OVRkZHaGGhnMTY3t65GseboT/BA3SWgUzCWgV'
    b'9FjqdfN8el3Q+2UjJewf+IjgRNbw/v098BY9prSXlb+vwDAZGQNDQw88E1G5UdMbejB+W1jQiIn+tFJp2Ze/D+j9ETGMbfaIVRFB'
    b'gy0Iwm+F3/7PDlm7RNLgslDOGBG4AdOrMfxInnnRgFNjtuDAFkDPt1ppxJzMFvQWwD9C7+c+CWAWZKGpsRN2CIIkgEtCAh+Ok6J1'
    b'yjOvtw/IGHEwjlcjZRqSOBQYxZIhMxp2atRu2HgPMgxBA3nOBs7a14CMC/QOYns9CQV8FhC0MQvhd1W8P94nR6Whte2gjI55IVXG'
    b'eIGxrxousShw10ZYhGHTDb48Hw8xE4LzE05aRFJ6lt6w1XqKSQDqv94FtgSMuWtFoSWIIqQb78jvJwzAJaGAEZjweBiLW3qfZmSM'
    b'HWjMoiQsmIdPsQ0LRuAII0A+DzMQKo5ZkZXqWVnjsGTsxtbTcSrZ4wN7zbKHp3evYpjFFOwNhEESAImUngjBieDYq3eADaLjWpSM'
    b'jLGHGjlTj7h0Mz1XqNK4JXNswyhlZjkuZsER6HUWQ+k3jkHfEJNJY5kb4cF1safoHnBrfkz3w9QpXpTsB4KQC29NUcMzlZ+V509D'
    b'L5VnlW0MvURZU8iYn1Djx7eChVcEK4GZmLO/IgYJg1zqWZUWjln8Jq2kgiM0sGWgbeDOTM/MTlObRetUL0a+53R8QmVYrcliLlYz'
    b'otHcjXMUxG8Ry9Ejzf8h8i0x4+u2wr5CfWx2u0b/N4oQVgyNiNfAfcSmOL6/BhsCz9XiGbh/hmB7dB5N6dFsvM3IaAExySIxzQNi'
    b'FNRpelB6XwK5FFN5ZYZrJs7BfPTGEPkoK8IvA49KtBVmUqgTpoQY8hD/gF4bIZPSIXp+8sP0MDL1FEzONRKzK33G/ZAGpftCQOg/'
    b'QoQNjTAwhkDQueyrkJHRK5gVYXZDTPSYCC0DoUFvDSMTCg2GLXwuOgmPZiJfFWpVtkwpH9eHnMZwAmHEfSLk0I5e0zM8oTz3TKrx'
    b'NSNjJMAwQMKA1YpPITjUE78BE+pIbAWGKfTSqceHWWOIIgohkgRJOnailN+MjwaAAZV6qR8hxdDiiK69S/dC7Ae0gmdErPwc2jLu'
    b'jIyMXiFmpHdGZUfzEGM/IoZ9UsTWe9gN1opw/8ZAuoUZhU6kPPhzEHFrrepCEL2k3wilCMrLdfR/UfZazMjIyMjIyMjIAFNT/z9v'
    b'CxZX3nPkkwAAAABJRU5ErkJgglBLAwQUAAAACAAAACFc7u4fzWEKAACSHwAACAAAAGZsb3cuY3NzlVnZbus4En3PVxAdBEgAyyOR'
    b'2o0BBujPGPQDJZG2JrJkSHKWNvzvU0WKErU49/ZLonAt1nLqVOX53BSicmTVfJJbUXaXin+nWdXk74fPsuhPqee6L4e8qZo2fRaF'
    b'9GV+kE3dO5Kfy+o7LeuTaMv+/vRsHbSXlXPhtajI7dJ0ZV82ddqKivflhziUXYNfMKS/xKH5EC3uS09lUYj6cObtsaxT95A1bSHa'
    b'1Lt8EVhaFuSZhsz3o2HCaXlRXrvUCy5fh4zn78e2udZFisO8co74W9T9q6iq8tIJwnviRy/E9192z57r+ZQTd9e3vO4uvIWFhCUv'
    b'b7sfdse4m8FuN/IS6i13+7C7KmvB22m357mFOMKOzM09uA83h27m+SRQ35FbeBFBJb8dLrwoyvqY5hU/X1696PK1o3v68blj/uXr'
    b'jQzDgRqOAhj3KY6r588sdH9CC+T8ssPflTiKuujUd1lfrr36aq69+ezKQujps+i5+sibVjjKopNXyEp8HXhVHmun7MW5S3N4oGjX'
    b'poeLye1/164v5TecBIvqPgUt5cLJRP8pwMRHfgHPArmNrYlLrGd7+xieR+ETtLL0oO0LT5TcRscZtCGpDKTU/tqVfwuj2VBdEaAK'
    b'KcM71IpPUR5PfRpS91CJHl7moMxoEGfv+oE4H9C4zkkv8/ZMqxl1Rm7DjTzPsjy3bvTARIt9gZ7+4G3J4Xd9PUME5WnPs2sFrgN/'
    b'dxsCeCDAdGGaZkKCjfBird8//rBD4DkKcyHZEMPoIMP1KlSaL6c78QIiDvUeQ3g9B2GWF/kysDD2tVKdVm2HtVoI5TO/svLSHpnH'
    b'/SJe2wMcYbeP0eTeyhxBsDKHrQwtB8zUacW73slPZVWM5kiSPCtCg2TJy2pPyiWcPNPiHASH1/fNJQWvGU6i/qRQb449+bVFMPgT'
    b'7z80KHD/ne5DfTGgwuVEbsNO/XjKVECrMPf8Bw6Pm2tQatO+W5DKM0DFKwBoWXeiBzVbiG2kw+8RXz/KrswqATeUGLmO+ABRu7Ru'
    b'6vkdEPlZWYkp9KcVSl9HlS1kWcE36OnaviIQ6QUKYToLYrotiVGfiO9935zhw9xzbMvigD8cfu0bp20+wQlluzSgvoPcKiHh2ffZ'
    b'XdpPXWuhJctWPkIo0qZAWNhHaAnPQ0OcwfD6ZnfAvU5UcoC9Qy++ekcNpyjHIsjpGqWMCENWc223sfLICOUcoFwuIhJ9EFysgwWD'
    b'EVWwmDQ8phBYRyCUyPB7ikR80yCkv8ACbeRtqdMTOtHuwaRs8mvnDN4FD5zetUyHic6GHqWcRUVhvnz/7QBn4Wo72/ssiuPQzDiN'
    b'lOjn1GCQsi6YVL95hVDf56yB9KUtOASbTp4hIj+L0cbzWFxNY85Tipm7KHwBzNlZ0Fgtd3kwWs1+S8gCL04W5gQO8JvEhcYvhFJg'
    b'DJRT16egOM9jlJKQAnGwjKiggCCsRwjr3I8hB3psNwJ94oeB5K6YKan7OBpFhd4IHvg5Q0O9Z/BjW8fD46NY+CIzbxwGGQ2DyPun'
    b'z/QCxphUPC2jkXqmfft/C95z5Yc4kDdn8W9Z/2XJtPt57eWvLfmlzN1ELuQPE7/w+T+VH2wT0Rzkj7yY+pb8ZeNUPBPTpcIVkfTX'
    b'SZEiGiUqKQa/kRSBIjCgKJ8n8Eo1KMBvPyHhmFiB91yBpQ4kyVHYiShrPJeLJC74jNxfS8gEdaNO2/3Z1MjXu904tJbZmxK5SmWP'
    b'pHkkyjz3GgWFMtpicfFEFJNRQT+yqpkK2ZYKgzXN87TI17oEiRXYBq5LkLP8yyMdwDZkhbaURtokyuI8ONhPUxRwfpVr9IAUznGa'
    b'NjOvYkiGPKZ4v5e4SosqMOFlr2rlCFrWyDrD/g0mLwC86EHJgEiDSVf9xmQD7PGs0w7WYK8OliP44+2XSPeQPeBrNonpI8biQLj8'
    b'RmDtnkM/glxIg1m9FfoK+hZ4OqBEm6G5HhCixwxqSZUGlLxAdhVb5EFfECXj+fi5xvhflFCHJY0ehnG5U5StyNWt4GHXs66dkICu'
    b'C+nfwygGVSzDKhYSCPNjXZPmXkALwqipSTkJ1XhBQ5+SWJXMIRW+qVWtlOMg0XAV1XjmQcSkTPKdHlMZh9IiljlnOydWg1RlpiQJ'
    b'XSlZuBsGA7VUFrkMWWGr/R95lLtQ/siL1j67zpp0j0JgzgZYQXGgmIul3OlZB8KYOPtITStpY3iqDIdpf9iaKDWADmWYMbM1NOcy'
    b'9Uo3j0WRRPNXriuRR49kSxczr5zs75RnfhQrLwCQz2Ihg4DgC2bRtFcYap2goJaN/LF7f3CmCVL7MD9G33HdhMRs+HqbqqF4ggvT'
    b'Y3gQAIZUQdUow0d1I9usG0NMkUtKjtfKlqtw+qGxkXEg+rBXhZrdXQHmZDLRz+W7ffFGmgl/yNSjfJlON/aLVXJge081f1R3REum'
    b'zlrcOkt2kavrFavsx2RNnqMs86T0l7rB4nh9/dA4CTHlrjgJc8c6P+Kx4GJ5ZN829XHj0ARJtyp/VzRnOpInGWDDDI67M68mGpWx'
    b'nBXJykcS5SLoIViibndw0NxTGYFZEjP2gzJcLVZ8+WG3dFZTMKZMhg8MlJNup5ihSWeqQyWF3ff0mev7I8dIeJ5T3URD97RFB+B6'
    b'FCiTFja7S9vKAetdebUJwkYBZa12aj3A6/oyB4DQpTEdmyZWz8RXhecySc4aTf68rQLUPPPjIS/wr7J7zGPjJBFZcH/6z7v4Buc7'
    b'i46gz/St4GfwvraBn+iL78IpeHcaikr3Tvpma8IBk97htLMA2Hu9tEKKtnNaUVxzUQB8KRepG0fPiDoXbzeFbroRRG68BtxUqyYx'
    b'gn3cEV0bk7KWZY3hOy50ABJBrZreqe83e3LkA8MC8/fbJObUuYhcjCrC64K8nvnXMJogkGg55z0piv50X5fP1GohUrNk3V0Z8PI+'
    b'L3Ssbqg3TKoCwJ6IxzPXc+4whxR83pJ62AE0YgMftLpDhg8m++DFUtaolshVanki5NF/M4b2iqcSOhICz1v5snrkxhmqLT547dD5'
    b'GrWtm8gbbx76rPOZVaT+0Amdt/AIedAA3Vo2dw3mRmMjyfRDzUrTNwQ1LruGP7UVNWJoUuNrHhiEk6MBiuSviKjEAdbpqxajvm+r'
    b'yaibgYeh/2d6iwoZdLdR21gNmGY4UpsHvUcF0YZxj6N6QDcl1SjwhQty77FXaUQc5cLL1aVjt9PcHk8KXP1f5lHzcMZZfiobkFCk'
    b'+GNgNos1GKnovxjXGwWJcXSmiavd/kQI6/OT3Ul07Wao+a+Q9bDtvgzZgBlmwQxbqIds9THg7kXUrLcMQLS8egIo3ayjdg7fTKFD'
    b'a3CLSvhzu5NVl2MuqIE7a7VuMGzFod0l8CgGCPqUio5ABYcdGhOr3oSTGXXa1pxhOGNOMMKOHAWdJ5nxjGRYgqn5Nh9+2gBaFiJ9'
    b'vG2i7EjEVEDHFr2ZGrwGMm9rCVbZI1yrWjvdmCMsnzN6UtA3KQCQ7665B9CbosyB9je9GE07lLBToSBZHnK7P4b1yfLfgMEBQLFw'
    b'MmAE7+m7EBcIoOr+9H9QSwMEFAAAAAgAAAAhXNyUZ5aJEQAAPCoAAAcAAABmbG93LmpzpTrbjuPGle/5ijJnnJASySYpUbceTsM2'
    b'HMfAtB3YRh5WEDKUVJTopkiFpNTdaQtwNuNg4gsyNuBkFmh7x4C9CRa7yKztOBPA+5L9k30caf5hz6kq3iS5J8nOpUlWnXPq3Opc'
    b'qlqWFeLcJBffI0RaJJQkaeyPUunwezAwisIkJcly8srrxCHSNE3nvYOD09NT/bShR/HkwDIM4wDmATyDjhbpKJrRBBD6MEhIX0rn'
    b'kkqk9Td31//6a/L4y7c331xKAxUmvLA0sf7jo3xOIHoMcfPbD598dJds7n/++Mv/Xn/1NcdNw/Lcg483v/wFefL+PXiTBoA+KDia'
    b'BOfzKfJzwchKm/cuHz+8I/WkY9MiDbdLusQgJvyHNxxqLVtBk1jHZos0pvbSllSBd3ln85f7f/3z5lcfrH/D8BvEbAe2BnDwt6OZ'
    b'xrFpk+a0uWzClGVMzXaO+/HH6wdfZDj5mvC3Qwxc1LSR0LENs1Nr1tC6MGfN2sSeWjmN+38Q65qA29Ttn9iuRSwghKSaxFh2ddtt'
    b'4hsS1pqccnfZndmaaU4bM60B3OX0YiTVRBGaWnfaAZm7x20gPDWNDGSSgUybQQPkAzFNkFXrTBsZyFAI1foZA2hpjbRF2DODAPNz'
    b'KlZgE/uWBZPZFDgATIHQ1tRsIrP2sjEzSGeZI3tzYajmLVikOzU7P+dCNQHOWpr5IqHgwwpQA22tO9Ms0maWgQ8JoFboEt4iHKV+'
    b'FBIayKk7UckoSFSydIMFVYSDcK/xUzoDnxlHo8WMhqk+iqmb0hcDil+IqhwyaN8jMtBQGII+CtwkecWdUUCF0QKErUCecUi4CAIB'
    b'nNKz9IUoTIEggDMIjhDTdBGHDAgHVmW+Ybe9KFh30zRO/g6uX3ldZntZJQX7XhTLHLV/oi4HJPLIq8M36SjVASH2aSLzVQTLCU2f'
    b'g29/uEipfKKS1+E9nMhLRXk65z6sI5/Q8yrHc38EDHOpJAwl6sXSp6fPR2c9CT3bgq3YlFTPD4KeFEYhlVQIUdEJ7UmjRRwDly9E'
    b'QRRLqsSHtVN/nE6lnqk37Xws8EM6ctGV4mgRjqXKxJuRH5Zm3Nh3tak/HlMYTeMFXQnZgFPdnc9pOJYFu3MXVlIvxj0eYvog3IC8'
    b'9ZaIOPpkBWrJVALYmUa44HE4BsHlkIdfMbiEoWOgqid+KIekRrqm3ra6pE5MU29YtgJDzU6ja+l2u5HTXhKNY3lBBPZcwqqrIv6F'
    b'i1mx0CuL2ZDGcqin0Q/9MzqWLW663EoT0MM8kZkRVA+8ZxHTZJXZjLkyzDiOI/kzd0KlbCa3fb8voTU2D36x+eWvyea/7qzv3IPv'
    b'1yBs9yGgqNL6nb9UZl5iM0PE+fI/KzPPS4MB1/2q5DFDP8RoHtJTEHouF45MhCd76MUZ6wV/IhugfI6nsycaS3r81Z8gazx++JF0'
    b'KCB9T34GV9GnbiIzQPB/NgD+zwfU/kDJwNnMJJtR9PkimcqeHrhDGihl/oWGnotj91z34mgmI6pK5H4IISPX9kBxbvKRyrAe0HCS'
    b'TuvS44eXUjGK7itL5K9/JpLCearsOnDXOUCkiRyqZBYN/YCqxA8hR8PGzZSzy9gFX6wXrlT5p6oPHF0UyuFklNzisuzXdVs5CJVa'
    b'o2UU5I8aPctuDw63HCSfNrt2r2PYoICCgNUxMpvvCuP54LxXSsKNPIKwQGNwEg521Dc7hmo2jEGvbxvw1szWECyVlSQo54T1GTiZ'
    b'3D9Tz6Hu4BYulJHFMDqiidPPJRVcYGACJjJS5Ajqlmuu3Xa9EXj3ta7ZsTwP39xmy6MNfGt320MYG/TZSgPSQxS7Q7uegdOt1mhE'
    b'MUpd6zRHrmfjm23QzojmKBkPGNkDmhIMcY5xiI8bZoM963UlEyDj9U0/BY05MkQl2bQadQSrNeqMZM3sKhqYp2ZB5nBknNJaykHr'
    b'MKeB6wAdiKlZztvylGK5bEHXKdygp5mHVQBGyen3z+pprYGaZ29d9bzu1uRGp96pcYYVmOHG7huDunym5R9KTW8YgGNZqhgzBxog'
    b'mx0YbFXxqlCDQcHMCuoEKIr/YfaBYSCut5kAuDrw1DAy5tmsbJn15j5xGLfNNmqgoRTsIcFG3bQFShmjAmS2K4Js2Zu7u5PxKpx8'
    b'fqbOzzH8QM6Q52dKXSJSnb2fK8rhFomxIx1LdU4ItSiRF7JPPQn8EZVNJYtOklJxC+aTjtNSxNbhIfP2DUyohNVQjuQFmuuBNJMg'
    b'OpVwsesX45VEeOLGL7a98hGe9x3Jlkg0d0d+eu5IumVLBzdvl9bes9wVlHNC1y8yjo/0TruHGtHNVh08rIYbhu0pvlXAmG1TUXbY'
    b'KlGAyqQHSX21xdrfrhZR90gEx2+xOO1IpmHs1VLuptK1sT2yIbb0IN543tDrSjtcmnrHzsfGbjJ1MSM4EpQbpNvW2dx5AHQ1bUwD'
    b'97x3/QJ1oaESmPz1hlKzlVVyCAB+TFnU7pWZCKN45gZYbtElhHIq7aqBMD08a4EmjH2Rw3N0s1nXW02me9OsFeqvW6YCQdoxNe9w'
    b'B++U+pMp+Hx/UoOY0qhN4K/Hnh48PRgc7CK5qeOe+QnfEfluiel4Af4tJ4uZOmfZEd7qYoG+P6jN+4g1UI3yttl2v5EfjwJKRmdo'
    b'JzeVDXSb0bn4MvErxg/mbi27XnW1eseCGNe2EAyr472Oq3e21JvFgex5BUdnOTfnnJPuVQuZJqz0FAINvblD4qlIpm7bGdY12vbg'
    b'T0UmkcJv35gIINYk3Lx+IUTjEUhSVjcOJjdvZ6VFPrynxqDBOK8DqnXFqSMKCihzerDjDHWajVgwArXLYQkaugSn0tiwLdzDLRzS'
    b'9DSKTyC6ihR5VBrV+JBUhsQdCsW2mvVGt7E3un5xuoIf09VtdQ6lII2X9LlkDrvuNRdEydql7+5oRBxfJKmzp/QTjNkgadPOy0Ch'
    b'9S1fQRdF9/Qx+tVOC0cuJjrNllKbVp26WedzZgdduezJ/rMNiFhdYwilD0asoeti7KoGZR6HGxCHzRonZDcx9qJ7VAxM0Ba6H4Y0'
    b'/tEbx7ewQwahoavKC0pR9aF2lLoYbWajngtFQLXDBXo7nhPFQ7nqL4n/c+qAn5TVDVB+6uxveDXT7BD2w2q08P8+66mFGzFaUmZO'
    b'rMJmbnwCWUIqunsc9aEA9G90W4c+lH5bDRFUMjXWPP745YNmR4VuZuL4z3Yw+qpgKvg8QjHqVo897GzfsZXqTpFFj7lBGK1RlMiu'
    b'UosV9M98FJtaPhrswsq4Uqtn6Q1lL1ZlvuIGOKG3e3rDZqYvd1xMQYXhna0okefJa12r643H2/lQb2MgYZKy8LEXOweGOJUHMwxc'
    b'plVaoDPqGrRanJQjJobXVgm87dIWZOgSeKOL4MhErnDNNMBdrNZzpmkS/M+PArVWm2idzrFpNEnD3ppsd+BfWfDhEDdWaaFWHqSZ'
    b'lNUAbfCNrTHhgGkrD83DMTQkXmEAsVGYBXa2ChR1QwqhD6qIW9gmq+CMCygct8Jt7M4dCttk7C9hJ2DpE8UYBUkyn9KYVuf4mFSJ'
    b'bdhAM6hk7oYFCY2tLKkFAxUsL3YZm1X62Wi2QvadHQohMJ5iSCqXRU/nilpaG/4dSGIEtB9OqrB18eaFWc3ABcrI87MAsSanApVU'
    b'wAlv3vt88+CSVM/YMzqoxowKi1Eqp1wcTiHE7kkjauoNCokBNiD7SFR2ppFb6eCAvAhV3DmZxxF4ASXwkdIzoMrSEUhDwINISrHh'
    b'iCOomVKVnNA5BKSQpFPw+kX4g4RQPPp0RQgd01gvmeLMkTHrmFbdr3XbrQMWEWbumWyqnCVxKqKZFQumoKcTR0Cw3iZh2auPUeUM'
    b'SCoqvjWaWlKzmsqggoz7y2EURFvkqsMBQ5f9I+kWHjRLSt1lzdFwO9F8R+qvnGli5UBsS/rHsjZo/ceQnhDDX1JCR9OIJsSNKYk8'
    b'L2GdOJQ+CR6CoY6hbghTf+QGJBqyxcbcspnR9CJ30GS6kzri6NRpH8LPm5BD4KFpSjV/iE5yW1+Zsm3DqMuuBg8I4aYGFGq6YbSF'
    b'Abp1HLD0Vl0eat0ShG0rSnHCljWcorv8+61CmHDlbMX7pH25YBEH8jUWT0DD8WKmVJINsHfE6w6Qq43cQuliWG2lByX6nrYP4WGm'
    b'Z+qmVUpPvNFB5bJ+j3O3XzxWCkm9SqJ1MUMOV7euXzC9Q8sBHTiO5Z/mYHWlSFu5q1XJTK19JVT5DHbq5yb3Ajc9rnLMowRwcbTd'
    b'5OR14ZDXgZDN8wQCPWmzM8aVe/3BlfUbmHFMveTmDeyG3Pil2B37eInijx2pJKVEzkyWsc4syMYSOedf5xY+bt5I0mhO8IfGWhHg'
    b'wKXtMUthfI5vJ0zsLJGXAO0uAJo7gOY2mEmbtMPSdpVTGOACFN6Ibytyq9vpQGT4kWn9U6aXq9xRN9BSUKGA+6ygEQCrrG4/tU4d'
    b'x+6pPErPqsk2jqLUyS+OJjQVt0bPn788liWWKTUPz2Lyiy/5GcTBM/RngJoOwTw7Ei6HQn6TAJOlbAsJKPBT/hqFr/Ir45UDVMqY'
    b'fjhfgJuJGwlkuDzL06Vzkc57huqF+APfUnhbCRUsQh00hvciUfyiO5rK8jnzT47aPz+SEQSC8Bh9lV9UepDfe9VxdgeZwvgAqucy'
    b'CzM3HU3p2CkW4smomkxCGrBCwvMni5jyWoKNZppkH9WrNR792T6S1K0blyNp88nX6z8+2vz+beDryTsfbN79/Mm7jyQ8rVv/+x/W'
    b'HzzafHKfbD59Z/3gi8dffUseP/yXzSdvk817l09+B+MPLp98dBch+G05FAsPAaqavkai7gKW4ZUVPbx2cudVwCkDwztlrEL46hnh'
    b'J5/cW//bnSr8jKbuVj2GQ1LJIersLkNwK9WFjvmtR0arqGemKuJX1phAMTOtlm5sKMNmHxk+7/a5pwnriXZP3TfF+sPKan5QXYrD'
    b'Y40abc1Ei5RPif1zlcl3LM6smd2M9fLvR5+JqyvlMLqKnoQl4T//B3n86OH6s0/QK9bvv7357OGTjy8zVVf9QIidbxy82+TVH69Y'
    b'1TGo3Q8GO3chmNJ2FVLkYQgbHFVBUD3104A6fGTr9gQSx5arJOezYYTbBucyC+bXylvVwp7S348yfYi7OXHp6gbbgKHGpBTleXHW'
    b'BByLZZEFfj8H6FBJgznFDJYE5Rsskv9OTFmdnIVd/Q0ZK2DBNNt03G9AajLU0/M5pHMxezjUx27qgtXx4vdUhFHnJL+XvMIhArHV'
    b'JNF29E8GbIuJ+EDWX30NvlIx2wk6JIbB0pnsUBgwa0DE7+NIdTnra8K8r5krYoXPP8zj1NcCY3P57foz6F9+/+mTT9/PeMh4QyJs'
    b'+x+W1t0j2pgmo9gX4Upwlguw+n8417Zr/Qxyb9btsY6ycBVUpHIIAOWusFhkEfop7saHRXeGwpR96mqXVYF0GXE8hg4sTG/5SUqh'
    b'OpKlUeCPTiBngGPlmfVIZzJEuYsOtxy0EhL9QN1pz0V3rkbVRjlZDJmWk61OHHqOpBr4/fAN5ijfEdgg4r/20vPoN6d+OIZd9tpL'
    b'jZ/+5OXXX371lSNIxFEaQU2ls2L1rbfMloG57n9+9zT4KTuQBwSro/RKS/Eb/yJ6oqdBAbP3ol2Un5mge8wqqUK47W4fevBsQRF9'
    b'WYgVoVeq5pEh7OOqFnEElIiP/PdOyi05Vh2iLc8LkCrNgE4Aa8s4YjAzj/jcK5dUqRnWX93JDhg2D+5t7t6XlC1ndUfpwg22jyN2'
    b'wc78ZJs42dy93Ny5JP/7q49yxZQlF2xWKqZs17hzNbePyly59LtZon4gN6Hv/v73ye5xyxzcUQAVka2yAHI/56wvaTz2R6kWRind'
    b'EaFarKy/+JaFuQ/vCT2IGLe5fxcc78lv727e/dP6vbvr9z7XyXb0zHnjlH5zB5a4s/7m7SolXmet790rKOW6W+3qCdWZHWJD3a7H'
    b'dB64I/rC1A/GMQ1lBpzfhxT76oeQW5wLgBjTuIe9A5TXKwV/7+b/AFBLAwQUAAAACAAAACFc8W0Ti/8IAAA4GgAACgAAAGluZGV4'
    b'Lmh0bWydWd1u28gVvg+Qd2C5Ny2wtDYxCuyFzCJX/bkKtg9QjMiRNGuKZIcjOb5TU23gtROs47UR2ytnFcDJ1oXRKrGT1QIBCvRR'
    b'cimO3qFnZjjkkJJluxeWRM7M+ZvvfOfMuP4rP/LYZoytNusE7p26+LICFLbW7PXIFi8w8t07llXvYIYsr41ogtma3WVN50u7GAhR'
    b'B6/ZPYI34ogy2/KikOEQJm4Qn7XXfNwjHnbkw+ckJIygwEk8FOC1e3NSWBt3sONFQUQNQZ998dsvvryXzWaEBdh98EeLnzznx2d8'
    b'NOSvxtbq7Gnf+u/PFn98zj8MLX40mV72rfTDVvrjtxY/3OKTV/WaWiqEBCRctygO1uyEbQY4aWMMlrcpbuo3K16S/K63lpBWiAL7'
    b'2kXNINrIlvQw9YnHrl8TI0KdDopvqQrG8C2XIJi1mZBFTiUeJTGzfNzE1Eqot2b7iKFagsMkoitfi+kMo86q7dZrau6yZT2SkCi8'
    b'zTISwk8cevg2i2Ia+V2P5aq0QzcxMY/FLfTJ3f26tLnXWaj39jb2/T+moTi+0rJ6TaVwvRH5m1lCwzovQEkCMCEMizcKBz7pmQMk'
    b'DDGVIzCG9MhGRP0OousaV58x/AhAhihBToAaAnwLE3N2tAV2kU4rszkBIkkAY1E3YNhrr8RhC6QEkOp8MOTHk+nFx9nB0XQy5luj'
    b'9Glf/H6/CxISRqOwNZf89YYr1NRrDeG8mlOvocz6EOWedRD4hXpli9MPAz44ARv307PLzGXpdMlHgR1HkByQVOG016VUUlSMWth2'
    b'Z98849uns+2Jlf7zH+mzSW6EKY90xFxToHrj8pPL9N8T/lN/2eoM+klJQP7ShYjM9rbSi4E1e7rLRwcLZWiclWTkL93puzFsgDU7'
    b'uIS4CAF35yQIDiqtli9gi3WkIcpO3A0SnAWqTXwfhxA72hXzasTVTL0z5C/GxW7VYKUEZA0QqSGMKfwSm6fFNymUiwK4xAcLIuQ7'
    b'CUOsC37RCMqLrZ+yReYMl++czl4cWsrX9PVHVSvO+eFpur1v8dPn/OU36c5WunO6kpli6II8WE9i5IF3yrHM+HKCicg44hUBeOe7'
    b'IGTVYz1H1jiAk/vV71etr/5QB6mhALH44gcv+XCUvjm3+PEYCpgsboCR74cAkHG6f1avxW69fU+aJADoyAK3CIbte27uhbZCLutE'
    b'PixDjSJKxhszS6oyLcjOdPt17hfIbHQZi0JL9BRrtnrIMCJkgomYNiPaQaGnURFTDFTga1jwwVsQaamEhGyWIm6jgGJJgRXhTSRw'
    b'6IoNHb2ejvfyfqCswAhQgTr5lGBZa2TAYMN8Ip6KiIk9BMBVApYBDPhp+vbS4oPR7O8nBQrkJCmQdOIuw9RpEhz4MvnANv4LrHx3'
    b'CHufvjsA/QFYYM6WLC/fwg8pqyzZ5R/2RXal4zO+c2IKSOKAsOuW59AItFlzkDJFyl5B7kFwI8mS75yS/DnuM+SrpuJa+QvRoewT'
    b'850GTli+Z3/tEgyvslkybwDjB0d8+72VPhuDObMBfB5aq9N3vwBL9PkbKBHffTv9eWQBrabjfvrd4NcPHv5mOu5b8MdfAm6f7PGT'
    b'vtjx2cGZ2Em56MFDi78fTi9G2UAZdsIbCa4FUDPyxZH1RRsvcx0YAlcKmUrMUhbZCzMewg4dTQWvKj2A+DM5qoCIGMxOdtM3A7tC'
    b'IdpU3TV4EcVO9tKkBbOzUKOOajsUFbbvu0qhKFrKdki/+4IjVb61xanClVxn6jcwpZkLM0o8R203QBZ2CzYHMDV7PjTxpOZl3vtY'
    b'dEsN7Dc2cwnQXsmDivDjKriV+KLqZyYHels4SNUbhlYnlIVLtiqC5M0hQ225gOmCsESjiRUfzlMkUPEtOh9Q8UiCRo+YqStH9Qbn'
    b'ozrx1Kguddkk9YkS4mOthKJwPVfRXnX18Wu0y7eAz7aGfDiAvV0tWSYXiSOgrSLiyjR6an16smelj/8FP7X36pOo7mHnFFqd7IBX'
    b'Ck/hmwSkEL84TaRVAiE6b8G+wTB9BVIvJqIvkfQt+6k8MjXpbyURKim8LKNVgbpRNosqMDqAcsWHH4VRQB3gbVa7yn1HBQpKidi5'
    b'AG1GXXZFMpIQSklil/Lp+lydXrwHs6zcuixX3VK8+Mmg6Kemb8fp40MoRfuizeI/9PlPf+MvzrPKKKeO96f/2U8voN+c8OP9lSLX'
    b'5zPetBB14gBn+R7RsitFJTQNgygOgNhL1UtJaZJgaV0ty1TCVFFfIIz41wrKqlXRucqVBSgoFEm66TSYKE9mSXOLwE7G803SHC8Z'
    b'1J8EAF6a2HNEUnksJTXQCvZQwq4Eiga1h6hvmzAX6FEvFa5JT/RoEfQfuLpVkgrzdqoDrTVTeWCeKYQAx4+YOj/MNaS6q5NcUBbf'
    b'vq8CLQQITpUMDLgtzzJ8aqFuS51n8nUAkEBpzgidwVkoaUeB78gjseL0auzLYqk+DGRMZ/JjznLy/GrYK2jMNg+2t1Ghirho1vlp'
    b'/yoVuSfL1CxNRejfWVtttmT+jJ7VNZxohB6fK+KPzTQpyhvku5EQFPcwCiq4X9i5uUp2dowD4r40k6IAvtInrVxYx4xUUAy/6Eyw'
    b'jNfV+ftmxF45os9xeaWxgvLrtZ1GJIN7m7ZqOj4SdU2h7HMrfb6bpYrs6bLrgaLTUnrCSGXHFQxctJFydgfF1bawHCZjBZCIptni'
    b'7KSenRaNuvGiMIHFZ+mrk4y3q7pKLCS3wGnQaCPJr66qs6QNWZgWlAeTyuXUhUReUotaKtsM+MqVwIGVeyY4U/DRQHcUFVL/9GS3'
    b'gG1VVjh3y5ZCfkGPdJWsvULW0k2U0vN2sbyNNwK+vjS6Evg618qnj+KuSdunVdyd1yGulm4sv7gZdrIrqYqCO4Zv9TDKrkphb7Lb'
    b'FSgosk2Bh+Oz2cFhOjpNzy6tP6Ee+rOcK0c/DvNWJZchBDYjSB+ace+Su0zxr4pFN6WaoZFyZpO1wRE/2ghFj6BvXWlr9S/4EXT8'
    b'pINDthJvGre/lp68YFp+6fVQyrUEiI4vobcUN0qfnnwvLuHqtcyFO/WauHAT3/L2GJhC/Jvo7p3/AVBLAwQUAAAACAAAACFcX4df'
    b'tJkEAABWCgAADAAAAGluZmVyZW5jZS5qc6VWS2/bRhC++1eMdQhIm5FfPVlRgh6SHoqmRhL0IhgFLa4sxhQp7C4jqY4Aw1CLNHYB'
    b'o4gStZBbB0iLtvBBSNRUB/cPifR/6OyDFCkbQYACjr2cncc3M9/MZmUJtjq8Hvjxq5O4N4TocBy9G0eHE3jw2QbEvQsp/OuP6IdJ'
    b'fNqD+KdJ9P4AotOL+HQcTY6jX8+j388hfvUdfsP0n0l0fBC9HkJ89Oby5feX/WF09KYISysLRi30q9wNfDB2vWDH9kzYXwAohIwA'
    b'49St8kJpAQWpGnlie6HNySNKiOEHDmEWCBFhyhLAIxyaAXOlehlWS1JaCygYpVKiBFANfMZBeEAl6aiSWG2XtI5bAxmj6BF/l9eh'
    b'XC7DmgmU8JD60qiymiqvrADb84hN/fh0ANO3o/isHx0OovNx9PwFRO9708nosn8GUf8Y4l++jc5+E5WreYHNN9ZlcU7/RU1RGe0x'
    b'k8UXNq8XazQIfcdQ6VZ0+G0TbqkEKmvbcEed1rdhU502NL7ugviXreQu4VuUNG1qi0+jgdpeUh5VnCZeY2zVmCI2/uuHd+8//PJB'
    b'UVzQoEoYCyirSEsp+5x0dDhRuUUhMoHXadACn7TgLqUBNQoJbQYQn/XitwPBlOm7XvxsMB0dSM48/zs6eiYKUTCVO11x4bB0JZGa'
    b'63kKvgXUbn2VY0M+k+tSzgD+lFK7U3SZ/GtkfD19OvOckGERySD8FkV8LZzR60rW659MR0M9OdPRj2IuLvu9+OcXl/0/57Ltpohm'
    b'QVnQIKrzUL6tGC8R+KHnwY0bsHg/bOwQiuDvub7Lta5pfgBRBguWfXiGY4k/gH2AaHAiSCtIPHltiBgmAo5fjuP+BXwcYPKE0M48'
    b'4rJG/CFY0/EBBo1O5op1LS+6WXbMYjfspqFCW/DYFOH3MxOdL146zlJcym0HGnpiO8guizOrPM7thkUhNLPslGTIaCk/rt8MOUNP'
    b'Qr9YDTwNEU8W7EmAKfgKCnGO7yjdBnFc22eVvW0zG1jeyaWVRs8txtm9pYOn5lpdSYuUOGGVGAbqtRMoDJahDUsJWFLD6Jb62nHt'
    b'xFPXvDqJWAEHV/b/HkalJ0pJHNS8fsCzqozbvmNTx/0mNSCOqjGm5cq0sivUaMNN1a8Gsf2Ki0t0RX2zqu0RIdD+xWvCqgElszWh'
    b'9t2e6zuSz4WG1yzM+CwM1IZGIFlcSQPkSyS00AFpyxdKH2+Bcu3ZHUKTPaMvl5dnIZKspR46yFpVpHbKv0Q1CDn2G3WlVrFF3N06'
    b'1yzUH/OjMjPmAbc9tE2sUtKEDQtaKW3CBhKnhcTRD5RgjQonaINDYZYyrjUPs11RVViGNVnXa2qBz5vCsqnsGnbbWLWUzMx472bO'
    b'aS9UCZKLrv4rezv3wK4hGfDXshKSdtO4qVNaRV4k/Afi4X9S9uf8KNTYY8J4vlAcBzNTqNy8ijsrxxbTglVBypw/zYirq29fhreg'
    b'ZrveJqinwFCQbieYcNESVg88x+ymkzt72u/hyOjJKeUuttRMqzUoTqWFrmnwTpMENWhhy3B7yzHAypGa6xOngG1S9o/qLsNeKS2s'
    b'239QSwMEFAAAAAgAAAAhXGsjjjwgCwAA3SUAAAgAAABsaW5lLmNzc61aW4+juBJ+71/BmWikzpyQxeYSQnRWK52fcTQPBuwOOwQi'
    b'IH1ZlP9+yjYG25BOWrsP2xsMrirX9avyrM5NnV+yrqgrtywq2j85juuWlUvzF5qscOT7gX8QK2dypk2y8lKEUC6XiupXsqKMhYzJ'
    b'hbZmXbIiURpmsVx5qes8WUU5jWgoV1ICC4ylQZwfgFtWl3WTvJLmWZFcH84kz4vqxU3rrqtPCcLn96fr05aTa4q8z4v2XJKPhD8c'
    b'+B+3oydY6agL1C6nqk1ORXUi78/eBm+jkDVrZ1jAXnh+32xjvnZ4IefEO6R1k8PB0PndaeuyyJ1RFq6D9fDebUheXFohy6F+pQ0r'
    b'67fkWOQ5raRobUdeaA983Lci746cMsl+vTT1pcoTvpuUID78n1bdMy3L4txSh3ROhL87gfd9s0IBqDt0+E+PoBBjueztQOWBE6Pv'
    b'68OCsiTz+tKdL90t7tyypJm4Iz/M6Qtw9BDBMbDYg00zJ8bfR90nOICDKk2zkr4f+B83Lxoq3CWRqlbqKSlY/pYONQW5R0ryzVb4'
    b'U0XL6fFYtF3dfIiF3uBLyuIFzgo2bpMMxKfN4c9L2xXsA8wNj1WXtGeSUTel3RullbArt5PNth/P5oOgGDzB8a5PKysEnCPezNf8'
    b'/kSal6ICxS4aYYFKz0A6ty3+oklWktMZnA98D2/R69vGh5/rg/jgjRYvxy6Jdt6BbwRJxTPaYnwoaQfHdfnxuNzu1gtDelri5mvc'
    b'0A5MZ9AOvQVSgSDFVZSRMyc1qj0t6+zXQR5YBWE40ExCz3MQWPo3tPUHO5/qqt78t67A9qTd8CdhEOWvqzQgmCJbBF0CMFJ3aUcB'
    b'ikqo4pb5uYFjkEfZU1hSMctwluW7g6YObKsDezpXp+hlzHC1DdrnP83AD73vekitdlnMCNJc7H856YjLxQeR/vOtay7020/HYKPv'
    b'j3yKaApM3t32SHJIJp7jOXs4ySoKacDS/X5GvGjbC1Wk7/HrLT+FvLv+exStEzBGot3sBDE/AWN7HAVxLPmdSHbktcV0L6lz5IFe'
    b'B6WTS1cfxjBjRVkmVV3RQ9s19S8qHP3PGt4J/voq+K9clPxIVdUgMHi009H3rpduG4Db+txtnZZUrdvSpmCSyYr6dM/CgWLCsy9C'
    b'qWIg5fSFuxXgRLJcyJcO3z8oFdIe7bsGaLO6OSXiF69JzxFEvYu2IY94sVqI/Dl+6mz9fetkl7TIIIX9VdDmeYs3ULc2W3+DdJsl'
    b'Rfs8GOlIWrCb9+3nxlhA9gL+9nPtfC6fy6MZ8hL4vGKWNfStvyErbq+2z4+8HWu3xSmUmsAjo4y8Ft2HyP8NbYuqr3lu6D6SLYp1'
    b'XQ3LzhZF7TzkTPaC0Oa2zm6rSEozyqCCG9IPlO4WSst5fOcp78gJ+H7TgFcHzi5+LB0sEQRIciBVcRJum4xfOZBkW0fWb6eoWFFB'
    b'IlRGIrq+8A2r+KNV9M+xzQ3eOtuwdShsgpLGAYVk0zXFaTr2LeUrLuJrg3JOywLgEhAPxoNASTneVhUjZct19WMiJF6KLESTM7m0'
    b'NP9XcTrXTUcqEPOPX/SDNeREgcHIsPe+T5Y8LHljEIAjblAEQGftgAJK+rzdra84vrtxt+MBg/SN8foa4nsbw1hw5HzHjfv1dR/e'
    b'27gLAr7R882NPHlqLrm4M5Q7kbnTVpr0tr6re82va8Za2iVujOffc28CdGpIsEXhNdSfg+iqmbm9C+tU7hfYbKzuvKpwXauCrLqC'
    b'+2CzdQBrVHfZcjghIBO8BwPoINqqoby/WX8GLcLQRnH+4e0I3ATqoVDP3hpynokI691zAuCpc6FUlvk6SQgD0XoFcL99U0UScUVo'
    b'VRgaNBwGo+xKg7zUgd4CAwXzCr5UhKMJ+ESjnjUFr3ZhHOyzBUQk2PIibXDZZpemAbEHCLIiITSJ++vCFxak2MV0x4jiM+weF+c4'
    b'Y4fyPWNxNlQTUFZTl/f9THQy3BAJ/zODk4jjSd7/OByxm7Sd9ALeVxlSyzZK4c88oxFDC0r0syANqa1EjS8/EuctPHCwhx8rD5MO'
    b'x3GI1SbY2PYAum1BkjNgJTjtovzJkfewCa1IWtLcOA0O/CCQxrI3sTq7tO5r0Rawq4cSwSVJsOYnHvTD2WF44w4JxL+hRNEFQsEg'
    b'zYchAUlpCgYf9AnazaBcmT4hP7lHVZ7SoJ1njDC2dDptn5k2hmbEQK3YtAqanVDWNA5Gs+7nop4Zy0ISqVMGGIdob51SfvII5YWT'
    b'Mka9LFs66UgBoBLtfg6drWzhOQZf9hhQhzzEIFzs7wEoG7nIS5GPmHUIHPu7gCinzCkjl3LAFtMI4Heu8dkcQKz2Vrq9nZJhrQBA'
    b'4FaXE4D7LOlIeilJw58H1AgHBub92MfKvjzgfXmwDaEv3/E6CZ2tF9xrbef99A66WZWAuRohSWnR7Xb1WWQWZfEY7REh+vhG2gV+'
    b'Z/WJchxUlBOmBbmFfviqk95u7hZJnUnbzknx1TkpPrEzaDnnafbxD9piID4641ARRnccyrxoCs2MFyoAXDdU+YvapbR8nX3xe168'
    b'/gODpeDTY1vpwBDAaU+kLBdnHIrwUq2ayHpLx5JUxxmGKBBDAApdQHLmWI5CdibB3svIomSvL4925+/KDhFHIoNjSLDhqcRx4ZI/'
    b'MqZFrHHgP0WGl1tOxz7AZ3PZO2hwKuq+HPdpEn7uESk0NtxCS2iBA4TdlPNHav/mFB+ZiI5ZQX6FLFrSqCJIsyOpIEu2g/c8AEhN'
    b'SqlJJR2SH/YEwoFUhx8b4pkT+uXB5KOhf6qhSQNCrO7nE2ZT09xq++XI0CN+PPZE2pmKh8JGkWdBqau9RejYjOTFaFflhORtbzvv'
    b'6HEcz2ELr89G8ViO4j3GJ/7DKD5df/VWYsKpg6Efib6GninpnoPNeFsCsbheH+xUahAWQTO1ZvyQX7gD0KkkrGhUw9Mb8eAZFL3r'
    b'QhzcGVWb3CZXkNNr/JXptRVrOlgaGUG/nX0y3+RZUz5iz5t6LdHlDt4TDs5jTz2h/QnzmDJzGom20SfzT0PJVXeUKn6u83ztTNIq'
    b'+mm6V4hYvBCfqOQ3fuWTIApjU4ptPJ+CYceXQhj3OSpEeE+FZERftY++4KyR7azisseMscVQeTSU4lv3e4Os/CfI1n1Y5h6jPrIa'
    b'dHFhmj2CnFRSgdI83VXx0Jbjjwcu47gy8A1liPvb9XViYcSf1l0XFXQF4IxYdNjhfq9QqtymQOhD22m2z3exxlSrbGrBwvi3Uu7j'
    b'GF+QHQpdFEK8Rw/Fu9wOWs7Kur00VAhZFqeie6Tq2hhVBTZ/N2EjnRxv79CeXZ/+ONG8IM9Tloh5llj344X3vTtu7YIb7Xgzs90F'
    b'bLD1cDOszzauT+pSx74YFZMPri7HMxrH6QM0eKP4o010+mnyZL74fL417hI8HTwKd6vc8EK3oDEwM9eY3PuIzpClH6PgPIQ/vwBv'
    b'5bMrUpUN80FLTTcceuqHpfhyX4J+c9FVa1+Nd5J1A4GHp7szveeMBnOMzdyN7f6sg3HmXZYt1rQ9mOGx5TZjiJDAm0w99As6bawd'
    b'67dgUBiUJGaPise8qzvtHN2LHK2/1RG2QsrW11I6DavODj8IsRsiXK9onxYx3ypiAysJJ8dQC0Z0IHWq2r8R4n3KA9uFEnQpPRAt'
    b'BpkFFL4AyFIte2Mtgq2JqZUudbvxoxlDz3CeQqwSIUUY/t2C1SNL/ku3wMNHHH48jVnk3FBGmxbUn18ymoPFRUmVj+t+9m8tfsz/'
    b'ecgPlc+mqy+O4aZLKv0y03xz59rOuH5bvhyKophf8fC0bV7x/B9QSwMEFAAAAAgAAAAhXD6j0rX6AwAAbgkAAAwAAABwYWlyLW1h'
    b'cC5jc3N9VduOgzYQfd+vQIoiJe064roQo0qV+hlVHwweiLuAkW2SbFH+vWMuCSFpH0KwGY/ncs6ZQ8uEIg2Yi1TfTk9IBYUhovmm'
    b'myw7sqJICVGiPE17cQwx7uWykopugBchri6CmxP1XHebCi0rZoRs6PgGt4/DcMMJGBdNqZ2eC91W7IeWSvDUPoiBurW2BN12daNp'
    b'4G2dIMGft01rpkrRUNdxnWN7TQ1cDWGVKBuaQ2NApYVsDNHiH6BegAbD8gI2ZPoVuWkFBq2IblmO99OD60VQv0SFnxtaCKUNyU+i'
    b'4k4/pnhmaveoyf727ljF3p+6l20/X5cBmrRSi6FCCmypzpCexmhzVuU7L2mvzq/O6GE4pORF738Jova6T2vRkMnad13MtmbXeSOw'
    b'Jqk8gyoqeaEnwTk0acby71LJruFUYdCsIqX9x9LtoKpEq8Fhxoncrf19brwI3RwD99Mo1mB2Cg2dKNnu00wqjnU0sqUehojdFdzZ'
    b'eJl/DNgyP30uFzmyDA07A6loNBjqLrEyxW3fZwfAS3D6QlQVbWQDqTZKfgOZDh2CKB3iGn1L21Lz4xx8/bk0tBtTowa0jE5HC7ph'
    b'YeIDn76LmpWwMggjnhT+3GlhnH66iB7iebsWWs8nCGf6xJRCSAeHyAnTu3kQLvOa3ur2xLTQD6/ec5b+Ibg9m76kgvVBSFOuZEvw'
    b'ai4vO0sPRL+zScIvj+f7ty6W2f6fj8DPYp7cUSs7k8saPsdVqyTvcvOux0NvCqlqOrxZSu+IhZV9zAhaoieAMP+KZmhZXHaafs0k'
    b'Rg4Ihv9NV4MSOTUs6yqm7FqvYnP6Bc43bub5vpvOQlNUcE0HySACpUbPwvF3p40oflB1cNmYebtkLY0xhpZxS3Ibj+N5c1APoalE'
    b'AzP3LDTXIQmnHztqaTnZ2dfnbLEyS47mnbKU+8PKCFpep94M8meVYfl9vnBAxr0QVquoFx2ibfpWwub7JwmPjmEYH5/oMLkaPSXh'
    b'2tND1lau/DjKY3dVhoPQA1vgLo6bLMgKPjPp1Qzr9oKU57I8yrVQqWW1rHbMcdzxOqRjyz03NrKNTabGUtGcEGVm2WX/pcv+83hx'
    b'3RQj05hUK8UAniUMPc9jfj7PSu7yHCC9oKLAMI0Aw7wo1q4C/dOiHhdgi/GbUR389cw8erIav9orZN5pchZaZNWKDV7hZ2G46hWL'
    b'GQCfYhtiWqPNQt7ZxH6ccR4kt4/fa8DxsbMDZ4J1ggNo3z9PxP65fLcVSxdfLaMs1cIF1aKXE2LiUPjgUHg3ekjRoqPHZ6Z6d2sc'
    b'Tv1ifnrxgpfj6PX/Y/Sij/3tXgFsTQFKEwV4OXBSy2ma2+VcDyuy/WJWDYi8ffwLUEsDBBQAAAAIAAAAIVx+LQ3DFgUAAOoNAAAL'
    b'AAAAcGFpci1tYXAuanOdV81u20YQvucpFkQLkDVFyXbduDYUIzGMXhIjiHsxDAFekytyYYpLcFeSBUNALgXSFLn0nKI9BGjRS4ui'
    b'SH3u48T2O3RmuaRWlCwb9cGkdr752ZlvZpeu65HuE3L5iBBnKBmRquChcnbhdygyqYgcxYdHpEucRKl8p90ej8fBeDMQRdze6HQ6'
    b'bZADGuD9YRYqLjJSsCxihZsIqXySFyIahkr6RLKUhYpF9dpzesZSn4jsSEs8HUTlNi5onoDbSITDActUEBaMKnaQMvzlOhEfOd6u'
    b'VtDQIEyplId0wDDWnPKilTE1FsW5Y6OkmqQskEy9LETOCjVxnVZLowsxls4s3iBlWawS46KMKWE04lksHxZWhV4SWSUyofVFQdzS'
    b'RYo5IaJPTpzb797dvP1w+/aKXP/+2/W7KwjOufnhw80v78n1xzfXP39P4PX2xzd6/ae/r/+4uvn1dYXtVdmsYldcpWxF4DKnWRU5'
    b'KdGBYhdqX2QKAKCpQ6sA9eZonkO5Xa1g1KdWys5Y9LBsAXBJomDVsSsQJrRQdxo8PHI1WyEhyMqqdqiDJX+qgNtnQ8VcZ8TZ+Jm4'
    b'wNR1SIesA5H1v1U6ecEkK0bsqcyBra8ocB31M5GxVWq04LSV8ChiGcJVMZzB9Z44dMvFt+IYtsWxFV1O1kiw5ZF2k4zkCx2krSx5'
    b'xFAz4Qp18bFHNh53yA55vDmHzKlKkLkZG5MXNHdNDHXXUniMIJcuj2bcsZh5cs4mPkl5xmQPCartzZCkFAWgcUDDxEUxRoTPsrDP'
    b'uVSBEnGcYjKxumyQJ1RybDswTrpdyEDk1SScWmyqw4RgMki/C+3qE+7rBDS5nrI+kgRF2qiDHnSGyDMhUkYzVD9Bea/2VqpeINFR'
    b'fY+sb21BFre/3AInCup6bEweu2DK88kEC2Zq5/KGnXL79/MUcbO208map08EoZ++IJ9dXkzhXxnIlOzDuwlzcx2L/dXXHUvu2+Jt'
    b'FG9voHgCki2gOr6drvKqC4aeyzpFMZtZLGuHs0ELHDBfLvEBjVm5hs5KLpqBx9UMN+Bge7X/EZRYgON+H15Ml7VkSIFjcQuOKHHO'
    b'Zlkru84MIjRWSwqmhkWmHdijqW6riqyGTV5FWInh4GLA4bg6aXIO+AT1X1iFWdbzrHFmItLheQuTXrNTD3pMNCj3lrYdZhFRODd8'
    b'0qepZD2764wxRdXwgecS/pX4uYFblloMVSgGWG27e+arbjDNwlfLVu01hEtdcZjk09OFCMrzWIl8rrna650153Nnt7HLSNw9+12H'
    b'Y1HK8/O+Yw6LN8xWGUOOZbGdMm25cSSabX766/XNx/d6s3AKm1928OCroTmjIE8VXJYKpF49nMxo0unHfJj5v+Z8+tM2bHJoeAbZ'
    b'Mfs32/N2bRqW4KXDdXk/8PpiaI01wVemDbpXCeseofGBmuT6SDfSeeHioW/CaeBsplhjt0EVg108gfH0Rg765AgEWWy6W6e4upl6'
    b'3r1mdH6d+SusMeWtOeTff8js2uasaYncqwiyY9HDoGcXN4MeLUc3M4rXrW75Ht8VZVNnGQHnNjCPp1F0MAIwntssA446AwFfCLDC'
    b'Csd3ve6T+spg9B9mACg+Yg0Dd1Vg0UQfmCf/p/uzdNiM/OGOw5SH56V29cWy4NhqN22muhCb56JX+9PEKFY3ax+tVZ8S8CkVFCxP'
    b'acj2E55G8Inlai0NwC4eQ09ANK++2XwJPQQXvO5l+R023X009fC29x9QSwMEFAAAAAgAAAAhXAIW5E06HwAACU8AAA0AAABwcm9k'
    b'dWN0aW9uLmpzjXxbkxvHdfC7fsVoWM4CxOzs3HDbXYAlOZKtimirTD0kQaFUg5nGYswBBpoZ7AJiWEVbtIu27LLkiBblkApVkWM5'
    b'UdXHWNQl9ekpPyWPC+x/yDmnu+cGLKUqiZjp7nP69Olz7549uKpsfv7Z5suH9PPo6cXPniqbdx5uPnii4+/FBw+UzeOHF7+/t3n0'
    b'QLl47yG0KZt7Dzd3H67//Bscsf75g/W/f7Z58Mnmg3eV9Z8/2nz5RNncfXzx9qOL+w/X73yiK1cPnqvV6kqvr9x6TlHURcKUJI0D'
    b'L1WPnoMGL5olqTKfuAlLlJ4yUM+/vnfx4L6yfuc/Lz56oGqKuvnyL5vHd/Fp/favzp/8jNq++hSIVodHGQZ/EbtpEM0QR9MwNKXV'
    b'lP80m0ZhYOjOxEybP7wHKyPEX95b/+uviujGzE0XMfs7tuJjX3TjmIVvvM6mcxZT1xsmQl53l2+8Mvsp83DuN16LWZJA33bPjTlj'
    b'PjZ/f+WF7I3XgynbMd2r7oiFfML1kyfrf4XNePDp+ne0+M0XD9e/uZNt1/3768d/2tH+y9/K8cUNPX9ytzjdNPJZ+CN3Soy4pfjp'
    b'oaKe//XJ5vF93M/PngJ8PIa29UcP17/95OJ3n60f39v8+pOLX38NPdNwDl3XX31NVW7nKJN5GKQ5ytid+dEUUbzzKQrMR3dBggA4'
    b'WSUpm8JOeTjl53cvfvkFtqa4eeOA+dC6+fqLiw/fLyEPpvMc9ZS5Mxh28btfnX/1+PzJ75Ek5gfUuPnkvc39D3ljGjO2va4wmDE3'
    b'xqEgpQ/uX/zxN+df3aHJYLaDA+U1N3bDkIXKPI7E5ik3GZsnCjtl8UpZzIJUgcUp6YTBFO4pA4wnwNHQx18YjR0JUKv4sXuGbXMU'
    b'OR3QjxczjhB7rrveBGgB1UC9yBSBzwoLrS21lfYWKc6g5TSWjdVVvWVoVtfZX17VLaeNDY6x/9ZVvWvS3mY4omCWIq+8KIr9BDHw'
    b'J33qzmtzfBfT1HRdn9epedbrz/Q0ejlYMr9m1uv6TwFLTdXU7FFR68VZxq7HN4TaFGUEGnw4UK+YhmXbNgBeMUZm06InswNtDj7Z'
    b'3abRctShJqBOgyhkKcLZTdt0OjjGMk1mt2i0YbXsMT51jY456uZwIEUsJDDTsZttmsSzuvaIELRsx6Hp2qzruF4OljKXoCwLBtBY'
    b'07FGfDKYtOtYBOWMPM/NoXw3vklLa8EyTBprmK5FxJqWbHPMptMqkhiczPhsjtF22y5RZjvdJmfJuNlpGTRbl9kM4AjsNmdxJinz'
    b'KFzV+O5pyjgIQ1KW6CbTlLPATyc9s57tQMzAhsyUvWMEOiFgFISeutfgTwJRvbGnEi7swV9851ixhT/lbft8IuihB+g46O9xMm+X'
    b'iT0LYiaJ9aIwijVBo8aWoCo9Vb2EWFTK70DtLJqxIqU0x7MIVfYaNHNj7zKSR9GSK5p2pvnaRAPTxOLADXNCubQP0miuJYHPNDbz'
    b'NeafsCHIPunAQMIMNeXve8vGmfYPvVXD1/6x91ZjclReLm3nYIAz/uNQG/x99vsP9Luk36GGk+Ec9YYAVyRkeST/fUtgeAsgOYk7'
    b'QeWkVVBaPoDKhdV3MipdjBhwCgcht+JLOTV3QaFTtos7MVjDXs1NNdDeedKzDLJuL8Sxu9LHcTSt3QrZ7CSdHFL/ba32hhbUe/1b'
    b'2Ur4DG4vuHrdTSf6a69ctQ5o7FE2RDB6ALOsGjEf50VJza1rb8n3BMyZWx9KoNt1+QT2/3W03sBEBQQHFpsoI5aeMcbNenoWQWc4'
    b'iRa0RGFoozF1CpvKfMULYm8RurGScAeiP1cmH/lQW9a1EX+CaTIK+BAvjpKkN4elC+lLllqyGvZKZvtILBV9wdVk2UhWR7fLaMKo'
    b'5+rBzGfLH49rrh4zf+GxWm2uvQlcpTlq8/oxf3izfm1++Ga9Qsgk+A4Y+rsxFEV+pAmxGBjD7NEe1htcNt1BGA21kfh3Egw1F//N'
    b'h5plqGy3yeKQaMPe6s0m7bHegeEDktRKaxGLpnfE9G7WapWmucRghKmwGMnE9cEOXRkZXtO31C2T4S01r7Bp3J8fVe0fCkvIFG9J'
    b'Fm2JVstb0fMKn+Oeauqt3F7TpM+wwR5EL9FCkpgutXSlpUEaMmGR3RDcUk9NUjdOLyMZdLdMtKYAN3sctNdT4UW9li4bzmG63He2'
    b'VnSieKEL8quGs313NotSCszV/vEclE/xe+p1vlCFr1F5NXutpatGGwy+8kMw3DO/7Jcyax/NXS9IgUd6q1NyDQf978BNS2/m3JQ4'
    b'ATIFhVcILCUwgkoJCrtgJd4kirGR+ADtfehHzjb2jg9wSP/44KS8K9IixuDXBnvHyWmRNVMeAKoQA7GzFyOY2lAMpdO1FLtrAKkQ'
    b'GPXUYHqiKi7Yz/0Qc4Oeuv7n/4IcSIT7m7v/BTEsBPx6Fv8/fLx+518gGYMUDTK1B5s/31n/6Rtl82/fbD76xcX9B+efP1bW772r'
    b'iCyLJwlyOGGDvC3L+e4qm///6fqvj3HMH56uP4aeD78+f3rn/K93AFKBvOP8a8j3Ht7d/PcDSgA/f7p++xfrd+5h5gcb7rNx0j8G'
    b'ZoMLUAKflj1xw0hFRu+3jO8Rm/fb+CCct2Xhy4QFJ5MU3hx4AwzsB+4iSSDGfzFcgFlN/b9lpwGJVU+1cfcO+CT9Yx7f/yB2/YDN'
    b'UjlpDCrB9k+gFbAl4F4V/Gefth802O12IR5DPNQXjccJg9nBdKjlgW3b7bLx1kCzMqw1Zj4bEV1levrH+OCGVfrGIcQ6+ydhdLaT'
    b'PrMNwaUnJsnFv219KyVGG0LVURXSINLKpEADbdeejF/3jlkYBvOEa5PT7HBVsiDaVWJssVBKoQWifKlRizisXSmtp46WSrhacK83'
    b'QBkAI/UrJ3HgUy7FQ2WFdknBbIMcaiCzZw21ZjrHXApH+0HiTdz4BAsJJAMJd7DjKK6B8QbZ2reNo+Vxr92Bn0bP6tS5DurzRTKp'
    b'ZT5jHzyDQQGQSU9DyjicFnBa01tNbS/nNOQFe9KzyWlWPUBwtDrumfgD0zi7pgFSwITiNO2ORU/fcRpuO4glPUBjGpppdTT0bPQr'
    b'n522BikMPduGmT/bjmaabXpuGt382cbxBj23Ok723LYB1mjy55YtnsW+VVdFRGnZZufKVVe1VnE9lkmCAYqZiwbqfx2WKcVM+VaU'
    b'pt6ua8VRV3x/3B5DXmhpe7k95UK0n0C0Ni/tllITdhgjtQHhwDCEP9jyoSkf2vKhOxyCg9ztzHkEVmDMd3Hkdu7Ir3Q9HytCmX+D'
    b'bJny5kouY+polvbqR7elBr0+iRlTYjdIINKcRotZSjUGF0JVWZbAYgR0zgPmsb0EHLPHglMcBWs5Zaso1qvbimmQA+w0NavT1bot'
    b'2H9NxbRXhSgV+mzDAHWBbrML/xp2tb8p+y3L1LqO1pW9BZ3hjFzSJjSbttZqW8DfvGdFPWZXa3aH9SpxGIfAnC2to9ktTaX0P8Ne'
    b'XUgXdUVzYEFAVrOjbQHklqJp2GApWp0WGgrT2m0oTFtrmmQoWh18Qg1umh2rM0LhtHeQIUCdLnCspTVt0raOeEbwdmc09roIbgnZ'
    b'5qNxAgtHwxr4M47uuqzlj/noemZLfzxnGF7HKZjOKXA7EVYzmYu61ZsLtkBRgeYY+twZSIgSTF2wnFPmYqFyij7IX8SFEtZO2WjZ'
    b'Xc4FDbnZcjQVKyli87GzZV3aCcIEXIANMR2tZWxvxjbbWnYTWWUaHeQEvLSa9IKs6PjMHbdB9XWnnnuqYlyVeO4MYzOR9hIBYPSM'
    b'LiFrcWSFF747fJTYHafjW4wKSC3m26ylUrKwR/Fdzv/XA6aMwJ2hWs2waDfG4hlp4TQ6FZU/SCJhXyLamsyLeVjx8NluPQTfgLxG'
    b'prVBS7pIl2SZUEaSJPQALViB1tRUXkYr9LfNnf1b6siVzmoCQFnpKN+3gQgHVHWlOTZyPKej0o0modi/vbUE4IC3crod+F+DpeG6'
    b'SoQ76Lxamk3q22prneYzEFY2PYScHXadM6ANm9nVbDJTLVNrdyoMbIJpcDQHzZXWNFAIckKeK2WWNLSlOW30qfDcNkrPEFyJF6tV'
    b'foFRKEme45qMoebm4sp5B3bWAScN0+Mu77JQpR0C1WqXzOVb1O60tO6WuYQMFanAzK3iowoCvCV1JGiC902t41R4Bob9u/IMhYXc'
    b'BLIDXtpO+cXhJtQz3OaYbGDzElX23FMIJFCZM9SWZoG1MQgZ2HggxBHPTRQY8YzCw+0Fa7v+GOy0s62/2ekMqGsKYQIqrqt4i9Q9'
    b'c1eo2TELYU2Qs7qQkIQBpNZK4sXsjEZOGBa2lLcg8Ux26rFloxCCilhoH4EFzbJLhQ6TJKUr/rvUSdlN8FHtNrqo1m4PBXvSbnEP'
    b'1S08WV1uM51u0/WQ0UbzMo9MGmw3d3le26LttDSwxPa36jjongX/o1yTyc+kiMs99lldS/YbmbPgvdCDVoX3Zp6kFBLjVix7g+ER'
    b'hXbIoVnPOJpBHO7AT6ORxWxub3YAbVetrFpoGkcEzckddLqN2VXwqUCt2ejozVK1sG3nTaJgKKOwy60QSkcmrjQVeu/2aMxMZH+r'
    b'WZHC6i50wIogr8FuW2DFLQf+bxs7LPNSWzbsjMloeSsm/lIaYwarKaiUhS4QbCSpkdERzxSjWGyMUba9rTovux7DSuckms9ZrHEt'
    b'IczKaZAEI4iD0wlE0ScTcnwRRipxMNUL2wihKwS4gwFmGrhkMqsmrKj00jbli9GUL0NNAXd7E2FBxyDM66LAm3b5uSmfLfm8nc2g'
    b'fAscHYp58T8zF1keQhClWBvkD2DIcPrsl4doluPY/GSn63oWhHaZSSsisSUSQwAbGTJEYvqW59BhUqfZHbtMkkAw/Byta9Nh18jz'
    b'GI8IncpEwClwfcgpWj04iNILSJZ4gWHihTJSs+lhRoqRLUwNKzGrhigANQuOzc5RAEomdGzZg8iuUQu+16xfbWurnu00SGMowa8F'
    b'B9DcOao6JwrmIRQIvmf3ej3jGp7Tee2Rrx7C7JCVdtooxlnG83IczdJ9Ksp7E6wQpO5NlihMVNtTECwFRvAYy4/OgK6YudPLsx3B'
    b'KBtIAKch/DnYTTBvGHs7oAWQq9NzEzXC5jE5PkOYSM8ORhYOH2Nj8NsRz01KPIT3t0wbAgA65Ou4rVEHmboVYEAMBRFRhxBBqGuD'
    b'mZUTdPhz04BNBDq4WnZcz/XKyQDfC2JETxkMDM2gikNL2wfTjXvdhRZOHhhV7EIfibWIbzEWiFLtQ1Mau7MEBGHaU+kRA9vaPnBg'
    b'3+o69cyc4HhcbZt10HKA0y02M3NMBgUp5yblkoBEFrFNYDfmAg6Gsm3Uf7VU50TOuk637bdydZOwNsQGFgYesBsOpYHiagmpT7fr'
    b'jY1toJbT5bE3TNbBw3YAKtY6+Xmt3/H9bVhMO1uY4EF4gkEsuHteR1WwfPrLjzmsZ/idXUZaPT5ITk/68oxdHp7QAH7+zrtu55c4'
    b'eP0Ydrx0neDoObzJgPpKxQFN8dIljJkt8OzYhXjnlJ/NhQnTMEFZYUKSNaTBFIIaPvxI4KHLOdC2b0J/hNlmTzEAV8hiumYAzzOQ'
    b'DDf8Pk7IG4IkWbDCe8y86JTFoK7ZVGN3EabyNZsrivgFmAFY+QGaem8RJxGSBGKtGEOOKvazJU2CBIK3FQ6ATkirAn4vAd+I8pfw'
    b'FE8QMXWDGV+vkd8uOWFIRsJCsCc4U59zTof0OV7dEM012V/PAecLuqghezTl1A0XjN91Qqw5jI7nA98HI8WIITTuSFw6yY5uEtjz'
    b'eXYfZCqY50feAtN0HRC+FFLG/uLqFb+mzuPIXxDkPhaZpeQEY6X2PAf+p38SK/HdFBiR6mAW/VVdCNdRPk15AEwKSr5ganFEAClu'
    b'/MPXr78KvXvHfnBasBJYx8Vqf6kxSd0TpiqIeZ/2oacGfsh2j9uHaFqg6B8nc3dWSgLm/PyoeOah/M9Xyk9+YCs/+SHoDYzvH08s'
    b'MUBZP/pm8+jr4wNoOT4gjFszpotEnrCIt/5xAKMDMTtRnQ3tc+WXM3Gc9O+eIs8ipTY2trhDC0zKpziC0vPPv9g8xrtun55/fldF'
    b'bOImHF3Jqc3cKehJQAK1VyWMzbG2GOA5lCB9r4EAaFiJzr16ZjiwrUxulUgQ6BT4gXwYLdIUD/xXc+AOf1ELI+dgy914pWakCFDB'
    b'OVrlJPB9NutxKer/7x++FCQp50/urH/3IV0x/Oi94wOO/ZIpJX6wWVjydyGo9Pubj59s/vuBsvnqUzzMwj35TjggNGVFLE/vAezF'
    b'h+/n4Ds3de/Y5WFHtnow9KD1AjG8eNGUidPHqpjBglkoBXti9y9+8Vt+h05Z/8en699+rWwe3Nt8/THIqV2VOvbmTpEr44c1gQEt'
    b'rRHe+/97530xfJ5v0QJy2Vna3/z1P8XZXnZ29wlsw3xLQ8DCgk5yy1pUy/7mi4fnX32j8AuTgOvdzb0HksgEXEAohfHiN++iaMMc'
    b'm0/uwAjexwnDc9CMtAm4uPIRqGV1lGb30hNQeeHxg882d/9f4Xrq5p1P4CVj7pcP14//JCiEJZB33clHD+0bi7NlEqWbtx9tfv5E'
    b'4avjtI8ymskJ9g0QngJGCSlZIzZ3C5i7zRL0LqroiuZ+MBtHakU6qKdfYnpBclI8Dkj6FY4fkBzvkG9xQ6UkVq6fcInlvF1/fleB'
    b'pcBunj/5PZfWCgMnLjgHtB17jdJF1oIVw3s8e0U2FYxVlUPkHTPjRvI8qvAAb2Hm5k+y4rQcukKOWjlcN62WYtnqLiOVX04wFcuY'
    b'mJZTNHp4uZGc7IEcKEUBZ5GUHJTEbIf9hW7O72dYYqF1BcMhdE6IJGjU+uNHudWQ3a3zJw+fZS6kNmeki4YdQjEvgOFhaxjRpeZ+'
    b'5UY4iMVHn23wpveD9a/fF/fGNx/J838Ke9/+mXL+xWfnT+5uPngXB5W0A68frD/GCwqaIgz7xb/Ikfx29tZIZfPHJ5u7j8Vl9Iv7'
    b'fxGzkRUrEh4G06BgHelV4Xvex8HiogaGaeqg4suGal13ff+lUzCarwKbGMQ+NdULA++mqin8NrsMna9BkL5I8B7vIbXVZHBfxgxe'
    b'7NlYAzRC0MV2gpMDezYCGiKAs6BxezjVZ4IwSFeotycsW9AtCh0zSM6qulzdUXZN7gxi7OhsB+Y5xDkTLMNrHEjkK6UQN43mePc9'
    b'zsJcnJMnHc/3eEhfh01kbozDMK2iTjF1NTspIycGZIgLU4lkq5zrHBXymqM8rzkq5DVH1bzmqJLXyFytktscVXKbcspyVEpZjqoJ'
    b'ztF2moKJIohHbRdDGU8rlmltBv8UucqTgLpMK3ZlB88jjB4vZvnLPJiTpStnCeJaIgkMruN5TCoBBn4InPaugAvbJaa8U7YInDwv'
    b'hQ7+nuWmL0IOyNwZLUjnrQXqBRH51bVqypjdYOS06YGf6OMofgkC9Fot8DUeTxPU4EeL6QgkRA6dwyYOgmF9yHPyWzBaAfeQTg4r'
    b'A6kRR97O7zvmqWfh4xFygTfZCqcUigNpyxs3XvrRjR//RBcDgT7oegWvWdbGOHKsEwjwDX7zGSDyLJgEigOG+PVD9jXHQNLH+wo7'
    b'xFsuwSSjBkRWk99aZLigYQGmqYRNtNUbKgaSaLghH1MbtfwrEAKn1wyQ3gBk8+X7+PFOlXHFTVrKXQI69wa7vP5wT3sGQweAYnhN'
    b'p481YHZVrV5sdUcJT8VJDgr8x3cpHzq/jkwbYWQIyoaZ/AoaZm4vAaNAfSx1l4utaO0jpgr7BQr8ZufRU3SE4NU2j+5UPsDid/TU'
    b'Bn2/NODohsBMdMPkI+niHrlJyLIUA8KBoi/mzpm7VszCfv0nHM+jdPyWq+pP8+0RZlXca1QgrmPcjAiF/Zu/kaY1dxbbdmoSnd3A'
    b'RLjyvQslx8A0YqqelQ3EbPSSFSekvea/wF/wvbymAK73Rkp3qalvN3Rm/uVQQfSuwWTm86FkzuvFckipNvRCGBa1CVJzFIhMnLFB'
    b'pvHSaGGbTsEKaku2KJS0AJclMjZcmaoW5agwrs6xAL0vpEAnZLKsplJoK6FBpHAIsJNvG40H9wLu6jIQuc+lyjJlXmj2JRNxz5GQ'
    b'fo82YfPoGxSwx/c3f76DJHP3Rx2FEFAVERKPmlQcDn2bPz7Fz/twoaLGKlxe2URRIQaUhEgpEeeloRSgHXGc9DVhqYKVk7F3edni'
    b'Fx/LskVxfXu4inztz4DPyx78/izqLy+AII7vBFiql+yMWLPAUBY3pCwdG7hLIq7pZZHEzqi0APs83zuMBwSTtpVZRCMy0MpVuxBj'
    b'gMEvhxDl/SS60OYJDaP3rCxeGsrjscJY3rB7cMLexJF82SBkV9RGaQZ97vo38O57zdZUQ60XxK4Yd+t5qaeeGQVR7gEmiXjumlLj'
    b'T/rYDWg6/CVRnoNmc+xUG9pFKq/XDFXtcnQvv/DKq4TutRdu3ODoIB1Wd65cKHAJn1qq04DzwBMcN72B5R05F9V60JGDB+fVmsq4'
    b'LOaZAMWTKPSJjp2lJEkZHkgQ8A95pJtJxi5PX7GMXKlPMy5f0wEZ+fNi8JIHBaVqAUYFpxBwUqCN8s/jNrDnL0NEDcbutA5sEcHc'
    b'afa9o1Wvw/OrkQeiJcRFvRnt/91Ptnie+S0GHmDmoTCIaJ4iPTo9iDOK62BsITNIMtWQ4BG4b0j2fDp34Jh0flG2VqG4AhhGZwBD'
    b'R6zTYIbXUCWqOh6FnEyyXndZ6pVo8JBF3FcrJCylObLvRzPSqI5zqik/Le2U0PRtFoNl2DGHPNMCfyY+j8inxEzAatRa+9mUPPRq'
    b'/LR+1cq+MJGjV8R1WGuf+HFNsYz92uk+3ja/arYPathHb7B5plmF9qY+fRsr6QM14Up2HQgrko3WeOvDMoBuLEFb1Maq8Llsowbt'
    b'+GnMdRXxTXSTe+6M7bdL4WMuvaX60XCvXvHmvqrx3ci/wd3poIHv02TLCwrJHJaOhqS4cgbjVhFw5YRK5Z4HSzt/eaoUCoEUap5/'
    b'/o0st27+8B4YGQxceQS5fjeLII8EZgpzsEyANYMa1mbYdJ6uMCoRDkLIQ3U4j1RKEIVxMQMH5bHvT4LQB8uH0r6limWjgnDFEzUv'
    b'xjtc4lANmB2cFpISGFsK0HhtlAyrqjTAVGdWGr93kHaf6v5o+kt46DMhxCEs5it/C/IDKuNvGZVnkEd1UrxHBRYFzGj6jKEjum6F'
    b'Oeqz8EGEkdMJc1dFIPedsT7b8pwSUFBTAY4v8WESioirTihESuY4MU+zhyVWuvM5m/k1IFcTM2s0KhMmGiZ1ZEcmsu2bSgkJP4/Y'
    b'iiexdYhcFaeuScHwJyE4tdqWrRd7eoopRw3iI01xQbGTHc6OYuvd2/SjGzV1kqbzw4ODs7Mz/czWo/jkwDIMAyvNGOm4J9lWFL51'
    b'GNxkK41c4xAvlv14hJdldEAYByypcULqMHHZ3iCQjLL4WXb1e0UWCtaWb+Th11roMJCvuL6mpewrTku5mrsqU8v8kqHxoKOcY1CB'
    b'tieQ7Yg6ioP5dfeeMtANTccvVUjlQ9iAsNcHxmAxMp2o2i3/UL1ug0QJrDQCgp2JZVmqxj+1OFSvWG3bcfCPABQ/vlAP9U5W3qEJ'
    b'eVVoF3oifgtt1+uM8dJPBa2ZNfhuAoIVuyv1ULUVR71dZknmiKXQcUc8p9OUQRP9ZdYj/GVQv+rYmljtXAR3w8z+14Q3kcZ/a1ni'
    b'Y3xYGh95KADoL0f0+vOdfxYiX3HH9UbMVTX8yOWQh75bq9fb2TIz6rOAcF764lv8aZeIZAvp49/YAHXeUlA2CIZ4ic5bFd7NoRYf'
    b'BuCOK9zZN6/ZeuvQ0lucwDkZqWvqlfF45HTo+lmrxVpjV71dCbukASci6AVogEG8o2jHemg25/qMB9TlSFruh8QNC5P2jPAAvsKG'
    b'QG/V16MV2uX3CGqHrStOvizWhpd47w6TPHwwZaImVX9ZvoS07FMquTzWDcMEk76EwOel5Rw2d5YGbgjhD5j3ZRYN2TsI8SZRlLDX'
    b'+HZULG6Kn/LxYjlmnjBTocj+PcWh+rEN85owjVHUj5M4WsxlDW/A8Qxl0e6aRAwx4D5/LOsW1vkEKCEq/Q2VxJ3OacdxwICX6MWw'
    b'RgOoKpQHS3DgXABouzApJXHAEYPrL4NRLliCfC1m6N1qxVK6hvjlWQjms42GqJ3zM4tGT+Y2HCHJd7aZ4gwCAj7/MCNDFrhFA73Q'
    b'NBq35ocCE73gpa0gPCwg15TZIU+2hUeQTnExSybBOBVZZiEALcefEMK36hnQPCodVPCyW0EcYLm8kFU4l+EsKIsbnhzQH1oqHTM9'
    b'nwlY8Vin3+NpNz/BuaZ0QGDsen68II9yKBvYef4jLoWL6qSxo/jpTZi/AGp8Frqryw+oCrfV5iwm5cVUaBadwToaCkGXD8LAe8tz'
    b'slopsKielGU8kJUvLPCIAi48bp363crP/coxeqEKiQaW31aS5pUSv7KqHxU34yg7yJKF5Ft81bixxTpSNlnOOvH3vQY0PvvjDBpn'
    b'6Y4aFR3FFnc/X608vaqsGpuySnapdJWVjvOUMOPCsVEvLXF3TSxbR364hwTsXNTW+V+1+saPmwtL20l1EU0WeplG8Vbk/racZeXw'
    b'XDi3T04ryyvTlx1k76SR+C8Uu0ht5cT02w5eS4eu+a7sIiw3qa/y67K38kNTMFq36zj2/wBQSwMEFAAAAAgAAAAhXMzqDMI0EwAA'
    b'mkMAAAoAAABzdHlsZXMuY3NzpVtbr+O4kX7vX6Fto4HjhuXRXbKNWWQ3CyyCxQRB8pLFYB4oibKVY0teST6Xafi/bxUvEknRxz4J'
    b'Bj3HpimyWKz66qpt17aD8+OL4xTtse3cvjjQE906JemedzDqumdypt3WWXixl/m+HGvoEcdy3/dLPtaRuqclDMIQCTZ88Fg3sNgi'
    b'iEI/ivjQ6TLwaWkQhwkfq5tnGKFVFVcVH+kv+XDER0mYh4WYVtYnGMnIhuSCkOKdNDCUJDSpCB96qdsjHWAwh3lyuarucLGqyqNM'
    b'0LvvKDWfPbVNu3W+/uk/f3H+cqRvzi/w/evK+fpH0hekrIkc+GPb9O2R9CsHn+jPpKBi0csw0K7fOsWRnM5PQXB+W0Xr4OV1lSbn'
    b'tyVOqtoGqItiz/Fh6Cd/HTt/auCh1dc/t0Pr/I00vfM/f/26+voLOe4vjfPf7XCoC/j+H+fzkTp/+y8x4vyZAik9THd72tXsoOwO'
    b't84L6Z4YU9mGOSme9117aUr5C7vSkRi3f2+GA+1rILtpGzjJ9ct350fevrl9/Xvd7Ld525W0c2Hk+iVvy3fnx4l0+7rZejvnVDfu'
    b'a10Oh22Qeee3nbpdhzw7AqfhL22GJ3o81ueeOmRwfO+b4626fU6e4mgVRauNv1r70XI1dHCiM+lgPjDp2xJIcjt6pmRYqcQDIcDq'
    b'tln19EiLYVU35wvIMWNu3RyAIYM5hTg/hvZSHFxSDHXbbE+kqc+XI8EvO8d9pflzPbgDObuHen84wr/B5QxVaJKLOj/4T2KvnVNc'
    b'uh6+n9saL1NO25Z1T/IjLQUR43d4nj/QtINLjsf2lZa7FgSpHt636yi7fiHmFgN9G9ySFm3HSN7iXV2/bKu2uPQg9X0N6zo/2svA'
    b'lA4kzwEZrUtx56gpy3+rT+e2G0gz7MQ8t62qHtQlPMPd/nqoy5I2vzk/gMzzkbyzPaaHrl8O/uoQrA7h6ryq6v2lo5MoTD86P15B'
    b'YNy8o+R5+0zpGQ8IlG45D2rkniIli6gIkzTb8dO+HuoBjrXu4c+BkhIFUUgfMPS09cdzLQIv2ACCqAKH8pSufG/lZ6v1JlmKheqm'
    b'AQVbVx05AcVcXEFwn3xAINDQghyLJ98DkXSdwPkuOCZ0eblc7vgZQaMYa8llaNWFgQfw44GixGyTCJRAsq8CENkRECV4dqCnfltQ'
    b'lI7dPy79UFfvIF7wFSSWIYib0+EVMGm3J+dtkOCFrJGRsPnzdCOcBvfWyvisD3e/Y3x02cJwi68dOe8AFmEKG0OtdtdeHNPTjmNA'
    b'/TvdctDyU2AJwFIMqBWAXCxVOurTXjIwxJOKU7PPbf4PuF7A2mGLByN1s6vqI2y5BQR4BwQ90id/6eQdPtLQvn/ylk7dvNBueFpv'
    b'Im2ffujaZs8VGlSTszb2rtOMXP8x9TwhQYq8w4onIKMhLxMDFc6BPFZb2IkOxYFxjjMgY+dP8fgZP75chFiX+fBqxfC5BXFBre0o'
    b'Is4LZftl9os6k7LEG/IcZKt6Km4Wl8qd+ThFZUScejsGWHw/9rSz9pNePcf20L6gRowDv5KuJi5gEoLcz2eyp79J/JmsibbCllQD'
    b'yr486Nev0yFJDioKdn4nlNb1J1FB4awbwBypTp6qwcrl8VNUbXfaMtn5O4iLerLxZ3Y6h5KeqgRaTjTSPFvZX+6YvTuQsn0FvrsI'
    b'n6hHziLy85xGUQlrw7ouWIyertZHuEK3RNfJUMz82BbPO64hyXRq/CiADK3hpd/G3rdbB9dI8ZwNIyPIs6LabIAMAWMK6GTJy+G6'
    b'fqnpq4uYWaPm3BRU2pQPABA6J6MgCm8GwGAVrENQjBAVA0jzYwZTbJm34b524MobKbBcfoMbIm6g1doLR7CSku55yt4wEeyKYAju'
    b'we8AJU8zNnmcJBs0VtJ0uUN73kYaUfy8IRxuFbLzxhF6b+yCxQ7+2k8tiJoYNCYBGsZAYJWyeOAzlMkQZTbzxUPL2tGMARtcPFQX'
    b'R/A2lopsS9nIXJ/akoIDlPfGRTKDpIhDOAqzYo757eHWS0PSE+MKvMyj/kbbTzpVs1UV18tYNdJXVSfeQczQQEywK+PRYtR7nKBo'
    b'V+gzITep5QBz7sCQ0fLnobsgZAoaOQWL0IuSONMO78cQ9viCxEW5qSBGEVLctUeT8xYVwnEXzcSW2Qq8G7xz6YY5PK5QlzySnB4B'
    b'6+nQ1YUrvOF1D1J4pOJr243TCsBRhiJ84HGdniIB7xH91gQ58e4RbJENTeJU+cr9wKcm3Cry6zkAX8iowMIo4VC/1hBkNQYR2m/G'
    b'ZWtuh6RZlaLI4NGJvInP6Hru9ABiZ9reW7IuuOKpyunoaMZchDkGhDY0ac9oW1fwB/c6z30AXZh9fxOkKgvVgwsjiCZinPDvUtMF'
    b'9h5pNUiH+v8uNXgFImhbn7sa5ry7+YBfyB6N2viwwtZ4blmVq06EHb+DV+qZPDzTqKAh9Wn1IXr4nkG7dK40ouUg94hdzl39JxNg'
    b'+LiJKXGcBlk8kw+gQeGYHmCRhGYQXooFQD3yINrpq/IpV3WNcXtlpSKvkgqC0wW/Z/AY+kGbcQuGpWOj7hnkgI4Rk54TiOXgfgJw'
    b'svuOMQtp1z3Ey4hyLO5crVmeoF+tAa6Hg1uQrkRJa8sLHqZrX3vuFUNAAAEn/KodDoWFdFM+w/e9ku5XCzBncRA63jf4SEB+iJN5'
    b'35afMZGbOa2ae+JnM2+MhWmYWQo9HqSI5zh2fzpOsXiAESdKXdYAhBvGVfc/4p1yEO4vGsjOTFp/6DAN6FkCoumJuqnaD86Wg+3C'
    b'zTn9/mQW8SwI+BuFjZkODRyKprTJIg3BUcx1bAhBdYhUpLwsSEnuHD42iIew1RLxSbSpyoC5A2faYXhCGriTkkIorajFvqvLHf7P'
    b'hTPDCKwFj19OTY85DbAqTx46llW3dMT3IPLQ2YQRJcpFkQJvHh3QKJJhLtD5xrO7KoR7o2wOhCWZFLM1qfSRnHu67SloPxlG8ysN'
    b'Dl4AAjNbATT9vb2AOa3faGksPhwekjHNcsU3pEZfF7br+sEtDvURFISl05jwbPHmZbiQfps9h4KPVMkANlCUtaBHYNU8uq8xP8yG'
    b'+Ce6QzCtjhDS8STbTuHhx+bM6m0vgiwMoti0XGkQj7IU07iKGJ+QQcyrFQiESeuldoTtNqcgcBDY8rGcdHLoToTPQnnwqNCGg4Z5'
    b'4lwiV9u1e/SPNQtrouiGg2hQBFGUrBZhGkZxstz9DvpS0ret62uUWrxuQPUThPcum/SAV06STVwmkk+VRzdM5z7c47F0R8fFEcWc'
    b'Y53ghpIpix5LBPAqxiwVgO7MIs+JV9Ek0W9QOBEKK+z+QxZv0jyEZ8FSP1t0XeIjx0MVK6St0QDTbt00hGbwXtYdNyRbDlY3EmWS'
    b'LoBMM9l232JtJsBPRwf/npvAtXnatP4wpZNON5nqASjfAAtNY754FAd0mNhN4TYPITkveTwF4WrCdMBvDuAsPh2jh9jzzB3qEawy'
    b'I/aG4DOLiCGB/ux5zo+SVjzysp/SkE1k+aIqySalEXh1CyxJgN/AjYp5aHFb3HgbuVIFDv2IX48i1Z8xhEki7J4zcjFUvsWxNIsf'
    b'ZdJNQyH9Bwao/jyxF30y2siCxAjWjAPnmrFiQqXAenQD1gHCJ1ZxEdYEIQm9KJSyzEKmzxsxdbPJXtzH+jRIPBKsFkVCSFXx2IWW'
    b'NXc0uW/wSX9H9XYQpFbB5ttySmSq99sPpBuQxZ8OBQwHPBGgyPJ3yAozo/JxDnbMheoJHemx8hRFIKKYR5M1dqydHZ9tHtuXlgmi'
    b'ae15UL9RY2yUwOxzKUEjecfVIEYQgueoyroHMNIGkQEShYJgvXq+iwjCTUdX/Q2Tq9IeilpGMhoZOTKdfV6kVFmgKLlgPd8KZG0s'
    b'o/oeXvtOO70NnB5QB/TIGC+QFameEQpHu7go4jKkgU6NqKazXSCWJ9vgJ/8nlmAXfwLVfZVYHStpSDOdRQqk3JYqU/cFvTc29n8K'
    b'Roc2qcBRE8gXzR3anQmS1rX7E0GP3eIUXAF0z9ic4vKKq5qhig0/QrpnCkt5khgREBRnUGIC8FqK53fmETIsmhlC4YIICGRI5PwA'
    b'IyuWmjPNFg4UIY39eVbBTBpomLV7tFdjatYI05WP5fUgXq39WG/XSINvy7FJA9zKpXGoX0syEBfuoWhP9OcKgtrfbp5Tehiq5xpt'
    b'QjjlP0G0H6WrzFslwedpdmTtBksksqsnY3WhCCNnZONP/joIHmviUdp1blTjNSZonFmOpgGjAISqPbns6ejqmWWWYBOm0cZi1uUy'
    b'IbcwXHD5WrXpMkjd9mxBikmfUpxl8OAAu/tx7VzRiTFiEq1DImJyefTLa8axcZ4KwtnKU6rC7BMC4N+fsMCMV9dZq58P5LoCI3R4'
    b'LLkot5PdCrNkOQer0OqmTX6HcxbW9lKDDwKoPry7YKoGqlX2whuxjCXhpC49mha15rEQVp9N5E0d+r1b4N23pybE6hvGNUsLiHqF'
    b'NIP/Yp5pmtwq3Zqy6tWCTzgRIH/0OZlBG71vfhykqS+69ngEF3QECi8OE+Lw8kQyboeAa6lszv1D3hBiJGhE1xCEXUKMxnVhV2PZ'
    b'+17Yh1lYwtglfTRl9ziamfGRCuYAguOk7sITq8zhs0mO9GyUOFUsJvxg7k9u/Ynr6J4k/5qv51FMU5lb3Sh2REmSluZce45Hy9NC'
    b'nBuY5iPLvE1qRq28ySMIIz8Ow2mnQz1I5/9U97383FxOOe3uZ9eVEDbwrE0+6k4SOBYkrfwquiobjz8VGRwwuxp06KpjIsQEQYk9'
    b'AThSMOX/pq2tCUBrY4s1X2LmQP7p9heW84pSkhR57I1E6xR+XBxV/KQ8Bwjy1S14G6Vel7ODxI1ALVFryZby3qd691LFZUsfq13O'
    b'ap+aspV+HPif7Yjg9XjbWfJJIBOIHKQ7vhGKpIuXZQGr6ooV6YZ64OBrPozvl9jiqSly6sX5Jrk+unyu22XhumPZcQxw/9VmqWwW'
    b'E2J1TttCxOe3GjomYwGxylWWjudyiNkhsxquVv6ZvCg3mzFrz8j4fB3JjzGTEmbflPyZvYqEvjCWLka2ng/oB1sKI2pyLzazkyAB'
    b'hCYWtY2C2IsLi6zPE1LK9ha/ZrY9GnSJ1JE3tY2png9+nns2+l5VvS/ImRdub/ZBZqwRA7Pm3hSAh1EURqXu6nqVT4tyM9ldUT3T'
    b'GWDctT+JHCjA5TiM3gBrdFVMk8x26JP1TjKWeRrdUhEEoXjhKwuxFngLJIw5EKrXwuGSNO+vB9pRnbrPSGIaG4ncCHsR0SEcR9J7'
    b'yVy1hM7AypPsZKH5vZRNZHL3g1SC2f9kyUzkpNyDKQCNXInPZ4LmXlIYiKTNJzriwvOssVJrVMHG4ImQsd4yUaKfxRaCx3FYhqkO'
    b'0Zlf+PSqHeJu50capXFqtBIFSYhlKS38Ub3965eqbYdHvK8H4j0zoVPWp9mtjVeBzMd/gUrF+H7GAk6e01Q3oJl3lfOkZztnivlG'
    b'BzCCdih41/WxJSVjwkWRicTjgf8fTrSsyROYuYp2PYgjOMWYtmrFeyEu/4U2BV2yd7vQYlCW4MD3TZ7kex7wI2nqE98cfwWPEWL2'
    b'jDdTY6bmCg//4Zm+s5bj3pFzflRde4LITL6vktii8v99Yi8POGgH5Exfmcgcr+uX8ThTRWuDB+WUb/n7adObVbz6DkdSXr8Yu1Wm'
    b'bn/ZADINETOYZqvYGi3Ys3jVWolUK4ty824hPY1uk86zvjrp88y8PXYcy36T/ZoqtQy/JF+mV0Z0N0Bi4NX6MkeguPT83RNYauTm'
    b'fYWKjEfIJLWYGWCuiWe01cba9ejdGRq3Pba03t6uKScPbq5KF+0YO+temWTSh+2I3tVoCeXLRVoHaWKsZCmSeGaofq8lV20i1K4v'
    b'+EharXYTDKFVfJkQsj4NtYh/3xLi9loN2+he/bBCg3YaPSdZqMHz8FoNP9Xt2t/tbMpV1O/UZqSrPf0O+FbsuBl1/c9UEoW3qx6T'
    b'h2hci5XqjXFXRk1RzeuP9xDdQBBWzr+FIEIQ8OWFaUvWn26oh8UqjjuLgNWTEsne3FBO4M112bCMAo2ulg5+NfOh1h9kkdD0V1UV'
    b'kjVMbYp8++BqVzUJJp7+foJj9qDrOxmqpj6YzZv/bUTf6Ct9rIDsS7jUezZlUXbWH6kzZAIhnsFPtBvRHrWsENhebsDbVjssZSri'
    b'hkeEmQlsWdW7Ao2Ov4A3ol+NbrqV1jln4awFDkbTZS3NiHiF72WvZpsN6RbhmErP0kG8TuUEg8xZ4t8ia0oO3nhFJ9YRAlP0t/HD'
    b'FNVb+hXyeEEo7pTuHpMGSq564kUUzaXbyCdPk8Ns+vVuztDW+MaI0xNtI3nWxJn6Vo5FHBXHQ09x3LSJ3PmfIluRplCzAvx6zCyC'
    b'OWMqekunTotsZ4b/gzjbGydwFJg1F1zZi/o89LkBBX7KIwOLPQknZ/oGovt2JNctwuhsirc2Y/0hNW69B+qj4dHA3CBIUcebDg4T'
    b'p9Hif+AIGY31ajVD4dmNeIp/5Rz8vvo+iv33sSd0CqL09+XVgqjxC69ZgQt9IC81hIXoIqkv2l+//D9QSwECFAAUAAAACAAAACFc'
    b'AAAAAAIAAAAAAAAACQAAAAAAAAAAAAAAgAEAAAAALm5vamVreWxsUEsBAhQAFAAAAAgAAAAhXI/8PCQ+BgAAWxIAAAwAAAAAAAAA'
    b'AAAAAIABKQAAAGFuYWx5c2lzLmNzc1BLAQIUABQAAAAIAAAAIVwxzG6kwg8AAHkkAAALAAAAAAAAAAAAAACAAZEGAABhbmFseXNp'
    b'cy5qc1BLAQIUABQAAAAIAAAAIVxz+roRxxkAAB5UAAAGAAAAAAAAAAAAAACAAXwWAABhcHAuanNQSwECFAAUAAAACAAAACFcvbYA'
    b'eJlkAAD4ZAAAFAAAAAAAAAAAAAAAgAFnMAAAYXNzZXRzL3Nlb3VsdGVjaC5wbmdQSwECFAAUAAAACAAAACFc7u4fzWEKAACSHwAA'
    b'CAAAAAAAAAAAAAAAgAEylQAAZmxvdy5jc3NQSwECFAAUAAAACAAAACFc3JRnlokRAAA8KgAABwAAAAAAAAAAAAAAgAG5nwAAZmxv'
    b'dy5qc1BLAQIUABQAAAAIAAAAIVzxbROL/wgAADgaAAAKAAAAAAAAAAAAAACAAWexAABpbmRleC5odG1sUEsBAhQAFAAAAAgAAAAh'
    b'XF+HX7SZBAAAVgoAAAwAAAAAAAAAAAAAAIABjroAAGluZmVyZW5jZS5qc1BLAQIUABQAAAAIAAAAIVxrI448IAsAAN0lAAAIAAAA'
    b'AAAAAAAAAACAAVG/AABsaW5lLmNzc1BLAQIUABQAAAAIAAAAIVw+o9K1+gMAAG4JAAAMAAAAAAAAAAAAAACAAZfKAABwYWlyLW1h'
    b'cC5jc3NQSwECFAAUAAAACAAAACFcfi0NwxYFAADqDQAACwAAAAAAAAAAAAAAgAG7zgAAcGFpci1tYXAuanNQSwECFAAUAAAACAAA'
    b'ACFcAhbkTTofAAAJTwAADQAAAAAAAAAAAAAAgAH60wAAcHJvZHVjdGlvbi5qc1BLAQIUABQAAAAIAAAAIVzM6gzCNBMAAJpDAAAK'
    b'AAAAAAAAAAAAAACAAV/zAABzdHlsZXMuY3NzUEsFBgAAAAAOAA4AGQMAALsGAQAAAA=='
)

if __name__ == "__main__":
    main()
