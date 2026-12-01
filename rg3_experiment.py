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
    b'UEsDBBQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAALm5vamVreWxsAwBQSwMEFAAAAAgAAAAhXFZ/EXM5BQAAQw4AAAwAAABhbmFs'
    b'eXNpcy5jc3OVV9uO4jgQfR9p/yEaNBJoEzbOFZKX/RXHdsDCsSPbdMMi/n3LuXWSpjU9Lw3Y5bqcqjpVvWkUZSLAEou74cZ7ECWU'
    b'Lt6w3gYBl5ddCR84eONKMFtsSIgPdd2fkTuWxSZP2bGunj/2cFJzSbk8gRbKTSvwvThpTssTbgsUtbeFkPdoleGWK1loJrDlb6xs'
    b'MXVXBTq0N48I3LRblLU3P9rHb+9+nLS3XVkpTZkuEEgYJTj1elcFl2y8DDSm/GqKY3srK0wuJ62ukhZOBOvg5G6ZtFuEIspO/gaF'
    b'KI9SfxNihBDx8vTXEDQmBORGLPqAd0MQmFilIdCXgj1au6eTFLzhdiW4qbOqPtJeVYO5XAMGfwLLGjixLICMXBtpiobLBt+2URwC'
    b'JPtDVOudN5yFPtofUjjosB6QAxD9eJ8BclmHHBb8JAMOek1RYcMcHsuUnCPvUStpA8P/Y6OaHNSgfZKCnih2ejqJd8ZPZ1tkKCwh'
    b'VAugmxYTl7xgHyY5a0qnPjj3Yu592WB94rIIy3fIUlBphi/FhbE2wEKs/SiKitVKM1eP0jrMfv4sR4y47HRXQpHLPMET/j3Mu3K0'
    b'DrVXvnNqz4X71vsR6O7O1cgb05YTDF3gEFphg6V5Z/oFLkmHC4oAF4fRruw7Z0MJO9TZKvzs66AHA+1jxOc5OzVWK3laNuVHfItM'
    b'pIuH7qthAB7F+u4NugOr2iKFiD8FE3fBhIkLJp0FU4UkpGiZHcos5sIslCK0bm9zbZrOdA98zW0wpHLSnRNCycwX58UypjBc4Zim'
    b'JblqA89bxUGbfr6wWZwVpHQAbVPX9UuhWpGrgVY1vBLsoa7WWXIFsuCVGdqDSKDq2gAXxmPE7I1TJgnU6kA/HSAv+WmOmAt2ILz+'
    b'AArqudB3jr2pKLzQcwJztFwiP7H1uutWLrZ+VyPE8e5E9htMK0bRXLcztarg9GUJL7WP7iKgKPA4XFm3GKAeKwKF4a+RsMEPgVsD'
    b'5Th8WfvS/YQwOYZPeW2Y5qQAdVcBjA6/zdIRe/aXv+mUnEpZq5ov8jMOIOhnDwZPadnNDqwgWG3X4ZwZpvB3xg0d1cxLOE3Dsd5x'
    b'DlxVrRytFL1PKsY3h3BGJrjOXr6hY/ZIRXOW974Ns+Jb80SzlmG7jfyPIQITpB8hEQyPxcAwFmvb+aGxvIABwQ3EbO+CFVJJ9sHu'
    b'I4ZD8ntxwf9kxB2znltnEy5yQ687yOKVa647mZ62jNET12BeuCqkWQT8MdR2slwTNlEeoySfSVYfvvczZ2yKroK/XjCOYbdfZCRL'
    b'DszfVORY18fdTPGC3Tc0rijsVs7hIk2g310AfXU2SqrdvBq74dUDbLlgf5TwxI8zR/EOsHiajDOCfn6ohaEOy8ksRn2q8BaFkZ/n'
    b'MPYSf6QeeAfb3H23G/wPwX/osX+iPUq/CmJI3MjTYZ3W407EsLnq7zDqgkGjIcETv42lEPV0NEm7ZgZOi1mzkBf8b8HnYy0ZOb7V'
    b'CtZVLL4H9GwrW21p44rWEWSUzao17Vx052uLbgwMGLGEZjUuF5vCh+BEv+nAvstr7K33iG6h7TNCYVfQuFvHIc1MO3T7m+nnYvD9'
    b'2zDK8RbCCvr6yUNwffdYmHy8hgdQeL7QcEgmDW4n/vpxh+BhyPUw1h/T/w4AqodWt+AJPIFd75XdNJvsDkZ+Y9qZeG17ZJh+CXu8'
    b'4J7lLFxNjt8Nscd8PsWf5T+PIzQPudWsZtoEmtErYRQassu3VEF/47T0OEywYcmbviqACBj0ubdHB+NBe0I5XC3o/uvH/1BLAwQU'
    b'AAAACAAAACFcy6Xw3b4PAAB3JAAACwAAAGFuYWx5c2lzLmpzpVptc9vWsf6emf6HU7QxwBAGJcvp9NoiPWrqtJ6xU9ful46upgOR'
    b'oIgbEGABULaaeEa2WY9qyRM5NS3KplRpKtVxRm0Zm7blucqX/JT7kTj8D3f3vOCFlJz23plYxMuePXv2PLv77EE0LUeKJfLZe4Qo'
    b'zcAiQejb5VA5D/dlzw1CYgVls2GRIlk0naaFstdBxF3Q2H3O8K2GY5YtrTB7arqkqHOFBZ2UUUz7TDmlnFNOmfXGeUUnyjTeOCG7'
    b'LuH1ArtWFRWuf9/0+BsV3/xo6j/OK7dmy3O5XGJIaIeOFYAhs/AIrKWtb6L7+3SrT+iTHl3pDNudwTe96E6HRHf+QbeWSfSgB2+H'
    b'LfjbIcP7b2EAiV63aGtL0YWKvx7RJ48I7dwePt4n0ctlUEOi3hfwZI/2voLLLr27RejTdbp1SAYvlof3duTY6OuvogeHTHW7O3jZ'
    b'ojvrfCgziwxgaGsHnjyn7RVCd7p0tavAyLlkQY1yCKvRXJ2EXmg6bB+0yYkJ8gFxSUE8NELvY/umVdEmU67+T2PixwVwlpJyT7lm'
    b'ugu4Ty7T45JSkUyQC0TJK+QcipI8cWNtZ9OOrflWUPOcihwMY2HoqVNwMU2MiYlJUINDL95seK7lhrbpaGdyoFUg4ZNmfd7ytbR2'
    b'3DiYoNp0y6HtuaRquxUU/dRa0glcWzd1YrrBDcvXiWPOW45OrEW7YrllK8fASIhvhU3fJep0YHEdZccMgqJim6eFNgKXah5U5lWF'
    b'mD7cMVWOVZlfYnIMMrFISSV5ppmA0oq9mFJYN21XKU3XzhC7cuzIPEffLDN9Lq9OF2pnSiNK+HpQmF+hFEiU+N/M5FZo2k5AKmZo'
    b'npbrLirxdNNBs143/SVQxVaEmuSjkUnlaJxWXqcm5hPBlXBiScV9v5XZm9CcdyytZpkVyw904ns3ArEpY1vBRFOuRpuFhWB1iDrg'
    b'xwdbhDqjbja0WrEEQ2skKHsNWGbZc9DaGpoZ1kpqzvgvz3Y1gGjioQIowbdc4bxXQV+gZUxhGTY5YEr9UkoxvEfF7O3sxJzUL7UC'
    b'3vGNETg2BBHEE1PF1FRwGJOvZOzhhow+YebALzrjOIc2fK/SLIcfC8zXvQri266bCzG4ReQV2Tuj7DXdEJy+WGRC8f2C51WKoRG6'
    b'+dCoNnQyb7LbBt6651OKYJ9hfy2M4AokbAxi/IWMYQYgYFRtJ4QI9Ysl32B5pTSRE15hXoAXPM9rvhgDKyXgcUNqzqsFvBVJiblD'
    b'Jd+9IWoubQcafM0MLWZ0Ae+Y0fJRowA3afmyV28AmmC+ohxaEvIXVPr44fDLFbrVgkwOSXq7QwavDiCBDx+v0PuvotWVaHXPUM/J'
    b'gdPxwOj1SvSXP33vQDHB4OURkSM6kKnb0eqraH8HC8ugt0nbndSYtO08yIvqdKM0/OMDen9veP+QyKqwTKahknruQolPkugFr0Li'
    b'19BBOpoOjn5fFwZgiaGvuxmphg7rQiGIYa4x2u3C68R1iMlGAnMwKJUfIO49twKJQynR7s6w045etsQ0BKqdxi8LdHUPalQuuv+I'
    b'JItR83L3OYbBCp2AX6J/HtJny+nXHNt5lW7/UbiKmZR2FxP52dI1hq6ia90gVwB4HO8SpgKKsxKEui8YQKwktOqBCJrRQaMA1gVa'
    b'8yrUYlVPQxmqK4K5bgeBVdEzlhkLVpjoGB3zLlGubU7Y61ghcb3rQH4cyEwKf2hXtR9mjQ+8usXDkj8pFosq7a8MDnvDjRX65DnH'
    b'hYrFOIncXKIZ0Tcuj/hjxGi1O9zoIOkZtnfoxjoZPuxGLw/Zq4179HE/ARxGC7KYOz0QRWQwiRj5Y9sZVy1ePWZF0BEOMlVXOaIE'
    b'sOE+gZVAX4FEK61o61uUjTE1+m5OZ1sOIpuHg/4yycyCUOYBJ8chAeMjcQlqqqCAm7hBIh7VPAYfwwahew/JcSEMVR9zL8qkcZ8W'
    b'WJQC0f6RUE27Rxihw7V1iPlMypFzA7scvPg2etnHcBv0bsN/bK5qg6mim1yzvM3GVF7u/fl0aZb8Sg2XGlag6hO6YFfqaNR/9yZx'
    b'EFDePkBH1WPuNV7MFrHawxYfV82uNYG8BpYbeD679BYtf9G2boxUOa8hQtauNzw/NGEiUYQn9KmcDsb7QVgEMSjaOqkLYYwnmDAN'
    b'uqpjhkU5M0TMAhh4sVqFCIUSB+80UNawzE+LV8ywBonhpmYY7AU8n7dgDrw2GIf7VVVDyUx2uVGzfKtoQy4Br7UQl3sPBz120W5F'
    b'2x11bpYprjqe52t24WwOOAb9+lvYLRixeYSX0e0tlOc3MJ62N/G+sxftH57wCIfMzdrvn53LGGOHtV9g/a8beIloEFdQONhbrxmm'
    b'BOAukcGbMMMQQutmeAX9etH3Pb8Yb5oRs39IPRMiXC4QGc4cxQRAQveWMW9MQJ8Dv5A7aKsrEwzEFY+pRK1dCQzHchfCGgPxoMfj'
    b'5uG6rLU8SiA1RfudaH09VWSFEeeISg93YfZB70vMXYMXPbzH3LW9Ej2Qs7Jct9OiL/pJaEscGg0og0mMp14IcF2V7+MKnJKpAnV+'
    b'1+CP5XvaWU4HOVrY+wp+2KLXlulb6BGftpKwx9XwnhOzLt07gDwAiQWzAbSaADSSLFwkk802dKDDdp+2j6DffP7/4CPQJvBCyaLO'
    b'4DyfNRj8PcFZ0Sy+p4B/Zm5rm25wLtZeY5nkb1tk+MWfBm92GLXpLUdftLSZqzlcM/yj2/tkePtg8GKNdePtFt1di32kJbZwIwCW'
    b'oTlzNdU/Zg1ap/fWcsa/xnIgkWagLthR2lOQGDIZAjIPYxHVYok9NucDrSqNymUZiG+6n1qVYmqIOu3Y0LE1TDfl27Rf8c00iMyT'
    b'IFxCNnDDroS1c2oeev0PjpmwAGYB34OGqjAP/1C5dBdv8lOyKT9NF8COVKuSthr6qBDM5fkP7dYWdTuHtqN1/GgFezmWATUbyT9y'
    b'eyxvqS1R5AJOn7bdEELdDpdgGSyRQs4wJvPGTz/8YLHA7s/BfY73zomWM4lHTrA05hWjLTp0jc26GyisAYZWfSqFcrBVHOWIM5wp'
    b'iEpo0adK056T0oGbF6BFfBfRFs/JYKo0bG8CTpOzI4BvP3q9DBpfvBW4h3jA3CemGrY70Z0OK/+tQwz8aHeZhQuwq5mrAryiHeEB'
    b'k+UELNz6ECx90BbtbpHkYIl2VkTGG7w5FPNhMLKuZqtDd/tJKkCQi4OGzCEH81TCXdBT3RZkJCQEmMoZCVgebj7i7sr6PLQdK1Ay'
    b'/T4sEhPSFH17iHGO12fhGs2FJotu/H1MscJPAxB/8cEEsjFeOaRlqEDiD0s1NhNISWGKnUOZdyT7Y+ox04gMBM0SQC5G2RQOBhme'
    b'O0eyEdiU5WScFkJ1Gba/ks7BTHzngD5rMVy1tt6dhhPfj+1AOknVgeE3fUs5Jj13jqeGYxWPE0yOPzWfMANsziVhEPUsNXjj3omD'
    b'BWuQ4wWlGK9qqRw6yjirZjn0fOCckzHnFKHBaxwUBmS08coAzEeDb3r/Cvd07LodBiPMM+YYWZY5bwbWyHEKHpfgYzwxYb9VYE6m'
    b'I09d4qIxU1mEPtpfOqGaxl2UbK2SfAwzMF+le3MdD4RF+YxW38LeHQw7LdpFRiDa+knZ0zdItHoQbR3RZw8lHuNzA46/jz75BOGR'
    b'QT4mGwDr4L/xsLpHn/QGL3cSyhA9WxNw5fkDExSA6crlq4mVqOBpi957gPCHxckBO13aXskC+/srrkiZ2eQo7JVrFwsH5xuh6UPj'
    b'fM0qm46jY4l4H7MAvXubRfnXz7FHxbAVlBOzSRvX8Lyvk8xWiIaGN2Jyn9X/ufelmmfzQBZhT3j7dkx8iVHVsVHHd17vbH9HYzrL'
    b'nIHvZ3Zw7DFfCrYFI3ZCBzwrNmBWFbzr40lCX3WBWap6zN61Yxh9To+9wk4vAHR6vGI8FJnTR1X/WxuWnp4JJhNnNiCefNTB6hyb'
    b'f05XM97CJA2rR1qPvBlP4ZDkp3sNVm9eAPCP0k1+tno1fK/hBaaT5gw8qiRIIXiero2Tbd65p8IGBmZJArho+0CUCLQNQga/LiXV'
    b'LEZOUl+WQVwMwSPHZNaEbF/6OeuJDl5DQGMaYXElMskzVMeIgPRAS0gwfv7nHpZ32r6P5mDSkP3VSN6AIp3EN66O1TppCzlzVp5l'
    b'wAp29qPeU+DuJDk6AX1oPEwwnou4NSdnjxI8hJaX0Ltb9A7QqyO2iZnNvfRzsTWy+m7cYxVMJjLmFwTJbh9tx7qSCSA81PjuzVis'
    b'g43R29bg1Xpq6eI7HTZhd2/DRAfA8pgv2LkZS4rclBOKPpk2CeC9WlRqYdgIzhUKpn/TXjQ8f6EAfL4w+eHkpDEx9ZOzUwrhEVRU'
    b'fjfvAPFUoIQCk3I9r2G5lk9cD9RYvo/fjiT97D2PXrRlpQTSdhlk/3D6qvkHQjcPdXLpo8vXyJmJyZ9MF8zSu6nf6+cQRuzYgfXQ'
    b'sT/usBQIfsdTv42+SFsnYp0Bg5PVZbY7wI5v46fXR7T9LT5OIR7evuZNM223AUWwI/ceAA2AyFobdtoM8K8fIX9DQvvsIdbL6Ms9'
    b'Im1d7QK2Bm/XBC2kqzvDDmOdk9hXP13nRbGPn3ovX//NlSQSUrsjccVjRYDq8RGG0R2knUe094AkHwro9i5vwvVsiUgNubsFwONC'
    b'jHf2lv/vDJDeXRFhgB+kWQLJth3SYsxDXXLp19dkPRQpSszPA4Idf3Sivx3Eo7qAEhw49SHsmibiYQq7ou/eIB++vyfj5gw8y+He'
    b'RI96nAKs43fuxJFs//eJ5G7cio11dE5yGMvOXt+26JPnLLWJ+Ns+EFmPv+L7JGhLB8lhNlUcTy85B1T1MzG75DawPoNnDV4IMBkI'
    b'UiNKMG3tDfCI+PuJpm+5FcvXoLbj4UGWWPqeFxYrXrlZt9wQz/wvOhZe/mzpUkVTGJU8bbqmsxTYgexl8aAfx5HPPyc/FFovGHGJ'
    b'Tj825HlmTiw9TTMCvyjFUsesi8nT5BhWmlC8AZ7zbhjXfjH1u5lPZi7/9vql65nDDzS4KKUvGH7TDWZnAx8PZ5sh+Bcug4Zjh3jB'
    b'hOdEo/65kpsb+6IzpklhjxV9UapZPFFN/DmE+UN+H0W/Gbi4j3CNbog9587w7hZj1bs9LLXsf7roQ18GGFuP/rrGEhqC8YB2DsY/'
    b'XijnhWdvpazH5Ms+Q123Qm3G980lo+p7dY1N//um5S9dtxwLW5sZx9FU8SV9FofNqTndBbuLJfxr4Ff8wAqNGF8CBEyT7UKK/+Vv'
    b'rlweO9AQCGfnEcd+MRYf1Y4/gF/EjdKl84345D1/XM8U+DnZeqsp205cpZozqp5/0SzXNMBKCXol5i38Y9TMAB6esGh0cIK/GQnJ'
    b'z3h83Tr/3q2cBoI/eO9/AVBLAwQUAAAACAAAACFc+8h90/ogAAAHawAABgAAAGFwcC5qc6U9bW8cx3nfA/Q/rLZOsmfdnUjJjVsy'
    b'DCHLUiPElgQxcD8Qh2J5t8db6W73srvHlyoEVJcxFEuuJceKqFZSJUCOnUJAGVmKZdRpgfSf5CPv+B/6vMz77pGS7Q/i7cwzM888'
    b'88zzNs+Mg6DmLfzEu/I9z/NHeeTlRRa3C38evttpkhfea96CF3cQppO2R4MoKZqrUXG6H+HPtzbPdoK4U9PgeZTkaQZt1uOkk643'
    b'L/79iX9cOn1u6fxFDbMW53Ga2DDvnV06e/6chokHw1ERZTlAXRlEYTLn+fsf/3rvq4d7u5/4dW8QdWIqnDy+Nbl9lwuLLIqgaO/p'
    b'7uTh7fH7O+Mnz6C0HydRmCHo9sP9ndv7/3Zj76ur/paB8rAfFzRQFgI+AwAdX/9icu3e5MH25P7O5I+fTv54DzrKN/MiGoRF3MZB'
    b'vtze/+C5risyqOjGUQcHevF8/+6nos4YqIg2infTTtSnwTpFGdesi4M/uDf+6PH+x0/GD69NPny8/+ELnHB/CFXvvnPB7DAehKuR'
    b'7lHD1L12gtQ5de6chUBc9CMCRVSQpL/6iEfwxv/5xfgjHIj6xEncfzb+rxeTz6/qqmgt7I9gmikRfvsP4w8/83BRdq9CZZiE/c08'
    b'znlSe19+4+3ffjbZvi9WAFu8/wQI4k2u35vc2TXRGkTIdIQXlHleJyqidoGkXPbHf7w2/o9fe3tPr1LbazvQnz+5/njy8J4n6oAF'
    b'BI6Aszd58Ghy/6oH9fufXMMGTYDbxvoPP/VwUk+vIQr7d3ZgbT2np2s7kwe/Gl+/Nr7+uOm36oRNFrXDfh9xmTx4sr+zPbn3xWE4'
    b'cOHk3jfjR/e8/Rs3YYn3bwPs19i4PMIQhqAtQYMAO+xeHX+8jYMc2qWcJgzPCGG1gL3/YuqI3Vkc6swstL8paSrHndwF6smZEo0e'
    b'7QI78+7TXXnjWzc9YI/9W/eAAWCxv9j77x1v/MEnk/vb0OX40X1vdnLnpgeVe1/fmPz7jcnntxwswnZ7lIXtTTHt/bu3xbQnD7cn'
    b'T5+JZbLm+Ntb8BOZS85x2xt//mD/wY3SVAUs0e7zf0XC/f6Z2eqD30y+vAnjIcp7T6H9+zuTnecKQ0DQ4NA2CIa4ExaRZlLJE4Qq'
    b'IM1ytMhGkZpdMQoZxmQV3OXpOsLCnybAFz3RgPfksrkpBXPtXJu8eGQ3zEUjsV2Xzf06vdWaM688HAz7xqQYBT3bJhbY0zEquUjw'
    b'cJjnNvJM/xIaR0zsiYhmj/2+jWA6KtrpIHonXBEyrhjO2TIBeu4mqgyX9Wvcn12AUxg83nv6p/GXuEpFoouB4a8/txRBAUgoWqzF'
    b'0TpILaQAyl+QsvA1jLJumg3CpB2RrCQlBeWsj1ARoDKBAlYlomEfIfpD31oyH0Q0aTIUfvAppR4K7zCPzsR97pqpLErPglBMRv0+'
    b'f51n6ogi6pxXVDUW2HOpbpyF6/InIE6ithv28whqorUIl5k+nU2QjpIif2vz4gh1dxKte/8QhZffDYcB6f9+VOAa4yottxi/i/oz'
    b'GQ1WWJ1jQ9EIWnVHSRs1ihexRREU4So07gM7nQsHgBDqnKgm1oQRifrQjbJG2lkEy3ZaNydsgMxdL1D91KBRU31Bc/VbA9NI3pEF'
    b'Igw1QOqdSpMCOoYmVD8vdEIxyhBn/Nwyp7EyKoo0CfrIsHVWuHUvTU714/ZlWAeYJa5xxXzk/H3uAcWgLzoQE0KENoeIvIRR5XlU'
    b'nCyAj6A8Cvwwi8MGYYDKF/8aJJEoWBOtaA9KKc+JGxXSariw0zm9Bsi+E4NFlERZ4Ldxfr6aae0wMqVD/JMHSKR05ZKkB/SdRcN+'
    b'2I5O9eJ+J4uSoNlsnl+5BAg0YcAsjvIA4ZsD4KBgOe4AZ8Eitkj4Imedp46DhHgHLNNarTR2J4ZNGgrL1bsisfSFnvG9o94SjJSs'
    b'BoJp0eBF2FpzGHaWijArghOwPDN+bd7uOc8Co0M2hZvZKMmbXbB0g4zEcJNEhLewsMACR3z/4AdQJQSKUSlLqJpkiVFJ3y4SaxYS'
    b'bGu/EhLuKCSv3FGG8TBCu65iwtQ+X162JlA3x6mb+Leal9I4Cfxf+rWWO0gvLVJepanbJR6s+poz86yNO5UnPczSzqhd5MAmLZ6F'
    b'5uA+7mibE46i0bsDlszvwbb1Jndf7D276im1qjdbJ2qnHWAP3Ihhvpm0/cO4PW+nWcTypQ6DrrK7cUJOC7flkXPEa804PxMnIJEZ'
    b'ulZT3PmXq5/6rqzCNZrxfvlLT3/OqhaCh7kfC0OG/rHXnJmZ9Rb5s1mkpzeGaQI0jcN+cLzmzamKM/FG1AkY7/J2YrUQAIeZ8zGU'
    b'RbMXcrVCzazEvYWV88YKt4Wm92ZIkdOfhP4U+GdLzAZak/3UBJV8Omz3gkBYJF7MTq3XXuYSmCUOAhwRdZbjFnz6xdCHKfrdxMep'
    b'urVdri2gtnX0KLClwk9jnjPmoK1s8rZLJGId/x6S06QTTxYmirPEKeL8tlA5aZKaZFkGgE5LGSiWo4SdFEPg4W7SqmufxS42HQ1d'
    b'MxTGmHALjnuve1jJfwlAtjcMdqopACEkXNzJm/0oWQVTlnraEnuf590y54BucopbD6iceMfgLyyoCSBY2TN7IM7WBhI1hd0KzVFY'
    b'QxcC/yPYK+0U6LXcQXcWmxIGiqtP0OrPzszAbKmmpqpmSSR8397dV8QuJtit0kqPhmjIXgjjLA/sZUZ5g/oBLBqUUFlgLe0QWoBO'
    b'1tbRGhGVtBwqOWZo0ndxq2ao88IgPqj0BdFTM4//KULJgP0tAaMSXI2LEcxsV/OKHlrnp7MsBV1uu11n3/b2nj8BiUie1PXH498p'
    b'Z1KyPVt5RRXGklN5lpc8hZ9QqfOiHqcCtWySIN4Fb23cjojumvi81DoIWfJWf3sLfAFv78UuuKAUELj/zeTrnf3bO+gbTW5/OPnw'
    b'uTMBvbiIOA0057E8DjQesHK5USyEBa6nKl3j0ksEC8BFkyQ/KCDYPGtQsCYLLrWEENtSAvXYMQ+FGCsLL85hnhEgE4I6AF0DwuaH'
    b'ObpDjbTb6Kb9jnfyQtM7ye4FEdUbjNCH6YXQOgRPjiz2XpoVzbIbSwyKDGmaKP2wQM4rcN0Ms4HQBNsBPYpgjSoN66Hg32yQUW0g'
    b'gkuFiiWtgeQAKQ5EC1FqrMGfGuzd41vCOhMbJB2evAA44ZhkoyBSQM5ROwLBXl8hfgqxi58seCv4dxHmOeetUB9a10Zh1u4ttdMh'
    b'6FBw4UylhN8sCggzX2tX/rZ2+rIvQ1p+3dehLx9MiaTdH3XAEuX+QeQg/VlhoL8lV1RGRNF8RmvXcbOvJHMm/XkvokDtR3MUGHzx'
    b'CBjXmzzdGf/uyfjp7T9/xSFFb7z7+8n1+3/+yo3eUVwDft26CSCf7v3Pi8lvn4E5cxc4npzl390Hphl/9g3GSvae3wRDR26ELcsz'
    b'BcRMs9FGzMIBIzFuoPA7Y4HEJCRsdj2cQHXPQq5OIaoyUs6w3t7uXYoYsiQ5+zbiNvnNLsULb3zEoT1o506BhM37u5NrD0VoDGTN'
    b'3u7VyYPPOAp2lQJnYEzC0HtfPjTk5pb0q9Fllt7VW5vE/Sj/HH7G+rdgOxO7YaA1AfOg7fjEOTI87WiH/U0tE+dISYRiaNwJxLom'
    b'0ApKjgXejoFoseiKjjmzC948aElqrkEIzdwWFti76hdHIz/b7pL2kaj25hRVlJFQ6oJwmIJWqRPT5VkAuUQmdI0LDNUKFLadMFJy'
    b'/HvedGGogn7Nb2lhUzP9J9T5AoRRsJddLipgyzPQ6DrGNiwD/iJjUtsYr6EjRIj5taZtQkmEJRzNsgRlzB1haOkahG8J1JgFgPKa'
    b'TwE1nC4AZVus3B8Vl6faS9M8OiUnbJpTNgnmbavLXGIOmcltJQqzcN0pkeExp5hDY1BIwTDVnCJkqlSojKQTZRdgskFFvAEGvCAt'
    b'74tkmZe9gGE/RV4EKg2zBn741p7J11ZFhIsYFmNkoQzY5DLIUza4wF6YGio7txT4vQK8rGPH1tfXm+snmmm2euz4zMzMMRgNY08q'
    b'lOZ5TghGj13Tztfy5WizTkvL4RgY3A4sYb2I51mGH2Gv41HYzo68EYBjqwGUsKBs9yK5TEuGbgnbWmySstnORmkgjfhO1IVZzWlP'
    b'Egw1MEqawPuFtjlWmF8bYdP0pUvOm+O4yd7JNB4e7SZmsw3EkDgBBzhxAqyi43/zt69zUd3bRDtZcgxCvHnca3g/Ov66KrR8hwyt'
    b'kwilx4Ic9BgTQuhME3oQZpcpKCvIqTkr8CnaCCt/Zavu+XzIhIb05PFV0p+gzf/3C/p1+4Z9coaF4uCNz2ECdYJUQxuB4+/GMZU8'
    b'pJDQ8vCp5tfqFYgNw6KHeHXm/HeBWrMz7715/KfH/27Wr1Mcdw43TbgBltrWyzT3j24Gmmi1o77b1QqIDQxuTelOBNWvbMzN1Dfn'
    b'Zo8jtWabM9Woa+BZhH7zjS0OHR4Me+IEwP7d7EvBHn9zRgG/BBpvHEekZ7bMM79DUadGPIQ+Ba1RG+Heo/vyCwy18K7z2lmaCx+m'
    b'B989dFmKFNy+XpQ12dMROyCGbZ7BYnijHNppvg/BYIHtk8WrvcIDATtMAbJJg6Hh1OMo2kzdw+XFYByzhjBmQCyBZAG4eGFm3ot/'
    b'bG+ImiMo26Mi7XZxVxIYyIGmEe73QIR6V3jEoyYM7zbonmJE3nov7kde4AxGUVW7W7BPeEQlB2kO0Lf/HnInjnQs1qGI48ik/tEN'
    b'rhB73KwWopD+pR3eHI7yXlC9CfCXwe2C082gAsiroUsiIv+C2WM7ztosL9obcxvQSmFWb2/ObWKB6KpWz+ZONH9kDEq9+Vt6/rS4'
    b'4XAICx1Ml0nAeA+eCJnk/fkrfVANmxqjOK8bSBiBnKP+9wla8rsBLTG0oX2toQxyEpIWrVFTVx1ZUKOasnxgwqD8wPKx9ZqPx+/b'
    b'Dz3pe7BQHH/2UOJnSClnNjgdhCLsF/2/3PnYE8Sx5LY/J2lmnQp7M3u79/yyqcJ2DGeUuPErkbyizDbtTCunV2lhOiFULRb5YGSu'
    b'FPVi7Vkd8tS5QWf68JcxCyRL8uGsRoTikNAX2DcjkDbK+ZAFUryRmUqnyXMmfjozZ9k8mQCUjRSbZcOmVSFTYV2Xu5QJTPYxCHbp'
    b'y2Ni0Yjzj5YNO1z1nibqiBf4x7TvxKmBsMt6YX5+PQms0/I6NlEx93nVTlvGom8MSzA9DfSFBzYn3SjqbauqF202q8p+2qZYCeJF'
    b'ktkIn0ioLSP8RXuEg1WlPVJBHYr94nbmXYMxYIxBSnELtcDd7Lcz0yNEIMLgNVHvO25JA48MS6OL1CQ7nr0803Ibg8zBYxuc4Mt1'
    b'Mau7kM5WCDUb0LwXdzoRbqAjcj3mTUerBKagtPwWJTXyPX6OX9QKfSXgjIiKz+K6nkoHwzCLc/Sv5v+KOpjmrljuCOr4nyFHWjyT'
    b'58Qxa7ktDZRNjouU9+M2eEnKxvaEkb0s+2yBqRvqL80gVNTA3mD2FTJXKF0y97PqADSKZevwEPNS2PRH/LGHBqsPmohvKYEmqSL0'
    b'v2LgIT4dmNzbRk6kYwh1mJg1xXGirAqMMexkIBxFlHBaiq8acmoWtefzw6xEFOUMIXoynlztgJpMYMv1cIUmpWhCBZh+wPTmT2v1'
    b'e1GIy0k1wqf8+U+hDFY1TvIoKy6m61LQL5cCddC1PtNfYx9ey99aSzmU7BaW1pBsPY1tT2RKiDwHqG7KWBiIlL4/T+hKy6LoSfVt'
    b'zWgl7Wy6M3oLyuQsHPdXynbT+Y0HAodWBd9R7hONUqbQt5gXdAfzwkQqd1olVA3KGsiSejNTJ7RaMTX4t8hg0MkD/KuU1hAPavPO'
    b'YPaZmhKZ+rzUbdCO0HG2cm3M7YbTMr+nCXGCQQAxvvgTOBQpBevMGJEODcYDNybIgbJyIEtPZ6vudkMUQqpZXUlympQAGjTzYhMY'
    b'No+KCxmwRlZsBn6jMczSVUzewaRE82CTTzPdLsykKLHlsdzXYMhnzLWnoAI2uWA6BFO9bTn7qkKvuSKbdlu1tCrpJh3mdNXg4flC'
    b'hgkn84YE/0/fr8T+3yl3xl6vV2R0IZUO4PGX5WnfLzP0gezMserDWNdgXGpQmvCKzVgE1iD28p1JhpmrkQUbQo3mVvg4lNsNZnd4'
    b'fUXyrBonL7I0WbVkbB0HqRuJeKLWiVgKlbsyXd8KLyos2j1KdLT0rUhIEdaQOFYVjEVGgqWYBtgJGU/czmmQM9et1dThGBE6nwav'
    b'ALX9igM0krQo2746pRgTvDnblnLOrQge8poY1DC83aNJ9LmNHnSmnZygZZRr3w9j+kBD6f4phGEb+7W6J/N9TG+kri2xuri5Ilm/'
    b'yvUxuV/n3VJuFyfezru+TtzRrEBhf5FmpneHjWbzF6Mo21yiTZdmwQ+XzfzKBR9Txv3WD2uLoJ/bozy4gk4/rMBSO0v7/TmstoVr'
    b'Ba9pFCxeS9UsSzMXTKaTdE12lO0WvawsGzHFIW7zwYgAdGMB2LCJR4DAcfZuJy/WMLkD3Vs5J8uqMzKynJ1IfS5oZOBbkMszk8uX'
    b'3TVGJ8wIeh2RxADXZBDxjrFXfgExxzxQlyNkS5C/iwBAeTfKIXalgbm9md5IfkdnabSlyqLDk2WRUBy229GwyFtVuosiKc6CCnh7'
    b'91eoGfZwpArhnsTOVMnMQpu80l7CJak+kittIdAsRyT/KTPI7GyBujNEO5AJqovyiFOFv5TsNEEQ4CWZrrlCoOIGQ4VvouordoBx'
    b'FYJ0tnWnCkvQILMiNssGB7fsNRrG1Rbv/u3t/e1dumr18J7UZBUa/9UEH5p/U4UbB2ugQUNw7ytLONOKwDodBIZZquUUxFBolba3'
    b'gJ+6uHI7iyQ3Q7Pnw1Am2Pv/dwdjvXInijhvrCzbre9Vz7jC7BSVRkQLm8SdamiFHm7vzElfd2IJdSF3qroGULSjcUcdcaZcAW2f'
    b'vIu9COLK921g1EF257ImQfa2apxRvR97x63wD/m+Csg0pOOOYUUzMqZAhpaYXS5H7kRFGPcrqKnWdYgLGg2GxWaD+qS7ZJgC+Gh3'
    b'7w/P8DYabJTx9a/3b+9Qdo+dOwhwdz4wswOVYJgXbCCP6vmakBq2G6+OMhqMaYdZ61JLEbDkUc5nJ3+qY/IjdNAOaeUlV05LQq9Z'
    b'6oMpYqLSidcUHrD9Rv0il5gwcGm79E6IMQ2eYwRNDIeq11GMd0L8s2/LuCuBimCPuuvGiKPF9/4TvvvFKr9eys3nHlqwqCF4eq26'
    b'fQFOXj2lS2N1PjCxg2JYkdeoXcWVVbr0Nq3dGrRrGVERITy7QCYwKUcrVdoVD8sOJri2TxC27Hho2SPdjrJTgiigClkJO+A24Rfp'
    b'D/7Eq3YGjBlJFCFEs8sBSnMeD6ak3RibHRDVsgd/8LYj1q6LjsqW6SBdi05BB0Ha7YI8ty47uLLZOqQQuWqu0DgL6mjjcMkxzTSj'
    b'oC2jgqaNi8D33aJWU9r5VYrQvt5B6UPnxZUmVHukCW1bnLWDjoMLy0zcwJTnG8btPcM81XkecTrKWRgzqCHVGVRerNIQPBAyhbAx'
    b'u1k6OC3sTMfsFNjYNiffpeoKY5ML3RCbOaVuzT6J8Vum5nKwctPQDAK4TaZpUknZb6FJFWG7UcZrozqr0FPGyoLKPASSlgoBxX4L'
    b'yhM07UUwdSs75JCANaB5/FTiAs4cEtNZ1L8RszlTzZstbTXfT8NOg6sd+0JhqO0LxxkNO0vU0HFE486BTEsygf2mIyLmbN7dssWD'
    b'mcRXASwPmExgI78PNvUrZ/dhRHKpH4MQoGxDcUCGrqmKiVlkADIBwcybccZhNtQF+vJcXU/HvWGHxIyTVTy4CRKjL3HXIMGMgHfS'
    b'dtiPxE0v/3La+NlFTJUYhBvxYDQ4k4XU1dt0c2vOe2OrPAaKNtEjRb/Ayh6OCtjuKhw+iPMcupcLSoG48nVRAhYJQybm4vqudCm7'
    b'zVESowAORLeowbzxjauTr3fEkZtYOUaktN+dXEYc41zaAX0+ZcxpupARMZNe1DzFyNMUN4fqOw08c6M3Ghj5Keduim+s/cDHXixu'
    b'iFXq3mqWjobO/WjiYDuRQZsrXfeIk3YRd0NX7rpN+qjVSqc7OV9IMO0YUUTRV0K5QY3N4wIBMt2CVAPqNgIdvConauuyH+0F2tGI'
    b'dKPCvhI44cFXjQwnE0ZedWYczAvP04LMCSwh3t5FZibZJA8rKJrJ5fKudRYmeDUEB232ikH/DD1vwy3tUTArXd4EogXm+0GDGCn9'
    b'blj0mvAT6AD/wu7CmnBD1YQbWBNuYI0Z9ObW8C9jxU3o3wUqhg2E/x71ZqPGj2AHQRVDSnWwNi+C59GQnPtk068EMAS90b09Q84n'
    b'VnTknYKExJzdacSpFDIsYQzxhze9xP0va/7lu+a8etOCHLIrTw8o83ZdwY+xh4Pk/sHIm8PVuVnpoJIT0zvGRp8vo6u3NHzUvUul'
    b'40fc2KTvZIa0WalULFJFaFnNy5eMAakrhGo6HClmp+qAMwXieJVtXjaymdVuFG44jSpGlfymwWwoi9TUpC5aYsxBJAQuxSugOVfr'
    b'rlyE3kwEnMCSKWa0h4P/VSlzGwYEkvKSwhVxSARMAIQR0m1VSzd1OAqtKk5EWRlUm7GiM5ERMUWdmKhaGoV9T898U0vATrM2jMY6'
    b'Q1dtG8zYa6pyM5NRItBohxkZj3a8jjLbEZemdFCV+0qOq+qpH69FIkzjnjw5HYiTJnA1zpw8+47h6WLRhZNLS26ndMxYSiRjv5+7'
    b'po+690ZtXrVSk53SUtVTM2tA3NzQis8n1+MOpXKI00hjPPM68WuY4iE6ZFNCtu9H3UI11ytjtFWXOS9KofVWmvajMAlsc7eGXsUR'
    b'U+ipsVnclcKHosd5C0QlmlmSErrW8I5TgYCjvExHU/wuom94dfIv/yyic5Ty9OLR5OHtvd1P6CWuh7fHN7/QN7mVEb9ohKrcCduZ'
    b'gRzZI4Y5aCz1hJy1J+iEyvRaqASVHT86oNP0LLqgD2MQkmHd7W5GOc3e3GOGTEcLEorLyYecrPiHmr6trOUZhZF8pncSpQi4oTgj'
    b'EGeEk2SvjKgdynQCmSqAZYx5UAyLbTUj1F7hnZxFFaCknR1rqZw/UVV7icCoVZ4ne1TaX3VjvXYvtSq3U9nkGHjo4tII4QmGHL0H'
    b'JWf2qg6keZ3MfiuCc50x1WJLbigraCavGjoXna1oh3xqQAOpi850EVIVl7J2lfNlnfecBI/WX0Y10MC2LV9nmoWufxIqdaGG4UvU'
    b'YZVT2R5lQAq09UB34H1tkb4aApNieHEavKN5D0Ub6WmivcLXvg58FUmfOw4oK15kwBiRLkS5wdcXXEnIDzEuE7l0KgY0x3TL3JS5'
    b'RKYjTpa9vu0JqicijaUaiI765Rr7MiZn5EwBPcKMhOqD2cVkoKlXjeuiiOrkpfdlAjeznbGmgXdyq+5D0MN/FKanrpr00AdfpCap'
    b'/fze3pcPOalWMPKifBnUO3mBJAz8qU0bTmTwis7xJrk5s3B4LqWjHWgYDhtqEiI/hkEZyNCKZjYVrhRN2BBFVgNXwhfoNJKxFYJr'
    b'HMu3QeBLil3R3KaUMXfnWjrfDNFHKEiqYk3dHnmDdST8Y1zcJ6/XhlEGMsD+5YNPPG/88d3J/W/ohjvm9zDFaR0CmAO2pzcdaqWR'
    b'EB3R2LqeT/fnp6y3uHY/O7m37avXXbyKyRICzKyLSL05mGs1ClOGooQlZi81onPya7z512AxZGwUMTjIzcBNAYDdo0SD9XBgrWRO'
    b'V/R7cG/czOBzLatLfWkRUhLoyOdC9h/QTKkHw+pNyrTQDehGmbEDDiJizbl05DSrok/Ntgx0i0rVpXecdo1Oq2p1sYh1+sVRMiee'
    b'6aGFpe81+kY7rK5YERfFufTjXB4SPQigqfeIDrsKpB1RnKE8lIvWwJogXmqCsFEUcbM1tipIo1azZhDkpChc1PTghyztV9sOppFE'
    b'VXd7kWgc9qPv1G/dkrHlUd4BdltEbU3ycaMIrmDcew1fnlGzJpasq2fr5jzTK870yGX0KpLuYKiLKRoFkrfoPirfdbLuPonDiFmD'
    b'RxmMNzEvlsGhB9yX6sU5GC2b0pVYQgQDWUjoitSBvzZ532UDPbq1Q6awVcmzNDKIRNdkj01NLzLOYHgpPPvCGttBdZo3PqRD6M1Z'
    b'to6NdR4PRn0KGRgJ8p4hEa0jW/Ueg3j60rm3aJDATjU7X5301ZWpSIclQAmzUkREBFhLx9K54CUSPjVoTpVnkyJ9D/APrqwAn12e'
    b'89sRXp5W92hLLhReSguso3fea4uU1b4oD2rRaWVvsKKiFFEqPcH1GJ1t8er3eOcm5dbwPVNMxPjNNXoe4P6f6M+1HTfNhlEvPxAr'
    b'WOVytIkvLVmuqrg+Vqt+IA2D4eqRNONAXL2Qol7uzTF0bZyY89MoQgq4ldabKHVD7JdHsh9FqZvSvwwsn0V5mQN6kfZvH9DzNQbz'
    b'eF5cbDDycuTc1QFW5lPODE8ZT1joB5eZM4Uq/kFV1sTq0r20smhwCTCB0Qpjv4aPvVW9G9uj0xV8W54MW0wsnXo7AeeGkX2CbRZh'
    b'thqJqHLVTYWKGynqAZqDEDGyW+XjgV7kjOaYLHIIenNA/j8OgIvTLpBsCESnm4V+q2bQw8976XrDP0qe0wEv6rqnHMYYzEMHjMIj'
    b'MdhRn7xz02AT7Y8IJ3zeaiXxY6Dawc6wOIEWHSqv3rzp5MTVlXVtO2iH0sF4Dsu8/c3R/gO4oELDlccq0tVVuvsYlA5WD9Edr2qX'
    b'VWVyviRTqtSmaqY0U6mdUURS52E0Volbjdkax8fNxM+Xbj17QNLPoVMVlK/KmSnN2w4JuuZyReDPCvsJaLJjrnz356C+bZzw0Bhh'
    b'6b68naYzfVn0bHVbFds/fL/Zk+Qj0zJy3zHS9pJoCGPPDr3N29aeeshEmC3lrtGaVOwmTXnrPIyu8of999hkPcyit6DNxyUNWaVe'
    b'UTDPiYnnsIdlU5zUtWNQ186a8eqkMV7NHsTspTySCSkydUyYY8c8etscCAeGHz7cw9F8fkh0MAwTym0C9VOA2yHeFvVGSRH3CZqy'
    b'49AaBdeqfTn3wiTFt368NImah9PKiYp58gFC+wqydfet6hamVjmv/HIf7y+9KEe+y6pccbDgsDxPyb5W+hJTshCUbPoSb+DBRl9P'
    b's8v5MGxbgRohqZQMkad1+kUJToxQXq50gIts07sifAp876iNl5q8IEI/wDyoAJexSYWian4qKjSSLdFK2ExD14kds/9Bj3feeVb2'
    b'MyjyR+iA0M1zEQrf+t5WDef3/1BLAwQUAAAACAAAACFcvbYAeJlkAAD4ZAAAFAAAAGFzc2V0cy9zZW91bHRlY2gucG5nTLhlVFvR'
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
    b'/z9vCxZX3nPkkwAAAABJRU5ErkJgglBLAwQUAAAACAAAACFciM32cBUKAACUIAAADgAAAGV2YWx1YXRpb24uY3NznVpbb+s4Dn4f'
    b'YP6DMUWBdifu+H4LzmD2dwzOg2zJiba+BLbTywb570tKlm3JTtrZlx5bkUSKIj9+pM8DeyPVmQy8bez2jXVvnL1bl5p0B95kjuVY'
    b'bnT6uP76ywt7s/sjqyrrkrcdZV3mnj6svq04tR681E8Dtpc/2B2h/NxnrnP62OekeD107bmhWcUbRjr7gD+zZnhyPYeyw+7BddzQ'
    b'i3YPTuqUbm6F/iM8E9d12fO+aKu2yx5YWYZluUf9yqp9z46cUtaMWhXtse0G60J5f6rIZ1ZW7GNPKn5obD6wus8KkMa6/X/O/cDL'
    b'T5gPr82Q9SdSMDtnwztjzf5ATkJjy0O1cQ/7vYMx/LM/EUp5c8jcACYUFalPT2iWnffivr3vfFjxvDzpg1O4vucoe+TtMLS1Zq/A'
    b'd4NA1//oWZcSVLN7/l+WjUISEOK+RCFI8UD281VfkI9LSlLz6jN7I92Tbddt0z7vxfg744fjkEWOs6/YAEaw8dB4EvvFCUJWayrY'
    b'vClbw46GITbMiobz4WjiuucDuDCmri+Pi4AmV1MS6NL8jn+sy2hgu2LlMDqOtJ0cmC0HfuaHZLUVvueEWpdRYlkWTsrG04EEVvXz'
    b'wQ4dp3v8Y8M5YGRgsFd1rps+q3lTk48nLwIVdi9xWHbP1jjmiIuAgXHXmgzFcSf2B69su5o0BYPI4Y39zulwzJzJbbY9ZrkPBNXs'
    b'PhggpJoDBYKOn3pmkcFKHq0ghPiIoiBIYzffDR1pwIQdzLMi5/F5v749yjtWYHxn8pSa3KO/OsLR33DEWDhi4KMj+ujuGM32UfoX'
    b'/PDP/K1j/bkapttitAwgvJW5QBbgjrO/GdA56RnKF74nFUTbomUxQkfnvxUUMMAJ/Nuca9bxIhtIfq4AmOC9N47l6fr2Q9c2h7V1'
    b'ghCkhy8ByE+cSf5ojDDcMkbCahUdRZwncPqBfcCmR0IB3xB3PYh964EESVyWvqFIvlu8CGSuSH9cK+ahWfDOUENDLce5LnecLiNN'
    b'WFR6120B45zIjd2ELubY54YPS/luOIc/8XO/iMYTsA+4U95oc+HODMNHk3Ei6rNw/w5oYOcdI6/ZK2Mnm1TVuJ8YBJs1KmnZQ3vK'
    b'yHlolT+JAc+DLKbPL/mhICcMDE0Zb6F4lCcFNV17FIwn7qdMmQifFYs1t0UPxeOpkyk1RnvBlMzdLzFDz6HelHsrdmANAFzFe9B0'
    b'+KxY1rQQAipTT9Ezx80dnOvYiZHhydvN4AbI9izUjRDMEx3MF0bJy4IyR9eq4l+n33Hr5WGviy3y6f4E5IsLVPDgsaKMvw7eUSfa'
    b'LsgAb4Rj5VVbvO6l2HS+jnRONLPBJWr2x443r5k6KORwHaRXbMYJBZspQuKUJfiCwOk4ZkEZWmH4KFM3Brm2zQMpElIG4kdekwPT'
    b'fw2TomShQmze93qiELco8qahjR0kQhsv8f0gtjCbqWcfn/0ydKJUew7nlKQltBuJWFKYDdZDVKTD1VQY0gTd8o5/TGh+n6CN3jGS'
    b'qWQKDCmmbilbpHgMDeUOcmjlElN44pWr4MFnXVA8uYh2+sIvQtfwnVDnuw9O7gaeZ6iRn2HbRrtGEcejDBMA/IVySD41WhUVIU3N'
    b'MNWB1A835f+NYWSfALx7Rn8M3Zn91PzOC/0koHMAlpihNBwMVWScKow3GVqu4zyqA8DaigBtydTDXt4UKNGeh6zkH4x+O6aFkGGk'
    b'W+KZTqQR7T6ScszDLwnSAA/znUipwtUydF99L9CgAygtjryiSn/Pe7wupoDrWhj2UHYMvABKJveSnrFIEnGRL2/BVdg5MwBdNO6r'
    b'uITySolQBn82LD7dh8NISUxN+5pgdXZzQ2flHKHKHp7IXsEUU+SD90bE3g9OFCPLpyXdUowiAhux29UQAIkXplO6HifMqU+esft9'
    b'6P7814RHmNQXe7gUatBcsSRMdRXJWWUcQtUqGNT3D7QJUDoy4AW9H2GK4HWYjkWJdINBziqNRRtSCRHOWyZjMRa8V2OlrJUMT1Ng'
    b'UBSEpgoTO4hl6zJqEd2vw4fW6nCeVksE6YusM2KSOsZb6ODbcrYYed5NSWGVUrcrd6kmN31WGU+AyQKUopImjM5u/zclA7FHE/0o'
    b'SdWzfwNu1D8tbfPlFoySOBHR2B18u+SS3E7osh6cYUZyCMX4ZXn4dty5Yyn3V82ganua2Y3rOfiTRYDciOHxWDE2GJ4va1mmm2yp'
    b's4COdY0WiBotAaWEiOuXItCfbktBOFkL8YQQcfIIhSyOTj7GoweJPOI2cGu47Y98eAOUFSanj0YcXIymBEa1RC/ThEasbMXTRUfI'
    b'FaiathYMXvXDWAWVNaP2K/v8PgG+Eb9JkUAyXwPKhqwsyxkQNIb1mASv334byW08k9vYoCM0gsLODM401YnU/53JDdgLv53apdjR'
    b'RcaXRXLHwgoLqEUuF2hlrN7K5m7yaFKAvdZoMkjklxn/XgZzw2RiBGmeFsU9RoANktsl7cIIbc9F56ZjUL7xNzaVxSH1mC/Tbug5'
    b'qifpIiyl2IfA+vv5D+B/Wna56V2jyC9ybAE5lmgrRFkC1LtamawGoK8mfWkBGS3aagpNPSG5jUxxej5QZs3TXCdaa0bjXxdbfcGw'
    b'FoD2ksbKZt+5p/2i06Bghdtd+y7s8cqbuRGZUKiXEyOGhf3E/HsVZSrb4yRJfEbdRD050TM44odqFfGmZ4MlCRyQgJQAbVhL49+V'
    b'FsZA9rGxOD7dkxYhoBBDmvBbvW2vWTRwbhrDvLrd9rQp7ddsAEz5QdkgZvyc5NKw8O6Y4Us5/Jty0ghOqEjnkVUnrQcVzs0FI5C8'
    b'CCrx6EZ/BdAjp47WvIpHHxMi+nMNQiDfFOeuhwWnlov0IjEPErlitPMSWn2r+X2vKSRqz2iqjlWPdinjT8rfNvh2slSeDssOeRjc'
    b'rnFoMLUh5Uo6f5Xa4hyua9AtOZxErqIiNxr207edaFRUddpQeaQoKuOvRCbRTHOMTwwCa66L9v73vz1Iq1vam0Yn+oF0w16uskUD'
    b'Q1Ef1dIH3VGCnJK5f9jusp2r/yiVAX/PpLGn/uyNWb7RRdXmeYvd/giUr2Avz9I9eqZat1pNzq3YkZ/Otu4DsAXv49dfrMkYGxcy'
    b'qX7RFAoFF7A2GldrKne92XfSmkrj8SMRKqnRZVqF61aXCdLtVpdpJX+jqbQoz77bW0pXIGTQ3m2xW70klQDCMiqLvdFZigOiTL24'
    b'/glucebpRwHTh/7nXLLAlmbwGktw2rhCrMYlq5bgfMO3ekDJ43U5R1HCjVJCETWzPFhzEL2vo9RYfMHc2mLE1Q0fXiCuAkW8wGVD'
    b'fYYvKXAOGLipknU9wAE9F1BQ1K2gmE1ry18YWFaimvbZazd99LiQhtfifwxkmDjPXQl80nrxgt5ipGc2FAUW9suvf0GtUnakBleZ'
    b'J17Krq0vLVLA4TPDBuXQTq/uFSP7f1BLAwQUAAAACAAAACFcUmM8XqQOAABgKgAADQAAAGV2YWx1YXRpb24uanOlWl9v3MYRfy/Q'
    b'77Ah4ILMUbQUIy9SaCFx7CSAIwd20BfhUPDIPYk1j7ySPMmqI0B1lcCJHThuo1oGJNcGbMQtDFSJHdtB0j7ko/RRx/sOndn/5FGO'
    b'gBpBdNyd2Zmdf/ubJW3bIf5pcvXXvyLEGhWUFGUeh6W1gANhlhYlCYOSrmR5TAvik2UcJ2TZ6mXlquUSa7Lz+PDHXXL43Vb1fM/q'
    b'unK+pFdKNv/pl9UXDydfvBx/c3OaKh4EKxTJqv1n43+9rL7ZaiUbxEWBVON/Ph7f/ooApSRBiq6hbESLMI+HZQxPoO5VvkJESxqW'
    b'NJoHQTceVvf3yPj59fHfP6/2t+WvvZ/GD2D4m3uTezdJdX3XEsJRdDtj9bfbk79cl4yf/bX6Yc9kDJIgHxSaUZDf+UosAbv89/jp'
    b's/Gjn8j42kuTM6dhkCRNkaR6eFtYZrIDgz9sV3uPJcsQeOICNg1ctQ1Vu9erlw+QAVYC+WyV+rr1lfpzKPj+zvhga3xru7q7Rap7'
    b'Tya7SFLt75LqwcHk7teTW58fvrivdhqGozwINxjjdvXdM1OWsKgQggybzF39URqilwhN6ICmpV0GKy4Ji8JFT5Yw4kjvcc/GJR2A'
    b'R6MsHCG9F+YUAvOs5nYWOHncJzas4zAOL0yColgKBhR4YdSk4WLIa75PRmlE+3FKI8GF0XtGzPtSoQXpnnKUp4yOjWzWtjOkeQi0'
    b'ENb2WpCMqNqFYFsaDXo09+LiXJzCEpJokdhzs7PkdcKfvTI7F1+hkT3nkA6xTlgEjPvfra+tFonFaDAI8viP1M6z9aJhtZU8Gw1Z'
    b'JmDCzs+6BLeGf1nq4Q+M8PnZTbG7fpYz0wAvLEeyPqmtyk0HQ16Zj8pVY7wmEQQiTYH7wh9r8IOXDNwIqw0O/NJzvBDgJMt16Uv8'
    b'x7ewzP50Ox01s8l/bJrbBS9CouN+L/R+D788Zs7C5ms4Xk6jUUhtG2zmpo5/Gv52UnfWqbv2Kid35XKbLVYf0KAY5bB0OXT7Q1dQ'
    b'uitZFjV90E8xboVmM6QcLtRm596laYah/Qa4vxyCv/vsf2lDKblvXcxAtKpP/dRVJQf0UUUEFjwphbtyCaNcsHlbiHVclv9SpUWp'
    b'0kk1NE+WgiW1js58vgLbPWwRVsJV5Z7FhCMc1mLNMFvN8vI8ZKBdZmWQKHsWwyQuzwc9mjSMukqDiOa+rB4Wf7Zci67N8NVUEHGG'
    b'Mi4TatC/AbTw3+HB3WofityNvcmdXVm4FCtj8oLhkKaRrXh7jJUpChaDJfYasuK0n2lRQ1OrGZxT5PgwtXwxDFImwdi8S6anLX6k'
    b'EKvDjTYjjOZ0uErKTU1WUKYXRPBDnABWR3AyRmJbHaOKiamTfLsdy7EcqT23udSf2crFHTXSiZO15VBQhqsfBSlNRIJKtzd8PUQS'
    b'bc+CMna+EbZGw/woME5XDGefEgaTKOPwAM+1B+h5faBrqHJrm83u7I6v7S42fYuV6v24LHyus4dlrSN+s8kaOZSIUVJqVaJ4jSvO'
    b'JyxtK3ycjoUyz9IVY6szKTtALNeQ3hIdQF7AyQcQzTrZFgk9TsP0VUuqrbUvyFWcGcG5xRJnT0cC3yu9MkyCNEDn+GotKXrRAHkE'
    b'gdyXL+GZVAf/4flnQhKro9h5SCKSUO4R3Oglq2M6AUkRT0mU9NizpPT540vH8VlYqbrzpNreI4dPvx/fuivWFDgGo+Xw6XZ17WCy'
    b'cx+hG6nufFbt3/Ssmj2CNIWkYeZoFgNmqhgMa9isbsx+vALni2bkzyJ7AftcjrL1VIUPn50KHxgOg6HIFkyAhpnNvEd4J3Z5+N3B'
    b'4dOfmu5FxxctkczGlSbsySto+XYJrURvBBjHAngSzKzGUURRD0AOtJFUCV0BvfXao4Qvzcf1LjU4WQ6Twk2wNnYRpOgmxYAkQG4n'
    b'FFLWn12I3xI4Avi6C3Gn0wJdUHWtQ6x3R+Cv1QFOE5fghMdPFaZHY6qQzsAHzbcpf4iNw5GnRSYo0wA/ODvlU6FXlBlqudOnQ8LP'
    b'Da1U4/gyzNGpJzMR7pCSUQs5t9kWbmy7LmeShKxmSwJRkF1eQVydFy5fqHFgMF59XnBLDSh2pojka32oREP6NFPdI+8b+ZTuGGGY'
    b'4yR9gFa7D3kzZrScHD8hjWx/GKtCTjgjuyQ205+DoXNzXIDARZxocneHETV71UEW0URu6GpUzluQd7jotd3xk2eWm/fnrfG9vfGX'
    b'Dye3nozvX+fVz3IHyXDe+vD8R5Ybpum8dWZpyeKYCmN9kPXihH7IjPWegOJWmI1SSFFFFGaDIeRkkaUfgg6MYjXIWddfby3AS8W5'
    b'LL84Su18lKqUwTU01MamYsj/9tlf6c1RyrsEDxLxbBCu2jZ7dGN958BAEHQUspuQywLOh0U7Pm+XULgHpo+W466zoHOIJgUFme1k'
    b'ImAbsXUEbte6JjRdKVcVlpJhWG/ykqx8n6EauwFVmB11QpdBLxE1G3l01UOytiLJshYDlh9xT7dJLarHj+5DYSbNuIXo9MjhwZ+g'
    b'2/58fHOLNerPd/Bkmz0xfr412T4g0F2eqO59Or5xfXzjodcCmHyuE2+rP8bd2Y4XpwXNy4vZul1nWF818C1eBFlKZ1gap70izIbU'
    b'h9BLrAUmQBYDmDTquSznPL1d4/6G1fXlZatpAMQe/Jg6WT+4Weq1mAazUD5qHk5odbvGQSA6hdXm3pwFCAxzQ5IBho9EbJCobE9m'
    b'cR7wmmKZ+zTqLpdfQOWhLedscCXGY5bPH/+ENc1cxuFlZlZrFsjexP9hYFhgBL7qkb0Ichqa6o0zPmfB9DBkcv24qIXWO1m0AeEk'
    b'8pFNHZlkF4EBLwlccpluuASAKs2DMsuxNYd2NE7xoZGCZeTjtQIP3TM0SWyAszkeN77iP2mwy1Yv8qKgDMCsHl1DuT6IrAW9QFJt'
    b'WB7IReqqPOHER/SORn/FNHPaTnClbQcwfMfQuNMGvks4cC636MbGoQXoBXkd2+gmFymOH0+wkFeUGxAs63EEuWIbmi2y3bwOMTU/'
    b'C73iCWuBLy6sAKyONrcYFJZyGWV7vWUn5cdYS+2CpgU7kHi3ctE4lQTohig7olcEq0MqDII0bOLP5m2Cth4KnRH4RTHVG9+pNlPe'
    b'KTw4OPz2GRbjN7GH4eURO4jD77+yph2OLRuMIZiZgdCDEcQd956Qavv+5M/77NJXVNi68sV6DI1hq/pRXEB7saEUl6QNb+cZO6UY'
    b'JGQVpp2s5YQC5b4df/FI7IqMD/5R3dhvGHctput4mQpSCh8KOscaYKYXL8f3didfc/wkj0q+4OQ2QLWuNwiGtr2Muc+hvuOfbhTr'
    b'nt41KFlmJvhdID2v3MCiLaZwQCf5u9w4Rp5DcHtBFJ1dg/XOx0VJUzjhrTCB2me5NgqvIyfGWmykoVgKytqmrpHKijL6QSFR9XpN'
    b'dKIRYVuHxaOQzSrbsqdf8GMbTc2JYGa8+cImlvsR2mM0faO0BD3uOA4j1fmL0X19l3kPK2DBMPj2+NGuXKbmwRSQ7rEdiMS/5D8G'
    b'b4/vPYY5p+Ax4yfoQ3Ro3YHcfMfwngbMah0NKrAgTWk9pYc+WcHYCjD3/NO9Nv8ByOWdzSUYT1fsabP40yIcp3EsG7uexrAmxm1G'
    b'gwlPDIjLf6oKj0+vCr62q1f2fuzmFhY7fd9Tbcs7n59fGLc4+CZQ3OTs1utQG7zl6hwP3mL0vQrf4vzRAJfHrshS3bXqLsgoaC6J'
    b'04heqTdE7TCUEb51apHfJUMmzqDoeYU/8EkWPgOmmWrCI7+wMF+Tojbdo/Bb3S49gG51QwowV4dJaRRHWA/8ZamHfB+8DpsAbHbx'
    b'vVO/u3R26dKFix40XmCZOCmxffNPw5GDl94Qvuqg5yO/+U3uxYMhRFFemxRjjquGuq6WKt4vG2J/+8GlDy4sHS1Wogo+4CiU0eWL'
    b'dqc7l8uwOPaPhSuPb3EjJc0w3WBgTUM2kMcNs6jfk4NHVYzrRkPLA0nsrRwIbLnCKnMfnWRGtsvbeL/ZzBv3VWVu1A+sCAlTr2PN'
    b'WB3sjBn+WmjKCqDmrVFfETC/cAtMcYAE9Sa2uXWsHDMA2Xksx+ynwRr3bS7JUatgdcdSb5ugqfbSUNyuYTb4+p5lWena/eSTozc2'
    b'1QDi5TtS1kTo3GIK4+ORtQ493rEkBLQ6bLgj9rVokZ9fkBrYA1OY93HtjaaCjWhPLsNElboP5UUBmth8OsP1rlm/la2Le4ASMjsG'
    b'i812W6ok/hPkRuB8BCPHCB7JqOPBDI4WQqUzUGUpXcITCzsSZ3oP4taGx7on7wY7/JHfBjYFYIcpJLnq1q/O79Yug47i7QdJQd/G'
    b'q0XJz+8Zf+Fuif878pzoui0HhBGqEVqv3uuyw8EXx4XLvyjgFuGl3lwF2jDtB8b4yvOlyWtUDbaBGhrTWmajEqq0WJ/pw1vYeSDH'
    b'QtCfsxbt9i8jOLn6HuKUM8++g3Dmpz60aOpmfMPhcwUMCgPltX9HUAZxYkJxPsDzbZUmQ1UKxMx0erLPMjbEexeGh8l470cyfvrs'
    b'8OVBs4eLjPebUWJ25+ZJo2ADngBGyEydML0km74MMKoXm59SOSrNNwd6OGpeWfFAgi1E6oqfrdh8S2DCYtUiNXUtVrP1MwxyNpor'
    b'CAx1Lc0ZzE7y/8LIsvXzGzId8zKO1UF+B+K/prRcEMBWTBjjvF2YGp+C3LpZbI2gCPAb6xmMlyc0d2U36TK9XCbMZaq4YgF1p4bc'
    b'La/bc1gN4M5V/KDHnb5HMT432Gx+bJEVpa++vFqhpfjs6p2ND9gZDPnHXufMZGs0RyfpDxz6xH4N2R3RPNWi/mr9tf+m3/iWqX7N'
    b'AWmXtDTHbLyB+NkbpLZOmk8oav4oLX309wjuq2+g1PUKqqLutfQ3LbgZUfzbvmxxuRrNpiUZXoCF/Hcy6OqD1EYren8Y0XzjEkM8'
    b'UBcsT1SjZcAhadf4MgNpcwphFtIzq3ESge9tpp3pGCnCIa9a23I8XN3HI1dHlYbUZ5X7/as8xPBt1KbD4vt/UEsDBBQAAAAIAAAA'
    b'IVzu7h/NYQoAAJIfAAAIAAAAZmxvdy5jc3OVWdlu6zgSfc9XEB0ESADLI5HajQEG6M8Y9AMlkbYmsmRIcpY2/O9TRYoStTj39kui'
    b'cC3WcupU5fncFKJyZNV8kltRdpeKf6dZ1eTvh8+y6E+p57ovh7ypmjZ9FoX0ZX6QTd07kp/L6jst65Noy/7+9GwdtJeVc+G1qMjt'
    b'0nRlXzZ12oqK9+WHOJRdg18wpL/EofkQLe5LT2VRiPpw5u2xrFP3kDVtIdrUu3wRWFoW5JmGzPejYcJpeVFeu9QLLl+HjOfvx7a5'
    b'1kWKw7xyjvhb1P2rqKry0gnCe+JHL8T3X3bPnuv5lBN317e87i68hYWEJS9vux92x7ibwW438hLqLXf7sLsqa8HbabfnuYU4wo7M'
    b'zT24DzeHbub5JFDfkVt4EUElvx0uvCjK+pjmFT9fXr3o8rWje/rxuWP+5euNDMOBGo4CGPcpjqvnzyx0f0IL5Pyyw9+VOIq66NR3'
    b'WV+uvfpqrr357MpC6Omz6Ln6yJtWOMqik1fISnwdeFUea6fsxblLc3igaNemh4vJ7X/Xri/lN5wEi+o+BS3lwslE/ynAxEd+Ac8C'
    b'uY2tiUusZ3v7GJ5H4RO0svSg7QtPlNxGxxm0IakMpNT+2pV/C6PZUF0RoAopwzvUik9RHk99GlL3UIkeXuagzGgQZ+/6gTgf0LjO'
    b'SS/z9kyrGXVGbsONPM+yPLdu9MBEi32Bnv7gbcnhd309QwTlac+zawWuA393GwJ4IMB0YZpmQoKN8GKt3z/+sEPgOQpzIdkQw+gg'
    b'w/UqVJovpzvxAiIO9R5DeD0HYZYX+TKwMPa1Up1WbYe1WgjlM7+y8tIemcf9Il7bAxxht4/R5N7KHEGwMoetDC0HzNRpxbveyU9l'
    b'VYzmSJI8K0KDZMnLak/KJZw80+IcBIfX980lBa8ZTqL+pFBvjj35tUUw+BPvPzQocP+d7kN9MaDC5URuw079eMpUQKsw9/wHDo+b'
    b'a1Bq075bkMozQMUrAGhZd6IHNVuIbaTD7xFfP8quzCoBN5QYuY74AFG7tG7q+R0Q+VlZiSn0pxVKX0eVLWRZwTfo6dq+IhDpBQph'
    b'Ogtiui2JUZ+I733fnOHD3HNsy+KAPxx+7RunbT7BCWW7NKC+g9wqIeHZ99ld2k9da6Ely1Y+QijSpkBY2EdoCc9DQ5zB8Ppmd8C9'
    b'TlRygL1DL756Rw2nKMciyOkapYwIQ1Zzbbex8sgI5RygXC4iEn0QXKyDBYMRVbCYNDymEFhHIJTI8HuKRHzTIKS/wAJt5G2p0xM6'
    b'0e7BpGzya+cM3gUPnN61TIeJzoYepZxFRWG+fP/tAGfhajvb+yyK49DMOI2U6OfUYJCyLphUv3mFUN/nrIH0pS04BJtOniEiP4vR'
    b'xvNYXE1jzlOKmbsofAHM2VnQWC13eTBazX5LyAIvThbmBA7wm8SFxi+EUmAMlFPXp6A4z2OUkpACcbCMqKCAIKxHCOvcjyEHemw3'
    b'An3ih4Hkrpgpqfs4GkWF3gge+DlDQ71n8GNbx8Pjo1j4IjNvHAYZDYPI+6fP9ALGmFQ8LaOReqZ9+38L3nPlhziQN2fxb1n/Zcm0'
    b'+3nt5a8t+aXM3UQu5A8Tv/D5P5UfbBPRHOSPvJj6lvxl41Q8E9OlwhWR9NdJkSIaJSopBr+RFIEiMKAonyfwSjUowG8/IeGYWIH3'
    b'XIGlDiTJUdiJKGs8l4skLviM3F9LyAR1o07b/dnUyNe73Ti0ltmbErlKZY+keSTKPPcaBYUy2mJx8UQUk1FBP7KqmQrZlgqDNc3z'
    b'tMjXugSJFdgGrkuQs/zLIx3ANmSFtpRG2iTK4jw42E9TFHB+lWv0gBTOcZo2M69iSIY8pni/l7hKiyow4WWvauUIWtbIOsP+DSYv'
    b'ALzoQcmASINJV/3GZAPs8azTDtZgrw6WI/jj7ZdI95A94Gs2iekjxuJAuPxGYO2eQz+CXEiDWb0V+gr6Fng6oESbobkeEKLHDGpJ'
    b'lQaUvEB2FVvkQV8QJeP5+LnG+F+UUIcljR6GcblTlK3I1a3gYdezrp2QgK4L6d/DKAZVLMMqFhII82Ndk+ZeQAvCqKlJOQnVeEFD'
    b'n5JYlcwhFb6pVa2U4yDRcBXVeOZBxKRM8p0eUxmH0iKWOWc7J1aDVGWmJAldKVm4GwYDtVQWuQxZYav9H3mUu1D+yIvWPrvOmnSP'
    b'QmDOBlhBcaCYi6Xc6VkHwpg4+0hNK2ljeKoMh2l/2JooNYAOZZgxszU05zL1SjePRZFE81euK5FHj2RLFzOvnOzvlGd+FCsvAJDP'
    b'YiGDgOALZtG0VxhqnaCglo38sXt/cKYJUvswP0bfcd2ExGz4epuqoXiCC9NjeBAAhlRB1SjDR3Uj26wbQ0yRS0qO18qWq3D6obGR'
    b'cSD6sFeFmt1dAeZkMtHP5bt98UaaCX/I1KN8mU439otVcmB7TzV/VHdES6bOWtw6S3aRq+sVq+zHZE2eoyzzpPSXusHieH390DgJ'
    b'MeWuOAlzxzo/4rHgYnlk3zb1cePQBEm3Kn9XNGc6kicZYMMMjrszryYalbGcFcnKRxLlIughWKJud3DQ3FMZgVkSM/aDMlwtVnz5'
    b'Ybd0VlMwpkyGDwyUk26nmKFJZ6pDJYXd9/SZ6/sjx0h4nlPdREP3tEUH4HoUKJMWNrtL28oB6115tQnCRgFlrXZqPcDr+jIHgNCl'
    b'MR2bJlbPxFeF5zJJzhpN/rytAtQ88+MhL/CvsnvMY+MkEVlwf/rPu/gG5zuLjqDP9K3gZ/C+toGf6Ivvwil4dxqKSvdO+mZrwgGT'
    b'3uG0swDYe720Qoq2c1pRXHNRAHwpF6kbR8+IOhdvN4VuuhFEbrwG3FSrJjGCfdwRXRuTspZljeE7LnQAEkGtmt6p7zd7cuQDwwLz'
    b'99sk5tS5iFyMKsLrgrye+dcwmiCQaDnnPSmK/nRfl8/UaiFSs2TdXRnw8j4vdKxuqDdMqgLAnojHM9dz7jCHFHzeknrYATRiAx+0'
    b'ukOGDyb74MVS1qiWyFVqeSLk0X8zhvaKpxI6EgLPW/myeuTGGaotPnjt0Pkata2byBtvHvqs85lVpP7QCZ238Ah50ADdWjZ3DeZG'
    b'YyPJ9EPNStM3BDUuu4Y/tRU1YmhS42seGISTowGK5K+IqMQB1umrFqO+b6vJqJuBh6H/Z3qLChl0t1HbWA2YZjhSmwe9RwXRhnGP'
    b'o3pANyXVKPCFC3LvsVdpRBzlwsvVpWO309weTwpc/V/mUfNwxll+KhuQUKT4Y2A2izUYqei/GNcbBYlxdKaJq93+RAjr85PdSXTt'
    b'Zqj5r5D1sO2+DNmAGWbBDFuoh2z1MeDuRdSstwxAtLx6AijdrKN2Dt9MoUNrcItK+HO7k1WXYy6ogTtrtW4wbMWh3SXwKAYI+pSK'
    b'jkAFhx0aE6vehJMZddrWnGE4Y04wwo4cBZ0nmfGMZFiCqfk2H37aAFoWIn28baLsSMRUQMcWvZkavAYyb2sJVtkjXKtaO92YIyyf'
    b'M3pS0DcpAJDvrrkH0JuizIH2N70YTTuUsFOhIFkecrs/hvXJ8t+AwQFAsXAyYATv6bsQFwig6v70f1BLAwQUAAAACAAAACFc3JRn'
    b'lokRAAA8KgAABwAAAGZsb3cuanOlOtuO48aV7/mKMmeckBLJJilRtx5OwzYcx8C0HdhGHlYQMpRUlOimSIWk1N1pC3A242DiCzI2'
    b'4GQWaHvHgL0JFrvIrO04E8D7kv2TfRxp/mHPqSreJLknyc6lSVadc+rc6lyqWpYV4twkF98jRFoklCRp7I9S6fB7MDCKwiQlyXLy'
    b'yuvEIdI0Tee9g4PT01P9tKFH8eTAMgzjAOYBPIOOFukomtEEEPowSEhfSueSSqT1N3fX//pr8vjLtzffXEoDFSa8sDSx/uOjfE4g'
    b'egxx89sPn3x0l2zuf/74y/9ef/U1x03D8tyDjze//AV58v49eJMGgD4oOJoE5/Mp8nPByEqb9y4fP7wj9aRj0yINt0u6xCAm/Ic3'
    b'HGotW0GTWMdmizSm9tKWVIF3eWfzl/t//fPmVx+sf8PwG8RsB7YGcPC3o5nGsWmT5rS5bMKUZUzNdo778cfrB19kOPma8LdDDFzU'
    b'tJHQsQ2zU2vW0LowZ83axJ5aOY37fxDrmoDb1O2f2K5FLCCEpJrEWHZ1223iGxLWmpxyd9md2ZppThszrQHc5fRiJNVEEZpad9oB'
    b'mbvHbSA8NY0MZJKBTJtBA+QDMU2QVetMGxnIUAjV+hkDaGmNtEXYM4MA83MqVmAT+5YFk9kUOABMgdDW1Gwis/ayMTNIZ5kje3Nh'
    b'qOYtWKQ7NTs/50I1Ac5amvkioeDDClADba070yzSZpaBDwmgVugS3iIcpX4UEhrIqTtRyShIVLJ0gwVVhINwr/FTOgOfGUejxYyG'
    b'qT6KqZvSFwOKX4iqHDJo3yMy0FAYgj4K3CR5xZ1RQIXRAoStQJ5xSLgIAgGc0rP0hShMgSCAMwiOENN0EYcMCAdWZb5ht70oWHfT'
    b'NE7+Dq5feV1me1klBfteFMsctX+iLgck8sirwzfpKNUBIfZpIvNVBMsJTZ+Db3+4SKl8opLX4T2cyEtFeTrnPqwjn9DzKsdzfwQM'
    b'c6kkDCXqxdKnp89HZz0JPduCrdiUVM8Pgp4URiGVVAhR0QntSaNFHAOXL0RBFEuqxIe1U3+cTqWeqTftfCzwQzpy0ZXiaBGOpcrE'
    b'm5Eflmbc2He1qT8eUxhN4wVdCdmAU92dz2k4lgW7cxdWUi/GPR5i+iDcgLz1log4+mQFaslUAtiZRrjgcTgGweWQh18xuIShY6Cq'
    b'J34oh6RGuqbetrqkTkxTb1i2AkPNTqNr6Xa7kdNeEo1jeUEE9lzCqqsi/oWLWbHQK4vZkMZyqKfRD/0zOpYtbrrcShPQwzyRmRFU'
    b'D7xnEdNkldmMuTLMOI4j+TN3QqVsJrd9vy+hNTYPfrH55a/J5r/urO/cg+/XIGz3IaCo0vqdv1RmXmIzQ8T58j8rM89LgwHX/ark'
    b'MUM/xGge0lMQei4XjkyEJ3voxRnrBX8iG6B8jqezJxpLevzVnyBrPH74kXQoIH1PfgZX0aduIjNA8H82AP7PB9T+QMnA2cwkm1H0'
    b'+SKZyp4euEMaKGX+hYaei2P3XPfiaCYjqkrkfgghI9f2QHFu8pHKsB7QcJJO69Ljh5dSMYruK0vkr38mksJ5quw6cNc5QKSJHKpk'
    b'Fg39gKrEDyFHw8bNlLPL2AVfrBeuVPmnqg8cXRTK4WSU3OKy7Nd1WzkIlVqjZRTkjxo9y24PDrccJJ82u3avY9iggIKA1TEym+8K'
    b'4/ngvFdKwo08grBAY3ASDnbUNzuGajaMQa9vG/DWzNYQLJWVJCjnhPUZOJncP1PPoe7gFi6UkcUwOqKJ088lFVxgYAImMlLkCOqW'
    b'a67ddr0RePe1rtmxPA/f3GbLow18a3fbQxgb9NlKA9JDFLtDu56B063WaEQxSl3rNEeuZ+ObbdDOiOYoGQ8Y2QOaEgxxjnGIjxtm'
    b'gz3rdSUTIOP1TT8FjTkyRCXZtBp1BKs16oxkzewqGpinZkHmcGSc0lrKQeswp4HrAB2IqVnO2/KUYrlsQdcp3KCnmYdVAEbJ6ffP'
    b'6mmtgZpnb131vO7W5Ean3qlxhhWY4cbuG4O6fKblH0pNbxiAY1mqGDMHGiCbHRhsVfGqUINBwcwK6gQoiv9h9oFhIK63mQC4OvDU'
    b'MDLm2axsmfXmPnEYt802aqChFOwhwUbdtAVKGaMCZLYrgmzZm7u7k/EqnHx+ps7PMfxAzpDnZ0pdIlKdvZ8ryuEWibEjHUt1Tgi1'
    b'KJEXsk89CfwRlU0li06SUnEL5pOO01LE1uEh8/YNTKiE1VCO5AWa64E0kyA6lXCx6xfjlUR44sYvtr3yEZ73HcmWSDR3R3567ki6'
    b'ZUsHN2+X1t6z3BWUc0LXLzKOj/ROu4ca0c1WHTyshhuG7Sm+VcCYbVNRdtgqUYDKpAdJfbXF2t+uFlH3SATHb7E47UimYezVUu6m'
    b'0rWxPbIhtvQg3nje0OtKO1yaesfOx8ZuMnUxIzgSlBuk29bZ3HkAdDVtTAP3vHf9AnWhoRKY/PWGUrOVVXIIAH5MWdTulZkIo3jm'
    b'Blhu0SWEcirtqoEwPTxrgSaMfZHDc3SzWddbTaZ706wV6q9bpgJB2jE173AH75T6kyn4fH9Sg5jSqE3gr8eeHjw9GBzsIrmp4575'
    b'Cd8R+W6J6XgB/i0ni5k6Z9kR3upigb4/qM37iDVQjfK22Xa/kR+PAkpGZ2gnN5UNdJvRufgy8SvGD+ZuLbtedbV6x4IY17YQDKvj'
    b'vY6rd7bUm8WB7HkFR2c5N+eck+5VC5kmrPQUAg29uUPiqUimbtsZ1jXa9uBPRSaRwm/fmAgg1iTcvH4hROMRSFJWNw4mN29npUU+'
    b'vKfGoME4rwOqdcWpIwoKKHN6sOMMdZqNWDACtcthCRq6BKfS2LAt3MMtHNL0NIpPILqKFHlUGtX4kFSGxB0Kxbaa9Ua3sTe6fnG6'
    b'gh/T1W11DqUgjZf0uWQOu+41F0TJ2qXv7mhEHF8kqbOn9BOM2SBp087LQKH1LV9BF0X39DH61U4LRy4mOs2WUptWnbpZ53NmB125'
    b'7Mn+sw2IWF1jCKUPRqyh62LsqgZlHocbEIfNGidkNzH2ontUDEzQFrofhjT+0RvHt7BDBqGhq8oLSlH1oXaUuhhtZqOeC0VAtcMF'
    b'ejueE8VDueovif9z6oCflNUNUH7q7G94NdPsEPbDarTw/z7rqYUbMVpSZk6swmZufAJZQiq6exz1oQD0b3Rbhz6UflsNEVQyNdY8'
    b'/vjlg2ZHhW5m4vjPdjD6qmAq+DxCMepWjz3sbN+xlepOkUWPuUEYrVGUyK5SixX0z3wUm1o+GuzCyrhSq2fpDWUvVmW+4gY4obd7'
    b'esNmpi93XExBheGdrSiR58lrXavrjcfb+VBvYyBhkrLwsRc7B4Y4lQczDFymVVqgM+oatFqclCMmhtdWCbzt0hZk6BJ4o4vgyESu'
    b'cM00wF2s1nOmaRL8z48CtVabaJ3OsWk0ScPemmx34F9Z8OEQN1ZpoVYepJmU1QBt8I2tMeGAaSsPzcMxNCReYQCxUZgFdrYKFHVD'
    b'CqEPqohb2Car4IwLKBy3wm3szh0K22TsL2EnYOkTxRgFSTKf0phW5/iYVIlt2EAzqGTuhgUJja0sqQUDFSwvdhmbVfrZaLZC9p0d'
    b'CiEwnmJIKpdFT+eKWlob/h1IYgS0H06qsHXx5oVZzcAFysjzswCxJqcClVTACW/e+3zz4JJUz9gzOqjGjAqLUSqnXBxOIcTuSSNq'
    b'6g0KiQE2IPtIVHamkVvp4IC8CFXcOZnHEXgBJfCR0jOgytIRSEPAg0hKseGII6iZUpWc0DkEpJCkU/D6RfiDhFA8+nRFCB3TWC+Z'
    b'4syRMeuYVt2vddutAxYRZu6ZbKqcJXEqopkVC6agpxNHQLDeJmHZq49R5QxIKiq+NZpaUrOayqCCjPvLYRREW+SqwwFDl/0j6RYe'
    b'NEtK3WXN0XA70XxH6q+caWLlQGxL+seyNmj9x5CeEMNfUkJH04gmxI0piTwvYZ04lD4JHoKhjqFuCFN/5AYkGrLFxtyymdH0InfQ'
    b'ZLqTOuLo1Gkfws+bkEPgoWlKNX+ITnJbX5mybcOoy64GDwjhpgYUarphtIUBunUcsPRWXR5q3RKEbStKccKWNZyiu/z7rUKYcOVs'
    b'xfukfblgEQfyNRZPQMPxYqZUkg2wd8TrDpCrjdxC6WJYbaUHJfqetg/hYaZn6qZVSk+80UHlsn6Pc7dfPFYKSb1KonUxQw5Xt65f'
    b'ML1DywEdOI7ln+ZgdaVIW7mrVclMrX0lVPkMdurnJvcCNz2ucsyjBHBxtN3k5HXhkNeBkM3zBAI9abMzxpV7/cGV9RuYcUy95OYN'
    b'7Ibc+KXYHft4ieKPHakkpUTOTJaxzizIxhI551/nFj5u3kjSaE7wh8ZaEeDApe0xS2F8jm8nTOwskZcA7S4AmjuA5jaYSZu0w9J2'
    b'lVMY4AIU3ohvK3Kr2+lAZPiRaf1Tpper3FE30FJQoYD7rKARAKusbj+1Th3H7qk8Ss+qyTaOotTJL44mNBW3Rs+fvzyWJZYpNQ/P'
    b'YvKLL/kZxMEz9GeAmg7BPDsSLodCfpMAk6VsCwko8FP+GoWv8ivjlQNUyph+OF+Am4kbCWS4PMvTpXORznuG6oX4A99SeFsJFSxC'
    b'HTSG9yJR/KI7msryOfNPjto/P5IRBILwGH2VX1R6kN971XF2B5nC+ACq5zILMzcdTenYKRbiyaiaTEIasELC8yeLmPJago1mmmQf'
    b'1as1Hv3ZPpLUrRuXI2nzydfrPz7a/P5t4OvJOx9s3v38ybuPJDytW//7H9YfPNp8cp9sPn1n/eCLx199Sx4//JfNJ2+TzXuXT34H'
    b'4w8un3x0FyH4bTkUCw8Bqpq+RqLuApbhlRU9vHZy51XAKQPDO2WsQvjqGeEnn9xb/9udKvyMpu5WPYZDUskh6uwuQ3Ar1YWO+a1H'
    b'RquoZ6Yq4lfWmEAxM62Wbmwow2YfGT7v9rmnCeuJdk/dN8X6w8pqflBdisNjjRptzUSLlE+J/XOVyXcszqyZ3Yz18u9Hn4mrK+Uw'
    b'uoqehCXhP/8Hefzo4fqzT9Ar1u+/vfns4ZOPLzNVV/1AiJ1vHLzb5NUfr1jVMajdDwY7dyGY0nYVUuRhCBscVUFQPfXTgDp8ZOv2'
    b'BBLHlqsk57NhhNsG5zIL5tfKW9XCntLfjzJ9iLs5cenqBtuAocakFOV5cdYEHItlkQV+PwfoUEmDOcUMlgTlGyyS/05MWZ2chV39'
    b'DRkrYME023Tcb0BqMtTT8zmkczF7ONTHbuqC1fHi91SEUeckv5e8wiECsdUk0Xb0TwZsi4n4QNZffQ2+UjHbCTokhsHSmexQGDBr'
    b'QMTv40h1OetrwryvmStihc8/zOPU1wJjc/nt+jPoX37/6ZNP3894yHhDImz7H5bW3SPamCaj2BfhSnCWC7D6fzjXtmv9DHJv1u2x'
    b'jrJwFVSkcggA5a6wWGQR+inuxodFd4bClH3qapdVgXQZcTyGDixMb/lJSqE6kqVR4I9OIGeAY+WZ9UhnMkS5iw63HLQSEv1A3WnP'
    b'RXeuRtVGOVkMmZaTrU4ceo6kGvj98A3mKN8R2CDiv/bS8+g3p344hl322kuNn/7k5ddffvWVI0jEURpBTaWzYvWtt8yWgbnuf373'
    b'NPgpO5AHBKuj9EpL8Rv/Inqip0EBs/eiXZSfmaB7zCqpQrjtbh968GxBEX1ZiBWhV6rmkSHs46oWcQSUiI/8907KLTlWHaItzwuQ'
    b'Ks2ATgBryzhiMDOP+Nwrl1SpGdZf3ckOGDYP7m3u3peULWd1R+nCDbaPI3bBzvxkmzjZ3L3c3Lkk//urj3LFlCUXbFYqpmzXuHM1'
    b't4/KXLn0u1mifiA3oe/+/vfJ7nHLHNxRABWRrbIAcj/nrC9pPPZHqRZGKd0RoVqsrL/4loW5D+8JPYgYt7l/FxzvyW/vbt790/q9'
    b'u+v3PtfJdvTMeeOUfnMHlriz/ubtKiVeZ63v3Sso5bpb7eoJ1ZkdYkPdrsd0Hrgj+sLUD8YxDWUGnN+HFPvqh5BbnAuAGNO4h70D'
    b'lNcrBX/v5v8AUEsDBBQAAAAIAAAAIVyXKiT8NQoAAMEfAAAKAAAAaW5kZXguaHRtbJVZ3W7byBW+D5B3YLm3S8uJ0WILyCy2N/25'
    b'WmwfYDEixyJjimSHlBzdqak28MZZrOPYiOPKqQI4u+tF0Cqxk6hAgAJ9lFyKo3fomT9ySP1ZN7Y4nDnnzJnvfOecYf1XbuSk3Rgb'
    b'XtoK7Ft19s8IUNjcNncjkw1g5Nq3DKPewikyHA+RBKfbZjvdsb4wixchauFts+PjvTgiqWk4UZjiECbu+W7qbbu44zvY4g+f+6Gf'
    b'+iiwEgcFePvOjJTUwy1sOVEQEU3QZ5u/3vzijpyd+mmA7S//ZNDzJ/Tskg4H9OXI2Jo+7hn/+2DQB6/p+4FBn48n1z0je7+f/fM7'
    b'g57u0/HLek0sZUICP9w1CA62zSTtBjjxMAbLPYJ31MiGkyS/62wTzDZmrly0E0R7ckkHE9d30tVrYuQTq4ViuS7xmyEKVi+Dd3hN'
    b'63AHBW2U+lG45kIEFnUTf11vEK4LjnjNdTHBCZz4IksTh/hxarh4BxMjIc626aIU1WBJEpGNe2x6ilFry7TrNTF32bKOnzA1ayzz'
    b'Q/iJQwevsygmkdt20lyV2tBNTMzdv4Y+jsR7JSCuslDh8J4OwxWLNEits63yjm64qIDTWqrieK35JfAtWFivCVKsNyK3KykS1jsB'
    b'ShIAtJ9iNiLQ6vod/YUfhpjwN/AOqTd7EXFbiOyqCPgsxfchHBDxkRWgBguTuVQ3fb4PdvmtptxrAtScQCRE7SDFjrcRh02QEgB5'
    b'0v6Ano0nVx+nJ88n4xHdH2aPe+z3u0OQkKQkCpszdFpv2ExNvdZgmxdz6jUkrQ9RvrMWgn2hTtni7H2f9s/BxuPs8lpumW+6tEeG'
    b'cIs5GGi/2LTTJoSTfoya2LSn335PH11MH42N7Jefs+/HuRG6PL/F5uoCxYhNz6+zf4/pT71lqwskl0Rowzbtv8kevTKmP3w3GfXm'
    b'ClG4LonIB+3J2xGcgDE9uQbHMAG3ZyQwWi+t5gNwxsrV4GYrbgcJlp7yfNfFITiPtNm8mm+r5HcwoM9GxXHVYKX82WinaRQaLO1v'
    b'm+LBNHwXWKMdBAByjEMrjZrNAJRItX9t+zi11FyumUVKgtkqxMyx6bBP316L4wbI8Kk8BGoQAypoMIFfDC5K8A6BlF+ECrMiiJBr'
    b'JRCCbXAkiaBEMNWTXKTPsOnBxfTZqSGcm736KPL9a3p6kT06NujFE/ri2+xgPzu42JCmaLog8naTGDmwU+FJ6aJySLOjsNiQDwGV'
    b'HzuTVY/VHF6nAIDtr/+wZXz9xzpIDVnYsH/05AUdDLMfXxv0bARFCC9QAJVPBwDJUXZ8Wa/Fdt27w01ikLd4kTIP+N4dO9+FsoIv'
    b'a0UuLEONwkvaiB6XVZkG8AHgOt/XIoBwUDKZYCImOxFpodDBVTAIHMpQERSgg+GmCgjmSWsB0uBAh68mo6O8pisr0BxUoI4/JZjn'
    b'YO4wODDXZ0+Fx9gZAuAqDpMAA0acvLk2aH84/ft5gQI+iQv0W3E7xcTa8XHg8mgH2+h/YOXbUzj77O0J6A/AAn02zyt8FH5wWWXJ'
    b'Nn1/zMI5G13Sg3NdQBIHfrpqeQ6NQJk1AyldJK+h+BkEN5LMGdYqyZ9hW02+KLZWyl/IT2K+1cBJOp+ZJAmxs5qeXPJW4N1gcjU0'
    b'vvxqBiQrtDBD97zuMgb0UBJHcTuGOg3amaipkpdEETgep17kWvItRMWQDk+MyYePkzejGXsYU3D9KLYKE8IoxVUWlEwlyUXiXEJ7'
    b'DtC1aLV4PlVb4kwDInAlcQtaKMWwOZdv4NChzqxEiwhOyHNSzvTxIeyanp8a0/PD7Me+WSEwZaqqkpyIYEsO6qSkV1LSOaLMEkTs'
    b'3bWFwuyqL22H4L/LGFpEu8f6Upszra5fQ7TiTZwS35FnAAHD870BiJ4+GehoFvPk7l3MqsMGdhvdXAKUlbzVZftYBPYSW1X3KeVA'
    b'xwGteL2habVCnjZ5aZYDZ1ZtGTgKMUs06lhxoSP3A+HfotIDFfc5aNQbnTj4W3XA+VsV9uJtAV8+aeYsUOK7WOkjKNxV2rRJZaP5'
    b'pGTPTx1P7bhJonZcpfEBp/HhYHq0D/8O6T5UDR/G2YvT6XG/yuvLUxXfsxftQWqaCfqY8NJtQWIcnmSjXvZD/1PvKX3xenrap4Of'
    b'ZxPkjXSzbc9o576Yp1/mTnUZIrZP9wd00J+vf+ZktOBXewTwdZpqJA4ioGU2/vvo/ra5aWwaW5ubxm9/ow4FGpUlR8IYYq57jMnV'
    b'SzgdDt9OUwU0KNzF3QUBrZmqOUQBrwoddvVkijiys4dH9Pyx8enhkZE9+Bf8VDEj/vqixD64AJvlxVIpqIqI4DSmHVGFXLn/Ga9w'
    b'hT1+Ev1B9hKkXo2NkmPMhaFS47GygEqqKWFZhhDl1o2yA6tphidQfNHBR2Yu5Fnwg6zEylV0hVqEEsYEAepG7XQBufshFEZJKRBv'
    b'wP2Tq3cst+bWSe63KxDrF90B5ODswSkUVsesaaD/6NGf/kafvZZ1Hp86Op789zi7gnZtTM+ONwqozR6FbiFqxQGW+SMiSZW5ZF1X'
    b'oqPpSX/aH5VqMSFlxw+WVollmZLbOJXNEea7KwVJyin6ML6yAAWBko90rUYKTFTiJbtw7HimuJnLJ0WsBIBikpgzianyWMoMkKaw'
    b'g5J0IVAUqB1EXFOHOUOPGBS49jus44igmsbVo+KpNW8OWtAopiIO9JacCbDcKBXt90x7pXqUoljLxXt3haOZAJajeUYH3C7MdE3U'
    b'borrgHwdACQQmmWBkHpA+V4UuBa/UhI1wgKCVCyoWlvJgXqOyPmP3/9o9jKCM/WLoXVUiKKQtZ70ordIRb6TZWqWhiIk3dQThw0s'
    b'saWIW3wYmLztQR8ODt9SOUVFbl4uQbxrAUFwB6Oggvv5fYiQLS8lgNKv9aAogC/0cSuX10UVqi91uIt5vbi9uhm16xdcc6m8IjTq'
    b'YKIuR0t3ErxyTEThjRJs4Q4Yz24LtB0l7RajkjIRsuJd9Ee509Q8bWW5Y4C60vGsRsRPec2sMXrOkq8A/OdG9uRQRi1vVzhG9SZC'
    b'aOItmb0qGRTzWyieQ22lUyut4h4TvF9cTYhna15dK0g/++Uye3kuE8msvhIx8m8RVoNEe0l+Gz07j9shHTYnZ+n5hU+dm11KilFT'
    b'UIAWU3wlEHPl8pieX0MrrwqgSqb59PCwiKWqrHDm6jyDoIeSbpGso0LWiuPk8vOuaEmuggcRAatDVN0OLwxQvWgt+u7iUlkZrVTc'
    b'ntXB7pBvLL/4UmXJu+eKglvaZuthJD+KwIHJW01Ifbyggoezy+nJaTa8yC6vjT+jDvoLn8vffhzkRVUugwnciSC6iMwSS75asLud'
    b'ed9EVC5BYjPd1IONuNFeyKqZ/Mtkc+sbfB96Xb+Fw3Qj7hafeQw1d86s/K75Ky7WYMA6u4YimF3kfnr4lF2212tyB7fqNXbPDf/F'
    b'9Y/q0LULIQ2lQX5xwN7nn7rUPTBzOFvCpPKPTsBK7Hv97Vv/B1BLAwQUAAAACAAAACFcX4dftJkEAABWCgAADAAAAGluZmVyZW5j'
    b'ZS5qc6VWS2/bRhC++1eMdQhIm5FfPVlRgh6SHoqmRhL0IhgFLa4sxhQp7C4jqY4Aw1CLNHYBo4gStZBbB0iLtvBBSNRUB/cPifR/'
    b'6OyDFCkbQYACjr2cncc3M9/MZmUJtjq8Hvjxq5O4N4TocBy9G0eHE3jw2QbEvQsp/OuP6IdJfNqD+KdJ9P4AotOL+HQcTY6jX8+j'
    b'388hfvUdfsP0n0l0fBC9HkJ89Oby5feX/WF09KYISysLRi30q9wNfDB2vWDH9kzYXwAohIwA49St8kJpAQWpGnlie6HNySNKiOEH'
    b'DmEWCBFhyhLAIxyaAXOlehlWS1JaCygYpVKiBFANfMZBeEAl6aiSWG2XtI5bAxmj6BF/l9ehXC7DmgmU8JD60qiymiqvrADb84hN'
    b'/fh0ANO3o/isHx0OovNx9PwFRO9708nosn8GUf8Y4l++jc5+E5WreYHNN9ZlcU7/RU1RGe0xk8UXNq8XazQIfcdQ6VZ0+G0TbqkE'
    b'KmvbcEed1rdhU502NL7ugviXreQu4VuUNG1qi0+jgdpeUh5VnCZeY2zVmCI2/uuHd+8//PJBUVzQoEoYCyirSEsp+5x0dDhRuUUh'
    b'MoHXadACn7TgLqUBNQoJbQYQn/XitwPBlOm7XvxsMB0dSM48/zs6eiYKUTCVO11x4bB0JZGa63kKvgXUbn2VY0M+k+tSzgD+lFK7'
    b'U3SZ/GtkfD19OvOckGERySD8FkV8LZzR60rW659MR0M9OdPRj2IuLvu9+OcXl/0/57LtpohmQVnQIKrzUL6tGC8R+KHnwY0bsHg/'
    b'bOwQiuDvub7Lta5pfgBRBguWfXiGY4k/gH2AaHAiSCtIPHltiBgmAo5fjuP+BXwcYPKE0M484rJG/CFY0/EBBo1O5op1LS+6WXbM'
    b'YjfspqFCW/DYFOH3MxOdL146zlJcym0HGnpiO8guizOrPM7thkUhNLPslGTIaCk/rt8MOUNPQr9YDTwNEU8W7EmAKfgKCnGO7yjd'
    b'BnFc22eVvW0zG1jeyaWVRs8txtm9pYOn5lpdSYuUOGGVGAbqtRMoDJahDUsJWFLD6Jb62nHtxFPXvDqJWAEHV/b/HkalJ0pJHNS8'
    b'fsCzqozbvmNTx/0mNSCOqjGm5cq0sivUaMNN1a8Gsf2Ki0t0RX2zqu0RIdD+xWvCqgElszWh9t2e6zuSz4WG1yzM+CwM1IZGIFlc'
    b'SQPkSyS00AFpyxdKH2+Bcu3ZHUKTPaMvl5dnIZKspR46yFpVpHbKv0Q1CDn2G3WlVrFF3N061yzUH/OjMjPmAbc9tE2sUtKEDQta'
    b'KW3CBhKnhcTRD5RgjQonaINDYZYyrjUPs11RVViGNVnXa2qBz5vCsqnsGnbbWLWUzMx472bOaS9UCZKLrv4rezv3wK4hGfDXshKS'
    b'dtO4qVNaRV4k/Afi4X9S9uf8KNTYY8J4vlAcBzNTqNy8ijsrxxbTglVBypw/zYirq29fhregZrveJqinwFCQbieYcNESVg88x+ym'
    b'kzt72u/hyOjJKeUuttRMqzUoTqWFrmnwTpMENWhhy3B7yzHAypGa6xOngG1S9o/qLsNeKS2s239QSwMEFAAAAAgAAAAhXIlZqN2c'
    b'CwAAFigAAAgAAABsaW5lLmNzc61a25KjOBJ9r69g29ER5VnjQdyMcezEROxnTPSDAKnMNAYH4LoM4X/fTAmBELjs2pmHrrYFykzl'
    b'9WTKq3NdZZe0zavSLvKSdU+WZdtFabPshcUrN/Q83zuIlTM9szpeOQkhJJNLefkzXjHOA87lQlPxNl7RMAnSSK68VFUWr8KMhSyQ'
    b'KwmFBc4TP8oOwC2tiqqOX2n9rEiuD2eaZXn5YidV21anmLjn96fr0xbJ1XnWZXlzLuhHjF8O+Mdu2QlWWmYDtcupbOJTXp7o+7Oz'
    b'cbdhwOu11S+4TnB+32wjXDu80HPsHJKqzuBg5PxuNVWRZ9YgC+pg3T+3a5rll0bIcqheWc2L6i0+5lnGSila09IX1gEf+y3P2iNS'
    b'punPl7q6lFmMu2kB4sP/rGyfWVHk54ZZtLVC97vlO983K+KDugMLPzqUBK4rl50dqNy3IvJ9fVhQlmReXdrzpb3FHS1L65E78YKM'
    b'vQBHh1A3AhZ7sGlqRe73Qfex68NBlaZ5wd4P+MfO8poJd4mlqpV6CgaWv6VDTUH2kdFssxX+VLJi/HrMm7aqP8RCN+FLi/wFzgo2'
    b'buIUxGf14c9L0+b8A8wNX8s2bs40ZXbC2jfGSmFXtJPJthvO5oGgLniC5VyfVkYIWEd3M1/zuhOtX/ISFLtohAUqHQfp7Cb/i8Vp'
    b'QU9ncD7wPXdLXt82HnxcH8QLbyx/ObZxuHMOuBEkFd/J1nUPBWvhuDYeD+W2t04QsNMSN0/jRnZgugntwFkg5QtSqKKUnpHUoPak'
    b'qNKfB3lgFYRBTzMOHMciYOlfydbr7Xyqymrz36oE29Nmg9+EQZS/rhKfuoyYIugSgJHaSzMIkJdCFbfMjwaOQB5lT2FJxSx10zTb'
    b'HTR1uKY6XEfnauWdjBlUW699/DgN/MD5rofUapdGnBLNxf7IaEttFB9E+s+3tr6wbz+sCRt9f+gxwhJg8m43R5pBMnEsx9rDSVZh'
    b'wHye7Pcz4nnTXJgifY9fZ/gp5N3136NonIBzGu5mJ4jwBJzv3dCPIsnvRNMj1pape0mdEwf02iudXtrqMIQZz4siLquSHZq2rn4y'
    b'4eh/VvBM8NdXwX/louRHy7ICgcGjrZa9t510Wx/c1kO3tRpaNnbD6pxLJivmsT0PeooxZl9CEsVAyukJd8vBiWS5kA8t3N8rFdIe'
    b'69oaaPOqPsXiE9ak5xCi3ibbACNerOYifw6vWltv31jpJclTSGF/5ax+3robqFubrbchus3ivHnujXSkDdjN+fZjM1kg5oL77cfa'
    b'+lw+G6MZ8hL4vGKW1uytuyGr21xNnx94W8Zug1MgNeEOjFL6mrcfIv/XrMnLrsLc0H7EWxLpuuqXrS0Jm3nITdkLQpvbOrutIinN'
    b'IIMKbkg/ULobKC3n4ZmjvCOj4Pt1DV7tW7vosXSwRBAgyYGW+Um4bTy8ZUGSbSxZv6285HkJiVAZier6cm9YxRusor/umtzgqbUN'
    b'GovBJihpCCgkm7bOT+OxbylfcRFvTyhnrMgBLgFxfzgIlJTjbVVxWjSoq19GQuKhyEIsPtNLw7J/5adzVbe0BDF//8k+eE1PDBgM'
    b'DDvn+2jJw5I3+j444oaEAHTWFiigYM/b3frqRnc37nYYMETfGK2vgXtvYxAJjsh32LhfX/fBvY0738eNjjfdiMlTc8nFnYHcSaY7'
    b'TaVJb+vaqtP8uuK8YW1sR+78ffQmQKcTCbYkuAb6dz+8amZu7sI6lfsFNhuqO1YV1LUqyKoruA82GwuwRnmXLcIJAZngORhAB9FG'
    b'DcX+Zv0ZtAgCE8V5h7cjcBOoh0E9e6vpeSYirLfPMYCn1oZSWWTrOKYcROsUwP32TRVJgorQqjA0aG7gD7IrDWKpA735ExSMFXyp'
    b'CIcj8AkHPWsKXu2CyN+nC4hIsMUiPeGyTS91DWL3EGRFA2gS99eFNwxIsYvYjlPFp989LM5xxo5ke86jtK8moKy6Ku77mehk0BAx'
    b'/pnBSYJ4EvsfCxF7f7IzY9lX8Ck61APeo1G3GlZAbyXhSugouLJ1H0PZ0xZarEGYHtmJxRmtf06cRjZ+C4b2Uj8JmGloOAoGRe8i'
    b'XqjpCrWEugN7NiDEGfAZaGB+qphX6aWxX/MmTwrWQXlBDcau5mMO9NLpoX9i98nHUyrKyyxPKbSIzbT/V62gNAADYCgNoiJHpZZR'
    b'fh+NKpACTgwg8tgSVP60gQicKYE/5CDgxyDaGBLKKa3kAmmr7BbM0Pt5lrKQk68YRRkBY4GYVoqU0PIMCGCN/tJsihaNaMgfH3H4'
    b'AXqmYMZschrX93xfRrm56e8a36AnxgeANGj9MZGAJiyBTNHrE7SbAs6ZJhP5yj2q8pQT2lnKKedLp9P2TetNnyUm7Y47tQqZnVCC'
    b'Iexi0vbHop45TwMaqlP6rhuQvXFK+cojlBdOyjlz0nTppAMFwNis/dGPROTsB5u3ZY8BdchD9MJF3h46rEk+chLiEW4cwo28nU+V'
    b'U2aM00vRg9JxdvQbanw2QBKrnRHBt7MxrOWAJO3ycoKuMI1bmlwKWuP3vt2AAwPzbhiAyIEOZpKNvw1e3zY7BFiQrB3/XraeD2J2'
    b'ATupyo1qhOqmRbfdVmdRkpTFI7InlOpzP2kX+JxWJ4YAOi/GZgjkFvrBVSu5PRVYJHWmTTMnhatzUjjqndCyzuPQ7B+0RU98cMYe'
    b'Sgzu2ONDMU2YZrxAdU5VzZS/qF1Ky9fZG79l+es/MJH0HwAEQzqYCGA1J1oUi+BDEV4COSNZZ+lYkuow/BIFog9AoQtIztgEQAVf'
    b'UX/vpHRRsteXR8c678oOIULY3jEkSnVU4rig5I/M9wmvLfinyCBOQzrmAT4b6N9pI0Y06Mk5sSbh5x6RQEeMFlqCmYgsd2POH6j9'
    b'Gyk+MkofsoJ8ixi0pFFFkKZHWkKWbHrveRiLKkrJlErSJz/XEdD4/8WlyxPtR0P/VEF3D4R41c2vJqaaRqvtlyNDj/jh2CNpaywe'
    b'ChuFjgGlruYWoeNpJC9GuyonNGs603kHj0M85xqN3uwOx5V3OA7Hq6L+DidZf/U6a2hwlKEfib6anRltn/3NcM0GsbheH8xUOiEs'
    b'gmbs6fGQX7g80qnEPK9Vp9xN4sGZUJQg3YiDO3ccU26jK8hrD/cr1x5GrOlgaWDU1rDhdgbFrCm/uo4zNuliPNJ7T9A7jzkuh745'
    b'yCLGp2Nssg0/GZxPlFy2R6ni5yrL1tYoraKfJHuFiMUD8YpKfsNbHvXDIJpKsY3m41PX8qQQk4tAFSLYZhIZ0VftpS84a2g6q7gl'
    b'nMbYYqg8GkrRrYvhXlb8CLK1H4a5h6gPjcmOuGlPH0FOKqlAaR4vOTG05dzsgVtcVIZ7Qxni4n99HVlM4k8by+QldAXgjK4YzQT7'
    b'vUKpcpsCoQ9tZ+k+20UaU62yqQUD499KuY9jfEG2L3TQ41tokgfiXW4HLadF1VxqJoQs8lPePlJ1TYyqAhufjdhIJ4ftHdnz69Pv'
    b'J5bl9HnMEhFmiXU3/FLi3o8jtF9GkB02M9udz3tb9z8p0Idi1yd1G2jeqIuRGarLciaN4/gC6b1R/NFGgd04spw++HwwOuwSPC13'
    b'EO5WucFCt6AxMDNqTO59RGfE0M+k4DyEP78Ab+V3W6QqE+aDluq2P/TYD0vx5b6Y/GqTq9a+Tp5J1jUEnjteuuo9Z9ibY2jmbmz3'
    b'Zh2MNe+yTLHG7f4Mjy23Gfr0rjd13y/otF3tWL/6vcKgJHHzjmHIu7rTztG9yNH6Ux1hK6RsvC2l07Dq7PC9ELs+wvWK9mkR84wi'
    b'1rOScHIINX9AB1Knqv0bIN6nPFyzUIIupQeSxSAzgMIXAFmiZW9Xi2BjYmqkS91ueLTJ0DOYpxCjREgR+h+8GD2y5L/084H+JYQf'
    b'T0MWOdeMs7oB9WeXlGVgcVFS5dd1N/uRzi/z3xX9ovLZeGeKGG683dRvwadP7tz3Tu5tl28VwzDCu0FM29O7wf8BUEsDBBQAAAAI'
    b'AAAAIVw+o9K1+gMAAG4JAAAMAAAAcGFpci1tYXAuY3NzfVXbjoM2EH3fr0CKIiXtOuK6EKNKlfoZVR8MHoi7gJFtkmxR/r1jLgkh'
    b'aR9CsBmP53LOmUPLhCINmItU305PSAWFIaL5ppssO7KiSAlRojxNe3EMMe7lspKKboAXIa4ugpsT9Vx3mwotK2aEbOj4BrePw3DD'
    b'CRgXTamdngvdVuyHlkrw1D6Igbq1tgTddnWjaeBtnSDBn7dNa6ZK0VDXcZ1je00NXA1hlSgbmkNjQKWFbAzR4h+gXoAGw/ICNmT6'
    b'FblpBQatiG5ZjvfTg+tFUL9EhZ8bWgilDclPouJOP6Z4Zmr3qMn+9u5Yxd6fupdtP1+XAZq0UouhQgpsqc6QnsZoc1blOy9pr86v'
    b'zuhhOKTkRe9/CaL2uk9r0ZDJ2nddzLZm13kjsCapPIMqKnmhJ8E5NGnG8u9Sya7hVGHQrCKl/cfS7aCqRKvBYcaJ3K39fW68CN0c'
    b'A/fTKNZgdgoNnSjZ7tNMKo51NLKlHoaI3RXc2XiZfwzYMj99Lhc5sgwNOwOpaDQY6i6xMsVt32cHwEtw+kJUFW1kA6k2Sn4DmQ4d'
    b'gigd4hp9S9tS8+McfP25NLQbU6MGtIxORwu6YWHiA5++i5qVsDIII54U/txpYZx+uoge4nm7FlrPJwhn+sSUQkgHh8gJ07t5EC7z'
    b'mt7q9sS00A+v3nOW/iG4PZu+pIL1QUhTrmRL8GouLztLD0S/s0nCL4/n+7cultn+n4/Az2Ke3FErO5PLGj7HVask73LzrsdDbwqp'
    b'ajq8WUrviIWVfcwIWqIngDD/imZoWVx2mn7NJEYOCIb/TVeDEjk1LOsqpuxar2Jz+gXON27m+b6bzkJTVHBNB8kgAqVGz8Lxd6eN'
    b'KH5QdXDZmHm7ZC2NMYaWcUtyG4/jeXNQD6GpRAMz9yw01yEJpx87amk52dnX52yxMkuO5p2ylPvDyghaXqfeDPJnlWH5fb5wQMa9'
    b'EFarqBcdom36VsLm+ycJj45hGB+f6DC5Gj0l4drTQ9ZWrvw4ymN3VYaD0ANb4C6OmyzICj4z6dUM6/aClOeyPMq1UKlltax2zHHc'
    b'8TqkY8s9NzayjU2mxlLRnBBlZtll/6XL/vN4cd0UI9OYVCvFAJ4lDD3PY34+z0ru8hwgvaCiwDCNAMO8KNauAv3Toh4XYIvxm1Ed'
    b'/PXMPHqyGr/aK2TeaXIWWmTVig1e4WdhuOoVixkAn2IbYlqjzULe2cR+nHEeJLeP32vA8bGzA2eCdYIDaN8/T8T+uXy3FUsXXy2j'
    b'LNXCBdWilxNi4lD44FB4N3pI0aKjx2emendrHE79Yn568YKX4+j1/2P0oo/97V4BbE0BShMFeDlwUstpmtvlXA8rsv1iVg2IvH38'
    b'C1BLAwQUAAAACAAAACFcfi0NwxYFAADqDQAACwAAAHBhaXItbWFwLmpznVfNbttGEL7nKRZEC5A1Rcl23bg2FCMxjF4SI4h7MQwB'
    b'XpMrcmGKS3BXkgVDQC4F0hS59JyiPQRo0UuLokh97uPE9jt0ZrmkVpQsG/XBpHa++dmZb2aXruuR7hNy+YgQZygZkargoXJ24Xco'
    b'MqmIHMWHR6RLnESpfKfdHo/HwXgzEEXc3uh0Om2QAxrg/WEWKi4yUrAsYoWbCKl8khciGoZK+kSylIWKRfXac3rGUp+I7EhLPB1E'
    b'5TYuaJ6A20iEwwHLVBAWjCp2kDL85ToRHznerlbQ0CBMqZSHdMAw1pzyopUxNRbFuWOjpJqkLJBMvSxEzgo1cZ1WS6MLMZbOLN4g'
    b'ZVmsEuOijClhNOJZLB8WVoVeElklMqH1RUHc0kWKOSGiT06c2+/e3bz9cPv2ilz//tv1uysIzrn54cPNL+/J9cc31z9/T+D19sc3'
    b'ev2nv6//uLr59XWF7VXZrGJXXKVsReAyp1kVOSnRgWIXal9kCgCgqUOrAPXmaJ5DuV2tYNSnVsrOWPSwbAFwSaJg1bErECa0UHca'
    b'PDxyNVshIcjKqnaogyV/qoDbZ0PFXGfE2fiZuMDUdUiHrAOR9b9VOnnBJCtG7KnMga2vKHAd9TORsVVqtOC0lfAoYhnCVTGcwfWe'
    b'OHTLxbfiGLbFsRVdTtZIsOWRdpOM5AsdpK0secRQM+EKdfGxRzYed8gOebw5h8ypSpC5GRuTFzR3TQx111J4jCCXLo9m3LGYeXLO'
    b'Jj5JecZkDwmq7c2QpBQFoHFAw8RFMUaEz7Kwz7lUgRJxnGIysbpskCdUcmw7ME66XchA5NUknFpsqsOEYDJIvwvt6hPu6wQ0uZ6y'
    b'PpIERdqogx50hsgzIVJGM1Q/QXmv9laqXiDRUX2PrG9tQRa3v9wCJwrqemxMHrtgyvPJBAtmaufyhp1y+/fzFHGzttPJmqdPBKGf'
    b'viCfXV5M4V8ZyJTsw7sJc3Mdi/3V1x1L7tvibRRvb6B4ApItoDq+na7yqguGnss6RTGbWSxrh7NBCxwwXy7xAY1ZuYbOSi6agcfV'
    b'DDfgYHu1/xGUWIDjfh9eTJe1ZEiBY3ELjihxzmZZK7vODCI0VksKpoZFph3Yo6luq4qshk1eRViJ4eBiwOG4OmlyDvgE9V9YhVnW'
    b'86xxZiLS4XkLk16zUw96TDQo95a2HWYRUTg3fNKnqWQ9u+uMMUXV8IHnEv6V+LmBW5ZaDFUoBlhtu3vmq24wzcJXy1btNYRLXXGY'
    b'5NPThQjK81iJfK652uudNedzZ7exy0jcPftdh2NRyvPzvmMOizfMVhlDjmWxnTJtuXEkmm1++uv1zcf3erNwCptfdvDgq6E5oyBP'
    b'FVyWCqRePZzMaNLpx3yY+b/mfPrTNmxyaHgG2TH7N9vzdm0aluClw3V5P/D6YmiNNcFXpg26VwnrHqHxgZrk+kg30nnh4qFvwmng'
    b'bKZYY7dBFYNdPIHx9EYO+uQIBFlsulunuLqZet69ZnR+nfkrrDHlrTnk33/I7NrmrGmJ3KsIsmPRw6BnFzeDHi1HNzOK161u+R7f'
    b'FWVTZxkB5zYwj6dRdDACMJ7bLAOOOgMBXwiwwgrHd73uk/rKYPQfZgAoPmINA3dVYNFEH5gn/6f7s3TYjPzhjsOUh+eldvXFsuDY'
    b'ajdtproQm+eiV/vTxChWN2sfrVWfEvApFRQsT2nI9hOeRvCJ5WotDcAuHkNPQDSvvtl8CT0EF7zuZfkdNt19NPXwtvcfUEsDBBQA'
    b'AAAIAAAAIVxge6H/Gw0AACE1AAAQAAAAcHJlc2VudGF0aW9uLmNzc61b226rShJ9j7T/gTnRkWLJeBt8J1I00nzG0XloQ9tmgoEB'
    b'bCdj5d+nqrqBvuE4yTzsxMHd1dXVq1Zdmv24O2VZHVec535T7PcZ965JWpcZe4/SPEtz7u8y/vbMsnSf+2nDj3UU87zh1fO/T3WT'
    b'7t79uIA/86Z9vGdltCzfni8HGO3XJYt5lBeXipXPxzT3DzzdH5poNi3fPh4erdWjaMt3RQVatGL/+OP5kibNIQpmIFVOD0L4vGXx'
    b'674qTnkSoaKs8vcVS1KY9BSfqgp+/6vIimqs/jHyMr5rvKYofy/KNy+YwM/xd2bTTO+LsytU/vuL99O/tTrpvi2apjj+YPNSwA/2'
    b'/xMVNAmdDgoU/IqXnDUAOfnp4+GfR56k7OnI3nyBpNUc0De6TmpAaJrnvLqWBXxOizyqeMaa9Mw/bGj2g9i2LrJTw5/hKKINLE9a'
    b'RdPnHWDWr9P/8igI4LGC9xBdomRJkub7CMDrrQD/6ABp45dsz6ve7cjfBpzL4Ybob8EcV2PVPs2jqTf1cLEYDRY9JrMk5lzVbCY8'
    b'r1t4ewJj5t4VtRX2mS0dym+LKuFVBPvyYPdp4j3O5vPlYqu64WMQBNtwI8f6eJ6nOpr32myXnO3mz8QrrSurui0M3YA+NM2CcA3C'
    b'Gv7W+GSK1ggk4syqlMHv/HTkVRpHDdueMsAV/F1/PPyVsIb5NWjO/eKYNn/3Fs+LnP8jPZZF1cD8j4dJtZ/5oITXI2TcP9tV7Aj8'
    b'JBQC1Z6C1RLwNI5ZFj8F0+mfnu/FGTuWTyE+nk/C82W8AhOORiOnbLFBaQ4xcwbbHC8m8/NhvACAafMuYFw461fv2htOzELzjQOY'
    b'dRmHAc5yTEqP+1b3cNUTKn5WF5GbVBSbql+fU36BLxjC2bu2uBZazFEJUBw5egRgRP+0catIOwT2VkJA6Xg2WYEcROOoQ/eQFi9J'
    b'eo52aVU3fnxIs0R3J3X9Las5ArD3HBziY4SK8MfgPifkjG+Nd5WuoI48FoArQFzdmwOO4MM1QHW4IXrY6MeBK1dFBsKFHXzBgBGe'
    b'IG5jLhnFNQV2y+Nm7PhGKKJ8c+QNOI4vZsiJup7rXk9/mxXxK2qrLLsrigYR3e5liSQP/zB26+youUIMIR+WjZFeuz0iu64Uuwhk'
    b'rAnjCwQYAsPDnyqYQodfgJRxSN4ULgxv0peeyA905ggp714cTW/iSBXrleoGpx+W+dN8V3QGBMN5657d8aA1Hyh5BfnSkeUx9xPe'
    b'sDTzrkNRYu2yOkASkz5J2ZivtcuGGn7V0Q3tozl415bEVy7RMc8yB7lJ356hb8/Rt3VA6dh4PKc1Wu7IwDZvGiG1yFeUTI8QNnxa'
    b'vbMg5RlTXSg6YwaZbXEBqssg2OQ8M3lsQ0BDBgqJySSWZoQl5HRS3nA7U3LMStNnZwbTZgDVhNcU66KI7ch/FISE1nhIlMre9lKv'
    b'OSmGRg2XJshREUqqfb+otu0MES42wpc2U3sOItyrz3tzqTWZAKfNHCtlfM/zpG6tSXuYaacEg868StIYYjXQhdwsYU7LocKbpi1O'
    b'TXlqNHbafMJOZOz347bIrjYi5xOMWhh5R7LicH+peV/FcRsIUOAI0Oi6r9LEB88DzoDyB9Ke0zGvMU2A9PNpOg52kMTKv4JNiIYM'
    b'/xwRkg3KT3PYXa2Qc1OdmgMAqkrGlgL24yI5weNtVVxqLXsBP4oPAEUY78S7AIN5qgCemNUQC7ocuG4gT45JccP3VZWAjtvTXRFz'
    b'ubbTEaJAgGfQ1J6d9lyT4pnIqEH/DMgJRWKGo5/uknBOKUlg4lVY+cXi/S/QvsZ7QhEROYuqvqq0TUF9eKyXsS3PrhREkrQSCkVw'
    b'gK7s6YYYK6pbI8SnL8X1R0qcYUNufItS62k+1oAucC0OYUXoQtq00CVE+1hDlN5h1vFwS5hhF/7aJ3M9m9BjgBQHhmutL3Nq0GCy'
    b'DAEGa0pMxQGKOKdXJJMwdMrzCC0GGYa0sQ2iy2QHZSad7dj5leQxg/ecQ+sjyzJ1pAG/lMHvHG0HByU90/Xt1ZVSzdH1sWTpQp3Y'
    b'2hpDXWj6TSfLE1lHrYashbkuP8MeIEUZSO3avwf2Eh1Y/SSX+asoef73SP0e6rfmyTFmpBV4Kpj5mWUnRg5fQCTCLL8NuW39rOjP'
    b'z4DzAxSHRlo7M0cRt461R0p65jT6uk0v1K3DPJlnJWPX08NVd1UF3yhvo5d+MG9bcfaaFJdcC8obU38RuQk5yMQmyypWw+qcLP4I'
    b'YYF3x9sejsvAg4fhkNCNRbZ5dlMOEIwXTKaLXddytBR2SH6pT0c46HfBY0JWFPz2g+f4VNVFFZVFapSnLjF6HNVkCXXBW6Pw99xV'
    b'trrl7dKsaUlQExh2MmQcAPbeRXBOn4o0kgBdqlYq4uzyUDTF2PWQIqqVxWPCOA5EHTYVFfqbPiJAegJ0E8TNwEviMdqaS57SxEiY'
    b'dTahQRWvT1mjpfjTGzhhJ9gFfDDaYF0BYeolxNcQjFSy1dhUmFwQzu2kb4VWmE3/7PI+ERxdOV/J0srf8sQIMQuSQAnolNJT5TCC'
    b'mWaeR4HLIys1V9cjpIo1mS5o9aZR0kgcUZILYdIMz1o5mgE+G6zB8GgtutQSwAyLuviAEo2I2lcyq2mfjWNrzbVU3TM3XQso7Reg'
    b'cp2kYU7b/bi2FxVanWjUC8p4O69CBUrOk0/yqbaEN+RWCBUqf1SFUQFvbuosU4R24KaNPoY1qOg+pDUkee9qpLXkaSOxwrsqzjtb'
    b'2rpq7tZWdC0xhUbdJsumJZVNWD8vpnpEMjUYGwY/IQObGzBPhQZ5Gm5NdFG9SN0UVVPPBCwEx6QD0UIM0VERWCA6sDznetJjWbmp'
    b'WNxhOxBNnM7K4dTak7SGcB1NndAUDdVBoRRwWF7YpwZBNM6K+lRx3cBZekwbvTKZGgnwbGHV4dYtCtC7uEZxUaL3CSdiagmrKNWw'
    b'YEU9bTyyNL8tKFhPKa1f65Im+PfH8NXPg+c5GvEawBf6HchMO17H7VCHU1U0biBnZ4/dIgc1uIkOs5ErqRLVjvQg+DWOs1cgOjMr'
    b'ku6LyX9OKYesQcQFs9hQdbG7H2rVrAYc2T+4XT2GRvWoLybh0DdkKffV8cLy+mIzh2OIV151wM8X2mo3k1Jj4TvyObW9oa9zV1lt'
    b'GcYoDikdTz4TBlN1i97XgBDTtR4EjYDYWzVWT1+V33Yqze5hl82E67UeGGSfUrYpiV8MlW936xU4f9rYEaeoSQduRNNRYdOlF9a9'
    b'4Wg8PEMEanvKvUdypwafrzdMIM4MjXxlbUYZd3o2p6x+Q5cpCyuwo/qqA1Ka8vHw63axEkWydG8vvHs3lw9qq7EiUU9VNvbvRZvA'
    b'cVxDE1Vjf2EakEh7fl+fCbl0WdRsUNmhuElIcYoVWLD7MWqjRJLeUAl+c38vXlTk2bu4Vf3JZr8g6P/lBvfvuIWjF6XCmtIEY20f'
    b'o77VBLvBz/aaI2vVNgnpM4AVZU4eyxPvqX+5YbOwcxNH78lozoEbzpWeHd3NYMdONCMNWbc7VNYaykVPaKwh+4LzwVWgeB5eCLu8'
    b'1i3thlZbUpnrEuvuiVGW79WQu+CrCM5XIkK6vMGyclCovNDURYt+mP7swLNy7DgfqjP0L7qum7dL9zErxeW2peGsbyBvXBryN8BS'
    b'6pqp7C10noMwDbCjrpiI+DzxX/m7Q2xACi3bG/Y7z6E1pOdsTm7kmykgc2XJVFq93rW/MqD2kdYidU+yYLsku8yon73ucUuv4wz4'
    b'hiLN+QaBxObCDU6FYq2ZUpnWT41CazkkCD9C7lLkCdMKZEVR2cp0rDmnjcpu/uBGZaDQLpv1y5oOAVolJZVfKCRWVPjiHjV8owye'
    b'1AB3blCZVS3IyEWJ2hcj4U/kKreZ97aZzSUpgxEZvnI0+ktR2jseA/WmWl/qNb4m6xAoRxxaebaWFJu5l9IZdLzzYDUJHz5+uTv+'
    b'bRtfGFcSYZdjdKHlm5OJPH40mciu/q4InRG/cG00KFGkpGa1OpCB3JRMhnXhWMkN7kpzBhyldYcvuqCS1Yj0ZbFQkhqFJtqOy+2i'
    b'9ba7D+xIuzm+x5tlQT0z76nF9z7GnlA0ce5ZEbMY8x7pBx5UZkXzXQDLvRtI+GU3wOaheRx6PWZe4w4O7G7S9HC/vGU9VVHHS1EO'
    b'UC2nOqjUTNmG2tTa26WoXun/INwFj7apuKDMynFlo83Ca7WIrpa6+6X2XUy6iFBbJqJbYr4SpRpKZfyxYnPIAOiNG+VVoP4FaR1+'
    b'g/Ku3Z1k8Dz4Yova1XG2gMg7bmg92L507aZXKdRV0l+ifJYdTOUi1SnuReldbVmd1nRdZL1GT1Dwt7y5cJ53xyH+o4sN9166bIZ2'
    b'N7FG28s1p70VMvvoygKslIEHXZyugqxu6+CZo+VmnXUMoyk+HAyJaS/+el8LjRa39ha+Mm5Ky+kv7pvLdH73MkEZFA6Na+0ek7/n'
    b'wzQz2My9i40sLr/dPzSjNRDo/wBQSwMEFAAAAAgAAAAhXC2wy6+HDAAA1yEAAA8AAABwcmVzZW50YXRpb24uanOdWltv3MYVfg/Q'
    b'/zBiAIGMuLSEoE2sDWU4gY0WiNvA7ksr6GFEzu4S4pIsOSt54xXgFkrhOg5iB5ajBFKqtHaSFgWq2oqhAOmfyaOW+x96zlx42ZuM'
    b'PnhFzpyZOffznaFN0yLuGrnzGiFGL2Mk42ngcaMJ714cZZz4sefCv16XRdzRD9dChn9sstnjPI5KgjbTc+/2f+WbRqsXhpmXMhY1'
    b'eNxuh8ywbNyYp3GYzV4GFH7AA2DAsJCVoEXMBXkWGQzIgt7BIinjvTQq2aU9HncpDzwXfr3ODeYH1DTMbhA1dgKfd1YvLy8nty1C'
    b'I5+I0Q4L2h2++vPKcJwGwAnF81dDGMk8mjBLcqKUEmRJSPvXQbr6OWqi0Y19tloKrxaHjJMWDcNN6m258JAxm2Reh/m9kPl6IIh8'
    b'dttdtkmSsu0g7mUf0DZzDQP01ktTYMxd37BJl6ZbsGZ9o2QqgjPdjIXM43HqrhXK/UOPpf1batzUBBVpEjggLY0BHFPOlD1Mww+2'
    b'gXtJ5AS+a7QC3hBvRlMOdgLfZ5HL0x5TIxnjVzl4EpiMmQZYihm20U7jXgJbTSOhaUAbId1kIRCOvng8/McpGX78XX64N/z6kAxf'
    b'nJ6fnVQNgLqZybF0FPC0iN3mF1PxgIdsJlmW0EiejGc6vJ8wF/eVT3qXppyE8ffANdFIxk9/fmg0JWV9+DNFPUcD+dFpfrxHpCLg'
    b'dLHNHPrhx0/zowclvRBp6oJgG02RxGHAmRJLmIMmCYt8ExmTChHKs5o60hza4iw1BXHFDh2aXS+83DUtd+3dGKxNI7PQZxkFSqcY'
    b'wcXsDtvcCvj1qTRlkDkiyFgGJ8PRrV7kYXASCn+22Qc0YpDFMIURlQ/IDOc3Xt+J0y0wqcfIGnFQGnDliK1GMTfXpR9vqGDdrZ6U'
    b'MlDmDYi5rDhJRqDTitNr1OuYLHTXWOikrBtvs4rafcppIwsDnzXibsANy2rWYrd2DDJ0i/HMRKb0QVLTkCLdzF3DifGItjAdRH2c'
    b'vpqmtO+00rhrTlJeDUMgFsLpXUEq1xReZDuOgxkkAxuad+SQeF8Vv04rCNEBlHmtXbVNthOAZeRhga9Zhu0pFBMjYSnoB5jzmEgZ'
    b'xqqaLgy1DhyYxvCf3w0/OSOjBw/z430yOno4/GbPsNs49Tqm0rDRCuMd0J1dIR++2CP53n+G958pUifz4pQ1MiaUCdQbzTo3KWRp'
    b'jytOCla1LoIo6fHMlVvJF8NqTmc4f/Jo+PIeyQ/u5Wdf6+NBVAYnoY1Rm2gTZAptnzZU9oPRRPgKbgP+MuafnTeBpJIvlgySf/XR'
    b'8BhElBzZLKzItVuTj23TsCfK1riysX5KbSJlA+oKOLoHCcCJIeytiirG5Tw+HH12DzV9/vxu/hJS8Q97598/1BKLsGxsxjT1C+Pk'
    b'Hx+OPj8gciWkpP386KzQkHAirQs1mKSx3wOzbKbxTgZVpSJfKWFFBodtQ9UOk3XkfQPIC5Y3ZlkL0uMx8P7y3vCvfyHnL74ffvqF'
    b'EkhzBnsKYS70MSCsePWkk9GIhv0syGZ5GTKtfYw2WlDtg6hNfMZpEGZapGZN6gVpJCWScqtysXIq8CY7sKRjrRvDT06giIz2Tsjo'
    b'/g8gARaVgz+OnjyDYno3v3eQf3EXvPdpfvIdFtz9w/MXezh0fnKY7x0bG+vBhvC05hj3nipjyNG47yJLpWeNr+R0E6qsWj++VEwi'
    b'NOwymvXSmXR4hCIZV5LgCJMtyO9oNlzXNbBOQyCPJRzpCvnh8ehgH42s/Vpwoj35ySNw4fMXP5LRo8PhizMCejMwsqdyh9nVSOre'
    b'O5exFsVlyFo1/KS21jEH2EEXfGhjnjK8OOx1ESU7XicIfYCHzVmhPProk/z+09H9M+UBJH/6KP/y8fBTyLR4mhb66HT477P8W3CP'
    b'w738hwMRAcJzDMmPojt/fgKpL//8IRk+Phk+O0NvOn/+X4Bqhq1MND2OlYDdMIGNQCTQxlwRIT0kcQbYeKqQdRFl/QCsmD+9O92k'
    b'wPLx/vnJZ+TG+x8Ao2FSZi0Mgc8BdorANwrmFMHoYC//6pnIGt8cTRGxnorDIJpf8fI//Uuk06MfIT2ii0GCyp+c6iwTRo2M43Kd'
    b'jirWq9bKCn3c41AgyjQs868SGA4ArQy/PqosAJzrZ0UWhoFOkIHW+5BcqT9lvDoE2MwLYxmH5WgYSIRTKMVnLdoL+epYgt6dgnuC'
    b'CFC3wBE2opKsQD+q6cExuVo2SDco70Deu20u2/IxiEwxg+JnTsiiNu80VsbgTifeAfS+QwBkmUi3LpZsKORjE2jOavNOK6SA+xIB'
    b'fBF9tZmiVfvCghoEvBO0zAU8xgFobGIKvQNVvo7ExyGhbRgaFDpJL8ONrObubo1zAcjcKstiBPABMZak4EsrFrxegveKBpTKWqZs'
    b'CSrQYsF1xRYWmZiSE3KpaFXA3BhEvit177rLsiWZGK/pXm1Q7RFFj6vHATJ6Ic2y98G/HOpD3y+Vgit8DcKrbgKd503EN2YdGgPq'
    b'qrR5m7HfxwuFd+OeKI/vhdjN3wQas6bRVhzzats7nnpaKe1ilyDpIPm8wp7yMqH0TeTMkYO23AfYg4ax2xAzPE7s4nzof+IQ8kZb'
    b'tUBq4Jdi9doOaBicKogilsohcoW82lqySpYVlyoOzcndGm9a4DoF4yu25HqyE+pl7PcxtBeINYsWpa78jPfBnz4EKldQrbnO5cuX'
    b'gV/DAF5uQRxEbbV+Ynsw8S3RCBY2HrsgqZkQ719qLagJMcxuJ2HgBdzF6cFAX7hUF7JIum1xW6QbzMFAr25qwSo+Kq+wTCNtvwng'
    b'CwJX7aO0K+8CprXdEERZBj5tK+H1IfXspACwuFWa0vySxUWyMKetrk3P6Kurx3k0QZW7mhkwkKmVhcbS1zDffpW/fEpG+6dQUtCA'
    b'FTaR7PrKCt7R5H/7aPj3BzgPpWcvf36qlqtxa3zCKDKTUls9NSnmLDI5q+e0S5ed+ZT7qPLOrFn31PFwL+4CnFoSulIxv+ztp2Qp'
    b'UkTFSs2guJ1bvaQoZF5QnjMYLIhWv7zG1Gu3WN9VXfXSlF5+spW7Inq5K0Y5tAp1ZfraOa3HlQmsOhgYRsl59VYS7ARslvi1dmMJ'
    b'MxoGyOpwsRCSB7IuCiTgGS/usobsGYEzcLYVzGUlhhAMlUXhHeftt9+qXEHoG47Mrd+rFGy1zEq9WluxxnCIgCHV0/D+liYQLZA6'
    b'VHWD2m+KYc5ZN+FQGNXTO2/rp6WlcZ5S5NctGa8wJKZkwrQ2AaFt6Tl9bpGinbd+IZFPK4yBCTX/htjgjZXl5WXrkvjVG2gXVYTV'
    b'Q9XQOy7sWT210LGqF7Kq/M6qvf42Bgi2PJnJdd4uErlARjqZW3fKvC4CNUW4nfGrUdAVVxjXsfyaRTkAQDRxAGeJ6bOQ0+oJKuCV'
    b'UWuBdQFwXBJ72fUNBIKsFCUtpoBFgFmubQMtZgcGpdQ0PMikW4aNF6GCPbFcQKWLaRVWVQlvJj3N+pGHiwqZddIGNdS/LjRLGzSV'
    b'InZrVVABIEcpvywXgwEOyyJyc3yyVklvBxXshW9jm1TL0bXatNyGp/0iOkCW2fVtYreJ4mYRukMDyZPjgSaK3QpnZ6AV4SbTLpcr'
    b'fTiQCO0UW+JLsWfl6kFsWGhdeLJuCCuHzRSqeualSwRqKSlpCIDwOGpnhMeEd5guvE0S8IzEOxHWCAXpCpoIL6ZCoiK02FtXUfGp'
    b'wxiePcDG88uT/Bja/EpRzo/uCh6GBw+H9x+Ta5lXlvbR/kG+d5Z/+dgx6j3vLiAJUGDF+YQadmvoTUWO+C3UMenjIBHwHQGywnHZ'
    b'TolHB+uh6xrXxMc4Y3GxcPo5Pr974Xnqo2RxXMWzZV105emcpgD/iyIo57TjXHHmVtTFxTqKxLsOGkRZiSOt0g2m4xNxtzTniKIF'
    b'jcEHUqk28QgVWpJa4lVABKWn3VppG7OTjSa8SHmlp3odGrVBjXoXqzlnmYzeeYvhWOXAk6sB7wUf1qhnkkJn0Jm6eQn7p2TZSVEq'
    b'qeJV6F/THlR8a5r9obsgkQgLrx5uCgF/swmRvg0H1DL9hY6ETcD/3VEureDyX/e6m3DurJZuMFix1hAnTIS2E0uezUKoQqYbPfk5'
    b'vZAK2t849bOKaGrEyQDzqRd3Tf5V0Qe+LPD94uKCxPmF/DUyiLfaOwDoBbxtnfyfCK8ign0n621yWLaKEWGLC0hUvnylus/Lxt6v'
    b'C9C6um7IXsSwDYw8Y2N3vnOHMfWnRlELRIU8g1d2fQciOTJLoqoQuxb+/uy1/wFQSwMEFAAAAAgAAAAhXBiPfsY6IgAA21cAAA0A'
    b'AABwcm9kdWN0aW9uLmpzjXxrkxtFluh3fkVRjtmWrGp1vfTqbrUDWJghBg8E5sPuKhREqSrVqnFJJapK3RJeR3gGQ3gGCGAuHppZ'
    b'22viwg6zS8T2gAFvLPfL7j+Zjy31f7jnnMysl9SGicGqyjx58uTJ886s3rmsrH771eq7e/Rz/9H5bx4pq3fvrT45rePv+Scnyurh'
    b'vfM/3FndP1HOP7oHbcrqzr3V7XvLP7+HEMvfniz/7avVyeerTz5Uln9+sPruVFndfnj+1v3zu/eW735eVy7vPFWpVJXugXLjKUVR'
    b'ZzFT4iTy3UTdewoa3HASJ8p05MQsVrpKTz17fOf85K6yfPc/zh+cqJqirr77y+rhbXxavvW7s9PfUNv3XwLRan8vxeDNIifxwwni'
    b'aOi6pjQb8p9GQ88BxlPGvJenCEsTGppiAoymGHmowJkIelZ//AjWT9N/d2f5r7/LTzpkTjKL2C/ZgsM+60QRC15/jY2nLKKu1w0c'
    b'edWZv/7i5NfMxVlffyVicQx96z3XkDZsfm7hBuz11/wx2zDdS86ABXzC5enp8l9hy06+XH5ALFp9e2/53q10U+/eXT78YkP7O+9L'
    b'+Py2n53ezk83Dj0W/MoZEyNuKF6yq6hnX5+uHt7FXf/qEYyPhtC2fHBv+f7n5x98tXx4Z/X7z89//xh6xsEUuq6+9Iqq3MwzP/CT'
    b'DGXkTLxwjCje/RLF6sFtkDMYHC/ihI1hP12c8pvb5+98i60JbvHQZx60rh5/e/7pxwXk/niaoR4zZwJg5x/87uz7h2enf0CSmOdT'
    b'4+rzj1Z3P+WNScTY+roCf8KcCEFBlk/unv/pvbPvb9FkMNvOjvKKEzlBwAJlGoVi85TrjE1jhR2xaKHMJn6iwOKUZMRgCueIAcZD'
    b'4Gjg4S9AY0cM1Cpe5Bxj2xRFrg7oh7MJR4g9Vx13BLSAAqH2pOrCZ4WFVubaQnuT1KvXtGvz2uJyvalrZsfenl+um3YLG2x9+83L'
    b'9Y5Be5viCP1JgrxywzDyYsTAn+pjZ1qZ4ruYplKv16dVap50Dyb1JHzBnzOvYlSr9V8Dloqqqemjolbzswwdl28ItSnKAPR8t6de'
    b'MnTTsiwYeEkfGA2Tnow2tNn4ZHUaetNW+5oYdeSHAUtwnNWwDLuNMKZhMKtJ0LrZtIb41NHbxqCTjQMpYgENM2yr0aJJXLNjDQhB'
    b'07Jtmq7FOrbjZsMS5tAo0wQAgjVsc8Ang0k7tkmj7IHrOtkoz4mu09KasAyDYHXDMYlYw5RtttGwm3kS/cMJn83WW07LIcosu9Pg'
    b'LBk22k2dZuswi8E4GnaTsziVlGkYLCp89zRl6AcBKUt4nWnKse8lo65RTXcgYmBDJsrWPg46pMEoCF11q8afBKJqbUslXNiDv/jO'
    b'sWILf8ratvlE0EMP0LFzsMXJvFkk9tiPmCTWDYMw0gSNGpuDqnRV9QJiUSl/ArWTcMLylNIcTyJU2arRzLWti0gehHOuaNqx5mkj'
    b'DUwTi3wnyAjl0t5LwqkW+x7T2MTTmHfI+iD7pAM9OaavKf/QndeOtX/sLmqe9k/dN2ujveJyaTt7PZzxn/pa7x/S33+k3zn99jWc'
    b'DOeo1sRwRY4sQvLfNwWGN2EkJ3HjUDlpeSgtH4bKhVU3MiqZDRhwCoGQW9GFnJo6oNAJ28SdCKxht+IkGmjvNO6aOlm3Z6LIWdSH'
    b'UTiu3AjY5DAZ7VL/Ta3yuuZXuwc30pXwGZyuf/mqk4zqr7x42dwh2L0URDC6B7MsahGHc8O44lS1N+V7DObMqfbloJtV+QT2/zW0'
    b'3sBEBQQHFhsrA5YcM8bNenIcQmcwCme0RGFowyF1CpvKPMX1I3cWOJEScwdSf6pIPvKhMq9qA/4E06QUcBA3CuO4O4WlC+mL51q8'
    b'6HcLZntPLBV9weV4XosXezeLaIKw69T9icfmLw8rTj1i3sxllcpUewO4SnNUptV9/vBG9cp0941qiZCR/xMwHGzGkBf5gSbEoqf3'
    b'00erX61x2XR6QdjXBuLfkd/XHPw3AzWKo9LdJotDog17W280aI/rbQDvkaSWWvNYtHpbTO+krWZhmgsMRpAIixGPHA/s0KWB7jY8'
    b'U10zGe5cc3Obxv35Xtn+obAETHHnZNHmaLXcBT0v8Dnqqka9mdlrmvQJNtiF6CWcSRKTuZYstMRPAiYsshOAW+qqceJEyUUkg+4W'
    b'idYU4GaXD+12VXhRryTzmr2bzLfttRUdKm7ggPyqwWTbmUzChMJ39WB/CsqneF31Kl+owteovJS+VpJFrQUGX/kFGO6JV/RLqbUP'
    b'p47rJ8CjerNdcA07Bz+Bm2a9kXFT4oSRCSi8QsMSGkajEhqFXbASdxRG2Eh8gPYD6EfO1rb2dxDkYH/nsLgr0iJG4Nd6W/vxUZ41'
    b'Yx4AqhADseNnQ5haV3Sl3TEVq6MDqRAYdVV/fKgqDtjP7QBzg666/D9/hUxJhPur23+FGBYC/noa/997uHz3XyBlg0QO8rmT1Z9v'
    b'Lb/4QVn93x9WD94+v3ty9s1DZfnRh4rIxXiSIMEJG2R3aWZ4W1n995fLrx8izB8fLT+Dnk8fnz26dfb1LRipQN5x9hiywnu3V/91'
    b'QmniN4+Wb729fPcO5oew4R4bxgf7wGxwAYrv0bJHThCqyOjtpv4zYvN2Cx+E8zZNfBkx/3CUwJsNb4CB/dyZxTHE+M8GMzCriff3'
    b'7MgnseqqFu7eDp/kYJ/H9z+PHM9nk0ROGoFKsO1DaAVsMbhXBf/Zpu0HDXY6HYjHEA/1hcNhzGB2MB1qEbBlOR02XAM0SmDNIfPY'
    b'gOgq0nOwjw9OUKZvGECss30YhMcb6TNaEFy6YpJM/Fvmj1KityBUHZRH6kRakRRooO3akvHr1j4LAn8ac22yG22uSiZEu0qELSZK'
    b'KbRAlC81ahYFlUuF9VTRUglXC+71GigDYKR+5TDyPcqleKis0C4pmG2QQ/Vl9qyh1oynmEshtOfH7siJDrHcQDIQcwc7DKMKGG+Q'
    b'rW1L35vvd1tt+Kl1zXaV62B9OotHldRnbINn0CkAMuipTxmH3QROa/VmQ9vKOA15wZb0bHKaRRcQ7C32uwb+wDT2pmmAFDChOE2r'
    b'bdLTT5yG2w5iSRfQGLpmmG0NPRv9yme7pUEKQ8+WbmTPlq0ZRoueG3one7YQXqfnZttOn1sWjNUb/LlpiWexb+VVEVFautmZclVV'
    b'rZlfj2mQYIBiZqKB+l+FZUoxU34UpVFvVbU81CXPG7aGkBea2lZmT7kQbccQrU0Lu6VUhB3GSK1HODAM4Q+WfGjIh5Z86PT74CA3'
    b'O3MegeUY81McuZU58ksd18OKUOrfIFumvLmUyxh1NEtb1b2bUoNeG0WMKZHjxxBpjsPZJKEagwOhqixLYDECOqc+c9lWDI7ZZf4R'
    b'QsFajtgijOrlbcU0yAZ2GprZ7midJuy/pmLaq0KUCn2WroO6QLfRgX91q9zfkP2maWgdW+vI3pzOcEbOaRMaDUtrtkzgb9azoB6j'
    b'ozU6/WqZOIxDYM6m1taspqZS+p9iLy+kg7qi2bAgIKvR1tYGZJaioVtgKZrtJhoKw9xsKAxLaxhkKJptfEINbhhtsz1A4bQ2kCGG'
    b'2h3gWFNrWKRtbfGMw1vtwdDt4HBTyDaHxglMhIY18GeE7jis6Q05dDW1pS9PGYbXUQKmcwzcjoXVjKeibvXGjM1QVKA5gj5nAhKi'
    b'+GMHLOeYOVioHKMP8mZRroS1UTaaVodzQUNuNm1NxUqK2HzsbJoXdoIwARdgQwxba+rrm7HOtqbVQFYZehs5AS/NBr0gK9oec4Yt'
    b'UP26Xc08VT6uil1ngrGZSHuJADB6eoeQNTmy3AvfHQ4ldsdueyajAlKTeRZrqpQsbFF8l/H/NZ8pA3BnqFYTLNoNsXhGWjgOj0Tl'
    b'D5JI2JeQtib1Yi5WPDy2WQ/BNyCvkWkt0JIO0iVZJpSRJAk9QBNWoDU0lZfRcv0tY2P/mjpypTMbMKCodJTvW0CEDaq60GwLOZ7R'
    b'UepGk5DvX99aGmCDt7I7bfhPg6XhugqE2+i8mppF6ttsae3GExCWNj2AnB12nTOgBZvZ0SwyU01Da7VLDGyAabA1G82V1tBRCDJC'
    b'nipklgTa1OwW+lR4bumFZwiuxIvZLL4AFEqSazsGY6i5mbhy3oGdtcFJw/S4y5ssVGGHQLVaBXP5JrXbTa2zZi4hQ0UqMHMr+aic'
    b'AK9JHQma4H1Da9slnoFh/6k8Q2EhN4HsgJeWXXyxuQl1dacxJBvYuECVXecIAglU5hS1qZlgbXRCBjYeCLHFcwMFRjyj8HB7wVqO'
    b'NwQ7ba/rb3o6A+qaQJiAiuso7ixxjp0FanbEAlgT5KwOJCSBD6m1ErsROybIEcPClvImJJ7xRj02LRRCUBET7SOwoFF0qdBhkKR0'
    b'xP8vdFJWA3xUq4UuqrnZQ8GetJrcQ3VyT2aH20y703BcZLTeuMgjkwZbjU2e1zJpO00NLLH1ozoOumfCfyjXZPJTKeJyj31mx5T9'
    b'euoseC/0oFXhvaknKYTEuBXzbq+/R6EdcmjS1fcmEIfb8FOrpTGb053sQNtlM60WGvoejebk9tqd2uQy+FSg1qi1641CtbBlZU2i'
    b'YCijsIutEEpHKq40FXrv1mDIDGR/s1GSwvIutMGKIK/BbptgxU0b/mvpGyzzXJvXrJTJaHlLJv5CGiMGq8mplIkuEGwkqZHeFs8U'
    b'o5hsiFG2ta46Lzguw0rnKJxOWaRxLSHMypEf+wOIg5MRRNGHI3J8IUYqkT+u57YRQlcIcHs9zDRwyWRWDVhR4aVlyBe9IV/6mgLu'
    b'9jqOBR2DMK+DAm9YxeeGfDbl83o2g/ItcLQp5sX/G5nI8hCCKMXaIH8AQ4bTp788RDNt2+InOx3HNSG0S01aHoklkehisJ4iQySG'
    b'Z7o2HSa1G52hwyQJNIafo3UsOuwauC7jEaFdmgg4Ba4POUWrBwdReAHJEi8AJl4oIzUaLmakGNnC1LASo2yIfFAzf99o7/mgZELH'
    b'5l2I7GoV/2eN6uWWtuhado00hhL8ir8Dze29snOiYB5CAf9nVrfb1a/gOZ3bGnjqLswOWWm7hWKcZjwvROEk2aaivDvCCkHiXGex'
    b'wkS1PQHBUgCCx1heeAx0RcwZX5ztCEZZQAI4DeHPwW6CecPY2wYtgFydnhuoERaPyfEZwkR6tjGysDmMhcFvWzw3KPEQ3t80LAgA'
    b'6JCv7TQHbWTqWoABMRRERG1CBKGuBWZWTtDmzw0dNhHo4GrZdlzHLSYDfC+IEV2l19M1nSoOTW0bTDfudQdaOHlgVLELfSTWIn7E'
    b'WCBK9QCaksiZxCAI465KjxjYVraBA9tmx66m5gThcbUt1kbLAU4338yMIRkUpJyblAsCElnENoDdmAvYGMq2UP/VQp0TOevYnZbX'
    b'zNRNjrUgNjAx8IDdsCkNFBdQSH06HXeorw9q2h0ee8NkbTxsh0H5Wic/r/Xanrc+FtPOJiZ4EJ5gEAvuntdRFSyfvvMZH+vqXnuT'
    b'kVb3d+KjwwN5xi4PTwiAn7/zrpvZJQ5eP4YdL1wn2HsKbzKgvlJxQFPcZA4wkxmeHTsQ7xzxs7kgZhomKAtMSNKGxB9DUMPB9wQe'
    b'usIDbdsG9IeYbXYVHXAFLKJrBvA8AclwgudwQt7gx/GM5d4j5oZHLAJ1TacaOrMgka/pXGHIL8D0wMr30NS7sygOkSQQa0Xvc1SR'
    b'ly5p5McQvC0QADohrfL5vQR8I8qfx1M8QcTY8Sd8vbqcMWKQJoPB91516NQSFhm7I+bNgnxTxLBKD0NfcPwgTzTfi0OGK4lZACYJ'
    b'iT3gzK8D6mhxTTRXZH81Gzid0V0P2aMpR04wY/xSFWLNxtTxiOE5sHOMeEpwe+LeSnr6E4PYTNMrJWPBfy90Z5jp1wHh8wEl/c8u'
    b'XvQq6jQKvRmN3MY6tRQ+f6hUnuaD//mfxUo8JwFeJnWwrN6iKuRzL5umCACTgp2YMTUP4UOWHP3itasvQe/Wvucf5QwNloLxwKDQ'
    b'GCfOIVMVxLxNW9lVfS9gm+G2ISAXKA7246kzKeQRU34ElT82Uf7ne+XVn1vKq78A1QP4g/2RKQCU5f0fVvcf7+9Ay/4OYSzOSGLm'
    b'wLbEm4hJZrE8vxFvB/s+IPIFYbSgFPSAmxZJBJ8uBnUK8lEbSOL2JEwkO0RTcRbQBc9jiIOGS1z075YiT02l3aitbQLxMS6eNwmG'
    b'nH3z7eoh3t378uyb2ypiEzf76PJQZeKMQaN9ktut8iLZFKugPp6YCTZs1XAAugBa81Y1NXHYViS3TCToTQKrRp4OZkmCVxMWU+AB'
    b'f1FzkFPwOk60yDgmhopdoFVyjnW5sB787Y/fCZKUs9Nbyw8+pSuTDz7a3+HYL5hS4gfriocTDoS/3sHqs9PVf50oq++/xGM33F+J'
    b'gzibZzvdDTxYnp6u3nlf2ecan/EPe4Fj+duNxHTaf+J3SK3cJCCrsYefT/Kn//1kf4fDpKze2iJW87nwmApp+pHlQXzP8gt8dAeW'
    b'df7px9nKNsrb1r7DY7d0weAtwe4JxPDihmMmjnDL2gR7wQKp2iPr4Pzt9/lFRGX5718u33+srE7urB5/BppqlZWLvbFRs4r4YU3g'
    b'hQprhPeDv936WIBPM+mZRRGek62+/g9xQJoegH4OEjJdMwTgpsAqcfeUN0wHq2/vnX3/g8JvnQKuD1d3TiSRQnO5npy/9yFqHcyx'
    b'+vxWSavxMDklbQRxQvEc2TTbSqNz4TGyvDX6yVer2/+Zuwm8evdzeEmZ+9295cMvBIXqAQ9RNvLRRQvPonSZROnqrfur354qfHWc'
    b'9kFKM0USBzoITw6jHClZIzZ3bTCPPQqjN1FF91zBWA9DtSQd1HNQYHpOchI8U4nX7CjJ8Qb5Ftd8CmLleDGXWM7b5Te3FVgK7ObZ'
    b'6R+4tJYYOHLAPaJZ26oVbgPnDCxehtrKsylnR8scSo0B2V2S50GJB3iVNbPMkhVHxfgfEv3SDQXDbCqmpW6yn9kND0Mx9ZFh2nl7'
    b'jDdEKczYkYBSFHAWSclOQcw2uAa0Wi43Zhc6CaF1OcMhdE6IJGjU8rP7mdWQ3c2z03tPMhdSm1PSRcMGoZjmhuGJdRDSzfCD0uV7'
    b'EIsHX63wUv3J8vcfiyv6qwfyEgXlDm/9Rjn79quz09urTz5EoIJ24B2O5Wd4y0NThM85/xcJya+4r0Eqqz+drm4/FPf+z+/+RcxG'
    b'VixPeOCP/Zx1pNcsypjK2y4YqKq9kpvtq9W643nPH4HRfAnYxCD6q6hu4LvXVU3hHw7I/OMKZDqzGC9D71JbRWZIRczgYJ+M1Ucj'
    b'BF1s43ByYE9GQCBicAJZRfF+VOwcUQbzq9l4AKOCEHK/a7D/EDZhbP1iwsYVNTq06ijmde7XswtxGFYXvLg/cYOZx+IK4a1W13IR'
    b'ahcXiiDPTNwRZAU7l5XlZ/dW//2VgrE0v7uz/OC2cn5yG0RJWd1+vHr7BG05DyhIxCCI+9Nfzu8+RFsMAndHfL9RuKYktg2mLXKN'
    b'SO7nLn8jVJ3sC8BeS+gOY4HyEugGboOxO2SpFBSZPMGLWCmPC/MVWPn0Zl7i8GoxQVHWGItAso+2WSnsZXzBXmpyuXySveKurB7e'
    b'Wj34YvXOe/D0EVgTUF1S87v3lh/eU84/PTn7+v9lTFeU2RRYzF4DnQKM8rah+E1TtnXmUYHVD/xkUWYjsSUdydW0KjVrL8UNaawX'
    b'Hm/APIW1j/AcTeODRMGhkGAm4RQ/XonSJBPn5FWDp7s8J6+CAWFOhGBYF6FOqVKl8kIROSlfijg3laiWFIsVe7nCxF5WmNjLFSb2'
    b'yoWJvVJhQhZbSsWJvVJx4oL0v1iK2CuUIvbKhYu99fIDFoDAYlU28ZnxXH+ecFnLMZtn5lWZ629K2Z/GMfVoNslepv6UnG9RM4Tm'
    b'kxzhOp7GYhGMgR8aTluaw4XtElPWKVsETl5vSjUsrTk9G0Is6kxoQXXemqNeEJFdSS2XgtKbyZy2uu/F9WEYPQ/pbKXiexrPPmlU'
    b'TxoPATqFve35/Wqf19puADSo/SwZ7ZYAqREhb+bMdlpSyn0URlHZdbbAKYU+vfpz6/Vrz//q2suv1gUg0AddL+L16coQIYd1GgJ8'
    b'g99sBkiGcvaWQtM+ftWUfqXVk/TxvtwO8ZYLMMlAFpFV5DdUKS5omIG3LGATbdWairkNxhL/872i1irZ1100nF7TgfQGQ1bffYyf'
    b'7pUZl9+kudwloHOrtykQ7W9pT2BoD1D0r9TpIyyYXVXLF9adQczrYyQHOf7ju5SPOv/MgDZCTxEUvR6FOhgrcDMKGAXqfam7XGxF'
    b'6wFiKrFfoMBv8dATfHYKgdbq/q3S55f87q1ao+8SexxdH5iJbpvCNrqQS5Hb2ektRYcINR8e8niRR3tYs/j9FwjPE0f8krMc4mXb'
    b'I6ytDC8g1WDcjAiF/bu/kxY38yHrdmoUHl/DslHpOzYqJclQop7W8sRs9JJWDKUZ57/AXwgHeaEPokHhcKlv8+jUK0hQQfQmYLL+'
    b'GShZ+eJ9Sx4fsOGQERcwXqhsRCUgZfxTCHswigkTthZKIVS/+BkdqFTMWVX0MVfkV6kQONxd3X/MFZHqOer/foKcUdXMeOJshQIx'
    b'2maBuqqs9aZ9HAP1p3L+dIGQ9Mj3l4xN+e1CXj8EPyfvG0Ju415XnCT79BHp1PCLyYkycoIh3qeQ58GO4GP5dqYz8cf8O99wKECA'
    b'ec/I1rhyI54N6JtOzDXBPqeOgtRQwpE8DBz3OkV6yAbaGuUCAN6dV2isfQEFz1279hoedPlEEuJRZ2BIwKDgrU3QjYxeH8h3Ju7a'
    b'qIxC4Z+lqOZHEzmgQUgLTgJWGEMEtUBxpn38f6mu/hSMNNpTyyzI8PF49GauUl84tngmCPI+JWFTNIupUccGWfqV68W2OmWR6DNS'
    b'1UZyfJRsUUrLSzFnUQ6uyrGAqj2TgI4NwC9VVKo5yNFgWBEE9IkzhOAhyIJY7qIhpShbfhGO9VgQ/Bw3iZCDLpmi1f0f0Mw+vLv6'
    b'8y0kmceG1JHLzVWRuvJ0VkVw6Fv96RF+4o4LFSeIIvArOmqq34OrIFIKxLnJekaWJdgy4goKhysZGVsXl7rf/kyWuvPr28JVZGt/'
    b'wvisVM6/DkEvxovmiOMnDSzU2DeWEtKMXVadpSzt67hLIujvpvH0xnJBbuzTfO8wKhZMWndpIiaXWUjm4HKRNoQ9xUC6uJ9EVz9L'
    b'F+k9PfQtgPJkJQfLGzYDx+wNhOTLBiG7pNYKM4Cl8K7hl10VS1N1tZoTu3xBpJ7V4KupPxN1eHJElNVcUSr8qT4UDgl/SZSnoNkc'
    b'OxXtN5HKC+l9VbsY3QvPvPgSoXvlmWvXOLq/3fpY3bhyocAFfGqhgA7eEe8nOMk1rLvLuagIj+EsuE9eRi/BpZH/CCgehYFHdGys'
    b'8UvK8LidBv+C53upZGyKd0uWkSv1UcrlKxBHHFNUmw/hs9C4UMbF2PgIfBGlmyj/PHuBqOYFyCvB2B1VgS0ipTlKv+Y3q1V4fgkL'
    b'HEyIi3o93P7lq2s8T6M3LJeARwMyRU7LT5xwJVFKcRWMLaTNedfEh4cQxEa8UiYx1flnIJUSxaWBQXgMY+gC0dif4EcWElUVD/oh'
    b'epC9zrzQK9Hggb64jZ3L5gtzpH8dISWNCuxHmvLrwk4JTV9nMViGDXPIGxvgz9ICj5wS82GzVmlup1PyBKT26+pl094rQS+I67DW'
    b'A+LHFcXUtytH2/gt1WWjtVPBPnqDzTOM8mh37NFffpD0gZpwJbsKhOXJRmucDRbUw+jaHLRFrS1yfwyiVoF2/PDzqor4RnWDe+4s'
    b'gigkUZn0Fgr7/a1qyZt7qsZ3I/sLExsdNPB9HK95QSGZ/cKtBSmunMG4VTS4FP2q3PNgzf0vj5TcCQ0lXGff/CDPwVZ//AiMDKZv'
    b'PI9afpjmUXsCM4U5WEPDgloFi+ZsPE0WGJUIByHkoQzOI5XCiBxcxMBBuey5kR94YPlQ2tdUsWhUcFz+socb4Q1lcd8DmO0f5VJz'
    b'gC0EaPzQigyrqtTAVKdWGr/mk3afDmTR9Bfw0EewiENYzBf/HjOVuu+tGZUnkEcHWHhLGCwKmNHkCaADukyMlZon4YMII6MT5i6L'
    b'QOY7o/pkzXPKgYKa0uDoAh+WlZSBuPKEQqRkph/xYlO/wEpnOmUTrwLkamJmjaBSYSIwqSMb8vF131RIy/lB8Vo8ia195Kq4EBTn'
    b'DH8cgFOrrNl6sadHmHhXID7SIP9LoniDs6PYevM2/epaRR0lyXR3Z+f4+Lh+bNXD6HDH1HUdjwAx0nEO063I5Yq962yhkWvsY7b4'
    b'8gCvgtYBYeSzuMIJqcLERXuDg2SUxY8Tyl/jM5Hu3syvkX+LjA4D+Yrra5jKtmI3lcuZqzK01C/pGg86ijkGnZx1BbINUUehJkAf'
    b'c3WVXl3X6vgdJql8ABsQdA+AMVipT0aqdsPbVa9aIFECK0FAsDMyTVPV+IeEu+ols2XZNv6Jm/ynhepuvZ0WOWlCXhvdhJ6IX0Pb'
    b'cdtDvNJaQmukDZ4Tg2BFzkLdVS3FVm8WWZI6Yil03BFP6Zi710B/mfYIf+lXL9uWJlY7FcFdP7X/FeFNpPFfW5b4UzOwNA65KwbQ'
    b'30XqHkw3/tGjbMVtxx0wR9XwE85dHvqurb7eSpeZUp8GhNPC3zMRf94sJNlC+vgXpECdOxeU9fw+XhF3F7l3o69Fuz644xJ3to0r'
    b'Vr25a9abnMApGakr6qXhcGC36XJ1s8maQ0e9WQq7pAEnIugFaAAg3pG3Y100m9P6hAfUxUha7ofEDQuT9ozwAL7chkBv2dejFdrk'
    b'92jUBluXn3yePyGZ461yTPLwwZCJmlT9efGK7fyAUsn5fl3XDTDpcwh8np9PYXMnie8EEP6AeZ+n0ZC1gRB3FIYxe4VvR8niJvih'
    b'Oj9JwswTZsqdQP1Msam0ZMG8Bkyj5/XjMApnU1nJ7nE8fVm6viIRQwy4zR+LukUHuXwoISr8hbDYGU9pxxGgxw+qBFitBlTliuSF'
    b'ceBcYNB6eV5KYo8jBtdfHEa5YGHkKxFD71bJHyhpiF8eFGI+W6uJEyR+oFdLD4U5QpLvdDPFSRwEfN5uSoY85hEN9ELTaNya7wpM'
    b'9IJXkv1gN4dcUya7PNm+KacpngPKI611gqT7nE3ikT9MRD6aC1WLkSoE+81qOmgaFg72eJk6JzjAGF7yyh1vcmYVBRNP2ugPDhZO'
    b'a59ORTF/OnrQ5Qk6Pwi9orRBtKxclVWeiFLesPEYVXwcJar5+jo5paq6QC30sFz+zrnW0vH9jmKiThYa1yebTYaQscUj5hXPJ8R0'
    b'OXeduya+rUxZRHYFs7RJeFwBDlwuXgjfMFXhID/H6fT8RCKorFElzxaKZabSIYscHfvjGX554V2NLzwlL19e33iUIVwPA/rQ7mdo'
    b'gblri1UK9+jXGATpAiESiitO+CHykhcAipc8ylcAUqmUVUsszokjKHhcu85wI7vQUMyvchVkdI78drJ0jZS0F830Xl499tKjeHkU'
    b'doOvGlUtvznpZOmmyL9P2iP49M9GacSUDbvJi+95fcxWK8/fS6vGplSWCmXH9PArS+dTLuzruOrCIvNXEEp0y5WtFTzThaaDU5tb'
    b'us9QrqPyG125hW5cQx7NmnrsrQn5+jWQJ+pOeiNsIyXEc2Fe8zSVrn/82C2Swg2SbCcu/Ghk090fIjtzkC/xT3tuZBdBwAXdrCLs'
    b'/wdQSwMEFAAAAAgAAAAhXGawlza5BAAAoAwAAA0AAAByYXRpb25hbGUuY3NzjVZbj7M2EH3Pr0CKPikrLSswJCFGrfo/qj4Yewju'
    b'GoyMcyvKf++YSwJsdtuXJMSe25kzZ1iXYAstfCGZ0seWa6UNXYPI4zxPM8Y/j0afKkHXAQ8jEqSZNgIMDeur12glhbeO4viwI8OB'
    b'b5iQp4aGpL6mFylsQUtZbbbboL6+c6b4JgyC88XzvQj/eXtDs6vfyH9kdaSDB/wnLZk5yoqyk9VpzYRwx1yxst6EO3REPpLz5Z3s'
    b'0QNevfoFyGNh6ehfnAsMQGJ3rM9gcqUvva8uWsEEPgce2WIRiftYByTYBpk43FfrGR6UOgiE0XU7w6K7zvf31celuGF4hom/d78t'
    b'y5r+V8O1gaYVsqkVu9FcwTVlSh4rX1ooG8qhsmBmLtq/T42V+c3nGs8qS5uacfAzsBeAKj2yugP2PjHxCtIOaAVpjmYOTRjAImEH'
    b'FnFgJQ4NBRZj+s6tg9T/CLZQDiloI9FL+/TR9XAgxIELyMnYF4dZ4AWDIVe6gWf1XnayVldTwKxhFcY0WNIrAh3i3TZbEGj7jM0P'
    b'YgfbrjgqqwKMtJNKw8jdPJkGr9ZaTjDt8mpH+ricw3AEzyXaOjyRTmNVYV9WuJ9eGqsZ3eydG9eD1fLKn8xI5jeggFsQv1lzgr9m'
    b'rAmjKIzEWOdQXHxIsgMbS2UsJ3m+ZKFHc81PjX+WjcwUtPpklayAkieGSSQ47NPhxNd53oClkctz7fKsWQXKK6Jpew/P0rGZHo7L'
    b'C37EUI7JQZ5vu+SeDuu+7bnW1kOjGXs6fy6ZYTrDj92jo4TnAtILIuFnBtgn/QSofabUY179i8HusOp2wYbDfRrzwfdZKtgJhKaX'
    b'HNSAX0uKWLhav5s/qiC3kzYoVjc4McOP3u7smonf1alEvnGK3k+KGffczMJyVluJ/Bi+MaAAanX9Jd44SDvGOaSLKRsZSDoGLttm'
    b'i/fpk5hyOn2oJnKwnI4V2UUk3i8coWbgZ9+mS98X1OYH/QjLedCTnxc4PdW4EBIGsFgIYUjiKBrmYCF2RyNF6j58lDr8x4ID+lRW'
    b'DTVQA7Ob6D3MzVsnackDAB+Bo2Eyzl/v9Hchz4+KD4+KZ6WyKIn5CwXB3eP3lAimLr2mRK59I3WMZBFP0rGUTGn+OTPO2qXOupRH'
    b'nY2czs6M/5tRj9AHYDhh02BQDtHsTQGttMHMl+wZrLE5keh18tHbYBRpN6L/pz1unQ7bx8MO9TsnmFA07rV/XMt9y4InEbvnWWt2'
    b'8e4+kQlrdHVcYj8Xiv1TKBjk+/tcZKbD0J2gWCKiC5f3b25NmJZM9xsDHt9Xf5SAmrtxKPS8iffuPaWdC/KDjm5lTNvVrZT4B/7u'
    b'5mdfiRj8tHx27oVlvNB19HUTx8ZFcxh6iZwECxfnP+iMR2arcyZYP/SnbucyfJ/pUe9Pa9V4bZecj+zEHUZzeQUxUi7p1zJZqOLE'
    b'GPuUS9NYFC2phDdsgSj49YNBZYv++oa8jRaEfG+Bbl/vpqXSf/WgZGaYufmVtuAtAJkq335RIdcC74+jEIoDTBfHxyHC3fzNvnxB'
    b'5NgR2WtXnvfkV+veSntT95GO9MVLi1eQJSe95QRPObofXLxEkspmg0yz4s1bcDFd8m11X/0LUEsDBBQAAAAIAAAAIVyl5x5HHw8A'
    b'ACQkAAAMAAAAcmF0aW9uYWxlLmpzrVnrTxtXFv++f8XNSK3HizF5VLuSwUZJmraRyEMQbbdCaDX2jGHa8Yx3ZgxBCZJJ3IgG0kCK'
    b'E6drqKOFAF1XdXkkREu+9F/Zb57x/7Dn3HvnZTsJK+2HxPa95573+Z1zL6IYJ+kMufMHQoSSpRDLNtWcLQzD75yhWzaxippqWyRN'
    b'SQgxJV02CikyKTjLu+5S3d2suBs199W6+6ouJIjgNuqdJ0vk6qfO9glxmofu5ppbrzgv6sS5V3OWGgniHFScxxXivmi1fzsk7rMH'
    b'7sYh6azVnYNjd6NCnLdrbrVGv1VXgDVpH7fcrTJxK785D7dxvfO86m4cd6p7zvKSs7yVJM6rJeen74i7VHMeriODzuaKx/HZKnHW'
    b'W84GKLPchA93Z40fE6YS1CJr3rKVgmSrObSqfVDpPDgK2XN/w73XIu5yvd1aJGhwpY7WuI2q02h2qmDXky3iAuNGlbRblfb+nls/'
    b'oRTL9c6zGmEO8Sx7eOQp7TFuVJwWNbd90HC2D9v7oPpjYLzbAS/slJ2dFZ/0nyfoi+fgC6qeJw7c195/476pOXvgyIdvUBPmXdxy'
    b'fm45Lw/ROcTdXAoU8M23TbA9ryoymu8eH3Wer4fMf7oG2rcPTriTqaKtRfRFp/ocuP3+mtnJjWZBRqvc/UMvMM6bilvfpS5YWyU0'
    b'ArsYmHar3H6zgRa79QbY2hNS1N9tLLobYPLGobO/RJxHLfjWqbTgPEQC6CqdasOL8vYxDzs11zkoO4+fo1h3q+I+a8LHI994sH0h'
    b'SHJbuW1fM2RFCxJdtlOQDfstDDQY1Tyk7qjtQu6CzVWI/jYY8Bx1ax8cAVW79YTKop7HJA+54+kaGER9d9SkKvuGuk8PnaeQQMcv'
    b'PBaQ8ftvIQ25hZ2VVdihkWytO+UVSHFwFXHvHXa+BzGHkBLgPmB56OXN0z5RNvNgjbNZdx5tAZXTAJKtzsNjahNLaKAO/EcDflDG'
    b'ioItFmnM9bA/yLmzZ9utOioMyQLuoLX5+Lv260bIPshiIEcidgpiTtwHK8CZHmTFgeH79aTdWgVqTAdaEWt4FOu5eQxkCCcYRkgD'
    b'5gBIqvbRaiDJs7SgFcHUa2M30bbzn4CGPD5hH4Oi1d32v7EkvgXN0Xnu0i7Ns+MjL7UgayuNTo0WE8hhp5gngvA9azo/QWZVTvBI'
    b'UHW0IBsIYcT5oQ4kaD0aw6Fqp9r5RwVtgmi4rT1mKprVDW7dmaoWpGmlK1VDJgs8JTuLTUgMGtedTfcVGHqv6e4gVJPxzy8R3wl1'
    b'dCqN8fcn7sFqHwMpzjmrdR6rEKPO+lv32zL3DuCUh3uQ0evr7TcraI6X7w0PgLrMpE7hCO/8vOs8OsaIRCOa03Uw7/L162AethM0'
    b'r1oBDKA5QdXhgIOJhBkCVQ+gdG/L2WshyLib2+7mqvOy+ftrTG9ASUhE52HTr9+jXyAlKXTuVPuGGUF0fY84ixsIXWh7rereX0RZ'
    b'92pUxEOo4c1V5LRfc346wY7gvALn1BbdZ7/QBL9X69wv8zTorOx2KodhQDh9/Is08AVF0lMCKzeIppAoKLKKS+4W9M/ndMk2FSXV'
    b'hWGaqiuSCWQ0tTs/rrRfl4UwEkpZyp+2fSBjncZp7bnLG8ARcBKkfvuIwQcPmZCgWQnU4I9fj2l18g3bMDQLdDhqdmoA/4+hZptM'
    b'nKbYKBI5JgiorhnTCZQOwgUqPDSD5A0TGjTszEpaScF5hX5J2sZn6m1FFj+JB7QwoHwDlKKVM0zFSjBKOuOcIwOErSbzqmYrpmjh'
    b'skU4u3hSU/RpeybgVTQV2FH0nIIcddDPsCWNMtOBmUCG4N8AW6W/RfwpAjD+UR9itL6O5+JI8VEczAL++ZKes1VDZ+PVTUlXNBjE'
    b'WDkz2SwCCUvRLcMcL+nMx/BlAXThjhsO0TNC2JtTYUKbS45/fuFvE1euT9wYT5olHR2hWigwQvCXqxNXb1ynBGFed6juibykagvR'
    b'AxevXxz7auLqRNKYVcxZVZmLqECdCweYLsm8JtnXpKJo04hR8Z7nZ9OZ2SS1MJ1O2+xbPFkAYtgR7aRUHJiF/+JD5+PxsAgJxIIb'
    b'aIA9zwAduNZzDzsVPoMpb6VvZL9WcnZS0WHAVSyRjbVMpDj5jTKfmNSlgjI15Y/DAQNwT9ozCVwhmumM6SsPR7mGHrmehgNJ2yzZ'
    b'MzyjEiQryaFV7oRLUBxQxuG8o71asUumTmIjthkbEIE/SKHSRmMkp0mWlRbmZuYHczMGKCXEUrFYfCCWGbFnMABFJS2YxpyQiQ2g'
    b'PQOxkSF7BjZlWAjSWcTQDoJSCRrpQT1OCeVeQqQJdodsMxNjei7Ek18bqi4KAjffV3vmArBg/p2kH1OTZ6eQA2yMFHv2ztE9XOf2'
    b'g+FSVlMyIzmpiDWSCeZ7KDivDcGP319HB01nu0HAY1h+aF9vBQ7EPhoZ8riCwxQJLTbDvssZmpCJoB53YJSCdYi+W2weZlvoL/zG'
    b'BGUNeR7MpPlIPUoX4JOaG7JfVmfDkc4bhi1kRmBSN/TpDM7QvFXirHhwBO2OIJzfB1U5zYhVlPQMb2/8IsKuZO4PLWxAfz7vrjxi'
    b's2bZfblBLt6k97WANXbSxhIOYtD3sMFtreGU1D11QSOsuJtNPvehtNgAQ2uRlyo4HQMVG0Bg9lA52IPRNej4oD/qPTIEDmB5thAB'
    b'ywLOPf8PsFStW7ACe+B6qC4B94UwAdQq7DKyUZ9tymPbRYqYJ3LiHvhN9eBtvAdwKfYkTEWyDH0q7bEKbiWp0NgXn0Qgoa6YiqBv'
    b'KWspaBMy9yAmAlUMZbGLFdOUyFTkEtS4KCWy8XRGAujMpLPw/6iUykZgF9W7kUfe6QyvXs6W1raAERYGPL1xRoF9+CiBDrjtrJTh'
    b'fkqpUgAYAx+0kNsHzCNIbuQkbRzyKM2SiVpMIZzaCcifMFkHSBBJC1FSa/vR9YMuDzc9uGJhYSDVXZosnwW6DlVXAKkZXhJ+ZUFW'
    b'0/WRbMYvDi4emWZ5vodZ9MNP4laX2NUkwtD3Ca0lMqIUMkNQbdw3rLOgGFjvLwsL/ocGiWBeHzncn1Ep1K/vksGq+JSoxoHcPaq3'
    b'DxoR34URjQXnRl6EFPaBhbsUljyXhlBkpBiWWVDweUvIXLwpMsSi95tWGQbTeHA9oy8VD55Q7Gys4lUV0fDpibOzhOO+u1lDlHSD'
    b'mR1YtcKvF/hMVK/QQZ/2ieDZAq4Bh3gvuAAXRG6ld21qVCM3d9oSeyEQikpTCjDFSPgzioXhNObvCvjiBUP58QpeQV82Q7f5p2jL'
    b'KMty2oDCfqJju9DVIjOsNXhNL9PF21/vrKzAuvuoSdjY/55WGHR8JiG4WYRvLf4IY+XUb1R7EIYmU/fHlZEcQEXmUyVHB8xbcOe5'
    b'jIbgk5YJ3R43Q8PLe0T2Po+cRvA4fRD9DGHA7hGMCRp5LTmdJnCV90XfnL9lmLmZLqm6nhyjN7mQoIuyVHgf/+B2dir+n8H0bis6'
    b'F5Ag7xf85ekkwy3+w5IvG/rsedkX3HlSdnYW+wh6zwQVqXpNzZqSOT+oG7YSQpzlRnv/rbOzQdwHq+7yVqe6C6XuA85/ymW3ckwC'
    b'Ksx+fL6kb3n48Ohs19wf97hfLl2+8qVqz4wZ0wDbY4ZlcfW9N4of93qr+39SFwvi+AV2UXxheIkcu4okUNx5sxR+7SqT3hoZV6Yh'
    b'Y2Gs8fRECKotwal3oVAIhIqSqttdI1i2ZNv0eqnK6Yxs5EoIUslpxb7C8OrS/FVZZOAiZQeFAVWOTBhFRDI4/d6TlMi7bwDsE5GP'
    b'czIx8oTf8ODCZIn4jBGP+/c4ppwIMpPQFS/a0AVgSREFyVSlQUvR4KAiC4kJ2NCngQ5vpVI27t/sQgxg/aouK7fTHtXo2dTgOX4p'
    b'ov9TNfsJ0qSsommKnJ0XEiFXoKTh0ElV1xXzi1vXxvz5lD2IkNHoc0HKH18pXMN2/+6QigzO0dlVw7v0ne53nQt/wndT9rJHYPQP'
    b'GjI5B51NSJCeF58PnoCkMVNCcMVgdxBKy3tx15GFST65J70AXZq/eDM68xolkz7OsAek5N9Lijk/QakNUxSS6GPDVKdV3csadiI5'
    b'o8qygtl6Bl0Q2UKJl1GwzoZp8NAoEfAB0b9nsXGXbqWIIPTp0roa1AfTLf3OzIahZMaQBxmZEIkPpM/0tGK++yzzDIgcBFO9s2pe'
    b'PMO43b17hrOIe9NBXtIsbjB32ocSletn0pySNGXQVm1N8YRxJkHO9gx62PIVE5Bs5jyCw7v4ZcC39I9or0/av7VgMDkPgycDFXse'
    b'b9fshxB5A9EMSxFIoHNaiHAhzvK/2sctIcM+YTilPPrOhjxPCEuNTL9pH1FFIKahgTbYclTLjgrnUt06Pq4KAcJ3PT5RdOJPT6qc'
    b'oIen4AYW628wOs1DixgA50BMILJkS4N8MS14q75qXC0sIFjj6jP4xDsDCqR3D+aOWPCWg6vscqDwVJbDhwMJ/Dd8UykaCmchwkP8'
    b'lPdIxLKYRiktgoE8WeiCGE2gfqXLwhtPSrJ8ZRacNwYOVyDPRCGnqblvhAQliPLpR4tcEiifF0MyD/VkiXfwnQtIJ3JglZayzZKy'
    b'EP8wNyqZHkxnvAYDJUdXoDuYUKMAyoxB0IL8Pmnc5ntYzJeMki5Dy7msqXB6HIwX/Z4T4pqj238dgcNw3crbd+9G1jO4DqbNdG18'
    b'RQ/AxahrmdJnDYh9IR6JhdfBFiIolJXM9HuiRKvCa8oeAuZmDOQLDdP3AGaqKg/z4WH4dDMCD1U83F9Bnw8HxpsM0uG4JLFs8F4M'
    b'Mm5J2WFwMMgIdB32DO8vAkYL2ZjTe6LPZOHgke4ZQhIqPhFbSVoleHP1m713Toabg6pTNMRefNE0jblxDGYKD06K6sC5+EeUB7tp'
    b'TyUoyRjkgU8R2h7spv7CKCiM8OxU4oous++RE1MLk8xNsDo1HOR0SLX4HUbBa+ZTJS+VNIwj916YdDiaRV7VvTNmWJqhSjrD+36c'
    b'tayot/CPDkE/jOZjbJLCIpJMTTIALJkmhkoowrgiTMXio34KBH+9YKlJGXtvgXfvej/poCOM4s9U6A9TbFrjmcz76Iwxd82QJe10'
    b'yY2J0JXd0ecoxCNv9A7eEMe9tpm+A5ZBYxV1dNWdrs7/8cdn2BAScSJ3bFr330MxyEx9o6jocc8kFLsw/IeFOH7/L1BLAwQUAAAA'
    b'CAAAACFcQp9TqZYUAADlRwAACgAAAHN0eWxlcy5jc3OlXFuP67iRfj+/QtvGAdoHlkd3yTYmyG4CLILFBIvNSxaDeaAkqq20bHkl'
    b'uS/T8H/fKl4kkqLb7gTBpG2aIovFunx10dl2bTs4H98cp2ibtnP7Yk8PdOuUpHvewajrnsiJdltn4cVe5vty7EgbHMt93y/5WEfq'
    b'npYwCEMk2PDBpj7CYosgCv0o4kOH88CnpUEcJnysPj7DCK2quKr4SH/OhwYfJWEeFmJaWR9gJCMbkgtCindyhKEkoUlF+NBL3TZ0'
    b'gMEc5snlqrrDxaoqjzJB71NHqfnsoT22W+fhL//xi/PfDX1zfoHvDyvn4U+kL0hZEznwp/bYtw3pVw4+0Z9IQcWi52GgXb91ioYc'
    b'To9BcHpbRevg5XWVJqe3JU6q2iNQF8We48PQT/46dv5yhIdWD39th9b5Gzn2zn/9z8Pq4RfSPJ2Pzn+2w74u4Pu/n04Ndf72ZzHi'
    b'/JUCKT1Md3va1eyg7A63zgvpHhlT2YY5KZ6fuvZ8LOUv7EpHYtz+/TjsaV8D2cf2CCe5fPvhfOTtm9vXv9fHp23ediXtXBi5fMvb'
    b'8t35OJDuqT5uvZ1zqI/ua10O+22Qeae3nbpdhzxrgNPwlx6HR9o09amnDhkc3/vueKvuKSePcbSKotXGX639aLkaOjjRiXQwH5j0'
    b'fQkkuR09UTKsVOKBEGB1e1z1tKHFsKqPpzPIMWNufdwDQwZzCnE+hvZc7F1SDHV73B7IsT6dG4Jfdo77SvPnenAHcnL39dO+gf8G'
    b'lzNUoUku6nzwn8ReO6c4dz18P7U1Xqacti3rnuQNLQUR43d4nj9wbAeXNE37SstdC4JUD+/bdZRdvhFzi4G+DW5Ji7ZjJG/xri7f'
    b'tlVbnHuQ+r6GdZ2P9jwwpQPJc0BG61LcOWrK8t/qw6ntBnIcdmKe21ZVD+oSnuBuf93XZUmPvzkfQOapIe9sj+mhy7e9v9oHq324'
    b'Oq2q+unc0UkUph+dj1cQGDfvKHnePlN6wgMCpVvOgxq5p0jJIirCJM12/LSv+3qAY617+LOnpERBFNIHDD1s/fFci8ALNmBBVIFD'
    b'eUpXvrfys9V6kyzFQvXxCAq2rjpyAIq5uILgPvpggUBDC9IUj74HIuk6gfNDcEzo8nK53PEzgkYx1pLz0KoLAw/gxz1FidkmESiB'
    b'ZF8FRmRHQJTg2YEe+m1BUTp2/zj3Q129g3jBV5BYZkHcnA6vYJN2T+S0DRK8kDUyEjZ/nm6E0+BeWxmf9eHud4yPLlsYbvG1I6cd'
    b'mEWYwsZQq921F8f0sOM2oP6dbrnR8lNgCZilGKxWAHKxVOmoD0+SgSGeVJyafW7zf8D1gq0dtngwUh93Vd3AlluwAO9gQRv66C+d'
    b'vMNHjrTvH72lUx9faDc8rjeRtk8/dO3xiSs0qCZnbexdphm5/mPqeUKCFHmHFQ9AxpG8TAxUOAfyWG1hJzoUe8Y5zoCMnT/F42f8'
    b'+HIRYl3m06sVw6cWxAW1tqNocV4o2y+zX9SJlCXekOcgW9VTcbe4VO7MxykqI+LU2zGDxfdjTztrP+nVc2z37QtqxDjwK+lq4oJN'
    b'QiP384k80d+k/Zm8ibbCllQDyr486MPDdEiSg4qCn98JpXX9SVRQOOsj2BypTp6qwcrl8VNUbXfYMtn5O4iLerLxZ3Y6h5KeqgRa'
    b'TjTSPFvZX+6Yv9uTsn0FvrtoPlGPnEXk5zmNohLWhnVd8Bg9Xa0buEK3ROhkKGbetMXzjmtIMp0aPwpDht7w3G9j7/u1g2ukeM6G'
    b'kRHkWVFtNkCGMGOK0cmSl/1l/VLTVxdtZo2ac1VQ6bG8wwAhOBkFUaAZMAarYB2CYoSoGECaHzMzxZZ5G25rB668kQLL5Te4IuKG'
    b'tVp74WispKR7nrI3TAS/IhiCe/A7QMnTnE0eJ8kGnZV0Xe7QnraRRhQ/bwiHW4XsvHGE6I1dsNjBX/upxaImBo1JgI4xELZKWTzw'
    b'mZXJ0Mps5ouHlrWjGQM2uHioLo7G21gqsi1lI3N9aEsKACjvjYtkDkkRh3AUZsUd89vDrZeGpCfGFXiZR/2Ntp8EVbNVFehlrBrp'
    b'q6oTb1jM0LCY4FfGo8Wo9zhB0a7QZ0JuUssNzKkDR0bLn4fujCZT0MgpWIRelMSZdng/hrDHFyQuyk0FMYqQ4q5tTM5bVAjHXXQT'
    b'W+Yr8G7wziUMc3hcoS7ZkJw2YOvp0NWFK9DwugcpbKj42nbjtALsKLMifOB+nZ4iAe8e/dYEOfFuEWyRDU3iVPnK/cCnprlV5Ndz'
    b'wHwhowILowSgfq0hyDoaRGi/GZetwQ5JsypFkcGjA3kTnxF67vQAYmf63muyLrjiqcrp6NaMQYS5DQht1qQ9oW9dwR/c6zTHALow'
    b'+/4mSFUWqgcXThBdxDjhD1LThe1taDVIQP1/5xpQgQja1qeuhjnvbj7gF/KETm18WGFrPPesylUnwo/fsFfqmTw806igIfVp9an1'
    b'8D2DdgmuNKLlIEfELueu/pNpYPi4aVPiOA2yeCYfQIPCMT3AIgnNILwUC4B65EG001flUy7qGuP2ykpFXiUVBKcLfs+AGPpBm3HN'
    b'DEtgo+4Z5GAdo3ExkDv3df+uiwbwdgER+TQD4mXAPswI5gRzFkx5DHtj+FLJrUW+KfKygCWZkaMvNUS7BdWAgCIs/LtNYMwV/tCf'
    b'D8g250PKnY/PmaaPM+EzWQq8nZlIANU5gNIO7hfMcXY7bGAB/7ov2g59AOPtas2yKP1qDc5s2LsF6UrUw7Y841V37WvPYwYIlyAc'
    b'h1+1q0fOkG7K9vi+V9Kn1QKcfRyEjvcdPhLQLuJk3vflVwDEZk6rfmfZDKuyIBbzbqHHQzjxHPdsX47iLPg44kSpyxrm8gr00IUz'
    b'3ikH4Wja8HtM1vt9h0lSzxIuTk/Ux6r95GygLxQ35/T7E2jAs6A73ChszHTDybVxSiot0hBgdK5bzhAMCxl1rSxISW4cPjaIh6De'
    b'Eg9LW1yVAQNLJ9ph8EZA89ySDqRW1OKpq8sd/p8LZ4YRWAsePx+OPWZ8wOc+egi7q27piO9B5CEUhxElB4AiBbEOwvMokkkAoPON'
    b'575VB+eNsjkQloJTnPpk8Bpy6um2p2AbyTCCE+mO8QLQbbEVQNPf2zOAjfqNlsbiw/4uGdP8enxFavR1YbuuH9xiXzegICzZyIRn'
    b'izcvg6n0++w5FHykSob3gaKsBW2AVfPcR43ZczbEP9EdupqqgYCXpyB3Cg8/d/bWWGQRZGEQxaZfT4PRE5QxjauI8QkZxDC/sECY'
    b'0l9qR9hucwoCB2E/H8tJJ4du5D9YogPwJiIc0DBPnEtksrv2CaMHDX+YVnTDjWhQBFGUrBZhGkZxstz9DvpS0ret62uUWmISsOoH'
    b'8gSXj5PuiFlIsonLRPKp8uiG6dyne9yXDOq4OKKYc1snuKHkEaP70iS8xjNLlCDYW+Q58SqaJPoNCoilsMKOrrJ4k+YhPAs45tmi'
    b'69I+cnuo2grpazSDafdumoVm5r2sO+5IttxYXUkjSrrAZJqpyNseazMZ/HQMf27BBK7N06b1pwmvdLrJVA/P+QZYhhuz6aM4yA16'
    b'iKuKvXEuS7ibjAeRRYH5IjJSUAtCJko0cwBSATZ5VXo34i3F1oRZ7CfEkvOQrhSNO0NkJrKbE6zr1gMq18OYiAXKaF4Z6YSI10D0'
    b'EMHPsk0OIPXUuadGTVKql8WMq7gtkfhmmf/gZb/yIybKo1UW5SVlyRNBow/RTMOKRLsXlkVwaVVhnAxDLqZWUVMwlf+sPspThezR'
    b'BYkBJ+T8KipyqJt322157H7hefJW984HXxHOGUEw4mPQ4kpsM/1YRaRMNzv+1S0J2ImuAxZETigHBR/WKV9cfz5NyowW86k4k12h'
    b'PEJVVWEhJ0J4lfoZxI/GczE//zN917J1/qiBiyIsw7KUGhoyDfV2ih+WJmDBzRoKz12wh1dPH4NwNQEgADsc7bBU15iIiD3GaXWH'
    b'evTsmZHGC+Iwi0y592fPcykvacWTOHaTYBhytE+LqiSblEYYIKL4gURxBGYeWpg2jnSNsouCHUBTmBQpLuArqDFJBEh0Ri6Gyrc4'
    b'lhjys6KciarGaBGv25/XCCIbuPkkcZEFiZH3MQ6ca8iOWWAFA0VXMBDgHdOEaIKQhF4USlPCsi9fR3zqZhO4ug2M0iDxSLBaFAkh'
    b'VcXTILSseVTGgfQXgwM1NECPvgo235dTTUS9334g3YAs/nLcbESriUAQrBSArDCTs5+Xc8ayiu4sZXjHs52BCPnvzfvagcns+Gzz'
    b'2L60zDVPa8/zg5vY4iq/kBww6gBcDdDc9vAcVVl3h420mcgAiUJBsF4930Xk88yoUP0N6zQSPArYMgcy09nn/Q4qCxQlF6znW4Gs'
    b'jR0Z6DXBg2intxmnO9QBwxfGC2RFqieXQ8WFxWVIA50a0ZjDdgEERbbBT/5PrFYn/gQWOIKHGisaZmacFEi5Leuu7gt6b2zs/xSM'
    b'0V9SQVQjLF80j/52ppG0rt0fCIa3FgR9AaN7wj43lzdvqBnN2ADdMpbRUQGWecECguIMSgANEL94fmfhE7NFM0co8LowgcwSOR/g'
    b'ZMVSc6bZYucipLE/T8GZGTbNZu3ubfua+r7CdOVjp04Qr9Z+rHd+pcH35djvBTHY0jjUryUZiAv3ULQH+nNF6ua3q+eUCENFyNEm'
    b'hFP+E0T7UbrKvFUSfJ1mR5aBMc0rGwQzVmKOMM2EbPzJXwfBff2ASufflcYejQkaZ5aja8CQGU3VEzk/0RHqmRVbiDHSaGNx63IZ'
    b'DlcDLrh8rdqEDFK3PVtEb9Kn9Hkw8+AAu/tx7VzRiTG9ILoQRXrB5aki3n4SG+ep4iqqPKXBhH1CA/j3R+xVwavrrI0UdySGAyPO'
    b'vi8TL7eTjU+zuhs3VqEVpk24wzkJb3uuAYOAVR/eIQAjrGZis9lGz8U8O6suPboWtXy6EF6fTeT9YbeiTd+35/HE6hvGNUs3mXqF'
    b'NIP/xTwtO8Eq3ZuyQviCTzgQIH/EnMyhjeibHwdp6ouubRqAoKOh8OIwIQ6vdCbjdmhwLU0Sc3zIe8uMbKZoQISwS4jRuC7sast/'
    b'fIrCPi1ZEMYuidGU3eNo5sZHKhgABOCk7sKrEAzw2SRHIhs1qcMXEziY48mtP3Ed4Unyr2E9j2JO19zqSt00SpK0NOfaE6JaUQPi'
    b'3MB0H1nmbVIzauX9YkEY+XEYTjvt60GC/0Pd9/Lz8XzIaXe7FKWEsIFn7RdUd5pyRWnlV9FF2Xj8qcjggNnFoENXHdNCTCYosWfL'
    b'RwqmZPm0tTVbbu2RsyYXzYThP91JxxLEUUqSIo+9kWidwrvzfnkOJshXt+Ad2XqJ324krgRqidqWYukU+FIbcKpAtvS+NohZG4Wm'
    b'bKUfB/4d3szS2mM7Sz4JZAKRg4TjG6FIunhZFrCqrliRbqgHAF/DML5fzjKlqRfnm+Ry7/K57pcFdMca/Rjg/qt9l9ksJsRStraF'
    b'iM+v9YZNzgJilYvsQpnLIWaHzMYatYloypHzm82Yt2dkfL3o6seYSQmz70r+zF5yRSyMdb6Rrac94mBLFVFN7sVmdhIkgNDEorZR'
    b'EHtxYZH1eUJK2d6Ca2bbo0OXljrypg5UFfng5zmy0feq6qeCnHiXw9WW6oz1dGGJyZsC8DCKwqjUoa5X+bQoN5PfFaVmnQHGXfuT'
    b'yIECnJthRAOsZ15xTTLboU/Wm1JZ5mmEpSIIQvHCt59iLfAWljDmhlC9Fm4uyfH9dU87qlP3FUlMYyORG2FbMwLCcSS9lcxV+02Y'
    b'sfJutgzN87Iq/ddTCWbRypKZyEn5BK4ANHIlPp8IuntJYSCSNl9org1Psx5trVqWWisTCiX6WWwheByHZZjqJjrzC59etEPcbCJL'
    b'ozTWl/H9IAmxhquFPyrav3yr2na4B33dEe+ZCZ2yPsxubbwKZD5rDVOpGF/1WsDJc5rqDjTzLnKeRLZzppgvhwEjaIeCd1k3LSkZ'
    b'E86KTCQeD/z/eKBlTR7BzVW060EcARRj2qoVr5i5/Bdscluy10TRY1CW4MBX1x7lK2PwIznWB745/gqIEWL2jL+XgZmaCzz8x2f6'
    b'zt5e6B0556Pq2gNEZvLVt8QWlf/vI3sPyUE/IGf6ykQGvC7fxuNMFa0NHpRTvuWvuk4vafJWFTiS8ibX2No1vTgku6WmIWIG02wV'
    b'W1cSexavWusn0HoIuHu3kJ5G10nnWV+d9Hlm3h47jmW/yX9NbQ2yBZItPr19psMAaQMv1vfCAgXS89fYYKmRm7cVKjIeIZPUYmaA'
    b'QRPP6NCPtevRW5k0bntsaf1NGU05eXBzURryx9hZR2WSSZ92NnsXo7ucLxdpzeiJsZKlSOKZofqt7n61H1m7vuAzabX6TXCEVvFl'
    b'QsiK1GrHy21PiNtrNWyjEf7TCg36aUROslCD5+G1Gn6q67W/69mUi6jfqZ17F3v6HexbseNu1PW/UkkUaFc9Jg/RuBYr1Rvjroya'
    b'oprXH+8humJBWDn/mgURgoDvQU1bslddDPWweMVxZxGwelIieWeH0bih67LhGYU1ulheBlIzH2r9QRYJTbyqqpCsYeqtFuJFpotd'
    b'1aQx8fRXnRzzdRZ9J0PV1Aez+XtENqKvNGHfV0D2pbnUG5xlUXbWTKwzZDJCPIOfaDeiPWpZIbC9J4W3rbYjy1TEFUSEmQns79Zb'
    b'aI322IC/03IxWk9XWpuphbMWczC6LmtpRsQrfC97Ndt8t8UiHFPpWQLEy1ROMMicJf4tsqbk4I23/WLdQmCK/rr9MEX1mn6FPF4Q'
    b'ijulu8ekgZKrnngRRXPpNvLJ0+Qwm369mTO0dYky4vRE20ieNXGmvuBnEUcFeOgpjqs+kYP/KbIVaQo1K8Cvx8wimDOmorcEdVpk'
    b'O3P8n8TZ3jiBW4FZc8GF/ZsfPPS5Ygr8lEcGFn8STmD6ikX37ZZc9wgj2BQvgMf6Q2rcesuoj45HM+YGQYo6XgU4TJxGj/8JEDLe'
    b'QlGrGQrPrsRT/Cvn4I/Vj1Hsf4wN1FMQpf/TG2pB1PiF16wAQu/JSw1hIUIk9d/suHz7f1BLAQIUABQAAAAIAAAAIVwAAAAAAgAA'
    b'AAAAAAAJAAAAAAAAAAAAAACAAQAAAAAubm9qZWt5bGxQSwECFAAUAAAACAAAACFcVn8RczkFAABDDgAADAAAAAAAAAAAAAAAgAEp'
    b'AAAAYW5hbHlzaXMuY3NzUEsBAhQAFAAAAAgAAAAhXMul8N2+DwAAdyQAAAsAAAAAAAAAAAAAAIABjAUAAGFuYWx5c2lzLmpzUEsB'
    b'AhQAFAAAAAgAAAAhXPvIfdP6IAAAB2sAAAYAAAAAAAAAAAAAAIABcxUAAGFwcC5qc1BLAQIUABQAAAAIAAAAIVy9tgB4mWQAAPhk'
    b'AAAUAAAAAAAAAAAAAACAAZE2AABhc3NldHMvc2VvdWx0ZWNoLnBuZ1BLAQIUABQAAAAIAAAAIVyIzfZwFQoAAJQgAAAOAAAAAAAA'
    b'AAAAAACAAVybAABldmFsdWF0aW9uLmNzc1BLAQIUABQAAAAIAAAAIVxSYzxepA4AAGAqAAANAAAAAAAAAAAAAACAAZ2lAABldmFs'
    b'dWF0aW9uLmpzUEsBAhQAFAAAAAgAAAAhXO7uH81hCgAAkh8AAAgAAAAAAAAAAAAAAIABbLQAAGZsb3cuY3NzUEsBAhQAFAAAAAgA'
    b'AAAhXNyUZ5aJEQAAPCoAAAcAAAAAAAAAAAAAAIAB874AAGZsb3cuanNQSwECFAAUAAAACAAAACFclyok/DUKAADBHwAACgAAAAAA'
    b'AAAAAAAAgAGh0AAAaW5kZXguaHRtbFBLAQIUABQAAAAIAAAAIVxfh1+0mQQAAFYKAAAMAAAAAAAAAAAAAACAAf7aAABpbmZlcmVu'
    b'Y2UuanNQSwECFAAUAAAACAAAACFciVmo3ZwLAAAWKAAACAAAAAAAAAAAAAAAgAHB3wAAbGluZS5jc3NQSwECFAAUAAAACAAAACFc'
    b'PqPStfoDAABuCQAADAAAAAAAAAAAAAAAgAGD6wAAcGFpci1tYXAuY3NzUEsBAhQAFAAAAAgAAAAhXH4tDcMWBQAA6g0AAAsAAAAA'
    b'AAAAAAAAAIABp+8AAHBhaXItbWFwLmpzUEsBAhQAFAAAAAgAAAAhXGB7of8bDQAAITUAABAAAAAAAAAAAAAAAIAB5vQAAHByZXNl'
    b'bnRhdGlvbi5jc3NQSwECFAAUAAAACAAAACFcLbDLr4cMAADXIQAADwAAAAAAAAAAAAAAgAEvAgEAcHJlc2VudGF0aW9uLmpzUEsB'
    b'AhQAFAAAAAgAAAAhXBiPfsY6IgAA21cAAA0AAAAAAAAAAAAAAIAB4w4BAHByb2R1Y3Rpb24uanNQSwECFAAUAAAACAAAACFcZrCX'
    b'NrkEAACgDAAADQAAAAAAAAAAAAAAgAFIMQEAcmF0aW9uYWxlLmNzc1BLAQIUABQAAAAIAAAAIVyl5x5HHw8AACQkAAAMAAAAAAAA'
    b'AAAAAACAASw2AQByYXRpb25hbGUuanNQSwECFAAUAAAACAAAACFcQp9TqZYUAADlRwAACgAAAAAAAAAAAAAAgAF1RQEAc3R5bGVz'
    b'LmNzc1BLBQYAAAAAFAAUAIAEAAAzWgEAAAA='
)

if __name__ == "__main__":
    main()
