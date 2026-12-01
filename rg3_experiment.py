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


def prepare_v6(raw_path, target):
    """2026-12-01 수업 코드의 df3 생성 부분. 원본 29개 후보 수치 열에서 행별 IQR 이상치 4개 이상을 제외한다."""
    import numpy as np
    import pandas as pd
    from tempfile import NamedTemporaryFile

    data = pd.read_csv(raw_path)
    if not data["PART_NAME"].eq("RG3 MOLD'G W/SHLD, RH").all():
        raise ValueError("v6 원본에서 RG3 우측 몰딩 이외의 품목이 발견됐습니다.")
    data = data.fillna({"Reason": "양품"}).replace(["", "?", "--", "NA", "nan", "Nan", "NaN"], np.nan)
    data = data.drop_duplicates(subset="_id", keep="first")
    data = data.loc[:, data.nunique(dropna=False).ne(1)]
    zero_or_missing = data.replace([0, "0", "0.0"], np.nan).isna().all()
    data = data.loc[:, ~zero_or_missing]
    metadata = ["_id", "TimeStamp", "PART_FACT_PLAN_DATE", "PART_FACT_SERIAL", "PassOrFail", "Reason", "image_path"]
    numeric = [
        "Injection_Time", "Filling_Time", "Plasticizing_Time", "Cycle_Time", "Clamp_Close_Time",
        "Cushion_Position", "Switch_Over_Position", "Plasticizing_Position", "Clamp_Open_Position",
        "Max_Injection_Speed", "Max_Screw_RPM", "Average_Screw_RPM", "Max_Injection_Pressure",
        "Max_Switch_Over_Pressure", "Max_Back_Pressure", "Average_Back_Pressure",
        *(f"Barrel_Temperature_{i}" for i in range(1, 7)), "Hopper_Temperature", "Mold_Temperature_3",
        "Mold_Temperature_4", "est_shear_rate_s_inv", "est_viscosity_Pa_s",
        "scn_vp_fill_set_pct", "scn_hold_pressure_MPa"]
    text = data[[col for col in metadata if col in data]].astype("str")
    values = data[[col for col in numeric if col in data]].astype(float)
    lower, upper = values.quantile(.25), values.quantile(.75)
    spread = 1.5 * (upper - lower)
    outliers = values.lt(lower - spread) | values.gt(upper + spread)
    frame = pd.concat([text, values], axis=1).loc[outliers.sum(axis=1) < 4]
    with NamedTemporaryFile("w", encoding="utf-8-sig", newline="", dir=target.parent,
                            suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        frame.to_csv(temp, index=False, encoding="utf-8-sig")
        if not target.is_file() or target.read_bytes() != temp.read_bytes():
            temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return target


def prepared_csv(dataset):
    """v6 원본이 있으면 최신 전처리를 적용하고, 전처리 결과만 있는 제출 폴더도 지원한다."""
    current = dataset / "labeled_data_v6_20261201_df3.csv"
    raw = dataset / "labeled_data_v6_20261201.csv"
    if raw.is_file():
        return prepare_v6(raw, current)
    for path in (current, dataset / "labeled_data_v4_261129_RG3_RH_df3.csv"):
        if path.is_file():
            return path
    raise FileNotFoundError(f"v6 원본 또는 전처리된 RG3 df3 CSV를 찾을 수 없습니다: {dataset}")


def ensure_split_manifest(dataset):
    """df3에서 세 분할을 재현한다. 기존 분할표가 있으면 제품별 배정을 검증한다."""
    from math import ceil
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split

    source = prepared_csv(dataset)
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
    from math import ceil
    overview = analysis["overview"]
    if overview["total"] != overview["pass"] + overview["fail"]:
        raise ValueError("전체 제품 수와 양불 수가 다릅니다.")
    test_count = ceil(overview["total"] * 0.30)
    for r in [*sensor["runs"], *vision["runs"]]:
        if not (len(r["ids"]) == len(r["truth"]) == len(r["scores"]) == len(r["pred"]) == test_count):
            raise ValueError("시험 결과 개수가 맞지 않습니다.")
        truth = dict(zip(r["ids"], r["truth"]))
        if len(truth) != test_count or set(truth.values()) != {0, 1}:
            raise ValueError("시험 제품 ID 또는 불량 수가 다릅니다.")
        if truth != cohorts.setdefault(r["split"], truth):
            raise ValueError("입력 방식별로 짝지어진 제품 ID·양불 판정이 다릅니다.")
        if not all(0 <= v <= 1 for v in r["scores"]) or set(r["pred"]) - {0, 1}:
            raise ValueError("예측 점수 또는 합불 값이 유효하지 않습니다.")
        key = "|".join([r.get("imputer", "image"), r["split"], r["model"]])
        expected = {k: 0 for k in ("tp", "fp", "fn", "tn")}
        for y, p in zip(r["truth"], r["pred"]):
            expected[(("tn", "fp"), ("fn", "tp"))[y][p]] += 1
        entry = analysis["runs"][key]
        if entry["counts"] != expected:
            raise ValueError(f"시험 집계와 결과 해석이 다릅니다: {key}")
        if "byProductionMonth" in entry:
            monthly = entry["byProductionMonth"]
            if ({outcome: sum(group[outcome] for group in monthly.values()) for outcome in expected} != expected
                    or any(not re.fullmatch(r"\d{4}-\d{2}", month) for month in monthly)):
                raise ValueError(f"생산월별 집계와 시험 결과가 다릅니다: {key}")
        if "trainingFit" in entry:
            fit = entry["trainingFit"]
            good = analysis["overview"]["pass"] - expected["tn"] - expected["fp"]
            bad = analysis["overview"]["fail"] - expected["tp"] - expected["fn"]
            trained = fit["counts"]
            if (trained["tp"] + trained["fn"] != bad or trained["tn"] + trained["fp"] != good
                    or not all(0 <= auc <= 1 for auc in (fit["rocAuc"], entry["validationRocAuc"], entry["testRocAuc"]))):
                raise ValueError(f"학습 원본 집계 또는 ROC AUC가 유효하지 않습니다: {key}")
        if "imputer" not in r and (len(r["regionEffects"]) != 3 or any(
                len(row) != 4 or not all(0 <= value <= 1 for value in row) for row in r["regionEffects"])):
            raise ValueError(f"이미지 구역별 점수 변화가 유효하지 않습니다: {key}")
        if "defectRegionScores" in r:
            masked = r["defectRegionScores"]
            if set(masked) != {uid for uid, y in truth.items() if y} or any(
                    len(scores) != 12 or not all(0 <= s <= 1 for s in scores) for scores in masked.values()):
                raise ValueError(f"불량 제품과 12개 이미지 구역의 점수를 확인하세요: {key}")
    spatial = vision["spatialControl"]["splits"]
    if set(spatial) != set(splits):
        raise ValueError("CNN 픽셀 배치 대조 실험의 추출 방식을 확인하세요.")
    for split, cohort in cohorts.items():
        control = spatial[split]
        if (len(control["permutedScores"]) != len(cohort) or
                not all(0 <= x <= 1 for x in [control["originalAuc"], control["permutedAuc"], *control["permutedScores"]])):
            raise ValueError(f"CNN 픽셀 배치 대조 실험의 시험 결과가 유효하지 않습니다: {split}")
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
        raw_path = prepared_csv(dataset)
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
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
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
        table = pd.read_csv(prepared_csv(dataset), index_col="_id",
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
                    records[uid] = {"number": i+1, "reason": row.Reason, "image": f"assets/products/{filename}"}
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


    def fit_scores(images, y, fit, evaluation, model_name, seed, region_effects=None, defect_regions=None,
                   pixel_order=None, error_mask_counts=None, threshold=None, translation_check=None):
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

        def classify(batch):
            if pixel_order is not None:
                # The same permutation moves complete RGB pixels in every augmented or test image.
                batch = batch.flatten(2).index_select(2, pixel_order).reshape_as(batch)
            if model_name == "cnn":
                batch = batch.contiguous(memory_format=torch.channels_last)
            return model(batch).flatten()

        model.train()
        for _ in range(EPOCHS):
            for indexes in epoch_rows(positive, negative, sampler).split(BATCH):
                inputs = augment(fit_values[indexes], transforms)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(classify(inputs), labels[indexes])
                loss.backward()
                optimizer.step()
        model.eval()
        scores = []
        # 고정된 시험 모델에서만 입력 영역을 가린 뒤 점수 변화를 측정한다.
        # 모델과 문턱 선택에는 이 값을 사용하지 않는다.
        changes = np.zeros((3, 4)) if any(a is not None for a in (region_effects, defect_regions, error_mask_counts)) else None
        if (error_mask_counts is not None or translation_check is not None) and threshold is None:
            raise ValueError("영상 변경 전후 판정을 비교할 검증 기준이 필요합니다.")
        flips = np.zeros((2, 12), dtype=int)
        with torch.inference_mode():
            for indexes in evaluation.split(BATCH):
                inputs = images[indexes].float().div_(255).sub_(mean).div_(std)
                original = classify(inputs).sigmoid()
                scores.append(original.numpy())
                if translation_check is not None:
                    # Move the test photo two pixels horizontally in each direction. Replicate
                    # the edge pixels so the new border does not introduce a black stripe.
                    margin = 2
                    padded = F.pad(inputs, (margin, margin, 0, 0), mode="replicate")
                    width = inputs.shape[-1]
                    left = classify(padded[..., 2*margin:2*margin+width]).sigmoid() >= threshold
                    right = classify(padded[..., :width]).sigmoid() >= threshold
                    predicted = original >= threshold
                    changed = (left != predicted) | (right != predicted)
                    good = y[indexes] == 0
                    translation_check["pixels"] = margin
                    for key, mask in (("changed", changed), ("goodsChanged", good & changed),
                                      ("falseAlarmsCleared", good & predicted & changed)):
                        translation_check[key] = translation_check.get(key, 0) + int(mask.sum())
                if changes is not None:
                    height, width = inputs.shape[-2:]
                    defective = y[indexes].bool()
                    defect_keys = indexes[defective].tolist() if defect_regions is not None else []
                    for row, col in np.ndindex(changes.shape):
                        masked = inputs.clone()
                        masked[:, :, row*height//3:(row+1)*height//3, col*width//4:(col+1)*width//4] = 0
                        masked_scores = classify(masked).sigmoid()
                        distance = (masked_scores - original).abs()
                        changes[row, col] += distance.sum().item()
                        if error_mask_counts is not None:
                            before, after = original >= threshold, masked_scores >= threshold
                            flips[0, row*4+col] += int((~defective & before & ~after).sum())
                            flips[1, row*4+col] += int((defective & ~before & after).sum())
                        if defect_keys:
                            for key, score in zip(defect_keys, masked_scores[defective].tolist()):
                                defect_regions.setdefault(key, []).append(score)
        if region_effects is not None:
            region_effects.extend((changes / len(evaluation)).tolist())
        if error_mask_counts is not None:
            error_mask_counts.update(fpToGood=flips[0].tolist(), fnToFail=flips[1].tolist())
        return np.concatenate(scores)


    def spatial_control(images, target, groups, runs):
        """같은 CNN에 픽셀 배치만 바꾼 뒤, 같은 시험 제품의 임계값 독립적 판별력을 비교한다."""
        order = torch.randperm(images.shape[-2] * images.shape[-1], generator=torch.Generator().manual_seed(SEED))
        comparison = {}
        for split, column in SPLITS.items():
            train = np.flatnonzero(groups[column].eq("train"))
            test = np.flatnonzero(groups[column].eq("test"))
            original = next(r for r in runs if r["split"] == split and r["model"] == "cnn")
            if original["ids"] != groups.index[test].tolist() or original["truth"] != target[test].int().tolist():
                raise ValueError("CNN 대조 실험의 시험 ID 또는 양불 라벨이 일치하지 않습니다.")
            scores = fit_scores(images, target, train, test, "cnn", SEED, pixel_order=order)
            comparison[split] = {"originalAuc": float(roc_auc_score(original["truth"], original["scores"])),
                                 "permutedAuc": float(roc_auc_score(original["truth"], scores)),
                                 "permutedScores": scores.tolist()}
            print(f"{split} CNN AUC: original={comparison[split]['originalAuc']:.3f}, "
                  f"permuted={comparison[split]['permutedAuc']:.3f}", flush=True)
        return {"permutationSeed": SEED, "splits": comparison}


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
                effects, masked_defects, flips, translated = [], {}, {}, {}
                scores = fit_scores(images, target, train, test, name, SEED, region_effects=effects,
                                    defect_regions=masked_defects, error_mask_counts=flips, threshold=threshold,
                                    translation_check=translated)
                pred = (scores >= threshold).astype(int)
                runs.append({"split": split, "model": name, "ap": ap, "threshold": threshold,
                             "ids": table.index[test].tolist(), "truth": labels[test].tolist(),
                             "scores": scores.tolist(), "pred": pred.tolist(), "regionEffects": effects, "errorMaskCounts": flips,
                             "translationCheck": translated,
                             "defectRegionScores": {table.index[k]: v for k, v in masked_defects.items()}})
                print(f"{split} {name}: AP(val)={ap:.3f} TP={int((pred*labels[test]).sum())}"
                      f" FP={int((pred*(1-labels[test])).sum())}", flush=True)
        payload = {"runs": runs, "products": products, "spatialControl": spatial_control(images, target, groups, runs),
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
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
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


    def month_totals(df):
        months = pd.to_datetime(df.TimeStamp, errors="raise").dt.strftime("%Y-%m")
        return {month: {"pass": int(group.PassOrFail.eq("Y").sum()), "fail": int(group.PassOrFail.eq("N").sum())}
                for month, group in df.groupby(months)}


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
        production_month = pd.to_datetime(rows.TimeStamp, errors="raise").dt.strftime("%Y-%m")
        by_month = {}
        for month in sorted(production_month.unique()):
            mask = production_month.eq(month).to_numpy()
            by_month[month] = counts(y[mask], pred[mask])
        return {"counts": counts(y, pred), "byProductionMonth": by_month,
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
        # Compare the fitted model on real training products with held-out fold predictions.
        # The fitted model sees SMOTE examples during training, but none enter either evaluation.
        x, targets, original_train, _ = api.fit_preprocess(raw[train], raw[train], y[train], method, api.SEED)
        fitted = {model: api.train_classifier(model, x, targets, original_train, api.SEED)[0]
                  for model in api.MODELS}
        return result, fitted


    def describe_validation(api, y_train, run, scores, fitted):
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
        return {"validationAP": baseline, "importance": importance, "secondaryAdvisory": advisory,
                "trainingFit": {"rocAuc": float(roc_auc_score(y_train, fitted)),
                                "counts": counts(y_train, fitted >= run["threshold"])},
                "validationRocAuc": float(roc_auc_score(y_train, scores[0])),
                "testRocAuc": float(roc_auc_score(run["truth"], run["scores"]))}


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
        df = pd.read_csv(prepared_csv(dataset), index_col="_id",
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
                               "byProductionMonth": month_totals(df),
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
                    validation, fitted = training_interpretation(sensor_api, raw, y, train, method)
                    for model in sensor_api.MODELS:
                        trained = runs[method, split, model]
                        entry = describe_test(trained, df, missing)
                        entry.update(describe_validation(sensor_api, y[train], trained, validation[model], fitted[model]))
                        bundle["runs"]["|".join((method, split, model))] = entry
                print(f"{split} 검증 변수 중요도 및 오류 분석 완료", flush=True)
        for model in vision["runs"]:
            bundle["runs"]["|".join(("image", model["split"], model["model"]))] = describe_test(model, df, missing)
        dest = output / "data" / "analysis.js"
        with NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=dest.parent, suffix=".tmp", delete=False) as stream:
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
    parser.add_argument("--dataset", type=Path, required=True, help="v6 원본 또는 df3 CSV와 images 폴더가 있는 위치")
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
    b'UEsDBBQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAALm5vamVreWxsAwBQSwMEFAAAAAgAAAAhXG64x3sRFQAAcDcAABEAAABhbmFs'
    b'eXNpcy1jYXNlcy5qc61bbW8bR5L+vr9iMofNDJdjStogH07SUDB859sAGyewbxc4EMRhRA5Fbvh2M0M7PkcAbTNZxZbXsiPZkkMp'
    b'ElZeW4F3w5XkWMYqu8D9lPvIGf6Hq6runukeUs4LDnDsYU91dXV1vTxVPTHNjGbntRs/0zS947uaH3i1UqDP/QwGSq2mH2iuX3La'
    b'rmZrgftxgLRXgKS5ZOLPTM5z23Wn5JpThbfn87pRnFqytFIVycwb+tv6rP6202jP6ZY+j8/1AB/z+LiEj4ZuwON/dVo0buD4P73z'
    b'z3P6cqFULWYyJEWl0ywFtVZTW/JqZbPqOmXX8y3Na12Dv+vOolvPkPia5rlBx2tqxnzgLNZdzfFqzjkisHUjSw9ZQ8/PB8gD/vHy'
    b'RpazyzWctlm18zC1qvmlVtu19VKrriNF1pifCqp5I5P7XavWNA0jk6XVNA1feHl8yxgutsrXYQZKRgxLbr3uE1MvLzGG98iY3ham'
    b'i4K/4Ap6xzc5v14Dvc5kiNVVp95xiVUZKOkXzSsrcjGB0iMkFvyLSskbc7DMsqxWWKfsmh+517k2LS2oBXXXwuMP3Gbgj6nXd9nM'
    b'Ut3xfVsHLZcc3z3XdrxA18pOIP1GzQNr0Dt7AbS0nnoi1XdgU7QqCky/xOI4wNcTssvCN1plt/6h16rU6q7pdZqW1nQarpCYG3Az'
    b'8K6D/V6rNcuta7nL//bOf56/dP7X/3HlvSs5mOIXCvB3rtZodwLX0z75RNNrDWfJ1cHGYNxv12sBe6TFiky5+id6pjgnrXIjaFta'
    b'Bf8DIYLmMixIC+dKrQ7sY05W4Y1YUosRwQxlNvw7M6v98hdBe8rEv7MV+NPMLMcKYGuSbJeAjQ+r3fAc2F9jVg/vPo9W+tFOL9re'
    b'hE341/3AbThBrTSrD496o89e4mDgwUil5pZn9ejk5WhrXSfmjG/DdZrAkczMR19mT+Ds5Q7YpBm0AqduXc3YeXrKXrWmM1Ocpu42'
    b'l4Kq6rmtq653teZeM9WDqTiNWr1Gwjfda9r7YOcZboS+faMcgLyHg2h3I7y1Gb441i2vApvb6Yf39kf3X4S7K9Gd/dGdE91q1Nuz'
    b'+vu//lC3Ss3mrH7h0iW2GZCg5WkmWwxUrrUqWiGXy0mGcOVfL1354DKZgaW++e17V9774BK9KQqxheB4crYpWc2CPvr0HhNHgyAW'
    b'bR+H35xEz7qanmFm7hcSA5rjvGoVzXxL6CBXdXyTbDcT6yXnuwGNWYViZk6RoM1M3h6zf2IhaDlVzumU7GRrl1slJM3gsKCMl1zi'
    b'S2Zy7Y5fNTkHznFZOjyyPd/+YPF34J058HHfTMwxI3sG2OVHbtk+73nO9VzFazVMsZplFmh7fBVQtJ1XNb14/QoytdlqFArp0c6L'
    b'OTn4G07AbMNQLnZY22ZTMim9VWZszpJ4LXmtDkxEe2fPNEqsKjOZ9GRU4w+cDaTSdOH2ymatyowFZBZOvzgzS1xgUfp9vlNiA8iH'
    b'2/JyJue3vMA0HWsR9LSYYxPPOfxB0TlFsA+dmofONa48U2iZRzf0G8UEJBNGd8qAlpvls3RscWboh2dxQfd8Mxe+SWUbfhuilFNX'
    b'gzf3TP7uAiQKr1VnzPy5tIVy3/BtZoW5St0JMNBU7Hwl9702pCdxUlclW3T94LcOpDIHI5yNOd/OU+YXQZIdk0P8nHbeXuRPC87s'
    b'osIKgZSt8jMV2cfE41FHlahdbQWtH8rnrYmM4oDtuY4Ps+kwITlVa0vVdAx0PwZgh4plRD9Sl3OTeNmC54/RoabVXcxYQbVVJsxS'
    b'rtGJ8LQWfQt/+rocc/kqigLizckhHpIQutasPrr/+fDV7nDwEHKNW67hULT/INrYoqHAc910qqrXmq7jAVlvd7S5MXqyOnzVFUmJ'
    b'L8LkzNq69j+vND1LCxYmyFbM6lq42o1eb+rJfNwHnor29tuaPIfyASrbq+jypmKUwhyes162pblzY8SM2Xi2pHGATZyLxXjikuPg'
    b'SOaHirLPRmEpduVAYafgKCWs6kzp4bOV8O6+NtrYiu681KLd/ujhSrTd0+BVtPMg6vfCvb4WfvdgeLRracPBTS38tjc8GUSP16Ie'
    b'vHjdG75cG23salHvFAbC+z0t2j4Nv+2Gz1ZxGjAN7+IKOY2tB2dGisgByACn48AnK8kHJdVw0AcUpkWbK9HJHkrDTCm8BXGxiwKx'
    b'NYS4j9dotWc74Z11bfiqH73eYtNvjh49hWCqRfu96NFx+MWfhSzDAVAAzsgmFqWLLX27En71ObyKLR6ApHgENDkuKrB/oMmGjGLo'
    b'WTw3nIskljaOwBiVtAgShk9PtWjw92hjM9GcZMDLKX+rQKoKYnNkyBkMAhKe0yy5UCYlU5mv2zQjBwcQOOc/zE9Lm1nQdNLV3mD4'
    b'12OhjK+fh/dOcHg46EY7T0HJfyCiwQkYxGijD+MPmSZZwWsy/qzABJ3ufCo2Ia00C2o77EZ/2maroCKY+WiMIx1++KQf7r7CgeQc'
    b'R1sb0fZJuLaJuTHauHOWmoRy0qqBUFprQhV+sRYs5LxWCQCDhSi9Vk4RXo1zwWWiSrNuQPqsxjAO50DyNlUei9chg0BARi7vIz0W'
    b'STeWMyLUmwWrhNCthGdfAtPKT2fS65SczlI1sNlyDAck0ypNCFnTgP0bNd8HqDiZKmgT1eQgyPjjE+OhBj8eKZjlQDzVs5c6jUUQ'
    b'nU0D8+Ll9rsZPOsv1xPn4RQzxdiw4ZDRmh6sadHOHhwcBRRd9SbOnsnyJvacAthXmmn24WdfREf7UuAZ3XkNrqlFt7ejWwNgg9Y1'
    b'PHpJY8zYIcIMX76AyEb2dzgYHp1ChNGiFQgiOyvf44lUkAiFsh3kav5FMLQA3SHITBonA6M3QHGOfuWnczOq/rnL6jw4n//NBdg6'
    b'0OeC1sXax27Z/CXoBaLyy7Vo8Jx5FCcihgoZRc3bK0nIRHdjm9bCO0/DXXKw8NFzCJTR3uob97ysQSJzJVG5oBNTKoBkXY0yAI0x'
    b'ZES3XkTPIF08fhF+9UKDTAO5Og47g3D9AMb2h0ffIRq+tamNHvTDA4g8O2vDl38WARyOPHr0AM8Pg2YisxpsFDxN0YaWpsSC8WWf'
    b'ktzoD6fR0RrlOC4M5pDbnxP3vcFo4wD+jCtFOf6JGgCAPxFVOMGvnHpF0ZpfwqwYRwjfqoEP+3k79y5yf0smDbxOUC3Uipm4d5Dw'
    b'T+O1oApcq616eZ4xitNZO8+EUMVLMALX12j9u+jTLlcLRwzh+oC0RrY52jgme2KnMtrejZ49ICxAMyB3aOFgPeyu4gmif77eHXcu'
    b'jUHPOOd0hbsPD78LjyADAerY7yLX8NZfhoerLI7AGo8eMIvmhJRCd9aiP55q4e3Jziu77/hmSXryhlubo9tdzOloM2/Y/EEcamiu'
    b'vO27L8LtUzA93LlitKSeQzAyQC5HBBkwWYIbHm6GX4Hogy9hc+EX+z80EIl/x4P2T8A4MaxRAEq8ZoxUkkjOTkFh2UxYtieyrLDU'
    b'oB7dpDNbVuusNsDbwGRtV15sqbVW3HMt167m58tBPm6bzk/Br/lyOT8PdVWruQRveCWGlQS1Tdm4Nu83nHo9z5CndnFGiylZ4yCO'
    b'ru9IkBDn07R5qLPlVu+16nU9P7+YB7OK+rsQlOanFrHprVSMtAmSASbnQdQy/gVbMMYbSaVqy3eb7/H2q639P9dcBSyvlXpqrGj+'
    b'FTaysAN5xQ1MGmH05SR+1coUwJKXImhhEEpG21C4YiRTmxhVB4ZpkUSWcd7xO5l1PMg5x8shO+oZQvJVAyfXKvZcnSXXTqj92n+7'
    b'kLXMmenpXyQyTakEmdgaZuAAf27AARuGzLjjuxcc37WN+bZkFX4JDgQBqQY/2k4NmJ/z3BIYkC4ZqCmkAjHEY9bA+petk9ysJIku'
    b'Ae7oo3EspZQX91wZEQUicmQwiYXEAeKrFXNMGezomMdQoHy2M9pZFWHFyKoTsoZwfSObaJBG0eGNLB0XcUscCYNntHUyPO4isLkF'
    b'AGG3h4EiXRyRCnDfh4Bt7vZHjwWGmKQLRU5SzuPPAO9gGRv1nxMMPOoBSKSCFmMuvE5WSvRMwhwexwmKMpN2mU4OlQ1nRnuCmEn/'
    b'VprCgvjwVPp9JmVBmsnVAiTG1Dg/oMnQ1iHzhndfk6Tbq7IpxJWXCM2CSYUzCZBJcjLinfHmiJxYRXKUsDlj4mGFz0+j3S4v20ip'
    b'cX8Bkkb4lNJeeG+gRV+cjCc5Yd0QENt5xZucpn/N9WzuVEBQrkteRenBx8tCliiMqPdXgLh03k8GsAyCPmYUhsUanFBrQHDsuLH+'
    b'xmYC5uC5W57G26MskJybKUI6AmRMIpfrqsz8ztQuGIJHLpfjBSS7BJJvAiyDRXJDibuVGZvdOxoUBur1c5UZwzKENRJfTFWsLYNv'
    b'eqBX6uUBoDiI7m4L57i7D0chBYXo0SlCm1t4BJuiGHqEAwuGaFQrN8l85w3WFC5UyH9xS3hVVMlVZqwKT5RFImra+aaUMjPFzATp'
    b'wqMed2LYBRRhvO8j3x238+n4hcdCoH3CPsPePnVmTvYAjyHcCv/0IjzcQGR/cYbaXNxCWX9JNnQIFiuI2559Ds51TAXLmDKBDZsp'
    b'e1sf9tDbD7/+lOqHWy/CvS6hO6mxirHpYGCNhWLqe1DTElcgQUE25uEJBS8HRcH3ISLR4dHzEDBvLD25jJJP8RomZTwwNGY9WD/G'
    b'5jNaXcMqmcU3UtdgffiPdQSsCE7vC/CNR5XYkiilY4z/k60IL3qYGZ3vlH6aHV3+4ALuKdrqTjQmeIWHM0MRb9Advl6NnpyA2OHe'
    b'Nu4NNkXekfgEZMmDgTade5dCl2iS4k5RRYkZMPsViJ+ZS/+UigZmMahN2d7GTwwqZ1u5GDKU6yWVmCFJCC+gOAHKgEF8c0MXC6wx'
    b'xUlJnZ6d9/hAJqNezdPlzPglmHqf0bZpEbqg4per4o5xwmVV6mavkAQ89ljEo5fFoyvjfFKbcsns9FZIgI/t/Md8BFZUrnTjJb2F'
    b'HF2+L3i5shtA7HXLAKWmIP957MWs8b/ddUPMW85YbUqKRGLScxszZ1HcLipXUtfbrp92MhpEN5PPjhydgQcoBwB3o8Uybxsnhcjz'
    b'6Dh8tC+H6xivqX5VMBQ/MNL6ZE1adBmGCaLN/fDuS9gc+20ULfpAaFzYREohNlQQMBPtfqurqexgUPUyZasinGL8AkkxRkypCYm4'
    b'Jq7EnUiRiWIP83CGKShb8EuMnbXwj6vj1Tdbj7X3pLdys0uDw6ceAEdVJDABBwEtCWk9RmIKAP2/JYKOezBC+svoRsnFcuyQJr9U'
    b'Av/BTzGWoZYp8GcW6RowIN83K37SSFpMYLe/abddD6GQmYE32HEFlUIpTs8NhIswXJGGKzgMZhzfQXPC9gKh1AZB1HhQBaf6z3Ws'
    b'Iaknw2CnjtzlgjhVypVajbbj1dAvuXOQPs65ntfy0DfECfO23KYwpDgRCYLkeuroBM0AT32su4dR+fHviQrw/ub62W6i+JqAZYZq'
    b'4VPcKI0znUaZMcAOFQxdnAFnEuefbICbLNsoIuTVLqLRSVuhVM9CguJMCFzkei78+vcawXgWE+6sw3z0SaV7Rt2aGOOF3/yDoghP'
    b'zzQFKUYbz4d/Y5hm0JXaWkL6NPihdrsEwqRDEntkOY/tGwDlm/Id/zQBFTbh8wv8oGpCwog9hOby0VzLqy3Vmk4dYINkllaaDLym'
    b'0YEUoJIV032ItvvvLjzZ/KM/ow2E9XN153qrE6BZxGbL+6ThYEBw8+4+bFohEP3q4ziuEsbg4IIM4n4v+rJLFcfa2g8I8Eb05Vq4'
    b'I0wKoQ7iNpKDjri3I/Xa8W3RkvSc9iyGmpVtkFDrg/ApORxaJGSBcPepcE7FNhGHi8Xj5vnw1QmYOd0jP1iDui9upa7GJrPSx3tA'
    b'pHi4jyI/loE4JyKN9VQr4+YFZGBhcTuW2EyyOVQARv7RzeME443hVxntHcjWKu90DHNSGa0cBqqALxjeg7D02UP0z3ub6JJQiGKo'
    b'MrLczHlXi2Oss605/UqyYNHPYhW8VJBQ+kJTVGMsO15SB50pHTREn9fJjWsvLt0PzkaprUYjCexKE2sscMsfDUyIvRNaND1+Mzwc'
    b'PAR7Ecf9zQnUcbwVpPgInYxcaHGDnlgx7aJN82YVb2ahIcj9KMM0skqnFZAgK9AyGC9TUV1sEp5uRk8OVNNT+iNQUYH10X75Rk/4'
    b'dPQKHkHf+xfaLCy3NxgPndlUWIDI/gKzF+/3cR5TojnFfmOuol4XhIFCjI0LyUmQsSrdPDTruE6l2xf2WjCUO3qEktXmnxU3Lz/5'
    b'RDPwAvZbgnmwkBFHbxJBaakpq0pCiVXj3hgD5unumJUaWPhRzTdj9gcIKsDAmKDsQLmlHp2oIldUkaVenJUakESuCJEl8u8VmUtc'
    b'BB88ehne3+L4l3DyhLaD2BUzZQaS1dgeO6LYG2udMIt+U3NvtNVHb9iYeOfHcD8IBpU1uU7SCeS4BHsnt1dgxejJsbjEB9j+eI2M'
    b'ES8T6X6O6Z1QlAzT6LMRSCdPDrTwcB0zD4a5L/qMeRzfjqMNhD9nhzmA5WcW4wDWjLO+0jSS7/dS/Rh2+wt85Ztf8Qkf+2zLYhfA'
    b'ov7Fa126DM5o7H1BzBaXH8VsNlVjy99/LVuFaWtahTftls++/EtYOU2/Tt++XKi6pY/Gvo+lURXIx/fLSlDnGFaUCl+ugabHwD4P'
    b'0HKjiT7mGqwP/34CZdv3xXZWrcnhHfFx8r3SZw9ZQz7enhBVvr8zyGjla2Zu4+m2moj4WGns9dPxP/6qAPggzkm2M517d5pABvte'
    b'7vuCuaKOdEWSLkQwlBcMXMGwmFEVZooEAuLf0/w3UL5ZD5opf5il4Z3g7e2MgUUpRVtiij/4RYFRhPgiH8pZJYxIQyybJYHFFPa3'
    b'QMdLwJDDD3Jvfs/OvFTNpyrUAqCwdRp9/R0FANDL0xP4IU5xcBOBKd4HsMVyhOAhYYkPGzb/AvLRkZHZYAcBAQb/+OOvAMl35Q+K'
    b'Ngj0gYy43ej2TcWKKavj1w5rcUSUDRDvMCWgxm9fYslKVae5hE0pBHGbXXa3Tp8JUHRMhTbsRACgZNz5maQ50pXE+brjNfwLdReT'
    b'NZHRBRv7dILHc/pCQ4HeZJuzhiHKefFFPrt/sdyrEAOaJXeWYcBsEh6yScmfjQuobGUm63RKWeqIJf9TTvJpK3Yw6P/JEf/nCxAt'
    b'Z0xY/P8AUEsDBBQAAAAIAAAAIVwDtECYVw4AAIEhAAATAAAAYW5hbHlzaXMtZXhwbGFpbi5qc51Zb1MT1xp/f2fud9hup00iIQG1'
    b'tkUWhqo4nanWsfUVk3HWZAM7Jrvp7kboWGcipN4oMEIvkaAJxWkQcOhtKqDhim/6Ve677Ml3uM9z/mx2Q9S2byC7Oec8/3/P7zkJ'
    b'hyOSMiLd/uc/JEnO25pkO5aedOSz+CJpGrYjaXZSzWmSIt1SM3kNV38Da4zJMH2OxCwtl1GTWjg+8fHwiBxKxCejUnIK14XpsXDw'
    b'x/KQ/LGazZ2Vo/Iwfs44+HEEP07ix5Acgo/f5U36PoTvPzz1+VkZ99+JTCSnEhHQCJ/SeSPp6KYh2Rk9pYUd3cloUdTU0QzHjkhc'
    b'pKU5ecuQQsO2xpanVEft19V+uk2RQ310Z19IHhmeOjXiPQ7H6ZM4D1/wE0ZC1Cd3utTIaqqdt7Qsrg5beSOa1lQQrXmaMCfe5q/t'
    b'aM4yU/mkY99RpnUjZU7Hrl48df2bC5e/+frqWf+OpJnJZw1F7IulYfWXRkqbCaeVkXTspva9oohv8SkSlSYtM5+zlYmJRHQikeCn'
    b'gU4xPQX7TeuCmpwKh/VUVI8oI1w9Ic5SpxWh2oSeSkww+eIUSdLTUvhyPntDs2K6Pa4buqOFYVMkwsVOoCDHyjtTE3oiEcvl7Sn6'
    b'PT/gjvjAI8M29XRpTlMt2zTCbEmXIw1IRC5wIBHLaMakM9XHXwyKF1wUqvxB92Lphx+kD7o3RIRaRj6TCYSBJrntCY2lM6oTjgSW'
    b'QAoYojxsKAfwoRYOq9Eb4GW170Z0IBI3olJa1TNXVUdTumXHjcBpds7S1NTx8+x8NjoDJ8L/vvBMPwqNnDhxEk73W8t29zIn4HeU'
    b'3utgdi5qfEl1pmL2d5YTZkeeME4IC06EB/vF50ikZwgdbcYZV5OOadnh21kzpWWitmbYpnU1b9zpimhat2xHoYtiejZnWo5qJDUI'
    b'WFQy1KymMPwJ02WxjHpDywTdbykiYQK16MmL0p2R4CZtBkDLUFFZhZ0M4h117MrIgEj4UUluvSiQZzWyukSKVUnuQ3X6ZKnV+Mnd'
    b'WpDIRrX9UwmeirBAIsV1sr4ktR/eb73agO/KbqPgPiyGx65EWo0CbA5IiTnmuD6jpcKnInCgO/sfUi6SpwvkwYE7X3Ln6zHp5OlW'
    b'owqnHqFoUl+W2uWKW3sDAn4ltX2QWiDrmxJ53ezskYXmQ6B54y7fDNqSWhH1azUboFix/aRIahWJ2SaNXXE3jyT3sNg6WGo/Kvk0'
    b'QDHkaaNd3mEOcB+siNWPtsmjfbe67T5reFIKElm9R1Z9J8hdeGZZWoZ53ALowtQcleUhgOismslIyYxq24oMEO1bKY+0V45AFnmw'
    b'LVlQE6E+y++6kPTHK4nMV9urFR4OtMyzu7V3JJFHy+7LUhj+YbAGohI8uT/flwYjgOwomOO6l02QQ/BB8eAx5QxNyD5Xou/XSK0g'
    b'tQ52RezvLbbLVa6BHMW8aWAGzFbc3X10W7u8Bm7BNRADUi/gQdUj92nV07oo4epS2XP+WrO1X0Bp7vyuWzuCVBJy3ZdFOAXj0Pq9'
    b'QQ69M1aXUBRf1F5YAg3YufvuszciJImosMtKo12ru+7PuxLTFGPIt5O5GpltYPhbv+/TU+a3MQVAY2YLWsk8iTq2HxyCtK5d4Bj3'
    b'ecN9tuvuQCIdE/Sq6T+eH1WhR22VuXfcRoM8hnUlCOq6Pzfhj7vZ7EiiRTJXazX3xVHMGzzswhvw7fNtUjs6fqLPMdlMDjzDzJTc'
    b'8gJYvN16XUHd23MFd7baSTBeH+iMS19doQKZnb58qYgi4gGn+UhtBuOe3BUW+eQxpdF/7doK1KS72H0G9bO71EkfCPhyFfyMmyD5'
    b'QGNaveCRF9uYOvxIth28AeFslzd6uYF360BNTCRVoIbR6anvEwqvjwkPXmMUuROBDZNqTnlPXY9dO4fFy80O9TH8dywVmIUxOa47'
    b'MctMjuWTwXKPQ9UtkcY2By+xDVqlnqIHXz2+qXedq4Y9rVmgZcqvYs7UoXcAJ0zpt+CPA1Qw3NUeRmXyyxF5vCK5ewXwH1BV9gFB'
    b'Gl6Dt2UqFDYPp1Ijw0CoTWMSDqLdA7VhL4btHNCGjmjwrgyrfI2JLoZFlI96rqNnw7lxVDHUJ7I25KlMKnXwkESeLJFas4ceNJjv'
    b'VwT++RSAiAYEw9+ORzm1uM18esfPCASoToLml8EBgOE6jgYAPdUiUH3sY4/33cUGfIYe6K5X5MQE5R7pjGlaYT1+OpKAFknqReih'
    b'sGvtiDx/I7l3a7iBPywD0rwoka0mvqsgMrzrNWxNTOgfnU50TxR6Vp3UPNZCn6L0bw/SomIdKOLbGDPwQjoNs4LgiFEksjcVakxW'
    b'nQnHYjG6C77A/0rHKWH6PqYju/86HcZtXXQlq9o3tVRHnmZZpnUJXp4z85CwwbWmpV00Tb46lqQrYuncSNcL43h7pn6wFXHCKBM7'
    b'Cpu/NfHFkPfC+NYcBwoYOIKS/85mmYEOFgiFZEBJ09IndUPN+Bbx74bE6iBLQzN9+nRZNPQug7ImsEqfVaP+QPjeR4YGuggAhkXB'
    b'7aO+EPl2eIHCNZHIkBxUmpJWL1Ic18xruZxmnVNtrWt4oHMnlQaEk8nrk7FrYKd6tPzHKzJ3n7bS345ajSUZuF2YClAUbDnyqNxe'
    b'eUN+hI5dLZLDSmclJRsHu9A30Lfry7Srry+1Dn6lbLAOxAXa8R6lJ3xdpAcRopp1GDHFME+Bc5cvgwLYaUAGZbmRPhFiMII3q/WK'
    b'+/w1iGpCAdMUgXKW+1hoYRWyWKC3ch9Kos9UVWxfh03k2XAwkAgk195+QQ8eLiBvXlvxM4Pn2+5ik25HqgaWrf5Km/AcMhXo4eCp'
    b'emvvDXpB0IKKj96Q2V3yeAeZcK1IRT/YJMXf6XmBRtnh2l3x4ESAEnAWE2Q1PEgsllwUJzEIgdA6DitI6Uh90aOAbL4Q6lIy3mqW'
    b'0C734RqOAzseF2XJgqTnIRILkLnc4Y5kq9Sj0w9h+KirweKtIs0KTtJelESCcDaGbAWJU0c3llCo+oO6l1csbMC60auclJXftMv7'
    b'vTWI/J2GzJsvOuG3JtkCkZW7EGLkEp0We6znIcC+r+V1/DB4ElJP5BjS8g2J8nt4ubJDk2Kj2T0owXc8YViusjyUyMuqu7FJOTKb'
    b'DIFQDA4MnKAY79GUQWAMH+WQUYCz0KL2o823TXm8Jf8VEoBCKZ6FgDe1722gs6imkG/zdRieQkMhmAoBDUK9qYt3OfZuysAgw2MN'
    b'f4MueL3YvKVZt3Rt+is9q8Mw3919/2SuVEqk+ZTWX7na2iseswzTePVHdDHOZZVtf80UfOVFinVMaZ4RWwvuvzd4edJ6wzreb70A'
    b'5j5fo3XUneqe4/yh6pmDQiGaUy9XyJMFoUmz1K6Iqmr998idbQqE4NQfdV8EWnoIY/nuW1WB+agAuORu4ROuolPLvUUwBBE8YD1s'
    b'Ji9hrGugY/zTKmRztcf0ILUrRbK+62FwAdML5k/IaJxCKL6t/wj14Dae0NItP/ired1qVElxAyAOIHrzeDyhhF9W6T1H5R5FWioY'
    b'Qk9DeFh5DwKwkHLX8GF2Hsa4u7SDdNuCU/jTGgBxa28j6o2kdBvMmByMRQ5CcLbWwddod3sNILUJ81zQ9EByMDXdhQIplwSY4GVH'
    b'pQ4FDLvJmxWI9nvsYdOvN4xiNxVXETsees2Vet2dUMzfOwAA4b2QTqZPloChS+JqheYFZk37Lh3ycSqbhfCD0nN3xbC5XMULmm5b'
    b'34YNrL71bM4CBFDYHb/cq0y5X2mMGVyCr3854h7G66lHr7Ekha83WocLo3K04+FcJ2u2CrSvwnEbZQr0NMSeb/9XKPDbOJq8/GoB'
    b'xnf35/0/XrUrzfbiEd9D1gq8Uun4ASeTjSXqV5aIeEsWqJjjphU6eSVqpFyk/Q7bMr3rEiiwVyQbLGrcBVC/Kw1aqNwWegTQr8DN'
    b'3nA8F8i1jido/W7y3X77315YtKhpbYlC6CqcIr/zEnTQX0U+d7EXUEZz95E6QTvid2A8qVovGpBztOw4JjPw+/I8VWe1Qa89dv4s'
    b'yiFiU4h7D6INq9KUpaUVecpxcvZQPD6lZXIxNe8ArbdvwhyRjSczZj6Fr+MnBwbPxC9cvha/ZGZSML9Oj6Vu6bZm9V+DP/bFPCRz'
    b'PK1nNDt+8dqX5/vPfzY+OPbJJ1/0f3rm/Jn+04OffNY/dmb8XP/Aqc9PffrF5+dOnT93ITblZGXJUa1JzVHk6zcyqnFThg6aUWTD'
    b'NHOaoVmSAeNRGvi0ZskjY1wzLwu5O4GDFevDcXXk7cFndyr+qPubYhe4YdJRdEEgELd33SwR9z/d5+hFEeNYO3i5AvFA0tO5IhXd'
    b'o9i5jCwFYJVXgQe87EIXL1znD2jPWiuIiz8c+9lL3y23D4vAF10sFPynGUnwoSXQJ4DB/AqPtokOmFIq7sMcOle8E3PYzkCJ+bId'
    b'lW3fOwCXde6VBZ4ew+9gR8BE9/92IK7/y2Vo5dS983VS80O5oDUM7MEWeo3ZACl0Rgp6qzdsUHsDxlDZ7h67OK7SWGMnqBfaaytU'
    b'i5/qXd2EyedXpt7PKCXwviAgWPsAebP+Oue/0Dze6dya0rGDATlDHpxyEQW621W3x2GuIC9+/TMGs0TyG0wvm3jiVgTiIZazi0qY'
    b'CNxfFgRu87T2p6i7ucHqZwfZ3FNuQbBJ+5kFxghXQHUtr3jyinitDh6jByziSCv5FdsPVOq/JNbTnkIVCe8FvqBzO7AtCCNLi17c'
    b'5ThCTk9Pxxx6O4wQGDOtybgDVWXpasaOTyJiqY5+S4v7Su1DZ0q3Ute1GTWby2jXVcPMqpnvr6c0h125/BUE/JaKHgfR3aVBOcN8'
    b'1UPBSM95JKrdgrI3ktoQZyF9PkUDw0rn9/sLeGmrG8pt3++eUf91YjQ4z+AxdyL0Juj/UEsDBBQAAAAIAAAAIVxKVsA2VggAAMYd'
    b'AAAMAAAAYW5hbHlzaXMuY3NzrVnbbuM4En1voP9BaGOAeNvy6GrLEnYw/9GYB0qkbCK6QaLjeIP+9ylSFEXq4nZm9iWJJLJYN546'
    b'VdmUNSaFjSpU3DvaWR9fv1iWbVNkt9eCxBsv89PQSdTb7I6qeHNyMCFofIvKlLTxJg/T0+k4vn6jdUFYvMmi9JR74n1WF3Ubv6H2'
    b'BVZUr1t4+fPrlz0szmmFaXW2Lt5Of2zEE3mjmFQZsS6+eG5qWrFO+9PC2PooUXumVexMJH7c6hbbaUvQa/xKSGOjokjqN9LmRX2z'
    b'by1qYlTdbxfSEnMnuAPTrinQPT63FCdnWOk6zTus2jRtja8Zs7MaljJaV53dFTWLSdmw+7ivqislFGWsbrsfGDFkv8IJ//1GS3Qm'
    b'3/6y+ndKlH1u62vDPzdXRlpYsCSvIwXhEsFuWtk3itlFmd5HtaHZ65INQfOeSF9FzbvlWEvb/rAwfRs35wV5T1BBz5VNGSm7OCMV'
    b'6CbkhSAvrytmd/R/JHZdeNTj3F1TVpDt6hl/WF2DKuuDHxGDMpa/d0mZ3C5wkA2fMgJm8zA9kDDXVUhzhX6eCNl0a3plrB6OdZMG'
    b'YR7z2AePcAelkDSQ1GCM1dUFxdbG9wM3PMoPdoswvXbClynKXnnIKhxvXNfFHpH2b9I0QxglBa2IfSH0fGGxu/fChEdMPnvce3Nb'
    b'hUNjWkFWUjbx7qox8YWn9W7lY15n1w4uZUfTglgf0g7jRvYXfCvVF1qtHzaRV18Zt5N7W3psIlQusOs87wAWRkPGxJcZOyRVn6Q2'
    b'qxueqCurJ8FPizp7fbh0yDdjx3BWWoNtpZYyazKMQ/urBT9suBvwBoIJLryWVRe3pCGIvfg7iHmJ3l+cnZu3261ITH/1lF8iglTg'
    b'4ZnB5MyVs4aLoN8AfofnsPIAwtYF/0Ath+mWdB2BDay98vVm+m2OTnrMDuZNOviOj1bT7ymxpzRKM9cQ66VeGDjDBc3zfP0EYWZv'
    b's2nt/8Uk6cynkkjG0T3Brdh5/m9by4isBGbwPwNUjjuGWpb0e22eZ1mByubFDfjmt9vOOzTv26SF4ierwUQjs7oIjXphHE/5E2yN'
    b'3YVNqOpuZLLFW9+ygb8Zhdow+mIEOqkzqLpz9wHXGnKSp/CfJcEUvYzZGQX8S09dtOqtnQSYyl7iC+peMGGIFt2PuiHVX9vt2gX6'
    b'lb/NXWBbF6Mrqy34+POfqDFz3uAuzV70Lu09eo5p7+C8ZVsMnRYivHsmilrguaFK4CLRUPW3J1einElIt9weWWe7F+vA8/DKlQKP'
    b'swHx4NeL6zi/7dwjd5aGuZoSU57I1dJAL2nqTqgDh8CZ9I0okmAk52G4Upb22tvzm+Z7/KZxuTM6oYojJ9rbCauIJqzCydzAc5Ke'
    b'bGecek0r9mjNkA2Li3tKPlSCgpaUrS0VpF6xNkSrTyFV5HAnePObM8LRQcJR7ySdWwoAm/UFC+hwFAEIeQACLsQkWkECtkK5FMSK'
    b'h83eO0EI1FLIufXLDqEqBgTnYZ4ljLyzPnNTVCDoOqQmw73QU0TuxAfi504y0y8U+nEj3WiuXxhKybKH+US+e0t0whkS0BuAPugh'
    b'UztD8oZ5bde/fxdrZEoWJGfreStvRL/q18djZn1MGGefd1vNefsomAbJcaaxlXLZvSE9bOkGxAXqoDe70AIvHqmnttZADsZwwjly'
    b's3FBx9qaA8VAHtz8APliKuaHOlvfO9HUlKOjeFjbA0u9Rka5HuGSHiW0sEoNAIoTPq31EPYbJyvwu7qW0EtkMUPptUAtf+7MzBZV'
    b'IWsJqQQcakqcAI905xxVgyQeV7NDi+kJYjp0ruoM06EmpM0DjGhLoAaRTFg/dPvQMPKmXGEzf3Ey9XOGB8nu1/QdHG0cNOhoRkiP'
    b'setDjKfQY/YT/tAiPxGN2+X+IB8C1V1vshBw5zA9mYPKZhjo2LyKGL46jvvTCBAvMJY3wG8FQ9lkqCNq7iKJirUxx0W7xa06aptE'
    b'xzKl7sxpywIz0onUAxI3mY6YOpk68O7vWoI/VoY0pt7TSzBZpST1UAr8Y+DgysWnDGOsZ4vKhFVoOyTZte1gt7jwpF0+NI7h5yuv'
    b'R8t4urJLTAhGBFPtz3Td8839gN+T9n7ETzW8EwTrX9Y4zhosj/OjkVU9xiAtgrwyGTjGW6KROilFIUeAGgtcnhdKbRapMxJe65OV'
    b'0vYYGw5zT02mntfCfK5H8M887OFcTzBu0grPUAL+831yQvO9MXL9ONdpSQmj+vPaB0AoseZgTBbVroJ+L6hx1IL5aLki9MwMEyic'
    b'omrGwI1Jy23tv6jHBzk4KeEcAPNsughAmSd9H3feRiRja1+gpgN+J/+Yge80Es+C/nj2xXQzw4qJzarXxgv8IIh66wWBjnkkErji'
    b'jELxku/Ay6o68vYHgmvx37PgsAtBGH4q96CQA5hBzY4TPhNGczFpje9CzGShItoe+P24sg2PuX3CETnMItiTH12nSFELRgvyKSKt'
    b'ZmS8C9kFvI1Ts7lkDusyuY+a9/oj+5Gi1rO15xS9uG6wOx2gCT3shv95gBjoKu/bbTKySH/oOvp4ydG6mACHDtAbiPjvnsS1sq7q'
    b'z4xBniib/6adWx+ELAygjI5vOih5PB0xG1AZju5zMn41nvrdf16eIggrUxJPNrQdKXLVzy5Nc6LAnOb0hq6OckRuRtoMRU0vhhvO'
    b'Ycdyj9qSsQBrIXEPwwxkptJhMmBSfE3vVR9rKP9NZs06s3lr6Zg9pPNUY6EX8cfe8JccIQFew2pvcdkCFutAGmhAapwv/4cRTVzc'
    b'tCQnbQedBb5m0GGUtShjVW33X/gh2w9dzgeqaNkXOwAYAvhh7d2oswjn0cC4foLwr1/+BlBLAwQUAAAACAAAACFcUxoIqwsGAACD'
    b'EAAACwAAAGFuYWx5c2lzLmpzrVhbbxtFFH5H4j9M56HelTdbWt6SrKtQFaiagtQiJGRZaOMdJ9uud83OOqkVIoXWoJKqog8NWMUG'
    b'I1IoqAI3rapUKn/IHv8Hzszs7M1OSytekr2c+/nOd2ataTqyKmj77bcQwm1KEI1Ctx7hJf6gHvg0QpTUIxeukIWq/ClCVRx1WoRi'
    b'A2HWfTzZe8AGTxG7P2K3etP93vjxaHKjhyY3/mKDXTT58+HkzhEb9NB07zlIo8mzLusOhO6wyw6fxhJIWho/eQEStyY/f4tYfzjt'
    b'7aPJk6fjoxGuGcq35zbdSDjP2N7vj5902fAumoy+i02h8ajPukN48gfbv4XYsM9u97natNdlPz1SfqUUSHDXrHcw/WbIBkfsn3uT'
    b'O/cQu30w/aGXxMBDqEFp+P9G2xd1QQ3Xd1x/XateIx0DbRCb3xnIIZHteqv2GvFqBi9lRPxIl5VGKCRRO/RRaTmuLqp7NqUWdu2F'
    b'2B6Cy1IZbJZLGNkh3HnclkectY6Qi9zII4lIZdlxNzNWmrbr40qpLN0h8LRxBrnOPM1SOQ66XFo+tXGmaMn26RYJuVichCmfcGmQ'
    b'rMi/WU8ydYocO7IXyKbrEL9OLJyGStvNph12QClTJW5PvSiEoGxkg1DPMmFIt3AVF7VSEjDeKTQMLDguv7pCPBAMQqpdg5obSBQY'
    b'erURuHVCk17JMVhrRxFcWB+vXQUlE0IIXUI1JWw27ZYmMeDbTVLTrUpaEKmL+NRYWN7EPW2FhFICbWnYHiVYlqxh86gWeKZh4InC'
    b'QXwcB9nXm7bXzla1VOaOeTmkh0pJN68Grq+VSvpSAXW8vGAa1NfDoN3KAoxb9GQ/Yn9JvRaEcCYe6GTLBkdKASrP75clIOKKFXAy'
    b'tyXNwCFe2g5xW2yAcE4tIB9yPcIGdpv2OsE1UXgej1XZVhWXCjId8cqypNZZPP36Dts7mO4d4UUMtDX5+4j9vouX8prH9FqGVeUW'
    b'ay9r+Ju3XAR7TL+F97Tf81uGFAoUz/4XWLw2MGLufPP+AwJmMGlTGOjM0NMYDvkYZFrT/WG6N4bTm5DnDL/JslFcYb++YPeBy3tf'
    b'Tb9/AFy+C3tK7oneARs9hMs+uzlA7Me7QPxofLgLK0AQYY7T8uzKe7HQcuvXKK+whKYsK8Z6kvGxSpzc07FK7GRQWGQogHurHQEP'
    b'G3h8OGJHv7DnPcQOe5PfHmFDAtOMRahenmeAtjyXzw17do8964u1eHuQ6Iq3NA39lGjHMeMaEt8hobZNiU+D8HLbN5CYRnGliNlA'
    b'sgMXBbdKNzuFmQ6DIIJzhRPU201O6uskOu8Rfvle54KjYVky27e9DnUpVphxG0g7wXXNhhtSpXJuw/WcxAESxk3X90n44SeXVsFN'
    b'sYvxps2VHiX7XJ17qu/A/t6Ch8GWefmDd8/ZlFAz2CThpku2NF1/merpnOr56y0P1nKivCpOMnkTrzgRKFC/5ESQ4L5Unk+rOW9z'
    b'd31s3d0EHmgFAAzYvAoXarcWxjnb1TgCqLhowRdtEnZUFBo2M2mohko9IDZ+yExQJUFpoPRBjPDsI5FUij91n2KvFs/llzn4xBGY'
    b'nGEpicxkYtAJy+KRZIBUlBUsnTooLA94zguXvk+3TyHqxXzQS0V/ucKteJ6GqzMLoYZ1sxGE5+36hrYW+ZkliBDcmxDvSgTrC8iY'
    b'aDi7gLDB36uccuGmN+jkSTQrdkmsIsuSqaZrZEd/3RziM87/m8Wn4mRkWUm5q7My52LHc4OX/Pa+TEFBJQO6LN2ltZpNfhZcAlr5'
    b'mZmdEVGm+DSbKQzxxKca8cygRbgpuFIeFOkiSDth4KU4pfn0rdKr26Hz6tzyvK0YGYJI6e3zlY9WVj+7cuFKbqgFSkFOqZhhG4ix'
    b'OjvTxbEvDEtmjGs5ByLcWQfx+dBIZkxazY/csUbtcJ0nN3/DZSlnJ6fGxxzU5sx+Tiz+hgFJoXB2zo7gL1SHeDA6WpwjJULIiSk/'
    b'0NR5xBsTvJ7bi/nvOgUZlPG3kvZ7W6In3fMXSYcuoqppmmrtpUfjmvh1gbMpfHe3wsBp1+HTvcaLtqNruviU/hdQSwMEFAAAAAgA'
    b'AAAhXHxxooVJIQAA+24AAAYAAABhcHAuanOlPG1vHMd53wv0P4w2TrwX3Z0ku8gHMjQhy1IjRJYE0U1QEIdmebfHW2lv97q7R4ll'
    b'CCguYyiWA7/UjOlWUiVATZzCQBVbjmXU+dL8k3wkj/+hz8u87x4pO/og3s4888wzz8w8b/PMhGFLLL0itv72b4QIpmUsyqpI+lWw'
    b'iAX9PCsr8YJYEskAoQZ5fzqOs6q7Hlfn0xh/vrp5cRAmg5YFX8ZZmRfQ6GaSDfKb3Wt///I/rZy/vHLlmgW0kZRJnrlAP7m4cvHK'
    b'ZQsoGU+mVVyUALY1jqNsQQSH7/5q/8uH+08+CNpiHA8SKpw9fn+2+zEXVkUcQ9H+Z09mD3cP3tw7+PQplKZJFkcFgu48PNzbPfz3'
    b'd/a/vB1s21RP0qSinooIKBoD7MHdT2Z37s0e7Mzu783++OHsj/cAU7lZVvE4qpI+9vL5zuFbX5i6qoCKYRIPsKdnXxx+/KGss3uq'
    b'4lvV6/kgTqm3QVWnthhi7w/uHfz68eG7nx48vDN7+/Hh289wyOkEql6/dNXBmIyj9digNEBt0c+QQecuX3ZJSKo0JlgkBtn6y19z'
    b'H+Lgvz85+DV2RUhxHPefHvzPs9nvbpuqKIvSzTIpmfL9z78Wh7tPZzv3JaOx0ZufwrDF7O692UdPnK7HMS4w6hsLhYj6/WkR9TcX'
    b'VIEQWTQmJA93Dz/ePXh3B/AO4rJfJJMKFg3V7Mw+e4roDz/aE7OH9w4/uCNgFYjZb96Hn0jRwR/vHPznr2b3d8TB7x4cPnhHHHy1'
    b'M7v3yezBLw/u3jm4+7gbtFV3xTTF7kJuInAm7n4hTkpk8rsl/vylUP1ShwZBP0r70zSqAEu4VU1gEWbb8F9eRSntrtVqAuiqTJa1'
    b'xc/CFwBuGwrhb7ZNuOEXVm7/rMdotyX6SRH3abM0Mujgye0mBvFUwdQpPtz7+uARzMfendmzR4e79xye3X0MX5phe8dzymUU0D6X'
    b'dXuPkXVHcGo42VYsAu4gm4bw42fMHsRsGIWgPnOAN1GaNnDmwaeHeziK+tKxR2uzYQ7Lnnf1HM8T9X08T7IaT7J5PMnqPBmeqfPj'
    b'whkB+3v2pw9nv3nasJvkMpp9fFtozuFKmD16AjKMZa4Zuzh4/z0BAuHw/Xv7T27D3v9k/39h1bz1Aey22Z29g0f3xZnZR+8JqNz/'
    b'6p3Zf7wz+93789j2kvjzR6LOu4Zib1F9I4baTH1JfF9gIf+lBac4TL0aNlufcv3VeY5/bPHWB+WRDKBvW8LhCl2VQgu4zyq3KqZx'
    b'r61kYDWNGMhenqgK8psIDH+60KAaqRYst1dtwa24gVvcbVmqVlKmr9pCfX6zjZ4/ujIaT1J7aEyGGXQXC7xBWbVcpARbVJbuEPQE'
    b'u7SccMZA3LRxpqlPZj6t+vk4vhStsUY0NsaFFP461fboKkBoxraRxDdhheKIUPOCeoWvSVwM82IcZf2YdCQZKFDOtgjaAGhHQAFb'
    b'EbJhihDpJHCnIQDlDABD4Epe/BhoXFCd9aMyvpCkjJqZJksvgmmRTdOUv67wSGQRI+c50q0lRi41rYvopvoJlFdosQyjtIyhJt6I'
    b'cdros7a882lWla9uXpui7ZbFN8VP4+jG69EkZAswjSucNWT6ao9pvGY+s+l4jc05bOm2UjbF+Y1kEAN3AShAKxTrh9Osj7JKxGx0'
    b'hlW0DshTWECXQb61xUaUTuOWmjgmNU4BhbZY+0UMk3vetOeeYS6GItSYWtCqq7+gvf5tQVNn4sQSsY9aII/P5VkFqKEN1S8q/VRN'
    b'C6SbvredwaxNqyrPwhSXYZtNsrbIs3Np0r8BEwZj7cO8NI1KsSFgFDC9QSAxqGEhVZsT4qIEMhVlXJ2twAqDijgMoiKJOkQEmm/4'
    b'12aNIsMZbwMCsFLKMh4EFuGmw2gwOL8BBF9KwHbO4iIM+jjIQA+39RzsykldlSEyK1+7rvkC+It4kkb9+NwoSQdFnIXdbvfK2nWg'
    b'ogudFklchtigO4YFF64mgzZpxR5JYVyIVwhzmNFSAl+m1WrofpDAzo6ktyO2FKmBtCACUA0r0Fe2HspVjk4Swra6k2iwUkVFFb4M'
    b'E3U6aC16qMsitDCy+9QtplnZHYJQCAuSx10SLGJpaYnllPz+3vegSoohq1KVUDVJIKuSvmtUbDhUsH/2jajwuyEpV+tmkkxidBIa'
    b'hkwIytVVZwhtu6O2PYJe93qeZGHw86DVq/UyyqucZ2r+7knG64FaeVw/iaoR7mAe/KTIB9N+VcKS6fForD1U9AEQ4bslzm3506Qa'
    b'wV6ATVCVp1TLU0FLLBPUyWB5Y2njB52XTr/0gzMvnT4TiAUqtzZJisLDXWYn0f3aAwvr97OdP4jZx8/2n4KFpnS3taUHcT8fwOLD'
    b'/R6Vm1k/eI4dxcI8hDnWbCJpaGR8dxRxfUshsitxgWOlw8I+eZXggJ5Gu4v/ZPSnwj/bii5oTwZNF9Tp+ag/CkNpHIiEIxKiv8ol'
    b'wEHsBqYjHqwmPfgMqgnyLxhmwN+FWu2Qayuo7Z08CUvDUGiIL5l4UCOe8Ok3cIqd1p+gYOdGN+JNb2mtwraPwf3PCzSvs3ycZPwR'
    b'3yLZCGh6wBrp/q4Cgl5XG6qhNRVt4k0yKLtpnK1XI1san7Aw6ynZIoUDA/7L7Q/RaIqAZGK4Qk9WviEDV5X4y1sfgOm3A04PmvCn'
    b'YU2BZzDbuSf2P9+ZvfnkcPehAFNezD56a/b2F8p433ZmmjpCXa4GLk7ZI3dgWWcuId9IQgRD2AHLjKJb5ReSW/EgfJkm88zp02CZ'
    b'U01LV52hvfBdb1XzyOWQjx7vEklogt9umODpBI3Jq1FSlKE3sbgrUUKDlYGioQh9kZHAyrNMmg2aO9I1qGp4NZPWSXotezIra5JB'
    b'vS5JVN0y+ZdY/PznhHAFVinBtbgYwex2LVGN0Eo+XxQ5qFU3IHLxNbH/xacgOcipvfv44Lfae9Vrno2zqolm7UPyQK8LTaHUbIsK'
    b'AEcD1WwhIOkV723cj0jxhvy83juKXnI4f/M+OCRi/9kT8CKR7Nn9r2df7R3u7qGvMtt921qNpn+1HJB26mlBXCYlHBpCYP5Kq1iK'
    b'C5xVXbrBpdcJFoCrbtnPYREBHIBBwYYquN5TW2HbshVOnRIoyQQBiaSEscZAT5RkKJlB4LxYomvSyYedYZ4OxNmrXXGW/QPirBhP'
    b'0QsZRdA6AteK7O1RXlTdBv+S1iouTdtcgMWPS7DC6bM0OJMKehx9gnCDai1NXvFvNpCoNpRxwUqHATfaIgJpDpyL0F3egD8t2O8v'
    b'bStrSW6WfHL2KlCFvZLBgGQBU6f9GAR8e40WVoQ4XlkSa/h3GYa6INYYiTGJyIi8mCVVEqUc2QzRH9N7E10GpPEaSmOiEX7ZRjoA'
    b's6RRjkXQ8lc08XyJaQ5dxpq1JTuRi59MfbPuZb+q0rYRtkHnlrFHCwHYhFgYmAxr1ppoYCDXRKRJrZlnCrOc25ZL1tZzoG41jbNG'
    b'5VwCJGa/f+mkOlaqAZYlizaUROkidCCk5akh6HvR7QlGICyuGBDfJoJlgL9I2VvK4AW0F4m4oNVV6swZxqIGJAprYDbdCESc7hAh'
    b'NVh7BADL/J4Da1adN5RRnpfxOTUgR6+5Y1x09Z+1jdK8T/oUbeEq7+ds3wejqpqUCwGK+iMgFupbblqkUlX+w7VLBvuoiIdmuQEQ'
    b'mGdR0R9djYpoXJKtprnfdph+XCueirY1A8e14ICJ4ykdRxhu6rbj9NiakStMlAf4owVBM0aGDdoKbJE3bQ0YiIvRA5fwptsRONp5'
    b'sakc4xWkIFSFRE87CNqAr3FbcpxJsDpflIVFdNMrUSElr5jDSVBIASTdnKJKulSZcdkgLq7CGMMmlzseTxIwlqP0Wt53vBReS4N4'
    b'CDqiZG2jnAkWRq/meRpHWUtaSY7Btp7nA6eNtMA6CqFrb3MfsNBPYENtdNOIXWs4uxErxGwmsEFFv5VNFW7JT0a8YMgAIwN0qZrA'
    b'LoiGCjWmYJW5xiiByIh/Nfqtq8HrpwXYz0Fv0dKSE6ghZ4z/RlN00U5LCPC+YJcDWEKF8OeHciiKd7U9DBZcXI7QgFmSoEA7U7Xo'
    b'QoI5tZHk0/IN7Bpj7qrgAhYMJxocLKezokqAf+tFPp0IcM8xTljlYGmOQLKKBAsmORr3YEpF/SIv2bxi+PVkIy7FKEqHol/gAqRx'
    b'AcKyq7oY5GYcPLmGdp4MsE0n4C4aINp0Q7cssb62xc1RksYirDGNAiIua1gnKtaZrUohhMm0HIXBJXRRpP8Ds3VK8IpD90XXdATX'
    b'VxPytmh1tgw2nNyTSyKE5h2L2y1oEdJhh5kSNN9CPAShDfF9jcyVCMq0RjI5YiGjLiJo0VqyvCkTZocNi4EWa//6kdwByBO5rTkc'
    b'523uooahHmrAMBIAgX4E6A5+IU0UwjTFpCu1aESgLqg6kHCVNhsKz2QgDMdDISo3EjqgM4s+OrZ5v0ubEtxy0znhdYPFOHQzw6Yx'
    b'cNb1i8m79zBhwBcpo1bBtSvnwHt/NNsB13135+DBnjj4/dPZw19QMMT1tD56r+Gk/CkdgeLR3oM7GAzY/doPBkC5cb/UvDvTyhJ9'
    b'hcRfqBIdKKLhzW/G8XUNAwOw8iIW7JSG1qpmvZJrlvkUAfdvgU00SgaDGC3UEwpP3XyqwXqguCjPynSE1wnYG4PVPQ6RDbIOjgWw'
    b'uhNrj8w64uLJ0KdvAW7vzJwvIObpeBwVmx1jbbqILbwqP4YYJD962MHh7tODu19R9Ob+O0EdtzJQXcycAkPI6KfFbZi04ZSYSIuu'
    b'1lQv4//70svKwHXtBrQQbv/JvcDZy/JMDrW5FQtrJCBaIwL+eRoXmyvkJ+bF2TQNg1Xcsh2JqQcgKrTYj9PUjWhAgYsAeFMVebZe'
    b'G5kibJXaKKGgOnGjAGoweEI4TSN98mXrWhktvBFvtmUwsCfyofDOK2SYsFVTvrCvphQobgxJevpXBpNZGKpzGblo5VLwGRm+yFzk'
    b'fjrcy1LwIkwaxu5OiheD3oumH9mDxzNu3LUPwixQKbUYdddKRfCop9NfE60fJBt2yAcUTTSZgLgJDUQlT8IkalIrbQsDyudATk4H'
    b'ExAMLH61dAaBmNeonK6VMIApkovCngdqBR4tXWytAlbwQLOnXWFauP+OBIbpaDjMsjC1LFHl6s8GA5qlsQyf+GFNJUaUG2miFOQB'
    b'ucbtNHMlDx1ZLdSjoSp/pXEbe8fwTF2oFziftxtiSOQCtjgCEyQuF1SoSxXo2aIFTaf5C6JRn6zap0auclm13LaexihlaR2nlriO'
    b'E0oyV539y0ZSmFqOp0GfZ/rgngLir/im6QkpDkZReeVmFjoJC7zTlSNimabGeZPY8SSGmWrrIppdJFj6rYhuuxGNce1MrXHZo3Ik'
    b'rPCaPvMKNPS2JxxJjGM8c57msZmltQmn3KEasVJFz14+e+kfVy6udPONuMAxdil5TqoWOt2Qaoj0D25BR/mo5CyyumSKVUvWtaBQ'
    b'DcHR4sQ1pGnOeRyTi1rv4PMdcTUqyyvFhShJxcE7t2ePnpig+3wjqeng+SijZE6WAPxfRWCfFiT67TG4ZhMOyDOOnO08Vjmlz2Gm'
    b'OQ1JSdvSm7U2SFI2nKQSd9qM4ggXHFXJfI03fgRlYaubZGVcVCD/tLhZtQeF6bPPHs2+AqPjs72D337KRhZl3oqDJ7+f3cXMVJMU'
    b'sMFhLx5cq6fNBOk51E4+yLc2IxlJLSNzJQQeAfdzzrXo52mwSCNR2skc4HlGwlo+2PSH+yqU6SF6JkGDFBJKzBhTJ2TLgmjrNR3j'
    b'sFbFzhu4+i1GDPhgxJY6NgOuDUFy3CKWSux8DEsQNqkeUytQCx2fKiH3x7xsCRS/XvICx/zsjhaeIxtiLqJFf0DOoeV2kyUXqJTo'
    b'oN6aTVknd0hJykC6Eva3tCO7CmPX8TclJfJP6E+APKaUrG+5VfUYvuWELHqBed93lvrBO4uw0aqgv3ZGFr1I/hyU9kctAO6AahlZ'
    b'M4DthKalAPM00eaFVdufluEWRlBgQa/0izxNF7B220a83eYlay0+ZxbRiyirzZRiB1cL2EVFtRkGHegwX8c+MUHUPgPng+8aDjtL'
    b'TQpVLA8sONyUvMfPQQ2IUblDEc7g226ST5Izvi1KwuoISzOq+iNK63PVkczjWGJF7B4YUfDT0zqIhmKp3NA/YuKNtqGiu/L8r5wH'
    b'v+GFgdHoxh46WV7VPVnjnGNixP5nt0GJUMK8kzeOu0f2Kk0OTCH3b1EcvLtjYzAOsRqh6wkb+wYPYoCPykTWFI+jCYXdZKaMbaq1'
    b'TepQW17X0RuryTK0Q/Ym3ZQsOs43XfQtwWRgvC8O3EuLz9pYLqXPubOWn2Nrbc9fdYYMd9Xleqy18avlZtJT7ZWpGi6LokGBYo5A'
    b'0ucjDgnp+07YsovaGRafp1nJ3lfLHjObDLp6XpNTZ2U1WfNA0VmVVaPIgW/FNmHnSq/6091bPdNz8osUR7ol4OEN5K6CJSQesxr9'
    b'1aFarp7uLQMAJbAY18GXD264hGjBWfDsBUO5St4k42ZV5sqCUosnVdlrtHPI/fQmVjbw5IE2yIxe5RiFUpOMSu5Vnakr1eU32ls4'
    b'Mc2HbLUdBXrkhFqIIO/qyNjoMGthTQenal0aED9ksiYtOxpiq7WoVtSarxNwdUhyajEpFXEP528HKwJKlokTBMUSVHOOm7tqLeae'
    b'N1OTpNkIOtzdOdx5QpfRHt5T9mqDYfMN5SFq1fkij/1aaNGR6/gbyz1LF1P+knV+jCP1g46asvp2lw3mzrLa3TJ5zIqNlZNI5ZEH'
    b'f/4owKUgh8OxK8RbD155w24KXXGlHQLANsmgGVxTiNu98BK0TW4siaC2lESNuAEWbRXcYCe8YTeBuxkVcm+CCAsCDxpVlIte1WS4'
    b'1J0ar1/xQ/GSG1UjV0xD2Y5FMrASqZkcR05jKFFs6b4HMRhsaQNL9fxOcGLj8aTa7BBS/KT8ukdP9v/wFA+E+MzgcHfv4O0PhZeY'
    b'99RLBDWSYlGtBrkzU75Co/sdJuvTgnpj9mFetlZgBK1WK6dsk806sFcmYOhHExlwpfU5Lx265aoVZoofQlaUcOi21LQwdG3rjF6W'
    b'vVqLj0m0aZxotNOE4sUXX1OBJwKtm7eYMsbana5Bv+J8LS2ZC18c37g9e/NTwXdt6ZIeZUWSGK3VgYUqq1WoRN8qY45xC75exX20'
    b'axnvTHgP1lNU5lmv7d40U/eA6V5WmwdEbClbBNpwZZjuk9mgG61ezwoESFE9hDkAu3a61qjT5YHvEfNp2UZ0PutPpyXmOJhhi0A+'
    b'AGIikO1r0WAdxBvuLOQ0f+KtNQtGXtQjhUYnqoGDcozKg/uDQVmHA+5yQ1prbtixm5u2T1uiarKPx/lGfA5QhPlwCArEyfL3paIX'
    b'UJYXy335dBGU4K3nEFLzjMMwQT1P1KBh5ZPwXb+o19VeR6MC9i7SUEbSFXlRCPUtqWDPL2CVxLk6lnEo7zaqILR1i862kt3EFnmy'
    b'RrCWIpGw6saSAeGucIlIS3dY5OPz0tr1jF9Jj2v58h2loTR5udCP+diDGra8Q9eeoy89svyERYsHtTbzNLji7rfR4Jq5w7jgCdLY'
    b'GpSjNb+gqY+BpOlCQB3Zr4/RNlnB5G7EyOEKp0fweJq5o7hpBrRsfiNtC459YTd17Ys0jwYdrvZMG02jZdr4PnI0WKGmvn+cDI5e'
    b'viQl2JM7ISOt9o0oT2DYWYIN0N0yTfpx6MoHK4MQtvk3zx/Eo5GVNAGxQEms+HlVq9FGCQH8As7Zd8+sQ0moC831tLYZUu0SGzI1'
    b'ydbfgKUSZhYyeZEgw4srl/J+lMbyTmBwI+/8+Bpoga1xdCsZT8cXiohQvZasJ1W5IP5uu6ETFHgS5VpUtNHgn0wr2P86ZjtOyhLw'
    b'65kFsKbbmQQtbwLbtMt7s8rRHXanWYKCOZR4UcPR6ZU0NoyJxaTUBIB33xY7uZwP4nBep/OUJVPiXJfRQ5Vdz1PtHIIedMZRgTdM'
    b'A0l+86VOewG5u4MPiVgE0ZJpc65h/fay8A+mjVkzrN2loU3FiOhy3bBLH61W/eSjjKU5aLGIi+gcjcjuUGsnOixh5luyukurkaQI'
    b's49ldVshsrxTL16S32owxiRdeCzEyXg2jLpmzGQ4l4011qiwWyQZzCZmQOPKJomljjApBMvl6qZzEWXrMfjqgLg7qsbpBXqGiFt6'
    b'3eBdLnXth2aaLwONE+T365jmCD+BF/A/bDasiW7pmugW1kS3sMYEV6Abbg7/M13chv5fomLYT/j/SXEm7vwANhRUMaRSFRv8WVbx'
    b'hA/XN4NGAEsHWOi9McJGsVnJ+wZ5Cb/m86dR7LDMsUQiXu2SF75cFtTvevMUzg3DKGTCdMmjbdU0AsZGjlQIR9Nv99fmdvUDNr4J'
    b'MbA2fi03AjCYLQ4fbXG9+eiMtKG6N+8dc0kdjLxR+Vl6WV93T6oEg3W9xSmHqOtgkUri8Qrbomrkrlu3UXTLa9TUrVp6Bs4DczhO'
    b'bdqyKcZE5JsLK8ka6NX1ti8sAZ1Ngh8Ac+SO5Rzhv0Z970GBkNJOVrTWFmpBAH+kzFs3Mk+fkEGrJneMZducSJdEJ5ML5qobm2Av'
    b'5Vml9lnnQAw8zyrRhJngQacfFWRAujFDk5SnHFft1pJDa1ClyUYsQ0T+0ZiHQR6Fgddx4ezFS5YLjEVXz66s+FjV9aXmfFYvTctx'
    b'CfpRdk3td3m3I3RNyBZa7CdseWE6Z1FRCwpKlIsOiE4NdqQM4DbwvsGOkNOyntNkyy4M4jy5PfvXX8iAG6UKPXs0e7i7/+QDTK7G'
    b'R47e+wSZ6JnGy1bkyR9yU8ItB4WO6Eu/ledwmGNNtj9AJagt+JaMya92OIPOgcVKhvV3hxO6tNHV01uNU55RpE29ReTEGjQHPIWn'
    b'DiLM8Zq1SCnhwQ9zWUEuK4Sj0TKtboDSC0/qqJHV6VGBIzZ6nFB6k9l/EeWnkRBuZKOZC8Rd44bBmm1y7thbMT5hLZDromk1OXba'
    b'0EUff4hTJIU/WEX0DpIe3zf30Ow7Ya583OKkUBQP22p/udEqmRri37d1owvqvn7DDWFFtHJi5qWYY1M7vzyqmfiRFsC6G76+HDW5'
    b'Z/1pAcOm7OWJfeEvgqWJMbx58DUddSzlyDyb8jV5ueyoB33WnKswOrXJjiMh1XNuBvBTk6vEMisBAxBgEmBpi1xi1Qk/A9lcvO0M'
    b'kzgd2C0kprReY1/FfkHe0ezMgT3BCwcVCK8Oa2Dmua8OT43VLOR2IAJD/8QTcGlmOW+GtepauwHx0ei4WWBhUiu4hsqw1F/kpJSz'
    b'+qhMC7pQZcuWo/jR8pLN/XZNQ225ss5qcvTtfWMfnZW1OpecBdS1abYg3+xQF745Vx3ktnxebKH24JjzEJt/Z1c+41Yu8MMIxmZR'
    b'DyRYibD6WbhSZoSX25ZBisNTkX1FDHAknxh+1A6ZnSM2zM4q8lTGnvVd7tJ/yoiR6Oy3cklKPlhL/tDxRrKfvq26kXNltT5RQ23N'
    b'XK2upuLLNK+WaEkQZMeMoINVgcsqTcYkQpEnnQlYnwjbImQ6rU2Cek8dzMdCyxwouZkXN8pJRLvTUNssS8PgOxpcvCJIvHdGHN2C'
    b'aYyGGHWvUcJ/zLq9BFtrGaUuyclbVbiF0cANfGdDr3zafm39XtaCsJ2Awqxw+eCg80qWNhmb06bAKYh/FJUjX8PKnH4nx18Gbs+Y'
    b'5HWKdDIo0hmjWUHw9B6AqdArShW7L2WpewP0RJbZ52AwIWzT6U5cXUPKfapVdP9Hz0G9M06LD42nO9ZThP6Occ/xY1giJQcNXGJc'
    b'NizbHwsOqKTT4or3+lPD84iG04Z5sD0bpKOSMz+ON8tukvXT6QBcVE02ToAZg3UooZ2vPMNLuA18sKfuFFrYNQBrOuWO1uhOLLn8'
    b'aj3PuwWcAvAdystSmNzpQ1GKp55lE73ulNhaSjdrzc8Pqivctah/w9Hdc1bKHJGPWTyqX+dohOWAcO8BsS3VJo7ipNEKWHDNJRyL'
    b'WRllMqYHxgI1KDYjjBHhHq6alxhkxpdmpZOCdmVOIthQZSYdlxHlXtWUYD1L9HPJ8ySGGtiSai9mVf4TYF64tQaS4MZC0KfHBILt'
    b'BrUwZweFtVUDAswXCvWrmSDc1uOqeZPUl4xYMIGsBgvOyyDjM/6S2abW0FLw4kmfrJMvBj3QS/J2p3VT89Qp8dMoqcQ0q5KUnk6g'
    b'89OsivjBROi2wAhPhbeSqF5drdIHEWvxEB8yoDnBw6Gk0q8rSPFxNkvGhO9CEY3jkCO+R9Uxz3Qi3NF+MSqeN3Il1UInncEREst0'
    b'rq4Ar8hxWBOmoHEqQm9h1IAcYcRP5rIMMrap5rLRUfMHkmRJ5RIvj1eX6YLJsjqxx9AKBywaKmoxwtrLao8xJiSf5z/Ye4+yuuhh'
    b'ZUrK+bc7+DT+7P6f6E/tpT9Ffv3FXimRboAqCb1wSotfLWk1Pn7X9KYmYxfLywLTQs6Y5/GszAl9Dd6Y1XiCYaVW8F12ZWt7lc4j'
    b'S20r2NjQlfvKUtt5g0BCr66ad4iE/klJT/KlISF/cJndPVTxD6pyOmurUIWTE4Vsw+xX93DhBXx6r+lJ3RGdfqGLQ563yk2mpybx'
    b'HAiLu7zh5Dl/ww2Z+m0QYAyqgY588UC9oTD/TV/e2eaNBGrRGSRRmqOJXI7ym8DUKA1bTR6sVKjz0fty4Ag3eD4SwyNXhmtnZMlh'
    b'Vz8FNpX6wWUWw+wddqSx36s7LozJOfnhGdF1OrLCuM5JVEvzAH7i3Kg/+oaTdz/YO7xlfP6yOGqcHJb3Rsl19SHaz13xT28kWOMf'
    b'rK02vZSlM8h5p5iLy71mxK97d8K+PYukDp3Lo0adbClfj1UnZHHt5jZjlybOa/EwmqZV7UYm3xuRKFw3VjMgdk1Oo8Ewg5vV11aT'
    b'YmSDytdqZM47Nwzqyq0x9foo0eRdmaDUn9gTSvWrEH43Mgn7OBGk0x87ZzBh2UvUfu7WZ47KmDt2sJp5DelmtaG7Yf5a0KghmO+E'
    b'8vWKIjvmr3+l7dvG/o8N+ze8DODmuB0l/tWArcb6+O64Sd3yxskZBXX6/tqA+nPSIb0xN8K+6Hpj23r5SZuvjhv9GL3s1C41yUn1'
    b'p1StyIfrO9uhDPlK44r14qB5sZHfIVSN7ZdtJgjZxszUKE3zm/GA3rexDSfzS1l0vba2n/SLjWTNYQXnrUn53zYWHNbJNyzUX8ti'
    b'wxRZT7mrRAY9SDr7J3rdrcaA4Am67rccT5u3nvSolXllZ05aJ2luX/qlRvsNyJrWqx1bPc9rnW4c0wQk5E7WO0wdVps3sDipxpXt'
    b'NIIKlN+WdFcWwT3q08WFMEYPw4nB5SkIFPI7uG5xLjXUmbfnaxTNI9m7qMu+zcF/fQ2+y9O6D0MHvkQPCKaytN5I3W7RKP8fUEsD'
    b'BBQAAAAIAAAAIVy9tgB4mWQAAPhkAAAUAAAAYXNzZXRzL3Nlb3VsdGVjaC5wbmdMuGVUW9HWBYq7BHeH4sWluLu7u0OR4u4hlGAt'
    b'7u4uxaE4xd0tUIq7++PeN+733o8zMs5Jsnf2XGvKSrSaiiw6CjEKFBQUuryclAYUFDTSxwWHhPDxZJ67IuLjBdpdQ1YCqmaS9PDj'
    b'Bs5WXFkcCqo+HvXFHP7jHtlVTt8dCgqj/z8X9LBLmRUUlFWsvJS4lo/JadfXce2l5P1HM0vdqKKhQwfvEnVtEL0K0wCx7qPymZ2R'
    b'DkuLhS9LpXXbV90Yr47RvGlOpogwkFFDwh5lRj44PFQOlKiuWYZMAcBugqknisRauIAufxRLYM7Dlm6JTiAkLk9ATVZusZp6b8l5'
    b'F/lyL3K/t+4/FZjjf974Pjvb5p3bde+75njavGTif1oOju4LiyL3O3CemUWkCLgQLLCVZjt+Z5rxm7F53YI/vA+aCZVSECzbdZvJ'
    b'/9Zu32JXajfWjyn6khJX6WlUs+suIHL3GxZzvXQrhsLv4Nn7QYSTk/MfjOnzWe4LTZo6mDEn6EL/NUi5SRqOJhc3GyeQtp3qScvj'
    b'OFGW/NFoOE/0pV/0xQjN+CXqQdXvMfjRO12uUMQ4s52qxl3/Jv8g6aDO+dSYbAkEoIxH6bnv2PKFoAZFgMFgAbF4lk8dhuMg3jqN'
    b'Ju33eNDkdzMFQm5CAgRVJQxYPpxDRpenDcbq9FHf1YXcs/yk+5SDCqR8T6UI/AaDqcuiuJjzjvNuwdcyIiKiDTE25qE205uCNLvC'
    b'OFnpVCmK/ojTtKT3LEcLFSSErk8ShXlRojQCxe2qBz5yw+EJQec4vZ3RdyXuIlPTsKcRV/P9wr0PfJm1Wwpylz3Rzt9rQGWp5mPM'
    b'dlJPgamm0jIywDoxNM/4tIR8mH44QgSb7vS0rnG76BUNgUcp9qOoCtgS2zRx4WOpMSlVxlfB+63g9/dJz5tck2dFgc8F9zmLat3B'
    b'w/OobOtnz/J6CZP6MVTvqVpTujf+0TXBFJKIC69FB3TF1VjBPdU0Xug50OiI0L9fNxzouPNotUZ2X9DUvV56aeJf6uMUG4GJHOdi'
    b'hQSWQtQIZmAMyTmSllPfwSQ3XI5FUTaJymUqA2YLsOpURyv8zykiFrmz1AsfA1m0IsMbEuWI/CHPnNh9B/wQAQJ7UmkkcCHTPTDn'
    b'EhkuqXJqJI1lunVhhEIz3PZTKPkdE1oiodR7f0JaRATSGkxYeOfaIC2zcdBlK/EzAIyEAZdxgCeMmoHRdxaGBCGYMg2iKL53N/ZY'
    b'NRjVLOgw/ioz9ABjk4eoFQ6ccWk65lG2V+qWt85ZcjssMnzDIvab9L/NyZnBgkRD32lgYzwZI6EFGWZK+OQsCq4y+GUJGBnLDB1I'
    b'xnpHE7+gkNmfLCPacHs4olDETJYl7qaG1PbN1iGOu2wPu9XKSZamMQ1+csu+tw6dYbdmlrgWK+NcNzgS4OSUwUA9mJiXq0fPKsVK'
    b'XbBWbxMv3Ty313JOnbKD7upnU1wWKfHWtjMPio9EsDFH5aBdc/xqlVg5MpImWEa1Uyh2Hv/LtTBWOV8tesEnd/q83qmz/bxDysf+'
    b'u43pnDlD/v39gWS80MV+exQAX56fGxl1k0+zodJt+tslGLwSTkytCayNuUBt1f7FnBQxII0lAm/ponWtRX+2OC6RBVQPdFDJ89ej'
    b'DX1ujU1Z11Qqfuoi2JLsSb9dqXq/b7OTGbrIGxoiRiRN+zyL5ImWaklc6M/27zWe8WtxnKJRlUjnRd9pDrJY7JnvOHohV6FGIsou'
    b'RY9n19zW02LLTrq06uN8Vvh9/nPvfjjjbp0urTiVwha84fRkG74TEQ4Kz+dOkpYYVxcV9AucoEzC91mo9FqKDG3jpd+llFUvAs5e'
    b'36z16qYrJXykftHkuFfHRIYkTAsmRuQFiR5q0sAjf31R5I2evIxjGRgDKpcoXmIHrktzcj5FEYblD9jMJM9z5XO01ouXtShNTXyH'
    b'N17SH9bKJUxxpLCEpKhqh8ENMNtBAzy5fx6BbV/+8fX8OWf9jJ8xzA4fcWSE4r7EU135lAIClIyH0dK4rXyOqHdv2RwO//wjUZ2M'
    b'sGXeR28xINpkRFjNN8vfoKkiTh8pLR6oEFjwatFtG8iU1zSo8IzQk3yu/trzL+eyIU44tlqb3LayaTzTkisfeaOhbvmvRSMVZZ3L'
    b'75HOJc/2IFaDtKO+utGL8EgLSHeNJSSieKtKc2Xm2H88rVSt3yobBuzHi4zAITlL6NxLS23DesQl0P2Be8U5lNIhx5s/Ehq04BA5'
    b'FtO7G88Z23GrnMdQLAlQY/f9jewp3iGwx/GEpP2f+FGOMrQ5Sd+Xo3+PbYg1+3PNUBNStw2bkSufTqQu3xSIB6W9kWKMaWkKsZzF'
    b'hquppGCvsPq+qYYkrZYysCbdJaeR3/I1wRGzSaKcyS8Fh70ItKzFZnTyG9TLxcj0mJYSJJSqbo+5URvr3nad3eSjIC20TJ4LraDo'
    b'PGq9JrDfeYsYvE2+3DVmL/ibqLeEjBJagqhAwCbdGzeLTo3d3iExsZRVboSFZrlb0TzgiB9ciTgRfeFRQXlSpMZTsH5sBj/AfD8P'
    b'+lnE8g4O+OtfaPbfnFY5CjXfebcSm/KY48/X5flISAuRMk06uDEtHn998/ezrO2meaYHUi6Vil2ywZNCzxDaBK5/jPNIdrRVZS8M'
    b'yAg8aaqvz9+JRwz7XZtC27SCfeC+VRd9ac3/EUdGmbZlvyz+naMhiCurVceCabSu0++e8r7y+SnuuGDz2O+tL4QPFKJmouPhrBZo'
    b'Z8a+p/DMlqUwru+HHzd48qcu35EKVzdm8tqpO75JKJsoXtlzOZ1zCM2hqFWaolC8aMheJlJ8k5nLakPtVbGNXBKRjIg4gn0ay0Xx'
    b'DNVFGs2RIvFsqJ2edX/RhfiW8Sz1GokTyKj+CJVHvjDWTCmEFbPNGo6EZCF4URW0SXnUOwlpot3+8XX7xomruKZNaioieEz7TLln'
    b'rJuVv7/roIroJxrhH7DrBIUoB72Hxn6O22K++JK4uz6zxdNNQ228wdp2QNH7jRMEr2w3ssEr711Q/r7NQqDBtAyjBJ5IZbADEN4J'
    b'0QwVh4sYZU/iZ2GSzbPIJ86YNV8YHNWuCWZCxio+zUAVDOkWPRbBSFmVmnUAmAg2HN/BSVK8uakTQrA123t3cQfmDaa66o5PHIVq'
    b'HBscOEhrpW4K0PE9eHRKRGoNkepwO9OKp7/oxAAvttNv/PPUvjJNcVti8w/Y2l3AnMqKPZDfHz98P1pgxuwYKyyg18qBKM3x9NEJ'
    b'w7X0TJm8nq2VzPIVlbtNtb99gdPRNBQHYWzI/OCImUYsHv4Et6bNJcbRrStpbXCOZVuNpmW20Cg+wJ9sP5KzUeF56lJmhA3IPQhu'
    b'fO93L8js3m+0bjZ8vzwZqPvTxsyeq3oLN/z775cfbjf44NM5eD88AOO7bs/TwoAZwW0uSKPSd+uUtJPU4UwAfOg4WBXmf5ZjY6fl'
    b'lUdEnywbYiklswYxGV0dSLm6HyHULFMPCgci/2zLL6l/pyuuVdp9Msl/SntslTG22c7ZyNFG6I0MlmznK2FBDrmiS5N7T9+Q273p'
    b'o4fmv3mVH5W4ZBGGKdEkg6ssfpMiCWiH7kIF1f3EdaSp46PVIAbjy2inmcoid2yh0VeZDzR3v566lBJl0Dy9W9seolxVoC1t0RLb'
    b'ISjsYc3bvp7sMc5oti8NZ7Farm9j+ue/mE+AuLNCs79rDT/92G6rGJq9lqBMZm6K0IpH6gVkwPdB28ycE2EIKaxd3tYGC1+xM2//'
    b'rVH7klK2G3FLtXT73MbRBW6/be3RhYZOwoQGid9JYwlzDHXrFaDvut9wydKyLsiD0Wx8AJ//qCnKCTSBcpwkmRp/0XZO5aXfrBFB'
    b'oWrmUNlj2f+KOW/2S2jnsiE6KgaRhFBdWfIlcEu6oX/a7my8i9QyuZ0BHSLj/Dx1GTbLNrOJLdfxW25SkbAve0VM2vxGqqIaY6b2'
    b'yH71pY01Kd5NtD96jv0T2t9nmdfgzRWDAgpo6JvNc02THXsRpJ+HfI3chHaXdlY++GGZ+7dchd252iJebxYKHsDqAhItYP6a9JGy'
    b'57EoOPYXt9pw3hVStWIQpnTp7vOEG6cs2ZPc/ZFlchSuPb6ZmaeaJws+x7WrkH6jJ+t6zZwSEngucWZV3Lp+Z/dnaL1r/JGba/od'
    b'jCw6Beb4czJmODE4uFa1+cNX5PttqFJIfPjNDr11Jc16YCR8vf1BIexmKQesoyqia5IUT129nXZY5nlSHeyaktJZKurJ8G4RVWun'
    b'LnEhe+0c45ddhYdddJAHkudQv2Dj2m+l+QJ6V/HCxXaWNf6Tu1ZWHiEiGKiJxEPfE0T+1QARZmgIzyud09gXbad97K0Os2YxnzMA'
    b'/eHLkhLDt/mri3BHeKy3XScR5p4RobNqRYVkMJ90N5f9JX2RITptfB/cY6AQNw5LbO3B3i2k267/M46uBA7RK923WESgivbCEqH8'
    b'K/tbzcQ+0tZW8MCP3xov8/HhywoJrdCn8uG+cGlzKlcPKyTcnJ/ZcN+IRntAvHmWUlhzHOhfAO2BnthEkhEi+EM1TaP1hBRHlrdO'
    b'ncySe0Q4UZJ4sTGFJBQ5KRD7MqGyCb4sFUvb0AW3+6yy83rsRt0yp1ar41alVD/dW0pA3xwHRxYRPVBNoGdM2lH2A80I9LBDxQIX'
    b'CKpbpP9tR+iPkBDzy18BMktmNFTgMbRswnsusOXyzKUw05TxIfkGhoSe+yQMCcR9RnFlimErlSro+rPnwM+74rIq6qRcTzJIZDnN'
    b'VGLccSVKJphKgiJHTnbAUs7E58/mb7AYHU8rnlYOUHkXrHbrDJWPEDNbZ13bMDSfGdRoxc+DEVeeOFuo1Y1pjPgvhGM5kiQ0pP4K'
    b'X9geGwlfah1xM45dJ6NASDncW7u5QBW6lzgl7PJW5AxHuGDLTuw82uwlTYLFnqBTNGyl7sT4HPLsfZCernFGfGnou5gCx39qDuyB'
    b'uc/z83YTfVk653tRAsQZKn2lntah0ipQI2Bg+xq593denRd4Trp4P1IGJUJJQSJzgyhvKe5XkfOKHTJqDpFlfUWyYeGgZWKoJ9RJ'
    b'JoaK/dJJof0JzbKgFXMG/Ux5OAdsMdoDbyOPBuuGOU9vgQ9FMsi0herw2fKxTzDRQ1eb+QkXEKXQD4s0RH90g7LBloFl6dvE1oQK'
    b'xKNC88W/P7Ct5CzfCh5/+VDuBy1DBsxuWnWg41F3yhrb36pazDldFLiigPFOp1Ly4Jh5/PTIw0pWGzQoVUEyLzbjlFXDp+RVB6ub'
    b'dXbzNvXrYP1vJzMu8/8suz/juhEHYNhWeVAggXL6M2bkFGFCyfHHnh0rUB3f0Ji/LH2iuN/195sodZCu/WAVezuQLPSlYHoAQFiz'
    b'K3DLgVq4pXRLzeIzZAGd+ubi6Zl9KTEw5xPvZ4xfcj60TMh1rzl0754kRTYjo0kM01MIaYGeu6/Xwe0XU5+14TD5N6LdCM9D6hfj'
    b'yj7LUb5UVgFbDaP1eMHs2sXdcOswzwXOVJCFj9345RkRxqiNYSNdrDKuAEjLKdFifVjsCxHQQTEpCGilLX22WdYUBAAqBMMWn9oE'
    b'EaoXfNGCqVo9I2Ys8ErjGB20kVBPoCfD+ZjeGBk3P63qF8NrWIjsOA3du65Qx0kLMky5t+dyk3bmC5AvPNN0mjl5SAmv1zbewyXv'
    b'r/T7sCjE+VIcEa+UOyxPR0nyKHPhHcJecyDcxXvDiltS8g6AycuEEBYfcZvgmRY/l6nnR8JZtkJ7NXdiohhb4sFEQ0DnxXdlcvgA'
    b'+/tLmg0/qWxbpsTnaEgKyHyLuOtnqfQWRDhaT1g+cKnVu/I2GkBtrO0OpBzV9Um6Mpx3M0aRMPWVSDDMiyCoirOODaNS3apZFSoc'
    b'JTidJxuyjkhvtJpH7/EYqt9LVTnXMkTyWmgualvaF0U32MeI7iv5rZ6kYyExx8xUbMPk8mDe6kbpCjwSKzzmiJPdfZRrKk1e1EQU'
    b'Ku5ggBnzuiTFpTEjQf4ach8CdfH8mw2SdJYOxQ9B2uvEitf06A3bA1UeIR1tE79hoB0TLzY2hV0NsvdZ24kuZ6fFyq0yEA/+7uo6'
    b'yo+NuJjl8LSxY7CesEtAMiNCDmDvWo45tKb/p/k0PezFbUP8s/Sfl2C6Bzi9aFD4MHiZtJX+NX6j44tsNwM77XTMEfEWUYrZAUE7'
    b'fQkTkU5eYj3KFQ6cNOfvp1fKZUIDs55e01AVSrioykOkPesSysDwfhVn1L1Qe/11mSA4mFX6SRdz/4LPgd3e2YFmZSpZx3GtXMxA'
    b'br/unBJNLgFK5KibHxuUKrNQ2dZl083E4PiCaT2PgQWBsOojQnwXLKwy9WxUPguywxVm/X56vCC2Ze2LBys9LKXvv0J+XwgqAVcm'
    b'nkz/TFd11mounqdv+ipeffsKjJK3dzOwQ01yXykSphxxyPZUC2zCMfo3ttSWEimFbkdDyq42aZAF5WdnykVEEV/8SnKTmLsgzFk7'
    b'xU0Q9GS/ns4A1hrl46YvcQvf3M+2ULCQ3F4famJFGFWdYWLHvu6p4C3q7A0oAHAG3RPCpaZ+lRE7tO63R8KZWWkI2c7J6mJtDd4b'
    b'PNP8cpR2hgrLi+Ex2Cw1/teqdixoRoafNAdV24ACm+DDyKP7+k6fB8o8Uc23n4voiyAlKxjzo91kLZ+IAlS7cktvyPVLQ931xuj2'
    b'T/NeWj24kpDjZbpDtx7Vu2OvKX+rzqWs5/TZFO2Gaqwm0j6sifum/VNRcYtAqqoabGeZ9E5ijZDKPnu4Rniq44fhQY2icaciRfs3'
    b'cf8QRDlUpeTdQGYKxx/6UC2Dg5o3mhF13rOfXfeP5CbOrKC7wLK3iqlDEleE4I3cJ4uzasUiH9r8QAX452/omPfxUUtBwDrFpKp6'
    b'zyiu4qWn0erpc3tAY4JZayJPdAUABxtMF3v603W7cPzwm4ExBYkkC82/bikIYBcIonjvnbekOxB1v5FeV3w9r+izQUPosrSRtngF'
    b'r6kEUOBsbeNh4qD0F8Ul7/gxUaBNsiBtibStc3UMCmCi1Ri2T1y4fm3G63SaC3SzGtFcc1ofkGBjDEtNiQwv9pDtx9pV3rNsxwyn'
    b'1rEX0VN1njSGMCotkNwvFimzOFbnBHnnT0bS4Fg67U+4wQLRmvgCK5G+06BAts/xyH8K3MscPmujEDGEhmNiIOgIREn9KUkk7Jqt'
    b'Sm4eC3TeP9zUW9a1v7MxkWBDlZycaXCdToSXI0P/MSo5NekjemdSJOutX3RFbE3kU6NPgQEJb1StWvV45b+ui8uj6a8c/m6vOgP/'
    b'Sj56ZkRUne9tbCKI87HjrMkDeWJNU41BtrDRlN5IFLtr9iGhhNzAiTZdvMme5e2heEvxPISy6t8tWFdxGZlefv6mIe3bURk8gyma'
    b'rILlZJ5GoR07Q0q+Y/16S+FFfRHbUHO36LziUGKyaNEV57Ao81wD0dy0oC2QZsfvqYOu38pHqb3Lg0cJZs9wnzcaIOaeJ2mx6FBd'
    b'BjIp3jIW/jKmZvJCG/f4hhLbtqF12hlpMlkyi7jtI/+jq5Av80pKDFvRU4Q4x4eFY5NWYZJdTVLKLo976Md4NNfEAi91k/YCTjEP'
    b'rOyN6JQMGPqmmtqmLE5thT19lbAjynPLxMUPS+eBoxW9zP1hArei5jKYiXUQti2yUPsa15G+bNP1kg0VmQxLTH8Ozg9rGVVC+lrx'
    b'X7/nrb5utx73Xo6Z6mPhgSgznKaej9ZYAZUe83J/VJ3333wVCq19GurEI72aBtjBxvE0sgNDjqp+O0Kl6nNZOzGBSBG0nxCzQTRi'
    b'aztNdIPqN4Lb7wXo90y0ZR+SCcNqP22MnoODCRdqIuW06QBx1bRPZnkdJRGGo1BBNxviTpykuJIdRBcIuLnNjCfCYHamtWeVNRSM'
    b'JBkRI5mzGicXMhIG2xy6GBF+eqUQ2Iohrm3oqCpvoHcIH/oTXExwtiYiQeJ3qJaUi8HWdlDqp/N88xJuyoI2GmMG+u3WpeodeXW2'
    b'HW6IZAZ2CpnVc574wjveNgUmz5DExlA4953LAs8Au33hsDnDZ0gah+XM03Cb10nLcLS2FOf3c7Kb6czTFhORtGSxNWNcK+MXygXO'
    b'5AwignYHVzyJNX3rHHExfJ+M7aFXB8Qx46AZBz3kmBbOTEijk3o6mc47TawgBwXv9Z+2KI4SavrRkDOvPoX2gcO+Cz1Ylb5Scg7h'
    b'BKiez0YqMzlpB/i3NCootmFxv6V7UaJWS3nOpNcbkWbqfh/PPiEeuDLjDyfxNpJ8T3emM0HuK6xMUOsIGPMsUflJ93LtYANbO7Ac'
    b'kJIakjCtOLCUT/8O1SVHatHH/5dgdFQIiKm2msWnM3nYmn1MN9HbF5ocrssqtdx29Oswg+sT8tMvyLaNv2Zx8boDiZIjF6wGy4TO'
    b'Wm+aT9bdj5FTxsdW0oV6KqmcWb0hcvDkrf3+hG9G/jW/W2RJ5a6ytx3XUY7eASzWz4QoFQ0C5JVGzZ9RaJmsdmE+6QmihAh0pKUW'
    b'lgamXCUqG1DUfd/kfzvl3Mvk/xmACbQt6b8/7HDxMDBkoNCM32dVIw7DOBbNYKtZa6IJIE+7Guq1r1w17ldKn0VCBPTDt8xcezi4'
    b'dD/aLMWB2pPei8boRMqttMgcD4pnHKPEh5VWOJ9ctZcpB9VgS+loedh+xg9dOe6gDOhxGyu+m14JG8lICHYJ/VvTsjYRsmSpzxsF'
    b'6HyFkuTtZrPnH03y7/com9XrVrGqGp5hyTISe7RM2+aFD5QLyq2BWwjVJOj/oTVVHW2yXIwo9bRD9KcfuDoYc3MYmtf+YBbBZcnv'
    b'1lMTOkEF5AhqM8KU+AoGLQg0iCEyBv8Q6mYDMjYPwY4QirbuRt/teqn/yTuFiLOgKRa9O/VOn28yELKOcdEQ3h4bS7BT/z4TG7An'
    b'5/wSTkq82KrgmRqFJ88fUbLtiEP9hoel2DyH0GNHTsh3ma+3FdPLbXmVxxvyCet0hGy0TUWiry90oUs6PhcuosyFpnDU4qIoZ4Av'
    b'ir7m62oB2s+SS9wfdV5jLDCytymlnGRCf/O5AliC2YHEbNf1t88/wostxgNMfDkCTDwNvLTS99VIxORIxcT05AD7ljIMAS0daXTM'
    b'zY3fpqZUjgKVyzvO/jGcGdN4x6PfsFd9RN70ElAf/vZccy/bNzaKP2xc4Fybp7ovByMeOL+QwUkE2sAmAAa1RIFxPtVD/87PRFve'
    b'f1/mMVxn4qS1nSXRNGMmY68LAuX5D/g8xKzTzjq3JxHCbbbG2rR1G0/jCLGFzzs4f0z3FwEu5aVXIZrN4p7AKNpbw9lhrRIkSVX2'
    b'rjgfe84qkBm3/aoim4A9RmpmhKSMjNgp1YuXHYUHkwOXE7XUuhJwMt+cgfU0tLc9FlRe7hVZyi4JDm2xViOr59QeBhmV0ChODft3'
    b'IaD9gU33KdP0azUolChXEdkMom01NdJ3bz1qmiZNAk5ANAQnxGVheupyRKNopuxCVhEyXKs6i6oP72eaZrDAx5PxeH/Qob2TdRRf'
    b'MFWPS7db7HaaiR734YJ8Cb00aseTbE7V3bVs+ft8lmy4o4bHb1JZkfooy7nnm2L+/KO08C4GmkdGSg6xQBqnhhQBldVSYjSr3wWT'
    b'9DyRCytOAXQOZcLtR7bquk72djkWn5yFwscP/v1s+UtPWnzZc6rZ3A8OEupiCRKU4JRgvNOfvizkJp9/R5gQ79Gf5vnRB3mF967x'
    b'De4le94yrXOdop1B1GwJnorn11ET7PUUaLLwFhs0YWyErnGBqG1S+nQCidvNdUoGa+bwsR9qlrrpjIie9AaTyk2oYUK7uHS+91Ha'
    b'R1Os3TBWL9RZ/L1IBwqcq7K+TIlmZjwFzMpJsP3qJKFv3WCHJeDCtZnPKXDFRMHkwUivnVX6w5RLHnhgg1yMJyh+TKiZKeBllFgS'
    b'NYiXIsbWrBxYUdMk/IanaIDkbSixHCWuIesXlsgjBwxpPY3DjPueH6e8wYF18zZ/mvtuNHV9De8NXnjQPy1aTuJDjqqDRhPB6xY7'
    b'/elJ/qA2rpe8jtL++fLzqHjiZ/Uo1Xhej0bzphkO+F0peEfBRa2p+PA/zpXvcraLqvMWyzOBdUWdoARWi8AhnrMY/6Q6QvvMflpU'
    b'0D3Bugj5HTkyVDNOCUt6hZIBrOSSp4BgHTr8hK4n2XWVQcSni/I4tc1lbaVhbsFW97+vXizIYzK4i3Ie8yi06On6oJBGgRIqZPeJ'
    b'sSM94AYtrQWvNWkE7AiMxRmENxA5du5rBq9WeWktCN6OuknRsdlfPlNkgbydLQVHalx5i6DxWyEZhjpf2wY4zULIIzDRj7HKyJAZ'
    b'JdVWlGUgit9oWJImWXtJ35GRxjHBSQYf4I4pwNicakU4kGrTprqA0IRkvBsBL2UtK7GnmPlO+zXQg8+24ZOY3GdnXIvgGIXMOhhh'
    b'FkGaQRVteQ3D5bzVW1zpdjwGF3njzaDAokT4gQOxU5tb9gjJsCNbdLXv72KANabO8EIdqcNFDhsdqbEA5yIAuXUxSXHqmaMgR7Il'
    b'Qtje6ry2iZmn/L5eoH5MoAVpAvxAJ4zQDflXsq8hk+OHZPmdVYxMJCzpHKSs5DP92xrEFXHpj9OUCDjJ8Tx487p+F1Klnl3LIhMr'
    b'9Pj6YmDME8JlHq2QB9hMBMkjIt9k4JxphnlHgddbnqonnIhMtKkUqSz9cvXSJAUEYWJ84Y7ELpy75gqWBh0Z6ZoqjB4ZlYI+KP47'
    b'C+UQzM3LwFczXZYdnV8nrXXWIDY9/Zf8q+kgw6dQBjJIYkEBWdnsDBMFeY4SElwwCOTDo9VTODodK6WGyuGY4XzIX72CzGT4oEYJ'
    b'N40rJ3tETefZjYSz7wjhfM2xow63s4LmeBKjLHsd5C5eO0ETjFzl7rfhfYwl3ySG0TzjOnFQ6FDERe33sCozWTB7BApOFkmPdwXH'
    b'O4dpJ9XrbPDxWVom2uTxIrOe4jB1xBFY/hNdJH1T7gu9xJ+JsEwpomVAQgVCfys4wfkABHH+jtBi+A4sUCAvdV79Pj4NgSIUT1I8'
    b'xQvO5Tltjr2QUiH7zMHQ/stxjyrlUwasdR6qe3ckBbiGBNlFXnRcJdcBOVs2D+CV1fl8Y0FxWx4yqxOT1mxWsW9PzyfBlCo64oZa'
    b'TIkpP3m0jkI27E9U9dEBD2JfP9/Z57NWYAbonhLsVzQ6p1rHpvqkmgdPJ6Y3I5DLTbdlJ9VPl/+drA5wDOwCfG6PavMf1qke/RVV'
    b'I4OXbbp50+dqLN2Hr+6nRRCnjK7J8xR/CbwwHXRQM6bA5L4TFrOQza4hwYuJNLSkUKNBBV2GrpJmHuQRTSMgswEUG6geJE8Tq8m+'
    b'36GyHYh6wXJHEN3BFKubfrsIbzFA+cFZVZ/F7JnFepyDdwDMvYzVmiUPuWJfGlMeVgwfn+/UszjPN2AFPt5K9FD1mck/0XUUnDne'
    b'1dD2gNT+DmagJu/z362lWENzmKhlMoe1i70pr5lkg2N3SF4iLfg+r3Zn3yMVcPc7l958exhQqGdIrtU72rbMNsld2Maztu5B5KU9'
    b'ZIKEXGH3oQYj4Kfhhkm8U2mxmzBIwB0SNxL95Zpr2TAxPqxKtp3LmqbUKmn4uVhG/XG8vvvu+y62ilMyHlMxqUCFfmQBToGOPvJE'
    b'AdnLye9XQUQKw4syVcjAtd6DpHxNr5RfFx7Hjxqv2tk1R7BHgnym7cgvw/5hoyzawnArv4PDBPriqbvQhkwSTHnDLHMnmzcqRKGr'
    b'YRlPeyxjP7oe08G/irIb4uVPDNTOtBIEWlRs7hMCT6bbqGm730pjfSVIPu9F8qVVVzbRhZ9BWFNRZSXJbJc6NAiUENKnyaXC4f4O'
    b'TKcPOXciDTk7EYZJ36VNuuBiIdlsJ7vvAj+Wx3GoNVzwwgme/oWF8KK6ypnTZ52jvz1yPlDLwu0QV1HZ66UOPxo/8RlfWSP+4KDq'
    b'KxJdr1rVclMCf1jvbOlzmAkM8Z+9WVgqVoKp+y7GhhBC1bLTnVaPnF8nvLF52yN1vrFladZzvuCrZynzeZZLPN8li3j3xZy8BsHp'
    b's8DXFcPD8his2vyX6eYyNo2YuqNPY+dR7iJRgjAfwhpABQTj5dmorfJkm3AYDoNhJaGLeTDpzf4ZF3R77Sqo+WY1Wrg7Lj3nqKJj'
    b'tgMcpzlwv4kjJZfh79Mu9POe0jvNtRanEpgkXRN9UI7t4HEh7mfvj7vOvtLZugxrOCpC7Jk36erXYL8IemwMekjhFtqardOTJrPH'
    b'tZIgNfrPO7VKwdIjw37Yx+LF7uChVqqPqgMfIvPdOfVyVA3qg86ValZEvPWbdLQqw3OPmO/umhL0jjX7Qz8Drhu6CVVUmmtCE5Ks'
    b'NTPjT4W9Bv5c/0cHRefjWvLwOpRlS+nJ++KG31g9mvihFvFjmtGAHBWCaLnrsMTfgzCHx/SScabp0KJT/J4DK3gfiO2XKjVVclo+'
    b'AHkx74lwxwcMgnObL/MR2WY9eUvMO0B0aP0cOhVXC4ukrYBKPsctU01MCbtWR37p8rfw//d7nCHQ5Jv1Cfyb5+NSogBViAeeiOLZ'
    b'csuzVqAcB4VCf0xjGZuIMUmZZph58X5EVIFXLE5DSBoa7Zu4WCsfPfXdyXYkgfPSbdxTez/EWF5s5yJVmL7lQWsI8CEsf8XITJUE'
    b'S3ikw58wbmGMaztlir6Bo0fVIl302Af4ZeZb9q1kPD+UVT8kfn5l0m8d+/Kz5L1isblMoAiWTnxcqjbujNSAIeHHRxLVCQYasV5X'
    b'M+DOtm5ZYFPNfo+48aCzIb3+0ySS/LBEIk8qIgWc6NLjdHF16Ye4UgVEg7TkGZKGkJEy1Fnyiy6GDkaP2C0N+Jbygv5iyKC9tsid'
    b'G/4QvL6Y1Xwkbj+8iZdtsM32Cpq2xHKlXps9lfo7qYOM4X+2pR/ogYxprdmJ7aboaiEnF19oTz1qTYldp90xkQRIbj6GsVByjiJt'
    b'EplJVqTfDTh0eDdHMsWMtONjEDzrh1V/8/Z1iFpwhEsTrng3lrS1Hs8JCbHPLNfuFgC1N4YcoO8Q7SgC7L8DvOCszhxRFcKGyliO'
    b'OX6Q7ehtkfEKdzOB6MprqmY/i1q7SjK1CPomUNk9VHNTn9xUx44TjP8K2Rbox8VQwwd09Tp+UWl4gSIP+3j7V/yBvlzZ+D+N0qmw'
    b'sTehFDr7i5fvG+3G+lOK0trDc0ypOzsQMzyqvVZxxYYT1RnoRlZKEb26CwP2c0Ck1Mda0KdrZNzm+GEDgvVuSUH34z+ZrrMeOdLR'
    b'n1AfisIgOYcKT6sumnuLKeQ1AEDNT54LnDZrE2PCXyFyYaFPomntu9sfYfOd4pytdbfnE1VimfZKUPRTQ0gZgiAjOV4vG/y7K7dp'
    b'fUF7qV419ud6CwMp37IeaxwmvbhXMaiVoPl0bTK4AWnnRX0uA7M0GGqOYDRmWtw4pY3HZyPNJUMd9vrrJqYtNjxPW+gZvKolQO7A'
    b'P60L5egfIculTsLIoCZXpY/17heKcdV6G17za5cxseHg/oLRvT1Z4CKG1fyvwTK248CQh8c+QdH37V+CKP7Ttpq5rNNqu+85i0zO'
    b'YzAWcfkqN+jXZixNnJeZTdqTizhaGOG2Ry/I0kuZZBLwyxGfeE/r1OvPN3y5uc0rbohvH8Spqur7Y+P5oAlLQkIey+/3UfEnkU7v'
    b'3+bnzwPYmy96XtBkJmEsVKhEzGvBekwY77QaxMwSz7E+Exje8j9lt294zfNgpFkEyQ5vEb+VJSD0vhz7zWAgg/f8fp/E6kN7oiAR'
    b'NirNjfdciNKgBbQhBLB7Pt9vmtZdyPiWQTdXdBAUxLFQ+sG+UG/qs37dyYtD9DBaqXWF+iVpFNpTDXWDb6gDzxvDgGQ8j765q0nU'
    b'CDJHRjoKf+RQeNJghcaR3dTQL9N+1Y6+0hcbZz0JckV5kyERv2Boy2CV/HGooljx10TYv+PKituMEIYanXXT1NWWw2ngbDsXXa17'
    b'yy/4KO49CUgcbbBgmsyQCy81VRao++XyVqUJMR57WbozQ6d23ImTWNA18+op5ovEBgwMBKqRq7i8PWbCQjB0Bd3my2iGVOVTpQY+'
    b'oBD60tM3+U57HEpkgQhTNSoHM/grwdmYRgYH/xE+YC6jnyyYFeHUfmSEZXjKxZAQvFFxZsKACpoJeXhinBn+d3lkfjCih40BS8LA'
    b'9SSbDWORwUiwyaRqfwdjI/gDf6birSIJfsBOLGACoefkHTnXMqrsTjjJN5s1c7zZRL33ZJxbtkxRLKkpaqKm3ZZ9rbdKluz+B/zA'
    b'OmxmuI8gvvPKYutaqYAk0VZ/g7w41qSG96PWEIulGjQ0F36f+C1pTsbTV90NghLjepJSEUPjFpyPpMGpR7m5Ge/K3kMxPDa7vxom'
    b'wc9R/DgDqzKVBjtPRckwRl2FWYIvImRsf0wUo8Iw9Y39GTqcnmrmqD37P6cKffDH6XQWWOLJCueENEuPA2kpr94I3EHi8FLsnEOD'
    b'a0GVy/pPjVN+uZyFSkz37yrKrPNq1u83TiNfWWvXoj8clswOVI9t0tKVCJ+O+aTlyIDzeRFreTZS51lriDSPAhoa9hPKeyQ86n1r'
    b'+yolQk/USgJh+4NB9VkxXiLff0CFG5i7aIuDeFVb7gcK0gHSnlrNIdMd8V4y1WLNqh+MtMB7iuWaJwt+fZvXOgmejv83jTwOZGeG'
    b'aXTv0rmfiSs5Z0UFtSEQh/sIeY3PJQI8xgIreJLKOxF2gShC/zRpYtpJ3sqgoUM/QWlqF6u9E6y/3VeVuvLcdpVqCI9/b2oP4tt5'
    b'C+rejuvdoZqkQKsOjBlGtvYWT4KT2ncpUHIEYOAD4JIP2tG0HP5cjw4f1bVlnj686gY/x7yvXWmbvqxe8REEni6I5uLu+L5923Pk'
    b'UDqIPVsWLdvIx9EIHP9OSdtqcvx8IOVds9L5Si8acL/hvZVG+TTz6+uaQ2zLqEeRj2M2X1ONLR+L5C0rdn2yNBLS5dXnXAd0ayZD'
    b'nimvRgcmzEl8KWD7yqT2Tw/jB2u46KCt/b8Gl1tBr1uiBFyvp/Oib0u5W29Tb6dS0/Oir3zipnpXDr0HPyMoXNbuUt/f3ldvHgXP'
    b'nTi6uO6a7OdKpuhoKx5xtCJ8jj/PRLoEXWeWz21OqYkNF4dLtaqoCctiAe4i+f/+XVQDbtBRgGoSbTwKa/kfxuRnwA8/ylgUesTJ'
    b'p74b0VWPBjiyMcANcEsqw21cdgRjNx04Bj/RB41Hw4BvCIIvCdjnBxJyS93Z1hEH+NBekYW9d9e23rxQDPy1PfQGMr4/Qxgvl3UP'
    b'IhaIRJ1jC4+RxHzv9PjhprwN0trE8ChY5HHsE7K1Nff0p9CP+S0FcKtD87/DYygq+v5Wfah1Z86uxqeFFp/qOHAcow8LOr5/47b7'
    b'oM+aS49w+J+h9BehZlQQHLcft9vljBfZZZgSwpAj9XrJl6Gn77XBr8fJd11qb6zURyGr57+Kf4JlLQhcUEE1FT+unB4WW7oHgd3n'
    b'Aoy/pT3OsiKHoWc2WGiWONrcFK8WCJw/f+StcEJGVBA0JTkd0hyHgNE1rqA1FS2IIgbxhkN9SV8OmfhuWc5r+LpgMXHTA4a+HCRp'
    b'f3REOwjoJ+6Dd07jfrUZb8LpzbeU7BTcszWITLZsBnZOfWQoSplRmAJMkAvS8EX7QYGgGZB4jZWdfwnHNH+ChpSF8nNlzqKXhMs0'
    b'lkmSGt7tQEYfESosOBkcreLGodgM1Et5mnJCPIxqQJhJ/2CiKHFJCHtwDU6gXe9vheOunTnZ7GK2sjhrOmg3Vs8bLkp5iax2xUn+'
    b'8LY18b3ucJm876LDsw6OzCo6xGvcKNDFp9ZORS/NAn8+8lEQgMYaWh1rR76gPzfcu6qeAhvT886vCmnhNuvoyf/6NfbX7RGtZgrW'
    b'iMZwDlr0uFcZmklarTjTc6tqcq8EOzco++tCmsh/Bj1xcBK8lDQodzkfoxutQyJ7tYU7wVbL9ipHRkzoVDO2LkmBSNQ2Y6BUhvwj'
    b'kVIMyOmLaUU8YMUPT4ZBPlLefkB6QAkNLSW55gaWuIoskJXtSYuGcEzOL4lvzy77kk8v5FPIL0qLtJnEVqwhPo3EM/WN5rM/6f/b'
    b'F7MO3QK5MVQFhQG9mnSNwpz4QlaAMcgSOwQ5Snl0luPO7mfIg9a76WW5DCVlEuRnkThIAAVkz4inmXYyP4GLOkuP9V5f0/Co8iXb'
    b'16Cz1wHdMvX/O5FpmrkUVJbsnPc3MftxOzj3GOzc4o3jtLuTVnG87JarujG+RxdtPIDcjziRPXzAsJBh7zrzLg15GM1cTpG7+Wyc'
    b'YUUxlVJ1pVTjR9lAiR95BYnb5RINZlvi+gqxmBW/VgRBX9OWNmQiTFqP77YjWbgu5MrMXynzUWeRUmTxPa7Dlx7aXLwO/D5H8k3q'
    b'yWHK5iR7k4V7NiGMvtyU77Wqshz+//CE67TD/IujhMTfRjPgCLkpazAWeHqDG5hggpHwfaNABSHEih0yp/1Q91shueYlZ0cFOXz4'
    b'18MMAB6uc0Uj3A5+r98cpSQK0nHh5gJD/fVAXz+8zsp/8w90ce3TkW6PgrB/Nu5aHA1lUgq8FPzoR0fb6cU0D1iyPIpYd/ShvRcg'
    b'DDgNSWZm3bNMgkXmsEe5hKCh+9cqK8XD1QSAmLxErHDDN2q7+XPrPviAjQ9+XRZ+ZAbKnOhXhxMGvM7iXY0IxH6M125doRjV/jeN'
    b'7ppME/WoshYqhPnk6FK6BYcZlb3qBm+EOA0W5Q0qg50mg4T/lohbAybMB4P9gbLJbXdoKtodIltFtsMVNm7C6qvFyQzi+CGtM048'
    b'xKRC5iJ0MwIbXENtDAvPyOZmp8+1YCx2gIAiivRa8wtPF7VMiFmSQyHj6PrFIfI/s6/FqPocZRDdqvXqBuIp1qvH2q+vYy8gydAH'
    b'ZOAm5ZtVK4YlDSEAtypSoPCmemdvNJ/6jyIZ+ZcmAkCOAuMLpUc+QocEX9m4RvIjF9n9078VqLRD1ThZD/OwYQ90sxnM/1D4t1Yh'
    b'NWUAhehldSz6gKq34s/fl67Iv4B8WwGNs8Bx6xtqyjNmaymxzhNNMsjlFMKohenFqAqSLePBrsZT8i8+dqj/LAKi+sj6sDtUAjup'
    b'ngPi3xeyHW+Diw/s1afWrCrGdytg0eHeBg7rm+N/qJhVMeA7RjMR8lt8sixFTwaoaKzfuMt9mikUwZY8RwqTkOU9KOMx8MIH7CJy'
    b'WOEDhEPiHiBRFAGGL+7wQf1TIBWCnZav2PyfLH5Xdc5qdup9rU/RTo6hg66fLF2V8M1RxIsh9G/WdhOKqZ/KGFChXwr7L4gjLJRM'
    b'Ei9hyi61ghZOEREu69Q2n4jnP5F5R/dptuE6QzwJzpH2LFmHla8vPRfmVq9nY8TriBKwVrc1v+YLZbbaa7cvyJPlB0y1n1lmh1ne'
    b'ff//LQqD08+HBt/nuFKKwhCIRdwRd957AlgNVW2JvOr8caXZ89ayGaRKn+7GH2tb1EXzMXMaUhIS8h7oMXrBKY5Uo5BJFrpe/f7P'
    b'bEsJHIcpoN7mckRIvhulMzU42i76pUZuhPcjxMxN9zg64tATdy4nER+gzWRqi75jxgfc7yvQ1PmpBzQg+V8FypAux5y5XgzoPSOa'
    b'QvQ6oHs8dxX3rL0SOwE0oDsRBQHfPFrKOI+1NFhPqccaP2n6y8ucaTcOBDyy85RtSjBZYknanlxmcBb9hvb8/x+3K+BXb+P7Cmi7'
    b'ozNQx1Xd1XarnAmIENv7eV7pgBayLSF2UKIipxew8lEBCfPI0Ug3KWv2uLwSwAs+Zm0aHgQyOy3xiIjSsILyX4VI+K/iflrPF0Yd'
    b'UYJosvpq9okJjXBG4cq1j0r1v/3QcFVaskOSm4Oyziulp4kI16RLteMQnsT3l3rw4CoMzZODtgDgZ1l65xnQyNP91zkkbaBnYAcE'
    b'CZlqkwQs/PztTzlu20ya9KWgSh3xMWyZal6E4kJcEYN+/6nOR6tUwFc24ju/L1dQe5Nuf3TJoyvDsDD67Ly3UeyBVuBrCsb40KKT'
    b'GX4kpDwTclsZIFx963dzuIhpMQa9/rzwTWZgz/DgKgyrlO+UWqoserYtTfKltLrBTPSc1LAdt/ZvZTmzsgrE3KVLVjLMirNrT4TB'
    b'if+VVvX3yw5NgQwHbC9wjSVtncGAUSa4aJc9Hy65QzdCnhKdQ+BZ5QCm1bjk9c115MAXEj26ziYesk/r/0aGVT97gq8Rl2wjJ1TJ'
    b'lczSoP1fzUH7sB0AZXdfuUPp019vTycXV9zpm2T6u6t5rKPx89EQjr98mftKbETVcMZoglLgUDVPSkU6mKUcSXex8Olz63XCjMgY'
    b'DPD/6gyE4ka6JORF0fH97PVN8SDARyKG708wKnxvqYFk+rLuNWmkkKf+HzqDx7TRTp0q6dzNx330met11+y+PLz/6z+oS4BkdPNF'
    b'WlBwoeEB3J7vH7Lremff5NITWk/pvXYXu2Lwg2+p+W8IynUZUvIuGpmHO2JgYk0o05HU//i+wU6WdMgOIZm4sYMnxLuPWdKL6i2Q'
    b'C0g8Uwmo2KpdQyyopOf2LVvy1HQZppIXS/eiJGXRTjs60ZPbJ0phB4f4ZdyWoSKBpE39b98zn2ZjclVf54K5AK+Ftd2rv8vcpT/m'
    b'QPJHkc0PrcPGlwPUBUWno75QfD5+L7W7pzMkJ/ZHg0iT3D43zQnWDN0pOPGuy8PsjMzPexM8efgz7BKbQtHQdbx6aQl6aPoolpTx'
    b'bsD0Abyc60cBPcGRcbBTP0I6zp9/Bt9F1rJuPQ76m7yqhmOHIQy99P1YBAsa/qevsCD/PF6YZ1Dmeo5/vjl9aHnw3w+fuFf2Z8BR'
    b'RxEkv+t8pfZ7u7CRsdPzD/EWdFYpvpbqjmNUmcPIPUKzHqDaTeFBysoWcP5GY64R19qR/q5gst1MpsiCNluFoAEYLs/06tgUNR4z'
    b'e3A6aoTX3Ap0Nwe3eZzElJQ4P288p7xPFvinvBNwR7OxpBsq/+df3ELlTF43UoXpVbs1VuDzTn7HwcCg5YDnb516VSFvtYDlGUyJ'
    b'l9jcWeuH9U6TrzrqRIlqe785tNd5TCXD9K/FmDi6fBVwuajtv88BVQsWKWkxaPiNBuW2me97XgZZKG0QLYqicQBwNQv1nQTjvwG5'
    b'7NB1hnCi2fjXOPcQYe4LDAkoEjNZwbwjhuFQM8Qah8R/yURsww1HvbDenYRxRDq+EpQPBWVfpFrza7qo18XdBiSgzJfKFhIeV2x5'
    b'5u+fa9+8sAExH53HZFaEjAdotgfs4BT8Dv6eamVhpY5Gs77SZ9oxM2tcxOlq/vtu2+8yo4aU7Y7XetO2H54LJ7nlWWNTr8vec59R'
    b'iwLzi4GE7/JiAEOo07OEvliT2epK0Qcr4j+S/cd0BAiS5huPEoTQw0ELdwXNrTTsn7J24LOL50Gk9+0nOJOCayPRBtrjjhQpqtBv'
    b'6IwFxG/Xi9svNw3o+spRdm326Uoaoz+wQLf4WFJATKh+MKbm7ks5NBIsKhZaMkdn6oVPf6lg39Bk40VL5AB5bgUCnlkAtiMnC+3T'
    b'Wqy/HzkBa2g+vIxChLhU2+cVGowD7+HTXhv0jy4m/k/S8ghJe6WUREYOjfMSAN7vUMFI96uy/PT5XboaJjTqj775a6OuxRqTnGm6'
    b'YysscYYhoIKZUEOvwVzdOueW2NOsrKnuS+WTN+MUs1EUosdMmyw+oBGBQwMfQEYpsuKIXuDopAdV6/u9kbmx33801YbpsEhQJXoy'
    b'BKXO6VmqQRIU96SFGOCdP7q9Eem+gO68uEdUQDrIYNHLQdwfrfNhaIv/HTRgB+gHVEODa6Jr2yfZGUzhEhbrFersmx7nzXPP2Ulm'
    b'yZlayW77kwFkFYYXhFl5d6s90Pliemf7M9gBQTcfcb7qv+EX0ScTNKB6c8XuqWiYN6vf64uibPyy6NbPvC+ssn+K8eJqatCJQt07'
    b'6iCnKwhXEVO87EYfS9AQksbzn5x7AHOJ9Rlx3Gz9yjXcXJRkt+7n4s8dvrs5a44l6BM/gR3TeTf40ggYcdvRIJVkIDtXXtgDc0Qp'
    b'Ht6hTfsqlZp2EsGWK7mVRwlb5Qdj9P87keEDtrYDX6oIu11Zp4N/PQ2jPuLAwWfXzeoVKA+T3QmTQdpqsluvivJRgxROBlc8z8Ep'
    b'apA6SbV07cTCDcm1YRgAjOkV1IfJEzJ+2JfjfwafGZiBNO5+rt2oQi2OJgJVrAR8CpCkSHzXedKsd7QshduvOLW3eyF3aOMq7JYG'
    b'1taVH2QFP3RCSsz3Y3OMVFiN/i2GpP8PK1QQoivHb2SmwTRa2vUUG+i8pg43TECwTlyzhEkyKpv9g0HYXp7qLaJ2yBJ+BdK8pwr+'
    b'BeVojHjx7Hz0VX650NjEER9byS6hQ9n/lRB9Xb8BIdzugm8dwln0m/GorRv8PcznRP6IeYUCAfW5DEUP2y8URXj8oH1NR1suzLyW'
    b'smBCfkaZhM9FDql5k8SVN+F/vw0eRA9q6avbMZLPjLLdzlZY06BtzdFCnCsVroWkQWvjHnMaHbaFDrHA8O2FZKSmpcjznTwtecWY'
    b'8Wj9H1CwnW13jgW4AIS+VzPFZJWFuZLh9RmuzrLOoQoaj0s8GxMgEQtq4GYpk+Te2afxrjgW2B7rr6HLb3o2/djMFZ49k90hIQ+r'
    b'lcHGslYVoYcU78d5bCy+npHnzgWUMk+HQ7Ek4eWfIn3IhXVdjonRmt8JBg35iWfHuKTov+NKoiyykEXle1r9ueeBg4OjwIpTsTeu'
    b'jQaod4P0XKA1MXvKC6hnm5lrcEcWj9lTdsTLd/Wb4B3RnADtGMoSHtP2/v760bwsgL//FE0Nuz1nfujGt3zn5aG/ucVTfbr7hGJR'
    b'JIrzKnHTiEydsz/1AkrOv4tX7J3A5YIXcS8Fj0Ex80QvDs06C2gHkKX1mqX1aiDYcLevPift387KhcR1l3jxTBzUl9fGARyUl1YQ'
    b'SJhrV3/3Cdz122HJV8+8Z+dMile2MqMQteMvLuY7zS1hNA/8HBk5gCUXyeMxCplatzfBwzmfxbKk+/W7AxITBISf6EedWTEAEiC3'
    b'zyRrZQGJn95/qDZHUjwhYTLe/qtvAOa9uxwilMcwplosSmC65l4V2uRbz/+qV9G2okrkSE2A+u3ao+OhEQDw1wZN48t1LK34AR9i'
    b'Aai6Ez25u93bmrdifGNHkxcVTZ/U7bMiR89y4bWWFBRHLBJBQTR0WziDm8TdQ1WrtACMyJCHk8YvBLj6ehOYIN9crGoG7zyHZ6XX'
    b'xrjo8vdvamnZo88RjdrA0WRbNsJfN7/8GkmE2AxzJlpB0xeHo2rpqVopEISYNtfHiDjNUvRUimivAzqhRYVWKyslbELOsq7S6ieO'
    b'5V2m18w48X5/v+Cpp0ArcvFK/k8mfvrDNf2uV6BpCQZU8wMnwtklGO12Jb7kefLPNxmq2mGjO5/8BlehPxfYEtokAYkdn7EEiIh2'
    b'UQTEm32B5/v1w23XdEy3aO9wxY0zn0PNJw0KH9Ko2v4zFORnI25l3C8+a3VN120zV2TF+swBxLBrV8fD0VMo2o04+/I46yXV+vuS'
    b'wOBHhMvejR1YJ5fUH/15IO0sLt6CMN0ibcCF9Ve8t8KcH/9UcctrsEqfECri0klZYWqHFXap9jbC56+Vqa14y51k9zFMIq42XN6j'
    b'c4SGODmHsBz27ZAjWlUlnUt4+W6OsxhMBg+IcqbnGak86hxKNwk8Qoc98xvYvIs3fLQweI5aI/pQyAxVEpkCOWBkZY3kkH9SJJZP'
    b'82oFLalRsNBYSuXx9gxms8c0zQqgvVAUcdz8SlN/tHQ3wSJ7YuXGzCXG8MBCI69vq42E49v0fJJe/Z1tXUhz3SDHt8EOuayv20Ht'
    b'RZXfpSWVfHiP/oore8VOa4ltFi4qgim4cMmzvD6AqSTL2fmgtZ/jFRWAZNIo44bw6RzfC5qBrdOvgbvzAcAVqoqJ2d67121m8Y9H'
    b'ZAE9oshyMSy1v2IC5GDpD8dFYofW4QvdSfoa14ot0LApTMLG9QnmDrPdieAw/oIbn2Lwx9fXLdv93m9l/rwX1qPXEc3RitoCinu2'
    b'dF4r/F8EnWHbAeZ1rvd/CwAxsu018rLhaps/g6CR4IQ4vwRRW+SC0xrqOXBjQwNkM4ZMV/goLU/yVdjvGhkcEQpOqZuixgRE+0Wi'
    b'1ABzOA41xwYMjozPiqv9yTqeGOjty4ZGRgRx9bF26aqeEaPmlnpjqA20gVNsDGFjBxC3EYGvVH1qn4aMSKVJWj+/c3EO4Wxlb5r5'
    b'Eds7vlvazVyE+j9Jhq+uDdBzaInzp6neTx4x2Rsn/U6lcIMNYgDCCiPWq33BLzdzMbtEmhOyZSG9S2nGzu6Poua9mqk3YasDg/VD'
    b'Vll5ocHnVZMs4NhlnPluN7//J6cjWNxKzkx0uHSOfbdzld1hvqQuhhmzzzO66M7STbA+42mf6gkqt1HlqSc5Te2dMcaaXjC22efx'
    b'BOvJmjuO2Lp167e3bdv2jOmP3nzzP3Q1TCW8ufU/fJly77777o9EPzH9QPTPnaVvUEfpvh52ciXwDCrzL1THD0Vv+Pgvf/zjH/+O'
    b's0wspOG/XZq6nOHfQJsWEYPyoj0r4as96owrxZpMUJlid/7Uec/JDGBZjfGNHEaF8unKkIBYWVKFds4QDobysF3YFU97bnTyxOHN'
    b'N9+8TUwDM//dO++88/k772whxsBHYqxKviAwrvL/krLsNr1p06Ygfm/bFoFNflq1rjIQOiq7mTqom/gH+v8L7tdZOkJ5/0B0UhT3'
    b'koj/ol+J/qWzThw8tIbhu26zz9CboTRtvWSv21RVQ0cQ9TP8HwbYBZyhQDKE3NDDV15jjlTTi8Aj7Dp1qOzWdi9BeQjkGSqYZz3q'
    b'CZc1YhDjflOMcqDEgImJfl2FqaV1PKG8f0eZaeHyDmX/TnQTQQMhLPRfjF1dI9G1H1aZk9yT60z3VUlAKN8fvLtt699y7en7iDr+'
    b'gXr477r4P5FCQu11i5n9PSd1hYfxO8xb+6toAcqHo1XEbkFIiEcIMlP/uouqEINjjY0oNb6hylFyVfYZylk4aJgx8wWobjb+jZdk'
    b'tYuxGTsB8ZvFLRMz1IA5RH+TmBvmgSwoumoQ39+16w7l+4UFQKJ3PFSBwfckoQFTKv1PXbQtXCeBXa61ua+uAsIa0cEkHPQbQcDQ'
    b'4p+L/p3oGvVaSPwKTcVFJwZqp/tov3SITqoM8cbj4pFKW+PpOpuszWN3qBRketiI7fbcq6POVN6IQwKF9Rk4Q81cPDJtc8Bn4oIl'
    b'73Xmixl+6DdC46LHc3OmPtUJMcYPYBKYzoz3P0Q3RZUFhIVADEvMbH9VZl4PEc5Qn8//rJMWwTnl2ZXuyfcR2ogo/e8qIHRf2Bz+'
    b'AeHgMu/4VED/f0j6tOB6p5LgGjeone6mHYs3Ks3CKT/2iF69JrE9xMSBjlAl94OhAwmnmylPqRyu4ullIaCHatQclEaIO6y9yWh5'
    b'VNdoGE4oDeGxSTQRGoSYBO3hf7j3Zzy+QnSyxFRdBYTy/CsReVOZzT5VQGm7EA491PnD0hDgr0R/LPpV6b66Cgjl+RHlYX79/geG'
    b'QT4VQMNRugRbcZ2f+tTEQO13pdsyvj9d95ZRng2icyrXw5C9YeYCt+o51x4S0CL2lG9O1HPPjv1B5XCYumytgZgRr3WKC6HzaBPs'
    b'HdB1y7FRhxgDoXBQTPtN//eYv5qRUueXKR95E/P+e58qoLQQEIlZVabrLAT1iHa/uf0//i+Qfv9NVQHh4cXPpq9ZPEc8X4I1m9Ml'
    b'AXF6EoYZYm58HFiRucSa70kPk5mFaysknPe0NeRK7draeHmoj+1hVkM2doSkFTMaLCVNWkRPQSlc/jBCxuX3iTpKWoYyynMOl1W9'
    b'kOGuUpslJGYT831RjNKTgFCeZg3iFz4VMHOfnq4zBMT/bO7NW6EsAFTmfxX1ICBimPJLGN/5z/zkJz/5Jz4dcJ5flJ71b7o966hD'
    b'7RJj4Xm7RsdSBLVRfHnSFCYhFaUFt7S7rXVnS56um0hRh/LtNd9EB80KaJ8eHejGCr8Ij4NW+1RXUNa+6ahgaB9tXaqRsIzluI5f'
    b'9mFdb3hr3OcAZuaeBERZVdcx0Y+2b9/+e5B+b07pSUCozj9y8UpQmZ4EBP4NyvNRSUCc/OHm3b/t0wELiKPTzxr39WuexafHDtYA'
    b'jloLbtgpzkIiRZCCiNm6kg5ShMGfocWntumtcrGOcEfJVOgtC4kjlYb4sw3dGLaDixYOEBF6K1lfYXDl36SX1XFRlvJgiDlq9YuX'
    b'sn4SQ9P1IyCA8u2ani0IRkv0EUQ9KX22BIQF00fkTQKCZ/PpQCsBIfoDnx43MNze4vZ5QQw7I+KTmP8raudbdf46gsLCgL1hPqUc'
    b'nazO7+phxeZxypjvPlbZ0d0mwXtgcKOf+kG3+tTAUJ0YJpN9AvWr2X0UrWMiFnMNICBg4IOiGM9DCAxv6HJNdHTa0Snq/Ltee2qV'
    b'6W2IMW1f+FXpOWbYFxoFhPJs2/q3etYGO8WYAOGw2ox6k57d6QGl/4uy6o/WoHx0itgLiMWKzY2VyyuragDk9fXSis2+Nu2ZNegm'
    b'i92DfePX9SJ6jsJbBhJX9bDLUJK2GCULZqF+/WdGg5gSEGpa3yHCRwH9CggAwyov3pQMKX4qYkOX8IfQ8Qcl5v5lry7OKtOPDeI0'
    b'gsrP8Su0Cp8OqB7sLWGDIJ9+93xfIwIExHsaYtBG8UNYk2wMaBL6Hw5MzYJD+e/0sOQufju5KyQcWNgYGrt57aNWGsvIQTdKTx/r'
    b'0D0mOtbvmEgvgd23TnjMRgzL1alB+gURnusmWgXCg4+TjED6EI9FJWOIQQREM8oMDCMmzeLH27b9pZMrQ+V7EhBAeQ6WnuNas9ZS'
    b'rtMC4igOWj49FpgOZRDGQlT+TTCse3Q6NobFR5JNot/wcU1AGCWb36fms+EEo60bflH73duHR5eoksElwRKVcFnX/WLZSKTwhdBv'
    b'Aspc9DnW0LOnxjIJBYLNnHA6rtlj6SdRp4BIUPmYBnV9UM+WbpXpR0C84by69kxHKGs7cc4C4kc+NRag11c7Y9ZtPxo0abRF0RXb'
    b'ImLhlI5n6dSiUAlKe17nuvpGlIEWojLYLVInfCZdeyygFxILq0rqD6HpZqxgawflJVR3mvLczjDDp9LLv+6Xf5Ihhk8F9KII1Hne'
    b'ZcfS07JfAeFZgz+ml+Y3433KKc0uzUUvfYZruFhlqFw/AoJFWnFtlzmTnsVGzNBq/Jy4YY+NgRLNWG1sh9siYQuKNk6Hpv+n0Wrd'
    b'02/xqQJKWwZ/0KlVZXDyUa+IcnTAGOvHzw9IN098B15MGCx1PFA1aIXy4mrKBjoNO1urTrw2r3kYgZbSMsaezm1Hi1D5sQww06+A'
    b'UJ4/MpPhDn1GdFr0a3pn6rJwwEGqkjt8M1S2ZwEBlG9zml3x8+Atin3kl/wvaQ8NbtgjDgK+bLSmzD6aMyI9KZ09Nfe5/dPjr0/D'
    b'bbVNdttOWsaWqvYH2rTrS9OhlReAjRR043eJYgpGx/CN0Etc6dM9Q3UgNE5ZOBxgGOJTM6DrHPSLr+yLMUqwgPglsw92v75WUUAs'
    b'S2WaKRh629a/VV3/ytl7hnv8X1OfZ0ZOVhEQujaGyF2ilvdmoRHemi4y8kgzdmgIOu518gzEEGQ676fOuw+tV8fjHgoTQKaS16Pa'
    b'9ZPKGx6TOkIXxV+VXAlGEn6gWKeRhhpS/fuytOqlvuIXTDzMtrMUviaq1w1dqwi20a+hdC5g6z8BVehloXeqWPYlIFguzuzFUdEv'
    b'TWgSTH3+oIqQ6QRPW6bZEegHPlUJys9ajoMWVNd8PIhdYowMkxgIV5WYNC1S7Kitql1ia7jsjuuqO86zVRlc+RhanEodLqRrNmjY'
    b'Ywk9yAbbA9JQg+Xa/YSn22vtYZ2TZkAfgZmNs5bMO52cfNVx/56I1Z9VgJBJ5KSRARoFwoajk8YG7v2Tn88bdFz6/7E7rx1d1g4x'
    b'o5E0B+KnPO5TXVEKBJOGFvtauWqPHfQgd+lFYIThoZIbds9b+6vMYUvflkyOZqJzaQiCESd6S6efsV/8/sickdEn1IawK+wXbXcS'
    b'aWXD+W4Ji7bDX51nqMysW+WZPWsf4U4t4hqVVoWODfSAWHRjMZcFRM8OVKpjqyUvTN7gMak0PtBFC4EPEQpOx/37LBLX1+1pw+GM'
    b'jJaIUAUzwhQw83aVNqq2erCdAb1XqE4WfiEQaL+juxhrUOjBkhvqJ1aV6OW7rlZLUBmGCVdFlN2DVJWQWc7HoF5Lb6JMxVSTjiwF'
    b'P1USDpeS4MjIGAbUFpllS0GOjkprHsiAqDoW0b7NL8khqhg6TxTsQHXAQ41PfNxTdeoTeLwX+xVSHqFgreG6XuRGpSVHFdTA4x5u'
    b'pAVkh8tSX/mxV7w4TsbLjNkFtjK1kyfV7nBMqjTToLxMX6Yt+k8/+uijfa8r0bXfMJ8k4XC6Ls1kJGGmPOuH7cseoQ/AslgCcbCU'
    b'Vkz/0PqyZsAL5Fwajoh2okXoWEx56ndoFyLSX3RyRkYBtQs6GdpXWmHJoqpKzn7Kt5T8boNEhqpsjExQOQI1l2cAr6ntP+rTkwtL'
    b'4/KD3yDNpyvDPX+zLQID0AFL76PevYthB2O3MOroeLc+2EHnwU9jfOeRM4YGtY0t7sg2i3Z4luJomoHTb/x8YOKWgZGUTid0LGkS'
    b'nQyXzVD+CJ0gomzYHUQ9LVcYa+hh1yEcxKhprQYvYyCrrMrzwQ7zQSztERZIcq5xvJzHkh0NorINJGP+QO2CRVf0/CecRBrrLWhL'
    b'ycb1uqhjpGqdpw0SX3VNj17EycEwTWlid5iIUAaVYHtEioadjJbsUdjX+ArprPIROVjHM/qwsShGv9el4UW6ZsojmiGQ0CYkuCYq'
    b'OlVG76CtuJNBrY9Nb/V/pf5jCwjnO/3HIMnUY0ftoGz36ga30d3mh+RrcaJfvhhr6AUwxkueYcloybZ7PTlRqUzseWhVriQc4mVj'
    b'p2BKFbvFDhstz4pmCAflwQGGQDQMeUYmInDG3EBtYIU7kw/Vpl7SkTgkzKIVK4T1mx2vZsR46Beqh1CKXDOt0uxpkePEgd7aL4GX'
    b'kTbn3aBTldUpaw+HRBf0gostzvWCcZAihgQCAcFD3ReaNQQEktLXiXDNTkFpdvh0xoRDHdOX0Rz9t4DaAB0P9ofULtEW8H7cpeMq'
    b'tbUn9PtlnyucpvqF6goNRZSM91yr4zZ98wJ6EQ3WWr+cngwyys+4rWF9Bi/czB5b++mIAGmwAisNQ9J++1AQ8guB0pMLbMb4wp0I'
    b'u7W11CoBgkDnkqH7Km0KTdTtlPYCU7MB1HbROrWdnmNC6hoY7qmLOpOAmD9GyW6w9IwX45cDk77s071jelOeA2gEFg5XmoWD6mff'
    b'ggsedmBISgtwjjSPG+lh0FT8N2PcofbhNnfJQ1PaR1vPXp1Hk2A/WHwiHhOt0G8CzyJcSE/GdjqZnmIzqCy2DMpRHiHEccamR/Me'
    b'eikbzKDpJV1Fsvp0T3DPcMkaBAFBiwC3+o13GrEqQiDpGoz7UCf3OH/DWg/9x9UVoyZOXuMTtSejJdw2mJFIw8nDSuu4xb7y4Hfz'
    b'MWWdFFAaGijMfRjhofbUk4Gb/CrL0oBo9+7M6KxGZ9ObUYGNikWcPRHHy50kezuo3FMWNnhYFiqf/jO/fMTXwPYR0p4Got+MMWeE'
    b'7lLabvcyzIFnLWKMwbfVdzxtrRGD46oqswzK95ptWHumpr670Mmkv0662mg/m/LiNEh7o9600hn37NwJtQMMqJcUQwNemo8X9QF6'
    b'CkCrMklLKLQB/ccSHTsbuedAPQxJreNO2yEalpK7DOlXRPPXmjzGcMdzf+r99Xu9vz9xRRr8YPT/7lb+CsqPd+5ZhIHaxEH9Jl5q'
    b'2pqfmbiemFpl6KhOp3aOcFC9TKsOFK9jXkAvCYMjkjReXr9CIsEfd4uIeiDcZy+7RyBM/osiBAA9SvGBdH1iW37ofGMZmWq+Q0xH'
    b'8KADOqKRnqMDchzJI3QUSt/lrBgKWefDULKl673yxq5YdCSU5QhTizpu9tQMt8fjFlKpfbc1kma0gF2kC28yv8QLfCRnqQwEi8oS'
    b'UBSnFyLwLNAxfB78kT72dX4ztTlt5HyPeXBdkx6j85iwopdcxuxB3w0j5E0PJ+gA8GMIjcFj/wg/oOPahx9+8F1+W2i03exJee9W'
    b'21kuwm61TO2mJ83B7fqo23OyOWCD6GgDyWgB9+DJkarQJPoREpRpLqe6MD4mewTOUYWtQ3nT0AKtouPQwveJ0YvhTNf4jBnDB99a'
    b'3+MG31a/8VtY2izElbZGFLNmbltMM64XDWWrBNUbazOa2nNfnV6GAfPpBaZoVMlwiZCoxU9Bda2y7eGI1M/w4DTDn7d20XUumt7E'
    b'Gw8fqmLwyqgfDB3KAkDfYqe9IPe2+yYeahxIGoba1ND2tFT9YXNI7djHGX45GX0gCQlL3CR5cUxp3puzJ9CoqNc2hmljphqZ0nZ5'
    b'wVfXoYXOo4WkeBMz7ycPPYYOfaeX9e4JPhTv30bJ43xXnZsRir4MtSWmPBl+MLU+I5Shzj8iJi68c/uB6iUOZSEc3H7P696y5lAX'
    b'kpBoMuy03IugKgjbZeHA+otYskuafpPWsAlKO6A9uAc60NxT6d4wkGEEHb9NTcYIhJT3NPQ+J7FfRQh+fZ+ufjTKu9LMe1m/pw2O'
    b'Euwqu1xpDDs+7He7PNXHUOd8Eg4+sut3tjnUDYSEXm5h4BFxxM+hr702bKhiN+U3+G8DUor9tyYydYDyJCeZW6qjUT1VA1N6xKXQ'
    b'uY0k0RMp7f4q+0hkzITeHXE8nqYdOCmgdL4D3+3j1Nvr934L7rYR0BOscaTFfvtVB7tu46yU9rw41I+A0L3iqUuYQ+pInRrb72XN'
    b'YVjQC2YK9LAlcfJZR1is70edpz7V9WWPR4vl4qKunmxqSG+loUjztXXuCd8bXpxLXD9qMAIl+1P0Ab235L9wSszW7NG4yd8utrfT'
    b'cZUFBKt5u35L5YkALf5mV10W7WGtqGv5Zuj7J+2DepLmwPfPU5nDBgytF03Y8GJxFyRG3cU5Z+sJanjMTR9JQxjX33ZzHs6J8MRE'
    b'ODXYHtwjHaDBIkRIo+cTpVWBDUMO/SeITcuoRPMVeh9MJ7KAaaeOsTkM71D/b/kb4RdTDB8QGEpjE2cE8mK1A7RNbAvknWFbaAXV'
    b'hx9E0hqO6no99/T+9syEpG+dpjJxystOULOAWAauj8gS7S1JOPAhrMIx5m/L2J2AcIGhVf6GeyPiALzcaiMU8jlPO9sDQobGGvei'
    b'424atu+1ocHqP37+p1WuJ4ebSYPeAdrhU/gk6HiWd+XZoePW0G7jN9/ZTEecj2JnKf3f4xmpGB7quMWaANsetAy4QrraUuE+r7w7'
    b'dP23dexZa6D96BvuatEmiYs6lrvMjz304pnLZg0FHyKpcn0FCU2grCgFHL3ZrM7aVnGJRqB8zVNjbMsWU2cIERKcnz0UU8MuB89F'
    b'taXnu57GuaoTBx+ExnxQR0Pgu+eNALHWEOI7inaI0NDCbkMvb+ZDfQ8/Bx0jfojeGwZBNDq8EhfB/Dp+aCFxoFlIWOtoXoTXV1g3'
    b'15V8HMqrkrd02mkrYxagj8CmOZctrcszHH1vFEyDUR2bpjWKRg2BRupGrPHtTO3BDSNsD05b6bQrPm6KzIJ+r3GvF16cNCb9PoOa'
    b'S136vXj6HsQkfdhYRhVmXoQgFL21ju/5XWA4fraZoYHOoWUgAAgHsFHHcy6z2+fY1Jn/oaXpGLFGnOc434669XutKO1fQWzSvnt4'
    b'1clQ6IKFQ/LVQeh3NXRnzBL0kXCnjh20Sh+J3mRHqXeoBapzCw1ODS1mPxIQFko76B6LXi3S9JvxJ1oOvSENZw/nEAbKf8JCI+wY'
    b'+v2A/7OQaJGE3SNu8GzyOuM5HNl7ZIH6XmLIDfpOy3knehZsBHipFhqaGY1nPRKF20DnX/eMwxbXc8r/D6mOt/z+junaKfp0rLUh'
    b'D98NRkYwWGgQCKY/TW16popIZCwDp66kwfYcEyJjFqCPsgQG1ZGPhHBIY0B6jr4WerWCrrGrlYDQNV7x9TBehu1BaUyZfYog0G/W'
    b'fyAgjnJOaQQKIT89WOpF17hX281/BIZ+U4Zes6GX89CFOAQHYRQnzyoQALq2tK2Z3op+3pMwLO/LTEyMjtAM9PsA6bw3/0/aAVrg'
    b'tJ/ANBMu5RrxX+BZlVYsrrM2ss+dA+m8r49FhfEYIaT/LNhjJoGhy1Fdd0W53l6g8hip9/FsFkiprZ0s7j1j9KAPROCXTf5oUCHV'
    b'1SBqCUSruta5V8dV9hkPC9iXMW3tXqiW+r3BjEHcAJayM3Y+7XNbbISbnqufZgZ2Pkf4RDQt/ccLD6eti81z8Upb47pp8G1VZJhD'
    b'9T0vekn3W4trr+piRgFfAYQbTHcYYebTSbBdsrDD65XZCIZKLJNOwnC177/YSg4DpZ9/K/esc6xxwRjZsLW+0raX7Tx8Axs3g2HN'
    b'rKGplaE02gfvqu8Q8nxz1ZG01U9KbY0o7fMv+vQ4Qh8rNvO1cCimnPiIzYzWK1THYjXeEx5KUCdOOp8mY1gySul3uUdMsQhQP0mj'
    b'B2IYQW8XKq7qJIAI57GfpLD9GDFJu1S+b/ea580ILdVZhh+qh3H6NRqzhRrDr33luhBczgfDs+IxEczZMIULxCArlP6phSE9NXQL'
    b'xokM04Jun4UDhruW2o2u+R1/FwyFMc2rI4KWdxrDxPSOlZcVlgVT00srnevy7gvhqN+via6bea+Tz6cGBtqG6twgKozifv8I8DWt'
    b'tKiMEYYaLJ6LMS2WBIQFBgw60BiRRq868JVIS4ZTtONyY8VAxjnG1GGF12+Y4QLuwS53QMm25MfyYdKKPUT1O3kJflRmav1Pxk2N'
    b'oVs3TJ1bj1DwdXAYwhZyA6bTvR5sEmQRm5P8idy7N2yLaMGUQqRt0Tt+1O8Zxo5n1xHhh5EWRp8hYBLIL0JI3kRYkIawIq30ndZz'
    b'jvQoVILOpdmiYqoTKJ33/hHPoGMthkJdAxsX77BVW2r7jBkjDje4TSKMYXzQZMDkuLMGbeJeNeAnVXfDVCjQuQi1r8ZVDG2UxlQe'
    b'WsN5EQxU+ETod7LiF0zJ/ek/AqLQIPSb/UQI30/elo0TptK5iBSuY7EiVenYPa7QuNMW8voPozJMwVayUvSS16SghTUY8CwMqJPo'
    b'Si3D7+lc0gIQhm2HPkDnd5uRi3tkqBDvQULUSS2he3mGb6r7Zd1Fw734Prn/jtfvBpW/S3WFb4wFAs+VhMTuQdtPxohAH5Nepdg0'
    b'GPLvM8EoNU8hqt7k39AwNFBjxtsz+UMUtgMd8aZEENxUgyzsBJwXwWgwdajq+r3W6vsMJ60EXWdjyqO/DeNtzll1D0Oo6kV1pif/'
    b'+26zIsqDTQThil2hpfVf6c/5+Y4nLaUddC8rLSDSQivSnk1aT6fyCAXljUVZSdjVCX0HjKyttIZL3LezZUwK3Bsz7x69gChpE/zf'
    b'00oL6BdqQBjxqLswwAH938D42GPkWDcA9JtelzS2cSt2FjPzYgQMW4UoBAkNVtdo6QoMUynPKV9jhpsxPa/LnyAAq+tEQBBZq6NV'
    b'P92PNZ2TquMlhh0+HeDZzVBdNQi9c2wJPFthS+AoQngixAsbgv6jOaEVFGtZ9CzYQ4gP0veq3mb4Osx4JK0h2bAgImDX1k4yRhD6'
    b'yDQy/Apm9Awi5rUHUksBPTGagOptXnm4xj1mw+Y8+r/BvXrDfgj6T/BdgpkmAfGay9P7t7TEWxBiOMNIN6Mxmykx8MUwQcckIDC+'
    b'id/v/wp1IAxcpAEefoQ7ut8fw6XN6Vn13Kj3XP9KN2ZSHmYVImqYyhVT0UrbYg0IO8czegfYd5Jj015nS8Jw4O8F/M1YZIVwKtqG'
    b'noEjNpViBiZjwqEPjfEPbeKmhUPSKqJndY/U91RYO6jel+l9zfRpui8JAZikOX4Brts48zDnj5aBUYzweG2DmKhhM8UIs8O4M3Yv'
    b'V1l8MziPx2YSELH2QUfKwCAIy7bbD+oc98Isx1UEloVb7JbuOiOcu57rJRdpC2wOaSrYSVG/7yd675IwQpuqfccp3Se2mUO+BlS2'
    b'NezXMW/oPB+hhsEqy2BON4YYdigNg91BGo6z1gLVDTMyFVfMougaaQ0BavYMhlYaC9BwANrfPDRpBdWX3L1PtRrDI4Q4r3yM3+9E'
    b'U1BeBA9luA7TqmgsM/wImoHWoHxsg3/Nw471pOu43b39/sjYAcrzop+rPHtTDDNEp3TPb/k91dqDqz5sKnQUaFvcQ6yj8G9iN7yc'
    b'py/nOcwgNPJLSZtQw0gOVqjKNKChxXBQ3fTGMGaDvSJB6bvN8DALzNvRNdiMRN7QEJxcQOeTYTCY18/PytW/9/AD7Yqpysqqu/Ku'
    b't4AIN2kxNNOC3MOnrQyIStc4vxAGDJ1wIONdF8+m+8GO81SrZxgUqpdnxKchvnl6vxYM16XVvJ1nKDIaoIaxVI2SsW4xpUXD8e8r'
    b'qML6PwxVk2EEhrEZ2gNQekwF0svSkzqZ9PsZLuhnw1BI6TA3GkAx81GG0ve4d0+9ffgjICB07CsuhcqFkVV1nEgzIfq/00OP8ITU'
    b'ORafkQ8DYLGrGVqOzuEif1b5Bor/2A26xr3cC9dHGFgwJIcntEf20MgRnzLaQ42ERoy/QjHLQUNyI7qMoNBx1qJC0aDdkFG5Y4Wo'
    b'7oW1BdgJMHY2LDlXGoa/0xYoDU5ELkdvzRAqhk/6HQJC9DEGysjYGQ0CiRB6KpsWsBXRtZSGx+lB7oNzPAOE0PDzvBYVCDasLq57'
    b'ujkBQZkEg6jQGNJv3Sd2p5eGdf2MCQPqrxrPizQcGpCFQ4NGIdqp80PvbXSdu3QddpUu/CP0PxZ6eagwwysUJyOr/EwBspqSCE36'
    b'+eAJGwQPK1vy7uxJQFCP8m5RXThVEbtib3pHOtew3kXnEFbE7MDQyrQnS7nR0hg6FNO5w4IFIkOJcLtPgsFHCNsLM0O1D2My5gFo'
    b'OGrQL8NYJUERlnX/pjfer/PPzmYjQ4CJGYltsLKVc5PuCaY/Wuqt6TlTpCw0kUID0u8kIG5WFBDLqRdCCHkYgUaysR3Tk877Ub5Z'
    b'mCb87kLdC0F/EEQI8gaNwcQ7WF1RY8rI6Az1PoSjW65Gl+I3pAaXfCgYjuB1t2pUjFtW27eLYH4EGQbOA6KG4ZH+IyCYQfm0CsNQ'
    b'XoQd4ZBoH4JBxzlfj6B74DnwceG+rpc1BlH6ZmgM+Lrk+JAZ9UMNC5WZRojKHDMdLRohvfV2MQ5GuTl3rNE9wDjMFLRkCrQR3StL'
    b'q5e10wBGFb53Zm0YRoQvB5pd+ial74OPxipRLU5VGRkdoYaGcxNje3rkax5uhP8EDdJaBTMJaBX0WOp183x6XdD7ZSMl7B/4iOBE'
    b'1vD+/T3wFj2mtJeVv6/AMBkZA0NDDzwTUblR0xt6MH5bWNCIif60UmnZl78P6P0RMYxt9ohVEUGDLQjCb4Xf/s8OWbtE0uCyUM4Y'
    b'EbgB06sx/EieedGAU2O24MAWQM+3WmnEnMwW9BbAP0Lv5z4JYBZkoamxE3YIgiSAS0ICH46TonXKM6+3D8gYcTCOVyNlGpI4FBjF'
    b'kiEzGnZq1G7YeA8yDEEDec4GztrXgIwL9A5iez0JBXwWELQxC+F3Vbw/3idHpaG17aCMjnkhVcZ4gbGvGi6xKHDXRliEYdMNvjwf'
    b'DzETgvMTTlpEUnqW3rDVeopJAOq/3gW2BIy5a0WhJYgipBvvyO8nDMAloYARmPB4GItbep9mZIwdaMyiJCyYh0+xDQtG4AgjQD4P'
    b'MxAqjlmRlepZWeOwZOzG1tNxKtnjA3vNsoend69imMUU7A2EQRIAiZSeCMGJ4Nird4ANouNalIyMsYcaOVOPuHQzPVeo0rglc2zD'
    b'KGVmOS5mwRHodRZD6TeOQd8Qk0ljmRvhwXWxp+gecGt+TPfD1ClelOwHgpALb01RwzOVn5XnT0MvlWeVbQy9RFlTyJifUOPHt4KF'
    b'VwQrgZmYs78iBgmDXOpZlRaOWfwmraSCIzSwZaBt4M5Mz8xOU5tF61QvRr7ndHxCZVityWIuVjOi0dyNcxTEbxHL0SPN/yHyLTHj'
    b'67bCvkJ9bHa7Rv83ihBWDI2I18B9xKY4vr8GGwLP1eIZuH+GYHt0Hk3p0Wy8zchoATHJIjHNA2IU1Gl6UHpfArkUU3llhmsmzsF8'
    b'9MYQ+Sgrwi8Dj0q0FWZSqBOmhBjyEP+AXhshk9Ihen7yw/QwMvUUTM41ErMrfcb9kAal+0JA6D9ChA2NMDCGQNC57KuQkdErmBVh'
    b'dkNM9JgILQOhQW8NIxMKDYYtfC46CY9mIl8ValW2TCkf14ecxnACYcR9IuTQjl7TMzyhPPdMqvE1I2MkwDBAwoDVik8hONQTvwET'
    b'6khsBYYp9NKpx4dZY4giCiGSBEk6dqKU34yPBoABlXqpHyHF0OKIrr1L90LsB7SCZ0Ss/BzaMu6MjIxeIWakd0ZlR/MQYz8ihn1S'
    b'xNZ72A3WinD/xkC6hRmFTqQ8+HMQcWut6kIQvaTfCKUIyst19H9R9lrMyMjIyMjIyMgAU1P/P28LFlfec+STAAAAAElFTkSuQmCC'
    b'UEsDBBQAAAAIAAAAIVw485/ZlAkAAPAcAAAIAAAAZmxvdy5jc3OVWVlvpLgWfu9fYU0UKZGKumCzo5FGmp9xNQ8G7CpuKCgBlWWi'
    b'/Pd7jo3BLJXufknR3s7+naUfLm0pakfW7Rv5LKv+WvOPNK/b4iV7q8rhnHqu+5gVbd126YMopS+LTLbN4Eh+qeqPtGrOoquGrx8P'
    b'1kNHWTtX3oiafF7bvhqqtkk7UfOhehVZ1bf4BUv6S2Ttq+jwXnquylI02YV3p6pJ3Sxvu1J0qXd9J3C0KskDDZnvR+OG0/GyuvWp'
    b'F1zfs5wXL6euvTVlisu8dk74K5rhSdR1de0F4QPxo0fi+4+HB8/1fMqJexg63vRX3sFBwpLH58M3t2O8zeC2G3kJ9da3fbhdV43g'
    b'3Xzb89xSnOBG7hYe0MPLoZt7PgnUd+SWXkRQyc/ZlZdl1ZzSouaX65MXXd8P9Ehf3w7Mv74/k3E5UMtRAOs+xXUl/sJCXz/QAgW/'
    b'HvC3aq63QX21t8F89lUpevV1EQNXH0XbCUdZcfYEWYv3jNfVqXGqQVz6tAChRLc1NxAjn/+79UMlP+AlONQMKWimEE4uhjcBZj3x'
    b'K3gT8GrsS1xiieodYxCJwidoYu01+wTPlHxOzjJqQFIZSKl9tK/+FUaboSIRoNooQxrqxJuoTuchDamb1WIAyRzkGY3gHF0/EJcM'
    b'Deqc9THvyLRqUWfkc6TIizwvCouiB2ZZ3Qv09ivvKg6/ze0CUVOkA89vNbgL/LvfYcADBmaCaZoLCTZCwlq/f/xhu/1DFBZCsjFu'
    b'0SlG8io82nenP/MSogz1HkNIPQRhXpTFOpgw3rVSnU5dh7OaCeUzP7Py2h65x/0y3toDHOFwjNHk3sYcQbAxh60MzQfsNGnN+8Ep'
    b'zlVdTuZIkiIvQ4NeyePmTsolvLzQ4hL4RumH9pqC14wvUX9WqLfEm+LWIQD8jfSzFhkePtJjqAkDElzP5HO8qYWnTAWxCm3Pv+Pw'
    b'eLkBpbbdiwWjPAckvAFoVk0vBlCzhdKGO/yeMPW16qu8FkChwsh1xCuw2qdN2yxpQOTnVS3m0J9PKH2dVIaQVQ3foKdb94Tgow8o'
    b'hOktiOn3OEZ9IqYPQ3uBD0Pn1FVlhn8cfhtap2vfwAlltzagpkE+ayFB7K8FLe2nrnXQ4mUvByEUaVMgLBwjtITnoSEuYHhN2R1x'
    b'rxe1HGEvG8T74KjlFPlYBTndopRhYcxkru02Vu6Y4JsDfMtVRKIPgov1cGA0ogoWk3qntAHnCIQSGX/nSESZRib9FRZoI+9znZ7R'
    b'iQ53NmVb3Hpn9C4QcJZrnQITnQE9SjmLytJ8+f5zBm/haTvD+yyK49DsOK2U6OfUYJCyLphUy7xBqI9L3kL60hYcg00nzBCRn8Vo'
    b'42UsbrYx5ynFLF0UvgDm7CxorFa4PJisZssSssCLk5U5Ie//YrFC40dCKVQJlFPXp6A4z2OUkpBCsWAZUUEBQViPENa5H0MO9Nhh'
    b'AvrEDwPJXbFQUv96MooKvQk88HOBhvrO6Me2jkfho1j4IjcyjouMhkHk/a6YXsAYk6o2y2mkxLSp/7fkA1d+iAtFexF/yuYfi6fD'
    b'92ev/+zxL2XhJnLFf5j4pc9/l3+wTUQL4D/yYupb/FetU/NczESFKyLpb5MiRTRKVFIMfiEpQonAoER5O4NXqkUBfvsGCcfECshz'
    b'g8p0LJIchZ2IssZzuUjiki8K+lsFmaBp1WuHv9sGa/T+MC1tefbmRK5S2T1u7rGyzL1GQaGM9qq4eC4Uk0lB31ZVCxWyPRUG2zLP'
    b'0yzfmgo4VmAbuC7BmuU/HukBtiErdJU03CZRHhdBZoumSsAlKdfoAUs4x2m73EjFsBjymKr1vcRVWlSBCZI9qZMTaFkr2wz7L5i8'
    b'BPCimeIBkQaTrvrFZAPV40WnHey7nhxsQfDP80+R7m71gNLsFqb3KhYHwuUXAuvwEPoR5EIaLHqs0FfQt8LTESW6HM11pyC6X0Gt'
    b'S6URJa+QXcVe8aAJRMn0Pn5uMf4nLVS2LqPHZTzulFUnCkUVPOx20b0TFqDb5vnXMIpB58qwc4UEwvxY96GFF9CSMGr6UE5CtV7S'
    b'0KckVm1ySIVv+lMr5ThYaLiq1HjgQcSkTIqDXlMZh9IylgVnBydWi1RlpiQJXSlZeBgXA3VUloUMWWmr/bc8yl0pf6qLtj67zZr0'
    b'iExgzgZYQXagmYulPOhdB8KYOMdIbStuYxBVhuO2P15NlBpAhzLMmbkamneZktItYlEm0VLKbSdyT0i2djEj5Wx/p7rwk9h4AYB8'
    b'HgsZBAQlWETTUWGo9YKCWjbVj/3LnTdNkNqP+TH6jusmJGbj1/PcDcUzXJgZw50AMEUVdI0yvNc3st2+McQUuS7JkazsuAqnbwYb'
    b'OYdCH+6qULMnKlA5mUz0fftuE95JM+E3mXriL9fpxpZYJQd29NTAR01HNGfqrRXVRbKLXN2vWG0/JmvyEOW5J6W/1g02x1vy4+Ak'
    b'xJS7qUmYO/X5EY8FF+snh65tTjuPJlh0q/Z3U+bMT/IkB2xYwHF/4fVcRuWsYGWy8ZFEuQh6CLao2wnOXy/iA1i8iJ7gy0Mn+AV4'
    b'7Fr4ixy/CKfk/XlsPdwvMrR7Gw6g4he8dhEQHE/XTkjR9U4nylshSnByFcZN6+gd0RTi+VPFgB4XkE/eQHSpUzMbwTHuie6gSNXI'
    b'qkEjTwcdCBxwXl0EqO9ne3PKGuMB8+/nmc25v41c1D3hTUmeLvx9XE3Q3TSfy8kFxYr0a9tkUWvQRM2RbQ8+RtXXshy2ZmbeuKnK'
    b'RHsjnt7c7rnjHhZqy8HF3TmRYRuqBmuGYKqG5Bg8Wsqa1BK5Si0/CLk35x6bcE/BPqYNT02JlrM1FHLnDTU8HavHcT4yaVuPGndk'
    b'Hqdxy52Ns38zL1sOegi5MybbO7Z0DeZG07jBTM3MSTNdAjWuZ0vfDZ90M6BTn6+rhSCcHa3gdfGERQlxoDbx1SBK09sbRemRUTZO'
    b'icwESjUfeialbawWzMgUE+CdCZWqFU1dNq3qBT26UquQVa5YoU0TLcPixBcSV0SnmZihHs8K3Ezv742YFpntu+IS006Kf8b8tzqD'
    b'kYr+i3G9U7YaR2e6vLGHZAhhQ3G2502uPTIz/3dgCbbfvZMdmGEWzLCVeshetwu0V1GzvTIC0Zr0DFB6pEPtKetuRTIOkPYSjr+0'
    b'O9n0wktGDdxZp3UbuheHdi/pUQwQ9CkVHYEKDjs05tprF04WCXatuR1IZCGWA5+7eDjN51TogUjZdmBnwM2ildzLAeFWKdo9JjS3'
    b'vMNIpEBqSl8xYBQg+/8BUEsDBBQAAAAIAAAAIVxvU5HvaQ4AAEciAAAHAAAAZmxvdy5qc6VZ64/bxrX/3r9iMnYAUqK4fIh6relF'
    b'EqRpAK9zkRT9Igg1RQ0lZilSJSlplbWA3Hudi9w8cNMAaV3Abh0gfaBoUTfpwwH6qf1vduX/oWdefGi3m7bX612RZ857fnPmzEhR'
    b'VOTeRmffQggvM4KyPA39HB9+Cwh+Emc5ylbTu28hF+FZni8GBwfr9Vpf23qSTg8swzAOYBzYJXeyzP1kTu54YxJlIPXG+G3i53qQ'
    b'EvIOUc5AA7740/sXP/tftHvy2cWHf8QaCuKS9vALTsuBtvvRD59/+n6Fb1HSON9WLQ1Po81iRi3SUCCY3YePzp8+wAN8bFrI9vqo'
    b'jwxkwi88UVJn1YnayDo2O8ieOSsHa0Lu0YPd1w//+ufd/3x88X9M3kZmN3JawAc/vZZpHJsOas/aqzYMWcbM7Bayn3128eTnUqaw'
    b'CT89ZFCjpkMVHTswOrPmdqsPY9a8i5yZVeh4+Cth1wTZtu58z/EsZIEiqqqNjFVfd7w2faKKW22uub/qz52Wac7secsG7wp9KVXV'
    b'piG0W/1ZD2LuH3dB8cw0JMtUsszakQ3xQZgmxNrqzWzJMhZBdX7AGDotO+8g9ik58oXQYkUOcu5YMCiHgpgOQdDWzGxTZ52VPTdQ'
    b'b1UIBwsxUe07YKQ/M3vv8KDawGetzMJILPywIpqBbqs/b1moy2YGXjBwbSkkgmXs52ESIxIpuTfVkB9lGlp50ZKoAiAcNWFO5oCZ'
    b'SeIv5yTOdT8lXk5ejQh9o6IMYQiFAVJAh8oEdD/ysuyuNycgCtSShVlAL7goXkaRYM7Jaf5KEuegENgZBxdISb5MY8ZECduq37Co'
    b'XhWue3meZv+C13ffUtiShUVUuB8kqcJFhyfaaoSSQC5MEEhDkincinA5I/lL8B6OlzlRTjT0FjzHU2Wlqt/seQh2lBOyqXu8CH1w'
    b'mEeFacXQzlYhWb+cnA4wRbYFS7GNtSCMogGOk5hgDSpRckIG2F+mKXj5ShIlKdYwJ7fW4SSf4YGpt52CFoUx8T0KpTRZxhNcG3g7'
    b'CePKiJeGXmsWTiYEqHm6JFsRG3iqe4sFiSeKcHfhgSXtbDLgJWYIwY3Q/fui4ujTLaRFpgSkZUZ44Gk8gcCVmFdZQVwB6Ri06lkY'
    b'KzFqoL6pd60+aiLT1G3LUYHU7tl9S3e6dqF7hVpcKogSmM8VWN2W9S9ezktDd5fzMUmVWM+Tb4enZKJYfOqKWZpCHhaZwiZBCwA9'
    b'y5RkWzlnDMow4rouDufelGA5Usz9cIjpbOye/Ofuv6Fu//7BxYNP4P1NPNKGUFA0fPHe17WR19jImMp8+dvayMt4NOK531YQMw5j'
    b'Ws1jsoagF0oJZCSQHFAUS9dL/8RuQONzA5190snC51/9EXaS86ef4kPBGQbKC9SKPvMyhTEC/hkB8M8J2nCkSnY2MpUjqr5YZjMl'
    b'0CO606lV/0WGXkpTbwMbXzJXqKiGlGEMJaPI9kh1b3NKjaxHJJ7msyY+f/oIl1QKXwWjv/4ZYZX7VFt1ANcFcOSZEmtonozDiGgo'
    b'jGErhoUrk3PZsTNubBBvNeX7WggenZXJ4WrUYsYVJWzqjnoQqw27Y5Tqj+yB5XRHh3sAKYbNvjPoGQ4koFRg9Qw555eDCUIA77WR'
    b'8En2oSyQFEDC2Y6GZs/QTNsYDYaOAU9taUO4VE2S0Fwo1ucAMmV4qm1GGkdPJRmyhhGfZO6wiFR4QQsTOCFVoSM0xDc8p+sFPqD7'
    b'Rt/sWUFAn7x2JyA2fer2u2OgjYbM0ggNqIjTI/3AoMOdju8TWqVu9Nq+Fzj0yTFIzyeFiPSBVvaI5IiWONc4pB+3TJt9NpuqDED6'
    b'+naYQ8ZcBaqSYlp2k7I17CZT2TD7agump2HBzuEqdKjVUQ86h4UOagf0QE2Ve94eUkpz0qDnljAYtMzDOgPT5A6Hp828YdPMs6e+'
    b'tml6DcXuNXsN7rAKI3yyh8aoqZy2ihe1odsGyFiWJmjmqAXCZg+InbpcnWs0Kp3ZQp8Ave+/7T44DMr1LguAWgefbEM6z0YVy2y2'
    b'rwqHedvu0gzYaukeVWg3TUeIVCVqTGa3FsjefHO4u9JXAfLFqbbY0PIDe4ayOFWbGOEme96o6uGeiomLj3GTK6JZxOgV+apnUegT'
    b'xVRldcJqDRYMk67bUcXS4SXz3i26oSLWQ7k4iFpeANFMo2SNqbGbZ5MtRnzjpm9seRUUvu+72MEoWXh+mG9crFsOPrh9r2L7CnPX'
    b'aC4U3TyTHh/pve6AZkQ3O01AWIMuGLam+FKByeyaqnrJrYoG6EwGsKlv91z759Mi+h6MKP0Oq9MuNg3jyiwVMMU3Jo7vQG0ZQL0J'
    b'gnHQx5e8NPWeU9AmXjbz6I7gYmg3UL+rs7FNBHpbrQmJvM3g5hnNRYsmgcXftNWGo26zQ2AIU8Kq9qDqRJykcy+i7RZZQSkn+HIa'
    b'EMvDixZkwriqcgSubrabeqfNcm+ajTL9TctUoUi7Zis4vCS3JuF0BpgfThtQU+zGFH4C9hnAZwDE0WUhL3e90zDjK6JYLSmZLAHf'
    b'Sracawu2O8JTUxgYhqPGYkilRppRXTb78PPD1I8I8k/pPHm5YlDY+BvxZtK3lL4wuHWcZh1qzZ4FNa5rUTbaHV8JXL23l15ZB+Tn'
    b'NR6dFt5suCf96wyZJlj6BgW23r6k4huFTN1xpNQN0g3gXy0msYXfuzUVTOyQcPvmmQiNVyCsbm8dTG/fk61FQb6ixyDRpOgD6n3F'
    b'2hUNBbQ5A1hxhjaTFAso0LscVrjhlODWDjZsCQ/oEo5Jvk7SE6iuYos8qlBbnISrnHSFQrOtybPRPXo2unm23sKf2faetoBWkKQr'
    b'8lK2gFX3pgehyOPSPz7RiDq+zHL3itZPOOZApG2naANF1vewQiFK4RnS6tdYl0AuB3rtjtqY1UHdbvIxs0ehXEVy+KINFatvjKH1'
    b'oRVr7Hm0dtWLMq/DNtRhs8EVOW1aeyk8ahOM6FzoYRyT9DvfPb5DT8gQNJyqioZSdH00O2pTUNuSGnjQBNRPuKDvEnKSdKzU8ZKF'
    b'7xAXcFJNN3CFuXv1gbdlmj3E/lh2h/5eNXtaCSOmC8vppF3Y3EtPYJfA5emeUkNoAMNb/c5hCK3f3oEIOpkGOzz+x+sH7Z4Gp5mp'
    b'G77Yo9VXg6mC1yMaRtMasA9HrjtmqemWu+gxnxCmy08yxVMbqUrxWVDpoZZTo8u8CrXUGVi6rV4pVRuvwYAO6N2Bbjts6qsnLpag'
    b'cuLdvSpR7JM3+lY/mEz290O9SwsJi5SVjyulC2aoU0Uxo4XLtCoGen7fIPXmpFoxaXntVNi7HunADl1ht/uUnTpRJLxlGgAXq/OS'
    b'aZqI/vKrwFani1q93rFptJHt7A12e/C/Gvh4TBdWxVCnKNIsynqBNvjCbrHgwGmrKM3jCRxIgnICxEJhM3BpqUBTNyZQ+qCLYBfC'
    b'GoBxCY3jXrlNvYVLYJlMwhWsBNr6JCmtgihbzEhK6mOchmu1jR6gGVe28OJSRYtZxlrpQE0qSD3mZl2/pEoL8l1eClFmeouBNR6L'
    b'ni9UrWIb/h9gQYHsx9M6b1M8BbHsGXhAUj2/CxA2uRbopCKuuHZzjg7Q7sMvdk8eIU7GUiHNp1THipXGTZS3VJTj0mRNUm+t+Plp'
    b'fXLSJMnd4qJxSnJxy/jy5vWJgllmWwHt3YuLUuUFKkPvXF4AbXq6jOUVQjX5/OYJBiuzA35GYc4fk/gN/k3C1gUtVckwXiyhvxM3'
    b'WNTh6ihPr0u/aDC0IKZ/6FMOT1uB2GWsQ4Gl92hJ+qrnzxRlw/Y8LjrcHCmUBbbaCfR4R/xiOwA8DOp0dmedA30E1bbqwtzL/RmZ'
    b'uKUhvtVWeQArJGLAC8LpMiUce4wqM8le6lexfJdgN05Y27uhO8K7x3+4+N2z3S/fBb+ev/fx7oMvnn/wDNPT3cWvf3Xx8bPd44do'
    b'99P3Lp78/Pyrv6Dzpz/ZPX4XIPTo+Y+B/uTR80/fpxzPP/oE8IXOv3wKXPVl5ot1Ci7DI1skfK15izrjjLHR7yAYapl1qfj5408u'
    b'fvGgzj8nube3fikJVwDRZHdfwlvcFDnmt2RSVwn7mUblazamgPlZfakzkpRmL1Ked4ccaWL2RHugXTXE+omatTCqm+L8tKYleyPJ'
    b'MudDYv1cN+WXZpzNprxJHRTvzz4XV53qYXKdPnz+5bu7//oNOn/29OLzxxQVFx+9u/v86fPPHslU13Egwi4WDr0L15gyXuG0CaQ9'
    b'jEaX7s7SZH1FQsr7AigbXFSlrHoe5nD+5JS92zbYpPagkm3m44QuGzomZ7D4GkKty1+xVYSJzIe4yxWX9F60zxi3WJSinJdnE/BY'
    b'mKUu8PtcEIeCC9MpRoBJ3hKLz71vYGrfnKrVHHO/Lid1zPyDac3lSuRgglSgsZ5vFrDzi9HDsT7xcg+gQL89WIva6p4Ul9vXoCQS'
    b'6w+LvWt4MmLrThQNdPHVHwBAeC/RsIMtIYMnFK9QQu/fZ09QR4/ENoblt7m4LkgLbOjnUED3ZRfXyI4FZrDYE3GTO8DrhihBu4fv'
    b'w9qAscLGtfFPSOanoSh0woD6/4HjPhh/AJ2Y7CdYz1KCi2ZZPQSGat9RGlnGcCLQePUrv6GoofB6kGuguio4mby6AiTeCbOcQBut'
    b'YD8K/RPYZQB1xV58pLMYkgLU4z1I14poGGmXGkDR/2lJvRXLlmOW3Wyv14PTcFbfKsL4u2ye/0EphLl+87WX6YF7HcYTWJdvvmZ/'
    b'/3uvv/X6G3ePYOtO8sQH71krf/++2THo7vi3H38T/4xd+YCA1VMHFVP8O6Wy3tIlAi3PlV/liGZPBnrFtGJNBLffT+7+9EgaFPWa'
    b'FWVRrAsA8IZBQsBbaIUxjc2LPNpCd6anZBF5PnllFkaTlMQKky1uScpcfBuKhXsGHBOSDmiHqNXKFLRUW5V+N/d3UEsDBBQAAAAI'
    b'AAAAIVz0Gx+f9wsAAOsnAAAKAAAAaW5kZXguaHRtbKVa3W/b1hV/H7D/gVNfNiC0bAcp+iBpyAoM27BiQ4vudbgiryTWFMmRlGK9'
    b'OZlauHGKOqmd2JmVyYDT1p2BKbGTuoCHAftT+ihe/Q8794u8/JJk9yExeXnv7557vs+5qv3CdI1w4GGtE3btxs9/VqN/NRs57Xpl'
    b'w62wEYxM+KtptS4OkWZ0kB/gsF7phS39vYryxUFdXK/0LXzPc/2wohmuE2IHZt6zzLBTN3HfMrDOXm5ZjhVayNYDA9m4vpaHCTu4'
    b'i3XDtV1fQXpn9c7qe2tyemiFNm7c/b1GRo/J81MyPiLHE+327NGW9r/vNfLgjLw90sjh5fRiS4vebkf//FwjB9vk8rhW5UsZim05'
    b'G5qP7XolCAc2DjoYA/EdH7fkyIoRBL/u1/vv6uur6++ura9KAuYtbdnuvRst9JDl613k3WgxfMM3WogcZA8CS55VvupGxwWpBRJq'
    b'fZkD+DgAaaHQcp0sXAYmMHzLCzUTt7CvBb5Rr5goRFVYHrj+yie5Y9SqfMXc1X0roDt/UrLxIgzLgUfsGPgG+3u+a/aMMN7++sTH'
    b'crgp+UzvbkC51LrrL010BQU4S3hef5aGw5uejaysIG8O+NOBPO8nY6SM4xpgtarww7Wmaw6kXwZUw0ZBAGZohZiOCMMyrb76xXIc'
    b'7PNP8BHJT/dc3+wif0Na7jsh3gQzRr6FdBs1qXkXetfZ4TYQZ3Xbgi8BBIQArNbt2SE2Oiue0wYUGxw2GR6R55fT86vZ/uH0ckK2'
    b'x9GjLfr8ZhcQgtB3nXbOg9eaDbpNrdqkHOBzalUkyXdQfLYu6Ae8pkmO3g7JcARE7kWnF/LQ7NipU1Jz02m0gmCTHNvo+T4LNR5q'
    b'40pj9ukX5OHJ7OGlFn33bfTFZUKGCmh16WQVkY80yOgi+vcl+WZr7nKpASmEeLAxfT0BBmqz/Qs4VjECdfup1WwARCQZBUzSvZ4d'
    b'YHHMjmWa2IGT+z06r2o1ZLjcOSLPJgq3q7BUPjd7Yeg6Gk0Y6hX+UtEsE5xOz7ZBVTF29NBtt23YRmz8t56FQ13OZXtTEwgwXYUo'
    b'QQ0yHpLXF1xcIHM2lWtxFdQ41n3s00cqcYnd8iFVUBSeUmK7yNQDsK8esNN3IbmoyDexSp3RIDsns2cHGmdx9PKK5wln5OAkerin'
    b'kZPH5MWn0c52tHOyIqlRNgP72Qg8ZMBxOUMlo9K2SUWi0yEL7CKRHoWrddYYEtU2nSUlRTrXWWsku8u1bF3XNWEdaibHU0ZUo8iC'
    b'amCN0cOXCTll4mVKRUGBSOy3XL+LHANnRcn1iAxfAabGDTAlymV38LFpGWGZooAsxi+nkydxGpfZQWWSojTsNcAsLjOuQT5pWvQt'
    b'YRtNMUFdMlwT6gFOafrqQiPD8ezvI0WCbBZDtLpeL8S+3rKwbTKTBfrID7D09UH09Vn0eh8IsIEEdTZz8GwUHhhWBrpB3u5Ro4wm'
    b'p2RnpCIEnm2FC9fHKmJLwnK6pWKyrItJwl4Omnk5PbVBzuMpG/DEbMEGdJhJqkhwigbqzEFL8TH78ZCDM6GA63pKLyvFVgQngMwp'
    b'I36ucOB8BdDs0S4Z75PRgTYb7UZfDytZu5TEythruD7WxWDK1tQAzT/rPHwLt7De4FtG50NBPij0eqPmCQXu0BILdvcEBWk60huo'
    b'XDOhxLJslZQ81V0U+tYmY6etMsTGZnMguYUMCJXIGEivpQJSD3hb4Wx2rnK08f7scD/6cginu53FkOKRisnIkiyPv0qt4l+lI87y'
    b'I69YJWfHAGMINpWygMuVH86Jg1CG9Fi8VMuxqYM3g/woOzXhVR60gCkU2xZcEbh8RdDrQio3yMPLSGOGObcETALzM02OxwF0xTmZ'
    b'ZgEfM5hpF1UEGPuqpeAShRBQLDxw3ulcOpAcCYW6Bmo02VqECvHGYMq0NOyLs9nBkBx9OxcWUJFtL4v52zUNPDT5zx55ejEXtrU2'
    b'FxJG7axWFkxMaSpTQOBsP6fQ6Ym+ayT5jFRftk5a+Id/el+bnh9DxGQ6XIMsyVFXN6FUpDmqvoFBiNHZBXnxmBwNqYuOXh6AqcL8'
    b'soMxrGTHAbdM2JPxWftlLJVfCZx5R+EYSia5aCp1YsZGUJxHs+3WJPns/9WVO+n3uYcr2hH5GBXRRlnRb3M3y70WF51G883fuJv1'
    b'yqq2qq2tsn8VjVWe8P1u4IHf+JBWoFAXuDRk8jwZ6rkCV6eKlX81Ma1Km/wzFSYf8Jgbpe82bmPHLCaZHhCmM6ozayFtAhs9PiJv'
    b'IcJuQSVyAvWgRp4+nj3ZJqOhaOGRoyuYIzLA2T54nh+orG9BlLzMLRZLYDF5cUzH+eQkqWcTh2O2hGV3DJGFJxrloRpKygNIbabn'
    b'41saVLDTyX2YDtFrVyzOajBNr8nJVqp6gJOWscRDYSct9LZvmZAa1ysfgBB/BwKEv3fkA/wvnlb/Qv/ekQ9U2OypUl1mK9US5Waw'
    b'+I8MphyiHUuPLoQqioOqg7C4Vm0XK20VtLZI8Zc2iM2FJrg61wTXFplgxsNsSg/DdVGj1eHOm+jluMy/FPutjAPlVqL7kHQK/8iM'
    b'rF5JfKdG9ofRiwMNCmMyvl9p3P34fUm6zH5Ue8t5Wepc41l9ZPNaXzl7YUQoGiut/F0Pan6RuYgMjEsFBZ7r9bx6xbSQ7UrPIsus'
    b'ONvhqaaY05gdXEVfHs6efh6Nz2gPf3o+JA8mkFho0fkFmFRBTVmc2BWkw3QHNc9K7Vzg91yn1WOZZUGCKwr8JPZlJ/OoR7NuDXxz'
    b'xzVjPjQkL4sbJL3QbblGL2hEO/9SD1yrUrBGpqoV1EC5b+MsIXTsuueiWKzPWAvhcCHNLeh/YNzANCp6w6VmwHyvcK4wo1M2g9sL'
    b'n1GliNUwvk1StxQtzYy9MBJiXGYnKbcudhbZkdsLDZfdHHlJZzFpHzKll5dAkA3uvIkNgZ0wi9JyFqIwL5BCoWe8xjFU9uQJKD9G'
    b'yg3NP0ZYfgyJkmdG/hgwlJMRjFEVS4+J2kTkI1RlezZieaqdsU5qDErjJlP0z20C8CbRUg0AWu6M96eTJyJtmO2fgvhE9pDp2mWK'
    b'Zr4LNRQbDYChZeW75UC9FGT8w+Lyfnr+BijTYgJFed8QKQfoh5r20I7k9NUkegDBYLJHG5XkH1vkm/vk2ZnoTrGpk73pf/fAVUIu'
    b'RJ7vrZS3BzIkoq5n0z4FrShdP8g5BdGNUkkDVg5nw0mqgcRhWpY9v7mVBuVoPPsqQLPMxUjCoyb9X7Y00Q3fYoVoE6whHcIaCXNL'
    b'g0sh4xiBtgWeOMj2gAqCDwpgZty1dmlBGITlGiMV3EC+WVFVnqoRH+Q6bvVpz9SF8jrvx9VcAHyBhwBQpDHJtQBF0E035FcAuR6x'
    b'bLMWZDmgwpzfFIF203nQW59TXvpxxcj9j4giosct8jPmoRLkpFcofVi+rTNPsyEpDDucZzRYx56X/Shg+nqLPDjjodpTdU7eDjD7'
    b'UZTLx32M7IwOFQbyBscWlUM2e0lUiO/HqMy0rvJKxbSopNc9x13G94vL+MvUXVPeP5amgfEmTWRslFz+CLAfP9vVUttw15xv5ksm'
    b'iUt1Pena64HNdbb0TsTWk/uz7DTW2gt4ugTFj477wFd2p8Fip3yNN065w5roaqWdIW1lTr+/Ag8di1rOU5fm2qxGR2+6TDmvGz0m'
    b'h6zsZKkIlKSPd5WqlXep1X4x38pxuZUuCArJgi7yirxbQbot1zGG8gCQ3K3wdyhp3Z6XCc/c+UffnUbHIxFRCnZM+UauDE1IpILk'
    b'Tjs/kVEiuFYQvtRIw6YWxpnUzqjNvZfiENhKcM6ZG2gygnptKHbKhhzQ/8QRZLGc3AV8BB5r9KgU64lSISyQKdtA9v/nxyzarWBW'
    b'soyDYX28MucifVrGmFlaxe+oBdnqBspVq+OKn0AAT9lPukYXEKBYAgQvz09n+wfR+AQKZO0PqI8+YnPZ16ujOAmKMRhiywUz8GUQ'
    b'Kv99Aq0/i379IEMV4ucZQHXnQAy959DUQ/6Swm/f/ive9DBkHtgJV7zB3B96aHJ5wcL4jvrPbCeN6sPzC3CY0VdH2o+ffUWv6mlx'
    b'yA5F78rpDTl7YBk7eAH+y77/A1BLAwQUAAAACAAAACFcX4dftJkEAABWCgAADAAAAGluZmVyZW5jZS5qc6VWS2/bRhC++1eMdQhI'
    b'm5FfPVlRgh6SHoqmRhL0IhgFLa4sxhQp7C4jqY4Aw1CLNHYBo4gStZBbB0iLtvBBSNRUB/cPifR/6OyDFCkbQYACjr2cncc3M9/M'
    b'ZmUJtjq8Hvjxq5O4N4TocBy9G0eHE3jw2QbEvQsp/OuP6IdJfNqD+KdJ9P4AotOL+HQcTY6jX8+j388hfvUdfsP0n0l0fBC9HkJ8'
    b'9Oby5feX/WF09KYISysLRi30q9wNfDB2vWDH9kzYXwAohIwA49St8kJpAQWpGnlie6HNySNKiOEHDmEWCBFhyhLAIxyaAXOlehlW'
    b'S1JaCygYpVKiBFANfMZBeEAl6aiSWG2XtI5bAxmj6BF/l9ehXC7DmgmU8JD60qiymiqvrADb84hN/fh0ANO3o/isHx0OovNx9PwF'
    b'RO9708nosn8GUf8Y4l++jc5+E5WreYHNN9ZlcU7/RU1RGe0xk8UXNq8XazQIfcdQ6VZ0+G0TbqkEKmvbcEed1rdhU502NL7ugviX'
    b'reQu4VuUNG1qi0+jgdpeUh5VnCZeY2zVmCI2/uuHd+8//PJBUVzQoEoYCyirSEsp+5x0dDhRuUUhMoHXadACn7TgLqUBNQoJbQYQ'
    b'n/XitwPBlOm7XvxsMB0dSM48/zs6eiYKUTCVO11x4bB0JZGa63kKvgXUbn2VY0M+k+tSzgD+lFK7U3SZ/GtkfD19OvOckGERySD8'
    b'FkV8LZzR60rW659MR0M9OdPRj2IuLvu9+OcXl/0/57LtpohmQVnQIKrzUL6tGC8R+KHnwY0bsHg/bOwQiuDvub7Lta5pfgBRBguW'
    b'fXiGY4k/gH2AaHAiSCtIPHltiBgmAo5fjuP+BXwcYPKE0M484rJG/CFY0/EBBo1O5op1LS+6WXbMYjfspqFCW/DYFOH3MxOdL146'
    b'zlJcym0HGnpiO8guizOrPM7thkUhNLPslGTIaCk/rt8MOUNPQr9YDTwNEU8W7EmAKfgKCnGO7yjdBnFc22eVvW0zG1jeyaWVRs8t'
    b'xtm9pYOn5lpdSYuUOGGVGAbqtRMoDJahDUsJWFLD6Jb62nHtxFPXvDqJWAEHV/b/HkalJ0pJHNS8fsCzqozbvmNTx/0mNSCOqjGm'
    b'5cq0sivUaMNN1a8Gsf2Ki0t0RX2zqu0RIdD+xWvCqgElszWh9t2e6zuSz4WG1yzM+CwM1IZGIFlcSQPkSyS00AFpyxdKH2+Bcu3Z'
    b'HUKTPaMvl5dnIZKspR46yFpVpHbKv0Q1CDn2G3WlVrFF3N061yzUH/OjMjPmAbc9tE2sUtKEDQtaKW3CBhKnhcTRD5RgjQonaIND'
    b'YZYyrjUPs11RVViGNVnXa2qBz5vCsqnsGnbbWLWUzMx472bOaS9UCZKLrv4rezv3wK4hGfDXshKSdtO4qVNaRV4k/Afi4X9S9uf8'
    b'KNTYY8J4vlAcBzNTqNy8ijsrxxbTglVBypw/zYirq29fhregZrveJqinwFCQbieYcNESVg88x+ymkzt72u/hyOjJKeUuttRMqzUo'
    b'TqWFrmnwTpMENWhhy3B7yzHAypGa6xOngG1S9o/qLsNeKS2s239QSwMEFAAAAAgAAAAhXDZONiD7CwAAoSkAAAgAAABsaW5lLmNz'
    b'c6Ua246jOPZ9pP4HtqOWKj0hg80lhGhHK+1nrPrBgKkwTSALpC6N6t/3HBsDNuRSOw9dHYx97nezOtdVeknavCrtIi959+U3y7Lt'
    b'orR5+syjFQ1c13MPYuXMzryOVk5MCEnlUl7+jFY8y/wskwtNlbXRigWxn4Ry5bmq0mgVpDzgvlyJGSxkWeyF6QHRJVVR1dELq58U'
    b'zPXhzNI0L5/tuGrb6hQRen778tvHl9+2CLHO0y7Nm3PB3iN8OOAfu+UnWGm5DfAup7KJTnl5Ym9PzoZuAz+r11a/QB3//LbZhrh2'
    b'eGbnyDnEVZ0Cb+T8ZjVVkafWQA2KYd2/t2uW5pdGUHOoXnidFdVrdMzTlJc9bU3LnnkHiOzXPG2PCJolP5/r6lKmER5nBdAP//Oy'
    b'feJFkZ8bbrHWCug3y3O+bVbEA5H7Fv50GPEplcvODsTuWSH5tj4syKvHXl3a86W9hh71y+oRPXH9lD8DSocwGgKOPSg2sUL6bZB/'
    b'RD1gVck6K/jbAf/YaV5zYTSRFLYSUMFB/dekOBWRfeQs3WyFVZW8GB+PedNW9btY6DTErMifgVtQcxMlQD+vD39dmjbP3kHj8Fi2'
    b'UXNmCbdj3r5yXgrVoqpmeLuBOxdIpWANlgObVoYvWEe6ma+53YnVz3kJsl1WxAKYLgMC7Sb/xaOkYKczmCBYIN2Sl9eNCz/XB7Hh'
    b'lefPxzYKds4BDwKt4plsKT0UvAWObeQQKbe3ju/z0yI6d4KO7EB/GnDfWYDlSVgopoSdEdYg+7iokp8HybNyR78HGvmOYxHQ9x9k'
    b'6/baPlVltfl3VYIFsGaDT0IrymxXsccoJyYNGgmgqfbSDBTkpZDGNSNANYdAkFKqUKfCltAkSXeHiUCoKRDqaGitvJO+g5LrNYA/'
    b'9RDgO9+mrrXaJWHGyNTS/pOyltnIABD1z69tfeFff1ganimAwOWEx4DlzW6OLIW44liOtQdeVoHPvSze7+fQ86a5cAX7HsLOMFcI'
    b'w+u/CdLgIctYsJvxECIPWbangReGPcITS46YbXQjk3InDsi2Fzy7tNVh8LcsL4qorEp+aNq6+smFvf9VwTtBwHQVrFgu9ghZWVZA'
    b'Mhi21fK3tpPW64H1umi9VsPKxm54nWcSy4q7fJ/5PcgIYzEhscIgCXWF0eVgSjJ7yJcWnldyhSDIu7YG4FlVnyLxC3PUUwD+b5Ot'
    b'j74vVnMRTYet1tbdN1ZyifME4tmvnNdPW7qBPLbZuhui6S3Km6deUUfWgO6crz822gIxF+jXH2vrNoE2ujWEKDD9AVtS89fuCrW0'
    b'+TBNf0BuGacNVL6UBR0xJewlb99FPqh5k5ddhWGifY+2JJyKq1+2tiRoFnxPJ0BA2lwX23UpSXIGIgY3h1AE6byBZHMeXjrKRlIG'
    b'PlDXYNyetQsfjAxLEKFQObAyPwnrjYZdFoTcxpI53crLLC8hKg6aYlOZ0Suq8QbVTLdTEx28tYCIxuJwCrIclhk9orbOTyPrV1Xg'
    b'9ojEdg14yoscCilr63sDM5BkjjfklbGiQYF9HyGJlyIm8ejMLg1P/5GfzlXdshIp/ddP/p7V7MQBxYCyc76NGj0s2aXngUluSAAl'
    b'0NoCKRT8abtbf9Dw7sHdDn2HTA+G6w+f3jvohwIj4h0O7tcfe//ewZ3n4UHH1Q9iKJ1Y5uJJX54k+smZ1KTRdW3VTey7yrKGt5Ed'
    b'0oUDaFRQumo0bIn/4U+fveBjqurmbsmnkoEo24acj3kGxa2ytGobHqhEGwtqkPIuXqwyRC0F70EJ0xLbyKvYAq1vVRy+b9Z37uH1'
    b'CNhENcQhw73W7DynEV60TxFUVa0N2bNI11HEMqCtU+Xv168qbxIUxSQzQxNHfW8gXskQkx9IztNrZEzrS4k5GAuiYBD1RMarnR96'
    b'+2ShUhJ4MXHraLbJpa6B8L4yWTEfWsn9x8IOo9DYhXyXMYWoPz0szquPHUn3WRYmKr2AvOqquG9sotdBZUT4Z1ZpEiw1sUOysJ5X'
    b'vJ05Tz9Tu6JVPWBCU/BWwwvov2QVEziqitnSx2pwvdUWa+CuR37iUcrqn5rlyOZwQdlu4sU+N5UNvKBr9GbiBhNpoZxQeqDSBog4'
    b'Q90GIlhgK8qq5NLYL3mTxwXvINugDCM6MTQHWu7k0L+x+zDkDkLKyzRPGPSRjT4nUP2i1AGHklHqRDmQijEjB96o2BpnC+CCvBMm'
    b'lv9CpvqTEHA0xsnW4yfDyb0FJzcVgjX5zWbFdwwbtuILhLqyW9BZ7xdpwoOMfEaDSmPoO8RUaahIkhRiEWw0q2Z7taxxg4HoiAMV'
    b'0AkDnacaO9RzPU+GBfPQ37YUA6AYSECRwup3jQQW8xhiSy9RkG8CVZIefuSWu2AlnxrwNMlYli3xNzmnZ6k+rGhtE9UVQ+Y8ykIK'
    b'u6Gk/bEo6ixLfBYoPj1KfbI3+JRbHgK9wGuWcSdJlngdIECdztsf/ZRFTpSwDbxiNiARyUZPXujuoVfTQpgTE5dkBhs0dHceU6aZ'
    b'8oxdClXVjiOpP1Hqs7mUWO0MN70ewmEth0LULi8naDCTqGXxpWA1PquuBXgG9N0wU5FTIgw+G2/rv7xudlifQYR3vHshfj7c2fkQ'
    b'i/qcj5KErDjxcrutziKTKa2HZE+YMmQ5UZS6gd9JdeJYgefF2FQB4UJCuGrFN6YMi7DOrGnmsHB1DgtHyeu5jgbLafh/f3TY3tsi'
    b'rEc1RqDrpVVeQtZJtGHXI9NkgqNkMZiYJvQYGh30SZHSMdVh6uuFvhdVlmtEVmcoVtGL79WqI7FWc2JF0QkqJXER+cMm+pT2/mQ0'
    b'+FTZMUUP/lc+m7oRpYQ55kSz2pBtAAZM0YDNTOHPoY+B5LnmUJGUEApuJ8RHFCyhQrOYHIeGewFTP3FIQC9LJ24a5BVkqlv9BDZ1'
    b'5JYvXcF2hpoG7AsOSy1dQzHumyERRjAE2wtm7EfcA7zCgn/K5LEgBpsfbFwEmTu3K3eatrHsdvuB/YTEP9P85Xo5PzjnQkGPNfxu'
    b'kisHcL8jyEfuNYZIKncRE5h0WKGK5MhKiFtN78OP+58CFetg4j5lUEf0If9vC7B8ufBw9jpVKcTivMyqbn5VpEsbVQfh8HpnLy1l'
    b'ZHyEbY1ZVzl/4Bil6Id5RIhZr4oWo96Qh1nadKYND4aHYZsavfXsVo3KWzUnw9u7/lYtXn/2inHsO5SyH/HCmp85a5+8jZat1pps'
    b'/Rlk4TzjKAXZ/MyF3hRMlOW1mk90ml84GkjnY8Ed7lw5GehGe5DXUPQz11CGz02LzRFTW8OJ63cUIOB+BkQdZ5yNiMFUb0J+b0Hm'
    b'zUW02vlpyDP9QgEy5a07DE3OZXuUUn6q0nRtjeQqBHG8V12FeCG2qEA47HKZF/ihTsY2nM+wqeX2VGgXtMpTsOAh0rU/Jps+YbKB'
    b'abLi9lZ3tUWPedSjwqt39opYu8+Udl29qiJlF+rtb8KK5EnimW1eW79bk0uMHiz+BJ7bd8OQhqASGLM68X1FYk4BbgYtJGRwYAwd'
    b'chj6wL09SplekbL43mP9MaLQnHsyZ4NihLdg51TM2vz9fmgf5DnVHTx0nif7dBdOsE7Sp1ow2q9rQf0T7ZeA22dTqCkt1MoD0QSn'
    b'3iee5uxpDAYhBoN1N3ypcu/jlMmXKWSHHd9252W93PsPOqYDR0CpbmDNzxnEPBIptxytwx43kN40xJ/JoLUbR8L6i9uD5+GUwGnR'
    b'kbprqQXT2pLQQOYotP70I3Ijhoy07PJQ2fmJqlY+2yImeUb5AoKqW8X32JbOGrSPSaOvvZO4IY5EdLzrnnbnwSjXSc86awAHMO6g'
    b'hb5+n26lU3SSD8gJmXm/MsSnqTnNS20Ry6Zvp8WuqlmN3T1xk6pxxkpPxU6mTy2l3MwirpFFFC512Izk1Ppu3YjmeJ1mWAZsGLBR'
    b'aYQ9Dlk7Dq7mDVWAtEKn96uhnLvJCDXTIRImzI8sO5lREHyi9oonoZROXdiYMBsJaWofyJw2JPbnQcQI2JKG/lujyStnJGDpm41+'
    b'117sGgPJueYZrxvQQXpJeAq2JZKcfFx3s2+kvs8/7Pqugtp4P40F23iRPP3wQH9z5Xpdu/W+fX8bBCFOSjB2G7ew/wNQSwMEFAAA'
    b'AAgAAAAhXDG0lkBYBAAA2AoAAAwAAABwYWlyLW1hcC5jc3OdVtuOwjYQfa/Uf4iEkKDdoDgXAo4qVepnVH1w4gm4m8SR7QBbtP/e'
    b'ce4JtFL7AMRmPJ7LOWdyqJlQbgXmLtWn83TdAnLjiuqTbtL0zPI8cV0lLtd+L44hxr1MFlLRDfA8xNVdcHOlxPO2idCyYEbIinZP'
    b'8P3jD4f2iiswLqqLdp5c6LpgX/SiBE/sl2ugrK2xi36bstI0IFsnOOGHbJOSqYuoqOd4zrl+JAYexmWFuFQ0g8qASnJZGVeLv4CS'
    b'AA3a5R1szPQYeUkBBq1cXbMM76cHj0RQvoaF/1c0F0obN7uKgjvPLskbU7upKvvvd8cK9v7UWLj9eF8KaFNLLdoiKbDVukFy7eLN'
    b'WJHtyKl+OD87nYv2kJJ3vf8piOrHPilF5fbWvudhviV7DBuBNUnkDVReyDu9Cs6hSlKWfV6UbCpOFUbNCvdif7F4OygKUWtwmHEi'
    b'b2s/HxsSoZtz4H0YxSpMT6GhE522+ySVimMljawpwRCxwYI7G5L654AtEtS3yyxJlqJlYyARlQZDvTle+sDt8+gB+AWcZy6Kglay'
    b'gkQbJT/B7U8dgihpI+ucS9tW8+UcfP0xN7Qbfa9axHROOwu6YeHJB97/L0p2gZVBGPFT7g/NFsZ59hfRQzxsl0Lr4YTLmb4ypRDW'
    b'wSFywmQ0D8JFYv1TWV+ZFnpyS5Zp+ofge2n6kgsWCHFNuZK1i3dzed9ZjiAFnM0pPBKe7d+6mKf7bz4CP435aUKubEwmS/joVrWS'
    b'vMnMuza33cmlKmn7ZIm9cy207NeAojmCAgizYzTAy2Kz0fQ4UBl5IBj+Vk0JSmTUsLQpmLJrvQ7Oec7AvvFS4vteMuhNXsAjaZXD'
    b'Fag4etCPPxttRP6F4oPLygzbF1bTGIOoGbdUtwE5hAxRTXpTiAoGAlp0vsQknGfXVEvO3tA+LvPF2syZmjXKEu83qyZo+ejb08qg'
    b'1Yf5/+ONLTrGUljNoiQ6RNvkrZQNAfRiHp3DMD4vONG76jydwrWnSd5Wrvw4ymJvXYiD0C1nYFTJTRqkOR/49GqGlXtBy7IwU8Fm'
    b'ajWvl1WQMZARtG1CtuJDcyPb3FPfXCqqK0LNzDvtv3TaX04az0swNI1Z1VK0AJpDkRDC/GyYm9zjGUByR2GBdjABxnlXrF5H+rvF'
    b'Pi7AluMXoxr4Y8k/erVqv9rLZdZo9ya0SIsVJUjup2G4aheLGQDvg2uDWiPO4t7ZxH6cch6cMMpfS8BJsrOzp8f2CWfR/rmcjs9l'
    b'Ab9XXJ39a3llCRfOCBe9nBA9kcKJSOFoNCnSrKfnJV/JaI1j6jkbpSSekbObwv4/TGH0sf+eSoDNyUFpVwHeDtwtZT/Z7XIoiFXb'
    b'52xqtahEH2O7kW1qejP6H0pFulcB+6rUDuhwmbiF78C5c3bm6X/Q1i64tDFGVlN1SV/dN3IehscoXcmbjWdFCHxvGGM6AsvDFYHe'
    b'BkCxRgxhzWcTGd8I+pMcctYUBk/+DVBLAwQUAAAACAAAACFc5JHObIYGAAAcEwAACwAAAHBhaXItbWFwLmpznVjNb9RGFL9X6v8w'
    b'HbWSzTrOhjRAiRYEiFaVACHSC1qthGPP7o7i9Vgzs7tJUSQOtKK09IMe2gOoHJBa9VKEUMu5fwpHdvM/9L0Z2+uPzQfNIXb8Pue9'
    b'3/uYOI5LOhfI3fffI4SOFSNKSx5quokfQpEoTdRkcGOLdAgdap2eX12dTqf+dN0XcrB6ut1urwId2VGgP05CzUVCJEsiJp2hUNoj'
    b'qRTRONTKI4rFLNQsKr5dC7ZZ7BGRbBmKax3JLQ9kkA7BciTC8Ygl2g8lCzS7GjP8y6ERn1B300oYXj+MA6VuBCOG/qYBlysJ01Mh'
    b'd+hmWXEaDNgW/xK5zjQI8PF6oId+PxZCOuZ1FOw67cVB/D5Pos/hhLuOFFOMHzx8HpFOp1Oc0XXJamHIrVhROpAazBhrpwqmCs+E'
    b'K74dozOFVRXzkDlG2Mt0tBoWbByU3ouZr5i+KUXKpN5z6MqKiQd4qqiXq/djlgz0sOrekAURTwbqhJHP2ZcEPyfl0e8LSRxrJMbM'
    b'E9EnXXrw1aP5w+cHD1+T2Z9/zB69Bvfo/Nvn82dPyOzvB7PfviHwevD4gfn+9NXsr9fz3+/lvL0CM7n7mmsTt8N8V2mQFM4Ty+5r'
    b'tquviEQDB4ga5wqO4oBBmgKuHSORK9gvR26bRScMGnAuiRd8rQI1HFqkLFd5Y8sxxQlxwSIssohCmPxLGop5e6yZQyecTS+LXQxh'
    b'm7TJGhSu+XWkUCqZYnLCLqkUIH0rgNJGBYlI2JFygeTBypBHEUuQX8txid+ci2PxfCFuw9E41o/DAcr+BpZMFZlQHuhmtXx4xFBy'
    b'yDXK4uMiOX22Tc6Ts+vtWj3rIeI4YVMo6tTJvSgaVQCPCUTU4VEJSCWcdnfYnkdinjDVQ7gajSVWYmk+iFwNwqGDdPQKnzbD17jS'
    b'vhaDQYwhxTSzUToMFMc6BO2ma4D5BST3K9AqfAWHEsgD9hyPcM/EoYH+mPURMEgziilaMZEil4WIWZCgfBfpvYVFK7uL0Ef5i2Rt'
    b'YwPCee7jjazT3M503nZAl+uRPcxclkSH1xXZIByPWuQrlaKJWRVKEXh/5zr58O7uPvyyruyTK/CeObq+hnk/80m7RPfK5HNIPnca'
    b'yXtA2QDg49udI82axKFpm68I+nSh0uYQG4YhUNBvP/ER9GL7Da1ZXGaNkOsF34iD7mMcmECiBVju9+ElK7oVFQYAtsEKzGixw0qB'
    b's0WYtSfUtiBJpscyMSaqHSuvsxy4GazcHLwKPXLsYPNItw4+wBXAoPEVOlzPLTe5zCnjodscAwanZgpguEG8t7wMMZjIhr3EI/0g'
    b'VqxXqcJisurxSQcX/liBSiu2ORdjHYoRpr1cStX0Zzx1BOSfSyAwLFyZ1EOP37/TdMGObC3SSqWtrrVb9CO6WT9oJA4fCw7lmBs7'
    b'YY+bg5jDcXKUMkRbMqhEzaiuzcwptAMAy63P1j+N4ZkFwSx4qpuFQacmEP2E9ionAgdq2kqrVqxhk5QIy6KBZe3LZAWjlA2LFn37'
    b'4glthjbDIMQsi0p2aHezDFHLfFgXXloufLE8l5qf4EfGEwpci/IGYgR8vZeaRSAj16jNXSGLUJ2xDKNSg67jKGNujm2c+QhRj2wB'
    b'IRk4S1fbWr83QVWdoyBwvGWjhFavBpl1t0XJv/+QxaJIW9ZkF+nqIgLrvIGVZVxsiRXGSYmxEX5c6jr2fXCYcw2hZZitOF4TCKLo'
    b'6gS4cSdgCeCajgTcuuALk9Rz3M6FYiHJFJxQA9TFhNU0LEnXYTr6gFX1fx3Yjsd159/BdAi3mh0rnl8Dm6ZLZWr0FNt3/tK0XLkP'
    b'ZbL5Ju+hwpyD94lTtJts67ywuFfVyzsJJieeL8C7rHJBtaQVpmo5SGhzOA0HUozTmrojCodWbktk/suLty9fzH64Tw6+/xUqAsqB'
    b'1gtXBsngHe5Khr2Gejp/dn/+8lV+VaOtWixNUybz5z8ByV5eW2tQz2/u/Vz8vfwyWl3DIy6ZWYOLFq72RtsiNkt5t7uy5uHdEHwp'
    b'Lov0zdc/0p7XBcoMbpNPvytTHtPesv3BNt93ad7FrTOQ0DZKk6ub39ALz0/lmCoPP6vw0O5fMByed/Nwl6ispMlGq8kVcRVA7PHe'
    b'+oE9Q5PnZEVrpat1a6uriAAMkTXXwDgrSAOoMnuJZo035nGtpEGgdhXHfzr5kqVxELIrQx5HkiWOkbGMhm0xqm5CScLVsHPX/s9q'
    b'H3j2XXNR/A9QSwMEFAAAAAgAAAAhXFh9KwtXCwAAbiwAABAAAABwcmVzZW50YXRpb24uY3NzrVrZjts6En2/wP0HzW0EaAOWo9WL'
    b'DDQGmM+4yAMt0bYm2oai2p0x8u9TXCRx89LJAFm8kMVi1alTi/xyHKqqzwnGjU/b06nC3rUo+65CP7KyqcoG+8cKf+xRVZ4av6S4'
    b'7rMcNxST/b+HnpbHH37ewtuGjh+fUJetu4/95Qyr/b5DOc6a9kJQt6/Lxj/j8nSmWRx0Hz///OPFOj7LDvjYElBjlPvXX/tLWdBz'
    b'FsYgVu4PI3h9QPn3E2mHpsiYpoj4J4KKEja95gMh8P+/2qolS/XNwqvwkXq07b6m3YcXruDf5a/s5ju9T+4mTPlfP3ze/kunc90P'
    b'LaVt/RuXlwJ+4/6/o4ImYdJBgYJPcIcRBczJVwCzf9a4KNFrjT58AaVNAvhbXFc9YLRsGkyuXQuvy7bJCK4QLd/xTxub8yJ06Ntq'
    b'oHgPvsh2cD5XKwv2RwCt35f/xVkYwscK4iMWFB0qirI5ZYBebwMRwEOgpH6HTpjMkcdD7kZ8OSKRhVyYsOMQOZVNFniBx07Lmcmy'
    b'lyIucoxV1WIZfNPJhwHs2XhXpq+wULx2qH9oSYFJBjfz4P5l4b3ESbJOD2okvoRheIh2cq3PXDr0WTKrc1hjdEz2nFvGaFaVS03l'
    b'gEM01cJoC9Io/qA+N8ZoBi7jHZESwf/NUGNS5hlFh6ECbMH7HsT+XSCK/B50x35bl/TbbPSmbfA/yrprCQUBsHZFTrEPangzTJbz'
    b'Z0eCamApoRIo9xpu1gCqZY6q/DUMgi+e7+UVqrvXiH2crKL3y3IDVlwsFm7h4o7SJGJrDDddpqvk/bxMAWb6xgtYGDz+3bvO1hPb'
    b'mA2XIWy7LKOQbXNsKuvTqH20mYmVvdZOkfdUVAu0799LfIFvEMO1dx0BLvRImBqgO2PrBYCSRaqNX1XcObRvEwFcl/FqA4IYKhcT'
    b'zDU96hZcCt7uZyXg6j9dC1S034rOnWEGFoWkrUC6ON0XFJQx07H4S2REO/f0uMI5XTq+camynVXxD1Wbf2cKqYKPbUsZXEZ914xI'
    b'4S/LjzoB6UDLIa/6PWhS8iPFPRiDbZTLC5tvOYBS5jtmco/9q/kpcqAOxCwjDtYoNcGqH76SLzhw3oryPTuWpKd+fi6rwuBBFTAH'
    b'BKYE4hCUF7D7whKfVRcZ+0c/UjnD69T76sjpMIGKo0ZNjv0CU1RWmnF20sPykgG3zIaFVmJessYUOEcKAfZqMIgi7cWXCFEXvwAG'
    b'jkPPFKQlZXWXDqw7y9EBltNCcFk70Lyt8bcJDhIzsbFf6sZuCoSo3TBRACffO3wnjr1KXmeFHYMLHONFWpypqym3PT1715HpzRgR'
    b'q3NcVQ76k5Efs8hnxjbCIjSvCBFeQb3aXoC2JvvrwN5J9wFGOSlJr8Ycuoyi+UFmKJuic9SZ/opN3qwgNgrc8/SVZejIQ1axemRv'
    b'gAKom20lVUu4bswG0doKK6YLr5Z9vyWHcYvg/52I311gbDIvAwjqBqpR0O4RBfHr/agPbXW1PZasGOmz3LWQpbv7Sz0KCdRoImAh'
    b'9EGn64mUhQ9hD1QAnQRUD0Pd9CzVQh33GizDI5SD8l24i5iRoi8LHqomeZcNXLBX+JeSgZ7Bi6RYWhrYH7fFAB8fIJB7rQSoEc3P'
    b'4H9Y70SZML/lMvBXjnrqzeVkT6HkzLnqZnyoSgHrSgCxZV7w03Whiel4aAbe1kByD/pVEJ9sAysCdP+tOXJ4zg4tsAkzvlnk/Qm+'
    b'1mNfqCKyY0v6UfGEK77TWcVY61XogKsrp/+iJEKjDFzkKjDuiBEJeHlnhXj1uQz9witMuJEbw6IxeU2WGpgXSprZcAAxPrIBJGT7'
    b'rN7uvHOsEL9gomjqBJRcohYGiW5ZIQ5MN9pf1p6gwmodARS2vHoTPhR0r1fvqyhyyvM4YAw6i/jNdgxhFgcoW7l7l86vJF8pF4pu'
    b'XMjra1RV6koTgiWC/xtmPfCVDD/Xt1dXeRSn4y087XJblkYiK3omYZ4oEHo1G6TmwfgdbgElyY06bXyv1wgQbtPGv9sON9+m2GRI'
    b'3LvhCOCDRjxIj9P0xgtNQDtE6wTIRQuJ0M/xd+CBLPwaO+t1t8BjWdER2prEaBIi4xui8pjhpngs0+BvXaxer7Pt3bml7dL1IWdL'
    b'q0bZ8YJQVMqB6E4+9BUhrxmjiNccFqly+YxJzTOHsjBKDB0jfBHB/VDRCZ1sHBLc8TIa4BrwwhgG7B31qSq/B5pRo0iLEmF1Aen7'
    b'OXvD7BAHX6a0LXjPmbI7VBL/gAuDPVIuglcQAa8vFH+EsWagF4HOGnVXs7hVkrECOJkLJmPGdkv3IsHEqxSgQJN69caiAphSdBLu'
    b'1bu12MjfsLRG0P2ASIMu5+pvE8wFFRswOM+akmjAY3iv9MKQU2Pt8rBnbESv49hWRZJJAuoGO3EyDTqMiwcJk5t1awsmDDANNLZq'
    b'+85V8BJTa5kBxoU7aVFLpBYc3PvxPCWLeKxYw4Y1r1FZg5AG+uiE335gBYXRPNk24qs8DUmmt3kNXjbH9qrq41kIIoCdyampWKN7'
    b'KbScekYNtD69qaa2iBKUT2BjSUwlrsjMk7DhXPZQD/0QYNb0iUzZUI61Sk3M6rn1TYHQuoj1LF+MCqzFemtwC1wqJrcu9vEe0A/L'
    b'zpC0lb5BEJCeeGtUNvcFhduA10ZbXdKKvf95Z9z85x+e55j7aQBN9bFrrPnNMZKeIajKZndo0LuH7kWhsUcd5N1ErsYXOptMzGCW'
    b'btMXq/8MJYZELGjWqspUZexuUO0xVAKX3dT9SjsyKm3jNOn1efDEi3odFqjpL3bkO5ZAA6ZXx0mqH3e3TDNOfqJMUrs946CnuhDL'
    b'NkYlzafwxSNhsNUw6nMdm9ivNW18BSQzQu1ppnrAODAxMuZ2KhGi7VZncDktkcMSTiWm0s+PKRWEP2yMhVeNGHUNC+3qXt0CpMms'
    b'n51R/zplfOuRxmJ5e4fInPaWp736pAqPD1Qfu9hn2HUTN8nWzDTuoinhBfeOD6JTK4kz/dU4FlQIfx60Elkm+7bxkdzMF/KD3u5m'
    b'ZfRodnN47OY+pRO8sfdW1hO+c4oV3rEbUnHPhUpmpp/+/0iwjhjT55y5Njzpe6gpvNf5OeAudWRVpaH3rvY8RT7PsPl/tITR6E8d'
    b'/VmM+9VHenxavL0rzfmYZMdnzWnKGcq5fbS9tXUtxtSTOsYcJo1uq9IPNWD+h0NoPF2RNXZ3biNRok2xhQw2NRQzHTn20KsgqWCq'
    b'uLEl7Ek/4jmggk/6HHXYdKZVBUjgcrr9bCT8jmBlaPvsPMU6kzOKyNwKQeuPT41nVO5yUS0P9dJbE3YOFVdHdvrUUp3Jh/cfqlgN'
    b'NXf4DQa7YevRop91o8IOggbSVCEHBWxTzX2/nnkAmhuX0mawz2BCFluxOfIV3/MHhJGs4585ko19tYnbVz+0wk7YJ4ksQ+jZzRxD'
    b'3l75JknEeNS4HhFg+WYd6L5Ridv2WGAremnJd/4bsqeMPPZnLOkvI8egSdvF5oEZn4hNY7HxST4fnag1qShHjUmC7iw1+JauG7zx'
    b'h7gFf+SjPIyaf+mie/S29Os8Xd3ffPSiVtHOkptDznT3DW3nEyP9RP3x+152herE97HwN6UxOKC+7Pl0y/r9E9/pHzC9QPs7uUL8'
    b'SNHG7a2zZPM5TZONDuOhgHG6ZTx90M42HMrMFk+mMSymxF54U844mZwDKzLmAtqPpZR1AT9P/4GVdc501bcVE8I53pi+K/P85A5B'
    b'3GyPn+IRm/+e78bsVkvJ9o4feDx6uLwKI2O6k7LBkUu/8acOamllDOVcv4nQtJdeXX95tKlhj3nZltd4IXfFob1L/KDC+DWiETMm'
    b'blf5QN6xjwhGxm8Qkmh8KryR9d2zfSz7xaic7cOf/wFQSwMEFAAAAAgAAAAhXIM6PYxRDAAAayIAAA8AAABwcmVzZW50YXRpb24u'
    b'anOdWltvG8cVfi/Q/zDaAMJuRK6lBm1sMSvBCSw0aN0EdoCiFfQw4g7JrZa77M6sJEYU4LZKYdgO4AZ26gRS4DRumxZ9cGM3UIH8'
    b'mjyKq//Qc+ayO8uLZPQhFjlz5sy5n+8M47oeCdbIwQ9/QIiTc0a4yKK2cFq40E4TLkiYtgP4L++zRPjmw42Y4Z8G2c6FSJOKoMvM'
    b'3tvDd0PX6eRxzNsZY0lTpN1uzByvgYxFlsZ8/jGgCCMRgQCOJ2WJOsRdUJeR0YgsGBYeyZjIs8QSmOYi7VMRtQP4t927ycKIuo7b'
    b'j5LmXhSK3uq15eXBvkdoEhK52mNRtydWf2wtp1kEslCUYDWGFd6mA+ZpWbRdIj6I6XADFKxfpDea/TRkq5X+5nTMBOnQON6m7Z0A'
    b'PnDWILzdY2Ees9AsREnI9oPlBhlkbDdKc/4+7bLAccB2eZaBaMHmVoP0abYDZza3LLESuDXgLGZtkWbBWmnh3+YsG97W664hsBUa'
    b'wBVZ5RIQmgqmveI6YbQLCigiPwoDpxOJpvzmtNRiLwpDlgQiy5le4UxcFxBQ4DfmOuAu5jScbpbmA2A1i4RmEW3GdJvFQHj+2aPx'
    b'P16S8f2vi+Oj8ZfHZPzi5dnp85oT0DxzRVbhAgGXsH1xOZWIRMzmkvEBTfTVeKkvhgMWIGP1ybBpqU1YfwciFB3lfP/Hh05LUdaX'
    b'P9HUF9igOHlZPD0iyhRwvWRzAf34/rPi5EFFL3WaeSDaRWcM0jgSzOglPUIHA5aELkqmTCLN57Xm5uqAZZ0069OkzWRAOJ6/zWCF'
    b'uZKh7a4e5RtlQgSuF6y9nUJU0MQtuVcJoy/BdC9399j2TiQ2ZtJU+ejLfGQcr8bLO3nSxlQmFP7ssvdpwqDuyaJHdP0gcxLFeW0v'
    b'zXbA+W1G1oiPGoGSCVtNUuFuqpDfMql9WLssY2D3m5CivLpMZawP1rlB2z2XxcEai/2M9dNdZrkopII2eRyFrJn2I+F4Xque6/Wb'
    b'UKrbTHAXJSvvUiYHbwU8WMOdyRrgYQVJhrh9Pcvo0O9kad+dprwex0CsVDRsQbXAlVHX8H0fiw4Hb7oHakl+X5X/+p0oFixztaO9'
    b'Q8OH70XgJHVdFJZSwwUU+tB0VK2a/dJlmyCE64z/+fX441Ny/uBh8fQxOT95OP7bkdPo4tZrWILjZidO98CEDYt8/OKIFEf/Ht/7'
    b'qyb1eRsitsmZtChQb7Um5MmgvLeFlqWS1hgkSga54IFipr44XmuOzMWnfxp/e5cUT+4Wp18aCTBl4C70NtoUXYNyYRRkTV01YXUg'
    b'owbZQORMBGvvDSCxqsySQ4ovPho/BS2VSA0W26od1nWkCY2HPOIzlMT+q2yKpE1oShD4bcz1FMqFZ5NO6vr0+PyTu2jws2/uFN9C'
    b'Gf/v0dl/HhqtZao2t1OahaWPivvH539+QtRJKGaPi5PT0koynIw99OIgS8McnLOdpXscOpKto6Wl8RWKbDxFmx1otlHSJSETNIr5'
    b'Ju5u1XyHyis1tWZWuuD6dLpIxsZIUDg2ZUZHOqmBe8NyIu7BRzhyG3elj+ZFzrzwBdbYh3hpw/PHx2cvjorP7pCz58fF0VOLMI6g'
    b'pkhK22nK8l99V3z+CDrtneLuEzxcPHlWPP/aOtyhqCN3LgijOEouydmz53eKP/yOFL//lwyIk+/AwWcvvkOPF5++NLfFSZML2VCM'
    b'Th99XNx7dn7vlNSS3qJPcwFhXgWSiiBIMiDDCwA/jL88sQ5Akw95GUew0Is46DcEUEjDGes1vUPWoXksVo1uZudwZomOEsATst41'
    b'0Ni8KtQa0uGi5qDw300qepAg++5yQ32MElfuoHbcj1nSFb3mymRp7qV7gEz2CLQEFwk35ZktXaUbBMBnbd/vxBQa1UD2a2wVXaZp'
    b'DWM4UetZB1HHXcB7fOjoLsbrAcRxHWZM9rCG45gu5g9yjoy81uFhXXbZPgJbaLkCdYw4S0r3pRUPvl6B75YRjNk6rkI8Vg1cCALJ'
    b'wyNTW2pDn5VQDEAE3UYcrhwQBMsKck2t1xxgONgwWAL5cgN6XDumnP8cosinIaAmZRk8ElbooRYyALBv4QTiTnR06BIWmt1OwyFC'
    b'srfTXJaxd2KcXG4BjVs3bSdNhY3vJ1oHVDPax1Kl6KCwvwpTNTpVgYqy+WqxoRiBgACM+025I9JBoxQAEFwaQ63oahCnF34qT6/t'
    b'gaUhvqIkYZlaIuvk1c6SVbJsxNSp6U6za77hQRSVkq80lNizkBwMxr9Oodbv0jiv8FXdBVwMIbg+BLJAkq0F/rVr10BmxwF5bkNa'
    b'JF3NYMYN4OvbEtBWzp6YCeu+xKGzBqZdyGu2P4ijdiQC3B6NzJBZO8kSFcflkGyw8mhkjrdK9ayYVcM7DHHdN6BhQjZrRsbOavyZ'
    b'NWlAXnEOQd7QNjDXTFQt3brlOD0DypPFRbJwwZBQ254zJdTug4EeLR8YccBTrrEYes1Mn3//ovj2GTl/DHPYMXrSkhPJNlZWcDQt'
    b'/vLR+KsHuA8956j45qU+rte9yQ2nKljacvWKpaXzyPSu2SsDvJoyZgzi1XNBayJqJ/O/HG38Wmlat4JAzSmzahcpc2Sl7lZkGNhj'
    b'V6X4gg6h0WhBzi3WQ075lKMB6XsI2GaMMK+A3xSjHTYM9KSxNGPCmYa16xLXrjvV0ir0ryXXlmi9RG6GaDRyHEtD+/EGnApC2GOO'
    b'Luao9Luyq2gBobtMIHEZ3fbNuGAzh+pDM8F/GYmeO3HWqyDYOrl0zJtlUIA8Pi5JIWX7N5a0sKuxAAhvC2bdvkrKRknqz1pgl3JD'
    b'9VfLKmvBMghuLQCjyx2ogkDDbgCF7bTPmmp0gNAAhivYJGy4Jh1Wtdy3/KtX35zyFnb9oD5tV5J3XAsUrK14E5hPQr76jfgUSAdQ'
    b'f6AgG9sAzHLluhCsPxAAQPSnt66aT0tL02GEUgeV+LZUck+1I28b8O5OuWnuLpug/+ZPFNKEkRnk0PuvSw6vrywvL3tX5L8lB5P1'
    b'mrJ2r157KwCutYsre+uurJr3r7za1w9SgL3Ls5ql6YxVr5Rw1PRL76BqnbIGZgxihYvrSdSXL7obiHTcsuUCCp1xh2ADN2SxoLVL'
    b'dDnVTq6XrEsw+5Lk1qhzkODdav6VthKOAlK8sQvUWH0ZIBfXaUOz2nEa+HQmRZQMJES9nNYMCleukA96DCOnk3NUFsySRfvQEvHj'
    b'DiMChh2ZZERARwTMkObdHhEpQUtGGSMUMgGf6CXk9TXPnzE2gKOMyKeU8pFfLiEIANlYRn6TQ7hC2IREehLVJrSDO31GeY4QgdAu'
    b'jRLJFscQyO3JxyAy+VxzsfYHyjUrrcMGBoT9IrkDQm/IkfYdmoUBQx5woI4UzIYPVRZQMXTElENATQzEZd0nLh7xdED8SPm0Zakz'
    b'UaHnC1+XzhL+1Rn1aAJb8zlpgDFXBMqHSVsasaqSGiZBZtR/yGhVmdnSqXFYB596AvF1SlYQbTTCZQXcbk1u1hHsfmSNP/htgouN'
    b'AW/UtjUfkQ2r+gn6zIeVU/ymMKVH6B6NlFR+G6xRcqtqIQPTyOox64m6/sjmShOVTPFLydV+E5IsS+PLKlc+xlj3zVWsdi3kLsBY'
    b'UhERmIrTpMsx5TF7NeZtkUhwku4lCKd0Sy5pEszPmOgSXjE3AFb+uOKMTx/ga8/nz4und4gNiIuTO1KI8ZOH43uPyA3ermD1+eMn'
    b'xdFp8fkj36m01K0EshPsaAWitMVhfYQydVX9Ka0yHfOgF0ifwHSj6wB6RGY+AkjAZTfkD4HO4mKZAxekwOHlF+rfRBuz6o6CX7XK'
    b'U0FLtWmiaN2/EAovLtaHOSzNUGF5Nc55VkDMnhDmoUNzR/k+lEI0ZMp08iMAX0Xqya8SV2tbHU7goUl/WWXqAhtWcWuKneFj/Wg1'
    b'fUwl9EWH8V4dz9PHoaFFH9bI55LCoN6bzb2awudXbksZq3y8Cn3V5crfsOb/4l6S6EaGD4S3pI7vbUPu78IV9S5waUjhkPJ/P/Ys'
    b'reDxX+T9bbh43kvLaLTirSG6nM50P1VSu6VelVo3c/XLfqlYBmAmC7mtnV7yOQwO+kuwpv7qXIS4luP24uKCGrtLE9TIIPlq32Fu'
    b'gpOz/r+IV9KiccDzbQHnVjE3Gu1eFIfoAPWVmrcXPvF9Q44+q5uOehtwGg6mobN1eEmUxykNZ+ZTB5SFsoPP50Mf8jpxK6KaGoee'
    b'q36G/R9QSwMEFAAAAAgAAAAhXADiUZzbIAAAAFcAAA0AAABwcm9kdWN0aW9uLmpzjXxtkxxFcvD3i7j/UDRx3hlN72y/zZt2ZxWA'
    b'4U5x6CAQ8YTtjQmip7tmp08900N3z2oHrAj5EITOQHCc0SHukWQR5nxg82ENAuQw/mL/k/u4M/sfnJlV3V3dMyu4ODTdVZVZWVn5'
    b'XtW7c4GtfvPl6tt79HP/0dk/PGKrd++tPj5p4u/Zx3fZ6uG9s9/fXt2/y84+vAdtbHX73urWveWf38MRy9/cXf7rl6u7n60+/h1b'
    b'/vnB6tsTtrr18Oyt+2d37i3f/azJLuz89Ce1Wp3199mbP/0JY9o84SxJ48BLtd2f/gSbvGiapGw2dhOesD470E4f3z67e4ct3/33'
    b'swd3NZ1pq2+/WD28hU/Lt357evIP1Pbd50A4PX3y+PTRzdOvbsIitMFugdKfx24aRFNE2jIMnbVb2T8t/KfbMtThyYxz/6UZQhAd'
    b'ps4sGKkzszQsdKeSztUfPgTeEFnf3l7+829Lk4+4m85j/ku+EIOfdeOYh6+9yiczHlPXayaCXnGPX7s8/TX3cN7XXo55kkDfes9V'
    b'pA6bn1t4IX/t1WDCN833ojvkoZhxeXKy/GfY0LufLz8g5q2+ubd872a+5XfuLB/+aUP7O+9n41WhOD25VZpvEvk8/JU7IV68yfz0'
    b'ItNOvzpZPbyDQvHlI0AQj6Bt+eDe8v3Pzj74cvnw9uofPzv7x8fQMwln0HXlxZc1dqO0A2GQFjhjd+pHE8Tx7ucodg9ugRwCdLJI'
    b'Uj6BrfVwzq9vnb3zDbamuNujgPvQunr8zdknH5WxB5NZgXvC3SmMO/vgt6ffPTw9+T0Sxf2AGleffbi684loTGPO11cWBlPuxjgU'
    b'hP3unbM/vnf63U0xG863s8NedmM3DHnIZnEkt5Bd43yWMH7E4wWbT4OUwfpYOuYwiXvEAechcDX08RdGY0cC9DI/dq9j2wwlr4n4'
    b'R/OpwIhdV1xvDOSAjpGC5fok5oXF1o71hf4GqeBB22kcNxYXmm1Dt3rO9vGFpuV0sMExtt+40OyZYotzJFEwTZFhXhTFfoIoxFNz'
    b'4s5qM3yX89SazeasTs3T/v60mUYvBMfcr5n1evPXgKWm6Vr+yLR6aZqR64ltEY2MDcEWXDzQnjYNy7ZtAH3aGJoti57MLrQ5+GT3'
    b'Wkbb0QZ6BnYURCFPEdBu2abTxUGWaXK7TcMNq22P8KlndM1hTwEEeeIhwZmO3erQNJ7Vs4eEoW07Dk3Y4T3H9RS4lLsEZlkwggab'
    b'jjUU08G0PcciMGfoea4C5rvxNVpeG5Zi0mDDdC2i17SyNsdsOe0SlcHhVMznGB234xJxttNrCb6MWt22QfP1uM0BUMDdkKzOhWYW'
    b'hYua2EadjYIwJN2JrnGdXQ/8dNw368VOxBysypRt7SHUIUGjSPS1rYZ4kpjqjS2NkGEP/uK7QIst4qlo2xYzQQ89QMfO/pYk9EaF'
    b'3utBzDN6vSiMYl2SqfNj0Jy+pp1HL6rpjyB4Gk25SixN8iRa2VaDpm5snU/1MDoWiqdf1319rIO94nHghgqtQvgP0mimJ4HPdT71'
    b'de4f8gGoAqnEQQY00Nnf9I8b1/W/7S8avv53/Tca493KkmlbDw5wzr8b6Ad/k//+Lf0e0+9Ax9lwknojg2cZaHmo+H1DongDQAWR'
    b'm2GzaauwxAKAzdZWP4dd6XzIgV84DHkWn8+vmQs6nvJNPIrBTPZrbqqDPs+SvmWQ0Xsmjt1FcxRHk9qbIZ8epuOL1H9Dr72mB/X+'
    b'/pvFasQUbj+4cMVNx82XL1+wdmjwbjFG8vsA5lk0YjHQi5KaW9ffyN4TMHNufZBD3ajnj+AcXkXTDsxkIEWw4oQNeXqdc2Hz0+sR'
    b'dIbjaE7LlCY4GlGntLbcZ14Qe/PQjVkivEuzzCW3j8yoHdf1oXiCeQoaxBgvjpKkPwMGSElMjvVkMeiXTPquXC46igvJcSNZ7N6o'
    b'4AmjvtsMpj4/fmlUc5sx9+cer9Vm+uvAXJqkNqvviYfX65dmF1+vV0kZBz8Cxf45KFQFGOpSPg6MQf5oD+oNIafuQRgN9KH8dxwM'
    b'dBf/LYaaZahi18kKkZzDHjdbLdrrZhfGH5DQVlpVNHqzK+d381arNM+5NiRMpRFJxq4PxunpoeG1fEtbtyLese4peyd8fpVFW3so'
    b'NiFn3jEZumM0Zt6Cnhf4HPc1s9kuLDlN+0Tr7EGYE80zMtNjPV3oaZCGXNpqNwSv1deS1I3Tc8kGZS4TrjNgal/A9vsavGiX0uOG'
    b'czE93nbWV3XIvNAFWdbC6bY7nUYpxf3a/t4MlJH5fe2KWCwT62Qv5q+1dNHogC9gvwCbPvXLXit3BNHM9YIU+NRsd0teY2f/R3DU'
    b'arYKjmY4ATIF9WcElhIYQaUEhV2wEm8cxdhIjID2fehH3ja29nZwyP7ezmF1ZzIrGYPTO9jaS45U5kxEsKhBqMSvPxvB5AYzWLdn'
    b'MbtnALEQP/W1YHKoMRds6naI2URfW/7Tf0DWJROE1a3/gJAXUoRmnjHce7h89/9DCgiJIeSHd1d/vrn80/ds9S/frx68fXbn7unX'
    b'D9nyw98xmdeJtCIbTtggW8wzzVts9V+fL796iGP+8Gj5KfQoCR6DTOX0MWSZ926t/vMupZ1fP1q+9fby3duYb8KW+3yU7O8Bu8Et'
    b'sMCnZY/dMNKQ1dtt42fE6O0OPkjPbln4MubB4TiFNwfeAAP/uTtPEkgJng3nYGZT/6/5UUCC1dds3L8dMcn+nkgHfh67fsCnaTZp'
    b'DGrBtw+hFbAl4HcZ/rNNAgCa7PZ6ELIhHuqLRqOEw+xgRLTywI7t9vhobaBZGdYecZ8Pia4yPft7+OCGVfpGIQRC24dhdH0jfWYH'
    b'AlBPTlIoQMf6QUqMDoSzwyqkQaSVSYEG2q6tPMbd2uNhGMwSoVBOqyu0yYKQmMXYYqGYQgukA5lSzeOw9nRpQXU0WJn3BYd7FdQB'
    b'UNIAdhgHPqVeIp5mtE8MMxNysUGWcuuoN5MZpl442g8Sb+zGh1i+IClIpMsdRXENLDmI17Zt7B7v9Ttd+Gn0rW5dqGFzNk/GtdyB'
    b'bIObMCg0MulpQLmJ0wZm6812S98qmA35w1bu6LJ5Fn3AsLvY65v4A/M4m+YBWsCS4jydrkVPP3YeYUCIK33AYxq6aXV1dHT0mz07'
    b'HR2SHXq2DbN4th3dNDv03DJ6xbON4w16bned/LljA6zREs9tWz5ne1ddF1Gl5zteqFhd09vqiiyTpAPUs5APtAJ1WGgubOwHcZrN'
    b'Tl1XRz3t+6POCLJIS98qzKqQpO0EgrhZecdYTdpjjOAOCAlGJuLBzh5a2UMne+gNBuAsN/t2EZcprPkxbt0u3PrTPc/HYlLu6SC7'
    b'pjy7kvCYTTRPW/XdG7kivTqOOWexGyQQgk6i+TSlyoQLMWxWzMASBnTOAu7xrQR8tMeDIxwFizniiyhurm0t5koOcNTUrW5P77VB'
    b'CHQNk2QNwlfosw0DtAa6zR78a9jV/lbWb1mm3nP0Xtarqo7g5THtQ6tl6+2OBSwuehbUY/b0Vm9Qr1KHUQlM2ta7ut3WNaoXFOir'
    b'S+mhyugOLAkIa3X1dYjCZrQMG2xGu9tGk2Fam02Gaestk0xGu4tPqMots2t1hyii9iZCJKzTA6619ZZNateVzwjf6Q5HXg/hLSni'
    b'YjTOYOFoWIV4xtE9l7f9kRhdLwzrSzOOgXecgh2dAMsTaUKTmax5vT7ncxQYaI6hz52CnLBg4oIZnXAXS50TdEn+PFbKX5slpG33'
    b'BCN05Gjb0TUsv0gRwM62dW4niBTwATbFdPS2sWFD1jnXtlvILdPoIjPgpd2iF+RG1+fuqANGoOnUFdelRlqJ504xXpP5MZEAFtDo'
    b'Eba2wKa8iB0So+QOOV3f4lR4anPf5m2NEoktivmUPXg14GwI/g0VbIolvxFW3kgfJ9GRrBxCngl7E9H25G7NwwqJz8/RSPAVyG9k'
    b'XAfUpYeUZWyTaknyhA6hDWvQW7omKnBKf8fc2L+umEL9rBZAlNWPKgM2UOGA0i50x0auF4RUutE6qP0b9pcgHHBfTq8L/+mwOFxZ'
    b'iXQHvVlbt0mR2x2923oSxsrOh5Daw9YLHnRgR3u6TTarbeqdboWHLbASju6g7dJbBkpCQUkmWVIiaWxbdzroZuG5Y5SeIeiSL1a7'
    b'/AKjUJ48xzU5Rx1WpFbwD8yuA44bCMCt3miuStsEStYpWc83qN1p67016wk5LNKBaV3Fa6mCvCZ8JG9yA1p616nwDSz9j+Ybygw5'
    b'DmQJvHSc8osjLKpnuK0RWcTWeVrtuUcQX6Be57gt3QLTYxA2MPpAiiOfWyg38hllSNgO3nH9EdhtZ4Mq58c9oLkpBA+owy7z5ql7'
    b'3V2gksc8hFVBTutCuhIGkHyzxIv5dRo55lgKY29AYppsVmnLRmEEZbHQXAIXWmU/Cx0mCUxP/v98v2W3wG11Oui12pudFmxMpy2c'
    b'Vk95snrChDq9lushs43WuX6atNlubfLHtkV7aulgme0f1ndQQwv+QwEnJ5ALk1AA7LN6VtZv5O5D9EIPmhjRm/uWcsCM+3HcPxjs'
    b'UtSHTJr2jd0phOkO/DQaeTjn9qc70HbBymuMprFL0ILeg26vMb0AjhbINRvdZqtUYuzYRZOsMuYB2vkmCWUkl1qaC316ZzjiJm5B'
    b'u1UVxupOdMGkIL/BkFtg1i0H/usYGyz1sX7csHM+oyWu2vxzqYw5LEjRLQvdIphM0iejK58pdrH4CINwe4MOveB6HAuk42g247Eu'
    b'1IVQs6MgCYYQJqdjCLIPx+QMI4xg4mDSVPcSIlsIgA8OMBnBVZOZNWFRpZeOmb0YrexloDPwwdcQFpQNQsAeCr5pl59b2bOVPW9I'
    b'eFDOJZIuhcT4f7OQXBFZEKlYThQPYNVw/vxXRG+W49jilKjnehZEfYV9U7HYGRZDQhs5NsRi+pbn0NFUt9UbuTyjgWDEyVzPpsOz'
    b'oedxES061ZmAWeAOkVnEAPAYpReQL/kCw+QLJa5my8PEFeNemBvWYq4ZpQD0Ldgzu7sBaJtUtuM+RH2NWvCzVv1CR1/0badBqkOl'
    b'gFqwA83d3aq7omgfAoTgZ3a/3zcu4cmf1xn62kWYHpLXbgeluciKXoijabpNFX1vjMWE1L3GE8ZlqT4F8WIwQkRffnQdCIu5O3lC'
    b'RiR5ZQMR4EWklwcrCrYOY3MHtAGyenpuoWbYImbHZwgh6dnBgMMRY2wMjbvyuUWpiYwJLNOGsIBODbtue9hFvq7HHRBdQajUJUwQ'
    b'CNtgdLMZuuK5ZcBGAiFCP7uu53qVbEHsB/Gizw4ODN2g6kRb3wZLjhvegxZBIJhY7EK3iXWLH7IbiFPbh6Y0dqcJSMOkr9Ejhr21'
    b'bWDCttVz6rllwfG44A7vohEBR6w2c3NEtgVpF9blvDglK32bwHJMFhwMdDtoCbRSZRS56zq9jt9W9C4DtiFisDAegS1xKFuU919I'
    b'j3o9b2RsgGo7PRGbw3RdPMsHKLU+Ko6B/a7vbwDG/LSNeSCELRjjQhAgiq8Ma67vfCqAPcPvbjTa2t5OcnS4n5/hZ8cvNEIc8Mu+'
    b'G8p1EVF4hq0v3VmgCxM4CvWX6gk689JjGDad48G0C9HQkTjrCxOuYyazwMwlb0iDCYQ8YvhuhojuEkHjtgkDIsxN+8wAZCGP6TYD'
    b'PE9BStzwOZxRNARJMufKe8y96IjHoL75XCN3HqbZazFZFIkLNwdg+w/QAXjzOImQKBByZgwErtjPFzUOEgjuFjgAOiEDC8T1B3wj'
    b'0p/HM0FJxcQNpmLFRj5lzCGtBjfgv+LSQSgsM/HG3J+HahM4NkymnwndeKJySGzIIcelJDwEG4XE7gv2NwFzvLgqm2tZf12BnM3p'
    b'VknWpbMjN5xzccUL0RZATTyjeA4sHyeu0rjd/JZMfoSUgADNivsrE7kJfuTNsTjQBJzPh1QneHZx2a9pszjy5wS6jZXuXBCDEas9'
    b'JaD//u/lcnw3BYamTbC3/qIuZXVXmag8AqYF0zHnWmlIAHl1/ItXr7wI3Vt7fnCkGB+sJuOpQ6kxSd1DrjFEvU072tcCP+Sbx21D'
    b'3C5R7O8lM3dayjdm4iRLPXth//Mde+XnNnvlF6CJMH5/b2ztn57cXL2VndGw5f3vV/cf7+1Ax94OIS5PTELnwh4lm2hK50l2FiTf'
    b'9vcCQBRI+mhd+dB9YXIyWsR0CWhXqMZ2IJbb0yjNuCKbqrPsEFyGhP7dYvkpbGZEGmu7QIxMyqdWkhWnX3+zeoi3CT8//fqWhujk'
    b'XUO6rFSbuhNQ7YDEd6u6PD7DGmqAJ2+SAVsNBEC/QKvdqucWD9sq9FapBP1JYcG40OE8TfHaw2IGyxcvmjJyBr7IjRcFsySo3ABa'
    b'5jjwfT7tC3nd/8sfvpU0MRCF5Qef0E3OBx/u7Qjs50yZ4QdDiyccLoTH/v7q05PVf95lq+8+x9M73NoMB7FW5TvdStxfnpys3nmf'
    b'7QnNLxiIvcAy9WYlcZ22nhgeUaswDchr7BEHneLpfz/e2xFjcl5vbRGvxVx42oU0/cDyIP7n6gIf3YZlnX3yUbGyzRK3teeKsC5f'
    b'MThQMIASM7x40YTLw+CqJsFm8DDT7rG9f/b2++IGJFv+2+fL9x+z1d3bq8efgpbaVcXir2/UqjJ+WBQ4pNIi4X3/Lzc/+kFJLCq0'
    b'a4ouNDAzJ+rRa5lGaYX3cwql6uIZAvirbFgx034pQoHxNLCycvcw5mTq90srf6JSgYnmcW5AiYrVW/dXvznBw+icrmE+B4UE+wbs'
    b'vcLXDFJc5c23Zg1YBBEl6E17Q9djYfGjSKuskHry1Qk7mTNrArKFJ8o5M0vddD92zUiShG7ik7wZVJIY10+EMIqIb/n1LQbrBAN5'
    b'evJ7IYgV7o5dcH5osrYapSvGivXEO1RbKg8VI1llX67oZFRJVIcVBuHV2MLsZnw6Kkf8kORXLjGYVptZtrbJNhbXQExmGWPTclRb'
    b'i5dNKY7YyQZmcoKzZJTg4TWGvZLP63YfLZKQ8ycIqwz9FKOw+ube6XffMymwoBjLT+8XFiHrbp+e3HuSKZB4C1sgGzJyZTiD0Zl2'
    b'UPEpA63edH3/+SPQuhcBjEOwU9O8MPCuaToTd/ezuPsShPnzBC8bX6S2Wp4glFGDO3ky2gB1Frr4Zniy10/GQEMy6BTC6crVosQ9'
    b'ouD9V/PJEODCCNKfq8ATCBQworyc8klNiw/tJu59Uzgy5VIZBpMlvxVMvXDu86RGiOv1tSic2rO7OJBspd4YAuKdC2z56b3Vf33J'
    b'MIAUt16WH9xiZ3dvrR58yVa3Hq/evovfVwgfSvdfIHD54xdndx6i/WKrB7fllxTlGz5y92DiMuuI6IF6wxqHNUnxYPDVlK4Dloiv'
    b'jt3AdDADhzwXhwqrp3iRKed0acYyQ5/azFGEr1eCc7bGXxyVd9KGs9KmJudsqp6tWUyzW96c1cObqwd/Wr3zHjx9CKoGKTBdRbpz'
    b'b/m7e+zsk7unX/23wnvG5jPgNH81mCDK/OZe9pAnLes8pOpjABZ8UeUm8SaHFLarnmnaboH8OoTt0fUNqGew/jGeOukCKk+/y3lW'
    b'Gs3wu5G4yLVwYpFCP9UXKWIdrAp3YxyHtQLqzLWsmmxXZyCdLLArE2ZlhHL+vquk6rtFqr6rpOq71VR9t5Kq51WISr6+W8nXN+bD'
    b'5dR8t5Sa71YT+d0N6ThWRsCW1c7hOBfp73EqhE9lu8hU61n2uzGHfQqhmvF8WrzMghl5q4q6SJtAgoXLeQqrKAAEPwRP26sgw/YM'
    b'VdGZtWRIRSWm0Lu8HPNsBEGjO6VVNUWrugJJh3Lds1olKe7/CgKbgZ80R1H8PKR4tVrg6yIjI7CDzLDIoTPY5YNgUB+IetSbMBrs'
    b'wTwdX6wMpEYceUMx7HgdbBzhiRkuZw4S5/MRZi3isI2EBeQPhQT0IFzgguhbHMo36NqLL77rwTvKPhtG6bh6+RqhcbWCfFNZLfXz'
    b'Y3cyC0XNR4xtjkC1a7P+/kwQXddZpeOprGfQFPeaanIPipVlswHabIYmTAjGrpYjI0hEl4/IrfCsrrq/vCqlfMhGMd81vsCdkbbo'
    b'lZ/br119/ldXX3qlKQcKki/jXe7aCEeOmgQCMga/yhQQ6ipui7g6wM+w8g/LDrJ9FH2KOIuW81DJKBqR0YdbEN9iNvsVfqsIcYvW'
    b'qGWfguUzZCDqHLLtXIopGh+I7xM/oqLLyRerd++LGYpP2WgOMTbDTm/1hoTT1riuKsJxpgkw99bBphh5sKU/YTcOAMXgUpO+N4Pp'
    b'Na10cZ7MdR6zcBR9skBS0f/qrzKLXbijjXYOFOoqlmCqX6FRXSYLUZp5ZSybkt7yClzmC8TvHsT0l5iomwFPpQ+nvnPAc9+SjZWk'
    b'bxxNTqQYK3wFMCizbKq3qF6NFPEIH6HZADZhfFLbPIscmgVd5VgLI6co5WsRHA4bVD6RA0FKBCsJ5V4lOrqUfYMqE1csEWqihKL9'
    b'78fIv8I/wqaWXCooJnE6q/p8cmv5L+8hiKYpJh0pLdVz0WlIqupsrTfvKw5mf8n5TNwQFGU8cLPZnUEPArlrzE2Ljx6RdB2/lZyy'
    b'sRuO8PpDdmrrSh7nh3/ZHUt3GkzEB7/RSI4Bxj6TtSa1N5P5kD7oxLQQfELhnnCFOThJ0tD1rhFrcZ20ceycAaK7FOdiEQpoeO7q'
    b'1VfxHCogohCRNge7CPYRb1/CPhQUB7AAd+qtQSk0yuAgE3MVnAgCBURqcBYwXxilaCWaFf0V/8vV/cegJHBfq3JBQSgj5Btq5bx0'
    b'mvBMGKrmM+UzzPByW4cNWSU2XzQ2NinPRWOaGwckKUChhRAtBnkriatglDKwLtCAQj6TgiYOwazXNKoTZOBgxHEIKJ3gCo2HaA9U'
    b'5jyQtdA/+zwcK6QQgClMJVL2+0LL7n+PhdmHd1Z/volUl6LSQgvlMR4MEJaJIB9hSe70my/xW2yZgIukXEN8WK774yP8UB6ZIRFk'
    b'QWrZc1GtD1wXEVum30vXU8qiUJAHhmHpUKSgZOv8AvXbn2YFapUHW7iQgj9PgC8K3OLTEPx8RJS6EcePAixVxjcXRfLKQ1YszmRu'
    b'z8CtlDlKv4j/NxY+FOCn1B3e6D1lBpFnTYUzVZMCCBwqMX95U4myQZHt0ntxflsaK9IrZbBoqPi5hL++Xl3grxdiAC8Voy/TKZDI'
    b'p7VGXmrAtua0DibIv4rfgdVsXTO0+rqYEkL8wKmESh5OX/5rdGkCWeCrCp9HF7I4X8/9ryzQq+gyekZuECJ2/CWNmYGREURRNX8j'
    b'40SJfaDp5+N74ZnLLxK+l5+5elXg+8vNjyruXFbFSUAE/KVm3lYONrib0J+wKEBADOWclBHApEr49/8uX7380q+asjqfHOQMGzQl'
    b'qk2MU84DCuZNqEqiznyJlfdUzI/aIDMvhRd1WroU/s3clESW2InxMWgPWpTLfi2nnpBpm6W5IH5AlcWCWvpbHQcqsYNGTbIBtkpG'
    b'SQVb6jJQEnInzytWn31I+1m+YHGOYmXHF1VK8g65pPJ6Nsb9VVco5OFIkZjYvU7hfSlBKZKEUq0ds4QjiEGo0IEiJHYM4uAXAsgN'
    b'eO2oDmTKbTzK/36DVa/D84tYZ+Ny77Vr0fYvX1mXbMVszDmEMkCoLKeIMz9cTJzTXAdxhHi0FJII+GiYYGnYp+sJAlWWuFZorkKG'
    b'kNb3Gd3vmgRT/E4mw1XHWxeH47zXPS715njwdoW8Rq9Uksqz5H8UI6eOjkKOdPbr8oZJw73OaDD1G2bJLtKAdhbVxmxSLMRYjVp7'
    b'O59UfMre+HX9glV8EZsNXxDzYcH7xJRLzDK2a0fb+GncBbOzU8M+eoNNNM01cG/i0x/9yEgEZRA27QrQplKOHlaBlisA8MZxQwPd'
    b'Wih/CKRRg3b8mveKhgjHTVMrKUHpK3m0TIUkl05iBlv1Sijna7rYlOLvi5wTnQH/qTBTdmpSTAflmySZ8ApG454RdMXjaSKmOLtz'
    b'd/nFI6acqlEedvr192zTUerpVyfQBT3yzyotf/dF9gXrrpyGgl4s8WK9t4aHPHwySxcYosooIJOS6ngRt5ZA1IExB+Pq8efGQehD'
    b'JIuKsKanFaODgOqNHC/Gq+byUg7wPzhSixgwuBSyi5NHsqoaa4DDzH0lfrSZuV86MEcPXEZUdUZxc5M72uCJzndCEnMWaJTjC/A1'
    b'6/bsCWunE068Rw7GDIx4+oShQ7puLgg9Hx8EqgoP1kMsNbLaEFSBf8OCrFBadHAb0voCvSS6GsU1z3FddcUPoltUjmNgVVVCZSlC'
    b'awg3XN4YdMSlaTT2l3d+zyTyDEZu7KBCNu2fO8N9rQGHdLkMXVRIc0uKw3I7sLlyVSxOBiN5GC5xCDpkZx5DlN5B6uTasmZaIa0J'
    b'/2rUu98Q28EkfIbPmwnxxlGU8JcFgmoZLcXvjsVRBiaD4L2VM5CfMYdqCzZMaMJERsniHcbRfJaXogWigbRpACAxgxfYFo8lYATK'
    b'YQlT+e9DJVRDliMOxHGJHNdoAGHYLOcqA0IUAFDrVcs8bBWYMWytRMOJONMpQF+OOe59TT3R0HGC/NQKE6FGIzvCECdLDSVkRZRi'
    b'y5SzJDoUApPvX8xJyU4ZZAO90Ex4NTQILyqYdDa9SPMqUeBFcbRwQ/Ex6tzV8ylBhBycGej5NBkHozyIVFCVvRX4/XY9h5pF5QMm'
    b'kqK6IkPAHVH3UAqDkmNVOcUTH/oTdOVDxKdyyVRri/t9kR6JwuMl1gVBs9W6W3ZER3HE5oO97NsWWRw2NlJVqcVWdLjEWazHlDjd'
    b'V5LDPHY09UqFdYdZIjtQGjeSMp+OIM5LxtyvVMQlMXkAaqi3fbeBqBivrmMRsDmNrteATRfK13o3T1c6jla3JK/cZ0hqa6QVt7uf'
    b'cIaZQSfBZI436v0ryRNOeKsXkTdXyeUfaORAIgbSBWbg8/qaWela9BqjIKYgTJVTaogaslPsyq2FtXPsXIqzQhYet8ozEHhcO5p/'
    b'szicr8RiSu0RBEteNBU6uW2WirlZaqtUAirRtKJqSqu6V6QfQnMVzDRrbvB+mKaq79nN58iQr5ekWLHgXECyv7d5QFMUf9VIp93Z'
    b'LF2ihlyyJAXfs0PsCv+xKRfuckUsPwJSWJkvfs/AxapcLR3oV8jPt3R98fmKc/DCc1QvCKwX+8T9KXXFmxej4lrT3N11/Vu/XFGl'
    b'vEpLfgnr/B0oHYNVmK10yZCzxPfzvj9g1YsZP3TBo3S3Q5lgw00cucIiOnhRfHTyZnETA/3vjTqN/z9QSwMEFAAAAAgAAAAhXEk8'
    b'Ag4mFgAAhFAAAAoAAABzdHlsZXMuY3NzrTzbjus4cu8L7D8ox2igPZF8dJdsYwab3QDBIphFkH1JMDgPlES1tS1LjiT3ZRr+91SR'
    b'lERStNtnZjGXtimqWCzWvYredW07WB9//INl5W3ddk6fH+iR7qyCdM97HHacEznRbmet3MhNPW8abGiNg5nneYUY7EjV0wJGYYz4'
    b'WzFaVw0AXPlh4IWhGDueBz4x8aMgFoNV8wxDtCyjshRD/TkbanybBFmQjxOL6ghDKdmSbMQnfycNjMUxjUsixl6qtqYDjGYwcwJZ'
    b'Vh0CLMssTEfEnzpKF68f26bdWV/++uefrf+q6Zv1M3z/Yltf/kL6nBQVGQf+0jZ9W5PetvCN/kRyOoI9DwPt+p2V1+R4evT905sd'
    b'bvyXVzuJT29rNqtsG0AxjFzLg7Gv3iay/trAW/aXv7VDa/2dNL31n//9xf7yM6mfzo31H+1wqHL4/m+nU02tv/+7GLH+RgGZHqY7'
    b'Pe0qvlt2pjvrhXSPjLx8yYzkz09de26K8RE74hkfp39vhgPtK0C9aRvczuWPf/jB+sjaN6evfq2ap13WdgXtHBiBR1lbvFsfR9I9'
    b'Vc3O3VvHqnFeq2I47PzUPb3t5SU7pF0NJIe/tBkeaV1Xp55aZLA898Fy7e4pI49RaIehvfXsjReu7aGDfZ1IB/OBVA9rwMrp6ImS'
    b'wZY3gJgAydvG7mlN88GumtMZ2JvRuGoOQJdhMYdYH0N7zg8OyYeqbXZH0lSnc03wy95yXmn2XA3OQE7OoXo61PDf4HC6SlhNUK0P'
    b'/kystrfyc9fD91Nb4alO83ZF1ZOspoVAY/oOAPgbTTs4pK7bV1rsW2CqanjfbcIUIBB9kYG+DU5B87ZjWO/wzGDermzzcw9i0FcA'
    b'2fpozwOTRWBDCzi2KsTpo+ys/6U6ntpuIM2wF/Octix7kJ/ghEf8y6EqCtp8sz4A01NN3tkq81sw5eDZB98+BPbJLqunc0dnlpCe'
    b'Wh+vwDpO1lHyvHum9IS7RGx3nBIVElHil1WYB3GS7vmWXw/VgHvb9PD3QEmBTCk4Eeh63HnT5la+629Buci8h6yV2J5re6m92cbr'
    b'EVLVNCBym7IjR8Casy4w8aMH2gmENid1/ui5wJ6O5Vs/CLoJ8V6v13u+TxAxRmByHloFMhACnh4oMs8uDkEiRiKWoFn2BLgKXh7o'
    b'sd/lFPlk/49zP1TlO3AafAXuZWrFyejwCppq/0ROOz9m57JBasLyz/PBcCyca6DxZQ94YM9o6TDIcJivHTntQV/CFDaGQu5s3Cii'
    b'xz1XCtWvdMc1mZcAUUBVRaDKfOCPtYJIdXwaaRjgXsW+2ec2+wecMSjhYYdbI1WzL6sa1tyBQngHxVrTR29tZR2+0tC+f3TXVtW8'
    b'0G543GxDdaF+6Nrmics3CCqnbuRe5hmZ+jBxXcFHEucjyCMg0pCXmYYS8YAtyx0sRYf8wIjHaZAyEiRIgVRQYIRCjHBunq8YPrXA'
    b'MyjCHUUN9ELZgqn5sE6kKPCUXAspK++Lm821dG4eTpFJESXunikwvh5729p4ca9sZHdoX1AwpoFfSFcRB1QUar0fT+SJfhu10Wxl'
    b'VBA7Ug4oAuNWv3yZt0kykFXwBfZCeh1v5hdk0aoBDTSKlSuLsnSAfB9l2x13jIH+B3hG3tv0mO3PoqSnCoaGPU1IL0B76z2zggdS'
    b'tK9Aege1KYqTtQq9LKNhWCBwAOyAFempvanhGJ0C3SxNQLO6zZ/3XFDied/4Ueg0tJHnfhe5D9e2ruDiWluGh5+lebndIh5Co0nq'
    b'J41fDpfNS0VfHdSfFQrQVW6lTXGHKkLPZeJG4euAVrD9TQDiEaB4AG5exBTWwRvNgjO0p93El5J6CWCmHbCXoxAdJUYugb+38RKD'
    b'nopHNTXqAZ8ZHV8oAAm67zHJTVFyt0vogQF4GGnQoy2DHsjQUSlqsEITLCOim2NbUPAysl47DabqJfIGE3dIpo5zBK691liHMZNk'
    b'TN3Upd5WXXD0XBZgJQdHAxuqYOWJn+ihQNNDoK+nvUUoSjhBYtfA42ZOR5cL7akDE0GLH4fujIpIIMlRWAVuGEepsn0vgnjDEziu'
    b'im0JcQFCR97u2lonvkFx47iD6nfHdDAeD5776OhY3I9XYNYko7W96YH5aupwL6ftpvEc9BETRT7wOQq45lZQiWsPV6awf8sYjPwb'
    b'u0sUDRygMJbMRpnne1RXUxKbuhZIPRLDNxFDeKavFUQujXZsqmXm1FIUGPMj5L0fyZv4jC7aXvW497pxusa3Yu+uLGmWqp2YEV1K'
    b'dGBUDu0JjY8Nf3Cx09JKqozpeVs/USglb10YCdSg04SfRrkV2rSm5TC5nv93rsBwikhnc+oqmPTuZAN+IU+o9Ke3JcpGS9MjnWks'
    b'LN0n+kfelYu7msQtoB4tbyoDz9WRHz0QBetxkLuODiew+kjXF3xcVxFRlPhptOARREKimRqPkJimEJMJCCAJmR/uVbB8ykWGMa0v'
    b'QcqzMi4xolsxHUBfKoiwcqrYR4ng/LuJ6AsQP/XnI65sfYyH5+GLumrgPsStA/Hd/SKCBQ48AvcPznfoq/RzD5XHmZsewljUkiwS'
    b'tDcshO/tDWj44eDkpCuQndviDOtnXfvac/cUfHOIAOGpQmEkDunmXIPnuQV9sldgAyM/sNwH+EiASYmVug/r77GrWwOy6rmlC5+I'
    b'RU2Y/QlcETCIF7n2/+6YweCIhQItGa6meq7YZNVxifbSVrjftjnRDh1hAuzlFBRCN+non7qq2OP/HEAYRiBUgTXPx6bHMBoU9COE'
    b'3GW3tuZvmziCASmgQv+Qk8dHr0wmQD+QbpBRGjdqwAmdsoWq1XW46vFFsvlOhb9Bhq5643lOWQe787EPhKVVJNMza4GanHq66ykY'
    b'FzJMhnI0GoCDhZqVQQAxem/Pw66s3mihQx8Od52eYn7Ao1pGi0vAsGDXD05+qGpgPpZDYjTfoSERYQk/mQgTl773YKci1l/1tAGd'
    b'4HAiWRpgZDp4t0F5ReCPwXrKB7gP+DqmpIA9za+reMl4YNbUDqIH20NeWX8K6QYiU4rG8IL1MUagvizlOa2BE5YReoXZXzbEP9E9'
    b'avqyhpCM58z2EofctrZG537lp4EfRrphTfxoMqwRjcqQMQGePvOhhe7ClPRa3cNul1EQGvpJRM5Cb5AIpBSIhSt2IfKtXfuErrdi'
    b'7nVtu+XK1s/9MIztVZAEYRSv97+CSBb0DWJ9Fa87PHoSb6MiHrddunTL3febQO5LQHRcdlAoucoT+5USWOF9gTkvOyxCc/SeVllG'
    b'3JLGsXYiRt8kjbZJFjBdRIG7c6HgDCppf78a9lC52ptE08XBqIrRaxfq2GdhcoxhMgvCBXbMzTSbSGHu+BQFCkuTRZPVQ8eWFg6c'
    b'0rke7JES5+6F6qp2NU1Gh652Jr9mKjbc0vVLwxbegPmTVVTmFCC3Qhl4WAjtDkMcSyHh5AVgkujWntj6mrb6zPObaD5yrZpaubFa'
    b'MZgti9F0XAeylC5r9+XWG4V0dpLRYfKn+p6uCGtfUKbhb3M+UpCDHWjrcw2KBr73N1b6pSADETzmcBH68UvpfZkSlisS0bwkyJJd'
    b'm9+RDfs+BtDhomMiTkdkO4N50gjaeabv9oqJgvPuiAwBTqjpE21AZNpXJefkmf1qE1ij3r+RkmSRx+QYocuCZsXVg5GC9AcKViot'
    b'thkpWCQiYz+Tk8NWKZCI7AB7Q+Qq71FmEPGLTViKf6nNx/iAmXpr+t+ew3BGKR3lp5tU/CfulrfQKWCI7+HTzUiXocqfe+uDoQoY'
    b'7jy1GsQyTEXVcR9+x/H9hOW0nO1yNZgO8YmMtztPIh0lAh++2s7fS9gtXR4BQhRCMNXrhS8H24tcZijURFHoo6FfCSMmtLzKFJKD'
    b'NFIVP09+lChhLsCcCHprZQUmlNWpX1hmzaFliSVVGHIwa4/Hi6WiZzpvGbdnffDR3SoIQz/y9vzrmEsavyKDk64DZH0r0AVrhsH5'
    b'X4Ox8ZdQQiuUzD/bB1dVTH39WAzf7KsP8wYrsI6DKAgllrjUp9tbELtSf6csMpIkt9451if9pTwkAXO3VkwfyZvnwjLNXatU8CGc'
    b'FAP41j9aUCiMPebjeFOEYmJCRS5uS4Bk97haXY2QhRpSIUuWR0TXEgDHmxXzrHft1fz9HiOBGgY1ZmoCpuQK4jGC+8zSyQioiehx'
    b'BdDzEOIsa4W3qqBjxku8/712YvupmdAbDmZGYefUNuWZRXEioDYEy8G8Biu4OSFbQwSHU3X+X5HY6/toqS+LmkStqC555BPT4N8b'
    b'iS8XZx00iIJQHA+qM+1qdipV0cM5RrAFl+n2POTtEeMpEdT4D6Y4cxskGGfeqvRgojrzY6VkszXS6s6NF0oVHxOOrIAih69jvEfT'
    b'MuQKyASFGTilD8NhaSNWnvn84MxgIaR/VEj443D6Zmsjzbe1mtf1PD/ycy0njMFvRO9dplwsUy6W8VPfhaPQMtokjMLkd+5mPBIB'
    b'cxvTmJLfiboGsywLN2PRWHuiaKfRDok0jqKrva+ON+l+0YuB2UCJEsz2m45YLuW4c4VHE1m9fQpA0o6pcPZk+jo2RIHDR49GzMdA'
    b'3lTJWskTHeyBa5/kVqMtpj4jlhpmFS3hCG3dl8O0D0wqW76xBLMKSJjFgep85eh8aQKtZ+KF9jehB5YAoBVde1IZz/XdxAuz4tqu'
    b'MOJBMvwTEtruHNKODV5CWIUjiOlf0Ot62ADvuqPFQCAsg6Wdu5YZiJZQf1ISAp9nVyJMUAIkJbvij7kVPCy2oXuDelZxcw2bxdh9'
    b'ctCZ5vOv5EHmWNoERo7FR2eb+xSkeX890I55zGK6051raswZyJNgCA51OPOCCMOhJMeqft8ZNHrhYbcvr7bRouJFC54O/+21BR9l'
    b'yPa3D+u5OWVRTMA1v7+0pNVzYlGwYG0kzJvWS/y3O2vGQr7WUzCyLa+g+2Nd7N72AXP8uCyn4OrRFdiiN1YCvqxGb+XacMgd3e8p'
    b'oS08C9dLfSaEPbxIZerdYAHeBvzo2wov8KP3mevoXjt/voyoHi9KPPJDTN2MDphQQ/FCMc3bX/aiylSQtNBIfr6WFBYInaUmdk2l'
    b'1TvEgmU9kBxIjURtaAgmY7DKoyKgvoaOaKBmy2CWYOd/9b4yhSP++KbYPZKzn1o7BskRdWOvh7wwaABtZe+rP6mNuNyWpah3hMt6'
    b'xyKvaAbeHwlWdEwKbVMdT2eWUmSdtXKHRaTZzzHdr6aIhEqkIECDVDTqMcx9ZyUGppcWRmvslxH6kGkljMNHWEvCmRz5PKCRbve3'
    b'y3q0or/29/boz036QWJ72EvtR/bGi9Q2/cR/WE/N+Q2t1/quNBeRVPW3qxvFOxtrzdENtwFs8zdg7YWJnbp27P8GpK2xoZAFKqKf'
    b'MGXdiiEQMkRCfvU2vn/fJQ7pusaVzmuFCgpp1pOdGL2ETWfMYN/hZUmZ3oTpnftaNcb1VNdec0F24NNaWHXXK5Kz2bVOwtKcKzDB'
    b'oM2Gd4zdBqqkuoMrcZzWuRDpsCedqnSkrYTNYzN5y/qnOUnPXLEV4LeMcoYGd9nI0RT+iUSDwexYaC4uVg9WfMKRwAamRCjT5Uo0'
    b'4LJGgj7v2rrOyCwdbhTExOJ9ZfG8Hs97LjpMlz4Sb3fXKtciWpmz7zNgWFeD+7kfcjMMIIxio5ciLR+FCxs2o8F8IPAc5GUYItzn'
    b'uREkOlMFeIYmvEHuU2EmfKQ8Wuf497k7LsUS/mKtK31qYRwnxWKyuWQu+1SBHwW+rjnT1N0men2a97D7QehFQSAtdaiG0Qs+Vn0/'
    b'fm7Ox+yeGE9qePBd4z0GZam5NpeUXhlepJWnR3kKW0wvGiKL0po5IsKGY2ODxITCmP+Ud23MiRo7942JUoHb3GPwW/v7WRNBmJA4'
    b'zyJ3xlpF8XaDq+QnZBloI09eQ9wcUxsrzeriStASK22/hgbN77qnlEhOS3Jf++mifVURusKLfO8O82bqljZtJpu5MgYPenRKt0Ke'
    b'NB4zQDCK8Jjw3FIX/Fwl5+d5RaDn/BI3yrbx5V7wmWqphQPLijFTuPd7r4Sky7zNWOvV49VrTfaz6QCf/TI2AC+ZEdsc9KZmOfE3'
    b'p+X56aYi2Yt4fH8fI6tx2kH6sNYrz3MjY8ruvqBDGIw9L2y10wG9QUMLmaQkvSjVeBa4gNDYIL6hH7lRbuB4rf9MW9/g6yzWlxKQ'
    b'fuhOzVDLCu3C29EWK6unnJx4Mujqra+UtdVjW5E7x6NBGAZhoVCidEuP5sV2tsOij1IlgXbensR3vBtk8g9YOlkyVGP8r05Wr/mw'
    b'fMzkropoAHkM725HShgqdGLEVaJ8Msskm7Ti97Bjgk2zcvYrxGo8uonTyDTlVm/2RFHf1ONxM4kRLuh7I7I25t61SD0jxROYBRBM'
    b'W3w+ETT/ch9VYrID1+8rBSpL6IW6OHGXFSwVFXU3poA0ioIiSFRtnXq5Ry/KLq4F8CMYPwmTKNFqbn4csNYDJTaS4wB4WLbt8E/K'
    b'uus5jqI6Lk5uOg2W1sa6hILGdEl9BZvPaKIa1NS9jPOu1kyu12Uum7olBSPDWeKL2BWB8J+OELGTR7B6Je16YErwlVl7mLgd7/An'
    b'eFFizX/8Au0HZTE/3rt/HC+7w1PSVEe+PD4FP9LaeCm/RIrJiwu+/adn+s6al3prnPRRdu0RArfx4n4sXVJln1CY//eR9VNbaBTG'
    b'mZ40kXljF/bjC2JL81WnLe5WYL/jv+Ix/+CEaFyGfUlX0KcLAvNtZzbkyUNED7k5GFPv/8gpVxBMwhsIivdUBJcpanMIKRorZKvl'
    b'Kn2Q3rT9+XK86gCMeu9ivLXuSz69uGYPsCaqfS5Aof4Ombl0KzokeGlLbQeXzkHtglebAThs9QqvIo48wrlI1xqnMNpUSwNgNy+V'
    b'uZfFTUGxS+m+X6yDMpQMXD1uX1ySlK9+KYfm32RFo4kEm3cx905PmjMSlUG5t/lz6yc4V7n7o93luZJ/WDTt4Iaul76u51Euonol'
    b'Xz+5mDPOoL3yPTeVjvedl3TQa5BcPxGSif1LVQvtoLSSmpzKnkgfXtUckXtLc4yMgPfI52XZNWFNJAy2b1pdhKmuQVA1Oye0zcVw'
    b'YVrObcjp9bEYtnBCZekYq3VqZ6m47n0xS9GoKlz1QviitK0tpUmV/Ga6vG1tRPvKrbz7yqXepA9VIRkrkLdFCUA7o7rmZ2US6dtB'
    b'Gyt1bFJfu/bgpfK9h5lyyv0urR3N59eCL9rVIVu5JWQioUHOJytkrDGIeIMvZq7Q6reDTXwwl1Mniz1XCjREFyl9E19JyXXtFxAi'
    b'VfYx935dM+hseU2aAu7uj3I6Z7Gn4F/KQM/kCMMlK2tJ4nlykM5PP00Bmi4GcezUtNmEnzELJnfQJcvwRHYj1FzFVWPHffc5PBXp'
    b'Bjm45yekJwP0GXMhd3LTlPB0YcRvRMvuNIFL86JmfuG/OsZjF00bTgokEZ69yVwEkid8RY97Zv0tzZA06vhzM5H6khx+fqrKXaMK'
    b'1zCSBPOq/8LZajLrNxwd7SqyXKpQCHclKuJfBRl/sH+YROCH6YbPHAqpP/0l/9aO9oTXpcA3PpCXCsI7TEwovxkG//4/UEsBAhQA'
    b'FAAAAAgAAAAhXAAAAAACAAAAAAAAAAkAAAAAAAAAAAAAAIABAAAAAC5ub2pla3lsbFBLAQIUABQAAAAIAAAAIVxuuMd7ERUAAHA3'
    b'AAARAAAAAAAAAAAAAACAASkAAABhbmFseXNpcy1jYXNlcy5qc1BLAQIUABQAAAAIAAAAIVwDtECYVw4AAIEhAAATAAAAAAAAAAAA'
    b'AACAAWkVAABhbmFseXNpcy1leHBsYWluLmpzUEsBAhQAFAAAAAgAAAAhXEpWwDZWCAAAxh0AAAwAAAAAAAAAAAAAAIAB8SMAAGFu'
    b'YWx5c2lzLmNzc1BLAQIUABQAAAAIAAAAIVxTGgirCwYAAIMQAAALAAAAAAAAAAAAAACAAXEsAABhbmFseXNpcy5qc1BLAQIUABQA'
    b'AAAIAAAAIVx8caKFSSEAAPtuAAAGAAAAAAAAAAAAAACAAaUyAABhcHAuanNQSwECFAAUAAAACAAAACFcvbYAeJlkAAD4ZAAAFAAA'
    b'AAAAAAAAAAAAgAESVAAAYXNzZXRzL3Nlb3VsdGVjaC5wbmdQSwECFAAUAAAACAAAACFcOPOf2ZQJAADwHAAACAAAAAAAAAAAAAAA'
    b'gAHduAAAZmxvdy5jc3NQSwECFAAUAAAACAAAACFcb1OR72kOAABHIgAABwAAAAAAAAAAAAAAgAGXwgAAZmxvdy5qc1BLAQIUABQA'
    b'AAAIAAAAIVz0Gx+f9wsAAOsnAAAKAAAAAAAAAAAAAACAASXRAABpbmRleC5odG1sUEsBAhQAFAAAAAgAAAAhXF+HX7SZBAAAVgoA'
    b'AAwAAAAAAAAAAAAAAIABRN0AAGluZmVyZW5jZS5qc1BLAQIUABQAAAAIAAAAIVw2TjYg+wsAAKEpAAAIAAAAAAAAAAAAAACAAQfi'
    b'AABsaW5lLmNzc1BLAQIUABQAAAAIAAAAIVwxtJZAWAQAANgKAAAMAAAAAAAAAAAAAACAASjuAABwYWlyLW1hcC5jc3NQSwECFAAU'
    b'AAAACAAAACFc5JHObIYGAAAcEwAACwAAAAAAAAAAAAAAgAGq8gAAcGFpci1tYXAuanNQSwECFAAUAAAACAAAACFcWH0rC1cLAABu'
    b'LAAAEAAAAAAAAAAAAAAAgAFZ+QAAcHJlc2VudGF0aW9uLmNzc1BLAQIUABQAAAAIAAAAIVyDOj2MUQwAAGsiAAAPAAAAAAAAAAAA'
    b'AACAAd4EAQBwcmVzZW50YXRpb24uanNQSwECFAAUAAAACAAAACFcAOJRnNsgAAAAVwAADQAAAAAAAAAAAAAAgAFcEQEAcHJvZHVj'
    b'dGlvbi5qc1BLAQIUABQAAAAIAAAAIVxJPAIOJhYAAIRQAAAKAAAAAAAAAAAAAACAAWIyAQBzdHlsZXMuY3NzUEsFBgAAAAASABIA'
    b'FAQAALBIAQAAAA=='
)

if __name__ == "__main__":
    main()
