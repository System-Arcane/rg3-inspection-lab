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
                   pixel_order=None):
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
        changes = np.zeros((3, 4)) if region_effects is not None or defect_regions is not None else None
        with torch.inference_mode():
            for indexes in evaluation.split(BATCH):
                inputs = images[indexes].float().div_(255).sub_(mean).div_(std)
                original = classify(inputs).sigmoid()
                scores.append(original.numpy())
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
                        if defect_keys:
                            for key, score in zip(defect_keys, masked_scores[defective].tolist()):
                                defect_regions.setdefault(key, []).append(score)
        if region_effects is not None:
            region_effects.extend((changes / len(evaluation)).tolist())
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
                effects, masked_defects = [], {}
                scores = fit_scores(images, target, train, test, name, SEED, region_effects=effects,
                                    defect_regions=masked_defects)
                pred = (scores >= threshold).astype(int)
                runs.append({"split": split, "model": name, "ap": ap, "threshold": threshold,
                             "ids": table.index[test].tolist(), "truth": labels[test].tolist(),
                             "scores": scores.tolist(), "pred": pred.tolist(), "regionEffects": effects,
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
    b'UEsDBBQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAALm5vamVreWxsAwBQSwMEFAAAAAgAAAAhXNHwQ7G8JQAA7W0AABEAAABhbmFs'
    b'eXNpcy1jYXNlcy5qc619a3MbR3bo91TlP4wntcaMMYQIe/fDpQiwvF4rV5W1rZI2qbqFQrmGwICEjVcwQz0ul1WUDDu0SMWUV7Qh'
    b'mWSohFrJDpOFRUqislJS5Z+yHzmD/5BzTj+me2ZAy5tU7YqDme7Tp7vP+5xuW5ZtlMrG8l/+hWGYS75n+EG/WQvMs3/5F/iq1u34'
    b'gdFdCmrdtucbJeNKs1PvXilc/Ou3zrXgL//ya3fea/ln4x5tz/WX+tSjgm8NY/lj79qMea7ZajU7Cx/+ptn2TMdoYb8ZM3r6bfRw'
    b'YETr2yejAbxe6jQDeHu0Zq44au/33Ksfnu985NWCZrfz4QWAj4MocJ5shxurRnTjIHq6bURbW+HeAwnOeO+Ca64guKqCaGepPe/1'
    b'Ac2Od8U43wlahffpzbluv+0Glvlxd+pvLgKM5bZ7tdleap/ruzT6r5oLzcCfeWvFVoB5fs3teQAs8K4GuKyXYDE7Cxb+tAt9r9dy'
    b'a551pvL6bNnMVc8sOEZtEZtZy+br5oz5utvunTUdcxafWwE+lvFxAR9zZg4e/36pS+9z+P6v3vo/Z82VSm2xatt8vxpLHUIPNqDe'
    b'dDvWZbe15Pk221/DaDYM6zX2rtDyOgvBom30vWCp34GFaLXOsla8gd/tB5blOvNEIe7UvM2/8y1u1mGm77nBYqHR6nb7lgb3zJui'
    b'NYevff3Zm8Ycf1MBOFVjxrDin1PFal75aJ95k0CtaBP8+yW3EzSDa6yfIyhOTpUPy3az0PTPNYEKPNbahtHZxhcabJ/Z6zwHUkCK'
    b'AZzM6Ph+tLd1MvrSiL7+LNrZMDMQWeg369ai59a9vu8Y/e4Vn9NjEpXcbODOtzzD7TfdKWpRMnN5esjnzPJsgEDgT7+cy3N4hbbb'
    b'sxZLZei6aPi1bs8rmbVuy8QW+dzsmWCxnLMLH3WbHSuXs/NsOMPAL/0yfmYQ57v1a9AFcSOINa/V8glqv6xAhu8Imb5WpqtiAAkW'
    b'dh4/FfxWE8i4aBMsWjmCVYem9Is61jXMGEbJN4QX/MVlKecy1hZGqnsW8D5fUseALW/BbgMJBl4n8NNr7DPpYNRaru+XTFjqmut7'
    b'Uz23H5hG3Q2U37j8ABsWn32AtjSgvi2Lb8G8aFjEmX6J0fEFHy9GX2fDbt1rXeh3G82WZ/WXOo7RcdsxkXKx0Qn61zTZ+uHb77/9'
    b'6/936fylAvTxKxX4t9Bs95YCEFW//a1hNtvuAso9fO/3Ws2APdJoVbbG5m9Nu6ox7HLQc4wG/h/QCDorMCKNXKh1l2AyOrsuS2Qd'
    b'1gq6aN3hb3HGePONoHfGwn/zDfhfx17JXIag73kXgbe6HavtGFeAc8+5zVZiGXBIRApa+F4HpI++JJfeff/SBxd1EYTzhVasOZu+'
    b'vlpOvEI/vkA9kNAxNPzV79ZAx3T7IIiwJ737G+9a1aEZIa70GoSI5wfAMhq4ludeJg2IquU9YBUpERG/uo/d3nVri5bVrDvNWA3H'
    b'EIBqWl5d17rwyqJRHYlnt75UC/wKisqzAkDLA90GzaDztGMAtcMmwvNUETjJa+Bjw235nmx/ZREo1LBwWhXsV+WS2igbRTvGy4hB'
    b'YauzimggjCsfObWlwLnm+U6nW0VNKAEqbTkGTHf0gfrqlsXmWvmoOoWLXABJ3IEf9hn6BXq15eFPY7ZkwAAKLD5JAjlnwMAgtztd'
    b'2WBFPJDqY1tSWHR9C/vZNt+kgu8F9MZZZvNzEJ6z0O3W/ZlpZ96tz1SqTgNodgY3D3CqV5rVlXi52ewXYC49QoaALnCgcTNEAgEE'
    b'/aVgESDYrEsBBij0lvxFoIS4MdCyx78TIvk8/7SiK+Ka26k3QYAxa6tQKPDhmQq17GoB1hZ4wVpAElugwfjmvv46/MZpGaVSietK'
    b'K2ZP+Cx/odxZYIjYcnw5csJYWNZWXYJAeG5BUBCMOG0br8Efa15/KY0SvTHs71QRtrcol4g3m1fmNOWqEwSk4xnMATyawNQ8+wuw'
    b'+NMU/2JnLzGsaAMWN55vzOuCrho4Fv4VKM/i7DiC5snjERgS4Y1heHAU3rxjnIzuRjurRvh0cHI8Ch+8ME6+H0XPwWbd2x5/uRbt'
    b'DIzwu0fh7U3Z8Hffnxx/Hm2/CO9vG+HB0+jmk3B9LVzfLxjjrW0OByzetejrzWgAcO4enxytRjtHBrQJHxwrgE+eHISHg/HWkHp8'
    b'dRTuPYmhmdq0GTdLNlZmBxKw4bkwNy8WmPyFD3yqQem7Vwzi2jc0Xs6rfK51IOurJAZgxhgSgOmbsIfkF6BxZph5ZnBbassEb3Rh'
    b'x0gFlYxEY2aj5U1YtZcASrcHAWc7j+DyFs2aixdovHMES8fGB0RODl+Y+oh9UnOCFVH0XwIxQECQLtFkatZLZUWx/d35S+c/eF+T'
    b'4wUGxU4oKAAAcC0+hKBxXJoiIMfnx78CheLkCFMTnsKna+E/fQ4Tlaiw7nnzZLRtKsQcs78g3vDhWvRwNXz4ORAXAJBrimt3f3Ty'
    b'/ZGgSyDvtTUg2VVozgnRzMNQMDqSOBDe08H4qzWFeJFCZXug8n0gyGj4COjyNpHrqkCYSUDENRqupukVEVeZjwsXPgMF4/BbGFBh'
    b'RhhcssjgBWCMmIaHR4AREMbNk8M9gQub43hjM1x/NN76VsxATPCLAW+YgfHdVZooXyya8t1oa5iexiRxMXkHop1jvoCIuIYqiomv'
    b'tcXe2o0GexyNk+cbOEeGSXhreCr2yi6Gd0YInG/mFoBbG5J3pA4l/STNCux7C/CHYgXkgiSN94oZbQ+i716Cf4tTuncU3hrBc7Q1'
    b'CHeH+L5aUdxNhHDm53YVqXB/AChC97svoJkRXt/BbvwHCNHwMSzfMb4b4k6f9hq6VisI+mc/r2ZOAtb+cre1hM/Cok3YsWi3ttFw'
    b'13gXDD5432eGH9PHsd3XlxYB6si+MDBUrdwuBD0wxqZt1qLuNcDxuEgreqmG9udcQbUAkSGwi520KXue1z/V1xDORZ/bzWa71TNV'
    b'm1n3FwTcxebCote/0PdqTZ/JW8L4DRqw0EDc6YneteHF2TRe54rQ7c03eDv0K/hjngPhfzu6RQXQihw8QIDlQfCgf8XI8CaBnWbR'
    b'CqbjDIDEsP6E+HV/AOLI4JLz5PFLlAs7QO3AmqNV4HgSHp99CQQa3d9QGI0rbclRiGEvD+vRsYmlAPJtlAjhH46RB9/79QVkclPO'
    b'Ets4xjvvv88EYFu8I/4jbGJpBMhoItVMm75ighwgDBx98wmaDeM7L6NPV9EoGG89OvnjEAVf+IdVEh7fjcI73yI/0Iy3908OX4p5'
    b'jW8+jx5uYbfo64Pwnw4MZNvnQ2F6jP6TPqFY2M1AbCUmUOQFEYZKkCmjMSCHt/t995pVfNNGrmlZ0/HWg6o2LMFcRreBLGZnsgap'
    b'1EYL9LodO1094XMRKkCfyJ3BIjRf7LbqNscAuBDsbiNl6rfdq8KDgUcLVD1rn6BM96qtLz+Q02e/Q0tP6mNsBHwer8Vc/MiohZmC'
    b'5kzyPVIRUId7lelwVPd8h0A6R1//m2XmNZFLCBaA8b2rHzQIN+hik00I5Pz7g2h3UyevcHQnXN3QlQifBf2fbTvQB2AIxE4q/A8v'
    b'Tkab460jBhNU0u5m9PiIKHf9EepXgBvdeIHq7xWoJEm6Nw6ihwMyj9cfnRwOQC9CJyN6uhV9toGDxqSJKO3c0uyMwxfALJxKETvg'
    b'OcDu5Mm/ISveQERuk619fQegAx0DALIPxjsHwKkAHrmcr9bNB9Hge1qENPaZQaA4/NH0f+n5QUJpBH232fmlW58gmruXvf7lpneF'
    b'nLUplKzwT6Oj+iCkckTcw9ZdMPaNh0vQkq51OqZqHqVUmkbGAmMpKZOi62R0XaGG6JPPVZly9GlCLoajb8dfPeA0hsJ07wClEXNR'
    b'xB7TNiFs3NK9LRU8+TbK/jDCoqfNvTRJkaR9vIbphfHXQkop7If6BRfT1rgK30qZ+3B3PLyTJWMnrkhMqeN/fBEd0phM3PKZcNIF'
    b'VwxNR7R39m/jaxxuNIq+uS6w55hG32yGh8eAmaAUsP12+SLSgARVMWfD54Po5jMS8zt70cPbjHJVAc43YOfJeHdNOoP70Td7ryq/'
    b'U2RVD2Kq0mJ+nII0i4hFzYSxpILpN1S7PsEvcXCsz3uzKCZQfrcfuJ2aFzvncToqWOwib7ExY90PLl24ux3e2h9/cRDuwWz3xzeP'
    b'aTnJGZAmu1R1QLvR+o7u8HA7HZwXoE6mklMSyIzHBIdMEAlXnzTWyehLlCdSE6+Cn0n0v/FoPDhiDHUXtiP2PVJkyKaZt2hpQA+2'
    b'AvftC+VpclxPHq9Gv9+JpR8QD9D1P5IIGx2Dn4OUQjisKo41ARKesu55cccynpcpnBzAkAU3fgKLRbv3AQfnR2wmxRZCZcNMMmKZ'
    b'TyZTqiCB2qLbafrtFBVMpAG2r0ZxelogeesFuWEbjnHpvQ9+8y7RwMON8Hd7Qm+ijkozKkOXxM6NYXRXlSQCCUYUyL6c8t78OfZC'
    b'cccXdEBy4R4w9taGLhTYlunDZTnJiqZR+IZ+NzsL55rBXKHfrb29VHMwN4eBLmHIs5bxy4vUTOHRZJqNgJKrkpGA40DoMzWcUoYr'
    b'GwU14Cwpm+8e2DiMDX54dvJkE3QAo2vj7b99h2sEiy9FIeiea1716tabaBj96bMvYY3icbSvNq37H/dJSBN0lN/hfQpKkNlwHbYA'
    b'zexX0P5J2yVG3eISD9mRywwk3ZtDkLoUP2C7CWOCP40uudhlLoRWBQUIl1tnRgNsIPoiUAfSxHHGn6yGN7YViQZz4d6/oNqhrhJI'
    b'Ae39yGTtCe5xG0Mw71EqxmKRwYtLnYS1Q55lSX4VOSxuvCgf+Bs9GEvFBqXlejCjBUrAZW3MZLCy6YAHO4PsZTpg98ygMWmuTAih'
    b'lyqC8sCkT2WfyEUW7nu/VOY+Migt+stcczELsOm5MeZkw+SBv9Nh2qxvlSKH0LRUTuUULcXwmzPHn95i8zbMGcUuAVHNFq4SJ8Js'
    b'W4nbl8rz4EdPufCPrqfngWZLWugbmjjGlW5ff69kA3govogteWWCQiO9brMTWDyhyxPyCeUeNCnvpYDkC9SG+QNQWB3WMaHo3Vbr'
    b'7ZbbRyGPIAoe2M3XsNNrqH5wf14jlZLodmUR86+is2YeaHrzXFEELFF7oudPoTMwnqJ98qNBUkT3vgXNjb4UMzilXbs3AEfoFLUF'
    b'7fehLWdKEDvCFmA6ESUETwr8aAxANTZoHZB42px0pFFGK0gWF26xzZPzpmEmlwfTwL5YUgGqQJls0eeHZ0hhFrVgu18uzpmGdXL4'
    b'JPzirg2kqECVyfp683J5th6UZb599gz8mq3Xy7N+0O92FuALDU6ZdvbGmPXbsFPlc0WD1xtIWf4WlRWwz2rZQm7W77lqSQDst1nG'
    b'OMj2HmKey8ML6grNyoBDHf8B3HJZloTb8a8AewP2LQUkEbWP9ROMvE0Qmig6UW7eG4FcpjwN7N8tEEi03umG4Y1/JynPWxGH0ZTq'
    b'LYkKjzF2r/gK74lNqbBdcZhpZZzRjS+HGU/itTCv8HVRWcOqzv7e5WbdA6u6xIoxTJZlNx3zFyI2cYucDVDHFLhloS+V9EVgCNyL'
    b'm5u8B60LxqNHILznTCkhqZqmYoolEGkLFPLrTwBzjUcwdKsG7eLv7HXc/1zRrDpUmyMx5Ep1aKjz4HiDWqHMjlJR0yvHglVMYVXG'
    b'W0ANHd8H/8uIHg/D3x+Ej1l4DJxAlAYyWRCtbYOfRral1Lwymkhpgt2D8XAQbT9SHejRMBpe594ASqCBEDhcWz/cP3n8Iub+2TO9'
    b'ck7fQyxAYyp5slBVa0wohpoyD7PMuUm2oZ3w9ZrBRVh9XhrHUCGitZaJYAnICuigSvxTHZobpgqVOtnjplvAPIPUtwSNL3gdrw+Q'
    b'/r8weTm+IsU2xyuRTL0h0ruwDo3xXdhzJFnhpm1r5I/GGFAl7DtRxu4wzodlckCS2iRg4WCAxYvjJ4xgZAlGw/ij6vCJOCl4zNfU'
    b'MUWdAwQc7WxQJBg9VGUGFOh7OggfAM2SyErwx8UP3sFB0ZYukpobraKZee8YhF94f4fzJI4hiF9bh5hLpgu/IBY5OMKI3PZAjro2'
    b'RKrflfEkbUHQ4IVeSccsTnzDU3T3WM8/qssXh5wonCX7iVXaY56XzA3GonqCGiZG1EUIgaI46fMBBUlp5B+eCXkpVcH4+sHJ4w3S'
    b'CMDl3x7FbghNZWcYrR/I7JsW7Uq4hkdkk3x1ROL3q305ryOy8kH2bOKyoVuLYSiSe+SBgMT56gGNtZ8RDGIyhkIAiboxph0doTVm'
    b'xENeZx2lTkzzHzDQ2XJ7PWB7YeJSCYzvGF6/3+0nHIkea5NVZaWkBypYQYjSv4ppgg/msYKY5FbT8zl4WzFBlZ7LrIhmBfshAC1x'
    b'pFbTMkMzIR1tmwoVm52ldKVUz232S7yzzK2dTQAX06OKJewBEOU7rFnCdw5H0gk6M9NO0IN/GvjUgKcVFaTsucB72rgwVVlXJO0c'
    b'3YHFOgbZNVVU1CuVexXaGspd9sCiyPd41q1HqTs0PaQDpPkbvN+UKwBguc48QgBXpGdPWS4+u/gMn+KJuBwNcEWm5uNn7C4/FZVP'
    b'xaotYoIral07OVjvc+N2uQ96sdsGD3L9Eerp3QFwmekY/jU/8NpAtDVwNw8H48+e4EvQTUGzAdYu+FjHT8Z373CPUpa/oxZhw2OS'
    b'iW9036sv1TzLCrqB23IuwxrQU/6yM22f0Sqkk/XcIgFgJRig4babrabOAM7/roussAPYCMgJlYm+sTPRw62mfDzU9KU/23fVEhSv'
    b'iWVgpX3omNhyaVhxH5oVlWrSs+F0XUr51ARDNubNCu5SrRRPD6wKbGvj6zgrKUZd4KParLKPg7CzPAqiQ7/EBRPwpG/FpJkoL3I7'
    b'H3v1EmVFsXaybYkBHYvZToJVq0BdiRWfv3aJBV5oPLK/WKyhLPlb4eqCrJ2VsYjk8oEjzmESMBKlYEsC9bNnekuwGkU71RtX8xW7'
    b'u2hRphzIZW3CTqPoQDsH+58rzhAYGJZ+g/XHXiAgQdgryfAH6znl8gd95aks4gJITeS19Apacq15MAv5SCMGhaCRvTCh3alPWmlp'
    b'DiJjTgKD/Ho6GDFRfSrg5gZNt6XnGjmv8m/vgN7qd1sMnKj1UCp5KIRAeF1zqLoixd7eVbfdg20psVaFHyUxMxaqqQgEB1YSQKUk'
    b'ZVvnEiC3Vy7N86c5d2Y+BoLV0Cw54sTFYCUuuaOn8L9tUxMofJwJKVUtLlJaRmqZMcdffH7ybO9k9CUIUzp8AxJs/3a0dZdeYTYs'
    b'KYtbzY7n9qHZYG883Brf2zh5tiqlLh+F13mVWISFBUMqGdhhGVS4sQouqJkyNSiLI5bu1GyZwVeplMggxd8pJqYUs/G0hnQp/szM'
    b'krTpTXWoGT38puTlGEjmktzbDvcozyls1iPui4WbQ2GqZxXbqQuUXJ7JSZFEwwk5kRh2GxhpUcp2YXTqQOavXWDFnwDmPWyPlszy'
    b'ii0LxSpODcV5De2pGthT5Wk7NVDNXVpYDEpsPCYU4n6NDjDYNFgG7abvg/7IbhX0qFXCCkXuRmuODUCxAQKiMUQyB4nVubxyjfXD'
    b'sDE7OPQLLDuJvrkTJwh5i2JVZgTR/WOxzmj3Puwe5QbNvDqeISvjCJvT4PMWGI7uJOFjOc7hvlpPzesNPtmJbowADNLYyeETeiez'
    b'wcJn3RYu086LyRlzEsEJy14sajKeAqQ4OW1GX6AFy5eVpwvFxB5w7hWRAkyKmXnooGW7HCOVOeOZMa0Z1QZ8sqbH8Ni8DXBSwz0W'
    b'svzqEZbsquVvmdNeYccZllOSRpVlZIWhJsDylITM0SqAMgvPeMkaq1XjJT3j29voPLMyH1l/wqqV0Lcd/Wdm1JxEz2k1HSht9gfk'
    b'91N5R3YFDMu1ZSXsE1QgFqHRK4vHoKd/yMcffpTx1PpgtdwFZ7TzAmuacQJm3soGr+bblRY682EbSpvySu0jvUyM5ThYoaMasiWJ'
    b'/ZxFOFnAe2vA0yqvTErZVQ+nTVydaxDPNVGQoLRQqhriAgUhh+IaBdmjoyzUpPX7aVULmdkybnAl7K2flE7h1hgaEhlJFWbEGJRb'
    b'4S2ZLazmWNTECs+2ZCZYcnndTiS0XznNQmYhd8n8EvN7qIgTfdxGqdz4iRZlOqn5d1J3lyifUqYDsj/Fsoyj6yUdoKVhn0JQmJQ6'
    b'nN5iN+i+KqDXToNUW+z6Xuc8j+aXjP9lE7WCM9asz/Q8/i96tOL4C70pyHOPavk7LIn8qBbBx295MXzSh1l04T2NEmOTBi6/qbDl'
    b'S1FnL8ZDcBRCAF1rx5GYeNQl33vH9b1SbranULtfg6VDc9GUjJYMt1P4/9YjSuJu7p0835iLeU91Q4Se5br5Ap21ONzDgr5cnvAm'
    b'zpVBZSuX1zY7n+NugE0ai0olEdiNA0xAC3GYy9OdBCjp6C8KwpwQWnwc+JZLyj4h+kT/Bu8fZPRXNEbudMkHPdhuM6HE8gxq2k98'
    b'5yjRKCKNx8PZq9AoJglqptVAUcBa28pXS+PmWNrekIIxUQAgcwA5h4kosEOBk/AyARk8+nFAat5XAuIiT9ZSOHRiV+aD85wWtUnx'
    b'ewNKlZwAVigUuO/BQ7dKZMnJMWxyOv82ijzXm8OoI4j3qUYx54gJ8EwpqAiW9MUvg2ODka+oj+QZX13z4wmpF1j3SrXWiQRYTk+A'
    b'iQsV+CK0mcyvNFh+GyaFMcgGFqI0uIZiFTKdUrmj6Cq7amegFx4ORKb3XJEKLdgyvEq+93rmTMPBfnYSeMgztuGjF9HeKh9Ip355'
    b'uAusWqrySi8nFmhRTyX5hYmxaLAffvcpWZxU9EU8r0oTMPi+HTlGeipDLiZwBEIUcNs6CtefKy24F5GQRY/C3c1Tk80Y1kvQD7xK'
    b'ERD6HZKCWPZMKaQJR3dO/usOZdu2BvHhOj17mDiEtvs/ICQMHDJKAif+zyMlnv/ENH4mPcE33J9JudF0ZnhrCJuXzoam0qCMhuPi'
    b'+rhAmRMNrucnqeydbjF0OiUtzJjTopWJ1vyMaUk94goQpHlGhg6LbYjDqlS+htVt4mhr4mwrWWDpsGry9FqJhqGIJw/di9h1RvQz'
    b'GS+uxLKPPVaRAFQMKSdRVtwrjlwpOR1C4WqpfJW/gTH1lIEctD9XoCTPHJ5MCkAQe3VQ0mdAX/XZh5ncn1bv5GTHFdvB/BlvY9Ez'
    b'ZtXkeiXOpgfXemAfJxiOXiLLqZuoKtZttOeQeBnnpZuuioSxmqxHMyCDxyo5jSdyyVVlMT9kn2S1Dv3O8dKcNLYxmrpBgCxwVx6w'
    b'4+DgZYLjtMkK6YriDG+HAomRKCcisLvJ0yoaUiSJ1NomVqbHyhB2N8N/2WAnMA7Az0ah/u2RGI/FiZSv2olBoACq9WcimCFMAVRx'
    b'ZoUfscWzHSgMtv8YI5rBzZjcxbKPUpy0kLxpLbMEBTASZv2o6IY/V2UdmZbL0BhGOawB5Pu3vZ7XRyvEsn9i0ZnMb/CWvTmrOD39'
    b'RpsOfsqXYIULCVwEv/pnJjooLLLALmRKF68lLwDAeuQmcihnEVqSKUo4I4eIXeaxnaGgJqmaEoYmkOLhMZICFcskQ0Qopb/+B2pF'
    b'Z4ZOYRaN5YS1lkvWu7HfuYmso/WgMjJ4da4ILCVoIJ4Bp1txvgotAIwDZc0lPsmSYCm0ZlYVmRB+9w8GmeRMNlAlCbKmdmiWHU0X'
    b'pl/4h/9SDhjx4pMHstoVddZoVSkHEugnLSKK3iYr8fRDZPyEE008XZqTmRTjZWpJTYRJ/Az1EfMJdeavC91+c6HZcVuJgrRkM+Cd'
    b'Njht9VNr08Cr6Xm/YSelOAn3oGVrquVe6y4FSBqSdvkJM6zsQTN0fR/mrTUQoc8jKWHJ8OAWBxHFF4PoG3ZzyObmq8j6HFYa7Qq6'
    b'QgsI7Tl5sjga7CpxW/xadZSlTvLX1+pJOTYPwurOCF1gQJpuYDgchHsPBIvqBIoWuhhdBmJPnh0DsVNV2O1N8mP5GbwNSTdr2/xw'
    b'avjlPuKsRzNZI1qzQcL15EWYoEjWt5WKOgCTRXiiQm58/egnlsWlq8lSxigLt6rbgWvARwxv3VFL1h+/jO6NUGSB38xonUdOuOE1'
    b'maKTnxQqFjET5n8rvgqpMqRGXdayDab1oF1lJ4iP6SYcWYDGknmJhUjcLpgqO4vlfl4yUL5RzIOdnyfjKPuiMhlAfpcDAm0pDqM4'
    b'rASAnupNmLx77Xx9JXmypbvUr3lZN5c5LMTkZ2bdxeUvuh/Obqo5jwe2qcJH3Kop1DQbTF68Q0YptWbx0Y+9a2CWtvGvnVHL8EtA'
    b'XykbEpOjKBqV5vIQWgX+yqmLkFlSz7IqOgw1Bh28Kyvo0Y1Z9NzAZ/3ADaCEN+SkDvo4yTNB8e/k3W1ZDokynYkXXGDJm2adWsvs'
    b'F1lC7NGBaZBpPu1gLAv+0PxnplfieSu4p+5yS/kt7E4CeVfSRSUg6VA4ki6oUj/zdeYrzz/LfSMXTb0sTF1WPticYUnIc4YZ9OiU'
    b'WAMPfs/onxrsU9BJ1V2w5QCYjHaVu4nOxloBd54tK1U6LSO9iHWU2POTPv6MTtW0Ax9JUlYvQcL73pT6RUyYsZmlizDFdmLoVviX'
    b'giao/OvHtjWdTveX2m2XrmUUcBYkHLU1b8dcOaWUUvkCQ+VLPFktlj0LBCEjW8qVi5uK8syEgRC4dFPGckbBHlW+0g69WukrwaK9'
    b'TIob60PH+Ei/3E1eDzzve/3LdGArLtsCj44SKqIGEzZTaJhklWzaZ17uzAigXKM4/EbbGX6xrfhsx/Uyclm0NBK76I1j5oPrIVQU'
    b'f9HoyREYdamNe8nGnaykAA5x0Q28UnKMMzS4AKw1EZDP8EE1gFc89+NfsfeluO+sGIeXQpeUZnPI1zPIyLofyGMkk6uqWVE174Rl'
    b'UoH7sedeca+VTBMRD4AAS7LIm25K4YWMqXLOvwb0SiIYg1XA/BHvDMWDyfG3XvytkxA4rFTj0mK3H8A/QSleeL/b9mKqklEXE+2F'
    b'wffgL5t0/FJSHC/Jti6TPL4MTcWgnCKVlJIhp43aOV7WmDBBmCZQo0Io9eJqcqIybqAm40caeXThFotoxpX413f4gVw2E7S81/fR'
    b'Tg0PX2RfsJWsVfgfIcIu1JA1Asb4syfQQj9SaMcjvup4YF7H91MwT5BMva1BdO+Ocj4GDd5/vq5eQpFxI6GikepAxn5JXgCd2Nbp'
    b'qiMEF7sD74dnZn5S46LSuKhUBzPCn0wMAgt2AZt6Wx2xQfoMvjwphnVwA4prQ0dZnSAP7vOygZg/8olCCx7YzdghdYMU/BJ1EJNG'
    b'CsS1U7K6IZ5JEqlXr2VIVP3EwiXrThYR4qDYR/hgjy0o3bHELonFAJEQghgNcuIwA8bYJnWJRSh2yrwaQVMZvMZ60lH2s+JAs7gJ'
    b'KqgtqgfHK2YcmZBVZg93x7t4miCW/+LEt5Bosb6PwwrpY2B0pv90YK9NhpYMOGVBa3ReEbWMWeLVVo8mgkoixkAlagfcJhi+FLvk'
    b'C8usjworgBH2IdYrygXXP2n3WibfAuvKN6xacNp5y+ZuANitsSegFrlQcQtdAY5Xg/MKVrC+8X5w+Vu6hFQ8kM+xg8XapZxx8Yu4'
    b'CR3Wisxx80+rdzgDV9OhXK/+buIQLnsbn7eVQUCKfmFq7z5enaiGyI6MrLZ6qDI+hUjxBaV6QK8j40KIV9luwzy5GcMc/x156P38'
    b'r+jmT+W4KgiYwd74kx2KkSjoaTfnEP6nnKUTZyR51pCd1nVMEfxbGyo/hmsYmLG4gnoL8LNxa7TcgMnCpYzw8ASllhVQI1NZKIv1'
    b'tpOige06EbNyYIP7E45hCW/zMpGzTirOZe5SMDrmv+YuM3eCXs4Q1SifmAOhfKtmecm/wev2BSFRLEQ5Zx0nXMSJbnFu8J8/DR8M'
    b'4xSSnhBKH+DWljexpKZ6HJXJbmwihRN/VXXiBZTHWgXZZqSy4sxO8uT2cBDtHiiEl5Sqevw73l9e3KucOL1N1A1rS4/rrCZdS9SI'
    b'NLq0pvAyl9PSNpoyIe+GKCbhq4n/BgsXVuTYkeDLEIWqS65Jw0KhEHt4DJDvfAQA/EJHNW+kuQTSlzCKrSTw4/LwujObHmQuJ8oI'
    b'rVwemrBiHbyH+vi+Le9lmMnlNFsyA076v7vByNnOlJActTb+FxnkJQXKO5SSz47Df3lOuXpx1xbSPGq+DTWRt74a/n6k1BRpN3Mp'
    b'GYz1g3B3My0wc3lh4ID4R5mIRiTK/CzZJUnwdCmmGtqGUq2X+R+7URpUnZiWJPMo6/BqDsNQgajzlHxPKuX5WvT8mET3f6yy0LfY'
    b'QZbqoeA6j8CDkcAuf8Tj1PKiX7KMlYixrGdht6B/GV+bHF9W/MMzIQMw7v3sUbT1ktyK716KRN4DCi4rh1J4d1bIP4kXZThYHDfC'
    b'/wSJL/5zGPp/3EWtXwB/ARsSY2HwNV1I0Kz7JYXgk/Xg6oWoomZBMD51wEsAWIqYEck0sTXTA0zipwJZ4ugUwk7Wtjbrs/Pwj35Y'
    b'ypgwdMrOEbXNZO/wA0q8kazq58pMdVelcBGNJjlulDOe1DrhuTkSGWFfznEdhCdJ2W0g1XSoSM6VyQ3aYCZDhSR9NWYFX2Y8PMYl'
    b'4IqOWU0pBj6TyWea8mMjiOtK+Akp1RplOS7GysJzEtYWXTDCkp6P/5VfcJ24jAUZ7+Vt7USUKueUy0wobfs9OOsjcsz36N6R8P7O'
    b'hNIDzYeqLfXxInYhj32vRZUvU/L2GKaMlWtYuEdCMppulxBtiKUpzfXDM6XGTjl/RkqYV6t8l3W7DC/+YkmiROpIN7DzHPE87yKv'
    b'L1Bsp7yqXfJSRlQwgO5gnB3YtN9cWAySOoYboyBJlU4N7NSgTlewHhiNI1UPyU4iYWUo+SMsvaDYrzgf7qQyWBggXbHpWoT/BlBL'
    b'AwQUAAAACAAAACFc9X8+EwIfAACpUgAAEwAAAGFuYWx5c2lzLWV4cGxhaW4uanOtXP9vG9eR//2A+x9etkiWDNeU5aToVRYluG5y'
    b'Z1ydGHHQw4EghBW5tNhQJI+7sqO6KmiLNhRbvkixadOxpNBXOZZT9UpbskIjagv0T2l/4y7/h5uZ997ue0vSyR3uF5m779u8eTPz'
    b'Zj4z60QiyTIz7Oo//gNjxpLrMNerl/KecRpf5KsV12OOm7drDsuwy3Z5ycHeF6FP5VKCnpPpulMr23knMZF9a3rGMHMTlyyWX8B+'
    b'CZoWJn7LmDLeshdrpw3LmMbfZQ9/zuDPS/jTNEz4+R9LVXpv4vsfvfPT0waOX0lm8wu5JFCET8WlSt4rVSvMLZcKTsIreWXHQko9'
    b'p+K5SSaWrDveUr3CzGnX4d0LtmefKNknaFjGMFM0MmUaM9ML78yEj9MT9CTnwxdihhmTeLISI8Oz58tOomzPO2Uko7y0WHEtVq9e'
    b'GUEL9WV2HcigAUgG/SAyvAXHLsA/dVqfJkov2rVEPjMDQxeYm6/WgHJoMrAHkuYtzJjJ9K+qpUrCNJMpvhxj2FKfwWY+43y1sAxD'
    b'kCiaMZHl9KbT6bxTLru5JC1Rn1GWgc64jCCPLxUuAKKB42iyyzS2AK2XqV9BI4mTEn9DBMG/yI8xfF10bHep7iziKSRcp+JW6x8t'
    b'VayiYwMznZC3XESviteuVatXC0t5z10Beb1SqhSqV9If/fM7cxff++Dihx+dVsdwFkM3OTZdhP7nKgXn00QxM1NMf+IsZzIZ0YpP'
    b'SW38pXp1qebC+Gw2Z2VzOYvNL/+SawirOFfYeeCNHBHSny4VYJ1q/T07v5BIlApWCVh/VbKVT1y3r8AUciPZUiGX5bTmTsuOpSJL'
    b'vPHB0uK8U0+X3PdLlZLnJGBcMimE7bQ+pdBcxodgz7RXfb/0qVNIvJNMxjp79SUQg4xCNL3JlqL1+d6z9D6Xri25C8IY6BQKhqQX'
    b'bFe0JyWT0q7j8XeW4F80Vna5JLsktZVKsueKfiDugl13CnggINdijhwcatmDLSeyFpxuKe+QsIufaeeyU19O0G4yM/RPuuxULnkL'
    b'yaQkJg088GC4bdl5oHPems/jDPP57GROdD5hKw/sN79h0HhSbTypNton5nW6q0BE2a4hx2kHYFDh5J1Ewl1atDSy4UVKPEYLWifl'
    b'dMLOXOWnY/HZLDH9ykgtm7frdaf8sbNYc+ok5wkxmHmO652tLlW8mKrRgaDY847pYtn2EknBJduaBzKVHaIY8BGSA9PslBRSVlkq'
    b'lzVWLJbw/M7b3gLMW63W9bETp3TGLTqFkl2RF5Ps9eYpNiveZGG+HJuSJODjiclcSmlMTpzSjcKSVy0WI03hS4TK8m4S7Bf7a/es'
    b'qY2aL1XIEPDR0CPYPhy02qYVvThc6x8cmzmymNz2zySucit8qVotTJ205m34uxJqo2SvtBX0bJEeqCYD2llCVfJqkQ9NElVZsQ9q'
    b'm+G7Sea4Os2asKQ5ZeL6Zi6VimsVnh3OAWe76OAvkPpSJY3dU/gDRoN9PJkcf5zZcvWKtVC6tJDL4ERaG4gbWiR4T57C5MmTb4tJ'
    b'JxLxZZLJ8AQm4QDe1Lnv1Z0Kig0uhL3fhlVpOMga/sRX1IbvJN9mmQmH5L9YY8HtrcGDdvBgI2hu+bfuMf/mF8F2gwXtPf/zJuu/'
    b'3O93m8F2m/lHa/5Xn/lPOjCO+df/O2i1g1sv/dtr/u3dtCnnnRo7L5+w322EK3zzJ96qTx3sNoOn0Nq6pa+g27qlxUW7vgy7pt2D'
    b'hPE5cF4zRaeGkhYemrjGoW2YuSmz392CZTf5SHxHrxLgMcAh4QDokwzvcIvhLR60G+OIQz+DH61CRTYkwwopwFVMS13TtMIlc7qy'
    b'O5fBb6vknQz3+8wYO5vBWtt/vM2C+5uDL9boiJ7+JzDQv96eNa3IMarN8HNhQWcLOsKWQ0MX8WHQOvRvv2J+t+t/dSgOzn9yzILe'
    b'46DTGrS2YJhmc2go9djdDFoP+90voIdUfv8xnPD1tr92GDEsFK9eF6imY39wE6UEDigk6IS2Bj8nkqTOVvCwN7i/Fs03PVFT3DPu'
    b'k5oa/UKS/YMmSOYuTMFgjv5ho/+iEVzfZ/0XXTRQVtbUupuWKXsTY6NnLm/wHAqvmbPI7U2p3FZEu8H63WtSobjgqyQgmwYPW8F2'
    b'DxksxRn07lUz2NoLdm7orCNut/f9r/f9Z4dhd64+9w/9u8gp0CPS6Nu7/pMe6x+8hNNjweNu//khSAxIyE5w1GX+vS6uzeUCjj5o'
    b'HYMEPFM5G79hhfpZUihHX67gwsFN7Z537AqGS+hByrsUbSs8p13Prnvuv5W8hYTxM7qL55TLeM6IjKvBT5MMx1obdwYM8G+8QmsD'
    b'e+wfHKgsAkZElkswDCWHRqLS9HtrgzYwo7UWbB3T9u8f+0/XQE5ZsNNmg+0NmB/tEHT2b3XgNuOc3INjixYyTo/fzvlquTB2M3x5'
    b'3Ix/+y9BC2RyZy0ikIh+wM/o1XHQeqAojiQ82hNX5MHmFggC3/gBvY/O+eAweLAPknEnRja3LAUIcOulGh4Zmq3waj27nC87cx+X'
    b'Fp0pQy4CkglKSPRd3w+OtugfuOyv0cogQsHOJogQilywvT66tcP81nr/1Tpx93nP/7qLTXhWygEePQueNvFs4UD81c9Qc/y7z4Er'
    b'+/5X+3gO/QN+tnwkTA8iGxxswCig8AvliELjdxacZ9jj3IWqW8LNwq5oFTZ4BPy/tTu4tu8/gRlbO6CdYLH2YgdyfxOZiat1NoPO'
    b'NSE3krm/O6buW83gVVsjgKY4asmDOHomOMCCuz1six39Q2DKYcPv7BHLdhQbF+3kX6o1kCpVuKaMQbs3uMNpeLTh/26dbgauMrib'
    b'u7tgFeAdGFyQmCa92+v5+2OURxEvmg2NR7/3mSJU4/gQCVlI7vulchkMgBSl8ToYUkm6dqc7XjzCU0FF/ZrO37+972+jyqI9FCfL'
    b'B6I5l61rkuWj+Hre/nTuXOVXHO+Yu1hznIKkF63NEL1AabDzBHS04z857L9YB4Y3YAPMb/6O26ktaYFu3gEilA1I/QcSnzeDL7vE'
    b'aer0Wr0NKT0DQY19yZn7mZ3/ZO4CBO8uCUEoxXT6QgdJdYmKcCfBbgOuFSmIfvcRrj/4/LP+tx0UmqDVGmJ2ZG77Bx0WNHe+z8Zo'
    b'XL14peTlF+Y+BLIVckdxQai2cAxh1lZLvCMJabZJQtaQcNrTyy1/Hb3Flt95MsqAMP/atn8dtgWi3nlJQ6jvD6P9bNlerM2dLVfd'
    b'0BKS3SOahT1rC50KDxVl8fcDrtWvleLmLpwC8z9/CPOE9HBJ3tng9zeYUAilmiOkVkQr+s2s2vIs3Eg5jLgN/5s9/06P9HrYjjef'
    b'k1BHiv1y3z8KZSPo9uC8sT93/nTbql77ExPsbHWxBjE3q1bKy3C5LNbKjudYzHZPCDSrQL5xmn1QZaXF2pIHL3jUloc4Nl93MCay'
    b'2aINspLW0TB8BTbkgl2qJ+pLlVhQLsGiUaBXWjbG0C9OHYyoC1iKkEEBSSWuwg877y3Z5am6ggBZNdgEvcEf+KJuX5lSsaoVBToR'
    b'2AvsOTMDf9KIO3HIJYZdJWPQGgQHbkaSqE3zBs7DCZNjoA+rAV/EoxIRF5wi2DIMiUfOpUyVZKMiagoiMaBGepQu3OHBt8SGNzIZ'
    b'vhI9JQmMLlWWnNNRfxWhkp2RGxKdukxcvwzxNM0KTcDbpPD8T+vrvoGbRbnm083gY5r/ThIjMldxEosvI2CglXCSFaE4mt6E/BuC'
    b'YWEvC+Xljxx3qey5ifnl8/giJn7UCYXvw3m8PNJOxauXnLA30np1JRkiaTmLZedzlHew0+Vq3i47QnMS80kVfXiDTywDoLj7PWUY'
    b'VhgXwsOKJkQUawJNNAeuRT/SED7mncRJ691kyvBvNJmRklCP0vxj6ydJaA8e3dNdxWLd5mzJsATQ61nMq3ogPjg9/WKzDN+nDDYB'
    b'M/NXU8z4WyM2URS/iy1yWJ4eLJbnzHktYTC9pCaRT3s1C/+k8uliJSkCdYP99VtmJEeF5iMWFWvyzABfM2mNW0FtKGJDERu8sUE7'
    b'YpsUthvB6nZwvQv0YyA6uHEHb+xbPcYtNBusb4CNja4fHsjqg0T8zgNWEIBs1GxYBg8Ewc63/Nsv4RC0aBXaeRgL/t2u1s5fGzmR'
    b'udFC2H73IXozcWKjmDF0MZpiAxTAfrHLVLqp+9NNuMe1wJ2BaPAophm8aEM0S964BCDuPgenU7j56kIcLoCwFm/Yre+iG0nHAaQC'
    b'Zo1TJ0+dPDE5aeTYW2+x4bd4fiPeeiDomQw7GdmfWQ6haMROTqI4BjvoJ4PfQjTxqP/pOoYRGozFvWvqCxzBvmI4x23ALVcD0Q0I'
    b'K+Ck/wQeCvlf1w+FV4C+WreBlzQ5Bg9uxqAQxOHM5JiwfQr2wPJl23UzBmYE4eJ1MEI3ZqZdr16tXJrRBO61IjU9IYb8vdEwU2IB'
    b'zHEBEZFxGo0PFEGHqnU3cXWxWnDKVpTkKi2Cb4s/CiW3VraXz3EU/3LJubISM73FUh3+okbDFGlwKsDG2rBi9iTIcsVedDI8fZug'
    b'jhyAS1psCW5dvQXf6Mo7Jo+Ai43JzeFE+hxeFKJhpo1WigEF5gjcw0yCpI3NTejZNHk5TA3jz86nNl77YWYFmKInEJBpHwCTMOwv'
    b'eOCQv+jiMV9vg7cMpqVenDL8nS3/zu7g832/s8b1HxoWy7Up4/wvLhgr2YgYmk1fgG7qjO69hQN0Tv3aqVfPyuyDknpbgGhhoVom'
    b'qF334GxM12fUgbNMt2+kTqvXwByRm7+5IYFlxOJ6XYiCwP3tDFa3DeAe0jor/IhoJrCxElzjIYmwhhJMC51iAsXbg9UGaDxOZ8Rw'
    b'mbbABsiEA48PMM5laLkgbkE6QYe31/Vb0qnXgQsgbHTjRhuNQHwDscOvtwVt708S/sOj0sG1rtgkefUHexBTxOyQjAtgOzSNDA/I'
    b'vhFuoNqeYwoItDUQelatmxGlARLfx08KQoL1OxQpN4+R/lPvSgTaSCleXcrA14LJyH/NoBKzjaSSm38t60EcVjmKrLH+/qEFLDn2'
    b'jxqxM33VDG59i/AfogoE10JMhOAMMeXm3eBVZ0RwpntNPIX+XqiNQi+VXIyWLZEyZqZER9Bbyl2gjUqZ/JLY5Oi97DGZi7KsBJQj'
    b'kCQYrfWa1HpxGVwT20fufsEGlDUQtxMoDV7bCHwqsSEPee9TRD0yB8Q0uaQ7L+JqE+GD4AE5DBRjxjVNXYmIuPUEj0qV7X2CW+7v'
    b'ARHB4/VxmZjQMY+58fy2mF++wAM3uIy4W68NtivuFaeeMacLZeW2rIFr6blwVRZKl+GPNwNXdPAl0HjQADGYnoA304VCeJOaKbyE'
    b'MGn6reJBmanQ9FKFjewbuV1uDSPicNUrC8tYjZJQ75NZ9XZJS496Kg67h5dOMqULIpWi4DozQHUB/8COVBrCHbZ3QeQRCQy2e0BE'
    b'ZIhmTXPKRCcIjAQvbRnaPplpZZNjdqaYulFkwd/yDHKN/Hax19hdhwVLYTIcgkkt7T7Ls+qLEBek02neBgT/rXHXTPEW+1OtRagb'
    b'CjNPUgkLHUv12RXwVHhQITLWFFTwaSiozZZmDd0LnzJ0r9sazqWZFt+PmCgeV9CybhRVCIPBzSjqmIDPrreD9t6QfhlaPjAuqeFJ'
    b'6YZQoNShSRElMLo5EVlU4SpFooT2SJiCkBZ5kYZ3Z/DwnqLHqYQwWrNgHNtrZG0JHn6NWSSz/v9oGQetvf533LQ/UKw7yDwX9uGc'
    b'oxELVNpMmAdxw3GWMv/FPbiSDCtrcDuHgZlkdpgPoCmw5eVWcPMraAFhJbjzLvw2EHkSshcL18CHg7ngukOgl3DVEKAU1vfmOt1Y'
    b'N24HT3sUjHy9L/IxcN31X27oEdqweT6UnBECRlTDyUft0j/gOeg77XDp9hpwiLDzmEOi5RklpPWeTHobaqYNWxQ0Srtk3cwwACib'
    b'YnVexZJTLrgZrJbCerWLjpfIhsbSMtSsBZyCnhuQGLaRS/KaFiyWm9Eq6dQiOrS+8TIzDLQzWXJzCK6iXxyz4lMSRpcVQUoYCeFr'
    b'8PuTSSuC72ZFJ2Xrvzx38dyHH4TYZ5aPyqXrZGKTU6bMZ0duE3ZBAG9WpLTNqBMDHnF2EWWwM1lJx1HNbLjzEtYPflhMFIEvSold'
    b'Mhfffr5adjP6nDIeE1Ea6HYCFFS+pACN6jDCmTQRkabwxWfg1oJcKUg6yB/5MZFSSkNpWBTPc5shUfHIPsg3wnbFvVRT81IjTpoS'
    b'Wwcz33ssDej2MSglqBbmTwSEgnUGAl0h4IQ8olVV+YQ2c8QDRw737z4i239/E4hGh5pI46vBBv7gf/MsppHYG+sNGuNwk8iaDam+'
    b'simhzGjFIlulFDQgGqXDWlhvC8cer5MQlRLgc+71CNwQROOFRrYCkZ6vo7SJlvLhIYF/554P3jumz8LXwf0e0GWpgApEhTtozzeD'
    b'L5/BSUQlEmTTNmmxAD3SOKgiM4nrDQoieAZJFq/Ai6N7BMccysBzuBAjrO0YES5otm9Fr+2yS5X37VI5IwGQdBGeTnAHNo9VMm7a'
    b'q+nPxcrpoTk+Rig2moSQ2ROjgAR9qIy+41qmh9l4BjzSxLRyF+6Ea/4G99y7z4Lb27rDMWg9hK0roGHQ7DF//wicK5kHxmqhDpXL'
    b'KNAiDROqSAjji7Xg3jOskKCMJAhj73Hs5kLCeGTL4VKt3kyEslycKGHKaX5d0Kxvu4FTqFtGaXq6brEBuAtfUqJfCCvm1tY4R0S1'
    b'DaKk7VGFbjEIU3W26XZXA3UzFR1uVIPVaWIYKzSWc1Tisu2oWEgORukKx6LCoqXs/lnddafldxuiHgAr/2iXkrPvT2LR1qm3w8km'
    b'EgpR4VulhvEdTfW5bYzACMrpwolys6k5XgzUHPSy2X/xjCyzOKhG/FyapHy8MAi4H9zuKJElxuwHG+LwccJ4LSMdwJT+PQFI7aNm'
    b'cPMOWj+tqnHQboJZJfMRnblKDZV+wap7x0GnIY4ddmex/rc94QdSRYEqmby+IrLXh3ggMdFU5UCWIxx0IjOp2RSuzejfuyOw0jAn'
    b'9E5SXsXZ2F1sFcE1KXv2mQtKLXAsKIkmVNIdYAHv74qbk4ST55Ol7VUr3rrP/Bct3VTABTs2mI1hDKLITaA6GFh820NzjeZkc4PX'
    b'LBxL0xE8OEQJ5tzzrx0jlC8wCUXYQoEUlRGhHiTOXEhSAYt2RgKNeNoUWAAe2NjgatzVKy9ezrCD8KDjJMDaG+DHUzSXFd3hwh1F'
    b'qdI1Z5EM6JJ95kLUg5RJUcZDmYpRTjC6TmNnyesoojIKPVMAB7wVrG4LGEHFUMPSg8HNl3gkeEA7+wIRE/ZLiEmsOFFwmiopvrmB'
    b'c/7rmfMX2N8b66JMg4obMPw5cw5LMbAYrdmFwOfvjTt0ett0QR9dYxd+/j77yW8nT1ps8qe/PXUKa5PRjMgdjrmrBVCETjXIvExb'
    b'gJN9CYKE94roy8svBCxWc+xPMirWQOOggXzmDD2F/jN21le5suBQEgFOG0NHA8n/8hA2hW5XqwmOjZHLKp8O0EwToKVYfr/bBCMN'
    b'Ix8ew86wJIZ8tWOlBBusPl6oT3vY0kZd+r5GmiaXpXXefFcH/r1SGUIxviUOiBAWInAt+tYMP/5KlFJY0I7l4hAIBw/+gDCZmbqs'
    b'GJmUaTDXW8b+J06U8Ks0t+QtT8FYZBGbZenJVPqffvz25Ql6noJnHDOjznIqgrqUL7FixgvOTrFbIBh/JGc00gS85bc3SToJThax'
    b'gwj4Qd6w3qjJJk8Fr3q6I0Nj4CV4K1jc1ukpViayEHTA6jds0lTw2wCHCcDUP2pijRdcBnhbHm2hMwqaMHh4j1ALbgPAdgJD1EvX'
    b'1MvWgu9647wOwv4UkI6O09C+3OMbFsfG04SCKEGRZjjX0AniJBr0sSHMR3AhYnvAxNXPOIe3o0r22JZDY8yPgUyTQIFFaZ8kRq2w'
    b'4gYInL9Ba09mASInDDx+PD6sVwUv4XH3hxU/c1w4rH2eEqCkfNZA2tnwNRaBoE8R3ZIpjuKl1Cg2NeRxp0gyRydQQXQLVMoqOw+n'
    b'UqtLngtt5wpuPHOaX6rXnYqXUUMHi1U9kELxznVwAbu+fKZwuQTzLVus4nzqZahPGsv0Y3XEZO8yYmIqlhA/ixVLFjXJxkrUWItN'
    b'48E0TiGDa2FsE81nMbts1xdd3lSMmsIpEDiCLeeri44CGL0h58TsP59i5qSCIIkRGZOnuxQ3C33Doy4VkEqnWdme/CAhdDWCdoM8'
    b'DYlB8rVSAv+U2TQsC0BH9sueZgoksrzCnLLrEOGS7jHUxsiMaJTjIr8e19t5HAjfE6wnJ23WHEMruRhR8g/d5FUdAo28XNGPEjUj'
    b'Q5ooth3e2vT3be0mhQE7Gyy+INo6Ad7b867YUPg1TxOdOR6ohGwJ+8rFkxqDKDLYfe2B8EV+OM0SmF9rR59QkWMBZwHG+Nkh4Ur/'
    b'ix2NI26InEg1RFGdi3lGvMk1IQ8jPikG1FUsSYEkcWdELKk6RSabUiK6oUVk0C4wqxFJXIV33Xv9v9wjjcPk6taw4hUrIYwfFwm1'
    b'12j1HMFA1fgIc5mRgHBkPmPfrPL3hMzEPm4WFY2ikFR0pE+AS4UkGqDh74qTo7AXuh3OLjj5TyToIoATHjTSsbx4gAHW9a0wWTAe'
    b'Z1EhTMKwZFYB0b0wrSBSrzEYZSinIdJXan4IfZwQbZRYHN7pQ9TyVLqC6xCUQ/HYjXU1/nq1hk6TrA6n5DQSe/H8hx+/R97V03X/'
    b'biecqvFDPwwzojwZEa5wFcTvPgQa+pb1PI2euoul9nJWNlKErDE0tyEv5LRb+rVzQhEjS/mdI0gVazDihJB2ispWNyeXyqF/SzA2'
    b'kEGM0D5tC2FKoWXigyeN2RFTb7WxWB3B0IOeLJR5fKgXwQjOcw76f0TdsoRUkIN52Ai6Xf0ztuC/boB7KC8JkgN5VbwutvLA5SxH'
    b'2L5iVMiyk7HgUf0heHn+Rqf/an2We+aRZy1sopqFHiUW8QpH8mDJZqnwJriO+DGdKL/M6hU4KnbYwX4S1ZCJQa2YLnqtQUYxKTJD'
    b'uFKgifhddeSDTOB1T/IgMseqBZxQDbqZs0ZMKy6cOjiABfoMWbh3dv2S433k5O0ypmLeRGUOVq8RHnEEqwjvbMT6wjkbWjwmrUKu'
    b'OG5LnMVrI+Qffln0JYf5OHQbefVRx/D2iteh4mUafekkLSGVXSpoW/waG+XukwCmImM80hGXuPovSoslz03E/3eOsHhRTU6e+eDM'
    b'L/794rmL/6eaE840lM/WVv+gOVR3EcuR4K91CU7zvAiV79wj3fHvbJGJfbQePF5XPhsF3ipw4g8sUhlWokbsq5PoS2JMIlE2DYuN'
    b'UJ0PwzPmtVsiclNKuHDs02tBZxOO+HhUnmYocG/Ql4HN52GI3qa6ZHgx2L6HUrbdtIaKm4lqSuqIImaZoECW33oVPG1FKQkUoe0R'
    b'X+j8sOIa9GSa+NXVs8H9J0Pn+LfNDoeY92WJOO//+nKaYHVN1l5DYIwbluzG+5ND1pIdAhIIXX1uztQQmOMm6rFL2h6jwRrc7CCe'
    b'96d7FGMQPP491IlP1NsSABys7w2aFBYJhrYOOTzOG+SdE3N2OD7359fxm1cNxUHqOqhj6FKpvKUZEbD+DmEFzuhBS9woo0pmONhM'
    b'xqbbUiuh5eeHmIgVucKDxzAbN2ykDOd+zksPuyTih0reEmGSFtXWB50N8s6eNoKbd+SXrvKjeQUFFaZUJKblWZNHdVdiuUrJjW4t'
    b'BVLFCz905CM1atPyBqMMMgKzsH1t79xx4VVAUbJRhhS8wBQZozpOvNxRy3FyJ1/9oo/nWLfGayR9Lfx6bQemDKXE9ExE2+/sgukB'
    b'O7m6hjEDOJ6RLuGRdXnJqoSWyMfiq9FhhU6xYCz0u/36r+tHs1nkM5SlycEg9VT5rV1ueoKTC6b8HwTC4IreIwyAn2V8Hs8liVht'
    b'KK/VVqqrotQW3tv8vxHQPSUS9JYqo6DPSptmoRAaCbM18uI/VHN2HL6IndRIlE7co0te1ankqwW4TCWkq5sqnsoIlV1YvdcoO+ez'
    b'ynk47v7zbszSEoNI9UAkcB8hB+RBcfMn7S6WdxD8+KqNES1CkrsIkyJ94jsaK25m8VoSyh5FMlSWEByJ/KKUOx9M7KMNPL3Pm4iq'
    b'Sgv7/QLIz1PTbDJ34hbhE9PKcZyX10cTFH1tn9/ipCS4y1X5vbjEXiMBGSWFI3Kq/KoSAq3kUylZHEqjjFpC2xdjIV0/cbSv371G'
    b'/0XHQUeT3fE8Epf3CFbFb2BpeuXueE4lunaE0IfcGELXMIDG0GxfRE2EM+omNNQTDi2JG0w1oVz0XrT9r+QByjqN0ArHStrvHwqP'
    b'X7jhERoEHlln0G6JT7viOsmmbbZQd4oZY8Hzau7UxMSVK3ATEPRRxP+VqFq/NOGBlqJ77U5cciqImJcuOxOK6v7IWyjVC3OiRnPO'
    b'rlQX7fLyHEfvwO82GI9SMsbcfNmufGKA017OGJVqtYbzsUoVKHAgGqqD19FpYfgSJgHJ1FBIQ57cKn4bIo0c1TVNT9gzPwj/Fy5F'
    b'SiFcg+sjn/+9T2tlu1TJXBVfPll63GAN4fk4z0qS/hu9/wFQSwMEFAAAAAgAAAAhXGJ8X702BgAAoRMAAAwAAABhbmFseXNpcy5j'
    b'c3OlWNuOozgQfR9p/gEpGinZCVkg5Gak1f7Hah8MNonVBiPb6XS2Nf++ZUPABtLTo3lJgymX63LqVLkXlSCUh7jG/K6YCt6/fgmC'
    b'MGQ4lFdO0SIptvkuyvrV4o5rtDhFhFI8rOIqpxItyl1+Oh2G5VcmONVoURzzU5nY9UJwIdErlkuQqF9WsPjj65cNCJesJqw+B5dk'
    b'7b429o2+MkLrggaXrX1vBKu1ch4DQoL3Csszq1E00vh+E5KEuaT4Bb1Q2oSY80y8UllycQtvEjcI1/fbhUrq74RwEKYaju/oLBnJ'
    b'ziAZR80bSC0aKci10GEhQFQzUatQcaERrRp9X/tq0AWrpVnQ94aCqVRjxtU/oqH1v+vAfOCsYnr0ZRUsHmkZnzLYVYvaGP1ccgML'
    b'Wgqu+vCkzVsQBZMgmexUrA5vjOgLirJGKKsHScqxZq80azAxoqjguGqW8b55W8eb/ettncDjKnCWk00Cy9sElm3Wc0gAACSGk5Xg'
    b'jAQdAFqUrbL2eygxYVeFjs1bluPi5SzFtSZoERVxmkRZi7SioLVG/X6DRxdEuNBCgq+zwi0eV51sF/N5UYvoh2SFWT2GAvyEGpIN'
    b'saEQdH6taoUgfhV+W8bHyAQh+bYKupVoHZdyZQHkhqkPEubsXIcMFCqkNJZ6UhTBewmJDBX7jz5UHGwCdiYBqVHCWU3DC2Xni0bx'
    b'Js3AVw1RVQ0uTNrCTZTuaJVZPbdWbA+13ZbkgpJyVxaZpm+6rYkccwwl11mCa3WjEkDkQKTbSfZ0W0bZxL6dtc84GR+n9u12neau'
    b'gD8TX0kbivUyWXthbeMaPQCYdJG1QfHP+Csg7NXzYeb7dyvTQZLTUj/HbVcRrdTPjydQuB4BPnC3coK3OabjJEXROLed3pZPxg4g'
    b'jhUQ04VxMnukC22HPR/OaNGgrSU5X0ABjRii6LJexuUe8OIbtt05nsSb6Dh25RBN9VbAx71aKPwTOWW3CxSDhS4FjjN4bPWAFwzD'
    b'3/paUckKpHF+5Viad+Uj1TyqQlJaW3pryc86dwJ+cZ09GL5p021en2bbydEJctQdN5zhB8inqE74drkPQM+5KF4yxzBAzKOmih1U'
    b'1X6c9p1H9YYjh6YHnH4Y9udHqOfUE2/wmdpOtCiwon1L7ZuNPwmsZ7e6nDRuVp7WuQ442uB8hxTr5YzM6oNGZ2zybQD0q2sF8bhP'
    b'ts3YPYbESKrX1BJFyWyr11CsfYhPBSHExTtUzU8Kd58VV6lgt4U/lfOHIgS/L4Zt59niya6LmWmG+izLJ3KlKK4KmqFiOafBu7hq'
    b'YyRKprh/sFMnEoqyVDDQDezQz2V2fPhNBjc9MUhM9x9mho8r0smg4V2vquPUKhobChihhZlr5tqAM2a6/dZ0suwJcY+bbmdSLrQW'
    b'FdpPIzUaaK/cfxcDFRYJSUjpAsy49KSL9gr++D46ofneeFg/TG2aM8LrbYbZgco7rtl7E2S/i7PvnHlHzbiP5/mxnTsILYTEduqE'
    b'yY9K42v7pX/9AIOjBmUIsCzGQtAwDOjbvMdR9O1B/bCL40bB9NI9TMh3nInPNqTh7IsfZk36OaPDy4D0RZJu0/TYem/HQ2QykUGJ'
    b'a1Zg3q1BlPu5HFBqWkBg/k6Soy8UE/jtw4N3hsC8weMw6ta741RNLsjdqhkJ9mNkAnE/PNlGBmyfyJHuJxlsRwHXpmPfaDXj9JfG'
    b'xPRBMmbGXqfmktISjeHpKa134D440WuPhCkE2MK5kchzjpdxnK5P+3V82K8f11lQA3emO5wyzEjbx0zd5suQBpU2ymgXRUEMGf8z'
    b'6XitErUw5P53RQnDy4GfjmlsbliWZH+tbf7OZcXbJcVNIXzVIoCPWasjfHaf+fFpQ6fXqy4d6td0PK4n1ujWOpS0LoDlKP5z+3l9'
    b'/YDgKosHZUl3XVOUl/1tzUkbfuvTFnlpax2dz4aJqgnn0fKaZ2nPxZZ2gvjgiAwN2ElJ3PLunEn7xDepn9fcm9jHFnb/AQkm947p'
    b'xSnyb0jRp8Zst4l/HI3tXCA6gne4OpkVm+Fil0hTh0i98018+jwNIW4kLalUoaTkWlACtWzbWC3C9os5ZPXu6nnHNavaZgcEQ4E/'
    b'gk18VAE1czRMXD9A+dcv/wNQSwMEFAAAAAgAAAAhXJcCAxTLCgAARBsAAAsAAABhbmFseXNpcy5qc6VZe2/b1hX/f8C+ww2BVuSk'
    b'0Hn95dgO0ixdg6XJYHcDBkMYaPHaYkuJGknZ8RIDbqIEzgt5wE6UVM6UzW7jIuhU20lkzNm+j3j1HXbOfVAkLTctBhgWdXle9zx/'
    b'90rXDTI+Qa7++leEaPWAkiD0nVKoncaFklcNQhLUXCcMyDi56ltV26uMatHdV2ylxV402HpTK5BgMQhpxQqd0qjW22n0b73BxdCH'
    b'lVmH2qMa677pP1vVlpJCaSl04AnETuMqIdNauFijAbBqrPFjdGeTre8S9rzDVpr9tWbvx050vUmi6z+w9WUS3e/A234D/jdJ/84e'
    b'MJDobYM11jl7u8G2d0n0/avofpcIYb2dfaBYif5+m7BWu99cI9HObq/b0YoFpd51KrBPFCA4uey1FuyItR+SqPNAiiK9Tos12rCy'
    b'xdZWCGu32N0WsvWbDfbitdIrqIACVbPmRv9Wm6132fvV6P4qYXc3+k+bB22YtUqh5wsn/HOfPQfK5tf9J5tAuQyOEFY0N1jnFTy2'
    b'2I11wr55CGJJb3sZFAjntfs31sFwwl52+mtbuA3Wfcnaa73OY7Slf+8hfCG9d/vg1NgEtKAIAcLP2XqVRwdiValZPp3iGaAHtBp4'
    b'/mS9WiBOxZqj8GSIzFFRnfM8+6xr+ZVJK6QY2wUHMmbBnPzdyb9Mnb80dXnS9OvVwJx13JD6uo+p55uhXw/LJp2n/qKuLxYcnpFH'
    b'Fsm1a/Cy5lN72ikahtBDiFmxaooTXyphek1y1sjHH5MjUiyymi6tzoVlMhLrkiyLQpEiME4n9zJbd93f0lDkKWwlvTfJoow6E2dd'
    b'/+Z9dmejf6cr3U+0/CFOEBLyGiQKYRuPICdaPCd4lrL1Bk+kRw8Je/ESc15FcxkkDrWFS2LNZXbnTXR3Jbq7YRIokmjtHqTiMnux'
    b'qYqHPXnUf7yCadTbfg/hZ61X0YMGSNWPHzv2m88t8E/FqeqmaabVGIYZep86V6itHzfy2kcpVZryxOjhnvhFm2RPb7GnKwkFqeC4'
    b'TpXn1+WZLyFAJq1C16KQoTxRDZ4i+vRXdLFQtSq0OGhxAwnh+KG5WbVVfjmVWh0ShYyPj5M4++NVSDPfrHg2dTMEYo2/5hbx12CN'
    b'SjBlw3zShj9dmLpw+dJBGwYKVNH9bPm1shd6n4FHxqt0gUzRUJ83HTsuP92xZcnMx8WCUucHRZcRGNIrIZcXDpcTpuSEsZyMGJgV'
    b'pTIFKVKcEuTYvH6V1WbZCmDNUPWZkWJhZqIpqS4w61pz0hp85L0gPNALMqJsOgtphLJS/eETz3OpVT2EqeRBx4KIjA8MDpy/UegF'
    b'cn95DVqOls+8xgKBsvxXl323jG2bvW2RY1C5Wizep2Hdr5LcWOhPjEHfCkpejY5rvregTeTymNH5QS8WGQAJAPE/kyO6aP9GbjSX'
    b'M/K5sZGwDDJs4IudLbtFDozL5eXOOaUtKYVjJYEuQi2YjkpyI0WvHKEWR8DunNzNkop9vCk5+YlthdZRxzoauI4Nu5ONAaYpNCfe'
    b'GDqrvf/sg4c6MLS0ibHyyYmhNP9dxe7V6zzDriGood9Bs2uy5uve3r0zYyPAmssr7+bGahNAhiNxD2RtN6NvX0fbaxwgSMTwj5vR'
    b'ZjPaBOU7bRiVCD922gUY/10+9O+us9Z+9LKVNOR6M1ppgxVfwx+ghmfQuAQb6T+4Dfb0nyR62dhILWVQaM24FENNLfQpj/oEe7uK'
    b'qSEUyjjCamOfNVoqb0YQSIAVsp8OqFRvH1CIrh9T9HbeRA+eJeRkUlIQYiTxSdg149mLYDfvveaXHswITROZwN/AJ99H2tW5fGqQ'
    b'QlalNgYua5BMXKH5r+9Hb9GUPba3lXDa2IjMHplfSxm8gn3Tqc6J1k/QbPhWgPIOLce9aM1Qt1jA6g1hYMTQ5UBmllwrCMY1yE0p'
    b'j8BjLg8y8zmNWD58c1GWS+2ZRU4XOqFLY5KJMduZT0ipWE5VS7mlfII49jDOXF4ajW4tn8hKsqrBAvU1XnN8E6ZYQWqgnBD/k5rE'
    b'1gNRbXQeSq1agmobmBrUKxXLx7gmvITy1IuMCUpG0gi1ljBDqP1gwCpW8BW1/4Ad8rwUIoY4BM2BB2vxgp3BmDgg08gyPTmTyHIw'
    b'HfmT6kXOLNGPcHIBOiW1aG6TdA4smyp5PkIelR1aGn/wnj7cjJrv2XXokSl6IfqCncAsEIBARyOmjxWHqTahv4e6bhVm+DDThcpp'
    b'q2hW65UZgB9nzpBjxlG1PpNeR/Bsma5Xslx6TqB4fcYwMkZhUVIYugQNKcCo5Y6AocIHNz5g74ct0iuXZ3EUF7kzj6fE4NQebFBg'
    b'FzHJsy5WCnUfdQ0gPdh6OH/gVehw9hQfeDEZXdzL8NDBGMUocNn8KFGvDoGHjiDJ7j8DAQIeKkl6MIbTjl3McLjeAoWPcZLE2UKM'
    b'Aa0Jmgq8E99jvYInq3uGzgKV1C2BFp5DxCjQOM7gPV/L4qZZDmmVKRNCQlgGlWXPtT8g46fBia/QKRwV/lirUf+cFVA9DUSIzvc+'
    b'63qer+OOR04ZeThR5PpPbiPgwKWPTuGK0gmNjD3dTSAOsfc0aMFd/X8I5Ppr9l1Dzh4+/TvL0bcdeVaXCGQozetoa1chEDXEmvKc'
    b'jbcYAFOi5dVDsAg0XtXpMMPyOX5g53oQWZxEr5yC7SPgkDADD/fR9gp7+pA/sr0uW92SqCNmbXLk8a7NbtyWcCW6/0PqSEX6j1rR'
    b'nVVELURdeezGx8Pv30s2eXrsdTgQ2r4H22my9UdSM7/deNMCzKQ2/OLmL4I5MfAQJgwQivT+3mCJffMw2ulKPVnC6PFG6s1Q7ILF'
    b'/7OhC55LB35JH1QHB1i8ogLMrTAiHFvBbZAPPEgDrybZCqT3rgseYuv3eMokMZw4JfMkwhj3m11Es+oEv9eONrsY4uglTz8M9vOt'
    b'FLgkA8dBgmB8hTQOcDsdwIVoT3/tVe/fkGcvOHzFqyV8TCHUD81un0J/8vWrQ66FEtO7QBQ6WMoOcs/DRmh7pXoFUcQcDc+7FB8/'
    b'wVrQeB8ByGO5i4ETaOnhDbwwKfxAsZwrO+4AKRAuHBpolfqfffH5RVCTy+AYCe2CJDAjMYBU15MwVQqJGY/dLDDxuDPv0AXdMH6K'
    b'9XiK9fwV8IdTjZkv8tvGtAhhIyJDteuj4Crb4fKgTXmhdgDiDVF8AhRfFcBwVNMKyv/wvGQoiBZ3x9SVl7h9xJmC7vtrHSb3FHUp'
    b'ruqaiV6T95NpIAFQBu9xM2fSwsErk0L2kqSQudQoyuK8lgq31Gpiww5oaMZOIUfkxUci8DwrPxUcijOhd2iSDmbr4aq4orTXDnrp'
    b'rOvqmgS/mmHClDpvlco6XuAAxICxCMMSRcGT0qDCw5GV+nJaTq3hNad2V7J8+4NbSxedSqw0dD176ezFP09dmEpFVV48xSwcYE9P'
    b'HwxqNu6ZGCdiWkwDR7T2oAKNr2uFODOE1EMTJS3U8uf4bxVDvZLMuVSPUlU5GtuiVuBdPQwgKoAxE2/F2hc+lDTU3qRVnaPZ/C8u'
    b'pQyTh6WU41VTkFmno/FxaUFwh5WgPAMaqe6WPg5+QEJ8hBsuI07IuMdkG2BcFPGZjRtO8kO2diitEj70CJjJqEQ25w/9USL+TUJV'
    b'TtLws4O8vyqKaDCYfg8nsVEyjUBcttDBBbK4O8YWUyCaOtppPLRLhm7wH0z+B1BLAwQUAAAACAAAACFcTu4vBoUgAACNawAABgAA'
    b'AGFwcC5qc6U8XW8c13XvBfofriZOPBvtriS7yAMZWpBlqREiS4LoJiiIRTPcneWONDuznZmlxDIEFJcxFMtBbNeM6VZSJcBNnMJA'
    b'FVuOZdR5af5JHrnL/9Dzcb9nlpQTPYg7c88999xzzz1f99wJw5ZYeUVs/+3fCBFMy1iUVZH0q2AZX/TzrKzEC2JFJAOEGuT96TjO'
    b'qu5GXF1IY/z56talQZgMWhZ8GWdlXkCnW0k2yG91r//9y/+0euHK6tXrFtBmUiZ55gL96NLqpatXLKBkPJlWcVEC2PY4jrIlERz+'
    b'6hcHXz46ePJ+0BbjeJDQy/nH7833PuKXVRHH8OrgsyfzR3uzN/dnnz6Ft2mSxVGBoLuPDvf3Dv/9nYMv7wQ7NtWTNKlopCICisYA'
    b'O7v3yfzu/fnD3fmD/fkfPpj/4T5gKrfKKh5HVdLHUT7fPXzrC9NWFdAwTOIBjvTsi8OPPpBt9khVfLt6PR/EKY02qOrUFkMc/eH9'
    b'2S8/PvzVp7NHd+dvf3z49jOccjqBptcvX3MwJuNoIzYoDVBb9DNk0PkrV1wSkiqNCRaJQbb+/Jc8hpj99yezX+JQhBTn8eDp7H+e'
    b'zX97xzRFWZRulUnJlB98/rU43Hs6330gGY2d3vwUpi3m9+7PP3ziDD2OUcBobHwpRNTvT4uov7WkXgiRRWNC8mjv8KO92a92Ae8g'
    b'LvtFMqlAaKhld/7ZU0R/+OG+mD+6f/j+XQFSIOa/fg9+IkWzP9yd/ecv5g92xey3Dw8fviNmX+3O738yf/jz2b27s3sfd4O2Gq6Y'
    b'pjhcyF0ErsS9L8RJiUw+t8SfvhRqXBrQIOhHaX+aRhVgCberCQhhtgP/5VWU0u5aqyaArsrku7b4SfgCwO3AS/ib7RBu+IWNOz/p'
    b'MdodiX5SxH3aLI0Mmj2508QgXipYOsWH+1/PHsN67N+dP3t8uHff4dm9j+FJM2z/eE65jALaF7Ju/2Nk3RGcGk52FIuAO8imIfz4'
    b'CbMHMRtGIajPHOBNlKYNnHn46eE+zqIuOvZsbTYsYNnzSs/xPFHPx/Mkq/EkW8STrM6T4Zk6Py6eEbC/53/8YP7rpw27SYrR/KM7'
    b'QnMOJWH++AnoMNa5Zu5i9t67AhTC4Xv3D57cgb3/ycH/gtS89T7stvnd/dnjB+LM/MN3BTQefPXO/D/emf/2vUVse0n86UNR513D'
    b'a0+ovhFDbaa+JL4r8CX/JYFTHKZRDZutRyl/dZ7jH1u99cF4JAMY29ZwKKFrUmkB99nkVsU07rWVDqymEQPZ4ommIL+FwPCnCx2q'
    b'kerBenvNVtyKG7jF3Z6l6iV1+pqt1Bd32+z5syuj8SS1p8ZkmEl38YU3KauVXynFFpWlOwW9wC4tJ5w5EDdtnGnqk5lPq34+ji9H'
    b'62wRjY9xMYW/TrM9uwoQmrltJvEtkFCcEVpeMK/wNImLYV6Mo6wfk40kBwXesy+CPgD6EfCCvQjZMUWIdBK4yxCAcUYTHZXxxSRl'
    b'PMwh+fYS+BHZNE356SqTLV8xJl4Q3VvSym9N7yK6pX4CmRW6J8MoLWNoiTdjXCN6rMlyPs2q8tWt61N01LL4lvhxHN18PZqE7O6l'
    b'cYVLhBxe6zGN181jNh2vs++GPd1eyoG4sJkMYmAlAAXocmL7cJr1UTGJmD3MsIo2AHkK0nIFlFlbbEbpNG6pVWJS4xRQaPe0X8Sw'
    b'khdMfx4ZGD8UocbUgl5d/QT99W8LmgYTJ1aIfdQDeXw+zypADX2ofVkZo2paIN30vONMZn1aVXkWpihzbfa/2iLPzqdJ/yYsGMy1'
    b'D+vSNCvFhoBRwPIGgcSgpoVUbU2IixLINJRxda4Clwsa4jCIiiTqEBHoq+FfmzWKDGe+DQjAJSnLeBBYhJsBo8HgwiYQfDkBRzmL'
    b'izDo4yQDPd3Wc7ArJ9tUhsisfP2G5gvgL+JJGvXj86MkHRRxFna73avrN4CKLgxaJHEZYofuGAQuXEsGbTKBPVK5KIhXCXOYkShB'
    b'4NJqNQw/SGAbRzK0EduK1EC6CwHYgVUYK9sIpZRjRISwre4kGqxWUVGFL8NCnQ5ayx7qsggtjBwrdYtpVnaHoKXCgpRvl7SIWFlZ'
    b'YaUkn7/zHWiSOsdqVG+omdSN1UjPNSo2HSo4GPtGVPjDkEqrDTNJJjFGBA1TJgTl2pozhbY9UNueQa97I0+yMPhp0OrVRhnlVc4r'
    b'tXj3JOONQEket0+iaoQ7mCc/KfLBtF+VIDI9no21h4o+ACJ8t8S1LX+cVCPYC7AJqvKU6nkqaImzBHUyOLu5svm9zkunX/remZdO'
    b'nwnEEr23NkmKysMVs5MYa+2DO/W7+e7vxfyjZwdPwR1Thtra0oO4nw9A+HC/R+VW1g+eY0exMg9hjTWbSBsaHd8dRdzeUojsRhRw'
    b'bHRY2KcQEqLN0+hk8Z+M/lT4Z0fRBf3Je+mC7bwQ9UdhKD0BkXD6QfTX+A1wEIeB5YgHa0kPHoNqgvwLhhnwd6nWOuTWClp7J0+C'
    b'aBgKDfElEw9mxFM+/QZOcYT6I1Ts3OlmvOWJ1hps+xhi/bxAXzrLx0nGD/Ft0o2ApgeskbHuGiDodbVXGlpL0SbeJIOym8bZRjWy'
    b'tfEJC7Nekm0yODDhP9/5AD2kCEgmhiv05NIbMlCqxJ/feh/8vF2IcNBfPw0yBWHAfPe+OPh8d/7mk8O9RwL8djH/8K35218oT33H'
    b'WWkaCG25mrg4Zc/cgWWbuYJ8Iw0RDGEHnGUU3Sq/mNyOB+HLtJhnTp8GN5xaWrrpDO2Fb3tSzTOXUz56viukoQl+p2GBpxP0HK9F'
    b'SVGG3sLirkQNDV4GqoYi9FVGApJnuTSbtHZka9DUsDST1Ul6LXsxK2uRwbyuSFTdMvmXWPz0p4RwFaSU4Fr8GsHsfi1RjdAlvlAU'
    b'OZhVN/tx6TVx8MWnoDkogr338ew3OlTVMs/OWdVEsw4YeaI3hKZQWrZlBYCzgWb2EJD0ivc27kekeFM+3ugdRS9Fl79+D6IPcfDs'
    b'CYSMSPb8wdfzr/YP9/YxMJnvvW1JoxlfiQPSTiMtiStkhENDCKxfab2W6gJXVb/d5Lc3CBaAq27Zz0GIAA7A4MWmenGjp7bCjuUr'
    b'nDolUJMJAhJJCXONgZ4oyVAzg8J5scQ4pJMPO8M8HYhz17riHAcDxFkxnmLIMYqgdwRxFPnbo7youg3BJMkqiqbtLoDwowhWuHyW'
    b'BWdSwY5jTBBuUqtlySv+zQ4StYYyCVjpnN9mW0SgzYFzEcbGm/CnBfv9pR3lLcnNkk/OXQOqcFRyGJAsYOq0H4OCb6+TYEWI45UV'
    b'sY5/z8JUl8Q6IzEuETmRl7KkSqKU05ghBl96b2LIgDReR21MNMIv20kHYNY0KrAIWr5EE89XmObQZayRLTmIFH5y9Y3cy3FVo+0j'
    b'7IDNLWOPFgKwCbEwMBnWqjXRwECui0iLWnPPFGa5ti2XrO3nQN1qmmeNyoUESMz++DJIdbxUAyzfLNtQEqWL0IGQnqeGoOdldySY'
    b'gbC4YkB8nwjEAH+RsbeMwQvoLxJxQaurzJkzjWUNSBTWwGy6EYg43SFCarD2DACW+b0A1kidN5VRnpfxeTUhx665c1x27Z+1jdK8'
    b'T/YUfeEq7+fs3wejqpqUSwGq+iMglupbblqk0lT+w/XLBvuoiIdG3AAI3LOo6I+uRUU0LslX09xvO0w/rhcvRdtageN6cMLEiZSO'
    b'Iww3ddsJelSPEUS8ebGlItRVhAnVS+rRhtAd8DbuD074CLary/JlEd3y3qjcjvea8zrwkjI5ujuld/Rb5U9lg7i4BqSHTbFvPJ4k'
    b'4LVG6fW874QLvKiDeAjKumS1r7x61gqv5nkaR1lLuiuO57SR5wOnj3SFOgqh6/jyGCBxJ7Cj9n5pxq5bmt2MFWK21+zZ0G/l3ITb'
    b'8pERLxkywNqDUVML2IU9WqHpEmy71hklEBnxr8YAci14/bQARzboLVvmagItFBXx32iKsdJpCQFhEGw3AEvoJfz5vpyK4l1tM4Er'
    b'FZcj9CRWJCjQzlQtu5Dg12wm+bR8A4fGTLd6cRFfDCcaHFyYc6JKgH8bRT6dCIiTMWFX5eDyjUDFiQRfTHL0ssGnifpFXrKfw/Ab'
    b'yWZcilGUDkW/QAGkeQHCsquGGORmHry4hnZeDHASJxC3GSAyWUP3XWI97YhboySNRVhjGmUmXNawcVKsM1uVYvnJtIQo/jLGCjIQ'
    b'gdU6JVjiMI7QLR3B7dWEwh6SzpbBhot7ckWE0L1jcbsFPUI6YjBLgn5UiEcPtCG+q5G5GkH5uEgmpw5k+kMELZIlK6wxyW3YsJjx'
    b'sPavn1IdgD6R25rzYt7mLmoY6jE/5nMACAwVQHfwCWmiXKJ5TUZLO+0I1AWbAxqu0va78Gw3YTgeClG5KckBnRT0McLM+13alBAf'
    b'm8EJr5u1xambFTadgbNugEphtocJM69IGfUKrl89D2H04/kuxNB7u7OH+2L2u6fzRz+jrIQb8nz4bsP59FM6eMQDtYd3MSrf+9qP'
    b'yuG9iYPUujvLyhp9ldRfqMoLKLXgrW/GiW4NAxOwqhGW7EKC1ppmvdJrlh8TAfdvg3MySgaDGF3FEwpP3Y+pwXqgKJTnZBHA6wTs'
    b'zcEaHqfInlEH5wJY3YW1Z2YdLPFi6DOvALd3ZhL9iHk6HkfFVse4fS5iC6+qSiEGyYceDnC493R27ytKozx4J6jjVp6ii5kLTwgZ'
    b'/bS4DYs2nBITSehqXbUY/9+XXi0EyrWbWUK4gyf3A2cvy5MwtOZWUqqRgGidCPjnaVxsrVLAlhfn0jQM1nDLdiSmHoCoHF8/TlM3'
    b'tQAvXATAm6rIs43azBRha9RHKQU1iBuOq8ngudw0jfQRlG1rZdruZrzVllm5nsiHwjs4kPm6Vs34wr6aUsa2MTfo2V+Z1WVlqA5I'
    b'pNBKUfAZGb7IXORxOjzKSvAiLBom0U6KF4Pei2YcOYLHM+7ctU+kLFCptRh11yoA8KinM1eTNh8km3buBQxNNJmAugkNRCWPpCRq'
    b'MittCwPq50AuTgeP/Q0sPrX0ub1Y1KmcrpcwgSmSi8qeJ2plAC1bbEkBG3ig2bOusCw8fkcCw3I0nCpZmFqWqnLtZ4MDzdpY5jH8'
    b'/KJSIyqeM+kCCkVc53aauZqHzo6W6mlJVTXSuI29w2+mLtQCzqfchhhSuYAtjsAFicsllXNSL/RqkUDTGfqSaLQna/bxjWtc1qz4'
    b'qacxSl1ax6k1rhMNks5VJ+6yk1SmVgRo0OeZPkGnzPQrvmt6QqqDUVRevZWFTpkA73QViFiuqQneJHY8EmGm2raIVhcJlgEkottp'
    b'RGNCO9NqYueoHAkrz6UPnwINveMpR1LjmFhcZHlsZmlrwoVuaEasAs1zV85d/sfVS6vdfDMucI5dKlmTpoWOGaQZIvuDW9AxPqok'
    b'irwuWdjUkm0teKmm4Fhx4hrStOBgjMlFqzf7fFdci8ryanExSlIxe+fO/PETk/1e7CQ1nQAf5ZQsOK6H/6sI/NOCVL89B9dtwgl5'
    b'zpGznceqkvM53DSnIxlpW3uz1QZNyo6TNOJOn1EcocBRkyyceOMH8C5sdZOsjIsK9J9WN2v2pLBo9dnj+VfgdHy2P/vNp+xkUb2r'
    b'mD353fwe1oOa0/lNzj/x5Fo97SbIyKF2BEGxtZnJSFoZWbQg8Cy2n3PRQz9Pg2WaibJO5iTNcxLW88GWP91X4Z2eoucSNGghodSM'
    b'cXVC9iyItl7TeQpbVRy8gat/wYwBH8zYMsdmwrUpSI5bxNIbuzDCUoRNpse0CrRCx9csyP2xqGwB1a9XRcDJN3ugpecoS1iIaNmf'
    b'kHN6uNPkyQWqEDmo92ZX1iniUZoykKGE/Sz9yK7C2HXiTUmJ/BP6CyDPCyXrW25TPZluBSHLXobcj52lffAOBWy0Kvuug5FlL6W+'
    b'AKX9UMtEO6BaR9YcYLuyaCXA6kj0eUFq+9My3MYMCgj0ar/I03QJW3dsxDttFllL+JxVxCiirLZSyh1cK2AXFdVWGHRgwHwDx8Sy'
    b'TPswmk+gazjscjGpVPF9YMHhpuQ9fh5aQI3KHYpwBt9Ok36SnPF9UVJWR3iaUdUfUX2da45kQcUKG2L35IaSn57VQTSUS+WO/lkP'
    b'b7RNld2VB3HlIvhNLw2MTjeO0Mnyqh7JmuAcKxQOPrsDRoTK1J1qbdw9clTpcmDhtn93YfarXRuDCYjVDN1I2Pg3eCICfFQusqZ4'
    b'HE0o7SZLVmxXrW1qeNrykozeWE2eoZ2yN3Wf5NFx4eey7wkmAxN9ceJeenzWxnIpfc6ddfY5ttbOYqkzZLhSl+u51uavxM3UidqS'
    b'qTqeFUWDAcXD+qTPRxwS0o+dsGcXrTMIn2dZyd9XYo8lRgZdvcDIabPKi6x1oOysKm9R5MCzYpuwK5TX/OXurZ3pOYU+iiPdEvDw'
    b'BnKlYAWJx/JCXzpUz7XTvbMAQJUkJnTw9YObLiFacBU8f8FQrqooyblZk0WrYNTiSVX2Gv0cCj+9hZUdPH2gHTJjVzlHocwko5J7'
    b'VZfMSnP5jfYWLkzzIVttR4EdOaEEEfRdHRk7HUYW1nVyqjakAfFTJuvSs6MptlrLSqLWfZuA0iHJqeWkVMY9XLwdrAwoeSZOEhTf'
    b'oJlzwtw1S5h73kpNkmYn6HBv93D3CV0Be3Rf+asNjs031IdoVRerPI5roUdHyvE31nuWLaZCIusgF2fqJx01ZfXtLjssXGW1u2UV'
    b'l5UbKyeRKugO/vRhgKIgp8O5K8RbT155025KXXGjnQLAPsmgGVxTiNu98CqlTZEqqaC21ESNuAEWfRXcYCe8aTeBu6UNcm+CCgsC'
    b'DxpNlItetWQo6k6LN674vnjJzapRKKah7MAiGVgVzUyOo6cxlSi29diDGBy2tIGlen0nuLDxeFJtdQgpPlKh2+MnB79/igdCfGZw'
    b'uLc/e/sD4VXIPfUqMo2mWFbSIHdmyhdX9LjDZGNa0GjMPiyQ1gaMoJW0cu00+awDWzIBQz+ayIQryeeiuuSWa1aYKX4KWVHCqdtS'
    b'08LQta0zelmOagkfk2jTONFopwnliy+9phJPBFp3b7F2i607XT5+xXlaWTHXrDi/cWf+5qeCb7jS1TgqTyQ1WmsDD1U2q1SJvsvF'
    b'HOMefKmJx2jXSs+Z8B7IU1TmWa/t3u9St2/pNlSbJ0RsKVsE2nBRl25x2aCbrV7PSgRIVT2ENQC/drreaNPlge8R62n5RnQ+6y+n'
    b'peY4mWGrQD4AYiKQ7evRYAPUG+4s5DQ/4l0xC0ZejyODRieqgYNyjMaDx4NJWYcDrrghrbUw7NjNTdunLVE1+cfjfDM+DyjCfDgE'
    b'A+KU2/ta0Usoy+vcvn66BEbw9nMoqUXOYZignSdq0LHySfi2/6rX1VFHowH2brRQRdJVeWMH7S2ZYC8uYJPEtTqWcyhvFKoktHWd'
    b'zfaS3cIWebJGsJYhkbDq6pAB4aFQRKSnOyzy8QXp7XrOr6TH9Xz5stBQurz80s/52JMatrxD155jLz2y/MpBiwe1PossuOLuX2LB'
    b'NXOHccELpLE1GEdrfcFSHwNJy4WAOrNfn6PtsoLL3YiR0xXOiBDxNHNHcdNM6Kz5jbQtOf6F3dX1L9I8GnS42XNtNI2Wa+PHyNFg'
    b'lbr68XEyOFp8SUtwJHdCZlrtq0mewrCrBBugu2Wa9OPQ1Q9WBSFs829eP4hHI6tpAmqBqknx8Zo2o40aAvgFnLMvgVmHktAWmnti'
    b'bTOl2m0yZGqSbbwBohJmFjJZ0Z/hDZLLeT9KY3k5L7iZd354HazA9ji6nYyn44tFRKheSzaSqlwSf7fTMAgqPIlyPSra6PBPphXs'
    b'f52zHSdlCfj1ygJY0zVJgpZXcm3a5QVWFegOu9MsQcUcSrxo4ej0SjobxsViUmoKwLv4ioNcyQdxuGjQRcaSKXHureipyqEXmXZO'
    b'QQ8646jAq56BJL/5dqUtQO7u4EMiVkEkMm2uNaxfIxb+wbRxa4a1Sy20qRgR3XIbdumh1aqffJSxdActFvErOkcjsjvU28kOS5jF'
    b'nqwe0uokKcLCYtncVois6NTLl+S3G5wxSRceC3Exng2j7vsyGc6tX401KuweSQariXdXUbJJY6kjTErB8nt15biIso0YYnVA3B1V'
    b'4/QiffyHe3rD4KUqdf+GVppv5YwT5PfrWOYIP4EX8D9sNmyJbuuW6Da2RLexxSRXYBjuDv8zXdyH/l+h17Cf8P+T4kzc+R5sKGhi'
    b'SGUqNvmxrOIJH65vBY0Alg2w0HtzhI1is5L3DfISfi3mT6PaYZ1jqUS8YyVvXrksqF+65iVcmIZRyIQZkmfbqlkEzI0caRCOpt8e'
    b'r8396gdsfCVhYG38Wm0EYDBbHB7a4kbz0RlZQ3WB3TvmkjYYeaPqs7RY33BPqgSDdT3hlFPUbSCkkni8S7asOrly63aKbnudmoZV'
    b'omfgPDCH49SnLbtiTkR+/GA1WQe7utH2lSWgs0nwE2CO3rGCI/zXaO89KFBSOsiK1ttCCQTwR+q8DaPz9AkZ9GoKx1i3Lch0SXSy'
    b'uGChubEJ9kqeVWmfdQ7EwIu8Ek2YSR50+lFBDqSbMzRFeSpw1WEtBbQGVZpsxjJF5B+NeRjkURhEHRfPXbpshcD46tq51VUfq7pH'
    b'1FzP6pVpOSFBP8quq/0u73aErgvZQo/9hK0vzOCsKmpJQYly2QHRpcGOlgHcBt532BFyWtZrmmzdhUmcJ3fm//ozmXCjUqFnj+eP'
    b'9g6evI/F1fhpoXc/QSZ6rvFZK/PkT7mp4JaTQkeMpb9Q53CYc012PEBv0FrwLRlTX+1wBoMDi5UM6+8OJ3Vpo6uXt5qgPKNMm/oC'
    b'kJNr0BzwDJ46iDDHa5aQUsGDn+ayklxWCkejZVrdBKWXntRZI2vQoxJH7PQ4qfQmt/8S6k+jIdzMRjMXiLsmDAOZbQruOFoxMWEt'
    b'keuiaTUFdtrRxRh/iEsklT94RfT1IT2/bx6h2XfCXP24zUWhqB521P5ys1WyNMS/+OpmF9TF+YaruopoFcQsKjHHrnZ9eVRz8SOt'
    b'gPUwfI84agrP+tMCpk3VyxO6qbvMlTERiCbm8BbB12zUsZQj82zK1+XlsqO+rLPuXIXRpU12HgmpXnAzgD/wuEYsswowAAEWAZa2'
    b'yiVWnfArkM0N2M4widOB3UNiSust9p3oF+Rlyc4C2BMsOGhAWDqsiZmPbHV4aaxuIfcDFRj6J56ASzPL+VJXq261GxAfjY67BRYm'
    b'JcE1VIalvpCTUc7qszI96EKVrVuO4kfLKzb3+zVNteXqOqvL0dfojX90TrbqWnJWUNen2ZL8eIa6ec216k6RTCw/+bVU+wiY5T8i'
    b'NSoRrzrABPKJIb92JuyciGExVZGnMlWs70CbgyccgcWuZg3LNOfgoP6VMhYEWXGNNkc+dMwIHexOBkiLh9/ozlOR2p1EqF6k407C'
    b'gNAt+l8XkUlg74b/MXiABbfy4mY5iWgvmAk3a64w+JYGF68IUqadEeeSYBWiIea4a5TwHyMll0GQz6KOI610uwq3Mfe2iZ+X0HJG'
    b'wt7Wn4laErbLXRh5kh/Vcz4OpWWquUgJXPD4B1E58u2ZrKB3KuplmvSMKRWnvCKDIp0xGnGCp2vwpsEIg3ztfiBKVenTl6HMrgLp'
    b'QNims5S4uo6U+1SrXPoPnoN6Z54WHxrPUqwv8Pni7p6axyAiJYfoLjGL9gRN0waVdFpc8T561PBVQMNpwzxQyw26SKmJH8ZbZTfJ'
    b'+ul0AAGhJhsXwMzBOgLQoU6e4ZXXBj7YS3cK/dkagLWcck9rdCdWXH61nucrAXzg/i2qglKY3OVDTYhnjGUTve6S2DZBd2strsap'
    b'm7f1qH/TsZQLJGWBxsaaGTWucxDBekC4t27Yc2kTR3HRSAKWXOcE52Iko0zG9F2tQE2KjbYx2e5Rpvnugayv0qx0Cr6uLii7Gqo6'
    b'oOPqj9yLkRKsZyl/fvM8ZZgGtqTWS1mV/wiYF26vgya4uRT06ep+sNNgFhbsoLpxAwXmK4X6RUhQbhtx1bxJ6iIjlkzaqMFf8uq1'
    b'+ES9ZLYpGVoJXjzpk3XyxaAHdknepbTuRZ46JX4cJZWYZlWS0ocK6LQyqyL+TiAMW2A+pcI7QNSuLjLptP96PMTPBtCa4FFMUulv'
    b'GUj1cS5LxoTvYhGN45Dzq0e1Mc902dnRUSganjdypdVCp3jAURJn6RRbAV6V87AWTEHjUoSeYNSAHGXEX4plHWQ8Qc1lY6MWTyTJ'
    b'ksolXh5mnqXrHGfV+TgmMjg90NBQy8jVPij2MWZg5CfoZ/vvUg0VfTyYSmD+7S5+/n3+4I/0p/aBO0V+/UO1UiPdBFMSesmLFn8j'
    b'pNX4zbemT0kydnH2rMAijDPmq3BWnYK+dK6/KFzieYFVyMA3x9vq4pHb6HxbqG2l9hqGcj8u1HZu/EvotTXz+R2hf1KJkfzAjpA/'
    b'+J09PDTxD2pyBmurxIBTgYRsw1pTN5X/An5xrulLsiM6a8IoguJcVQlMX1jEUxd83eUNJ0/VG+6j1O9eAGPQDHTk9wXUFwsWf8qW'
    b'd7b5IgH16AySKM3RRS5H+S1gapSGraZ4URrUxeh9PXBE0LkYieGRF9+w3vTZ1U+BTSUeKTbpYUvhevHLCfm6djeWsUuz9lo8jKZp'
    b'VbvzxpX5EoUbuugESOy6GUZrYY0sq6ztJmXIRtTXZOTCOTXcdYXWWNx6lDh6RelUXBF7glgvNveHkWWux4mdLjDrnMGSUK8U9rl7'
    b'nzmqJunYyWrmNRT01KbuJlJrcX5DutRJlmqJItv1138H6y/Nrh6bWG24e+1WER215dWErc76gOS4Rd325slntnX6/tqU5XPSIT1w'
    b'N4e57HrgO1r8pJ2v40bfVYud2qWm/KP+1Ugr2nXjJTt8lR+kW7W+7WY+TsdffFOd7W+HTBCyjbV/UZrmt+IBfUHENpbml7Livba2'
    b'mfrjdGTBsYErg6S9bBurjW3yKwHqr2WlsQjRU+jqqFhPkk5XiV53qzEgeP9uyCXn0+atJ6MoZVLt2jSTYnueTwq6WScTPso9qPeG'
    b'Osgz3wfiggNXK9PYFZitbelcLoMz26ei7jBGf9DJmOQpqALyErlteSE1NJi3W2sULSLZu8TInujsv74GT/Np3eOkwzCiB1RKWVof'
    b'ctxp0Sz/H1BLAwQUAAAACAAAACFcvbYAeJlkAAD4ZAAAFAAAAGFzc2V0cy9zZW91bHRlY2gucG5nTLhlVFvR1gWKuwR3h+LFpbi7'
    b'u7tDkeLuIZRgLe7uLsWhOMXdLVCKu/vj3jfu996PMzLOSbJ39lxrykq0moosOgoxChQUFLq8nJQGFBQ00scFh4Tw8WSeuyLi4wXa'
    b'XUNWAqpmkvTw4wbOVlxZHAqqPh71xRz+4x7ZVU7fHQoKo/8/F/SwS5kVFJRVrLyUuJaPyWnX13HtpeT9RzNL3aiioUMH7xJ1bRC9'
    b'CtMAse6j8pmdkQ5Li4UvS6V121fdGK+O0bxpTqaIMJBRQ8IeZUY+ODxUDpSorlmGTAHAboKpJ4rEWriALn8US2DOw5ZuiU4gJC5P'
    b'QE1WbrGaem/JeRf5ci9yv7fuPxWY43/e+D472+ad23Xvu+Z42rxk4n9aDo7uC4si9ztwnplFpAi4ECywlWY7fmea8Zuxed2CP7wP'
    b'mgmVUhAs23Wbyf/Wbt9iV2o31o8p+pISV+lpVLPrLiBy9xsWc710K4bC7+DZ+0GEk5PzH4zp81nuC02aOpgxJ+hC/zVIuUkajiYX'
    b'NxsnkLad6knL4zhRlvzRaDhP9KVf9MUIzfgl6kHV7zH40TtdrlDEOLOdqsZd/yb/IOmgzvnUmGwJBKCMR+m579jyhaAGRYDBYAGx'
    b'eJZPHYbjIN46jSbt93jQ5HczBUJuQgIEVSUMWD6cQ0aXpw3G6vRR39WF3LP8pPuUgwqkfE+lCPwGg6nLoriY847zbsHXMiIiog0x'
    b'NuahNtObgjS7wjhZ6VQpiv6I07Sk9yxHCxUkhK5PEoV5UaI0AsXtqgc+csPhCUHnOL2d0Xcl7iJT07CnEVfz/cK9D3yZtVsKcpc9'
    b'0c7fa0BlqeZjzHZST4GpptIyMsA6MTTP+LSEfJh+OEIEm+70tK5xu+gVDYFHKfajqArYEts0ceFjqTEpVcZXwfut4Pf3Sc+bXJNn'
    b'RYHPBfc5i2rdwcPzqGzrZ8/yegmT+jFU76laU7o3/tE1wRSSiAuvRQd0xdVYwT3VNF7oOdDoiNC/Xzcc6LjzaLVGdl/Q1L1eemni'
    b'X+rjFBuBiRznYoUElkLUCGZgDMk5kpZT38EkN1yORVE2icplKgNmC7DqVEcr/M8pIha5s9QLHwNZtCLDGxLliPwhz5zYfQf8EAEC'
    b'e1JpJHAh0z0w5xIZLqlyaiSNZbp1YYRCM9z2Uyj5HRNaIqHUe39CWkQE0hpMWHjn2iAts3HQZSvxMwCMhAGXcYAnjJqB0XcWhgQh'
    b'mDINoii+dzf2WDUY1SzoMP4qM/QAY5OHqBUOnHFpOuZRtlfqlrfOWXI7LDJ8wyL2m/S/zcmZwYJEQ99pYGM8GSOhBRlmSvjkLAqu'
    b'MvhlCRgZywwdSMZ6RxO/oJDZnywj2nB7OKJQxEyWJe6mhtT2zdYhjrtsD7vVykmWpjENfnLLvrcOnWG3Zpa4FivjXDc4EuDklMFA'
    b'PZiYl6tHzyrFSl2wVm8TL908t9dyTp2yg+7qZ1NcFinx1rYzD4qPRLAxR+WgXXP8apVYOTKSJlhGtVModh7/y7UwVjlfLXrBJ3f6'
    b'vN6ps/28Q8rH/ruN6Zw5Q/79/YFkvNDFfnsUAF+enxsZdZNPs6HSbfrbJRi8Ek5MrQmsjblAbdX+xZwUMSCNJQJv6aJ1rUV/tjgu'
    b'kQVUD3RQyfPXow19bo1NWddUKn7qItiS7Em/Xal6v2+zkxm6yBsaIkYkTfs8i+SJlmpJXOjP9u81nvFrcZyiUZVI50XfaQ6yWOyZ'
    b'7zh6IVehRiLKLkWPZ9fc1tNiy066tOrjfFb4ff5z7344426dLq04lcIWvOH0ZBu+ExEOCs/nTpKWGFcXFfQLnKBMwvdZqPRaigxt'
    b'46XfpZRVLwLOXt+s9eqmKyV8pH7R5LhXx0SGJEwLJkbkBYkeatLAI399UeSNnryMYxkYAyqXKF5iB65Lc3I+RRGG5Q/YzCTPc+Vz'
    b'tNaLl7UoTU18hzde0h/WyiVMcaSwhKSoaofBDTDbQQM8uX8egW1f/vH1/Dln/YyfMcwOH3FkhOK+xFNd+ZQCApSMh9HSuK18jqh3'
    b'b9kcDv/8I1GdjLBl3kdvMSDaZERYzTfL36CpIk4fKS0eqBBY8GrRbRvIlNc0qPCM0JN8rv7a8y/nsiFOOLZam9y2smk805IrH3mj'
    b'oW75r0UjFWWdy++RziXP9iBWg7SjvrrRi/BIC0h3jSUkonirSnNl5th/PK1Urd8qGwbsx4uMwCE5S+jcS0ttw3rEJdD9gXvFOZTS'
    b'IcebPxIatOAQORbTuxvPGdtxq5zHUCwJUGP3/Y3sKd4hsMfxhKT9n/hRjjK0OUnfl6N/j22INftzzVATUrcNm5Ern06kLt8UiAel'
    b'vZFijGlpCrGcxYarqaRgr7D6vqmGJK2WMrAm3SWnkd/yNcERs0minMkvBYe9CLSsxWZ08hvUy8XI9JiWEiSUqm6PuVEb6952nd3k'
    b'oyAttEyeC62g6DxqvSaw33mLGLxNvtw1Zi/4m6i3hIwSWoKoQMAm3Rs3i06N3d4hMbGUVW6EhWa5W9E84IgfXIk4EX3hUUF5UqTG'
    b'U7B+bAY/wHw/D/pZxPIODvjrX2j235xWOQo133m3EpvymOPP1+X5SEgLkTJNOrgxLR5/ffP3s6ztpnmmB1IulYpdssGTQs8Q2gSu'
    b'f4zzSHa0VWUvDMgIPGmqr8/fiUcM+12bQtu0gn3gvlUXfWnN/xFHRpm2Zb8s/p2jIYgrq1XHgmm0rtPvnvK+8vkp7rhg89jvrS+E'
    b'DxSiZqLj4awWaGfGvqfwzJalMK7vhx83ePKnLt+RClc3ZvLaqTu+SSibKF7ZczmdcwjNoahVmqJQvGjIXiZSfJOZy2pD7VWxjVwS'
    b'kYyIOIJ9GstF8QzVRRrNkSLxbKidnnV/0YX4lvEs9RqJE8io/giVR74w1kwphBWzzRqOhGQheFEVtEl51DsJaaLd/vF1+8aJq7im'
    b'TWoqInhM+0y5Z6yblb+/66CK6Cca4R+w6wSFKAe9h8Z+jttivviSuLs+s8XTTUNtvMHadkDR+40TBK9sN7LBK+9dUP6+zUKgwbQM'
    b'owSeSGWwAxDeCdEMFYeLGGVP4mdhks2zyCfOmDVfGBzVrglmQsYqPs1AFQzpFj0WwUhZlZp1AJgINhzfwUlSvLmpE0KwNdt7d3EH'
    b'5g2muuqOTxyFahwbHDhIa6VuCtDxPXh0SkRqDZHqcDvTiqe/6MQAL7bTb/zz1L4yTXFbYvMP2NpdwJzKij2Q3x8/fD9aYMbsGCss'
    b'oNfKgSjN8fTRCcO19EyZvJ6tlczyFZW7TbW/fYHT0TQUB2FsyPzgiJlGLB7+BLemzSXG0a0raW1wjmVbjaZlttAoPsCfbD+Ss1Hh'
    b'eepSZoQNyD0Ibnzvdy/I7N5vtG42fL88Gaj708bMnqt6Czf8+++XH243+ODTOXg/PADju27P08KAGcFtLkij0nfrlLST1OFMAHzo'
    b'OFgV5n+WY2On5ZVHRJ8sG2IpJbMGMRldHUi5uh8h1CxTDwoHIv9syy+pf6crrlXafTLJf0p7bJUxttnO2cjRRuiNDJZs5ythQQ65'
    b'okuTe0/fkNu96aOH5r95lR+VuGQRhinRJIOrLH6TIgloh+5CBdX9xHWkqeOj1SAG48top5nKIndsodFXmQ80d7+eupQSZdA8vVvb'
    b'HqJcVaAtbdES2yEo7GHN276e7DHOaLYvDWexWq5vY/rnv5hPgLizQrO/aw0//dhuqxiavZagTGZuitCKR+oFZMD3QdvMnBNhCCms'
    b'Xd7WBgtfsTNv/61R+5JSthtxS7V0+9zG0QVuv23t0YWGTsKEBonfSWMJcwx16xWg77rfcMnSsi7Ig9FsfACf/6gpygk0gXKcJJka'
    b'f9F2TuWl36wRQaFq5lDZY9n/ijlv9kto57IhOioGkYRQXVnyJXBLuqF/2u5svIvUMrmdAR0i4/w8dRk2yzaziS3X8VtuUpGwL3tF'
    b'TNr8RqqiGmOm9sh+9aWNNSneTbQ/eo79E9rfZ5nX4M0VgwIKaOibzXNNkx17EaSfh3yN3IR2l3ZWPvhhmfu3XIXdudoiXm8WCh7A'
    b'6gISLWD+mvSRsuexKDj2F7facN4VUrViEKZ06e7zhBunLNmT3P2RZXIUrj2+mZmnmicLPse1q5B+oyfres2cEhJ4LnFmVdy6fmf3'
    b'Z2i9a/yRm2v6HYwsOgXm+HMyZjgxOLhWtfnDV+T7bahSSHz4zQ69dSXNemAkfL39QSHsZikHrKMqomuSFE9dvZ12WOZ5Uh3smpLS'
    b'WSrqyfBuEVVrpy5xIXvtHOOXXYWHXXSQB5LnUL9g49pvpfkCelfxwsV2ljX+k7tWVh4hIhioicRD3xNE/tUAEWZoCM8rndPYF22n'
    b'feytDrNmMZ8zAP3hy5ISw7f5q4twR3ist10nEeaeEaGzakWFZDCfdDeX/SV9kSE6bXwf3GOgEDcOS2ztwd4tpNuu/zOOrgQO0Svd'
    b't1hEoIr2whKh/Cv7W83EPtLWVvDAj98aL/Px4csKCa3Qp/LhvnBpcypXDysk3Jyf2XDfiEZ7QLx5llJYcxzoXwDtgZ7YRJIRIvhD'
    b'NU2j9YQUR5a3Tp3MkntEOFGSeLExhSQUOSkQ+zKhsgm+LBVL29AFt/ussvN67EbdMqdWq+NWpVQ/3VtKQN8cB0cWET1QTaBnTNpR'
    b'9gPNCPSwQ8UCFwiqW6T/bUfoj5AQ88tfATJLZjRU4DG0bMJ7LrDl8sylMNOU8SH5BoaEnvskDAnEfUZxZYphK5Uq6Pqz58DPu+Ky'
    b'KuqkXE8ySGQ5zVRi3HElSiaYSoIiR052wFLOxOfP5m+wGB1PK55WDlB5F6x26wyVjxAzW2dd2zA0nxnUaMXPgxFXnjhbqNWNaYz4'
    b'L4RjOZIkNKT+Cl/YHhsJX2odcTOOXSejQEg53Fu7uUAVupc4JezyVuQMR7hgy07sPNrsJU2CxZ6gUzRspe7E+Bzy7H2Qnq5xRnxp'
    b'6LuYAsd/ag7sgbnP8/N2E31ZOud7UQLEGSp9pZ7WodIqUCNgYPsaufd3Xp0XeE66eD9SBiVCSUEic4MobynuV5Hzih0yag6RZX1F'
    b'smHhoGViqCfUSSaGiv3SSaH9Cc2yoBVzBv1MeTgHbDHaA28jjwbrhjlPb4EPRTLItIXq8NnysU8w0UNXm/kJFxCl0A+LNER/dIOy'
    b'wZaBZenbxNaECsSjQvPFvz+wreQs3woef/lQ7gctQwbMblp1oONRd8oa29+qWsw5XRS4ooDxTqdS8uCYefz0yMNKVhs0KFVBMi82'
    b'45RVw6fkVQerm3V28zb162D9byczLvP/LLs/47oRB2DYVnlQIIFy+jNm5BRhQsnxx54dK1Ad39CYvyx9orjf9febKHWQrv1gFXs7'
    b'kCz0pWB6AEBYsytwy4FauKV0S83iM2QBnfrm4umZfSkxMOcT72eMX3I+tEzIda85dO+eJEU2I6NJDNNTCGmBnruv18HtF1OfteEw'
    b'+Tei3QjPQ+oX48o+y1G+VFYBWw2j9XjB7NrF3XDrMM8FzlSQhY/d+OUZEcaojWEjXawyrgBIyynRYn1Y7AsR0EExKQhopS19tlnW'
    b'FAQAKgTDFp/aBBGqF3zRgqlaPSNmLPBK4xgdtJFQT6Anw/mY3hgZNz+t6hfDa1iI7DgN3buuUMdJCzJMubfncpN25guQLzzTdJo5'
    b'eUgJr9c23sMl76/0+7AoxPlSHBGvlDssT0dJ8ihz4R3CXnMg3MV7w4pbUvIOgMnLhBAWH3Gb4JkWP5ep50fCWbZCezV3YqIYW+LB'
    b'RENA58V3ZXL4APv7S5oNP6lsW6bE52hICsh8i7jrZ6n0FkQ4Wk9YPnCp1bvyNhpAbaztDqQc1fVJujKcdzNGkTD1lUgwzIsgqIqz'
    b'jg2jUt2qWRUqHCU4nScbso5Ib7SaR+/xGKrfS1U51zJE8lpoLmpb2hdFN9jHiO4r+a2epGMhMcfMVGzD5PJg3upG6Qo8Eis85oiT'
    b'3X2UaypNXtREFCruYIAZ87okxaUxI0H+GnIfAnXx/JsNknSWDsUPQdrrxIrX9OgN2wNVHiEdbRO/YaAdEy82NoVdDbL3WduJLmen'
    b'xcqtMhAP/u7qOsqPjbiY5fC0sWOwnrBLQDIjQg5g71qOObSm/6f5ND3sxW1D/LP0n5dgugc4vWhQ+DB4mbSV/jV+o+OLbDcDO+10'
    b'zBHxFlGK2QFBO30JE5FOXmI9yhUOnDTn76dXymVCA7OeXtNQFUq4qMpDpD3rEsrA8H4VZ9S9UHv9dZkgOJhV+kkXc/+Cz4Hd3tmB'
    b'ZmUqWcdxrVzMQG6/7pwSTS4BSuSomx8blCqzUNnWZdPNxOD4gmk9j4EFgbDqI0J8FyysMvVsVD4LssMVZv1+erwgtmXtiwcrPSyl'
    b'779Cfl8IKgFXJp5M/0xXddZqLp6nb/oqXn37CoySt3czsENNcl8pEqYcccj2VAtswjH6N7bUlhIphW5HQ8quNmmQBeVnZ8pFRBFf'
    b'/Epyk5i7IMxZO8VNEPRkv57OANYa5eOmL3EL39zPtlCwkNxeH2piRRhVnWFix77uqeAt6uwNKABwBt0TwqWmfpURO7Tut0fCmVlp'
    b'CNnOyepibQ3eGzzT/HKUdoYKy4vhMdgsNf7XqnYsaEaGnzQHVduAApvgw8ij+/pOnwfKPFHNt5+L6IsgJSsY86PdZC2fiAJUu3JL'
    b'b8j1S0Pd9cbo9k/zXlo9uJKQ42W6Q7ce1btjryl/q86lrOf02RTthmqsJtI+rIn7pv1TUXGLQKqqGmxnmfROYo2Qyj57uEZ4quOH'
    b'4UGNonGnIkX7N3H/EEQ5VKXk3UBmCscf+lAtg4OaN5oRdd6zn133j+Qmzqygu8Cyt4qpQxJXhOCN3CeLs2rFIh/a/EAF+Odv6Jj3'
    b'8VFLQcA6xaSqes8oruKlp9Hq6XN7QGOCWWsiT3QFAAcbTBd7+tN1u3D88JuBMQWJJAvNv24pCGAXCKJ47523pDsQdb+RXld8Pa/o'
    b's0FD6LK0kbZ4Ba+pBFDgbG3jYeKg9BfFJe/4MVGgTbIgbYm0rXN1DApgotUYtk9cuH5txut0mgt0sxrRXHNaH5BgYwxLTYkML/aQ'
    b'7cfaVd6zbMcMp9axF9FTdZ40hjAqLZDcLxYpszhW5wR5509G0uBYOu1PuMEC0Zr4AiuRvtOgQLbP8ch/CtzLHD5roxAxhIZjYiDo'
    b'CERJ/SlJJOyarUpuHgt03j/c1FvWtb+zMZFgQ5WcnGlwnU6ElyND/zEqOTXpI3pnUiTrrV90RWxN5FOjT4EBCW9UrVr1eOW/rovL'
    b'o+mvHP5urzoD/0o+emZEVJ3vbWwiiPOx46zJA3liTVONQbaw0ZTeSBS7a/YhoYTcwIk2XbzJnuXtoXhL8TyEsurfLVhXcRmZXn7+'
    b'piHt21EZPIMpmqyC5WSeRqEdO0NKvmP9ekvhRX0R21Bzt+i84lBismjRFeewKPNcA9HctKAtkGbH76mDrt/KR6m9y4NHCWbPcJ83'
    b'GiDmnidpsehQXQYyKd4yFv4ypmbyQhv3+IYS27ahddoZaTJZMou47SP/o6uQL/NKSgxb0VOEOMeHhWOTVmGSXU1Syi6Pe+jHeDTX'
    b'xAIvdZP2Ak4xD6zsjeiUDBj6pprapixObYU9fZWwI8pzy8TFD0vngaMVvcz9YQK3ouYymIl1ELYtslD7GteRvmzT9ZINFZkMS0x/'
    b'Ds4PaxlVQvpa8V+/562+brce916Omepj4YEoM5ymno/WWAGVHvNyf1Sd9998FQqtfRrqxCO9mgbYwcbxNLIDQ46qfjtCpepzWTsx'
    b'gUgRtJ8Qs0E0Yms7TXSD6jeC2+8F6PdMtGUfkgnDaj9tjJ6DgwkXaiLltOkAcdW0T2Z5HSURhqNQQTcb4k6cpLiSHUQXCLi5zYwn'
    b'wmB2prVnlTUUjCQZESOZsxonFzISBtscuhgRfnqlENiKIa5t6Kgqb6B3CB/6E1xMcLYmIkHid6iWlIvB1nZQ6qfzfPMSbsqCNhpj'
    b'Bvrt1qXqHXl1th1uiGQGdgqZ1XOe+MI73jYFJs+QxMZQOPedywLPALt94bA5w2dIGoflzNNwm9dJy3C0thTn93Oym+nM0xYTkbRk'
    b'sTVjXCvjF8oFzuQMIoJ2B1c8iTV96xxxMXyfjO2hVwfEMeOgGQc95JgWzkxIo5N6OpnOO02sIAcF7/WftiiOEmr60ZAzrz6F9oHD'
    b'vgs9WJW+UnIO4QSons9GKjM5aQf4tzQqKLZhcb+le1GiVkt5zqTXG5Fm6n4fzz4hHrgy4w8n8TaSfE93pjNB7iusTFDrCBjzLFH5'
    b'Sfdy7WADWzuwHJCSGpIwrTiwlE//DtUlR2rRx/+XYHRUCIiptprFpzN52Jp9TDfR2xeaHK7LKrXcdvTrMIPrE/LTL8i2jb9mcfG6'
    b'A4mSIxesBsuEzlpvmk/W3Y+RU8bHVtKFeiqpnFm9IXLw5K39/oRvRv41v1tkSeWusrcd11GO3gEs1s+EKBUNAuSVRs2fUWiZrHZh'
    b'PukJooQIdKSlFpYGplwlKhtQ1H3f5H875dzL5P8ZgAm0Lem/P+xw8TAwZKDQjN9nVSMOwzgWzWCrWWuiCSBPuxrqta9cNe5XSp9F'
    b'QgT0w7fMXHs4uHQ/2izFgdqT3ovG6ETKrbTIHA+KZxyjxIeVVjifXLWXKQfVYEvpaHnYfsYPXTnuoAzocRsrvpteCRvJSAh2Cf1b'
    b'07I2EbJkqc8bBeh8hZLk7Waz5x9N8u/3KJvV61axqhqeYckyEnu0TNvmhQ+UC8qtgVsI1STo/6E1VR1tslyMKPW0Q/SnH7g6GHNz'
    b'GJrX/mAWwWXJ79ZTEzpBBeQIajPClPgKBi0INIghMgb/EOpmAzI2D8GOEIq27kbf7Xqp/8k7hYizoCkWvTv1Tp9vMhCyjnHREN4e'
    b'G0uwU/8+ExuwJ+f8Ek5KvNiq4JkahSfPH1Gy7YhD/YaHpdg8h9BjR07Id5mvtxXTy215lccb8gnrdIRstE1Foq8vdKFLOj4XLqLM'
    b'haZw1OKiKGeAL4q+5utqAdrPkkvcH3VeYywwsrcppZxkQn/zuQJYgtmBxGzX9bfPP8KLLcYDTHw5Akw8Dby00vfVSMTkSMXE9OQA'
    b'+5YyDAEtHWl0zM2N36amVI4Clcs7zv4xnBnTeMej37BXfUTe9BJQH/72XHMv2zc2ij9sXOBcm6e6LwcjHji/kMFJBNrAJgAGtUSB'
    b'cT7VQ//Oz0Rb3n9f5jFcZ+KktZ0l0TRjJmOvCwLl+Q/4PMSs0846tycRwm22xtq0dRtP4wixhc87OH9M9xcBLuWlVyGazeKewCja'
    b'W8PZYa0SJElV9q44H3vOKpAZt/2qIpuAPUZqZoSkjIzYKdWLlx2FB5MDlxO11LoScDLfnIH1NLS3PRZUXu4VWcouCQ5tsVYjq+fU'
    b'HgYZldAoTg37dyGg/YFN9ynT9Gs1KJQoVxHZDKJtNTXSd289apomTQJOQDQEJ8RlYXrqckSjaKbsQlYRMlyrOouqD+9nmmawwMeT'
    b'8Xh/0KG9k3UUXzBVj0u3W+x2moke9+GCfAm9NGrHk2xO1d21bPn7fJZsuKOGx29SWZH6KMu555ti/vyjtPAuBppHRkoOsUAap4YU'
    b'AZXVUmI0q98Fk/Q8kQsrTgF0DmXC7Ue26rpO9nY5Fp+chcLHD/79bPlLT1p82XOq2dwPDhLqYgkSlOCUYLzTn74s5Caff0eYEO/R'
    b'n+b50Qd5hfeu8Q3uJXveMq1znaKdQdRsCZ6K59dRE+z1FGiy8BYbNGFshK5xgahtUvp0AonbzXVKBmvm8LEfapa66YyInvQGk8pN'
    b'qGFCu7h0vvdR2kdTrN0wVi/UWfy9SAcKnKuyvkyJZmY8BczKSbD96iShb91ghyXgwrWZzylwxUTB5MFIr51V+sOUSx54YINcjCco'
    b'fkyomSngZZRYEjWIlyLG1qwcWFHTJPyGp2iA5G0osRwlriHrF5bIIwcMaT2Nw4z7nh+nvMGBdfM2f5r7bjR1fQ3vDV540D8tWk7i'
    b'Q46qg0YTwesWO/3pSf6gNq6XvI7S/vny86h44mf1KNV4Xo9G86YZDvhdKXhHwUWtqfjwP86V73K2i6rzFsszgXVFnaAEVovAIZ6z'
    b'GP+kOkL7zH5aVNA9wboI+R05MlQzTglLeoWSAazkkqeAYB06/ISuJ9l1lUHEp4vyOLXNZW2lYW7BVve/r14syGMyuItyHvMotOjp'
    b'+qCQRoESKmT3ibEjPeAGLa0FrzVpBOwIjMUZhDcQOXbuawavVnlpLQjejrpJ0bHZXz5TZIG8nS0FR2pceYug8VshGYY6X9sGOM1C'
    b'yCMw0Y+xysiQGSXVVpRlIIrfaFiSJll7Sd+RkcYxwUkGH+COKcDYnGpFOJBq06a6gNCEZLwbAS9lLSuxp5j5Tvs10IPPtuGTmNxn'
    b'Z1yL4BiFzDoYYRZBmkEVbXkNw+W81Vtc6XY8Bhd5482gwKJE+IEDsVObW/YIybAjW3S17+9igDWmzvBCHanDRQ4bHamxAOciALl1'
    b'MUlx6pmjIEeyJULY3uq8tomZp/y+XqB+TKAFaQL8QCeM0A35V7KvIZPjh2T5nVWMTCQs6RykrOQz/dsaxBVx6Y/TlAg4yfE8ePO6'
    b'fhdSpZ5dyyITK/T4+mJgzBPCZR6tkAfYTATJIyLfZOCcaYZ5R4HXW56qJ5yITLSpFKks/XL10iQFBGFifOGOxC6cu+YKlgYdGema'
    b'KoweGZWCPij+OwvlEMzNy8BXM12WHZ1fJ6111iA2Pf2X/KvpIMOnUAYySGJBAVnZ7AwTBXmOEhJcMAjkw6PVUzg6HSulhsrhmOF8'
    b'yF+9gsxk+KBGCTeNKyd7RE3n2Y2Es+8I4XzNsaMOt7OC5ngSoyx7HeQuXjtBE4xc5e634X2MJd8khtE84zpxUOhQxEXt97AqM1kw'
    b'ewQKThZJj3cFxzuHaSfV62zw8VlaJtrk8SKznuIwdcQRWP4TXSR9U+4LvcSfibBMKaJlQEIFQn8rOMH5AARx/o7QYvgOLFAgL3Ve'
    b'/T4+DYEiFE9SPMULzuU5bY69kFIh+8zB0P7LcY8q5VMGrHUeqnt3JAW4hgTZRV50XCXXATlbNg/gldX5fGNBcVseMqsTk9ZsVrFv'
    b'T88nwZQqOuKGWkyJKT95tI5CNuxPVPXRAQ9iXz/f2eezVmAG6J4S7Fc0Oqdax6b6pJoHTyemNyOQy023ZSfVT5f/nawOcAzsAnxu'
    b'j2rzH9apHv0VVSODl226edPnaizdh6/up0UQp4yuyfMUfwm8MB10UDOmwOS+ExazkM2uIcGLiTS0pFCjQQVdhq6SZh7kEU0jILMB'
    b'FBuoHiRPE6vJvt+hsh2IesFyRxDdwRSrm367CG8xQPnBWVWfxeyZxXqcg3cAzL2M1ZolD7liXxpTHlYMH5/v1LM4zzdgBT7eSvRQ'
    b'9ZnJP9F1FJw53tXQ9oDU/g5moCbv89+tpVhDc5ioZTKHtYu9Ka+ZZINjd0heIi34Pq92Z98jFXD3O5fefHsYUKhnSK7VO9q2zDbJ'
    b'XdjGs7buQeSlPWSChFxh96EGI+Cn4YZJvFNpsZswSMAdEjcS/eWaa9kwMT6sSrady5qm1Cpp+LlYRv1xvL777vsutopTMh5TMalA'
    b'hX5kAU6Bjj7yRAHZy8nvV0FECsOLMlXIwLXeg6R8Ta+UXxcex48ar9rZNUewR4J8pu3IL8P+YaMs2sJwK7+DwwT64qm70IZMEkx5'
    b'wyxzJ5s3KkShq2EZT3ssYz+6HtPBv4qyG+LlTwzUzrQSBFpUbO4TAk+m26hpu99KY30lSD7vRfKlVVc20YWfQVhTUWUlyWyXOjQI'
    b'lBDSp8mlwuH+DkynDzl3Ig05OxGGSd+lTbrgYiHZbCe77wI/lsdxqDVc8MIJnv6FhfCiusqZ02edo789cj5Qy8LtEFdR2eulDj8a'
    b'P/EZX1kj/uCg6isSXa9a1XJTAn9Y72zpc5gJDPGfvVlYKlaCqfsuxoYQQtWy051Wj5xfJ7yxedsjdb6xZWnWc77gq2cp83mWSzzf'
    b'JYt498WcvAbB6bPA1xXDw/IYrNr8l+nmMjaNmLqjT2PnUe4iUYIwH8IaQAUE4+XZqK3yZJtwGA6DYSWhi3kw6c3+GRd0e+0qqPlm'
    b'NVq4Oy4956iiY7YDHKc5cL+JIyWX4e/TLvTzntI7zbUWpxKYJF0TfVCO7eBxIe5n74+7zr7S2boMazgqQuyZN+nq12C/CHpsDHpI'
    b'4Rbamq3Tkyazx7WSIDX6zzu1SsHSI8N+2Mfixe7goVaqj6oDHyLz3Tn1clQN6oPOlWpWRLz1m3S0KsNzj5jv7poS9I41+0M/A64b'
    b'uglVVJprQhOSrDUz40+FvQb+XP9HB0Xn41ry8DqUZUvpyfviht9YPZr4oRbxY5rRgBwVgmi567DE34Mwh8f0knGm6dCiU/yeAyt4'
    b'H4jtlyo1VXJaPgB5Me+JcMcHDIJzmy/zEdlmPXlLzDtAdGj9HDoVVwuLpK2ASj7HLVNNTAm7Vkd+6fK38P/3e5wh0OSb9Qn8m+fj'
    b'UqIAVYgHnoji2XLLs1agHAeFQn9MYxmbiDFJmWaYefF+RFSBVyxOQ0gaGu2buFgrHz313cl2JIHz0m3cU3s/xFhebOciVZi+5UFr'
    b'CPAhLH/FyEyVBEt4pMOfMG5hjGs7ZYq+gaNH1SJd9NgH+GXmW/atZDw/lFU/JH5+ZdJvHfvys+S9YrG5TKAIlk58XKo27ozUgCHh'
    b'x0cS1QkGGrFeVzPgzrZuWWBTzX6PuPGgsyG9/tMkkvywRCJPKiIFnOjS43RxdemHuFIFRIO05BmShpCRMtRZ8osuhg5Gj9gtDfiW'
    b'8oL+YsigvbbInRv+ELy+mNV8JG4/vImXbbDN9gqatsRypV6bPZX6O6mDjOF/tqUf6IGMaa3Zie2m6GohJxdfaE89ak2JXafdMZEE'
    b'SG4+hrFQco4ibRKZSVak3w04dHg3RzLFjLTjYxA864dVf/P2dYhacIRLE654N5a0tR7PCQmxzyzX7hYAtTeGHKDvEO0oAuy/A7zg'
    b'rM4cURXChspYjjl+kO3obZHxCnczgejKa6pmP4tau0oytQj6JlDZPVRzU5/cVMeOE4z/CtkW6MfFUMMHdPU6flFpeIEiD/t4+1f8'
    b'gb5c2fg/jdKpsLE3oRQ6+4uX7xvtxvpTitLaw3NMqTs7EDM8qr1WccWGE9UZ6EZWShG9ugsD9nNApNTHWtCna2Tc5vhhA4L1bklB'
    b'9+M/ma6zHjnS0Z9QH4rCIDmHCk+rLpp7iynkNQBAzU+eC5w2axNjwl8hcmGhT6Jp7bvbH2HzneKcrXW35xNVYpn2SlD0U0NIGYIg'
    b'IzleLxv8uyu3aX1Be6leNfbnegsDKd+yHmscJr24VzGolaD5dG0yuAFp50V9LgOzNBhqjmA0ZlrcOKWNx2cjzSVDHfb66yamLTY8'
    b'T1voGbyqJUDuwD+tC+XoHyHLpU7CyKAmV6WP9e4XinHVehte82uXMbHh4P6C0b09WeAihtX8r8EytuPAkIfHPkHR9+1fgij+07aa'
    b'uazTarvvOYtMzmMwFnH5Kjfo12YsTZyXmU3ak4s4WhjhtkcvyNJLmWQS8MsRn3hP69Trzzd8ubnNK26Ibx/Eqarq+2Pj+aAJS0JC'
    b'Hsvv91HxJ5FO79/m588D2Jsvel7QZCZhLFSoRMxrwXpMGO+0GsTMEs+xPhMY3vI/ZbdveM3zYKRZBMkObxG/lSUg9L4c+81gIIP3'
    b'/H6fxOpDe6IgETYqzY33XIjSoAW0IQSwez7fb5rWXcj4lkE3V3QQFMSxUPrBvlBv6rN+3cmLQ/QwWql1hfolaRTaUw11g2+oA88b'
    b'w4BkPI++uatJ1AgyR0Y6Cn/kUHjSYIXGkd3U0C/TftWOvtIXG2c9CXJFeZMhEb9gaMtglfxxqKJY8ddE2L/jyorbjBCGGp1109TV'
    b'lsNp4Gw7F12te8sv+CjuPQlIHG2wYJrMkAsvNVUWqPvl8lalCTEee1m6M0OndtyJk1jQNfPqKeaLxAYMDASqkau4vD1mwkIwdAXd'
    b'5stohlTlU6UGPqAQ+tLTN/lOexxKZIEIUzUqBzP4K8HZmEYGB/8RPmAuo58smBXh1H5khGV4ysWQELxRcWbCgAqaCXl4YpwZ/nd5'
    b'ZH4wooeNAUvCwPUkmw1jkcFIsMmkan8HYyP4A3+m4q0iCX7ATixgAqHn5B051zKq7E44yTebNXO82US992ScW7ZMUSypKWqipt2W'
    b'fa23Spbs/gf8wDpsZriPIL7zymLrWqmAJNFWf4O8ONakhvej1hCLpRo0NBd+n/gtaU7G01fdDYIS43qSUhFD4xacj6TBqUe5uRnv'
    b'yt5DMTw2u78aJsHPUfw4A6sylQY7T0XJMEZdhVmCLyJkbH9MFKPCMPWN/Rk6nJ5q5qg9+z+nCn3wx+l0FljiyQrnhDRLjwNpKa/e'
    b'CNxB4vBS7JxDg2tBlcv6T41TfrmchUpM9+8qyqzzatbvN04jX1lr16I/HJbMDlSPbdLSlQifjvmk5ciA83kRa3k2UudZa4g0jwIa'
    b'GvYTynskPOp9a/sqJUJP1EoCYfuDQfVZMV4i339AhRuYu2iLg3hVW+4HCtIB0p5azSHTHfFeMtVizaofjLTAe4rlmicLfn2b1zoJ'
    b'no7/N408DmRnhml079K5n4krOWdFBbUhEIf7CHmNzyUCPMYCK3iSyjsRdoEoQv80aWLaSd7KoKFDP0FpahervROsv91Xlbry3HaV'
    b'agiPf29qD+LbeQvq3o7r3aGapECrDowZRrb2Fk+Ck9p3KVByBGDgA+CSD9rRtBz+XI8OH9W1ZZ4+vOoGP8e8r11pm76sXvERBJ4u'
    b'iObi7vi+fdtz5FA6iD1bFi3byMfRCBz/TknbanL8fCDlXbPS+UovGnC/4b2VRvk08+vrmkNsy6hHkY9jNl9TjS0fi+QtK3Z9sjQS'
    b'0uXV51wHdGsmQ54pr0YHJsxJfClg+8qk9k8P4wdruOigrf2/BpdbQa9bogRcr6fzom9LuVtvU2+nUtPzoq984qZ6Vw69Bz8jKFzW'
    b'7lLf395Xbx4Fz504urjumuznSqboaCsecbQifI4/z0S6BF1nls9tTqmJDReHS7WqqAnLYgHuIvn//l1UA27QUYBqEm08Cmv5H8bk'
    b'Z8APP8pYFHrEyae+G9FVjwY4sjHADXBLKsNtXHYEYzcdOAY/0QeNR8OAbwiCLwnY5wcSckvd2dYRB/jQXpGFvXfXtt68UAz8tT30'
    b'BjK+P0MYL5d1DyIWiESdYwuPkcR87/T44aa8DdLaxPAoWORx7BOytTX39KfQj/ktBXCrQ/O/w2MoKvr+Vn2odWfOrsanhRaf6jhw'
    b'HKMPCzq+f+O2+6DPmkuPcPifofQXoWZUEBy3H7fb5YwX2WWYEsKQI/V6yZehp++1wa/HyXddam+s1Echq+e/in+CZS0IXFBBNRU/'
    b'rpweFlu6B4Hd5wKMv6U9zrIih6FnNlholjja3BSvFgicP3/krXBCRlQQNCU5HdIch4DRNa6gNRUtiCIG8YZDfUlfDpn4blnOa/i6'
    b'YDFx0wOGvhwkaX90RDsI6Cfug3dO4361GW/C6c23lOwU3LM1iEy2bAZ2Tn1kKEqZUZgCTJAL0vBF+0GBoBmQeI2VnX8JxzR/goaU'
    b'hfJzZc6il4TLNJZJkhre7UBGHxEqLDgZHK3ixqHYDNRLeZpyQjyMakCYSf9goihxSQh7cA1OoF3vb4Xjrp052exitrI4azpoN1bP'
    b'Gy5KeYmsdsVJ/vC2NfG97nCZvO+iw7MOjswqOsRr3CjQxafWTkUvzQJ/PvJREIDGGloda0e+oD833LuqngIb0/POrwpp4Tbr6Mn/'
    b'+jX21+0RrWYK1ojGcA5a9LhXGZpJWq0403OranKvBDs3KPvrQprIfwY9cXASvJQ0KHc5H6MbrUMie7WFO8FWy/YqR0ZM6FQzti5J'
    b'gUjUNmOgVIb8I5FSDMjpi2lFPGDFD0+GQT5S3n5AekAJDS0lueYGlriKLJCV7UmLhnBMzi+Jb88u+5JPL+RTyC9Ki7SZxFasIT6N'
    b'xDP1jeazP+n/2xezDt0CuTFUBYUBvZp0jcKc+EJWgDHIEjsEOUp5dJbjzu5nyIPWu+lluQwlZRLkZ5E4SAAFZM+Ip5l2Mj+BizpL'
    b'j/VeX9PwqPIl29egs9cB3TL1/zuRaZq5FFSW7Jz3NzH7cTs49xjs3OKN47S7k1ZxvOyWq7oxvkcXbTyA3I84kT18wLCQYe868y4N'
    b'eRjNXE6Ru/lsnGFFMZVSdaVU40fZQIkfeQWJ2+USDWZb4voKsZgVv1YEQV/TljZkIkxaj++2I1m4LuTKzF8p81FnkVJk8T2uw5ce'
    b'2ly8Dvw+R/JN6slhyuYke5OFezYhjL7clO+1qrIc/v/whOu0w/yLo4TE30Yz4Ai5KWswFnh6gxuYYIKR8H2jQAUhxIodMqf9UPdb'
    b'IbnmJWdHBTl8+NfDDAAernNFI9wOfq/fHKUkCtJx4eYCQ/31QF8/vM7Kf/MPdHHt05Fuj4KwfzbuWhwNZVIKvBT86EdH2+nFNA9Y'
    b'sjyKWHf0ob0XIAw4DUlmZt2zTIJF5rBHuYSgofvXKivFw9UEgJi8RKxwwzdqu/lz6z74gI0Pfl0WfmQGypzoV4cTBrzO4l2NCMR+'
    b'jNduXaEY1f43je6aTBP1qLIWKoT55OhSugWHGZW96gZvhDgNFuUNKoOdJoOE/5aIWwMmzAeD/YGyyW13aCraHSJbRbbDFTZuwuqr'
    b'xckM4vghrTNOPMSkQuYidDMCG1xDbQwLz8jmZqfPtWAsdoCAIor0WvMLTxe1TIhZkkMh4+j6xSHyP7Ovxaj6HGUQ3ar16gbiKdar'
    b'x9qvr2MvIMnQB2TgJuWbVSuGJQ0hALcqUqDwpnpnbzSf+o8iGfmXJgJAjgLjC6VHPkKHBF/ZuEbyIxfZ/dO/Fai0Q9U4WQ/zsGEP'
    b'dLMZzP9Q+LdWITVlAIXoZXUs+oCqt+LP35euyL+AfFsBjbPAcesbasozZmspsc4TTTLI5RTCqIXpxagKki3jwa7GU/IvPnao/ywC'
    b'ovrI+rA7VAI7qZ4D4t8Xsh1vg4sP7NWn1qwqxncrYNHh3gYO65vjf6iYVTHgO0YzEfJbfLIsRU8GqGis37jLfZopFMGWPEcKk5Dl'
    b'PSjjMfDCB+wicljhA4RD4h4gURQBhi/u8EH9UyAVgp2Wr9j8nyx+V3XOanbqfa1P0U6OoYOunyxdlfDNUcSLIfRv1nYTiqmfyhhQ'
    b'oV8K+y+IIyyUTBIvYcoutYIWThERLuvUNp+I5z+ReUf3abbhOkM8Cc6R9ixZh5WvLz0X5lavZ2PE64gSsFa3Nb/mC2W22mu3L8iT'
    b'5QdMtZ9ZZodZ3n3//y0Kg9PPhwbf57hSisIQiEXcEXfeewJYDVVtibzq/HGl2fPWshmkSp/uxh9rW9RF8zFzGlISEvIe6DF6wSmO'
    b'VKOQSRa6Xv3+z2xLCRyHKaDe5nJESL4bpTM1ONou+qVGboT3I8TMTfc4OuLQE3cuJxEfoM1kaou+Y8YH3O8r0NT5qQc0IPlfBcqQ'
    b'LsecuV4M6D0jmkL0OqB7PHcV96y9EjsBNKA7EQUB3zxayjiPtTRYT6nHGj9p+svLnGk3DgQ8svOUbUowWWJJ2p5cZnAW/Yb2/P8f'
    b'tyvgV2/j+wpou6MzUMdV3dV2q5wJiBDb+3le6YAWsi0hdlCiIqcXsPJRAQnzyNFINylr9ri8EsALPmZtGh4EMjst8YiI0rCC8l+F'
    b'SPiv4n5azxdGHVGCaLL6avaJCY1wRuHKtY9K9b/90HBVWrJDkpuDss4rpaeJCNekS7XjEJ7E95d68OAqDM2Tg7YA4GdZeucZ0MjT'
    b'/dc5JG2gZ2AHBAmZapMELPz87U85bttMmvSloEod8TFsmWpehOJCXBGDfv+pzkerVMBXNuI7vy9XUHuTbn90yaMrw7Aw+uy8t1Hs'
    b'gVbgawrG+NCikxl+JKQ8E3JbGSBcfet3c7iIaTEGvf688E1mYM/w4CoMq5TvlFqqLHq2LU3ypbS6wUz0nNSwHbf2b2U5s7IKxNyl'
    b'S1YyzIqza0+EwYn/lVb198sOTYEMB2wvcI0lbZ3BgFEmuGiXPR8uuUM3Qp4SnUPgWeUAptW45PXNdeTAFxI9us4mHrJP6/9GhlU/'
    b'e4KvEZdsIydUyZXM0qD9X81B+7AdAGV3X7lD6dNfb08nF1fc6Ztk+rureayj8fPREI6/fJn7SmxE1XDGaIJS4FA1T0pFOpilHEl3'
    b'sfDpc+t1wozIGAzw/+oMhOJGuiTkRdHx/ez1TfEgwEcihu9PMCp8b6mBZPqy7jVppJCn/h86g8e00U6dKunczcd99Jnrddfsvjy8'
    b'/+s/qEuAZHTzRVpQcKHhAdye7x+y63pn3+TSE1pP6b12F7ti8INvqflvCMp1GVLyLhqZhztiYGJNKNOR1P/4vsFOlnTIDiGZuLGD'
    b'J8S7j1nSi+otkAtIPFMJqNiqXUMsqKTn9i1b8tR0GaaSF0v3oiRl0U47OtGT2ydKYQeH+GXclqEigaRN/W/fM59mY3JVX+eCuQCv'
    b'hbXdq7/L3KU/5kDyR5HND63DxpcD1AVFp6O+UHw+fi+1u6czJCf2R4NIk9w+N80J1gzdKTjxrsvD7IzMz3sTPHn4M+wSm0LR0HW8'
    b'emkJemj6KJaU8W7A9AG8nOtHAT3BkXGwUz9COs6ffwbfRdaybj0O+pu8qoZjhyEMvfT9WAQLGv6nr7Ag/zxemGdQ5nqOf745fWh5'
    b'8N8Pn7hX9mfAUUcRJL/rfKX2e7uwkbHT8w/xFnRWKb6W6o5jVJnDyD1Csx6g2k3hQcrKFnD+RmOuEdfakf6uYLLdTKbIgjZbhaAB'
    b'GC7P9OrYFDUeM3twOmqE19wKdDcHt3mcxJSUOD9vPKe8Txb4p7wTcEezsaQbKv/nX9xC5UxeN1KF6VW7NVbg805+x8HAoOWA52+d'
    b'elUhb7WA5RlMiZfY3Fnrh/VOk6866kSJanu/ObTXeUwlw/SvxZg4unwVcLmo7b/PAVULFilpMWj4jQbltpnve14GWShtEC2KonEA'
    b'cDUL9Z0E478BuezQdYZwotn41zj3EGHuCwwJKBIzWcG8I4bhUDPEGofEf8lEbMMNR72w3p2EcUQ6vhKUDwVlX6Ra82u6qNfF3QYk'
    b'oMyXyhYSHldseebvn2vfvLABMR+dx2RWhIwHaLYH7OAU/A7+nmplYaWORrO+0mfaMTNrXMTpav77btvvMqOGlO2O13rTth+eCye5'
    b'5VljU6/L3nOfUYsC84uBhO/yYgBDqNOzhL5Yk9nqStEHK+I/kv3HdAQIkuYbjxKE0MNBC3cFza007J+yduCzi+dBpPftJziTgmsj'
    b'0Qba444UKarQb+iMBcRv14vbLzcN6PrKUXZt9ulKGqM/sEC3+FhSQEyofjCm5u5LOTQSLCoWWjJHZ+qFT3+pYN/QZONFS+QAeW4F'
    b'Ap5ZALYjJwvt01qsvx85AWtoPryMQoS4VNvnFRqMA+/h014b9I8uJv5P0vIISXullERGDo3zEgDe71DBSPersvz0+V26GiY06o++'
    b'+WujrsUak5xpumMrLHGGIaCCmVBDr8Fc3TrnltjTrKyp7kvlkzfjFLNRFKLHTJssPqARgUMDH0BGKbLiiF7g6KQHVev7vZG5sd9/'
    b'NNWG6bBIUCV6MgSlzulZqkESFPekhRjgnT+6vRHpvoDuvLhHVEA6yGDRy0HcH63zYWiL/x00YAfoB1RDg2uia9sn2RlM4RIW6xXq'
    b'7Jse581zz9lJZsmZWslu+5MBZBWGF4RZeXerPdD5Ynpn+zPYAUE3H3G+6r/hF9EnEzSgenPF7qlomDer3+uLomz8sujWz7wvrLJ/'
    b'ivHiamrQiULdO+ogpysIVxFTvOxGH0vQEJLG85+cewBzifUZcdxs/co13FyUZLfu5+LPHb67OWuOJegTP4Ed03k3+NIIGHHb0SCV'
    b'ZCA7V17YA3NEKR7eoU37KpWadhLBliu5lUcJW+UHY/T/O5HhA7a2A1+qCLtdWaeDfz0Noz7iwMFn183qFSgPk90Jk0HaarJbr4ry'
    b'UYMUTgZXPM/BKWqQOkm1dO3Ewg3JtWEYAIzpFdSHyRMyftiX438GnxmYgTTufq7dqEItjiYCVawEfAqQpEh813nSrHe0LIXbrzi1'
    b't3shd2jjKuyWBtbWlR9kBT90QkrM92NzjFRYjf4thqT/DytUEKIrx29kpsE0Wtr1FBvovKYON0xAsE5cs4RJMiqb/YNB2F6e6i2i'
    b'dsgSfgXSvKcK/gXlaIx48ex89FV+udDYxBEfW8kuoUPZ/5UQfV2/ASHc7oJvHcJZ9JvxqK0b/D3M50T+iHmFAgH1uQxFD9svFEV4'
    b'/KB9TUdbLsy8lrJgQn5GmYTPRQ6peZPElTfhf78NHkQPaumr2zGSz4yy3c5WWNOgbc3RQpwrFa6FpEFr4x5zGh22hQ6xwPDthWSk'
    b'pqXI8508LXnFmPFo/R9QsJ1td44FuACEvlczxWSVhbmS4fUZrs6yzqEKGo9LPBsTIBELauBmKZPk3tmn8a44Ftge66+hy296Nv3Y'
    b'zBWePZPdISEPq5XBxrJWFaGHFO/HeWwsvp6R584FlDJPh0OxJOHlnyJ9yIV1XY6J0ZrfCQYN+Ylnx7ik6L/jSqIsspBF5Xta/bnn'
    b'gYODo8CKU7E3ro0GqHeD9FygNTF7yguoZ5uZa3BHFo/ZU3bEy3f1m+Ad0ZwA7RjKEh7T9v7++tG8LIC//xRNDbs9Z37oxrd85+Wh'
    b'v7nFU326+4RiUSSK8ypx04hMnbM/9QJKzr+LV+ydwOWCF3EvBY9BMfNELw7NOgtoB5Cl9Zql9Wog2HC3rz4n7d/OyoXEdZd48Uwc'
    b'1JfXxgEclJdWEEiYa1d/9wnc9dthyVfPvGfnTIpXtjKjELXjLy7mO80tYTQP/BwZOYAlF8njMQqZWrc3wcM5n8WypPv1uwMSEwSE'
    b'n+hHnVkxABIgt88ka2UBiZ/ef6g2R1I8IWEy3v6rbwDmvbscIpTHMKZaLEpguuZeFdrkW8//qlfRtqJK5EhNgPrt2qPjoREA8NcG'
    b'TePLdSyt+AEfYgGouhM9ubvd25q3YnxjR5MXFU2f1O2zIkfPcuG1lhQURywSQUE0dFs4g5vE3UNVq7QAjMiQh5PGLwS4+noTmCDf'
    b'XKxqBu88h2el18a46PL3b2pp2aPPEY3awNFkWzbCXze//BpJhNgMcyZaQdMXh6Nq6alaKRCEmDbXx4g4zVL0VIporwM6oUWFVisr'
    b'JWxCzrKu0uonjuVdptfMOPF+f7/gqadAK3LxSv5PJn76wzX9rlegaQkGVPMDJ8LZJRjtdiW+5HnyzzcZqtphozuf/AZXoT8X2BLa'
    b'JAGJHZ+xBIiIdlEExJt9gef79cNt13RMt2jvcMWNM59DzScNCh/SqNr+MxTkZyNuZdwvPmt1TddtM1dkxfrMAcSwa1fHw9FTKNqN'
    b'OPvyOOsl1fr7ksDgR4TL3o0dWCeX1B/9eSDtLC7egjDdIm3AhfVXvLfCnB//VHHLa7BKnxAq4tJJWWFqhxV2qfY2wuevlamteMud'
    b'ZPcxTCKuNlzeo3OEhjg5h7Ac9u2QI1pVJZ1LePlujrMYTAYPiHKm5xmpPOocSjcJPEKHPfMb2LyLN3y0MHiOWiP6UMgMVRKZAjlg'
    b'ZGWN5JB/UiSWT/NqBS2pUbDQWErl8fYMZrPHNM0KoL1QFHHc/EpTf7R0N8Eie2LlxswlxvDAQiOvb6uNhOPb9HySXv2dbV1Ic90g'
    b'x7fBDrmsr9tB7UWV36UllXx4j/6KK3vFTmuJbRYuKoIpuHDJs7w+gKkky9n5oLWf4xUVgGTSKOOG8Okc3wuaga3Tr4G78wHAFaqK'
    b'idneu9dtZvGPR2QBPaLIcjEstb9iAuRg6Q/HRWKH1uEL3Un6GteKLdCwKUzCxvUJ5g6z3YngMP6CG59i8MfX1y3b/d5vZf68F9aj'
    b'1xHN0YraAop7tnReK/xfBJ1h2wHmda73fwsAMbLtNfKy4WqbP4OgkeCEOL8EUVvkgtMa6jlwY0MDZDOGTFf4KC1P8lXY7xoZHBEK'
    b'TqmbosYERPtFotQAczgONccGDI6Mz4qr/ck6nhjo7cuGRkYEcfWxdumqnhGj5pZ6Y6gNtIFTbAxhYwcQtxGBr1R9ap+GjEilSVo/'
    b'v3NxDuFsZW+a+RHbO75b2s1chPo/SYavrg3Qc2iJ86ep3k8eMdkbJ/1OpXCDDWIAwgoj1qt9wS83czG7RJoTsmUhvUtpxs7uj6Lm'
    b'vZqpN2GrA4P1Q1ZZeaHB51WTLODYZZz5bje//yenI1jcSs5MdLh0jn23c5XdYb6kLoYZs88zuujO0k2wPuNpn+oJKrdR5aknOU3t'
    b'nTHGml4wttnn8QTryZo7jti6deu3t23b9ozpj9588z90NUwlvLn1P3yZcu++++6PRD8x/UD0z52lb1BH6b4ednIl8Awq8y9Uxw9F'
    b'b/j4L3/84x//jrNMLKThv12aupzh30CbFhGD8qI9K+GrPeqMK8WaTFCZYnf+1HnPyQxgWY3xjRxGhfLpypCAWFlShXbOEA6G8rBd'
    b'2BVPe2508sThzTffvE1MAzP/3TvvvPP5O+9sIcbAR2KsSr4gMK7y/5Ky7Da9adOmIH5v2xaBTX5ata4yEDoqu5k6qJv4B/r/C+7X'
    b'WTpCef9AdFIU95KI/6Jfif6ls04cPLSG4btus8/Qm6E0bb1kr9tUVUNHEPUz/B8G2AWcoUAyhNzQw1deY45U04vAI+w6dajs1nYv'
    b'QXkI5BkqmGc96gmXNWIQ435TjHKgxICJiX5dhamldTyhvH9HmWnh8g5l/050E0EDISz0X4xdXSPRtR9WmZPck+tM91VJQCjfH7y7'
    b'bevfcu3p+4g6/oF6+O+6+D+RQkLtdYuZ/T0ndYWH8TvMW/uraAHKh6NVxG5BSIhHCDJT/7qLqhCDY42NKDW+ocpRclX2GcpZOGiY'
    b'MfMFqG42/o2XZLWLsRk7AfGbxS0TM9SAOUR/k5gb5oEsKLpqEN/ftesO5fuFBUCidzxUgcH3JKEBUyr9T120LVwngV2utbmvrgLC'
    b'GtHBJBz0G0HA0OKfi/6d6Br1Wkj8Ck3FRScGaqf7aL90iE6qDPHG4+KRSlvj6TqbrM1jd6gUZHrYiO323KujzlTeiEMChfUZOEPN'
    b'XDwybXPAZ+KCJe915osZfug3QuOix3Nzpj7VCTHGD2ASmM6M9z9EN0WVBYSFQAxLzGx/VWZeDxHOUJ/P/6yTFsE55dmV7sn3EdqI'
    b'KP3vKiB0X9gc/gHh4DLv+FRA/39I+rTgeqeS4Bo3qJ3uph2LNyrNwik/9ohevSaxPcTEgY5QJfeDoQMJp5spT6kcruLpZSGgh2rU'
    b'HJRGiDusvcloeVTXaBhOKA3hsUk0ERqEmATt4X+492c8vkJ0ssRUXQWE8vwrEXlTmc0+VUBpuxAOPdT5w9IQ4K9Efyz6Vem+ugoI'
    b'5fkR5WF+/f4HhkE+FUDDUboEW3Gdn/rUxEDtd6XbMr4/XfeWUZ4NonMq18OQvWHmArfqOdceEtAi9pRvTtRzz479QeVwmLpsrYGY'
    b'Ea91iguh82gT7B3QdcuxUYcYA6FwUEz7Tf/3mL+akVLnlykfeRPz/nufKqC0EBCJWVWm6ywE9Yh2v7n9P/4vkH7/TVUB4eHFz6av'
    b'WTxHPF+CNZvTJQFxehKGGWJufBxYkbnEmu9JD5OZhWsrJJz3tDXkSu3a2nh5qI/tYVZDNnaEpBUzGiwlTVpET0EpXP4wQsbl94k6'
    b'SlqGMspzDpdVvZDhrlKbJSRmE/N9UYzSk4BQnmYN4hc+FTBzn56uMwTE/2zuzVuhLABU5n8V9SAgYpjySxjf+c/85Cc/+Sc+HXCe'
    b'X5Se9W+6PeuoQ+0SY+F5u0bHUgS1UXx50hQmIRWlBbe0u611Z0uerptIUYfy7TXfRAfNCmifHh3oxgq/CI+DVvtUV1DWvumoYGgf'
    b'bV2qkbCM5biOX/ZhXW94a9znAGbmngREWVXXMdGPtm/f/nuQfm9O6UlAqM4/cvFKUJmeBAT+DcrzUUlAnPzh5t2/7dMBC4ij088a'
    b'9/VrnsWnxw7WAI5aC27YKc5CIkWQgojZupIOUoTBn6HFp7bprXKxjnBHyVToLQuJI5WG+LMN3Ri2g4sWDhAReitZX2Fw5d+kl9Vx'
    b'UZbyYIg5avWLl7J+EkPT9SMggPLtmp4tCEZL9BFEPSl9tgSEBdNH5E0Cgmfz6UArASH6A58eNzDc3uL2eUEMOyPik5j/K2rnW3X+'
    b'OoLCwoC9YT6lHJ2szu/qYcXmccqY7z5W2dHdJsF7YHCjn/pBt/rUwFCdGCaTfQL1q9l9FK1jIhZzDSAgYOCDohjPQwgMb+hyTXR0'
    b'2tEp6vy7XntqleltiDFtX/hV6Tlm2BcaBYTybNv6t3rWBjvFmADhsNqMepOe3ekBpf+LsuqP1qB8dIrYC4jFis2Nlcsrq2oA5PX1'
    b'0orNvjbtmTXoJovdg33j1/Uieo7CWwYSV/Wwy1CSthglC2ahfv1nRoOYEhBqWt8hwkcB/QoIAMMqL96UDCl+KmJDl/CH0PEHJeb+'
    b'Za8uzirTjw3iNILKz/ErtAqfDqge7C1hgyCffvd8XyMCBMR7GmLQRvFDWJNsDGgS+h8OTM2CQ/nv9LDkLn47uSskHFjYGBq7ee2j'
    b'VhrLyEE3Sk8f69A9JjrW75hIL4Hdt054zEYMy9WpQfoFEZ7rJloFwoOPk4xA+hCPRSVjiEEERDPKDAwjJs3ix9u2/aWTK0PlexIQ'
    b'QHkOlp7jWrPWUq7TAuIoDlo+PRaYDmUQxkJU/k0wrHt0OjaGxUeSTaLf8HFNQBglm9+n5rPhBKOtG35R+93bh0eXqJLBJcESlXBZ'
    b'1/1i2Uik8IXQbwLKXPQ51tCzp8YyCQWCzZxwOq7ZY+knUaeASFD5mAZ1fVDPlm6V6UdAvOG8uvZMRyhrO3HOAuJHPjUWoNdXO2PW'
    b'bT8aNGm0RdEV2yJi4ZSOZ+nUolAJSnte57r6RpSBFqIy2C1SJ3wmXXssoBcSC6tK6g+h6WasYGsH5SVUd5ry3M4ww6fSy7/ul3+S'
    b'IYZPBfSiCNR53mXH0tOyXwHhWYM/ppfmN+N9yinNLs1FL32Ga7hYZahcPwKCRVpxbZc5k57FRszQavycuGGPjYESzVhtbIfbImEL'
    b'ijZOh6b/p9Fq3dNv8akCSlsGf9CpVWVw8lGviHJ0wBjrx88PSDdPfAdeTBgsdTxQNWiF8uJqygY6DTtbq068Nq95GIGW0jLGns5t'
    b'R4tQ+bEMMNOvgFCePzKT4Q59RnRa9Gt6Z+qycMBBqpI7fDNUtmcBAZRvc5pd8fPgLYp95Jf8L2kPDW7YIw4Cvmy0psw+mjMiPSmd'
    b'PTX3uf3T469Pw221TXbbTlrGlqr2B9q060vToZUXgI0UdON3iWIKRsfwjdBLXOnTPUN1IDROWTgcYBjiUzOg6xz0i6/sizFKsID4'
    b'JbMPdr++VlFALEtlmikYetvWv1Vd/8rZe4Z7/F9Tn2dGTlYRELo2hshdopb3ZqER3pouMvJIM3ZoCDrudfIMxBBkOu+nzrsPrVfH'
    b'4x4KE0Cmktej2vWTyhsekzpCF8VflVwJRhJ+oFinkYYaUv37srTqpb7iF0w8zLazFL4mqtcNXasIttGvoXQuYOs/AVXoZaF3qlj2'
    b'JSBYLs7sxVHRL01oEkx9/qCKkOkET1um2RHoBz5VCcrPWo6DFlTXfDyIXWKMDJMYCFeVmDQtUuyorapdYmu47I7rqjvOs1UZXPkY'
    b'WpxKHS6kazZo2GMJPcgG2wPSUIPl2v2Ep9tr7WGdk2ZAH4GZjbOWzDudnHzVcf+eiNWfVYCQSeSkkQEaBcKGo5PGBu79k5/PG3Rc'
    b'+v+xO68dXdYOMaORNAfipzzuU11RCgSThhb7Wrlqjx30IHfpRWCE4aGSG3bPW/urzGFL35ZMjmaic2kIghEnekunn7Ff/P7InJHR'
    b'J9SGsCvsF213Emllw/luCYu2w1+dZ6jMrFvlmT1rH+FOLeIalVaFjg30gFh0YzGXBUTPDlSqY6slL0ze4DGpND7QRQuBDxEKTsf9'
    b'+ywS19ftacPhjIyWiFAFM8IUMPN2lTaqtnqwnQG9V6hOFn4hEGi/o7sYa1DowZIb6idWlejlu65WS1AZhglXRZTdg1SVkFnOx6Be'
    b'S2+iTMVUk44sBT9VEg6XkuDIyBgG1BaZZUtBjo5Kax7IgKg6FtG+zS/JIaoYOk8U7EB1wEONT3zcU3XqE3i8F/sVUh6hYK3hul7k'
    b'RqUlRxXUwOMebqQFZIfLUl/5sVe8OE7Gy4zZBbYytZMn1e5wTKo006C8TF+mLfpPP/roo32vK9G13zCfJOFwui7NZCRhpjzrh+3L'
    b'HqEPwLJYAnGwlFZM/9D6smbAC+RcGo6IdqJF6FhMeep3aBci0l90ckZGAbULOhnaV1phyaKqSs5+yreU/G6DRIaqbIxMUDkCNZdn'
    b'AK+p7T/q05MLS+Pyg98gzacrwz1/sy0CA9ABS++j3r2LYQdjtzDq6Hi3PthB58FPY3znkTOGBrWNLe7INot2eJbiaJqB02/8fGDi'
    b'loGRlE4ndCxpEp0Ml81Q/gidIKJs2B1EPS1XGGvoYdchHMSoaa0GL2Mgq6zK88EO80Es7REWSHKucbycx5IdDaKyDSRj/kDtgkVX'
    b'9PwnnEQa6y1oS8nG9bqoY6RqnacNEl91TY9exMnBME1pYneYiFAGlWB7RIqGnYyW7FHY1/gK6azyETlYxzP6sLEoRr/XpeFFumbK'
    b'I5ohkNAmJLgmKjpVRu+grbiTQa2PTW/1f6X+YwsI5zv9xyDJ1GNH7aBs9+oGt9Hd5ofka3GiX74Ya+gFMMZLnmHJaMm2ez05UalM'
    b'7HloVa4kHOJlY6dgShW7xQ4bLc+KZggH5cEBhkA0DHlGJiJwxtxAbWCFO5MP1aZe0pE4JMyiFSuE9Zsdr2bEeOgXqodQilwzrdLs'
    b'aZHjxIHe2i+Bl5E2592gU5XVKWsPh0QX9IKLLc71gnGQIoYEAgHBQ90XmjUEBJLS14lwzU5BaXb4dMaEQx3Tl9Ec/beA2gAdD/aH'
    b'1C7RFvB+3KXjKrW1J/T7ZZ8rnKb6heoKDUWUjPdcq+M2ffMCehEN1lq/nJ4MMsrPuK1hfQYv3MweW/vpiABpsAIrDUPSfvtQEPIL'
    b'gdKTC2zG+MKdCLu1tdQqAYJA55Kh+yptCk3U7ZT2AlOzAdR20Tq1nZ5jQuoaGO6pizqTgJg/RslusPSMF+OXA5O+7NO9Y3pTngNo'
    b'BBYOV5qFg+pn34ILHnZgSEoLcI40jxvpYdBU/Ddj3KH24TZ3yUNT2kdbz16dR5NgP1h8Ih4TrdBvAs8iXEhPxnY6mZ5iM6gstgzK'
    b'UR4hxHHGpkfzHnopG8yg6SVdRbL6dE9wz3DJGgQBQYsAt/qNdxqxKkIg6RqM+1An9zh/w1oP/cfVFaMmTl7jE7UnoyXcNpiRSMPJ'
    b'w0rruMW+8uB38zFlnRRQGhoozH0Y4aH21JOBm/wqy9KAaPfuzOisRmfTm1GBjYpFnD0Rx8udJHs7qNxTFjZ4WBYqn/4zv3zE18D2'
    b'EdKeBqLfjDFnhO5S2m73MsyBZy1ijMG31Xc8ba0Rg+OqKrMMyveabVh7pqa+u9DJpL9OutpoP5vy4jRIe6PetNIZ9+zcCbUDDKiX'
    b'FEMDXpqPF/UBegpAqzJJSyi0Af3HEh07G7nnQD0MSa3jTtshGpaSuwzpV0Tz15o8xnDHc3/q/fV7vb8/cUUa/GD0/+5W/grKj3fu'
    b'WYSB2sRB/SZeatqan5m4nphaZeioTqd2jnBQvUyrDhSvY15ALwmDI5I0Xl6/QiLBH3eLiHog3Gcvu0cgTP6LIgQAPUrxgXR9Ylt+'
    b'6HxjGZlqvkNMR/CgAzqikZ6jA3IcySN0FErf5awYClnnw1Cypeu98sauWHQklOUIU4s6bvbUDLfH4xZSqX23NZJmtIBdpAtvMr/E'
    b'C3wkZ6kMBIvKElAUpxci8CzQMXwe/JE+9nV+M7U5beR8j3lwXZMeo/OYsKKXXMbsQd8NI+RNDyfoAPBjCI3BY/8IP6Dj2ocffvBd'
    b'fltotN3sSXnvVttZLsJutUztpifNwe36qNtzsjlgg+hoA8loAffgyZGq0CT6ERKUaS6nujA+JnsEzlGFrUN509ACraLj0ML3idGL'
    b'4UzX+IwZwwffWt/jBt9Wv/FbWNosxJW2RhSzZm5bTDOuFw1lqwTVG2szmtpzX51ehgHz6QWmaFTJcImQqMVPQXWtsu3hiNTP8OA0'
    b'w5+3dtF1LprexBsPH6pi8MqoHwwdygJA32KnvSD3tvsmHmocSBqG2tTQ9rRU/WFzSO3Yxxl+ORl9IAkJS9wkeXFMad6bsyfQqKjX'
    b'NoZpY6YamdJ2ecFX16GFzqOFpHgTM+8nDz2GDn2nl/XuCT4U799GyeN8V52bEYq+DLUlpjwZfjC1PiOUoc4/IiYuvHP7geolDmUh'
    b'HNx+z+vesuZQF5KQaDLstNyLoCoI22XhwPqLWLJLmn6T1rAJSjugPbgHOtDcU+neMJBhBB2/TU3GCISU9zT0PiexX0UIfn2frn40'
    b'yrvSzHtZv6cNjhLsKrtcaQw7Pux3uzzVx1DnfBIOPrLrd7Y51A2EhF5uYeARccTPoa+9NmyoYjflN/hvA1KK/bcmMnWA8iQnmVuq'
    b'o1E9VQNTesSl0LmNJNETKe3+KvtIZMyE3h1xPJ6mHTgpoHS+A9/t49Tb6/d+C+62EdATrHGkxX77VQe7buOslPa8ONSPgNC94qlL'
    b'mEPqSJ0a2+9lzWFY0AtmCvSwJXHyWUdYrO9Hnac+1fVlj0eL5eKirp5sakhvpaFI87V17gnfG16cS1w/ajACJftT9AG9t+S/cErM'
    b'1uzRuMnfLra303GVBQSrebt+S+WJAC3+ZlddFu1hrahr+Wbo+yftg3qS5sD3z1OZwwYMrRdN2PBicRckRt3FOWfrCWp4zE0fSUMY'
    b'1992cx7OifDERDg12B7cIx2gwSJESKPnE6VVgQ1DDv0niE3LqETzFXofTCeygGmnjrE5DO9Q/2/5G+EXUwwfEBhKYxNnBPJitQO0'
    b'TWwL5J1hW2gF1YcfRNIajup6Pff0/vbMhKRvnaYyccrLTlCzgFgGro/IEu0tSTjwIazCMeZvy9idgHCBoVX+hnsj4gC83GojFPI5'
    b'TzvbA0KGxhr3ouNuGrbvtaHB6j9+/qdVrieHm0mD3gHa4VP4JOh4lnfl2aHj1tBu4zff2UxHnI9iZyn93+MZqRge6rjFmgDbHrQM'
    b'uEK62lLhPq+8O3T9t3XsWWug/egb7mrRJomLOpa7zI899OKZy2YNBR8iqXJ9BQlNoKwoBRy92azO2lZxiUagfM1TY2zLFlNnCBES'
    b'nJ89FFPDLgfPRbWl57uexrmqEwcfhMZ8UEdD4LvnjQCx1hDiO4p2iNDQwm5DL2/mQ30PPwcdI36I3hsGQTQ6vBIXwfw6fmghcaBZ'
    b'SFjraF6E11dYN9eVfBzKq5K3dNppK2MWoI/ApjmXLa3LMxx9bxRMg1Edm6Y1ikYNgUbqRqzx7UztwQ0jbA9OW+m0Kz5uisyCfq9x'
    b'rxdenDQm/T6Dmktd+r14+h7EJH3YWEYVZl6EIBS9tY7v+V1gOH62maGBzqFlIAAIB7BRx3Mus9vn2NSZ/6Gl6RixRpznON+OuvV7'
    b'rSjtX0Fs0r57eNXJUOiChUPy1UHodzV0Z8wS9JFwp44dtEofid5kR6l3qAWqcwsNTg0tZj8SEBZKO+gei14t0vSb8SdaDr0hDWcP'
    b'5xAGyn/CQiPsGPr9gP+zkGiRhN0jbvBs8jrjORzZe2SB+l5iyA36Tst5J3oWbAR4qRYamhmNZz0ShdtA51/3jMMW13PK/w+pjrf8'
    b'/o7p2in6dKy1IQ/fDUZGMFhoEAimP01teqaKSGQsA6eupMH2HBMiYxagj7IEBtWRj4RwSGNAeo6+Fnq1gq6xq5WA0DVe8fUwXobt'
    b'QWlMmX2KINBv1n8gII5yTmkECiE/PVjqRde4V9vNfwSGflOGXrOhl/PQhTgEB2EUJ88qEAC6trStmd6Kft6TMCzvy0xMjI7QDPT7'
    b'AOm8N/9P2gFa4LSfwDQTLuUa8V/gWZVWLK6zNrLPnQPpvK+PRYXxGCGk/yzYYyaBoctRXXdFud5eoPIYqffxbBZIqa2dLO49Y/Sg'
    b'D0Tgl03+aFAh1dUgaglEq7rWuVfHVfYZDwvYlzFt7V6olvq9wYxB3ACWsjN2Pu1zW2yEm56rn2YGdj5H+EQ0Lf3HCw+nrYvNc/FK'
    b'W+O6afBtVWSYQ/U9L3pJ91uLa6/qYkYBXwGEG0x3GGHm00mwXbKww+uV2QiGSiyTTsJwte+/2EoOA6Wffyv3rHOsccEY2bC1vtK2'
    b'l+08fAMbN4NhzayhqZWhNNoH76rvEPJ8c9WRtNVPSm2NKO3zL/r0OEIfKzbztXAoppz4iM2M1itUx2I13hMeSlAnTjqfJmNYMkrp'
    b'd7lHTLEIUD9JowdiGEFvFyqu6iSACOexn6Sw/RgxSbtUvm/3mufNCC3VWYYfqodx+jUas4Uaw6995boQXM4Hw7PiMRHM2TCFC8Qg'
    b'K5T+qYUhPTV0C8aJDNOCbp+FA4a7ltqNrvkdfxcMhTHNqyOClncaw8T0jpWXFZYFU9NLK53r8u4L4ajfr4mum3mvk8+nBgbahurc'
    b'ICqM4n7/CPA1rbSojBGGGiyeizEtlgSEBQYMOtAYkUavOvCVSEuGU7TjcmPFQMY5xtRhhddvmOEC7sEud0DJtuTH8mHSij1E9Tt5'
    b'CX5UZmr9T8ZNjaFbN0ydW49Q8HVwGMIWcgOm070ebBJkEZuT/Incuzdsi2jBlEKkbdE7ftTvGcaOZ9cR4YeRFkafIWASyC9CSN5E'
    b'WJCGsCKt9J3Wc470KFSCzqXZomKqEyid9/4Rz6BjLYZCXQMbF++wVVtq+4wZIw43uE0ijGF80GTA5LizBm3iXjXgJ1V3w1Qo0LkI'
    b'ta/GVQxtlMZUHlrDeREMVPhE6Hey4hdMyf3pPwKi0CD0m/1ECN9P3paNE6bSuYgUrmOxIlXp2D2u0LjTFvL6D6MyTMFWslL0ktek'
    b'oIU1GPAsDKiT6Eotw+/pXNICEIZthz5A53ebkYt7ZKgQ70FC1EktoXt5hm+q+2XdRcO9+D65/47X7waVv0t1hW+MBQLPlYTE7kHb'
    b'T8aIQB+TXqXYNBjy7zPBKDVPIare5N/QMDRQY8bbM/lDFLYDHfGmRBDcVIMs7AScF8FoMHWo6vq91ur7DCetBF1nY8qjvw3jbc5Z'
    b'dQ9DqOpFdaYn//tusyLKg00E4YpdoaX1X+nP+fmOJy2lHXQvKy0g0kIr0p5NWk+n8ggF5Y1FWUnY1Ql9B4ysrbSGS9y3s2VMCtwb'
    b'M+8evYAoaRP839NKC+gXakAY8ai7MMAB/d/A+Nhj5Fg3APSbXpc0tnErdhYz82IEDFuFKAQJDVbXaOkKDFMpzylfY4abMT2vy58g'
    b'AKvrREAQWaujVT/djzWdk6rjJYYdPh3g2c1QXTUIvXNsCTxbYUvgKEJ4IsQLG4L+ozmhFRRrWfQs2EOID9L3qt5m+DrMeCStIdmw'
    b'ICJg19ZOMkYQ+sg0MvwKZvQMIua1B1JLAT0xmoDqbV55uMY9ZsPmPPq/wb16w34I+k/wXYKZJgHxmsvT+7e0xFsQYjjDSDejMZsp'
    b'MfDFMEHHJCAwvonf7/8KdSAMXKQBHn6EO7rfH8OlzelZ9dyo91z/SjdmUh5mFSJqmMoVU9FK22INCDvHM3oH2HeSY9NeZ0vCcODv'
    b'BfzNWGSFcCrahp6BIzaVYgYmY8KhD43xD23ipoVD0iqiZ3WP1PdUWDuo3pfpfc30abovCQGYpDl+Aa7bOPMw54+WgVGM8Hhtg5io'
    b'YTPFCLPDuDN2L1dZfDM4j8dmEhCx9kFHysAgCMu22w/qHPfCLMdVBJaFW+yW7jojnLue6yUXaQtsDmkq2ElRv+8neu+SMEKbqn3H'
    b'Kd0ntplDvgZUtjXs1zFv6DwfoYbBKstgTjeGGHYoDYPdQRqOs9YC1Q0zMhVXzKLoGmkNAWr2DIZWGgvQcADa3zw0aQXVl9y9T7Ua'
    b'wyOEOK98jN/vRFNQXgQPZbgO06poLDP8CJqB1qB8bIN/zcOO9aTruN29/f7I2AHK86Kfqzx7UwwzRKd0z2/5PdXag6s+bCp0FGhb'
    b'3EOso/BvYje8nKcv5znMIDTyS0mbUMNIDlaoyjSgocVwUN30xjBmg70iQem7zfAwC8zb0TXYjETe0BCcXEDnk2EwmNfPz8rVv/fw'
    b'A+2KqcrKqrvyrreACDdpMTTTgtzDp60MiErXOL8QBgydcCDjXRfPpvvBjvNUq2cYFKqXZ8SnIb55er8WDNel1bydZygyGqCGsVSN'
    b'krFuMaVFw/HvK6jC+j8MVZNhBIaxGdoDUHpMBdLL0pM6mfT7GS7oZ8NQSOkwNxpAMfNRhtL3uHdPvX34IyAgdOwrLoXKhZFVdZxI'
    b'MyH6v9NDj/CE1DkWn5EPA2Cxqxlajs7hIn9W+QaK/9gNusa93AvXRxhYMCSHJ7RH9tDIEZ8y2kONhEaMv0Ixy0FDciO6jKDQcdai'
    b'QtGg3ZBRuWOFqO6FtQXYCTB2Niw5VxqGv9MWKA1ORC5Hb80QKoZP+h0CQvQxBsrI2BkNAokQeiqbFrAV0bWUhsfpQe6DczwDhNDw'
    b'87wWFQg2rC6ue7o5AUGZBIOo0BjSb90ndqeXhnX9jAkD6q8az4s0HBqQhUODRiHaqfND7210nbt0HXaVLvwj9D8WenmoMMMrFCcj'
    b'q/xMAbKakghN+vngCRsEDytb8u7sSUBQj/JuUV04VRG7Ym96RzrXsN5F5xBWxOzA0Mq0J0u50dIYOhTTucOCBSJDiXC7T4LBRwjb'
    b'CzNDtQ9jMuYBaDhq0C/DWCVBEZZ1/6Y33q/zz85mI0OAiRmJbbCylXOT7gmmP1rqrek5U6QsNJFCA9LvJCBuVhQQy6kXQgh5GIFG'
    b'srEd05PO+1G+WZgm/O5C3QtBfxBECPIGjcHEO1hdUWPKyOgM9T6Eo1uuRpfiN6QGl3woGI7gdbdqVIxbVtu3i2B+BBkGzgOihuGR'
    b'/iMgmEH5tArDUF6EHeGQaB+CQcc5X4+ge+A58HHhvq6XNQZR+mZoDPi65PiQGfVDDQuVmUaIyhwzHS0aIb31djEORrk5d6zRPcA4'
    b'zBS0ZAq0Ed0rS6uXtdMARhW+d2ZtGEaELweaXfompe+Dj8YqUS1OVRkZHaGGhnMTY3t65GseboT/BA3SWgUzCWgV9FjqdfN8el3Q'
    b'+2UjJewf+IjgRNbw/v098BY9prSXlb+vwDAZGQNDQw88E1G5UdMbejB+W1jQiIn+tFJp2Ze/D+j9ETGMbfaIVRFBgy0Iwm+F3/7P'
    b'Dlm7RNLgslDOGBG4AdOrMfxInnnRgFNjtuDAFkDPt1ppxJzMFvQWwD9C7+c+CWAWZKGpsRN2CIIkgEtCAh+Ok6J1yjOvtw/IGHEw'
    b'jlcjZRqSOBQYxZIhMxp2atRu2HgPMgxBA3nOBs7a14CMC/QOYns9CQV8FhC0MQvhd1W8P94nR6Whte2gjI55IVXGeIGxrxousShw'
    b'10ZYhGHTDb48Hw8xE4LzE05aRFJ6lt6w1XqKSQDqv94FtgSMuWtFoSWIIqQb78jvJwzAJaGAEZjweBiLW3qfZmSMHWjMoiQsmIdP'
    b'sQ0LRuAII0A+DzMQKo5ZkZXqWVnjsGTsxtbTcSrZ4wN7zbKHp3evYpjFFOwNhEESAImUngjBieDYq3eADaLjWpSMjLGHGjlTj7h0'
    b'Mz1XqNK4JXNswyhlZjkuZsER6HUWQ+k3jkHfEJNJY5kb4cF1safoHnBrfkz3w9QpXpTsB4KQC29NUcMzlZ+V509DL5VnlW0MvURZ'
    b'U8iYn1Djx7eChVcEK4GZmLO/IgYJg1zqWZUWjln8Jq2kgiM0sGWgbeDOTM/MTlObRetUL0a+53R8QmVYrcliLlYzotHcjXMUxG8R'
    b'y9Ejzf8h8i0x4+u2wr5CfWx2u0b/N4oQVgyNiNfAfcSmOL6/BhsCz9XiGbh/hmB7dB5N6dFsvM3IaAExySIxzQNiFNRpelB6XwK5'
    b'FFN5ZYZrJs7BfPTGEPkoK8IvA49KtBVmUqgTpoQY8hD/gF4bIZPSIXp+8sP0MDL1FEzONRKzK33G/ZAGpftCQOg/QoQNjTAwhkDQ'
    b'ueyrkJHRK5gVYXZDTPSYCC0DoUFvDSMTCg2GLXwuOgmPZiJfFWpVtkwpH9eHnMZwAmHEfSLk0I5e0zM8oTz3TKrxNSNjJMAwQMKA'
    b'1YpPITjUE78BE+pIbAWGKfTSqceHWWOIIgohkgRJOnailN+MjwaAAZV6qR8hxdDiiK69S/dC7Ae0gmdErPwc2jLujIyMXiFmpHdG'
    b'ZUfzEGM/IoZ9UsTWe9gN1opw/8ZAuoUZhU6kPPhzEHFrrepCEL2k3wilCMrLdfR/UfZazMjIyMjIyMjIAFNT/z9vCxZX3nPkkwAA'
    b'AABJRU5ErkJgglBLAwQUAAAACAAAACFcOPOf2ZQJAADwHAAACAAAAGZsb3cuY3NzlVlZb6S4Fn7vX2FNFCmRirpgs6ORRpqfcTUP'
    b'BuwqbigoAZVlovz3e46NwSyV7n5J0d7O/p2lHy5tKWpH1u0b+Syr/lrzjzSv2+Ile6vK4Zx6rvuYFW3ddumDKKUvi0y2zeBIfqnq'
    b'j7RqzqKrhq8fD9ZDR1k7V96Imnxe274aqrZJO1HzoXoVWdW3+AVL+ktk7avo8F56rspSNNmFd6eqSd0sb7tSdKl3fSdwtCrJAw2Z'
    b'70fjhtPxsrr1qRdc37OcFy+nrr01ZYrLvHZO+Cua4UnUdXXtBeED8aNH4vuPhwfP9XzKiXsYOt70V97BQcKSx+fDN7djvM3gtht5'
    b'CfXWt324XVeN4N182/PcUpzgRu4WHtDDy6Gbez4J1Hfkll5EUMnP2ZWXZdWc0qLml+uTF13fD/RIX98OzL++P5NxOVDLUQDrPsV1'
    b'Jf7CQl8/0AIFvx7wt2qut0F9tbfBfPZVKXr1dREDVx9F2wlHWXH2BFmL94zX1alxqkFc+rQAoUS3NTcQI5//u/VDJT/gJTjUDClo'
    b'phBOLoY3AWY98St4E/Bq7EtcYonqHWMQicInaGLtNfsEz5R8Ts4yakBSGUipfbSv/hVGm6EiEaDaKEMa6sSbqE7nIQ2pm9ViAMkc'
    b'5BmN4BxdPxCXDA3qnPUx78i0alFn5HOkyIs8LwqLogdmWd0L9PYr7yoOv83tAlFTpAPPbzW4C/y732HAAwZmgmmaCwk2QsJav3/8'
    b'Ybv9QxQWQrIxbtEpRvIqPNp3pz/zEqIM9R5DSD0EYV6UxTqYMN61Up1OXYezmgnlMz+z8toeucf9Mt7aAxzhcIzR5N7GHEGwMYet'
    b'DM0H7DRpzfvBKc5VXU7mSJIiL0ODXsnj5k7KJby80OIS+Ebph/aagteML1F/Vqi3xJvi1iEA/I30sxYZHj7SY6gJAxJcz+RzvKmF'
    b'p0wFsQptz7/j8Hi5AaW23YsFozwHJLwBaFZNLwZQs4XShjv8njD1teqrvBZAocLIdcQrsNqnTdssaUDk51Ut5tCfTyh9nVSGkFUN'
    b'36CnW/eE4KMPKITpLYjp9zhGfSKmD0N7gQ9D59RVZYZ/HH4bWqdr38AJZbc2oKZBPmshQeyvBS3tp6510OJlLwchFGlTICwcI7SE'
    b'56EhLmB4Tdkdca8XtRxhLxvE++Co5RT5WAU53aKUYWHMZK7tNlbumOCbA3zLVUSiD4KL9XBgNKIKFpN6p7QB5wiEEhl/50hEmUYm'
    b'/RUWaCPvc52e0YkOdzZlW9x6Z/QuEHCWa50CE50BPUo5i8rSfPn+cwZv4Wk7w/ssiuPQ7DitlOjn1GCQsi6YVMu8QaiPS95C+tIW'
    b'HINNJ8wQkZ/FaONlLG62MecpxSxdFL4A5uwsaKxWuDyYrGbLErLAi5OVOSHv/2KxQuNHQilUCZRT16egOM9jlJKQQrFgGVFBAUFY'
    b'jxDWuR9DDvTYYQL6xA8DyV2xUFL/ejKKCr0JPPBzgYb6zujHto5H4aNY+CI3Mo6LjIZB5P2umF7AGJOqNstppMS0qf+35ANXfogL'
    b'RXsRf8rmH4unw/dnr//s8S9l4SZyxX+Y+KXPf5d/sE1EC+A/8mLqW/xXrVPzXMxEhSsi6W+TIkU0SlRSDH4hKUKJwKBEeTuDV6pF'
    b'AX77BgnHxArIc4PKdCySHIWdiLLGc7lI4pIvCvpbBZmgadVrh7/bBmv0/jAtbXn25kSuUtk9bu6xssy9RkGhjPaquHguFJNJQd9W'
    b'VQsVsj0VBtsyz9Ms35oKOFZgG7guwZrlPx7pAbYhK3SVNNwmUR4XQWaLpkrAJSnX6AFLOMdpu9xIxbAY8piq9b3EVVpUgQmSPamT'
    b'E2hZK9sM+y+YvATwopniAZEGk676xWQD1eNFpx3su54cbEHwz/NPke5u9YDS7Bam9yoWB8LlFwLr8BD6EeRCGix6rNBX0LfC0xEl'
    b'uhzNdacgul9BrUulESWvkF3FXvGgCUTJ9D5+bjH+Jy1Uti6jx2U87pRVJwpFFTzsdtG9Exag2+b51zCKQefKsHOFBML8WPehhRfQ'
    b'kjBq+lBOQrVe0tCnJFZtckiFb/pTK+U4WGi4qtR44EHEpEyKg15TGYfSMpYFZwcnVotUZaYkCV0pWXgYFwN1VJaFDFlpq/23PMpd'
    b'KX+qi7Y+u82a9IhMYM4GWEF2oJmLpTzoXQfCmDjHSG0rbmMQVYbjtj9eTZQaQIcyzJm5Gpp3mZLSLWJRJtFSym0nck9ItnYxI+Vs'
    b'f6e68JPYeAGAfB4LGQQEJVhE01FhqPWCglo21Y/9y503TZDaj/kx+o7rJiRm49fz3A3FM1yYGcOdADBFFXSNMrzXN7LdvjHEFLku'
    b'yZGs7LgKp28GGzmHQh/uqlCzJypQOZlM9H37bhPeSTPhN5l64i/X6caWWCUHdvTUwEdNRzRn6q0V1UWyi1zdr1htPyZr8hDluSel'
    b'v9YNNsdb8uPgJMSUu6lJmDv1+RGPBRfrJ4eubU47jyZYdKv2d1PmzE/yJAdsWMBxf+H1XEblrGBlsvGRRLkIegi2qNsJzl8v4gNY'
    b'vIie4MtDJ/gFeOxa+Iscvwin5P15bD3cLzK0exsOoOIXvHYREBxP105I0fVOJ8pbIUpwchXGTevoHdEU4vlTxYAeF5BP3kB0qVMz'
    b'G8Ex7onuoEjVyKpBI08HHQgccF5dBKjvZ3tzyhrjAfPv55nNub+NXNQ94U1Jni78fVxN0N00n8vJBcWK9GvbZFFr0ETNkW0PPkbV'
    b'17IctmZm3ripykR7I57e3O654x4WasvBxd05kWEbqgZrhmCqhuQYPFrKmtQSuUotPwi5N+cem3BPwT6mDU9NiZazNRRy5w01PB2r'
    b'x3E+Mmlbjxp3ZB6nccudjbN/My9bDnoIuTMm2zu2dA3mRtO4wUzNzEkzXQI1rmdL3w2fdDOgU5+vq4UgnB2t4HXxhEUJcaA28dUg'
    b'StPbG0XpkVE2TonMBEo1H3ompW2sFszIFBPgnQmVqhVNXTat6gU9ulKrkFWuWKFNEy3D4sQXEldEp5mYoR7PCtxM7++NmBaZ7bvi'
    b'EtNOin/G/Lc6g5GK/otxvVO2Gkdnuryxh2QIYUNxtudNrj0yM/93YAm2372THZhhFsywlXrIXrcLtFdRs70yAtGa9AxQeqRD7Snr'
    b'bkUyDpD2Eo6/tDvZ9MJLRg3cWad1G7oXh3Yv6VEMEPQpFR2BCg47NObaaxdOFgl2rbkdSGQhlgOfu3g4zedU6IFI2XZgZ8DNopXc'
    b'ywHhVinaPSY0t7zDSKRAakpfMWAUIPv/AVBLAwQUAAAACAAAACFcb1OR72kOAABHIgAABwAAAGZsb3cuanOlWeuP28a1/96/YjJ2'
    b'AFKiuHyIeq3pRRKkaQCvc5EU/SIINUUNJWYpUiUpaZW1gNx7nYvcPHDTAGldwG4dIH2gaFE36cMB+qn9b3bl/6FnXnxot5u21+td'
    b'kWfOe35z5sxIUVTk3kZn30IILzOCsjwN/RwffgsIfhJnOcpW07tvIRfhWZ4vBgcH6/VaX9t6kk4PLMMwDmAc2CV3ssz9ZE7ueGMS'
    b'ZSD1xvht4ud6kBLyDlHOQAO++NP7Fz/7X7R78tnFh3/EGgrikvbwC07Lgbb70Q+ff/p+hW9R0jjfVi0NT6PNYkYt0lAgmN2Hj86f'
    b'PsADfGxayPb6qI8MZMIvPFFSZ9WJ2sg6NjvInjkrB2tC7tGD3dcP//rn3f98fPF/TN5GZjdyWsAHP72WaRybDmrP2qs2DFnGzOwW'
    b'sp99dvHk51KmsAk/PWRQo6ZDFR07MDqz5narD2PWvIucmVXoePgrYdcE2bbufM/xLGSBIqqqjYxVX3e8Nn2iilttrrm/6s+dlmnO'
    b'7HnLBu8KfSlV1aYhtFv9WQ9i7h93QfHMNCTLVLLM2pEN8UGYJsTa6s1syTIWQXV+wBg6LTvvIPYpOfKF0GJFDnLuWDAoh4KYDkHQ'
    b'1sxsU2edlT03UG9VCAcLMVHtO2CkPzN77/Cg2sBnrczCSCz8sCKagW6rP29ZqMtmBl4wcG0pJIJl7OdhEiMSKbk31ZAfZRpaedGS'
    b'qAIgHDVhTuaAmUniL+ckznU/JV5OXo0IfaOiDGEIhQFSQIfKBHQ/8rLsrjcnIArUkoVZQC+4KF5GkWDOyWn+ShLnoBDYGQcXSEm+'
    b'TGPGRAnbqt+wqF4Vrnt5nmb/gtd331LYkoVFVLgfJKnCRYcn2mqEkkAuTBBIQ5Ip3IpwOSP5S/Aejpc5UU409BY8x1Nlparf7HkI'
    b'dpQTsql7vAh9cJhHhWnF0M5WIVm/nJwOMEW2BUuxjbUgjKIBjpOYYA0qUXJCBthfpil4+UoSJSnWMCe31uEkn+GBqbedghaFMfE9'
    b'CqU0WcYTXBt4OwnjyoiXhl5rFk4mBKh5uiRbERt4qnuLBYkninB34YEl7Wwy4CVmCMGN0P37ouLo0y2kRaYEpGVGeOBpPIHAlZhX'
    b'WUFcAekYtOpZGCsxaqC+qXetPmoi09Rty1GB1O7ZfUt3unahe4VaXCqIEpjPFVjdlvUvXs5LQ3eX8zFJlVjPk2+Hp2SiWHzqilma'
    b'Qh4WmcImQQsAPcuUZFs5ZwzKMOK6Lg7n3pRgOVLM/XCI6Wzsnvzn7r+hbv/+wcWDT+D9TTzShlBQNHzx3te1kdfYyJjKfPnb2sjL'
    b'eDTiud9WEDMOY1rNY7KGoBdKCWQkkBxQFEvXS//EbkDjcwOdfdLJwudf/RF2kvOnn+JDwRkGygvUij7zMoUxAv4ZAfDPCdpwpEp2'
    b'NjKVI6q+WGYzJdAjutOpVf9Fhl5KU28DG18yV6iohpRhDCWjyPZIdW9zSo2sRySe5rMmPn/6CJdUCl8Fo7/+GWGV+1RbdQDXBXDk'
    b'mRJraJ6Mw4hoKIxhK4aFK5Nz2bEzbmwQbzXl+1oIHp2VyeFq1GLGFSVs6o56EKsNu2OU6o/sgeV0R4d7ACmGzb4z6BkOJKBUYPUM'
    b'OeeXgwlCAO+1kfBJ9qEskBRAwtmOhmbP0EzbGA2GjgFPbWlDuFRNktBcKNbnADJleKptRhpHTyUZsoYRn2TusIhUeEELEzghVaEj'
    b'NMQ3PKfrBT6g+0bf7FlBQJ+8dicgNn3q9rtjoI2GzNIIDaiI0yP9wKDDnY7vE1qlbvTavhc49MkxSM8nhYj0gVb2iOSIljjXOKQf'
    b't0ybfTabqgxA+vp2mEPGXAWqkmJadpOyNewmU9kw+2oLpqdhwc7hKnSo1VEPOoeFDmoH9EBNlXveHlJKc9Kg55YwGLTMwzoD0+QO'
    b'h6fNvGHTzLOnvrZpeg3F7jV7De6wCiN8sofGqKmctooXtaHbBshYliZo5qgFwmYPiJ26XJ1rNCqd2UKfAL3vv+0+OAzK9S4LgFoH'
    b'n2xDOs9GFctstq8Kh3nb7tIM2GrpHlVoN01HiFQlakxmtxbI3nxzuLvSVwHyxam22NDyA3uGsjhVmxjhJnveqOrhnoqJi49xkyui'
    b'WcToFfmqZ1HoE8VUZXXCag0WDJOu21HF0uEl894tuqEi1kO5OIhaXgDRTKNkjamxm2eTLUZ846ZvbHkVFL7vu9jBKFl4fphvXKxb'
    b'Dj64fa9i+wpz12guFN08kx4f6b3ugGZENztNQFiDLhi2pvhSgcnsmqp6ya2KBuhMBrCpb/dc++fTIvoejCj9DqvTLjYN48osFTDF'
    b'NyaO70BtGUC9CYJx0MeXvDT1nlPQJl428+iO4GJoN1C/q7OxTQR6W60JibzN4OYZzUWLJoHF37TVhqNus0NgCFPCqvag6kScpHMv'
    b'ou0WWUEpJ/hyGhDLw4sWZMK4qnIErm62m3qnzXJvmo0y/U3LVKFIu2YrOLwktybhdAaYH04bUFPsxhR+AvYZwGcAxNFlIS93vdMw'
    b'4yuiWC0pmSwB30q2nGsLtjvCU1MYGIajxmJIpUaaUV02+/Dzw9SPCPJP6Tx5uWJQ2Pgb8WbSt5S+MLh1nGYdas2eBTWua1E22h1f'
    b'CVy9t5deWQfk5zUenRbebLgn/esMmSZY+gYFtt6+pOIbhUzdcaTUDdIN4F8tJrGF37s1FUzskHD75pkIjVcgrG5vHUxv35OtRUG+'
    b'oscg0aToA+p9xdoVDQW0OQNYcYY2kxQLKNC7HFa44ZTg1g42bAkP6BKOSb5O0hOormKLPKpQW5yEq5x0hUKzrcmz0T16Nrp5tt7C'
    b'n9n2nraAVpCkK/JStoBV96YHocjj0j8+0Yg6vsxy94rWTzjmQKRtp2gDRdb3sEIhSuEZ0urXWJdALgd67Y7amNVB3W7yMbNHoVxF'
    b'cviiDRWrb4yh9aEVa+x5tHbVizKvwzbUYbPBFTltWnspPGoTjOhc6GEck/Q73z2+Q0/IEDScqoqGUnR9NDtqU1Dbkhp40ATUT7ig'
    b'7xJyknSs1PGShe8QF3BSTTdwhbl79YG3ZZo9xP5Ydof+XjV7WgkjpgvL6aRd2NxLT2CXwOXpnlJDaADDW/3OYQit396BCDqZBjs8'
    b'/sfrB+2eBqeZqRu+2KPVV4OpgtcjGkbTGrAPR647ZqnplrvoMZ8QpstPMsVTG6lK8VlQ6aGWU6PLvAq11BlYuq1eKVUbr8GADujd'
    b'gW47bOqrJy6WoHLi3b0qUeyTN/pWP5hM9vdDvUsLCYuUlY8rpQtmqFNFMaOFy7QqBnp+3yD15qRaMWl57VTYux7pwA5dYbf7lJ06'
    b'USS8ZRoAF6vzkmmaiP7yq8BWp4tavd6xabSR7ewNdnvwvxr4eEwXVsVQpyjSLMp6gTb4wm6x4MBpqyjN4wkcSIJyAsRCYTNwaalA'
    b'UzcmUPqgi2AXwhqAcQmN4165Tb2FS2CZTMIVrATa+iQprYIoW8xISupjnIZrtY0eoBlXtvDiUkWLWcZa6UBNKkg95mZdv6RKC/Jd'
    b'XgpRZnqLgTUei54vVK1iG/4fYEGB7MfTOm9TPAWx7Bl4QFI9vwsQNrkW6KQirrh2c44O0O7DL3ZPHiFOxlIhzadUx4qVxk2Ut1SU'
    b'49JkTVJvrfj5aX1y0iTJ3eKicUpyccv48ub1iYJZZlsB7d2Li1LlBSpD71xeAG16uozlFUI1+fzmCQYrswN+RmHOH5P4Df5NwtYF'
    b'LVXJMF4sob8TN1jU4eooT69Lv2gwtCCmf+hTDk9bgdhlrEOBpfdoSfqq588UZcP2PC463BwplAW22gn0eEf8YjsAPAzqdHZnnQN9'
    b'BNW26sLcy/0ZmbilIb7VVnkAKyRiwAvC6TIlHHuMKjPJXupXsXyXYDdOWNu7oTvCu8d/uPjds90v3wW/nr/38e6DL55/8AzT093F'
    b'r3918fGz3eOHaPfT9y6e/Pz8q7+g86c/2T1+FyD06PmPgf7k0fNP36cczz/6BPCFzr98Clz1ZeaLdQouwyNbJHyteYs644yx0e8g'
    b'GGqZdan4+eNPLn7xoM4/J7m3t34pCVcA0WR3X8Jb3BQ55rdkUlcJ+5lG5Ws2poD5WX2pM5KUZi9SnneHHGli9kR7oF01xPqJmrUw'
    b'qpvi/LSmJXsjyTLnQ2L9XDfll2aczaa8SR0U788+F1ed6mFynT58/uW7u//6DTp/9vTi88cUFRcfvbv7/Onzzx7JVNdxIMIuFg69'
    b'C9eYMl7htAmkPYxGl+7O0mR9RULK+wIoG1xUpax6HuZw/uSUvds22KT2oJJt5uOELhs6Jmew+BpCrctfsVWEicyHuMsVl/RetM8Y'
    b't1iUopyXZxPwWJilLvD7XBCHggvTKUaASd4Si8+9b2Bq35yq1Rxzvy4ndcz8g2nN5UrkYIJUoLGebxaw84vRw7E+8XIPoEC/PViL'
    b'2uqeFJfb16AkEusPi71reDJi604UDXTx1R8AQHgv0bCDLSGDJxSvUELv32dPUEePxDaG5be5uC5IC2zo51BA92UX18iOBWaw2BNx'
    b'kzvA64YoQbuH78PagLHCxrXxT0jmp6EodMKA+v+B4z4YfwCdmOwnWM9SgotmWT0EhmrfURpZxnAi0Hj1K7+hqKHwepBroLoqOJm8'
    b'ugIk3gmznEAbrWA/Cv0T2GUAdcVefKSzGJIC1OM9SNeKaBhplxpA0f9pSb0Vy5Zjlt1sr9eD03BW3yrC+Ltsnv9BKYS5fvO1l+mB'
    b'ex3GE1iXb75mf/97r7/1+ht3j2DrTvLEB+9ZK3//vtkx6O74tx9/E/+MXfmAgNVTBxVT/Dulst7SJQItz5Vf5YhmTwZ6xbRiTQS3'
    b'30/u/vRIGhT1mhVlUawLAPCGQULAW2iFMY3NizzaQnemp2QReT55ZRZGk5TECpMtbknKXHwbioV7BhwTkg5oh6jVyhS0VFuVfjf3'
    b'd1BLAwQUAAAACAAAACFcVQAs9+ILAAB3JwAACgAAAGluZGV4Lmh0bWylWltvG8cVfi/Q/7BlXlrAK0o2HOSBZOEGKNqiQYsU7Wsx'
    b'3B2SWw13t7tLWnqTXSZQLAeRHcmWXNGlADmJUgGlLdlRABUF+lPyyB3+h5657c7eqEsfbO3Ozjlz5sw537kMGz+xPSta97HRi/qk'
    b'9eMfNdhfgyC326ytejU+gpENfw2j0ccRMqweCkIcNWuDqGN+UNO+uKiPm7Whg+/7XhDVDMtzI+zCzPuOHfWaNh46Fjb5yy3HdSIH'
    b'ETO0EMHNlSKbqIf72LQ84gUap/eW7y5/sKKmR05EcOverw06fkJfHNPJAT2cGnfmjzeM/35n0Icn9N2BQffPZ2cbRvxuM/7HZwbd'
    b'26Tnh426IOVciOOuGgEmzVoYrRMc9jAG4XsB7qiRJSsMfz5sDt83by/ffn/l9rISYBFph3j3b0ToIycw+8i/ETF8wzciRC4i66Fz'
    b's736AQ7hfFDkeG4lg9AKHD8ybNzBgREGVrNmowjVgTD0gqW/FIgadUGxkHrohGzN61M7Ljxi18I3oPUDzx5Y0c0W5mIn2r4+Pber'
    b'G8isrOr6pEpY00IhvonICQO85hPk3ERr/4fCkH+TTWdMeiF5oy4RstH27HWFmMDHIigMwV2cCLMR6Qa2M9S/OK6LA/EJPiL16b4X'
    b'2H0UrCoPey/Ca+BuKHCQSVCbuWEp7s33N0E4p9+Vew8BqkPwMW9AImz1lny3C1wIQCkdHdAX57PTi/nu/ux8Sjcn8eMN9vx2GziE'
    b'UeC53QK2Ntottkyj3mYaEHMadaTEd1Gytz6cM7xmRY7fjehoDELuxMdnatN825ldMhcxWRyBMJBu2xoEAQ8CPuriWmv+yef00dH8'
    b'0bkRf/tN/Pl5KobO0OmzyTpHMdKi47P4X+f0642F5MrsMhySwdbszRQUaMx3z2Bb5RwYIGeo+QAckVIUKMn0ByTEcps9x7axCzsP'
    b'Bmxe3WmpQLZ1QJ9PNW3XgVQ9twdR5LkGC+XNmnipGY4NcDEgBEwVY9eMvG6XwDJy4b8OHByZai5fmxl9iBkVYgK16GRE35yJ44Iz'
    b'51OFFdfBjBPbxwF7ZCeueHcCCOKawTNJiIdsMwSPGoA6Aw/Cfk29SSp9RotuHc2f7xlCxfGrCxHBT+jeUfxox6BHT+jLT+KtzXjr'
    b'aElJoy0G/rMa+siC7QqFKkVlfZMdicmGHPCL9PQYu0ZvhXNi1mbydKHM5norrXR1Rcvp+p4NdKidbk8b0Z0iz9QAb4wfvUrFqTpe'
    b'blSMKQiJg44X9JFr4fxRCjuio9fA0xAOmDnKq64QYNuxoipDgbOYvJpNnyYJVm4FXUma0fDXEPNYyrUGmZ7tsLdUbSz5A3PJaU2a'
    b'B4DS7PWZQUeT+d/G2gnyWZyj0/cHEQ7MjoOJzV0W5KPfA+mbvfirk/jNLghAQAR9Ngd4PgoPnFeOdYu+22FOGU+P6dZY5xD6xIku'
    b'pU9MhCjBCral8+Q5Ej8JcjXWHOXMzAIFxNMWEGnUJQuwYX5SZQenWaDJAVodH/cfH7k4FwqErWfsslbuRbADyHlyxy8MDsBXMpo/'
    b'3qaTXTreM+bj7firUS3vl0pYFXstL8CmHMz4mh6gxWdThG8JC7dbYsn4dCTFB4O+3Wr40oB7rPiB1X0pQVaO7AK61mwofhyii1KU'
    b'uo+iwFnj6iS6Qgi22+tKW8iCUImsdYVaOkOGgHc0zebnalub7M73d+MvRrC7O3ke6niUYXKxlMqTr8qqxFcFxHl9FA2rYu8Y2FhS'
    b'TZUqEOcqNucmQSgnenK8zMqxbQKaQX6Un5rqqsi0RCmMN5FakXwFRTjoQyq3XmSvIo0dFWAJlATuZ9uCn2BgauBk2yV6zPHMQlQZ'
    b'wwSrrsQuNQjJiocHoTtTnA4kR9KgrsE1nm5cxhXijcWN6cpsX57M90b04JuFbIErIuSqPH+5YgBC03/v0GdnC9l2VhayhFGSt8qS'
    b'iRlL5QYImh0WDDo7MfCsNJ9R5svplId//LsPjdnpIURMbsMNyJJcnboNRR7LUc1VDIcYn5zRl0/owYhBdPxqD1wV5ldtjPNKV1wX'
    b'nglrcj0bP01O5WeSz6KtCB5aJnnZVAZi1mpYnkfz5VaU+Pz/5aW72feFmytbEQUYlcnGVDHsCpgVqCWOzmD55i+8tWZt2Vg2Vpb5'
    b'v5rBa034fi/0ATc+ZjUn1AUeC5kiT4Z6rgTq9GMVX23MqtK2+MwOUwz4HEbZO8Fd7NrlIrMNwnQudY4W0ibw0cMD+g4i7AZUIkdQ'
    b'Dxr02ZP50006HsnmGj24gDkyA5zvAvJ8z876FkTJ8wKxJAFi+vKQjYvJaVLPJ44mnIRnd5wjD08sykM1lJYHkNrMTie3DKhgZ9MH'
    b'MB2i17YkzlswS6/p0UameoCdVqnER1Eve+jdwLEhNW7WPoJD/BUcIPy9qx7gf/m0/Cf29656YIfNn2r1qyyle6JaDIh/y9lUs+gm'
    b'p8cIoYoSTPVBIG7Uu+VGWwerLTP8KzvE2qUuuLzQBVcuc8EcwqwphBG2aLDqcOtt/GpShS/luJUDUOElZgBJp8RH7mTNWoqdBt0d'
    b'xS/3DCiM6eRBrXXvjx8q0VX2o/tbAWUZuCazhoiIWl/be2lEKBurrPw9H2p+mbnIDEycCgp9zx/4zZrtIOIpZFFlVpLtiFRTzmnN'
    b'9y7iL/bnzz6LJyesuz47HdGHU0gsjPj0DFyqpKYsT+xK0mG2gp5nZVYuwT3P7Qx4ZlmS4MoCP419+cki6rGs2wBs7nl2ooeW0mV5'
    b'g2QQeR3PGoSteOuf+oYbdcaslatqpTRQ7hOcF4SNXXdfjBfvMzYi2FzEcgv2Hzg3KI0dveUxN+DYK8EVZvSqZgh/ETPqjGM9Su55'
    b'9CVlSzPnL1yEhC/3kwysy5VlduQNIsvjdzp+2llM24fc6NX1DGSDW28TR+A7zHPpuJdy4SiQ4cL2eI1t6OopClC9jQwMLd5GVL0N'
    b'xaWojOI2YKhwRjDGTCw7JmsTmY8wkx0QxPNUkvNO5gxa4yZX9C9sAogm0ZUaAKzcmezOpk9l2jDfPYbjk9lDrmuXK5rFKsxRCFoH'
    b'hVaV744L9VKYw4fLy/vZ6VuQzEgElOV9S6YcYB962sM6krPX0/ghBIPpDmtU0r9v0K8f0OcnsjvFp053Zv/ZAaiEXIi+2Fmqbg/k'
    b'RER9n7A+BasovSAsgILsRumigSpH89E000ASbDoOWdzcyjIV3ET2VcLNsS/nJBE17f9y0tQ2AocXom3whmwIa6XKrQwupYrjAhIH'
    b'kDjM94BKgg8KYWbStfZYQRhG1RajDNxCgV3TTZ6ZkRgUNu4MWc/Ug/K6iON6LgBY4CNgKNOY9FqAcTBtLxJXAIUesWqzlmQ5YMJC'
    b'34wD66aLoHd7QXkZJBWjwB8ZRWSPW+ZnHKFSzmmvUGFYsa2zyLIhKYx6QmcsWCfIy6/rZ2826MMTEap93ebU7QD3H824AjzEiORs'
    b'qDSQtwRvWTnks5fUhMR6XMpc66poVNyKKnrdC+AyuRe9Cl5m7pqK+FiZBiaLtJG1WnH5I5n98Om2kVlGQHOxma+UJC/CzbRrb4ZE'
    b'2GzlnQgx0/uz/DTe2gtFugTFj4mHoFd+p8Fjp3pNFs7AYUN2tbJgyFqZs+8uAKGTo1bzdNJCm9XqmW2PG+d1o8d0n5edPBWBkvTJ'
    b'tla1ii613i8WS7me8NJLgkJK0Ed+GbqVpNuKjitUBID0bkW8Q0nrDfxceBbgH397HB+OZUQpWTGDjcIY2pBIhemddnEil0RqrSR8'
    b'6ZGGTy2NM5mVUVeglwYInBLAOXcDTcdQr43kSvmQA/afAkGel1u4gI8BscaPK3k91SqES86UL6D6/4tjFutWcC+5CsDwPl4VuChM'
    b'yzkzT6vEHbUUW19Au2p1PfkTCNAp/7HV+AwCFE+A4OXF8Xx3L54cQYFs/AYN0R/4XP714iBJghIenGPHAzcIVBCq/n0Cqz/Lfv2g'
    b'QhUS+1mH6s6FGHrfZamH+iVF0L3zZ7zmY8g8sBst+eu5n3YYiqBkanIr/XvO22AW8OIMIDL+8sD44dMv2eU8Kwf5NtjtOLsT5w88'
    b'Rwe/F7+y+x9QSwMEFAAAAAgAAAAhXF+HX7SZBAAAVgoAAAwAAABpbmZlcmVuY2UuanOlVktv20YQvvtXjHUISJuRXz1ZUYIekh6K'
    b'pkYS9CIYBS2uLMYUKewuI6mOAMNQizR2AaOIErWQWwdIi7bwQUjUVAf3D4n0f+jsgxQpG0GAAo69nJ3HNzPfzGZlCbY6vB748auT'
    b'uDeE6HAcvRtHhxN48NkGxL0LKfzrj+iHSXzag/inSfT+AKLTi/h0HE2Oo1/Po9/PIX71HX7D9J9JdHwQvR5CfPTm8uX3l/1hdPSm'
    b'CEsrC0Yt9KvcDXwwdr1gx/ZM2F8AKISMAOPUrfJCaQEFqRp5YnuhzckjSojhBw5hFggRYcoSwCMcmgFzpXoZVktSWgsoGKVSogRQ'
    b'DXzGQXhAJemoklhtl7SOWwMZo+gRf5fXoVwuw5oJlPCQ+tKospoqr6wA2/OITf34dADTt6P4rB8dDqLzcfT8BUTve9PJ6LJ/BlH/'
    b'GOJfvo3OfhOVq3mBzTfWZXFO/0VNURntMZPFFzavF2s0CH3HUOlWdPhtE26pBCpr23BHnda3YVOdNjS+7oL4l63kLuFblDRtaotP'
    b'o4HaXlIeVZwmXmNs1ZgiNv7rh3fvP/zyQVFc0KBKGAsoq0hLKfucdHQ4UblFITKB12nQAp+04C6lATUKCW0GEJ/14rcDwZTpu178'
    b'bDAdHUjOPP87OnomClEwlTtdceGwdCWRmut5Cr4F1G59lWNDPpPrUs4A/pRSu1N0mfxrZHw9fTrznJBhEckg/BZFfC2c0etK1uuf'
    b'TEdDPTnT0Y9iLi77vfjnF5f9P+ey7aaIZkFZ0CCq81C+rRgvEfih58GNG7B4P2zsEIrg77m+y7WuaX4AUQYLln14hmOJP4B9gGhw'
    b'IkgrSDx5bYgYJgKOX47j/gV8HGDyhNDOPOKyRvwhWNPxAQaNTuaKdS0vull2zGI37KahQlvw2BTh9zMTnS9eOs5SXMptBxp6YjvI'
    b'LoszqzzO7YZFITSz7JRkyGgpP67fDDlDT0K/WA08DRFPFuxJgCn4Cgpxju8o3QZxXNtnlb1tMxtY3smllUbPLcbZvaWDp+ZaXUmL'
    b'lDhhlRgG6rUTKAyWoQ1LCVhSw+iW+tpx7cRT17w6iVgBB1f2/x5GpSdKSRzUvH7As6qM275jU8f9JjUgjqoxpuXKtLIr1GjDTdWv'
    b'BrH9iotLdEV9s6rtESHQ/sVrwqoBJbM1ofbdnus7ks+FhtcszPgsDNSGRiBZXEkD5EsktNABacsXSh9vgXLt2R1Ckz2jL5eXZyGS'
    b'rKUeOshaVaR2yr9ENQg59ht1pVaxRdzdOtcs1B/zozIz5gG3PbRNrFLShA0LWiltwgYSp4XE0Q+UYI0KJ2iDQ2GWMq41D7NdUVVY'
    b'hjVZ12tqgc+bwrKp7Bp221i1lMzMeO9mzmkvVAmSi67+K3s798CuIRnw17ISknbTuKlTWkVeJPwH4uF/Uvbn/CjU2GPCeL5QHAcz'
    b'U6jcvIo7K8cW04JVQcqcP82Iq6tvX4a3oGa73iaop8BQkG4nmHDRElYPPMfsppM7e9rv4cjoySnlLrbUTKs1KE6lha5p8E6TBDVo'
    b'Yctwe8sxwMqRmusTp4BtUvaP6i7DXiktrNt/UEsDBBQAAAAIAAAAIVw2TjYg+wsAAKEpAAAIAAAAbGluZS5jc3OlGtuOozj2faT+'
    b'B7ajlio9IYPNJYRoRyvtZ6z6wYCpME0gC6Qujerf9xwbAzbkUjsPXR2Mfe53szrXVXpJ2rwq7SIvefflN8uy7aK0efrMoxUNXNdz'
    b'D2LlzM68jlZOTAhJ5VJe/oxWPMv8LJMLTZW10YoFsZ+EcuW5qtJoFaQ84L5ciRksZFnshekB0SVVUdXRC6ufFMz14czSNC+f7bhq'
    b'2+oUEXp++/Lbx5fftgixztMuzZtzwd4jfDjgH7vlJ1hpuQ3wLqeyiU55eWJvT86GbgM/q9dWv0Ad//y22Ya4dnhm58g5xFWdAm/k'
    b'/GY1VZGn1kANimHdv7drluaXRlBzqF54nRXVa3TM05SXPW1Ny555B4js1zxtjwiaJT+f6+pSphEeZwXQD//zsn3iRZGfG26x1gro'
    b'N8tzvm1WxAOR+xb+dBjxKZXLzg7E7lkh+bY+LMirx15d2vOlvYYe9cvqET1x/ZQ/A0qHMBoCjj0oNrFC+m2Qf0Q9YFXJOiv42wH/'
    b'2Glec2E0kRS2ElDBQf3XpDgVkX3kLN1shVWVvBgfj3nTVvW7WOg0xKzIn4FbUHMTJUA/rw9/XZo2z95B4/BYtlFzZgm3Y96+cl4K'
    b'1aKqZni7gTsXSKVgDZYDm1aGL1hHupmvud2J1c95CbJdVsQCmC4DAu0m/8WjpGCnM5ggWCDdkpfXjQs/1wex4ZXnz8c2CnbOAQ8C'
    b'reKZbCk9FLwFjm3kECm3t47v89MiOneCjuxAfxpw31mA5UlYKKaEnRHWIPu4qJKfB8mzcke/Bxr5jmMR0PcfZOv22j5VZbX5d1WC'
    b'BbBmg09CK8psV7HHKCcmDRoJoKn20gwU5KWQxjUjQDWHQJBSqlCnwpbQJEl3h4lAqCkQ6mhorbyTvoOS6zWAP/UQ4Dvfpq612iVh'
    b'xsjU0v6TspbZyAAQ9c+vbX3hX39YGp4pgMDlhMeA5c1ujiyFuOJYjrUHXlaBz70s3u/n0POmuXAF+x7CzjBXCMPrvwnS4CHLWLCb'
    b'8RAiD1m2p4EXhj3CE0uOmG10I5NyJw7Ithc8u7TVYfC3LC+KqKxKfmjauvrJhb3/VcE7QcB0FaxYLvYIWVlWQDIYttXyt7aT1uuB'
    b'9bpovVbDysZueJ1nEsuKu3yf+T3ICGMxIbHCIAl1hdHlYEoye8iXFp5XcoUgyLu2BuBZVZ8i8Qtz1FMA/m+TrY++L1ZzEU2HrdbW'
    b'3TdWconzBOLZr5zXT1u6gTy22bobouktypunXlFH1oDunK8/NtoCMRfo1x9r6zaBNro1hCgw/QFbUvPX7gq1tPkwTX9AbhmnDVS+'
    b'lAUdMSXsJW/fRT6oeZOXXYVhon2PtiSciqtftrYkaBZ8TydAQNpcF9t1KUlyBiIGN4dQBOm8gWRzHl46ykZSBj5Q12DcnrULH4wM'
    b'SxChUDmwMj8J642GXRaE3MaSOd3KyywvISoOmmJTmdErqvEG1Uy3UxMdvLWAiMbicAqyHJYZPaK2zk8j61dV4PaIxHYNeMqLHAop'
    b'a+t7AzOQZI435JWxokGBfR8hiZciJvHozC4NT/+Rn85V3bISKf3XT/6e1ezEAcWAsnO+jRo9LNml54FJbkgAJdDaAikU/Gm7W3/Q'
    b'8O7B3Q59h0wPhusPn9476IcCI+IdDu7XH3v/3sGd5+FBx9UPYiidWObiSV+eJPrJmdSk0XVt1U3su8qyhreRHdKFA2hUULpqNGyJ'
    b'/+FPn73gY6rq5m7Jp5KBKNuGnI95BsWtsrRqGx6oRBsLapDyLl6sMkQtBe9BCdMS28ir2AKtb1Ucvm/Wd+7h9QjYRDXEIcO91uw8'
    b'pxFetE8RVFWtDdmzSNdRxDKgrVPl79evKm8SFMUkM0MTR31vIF7JEJMfSM7Ta2RM60uJORgLomAQ9UTGq50fevtkoVISeDFx62i2'
    b'yaWugfC+MlkxH1rJ/cfCDqPQ2IV8lzGFqD89LM6rjx1J91kWJiq9gLzqqrhvbKLXQWVE+GdWaRIsNbFDsrCeV7ydOU8/U7uiVT1g'
    b'QlPwVsML6L9kFRM4qorZ0sdqcL3VFmvgrkd+4lHK6p+a5cjmcEHZbuLFPjeVDbyga/Rm4gYTaaGcUHqg0gaIOEPdBiJYYCvKquTS'
    b'2C95k8cF7yDboAwjOjE0B1ru5NC/sfsw5A5Cyss0Txj0kY0+J1D9otQBh5JR6kQ5kIoxIwfeqNgaZwvggrwTJpb/Qqb6kxBwNMbJ'
    b'1uMnw8m9BSc3FYI1+c1mxXcMG7biC4S6slvQWe8XacKDjHxGg0pj6DvEVGmoSJIUYhFsNKtme7WscYOB6IgDFdAJA52nGjvUcz1P'
    b'hgXz0N+2FAOgGEhAkcLqd40EFvMYYksvUZBvAlWSHn7klrtgJZ8a8DTJWJYt8Tc5p2epPqxobRPVFUPmPMpCCruhpP2xKOosS3wW'
    b'KD49Sn2yN/iUWx4CvcBrlnEnSZZ4HSBAnc7bH/2URU6UsA28YjYgEclGT17o7qFX00KYExOXZAYbNHR3HlOmmfKMXQpV1Y4jqT9R'
    b'6rO5lFjtDDe9HsJhLYdC1C4vJ2gwk6hl8aVgNT6rrgV4BvTdMFORUyIMPhtv67+8bnZYn0GEd7x7IX4+3Nn5EIv6nI+ShKw48XK7'
    b'rc4ikymth2RPmDJkOVGUuoHfSXXiWIHnxdhUAeFCQrhqxTemDIuwzqxp5rBwdQ4LR8nruY4Gy2n4f3902N7bIqxHNUag66VVXkLW'
    b'SbRh1yPTZIKjZDGYmCb0GBod9EmR0jHVYerrhb4XVZZrRFZnKFbRi+/VqiOxVnNiRdEJKiVxEfnDJvqU9v5kNPhU2TFFD/5XPpu6'
    b'EaWEOeZEs9qQbQAGTNGAzUzhz6GPgeS55lCRlBAKbifERxQsoUKzmByHhnsBUz9xSEAvSyduGuQVZKpb/QQ2deSWL13BdoaaBuwL'
    b'DkstXUMx7pshEUYwBNsLZuxH3AO8woJ/yuSxIAabH2xcBJk7tyt3mrax7Hb7gf2ExD/T/OV6OT8450JBjzX8bpIrB3C/I8hH7jWG'
    b'SCp3EROYdFihiuTISohbTe/Dj/ufAhXrYOI+ZVBH9CH/bwuwfLnwcPY6VSnE4rzMqm5+VaRLG1UH4fB6Zy8tZWR8hG2NWVc5f+AY'
    b'peiHeUSIWa+KFqPekIdZ2nSmDQ+Gh2GbGr317FaNyls1J8Pbu/5WLV5/9opx7DuUsh/xwpqfOWufvI2WrdaabP0ZZOE84ygF2fzM'
    b'hd4UTJTltZpPdJpfOBpI52PBHe5cORnoRnuQ11D0M9dQhs9Ni80RU1vDiet3FCDgfgZEHWecjYjBVG9Cfm9B5s1FtNr5acgz/UIB'
    b'MuWtOwxNzmV7lFJ+qtJ0bY3kKgRxvFddhXghtqhAOOxymRf4oU7GNpzPsKnl9lRoF7TKU7DgIdK1PyabPmGygWmy4vZWd7VFj3nU'
    b'o8Krd/aKWLvPlHZdvaoiZRfq7W/CiuRJ4pltXlu/W5NLjB4s/gSe23fDkIagEhizOvF9RWJOAW4GLSRkcGAMHXIY+sC9PUqZXpGy'
    b'+N5j/TGi0Jx7MmeDYoS3YOdUzNr8/X5oH+Q51R08dJ4n+3QXTrBO0qdaMNqva0H9E+2XgNtnU6gpLdTKA9EEp94nnubsaQwGIQaD'
    b'dTd8qXLv45TJlylkhx3fdudlvdz7DzqmA0dAqW5gzc8ZxDwSKbccrcMeN5DeNMSfyaC1G0fC+ovbg+fhlMBp0ZG6a6kF09qS0EDm'
    b'KLT+9CNyI4aMtOzyUNn5iapWPtsiJnlG+QKCqlvF99iWzhq0j0mjr72TuCGORHS8655258Eo10nPOmsABzDuoIW+fp9upVN0kg/I'
    b'CZl5vzLEp6k5zUttEcumb6fFrqpZjd09cZOqccZKT8VOpk8tpdzMIq6RRRQuddiM5NT6bt2I5nidZlgGbBiwUWmEPQ5ZOw6u5g1V'
    b'gLRCp/eroZy7yQg10yESJsyPLDuZURB8ovaKJ6GUTl3YmDAbCWlqH8icNiT250HECNiShv5bo8krZyRg6ZuNftde7BoDybnmGa8b'
    b'0EF6SXgKtiWSnHxcd7NvpL7PP+z6roLaeD+NBdt4kTz98EB/c+V6Xbv1vn1/GwQhTkowdhu3sP8DUEsDBBQAAAAIAAAAIVwxtJZA'
    b'WAQAANgKAAAMAAAAcGFpci1tYXAuY3NznVbbjsI2EH2v1H+IhJCg3aA4FwKOKlXqZ1R9cOIJuJvEke0AW7T/3nHuCbRS+wDEZjye'
    b'yzlncqiZUG4F5i7Vp/N03QJy44rqk27S9MzyPHFdJS7Xfi+OIca9TBZS0Q3wPMTVXXBzpcTztonQsmBGyIp2T/D94w+H9oorMC6q'
    b'i3aeXOi6YF/0ogRP7JdroKytsYt+m7LSNCBbJzjhh2yTkqmLqKjneM65fiQGHsZlhbhUNIPKgEpyWRlXi7+AkgAN2uUdbMz0GHlJ'
    b'AQatXF2zDO+nB49EUL6Ghf9XNBdKGze7ioI7zy7JG1O7qSr773fHCvb+1Fi4/XhfCmhTSy3aIimw1bpBcu3izViR7cipfjg/O52L'
    b'9pCSd73/KYjqxz4pReX21r7nYb4lewwbgTVJ5A1UXsg7vQrOoUpSln1elGwqThVGzQr3Yn+xeDsoClFrcJhxIm9rPx8bEqGbc+B9'
    b'GMUqTE+hoROdtvsklYpjJY2sKcEQscGCOxuS+ueALRLUt8ssSZaiZWMgEZUGQ705XvrA7fPoAfgFnGcuioJWsoJEGyU/we1PHYIo'
    b'aSPrnEvbVvPlHHz9MTe0G32vWsR0TjsLumHhyQfe/y9KdoGVQRjxU+4PzRbGefYX0UM8bJdC6+GEy5m+MqUQ1sEhcsJkNA/CRWL9'
    b'U1lfmRZ6ckuWafqH4Htp+pILFghxTbmStYt3c3nfWY4gBZzNKTwSnu3fupin+28+Aj+N+WlCrmxMJkv46Fa1krzJzLs2t93JpSpp'
    b'+2SJvXMttOzXgKI5ggIIs2M0wMtis9H0OFAZeSAY/lZNCUpk1LC0KZiya70OznnOwL7xUuL7XjLoTV7AI2mVwxWoOHrQjz8bbUT+'
    b'heKDy8oM2xdW0xiDqBm3VLcBOYQMUU16U4gKBgJadL7EJJxn11RLzt7QPi7zxdrMmZo1yhLvN6smaPno29PKoNWH+f/jjS06xlJY'
    b'zaIkOkTb5K2UDQH0Yh6dwzA+LzjRu+o8ncK1p0neVq78OMpib12Ig9AtZ2BUyU0apDkf+PRqhpV7QcuyMFPBZmo1r5dVkDGQEbRt'
    b'QrbiQ3Mj29xT31wqqitCzcw77b902l9OGs9LMDSNWdVStACaQ5EQwvxsmJvc4xlAckdhgXYwAcZ5V6xeR/q7xT4uwJbjF6Ma+GPJ'
    b'P3q1ar/ay2XWaPcmtEiLFSVI7qdhuGoXixkA74Nrg1ojzuLe2cR+nHIenDDKX0vASbKzs6fH9gln0f65nI7PZQG/V1yd/Wt5ZQkX'
    b'zggXvZwQPZHCiUjhaDQp0qyn5yVfyWiNY+o5G6UknpGzm8L+P0xh9LH/nkqAzclBaVcB3g7cLWU/2e1yKIhV2+dsarWoRB9ju5Ft'
    b'anoz+h9KRbpXAfuq1A7ocJm4he/AuXN25ul/0NYuuLQxRlZTdUlf3TdyHobHKF3Jm41nRQh8bxhjOgLLwxWB3gZAsUYMYc1nExnf'
    b'CPqTHHLWFAZP/g1QSwMEFAAAAAgAAAAhXOSRzmyGBgAAHBMAAAsAAABwYWlyLW1hcC5qc51YzW/URhS/V+r/MB21ks06zoY0QIkW'
    b'BIhWlQAh0gtarYRjz+6O4vVYM7O7SVEkDrSitPSDHtoDqByQWvVShFDLuX8KR3bzP/S9Gdvrj80HzSF2/D7nvd/7mDiOSzoXyN33'
    b'3yOEjhUjSksearqJH0KRKE3UZHBji3QIHWqdnl9dnU6n/nTdF3Kwerrdbq8CHdlRoD9OQs1FQiRLIiadoVDaI6kU0TjUyiOKxSzU'
    b'LCq+XQu2WewRkWwZimsdyS0PZJAOwXIkwvGIJdoPJQs0uxoz/MuhEZ9Qd9NKGF4/jAOlbgQjhv6mAZcrCdNTIXfoZllxGgzYFv8S'
    b'uc40CPDxeqCHfj8WQjrmdRTsOu3FQfw+T6LP4YS7jhRTjB88fB6RTqdTnNF1yWphyK1YUTqQGswYa6cKpgrPhCu+HaMzhVUV85A5'
    b'RtjLdLQaFmwclN6Lma+YvilFyqTec+jKiokHeKqol6v3Y5YM9LDq3pAFEU8G6oSRz9mXBD8n5dHvC0kcayTGzBPRJ1168NWj+cPn'
    b'Bw9fk9mff8wevQb36Pzb5/NnT8js7wez374h8Hrw+IH5/vTV7K/X89/v5by9AjO5+5prE7fDfFdpkBTOE8vua7arr4hEAweIGucK'
    b'juKAQZoCrh0jkSvYL0dum0UnDBpwLokXfK0CNRxapCxXeWPLMcUJccEiLLKIQpj8SxqKeXusmUMnnE0vi10MYZu0yRoUrvl1pFAq'
    b'mWJywi6pFCB9K4DSRgWJSNiRcoHkwcqQRxFLkF/LcYnfnItj8XwhbsPRONaPwwHK/gaWTBWZUB7oZrV8eMRQcsg1yuLjIjl9tk3O'
    b'k7Pr7Vo96yHiOGFTKOrUyb0oGlUAjwlE1OFRCUglnHZ32J5HYp4w1UO4Go0lVmJpPohcDcKhg3T0Cp82w9e40r4Wg0GMIcU0s1E6'
    b'DBTHOgTtpmuA+QUk9yvQKnwFhxLIA/Ycj3DPxKGB/pj1ETBIM4opWjGRIpeFiFmQoHwX6b2FRSu7i9BH+YtkbWMDwnnu442s09zO'
    b'dN52QJfrkT3MXJZEh9cV2SAcj1rkK5WiiVkVShF4f+c6+fDu7j78sq7skyvwnjm6voZ5P/NJu0T3yuRzSD53Gsl7QNkA4OPbnSPN'
    b'msShaZuvCPp0odLmEBuGIVDQbz/xEfRi+w2tWVxmjZDrBd+Ig+5jHJhAogVY7vfhJSu6FRUGALbBCsxoscNKgbNFmLUn1LYgSabH'
    b'MjEmqh0rr7McuBms3By8Cj1y7GDzSLcOPsAVwKDxFTpczy03ucwp46HbHAMGp2YKYLhBvLe8DDGYyIa9xCP9IFasV6nCYrLq8UkH'
    b'F/5YgUortjkXYx2KEaa9XErV9Gc8dQTkn0sgMCxcmdRDj9+/03TBjmwt0kqlra61W/Qjulk/aCQOHwsO5ZgbO2GPm4OYw3FylDJE'
    b'WzKoRM2ors3MKbQDAMutz9Y/jeGZBcEseKqbhUGnJhD9hPYqJwIHatpKq1asYZOUCMuigWXty2QFo5QNixZ9++IJbYY2wyDELItK'
    b'dmh3swxRy3xYF15aLnyxPJean+BHxhMKXIvyBmIEfL2XmkUgI9eozV0hi1CdsQyjUoOu4yhjbo5tnPkIUY9sASEZOEtX21q/N0FV'
    b'naMgcLxlo4RWrwaZdbdFyb//kMWiSFvWZBfp6iIC67yBlWVcbIkVxkmJsRF+XOo69n1wmHMNoWWYrTheEwii6OoEuHEnYAngmo4E'
    b'3LrgC5PUc9zOhWIhyRScUAPUxYTVNCxJ12E6+oBV9X8d2I7HdeffwXQIt5odK55fA5umS2Vq9BTbd/7StFy5D2Wy+SbvocKcg/eJ'
    b'U7SbbOu8sLhX1cs7CSYnni/Au6xyQbWkFaZqOUhoczgNB1KM05q6IwqHVm5LZP7Li7cvX8x+uE8Ovv8VKgLKgdYLVwbJ4B3uSoa9'
    b'hno6f3Z//vJVflWjrVosTVMm8+c/AcleXltrUM9v7v1c/L38MlpdwyMumVmDixau9kbbIjZLebe7subh3RB8KS6L9M3XP9Ke1wXK'
    b'DG6TT78rUx7T3rL9wTbfd2nexa0zkNA2SpOrm9/QC89P5ZgqDz+r8NDuXzAcnnfzcJeorKTJRqvJFXEVQOzx3vqBPUOT52RFa6Wr'
    b'dWurq4gADJE118A4K0gDqDJ7iWaNN+ZxraRBoHYVx386+ZKlcRCyK0MeR5IljpGxjIZtMapuQknC1bBz1/7Pah949l1zUfwPUEsD'
    b'BBQAAAAIAAAAIVxYfSsLVwsAAG4sAAAQAAAAcHJlc2VudGF0aW9uLmNzc61a2Y7bOhJ9v8D9B81tBGgDlqPViww0BpjPuMgDLdG2'
    b'JtqGotqdMfLvU1wkcfPSyQBZvJDFYtWpU4v8chyqqs8Jxo1P29Opwt61KPuuQj+ysqnKBvvHCn/sUVWeGr+kuO6zHDcUk/2/h56W'
    b'xx9+3sLbho4fn1CXrbuP/eUMq/2+QznOmvZCULevy8Y/4/J0plkcdB8///zjxTo+yw742BJQY5T711/7S1nQcxbGIFbuDyN4fUD5'
    b'9xNph6bImKaI+CeCihI2veYDIfD/v9qqJUv1zcKr8JF6tO2+pt2HF67g3+Wv7OY7vU/uJkz5Xz983v5Lp3PdDy2lbf0bl5cCfuP+'
    b'v6OCJmHSQYGCT3CHEQXMyVcAs3/WuCjRa40+fAGlTQL4W1xXPWC0bBpMrl0Lr8u2yQiuEC3f8U8bm/MidOjbaqB4D77IdnA+VysL'
    b'9kcArd+X/8VZGMLHCuIjFhQdKoqyOWWAXm8DEcBDoKR+h06YzJHHQ+5GfDkikYVcmLDjEDmVTRZ4gcdOy5nJspciLnKMVdViGXzT'
    b'yYcB7Nl4V6avsFC8dqh/aEmBSQY38+D+ZeG9xEmyTg9qJL6EYXiIdnKtz1w69Fkyq3NYY3RM9pxbxmhWlUtN5YBDNNXCaAvSKP6g'
    b'PjfGaAYu4x2REsH/zVBjUuYZRYehAmzB+x7E/l0givwedMd+W5f022z0pm3wP8q6awkFAbB2RU6xD2p4M0yW82dHgmpgKaESKPca'
    b'btYAqmWOqvw1DIIvnu/lFaq714h9nKyi98tyA1ZcLBZu4eKO0iRiaww3Xaar5P28TAFm+sYLWBg8/t27ztYT25gNlyFsuyyjkG1z'
    b'bCrr06h9tJmJlb3WTpH3VFQLtO/fS3yBbxDDtXcdAS70SJgaoDtj6wWAkkWqjV9V3Dm0bxMBXJfxagOCGCoXE8w1PeoWXAre7mcl'
    b'4Oo/XQtUtN+Kzp1hBhaFpK1AujjdFxSUMdOx+EtkRDv39LjCOV06vnGpsp1V8Q9Vm39nCqmCj21LGVxGfdeMSOEvy486AelAyyGv'
    b'+j1oUvIjxT0Yg22UywubbzmAUuY7ZnKP/av5KXKgDsQsIw7WKDXBqh++ki84cN6K8j07lqSnfn4uq8LgQRUwBwSmBOIQlBew+8IS'
    b'n1UXGftHP1I5w+vU++rI6TCBiqNGTY79AlNUVppxdtLD8pIBt8yGhVZiXrLGFDhHCgH2ajCIIu3FlwhRF78ABo5DzxSkJWV1lw6s'
    b'O8vRAZbTQnBZO9C8rfG3CQ4SM7GxX+rGbgqEqN0wUQAn3zt8J469Sl5nhR2DCxzjRVqcqasptz09e9eR6c0YEatzXFUO+pORH7PI'
    b'Z8Y2wiI0rwgRXkG92l6Atib768DeSfcBRjkpSa/GHLqMovlBZiibonPUmf6KTd6sIDYK3PP0lWXoyENWsXpkb4ACqJttJVVLuG7M'
    b'BtHaCiumC6+Wfb8lh3GL4P+diN9dYGwyLwMI6gaqUdDuEQXx6/2oD211tT2WrBjps9y1kKW7+0s9CgnUaCJgIfRBp+uJlIUPYQ9U'
    b'AJ0EVA9D3fQs1UId9xoswyOUg/JduIuYkaIvCx6qJnmXDVywV/iXkoGewYukWFoa2B+3xQAfHyCQe60EqBHNz+B/WO9EmTC/5TLw'
    b'V4566s3lZE+h5My56mZ8qEoB60oAsWVe8NN1oYnpeGgG3tZAcg/6VRCfbAMrAnT/rTlyeM4OLbAJM75Z5P0JvtZjX6gismNL+lHx'
    b'hCu+01nFWOtV6ICrK6f/oiRCowxc5Cow7ogRCXh5Z4V49bkM/cIrTLiRG8OiMXlNlhqYF0qa2XAAMT6yASRk+6ze7rxzrBC/YKJo'
    b'6gSUXKIWBoluWSEOTDfaX9aeoMJqHQEUtrx6Ez4UdK9X76socsrzOGAMOov4zXYMYRYHKFu5e5fOryRfKReKblzI62tUVepKE4Il'
    b'gv8bZj3wlQw/17dXV3kUp+MtPO1yW5ZGIit6JmGeKBB6NRuk5sH4HW4BJcmNOm18r9cIEG7Txr/bDjffpthkSNy74Qjgg0Y8SI/T'
    b'9MYLTUA7ROsEyEULidDP8XfggSz8GjvrdbfAY1nREdqaxGgSIuMbovKY4aZ4LNPgb12sXq+z7d25pe3S9SFnS6tG2fGCUFTKgehO'
    b'PvQVIa8Zo4jXHBapcvmMSc0zh7IwSgwdI3wRwf1Q0QmdbBwS3PEyGuAa8MIYBuwd9akqvweaUaNIixJhdQHp+zl7w+wQB1+mtC14'
    b'z5myO1QS/4ALgz1SLoJXEAGvLxR/hLFmoBeBzhp1V7O4VZKxAjiZCyZjxnZL9yLBxKsUoECTevXGogKYUnQS7tW7tdjI37C0RtD9'
    b'gEiDLufqbxPMBRUbMDjPmpJowGN4r/TCkFNj7fKwZ2xEr+PYVkWSSQLqBjtxMg06jIsHCZObdWsLJgwwDTS2avvOVfASU2uZAcaF'
    b'O2lRS6QWHNz78Twli3isWMOGNa9RWYOQBvrohN9+YAWF0TzZNuKrPA1Jprd5DV42x/aq6uNZCCKAncmpqVijeym0nHpGDbQ+vamm'
    b'togSlE9gY0lMJa7IzJOw4Vz2UA/9EGDW9IlM2VCOtUpNzOq59U2B0LqI9SxfjAqsxXprcAtcKia3LvbxHtAPy86QtJW+QRCQnnhr'
    b'VDb3BYXbgNdGW13Sir3/eWfc/OcfnueY+2kATfWxa6z5zTGSniGoymZ3aNC7h+5FobFHHeTdRK7GFzqbTMxglm7TF6v/DCWGRCxo'
    b'1qrKVGXsblDtMVQCl93U/Uo7Mipt4zTp9XnwxIt6HRao6S925DuWQAOmV8dJqh93t0wzTn6iTFK7PeOgp7oQyzZGJc2n8MUjYbDV'
    b'MOpzHZvYrzVtfAUkM0LtaaZ6wDgwMTLmdioRou1WZ3A5LZHDEk4lptLPjykVhD9sjIVXjRh1DQvt6l7dAqTJrJ+dUf86ZXzrkcZi'
    b'eXuHyJz2lqe9+qQKjw9UH7vYZ9h1EzfJ1sw07qIp4QX3jg+iUyuJM/3VOBZUCH8etBJZJvu28ZHczBfyg97uZmX0aHZzeOzmPqUT'
    b'vLH3VtYTvnOKFd6xG1Jxz4VKZqaf/v9IsI4Y0+ecuTY86XuoKbzX+TngLnVkVaWh9672PEU+z7D5f7SE0ehPHf1ZjPvVR3p8Wry9'
    b'K835mGTHZ81pyhnKuX20vbV1LcbUkzrGHCaNbqvSDzVg/odDaDxdkTV2d24jUaJNsYUMNjUUMx059tCrIKlgqrixJexJP+I5oIJP'
    b'+hx12HSmVQVI4HK6/Wwk/I5gZWj77DzFOpMzisjcCkHrj0+NZ1TuclEtD/XSWxN2DhVXR3b61FKdyYf3H6pYDTV3+A0Gu2Hr0aKf'
    b'daPCDoIG0lQhBwVsU819v555AJobl9JmsM9gQhZbsTnyFd/zB4SRrOOfOZKNfbWJ21c/tMJO2CeJLEPo2c0cQ95e+SZJxHjUuB4R'
    b'YPlmHei+UYnb9lhgK3ppyXf+G7KnjDz2ZyzpLyPHoEnbxeaBGZ+ITWOx8Uk+H52oNakoR41Jgu4sNfiWrhu88Ye4BX/kozyMmn/p'
    b'onv0tvTrPF3d33z0olbRzpKbQ8509w1t5xMj/UT98ftedoXqxPex8DelMTigvuz5dMv6/RPf6R8wvUD7O7lC/EjRxu2ts2TzOU2T'
    b'jQ7joYBxumU8fdDONhzKzBZPpjEspsReeFPOOJmcAysy5gLaj6WUdQE/T/+BlXXOdNW3FRPCOd6Yvivz/OQOQdxsj5/iEZv/nu/G'
    b'7FZLyfaOH3g8eri8CiNjupOywZFLv/GnDmppZQzlXL+J0LSXXl1/ebSpYY952ZbXeCF3xaG9S/ygwvg1ohEzJm5X+UDesY8IRsZv'
    b'EJJofCq8kfXds30s+8WonO3Dn/8BUEsDBBQAAAAIAAAAIVxaPDZCJAwAAIUhAAAPAAAAcHJlc2VudGF0aW9uLmpznVpbb9zGFX4v'
    b'0P8wYgCBjHZpCUabeDeU4AQ2GrRuAjtA0Qp6GC1nd1lxyS1nKGmjFeC2SmE4DuAGduoEUuA0bpsWfXBjN1CB/Jo+aqn/0HPmQg73'
    b'Ihl9iEXOnDlz7uc73LiuR4J1cvDDHxDi5JwRLrKoI5w2LnTShAsSpp0A/ssHLBG+ebgRM/zTINu5EGlSEfSY2Xt79G7oOt08jnkn'
    b'YyxpirTXi5njNZCxyNKYLz4GFGEkIhDA8aQsUZe4S+oyMh6TJcPCIxkTeZZYAtNcpAMqok4A/3b6t1gYUddxB1HS3ItC0W9dW10d'
    b'7nuEJiGRq30W9fqi9SNrOc0ikIWiBK0YVniHDpmnZdF2ifgwpqOboGD9Ir3RHKQha1X6m9MxE6RL43ibdnYCeOCsQXinz8I8ZqFZ'
    b'iJKQ7QerDTLM2G6U5vx92mOB44Dt8iwD0YLNrQYZ0GwHzmxuWWIlcGvAWcw6Is2C9dLCv8lZNrqj111DYCs0hCuyyiUgNBVMe8V1'
    b'wmgXFFBEfhQGTjcSTfnmtNViPwpDlgQiy5le4UxcFxBQ4DfmOuAu5jScXpbmQ2A1j4RmEW3GdJvFQHj++aPJ31+SycffFMdHk6+O'
    b'yeTFy7PT5zUnoHkWiqzCBQIuYfvicioRiZgtJONDmuir8VJfjIYsQMbqybBpq01YfwciFB3l/PcPD522oqwvf6qpL7BBcfKyeHpE'
    b'lCngesnmAvrJx8+KkwcVvdRp7oFoF50xTONIMKOX9AgdDlkSuiiZMok0n9demKtDlnXTbECTDpMB4Xj+NoMV5kqGtrv6lN8sEyJw'
    b'vWD97RSigiZuyb1KGH0Jpnu5u8e2dyJxcy5NlY++zEfG8Wq8vJsnHUxlQuHPLnufJgzqnix6RNcPsiBRnNf20mwHnN9hZJ34qBEo'
    b'mbBWkgp3U4X8lkntw9plGQO734IU5dVlKmN9sM4N2um7LA7WWexnbJDuMstFIRW0yeMoZM10EAnH89r1XK/fhFLdYYK7KFl5lzI5'
    b'eCvgwTruTNcADytIMsLt61lGR343SwfuLOX1OAZipaJhC6oFroy6hu/7WHQ4eNM9UEvyvSX/9btRLFjmakd7h4YP34vASeq6KCyl'
    b'hgso9KHZqGqZ/dJlmyCE60z+8c3kk1Ny/uBh8fQxOT95OPnrkdPo4dZrWILjZjdO98CEDYt88uKIFEf/mtz/iyb1eQcitsmZtChQ'
    b'b7Wn5MmgvHeElqWS1hgkSoa54IFipl4cr71A5uKzP06+u0eKJ/eK06+MBJgycBd6G22KrkG5MAqypq6asDqUUYNsIHKmgrV/FUis'
    b'KrPikOLLjyZPQUslUoPFtmqHdR1pQuMRj/gcJbH/KpsiaROaEgR+B3M9hXLh2aTTuj49Pv/0Hhr87Nu7xXdQxv9zdPbvh0ZrmarN'
    b'7ZRmYemj4uPj8z89IeokFLPHxclpaSUZTsYeenGYpWEOztnO0j0OHcnW0dLS+ApFNp6izS402yjpkZAJGsV8E3e3ar5D5ZWaWjMr'
    b'XXB9Nl0kY2MkKBybMqMjndTAvWE5EffgEY7cwV3po0WRsyh8gTX2IV7a8Pzx8dmLo+Lzu+Ts+XFx9NQijCOoKZLSdpqy/NffF188'
    b'gk57t7j3BA8XT54Vz78x+VQGSIXPQKNUlI5Ac1I0AncuiLM4Si5J6rPnd4vf/5YUv/unjJiT7yECzl58jyFRfPbS6BInTS5kxzFK'
    b'f/RJcf/Z+f1TUqsKFn2aC8iDKtJUiEEWAhleAABj8tWJdQBQQMhL/WChH3HQbwSokYZz1mt6h6xL81i0jG5m53BuDY8SAByyIDbQ'
    b'G7yq5Brz4aLmoADiLSr6kEH77mpDPUaJK3dQO+7HLOmJfnNtunb30z2ALnsEeoaLhJvyzJYu4w0C6LS273djCp1sKBs69pIe07SG'
    b'MZyoNbWDqOsu4T0+tHwXA/oAAr2OQ6abXMNxTJvzhzlHRl778LAuu+wvgS20XIFCR5wVpfvKmgevV+DdMoIxW9dVkMgqkktBIHl4'
    b'ZGZLbeizEqsByqDbCNSVA4JgVWGymfWaAwwHGydLpF9uQBPsxJTzn0EU+TQEWKUsg0fCCl7UQgYQ+G0cUdyplg9txIK722k4Qsz2'
    b'dprLOvdOjKPNbaBx66btpqmwB4Cp3gLljg6wlik6qPyvwlTNVlWgomy+WmwoRiAgIOdBU+6IdNgoBQCIl8ZQK3oa5emFn8jT63tg'
    b'aYivKElYppbIBnm1s6RFVo2YOjXdWXbNqx5EUSn5WkOJPQ/qweT8qxSawS6N8wqA1V3AxQiC60MgCyTZeuBfu3YNZHYckOcOpEXS'
    b'0wzm3AC+viMRb+XsqaGx7kucSmto24W8ZvvDOOpEIsDt8dhMobWTLFFxXE7RBkyPx+Z4u1TPilk13cOU17sKHRWyWTMydlbz0bxR'
    b'BPKKcwjyhraBuWaqauneLuftOVifLC+TpQumiNr2gjGidh9M/Gj5wIgDnnKNxdBrZjz925fFd8/I+WMY1I7Rk5acSHZzbQ1n1+LP'
    b'H02+foD70HOOim9f6uN63ZvecKqCpS1Xr1haOo/M7pq9MsCrMWTOpF59T2hPRe10/pezj18rTRtWEKhBZl7tImWOrNXdigwDey6r'
    b'FF/SITQeL8nBxvrSU37r0YDkPUR0c2acVwB4itEOGwV6FFmZMwLN4t4NCXw3nGqpBf1rxbUl2iihnSEajx3H0tD+ugNOBSHsOUgX'
    b'c1T6XdlVtIDQXaaguoxu+2ZcsJlD9aGZ4L+IRN+dOutVEGyDXDoHzjMoQB4fl6SQsv0bS1rg1lgAhLcFs25vkbJRkvp3L7BLuaH6'
    b'q2WV9WAVBLcWgNHlDlRBoHE5gMJOOmBNNVtAaADDNWwSNlyTDqta7lv+m2++MeMt7PpBfRyvJO+6FihYX/OmMJ+EfPUb8VshHUL9'
    b'gYJsbAMwy5XrQrDBUAAA0U9vvWmeVlZmwwilDirxbanknmpH3jbg3Z1y09xdNkH/jR8rpAkzNcih91+XHF5fW11d9a7If0sOJus1'
    b'Ze1evfZWAFxrF1f21l1ZNe9ferXXD1KAvavzmqXpjFWvlHDU9EvvoGqdsgZmDGKFi+tJNJCffG8i0nHLlgsodM4dgg3dkMWC1i7R'
    b'5VQ7uV6yLsHsK5Jbo85Bgner+VfaSjgKSPHGLlBj9WWAXFynA81qx2ngtzUpomQgIerltGZQuHKFfNBnGDndnKOyYJYs2oeWiI87'
    b'jAgYdmSSEQEdETBDmvf6RKQELRlljFDIBJwRJeT1Nc+fMjaEo4zIby3lrwByCUEAyMYy8uscwhXCJiTSk6g2oV3cGTDKc4QIhPZo'
    b'lEi2OIZAbk9/LSLT33Mu1v5AuWatfdjAgFBW0J114UHKR0lHnq7Kg8YHEBL1T/ztKiTbOiYO66hLQ29fx2KFTcZjXFaI5fb0Zh26'
    b'7UcW7se3KS42+LlR29Z8RDaqCgfosxhPzfCbAVMeoXs0UlL5HbBGya0qAgxMI9Nm3sfb+ucnV5qoZIovJVf7a4lkWRpfpnf5FcK6'
    b'b6FitWshaAG/kYqIwDiYJj2OsY5hq8Fem0SCk3QvQRyhe1FJk2BgxkTXroq5QW7yZwdncvoAP3N88bx4epfYSLA4uSuFmDx5OLn/'
    b'iNzgnQpPnj9+UhydFl888p1KS11DIVvBjlYgSlsc1mcHU1DUn9IqszEPeoH0CcB6XFcDvnz0ETkBILkhfyJzlpfLHLggBQ4vv1D/'
    b'WljeZwe6wh2Buh+ADQyiFaZSmyaKNvwLMeDycn2KwZoEpYVXc4xnBcR8aLwIFpk7yg8jKURDpkwnHwHxKVJPvkpAqW11OAUEpv1l'
    b'lakLbFjFbadPE8B6DcPH+jln9phK6IsO4706nmePQyWPPqyRLySFCbU/n3s1fs6pv7PKWOXjVeirX6TKX3cW/xZdkmjkjl/Gbksd'
    b'39uG3N+FK+pd4NKQQnT+f3/lWFnD4z/PB9tw8aJPDOPxmreOsGo20/1USe2WelVq3crVb96lYhl08SzktnZ6yeeAmPVLsK7+6lyE'
    b'uJZz5vLykpo3SxPUyCD5au8wMMDJef/HwCtp0Tjg+baAcy3MjUanH8UhOkC9UvPRgU+935SYv7XpqKHYaTiYhs7W4SVRHqc0nJtP'
    b'XVAWyg5+Nx75kNeJWxHV1Dj0XPUD5f8AUEsDBBQAAAAIAAAAIVwA4lGc2yAAAABXAAANAAAAcHJvZHVjdGlvbi5qc418bZMcRXLw'
    b'94u4/1A0cd4ZTe9sv82bdmcVgOFOceggEPGE7Y0Joqe7ZqdPPdNDd89qB6wI+RCEzkBwnNEh7pFkEeZ8YPNhDQLkMP5i/5P7uDP7'
    b'H5yZVd1d3TMruDg03VWVWVlZ+V7Vu3OBrX7z5erbe/Rz/9HZPzxiq3fvrT4+aeLv2cd32erhvbPf317dv8vOPrwHbWx1+97q1r3l'
    b'n9/DEcvf3F3+65eru5+tPv4dW/75werbE7a69fDsrftnd+4t3/2syS7s/PQntVqd9ffZmz/9CWPaPOEsSePAS7Xdn/4Em7xomqRs'
    b'NnYTnrA+O9BOH98+u3uHLd/997MHdzWdaatvv1g9vIVPy7d+e3ryD9T23edAOD198vj00c3Tr27CIrTBboHSn8duGkRTRNoyDJ21'
    b'W9k/Lfyn2zLU4cmMc/+lGUIQHabOLBipM7M0LHSnks7VHz4E3hBZ395e/vNvS5OPuJvOY/5LvhCDn3XjmIevvconMx5T12smgl5x'
    b'j1+7PP0193De116OeZJA33rPVaQOm59beCF/7dVgwjfN96I75KGYcXlysvxn2NC7ny8/IOatvrm3fO9mvuV37iwf/mlD+zvvZ+NV'
    b'oTg9uVWabxL5PPyVOyFevMn89CLTTr86WT28g0Lx5SNAEI+gbfng3vL9z84++HL58PbqHz87+8fH0DMJZ9B15cWXNXajtANhkBY4'
    b'Y3fqRxPE8e7nKHYPboEcAnSySFI+ga31cM6vb5298w22prjbo4D70Lp6/M3ZJx+VsQeTWYF7wt0pjDv74Len3z08Pfk9EsX9gBpX'
    b'n324uvOJaExjztdXFgZT7sY4FIT97p2zP753+t1NMRvOt7PDXnZjNwx5yGZxJLeQXeN8ljB+xOMFm0+DlMH6WDrmMIl7xAHnIXA1'
    b'9PEXRmNHAvQyP3avY9sMJa+J+EfzqcCIXVdcbwzkgI6RguX6JOaFxdaO9YX+BqngQdtpHDcWF5ptQ7d6zvbxhabldLDBMbbfuNDs'
    b'mWKLcyRRME2RYV4UxX6CKMRTc+LOajN8l/PUms3mrE7N0/7+tJlGLwTH3K+Z9Xrz14Clpula/si0emmakeuJbRGNjA3BFlw80J42'
    b'Dcu2bQB92hiaLYuezC60Ofhk91pG29EGegZ2FEQhTxHQbtmm08VBlmlyu03DDattj/CpZ3TNYU8BBHniIcGZjt3q0DSe1bOHhKFt'
    b'Ow5N2OE9x/UUuJS7BGZZMIIGm441FNPBtD3HIjBn6HmuAua78TVaXhuWYtJgw3Qtote0sjbHbDntEpXB4VTM5xgdt+MScbbTawm+'
    b'jFrdtkHz9bjNAVDA3ZCszoVmFoWLmthGnY2CMCTdia5xnV0P/HTcN+vFTsQcrMqUbe0h1CFBo0j0ta2GeJKY6o0tjZBhD/7iu0CL'
    b'LeKpaNsWM0EPPUDHzv6WJPRGhd7rQcwzer0ojGJdkqnzY9CcvqadRy+q6Y8geBpNuUosTfIkWtlWg6ZubJ1P9TA6FoqnX9d9fayD'
    b'veJx4IYKrUL4D9JopieBz3U+9XXuH/IBqAKpxEEGNNDZ3/SPG9f1v+0vGr7+d/03GuPdypJpWw8OcM6/G+gHf5P//i39HtPvQMfZ'
    b'cJJ6I4NnGWh5qPh9Q6J4A0AFkZths2mrsMQCgM3WVj+HXel8yIFfOAx5Fp/Pr5kLOp7yTTyKwUz2a26qgz7Pkr5lkNF7Jo7dRXMU'
    b'R5PamyGfHqbji9R/Q6+9pgf1/v6bxWrEFG4/uHDFTcfNly9fsHZo8G4xRvL7AOZZNGIx0IuSmlvX38jeEzBzbn2QQ92o54/gHF5F'
    b'0w7MZCBFsOKEDXl6nXNh89PrEXSG42hOy5QmOBpRp7S23GdeEHvz0I1ZIrxLs8wlt4/MqB3X9aF4gnkKGsQYL46SpD8DBkhJTI71'
    b'ZDHol0z6rlwuOooLyXEjWezeqOAJo77bDKY+P35pVHObMffnHq/VZvrrwFyapDar74mH1+uXZhdfr1dJGQc/AsX+OShUBRjqUj4O'
    b'jEH+aA/qDSGn7kEYDfSh/HccDHQX/y2GmmWoYtfJCpGcwx43Wy3a62YXxh+Q0FZaVTR6syvnd/NWqzTPuTYkTKURScauD8bp6aHh'
    b'tXxLW7ci3rHuKXsnfH6VRVt7KDYhZ94xGbpjNGbegp4X+Bz3NbPZLiw5TftE6+xBmBPNMzLTYz1d6GmQhlzaajcEr9XXktSN03PJ'
    b'BmUuE64zYGpfwPb7Grxol9LjhnMxPd521ld1yLzQBVnWwum2O51GKcX92v7eDJSR+X3tilgsE+tkL+avtXTR6IAvYL8Amz71y14r'
    b'dwTRzPWCFPjUbHdLXmNn/0dw1Gq2Co5mOAEyBfVnBJYSGEGlBIVdsBJvHMXYSIyA9n3oR942tvZ2cMj+3s5hdWcyKxmD0zvY2kuO'
    b'VOZMRLCoQajErz8bweQGM1i3ZzG7ZwCxED/1tWByqDEXbOp2iNlEX1v+039A1iUThNWt/4CQF1KEZp4x3Hu4fPf/QwoIiSHkh3dX'
    b'f765/NP3bPUv368evH125+7p1w/Z8sPfMZnXibQiG07YIFvMM81bbPVfny+/eohj/vBo+Sn0KAkeg0zl9DFkmfdurf7zLqWdXz9a'
    b'vvX28t3bmG/Clvt8lOzvAbvBLbDAp2WP3TDSkNXbbeNnxOjtDj5Iz25Z+DLmweE4hTcH3gAD/7k7TxJICZ4N52BmU/+v+VFAgtXX'
    b'bNy/HTHJ/p5IB34eu37Ap2k2aQxqwbcPoRWwJeB3Gf6zTQIAmuz2ehCyIR7qi0ajhMPsYES08sCO7fb4aG2gWRnWHnGfD4muMj37'
    b'e/jghlX6RiEEQtuHYXR9I31mBwJQT05SKEDH+kFKjA6Es8MqpEGklUmBBtqurTzG3drjYRjMEqFQTqsrtMmCkJjF2GKhmEILpAOZ'
    b'Us3jsPZ0aUF1NFiZ9wWHexXUAVDSAHYYBz6lXiKeZrRPDDMTcrFBlnLrqDeTGaZeONoPEm/sxodYviApSKTLHUVxDSw5iNe2bewe'
    b'7/U7Xfhp9K1uXahhczZPxrXcgWyDmzAoNDLpaUC5idMGZuvNdkvfKpgN+cNW7uiyeRZ9wLC72Oub+APzOJvmAVrAkuI8na5FTz92'
    b'HmFAiCt9wGMauml1dXR09Js9Ox0dkh16tg2zeLYd3TQ79NwyesWzjeMNem53nfy5YwOs0RLPbVs+Z3tXXRdRpec7XqhYXdPb6oos'
    b'k6QD1LOQD7QCdVhoLmzsB3GazU5dV0c97fujzgiySEvfKsyqkKTtBIK4WXnHWE3aY4zgDggJRibiwc4eWtlDJ3voDQbgLDf7dhGX'
    b'Kaz5MW7dLtz60z3Px2JS7ukgu6Y8u5LwmE00T1v13Ru5Ir06jjlnsRskEIJOovk0pcqECzFsVszAEgZ0zgLu8a0EfLTHgyMcBYs5'
    b'4osobq5tLeZKDnDU1K1uT++1QQh0DZNkDcJX6LMNA7QGus0e/GvY1f5W1m9Zpt5z9F7Wq6qO4OUx7UOrZevtjgUsLnoW1GP29FZv'
    b'UK9Sh1EJTNrWu7rd1jWqFxToq0vpocroDiwJCGt19XWIwma0DBtsRrvbRpNhWptNhmnrLZNMRruLT6jKLbNrdYcoovYmQiSs0wOu'
    b'tfWWTWrXlc8I3+kOR14P4S0p4mI0zmDhaFiFeMbRPZe3/ZEYXS8M60szjoF3nIIdnQDLE2lCk5mseb0+53MUGGiOoc+dgpywYOKC'
    b'GZ1wF0udE3RJ/jxWyl+bJaRt9wQjdORo29E1LL9IEcDOtnVuJ4gU8AE2xXT0trFhQ9Y517ZbyC3T6CIz4KXdohfkRtfn7qgDRqDp'
    b'1BXXpUZaiedOMV6T+TGRABbQ6BG2tsCmvIgdEqPkDjld3+JUeGpz3+ZtjRKJLYr5lD14NeBsCP4NFWyKJb8RVt5IHyfRkawcQp4J'
    b'exPR9uRuzcMKic/P0UjwFchvZFwH1KWHlGVsk2pJ8oQOoQ1r0Fu6JipwSn/H3Ni/rphC/awWQJTVjyoDNlDhgNIudMdGrheEVLrR'
    b'Oqj9G/aXIBxwX06vC//psDhcWYl0B71ZW7dJkdsdvdt6EsbKzoeQ2sPWCx50YEd7uk02q23qnW6Fhy2wEo7uoO3SWwZKQkFJJllS'
    b'ImlsW3c66GbhuWOUniHoki9Wu/wCo1CePMc1OUcdVqRW8A/MrgOOGwjArd5orkrbBErWKVnPN6jdaeu9NesJOSzSgWldxWupgrwm'
    b'fCRvcgNaetep8A0s/Y/mG8oMOQ5kCbx0nPKLIyyqZ7itEVnE1nla7blHEF+gXue4Ld0C02MQNjD6QIojn1soN/IZZUjYDt5x/RHY'
    b'bWeDKufHPaC5KQQPqMMu8+ape91doJLHPIRVQU7rQroSBpB8s8SL+XUaOeZYCmNvQGKabFZpy0ZhBGWx0FwCF1plPwsdJglMT/7/'
    b'fL9lt8BtdTrotdqbnRZsTKctnFZPebJ6woQ6vZbrIbON1rl+mrTZbm3yx7ZFe2rpYJntH9Z3UEML/kMBJyeQC5NQAOyzelbWb+Tu'
    b'Q/RCD5oY0Zv7lnLAjPtx3D8Y7FLUh0ya9o3dKYTpDvw0Gnk45/anO9B2wcprjKaxS9CC3oNurzG9AI4WyDUb3WarVGLs2EWTrDLm'
    b'Adr5JgllJJdamgt9emc44iZuQbtVFcbqTnTBpCC/wZBbYNYtB/7rGBss9bF+3LBzPqMlrtr8c6mMOSxI0S0L3SKYTNInoyufKXax'
    b'+AiDcHuDDr3gehwLpONoNuOxLtSFULOjIAmGECanYwiyD8fkDCOMYOJg0lT3EiJbCIAPDjAZwVWTmTVhUaWXjpm9GK3sZaAz8MHX'
    b'EBaUDULAHgq+aZefW9mzlT1vSHhQziWSLoXE+H+zkFwRWRCpWE4UD2DVcP78V0RvluPY4pSo53oWRH2FfVOx2BkWQ0IbOTbEYvqW'
    b'59DRVLfVG7k8o4FgxMlcz6bDs6HncREtOtWZgFngDpFZxADwGKUXkC/5AsPkCyWuZsvDxBXjXpgb1mKuGaUA9C3YM7u7AWibVLbj'
    b'PkR9jVrws1b9Qkdf9G2nQapDpYBasAPN3d2qu6JoHwKE4Gd2v983LuHJn9cZ+tpFmB6S124HpbnIil6Io2m6TRV9b4zFhNS9xhPG'
    b'Zak+BfFiMEJEX350HQiLuTt5QkYkeWUDEeBFpJcHKwq2DmNzB7QBsnp6bqFm2CJmx2cIIenZwYDDEWNsDI278rlFqYmMCSzThrCA'
    b'Tg27bnvYRb6uxx0QXUGo1CVMEAjbYHSzGbriuWXARgIhQj+7rud6lWxB7Afxos8ODgzdoOpEW98GS44b3oMWQSCYWOxCt4l1ix+y'
    b'G4hT24emNHanCUjDpK/RI4a9tW1gwrbVc+q5ZcHxuOAO76IRAUesNnNzRLYFaRfW5bw4JSt9m8ByTBYcDHQ7aAm0UmUUues6vY7f'
    b'VvQuA7YhYrAwHoEtcShblPdfSI96PW9kbIBqOz0Rm8N0XTzLByi1PiqOgf2u728Axvy0jXkghC0Y40IQIIqvDGuu73wqgD3D7240'
    b'2treTnJ0uJ+f4WfHLzRCHPDLvhvKdRFReIatL91ZoAsTOAr1l+oJOvPSYxg2nePBtAvR0JE46wsTrmMms8DMJW9IgwmEPGL4boaI'
    b'7hJB47YJAyLMTfvMAGQhj+k2AzxPQUrc8DmcUTQESTLnynvMveiIx6C++Vwjdx6m2WsxWRSJCzcHYPsP0AF48ziJkCgQcmYMBK7Y'
    b'zxc1DhII7hY4ADohAwvE9Qd8I9KfxzNBScXEDaZixUY+ZcwhrQY34L/i0kEoLDPxxtyfh2oTODZMpp8J3XiickhsyCHHpSQ8BBuF'
    b'xO4L9jcBc7y4KptrWX9dgZzN6VZJ1qWzIzecc3HFC9EWQE08o3gOLB8nrtK43fyWTH6ElIAAzYr7KxO5CX7kzbE40AScz4dUJ3h2'
    b'cdmvabM48ucEuo2V7lwQgxGrPSWg//7v5XJ8NwWGpk2wt/6iLmV1V5moPAKmBdMx51ppSAB5dfyLV6+8CN1be35wpBgfrCbjqUOp'
    b'MUndQ64xRL1NO9rXAj/km8dtQ9wuUezvJTN3Wso3ZuIkSz17Yf/zHXvl5zZ75RegiTB+f29s7Z+e3Fy9lZ3RsOX971f3H+/tQMfe'
    b'DiEuT0xC58IeJZtoSudJdhYk3/b3AkAUSPpoXfnQfWFyMlrEdAloV6jGdiCW29Mozbgim6qz7BBchoT+3WL5KWxmRBpru0CMTMqn'
    b'VpIVp19/s3qItwk/P/36lobo5F1DuqxUm7oTUO2AxHerujw+wxpqgCdvkgFbDQRAv0Cr3arnFg/bKvRWqQT9SWHBuNDhPE3x2sNi'
    b'BssXL5oycga+yI0XBbMkqNwAWuY48H0+7Qt53f/LH76VNDEQheUHn9BNzgcf7u0I7OdMmeEHQ4snHC6Ex/7+6tOT1X/eZavvPsfT'
    b'O9zaDAexVuU73UrcX56crN55n+0JzS8YiL3AMvVmJXGdtp4YHlGrMA3Ia+wRB53i6X8/3tsRY3Jeb20Rr8VceNqFNP3A8iD+5+oC'
    b'H92GZZ198lGxss0St7XnirAuXzE4UDCAEjO8eNGEy8PgqibBZvAw0+6xvX/29vviBiRb/tvny/cfs9Xd26vHn4KW2lXF4q9v1Koy'
    b'flgUOKTSIuF9/y83P/pBSSwqtGuKLjQwMyfq0WuZRmmF93MKperiGQL4q2xYMdN+KUKB8TSwsnL3MOZk6vdLK3+iUoGJ5nFuQImK'
    b'1Vv3V785wcPonK5hPgeFBPsG7L3C1wxSXOXNt2YNWAQRJehNe0PXY2Hxo0irrJB68tUJO5kzawKyhSfKOTNL3XQ/ds1IkoRu4pO8'
    b'GVSSGNdPhDCKiG/59S0G6wQDeXryeyGIFe6OXXB+aLK2GqUrxor1xDtUWyoPFSNZZV+u6GRUSVSHFQbh1djC7GZ8OipH/JDkVy4x'
    b'mFabWba2yTYW10BMZhlj03JUW4uXTSmO2MkGZnKCs2SU4OE1hr2Sz+t2Hy2SkPMnCKsM/RSjsPrm3ul33zMpsKAYy0/vFxYh626f'
    b'ntx7kimQeAtbIBsycmU4g9GZdlDxKQOt3nR9//kj0LoXAYxDsFPTvDDwrmk6E3f3s7j7EoT58wQvG1+ktlqeIJRRgzt5MtoAdRa6'
    b'+GZ4stdPxkBDMugUwunK1aLEPaLg/VfzyRDgwgjSn6vAEwgUMKK8nPJJTYsP7SbufVM4MuVSGQaTJb8VTL1w7vOkRojr9bUonNqz'
    b'uziQbKXeGALinQts+em91X99yTCAFLdelh/cYmd3b60efMlWtx6v3r6L31cIH0r3XyBw+eMXZ3ceov1iqwe35ZcU5Rs+cvdg4jLr'
    b'iOiBesMahzVJ8WDw1ZSuA5aIr47dwHQwA4c8F4cKq6d4kSnndGnGMkOf2sxRhK9XgnO2xl8clXfShrPSpibnbKqerVlMs1venNXD'
    b'm6sHf1q98x48fQiqBikwXUW6c2/5u3vs7JO7p1/9t8J7xuYz4DR/NZggyvzmXvaQJy3rPKTqYwAWfFHlJvEmhxS2q55p2m6B/DqE'
    b'7dH1DahnsP4xnjrpAipPv8t5VhrN8LuRuMi1cGKRQj/VFyliHawKd2Mch7UC6sy1rJpsV2cgnSywKxNmZYRy/r6rpOq7Raq+q6Tq'
    b'u9VUfbeSqudViEq+vlvJ1zfmw+XUfLeUmu9WE/ndDek4VkbAltXO4TgX6e9xKoRPZbvIVOtZ9rsxh30KoZrxfFq8zIIZeauKukib'
    b'QIKFy3kKqygABD8ET9urIMP2DFXRmbVkSEUlptC7vBzzbARBozulVTVFq7oCSYdy3bNaJSnu/woCm4GfNEdR/DykeLVa4OsiIyOw'
    b'g8ywyKEz2OWDYFAfiHrUmzAa7ME8HV+sDKRGHHlDMex4HWwc4YkZLmcOEufzEWYt4rCNhAXkD4UE9CBc4ILoWxzKN+jaiy++68E7'
    b'yj4bRum4evkaoXG1gnxTWS3182N3MgtFzUeMbY5AtWuz/v5MEF3XWaXjqaxn0BT3mmpyD4qVZbMB2myGJkwIxq6WIyNIRJePyK3w'
    b'rK66v7wqpXzIRjHfNb7AnZG26JWf269dff5XV196pSkHCpIv413u2ghHjpoEAjIGv8oUEOoqbou4OsDPsPIPyw6yfRR9ijiLlvNQ'
    b'ySgakdGHWxDfYjb7FX6rCHGL1qhln4LlM2Qg6hyy7VyKKRofiO8TP6Kiy8kXq3fvixmKT9loDjE2w05v9YaE09a4rirCcaYJMPfW'
    b'waYYebClP2E3DgDF4FKTvjeD6TWtdHGezHUes3AUfbJAUtH/6q8yi124o412DhTqKpZgql+hUV0mC1GaeWUsm5Le8gpc5gvE7x7E'
    b'9JeYqJsBT6UPp75zwHPfko2VpG8cTU6kGCt8BTAos2yqt6hejRTxCB+h2QA2YXxS2zyLHJoFXeVYCyOnKOVrERwOG1Q+kQNBSgQr'
    b'CeVeJTq6lH2DKhNXLBFqooSi/e/HyL/CP8KmllwqKCZxOqv6fHJr+S/vIYimKSYdKS3Vc9FpSKrqbK037ysOZn/J+UzcEBRlPHCz'
    b'2Z1BDwK5a8xNi48ekXQdv5WcsrEbjvD6Q3Zq60oe54d/2R1LdxpMxAe/0UiOAcY+k7UmtTeT+ZA+6MS0EHxC4Z5whTk4SdLQ9a4R'
    b'a3GdtHHsnAGiuxTnYhEKaHju6tVX8RwqIKIQkTYHuwj2EW9fwj4UFAewAHfqrUEpNMrgIBNzFZwIAgVEanAWMF8YpWglmhX9Ff/L'
    b'1f3HoCRwX6tyQUEoI+QbauW8dJrwTBiq5jPlM8zwcluHDVklNl80NjYpz0VjmhsHJClAoYUQLQZ5K4mrYJQysC7QgEI+k4ImDsGs'
    b'1zSqE2TgYMRxCCid4AqNh2gPVOY8kLXQP/s8HCukEIApTCVS9vtCy+5/j4XZh3dWf76JVJei0kIL5TEeDBCWiSAfYUnu9Jsv8Vts'
    b'mYCLpFxDfFiu++Mj/FAemSERZEFq2XNRrQ9cFxFbpt9L11PKolCQB4Zh6VCkoGTr/AL1259mBWqVB1u4kII/T4AvCtzi0xD8fESU'
    b'uhHHjwIsVcY3F0XyykNWLM5kbs/ArZQ5Sr+I/zcWPhTgp9Qd3ug9ZQaRZ02FM1WTAggcKjF/eVOJskGR7dJ7cX5bGivSK2WwaKj4'
    b'uYS/vl5d4K8XYgAvFaMv0ymQyKe1Rl5qwLbmtA4myL+K34HVbF0ztPq6mBJC/MCphEoeTl/+a3RpAlngqwqfRxeyOF/P/a8s0Kvo'
    b'MnpGbhAidvwljZmBkRFEUTV/I+NEiX2g6efje+GZyy8SvpefuXpV4PvLzY8q7lxWxUlABPylZt5WDja4m9CfsChAQAzlnJQRwKRK'
    b'+Pf/Ll+9/NKvmrI6nxzkDBs0JapNjFPOAwrmTahKos58iZX3VMyP2iAzL4UXdVq6FP7N3JREltiJ8TFoD1qUy34tp56QaZuluSB+'
    b'QJXFglr6Wx0HKrGDRk2yAbZKRkkFW+oyUBJyJ88rVp99SPtZvmBxjmJlxxdVSvIOuaTyejbG/VVXKOThSJGY2L1O4X0pQSmShFKt'
    b'HbOEI4hBqNCBIiR2DOLgFwLIDXjtqA5kym08yv9+g1Wvw/OLWGfjcu+1a9H2L19Zl2zFbMw5hDJAqCyniDM/XEyc01wHcYR4tBSS'
    b'CPhomGBp2KfrCQJVlrhWaK5ChpDW9xnd75oEU/xOJsNVx1sXh+O81z0u9eZ48HaFvEavVJLKs+R/FCOnjo5CjnT26/KGScO9zmgw'
    b'9RtmyS7SgHYW1cZsUizEWI1aezufVHzK3vh1/YJVfBGbDV8Q82HB+8SUS8wytmtH2/hp3AWzs1PDPnqDTTTNNXBv4tMf/chIBGUQ'
    b'Nu0K0KZSjh5WgZYrAPDGcUMD3VoofwikUYN2/Jr3ioYIx01TKylB6St5tEyFJJdOYgZb9Uoo52u62JTi74ucE50B/6kwU3ZqUkwH'
    b'5ZskmfAKRuOeEXTF42kipji7c3f5xSOmnKpRHnb69fds01Hq6Vcn0AU98s8qLX/3RfYF666choJeLPFivbeGhzx8MksXGKLKKCCT'
    b'kup4EbeWQNSBMQfj6vHnxkHoQySLirCmpxWjg4DqjRwvxqvm8lIO8D84UosYMLgUsouTR7KqGmuAw8x9JX60mblfOjBHD1xGVHVG'
    b'cXOTO9rgic53QhJzFmiU4wvwNev27AlrpxNOvEcOxgyMePqEoUO6bi4IPR8fBKoKD9ZDLDWy2hBUgX/DgqxQWnRwG9L6Ar0kuhrF'
    b'Nc9xXXXFD6JbVI5jYFVVQmUpQmsIN1zeGHTEpWk09pd3fs8k8gxGbuygQjbtnzvDfa0Bh3S5DF1USHNLisNyO7C5clUsTgYjeRgu'
    b'cQg6ZGceQ5TeQerk2rJmWiGtCf9q1LvfENvBJHyGz5sJ8cZRlPCXBYJqGS3F747FUQYmg+C9lTOQnzGHags2TGjCREbJ4h3G0XyW'
    b'l6IFooG0aQAgMYMX2BaPJWAEymEJU/nvQyVUQ5YjDsRxiRzXaABh2CznKgNCFABQ61XLPGwVmDFsrUTDiTjTKUBfjjnufU090dBx'
    b'gvzUChOhRiM7whAnSw0lZEWUYsuUsyQ6FAKT71/MSclOGWQDvdBMeDU0CC8qmHQ2vUjzKlHgRXG0cEPxMerc1fMpQYQcnBno+TQZ'
    b'B6M8iFRQlb0V+P12PYeaReUDJpKiuiJDwB1R91AKg5JjVTnFEx/6E3TlQ8SncslUa4v7fZEeicLjJdYFQbPVult2REdxxOaDvezb'
    b'FlkcNjZSVanFVnS4xFmsx5Q43VeSwzx2NPVKhXWHWSI7UBo3kjKfjiDOS8bcr1TEJTF5AGqot323gagYr65jEbA5ja7XgE0Xytd6'
    b'N09XOo5WtySv3GdIamukFbe7n3CGmUEnwWSON+r9K8kTTnirF5E3V8nlH2jkQCIG0gVm4PP6mlnpWvQaoyCmIEyVU2qIGrJT7Mqt'
    b'hbVz7FyKs0IWHrfKMxB4XDuaf7M4nK/EYkrtEQRLXjQVOrltloq5WWqrVAIq0bSiakqrulekH0JzFcw0a27wfpimqu/ZzefIkK+X'
    b'pFix4FxAsr+3eUBTFH/VSKfd2SxdooZcsiQF37ND7Ar/sSkX7nJFLD8CUliZL37PwMWqXC0d6FfIz7d0ffH5inPwwnNULwisF/vE'
    b'/Sl1xZsXo+Ja09zddf1bv1xRpbxKS34J6/wdKB2DVZitdMmQs8T3874/YNWLGT90waN0t0OZYMNNHLnCIjp4UXx08mZxEwP97406'
    b'jf8/UEsDBBQAAAAIAAAAIVxJPAIOJhYAAIRQAAAKAAAAc3R5bGVzLmNzc608247rOHLvC+w/KMdooD2RfHSXbGMGm90AwSKYRZB9'
    b'STA4D5REtbUtS44k92Ua/vdUkZREUrTbZ2Yxl7Ypqlgs1r2K3nVtO1gff/yDZeVt3XZOnx/oke6sgnTPexx2nBM50W5nrdzITT1v'
    b'GmxojYOZ53mFGOxI1dMCRmGM+FsxWlcNAFz5YeCFoRg7ngc+MfGjIBaDVfMMQ7Qso7IUQ/05G2p8mwRZkI8Ti+oIQynZkmzEJ38n'
    b'DYzFMY1LIsZeqramA4xmMHMCWVYdAizLLExHxJ86ShevH9um3Vlf/vrnn63/qumb9TN8/2JbX/5C+pwUFRkH/tI2fVuT3rbwjf5E'
    b'cjqCPQ8D7fqdldfkeHr0/dObHW78l1c7iU9vazarbBtAMYxcy4Oxr94msv7awFv2l7+1Q2v9nTS99Z///cX+8jOpn86N9R/tcKhy'
    b'+P5vp1NNrb//uxix/kYBmR6mOz3tKr5bdqY764V0j4y8fMmM5M9PXXtuivERO+IZH6d/b4YD7StAvWkb3M7lj3/4wfrI2jenr36t'
    b'mqdd1nYF7RwYgUdZW7xbH0fSPVXNzt1bx6pxXqtiOOz81D297eUlO6RdDSSHv7QZHmldV6eeWmSwPPfBcu3uKSOPUWiHob317I0X'
    b'ru2hg32dSAfzgVQPa8DK6eiJksGWN4CYAMnbxu5pTfPBrprTGdib0bhqDkCXYTGHWB9De84PDsmHqm12R9JUp3NN8Mvecl5p9lwN'
    b'zkBOzqF6OtTw3+BwukpYTVCtD/5MrLa38nPXw/dTW+GpTvN2RdWTrKaFQGP6DgD4G007OKSu21da7Ftgqmp4323CFCAQfZGBvg1O'
    b'QfO2Y1jv8Mxg3q5s83MPYtBXANn6aM8Dk0VgQws4tirE6aPsrP+lOp7abiDNsBfznLYse5Cf4IRH/MuhKgrafLM+ANNTTd7ZKvNb'
    b'MOXg2QffPgT2yS6rp3NHZ5aQnlofr8A6TtZR8rx7pvSEu0Rsd5wSFRJR4pdVmAdxku75ll8P1YB72/Tw90BJgUwpOBHoetx50+ZW'
    b'vutvQbnIvIesldiea3upvdnG6xFS1TQgcpuyI0fAmrMuMPGjB9oJhDYndf7oucCejuVbPwi6CfFer9d7vk8QMUZgch5aBTIQAp4e'
    b'KDLPLg5BIkYilqBZ9gS4Cl4e6LHf5RT5ZP+Pcz9U5TtwGnwF7mVqxcno8Aqaav9ETjs/ZueyQWrC8s/zwXAsnGug8WUPeGDPaOkw'
    b'yHCYrx057UFfwhQ2hkLubNwoosc9VwrVr3THNZmXAFFAVUWgynzgj7WCSHV8GmkY4F7FvtnnNvsHnDEo4WGHWyNVsy+rGtbcgUJ4'
    b'B8Va00dvbWUdvtLQvn9011bVvNBueNxsQ3Whfuja5onLNwgqp27kXuYZmfowcV3BRxLnI8gjINKQl5mGEvGALcsdLEWH/MCIx2mQ'
    b'MhIkSIFUUGCEQoxwbp6vGD61wDMowh1FDfRC2YKp+bBOpCjwlFwLKSvvi5vNtXRuHk6RSREl7p4pML4ee9vaeHGvbGR3aF9QMKaB'
    b'X0hXEQdUFGq9H0/kiX4btdFsZVQQO1IOKALjVr98mbdJMpBV8AX2Qnodb+YXZNGqAQ00ipUri7J0gHwfZdsdd4yB/gd4Rt7b9Jjt'
    b'z6KkpwqGhj1NSC9Ae+s9s4IHUrSvQHoHtSmKk7UKvSyjYVggcADsgBXpqb2p4RidAt0sTUCzus2f91xQ4nnf+FHoNLSR534XuQ/X'
    b'tq7g4lpbhoefpXm53SIeQqNJ6ieNXw6XzUtFXx3UnxUK0FVupU1xhypCz2XiRuHrgFaw/U0A4hGgeABuXsQU1sEbzYIztKfdxJeS'
    b'eglgph2wl6MQHSVGLoG/t/ESg56KRzU16gGfGR1fKAAJuu8xyU1RcrdL6IEBeBhp0KMtgx7I0FEparBCEywjoptjW1DwMrJeOw2m'
    b'6iXyBhN3SKaOcwSuvdZYhzGTZEzd1KXeVl1w9FwWYCUHRwMbqmDliZ/ooUDTQ6Cvp71FKEo4QWLXwONmTkeXC+2pAxNBix+H7oyK'
    b'SCDJUVgFbhhHqbJ9L4J4wxM4roptCXEBQkfe7tpaJ75BceO4g+p3x3QwHg+e++joWNyPV2DWJKO1vemB+WrqcC+n7abxHPQRE0U+'
    b'8DkKuOZWUIlrD1emsH/LGIz8G7tLFA0coDCWzEaZ53tUV1MSm7oWSD0SwzcRQ3imrxVELo12bKpl5tRSFBjzI+S9H8mb+Iwu2l71'
    b'uPe6cbrGt2LvrixplqqdmBFdSnRgVA7tCY2PDX9wsdPSSqqM6XlbP1EoJW9dGAnUoNOEn0a5Fdq0puUwuZ7/d67AcIpIZ3PqKpj0'
    b'7mQDfiFPqPSntyXKRkvTI51pLCzdJ/pH3pWLu5rELaAeLW8qA8/VkR89EAXrcZC7jg4nsPpI1xd8XFcRUZT4abTgEURCopkaj5CY'
    b'phCTCQggCZkf7lWwfMpFhjGtL0HKszIuMaJbMR1AXyqIsHKq2EeJ4Py7iegLED/15yOubH2Mh+fhi7pq4D7ErQPx3f0iggUOPAL3'
    b'D8536Kv0cw+Vx5mbHsJY1JIsErQ3LITv7Q1o+OHg5KQrkJ3b4gzrZ1372nP3FHxziADhqUJhJA7p5lyD57kFfbJXYAMjP7DcB/hI'
    b'gEmJlboP6++xq1sDsuq5pQufiEVNmP0JXBEwiBe59v/umMHgiIUCLRmupnqu2GTVcYn20la437Y50Q4dYQLs5RQUQjfp6J+6qtjj'
    b'/xxAGEYgVIE1z8emxzAaFPQjhNxlt7bmb5s4ggEpoEL/kJPHR69MJkA/kG6QURo3asAJnbKFqtV1uOrxRbL5ToW/QYaueuN5TlkH'
    b'u/OxD4SlVSTTM2uBmpx6uuspGBcyTIZyNBqAg4WalUEAMXpvz8OurN5ooUMfDnednmJ+wKNaRotLwLBg1w9OfqhqYD6WQ2I036Eh'
    b'EWEJP5kIE5e+92CnItZf9bQBneBwIlkaYGQ6eLdBeUXgj8F6yge4D/g6pqSAPc2vq3jJeGDW1A6iB9tDXll/CukGIlOKxvCC9TFG'
    b'oL4s5TmtgROWEXqF2V82xD/RPWr6soaQjOfM9hKH3La2Rud+5aeBH0a6YU38aDKsEY3KkDEBnj7zoYXuwpT0Wt3DbpdREBr6SUTO'
    b'Qm+QCKQUiIUrdiHyrV37hK63Yu51bbvlytbP/TCM7VWQBGEUr/e/gkgW9A1ifRWvOzx6Em+jIh63Xbp0y933m0DuS0B0XHZQKLnK'
    b'E/uVEljhfYE5LzssQnP0nlZZRtySxrF2IkbfJI22SRYwXUSBu3Oh4AwqaX+/GvZQudqbRNPFwaiK0WsX6thnYXKMYTILwgV2zM00'
    b'm0hh7vgUBQpLk0WT1UPHlhYOnNK5HuyREufuheqqdjVNRoeudia/Zio23NL1S8MW3oD5k1VU5hQgt0IZeFgI7Q5DHEsh4eQFYJLo'
    b'1p7Y+pq2+szzm2g+cq2aWrmxWjGYLYvRdFwHspQua/fl1huFdHaS0WHyp/qerghrX1Cm4W9zPlKQgx1o63MNiga+9zdW+qUgAxE8'
    b'5nAR+vFL6X2ZEpYrEtG8JMiSXZvfkQ37PgbQ4aJjIk5HZDuDedII2nmm7/aKiYLz7ogMAU6o6RNtQGTaVyXn5Jn9ahNYo96/kZJk'
    b'kcfkGKHLgmbF1YORgvQHClYqLbYZKVgkImM/k5PDVimQiOwAe0PkKu9RZhDxi01Yin+pzcf4gJl6a/rfnsNwRikd5aebVPwn7pa3'
    b'0ClgiO/h081Il6HKn3vrg6EKGO48tRrEMkxF1XEffsfx/YTltJztcjWYDvGJjLc7TyIdJQIfvtrO30vYLV0eAUIUQjDV64UvB9uL'
    b'XGYo1ERR6KOhXwkjJrS8yhSSgzRSFT9PfpQoYS7AnAh6a2UFJpTVqV9YZs2hZYklVRhyMGuPx4ulomc6bxm3Z33w0d0qCEM/8vb8'
    b'65hLGr8ig5OuA2R9K9AFa4bB+V+DsfGXUEIrlMw/2wdXVUx9/VgM3+yrD/MGK7COgygIJZa41KfbWxC7Un+nLDKSJLfeOdYn/aU8'
    b'JAFzt1ZMH8mb58IyzV2rVPAhnBQD+NY/WlAojD3m43hThGJiQkUubkuAZPe4Wl2NkIUaUiFLlkdE1xIAx5sV86x37dX8/R4jgRoG'
    b'NWZqAqbkCuIxgvvM0skIqInocQXQ8xDiLGuFt6qgY8ZLvP+9dmL7qZnQGw5mRmHn1DblmUVxIqA2BMvBvAYruDkhW0MEh1N1/l+R'
    b'2Ov7aKkvi5pEragueeQT0+DfG4kvF2cdNIiCUBwPqjPtanYqVdHDOUawBZfp9jzk7RHjKRHU+A+mOHMbJBhn3qr0YKI682OlZLM1'
    b'0urOjRdKFR8TjqyAIoevY7xH0zLkCsgEhRk4pQ/DYWkjVp75/ODMYCGkf1RI+ONw+mZrI823tZrX9Tw/8nMtJ4zBb0TvXaZcLFMu'
    b'lvFT34Wj0DLaJIzC5HfuZjwSAXMb05iS34m6BrMsCzdj0Vh7omin0Q6JNI6iq72vjjfpftGLgdlAiRLM9puOWC7luHOFRxNZvX0K'
    b'QNKOqXD2ZPo6NkSBw0ePRszHQN5UyVrJEx3sgWuf5FajLaY+I5YaZhUt4Qht3ZfDtA9MKlu+sQSzCkiYxYHqfOXofGkCrWfihfY3'
    b'oQeWAKAVXXtSGc/13cQLs+LarjDiQTL8ExLa7hzSjg1eQliFI4jpX9DretgA77qjxUAgLIOlnbuWGYiWUH9SEgKfZ1ciTFACJCW7'
    b'4o+5FTwstqF7g3pWcXMNm8XYfXLQmebzr+RB5ljaBEaOxUdnm/sUpHl/PdCOecxiutOda2rMGciTYAgOdTjzggjDoSTHqn7fGTR6'
    b'4WG3L6+20aLiRQueDv/ttQUfZcj2tw/ruTllUUzANb+/tKTVc2JRsGBtJMyb1kv8tztrxkK+1lMwsi2voPtjXeze9gFz/Lgsp+Dq'
    b'0RXYojdWAr6sRm/l2nDIHd3vKaEtPAvXS30mhD28SGXq3WAB3gb86NsKL/Cj95nr6F47f76MqB4vSjzyQ0zdjA6YUEPxQjHN21/2'
    b'ospUkLTQSH6+lhQWCJ2lJnZNpdU7xIJlPZAcSI1EbWgIJmOwyqMioL6GjmigZstglmDnf/W+MoUj/vim2D2Ss59aOwbJEXVjr4e8'
    b'MGgAbWXvqz+pjbjclqWod4TLescir2gG3h8JVnRMCm1THU9nllJknbVyh0Wk2c8x3a+miIRKpCBAg1Q06jHMfWclBqaXFkZr7JcR'
    b'+pBpJYzDR1hLwpkc+TygkW73t8t6tKK/9vf26M9N+kFie9hL7Uf2xovUNv3Ef1hPzfkNrdf6rjQXkVT1t6sbxTsba83RDbcBbPM3'
    b'YO2FiZ26duz/BqStsaGQBSqinzBl3YohEDJEQn71Nr5/3yUO6brGlc5rhQoKadaTnRi9hE1nzGDf4WVJmd6E6Z37WjXG9VTXXnNB'
    b'duDTWlh11yuSs9m1TsLSnCswwaDNhneM3QaqpLqDK3Gc1rkQ6bAnnap0pK2EzWMzecv6pzlJz1yxFeC3jHKGBnfZyNEU/olEg8Hs'
    b'WGguLlYPVnzCkcAGpkQo0+VKNOCyRoI+79q6zsgsHW4UxMTifWXxvB7Pey46TJc+Em931yrXIlqZs+8zYFhXg/u5H3IzDCCMYqOX'
    b'Ii0fhQsbNqPBfCDwHORlGCLc57kRJDpTBXiGJrxB7lNhJnykPFrn+Pe5Oy7FEv5irSt9amEcJ8VisrlkLvtUgR8Fvq4509TdJnp9'
    b'mvew+0HoRUEgLXWohtELPlZ9P35uzsfsnhhPanjwXeM9BmWpuTaXlF4ZXqSVp0d5CltMLxoii9KaOSLChmNjg8SEwpj/lHdtzIka'
    b'O/eNiVKB29xj8Fv7+1kTQZiQOM8id8ZaRfF2g6vkJ2QZaCNPXkPcHFMbK83q4krQEittv4YGze+6p5RITktyX/vpon1VEbrCi3zv'
    b'DvNm6pY2bSabuTIGD3p0SrdCnjQeM0AwivCY8NxSF/xcJefneUWg5/wSN8q28eVe8JlqqYUDy4oxU7j3e6+EpMu8zVjr1ePVa032'
    b's+kAn/0yNgAvmRHbHPSmZjnxN6fl+emmItmLeHx/HyOrcdpB+rDWK89zI2PK7r6gQxiMPS9stdMBvUFDC5mkJL0o1XgWuIDQ2CC+'
    b'oR+5UW7geK3/TFvf4Oss1pcSkH7oTs1QywrtwtvRFiurp5yceDLo6q2vlLXVY1uRO8ejQRgGYaFQonRLj+bFdrbDoo9SJYF23p7E'
    b'd7wbZPIPWDpZMlRj/K9OVq/5sHzM5K6KaAB5DO9uR0oYKnRixFWifDLLJJu04vewY4JNs3L2K8RqPLqJ08g05VZv9kRR39TjcTOJ'
    b'ES7oeyOyNubetUg9I8UTmAUQTFt8PhE0/3IfVWKyA9fvKwUqS+iFujhxlxUsFRV1N6aANIqCIkhUbZ16uUcvyi6uBfAjGD8JkyjR'
    b'am5+HLDWAyU2kuMAeFi27fBPyrrrOY6iOi5ObjoNltbGuoSCxnRJfQWbz2iiGtTUvYzzrtZMrtdlLpu6JQUjw1nii9gVgfCfjhCx'
    b'k0eweiXtemBK8JVZe5i4He/wJ3hRYs1//ALtB2UxP967fxwvu8NT0lRHvjw+BT/S2ngpv0SKyYsLvv2nZ/rOmpd6a5z0UXbtEQK3'
    b'8eJ+LF1SZZ9QmP/3kfVTW2gUxpmeNJF5Yxf24wtiS/NVpy3uVmC/47/iMf/ghGhchn1JV9CnCwLzbWc25MlDRA+5ORhT7//IKVcQ'
    b'TMIbCIr3VASXKWpzCCkaK2Sr5Sp9kN60/flyvOoAjHrvYry17ks+vbhmD7Amqn0uQKH+Dpm5dCs6JHhpS20Hl85B7YJXmwE4bPUK'
    b'ryKOPMK5SNcapzDaVEsDYDcvlbmXxU1BsUvpvl+sgzKUDFw9bl9ckpSvfimH5t9kRaOJBJt3MfdOT5ozEpVBubf5c+snOFe5+6Pd'
    b'5bmSf1g07eCGrpe+rudRLqJ6JV8/uZgzzqC98j03lY73nZd00GuQXD8Rkon9S1UL7aC0kpqcyp5IH17VHJF7S3OMjID3yOdl2TVh'
    b'TSQMtm9aXYSprkFQNTsntM3FcGFazm3I6fWxGLZwQmXpGKt1amepuO59MUvRqCpc9UL4orStLaVJlfxmurxtbUT7yq28+8ql3qQP'
    b'VSEZK5C3RQlAO6O65mdlEunbQRsrdWxSX7v24KXyvYeZcsr9Lq0dzefXgi/a1SFbuSVkIqFBzicrZKwxiHiDL2au0Oq3g018MJdT'
    b'J4s9Vwo0RBcpfRNfScl17RcQIlX2Mfd+XTPobHlNmgLu7o9yOmexp+BfykDP5AjDJStrSeJ5cpDOTz9NAZouBnHs1LTZhJ8xCyZ3'
    b'0CXL8ER2I9RcxVVjx333OTwV6QY5uOcnpCcD9BlzIXdy05TwdGHEb0TL7jSBS/OiZn7hvzrGYxdNG04KJBGevclcBJInfEWPe2b9'
    b'Lc2QNOr4czOR+pIcfn6qyl2jCtcwkgTzqv/C2Woy6zccHe0qslyqUAh3JSriXwUZf7B/mETgh+mGzxwKqT/9Jf/WjvaE16XANz6Q'
    b'lwrCO0xMKL8ZBv/+P1BLAQIUABQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAAAAAAAAAAAACAAQAAAAAubm9qZWt5bGxQSwECFAAU'
    b'AAAACAAAACFc0fBDsbwlAADtbQAAEQAAAAAAAAAAAAAAgAEpAAAAYW5hbHlzaXMtY2FzZXMuanNQSwECFAAUAAAACAAAACFc9X8+'
    b'EwIfAACpUgAAEwAAAAAAAAAAAAAAgAEUJgAAYW5hbHlzaXMtZXhwbGFpbi5qc1BLAQIUABQAAAAIAAAAIVxifF+9NgYAAKETAAAM'
    b'AAAAAAAAAAAAAACAAUdFAABhbmFseXNpcy5jc3NQSwECFAAUAAAACAAAACFclwIDFMsKAABEGwAACwAAAAAAAAAAAAAAgAGnSwAA'
    b'YW5hbHlzaXMuanNQSwECFAAUAAAACAAAACFcTu4vBoUgAACNawAABgAAAAAAAAAAAAAAgAGbVgAAYXBwLmpzUEsBAhQAFAAAAAgA'
    b'AAAhXL22AHiZZAAA+GQAABQAAAAAAAAAAAAAAIABRHcAAGFzc2V0cy9zZW91bHRlY2gucG5nUEsBAhQAFAAAAAgAAAAhXDjzn9mU'
    b'CQAA8BwAAAgAAAAAAAAAAAAAAIABD9wAAGZsb3cuY3NzUEsBAhQAFAAAAAgAAAAhXG9Tke9pDgAARyIAAAcAAAAAAAAAAAAAAIAB'
    b'yeUAAGZsb3cuanNQSwECFAAUAAAACAAAACFcVQAs9+ILAAB3JwAACgAAAAAAAAAAAAAAgAFX9AAAaW5kZXguaHRtbFBLAQIUABQA'
    b'AAAIAAAAIVxfh1+0mQQAAFYKAAAMAAAAAAAAAAAAAACAAWEAAQBpbmZlcmVuY2UuanNQSwECFAAUAAAACAAAACFcNk42IPsLAACh'
    b'KQAACAAAAAAAAAAAAAAAgAEkBQEAbGluZS5jc3NQSwECFAAUAAAACAAAACFcMbSWQFgEAADYCgAADAAAAAAAAAAAAAAAgAFFEQEA'
    b'cGFpci1tYXAuY3NzUEsBAhQAFAAAAAgAAAAhXOSRzmyGBgAAHBMAAAsAAAAAAAAAAAAAAIABxxUBAHBhaXItbWFwLmpzUEsBAhQA'
    b'FAAAAAgAAAAhXFh9KwtXCwAAbiwAABAAAAAAAAAAAAAAAIABdhwBAHByZXNlbnRhdGlvbi5jc3NQSwECFAAUAAAACAAAACFcWjw2'
    b'QiQMAACFIQAADwAAAAAAAAAAAAAAgAH7JwEAcHJlc2VudGF0aW9uLmpzUEsBAhQAFAAAAAgAAAAhXADiUZzbIAAAAFcAAA0AAAAA'
    b'AAAAAAAAAIABTDQBAHByb2R1Y3Rpb24uanNQSwECFAAUAAAACAAAACFcSTwCDiYWAACEUAAACgAAAAAAAAAAAAAAgAFSVQEAc3R5'
    b'bGVzLmNzc1BLBQYAAAAAEgASABQEAACgawEAAAA='
)

if __name__ == "__main__":
    main()
