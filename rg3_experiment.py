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
    b'UEsDBBQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAALm5vamVreWxsAwBQSwMEFAAAAAgAAAAhXBdAOhBjGAAA50IAABEAAABhbmFs'
    b'eXNpcy1jYXNlcy5qc51bbW8bR5L+vsD+h8kcNjNcjikpuXw4SaTg851vA2wcw75d4EAQhxE5FLnh286M7PgcAbTN5BS/rOVEsimH'
    b'0so4OXYWul3Gkh0ZK+8B91Puo2b4H66qunume2akeBewxWFPd3VXdb08Vd00zZxWLGnXf/oTTdOXPUfzfLdZ9fW5n/4Em6rdjudr'
    b'jle1e45W1HznUx+7X4ZOnSUTv+YKrtNr2VXHnCq/O1/SjcrUkqVVG9jNvK6/q8/q79rt3pxu6fP43PLxsYSPS/ho6AY8/na5S+0G'
    b'tv/d+/8wp6+Uq41KLsfXUV/uVP1mt6Mtuc2a2XDsmuN6luZ2r8Lflr3otHKMB01zHX/Z7WjGvG8vthzNdpv2GepR1I08PeQNvTTv'
    b'IxH4cEtGntMrtO2e2SiWYGhD86rdnlPUq92Wjj3yxvyU3ygZucJvus2OaRi5PJtO0/CNW8LXjOJit3YNhuDaiGLVabU8ouqWJMrw'
    b'HinT2/J0RUwQkQXh46uC12qCcGdyROuK3Vp2iFYNutI3GlhTVsZWlGyhdcEniqVkzOE8K4psYaaaY37iXOMitTS/6bccC7XAdzq+'
    b'l5ax57Ch1ZbteUUdRF21PedMz3Z9XavZvvQdxQ+0QfjsBfSlCdVtabwPfNG0uGb6JmbHBj5f5vJbzY7jmYVCwXNwQNVJrTd6Uag3'
    b'W77jmv/Y7bYcu8NkK96ieL2eLTOFpHGzRBdaCnSJZawZuYwlAd/2kmv3Gqcuy5jvAe2M5eM0vZhXhXS7W3NaF90ucOKY7nLH0jp2'
    b'24lIc8Pt+O41sNurzU6te7Vw6V/e//ezF87+8t8uf3i5AGO8chn+Fprt3jJIQ/vsM01vtu0lRwfLgnav12r67JFmqzBe9c/0XGVO'
    b'nua637O0Ov6HZfidFZiRZi5Uu8uwcXMKt9ejxVqsFwxRhsPnzKz23s/93pSJf/N1+NfJrchiYPPSAi8AJQ9mvO7awGR7Vg/uPA9X'
    b'R+H2INwaAifeNc932rbfrM7qx/uDyRcvsdF3oaXedGqzenj4crK5rjP6jHAblAJIkn156MnYE7i62jIYo+l3fbtlXckVS/SUv2JN'
    b'56Z4n5bTWfIbSb/VveK4V5rOVTOxQ3W73Ww1iYGOc1X7CPQwx83PK16v+bDmF+NwZyO4OQz2DnTLrQOD26Pg3u7k/l6wsxre3p3c'
    b'PtStdqs3q3/0y4u6Ve10ZvVzFy5whmANXVcz2Wwgeq1b18qgZZJKXP7nC5c/vkQKYalvfv3h5Q8/vkBvKtHCxdJxC4umpEAL+uTz'
    b'e2xBGvjxcOsg+NNh+Kyv6Tlm4V451qU5QaxZ18x3hBgKDdszSZFzkWjAIHxqs8qV3Jy6hh4zgGLKGohG1Jl3K9jL1WLM3qVuFfvm'
    b'sDnqGs26xGfNFXrLXsPkJATNFXkTSQ+94seLvwH3VAAn55mxauYUUwEl/cSpFc+6rn2tUHe7bVNMaJllYpJPBAIvlhISX7x2GckW'
    b'2XzMaVFDSQwSjq0HTYXIhotFNiSXFF99pshpErElt7sMI1H72TO1Eq36TC41GqX5lsOhqzxeuAKFYas+Y0E/C8efn5klMjAtfT+7'
    b'XGUNSEgo9kqu4HVd3zRtaxGEtVhgI8/Y/EGVPHm2i3bTRVtLS9CMZM3dHtqRogySQqN55UDWndpJkrYENTTMk8igvZ5ORjCqsgKh'
    b'x2/aLdWxc1vl785B0HS7LUbOm0tpK7cVr8gUslBv2T46n3qxVC/8qDbpsf/UE2tbvPZrG8K6jV6vGO0MDrZ7sDPsQRmBKPIc+G4c'
    b'BAtSlpdaAXc1fOflyTJ2+y2ovvPXkS3jYitFdcmWVu41un63UkzMmlgRTUE+oXgdNXRWn9z/8viHnePxV+DAnVoTm8LdB+HGJjX5'
    b'ruMk/T+iBNuFboOdyXBj8vju8Q/92NOLaOM6ttftMNcC8bXRXGqk3LfzKcBy1ADW66/c9LlMYkVBNIqUTAHEvpeKQhUW7NnFmEjL'
    b'wZjrN7o1Apu1JmkPj8zhK/g30pWAwedR9i5mUIuJ5Iu69r8/aHpeFn85Y3glr2vB3X74ehjPxOZC6WnvvqvJgyjeoEzcuq5MHEEi'
    b'5kU48ZWiNHgu3RsBcTEVkTM6snmxO1sCIDg+hcUmxAVl4DSZBqoVI4Fxnbkft1hyhSSALYEIgWtX9UisKWK/5kuqIC2z6XkQ5RDR'
    b'XAaXhzMWmrVItcxmzWoieMJ23132G+VmBSm/Qy09UB5oyGVRrgOirBWV/UvTZdMTlmjWcsm9E+RjpJaaBIKEf9npgDPwihEsUzpK'
    b'oKoDwvAQVpFUCvDG8fyEUjBNop6Q6/GZQYAzOUqump1lZ07tL2Es2qu6Y0PMhOGCCPwDQgirEiPl1cfYyVSaI3CDoH86l59RuVtJ'
    b'y8Tj4kDsKJOqqDG4PFM5Y8OfHM9bp633WHbF0A2CGlZN4ChPmZbDApYJKY4vuL2uhTujyVer2mRjiG1Pj+BppB2/eBM8GcE/bXJ3'
    b'DbpPNp4XdEsVCF96LPX3tAUtA0WHj9bCwYimengQPNzV4rn1PCeCmboevOpPBmPrtG4zUTdtsrkRbh3SwrRZTU+uTmfDYaysP3yx'
    b'ef14PII8RguHq+Hhk3BroLGYEdwEENEnvkEKjMTxuK8FX3wdvoaGV6vB778M7g+0cJtGhatAY3s13LqbEk/sK3UmAU2WfIooLpTZ'
    b'l9f8D4cWqEHQ0tLyZBIhi6VuuGfh+C/hxiC4NSgojmNFcd3CBCM7Z9kkeCVQNRtSY9gFaTCLHEUaUgAR+vbZi6VpmUnYbkBdWvhk'
    b'fPz9AWcy+MPz4N4hNgOL4fZTLXj2O+o0Pjze3yHdGn8VbkH2kucayyZg1SaQ1TbwIE8Ce3v8oh9+uyUmeDwKdn5AQuHwxuThU9yG'
    b'YP8AdEFDYezDpgyOhMI9+iJ8xHZnLi2KpCAgDjc7zc7S+aa/UHC7VUDHFqaozVqi45UIxlyiXinabXA+jShzwUEAU02VyOI1wE0Q'
    b'zZHMR9gffcb1lVzkdctWFe26WoBcvVqod0rTudREVXt5qeEX2Xws5sTj6h0wymnIe3ncyO7l96jXCdGZTYBPjEjCASuuhUONC8vt'
    b'RVg/G4lumbmsD3K4u9+sx/rOe8xUkEPSZNgy1J8Ha2RfG0PQGAs6qobF6bP1nEaf9wD69U6SPtke+jR9cvs1WKUW3toKb45hPLqF'
    b'4/2X1MYUGxTs+OVe8GrAPOP4eP8o3DpSbP8Eo6MkXIiSrbvQ9M6Dlvmo934uq520i95AjzP0rTRdmElInlunPtnYDG+/1M7+6hw6'
    b'BUgZ/e755qdOzXwPxGHBwtfC8XNmQLwTUVS6ob8Lb63yUCC8FbGsBbefBjtP0YKDh8/BM4fP1hRjirhd0QA3OfIi+RIzAR6kgXrC'
    b'lUD2h34hvLkXPgMjfrQX/H5PC0cDwI6RbxkH699B2+7x/hvM924OtcmDUfAduJftteOX/w0eYBNpwCaHDx+QgwbHiBuU8ChKskie'
    b'gmalQICeZXdAMeB3R+H+GhC9IdaBIePWl0T4yXiy8R2Fn7kTNjyTcUhcs6Gt7f/CbtUVaXlVDFqRQ/AIhXmlYuEDQnVyVwH3ToFf'
    b'fgOINbotdUei1kgj3j8NPXBxcTlPtnbCZw8oHpJ8KKrd2Qu2jkC0uC3Bnd3g6aE2WX8Tft4XivXDobRB0CO8g+EW1XiycRBuIAJJ'
    b'ow0la+GUMFu7tUWRmtk8wpZ9iDyH43C3T8q08UabXyzp+YjNvD4/tViiKJNCDBS6NKDPNZ5Fsa/wM7x1A3UGWaKpwtHR6egoU8bz'
    b'bOfEu3qvxHYd1Z+LFMSCcEzPm3GvvHj0OxQhnxIyYFxq04UPpmOIpecZRepmSRLiMpE6SvSxM7zi8kNAQVCCcFWma4sesgJAGvlE'
    b'Ljliyo+ZqiNTAu7Ey4Ie8cQRzonDQlpQfkfiKZNmncWZDFYTBcj4qAFSPt9k5zY870+k/dFpQ615pTRf80vRucv8FHybr9VK85Di'
    b'dztL8IYXBRCk02EHa9fmvbbdapUYBtXOz2hRT1Zyk2xTEgoSoHHJc5WrjWt6CdQe9Xa0A7uIKm/k1fIFsRGduMBaa/gHeDCyarHV'
    b'Rhcw+Ic8lVWyfqzaKCm/Up+hEs4vsI4r0lZqOSnHjF/KCWzcmkxieRbVsKGdZolXk5EYi3cy7aiRk47mQ3Ii2U24Vc6a41YByxVN'
    b'PIez6MhCHF2AQZsz09M/xzdT7E20hzMg9Z8ZsCsGAo5XZB3gOA2FNpiS26xCXii2u8xL/bEoWME/b5CnwnSkL+yMvMP+y+D+poaR'
    b'/9XIsGIJWTFzmGlUIr9VNsKdQfjiQKFCw7HUc8mpgqoZFonL74nPPH3WOwoZZpnhcDe485KPqPfEJxvhdypsgKoty55zzvacojHf'
    b'k/TZq7qOg8hcgy89uwmcnHFpPbqwLQ1Auh6//e0yJHtgv7p08muqjC/w7TNPFA3sE3JuzNJRbwwZ4hRHETuBh+ikhnUSqSIl1wuR'
    b'wceLYo7TyAhuHLPN24uLLjsxLuohBMudUTTfAc9fNTyYG8FMG9vhH96gd8P4CkF4dRg82QKsSwkXLB3Aki68DKai4z4s0Dx7MTc/'
    b'hdOUMH6LtI0NErwOEAUREBrs8IgHToq2kpyZbgKel31EVPdDAB/ZmN2TXZmew5dMoyMqsYInOysxVt0qsDeZjLQ3isjEbNE4OUjE'
    b'ehCl1brMIe3l5uHxQR+35iZgUzAXiiRoI1EhAtDM5JFArFlKEzzbnmzflTcRstSHB6rFasHrQTh6ToLfH4CjmGzssIwDOieqDbpq'
    b'txARE8apxELxTvAYLd9kJo4y4pZxgq2n9kKPY3HCyNMz1+OZs5GUqbiP5GrSfiS1mngfqUCRsWPB86Nwpx9VkHZE4kPC3gmeUtEp'
    b'uIc1plH4+LtI9DzZY7BIvkUQYfiOdxXCI/di0KPWktwYYQkPXRJDFUY4+B7SK1KBx2OYgZAs6YlhsQMkSG8tCFZOHPZTQ4Obf4wN'
    b'NRrHz59Y1DozUwHwAtkZLbrWSqya39Mplg1BpFAo8NoFO32Xz10tgzkQQ/XcHrw8t+x36/W3O2qCXCgJHHLiYDNxpMKK0723SIl6'
    b'p+dC4m4ASOJsy3bb3lsRfedHqHIAWO6Rn7BYYc7QpsA/mj00mx7ajCVNG7+t41vQYSHLFRXX1GeK7PaQgRcdwDjP1GcMK4rTLF8B'
    b'uAjOAhJ9fDPA/GWdHMj4u/COKJolAgc4sodHwbNVTKDD7aEobzzEhgUjsiXlVhjXqDY7zSzXGbegKVS6LtRnrDpHqxXq1CmWOpL/'
    b'zlVyGcujch05TGDjeP+Il2Gla2DxXR8jGVxR7SkkZTAcDHap3nr4BEKQFr4YBt/uBS82MIE/P0N5J/cBrOwLKQBIDySCeeszwD6P'
    b'Dih4pMQJ49kQzCBR4LduBHeeY/kgeNKnQoIUyaNiESSOYysFDpAYi5FInVbX54mwiP5nL1JtJoq5yv24xt+XmNeMEl6M0pvHLyC4'
    b'PFiDXBUAB/QBdxPLEGECCkA4DFSCO7uaUmElH3iopWiHOzfIG0Z8cRFsDIJtVohJ8o/oKQELDM5ylMILaYjKXDwfZbYsOkDMDF+N'
    b'RdmBa0zstUURgccQZYGxxEidyyk1wo3niBcgEYScKdVckEUlJEXvWbNRsWLnZxl8jansPLX9wM1ACJkbcCKtwZsgCfuHppQDwLJe'
    b'5AFSuxaM14//Z51K5LBRiGFo1WhssTsQ9c0o0P3tjgDvmjBPcHa5+re5gksfn0Omws3+qf4AuqDGzRAIG/ePX98NHx9yzJvFpOTp'
    b'AI+jRcLuUKjfOwi3H6BpwLvg6RCFgNJj+s0ck6gsMjfAMQvzBBJGQwtV97Da6RSViyqGct/FSNxjohSdHQeKfBkoRPdIKIqy8wPe'
    b'lQRM58ysIZdL3CLEC7MZV5sSMbZXpGnozgy//CVuP2Xcn0nFvhgfsMcK6oO8QjpxLUllT764YpIdWsKnxdKnvAXmVC+dRZO6CwXK'
    b'rBfcQs3xAaw4Iuy67MWs8X/9dSMauJKzKOC+bfD1r/Xwhotqf9SIFihvIjly7kJGeIEEdZkZYrprPzrflBRTZIgJk4NcWjYRIylV'
    b'doKWy3BQwjPRVe70auNlqq4PFX8zKkJyctCYbYApnvnRHk9h0JUkfClNwMyKGxQsCJ0SD3vh9lrwX3dpCaqPP1DrynwG5ublqvMa'
    b'koZtx3AEJNC6JxsHwZ3XfJXEfJI0y6nIWY7+nGXEWFW4hHYU33aLTNLkd1LAfvC66ApAxzJ/Zt6vDQ3KJTjFTtpxLQe09lc9yHYw'
    b'dzBz8AazNJAgpFX03CYc2aYUSjTXsRl0OL4Yx3v2FqgAhV+nouG9nFKG0n+m40UoqpkzGehIXi43Jitt1W4bFKCJhsktg0RyxnHd'
    b'ruvF2yrOU4ZCiaIAJTrEwXv/ELUAnWzqWAY986P/pF6QNQ/XT7ERxdJOjOwnh3RmMcoIKo9QBABLEjoQc8DViHGKaeXdPmKPLF4I'
    b'NzKHkGlJHJJlwnPyDbfXgRLahXrSgYl1AtsPpdIB6PLxnxFdDvGsHBU7Xn0S1tKpqISrpV0SPLKox/jOMhN+SRKllHEZFC98ZwSK'
    b'2DRoMG8udN3mUrNjtwBESOpoJbuBubQBV9bUbpVUebjn/KsDT0X+awyjBz1bZ1r2te6yj9oQqSs7qgK5jClxuLMLvCodxNHVQeRL'
    b'Hz4A2XNkQXpwfxB+0yeftbb2Nl7dCL9ZQwjNjz4B1yCQY2dmqAyDbelgFN8C4oxFnTQpjjZlPmhV62NE9bBo1ETw1sHO0wh3Zukk'
    b'plZiEfGx52gH64h4Rvr9gPTl6x3JBDJRElsJOyGkQxzk564aA3juIrHBgb96PIhHP7ICWggC0f9Pbhy8JfJTkig5M0oCUmZc8s6g'
    b'HPh8wb11KpGCad4bojWGj8fosIw8V3teTOBo62TlTr6SFFpUGvIGnlnxZAu1ijZNEi3bZBID7SxtN/ie1/Idmfi+VAqiipu1RYKX'
    b'VO00lWLNgqGZhnrXs6fe8jRyvEzOcr5euoCbDCPtOIQoJf1UiOAJfVTi+PGSqrgCBHAkeHZXaNKfDoNv99hNqQTWkrUgpT2yPxXa'
    b'PwQTJ12Ty/ZShkyaGcEM2g8F4DArgERw7xUCD77Am8NgdUe5sTHhZ51R6kjISAhApOusMH/24mnVe6mEIAp46gmAuBvDBcqZx7yn'
    b'j4XGwffU/MVXYJBogxi0RXBAM9nYZmcQyGr6lCKKZug8h30WzagEfHM4udWn8ksqT2c7TuWCWzdQK0RJBDK+0UBpeA8bKlY5zhHk'
    b'NJ+dU8T3x2Wz4vc4DCsyAvbzy8T3eDBewqxY8kSxQqKJKDfVlZkEJokp01mEPFViOM0lpqpYWadE4fbn4McJe0fSwLsKmMtGAT1Z'
    b'Ncoqo4jTHHF0KrseHlG4AxGwmxeXkqGNLE+UJuIkiOvKKgZTZlCwYfyUk99kZafs8WEq3k+TBB2/5ikc+7mYOB6QDmGxvqCcplBl'
    b'MaP6xiXA+DkhLMjnB8eHYzB7ZukIKAUiunmENqFipg//KQZ9BGBBj5+MhW+IdAZtcYymTMWzV+sUXCLXA6oJphebPPn4+3tAJVhj'
    b'hISjE06ElTXZetWjDXABoCcTApMnn24gTTwOIswg/Nkw2NmlW1a3VmGS8PGBuC4HKResHPI35S4rwV8ZX6MTmAwHeMsEmXq0ClS1'
    b'4MU6dxjB1yPmEiIdi64BJWMVZFUnllMAZxsn/e7HiH9lkSi58HtXQFg+CxA/tGA/tbTYkUBUvsBrXnQ+gPfMsUNZDBenBJV8Plkk'
    b'UX61uWKVp63pBE7tdT32E42Ymt3xWnTT9FzDqX6S8VscbFZTsei2kaJnPAkRecM3ayDnVLrGDV0uIUIApRLiXw6xoJwdM1NuiaXd'
    b'ciEbE5yDRHQy8hGfGZfQ8MR9kLjRxc1NjmWcAWRvs58sEMtcyQVZpZjN2KWQTxEnARFF1VgWSjKxTOaTGIvKBk5lWEy/8OY6+tLo'
    b'+zT/Dj1Pl4JmKsV5dqMrZ2B9AbN6RhS/1PmXSiJSnJSJCokwxyRxbAo9XFAPDsQFSIKUZPT7AwJCIxlcJrIZkvXmUfiHN+QVhngf'
    b'EC8psK3k2AVPRNmUBUrMvLwhsobhH2GZzLui7iB+QhTHs5HvMdMiSLNBsB0WJm7rybpM2GW8HvTXIn8oq18i3hGikZZUbdidJSwu'
    b'SjD8xRCBG/qurENscTTA5+A7k6QrnQieazl4aE3d0Mfz4Xz13LUjAyNQTQTawnGIn3yyk2fLuQKOoFN1ZhnAzsc+Ih9XbvJRPpyv'
    b'z+Tt5WqeqprKL8HjX01hNYp+CC5+a439VnL0w53/B1BLAwQUAAAACAAAACFc0VkxCEcOAACUIAAAEwAAAGFuYWx5c2lzLWV4cGxh'
    b'aW4uanOdWV9z08YWf++nUNVpbWNHToDSNkTJpECYzhTK0PKU8TDClhMNtuRKMkmHMuMkLteQME24MXHATs00IYEJrUsccC7hpV/l'
    b'vlnr73DP2V3Jkh2g3JdEWu2e/39+Zx0ORwR5VLj5kSCIeUsVLNvUkrZ4Gt6Thm7ZgmollZwqyMINJZNXce/3sEWfCtP3iGSquYyS'
    b'VMPxyc9GRsVQIj4VE5LTuC+MRIHsZ+Kw+JmSzZ0WY+IIPmdsfBzFxyl8DIkhePwxb9D1EK5/cuKr0yIcvxWZTE4nIqc/gud0Xk/a'
    b'mqELVkZLqWFbszNqDKW0Vd22IgJjZ6p23tSF0Iilst0pxVYGNGWAnpLFUJQejIbE0ZHpE6Pe60icvrnkcIFTGA2hNW4FRMiqipU3'
    b'1SxuDZt5PZZWFeCrulIw293kq1YsZxqpfNK2bskzmp4yZqTL509c/f7cxe+/u3zadyBpZPJZXXaPSWnY/I2eUmfDaXk0LV1Xf5Jl'
    b'9yu+RWLClGnkc5Y8OZmITSYSjBgIJGkpOG6Y55TkdDispWJaRB5lsrnMTGVGduWa1FKJScad0xAELS2EL+az11RT0qwJTddsNQxn'
    b'IhHOcxLZ2Gbenp7UEgkpl7em6Xd2/hb/z/3BjvQbMqcqpmXoYfY9aD4doo6zGkxIGVWfsqejfGHIXWBcUNaPe/cKP/8sfNy7P+JK'
    b'pOczGb/taTxbHkspnVHscMS/A5yuu4lgQeCD5dRwWIldA9Mq0WuxwUhcjwlpRctcVmxV7uUc1/3ErJypKql+clY+G5sFgvA/Gp4d'
    b'QJ6RY8eOA3GfpuzwEaoErI2sjyLLqKK4FxR7WrJ+NO0wo3hMP+aKfyw8NOA+RyL9jrPVWXtCSdqGaYVvZo2UmolZqm4Z5uW8fivo'
    b'x7RmWrZM90haNmeYtqInVfBTTNCVrCqzEhOm26SMck3NBMxuym6QBLLO4xajByOBM+osVCVdQUllRheY28r4pdFBHt1jgth+USBP'
    b'amRtmRSrghhFWaKi0G7cd7aXBFKvdu6X4K0IGwRS3CAby0Ln1zvtV3X4VnYaBefXYnj8UqTdKMDhABPJNia0WTUVPhEBgs78H6Rc'
    b'JNvLknD8ZLtRBWKHyJFsrgidcsWpvQG6z0mtCcwKZGNLIK9bpLYkiVzSYZC0McdPkVoFJSS1IsrUbjVAmGLnUdF5XBWYPkcK6Wwd'
    b'Cs5Bsb2/3CnvSAIyI48bnfJTpr1zd1UYv0Q3PdghD5pOdcd50uAsUUGydpuslahUwXplmmqGmdmE0oSBOCaKw1B9s0omIyQzimXJ'
    b'IlRf305xtLN6CEzI3R3BhAQIRU2/wULC368EsljtrFW4E1BnV5T77b1DgTxYcV6WwvAPXTQYE+DN+e2OMBSBoo2MWcn2AgjCBh5k'
    b't/yl7OFJ0SPIDL9OagWhvb/r+vv2vU65yvmLMYyVBhp0vuLsNtFanfI6ubuPe8AHZLOAhOCcs9pwaoee3EUBT5RWweLrrXazgLyc'
    b'xV3YAn5xuTovi0ADjd/+q0EOXK5ADhnxTZ2lZeDPKDadJ4eSmIhxdcw0qrO26/y2KzAB0WP8HFmokfkGOrv9V5MeX9xBh0O4MBVQ'
    b'OfYkQIQ7vy+htZk9UdrO3QPg20MGFX3WcJ7sOk8hjvo4v2r5+XFSFUpqu0yqh8jcaTTIQ9hXAtdu0MDCc0AISTqLm85Wq8uNZstC'
    b'rd1qeuSK/XxZOHD6zF6dct3PomuzbCYHRuN6O+UlMMZO+3UFqXUWCs58tRtwPFHQThe+vYQu4Zx9EVRxs4kxZ/GJQrphAjnnY8Yl'
    b'5YptLJPfIfH2Wi6RWpPadaHki//OShUW0fIQiUCPZjBoBbkKkdSrOji5T3XWlf15MZlUAPLFZqZ/Ssg8Rya9qirRep3w759ScvJ7'
    b'Mnv8yhlMX65rKMqKvm0qAB/0qQnNlkwjOZ5PBhM+Dpm3TBo7vIC5x6AzailK+HL/oSMzXdGtGdUEIVN+CXOGBg0D8F5KuwF/bIB5'
    b'4Z6mMCaCD8jDVXBDAawGEJQ9YJGGZbCxSHnC4ZFUanQEYLKhTwEh2jRQGLYwYuUAI3RZg21F2OVrR3QzbKJY07McpQ104yhiKMqj'
    b'NORJTCqbYB+BPFomtdYRYlBPvl8O+OfjD/4M8IW/nj05kLjJLHrL6/9uRZ0CoS+C7lC/NQT7UIGqRUDv2MIeNp17DXiGrudsVMTE'
    b'JIUZ6YxhmGEtfjKSgKZINovQNeHU+iF59kZw5mp4gL+sQH15USLbLVyrYC141zIcTUxqn55MBKcELatMqR5CoW8x+rcfoCgY/bL7'
    b'UWLanUunAf+7ODCGSPW6TDXJKrNhSZLoKfiA/+WuRcJ0XdIQtn+XDuOxIDbJKtZ1NdVlp5qmYV6AxTNGHuI0sNUw1fOGwTdLSbpB'
    b'SudGexb0vqZMbWDJLoExxnQMzv5g4MKwt6D/YEwAzvNToKC+e1Zk5QWTglZfKIWGqU1pupLxbeLfht3dATiGKvqk6VFn+B3aZA3A'
    b'jj6Vxvwu8K1HhgeDPR/9IePpMZ9vfAc8D+GeSGRYDEhMgannIl7GjCu5nGqeUSw1OBjQEZLyAljJuEVF2kefAZpa+fsVWbhDm+af'
    b'h+3GsgiILkzpyzK2FHFM7Ky+Ib9AB6sWyUGlu5PCi/1daAto1o0V2tA3ltv7z2kD3ASoAg1wjwISvi/SD3yoYB7qpQXLY3/m4kVg'
    b'j80EOFAkG4m6vgUVeDvbqDjPXtMOJUZpbEACi1HmVNiFkBWwrBhFRvSdCood6qCFWBoIA1hAAO2dD7RpCosaq06hKqHJnHstehiB'
    b'GWi19pw22AXEI9CfwUqb7b03tLvy0xUfqiHzu+Th084D2n6R8d0tUvzLbZcBWN3jBN7dA75wtksARgTXfwyXYI2DtgBfAbORTYAu'
    b'fFhwJaPgut0q0Tmi8kf7xQ6pt/yIj4aFR7HZfrEE+ldIbaW3aw+jh6g1Qa3toh/3vCjRCECw0HCxFeItoI1oilpv7xDt4+IMGj8o'
    b'/N1NL4wA4dWWnfom2S4FGEf+j7bKWyiK9GeLbIPQlTnwHgKCbqPsa11YLt/XubraDx2HmHIxJGLrukCBOiyuPmWBdii5seeGQJ0+'
    b'IfJi0SWQl1WnvkW1Z8MSIIKhwcFjtFh7MGMIWv6nOYQEnXITlek82Oof03g7/YD+jdxoYQoB4OncrqOBmOQw92zC3BMaDuFIt9cM'
    b'HQ06vCurd3d7lv5ew//ATu81UuOGat7Q1JlvtawGc3dP6/yHoVEpkdZjCmTL1fZesU8pjM61X9CsOE9VdrqTEgQSwmF3niluYkjz'
    b'ANhecv5d59mH+dVNJ7JYo8nSDWnPWj73HBlrriQ0iF6ukkdLrgitUqfiplP7P4fOfMvNfA7PUeh7ACIPYHzePUIGGF8KUFjcqrJY'
    b'o+PE7XsgOxZfJj4F/6UKeQljVwMNQcsanwQgYquBEiF0KkWysevVTfzwCwY3Gx8hoGBghODd4Txwkv+nUdtuVEmxDqUJ6ulWv8sg'
    b'KV9W6RVE5TYdmhmTvSL10kHlPTnNvOYWWDZfLsI8NUeV8MtNZ2MYkR/XOuVKe6/uDYj0FIEYAWVxDOJRBl7Y3gDtsQZ11qEstnAC'
    b'83Bv1/1MPGepQMoltzbg7UNlE9ISjpE3q+DP9+jBZi//HQXWfd/kF5zkfGMjBOzePtQE3q3oaPhoGTCz4F50UP+j2zpzdDLGCWke'
    b'nA0SL8y5PXSlitclXQ3fkugsYbVszoSMltklunhU3nEzUo+ymgem/f2QGxRHzgevMcdc09bbB0tjYswza64bItsFSBoBqeEwXuX+'
    b'9Az630KBX4n5Y9ZpNJzfmn+/6lRanXuH/AxZL/AEpIMAUCb1ZWpPL7Q7v+6CFZxlNHmPWjx8qHaQAA8ouqAtlF40uTm9VyR15iSu'
    b'eIHe6KCRua4VNAGgIWbunD+aumrTlNziavuVfXvKUChBs4aHTCAfivyWyQVk/uSIuWZxX52FO3hfCB2E3zrxoGm/aEBM0VzitZTV'
    b'rm/OUknWGuxm4QOK1Ftr0ogiTJtqWhanbTtnDcfj02omJyl5G3C0dR1gezaezBj5FC7Hjw8OnYqfu3glfsHIpGBKnBlP3dAs1Ry4'
    b'An+s83mI03hay6hW/PyVb84OnP1yYmj888+/Hvji1NlTAyeHPv9yYPzUxJmBwRNfnfji66/OnDh75pw0bWdFwVbMKdWWxavXYPi+'
    b'LkKny8iibhg5VVdNQYdhJA0YVjXF0XEumRdh3ITlJvhkJK6MvtXV7MrC72N//+qpUhhYtFpgbndvslzIhicfN3kdounfWwShHSFQ'
    b'8C7vMKXcwl/sXvmVengyP7mxgwGPgIZfmuK15uI+7Tjr7iUaVkC+GLw5pnYIYkMwnaonwXymW1MC9ZTfh9FS362KFRo/3Uri3ta9'
    b'tZKwg4Fc8sU2Ctm5vQ82697autXRV4eDZR3D2n8h716rl8vQeqll72/66rGLOVjFBg1opXrqvGCwu9EgjwrvKAlUw4D8lKmD3ZLW'
    b'Cc4eq/lmobO+2i8BjRrKnl86ejf9JTC5CxYwv6GOzbNc5r9xPHzac+nIyjGrKjhBYqb3NpteCwO4Jy+ev7PysUgJpAO70+N3y4w7'
    b'vcnp4hV/yDlbdfdCHn8zwd8voG7D+xwHBsyQbj1Ef6Eqbpf1AwIcil+1fDvxgnmpwNDUHA6JmAQ+UZqBnPyXwBrTYwQcbpP3f6BD'
    b'MeAjcCELhyDc6C+CMzMzkk3vV7HKSYY5Fbche0xNyVjxKSxKiq3dUOO+lPrEntbM1FV1VsnmMupVRTeySuanqynVZrcYH1LkfqCs'
    b'J4B1bybQjr9Y9Qpd5KjJIKbegOzWk+owhxBRn5zdsaH7+/Y5vPTUdPmm76fCmP9WLhacLIDGrQherPwPUEsDBBQAAAAIAAAAIVzg'
    b'UxQkZwgAAEQeAAAMAAAAYW5hbHlzaXMuY3NzrVnbbuM2EH1fYP9BqFEg7lqurrYsoUX/Y9EHSqRsIrpBouO4wf57hxRFkbp4vd2+'
    b'JJFEDufGM2cmm7LGpLBRhYp7Rzvr4/Mny7Jtiuz2WpB442V+GjqJepvdURVvTg4mBI1vUZmSNt7kYXo6HcfXb7QuCIs3WZSeck+8'
    b'z+qibuM31L7Aiup1Cy+/ff60h8U5rTCtztbF2+mPjXgibxSTKiPWxRfPTU0r1ml/WhhbHyVqz7SKnYnEj1vdYjttCXqNXwlpbFQU'
    b'Sf1G2ryob/atRU2MqvvtQlpi7gR3YNo1BbrH55bi5AwrXad5h1Wbpq3xNWN2VsNSRuuqs7uiZjEpG3Yf91V1pYSijNVt9xUjhuxX'
    b'OOGPX2iJzuSXv63+nRJln9v62vDPzZWRFhYsyetIQbhEsJtW9o1idlGm91FtaPa6ZEPQvCfSV1HzbjnW0rY/LUzfxs15Qd4TVNBz'
    b'ZVNGyi7OSAW6CXkhyMvritkd/YfErguPepy7a8oKsl0940+ra1BlffAjYlDG8vcuKZPbBQ6y4VNGwGwepgcS5roKaa7QzxMhm25N'
    b'r4zVw7Fu0iDMYx774BHuoBSSBpIajLG6uqDY2vh+4IZH+cFuEabXTvgyRdkrD1mF443rutgj0v5NmmYIo6SgFbEvhJ4vLHb3Xpjw'
    b'iMlnj3tvbqtwaEwryErKJt5dNSa+8LTerXzM6+zawaXsaFoQ60PaYdzI/oJvpfpCq/XDJvLqK+N2cm9Lj02EygV2necdwMJoyJj4'
    b'MmOHpOqT1GZ1wxN1ZfUk+GlRZ68Plw75ZuwYzkprsK3UUmZNhnFof7Xghw13A95AMMGF17Lq4pY0BLEXfwcxL9H7i7Nz83a7FYnp'
    b'r57yXUSQCjw8M5icuXLWcBH0G8Dv8BxWHkDYuuCvqOUw3ZKuI7CBtVe+3ky/zdFJj9nBvEkH3/HRavo9JfaURmnmGmK91AsDZ7ig'
    b'eZ6vnyDM7G02rf1fTJLOfCqJZBzdE9yKnef/urWMyEpgBv8zQOW4Y6hlSb/X5nmWFahsXtyAb3677bxD875NWih+shpMNDKri9Co'
    b'F8bxlD/B1thd2ISq7kYmW7z1LRv4m1GoDaMvRqCTOoOqO3cfcK0hJ3kK/1USTNHLmJ1RwL/01EWr3tpJgKnsJb6g7gUThmjRfa0b'
    b'Uv293a5doO/529wFtnUxurLago/f/osaM+cN7tLsRe/S3qPnmPYOzlu2xdBpIcK7Z6KoBZ4bqgQuEg1Vf3tyJcqZhHTL7ZF1tnux'
    b'DjwPr1wp8DgbEA9+vbiO8+vOPXJnaZirKTHliVwtDfSSpu6EOnAInEnfiCIJRnIehitlaa+9Pb9pvsdvGpc7oxOqOHKivZ2wimjC'
    b'KpzMDTwn6cl2xqnXtGKP1gzZsLi4p+RDJShoSdnaUkHqFWtDtPohpIoc7gRvfnNGODpIOOqdpHNLAWCzvmABHY4iACEPQMCFmEQr'
    b'SMBWKJeCWPGw2XsnCIFaCjm3ftkhVMWA4DzMs4SRd9ZnbooKBF2H1GS4F3qKyJ34QPzcSWb6hUI/bqQbzfULQylZ9jA/kO/eEp1w'
    b'hgT0BqAPesjUzpC8YV7b9e9fxBqZkgXJ2XreyhvRr/r+8ZhZHxPG2efdVnPePgqmQXKcaWylXHZvSA9bugFxgTrozS60wItH6qmt'
    b'NZCDMZxwjtxsXNCxtuZAMZAHNz9AvpiK+aHO1vdONDXl6Cge1vbAUq+RUa5HuKRHCS2sUgOA4oRPaz2E/cbJCvyuriX0ElnMUHot'
    b'UMufOzOzRVXIWkIqAYeaEifAI905R9UgicfV7NBieoKYDp2rOsN0qAlp8wAj2hKoQSQT1g/dPjSMvClX2MxfnEz9nOFBsvs1fQdH'
    b'GwcNOpoR0mPs+hDjKfSY/YQ/tMhPRMM8vsfpiphzkOHtct9zu9wfZFSg+vNNFgJyHaa6c1jaDCMhm9chw9vHcX8aAWYGxvIGGLLg'
    b'OJsMdURpLKmOtTEHTrvFrTrum1TJMqXuzHnNArfSqdgDGjiZr5g6mTrw/vFagj9Wxjym3tNrNFmlJPVgDAxmYPHKxacMY6znm8ql'
    b'VXA8JNm17WC3gAzSLh8ax/DzlVe0ZURe2SVmDCMGqgZquu758cBQASYDghGBVdoLivaTVZLzDsvjDGvkZY9RTIsgr20GEvKmaiRf'
    b'SlHIESDXAtnnpVabZuqchrOFZKU4PkaXw9xTk7nptTCf67F8ZB72cK4nGDdphakoAb99mZzQfGmMXD/OdVpSwuAPvHoClEqsORiz'
    b'SbWroF8Kahy1YD5arik9t8MESq+ouzGwa9JyW/sv6vFBDk5IAAfAPJsuAljnSd/HnTciyTgcKFDTAUOUf8zAdxqJZ8vGePbFdDPD'
    b'isvN6t/GC/wgiHrrBQWPeSQSuOKMQv2R78DLqr7yBgqCa/Hfs+CwC0EYfir3oJADmEHujhNGFEZzMWmN70LMZKGi6h74/biyDY+5'
    b'fcIROcwi2NMnXadIkRNGC/JDVFxN2Xgfswt4I6ime8kc1mVyHzXv9Uf2Q0mt62vPKXpx3WB3OkAbe9gN/zUBMdCX3rfbZOSh/tC3'
    b'9PGSw3kxQw4dIEgQ8d89iWtlXdU/MkgRZVNRse0TVfRn+sP1ycrCRMtoIaeTl6f1nje4MljdT4n83jTsd/8/i1fkYmVG48l2uiNF'
    b'rrrppVlSFJizpN4Nq4MkkdeRNsFRs5MBHThkWe5RWzIWby1+7mGYwMxUOkzGW4rr6Z3yYw3lP+msWV84b2wds4N1nmprdALw2Bv+'
    b'kiNkcdBw3ltctoDjOggHGggb58v/oEQTFzctyUnbQWOBrxk0GGUtSmBV2/0Xfsj2Q5fzgSpa9oUSwIkA9lh7N+oswjk4sLVvIPzz'
    b'p38BUEsDBBQAAAAIAAAAIVwZXh4zKQYAAN0QAAALAAAAYW5hbHlzaXMuanOtWG2PE1UU/m7if7jcD3QmnQ6C35adkpWgEhZNwJiY'
    b'pjGzndvdgelMnTvdpVk3wVANQoh8YLXRVmtcFA2J60LImuAf2t7+B899m7d2QYhfYO7LeXvOc865XcMwkVNH22++gRDuUYJoEvut'
    b'BJ/lG60opAmipJX48IUc1OC7CDVw0u8Sii0U9oLAQphNBuzgKZr+8Wh67xCxwV/TOw+PnjxH02e3pz99jdhoMhvuoumTp0eH+7hp'
    b'aS2B3/ETrgZLSTYeotnu6OjJgE3uo+n+N0oVOtofscEEdn5nu7cRm4zY3REXmw0H7MfH2q68BTe4aTbcm301YeND9s+D6b0HiN3d'
    b'm303TH3gLjQhSP5/uxeKCFHbDz0/XDca10nfQhvE5SsLeSRx/WDVXSNB0+KgJCRMTImZBinxk4Bc9AAjJYbOIey7NbFfw1XQiJbE'
    b'Ttf1Y+LVPusRyo1KpLUaN6RbJAYtlWXP30StwKXU4VLyANcrVWXfljvVyvIpuFmvFNSsRV4/c0WeIPCorLXj+iGuL2+cQb7n4EpV'
    b'RVGtcENKmlvYOAPrkkGtdUk5rRyISdKLQ7CkaJOzpuBF8FnhgIAZ5MawCji0AfHW+nNO8Eiq2hS4L1JBkecmbo1s+h4JW4QLSXX1'
    b'ZdrrdNy4D5K5rHGf9UEJAa0jj6ze06HCv9IsfKmoFN47JQKBBs/nX1dJABejmBrXIWgLiQiBOxuR3yK0xJ21XpLAh/Ph2jUQssGF'
    b'2CfU0Jftjts1JCdDt0OaplPPAJGyiNejg+VCgdqNCaUE0tp2A0qwhKztcq9qPNI4CgRw4B9PRP540w16eVQrVW6YwyEt1CumfS3y'
    b'Q6NSMctp5/CCahBfj6NeN59hrjGQ+VD2Urxq4nLOH8hk1wVDWgCQ5+tlQb2qQiyXoLQEyinpRB4JsnSIZTkBwjh1oK2RGwm2sN9x'
    b'1wluCuC5P059WyMuBWQ44shxpNQ5PPvyHruzN7tziJcwGz+d/nnIfrupy/sluZZuNbjG5osS/vopF84ek29hPcv34pQhzQLo6gM2'
    b'GP8nWrwyMVQvf/38AwPmOOlSKOhc0VNFh6IPMqzZ7iSbY5PZrXHWH9N2LmGjuM5+ec6+h9ky/GL27UOYLTfZ7aGcW8M9tv8IPkfs'
    b'1hixH+7DIEJHBzdhJKlumutpxZbMc1Hr+q3rlCMsqSlhxdhMIz5WiHfXrKxSPTkWljsU0L3bS2C4WPjoYJ8d/sz+HiJ2MJz++hhb'
    b'kpi2ukLN6iIFtBv4vG7Yswfs2UiM6bvjVFac0sz1UyIdx5RrTEKPxMY2JSGN4iu90EKiGsWXbswWkhm4JHqrNLNTquk4ihIYgV7U'
    b'6nV4U18nyYWA8M93+hc9A0vI3NAN+tSnWHPGbyPjBJe1235Mtcj5DT/wUgNIKLf9MCTx+x9dXl0wrtWoK0CP0veFflE13oL3xBZs'
    b'Rlv2lffePu9SQu1ok8SbPtkyTPNFoqcLohdudAOY5anwqnhZFVW8ZCRrUs+P5HneV6qL22rB2sIHjNLub0If6EZADJi8mhd6tpbK'
    b'OZ9V5QEgLlIAj6i4r70wsJ0Lwyw8iPjzC56vKaskKS2UbSiG57dEUBn/9DrjXlPV5ecF+igPbN5hKUnstGLQCcfhnuSIVL4runRm'
    b'oDQ8YJ8Dl51n06fk9VLR6bNlewXgVoLAwI25gdDEpt2O4gtua8NYS8LcEEQI1jb4u5LA+IJmTAycH0DY4uc6poK72QKdPInmr10W'
    b'o8hxZKjZGNkxXzUG9cb5f6P4WLyMHCeFuzF/57wyvNB52d/elSFoquRIl293GVbzwc+TS1CrWDPzNSJgUq/ZHDAkED8CSWBHXcJV'
    b'wZe2oJsugrDTDnxWhbS4fevwWm7svTy2Yt/WHRmcyNrbpysfrKx+cvXi1UJRC5bCPS1ixz1ojI35mi6XfalYcmXcLBgQ7s4bUO9D'
    b'K60xqbVYcscqdeN1HtziCZdvOTsFMV7mILag9gvX1G8YuCkEzi2YEfxAZ4g7Y8JPuPlbwoXCNW0Hkrqo8aoGbxbmYvHHqqYMytlb'
    b'yfK9LdmTzflLpE+XUMO2bT32sqdxU/zdgndTC+FuHHm9VkJxk4O2Yxqm+Gn/L1BLAwQUAAAACAAAACFcfHGihUkhAAD7bgAABgAA'
    b'AGFwcC5qc6U8bW8cx3nfC/Q/jDZOvBfdnSS7yAcyNCHLUiNElgTRTVAQh2Z5t8dbaW/3urtHiWUIKC5jKJYDv9SM6VZSJUBNnMJA'
    b'FVuOZdT50vyTfCSP/6HPy7zvHik7+iDezjzzzDPPzDxv88yEYUssvSK2/vZvhAimZSzKqkj6VbCIBf08KyvxglgSyQChBnl/Oo6z'
    b'qrseV+fTGH++unlxECaDlgVfxlmZF9DoZpIN8pvda3//8j+tnL+8cuWaBbSRlEmeuUA/ubhy8cplCygZT6ZVXJQAtjWOo2xBBIfv'
    b'/mr/y4f7Tz4I2mIcDxIqnD1+f7b7MRdWRRxD0f5nT2YPdw/e3Dv49CmUpkkWRwWC7jw83Ns9/Pd39r+8HWzbVE/SpKKeiggoGgPs'
    b'wd1PZnfuzR7szO7vzf744eyP9wBTuVlW8Tiqkj728vnO4VtfmLqqgIphEg+wp2dfHH78oayze6riW9Xr+SBOqbdBVae2GGLvD+4d'
    b'/Prx4bufHjy8M3v78eHbz3DI6QSqXr901cGYjKP12KA0QG3Rz5BB5y5fdklIqjQmWCQG2frLX3Mf4uC/Pzn4NXZFSHEc958e/M+z'
    b'2e9um6ooi9LNMimZ8v3PvxaHu09nO/clo7HRm5/CsMXs7r3ZR0+crscxLjDqGwuFiPr9aRH1NxdUgRBZNCYkD3cPP949eHcH8A7i'
    b'sl8kkwoWDdXszD57iugPP9oTs4f3Dj+4I2AViNlv3oefSNHBH+8c/OevZvd3xMHvHhw+eEccfLUzu/fJ7MEvD+7eObj7uBu0VXfF'
    b'NMXuQm4icCbufiFOSmTyuyX+/KVQ/VKHBkE/SvvTNKoAS7hVTWARZtvwX15FKe2u1WoC6KpMlrXFz8IXAG4bCuFvtk244RdWbv+s'
    b'x2i3JfpJEfdpszQy6ODJ7SYG8VTB1Ck+3Pv64BHMx96d2bNHh7v3HJ7dfQxfmmF7x3PKZRTQPpd1e4+RdUdwajjZViwC7iCbhvDj'
    b'Z8wexGwYhaA+c4A3UZo2cObBp4d7OIr60rFHa7NhDsued/UczxP1fTxPshpPsnk8yeo8GZ6p8+PCGQH7e/anD2e/edqwm+Qymn18'
    b'W2jO4UqYPXoCMoxlrhm7OHj/PQEC4fD9e/tPbsPe/2T/f2HVvPUB7LbZnb2DR/fFmdlH7wmo3P/qndl/vDP73fvz2PaS+PNHos67'
    b'hmJvUX0jhtpMfUl8X2Ah/6UFpzhMvRo2W59y/dV5jn9s8dYH5ZEMoG9bwuEKXZVCC7jPKrcqpnGvrWRgNY0YyF6eqArymwgMf7rQ'
    b'oBqpFiy3V23BrbiBW9xtWapWUqav2kJ9frONnj+6MhpPUntoTIYZdBcLvEFZtVykBFtUlu4Q9AS7tJxwxkDctHGmqU9mPq36+Ti+'
    b'FK2xRjQ2xoUU/jrV9ugqQGjGtpHEN2GF4ohQ84J6ha9JXAzzYhxl/Zh0JBkoUM62CNoAaEdAAVsRsmGKEOkkcKchAOUMAEPgSl78'
    b'GGhcUJ31ozK+kKSMmpkmSy+CaZFN05S/rvBIZBEj5znSrSVGLjWti+im+gmUV2ixDKO0jKEm3ohx2uiztrzzaVaVr25em6LtlsU3'
    b'xU/j6Mbr0SRkCzCNK5w1ZPpqj2m8Zj6z6XiNzTls6bZSNsX5jWQQA3cBKEArFOuH06yPskrEbHSGVbQOyFNYQJdBvrXFRpRO45aa'
    b'OCY1TgGFtlj7RQyTe960555hLoYi1Jha0Kqrv6C9/m1BU2fixBKxj1ogj8/lWQWooQ3VLyr9VE0LpJu+t53BrE2rKs/CFJdhm02y'
    b'tsizc2nSvwETBmPtw7w0jUqxIWAUML1BIDGoYSFVmxPiogQyFWVcna3ACoOKOAyiIok6RASab/jXZo0iwxlvAwKwUsoyHgQW4abD'
    b'aDA4vwEEX0rAds7iIgz6OMhAD7f1HOzKSV2VITIrX7uu+QL4i3iSRv343ChJB0Wchd1u98radaCiC50WSVyG2KA7hgUXriaDNmnF'
    b'HklhXIhXCHOY0VICX6bVauh+kMDOjqS3I7YUqYG0IAJQDSvQV7YeylWOThLCtrqTaLBSRUUVvgwTdTpoLXqoyyK0MLL71C2mWdkd'
    b'glAIC5LHXRIsYmlpieWU/P7e96BKiiGrUpVQNUkgq5K+a1RsOFSwf/aNqPC7ISlX62aSTGJ0EhqGTAjK1VVnCG27o7Y9gl73ep5k'
    b'YfDzoNWr9TLKq5xnav7uScbrgVp5XD+JqhHuYB78pMgH035VwpLp8WisPVT0ARDhuyXObfnTpBrBXoBNUJWnVMtTQUssE9TJYHlj'
    b'aeMHnZdOv/SDMy+dPhOIBSq3NkmKwsNdZifR/doDC+v3s50/iNnHz/afgoWmdLe1pQdxPx/A4sP9HpWbWT94jh3FwjyEOdZsImlo'
    b'ZHx3FHF9SyGyK3GBY6XDwj55leCAnka7i/9k9KfCP9uKLmhPBk0X1On5qD8KQ2kciIQjEqK/yiXAQewGpiMerCY9+AyqCfIvGGbA'
    b'34Va7ZBrK6jtnTwJS8NQaIgvmXhQI57w6Tdwip3Wn6Bg50Y34k1vaa3Cto/B/c8LNK+zfJxk/BHfItkIaHrAGun+rgKCXlcbqqE1'
    b'FW3iTTIou2mcrVcjWxqfsDDrKdkihQMD/svtD9FoioBkYrhCT1a+IQNXlfjLWx+A6bcDTg+a8KdhTYFnMNu5J/Y/35m9+eRw96EA'
    b'U17MPnpr9vYXynjfdmaaOkJdrgYuTtkjd2BZZy4h30hCBEPYAcuMolvlF5Jb8SB8mSbzzOnTYJlTTUtXnaG98F1vVfPI5ZCPHu8S'
    b'SWiC326Y4OkEjcmrUVKUoTexuCtRQoOVgaKhCH2RkcDKs0yaDZo70jWoang1k9ZJei17MitrkkG9LklU3TL5l1j8/OeEcAVWKcG1'
    b'uBjB7HYtUY3QSj5fFDmoVTcgcvE1sf/FpyA5yKm9+/jgt9p71WuejbOqiWbtQ/JArwtNodRsiwoARwPVbCEg6RXvbdyPSPGG/Lze'
    b'O4pecjh/8z44JGL/2RPwIpHs2f2vZ1/tHe7uoa8y233bWo2mf7UckHbqaUFcJiUcGkJg/kqrWIoLnFVdusGl1wkWgKtu2c9hEQEc'
    b'gEHBhiq43lNbYduyFU6dEijJBAGJpISxxkBPlGQomUHgvFiia9LJh51hng7E2atdcZb9A+KsGE/RCxlF0DoC14rs7VFeVN0G/5LW'
    b'Ki5N21yAxY9LsMLpszQ4kwp6HH2CcINqLU1e8W82kKg2lHHBSocBN9oiAmkOnIvQXd6APy3Y7y9tK2tJbpZ8cvYqUIW9ksGAZAFT'
    b'p/0YBHx7jRZWhDheWRJr+HcZhrog1hiJMYnIiLyYJVUSpRzZDNEf03sTXQak8RpKY6IRftlGOgCzpFGORdDyVzTxfIlpDl3GmrUl'
    b'O5GLn0x9s+5lv6rSthG2QeeWsUcLAdiEWBiYDGvWmmhgINdEpEmtmWcKs5zblkvW1nOgbjWNs0blXAIkZr9/6aQ6VqoBliWLNpRE'
    b'6SJ0IKTlqSHoe9HtCUYgLK4YEN8mgmWAv0jZW8rgBbQXibig1VXqzBnGogYkCmtgNt0IRJzuECE1WHsEAMv8ngNrVp03lFGel/E5'
    b'NSBHr7ljXHT1n7WN0rxP+hRt4Srv52zfB6OqmpQLAYr6IyAW6ltuWqRSVf7DtUsG+6iIh2a5ARCYZ1HRH12Nimhckq2mud92mH5c'
    b'K56KtjUDx7XggInjKR1HGG7qtuP02JqRK0yUB/ijBUEzRoYN2gpskTdtDRiIi9EDl/Cm2xE42nmxqRzjFaQgVIVETzsI2oCvcVty'
    b'nEmwOl+UhUV00ytRISWvmMNJUEgBJN2cokq6VJlx2SAursIYwyaXOx5PEjCWo/Ra3ne8FF5Lg3gIOqJkbaOcCRZGr+Z5GkdZS1pJ'
    b'jsG2nucDp420wDoKoWtvcx+w0E9gQ21004hdazi7ESvEbCawQUW/lU0VbslPRrxgyAAjA3SpmsAuiIYKNaZglbnGKIHIiH81+q2r'
    b'weunBdjPQW/R0pITqCFnjP9GU3TRTksI8L5glwNYQoXw54dyKIp3tT0MFlxcjtCAWZKgQDtTtehCgjm1keTT8g3sGmPuquACFgwn'
    b'Ghwsp7OiSoB/60U+nQhwzzFOWOVgaY5AsooECyY5GvdgSkX9Ii/ZvGL49WQjLsUoSoeiX+ACpHEBwrKruhjkZhw8uYZ2ngywTSfg'
    b'Lhog2nRDtyyxvrbFzVGSxiKsMY0CIi5rWCcq1pmtSiGEybQchcEldFGk/wOzdUrwikP3Rdd0BNdXE/K2aHW2DDac3JNLIoTmHYvb'
    b'LWgR0mGHmRI030I8BKEN8X2NzJUIyrRGMjliIaMuImjRWrK8KRNmhw2LgRZr//qR3AHIE7mtORznbe6ihqEeasAwEgCBfgToDn4h'
    b'TRTCNMWkK7VoRKAuqDqQcJU2GwrPZCAMx0MhKjcSOqAziz46tnm/S5sS3HLTOeF1g8U4dDPDpjFw1vWLybv3MGHAFymjVsG1K+fA'
    b'e3802wHXfXfn4MGeOPj909nDX1AwxPW0Pnqv4aT8KR2B4tHegzsYDNj92g8GQLlxv9S8O9PKEn2FxF+oEh0oouHNb8bxdQ0DA7Dy'
    b'IhbslIbWqma9kmuW+RQB92+BTTRKBoMYLdQTCk/dfKrBeqC4KM/KdITXCdgbg9U9DpENsg6OBbC6E2uPzDri4snQp28Bbu/MnC8g'
    b'5ul4HBWbHWNtuogtvCo/hhgkP3rYweHu04O7X1H05v47QR23MlBdzJwCQ8jop8VtmLThlJhIi67WVC/j//vSy8rAde0GtBBu/8m9'
    b'wNnL8kwOtbkVC2skIFojAv55GhebK+Qn5sXZNA2DVdyyHYmpByAqtNiP09SNaECBiwB4UxV5tl4bmSJsldoooaA6caMAajB4QjhN'
    b'I33yZetaGS28EW+2ZTCwJ/Kh8M4rZJiwVVO+sK+mFChuDEl6+lcGk1kYqnMZuWjlUvAZGb7IXOR+OtzLUvAiTBrG7k6KF4Pei6Yf'
    b'2YPHM27ctQ/CLFAptRh110pF8Kin018TrR8kG3bIBxRNNJmAuAkNRCVPwiRqUittCwPK50BOTgcTEAwsfrV0BoGY16icrpUwgCmS'
    b'i8KeB2oFHi1dbK0CVvBAs6ddYVq4/44EhuloOMyyMLUsUeXqzwYDmqWxDJ/4YU0lRpQbaaIU5AG5xu00cyUPHVkt1KOhKn+lcRt7'
    b'x/BMXagXOJ+3G2JI5AK2OAITJC4XVKhLFejZogVNp/kLolGfrNqnRq5yWbXctp7GKGVpHaeWuI4TSjJXnf3LRlKYWo6nQZ9n+uCe'
    b'AuKv+KbpCSkORlF55WYWOgkLvNOVI2KZpsZ5k9jxJIaZausiml0kWPqtiG67EY1x7UytcdmjciSs8Jo+8wo09LYnHEmMYzxznuax'
    b'maW1CafcoRqxUkXPXj576R9XLq508424wDF2KXlOqhY63ZBqiPQPbkFH+ajkLLK6ZIpVS9a1oFANwdHixDWkac55HJOLWu/g8x1x'
    b'NSrLK8WFKEnFwTu3Z4+emKD7fCOp6eD5KKNkTpYA/F9FYJ8WJPrtMbhmEw7IM46c7TxWOaXPYaY5DUlJ29KbtTZIUjacpBJ32ozi'
    b'CBccVcl8jTd+BGVhq5tkZVxUIP+0uFm1B4Xps88ezb4Co+OzvYPffspGFmXeioMnv5/dxcxUkxSwwWEvHlyrp80E6TnUTj7ItzYj'
    b'GUktI3MlBB4B93POtejnabBII1HayRzgeUbCWj7Y9If7KpTpIXomQYMUEkrMGFMnZMuCaOs1HeOwVsXOG7j6LUYM+GDEljo2A64N'
    b'QXLcIpZK7HwMSxA2qR5TK1ALHZ8qIffHvGwJFL9e8gLH/OyOFp4jG2IuokV/QM6h5XaTJReolOig3ppNWSd3SEnKQLoS9re0I7sK'
    b'Y9fxNyUl8k/oT4A8ppSsb7lV9Ri+5YQseoF533eW+sE7i7DRqqC/dkYWvUj+HJT2Ry0A7oBqGVkzgO2EpqUA8zTR5oVV25+W4RZG'
    b'UGBBr/SLPE0XsHbbRrzd5iVrLT5nFtGLKKvNlGIHVwvYRUW1GQYd6DBfxz4xQdQ+A+eD7xoOO0tNClUsDyw43JS8x89BDYhRuUMR'
    b'zuDbbpJPkjO+LUrC6ghLM6r6I0rrc9WRzONYYkXsHhhR8NPTOoiGYqnc0D9i4o22oaK78vyvnAe/4YWB0ejGHjpZXtU9WeOcY2LE'
    b'/me3QYlQwryTN467R/YqTQ5MIfdvURy8u2NjMA6xGqHrCRv7Bg9igI/KRNYUj6MJhd1kpoxtqrVN6lBbXtfRG6vJMrRD9ibdlCw6'
    b'zjdd9C3BZGC8Lw7cS4vP2lgupc+5s5afY2ttz191hgx31eV6rLXxq+Vm0lPtlakaLouiQYFijkDS5yMOCen7Ttiyi9oZFp+nWcne'
    b'V8seM5sMunpek1NnZTVZ80DRWZVVo8iBb8U2YedKr/rT3Vs903PyixRHuiXg4Q3kroIlJB6zGv3VoVqunu4tAwAlsBjXwZcPbriE'
    b'aMFZ8OwFQ7lK3iTjZlXmyoJSiydV2Wu0c8j99CZWNvDkgTbIjF7lGIVSk4xK7lWdqSvV5TfaWzgxzYdstR0FeuSEWogg7+rI2Ogw'
    b'a2FNB6dqXRoQP2SyJi07GmKrtahW1JqvE3B1SHJqMSkVcQ/nbwcrAkqWiRMExRJUc46bu2ot5p43U5Ok2Qg63N053HlCl9Ee3lP2'
    b'aoNh8w3lIWrV+SKP/Vpo0ZHr+BvLPUsXU/6SdX6MI/WDjpqy+naXDebOstrdMnnMio2Vk0jlkQd//ijApSCHw7ErxFsPXnnDbgpd'
    b'caUdAsA2yaAZXFOI273wErRNbiyJoLaURI24ARZtFdxgJ7xhN4G7GRVyb4IICwIPGlWUi17VZLjUnRqvX/FD8ZIbVSNXTEPZjkUy'
    b'sBKpmRxHTmMoUWzpvgcxGGxpA0v1/E5wYuPxpNrsEFL8pPy6R0/2//AUD4T4zOBwd+/g7Q+Fl5j31EsENZJiUa0GuTNTvkKj+x0m'
    b'69OCemP2YV62VmAErVYrp2yTzTqwVyZg6EcTGXCl9TkvHbrlqhVmih9CVpRw6LbUtDB0beuMXpa9WouPSbRpnGi004TixRdfU4En'
    b'Aq2bt5gyxtqdrkG/4nwtLZkLXxzfuD1781PBd23pkh5lRZIYrdWBhSqrVahE3ypjjnELvl7FfbRrGe9MeA/WU1TmWa/t3jRT94Dp'
    b'XlabB0RsKVsE2nBlmO6T2aAbrV7PCgRIUT2EOQC7drrWqNPlge8R82nZRnQ+60+nJeY4mGGLQD4AYiKQ7WvRYB3EG+4s5DR/4q01'
    b'C0Ze1COFRieqgYNyjMqD+4NBWYcD7nJDWmtu2LGbm7ZPW6Jqso/H+UZ8DlCE+XAICsTJ8velohdQlhfLffl0EZTgrecQUvOMwzBB'
    b'PU/UoGHlk/Bdv6jX1V5HowL2LtJQRtIVeVEI9S2pYM8vYJXEuTqWcSjvNqogtHWLzraS3cQWebJGsJYikbDqxpIB4a5wiUhLd1jk'
    b'4/PS2vWMX0mPa/nyHaWhNHm50I/52IMatrxD156jLz2y/IRFiwe1NvM0uOLut9HgmrnDuOAJ0tgalKM1v6Cpj4Gk6UJAHdmvj9E2'
    b'WcHkbsTI4QqnR/B4mrmjuGkGtGx+I20Ljn1hN3XtizSPBh2u9kwbTaNl2vg+cjRYoaa+f5wMjl6+JCXYkzshI632jShPYNhZgg3Q'
    b'3TJN+nHoygcrgxC2+TfPH8SjkZU0AbFASaz4eVWr0UYJAfwCztl3z6xDSagLzfW0thlS7RIbMjXJ1t+ApRJmFjJ5kSDDiyuX8n6U'
    b'xvJOYHAj7/z4GmiBrXF0KxlPxxeKiFC9lqwnVbkg/m67oRMUeBLlWlS00eCfTCvY/zpmO07KEvDrmQWwptuZBC1vAtu0y3uzytEd'
    b'dqdZgoI5lHhRw9HplTQ2jInFpNQEgHffFju5nA/icF6n85QlU+Jcl9FDlV3PU+0cgh50xlGBN0wDSX7zpU57Abm7gw+JWATRkmlz'
    b'rmH99rLwD6aNWTOs3aWhTcWI6HLdsEsfrVb95KOMpTlosYiL6ByNyO5Qayc6LGHmW7K6S6uRpAizj2V1WyGyvFMvXpLfajDGJF14'
    b'LMTJeDaMumbMZDiXjTXWqLBbJBnMJmZA48omiaWOMCkEy+XqpnMRZesx+OqAuDuqxukFeoaIW3rd4F0ude2HZpovA40T5PfrmOYI'
    b'P4EX8D9sNqyJbuma6BbWRLewxgRXoBtuDv8zXdyG/l+iYthP+P9JcSbu/AA2FFQxpFIVG/xZVvGED9c3g0YASwdY6L0xwkaxWcn7'
    b'BnkJv+bzp1HssMyxRCJe7ZIXvlwW1O968xTODcMoZMJ0yaNt1TQCxkaOVAhH02/31+Z29QM2vgkxsDZ+LTcCMJgtDh9tcb356Iy0'
    b'obo37x1zSR2MvFH5WXpZX3dPqgSDdb3FKYeo62CRSuLxCtuiauSuW7dRdMtr1NStWnoGzgNzOE5t2rIpxkTkmwsryRro1fW2LywB'
    b'nU2CHwBz5I7lHOG/Rn3vQYGQ0k5WtNYWakEAf6TMWzcyT5+QQasmd4xl25xIl0QnkwvmqhubYC/lWaX2WedADDzPKtGEmeBBpx8V'
    b'ZEC6MUOTlKccV+3WkkNrUKXJRixDRP7RmIdBHoWB13Hh7MVLlguMRVfPrqz4WNX1peZ8Vi9Ny3EJ+lF2Te13ebcjdE3IFlrsJ2x5'
    b'YTpnUVELCkqUiw6ITg12pAzgNvC+wY6Q07Ke02TLLgziPLk9+9dfyIAbpQo9ezR7uLv/5ANMrsZHjt77BJnomcbLVuTJH3JTwi0H'
    b'hY7oS7+V53CYY022P0AlqC34lozJr3Y4g86BxUqG9XeHE7q00dXTW41TnlGkTb1F5MQaNAc8hacOIszxmrVIKeHBD3NZQS4rhKPR'
    b'Mq1ugNILT+qokdXpUYEjNnqcUHqT2X8R5aeREG5ko5kLxF3jhsGabXLu2FsxPmEtkOuiaTU5dtrQRR9/iFMkhT9YRfQOkh7fN/fQ'
    b'7Dthrnzc4qRQFA/ban+50SqZGuLft3WjC+q+fsMNYUW0cmLmpZhjUzu/PKqZ+JEWwLobvr4cNbln/WkBw6bs5Yl94S+CpYkxvHnw'
    b'NR11LOXIPJvyNXm57KgHfdacqzA6tcmOIyHVc24G8FOTq8QyKwEDEGASYGmLXGLVCT8D2Vy87QyTOB3YLSSmtF5jX8V+Qd7R7MyB'
    b'PcELBxUIrw5rYOa5rw5PjdUs5HYgAkP/xBNwaWY5b4a16lq7AfHR6LhZYGFSK7iGyrDUX+SklLP6qEwLulBly5aj+NHyks39dk1D'
    b'bbmyzmpy9O19Yx+dlbU6l5wF1LVptiDf7FAXvjlXHeS2fF5sofbgmPMQm39nVz7jVi7wwwjGZlEPJFiJsPpZuFJmhJfblkGKw1OR'
    b'fUUMcCSfGH7UDpmdIzbMziryVMae9V3u0n/KiJHo7LdySUo+WEv+0PFGsp++rbqRc2W1PlFDbc1cra6m4ss0r5ZoSRBkx4ygg1WB'
    b'yypNxiRCkSedCVifCNsiZDqtTYJ6Tx3Mx0LLHCi5mRc3yklEu9NQ2yxLw+A7Gly8Iki8d0Yc3YJpjIYYda9Rwn/Mur0EW2sZpS7J'
    b'yVtVuIXRwA18Z0OvfNp+bf1e1oKwnYDCrHD54KDzSpY2GZvTpsApiH8UlSNfw8qcfifHXwZuz5jkdYp0MijSGaNZQfD0HoCp0CtK'
    b'FbsvZal7A/REltnnYDAhbNPpTlxdQ8p9qlV0/0fPQb0zTosPjac71lOE/o5xz/FjWCIlBw1cYlw2LNsfCw6opNPiivf6U8PziIbT'
    b'hnmwPRuko5IzP443y26S9dPpAFxUTTZOgBmDdSihna88w0u4DXywp+4UWtg1AGs65Y7W6E4sufxqPc+7BZwC8B3Ky1KY3OlDUYqn'
    b'nmUTve6U2FpKN2vNzw+qK9y1qH/D0d1zVsockY9ZPKpf52iE5YBw7wGxLdUmjuKk0QpYcM0lHItZGWUypgfGAjUoNiOMEeEerpqX'
    b'GGTGl2alk4J2ZU4i2FBlJh2XEeVe1ZRgPUv0c8nzJIYa2JJqL2ZV/hNgXri1BpLgxkLQp8cEgu0GtTBnB4W1VQMCzBcK9auZINzW'
    b'46p5k9SXjFgwgawGC87LIOMz/pLZptbQUvDiSZ+sky8GPdBL8nandVPz1Cnx0yipxDSrkpSeTqDz06yK+MFE6LbACE+Ft5KoXl2t'
    b'0gcRa/EQHzKgOcHDoaTSrytI8XE2S8aE70IRjeOQI75H1THPdCLc0X4xKp43ciXVQiedwRESy3SurgCvyHFYE6agcSpCb2HUgBxh'
    b'xE/msgwytqnmstFR8weSZEnlEi+PV5fpgsmyOrHH0AoHLBoqajHC2stqjzEmJJ/nP9h7j7K66GFlSsr5tzv4NP7s/p/oT+2lP0V+'
    b'/cVeKZFugCoJvXBKi18taTU+ftf0piZjF8vLAtNCzpjn8azMCX0N3pjVeIJhpVbwXXZla3uVziNLbSvY2NCV+8pS23mDQEKvrpp3'
    b'iIT+SUlP8qUhIX9wmd09VPEPqnI6a6tQhZMThWzD7Ff3cOEFfHqv6UndEZ1+oYtDnrfKTaanJvEcCIu7vOHkOX/DDZn6bRBgDKqB'
    b'jnzxQL2hMP9NX97Z5o0EatEZJFGao4lcjvKbwNQoDVtNHqxUqPPR+3LgCDd4PhLDI1eGa2dkyWFXPwU2lfrBZRbD7B12pLHfqzsu'
    b'jMk5+eEZ0XU6ssK4zklUS/MAfuLcqD/6hpN3P9g7vGV8/rI4apwclvdGyXX1IdrPXfFPbyRY4x+srTa9lKUzyHmnmIvLvWbEr3t3'
    b'wr49i6QOncujRp1sKV+PVSdkce3mNmOXJs5r8TCaplXtRibfG5EoXDdWMyB2TU6jwTCDm9XXVpNiZIPK12pkzjs3DOrKrTH1+ijR'
    b'5F2ZoNSf2BNK9asQfjcyCfs4EaTTHztnMGHZS9R+7tZnjsqYO3awmnkN6Wa1obth/lrQqCGY74Ty9YoiO+avf6Xt28b+jw37N7wM'
    b'4Oa4HSX+1YCtxvr47rhJ3fLGyRkFdfr+2oD6c9IhvTE3wr7oemPbevlJm6+OG/0YvezULjXJSfWnVK3Ih+s726EM+UrjivXioHmx'
    b'kd8hVI3tl20mCNnGzNQoTfOb8YDet7ENJ/NLWXS9traf9IuNZM1hBeetSfnfNhYc1sk3LNRfy2LDFFlPuatEBj1IOvsnet2txoDg'
    b'CbrutxxPm7ee9KiVeWVnTlonaW5f+qVG+w3ImtarHVs9z2udbhzTBCTkTtY7TB1WmzewOKnGle00ggqU35Z0VxbBPerTxYUwRg/D'
    b'icHlKQgU8ju4bnEuNdSZt+drFM0j2buoy77NwX99Db7L07oPQwe+RA8IprK03kjdbtEo/x9QSwMEFAAAAAgAAAAhXL22AHiZZAAA'
    b'+GQAABQAAABhc3NldHMvc2VvdWx0ZWNoLnBuZ0y4ZVRb0dYFirsEd4fixaW4u7u7Q5Hi7iGUYC3u7i7FoTjF3S1Qirv749437vfe'
    b'jzMyzkmyd/Zca8pKtJqKLDoKMQoUFBS6vJyUBhQUNNLHBYeE8PFknrsi4uMF2l1DVgKqZpL08OMGzlZcWRwKqj4e9cUc/uMe2VVO'
    b'3x0KCqP/Pxf0sEuZFRSUVay8lLiWj8lp19dx7aXk/UczS92ooqFDB+8SdW0QvQrTALHuo/KZnZEOS4uFL0ulddtX3RivjtG8aU6m'
    b'iDCQUUPCHmVGPjg8VA6UqK5ZhkwBwG6CqSeKxFq4gC5/FEtgzsOWbolOICQuT0BNVm6xmnpvyXkX+XIvcr+37j8VmON/3vg+O9vm'
    b'ndt177vmeNq8ZOJ/Wg6O7guLIvc7cJ6ZRaQIuBAssJVmO35nmvGbsXndgj+8D5oJlVIQLNt1m8n/1m7fYldqN9aPKfqSElfpaVSz'
    b'6y4gcvcbFnO9dCuGwu/g2ftBhJOT8x+M6fNZ7gtNmjqYMSfoQv81SLlJGo4mFzcbJ5C2nepJy+M4UZb80Wg4T/SlX/TFCM34JepB'
    b'1e8x+NE7Xa5QxDiznarGXf8m/yDpoM751JhsCQSgjEfpue/Y8oWgBkWAwWABsXiWTx2G4yDeOo0m7fd40OR3MwVCbkICBFUlDFg+'
    b'nENGl6cNxur0Ud/Vhdyz/KT7lIMKpHxPpQj8BoOpy6K4mPOO827B1zIiIqINMTbmoTbTm4I0u8I4WelUKYr+iNO0pPcsRwsVJISu'
    b'TxKFeVGiNALF7aoHPnLD4QlB5zi9ndF3Je4iU9OwpxFX8/3CvQ98mbVbCnKXPdHO32tAZanmY8x2Uk+BqabSMjLAOjE0z/i0hHyY'
    b'fjhCBJvu9LSucbvoFQ2BRyn2o6gK2BLbNHHhY6kxKVXGV8H7reD390nPm1yTZ0WBzwX3OYtq3cHD86hs62fP8noJk/oxVO+pWlO6'
    b'N/7RNcEUkogLr0UHdMXVWME91TRe6DnQ6IjQv183HOi482i1RnZf0NS9Xnpp4l/q4xQbgYkc52KFBJZC1AhmYAzJOZKWU9/BJDdc'
    b'jkVRNonKZSoDZguw6lRHK/zPKSIWubPUCx8DWbQiwxsS5Yj8Ic+c2H0H/BABAntSaSRwIdM9MOcSGS6pcmokjWW6dWGEQjPc9lMo'
    b'+R0TWiKh1Ht/QlpEBNIaTFh459ogLbNx0GUr8TMAjIQBl3GAJ4yagdF3FoYEIZgyDaIovnc39lg1GNUs6DD+KjP0AGOTh6gVDpxx'
    b'aTrmUbZX6pa3zllyOywyfMMi9pv0v83JmcGCREPfaWBjPBkjoQUZZkr45CwKrjL4ZQkYGcsMHUjGekcTv6CQ2Z8sI9pweziiUMRM'
    b'liXupobU9s3WIY67bA+71cpJlqYxDX5yy763Dp1ht2aWuBYr41w3OBLg5JTBQD2YmJerR88qxUpdsFZvEy/dPLfXck6dsoPu6mdT'
    b'XBYp8da2Mw+Kj0SwMUfloF1z/GqVWDkykiZYRrVTKHYe/8u1MFY5Xy16wSd3+rzeqbP9vEPKx/67jemcOUP+/f2BZLzQxX57FABf'
    b'np8bGXWTT7Oh0m362yUYvBJOTK0JrI25QG3V/sWcFDEgjSUCb+mida1Ff7Y4LpEFVA90UMnz16MNfW6NTVnXVCp+6iLYkuxJv12p'
    b'er9vs5MZusgbGiJGJE37PIvkiZZqSVzoz/bvNZ7xa3GcolGVSOdF32kOsljsme84eiFXoUYiyi5Fj2fX3NbTYstOurTq43xW+H3+'
    b'c+9+OONunS6tOJXCFrzh9GQbvhMRDgrP506SlhhXFxX0C5ygTML3Waj0WooMbeOl36WUVS8Czl7frPXqpislfKR+0eS4V8dEhiRM'
    b'CyZG5AWJHmrSwCN/fVHkjZ68jGMZGAMqlyheYgeuS3NyPkURhuUP2Mwkz3Plc7TWi5e1KE1NfIc3XtIf1solTHGksISkqGqHwQ0w'
    b'20EDPLl/HoFtX/7x9fw5Z/2MnzHMDh9xZITivsRTXfmUAgKUjIfR0ritfI6od2/ZHA7//CNRnYywZd5HbzEg2mREWM03y9+gqSJO'
    b'HyktHqgQWPBq0W0byJTXNKjwjNCTfK7+2vMv57IhTji2WpvctrJpPNOSKx95o6Fu+a9FIxVlncvvkc4lz/YgVoO0o7660YvwSAtI'
    b'd40lJKJ4q0pzZebYfzytVK3fKhsG7MeLjMAhOUvo3EtLbcN6xCXQ/YF7xTmU0iHHmz8SGrTgEDkW07sbzxnbcaucx1AsCVBj9/2N'
    b'7CneIbDH8YSk/Z/4UY4ytDlJ35ejf49tiDX7c81QE1K3DZuRK59OpC7fFIgHpb2RYoxpaQqxnMWGq6mkYK+w+r6phiStljKwJt0l'
    b'p5Hf8jXBEbNJopzJLwWHvQi0rMVmdPIb1MvFyPSYlhIklKpuj7lRG+vedp3d5KMgLbRMngutoOg8ar0msN95ixi8Tb7cNWYv+Juo'
    b't4SMElqCqEDAJt0bN4tOjd3eITGxlFVuhIVmuVvRPOCIH1yJOBF94VFBeVKkxlOwfmwGP8B8Pw/6WcTyDg74619o9t+cVjkKNd95'
    b'txKb8pjjz9fl+UhIC5EyTTq4MS0ef33z97Os7aZ5pgdSLpWKXbLBk0LPENoErn+M80h2tFVlLwzICDxpqq/P34lHDPtdm0LbtIJ9'
    b'4L5VF31pzf8RR0aZtmW/LP6doyGIK6tVx4JptK7T757yvvL5Ke64YPPY760vhA8Uomai4+GsFmhnxr6n8MyWpTCu74cfN3jypy7f'
    b'kQpXN2by2qk7vkkomyhe2XM5nXMIzaGoVZqiULxoyF4mUnyTmctqQ+1VsY1cEpGMiDiCfRrLRfEM1UUazZEi8WyonZ51f9GF+Jbx'
    b'LPUaiRPIqP4IlUe+MNZMKYQVs80ajoRkIXhRFbRJedQ7CWmi3f7xdfvGiau4pk1qKiJ4TPtMuWesm5W/v+ugiugnGuEfsOsEhSgH'
    b'vYfGfo7bYr74kri7PrPF001DbbzB2nZA0fuNEwSvbDeywSvvXVD+vs1CoMG0DKMEnkhlsAMQ3gnRDBWHixhlT+JnYZLNs8gnzpg1'
    b'Xxgc1a4JZkLGKj7NQBUM6RY9FsFIWZWadQCYCDYc38FJUry5qRNCsDXbe3dxB+YNprrqjk8chWocGxw4SGulbgrQ8T14dEpEag2R'
    b'6nA704qnv+jEAC+202/889S+Mk1xW2LzD9jaXcCcyoo9kN8fP3w/WmDG7BgrLKDXyoEozfH00QnDtfRMmbyerZXM8hWVu021v32B'
    b'09E0FAdhbMj84IiZRiwe/gS3ps0lxtGtK2ltcI5lW42mZbbQKD7An2w/krNR4XnqUmaEDcg9CG5873cvyOzeb7RuNny/PBmo+9PG'
    b'zJ6regs3/Pvvlx9uN/jg0zl4PzwA47tuz9PCgBnBbS5Io9J365S0k9ThTAB86DhYFeZ/lmNjp+WVR0SfLBtiKSWzBjEZXR1Iubof'
    b'IdQsUw8KByL/bMsvqX+nK65V2n0yyX9Ke2yVMbbZztnI0UbojQyWbOcrYUEOuaJLk3tP35Dbvemjh+a/eZUflbhkEYYp0SSDqyx+'
    b'kyIJaIfuQgXV/cR1pKnjo9UgBuPLaKeZyiJ3bKHRV5kPNHe/nrqUEmXQPL1b2x6iXFWgLW3REtshKOxhzdu+nuwxzmi2Lw1nsVqu'
    b'b2P657+YT4C4s0Kzv2sNP/3YbqsYmr2WoExmborQikfqBWTA90HbzJwTYQgprF3e1gYLX7Ezb/+tUfuSUrYbcUu1dPvcxtEFbr9t'
    b'7dGFhk7ChAaJ30ljCXMMdesVoO+633DJ0rIuyIPRbHwAn/+oKcoJNIFynCSZGn/Rdk7lpd+sEUGhauZQ2WPZ/4o5b/ZLaOeyIToq'
    b'BpGEUF1Z8iVwS7qhf9rubLyL1DK5nQEdIuP8PHUZNss2s4kt1/FbblKRsC97RUza/EaqohpjpvbIfvWljTUp3k20P3qO/RPa32eZ'
    b'1+DNFYMCCmjom81zTZMdexGkn4d8jdyEdpd2Vj74YZn7t1yF3bnaIl5vFgoewOoCEi1g/pr0kbLnsSg49he32nDeFVK1YhCmdOnu'
    b'84QbpyzZk9z9kWVyFK49vpmZp5onCz7HtauQfqMn63rNnBISeC5xZlXcun5n92dovWv8kZtr+h2MLDoF5vhzMmY4MTi4VrX5w1fk'
    b'+22oUkh8+M0OvXUlzXpgJHy9/UEh7GYpB6yjKqJrkhRPXb2ddljmeVId7JqS0lkq6snwbhFVa6cucSF77Rzjl12Fh110kAeS51C/'
    b'YOPab6X5AnpX8cLFdpY1/pO7VlYeISIYqInEQ98TRP7VABFmaAjPK53T2Bdtp33srQ6zZjGfMwD94cuSEsO3+auLcEd4rLddJxHm'
    b'nhGhs2pFhWQwn3Q3l/0lfZEhOm18H9xjoBA3Dkts7cHeLaTbrv8zjq4EDtEr3bdYRKCK9sISofwr+1vNxD7S1lbwwI/fGi/z8eHL'
    b'Cgmt0Kfy4b5waXMqVw8rJNycn9lw34hGe0C8eZZSWHMc6F8A7YGe2ESSESL4QzVNo/WEFEeWt06dzJJ7RDhRknixMYUkFDkpEPsy'
    b'obIJviwVS9vQBbf7rLLzeuxG3TKnVqvjVqVUP91bSkDfHAdHFhE9UE2gZ0zaUfYDzQj0sEPFAhcIqluk/21H6I+QEPPLXwEyS2Y0'
    b'VOAxtGzCey6w5fLMpTDTlPEh+QaGhJ77JAwJxH1GcWWKYSuVKuj6s+fAz7visirqpFxPMkhkOc1UYtxxJUommEqCIkdOdsBSzsTn'
    b'z+ZvsBgdTyueVg5QeResdusMlY8QM1tnXdswNJ8Z1GjFz4MRV544W6jVjWmM+C+EYzmSJDSk/gpf2B4bCV9qHXEzjl0no0BIOdxb'
    b'u7lAFbqXOCXs8lbkDEe4YMtO7Dza7CVNgsWeoFM0bKXuxPgc8ux9kJ6ucUZ8aei7mALHf2oO7IG5z/PzdhN9WTrne1ECxBkqfaWe'
    b'1qHSKlAjYGD7Grn3d16dF3hOung/UgYlQklBInODKG8p7leR84odMmoOkWV9RbJh4aBlYqgn1Ekmhor90kmh/QnNsqAVcwb9THk4'
    b'B2wx2gNvI48G64Y5T2+BD0UyyLSF6vDZ8rFPMNFDV5v5CRcQpdAPizREf3SDssGWgWXp28TWhArEo0Lzxb8/sK3kLN8KHn/5UO4H'
    b'LUMGzG5adaDjUXfKGtvfqlrMOV0UuKKA8U6nUvLgmHn89MjDSlYbNChVQTIvNuOUVcOn5FUHq5t1dvM29etg/W8nMy7z/yy7P+O6'
    b'EQdg2FZ5UCCBcvozZuQUYULJ8ceeHStQHd/QmL8sfaK43/X3myh1kK79YBV7O5As9KVgegBAWLMrcMuBWrildEvN4jNkAZ365uLp'
    b'mX0pMTDnE+9njF9yPrRMyHWvOXTvniRFNiOjSQzTUwhpgZ67r9fB7RdTn7XhMPk3ot0Iz0PqF+PKPstRvlRWAVsNo/V4wezaxd1w'
    b'6zDPBc5UkIWP3fjlGRHGqI1hI12sMq4ASMsp0WJ9WOwLEdBBMSkIaKUtfbZZ1hQEACoEwxaf2gQRqhd80YKpWj0jZizwSuMYHbSR'
    b'UE+gJ8P5mN4YGTc/reoXw2tYiOw4Dd27rlDHSQsyTLm353KTduYLkC8803SaOXlICa/XNt7DJe+v9PuwKMT5UhwRr5Q7LE9HSfIo'
    b'c+Edwl5zINzFe8OKW1LyDoDJy4QQFh9xm+CZFj+XqedHwlm2Qns1d2KiGFviwURDQOfFd2Vy+AD7+0uaDT+pbFumxOdoSArIfIu4'
    b'62ep9BZEOFpPWD5wqdW78jYaQG2s7Q6kHNX1SboynHczRpEw9ZVIMMyLIKiKs44No1LdqlkVKhwlOJ0nG7KOSG+0mkfv8Riq30tV'
    b'OdcyRPJaaC5qW9oXRTfYx4juK/mtnqRjITHHzFRsw+TyYN7qRukKPBIrPOaIk919lGsqTV7URBQq7mCAGfO6JMWlMSNB/hpyHwJ1'
    b'8fybDZJ0lg7FD0Ha68SK1/ToDdsDVR4hHW0Tv2GgHRMvNjaFXQ2y91nbiS5np8XKrTIQD/7u6jrKj424mOXwtLFjsJ6wS0AyI0IO'
    b'YO9ajjm0pv+n+TQ97MVtQ/yz9J+XYLoHOL1oUPgweJm0lf41fqPji2w3AzvtdMwR8RZRitkBQTt9CRORTl5iPcoVDpw05++nV8pl'
    b'QgOznl7TUBVKuKjKQ6Q96xLKwPB+FWfUvVB7/XWZIDiYVfpJF3P/gs+B3d7ZgWZlKlnHca1czEBuv+6cEk0uAUrkqJsfG5Qqs1DZ'
    b'1mXTzcTg+IJpPY+BBYGw6iNCfBcsrDL1bFQ+C7LDFWb9fnq8ILZl7YsHKz0spe+/Qn5fCCoBVyaeTP9MV3XWai6ep2/6Kl59+wqM'
    b'krd3M7BDTXJfKRKmHHHI9lQLbMIx+je21JYSKYVuR0PKrjZpkAXlZ2fKRUQRX/xKcpOYuyDMWTvFTRD0ZL+ezgDWGuXjpi9xC9/c'
    b'z7ZQsJDcXh9qYkUYVZ1hYse+7qngLersDSgAcAbdE8Klpn6VETu07rdHwplZaQjZzsnqYm0N3hs80/xylHaGCsuL4THYLDX+16p2'
    b'LGhGhp80B1XbgAKb4MPIo/v6Tp8HyjxRzbefi+iLICUrGPOj3WQtn4gCVLtyS2/I9UtD3fXG6PZP815aPbiSkONlukO3HtW7Y68p'
    b'f6vOpazn9NkU7YZqrCbSPqyJ+6b9U1Fxi0CqqhpsZ5n0TmKNkMo+e7hGeKrjh+FBjaJxpyJF+zdx/xBEOVSl5N1AZgrHH/pQLYOD'
    b'mjeaEXXes59d94/kJs6soLvAsreKqUMSV4Tgjdwni7NqxSIf2vxABfjnb+iY9/FRS0HAOsWkqnrPKK7ipafR6ulze0BjgllrIk90'
    b'BQAHG0wXe/rTdbtw/PCbgTEFiSQLzb9uKQhgFwiieO+dt6Q7EHW/kV5XfD2v6LNBQ+iytJG2eAWvqQRQ4Gxt42HioPQXxSXv+DFR'
    b'oE2yIG2JtK1zdQwKYKLVGLZPXLh+bcbrdJoLdLMa0VxzWh+QYGMMS02JDC/2kO3H2lXes2zHDKfWsRfRU3WeNIYwKi2Q3C8WKbM4'
    b'VucEeedPRtLgWDrtT7jBAtGa+AIrkb7ToEC2z/HIfwrcyxw+a6MQMYSGY2Ig6AhESf0pSSTsmq1Kbh4LdN4/3NRb1rW/szGRYEOV'
    b'nJxpcJ1OhJcjQ/8xKjk16SN6Z1Ik661fdEVsTeRTo0+BAQlvVK1a9Xjlv66Ly6Pprxz+bq86A/9KPnpmRFSd721sIojzseOsyQN5'
    b'Yk1TjUG2sNGU3kgUu2v2IaGE3MCJNl28yZ7l7aF4S/E8hLLq3y1YV3EZmV5+/qYh7dtRGTyDKZqsguVknkahHTtDSr5j/XpL4UV9'
    b'EdtQc7fovOJQYrJo0RXnsCjzXAPR3LSgLZBmx++pg67fykepvcuDRwlmz3CfNxog5p4nabHoUF0GMineMhb+MqZm8kIb9/iGEtu2'
    b'oXXaGWkyWTKLuO0j/6OrkC/zSkoMW9FThDjHh4Vjk1Zhkl1NUsouj3vox3g018QCL3WT9gJOMQ+s7I3olAwY+qaa2qYsTm2FPX2V'
    b'sCPKc8vExQ9L54GjFb3M/WECt6LmMpiJdRC2LbJQ+xrXkb5s0/WSDRWZDEtMfw7OD2sZVUL6WvFfv+etvm63HvdejpnqY+GBKDOc'
    b'pp6P1lgBlR7zcn9UnffffBUKrX0a6sQjvZoG2MHG8TSyA0OOqn47QqXqc1k7MYFIEbSfELNBNGJrO010g+o3gtvvBej3TLRlH5IJ'
    b'w2o/bYyeg4MJF2oi5bTpAHHVtE9meR0lEYajUEE3G+JOnKS4kh1EFwi4uc2MJ8Jgdqa1Z5U1FIwkGREjmbMaJxcyEgbbHLoYEX56'
    b'pRDYiiGubeioKm+gdwgf+hNcTHC2JiJB4neolpSLwdZ2UOqn83zzEm7KgjYaYwb67dal6h15dbYdbohkBnYKmdVznvjCO942BSbP'
    b'kMTGUDj3ncsCzwC7feGwOcNnSBqH5czTcJvXSctwtLYU5/dzspvpzNMWE5G0ZLE1Y1wr4xfKBc7kDCKCdgdXPIk1fesccTF8n4zt'
    b'oVcHxDHjoBkHPeSYFs5MSKOTejqZzjtNrCAHBe/1n7YojhJq+tGQM68+hfaBw74LPViVvlJyDuEEqJ7PRiozOWkH+Lc0Kii2YXG/'
    b'pXtRolZLec6k1xuRZup+H88+IR64MuMPJ/E2knxPd6YzQe4rrExQ6wgY8yxR+Un3cu1gA1s7sByQkhqSMK04sJRP/w7VJUdq0cf/'
    b'l2B0VAiIqbaaxaczediafUw30dsXmhyuyyq13Hb06zCD6xPy0y/Ito2/ZnHxugOJkiMXrAbLhM5ab5pP1t2PkVPGx1bShXoqqZxZ'
    b'vSFy8OSt/f6Eb0b+Nb9bZEnlrrK3HddRjt4BLNbPhCgVDQLklUbNn1Fomax2YT7pCaKECHSkpRaWBqZcJSobUNR93+R/O+Xcy+T/'
    b'GYAJtC3pvz/scPEwMGSg0IzfZ1UjDsM4Fs1gq1lrogkgT7sa6rWvXDXuV0qfRUIE9MO3zFx7OLh0P9osxYHak96LxuhEyq20yBwP'
    b'imcco8SHlVY4n1y1lykH1WBL6Wh52H7GD1057qAM6HEbK76bXgkbyUgIdgn9W9OyNhGyZKnPGwXofIWS5O1ms+cfTfLv9yib1etW'
    b'saoanmHJMhJ7tEzb5oUPlAvKrYFbCNUk6P+hNVUdbbJcjCj1tEP0px+4Ohhzcxia1/5gFsFlye/WUxM6QQXkCGozwpT4CgYtCDSI'
    b'ITIG/xDqZgMyNg/BjhCKtu5G3+16qf/JO4WIs6ApFr079U6fbzIQso5x0RDeHhtLsFP/PhMbsCfn/BJOSrzYquCZGoUnzx9Rsu2I'
    b'Q/2Gh6XYPIfQY0dOyHeZr7cV08tteZXHG/IJ63SEbLRNRaKvL3ShSzo+Fy6izIWmcNTioihngC+KvubragHaz5JL3B91XmMsMLK3'
    b'KaWcZEJ/87kCWILZgcRs1/W3zz/Ciy3GA0x8OQJMPA28tNL31UjE5EjFxPTkAPuWMgwBLR1pdMzNjd+mplSOApXLO87+MZwZ03jH'
    b'o9+wV31E3vQSUB/+9lxzL9s3Noo/bFzgXJunui8HIx44v5DBSQTawCYABrVEgXE+1UP/zs9EW95/X+YxXGfipLWdJdE0YyZjrwsC'
    b'5fkP+DzErNPOOrcnEcJttsbatHUbT+MIsYXPOzh/TPcXAS7lpVchms3insAo2lvD2WGtEiRJVfauOB97ziqQGbf9qiKbgD1GamaE'
    b'pIyM2CnVi5cdhQeTA5cTtdS6EnAy35yB9TS0tz0WVF7uFVnKLgkObbFWI6vn1B4GGZXQKE4N+3choP2BTfcp0/RrNSiUKFcR2Qyi'
    b'bTU10ndvPWqaJk0CTkA0BCfEZWF66nJEo2im7EJWETJcqzqLqg/vZ5pmsMDHk/F4f9ChvZN1FF8wVY9Lt1vsdpqJHvfhgnwJvTRq'
    b'x5NsTtXdtWz5+3yWbLijhsdvUlmR+ijLueebYv78o7TwLgaaR0ZKDrFAGqeGFAGV1VJiNKvfBZP0PJELK04BdA5lwu1Htuq6TvZ2'
    b'ORafnIXCxw/+/Wz5S09afNlzqtncDw4S6mIJEpTglGC805++LOQmn39HmBDv0Z/m+dEHeYX3rvEN7iV73jKtc52inUHUbAmeiufX'
    b'URPs9RRosvAWGzRhbISucYGobVL6dAKJ2811SgZr5vCxH2qWuumMiJ70BpPKTahhQru4dL73UdpHU6zdMFYv1Fn8vUgHCpyrsr5M'
    b'iWZmPAXMykmw/eokoW/dYIcl4MK1mc8pcMVEweTBSK+dVfrDlEseeGCDXIwnKH5MqJkp4GWUWBI1iJcixtasHFhR0yT8hqdogORt'
    b'KLEcJa4h6xeWyCMHDGk9jcOM+54fp7zBgXXzNn+a+240dX0N7w1eeNA/LVpO4kOOqoNGE8HrFjv96Un+oDaul7yO0v758vOoeOJn'
    b'9SjVeF6PRvOmGQ74XSl4R8FFran48D/Ole9ytouq8xbLM4F1RZ2gBFaLwCGesxj/pDpC+8x+WlTQPcG6CPkdOTJUM04JS3qFkgGs'
    b'5JKngGAdOvyErifZdZVBxKeL8ji1zWVtpWFuwVb3v69eLMhjMriLch7zKLTo6fqgkEaBEipk94mxIz3gBi2tBa81aQTsCIzFGYQ3'
    b'EDl27msGr1Z5aS0I3o66SdGx2V8+U2SBvJ0tBUdqXHmLoPFbIRmGOl/bBjjNQsgjMNGPscrIkBkl1VaUZSCK32hYkiZZe0nfkZHG'
    b'McFJBh/gjinA2JxqRTiQatOmuoDQhGS8GwEvZS0rsaeY+U77NdCDz7bhk5jcZ2dci+AYhcw6GGEWQZpBFW15DcPlvNVbXOl2PAYX'
    b'eePNoMCiRPiBA7FTm1v2CMmwI1t0te/vYoA1ps7wQh2pw0UOGx2psQDnIgC5dTFJceqZoyBHsiVC2N7qvLaJmaf8vl6gfkygBWkC'
    b'/EAnjNAN+VeyryGT44dk+Z1VjEwkLOkcpKzkM/3bGsQVcemP05QIOMnxPHjzun4XUqWeXcsiEyv0+PpiYMwTwmUerZAH2EwEySMi'
    b'32TgnGmGeUeB11ueqieciEy0qRSpLP1y9dIkBQRhYnzhjsQunLvmCpYGHRnpmiqMHhmVgj4o/jsL5RDMzcvAVzNdlh2dXyetddYg'
    b'Nj39l/yr6SDDp1AGMkhiQQFZ2ewMEwV5jhISXDAI5MOj1VM4Oh0rpYbK4ZjhfMhfvYLMZPigRgk3jSsne0RN59mNhLPvCOF8zbGj'
    b'DrezguZ4EqMsex3kLl47QROMXOXut+F9jCXfJIbRPOM6cVDoUMRF7fewKjNZMHsECk4WSY93Bcc7h2kn1ets8PFZWiba5PEis57i'
    b'MHXEEVj+E10kfVPuC73En4mwTCmiZUBCBUJ/KzjB+QAEcf6O0GL4DixQIC91Xv0+Pg2BIhRPUjzFC87lOW2OvZBSIfvMwdD+y3GP'
    b'KuVTBqx1Hqp7dyQFuIYE2UVedFwl1wE5WzYP4JXV+XxjQXFbHjKrE5PWbFaxb0/PJ8GUKjrihlpMiSk/ebSOQjbsT1T10QEPYl8/'
    b'39nns1ZgBuieEuxXNDqnWsem+qSaB08npjcjkMtNt2Un1U+X/52sDnAM7AJ8bo9q8x/WqR79FVUjg5dtunnT52os3Yev7qdFEKeM'
    b'rsnzFH8JvDAddFAzpsDkvhMWs5DNriHBi4k0tKRQo0EFXYaukmYe5BFNIyCzARQbqB4kTxOryb7fobIdiHrBckcQ3cEUq5t+uwhv'
    b'MUD5wVlVn8XsmcV6nIN3AMy9jNWaJQ+5Yl8aUx5WDB+f79SzOM83YAU+3kr0UPWZyT/RdRScOd7V0PaA1P4OZqAm7/PfraVYQ3OY'
    b'qGUyh7WLvSmvmWSDY3dIXiIt+D6vdmffIxVw9zuX3nx7GFCoZ0iu1Tvatsw2yV3YxrO27kHkpT1kgoRcYfehBiPgp+GGSbxTabGb'
    b'MEjAHRI3Ev3lmmvZMDE+rEq2ncuaptQqafi5WEb9cby+++77LraKUzIeUzGpQIV+ZAFOgY4+8kQB2cvJ71dBRArDizJVyMC13oOk'
    b'fE2vlF8XHsePGq/a2TVHsEeCfKbtyC/D/mGjLNrCcCu/g8ME+uKpu9CGTBJMecMscyebNypEoathGU97LGM/uh7Twb+Kshvi5U8M'
    b'1M60EgRaVGzuEwJPptuoabvfSmN9JUg+70XypVVXNtGFn0FYU1FlJclslzo0CJQQ0qfJpcLh/g5Mpw85dyINOTsRhknfpU264GIh'
    b'2Wwnu+8CP5bHcag1XPDCCZ7+hYXworrKmdNnnaO/PXI+UMvC7RBXUdnrpQ4/Gj/xGV9ZI/7goOorEl2vWtVyUwJ/WO9s6XOYCQzx'
    b'n71ZWCpWgqn7LsaGEELVstOdVo+cXye8sXnbI3W+sWVp1nO+4KtnKfN5lks83yWLePfFnLwGwemzwNcVw8PyGKza/Jfp5jI2jZi6'
    b'o09j51HuIlGCMB/CGkAFBOPl2ait8mSbcBgOg2EloYt5MOnN/hkXdHvtKqj5ZjVauDsuPeeoomO2AxynOXC/iSMll+Hv0y70857S'
    b'O821FqcSmCRdE31Qju3gcSHuZ++Pu86+0tm6DGs4KkLsmTfp6tdgvwh6bAx6SOEW2pqt05Mms8e1kiA1+s87tUrB0iPDftjH4sXu'
    b'4KFWqo+qAx8i89059XJUDeqDzpVqVkS89Zt0tCrDc4+Y7+6aEvSONftDPwOuG7oJVVSaa0ITkqw1M+NPhb0G/lz/RwdF5+Na8vA6'
    b'lGVL6cn74obfWD2a+KEW8WOa0YAcFYJoueuwxN+DMIfH9JJxpunQolP8ngMreB+I7ZcqNVVyWj4AeTHviXDHBwyCc5sv8xHZZj15'
    b'S8w7QHRo/Rw6FVcLi6StgEo+xy1TTUwJu1ZHfunyt/D/93ucIdDkm/UJ/Jvn41KiAFWIB56I4tlyy7NWoBwHhUJ/TGMZm4gxSZlm'
    b'mHnxfkRUgVcsTkNIGhrtm7hYKx899d3JdiSB89Jt3FN7P8RYXmznIlWYvuVBawjwISx/xchMlQRLeKTDnzBuYYxrO2WKvoGjR9Ui'
    b'XfTYB/hl5lv2rWQ8P5RVPyR+fmXSbx378rPkvWKxuUygCJZOfFyqNu6M1IAh4cdHEtUJBhqxXlcz4M62bllgU81+j7jxoLMhvf7T'
    b'JJL8sEQiTyoiBZzo0uN0cXXph7hSBUSDtOQZkoaQkTLUWfKLLoYORo/YLQ34lvKC/mLIoL22yJ0b/hC8vpjVfCRuP7yJl22wzfYK'
    b'mrbEcqVemz2V+jupg4zhf7alH+iBjGmt2YntpuhqIScXX2hPPWpNiV2n3TGRBEhuPoaxUHKOIm0SmUlWpN8NOHR4N0cyxYy042MQ'
    b'POuHVX/z9nWIWnCESxOueDeWtLUezwkJsc8s1+4WALU3hhyg7xDtKALsvwO84KzOHFEVwobKWI45fpDt6G2R8Qp3M4HoymuqZj+L'
    b'WrtKMrUI+iZQ2T1Uc1Of3FTHjhOM/wrZFujHxVDDB3T1On5RaXiBIg/7ePtX/IG+XNn4P43SqbCxN6EUOvuLl+8b7cb6U4rS2sNz'
    b'TKk7OxAzPKq9VnHFhhPVGehGVkoRvboLA/ZzQKTUx1rQp2tk3Ob4YQOC9W5JQffjP5musx450tGfUB+KwiA5hwpPqy6ae4sp5DUA'
    b'QM1PngucNmsTY8JfIXJhoU+iae272x9h853inK11t+cTVWKZ9kpQ9FNDSBmCICM5Xi8b/Lsrt2l9QXupXjX253oLAynfsh5rHCa9'
    b'uFcxqJWg+XRtMrgBaedFfS4DszQYao5gNGZa3DiljcdnI80lQx32+usmpi02PE9b6Bm8qiVA7sA/rQvl6B8hy6VOwsigJlelj/Xu'
    b'F4px1XobXvNrlzGx4eD+gtG9PVngIobV/K/BMrbjwJCHxz5B0fftX4Io/tO2mrms02q77zmLTM5jMBZx+So36NdmLE2cl5lN2pOL'
    b'OFoY4bZHL8jSS5lkEvDLEZ94T+vU6883fLm5zStuiG8fxKmq6vtj4/mgCUtCQh7L7/dR8SeRTu/f5ufPA9ibL3pe0GQmYSxUqETM'
    b'a8F6TBjvtBrEzBLPsT4TGN7yP2W3b3jN82CkWQTJDm8Rv5UlIPS+HPvNYCCD9/x+n8TqQ3uiIBE2Ks2N91yI0qAFtCEEsHs+32+a'
    b'1l3I+JZBN1d0EBTEsVD6wb5Qb+qzft3Ji0P0MFqpdYX6JWkU2lMNdYNvqAPPG8OAZDyPvrmrSdQIMkdGOgp/5FB40mCFxpHd1NAv'
    b'037Vjr7SFxtnPQlyRXmTIRG/YGjLYJX8caiiWPHXRNi/48qK24wQhhqdddPU1ZbDaeBsOxddrXvLL/go7j0JSBxtsGCazJALLzVV'
    b'Fqj75fJWpQkxHntZujNDp3bciZNY0DXz6inmi8QGDAwEqpGruLw9ZsJCMHQF3ebLaIZU5VOlBj6gEPrS0zf5TnscSmSBCFM1Kgcz'
    b'+CvB2ZhGBgf/ET5gLqOfLJgV4dR+ZIRleMrFkBC8UXFmwoAKmgl5eGKcGf53eWR+MKKHjQFLwsD1JJsNY5HBSLDJpGp/B2Mj+AN/'
    b'puKtIgl+wE4sYAKh5+QdOdcyquxOOMk3mzVzvNlEvfdknFu2TFEsqSlqoqbdln2tt0qW7P4H/MA6bGa4jyC+88pi61qpgCTRVn+D'
    b'vDjWpIb3o9YQi6UaNDQXfp/4LWlOxtNX3Q2CEuN6klIRQ+MWnI+kwalHubkZ78reQzE8Nru/GibBz1H8OAOrMpUGO09FyTBGXYVZ'
    b'gi8iZGx/TBSjwjD1jf0ZOpyeauaoPfs/pwp98MfpdBZY4skK54Q0S48DaSmv3gjcQeLwUuycQ4NrQZXL+k+NU365nIVKTPfvKsqs'
    b'82rW7zdOI19Za9eiPxyWzA5Uj23S0pUIn475pOXIgPN5EWt5NlLnWWuINI8CGhr2E8p7JDzqfWv7KiVCT9RKAmH7g0H1WTFeIt9/'
    b'QIUbmLtoi4N4VVvuBwrSAdKeWs0h0x3xXjLVYs2qH4y0wHuK5ZonC359m9c6CZ6O/zeNPA5kZ4ZpdO/SuZ+JKzlnRQW1IRCH+wh5'
    b'jc8lAjzGAit4kso7EXaBKEL/NGli2kneyqChQz9BaWoXq70TrL/dV5W68tx2lWoIj39vag/i23kL6t6O692hmqRAqw6MGUa29hZP'
    b'gpPadylQcgRg4APgkg/a0bQc/lyPDh/VtWWePrzqBj/HvK9daZu+rF7xEQSeLojm4u74vn3bc+RQOog9WxYt28jH0Qgc/05J22py'
    b'/Hwg5V2z0vlKLxpwv+G9lUb5NPPr65pDbMuoR5GPYzZfU40tH4vkLSt2fbI0EtLl1edcB3RrJkOeKa9GBybMSXwpYPvKpPZPD+MH'
    b'a7jooK39vwaXW0GvW6IEXK+n86JvS7lbb1Nvp1LT86KvfOKmelcOvQc/Iyhc1u5S39/eV28eBc+dOLq47prs50qm6GgrHnG0InyO'
    b'P89EugRdZ5bPbU6piQ0Xh0u1qqgJy2IB7iL5//5dVANu0FGAahJtPApr+R/G5GfADz/KWBR6xMmnvhvRVY8GOLIxwA1wSyrDbVx2'
    b'BGM3HTgGP9EHjUfDgG8Igi8J2OcHEnJL3dnWEQf40F6Rhb1317bevFAM/LU99AYyvj9DGC+XdQ8iFohEnWMLj5HEfO/0+OGmvA3S'
    b'2sTwKFjkcewTsrU19/Sn0I/5LQVwq0Pzv8NjKCr6/lZ9qHVnzq7Gp4UWn+o4cByjDws6vn/jtvugz5pLj3D4n6H0F6FmVBActx+3'
    b'2+WMF9llmBLCkCP1esmXoafvtcGvx8l3XWpvrNRHIavnv4p/gmUtCFxQQTUVP66cHhZbugeB3ecCjL+lPc6yIoehZzZYaJY42twU'
    b'rxYInD9/5K1wQkZUEDQlOR3SHIeA0TWuoDUVLYgiBvGGQ31JXw6Z+G5Zzmv4umAxcdMDhr4cJGl/dEQ7COgn7oN3TuN+tRlvwunN'
    b't5TsFNyzNYhMtmwGdk59ZChKmVGYAkyQC9LwRftBgaAZkHiNlZ1/Ccc0f4KGlIXyc2XOopeEyzSWSZIa3u1ARh8RKiw4GRyt4sah'
    b'2AzUS3mackI8jGpAmEn/YKIocUkIe3ANTqBd72+F466dOdnsYrayOGs6aDdWzxsuSnmJrHbFSf7wtjXxve5wmbzvosOzDo7MKjrE'
    b'a9wo0MWn1k5FL80Cfz7yURCAxhpaHWtHvqA/N9y7qp4CG9Pzzq8KaeE26+jJ//o19tftEa1mCtaIxnAOWvS4VxmaSVqtONNzq2py'
    b'rwQ7Nyj760KayH8GPXFwEryUNCh3OR+jG61DInu1hTvBVsv2KkdGTOhUM7YuSYFI1DZjoFSG/CORUgzI6YtpRTxgxQ9PhkE+Ut5+'
    b'QHpACQ0tJbnmBpa4iiyQle1Ji4ZwTM4viW/PLvuSTy/kU8gvSou0mcRWrCE+jcQz9Y3msz/p/9sXsw7dArkxVAWFAb2adI3CnPhC'
    b'VoAxyBI7BDlKeXSW487uZ8iD1rvpZbkMJWUS5GeROEgABWTPiKeZdjI/gYs6S4/1Xl/T8KjyJdvXoLPXAd0y9f87kWmauRRUluyc'
    b'9zcx+3E7OPcY7NzijeO0u5NWcbzslqu6Mb5HF208gNyPOJE9fMCwkGHvOvMuDXkYzVxOkbv5bJxhRTGVUnWlVONH2UCJH3kFidvl'
    b'Eg1mW+L6CrGYFb9WBEFf05Y2ZCJMWo/vtiNZuC7kysxfKfNRZ5FSZPE9rsOXHtpcvA78PkfyTerJYcrmJHuThXs2IYy+3JTvtaqy'
    b'HP7/8ITrtMP8i6OExN9GM+AIuSlrMBZ4eoMbmGCCkfB9o0AFIcSKHTKn/VD3WyG55iVnRwU5fPjXwwwAHq5zRSPcDn6v3xylJArS'
    b'ceHmAkP99UBfP7zOyn/zD3Rx7dORbo+CsH827locDWVSCrwU/OhHR9vpxTQPWLI8ilh39KG9FyAMOA1JZmbds0yCReawR7mEoKH7'
    b'1yorxcPVBICYvESscMM3arv5c+s++ICND35dFn5kBsqc6FeHEwa8zuJdjQjEfozXbl2hGNX+N43umkwT9aiyFiqE+eToUroFhxmV'
    b'veoGb4Q4DRblDSqDnSaDhP+WiFsDJswHg/2Bssltd2gq2h0iW0W2wxU2bsLqq8XJDOL4Ia0zTjzEpELmInQzAhtcQ20MC8/I5man'
    b'z7VgLHaAgCKK9FrzC08XtUyIWZJDIePo+sUh8j+zr8Wo+hxlEN2q9eoG4inWq8far69jLyDJ0Adk4Cblm1UrhiUNIQC3KlKg8KZ6'
    b'Z280n/qPIhn5lyYCQI4C4wulRz5ChwRf2bhG8iMX2f3TvxWotEPVOFkP87BhD3SzGcz/UPi3ViE1ZQCF6GV1LPqAqrfiz9+Xrsi/'
    b'gHxbAY2zwHHrG2rKM2ZrKbHOE00yyOUUwqiF6cWoCpIt48GuxlPyLz52qP8sAqL6yPqwO1QCO6meA+LfF7Idb4OLD+zVp9asKsZ3'
    b'K2DR4d4GDuub43+omFUx4DtGMxHyW3yyLEVPBqhorN+4y32aKRTBljxHCpOQ5T0o4zHwwgfsInJY4QOEQ+IeIFEUAYYv7vBB/VMg'
    b'FYKdlq/Y/J8sfld1zmp26n2tT9FOjqGDrp8sXZXwzVHEiyH0b9Z2E4qpn8oYUKFfCvsviCMslEwSL2HKLrWCFk4RES7r1DafiOc/'
    b'kXlH92m24TpDPAnOkfYsWYeVry89F+ZWr2djxOuIErBWtzW/5gtlttprty/Ik+UHTLWfWWaHWd59//8tCoPTz4cG3+e4UorCEIhF'
    b'3BF33nsCWA1VbYm86vxxpdnz1rIZpEqf7sYfa1vURfMxcxpSEhLyHugxesEpjlSjkEkWul79/s9sSwkchymg3uZyREi+G6UzNTja'
    b'LvqlRm6E9yPEzE33ODri0BN3LicRH6DNZGqLvmPGB9zvK9DU+akHNCD5XwXKkC7HnLleDOg9I5pC9Dqgezx3FfesvRI7ATSgOxEF'
    b'Ad88Wso4j7U0WE+pxxo/afrLy5xpNw4EPLLzlG1KMFliSdqeXGZwFv2G9vz/H7cr4Fdv4/sKaLujM1DHVd3VdqucCYgQ2/t5XumA'
    b'FrItIXZQoiKnF7DyUQEJ88jRSDcpa/a4vBLACz5mbRoeBDI7LfGIiNKwgvJfhUj4r+J+Ws8XRh1Rgmiy+mr2iQmNcEbhyrWPSvW/'
    b'/dBwVVqyQ5Kbg7LOK6WniQjXpEu14xCexPeXevDgKgzNk4O2AOBnWXrnGdDI0/3XOSRtoGdgBwQJmWqTBCz8/O1POW7bTJr0paBK'
    b'HfExbJlqXoTiQlwRg37/qc5Hq1TAVzbiO78vV1B7k25/dMmjK8OwMPrsvLdR7IFW4GsKxvjQopMZfiSkPBNyWxkgXH3rd3O4iGkx'
    b'Br3+vPBNZmDP8OAqDKuU75Raqix6ti1N8qW0usFM9JzUsB239m9lObOyCsTcpUtWMsyKs2tPhMGJ/5VW9ffLDk2BDAdsL3CNJW2d'
    b'wYBRJrholz0fLrlDN0KeEp1D4FnlAKbVuOT1zXXkwBcSPbrOJh6yT+v/RoZVP3uCrxGXbCMnVMmVzNKg/V/NQfuwHQBld1+5Q+nT'
    b'X29PJxdX3OmbZPq7q3mso/Hz0RCOv3yZ+0psRNVwxmiCUuBQNU9KRTqYpRxJd7Hw6XPrdcKMyBgM8P/qDITiRrok5EXR8f3s9U3x'
    b'IMBHIobvTzAqfG+pgWT6su41aaSQp/4fOoPHtNFOnSrp3M3HffSZ63XX7L48vP/rP6hLgGR080VaUHCh4QHcnu8fsut6Z9/k0hNa'
    b'T+m9dhe7YvCDb6n5bwjKdRlS8i4amYc7YmBiTSjTkdT/+L7BTpZ0yA4hmbixgyfEu49Z0ovqLZALSDxTCajYql1DLKik5/YtW/LU'
    b'dBmmkhdL96IkZdFOOzrRk9snSmEHh/hl3JahIoGkTf1v3zOfZmNyVV/ngrkAr4W13au/y9ylP+ZA8keRzQ+tw8aXA9QFRaejvlB8'
    b'Pn4vtbunMyQn9keDSJPcPjfNCdYM3Sk48a7Lw+yMzM97Ezx5+DPsEptC0dB1vHppCXpo+iiWlPFuwPQBvJzrRwE9wZFxsFM/QjrO'
    b'n38G30XWsm49DvqbvKqGY4chDL30/VgECxr+p6+wIP88XphnUOZ6jn++OX1oefDfD5+4V/ZnwFFHESS/63yl9nu7sJGx0/MP8RZ0'
    b'Vim+luqOY1SZw8g9QrMeoNpN4UHKyhZw/kZjrhHX2pH+rmCy3UymyII2W4WgARguz/Tq2BQ1HjN7cDpqhNfcCnQ3B7d5nMSUlDg/'
    b'bzynvE8W+Ke8E3BHs7GkGyr/51/cQuVMXjdShelVuzVW4PNOfsfBwKDlgOdvnXpVIW+1gOUZTImX2NxZ64f1TpOvOupEiWp7vzm0'
    b'13lMJcP0r8WYOLp8FXC5qO2/zwFVCxYpaTFo+I0G5baZ73teBlkobRAtiqJxAHA1C/WdBOO/Abns0HWGcKLZ+Nc49xBh7gsMCSgS'
    b'M1nBvCOG4VAzxBqHxH/JRGzDDUe9sN6dhHFEOr4SlA8FZV+kWvNruqjXxd0GJKDMl8oWEh5XbHnm759r37ywATEfncdkVoSMB2i2'
    b'B+zgFPwO/p5qZWGljkazvtJn2jEza1zE6Wr++27b7zKjhpTtjtd607YfngsnueVZY1Ovy95zn1GLAvOLgYTv8mIAQ6jTs4S+WJPZ'
    b'6krRByviP5L9x3QECJLmG48ShNDDQQt3Bc2tNOyfsnbgs4vnQaT37Sc4k4JrI9EG2uOOFCmq0G/ojAXEb9eL2y83Dej6ylF2bfbp'
    b'ShqjP7BAt/hYUkBMqH4wpubuSzk0EiwqFloyR2fqhU9/qWDf0GTjRUvkAHluBQKeWQC2IycL7dNarL8fOQFraD68jEKEuFTb5xUa'
    b'jAPv4dNeG/SPLib+T9LyCEl7pZRERg6N8xIA3u9QwUj3q7L89PlduhomNOqPvvlro67FGpOcabpjKyxxhiGggplQQ6/BXN0655bY'
    b'06ysqe5L5ZM34xSzURSix0ybLD6gEYFDAx9ARimy4ohe4OikB1Xr+72RubHffzTVhumwSFAlejIEpc7pWapBEhT3pIUY4J0/ur0R'
    b'6b6A7ry4R1RAOshg0ctB3B+t82Foi/8dNGAH6AdUQ4NromvbJ9kZTOESFusV6uybHufNc8/ZSWbJmVrJbvuTAWQVhheEWXl3qz3Q'
    b'+WJ6Z/sz2AFBNx9xvuq/4RfRJxM0oHpzxe6paJg3q9/ri6Js/LLo1s+8L6yyf4rx4mpq0IlC3TvqIKcrCFcRU7zsRh9L0BCSxvOf'
    b'nHsAc4n1GXHcbP3KNdxclGS37ufizx2+uzlrjiXoEz+BHdN5N/jSCBhx29EglWQgO1de2ANzRCke3qFN+yqVmnYSwZYruZVHCVvl'
    b'B2P0/zuR4QO2tgNfqgi7XVmng389DaM+4sDBZ9fN6hUoD5PdCZNB2mqyW6+K8lGDFE4GVzzPwSlqkDpJtXTtxMINybVhGACM6RXU'
    b'h8kTMn7Yl+N/Bp8ZmIE07n6u3ahCLY4mAlWsBHwKkKRIfNd50qx3tCyF2684tbd7IXdo4yrslgbW1pUfZAU/dEJKzPdjc4xUWI3+'
    b'LYak/w8rVBCiK8dvZKbBNFra9RQb6LymDjdMQLBOXLOESTIqm/2DQdhenuotonbIEn4F0rynCv4F5WiMePHsfPRVfrnQ2MQRH1vJ'
    b'LqFD2f+VEH1dvwEh3O6Cbx3CWfSb8aitG/w9zOdE/oh5hQIB9bkMRQ/bLxRFePygfU1HWy7MvJayYEJ+RpmEz0UOqXmTxJU34X+/'
    b'DR5ED2rpq9sxks+Mst3OVljToG3N0UKcKxWuhaRBa+MecxodtoUOscDw7YVkpKalyPOdPC15xZjxaP0fULCdbXeOBbgAhL5XM8Vk'
    b'lYW5kuH1Ga7Oss6hChqPSzwbEyARC2rgZimT5N7Zp/GuOBbYHuuvoctvejb92MwVnj2T3SEhD6uVwcayVhWhhxTvx3lsLL6ekefO'
    b'BZQyT4dDsSTh5Z8ifciFdV2OidGa3wkGDfmJZ8e4pOi/40qiLLKQReV7Wv2554GDg6PAilOxN66NBqh3g/RcoDUxe8oLqGebmWtw'
    b'RxaP2VN2xMt39ZvgHdGcAO0YyhIe0/b+/vrRvCyAv/8UTQ27PWd+6Ma3fOflob+5xVN9uvuEYlEkivMqcdOITJ2zP/UCSs6/i1fs'
    b'ncDlghdxLwWPQTHzRC8OzToLaAeQpfWapfVqINhwt68+J+3fzsqFxHWXePFMHNSX18YBHJSXVhBImGtXf/cJ3PXbYclXz7xn50yK'
    b'V7YyoxC14y8u5jvNLWE0D/wcGTmAJRfJ4zEKmVq3N8HDOZ/FsqT79bsDEhMEhJ/oR51ZMQASILfPJGtlAYmf3n+oNkdSPCFhMt7+'
    b'q28A5r27HCKUxzCmWixKYLrmXhXa5FvP/6pX0baiSuRITYD67dqj46ERAPDXBk3jy3UsrfgBH2IBqLoTPbm73duat2J8Y0eTFxVN'
    b'n9TtsyJHz3LhtZYUFEcsEkFBNHRbOIObxN1DVau0AIzIkIeTxi8EuPp6E5gg31ysagbvPIdnpdfGuOjy929qadmjzxGN2sDRZFs2'
    b'wl83v/waSYTYDHMmWkHTF4ejaumpWikQhJg218eIOM1S9FSKaK8DOqFFhVYrKyVsQs6yrtLqJ47lXabXzDjxfn+/4KmnQCty8Ur+'
    b'TyZ++sM1/a5XoGkJBlTzAyfC2SUY7XYlvuR58s83GaraYaM7n/wGV6E/F9gS2iQBiR2fsQSIiHZRBMSbfYHn+/XDbdd0TLdo73DF'
    b'jTOfQ80nDQof0qja/jMU5GcjbmXcLz5rdU3XbTNXZMX6zAHEsGtXx8PRUyjajTj78jjrJdX6+5LA4EeEy96NHVgnl9Qf/Xkg7Swu'
    b'3oIw3SJtwIX1V7y3wpwf/1Rxy2uwSp8QKuLSSVlhaocVdqn2NsLnr5WprXjLnWT3MUwirjZc3qNzhIY4OYewHPbtkCNaVSWdS3j5'
    b'bo6zGEwGD4hypucZqTzqHEo3CTxChz3zG9i8izd8tDB4jloj+lDIDFUSmQI5YGRljeSQf1Iklk/zagUtqVGw0FhK5fH2DGazxzTN'
    b'CqC9UBRx3PxKU3+0dDfBInti5cbMJcbwwEIjr2+rjYTj2/R8kl79nW1dSHPdIMe3wQ65rK/bQe1Fld+lJZV8eI/+iit7xU5riW0W'
    b'LiqCKbhwybO8PoCpJMvZ+aC1n+MVFYBk0ijjhvDpHN8LmoGt06+Bu/MBwBWqionZ3rvXbWbxj0dkAT2iyHIxLLW/YgLkYOkPx0Vi'
    b'h9bhC91J+hrXii3QsClMwsb1CeYOs92J4DD+ghufYvDH19ct2/3eb2X+vBfWo9cRzdGK2gKKe7Z0Xiv8XwSdYdsB5nWu938LADGy'
    b'7TXysuFqmz+DoJHghDi/BFFb5ILTGuo5cGNDA2QzhkxX+CgtT/JV2O8aGRwRCk6pm6LGBET7RaLUAHM4DjXHBgyOjM+Kq/3JOp4Y'
    b'6O3LhkZGBHH1sXbpqp4Ro+aWemOoDbSBU2wMYWMHELcRga9UfWqfhoxIpUlaP79zcQ7hbGVvmvkR2zu+W9rNXIT6P0mGr64N0HNo'
    b'ifOnqd5PHjHZGyf9TqVwgw1iAMIKI9arfcEvN3Mxu0SaE7JlIb1LacbO7o+i5r2aqTdhqwOD9UNWWXmhwedVkyzg2GWc+W43v/8n'
    b'pyNY3ErOTHS4dI59t3OV3WG+pC6GGbPPM7roztJNsD7jaZ/qCSq3UeWpJzlN7Z0xxppeMLbZ5/EE68maO47YunXrt7dt2/aM6Y/e'
    b'fPM/dDVMJby59T98mXLvvvvuj0Q/Mf1A9M+dpW9QR+m+HnZyJfAMKvMvVMcPRW/4+C9//OMf/46zTCyk4b9dmrqc4d9AmxYRg/Ki'
    b'PSvhqz3qjCvFmkxQmWJ3/tR5z8kMYFmN8Y0cRoXy6cqQgFhZUoV2zhAOhvKwXdgVT3tudPLE4c0337xNTAMz/90777zz+TvvbCHG'
    b'wEdirEq+IDCu8v+Ssuw2vWnTpiB+b9sWgU1+WrWuMhA6KruZOqib+Af6/wvu11k6Qnn/QHRSFPeSiP+iX4n+pbNOHDy0huG7brPP'
    b'0JuhNG29ZK/bVFVDRxD1M/wfBtgFnKFAMoTc0MNXXmOOVNOLwCPsOnWo7NZ2L0F5COQZKphnPeoJlzViEON+U4xyoMSAiYl+XYWp'
    b'pXU8obx/R5lp4fIOZf9OdBNBAyEs9F+MXV0j0bUfVpmT3JPrTPdVSUAo3x+8u23r33Lt6fuIOv6Bevjvuvg/kUJC7XWLmf09J3WF'
    b'h/E7zFv7q2gByoejVcRuQUiIRwgyU/+6i6oQg2ONjSg1vqHKUXJV9hnKWThomDHzBahuNv6Nl2S1i7EZOwHxm8UtEzPUgDlEf5OY'
    b'G+aBLCi6ahDf37XrDuX7hQVAonc8VIHB9yShAVMq/U9dtC1cJ4FdrrW5r64CwhrRwSQc9BtBwNDin4v+nega9VpI/ApNxUUnBmqn'
    b'+2i/dIhOqgzxxuPikUpb4+k6m6zNY3eoFGR62Ijt9tyro85U3ohDAoX1GThDzVw8Mm1zwGfigiXvdeaLGX7oN0Ljosdzc6Y+1Qkx'
    b'xg9gEpjOjPc/RDdFlQWEhUAMS8xsf1VmXg8RzlCfz/+skxbBOeXZle7J9xHaiCj97yogdF/YHP4B4eAy7/hUQP9/SPq04HqnkuAa'
    b'N6id7qYdizcqzcIpP/aIXr0msT3ExIGOUCX3g6EDCaebKU+pHK7i6WUhoIdq1ByURog7rL3JaHlU12gYTigN4bFJNBEahJgE7eF/'
    b'uPdnPL5CdLLEVF0FhPL8KxF5U5nNPlVAabsQDj3U+cPSEOCvRH8s+lXpvroKCOX5EeVhfv3+B4ZBPhVAw1G6BFtxnZ/61MRA7Xel'
    b'2zK+P133llGeDaJzKtfDkL1h5gK36jnXHhLQIvaUb07Uc8+O/UHlcJi6bK2BmBGvdYoLofNoE+wd0HXLsVGHGAOhcFBM+03/95i/'
    b'mpFS55cpH3kT8/57nyqgtBAQiVlVpussBPWIdr+5/T/+L5B+/01VAeHhxc+mr1k8RzxfgjWb0yUBcXoShhlibnwcWJG5xJrvSQ+T'
    b'mYVrKySc97Q15Ert2tp4eaiP7WFWQzZ2hKQVMxosJU1aRE9BKVz+MELG5feJOkpahjLKcw6XVb2Q4a5SmyUkZhPzfVGM0pOAUJ5m'
    b'DeIXPhUwc5+erjMExP9s7s1boSwAVOZ/FfUgIGKY8ksY3/nP/OQnP/knPh1wnl+UnvVvuj3rqEPtEmPhebtGx1IEtVF8edIUJiEV'
    b'pQW3tLutdWdLnq6bSFGH8u0130QHzQponx4d6MYKvwiPg1b7VFdQ1r7pqGBoH21dqpGwjOW4jl/2YV1veGvc5wBm5p4ERFlV1zHR'
    b'j7Zv3/57kH5vTulJQKjOP3LxSlCZngQE/g3K81FJQJz84ebdv+3TAQuIo9PPGvf1a57Fp8cO1gCOWgtu2CnOQiJFkIKI2bqSDlKE'
    b'wZ+hxae26a1ysY5wR8lU6C0LiSOVhvizDd0YtoOLFg4QEXorWV9hcOXfpJfVcVGW8mCIOWr1i5eyfhJD0/UjIIDy7ZqeLQhGS/QR'
    b'RD0pfbYEhAXTR+RNAoJn8+lAKwEh+gOfHjcw3N7i9nlBDDsj4pOY/ytq51t1/jqCwsKAvWE+pRydrM7v6mHF5nHKmO8+VtnR3SbB'
    b'e2Bwo5/6Qbf61MBQnRgmk30C9avZfRStYyIWcw0gIGDgg6IYz0MIDG/ock10dNrRKer8u157apXpbYgxbV/4Vek5ZtgXGgWE8mzb'
    b'+rd61gY7xZgA4bDajHqTnt3pAaX/i7Lqj9agfHSK2AuIxYrNjZXLK6tqAOT19dKKzb427Zk16CaL3YN949f1InqOwlsGElf1sMtQ'
    b'krYYJQtmoX79Z0aDmBIQalrfIcJHAf0KCADDKi/elAwpfipiQ5fwh9DxByXm/mWvLs4q048N4jSCys/xK7QKnw6oHuwtYYMgn373'
    b'fF8jAgTEexpi0EbxQ1iTbAxoEvofDkzNgkP57/Sw5C5+O7krJBxY2Bgau3nto1Yay8hBN0pPH+vQPSY61u+YSC+B3bdOeMxGDMvV'
    b'qUH6BRGe6yZaBcKDj5OMQPoQj0UlY4hBBEQzygwMIybN4sfbtv2lkytD5XsSEEB5Dpae41qz1lKu0wLiKA5aPj0WmA5lEMZCVP5N'
    b'MKx7dDo2hsVHkk2i3/BxTUAYJZvfp+az4QSjrRt+Ufvd24dHl6iSwSXBEpVwWdf9YtlIpPCF0G8Cylz0OdbQs6fGMgkFgs2ccDqu'
    b'2WPpJ1GngEhQ+ZgGdX1Qz5ZulelHQLzhvLr2TEcoaztxzgLiRz41FqDXVztj1m0/GjRptEXRFdsiYuGUjmfp1KJQCUp7Xue6+kaU'
    b'gRaiMtgtUid8Jl17LKAXEgurSuoPoelmrGBrB+UlVHea8tzOMMOn0su/7pd/kiGGTwX0ogjUed5lx9LTsl8B4VmDP6aX5jfjfcop'
    b'zS7NRS99hmu4WGWoXD8CgkVacW2XOZOexUbM0Gr8nLhhj42BEs1YbWyH2yJhC4o2Toem/6fRat3Tb/GpAkpbBn/QqVVlcPJRr4hy'
    b'dMAY68fPD0g3T3wHXkwYLHU8UDVohfLiasoGOg07W6tOvDaveRiBltIyxp7ObUeLUPmxDDDTr4BQnj8yk+EOfUZ0WvRremfqsnDA'
    b'QaqSO3wzVLZnAQGUb3OaXfHz4C2KfeSX/C9pDw1u2CMOAr5stKbMPpozIj0pnT0197n90+OvT8NttU12205axpaq9gfatOtL06GV'
    b'F4CNFHTjd4liCkbH8I3QS1zp0z1DdSA0Tlk4HGAY4lMzoOsc9Iuv7IsxSrCA+CWzD3a/vlZRQCxLZZopGHrb1r9VXf/K2XuGe/xf'
    b'U59nRk5WERC6NobIXaKW92ahEd6aLjLySDN2aAg67nXyDMQQZDrvp867D61Xx+MeChNAppLXo9r1k8obHpM6QhfFX5VcCUYSfqBY'
    b'p5GGGlL9+7K06qW+4hdMPMy2sxS+JqrXDV2rCLbRr6F0LmDrPwFV6GWhd6pY9iUgWC7O7MVR0S9NaBJMff6gipDpBE9bptkR6Ac+'
    b'VQnKz1qOgxZU13w8iF1ijAyTGAhXlZg0LVLsqK2qXWJruOyO66o7zrNVGVz5GFqcSh0upGs2aNhjCT3IBtsD0lCD5dr9hKfba+1h'
    b'nZNmQB+BmY2zlsw7nZx81XH/nojVn1WAkEnkpJEBGgXChqOTxgbu/ZOfzxt0XPr/sTuvHV3WDjGjkTQH4qc87lNdUQoEk4YW+1q5'
    b'ao8d9CB36UVghOGhkht2z1v7q8xhS9+WTI5monNpCIIRJ3pLp5+xX/z+yJyR0SfUhrAr7BdtdxJpZcP5bgmLtsNfnWeozKxb5Zk9'
    b'ax/hTi3iGpVWhY4N9IBYdGMxlwVEzw5UqmOrJS9M3uAxqTQ+0EULgQ8RCk7H/fssEtfX7WnD4YyMlohQBTPCFDDzdpU2qrZ6sJ0B'
    b'vVeoThZ+IRBov6O7GGtQ6MGSG+onVpXo5buuVktQGYYJV0WU3YNUlZBZzsegXktvokzFVJOOLAU/VRIOl5LgyMgYBtQWmWVLQY6O'
    b'SmseyICoOhbRvs0vySGqGDpPFOxAdcBDjU983FN16hN4vBf7FVIeoWCt4bpe5EalJUcV1MDjHm6kBWSHy1Jf+bFXvDhOxsuM2QW2'
    b'MrWTJ9XucEyqNNOgvExfpi36Tz/66KN9ryvRtd8wnyThcLouzWQkYaY864ftyx6hD8CyWAJxsJRWTP/Q+rJmwAvkXBqOiHaiRehY'
    b'THnqd2gXItJfdHJGRgG1CzoZ2ldaYcmiqkrOfsq3lPxug0SGqmyMTFA5AjWXZwCvqe0/6tOTC0vj8oPfIM2nK8M9f7MtAgPQAUvv'
    b'o969i2EHY7cw6uh4tz7YQefBT2N855Ezhga1jS3uyDaLdniW4miagdNv/Hxg4paBkZROJ3QsaRKdDJfNUP4InSCibNgdRD0tVxhr'
    b'6GHXIRzEqGmtBi9jIKusyvPBDvNBLO0RFkhyrnG8nMeSHQ2isg0kY/5A7YJFV/T8J5xEGustaEvJxvW6qGOkap2nDRJfdU2PXsTJ'
    b'wTBNaWJ3mIhQBpVge0SKhp2MluxR2Nf4Cums8hE5WMcz+rCxKEa/16XhRbpmyiOaIZDQJiS4Jio6VUbvoK24k0Gtj01v9X+l/mML'
    b'COc7/ccgydRjR+2gbPfqBrfR3eaH5Gtxol++GGvoBTDGS55hyWjJtns9OVGpTOx5aFWuJBziZWOnYEoVu8UOGy3PimYIB+XBAYZA'
    b'NAx5RiYicMbcQG1ghTuTD9WmXtKROCTMohUrhPWbHa9mxHjoF6qHUIpcM63S7GmR48SB3tovgZeRNufdoFOV1SlrD4dEF/SCiy3O'
    b'9YJxkCKGBAIBwUPdF5o1BASS0teJcM1OQWl2+HTGhEMd05fRHP23gNoAHQ/2h9Qu0Rbwftyl4yq1tSf0+2WfK5ym+oXqCg1FlIz3'
    b'XKvjNn3zAnoRDdZav5yeDDLKz7itYX0GL9zMHlv76YgAabACKw1D0n77UBDyC4HSkwtsxvjCnQi7tbXUKgGCQOeSofsqbQpN1O2U'
    b'9gJTswHUdtE6tZ2eY0LqGhjuqYs6k4CYP0bJbrD0jBfjlwOTvuzTvWN6U54DaAQWDleahYPqZ9+CCx52YEhKC3CONI8b6WHQVPw3'
    b'Y9yh9uE2d8lDU9pHW89enUeTYD9YfCIeE63QbwLPIlxIT8Z2OpmeYjOoLLYMylEeIcRxxqZH8x56KRvMoOklXUWy+nRPcM9wyRoE'
    b'AUGLALf6jXcasSpCIOkajPtQJ/c4f8NaD/3H1RWjJk5e4xO1J6Ml3DaYkUjDycNK67jFvvLgd/MxZZ0UUBoaKMx9GOGh9tSTgZv8'
    b'KsvSgGj37szorEZn05tRgY2KRZw9EcfLnSR7O6jcUxY2eFgWKp/+M798xNfA9hHSngai34wxZ4TuUtpu9zLMgWctYozBt9V3PG2t'
    b'EYPjqiqzDMr3mm1Ye6amvrvQyaS/TrraaD+b8uI0SHuj3rTSGffs3Am1AwyolxRDA16ajxf1AXoKQKsySUsotAH9xxIdOxu550A9'
    b'DEmt407bIRqWkrsM6VdE89eaPMZwx3N/6v31e72/P3FFGvxg9P/uVv4Kyo937lmEgdrEQf0mXmramp+ZuJ6YWmXoqE6ndo5wUL1M'
    b'qw4Ur2NeQC8JgyOSNF5ev0IiwR93i4h6INxnL7tHIEz+iyIEAD1K8YF0fWJbfuh8YxmZar5DTEfwoAM6opGeowNyHMkjdBRK3+Ws'
    b'GApZ58NQsqXrvfLGrlh0JJTlCFOLOm721Ay3x+MWUql9tzWSZrSAXaQLbzK/xAt8JGepDASLyhJQFKcXIvAs0DF8HvyRPvZ1fjO1'
    b'OW3kfI95cF2THqPzmLCil1zG7EHfDSPkTQ8n6ADwYwiNwWP/CD+g49qHH37wXX5baLTd7El571bbWS7CbrVM7aYnzcHt+qjbc7I5'
    b'YIPoaAPJaAH34MmRqtAk+hESlGkup7owPiZ7BM5Rha1DedPQAq2i49DC94nRi+FM1/iMGcMH31rf4wbfVr/xW1jaLMSVtkYUs2Zu'
    b'W0wzrhcNZasE1RtrM5rac1+dXoYB8+kFpmhUyXCJkKjFT0F1rbLt4YjUz/DgNMOft3bRdS6a3sQbDx+qYvDKqB8MHcoCQN9ip70g'
    b'97b7Jh5qHEgahtrU0Pa0VP1hc0jt2McZfjkZfSAJCUvcJHlxTGnem7Mn0Kio1zaGaWOmGpnSdnnBV9ehhc6jhaR4EzPvJw89hg59'
    b'p5f17gk+FO/fRsnjfFedmxGKvgy1JaY8GX4wtT4jlKHOPyImLrxz+4HqJQ5lIRzcfs/r3rLmUBeSkGgy7LTci6AqCNtl4cD6i1iy'
    b'S5p+k9awCUo7oD24BzrQ3FPp3jCQYQQdv01NxgiElPc09D4nsV9FCH59n65+NMq70sx7Wb+nDY4S7Cq7XGkMOz7sd7s81cdQ53wS'
    b'Dj6y63e2OdQNhIRebmHgEXHEz6GvvTZsqGI35Tf4bwNSiv23JjJ1gPIkJ5lbqqNRPVUDU3rEpdC5jSTREynt/ir7SGTMhN4dcTye'
    b'ph04KaB0vgPf7ePU2+v3fgvuthHQE6xxpMV++1UHu27jrJT2vDjUj4DQveKpS5hD6kidGtvvZc1hWNALZgr0sCVx8llHWKzvR52n'
    b'PtX1ZY9Hi+Xioq6ebGpIb6WhSPO1de4J3xtenEtcP2owAiX7U/QBvbfkv3BKzNbs0bjJ3y62t9NxlQUEq3m7fkvliQAt/mZXXRbt'
    b'Ya2oa/lm6Psn7YN6kubA989TmcMGDK0XTdjwYnEXJEbdxTln6wlqeMxNH0lDGNffdnMezonwxEQ4Ndge3CMdoMEiREij5xOlVYEN'
    b'Qw79J4hNy6hE8xV6H0wnsoBpp46xOQzvUP9v+RvhF1MMHxAYSmMTZwTyYrUDtE1sC+SdYVtoBdWHH0TSGo7qej339P72zISkb52m'
    b'MnHKy05Qs4BYBq6PyBLtLUk48CGswjHmb8vYnYBwgaFV/oZ7I+IAvNxqIxTyOU872wNChsYa96Ljbhq277Whweo/fv6nVa4nh5tJ'
    b'g94B2uFT+CToeJZ35dmh49bQbuM339lMR5yPYmcp/d/jGakYHuq4xZoA2x60DLhCutpS4T6vvDt0/bd17FlroP3oG+5q0SaJizqW'
    b'u8yPPfTimctmDQUfIqlyfQUJTaCsKAUcvdmsztpWcYlGoHzNU2NsyxZTZwgREpyfPRRTwy4Hz0W1pee7nsa5qhMHH4TGfFBHQ+C7'
    b'540AsdYQ4juKdojQ0MJuQy9v5kN9Dz8HHSN+iN4bBkE0OrwSF8H8On5oIXGgWUhY62hehNdXWDfXlXwcyquSt3TaaStjFqCPwKY5'
    b'ly2tyzMcfW8UTINRHZumNYpGDYFG6kas8e1M7cENI2wPTlvptCs+borMgn6vca8XXpw0Jv0+g5pLXfq9ePoexCR92FhGFWZehCAU'
    b'vbWO7/ldYDh+tpmhgc6hZSAACAewUcdzLrPb59jUmf+hpekYsUac5zjfjrr1e60o7V9BbNK+e3jVyVDogoVD8tVB6Hc1dGfMEvSR'
    b'cKeOHbRKH4neZEepd6gFqnMLDU4NLWY/EhAWSjvoHoteLdL0m/EnWg69IQ1nD+cQBsp/wkIj7Bj6/YD/s5BokYTdI27wbPI64zkc'
    b'2XtkgfpeYsgN+k7LeSd6FmwEeKkWGpoZjWc9EoXbQOdf94zDFtdzyv8PqY63/P6O6dop+nSstSEP3w1GRjBYaBAIpj9NbXqmikhk'
    b'LAOnrqTB9hwTImMWoI+yBAbVkY+EcEhjQHqOvhZ6tYKusauVgNA1XvH1MF6G7UFpTJl9iiDQb9Z/ICCOck5pBAohPz1Y6kXXuFfb'
    b'zX8Ehn5Thl6zoZfz0IU4BAdhFCfPKhAAura0rZnein7ekzAs78tMTIyO0Az0+wDpvDf/T9oBWuC0n8A0Ey7lGvFf4FmVViyuszay'
    b'z50D6byvj0WF8RghpP8s2GMmgaHLUV13RbneXqDyGKn38WwWSKmtnSzuPWP0oA9E4JdN/mhQIdXVIGoJRKu61rlXx1X2GQ8L2Jcx'
    b'be1eqJb6vcGMQdwAlrIzdj7tc1tshJueq59mBnY+R/hENC39xwsPp62LzXPxSlvjumnwbVVkmEP1PS96Sfdbi2uv6mJGAV8BhBtM'
    b'dxhh5tNJsF2ysMPrldkIhkosk07CcLXvv9hKDgOln38r96xzrHHBGNmwtb7StpftPHwDGzeDYc2soamVoTTaB++q7xDyfHPVkbTV'
    b'T0ptjSjt8y/69DhCHys287VwKKac+IjNjNYrVMdiNd4THkpQJ046nyZjWDJK6Xe5R0yxCFA/SaMHYhhBbxcqruokgAjnsZ+ksP0Y'
    b'MUm7VL5v95rnzQgt1VmGH6qHcfo1GrOFGsOvfeW6EFzOB8Oz4jERzNkwhQvEICuU/qmFIT01dAvGiQzTgm6fhQOGu5baja75HX8X'
    b'DIUxzasjgpZ3GsPE9I6VlxWWBVPTSyud6/LuC+Go36+Jrpt5r5PPpwYG2obq3CAqjOJ+/wjwNa20qIwRhhosnosxLZYEhAUGDDrQ'
    b'GJFGrzrwlUhLhlO043JjxUDGOcbUYYXXb5jhAu7BLndAybbkx/Jh0oo9RPU7eQl+VGZq/U/GTY2hWzdMnVuPUPB1cBjCFnIDptO9'
    b'HmwSZBGbk/yJ3Ls3bItowZRCpG3RO37U7xnGjmfXEeGHkRZGnyFgEsgvQkjeRFiQhrAirfSd1nOO9ChUgs6l2aJiqhMonff+Ec+g'
    b'Yy2GQl0DGxfvsFVbavuMGSMON7hNIoxhfNBkwOS4swZt4l414CdVd8NUKNC5CLWvxlUMbZTGVB5aw3kRDFT4ROh3suIXTMn96T8C'
    b'otAg9Jv9RAjfT96WjROm0rmIFK5jsSJV6dg9rtC40xby+g+jMkzBVrJS9JLXpKCFNRjwLAyok+hKLcPv6VzSAhCGbYc+QOd3m5GL'
    b'e2SoEO9BQtRJLaF7eYZvqvtl3UXDvfg+uf+O1+8Glb9LdYVvjAUCz5WExO5B20/GiEAfk16l2DQY8u8zwSg1TyGq3uTf0DA0UGPG'
    b'2zP5QxS2Ax3xpkQQ3FSDLOwEnBfBaDB1qOr6vdbq+wwnrQRdZ2PKo78N423OWXUPQ6jqRXWmJ//7brMiyoNNBOGKXaGl9V/pz/n5'
    b'jictpR10LystINJCK9KeTVpPp/IIBeWNRVlJ2NUJfQeMrK20hkvct7NlTArcGzPvHr2AKGkT/N/TSgvoF2pAGPGouzDAAf3fwPjY'
    b'Y+RYNwD0m16XNLZxK3YWM/NiBAxbhSgECQ1W12jpCgxTKc8pX2OGmzE9r8ufIACr60RAEFmro1U/3Y81nZOq4yWGHT4d4NnNUF01'
    b'CL1zbAk8W2FL4ChCeCLECxuC/qM5oRUUa1n0LNhDiA/S96reZvg6zHgkrSHZsCAiYNfWTjJGEPrINDL8Cmb0DCLmtQdSSwE9MZqA'
    b'6m1eebjGPWbD5jz6v8G9esN+CPpP8F2CmSYB8ZrL0/u3tMRbEGI4w0g3ozGbKTHwxTBBxyQgML6J3+//CnUgDFykAR5+hDu63x/D'
    b'pc3pWfXcqPdc/0o3ZlIeZhUiapjKFVPRSttiDQg7xzN6B9h3kmPTXmdLwnDg7wX8zVhkhXAq2oaegSM2lWIGJmPCoQ+N8Q9t4qaF'
    b'Q9Iqomd1j9T3VFg7qN6X6X3N9Gm6LwkBmKQ5fgGu2zjzMOePloFRjPB4bYOYqGEzxQizw7gzdi9XWXwzOI/HZhIQsfZBR8rAIAjL'
    b'ttsP6hz3wizHVQSWhVvslu46I5y7nuslF2kLbA5pKthJUb/vJ3rvkjBCm6p9xyndJ7aZQ74GVLY17Ncxb+g8H6GGwSrLYE43hhh2'
    b'KA2D3UEajrPWAtUNMzIVV8yi6BppDQFq9gyGVhoL0HAA2t88NGkF1ZfcvU+1GsMjhDivfIzf70RTUF4ED2W4DtOqaCwz/Aiagdag'
    b'fGyDf83DjvWk67jdvf3+yNgByvOin6s8e1MMM0SndM9v+T3V2oOrPmwqdBRoW9xDrKPwb2I3vJynL+c5zCA08ktJm1DDSA5WqMo0'
    b'oKHFcFDd9MYwZoO9IkHpu83wMAvM29E12IxE3tAQnFxA55NhMJjXz8/K1b/38APtiqnKyqq78q63gAg3aTE004Lcw6etDIhK1zi/'
    b'EAYMnXAg410Xz6b7wY7zVKtnGBSql2fEpyG+eXq/FgzXpdW8nWcoMhqghrFUjZKxbjGlRcPx7yuowvo/DFWTYQSGsRnaA1B6TAXS'
    b'y9KTOpn0+xku6GfDUEjpMDcaQDHzUYbS97h3T719+CMgIHTsKy6FyoWRVXWcSDMh+r/TQ4/whNQ5Fp+RDwNgsasZWo7O4SJ/VvkG'
    b'iv/YDbrGvdwL10cYWDAkhye0R/bQyBGfMtpDjYRGjL9CMctBQ3Ijuoyg0HHWokLRoN2QUbljhajuhbUF2AkwdjYsOVcahr/TFigN'
    b'TkQuR2/NECqGT/odAkL0MQbKyNgZDQKJEHoqmxawFdG1lIbH6UHug3M8A4TQ8PO8FhUINqwurnu6OQFBmQSDqNAY0m/dJ3anl4Z1'
    b'/YwJA+qvGs+LNBwakIVDg0Yh2qnzQ+9tdJ27dB12lS78I/Q/Fnp5qDDDKxQnI6v8TAGympIITfr54AkbBA8rW/Lu7ElAUI/yblFd'
    b'OFURu2Jvekc617DeRecQVsTswNDKtCdLudHSGDoU07nDggUiQ4lwu0+CwUcI2wszQ7UPYzLmAWg4atAvw1glQRGWdf+mN96v88/O'
    b'ZiNDgIkZiW2wspVzk+4Jpj9a6q3pOVOkLDSRQgPS7yQgblYUEMupF0IIeRiBRrKxHdOTzvtRvlmYJvzuQt0LQX8QRAjyBo3BxDtY'
    b'XVFjysjoDPU+hKNbrkaX4jekBpd8KBiO4HW3alSMW1bbt4tgfgQZBs4Doobhkf4jIJhB+bQKw1BehB3hkGgfgkHHOV+PoHvgOfBx'
    b'4b6ulzUGUfpmaAz4uuT4kBn1Qw0LlZlGiMocMx0tGiG99XYxDka5OXes0T3AOMwUtGQKtBHdK0url7XTAEYVvndmbRhGhC8Hml36'
    b'JqXvg4/GKlEtTlUZGR2hhoZzE2N7euRrHm6E/wQN0loFMwloFfRY6nXzfHpd0PtlIyXsH/iI4ETW8P79PfAWPaa0l5W/r8AwGRkD'
    b'Q0MPPBNRuVHTG3owfltY0IiJ/rRSadmXvw/o/RExjG32iFURQYMtCMJvhd/+zw5Zu0TS4LJQzhgRuAHTqzH8SJ550YBTY7bgwBZA'
    b'z7daacSczBb0FsA/Qu/nPglgFmShqbETdgiCJIBLQgIfjpOidcozr7cPyBhxMI5XI2UakjgUGMWSITMadmrUbth4DzIMQQN5zgbO'
    b'2teAjAv0DmJ7PQkFfBYQtDEL4XdVvD/eJ0elobXtoIyOeSFVxniBsa8aLrEocNdGWIRh0w2+PB8PMROC8xNOWkRSepbesNV6ikkA'
    b'6r/eBbYEjLlrRaEliCKkG+/I7ycMwCWhgBGY8HgYi1t6n2ZkjB1ozKIkLJiHT7ENC0bgCCNAPg8zECqOWZGV6llZ47Bk7MbW03Eq'
    b'2eMDe82yh6d3r2KYxRTsDYRBEgCJlJ4IwYng2Kt3gA2i41qUjIyxhxo5U4+4dDM9V6jSuCVzbMMoZWY5LmbBEeh1FkPpN45B3xCT'
    b'SWOZG+HBdbGn6B5wa35M98PUKV6U7AeCkAtvTVHDM5WfledPQy+VZ5VtDL1EWVPImJ9Q48e3goVXBCuBmZizvyIGCYNc6lmVFo5Z'
    b'/CatpIIjNLBloG3gzkzPzE5Tm0XrVC9Gvud0fEJlWK3JYi5WM6LR3I1zFMRvEcvRI83/IfItMePrtsK+Qn1sdrtG/zeKEFYMjYjX'
    b'wH3Epji+vwYbAs/V4hm4f4Zge3QeTenRbLzNyGgBMckiMc0DYhTUaXpQel8CuRRTeWWGaybOwXz0xhD5KCvCLwOPSrQVZlKoE6aE'
    b'GPIQ/4BeGyGT0iF6fvLD9DAy9RRMzjUSsyt9xv2QBqX7QkDoP0KEDY0wMIZA0Lnsq5CR0SuYFWF2Q0z0mAgtA6FBbw0jEwoNhi18'
    b'LjoJj2YiXxVqVbZMKR/Xh5zGcAJhxH0i5NCOXtMzPKE890yq8TUjYyTAMEDCgNWKTyE41BO/ARPqSGwFhin00qnHh1ljiCIKIZIE'
    b'STp2opTfjI8GgAGVeqkfIcXQ4oiuvUv3QuwHtIJnRKz8HNoy7oyMjF4hZqR3RmVH8xBjPyKGfVLE1nvYDdaKcP/GQLqFGYVOpDz4'
    b'cxBxa63qQhC9pN8IpQjKy3X0f1H2WszIyMjIyMjIyABTU/8/bwsWV95z5JMAAAAASUVORK5CYIJQSwMEFAAAAAgAAAAhXDjzn9mU'
    b'CQAA8BwAAAgAAABmbG93LmNzc5VZWW+kuBZ+719hTRQpkYq6YLOjkUaan3E1DwbsKm4oKAGVZaL893uOjcEsle5+SdHezv6dpR8u'
    b'bSlqR9btG/ksq/5a8480r9viJXuryuGceq77mBVt3XbpgyilL4tMts3gSH6p6o+0as6iq4avHw/WQ0dZO1feiJp8Xtu+Gqq2STtR'
    b'86F6FVnVt/gFS/pLZO2r6PBeeq7KUjTZhXenqkndLG+7UnSpd30ncLQqyQMNme9H44bT8bK69akXXN+znBcvp669NWWKy7x2Tvgr'
    b'muFJ1HV17QXhA/GjR+L7j4cHz/V8yol7GDre9FfewUHCksfnwze3Y7zN4LYbeQn11rd9uF1XjeDdfNvz3FKc4EbuFh7Qw8uhm3s+'
    b'CdR35JZeRFDJz9mVl2XVnNKi5pfrkxdd3w/0SF/fDsy/vj+TcTlQy1EA6z7FdSX+wkJfP9ACBb8e8LdqrrdBfbW3wXz2VSl69XUR'
    b'A1cfRdsJR1lx9gRZi/eM19WpcapBXPq0AKFEtzU3ECOf/7v1QyU/4CU41AwpaKYQTi6GNwFmPfEreBPwauxLXGKJ6h1jEInCJ2hi'
    b'7TX7BM+UfE7OMmpAUhlIqX20r/4VRpuhIhGg2ihDGurEm6hO5yENqZvVYgDJHOQZjeAcXT8QlwwN6pz1Me/ItGpRZ+RzpMiLPC8K'
    b'i6IHZlndC/T2K+8qDr/N7QJRU6QDz281uAv8u99hwAMGZoJpmgsJNkLCWr9//GG7/UMUFkKyMW7RKUbyKjzad6c/8xKiDPUeQ0g9'
    b'BGFelMU6mDDetVKdTl2Hs5oJ5TM/s/LaHrnH/TLe2gMc4XCM0eTexhxBsDGHrQzNB+w0ac37wSnOVV1O5kiSIi9Dg17J4+ZOyiW8'
    b'vNDiEvhG6Yf2moLXjC9Rf1aot8Sb4tYhAPyN9LMWGR4+0mOoCQMSXM/kc7yphadMBbEKbc+/4/B4uQGltt2LBaM8ByS8AWhWTS8G'
    b'ULOF0oY7/J4w9bXqq7wWQKHCyHXEK7Dap03bLGlA5OdVLebQn08ofZ1UhpBVDd+gp1v3hOCjDyiE6S2I6fc4Rn0ipg9De4EPQ+fU'
    b'VWWGfxx+G1qna9/ACWW3NqCmQT5rIUHsrwUt7aeuddDiZS8HIRRpUyAsHCO0hOehIS5geE3ZHXGvF7UcYS8bxPvgqOUU+VgFOd2i'
    b'lGFhzGSu7TZW7pjgmwN8y1VEog+Ci/VwYDSiChaTeqe0AecIhBIZf+dIRJlGJv0VFmgj73OdntGJDnc2ZVvcemf0LhBwlmudAhOd'
    b'AT1KOYvK0nz5/nMGb+FpO8P7LIrj0Ow4rZTo59RgkLIumFTLvEGoj0veQvrSFhyDTSfMEJGfxWjjZSxutjHnKcUsXRS+AObsLGis'
    b'Vrg8mKxmyxKywIuTlTkh7/9isULjR0IpVAmUU9enoDjPY5SSkEKxYBlRQQFBWI8Q1rkfQw702GEC+sQPA8ldsVBS/3oyigq9CTzw'
    b'c4GG+s7ox7aOR+GjWPgiNzKOi4yGQeT9rphewBiTqjbLaaTEtKn/t+QDV36IC0V7EX/K5h+Lp8P3Z6//7PEvZeEmcsV/mPilz3+X'
    b'f7BNRAvgP/Ji6lv8V61T81zMRIUrIulvkyJFNEpUUgx+ISlCicCgRHk7g1eqRQF++wYJx8QKyHODynQskhyFnYiyxnO5SOKSLwr6'
    b'WwWZoGnVa4e/2wZr9P4wLW159uZErlLZPW7usbLMvUZBoYz2qrh4LhSTSUHfVlULFbI9FQbbMs/TLN+aCjhWYBu4LsGa5T8e6QG2'
    b'ISt0lTTcJlEeF0Fmi6ZKwCUp1+gBSzjHabvcSMWwGPKYqvW9xFVaVIEJkj2pkxNoWSvbDPsvmLwE8KKZ4gGRBpOu+sVkA9XjRacd'
    b'7LueHGxB8M/zT5HubvWA0uwWpvcqFgfC5RcC6/AQ+hHkQhoseqzQV9C3wtMRJboczXWnILpfQa1LpRElr5BdxV7xoAlEyfQ+fm4x'
    b'/ictVLYuo8dlPO6UVScKRRU87HbRvRMWoNvm+dcwikHnyrBzhQTC/Fj3oYUX0JIwavpQTkK1XtLQpyRWbXJIhW/6UyvlOFhouKrU'
    b'eOBBxKRMioNeUxmH0jKWBWcHJ1aLVGWmJAldKVl4GBcDdVSWhQxZaav9tzzKXSl/qou2PrvNmvSITGDOBlhBdqCZi6U86F0Hwpg4'
    b'x0htK25jEFWG47Y/Xk2UGkCHMsyZuRqad5mS0i1iUSbRUsptJ3JPSLZ2MSPlbH+nuvCT2HgBgHweCxkEBCVYRNNRYaj1goJaNtWP'
    b'/cudN02Q2o/5MfqO6yYkZuPX89wNxTNcmBnDnQAwRRV0jTK81zey3b4xxBS5LsmRrOy4CqdvBhs5h0If7qpQsycqUDmZTPR9+24T'
    b'3kkz4TeZeuIv1+nGllglB3b01MBHTUc0Z+qtFdVFsotc3a9YbT8ma/IQ5bknpb/WDTbHW/Lj4CTElLupSZg79fkRjwUX6yeHrm1O'
    b'O48mWHSr9ndT5sxP8iQHbFjAcX/h9VxG5axgZbLxkUS5CHoItqjbCc5fL+IDWLyInuDLQyf4BXjsWviLHL8Ip+T9eWw93C8ytHsb'
    b'DqDiF7x2ERAcT9dOSNH1TifKWyFKcHIVxk3r6B3RFOL5U8WAHheQT95AdKlTMxvBMe6J7qBI1ciqQSNPBx0IHHBeXQSo72d7c8oa'
    b'4wHz7+eZzbm/jVzUPeFNSZ4u/H1cTdDdNJ/LyQXFivRr22RRa9BEzZFtDz5G1deyHLZmZt64qcpEeyOe3tzuueMeFmrLwcXdOZFh'
    b'G6oGa4ZgqobkGDxayprUErlKLT8IuTfnHptwT8E+pg1PTYmWszUUcucNNTwdq8dxPjJpW48ad2Qep3HLnY2zfzMvWw56CLkzJts7'
    b'tnQN5kbTuMFMzcxJM10CNa5nS98Nn3QzoFOfr6uFIJwdreB18YRFCXGgNvHVIErT2xtF6ZFRNk6JzARKNR96JqVtrBbMyBQT4J0J'
    b'laoVTV02reoFPbpSq5BVrlihTRMtw+LEFxJXRKeZmKEezwrcTO/vjZgWme274hLTTop/xvy3OoORiv6Lcb1TthpHZ7q8sYdkCGFD'
    b'cbbnTa49MjP/d2AJtt+9kx2YYRbMsJV6yF63C7RXUbO9MgLRmvQMUHqkQ+0p625FMg6Q9hKOv7Q72fTCS0YN3FmndRu6F4d2L+lR'
    b'DBD0KRUdgQoOOzTm2msXThYJdq25HUhkIZYDn7t4OM3nVOiBSNl2YGfAzaKV3MsB4VYp2j0mNLe8w0ikQGpKXzFgFCD7/wFQSwME'
    b'FAAAAAgAAAAhXG9Tke9pDgAARyIAAAcAAABmbG93LmpzpVnrj9vGtf/ev2IydgBSorh8iHqt6UUSpGkAr3ORFP0iCDVFDSVmKVIl'
    b'KWmVtYDce52L3Dxw0wBpXcBuHSB9oGhRN+nDAfqp/W925f+hZ158aLebttfrXZFnznt+c+bMSFFU5N5GZ99CCC8zgrI8Df0cH34L'
    b'CH4SZznKVtO7byEX4VmeLwYHB+v1Wl/bepJODyzDMA5gHNgld7LM/WRO7nhjEmUg9cb4beLnepAS8g5RzkADvvjT+xc/+1+0e/LZ'
    b'xYd/xBoK4pL28AtOy4G2+9EPn3/6foVvUdI431YtDU+jzWJGLdJQIJjdh4/Onz7AA3xsWsj2+qiPDGTCLzxRUmfVidrIOjY7yJ45'
    b'KwdrQu7Rg93XD//6593/fHzxf0zeRmY3clrABz+9lmkcmw5qz9qrNgxZxszsFrKffXbx5OdSprAJPz1kUKOmQxUdOzA6s+Z2qw9j'
    b'1ryLnJlV6Hj4K2HXBNm27nzP8SxkgSKqqo2MVV93vDZ9oopbba65v+rPnZZpzux5ywbvCn0pVdWmIbRb/VkPYu4fd0HxzDQky1Sy'
    b'zNqRDfFBmCbE2urNbMkyFkF1fsAYOi077yD2KTnyhdBiRQ5y7lgwKIeCmA5B0NbMbFNnnZU9N1BvVQgHCzFR7TtgpD8ze+/woNrA'
    b'Z63Mwkgs/LAimoFuqz9vWajLZgZeMHBtKSSCZeznYRIjEim5N9WQH2UaWnnRkqgCIBw1YU7mgJlJ4i/nJM51PyVeTl6NCH2jogxh'
    b'CIUBUkCHygR0P/Ky7K43JyAK1JKFWUAvuCheRpFgzslp/koS56AQ2BkHF0hJvkxjxkQJ26rfsKheFa57eZ5m/4LXd99S2JKFRVS4'
    b'HySpwkWHJ9pqhJJALkwQSEOSKdyKcDkj+UvwHo6XOVFONPQWPMdTZaWq3+x5CHaUE7Kpe7wIfXCYR4VpxdDOViFZv5ycDjBFtgVL'
    b'sY21IIyiAY6TmGANKlFyQgbYX6YpePlKEiUp1jAnt9bhJJ/hgam3nYIWhTHxPQqlNFnGE1wbeDsJ48qIl4ZeaxZOJgSoebokWxEb'
    b'eKp7iwWJJ4pwd+GBJe1sMuAlZgjBjdD9+6Li6NMtpEWmBKRlRnjgaTyBwJWYV1lBXAHpGLTqWRgrMWqgvql3rT5qItPUbctRgdTu'
    b'2X1Ld7p2oXuFWlwqiBKYzxVY3Zb1L17OS0N3l/MxSZVYz5Nvh6dkolh86opZmkIeFpnCJkELAD3LlGRbOWcMyjDiui4O596UYDlS'
    b'zP1wiOls7J785+6/oW7//sHFg0/g/U080oZQUDR88d7XtZHX2MiYynz529rIy3g04rnfVhAzDmNazWOyhqAXSglkJJAcUBRL10v/'
    b'xG5A43MDnX3SycLnX/0RdpLzp5/iQ8EZBsoL1Io+8zKFMQL+GQHwzwnacKRKdjYylSOqvlhmMyXQI7rTqVX/RYZeSlNvAxtfMleo'
    b'qIaUYQwlo8j2SHVvc0qNrEcknuazJj5/+giXVApfBaO//hlhlftUW3UA1wVw5JkSa2iejMOIaCiMYSuGhSuTc9mxM25sEG815fta'
    b'CB6dlcnhatRixhUlbOqOehCrDbtjlOqP7IHldEeHewAphs2+M+gZDiSgVGD1DDnnl4MJQgDvtZHwSfahLJAUQMLZjoZmz9BM2xgN'
    b'ho4BT21pQ7hUTZLQXCjW5wAyZXiqbUYaR08lGbKGEZ9k7rCIVHhBCxM4IVWhIzTENzyn6wU+oPtG3+xZQUCfvHYnIDZ96va7Y6CN'
    b'hszSCA2oiNMj/cCgw52O7xNapW702r4XOPTJMUjPJ4WI9IFW9ojkiJY41zikH7dMm302m6oMQPr6dphDxlwFqpJiWnaTsjXsJlPZ'
    b'MPtqC6anYcHO4Sp0qNVRDzqHhQ5qB/RATZV73h5SSnPSoOeWMBi0zMM6A9PkDoenzbxh08yzp762aXoNxe41ew3usAojfLKHxqip'
    b'nLaKF7Wh2wbIWJYmaOaoBcJmD4idulydazQqndlCnwC977/tPjgMyvUuC4BaB59sQzrPRhXLbLavCod52+7SDNhq6R5VaDdNR4hU'
    b'JWpMZrcWyN58c7i70lcB8sWpttjQ8gN7hrI4VZsY4SZ73qjq4Z6KiYuPcZMrolnE6BX5qmdR6BPFVGV1wmoNFgyTrttRxdLhJfPe'
    b'LbqhItZDuTiIWl4A0UyjZI2psZtnky1GfOOmb2x5FRS+77vYwShZeH6Yb1ysWw4+uH2vYvsKc9doLhTdPJMeH+m97oBmRDc7TUBY'
    b'gy4Ytqb4UoHJ7JqqesmtigboTAawqW/3XPvn0yL6Howo/Q6r0y42DePKLBUwxTcmju9AbRlAvQmCcdDHl7w09Z5T0CZeNvPojuBi'
    b'aDdQv6uzsU0EelutCYm8zeDmGc1FiyaBxd+01YajbrNDYAhTwqr2oOpEnKRzL6LtFllBKSf4choQy8OLFmTCuKpyBK5utpt6p81y'
    b'b5qNMv1Ny1ShSLtmKzi8JLcm4XQGmB9OG1BT7MYUfgL2GcBnAMTRZSEvd73TMOMrolgtKZksAd9KtpxrC7Y7wlNTGBiGo8ZiSKVG'
    b'mlFdNvvw88PUjwjyT+k8ebliUNj4G/Fm0reUvjC4dZxmHWrNngU1rmtRNtodXwlcvbeXXlkH5Oc1Hp0W3my4J/3rDJkmWPoGBbbe'
    b'vqTiG4VM3XGk1A3SDeBfLSaxhd+7NRVM7JBw++aZCI1XIKxubx1Mb9+TrUVBvqLHINGk6APqfcXaFQ0FtDkDWHGGNpMUCyjQuxxW'
    b'uOGU4NYONmwJD+gSjkm+TtITqK5iizyqUFuchKucdIVCs63Js9E9eja6ebbewp/Z9p62gFaQpCvyUraAVfemB6HI49I/PtGIOr7M'
    b'cveK1k845kCkbadoA0XW97BCIUrhGdLq11iXQC4Heu2O2pjVQd1u8jGzR6FcRXL4og0Vq2+MofWhFWvsebR21Ysyr8M21GGzwRU5'
    b'bVp7KTxqE4zoXOhhHJP0O989vkNPyBA0nKqKhlJ0fTQ7alNQ25IaeNAE1E+4oO8ScpJ0rNTxkoXvEBdwUk03cIW5e/WBt2WaPcT+'
    b'WHaH/l41e1oJI6YLy+mkXdjcS09gl8Dl6Z5SQ2gAw1v9zmEIrd/egQg6mQY7PP7H6wftnganmakbvtij1VeDqYLXIxpG0xqwD0eu'
    b'O2ap6Za76DGfEKbLTzLFUxupSvFZUOmhllOjy7wKtdQZWLqtXilVG6/BgA7o3YFuO2zqqyculqBy4t29KlHskzf6Vj+YTPb3Q71L'
    b'CwmLlJWPK6ULZqhTRTGjhcu0KgZ6ft8g9eakWjFpee1U2Lse6cAOXWG3+5SdOlEkvGUaABer85Jpmoj+8qvAVqeLWr3esWm0ke3s'
    b'DXZ78L8a+HhMF1bFUKco0izKeoE2+MJuseDAaasozeMJHEiCcgLEQmEzcGmpQFM3JlD6oItgF8IagHEJjeNeuU29hUtgmUzCFawE'
    b'2vokKa2CKFvMSErqY5yGa7WNHqAZV7bw4lJFi1nGWulATSpIPeZmXb+kSgvyXV4KUWZ6i4E1HoueL1StYhv+H2BBgezH0zpvUzwF'
    b'sewZeEBSPb8LEDa5FuikIq64dnOODtDuwy92Tx4hTsZSIc2nVMeKlcZNlLdUlOPSZE1Sb634+Wl9ctIkyd3ionFKcnHL+PLm9YmC'
    b'WWZbAe3di4tS5QUqQ+9cXgBterqM5RVCNfn85gkGK7MDfkZhzh+T+A3+TcLWBS1VyTBeLKG/EzdY1OHqKE+vS79oMLQgpn/oUw5P'
    b'W4HYZaxDgaX3aEn6qufPFGXD9jwuOtwcKZQFttoJ9HhH/GI7ADwM6nR2Z50DfQTVturC3Mv9GZm4pSG+1VZ5ACskYsALwukyJRx7'
    b'jCozyV7qV7F8l2A3Tljbu6E7wrvHf7j43bPdL98Fv56/9/Hugy+ef/AM09Pdxa9/dfHxs93jh2j30/cunvz8/Ku/oPOnP9k9fhcg'
    b'9Oj5j4H+5NHzT9+nHM8/+gTwhc6/fApc9WXmi3UKLsMjWyR8rXmLOuOMsdHvIBhqmXWp+PnjTy5+8aDOPye5t7d+KQlXANFkd1/C'
    b'W9wUOea3ZFJXCfuZRuVrNqaA+Vl9qTOSlGYvUp53hxxpYvZEe6BdNcT6iZq1MKqb4vy0piV7I8ky50Ni/Vw35ZdmnM2mvEkdFO/P'
    b'PhdXnephcp0+fP7lu7v/+g06f/b04vPHFBUXH727+/zp888eyVTXcSDCLhYOvQvXmDJe4bQJpD2MRpfuztJkfUVCyvsCKBtcVKWs'
    b'eh7mcP7klL3bNtik9qCSbebjhC4bOiZnsPgaQq3LX7FVhInMh7jLFZf0XrTPGLdYlKKcl2cT8FiYpS7w+1wQh4IL0ylGgEneEovP'
    b'vW9gat+cqtUcc78uJ3XM/INpzeVK5GCCVKCxnm8WsPOL0cOxPvFyD6BAvz1Yi9rqnhSX29egJBLrD4u9a3gyYutOFA108dUfAEB4'
    b'L9Gwgy0hgycUr1BC799nT1BHj8Q2huW3ubguSAts6OdQQPdlF9fIjgVmsNgTcZM7wOuGKEG7h+/D2oCxwsa18U9I5qehKHTCgPr/'
    b'geM+GH8AnZjsJ1jPUoKLZlk9BIZq31EaWcZwItB49Su/oaih8HqQa6C6KjiZvLoCJN4Js5xAG61gPwr9E9hlAHXFXnyksxiSAtTj'
    b'PUjXimgYaZcaQNH/aUm9FcuWY5bdbK/Xg9NwVt8qwvi7bJ7/QSmEuX7ztZfpgXsdxhNYl2++Zn//e6+/9fobd49g607yxAfvWSt/'
    b'/77ZMeju+LcffxP/jF35gIDVUwcVU/w7pbLe0iUCLc+VX+WIZk8GesW0Yk0Et99P7v70SBoU9ZoVZVGsCwDwhkFCwFtohTGNzYs8'
    b'2kJ3pqdkEXk+eWUWRpOUxAqTLW5Jylx8G4qFewYcE5IOaIeo1coUtFRblX4393dQSwMEFAAAAAgAAAAhXDJzhrb9CwAA4ScAAAoA'
    b'AABpbmRleC5odG1spVpbbxvHFX4v0P+wZV5awCtKMhzkgWThBijaokWLFO1rMdwdkhsNd7e7S1p6k10mUCwHkR3JllzJpQA5iVIB'
    b'pS3ZUQAXBfpT8sgd/oeeue3O3ihKfbC1OzvznTNnzn3Y+IntWdGGj41e1CetH/+owf4aBLndZm3Nq/ERjGz4axiNPo6QYfVQEOKo'
    b'WRtEHfODmvbFRX3crA0dfM/3gqhmWJ4bYRdm3nPsqNe08dCxsMlfbjmuEzmImKGFCG6uFGGiHu5j0/KIF2hI7y3fWf5gRU2PnIjg'
    b'1t1fG/ToMX1+SseH9Hhi3J492jT++51BH5zRt4cGPbicXmwa8dut+B+fGXR/i14eN+piKUchjrtmBJg0a2G0QXDYwxiY7wW4o0aW'
    b'rDD8+bA5fN9cXV59f2V1WTEwb2mHePdutNBHTmD2kX+jxfAN32ghchHZCB21V/Vqul6EQwW0ugj7AQ7hrFDkeG4eLAcTWoHjR4aN'
    b'OzgwwsBq1mwUoTosD71g6ePCJhp1sWLu6qETMsofVxC+CsNx4RG7Fr4BfT/w7IEVJeSvz3xyCjdln2vdDThXOnf9pQmTFgpxnvG8'
    b'9iwMhtd9gpz8Md4U7v+F8f0cgtXzwJddByNjFtcAa9Sl/220PXtD+WNAtQgKQzBAJ8JsRJqU7Qz1L47r4kB8go9IfbrnBXYfBWvK'
    b'Zt+L8DoYMAocZBLUZoZd6lVnB1vAnNPvSrmEEAhCsFdvQCJs9ZZ8twsoBBw1HR3S55fT83ezvYPp5YRujeNHm+z5zQ4ghFHgud2C'
    b'5260W4xMo95mEhBzGnWk2HdRsrc+6Aa8ZlmO347o6AiY3I1PL9Sm+bYzu2SGZrIoBUEm3bY1CAIeYnzUxbXW7JPP6cOT2cNLI/72'
    b'm/jzy5QNHdDps8k6ohhp0aOL+F+X9OvNucuVBmQQksHW9PUEBGjM9i5gW+UIzN1nVvMBOCIlKBCS6Q9IiOU2e45tYxd2HgzYvLrT'
    b'UmFy+5A+m2jSrsNS9dweRJHnGixRaNbES81wbHA3A0JAVTF2zcjrdgmQkYT/OnBwZKq5nDYzgRCzVYgx1KLjEX19IY4LzpxPFVpc'
    b'BzVOdB8H7JGduMLuBJAiaArPOCEess0Q7GsA4gw8SCpq6k2u0me06PbJ7Nm+IUQcv3wn8oMzun8SP9w16Mlj+uKTeHsr3j5ZUtxo'
    b'xMB+1kIfWbBdIVAlqKxtsiMx2ZADdpGeHoNr9FY4EtM2kycjZTrXW2ml1NVavq7v2bAOtdPtaSO6UeRBDbDG+OHLlJ2q4+VKxUCB'
    b'SRx0vKCPXAvnj1LoER29AkxDGGDmKBelEGDbsaIqRYGzGL+cTp4k6VuOgi4kTWn4a4h5ROZSgzzSdthbKjaWWoK65KQm1QOc0vTV'
    b'hUFH49nfjrQT5LM4otP3BxEOzI6Dic1NFvij38PS1/vxV2fx6z1ggAAL+mzu4PkoPHCsHHSLvt1lRhlPTun2kY4Q+sSJrlyfqAhR'
    b'jBV0S8fk+RY/CbIYNPdyZoZAweNpBERKdgUBNsxPquzgNA00uYNWx8ftx0cuzoUCoesZvayVWxHsAHKm3PELhQPnK4Fmj3boeI8e'
    b'7Ruzo534q1Etb5eKWRV7LS/AphzM2JoeoMVnU4Rv6RZWW4JkfD6S7INCr7YavlTgHiutgLovOcjykSWgS82G0sohOitFrvsoCpx1'
    b'Lk6iC4Rgu72hpIUsCJXI2lBeSwdkHvC2Jtn8XG1r473ZwV78xQh2dzuPoY5HKSZnS4k8+aq0SnxVjjgvj6JiVewdA4wlxVQpAnGu'
    b'YnNuEoRyrCfHy7Qc2yZ4M8iP8lNTWRVBS4TCsImUisQVK8JBH1K5jSK8ijR2VHBLICQwP9sWeALA1JyTbZfIMYeZdVFlgImvWggu'
    b'VQgJxcODkJ0pTgeSI6lQ10CNJ5tXoUK8sbgyLQz74my2P6KH38yFBVREyKKYv1wxwEPTf+/SpxdzYTsrcyFhlOS1smRiRlO5AoJk'
    b'hwWFzk4MPCvNZ5T68nXKwj/6/YfG9PwYIibX4QZkSa6+ug1FIstRzTUMhxifXdAXj+nhiLno+OU+mCrMr9oYx0opbgjLBJpczsZP'
    b'k1P5mcSZtxWBoWWSV01lTsxaC8vzaE5uRbHP/19eupN9n7u5MooowKiMNyaKYVe4WeG1xNEZLN/8hbferC0by8bKMv9XM3jlCd/v'
    b'hj74jY9YBQp1gcdCpsiToZ4rcXX6sYqvNmZVaVt8ZocpBnzuRtk7wV3s2uUssw3CdM51bi2kTWCjx4f0LUTYTahETqAeNOjTx7Mn'
    b'W/RoJFt39PAdzJEZ4GwPPM/37KxvQZS8LCyWS2AxfXHMxsXkNKnnE0djvoRndxyRhycW5aEaSssDSG2m5+NbBlSw08l9mA7Ra0cu'
    b'zmswS6/pyWameoCdVonER1Eve+jdwLEhNW7WfgeH+Cs4QPh7Rz3A//Jp+c/s7x31wA6bP9Xqi5DSLVERg8W/5TDVEN3k9NhCqKIE'
    b'qD4Iixv1brnS1kFryxR/YYNYv9IEl+ea4MpVJpjzMOvKwwhdNFh1uP0mfjmu8i/lfivnQIWVmAEkndI/ciNr1lLfadC9Ufxi34DC'
    b'mI7v11p3//ShYl1lP7q9Fbwsc67JrCEiotbX9l4aEcrGKit/z4eaX2YuMgMTp4JC3/MHfrNmO4h4yrOoMivJdkSqKee0Zvvv4i8O'
    b'Zk8/i8dnrHc/PR/RBxNILIz4/AJMqqSmLE/sStJhRkHPszKUS/ye53YGPLMsSXBlgZ/GvvxkEfVY1m2Ab+55diKHlpJleYNkEHkd'
    b'zxqErXj7n/qGG3UG1spVtZIbKPcJzjPCxq67L4bF+4yNCDYXsdyC/QfGDUJjR295zAy475XOFWb0qmYIexEz6gyxHiW3SDpJ2dLM'
    b'2QtnIcHldpJx65KyzI68QWR5/MbITzuLafuQK726/IFscPtNYgh8h3mUjnslCvcCGRS2x2tsQxdPkYHqbWTc0PxtRNXbUChFYRS3'
    b'AUOFM4IxpmLZMVmbyHyEqeyAIJ6nkpx1MmPQGje5on9uE0A0iRZqALByZ7w3nTyRacNs7xSOT2YPua5drmgWVJihELQBAq0q3x0X'
    b'6qUw5x+uLu+n52+AMyNhUJb3LZlygH7oaQ/rSE5fTeIHEAwmu6xRSf++Sb++T5+dye4UnzrZnf5nF1wl5EL0+e5SdXsgxyLq+4T1'
    b'KVhF6QVhwSnIbpTOGohyNBtNMg0kAdNxyPzmVhZUoInsqwTNsa9Gkh417f/ypaluBA4vRNtgDdkQ1kqFWxlcSgXHGSQOeOIw3wMq'
    b'CT4ohJlJ19pjBWEYVWuMUnALBXZNV3mmRmJQ6LgzZD1TD8rroh/XcwHwBT4CQJnGpNcCDMG0vUhcARR6xKrNWpLlgAoLeTME1k0X'
    b'QW91TnkZJBWj8D8yisget8zPuIdKkdNeofJhxbbOPM2GpDDqCZmxYJ14Xv5jgOnrTfrgTIRqX9c5dTvA7UdTrgAPMSI5HSoN5C2B'
    b'LSuHfPaSqpCgx7nMta6KSsW1qKLXPcddJveLi/jLzF1T0T9WpoEJkTay1ioufyTYD5/uGBkywjUXm/lKSPI63Uy79mZIhM5W3okQ'
    b'M70/y0/jrb1QpEtQ/Jh4CHLldxo8dqrXhHDGHTZkVyvrDFkrc/rdO/DQyVGrefrSQpvV6pltjyvndaPH5ICXnTwVgZL08Y5WtYou'
    b'td4vFqTYffe8nrEuQ76gj/wy71aSbqt1XKAiAKR3K+IdSlpv4OfCs3D+8ben8fGRjCglFDO+UShDGxKpML3TLk7knEiplYQvPdLw'
    b'qaVxJkMZdYX30hwCXwnOOXcDTY+gXhtJSvmQA/qfOoI8llu4gI/BYx09qsR6olUIV5wpJ6D6//NjFutWcCtZxMHwPl6Vc1E+LWfM'
    b'PK0Sd9SSbZ2AdtXqevInECBT/lOuowsIUDwBgpfnp7O9/Xh8AgWy8Rs0RH/kc/nXd4dJEpRgcMSOB2YQqCBU/fsEVn+W/fpBhSok'
    b'9rMB1Z0LMfSey1IP9UuKoHv7L3jdx5B5YDda8jfm/O7EUItLliU31H/gdAymDc8vwF3GXx4aP3z6JbuoZ6Uh3xK7KWf34/yB5+vg'
    b'A8Tv+f4HUEsDBBQAAAAIAAAAIVxfh1+0mQQAAFYKAAAMAAAAaW5mZXJlbmNlLmpzpVZLb9tGEL77V4x1CEibkV89WVGCHpIeiqZG'
    b'EvQiGAUtrizGFCnsLiOpjgDDUIs0dgGjiBK1kFsHSIu28EFI1FQH9w+J9H/o7IMUKRtBgAKOvZydxzcz38xmZQm2Orwe+PGrk7g3'
    b'hOhwHL0bR4cTePDZBsS9Cyn864/oh0l82oP4p0n0/gCi04v4dBxNjqNfz6PfzyF+9R1+w/SfSXR8EL0eQnz05vLl95f9YXT0pghL'
    b'KwtGLfSr3A18MHa9YMf2TNhfACiEjADj1K3yQmkBBakaeWJ7oc3JI0qI4QcOYRYIEWHKEsAjHJoBc6V6GVZLUloLKBilUqIEUA18'
    b'xkF4QCXpqJJYbZe0jlsDGaPoEX+X16FcLsOaCZTwkPrSqLKaKq+sANvziE39+HQA07ej+KwfHQ6i83H0/AVE73vTyeiyfwZR/xji'
    b'X76Nzn4Tlat5gc031mVxTv9FTVEZ7TGTxRc2rxdrNAh9x1DpVnT4bRNuqQQqa9twR53Wt2FTnTY0vu6C+Jet5C7hW5Q0bWqLT6OB'
    b'2l5SHlWcJl5jbNWYIjb+64d37z/88kFRXNCgShgLKKtISyn7nHR0OFG5RSEygddp0AKftOAupQE1CgltBhCf9eK3A8GU6bte/Gww'
    b'HR1Izjz/Ozp6JgpRMJU7XXHhsHQlkZrreQq+BdRufZVjQz6T61LOAP6UUrtTdJn8a2R8PX0685yQYRHJIPwWRXwtnNHrStbrn0xH'
    b'Qz0509GPYi4u+7345xeX/T/nsu2miGZBWdAgqvNQvq0YLxH4oefBjRuweD9s7BCK4O+5vsu1rml+AFEGC5Z9eIZjiT+AfYBocCJI'
    b'K0g8eW2IGCYCjl+O4/4FfBxg8oTQzjziskb8IVjT8QEGjU7minUtL7pZdsxiN+ymoUJb8NgU4fczE50vXjrOUlzKbQcaemI7yC6L'
    b'M6s8zu2GRSE0s+yUZMhoKT+u3ww5Q09Cv1gNPA0RTxbsSYAp+AoKcY7vKN0GcVzbZ5W9bTMbWN7JpZVGzy3G2b2lg6fmWl1Ji5Q4'
    b'YZUYBuq1EygMlqENSwlYUsPolvrace3EU9e8OolYAQdX9v8eRqUnSkkc1Lx+wLOqjNu+Y1PH/SY1II6qMablyrSyK9Row03Vrwax'
    b'/YqLS3RFfbOq7REh0P7Fa8KqASWzNaH23Z7rO5LPhYbXLMz4LAzUhkYgWVxJA+RLJLTQAWnLF0ofb4Fy7dkdQpM9oy+Xl2chkqyl'
    b'HjrIWlWkdsq/RDUIOfYbdaVWsUXc3TrXLNQf86MyM+YBtz20TaxS0oQNC1opbcIGEqeFxNEPlGCNCidog0NhljKuNQ+zXVFVWIY1'
    b'WddraoHPm8KyqewadttYtZTMzHjvZs5pL1QJkouu/it7O/fAriEZ8NeyEpJ207ipU1pFXiT8B+Lhf1L25/wo1Nhjwni+UBwHM1Oo'
    b'3LyKOyvHFtOCVUHKnD/NiKurb1+Gt6Bmu94mqKfAUJBuJ5hw0RJWDzzH7KaTO3va7+HI6Mkp5S621EyrNShOpYWuafBOkwQ1aGHL'
    b'cHvLMcDKkZrrE6eAbVL2j+ouw14pLazbf1BLAwQUAAAACAAAACFcNk42IPsLAAChKQAACAAAAGxpbmUuY3NzpRrbjqM49n2k/ge2'
    b'o5YqPSGDzSWEaEcr7Wes+sGAqTBNIAukLo3q3/ccGwM25FI7D10djH3ud7M611V6Sdq8Ku0iL3n35TfLsu2itHn6zKMVDVzXcw9i'
    b'5czOvI5WTkwISeVSXv6MVjzL/CyTC02VtdGKBbGfhHLluarSaBWkPOC+XIkZLGRZ7IXpAdElVVHV0QurnxTM9eHM0jQvn+24atvq'
    b'FBF6fvvy28eX37YIsc7TLs2bc8HeI3w44B+75SdYabkN8C6nsolOeXlib0/Ohm4DP6vXVr9AHf/8ttmGuHZ4ZufIOcRVnQJv5Pxm'
    b'NVWRp9ZADYph3b+3a5bml0ZQc6heeJ0V1Wt0zNOUlz1tTcueeQeI7Nc8bY8ImiU/n+vqUqYRHmcF0A//87J94kWRnxtusdYK6DfL'
    b'c75tVsQDkfsW/nQY8SmVy84OxO5ZIfm2PizIq8deXdrzpb2GHvXL6hE9cf2UPwNKhzAaAo49KDaxQvptkH9EPWBVyTor+NsB/9hp'
    b'XnNhNJEUthJQwUH916Q4FZF95CzdbIVVlbwYH49501b1u1joNMSsyJ+BW1BzEyVAP68Pf12aNs/eQePwWLZRc2YJt2PevnJeCtWi'
    b'qmZ4u4E7F0ilYA2WA5tWhi9YR7qZr7ndidXPeQmyXVbEApguAwLtJv/Fo6RgpzOYIFgg3ZKX140LP9cHseGV58/HNgp2zgEPAq3i'
    b'mWwpPRS8BY5t5BApt7eO7/PTIjp3go7sQH8acN9ZgOVJWCimhJ0R1iD7uKiSnwfJs3JHvwca+Y5jEdD3H2Tr9to+VWW1+XdVggWw'
    b'ZoNPQivKbFexxygnJg0aCaCp9tIMFOSlkMY1I0A1h0CQUqpQp8KW0CRJd4eJQKgpEOpoaK28k76Dkus1gD/1EOA736autdolYcbI'
    b'1NL+k7KW2cgAEPXPr2194V9/WBqeKYDA5YTHgOXNbo4shbjiWI61B15Wgc+9LN7v59DzprlwBfsews4wVwjD678J0uAhy1iwm/EQ'
    b'Ig9ZtqeBF4Y9whNLjphtdCOTcicOyLYXPLu01WHwtywviqisSn5o2rr6yYW9/1XBO0HAdBWsWC72CFlZVkAyGLbV8re2k9brgfW6'
    b'aL1Ww8rGbnidZxLLirt8n/k9yAhjMSGxwiAJdYXR5WBKMnvIlxaeV3KFIMi7tgbgWVWfIvELc9RTAP5vk62Pvi9WcxFNh63W1t03'
    b'VnKJ8wTi2a+c109buoE8ttm6G6LpLcqbp15RR9aA7pyvPzbaAjEX6Ncfa+s2gTa6NYQoMP0BW1Lz1+4KtbT5ME1/QG4Zpw1UvpQF'
    b'HTEl7CVv30U+qHmTl12FYaJ9j7YknIqrX7a2JGgWfE8nQEDaXBfbdSlJcgYiBjeHUATpvIFkcx5eOspGUgY+UNdg3J61Cx+MDEsQ'
    b'oVA5sDI/CeuNhl0WhNzGkjndysssLyEqDppiU5nRK6rxBtVMt1MTHby1gIjG4nAKshyWGT2its5PI+tXVeD2iMR2DXjKixwKKWvr'
    b'ewMzkGSON+SVsaJBgX0fIYmXIibx6MwuDU//kZ/OVd2yEin910/+ntXsxAHFgLJzvo0aPSzZpeeBSW5IACXQ2gIpFPxpu1t/0PDu'
    b'wd0OfYdMD4brD5/eO+iHAiPiHQ7u1x97/97BnefhQcfVD2IonVjm4klfniT6yZnUpNF1bdVN7LvKsoa3kR3ShQNoVFC6ajRsif/h'
    b'T5+94GOq6uZuyaeSgSjbhpyPeQbFrbK0ahseqEQbC2qQ8i5erDJELQXvQQnTEtvIq9gCrW9VHL5v1nfu4fUI2EQ1xCHDvdbsPKcR'
    b'XrRPEVRVrQ3Zs0jXUcQyoK1T5e/XrypvEhTFJDNDE0d9byBeyRCTH0jO02tkTOtLiTkYC6JgEPVExqudH3r7ZKFSEngxcetotsml'
    b'roHwvjJZMR9ayf3Hwg6j0NiFfJcxhag/PSzOq48dSfdZFiYqvYC86qq4b2yi10FlRPhnVmkSLDWxQ7Kwnle8nTlPP1O7olU9YEJT'
    b'8FbDC+i/ZBUTOKqK2dLHanC91RZr4K5HfuJRyuqfmuXI5nBB2W7ixT43lQ28oGv0ZuIGE2mhnFB6oNIGiDhD3QYiWGAryqrk0tgv'
    b'eZPHBe8g26AMIzoxNAda7uTQv7H7MOQOQsrLNE8Y9JGNPidQ/aLUAYeSUepEOZCKMSMH3qjYGmcL4IK8EyaW/0Km+pMQcDTGydbj'
    b'J8PJvQUnNxWCNfnNZsV3DBu24guEurJb0FnvF2nCg4x8RoNKY+g7xFRpqEiSFGIRbDSrZnu1rHGDgeiIAxXQCQOdpxo71HM9T4YF'
    b'89DfthQDoBhIQJHC6neNBBbzGGJLL1GQbwJVkh5+5Ja7YCWfGvA0yViWLfE3OadnqT6saG0T1RVD5jzKQgq7oaT9sSjqLEt8Fig+'
    b'PUp9sjf4lFseAr3Aa5ZxJ0mWeB0gQJ3O2x/9lEVOlLANvGI2IBHJRk9e6O6hV9NCmBMTl2QGGzR0dx5TppnyjF0KVdWOI6k/Ueqz'
    b'uZRY7Qw3vR7CYS2HQtQuLydoMJOoZfGlYDU+q64FeAb03TBTkVMiDD4bb+u/vG52WJ9BhHe8eyF+PtzZ+RCL+pyPkoSsOPFyu63O'
    b'IpMprYdkT5gyZDlRlLqB30l14liB58XYVAHhQkK4asU3pgyLsM6saeawcHUOC0fJ67mOBstp+H9/dNje2yKsRzVGoOulVV5C1km0'
    b'Ydcj02SCo2QxmJgm9BgaHfRJkdIx1WHq64W+F1WWa0RWZyhW0Yvv1aojsVZzYkXRCSolcRH5wyb6lPb+ZDT4VNkxRQ/+Vz6buhGl'
    b'hDnmRLPakG0ABkzRgM1M4c+hj4HkueZQkZQQCm4nxEcULKFCs5gch4Z7AVM/cUhAL0snbhrkFWSqW/0ENnXkli9dwXaGmgbsCw5L'
    b'LV1DMe6bIRFGMATbC2bsR9wDvMKCf8rksSAGmx9sXASZO7crd5q2sex2+4H9hMQ/0/zlejk/OOdCQY81/G6SKwdwvyPIR+41hkgq'
    b'dxETmHRYoYrkyEqIW03vw4/7nwIV62DiPmVQR/Qh/28LsHy58HD2OlUpxOK8zKpuflWkSxtVB+HwemcvLWVkfIRtjVlXOX/gGKXo'
    b'h3lEiFmvihaj3pCHWdp0pg0Phodhmxq99exWjcpbNSfD27v+Vi1ef/aKcew7lLIf8cKanzlrn7yNlq3Wmmz9GWThPOMoBdn8zIXe'
    b'FEyU5bWaT3SaXzgaSOdjwR3uXDkZ6EZ7kNdQ9DPXUIbPTYvNEVNbw4nrdxQg4H4GRB1nnI2IwVRvQn5vQebNRbTa+WnIM/1CATLl'
    b'rTsMTc5le5RSfqrSdG2N5CoEcbxXXYV4IbaoQDjscpkX+KFOxjacz7Cp5fZUaBe0ylOw4CHStT8mmz5hsoFpsuL2Vne1RY951KPC'
    b'q3f2ili7z5R2Xb2qImUX6u1vworkSeKZbV5bv1uTS4weLP4Entt3w5CGoBIYszrxfUViTgFuBi0kZHBgDB1yGPrAvT1KmV6Rsvje'
    b'Y/0xotCcezJng2KEt2DnVMza/P1+aB/kOdUdPHSeJ/t0F06wTtKnWjDar2tB/RPtl4DbZ1OoKS3UygPRBKfeJ57m7GkMBiEGg3U3'
    b'fKly7+OUyZcpZIcd33bnZb3c+w86pgNHQKluYM3PGcQ8Eim3HK3DHjeQ3jTEn8mgtRtHwvqL24Pn4ZTAadGRumupBdPaktBA5ii0'
    b'/vQjciOGjLTs8lDZ+YmqVj7bIiZ5RvkCgqpbxffYls4atI9Jo6+9k7ghjkR0vOuedufBKNdJzzprAAcw7qCFvn6fbqVTdJIPyAmZ'
    b'eb8yxKepOc1LbRHLpm+nxa6qWY3dPXGTqnHGSk/FTqZPLaXczCKukUUULnXYjOTU+m7diOZ4nWZYBmwYsFFphD0OWTsOruYNVYC0'
    b'Qqf3q6Gcu8kINdMhEibMjyw7mVEQfKL2iiehlE5d2JgwGwlpah/InDYk9udBxAjYkob+W6PJK2ckYOmbjX7XXuwaA8m55hmvG9BB'
    b'ekl4CrYlkpx8XHezb6S+zz/s+q6C2ng/jQXbeJE8/fBAf3Plel279b59fxsEIU5KMHYbt7D/A1BLAwQUAAAACAAAACFcMbSWQFgE'
    b'AADYCgAADAAAAHBhaXItbWFwLmNzc51W247CNhB9r9R/iISQoN2gOBcCjipV6mdUfXDiCbibxJHtAFu0/95x7gm0UvsAxGY8nss5'
    b'Z3KomVBuBeYu1afzdN0CcuOK6pNu0vTM8jxxXSUu134vjiHGvUwWUtEN8DzE1V1wc6XE87aJ0LJgRsiKdk/w/eMPh/aKKzAuqot2'
    b'nlzoumBf9KIET+yXa6CsrbGLfpuy0jQgWyc44Ydsk5Kpi6io53jOuX4kBh7GZYW4VDSDyoBKclkZV4u/gJIADdrlHWzM9Bh5SQEG'
    b'rVxdswzvpwePRFC+hoX/VzQXShs3u4qCO88uyRtTu6kq++93xwr2/tRYuP14XwpoU0st2iIpsNW6QXLt4s1Yke3IqX44Pzudi/aQ'
    b'kne9/ymI6sc+KUXl9ta+52G+JXsMG4E1SeQNVF7IO70KzqFKUpZ9XpRsKk4VRs0K92J/sXg7KApRa3CYcSJvaz8fGxKhm3PgfRjF'
    b'KkxPoaETnbb7JJWKYyWNrCnBELHBgjsbkvrngC0S1LfLLEmWomVjIBGVBkO9OV76wO3z6AH4BZxnLoqCVrKCRBslP8HtTx2CKGkj'
    b'65xL21bz5Rx8/TE3tBt9r1rEdE47C7ph4ckH3v8vSnaBlUEY8VPuD80Wxnn2F9FDPGyXQuvhhMuZvjKlENbBIXLCZDQPwkVi/VNZ'
    b'X5kWenJLlmn6h+B7afqSCxYIcU25krWLd3N531mOIAWczSk8Ep7t37qYp/tvPgI/jflpQq5sTCZL+OhWtZK8ycy7NrfdyaUqaftk'
    b'ib1zLbTs14CiOYICCLNjNMDLYrPR9DhQGXkgGP5WTQlKZNSwtCmYsmu9Ds55zsC+8VLi+14y6E1ewCNplcMVqDh60I8/G21E/oXi'
    b'g8vKDNsXVtMYg6gZt1S3ATmEDFFNelOICgYCWnS+xCScZ9dUS87e0D4u88XazJmaNcoS7zerJmj56NvTyqDVh/n/440tOsZSWM2i'
    b'JDpE2+StlA0B9GIencMwPi840bvqPJ3CtadJ3lau/DjKYm9diIPQLWdgVMlNGqQ5H/j0aoaVe0HLsjBTwWZqNa+XVZAxkBG0bUK2'
    b'4kNzI9vcU99cKqorQs3MO+2/dNpfThrPSzA0jVnVUrQAmkOREML8bJib3OMZQHJHYYF2MAHGeVesXkf6u8U+LsCW4xejGvhjyT96'
    b'tWq/2stl1mj3JrRIixUlSO6nYbhqF4sZAO+Da4NaI87i3tnEfpxyHpwwyl9LwEmys7Onx/YJZ9H+uZyOz2UBv1dcnf1reWUJF84I'
    b'F72cED2RwolI4Wg0KdKsp+clX8lojWPqORulJJ6Rs5vC/j9MYfSx/55KgM3JQWlXAd4O3C1lP9ntciiIVdvnbGq1qEQfY7uRbWp6'
    b'M/ofSkW6VwH7qtQO6HCZuIXvwLlzdubpf9DWLri0MUZWU3VJX903ch6GxyhdyZuNZ0UIfG8YYzoCy8MVgd4GQLFGDGHNZxMZ3wj6'
    b'kxxy1hQGT/4NUEsDBBQAAAAIAAAAIVzkkc5shgYAABwTAAALAAAAcGFpci1tYXAuanOdWM1v1EYUv1fq/zAdtZLNOs6GNECJFgSI'
    b'VpUAIdILWq2EY8/ujuL1WDOzu0lRJA60orT0gx7aA6gckFr1UoRQy7l/Ckd28z/0vRnb64/NB80hdvw+573f+5g4jks6F8jd998j'
    b'hI4VI0pLHmq6iR9CkShN1GRwY4t0CB1qnZ5fXZ1Op/503RdysHq63W6vAh3ZUaA/TkLNRUIkSyImnaFQ2iOpFNE41MojisUs1Cwq'
    b'vl0LtlnsEZFsGYprHcktD2SQDsFyJMLxiCXaDyULNLsaM/zLoRGfUHfTShheP4wDpW4EI4b+pgGXKwnTUyF36GZZcRoM2Bb/ErnO'
    b'NAjw8Xqgh34/FkI65nUU7DrtxUH8Pk+iz+GEu44UU4wfPHwekU6nU5zRdclqYcitWFE6kBrMGGunCqYKz4Qrvh2jM4VVFfOQOUbY'
    b'y3S0GhZsHJTei5mvmL4pRcqk3nPoyoqJB3iqqJer92OWDPSw6t6QBRFPBuqEkc/ZlwQ/J+XR7wtJHGskxswT0SddevDVo/nD5wcP'
    b'X5PZn3/MHr0G9+j82+fzZ0/I7O8Hs9++IfB68PiB+f701eyv1/Pf7+W8vQIzufuaaxO3w3xXaZAUzhPL7mu2q6+IRAMHiBrnCo7i'
    b'gEGaAq4dI5Er2C9HbptFJwwacC6JF3ytAjUcWqQsV3ljyzHFCXHBIiyyiEKY/Esainl7rJlDJ5xNL4tdDGGbtMkaFK75daRQKpli'
    b'csIuqRQgfSuA0kYFiUjYkXKB5MHKkEcRS5Bfy3GJ35yLY/F8IW7D0TjWj8MByv4GlkwVmVAe6Ga1fHjEUHLINcri4yI5fbZNzpOz'
    b'6+1aPesh4jhhUyjq1Mm9KBpVAI8JRNThUQlIJZx2d9ieR2KeMNVDuBqNJVZiaT6IXA3CoYN09AqfNsPXuNK+FoNBjCHFNLNROgwU'
    b'xzoE7aZrgPkFJPcr0Cp8BYcSyAP2HI9wz8Shgf6Y9REwSDOKKVoxkSKXhYhZkKB8F+m9hUUru4vQR/mLZG1jA8J57uONrNPcznTe'
    b'dkCX65E9zFyWRIfXFdkgHI9a5CuVoolZFUoReH/nOvnw7u4+/LKu7JMr8J45ur6GeT/zSbtE98rkc0g+dxrJe0DZAODj250jzZrE'
    b'oWmbrwj6dKHS5hAbhiFQ0G8/8RH0YvsNrVlcZo2Q6wXfiIPuYxyYQKIFWO734SUruhUVBgC2wQrMaLHDSoGzRZi1J9S2IEmmxzIx'
    b'JqodK6+zHLgZrNwcvAo9cuxg80i3Dj7AFcCg8RU6XM8tN7nMKeOh2xwDBqdmCmC4Qby3vAwxmMiGvcQj/SBWrFepwmKy6vFJBxf+'
    b'WIFKK7Y5F2MdihGmvVxK1fRnPHUE5J9LIDAsXJnUQ4/fv9N0wY5sLdJKpa2utVv0I7pZP2gkDh8LDuWYGzthj5uDmMNxcpQyRFsy'
    b'qETNqK7NzCm0AwDLrc/WP43hmQXBLHiqm4VBpyYQ/YT2KicCB2raSqtWrGGTlAjLooFl7ctkBaOUDYsWffviCW2GNsMgxCyLSnZo'
    b'd7MMUct8WBdeWi58sTyXmp/gR8YTClyL8gZiBHy9l5pFICPXqM1dIYtQnbEMo1KDruMoY26ObZz5CFGPbAEhGThLV9tavzdBVZ2j'
    b'IHC8ZaOEVq8GmXW3Rcm//5DFokhb1mQX6eoiAuu8gZVlXGyJFcZJibERflzqOvZ9cJhzDaFlmK04XhMIoujqBLhxJ2AJ4JqOBNy6'
    b'4AuT1HPczoViIckUnFAD1MWE1TQsSddhOvqAVfV/HdiOx3Xn38F0CLeaHSueXwObpktlavQU23f+0rRcuQ9lsvkm76HCnIP3iVO0'
    b'm2zrvLC4V9XLOwkmJ54vwLusckG1pBWmajlIaHM4DQdSjNOauiMKh1ZuS2T+y4u3L1/MfrhPDr7/FSoCyoHWC1cGyeAd7kqGvYZ6'
    b'On92f/7yVX5Vo61aLE1TJvPnPwHJXl5ba1DPb+79XPy9/DJaXcMjLplZg4sWrvZG2yI2S3m3u7Lm4d0QfCkui/TN1z/SntcFygxu'
    b'k0+/K1Me096y/cE233dp3sWtM5DQNkqTq5vf0AvPT+WYKg8/q/DQ7l8wHJ5383CXqKykyUaryRVxFUDs8d76gT1Dk+dkRWulq3Vr'
    b'q6uIAAyRNdfAOCtIA6gye4lmjTfmca2kQaB2Fcd/OvmSpXEQsitDHkeSJY6RsYyGbTGqbkJJwtWwc9f+z2ofePZdc1H8D1BLAwQU'
    b'AAAACAAAACFcWH0rC1cLAABuLAAAEAAAAHByZXNlbnRhdGlvbi5jc3OtWtmO2zoSfb/A/QfNbQRoA5aj1YsMNAaYz7jIAy3Rtiba'
    b'hqLanTHy71NcJHHz0skAWbyQxWLVqVOL/HIcqqrPCcaNT9vTqcLetSj7rkI/srKpygb7xwp/7FFVnhq/pLjusxw3FJP9v4eelscf'
    b'ft7C24aOH59Ql627j/3lDKv9vkM5zpr2QlC3r8vGP+PydKZZHHQfP//848U6PssO+NgSUGOU+9df+0tZ0HMWxiBW7g8jeH1A+fcT'
    b'aYemyJimiPgngooSNr3mAyHw/7/aqiVL9c3Cq/CRerTtvqbdhxeu4N/lr+zmO71P7iZM+V8/fN7+S6dz3Q8tpW39G5eXAn7j/r+j'
    b'giZh0kGBgk9whxEFzMlXALN/1rgo0WuNPnwBpU0C+FtcVz1gtGwaTK5dC6/LtskIrhAt3/FPG5vzInTo22qgeA++yHZwPlcrC/ZH'
    b'AK3fl//FWRjCxwriIxYUHSqKsjllgF5vAxHAQ6CkfodOmMyRx0PuRnw5IpGFXJiw4xA5lU0WeIHHTsuZybKXIi5yjFXVYhl808mH'
    b'AezZeFemr7BQvHaof2hJgUkGN/Pg/mXhvcRJsk4PaiS+hGF4iHZyrc9cOvRZMqtzWGN0TPacW8ZoVpVLTeWAQzTVwmgL0ij+oD43'
    b'xmgGLuMdkRLB/81QY1LmGUWHoQJswfsexP5dIIr8HnTHfluX9Nts9KZt8D/KumsJBQGwdkVOsQ9qeDNMlvNnR4JqYCmhEij3Gm7W'
    b'AKpljqr8NQyCL57v5RWqu9eIfZysovfLcgNWXCwWbuHijtIkYmsMN12mq+T9vEwBZvrGC1gYPP7du87WE9uYDZchbLsso5Btc2wq'
    b'69OofbSZiZW91k6R91RUC7Tv30t8gW8Qw7V3HQEu9EiYGqA7Y+sFgJJFqo1fVdw5tG8TAVyX8WoDghgqFxPMNT3qFlwK3u5nJeDq'
    b'P10LVLTfis6dYQYWhaStQLo43RcUlDHTsfhLZEQ79/S4wjldOr5xqbKdVfEPVZt/Zwqpgo9tSxlcRn3XjEjhL8uPOgHpQMshr/o9'
    b'aFLyI8U9GINtlMsLm285gFLmO2Zyj/2r+SlyoA7ELCMO1ig1waofvpIvOHDeivI9O5akp35+LqvC4EEVMAcEpgTiEJQXsPvCEp9V'
    b'Fxn7Rz9SOcPr1PvqyOkwgYqjRk2O/QJTVFaacXbSw/KSAbfMhoVWYl6yxhQ4RwoB9mowiCLtxZcIURe/AAaOQ88UpCVldZcOrDvL'
    b'0QGW00JwWTvQvK3xtwkOEjOxsV/qxm4KhKjdMFEAJ987fCeOvUpeZ4Udgwsc40VanKmrKbc9PXvXkenNGBGrc1xVDvqTkR+zyGfG'
    b'NsIiNK8IEV5BvdpegLYm++vA3kn3AUY5KUmvxhy6jKL5QWYom6Jz1Jn+ik3erCA2Ctzz9JVl6MhDVrF6ZG+AAqibbSVVS7huzAbR'
    b'2gorpguvln2/JYdxi+D/nYjfXWBsMi8DCOoGqlHQ7hEF8ev9qA9tdbU9lqwY6bPctZClu/tLPQoJ1GgiYCH0QafriZSFD2EPVACd'
    b'BFQPQ930LNVCHfcaLMMjlIPyXbiLmJGiLwseqiZ5lw1csFf4l5KBnsGLpFhaGtgft8UAHx8gkHutBKgRzc/gf1jvRJkwv+Uy8FeO'
    b'eurN5WRPoeTMuepmfKhKAetKALFlXvDTdaGJ6XhoBt7WQHIP+lUQn2wDKwJ0/605cnjODi2wCTO+WeT9Cb7WY1+oIrJjS/pR8YQr'
    b'vtNZxVjrVeiAqyun/6IkQqMMXOQqMO6IEQl4eWeFePW5DP3CK0y4kRvDojF5TZYamBdKmtlwADE+sgEkZPus3u68c6wQv2CiaOoE'
    b'lFyiFgaJblkhDkw32l/WnqDCah0BFLa8ehM+FHSvV++rKHLK8zhgDDqL+M12DGEWByhbuXuXzq8kXykXim5cyOtrVFXqShOCJYL/'
    b'G2Y98JUMP9e3V1d5FKfjLTztcluWRiIreiZhnigQejUbpObB+B1uASXJjTptfK/XCBBu08a/2w4336bYZEjcu+EI4INGPEiP0/TG'
    b'C01AO0TrBMhFC4nQz/F34IEs/Bo763W3wGNZ0RHamsRoEiLjG6LymOGmeCzT4G9drF6vs+3duaXt0vUhZ0urRtnxglBUyoHoTj70'
    b'FSGvGaOI1xwWqXL5jEnNM4eyMEoMHSN8EcH9UNEJnWwcEtzxMhrgGvDCGAbsHfWpKr8HmlGjSIsSYXUB6fs5e8PsEAdfprQteM+Z'
    b'sjtUEv+AC4M9Ui6CVxABry8Uf4SxZqAXgc4adVezuFWSsQI4mQsmY8Z2S/ciwcSrFKBAk3r1xqICmFJ0Eu7Vu7XYyN+wtEbQ/YBI'
    b'gy7n6m8TzAUVGzA4z5qSaMBjeK/0wpBTY+3ysGdsRK/j2FZFkkkC6gY7cTINOoyLBwmTm3VrCyYMMA00tmr7zlXwElNrmQHGhTtp'
    b'UUukFhzc+/E8JYt4rFjDhjWvUVmDkAb66ITffmAFhdE82TbiqzwNSaa3eQ1eNsf2qurjWQgigJ3JqalYo3sptJx6Rg20Pr2ppraI'
    b'EpRPYGNJTCWuyMyTsOFc9lAP/RBg1vSJTNlQjrVKTczqufVNgdC6iPUsX4wKrMV6a3ALXComty728R7QD8vOkLSVvkEQkJ54a1Q2'
    b'9wWF24DXRltd0oq9/3ln3PznH57nmPtpAE31sWus+c0xkp4hqMpmd2jQu4fuRaGxRx3k3USuxhc6m0zMYJZu0xer/wwlhkQsaNaq'
    b'ylRl7G5Q7TFUApfd1P1KOzIqbeM06fV58MSLeh0WqOkvduQ7lkADplfHSaofd7dMM05+okxSuz3joKe6EMs2RiXNp/DFI2Gw1TDq'
    b'cx2b2K81bXwFJDNC7WmmesA4MDEy5nYqEaLtVmdwOS2RwxJOJabSz48pFYQ/bIyFV40YdQ0L7epe3QKkyayfnVH/OmV865HGYnl7'
    b'h8ic9panvfqkCo8PVB+72GfYdRM3ydbMNO6iKeEF944PolMriTP91TgWVAh/HrQSWSb7tvGR3MwX8oPe7mZl9Gh2c3js5j6lE7yx'
    b'91bWE75zihXesRtScc+FSmamn/7/SLCOGNPnnLk2POl7qCm81/k54C51ZFWlofeu9jxFPs+w+X+0hNHoTx39WYz71Ud6fFq8vSvN'
    b'+Zhkx2fNacoZyrl9tL21dS3G1JM6xhwmjW6r0g81YP6HQ2g8XZE1dnduI1GiTbGFDDY1FDMdOfbQqyCpYKq4sSXsST/iOaCCT/oc'
    b'ddh0plUFSOByuv1sJPyOYGVo++w8xTqTM4rI3ApB649PjWdU7nJRLQ/10lsTdg4VV0d2+tRSncmH9x+qWA01d/gNBrth69Gin3Wj'
    b'wg6CBtJUIQcFbFPNfb+eeQCaG5fSZrDPYEIWW7E58hXf8weEkazjnzmSjX21idtXP7TCTtgniSxD6NnNHEPeXvkmScR41LgeEWD5'
    b'Zh3ovlGJ2/ZYYCt6acl3/huyp4w89mcs6S8jx6BJ28XmgRmfiE1jsfFJPh+dqDWpKEeNSYLuLDX4lq4bvPGHuAV/5KM8jJp/6aJ7'
    b'9Lb06zxd3d989KJW0c6Sm0POdPcNbecTI/1E/fH7XnaF6sT3sfA3pTE4oL7s+XTL+v0T3+kfML1A+zu5QvxI0cbtrbNk8zlNk40O'
    b'46GAcbplPH3QzjYcyswWT6YxLKbEXnhTzjiZnAMrMuYC2o+llHUBP0//gZV1znTVtxUTwjnemL4r8/zkDkHcbI+f4hGb/57vxuxW'
    b'S8n2jh94PHq4vAojY7qTssGRS7/xpw5qaWUM5Vy/idC0l15df3m0qWGPedmW13ghd8WhvUv8oML4NaIRMyZuV/lA3rGPCEbGbxCS'
    b'aHwqvJH13bN9LPvFqJztw5//AVBLAwQUAAAACAAAACFcgzo9jFEMAABrIgAADwAAAHByZXNlbnRhdGlvbi5qc51aW28bxxV+L9D/'
    b'MNoAwm5ErqUGbWwxK8EJLDRo3QR2gKIV9DDiDsmtlrvszqwkRhTgtkph2A7gBnbqBFLgNG6bFn1wYzdQgfyaPIqr/9Bz5rI7y4tk'
    b'9CEWOXPmzLmf7wzjuh4J1sjBD39AiJNzRrjIorZwWrjQThMuSJi2A/gv77NE+ObDjZjhnwbZzoVIk4qgy8ze28N3Q9fp5HHM2xlj'
    b'SVOk3W7MHK+BjEWWxnz+MaAIIxGBAI4nZYk6xF1Ql5HRiCwYFh7JmMizxBKY5iLtUxG1A/i33bvJwoi6jtuPkuZeFIre6rXl5cG+'
    b'R2gSErnaY1G3J1Z/bC2nWQSyUJRgNYYV3qYD5mlZtF0iPojpcAMUrF+kN5r9NGSrlf7mdMwE6dA43qbtnQA+cNYgvN1jYR6z0CxE'
    b'Scj2g+UGGWRsN0pz/j7tssBxwHZ5loFoweZWg/RptgNnNrcssRK4NeAsZm2RZsFaaeHf5iwb3tbrriGwFRrAFVnlEhCaCqa94jph'
    b'tAsKKCI/CgOnE4mm/Oa01GIvCkOWBCLLmV7hTFwXEFDgN+Y64C7mNJxuluYDYDWLhGYRbcZ0m8VAeP7Zo/E/XpLx/a+L46Pxl8dk'
    b'/OLl2enzmhPQPHNFVuECAZewfXE5lYhEzOaS8QFN9NV4qS+GAxYgY/XJsGmpTVh/ByIUHeV8/8eHTktR1pc/0dQX2KA4eVk8PSLK'
    b'FHC9ZHMB/fj+s+LkQUUvdZp5INpFZwzSOBLM6CU9QgcDloQuSqZMIs3ntebm6oBlnTTr06TNZEA4nr/NYIW5kqHtrh7lG2VCBK4X'
    b'rL2dQlTQxC25VwmjL8F0L3f32PZOJDZm0lT56Mt8ZByvxss7edLGVCYU/uyy92nCoO7Jokd0/SBzEsV5bS/NdsD5bUbWiI8agZIJ'
    b'W01S4W6qkN8yqX1YuyxjYPebkKK8ukxlrA/WuUHbPZfFwRqL/Yz1011muSikgjZ5HIWsmfYj4Xheq57r9ZtQqttMcBclK+9SJgdv'
    b'BTxYw53JGuBhBUmGuH09y+jQ72Rp352mvB7HQKxUNGxBtcCVUdfwfR+LDgdvugdqSX5flf/6nSgWLHO1o71Dw4fvReAkdV0UllLD'
    b'BRT60HRUrZr90mWbIITrjP/59fjjU3L+4GHx9DE5P3k4/tuR0+ji1mtYguNmJ073wIQNi3z84ogUR/8e3/urJvV5GyK2yZm0KFBv'
    b'tSbkyaC8t4WWpZLWGCRKBrnggWKmvjhea47Mxad/Gn97lxRP7hanXxoJMGXgLvQ22hRdg3JhFGRNXTVhdSCjBtlA5EwEa+8NILGq'
    b'zJJDii8+Gj8FLZVIDRbbqh3WdaQJjYc84jOUxP6rbIqkTWhKEPhtzPUUyoVnk07q+vT4/JO7aPCzb+4U30IZ/+/R2X8eGq1lqja3'
    b'U5qFpY+K+8fnf35C1EkoZo+Lk9PSSjKcjD304iBLwxycs52lexw6kq2jpaXxFYpsPEWbHWi2UdIlIRM0ivkm7m7VfIfKKzW1Zla6'
    b'4Pp0ukjGxkhQODZlRkc6qYF7w3Ii7sFHOHIbd6WP5kXOvPAF1tiHeGnD88fHZy+Ois/ukLPnx8XRU4swjqCmSErbacryX31XfP4I'
    b'Ou2d4u4TPFw8eVY8/9o63KGoI3cuCKM4Si7J2bPnd4o//I4Uv/+XDIiT78DBZy++Q48Xn740t8VJkwvZUIxOH31c3Ht2fu+U1JLe'
    b'ok9zAWFeBZKKIEgyIMMLAD+MvzyxDkCTD3kZR7DQizjoNwRQSMMZ6zW9Q9aheSxWjW5m53BmiY4SwBOy3jXQ2Lwq1BrS4aLmoPDf'
    b'TSp6kCD77nJDfYwSV+6gdtyPWdIVvebKZGnupXuATPYItAQXCTflmS1dpRsEwGdt3+/EFBrVQPZrbBVdpmkNYzhR61kHUcddwHt8'
    b'6OguxusBxHEdZkz2sIbjmC7mD3KOjLzW4WFddtk+AltouQJ1jDhLSvelFQ++XoHvlhGM2TquQjxWDVwIAsnDI1NbakOflVAMQATd'
    b'RhyuHBAEywpyTa3XHGA42DBYAvlyA3pcO6ac/xyiyKchoCZlGTwSVuihFjIAsG/hBOJOdHToEhaa3U7DIUKyt9NclrF3YpxcbgGN'
    b'WzdtJ02Fje8nWgdUM9rHUqXooLC/ClM1OlWBirL5arGhGIGAAIz7Tbkj0kGjFAAQXBpDrehqEKcXfipPr+2BpSG+oiRhmVoi6+TV'
    b'zpJVsmzE1KnpTrNrvuFBFJWSrzSU2LOQHAzGv06h1u/SOK/wVd0FXAwhuD4EskCSrQX+tWvXQGbHAXluQ1okXc1gxg3g69sS0FbO'
    b'npgJ677EobMGpl3Ia7Y/iKN2JALcHo3MkFk7yRIVx+WQbLDyaGSOt0r1rJhVwzsMcd03oGFCNmtGxs5q/Jk1aUBecQ5B3tA2MNdM'
    b'VC3duuU4PQPKk8VFsnDBkFDbnjMl1O6DgR4tHxhxwFOusRh6zUyff/+i+PYZOX8Mc9gxetKSE8k2VlZwNC3+8tH4qwe4Dz3nqPjm'
    b'pT6u173JDacqWNpy9YqlpfPI9K7ZKwO8mjJmDOLVc0FrImon878cbfxaaVq3gkDNKbNqFylzZKXuVmQY2GNXpfiCDqHRaEHOLdZD'
    b'TvmUowHpewjYZowwr4DfFKMdNgz0pLE0Y8KZhrXrEteuO9XSKvSvJdeWaL1EboZoNHIcS0P78QacCkLYY44u5qj0u7KraAGhu0wg'
    b'cRnd9s24YDOH6kMzwX8ZiZ47cdarINg6uXTMm2VQgDw+LkkhZfs3lrSwq7EACG8LZt2+SspGSerPWmCXckP1V8sqa8EyCG4tAKPL'
    b'HaiCQMNuAIXttM+aanSA0ACGK9gkbLgmHVa13Lf8q1ffnPIWdv2gPm1XkndcCxSsrXgTmE9CvvqN+BRIB1B/oCAb2wDMcuW6EKw/'
    b'EABA9Ke3rppPS0vTYYRSB5X4tlRyT7Ujbxvw7k65ae4um6D/5k8U0oSRGeTQ+69LDq+vLC8ve1fkvyUHk/WasnavXnsrAK61iyt7'
    b'666smvevvNrXD1KAvcuzmqXpjFWvlHDU9EvvoGqdsgZmDGKFi+tJ1JcvuhuIdNyy5QIKnXGHYAM3ZLGgtUt0OdVOrpesSzD7kuTW'
    b'qHOQ4N1q/pW2Eo4CUryxC9RYfRkgF9dpQ7PacRr4dCZFlAwkRL2c1gwKV66QD3oMI6eTc1QWzJJF+9AS8eMOIwKGHZlkREBHBMyQ'
    b'5t0eESlBS0YZIxQyAZ/oJeT1Nc+fMTaAo4zIp5TykV8uIQgA2VhGfpNDuELYhER6EtUmtIM7fUZ5jhCB0C6NEskWxxDI7cnHIDL5'
    b'XHOx9gfKNSutwwYGhP0iuQNCb8iR9h2ahQFDHnCgjhTMhg9VFlAxdMSUQ0BNDMRl3ScuHvF0QPxI+bRlqTNRoecLX5fOEv7VGfVo'
    b'AlvzOWmAMVcEyodJWxqxqpIaJkFm1H/IaFWZ2dKpcVgHn3oC8XVKVhBtNMJlBdxuTW7WEex+ZI0/+G2Ci40Bb9S2NR+RDav6CfrM'
    b'h5VT/KYwpUfoHo2UVH4brFFyq2ohA9PI6jHribr+yOZKE5VM8UvJ1X4TkixL48sqVz7GWPfNVax2LeQuwFhSERGYitOkyzHlMXs1'
    b'5m2RSHCS7iUIp3RLLmkSzM+Y6BJeMTcAVv644oxPH+Brz+fPi6d3iA2Ii5M7Uojxk4fje4/IDd6uYPX54yfF0Wnx+SPfqbTUrQSy'
    b'E+xoBaK0xWF9hDJ1Vf0prTId86AXSJ/AdKPrAHpEZj4CSMBlN+QPgc7iYpkDF6TA4eUX6t9EG7PqjoJftcpTQUu1aaJo3b8QCi8u'
    b'1oc5LM1QYXk1znlWQMyeEOahQ3NH+T6UQjRkynTyIwBfRerJrxJXa1sdTuChSX9ZZeoCG1Zxa4qd4WP9aDV9TCX0RYfxXh3P08eh'
    b'oUUf1sjnksKg3pvNvZrC51duSxmrfLwKfdXlyt+w5v/iXpLoRoYPhLekju9tQ+7vwhX1LnBpSOGQ8n8/9iyt4PFf5P1tuHjeS8to'
    b'tOKtIbqcznQ/VVK7pV6VWjdz9ct+qVgGYCYLua2dXvI5DA76S7Cm/upchLiW4/bi4oIau0sT1Mgg+WrfYW6Ck7P+v4hX0qJxwPNt'
    b'AedWMTca7V4Uh+gA9ZWatxc+8X1Djj6rm456G3AaDqahs3V4SZTHKQ1n5lMHlIWyg8/nQx/yOnEropoah56rfob9H1BLAwQUAAAA'
    b'CAAAACFcAOJRnNsgAAAAVwAADQAAAHByb2R1Y3Rpb24uanONfG2THEVy8PeLuP9QNHHeGU3vbL/Nm3ZnFYDhTnHoIBDxhO2NCaKn'
    b'u2anTz3TQ3fPagesCPkQhM5AcJzRIe6RZBHmfGDzYQ0C5DD+Yv+T+7gz+x+cmVXdXd0zK7g4NN1VlVlZWfle1btzga1+8+Xq23v0'
    b'c//R2T88Yqt3760+Pmni79nHd9nq4b2z399e3b/Lzj68B21sdfve6ta95Z/fwxHL39xd/uuXq7ufrT7+HVv++cHq2xO2uvXw7K37'
    b'Z3fuLd/9rMku7Pz0J7VanfX32Zs//Qlj2jzhLEnjwEu13Z/+BJu8aJqkbDZ2E56wPjvQTh/fPrt7hy3f/fezB3c1nWmrb79YPbyF'
    b'T8u3fnt68g/U9t3nQDg9ffL49NHN069uwiK0wW6B0p/HbhpEU0TaMgydtVvZPy38p9sy1OHJjHP/pRlCEB2mziwYqTOzNCx0p5LO'
    b'1R8+BN4QWd/eXv7zb0uTj7ibzmP+S74Qg59145iHr73KJzMeU9drJoJecY9fuzz9Nfdw3tdejnmSQN96z1WkDpufW3ghf+3VYMI3'
    b'zfeiO+ShmHF5crL8Z9jQu58vPyDmrb65t3zvZr7ld+4sH/5pQ/s772fjVaE4PblVmm8S+Tz8lTshXrzJ/PQi006/Olk9vINC8eUj'
    b'QBCPoG354N7y/c/OPvhy+fD26h8/O/vHx9AzCWfQdeXFlzV2o7QDYZAWOGN36kcTxPHu5yh2D26BHAJ0skhSPoGt9XDOr2+dvfMN'
    b'tqa426OA+9C6evzN2ScflbEHk1mBe8LdKYw7++C3p989PD35PRLF/YAaV599uLrziWhMY87XVxYGU+7GOBSE/e6dsz++d/rdTTEb'
    b'zrezw152YzcMechmcSS3kF3jfJYwfsTjBZtPg5TB+lg65jCJe8QB5yFwNfTxF0ZjRwL0Mj92r2PbDCWvifhH86nAiF1XXG8M5ICO'
    b'kYLl+iTmhcXWjvWF/gap4EHbaRw3FheabUO3es728YWm5XSwwTG237jQ7Jlii3MkUTBNkWFeFMV+gijEU3PizmozfJfz1JrN5qxO'
    b'zdP+/rSZRi8Ex9yvmfV689eApabpWv7ItHppmpHriW0RjYwNwRZcPNCeNg3Ltm0AfdoYmi2LnswutDn4ZPdaRtvRBnoGdhREIU8R'
    b'0G7ZptPFQZZpcrtNww2rbY/wqWd0zWFPAQR54iHBmY7d6tA0ntWzh4ShbTsOTdjhPcf1FLiUuwRmWTCCBpuONRTTwbQ9xyIwZ+h5'
    b'rgLmu/E1Wl4blmLSYMN0LaLXtLI2x2w57RKVweFUzOcYHbfjEnG202sJvoxa3bZB8/W4zQFQwN2QrM6FZhaFi5rYRp2NgjAk3Ymu'
    b'cZ1dD/x03DfrxU7EHKzKlG3tIdQhQaNI9LWthniSmOqNLY2QYQ/+4rtAiy3iqWjbFjNBDz1Ax87+liT0RoXe60HMM3q9KIxiXZKp'
    b'82PQnL6mnUcvqumPIHgaTblKLE3yJFrZVoOmbmydT/UwOhaKp1/XfX2sg73iceCGCq1C+A/SaKYngc91PvV17h/yAagCqcRBBjTQ'
    b'2d/0jxvX9b/tLxq+/nf9Nxrj3cqSaVsPDnDOvxvoB3+T//4t/R7T70DH2XCSeiODZxloeaj4fUOieANABZGbYbNpq7DEAoDN1lY/'
    b'h13pfMiBXzgMeRafz6+ZCzqe8k08isFM9mtuqoM+z5K+ZZDReyaO3UVzFEeT2pshnx6m44vUf0OvvaYH9f7+m8VqxBRuP7hwxU3H'
    b'zZcvX7B2aPBuMUby+wDmWTRiMdCLkppb19/I3hMwc259kEPdqOeP4BxeRdMOzGQgRbDihA15ep1zYfPT6xF0huNoTsuUJjgaUae0'
    b'ttxnXhB789CNWSK8S7PMJbePzKgd1/WheIJ5ChrEGC+OkqQ/AwZISUyO9WQx6JdM+q5cLjqKC8lxI1ns3qjgCaO+2wymPj9+aVRz'
    b'mzH35x6v1Wb668BcmqQ2q++Jh9frl2YXX69XSRkHPwLF/jkoVAUY6lI+DoxB/mgP6g0hp+5BGA30ofx3HAx0F/8thpplqGLXyQqR'
    b'nMMeN1st2utmF8YfkNBWWlU0erMr53fzVqs0z7k2JEylEUnGrg/G6emh4bV8S1u3It6x7il7J3x+lUVbeyg2IWfeMRm6YzRm3oKe'
    b'F/gc9zWz2S4sOU37ROvsQZgTzTMy02M9XehpkIZc2mo3BK/V15LUjdNzyQZlLhOuM2BqX8D2+xq8aJfS44ZzMT3edtZXdci80AVZ'
    b'1sLptjudRinF/dr+3gyUkfl97YpYLBPrZC/mr7V00eiAL2C/AJs+9cteK3cE0cz1ghT41Gx3S15jZ/9HcNRqtgqOZjgBMgX1ZwSW'
    b'EhhBpQSFXbASbxzF2EiMgPZ96EfeNrb2dnDI/t7OYXVnMisZg9M72NpLjlTmTESwqEGoxK8/G8HkBjNYt2cxu2cAsRA/9bVgcqgx'
    b'F2zqdojZRF9b/tN/QNYlE4TVrf+AkBdShGaeMdx7uHz3/0MKCIkh5Id3V3++ufzT92z1L9+vHrx9dufu6dcP2fLD3zGZ14m0IhtO'
    b'2CBbzDPNW2z1X58vv3qIY/7waPkp9CgJHoNM5fQxZJn3bq3+8y6lnV8/Wr719vLd25hvwpb7fJTs7wG7wS2wwKdlj90w0pDV223j'
    b'Z8To7Q4+SM9uWfgy5sHhOIU3B94AA/+5O08SSAmeDedgZlP/r/lRQILV12zcvx0xyf6eSAd+Hrt+wKdpNmkMasG3D6EVsCXgdxn+'
    b's00CAJrs9noQsiEe6otGo4TD7GBEtPLAju32+GhtoFkZ1h5xnw+JrjI9+3v44IZV+kYhBELbh2F0fSN9ZgcCUE9OUihAx/pBSowO'
    b'hLPDKqRBpJVJgQbarq08xt3a42EYzBKhUE6rK7TJgpCYxdhioZhCC6QDmVLN47D2dGlBdTRYmfcFh3sV1AFQ0gB2GAc+pV4inma0'
    b'TwwzE3KxQZZy66g3kxmmXjjaDxJv7MaHWL4gKUikyx1FcQ0sOYjXtm3sHu/1O134afStbl2oYXM2T8a13IFsg5swKDQy6WlAuYnT'
    b'BmbrzXZL3yqYDfnDVu7osnkWfcCwu9jrm/gD8zib5gFawJLiPJ2uRU8/dh5hQIgrfcBjGrppdXV0dPSbPTsdHZIderYNs3i2Hd00'
    b'O/TcMnrFs43jDXpud538uWMDrNESz21bPmd7V10XUaXnO16oWF3T2+qKLJOkA9SzkA+0AnVYaC5s7Adxms1OXVdHPe37o84IskhL'
    b'3yrMqpCk7QSCuFl5x1hN2mOM4A4ICUYm4sHOHlrZQyd76A0G4Cw3+3YRlyms+TFu3S7c+tM9z8diUu7pILumPLuS8JhNNE9b9d0b'
    b'uSK9Oo45Z7EbJBCCTqL5NKXKhAsxbFbMwBIGdM4C7vGtBHy0x4MjHAWLOeKLKG6ubS3mSg5w1NStbk/vtUEIdA2TZA3CV+izDQO0'
    b'BrrNHvxr2NX+VtZvWabec/Re1quqjuDlMe1Dq2Xr7Y4FLC56FtRj9vRWb1CvUodRCUza1ru63dY1qhcU6KtL6aHK6A4sCQhrdfV1'
    b'iMJmtAwbbEa720aTYVqbTYZp6y2TTEa7i0+oyi2za3WHKKL2JkIkrNMDrrX1lk1q15XPCN/pDkdeD+EtKeJiNM5g4WhYhXjG0T2X'
    b't/2RGF0vDOtLM46Bd5yCHZ0AyxNpQpOZrHm9PudzFBhojqHPnYKcsGDighmdcBdLnRN0Sf48VspfmyWkbfcEI3TkaNvRNSy/SBHA'
    b'zrZ1bieIFPABNsV09LaxYUPWOde2W8gt0+giM+Cl3aIX5EbX5+6oA0ag6dQV16VGWonnTjFek/kxkQAW0OgRtrbApryIHRKj5A45'
    b'Xd/iVHhqc9/mbY0SiS2K+ZQ9eDXgbAj+DRVsiiW/EVbeSB8n0ZGsHEKeCXsT0fbkbs3DConPz9FI8BXIb2RcB9Slh5RlbJNqSfKE'
    b'DqENa9BbuiYqcEp/x9zYv66YQv2sFkCU1Y8qAzZQ4YDSLnTHRq4XhFS60Tqo/Rv2lyAccF9Orwv/6bA4XFmJdAe9WVu3SZHbHb3b'
    b'ehLGys6HkNrD1gsedGBHe7pNNqtt6p1uhYctsBKO7qDt0lsGSkJBSSZZUiJpbFt3Ouhm4bljlJ4h6JIvVrv8AqNQnjzHNTlHHVak'
    b'VvAPzK4DjhsIwK3eaK5K2wRK1ilZzzeo3WnrvTXrCTks0oFpXcVrqYK8Jnwkb3IDWnrXqfANLP2P5hvKDDkOZAm8dJzyiyMsqme4'
    b'rRFZxNZ5Wu25RxBfoF7nuC3dAtNjEDYw+kCKI59bKDfyGWVI2A7ecf0R2G1ngyrnxz2guSkED6jDLvPmqXvdXaCSxzyEVUFO60K6'
    b'EgaQfLPEi/l1GjnmWApjb0BimmxWactGYQRlsdBcAhdaZT8LHSYJTE/+/3y/ZbfAbXU66LXam50WbEynLZxWT3myesKEOr2W6yGz'
    b'jda5fpq02W5t8se2RXtq6WCZ7R/Wd1BDC/5DAScnkAuTUADss3pW1m/k7kP0Qg+aGNGb+5ZywIz7cdw/GOxS1IdMmvaN3SmE6Q78'
    b'NBp5OOf2pzvQdsHKa4ymsUvQgt6Dbq8xvQCOFsg1G91mq1Ri7NhFk6wy5gHa+SYJZSSXWpoLfXpnOOImbkG7VRXG6k50waQgv8GQ'
    b'W2DWLQf+6xgbLPWxftywcz6jJa7a/HOpjDksSNEtC90imEzSJ6Mrnyl2sfgIg3B7gw694HocC6TjaDbjsS7UhVCzoyAJhhAmp2MI'
    b'sg/H5AwjjGDiYNJU9xIiWwiADw4wGcFVk5k1YVGll46ZvRit7GWgM/DB1xAWlA1CwB4KvmmXn1vZs5U9b0h4UM4lki6FxPh/s5Bc'
    b'EVkQqVhOFA9g1XD+/FdEb5bj2OKUqOd6FkR9hX1TsdgZFkNCGzk2xGL6lufQ0VS31Ru5PKOBYMTJXM+mw7Oh53ERLTrVmYBZ4A6R'
    b'WcQA8BilF5Av+QLD5AslrmbLw8QV416YG9ZirhmlAPQt2DO7uwFom1S24z5EfY1a8LNW/UJHX/Rtp0GqQ6WAWrADzd3dqruiaB8C'
    b'hOBndr/fNy7hyZ/XGfraRZgektduB6W5yIpeiKNpuk0VfW+MxYTUvcYTxmWpPgXxYjBCRF9+dB0Ii7k7eUJGJHllAxHgRaSXBysK'
    b'tg5jcwe0AbJ6em6hZtgiZsdnCCHp2cGAwxFjbAyNu/K5RamJjAks04awgE4Nu2572EW+rscdEF1BqNQlTBAI22B0sxm64rllwEYC'
    b'IUI/u67nepVsQewH8aLPDg4M3aDqRFvfBkuOG96DFkEgmFjsQreJdYsfshuIU9uHpjR2pwlIw6Sv0SOGvbVtYMK21XPquWXB8bjg'
    b'Du+iEQFHrDZzc0S2BWkX1uW8OCUrfZvAckwWHAx0O2gJtFJlFLnrOr2O31b0LgO2IWKwMB6BLXEoW5T3X0iPej1vZGyAajs9EZvD'
    b'dF08ywcotT4qjoH9ru9vAMb8tI15IIQtGONCECCKrwxrru98KoA9w+9uNNra3k5ydLifn+Fnxy80Qhzwy74bynURUXiGrS/dWaAL'
    b'EzgK9ZfqCTrz0mMYNp3jwbQL0dCROOsLE65jJrPAzCVvSIMJhDxi+G6GiO4SQeO2CQMizE37zABkIY/pNgM8T0FK3PA5nFE0BEky'
    b'58p7zL3oiMegvvlcI3ceptlrMVkUiQs3B2D7D9ABePM4iZAoEHJmDASu2M8XNQ4SCO4WOAA6IQMLxPUHfCPSn8czQUnFxA2mYsVG'
    b'PmXMIa0GN+C/4tJBKCwz8cbcn4dqEzg2TKafCd14onJIbMghx6UkPAQbhcTuC/Y3AXO8uCqba1l/XYGczelWSdalsyM3nHNxxQvR'
    b'FkBNPKN4DiwfJ67SuN38lkx+hJSAAM2K+ysTuQl+5M2xONAEnM+HVCd4dnHZr2mzOPLnBLqNle5cEIMRqz0loP/+7+VyfDcFhqZN'
    b'sLf+oi5ldVeZqDwCpgXTMedaaUgAeXX8i1evvAjdW3t+cKQYH6wm46lDqTFJ3UOuMUS9TTva1wI/5JvHbUPcLlHs7yUzd1rKN2bi'
    b'JEs9e2H/8x175ec2e+UXoIkwfn9vbO2fntxcvZWd0bDl/e9X9x/v7UDH3g4hLk9MQufCHiWbaErnSXYWJN/29wJAFEj6aF350H1h'
    b'cjJaxHQJaFeoxnYgltvTKM24Ipuqs+wQXIaE/t1i+SlsZkQaa7tAjEzKp1aSFadff7N6iLcJPz/9+paG6ORdQ7qsVJu6E1DtgMR3'
    b'q7o8PsMaaoAnb5IBWw0EQL9Aq92q5xYP2yr0VqkE/UlhwbjQ4TxN8drDYgbLFy+aMnIGvsiNFwWzJKjcAFrmOPB9Pu0Led3/yx++'
    b'lTQxEIXlB5/QTc4HH+7tCOznTJnhB0OLJxwuhMf+/urTk9V/3mWr7z7H0zvc2gwHsVblO91K3F+enKzeeZ/tCc0vGIi9wDL1ZiVx'
    b'nbaeGB5RqzANyGvsEQed4ul/P97bEWNyXm9tEa/FXHjahTT9wPIg/ufqAh/dhmWdffJRsbLNEre154qwLl8xOFAwgBIzvHjRhMvD'
    b'4KomwWbwMNPusb1/9vb74gYkW/7b58v3H7PV3durx5+CltpVxeKvb9SqMn5YFDik0iLhff8vNz/6QUksKrRrii40MDMn6tFrmUZp'
    b'hfdzCqXq4hkC+KtsWDHTfilCgfE0sLJy9zDmZOr3Syt/olKBieZxbkCJitVb91e/OcHD6JyuYT4HhQT7Buy9wtcMUlzlzbdmDVgE'
    b'ESXoTXtD12Nh8aNIq6yQevLVCTuZM2sCsoUnyjkzS910P3bNSJKEbuKTvBlUkhjXT4Qwiohv+fUtBusEA3l68nshiBXujl1wfmiy'
    b'thqlK8aK9cQ7VFsqDxUjWWVfruhkVElUhxUG4dXYwuxmfDoqR/yQ5FcuMZhWm1m2tsk2FtdATGYZY9NyVFuLl00pjtjJBmZygrNk'
    b'lODhNYa9ks/rdh8tkpDzJwirDP0Uo7D65t7pd98zKbCgGMtP7xcWIetun57ce5IpkHgLWyAbMnJlOIPRmXZQ8SkDrd50ff/5I9C6'
    b'FwGMQ7BT07ww8K5pOhN397O4+xKE+fMELxtfpLZaniCUUYM7eTLaAHUWuvhmeLLXT8ZAQzLoFMLpytWixD2i4P1X88kQ4MII0p+r'
    b'wBMIFDCivJzySU2LD+0m7n1TODLlUhkGkyW/FUy9cO7zpEaI6/W1KJzas7s4kGyl3hgC4p0LbPnpvdV/fckwgBS3XpYf3GJnd2+t'
    b'HnzJVrcer96+i99XCB9K918gcPnjF2d3HqL9YqsHt+WXFOUbPnL3YOIy64jogXrDGoc1SfFg8NWUrgOWiK+O3cB0MAOHPBeHCqun'
    b'eJEp53RpxjJDn9rMUYSvV4JztsZfHJV30oaz0qYm52yqnq1ZTLNb3pzVw5urB39avfMePH0IqgYpMF1FunNv+bt77OyTu6df/bfC'
    b'e8bmM+A0fzWYIMr85l72kCct6zyk6mMAFnxR5SbxJocUtqueadpugfw6hO3R9Q2oZ7D+MZ466QIqT7/LeVYazfC7kbjItXBikUI/'
    b'1RcpYh2sCndjHIe1AurMtayabFdnIJ0ssCsTZmWEcv6+q6Tqu0Wqvquk6rvVVH23kqrnVYhKvr5bydc35sPl1Hy3lJrvVhP53Q3p'
    b'OFZGwJbVzuE4F+nvcSqET2W7yFTrWfa7MYd9CqGa8XxavMyCGXmrirpIm0CChct5CqsoAAQ/BE/bqyDD9gxV0Zm1ZEhFJabQu7wc'
    b'82wEQaM7pVU1Rau6AkmHct2zWiUp7v8KApuBnzRHUfw8pHi1WuDrIiMjsIPMsMihM9jlg2BQH4h61JswGuzBPB1frAykRhx5QzHs'
    b'eB1sHOGJGS5nDhLn8xFmLeKwjYQF5A+FBPQgXOCC6Fscyjfo2osvvuvBO8o+G0bpuHr5GqFxtYJ8U1kt9fNjdzILRc1HjG2OQLVr'
    b's/7+TBBd11ml46msZ9AU95pqcg+KlWWzAdpshiZMCMauliMjSESXj8it8Kyuur+8KqV8yEYx3zW+wJ2RtuiVn9uvXX3+V1dfeqUp'
    b'BwqSL+Nd7toIR46aBAIyBr/KFBDqKm6LuDrAz7DyD8sOsn0UfYo4i5bzUMkoGpHRh1sQ32I2+xV+qwhxi9aoZZ+C5TNkIOocsu1c'
    b'iikaH4jvEz+iosvJF6t374sZik/ZaA4xNsNOb/WGhNPWuK4qwnGmCTD31sGmGHmwpT9hNw4AxeBSk743g+k1rXRxnsx1HrNwFH2y'
    b'QFLR/+qvMotduKONdg4U6iqWYKpfoVFdJgtRmnllLJuS3vIKXOYLxO8exPSXmKibAU+lD6e+c8Bz35KNlaRvHE1OpBgrfAUwKLNs'
    b'qreoXo0U8QgfodkANmF8Uts8ixyaBV3lWAsjpyjlaxEcDhtUPpEDQUoEKwnlXiU6upR9gyoTVywRaqKEov3vx8i/wj/CppZcKigm'
    b'cTqr+nxya/kv7yGIpikmHSkt1XPRaUiq6mytN+8rDmZ/yflM3BAUZTxws9mdQQ8CuWvMTYuPHpF0Hb+VnLKxG47w+kN2autKHueH'
    b'f9kdS3caTMQHv9FIjgHGPpO1JrU3k/mQPujEtBB8QuGecIU5OEnS0PWuEWtxnbRx7JwBorsU52IRCmh47urVV/EcKiCiEJE2B7sI'
    b'9hFvX8I+FBQHsAB36q1BKTTK4CATcxWcCAIFRGpwFjBfGKVoJZoV/RX/y9X9x6AkcF+rckFBKCPkG2rlvHSa8EwYquYz5TPM8HJb'
    b'hw1ZJTZfNDY2Kc9FY5obByQpQKGFEC0GeSuJq2CUMrAu0IBCPpOCJg7BrNc0qhNk4GDEcQgoneAKjYdoD1TmPJC10D/7PBwrpBCA'
    b'KUwlUvb7Qsvuf4+F2Yd3Vn++iVSXotJCC+UxHgwQlokgH2FJ7vSbL/FbbJmAi6RcQ3xYrvvjI/xQHpkhEWRBatlzUa0PXBcRW6bf'
    b'S9dTyqJQkAeGYelQpKBk6/wC9dufZgVqlQdbuJCCP0+ALwrc4tMQ/HxElLoRx48CLFXGNxdF8spDVizOZG7PwK2UOUq/iP83Fj4U'
    b'4KfUHd7oPWUGkWdNhTNVkwIIHCoxf3lTibJBke3Se3F+Wxor0itlsGio+LmEv75eXeCvF2IALxWjL9MpkMintUZeasC25rQOJsi/'
    b'it+B1WxdM7T6upgSQvzAqYRKHk5f/mt0aQJZ4KsKn0cXsjhfz/2vLNCr6DJ6Rm4QInb8JY2ZgZERRFE1fyPjRIl9oOnn43vhmcsv'
    b'Er6Xn7l6VeD7y82PKu5cVsVJQAT8pWbeVg42uJvQn7AoQEAM5ZyUEcCkSvj3/y5fvfzSr5qyOp8c5AwbNCWqTYxTzgMK5k2oSqLO'
    b'fImV91TMj9ogMy+FF3VauhT+zdyURJbYifExaA9alMt+LaeekGmbpbkgfkCVxYJa+lsdByqxg0ZNsgG2SkZJBVvqMlAScifPK1af'
    b'fUj7Wb5gcY5iZccXVUryDrmk8no2xv1VVyjk4UiRmNi9TuF9KUEpkoRSrR2zhCOIQajQgSIkdgzi4BcCyA147agOZMptPMr/foNV'
    b'r8Pzi1hn43LvtWvR9i9fWZdsxWzMOYQyQKgsp4gzP1xMnNNcB3GEeLQUkgj4aJhgadin6wkCVZa4VmiuQoaQ1vcZ3e+aBFP8TibD'
    b'VcdbF4fjvNc9LvXmePB2hbxGr1SSyrPkfxQjp46OQo509uvyhknDvc5oMPUbZsku0oB2FtXGbFIsxFiNWns7n1R8yt74df2CVXwR'
    b'mw1fEPNhwfvElEvMMrZrR9v4adwFs7NTwz56g000zTVwb+LTH/3ISARlEDbtCtCmUo4eVoGWKwDwxnFDA91aKH8IpFGDdvya94qG'
    b'CMdNUyspQekrebRMhSSXTmIGW/VKKOdrutiU4u+LnBOdAf+pMFN2alJMB+WbJJnwCkbjnhF0xeNpIqY4u3N3+cUjppyqUR52+vX3'
    b'bNNR6ulXJ9AFPfLPKi1/90X2BeuunIaCXizxYr23hoc8fDJLFxiiyiggk5LqeBG3lkDUgTEH4+rx58ZB6EMki4qwpqcVo4OA6o0c'
    b'L8ar5vJSDvA/OFKLGDC4FLKLk0eyqhprgMPMfSV+tJm5XzowRw9cRlR1RnFzkzva4InOd0IScxZolOML8DXr9uwJa6cTTrxHDsYM'
    b'jHj6hKFDum4uCD0fHwSqCg/WQyw1stoQVIF/w4KsUFp0cBvS+gK9JLoaxTXPcV11xQ+iW1SOY2BVVUJlKUJrCDdc3hh0xKVpNPaX'
    b'd37PJPIMRm7soEI27Z87w32tAYd0uQxdVEhzS4rDcjuwuXJVLE4GI3kYLnEIOmRnHkOU3kHq5NqyZlohrQn/atS73xDbwSR8hs+b'
    b'CfHGUZTwlwWCahktxe+OxVEGJoPgvZUzkJ8xh2oLNkxowkRGyeIdxtF8lpeiBaKBtGkAIDGDF9gWjyVgBMphCVP570MlVEOWIw7E'
    b'cYkc12gAYdgs5yoDQhQAUOtVyzxsFZgxbK1Ew4k40ylAX4457n1NPdHQcYL81AoToUYjO8IQJ0sNJWRFlGLLlLMkOhQCk+9fzEnJ'
    b'ThlkA73QTHg1NAgvKph0Nr1I8ypR4EVxtHBD8THq3NXzKUGEHJwZ6Pk0GQejPIhUUJW9Ffj9dj2HmkXlAyaSoroiQ8AdUfdQCoOS'
    b'Y1U5xRMf+hN05UPEp3LJVGuL+32RHonC4yXWBUGz1bpbdkRHccTmg73s2xZZHDY2UlWpxVZ0uMRZrMeUON1XksM8djT1SoV1h1ki'
    b'O1AaN5Iyn44gzkvG3K9UxCUxeQBqqLd9t4GoGK+uYxGwOY2u14BNF8rXejdPVzqOVrckr9xnSGprpBW3u59whplBJ8Fkjjfq/SvJ'
    b'E054qxeRN1fJ5R9o5EAiBtIFZuDz+ppZ6Vr0GqMgpiBMlVNqiBqyU+zKrYW1c+xcirNCFh63yjMQeFw7mn+zOJyvxGJK7REES140'
    b'FTq5bZaKuVlqq1QCKtG0ompKq7pXpB9CcxXMNGtu8H6Ypqrv2c3nyJCvl6RYseBcQLK/t3lAUxR/1Uin3dksXaKGXLIkBd+zQ+wK'
    b'/7EpF+5yRSw/AlJYmS9+z8DFqlwtHehXyM+3dH3x+Ypz8MJzVC8IrBf7xP0pdcWbF6PiWtPc3XX9W79cUaW8Skt+Cev8HSgdg1WY'
    b'rXTJkLPE9/O+P2DVixk/dMGjdLdDmWDDTRy5wiI6eFF8dPJmcRMD/e+NOo3/P1BLAwQUAAAACAAAACFcSTwCDiYWAACEUAAACgAA'
    b'AHN0eWxlcy5jc3OtPNuO6zhy7wvsPyjHaKA9kXx0l2xjBpvdAMEimEWQfUkwOA+URLW1LUuOJPdlGv73VJGURFK022dmMZe2KapY'
    b'LNa9it51bTtYH3/8g2Xlbd12Tp8f6JHurIJ0z3scdpwTOdFuZ63cyE09bxpsaI2Dmed5hRjsSNXTAkZhjPhbMVpXDQBc+WHghaEY'
    b'O54HPjHxoyAWg1XzDEO0LKOyFEP9ORtqfJsEWZCPE4vqCEMp2ZJsxCd/Jw2MxTGNSyLGXqq2pgOMZjBzAllWHQIsyyxMR8SfOkoX'
    b'rx/bpt1ZX/7655+t/6rpm/UzfP9iW1/+QvqcFBUZB/7SNn1bk9628I3+RHI6gj0PA+36nZXX5Hh69P3Tmx1u/JdXO4lPb2s2q2wb'
    b'QDGMXMuDsa/eJrL+2sBb9pe/tUNr/Z00vfWf//3F/vIzqZ/OjfUf7XCocvj+b6dTTa2//7sYsf5GAZkepjs97Sq+W3amO+uFdI+M'
    b'vHzJjOTPT117borxETviGR+nf2+GA+0rQL1pG9zO5Y9/+MH6yNo3p69+rZqnXdZ2Be0cGIFHWVu8Wx9H0j1Vzc7dW8eqcV6rYjjs'
    b'/NQ9ve3lJTukXQ0kh7+0GR5pXVennlpksDz3wXLt7ikjj1Foh6G99eyNF67toYN9nUgH84FUD2vAyunoiZLBljeAmADJ28buaU3z'
    b'wa6a0xnYm9G4ag5Al2Exh1gfQ3vODw7Jh6ptdkfSVKdzTfDL3nJeafZcDc5ATs6hejrU8N/gcLpKWE1QrQ/+TKy2t/Jz18P3U1vh'
    b'qU7zdkXVk6ymhUBj+g4A+BtNOzikrttXWuxbYKpqeN9twhQgEH2Rgb4NTkHztmNY7/DMYN6ubPNzD2LQVwDZ+mjPA5NFYEMLOLYq'
    b'xOmj7Kz/pTqe2m4gzbAX85y2LHuQn+CER/zLoSoK2nyzPgDTU03e2SrzWzDl4NkH3z4E9skuq6dzR2eWkJ5aH6/AOk7WUfK8e6b0'
    b'hLtEbHecEhUSUeKXVZgHcZLu+ZZfD9WAe9v08PdASYFMKTgR6HrcedPmVr7rb0G5yLyHrJXYnmt7qb3ZxusRUtU0IHKbsiNHwJqz'
    b'LjDxowfaCYQ2J3X+6LnAno7lWz8IugnxXq/Xe75PEDFGYHIeWgUyEAKeHigyzy4OQSJGIpagWfYEuApeHuix3+UU+WT/j3M/VOU7'
    b'cBp8Be5lasXJ6PAKmmr/RE47P2bnskFqwvLP88FwLJxroPFlD3hgz2jpMMhwmK8dOe1BX8IUNoZC7mzcKKLHPVcK1a90xzWZlwBR'
    b'QFVFoMp84I+1gkh1fBppGOBexb7Z5zb7B5wxKOFhh1sjVbMvqxrW3IFCeAfFWtNHb21lHb7S0L5/dNdW1bzQbnjcbEN1oX7o2uaJ'
    b'yzcIKqdu5F7mGZn6MHFdwUcS5yPIIyDSkJeZhhLxgC3LHSxFh/zAiMdpkDISJEiBVFBghEKMcG6erxg+tcAzKMIdRQ30QtmCqfmw'
    b'TqQo8JRcCykr74ubzbV0bh5OkUkRJe6eKTC+Hnvb2nhxr2xkd2hfUDCmgV9IVxEHVBRqvR9P5Il+G7XRbGVUEDtSDigC41a/fJm3'
    b'STKQVfAF9kJ6HW/mF2TRqgENNIqVK4uydIB8H2XbHXeMgf4HeEbe2/SY7c+ipKcKhoY9TUgvQHvrPbOCB1K0r0B6B7UpipO1Cr0s'
    b'o2FYIHAA7IAV6am9qeEYnQLdLE1As7rNn/dcUOJ53/hR6DS0ked+F7kP17au4OJaW4aHn6V5ud0iHkKjSeonjV8Ol81LRV8d1J8V'
    b'CtBVbqVNcYcqQs9l4kbh64BWsP1NAOIRoHgAbl7EFNbBG82CM7Sn3cSXknoJYKYdsJejEB0lRi6Bv7fxEoOeikc1NeoBnxkdXygA'
    b'CbrvMclNUXK3S+iBAXgYadCjLYMeyNBRKWqwQhMsI6KbY1tQ8DKyXjsNpuol8gYTd0imjnMErr3WWIcxk2RM3dSl3lZdcPRcFmAl'
    b'B0cDG6pg5Ymf6KFA00Ogr6e9RShKOEFi18DjZk5HlwvtqQMTQYsfh+6MikggyVFYBW4YR6myfS+CeMMTOK6KbQlxAUJH3u7aWie+'
    b'QXHjuIPqd8d0MB4Pnvvo6Fjcj1dg1iSjtb3pgflq6nAvp+2m8Rz0ERNFPvA5CrjmVlCJaw9XprB/yxiM/Bu7SxQNHKAwlsxGmed7'
    b'VFdTEpu6Fkg9EsM3EUN4pq8VRC6NdmyqZebUUhQY8yPkvR/Jm/iMLtpe9bj3unG6xrdi764saZaqnZgRXUp0YFQO7QmNjw1/cLHT'
    b'0kqqjOl5Wz9RKCVvXRgJ1KDThJ9GuRXatKblMLme/3euwHCKSGdz6iqY9O5kA34hT6j0p7clykZL0yOdaSws3Sf6R96Vi7uaxC2g'
    b'Hi1vKgPP1ZEfPRAF63GQu44OJ7D6SNcXfFxXEVGU+Gm04BFEQqKZGo+QmKYQkwkIIAmZH+5VsHzKRYYxrS9ByrMyLjGiWzEdQF8q'
    b'iLByqthHieD8u4noCxA/9ecjrmx9jIfn4Yu6auA+xK0D8d39IoIFDjwC9w/Od+ir9HMPlceZmx7CWNSSLBK0NyyE7+0NaPjh4OSk'
    b'K5Cd2+IM62dd+9pz9xR8c4gA4alCYSQO6eZcg+e5BX2yV2ADIz+w3Af4SIBJiZW6D+vvsatbA7LquaULn4hFTZj9CVwRMIgXufb/'
    b'7pjB4IiFAi0ZrqZ6rthk1XGJ9tJWuN+2OdEOHWEC7OUUFEI36eifuqrY4/8cQBhGIFSBNc/HpscwGhT0I4TcZbe25m+bOIIBKaBC'
    b'/5CTx0evTCZAP5BukFEaN2rACZ2yharVdbjq8UWy+U6Fv0GGrnrjeU5ZB7vzsQ+EpVUk0zNrgZqcerrrKRgXMkyGcjQagIOFmpVB'
    b'ADF6b8/DrqzeaKFDHw53nZ5ifsCjWkaLS8CwYNcPTn6oamA+lkNiNN+hIRFhCT+ZCBOXvvdgpyLWX/W0AZ3gcCJZGmBkOni3QXlF'
    b'4I/BesoHuA/4OqakgD3Nr6t4yXhg1tQOogfbQ15ZfwrpBiJTisbwgvUxRqC+LOU5rYETlhF6hdlfNsQ/0T1q+rKGkIznzPYSh9y2'
    b'tkbnfuWngR9GumFN/GgyrBGNypAxAZ4+86GF7sKU9Frdw26XURAa+klEzkJvkAikFIiFK3Yh8q1d+4Sut2LudW275crWz/0wjO1V'
    b'kARhFK/3v4JIFvQNYn0Vrzs8ehJvoyIet126dMvd95tA7ktAdFx2UCi5yhP7lRJY4X2BOS87LEJz9J5WWUbcksaxdiJG3ySNtkkW'
    b'MF1EgbtzoeAMKml/vxr2ULnam0TTxcGoitFrF+rYZ2FyjGEyC8IFdszNNJtIYe74FAUKS5NFk9VDx5YWDpzSuR7skRLn7oXqqnY1'
    b'TUaHrnYmv2YqNtzS9UvDFt6A+ZNVVOYUILdCGXhYCO0OQxxLIeHkBWCS6Nae2PqatvrM85toPnKtmlq5sVoxmC2L0XRcB7KULmv3'
    b'5dYbhXR2ktFh8qf6nq4Ia19QpuFvcz5SkIMdaOtzDYoGvvc3VvqlIAMRPOZwEfrxS+l9mRKWKxLRvCTIkl2b35EN+z4G0OGiYyJO'
    b'R2Q7g3nSCNp5pu/2iomC8+6IDAFOqOkTbUBk2lcl5+SZ/WoTWKPev5GSZJHH5Bihy4JmxdWDkYL0BwpWKi22GSlYJCJjP5OTw1Yp'
    b'kIjsAHtD5CrvUWYQ8YtNWIp/qc3H+ICZemv6357DcEYpHeWnm1T8J+6Wt9ApYIjv4dPNSJehyp9764OhChjuPLUaxDJMRdVxH37H'
    b'8f2E5bSc7XI1mA7xiYy3O08iHSUCH77azt9L2C1dHgFCFEIw1euFLwfbi1xmKNREUeijoV8JIya0vMoUkoM0UhU/T36UKGEuwJwI'
    b'emtlBSaU1alfWGbNoWWJJVUYcjBrj8eLpaJnOm8Zt2d98NHdKghDP/L2/OuYSxq/IoOTrgNkfSvQBWuGwflfg7Hxl1BCK5TMP9sH'
    b'V1VMff1YDN/sqw/zBiuwjoMoCCWWuNSn21sQu1J/pywykiS33jnWJ/2lPCQBc7dWTB/Jm+fCMs1dq1TwIZwUA/jWP1pQKIw95uN4'
    b'U4RiYkJFLm5LgGT3uFpdjZCFGlIhS5ZHRNcSAMebFfOsd+3V/P0eI4EaBjVmagKm5AriMYL7zNLJCKiJ6HEF0PMQ4ixrhbeqoGPG'
    b'S7z/vXZi+6mZ0BsOZkZh59Q25ZlFcSKgNgTLwbwGK7g5IVtDBIdTdf5fkdjr+2ipL4uaRK2oLnnkE9Pg3xuJLxdnHTSIglAcD6oz'
    b'7Wp2KlXRwzlGsAWX6fY85O0R4ykR1PgPpjhzGyQYZ96q9GCiOvNjpWSzNdLqzo0XShUfE46sgCKHr2O8R9My5ArIBIUZOKUPw2Fp'
    b'I1ae+fzgzGAhpH9USPjjcPpmayPNt7Wa1/U8P/JzLSeMwW9E712mXCxTLpbxU9+Fo9Ay2iSMwuR37mY8EgFzG9OYkt+JugazLAs3'
    b'Y9FYe6Jop9EOiTSOoqu9r4436X7Ri4HZQIkSzPabjlgu5bhzhUcTWb19CkDSjqlw9mT6OjZEgcNHj0bMx0DeVMlayRMd7IFrn+RW'
    b'oy2mPiOWGmYVLeEIbd2Xw7QPTCpbvrEEswpImMWB6nzl6HxpAq1n4oX2N6EHlgCgFV17UhnP9d3EC7Pi2q4w4kEy/BMS2u4c0o4N'
    b'XkJYhSOI6V/Q63rYAO+6o8VAICyDpZ27lhmIllB/UhICn2dXIkxQAiQlu+KPuRU8LLahe4N6VnFzDZvF2H1y0Jnm86/kQeZY2gRG'
    b'jsVHZ5v7FKR5fz3QjnnMYrrTnWtqzBnIk2AIDnU484IIw6Ekx6p+3xk0euFhty+vttGi4kULng7/7bUFH2XI9rcP67k5ZVFMwDW/'
    b'v7Sk1XNiUbBgbSTMm9ZL/Lc7a8ZCvtZTMLItr6D7Y13s3vYBc/y4LKfg6tEV2KI3VgK+rEZv5dpwyB3d7ymhLTwL10t9JoQ9vEhl'
    b'6t1gAd4G/OjbCi/wo/eZ6+heO3++jKgeL0o88kNM3YwOmFBD8UIxzdtf9qLKVJC00Eh+vpYUFgidpSZ2TaXVO8SCZT2QHEiNRG1o'
    b'CCZjsMqjIqC+ho5ooGbLYJZg53/1vjKFI/74ptg9krOfWjsGyRF1Y6+HvDBoAG1l76s/qY243JalqHeEy3rHIq9oBt4fCVZ0TApt'
    b'Ux1PZ5ZSZJ21codFpNnPMd2vpoiESqQgQINUNOoxzH1nJQamlxZGa+yXEfqQaSWMw0dYS8KZHPk8oJFu97fLerSiv/b39ujPTfpB'
    b'YnvYS+1H9saL1Db9xH9YT835Da3X+q40F5FU9berG8U7G2vN0Q23AWzzN2DthYmdunbs/wakrbGhkAUqop8wZd2KIRAyREJ+9Ta+'
    b'f98lDum6xpXOa4UKCmnWk50YvYRNZ8xg3+FlSZnehOmd+1o1xvVU115zQXbg01pYddcrkrPZtU7C0pwrMMGgzYZ3jN0GqqS6gytx'
    b'nNa5EOmwJ52qdKSthM1jM3nL+qc5Sc9csRXgt4xyhgZ32cjRFP6JRIPB7FhoLi5WD1Z8wpHABqZEKNPlSjTgskaCPu/aus7ILB1u'
    b'FMTE4n1l8bwez3suOkyXPhJvd9cq1yJambPvM2BYV4P7uR9yMwwgjGKjlyItH4ULGzajwXwg8BzkZRgi3Oe5ESQ6UwV4hia8Qe5T'
    b'YSZ8pDxa5/j3uTsuxRL+Yq0rfWphHCfFYrK5ZC77VIEfBb6uOdPU3SZ6fZr3sPtB6EVBIC11qIbRCz5WfT9+bs7H7J4YT2p48F3j'
    b'PQZlqbk2l5ReGV6kladHeQpbTC8aIovSmjkiwoZjY4PEhMKY/5R3bcyJGjv3jYlSgdvcY/Bb+/tZE0GYkDjPInfGWkXxdoOr5Cdk'
    b'GWgjT15D3BxTGyvN6uJK0BIrbb+GBs3vuqeUSE5Lcl/76aJ9VRG6wot87w7zZuqWNm0mm7kyBg96dEq3Qp40HjNAMIrwmPDcUhf8'
    b'XCXn53lFoOf8EjfKtvHlXvCZaqmFA8uKMVO493uvhKTLvM1Y69Xj1WtN9rPpAJ/9MjYAL5kR2xz0pmY58Ten5fnppiLZi3h8fx8j'
    b'q3HaQfqw1ivPcyNjyu6+oEMYjD0vbLXTAb1BQwuZpCS9KNV4FriA0NggvqEfuVFu4Hit/0xb3+DrLNaXEpB+6E7NUMsK7cLb0RYr'
    b'q6ecnHgy6Oqtr5S11WNbkTvHo0EYBmGhUKJ0S4/mxXa2w6KPUiWBdt6exHe8G2TyD1g6WTJUY/yvTlav+bB8zOSuimgAeQzvbkdK'
    b'GCp0YsRVonwyyySbtOL3sGOCTbNy9ivEajy6idPINOVWb/ZEUd/U43EziREu6Hsjsjbm3rVIPSPFE5gFEExbfD4RNP9yH1VisgPX'
    b'7ysFKkvohbo4cZcVLBUVdTemgDSKgiJIVG2derlHL8ourgXwIxg/CZMo0Wpufhyw1gMlNpLjAHhYtu3wT8q66zmOojouTm46DZbW'
    b'xrqEgsZ0SX0Fm89oohrU1L2M867WTK7XZS6buiUFI8NZ4ovYFYHwn44QsZNHsHol7XpgSvCVWXuYuB3v8Cd4UWLNf/wC7QdlMT/e'
    b'u38cL7vDU9JUR748PgU/0tp4Kb9EismLC779p2f6zpqXemuc9FF27RECt/HifixdUmWfUJj/95H1U1toFMaZnjSReWMX9uMLYkvz'
    b'Vact7lZgv+O/4jH/4IRoXIZ9SVfQpwsC821nNuTJQ0QPuTkYU+//yClXEEzCGwiK91QElylqcwgpGitkq+UqfZDetP35crzqAIx6'
    b'72K8te5LPr24Zg+wJqp9LkCh/g6ZuXQrOiR4aUttB5fOQe2CV5sBOGz1Cq8ijjzCuUjXGqcw2lRLA2A3L5W5l8VNQbFL6b5frIMy'
    b'lAxcPW5fXJKUr34ph+bfZEWjiQSbdzH3Tk+aMxKVQbm3+XPrJzhXufuj3eW5kn9YNO3ghq6Xvq7nUS6ieiVfP7mYM86gvfI9N5WO'
    b'952XdNBrkFw/EZKJ/UtVC+2gtJKanMqeSB9e1RyRe0tzjIyA98jnZdk1YU0kDLZvWl2Eqa5BUDU7J7TNxXBhWs5tyOn1sRi2cEJl'
    b'6RirdWpnqbjufTFL0agqXPVC+KK0rS2lSZX8Zrq8bW1E+8qtvPvKpd6kD1UhGSuQt0UJQDujuuZnZRLp20EbK3VsUl+79uCl8r2H'
    b'mXLK/S6tHc3n14Iv2tUhW7klZCKhQc4nK2SsMYh4gy9mrtDqt4NNfDCXUyeLPVcKNEQXKX0TX0nJde0XECJV9jH3fl0z6Gx5TZoC'
    b'7u6PcjpnsafgX8pAz+QIwyUra0nieXKQzk8/TQGaLgZx7NS02YSfMQsmd9Aly/BEdiPUXMVVY8d99zk8FekGObjnJ6QnA/QZcyF3'
    b'ctOU8HRhxG9Ey+40gUvzomZ+4b86xmMXTRtOCiQRnr3JXASSJ3xFj3tm/S3NkDTq+HMzkfqSHH5+qspdowrXMJIE86r/wtlqMus3'
    b'HB3tKrJcqlAIdyUq4l8FGX+wf5hE4Ifphs8cCqk//SX/1o72hNelwDc+kJcKwjtMTCi/GQb//j9QSwECFAAUAAAACAAAACFcAAAA'
    b'AAIAAAAAAAAACQAAAAAAAAAAAAAAgAEAAAAALm5vamVreWxsUEsBAhQAFAAAAAgAAAAhXBdAOhBjGAAA50IAABEAAAAAAAAAAAAA'
    b'AIABKQAAAGFuYWx5c2lzLWNhc2VzLmpzUEsBAhQAFAAAAAgAAAAhXNFZMQhHDgAAlCAAABMAAAAAAAAAAAAAAIABuxgAAGFuYWx5'
    b'c2lzLWV4cGxhaW4uanNQSwECFAAUAAAACAAAACFc4FMUJGcIAABEHgAADAAAAAAAAAAAAAAAgAEzJwAAYW5hbHlzaXMuY3NzUEsB'
    b'AhQAFAAAAAgAAAAhXBleHjMpBgAA3RAAAAsAAAAAAAAAAAAAAIABxC8AAGFuYWx5c2lzLmpzUEsBAhQAFAAAAAgAAAAhXHxxooVJ'
    b'IQAA+24AAAYAAAAAAAAAAAAAAIABFjYAAGFwcC5qc1BLAQIUABQAAAAIAAAAIVy9tgB4mWQAAPhkAAAUAAAAAAAAAAAAAACAAYNX'
    b'AABhc3NldHMvc2VvdWx0ZWNoLnBuZ1BLAQIUABQAAAAIAAAAIVw485/ZlAkAAPAcAAAIAAAAAAAAAAAAAACAAU68AABmbG93LmNz'
    b'c1BLAQIUABQAAAAIAAAAIVxvU5HvaQ4AAEciAAAHAAAAAAAAAAAAAACAAQjGAABmbG93LmpzUEsBAhQAFAAAAAgAAAAhXDJzhrb9'
    b'CwAA4ScAAAoAAAAAAAAAAAAAAIABltQAAGluZGV4Lmh0bWxQSwECFAAUAAAACAAAACFcX4dftJkEAABWCgAADAAAAAAAAAAAAAAA'
    b'gAG74AAAaW5mZXJlbmNlLmpzUEsBAhQAFAAAAAgAAAAhXDZONiD7CwAAoSkAAAgAAAAAAAAAAAAAAIABfuUAAGxpbmUuY3NzUEsB'
    b'AhQAFAAAAAgAAAAhXDG0lkBYBAAA2AoAAAwAAAAAAAAAAAAAAIABn/EAAHBhaXItbWFwLmNzc1BLAQIUABQAAAAIAAAAIVzkkc5s'
    b'hgYAABwTAAALAAAAAAAAAAAAAACAASH2AABwYWlyLW1hcC5qc1BLAQIUABQAAAAIAAAAIVxYfSsLVwsAAG4sAAAQAAAAAAAAAAAA'
    b'AACAAdD8AABwcmVzZW50YXRpb24uY3NzUEsBAhQAFAAAAAgAAAAhXIM6PYxRDAAAayIAAA8AAAAAAAAAAAAAAIABVQgBAHByZXNl'
    b'bnRhdGlvbi5qc1BLAQIUABQAAAAIAAAAIVwA4lGc2yAAAABXAAANAAAAAAAAAAAAAACAAdMUAQBwcm9kdWN0aW9uLmpzUEsBAhQA'
    b'FAAAAAgAAAAhXEk8Ag4mFgAAhFAAAAoAAAAAAAAAAAAAAIAB2TUBAHN0eWxlcy5jc3NQSwUGAAAAABIAEgAUBAAAJ0wBAAAA'
)

if __name__ == "__main__":
    main()
