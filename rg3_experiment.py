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
    b'UEsDBBQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAALm5vamVreWxsAwBQSwMEFAAAAAgAAAAhXFULAnEWFgAADTsAABEAAABhbmFs'
    b'eXNpcy1jYXNlcy5qc51bbW8cx5H+HiD/oT2HeHayoyXplw9HcpYQlNPFQCwL0iXAYbE4DHdnuRvvW2aGknkyAVpaO7RIR5SOlEiZ'
    b'ZCgcZUkGL1mLlEwhdALcT7mPnNn/cFXV3TPds0tZCSCRMz3d1dXVVU+9dDOXs5hTZDd++hPGjPnAY0HoNyqhMfXTn2BTpdMOQuYF'
    b'FbfrMYeF3ichdr8KndpzOXy1Cr7XbboVLzdWenu6aJjlsTmbVerYLXfDeNuYNN52W90pwzam8bkZ4mMRH+fw0TRMePzdfIfaTWz/'
    b'p3f/ecpYLFXqZcsSfNTm25Ww0WmzOb9RzdU9t+r5gc38znX42XRnvabF18CY74XzfpuZ06E72/SY6zfcc9TDMcw8PeRNozgdIhH4'
    b'5RfNvKBXaLndXN0pwtA6CyqdrucYlU7TwB55c3osrBdNq/DbTqOdM00rz6djDL/4RfzMKc52qgswBHkjihWv2QyIql9UKMN3pExf'
    b'S+NlOUFCFoSPnwpBswHCnbCI1jW3Oe8RrSp0pTcaWNU44xxlW4gv+I1iKZpTOM+iJluYqerlPvYWhEhtFjbCpmejFoReOwyGZRx4'
    b'fGil6QaBY4CoK27gneu6fmiwqhsq7yh+oA3C5x+gL02ob0v9XVgXTYs805ucHRvEfCn72gJanarXvOx3ao2ml/Pn2zZruy0v4Voo'
    b'czv0F0CXrzfa1c71wpV/ffc/zl86/6t/v/rB1QKMCUol+FlotLrzoeezTz9lRqPlznkGaBu0B91mI+SPNFuZy9j41LDKU+o0N8Ku'
    b'zWr4H9gI24swI81cqHTmYTFTmiBvJMzavBcM0YbD74lJ9s7Pw+5YDn/ma/CvbS2qYuDzEoOXgFIAM97wXVhka9KIVp7Gy9vxbi/e'
    b'2YSVBAtB6LXcsFGZNE4Pe4MvXmBj6ENLreFVJ434+MVga93g9Dnhlue2gSTpXIDWzZ/A/KvzoKC5sBO6Tfua5RTpKX/NHrfGRJ+m'
    b'154L61lb7lzz/GsN73ous0M1t9VoNmgBbe86+xD03hIqGTg3qiHw/Lwf721ENzejgyPD9muwwN3t6Kv9wZ2DaG85vr0/uH1s2K1m'
    b'd9L48FeXDbvSbk8aFy5dEgsCHjo+y/HZQPSsU2OlQqGgqMTVf7l09aMrpBC2/uU3H1z94KNL9KWcMC5Zxy10cooCzRiDz7/iDDHA'
    b'tnjnKPrzcfxkiRkW1/qglOrSlCTWqLHcW1IMhbob5EiRrUQ0hcALqc0ula0pnYcuNwBnyBqIRtJZdCu48xUnXd6VTgX7WticdE1m'
    b'nROzWoXufFDPCRKS5qK6iaSHgfPR7G/BZAtg+EEuVU1LMxVQ0o+9qnPe992FQs3vtHJyQjtXokWKiUDgTjEj8dmFq0jW4fMRSNKj'
    b'U5SDCvATdiLXhaZCYsOOw4dYWfHVJhxBk4jN+Z15GInaz5+plWjVJqyh0SjNNxwOXdXxEgq0Bdu1CRv62Tj+4sQkkYFp6f38fIU3'
    b'ICGp2ItWIej4YS7n2rMgrNkCH3nOFQ+65AnZLrsNH21tWIK5RNYC9tCONGVQFBrNywJZt6tnSdqW1NAwzyKD9vp6MnKh+lKCLoCX'
    b'29SBXdiq+HYBHInfaXJywdSQtgpbCRyukIVa0w0RfGpOsVb4UW0yUvw0MrzNLvzGBVfnIuo5yc7gYLcLO8MftBEYWV0A7MZBwJDG'
    b'3hAHAmrEzquTjdjtN6D61t9HtoTMlh2dZZuVuvVO2Ck7mVkzHNEUhAnODdTQSWNw58vT7/dO+/cAwL1qA5vi/bvxxhY1hb7nZfG/'
    b'2Wh7rg/denuDzY3Bw9XT75dSpJfexvfcoNPm0AL+td6Yqw/Bt/cJhKqoAbzX37npUyOJOZJo4im5Ash9LzpSFWbcydmUSNNDnxvW'
    b'O1UKwKoN0h7hmeOX8G/b0ByGmEfbu3SBLCWSdwz2v98zI6+KvzRieDlvsGh1KX61mc7E50LpsbffZuog8jcoE79maBMnIRFHEUF8'
    b'0VEGTw33xiDRGfLIIzryebE7ZwEiODGFzSdEhkbEaSoNVCtOAv06hx/fKfpSErAsGRHCqn0dkXhTsvxqqKiCwmYjCMDLYURzFSAP'
    b'Zyw0qolq5RpVu4HBE7aH/nxYLzXKSPktaumC8kCDNYpyDSLKqqPt3zBdPj3FEo2qld07ST6N1NJJhGMC8zqJe9ssftQfbDyLd3os'
    b'WjmIvjkYbGwzbomgUSSEAkRXXhAKWnnjtL8NYScbrK5hGIoDv30ab/RsRq8nTLXm0/4Si774r/gVEH25HP3xSyTKWQ8a/+kRMQZ4'
    b'AM20bGqIHp+wuP/XeGMzvv0iWlmOVvYLqsYuakaAEgOPFyYS43E57C/gnNuueJCNKYO5DTo0pACrC93zl4vjqoBmGPovFMzpd0fx'
    b'gzWUEiwx+uoYm2FF8e5jFj35A3XqH58e7qHMAM7iHYgD8zy7zvEJeC6bN+Ldz+VC1KkmGWDfUvzNDp8mur3OxLZwkiTo6OF2tPc9'
    b'NsSbnw3uP8Z5B1sb8c5xtLaJPjbeuH2mrKSAsuIBnGu0Iem/2AhnCn6nAtGHjSlAo5rpeC1xE1eo1xDtFrjhehIZ4iAIA3I6kdkF'
    b'8EuAlkjmQ+yPidiNRSvR6pJdwWCwUoBcqFKotYvj1tBEFXd+rh46fD5u0+m4WhtsdRzyCmGXo3uFXep1BvrxCfCJE8mgnjAcrkAA'
    b'pUb+0nxrFrjn40DNRHL/voU7/vV6qvKix0QZ10cqDjuNOnV3jcW7j2D3QIts6KjOx5igz7l5HX3RA+jX2ln6aH6H+6l2sMHtV2Cf'
    b'LL61E9/sAxnUsdPDF9TGdR5s+vTFQfSyR1r4vH96eIKGHS9vArfLP2qUlO5IofI1FBrBRdC3EO0itEa1k57RF+hxjt6K44WJzB4I'
    b'6zUGG1vABjv/6wuIHBCch52LjU+8au4dEI0N3K/F/afctEQnoqh1ix6BRd1aZvHe9uDesjB0vm4W3X4c7ZGlRfefxveP4kerP7Ls'
    b'RQauylO5FbyO9KkQeRsZzIGAGwEkvnkQP+mx+MFB9McDFm/3wF0nINSP1p9B2/7p4Q8YYt8EFL67HT0DHNpdO33xP4AYW0gDAfn+'
    b'XdxGhNGU7wz0aFE6YQ/NjeMIbfZ7KKLBH07iwzUg/ZnkBvQlvvUlkSfnAf9GSEbTgpFCgLxhdGThhr90mzVNckEFnVCCFwE5waDo'
    b'FN4np6p2ld52pPcT8UEdiNU7TX13ktZETd4d5Z8rPuirj9HbyMHTnCX5rdYt8uXopj2DyP9DdAgO5bgf7y+hNI18QoRrZ3TzTxgZ'
    b'7gJI3L8LOgoOYD9aeUFqeRu0YvmMvRWORSO/pJNXHNLI6GCwsxc/uSt2nLx4fz1aWkVd05QsuoOBw368Atz2AU1W440TlioEYp8U'
    b'10iryaTLCrim8a0h9V/CXeJdAE0TObctNZpQeqTTJsFFCrlCsCrNdkqzO5JmjWM4cMW4kJFmdGsEMC5mkpYuBK1hjldjReaSSVyS'
    b'Umy1ca04XQ2LSTV1egzepqvV4jQkKZ32HHwRaQ2WGKiaytvZdNBym80iz7zYxQmW9ORFA0W9FeEgARo3Dfm1WgK+Xl8witOzRVC7'
    b'eHsPVGt6bBYL4loCRssgJmBwEXit4g9YgzmqmlSpdwKv/YEIxrW8BfNOLWnRMkxKQn+JlSgZeFPLWVFy+lENwdPWbBguqgd1F9pp'
    b'lpSbEaG9/KbSThoF6WQ+JCfD9QwyiaV5fgWiJSeH1XWbiq6y+ApokZsYH/85fhnjX5I9nACp/8yEXTHRm78kKwF7NTXaYFZ+oxI4'
    b'JbndJVGsTEXBS5Z5k6JasA+0cG5vqPwQH0R3thh61Jfbpp1KyE4XhwF9OSkKlcx4rxc/P9Ko0HBMVq94FVA10yZxhV35O0+/a22N'
    b'jAp9YkStK3/zEWG7zAfo2jIfeBfcwHPImhSN7roNYP+cT0zgKcU7DOJe5cvv5iHhAYM1ivHW8enREjJ+E7zxHmQ5PEDHcH/7hED6'
    b'298zLWkBtzwzPVZ/Rzn8Mae7yvSB1+TnHkBeSf9RLjJkuUz+dgLgl02jsdEqpZ3PFlnOzGs2lDdFZm8z0ZnXIEaZumnhTESWb79O'
    b'N1UJfbhpTY91tTVVm8qiQpDYOaFneBAmHqn+mOPqZqeajeH4m2FcClDCQFT70FEPkQf4h88gjjEUBJ1cmLA7I3BJP06rNjN4JSKR'
    b'dnAdEEooUj6zZoJzWi0HdjPufQeRI5nQwz6Ey5RMU+po2rwKCVG8DXjhpdsxNBS9Pvev6jhRxOTAcW6iDP4D4k3Ju861OAB1SqYk'
    b'UigURILGj3DU4r1tck9h6sYTwMcL82GnVnuzeiVEdFnstmR1PFOX4xWO7hsEdt3XR3TygAkkcb7p+q3gjYi+9SNUhQ8udckybF6Y'
    b'4BqV6yJKdTHasJVp0681/Bq2k6rUou5aahMOP5Y18bQM0OdcbcK0E6ik3UKPHb3qQQ6DX3rHTMBD1H8Wr4hKAYsh5tqTIRGF4vdP'
    b'oifLmBLEu5syfbuPDTNmgqbacbvQqBYviZdqfLWgKXh2VivUJuyaCBjK1KntFNsKIFhlawR70SGwsrI9eLAJy4C8kQndUs/Xu8X0'
    b'EE0WVpZ4gjFipVFvn0pKx48A3lj8fDP65iB6voFZyMUJKj89PYn3lsREWhjGQCKQ3kRPwP08OKLsakicWMmikWlEjFEv9NyPvv2c'
    b'cp2bB9GjJcqPFLTG5OlZ32bDS9kUUIwzEKPA28ZRtPJK6SHy1wTu0ZGcHj6NdtdS7rNwW3+vOFhdwzQ9TRkgFj99vsogz4fIHL3O'
    b'e0UQL/KPspEggoqxss/UUhPMthc9PlZIYfL3UMnlWLzRi3Y3s+tG33GW85G62VOFMcSzqEuMF94fly70yW78si8TC6E+Ii3fSfIL'
    b'TkgpSSQbpkuKlLxkZjcGjEmGInsbEEqAxWpGhMamhhrpd95slu0UEm1TMMuXxRfDV5+dF5bVk0IQZp2JN/GQMYMK0DQEC1jHSHBh'
    b'WKr99dO/rTPIRnDf7vQE12iCKUjIqs6erOX84/CAx5gcH87PV/4xgLjy0QVcVLy1NBol4Btq3wQlWv2l01er8cNjYDx6tIOrg2WR'
    b'3qZwB7HXsz7uBZW/Do7i3btkysubKKTUvjkyyTyW4wDXRAEFKE8VSEjB9E2rtNuOduhpamenmd48WQKPDLKTmQtQSM4kyZnyWqno'
    b'ShKlMwveYFmZGyl4IWnEMXnG1XYdmobOX8VFAnmSPuIsdsgFpmECfyyjAqgc0g2JolLDEcw52eUQC584xU9EC8ypX2BIJvVnChS4'
    b'zfiFqhdCzOJJ7+vzD5Pm/y2tm8nARcsmv/umPjhc6OJpqW5w1Igmp24iYbnAjG08jETl5ZY33BWA6/5RdH9f9clUZxhhY5DVqDZh'
    b'ZqXKzxCsEYgkoYiuyg1zm7KpYx2awNaSXkbCxozFaYuVPlNkbYgYGcgksqlZSfxWmSIkUgGdYgLu/eLdtei/V6m4tHIQ7Zygq8b6'
    b'Ep+Pg7zyVS3BMtAANHLhWDnDFHfTXIgY8YMv4gfYmcBg+y8Zd6HrBOZ9V9Cg0isUiW3mxEEnGBLeQVqEULIknjnutaBBu1mhGUwr'
    b'Ta9BfX/dhTQGc4mcBV/wNACEauRz9NyiuLJFBSbZXMNmUOb0toXo2Z2hmgC+jiXDu5ZWGTB+ZkzKQiDKY2fVQPJqBShb/Kh0WpBB'
    b'NdBChYmQSM55vt/x0ULkLota8abUpsQ1yQ6p/z48RlXAnR8qOSNKP/g99XqyO9hcf42xaCZ3pk8/25lz09FG9JdAP6Hp4gSYlNSB'
    b'dAVCb/lKQaUgysHwY9Ra0kgnY1IiDkswQZQLJDbcXgcCaJqCq7SgmAb00Z//RmgiXDYNwR6Djaenf+Hha39JCdwk+9k4l06DlHhb'
    b'2Sa5SO4F+cIhe3itBxTXcFBkI64b4ZXCEe4jtRMaLJoLHb8x12i7TYglFN20s93AdloQcVb1buWh8l3X+zcPnhxxB9bsQs/muaa7'
    b'0JkPUTUS3R2s/xB/vkSla0wuVvZh3VoHeZRylCAsBR4i4iCluNOLv16ixH1t7U2w3oy/XoPAWp70QJSD8RwxQtvc21XOgfArBJ6p'
    b'qLP2JYJOdR3E1Xofw3tgmg7qD3vR3uMk/NQUFPMuOXtysHP6/TEoO8Xmd9cgVRAHAdGT1URvlrfxxBp73NtHntXTCNmJZNbTVU3G'
    b'/CKoJ1dAdZJ7+6MUDyWATmDw2VEa+g0FtmoQ+OyM/AnyomwwSlVJbTtQBmLG6CuApy/uoZV+tYmGGT/sI2SZeaHrorwgAq+zNTr7'
    b'SdFiWXugIpWagZIrQ23UsZZvMMmDdpW2GkDoVXo5oCcuB2QEkUF5eYHLociTKoA5rZwzY2IxUCvNd/XLRKZlTlL1jKeE3eGaYdax'
    b'tFKnopVgEZR5jhP39gBCCV05+PIoAI1ma5ukooJYT2j0UJ2DNntITTaxe7xNd1YgYgAUHWwM5bdKKqypYRLEkMy1CIbQGnPeg5fg'
    b'YaV+39yMlve0k+iBPHOiCjLFY9KFyKS8/xma4/nLuMPypskX99JMnqwpUyfA8gEuQq8Igf5sLsfHj8hQMQna2I2//YH05Vu8piOM'
    b'iRS8Fz+5+7pUmkuZkvxbn6GHT6rUWKHWGt7BhrJdSqN6NRPnten09qCq/eIw2bQT3eR/kJJ5TweXJspW6lDoqCDxyKi52j1FbSYZ'
    b'PKSUqeitTpUZTnPJqcqgjarGiKoHWO/eYwy9U2mAuFD2qc5q2Ft/rziq5KFW8PHYSUUIgfbCwGWQTHWfoV0TN4mEZaVpi3D4y+jo'
    b'uEHAhv14uV4RdPpZLbTbIwr0WALQzo4o/B9RMtPNXfdQ2hnM6XEf9JaslEI+GbLcPCE3xRf3wS/IBCU4qGacqAgPm0CiZDwv1wny'
    b'E6TAO3G979LuBLl3DiDkitZeg6uQE5xZFYAo0TzrKrSZXjzNUBR3IYCwWtmWd0/5X5/YvMCdZOF49YKq3RbjHUpyuKx5l/P5bK6v'
    b'/SHLol0at8czgVW3E/Bbqyk1tx006XLYhbpX+XjE9WRs1hOJ5BKCFs+LEFrmKl+vgYIPJRtC+9XSF0YkWPr66zEWQDMeYMhIecqo'
    b'll4xPD/KQK2ZTxY44kYIHpH2mH67guvgEDAL7jHVwc+jsgpKj45QddP1YDGR/Naw/o6udKoCyaZE2UwIwblk4hSmzXULsI3AJXkf'
    b'F+/Q8/WCYDmtpIwXtm/tWCZmxpiPcqL4UhMv5Qx0npVDybIqepxHfQUOclIHZ0xe56awnSIfuokCUe+jBB91w9ejPICPrRNwiBRq'
    b'gGAeH6N3FPvIvTCe6vHJCpQ/BHkRpcOAPwGDtGmkOBgGfHOQXIr6DhKCPfXC3QbFm8Ajrhd9gqrIFNTg5Zq1JGVWVTDjAShiVTir'
    b'1N32HBbI0DtsLvH44vkmxiEPhq8NYUEEYllOXWxKlqJyrHWh6eE5P3VDAOTkZIBDF4K0sJ+0E2NCiRvyj2D4MartXQMcaFe8SR4L'
    b'5lOIyKdlh3ySv+VrE3l3vpKn2pz2t3HpPXIspdCfxsm/PsN+i1YOOfh/UEsDBBQAAAAIAAAAIVx2DgaNIA0AAO4dAAATAAAAYW5h'
    b'bHlzaXMtZXhwbGFpbi5qc51ZbW8Txxb+fqX7H6ZbtV4Tx04IpW3IJkqBoEqFVrR8iiy02Otkhb3r7q5JKopkwOWGvKhJGxOH2qlR'
    b'QxMQvXVJCI4avvSv3G/e8X+458zMrnc3hr5Ibbw7O3POmfPynGcGWY4TZZzc/Pe/CJFKtkZsx9IzjnQGBzKmYTtEszNqUSMKuaHm'
    b'SxrO/hzmGDMye48nLa2YVzOanJp+d2xciqVTMwmSmcV5MhMLgt+VRqV31ULxjJSQxvA57+DjOD7O4GNMisHjlyWTjcdw/O2RD89I'
    b'uP5WfDozm46DRfiWKxkZRzcNYuf1rCY7upPXEmipoxmOHSdCpaU5JcsgsTFb49OzqqMO6uogW6ZIsQG2ciAmjY/Njoz7r2Mp9ubJ'
    b'wwEhYTzGfHIrYkZBU+2SpRVwtmyVjEROU0G15lvCnXhTDNuJomVmSxnHvqXM6UbWnEtevjBy9fPzlz7/9PKZ4IqMmS8VDMVbl8zB'
    b'7I+NrDYv55TxXPK69pWieF/xLZ4gM5ZZKtrK9HQ6MZ1OC2lgU1LPwnrTOq9mZmVZzyb0uDIuzPPUWeqc4pk2rWfT01y/J4UQPUfk'
    b'S6XCNc1K6vaUbuiOJsOieFyonUZFjlVyZqf1dDpZLNmz7LsQcMt7EJHhi/q6tKiplm0aMp8ScaQBiSgUDqWTec2YcWYHxMCwNyBU'
    b'oclvRSeTr78mb0UXxD2zjFI+HwoDS3LbV5rM5VVHjoemQAoYXnnYUA7gQ02W1cQ18LI6cC0xFE8ZCZJT9fxl1dGUqO6UEZJmFy1N'
    b'zR6XZ5cKiXmQCL8D8vwgKo2fOHESpAd3y1f3207I76i9n2AuFy2+qDqzSftLy5G5yBPGCW8HJ+ThQe85Hu8bQkebd6bUjGNatnyz'
    b'YGa1fMLWDNu0LpeMW5GI5nTLdhQ2KakXiqblqEZGg4AliKEWNIXjj8ymJfPqNS0fdr+leAkTqkVfX4KtjIcXafMAWoaKxipcMqh3'
    b'1MnPxoe8hJ8gEm3sk07rO3dnmdBmvfvdgnv7yP35GaGVLbq1SjrPy/TnBpn8rNMqE2kgJCfpmFP6vJaVR+IDEulWa27jVffBAl18'
    b'4S4tuEvbSXLyVKdVB1FHtAI/22ugqUy3HpPu7RY8rtJ7y3TrGzFZ8owaBaMe7LuLq2IhWEcbFWYQDH9bCdvkPtiFYbpThv8IrS7S'
    b'aq1ngBSBG8vS8twhFiALZs6EJI0CghbUfJ5k8qptKxIgaGCmRBhsKhJdqnc3asJJtFHrWdfZOyL0wZp7sCDDD3wlQwkCb+6P98lw'
    b'HDZaId31I7RycZfQu7c7++XOXoUu1KRxutnGN9jQnWewrxaIopvlwHQLqiQ2YAVdjXiN9gq09nMEMgMeFB/0ss7otNRpbdIGeOmg'
    b'0mm3EkS8dpdXabMqJcDTzABMAnfpmds4Qv8G3L5PQgLcx0ek81uLHtbcJ/toL0hx79TcZxCudeKurfruqfgLv/+t075P60fuo7rQ'
    b'260+8eKTTnjWWjmwtrt4CN/BRw16p0Xoo1bnt326sUrcpy3355bwKTN745n74zPCdWMadF62vfmgm0/EIKHEnapQ77Za9GELTQfl'
    b'7uN2TwPLz7uNTnvfXwtS7n1PD5sEAkXoViCtA1YX8kUwm0cd08A9rNDFl91qvedEVAI7Rqu7a3VQjhsC13Wru+hflMzTOroCv3ar'
    b'm6CXuNVl4u61yXFFLBB8OOLjvoaLRhVKnOmMCqwoMTf7VVoRSTTtI0uSgVY6tGBGLSpvrpnxyStnyR8vPfNjAxz6HEuFpmrMTOlO'
    b'0jIzk6VMKK9JinRerNLWrihwbxl0CT3LBF8+vqh/MaiGPadZYGU2aGLR1AE2gQ5l9RvwxwEWJEeQcUKiPx3Rh5DMe2Ws0FGJPyB6'
    b'wTDESWJKYfFYNjs+BlzSNGZAEOI4s4YPjNlF6Jg91eBdCWYFMJlNhkmMivmuY7JBbgpNjA14eRbzTaa1bfAQoT+s0ka7jx0smH9u'
    b'CPwEDICIhhTD355HRVe9yX16K9gMPeSZAcsvgQMArHRkxVAS9QqwXIT7h/vuSgueabXibtWk9DRru7m8aVqynjoVT0PvoNsVaC6w'
    b'avOIPn1F3NsNXCBeAFXc5wt0p41jNazbNw3D0vS0/s6pdJRM6wV1RvMbNntLsL99+rWKdaB4X5N8g+dzOaDJHj1KIIe7rrDNFNR5'
    b'OZlMslXwAX+VnlNkNp7Ukdh+mpNxWaRTF1T7upbt6dMsy7QuwuBZswQJG55rWtoF0xSzkxk2I5krjkcGjOOtj/nBVjwJE1ztBCz+'
    b'wsSBUX/A+MKcAvYTEsF4b2+xAD0sEI7KYe6BOwioihg7+iZbCyZwpYDBE0EfB8bjo0ORBogeV3D5RMD7gRV+DHBOPD4qhY1mVMwP'
    b'goAs80qxqFlnVVuLUGJOC1AS0Ciub0BivODu/T9e0vp2Z+8V612/HgHVkYDWyEyBokgXP/lMmpC666/oN8BZ6hXop4GZoxKQAboD'
    b'DeGgCgyJICeAZh3v0+2Z+giZo4dt3n7LQOOQwkkDLHRoHMjcqrlPf/ebRB2+8ljBZyBmyNGkAZTK3pk8aPFLL/wOuu6Wl+lGsKn0'
    b'eFtkg/AXaQHfoLuDs73Gi8AAgArDwCjoyi72X48wPAVCt8Y01+4JtbT2387zXdpsY5/ktjPKgtas9+lzo9LZS5eYCOZJtvHtCpAG'
    b'jw9gdwc9+AOtlW6toWY0anEb3lY7L35h3bex6ja36c5CHxXxf9JvRG8B2e6vbUZYa7fpxi/YKnsd5BikI378GaJHIt9se3uDbbor'
    b'wBwO6m6TxbP77f3Oyybok4eHhk4wNPIb6jD0tneK2PvCPH74JMiOEnictbneI/Cim/yd/oVWsHqNQcvv3muiI1jiQlIsbQPdjo3G'
    b'uj9U3L39WP+u619pvLnb8WrxG94/6HR+GzFvaNYNXZv7RC/ocASLNo6/mAe1Bdp+xPhptQ5ngWM7w4zc+AY9Dayb1nYJ5gusaFb9'
    b'rQad2zcjDtah9wJFbgpSTgT9xMJZAYJzuMvOeUsNLDLkxAdlKFV3r4LZDthDIE6YqVh/gtVD9tT78Mq/Fnk4CtJKE4r2SffB4+M7'
    b'hko9qMNusezh/10odeaZN2a9OCgsAW2+je7k3mJVAKeVR41u1ef64AiGzsL13jGydxjx2VDAr1y3u1ym1QWvlCBHIYkhWyGB6at1'
    b'8OWfGMkaJR6wOR0G0t7ZayagTyy87jTp7r2AAmFHARYDPOF0bz/jhy48Kx6z+nUpzdNSLxQtSFyFXyhK0eziYMv8Am0IMAkCxDDz'
    b'pyMAcIZTcER58HvnOexhE9CzDceLzuHyhJTo+arYC+VOudOGvbF8ZWchFk3fS/8rl8XFAGAHgNLGKjs9tlruj/t/vOzW2t2VI7EG'
    b'D8Mgq1ur8tMlHPObqzyMLEHAL6FMJMe3VvZToeZfEVQYBD9fIPxQLw6AeChv8mAIF0A3Wm+xAhB7YSKggYbgcSxVDGVNzxPdWoV1'
    b'1XDlwv5D2c6dLhKeNcTKNrTGXp6EkpylNt0ue60RsvvO/nF38YEEce/eh2UEUJT0uWxgB3redwVIfHyOmbPRYkdUL8s8cOBNHDCD'
    b'NfZ7KyIGrMT22VH0zUhBxlQya2k5RZp1nKI9mkrNavliUi05wLbs60DvCqlM3ixlcTh1cmj4dOr8pSupi2Y+CyeGucnsDd3WrMEr'
    b'8Me+UIJkTuX0vGanLlz5+NzguQ+mhiffe++jwfdPnzs9eGr4vQ8GJ09PnR0cGvlw5P2PPjw7cu7s+eSsU5CIo1ozmqNIV6/Baey6'
    b'BMCfVyTDNIuaoVnEANaaA1akWXCQFZb5WSjcWd2HII2l1PHXB5/jSzDqvWrz7h9YaGnjiCVd73Dfu4JAkrLiOQ/XP9oXOMRunYLB'
    b'Z5lzsA7xQNTzsKYupgeuZBjw+Jox2qwKvHwTN1ec97FesFkWxiHwiUHU5h5W4MAexCLwRYQYgf80IwM+tDz0CaEpS+HjAMlvNXzM'
    b'8a40Xo85fGWoxALZjsZ2770AlzE44jkqrkuESj/TI9iOiR68xvRuI6tVaJHMvUvbtLGMhAaOt3iV6lFlhuG4FyyVjRZowYURb/WH'
    b'Dbbf0GaYbuzN7tIuFiJuaK0OMAAUjFnx3XbAhFAPYTSDkz6AN/C+19ix9gHy7gTrnCctffjEu1QSd2McyDnyAB1jKBBtTVGPA9Wl'
    b'z3/5KxvmiRTcMDvei8SteYiHWM6vhoCjuz8te7gt0jqYou7jJq+fJ8h6Hokd9IIcKQEWI5wB1bW27uur4L0ieIwJ4KeUoGGhy8Kn'
    b'/yG8pz2CKvK8F/rATl5AgSCMPC2wmXj99MlrEXJubi7psPs4hMCkac2kHKgqS1fzdmoGEUt19BtaKlBqbzuzupW9qs2rhWJeu6oa'
    b'ZkHNf3U1qzn8JPx3EPALpnoKVEdLg3GGpbqPgvG+NDqh3YCyNzLaqGAhAwFDQxy794+F5/GaTDeUm4F/ZEkEL3ASYRqOYm7F2QH9'
    b'/1BLAwQUAAAACAAAACFcHHvFlcEIAADSHwAADAAAAGFuYWx5c2lzLmNzc61ZWW+kuBZ+b6n/A5rSSKnpIsNaC+iO7v9ozYPBJmWF'
    b'TeBKpW7U//0eG2NsA9WV6XlJAthnX75zsqkaTEoX1ai89bR3Pr5+cRzXpcjtLiVJNkEeZrGXqrf5DdXJ5uRhQtD0FlUZ6ZJNEWen'
    b'02F6/UabkrBkkx+zUxGI93lTNl3yhronOFG/buHlj69fnuFwQWtM6xfnHOz0x1Y8kTeKSZ0T5xyK57ahNeu1Px2MnY8KdS+0TjyL'
    b'4se16bCbdQS9Jq+EtC4qy7R5I11RNlf32qE2QfXteiYdMW+COTDt2xLdkpeO4vQFTvpe+w6nNm3X4EvO3LyBo4w2de/2ZcMSUrXs'
    b'Nt2rm1oRRTlruv47Rgy5r8DhP7/RCr2Q3/52hneKlPvSNZeWf24vjHRwYIleT0rCKYLetHavFLOzUn3wakvz1yUdovY9lbY6tu+O'
    b'5yxd+8vB9G26XJTkPUUlfaldykjVJzmpQTZBLwZ6RVMzt6f/I4nvw6Pu5/6SsZJsV3n85fQtqp0PziIBYZzw2SdVej0DIxc+5QTU'
    b'5m66Q2Euq6DmC/kC4TL7anZhrBnZ+mmLMPd5EoJFuIEyCBoIalDG6ZuSYmcThpEfH+QHt0OYXnphywzlr9xlNU42vu/jgEj9N1mW'
    b'I4zSktbEPRP6cmaJ/xzEKfeYfA649ea6CoMmtIaopMyy7qoyyZmH9W7lY9Hklx6SsqdZSZwPqYeRkUOCb6X4Qqp1Zha95sK4ntza'
    b'0mIWUXnAbYqih7IwKTIFvozYMaiGIHVZ0/JAXTltOT8rm/z17tEx3owbI6+sAd0qLWTWaBhMh9SCHy7kBrwBZ4IJL1XdJx1pCWJP'
    b'4Q58XqH3J2/nF912KwIzXOXy04ogBbjLM7J4rvAaE0HPAJ7D87Jyp4StE/6OOl6mO9L3BC6w7sLPm+G3OXjZId+bmbQPvRCtht9D'
    b'ZE/ZMct9g2yQBXHkjQlaFMU6B6HmoLOp7b+ikjTmQ0Ek/eifICt2Qfj71jE8Kwsz2J9BVU56hjqWDnddHmd5iar2yY/45bfrLti3'
    b'79u0g+Ynu4ElkdldhEQDMV5P+RNcTfyFS6jur8S6Eqxf2cDfjEJvmGwxFTopM4i6858jLjXEJA/h/1YEU/Q0Recx4l8G6KJ1b40T'
    b'1FT2lJxR/4QJQ7Tsvzctqf/ebtcS6Gf2Nm+Bbn2CLqxx4OOPfyLGzHijuTR90bvU9xB4pr6j8ZZ1MWRa8PDuES9qjueKKoKLQEP1'
    b'3wFciXYmS7rjD5V1dnuxDzxeXrlQYHE2Vjz49eR73u87/8CNpdVcTQgbJ3KxtKKXtk0vxAEmwJO+EQUSjODcjynlaK+DZ55pYcAz'
    b'jdOdwQnVHDnQ3lqo4mihCi/3o8BLB7Cdc+hld+xJmzEaFg8PkHzsBCWtKFs7KkC9Qm2I1p+qVEePGyGYZ85UjvayHA1G0rGlKGCz'
    b'uWChOhyEA2LugIgTMYFWlIKu0C4FsOJuc5+9KAZoKehch2P7WDUDgou4yFNG3tkQuRkqEUwdUpIxL/QQkTfxnoSFl87ki4V8XEn/'
    b'OJcvjiVlOcN8It6DJTjhjQEYjIU+GkqmxkPihnlv179/E2dkSJakYOtxKzNiOPVz9pg5HxbiHOJuqxnv+RjZTvI827eSLru1ZChb'
    b'ugJJiXqYzc60xIss9dDWBshRGQ44J2w2HehZ1/BCMYIHv9hDvJiChbGO1p+9o63KwVM4rBsKS7MGRrkc8ZIcFYywSgwoFCd8Wpsh'
    b'3DcOVuB3falglsgThrJLiTr+3I+UEe0IVHeSC7omFOYTr3Kz/k7Gx/hqJUIWWUz9Rygvh9FQDKOCtlQNFXmAYyM0IH+NAZgTyJQt'
    b'cEGyIrJjZ4wVAkFREQZW+FSyzbD7uGgQWTdNJgb9fyGRjlN1C6ZMMrhMwb3JD/hATFvtIfbs6Fykgu8M+hkCQwMRWWJ4a7J6uzRH'
    b'MOwSHo46Q4QxtewSylGf1iVMbfxIle68iBSUn/shKWinCoKZxWYfXbGOXFBYph2DFGcEe+v7iuv5die/oyna8xj6yN4udNxjm3FB'
    b'53JUMG26wN6H6X52hA4WGcdbmFcE4tzk4Ea1R5PA09mY67/d4lW9C5vA1TGp7szt2QLS1YHxHVBubbtMmUwZ+DR/qcAeK0s3U25V'
    b'27jlT9PgI08pSkNrBDw5zlTKxKccY6xX+HBcfq22qn2aX7oebosCTrplpkkCP185vljujyu3xMZn6kgqB+xzjy9rxn5srWumfqiW'
    b'sQIw/yJm4SjQCXhRmVCy8M5qodQ8yJFGqjdtPuJOUFgJCjGiWs0M+Gi7ZT3FOXZLV6CKDTPNhrmfW8raYl9K87mZmjn0uwAXeoBx'
    b'lVZwoyLwxzeLQ/utNWL9MJdpSQijCfFuAVVO1pq9sSlWt0r6raQGqwX10XKxHZA2JgCEBApKYNYhneg14ot6vBODFiTjBbDI7UPQ'
    b'fHjQD37nY2E6rWpK1PbQbOQfs+Jre+LR5jbxPptmZlgBghly2gRRGEXHQXvRgxPuiRRSnFEATvIdWFlNonycBec6/PfMOexMEIaf'
    b'yjwo5gXMwAgHC5/GxzmZrME3QcY6qLpvAHY/rFzDU2yf8JHsZx4cwKwu01FhPEZL8imspnaeHC/sIj6Wq11rOi/rMrgPmvUGlkPH'
    b'12bw7iVDT74f7U77nX/Y78b/YQGZnrLbdptOU0E4TpGDv+S/SsRGP/YA4YLH/wxkXauauvnMWku0TTX5bB/oor8yra/vuRb2i8ZA'
    b'b+/BHpZ7vm6Qzup/ieTPdpN/hv+YvAIXKxuzQOJpwNGF2m0sbfaOkbnZG8ywutbTxg9D8GmVz0uW4x+0I1Pz1vzn78d92EykvbVs'
    b'VFhP31vcl1D+y9SZTenz6cgzxyAvfQQQ6ADgvjXCJUPI5qDV+WDx2EId14twpBVhg7/8f9bRMnHbkYJ0PUzE+JLDZFw1ogXWjTt8'
    b'4Uy2HzqdD1TTamiUUJwI1B7n2T/2DuEYHNDaDyD+9cv/AVBLAwQUAAAACAAAACFcnYDnhigGAADdEAAACwAAAGFuYWx5c2lzLmpz'
    b'rVhbbxtFFH5H4j9M56HelddbKG9p1lWoClRNQWoRErIstPGOk2nXu2ZnN6kVIgU1oKpVRR8aMBCjIFIoqBLpRSVI5Q/Z6//Amdve'
    b'7LS04qXduZzbd75zzjiGYSKniTbffAMhnDCCWBzRTozP8I1OGLAYMdKJKXwhB7X4LkItHA/6hGELBYnvWwhP/ngwuXOE0p39dH8X'
    b'jf96Pn50mH6/jdLbe9Pvhmj8+HD85DmaPHk6PjrEbUtr8WmPxlyNUpCOhmi6uzd+spPu30WTw29A46PJrftofLgHumHn93T3Jkr3'
    b'90AxF5sOd9KfHiJlXt6CG9xYOjyYfr2fjo7Sf+5N7twDVw64K9oH7kIbguT/d5NARIi6NPBosGq0rpGBhdaIy1cW8kjsUn/ZXSF+'
    b'2+KgxCSITYmZBimmsU8ueICREkNnEaZuQ+w3cB00ogWx03dpRLzG5wlh3KhEWqtxA7ZBItBSW/ToOur4LmMOl5IHuFmrK/u23KnX'
    b'Fk/BzWatpGYl9Aa5K/IEgUdVrT2XBri5uHYaUc/BtbqKol7jhpQ0t7B2GtYVg1rrgnJaORCROIkCsKRoU7Cm4EXwWeOAgBnkRrDy'
    b'ObQ+8VYGM07wSOraFLgvUsGQ58Zug6xTjwQdwoWkuuYiS3o9NxqAZCFr3Gd9UEFA6ygiq/d0qPCvNAtfKiqF91aFQKDBo/zrCvHh'
    b'Yhgx4xoEbSERIXBnLaQdwircWUniGD6cj1augpANLkSUMENftntu35CcDNweaZtOMwdEyiJejw6WCwVqPyKMEUhr1/UZwRKyrsu9'
    b'avBIo9AXwIF/PBHF43XXT4qo1urcMIdDWmjWTPtqSAOjVjOraefwgmoQX43CpF/MMNfoy3woexleDXG54A9ksu+CIS0AyPP1oqBe'
    b'XSFWSFBWAtWU9EKP+Hk6xLKaAGGcOdDWyPUYW5j23FWC2wJ47o/T3NSISwEZjjhyHCl1Fk+/upPeOpjeOsILOB09nfx5lP62rcv7'
    b'JbmWbrW4xvaLEv76KRfOHpNvYT3P9/yUIc0CNHm2k+6M/hMtXpkYqpe/fv6BATOcdBkUdKHomaJD2QcZ1nR3H+XjbHpjlPfHrJ1L'
    b'2Bhupr88T3+A2TL8cvrtfZgt2+nNoZxbw4P08AF87qU3Rij98S4MIhiD2zCSVDct9LRyS+a5aPRp5xrjCEtqSlgxNrOIjxXi3TUv'
    b'q0xPgYXVDgV07ycxDBcLw6BOj35O/x6i9PFw8utDbEli2uoKM+vzFLC+T3ndpM/upc/2xJi+PcpkxSnLXT8l0nFMuUYk8EhkbDIS'
    b'sDC6nAQWEtUovnRjtpDMwEXRW6WZrUpNR2EYwwj0wk7S4019lcTnfcI/3x1c8AwsIXMD1x8wyrDmDO0i4wSXtbs0Ylrk3Br1vcwA'
    b'EsptGgQk+uDjS8tzxrUadSXoUfa+0C+q1lvwntiAzXDDvvz+O+dcRpgdrpNonZINwzRfJPp2SfT89b4PszwTXhYvq7KKl4xkTerZ'
    b'kTzL+1p9flstWZv7gFHa6Tr0gX4IxIDJq3mhZ2ulnItZVR4A4iIF8IiKBtoLA9uFMMzSg4g/v+D5mrFKktJC+YZieHFLBJXzT69z'
    b'7rVVXX5Roo/ywOYdlpHYzioGnXAc7kmBSNW7okvnBirDA/Y5cPl5Pn0qXi+UnT5TtVcCbsn3DdyaGQhtbNrdMDrvdtaMlTgoDEGE'
    b'YG2Dv0sxjC9oxsTAxQGELX6uYyq5my/QyZNo9tolMYocR4aaj5Et81VjUG+c/zeKT8TLyHEyuFuzd84pw3Odl/3tPRmCpkqBdMV2'
    b'l2M1G/wsuQS1yjUzWyMCJvWaLQBDfPEjkPh22CdcFXxpC7rpIgg768BnVEjz27cOr+NG3stjK/dt3ZHBiby9fbb04dLyp1cuXCkV'
    b'tWAp3NMidpRAY2zN1nS17CvFUijjdsmAcHfWgHofWlmNSa3lkjtWqRut8uDmT7hiy9kqifEyB7E5tV+6pn7DwE0hcHbOjOAHOkPc'
    b'GRN+ws3eEi6Urmk7kNR5jVc1eLM0F8s/VjVlUMHeUp7vTcmefM5fJAO2gFq2beuxlz+N2+LvFrybWgj3o9BLOjHDbQ7almmY4qf9'
    b'v1BLAwQUAAAACAAAACFcfHGihUkhAAD7bgAABgAAAGFwcC5qc6U8bW8cx3nfC/Q/jDZOvBfdnSS7yAcyNCHLUiNElgTRTVAQh2Z5'
    b't8dbaW/3urtHiWUIKC5jKJYDv9SM6VZSJUBNnMJAFVuOZdT50vyTfCSP/6HPy7zvHik7+iDezjzzzDPPzDxv88yEYUssvSK2/vZv'
    b'hAimZSzKqkj6VbCIBf08KyvxglgSyQChBnl/Oo6zqrseV+fTGH++unlxECaDlgVfxlmZF9DoZpIN8pvda3//8j+tnL+8cuWaBbSR'
    b'lEmeuUA/ubhy8cplCygZT6ZVXJQAtjWOo2xBBIfv/mr/y4f7Tz4I2mIcDxIqnD1+f7b7MRdWRRxD0f5nT2YPdw/e3Dv49CmUpkkW'
    b'RwWC7jw83Ns9/Pd39r+8HWzbVE/SpKKeiggoGgPswd1PZnfuzR7szO7vzf744eyP9wBTuVlW8Tiqkj728vnO4VtfmLqqgIphEg+w'
    b'p2dfHH78oayze6riW9Xr+SBOqbdBVae2GGLvD+4d/Prx4bufHjy8M3v78eHbz3DI6QSqXr901cGYjKP12KA0QG3Rz5BB5y5fdklI'
    b'qjQmWCQG2frLX3Mf4uC/Pzn4NXZFSHEc958e/M+z2e9um6ooi9LNMimZ8v3PvxaHu09nO/clo7HRm5/CsMXs7r3ZR0+crscxLjDq'
    b'GwuFiPr9aRH1NxdUgRBZNCYkD3cPP949eHcH8A7isl8kkwoWDdXszD57iugPP9oTs4f3Dj+4I2AViNlv3oefSNHBH+8c/OevZvd3'
    b'xMHvHhw+eEccfLUzu/fJ7MEvD+7eObj7uBu0VXfFNMXuQm4icCbufiFOSmTyuyX+/KVQ/VKHBkE/SvvTNKoAS7hVTWARZtvwX15F'
    b'Ke2u1WoC6KpMlrXFz8IXAG4bCuFvtk244RdWbv+sx2i3JfpJEfdpszQy6ODJ7SYG8VTB1Ck+3Pv64BHMx96d2bNHh7v3HJ7dfQxf'
    b'mmF7x3PKZRTQPpd1e4+RdUdwajjZViwC7iCbhvDjZ8wexGwYhaA+c4A3UZo2cObBp4d7OIr60rFHa7NhDsued/UczxP1fTxPshpP'
    b'snk8yeo8GZ6p8+PCGQH7e/anD2e/edqwm+Qymn18W2jO4UqYPXoCMoxlrhm7OHj/PQEC4fD9e/tPbsPe/2T/f2HVvPUB7LbZnb2D'
    b'R/fFmdlH7wmo3P/qndl/vDP73fvz2PaS+PNHos67hmJvUX0jhtpMfUl8X2Ah/6UFpzhMvRo2W59y/dV5jn9s8dYH5ZEMoG9bwuEK'
    b'XZVCC7jPKrcqpnGvrWRgNY0YyF6eqArymwgMf7rQoBqpFiy3V23BrbiBW9xtWapWUqav2kJ9frONnj+6MhpPUntoTIYZdBcLvEFZ'
    b'tVykBFtUlu4Q9AS7tJxwxkDctHGmqU9mPq36+Ti+FK2xRjQ2xoUU/jrV9ugqQGjGtpHEN2GF4ohQ84J6ha9JXAzzYhxl/Zh0JBko'
    b'UM62CNoAaEdAAVsRsmGKEOkkcKchAOUMAEPgSl78GGhcUJ31ozK+kKSMmpkmSy+CaZFN05S/rvBIZBEj5znSrSVGLjWti+im+gmU'
    b'V2ixDKO0jKEm3ohx2uiztrzzaVaVr25em6LtlsU3xU/j6Mbr0SRkCzCNK5w1ZPpqj2m8Zj6z6XiNzTls6bZSNsX5jWQQA3cBKEAr'
    b'FOuH06yPskrEbHSGVbQOyFNYQJdBvrXFRpRO45aaOCY1TgGFtlj7RQyTe960555hLoYi1Jha0Kqrv6C9/m1BU2fixBKxj1ogj8/l'
    b'WQWooQ3VLyr9VE0LpJu+t53BrE2rKs/CFJdhm02ytsizc2nSvwETBmPtw7w0jUqxIWAUML1BIDGoYSFVmxPiogQyFWVcna3ACoOK'
    b'OAyiIok6RASab/jXZo0iwxlvAwKwUsoyHgQW4abDaDA4vwEEX0rAds7iIgz6OMhAD7f1HOzKSV2VITIrX7uu+QL4i3iSRv343ChJ'
    b'B0Wchd1u98radaCiC50WSVyG2KA7hgUXriaDNmnFHklhXIhXCHOY0VICX6bVauh+kMDOjqS3I7YUqYG0IAJQDSvQV7YeylWOThLC'
    b'trqTaLBSRUUVvgwTdTpoLXqoyyK0MLL71C2mWdkdglAIC5LHXRIsYmlpieWU/P7e96BKiiGrUpVQNUkgq5K+a1RsOFSwf/aNqPC7'
    b'ISlX62aSTGJ0EhqGTAjK1VVnCG27o7Y9gl73ep5kYfDzoNWr9TLKq5xnav7uScbrgVp5XD+JqhHuYB78pMgH035VwpLp8WisPVT0'
    b'ARDhuyXObfnTpBrBXoBNUJWnVMtTQUssE9TJYHljaeMHnZdOv/SDMy+dPhOIBSq3NkmKwsNdZifR/doDC+v3s50/iNnHz/afgoWm'
    b'dLe1pQdxPx/A4sP9HpWbWT94jh3FwjyEOdZsImloZHx3FHF9SyGyK3GBY6XDwj55leCAnka7i/9k9KfCP9uKLmhPBk0X1On5qD8K'
    b'Q2kciIQjEqK/yiXAQewGpiMerCY9+AyqCfIvGGbA34Va7ZBrK6jtnTwJS8NQaIgvmXhQI57w6Tdwip3Wn6Bg50Y34k1vaa3Cto/B'
    b'/c8LNK+zfJxk/BHfItkIaHrAGun+rgKCXlcbqqE1FW3iTTIou2mcrVcjWxqfsDDrKdkihQMD/svtD9FoioBkYrhCT1a+IQNXlfjL'
    b'Wx+A6bcDTg+a8KdhTYFnMNu5J/Y/35m9+eRw96EAU17MPnpr9vYXynjfdmaaOkJdrgYuTtkjd2BZZy4h30hCBEPYAcuMolvlF5Jb'
    b'8SB8mSbzzOnTYJlTTUtXnaG98F1vVfPI5ZCPHu8SSWiC326Y4OkEjcmrUVKUoTexuCtRQoOVgaKhCH2RkcDKs0yaDZo70jWoang1'
    b'k9ZJei17MitrkkG9LklU3TL5l1j8/OeEcAVWKcG1uBjB7HYtUY3QSj5fFDmoVTcgcvE1sf/FpyA5yKm9+/jgt9p71WuejbOqiWbt'
    b'Q/JArwtNodRsiwoARwPVbCEg6RXvbdyPSPGG/LzeO4pecjh/8z44JGL/2RPwIpHs2f2vZ1/tHe7uoa8y233bWo2mf7UckHbqaUFc'
    b'JiUcGkJg/kqrWIoLnFVdusGl1wkWgKtu2c9hEQEcgEHBhiq43lNbYduyFU6dEijJBAGJpISxxkBPlGQomUHgvFiia9LJh51hng7E'
    b'2atdcZb9A+KsGE/RCxlF0DoC14rs7VFeVN0G/5LWKi5N21yAxY9LsMLpszQ4kwp6HH2CcINqLU1e8W82kKg2lHHBSocBN9oiAmkO'
    b'nIvQXd6APy3Y7y9tK2tJbpZ8cvYqUIW9ksGAZAFTp/0YBHx7jRZWhDheWRJr+HcZhrog1hiJMYnIiLyYJVUSpRzZDNEf03sTXQak'
    b'8RpKY6IRftlGOgCzpFGORdDyVzTxfIlpDl3GmrUlO5GLn0x9s+5lv6rSthG2QeeWsUcLAdiEWBiYDGvWmmhgINdEpEmtmWcKs5zb'
    b'lkvW1nOgbjWNs0blXAIkZr9/6aQ6VqoBliWLNpRE6SJ0IKTlqSHoe9HtCUYgLK4YEN8mgmWAv0jZW8rgBbQXibig1VXqzBnGogYk'
    b'CmtgNt0IRJzuECE1WHsEAMv8ngNrVp03lFGel/E5NSBHr7ljXHT1n7WN0rxP+hRt4Srv52zfB6OqmpQLAYr6IyAW6ltuWqRSVf7D'
    b'tUsG+6iIh2a5ARCYZ1HRH12Nimhckq2mud92mH5cK56KtjUDx7XggInjKR1HGG7qtuP02JqRK0yUB/ijBUEzRoYN2gpskTdtDRiI'
    b'i9EDl/Cm2xE42nmxqRzjFaQgVIVETzsI2oCvcVtynEmwOl+UhUV00ytRISWvmMNJUEgBJN2cokq6VJlx2SAursIYwyaXOx5PEjCW'
    b'o/Ra3ne8FF5Lg3gIOqJkbaOcCRZGr+Z5GkdZS1pJjsG2nucDp420wDoKoWtvcx+w0E9gQ21004hdazi7ESvEbCawQUW/lU0VbslP'
    b'RrxgyAAjA3SpmsAuiIYKNaZglbnGKIHIiH81+q2rweunBdjPQW/R0pITqCFnjP9GU3TRTksI8L5glwNYQoXw54dyKIp3tT0MFlxc'
    b'jtCAWZKgQDtTtehCgjm1keTT8g3sGmPuquACFgwnGhwsp7OiSoB/60U+nQhwzzFOWOVgaY5AsooECyY5GvdgSkX9Ii/ZvGL49WQj'
    b'LsUoSoeiX+ACpHEBwrKruhjkZhw8uYZ2ngywTSfgLhog2nRDtyyxvrbFzVGSxiKsMY0CIi5rWCcq1pmtSiGEybQchcEldFGk/wOz'
    b'dUrwikP3Rdd0BNdXE/K2aHW2DDac3JNLIoTmHYvbLWgR0mGHmRI030I8BKEN8X2NzJUIyrRGMjliIaMuImjRWrK8KRNmhw2LgRZr'
    b'//qR3AHIE7mtORznbe6ihqEeasAwEgCBfgToDn4hTRTCNMWkK7VoRKAuqDqQcJU2GwrPZCAMx0MhKjcSOqAziz46tnm/S5sS3HLT'
    b'OeF1g8U4dDPDpjFw1vWLybv3MGHAFymjVsG1K+fAe3802wHXfXfn4MGeOPj909nDX1AwxPW0Pnqv4aT8KR2B4tHegzsYDNj92g8G'
    b'QLlxv9S8O9PKEn2FxF+oEh0oouHNb8bxdQ0DA7DyIhbslIbWqma9kmuW+RQB92+BTTRKBoMYLdQTCk/dfKrBeqC4KM/KdITXCdgb'
    b'g9U9DpENsg6OBbC6E2uPzDri4snQp28Bbu/MnC8g5ul4HBWbHWNtuogtvCo/hhgkP3rYweHu04O7X1H05v47QR23MlBdzJwCQ8jo'
    b'p8VtmLThlJhIi67WVC/j//vSy8rAde0GtBBu/8m9wNnL8kwOtbkVC2skIFojAv55GhebK+Qn5sXZNA2DVdyyHYmpByAqtNiP09SN'
    b'aECBiwB4UxV5tl4bmSJsldoooaA6caMAajB4QjhNI33yZetaGS28EW+2ZTCwJ/Kh8M4rZJiwVVO+sK+mFChuDEl6+lcGk1kYqnMZ'
    b'uWjlUvAZGb7IXOR+OtzLUvAiTBrG7k6KF4Pei6Yf2YPHM27ctQ/CLFAptRh110pF8Kin018TrR8kG3bIBxRNNJmAuAkNRCVPwiRq'
    b'UittCwPK50BOTgcTEAwsfrV0BoGY16icrpUwgCmSi8KeB2oFHi1dbK0CVvBAs6ddYVq4/44EhuloOMyyMLUsUeXqzwYDmqWxDJ/4'
    b'YU0lRpQbaaIU5AG5xu00cyUPHVkt1KOhKn+lcRt7x/BMXagXOJ+3G2JI5AK2OAITJC4XVKhLFejZogVNp/kLolGfrNqnRq5yWbXc'
    b'tp7GKGVpHaeWuI4TSjJXnf3LRlKYWo6nQZ9n+uCeAuKv+KbpCSkORlF55WYWOgkLvNOVI2KZpsZ5k9jxJIaZausiml0kWPqtiG67'
    b'EY1x7UytcdmjciSs8Jo+8wo09LYnHEmMYzxznuaxmaW1CafcoRqxUkXPXj576R9XLq508424wDF2KXlOqhY63ZBqiPQPbkFH+ajk'
    b'LLK6ZIpVS9a1oFANwdHixDWkac55HJOLWu/g8x1xNSrLK8WFKEnFwTu3Z4+emKD7fCOp6eD5KKNkTpYA/F9FYJ8WJPrtMbhmEw7I'
    b'M46c7TxWOaXPYaY5DUlJ29KbtTZIUjacpBJ32oziCBccVcl8jTd+BGVhq5tkZVxUIP+0uFm1B4Xps88ezb4Co+OzvYPffspGFmXe'
    b'ioMnv5/dxcxUkxSwwWEvHlyrp80E6TnUTj7ItzYjGUktI3MlBB4B93POtejnabBII1HayRzgeUbCWj7Y9If7KpTpIXomQYMUEkrM'
    b'GFMnZMuCaOs1HeOwVsXOG7j6LUYM+GDEljo2A64NQXLcIpZK7HwMSxA2qR5TK1ALHZ8qIffHvGwJFL9e8gLH/OyOFp4jG2IuokV/'
    b'QM6h5XaTJReolOig3ppNWSd3SEnKQLoS9re0I7sKY9fxNyUl8k/oT4A8ppSsb7lV9Ri+5YQseoF533eW+sE7i7DRqqC/dkYWvUj+'
    b'HJT2Ry0A7oBqGVkzgO2EpqUA8zTR5oVV25+W4RZGUGBBr/SLPE0XsHbbRrzd5iVrLT5nFtGLKKvNlGIHVwvYRUW1GQYd6DBfxz4x'
    b'QdQ+A+eD7xoOO0tNClUsDyw43JS8x89BDYhRuUMRzuDbbpJPkjO+LUrC6ghLM6r6I0rrc9WRzONYYkXsHhhR8NPTOoiGYqnc0D9i'
    b'4o22oaK78vyvnAe/4YWB0ejGHjpZXtU9WeOcY2LE/me3QYlQwryTN467R/YqTQ5MIfdvURy8u2NjMA6xGqHrCRv7Bg9igI/KRNYU'
    b'j6MJhd1kpoxtqrVN6lBbXtfRG6vJMrRD9ibdlCw6zjdd9C3BZGC8Lw7cS4vP2lgupc+5s5afY2ttz191hgx31eV6rLXxq+Vm0lPt'
    b'lakaLouiQYFijkDS5yMOCen7Ttiyi9oZFp+nWcneV8seM5sMunpek1NnZTVZ80DRWZVVo8iBb8U2YedKr/rT3Vs903PyixRHuiXg'
    b'4Q3kroIlJB6zGv3VoVqunu4tAwAlsBjXwZcPbriEaMFZ8OwFQ7lK3iTjZlXmyoJSiydV2Wu0c8j99CZWNvDkgTbIjF7lGIVSk4xK'
    b'7lWdqSvV5TfaWzgxzYdstR0FeuSEWogg7+rI2Ogwa2FNB6dqXRoQP2SyJi07GmKrtahW1JqvE3B1SHJqMSkVcQ/nbwcrAkqWiRME'
    b'xRJUc46bu2ot5p43U5Ok2Qg63N053HlCl9Ee3lP2aoNh8w3lIWrV+SKP/Vpo0ZHr+BvLPUsXU/6SdX6MI/WDjpqy+naXDebOstrd'
    b'MnnMio2Vk0jlkQd//ijApSCHw7ErxFsPXnnDbgpdcaUdAsA2yaAZXFOI273wErRNbiyJoLaURI24ARZtFdxgJ7xhN4G7GRVyb4II'
    b'CwIPGlWUi17VZLjUnRqvX/FD8ZIbVSNXTEPZjkUysBKpmRxHTmMoUWzpvgcxGGxpA0v1/E5wYuPxpNrsEFL8pPy6R0/2//AUD4T4'
    b'zOBwd+/g7Q+Fl5j31EsENZJiUa0GuTNTvkKj+x0m69OCemP2YV62VmAErVYrp2yTzTqwVyZg6EcTGXCl9TkvHbrlqhVmih9CVpRw'
    b'6LbUtDB0beuMXpa9WouPSbRpnGi004TixRdfU4EnAq2bt5gyxtqdrkG/4nwtLZkLXxzfuD1781PBd23pkh5lRZIYrdWBhSqrVahE'
    b'3ypjjnELvl7FfbRrGe9MeA/WU1TmWa/t3jRT94DpXlabB0RsKVsE2nBlmO6T2aAbrV7PCgRIUT2EOQC7drrWqNPlge8R82nZRnQ+'
    b'60+nJeY4mGGLQD4AYiKQ7WvRYB3EG+4s5DR/4q01C0Ze1COFRieqgYNyjMqD+4NBWYcD7nJDWmtu2LGbm7ZPW6Jqso/H+UZ8DlCE'
    b'+XAICsTJ8velohdQlhfLffl0EZTgrecQUvOMwzBBPU/UoGHlk/Bdv6jX1V5HowL2LtJQRtIVeVEI9S2pYM8vYJXEuTqWcSjvNqog'
    b'tHWLzraS3cQWebJGsJYikbDqxpIB4a5wiUhLd1jk4/PS2vWMX0mPa/nyHaWhNHm50I/52IMatrxD156jLz2y/IRFiwe1NvM0uOLu'
    b't9HgmrnDuOAJ0tgalKM1v6Cpj4Gk6UJAHdmvj9E2WcHkbsTI4QqnR/B4mrmjuGkGtGx+I20Ljn1hN3XtizSPBh2u9kwbTaNl2vg+'
    b'cjRYoaa+f5wMjl6+JCXYkzshI632jShPYNhZgg3Q3TJN+nHoygcrgxC2+TfPH8SjkZU0AbFASaz4eVWr0UYJAfwCztl3z6xDSagL'
    b'zfW0thlS7RIbMjXJ1t+ApRJmFjJ5kSDDiyuX8n6UxvJOYHAj7/z4GmiBrXF0KxlPxxeKiFC9lqwnVbkg/m67oRMUeBLlWlS00eCf'
    b'TCvY/zpmO07KEvDrmQWwptuZBC1vAtu0y3uzytEddqdZgoI5lHhRw9HplTQ2jInFpNQEgHffFju5nA/icF6n85QlU+Jcl9FDlV3P'
    b'U+0cgh50xlGBN0wDSX7zpU57Abm7gw+JWATRkmlzrmH99rLwD6aNWTOs3aWhTcWI6HLdsEsfrVb95KOMpTlosYiL6ByNyO5Qayc6'
    b'LGHmW7K6S6uRpAizj2V1WyGyvFMvXpLfajDGJF14LMTJeDaMumbMZDiXjTXWqLBbJBnMJmZA48omiaWOMCkEy+XqpnMRZesx+OqA'
    b'uDuqxukFeoaIW3rd4F0ude2HZpovA40T5PfrmOYIP4EX8D9sNqyJbuma6BbWRLewxgRXoBtuDv8zXdyG/l+iYthP+P9JcSbu/AA2'
    b'FFQxpFIVG/xZVvGED9c3g0YASwdY6L0xwkaxWcn7BnkJv+bzp1HssMyxRCJe7ZIXvlwW1O968xTODcMoZMJ0yaNt1TQCxkaOVAhH'
    b'02/31+Z29QM2vgkxsDZ+LTcCMJgtDh9tcb356Iy0obo37x1zSR2MvFH5WXpZX3dPqgSDdb3FKYeo62CRSuLxCtuiauSuW7dRdMtr'
    b'1NStWnoGzgNzOE5t2rIpxkTkmwsryRro1fW2LywBnU2CHwBz5I7lHOG/Rn3vQYGQ0k5WtNYWakEAf6TMWzcyT5+QQasmd4xl25xI'
    b'l0QnkwvmqhubYC/lWaX2WedADDzPKtGEmeBBpx8VZEC6MUOTlKccV+3WkkNrUKXJRixDRP7RmIdBHoWB13Hh7MVLlguMRVfPrqz4'
    b'WNX1peZ8Vi9Ny3EJ+lF2Te13ebcjdE3IFlrsJ2x5YTpnUVELCkqUiw6ITg12pAzgNvC+wY6Q07Ke02TLLgziPLk9+9dfyIAbpQo9'
    b'ezR7uLv/5ANMrsZHjt77BJnomcbLVuTJH3JTwi0HhY7oS7+V53CYY022P0AlqC34lozJr3Y4g86BxUqG9XeHE7q00dXTW41TnlGk'
    b'Tb1F5MQaNAc8hacOIszxmrVIKeHBD3NZQS4rhKPRMq1ugNILT+qokdXpUYEjNnqcUHqT2X8R5aeREG5ko5kLxF3jhsGabXLu2Fsx'
    b'PmEtkOuiaTU5dtrQRR9/iFMkhT9YRfQOkh7fN/fQ7Dthrnzc4qRQFA/ban+50SqZGuLft3WjC+q+fsMNYUW0cmLmpZhjUzu/PKqZ'
    b'+JEWwLobvr4cNbln/WkBw6bs5Yl94S+CpYkxvHnwNR11LOXIPJvyNXm57KgHfdacqzA6tcmOIyHVc24G8FOTq8QyKwEDEGASYGmL'
    b'XGLVCT8D2Vy87QyTOB3YLSSmtF5jX8V+Qd7R7MyBPcELBxUIrw5rYOa5rw5PjdUs5HYgAkP/xBNwaWY5b4a16lq7AfHR6LhZYGFS'
    b'K7iGyrDUX+SklLP6qEwLulBly5aj+NHyks39dk1Dbbmyzmpy9O19Yx+dlbU6l5wF1LVptiDf7FAXvjlXHeS2fF5sofbgmPMQm39n'
    b'Vz7jVi7wwwjGZlEPJFiJsPpZuFJmhJfblkGKw1ORfUUMcCSfGH7UDpmdIzbMziryVMae9V3u0n/KiJHo7LdySUo+WEv+0PFGsp++'
    b'rbqRc2W1PlFDbc1cra6m4ss0r5ZoSRBkx4ygg1WByypNxiRCkSedCVifCNsiZDqtTYJ6Tx3Mx0LLHCi5mRc3yklEu9NQ2yxLw+A7'
    b'Gly8Iki8d0Yc3YJpjIYYda9Rwn/Mur0EW2sZpS7JyVtVuIXRwA18Z0OvfNp+bf1e1oKwnYDCrHD54KDzSpY2GZvTpsApiH8UlSNf'
    b'w8qcfifHXwZuz5jkdYp0MijSGaNZQfD0HoCp0CtKFbsvZal7A/REltnnYDAhbNPpTlxdQ8p9qlV0/0fPQb0zTosPjac71lOE/o5x'
    b'z/FjWCIlBw1cYlw2LNsfCw6opNPiivf6U8PziIbThnmwPRuko5IzP443y26S9dPpAFxUTTZOgBmDdSihna88w0u4DXywp+4UWtg1'
    b'AGs65Y7W6E4sufxqPc+7BZwC8B3Ky1KY3OlDUYqnnmUTve6U2FpKN2vNzw+qK9y1qH/D0d1zVsockY9ZPKpf52iE5YBw7wGxLdUm'
    b'juKk0QpYcM0lHItZGWUypgfGAjUoNiOMEeEerpqXGGTGl2alk4J2ZU4i2FBlJh2XEeVe1ZRgPUv0c8nzJIYa2JJqL2ZV/hNgXri1'
    b'BpLgxkLQp8cEgu0GtTBnB4W1VQMCzBcK9auZINzW46p5k9SXjFgwgawGC87LIOMz/pLZptbQUvDiSZ+sky8GPdBL8nandVPz1Cnx'
    b'0yipxDSrkpSeTqDz06yK+MFE6LbACE+Ft5KoXl2t0gcRa/EQHzKgOcHDoaTSrytI8XE2S8aE70IRjeOQI75H1THPdCLc0X4xKp43'
    b'ciXVQiedwRESy3SurgCvyHFYE6agcSpCb2HUgBxhxE/msgwytqnmstFR8weSZEnlEi+PV5fpgsmyOrHH0AoHLBoqajHC2stqjzEm'
    b'JJ/nP9h7j7K66GFlSsr5tzv4NP7s/p/oT+2lP0V+/cVeKZFugCoJvXBKi18taTU+ftf0piZjF8vLAtNCzpjn8azMCX0N3pjVeIJh'
    b'pVbwXXZla3uVziNLbSvY2NCV+8pS23mDQEKvrpp3iIT+SUlP8qUhIX9wmd09VPEPqnI6a6tQhZMThWzD7Ff3cOEFfHqv6UndEZ1+'
    b'oYtDnrfKTaanJvEcCIu7vOHkOX/DDZn6bRBgDKqBjnzxQL2hMP9NX97Z5o0EatEZJFGao4lcjvKbwNQoDVtNHqxUqPPR+3LgCDd4'
    b'PhLDI1eGa2dkyWFXPwU2lfrBZRbD7B12pLHfqzsujMk5+eEZ0XU6ssK4zklUS/MAfuLcqD/6hpN3P9g7vGV8/rI4apwclvdGyXX1'
    b'IdrPXfFPbyRY4x+srTa9lKUzyHmnmIvLvWbEr3t3wr49i6QOncujRp1sKV+PVSdkce3mNmOXJs5r8TCaplXtRibfG5EoXDdWMyB2'
    b'TU6jwTCDm9XXVpNiZIPK12pkzjs3DOrKrTH1+ijR5F2ZoNSf2BNK9asQfjcyCfs4EaTTHztnMGHZS9R+7tZnjsqYO3awmnkN6Wa1'
    b'obth/lrQqCGY74Ty9YoiO+avf6Xt28b+jw37N7wM4Oa4HSX+1YCtxvr47rhJ3fLGyRkFdfr+2oD6c9IhvTE3wr7oemPbevlJm6+O'
    b'G/0YvezULjXJSfWnVK3Ih+s726EM+UrjivXioHmxkd8hVI3tl20mCNnGzNQoTfOb8YDet7ENJ/NLWXS9traf9IuNZM1hBeetSfnf'
    b'NhYc1sk3LNRfy2LDFFlPuatEBj1IOvsnet2txoDgCbrutxxPm7ee9KiVeWVnTlonaW5f+qVG+w3ImtarHVs9z2udbhzTBCTkTtY7'
    b'TB1WmzewOKnGle00ggqU35Z0VxbBPerTxYUwRg/DicHlKQgU8ju4bnEuNdSZt+drFM0j2buoy77NwX99Db7L07oPQwe+RA8IprK0'
    b'3kjdbtEo/x9QSwMEFAAAAAgAAAAhXL22AHiZZAAA+GQAABQAAABhc3NldHMvc2VvdWx0ZWNoLnBuZ0y4ZVRb0dYFirsEd4fixaW4'
    b'u7u7Q5Hi7iGUYC3u7i7FoTjF3S1Qirv749437vfejzMyzkmyd/Zca8pKtJqKLDoKMQoUFBS6vJyUBhQUNNLHBYeE8PFknrsi4uMF'
    b'2l1DVgKqZpL08OMGzlZcWRwKqj4e9cUc/uMe2VVO3x0KCqP/Pxf0sEuZFRSUVay8lLiWj8lp19dx7aXk/UczS92ooqFDB+8SdW0Q'
    b'vQrTALHuo/KZnZEOS4uFL0ulddtX3RivjtG8aU6miDCQUUPCHmVGPjg8VA6UqK5ZhkwBwG6CqSeKxFq4gC5/FEtgzsOWbolOICQu'
    b'T0BNVm6xmnpvyXkX+XIvcr+37j8VmON/3vg+O9vmndt177vmeNq8ZOJ/Wg6O7guLIvc7cJ6ZRaQIuBAssJVmO35nmvGbsXndgj+8'
    b'D5oJlVIQLNt1m8n/1m7fYldqN9aPKfqSElfpaVSz6y4gcvcbFnO9dCuGwu/g2ftBhJOT8x+M6fNZ7gtNmjqYMSfoQv81SLlJGo4m'
    b'FzcbJ5C2nepJy+M4UZb80Wg4T/SlX/TFCM34JepB1e8x+NE7Xa5QxDiznarGXf8m/yDpoM751JhsCQSgjEfpue/Y8oWgBkWAwWAB'
    b'sXiWTx2G4yDeOo0m7fd40OR3MwVCbkICBFUlDFg+nENGl6cNxur0Ud/Vhdyz/KT7lIMKpHxPpQj8BoOpy6K4mPOO827B1zIiIqIN'
    b'MTbmoTbTm4I0u8I4WelUKYr+iNO0pPcsRwsVJISuTxKFeVGiNALF7aoHPnLD4QlB5zi9ndF3Je4iU9OwpxFX8/3CvQ98mbVbCnKX'
    b'PdHO32tAZanmY8x2Uk+BqabSMjLAOjE0z/i0hHyYfjhCBJvu9LSucbvoFQ2BRyn2o6gK2BLbNHHhY6kxKVXGV8H7reD390nPm1yT'
    b'Z0WBzwX3OYtq3cHD86hs62fP8noJk/oxVO+pWlO6N/7RNcEUkogLr0UHdMXVWME91TRe6DnQ6IjQv183HOi482i1RnZf0NS9Xnpp'
    b'4l/q4xQbgYkc52KFBJZC1AhmYAzJOZKWU9/BJDdcjkVRNonKZSoDZguw6lRHK/zPKSIWubPUCx8DWbQiwxsS5Yj8Ic+c2H0H/BAB'
    b'AntSaSRwIdM9MOcSGS6pcmokjWW6dWGEQjPc9lMo+R0TWiKh1Ht/QlpEBNIaTFh459ogLbNx0GUr8TMAjIQBl3GAJ4yagdF3FoYE'
    b'IZgyDaIovnc39lg1GNUs6DD+KjP0AGOTh6gVDpxxaTrmUbZX6pa3zllyOywyfMMi9pv0v83JmcGCREPfaWBjPBkjoQUZZkr45CwK'
    b'rjL4ZQkYGcsMHUjGekcTv6CQ2Z8sI9pweziiUMRMliXupobU9s3WIY67bA+71cpJlqYxDX5yy763Dp1ht2aWuBYr41w3OBLg5JTB'
    b'QD2YmJerR88qxUpdsFZvEy/dPLfXck6dsoPu6mdTXBYp8da2Mw+Kj0SwMUfloF1z/GqVWDkykiZYRrVTKHYe/8u1MFY5Xy16wSd3'
    b'+rzeqbP9vEPKx/67jemcOUP+/f2BZLzQxX57FABfnp8bGXWTT7Oh0m362yUYvBJOTK0JrI25QG3V/sWcFDEgjSUCb+mida1Ff7Y4'
    b'LpEFVA90UMnz16MNfW6NTVnXVCp+6iLYkuxJv12per9vs5MZusgbGiJGJE37PIvkiZZqSVzoz/bvNZ7xa3GcolGVSOdF32kOsljs'
    b'me84eiFXoUYiyi5Fj2fX3NbTYstOurTq43xW+H3+c+9+OONunS6tOJXCFrzh9GQbvhMRDgrP506SlhhXFxX0C5ygTML3Waj0WooM'
    b'beOl36WUVS8Czl7frPXqpislfKR+0eS4V8dEhiRMCyZG5AWJHmrSwCN/fVHkjZ68jGMZGAMqlyheYgeuS3NyPkURhuUP2Mwkz3Pl'
    b'c7TWi5e1KE1NfIc3XtIf1solTHGksISkqGqHwQ0w20EDPLl/HoFtX/7x9fw5Z/2MnzHMDh9xZITivsRTXfmUAgKUjIfR0ritfI6o'
    b'd2/ZHA7//CNRnYywZd5HbzEg2mREWM03y9+gqSJOHyktHqgQWPBq0W0byJTXNKjwjNCTfK7+2vMv57IhTji2WpvctrJpPNOSKx95'
    b'o6Fu+a9FIxVlncvvkc4lz/YgVoO0o7660YvwSAtId40lJKJ4q0pzZebYfzytVK3fKhsG7MeLjMAhOUvo3EtLbcN6xCXQ/YF7xTmU'
    b'0iHHmz8SGrTgEDkW07sbzxnbcaucx1AsCVBj9/2N7CneIbDH8YSk/Z/4UY4ytDlJ35ejf49tiDX7c81QE1K3DZuRK59OpC7fFIgH'
    b'pb2RYoxpaQqxnMWGq6mkYK+w+r6phiStljKwJt0lp5Hf8jXBEbNJopzJLwWHvQi0rMVmdPIb1MvFyPSYlhIklKpuj7lRG+vedp3d'
    b'5KMgLbRMngutoOg8ar0msN95ixi8Tb7cNWYv+Juot4SMElqCqEDAJt0bN4tOjd3eITGxlFVuhIVmuVvRPOCIH1yJOBF94VFBeVKk'
    b'xlOwfmwGP8B8Pw/6WcTyDg74619o9t+cVjkKNd95txKb8pjjz9fl+UhIC5EyTTq4MS0ef33z97Os7aZ5pgdSLpWKXbLBk0LPENoE'
    b'rn+M80h2tFVlLwzICDxpqq/P34lHDPtdm0LbtIJ94L5VF31pzf8RR0aZtmW/LP6doyGIK6tVx4JptK7T757yvvL5Ke64YPPY760v'
    b'hA8Uomai4+GsFmhnxr6n8MyWpTCu74cfN3jypy7fkQpXN2by2qk7vkkomyhe2XM5nXMIzaGoVZqiULxoyF4mUnyTmctqQ+1VsY1c'
    b'EpGMiDiCfRrLRfEM1UUazZEi8WyonZ51f9GF+JbxLPUaiRPIqP4IlUe+MNZMKYQVs80ajoRkIXhRFbRJedQ7CWmi3f7xdfvGiau4'
    b'pk1qKiJ4TPtMuWesm5W/v+ugiugnGuEfsOsEhSgHvYfGfo7bYr74kri7PrPF001DbbzB2nZA0fuNEwSvbDeywSvvXVD+vs1CoMG0'
    b'DKMEnkhlsAMQ3gnRDBWHixhlT+JnYZLNs8gnzpg1Xxgc1a4JZkLGKj7NQBUM6RY9FsFIWZWadQCYCDYc38FJUry5qRNCsDXbe3dx'
    b'B+YNprrqjk8chWocGxw4SGulbgrQ8T14dEpEag2R6nA704qnv+jEAC+202/889S+Mk1xW2LzD9jaXcCcyoo9kN8fP3w/WmDG7Bgr'
    b'LKDXyoEozfH00QnDtfRMmbyerZXM8hWVu021v32B09E0FAdhbMj84IiZRiwe/gS3ps0lxtGtK2ltcI5lW42mZbbQKD7An2w/krNR'
    b'4XnqUmaEDcg9CG5873cvyOzeb7RuNny/PBmo+9PGzJ6regs3/Pvvlx9uN/jg0zl4PzwA47tuz9PCgBnBbS5Io9J365S0k9ThTAB8'
    b'6DhYFeZ/lmNjp+WVR0SfLBtiKSWzBjEZXR1IubofIdQsUw8KByL/bMsvqX+nK65V2n0yyX9Ke2yVMbbZztnI0UbojQyWbOcrYUEO'
    b'uaJLk3tP35Dbvemjh+a/eZUflbhkEYYp0SSDqyx+kyIJaIfuQgXV/cR1pKnjo9UgBuPLaKeZyiJ3bKHRV5kPNHe/nrqUEmXQPL1b'
    b'2x6iXFWgLW3REtshKOxhzdu+nuwxzmi2Lw1nsVqub2P657+YT4C4s0Kzv2sNP/3YbqsYmr2WoExmborQikfqBWTA90HbzJwTYQgp'
    b'rF3e1gYLX7Ezb/+tUfuSUrYbcUu1dPvcxtEFbr9t7dGFhk7ChAaJ30ljCXMMdesVoO+633DJ0rIuyIPRbHwAn/+oKcoJNIFynCSZ'
    b'Gn/Rdk7lpd+sEUGhauZQ2WPZ/4o5b/ZLaOeyIToqBpGEUF1Z8iVwS7qhf9rubLyL1DK5nQEdIuP8PHUZNss2s4kt1/FbblKRsC97'
    b'RUza/EaqohpjpvbIfvWljTUp3k20P3qO/RPa32eZ1+DNFYMCCmjom81zTZMdexGkn4d8jdyEdpd2Vj74YZn7t1yF3bnaIl5vFgoe'
    b'wOoCEi1g/pr0kbLnsSg49he32nDeFVK1YhCmdOnu84QbpyzZk9z9kWVyFK49vpmZp5onCz7HtauQfqMn63rNnBISeC5xZlXcun5n'
    b'92dovWv8kZtr+h2MLDoF5vhzMmY4MTi4VrX5w1fk+22oUkh8+M0OvXUlzXpgJHy9/UEh7GYpB6yjKqJrkhRPXb2ddljmeVId7JqS'
    b'0lkq6snwbhFVa6cucSF77Rzjl12Fh110kAeS51C/YOPab6X5AnpX8cLFdpY1/pO7VlYeISIYqInEQ98TRP7VABFmaAjPK53T2Bdt'
    b'p33srQ6zZjGfMwD94cuSEsO3+auLcEd4rLddJxHmnhGhs2pFhWQwn3Q3l/0lfZEhOm18H9xjoBA3Dkts7cHeLaTbrv8zjq4EDtEr'
    b'3bdYRKCK9sISofwr+1vNxD7S1lbwwI/fGi/z8eHLCgmt0Kfy4b5waXMqVw8rJNycn9lw34hGe0C8eZZSWHMc6F8A7YGe2ESSESL4'
    b'QzVNo/WEFEeWt06dzJJ7RDhRknixMYUkFDkpEPsyobIJviwVS9vQBbf7rLLzeuxG3TKnVqvjVqVUP91bSkDfHAdHFhE9UE2gZ0za'
    b'UfYDzQj0sEPFAhcIqluk/21H6I+QEPPLXwEyS2Y0VOAxtGzCey6w5fLMpTDTlPEh+QaGhJ77JAwJxH1GcWWKYSuVKuj6s+fAz7vi'
    b'sirqpFxPMkhkOc1UYtxxJUommEqCIkdOdsBSzsTnz+ZvsBgdTyueVg5QeResdusMlY8QM1tnXdswNJ8Z1GjFz4MRV544W6jVjWmM'
    b'+C+EYzmSJDSk/gpf2B4bCV9qHXEzjl0no0BIOdxbu7lAFbqXOCXs8lbkDEe4YMtO7Dza7CVNgsWeoFM0bKXuxPgc8ux9kJ6ucUZ8'
    b'aei7mALHf2oO7IG5z/PzdhN9WTrne1ECxBkqfaWe1qHSKlAjYGD7Grn3d16dF3hOung/UgYlQklBInODKG8p7leR84odMmoOkWV9'
    b'RbJh4aBlYqgn1Ekmhor90kmh/QnNsqAVcwb9THk4B2wx2gNvI48G64Y5T2+BD0UyyLSF6vDZ8rFPMNFDV5v5CRcQpdAPizREf3SD'
    b'ssGWgWXp28TWhArEo0Lzxb8/sK3kLN8KHn/5UO4HLUMGzG5adaDjUXfKGtvfqlrMOV0UuKKA8U6nUvLgmHn89MjDSlYbNChVQTIv'
    b'NuOUVcOn5FUHq5t1dvM29etg/W8nMy7z/yy7P+O6EQdg2FZ5UCCBcvozZuQUYULJ8ceeHStQHd/QmL8sfaK43/X3myh1kK79YBV7'
    b'O5As9KVgegBAWLMrcMuBWrildEvN4jNkAZ365uLpmX0pMTDnE+9njF9yPrRMyHWvOXTvniRFNiOjSQzTUwhpgZ67r9fB7RdTn7Xh'
    b'MPk3ot0Iz0PqF+PKPstRvlRWAVsNo/V4wezaxd1w6zDPBc5UkIWP3fjlGRHGqI1hI12sMq4ASMsp0WJ9WOwLEdBBMSkIaKUtfbZZ'
    b'1hQEACoEwxaf2gQRqhd80YKpWj0jZizwSuMYHbSRUE+gJ8P5mN4YGTc/reoXw2tYiOw4Dd27rlDHSQsyTLm353KTduYLkC8803Sa'
    b'OXlICa/XNt7DJe+v9PuwKMT5UhwRr5Q7LE9HSfIoc+Edwl5zINzFe8OKW1LyDoDJy4QQFh9xm+CZFj+XqedHwlm2Qns1d2KiGFvi'
    b'wURDQOfFd2Vy+AD7+0uaDT+pbFumxOdoSArIfIu462ep9BZEOFpPWD5wqdW78jYaQG2s7Q6kHNX1SboynHczRpEw9ZVIMMyLIKiK'
    b's44No1LdqlkVKhwlOJ0nG7KOSG+0mkfv8Riq30tVOdcyRPJaaC5qW9oXRTfYx4juK/mtnqRjITHHzFRsw+TyYN7qRukKPBIrPOaI'
    b'k919lGsqTV7URBQq7mCAGfO6JMWlMSNB/hpyHwJ18fybDZJ0lg7FD0Ha68SK1/ToDdsDVR4hHW0Tv2GgHRMvNjaFXQ2y91nbiS5n'
    b'p8XKrTIQD/7u6jrKj424mOXwtLFjsJ6wS0AyI0IOYO9ajjm0pv+n+TQ97MVtQ/yz9J+XYLoHOL1oUPgweJm0lf41fqPji2w3Azvt'
    b'dMwR8RZRitkBQTt9CRORTl5iPcoVDpw05++nV8plQgOznl7TUBVKuKjKQ6Q96xLKwPB+FWfUvVB7/XWZIDiYVfpJF3P/gs+B3d7Z'
    b'gWZlKlnHca1czEBuv+6cEk0uAUrkqJsfG5Qqs1DZ1mXTzcTg+IJpPY+BBYGw6iNCfBcsrDL1bFQ+C7LDFWb9fnq8ILZl7YsHKz0s'
    b'pe+/Qn5fCCoBVyaeTP9MV3XWai6ep2/6Kl59+wqMkrd3M7BDTXJfKRKmHHHI9lQLbMIx+je21JYSKYVuR0PKrjZpkAXlZ2fKRUQR'
    b'X/xKcpOYuyDMWTvFTRD0ZL+ezgDWGuXjpi9xC9/cz7ZQsJDcXh9qYkUYVZ1hYse+7qngLersDSgAcAbdE8Klpn6VETu07rdHwplZ'
    b'aQjZzsnqYm0N3hs80/xylHaGCsuL4THYLDX+16p2LGhGhp80B1XbgAKb4MPIo/v6Tp8HyjxRzbefi+iLICUrGPOj3WQtn4gCVLty'
    b'S2/I9UtD3fXG6PZP815aPbiSkONlukO3HtW7Y68pf6vOpazn9NkU7YZqrCbSPqyJ+6b9U1Fxi0CqqhpsZ5n0TmKNkMo+e7hGeKrj'
    b'h+FBjaJxpyJF+zdx/xBEOVSl5N1AZgrHH/pQLYODmjeaEXXes59d94/kJs6soLvAsreKqUMSV4Tgjdwni7NqxSIf2vxABfjnb+iY'
    b'9/FRS0HAOsWkqnrPKK7ipafR6ulze0BjgllrIk90BQAHG0wXe/rTdbtw/PCbgTEFiSQLzb9uKQhgFwiieO+dt6Q7EHW/kV5XfD2v'
    b'6LNBQ+iytJG2eAWvqQRQ4Gxt42HioPQXxSXv+DFRoE2yIG2JtK1zdQwKYKLVGLZPXLh+bcbrdJoLdLMa0VxzWh+QYGMMS02JDC/2'
    b'kO3H2lXes2zHDKfWsRfRU3WeNIYwKi2Q3C8WKbM4VucEeedPRtLgWDrtT7jBAtGa+AIrkb7ToEC2z/HIfwrcyxw+a6MQMYSGY2Ig'
    b'6AhESf0pSSTsmq1Kbh4LdN4/3NRb1rW/szGRYEOVnJxpcJ1OhJcjQ/8xKjk16SN6Z1Ik661fdEVsTeRTo0+BAQlvVK1a9Xjlv66L'
    b'y6Pprxz+bq86A/9KPnpmRFSd721sIojzseOsyQN5Yk1TjUG2sNGU3kgUu2v2IaGE3MCJNl28yZ7l7aF4S/E8hLLq3y1YV3EZmV5+'
    b'/qYh7dtRGTyDKZqsguVknkahHTtDSr5j/XpL4UV9EdtQc7fovOJQYrJo0RXnsCjzXAPR3LSgLZBmx++pg67fykepvcuDRwlmz3Cf'
    b'Nxog5p4nabHoUF0GMineMhb+MqZm8kIb9/iGEtu2oXXaGWkyWTKLuO0j/6OrkC/zSkoMW9FThDjHh4Vjk1Zhkl1NUsouj3vox3g0'
    b'18QCL3WT9gJOMQ+s7I3olAwY+qaa2qYsTm2FPX2VsCPKc8vExQ9L54GjFb3M/WECt6LmMpiJdRC2LbJQ+xrXkb5s0/WSDRWZDEtM'
    b'fw7OD2sZVUL6WvFfv+etvm63HvdejpnqY+GBKDOcpp6P1lgBlR7zcn9UnffffBUKrX0a6sQjvZoG2MHG8TSyA0OOqn47QqXqc1k7'
    b'MYFIEbSfELNBNGJrO010g+o3gtvvBej3TLRlH5IJw2o/bYyeg4MJF2oi5bTpAHHVtE9meR0lEYajUEE3G+JOnKS4kh1EFwi4uc2M'
    b'J8Jgdqa1Z5U1FIwkGREjmbMaJxcyEgbbHLoYEX56pRDYiiGubeioKm+gdwgf+hNcTHC2JiJB4neolpSLwdZ2UOqn83zzEm7KgjYa'
    b'Ywb67dal6h15dbYdbohkBnYKmdVznvjCO942BSbPkMTGUDj3ncsCzwC7feGwOcNnSBqH5czTcJvXSctwtLYU5/dzspvpzNMWE5G0'
    b'ZLE1Y1wr4xfKBc7kDCKCdgdXPIk1fesccTF8n4ztoVcHxDHjoBkHPeSYFs5MSKOTejqZzjtNrCAHBe/1n7YojhJq+tGQM68+hfaB'
    b'w74LPViVvlJyDuEEqJ7PRiozOWkH+Lc0Kii2YXG/pXtRolZLec6k1xuRZup+H88+IR64MuMPJ/E2knxPd6YzQe4rrExQ6wgY8yxR'
    b'+Un3cu1gA1s7sByQkhqSMK04sJRP/w7VJUdq0cf/l2B0VAiIqbaaxaczediafUw30dsXmhyuyyq13Hb06zCD6xPy0y/Ito2/ZnHx'
    b'ugOJkiMXrAbLhM5ab5pP1t2PkVPGx1bShXoqqZxZvSFy8OSt/f6Eb0b+Nb9bZEnlrrK3HddRjt4BLNbPhCgVDQLklUbNn1Fomax2'
    b'YT7pCaKECHSkpRaWBqZcJSobUNR93+R/O+Xcy+T/GYAJtC3pvz/scPEwMGSg0IzfZ1UjDsM4Fs1gq1lrogkgT7sa6rWvXDXuV0qf'
    b'RUIE9MO3zFx7OLh0P9osxYHak96LxuhEyq20yBwPimcco8SHlVY4n1y1lykH1WBL6Wh52H7GD1057qAM6HEbK76bXgkbyUgIdgn9'
    b'W9OyNhGyZKnPGwXofIWS5O1ms+cfTfLv9yib1etWsaoanmHJMhJ7tEzb5oUPlAvKrYFbCNUk6P+hNVUdbbJcjCj1tEP0px+4Ohhz'
    b'cxia1/5gFsFlye/WUxM6QQXkCGozwpT4CgYtCDSIITIG/xDqZgMyNg/BjhCKtu5G3+16qf/JO4WIs6ApFr079U6fbzIQso5x0RDe'
    b'HhtLsFP/PhMbsCfn/BJOSrzYquCZGoUnzx9Rsu2IQ/2Gh6XYPIfQY0dOyHeZr7cV08tteZXHG/IJ63SEbLRNRaKvL3ShSzo+Fy6i'
    b'zIWmcNTioihngC+KvubragHaz5JL3B91XmMsMLK3KaWcZEJ/87kCWILZgcRs1/W3zz/Ciy3GA0x8OQJMPA28tNL31UjE5EjFxPTk'
    b'APuWMgwBLR1pdMzNjd+mplSOApXLO87+MZwZ03jHo9+wV31E3vQSUB/+9lxzL9s3Noo/bFzgXJunui8HIx44v5DBSQTawCYABrVE'
    b'gXE+1UP/zs9EW95/X+YxXGfipLWdJdE0YyZjrwsC5fkP+DzErNPOOrcnEcJttsbatHUbT+MIsYXPOzh/TPcXAS7lpVchms3insAo'
    b'2lvD2WGtEiRJVfauOB97ziqQGbf9qiKbgD1GamaEpIyM2CnVi5cdhQeTA5cTtdS6EnAy35yB9TS0tz0WVF7uFVnKLgkObbFWI6vn'
    b'1B4GGZXQKE4N+3choP2BTfcp0/RrNSiUKFcR2QyibTU10ndvPWqaJk0CTkA0BCfEZWF66nJEo2im7EJWETJcqzqLqg/vZ5pmsMDH'
    b'k/F4f9ChvZN1FF8wVY9Lt1vsdpqJHvfhgnwJvTRqx5NsTtXdtWz5+3yWbLijhsdvUlmR+ijLueebYv78o7TwLgaaR0ZKDrFAGqeG'
    b'FAGV1VJiNKvfBZP0PJELK04BdA5lwu1Htuq6TvZ2ORafnIXCxw/+/Wz5S09afNlzqtncDw4S6mIJEpTglGC805++LOQmn39HmBDv'
    b'0Z/m+dEHeYX3rvEN7iV73jKtc52inUHUbAmeiufXURPs9RRosvAWGzRhbISucYGobVL6dAKJ2811SgZr5vCxH2qWuumMiJ70BpPK'
    b'TahhQru4dL73UdpHU6zdMFYv1Fn8vUgHCpyrsr5MiWZmPAXMykmw/eokoW/dYIcl4MK1mc8pcMVEweTBSK+dVfrDlEseeGCDXIwn'
    b'KH5MqJkp4GWUWBI1iJcixtasHFhR0yT8hqdogORtKLEcJa4h6xeWyCMHDGk9jcOM+54fp7zBgXXzNn+a+240dX0N7w1eeNA/LVpO'
    b'4kOOqoNGE8HrFjv96Un+oDaul7yO0v758vOoeOJn9SjVeF6PRvOmGQ74XSl4R8FFran48D/Ole9ytouq8xbLM4F1RZ2gBFaLwCGe'
    b'sxj/pDpC+8x+WlTQPcG6CPkdOTJUM04JS3qFkgGs5JKngGAdOvyErifZdZVBxKeL8ji1zWVtpWFuwVb3v69eLMhjMriLch7zKLTo'
    b'6fqgkEaBEipk94mxIz3gBi2tBa81aQTsCIzFGYQ3EDl27msGr1Z5aS0I3o66SdGx2V8+U2SBvJ0tBUdqXHmLoPFbIRmGOl/bBjjN'
    b'QsgjMNGPscrIkBkl1VaUZSCK32hYkiZZe0nfkZHGMcFJBh/gjinA2JxqRTiQatOmuoDQhGS8GwEvZS0rsaeY+U77NdCDz7bhk5jc'
    b'Z2dci+AYhcw6GGEWQZpBFW15DcPlvNVbXOl2PAYXeePNoMCiRPiBA7FTm1v2CMmwI1t0te/vYoA1ps7wQh2pw0UOGx2psQDnIgC5'
    b'dTFJceqZoyBHsiVC2N7qvLaJmaf8vl6gfkygBWkC/EAnjNAN+VeyryGT44dk+Z1VjEwkLOkcpKzkM/3bGsQVcemP05QIOMnxPHjz'
    b'un4XUqWeXcsiEyv0+PpiYMwTwmUerZAH2EwEySMi32TgnGmGeUeB11ueqieciEy0qRSpLP1y9dIkBQRhYnzhjsQunLvmCpYGHRnp'
    b'miqMHhmVgj4o/jsL5RDMzcvAVzNdlh2dXyetddYgNj39l/yr6SDDp1AGMkhiQQFZ2ewMEwV5jhISXDAI5MOj1VM4Oh0rpYbK4Zjh'
    b'fMhfvYLMZPigRgk3jSsne0RN59mNhLPvCOF8zbGjDrezguZ4EqMsex3kLl47QROMXOXut+F9jCXfJIbRPOM6cVDoUMRF7fewKjNZ'
    b'MHsECk4WSY93Bcc7h2kn1ets8PFZWiba5PEis57iMHXEEVj+E10kfVPuC73En4mwTCmiZUBCBUJ/KzjB+QAEcf6O0GL4DixQIC91'
    b'Xv0+Pg2BIhRPUjzFC87lOW2OvZBSIfvMwdD+y3GPKuVTBqx1Hqp7dyQFuIYE2UVedFwl1wE5WzYP4JXV+XxjQXFbHjKrE5PWbFax'
    b'b0/PJ8GUKjrihlpMiSk/ebSOQjbsT1T10QEPYl8/39nns1ZgBuieEuxXNDqnWsem+qSaB08npjcjkMtNt2Un1U+X/52sDnAM7AJ8'
    b'bo9q8x/WqR79FVUjg5dtunnT52os3Yev7qdFEKeMrsnzFH8JvDAddFAzpsDkvhMWs5DNriHBi4k0tKRQo0EFXYaukmYe5BFNIyCz'
    b'ARQbqB4kTxOryb7fobIdiHrBckcQ3cEUq5t+uwhvMUD5wVlVn8XsmcV6nIN3AMy9jNWaJQ+5Yl8aUx5WDB+f79SzOM83YAU+3kr0'
    b'UPWZyT/RdRScOd7V0PaA1P4OZqAm7/PfraVYQ3OYqGUyh7WLvSmvmWSDY3dIXiIt+D6vdmffIxVw9zuX3nx7GFCoZ0iu1Tvatsw2'
    b'yV3YxrO27kHkpT1kgoRcYfehBiPgp+GGSbxTabGbMEjAHRI3Ev3lmmvZMDE+rEq2ncuaptQqafi5WEb9cby+++77LraKUzIeUzGp'
    b'QIV+ZAFOgY4+8kQB2cvJ71dBRArDizJVyMC13oOkfE2vlF8XHsePGq/a2TVHsEeCfKbtyC/D/mGjLNrCcCu/g8ME+uKpu9CGTBJM'
    b'ecMscyebNypEoathGU97LGM/uh7Twb+Kshvi5U8M1M60EgRaVGzuEwJPptuoabvfSmN9JUg+70XypVVXNtGFn0FYU1FlJclslzo0'
    b'CJQQ0qfJpcLh/g5Mpw85dyINOTsRhknfpU264GIh2Wwnu+8CP5bHcag1XPDCCZ7+hYXworrKmdNnnaO/PXI+UMvC7RBXUdnrpQ4/'
    b'Gj/xGV9ZI/7goOorEl2vWtVyUwJ/WO9s6XOYCQzxn71ZWCpWgqn7LsaGEELVstOdVo+cXye8sXnbI3W+sWVp1nO+4KtnKfN5lks8'
    b'3yWLePfFnLwGwemzwNcVw8PyGKza/Jfp5jI2jZi6o09j51HuIlGCMB/CGkAFBOPl2ait8mSbcBgOg2EloYt5MOnN/hkXdHvtKqj5'
    b'ZjVauDsuPeeoomO2AxynOXC/iSMll+Hv0y70857SO821FqcSmCRdE31Qju3gcSHuZ++Pu86+0tm6DGs4KkLsmTfp6tdgvwh6bAx6'
    b'SOEW2pqt05Mms8e1kiA1+s87tUrB0iPDftjH4sXu4KFWqo+qAx8i89059XJUDeqDzpVqVkS89Zt0tCrDc4+Y7+6aEvSONftDPwOu'
    b'G7oJVVSaa0ITkqw1M+NPhb0G/lz/RwdF5+Na8vA6lGVL6cn74obfWD2a+KEW8WOa0YAcFYJoueuwxN+DMIfH9JJxpunQolP8ngMr'
    b'eB+I7ZcqNVVyWj4AeTHviXDHBwyCc5sv8xHZZj15S8w7QHRo/Rw6FVcLi6StgEo+xy1TTUwJu1ZHfunyt/D/93ucIdDkm/UJ/Jvn'
    b'41KiAFWIB56I4tlyy7NWoBwHhUJ/TGMZm4gxSZlmmHnxfkRUgVcsTkNIGhrtm7hYKx899d3JdiSB89Jt3FN7P8RYXmznIlWYvuVB'
    b'awjwISx/xchMlQRLeKTDnzBuYYxrO2WKvoGjR9UiXfTYB/hl5lv2rWQ8P5RVPyR+fmXSbx378rPkvWKxuUygCJZOfFyqNu6M1IAh'
    b'4cdHEtUJBhqxXlcz4M62bllgU81+j7jxoLMhvf7TJJL8sEQiTyoiBZzo0uN0cXXph7hSBUSDtOQZkoaQkTLUWfKLLoYORo/YLQ34'
    b'lvKC/mLIoL22yJ0b/hC8vpjVfCRuP7yJl22wzfYKmrbEcqVemz2V+jupg4zhf7alH+iBjGmt2YntpuhqIScXX2hPPWpNiV2n3TGR'
    b'BEhuPoaxUHKOIm0SmUlWpN8NOHR4N0cyxYy042MQPOuHVX/z9nWIWnCESxOueDeWtLUezwkJsc8s1+4WALU3hhyg7xDtKALsvwO8'
    b'4KzOHFEVwobKWI45fpDt6G2R8Qp3M4HoymuqZj+LWrtKMrUI+iZQ2T1Uc1Of3FTHjhOM/wrZFujHxVDDB3T1On5RaXiBIg/7ePtX'
    b'/IG+XNn4P43SqbCxN6EUOvuLl+8b7cb6U4rS2sNzTKk7OxAzPKq9VnHFhhPVGehGVkoRvboLA/ZzQKTUx1rQp2tk3Ob4YQOC9W5J'
    b'QffjP5musx450tGfUB+KwiA5hwpPqy6ae4sp5DUAQM1PngucNmsTY8JfIXJhoU+iae272x9h853inK11t+cTVWKZ9kpQ9FNDSBmC'
    b'ICM5Xi8b/Lsrt2l9QXupXjX253oLAynfsh5rHCa9uFcxqJWg+XRtMrgBaedFfS4DszQYao5gNGZa3DiljcdnI80lQx32+usmpi02'
    b'PE9b6Bm8qiVA7sA/rQvl6B8hy6VOwsigJlelj/XuF4px1XobXvNrlzGx4eD+gtG9PVngIobV/K/BMrbjwJCHxz5B0fftX4Io/tO2'
    b'mrms02q77zmLTM5jMBZx+So36NdmLE2cl5lN2pOLOFoY4bZHL8jSS5lkEvDLEZ94T+vU6883fLm5zStuiG8fxKmq6vtj4/mgCUtC'
    b'Qh7L7/dR8SeRTu/f5ufPA9ibL3pe0GQmYSxUqETMa8F6TBjvtBrEzBLPsT4TGN7yP2W3b3jN82CkWQTJDm8Rv5UlIPS+HPvNYCCD'
    b'9/x+n8TqQ3uiIBE2Ks2N91yI0qAFtCEEsHs+32+a1l3I+JZBN1d0EBTEsVD6wb5Qb+qzft3Ji0P0MFqpdYX6JWkU2lMNdYNvqAPP'
    b'G8OAZDyPvrmrSdQIMkdGOgp/5FB40mCFxpHd1NAv037Vjr7SFxtnPQlyRXmTIRG/YGjLYJX8caiiWPHXRNi/48qK24wQhhqdddPU'
    b'1ZbDaeBsOxddrXvLL/go7j0JSBxtsGCazJALLzVVFqj75fJWpQkxHntZujNDp3bciZNY0DXz6inmi8QGDAwEqpGruLw9ZsJCMHQF'
    b'3ebLaIZU5VOlBj6gEPrS0zf5TnscSmSBCFM1Kgcz+CvB2ZhGBgf/ET5gLqOfLJgV4dR+ZIRleMrFkBC8UXFmwoAKmgl5eGKcGf53'
    b'eWR+MKKHjQFLwsD1JJsNY5HBSLDJpGp/B2Mj+AN/puKtIgl+wE4sYAKh5+QdOdcyquxOOMk3mzVzvNlEvfdknFu2TFEsqSlqoqbd'
    b'ln2tt0qW7P4H/MA6bGa4jyC+88pi61qpgCTRVn+DvDjWpIb3o9YQi6UaNDQXfp/4LWlOxtNX3Q2CEuN6klIRQ+MWnI+kwalHubkZ'
    b'78reQzE8Nru/GibBz1H8OAOrMpUGO09FyTBGXYVZgi8iZGx/TBSjwjD1jf0ZOpyeauaoPfs/pwp98MfpdBZY4skK54Q0S48DaSmv'
    b'3gjcQeLwUuycQ4NrQZXL+k+NU365nIVKTPfvKsqs82rW7zdOI19Za9eiPxyWzA5Uj23S0pUIn475pOXIgPN5EWt5NlLnWWuINI8C'
    b'Ghr2E8p7JDzqfWv7KiVCT9RKAmH7g0H1WTFeIt9/QIUbmLtoi4N4VVvuBwrSAdKeWs0h0x3xXjLVYs2qH4y0wHuK5ZonC359m9c6'
    b'CZ6O/zeNPA5kZ4ZpdO/SuZ+JKzlnRQW1IRCH+wh5jc8lAjzGAit4kso7EXaBKEL/NGli2kneyqChQz9BaWoXq70TrL/dV5W68tx2'
    b'lWoIj39vag/i23kL6t6O692hmqRAqw6MGUa29hZPgpPadylQcgRg4APgkg/a0bQc/lyPDh/VtWWePrzqBj/HvK9daZu+rF7xEQSe'
    b'Lojm4u74vn3bc+RQOog9WxYt28jH0Qgc/05J22py/Hwg5V2z0vlKLxpwv+G9lUb5NPPr65pDbMuoR5GPYzZfU40tH4vkLSt2fbI0'
    b'EtLl1edcB3RrJkOeKa9GBybMSXwpYPvKpPZPD+MHa7jooK39vwaXW0GvW6IEXK+n86JvS7lbb1Nvp1LT86KvfOKmelcOvQc/Iyhc'
    b'1u5S39/eV28eBc+dOLq47prs50qm6GgrHnG0InyOP89EugRdZ5bPbU6piQ0Xh0u1qqgJy2IB7iL5//5dVANu0FGAahJtPApr+R/G'
    b'5GfADz/KWBR6xMmnvhvRVY8GOLIxwA1wSyrDbVx2BGM3HTgGP9EHjUfDgG8Igi8J2OcHEnJL3dnWEQf40F6Rhb1317bevFAM/LU9'
    b'9AYyvj9DGC+XdQ8iFohEnWMLj5HEfO/0+OGmvA3S2sTwKFjkcewTsrU19/Sn0I/5LQVwq0Pzv8NjKCr6/lZ9qHVnzq7Gp4UWn+o4'
    b'cByjDws6vn/jtvugz5pLj3D4n6H0F6FmVBActx+32+WMF9llmBLCkCP1esmXoafvtcGvx8l3XWpvrNRHIavnv4p/gmUtCFxQQTUV'
    b'P66cHhZbugeB3ecCjL+lPc6yIoehZzZYaJY42twUrxYInD9/5K1wQkZUEDQlOR3SHIeA0TWuoDUVLYgiBvGGQ31JXw6Z+G5Zzmv4'
    b'umAxcdMDhr4cJGl/dEQ7COgn7oN3TuN+tRlvwunNt5TsFNyzNYhMtmwGdk59ZChKmVGYAkyQC9LwRftBgaAZkHiNlZ1/Ccc0f4KG'
    b'lIXyc2XOopeEyzSWSZIa3u1ARh8RKiw4GRyt4sah2AzUS3mackI8jGpAmEn/YKIocUkIe3ANTqBd72+F466dOdnsYrayOGs6aDdW'
    b'zxsuSnmJrHbFSf7wtjXxve5wmbzvosOzDo7MKjrEa9wo0MWn1k5FL80Cfz7yURCAxhpaHWtHvqA/N9y7qp4CG9Pzzq8KaeE26+jJ'
    b'//o19tftEa1mCtaIxnAOWvS4VxmaSVqtONNzq2pyrwQ7Nyj760KayH8GPXFwEryUNCh3OR+jG61DInu1hTvBVsv2KkdGTOhUM7Yu'
    b'SYFI1DZjoFSG/CORUgzI6YtpRTxgxQ9PhkE+Ut5+QHpACQ0tJbnmBpa4iiyQle1Ji4ZwTM4viW/PLvuSTy/kU8gvSou0mcRWrCE+'
    b'jcQz9Y3msz/p/9sXsw7dArkxVAWFAb2adI3CnPhCVoAxyBI7BDlKeXSW487uZ8iD1rvpZbkMJWUS5GeROEgABWTPiKeZdjI/gYs6'
    b'S4/1Xl/T8KjyJdvXoLPXAd0y9f87kWmauRRUluyc9zcx+3E7OPcY7NzijeO0u5NWcbzslqu6Mb5HF208gNyPOJE9fMCwkGHvOvMu'
    b'DXkYzVxOkbv5bJxhRTGVUnWlVONH2UCJH3kFidvlEg1mW+L6CrGYFb9WBEFf05Y2ZCJMWo/vtiNZuC7kysxfKfNRZ5FSZPE9rsOX'
    b'HtpcvA78PkfyTerJYcrmJHuThXs2IYy+3JTvtaqyHP7/8ITrtMP8i6OExN9GM+AIuSlrMBZ4eoMbmGCCkfB9o0AFIcSKHTKn/VD3'
    b'WyG55iVnRwU5fPjXwwwAHq5zRSPcDn6v3xylJArSceHmAkP99UBfP7zOyn/zD3Rx7dORbo+CsH827locDWVSCrwU/OhHR9vpxTQP'
    b'WLI8ilh39KG9FyAMOA1JZmbds0yCReawR7mEoKH71yorxcPVBICYvESscMM3arv5c+s++ICND35dFn5kBsqc6FeHEwa8zuJdjQjE'
    b'fozXbl2hGNX+N43umkwT9aiyFiqE+eToUroFhxmVveoGb4Q4DRblDSqDnSaDhP+WiFsDJswHg/2Bssltd2gq2h0iW0W2wxU2bsLq'
    b'q8XJDOL4Ia0zTjzEpELmInQzAhtcQ20MC8/I5manz7VgLHaAgCKK9FrzC08XtUyIWZJDIePo+sUh8j+zr8Wo+hxlEN2q9eoG4inW'
    b'q8far69jLyDJ0Adk4Cblm1UrhiUNIQC3KlKg8KZ6Z280n/qPIhn5lyYCQI4C4wulRz5ChwRf2bhG8iMX2f3TvxWotEPVOFkP87Bh'
    b'D3SzGcz/UPi3ViE1ZQCF6GV1LPqAqrfiz9+Xrsi/gHxbAY2zwHHrG2rKM2ZrKbHOE00yyOUUwqiF6cWoCpIt48GuxlPyLz52qP8s'
    b'AqL6yPqwO1QCO6meA+LfF7Idb4OLD+zVp9asKsZ3K2DR4d4GDuub43+omFUx4DtGMxHyW3yyLEVPBqhorN+4y32aKRTBljxHCpOQ'
    b'5T0o4zHwwgfsInJY4QOEQ+IeIFEUAYYv7vBB/VMgFYKdlq/Y/J8sfld1zmp26n2tT9FOjqGDrp8sXZXwzVHEiyH0b9Z2E4qpn8oY'
    b'UKFfCvsviCMslEwSL2HKLrWCFk4RES7r1DafiOc/kXlH92m24TpDPAnOkfYsWYeVry89F+ZWr2djxOuIErBWtzW/5gtlttprty/I'
    b'k+UHTLWfWWaHWd59//8tCoPTz4cG3+e4UorCEIhF3BF33nsCWA1VbYm86vxxpdnz1rIZpEqf7sYfa1vURfMxcxpSEhLyHugxesEp'
    b'jlSjkEkWul79/s9sSwkchymg3uZyREi+G6UzNTjaLvqlRm6E9yPEzE33ODri0BN3LicRH6DNZGqLvmPGB9zvK9DU+akHNCD5XwXK'
    b'kC7HnLleDOg9I5pC9Dqgezx3FfesvRI7ATSgOxEFAd88Wso4j7U0WE+pxxo/afrLy5xpNw4EPLLzlG1KMFliSdqeXGZwFv2G9vz/'
    b'H7cr4Fdv4/sKaLujM1DHVd3VdqucCYgQ2/t5XumAFrItIXZQoiKnF7DyUQEJ88jRSDcpa/a4vBLACz5mbRoeBDI7LfGIiNKwgvJf'
    b'hUj4r+J+Ws8XRh1Rgmiy+mr2iQmNcEbhyrWPSvW//dBwVVqyQ5Kbg7LOK6WniQjXpEu14xCexPeXevDgKgzNk4O2AOBnWXrnGdDI'
    b'0/3XOSRtoGdgBwQJmWqTBCz8/O1POW7bTJr0paBKHfExbJlqXoTiQlwRg37/qc5Hq1TAVzbiO78vV1B7k25/dMmjK8OwMPrsvLdR'
    b'7IFW4GsKxvjQopMZfiSkPBNyWxkgXH3rd3O4iGkxBr3+vPBNZmDP8OAqDKuU75Raqix6ti1N8qW0usFM9JzUsB239m9lObOyCsTc'
    b'pUtWMsyKs2tPhMGJ/5VW9ffLDk2BDAdsL3CNJW2dwYBRJrholz0fLrlDN0KeEp1D4FnlAKbVuOT1zXXkwBcSPbrOJh6yT+v/RoZV'
    b'P3uCrxGXbCMnVMmVzNKg/V/NQfuwHQBld1+5Q+nTX29PJxdX3OmbZPq7q3mso/Hz0RCOv3yZ+0psRNVwxmiCUuBQNU9KRTqYpRxJ'
    b'd7Hw6XPrdcKMyBgM8P/qDITiRrok5EXR8f3s9U3xIMBHIobvTzAqfG+pgWT6su41aaSQp/4fOoPHtNFOnSrp3M3HffSZ63XX7L48'
    b'vP/rP6hLgGR080VaUHCh4QHcnu8fsut6Z9/k0hNaT+m9dhe7YvCDb6n5bwjKdRlS8i4amYc7YmBiTSjTkdT/+L7BTpZ0yA4hmbix'
    b'gyfEu49Z0ovqLZALSDxTCajYql1DLKik5/YtW/LUdBmmkhdL96IkZdFOOzrRk9snSmEHh/hl3JahIoGkTf1v3zOfZmNyVV/ngrkA'
    b'r4W13au/y9ylP+ZA8keRzQ+tw8aXA9QFRaejvlB8Pn4vtbunMyQn9keDSJPcPjfNCdYM3Sk48a7Lw+yMzM97Ezx5+DPsEptC0dB1'
    b'vHppCXpo+iiWlPFuwPQBvJzrRwE9wZFxsFM/QjrOn38G30XWsm49DvqbvKqGY4chDL30/VgECxr+p6+wIP88XphnUOZ6jn++OX1o'
    b'efDfD5+4V/ZnwFFHESS/63yl9nu7sJGx0/MP8RZ0Vim+luqOY1SZw8g9QrMeoNpN4UHKyhZw/kZjrhHX2pH+rmCy3UymyII2W4Wg'
    b'ARguz/Tq2BQ1HjN7cDpqhNfcCnQ3B7d5nMSUlDg/bzynvE8W+Ke8E3BHs7GkGyr/51/cQuVMXjdShelVuzVW4PNOfsfBwKDlgOdv'
    b'nXpVIW+1gOUZTImX2NxZ64f1TpOvOupEiWp7vzm013lMJcP0r8WYOLp8FXC5qO2/zwFVCxYpaTFo+I0G5baZ73teBlkobRAtiqJx'
    b'AHA1C/WdBOO/Abns0HWGcKLZ+Nc49xBh7gsMCSgSM1nBvCOG4VAzxBqHxH/JRGzDDUe9sN6dhHFEOr4SlA8FZV+kWvNruqjXxd0G'
    b'JKDMl8oWEh5XbHnm759r37ywATEfncdkVoSMB2i2B+zgFPwO/p5qZWGljkazvtJn2jEza1zE6Wr++27b7zKjhpTtjtd607Yfngsn'
    b'ueVZY1Ovy95zn1GLAvOLgYTv8mIAQ6jTs4S+WJPZ6krRByviP5L9x3QECJLmG48ShNDDQQt3Bc2tNOyfsnbgs4vnQaT37Sc4k4Jr'
    b'I9EG2uOOFCmq0G/ojAXEb9eL2y83Dej6ylF2bfbpShqjP7BAt/hYUkBMqH4wpubuSzk0EiwqFloyR2fqhU9/qWDf0GTjRUvkAHlu'
    b'BQKeWQC2IycL7dNarL8fOQFraD68jEKEuFTb5xUajAPv4dNeG/SPLib+T9LyCEl7pZRERg6N8xIA3u9QwUj3q7L89PlduhomNOqP'
    b'vvlro67FGpOcabpjKyxxhiGggplQQ6/BXN0655bY06ysqe5L5ZM34xSzURSix0ybLD6gEYFDAx9ARimy4ohe4OikB1Xr+72RubHf'
    b'fzTVhumwSFAlejIEpc7pWapBEhT3pIUY4J0/ur0R6b6A7ry4R1RAOshg0ctB3B+t82Foi/8dNGAH6AdUQ4NromvbJ9kZTOESFusV'
    b'6uybHufNc8/ZSWbJmVrJbvuTAWQVhheEWXl3qz3Q+WJ6Z/sz2AFBNx9xvuq/4RfRJxM0oHpzxe6paJg3q9/ri6Js/LLo1s+8L6yy'
    b'f4rx4mpq0IlC3TvqIKcrCFcRU7zsRh9L0BCSxvOfnHsAc4n1GXHcbP3KNdxclGS37ufizx2+uzlrjiXoEz+BHdN5N/jSCBhx29Eg'
    b'lWQgO1de2ANzRCke3qFN+yqVmnYSwZYruZVHCVvlB2P0/zuR4QO2tgNfqgi7XVmng389DaM+4sDBZ9fN6hUoD5PdCZNB2mqyW6+K'
    b'8lGDFE4GVzzPwSlqkDpJtXTtxMINybVhGACM6RXUh8kTMn7Yl+N/Bp8ZmIE07n6u3ahCLY4mAlWsBHwKkKRIfNd50qx3tCyF2684'
    b'tbd7IXdo4yrslgbW1pUfZAU/dEJKzPdjc4xUWI3+LYak/w8rVBCiK8dvZKbBNFra9RQb6LymDjdMQLBOXLOESTIqm/2DQdhenuot'
    b'onbIEn4F0rynCv4F5WiMePHsfPRVfrnQ2MQRH1vJLqFD2f+VEH1dvwEh3O6Cbx3CWfSb8aitG/w9zOdE/oh5hQIB9bkMRQ/bLxRF'
    b'ePygfU1HWy7MvJayYEJ+RpmEz0UOqXmTxJU34X+/DR5ED2rpq9sxks+Mst3OVljToG3N0UKcKxWuhaRBa+MecxodtoUOscDw7YVk'
    b'pKalyPOdPC15xZjxaP0fULCdbXeOBbgAhL5XM8VklYW5kuH1Ga7Oss6hChqPSzwbEyARC2rgZimT5N7Zp/GuOBbYHuuvoctvejb9'
    b'2MwVnj2T3SEhD6uVwcayVhWhhxTvx3lsLL6ekefOBZQyT4dDsSTh5Z8ifciFdV2OidGa3wkGDfmJZ8e4pOi/40qiLLKQReV7Wv25'
    b'54GDg6PAilOxN66NBqh3g/RcoDUxe8oLqGebmWtwRxaP2VN2xMt39ZvgHdGcAO0YyhIe0/b+/vrRvCyAv/8UTQ27PWd+6Ma3fOfl'
    b'ob+5xVN9uvuEYlEkivMqcdOITJ2zP/UCSs6/i1fsncDlghdxLwWPQTHzRC8OzToLaAeQpfWapfVqINhwt68+J+3fzsqFxHWXePFM'
    b'HNSX18YBHJSXVhBImGtXf/cJ3PXbYclXz7xn50yKV7YyoxC14y8u5jvNLWE0D/wcGTmAJRfJ4zEKmVq3N8HDOZ/FsqT79bsDEhME'
    b'hJ/oR51ZMQASILfPJGtlAYmf3n+oNkdSPCFhMt7+q28A5r27HCKUxzCmWixKYLrmXhXa5FvP/6pX0baiSuRITYD67dqj46ERAPDX'
    b'Bk3jy3UsrfgBH2IBqLoTPbm73duat2J8Y0eTFxVNn9TtsyJHz3LhtZYUFEcsEkFBNHRbOIObxN1DVau0AIzIkIeTxi8EuPp6E5gg'
    b'31ysagbvPIdnpdfGuOjy929qadmjzxGN2sDRZFs2wl83v/waSYTYDHMmWkHTF4ejaumpWikQhJg218eIOM1S9FSKaK8DOqFFhVYr'
    b'KyVsQs6yrtLqJ47lXabXzDjxfn+/4KmnQCty8Ur+TyZ++sM1/a5XoGkJBlTzAyfC2SUY7XYlvuR58s83GaraYaM7n/wGV6E/F9gS'
    b'2iQBiR2fsQSIiHZRBMSbfYHn+/XDbdd0TLdo73DFjTOfQ80nDQof0qja/jMU5GcjbmXcLz5rdU3XbTNXZMX6zAHEsGtXx8PRUyja'
    b'jTj78jjrJdX6+5LA4EeEy96NHVgnl9Qf/Xkg7Swu3oIw3SJtwIX1V7y3wpwf/1Rxy2uwSp8QKuLSSVlhaocVdqn2NsLnr5WprXjL'
    b'nWT3MUwirjZc3qNzhIY4OYewHPbtkCNaVSWdS3j5bo6zGEwGD4hypucZqTzqHEo3CTxChz3zG9i8izd8tDB4jloj+lDIDFUSmQI5'
    b'YGRljeSQf1Iklk/zagUtqVGw0FhK5fH2DGazxzTNCqC9UBRx3PxKU3+0dDfBInti5cbMJcbwwEIjr2+rjYTj2/R8kl79nW1dSHPd'
    b'IMe3wQ65rK/bQe1Fld+lJZV8eI/+iit7xU5riW0WLiqCKbhwybO8PoCpJMvZ+aC1n+MVFYBk0ijjhvDpHN8LmoGt06+Bu/MBwBWq'
    b'ionZ3rvXbWbxj0dkAT2iyHIxLLW/YgLkYOkPx0Vih9bhC91J+hrXii3QsClMwsb1CeYOs92J4DD+ghufYvDH19ct2/3eb2X+vBfW'
    b'o9cRzdGK2gKKe7Z0Xiv8XwSdYdsB5nWu938LADGy7TXysuFqmz+DoJHghDi/BFFb5ILTGuo5cGNDA2QzhkxX+CgtT/JV2O8aGRwR'
    b'Ck6pm6LGBET7RaLUAHM4DjXHBgyOjM+Kq/3JOp4Y6O3LhkZGBHH1sXbpqp4Ro+aWemOoDbSBU2wMYWMHELcRga9UfWqfhoxIpUla'
    b'P79zcQ7hbGVvmvkR2zu+W9rNXIT6P0mGr64N0HNoifOnqd5PHjHZGyf9TqVwgw1iAMIKI9arfcEvN3Mxu0SaE7JlIb1LacbO7o+i'
    b'5r2aqTdhqwOD9UNWWXmhwedVkyzg2GWc+W43v/8npyNY3ErOTHS4dI59t3OV3WG+pC6GGbPPM7roztJNsD7jaZ/qCSq3UeWpJzlN'
    b'7Z0xxppeMLbZ5/EE68maO47YunXrt7dt2/aM6Y/efPM/dDVMJby59T98mXLvvvvuj0Q/Mf1A9M+dpW9QR+m+HnZyJfAMKvMvVMcP'
    b'RW/4+C9//OMf/46zTCyk4b9dmrqc4d9AmxYRg/KiPSvhqz3qjCvFmkxQmWJ3/tR5z8kMYFmN8Y0cRoXy6cqQgFhZUoV2zhAOhvKw'
    b'XdgVT3tudPLE4c0337xNTAMz/90777zz+TvvbCHGwEdirEq+IDCu8v+Ssuw2vWnTpiB+b9sWgU1+WrWuMhA6KruZOqib+Af6/wvu'
    b'11k6Qnn/QHRSFPeSiP+iX4n+pbNOHDy0huG7brPP0JuhNG29ZK/bVFVDRxD1M/wfBtgFnKFAMoTc0MNXXmOOVNOLwCPsOnWo7NZ2'
    b'L0F5COQZKphnPeoJlzViEON+U4xyoMSAiYl+XYWppXU8obx/R5lp4fIOZf9OdBNBAyEs9F+MXV0j0bUfVpmT3JPrTPdVSUAo3x+8'
    b'u23r33Lt6fuIOv6Bevjvuvg/kUJC7XWLmf09J3WFh/E7zFv7q2gByoejVcRuQUiIRwgyU/+6i6oQg2ONjSg1vqHKUXJV9hnKWTho'
    b'mDHzBahuNv6Nl2S1i7EZOwHxm8UtEzPUgDlEf5OYG+aBLCi6ahDf37XrDuX7hQVAonc8VIHB9yShAVMq/U9dtC1cJ4FdrrW5r64C'
    b'whrRwSQc9BtBwNDin4v+nega9VpI/ApNxUUnBmqn+2i/dIhOqgzxxuPikUpb4+k6m6zNY3eoFGR62Ijt9tyro85U3ohDAoX1GThD'
    b'zVw8Mm1zwGfigiXvdeaLGX7oN0Ljosdzc6Y+1Qkxxg9gEpjOjPc/RDdFlQWEhUAMS8xsf1VmXg8RzlCfz/+skxbBOeXZle7J9xHa'
    b'iCj97yogdF/YHP4B4eAy7/hUQP9/SPq04HqnkuAaN6id7qYdizcqzcIpP/aIXr0msT3ExIGOUCX3g6EDCaebKU+pHK7i6WUhoIdq'
    b'1ByURog7rL3JaHlU12gYTigN4bFJNBEahJgE7eF/uPdnPL5CdLLEVF0FhPL8KxF5U5nNPlVAabsQDj3U+cPSEOCvRH8s+lXpvroK'
    b'COX5EeVhfv3+B4ZBPhVAw1G6BFtxnZ/61MRA7Xel2zK+P133llGeDaJzKtfDkL1h5gK36jnXHhLQIvaUb07Uc8+O/UHlcJi6bK2B'
    b'mBGvdYoLofNoE+wd0HXLsVGHGAOhcFBM+03/95i/mpFS55cpH3kT8/57nyqgtBAQiVlVpussBPWIdr+5/T/+L5B+/01VAeHhxc+m'
    b'r1k8RzxfgjWb0yUBcXoShhlibnwcWJG5xJrvSQ+TmYVrKySc97Q15Ert2tp4eaiP7WFWQzZ2hKQVMxosJU1aRE9BKVz+MELG5feJ'
    b'OkpahjLKcw6XVb2Q4a5SmyUkZhPzfVGM0pOAUJ5mDeIXPhUwc5+erjMExP9s7s1boSwAVOZ/FfUgIGKY8ksY3/nP/OQnP/knPh1w'
    b'nl+UnvVvuj3rqEPtEmPhebtGx1IEtVF8edIUJiEVpQW3tLutdWdLnq6bSFGH8u0130QHzQponx4d6MYKvwiPg1b7VFdQ1r7pqGBo'
    b'H21dqpGwjOW4jl/2YV1veGvc5wBm5p4ERFlV1zHRj7Zv3/57kH5vTulJQKjOP3LxSlCZngQE/g3K81FJQJz84ebdv+3TAQuIo9PP'
    b'Gvf1a57Fp8cO1gCOWgtu2CnOQiJFkIKI2bqSDlKEwZ+hxae26a1ysY5wR8lU6C0LiSOVhvizDd0YtoOLFg4QEXorWV9hcOXfpJfV'
    b'cVGW8mCIOWr1i5eyfhJD0/UjIIDy7ZqeLQhGS/QRRD0pfbYEhAXTR+RNAoJn8+lAKwEh+gOfHjcw3N7i9nlBDDsj4pOY/ytq51t1'
    b'/jqCwsKAvWE+pRydrM7v6mHF5nHKmO8+VtnR3SbBe2Bwo5/6Qbf61MBQnRgmk30C9avZfRStYyIWcw0gIGDgg6IYz0MIDG/ock10'
    b'dNrRKer8u157apXpbYgxbV/4Vek5ZtgXGgWE8mzb+rd61gY7xZgA4bDajHqTnt3pAaX/i7Lqj9agfHSK2AuIxYrNjZXLK6tqAOT1'
    b'9dKKzb427Zk16CaL3YN949f1InqOwlsGElf1sMtQkrYYJQtmoX79Z0aDmBIQalrfIcJHAf0KCADDKi/elAwpfipiQ5fwh9DxByXm'
    b'/mWvLs4q048N4jSCys/xK7QKnw6oHuwtYYMgn373fF8jAgTEexpi0EbxQ1iTbAxoEvofDkzNgkP57/Sw5C5+O7krJBxY2Bgau3nt'
    b'o1Yay8hBN0pPH+vQPSY61u+YSC+B3bdOeMxGDMvVqUH6BRGe6yZaBcKDj5OMQPoQj0UlY4hBBEQzygwMIybN4sfbtv2lkytD5XsS'
    b'EEB5Dpae41qz1lKu0wLiKA5aPj0WmA5lEMZCVP5NMKx7dDo2hsVHkk2i3/BxTUAYJZvfp+az4QSjrRt+Ufvd24dHl6iSwSXBEpVw'
    b'Wdf9YtlIpPCF0G8Cylz0OdbQs6fGMgkFgs2ccDqu2WPpJ1GngEhQ+ZgGdX1Qz5ZulelHQLzhvLr2TEcoaztxzgLiRz41FqDXVztj'
    b'1m0/GjRptEXRFdsiYuGUjmfp1KJQCUp7Xue6+kaUgRaiMtgtUid8Jl17LKAXEgurSuoPoelmrGBrB+UlVHea8tzOMMOn0su/7pd/'
    b'kiGGTwX0ogjUed5lx9LTsl8B4VmDP6aX5jfjfcopzS7NRS99hmu4WGWoXD8CgkVacW2XOZOexUbM0Gr8nLhhj42BEs1YbWyH2yJh'
    b'C4o2Toem/6fRat3Tb/GpAkpbBn/QqVVlcPJRr4hydMAY68fPD0g3T3wHXkwYLHU8UDVohfLiasoGOg07W6tOvDaveRiBltIyxp7O'
    b'bUeLUPmxDDDTr4BQnj8yk+EOfUZ0WvRremfqsnDAQaqSO3wzVLZnAQGUb3OaXfHz4C2KfeSX/C9pDw1u2CMOAr5stKbMPpozIj0p'
    b'nT0197n90+OvT8NttU12205axpaq9gfatOtL06GVF4CNFHTjd4liCkbH8I3QS1zp0z1DdSA0Tlk4HGAY4lMzoOsc9Iuv7IsxSrCA'
    b'+CWzD3a/vlZRQCxLZZopGHrb1r9VXf/K2XuGe/xfU59nRk5WERC6NobIXaKW92ahEd6aLjLySDN2aAg67nXyDMQQZDrvp867D61X'
    b'x+MeChNAppLXo9r1k8obHpM6QhfFX5VcCUYSfqBYp5GGGlL9+7K06qW+4hdMPMy2sxS+JqrXDV2rCLbRr6F0LmDrPwFV6GWhd6pY'
    b'9iUgWC7O7MVR0S9NaBJMff6gipDpBE9bptkR6Ac+VQnKz1qOgxZU13w8iF1ijAyTGAhXlZg0LVLsqK2qXWJruOyO66o7zrNVGVz5'
    b'GFqcSh0upGs2aNhjCT3IBtsD0lCD5dr9hKfba+1hnZNmQB+BmY2zlsw7nZx81XH/nojVn1WAkEnkpJEBGgXChqOTxgbu/ZOfzxt0'
    b'XPr/sTuvHV3WDjGjkTQH4qc87lNdUQoEk4YW+1q5ao8d9CB36UVghOGhkht2z1v7q8xhS9+WTI5monNpCIIRJ3pLp5+xX/z+yJyR'
    b'0SfUhrAr7BdtdxJpZcP5bgmLtsNfnWeozKxb5Zk9ax/hTi3iGpVWhY4N9IBYdGMxlwVEzw5UqmOrJS9M3uAxqTQ+0EULgQ8RCk7H'
    b'/fssEtfX7WnD4YyMlohQBTPCFDDzdpU2qrZ6sJ0BvVeoThZ+IRBov6O7GGtQ6MGSG+onVpXo5buuVktQGYYJV0WU3YNUlZBZzseg'
    b'XktvokzFVJOOLAU/VRIOl5LgyMgYBtQWmWVLQY6OSmseyICoOhbRvs0vySGqGDpPFOxAdcBDjU983FN16hN4vBf7FVIeoWCt4bpe'
    b'5EalJUcV1MDjHm6kBWSHy1Jf+bFXvDhOxsuM2QW2MrWTJ9XucEyqNNOgvExfpi36Tz/66KN9ryvRtd8wnyThcLouzWQkYaY864ft'
    b'yx6hD8CyWAJxsJRWTP/Q+rJmwAvkXBqOiHaiRehYTHnqd2gXItJfdHJGRgG1CzoZ2ldaYcmiqkrOfsq3lPxug0SGqmyMTFA5AjWX'
    b'ZwCvqe0/6tOTC0vj8oPfIM2nK8M9f7MtAgPQAUvvo969i2EHY7cw6uh4tz7YQefBT2N855Ezhga1jS3uyDaLdniW4miagdNv/Hxg'
    b'4paBkZROJ3QsaRKdDJfNUP4InSCibNgdRD0tVxhr6GHXIRzEqGmtBi9jIKusyvPBDvNBLO0RFkhyrnG8nMeSHQ2isg0kY/5A7YJF'
    b'V/T8J5xEGustaEvJxvW6qGOkap2nDRJfdU2PXsTJwTBNaWJ3mIhQBpVge0SKhp2MluxR2Nf4Cums8hE5WMcz+rCxKEa/16XhRbpm'
    b'yiOaIZDQJiS4Jio6VUbvoK24k0Gtj01v9X+l/mMLCOc7/ccgydRjR+2gbPfqBrfR3eaH5Gtxol++GGvoBTDGS55hyWjJtns9OVGp'
    b'TOx5aFWuJBziZWOnYEoVu8UOGy3PimYIB+XBAYZANAx5RiYicMbcQG1ghTuTD9WmXtKROCTMohUrhPWbHa9mxHjoF6qHUIpcM63S'
    b'7GmR48SB3tovgZeRNufdoFOV1SlrD4dEF/SCiy3O9YJxkCKGBAIBwUPdF5o1BASS0teJcM1OQWl2+HTGhEMd05fRHP23gNoAHQ/2'
    b'h9Qu0Rbwftyl4yq1tSf0+2WfK5ym+oXqCg1FlIz3XKvjNn3zAnoRDdZav5yeDDLKz7itYX0GL9zMHlv76YgAabACKw1D0n77UBDy'
    b'C4HSkwtsxvjCnQi7tbXUKgGCQOeSofsqbQpN1O2U9gJTswHUdtE6tZ2eY0LqGhjuqYs6k4CYP0bJbrD0jBfjlwOTvuzTvWN6U54D'
    b'aAQWDleahYPqZ9+CCx52YEhKC3CONI8b6WHQVPw3Y9yh9uE2d8lDU9pHW89enUeTYD9YfCIeE63QbwLPIlxIT8Z2OpmeYjOoLLYM'
    b'ylEeIcRxxqZH8x56KRvMoOklXUWy+nRPcM9wyRoEAUGLALf6jXcasSpCIOkajPtQJ/c4f8NaD/3H1RWjJk5e4xO1J6Ml3DaYkUjD'
    b'ycNK67jFvvLgd/MxZZ0UUBoaKMx9GOGh9tSTgZv8KsvSgGj37szorEZn05tRgY2KRZw9EcfLnSR7O6jcUxY2eFgWKp/+M798xNfA'
    b'9hHSngai34wxZ4TuUtpu9zLMgWctYozBt9V3PG2tEYPjqiqzDMr3mm1Ye6amvrvQyaS/TrraaD+b8uI0SHuj3rTSGffs3Am1Awyo'
    b'lxRDA16ajxf1AXoKQKsySUsotAH9xxIdOxu550A9DEmt407bIRqWkrsM6VdE89eaPMZwx3N/6v31e72/P3FFGvxg9P/uVv4Kyo93'
    b'7lmEgdrEQf0mXmramp+ZuJ6YWmXoqE6ndo5wUL1Mqw4Ur2NeQC8JgyOSNF5ev0IiwR93i4h6INxnL7tHIEz+iyIEAD1K8YF0fWJb'
    b'fuh8YxmZar5DTEfwoAM6opGeowNyHMkjdBRK3+WsGApZ58NQsqXrvfLGrlh0JJTlCFOLOm721Ay3x+MWUql9tzWSZrSAXaQLbzK/'
    b'xAt8JGepDASLyhJQFKcXIvAs0DF8HvyRPvZ1fjO1OW3kfI95cF2THqPzmLCil1zG7EHfDSPkTQ8n6ADwYwiNwWP/CD+g49qHH37w'
    b'XX5baLTd7El571bbWS7CbrVM7aYnzcHt+qjbc7I5YIPoaAPJaAH34MmRqtAk+hESlGkup7owPiZ7BM5Rha1DedPQAq2i49DC94nR'
    b'i+FM1/iMGcMH31rf4wbfVr/xW1jaLMSVtkYUs2ZuW0wzrhcNZasE1RtrM5rac1+dXoYB8+kFpmhUyXCJkKjFT0F1rbLt4YjUz/Dg'
    b'NMOft3bRdS6a3sQbDx+qYvDKqB8MHcoCQN9ip70g97b7Jh5qHEgahtrU0Pa0VP1hc0jt2McZfjkZfSAJCUvcJHlxTGnem7Mn0Kio'
    b'1zaGaWOmGpnSdnnBV9ehhc6jhaR4EzPvJw89hg59p5f17gk+FO/fRsnjfFedmxGKvgy1JaY8GX4wtT4jlKHOPyImLrxz+4HqJQ5l'
    b'IRzcfs/r3rLmUBeSkGgy7LTci6AqCNtl4cD6i1iyS5p+k9awCUo7oD24BzrQ3FPp3jCQYQQdv01NxgiElPc09D4nsV9FCH59n65+'
    b'NMq70sx7Wb+nDY4S7Cq7XGkMOz7sd7s81cdQ53wSDj6y63e2OdQNhIRebmHgEXHEz6GvvTZsqGI35Tf4bwNSiv23JjJ1gPIkJ5lb'
    b'qqNRPVUDU3rEpdC5jSTREynt/ir7SGTMhN4dcTyeph04KaB0vgPf7ePU2+v3fgvuthHQE6xxpMV++1UHu27jrJT2vDjUj4DQveKp'
    b'S5hD6kidGtvvZc1hWNALZgr0sCVx8llHWKzvR52nPtX1ZY9Hi+Xioq6ebGpIb6WhSPO1de4J3xtenEtcP2owAiX7U/QBvbfkv3BK'
    b'zNbs0bjJ3y62t9NxlQUEq3m7fkvliQAt/mZXXRbtYa2oa/lm6Psn7YN6kubA989TmcMGDK0XTdjwYnEXJEbdxTln6wlqeMxNH0lD'
    b'GNffdnMezonwxEQ4Ndge3CMdoMEiREij5xOlVYENQw79J4hNy6hE8xV6H0wnsoBpp46xOQzvUP9v+RvhF1MMHxAYSmMTZwTyYrUD'
    b'tE1sC+SdYVtoBdWHH0TSGo7qej339P72zISkb52mMnHKy05Qs4BYBq6PyBLtLUk48CGswjHmb8vYnYBwgaFV/oZ7I+IAvNxqIxTy'
    b'OU872wNChsYa96Ljbhq277Whweo/fv6nVa4nh5tJg94B2uFT+CToeJZ35dmh49bQbuM339lMR5yPYmcp/d/jGakYHuq4xZoA2x60'
    b'DLhCutpS4T6vvDt0/bd17FlroP3oG+5q0SaJizqWu8yPPfTimctmDQUfIqlyfQUJTaCsKAUcvdmsztpWcYlGoHzNU2NsyxZTZwgR'
    b'EpyfPRRTwy4Hz0W1pee7nsa5qhMHH4TGfFBHQ+C7540AsdYQ4juKdojQ0MJuQy9v5kN9Dz8HHSN+iN4bBkE0OrwSF8H8On5oIXGg'
    b'WUhY62hehNdXWDfXlXwcyquSt3TaaStjFqCPwKY5ly2tyzMcfW8UTINRHZumNYpGDYFG6kas8e1M7cENI2wPTlvptCs+borMgn6v'
    b'ca8XXpw0Jv0+g5pLXfq9ePoexCR92FhGFWZehCAUvbWO7/ldYDh+tpmhgc6hZSAACAewUcdzLrPb59jUmf+hpekYsUac5zjfjrr1'
    b'e60o7V9BbNK+e3jVyVDogoVD8tVB6Hc1dGfMEvSRcKeOHbRKH4neZEepd6gFqnMLDU4NLWY/EhAWSjvoHoteLdL0m/EnWg69IQ1n'
    b'D+cQBsp/wkIj7Bj6/YD/s5BokYTdI27wbPI64zkc2XtkgfpeYsgN+k7LeSd6FmwEeKkWGpoZjWc9EoXbQOdf94zDFtdzyv8PqY63'
    b'/P6O6dop+nSstSEP3w1GRjBYaBAIpj9NbXqmikhkLAOnrqTB9hwTImMWoI+yBAbVkY+EcEhjQHqOvhZ6tYKusauVgNA1XvH1MF6G'
    b'7UFpTJl9iiDQb9Z/ICCOck5pBAohPz1Y6kXXuFfbzX8Ehn5Thl6zoZfz0IU4BAdhFCfPKhAAura0rZnein7ekzAs78tMTIyO0Az0'
    b'+wDpvDf/T9oBWuC0n8A0Ey7lGvFf4FmVViyuszayz50D6byvj0WF8RghpP8s2GMmgaHLUV13RbneXqDyGKn38WwWSKmtnSzuPWP0'
    b'oA9E4JdN/mhQIdXVIGoJRKu61rlXx1X2GQ8L2Jcxbe1eqJb6vcGMQdwAlrIzdj7tc1tshJueq59mBnY+R/hENC39xwsPp62LzXPx'
    b'SlvjumnwbVVkmEP1PS96Sfdbi2uv6mJGAV8BhBtMdxhh5tNJsF2ysMPrldkIhkosk07CcLXvv9hKDgOln38r96xzrHHBGNmwtb7S'
    b'tpftPHwDGzeDYc2soamVoTTaB++q7xDyfHPVkbTVT0ptjSjt8y/69DhCHys287VwKKac+IjNjNYrVMdiNd4THkpQJ046nyZjWDJK'
    b'6Xe5R0yxCFA/SaMHYhhBbxcqruokgAjnsZ+ksP0YMUm7VL5v95rnzQgt1VmGH6qHcfo1GrOFGsOvfeW6EFzOB8Oz4jERzNkwhQvE'
    b'ICuU/qmFIT01dAvGiQzTgm6fhQOGu5baja75HX8XDIUxzasjgpZ3GsPE9I6VlxWWBVPTSyud6/LuC+Go36+Jrpt5r5PPpwYG2obq'
    b'3CAqjOJ+/wjwNa20qIwRhhosnosxLZYEhAUGDDrQGJFGrzrwlUhLhlO043JjxUDGOcbUYYXXb5jhAu7BLndAybbkx/Jh0oo9RPU7'
    b'eQl+VGZq/U/GTY2hWzdMnVuPUPB1cBjCFnIDptO9HmwSZBGbk/yJ3Ls3bItowZRCpG3RO37U7xnGjmfXEeGHkRZGnyFgEsgvQkje'
    b'RFiQhrAirfSd1nOO9ChUgs6l2aJiqhMonff+Ec+gYy2GQl0DGxfvsFVbavuMGSMON7hNIoxhfNBkwOS4swZt4l414CdVd8NUKNC5'
    b'CLWvxlUMbZTGVB5aw3kRDFT4ROh3suIXTMn96T8CotAg9Jv9RAjfT96WjROm0rmIFK5jsSJV6dg9rtC40xby+g+jMkzBVrJS9JLX'
    b'pKCFNRjwLAyok+hKLcPv6VzSAhCGbYc+QOd3m5GLe2SoEO9BQtRJLaF7eYZvqvtl3UXDvfg+uf+O1+8Glb9LdYVvjAUCz5WExO5B'
    b'20/GiEAfk16l2DQY8u8zwSg1TyGq3uTf0DA0UGPG2zP5QxS2Ax3xpkQQ3FSDLOwEnBfBaDB1qOr6vdbq+wwnrQRdZ2PKo78N423O'
    b'WXUPQ6jqRXWmJ//7brMiyoNNBOGKXaGl9V/pz/n5jictpR10LystINJCK9KeTVpPp/IIBeWNRVlJ2NUJfQeMrK20hkvct7NlTArc'
    b'GzPvHr2AKGkT/N/TSgvoF2pAGPGouzDAAf3fwPjYY+RYNwD0m16XNLZxK3YWM/NiBAxbhSgECQ1W12jpCgxTKc8pX2OGmzE9r8uf'
    b'IACr60RAEFmro1U/3Y81nZOq4yWGHT4d4NnNUF01CL1zbAk8W2FL4ChCeCLECxuC/qM5oRUUa1n0LNhDiA/S96reZvg6zHgkrSHZ'
    b'sCAiYNfWTjJGEPrINDL8Cmb0DCLmtQdSSwE9MZqA6m1eebjGPWbD5jz6v8G9esN+CPpP8F2CmSYB8ZrL0/u3tMRbEGI4w0g3ozGb'
    b'KTHwxTBBxyQgML6J3+//CnUgDFykAR5+hDu63x/Dpc3pWfXcqPdc/0o3ZlIeZhUiapjKFVPRSttiDQg7xzN6B9h3kmPTXmdLwnDg'
    b'7wX8zVhkhXAq2oaegSM2lWIGJmPCoQ+N8Q9t4qaFQ9Iqomd1j9T3VFg7qN6X6X3N9Gm6LwkBmKQ5fgGu2zjzMOePloFRjPB4bYOY'
    b'qGEzxQizw7gzdi9XWXwzOI/HZhIQsfZBR8rAIAjLttsP6hz3wizHVQSWhVvslu46I5y7nuslF2kLbA5pKthJUb/vJ3rvkjBCm6p9'
    b'xyndJ7aZQ74GVLY17Ncxb+g8H6GGwSrLYE43hhh2KA2D3UEajrPWAtUNMzIVV8yi6BppDQFq9gyGVhoL0HAA2t88NGkF1ZfcvU+1'
    b'GsMjhDivfIzf70RTUF4ED2W4DtOqaCwz/AiagdagfGyDf83DjvWk67jdvf3+yNgByvOin6s8e1MMM0SndM9v+T3V2oOrPmwqdBRo'
    b'W9xDrKPwb2I3vJynL+c5zCA08ktJm1DDSA5WqMo0oKHFcFDd9MYwZoO9IkHpu83wMAvM29E12IxE3tAQnFxA55NhMJjXz8/K1b/3'
    b'8APtiqnKyqq78q63gAg3aTE004Lcw6etDIhK1zi/EAYMnXAg410Xz6b7wY7zVKtnGBSql2fEpyG+eXq/FgzXpdW8nWcoMhqghrFU'
    b'jZKxbjGlRcPx7yuowvo/DFWTYQSGsRnaA1B6TAXSy9KTOpn0+xku6GfDUEjpMDcaQDHzUYbS97h3T719+CMgIHTsKy6FyoWRVXWc'
    b'SDMh+r/TQ4/whNQ5Fp+RDwNgsasZWo7O4SJ/VvkGiv/YDbrGvdwL10cYWDAkhye0R/bQyBGfMtpDjYRGjL9CMctBQ3Ijuoyg0HHW'
    b'okLRoN2QUbljhajuhbUF2AkwdjYsOVcahr/TFigNTkQuR2/NECqGT/odAkL0MQbKyNgZDQKJEHoqmxawFdG1lIbH6UHug3M8A4TQ'
    b'8PO8FhUINqwurnu6OQFBmQSDqNAY0m/dJ3anl4Z1/YwJA+qvGs+LNBwakIVDg0Yh2qnzQ+9tdJ27dB12lS78I/Q/Fnp5qDDDKxQn'
    b'I6v8TAGympIITfr54AkbBA8rW/Lu7ElAUI/yblFdOFURu2Jvekc617DeRecQVsTswNDKtCdLudHSGDoU07nDggUiQ4lwu0+CwUcI'
    b'2wszQ7UPYzLmAWg4atAvw1glQRGWdf+mN96v88/OZiNDgIkZiW2wspVzk+4Jpj9a6q3pOVOkLDSRQgPS7yQgblYUEMupF0IIeRiB'
    b'RrKxHdOTzvtRvlmYJvzuQt0LQX8QRAjyBo3BxDtYXVFjysjoDPU+hKNbrkaX4jekBpd8KBiO4HW3alSMW1bbt4tgfgQZBs4Doobh'
    b'kf4jIJhB+bQKw1BehB3hkGgfgkHHOV+PoHvgOfBx4b6ulzUGUfpmaAz4uuT4kBn1Qw0LlZlGiMocMx0tGiG99XYxDka5OXes0T3A'
    b'OMwUtGQKtBHdK0url7XTAEYVvndmbRhGhC8Hml36JqXvg4/GKlEtTlUZGR2hhoZzE2N7euRrHm6E/wQN0loFMwloFfRY6nXzfHpd'
    b'0PtlIyXsH/iI4ETW8P79PfAWPaa0l5W/r8AwGRkDQ0MPPBNRuVHTG3owfltY0IiJ/rRSadmXvw/o/RExjG32iFURQYMtCMJvhd/+'
    b'zw5Zu0TS4LJQzhgRuAHTqzH8SJ550YBTY7bgwBZAz7daacSczBb0FsA/Qu/nPglgFmShqbETdgiCJIBLQgIfjpOidcozr7cPyBhx'
    b'MI5XI2UakjgUGMWSITMadmrUbth4DzIMQQN5zgbO2teAjAv0DmJ7PQkFfBYQtDEL4XdVvD/eJ0elobXtoIyOeSFVxniBsa8aLrEo'
    b'cNdGWIRh0w2+PB8PMROC8xNOWkRSepbesNV6ikkA6r/eBbYEjLlrRaEliCKkG+/I7ycMwCWhgBGY8HgYi1t6n2ZkjB1ozKIkLJiH'
    b'T7ENC0bgCCNAPg8zECqOWZGV6llZ47Bk7MbW03Eq2eMDe82yh6d3r2KYxRTsDYRBEgCJlJ4IwYng2Kt3gA2i41qUjIyxhxo5U4+4'
    b'dDM9V6jSuCVzbMMoZWY5LmbBEeh1FkPpN45B3xCTSWOZG+HBdbGn6B5wa35M98PUKV6U7AeCkAtvTVHDM5WfledPQy+VZ5VtDL1E'
    b'WVPImJ9Q48e3goVXBCuBmZizvyIGCYNc6lmVFo5Z/CatpIIjNLBloG3gzkzPzE5Tm0XrVC9Gvud0fEJlWK3JYi5WM6LR3I1zFMRv'
    b'EcvRI83/IfItMePrtsK+Qn1sdrtG/zeKEFYMjYjXwH3Epji+vwYbAs/V4hm4f4Zge3QeTenRbLzNyGgBMckiMc0DYhTUaXpQel8C'
    b'uRRTeWWGaybOwXz0xhD5KCvCLwOPSrQVZlKoE6aEGPIQ/4BeGyGT0iF6fvLD9DAy9RRMzjUSsyt9xv2QBqX7QkDoP0KEDY0wMIZA'
    b'0Lnsq5CR0SuYFWF2Q0z0mAgtA6FBbw0jEwoNhi18LjoJj2YiXxVqVbZMKR/Xh5zGcAJhxH0i5NCOXtMzPKE890yq8TUjYyTAMEDC'
    b'gNWKTyE41BO/ARPqSGwFhin00qnHh1ljiCIKIZIESTp2opTfjI8GgAGVeqkfIcXQ4oiuvUv3QuwHtIJnRKz8HNoy7oyMjF4hZqR3'
    b'RmVH8xBjPyKGfVLE1nvYDdaKcP/GQLqFGYVOpDz4cxBxa63qQhC9pN8IpQjKy3X0f1H2WszIyMjIyMjIyABTU/8/bwsWV95z5JMA'
    b'AAAASUVORK5CYIJQSwMEFAAAAAgAAAAhXDjzn9mUCQAA8BwAAAgAAABmbG93LmNzc5VZWW+kuBZ+719hTRQpkYq6YLOjkUaan3E1'
    b'DwbsKm4oKAGVZaL893uOjcEsle5+SdHezv6dpR8ubSlqR9btG/ksq/5a8480r9viJXuryuGceq77mBVt3XbpgyilL4tMts3gSH6p'
    b'6o+0as6iq4avHw/WQ0dZO1feiJp8Xtu+Gqq2STtR86F6FVnVt/gFS/pLZO2r6PBeeq7KUjTZhXenqkndLG+7UnSpd30ncLQqyQMN'
    b'me9H44bT8bK69akXXN+znBcvp669NWWKy7x2TvgrmuFJ1HV17QXhA/GjR+L7j4cHz/V8yol7GDre9FfewUHCksfnwze3Y7zN4LYb'
    b'eQn11rd9uF1XjeDdfNvz3FKc4EbuFh7Qw8uhm3s+CdR35JZeRFDJz9mVl2XVnNKi5pfrkxdd3w/0SF/fDsy/vj+TcTlQy1EA6z7F'
    b'dSX+wkJfP9ACBb8e8LdqrrdBfbW3wXz2VSl69XURA1cfRdsJR1lx9gRZi/eM19WpcapBXPq0AKFEtzU3ECOf/7v1QyU/4CU41Awp'
    b'aKYQTi6GNwFmPfEreBPwauxLXGKJ6h1jEInCJ2hi7TX7BM+UfE7OMmpAUhlIqX20r/4VRpuhIhGg2ihDGurEm6hO5yENqZvVYgDJ'
    b'HOQZjeAcXT8QlwwN6pz1Me/ItGpRZ+RzpMiLPC8Ki6IHZlndC/T2K+8qDr/N7QJRU6QDz281uAv8u99hwAMGZoJpmgsJNkLCWr9/'
    b'/GG7/UMUFkKyMW7RKUbyKjzad6c/8xKiDPUeQ0g9BGFelMU6mDDetVKdTl2Hs5oJ5TM/s/LaHrnH/TLe2gMc4XCM0eTexhxBsDGH'
    b'rQzNB+w0ac37wSnOVV1O5kiSIi9Dg17J4+ZOyiW8vNDiEvhG6Yf2moLXjC9Rf1aot8Sb4tYhAPyN9LMWGR4+0mOoCQMSXM/kc7yp'
    b'hadMBbEKbc+/4/B4uQGltt2LBaM8ByS8AWhWTS8GULOF0oY7/J4w9bXqq7wWQKHCyHXEK7Dap03bLGlA5OdVLebQn08ofZ1UhpBV'
    b'Dd+gp1v3hOCjDyiE6S2I6fc4Rn0ipg9De4EPQ+fUVWWGfxx+G1qna9/ACWW3NqCmQT5rIUHsrwUt7aeuddDiZS8HIRRpUyAsHCO0'
    b'hOehIS5geE3ZHXGvF7UcYS8bxPvgqOUU+VgFOd2ilGFhzGSu7TZW7pjgmwN8y1VEog+Ci/VwYDSiChaTeqe0AecIhBIZf+dIRJlG'
    b'Jv0VFmgj73OdntGJDnc2ZVvcemf0LhBwlmudAhOdAT1KOYvK0nz5/nMGb+FpO8P7LIrj0Ow4rZTo59RgkLIumFTLvEGoj0veQvrS'
    b'FhyDTSfMEJGfxWjjZSxutjHnKcUsXRS+AObsLGisVrg8mKxmyxKywIuTlTkh7/9isULjR0IpVAmUU9enoDjPY5SSkEKxYBlRQQFB'
    b'WI8Q1rkfQw702GEC+sQPA8ldsVBS/3oyigq9CTzwc4GG+s7ox7aOR+GjWPgiNzKOi4yGQeT9rphewBiTqjbLaaTEtKn/t+QDV36I'
    b'C0V7EX/K5h+Lp8P3Z6//7PEvZeEmcsV/mPilz3+Xf7BNRAvgP/Ji6lv8V61T81zMRIUrIulvkyJFNEpUUgx+ISlCicCgRHk7g1eq'
    b'RQF++wYJx8QKyHODynQskhyFnYiyxnO5SOKSLwr6WwWZoGnVa4e/2wZr9P4wLW159uZErlLZPW7usbLMvUZBoYz2qrh4LhSTSUHf'
    b'VlULFbI9FQbbMs/TLN+aCjhWYBu4LsGa5T8e6QG2ISt0lTTcJlEeF0Fmi6ZKwCUp1+gBSzjHabvcSMWwGPKYqvW9xFVaVIEJkj2p'
    b'kxNoWSvbDPsvmLwE8KKZ4gGRBpOu+sVkA9XjRacd7LueHGxB8M/zT5HubvWA0uwWpvcqFgfC5RcC6/AQ+hHkQhoseqzQV9C3wtMR'
    b'JboczXWnILpfQa1LpRElr5BdxV7xoAlEyfQ+fm4x/ictVLYuo8dlPO6UVScKRRU87HbRvRMWoNvm+dcwikHnyrBzhQTC/Fj3oYUX'
    b'0JIwavpQTkK1XtLQpyRWbXJIhW/6UyvlOFhouKrUeOBBxKRMioNeUxmH0jKWBWcHJ1aLVGWmJAldKVl4GBcDdVSWhQxZaav9tzzK'
    b'XSl/qou2PrvNmvSITGDOBlhBdqCZi6U86F0Hwpg4x0htK25jEFWG47Y/Xk2UGkCHMsyZuRqad5mS0i1iUSbRUsptJ3JPSLZ2MSPl'
    b'bH+nuvCT2HgBgHweCxkEBCVYRNNRYaj1goJaNtWP/cudN02Q2o/5MfqO6yYkZuPX89wNxTNcmBnDnQAwRRV0jTK81zey3b4xxBS5'
    b'LsmRrOy4CqdvBhs5h0If7qpQsycqUDmZTPR9+24T3kkz4TeZeuIv1+nGllglB3b01MBHTUc0Z+qtFdVFsotc3a9YbT8ma/IQ5bkn'
    b'pb/WDTbHW/Lj4CTElLupSZg79fkRjwUX6yeHrm1OO48mWHSr9ndT5sxP8iQHbFjAcX/h9VxG5axgZbLxkUS5CHoItqjbCc5fL+ID'
    b'WLyInuDLQyf4BXjsWviLHL8Ip+T9eWw93C8ytHsbDqDiF7x2ERAcT9dOSNH1TifKWyFKcHIVxk3r6B3RFOL5U8WAHheQT95AdKlT'
    b'MxvBMe6J7qBI1ciqQSNPBx0IHHBeXQSo72d7c8oa4wHz7+eZzbm/jVzUPeFNSZ4u/H1cTdDdNJ/LyQXFivRr22RRa9BEzZFtDz5G'
    b'1deyHLZmZt64qcpEeyOe3tzuueMeFmrLwcXdOZFhG6oGa4ZgqobkGDxayprUErlKLT8IuTfnHptwT8E+pg1PTYmWszUUcucNNTwd'
    b'q8dxPjJpW48ad2Qep3HLnY2zfzMvWw56CLkzJts7tnQN5kbTuMFMzcxJM10CNa5nS98Nn3QzoFOfr6uFIJwdreB18YRFCXGgNvHV'
    b'IErT2xtF6ZFRNk6JzARKNR96JqVtrBbMyBQT4J0JlaoVTV02reoFPbpSq5BVrlihTRMtw+LEFxJXRKeZmKEezwrcTO/vjZgWme27'
    b'4hLTTop/xvy3OoORiv6Lcb1TthpHZ7q8sYdkCGFDcbbnTa49MjP/d2AJtt+9kx2YYRbMsJV6yF63C7RXUbO9MgLRmvQMUHqkQ+0p'
    b'625FMg6Q9hKOv7Q72fTCS0YN3FmndRu6F4d2L+lRDBD0KRUdgQoOOzTm2msXThYJdq25HUhkIZYDn7t4OM3nVOiBSNl2YGfAzaKV'
    b'3MsB4VYp2j0mNLe8w0ikQGpKXzFgFCD7/wFQSwMEFAAAAAgAAAAhXG9Tke9pDgAARyIAAAcAAABmbG93LmpzpVnrj9vGtf/ev2Iy'
    b'dgBSorh8iHqt6UUSpGkAr3ORFP0iCDVFDSVmKVIlKWmVtYDce52L3Dxw0wBpXcBuHSB9oGhRN+nDAfqp/W925f+hZ158aLebttfr'
    b'XZFnznt+c+bMSFFU5N5GZ99CCC8zgrI8Df0cH34LCH4SZznKVtO7byEX4VmeLwYHB+v1Wl/bepJODyzDMA5gHNgld7LM/WRO7nhj'
    b'EmUg9cb4beLnepAS8g5RzkADvvjT+xc/+1+0e/LZxYd/xBoK4pL28AtOy4G2+9EPn3/6foVvUdI431YtDU+jzWJGLdJQIJjdh4/O'
    b'nz7AA3xsWsj2+qiPDGTCLzxRUmfVidrIOjY7yJ45KwdrQu7Rg93XD//6593/fHzxf0zeRmY3clrABz+9lmkcmw5qz9qrNgxZxszs'
    b'FrKffXbx5OdSprAJPz1kUKOmQxUdOzA6s+Z2qw9j1ryLnJlV6Hj4K2HXBNm27nzP8SxkgSKqqo2MVV93vDZ9oopbba65v+rPnZZp'
    b'zux5ywbvCn0pVdWmIbRb/VkPYu4fd0HxzDQky1SyzNqRDfFBmCbE2urNbMkyFkF1fsAYOi077yD2KTnyhdBiRQ5y7lgwKIeCmA5B'
    b'0NbMbFNnnZU9N1BvVQgHCzFR7TtgpD8ze+/woNrAZ63Mwkgs/LAimoFuqz9vWajLZgZeMHBtKSSCZeznYRIjEim5N9WQH2UaWnnR'
    b'kqgCIBw1YU7mgJlJ4i/nJM51PyVeTl6NCH2jogxhCIUBUkCHygR0P/Ky7K43JyAK1JKFWUAvuCheRpFgzslp/koS56AQ2BkHF0hJ'
    b'vkxjxkQJ26rfsKheFa57eZ5m/4LXd99S2JKFRVS4HySpwkWHJ9pqhJJALkwQSEOSKdyKcDkj+UvwHo6XOVFONPQWPMdTZaWq3+x5'
    b'CHaUE7Kpe7wIfXCYR4VpxdDOViFZv5ycDjBFtgVLsY21IIyiAY6TmGANKlFyQgbYX6YpePlKEiUp1jAnt9bhJJ/hgam3nYIWhTHx'
    b'PQqlNFnGE1wbeDsJ48qIl4ZeaxZOJgSoebokWxEbeKp7iwWJJ4pwd+GBJe1sMuAlZgjBjdD9+6Li6NMtpEWmBKRlRnjgaTyBwJWY'
    b'V1lBXAHpGLTqWRgrMWqgvql3rT5qItPUbctRgdTu2X1Ld7p2oXuFWlwqiBKYzxVY3Zb1L17OS0N3l/MxSZVYz5Nvh6dkolh86opZ'
    b'mkIeFpnCJkELAD3LlGRbOWcMyjDiui4O596UYDlSzP1wiOls7J785+6/oW7//sHFg0/g/U080oZQUDR88d7XtZHX2MiYynz529rI'
    b'y3g04rnfVhAzDmNazWOyhqAXSglkJJAcUBRL10v/xG5A43MDnX3SycLnX/0RdpLzp5/iQ8EZBsoL1Io+8zKFMQL+GQHwzwnacKRK'
    b'djYylSOqvlhmMyXQI7rTqVX/RYZeSlNvAxtfMleoqIaUYQwlo8j2SHVvc0qNrEcknuazJj5/+giXVApfBaO//hlhlftUW3UA1wVw'
    b'5JkSa2iejMOIaCiMYSuGhSuTc9mxM25sEG815ftaCB6dlcnhatRixhUlbOqOehCrDbtjlOqP7IHldEeHewAphs2+M+gZDiSgVGD1'
    b'DDnnl4MJQgDvtZHwSfahLJAUQMLZjoZmz9BM2xgNho4BT21pQ7hUTZLQXCjW5wAyZXiqbUYaR08lGbKGEZ9k7rCIVHhBCxM4IVWh'
    b'IzTENzyn6wU+oPtG3+xZQUCfvHYnIDZ96va7Y6CNhszSCA2oiNMj/cCgw52O7xNapW702r4XOPTJMUjPJ4WI9IFW9ojkiJY41zik'
    b'H7dMm302m6oMQPr6dphDxlwFqpJiWnaTsjXsJlPZMPtqC6anYcHO4Sp0qNVRDzqHhQ5qB/RATZV73h5SSnPSoOeWMBi0zMM6A9Pk'
    b'Doenzbxh08yzp762aXoNxe41ew3usAojfLKHxqipnLaKF7Wh2wbIWJYmaOaoBcJmD4idulydazQqndlCnwC977/tPjgMyvUuC4Ba'
    b'B59sQzrPRhXLbLavCod52+7SDNhq6R5VaDdNR4hUJWpMZrcWyN58c7i70lcB8sWpttjQ8gN7hrI4VZsY4SZ73qjq4Z6KiYuPcZMr'
    b'olnE6BX5qmdR6BPFVGV1wmoNFgyTrttRxdLhJfPeLbqhItZDuTiIWl4A0UyjZI2psZtnky1GfOOmb2x5FRS+77vYwShZeH6Yb1ys'
    b'Ww4+uH2vYvsKc9doLhTdPJMeH+m97oBmRDc7TUBYgy4Ytqb4UoHJ7JqqesmtigboTAawqW/3XPvn0yL6Howo/Q6r0y42DePKLBUw'
    b'xTcmju9AbRlAvQmCcdDHl7w09Z5T0CZeNvPojuBiaDdQv6uzsU0EelutCYm8zeDmGc1FiyaBxd+01YajbrNDYAhTwqr2oOpEnKRz'
    b'L6LtFllBKSf4choQy8OLFmTCuKpyBK5utpt6p81yb5qNMv1Ny1ShSLtmKzi8JLcm4XQGmB9OG1BT7MYUfgL2GcBnAMTRZSEvd73T'
    b'MOMrolgtKZksAd9KtpxrC7Y7wlNTGBiGo8ZiSKVGmlFdNvvw88PUjwjyT+k8ebliUNj4G/Fm0reUvjC4dZxmHWrNngU1rmtRNtod'
    b'XwlcvbeXXlkH5Oc1Hp0W3my4J/3rDJkmWPoGBbbevqTiG4VM3XGk1A3SDeBfLSaxhd+7NRVM7JBw++aZCI1XIKxubx1Mb9+TrUVB'
    b'vqLHINGk6APqfcXaFQ0FtDkDWHGGNpMUCyjQuxxWuOGU4NYONmwJD+gSjkm+TtITqK5iizyqUFuchKucdIVCs63Js9E9eja6ebbe'
    b'wp/Z9p62gFaQpCvyUraAVfemB6HI49I/PtGIOr7McveK1k845kCkbadoA0XW97BCIUrhGdLq11iXQC4Heu2O2pjVQd1u8jGzR6Fc'
    b'RXL4og0Vq2+MofWhFWvsebR21Ysyr8M21GGzwRU5bVp7KTxqE4zoXOhhHJP0O989vkNPyBA0nKqKhlJ0fTQ7alNQ25IaeNAE1E+4'
    b'oO8ScpJ0rNTxkoXvEBdwUk03cIW5e/WBt2WaPcT+WHaH/l41e1oJI6YLy+mkXdjcS09gl8Dl6Z5SQ2gAw1v9zmEIrd/egQg6mQY7'
    b'PP7H6wftnganmakbvtij1VeDqYLXIxpG0xqwD0euO2ap6Za76DGfEKbLTzLFUxupSvFZUOmhllOjy7wKtdQZWLqtXilVG6/BgA7o'
    b'3YFuO2zqqyculqBy4t29KlHskzf6Vj+YTPb3Q71LCwmLlJWPK6ULZqhTRTGjhcu0KgZ6ft8g9eakWjFpee1U2Lse6cAOXWG3+5Sd'
    b'OlEkvGUaABer85Jpmoj+8qvAVqeLWr3esWm0ke3sDXZ78L8a+HhMF1bFUKco0izKeoE2+MJuseDAaasozeMJHEiCcgLEQmEzcGmp'
    b'QFM3JlD6oItgF8IagHEJjeNeuU29hUtgmUzCFawE2vokKa2CKFvMSErqY5yGa7WNHqAZV7bw4lJFi1nGWulATSpIPeZmXb+kSgvy'
    b'XV4KUWZ6i4E1HoueL1StYhv+H2BBgezH0zpvUzwFsewZeEBSPb8LEDa5FuikIq64dnOODtDuwy92Tx4hTsZSIc2nVMeKlcZNlLdU'
    b'lOPSZE1Sb634+Wl9ctIkyd3ionFKcnHL+PLm9YmCWWZbAe3di4tS5QUqQ+9cXgBterqM5RVCNfn85gkGK7MDfkZhzh+T+A3+TcLW'
    b'BS1VyTBeLKG/EzdY1OHqKE+vS79oMLQgpn/oUw5PW4HYZaxDgaX3aEn6qufPFGXD9jwuOtwcKZQFttoJ9HhH/GI7ADwM6nR2Z50D'
    b'fQTVturC3Mv9GZm4pSG+1VZ5ACskYsALwukyJRx7jCozyV7qV7F8l2A3Tljbu6E7wrvHf7j43bPdL98Fv56/9/Hugy+ef/AM09Pd'
    b'xa9/dfHxs93jh2j30/cunvz8/Ku/oPOnP9k9fhcg9Oj5j4H+5NHzT9+nHM8/+gTwhc6/fApc9WXmi3UKLsMjWyR8rXmLOuOMsdHv'
    b'IBhqmXWp+PnjTy5+8aDOPye5t7d+KQlXANFkd1/CW9wUOea3ZFJXCfuZRuVrNqaA+Vl9qTOSlGYvUp53hxxpYvZEe6BdNcT6iZq1'
    b'MKqb4vy0piV7I8ky50Ni/Vw35ZdmnM2mvEkdFO/PPhdXnephcp0+fP7lu7v/+g06f/b04vPHFBUXH727+/zp888eyVTXcSDCLhYO'
    b'vQvXmDJe4bQJpD2MRpfuztJkfUVCyvsCKBtcVKWseh7mcP7klL3bNtik9qCSbebjhC4bOiZnsPgaQq3LX7FVhInMh7jLFZf0XrTP'
    b'GLdYlKKcl2cT8FiYpS7w+1wQh4IL0ylGgEneEovPvW9gat+cqtUcc78uJ3XM/INpzeVK5GCCVKCxnm8WsPOL0cOxPvFyD6BAvz1Y'
    b'i9rqnhSX29egJBLrD4u9a3gyYutOFA108dUfAEB4L9Gwgy0hgycUr1BC799nT1BHj8Q2huW3ubguSAts6OdQQPdlF9fIjgVmsNgT'
    b'cZM7wOuGKEG7h+/D2oCxwsa18U9I5qehKHTCgPr/geM+GH8AnZjsJ1jPUoKLZlk9BIZq31EaWcZwItB49Su/oaih8HqQa6C6KjiZ'
    b'vLoCJN4Js5xAG61gPwr9E9hlAHXFXnyksxiSAtTjPUjXimgYaZcaQNH/aUm9FcuWY5bdbK/Xg9NwVt8qwvi7bJ7/QSmEuX7ztZfp'
    b'gXsdxhNYl2++Zn//e6+/9fobd49g607yxAfvWSt//77ZMeju+LcffxP/jF35gIDVUwcVU/w7pbLe0iUCLc+VX+WIZk8GesW0Yk0E'
    b't99P7v70SBoU9ZoVZVGsCwDwhkFCwFtohTGNzYs82kJ3pqdkEXk+eWUWRpOUxAqTLW5Jylx8G4qFewYcE5IOaIeo1coUtFRblX43'
    b'93dQSwMEFAAAAAgAAAAhXHkZgzf8CwAA4ScAAAoAAABpbmRleC5odG1spVrdb9vWFX8fsP+BU182ILRsByn6IGnICgzbsGFDh+11'
    b'uCKvJNYUyZGUYr05mVq4cYraqZ3YmZXJgNPWnYEpsZO6gIcB+1P6KF79Dzv3i7z8kmTvITF5ee/vnnu+z7mq/cR0jXDgYa0Tdu3G'
    b'j39Uo381GzntemXDrbARjEz4q2m1Lg6RZnSQH+CwXumFLf2DivLFQV1cr/Qt/MBz/bCiGa4TYgdmPrDMsFM3cd8ysM5e7liOFVrI'
    b'1gMD2bi+locJO7iLdcO1XV9Bem/13uoHa3J6aIU2btz/tUZGe+TFGRkfk5OJdnf2ZEv773caeXRO3h1r5OhqermlRe+2o398ppHD'
    b'bXJ1UqvypQzFtpwNzcd2vRKEAxsHHYyB+I6PW3JkxQiCn/fr/ff19dX199fWVyUB85a2bPfBrRZ6yPL1LvJutRi+4VstRA6yB4El'
    b'zypf9aZv4ZYEWl+GfB8HICsUWq6TBcvABIZveaFm4hb2tcA36hUThagKywPXX/k4d4hala+Yu7pvBXTnj0s2XoRhOfCIHQPfYn/P'
    b'd82eEcbb35z4WAq3JZ9p3S0olzp386UxkQYKcJbwrPYsDYY3PRtZWTHeFu7/hfG8DILRccGX3UQwKbO4AVitKvxvremaA+mPAdWw'
    b'URCAAVohpiPCpEyrr36xHAf7/BN8RPLTA9c3u8jfkDb7Xog3wYCRbyHdRk1q2IVedXa0DcRZ3bbgSwCBIAB7dXt2iI3Oiue0AcUG'
    b'R02Gx+TF1fTienZwNL2akO1x9GSLPr/dBYQg9F2nnfPctWaDblOrNikH+JxaFUnyHRSfrQu6Aa9pkqN3QzIcAZH70dmlPDQ7duqU'
    b'1NB0GqUgyCTHNnq+z0KMh9q40ph98jl5fDp7fKVF334TfX6VkKECWl06WUXkIw0yuoz+dUW+3pq7XGpACiEebEzfTICB2uzgEo5V'
    b'jEDdfWo1GwARSUYBk3SvZwdYHLNjmSZ24OR+j86rWg0ZJneOyfOJwu0qLJXPzV4Yuo5GE4V6hb9UNMsEd9OzbVBVjB09dNttG7YR'
    b'G/+1Z+FQl3PZ3tQEAkxXIUpQg4yH5M0lFxfInE3lWlwFNY51H/v0kUpcYrd8SBEUhaeU2C4y9QDsqwfs9F1IKiryTaxSZzTIzuns'
    b'+aHGWRy9uub5wTk5PI0e72vkdI+8/CTa2Y52TlckNcpmYD8bgYcMOC5nqGRU2japSHQ6ZIFdJNKjcLXOGkOi2qazZKRI5zprjWR3'
    b'uZat67omrEPN5HjKiGoUWVANrDF6/Cohp0y8TKkoKBCJ/Zbrd5Fj4KwouR6R4WvA1LgBpkS57A4+Ni0jLFMUkMX41XTyNE7fMjuo'
    b'TFKUhr0GmEVkxjXII02LviVso6klqEuGa0I9wClNX19qZDie/W2kSJDNYohW1+uF2NdbFrZNZrJAH/kelr45jL46j94cAAE2kKDO'
    b'Zg6ejcIDw8pAN8i7fWqU0eSM7IxUhMCzrXDh+lhFbElYTrdUTJZvMUnYy0EzL6enNsh5PGUDnpIt2IAOM0kVCU7RQJ05aCk+Zj8e'
    b'cnAmFHBdT+llpdiK4ASQM2XEzxUOnK8Amj3ZJeMDMjrUZqPd6KthJWuXklgZew3Xx7oYTNmaGqD5Z52Hb+EW1ht8y+hiKMgHhV5v'
    b'1DyhwB1aWsHunqAgTUd6A5VrJpRWlq2Skqe6i0Lf2mTstFWG2NhsDiS3kAGhEhkD6bVUQOoB7yqczc5VjjY+mB0dRF8M4XR3sxhS'
    b'PFIxGVmS5fFXqVX8q3TEWX7kFavk7BhgDMGmUhZwufLDOXEQypAei5dqOTZ18GaQH2WnJrzKgxYwhWLbgisCl68Iel1I5QZ5eBlp'
    b'zDDnloBJYH6myfE4gK44J9Ms4GMGM+2iigBjX7UUXKIQAoqFB847nUsHkiOhUDdAjSZbi1Ah3hhMmZaGfXk+OxyS42/mwgIqsu1l'
    b'MX+5poGHJv/eJ88u58K21uZCwqid1cqCiSlNZQoInO3nFDo90XeNJJ+R6svWSQv/6PcfatOLE4iYTIdrkCU56uomFIk0R9U3MAgx'
    b'Or8kL/fI8ZC66OjVIZgqzC87GMNKdhxwy4Q9GZ+1n8ZS+ZnAmXcUjqFkkoumUidmbATFeTTbbk2Sz/5fXbmXfp97uKIdkY9REW2U'
    b'Ff02d7Pca3HRaTTf/IW7Wa+saqva2ir7V9FY5Qnf7wce+I2PaAUKdYFLQybPk6GeK3B1qlj5VxPTqrTJP1Nh8gGPuVH6buM2dsxi'
    b'kukBYTqjOrMW0iaw0ZNj8g4i7BZUIqdQD2rk2d7s6TYZDUXrjhxfwxyRAc4OwPN8T2V9B6LkVW6xWAKLycsTOs4nJ0k9mzgcsyUs'
    b'u2OILDzRKA/VUFIeQGozvRjf0aCCnU4ewnSIXrticVaDaXpNTrdS1QOctIwlHgo7aaG3fcuE1Lhe+R0I8VcgQPh7Tz7A/+Jp9c/0'
    b'7z35QIXNnirVZbZSLVFuBot/y2DKIdqx9OhCqKI4qDoIi2vVdrHSVkFrixR/aYPYXGiCq3NNcG2RCWY8zKb0MFwXNVod7ryNXo3L'
    b'/Eux38o4UG4lug9Jp/CPzMjqlcR3auRgGL081KAwJuOHlcb9P30oSZfZj2pvOS9LnWs8q49sXusrZy+MCEVjpZW/60HNLzIXkYFx'
    b'qaDAc72eV6+YFrJd6VlkmRVnOzzVFHMas8Pr6Iuj2bPPovE57d1PL4bk0QQSCy26uASTKqgpixO7gnSY7qDmWamdC/ye67R6LLMs'
    b'SHBFgZ/EvuxkHvVo1q2Bb+64ZsyHhuRlcYOkF7ot1+gFjWjnn+qBa1UK1shUtYIaKPdtnCWEjt30XBSL9RlrIRwupLkF/Q+MG5hG'
    b'RW+41AyY7xXOFWZ0ymZwe+EzqhSxGsa3SOqWoqWZsRdGQozL7CTl1sXOIjtye6HhshsjL+ksJu1DpvTy8geywZ23sSGwE2ZRWs5C'
    b'FOYFUij0jDc4hsqePAHlx0i5ofnHCMuPIVHyzMgfA4ZyMoIxqmLpMVGbiHyEqmzPRixPtTPWSY1Badxkiv65TQDeJFqqAUDLnfHB'
    b'dPJUpA2zgzMQn8geMl27TNHMd6GGYqMBMLSsfLccqJeCjH9YXN5PL94CZVpMoCjvGyLlAP1Q0x7akZy+nkSPIBhM9mmjkvx9i3z9'
    b'kDw/F90pNnWyP/3PPrhKyIXIi/2V8vZAhkTU9Wzap6AVpesHOacgulEqacDK4Ww4STWQOEzLsuc3t9KgHI1nXwVolrkYSXjUpP/L'
    b'lia64VusEG2CNaRDWCNhbmlwKWQcI9C2wBMH2R5QQfBBAcyMu9YuLQiDsFxjpIIbyDcrqspTNeKDXMetPu2ZulBe5/24mguAL/AQ'
    b'AIo0JrkWoAi66Yb8CiDXI5Zt1oIsB1SY85si0G46D3rrc8pLP64Yuf8RUUT0uEV+xjxUgpz0CqUPy7d15mk2JIVhh/OMBuvY87If'
    b'A0zfbJFH5zxUe6rOydsBZj+Kcvm4j5Gd0aHCQN7g2KJyyGYviQrx/RiVmdZVXqmYFpX0uue4y/h+cRl/mbpryvvH0jQwuVNFxkbJ'
    b'5Y8A++HTXS21DXfN+Wa+ZJK4TteTrr0e2FxnS+9EbD25P8tOY629gKdLUPzouA98ZXcaLHbK13jjlDusia5W2hnSVub0u2vw0LGo'
    b'5Tx1aa7NanT0psuU86bRY3LEyk6WikBJurerVK28S632i/lWjsutdEFQSBZ0kVfk3QrSbbmOMZQHgORuhb9DSev2vEx45s4/+vYs'
    b'OhmJiFKwY8o3cmVoQiIVJHfa+YmMEsG1gvClRho2tTDOpHZGbe69FIfAVoJzztxAkxHUa0OxUzbkgP4njiCL5eQu4CPwWKMnpVhP'
    b'lQphgUzZBrL/Pz9m0W4Fs5JlHAzr45U5F+nTMsbM0ip+Ry3IVjdQrlodV/wEAnjKfso1uoQAxRIgeHlxNjs4jManUCBrv0F99Ec2'
    b'l329Po6ToBiDIbZcMANfBqHy3yfQ+rPo1w8yVCF+ngFUdw7E0AcOTT3kLyn89t2/4E0PQ+aBnXDFG8z53YkmFxcsi2+o/8D20ag2'
    b'vLgEdxl9eaz98OmX9KKelobsSPSmnN6PsweWr4MP4L/n+x9QSwMEFAAAAAgAAAAhXF+HX7SZBAAAVgoAAAwAAABpbmZlcmVuY2Uu'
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
    b'e9rv4cjoySnlLrbUTKs1KE6lha5p8E6TBDVoYctwe8sxwMqRmusTp4BtUvaP6i7DXiktrNt/UEsDBBQAAAAIAAAAIVw2TjYg+wsA'
    b'AKEpAAAIAAAAbGluZS5jc3OlGtuOozj2faT+B7ajlio9IYPNJYRoRyvtZ6z6wYCpME0gC6Qujerf9xwbAzbkUjsPXR2Mfe53szrX'
    b'VXpJ2rwq7SIvefflN8uy7aK0efrMoxUNXNdzD2LlzM68jlZOTAhJ5VJe/oxWPMv8LJMLTZW10YoFsZ+EcuW5qtJoFaQ84L5ciRks'
    b'ZFnshekB0SVVUdXRC6ufFMz14czSNC+f7bhq2+oUEXp++/Lbx5fftgixztMuzZtzwd4jfDjgH7vlJ1hpuQ3wLqeyiU55eWJvT86G'
    b'bgM/q9dWv0Ad//y22Ya4dnhm58g5xFWdAm/k/GY1VZGn1kANimHdv7drluaXRlBzqF54nRXVa3TM05SXPW1Ny555B4js1zxtjwia'
    b'JT+f6+pSphEeZwXQD//zsn3iRZGfG26x1groN8tzvm1WxAOR+xb+dBjxKZXLzg7E7lkh+bY+LMirx15d2vOlvYYe9cvqET1x/ZQ/'
    b'A0qHMBoCjj0oNrFC+m2Qf0Q9YFXJOiv42wH/2Glec2E0kRS2ElDBQf3XpDgVkX3kLN1shVWVvBgfj3nTVvW7WOg0xKzIn4FbUHMT'
    b'JUA/rw9/XZo2z95B4/BYtlFzZgm3Y96+cl4K1aKqZni7gTsXSKVgDZYDm1aGL1hHupmvud2J1c95CbJdVsQCmC4DAu0m/8WjpGCn'
    b'M5ggWCDdkpfXjQs/1wex4ZXnz8c2CnbOAQ8CreKZbCk9FLwFjm3kECm3t47v89MiOneCjuxAfxpw31mA5UlYKKaEnRHWIPu4qJKf'
    b'B8mzcke/Bxr5jmMR0PcfZOv22j5VZbX5d1WCBbBmg09CK8psV7HHKCcmDRoJoKn20gwU5KWQxjUjQDWHQJBSqlCnwpbQJEl3h4lA'
    b'qCkQ6mhorbyTvoOS6zWAP/UQ4Dvfpq612iVhxsjU0v6TspbZyAAQ9c+vbX3hX39YGp4pgMDlhMeA5c1ujiyFuOJYjrUHXlaBz70s'
    b'3u/n0POmuXAF+x7CzjBXCMPrvwnS4CHLWLCb8RAiD1m2p4EXhj3CE0uOmG10I5NyJw7Ithc8u7TVYfC3LC+KqKxKfmjauvrJhb3/'
    b'VcE7QcB0FaxYLvYIWVlWQDIYttXyt7aT1uuB9bpovVbDysZueJ1nEsuKu3yf+T3ICGMxIbHCIAl1hdHlYEoye8iXFp5XcoUgyLu2'
    b'BuBZVZ8i8Qtz1FMA/m+TrY++L1ZzEU2HrdbW3TdWconzBOLZr5zXT1u6gTy22bobouktypunXlFH1oDunK8/NtoCMRfo1x9r6zaB'
    b'Nro1hCgw/QFbUvPX7gq1tPkwTX9AbhmnDVS+lAUdMSXsJW/fRT6oeZOXXYVhon2PtiSciqtftrYkaBZ8TydAQNpcF9t1KUlyBiIG'
    b'N4dQBOm8gWRzHl46ykZSBj5Q12DcnrULH4wMSxChUDmwMj8J642GXRaE3MaSOd3KyywvISoOmmJTmdErqvEG1Uy3UxMdvLWAiMbi'
    b'cAqyHJYZPaK2zk8j61dV4PaIxHYNeMqLHAopa+t7AzOQZI435JWxokGBfR8hiZciJvHozC4NT/+Rn85V3bISKf3XT/6e1ezEAcWA'
    b'snO+jRo9LNml54FJbkgAJdDaAikU/Gm7W3/Q8O7B3Q59h0wPhusPn9476IcCI+IdDu7XH3v/3sGd5+FBx9UPYiidWObiSV+eJPrJ'
    b'mdSk0XVt1U3su8qyhreRHdKFA2hUULpqNGyJ/+FPn73gY6rq5m7Jp5KBKNuGnI95BsWtsrRqGx6oRBsLapDyLl6sMkQtBe9BCdMS'
    b'28ir2AKtb1Ucvm/Wd+7h9QjYRDXEIcO91uw8pxFetE8RVFWtDdmzSNdRxDKgrVPl79evKm8SFMUkM0MTR31vIF7JEJMfSM7Ta2RM'
    b'60uJORgLomAQ9UTGq50fevtkoVISeDFx62i2yaWugfC+MlkxH1rJ/cfCDqPQ2IV8lzGFqD89LM6rjx1J91kWJiq9gLzqqrhvbKLX'
    b'QWVE+GdWaRIsNbFDsrCeV7ydOU8/U7uiVT1gQlPwVsML6L9kFRM4qorZ0sdqcL3VFmvgrkd+4lHK6p+a5cjmcEHZbuLFPjeVDbyg'
    b'a/Rm4gYTaaGcUHqg0gaIOEPdBiJYYCvKquTS2C95k8cF7yDboAwjOjE0B1ru5NC/sfsw5A5Cyss0Txj0kY0+J1D9otQBh5JR6kQ5'
    b'kIoxIwfeqNgaZwvggrwTJpb/Qqb6kxBwNMbJ1uMnw8m9BSc3FYI1+c1mxXcMG7biC4S6slvQWe8XacKDjHxGg0pj6DvEVGmoSJIU'
    b'YhFsNKtme7WscYOB6IgDFdAJA52nGjvUcz1PhgXz0N+2FAOgGEhAkcLqd40EFvMYYksvUZBvAlWSHn7klrtgJZ8a8DTJWJYt8Tc5'
    b'p2epPqxobRPVFUPmPMpCCruhpP2xKOosS3wWKD49Sn2yN/iUWx4CvcBrlnEnSZZ4HSBAnc7bH/2URU6UsA28YjYgEclGT17o7qFX'
    b'00KYExOXZAYbNHR3HlOmmfKMXQpV1Y4jqT9R6rO5lFjtDDe9HsJhLYdC1C4vJ2gwk6hl8aVgNT6rrgV4BvTdMFORUyIMPhtv67+8'
    b'bnZYn0GEd7x7IX4+3Nn5EIv6nI+ShKw48XK7rc4ikymth2RPmDJkOVGUuoHfSXXiWIHnxdhUAeFCQrhqxTemDIuwzqxp5rBwdQ4L'
    b'R8nruY4Gy2n4f3902N7bIqxHNUag66VVXkLWSbRh1yPTZIKjZDGYmCb0GBod9EmR0jHVYerrhb4XVZZrRFZnKFbRi+/VqiOxVnNi'
    b'RdEJKiVxEfnDJvqU9v5kNPhU2TFFD/5XPpu6EaWEOeZEs9qQbQAGTNGAzUzhz6GPgeS55lCRlBAKbifERxQsoUKzmByHhnsBUz9x'
    b'SEAvSyduGuQVZKpb/QQ2deSWL13BdoaaBuwLDkstXUMx7pshEUYwBNsLZuxH3AO8woJ/yuSxIAabH2xcBJk7tyt3mrax7Hb7gf2E'
    b'xD/T/OV6OT8450JBjzX8bpIrB3C/I8hH7jWGSCp3EROYdFihiuTISohbTe/Dj/ufAhXrYOI+ZVBH9CH/bwuwfLnwcPY6VSnE4rzM'
    b'qm5+VaRLG1UH4fB6Zy8tZWR8hG2NWVc5f+AYpeiHeUSIWa+KFqPekIdZ2nSmDQ+Gh2GbGr317FaNyls1J8Pbu/5WLV5/9opx7DuU'
    b'sh/xwpqfOWufvI2WrdaabP0ZZOE84ygF2fzMhd4UTJTltZpPdJpfOBpI52PBHe5cORnoRnuQ11D0M9dQhs9Ni80RU1vDiet3FCDg'
    b'fgZEHWecjYjBVG9Cfm9B5s1FtNr5acgz/UIBMuWtOwxNzmV7lFJ+qtJ0bY3kKgRxvFddhXghtqhAOOxymRf4oU7GNpzPsKnl9lRo'
    b'F7TKU7DgIdK1PyabPmGygWmy4vZWd7VFj3nUo8Krd/aKWLvPlHZdvaoiZRfq7W/CiuRJ4pltXlu/W5NLjB4s/gSe23fDkIagEhiz'
    b'OvF9RWJOAW4GLSRkcGAMHXIY+sC9PUqZXpGy+N5j/TGi0Jx7MmeDYoS3YOdUzNr8/X5oH+Q51R08dJ4n+3QXTrBO0qdaMNqva0H9'
    b'E+2XgNtnU6gpLdTKA9EEp94nnubsaQwGIQaDdTd8qXLv45TJlylkhx3fdudlvdz7DzqmA0dAqW5gzc8ZxDwSKbccrcMeN5DeNMSf'
    b'yaC1G0fC+ovbg+fhlMBp0ZG6a6kF09qS0EDmKLT+9CNyI4aMtOzyUNn5iapWPtsiJnlG+QKCqlvF99iWzhq0j0mjr72TuCGORHS8'
    b'655258Eo10nPOmsABzDuoIW+fp9upVN0kg/ICZl5vzLEp6k5zUttEcumb6fFrqpZjd09cZOqccZKT8VOpk8tpdzMIq6RRRQuddiM'
    b'5NT6bt2I5nidZlgGbBiwUWmEPQ5ZOw6u5g1VgLRCp/eroZy7yQg10yESJsyPLDuZURB8ovaKJ6GUTl3YmDAbCWlqH8icNiT250HE'
    b'CNiShv5bo8krZyRg6ZuNftde7BoDybnmGa8b0EF6SXgKtiWSnHxcd7NvpL7PP+z6roLaeD+NBdt4kTz98EB/c+V6Xbv1vn1/GwQh'
    b'Tkowdhu3sP8DUEsDBBQAAAAIAAAAIVwxtJZAWAQAANgKAAAMAAAAcGFpci1tYXAuY3NznVbbjsI2EH2v1H+IhJCg3aA4FwKOKlXq'
    b'Z1R9cOIJuJvEke0AW7T/3nHuCbRS+wDEZjyeyzlncqiZUG4F5i7Vp/N03QJy44rqk27S9MzyPHFdJS7Xfi+OIca9TBZS0Q3wPMTV'
    b'XXBzpcTztonQsmBGyIp2T/D94w+H9oorMC6qi3aeXOi6YF/0ogRP7JdroKytsYt+m7LSNCBbJzjhh2yTkqmLqKjneM65fiQGHsZl'
    b'hbhUNIPKgEpyWRlXi7+AkgAN2uUdbMz0GHlJAQatXF2zDO+nB49EUL6Ghf9XNBdKGze7ioI7zy7JG1O7qSr773fHCvb+1Fi4/Xhf'
    b'CmhTSy3aIimw1bpBcu3izViR7cipfjg/O52L9pCSd73/KYjqxz4pReX21r7nYb4lewwbgTVJ5A1UXsg7vQrOoUpSln1elGwqThVG'
    b'zQr3Yn+xeDsoClFrcJhxIm9rPx8bEqGbc+B9GMUqTE+hoROdtvsklYpjJY2sKcEQscGCOxuS+ueALRLUt8ssSZaiZWMgEZUGQ705'
    b'XvrA7fPoAfgFnGcuioJWsoJEGyU/we1PHYIoaSPrnEvbVvPlHHz9MTe0G32vWsR0TjsLumHhyQfe/y9KdoGVQRjxU+4PzRbGefYX'
    b'0UM8bJdC6+GEy5m+MqUQ1sEhcsJkNA/CRWL9U1lfmRZ6ckuWafqH4Htp+pILFghxTbmStYt3c3nfWY4gBZzNKTwSnu3fupin+28+'
    b'Aj+N+WlCrmxMJkv46Fa1krzJzLs2t93JpSpp+2SJvXMttOzXgKI5ggIIs2M0wMtis9H0OFAZeSAY/lZNCUpk1LC0KZiya70OznnO'
    b'wL7xUuL7XjLoTV7AI2mVwxWoOHrQjz8bbUT+heKDy8oM2xdW0xiDqBm3VLcBOYQMUU16U4gKBgJadL7EJJxn11RLzt7QPi7zxdrM'
    b'mZo1yhLvN6smaPno29PKoNWH+f/jjS06xlJYzaIkOkTb5K2UDQH0Yh6dwzA+LzjRu+o8ncK1p0neVq78OMpib12Ig9AtZ2BUyU0a'
    b'pDkf+PRqhpV7QcuyMFPBZmo1r5dVkDGQEbRtQrbiQ3Mj29xT31wqqitCzcw77b902l9OGs9LMDSNWdVStACaQ5EQwvxsmJvc4xlA'
    b'ckdhgXYwAcZ5V6xeR/q7xT4uwJbjF6Ma+GPJP3q1ar/ay2XWaPcmtEiLFSVI7qdhuGoXixkA74Nrg1ojzuLe2cR+nHIenDDKX0vA'
    b'SbKzs6fH9gln0f65nI7PZQG/V1yd/Wt5ZQkXzggXvZwQPZHCiUjhaDQp0qyn5yVfyWiNY+o5G6UknpGzm8L+P0xh9LH/nkqAzclB'
    b'aVcB3g7cLWU/2e1yKIhV2+dsarWoRB9ju5Ftanoz+h9KRbpXAfuq1A7ocJm4he/AuXN25ul/0NYuuLQxRlZTdUlf3TdyHobHKF3J'
    b'm41nRQh8bxhjOgLLwxWB3gZAsUYMYc1nExnfCPqTHHLWFAZP/g1QSwMEFAAAAAgAAAAhXOSRzmyGBgAAHBMAAAsAAABwYWlyLW1h'
    b'cC5qc51YzW/URhS/V+r/MB21ks06zoY0QIkWBIhWlQAh0gtarYRjz+6O4vVYM7O7SVEkDrSitPSDHtoDqByQWvVShFDLuX8KR3bz'
    b'P/S9Gdvrj80HzSF2/D7nvd/7mDiOSzoXyN333yOEjhUjSksearqJH0KRKE3UZHBji3QIHWqdnl9dnU6n/nTdF3Kwerrdbq8CHdlR'
    b'oD9OQs1FQiRLIiadoVDaI6kU0TjUyiOKxSzULCq+XQu2WewRkWwZimsdyS0PZJAOwXIkwvGIJdoPJQs0uxoz/MuhEZ9Qd9NKGF4/'
    b'jAOlbgQjhv6mAZcrCdNTIXfoZllxGgzYFv8Suc40CPDxeqCHfj8WQjrmdRTsOu3FQfw+T6LP4YS7jhRTjB88fB6RTqdTnNF1yWph'
    b'yK1YUTqQGswYa6cKpgrPhCu+HaMzhVUV85A5RtjLdLQaFmwclN6Lma+YvilFyqTec+jKiokHeKqol6v3Y5YM9LDq3pAFEU8G6oSR'
    b'z9mXBD8n5dHvC0kcayTGzBPRJ1168NWj+cPnBw9fk9mff8wevQb36Pzb5/NnT8js7wez374h8Hrw+IH5/vTV7K/X89/v5by9AjO5'
    b'+5prE7fDfFdpkBTOE8vua7arr4hEAweIGucKjuKAQZoCrh0jkSvYL0dum0UnDBpwLokXfK0CNRxapCxXeWPLMcUJccEiLLKIQpj8'
    b'SxqKeXusmUMnnE0vi10MYZu0yRoUrvl1pFAqmWJywi6pFCB9K4DSRgWJSNiRcoHkwcqQRxFLkF/LcYnfnItj8XwhbsPRONaPwwHK'
    b'/gaWTBWZUB7oZrV8eMRQcsg1yuLjIjl9tk3Ok7Pr7Vo96yHiOGFTKOrUyb0oGlUAjwlE1OFRCUglnHZ32J5HYp4w1UO4Go0lVmJp'
    b'PohcDcKhg3T0Cp82w9e40r4Wg0GMIcU0s1E6DBTHOgTtpmuA+QUk9yvQKnwFhxLIA/Ycj3DPxKGB/pj1ETBIM4opWjGRIpeFiFmQ'
    b'oHwX6b2FRSu7i9BH+YtkbWMDwnnu442s09zOdN52QJfrkT3MXJZEh9cV2SAcj1rkK5WiiVkVShF4f+c6+fDu7j78sq7skyvwnjm6'
    b'voZ5P/NJu0T3yuRzSD53Gsl7QNkA4OPbnSPNmsShaZuvCPp0odLmEBuGIVDQbz/xEfRi+w2tWVxmjZDrBd+Ig+5jHJhAogVY7vfh'
    b'JSu6FRUGALbBCsxoscNKgbNFmLUn1LYgSabHMjEmqh0rr7McuBms3By8Cj1y7GDzSLcOPsAVwKDxFTpczy03ucwp46HbHAMGp2YK'
    b'YLhBvLe8DDGYyIa9xCP9IFasV6nCYrLq8UkHF/5YgUortjkXYx2KEaa9XErV9Gc8dQTkn0sgMCxcmdRDj9+/03TBjmwt0kqlra61'
    b'W/Qjulk/aCQOHwsO5ZgbO2GPm4OYw3FylDJEWzKoRM2ors3MKbQDAMutz9Y/jeGZBcEseKqbhUGnJhD9hPYqJwIHatpKq1asYZOU'
    b'CMuigWXty2QFo5QNixZ9++IJbYY2wyDELItKdmh3swxRy3xYF15aLnyxPJean+BHxhMKXIvyBmIEfL2XmkUgI9eozV0hi1CdsQyj'
    b'UoOu4yhjbo5tnPkIUY9sASEZOEtX21q/N0FVnaMgcLxlo4RWrwaZdbdFyb//kMWiSFvWZBfp6iIC67yBlWVcbIkVxkmJsRF+XOo6'
    b'9n1wmHMNoWWYrTheEwii6OoEuHEnYAngmo4E3LrgC5PUc9zOhWIhyRScUAPUxYTVNCxJ12E6+oBV9X8d2I7HdeffwXQIt5odK55f'
    b'A5umS2Vq9BTbd/7StFy5D2Wy+SbvocKcg/eJU7SbbOu8sLhX1cs7CSYnni/Au6xyQbWkFaZqOUhoczgNB1KM05q6IwqHVm5LZP7L'
    b'i7cvX8x+uE8Ovv8VKgLKgdYLVwbJ4B3uSoa9hno6f3Z//vJVflWjrVosTVMm8+c/AcleXltrUM9v7v1c/L38MlpdwyMumVmDixau'
    b'9kbbIjZLebe7subh3RB8KS6L9M3XP9Ke1wXKDG6TT78rUx7T3rL9wTbfd2nexa0zkNA2SpOrm9/QC89P5ZgqDz+r8NDuXzAcnnfz'
    b'cJeorKTJRqvJFXEVQOzx3vqBPUOT52RFa6WrdWurq4gADJE118A4K0gDqDJ7iWaNN+ZxraRBoHYVx386+ZKlcRCyK0MeR5IljpGx'
    b'jIZtMapuQknC1bBz1/7Pah949l1zUfwPUEsDBBQAAAAIAAAAIVxYfSsLVwsAAG4sAAAQAAAAcHJlc2VudGF0aW9uLmNzc61a2Y7b'
    b'OhJ9v8D9B81tBGgDlqPViww0BpjPuMgDLdG2JtqGotqdMfLvU1wkcfPSyQBZvJDFYtWpU4v8chyqqs8Jxo1P29Opwt61KPuuQj+y'
    b'sqnKBvvHCn/sUVWeGr+kuO6zHDcUk/2/h56Wxx9+3sLbho4fn1CXrbuP/eUMq/2+QznOmvZCULevy8Y/4/J0plkcdB8///zjxTo+'
    b'yw742BJQY5T711/7S1nQcxbGIFbuDyN4fUD59xNph6bImKaI+CeCihI2veYDIfD/v9qqJUv1zcKr8JF6tO2+pt2HF67g3+Wv7OY7'
    b'vU/uJkz5Xz983v5Lp3PdDy2lbf0bl5cCfuP+v6OCJmHSQYGCT3CHEQXMyVcAs3/WuCjRa40+fAGlTQL4W1xXPWC0bBpMrl0Lr8u2'
    b'yQiuEC3f8U8bm/MidOjbaqB4D77IdnA+VysL9kcArd+X/8VZGMLHCuIjFhQdKoqyOWWAXm8DEcBDoKR+h06YzJHHQ+5GfDkikYVc'
    b'mLDjEDmVTRZ4gcdOy5nJspciLnKMVdViGXzTyYcB7Nl4V6avsFC8dqh/aEmBSQY38+D+ZeG9xEmyTg9qJL6EYXiIdnKtz1w69Fky'
    b'q3NYY3RM9pxbxmhWlUtN5YBDNNXCaAvSKP6gPjfGaAYu4x2REsH/zVBjUuYZRYehAmzB+x7E/l0givwedMd+W5f022z0pm3wP8q6'
    b'awkFAbB2RU6xD2p4M0yW82dHgmpgKaESKPcabtYAqmWOqvw1DIIvnu/lFaq714h9nKyi98tyA1ZcLBZu4eKO0iRiaww3Xaar5P28'
    b'TAFm+sYLWBg8/t27ztYT25gNlyFsuyyjkG1zbCrr06h9tJmJlb3WTpH3VFQLtO/fS3yBbxDDtXcdAS70SJgaoDtj6wWAkkWqjV9V'
    b'3Dm0bxMBXJfxagOCGCoXE8w1PeoWXAre7mcl4Oo/XQtUtN+Kzp1hBhaFpK1AujjdFxSUMdOx+EtkRDv39LjCOV06vnGpsp1V8Q9V'
    b'm39nCqmCj21LGVxGfdeMSOEvy486AelAyyGv+j1oUvIjxT0Yg22UywubbzmAUuY7ZnKP/av5KXKgDsQsIw7WKDXBqh++ki84cN6K'
    b'8j07lqSnfn4uq8LgQRUwBwSmBOIQlBew+8ISn1UXGftHP1I5w+vU++rI6TCBiqNGTY79AlNUVppxdtLD8pIBt8yGhVZiXrLGFDhH'
    b'CgH2ajCIIu3FlwhRF78ABo5DzxSkJWV1lw6sO8vRAZbTQnBZO9C8rfG3CQ4SM7GxX+rGbgqEqN0wUQAn3zt8J469Sl5nhR2DCxzj'
    b'RVqcqasptz09e9eR6c0YEatzXFUO+pORH7PIZ8Y2wiI0rwgRXkG92l6Atib768DeSfcBRjkpSa/GHLqMovlBZiibonPUmf6KTd6s'
    b'IDYK3PP0lWXoyENWsXpkb4ACqJttJVVLuG7MBtHaCiumC6+Wfb8lh3GL4P+diN9dYGwyLwMI6gaqUdDuEQXx6/2oD211tT2WrBjp'
    b's9y1kKW7+0s9CgnUaCJgIfRBp+uJlIUPYQ9UAJ0EVA9D3fQs1UId9xoswyOUg/JduIuYkaIvCx6qJnmXDVywV/iXkoGewYukWFoa'
    b'2B+3xQAfHyCQe60EqBHNz+B/WO9EmTC/5TLwV4566s3lZE+h5My56mZ8qEoB60oAsWVe8NN1oYnpeGgG3tZAcg/6VRCfbAMrAnT/'
    b'rTlyeM4OLbAJM75Z5P0JvtZjX6gismNL+lHxhCu+01nFWOtV6ICrK6f/oiRCowxc5Cow7ogRCXh5Z4V49bkM/cIrTLiRG8OiMXlN'
    b'lhqYF0qa2XAAMT6yASRk+6ze7rxzrBC/YKJo6gSUXKIWBoluWSEOTDfaX9aeoMJqHQEUtrx6Ez4UdK9X76socsrzOGAMOov4zXYM'
    b'YRYHKFu5e5fOryRfKReKblzI62tUVepKE4Ilgv8bZj3wlQw/17dXV3kUp+MtPO1yW5ZGIit6JmGeKBB6NRuk5sH4HW4BJcmNOm18'
    b'r9cIEG7Txr/bDjffpthkSNy74Qjgg0Y8SI/T9MYLTUA7ROsEyEULidDP8XfggSz8GjvrdbfAY1nREdqaxGgSIuMbovKY4aZ4LNPg'
    b'b12sXq+z7d25pe3S9SFnS6tG2fGCUFTKgehOPvQVIa8Zo4jXHBapcvmMSc0zh7IwSgwdI3wRwf1Q0QmdbBwS3PEyGuAa8MIYBuwd'
    b'9akqvweaUaNIixJhdQHp+zl7w+wQB1+mtC14z5myO1QS/4ALgz1SLoJXEAGvLxR/hLFmoBeBzhp1V7O4VZKxAjiZCyZjxnZL9yLB'
    b'xKsUoECTevXGogKYUnQS7tW7tdjI37C0RtD9gEiDLufqbxPMBRUbMDjPmpJowGN4r/TCkFNj7fKwZ2xEr+PYVkWSSQLqBjtxMg06'
    b'jIsHCZObdWsLJgwwDTS2avvOVfASU2uZAcaFO2lRS6QWHNz78Twli3isWMOGNa9RWYOQBvrohN9+YAWF0TzZNuKrPA1Jprd5DV42'
    b'x/aq6uNZCCKAncmpqVijeym0nHpGDbQ+vammtogSlE9gY0lMJa7IzJOw4Vz2UA/9EGDW9IlM2VCOtUpNzOq59U2B0LqI9SxfjAqs'
    b'xXprcAtcKia3LvbxHtAPy86QtJW+QRCQnnhrVDb3BYXbgNdGW13Sir3/eWfc/OcfnueY+2kATfWxa6z5zTGSniGoymZ3aNC7h+5F'
    b'obFHHeTdRK7GFzqbTMxglm7TF6v/DCWGRCxo1qrKVGXsblDtMVQCl93U/Uo7Mipt4zTp9XnwxIt6HRao6S925DuWQAOmV8dJqh93'
    b't0wzTn6iTFK7PeOgp7oQyzZGJc2n8MUjYbDVMOpzHZvYrzVtfAUkM0LtaaZ6wDgwMTLmdioRou1WZ3A5LZHDEk4lptLPjykVhD9s'
    b'jIVXjRh1DQvt6l7dAqTJrJ+dUf86ZXzrkcZieXuHyJz2lqe9+qQKjw9UH7vYZ9h1EzfJ1sw07qIp4QX3jg+iUyuJM/3VOBZUCH8e'
    b'tBJZJvu28ZHczBfyg97uZmX0aHZzeOzmPqUTvLH3VtYTvnOKFd6xG1Jxz4VKZqaf/v9IsI4Y0+ecuTY86XuoKbzX+TngLnVkVaWh'
    b'9672PEU+z7D5f7SE0ehPHf1ZjPvVR3p8Wry9K835mGTHZ81pyhnKuX20vbV1LcbUkzrGHCaNbqvSDzVg/odDaDxdkTV2d24jUaJN'
    b'sYUMNjUUMx059tCrIKlgqrixJexJP+I5oIJP+hx12HSmVQVI4HK6/Wwk/I5gZWj77DzFOpMzisjcCkHrj0+NZ1TuclEtD/XSWxN2'
    b'DhVXR3b61FKdyYf3H6pYDTV3+A0Gu2Hr0aKfdaPCDoIG0lQhBwVsU819v555AJobl9JmsM9gQhZbsTnyFd/zB4SRrOOfOZKNfbWJ'
    b'21c/tMJO2CeJLEPo2c0cQ95e+SZJxHjUuB4RYPlmHei+UYnb9lhgK3ppyXf+G7KnjDz2ZyzpLyPHoEnbxeaBGZ+ITWOx8Uk+H52o'
    b'NakoR41Jgu4sNfiWrhu88Ye4BX/kozyMmn/ponv0tvTrPF3d33z0olbRzpKbQ8509w1t5xMj/UT98ftedoXqxPex8DelMTigvuz5'
    b'dMv6/RPf6R8wvUD7O7lC/EjRxu2ts2TzOU2TjQ7joYBxumU8fdDONhzKzBZPpjEspsReeFPOOJmcAysy5gLaj6WUdQE/T/+BlXXO'
    b'dNW3FRPCOd6Yvivz/OQOQdxsj5/iEZv/nu/G7FZLyfaOH3g8eri8CiNjupOywZFLv/GnDmppZQzlXL+J0LSXXl1/ebSpYY952ZbX'
    b'eCF3xaG9S/ygwvg1ohEzJm5X+UDesY8IRsZvEJJofCq8kfXds30s+8WonO3Dn/8BUEsDBBQAAAAIAAAAIVyDOj2MUQwAAGsiAAAP'
    b'AAAAcHJlc2VudGF0aW9uLmpznVpbbxvHFX4v0P8w2gDCbkSupQZtbDErwQksNGjdBHaAohX0MOIOya2Wu+zOrCRGFOC2SmHYDuAG'
    b'duoEUuA0bpsWfXBjN1CB/Jo8iqv/0HPmsjvLi2T0IRY5c+bMuZ/vDOO6HgnWyMEPf0CIk3NGuMiitnBauNBOEy5ImLYD+C/vs0T4'
    b'5sONmOGfBtnOhUiTiqDLzN7bw3dD1+nkcczbGWNJU6Tdbswcr4GMRZbGfP4xoAgjEYEAjidliTrEXVCXkdGILBgWHsmYyLPEEpjm'
    b'Iu1TEbUD+Lfdu8nCiLqO24+S5l4Uit7qteXlwb5HaBISudpjUbcnVn9sLadZBLJQlGA1hhXepgPmaVm0XSI+iOlwAxSsX6Q3mv00'
    b'ZKuV/uZ0zATp0Djepu2dAD5w1iC83WNhHrPQLERJyPaD5QYZZGw3SnP+Pu2ywHHAdnmWgWjB5laD9Gm2A2c2tyyxErg14CxmbZFm'
    b'wVpp4d/mLBve1uuuIbAVGsAVWeUSEJoKpr3iOmG0CwooIj8KA6cTiab85rTUYi8KQ5YEIsuZXuFMXBcQUOA35jrgLuY0nG6W5gNg'
    b'NYuEZhFtxnSbxUB4/tmj8T9ekvH9r4vjo/GXx2T84uXZ6fOaE9A8c0VW4QIBl7B9cTmViETM5pLxAU301XipL4YDFiBj9cmwaalN'
    b'WH8HIhQd5Xz/x4dOS1HWlz/R1BfYoDh5WTw9IsoUcL1kcwH9+P6z4uRBRS91mnkg2kVnDNI4EszoJT1CBwOWhC5Kpkwizee15ubq'
    b'gGWdNOvTpM1kQDiev81ghbmSoe2uHuUbZUIErhesvZ1CVNDELblXCaMvwXQvd/fY9k4kNmbSVPnoy3xkHK/Gyzt50sZUJhT+7LL3'
    b'acKg7smiR3T9IHMSxXltL812wPltRtaIjxqBkglbTVLhbqqQ3zKpfVi7LGNg95uQory6TGWsD9a5Qds9l8XBGov9jPXTXWa5KKSC'
    b'NnkchayZ9iPheF6rnuv1m1Cq20xwFyUr71ImB28FPFjDncka4GEFSYa4fT3L6NDvZGnfnaa8HsdArFQ0bEG1wJVR1/B9H4sOB2+6'
    b'B2pJfl+V//qdKBYsc7WjvUPDh+9F4CR1XRSWUsMFFPrQdFStmv3SZZsghOuM//n1+ONTcv7gYfH0MTk/eTj+25HT6OLWa1iC42Yn'
    b'TvfAhA2LfPziiBRH/x7f+6sm9XkbIrbJmbQoUG+1JuTJoLy3hZalktYYJEoGueCBYqa+OF5rjszFp38af3uXFE/uFqdfGgkwZeAu'
    b'9DbaFF2DcmEUZE1dNWF1IKMG2UDkTARr7w0gsarMkkOKLz4aPwUtlUgNFtuqHdZ1pAmNhzziM5TE/qtsiqRNaEoQ+G3M9RTKhWeT'
    b'Tur69Pj8k7to8LNv7hTfQhn/79HZfx4arWWqNrdTmoWlj4r7x+d/fkLUSShmj4uT09JKMpyMPfTiIEvDHJyznaV7HDqSraOlpfEV'
    b'imw8RZsdaLZR0iUhEzSK+SbubtV8h8orNbVmVrrg+nS6SMbGSFA4NmVGRzqpgXvDciLuwUc4cht3pY/mRc688AXW2Id4acPzx8dn'
    b'L46Kz+6Qs+fHxdFTizCOoKZISttpyvJffVd8/gg67Z3i7hM8XDx5Vjz/2jrcoagjdy4IozhKLsnZs+d3ij/8jhS//5cMiJPvwMFn'
    b'L75DjxefvjS3xUmTC9lQjE4ffVzce3Z+75TUkt6iT3MBYV4FkoogSDIgwwsAP4y/PLEOQJMPeRlHsNCLOOg3BFBIwxnrNb1D1qF5'
    b'LFaNbmbncGaJjhLAE7LeNdDYvCrUGtLhouag8N9NKnqQIPvuckN9jBJX7qB23I9Z0hW95spkae6le4BM9gi0BBcJN+WZLV2lGwTA'
    b'Z23f78QUGtVA9mtsFV2maQ1jOFHrWQdRx13Ae3zo6C7G6wHEcR1mTPawhuOYLuYPco6MvNbhYV122T4CW2i5AnWMOEtK96UVD75e'
    b'ge+WEYzZOq5CPFYNXAgCycMjU1tqQ5+VUAxABN1GHK4cEATLCnJNrdccYDjYMFgC+XIDelw7ppz/HKLIpyGgJmUZPBJW6KEWMgCw'
    b'b+EE4k50dOgSFprdTsMhQrK301yWsXdinFxuAY1bN20nTYWN7ydaB1Qz2sdSpeigsL8KUzU6VYGKsvlqsaEYgYAAjPtNuSPSQaMU'
    b'ABBcGkOt6GoQpxd+Kk+v7YGlIb6iJGGZWiLr5NXOklWybMTUqelOs2u+4UEUlZKvNJTYs5AcDMa/TqHW79I4r/BV3QVcDCG4PgSy'
    b'QJKtBf61a9dAZscBeW5DWiRdzWDGDeDr2xLQVs6emAnrvsShswamXchrtj+Io3YkAtwejcyQWTvJEhXH5ZBssPJoZI63SvWsmFXD'
    b'Owxx3TegYUI2a0bGzmr8mTVpQF5xDkHe0DYw10xULd265Tg9A8qTxUWycMGQUNueMyXU7oOBHi0fGHHAU66xGHrNTJ9//6L49hk5'
    b'fwxz2DF60pITyTZWVnA0Lf7y0firB7gPPeeo+OalPq7XvckNpypY2nL1iqWl88j0rtkrA7yaMmYM4tVzQWsiaifzvxxt/FppWreC'
    b'QM0ps2oXKXNkpe5WZBjYY1el+IIOodFoQc4t1kNO+ZSjAel7CNhmjDCvgN8Uox02DPSksTRjwpmGtesS16471dIq9K8l15ZovURu'
    b'hmg0chxLQ/vxBpwKQthjji7mqPS7sqtoAaG7TCBxGd32zbhgM4fqQzPBfxmJnjtx1qsg2Dq5dMybZVCAPD4uSSFl+zeWtLCrsQAI'
    b'bwtm3b5KykZJ6s9aYJdyQ/VXyyprwTIIbi0Ao8sdqIJAw24Ahe20z5pqdIDQAIYr2CRsuCYdVrXct/yrV9+c8hZ2/aA+bVeSd1wL'
    b'FKyteBOYT0K++o34FEgHUH+gIBvbAMxy5boQrD8QAED0p7eumk9LS9NhhFIHlfi2VHJPtSNvG/DuTrlp7i6boP/mTxTShJEZ5ND7'
    b'r0sOr68sLy97V+S/JQeT9Zqydq9eeysArrWLK3vrrqya96+82tcPUoC9y7OapemMVa+UcNT0S++gap2yBmYMYoWL60nUly+6G4h0'
    b'3LLlAgqdcYdgAzdksaC1S3Q51U6ul6xLMPuS5Naoc5Dg3Wr+lbYSjgJSvLEL1Fh9GSAX12lDs9pxGvh0JkWUDCREvZzWDApXrpAP'
    b'egwjp5NzVBbMkkX70BLx4w4jAoYdmWREQEcEzJDm3R4RKUFLRhkjFDIBn+gl5PU1z58xNoCjjMinlPKRXy4hCADZWEZ+k0O4QtiE'
    b'RHoS1Sa0gzt9RnmOEIHQLo0SyRbHEMjtyccgMvlcc7H2B8o1K63DBgaE/SK5A0JvyJH2HZqFAUMecKCOFMyGD1UWUDF0xJRDQE0M'
    b'xGXdJy4e8XRA/Ej5tGWpM1Gh5wtfl84S/tUZ9WgCW/M5aYAxVwTKh0lbGrGqkhomQWbUf8hoVZnZ0qlxWAefegLxdUpWEG00wmUF'
    b'3G5NbtYR7H5kjT/4bYKLjQFv1LY1H5ENq/oJ+syHlVP8pjClR+gejZRUfhusUXKraiED08jqMeuJuv7I5koTlUzxS8nVfhOSLEvj'
    b'yypXPsZY981VrHYt5C7AWFIREZiK06TLMeUxezXmbZFIcJLuJQindEsuaRLMz5joEl4xNwBW/rjijE8f4GvP58+Lp3eIDYiLkztS'
    b'iPGTh+N7j8gN3q5g9fnjJ8XRafH5I9+ptNStBLIT7GgForTFYX2EMnVV/SmtMh3zoBdIn8B0o+sAekRmPgJIwGU35A+BzuJimQMX'
    b'pMDh5Rfq30Qbs+qOgl+1ylNBS7VpomjdvxAKLy7WhzkszVBheTXOeVZAzJ4Q5qFDc0f5PpRCNGTKdPIjAF9F6smvEldrWx1O4KFJ'
    b'f1ll6gIbVnFrip3hY/1oNX1MJfRFh/FeHc/Tx6GhRR/WyOeSwqDem829msLnV25LGat8vAp91eXK37Dm/+JekuhGhg+Et6SO721D'
    b'7u/CFfUucGlI4ZDyfz/2LK3g8V/k/W24eN5Ly2i04q0hupzOdD9VUrulXpVaN3P1y36pWAZgJgu5rZ1e8jkMDvpLsKb+6lyEuJbj'
    b'9uLighq7SxPUyCD5at9hboKTs/6/iFfSonHA820B51YxNxrtXhSH6AD1lZq3Fz7xfUOOPqubjnobcBoOpqGzdXhJlMcpDWfmUweU'
    b'hbKDz+dDH/I6cSuimhqHnqt+hv0fUEsDBBQAAAAIAAAAIVwA4lGc2yAAAABXAAANAAAAcHJvZHVjdGlvbi5qc418bZMcRXLw94u4'
    b'/1A0cd4ZTe9sv82bdmcVgOFOceggEPGE7Y0Joqe7ZqdPPdNDd89qB6wI+RCEzkBwnNEh7pFkEeZ8YPNhDQLkMP5i/5P7uDP7H5yZ'
    b'Vd1d3TMruDg03VWVWVlZ+V7Vu3OBrX7z5erbe/Rz/9HZPzxiq3fvrT4+aeLv2cd32erhvbPf317dv8vOPrwHbWx1+97q1r3ln9/D'
    b'Ecvf3F3+65eru5+tPv4dW/75werbE7a69fDsrftnd+4t3/2syS7s/PQntVqd9ffZmz/9CWPaPOEsSePAS7Xdn/4Em7xomqRsNnYT'
    b'nrA+O9BOH98+u3uHLd/997MHdzWdaatvv1g9vIVPy7d+e3ryD9T23edAOD198vj00c3Tr27CIrTBboHSn8duGkRTRNoyDJ21W9k/'
    b'Lfyn2zLU4cmMc/+lGUIQHabOLBipM7M0LHSnks7VHz4E3hBZ395e/vNvS5OPuJvOY/5LvhCDn3XjmIevvconMx5T12smgl5xj1+7'
    b'PP0193De116OeZJA33rPVaQOm59beCF/7dVgwjfN96I75KGYcXlysvxn2NC7ny8/IOatvrm3fO9mvuV37iwf/mlD+zvvZ+NVoTg9'
    b'uVWabxL5PPyVOyFevMn89CLTTr86WT28g0Lx5SNAEI+gbfng3vL9z84++HL58PbqHz87+8fH0DMJZ9B15cWXNXajtANhkBY4Y3fq'
    b'RxPE8e7nKHYPboEcAnSySFI+ga31cM6vb5298w22prjbo4D70Lp6/M3ZJx+VsQeTWYF7wt0pjDv74Len3z08Pfk9EsX9gBpXn324'
    b'uvOJaExjztdXFgZT7sY4FIT97p2zP753+t1NMRvOt7PDXnZjNwx5yGZxJLeQXeN8ljB+xOMFm0+DlMH6WDrmMIl7xAHnIXA19PEX'
    b'RmNHAvQyP3avY9sMJa+J+EfzqcCIXVdcbwzkgI6RguX6JOaFxdaO9YX+BqngQdtpHDcWF5ptQ7d6zvbxhabldLDBMbbfuNDsmWKL'
    b'cyRRME2RYV4UxX6CKMRTc+LOajN8l/PUms3mrE7N0/7+tJlGLwTH3K+Z9Xrz14Clpula/si0emmakeuJbRGNjA3BFlw80J42Dcu2'
    b'bQB92hiaLYuezC60Ofhk91pG29EGegZ2FEQhTxHQbtmm08VBlmlyu03DDattj/CpZ3TNYU8BBHniIcGZjt3q0DSe1bOHhKFtOw5N'
    b'2OE9x/UUuJS7BGZZMIIGm441FNPBtD3HIjBn6HmuAua78TVaXhuWYtJgw3Qtote0sjbHbDntEpXB4VTM5xgdt+MScbbTawm+jFrd'
    b'tkHz9bjNAVDA3ZCszoVmFoWLmthGnY2CMCTdia5xnV0P/HTcN+vFTsQcrMqUbe0h1CFBo0j0ta2GeJKY6o0tjZBhD/7iu0CLLeKp'
    b'aNsWM0EPPUDHzv6WJPRGhd7rQcwzer0ojGJdkqnzY9CcvqadRy+q6Y8geBpNuUosTfIkWtlWg6ZubJ1P9TA6FoqnX9d9fayDveJx'
    b'4IYKrUL4D9JopieBz3U+9XXuH/IBqAKpxEEGNNDZ3/SPG9f1v+0vGr7+d/03GuPdypJpWw8OcM6/G+gHf5P//i39HtPvQMfZcJJ6'
    b'I4NnGWh5qPh9Q6J4A0AFkZths2mrsMQCgM3WVj+HXel8yIFfOAx5Fp/Pr5kLOp7yTTyKwUz2a26qgz7Pkr5lkNF7Jo7dRXMUR5Pa'
    b'myGfHqbji9R/Q6+9pgf1/v6bxWrEFG4/uHDFTcfNly9fsHZo8G4xRvL7AOZZNGIx0IuSmlvX38jeEzBzbn2QQ92o54/gHF5F0w7M'
    b'ZCBFsOKEDXl6nXNh89PrEXSG42hOy5QmOBpRp7S23GdeEHvz0I1ZIrxLs8wlt4/MqB3X9aF4gnkKGsQYL46SpD8DBkhJTI71ZDHo'
    b'l0z6rlwuOooLyXEjWezeqOAJo77bDKY+P35pVHObMffnHq/VZvrrwFyapDar74mH1+uXZhdfr1dJGQc/AsX+OShUBRjqUj4OjEH+'
    b'aA/qDSGn7kEYDfSh/HccDHQX/y2GmmWoYtfJCpGcwx43Wy3a62YXxh+Q0FZaVTR6syvnd/NWqzTPuTYkTKURScauD8bp6aHhtXxL'
    b'W7ci3rHuKXsnfH6VRVt7KDYhZ94xGbpjNGbegp4X+Bz3NbPZLiw5TftE6+xBmBPNMzLTYz1d6GmQhlzaajcEr9XXktSN03PJBmUu'
    b'E64zYGpfwPb7Grxol9LjhnMxPd521ld1yLzQBVnWwum2O51GKcX92v7eDJSR+X3tilgsE+tkL+avtXTR6IAvYL8Amz71y14rdwTR'
    b'zPWCFPjUbHdLXmNn/0dw1Gq2Co5mOAEyBfVnBJYSGEGlBIVdsBJvHMXYSIyA9n3oR942tvZ2cMj+3s5hdWcyKxmD0zvY2kuOVOZM'
    b'RLCoQajErz8bweQGM1i3ZzG7ZwCxED/1tWByqDEXbOp2iNlEX1v+039A1iUThNWt/4CQF1KEZp4x3Hu4fPf/QwoIiSHkh3dXf765'
    b'/NP3bPUv368evH125+7p1w/Z8sPfMZnXibQiG07YIFvMM81bbPVfny+/eohj/vBo+Sn0KAkeg0zl9DFkmfdurf7zLqWdXz9avvX2'
    b'8t3bmG/Clvt8lOzvAbvBLbDAp2WP3TDSkNXbbeNnxOjtDj5Iz25Z+DLmweE4hTcH3gAD/7k7TxJICZ4N52BmU/+v+VFAgtXXbNy/'
    b'HTHJ/p5IB34eu37Ap2k2aQxqwbcPoRWwJeB3Gf6zTQIAmuz2ehCyIR7qi0ajhMPsYES08sCO7fb4aG2gWRnWHnGfD4muMj37e/jg'
    b'hlX6RiEEQtuHYXR9I31mBwJQT05SKEDH+kFKjA6Es8MqpEGklUmBBtqurTzG3drjYRjMEqFQTqsrtMmCkJjF2GKhmEILpAOZUs3j'
    b'sPZ0aUF1NFiZ9wWHexXUAVDSAHYYBz6lXiKeZrRPDDMTcrFBlnLrqDeTGaZeONoPEm/sxodYviApSKTLHUVxDSw5iNe2bewe7/U7'
    b'Xfhp9K1uXahhczZPxrXcgWyDmzAoNDLpaUC5idMGZuvNdkvfKpgN+cNW7uiyeRZ9wLC72Oub+APzOJvmAVrAkuI8na5FTz92HmFA'
    b'iCt9wGMauml1dXR09Js9Ox0dkh16tg2zeLYd3TQ79NwyesWzjeMNem53nfy5YwOs0RLPbVs+Z3tXXRdRpec7XqhYXdPb6oosk6QD'
    b'1LOQD7QCdVhoLmzsB3GazU5dV0c97fujzgiySEvfKsyqkKTtBIK4WXnHWE3aY4zgDggJRibiwc4eWtlDJ3voDQbgLDf7dhGXKaz5'
    b'MW7dLtz60z3Px2JS7ukgu6Y8u5LwmE00T1v13Ru5Ir06jjlnsRskEIJOovk0pcqECzFsVszAEgZ0zgLu8a0EfLTHgyMcBYs54oso'
    b'bq5tLeZKDnDU1K1uT++1QQh0DZNkDcJX6LMNA7QGus0e/GvY1f5W1m9Zpt5z9F7Wq6qO4OUx7UOrZevtjgUsLnoW1GP29FZvUK9S'
    b'h1EJTNrWu7rd1jWqFxToq0vpocroDiwJCGt19XWIwma0DBtsRrvbRpNhWptNhmnrLZNMRruLT6jKLbNrdYcoovYmQiSs0wOutfWW'
    b'TWrXlc8I3+kOR14P4S0p4mI0zmDhaFiFeMbRPZe3/ZEYXS8M60szjoF3nIIdnQDLE2lCk5mseb0+53MUGGiOoc+dgpywYOKCGZ1w'
    b'F0udE3RJ/jxWyl+bJaRt9wQjdORo29E1LL9IEcDOtnVuJ4gU8AE2xXT0trFhQ9Y517ZbyC3T6CIz4KXdohfkRtfn7qgDRqDp1BXX'
    b'pUZaiedOMV6T+TGRABbQ6BG2tsCmvIgdEqPkDjld3+JUeGpz3+ZtjRKJLYr5lD14NeBsCP4NFWyKJb8RVt5IHyfRkawcQp4JexPR'
    b'9uRuzcMKic/P0UjwFchvZFwH1KWHlGVsk2pJ8oQOoQ1r0Fu6JipwSn/H3Ni/rphC/awWQJTVjyoDNlDhgNIudMdGrheEVLrROqj9'
    b'G/aXIBxwX06vC//psDhcWYl0B71ZW7dJkdsdvdt6EsbKzoeQ2sPWCx50YEd7uk02q23qnW6Fhy2wEo7uoO3SWwZKQkFJJllSImls'
    b'W3c66GbhuWOUniHoki9Wu/wCo1CePMc1OUcdVqRW8A/MrgOOGwjArd5orkrbBErWKVnPN6jdaeu9NesJOSzSgWldxWupgrwmfCRv'
    b'cgNaetep8A0s/Y/mG8oMOQ5kCbx0nPKLIyyqZ7itEVnE1nla7blHEF+gXue4Ld0C02MQNjD6QIojn1soN/IZZUjYDt5x/RHYbWeD'
    b'KufHPaC5KQQPqMMu8+ape91doJLHPIRVQU7rQroSBpB8s8SL+XUaOeZYCmNvQGKabFZpy0ZhBGWx0FwCF1plPwsdJglMT/7/fL9l'
    b't8BtdTrotdqbnRZsTKctnFZPebJ6woQ6vZbrIbON1rl+mrTZbm3yx7ZFe2rpYJntH9Z3UEML/kMBJyeQC5NQAOyzelbWb+TuQ/RC'
    b'D5oY0Zv7lnLAjPtx3D8Y7FLUh0ya9o3dKYTpDvw0Gnk45/anO9B2wcprjKaxS9CC3oNurzG9AI4WyDUb3WarVGLs2EWTrDLmAdr5'
    b'JgllJJdamgt9emc44iZuQbtVFcbqTnTBpCC/wZBbYNYtB/7rGBss9bF+3LBzPqMlrtr8c6mMOSxI0S0L3SKYTNInoyufKXax+AiD'
    b'cHuDDr3gehwLpONoNuOxLtSFULOjIAmGECanYwiyD8fkDCOMYOJg0lT3EiJbCIAPDjAZwVWTmTVhUaWXjpm9GK3sZaAz8MHXEBaU'
    b'DULAHgq+aZefW9mzlT1vSHhQziWSLoXE+H+zkFwRWRCpWE4UD2DVcP78V0RvluPY4pSo53oWRH2FfVOx2BkWQ0IbOTbEYvqW59DR'
    b'VLfVG7k8o4FgxMlcz6bDs6HncREtOtWZgFngDpFZxADwGKUXkC/5AsPkCyWuZsvDxBXjXpgb1mKuGaUA9C3YM7u7AWibVLbjPkR9'
    b'jVrws1b9Qkdf9G2nQapDpYBasAPN3d2qu6JoHwKE4Gd2v983LuHJn9cZ+tpFmB6S124HpbnIil6Io2m6TRV9b4zFhNS9xhPGZak+'
    b'BfFiMEJEX350HQiLuTt5QkYkeWUDEeBFpJcHKwq2DmNzB7QBsnp6bqFm2CJmx2cIIenZwYDDEWNsDI278rlFqYmMCSzThrCATg27'
    b'bnvYRb6uxx0QXUGo1CVMEAjbYHSzGbriuWXARgIhQj+7rud6lWxB7Afxos8ODgzdoOpEW98GS44b3oMWQSCYWOxCt4l1ix+yG4hT'
    b'24emNHanCUjDpK/RI4a9tW1gwrbVc+q5ZcHxuOAO76IRAUesNnNzRLYFaRfW5bw4JSt9m8ByTBYcDHQ7aAm0UmUUues6vY7fVvQu'
    b'A7YhYrAwHoEtcShblPdfSI96PW9kbIBqOz0Rm8N0XTzLByi1PiqOgf2u728Axvy0jXkghC0Y40IQIIqvDGuu73wqgD3D72402tre'
    b'TnJ0uJ+f4WfHLzRCHPDLvhvKdRFReIatL91ZoAsTOAr1l+oJOvPSYxg2nePBtAvR0JE46wsTrmMms8DMJW9IgwmEPGL4boaI7hJB'
    b'47YJAyLMTfvMAGQhj+k2AzxPQUrc8DmcUTQESTLnynvMveiIx6C++Vwjdx6m2WsxWRSJCzcHYPsP0AF48ziJkCgQcmYMBK7Yzxc1'
    b'DhII7hY4ADohAwvE9Qd8I9KfxzNBScXEDaZixUY+ZcwhrQY34L/i0kEoLDPxxtyfh2oTODZMpp8J3XiickhsyCHHpSQ8BBuFxO4L'
    b'9jcBc7y4KptrWX9dgZzN6VZJ1qWzIzecc3HFC9EWQE08o3gOLB8nrtK43fyWTH6ElIAAzYr7KxO5CX7kzbE40AScz4dUJ3h2cdmv'
    b'abM48ucEuo2V7lwQgxGrPSWg//7v5XJ8NwWGpk2wt/6iLmV1V5moPAKmBdMx51ppSAB5dfyLV6+8CN1be35wpBgfrCbjqUOpMUnd'
    b'Q64xRL1NO9rXAj/km8dtQ9wuUezvJTN3Wso3ZuIkSz17Yf/zHXvl5zZ75RegiTB+f29s7Z+e3Fy9lZ3RsOX971f3H+/tQMfeDiEu'
    b'T0xC58IeJZtoSudJdhYk3/b3AkAUSPpoXfnQfWFyMlrEdAloV6jGdiCW29Mozbgim6qz7BBchoT+3WL5KWxmRBpru0CMTMqnVpIV'
    b'p19/s3qItwk/P/36lobo5F1DuqxUm7oTUO2AxHerujw+wxpqgCdvkgFbDQRAv0Cr3arnFg/bKvRWqQT9SWHBuNDhPE3x2sNiBssX'
    b'L5oycga+yI0XBbMkqNwAWuY48H0+7Qt53f/LH76VNDEQheUHn9BNzgcf7u0I7OdMmeEHQ4snHC6Ex/7+6tOT1X/eZavvPsfTO9za'
    b'DAexVuU73UrcX56crN55n+0JzS8YiL3AMvVmJXGdtp4YHlGrMA3Ia+wRB53i6X8/3tsRY3Jeb20Rr8VceNqFNP3A8iD+5+oCH92G'
    b'ZZ198lGxss0St7XnirAuXzE4UDCAEjO8eNGEy8PgqibBZvAw0+6xvX/29vviBiRb/tvny/cfs9Xd26vHn4KW2lXF4q9v1KoyflgU'
    b'OKTSIuF9/y83P/pBSSwqtGuKLjQwMyfq0WuZRmmF93MKperiGQL4q2xYMdN+KUKB8TSwsnL3MOZk6vdLK3+iUoGJ5nFuQImK1Vv3'
    b'V785wcPonK5hPgeFBPsG7L3C1wxSXOXNt2YNWAQRJehNe0PXY2Hxo0irrJB68tUJO5kzawKyhSfKOTNL3XQ/ds1IkoRu4pO8GVSS'
    b'GNdPhDCKiG/59S0G6wQDeXryeyGIFe6OXXB+aLK2GqUrxor1xDtUWyoPFSNZZV+u6GRUSVSHFQbh1djC7GZ8OipH/JDkVy4xmFab'
    b'Wba2yTYW10BMZhlj03JUW4uXTSmO2MkGZnKCs2SU4OE1hr2Sz+t2Hy2SkPMnCKsM/RSjsPrm3ul33zMpsKAYy0/vFxYh626fntx7'
    b'kimQeAtbIBsycmU4g9GZdlDxKQOt3nR9//kj0LoXAYxDsFPTvDDwrmk6E3f3s7j7EoT58wQvG1+ktlqeIJRRgzt5MtoAdRa6+GZ4'
    b'stdPxkBDMugUwunK1aLEPaLg/VfzyRDgwgjSn6vAEwgUMKK8nPJJTYsP7SbufVM4MuVSGQaTJb8VTL1w7vOkRojr9bUonNqzuziQ'
    b'bKXeGALinQts+em91X99yTCAFLdelh/cYmd3b60efMlWtx6v3r6L31cIH0r3XyBw+eMXZ3ceov1iqwe35ZcU5Rs+cvdg4jLriOiB'
    b'esMahzVJ8WDw1ZSuA5aIr47dwHQwA4c8F4cKq6d4kSnndGnGMkOf2sxRhK9XgnO2xl8clXfShrPSpibnbKqerVlMs1venNXDm6sH'
    b'f1q98x48fQiqBikwXUW6c2/5u3vs7JO7p1/9t8J7xuYz4DR/NZggyvzmXvaQJy3rPKTqYwAWfFHlJvEmhxS2q55p2m6B/DqE7dH1'
    b'DahnsP4xnjrpAipPv8t5VhrN8LuRuMi1cGKRQj/VFyliHawKd2Mch7UC6sy1rJpsV2cgnSywKxNmZYRy/r6rpOq7Raq+q6Tqu9VU'
    b'fbeSqudViEq+vlvJ1zfmw+XUfLeUmu9WE/ndDek4VkbAltXO4TgX6e9xKoRPZbvIVOtZ9rsxh30KoZrxfFq8zIIZeauKukibQIKF'
    b'y3kKqygABD8ET9urIMP2DFXRmbVkSEUlptC7vBzzbARBozulVTVFq7oCSYdy3bNaJSnu/woCm4GfNEdR/DykeLVa4OsiIyOwg8yw'
    b'yKEz2OWDYFAfiHrUmzAa7ME8HV+sDKRGHHlDMex4HWwc4YkZLmcOEufzEWYt4rCNhAXkD4UE9CBc4ILoWxzKN+jaiy++68E7yj4b'
    b'Rum4evkaoXG1gnxTWS3182N3MgtFzUeMbY5AtWuz/v5MEF3XWaXjqaxn0BT3mmpyD4qVZbMB2myGJkwIxq6WIyNIRJePyK3wrK66'
    b'v7wqpXzIRjHfNb7AnZG26JWf269dff5XV196pSkHCpIv413u2ghHjpoEAjIGv8oUEOoqbou4OsDPsPIPyw6yfRR9ijiLlvNQySga'
    b'kdGHWxDfYjb7FX6rCHGL1qhln4LlM2Qg6hyy7VyKKRofiO8TP6Kiy8kXq3fvixmKT9loDjE2w05v9YaE09a4rirCcaYJMPfWwaYY'
    b'ebClP2E3DgDF4FKTvjeD6TWtdHGezHUes3AUfbJAUtH/6q8yi124o412DhTqKpZgql+hUV0mC1GaeWUsm5Le8gpc5gvE7x7E9JeY'
    b'qJsBT6UPp75zwHPfko2VpG8cTU6kGCt8BTAos2yqt6hejRTxCB+h2QA2YXxS2zyLHJoFXeVYCyOnKOVrERwOG1Q+kQNBSgQrCeVe'
    b'JTq6lH2DKhNXLBFqooSi/e/HyL/CP8KmllwqKCZxOqv6fHJr+S/vIYimKSYdKS3Vc9FpSKrqbK037ysOZn/J+UzcEBRlPHCz2Z1B'
    b'DwK5a8xNi48ekXQdv5WcsrEbjvD6Q3Zq60oe54d/2R1LdxpMxAe/0UiOAcY+k7UmtTeT+ZA+6MS0EHxC4Z5whTk4SdLQ9a4Ra3Gd'
    b'tHHsnAGiuxTnYhEKaHju6tVX8RwqIKIQkTYHuwj2EW9fwj4UFAewAHfqrUEpNMrgIBNzFZwIAgVEanAWMF8YpWglmhX9Ff/L1f3H'
    b'oCRwX6tyQUEoI+QbauW8dJrwTBiq5jPlM8zwcluHDVklNl80NjYpz0VjmhsHJClAoYUQLQZ5K4mrYJQysC7QgEI+k4ImDsGs1zSq'
    b'E2TgYMRxCCid4AqNh2gPVOY8kLXQP/s8HCukEIApTCVS9vtCy+5/j4XZh3dWf76JVJei0kIL5TEeDBCWiSAfYUnu9Jsv8VtsmYCL'
    b'pFxDfFiu++Mj/FAemSERZEFq2XNRrQ9cFxFbpt9L11PKolCQB4Zh6VCkoGTr/AL1259mBWqVB1u4kII/T4AvCtzi0xD8fESUuhHH'
    b'jwIsVcY3F0XyykNWLM5kbs/ArZQ5Sr+I/zcWPhTgp9Qd3ug9ZQaRZ02FM1WTAggcKjF/eVOJskGR7dJ7cX5bGivSK2WwaKj4uYS/'
    b'vl5d4K8XYgAvFaMv0ymQyKe1Rl5qwLbmtA4myL+K34HVbF0ztPq6mBJC/MCphEoeTl/+a3RpAlngqwqfRxeyOF/P/a8s0KvoMnpG'
    b'bhAidvwljZmBkRFEUTV/I+NEiX2g6efje+GZyy8SvpefuXpV4PvLzY8q7lxWxUlABPylZt5WDja4m9CfsChAQAzlnJQRwKRK+Pf/'
    b'Ll+9/NKvmrI6nxzkDBs0JapNjFPOAwrmTahKos58iZX3VMyP2iAzL4UXdVq6FP7N3JREltiJ8TFoD1qUy34tp56QaZuluSB+QJXF'
    b'glr6Wx0HKrGDRk2yAbZKRkkFW+oyUBJyJ88rVp99SPtZvmBxjmJlxxdVSvIOuaTyejbG/VVXKOThSJGY2L1O4X0pQSmShFKtHbOE'
    b'I4hBqNCBIiR2DOLgFwLIDXjtqA5kym08yv9+g1Wvw/OLWGfjcu+1a9H2L19Zl2zFbMw5hDJAqCyniDM/XEyc01wHcYR4tBSSCPho'
    b'mGBp2KfrCQJVlrhWaK5ChpDW9xnd75oEU/xOJsNVx1sXh+O81z0u9eZ48HaFvEavVJLKs+R/FCOnjo5CjnT26/KGScO9zmgw9Rtm'
    b'yS7SgHYW1cZsUizEWI1aezufVHzK3vh1/YJVfBGbDV8Q82HB+8SUS8wytmtH2/hp3AWzs1PDPnqDTTTNNXBv4tMf/chIBGUQNu0K'
    b'0KZSjh5WgZYrAPDGcUMD3VoofwikUYN2/Jr3ioYIx01TKylB6St5tEyFJJdOYgZb9Uoo52u62JTi74ucE50B/6kwU3ZqUkwH5Zsk'
    b'mfAKRuOeEXTF42kipji7c3f5xSOmnKpRHnb69fds01Hq6Vcn0AU98s8qLX/3RfYF666choJeLPFivbeGhzx8MksXGKLKKCCTkup4'
    b'EbeWQNSBMQfj6vHnxkHoQySLirCmpxWjg4DqjRwvxqvm8lIO8D84UosYMLgUsouTR7KqGmuAw8x9JX60mblfOjBHD1xGVHVGcXOT'
    b'O9rgic53QhJzFmiU4wvwNev27AlrpxNOvEcOxgyMePqEoUO6bi4IPR8fBKoKD9ZDLDWy2hBUgX/DgqxQWnRwG9L6Ar0kuhrFNc9x'
    b'XXXFD6JbVI5jYFVVQmUpQmsIN1zeGHTEpWk09pd3fs8k8gxGbuygQjbtnzvDfa0Bh3S5DF1USHNLisNyO7C5clUsTgYjeRgucQg6'
    b'ZGceQ5TeQerk2rJmWiGtCf9q1LvfENvBJHyGz5sJ8cZRlPCXBYJqGS3F747FUQYmg+C9lTOQnzGHags2TGjCREbJ4h3G0XyWl6IF'
    b'ooG0aQAgMYMX2BaPJWAEymEJU/nvQyVUQ5YjDsRxiRzXaABh2CznKgNCFABQ61XLPGwVmDFsrUTDiTjTKUBfjjnufU090dBxgvzU'
    b'ChOhRiM7whAnSw0lZEWUYsuUsyQ6FAKT71/MSclOGWQDvdBMeDU0CC8qmHQ2vUjzKlHgRXG0cEPxMerc1fMpQYQcnBno+TQZB6M8'
    b'iFRQlb0V+P12PYeaReUDJpKiuiJDwB1R91AKg5JjVTnFEx/6E3TlQ8SncslUa4v7fZEeicLjJdYFQbPVult2REdxxOaDvezbFlkc'
    b'NjZSVanFVnS4xFmsx5Q43VeSwzx2NPVKhXWHWSI7UBo3kjKfjiDOS8bcr1TEJTF5AGqot323gagYr65jEbA5ja7XgE0Xytd6N09X'
    b'Oo5WtySv3GdIamukFbe7n3CGmUEnwWSON+r9K8kTTnirF5E3V8nlH2jkQCIG0gVm4PP6mlnpWvQaoyCmIEyVU2qIGrJT7MqthbVz'
    b'7FyKs0IWHrfKMxB4XDuaf7M4nK/EYkrtEQRLXjQVOrltloq5WWqrVAIq0bSiakqrulekH0JzFcw0a27wfpimqu/ZzefIkK+XpFix'
    b'4FxAsr+3eUBTFH/VSKfd2SxdooZcsiQF37ND7Ar/sSkX7nJFLD8CUliZL37PwMWqXC0d6FfIz7d0ffH5inPwwnNULwisF/vE/Sl1'
    b'xZsXo+Ja09zddf1bv1xRpbxKS34J6/wdKB2DVZitdMmQs8T3874/YNWLGT90waN0t0OZYMNNHLnCIjp4UXx08mZxEwP97406jf8/'
    b'UEsDBBQAAAAIAAAAIVxJPAIOJhYAAIRQAAAKAAAAc3R5bGVzLmNzc608247rOHLvC+w/KMdooD2RfHSXbGMGm90AwSKYRZB9STA4'
    b'D5REtbUtS44k92Ua/vdUkZREUrTbZ2Yxl7Ypqlgs1r2K3nVtO1gff/yDZeVt3XZOnx/oke6sgnTPexx2nBM50W5nrdzITT1vGmxo'
    b'jYOZ53mFGOxI1dMCRmGM+FsxWlcNAFz5YeCFoRg7ngc+MfGjIBaDVfMMQ7Qso7IUQ/05G2p8mwRZkI8Ti+oIQynZkmzEJ38nDYzF'
    b'MY1LIsZeqramA4xmMHMCWVYdAizLLExHxJ86ShevH9um3Vlf/vrnn63/qumb9TN8/2JbX/5C+pwUFRkH/tI2fVuT3rbwjf5EcjqC'
    b'PQ8D7fqdldfkeHr0/dObHW78l1c7iU9vazarbBtAMYxcy4Oxr94msv7awFv2l7+1Q2v9nTS99Z///cX+8jOpn86N9R/tcKhy+P5v'
    b'p1NNrb//uxix/kYBmR6mOz3tKr5bdqY764V0j4y8fMmM5M9PXXtuivERO+IZH6d/b4YD7StAvWkb3M7lj3/4wfrI2jenr36tmqdd'
    b'1nYF7RwYgUdZW7xbH0fSPVXNzt1bx6pxXqtiOOz81D297eUlO6RdDSSHv7QZHmldV6eeWmSwPPfBcu3uKSOPUWiHob317I0Xru2h'
    b'g32dSAfzgVQPa8DK6eiJksGWN4CYAMnbxu5pTfPBrprTGdib0bhqDkCXYTGHWB9De84PDsmHqm12R9JUp3NN8Mvecl5p9lwNzkBO'
    b'zqF6OtTw3+BwukpYTVCtD/5MrLa38nPXw/dTW+GpTvN2RdWTrKaFQGP6DgD4G007OKSu21da7Ftgqmp4323CFCAQfZGBvg1OQfO2'
    b'Y1jv8Mxg3q5s83MPYtBXANn6aM8Dk0VgQws4tirE6aPsrP+lOp7abiDNsBfznLYse5Cf4IRH/MuhKgrafLM+ANNTTd7ZKvNbMOXg'
    b'2QffPgT2yS6rp3NHZ5aQnlofr8A6TtZR8rx7pvSEu0Rsd5wSFRJR4pdVmAdxku75ll8P1YB72/Tw90BJgUwpOBHoetx50+ZWvutv'
    b'QbnIvIesldiea3upvdnG6xFS1TQgcpuyI0fAmrMuMPGjB9oJhDYndf7oucCejuVbPwi6CfFer9d7vk8QMUZgch5aBTIQAp4eKDLP'
    b'Lg5BIkYilqBZ9gS4Cl4e6LHf5RT5ZP+Pcz9U5TtwGnwF7mVqxcno8Aqaav9ETjs/ZueyQWrC8s/zwXAsnGug8WUPeGDPaOkwyHCY'
    b'rx057UFfwhQ2hkLubNwoosc9VwrVr3THNZmXAFFAVUWgynzgj7WCSHV8GmkY4F7FvtnnNvsHnDEo4WGHWyNVsy+rGtbcgUJ4B8Va'
    b'00dvbWUdvtLQvn9011bVvNBueNxsQ3Whfuja5onLNwgqp27kXuYZmfowcV3BRxLnI8gjINKQl5mGEvGALcsdLEWH/MCIx2mQMhIk'
    b'SIFUUGCEQoxwbp6vGD61wDMowh1FDfRC2YKp+bBOpCjwlFwLKSvvi5vNtXRuHk6RSREl7p4pML4ee9vaeHGvbGR3aF9QMKaBX0hX'
    b'EQdUFGq9H0/kiX4btdFsZVQQO1IOKALjVr98mbdJMpBV8AX2Qnodb+YXZNGqAQ00ipUri7J0gHwfZdsdd4yB/gd4Rt7b9Jjtz6Kk'
    b'pwqGhj1NSC9Ae+s9s4IHUrSvQHoHtSmKk7UKvSyjYVggcADsgBXpqb2p4RidAt0sTUCzus2f91xQ4nnf+FHoNLSR534XuQ/Xtq7g'
    b'4lpbhoefpXm53SIeQqNJ6ieNXw6XzUtFXx3UnxUK0FVupU1xhypCz2XiRuHrgFaw/U0A4hGgeABuXsQU1sEbzYIztKfdxJeSeglg'
    b'ph2wl6MQHSVGLoG/t/ESg56KRzU16gGfGR1fKAAJuu8xyU1RcrdL6IEBeBhp0KMtgx7I0FEparBCEywjoptjW1DwMrJeOw2m6iXy'
    b'BhN3SKaOcwSuvdZYhzGTZEzd1KXeVl1w9FwWYCUHRwMbqmDliZ/ooUDTQ6Cvp71FKEo4QWLXwONmTkeXC+2pAxNBix+H7oyKSCDJ'
    b'UVgFbhhHqbJ9L4J4wxM4roptCXEBQkfe7tpaJ75BceO4g+p3x3QwHg+e++joWNyPV2DWJKO1vemB+WrqcC+n7abxHPQRE0U+8DkK'
    b'uOZWUIlrD1emsH/LGIz8G7tLFA0coDCWzEaZ53tUV1MSm7oWSD0SwzcRQ3imrxVELo12bKpl5tRSFBjzI+S9H8mb+Iwu2l71uPe6'
    b'cbrGt2LvrixplqqdmBFdSnRgVA7tCY2PDX9wsdPSSqqM6XlbP1EoJW9dGAnUoNOEn0a5Fdq0puUwuZ7/d67AcIpIZ3PqKpj07mQD'
    b'fiFPqPSntyXKRkvTI51pLCzdJ/pH3pWLu5rELaAeLW8qA8/VkR89EAXrcZC7jg4nsPpI1xd8XFcRUZT4abTgEURCopkaj5CYphCT'
    b'CQggCZkf7lWwfMpFhjGtL0HKszIuMaJbMR1AXyqIsHKq2EeJ4Py7iegLED/15yOubH2Mh+fhi7pq4D7ErQPx3f0iggUOPAL3D853'
    b'6Kv0cw+Vx5mbHsJY1JIsErQ3LITv7Q1o+OHg5KQrkJ3b4gzrZ1372nP3FHxziADhqUJhJA7p5lyD57kFfbJXYAMjP7DcB/hIgEmJ'
    b'lboP6++xq1sDsuq5pQufiEVNmP0JXBEwiBe59v/umMHgiIUCLRmupnqu2GTVcYn20la437Y50Q4dYQLs5RQUQjfp6J+6qtjj/xxA'
    b'GEYgVIE1z8emxzAaFPQjhNxlt7bmb5s4ggEpoEL/kJPHR69MJkA/kG6QURo3asAJnbKFqtV1uOrxRbL5ToW/QYaueuN5TlkHu/Ox'
    b'D4SlVSTTM2uBmpx6uuspGBcyTIZyNBqAg4WalUEAMXpvz8OurN5ooUMfDnednmJ+wKNaRotLwLBg1w9OfqhqYD6WQ2I036EhEWEJ'
    b'P5kIE5e+92CnItZf9bQBneBwIlkaYGQ6eLdBeUXgj8F6yge4D/g6pqSAPc2vq3jJeGDW1A6iB9tDXll/CukGIlOKxvCC9TFGoL4s'
    b'5TmtgROWEXqF2V82xD/RPWr6soaQjOfM9hKH3La2Rud+5aeBH0a6YU38aDKsEY3KkDEBnj7zoYXuwpT0Wt3DbpdREBr6SUTOQm+Q'
    b'CKQUiIUrdiHyrV37hK63Yu51bbvlytbP/TCM7VWQBGEUr/e/gkgW9A1ifRWvOzx6Em+jIh63Xbp0y933m0DuS0B0XHZQKLnKE/uV'
    b'EljhfYE5LzssQnP0nlZZRtySxrF2IkbfJI22SRYwXUSBu3Oh4AwqaX+/GvZQudqbRNPFwaiK0WsX6thnYXKMYTILwgV2zM00m0hh'
    b'7vgUBQpLk0WT1UPHlhYOnNK5HuyREufuheqqdjVNRoeudia/Zio23NL1S8MW3oD5k1VU5hQgt0IZeFgI7Q5DHEsh4eQFYJLo1p7Y'
    b'+pq2+szzm2g+cq2aWrmxWjGYLYvRdFwHspQua/fl1huFdHaS0WHyp/qerghrX1Cm4W9zPlKQgx1o63MNiga+9zdW+qUgAxE85nAR'
    b'+vFL6X2ZEpYrEtG8JMiSXZvfkQ37PgbQ4aJjIk5HZDuDedII2nmm7/aKiYLz7ogMAU6o6RNtQGTaVyXn5Jn9ahNYo96/kZJkkcfk'
    b'GKHLgmbF1YORgvQHClYqLbYZKVgkImM/k5PDVimQiOwAe0PkKu9RZhDxi01Yin+pzcf4gJl6a/rfnsNwRikd5aebVPwn7pa30Clg'
    b'iO/h081Il6HKn3vrg6EKGO48tRrEMkxF1XEffsfx/YTltJztcjWYDvGJjLc7TyIdJQIfvtrO30vYLV0eAUIUQjDV64UvB9uLXGYo'
    b'1ERR6KOhXwkjJrS8yhSSgzRSFT9PfpQoYS7AnAh6a2UFJpTVqV9YZs2hZYklVRhyMGuPx4ulomc6bxm3Z33w0d0qCEM/8vb865hL'
    b'Gr8ig5OuA2R9K9AFa4bB+V+DsfGXUEIrlMw/2wdXVUx9/VgM3+yrD/MGK7COgygIJZa41KfbWxC7Un+nLDKSJLfeOdYn/aU8JAFz'
    b't1ZMH8mb58IyzV2rVPAhnBQD+NY/WlAojD3m43hThGJiQkUubkuAZPe4Wl2NkIUaUiFLlkdE1xIAx5sV86x37dX8/R4jgRoGNWZq'
    b'AqbkCuIxgvvM0skIqInocQXQ8xDiLGuFt6qgY8ZLvP+9dmL7qZnQGw5mRmHn1DblmUVxIqA2BMvBvAYruDkhW0MEh1N1/l+R2Ov7'
    b'aKkvi5pEragueeQT0+DfG4kvF2cdNIiCUBwPqjPtanYqVdHDOUawBZfp9jzk7RHjKRHU+A+mOHMbJBhn3qr0YKI682OlZLM10urO'
    b'jRdKFR8TjqyAIoevY7xH0zLkCsgEhRk4pQ/DYWkjVp75/ODMYCGkf1RI+ONw+mZrI823tZrX9Tw/8nMtJ4zBb0TvXaZcLFMulvFT'
    b'34Wj0DLaJIzC5HfuZjwSAXMb05iS34m6BrMsCzdj0Vh7omin0Q6JNI6iq72vjjfpftGLgdlAiRLM9puOWC7luHOFRxNZvX0KQNKO'
    b'qXD2ZPo6NkSBw0ePRszHQN5UyVrJEx3sgWuf5FajLaY+I5YaZhUt4Qht3ZfDtA9MKlu+sQSzCkiYxYHqfOXofGkCrWfihfY3oQeW'
    b'AKAVXXtSGc/13cQLs+LarjDiQTL8ExLa7hzSjg1eQliFI4jpX9DretgA77qjxUAgLIOlnbuWGYiWUH9SEgKfZ1ciTFACJCW74o+5'
    b'FTwstqF7g3pWcXMNm8XYfXLQmebzr+RB5ljaBEaOxUdnm/sUpHl/PdCOecxiutOda2rMGciTYAgOdTjzggjDoSTHqn7fGTR64WG3'
    b'L6+20aLiRQueDv/ttQUfZcj2tw/ruTllUUzANb+/tKTVc2JRsGBtJMyb1kv8tztrxkK+1lMwsi2voPtjXeze9gFz/Lgsp+Dq0RXY'
    b'ojdWAr6sRm/l2nDIHd3vKaEtPAvXS30mhD28SGXq3WAB3gb86NsKL/Cj95nr6F47f76MqB4vSjzyQ0zdjA6YUEPxQjHN21/2ospU'
    b'kLTQSH6+lhQWCJ2lJnZNpdU7xIJlPZAcSI1EbWgIJmOwyqMioL6GjmigZstglmDnf/W+MoUj/vim2D2Ss59aOwbJEXVjr4e8MGgA'
    b'bWXvqz+pjbjclqWod4TLescir2gG3h8JVnRMCm1THU9nllJknbVyh0Wk2c8x3a+miIRKpCBAg1Q06jHMfWclBqaXFkZr7JcR+pBp'
    b'JYzDR1hLwpkc+TygkW73t8t6tKK/9vf26M9N+kFie9hL7Uf2xovUNv3Ef1hPzfkNrdf6rjQXkVT1t6sbxTsba83RDbcBbPM3YO2F'
    b'iZ26duz/BqStsaGQBSqinzBl3YohEDJEQn71Nr5/3yUO6brGlc5rhQoKadaTnRi9hE1nzGDf4WVJmd6E6Z37WjXG9VTXXnNBduDT'
    b'Wlh11yuSs9m1TsLSnCswwaDNhneM3QaqpLqDK3Gc1rkQ6bAnnap0pK2EzWMzecv6pzlJz1yxFeC3jHKGBnfZyNEU/olEg8HsWGgu'
    b'LlYPVnzCkcAGpkQo0+VKNOCyRoI+79q6zsgsHW4UxMTifWXxvB7Pey46TJc+Em931yrXIlqZs+8zYFhXg/u5H3IzDCCMYqOXIi0f'
    b'hQsbNqPBfCDwHORlGCLc57kRJDpTBXiGJrxB7lNhJnykPFrn+Pe5Oy7FEv5irSt9amEcJ8VisrlkLvtUgR8Fvq4509TdJnp9mvew'
    b'+0HoRUEgLXWohtELPlZ9P35uzsfsnhhPanjwXeM9BmWpuTaXlF4ZXqSVp0d5CltMLxoii9KaOSLChmNjg8SEwpj/lHdtzIkaO/eN'
    b'iVKB29xj8Fv7+1kTQZiQOM8id8ZaRfF2g6vkJ2QZaCNPXkPcHFMbK83q4krQEittv4YGze+6p5RITktyX/vpon1VEbrCi3zvDvNm'
    b'6pY2bSabuTIGD3p0SrdCnjQeM0AwivCY8NxSF/xcJefneUWg5/wSN8q28eVe8JlqqYUDy4oxU7j3e6+EpMu8zVjr1ePVa032s+kA'
    b'n/0yNgAvmRHbHPSmZjnxN6fl+emmItmLeHx/HyOrcdpB+rDWK89zI2PK7r6gQxiMPS9stdMBvUFDC5mkJL0o1XgWuIDQ2CC+oR+5'
    b'UW7geK3/TFvf4Oss1pcSkH7oTs1QywrtwtvRFiurp5yceDLo6q2vlLXVY1uRO8ejQRgGYaFQonRLj+bFdrbDoo9SJYF23p7Ed7wb'
    b'ZPIPWDpZMlRj/K9OVq/5sHzM5K6KaAB5DO9uR0oYKnRixFWifDLLJJu04vewY4JNs3L2K8RqPLqJ08g05VZv9kRR39TjcTOJES7o'
    b'eyOyNubetUg9I8UTmAUQTFt8PhE0/3IfVWKyA9fvKwUqS+iFujhxlxUsFRV1N6aANIqCIkhUbZ16uUcvyi6uBfAjGD8JkyjRam5+'
    b'HLDWAyU2kuMAeFi27fBPyrrrOY6iOi5ObjoNltbGuoSCxnRJfQWbz2iiGtTUvYzzrtZMrtdlLpu6JQUjw1nii9gVgfCfjhCxk0ew'
    b'eiXtemBK8JVZe5i4He/wJ3hRYs1//ALtB2UxP967fxwvu8NT0lRHvjw+BT/S2ngpv0SKyYsLvv2nZ/rOmpd6a5z0UXbtEQK38eJ+'
    b'LF1SZZ9QmP/3kfVTW2gUxpmeNJF5Yxf24wtiS/NVpy3uVmC/47/iMf/ghGhchn1JV9CnCwLzbWc25MlDRA+5ORhT7//IKVcQTMIb'
    b'CIr3VASXKWpzCCkaK2Sr5Sp9kN60/flyvOoAjHrvYry17ks+vbhmD7Amqn0uQKH+Dpm5dCs6JHhpS20Hl85B7YJXmwE4bPUKryKO'
    b'PMK5SNcapzDaVEsDYDcvlbmXxU1BsUvpvl+sgzKUDFw9bl9ckpSvfimH5t9kRaOJBJt3MfdOT5ozEpVBubf5c+snOFe5+6Pd5bmS'
    b'f1g07eCGrpe+rudRLqJ6JV8/uZgzzqC98j03lY73nZd00GuQXD8Rkon9S1UL7aC0kpqcyp5IH17VHJF7S3OMjID3yOdl2TVhTSQM'
    b'tm9aXYSprkFQNTsntM3FcGFazm3I6fWxGLZwQmXpGKt1amepuO59MUvRqCpc9UL4orStLaVJlfxmurxtbUT7yq28+8ql3qQPVSEZ'
    b'K5C3RQlAO6O65mdlEunbQRsrdWxSX7v24KXyvYeZcsr9Lq0dzefXgi/a1SFbuSVkIqFBzicrZKwxiHiDL2au0Oq3g018MJdTJ4s9'
    b'Vwo0RBcpfRNfScl17RcQIlX2Mfd+XTPobHlNmgLu7o9yOmexp+BfykDP5AjDJStrSeJ5cpDOTz9NAZouBnHs1LTZhJ8xCyZ30CXL'
    b'8ER2I9RcxVVjx333OTwV6QY5uOcnpCcD9BlzIXdy05TwdGHEb0TL7jSBS/OiZn7hvzrGYxdNG04KJBGevclcBJInfEWPe2b9Lc2Q'
    b'NOr4czOR+pIcfn6qyl2jCtcwkgTzqv/C2Woy6zccHe0qslyqUAh3JSriXwUZf7B/mETgh+mGzxwKqT/9Jf/WjvaE16XANz6QlwrC'
    b'O0xMKL8ZBv/+P1BLAQIUABQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAAAAAAAAAAAACAAQAAAAAubm9qZWt5bGxQSwECFAAUAAAA'
    b'CAAAACFcVQsCcRYWAAANOwAAEQAAAAAAAAAAAAAAgAEpAAAAYW5hbHlzaXMtY2FzZXMuanNQSwECFAAUAAAACAAAACFcdg4GjSAN'
    b'AADuHQAAEwAAAAAAAAAAAAAAgAFuFgAAYW5hbHlzaXMtZXhwbGFpbi5qc1BLAQIUABQAAAAIAAAAIVwce8WVwQgAANIfAAAMAAAA'
    b'AAAAAAAAAACAAb8jAABhbmFseXNpcy5jc3NQSwECFAAUAAAACAAAACFcnYDnhigGAADdEAAACwAAAAAAAAAAAAAAgAGqLAAAYW5h'
    b'bHlzaXMuanNQSwECFAAUAAAACAAAACFcfHGihUkhAAD7bgAABgAAAAAAAAAAAAAAgAH7MgAAYXBwLmpzUEsBAhQAFAAAAAgAAAAh'
    b'XL22AHiZZAAA+GQAABQAAAAAAAAAAAAAAIABaFQAAGFzc2V0cy9zZW91bHRlY2gucG5nUEsBAhQAFAAAAAgAAAAhXDjzn9mUCQAA'
    b'8BwAAAgAAAAAAAAAAAAAAIABM7kAAGZsb3cuY3NzUEsBAhQAFAAAAAgAAAAhXG9Tke9pDgAARyIAAAcAAAAAAAAAAAAAAIAB7cIA'
    b'AGZsb3cuanNQSwECFAAUAAAACAAAACFceRmDN/wLAADhJwAACgAAAAAAAAAAAAAAgAF70QAAaW5kZXguaHRtbFBLAQIUABQAAAAI'
    b'AAAAIVxfh1+0mQQAAFYKAAAMAAAAAAAAAAAAAACAAZ/dAABpbmZlcmVuY2UuanNQSwECFAAUAAAACAAAACFcNk42IPsLAAChKQAA'
    b'CAAAAAAAAAAAAAAAgAFi4gAAbGluZS5jc3NQSwECFAAUAAAACAAAACFcMbSWQFgEAADYCgAADAAAAAAAAAAAAAAAgAGD7gAAcGFp'
    b'ci1tYXAuY3NzUEsBAhQAFAAAAAgAAAAhXOSRzmyGBgAAHBMAAAsAAAAAAAAAAAAAAIABBfMAAHBhaXItbWFwLmpzUEsBAhQAFAAA'
    b'AAgAAAAhXFh9KwtXCwAAbiwAABAAAAAAAAAAAAAAAIABtPkAAHByZXNlbnRhdGlvbi5jc3NQSwECFAAUAAAACAAAACFcgzo9jFEM'
    b'AABrIgAADwAAAAAAAAAAAAAAgAE5BQEAcHJlc2VudGF0aW9uLmpzUEsBAhQAFAAAAAgAAAAhXADiUZzbIAAAAFcAAA0AAAAAAAAA'
    b'AAAAAIABtxEBAHByb2R1Y3Rpb24uanNQSwECFAAUAAAACAAAACFcSTwCDiYWAACEUAAACgAAAAAAAAAAAAAAgAG9MgEAc3R5bGVz'
    b'LmNzc1BLBQYAAAAAEgASABQEAAALSQEAAAA='
)

if __name__ == "__main__":
    main()
