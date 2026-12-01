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
    b'UEsDBBQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAALm5vamVreWxsAwBQSwMEFAAAAAgAAAAhXHrATOkyLAAAEYQAABEAAABhbmFs'
    b'eXNpcy1jYXNlcy5qc6197W/cRpL39wPuf6D5YDPDDDWSkt0PJ2skZLPxXXCbxLD3DjgMBgtqhiNNMm83pPxyigDZnuQUW77IiZWM'
    b'HUkr38lrO49uM7FkW37W2QPyp+xHkfofnqrqd5IjO7sHJBaHbFZXd1dVV1X/upnPO1Zpxlr627+xLHsx8K0g7DWqoX36b/8Gb1U7'
    b'7SC0OothtdPyA6tkXWy0a52LxXN//+aZJvzlT37tzfnN4LR6o+V7wWKP3ijjXcta+si/PGWfaTSbjfb8b3/TaPm2azXxvSk7fvoo'
    b'ftC34hubR8M+3F5sN0K4e7BqL7v62+95l377bvtDvxo2Ou3fngX6WIlG58lmtLZixVf34qebVryxEe3cl+Ss98569jKSq2iMthdb'
    b'c34P2Gz7F61322Gz+D7dOdPptbwwb3/UGfvHc0BjqeVdarQWW2d6HtX+q8Z8Iwym3lx2NGJ+UPW6PhAL/Ushdut56Mz2fB5/OsWe'
    b'3216VT8/Xn5tesbOVcbnXau6gMXyS/Zr9pT9mtfqnrZdexqvmyFezuDlPF7m7Bxc/utih+7n8P7/efPvTtvL5epCxXH4eNUX28Qe'
    b'DECt4bXzF7zmoh84bHwtq1G38qfYvWLTb8+HC47V88PFXhs6otk8zUrxAkGnF+bznjtHEuKNzTn8OR/iRg1a+p4XLhTrzU6nlzfo'
    b'jr8hSnP6xtOfvWHN8jtloFOxpqy8+jk2WSloD53xN4jUstHAf1302mEjvMzec4XEyabyatloFhvBmQZIgc9KO1A7G/hinY0zu13g'
    b'RIooMcCTHR/ei3c2joZfWPHXn8Zba3YGI/O9Ri2/4Hs1vxe4Vq9zMeDymGQlNx16c03f8noNb4xKlOxcgS4KOXtmOkQi8Kc3kytw'
    b'esWW180vlGbg1QUrqHa6fsmudpo2lijkpsfDhZmcU/yw02jnczmnwKqzLHzSm8HHjOJcp3YZXkHeiGLVbzYDotqb0SjDc6RMT8sT'
    b'FVGBJAsjj4+KQbMBYjzpEC3qOaJVg6L0i16sGZwxjpJ3iC/4i90yk8voW6ip5udB93mXuhYMeRNGG0Qw9NthkO7jgFkHq9r0gqBk'
    b'Q1dXvcAf63q90LZqXqj9xu4H2tD57AGUpQrNYVl4E9pF1SLP9EvUjjd4fYp9Uw07Nb95ttepN5p+vrfYdq2211JCys1GO+xdNmzr'
    b'b996/61f/8v5d88X4Z2gXIZ/i41WdzEEU/Xxx5bdaHnzaPfwftBtNkJ2SbVVWB/bH9tOxVDYpbDrWnX8H9gI28tQI9VcrHYWoTGm'
    b'ui5JZl1WCl4xXoe/k1PWG6+H3fE8/luow39tZzmzG8Ke758D3eq08y3Xugiae8ZrNBPdgFUiU1Ai8NtgfcwuOf/O++c/OGeaIGwv'
    b'lGLFWfPN3nJVD728g7pgoRU1/NXrVGGO6fTAEOGbdO8f/csVl1qEvNJtMCJ+EILKGOSavneBZkCcWt4DVZEWEfmrBfjaO151IZ9v'
    b'1NyGmoYVBZCapl8zZ124ladaXclnp7ZYDYMymsrTgkDTh7kNisHLE64F0g6DCNdjk6BJfh0v614z8GX5iwsgoVYem1XG9yrcUlsz'
    b'1qSj+LIUKSx1WjMNxHH5Q7e6GLqX/cBtdyo4E0qCWlnOAZs7eiB9tXyetbX8YWUMO7kIlrgNP5xx+gXzatPHn9Z0yYIKNFq8kURy'
    b'1oKKwW63O7LAsrigqY8NSXHBC/L4nuPwQSoGfkh33CXWPhfpufOdTi2YmnDnvNpUueLWQWancPCAp1q5UVlW3c1aPw9t6RIzRHSe'
    b'E1XFkAkkEPYWwwWg4LBXilBBsbsYLIAkqMIgyz5/TowUCvzRsjkRV712rQEGjHlbxWKRV8+m0LxTKULfgi7k51HE5qkyPrivvQa/'
    b'sVlWqVTic2VeqSc8lr/Q7swzRhxZv6w54SwsGb0uSSA9rygkCGqccKxT8Cc/Z96UTolZGMZ3bBKGd1J2ES82p7VpzNMbCEyrFswC'
    b'PWrA2Bz7C7T41Rh/4mR3MfRoHTpXtVfpupCrOtaFfwXL09g6zqB99HgIjkR0dRDtHUTXb1tHwzvx1ooVPe0fHQ6j+y+so++H8XPw'
    b'WXc2j79Yjbf6VvTtw+jWuiz45fdHh5/Fmy+ie5tWtPc0vv4kurEa3dgtWscbm5wOeLyr8dfrcR/o3Dk8OliJtw4sKBPdP9QIHz3Z'
    b'i/b7xxsDeuOrg2jniaJmG81m2izVWGsdWMC670HbfGUw+Y0A9NSg0vMuWqS1rxu6XND13HiBvK+SqIA5YygAdmDDGFJcgM6ZZReY'
    b'w53XSyZ0owMjRlNQyUoUZj5awYZe+wFImf4g8OwUkFwhT63m5gUKbx1A17H6gZGj/Re2WWOPpjmhimj6z4MZICIol+gyNWqlGW1i'
    b'++d3z7/7wfuGHS8yKk5iggICQDfPqxAyjl0zCczx9vGnIKHYOOLUhqvo6Wr0u8+goZIV9nrBPhpu2powK/UXwhs9WI0frEQPPgPh'
    b'AgKyT7Hv7g2Pvj8QcgnivboKIrsCxbkg2gWoCmpHEQfBe9o//mpVE16UUFkepHwXBDIePAS5vEXiuiIYZhYQeY0HK2l5RcZ15ePG'
    b'hbdA4zh6BBVqygiVSxXpvwCOkdNo/wA4AsG4frS/I3hhbTxeW49uPDzeeCRaIBr4eZ8XzOD4zgo1lHcWNflOvDFIN2OUuRg9AvHW'
    b'Ie9AZNxgFc3E10Znb2zH/R3OxtHzNWwj4yS6OTiRe20Uo9tDJM4HcwPIrQ4oOtKrknGS4QX2/Hn4Q7kCCkGSznvZjjf78bc/QHyL'
    b'Tbp7EN0cwnW80Y+2B3i/UtbCTaQw/nOnglK42wcW4fU7L6CYFV3Zwtf4DzCi0WPovkO8N8CRPuk2vFopI+mf/byS2Qjo+wud5iJe'
    b'C4824cei39pCx93QXXD44H6POX5sPlZ+X096BDhH9oSDoc/KrWLYBWdswmElan4dAo9z1KPnq+h/zhZ1DxAVAl9xkj5l1/d7J8Ya'
    b'Irjocb/ZbjW7tu4zm/GCoLvQmF/we2d7frURMHtLHL9OFRbryDtd0b0W3Did5uvMJLz2xuu8HMYV/LLAifC/bdOjAmqTnDxQgO5B'
    b'8jD/iprhToI7w6MVSscVAIXhxhPS190+mCOLW86jxz+gXdgCaQfVHK6AxpPx+PQLEND43pqmaHzSlhqFHHYL0B9th1QKKN9CixB9'
    b'd4g6+N6vz6KS27KVWMa13n7/fWYAW+Ie6R9xo6wRMGOYVDvt+ooGcoJQcfzNNXQbjm//EH+ygk7B8cbDoz8O0PBF362Q8fh2GN1+'
    b'hPpALd7cPdr/QbTr+Prz+MEGvhZ/vRf9bs9CtX0+EK7H8E/0CM3CdgZjy0pAURdEGiohpkzGQBze6vW8y/nJNxzUmmZ+Qg09TNVW'
    b'XiiX1amjijmZqkFTar0J87qjgq6uiLmIFZBP1M5wAYovdJo1h3MAWgh+t5Vy9VveJRHBwGUepnpWPiGZ3iXH7H4Qp0+/RE9PzsdY'
    b'CPRc9cWsumTSwlxBeyp5H6UIpMO7xOZwnO75CIF1jr/+77xdMEwuMVgExfcvfVAn3uAVh3xCEOff78Xb66Z4RcPb0cqaOYnwVtD/'
    b'bNhBPoBDEHaawr97cTRcP944YDRhStpejx8fkOTeeIjzK9CNr77A6e8VpCQpulf34gd9co9vPDza78O8CC9Z8dON+NM1rFSJJrK0'
    b'ddPwM/ZfgLJwKUXuQOeAu6Mn/42qeBUZuUW+9pUtoA5yDATIPzje2gNNBfKo5by3rt+P+99TJ6S5z0wCqfRHI/ilH4SJSSPseY32'
    b'L73aCNPcueD3LjT8ixSsjaFlhX/qbT0GoSlH5D0cMwRjz3i6BD3partt6+5RakozxFhwLC1l0nQdDa9o0hBf+0y3KQefJOxiNHx0'
    b'/NV9LmNoTHf20BqxEEWMMQ0T0sYh3dnQyVNso40PEyy6Wt9JixRZ2seruLxw/LWwUpr64fyCnekYWoV3pc19sH08uJ1lY0f2iJLU'
    b'4/94Ee9Tnczc8pZw0YVQDF1H9Hd2b+FtrG44jL+5IrjnnMbfrEf7h8CZkBTw/bZ5J1KFRFVzZ6Pn/fj6MzLzWzvxg1tMcnUDzgdg'
    b'68nx9qoMBnfjb3Ze1X6nxKoWKqkycn5cggyPiGXNhLOkk+nVdb8+oS8qOdbjb7MsJkh+pxd67aqvgnO1HBUudFC3WJ1q7oeQLtre'
    b'jG7uHn++F+1Aa3ePrx9Sd1IwIF12OdWB7MY3tsyAh/vpELyAdLIpOWWBbFUnBGRCSPj0SXUdDb9AeyJn4hWIM0n+1x4e9w+YQt2B'
    b'4VCxR0oMWTMLeeoamAeboffW2ZkJClyPHq/Ev99S1g+EB+T6P8iEDQ8hzkFJIR5WtMCaCIlI2Yy8eGCp2mWLIAc4ZMmNn6Bi8fY9'
    b'4MF9ic+k+UI42TCXjFTm2mhJFSJQXfDajaCVkoKRMsDG1ZqcmBBM3nxBYdiaa51/74PfvEMy8GAt+nJHzJs4R6UVlbFLZufqIL6j'
    b'WxLBBBMKVF8ueW/8HN9Cc8c7tE924S4o9saaaRTYkJnVZQXJ2kyj6Q39brTnzzTC2WKvU31rseri2hwmuoQjz0qqm+eomKajyWU2'
    b'IkqhSsYCHCdCj6ngmFbdjFXUE85SsvnogY/D1ODHZ0dP1mEOYHJtvfVPb/MZIc+7ohh2zjQu+bX8G+gY/fnTL6CPVD3GU4f6/Y+7'
    b'ZKSJOtrv6B4lJchtuAJDgG72K8z+Sd9FsZ7nFg/VkdsMFN3rA7C6lD9gowl1QjyNIbkYZW6EVoQEiJDbVEYLfCB6IlgH0cR6jq+t'
    b'RFc3NYsGbeHRv5DagTkl0AS085LGOiPC4xamYN6jpZg8ywyeW2wnvB2KLEvyqVjD4s6L9oDfMZOxBDYoLdXCKSNRAiFrfSpDlW0X'
    b'ItgpVC/bBb9nCp1Je3lECr1UFpIHLn1q9YlCZBG+90ozPEaGSYv+stBctAJ8eu6Mudk0eeLvZJoOe7dCmUMoWppJrSnmNcdv1j7+'
    b'5CZrt2VPaX4JmGrWcWW1EOY4Wt6+NDMHcfSYB/+Y8/QcyGzJSH1DEde62OmZ97XVAJ6Kn8SSHJmgyUi302iHeb6gyxfkE5N72KB1'
    b'L40k76AWtB+IQu+wFxMTvddsvtX0emjkkUTRB7/5Mr50CqcfHJ9TNKUkXru4gOuv4mXDPTDmzTOTImGJsydG/pQ6A+cp3qU4GixF'
    b'fPcRzNwYSzGHU/q1O30IhE6YtqD8LpTlSglmR/gCbE5EC8EXBV6aA9CdDeoHFJ4WFx3plFEPkseFQ+zwxXnbspPdg8vAgehSQapI'
    b'K9ninR+foYTlqQQb/ZnJWdvKH+0/iT6/44AoalTlYn2tcWFmuhbOyPX26XH4NV2rzUwHYa/TnocnVDmttLM71nTQgpGaOTNpcbyB'
    b'tOVvEqyAPdZhC7npoOvpkAAYb3sG8yCbO8h5rgA36FUoNgM81PAf4C2X5Ul47eAiqDdw39RIklAHiJ9g4m2D0UTTiXbz7hDsMq3T'
    b'wPjdBINE/Z0uGF39A1l5Xoo0jJpUa0pWeI6xczHQdE8MSpmNistcK2vcdL5c5jyJ28K9wtuTWh9WTPX3LzRqPnjVJQbGsNkqu+3a'
    b'vxC5iZsUbMB0TIlblvrSRV8khiC8uL7O36B+wXz0EIz3rC0tJKFpyrboArFsgUb+xhPg3NARTN3qSTv1nN1W75+ZtCsuYXMkh3xS'
    b'HVh6OzjfMK3Qyo6GqOnOKMMqmrAi8y0wDR3eg/jLih8Pot/vRY9ZegyCQLQGcrEgXt2EOI18SznzymwiLRNs7x0P+vHmQz2AHg7i'
    b'wRUeDaAF6guDw2frB7tHj18o7Z8e787kzDFEABqbkkcbVR1jQjnUlHuY5c6N8g2dRKzXCM9B73NoHGOFhDa/RAJLRJZhDiqrn3rV'
    b'3DHVpNTNrjddAtoZpp4lZHzeb/s9oPRvwuXl/IoltlmORLLNgijvwju0ju/AmKPIijBt0xB/dMZAKmHcSTK2B2o9LFMDktImCYsA'
    b'AzxerD/hBKNKMBnGHxWXN8RN0WOxpskpzjkgwPHWGmWCMULVWkCJvqf96D7ILJmshH6c++BtrBR96Uma5oYr6GbePQTjF93b4jqJ'
    b'dQjhN/pBaclE8RekInsHmJHb7MtaVwco9dsyn2R0CDq88FYyMFML33AV3zk01x/17lMpJ0pnyfdEL+2wyEuuDSpTPWIaJkU0TQiR'
    b'ojzp8z4lSanmH58JeymnguMre0eP12hGAC1/dKDCEGrK1iC+sSdX34xsVyI0PCCf5KsDMr9f7cp2HZCXD7ZnHbsNw1pMQ5HdowgE'
    b'LM5X96mu3YxkELMxlAJI4MbY7OiKWWNKXBRM1dFwYkb8gInOptftgtoLF5cgMIFr+b1ep5cIJLqsTBbKSlseKCOCEK1/BZcJPphD'
    b'BDHZrYYfcPKO5oJqby4xEM0yvocEjIUjHU3LHM2EdXQcAio22otppFTXa/RK/GW5tnY6QVw0jxBL+AZQlPcQs4T3XM6kG7anJtyw'
    b'C//U8aoOV8s6SfnmPH/TwY6pSFyR9HPMABZxDPLVFKioW5rplmloaO2yCx5FoctX3bq0dIeuhwyAjHiDvzfmCQII15lDChCKdJ2x'
    b'vIfXHl7DI9UQj7MBocjYnLrG1+WjSe3RZMUROcFlHddOAdb73Lld6sG82GlBBHnjIc7T233QMtu1gstB6LdAaKsQbu73jz99gjdh'
    b'bgobdfB2IcY6fHJ85zaPKCX8HWcRVj0uMvGB7vm1xaqfz4ed0Gu6F6AP6KpwwZ1wxg2EdBLPLRYA8gkFqHutRrNhKoD7vxsia+oA'
    b'PgJqQnlkbOyOjHArqRgPZ/rSXxy7GgsUp0Q3MGgfBiaO7BoG7kO3olxJRjZcrkupmJpoyMK8WNFbrJZU88CrwLIO3larkqLWeV6r'
    b'w5B9nISTFVGQHAYlbphAJ4O8Es0EvMhrf+TXSrQqitjJVl5U6OaZ7yRUtQLSlejxucvnWeKF6iP/i+UaZqR+a1pdlNhZmYtIdh8E'
    b'4pwmESNTCr4kSD+7prtEqz7ppN7G3nzF1z30KFMB5JLRYLc+6UI5F98/MzlFZKBa+g3eH7uBhIRgLyfTH+zNMY9fmD1PsIizYDVR'
    b'19I9mJd9zZNZqEeGMGgCjeqFC9rt2qielu4gKuYoMqivJ5MRDTWbAmFu2PCa5loj11X+7G2Yt3qdJiMXnE5JK9eVoMQEklbX0fjU'
    b'SzP14kulyVb203bS2aZ/lk59iQLdGdq5IIwnGy2PCHrdmdIcv5r1pubSYU/JJJg3uE8xKDJ2Jp3uQifsvCqhU9mUVIb0crXpv73g'
    b'Vz+SNiFpGQkJX+JPXdqcUBqFhFegYrJhp6Bze3Ubp0KNC7zLdgTRE2HOMhbOZtH8YPG3kU22Tytrj5ABwS8hh38F/F6BPpqLrTaj'
    b'JtCkJN7vImaByRawV0qwl6DC91m1oHWM1ElIfkKVlFnFKXYWvPY8GFuJ19dhW5px5XOQDuzGXj6lQcVlF5qoe1ETm/oFtxoOlG21'
    b'0Z047tJwjktaY7VCvLJTSmjOAh+Nasi3DvBtYYQmUM6fo3wP08wGPiIOg6kERlZV7bi8r5azpjcCnvi9ulcNF71mSVMA2hiXVBAG'
    b'YGXz2mWXoFspDfEvea0umh9W6idanNOZxEqC6E+yNGyrBVt5dRXStMTdwvgp/LdpG8rK6xmB1zCSrqUlnIqm7OPPPzt6tnM0/AI8'
    b'NdJjcI92b8Ubd+gWLrUnHb1mo+17PSjW3zkebBzfXTt6tiJdOl4LB5GWWPqWZVrLGdwhxjJaW4mfD+yU6NISsei6E5fiLd5LpcTy'
    b'tHpOCXcNKcvXTGW+4i9ctpYJA1uvasrM7WuL/owky3fc3Yx2CEQhAuIDnuiJ1gciD5CF5NU7KNk9o1dcEwVHLLjq1rcdLkjHUUS0'
    b'JpG5y2eZRQEy72F5tE1Ly440Z2W3ir5iFYO1KgRrMxNOqqKqtzi/EJZYfczjUO/V26BgExB2tBpBAPYyu1TYpVKJEBe1G0NFoYOl'
    b'Eu2dhTum1ZgtcgtjaIqyMAsgcImKMeivVkxDrV7xms3SiUirVL/NFilcPm1SEztVmrS9Bf4Uu7gkAE0Vv9HIqt6lpsGPmQmDkBGo'
    b'K8MEFrbNHCHWRLPuWQEOZg9xZY5NGL9AZF/8zW2ZIeNJn5XECtLWAeLtERDy7DC6sYcSf7T/hOBWEquuJeuGf6K8nAa3Ws+GCpls'
    b'To0E2XBMDZkssUpwdQ/3WFw54NvBKV/IAfpiN66eHKeFB0ylGXyO1Ek5YFrfIoLcWK/YGqTYwPQtAu91mSzyebGAW1JYynEb7T0u'
    b'/W3f42uDEgWTeJeLs8KYffplvL+bzfRyts4wpaRkPSleQjVMUBBulxHSQu9lSIvilZWYrEiIDo47Ex3WNALr2AVzoAVUnbg5iT4v'
    b'gevD7ST9ZEdIAOC1rfjqEMhkSGlfJpE3RQ5z68VoCFtGn54SnZpc4ADzPRrHQk+gBAOwzEwUJxNjwGc8kbpHlIpdgBcM+IlrpaAs'
    b'HKpiFCOw3rVVc1GNtduKrt+Pdtga4lcPUad1PHpms5fZ/sKl1Oysz//MuwfvCfGiiXnagORmIsE5hpyBxznG9vjWJmazGe5WAkIZ'
    b'fJirbrYZmToZZIkz9G6fEvGEt8yGpDLwSxaCLiEFmZ2AGyEypx8v/AevWTd6LiDguZxjA4oYgplS8RcEQtCLys2gSfdbcGUUFgD1'
    b'aUZJPKt3ZxgXCQa1PUUc+0lgUIIbaUBbAz66F20Rzg3GiXe0MMDgSYGUPT8UwvfsUBs7Qg2txRuIW1ArnuQFJ9CH+ztIjcEg+Fpm'
    b'Hpy3rGbqa/tmuyzLdggTcfUP8UbflZsujFYlt3SwynCFaQItBC7o2AXWcTpMTzEjdl6gdb8+yNjklGFPVJ/z7hMA3AMJxxooyK4A'
    b'ArN9VUmMJ3931PgYCkSDai7fsQF7PIh+h7Dib3ArFcJUX9U2JreQaHOJvgctCakWnQeTh+xHE8aplVDValhQMcMoOKh8o62NTSbN'
    b'nwwQzQQm8fAzEX3+JOQKj00xrMrAr7CQziIYCy/J0o7ZIi+BLZlYllzBjJqJ7VdGtFQXOoHffpcv/pes/+Wgs4wuvRFPprNr/4AJ'
    b'cLFblu4UR6Rd1EN9z5y6KzIuiZTnggf3qRbFTZq4fKbTljfFtjxRH5KjFQfwBBLWW8QlEE14835JFQ8a/+bD9JmfnJh4XTE1bhZw'
    b'pAxMwij+LAezX84EAC0G/tte4Jdy011NFoIqDAqGlhYikrwGUB/r+VUQG1uTy7xgC/gQl4UcAaGoIm1ZX025GmwH1HNrRfO3k9AC'
    b'skPMAb46mFWCr9bC86n+YOPHVIUM5YPt422Jc84VzBcKOaH2uYLqRLqLyp4r0JARNU2DCOVLm0dwOrq6R5A8XOtOxAvUC1mbRrJ6'
    b'w2CUuufrT2nX4HMB4zna74Pjqm+VVTVpXc0BgnK7IZupztHoYX/DuFGrwGTSXwgluRjx2+PJ505CjKw87xgokhtP04MyDrUdwqno'
    b'xnN+5pEhDgp7wS2zoFLnVBCurw2OeJY72SBrkqGGE5qXyxyv6OGLeGeF52GoX9XhBuhasC3TN4dW/OVheqITMp4jDIOhVBzZx3Wr'
    b'8BKEX44PmDTkCWyohIfkXLZIAhERWE08Z0quK76ckA4JlIT4oouE2bqUVs6GCvKjpErlnCBSLBZ5xoiv5muLjW6OcZEzbXR9ksP/'
    b'cmQvms2x+mTOFYxz8BxMZSwcxyd96HrKfYotM1yFdPweueRfvUAPiLbfJTBRORMTJc7Y4o1vsdWmcp1BHqFRuCxdR2xync+kDDTd'
    b'Ls20tTnVqTgZ7EX7fZEEODNJ2FvWDa8CAbyS2dKov5uNCxxwEJ8QY6rIRALL/f6ggwT8T3cnYvbpTV0nN6ER/d3o2094CiO6x3Y5'
    b'aqlotGGPhm7KaFO2k3K8WAMxCrwxQ6BK8DhWRKpn6SiA/YfR9voo2FPezHugUkNHJtMrxC/PsK6IoCGVlOFhyBtvkoFRu6ag1Zvg'
    b'JeOOKeY1ZiRvRCZMODB4cEJuVEInJxI6w9tH/3NbWBoTOSY9b+gaEhgCgOlY8C+HlAr6Zj3aHqQzQpotVvZyRJIIS9DsxYwu32M2'
    b'epMuDjLPqNyUYRuFaLeP/vQClRAnNZIEiZjlhyby4ejjDjSw1hRY8+IrfLcii1P68d3bKk6hQWeW1XS8cJE/YTrgVsp2YNJDGo9U'
    b'V/JxQOzdRl8dtWFiCRNHUmz/FTYEYQTMiLy1WP3LrAhHQyKoN9OUwDMcolFIyTROFIQHRiuFjUyBIpn5Ultt1XZFbi+wP6+lsHym'
    b'39pulwzQQc7ALiRK8xNnSvqBN0BBYgJoMY4tRoija2gzC+51EQfdJE66oWX/NMgisQrYLVE1hH/gQB6BZMnAQiSXNctq2mOXFRQA'
    b'nUNCKOnLB5y5UrI5xMKl0swlfgfqNAFEstLebJEgX7N4TkEIczBqtzUOqt9jD6Zyf165nZMvLjtulxwoKpOna8TYyf5KnFQVXu76'
    b'QVLh6CaqnD6IDM7LsKKbGK6h8DLNSxddEfBRHborPPyEjpVzhk7kkr3KFulQfZLYffqd40D9NLeKTXNXAKrAnRUz2YM3ExpnNFZM'
    b'rDiTodkDi5HYXEBkt5N71w2myBLpkxTbtMMmmu316L/W0gkbVh9LUmtPjfNDQAIobcTdcGKYQgsRjPADd3A+RGOw+UfFaIY2YyCI'
    b'IPCSgjBJ3cwvMXgGKBJiAAmCz68rcleJgWwyFEbbug3i+0/drt9D1znv/MQtKBLtxEt2ZymyaVFYI2+aAY39MxvzD5RE5Mezprey'
    b'JI8Dw92JDdRQriLUJWMEP0UNMZOI5JSQNMmpSRRQ57TtH6IoEHQ+mZ+mVa1/p1J0gsAJymKonHDUc8ndL+x3bqTqGG/QphK4dWYS'
    b'VErIgGoBl1uRLkXnDyf7rLaofe0JlUJHVs8ERN/+u0XODLMNhCtH1TSO0GEHVQmvP/ruf7Q1RA5Fvy/3vuGcNVzR8qGC/aQzTEtH'
    b'yX055pES/LwDangaqJ8JkeObVpIzEUJ6M6YPpSf0Mr9d7PQa842210xsT0kWA91pLcJ8cOJOFQiPu/5v2LkJXIS7ULI51vQudxZD'
    b'FA0pu/y8CczLYwRCXpxRQOTuD6SFJceDexwkFJ/342/YOYLr669i63PC3WXLQuDloD8nzxmK+9vaohE+rbhaVyf162v93AzWDuLq'
    b'9hDjAGCazmMDp3TnvlBRU0AxOBO1y1UgXOxeY6cc3VqnE954In5Nys3qJj+qJvpiF3n+OsP1pz7rm6ImfHKYSG5savtrgEyW4In9'
    b'MhCq/MRNMum9JSlnlJ0ypQ8H9gGvMbp5W9/A+viH+O4QTVauwGWdJ0a54zVaopOPNCkWKVGW/dHCVJrKREyhiSMNMPUHjSo7T+iQ'
    b'zsWU21FE1ufRCd5rp9VSFt5Ig6YsOI/VZdri5Rm+voo8QWLEgH93COE9zySaekJjowfgXKgzI2laGOPZTp4NRVnQE5q5PISJesIe'
    b'fEMWuDt0ymL2BkyxM9k8fVFPruFBpPe2dMSHODWUtq4xS/rur6i1UN294Ql7nYRtABO/h/MYTxlzIuMiucl+46xFyVKwBWXlMJfV'
    b'YJDAGglhFG2ZwaBVQPZYUNSTwuQ5m/ljV2bAP/7YyiGs4Cm5fVBRTplx4sFIyhrValyJamVEz7z1ZH7VTdyY/Unp29zUq3AqPIMU'
    b'p8bBXvuHJs91k2ctm+smbmg81wXPWvGX8ixYroAm0t5w7hKT65yRkxLN0jfmJoy8ygTx1rHEGpPrk/LDx3c2aX9u5qFRPC3ydBN3'
    b'86MCqWQy91Iws3YN80Tx3QMBT9nC3XMkkHjM20Bt9SWnKrkcfQzzyt1HVvT4Nk5BdALqJiMu7dyBuaCeYe7AVR8ZrIPzlhu1QyCn'
    b'ILEJihzPAIR1LINAxbJz5NzABEEjUIHwDfLkPPG6WErTN5rJk8e0kySX3fKEO5Hwd7qdgOFpFTWvHTQJt0UY4vQeDbpt+vcSTmCY'
    b'eO7ZihDim3Xo8FQMwK21npGic1Uwk3YIEd1LLT2L5HRjn7VSkCvIBmZBH3IkvDpggst6Mvkq7D9GIPg4y9mnqOUAHR/VHkREkNfB'
    b'8HQvNe1GhyQjlWSAgoa9nMMqci6TrfJkhbwC+XuC/4aSJ3eElTewJLjSfG3LyWHAKnKp7AdfdcpVwNLoozIqtBGTEpvcNBOTFzI4'
    b'SwNMviJ3SEjROXAjI0eccL7Ac6AzackUiCNnxTgOr6CvimtLrLIiufUwfYlT4wZ/AAZp0EhwML+AHgcHNn3fxxN7EqeC0zl7dN7n'
    b'tSuGILPtv7ejlXUNGqpEUDtoUstNS870rHQ8WGEpd8KdkJ1MGDnMU4CLyajXu5kUafmKzl4J3m76OHUnUt6jc90knVNa2nnURmTm'
    b'FRaUiSiobEBBhlWF+mTBW6wWKGWW/TELiXx5h5POL8kDi1xmguiq1gBL611+t7acPP2os9ir+llft3DZOniQuTNLbAwxF+bYNhna'
    b'IEO7QMWXl0TyhlX2ku00LfzrZOx3+yWwr20tFY0jCaHjGzhuogx/ZdMFTiKZfWE7rRFfErbxewphl76qQNd1vDYPZQKW8BT11GFQ'
    b'bvLcKPU7ucEoK02tNWfkIciI8zZylvkl9ovyY+zShWZQwnaCXCT4Q+2fmlhW7dZ4T33vI5XNZufWyvP0z2lTp0sYFPqIgf6Y9zPv'
    b'ef5Yjhv5AvoHJfRu5ZXNWnlJedaywy6dJFbHw0GnzEd19ihsZ+y3wu4Amkx2tfPrT6tJA0eedSvthl1CeRH9KLnnp0EFU6ZU0wh8'
    b'KEVZ3yCF3wTRoPPohLCWpTfqi+FEvI5YdRAyQVuEXzas6V0RwWKr5dGnewSdeUlHL83LsQS/5gVpT6CqQonjp0W3Z5EgZmRJ2XOq'
    b'qNjCn0gbhR6dpryUsambNkrQCL3a8QhEi8YyaW7yv3WtD80PgMhPyM0Ffu8CHeqltvb2Ohdpb6fYpw+DKfIOyZMU0ispS+0pQZRP'
    b'Vi7/6tkU//iZeOyobU+yWwz8G/sYCOcsgDBGzH78Rr0ra2DSpRfuJgu3s5BgWMU5L/RLyTrGqXJB2CgiKI/zSg2CF33vo1+x+yX1'
    b'7rSohx+XUdKKzaJeT6Eimx42XzkbffIGO3iDv4S73ULvI9+76F0u2TYyHoIAluRBIHSa9oiNre2/B/bExlY6KYJf4nel8PBK9ayr'
    b'nrUTBoftHjiPW17gn7CkOj7otHwlVXItzkZ/r//98WDDpiP6pMTxYzvyF8geX4CiolIukRqO0JLNxtlZdasSTDCmCdZoP5v+cUNy'
    b'/TK+UkgpMZn6o48ysHVudVrLlS1+aCNrCeZjb+yiPxjtv8j+CEMSPv9XMcIOXVYwt+NPn0AJ89g5R9X4qvXJFBqdu0MBDiUAObxA'
    b'/yJO/J9X9IOKM75ao81INRDjoCQ/EpgY1omKKwwX+07Kj8/swqjCk1rhSe0ECSb4o4VBcME+0qF/0YTUIH1OqzxNjGFa6GsDhwpW'
    b'LQ935XhnpR90N+UsZ42QPkAafwkA96iaQvFpAgnLVi1JMvXqIOzERhRlXDIhmDy6oDgzur/DOpTO4WcfEsPslDCCuEboqsUnTDON'
    b'ekWZUHwp8/hcY8rg53CMOu70tDj0UnwtIKwu6IeLlm21XiU3PmEuEU+cUfZfnAoqLJqa71XuL31UGOUnTiZ2ajS1ZAo8i1q9/Yqs'
    b'ZbQS82IPR5JKMsZIJQDjlNGnFW3escz7KDPkvvAPceun7HDzkfHto+RdRCOLO2wD24T7psPDAPBbVSSgo/MJlU+ficTPR/KNyOB9'
    b'4zck5W8ZEhJinGOuC8aHmxRqX3wtE/qK3HH7zyu3uQInk2TUIe8kDmpkd9WZjDJFQ0l4lubAExJvrRtbrNNlzQVs28x3aUsIhhkR'
    b'Rohvlt6EdnI3huUNtgbamgKuW2hZLZendSiJobFnnK7+amsQtkjusBMdXVssCa8OtB+DVVyuy/MJCuGFDg6NgRix2SI6Ezw8Zc/A'
    b'ihirSRksi/52kqaBjToJs3aoD48nXCsvos0LJM6mqLgXeEjB5Jj/mr3Awgm6OUVSoz1iAYT2rJIVJf8GP8kqBIlyIdpZnAqGI079'
    b'FGfL/ecn0f2BAhaZMKH0IZ9G9ya61NaPLGS2G4tI48RvVVzVgfLoQw0xmmRZ4X2Sp3sO+vH2niZ4SatqoiLU+PL9ptqphLdIuqFv'
    b'6fIGO1rAgO8IXK2+aeBEMI8xmVB0QxKTiNXEd7q5saLAjgxfhinUQ3LDGhaLRRXhMUKB+yHuXiy2dfdGuktgfYkj5SVBHFeA2+3p'
    b'dCWzObH/KZ8rQBGWDsRvFR7ec+TZvZjP012VDDrpbzMzcXYyLSRnDc8qCeRBtto9tJLPDqP/ek4ITrGehDKvL/DRGtWNlej3Qy1t'
    b'any9QcO13NiLttfTBjNXEA4OmH+0iehE8s0IKdslRfBkK6Y72pa2RSvzg+hagYqrZEkqj9YPrxYwDDSKiYU5BbYGjXm+ijtH0XT/'
    b'vxUGiND383PIBcdlgJPAPhCEOzTlx+DIM9ZwBBLgzr6U+YX6tJ76oN2Pz7S12/jZw3iDYZq//UHAu+4T5EA7W4S/zvaWj9JFmQ4W'
    b'p8bgZ6oD8clk8wPgOqoV4gUsSIqFydc0vLRRC0qawCe3KOsfzRJIVqH49AIeFMuAg0xIJkit2TzALH4qkSVO30DaycNvGrXpOfjH'
    b'PPPGGlF1ys8RmzLJ3+HnzPBCcr8vn8z0cFUaF1FoVOBGSMJRpRORmyuZEf7lLJ+D8LRBdmJ0JZ0qkm1ldoMGmNlQYUlfTVkhljke'
    b'HGIX8ImOeU0pBR7P1DNj8mM1iCOt+UE3ujfKkE9MlUXkJLwtOoSaQeEe/1/+EcTkXgtQvB9uGZvidDunHXhNYL7vIVgfUmC+0xc4'
    b'kmxAqrntdLGHH+sU9jjwm4SHHpMnjLPJWDuqm0ckZKPpBGJRhlSalvd+fKZtutGOEaJJmGOY1VZG7QRyviWALRslFpNMB7vAGS/w'
    b'V+QRt5rvVNBnl4K0EWVMoLuYZwc17TXmF8LkHMOdUbCk2kt1fKlOL13EvZToHOnzkHxJLFhZ2voRAnIp9yuOtnFTK1iYIF126Jyx'
    b'/w9QSwMEFAAAAAgAAAAhXDXW1d4BIgAAu1oAABMAAABhbmFseXNpcy1leHBsYWluLmpznTxrcxNXlt+3av9DT09NJEVt2YYkMyOQ'
    b'XYRANlVDQuVR+0GlotpS29ZED0+rDXgYbwkQrANmYwcbBLEdszHBZJyJwMaRN2anKj9l95u69R/2nHMffW9LMszywUjd93Hueb+u'
    b'4vGEkRkzrvzzPxmGOVtzjJrnFvOeeQIf5KuVmmc4tbw94xgZ46JdmnVw9CcwpjIVp++JlOvMlOy8Ex/OvnFyzIzlhqcsIz+N4+K0'
    b'LCz8hpk237DLMydMyzyJn0sefhzDj1P4MWbG4OOfZqv0PIbPf3389ydMnD+fyOancwmACL9NzlbyXrFaMWqlYsGJe0Wv5FgIqedU'
    b'vFrC4Fu6jjfrVozYyZrDhhdszx4q2kM0LWPGkjQzGTPHTk4fH5NfTw7TN7EePuArjMUIJ/MRMDx7ouTES/aEU0IwSrPlSs0y3Oql'
    b'PrDQWMN2AQyagGDQBwLDm3bsAvzn0v60UKpsz8TzmTGYOm3U8tUZgBxemTgCQfOmx2KJ1B+rxUo8Fksk2XaGgW/cMXzNVpyoFuZg'
    b'CgJFK8azDN5UKpV3SqVaLkFbuGPKNjAYt+Hgsa3kBsAaOI8Wu0hzC/D2Io0raCAxUKJPCCD4H/ExAK9lx67Nuk4ZqRB3ZyvWpGMD'
    b'Gh2JVcacV/jjmjXjVguzea82n7lUrBSql1Ifv3/8widnPvzko49PqDMYajNiXmoSRn9QKTiX45OZscnU585cJiPe4reEZUy51dmZ'
    b'WiabzVnZXI6vBjCligWYX3XP2PnpeLxYsIqAyCsCSWw7176UEaBli4Vclu0vVjGM4qQR/3C2POG4qWLtbLFS9Jw4TEok+LZZ3Mhz'
    b'Z73pbDGXS83M1qbpPV9gXnzgXMYm9UXphO26TulTpzzjuHS8OBtsGZ5T805XZyteBLsk4TUQfTYwNVmyvXgiVau6XjxuWxNwXHto'
    b'QkCAJ2EzUiWnMgW8dNI4lhCAVWZLJY0Q5WIBVj5ne9OwbrXq6nOHjyX00U6haFeEFhKjfnPMGOdPsrBezkgLEPDr0GguqbxMDB/T'
    b'OWHWq05OwpIM/XG2Rcqrni1edgrxtxLArMYvrdMxbdZEsYIYybLZMCJY3+uuNmNW+GBvobN7GMuReDBBH4tfYSI3Va0W0iPWhA1/'
    b'5xPiiAK9gpXou0VEVzkK3htxhTJGdZJNTRBUWX4OejfGTpPIZWmZ8RhsGUvHcP9YLpmMcg/SDtcA2pYd/JQZgz8pHJ7EDzAbxGIk'
    b'MZic2VL1kjVdnJrOZXAh7R2wGxoQeE5mYXRk5E2+6HA8uk0iISkwCgT4jY59z3UqyDa4EY5+E3al6cBr+BEf0Tt8JvA2bsSASP7z'
    b'BSO4vda93wzuLwWNNf/WiuHf/CpYrxtBc9v/smF0Xux0Wo1gvWn4+wv+N1/4jzdhnuFf+1uw2gxuvfBvL/i3t1IxsW564LpswU6r'
    b'Lnf4/iV7qy8dbDWCJ/B29Za+g3bm2my5bLtzcGo6PXAYWwPXjSWJashpkmhcZ8O7XuQmY53WGmy7zGbiM3oUB/MARMIJMCYhFbZl'
    b'oMoOmvVBwKFRYaRVoMhKMCwJAe4Ss9Q9Y5bcMqcLu3MRjHQl72SYkY9F0NkIFpr+o3UjuLfc/WqBSPTkPwCB/rXmeMwKreDMGKOL'
    b'EWyuwUA4slR0IR66q3v+7QPDb7X8b/Y44fzHh0bQfhRsrnZX12CapnNoKo3YWg5WH3RaX8EIIfz+I6Dwtaa/sBciTLJXuwVQE9nv'
    b'30QuAQJJgIa0PRidiJM214IH7e69hXC9k8Mzii1mDkhMg59zsr/bAM7cgiUMWKOzV+88rwfXdozO8xYqKCsb04bHrJgYTYgNvzN+'
    b'g++SeWM5i3ycpIpthbXrRqd1VQgUY3wVBERT98FqsN5GBAt2Brk7aARr28HGDR11hO3mjv/djv90Tw5n4nNvz7+LmAI5Iom+veU/'
    b'bhud3RdAPSN41Oo82wOOAQ7ZCPZbhr/Swr0ZXwDpg9VD4ICnKmYjBvUKFz9LMOV8X+MKNj7v1GrnHLuCvjE6DsKWom6F76maZ7te'
    b'7V+L3nTcfJds8QXFGF8wQ+VqMmqS4lho4skAAf6NA9Q2cMbO7q6KIkBEqLk4wpBzaCYKTae90G0CMlYXgrVDOv69Q//JAvCpEWw0'
    b'je76EqyPeggG+7c2wZoxTG4D2cKNzBODj3OuWioMPAzbHg/j3/57sAo8ubEQAkhA32c0OjgMVu8rgiMAD8/EBLm7vAaMwA6+S89D'
    b'Ou/uBfd3gDPuRMBmmqUA0YxbnEGSodqSpvX0XL7kXPi0WHbSptgEOBOEkOC7thPsr9F/YOyv0s7AQsHGMrAQslywvtj/7abhry52'
    b'DhYJu8/a/nctfIW0Ugi4/zR40kDaAkH861+g5Ph3nwFWdvxvdpAOnV1GWzYTlgeWDXaXYBZA+JVCIqn8ToObCGe8cL5aK+Jh4VS0'
    b'i9H9GvB/a6t7dcd/DCuuboB0gsbajhDk3jIiE3fbXA42r3K+Ecj99pCGrzWCg6YGAC2xvyoIsf+UY8AI7rbxXYT0DwApe3V/c5tQ'
    b'tqHouPAk/1KdAa5SmSttdpvt7h0Gw9dL/reLZBmYyOBp7m6BVoBnoHCBYxr0bLvt7wwQHoW9aDVUHp32FwpTDcJDyGQS3LPFUgkU'
    b'gGClwTIooSRZu9MazB6SKiio3xH9/ds7/jqKLOpDTlk2EdW5eLsgUN4Pr+fsyxc+qPyRBbcXPplxnIKAF7VND7wAabDxGGR003+8'
    b'13m+CAivwwEMv/Et01NrQgPdvANAKAcQ8g8gPmsED1uEaRp0pNxKSE9dBMJPORfetfOfXzgPMVuNmEByMVGfyyCJLkEhTxJs1cGs'
    b'CEb0W1/j/t0vv+j8tIlME6yu9iA7VLed3U0jaGy8SsdoWP3kUtHLT1/4CMBWwO2HBS7a3DGEVVdX+TPikEaTOGQBAaczvVjzF9Fb'
    b'XPU3H/dTIIZ/dd2/BscCVt98QVNo7OvBfrpkl2cunC5Va1ITkt4jmLk+a3KZkkRFXvxrl0n1kVzc2AIqGP6XD2AdCQ/j5I0lZr9B'
    b'hUIo1ejDtTxa0S2zqsuzYJFyxl/+Aqbz+23/TpvkulePN54RU4eC/WLH35e8EbTaQG8cz5w/Xbf2N/uO7daqFR5JR8LnioycsyM5'
    b'4T3yB6PigWJVfxUdjAf6VXTC4BCsf7geCaPVINp1CrN5R4byyQlrJDFcsYxJu1j6GHzzTHTv4Yoemcy4jl3oXQ9cJusyrAj/J+OX'
    b'h3DTxJtvHoPV1dOy2f2Oo+UycPd+C7N1EWLKIdT+5HpxtuSblTfFCd6Mjw6Jzzzc5iQcHjY+qjhGsTIz6xn5absyBaiDANWBCNyg'
    b'nOZcyjjrOs6fHcObhlgb/rjGseMCy/akB9+LZZhuIyukNL5gC3zqXPbOuG7VZSksg6eVLKNQrOH7DwoRjsEsJaCzJ4MlUovwDoek'
    b'Xj97pVO/WnBKYg36UstSfomO4bgWfgbIih59ohE5FgmafzETOT19UgUXNu9hLoQlxizDobOGT/6xVJmd92btUkbNd1mUPyNw1SSa'
    b'ljz7VZ/smciySS9Um4E7AKMUYAPAFts2Ic6TZd/DTJtcS64BaHP4WfXRV+BgCPF8T3aOnZASFRmImUuUR6f/x0FlUUBjGmnDZJGX'
    b'7rNOlj01+65meWSq5HgikYwLus8CGuBgZs0cN4O9BTNtGmaSpfG1MYlEJLdStEu1DDsYSxQDOss1i1OmT3LTmXRcCtSjyBuQIuQU'
    b'k/OiKu1KHmPh9Ig1XfRq6ZH5E/p+5WIhoyQMo8uEOUNNI2ai4yhrKB/KxKH2BHOH+pAwfWgYJcczEMTMCAh10a158o2So0NuQGbA'
    b'NB0hMhHGG7rKVlLW6D/GSfAsJcuL/3gmk3Njhr4qrxGx4TLgdxSKeY+vxKYmUqgJFY5XoDHoODIvqNCKjpdgp8zgkSbdajmtyMW8'
    b'MmdefJQfBGEJBFRjSF/CBieGRTtzNApWm+8vP0xNowhlGbOCbbD4p5FcjrRh3MuMeSlcU59bIbGBqRFBoDSVGIp05SUlMCRg2BV7'
    b'xTdX0MbJzEC22AHonPMZPjjKvw4+L9bKGaleUU4LnolqoPO8BU4HZo929sin3W9gygh90dZK578PMdZDJaHNdSdpLpuFMQXzE4P/'
    b'vGF0F5dgPXL6tPnmuT+cp3Ci33sJMaEB0CVhTprGLz+BImGIPBESGPGUkRYtTngAfZ9ImhQYsBSSmUTlF+esB69C11AsCRvg083H'
    b'/pNFeAhqj6+FHIdTmJ/M3rDiY9IkRxnBbwcbS2KX0SG5jzzlXi8IPBBrrfj1xeC+6m8K9mOq/oqGk4wJ8W/wENzd3Tp6ql1KPKpk'
    b'ovSa2UN7b7paeCXhKdJggX/QOKS8mfRWg9a2/6hOCRwIRR8+DRNXA9liY82/s9X9csffXMB46VZ74PocGZi7XDA0dlL45HuI1O8o'
    b'eyIr4YrH3qJ0Ki2IXjNE3Bgvbi0HB4QZxBjEirAVwKyAHeUihiRkhOaWf/uFiOcE4SN8oqAe8ReOx0ziYr27TLBIKnf+vkIxJy3N'
    b'EvvbWtpdkj2a4M4wHcNsomfNgVHLEi/NJayo9+GlGGuOI5eKL2nzf+orpuWlSP8lTcAWfiOdS1+OToCbnFQRVmtT9B8eBxl5pXOw'
    b'OG4OToJzXMYELmMkoO1HiCmWhGH1C7YoREi72xCfKTm5ML7yn2x0NxaB0A8ot3f3WadNSVxto+Dez6QFRK5cZCBpLyHsnRdLwXOs'
    b'omG4jaH8bRjRXACwtMS3SO4eO07cRtMp1QzyAwEbZzWMrvdQl4m02+4mJvJflUE3Ke7jItED2RrjfSEMppU1RW6czm1aZjgU9Sh8'
    b'f17v3mTRJGETHjEuVfUOUL5PIp2IwdTy37fpE2YuOOKbikrD7Pe9nykbs1tneVs8sr/bRrJiSUqJwK+vB9daPBBn0fCWrv/5FCTm'
    b'LiaSKEu/CuhceUWKnJlMJsOvyJOXqxVvujT3sVObLXm1+MTcOXwQCYNoEMYRH01ggirlVEAAHTkaw+Ir86IOnbUhTMhO5KiRxU6V'
    b'qnm75Jyulmds14lPJLSQky3c43XyFH/aNC0pevBlXpNJchTQIBIIsBd9SIGEQmQ6Yr2FxuhGA7SUKCcrr9+2fptAi/P1SsS1d22G'
    b'lowRB3jB//GqHrpmsDx9AiWOz0HlDcPK7BGoXdQmA2qE/Iisz4O+gNfFkHMkYGhXOTTxfMqbsfBPMp+arCR4MZDZf11R8fJfn035'
    b'nqzVhO2ZsAbtoL6YxBeT+MIbWBiELYVmJK4G+LHY1b1xh1k5LixSWiOirk3i6pFbbWCl8DWILIvNhH0ZNrSKGIo0BWzCXsn3PI7L'
    b'8VagiHSTwowCG9alpBlr8AOQ/vlqy1DhpuFPlju7DV1HAmuwSkkjeN70v9uhjL8ocoY6Wt+IlSRBu2IWb+3nUGvomlIIYNY8NnJs'
    b'ZGh01MwZb7xh9D5F+vV56gGjZzLGSBgwjDMLpQE7OorsCO6c/y24ZUsEE6ssgkKO2mxuSXAsYATH8umsNgyOiFrsWgJHBCj90t/d'
    b'Iyt6bY9rTMwHt+qYCKTk4/2bEWOBtf5YYkBpMA1nMPIlu1bLmNhilncdB6uA5tjJmudWK1NjGsMdyVInh/mU/63XY0m+ATZNARCh'
    b'cuqvWz3nsncW5AjzTVdY5FdzKqAlP56tWNJBt6oXHfdi0bk0H9G6LMSjeZgQAuVqY+w7AkxcsctORgRO5JNrYRPPbrA2Ka1zK9yf'
    b'xZEgD5lIzvREr+bPRKwEg2li7jzLAcFZmdXQVRGl3DI9mbcQBBFjhtk3XblchqcVSuZl2CFhV88+dX5MMiw56/Xgu/XQJQXMgHYG'
    b'i43cyVPOrOiNhQMMSnitAendqoNZjZ86n8D4DhSuuouSy4EFqemkETxaVFhd9bJ570LTX38JG/xAtVBWoQl+bvdkzg3KLa0LD1z4'
    b'ZlGvEgEGjwI7AuiUxqnzFIgyWJ7U+/WqwIOGv9GkQiSV/ZeCm4vE3wtrWD9GZfP8r7DJD/73T3uryTz1RIFVBOnjeqBlpk0ecaEz'
    b'+RB9eX0RykGVGP1c0DOYUB43TZDOWtkulRQJVUaa0j0mHYImrruCwUpwa9vAdEEs6aqUwYZQXG1Mb4OxK7VLjpuJnSyo+8yA2fRq'
    b'oAYKxYvwx1P7TOHbyUJBaogY46SYlP+TtRm7oqx1aXoOGzIVJqXBMIj6ReWBaG1Ydxj3jCmGR8AApgoCSax1Buttg3mpeGweUzE3'
    b'lvuCfcDkqXF5jqPB5aOZaygBViCEv4DLJHcguL6LNI9VPncKPXpJOl7HE+R3TEJMJjQU107WZI9svRX1KMIFZaylRfdBA6MHo/PT'
    b'YedZS4+rNE0gZWmNdTM0hUqAODrYWA7WmMEmAYP/wOhj2xjrMdLsN9agN4RlBo9EiapRlJ5QA1HnYBtVA48MBimY0PJJbcIbZdD2'
    b'HTSA1K8Oi7hzgo4SCPT9vVD6wB25Cuei0zAgKSzin0ypQkKdgMEOUVN3iARzsaYdhlA67HrT/7GtW8RInw1TGVjo4DZSpy6b6YBZ'
    b'E0YvJR+dZ2ZI9/GLlc8FH4RqAM6JbQr7jaCxLjsA2iFhIuE270prGCOW7FUCr4amLS9hiCuEnXliPPwmWve2aaEx4RBgrXiBFHXn'
    b'xY7ONS6LBpexfr2+h3kBHtB3r7Z6mg8peL+zIvwhYJDu9TqaAGyPeP6ye+8xq3xbQIHFcEW/1cTys996iiMGuIiEgcZm9/o6iYLW'
    b'f4cmK6yshtmGWFLvL1b67DjcUS3JNXNcqvkY4gaiWzggcH4s7WqVkVBNqfGw5nTSt73Q6ySZ3lzwF+9yWLl1RXwy1cAg5ypHchVX'
    b'PclYnIEYvnCxVeqsXSxp5iSh9Vb24lIxRhQ0yCQFNs8AweHAvPOIqYergHyD8QrzcIm218NTr7HYX1VyFC9ImikFdDVPiKt1V7c7'
    b'P7N2qIdPkQGZAiJt1yvtItXT6J9/iRSfwv6ejBRqtccs1qdlLpYYH9jULt0+Kj3yiD/dW2S+wky3TFukQ4sgrJd4lUT1IEyVfBhX'
    b'QB+XjzFHARGD5qgLP3UKzPSHwMfAIEWKkU2gCmpMYLGHe/6dFsaV5FWZuaxS7yoOg/nC7OcWphlg1oNDEG1s+sAJ/MvyEpqW4Ekb'
    b'nzUxX3bUY5iayxZ/81Yuer2mWLanHBlM0DeL/gJGo4GDjeY9I96m2AHPTE46eU/ItIWdEp+z4l3ZvhxPpVI0C17g/5kQKXF6nipi'
    b'UfujyThOi9Qpy3YNHQK5HxUsz8FDaqStReIJ13m/WuWjWfoVYJoZizyo9HqShAcMRdgK42zbcZj8aRUfpOWDyqdVlOtIMXXWmw4n'
    b'i8JuWhR7LaPqFqeKFbukDOLv0n3LwKwuG46OnCh91IHKVTCByqnGVUIozxPpkUhMhWTJ4PRxhUTKDEkoHJNIpE0daAocJaWYD+dV'
    b'P8OWvtN2zYl0p7AwAFeiAi3uh0WkJiVf7y3/8lNw/Qvq5vvxELQMFiDitEEmg4UIcxxs9svgRp13JoYjKSn7YgeCH8QteGOYkd5Y'
    b'6rz4gcoqWw1sicKcABpANi4aW7LyBEAWhoJkiiQApz/8EMvtWGdKmxTeJZKCxLLWFGw0/e9/Ju/BTBKLJKk2T6TFothjMpJmEnei'
    b'7wQq6uKDNuWjwcH7boeVuvh84ZF8uYgu3oOVvrl63iQc3P+BtP/1L3i7abC21dl9GWaaCNnU+EvgqoqeWhUfB41nvc2aYZAZoQcv'
    b'D2FHK6cJpq85kRgt+Vaib1urGskmNelBcHApkO20F/Bc/pcPMIIll4dVIohZMHOEvZAt2HNZ7Zns1xWZRvIRquHE2ErXkN236KYz'
    b'BuneOgie9NbBDM5QCPqtLclXjGzgwEmXFiLll9hy3heCRE/MA+5thulCSqtepJaZGIuzeCES4ysplEW6rvQTXldQwp1kzAQveA5H'
    b'Dw0V8VZjrejNpcF3Qs0KXJwaTaZ+9/abF4fpexq+45wxdZVjiTDUDG/y/X/iX+52INV+bFM2oXkVeJKBLQLgnpATsfCqUDMk3Ogx'
    b'kBW1nLnJvCZ4uPKUuHizHc0fwjvO4Uy4ePo42F+jEtOeCLEAbXh5iYySfk1phlVgsB53lTnQffMxvQHwq0N02JQUcCyM1QlSUbCJ'
    b'pWPgwYL6Yrcre9D32qH60TH60QVKSVFF54TtlCT7epikx0AsTCAawnmlwQhdNxiIyrBhHO/e+8J4CwLRvldtSNMwanZXH8ALKdFN'
    b'TkNUO5w57vyNd7MC+mSoxt/tg/vcFDchVG6Ij/zbaELVJ7DT1R3RqAEj724a/SquouP4+sCAm+iv0MUrlpyaqd0XZiqcksg6hzbD'
    b'JMACBWnAjA9WiKxMlRBnIC2x/qBGMjCMRTJMymR9GHlci1QwxFCbJKRUsRR9WHpntzMwdPVbLYgn2YUFihxE03sfDchigrDUwLwr'
    b'UFCCw+6BeV7iCoO17VON+v6SFDk05Tt4CSzkNK3iIlkO7x3wIgxZPbyaFWzVGe0tkYLp3q5TKzNjINgnoka+O6QtWSuGFo0jBpBv'
    b'qNwiajU9td8lyZtSV+A9NrQcsMmA+FrmZTgE6OOstIAR5Zq82NynQN1i5zlo95Sid+tAJyxF8OQTWyOnoNEwsllGEukAi+KXaUVc'
    b'0Zwlh3LX2JJub8RLzeV40fCixe4LVnJqmyH7J9z+y1r8cDFxgodw/Do7PFed1Iuha2pfTogWDPjMi6mV3In5RCIZ5RRG17pCdtDB'
    b'qMCAzqCMucSgZ/Fk0b/7g3YLixI2JAycWUM/NOyaEB6pyMNFG/JFPQhWQ6kBB4JSYYewEjkl+/Xw8g1yGrXa12XnBgOb39mgoFxW'
    b'tXrFLR3rqeVHwuH+lSagSIHuFZ3hw3rrTdVZrwbvPijUouFifhaih4qoNDFWsFh/NX9Wc3AD2507VbhYhPXmLKPiXPYyNCaFdyYj'
    b'l7oo1MzwhamqzD9OVizqulVeVsKXM5FlPFgGIkvcCxYZCteDKLVku+UaezUZvpJLYOcgHDlfLYumTGo4EGtimZQtMTaidBDyGZkY'
    b'q0kKPYQu5rW/Bfst4jNWLowlleOJ26Gdn9qg7YHUQbNOV1VYNRqUOe0lUmii5InpaMz7PWxrPpAw7bzdDQEXcA+ANgJmCKOYJy/J'
    b'sjzjo4B6eyz0ZRho47EBsLLqk6zQwnTNZIKzE5bc+ThUtbeafS9SJwYf7eSrjoZXjffQG4xuiOIWS5Iusidq/EDyanUDrSTINiJb'
    b'oEWOFZsnNAT5N+8Gu1tHEoRt8vowc/tG2dumkoZGWoByeLpHAck/cKJBwPWAE4oGxIEke1jlxwSUxuSkEpeXQpaloXzLzQaqOcSO'
    b'6pTxZgjV1MaMtKLAezYRvpdsmEK0aNVLBXeyQxDJcbDWK3iTFcakLPOqsYQ6qr949kGgqny4ugQFc8n4xPHiofrUAy3+HI1qRk9x'
    b'ThZLnuPKyxV8YGrarsGjBCqgcLy4X5HQLyHJ4HPKOT3t5MNSCHOl/ecrWMdCsjy/jybu2hp3+3TXXnjeWh8gSyJjGenFWnDzG1Hw'
    b'wCttd3m/W09VI9Kl0pTdNWoRAb0yXl2GIGT9kCpTaGh7oKUkgdJbg8nu5wtUt7+h1tn9gwUeQyjNhADsJ+c++vQM+Uto+jflUvXX'
    b'vaVvKrW8PUPDKrDfPfQvtCOjF8euqKHHpnUWye/csQKfKxSErNmztikMcqpW/LMzpLCRpXzOodvIKyE6ICSdFre0ObFVDiNOKnkB'
    b'GIQIrYDFf/CgofnXEWSHSL3VRPcUfefdNiVUYNIjed2fF7AY5hkG/R/rzF8nTJDDs1cPWi39NwWC/7wBoZwwEsQHwlQcWZDAll8h'
    b'AJpSIc1OyoJVfPfAU/OXNlnjrVrPjCW5TlSD776tp5FWsLDJM9Rj5OZjhoz3qWX1TpRQj4GdxXF+66n/fJX4hAipdR2Fj7X+tQgX'
    b'8Z97MM6O8qun+CM3oQ8yjOae+IH/nIeqAYdVhR5TIwm5LDc4LjiABUqrcPfOdqcc72Mnb5ewjvYbFObg+lVyZvdhF+6d9dmfO2c9'
    b'm0e4lfMVazAmzKLZkPgTvfVrHNVKyTAcKK1XtGEPjWl47VxoQtZbgpepRWXxiIIY98SJAZOhMu7riIuy9h+K5aJXi0cLM6+ZlWOY'
    b'QKZbXevsNnpySJjhvH8DA1Q8fXO75wq68DZYRzEPKlUlya6lb/Gr48Ft0gp9ghIpOaE96ZvtEwBRImB/Jfh6UUDC7iVzofivQ/9a'
    b'u/dXI8jnOtjG2u8gUEBe6mg+nuA3HBXeWmf3zdUL+PSjB3g9A5XSozUjbKvsrvWJvYxusxFs7Ehhp0sy/jXt12dYB3rr6z6q6nUy'
    b'iOimNDZ5rb6XnnSvm/i0eZNlUOgHdtA6AwkPmq/ItTKSctTwtnKMQq9yG62fhZmBLo8AeKKfd0SuH3KXX/AgXSsQTZn8F2Ke6kfX'
    b'mIOBCboJhEskxbCZqbnVvbmJkfvLFaD2K87DdaAwzqjgmeSGewPAC6ojEhpylPkXwddLYT1cpFGEj0N8gVyDv1eAPMrMIwJ9Xfyk'
    b'BAvke856dBa2WJ5xQQPIJGwfMQ21nJIlo9/vIM6S9wcErjd7749IrnlSp5KL/GEkRmK1P4d3KLKbGbx1l36X45ef2G928DmUgWO/'
    b'MEFa9Ek92FwKf76G5zNUT7DnaPWQr2TkR45f9Pe4DGwN2WRU4yioy98B4mdpssz1z0d4cComSH4f89nq+QcLFmuvRNkSghARnKiT'
    b'pEqRgi72wBK/E0OtK71NQyR2XCcz5ffBewTO/RallZ6+rpZDja16zYM02knbmHadyYw57XkztfTw8LRTmknZs1614NQ+T4ETNJwv'
    b'VWcL+Hj42MjoO8NnPvxsGH82aLJUvURpHscd+gz+1N6fBWYensTk9/D7n33w3tB7vzs7eurtt98d+u07770z9Nbo278bOvXO2dND'
    b'I8d/f/y37/7+9PH3Tp9JTXtl02CuQ8a8MFGyK5+bYElLGbNSrc44Fcc1KlW60Os6rjl2ikMmuZCjcxXi4q2Tw/bYYOIzt0ulumoU'
    b'I8ptXXhYlA6XUbheQBSOLmkv0hg95mB/hdrT96ReCvt0GpLSqKEUtSp/5YorXq3tHG2WFsfyh0prYP87P9yzAPw5lTzg0BXaR9PB'
    b'7FemlslMhMqUBWChzuGXG47QOWymJmLqz4hhT9LNF4AyUkeMR7k+7dHfukXod2sRVePqKphyQi//RRmpymWunJQ9qwyBPMEuLJh8'
    b'+mq1QefVDiOjYiy6s2gVLcEWJpnlrQ/NmrD9eTuoXvThDgjKPnXDKafnscLDp+HFCOGHrorgAVNpqAWi5iqK8eDhSvD8h9c5MGMk'
    b'9cDUhyRjHOF010X7mNZ+J9haZVH6cTmUn6fozT3iJ9CNtOpZUGFqlX6la3lFDZJEZsYI7mxTYLmsJekVSf13g9m0R2GCVX9BLR3g'
    b'bQEZwyt4Ud+lV0NeunQp5VFGBlVgqupODXsgVXTTdHgKNZbtFS86w4qo/dqbLrqFC85luzxTci7YlWrZLs1dYElFbGb/BzTgp7T1'
    b'Wdg6KhrkM9xek1rwFRWCNPdCkgqgWtUg/FWCM9i8Xqxkrig3VSy108zS4xmrp86AC88nqG3o/wBQSwMEFAAAAAgAAAAhXJezyKB5'
    b'CAAAzh0AAAwAAABhbmFseXNpcy5jc3OlWdtupLgWfW+p/wFNaaTU6aIaKKgLaEbnP1rzYLBJ+YSbjEmlJup/P9vGgG2gOpl5SQJs'
    b'77vXvmRT1pgULqpQcW9p67x//eI4rkuRy7qCxJsgO6SRl4xvszuq4s3Fw4Sg6S0qU8LiTR6ll8tpev1K64LweJOd00seyPdZXdQs'
    b'fkXsCSiqly28/Pn1yx6Ic1phWj0712CnPzbyibxSTKqMONeDfG5qWvFW+9PB2HkvEXumVexZHN9vNcNuygh6iV8IaVxUFEn9Slhe'
    b'1Df3xlATo+p+uxJGzJPgDkzbpkD3+JlRnDwDpe81b0C1aViNu4y7WQ2knNZV67ZFzWNSNvy+M9nEV9Q+iRf83hBQlXBEi/ZH3ZDq'
    b'r50jPhS0pNz6snU2Q1hsKZNeVV0Jpdcp9/CCs7pYsuXQvCXKZ6fmzfEc74OsCpSSwnn/X9dymt8FIScVj9sGZcRNCb8RUiUNwsL6'
    b'2HNCyRxEJDlQui39m8S+3/vxA9JaUpAMbC5p5V4Jfb7yOAhNZgE8KnluWtTZS/wr9ps+8XNKCrx7QEZL9ExcnVjFFmW8Zu0PjDhy'
    b'XyDQf/wmSX/7S5xpOk5YTz+LlTjdm1Sz3qgbxfw6pm0vq6HZy1LMwilm5zFm9rE/HUxfp8N5Qd4SVNDnyqWclG2cQbQIk/yiWVQS'
    b'/Y62XcoLsl2V8acDQa+cdyECIu05h71PyuR2BUGuzAcwW1yxBxzmukpuvtQvkHG0j6Yd5/Ug1h9TDRJaJFuSwoUHQAJjnLYuKHY2'
    b'h0PoRyf1wWUI066VvkxR9vLM6q7C8cb3fRwQZf8mTTOEUVLQigxp5++DKNHTUHhvbqt0aEwrQBTK5zm/bEx8FZC0W/mY11nXAqC2'
    b'NC2I867sMNC0B+etUl9qtSrsB2ICOhlpWwKZy1knEtdku7mk5zTzDQ8FaRCF3uChPM/XJciL0d8S8358SPbJS0/Z0YzO8eAd0E/j'
    b'+tkXBH64kOHwBkICrLqyamMIWInenvwLRGsXHH7fOuqNt/NztlU3YwQxjhhP+rOuyMCsQGXz5Ifi8OttFxybt23CoHKo62hpZF5v'
    b'qVHPTCS0eIKjsf/9sHAMVe2NWIcC7ZB1RFWLVfpAWQba5DGp8PLxvthYmn53NWVtVTeiklGAhSkKU44rb4GTdv4+FP6CpBf48d+S'
    b'YIqeJrw7h+JL33Fo1VKTBNeJP8niaRbGrdL205E2T4FtbYw6Xjvw8ec/UWMWtCFMn2f1D4KpORW9KaeeAs906hChZYcZhi8k8G45'
    b'RXcLebT0bjG3JpuE70fxi2VvrAZ9mybBVVUtx+9Lg/OgTVpofiRHVUAFF+/nrAOVztPqctLUreQaMwLeo69kLDhGth8HdHC018Fe'
    b'gMYhEKAh+M5K04jeouHeWhXqbFUoL/PDwEv6pjsTZdxG/8maIfKLxH1rPtR11X4uk8rmfuwAEK0+BbpnTzghmF/FCVmPCll7J+l9'
    b'isTi2XywADcnGYBIBCAUTMyiHSZgq2jIRJEWYXP3XhhBmyL53HqyYzTWNYLzKM8STt54n3cpKhBMH0qT4cbrKaJO4iM55F4y0y+S'
    b'+gkj/fNcvyhSnNUs8xH/MtIQxJ+CneHW3q/ekIDBULPCHoM1Gartmref+vdvkkalZEFyvp63Q/ctqX4tHkM/b3Uvfd5tNeftz6Ed'
    b'JM+zY6v49qOVbUBcoBZmtCuFPnxJpJ7a2iA5GMNrOSTNCFoAFQEUQx/k50fIF1OxQ6R3fnvvbJtyGjye1awHllq7WnKKUUAl9YiW'
    b'9ChhlB3VAKC44MtaP+q+ir4LflddCX1pFnOUdgVi4rk1M1tWgIzBECfhUFPios1Z4vk0NtvycTU7tJheIKbDFDTKMB1qQto8wIgy'
    b'AhWEZNL6YeqH4UMM59rc6TkXUz9veEhr6FHLVX0HRxuCBh3NCOkx9g8QYxt6lPeUxMMwbn0gGrfr/UE+hOOktskiwJ2jLTky5l9R'
    b'RQxfnabz6RkQLzTIG2jVZZ+yyVBLxv3LuJkw10a7xaM6atubDYPr0rrEOqB9f9AVrm5FhE5WUwKTa1eCP+6LA7qlt30JLKqRUw+l'
    b'OeXDODG6+JJhjPVsGTNhFdqOSdaxFk7LC0/YstA4hp8voh4t4+nKKTltTgg2TnI2nTV41h0XSoqx3L45A34rErfO85ZwDT/HJZ5s'
    b'sP5ljRNdgxOI/mjqqh5jkBZBY18kX4SSka0o5Ai0wRKX54VS20nqHYmo9clKaXuMDce5p6ztZ1eYz/UE/lmAA5zrCSZMWukzRgb/'
    b'+WZJaL41Rq6f5jotKWFUf1H7AAgV1hyNLdV4qqDfCmqIWjAfLVeEvjPDBAqnrJox9MaECVv7L+Pjgxy0SrgAwDyziQCURdL3cfc9'
    b'7/dk2lIUqGmhv1N/zMDXjsRHQX+SfTXdzPHYic2q1yYID2F47q2XDXQsIpHAFecUipd6B14eq6OYfcTSd5iBLNkEYfg5ugdFAsCM'
    b'1uxk9TPRec4mrfFdsrEIx0Y7AL+fVo7hKbcv+EyOswj2zY+u03lsLTgtyKca6XAAGTGF7EIxxm3HJfkc1vW1uSGyX4dqMxt7TtGT'
    b'74e7y3Hnn4674X8fwAamyvt2m0xd5GGYOvp4qTWt3CZGHrQ3EPHvgcK1sq7qz+xVPlA2/804t75ZWdilGROfvS55vG4xB1AVjvZz'
    b'PH61Z5PLuQ/yW9zb+Ct7m2GeXdrcnENzc9Mburq2kbl5VhsQY3sx3HABO45/0kimAqyFxO9xd0mlo7VMGvs1fVZ9rKH6d5kzm8zm'
    b'o6VnzpDehwYLvYg/9sZhyREK4M3/JC2QLWCxDqShBqSGfOGfMU6TixtGcsJamCxwl8GEUdayjFW1238RQrbvOp93VNGyL3YAMATw'
    b'w9n759Yhoo+GjusnMP/65f9QSwMEFAAAAAgAAAAhXCjcvbtKDAAA0iAAAAsAAABhbmFseXNpcy5qc6VZe2/b1hX/f8C+ww2BVuQk'
    b'00nbvxxLRtqla9C0GeJuwGAIAy1e22woUSMpO15qwE3VwnkhSWEnSitnyua0SRF0qvOyMXf7PuLVd9g598GXpKbdgCAmL+8978fv'
    b'XOm6QcoVcunXvyJEawWUBKHv1ELtJC7UvEYQkqDpOmFAyuSSbzVsrz6jRdcesa0uu99mux2tRIL1IKR1K3RqM9rgaXv4xXNcDH1Y'
    b'WXKoPaOxg+fDe9vaRpoorYUOPAHZBVwlZEEL15s0gKMaa/8QXX3Idp8R9lWfbXWGO53BD/3ocodEl79nu5skutGHr8M2/N8hw6uH'
    b'cIBEL9qsvcuP99ps/xmJvnsU3Tgggtjg6RHs2Ir+doWwbm/Y2SHR02eDg75WLSn2rlMHPZGAOMlp73RBI9a7RaL+TUmKDPpd1u7B'
    b'ymO2s0VYr8uudfHYsNNm958ovmIX7EDWrLM3/KLHdg/Yj9vRjW3Cru0N73ZGZViyaqHnCyP844h9BTs7nw7vPISdm2AIIUVnj/Uf'
    b'wWOXfbZL2Ne3gCwZ7G8CA2G83hDWUzpcv8V6O2Tw8giMGLNEjlVwCP5dajW4N8A39abl03nucT2gjcDzz7caJeLUrWUKT4aIFOXF'
    b'Zc+zT7mWXz9vhRR9ueZAhKyZ53/35p/nT384f+686bcagbnkuCH1dR9DzTdDvxWumHSV+uu6vl5yeAQeWyeffAIfmz61F5yqYQg+'
    b'hJh1q6lO4kdFTG/Kk03y+uvkmCSLR02XNpbDFTId85JH1gUjtcE4mdZlqeW6v6WhiEtQJaubPKKEmoujbPj5DXZ1b3gVAu1Bf7jz'
    b'mGjFCUYQFIoaBAZhe7chBro8BnhUst02d9ntW4Tdf4AxLsjhk1YcKwunxDqb7Orz6NpWdG3PJJAU0c51CL1Ndv+hShZ25/bwyy0M'
    b'm8H+j+B+1n0U3WwDVf3E8eO/+cAC+9Sdhm6aZpaNYZih965zkdr6CaOovZZhpSlLzEy2xC9Skt39gt3dSjHIOMd1Gjy+zi1+DA4y'
    b'aQOqFIUI5YFq8BDRFy7Q9VLDqtNqUtISCmF5Ymw2bBVfTr3ZgkAh5XKZxNEfr0KY+Wbds6mb2yDW+GcuEf8M0qgAUzKspmX445n5'
    b'M+c+HJUhYaCS7mfTb654ofceWKTcoGtknob6qunYcfrpji1TZjVOFqS6miRdjmBIL4acXjieTpihE8Z0cmSgN9RWKFCR5BQhx+b5'
    b'q6Q2V6wA1gyVnzkqFkYmipKpAkuutSylwUdeC8KRWpAjZdMlCCOklakPb3ueS63GhEM1DyoWeKScCBw4f6VQC6R+RQ1KjlbMfcYE'
    b'gbT85wH7dhPLNHvRJcchc7WYvE/Dlt8ghdnQr8xC3QpqXpOWNd9b0yqFIkZ0ManFIgIgAMD/cwWii3JvFGYKBaNYmJ0OV4CGDedi'
    b'Y8tqUQDhCkWpOd9py53CsHKDLlwtDk3J7UZmvzKEWpwGuQtSmw3l+1gp2emJbYXWlGNNBa5jg3ayMED3hOLEC0N/e/DvI7BQHxqm'
    b'VpldebMyds9/trF6Dfr3sGqI3VDvoNh1WOfJ4PD63Ow0HC0UlXULs80KbGMHD9gh0NrvRN88ifZ3OCCQCOHvn0cPO9FDYP60B60S'
    b'4cbTXgna/QFv8td2WfcoetBNC3K5E231QIpP4R+ghHtQuMQxMrx5BeQZ3knVstnpZkag0Fp0KbqaWmhT7vUKe7GNoSEYSj/CavuI'
    b'tbsqbqYROIAUsp4mu1RtT3aIqh/vGDx9Ht28l6KTC0mxET2JT0KuRc9eB7l57TU/9qBHaJqIBP4F/nI9sqYuFDONFKIqoxiYrE1y'
    b'foXiv3sUvUBRDtnh45TRZqdl9Mj42sjhFaybTmNZlH6CYsNbCdI7tBz3rLVI3WoJszeEhhFDl5HIrLlWEJQ1iE1Jj8BjoQg0iwWN'
    b'WD68uUjLpfbiOt8XOqFL4y2VWdtZTVGpW05Dy5hl5Q3i2ONOFopSaDTryht5SlYjWKO+xnOOK2GKFdwNOyvi/zQnoXogso2uQqo1'
    b'apBtiahBq163fPRrykpIT33IiaBopIVQaykxBNtXOqxuBReo/XuskKclEdHEwWkOPFjrZ+wcxsQGmUWW2c6ZRpZJd+RPqhY5S0Q/'
    b'xrcL0Cl3i+J2ni6DZPM1z0fIo6JDy+IPXtPHi9H0PbsFNTKzX5A+Y6cwCzgg0FGIhePVcaxNqO+hrlulRd7MdMFywaqajVZ9EeDH'
    b'3Bw5bkyp9cXsOoJny3S9muXSdwSK1xcNIycUJiWFpktQkBK0Wm4IaCq8ceMD1n5QkV48t4StuMqNeSJDBrt2oqDALqKT502sGOo+'
    b'8kogPcg6+Xzg1en445lzYMW0d1GX8a6DNope4LT5KNFqjIGHjtiS1z8HAQLuKrl11IcLjl3NnXC9NQp/yiSNswUZA0oTFBX4Jt5j'
    b'vuJMnvciXYJdkrcEWjiHiFagcZzBa76Wx01LHNIqUSqCQrgCLFc8134FjZ8GJ75CpzAq/KHZpP47VkD1LBAhOtd9yfU8X0eNp98y'
    b'ijBRFIZ3riDgwKXX3sIVxRMKGbv7LIU4hO5Z0IJa/X8I5PIT9m1b9h7e/fub0Td9OZtLBDJ2z5Po8TOFQFQTU3M23loATIk2tydg'
    b'ESi8qtJhhBULeFbwQWTxJlrlLVAfAYeEGcMdeNzfYndv8Ud2eMC2H0vUER/tcOTxssc+uyLhSnTj+8xIRYa3u9HVbUQt8fXAs3g8'
    b'/O5HeUxOj4M+B0L710GdDtu9LTnz24znXcBMSuH7n/8imBMDDyFCglCk9Q+TJfb1rejpgeST3xh9uZf5Mha7YPL/bOiCc2lil+yg'
    b'mgyweCUFmFthRBhbwWwQD9xJiVXTx0pk8PIALMR2r/OQSWM4MSXzIEIfDzsHiGbVBH/Yix4eoIujBzz80NlfPc6AS5IYDgIE/Suo'
    b'cYDb7wMuRHmGO48G/4I4u8/hK14l4WMGob6yd2Oez1OX8isqnb8G+Qsh32s1g/KChtOHVtL4CKtVeeG9APWtXMnVXQ6syvxTuSxO'
    b'zWnxTYI2k8xO+bK22ApDeCjnrgSEWAtIsTp6MVCupGrMrCBB8N6xrIkXifegvgYBBci2ZLkB1UTpEJdzU1xYRFTwFwFi+hvnnsCt'
    b'FHjERVdgLSKHuoK6s1RTHsSnkKJSMETUwlA3WokRoPkwqZY1bu5JXEQwIuRrWo1KvA5uxvdZgRylFXOAcmIptQIonSl0GMhwyMog'
    b'1Bru9JI7WBxSsaTmgLC676z8L7edHDFnwG8WhqMvpppO7UKAFhahmSkGXGM8hDJZDctdD5xgCsLLdvjlNHQKL9QqyjRc+QnJ4VNo'
    b'3r5+acydaQraloiCziUiVH8fgqgkUivYyCNfz0PkYHu1Vh1h9zINT7sUH9/G5qEJBZXcWhbtwlmAVn6gjryz4rgJtCacOCCOBvXf'
    b'++iDs8Ambz45CwXpSYbEE5e6vwcYVkqBYmz/gYn3A6sOXdMN46eOnsgcPX0RbOQ04sNn+XV8lsQrZjYVTT8xs8UBVyiOr2cZbmOn'
    b'MUndWYUEbHowZtA4RCZMXzHT1PQVW+GNKvz7WQPY5GErl7aZa23BG3EjevwvLUDnSmldM1NWyw4LUMDwt5ncvVNp9Fq0lL8ILeUu'
    b'LtOhXpX590kmWqUEJpotoKEZZyA5Ji86k7jN7+XVOGGQx75gH/BT8j3pMjmpZ7JCn8zzyxjulOvq2sJI4a9qhglA9bRVW9EXw0aq'
    b'2REC7ybIeyqENgVFl+pautFoJfyudMqIm7zg3ebotg94yymXhapJu9hIdw4sTu8KTZS1U36bUKsSzsaIOUZdxR2VjcDRiOOGk/Gb'
    b'MhZeeMNIBmMEDBdICp4UBxX/fBJVLyelduPLsNK0Zvn2L1IzW39VZc2O/ac+PHX2T/Nn5jPZIi/t4yP8cmJhYTRZ8vmUi8JUflQz'
    b'DLjkowwkwCrFwSuoZmN5IlHLX+a/6461UDqXM/ZSBXomlkWtwLdWiE0S5vPUV7H2kQ/VHQr1eauxTPN1pbqREQwzFAQbk7aZbfI+'
    b'CnbyA3Njugl+UOGA6how447u4kpmtik+EEHjaqZsBUamg2bv6F5BIS7r42nEUR/3I32ijnEOxldqStOx1225CEzu3YyEWb6jT2JR'
    b'nPiTcfyLscrTNNFTSWZdEimbIKP36XowQxbwmkS2yATFi1/2sCGUiKYu3jQePBuGbvCfs/8LUEsDBBQAAAAIAAAAIVxwLOTMCyEA'
    b'AMptAAAGAAAAYXBwLmpzpTxdbxzXde8F+h+uJk48G+2uJLvIAxlakGWpESJLgugmKIhFM9yd5Y40O7OdmaXEMgQUlzEUy0Fs14zp'
    b'VlIlwE2cwkAVW45l1Hlp/kkeucv/0PNxv2eWlBM9iDv349xzzz33fN1zbxi2xMorYvtv/0aIYFrGoqyKpF8Fy1jQz7OyEi+IFZEM'
    b'sNUg70/HcVZ1N+LqQhrjz1e3Lg3CZNCy2pdxVuYFdLqVZIP8Vvf637/8T6sXrqxevW412kzKJM/cRj+6tHrp6hWrUTKeTKu4KKHZ'
    b'9jiOsiURHP7qFwdfPjp48n7QFuN4kFDh/OP35nsfcWFVxDEUHXz2ZP5ob/bm/uzTp1CaJlkcFdh099Hh/t7hv79z8OWdYMfGepIm'
    b'FY1URIDRGNrO7n0yv3t//nB3/mB//ocP5n+4D5DKrbKKx1GV9HGUz3cP3/rC1FUFVAyTeIAjPfvi8KMPZJ09UhXfrl7PB3FKow2q'
    b'OrbFEEd/eH/2y48Pf/Xp7NHd+dsfH779DKecTqDq9cvXHIjJONqIDUjTqC36GRLo/JUrLgpJlcbUFpFBsv78lzyGmP33J7Nf4lAE'
    b'FOfx4Onsf57Nf3vHVEVZlG6VScmYH3z+tTjcezrffSAJjZ3e/BSmLeb37s8/fOIMPY6RwWhsLBQi6venRdTfWlIFQmTRmIA82jv8'
    b'aG/2q12AO4jLfpFMKmAaqtmdf/YUwR9+uC/mj+4fvn9XABeI+a/fg5+I0ewPd2f/+Yv5g10x++3Dw4fviNlXu/P7n8wf/nx27+7s'
    b'3sfdoK2GK6YpDhdyF4Erce8LcVICk98t8acvhRqXBjQA+lHan6ZRBVDC7WoCTJjtwH95FaW0u9aqCYCrMlnWFj8JX4B2O1AIf7Md'
    b'gg2/sHLnJz0GuyPBT4q4T5ulkUCzJ3eaCMRLBUun6HD/69ljWI/9u/Nnjw/37js0u/cxfGmC7R9PKZdQgPtC0u1/jKQ7glLDyY4i'
    b'EVAHyTSEHz9h8iBkQyhs6hMHaBOlaQNlHn56uI+zqLOOPVubDAtI9rzcczxN1PfxNMlqNMkW0SSr02R4pk6Pi2cE7O/5Hz+Y//pp'
    b'w26SbDT/6I7QlENOmD9+AjKMZa6Zu5i9964AgXD43v2DJ3dg739y8L/ANW+9D7ttfnd/9viBODP/8F0BlQdfvTP/j3fmv31vEdle'
    b'En/6UNRp11DsMdU3IqhN1JfEdwUW8l9iOEVhGtWQ2fqU/FenOf6xxVsflEcygLFtCYccuiaFFlCfVW5VTONeW8nAahpxI5s9URXk'
    b't7Ax/OlCh2qkerDcXrMFt6IGbnG3Z6l6SZm+Zgv1xd02e/7symg8Se2pMRpm0l0s8CZl1XKREmxRWbpT0Avs4nLCmQNR04aZpj6a'
    b'+bTq5+P4crTOGtHYGBdT+OtU27OrAKCZ22YS3wIOxRmh5gX1Cl+TuBjmxTjK+jHpSDJQoJxtEbQB0I6AArYiZMcUW6STwF2GAJQz'
    b'NBgCVfLih4DjkhqsH5XxxSRl0Ew0WXoJTItsmqb8dZVnIosYOK+R7i0hcqnpXUS31E/AvEKLZRilZQw18WaMy0afNfbOp1lVvrp1'
    b'fYq2WxbfEj+Oo5uvR5OQLcA0rnDVkOhrPcbxuvnMpuN1Nuewp9tL2RQXNpNBDNSFRgFaoVg/nGZ9lFUiZqMzrKINAJ4CA10B+dYW'
    b'm1E6jVtq4RjVOAUQ2mLtFzEs7gXTn0eGtRiKUENqQa+u/oL++rfVmgYTJ1aIfNQDaXw+zyoADX2oflnpp2paIN70veNMZn1aVXkW'
    b'psiGbTbJ2iLPzqdJ/yYsGMy1D+vSNCtFhoBBwPIGgYSgpoVYbU2IirKRqSjj6lwFVhhUxGEQFUnUISTQfMO/NmkUGs58GwCAlVKW'
    b'8SCwEDcDRoPBhU1A+HICtnMWF2HQx0kGerqt5yBXTuqqDJFY+foNTReAX8STNOrH50dJOijiLOx2u1fXbwAWXRi0SOIyxA7dMTBc'
    b'uJYM2qQVeySFkRGvEuQwI1YCX6bVahh+kMDOjqS3I7YVqoG0IAJQDaswVrYRSi5HJwnbtrqTaLBaRUUVvgwLdTpoLXugyyK0ILL7'
    b'1C2mWdkdglAIC5LHXRIsYmVlheWU/P7Od6BKiiGrUpVQNUkgq5K+a1hsOliwf/aNsPCHISlXG2aSTGJ0EhqmTADKtTVnCm17oLY9'
    b'g173Rp5kYfDToNWrjTLKq5xXavHuScYbgeI8rp9E1Qh3ME9+UuSDab8qgWV6PBtrDxV9aIjtuyWubfnjpBrBXoBNUJWnVM9TQUuc'
    b'pVYng7ObK5vf67x0+qXvnXnp9JlALFG5tUlSFB4um51E92sfLKzfzXd/L+YfPTt4Chaa0t3Wlh7E/XwAzIf7PSq3sn7wHDuKhXkI'
    b'a6zJRNLQyPjuKOL6lgJkVyKDY6VDwj55leCAnka7i/9k9KfCPzsKL+hPBk0X1OmFqD8KQ2kciIQjEqK/xiVAQRwGliMerCU9+Ayq'
    b'CdIvGGZA36Va7ZBrK6jtnTwJrGEwNMiXjDyoEU/49BsoxU7rj1Cwc6eb8ZbHWmuw7WNw//MCzessHycZf8S3STYCmB6QRrq/awCg'
    b'19WGamgtRZtokwzKbhpnG9XIlsYnLMh6SbZJ4cCE/3znAzSaIkCZCK7Ak5Vv0ECuEn9+630w/XbB6UET/jTwFHgG89374uDz3fmb'
    b'Tw73Hgkw5cX8w7fmb3+hjPcdZ6VpINTlauLilD1zpy3rzBWkG0mIYAg74CyD6Fb5xeR2PAhfpsU8c/o0WOZU09JVZ2gvfNvjap65'
    b'nPLR810hCU3tdxoWeDpBY/JalBRl6C0s7kqU0GBloGgoQl9kJMB5lkmzSWtHugZVDXMzaZ2k17IXs7IWGdTrigTVLZN/icVPf0oA'
    b'V4FLqV2Li7GZ3a8lqhFayReKIge16gZELr0mDr74FCQHObX3Pp79RnuvmufZOKuacNY+JE/0htAYSs22rBrgbKCaLQREveK9jfsR'
    b'Md6Unzd6R+FLDuev3wOHRBw8ewJeJKI9f/D1/Kv9w7199FXme29b3GjGV+yAuNNIS+IKKeHQIALrV1rFUlzgqurSTS69QW2hcdUt'
    b'+zkwEbSDZlCwqQpu9NRW2LFshVOnBEoyQY1EUsJcY8AnSjKUzCBwXizRNenkw84wTwfi3LWuOMf+AVFWjKfohYwi6B2Ba0X29igv'
    b'qm6Df0m8iqxpmwvA/MiCFS6fpcEZVdDj6BOEm1RrafKKf7OBRLWhjAtWOgy42RYRSHOgXITu8ib8acF+f2lHWUtys+STc9cAKxyV'
    b'DAZEC4g67ccg4NvrxFgRwnhlRazj37Mw1SWxzkCMSURG5KUsqZIo5chmiP6Y3pvoMiCO11EaE47wyzbSoTFLGuVYBC2fo4nmK4xz'
    b'6BLW8JYcRDI/mfqG7+W4qtK2EXZA55axhws1sBGxIDAa1qo14cCNXBORFrVmninIcm1bLlrbzwG61TTPGpYLEZCQ/fGlk+pYqaax'
    b'LFm2W0mQLkCnhbQ8dQv6XnZHghkIiyqmiW8TARvgL1L2ljJ4Ae1FQi5odZU6c6axrBsShrVmNt7YiCjdIURqbe0ZQFum94K2huu8'
    b'qYzyvIzPqwk5es2d47Kr/6xtlOZ90qdoC1d5P2f7PhhV1aRcClDUH9Fiqb7lpkUqVeU/XL9soI+KeGjYDRqBeRYV/dG1qIjGJdlq'
    b'mvpth+jH9eKlaFsrcFwPDpg4ntJxiOGmbjtOj60ZucJEeYA+WhA0Q+S2QVs1W+ZNW2sMyMXogcv2ZtgRONp5saUc41XEIFSFhE87'
    b'CNoAr3FbcpxJsDpfloVFdMsrUSElr5jDSVBIASTdnaJKulSZcdkgLq7BHMMmlzseTxIwlqP0et53vBTmpUE8BB1RsrZRzgQLo1fz'
    b'PI2jrCWtJMdg28jzgdNHWmAdBdC1t3kMYPQT2FEb3TRj1xrObsYKMJsJbFDRb2VThdvykwEvGTTAyABdqhawC6KhQo0pWGWuM0hA'
    b'MuJfjX7rWvD6aQH2c9BbtrTkBGrIGeO/0RRdtNOyBXhfsMuhWUKF8Of7ciqKdrU9DBZcXI7QgFmRTQF3xmrZbQnm1GaST8s3cGiM'
    b'uauCi1gwnOjmYDmdE1UC9Nso8ulEgHuOccIqB0tzBJJVJFgwydG4B1Mq6hd5yeYVt99INuNSjKJ0KPoFMiDNCwCWXTXEIDfz4MU1'
    b'uPNigG06AXfRNKJNN3TLEutrR9waJWkswhrRKCDikoZ1oiKd2aoUQphMy1EYXEYXRfo/sFqnBHMcui+6piO4vpqQt0Xc2TLQcHFP'
    b'rogQuncsaregR0iHHWZJ0HwL8RCENsR3NTBXIijTGtHkiIWMuoigRbxkeVMmzA4bFgMt1v71I7kDkCdyW3M4ztvcRQ1CPdSAYSRo'
    b'BPoRWnfwC3GiEKYpJl2pRSM26oKqAwlXabOh8EwGgnB8KwTlRkIHdGbRR8c273dpU4JbbgYnuG6wGKduVth0Bsq6fjF59x4kDPgi'
    b'ZtQruH71PHjvj+e74Lrv7c4e7ovZ757OH/2MgiGup/Xhuw0n5U/pCBSP9h7exWDA3td+MADKjful1t1ZVpboqyT+QpXoQBENb30z'
    b'jq/rNjABKy9iyU5paK1p0iu5ZplPEVD/NthEo2QwiNFCPaHg1M2nWluvKTLlOZmO8Do19uZgDY9TZIOsg3MBqO7C2jOzjrh4MfTp'
    b'W4DbOzPnCwh5Oh5HxVbHWJsuYAuuyo8hAsmPHg5wuPd0du8rit48eCeow1YGqguZU2AIGP20qA2LNpwSEYnpal01G//fl15WBvK1'
    b'G9DCdgdP7gfOXpZncqjNrVhYIwLROiHwz9O42FolPzEvzqVpGKzhlu1ISD1ookKL/ThN3YgGFLgAgDZVkWcbtZkpxNaojxIKahA3'
    b'CqAmgyeE0zTSJ1+2rpXRwpvxVlsGA3siHwrvvEKGCVs15Qv7akqB4saQpKd/ZTCZhaE6l5FMK1nBJ2T4IlORx+nwKCvBi7BoGLs7'
    b'KV4Mei+aceQIHs24c9c+CLOaSqnFoLtWKoKHPZ3+mmj9INm0Qz6gaKLJBMRNaFpU8iRMgia10rYgoHwO5OJ0MAHBtMWvls4gEIs6'
    b'ldP1EiYwRXRR2PNErcCjpYstLmAFDzh72hWWhcfvyMawHA2HWRakliWqXP3ZYECzNJbhEz+sqcSIciNNlII8INe4nWau5KEjq6V6'
    b'NFTlrzRuY+8YnrELNYPzebtBhkQuQIsjMEHickmFulSBXi1iaDrNXxKN+mTNPjVylcua5bb1NEQpS+swtcR1nFCSuersX3aSwtRy'
    b'PA34PNMH9xQQf8U3TU9IcTCKyqu3stBJWOCdrhwRyzQ1zpuEjicxTFRbF9HqIsLSb0VwO41gjGtnao3LHpUjYYXX9JlXoFvveMKR'
    b'xDjGMxdpHptYWptwyh2qEStV9NyVc5f/cfXSajffjAucY5eS56RqodMNqYZI/+AWdJSPSs4iq0umWLVkXQsK1RQcLU5UQ5wWnMcx'
    b'uqj1Zp/vimtRWV4tLkZJKmbv3Jk/fmKC7ouNpKaD56OMkgVZAvB/FYF9WpDot+fgmk04Ic84crbzWOWUPoeZ5nQkJW1Lb9baIEnZ'
    b'cJJK3OkziiNkOKqS+Rpv/ADKwlY3ycq4qED+aXGzZk8K02efPZ5/BUbHZ/uz33zKRhZl3orZk9/N72FmqkkK2OSwF0+u1dNmgvQc'
    b'aicf5FubmYyklpG5EgKPgPs551r08zRYppko7WQO8DwjYT0fbPnTfRXK9BQ9k6BBCgklZoypE7JlQbj1mo5xWKvi4A1U/QtmDPBg'
    b'xpY6NhOuTUFS3EKWSux8DEsQNqkeUytQCx2fKiH3x6JsCRS/XvICx/zsgZaeIxtiIaBlf0LOoeVOkyUXqJTooN6bTVknd0hJykC6'
    b'Eva3tCO7CmLX8TclJvJP6C+APKaUpG+5VfUYvuWELHuBed93lvrBO4uwwaqgv3ZGlr1I/gKQ9kctAO401TKyZgDbCU0rAeZpos0L'
    b'XNufluE2RlCAoVf7RZ6mS1i7YwPeaTPLWsznrCJ6EWW1lVLs4FoBu6iotsKgAwPmGzgmJojaZ+B88F2DYWepSaGK5YHVDjcl7/Hz'
    b'UANiVO5QbGfg7TTJJ0kZ3xYlYXWEpRlV/RGl9bnqSOZxrLAidg+MKPjpaR0EQ7FU7ugfMfFG21TRXXn+Vy5qv+mFgdHoxhE6WV7V'
    b'PVnjnGNixMFnd0CJUMK8kzeOu0eOKk0OTCH3b1HMfrVrQzAOsZqh6wkb+wYPYoCOykTWGI+jCYXdZKaMbaq1TepQW17X0RuryTK0'
    b'Q/Ym3ZQsOs43XfYtwWRgvC8O3EuLz9pYLqbPubPOPsfW2lnMdQYNl+tyPdfa/BW7mfRUmzNVx7OiaFCgmCOQ9PmIQ7b0fSfs2UXt'
    b'DMznaVay9xXbY2aTAVfPa3LqrKwmax0oOquyahQ68K3IJuxc6TV/uXtrZ3pOfpGiSLcEOLyBXC5YQeQxq9HnDtVz7XTvLDSgBBbj'
    b'OvjywQ2XEC64Cp69YDBXyZtk3KzJXFlQavGkKnuNdg65n97Cyg6ePNAGmdGrHKNQapJByb2qM3WluvxGewsXpvmQrbajQI+cUIwI'
    b'8q4OjI0OwwvrOjhVG9I08UMm69Kyoym2WsuKo9Z9nYDcIdGpxaRUxD1cvB2sCChZJk4QFEtQzTlu7prFzD1vpSZJsxF0uLd7uPuE'
    b'LqM9uq/s1QbD5hvKQ9Sqi0Ue+7XQoyP5+BvLPUsXU/6SdX6MM/WDjhqz+naXHRaustrdMnnMio2Vk0jlkQd/+jBAVpDT4dgVwq0H'
    b'r7xpN4WuuNIOAWCfZNDcXGOI273wErRNbiyJoLaURI2woS3aKrjBTnjTbmruZlTIvQkiLAi81qiiXPCqJkNWd2q8ccX3xUtuVI1c'
    b'Md3KdiySgZVIzeg4chpDiWJbjz2IwWBLG0iq13eCCxuPJ9VWh4DiJ+XXPX5y8PuneCDEZwaHe/uztz8QXmLeUy8R1EiKZcUNcmem'
    b'fIVGjztMNqYFjcbkw7xsrcCoteJWTtkmm3VgcyZA6EcTGXAl/lyUDt1y1QoTxQ8hK0w4dFtqXLh1beuMXpajWszHKNo4TjTYaULx'
    b'4kuvqcATNa2bt5gyxtqdrkG/4nytrJgLXxzfuDN/81PBd23pkh5lRZIYrdWBhSqrVahE3ypjinEPvl7FY7RrGe+MeA/4KSrzrNd2'
    b'b5qpe8B0L6vNEyKylC1q2nBlmO6T2U03W72eFQiQonoIawB27XS9UafLA98j1tOyjeh81l9OS8xxMMMWgXwAxEgg2dejwQaIN9xZ'
    b'SGn+xFtrVht5UY8UGp2oBg7IMSoPHg8mZR0OuOyGuNbcsGM3N22ftgTVZB+P8834PIAI8+EQFIiT5e9LRS+gLC+W+/LpEijB288h'
    b'pBYZh2GCep6wQcPKR+HbflGvq72ORgXsXaShjKSr8qIQ6ltSwZ5fwCqJc3Us41DebVRBaOsWnW0lu4kt8mSN2lqKRLZVN5ZMEx4K'
    b'WURausMiH1+Q1q5n/Ep8XMuX7ygNpcnLhX7Mx57UsOUduvYcfemh5ScsWjSo9VmkwRV1/xINrok7jAteIA2tQTla6wua+piWtFzY'
    b'UEf263O0TVYwuRshcrjCGRE8nmbqKGqaCZ01vxG3Jce+sLu69kWaR4MOV3umjcbRMm18HzkarFJX3z9OBkezL0kJ9uROyEirfSPK'
    b'Exh2lmBD626ZJv04dOWDlUEI2/yb5w/i0chqmoBYoCRW/Lym1WijhAB6AeXsu2fWoSTUheZ6WttMqXaJDYmaZBtvAKuEmQVMXiTI'
    b'8OLK5bwfpbG8ExjczDs/vA5aYHsc3U7G0/HFIiJQryUbSVUuib/baRgEBZ4EuR4VbTT4J9MK9r+O2Y6TsgT4emWhWdPtTGotbwLb'
    b'uMt7s8rRHXanWYKCOZRwUcPR6ZU0NoyJxajUBIB33xYHuZIP4nDRoIuUJWPiXJfRU5VDL1LtHIIedMZRgTdMA4l+86VOm4Hc3cGH'
    b'RCyCiGXanGtYv70s/INpY9YMa3dpaFMxILpcN+zSR6tVP/koY2kOWiTiIjpHI7Q71NuJDss2iy1ZPaTVSWKE2ceyuq0AWd6pFy/J'
    b'bzcYYxIvPBbiZDy7jbpmzGg4l4011KiweyQZrCZmQCNnk8RSR5gUguVyddO5iLKNGHx1ANwdVeP0Ij1DxD29YfAul7r2QyvNl4HG'
    b'CdL7dUxzhJ9AC/gfNhvWRLd1TXQba6LbWGOCKzAMd4f/GS/uQ/+vUDHsJ/z/pDgTd74HGwqquKVSFZv8WVbxhA/Xt4LGBpYOsMB7'
    b'c4SNYpOS9w3SEn4tpk+j2GGZY4lEvNolL3y5JKjf9eYlXBiGUcCEGZJn26ppBIyNHKkQjsbfHq/N/eoHbHwTYmBt/FpuBEAwWxw+'
    b'2uJG89EZaUN1b9475pI6GGmj8rM0W99wT6oEN+t6zCmnqOuASSXyeIVtWXVy+dbtFN32OjUNq1jPtPOaORSnPm3ZFWMi8s2F1WQd'
    b'9OpG2xeWAM5GwQ+AOXLHco7wX6O+91qBkNJOVrTeFoohgD5S5m0YmadPyKBXkzvGsm1BpEuCk8kFC9WNjbCX8qxS+6xzIG68yCrR'
    b'iJngQacfFWRAujFDk5SnHFft1pJDa0ClyWYsQ0T+0ZgHQR6Fgddx8dyly5YLjEXXzq2u+lDV9aXmfFYvTctxCfpRdl3td3m3I3RN'
    b'yBZa7CdseWEGZ1FRCwpKkMtOE50a7EgZgG3a+wY7tpyW9ZwmW3ZhEOfJnfm//kwG3ChV6Nnj+aO9gyfvY3I1PnL07idIRM80PmtF'
    b'nvwpNyXcclDoiLH0W3kOhTnWZPsDVILagm/JmPxqhzLoHFik5Lb+7nBClza4enqrccozirSpt4icWIOmgKfw1EGEOV6zmJQSHvww'
    b'lxXkskI4Gizj6gYovfCkjhpZgx4VOGKjxwmlN5n9l1B+GgnhRjaaqUDUNW4Y8GyTc8feivEJa4FcF0yrybHThi76+ENcIin8wSqi'
    b'd5D0/L65h2bfCXPl4zYnhaJ42FH7y41WydQQ/76tG11Q9/UbbggrpJUTsyjFHLva+eVRzcSPtADWw/D15ajJPetPC5g2ZS9P7At/'
    b'EbAmxvAWta/pqGMxR+LZmK/Ly2VHPeiz7lyF0alNdhwJsV5wM4CfmlwjklkJGAAAkwBLW+QSqU74Gcjm4m1nmMTpwO4hIaX1Gvsq'
    b'9gvyjmZnQdsTzDioQJg7rImZ5746vDRWt5D7gQgM/RNPgKWJ5bwZ1qpr7QbAR4PjboEFSXFwDZQhqc/kpJSz+qxMD7pQZcuWo+jR'
    b'8pLN/X5NU225ss7qcvTtfWMfnZO1OpecBdT1abYk3+xQF745V91JkonlS2NLtbfHnDfZ/Ou78kW3confSDDmi3orwcqJ3bEsUZyX'
    b'CumroYEU+cQQona67JytYVpWkacy6KwvcZsjLByBGbimV8s0Zzej/swas5TM3UbtJT86ZoQOdidVphnNr3TnqVDtTiIUVNIFILbC'
    b'1i36X6ejycbeEwXHwAES3MqLm+Ukol1lJtwsA8PgW7q5eEWQWO6MOCoFqxANMVpew4T/GH67DFviLEpLkm+3q3Abo3ib+D6G5lja'
    b'Nm39ztWSsI33wnCmfCjQed1Kc2dzuhMY8/EPonLka0aZi+/k5suA6xmTdE4RSm6KeMZoDlB7usdvKgwzyGL3hSuV709PW5n9CdyB'
    b'bZtOZeLqOmLuY62i8j94DuydeVp0aDyVsZ4Q9NndPX+PgUVKdvZdZBbtCZqm3VTiaVHFe7Wp4VlDQ2lDPBDwDVJNiYkfxltlN8n6'
    b'6XQArqVGGxfAzME6TNBOU57h5dkGOthLdwot41oDaznlntbgTqy49Go9z3sDfHT/LcqnUpDc5UNJiKeVZRO+7pLY2kV3ay3O66kr'
    b'yvWof9PRuQs4ZYHExuwbNa5zpMFyQLj3d9gGahNFcdGIA5ZcMwfnYjijTMb0MFigJsXq3yh/91DUvKAgM7U0KZ3UsasLEriGKqPo'
    b'uEwm94qlbNazhD+XPE9Cp2lbUu2lrMp/BMQLt9dBEtxcCvr0CECw06AWFuygunIDAeYLhfqVShBuG3HVvEnqLCOWTACqwfLyMr/4'
    b'bL5ksikeWglePOmjdfLFoAd6Sd7KtG5YnjolfhwllZhmVZLSkwd07plVET90CMMWGJmp8DYR1asrUfoAYT0e4gMEtCZ4qJNU+lUE'
    b'KT7OZcmY4F0sonEccqT2qDqmmU5gO9qfRcXzRq6kWuikIThC4iydh6uGV+U8rAVTrXEpQo8xao0cYcRP3bIMMjalprLRUYsnkmRJ'
    b'5SIvj0XP0sWQs+qkHUMiHGhoqKjF9movon2MsRz5rP5s/13KxqIHkSmZ5t/u4pP28wd/pD+1F/oU+vWXdqVEugmqJPTCIC1+baTV'
    b'+Ghd01uYDF2cPSswneOMedbOynjQ19f1K8klnjxYKRF8B72trjC5lc7jSG0rSNgwlPs6Utt5O0C2Xlsz7wcJ/ZOSleQLQUL+4DJ7'
    b'eKjiH1TlDNZWIQYnlwnJhlmr7qHAC/hkXtNTuCM6tUJ/hDxmlVNMT0Ti+Q0Wd3nDyfP5hpst9VscQBhUAx35UoF6+2DxW7y8s83b'
    b'BtSjM0iiNEcTuRzlt4CoURq2mjxPqVAXg/flwBHu62IghkaeBiP3zKdWPwUqlfqdZJbC3JQXsOf5LVznnNXUXm/inzomYmr8c6K1'
    b'poefdEI0M5C5h9trBvy6d8XpqDtN3o1g77hWqpaFNGpUVZZO8kh1QhbXLiIzdKn5X4uH0TStahcM+RqEBOF6d5oAsWuJGcGOCcks'
    b'1beb9AXbGb6wJyvXSZivy/zGTOKjdqx3A4AyWWJvr9Yz+/1hZE7xcTtTZ/N1zmD+rZd3/Ny9zxyVAHbsZDXxGrKnalN3o9a1UEhD'
    b'bNqJTGuOIvX+1z869peGso+NYjdcdHdTto6SimrCVmd9GnXcom578+QD8jp+f218+DnxkE6KGzBedp2UHc1+0hSqw0bzXrOd2qUm'
    b'16b+MqgVEHBdStvDl48OrloP6JkHCPlZPdXZfqhlgi3bmGgZpWl+Kx7Qcy22PWF+KUOn19ZmhX6AkIwcrOA0LCn/28awwTr5JIP6'
    b'axkymPHp6Tx1Lq8nSUfZhK+71bghOEiuVyrn0+atJx1NZXXYiYDWwZA7ln540H7SsKb1aqcwz/P4pBveM3663Ml6h6mzV/OkE+eI'
    b'uLKdZlCB8tuWVvwyeA19ysMPYzS8ndBUnoJAIXOc65YXYkODeXu+htEilL17p2zyz/7razDpn9ZNezq/JHxAMJWl9eTnTotm+f9Q'
    b'SwMEFAAAAAgAAAAhXL22AHiZZAAA+GQAABQAAABhc3NldHMvc2VvdWx0ZWNoLnBuZ0y4ZVRb0dYFirsEd4fixaW4u7u7Q5Hi7iGU'
    b'YC3u7i7FoTjF3S1Qirv749437vfejzMyzkmyd/Zca8pKtJqKLDoKMQoUFBS6vJyUBhQUNNLHBYeE8PFknrsi4uMF2l1DVgKqZpL0'
    b'8OMGzlZcWRwKqj4e9cUc/uMe2VVO3x0KCqP/Pxf0sEuZFRSUVay8lLiWj8lp19dx7aXk/UczS92ooqFDB+8SdW0QvQrTALHuo/KZ'
    b'nZEOS4uFL0ulddtX3RivjtG8aU6miDCQUUPCHmVGPjg8VA6UqK5ZhkwBwG6CqSeKxFq4gC5/FEtgzsOWbolOICQuT0BNVm6xmnpv'
    b'yXkX+XIvcr+37j8VmON/3vg+O9vmndt177vmeNq8ZOJ/Wg6O7guLIvc7cJ6ZRaQIuBAssJVmO35nmvGbsXndgj+8D5oJlVIQLNt1'
    b'm8n/1m7fYldqN9aPKfqSElfpaVSz6y4gcvcbFnO9dCuGwu/g2ftBhJOT8x+M6fNZ7gtNmjqYMSfoQv81SLlJGo4mFzcbJ5C2nepJ'
    b'y+M4UZb80Wg4T/SlX/TFCM34JepB1e8x+NE7Xa5QxDiznarGXf8m/yDpoM751JhsCQSgjEfpue/Y8oWgBkWAwWABsXiWTx2G4yDe'
    b'Oo0m7fd40OR3MwVCbkICBFUlDFg+nENGl6cNxur0Ud/Vhdyz/KT7lIMKpHxPpQj8BoOpy6K4mPOO827B1zIiIqINMTbmoTbTm4I0'
    b'u8I4WelUKYr+iNO0pPcsRwsVJISuTxKFeVGiNALF7aoHPnLD4QlB5zi9ndF3Je4iU9OwpxFX8/3CvQ98mbVbCnKXPdHO32tAZanm'
    b'Y8x2Uk+BqabSMjLAOjE0z/i0hHyYfjhCBJvu9LSucbvoFQ2BRyn2o6gK2BLbNHHhY6kxKVXGV8H7reD390nPm1yTZ0WBzwX3OYtq'
    b'3cHD86hs62fP8noJk/oxVO+pWlO6N/7RNcEUkogLr0UHdMXVWME91TRe6DnQ6IjQv183HOi482i1RnZf0NS9Xnpp4l/q4xQbgYkc'
    b'52KFBJZC1AhmYAzJOZKWU9/BJDdcjkVRNonKZSoDZguw6lRHK/zPKSIWubPUCx8DWbQiwxsS5Yj8Ic+c2H0H/BABAntSaSRwIdM9'
    b'MOcSGS6pcmokjWW6dWGEQjPc9lMo+R0TWiKh1Ht/QlpEBNIaTFh459ogLbNx0GUr8TMAjIQBl3GAJ4yagdF3FoYEIZgyDaIovnc3'
    b'9lg1GNUs6DD+KjP0AGOTh6gVDpxxaTrmUbZX6pa3zllyOywyfMMi9pv0v83JmcGCREPfaWBjPBkjoQUZZkr45CwKrjL4ZQkYGcsM'
    b'HUjGekcTv6CQ2Z8sI9pweziiUMRMliXupobU9s3WIY67bA+71cpJlqYxDX5yy763Dp1ht2aWuBYr41w3OBLg5JTBQD2YmJerR88q'
    b'xUpdsFZvEy/dPLfXck6dsoPu6mdTXBYp8da2Mw+Kj0SwMUfloF1z/GqVWDkykiZYRrVTKHYe/8u1MFY5Xy16wSd3+rzeqbP9vEPK'
    b'x/67jemcOUP+/f2BZLzQxX57FABfnp8bGXWTT7Oh0m362yUYvBJOTK0JrI25QG3V/sWcFDEgjSUCb+mida1Ff7Y4LpEFVA90UMnz'
    b'16MNfW6NTVnXVCp+6iLYkuxJv12per9vs5MZusgbGiJGJE37PIvkiZZqSVzoz/bvNZ7xa3GcolGVSOdF32kOsljsme84eiFXoUYi'
    b'yi5Fj2fX3NbTYstOurTq43xW+H3+c+9+OONunS6tOJXCFrzh9GQbvhMRDgrP506SlhhXFxX0C5ygTML3Waj0WooMbeOl36WUVS8C'
    b'zl7frPXqpislfKR+0eS4V8dEhiRMCyZG5AWJHmrSwCN/fVHkjZ68jGMZGAMqlyheYgeuS3NyPkURhuUP2Mwkz3Plc7TWi5e1KE1N'
    b'fIc3XtIf1solTHGksISkqGqHwQ0w20EDPLl/HoFtX/7x9fw5Z/2MnzHMDh9xZITivsRTXfmUAgKUjIfR0ritfI6od2/ZHA7//CNR'
    b'nYywZd5HbzEg2mREWM03y9+gqSJOHyktHqgQWPBq0W0byJTXNKjwjNCTfK7+2vMv57IhTji2WpvctrJpPNOSKx95o6Fu+a9FIxVl'
    b'ncvvkc4lz/YgVoO0o7660YvwSAtId40lJKJ4q0pzZebYfzytVK3fKhsG7MeLjMAhOUvo3EtLbcN6xCXQ/YF7xTmU0iHHmz8SGrTg'
    b'EDkW07sbzxnbcaucx1AsCVBj9/2N7CneIbDH8YSk/Z/4UY4ytDlJ35ejf49tiDX7c81QE1K3DZuRK59OpC7fFIgHpb2RYoxpaQqx'
    b'nMWGq6mkYK+w+r6phiStljKwJt0lp5Hf8jXBEbNJopzJLwWHvQi0rMVmdPIb1MvFyPSYlhIklKpuj7lRG+vedp3d5KMgLbRMngut'
    b'oOg8ar0msN95ixi8Tb7cNWYv+Juot4SMElqCqEDAJt0bN4tOjd3eITGxlFVuhIVmuVvRPOCIH1yJOBF94VFBeVKkxlOwfmwGP8B8'
    b'Pw/6WcTyDg74619o9t+cVjkKNd95txKb8pjjz9fl+UhIC5EyTTq4MS0ef33z97Os7aZ5pgdSLpWKXbLBk0LPENoErn+M80h2tFVl'
    b'LwzICDxpqq/P34lHDPtdm0LbtIJ94L5VF31pzf8RR0aZtmW/LP6doyGIK6tVx4JptK7T757yvvL5Ke64YPPY760vhA8Uomai4+Gs'
    b'Fmhnxr6n8MyWpTCu74cfN3jypy7fkQpXN2by2qk7vkkomyhe2XM5nXMIzaGoVZqiULxoyF4mUnyTmctqQ+1VsY1cEpGMiDiCfRrL'
    b'RfEM1UUazZEi8WyonZ51f9GF+JbxLPUaiRPIqP4IlUe+MNZMKYQVs80ajoRkIXhRFbRJedQ7CWmi3f7xdfvGiau4pk1qKiJ4TPtM'
    b'uWesm5W/v+ugiugnGuEfsOsEhSgHvYfGfo7bYr74kri7PrPF001DbbzB2nZA0fuNEwSvbDeywSvvXVD+vs1CoMG0DKMEnkhlsAMQ'
    b'3gnRDBWHixhlT+JnYZLNs8gnzpg1Xxgc1a4JZkLGKj7NQBUM6RY9FsFIWZWadQCYCDYc38FJUry5qRNCsDXbe3dxB+YNprrqjk8c'
    b'hWocGxw4SGulbgrQ8T14dEpEag2R6nA704qnv+jEAC+202/889S+Mk1xW2LzD9jaXcCcyoo9kN8fP3w/WmDG7BgrLKDXyoEozfH0'
    b'0QnDtfRMmbyerZXM8hWVu021v32B09E0FAdhbMj84IiZRiwe/gS3ps0lxtGtK2ltcI5lW42mZbbQKD7An2w/krNR4XnqUmaEDcg9'
    b'CG5873cvyOzeb7RuNny/PBmo+9PGzJ6regs3/Pvvlx9uN/jg0zl4PzwA47tuz9PCgBnBbS5Io9J365S0k9ThTAB86DhYFeZ/lmNj'
    b'p+WVR0SfLBtiKSWzBjEZXR1IubofIdQsUw8KByL/bMsvqX+nK65V2n0yyX9Ke2yVMbbZztnI0UbojQyWbOcrYUEOuaJLk3tP35Db'
    b'vemjh+a/eZUflbhkEYYp0SSDqyx+kyIJaIfuQgXV/cR1pKnjo9UgBuPLaKeZyiJ3bKHRV5kPNHe/nrqUEmXQPL1b2x6iXFWgLW3R'
    b'EtshKOxhzdu+nuwxzmi2Lw1nsVqub2P657+YT4C4s0Kzv2sNP/3YbqsYmr2WoExmborQikfqBWTA90HbzJwTYQgprF3e1gYLX7Ez'
    b'b/+tUfuSUrYbcUu1dPvcxtEFbr9t7dGFhk7ChAaJ30ljCXMMdesVoO+633DJ0rIuyIPRbHwAn/+oKcoJNIFynCSZGn/Rdk7lpd+s'
    b'EUGhauZQ2WPZ/4o5b/ZLaOeyIToqBpGEUF1Z8iVwS7qhf9rubLyL1DK5nQEdIuP8PHUZNss2s4kt1/FbblKRsC97RUza/Eaqohpj'
    b'pvbIfvWljTUp3k20P3qO/RPa32eZ1+DNFYMCCmjom81zTZMdexGkn4d8jdyEdpd2Vj74YZn7t1yF3bnaIl5vFgoewOoCEi1g/pr0'
    b'kbLnsSg49he32nDeFVK1YhCmdOnu84QbpyzZk9z9kWVyFK49vpmZp5onCz7HtauQfqMn63rNnBISeC5xZlXcun5n92dovWv8kZtr'
    b'+h2MLDoF5vhzMmY4MTi4VrX5w1fk+22oUkh8+M0OvXUlzXpgJHy9/UEh7GYpB6yjKqJrkhRPXb2ddljmeVId7JqS0lkq6snwbhFV'
    b'a6cucSF77Rzjl12Fh110kAeS51C/YOPab6X5AnpX8cLFdpY1/pO7VlYeISIYqInEQ98TRP7VABFmaAjPK53T2Bdtp33srQ6zZjGf'
    b'MwD94cuSEsO3+auLcEd4rLddJxHmnhGhs2pFhWQwn3Q3l/0lfZEhOm18H9xjoBA3Dkts7cHeLaTbrv8zjq4EDtEr3bdYRKCK9sIS'
    b'ofwr+1vNxD7S1lbwwI/fGi/z8eHLCgmt0Kfy4b5waXMqVw8rJNycn9lw34hGe0C8eZZSWHMc6F8A7YGe2ESSESL4QzVNo/WEFEeW'
    b't06dzJJ7RDhRknixMYUkFDkpEPsyobIJviwVS9vQBbf7rLLzeuxG3TKnVqvjVqVUP91bSkDfHAdHFhE9UE2gZ0zaUfYDzQj0sEPF'
    b'AhcIqluk/21H6I+QEPPLXwEyS2Y0VOAxtGzCey6w5fLMpTDTlPEh+QaGhJ77JAwJxH1GcWWKYSuVKuj6s+fAz7visirqpFxPMkhk'
    b'Oc1UYtxxJUommEqCIkdOdsBSzsTnz+ZvsBgdTyueVg5QeResdusMlY8QM1tnXdswNJ8Z1GjFz4MRV544W6jVjWmM+C+EYzmSJDSk'
    b'/gpf2B4bCV9qHXEzjl0no0BIOdxbu7lAFbqXOCXs8lbkDEe4YMtO7Dza7CVNgsWeoFM0bKXuxPgc8ux9kJ6ucUZ8aei7mALHf2oO'
    b'7IG5z/PzdhN9WTrne1ECxBkqfaWe1qHSKlAjYGD7Grn3d16dF3hOung/UgYlQklBInODKG8p7leR84odMmoOkWV9RbJh4aBlYqgn'
    b'1Ekmhor90kmh/QnNsqAVcwb9THk4B2wx2gNvI48G64Y5T2+BD0UyyLSF6vDZ8rFPMNFDV5v5CRcQpdAPizREf3SDssGWgWXp28TW'
    b'hArEo0Lzxb8/sK3kLN8KHn/5UO4HLUMGzG5adaDjUXfKGtvfqlrMOV0UuKKA8U6nUvLgmHn89MjDSlYbNChVQTIvNuOUVcOn5FUH'
    b'q5t1dvM29etg/W8nMy7z/yy7P+O6EQdg2FZ5UCCBcvozZuQUYULJ8ceeHStQHd/QmL8sfaK43/X3myh1kK79YBV7O5As9KVgegBA'
    b'WLMrcMuBWrildEvN4jNkAZ365uLpmX0pMTDnE+9njF9yPrRMyHWvOXTvniRFNiOjSQzTUwhpgZ67r9fB7RdTn7XhMPk3ot0Iz0Pq'
    b'F+PKPstRvlRWAVsNo/V4wezaxd1w6zDPBc5UkIWP3fjlGRHGqI1hI12sMq4ASMsp0WJ9WOwLEdBBMSkIaKUtfbZZ1hQEACoEwxaf'
    b'2gQRqhd80YKpWj0jZizwSuMYHbSRUE+gJ8P5mN4YGTc/reoXw2tYiOw4Dd27rlDHSQsyTLm353KTduYLkC8803SaOXlICa/XNt7D'
    b'Je+v9PuwKMT5UhwRr5Q7LE9HSfIoc+Edwl5zINzFe8OKW1LyDoDJy4QQFh9xm+CZFj+XqedHwlm2Qns1d2KiGFviwURDQOfFd2Vy'
    b'+AD7+0uaDT+pbFumxOdoSArIfIu462ep9BZEOFpPWD5wqdW78jYaQG2s7Q6kHNX1SboynHczRpEw9ZVIMMyLIKiKs44No1LdqlkV'
    b'KhwlOJ0nG7KOSG+0mkfv8Riq30tVOdcyRPJaaC5qW9oXRTfYx4juK/mtnqRjITHHzFRsw+TyYN7qRukKPBIrPOaIk919lGsqTV7U'
    b'RBQq7mCAGfO6JMWlMSNB/hpyHwJ18fybDZJ0lg7FD0Ha68SK1/ToDdsDVR4hHW0Tv2GgHRMvNjaFXQ2y91nbiS5np8XKrTIQD/7u'
    b'6jrKj424mOXwtLFjsJ6wS0AyI0IOYO9ajjm0pv+n+TQ97MVtQ/yz9J+XYLoHOL1oUPgweJm0lf41fqPji2w3AzvtdMwR8RZRitkB'
    b'QTt9CRORTl5iPcoVDpw05++nV8plQgOznl7TUBVKuKjKQ6Q96xLKwPB+FWfUvVB7/XWZIDiYVfpJF3P/gs+B3d7ZgWZlKlnHca1c'
    b'zEBuv+6cEk0uAUrkqJsfG5Qqs1DZ1mXTzcTg+IJpPY+BBYGw6iNCfBcsrDL1bFQ+C7LDFWb9fnq8ILZl7YsHKz0spe+/Qn5fCCoB'
    b'VyaeTP9MV3XWai6ep2/6Kl59+wqMkrd3M7BDTXJfKRKmHHHI9lQLbMIx+je21JYSKYVuR0PKrjZpkAXlZ2fKRUQRX/xKcpOYuyDM'
    b'WTvFTRD0ZL+ezgDWGuXjpi9xC9/cz7ZQsJDcXh9qYkUYVZ1hYse+7qngLersDSgAcAbdE8Klpn6VETu07rdHwplZaQjZzsnqYm0N'
    b'3hs80/xylHaGCsuL4THYLDX+16p2LGhGhp80B1XbgAKb4MPIo/v6Tp8HyjxRzbefi+iLICUrGPOj3WQtn4gCVLtyS2/I9UtD3fXG'
    b'6PZP815aPbiSkONlukO3HtW7Y68pf6vOpazn9NkU7YZqrCbSPqyJ+6b9U1Fxi0CqqhpsZ5n0TmKNkMo+e7hGeKrjh+FBjaJxpyJF'
    b'+zdx/xBEOVSl5N1AZgrHH/pQLYODmjeaEXXes59d94/kJs6soLvAsreKqUMSV4Tgjdwni7NqxSIf2vxABfjnb+iY9/FRS0HAOsWk'
    b'qnrPKK7ipafR6ulze0BjgllrIk90BQAHG0wXe/rTdbtw/PCbgTEFiSQLzb9uKQhgFwiieO+dt6Q7EHW/kV5XfD2v6LNBQ+iytJG2'
    b'eAWvqQRQ4Gxt42HioPQXxSXv+DFRoE2yIG2JtK1zdQwKYKLVGLZPXLh+bcbrdJoLdLMa0VxzWh+QYGMMS02JDC/2kO3H2lXes2zH'
    b'DKfWsRfRU3WeNIYwKi2Q3C8WKbM4VucEeedPRtLgWDrtT7jBAtGa+AIrkb7ToEC2z/HIfwrcyxw+a6MQMYSGY2Ig6AhESf0pSSTs'
    b'mq1Kbh4LdN4/3NRb1rW/szGRYEOVnJxpcJ1OhJcjQ/8xKjk16SN6Z1Ik661fdEVsTeRTo0+BAQlvVK1a9Xjlv66Ly6Pprxz+bq86'
    b'A/9KPnpmRFSd721sIojzseOsyQN5Yk1TjUG2sNGU3kgUu2v2IaGE3MCJNl28yZ7l7aF4S/E8hLLq3y1YV3EZmV5+/qYh7dtRGTyD'
    b'KZqsguVknkahHTtDSr5j/XpL4UV9EdtQc7fovOJQYrJo0RXnsCjzXAPR3LSgLZBmx++pg67fykepvcuDRwlmz3CfNxog5p4nabHo'
    b'UF0GMineMhb+MqZm8kIb9/iGEtu2oXXaGWkyWTKLuO0j/6OrkC/zSkoMW9FThDjHh4Vjk1Zhkl1NUsouj3vox3g018QCL3WT9gJO'
    b'MQ+s7I3olAwY+qaa2qYsTm2FPX2VsCPKc8vExQ9L54GjFb3M/WECt6LmMpiJdRC2LbJQ+xrXkb5s0/WSDRWZDEtMfw7OD2sZVUL6'
    b'WvFfv+etvm63HvdejpnqY+GBKDOcpp6P1lgBlR7zcn9UnffffBUKrX0a6sQjvZoG2MHG8TSyA0OOqn47QqXqc1k7MYFIEbSfELNB'
    b'NGJrO010g+o3gtvvBej3TLRlH5IJw2o/bYyeg4MJF2oi5bTpAHHVtE9meR0lEYajUEE3G+JOnKS4kh1EFwi4uc2MJ8Jgdqa1Z5U1'
    b'FIwkGREjmbMaJxcyEgbbHLoYEX56pRDYiiGubeioKm+gdwgf+hNcTHC2JiJB4neolpSLwdZ2UOqn83zzEm7KgjYaYwb67dal6h15'
    b'dbYdbohkBnYKmdVznvjCO942BSbPkMTGUDj3ncsCzwC7feGwOcNnSBqH5czTcJvXSctwtLYU5/dzspvpzNMWE5G0ZLE1Y1wr4xfK'
    b'Bc7kDCKCdgdXPIk1fesccTF8n4ztoVcHxDHjoBkHPeSYFs5MSKOTejqZzjtNrCAHBe/1n7YojhJq+tGQM68+hfaBw74LPViVvlJy'
    b'DuEEqJ7PRiozOWkH+Lc0Kii2YXG/pXtRolZLec6k1xuRZup+H88+IR64MuMPJ/E2knxPd6YzQe4rrExQ6wgY8yxR+Un3cu1gA1s7'
    b'sByQkhqSMK04sJRP/w7VJUdq0cf/l2B0VAiIqbaaxaczediafUw30dsXmhyuyyq13Hb06zCD6xPy0y/Ito2/ZnHxugOJkiMXrAbL'
    b'hM5ab5pP1t2PkVPGx1bShXoqqZxZvSFy8OSt/f6Eb0b+Nb9bZEnlrrK3HddRjt4BLNbPhCgVDQLklUbNn1Fomax2YT7pCaKECHSk'
    b'pRaWBqZcJSobUNR93+R/O+Xcy+T/GYAJtC3pvz/scPEwMGSg0IzfZ1UjDsM4Fs1gq1lrogkgT7sa6rWvXDXuV0qfRUIE9MO3zFx7'
    b'OLh0P9osxYHak96LxuhEyq20yBwPimcco8SHlVY4n1y1lykH1WBL6Wh52H7GD1057qAM6HEbK76bXgkbyUgIdgn9W9OyNhGyZKnP'
    b'GwXofIWS5O1ms+cfTfLv9yib1etWsaoanmHJMhJ7tEzb5oUPlAvKrYFbCNUk6P+hNVUdbbJcjCj1tEP0px+4Ohhzcxia1/5gFsFl'
    b'ye/WUxM6QQXkCGozwpT4CgYtCDSIITIG/xDqZgMyNg/BjhCKtu5G3+16qf/JO4WIs6ApFr079U6fbzIQso5x0RDeHhtLsFP/PhMb'
    b'sCfn/BJOSrzYquCZGoUnzx9Rsu2IQ/2Gh6XYPIfQY0dOyHeZr7cV08tteZXHG/IJ63SEbLRNRaKvL3ShSzo+Fy6izIWmcNTioihn'
    b'gC+KvubragHaz5JL3B91XmMsMLK3KaWcZEJ/87kCWILZgcRs1/W3zz/Ciy3GA0x8OQJMPA28tNL31UjE5EjFxPTkAPuWMgwBLR1p'
    b'dMzNjd+mplSOApXLO87+MZwZ03jHo9+wV31E3vQSUB/+9lxzL9s3Noo/bFzgXJunui8HIx44v5DBSQTawCYABrVEgXE+1UP/zs9E'
    b'W95/X+YxXGfipLWdJdE0YyZjrwsC5fkP+DzErNPOOrcnEcJttsbatHUbT+MIsYXPOzh/TPcXAS7lpVchms3insAo2lvD2WGtEiRJ'
    b'VfauOB97ziqQGbf9qiKbgD1GamaEpIyM2CnVi5cdhQeTA5cTtdS6EnAy35yB9TS0tz0WVF7uFVnKLgkObbFWI6vn1B4GGZXQKE4N'
    b'+3choP2BTfcp0/RrNSiUKFcR2QyibTU10ndvPWqaJk0CTkA0BCfEZWF66nJEo2im7EJWETJcqzqLqg/vZ5pmsMDHk/F4f9ChvZN1'
    b'FF8wVY9Lt1vsdpqJHvfhgnwJvTRqx5NsTtXdtWz5+3yWbLijhsdvUlmR+ijLueebYv78o7TwLgaaR0ZKDrFAGqeGFAGV1VJiNKvf'
    b'BZP0PJELK04BdA5lwu1Htuq6TvZ2ORafnIXCxw/+/Wz5S09afNlzqtncDw4S6mIJEpTglGC805++LOQmn39HmBDv0Z/m+dEHeYX3'
    b'rvEN7iV73jKtc52inUHUbAmeiufXURPs9RRosvAWGzRhbISucYGobVL6dAKJ2811SgZr5vCxH2qWuumMiJ70BpPKTahhQru4dL73'
    b'UdpHU6zdMFYv1Fn8vUgHCpyrsr5MiWZmPAXMykmw/eokoW/dYIcl4MK1mc8pcMVEweTBSK+dVfrDlEseeGCDXIwnKH5MqJkp4GWU'
    b'WBI1iJcixtasHFhR0yT8hqdogORtKLEcJa4h6xeWyCMHDGk9jcOM+54fp7zBgXXzNn+a+240dX0N7w1eeNA/LVpO4kOOqoNGE8Hr'
    b'Fjv96Un+oDaul7yO0v758vOoeOJn9SjVeF6PRvOmGQ74XSl4R8FFran48D/Ole9ytouq8xbLM4F1RZ2gBFaLwCGesxj/pDpC+8x+'
    b'WlTQPcG6CPkdOTJUM04JS3qFkgGs5JKngGAdOvyErifZdZVBxKeL8ji1zWVtpWFuwVb3v69eLMhjMriLch7zKLTo6fqgkEaBEipk'
    b'94mxIz3gBi2tBa81aQTsCIzFGYQ3EDl27msGr1Z5aS0I3o66SdGx2V8+U2SBvJ0tBUdqXHmLoPFbIRmGOl/bBjjNQsgjMNGPscrI'
    b'kBkl1VaUZSCK32hYkiZZe0nfkZHGMcFJBh/gjinA2JxqRTiQatOmuoDQhGS8GwEvZS0rsaeY+U77NdCDz7bhk5jcZ2dci+AYhcw6'
    b'GGEWQZpBFW15DcPlvNVbXOl2PAYXeePNoMCiRPiBA7FTm1v2CMmwI1t0te/vYoA1ps7wQh2pw0UOGx2psQDnIgC5dTFJceqZoyBH'
    b'siVC2N7qvLaJmaf8vl6gfkygBWkC/EAnjNAN+VeyryGT44dk+Z1VjEwkLOkcpKzkM/3bGsQVcemP05QIOMnxPHjzun4XUqWeXcsi'
    b'Eyv0+PpiYMwTwmUerZAH2EwEySMi32TgnGmGeUeB11ueqieciEy0qRSpLP1y9dIkBQRhYnzhjsQunLvmCpYGHRnpmiqMHhmVgj4o'
    b'/jsL5RDMzcvAVzNdlh2dXyetddYgNj39l/yr6SDDp1AGMkhiQQFZ2ewMEwV5jhISXDAI5MOj1VM4Oh0rpYbK4ZjhfMhfvYLMZPig'
    b'Rgk3jSsne0RN59mNhLPvCOF8zbGjDrezguZ4EqMsex3kLl47QROMXOXut+F9jCXfJIbRPOM6cVDoUMRF7fewKjNZMHsECk4WSY93'
    b'Bcc7h2kn1ets8PFZWiba5PEis57iMHXEEVj+E10kfVPuC73En4mwTCmiZUBCBUJ/KzjB+QAEcf6O0GL4DixQIC91Xv0+Pg2BIhRP'
    b'UjzFC87lOW2OvZBSIfvMwdD+y3GPKuVTBqx1Hqp7dyQFuIYE2UVedFwl1wE5WzYP4JXV+XxjQXFbHjKrE5PWbFaxb0/PJ8GUKjri'
    b'hlpMiSk/ebSOQjbsT1T10QEPYl8/39nns1ZgBuieEuxXNDqnWsem+qSaB08npjcjkMtNt2Un1U+X/52sDnAM7AJ8bo9q8x/WqR79'
    b'FVUjg5dtunnT52os3Yev7qdFEKeMrsnzFH8JvDAddFAzpsDkvhMWs5DNriHBi4k0tKRQo0EFXYaukmYe5BFNIyCzARQbqB4kTxOr'
    b'yb7fobIdiHrBckcQ3cEUq5t+uwhvMUD5wVlVn8XsmcV6nIN3AMy9jNWaJQ+5Yl8aUx5WDB+f79SzOM83YAU+3kr0UPWZyT/RdRSc'
    b'Od7V0PaA1P4OZqAm7/PfraVYQ3OYqGUyh7WLvSmvmWSDY3dIXiIt+D6vdmffIxVw9zuX3nx7GFCoZ0iu1Tvatsw2yV3YxrO27kHk'
    b'pT1kgoRcYfehBiPgp+GGSbxTabGbMEjAHRI3Ev3lmmvZMDE+rEq2ncuaptQqafi5WEb9cby+++77LraKUzIeUzGpQIV+ZAFOgY4+'
    b'8kQB2cvJ71dBRArDizJVyMC13oOkfE2vlF8XHsePGq/a2TVHsEeCfKbtyC/D/mGjLNrCcCu/g8ME+uKpu9CGTBJMecMscyebNypE'
    b'oathGU97LGM/uh7Twb+Kshvi5U8M1M60EgRaVGzuEwJPptuoabvfSmN9JUg+70XypVVXNtGFn0FYU1FlJclslzo0CJQQ0qfJpcLh'
    b'/g5Mpw85dyINOTsRhknfpU264GIh2Wwnu+8CP5bHcag1XPDCCZ7+hYXworrKmdNnnaO/PXI+UMvC7RBXUdnrpQ4/Gj/xGV9ZI/7g'
    b'oOorEl2vWtVyUwJ/WO9s6XOYCQzxn71ZWCpWgqn7LsaGEELVstOdVo+cXye8sXnbI3W+sWVp1nO+4KtnKfN5lks83yWLePfFnLwG'
    b'wemzwNcVw8PyGKza/Jfp5jI2jZi6o09j51HuIlGCMB/CGkAFBOPl2ait8mSbcBgOg2EloYt5MOnN/hkXdHvtKqj5ZjVauDsuPeeo'
    b'omO2AxynOXC/iSMll+Hv0y70857SO821FqcSmCRdE31Qju3gcSHuZ++Pu86+0tm6DGs4KkLsmTfp6tdgvwh6bAx6SOEW2pqt05Mm'
    b's8e1kiA1+s87tUrB0iPDftjH4sXu4KFWqo+qAx8i89059XJUDeqDzpVqVkS89Zt0tCrDc4+Y7+6aEvSONftDPwOuG7oJVVSaa0IT'
    b'kqw1M+NPhb0G/lz/RwdF5+Na8vA6lGVL6cn74obfWD2a+KEW8WOa0YAcFYJoueuwxN+DMIfH9JJxpunQolP8ngMreB+I7ZcqNVVy'
    b'Wj4AeTHviXDHBwyCc5sv8xHZZj15S8w7QHRo/Rw6FVcLi6StgEo+xy1TTUwJu1ZHfunyt/D/93ucIdDkm/UJ/Jvn41KiAFWIB56I'
    b'4tlyy7NWoBwHhUJ/TGMZm4gxSZlmmHnxfkRUgVcsTkNIGhrtm7hYKx899d3JdiSB89Jt3FN7P8RYXmznIlWYvuVBawjwISx/xchM'
    b'lQRLeKTDnzBuYYxrO2WKvoGjR9UiXfTYB/hl5lv2rWQ8P5RVPyR+fmXSbx378rPkvWKxuUygCJZOfFyqNu6M1IAh4cdHEtUJBhqx'
    b'Xlcz4M62bllgU81+j7jxoLMhvf7TJJL8sEQiTyoiBZzo0uN0cXXph7hSBUSDtOQZkoaQkTLUWfKLLoYORo/YLQ34lvKC/mLIoL22'
    b'yJ0b/hC8vpjVfCRuP7yJl22wzfYKmrbEcqVemz2V+jupg4zhf7alH+iBjGmt2YntpuhqIScXX2hPPWpNiV2n3TGRBEhuPoaxUHKO'
    b'Im0SmUlWpN8NOHR4N0cyxYy042MQPOuHVX/z9nWIWnCESxOueDeWtLUezwkJsc8s1+4WALU3hhyg7xDtKALsvwO84KzOHFEVwobK'
    b'WI45fpDt6G2R8Qp3M4HoymuqZj+LWrtKMrUI+iZQ2T1Uc1Of3FTHjhOM/wrZFujHxVDDB3T1On5RaXiBIg/7ePtX/IG+XNn4P43S'
    b'qbCxN6EUOvuLl+8b7cb6U4rS2sNzTKk7OxAzPKq9VnHFhhPVGehGVkoRvboLA/ZzQKTUx1rQp2tk3Ob4YQOC9W5JQffjP5musx45'
    b'0tGfUB+KwiA5hwpPqy6ae4sp5DUAQM1PngucNmsTY8JfIXJhoU+iae272x9h853inK11t+cTVWKZ9kpQ9FNDSBmCICM5Xi8b/Lsr'
    b't2l9QXupXjX253oLAynfsh5rHCa9uFcxqJWg+XRtMrgBaedFfS4DszQYao5gNGZa3DiljcdnI80lQx32+usmpi02PE9b6Bm8qiVA'
    b'7sA/rQvl6B8hy6VOwsigJlelj/XuF4px1XobXvNrlzGx4eD+gtG9PVngIobV/K/BMrbjwJCHxz5B0fftX4Io/tO2mrms02q77zmL'
    b'TM5jMBZx+So36NdmLE2cl5lN2pOLOFoY4bZHL8jSS5lkEvDLEZ94T+vU6883fLm5zStuiG8fxKmq6vtj4/mgCUtCQh7L7/dR8SeR'
    b'Tu/f5ufPA9ibL3pe0GQmYSxUqETMa8F6TBjvtBrEzBLPsT4TGN7yP2W3b3jN82CkWQTJDm8Rv5UlIPS+HPvNYCCD9/x+n8TqQ3ui'
    b'IBE2Ks2N91yI0qAFtCEEsHs+32+a1l3I+JZBN1d0EBTEsVD6wb5Qb+qzft3Ji0P0MFqpdYX6JWkU2lMNdYNvqAPPG8OAZDyPvrmr'
    b'SdQIMkdGOgp/5FB40mCFxpHd1NAv037Vjr7SFxtnPQlyRXmTIRG/YGjLYJX8caiiWPHXRNi/48qK24wQhhqdddPU1ZbDaeBsOxdd'
    b'rXvLL/go7j0JSBxtsGCazJALLzVVFqj75fJWpQkxHntZujNDp3bciZNY0DXz6inmi8QGDAwEqpGruLw9ZsJCMHQF3ebLaIZU5VOl'
    b'Bj6gEPrS0zf5TnscSmSBCFM1Kgcz+CvB2ZhGBgf/ET5gLqOfLJgV4dR+ZIRleMrFkBC8UXFmwoAKmgl5eGKcGf53eWR+MKKHjQFL'
    b'wsD1JJsNY5HBSLDJpGp/B2Mj+AN/puKtIgl+wE4sYAKh5+QdOdcyquxOOMk3mzVzvNlEvfdknFu2TFEsqSlqoqbdln2tt0qW7P4H'
    b'/MA6bGa4jyC+88pi61qpgCTRVn+DvDjWpIb3o9YQi6UaNDQXfp/4LWlOxtNX3Q2CEuN6klIRQ+MWnI+kwalHubkZ78reQzE8Nru/'
    b'GibBz1H8OAOrMpUGO09FyTBGXYVZgi8iZGx/TBSjwjD1jf0ZOpyeauaoPfs/pwp98MfpdBZY4skK54Q0S48DaSmv3gjcQeLwUuyc'
    b'Q4NrQZXL+k+NU365nIVKTPfvKsqs82rW7zdOI19Za9eiPxyWzA5Uj23S0pUIn475pOXIgPN5EWt5NlLnWWuINI8CGhr2E8p7JDzq'
    b'fWv7KiVCT9RKAmH7g0H1WTFeIt9/QIUbmLtoi4N4VVvuBwrSAdKeWs0h0x3xXjLVYs2qH4y0wHuK5ZonC359m9c6CZ6O/zeNPA5k'
    b'Z4ZpdO/SuZ+JKzlnRQW1IRCH+wh5jc8lAjzGAit4kso7EXaBKEL/NGli2kneyqChQz9BaWoXq70TrL/dV5W68tx2lWoIj39vag/i'
    b'23kL6t6O692hmqRAqw6MGUa29hZPgpPadylQcgRg4APgkg/a0bQc/lyPDh/VtWWePrzqBj/HvK9daZu+rF7xEQSeLojm4u74vn3b'
    b'c+RQOog9WxYt28jH0Qgc/05J22py/Hwg5V2z0vlKLxpwv+G9lUb5NPPr65pDbMuoR5GPYzZfU40tH4vkLSt2fbI0EtLl1edcB3Rr'
    b'JkOeKa9GBybMSXwpYPvKpPZPD+MHa7jooK39vwaXW0GvW6IEXK+n86JvS7lbb1Nvp1LT86KvfOKmelcOvQc/Iyhc1u5S39/eV28e'
    b'Bc+dOLq47prs50qm6GgrHnG0InyOP89EugRdZ5bPbU6piQ0Xh0u1qqgJy2IB7iL5//5dVANu0FGAahJtPApr+R/G5GfADz/KWBR6'
    b'xMmnvhvRVY8GOLIxwA1wSyrDbVx2BGM3HTgGP9EHjUfDgG8Igi8J2OcHEnJL3dnWEQf40F6Rhb1317bevFAM/LU99AYyvj9DGC+X'
    b'dQ8iFohEnWMLj5HEfO/0+OGmvA3S2sTwKFjkcewTsrU19/Sn0I/5LQVwq0Pzv8NjKCr6/lZ9qHVnzq7Gp4UWn+o4cByjDws6vn/j'
    b'tvugz5pLj3D4n6H0F6FmVBActx+32+WMF9llmBLCkCP1esmXoafvtcGvx8l3XWpvrNRHIavnv4p/gmUtCFxQQTUVP66cHhZbugeB'
    b'3ecCjL+lPc6yIoehZzZYaJY42twUrxYInD9/5K1wQkZUEDQlOR3SHIeA0TWuoDUVLYgiBvGGQ31JXw6Z+G5Zzmv4umAxcdMDhr4c'
    b'JGl/dEQ7COgn7oN3TuN+tRlvwunNt5TsFNyzNYhMtmwGdk59ZChKmVGYAkyQC9LwRftBgaAZkHiNlZ1/Ccc0f4KGlIXyc2XOopeE'
    b'yzSWSZIa3u1ARh8RKiw4GRyt4sah2AzUS3mackI8jGpAmEn/YKIocUkIe3ANTqBd72+F466dOdnsYrayOGs6aDdWzxsuSnmJrHbF'
    b'Sf7wtjXxve5wmbzvosOzDo7MKjrEa9wo0MWn1k5FL80Cfz7yURCAxhpaHWtHvqA/N9y7qp4CG9Pzzq8KaeE26+jJ//o19tftEa1m'
    b'CtaIxnAOWvS4VxmaSVqtONNzq2pyrwQ7Nyj760KayH8GPXFwEryUNCh3OR+jG61DInu1hTvBVsv2KkdGTOhUM7YuSYFI1DZjoFSG'
    b'/CORUgzI6YtpRTxgxQ9PhkE+Ut5+QHpACQ0tJbnmBpa4iiyQle1Ji4ZwTM4viW/PLvuSTy/kU8gvSou0mcRWrCE+jcQz9Y3msz/p'
    b'/9sXsw7dArkxVAWFAb2adI3CnPhCVoAxyBI7BDlKeXSW487uZ8iD1rvpZbkMJWUS5GeROEgABWTPiKeZdjI/gYs6S4/1Xl/T8Kjy'
    b'JdvXoLPXAd0y9f87kWmauRRUluyc9zcx+3E7OPcY7NzijeO0u5NWcbzslqu6Mb5HF208gNyPOJE9fMCwkGHvOvMuDXkYzVxOkbv5'
    b'bJxhRTGVUnWlVONH2UCJH3kFidvlEg1mW+L6CrGYFb9WBEFf05Y2ZCJMWo/vtiNZuC7kysxfKfNRZ5FSZPE9rsOXHtpcvA78Pkfy'
    b'TerJYcrmJHuThXs2IYy+3JTvtaqyHP7/8ITrtMP8i6OExN9GM+AIuSlrMBZ4eoMbmGCCkfB9o0AFIcSKHTKn/VD3WyG55iVnRwU5'
    b'fPjXwwwAHq5zRSPcDn6v3xylJArSceHmAkP99UBfP7zOyn/zD3Rx7dORbo+CsH827locDWVSCrwU/OhHR9vpxTQPWLI8ilh39KG9'
    b'FyAMOA1JZmbds0yCReawR7mEoKH71yorxcPVBICYvESscMM3arv5c+s++ICND35dFn5kBsqc6FeHEwa8zuJdjQjEfozXbl2hGNX+'
    b'N43umkwT9aiyFiqE+eToUroFhxmVveoGb4Q4DRblDSqDnSaDhP+WiFsDJswHg/2Bssltd2gq2h0iW0W2wxU2bsLqq8XJDOL4Ia0z'
    b'TjzEpELmInQzAhtcQ20MC8/I5manz7VgLHaAgCKK9FrzC08XtUyIWZJDIePo+sUh8j+zr8Wo+hxlEN2q9eoG4inWq8far69jLyDJ'
    b'0Adk4Cblm1UrhiUNIQC3KlKg8KZ6Z280n/qPIhn5lyYCQI4C4wulRz5ChwRf2bhG8iMX2f3TvxWotEPVOFkP87BhD3SzGcz/UPi3'
    b'ViE1ZQCF6GV1LPqAqrfiz9+Xrsi/gHxbAY2zwHHrG2rKM2ZrKbHOE00yyOUUwqiF6cWoCpIt48GuxlPyLz52qP8sAqL6yPqwO1QC'
    b'O6meA+LfF7Idb4OLD+zVp9asKsZ3K2DR4d4GDuub43+omFUx4DtGMxHyW3yyLEVPBqhorN+4y32aKRTBljxHCpOQ5T0o4zHwwgfs'
    b'InJY4QOEQ+IeIFEUAYYv7vBB/VMgFYKdlq/Y/J8sfld1zmp26n2tT9FOjqGDrp8sXZXwzVHEiyH0b9Z2E4qpn8oYUKFfCvsviCMs'
    b'lEwSL2HKLrWCFk4RES7r1DafiOc/kXlH92m24TpDPAnOkfYsWYeVry89F+ZWr2djxOuIErBWtzW/5gtlttprty/Ik+UHTLWfWWaH'
    b'Wd59//8tCoPTz4cG3+e4UorCEIhF3BF33nsCWA1VbYm86vxxpdnz1rIZpEqf7sYfa1vURfMxcxpSEhLyHugxesEpjlSjkEkWul79'
    b'/s9sSwkchymg3uZyREi+G6UzNTjaLvqlRm6E9yPEzE33ODri0BN3LicRH6DNZGqLvmPGB9zvK9DU+akHNCD5XwXKkC7HnLleDOg9'
    b'I5pC9Dqgezx3FfesvRI7ATSgOxEFAd88Wso4j7U0WE+pxxo/afrLy5xpNw4EPLLzlG1KMFliSdqeXGZwFv2G9vz/H7cr4Fdv4/sK'
    b'aLujM1DHVd3VdqucCYgQ2/t5XumAFrItIXZQoiKnF7DyUQEJ88jRSDcpa/a4vBLACz5mbRoeBDI7LfGIiNKwgvJfhUj4r+J+Ws8X'
    b'Rh1Rgmiy+mr2iQmNcEbhyrWPSvW//dBwVVqyQ5Kbg7LOK6WniQjXpEu14xCexPeXevDgKgzNk4O2AOBnWXrnGdDI0/3XOSRtoGdg'
    b'BwQJmWqTBCz8/O1POW7bTJr0paBKHfExbJlqXoTiQlwRg37/qc5Hq1TAVzbiO78vV1B7k25/dMmjK8OwMPrsvLdR7IFW4GsKxvjQ'
    b'opMZfiSkPBNyWxkgXH3rd3O4iGkxBr3+vPBNZmDP8OAqDKuU75Raqix6ti1N8qW0usFM9JzUsB239m9lObOyCsTcpUtWMsyKs2tP'
    b'hMGJ/5VW9ffLDk2BDAdsL3CNJW2dwYBRJrholz0fLrlDN0KeEp1D4FnlAKbVuOT1zXXkwBcSPbrOJh6yT+v/RoZVP3uCrxGXbCMn'
    b'VMmVzNKg/V/NQfuwHQBld1+5Q+nTX29PJxdX3OmbZPq7q3mso/Hz0RCOv3yZ+0psRNVwxmiCUuBQNU9KRTqYpRxJd7Hw6XPrdcKM'
    b'yBgM8P/qDITiRrok5EXR8f3s9U3xIMBHIobvTzAqfG+pgWT6su41aaSQp/4fOoPHtNFOnSrp3M3HffSZ63XX7L48vP/rP6hLgGR0'
    b'80VaUHCh4QHcnu8fsut6Z9/k0hNaT+m9dhe7YvCDb6n5bwjKdRlS8i4amYc7YmBiTSjTkdT/+L7BTpZ0yA4hmbixgyfEu49Z0ovq'
    b'LZALSDxTCajYql1DLKik5/YtW/LUdBmmkhdL96IkZdFOOzrRk9snSmEHh/hl3JahIoGkTf1v3zOfZmNyVV/ngrkAr4W13au/y9yl'
    b'P+ZA8keRzQ+tw8aXA9QFRaejvlB8Pn4vtbunMyQn9keDSJPcPjfNCdYM3Sk48a7Lw+yMzM97Ezx5+DPsEptC0dB1vHppCXpo+iiW'
    b'lPFuwPQBvJzrRwE9wZFxsFM/QjrOn38G30XWsm49DvqbvKqGY4chDL30/VgECxr+p6+wIP88XphnUOZ6jn++OX1oefDfD5+4V/Zn'
    b'wFFHESS/63yl9nu7sJGx0/MP8RZ0Vim+luqOY1SZw8g9QrMeoNpN4UHKyhZw/kZjrhHX2pH+rmCy3UymyII2W4WgARguz/Tq2BQ1'
    b'HjN7cDpqhNfcCnQ3B7d5nMSUlDg/bzynvE8W+Ke8E3BHs7GkGyr/51/cQuVMXjdShelVuzVW4PNOfsfBwKDlgOdvnXpVIW+1gOUZ'
    b'TImX2NxZ64f1TpOvOupEiWp7vzm013lMJcP0r8WYOLp8FXC5qO2/zwFVCxYpaTFo+I0G5baZ73teBlkobRAtiqJxAHA1C/WdBOO/'
    b'Abns0HWGcKLZ+Nc49xBh7gsMCSgSM1nBvCOG4VAzxBqHxH/JRGzDDUe9sN6dhHFEOr4SlA8FZV+kWvNruqjXxd0GJKDMl8oWEh5X'
    b'bHnm759r37ywATEfncdkVoSMB2i2B+zgFPwO/p5qZWGljkazvtJn2jEza1zE6Wr++27b7zKjhpTtjtd607YfngsnueVZY1Ovy95z'
    b'n1GLAvOLgYTv8mIAQ6jTs4S+WJPZ6krRByviP5L9x3QECJLmG48ShNDDQQt3Bc2tNOyfsnbgs4vnQaT37Sc4k4JrI9EG2uOOFCmq'
    b'0G/ojAXEb9eL2y83Dej6ylF2bfbpShqjP7BAt/hYUkBMqH4wpubuSzk0EiwqFloyR2fqhU9/qWDf0GTjRUvkAHluBQKeWQC2IycL'
    b'7dNarL8fOQFraD68jEKEuFTb5xUajAPv4dNeG/SPLib+T9LyCEl7pZRERg6N8xIA3u9QwUj3q7L89PlduhomNOqPvvlro67FGpOc'
    b'abpjKyxxhiGggplQQ6/BXN0655bY06ysqe5L5ZM34xSzURSix0ybLD6gEYFDAx9ARimy4ohe4OikB1Xr+72RubHffzTVhumwSFAl'
    b'ejIEpc7pWapBEhT3pIUY4J0/ur0R6b6A7ry4R1RAOshg0ctB3B+t82Foi/8dNGAH6AdUQ4NromvbJ9kZTOESFusV6uybHufNc8/Z'
    b'SWbJmVrJbvuTAWQVhheEWXl3qz3Q+WJ6Z/sz2AFBNx9xvuq/4RfRJxM0oHpzxe6paJg3q9/ri6Js/LLo1s+8L6yyf4rx4mpq0IlC'
    b'3TvqIKcrCFcRU7zsRh9L0BCSxvOfnHsAc4n1GXHcbP3KNdxclGS37ufizx2+uzlrjiXoEz+BHdN5N/jSCBhx29EglWQgO1de2ANz'
    b'RCke3qFN+yqVmnYSwZYruZVHCVvlB2P0/zuR4QO2tgNfqgi7XVmng389DaM+4sDBZ9fN6hUoD5PdCZNB2mqyW6+K8lGDFE4GVzzP'
    b'wSlqkDpJtXTtxMINybVhGACM6RXUh8kTMn7Yl+N/Bp8ZmIE07n6u3ahCLY4mAlWsBHwKkKRIfNd50qx3tCyF2684tbd7IXdo4yrs'
    b'lgbW1pUfZAU/dEJKzPdjc4xUWI3+LYak/w8rVBCiK8dvZKbBNFra9RQb6LymDjdMQLBOXLOESTIqm/2DQdhenuotonbIEn4F0ryn'
    b'Cv4F5WiMePHsfPRVfrnQ2MQRH1vJLqFD2f+VEH1dvwEh3O6Cbx3CWfSb8aitG/w9zOdE/oh5hQIB9bkMRQ/bLxRFePygfU1HWy7M'
    b'vJayYEJ+RpmEz0UOqXmTxJU34X+/DR5ED2rpq9sxks+Mst3OVljToG3N0UKcKxWuhaRBa+MecxodtoUOscDw7YVkpKalyPOdPC15'
    b'xZjxaP0fULCdbXeOBbgAhL5XM8VklYW5kuH1Ga7Oss6hChqPSzwbEyARC2rgZimT5N7Zp/GuOBbYHuuvoctvejb92MwVnj2T3SEh'
    b'D6uVwcayVhWhhxTvx3lsLL6ekefOBZQyT4dDsSTh5Z8ifciFdV2OidGa3wkGDfmJZ8e4pOi/40qiLLKQReV7Wv2554GDg6PAilOx'
    b'N66NBqh3g/RcoDUxe8oLqGebmWtwRxaP2VN2xMt39ZvgHdGcAO0YyhIe0/b+/vrRvCyAv/8UTQ27PWd+6Ma3fOflob+5xVN9uvuE'
    b'YlEkivMqcdOITJ2zP/UCSs6/i1fsncDlghdxLwWPQTHzRC8OzToLaAeQpfWapfVqINhwt68+J+3fzsqFxHWXePFMHNSX18YBHJSX'
    b'VhBImGtXf/cJ3PXbYclXz7xn50yKV7YyoxC14y8u5jvNLWE0D/wcGTmAJRfJ4zEKmVq3N8HDOZ/FsqT79bsDEhMEhJ/oR51ZMQAS'
    b'ILfPJGtlAYmf3n+oNkdSPCFhMt7+q28A5r27HCKUxzCmWixKYLrmXhXa5FvP/6pX0baiSuRITYD67dqj46ERAPDXBk3jy3UsrfgB'
    b'H2IBqLoTPbm73duat2J8Y0eTFxVNn9TtsyJHz3LhtZYUFEcsEkFBNHRbOIObxN1DVau0AIzIkIeTxi8EuPp6E5gg31ysagbvPIdn'
    b'pdfGuOjy929qadmjzxGN2sDRZFs2wl83v/waSYTYDHMmWkHTF4ejaumpWikQhJg218eIOM1S9FSKaK8DOqFFhVYrKyVsQs6yrtLq'
    b'J47lXabXzDjxfn+/4KmnQCty8Ur+TyZ++sM1/a5XoGkJBlTzAyfC2SUY7XYlvuR58s83GaraYaM7n/wGV6E/F9gS2iQBiR2fsQSI'
    b'iHZRBMSbfYHn+/XDbdd0TLdo73DFjTOfQ80nDQof0qja/jMU5GcjbmXcLz5rdU3XbTNXZMX6zAHEsGtXx8PRUyjajTj78jjrJdX6'
    b'+5LA4EeEy96NHVgnl9Qf/Xkg7Swu3oIw3SJtwIX1V7y3wpwf/1Rxy2uwSp8QKuLSSVlhaocVdqn2NsLnr5WprXjLnWT3MUwirjZc'
    b'3qNzhIY4OYewHPbtkCNaVSWdS3j5bo6zGEwGD4hypucZqTzqHEo3CTxChz3zG9i8izd8tDB4jloj+lDIDFUSmQI5YGRljeSQf1Ik'
    b'lk/zagUtqVGw0FhK5fH2DGazxzTNCqC9UBRx3PxKU3+0dDfBInti5cbMJcbwwEIjr2+rjYTj2/R8kl79nW1dSHPdIMe3wQ65rK/b'
    b'Qe1Fld+lJZV8eI/+iit7xU5riW0WLiqCKbhwybO8PoCpJMvZ+aC1n+MVFYBk0ijjhvDpHN8LmoGt06+Bu/MBwBWqionZ3rvXbWbx'
    b'j0dkAT2iyHIxLLW/YgLkYOkPx0Vih9bhC91J+hrXii3QsClMwsb1CeYOs92J4DD+ghufYvDH19ct2/3eb2X+vBfWo9cRzdGK2gKK'
    b'e7Z0Xiv8XwSdYdsB5nWu938LADGy7TXysuFqmz+DoJHghDi/BFFb5ILTGuo5cGNDA2QzhkxX+CgtT/JV2O8aGRwRCk6pm6LGBET7'
    b'RaLUAHM4DjXHBgyOjM+Kq/3JOp4Y6O3LhkZGBHH1sXbpqp4Ro+aWemOoDbSBU2wMYWMHELcRga9UfWqfhoxIpUlaP79zcQ7hbGVv'
    b'mvkR2zu+W9rNXIT6P0mGr64N0HNoifOnqd5PHjHZGyf9TqVwgw1iAMIKI9arfcEvN3Mxu0SaE7JlIb1LacbO7o+i5r2aqTdhqwOD'
    b'9UNWWXmhwedVkyzg2GWc+W43v/8npyNY3ErOTHS4dI59t3OV3WG+pC6GGbPPM7roztJNsD7jaZ/qCSq3UeWpJzlN7Z0xxppeMLbZ'
    b'5/EE68maO47YunXrt7dt2/aM6Y/efPM/dDVMJby59T98mXLvvvvuj0Q/Mf1A9M+dpW9QR+m+HnZyJfAMKvMvVMcPRW/4+C9//OMf'
    b'/46zTCyk4b9dmrqc4d9AmxYRg/KiPSvhqz3qjCvFmkxQmWJ3/tR5z8kMYFmN8Y0cRoXy6cqQgFhZUoV2zhAOhvKwXdgVT3tudPLE'
    b'4c0337xNTAMz/90777zz+TvvbCHGwEdirEq+IDCu8v+Ssuw2vWnTpiB+b9sWgU1+WrWuMhA6KruZOqib+Af6/wvu11k6Qnn/QHRS'
    b'FPeSiP+iX4n+pbNOHDy0huG7brPP0JuhNG29ZK/bVFVDRxD1M/wfBtgFnKFAMoTc0MNXXmOOVNOLwCPsOnWo7NZ2L0F5COQZKphn'
    b'PeoJlzViEON+U4xyoMSAiYl+XYWppXU8obx/R5lp4fIOZf9OdBNBAyEs9F+MXV0j0bUfVpmT3JPrTPdVSUAo3x+8u23r33Lt6fuI'
    b'Ov6Bevjvuvg/kUJC7XWLmf09J3WFh/E7zFv7q2gByoejVcRuQUiIRwgyU/+6i6oQg2ONjSg1vqHKUXJV9hnKWThomDHzBahuNv6N'
    b'l2S1i7EZOwHxm8UtEzPUgDlEf5OYG+aBLCi6ahDf37XrDuX7hQVAonc8VIHB9yShAVMq/U9dtC1cJ4FdrrW5r64CwhrRwSQc9BtB'
    b'wNDin4v+nega9VpI/ApNxUUnBmqn+2i/dIhOqgzxxuPikUpb4+k6m6zNY3eoFGR62Ijt9tyro85U3ohDAoX1GThDzVw8Mm1zwGfi'
    b'giXvdeaLGX7oN0Ljosdzc6Y+1Qkxxg9gEpjOjPc/RDdFlQWEhUAMS8xsf1VmXg8RzlCfz/+skxbBOeXZle7J9xHaiCj97yogdF/Y'
    b'HP4B4eAy7/hUQP9/SPq04HqnkuAaN6id7qYdizcqzcIpP/aIXr0msT3ExIGOUCX3g6EDCaebKU+pHK7i6WUhoIdq1ByURog7rL3J'
    b'aHlU12gYTigN4bFJNBEahJgE7eF/uPdnPL5CdLLEVF0FhPL8KxF5U5nNPlVAabsQDj3U+cPSEOCvRH8s+lXpvroKCOX5EeVhfv3+'
    b'B4ZBPhVAw1G6BFtxnZ/61MRA7Xel2zK+P133llGeDaJzKtfDkL1h5gK36jnXHhLQIvaUb07Uc8+O/UHlcJi6bK2BmBGvdYoLofNo'
    b'E+wd0HXLsVGHGAOhcFBM+03/95i/mpFS55cpH3kT8/57nyqgtBAQiVlVpussBPWIdr+5/T/+L5B+/01VAeHhxc+mr1k8RzxfgjWb'
    b'0yUBcXoShhlibnwcWJG5xJrvSQ+TmYVrKySc97Q15Ert2tp4eaiP7WFWQzZ2hKQVMxosJU1aRE9BKVz+MELG5feJOkpahjLKcw6X'
    b'Vb2Q4a5SmyUkZhPzfVGM0pOAUJ5mDeIXPhUwc5+erjMExP9s7s1boSwAVOZ/FfUgIGKY8ksY3/nP/OQnP/knPh1wnl+UnvVvuj3r'
    b'qEPtEmPhebtGx1IEtVF8edIUJiEVpQW3tLutdWdLnq6bSFGH8u0130QHzQponx4d6MYKvwiPg1b7VFdQ1r7pqGBoH21dqpGwjOW4'
    b'jl/2YV1veGvc5wBm5p4ERFlV1zHRj7Zv3/57kH5vTulJQKjOP3LxSlCZngQE/g3K81FJQJz84ebdv+3TAQuIo9PPGvf1a57Fp8cO'
    b'1gCOWgtu2CnOQiJFkIKI2bqSDlKEwZ+hxae26a1ysY5wR8lU6C0LiSOVhvizDd0YtoOLFg4QEXorWV9hcOXfpJfVcVGW8mCIOWr1'
    b'i5eyfhJD0/UjIIDy7ZqeLQhGS/QRRD0pfbYEhAXTR+RNAoJn8+lAKwEh+gOfHjcw3N7i9nlBDDsj4pOY/ytq51t1/jqCwsKAvWE+'
    b'pRydrM7v6mHF5nHKmO8+VtnR3SbBe2Bwo5/6Qbf61MBQnRgmk30C9avZfRStYyIWcw0gIGDgg6IYz0MIDG/ock10dNrRKer8u157'
    b'apXpbYgxbV/4Vek5ZtgXGgWE8mzb+rd61gY7xZgA4bDajHqTnt3pAaX/i7Lqj9agfHSK2AuIxYrNjZXLK6tqAOT19dKKzb427Zk1'
    b'6CaL3YN949f1InqOwlsGElf1sMtQkrYYJQtmoX79Z0aDmBIQalrfIcJHAf0KCADDKi/elAwpfipiQ5fwh9DxByXm/mWvLs4q048N'
    b'4jSCys/xK7QKnw6oHuwtYYMgn373fF8jAgTEexpi0EbxQ1iTbAxoEvofDkzNgkP57/Sw5C5+O7krJBxY2Bgau3nto1Yay8hBN0pP'
    b'H+vQPSY61u+YSC+B3bdOeMxGDMvVqUH6BRGe6yZaBcKDj5OMQPoQj0UlY4hBBEQzygwMIybN4sfbtv2lkytD5XsSEEB5Dpae41qz'
    b'1lKu0wLiKA5aPj0WmA5lEMZCVP5NMKx7dDo2hsVHkk2i3/BxTUAYJZvfp+az4QSjrRt+Ufvd24dHl6iSwSXBEpVwWdf9YtlIpPCF'
    b'0G8Cylz0OdbQs6fGMgkFgs2ccDqu2WPpJ1GngEhQ+ZgGdX1Qz5ZulelHQLzhvLr2TEcoaztxzgLiRz41FqDXVztj1m0/GjRptEXR'
    b'FdsiYuGUjmfp1KJQCUp7Xue6+kaUgRaiMtgtUid8Jl17LKAXEgurSuoPoelmrGBrB+UlVHea8tzOMMOn0su/7pd/kiGGTwX0ogjU'
    b'ed5lx9LTsl8B4VmDP6aX5jfjfcopzS7NRS99hmu4WGWoXD8CgkVacW2XOZOexUbM0Gr8nLhhj42BEs1YbWyH2yJhC4o2Toem/6fR'
    b'at3Tb/GpAkpbBn/QqVVlcPJRr4hydMAY68fPD0g3T3wHXkwYLHU8UDVohfLiasoGOg07W6tOvDaveRiBltIyxp7ObUeLUPmxDDDT'
    b'r4BQnj8yk+EOfUZ0WvRremfqsnDAQaqSO3wzVLZnAQGUb3OaXfHz4C2KfeSX/C9pDw1u2CMOAr5stKbMPpozIj0pnT0197n90+Ov'
    b'T8NttU12205axpaq9gfatOtL06GVF4CNFHTjd4liCkbH8I3QS1zp0z1DdSA0Tlk4HGAY4lMzoOsc9Iuv7IsxSrCA+CWzD3a/vlZR'
    b'QCxLZZopGHrb1r9VXf/K2XuGe/xfU59nRk5WERC6NobIXaKW92ahEd6aLjLySDN2aAg67nXyDMQQZDrvp867D61Xx+MeChNAppLX'
    b'o9r1k8obHpM6QhfFX5VcCUYSfqBYp5GGGlL9+7K06qW+4hdMPMy2sxS+JqrXDV2rCLbRr6F0LmDrPwFV6GWhd6pY9iUgWC7O7MVR'
    b'0S9NaBJMff6gipDpBE9bptkR6Ac+VQnKz1qOgxZU13w8iF1ijAyTGAhXlZg0LVLsqK2qXWJruOyO66o7zrNVGVz5GFqcSh0upGs2'
    b'aNhjCT3IBtsD0lCD5dr9hKfba+1hnZNmQB+BmY2zlsw7nZx81XH/nojVn1WAkEnkpJEBGgXChqOTxgbu/ZOfzxt0XPr/sTuvHV3W'
    b'DjGjkTQH4qc87lNdUQoEk4YW+1q5ao8d9CB36UVghOGhkht2z1v7q8xhS9+WTI5monNpCIIRJ3pLp5+xX/z+yJyR0SfUhrAr7Bdt'
    b'dxJpZcP5bgmLtsNfnWeozKxb5Zk9ax/hTi3iGpVWhY4N9IBYdGMxlwVEzw5UqmOrJS9M3uAxqTQ+0EULgQ8RCk7H/fssEtfX7WnD'
    b'4YyMlohQBTPCFDDzdpU2qrZ6sJ0BvVeoThZ+IRBov6O7GGtQ6MGSG+onVpXo5buuVktQGYYJV0WU3YNUlZBZzsegXktvokzFVJOO'
    b'LAU/VRIOl5LgyMgYBtQWmWVLQY6OSmseyICoOhbRvs0vySGqGDpPFOxAdcBDjU983FN16hN4vBf7FVIeoWCt4bpe5EalJUcV1MDj'
    b'Hm6kBWSHy1Jf+bFXvDhOxsuM2QW2MrWTJ9XucEyqNNOgvExfpi36Tz/66KN9ryvRtd8wnyThcLouzWQkYaY864ftyx6hD8CyWAJx'
    b'sJRWTP/Q+rJmwAvkXBqOiHaiRehYTHnqd2gXItJfdHJGRgG1CzoZ2ldaYcmiqkrOfsq3lPxug0SGqmyMTFA5AjWXZwCvqe0/6tOT'
    b'C0vj8oPfIM2nK8M9f7MtAgPQAUvvo969i2EHY7cw6uh4tz7YQefBT2N855Ezhga1jS3uyDaLdniW4miagdNv/Hxg4paBkZROJ3Qs'
    b'aRKdDJfNUP4InSCibNgdRD0tVxhr6GHXIRzEqGmtBi9jIKusyvPBDvNBLO0RFkhyrnG8nMeSHQ2isg0kY/5A7YJFV/T8J5xEGust'
    b'aEvJxvW6qGOkap2nDRJfdU2PXsTJwTBNaWJ3mIhQBpVge0SKhp2MluxR2Nf4Cums8hE5WMcz+rCxKEa/16XhRbpmyiOaIZDQJiS4'
    b'Jio6VUbvoK24k0Gtj01v9X+l/mMLCOc7/ccgydRjR+2gbPfqBrfR3eaH5Gtxol++GGvoBTDGS55hyWjJtns9OVGpTOx5aFWuJBzi'
    b'ZWOnYEoVu8UOGy3PimYIB+XBAYZANAx5RiYicMbcQG1ghTuTD9WmXtKROCTMohUrhPWbHa9mxHjoF6qHUIpcM63S7GmR48SB3tov'
    b'gZeRNufdoFOV1SlrD4dEF/SCiy3O9YJxkCKGBAIBwUPdF5o1BASS0teJcM1OQWl2+HTGhEMd05fRHP23gNoAHQ/2h9Qu0Rbwftyl'
    b'4yq1tSf0+2WfK5ym+oXqCg1FlIz3XKvjNn3zAnoRDdZav5yeDDLKz7itYX0GL9zMHlv76YgAabACKw1D0n77UBDyC4HSkwtsxvjC'
    b'nQi7tbXUKgGCQOeSofsqbQpN1O2U9gJTswHUdtE6tZ2eY0LqGhjuqYs6k4CYP0bJbrD0jBfjlwOTvuzTvWN6U54DaAQWDleahYPq'
    b'Z9+CCx52YEhKC3CONI8b6WHQVPw3Y9yh9uE2d8lDU9pHW89enUeTYD9YfCIeE63QbwLPIlxIT8Z2OpmeYjOoLLYMylEeIcRxxqZH'
    b'8x56KRvMoOklXUWy+nRPcM9wyRoEAUGLALf6jXcasSpCIOkajPtQJ/c4f8NaD/3H1RWjJk5e4xO1J6Ml3DaYkUjDycNK67jFvvLg'
    b'd/MxZZ0UUBoaKMx9GOGh9tSTgZv8KsvSgGj37szorEZn05tRgY2KRZw9EcfLnSR7O6jcUxY2eFgWKp/+M798xNfA9hHSngai34wx'
    b'Z4TuUtpu9zLMgWctYozBt9V3PG2tEYPjqiqzDMr3mm1Ye6amvrvQyaS/TrraaD+b8uI0SHuj3rTSGffs3Am1AwyolxRDA16ajxf1'
    b'AXoKQKsySUsotAH9xxIdOxu550A9DEmt407bIRqWkrsM6VdE89eaPMZwx3N/6v31e72/P3FFGvxg9P/uVv4Kyo937lmEgdrEQf0m'
    b'Xmramp+ZuJ6YWmXoqE6ndo5wUL1Mqw4Ur2NeQC8JgyOSNF5ev0IiwR93i4h6INxnL7tHIEz+iyIEAD1K8YF0fWJbfuh8YxmZar5D'
    b'TEfwoAM6opGeowNyHMkjdBRK3+WsGApZ58NQsqXrvfLGrlh0JJTlCFOLOm721Ay3x+MWUql9tzWSZrSAXaQLbzK/xAt8JGepDASL'
    b'yhJQFKcXIvAs0DF8HvyRPvZ1fjO1OW3kfI95cF2THqPzmLCil1zG7EHfDSPkTQ8n6ADwYwiNwWP/CD+g49qHH37wXX5baLTd7El5'
    b'71bbWS7CbrVM7aYnzcHt+qjbc7I5YIPoaAPJaAH34MmRqtAk+hESlGkup7owPiZ7BM5Rha1DedPQAq2i49DC94nRi+FM1/iMGcMH'
    b'31rf4wbfVr/xW1jaLMSVtkYUs2ZuW0wzrhcNZasE1RtrM5rac1+dXoYB8+kFpmhUyXCJkKjFT0F1rbLt4YjUz/DgNMOft3bRdS6a'
    b'3sQbDx+qYvDKqB8MHcoCQN9ip70g97b7Jh5qHEgahtrU0Pa0VP1hc0jt2McZfjkZfSAJCUvcJHlxTGnem7Mn0Kio1zaGaWOmGpnS'
    b'dnnBV9ehhc6jhaR4EzPvJw89hg59p5f17gk+FO/fRsnjfFedmxGKvgy1JaY8GX4wtT4jlKHOPyImLrxz+4HqJQ5lIRzcfs/r3rLm'
    b'UBeSkGgy7LTci6AqCNtl4cD6i1iyS5p+k9awCUo7oD24BzrQ3FPp3jCQYQQdv01NxgiElPc09D4nsV9FCH59n65+NMq70sx7Wb+n'
    b'DY4S7Cq7XGkMOz7sd7s81cdQ53wSDj6y63e2OdQNhIRebmHgEXHEz6GvvTZsqGI35Tf4bwNSiv23JjJ1gPIkJ5lbqqNRPVUDU3rE'
    b'pdC5jSTREynt/ir7SGTMhN4dcTyeph04KaB0vgPf7ePU2+v3fgvuthHQE6xxpMV++1UHu27jrJT2vDjUj4DQveKpS5hD6kidGtvv'
    b'Zc1hWNALZgr0sCVx8llHWKzvR52nPtX1ZY9Hi+Xioq6ebGpIb6WhSPO1de4J3xtenEtcP2owAiX7U/QBvbfkv3BKzNbs0bjJ3y62'
    b't9NxlQUEq3m7fkvliQAt/mZXXRbtYa2oa/lm6Psn7YN6kubA989TmcMGDK0XTdjwYnEXJEbdxTln6wlqeMxNH0lDGNffdnMezonw'
    b'xEQ4Ndge3CMdoMEiREij5xOlVYENQw79J4hNy6hE8xV6H0wnsoBpp46xOQzvUP9v+RvhF1MMHxAYSmMTZwTyYrUDtE1sC+SdYVto'
    b'BdWHH0TSGo7qej339P72zISkb52mMnHKy05Qs4BYBq6PyBLtLUk48CGswjHmb8vYnYBwgaFV/oZ7I+IAvNxqIxTyOU872wNChsYa'
    b'96Ljbhq277Whweo/fv6nVa4nh5tJg94B2uFT+CToeJZ35dmh49bQbuM339lMR5yPYmcp/d/jGakYHuq4xZoA2x60DLhCutpS4T6v'
    b'vDt0/bd17FlroP3oG+5q0SaJizqWu8yPPfTimctmDQUfIqlyfQUJTaCsKAUcvdmsztpWcYlGoHzNU2NsyxZTZwgREpyfPRRTwy4H'
    b'z0W1pee7nsa5qhMHH4TGfFBHQ+C7540AsdYQ4juKdojQ0MJuQy9v5kN9Dz8HHSN+iN4bBkE0OrwSF8H8On5oIXGgWUhY62hehNdX'
    b'WDfXlXwcyquSt3TaaStjFqCPwKY5ly2tyzMcfW8UTINRHZumNYpGDYFG6kas8e1M7cENI2wPTlvptCs+borMgn6vca8XXpw0Jv0+'
    b'g5pLXfq9ePoexCR92FhGFWZehCAUvbWO7/ldYDh+tpmhgc6hZSAACAewUcdzLrPb59jUmf+hpekYsUac5zjfjrr1e60o7V9BbNK+'
    b'e3jVyVDogoVD8tVB6Hc1dGfMEvSRcKeOHbRKH4neZEepd6gFqnMLDU4NLWY/EhAWSjvoHoteLdL0m/EnWg69IQ1nD+cQBsp/wkIj'
    b'7Bj6/YD/s5BokYTdI27wbPI64zkc2XtkgfpeYsgN+k7LeSd6FmwEeKkWGpoZjWc9EoXbQOdf94zDFtdzyv8PqY63/P6O6dop+nSs'
    b'tSEP3w1GRjBYaBAIpj9NbXqmikhkLAOnrqTB9hwTImMWoI+yBAbVkY+EcEhjQHqOvhZ6tYKusauVgNA1XvH1MF6G7UFpTJl9iiDQ'
    b'b9Z/ICCOck5pBAohPz1Y6kXXuFfbzX8Ehn5Thl6zoZfz0IU4BAdhFCfPKhAAura0rZnein7ekzAs78tMTIyO0Az0+wDpvDf/T9oB'
    b'WuC0n8A0Ey7lGvFf4FmVViyuszayz50D6byvj0WF8RghpP8s2GMmgaHLUV13RbneXqDyGKn38WwWSKmtnSzuPWP0oA9E4JdN/mhQ'
    b'IdXVIGoJRKu61rlXx1X2GQ8L2Jcxbe1eqJb6vcGMQdwAlrIzdj7tc1tshJueq59mBnY+R/hENC39xwsPp62LzXPxSlvjumnwbVVk'
    b'mEP1PS96Sfdbi2uv6mJGAV8BhBtMdxhh5tNJsF2ysMPrldkIhkosk07CcLXvv9hKDgOln38r96xzrHHBGNmwtb7StpftPHwDGzeD'
    b'Yc2soamVoTTaB++q7xDyfHPVkbTVT0ptjSjt8y/69DhCHys287VwKKac+IjNjNYrVMdiNd4THkpQJ046nyZjWDJK6Xe5R0yxCFA/'
    b'SaMHYhhBbxcqruokgAjnsZ+ksP0YMUm7VL5v95rnzQgt1VmGH6qHcfo1GrOFGsOvfeW6EFzOB8Oz4jERzNkwhQvEICuU/qmFIT01'
    b'dAvGiQzTgm6fhQOGu5baja75HX8XDIUxzasjgpZ3GsPE9I6VlxWWBVPTSyud6/LuC+Go36+Jrpt5r5PPpwYG2obq3CAqjOJ+/wjw'
    b'Na20qIwRhhosnosxLZYEhAUGDDrQGJFGrzrwlUhLhlO043JjxUDGOcbUYYXXb5jhAu7BLndAybbkx/Jh0oo9RPU7eQl+VGZq/U/G'
    b'TY2hWzdMnVuPUPB1cBjCFnIDptO9HmwSZBGbk/yJ3Ls3bItowZRCpG3RO37U7xnGjmfXEeGHkRZGnyFgEsgvQkjeRFiQhrAirfSd'
    b'1nOO9ChUgs6l2aJiqhMonff+Ec+gYy2GQl0DGxfvsFVbavuMGSMON7hNIoxhfNBkwOS4swZt4l414CdVd8NUKNC5CLWvxlUMbZTG'
    b'VB5aw3kRDFT4ROh3suIXTMn96T8CotAg9Jv9RAjfT96WjROm0rmIFK5jsSJV6dg9rtC40xby+g+jMkzBVrJS9JLXpKCFNRjwLAyo'
    b'k+hKLcPv6VzSAhCGbYc+QOd3m5GLe2SoEO9BQtRJLaF7eYZvqvtl3UXDvfg+uf+O1+8Glb9LdYVvjAUCz5WExO5B20/GiEAfk16l'
    b'2DQY8u8zwSg1TyGq3uTf0DA0UGPG2zP5QxS2Ax3xpkQQ3FSDLOwEnBfBaDB1qOr6vdbq+wwnrQRdZ2PKo78N423OWXUPQ6jqRXWm'
    b'J//7brMiyoNNBOGKXaGl9V/pz/n5jictpR10LystINJCK9KeTVpPp/IIBeWNRVlJ2NUJfQeMrK20hkvct7NlTArcGzPvHr2AKGkT'
    b'/N/TSgvoF2pAGPGouzDAAf3fwPjYY+RYNwD0m16XNLZxK3YWM/NiBAxbhSgECQ1W12jpCgxTKc8pX2OGmzE9r8ufIACr60RAEFmr'
    b'o1U/3Y81nZOq4yWGHT4d4NnNUF01CL1zbAk8W2FL4ChCeCLECxuC/qM5oRUUa1n0LNhDiA/S96reZvg6zHgkrSHZsCAiYNfWTjJG'
    b'EPrINDL8Cmb0DCLmtQdSSwE9MZqA6m1eebjGPWbD5jz6v8G9esN+CPpP8F2CmSYB8ZrL0/u3tMRbEGI4w0g3ozGbKTHwxTBBxyQg'
    b'ML6J3+//CnUgDFykAR5+hDu63x/Dpc3pWfXcqPdc/0o3ZlIeZhUiapjKFVPRSttiDQg7xzN6B9h3kmPTXmdLwnDg7wX8zVhkhXAq'
    b'2oaegSM2lWIGJmPCoQ+N8Q9t4qaFQ9Iqomd1j9T3VFg7qN6X6X3N9Gm6LwkBmKQ5fgGu2zjzMOePloFRjPB4bYOYqGEzxQizw7gz'
    b'di9XWXwzOI/HZhIQsfZBR8rAIAjLttsP6hz3wizHVQSWhVvslu46I5y7nuslF2kLbA5pKthJUb/vJ3rvkjBCm6p9xyndJ7aZQ74G'
    b'VLY17Ncxb+g8H6GGwSrLYE43hhh2KA2D3UEajrPWAtUNMzIVV8yi6BppDQFq9gyGVhoL0HAA2t88NGkF1ZfcvU+1GsMjhDivfIzf'
    b'70RTUF4ED2W4DtOqaCwz/AiagdagfGyDf83DjvWk67jdvf3+yNgByvOin6s8e1MMM0SndM9v+T3V2oOrPmwqdBRoW9xDrKPwb2I3'
    b'vJynL+c5zCA08ktJm1DDSA5WqMo0oKHFcFDd9MYwZoO9IkHpu83wMAvM29E12IxE3tAQnFxA55NhMJjXz8/K1b/38APtiqnKyqq7'
    b'8q63gAg3aTE004Lcw6etDIhK1zi/EAYMnXAg410Xz6b7wY7zVKtnGBSql2fEpyG+eXq/FgzXpdW8nWcoMhqghrFUjZKxbjGlRcPx'
    b'7yuowvo/DFWTYQSGsRnaA1B6TAXSy9KTOpn0+xku6GfDUEjpMDcaQDHzUYbS97h3T719+CMgIHTsKy6FyoWRVXWcSDMh+r/TQ4/w'
    b'hNQ5Fp+RDwNgsasZWo7O4SJ/VvkGiv/YDbrGvdwL10cYWDAkhye0R/bQyBGfMtpDjYRGjL9CMctBQ3Ijuoyg0HHWokLRoN2QUblj'
    b'hajuhbUF2AkwdjYsOVcahr/TFigNTkQuR2/NECqGT/odAkL0MQbKyNgZDQKJEHoqmxawFdG1lIbH6UHug3M8A4TQ8PO8FhUINqwu'
    b'rnu6OQFBmQSDqNAY0m/dJ3anl4Z1/YwJA+qvGs+LNBwakIVDg0Yh2qnzQ+9tdJ27dB12lS78I/Q/Fnp5qDDDKxQnI6v8TAGympII'
    b'Tfr54AkbBA8rW/Lu7ElAUI/yblFdOFURu2Jvekc617DeRecQVsTswNDKtCdLudHSGDoU07nDggUiQ4lwu0+CwUcI2wszQ7UPYzLm'
    b'AWg4atAvw1glQRGWdf+mN96v88/OZiNDgIkZiW2wspVzk+4Jpj9a6q3pOVOkLDSRQgPS7yQgblYUEMupF0IIeRiBRrKxHdOTzvtR'
    b'vlmYJvzuQt0LQX8QRAjyBo3BxDtYXVFjysjoDPU+hKNbrkaX4jekBpd8KBiO4HW3alSMW1bbt4tgfgQZBs4Doobhkf4jIJhB+bQK'
    b'w1BehB3hkGgfgkHHOV+PoHvgOfBx4b6ulzUGUfpmaAz4uuT4kBn1Qw0LlZlGiMocMx0tGiG99XYxDka5OXes0T3AOMwUtGQKtBHd'
    b'K0url7XTAEYVvndmbRhGhC8Hml36JqXvg4/GKlEtTlUZGR2hhoZzE2N7euRrHm6E/wQN0loFMwloFfRY6nXzfHpd0PtlIyXsH/iI'
    b'4ETW8P79PfAWPaa0l5W/r8AwGRkDQ0MPPBNRuVHTG3owfltY0IiJ/rRSadmXvw/o/RExjG32iFURQYMtCMJvhd/+zw5Zu0TS4LJQ'
    b'zhgRuAHTqzH8SJ550YBTY7bgwBZAz7daacSczBb0FsA/Qu/nPglgFmShqbETdgiCJIBLQgIfjpOidcozr7cPyBhxMI5XI2UakjgU'
    b'GMWSITMadmrUbth4DzIMQQN5zgbO2teAjAv0DmJ7PQkFfBYQtDEL4XdVvD/eJ0elobXtoIyOeSFVxniBsa8aLrEocNdGWIRh0w2+'
    b'PB8PMROC8xNOWkRSepbesNV6ikkA6r/eBbYEjLlrRaEliCKkG+/I7ycMwCWhgBGY8HgYi1t6n2ZkjB1ozKIkLJiHT7ENC0bgCCNA'
    b'Pg8zECqOWZGV6llZ47Bk7MbW03Eq2eMDe82yh6d3r2KYxRTsDYRBEgCJlJ4IwYng2Kt3gA2i41qUjIyxhxo5U4+4dDM9V6jSuCVz'
    b'bMMoZWY5LmbBEeh1FkPpN45B3xCTSWOZG+HBdbGn6B5wa35M98PUKV6U7AeCkAtvTVHDM5WfledPQy+VZ5VtDL1EWVPImJ9Q48e3'
    b'goVXBCuBmZizvyIGCYNc6lmVFo5Z/CatpIIjNLBloG3gzkzPzE5Tm0XrVC9Gvud0fEJlWK3JYi5WM6LR3I1zFMRvEcvRI83/IfIt'
    b'MePrtsK+Qn1sdrtG/zeKEFYMjYjXwH3Epji+vwYbAs/V4hm4f4Zge3QeTenRbLzNyGgBMckiMc0DYhTUaXpQel8CuRRTeWWGaybO'
    b'wXz0xhD5KCvCLwOPSrQVZlKoE6aEGPIQ/4BeGyGT0iF6fvLD9DAy9RRMzjUSsyt9xv2QBqX7QkDoP0KEDY0wMIZA0Lnsq5CR0SuY'
    b'FWF2Q0z0mAgtA6FBbw0jEwoNhi18LjoJj2YiXxVqVbZMKR/Xh5zGcAJhxH0i5NCOXtMzPKE890yq8TUjYyTAMEDCgNWKTyE41BO/'
    b'ARPqSGwFhin00qnHh1ljiCIKIZIESTp2opTfjI8GgAGVeqkfIcXQ4oiuvUv3QuwHtIJnRKz8HNoy7oyMjF4hZqR3RmVH8xBjPyKG'
    b'fVLE1nvYDdaKcP/GQLqFGYVOpDz4cxBxa63qQhC9pN8IpQjKy3X0f1H2WszIyMjIyMjIyABTU/8/bwsWV95z5JMAAAAASUVORK5C'
    b'YIJQSwMEFAAAAAgAAAAhXDjzn9mUCQAA8BwAAAgAAABmbG93LmNzc5VZWW+kuBZ+719hTRQpkYq6YLOjkUaan3E1DwbsKm4oKAGV'
    b'ZaL893uOjcEsle5+SdHezv6dpR8ubSlqR9btG/ksq/5a8480r9viJXuryuGceq77mBVt3XbpgyilL4tMts3gSH6p6o+0as6iq4av'
    b'Hw/WQ0dZO1feiJp8Xtu+Gqq2STtR86F6FVnVt/gFS/pLZO2r6PBeeq7KUjTZhXenqkndLG+7UnSpd30ncLQqyQMNme9H44bT8bK6'
    b'9akXXN+znBcvp669NWWKy7x2TvgrmuFJ1HV17QXhA/GjR+L7j4cHz/V8yol7GDre9FfewUHCksfnwze3Y7zN4LYbeQn11rd9uF1X'
    b'jeDdfNvz3FKc4EbuFh7Qw8uhm3s+CdR35JZeRFDJz9mVl2XVnNKi5pfrkxdd3w/0SF/fDsy/vj+TcTlQy1EA6z7FdSX+wkJfP9AC'
    b'Bb8e8LdqrrdBfbW3wXz2VSl69XURA1cfRdsJR1lx9gRZi/eM19WpcapBXPq0AKFEtzU3ECOf/7v1QyU/4CU41AwpaKYQTi6GNwFm'
    b'PfEreBPwauxLXGKJ6h1jEInCJ2hi7TX7BM+UfE7OMmpAUhlIqX20r/4VRpuhIhGg2ihDGurEm6hO5yENqZvVYgDJHOQZjeAcXT8Q'
    b'lwwN6pz1Me/ItGpRZ+RzpMiLPC8Ki6IHZlndC/T2K+8qDr/N7QJRU6QDz281uAv8u99hwAMGZoJpmgsJNkLCWr9//GG7/UMUFkKy'
    b'MW7RKUbyKjzad6c/8xKiDPUeQ0g9BGFelMU6mDDetVKdTl2Hs5oJ5TM/s/LaHrnH/TLe2gMc4XCM0eTexhxBsDGHrQzNB+w0ac37'
    b'wSnOVV1O5kiSIi9Dg17J4+ZOyiW8vNDiEvhG6Yf2moLXjC9Rf1aot8Sb4tYhAPyN9LMWGR4+0mOoCQMSXM/kc7yphadMBbEKbc+/'
    b'4/B4uQGltt2LBaM8ByS8AWhWTS8GULOF0oY7/J4w9bXqq7wWQKHCyHXEK7Dap03bLGlA5OdVLebQn08ofZ1UhpBVDd+gp1v3hOCj'
    b'DyiE6S2I6fc4Rn0ipg9De4EPQ+fUVWWGfxx+G1qna9/ACWW3NqCmQT5rIUHsrwUt7aeuddDiZS8HIRRpUyAsHCO0hOehIS5geE3Z'
    b'HXGvF7UcYS8bxPvgqOUU+VgFOd2ilGFhzGSu7TZW7pjgmwN8y1VEog+Ci/VwYDSiChaTeqe0AecIhBIZf+dIRJlGJv0VFmgj73Od'
    b'ntGJDnc2ZVvcemf0LhBwlmudAhOdAT1KOYvK0nz5/nMGb+FpO8P7LIrj0Ow4rZTo59RgkLIumFTLvEGoj0veQvrSFhyDTSfMEJGf'
    b'xWjjZSxutjHnKcUsXRS+AObsLGisVrg8mKxmyxKywIuTlTkh7/9isULjR0IpVAmUU9enoDjPY5SSkEKxYBlRQQFBWI8Q1rkfQw70'
    b'2GEC+sQPA8ldsVBS/3oyigq9CTzwc4GG+s7ox7aOR+GjWPgiNzKOi4yGQeT9rphewBiTqjbLaaTEtKn/t+QDV36IC0V7EX/K5h+L'
    b'p8P3Z6//7PEvZeEmcsV/mPilz3+Xf7BNRAvgP/Ji6lv8V61T81zMRIUrIulvkyJFNEpUUgx+ISlCicCgRHk7g1eqRQF++wYJx8QK'
    b'yHODynQskhyFnYiyxnO5SOKSLwr6WwWZoGnVa4e/2wZr9P4wLW159uZErlLZPW7usbLMvUZBoYz2qrh4LhSTSUHfVlULFbI9FQbb'
    b'Ms/TLN+aCjhWYBu4LsGa5T8e6QG2ISt0lTTcJlEeF0Fmi6ZKwCUp1+gBSzjHabvcSMWwGPKYqvW9xFVaVIEJkj2pkxNoWSvbDPsv'
    b'mLwE8KKZ4gGRBpOu+sVkA9XjRacd7LueHGxB8M/zT5HubvWA0uwWpvcqFgfC5RcC6/AQ+hHkQhoseqzQV9C3wtMRJboczXWnILpf'
    b'Qa1LpRElr5BdxV7xoAlEyfQ+fm4x/ictVLYuo8dlPO6UVScKRRU87HbRvRMWoNvm+dcwikHnyrBzhQTC/Fj3oYUX0JIwavpQTkK1'
    b'XtLQpyRWbXJIhW/6UyvlOFhouKrUeOBBxKRMioNeUxmH0jKWBWcHJ1aLVGWmJAldKVl4GBcDdVSWhQxZaav9tzzKXSl/qou2PrvN'
    b'mvSITGDOBlhBdqCZi6U86F0Hwpg4x0htK25jEFWG47Y/Xk2UGkCHMsyZuRqad5mS0i1iUSbRUsptJ3JPSLZ2MSPlbH+nuvCT2HgB'
    b'gHweCxkEBCVYRNNRYaj1goJaNtWP/cudN02Q2o/5MfqO6yYkZuPX89wNxTNcmBnDnQAwRRV0jTK81zey3b4xxBS5LsmRrOy4Cqdv'
    b'Bhs5h0If7qpQsycqUDmZTPR9+24T3kkz4TeZeuIv1+nGllglB3b01MBHTUc0Z+qtFdVFsotc3a9YbT8ma/IQ5bknpb/WDTbHW/Lj'
    b'4CTElLupSZg79fkRjwUX6yeHrm1OO48mWHSr9ndT5sxP8iQHbFjAcX/h9VxG5axgZbLxkUS5CHoItqjbCc5fL+IDWLyInuDLQyf4'
    b'BXjsWviLHL8Ip+T9eWw93C8ytHsbDqDiF7x2ERAcT9dOSNH1TifKWyFKcHIVxk3r6B3RFOL5U8WAHheQT95AdKlTMxvBMe6J7qBI'
    b'1ciqQSNPBx0IHHBeXQSo72d7c8oa4wHz7+eZzbm/jVzUPeFNSZ4u/H1cTdDdNJ/LyQXFivRr22RRa9BEzZFtDz5G1deyHLZmZt64'
    b'qcpEeyOe3tzuueMeFmrLwcXdOZFhG6oGa4ZgqobkGDxayprUErlKLT8IuTfnHptwT8E+pg1PTYmWszUUcucNNTwdq8dxPjJpW48a'
    b'd2Qep3HLnY2zfzMvWw56CLkzJts7tnQN5kbTuMFMzcxJM10CNa5nS98Nn3QzoFOfr6uFIJwdreB18YRFCXGgNvHVIErT2xtF6ZFR'
    b'Nk6JzARKNR96JqVtrBbMyBQT4J0JlaoVTV02reoFPbpSq5BVrlihTRMtw+LEFxJXRKeZmKEezwrcTO/vjZgWme274hLTTop/xvy3'
    b'OoORiv6Lcb1TthpHZ7q8sYdkCGFDcbbnTa49MjP/d2AJtt+9kx2YYRbMsJV6yF63C7RXUbO9MgLRmvQMUHqkQ+0p625FMg6Q9hKO'
    b'v7Q72fTCS0YN3FmndRu6F4d2L+lRDBD0KRUdgQoOOzTm2msXThYJdq25HUhkIZYDn7t4OM3nVOiBSNl2YGfAzaKV3MsB4VYp2j0m'
    b'NLe8w0ikQGpKXzFgFCD7/wFQSwMEFAAAAAgAAAAhXG9Tke9pDgAARyIAAAcAAABmbG93LmpzpVnrj9vGtf/ev2IydgBSorh8iHqt'
    b'6UUSpGkAr3ORFP0iCDVFDSVmKVIlKWmVtYDce52L3Dxw0wBpXcBuHSB9oGhRN+nDAfqp/W925f+hZ158aLebttfrXZFnznt+c+bM'
    b'SFFU5N5GZ99CCC8zgrI8Df0cH34LCH4SZznKVtO7byEX4VmeLwYHB+v1Wl/bepJODyzDMA5gHNgld7LM/WRO7nhjEmUg9cb4beLn'
    b'epAS8g5RzkADvvjT+xc/+1+0e/LZxYd/xBoK4pL28AtOy4G2+9EPn3/6foVvUdI431YtDU+jzWJGLdJQIJjdh4/Onz7AA3xsWsj2'
    b'+qiPDGTCLzxRUmfVidrIOjY7yJ45KwdrQu7Rg93XD//6593/fHzxf0zeRmY3clrABz+9lmkcmw5qz9qrNgxZxszsFrKffXbx5OdS'
    b'prAJPz1kUKOmQxUdOzA6s+Z2qw9j1ryLnJlV6Hj4K2HXBNm27nzP8SxkgSKqqo2MVV93vDZ9oopbba65v+rPnZZpzux5ywbvCn0p'
    b'VdWmIbRb/VkPYu4fd0HxzDQky1SyzNqRDfFBmCbE2urNbMkyFkF1fsAYOi077yD2KTnyhdBiRQ5y7lgwKIeCmA5B0NbMbFNnnZU9'
    b'N1BvVQgHCzFR7TtgpD8ze+/woNrAZ63Mwkgs/LAimoFuqz9vWajLZgZeMHBtKSSCZeznYRIjEim5N9WQH2UaWnnRkqgCIBw1YU7m'
    b'gJlJ4i/nJM51PyVeTl6NCH2jogxhCIUBUkCHygR0P/Ky7K43JyAK1JKFWUAvuCheRpFgzslp/koS56AQ2BkHF0hJvkxjxkQJ26rf'
    b'sKheFa57eZ5m/4LXd99S2JKFRVS4HySpwkWHJ9pqhJJALkwQSEOSKdyKcDkj+UvwHo6XOVFONPQWPMdTZaWq3+x5CHaUE7Kpe7wI'
    b'fXCYR4VpxdDOViFZv5ycDjBFtgVLsY21IIyiAY6TmGANKlFyQgbYX6YpePlKEiUp1jAnt9bhJJ/hgam3nYIWhTHxPQqlNFnGE1wb'
    b'eDsJ48qIl4ZeaxZOJgSoebokWxEbeKp7iwWJJ4pwd+GBJe1sMuAlZgjBjdD9+6Li6NMtpEWmBKRlRnjgaTyBwJWYV1lBXAHpGLTq'
    b'WRgrMWqgvql3rT5qItPUbctRgdTu2X1Ld7p2oXuFWlwqiBKYzxVY3Zb1L17OS0N3l/MxSZVYz5Nvh6dkolh86opZmkIeFpnCJkEL'
    b'AD3LlGRbOWcMyjDiui4O596UYDlSzP1wiOls7J785+6/oW7//sHFg0/g/U080oZQUDR88d7XtZHX2MiYynz529rIy3g04rnfVhAz'
    b'DmNazWOyhqAXSglkJJAcUBRL10v/xG5A43MDnX3SycLnX/0RdpLzp5/iQ8EZBsoL1Io+8zKFMQL+GQHwzwnacKRKdjYylSOqvlhm'
    b'MyXQI7rTqVX/RYZeSlNvAxtfMleoqIaUYQwlo8j2SHVvc0qNrEcknuazJj5/+giXVApfBaO//hlhlftUW3UA1wVw5JkSa2iejMOI'
    b'aCiMYSuGhSuTc9mxM25sEG815ftaCB6dlcnhatRixhUlbOqOehCrDbtjlOqP7IHldEeHewAphs2+M+gZDiSgVGD1DDnnl4MJQgDv'
    b'tZHwSfahLJAUQMLZjoZmz9BM2xgNho4BT21pQ7hUTZLQXCjW5wAyZXiqbUYaR08lGbKGEZ9k7rCIVHhBCxM4IVWhIzTENzyn6wU+'
    b'oPtG3+xZQUCfvHYnIDZ96va7Y6CNhszSCA2oiNMj/cCgw52O7xNapW702r4XOPTJMUjPJ4WI9IFW9ojkiJY41zikH7dMm302m6oM'
    b'QPr6dphDxlwFqpJiWnaTsjXsJlPZMPtqC6anYcHO4Sp0qNVRDzqHhQ5qB/RATZV73h5SSnPSoOeWMBi0zMM6A9PkDoenzbxh08yz'
    b'p762aXoNxe41ew3usAojfLKHxqipnLaKF7Wh2wbIWJYmaOaoBcJmD4idulydazQqndlCnwC977/tPjgMyvUuC4BaB59sQzrPRhXL'
    b'bLavCod52+7SDNhq6R5VaDdNR4hUJWpMZrcWyN58c7i70lcB8sWpttjQ8gN7hrI4VZsY4SZ73qjq4Z6KiYuPcZMrolnE6BX5qmdR'
    b'6BPFVGV1wmoNFgyTrttRxdLhJfPeLbqhItZDuTiIWl4A0UyjZI2psZtnky1GfOOmb2x5FRS+77vYwShZeH6Yb1ysWw4+uH2vYvsK'
    b'c9doLhTdPJMeH+m97oBmRDc7TUBYgy4Ytqb4UoHJ7JqqesmtigboTAawqW/3XPvn0yL6Howo/Q6r0y42DePKLBUwxTcmju9AbRlA'
    b'vQmCcdDHl7w09Z5T0CZeNvPojuBiaDdQv6uzsU0EelutCYm8zeDmGc1FiyaBxd+01YajbrNDYAhTwqr2oOpEnKRzL6LtFllBKSf4'
    b'choQy8OLFmTCuKpyBK5utpt6p81yb5qNMv1Ny1ShSLtmKzi8JLcm4XQGmB9OG1BT7MYUfgL2GcBnAMTRZSEvd73TMOMrolgtKZks'
    b'Ad9KtpxrC7Y7wlNTGBiGo8ZiSKVGmlFdNvvw88PUjwjyT+k8ebliUNj4G/Fm0reUvjC4dZxmHWrNngU1rmtRNtodXwlcvbeXXlkH'
    b'5Oc1Hp0W3my4J/3rDJkmWPoGBbbevqTiG4VM3XGk1A3SDeBfLSaxhd+7NRVM7JBw++aZCI1XIKxubx1Mb9+TrUVBvqLHINGk6APq'
    b'fcXaFQ0FtDkDWHGGNpMUCyjQuxxWuOGU4NYONmwJD+gSjkm+TtITqK5iizyqUFuchKucdIVCs63Js9E9eja6ebbewp/Z9p62gFaQ'
    b'pCvyUraAVfemB6HI49I/PtGIOr7McveK1k845kCkbadoA0XW97BCIUrhGdLq11iXQC4Heu2O2pjVQd1u8jGzR6FcRXL4og0Vq2+M'
    b'ofWhFWvsebR21Ysyr8M21GGzwRU5bVp7KTxqE4zoXOhhHJP0O989vkNPyBA0nKqKhlJ0fTQ7alNQ25IaeNAE1E+4oO8ScpJ0rNTx'
    b'koXvEBdwUk03cIW5e/WBt2WaPcT+WHaH/l41e1oJI6YLy+mkXdjcS09gl8Dl6Z5SQ2gAw1v9zmEIrd/egQg6mQY7PP7H6wftngan'
    b'makbvtij1VeDqYLXIxpG0xqwD0euO2ap6Za76DGfEKbLTzLFUxupSvFZUOmhllOjy7wKtdQZWLqtXilVG6/BgA7o3YFuO2zqqycu'
    b'lqBy4t29KlHskzf6Vj+YTPb3Q71LCwmLlJWPK6ULZqhTRTGjhcu0KgZ6ft8g9eakWjFpee1U2Lse6cAOXWG3+5SdOlEkvGUaABer'
    b'85Jpmoj+8qvAVqeLWr3esWm0ke3sDXZ78L8a+HhMF1bFUKco0izKeoE2+MJuseDAaasozeMJHEiCcgLEQmEzcGmpQFM3JlD6oItg'
    b'F8IagHEJjeNeuU29hUtgmUzCFawE2vokKa2CKFvMSErqY5yGa7WNHqAZV7bw4lJFi1nGWulATSpIPeZmXb+kSgvyXV4KUWZ6i4E1'
    b'HoueL1StYhv+H2BBgezH0zpvUzwFsewZeEBSPb8LEDa5FuikIq64dnOODtDuwy92Tx4hTsZSIc2nVMeKlcZNlLdUlOPSZE1Sb634'
    b'+Wl9ctIkyd3ionFKcnHL+PLm9YmCWWZbAe3di4tS5QUqQ+9cXgBterqM5RVCNfn85gkGK7MDfkZhzh+T+A3+TcLWBS1VyTBeLKG/'
    b'EzdY1OHqKE+vS79oMLQgpn/oUw5PW4HYZaxDgaX3aEn6qufPFGXD9jwuOtwcKZQFttoJ9HhH/GI7ADwM6nR2Z50DfQTVturC3Mv9'
    b'GZm4pSG+1VZ5ACskYsALwukyJRx7jCozyV7qV7F8l2A3Tljbu6E7wrvHf7j43bPdL98Fv56/9/Hugy+ef/AM09Pdxa9/dfHxs93j'
    b'h2j30/cunvz8/Ku/oPOnP9k9fhcg9Oj5j4H+5NHzT9+nHM8/+gTwhc6/fApc9WXmi3UKLsMjWyR8rXmLOuOMsdHvIBhqmXWp+Pnj'
    b'Ty5+8aDOPye5t7d+KQlXANFkd1/CW9wUOea3ZFJXCfuZRuVrNqaA+Vl9qTOSlGYvUp53hxxpYvZEe6BdNcT6iZq1MKqb4vy0piV7'
    b'I8ky50Ni/Vw35ZdmnM2mvEkdFO/PPhdXnephcp0+fP7lu7v/+g06f/b04vPHFBUXH727+/zp888eyVTXcSDCLhYOvQvXmDJe4bQJ'
    b'pD2MRpfuztJkfUVCyvsCKBtcVKWseh7mcP7klL3bNtik9qCSbebjhC4bOiZnsPgaQq3LX7FVhInMh7jLFZf0XrTPGLdYlKKcl2cT'
    b'8FiYpS7w+1wQh4IL0ylGgEneEovPvW9gat+cqtUcc78uJ3XM/INpzeVK5GCCVKCxnm8WsPOL0cOxPvFyD6BAvz1Yi9rqnhSX29eg'
    b'JBLrD4u9a3gyYutOFA108dUfAEB4L9Gwgy0hgycUr1BC799nT1BHj8Q2huW3ubguSAts6OdQQPdlF9fIjgVmsNgTcZM7wOuGKEG7'
    b'h+/D2oCxwsa18U9I5qehKHTCgPr/geM+GH8AnZjsJ1jPUoKLZlk9BIZq31EaWcZwItB49Su/oaih8HqQa6C6KjiZvLoCJN4Js5xA'
    b'G61gPwr9E9hlAHXFXnyksxiSAtTjPUjXimgYaZcaQNH/aUm9FcuWY5bdbK/Xg9NwVt8qwvi7bJ7/QSmEuX7ztZfpgXsdxhNYl2++'
    b'Zn//e6+/9fobd49g607yxAfvWSt//77ZMeju+LcffxP/jF35gIDVUwcVU/w7pbLe0iUCLc+VX+WIZk8GesW0Yk0Et99P7v70SBoU'
    b'9ZoVZVGsCwDwhkFCwFtohTGNzYs82kJ3pqdkEXk+eWUWRpOUxAqTLW5Jylx8G4qFewYcE5IOaIeo1coUtFRblX4393dQSwMEFAAA'
    b'AAgAAAAhXF6HE+3oCwAAsycAAAoAAABpbmRleC5odG1spRpdb9vW9X3A/gOnvmxAaNkOUvRB0pAVGLZhw4YO2+twRV5JrCmSIynF'
    b'enMytXDjFLVTO7EzK5MBp607A1NiJ3UBDwP2U/ooXv2HnftFXn5JsveQmLy85+Oe73Ouaj8xXSMceFjrhF278eMf1ehfzUZOu17Z'
    b'cCtsBSMT/mparYtDpBkd5Ac4rFd6YUv/oKJ8cVAX1yt9Cz/wXD+saIbrhNiBnQ8sM+zUTdy3DKyzlzuWY4UWsvXAQDaur+XRhB3c'
    b'xbrh2q6vYHpv9d7qB2tye2iFNm7c/7VGRnvkxRkZH5OTiXZ39mRL++93Gnl0Tt4da+Toanq5pUXvtqN/fKaRw21ydVKrclCGxbac'
    b'Dc3Hdr0ShAMbBx2MgfmOj1tyZcUIgp/36/339fXV9ffX1lclA/NAW7b74FaAHrJ8vYu8WwHDN3wrQOQgexBY8qzyVaJYX4ZxHweg'
    b'JRRarrMATWD4lhdqJm5hXwt8o14xUYiqAB64/srHOfZrVQ4xF7pvBZTyxyWEF+GwHHjEjoFvQd/zXbNnhDH5mzMfy/+27DN7uwXn'
    b'0tpuDhozaaAA357xGARvejaybq/A/1uEyPNuDZsy/iWQ1KoirtaarjmQcRawGTYKAnAvK8R0RTiMafXVL5bjYJ9/go9Ifnrg+mYX'
    b'+RvSI98L8Sa4J/ItpNuoSd22MFrOjraBOavbFnIIIMAH4I1uzw6x0VnxnDZgsSEAk+ExeXE1vbieHRxNryZkexw92aLPb3cBQxD6'
    b'rtPOReRas0HJ1KpNKgG+p1ZFkn0HxWfrgv7hNc1y9G5IhiNgcj86u5SHZsdOnZK6kU6zDySP5NhGz/dZ6vBQG1cas08+J49PZ4+v'
    b'tOjbb6LPrxI2VIRWl25WMfKVBhldRv+6Il9vzQWXmk9hiBcb0zcTEKA2O7iEYxVjoGE8Bc0WQEVSUCAk3evZARbH7FimiR04ud+j'
    b'+6pWQ6a/nWPyfKJIuwqg8rnZC0PX0WgBUK/wl4pmmRBMerYNpoqxo4duu20DGUH4rz0Lh7rcy2hT0w8whUKUoQYZD8mbS64u0Dnb'
    b'yq24CmYc2z726SPVuMTd8iH1KwZPObFdZOoB+FUPxOm7UCxU5JuAUnc0yM7p7PmhxkUcvbrmef+cHJ5Gj/c1crpHXn4S7WxHO6cr'
    b'khuFGPjPRuAhA47LBSoFlfZNqhKdLlngF4n2KLpaZ41hotamsyKjyOY6a42EuoRlcF3XBDjUTI6nrKhOkUWqgTdGj18l7JSplxkV'
    b'RQpMYr/l+l3kGDirSm5HZPgacGrcAVOqXJaCj03LCMsMBXQxfjWdPI3LsgwFVUiK0bDXALN8y6QG9aFp0bdEbLRkBHPJSE2YBwSl'
    b'6etLjQzHs7+NFA2yXQyj1fV6Ifb1loVtk7ks8Ee+B9A3h9FX59GbA2DABhbU3SzAs1V4YLgyqBvk3T51ymhyRnZGKobAs61wIXxs'
    b'IrZkLGdbKk5WTTFN2MuhZlFOTxHIRTyFAC+4FhCgy0xTRYpTLFBnAVqqj/mPhxycSQXc1lN2WSn2IjgBVEQZ9XODg+ArEM2e7JLx'
    b'ARkdarPRbvTVsJL1S8mszL2G62NdLKZ8TU3Q/LPO07cIC+sNTjK6GAr2waDXGzVPGHCHtkxA3RMcpPlIE1ClZkLLZNkqK3muuyj0'
    b'rU0mTlsViI3N5kBKCxmQKpExkFFLRUgj4F1Fstm9ytHGB7Ojg+iLIZzubhaHVI80TMaWFHn8VVoV/yoDcVYeecMqOTsGNIYQU6kI'
    b'uF754Zw4CWVYj9VLrRybOkQzqI+yWxNZ5ZEWCIXitoVUBF4OEfS6UMoN8uhlpjHDXFgCIYH7mSbHxxHoSnAyzQI5ZnCmQ1QRwjhW'
    b'LYUuMQiBiqUHLjudaweKI2FQN8AaTbYWYYV8YzBjWhrty/PZ4ZAcfzMXLWBFtr0szl+uaRChyb/3ybPLuWhba3NRwqqdtcqCjSlL'
    b'ZQYIku3nDDq90XeNpJ6R5svgpId/9PsPtenFCWRMZsM1qJIcFboJLSCtUfUNDEqMzi/Jyz1yPKQhOnp1CK4K+8sOxnAlFAfcM4Em'
    b'k7P201grPxN45h2F41AqyUVbaRAzNoLiOpqRW5Pss/9XV+6l3+cerogi8jEq4o2Kot/mYZZHLa46jdabv3A365VVbVVbW2X/Khrr'
    b'OOH7/cCDuPER7TyhL3BpyuR1MvRzBaFOVSv/amLalTb5Z6pMvuCxMErfbdzGjlnMMj0gbGdcZ2ChbAIfPTkm7yDDbkEncgr9oEae'
    b'7c2ebpPRUIzkyPE17BEV4OwAIs/3VNd3IEte5YAFCACTlyd0nW9Oinq2cThmIKy6YxhZeqJZHrqhpD2A0mZ6Mb6jQQc7nTyE7ZC9'
    b'dgVw1oJpeU1Ot1LdA5y0TCQeCjtppbd9y4TSuF75HSjxV6BA+HtPPsD/4mn1z/TvPflAlc2eKtVlSKmeKIkB8G8ZmnIU7Vh7FBC6'
    b'KI5UXQTgWrVdbLRVsNoiw1/aITYXuuDqXBdcW+SCmQizKSMMt0WNdoc7b6NX47L4Uhy3MgGUe4nuQ9Ep4iNzsnoliZ0aORhGLw81'
    b'aIzJ+GGlcf9PH0rWZfWj+lsuytLgGu/qI5v3+srZCzNC0Vpp5+960POLykVUYFwrKPBcr+fVK6aFbFdGFtlmxdUOLzXFnsbs8Dr6'
    b'4mj27LNofE5n8tOLIXk0gcJCiy4uwaUKesriwq6gHKYU1DorRbkg7rlOq8cqy4ICVzT4Se7LbuZZj1bdGsTmjmvGcmhIWRYPSHqh'
    b'23KNXtCIdv6pHrhWpcgama5WcAPtvo2zjNC1m56L4mJzxloIhwtpbUH/A+cGoVHVGy51AxZ7RXCFHZ2yHdxf+I4qxVgN49shlaQY'
    b'aWb8hbEQ42V+kgrrgrKojtxeaLjsJshLJovJ+JAZvbzUgWpw523sCOyEWSwtZyEWFgVSWOgZb3AMVTx5BsqPkQpD848Rlh9DYskL'
    b'I38MWMrpCNaoiaXXRG8i6hFqsj0bsTrVzngndQZlcJNp+ucOAfiQaKkBAG13xgfTyVNRNswOzkB9onrITO0yTTOnQh3FRgMQaFn7'
    b'bjnQLwWZ+LC4vZ9evAXOtJhB0d43RMkB9qGWPXQiOX09iR5BMpjs00El+fsW+foheX4uplNs62R/+p99CJVQC5EX+yvl44EMi6jr'
    b'2XROQTtK1w9yQUFMo1TWQJTD2XCSGiBxNC3Lnj/cSiPl2Hj1VYDNMhdjEhE1mf8y0MQ2fIs1ok3whnQKayTCLU0uhYJjDNoWROIg'
    b'OwMqSD4ogJ3x1NqlDWEQlluMNHAD+WZFNXlqRnyR27jVpzNTF9rrfBxXawGIBR4ChKKMSa4FKAbddEN+BZCbEcsxa0GVAybM5U0x'
    b'0Gk6T3rrc9pLP+4YefwRWUTMuEV9xiJUgjmZFcoYlh/rzLNsKArDDpcZTdZx5GWX/NM3W+TROU/Vnmpz8naA+Y9iXD7uY2RnbKgw'
    b'kTc4btE5ZKuXxIQ4PcZlZnSVNypmRSWz7jnhMr5XXCZepu6a8vGxtAyMiTSRsVFy+SOQ/fDprpYiw0NzfpgvhSQuy/Vkaq8HNrfZ'
    b'0jsRW0/uz7Lb2Ggv4OUSND867oNc2Z0Gy53yNSacCoc1MdVKB0M6ypx+dw0ROla13KeC5sasRkdvusw4b5o9Jkes7WSlCLSke7tK'
    b'18qn1Oq8mJNyXO6lC5JCAtBFXlF0Kyi3JRwTKE8Ayd0Kf4eW1u15mfTMg3/07Vl0MhIZpYBiKjZyY2hCIRUkd9r5jYwTIbWC9KVm'
    b'Gra1MM+kKKM2j15KQGCQEJwzN9BkBP3aUFDKphyw/yQQZHE5uQv4CCLW6EkprqdKh7BAp4yAnP/Pz1l0WsG8ZJkAw+Z4ZcFFxrSM'
    b'M7Oyit9RC7ZVAspVq+OKn0CATNlPtEaXkKBYAQQvL85mB4fR+BQaZO03qI/+yPayr9fHcREU42AYWy64gS+TUPnvE2j/WfTrB5mq'
    b'ED/PALo7B3LoA4eWHvKXFH777l/wpoeh8sBOuOINCn/goUmwAoD4bvoPjIJG7eDFJQTK6Mtj7YdPv6RX9LQpZIehd+T0Zpw9sEod'
    b'vJ//Qu9/UEsDBBQAAAAIAAAAIVxfh1+0mQQAAFYKAAAMAAAAaW5mZXJlbmNlLmpzpVZLb9tGEL77V4x1CEibkV89WVGCHpIeiqZG'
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
    b'aHwqvJH13bN9LPvFqJztw5//AVBLAwQUAAAACAAAACFck+gzIlsMAACTIgAADwAAAHByZXNlbnRhdGlvbi5qc51aX28bxxF/L9Dv'
    b'sLoAwl1EnqUGbWwxJ8EJLDRo3QR2gKIV9LDiLcmrjnfs7VISIwpwW6UwbAdwAzt1AilwGrdNiz64sRuoQD5NHsXTd+jM/rnbO5KS'
    b'0YdY5O7s7Pyf3yzjuh4J1sjBD39AiDPkjHCRRW3htHChnSZckDBtB/DfsM8S4ZsPN2KGfxpkeyhEmpQEXWb23h69G7pOZxjHvJ0x'
    b'ljRF2u3GzPEayFhkacznHwOKMBIRCOB4UpaoQ9wFdRkZj8mCYeGRjIlhllgC06FI+1RE7QD+bfdusjCiruP2o6S5F4Wit3pteXmw'
    b'7xGahESu9ljU7YnVH1vLaRaBLBQlWI1hhbfpgHlaFm2XiA9iOtoABasX6Y1mPw3Zaqm/OR0zQTo0jrdpeyeAD5w1CG/3WDiMWWgW'
    b'oiRk+8FygwwythulQ/4+7bLAccB2wywD0YLNrQbp02wHzmxuWWIlcGvAWczaIs2CtcLCvx2ybHRbr7uGwFZoAFdkpUtAaCqY9orr'
    b'hNEuKKCI/CgMnE4kmvKb01KLvSgMWRKIbMj0CmfiuoCAAr8x1wF3MafhdLN0OABWs0hoFtFmTLdZDITnnz2a/OMlmdz/Oj8+mnx5'
    b'TCYvXp6dPq84Ac0zV2QVLhBwCdsXl1OJSMRsLhkf0ERfjZf6YjRgATJWnwybltqE9XcgQtFRzvd/fOi0FGV1+RNNfYEN8pOX+dMj'
    b'okwB10s2F9BP7j/LTx6U9FKnmQeiXXTGII0jwYxe0iN0MGBJ6KJkyiTSfF5rbq4OWNZJsz5N2kwGhOP52wxWmCsZ2u7qUb5RJETg'
    b'esHa2ylEBU3cgnuZMPoSTPdid49t70RiYyZNmY++zEfG8Wq8vDNM2pjKhMKfXfY+TRjUPVn0iK4fZE6iOK/tpdkOOL/NyBrxUSNQ'
    b'MmGrSSrcTRXyWya1DyuXZQzsfhNSlJeXqYz1wTo3aLvnsjhYY7GfsX66yywXhVTQJo+jkDXTfiQcz2tVc716E0p1mwnuomTFXcrk'
    b'4K2AB2u4U68BHlaQZITb17OMjvxOlvbdacrrcQzESkXDFlQLXBl1Dd/3sehw8KZ7oJbk91X5r9+JYsEyVzvaOzR8+F4ETlLXRWEh'
    b'NVxAoQ9NR9Wq2S9ctglCuM7kn19PPj4l5w8e5k8fk/OTh5O/HTmNLm69hiU4bnbidA9M2LDIJy+OSH7078m9v2pSn7chYpucSYsC'
    b'9VarJk8G5b0ttCyltMYgUTIYCh4oZuqL47XmyJx/+qfJt3dJ/uRufvqlkQBTBu5Cb6NN0TUoF0ZB1tRVE1YHMmqQDUROLVh7bwCJ'
    b'VWWWHJJ/8dHkKWipRGqw2FbtsKojTWg84hGfoST2X2VTJG1CU4LAb2Oup1AuPJu0ruvT4/NP7qLBz765k38LZfy/R2f/eWi0lqna'
    b'3E5pFhY+yu8fn//5CVEnoZg9zk9OCyvJcDL20IuDLA2H4JztLN3j0JFsHS0tja9QZOMp2uxAs42SLgmZoFHMN3F3q+I7VF6pqTWz'
    b'0gXXp9NFMjZGgsKxKTM60kkN3BuWE3EPPsKR27grfTQvcuaFL7DGPsQLG54/Pj57cZR/doecPT/Oj55ahHEENUVS2k5Tlv/qu/zz'
    b'R9Bp7+R3n+Dh/Mmz/PnX1uEORR25c0EYxVFySc6ePb+T/+F3JP/9v2RAnHwHDj578R16PP/0pbktTppcyIZidPro4/zes/N7p6SS'
    b'9BZ9OhQQ5mUgqQiCJAMyvADww+TLE+sANPmQF3EEC72Ig34jAIU0nLFe0TtkHTqMxarRzewczizRUQJ4Qta7Bhqbl4VaQzpc1BwU'
    b'/rtJRQ8SZN9dbqiPUeLKHdSO+zFLuqLXXKmX5l66B8hkj0BLcJFwU57Z0lW6QQB8Vvb9TkyhUQ1kv8ZW0WWa1jCGE5WedRB13AW8'
    b'x4eO7mK8HkAcV2FGvYc1HMd0MX8w5MjIax0eVmWX7SOwhZYrUMeIs6R0X1rx4OsV+G4ZwZit4yrEY9XAhSCQPDwytaU29FkJxQBE'
    b'0G3E4coBQbCsINfUesUBhoMNgyWQLzagx7VjyvnPIYp8GgJqUpbBI2GJHiohAwD7Fk4gbq2jQ5ew0Ox2Go4Qkr2dDmUZeyfGyeUW'
    b'0LhV03bSVNj4vtY6oJrRPpYqRQeF/VWYqtGpDFSUzVeLDcUIBARg3G/KHZEOGoUAgODSGGpFV4M4vfBTeXptDywN8RUlCcvUElkn'
    b'r3aWrJJlI6ZOTXeaXfMND6KokHylocSeheRgMP51CrV+l8bDEl9VXcDFCILrQyALJNla4F+7dg1kdhyQ5zakRdLVDGbcAL6+LQFt'
    b'6ezaTFj1JQ6dFTDtQl6z/UEctSMR4PZ4bIbMykmWqDguhmSDlcdjc7xVqGfFrBreYYjrvgENE7JZMzJ2VuPPrEkD8opzCPKGtoG5'
    b'pla1dOuW4/QMKE8WF8nCBUNCZXvOlFC5DwZ6tHxgxAFPucZi6DUzff79i/zbZ+T8Mcxhx+hJS04k21hZwdE0/8tHk68e4D70nKP8'
    b'm5f6uF736htOWbC05aoVS0vnkelds1cEeDllzBjEy+eCVi1q6/lfjDZ+pTStW0Gg5pRZtYsUObJSdSsyDOyxq1R8QYfQeLwg5xbr'
    b'Iad4ytGA9D0EbDNGmFfAb4rRDhsFetJYmjHhTMPadYlr151yaRX615JrS7ReIDdDNB47jqWh/XgDTgUh7DFHF3NU+l3ZVbSA0F1q'
    b'SFxGt30zLtjMofrQTPBfRqLn1s56JQRbJ5eOebMMCpDHxyUppGz/xpIWdjUWAOFtwazbV0nRKEn1WQvsUmyo/mpZZS1YBsGtBWB0'
    b'uQNVEGjYDaCwnfZZU40OEBrAcAWbhA3XpMPKlvuWf/Xqm1Pewq4fVKftUvKOa4GCtRWvhvkk5KveiE+BdAD1BwqysQ3ALFeuC8H6'
    b'AwEARH9666r5tLQ0HUYodVCKb0sl91Q78rYB7+4Um+buogn6b/5EIU0YmUEOvf+65PD6yvLysndF/ltwMFmvKSv36rW3AuBaubi0'
    b't+7Kqnn/yqt8/SAF2Ls8q1mazlj2SglHTb/0DsrWKWtgxiBWuLieRH35oruBSMctWi6g0Bl3CDZwQxYLWrlEl1Pt5GrJugSzL0lu'
    b'jSoHCd6t5l9qK+EoIMUbu0CN1ZcBcnGdNjSrHaeBT2dSRMlAQtTLac2gcOUK+aDHMHI6Q47KglmyaB9aIn7cYUTAsCOTjAjoiIAZ'
    b'0mG3R0RK0JJRxgiFTMAnegl5fc3zZ4wN4Cgj8imleOSXSwgCQDaWkd8MIVwhbEIiPYlqE9rBnT6jfIgQgdAujRLJFscQyO36YxCp'
    b'P9dcrP2Bcs1K67CBAWG/SO6A0BtypH2HZmHAkAccqCIFs+FDlQVUDB0x5RBQtYG4qPvExSOyaOOHeqWq9SlPB86PlO9bltq1Sj5f'
    b'yaoWlpKvzqhHE9iaz0kDkbkiUD5K2tLYZTXVcAoyqPqDR6vM4JZOocMqSNWTiq9Tt4Ry4zEuK4B3q75ZRbr7kTUm4bcaFxsr3qhs'
    b'az4iG5V1FvSZDz+n+E1hT4/QPRopqfw2WKPgVtZMBqaRVWbWU3b1Mc6VJiqY4peCq/12JFkWxpfVsHi0se6bq1jlWshxgLukJCIw'
    b'PadJl2NpwCzX2LhFIsFJupcg7NKtu6BJMI9jokt9ydwAXfkjjDM5fYCvQp8/z5/eITZwzk/uSCEmTx5O7j0iN3i7hN/nj5/kR6f5'
    b'5498p9RStxzIYrCjFYjSFofVUcvUX/WnsMp0zINeIH0CU5CuF+gRWSEQaAJ+uyF/MHQWF4scuCAFDi+/UP922phVn1Q9qVSoEoKq'
    b'TRNF6/6FkHlxsTr0YQmHSszLsc+zAmL2JDEPRZo7inekFKIhU6aTHwEgK1JPfpX4W9vqsIab6v6yytQFNizj1hQ7w8f6cWv6mEro'
    b'iw7jvTqep49D44s+rJDPJYWBvjebezmtz6/cljJW+XgV+rIbFr91zf9lviDRDQ8fEm9JHd/bhtzfhSuqXeDSkMJG+X8/Ci2t4PFf'
    b'DPvbcPG8F5nxeMVbQxQ6nel+qqR2C71KtW4O1f8BUCiWAejJQm5rp5d8DgOG/hKsqb86FyGu5Vi+uLigxvPCBBUySL7Kd5iv4OSs'
    b'/3/ilbRoHPDhtoBzq5gbjXYvikN0gPpKzRsNr33fkCPS6qaj3hCchoNp6GwdXhLlcUrDmfnUAWWh7OAz+8iHvE7ckqiixqHnqp9r'
    b'/wdQSwMEFAAAAAgAAAAhXADiUZzbIAAAAFcAAA0AAABwcm9kdWN0aW9uLmpzjXxtkxxFcvD3i7j/UDRx3hlN72y/zZt2ZxWA4U5x'
    b'6CAQ8YTtjQmip7tmp08900N3z2oHrAj5EITOQHCc0SHukWQR5nxg82ENAuQw/mL/k/u4M/sfnJlV3V3dMyu4ODTdVZVZWVn5XtW7'
    b'c4GtfvPl6tt79HP/0dk/PGKrd++tPj5p4u/Zx3fZ6uG9s9/fXt2/y84+vAdtbHX73urWveWf38MRy9/cXf7rl6u7n60+/h1b/vnB'
    b'6tsTtrr18Oyt+2d37i3f/azJLuz89Ce1Wp3199mbP/0JY9o84SxJ48BLtd2f/gSbvGiapGw2dhOesD470E4f3z67e4ct3/33swd3'
    b'NZ1pq2+/WD28hU/Lt357evIP1Pbd50A4PX3y+PTRzdOvbsIitMFugdKfx24aRFNE2jIMnbVb2T8t/KfbMtThyYxz/6UZQhAdps4s'
    b'GKkzszQsdKeSztUfPgTeEFnf3l7+829Lk4+4m85j/ku+EIOfdeOYh6+9yiczHlPXayaCXnGPX7s8/TX3cN7XXo55kkDfes9VpA6b'
    b'n1t4IX/t1WDCN833ojvkoZhxeXKy/GfY0LufLz8g5q2+ubd872a+5XfuLB/+aUP7O+9n41WhOD25VZpvEvk8/JU7IV68yfz0ItNO'
    b'vzpZPbyDQvHlI0AQj6Bt+eDe8v3Pzj74cvnw9uofPzv7x8fQMwln0HXlxZc1dqO0A2GQFjhjd+pHE8Tx7ucodg9ugRwCdLJIUj6B'
    b'rfVwzq9vnb3zDbamuNujgPvQunr8zdknH5WxB5NZgXvC3SmMO/vgt6ffPTw9+T0Sxf2AGleffbi684loTGPO11cWBlPuxjgUhP3u'
    b'nbM/vnf63U0xG863s8NedmM3DHnIZnEkt5Bd43yWMH7E4wWbT4OUwfpYOuYwiXvEAechcDX08RdGY0cC9DI/dq9j2wwlr4n4R/Op'
    b'wIhdV1xvDOSAjpGC5fok5oXF1o71hf4GqeBB22kcNxYXmm1Dt3rO9vGFpuV0sMExtt+40OyZYotzJFEwTZFhXhTFfoIoxFNz4s5q'
    b'M3yX89SazeasTs3T/v60mUYvBMfcr5n1evPXgKWm6Vr+yLR6aZqR64ltEY2MDcEWXDzQnjYNy7ZtAH3aGJoti57MLrQ5+GT3Wkbb'
    b'0QZ6BnYURCFPEdBu2abTxUGWaXK7TcMNq22P8KlndM1hTwEEeeIhwZmO3erQNJ7Vs4eEoW07Dk3Y4T3H9RS4lLsEZlkwggabjjUU'
    b'08G0PcciMGfoea4C5rvxNVpeG5Zi0mDDdC2i17SyNsdsOe0SlcHhVMznGB234xJxttNrCb6MWt22QfP1uM0BUMDdkKzOhWYWhYua'
    b'2EadjYIwJN2JrnGdXQ/8dNw368VOxBysypRt7SHUIUGjSPS1rYZ4kpjqjS2NkGEP/uK7QIst4qlo2xYzQQ89QMfO/pYk9EaF3utB'
    b'zDN6vSiMYl2SqfNj0Jy+pp1HL6rpjyB4Gk25SixN8iRa2VaDpm5snU/1MDoWiqdf1319rIO94nHghgqtQvgP0mimJ4HPdT71de4f'
    b'8gGoAqnEQQY00Nnf9I8b1/W/7S8avv53/Tca493KkmlbDw5wzr8b6Ad/k//+Lf0e0+9Ax9lwknojg2cZaHmo+H1DongDQAWRm2Gz'
    b'aauwxAKAzdZWP4dd6XzIgV84DHkWn8+vmQs6nvJNPIrBTPZrbqqDPs+SvmWQ0Xsmjt1FcxRHk9qbIZ8epuOL1H9Dr72mB/X+/pvF'
    b'asQUbj+4cMVNx82XL1+wdmjwbjFG8vsA5lk0YjHQi5KaW9ffyN4TMHNufZBD3ajnj+AcXkXTDsxkIEWw4oQNeXqdc2Hz0+sRdIbj'
    b'aE7LlCY4GlGntLbcZ14Qe/PQjVkivEuzzCW3j8yoHdf1oXiCeQoaxBgvjpKkPwMGSElMjvVkMeiXTPquXC46igvJcSNZ7N6o4Amj'
    b'vtsMpj4/fmlUc5sx9+cer9Vm+uvAXJqkNqvviYfX65dmF1+vV0kZBz8Cxf45KFQFGOpSPg6MQf5oD+oNIafuQRgN9KH8dxwMdBf/'
    b'LYaaZahi18kKkZzDHjdbLdrrZhfGH5DQVlpVNHqzK+d381arNM+5NiRMpRFJxq4PxunpoeG1fEtbtyLese4peyd8fpVFW3soNiFn'
    b'3jEZumM0Zt6Cnhf4HPc1s9kuLDlN+0Tr7EGYE80zMtNjPV3oaZCGXNpqNwSv1deS1I3Tc8kGZS4TrjNgal/A9vsavGiX0uOGczE9'
    b'3nbWV3XIvNAFWdbC6bY7nUYpxf3a/t4MlJH5fe2KWCwT62Qv5q+1dNHogC9gvwCbPvXLXit3BNHM9YIU+NRsd0teY2f/R3DUarYK'
    b'jmY4ATIF9WcElhIYQaUEhV2wEm8cxdhIjID2fehH3ja29nZwyP7ezmF1ZzIrGYPTO9jaS45U5kxEsKhBqMSvPxvB5AYzWLdnMbtn'
    b'ALEQP/W1YHKoMRds6naI2URfW/7Tf0DWJROE1a3/gJAXUoRmnjHce7h89/9DCgiJIeSHd1d/vrn80/ds9S/frx68fXbn7unXD9ny'
    b'w98xmdeJtCIbTtggW8wzzVts9V+fL796iGP+8Gj5KfQoCR6DTOX0MWSZ926t/vMupZ1fP1q+9fby3duYb8KW+3yU7O8Bu8EtsMCn'
    b'ZY/dMNKQ1dtt42fE6O0OPkjPbln4MubB4TiFNwfeAAP/uTtPEkgJng3nYGZT/6/5UUCC1dds3L8dMcn+nkgHfh67fsCnaTZpDGrB'
    b'tw+hFbAl4HcZ/rNNAgCa7PZ6ELIhHuqLRqOEw+xgRLTywI7t9vhobaBZGdYecZ8Pia4yPft7+OCGVfpGIQRC24dhdH0jfWYHAlBP'
    b'TlIoQMf6QUqMDoSzwyqkQaSVSYEG2q6tPMbd2uNhGMwSoVBOqyu0yYKQmMXYYqGYQgukA5lSzeOw9nRpQXU0WJn3BYd7FdQBUNIA'
    b'dhgHPqVeIp5mtE8MMxNysUGWcuuoN5MZpl442g8Sb+zGh1i+IClIpMsdRXENLDmI17Zt7B7v9Ttd+Gn0rW5dqGFzNk/GtdyBbIOb'
    b'MCg0MulpQLmJ0wZm6812S98qmA35w1bu6LJ5Fn3AsLvY65v4A/M4m+YBWsCS4jydrkVPP3YeYUCIK33AYxq6aXV1dHT0mz07HR2S'
    b'HXq2DbN4th3dNDv03DJ6xbON4w16bned/LljA6zREs9tWz5ne1ddF1Gl5zteqFhd09vqiiyTpAPUs5APtAJ1WGgubOwHcZrNTl1X'
    b'Rz3t+6POCLJIS98qzKqQpO0EgrhZecdYTdpjjOAOCAlGJuLBzh5a2UMne+gNBuAsN/t2EZcprPkxbt0u3PrTPc/HYlLu6SC7pjy7'
    b'kvCYTTRPW/XdG7kivTqOOWexGyQQgk6i+TSlyoQLMWxWzMASBnTOAu7xrQR8tMeDIxwFizniiyhurm0t5koOcNTUrW5P77VBCHQN'
    b'k2QNwlfosw0DtAa6zR78a9jV/lbWb1mm3nP0Xtarqo7g5THtQ6tl6+2OBSwuehbUY/b0Vm9Qr1KHUQlM2ta7ut3WNaoXFOirS+mh'
    b'yugOLAkIa3X1dYjCZrQMG2xGu9tGk2Fam02Gaestk0xGu4tPqMots2t1hyii9iZCJKzTA6619ZZNateVzwjf6Q5HXg/hLSniYjTO'
    b'YOFoWIV4xtE9l7f9kRhdLwzrSzOOgXecgh2dAMsTaUKTmax5vT7ncxQYaI6hz52CnLBg4oIZnXAXS50TdEn+PFbKX5slpG33BCN0'
    b'5Gjb0TUsv0gRwM62dW4niBTwATbFdPS2sWFD1jnXtlvILdPoIjPgpd2iF+RG1+fuqANGoOnUFdelRlqJ504xXpP5MZEAFtDoEba2'
    b'wKa8iB0So+QOOV3f4lR4anPf5m2NEoktivmUPXg14GwI/g0VbIolvxFW3kgfJ9GRrBxCngl7E9H25G7NwwqJz8/RSPAVyG9kXAfU'
    b'pYeUZWyTaknyhA6hDWvQW7omKnBKf8fc2L+umEL9rBZAlNWPKgM2UOGA0i50x0auF4RUutE6qP0b9pcgHHBfTq8L/+mwOFxZiXQH'
    b'vVlbt0mR2x2923oSxsrOh5Daw9YLHnRgR3u6TTarbeqdboWHLbASju6g7dJbBkpCQUkmWVIiaWxbdzroZuG5Y5SeIeiSL1a7/AKj'
    b'UJ48xzU5Rx1WpFbwD8yuA44bCMCt3miuStsEStYpWc83qN1p67016wk5LNKBaV3Fa6mCvCZ8JG9yA1p616nwDSz9j+Ybygw5DmQJ'
    b'vHSc8osjLKpnuK0RWcTWeVrtuUcQX6Be57gt3QLTYxA2MPpAiiOfWyg38hllSNgO3nH9EdhtZ4Mq58c9oLkpBA+owy7z5ql73V2g'
    b'ksc8hFVBTutCuhIGkHyzxIv5dRo55lgKY29AYppsVmnLRmEEZbHQXAIXWmU/Cx0mCUxP/v98v2W3wG11Oui12pudFmxMpy2cVk95'
    b'snrChDq9lushs43WuX6atNlubfLHtkV7aulgme0f1ndQQwv+QwEnJ5ALk1AA7LN6VtZv5O5D9EIPmhjRm/uWcsCM+3HcPxjsUtSH'
    b'TJr2jd0phOkO/DQaeTjn9qc70HbBymuMprFL0ILeg26vMb0AjhbINRvdZqtUYuzYRZOsMuYB2vkmCWUkl1qaC316ZzjiJm5Bu1UV'
    b'xupOdMGkIL/BkFtg1i0H/usYGyz1sX7csHM+oyWu2vxzqYw5LEjRLQvdIphM0iejK58pdrH4CINwe4MOveB6HAuk42g247Eu1IVQ'
    b's6MgCYYQJqdjCLIPx+QMI4xg4mDSVPcSIlsIgA8OMBnBVZOZNWFRpZeOmb0YrexloDPwwdcQFpQNQsAeCr5pl59b2bOVPW9IeFDO'
    b'JZIuhcT4f7OQXBFZEKlYThQPYNVw/vxXRG+W49jilKjnehZEfYV9U7HYGRZDQhs5NsRi+pbn0NFUt9UbuTyjgWDEyVzPpsOzoedx'
    b'ES061ZmAWeAOkVnEAPAYpReQL/kCw+QLJa5my8PEFeNemBvWYq4ZpQD0Ldgzu7sBaJtUtuM+RH2NWvCzVv1CR1/0badBqkOlgFqw'
    b'A83d3aq7omgfAoTgZ3a/3zcu4cmf1xn62kWYHpLXbgeluciKXoijabpNFX1vjMWE1L3GE8ZlqT4F8WIwQkRffnQdCIu5O3lCRiR5'
    b'ZQMR4EWklwcrCrYOY3MHtAGyenpuoWbYImbHZwgh6dnBgMMRY2wMjbvyuUWpiYwJLNOGsIBODbtue9hFvq7HHRBdQajUJUwQCNtg'
    b'dLMZuuK5ZcBGAiFCP7uu53qVbEHsB/Gizw4ODN2g6kRb3wZLjhvegxZBIJhY7EK3iXWLH7IbiFPbh6Y0dqcJSMOkr9Ejhr21bWDC'
    b'ttVz6rllwfG44A7vohEBR6w2c3NEtgVpF9blvDglK32bwHJMFhwMdDtoCbRSZRS56zq9jt9W9C4DtiFisDAegS1xKFuU919Ij3o9'
    b'b2RsgGo7PRGbw3RdPMsHKLU+Ko6B/a7vbwDG/LSNeSCELRjjQhAgiq8Ma67vfCqAPcPvbjTa2t5OcnS4n5/hZ8cvNEIc8Mu+G8p1'
    b'EVF4hq0v3VmgCxM4CvWX6gk689JjGDad48G0C9HQkTjrCxOuYyazwMwlb0iDCYQ8YvhuhojuEkHjtgkDIsxN+8wAZCGP6TYDPE9B'
    b'StzwOZxRNARJMufKe8y96IjHoL75XCN3HqbZazFZFIkLNwdg+w/QAXjzOImQKBByZgwErtjPFzUOEgjuFjgAOiEDC8T1B3wj0p/H'
    b'M0FJxcQNpmLFRj5lzCGtBjfgv+LSQSgsM/HG3J+HahM4NkymnwndeKJySGzIIcelJDwEG4XE7gv2NwFzvLgqm2tZf12BnM3pVknW'
    b'pbMjN5xzccUL0RZATTyjeA4sHyeu0rjd/JZMfoSUgADNivsrE7kJfuTNsTjQBJzPh1QneHZx2a9pszjy5wS6jZXuXBCDEas9JaD/'
    b'/u/lcnw3BYamTbC3/qIuZXVXmag8AqYF0zHnWmlIAHl1/ItXr7wI3Vt7fnCkGB+sJuOpQ6kxSd1DrjFEvU072tcCP+Sbx21D3C5R'
    b'7O8lM3dayjdm4iRLPXth//Mde+XnNnvlF6CJMH5/b2ztn57cXL2VndGw5f3vV/cf7+1Ax94OIS5PTELnwh4lm2hK50l2FiTf9vcC'
    b'QBRI+mhd+dB9YXIyWsR0CWhXqMZ2IJbb0yjNuCKbqrPsEFyGhP7dYvkpbGZEGmu7QIxMyqdWkhWnX3+zeoi3CT8//fqWhujkXUO6'
    b'rFSbuhNQ7YDEd6u6PD7DGmqAJ2+SAVsNBEC/QKvdqucWD9sq9FapBP1JYcG40OE8TfHaw2IGyxcvmjJyBr7IjRcFsySo3ABa5jjw'
    b'fT7tC3nd/8sfvpU0MRCF5Qef0E3OBx/u7Qjs50yZ4QdDiyccLoTH/v7q05PVf95lq+8+x9M73NoMB7FW5TvdStxfnpys3nmf7QnN'
    b'LxiIvcAy9WYlcZ22nhgeUaswDchr7BEHneLpfz/e2xFjcl5vbRGvxVx42oU0/cDyIP7n6gIf3YZlnX3yUbGyzRK3teeKsC5fMThQ'
    b'MIASM7x40YTLw+CqJsFm8DDT7rG9f/b2++IGJFv+2+fL9x+z1d3bq8efgpbaVcXir2/UqjJ+WBQ4pNIi4X3/Lzc/+kFJLCq0a4ou'
    b'NDAzJ+rRa5lGaYX3cwql6uIZAvirbFgx034pQoHxNLCycvcw5mTq90srf6JSgYnmcW5AiYrVW/dXvznBw+icrmE+B4UE+wbsvcLX'
    b'DFJc5c23Zg1YBBEl6E17Q9djYfGjSKuskHry1Qk7mTNrArKFJ8o5M0vddD92zUiShG7ik7wZVJIY10+EMIqIb/n1LQbrBAN5evJ7'
    b'IYgV7o5dcH5osrYapSvGivXEO1RbKg8VI1llX67oZFRJVIcVBuHV2MLsZnw6Kkf8kORXLjGYVptZtrbJNhbXQExmGWPTclRbi5dN'
    b'KY7YyQZmcoKzZJTg4TWGvZLP63YfLZKQ8ycIqwz9FKOw+ube6XffMymwoBjLT+8XFiHrbp+e3HuSKZB4C1sgGzJyZTiD0Zl2UPEp'
    b'A63edH3/+SPQuhcBjEOwU9O8MPCuaToTd/ezuPsShPnzBC8bX6S2Wp4glFGDO3ky2gB1Frr4Zniy10/GQEMy6BTC6crVosQ9ouD9'
    b'V/PJEODCCNKfq8ATCBQworyc8klNiw/tJu59Uzgy5VIZBpMlvxVMvXDu86RGiOv1tSic2rO7OJBspd4YAuKdC2z56b3Vf33JMIAU'
    b't16WH9xiZ3dvrR58yVa3Hq/evovfVwgfSvdfIHD54xdndx6i/WKrB7fllxTlGz5y92DiMuuI6IF6wxqHNUnxYPDVlK4Dloivjt3A'
    b'dDADhzwXhwqrp3iRKed0acYyQ5/azFGEr1eCc7bGXxyVd9KGs9KmJudsqp6tWUyzW96c1cObqwd/Wr3zHjx9CKoGKTBdRbpzb/m7'
    b'e+zsk7unX/23wnvG5jPgNH81mCDK/OZe9pAnLes8pOpjABZ8UeUm8SaHFLarnmnaboH8OoTt0fUNqGew/jGeOukCKk+/y3lWGs3w'
    b'u5G4yLVwYpFCP9UXKWIdrAp3YxyHtQLqzLWsmmxXZyCdLLArE2ZlhHL+vquk6rtFqr6rpOq71VR9t5Kq51WISr6+W8nXN+bD5dR8'
    b't5Sa71YT+d0N6ThWRsCW1c7hOBfp73EqhE9lu8hU61n2uzGHfQqhmvF8WrzMghl5q4q6SJtAgoXLeQqrKAAEPwRP26sgw/YMVdGZ'
    b'tWRIRSWm0Lu8HPNsBEGjO6VVNUWrugJJh3Lds1olKe7/CgKbgZ80R1H8PKR4tVrg6yIjI7CDzLDIoTPY5YNgUB+IetSbMBrswTwd'
    b'X6wMpEYceUMx7HgdbBzhiRkuZw4S5/MRZi3isI2EBeQPhQT0IFzgguhbHMo36NqLL77rwTvKPhtG6bh6+RqhcbWCfFNZLfXzY3cy'
    b'C0XNR4xtjkC1a7P+/kwQXddZpeOprGfQFPeaanIPipVlswHabIYmTAjGrpYjI0hEl4/IrfCsrrq/vCqlfMhGMd81vsCdkbbolZ/b'
    b'r119/ldXX3qlKQcKki/jXe7aCEeOmgQCMga/yhQQ6ipui7g6wM+w8g/LDrJ9FH2KOIuW81DJKBqR0YdbEN9iNvsVfqsIcYvWqGWf'
    b'guUzZCDqHLLtXIopGh+I7xM/oqLLyRerd++LGYpP2WgOMTbDTm/1hoTT1riuKsJxpgkw99bBphh5sKU/YTcOAMXgUpO+N4PpNa10'
    b'cZ7MdR6zcBR9skBS0f/qrzKLXbijjXYOFOoqlmCqX6FRXSYLUZp5ZSybkt7yClzmC8TvHsT0l5iomwFPpQ+nvnPAc9+SjZWkbxxN'
    b'TqQYK3wFMCizbKq3qF6NFPEIH6HZADZhfFLbPIscmgVd5VgLI6co5WsRHA4bVD6RA0FKBCsJ5V4lOrqUfYMqE1csEWqihKL978fI'
    b'v8I/wqaWXCooJnE6q/p8cmv5L+8hiKYpJh0pLdVz0WlIqupsrTfvKw5mf8n5TNwQFGU8cLPZnUEPArlrzE2Ljx6RdB2/lZyysRuO'
    b'8PpDdmrrSh7nh3/ZHUt3GkzEB7/RSI4Bxj6TtSa1N5P5kD7oxLQQfELhnnCFOThJ0tD1rhFrcZ20ceycAaK7FOdiEQpoeO7q1Vfx'
    b'HCogohCRNge7CPYRb1/CPhQUB7AAd+qtQSk0yuAgE3MVnAgCBURqcBYwXxilaCWaFf0V/8vV/cegJHBfq3JBQSgj5Btq5bx0mvBM'
    b'GKrmM+UzzPByW4cNWSU2XzQ2NinPRWOaGwckKUChhRAtBnkriatglDKwLtCAQj6TgiYOwazXNKoTZOBgxHEIKJ3gCo2HaA9U5jyQ'
    b'tdA/+zwcK6QQgClMJVL2+0LL7n+PhdmHd1Z/volUl6LSQgvlMR4MEJaJIB9hSe70my/xW2yZgIukXEN8WK774yP8UB6ZIRFkQWrZ'
    b'c1GtD1wXEVum30vXU8qiUJAHhmHpUKSgZOv8AvXbn2YFapUHW7iQgj9PgC8K3OLTEPx8RJS6EcePAixVxjcXRfLKQ1YszmRuz8Ct'
    b'lDlKv4j/NxY+FOCn1B3e6D1lBpFnTYUzVZMCCBwqMX95U4myQZHt0ntxflsaK9IrZbBoqPi5hL++Xl3grxdiAC8Voy/TKZDIp7VG'
    b'XmrAtua0DibIv4rfgdVsXTO0+rqYEkL8wKmESh5OX/5rdGkCWeCrCp9HF7I4X8/9ryzQq+gyekZuECJ2/CWNmYGREURRNX8j40SJ'
    b'faDp5+N74ZnLLxK+l5+5elXg+8vNjyruXFbFSUAE/KVm3lYONrib0J+wKEBADOWclBHApEr49/8uX7380q+asjqfHOQMGzQlqk2M'
    b'U84DCuZNqEqiznyJlfdUzI/aIDMvhRd1WroU/s3clESW2InxMWgPWpTLfi2nnpBpm6W5IH5AlcWCWvpbHQcqsYNGTbIBtkpGSQVb'
    b'6jJQEnInzytWn31I+1m+YHGOYmXHF1VK8g65pPJ6Nsb9VVco5OFIkZjYvU7hfSlBKZKEUq0ds4QjiEGo0IEiJHYM4uAXAsgNeO2o'
    b'DmTKbTzK/36DVa/D84tYZ+Ny77Vr0fYvX1mXbMVszDmEMkCoLKeIMz9cTJzTXAdxhHi0FJII+GiYYGnYp+sJAlWWuFZorkKGkNb3'
    b'Gd3vmgRT/E4mw1XHWxeH47zXPS715njwdoW8Rq9Uksqz5H8UI6eOjkKOdPbr8oZJw73OaDD1G2bJLtKAdhbVxmxSLMRYjVp7O59U'
    b'fMre+HX9glV8EZsNXxDzYcH7xJRLzDK2a0fb+GncBbOzU8M+eoNNNM01cG/i0x/9yEgEZRA27QrQplKOHlaBlisA8MZxQwPdWih/'
    b'CKRRg3b8mveKhgjHTVMrKUHpK3m0TIUkl05iBlv1Sijna7rYlOLvi5wTnQH/qTBTdmpSTAflmySZ8ApG454RdMXjaSKmOLtzd/nF'
    b'I6acqlEedvr192zTUerpVyfQBT3yzyotf/dF9gXrrpyGgl4s8WK9t4aHPHwySxcYosooIJOS6ngRt5ZA1IExB+Pq8efGQehDJIuK'
    b'sKanFaODgOqNHC/Gq+byUg7wPzhSixgwuBSyi5NHsqoaa4DDzH0lfrSZuV86MEcPXEZUdUZxc5M72uCJzndCEnMWaJTjC/A16/bs'
    b'CWunE068Rw7GDIx4+oShQ7puLgg9Hx8EqgoP1kMsNbLaEFSBf8OCrFBadHAb0voCvSS6GsU1z3FddcUPoltUjmNgVVVCZSlCawg3'
    b'XN4YdMSlaTT2l3d+zyTyDEZu7KBCNu2fO8N9rQGHdLkMXVRIc0uKw3I7sLlyVSxOBiN5GC5xCDpkZx5DlN5B6uTasmZaIa0J/2rU'
    b'u98Q28EkfIbPmwnxxlGU8JcFgmoZLcXvjsVRBiaD4L2VM5CfMYdqCzZMaMJERsniHcbRfJaXogWigbRpACAxgxfYFo8lYATKYQlT'
    b'+e9DJVRDliMOxHGJHNdoAGHYLOcqA0IUAFDrVcs8bBWYMWytRMOJONMpQF+OOe59TT3R0HGC/NQKE6FGIzvCECdLDSVkRZRiy5Sz'
    b'JDoUApPvX8xJyU4ZZAO90Ex4NTQILyqYdDa9SPMqUeBFcbRwQ/Ex6tzV8ylBhBycGej5NBkHozyIVFCVvRX4/XY9h5pF5QMmkqK6'
    b'IkPAHVH3UAqDkmNVOcUTH/oTdOVDxKdyyVRri/t9kR6JwuMl1gVBs9W6W3ZER3HE5oO97NsWWRw2NlJVqcVWdLjEWazHlDjdV5LD'
    b'PHY09UqFdYdZIjtQGjeSMp+OIM5LxtyvVMQlMXkAaqi3fbeBqBivrmMRsDmNrteATRfK13o3T1c6jla3JK/cZ0hqa6QVt7ufcIaZ'
    b'QSfBZI436v0ryRNOeKsXkTdXyeUfaORAIgbSBWbg8/qaWela9BqjIKYgTJVTaogaslPsyq2FtXPsXIqzQhYet8ozEHhcO5p/szic'
    b'r8RiSu0RBEteNBU6uW2WirlZaqtUAirRtKJqSqu6V6QfQnMVzDRrbvB+mKaq79nN58iQr5ekWLHgXECyv7d5QFMUf9VIp93ZLF2i'
    b'hlyyJAXfs0PsCv+xKRfuckUsPwJSWJkvfs/AxapcLR3oV8jPt3R98fmKc/DCc1QvCKwX+8T9KXXFmxej4lrT3N11/Vu/XFGlvEpL'
    b'fgnr/B0oHYNVmK10yZCzxPfzvj9g1YsZP3TBo3S3Q5lgw00cucIiOnhRfHTyZnETA/3vjTqN/z9QSwMEFAAAAAgAAAAhXEk8Ag4m'
    b'FgAAhFAAAAoAAABzdHlsZXMuY3NzrTzbjus4cu8L7D8ox2igPZF8dJdsYwab3QDBIphFkH1JMDgPlES1tS1LjiT3ZRr+91SRlERS'
    b'tNtnZjGXtimqWCzWvYredW07WB9//INl5W3ddk6fH+iR7qyCdM97HHacEznRbmet3MhNPW8abGiNg5nneYUY7EjV0wJGYYz4WzFa'
    b'Vw0AXPlh4IWhGDueBz4x8aMgFoNV8wxDtCyjshRD/TkbanybBFmQjxOL6ghDKdmSbMQnfycNjMUxjUsixl6qtqYDjGYwcwJZVh0C'
    b'LMssTEfEnzpKF68f26bdWV/++uefrf+q6Zv1M3z/Yltf/kL6nBQVGQf+0jZ9W5PetvCN/kRyOoI9DwPt+p2V1+R4evT905sdbvyX'
    b'VzuJT29rNqtsG0AxjFzLg7Gv3iay/trAW/aXv7VDa/2dNL31n//9xf7yM6mfzo31H+1wqHL4/m+nU02tv/+7GLH+RgGZHqY7Pe0q'
    b'vlt2pjvrhXSPjLx8yYzkz09de26K8RE74hkfp39vhgPtK0C9aRvczuWPf/jB+sjaN6evfq2ap13WdgXtHBiBR1lbvFsfR9I9Vc3O'
    b'3VvHqnFeq2I47PzUPb3t5SU7pF0NJIe/tBkeaV1Xp55aZLA898Fy7e4pI49RaIehvfXsjReu7aGDfZ1IB/OBVA9rwMrp6ImSwZY3'
    b'gJgAydvG7mlN88GumtMZ2JvRuGoOQJdhMYdYH0N7zg8OyYeqbXZH0lSnc03wy95yXmn2XA3OQE7OoXo61PDf4HC6SlhNUK0P/kys'
    b'trfyc9fD91Nb4alO83ZF1ZOspoVAY/oOAPgbTTs4pK7bV1rsW2CqanjfbcIUIBB9kYG+DU5B87ZjWO/wzGDermzzcw9i0FcA2fpo'
    b'zwOTRWBDCzi2KsTpo+ys/6U6ntpuIM2wF/Octix7kJ/ghEf8y6EqCtp8sz4A01NN3tkq81sw5eDZB98+BPbJLqunc0dnlpCeWh+v'
    b'wDpO1lHyvHum9IS7RGx3nBIVElHil1WYB3GS7vmWXw/VgHvb9PD3QEmBTCk4Eeh63HnT5la+629Buci8h6yV2J5re6m92cbrEVLV'
    b'NCBym7IjR8Casy4w8aMH2gmENid1/ui5wJ6O5Vs/CLoJ8V6v13u+TxAxRmByHloFMhACnh4oMs8uDkEiRiKWoFn2BLgKXh7osd/l'
    b'FPlk/49zP1TlO3AafAXuZWrFyejwCppq/0ROOz9m57JBasLyz/PBcCyca6DxZQ94YM9o6TDIcJivHTntQV/CFDaGQu5s3Ciixz1X'
    b'CtWvdMc1mZcAUUBVRaDKfOCPtYJIdXwaaRjgXsW+2ec2+wecMSjhYYdbI1WzL6sa1tyBQngHxVrTR29tZR2+0tC+f3TXVtW80G54'
    b'3GxDdaF+6Nrmics3CCqnbuRe5hmZ+jBxXcFHEucjyCMg0pCXmYYS8YAtyx0sRYf8wIjHaZAyEiRIgVRQYIRCjHBunq8YPrXAMyjC'
    b'HUUN9ELZgqn5sE6kKPCUXAspK++Lm821dG4eTpFJESXunikwvh5729p4ca9sZHdoX1AwpoFfSFcRB1QUar0fT+SJfhu10WxlVBA7'
    b'Ug4oAuNWv3yZt0kykFXwBfZCeh1v5hdk0aoBDTSKlSuLsnSAfB9l2x13jIH+B3hG3tv0mO3PoqSnCoaGPU1IL0B76z2zggdStK9A'
    b'ege1KYqTtQq9LKNhWCBwAOyAFempvanhGJ0C3SxNQLO6zZ/3XFDied/4Ueg0tJHnfhe5D9e2ruDiWluGh5+lebndIh5Co0nqJ41f'
    b'DpfNS0VfHdSfFQrQVW6lTXGHKkLPZeJG4euAVrD9TQDiEaB4AG5exBTWwRvNgjO0p93El5J6CWCmHbCXoxAdJUYugb+38RKDnopH'
    b'NTXqAZ8ZHV8oAAm67zHJTVFyt0vogQF4GGnQoy2DHsjQUSlqsEITLCOim2NbUPAysl47DabqJfIGE3dIpo5zBK691liHMZNkTN3U'
    b'pd5WXXD0XBZgJQdHAxuqYOWJn+ihQNNDoK+nvUUoSjhBYtfA42ZOR5cL7akDE0GLH4fujIpIIMlRWAVuGEepsn0vgnjDEziuim0J'
    b'cQFCR97u2lonvkFx47iD6nfHdDAeD5776OhY3I9XYNYko7W96YH5aupwL6ftpvEc9BETRT7wOQq45lZQiWsPV6awf8sYjPwbu0sU'
    b'DRygMJbMRpnne1RXUxKbuhZIPRLDNxFDeKavFUQujXZsqmXm1FIUGPMj5L0fyZv4jC7aXvW497pxusa3Yu+uLGmWqp2YEV1KdGBU'
    b'Du0JjY8Nf3Cx09JKqozpeVs/USglb10YCdSg04SfRrkV2rSm5TC5nv93rsBwikhnc+oqmPTuZAN+IU+o9Ke3JcpGS9MjnWksLN0n'
    b'+kfelYu7msQtoB4tbyoDz9WRHz0QBetxkLuODiew+kjXF3xcVxFRlPhptOARREKimRqPkJimEJMJCCAJmR/uVbB8ykWGMa0vQcqz'
    b'Mi4xolsxHUBfKoiwcqrYR4ng/LuJ6AsQP/XnI65sfYyH5+GLumrgPsStA/Hd/SKCBQ48AvcPznfoq/RzD5XHmZsewljUkiwStDcs'
    b'hO/tDWj44eDkpCuQndviDOtnXfvac/cUfHOIAOGpQmEkDunmXIPnuQV9sldgAyM/sNwH+EiASYmVug/r77GrWwOy6rmlC5+IRU2Y'
    b'/QlcETCIF7n2/+6YweCIhQItGa6meq7YZNVxifbSVrjftjnRDh1hAuzlFBRCN+non7qq2OP/HEAYRiBUgTXPx6bHMBoU9COE3GW3'
    b'tuZvmziCASmgQv+Qk8dHr0wmQD+QbpBRGjdqwAmdsoWq1XW46vFFsvlOhb9Bhq5643lOWQe787EPhKVVJNMza4GanHq66ykYFzJM'
    b'hnI0GoCDhZqVQQAxem/Pw66s3mihQx8Od52eYn7Ao1pGi0vAsGDXD05+qGpgPpZDYjTfoSERYQk/mQgTl773YKci1l/1tAGd4HAi'
    b'WRpgZDp4t0F5ReCPwXrKB7gP+DqmpIA9za+reMl4YNbUDqIH20NeWX8K6QYiU4rG8IL1MUagvizlOa2BE5YReoXZXzbEP9E9avqy'
    b'hpCM58z2EofctrZG537lp4EfRrphTfxoMqwRjcqQMQGePvOhhe7ClPRa3cNul1EQGvpJRM5Cb5AIpBSIhSt2IfKtXfuErrdi7nVt'
    b'u+XK1s/9MIztVZAEYRSv97+CSBb0DWJ9Fa87PHoSb6MiHrddunTL3febQO5LQHRcdlAoucoT+5USWOF9gTkvOyxCc/SeVllG3JLG'
    b'sXYiRt8kjbZJFjBdRIG7c6HgDCppf78a9lC52ptE08XBqIrRaxfq2GdhcoxhMgvCBXbMzTSbSGHu+BQFCkuTRZPVQ8eWFg6c0rke'
    b'7JES5+6F6qp2NU1Gh652Jr9mKjbc0vVLwxbegPmTVVTmFCC3Qhl4WAjtDkMcSyHh5AVgkujWntj6mrb6zPObaD5yrZpaubFaMZgt'
    b'i9F0XAeylC5r9+XWG4V0dpLRYfKn+p6uCGtfUKbhb3M+UpCDHWjrcw2KBr73N1b6pSADETzmcBH68UvpfZkSlisS0bwkyJJdm9+R'
    b'Dfs+BtDhomMiTkdkO4N50gjaeabv9oqJgvPuiAwBTqjpE21AZNpXJefkmf1qE1ij3r+RkmSRx+QYocuCZsXVg5GC9AcKViotthkp'
    b'WCQiYz+Tk8NWKZCI7AB7Q+Qq71FmEPGLTViKf6nNx/iAmXpr+t+ew3BGKR3lp5tU/CfulrfQKWCI7+HTzUiXocqfe+uDoQoY7jy1'
    b'GsQyTEXVcR9+x/H9hOW0nO1yNZgO8YmMtztPIh0lAh++2s7fS9gtXR4BQhRCMNXrhS8H24tcZijURFHoo6FfCSMmtLzKFJKDNFIV'
    b'P09+lChhLsCcCHprZQUmlNWpX1hmzaFliSVVGHIwa4/Hi6WiZzpvGbdnffDR3SoIQz/y9vzrmEsavyKDk64DZH0r0AVrhsH5X4Ox'
    b'8ZdQQiuUzD/bB1dVTH39WAzf7KsP8wYrsI6DKAgllrjUp9tbELtSf6csMpIkt9451if9pTwkAXO3VkwfyZvnwjLNXatU8CGcFAP4'
    b'1j9aUCiMPebjeFOEYmJCRS5uS4Bk97haXY2QhRpSIUuWR0TXEgDHmxXzrHft1fz9HiOBGgY1ZmoCpuQK4jGC+8zSyQioiehxBdDz'
    b'EOIsa4W3qqBjxku8/712YvupmdAbDmZGYefUNuWZRXEioDYEy8G8Biu4OSFbQwSHU3X+X5HY6/toqS+LmkStqC555BPT4N8biS8X'
    b'Zx00iIJQHA+qM+1qdipV0cM5RrAFl+n2POTtEeMpEdT4D6Y4cxskGGfeqvRgojrzY6VkszXS6s6NF0oVHxOOrIAih69jvEfTMuQK'
    b'yASFGTilD8NhaSNWnvn84MxgIaR/VEj443D6Zmsjzbe1mtf1PD/ycy0njMFvRO9dplwsUy6W8VPfhaPQMtokjMLkd+5mPBIBcxvT'
    b'mJLfiboGsywLN2PRWHuiaKfRDok0jqKrva+ON+l+0YuB2UCJEsz2m45YLuW4c4VHE1m9fQpA0o6pcPZk+jo2RIHDR49GzMdA3lTJ'
    b'WskTHeyBa5/kVqMtpj4jlhpmFS3hCG3dl8O0D0wqW76xBLMKSJjFgep85eh8aQKtZ+KF9jehB5YAoBVde1IZz/XdxAuz4tquMOJB'
    b'MvwTEtruHNKODV5CWIUjiOlf0Ot62ADvuqPFQCAsg6Wdu5YZiJZQf1ISAp9nVyJMUAIkJbvij7kVPCy2oXuDelZxcw2bxdh9ctCZ'
    b'5vOv5EHmWNoERo7FR2eb+xSkeX890I55zGK6051raswZyJNgCA51OPOCCMOhJMeqft8ZNHrhYbcvr7bRouJFC54O/+21BR9lyPa3'
    b'D+u5OWVRTMA1v7+0pNVzYlGwYG0kzJvWS/y3O2vGQr7WUzCyLa+g+2Nd7N72AXP8uCyn4OrRFdiiN1YCvqxGb+XacMgd3e8poS08'
    b'C9dLfSaEPbxIZerdYAHeBvzo2wov8KP3mevoXjt/voyoHi9KPPJDTN2MDphQQ/FCMc3bX/aiylSQtNBIfr6WFBYInaUmdk2l1TvE'
    b'gmU9kBxIjURtaAgmY7DKoyKgvoaOaKBmy2CWYOd/9b4yhSP++KbYPZKzn1o7BskRdWOvh7wwaABtZe+rP6mNuNyWpah3hMt6xyKv'
    b'aAbeHwlWdEwKbVMdT2eWUmSdtXKHRaTZzzHdr6aIhEqkIECDVDTqMcx9ZyUGppcWRmvslxH6kGkljMNHWEvCmRz5PKCRbve3y3q0'
    b'or/29/boz036QWJ72EvtR/bGi9Q2/cR/WE/N+Q2t1/quNBeRVPW3qxvFOxtrzdENtwFs8zdg7YWJnbp27P8GpK2xoZAFKqKfMGXd'
    b'iiEQMkRCfvU2vn/fJQ7pusaVzmuFCgpp1pOdGL2ETWfMYN/hZUmZ3oTpnftaNcb1VNdec0F24NNaWHXXK5Kz2bVOwtKcKzDBoM2G'
    b'd4zdBqqkuoMrcZzWuRDpsCedqnSkrYTNYzN5y/qnOUnPXLEV4LeMcoYGd9nI0RT+iUSDwexYaC4uVg9WfMKRwAamRCjT5Uo04LJG'
    b'gj7v2rrOyCwdbhTExOJ9ZfG8Hs97LjpMlz4Sb3fXKtciWpmz7zNgWFeD+7kfcjMMIIxio5ciLR+FCxs2o8F8IPAc5GUYItznuREk'
    b'OlMFeIYmvEHuU2EmfKQ8Wuf497k7LsUS/mKtK31qYRwnxWKyuWQu+1SBHwW+rjnT1N0men2a97D7QehFQSAtdaiG0Qs+Vn0/fm7O'
    b'x+yeGE9qePBd4z0GZam5NpeUXhlepJWnR3kKW0wvGiKL0po5IsKGY2ODxITCmP+Ud23MiRo7942JUoHb3GPwW/v7WRNBmJA4zyJ3'
    b'xlpF8XaDq+QnZBloI09eQ9wcUxsrzeriStASK22/hgbN77qnlEhOS3Jf++mifVURusKLfO8O82bqljZtJpu5MgYPenRKt0KeNB4z'
    b'QDCK8Jjw3FIX/Fwl5+d5RaDn/BI3yrbx5V7wmWqphQPLijFTuPd7r4Sky7zNWOvV49VrTfaz6QCf/TI2AC+ZEdsc9KZmOfE3p+X5'
    b'6aYi2Yt4fH8fI6tx2kH6sNYrz3MjY8ruvqBDGIw9L2y10wG9QUMLmaQkvSjVeBa4gNDYIL6hH7lRbuB4rf9MW9/g6yzWlxKQfuhO'
    b'zVDLCu3C29EWK6unnJx4Mujqra+UtdVjW5E7x6NBGAZhoVCidEuP5sV2tsOij1IlgXbensR3vBtk8g9YOlkyVGP8r05Wr/mwfMzk'
    b'ropoAHkM725HShgqdGLEVaJ8Msskm7Ti97Bjgk2zcvYrxGo8uonTyDTlVm/2RFHf1ONxM4kRLuh7I7I25t61SD0jxROYBRBMW3w+'
    b'ETT/ch9VYrID1+8rBSpL6IW6OHGXFSwVFXU3poA0ioIiSFRtnXq5Ry/KLq4F8CMYPwmTKNFqbn4csNYDJTaS4wB4WLbt8E/Kuus5'
    b'jqI6Lk5uOg2W1sa6hILGdEl9BZvPaKIa1NS9jPOu1kyu12Uum7olBSPDWeKL2BWB8J+OELGTR7B6Je16YErwlVl7mLgd7/AneFFi'
    b'zX/8Au0HZTE/3rt/HC+7w1PSVEe+PD4FP9LaeCm/RIrJiwu+/adn+s6al3prnPRRdu0RArfx4n4sXVJln1CY//eR9VNbaBTGmZ40'
    b'kXljF/bjC2JL81WnLe5WYL/jv+Ix/+CEaFyGfUlX0KcLAvNtZzbkyUNED7k5GFPv/8gpVxBMwhsIivdUBJcpanMIKRorZKvlKn2Q'
    b'3rT9+XK86gCMeu9ivLXuSz69uGYPsCaqfS5Aof4Ombl0KzokeGlLbQeXzkHtglebAThs9QqvIo48wrlI1xqnMNpUSwNgNy+VuZfF'
    b'TUGxS+m+X6yDMpQMXD1uX1ySlK9+KYfm32RFo4kEm3cx905PmjMSlUG5t/lz6yc4V7n7o93luZJ/WDTt4Iaul76u51EuonolXz+5'
    b'mDPOoL3yPTeVjvedl3TQa5BcPxGSif1LVQvtoLSSmpzKnkgfXtUckXtLc4yMgPfI52XZNWFNJAy2b1pdhKmuQVA1Oye0zcVwYVrO'
    b'bcjp9bEYtnBCZekYq3VqZ6m47n0xS9GoKlz1QviitK0tpUmV/Ga6vG1tRPvKrbz7yqXepA9VIRkrkLdFCUA7o7rmZ2US6dtBGyt1'
    b'bFJfu/bgpfK9h5lyyv0urR3N59eCL9rVIVu5JWQioUHOJytkrDGIeIMvZq7Q6reDTXwwl1Mniz1XCjREFyl9E19JyXXtFxAiVfYx'
    b'935dM+hseU2aAu7uj3I6Z7Gn4F/KQM/kCMMlK2tJ4nlykM5PP00Bmi4GcezUtNmEnzELJnfQJcvwRHYj1FzFVWPHffc5PBXpBjm4'
    b'5yekJwP0GXMhd3LTlPB0YcRvRMvuNIFL86JmfuG/OsZjF00bTgokEZ69yVwEkid8RY97Zv0tzZA06vhzM5H6khx+fqrKXaMK1zCS'
    b'BPOq/8LZajLrNxwd7SqyXKpQCHclKuJfBRl/sH+YROCH6YbPHAqpP/0l/9aO9oTXpcA3PpCXCsI7TEwovxkG//4/UEsBAhQAFAAA'
    b'AAgAAAAhXAAAAAACAAAAAAAAAAkAAAAAAAAAAAAAAIABAAAAAC5ub2pla3lsbFBLAQIUABQAAAAIAAAAIVx6wEzpMiwAABGEAAAR'
    b'AAAAAAAAAAAAAACAASkAAABhbmFseXNpcy1jYXNlcy5qc1BLAQIUABQAAAAIAAAAIVw11tXeASIAALtaAAATAAAAAAAAAAAAAACA'
    b'AYosAABhbmFseXNpcy1leHBsYWluLmpzUEsBAhQAFAAAAAgAAAAhXJezyKB5CAAAzh0AAAwAAAAAAAAAAAAAAIABvE4AAGFuYWx5'
    b'c2lzLmNzc1BLAQIUABQAAAAIAAAAIVwo3L27SgwAANIgAAALAAAAAAAAAAAAAACAAV9XAABhbmFseXNpcy5qc1BLAQIUABQAAAAI'
    b'AAAAIVxwLOTMCyEAAMptAAAGAAAAAAAAAAAAAACAAdJjAABhcHAuanNQSwECFAAUAAAACAAAACFcvbYAeJlkAAD4ZAAAFAAAAAAA'
    b'AAAAAAAAgAEBhQAAYXNzZXRzL3Nlb3VsdGVjaC5wbmdQSwECFAAUAAAACAAAACFcOPOf2ZQJAADwHAAACAAAAAAAAAAAAAAAgAHM'
    b'6QAAZmxvdy5jc3NQSwECFAAUAAAACAAAACFcb1OR72kOAABHIgAABwAAAAAAAAAAAAAAgAGG8wAAZmxvdy5qc1BLAQIUABQAAAAI'
    b'AAAAIVxehxPt6AsAALMnAAAKAAAAAAAAAAAAAACAARQCAQBpbmRleC5odG1sUEsBAhQAFAAAAAgAAAAhXF+HX7SZBAAAVgoAAAwA'
    b'AAAAAAAAAAAAAIABJA4BAGluZmVyZW5jZS5qc1BLAQIUABQAAAAIAAAAIVw2TjYg+wsAAKEpAAAIAAAAAAAAAAAAAACAAecSAQBs'
    b'aW5lLmNzc1BLAQIUABQAAAAIAAAAIVwxtJZAWAQAANgKAAAMAAAAAAAAAAAAAACAAQgfAQBwYWlyLW1hcC5jc3NQSwECFAAUAAAA'
    b'CAAAACFc5JHObIYGAAAcEwAACwAAAAAAAAAAAAAAgAGKIwEAcGFpci1tYXAuanNQSwECFAAUAAAACAAAACFcWH0rC1cLAABuLAAA'
    b'EAAAAAAAAAAAAAAAgAE5KgEAcHJlc2VudGF0aW9uLmNzc1BLAQIUABQAAAAIAAAAIVyT6DMiWwwAAJMiAAAPAAAAAAAAAAAAAACA'
    b'Ab41AQBwcmVzZW50YXRpb24uanNQSwECFAAUAAAACAAAACFcAOJRnNsgAAAAVwAADQAAAAAAAAAAAAAAgAFGQgEAcHJvZHVjdGlv'
    b'bi5qc1BLAQIUABQAAAAIAAAAIVxJPAIOJhYAAIRQAAAKAAAAAAAAAAAAAACAAUxjAQBzdHlsZXMuY3NzUEsFBgAAAAASABIAFAQA'
    b'AJp5AQAAAA=='
)

if __name__ == "__main__":
    main()
