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
    b'UEsDBBQAAAAIAAAAIVwAAAAAAgAAAAAAAAAJAAAALm5vamVreWxsAwBQSwMEFAAAAAgAAAAhXJmjWaPWFgAAhD4AABEAAABhbmFs'
    b'eXNpcy1jYXNlcy5qc61b/28bx5X/vUD/h80emuWWa0pMLj+cpKVg+M7XAI0T2NcCB0I4rMilyIbfuru043ME0DaTKpbcyI5kS46k'
    b'yji5tgNdy1iyLaNOC9yfcj9ql//DvfdmZndml5Kd4gCbWs7OvHnz5n35vDfDXM7U7JJ27ac/0TS957uaH3iNSqBP//Qn2FTptP1A'
    b'c/2K03U1WwvczwLsfgk6tRdy+NUseG636VTc3ET53ZmSbsxNLFhapY7dctf0d/Up/V2n1Z3WLX0Gn5sBPpbwcQEfDd2Ax9/2OtRu'
    b'YPs/vP9P0/piuVKfM03OR63XrgSNTltb8BrVXN11qq7nW5rXuQKfTWfebZpsDZrmuUHPa2vGTODMN13N8RrOGeph60aeHvKGXpoJ'
    b'kAj88UpGntMrtJxurm6XYGhd8yudrmvrlU5Txx55Y2YiqJcMs/CbTqOdMwwzz6bTNHzjlfA1ozjfqV6FIcgbUay4zaZPVL2SRBne'
    b'I2V6W56cExPEZEH4+KrgNxsg3KJJtC47zZ5LtKrQlb7RwKrCGeMo3UJ8wV8US8mYxnkWFdnCTFU396l7lYvU0oJG0HQt1ILAbQd+'
    b'Vsa+y4ZWmo7v2zqIuuL47pmu4wW6VnUC6TuKH2iD8NkL6EsTqttSfx/WRdMiz/RNzI4NfL6EfWUBrU7VbX7idWqNppvzem1Lazst'
    b'N+aaK3M78K6CLl9ptKudK4WL//r+f5y9cPaX/37pw0sFGOOXy/BZaLS6vcD1tM8/1/RGy1lwddA2aPe7zUbAHmm2OSZj/XPdnJuW'
    b'p7kWdC2thv+BjaC9CDPSzIVKpweLmVYEeS1m1mK9YIgyHP4Wp7T3fh50J3L4ma/Bv7a5KIuBzUsMXgBKPsx4zXNgka0pPVx+Ei1t'
    b'RTuDaHsDVuJf9QO35QSNypR+fDAYffkcGwMPWmoNtzqlR0fPR5trOqPPCLdcpw0kSed8tG72BOZf7YGC5oJO4DSty6Zdoqf8ZWvS'
    b'nOB9mm57Iainbblz2fUuN9wrudQO1ZxWo9mgBbTdK9pHoPcmV0nfvlYNgOdnw2h3PbyxEe4f6pZXgwXubIW390Zf74e7S9GtvdGt'
    b'I91qNbtT+ke//ES3Ku32lH7uwgW+IOCh42k5NhuIXuvUtHKhUJBU4tK/XLj08UVSCEt98+sPL3348QV6MxczLljHLbRzkgLN6qMv'
    b'bjOGNPBt0fZh+Oej6HFf002m9X450aVpQaxR03LvCDEU6o6fI0U2Y9EUfDegNqs8Z06rPHSZAdgZayAacWfereD0KnayvIudCvY1'
    b'sTnuGs+6wGc1C92eX89xEoLmoryJpIe+/fH8b8BkC2D4fi5RTVMxFVDST92qfdbznKuFmtdp5cSEVq5Mi+QTgcDtUkri81cvIVmb'
    b'zUdOkh7tkhhUgE/YiVwXmgqxDds2G2KmxVcr2pwmEVvwOj0YidrPnqmVaNWKZmY0SvMth0NXebxwBcqCrVrRgn4Wjj9fnCIyMC19'
    b'P9ursAYkJBR70Sz4HS/I5RxrHoQ1X2Ajzzj8QZU8ebZPnIaHtpaVYC6WNXd7aEeKMkgKjeZlgqzb1ZMkbQlqaJgnkUF7PZ2MWKi6'
    b'FL8Lzstpqo6d2yp/dw4CiddpMnL+dEZbua34NlPIQq3pBOh8anapVnijNumJ/9RTvM27fvBrB4Kdg37PRmRglwgfCOfJdsshgk63'
    b'ZM/zp1lnal6lhZjLVgnmFO4zDHJPlOKpW+8Enbcl9M54SrEn91zHh+G0pxC76o2FesY1up8BDETpsl4/UqDTY4nZguiPEqSmNV2M'
    b'Z0G9UyVwU23QvvCoF72Af1u64oz5PIoUkgXK3h8iFFralD76+qvjl7vHw7sQiNxqA5uivTvR+iY1BZ7rpuNYs9F2HQ+6DXZHG+uj'
    b'ByvHL/txxOKzMFbztq79z0tNz9OM5THczeV1LVzpR682dIkALgU3R3v3XU0eRKECRe7VdGVdMZphDoATX7SlwdPZ3ojv7EwwHdOR'
    b'zYvdGQsAvvgUFpsQGRoDsWQaKElGAkMy8xwemJeQBCxLgDlYtac6E9YUL78aSJomsdnwfQhQCEYugbfCGQuNaqy5uUbVaiDuwfbA'
    b'6wX1cmMOKb9DLV3QTWgwx1GuARis2sr+Zemy6QkGNKpmeu8E+QRkZSYB/x5cctsQGHw7RlRKRwkPtUEYPiIikkoB3oCPSCkF0yTq'
    b'CakLnxkEWDQpV2i0e+602l+CR7RXNdeBcAfDBRH4B4QQEaVGytwnsCenNMe4BPH6pJkvqqtbzMrE5+JA2CeTmlPDZ7k4d8aBD5On'
    b'YZPWeywRY8AE8QhLjjlAGyN9vldC/nziRGbvabPaGPga3V+NBlvhrTUtuncY3tvTmJfABj3PiWDaqIcv+qPB0DqtWzHupo0216Pt'
    b'o9H603B5KVzeK2i6NqXpusI3RyKKdyJGdrdGd5e00foGtj16DU9b2vGzH8KHW/BPG62sQneZdF5de17dWJ1Rhm6ypnHB5PXj4RYk'
    b'K1q0sRQdPYy2BxpzqOENQAp9mg9mZySOh30t/PKb6BU0vFgK//BV+PVAi3ZoVLQENHZAqM8TthI/qjMxa/JSM9SQQ2aCfuM/3fQq'
    b'gE8NHLuW3UK2CWTitBwUWTT8a7S+kXAjS34xHU9IMWPvwNJH8GWgoE674sLuS4NZOLNpSAHEGThnPylNyryCmgHM0qKHw+PvD/m6'
    b'w++ehLePsBlWHe080sLHv6dOw6Pjg13a3+HdaLuPe8n0nE3ASi4gvp0vxELkqaZQefrRH7clLR68xgkZSdrZ8MFWuPsSG6KN66N7'
    b'j3Bepp7h6gZCwWj91omyEgJKiwcgQ6PdaC+cbwSzBa9TAZBsYabaqKY6Xo5Rz0XqlaHdAkdWjxMYHARoNacSmb8KYAmAB5L5CPuj'
    b'/7m2aMYevGxV0EdUCpCyVwq1dmnSzExUcXoL9cBm87H4lYyrtcFFTEL6y2PQ+F5Bl3qdEOnZBPjEiKScOTd3pkAAG/T8hV5rHrhn'
    b'49DBM+f3gYk7/u1aYha8R3EO10cqDjuNOnVnlexvfQO0yIKOqs1w+oyb0+jzHkC/1k7TRxM92JPsenTrFdiwFt3cjm4MgQzq2PHB'
    b'c2pjOg/u4Pj5fvhiwBzX8PjgdbT9OusiTjBKysqFUNkaCg3/POhbgHYRmOPaSc/oDfQ4Q99Kk4Viag+49eqj9U1gQzv7q3PoOSCH'
    b'DDrnG5+51dx7IBoLuF+Nhk+YafFORFHphr4xurnE3bVwcLRuLbz1KNwlSwvvPYGIET1cecOyFzWAZa7MLed1LH6EBFFP+RzIC9GB'
    b'RDf2o8fgju/vh3/Y16KtAUDT2AkNw7Wn0LZ3fPADZoI3NrTRna3wKfihndXj5/8NHmMTacDOR/fukFcHN5rwnXI9SjJJvofmphiC'
    b'3mZvQOHj96+jg1UgfV1wg9Hm5ldE/uEQ4lgSytIY+p1TQTSkt+NRtBP8wmnWFMn5FYx6sb/wCfD5JbvwAQFIuatAlqcgvYoHKudl'
    b'chkuZ8wrbm5T2GQGhrH7AFz/0TDa69Mmrf+gzcyX4sDN5q0Dh/VOM9Gy90HLZibmS4n312AWrlgsmNzFv9HN67gXsI9sQilajGO+'
    b'7rQXXHvs1DNMHuJdrVtislT9CmibUBXQE8Qqej6XjIlXFbQpdD0CufDFa5OFDyZp53evRw+eIsR5isiEzUKdLUl+XGJxcEsEBrPE'
    b'lEm6GPTDm7JzORlwcXXlSxht70aP7xCUIf0kXLK8H26/BtUmoS7vhY+OtNHaD9EXfWHnL48kMwmH4AhXonWEahIsi9Ukz2Q+1u5T'
    b'dSkpPGThU+ywY2kHibRrKG2BkhJJQY9k2hgeJUEju4NBWxLzWJo1FoVOk75aq4wrGF1IMYMcO/bgZYxUFSM+86g2LpdmqkEpPraY'
    b'mYBvM9VqacYPvE57Ad7wGgcmBXRswdq1Gb/lNJslhmS180Ut7smqc7KFJcJBAjRuxu868lnLlfpVvQT2iqa2tQt6hUZp5NVqDC2D'
    b'mIDBJeC1ih+wBmNc2bZS70DW8CFPmG3t/7mYUcbylVKnyBalfoF1Y5FrU8tJiXHyUs66k9Z05s1Tv7oD7TRLws2YbF68k2nHjZx0'
    b'PB+SExl6ykFzweJphwP+LemO2QT4rFxxcvLnCVMTagcz1oki7OLPDNhlw1Ao93z3nOO7tjHTlXTDr8CmIBLW4EvXaQD1M55bATXS'
    b'hZ5qAIr15O1ve5B+gS3gqWROsAv8ice8gTUnxoB0+plE2ySZoNyrL7w+xt34EIR1EgkapZKziYEkx5+5jJzYvjKTIgTzeGe0syJ8'
    b'j5FXB+QN4R6MfCJcakWnYORpK4maZGnoY6PNo+PDPoKsGwBUdgfoTdJpG0kBV/4McNby1ui+wDLjpKEwSuK5/yVgLy18NYi2nhAq'
    b'PRgAZh2t7zIsCq+TmSRREzfPDuPwzULXRdpVlDfsG60KXCv9rbWFevHmifR7M6VeWo4LBroYE1l60MektY/WD8PlV8Tq9oqiDhIm'
    b'YB5cUKlxKhh9pc0R74zTHbekGcl2wvKMsfsVPnkd7fbjaseuAMMk693wEdUzwttDLfrmKIv/hY6D0+yWVGNz2v4V17O5zUGPalMy'
    b'OooiPhoQiydGNPgeIDft+YMhzEPgixTDsNgpA6Q/4D97biLCzNDwxp84+pXH8UMK5mrOFOcgbAFQJ6arzRTX/IKDXTYEkUKhwDNb'
    b'dkQrH85ZBnP3huqcfXh5rhd0ajX7rQ4cAAqnvb0pTr9SZwOsDNp9C0TcPR0KiwNkkMTZpuO1/Lci+s4bqPLQX+6Sv7BYRcfQJlC1'
    b'u2gdXTQNS5o2eVvDt6DyQpaLajCqFW127cIgL9tsnqkVDcsQhk67hUABfAUkf/hmAApLqB7Q3dNoeVs4nuU90HHJ5Ub3XoePlzCX'
    b'inY2RN57DxtmjfgkTrlOwzWqxY68yjW2WtAUKpIWakWrxnHKHHVq26W2hFjMOXMMe+HBgHtIWAYk3LyMp9yf6ZbS8QH1nTKzMSsN'
    b'B3tUrzt6CKBYi55thH/cD5+tY/p2vkiolxs/qxfKTgRc8RKC58dfgec6pDwhI04gw0bKnmwLFjHYC7/7gpLEG/vhwz4llnKShZnO'
    b'0MqEOip10UkMzkCMAm/MfSY9eOIvUvtPMEM9PngS7qwm3JM3ksRW/8cSq7nGGdwAc4fjZxBr7qxChgCBFfqAeJF/lI1wIqgYy3ua'
    b'XKNjfvFIIoVZ8wMpCYbscBDubKTXTaAgr+BG0H624jjxlIWR4ZkXdCgF23qNK4eIGb0YxrkcU5/EhQM30BYXnONaTrxhqqRIyctG'
    b'emPAmHggRdi6/BwsVjEiNDYWwaKNPeU9azbmrMQlWgZnVs4n2erT88KyBkII3KxTCBUvEaS8AjRl3AIWgGK/kJXqcO34bxDkDg5x'
    b'3xBvEddogomTEOWwXREE/373gNcUmH8426v8fQ7i4sfncFHRZn+8l4B3qH1FggnD/vGrlejBETAePtzG1cGySG8Td4dp/BD3gsL9'
    b'/mG0c4dMeWkDhZTYN/NMosrE/ADTRO4KUJ6yIyEFUzet0m7byqUGQ7kbkerNcjR2/iRyHaAQ3zmgYMqKzLwrSZQONlmDaaZunNG1'
    b'guwljlSo7do0Dd2v4BeFxE2ZMXctMiEwgQnscQ4VQOaQjvhKUvGLM2enl0MsfGaXPuMtMKd6QSme1Jst0JWyWa9QdQPALK6Ivh57'
    b'MWX8b3/NiAcumhbF3beNwcHVruunDY4a0eTkTSRfzn3GFua1qLzM8rJd+/GRXBKT45QnZWNlQ7EJIy1VdvhijvFIwhXRVdgstwmb'
    b'qq9DE9iMy2ScHDSmLE5ZrIiZGDaAVfQYKZdJZBOzEv5bZoo8kezQCROw6BftrIb/tZKpc/H5mJOX3sq1aw00AI1c5CXEMOFukZ1R'
    b'rnIfO5Mz2PpLKlykrsdATnwRDSq5IhXbZo7fhgBDwjuGiwAly/yZ+b0WNCg3pxSDaSXVYlDfX3W7roe5RM6EN3iMAkLV8zl6bhGu'
    b'bFFdSzTXsBmUOblNxXt2ZynVa1GeFzeqGZ7+Mx0LNVT2ZbmbjuTlwlO6XFLptLqO10AL5SZCIjnjel7HQwsRu8yL7BtCm+LQJDok'
    b'8fvgCFUBdz5Tq0cvff931AvS5o21U4xFMbkTY/rJwZyZjjJi2Af9hKbzRTApoQPJCrjespVimrnSR/gxbi0J0kmZFMdhsU8Iv/ud'
    b'Rtkw8w231oAAmqZSo6faaAzowz//TTraZkPYefyT478w+DrsS8BNsJ/GuXSMJuFtaZvEIlkUZAuH7OHUCMiv2aHIxlwnxCvDY8JH'
    b'Yic0mDcXOl5jodF2moAlJN200t3AdlqAOKtqt7lMwa/r/psLTza/4250oWfzTNO52ukFqBqx7rJiOhXOMblY3oN1Kx1Ecf0w9rAE'
    b'PDjiIKX4ehB926fEfXX1bXy9EX27CsBaHJEBykE8x6r6uM2DHekADd8C8ExEnbYvDjrldRBXa0OE98A0qiUEhHD3UQw/FQXFvEvM'
    b'Hp+IHb88AmUnbH5nFVIFfiYRPl6J9WZpC09DsMfdPeT5vpx48U4ks4GqagLzc1BPoYDqJHf3xikeSgCDwOj6YQL9MsBWBoFPT8if'
    b'IC9Kg1GqSSnbgTLgM4a3wT19eRet9PYGGmb0YIguy8hzXeflBQ68Ttbo9CtJi0XtgZXDpAyUQhlqo+pr2QaTPGhXaavBCb1KblUM'
    b'Mpd+xqHXTquVeHilXpzx4DwNjysSby55Dvj1j+PhXdAYseF/PoLMnZdWVTuhvckeYI5Pkilt5eVfXh5GXZArvEbupAzVRL85Ns9E'
    b'xMAOAxXtU6qNkG2BAtKC+UqP+HA0DO5JP/xnWi1M93CYdaHpLDUCF7+PcYzX0DmRCZFYsu8Ytah6DL6gnADmcrIZpLBKhRxVO85F'
    b'EYbx14KiXCUn5KwW1K34SODzzzUDr1i8INgHExmJGycelCq1Mq3ElZg2LjcztJ4uOFuphtkfVc82pt6GU4EMMpyyTeXqenCk8lxT'
    b'eZbK21aqQeK5JniWur+RZ8HyHFjiwfPw600OiQk6jyk3iWUxfWa4OeXkY3sUq2M1M6bXpxXMR5tbVBXaHXOzTpRHXmxB5k0GlFTX'
    b'OUrB4tHNJZgxenAoruoAlL+/SgqJt+6owMQkT6BKRm10RQziyoOnWvhsDUMQurtvthjx2M8dqifeY9wdQPUTk3UAb8ZJv0Awkjvp'
    b'KYr8bgcQlgvO4lo6+9GXxerOcXKMV0moCI3XZrFDWQwXpei5fD6dgiu/H1u0ypPWZArvdDs+u9CeUHPafpMuu52ru5VPs78BoWYV'
    b'38d3LxQXz5GtSCG+XQWBZ3IA7q3lihT6Q6xI/fUI65Jv8vQsk5OdPaLm5JLil3fZcVe8wHFXVAxSXuWKC9P1dF1V+H/MQPD1OLBP'
    b'WcshAp9kPVjjI9RBkfDNrl0RSDpTSSco6NjLBk5hWEy38BovooL4+yT/Dj1PF4SWUyq97B6LaWDCSp6XiOIXfgxnzIGnUWq8J6Q2'
    b'Iiix4Ca5mJzQwVmDlZ8JTRMgIUMHMIrFNWavanxVwRcgh83X0Xc/kCvYwPsu8EXs4/A6YlU8bGOTFQjWQ/ji6Dfa+BMwSJtGioP1'
    b'BUQc/JLX94DTd+ULhOsEA4FHcXlJVmSK8sO1sL8a+0ZZBfEGgQTd+OFmzBm7aFNlsG6jz264PAMwt0J+MuXksE4BEJNR55uSpiid'
    b'Np1ruhi6qRudYBM54dmR5xUFjZN2ThlJ2Vn89oydblruZfAD7Yo7xVBhPnER+aQakI/TqnytmHd6lTyVzJSfpCa/AcEKB/0iVfzo'
    b'E/stmvQzhP8DUEsDBBQAAAAIAAAAIVwDtECYVw4AAIEhAAATAAAAYW5hbHlzaXMtZXhwbGFpbi5qc51Zb1MT1xp/f2fud9hup00i'
    b'IQG1tkUWhqo4nanWsfUVk3HWZAM7Jrvp7kboWGcipN4oMEIvkaAJxWkQcOhtKqDhim/6Ve677Ml3uM9z/mx2Q9S2byC7Oec8/3/P'
    b'7zkJhyOSMiLd/uc/JEnO25pkO5aedOSz+CJpGrYjaXZSzWmSIt1SM3kNV38Da4zJMH2OxCwtl1GTWjg+8fHwiBxKxCejUnIK14Xp'
    b'sXDwx/KQ/LGazZ2Vo/Iwfs44+HEEP07ix5Acgo/f5U36PoTvPzz1+VkZ99+JTCSnEhHQCJ/SeSPp6KYh2Rk9pYUd3cloUdTU0QzH'
    b'jkhcpKU5ecuQQsO2xpanVEft19V+uk2RQ310Z19IHhmeOjXiPQ7H6ZM4D1/wE0ZC1Cd3utTIaqqdt7Qsrg5beSOa1lQQrXmaMCfe'
    b'5q/taM4yU/mkY99RpnUjZU7Hrl48df2bC5e/+frqWf+OpJnJZw1F7IulYfWXRkqbCaeVkXTspva9oohv8SkSlSYtM5+zlYmJRHQi'
    b'keCngU4xPQX7TeuCmpwKh/VUVI8oI1w9Ic5SpxWh2oSeSkww+eIUSdLTUvhyPntDs2K6Pa4buqOFYVMkwsVOoCDHyjtTE3oiEcvl'
    b'7Sn6PT/gjvjAI8M29XRpTlMt2zTCbEmXIw1IRC5wIBHLaMakM9XHXwyKF1wUqvxB92Lphx+kD7o3RIRaRj6TCYSBJrntCY2lM6oT'
    b'jgSWQAoYojxsKAfwoRYOq9Eb4GW170Z0IBI3olJa1TNXVUdTumXHjcBpds7S1NTx8+x8NjoDJ8L/vvBMPwqNnDhxEk73W8t29zIn'
    b'4HeU3utgdi5qfEl1pmL2d5YTZkeeME4IC06EB/vF50ikZwgdbcYZV5OOadnh21kzpWWitmbYpnU1b9zpimhat2xHoYtiejZnWo5q'
    b'JDUIWFQy1KymMPwJ02WxjHpDywTdbykiYQK16MmL0p2R4CZtBkDLUFFZhZ0M4h117MrIgEj4UUluvSiQZzWyukSKVUnuQ3X6ZKnV'
    b'+MndWpDIRrX9UwmeirBAIsV1sr4ktR/eb73agO/KbqPgPiyGx65EWo0CbA5IiTnmuD6jpcKnInCgO/sfUi6SpwvkwYE7X3Ln6zHp'
    b'5OlWowqnHqFoUl+W2uWKW3sDAn4ltX2QWiDrmxJ53ezskYXmQ6B54y7fDNqSWhH1azUboFix/aRIahWJ2SaNXXE3jyT3sNg6WGo/'
    b'Kvk0QDHkaaNd3mEOcB+siNWPtsmjfbe67T5reFIKElm9R1Z9J8hdeGZZWoZ53ALowtQcleUhgOismslIyYxq24oMEO1bKY+0V45A'
    b'FnmwLVlQE6E+y++6kPTHK4nMV9urFR4OtMyzu7V3JJFHy+7LUhj+YbAGohI8uT/flwYjgOwomOO6l02QQ/BB8eAx5QxNyD5Xou/X'
    b'SK0gtQ52RezvLbbLVa6BHMW8aWAGzFbc3X10W7u8Bm7BNRADUi/gQdUj92nV07oo4epS2XP+WrO1X0Bp7vyuWzuCVBJy3ZdFOAXj'
    b'0Pq9QQ69M1aXUBRf1F5YAg3YufvuszciJImosMtKo12ru+7PuxLTFGPIt5O5GpltYPhbv+/TU+a3MQVAY2YLWsk8iTq2HxyCtK5d'
    b'4Bj3ecN9tuvuQCIdE/Sq6T+eH1WhR22VuXfcRoM8hnUlCOq6Pzfhj7vZ7EiiRTJXazX3xVHMGzzswhvw7fNtUjs6fqLPMdlMDjzD'
    b'zJTc8gJYvN16XUHd23MFd7baSTBeH+iMS19doQKZnb58qYgi4gGn+UhtBuOe3BUW+eQxpdF/7doK1KS72H0G9bO71EkfCPhyFfyM'
    b'myD5QGNaveCRF9uYOvxIth28AeFslzd6uYF360BNTCRVoIbR6anvEwqvjwkPXmMUuROBDZNqTnlPXY9dO4fFy80O9TH8dywVmIUx'
    b'Oa47MctMjuWTwXKPQ9UtkcY2By+xDVqlnqIHXz2+qXedq4Y9rVmgZcqvYs7UoXcAJ0zpt+CPA1Qw3NUeRmXyyxF5vCK5ewXwH1BV'
    b'9gFBGl6Dt2UqFDYPp1Ijw0CoTWMSDqLdA7VhL4btHNCGjmjwrgyrfI2JLoZFlI96rqNnw7lxVDHUJ7I25KlMKnXwkESeLJFas4ce'
    b'NJjvVwT++RSAiAYEw9+ORzm1uM18esfPCASoToLml8EBgOE6jgYAPdUiUH3sY4/33cUGfIYe6K5X5MQE5R7pjGlaYT1+OpKAFknq'
    b'ReihsGvtiDx/I7l3a7iBPywD0rwoka0mvqsgMrzrNWxNTOgfnU50TxR6Vp3UPNZCn6L0bw/SomIdKOLbGDPwQjoNs4LgiFEksjcV'
    b'akxWnQnHYjG6C77A/0rHKWH6PqYju/86HcZtXXQlq9o3tVRHnmZZpnUJXp4z85CwwbWmpV00Tb46lqQrYuncSNcL43h7pn6wFXHC'
    b'KBM7Cpu/NfHFkPfC+NYcBwoYOIKS/85mmYEOFgiFZEBJ09IndUPN+Bbx74bE6iBLQzN9+nRZNPQug7ImsEqfVaP+QPjeR4YGuggA'
    b'hkXB7aO+EPl2eIHCNZHIkBxUmpJWL1Ic18xruZxmnVNtrWt4oHMnlQaEk8nrk7FrYKd6tPzHKzJ3n7bS345ajSUZuF2YClAUbDny'
    b'qNxeeUN+hI5dLZLDSmclJRsHu9A30Lfry7Srry+1Dn6lbLAOxAXa8R6lJ3xdpAcRopp1GDHFME+Bc5cvgwLYaUAGZbmRPhFiMII3'
    b'q/WK+/w1iGpCAdMUgXKW+1hoYRWyWKC3ch9Kos9UVWxfh03k2XAwkAgk195+QQ8eLiBvXlvxM4Pn2+5ik25HqgaWrf5Km/AcMhXo'
    b'4eCpemvvDXpB0IKKj96Q2V3yeAeZcK1IRT/YJMXf6XmBRtnh2l3x4ESAEnAWE2Q1PEgsllwUJzEIgdA6DitI6Uh90aOAbL4Q6lIy'
    b'3mqW0C734RqOAzseF2XJgqTnIRILkLnc4Y5kq9Sj0w9h+KirweKtIs0KTtJelESCcDaGbAWJU0c3llCo+oO6l1csbMC60auclJXf'
    b'tMv7vTWI/J2GzJsvOuG3JtkCkZW7EGLkEp0We6znIcC+r+V1/DB4ElJP5BjS8g2J8nt4ubJDk2Kj2T0owXc8YViusjyUyMuqu7FJ'
    b'OTKbDIFQDA4MnKAY79GUQWAMH+WQUYCz0KL2o823TXm8Jf8VEoBCKZ6FgDe1722gs6imkG/zdRieQkMhmAoBDUK9qYt3OfZuysAg'
    b'w2MNf4MueL3YvKVZt3Rt+is9q8Mw3919/2SuVEqk+ZTWX7na2iseswzTePVHdDHOZZVtf80UfOVFinVMaZ4RWwvuvzd4edJ6wzre'
    b'b70A5j5fo3XUneqe4/yh6pmDQiGaUy9XyJMFoUmz1K6Iqmr998idbQqE4NQfdV8EWnoIY/nuW1WB+agAuORu4ROuolPLvUUwBBE8'
    b'YD1sJi9hrGugY/zTKmRztcf0ILUrRbK+62FwAdML5k/IaJxCKL6t/wj14Dae0NItP/ired1qVElxAyAOIHrzeDyhhF9W6T1H5R5F'
    b'WioYQk9DeFh5DwKwkHLX8GF2Hsa4u7SDdNuCU/jTGgBxa28j6o2kdBvMmByMRQ5CcLbWwddod3sNILUJ81zQ9EByMDXdhQIplwSY'
    b'4GVHpQ4FDLvJmxWI9nvsYdOvN4xiNxVXETsees2Vet2dUMzfOwAA4b2QTqZPloChS+JqheYFZk37Lh3ycSqbhfCD0nN3xbC5XMUL'
    b'mm5b34YNrL71bM4CBFDYHb/cq0y5X2mMGVyCr3854h7G66lHr7Ekha83WocLo3K04+FcJ2u2CrSvwnEbZQr0NMSeb/9XKPDbOJq8'
    b'/GoBxnf35/0/XrUrzfbiEd9D1gq8Uun4ASeTjSXqV5aIeEsWqJjjphU6eSVqpFyk/Q7bMr3rEiiwVyQbLGrcBVC/Kw1aqNwWegTQ'
    b'r8DN3nA8F8i1jido/W7y3X77315YtKhpbYlC6CqcIr/zEnTQX0U+d7EXUEZz95E6QTvid2A8qVovGpBztOw4JjPw+/I8VWe1Qa89'
    b'dv4syiFiU4h7D6INq9KUpaUVecpxcvZQPD6lZXIxNe8ArbdvwhyRjSczZj6Fr+MnBwbPxC9cvha/ZGZSML9Oj6Vu6bZm9V+DP/bF'
    b'PCRzPK1nNDt+8dqX5/vPfzY+OPbJJ1/0f3rm/Jn+04OffNY/dmb8XP/Aqc9PffrF5+dOnT93ITblZGXJUa1JzVHk6zcyqnFThg6a'
    b'UWTDNHOaoVmSAeNRGvi0ZskjY1wzLwu5O4GDFevDcXXk7cFndyr+qPubYhe4YdJRdEEgELd33SwR9z/d5+hFEeNYO3i5AvFA0tO5'
    b'IhXdo9i5jCwFYJVXgQe87EIXL1znD2jPWiuIiz8c+9lL3y23D4vAF10sFPynGUnwoSXQJ4DB/AqPtokOmFIq7sMcOle8E3PYzkCJ'
    b'+bIdlW3fOwCXde6VBZ4ew+9gR8BE9/92IK7/y2Vo5dS983VS80O5oDUM7MEWeo3ZACl0Rgp6qzdsUHsDxlDZ7h67OK7SWGMnqBfa'
    b'aytUi5/qXd2EyedXpt7PKCXwviAgWPsAebP+Oue/0Dze6dya0rGDATlDHpxyEQW621W3x2GuIC9+/TMGs0TyG0wvm3jiVgTiIZaz'
    b'i0qYCNxfFgRu87T2p6i7ucHqZwfZ3FNuQbBJ+5kFxghXQHUtr3jyinitDh6jByziSCv5FdsPVOq/JNbTnkIVCe8FvqBzO7AtCCNL'
    b'i17c5ThCTk9Pxxx6O4wQGDOtybgDVWXpasaOTyJiqY5+S4v7Su1DZ0q3Ute1GTWby2jXVcPMqpnvr6c0h125/BUE/JaKHgfR3aVB'
    b'OcN81UPBSM95JKrdgrI3ktoQZyF9PkUDw0rn9/sLeGmrG8pt3++eUf91YjQ4z+AxdyL0Juj/UEsDBBQAAAAIAAAAIVzTnoh9WQgA'
    b'AAIeAAAMAAAAYW5hbHlzaXMuY3NzrVlbj6M2FH5faf8DalRp0g0p14SAWvV/rPpgsEms4SZwJpOO9r/32Bhjc8lmu32ZGcA+d3/n'
    b'O55NWWNS2KhCxb2jnfXx+ZNl2TZFdnstSLzxMj8NnUS9ze6oijcnBxOCxreoTEkbb/IwPZ2O4+s3WheExZssSk+5J95ndVG38Rtq'
    b'X2BF9bqFl98+f9rD4pxWmFZn6+Lt9MdGPJE3ikmVEevii+emphXrtD8tjK2PErVnWsXOROLHrW6xnbYEvcavhDQ2KoqkfiNtXtQ3'
    b'+9aiJkbV/XYhLTF3Qjgw7ZoC3eNzS3FyhpWu07zDqk3T1viaMTurYSmjddXZXVGzmJQNu4/7qrpSQlHG6rb7ihFD9ito+OMXWqIz'
    b'+eVvq3+nRNnntr42/HNzZaSFBUvyOlIQLhH8ppV9o5hdlOt9VhuavS75EDTviYxV1LxbjrW07U8L07dxc16Q9wQV9FzZlJGyizNS'
    b'gW1CXgjy8rpidkf/IbHrwqOe5+6asoJsV3X8aXUNqqwPriIGYyx/75IyuV1AkQ2fMgJu8zQ9kDC3VUhzhX2eSNl0a3plrB7UukmD'
    b'MM957ENEeIBSKBooanDG6uqCYmvj+4EbHuUHu0WYXjsRyxRlrzxlFY43rutij0j/N2maIYySglbEvhB6vrDY3XthwjMmnz0evbmv'
    b'IqAxraAqKZtEd9WZ+MLLerfyMa+zaweHsqNpQawP6YdxIvsDvpXmC6vWlU3k1VfG/eTRlhGbCJUL7DrPO4CF0ZGx8GXFDkXVF6nN'
    b'6oYX6srqSfLTos5eHy4d6s3YMehKa/Ct1EpmTYahtD9a8MOGswFvIJkQwmtZdXFLGoLYi7+DnJfo/cXZuXm73YrC9Fe1fBcRpAEP'
    b'dQYTnSu6hoOgnwB+huew8gDC1gV/RS2H6ZZ0HYENrL3y9Wb5bY5OeswO5kk6+I6PVsvvKbGnNEoz1xDrpV4YOMMBzfN8XYNws/fZ'
    b'9PZ/cUkG86kiknl0T3Aqdp7/69YyMiuBGeLPAJXjjqGWJf1em9dZVqCyeXEDvvnttvMOzfs2aaH5yW4wscjsLsKiXhjHU/4EW2N3'
    b'YROquhuZbPHWt2zgb0ahN4yxGIFO2gym7tx9wK2GmuQl/FdJMEUvY3VGAf/SUxete2uaAFPZS3xB3QsmDNGi+1o3pPp7u107QN+L'
    b't7kLfOtidGW1BR+//RczZsEbwqX5i96lv0fPMf0dgrfsi2HTQoZ3z2RRSzx3VAlcJBqq//bkSrQzCemW2yPrbPdiH3geXrlREHE2'
    b'IB78enEd59ede+TB0jBXM2LKE7lZGuglTd0Jc0AJ6KRvRJEEozgPw5GytNfenp803+Mnjcud0QnVHDnR3k5YRTRhFU7mBp6T9GQ7'
    b'49Rr2rFHb4ZqWFzcU/KhExS0pGxtqSD1irUhWv0QUkUOD4I3PzkjHB0kHPVB0rmlALDZXLCADkeRgJAnIOBCTKIVJOArtEtBrHja'
    b'7L0ThEAthZxbv+wQqmZAcB7mWcLIO+srN0UFgqlDWjKcC71E5E58IH7uJDP7QmEfd9KN5vaFoZQsZ5gfqHdviU44QwF6A9AHPWRq'
    b'OiRvmPd2/fsXsUaWZEFytl638kT0q76vHjPrY8I4+7rbasHbR8E0SY4zza2Uy+4N6WFLdyAuUAez2YUWeFGlXtraADk4wwnnyM3G'
    b'BR1raw4UA3lw8wPUi2mYH+psfe9EU1eOjuJhbQ8s9RoZ5XaES3aUMMIqMwAoTvi0NkPYb5yswO/qWsIskcUMpdcCtfy5MytbdIWs'
    b'JaQScKgZcQI80oNzVAOSeFytDi2nJ8jpMLkqHWZATUibJxjRlkAPIpnwfpj2YWDkQ7nCZv7iZNrnDA+S3a/ZOwTaUDTYaGZIz7Hr'
    b'Q46n0GPOE/4wIj+Rjdvl/qAeAjVdb7IQcOcw1cxBZTNc6Ni8ixixOo770wgQLzCWN8BvBUPZZKgj6t5FEhVrY14X7Ra36qhtEh3L'
    b'lLozb1sWmJFOpB6QuMntiGmTaQOf/q4lxGPlksa0e3oIJquUpB5KgX8MHFyF+JRhjPVqUZWwCm2HJLu2HewWB560y0rjGH6+8n60'
    b'jKcru8QNwYhgavyZrnt+uB/wezLej/ipLu8EwfrJHsdZg+VxfjSyqscYpGWQdyYDx/hINFInZSjUCFBjgcvzRqndReqMhPf6ZKW1'
    b'PcaGwzxSk1vPa2E+1yP4Zx72cK4XGHdphWcoAb99mWhovjRGrR/nNi0ZYXR/3vsACCXWHIybRbWroF8KaqhacB8td4SemWECjVN0'
    b'zRi4MWm5r/0X9figBictnANgnk0XASjzou/zzseIZBztC9R0wO/kHzPwnWbiWdAfdV/MMDOsmNise228wA+CqPdeEOiYZyKBI84o'
    b'NC/5DqKsuiMffyC5Fv89Sw67EIThpwoPCjmAGdTsOOEzYTQXk9b4LsRMFiqi7UHcjyvb8FjbJxyRwyyDPfnRbYoUtWC0ID9EpNUd'
    b'GZ9CdgEf49TdXDKHdVncRy16vcr+SlGb2dpzil5cN9idDjCEHnbD/zxADEyV9+02GVmkP0wdfb7k1bq4AQ4doDeQ8d89iWtlXdU/'
    b'cg0i2qYiUtsnuujPTHfr9yIL91HGADi9N3na7vl4KpPV/ZTI791l/e7/Z/GKXKzcsHhyGO5IkatZeOkmKArMm6A+DKvXQKKuI+3+'
    b'Rd18DOjAIctyj9qSsXlr+XMPw/3JzKTD5HJKcT19zn1sofwXmzWb6uZjqWPOn85TQ4lOAB5Hw18KhGwOGs57i8sWcFwH4UADYUO/'
    b'/P9HNAlx05KctB1MJfiawXRS1qIFVrXdf+FKth+6nA9U0bJvlABOBLDH2rtRZxHOwYGtfQPhnz/9C1BLAwQUAAAACAAAACFcGV4e'
    b'MykGAADdEAAACwAAAGFuYWx5c2lzLmpzrVhtjxNVFP5u4n+43A90Jp0Ogt+WnZKVoBIWTcCYmKYxs53b3YHpTJ073aVZN8FQDUKI'
    b'fGC10VZrXBQNietCyJrgH9re/gfPfZu3dkGIX2Duy3l7znPOuV3DMJFTR9tvvoEQ7lGCaBL7rQSf5RutKKQJoqSV+PCFHNTguwg1'
    b'cNLvEootFPaCwEKYTQbs4Cma/vFoeu8QscFf0zsPj548R9Nnt6c/fY3YaDIb7qLpk6dHh/u4aWktgd/xE64GS0k2HqLZ7ujoyYBN'
    b'7qPp/jdKFTraH7HBBHZ+Z7u3EZuM2N0RF5sNB+zHx9quvAU3uGk23Jt9NWHjQ/bPg+m9B4jd3Zt9N0x94C40IUj+f7sXighR2w89'
    b'P1w3GtdJ30IbxOUrC3kkcf1g1V0jQdPioCQkTEyJmQYp8ZOAXPQAIyWGziHsuzWxX8NV0IiWxE7X9WPi1T7rEcqNSqS1GjekWyQG'
    b'LZVlz99ErcCl1OFS8gDXK1Vl35Y71cryKbhZrxTUrEVeP3NFniDwqKy14/ohri9vnEG+5+BKVUVRrXBDSppb2DgD65JBrXVJOa0c'
    b'iEnSi0OwpGiTs6bgRfBZ4YCAGeTGsAo4tAHx1vpzTvBIqtoUuC9SQZHnJm6NbPoeCVuEC0l19WXa63TcuA+Suaxxn/VBCQGtI4+s'
    b'3tOhwr/SLHypqBTeOyUCgQbP519XSQAXo5ga1yFoC4kIgTsbkd8itMSdtV6SwIfz4do1ELLBhdgn1NCX7Y7bNSQnQ7dDmqZTzwCR'
    b'sojXo4PlQoHajQmlBNLadgNKsISs7XKvajzSOAoEcOAfT0T+eNMNenlUK1VumMMhLdQrpn0t8kOjUjHLaefwgmoQX4+jXjefYa4x'
    b'kPlQ9lK8auJyzh/IZNcFQ1oAkOfrZUG9qkIsl6C0BMop6UQeCbJ0iGU5AcI4daCtkRsJtrDfcdcJbgrguT9OfVsjLgVkOOLIcaTU'
    b'OTz78h67sze7c4iXMBs/nf55yH67qcv7JbmWbjW4xuaLEv76KRfOHpNvYT3L9+KUIc0C6OoDNhj/J1q8MjFUL3/9/AMD5jjpUijo'
    b'XNFTRYeiDzKs2e4km2OT2a1x1h/Tdi5ho7jOfnnOvofZMvxi9u1DmC032e2hnFvDPbb/CD5H7NYYsR/uwyBCRwc3YSSpbprracWW'
    b'zHNR6/qt65QjLKkpYcXYTCM+Voh316ysUj05FpY7FNC920tguFj46GCfHf7M/h4idjCc/voYW5KYtrpCzeoiBbQb+Lxu2LMH7NlI'
    b'jOm741RWnNLM9VMiHceUa0xCj8TGNiUhjeIrvdBCohrFl27MFpIZuCR6qzSzU6rpOIoSGIFe1Op1eFNfJ8mFgPDPd/oXPQNLyNzQ'
    b'DfrUp1hzxm8j4wSXtdt+TLXI+Q0/8FIDSCi3/TAk8fsfXV5dMK7VqCtAj9L3hX5RNd6C98QWbEZb9pX33j7vUkLtaJPEmz7ZMkzz'
    b'RaKnC6IXbnQDmOWp8Kp4WRVVvGQka1LPj+R53leqi9tqwdrCB4zS7m9CH+hGQAyYvJoXeraWyjmfVeUBIC5SAI+ouK+9MLCdC8Ms'
    b'PIj48wuerymrJCktlG0ohue3RFAZ//Q6415T1eXnBfooD2zeYSlJ7LRi0AnH4Z7kiFS+K7p0ZqA0PGCfA5edZ9On5PVS0emzZXsF'
    b'4FaCwMCNuYHQxKbdjuILbmvDWEvC3BBECNY2+LuSwPiCZkwMnB9A2OLnOqaCu9kCnTyJ5q9dFqPIcWSo2RjZMV81BvXG+X+j+Fi8'
    b'jBwnhbsxf+e8MrzQednf3pUhaKrkSJdvdxlW88HPk0tQq1gz8zUiYFKv2RwwJBA/AklgR13CVcGXtqCbLoKw0w58VoW0uH3r8Fpu'
    b'7L08tmLf1h0ZnMja26crH6ysfnL14tVCUQuWwj0tYsc9aIyN+Zoul32pWHJl3CwYEO7OG1DvQyutMam1WHLHKnXjdR7c4gmXbzk7'
    b'BTFe5iC2oPYL19RvGLgpBM4tmBH8QGeIO2PCT7j5W8KFwjVtB5K6qPGqBm8W5mLxx6qmDMrZW8nyvS3Zk835S6RPl1DDtm099rKn'
    b'cVP83YJ3Uwvhbhx5vVZCcZODtmMapvhp/y9QSwMEFAAAAAgAAAAhXHxxooVJIQAA+24AAAYAAABhcHAuanOlPG1vHMd53wv0P4w2'
    b'TrwX3Z0ku8gHMjQhy1IjRJYE0U1QEIdmebfHW2lv97q7R4llCCguYyiWA7/UjOlWUiVATZzCQBVbjmXU+dL8k3wkj/+hz8u87x4p'
    b'O/og3s4888wzz8w8b/PMhGFLLL0itv72b4QIpmUsyqpI+lWwiAX9PCsr8YJYEskAoQZ5fzqOs6q7Hlfn0xh/vrp5cRAmg5YFX8ZZ'
    b'mRfQ6GaSDfKb3Wt///I/rZy/vHLlmgW0kZRJnrlAP7m4cvHKZQsoGU+mVVyUALY1jqNsQQSH7/5q/8uH+08+CNpiHA8SKpw9fn+2'
    b'+zEXVkUcQ9H+Z09mD3cP3tw7+PQplKZJFkcFgu48PNzbPfz3d/a/vB1s21RP0qSinooIKBoD7MHdT2Z37s0e7Mzu783++OHsj/cA'
    b'U7lZVvE4qpI+9vL5zuFbX5i6qoCKYRIPsKdnXxx+/KGss3uq4lvV6/kgTqm3QVWnthhi7w/uHfz68eG7nx48vDN7+/Hh289wyOkE'
    b'ql6/dNXBmIyj9digNEBt0c+QQecuX3ZJSKo0JlgkBtn6y19zH+Lgvz85+DV2RUhxHPefHvzPs9nvbpuqKIvSzTIpmfL9z78Wh7tP'
    b'Zzv3JaOx0ZufwrDF7O692UdPnK7HMS4w6hsLhYj6/WkR9TcXVIEQWTQmJA93Dz/ePXh3B/AO4rJfJJMKFg3V7Mw+e4roDz/aE7OH'
    b'9w4/uCNgFYjZb96Hn0jRwR/vHPznr2b3d8TB7x4cPnhHHHy1M7v3yezBLw/u3jm4+7gbtFV3xTTF7kJuInAm7n4hTkpk8rsl/vyl'
    b'UP1ShwZBP0r70zSqAEu4VU1gEWbb8F9eRSntrtVqAuiqTJa1xc/CFwBuGwrhb7ZNuOEXVm7/rMdotyX6SRH3abM0Mujgye0mBvFU'
    b'wdQpPtz7+uARzMfendmzR4e79xye3X0MX5phe8dzymUU0D6XdXuPkXVHcGo42VYsAu4gm4bw42fMHsRsGIWgPnOAN1GaNnDmwaeH'
    b'eziK+tKxR2uzYQ7Lnnf1HM8T9X08T7IaT7J5PMnqPBmeqfPjwhkB+3v2pw9nv3nasJvkMpp9fFtozuFKmD16AjKMZa4Zuzh4/z0B'
    b'AuHw/Xv7T27D3v9k/39h1bz1Aey22Z29g0f3xZnZR+8JqNz/6p3Zf7wz+93789j2kvjzR6LOu4Zib1F9I4baTH1JfF9gIf+lBac4'
    b'TL0aNlufcv3VeY5/bPHWB+WRDKBvW8LhCl2VQgu4zyq3KqZxr61kYDWNGMhenqgK8psIDH+60KAaqRYst1dtwa24gVvcbVmqVlKm'
    b'r9pCfX6zjZ4/ujIaT1J7aEyGGXQXC7xBWbVcpARbVJbuEPQEu7SccMZA3LRxpqlPZj6t+vk4vhStsUY0NsaFFP461fboKkBoxraR'
    b'xDdhheKIUPOCeoWvSVwM82IcZf2YdCQZKFDOtgjaAGhHQAFbEbJhihDpJHCnIQDlDABD4Epe/BhoXFCd9aMyvpCkjJqZJksvgmmR'
    b'TdOUv67wSGQRI+c50q0lRi41rYvopvoJlFdosQyjtIyhJt6Icdros7a882lWla9uXpui7ZbFN8VP4+jG69EkZAswjSucNWT6ao9p'
    b'vGY+s+l4jc05bOm2UjbF+Y1kEAN3AShAKxTrh9Osj7JKxGx0hlW0DshTWECXQb61xUaUTuOWmjgmNU4BhbZY+0UMk3vetOeeYS6G'
    b'ItSYWtCqq7+gvf5tQVNn4sQSsY9aII/P5VkFqKEN1S8q/VRNC6SbvredwaxNqyrPwhSXYZtNsrbIs3Np0r8BEwZj7cO8NI1KsSFg'
    b'FDC9QSAxqGEhVZsT4qIEMhVlXJ2twAqDijgMoiKJOkQEmm/412aNIsMZbwMCsFLKMh4EFuGmw2gwOL8BBF9KwHbO4iIM+jjIQA+3'
    b'9RzsykldlSEyK1+7rvkC+It4kkb9+NwoSQdFnIXdbvfK2nWgogudFklchtigO4YFF64mgzZpxR5JYVyIVwhzmNFSAl+m1WrofpDA'
    b'zo6ktyO2FKmBtCACUA0r0Fe2HspVjk4Swra6k2iwUkVFFb4ME3U6aC16qMsitDCy+9QtplnZHYJQCAuSx10SLGJpaYnllPz+3veg'
    b'Soohq1KVUDVJIKuSvmtUbDhUsH/2jajwuyEpV+tmkkxidBIahkwIytVVZwhtu6O2PYJe93qeZGHw86DVq/UyyqucZ2r+7knG64Fa'
    b'eVw/iaoR7mAe/KTIB9N+VcKS6fForD1U9AEQ4bslzm3506QawV6ATVCVp1TLU0FLLBPUyWB5Y2njB52XTr/0gzMvnT4TiAUqtzZJ'
    b'isLDXWYn0f3aAwvr97OdP4jZx8/2n4KFpnS3taUHcT8fwOLD/R6Vm1k/eI4dxcI8hDnWbCJpaGR8dxRxfUshsitxgWOlw8I+eZXg'
    b'gJ5Gu4v/ZPSnwj/bii5oTwZNF9Tp+ag/CkNpHIiEIxKiv8olwEHsBqYjHqwmPfgMqgnyLxhmwN+FWu2Qayuo7Z08CUvDUGiIL5l4'
    b'UCOe8Ok3cIqd1p+gYOdGN+JNb2mtwraPwf3PCzSvs3ycZPwR3yLZCGh6wBrp/q4Cgl5XG6qhNRVt4k0yKLtpnK1XI1san7Aw6ynZ'
    b'IoUDA/7L7Q/RaIqAZGK4Qk9WviEDV5X4y1sfgOm3A04PmvCnYU2BZzDbuSf2P9+ZvfnkcPehAFNezD56a/b2F8p433ZmmjpCXa4G'
    b'Lk7ZI3dgWWcuId9IQgRD2AHLjKJb5ReSW/EgfJkm88zp02CZU01LV52hvfBdb1XzyOWQjx7vEklogt9umODpBI3Jq1FSlKE3sbgr'
    b'UUKDlYGioQh9kZHAyrNMmg2aO9I1qGp4NZPWSXotezIra5JBvS5JVN0y+ZdY/PznhHAFVinBtbgYwex2LVGN0Eo+XxQ5qFU3IHLx'
    b'NbH/xacgOcipvfv44Lfae9Vrno2zqolm7UPyQK8LTaHUbIsKAEcD1WwhIOkV723cj0jxhvy83juKXnI4f/M+OCRi/9kT8CKR7Nn9'
    b'r2df7R3u7qGvMtt921qNpn+1HJB26mlBXCYlHBpCYP5Kq1iKC5xVXbrBpdcJFoCrbtnPYREBHIBBwYYquN5TW2HbshVOnRIoyQQB'
    b'iaSEscZAT5RkKJlB4LxYomvSyYedYZ4OxNmrXXGW/QPirBhP0QsZRdA6AteK7O1RXlTdBv+S1iouTdtcgMWPS7DC6bM0OJMKehx9'
    b'gnCDai1NXvFvNpCoNpRxwUqHATfaIgJpDpyL0F3egD8t2O8vbStrSW6WfHL2KlCFvZLBgGQBU6f9GAR8e40WVoQ4XlkSa/h3GYa6'
    b'INYYiTGJyIi8mCVVEqUc2QzRH9N7E10GpPEaSmOiEX7ZRjoAs6RRjkXQ8lc08XyJaQ5dxpq1JTuRi59MfbPuZb+q0rYRtkHnlrFH'
    b'CwHYhFgYmAxr1ppoYCDXRKRJrZlnCrOc25ZL1tZzoG41jbNG5VwCJGa/f+mkOlaqAZYlizaUROkidCCk5akh6HvR7QlGICyuGBDf'
    b'JoJlgL9I2VvK4AW0F4m4oNVV6swZxqIGJAprYDbdCESc7hAhNVh7BADL/J4Da1adN5RRnpfxOTUgR6+5Y1x09Z+1jdK8T/oUbeEq'
    b'7+ds3wejqpqUCwGK+iMgFupbblqkUlX+w7VLBvuoiIdmuQEQmGdR0R9djYpoXJKtprnfdph+XCueirY1A8e14ICJ4ykdRxhu6rbj'
    b'9NiakStMlAf4owVBM0aGDdoKbJE3bQ0YiIvRA5fwptsRONp5sakc4xWkIFSFRE87CNqAr3FbcpxJsDpflIVFdNMrUSElr5jDSVBI'
    b'ASTdnKJKulSZcdkgLq7CGMMmlzseTxIwlqP0Wt53vBReS4N4CDqiZG2jnAkWRq/meRpHWUtaSY7Btp7nA6eNtMA6CqFrb3MfsNBP'
    b'YENtdNOIXWs4uxErxGwmsEFFv5VNFW7JT0a8YMgAIwN0qZrALoiGCjWmYJW5xiiByIh/Nfqtq8HrpwXYz0Fv0dKSE6ghZ4z/RlN0'
    b'0U5LCPC+YJcDWEKF8OeHciiKd7U9DBZcXI7QgFmSoEA7U7XoQoI5tZHk0/IN7Bpj7qrgAhYMJxocLKezokqAf+tFPp0IcM8xTljl'
    b'YGmOQLKKBAsmORr3YEpF/SIv2bxi+PVkIy7FKEqHol/gAqRxAcKyq7oY5GYcPLmGdp4MsE0n4C4aINp0Q7cssb62xc1RksYirDGN'
    b'AiIua1gnKtaZrUohhMm0HIXBJXRRpP8Ds3VK8IpD90XXdATXVxPytmh1tgw2nNyTSyKE5h2L2y1oEdJhh5kSNN9CPAShDfF9jcyV'
    b'CMq0RjI5YiGjLiJo0VqyvCkTZocNi4EWa//6kdwByBO5rTkc523uooahHmrAMBIAgX4E6A5+IU0UwjTFpCu1aESgLqg6kHCVNhsK'
    b'z2QgDMdDISo3EjqgM4s+OrZ5v0ubEtxy0znhdYPFOHQzw6YxcNb1i8m79zBhwBcpo1bBtSvnwHt/NNsB13135+DBnjj4/dPZw19Q'
    b'MMT1tD56r+Gk/CkdgeLR3oM7GAzY/doPBkC5cb/UvDvTyhJ9hcRfqBIdKKLhzW/G8XUNAwOw8iIW7JSG1qpmvZJrlvkUAfdvgU00'
    b'SgaDGC3UEwpP3XyqwXqguCjPynSE1wnYG4PVPQ6RDbIOjgWwuhNrj8w64uLJ0KdvAW7vzJwvIObpeBwVmx1jbbqILbwqP4YYJD96'
    b'2MHh7tODu19R9Ob+O0EdtzJQXcycAkPI6KfFbZi04ZSYSIuu1lQv4//70svKwHXtBrQQbv/JvcDZy/JMDrW5FQtrJCBaIwL+eRoX'
    b'myvkJ+bF2TQNg1Xcsh2JqQcgKrTYj9PUjWhAgYsAeFMVebZeG5kibJXaKKGgOnGjAGoweEI4TSN98mXrWhktvBFvtmUwsCfyofDO'
    b'K2SYsFVTvrCvphQobgxJevpXBpNZGKpzGblo5VLwGRm+yFzkfjrcy1LwIkwaxu5OiheD3oumH9mDxzNu3LUPwixQKbUYdddKRfCo'
    b'p9NfE60fJBt2yAcUTTSZgLgJDUQlT8IkalIrbQsDyudATk4HExAMLH61dAaBmNeonK6VMIApkovCngdqBR4tXWytAlbwQLOnXWFa'
    b'uP+OBIbpaDjMsjC1LFHl6s8GA5qlsQyf+GFNJUaUG2miFOQBucbtNHMlDx1ZLdSjoSp/pXEbe8fwTF2oFziftxtiSOQCtjgCEyQu'
    b'F1SoSxXo2aIFTaf5C6JRn6zap0auclm13LaexihlaR2nlriOE0oyV539y0ZSmFqOp0GfZ/rgngLir/im6QkpDkZReeVmFjoJC7zT'
    b'lSNimabGeZPY8SSGmWrrIppdJFj6rYhuuxGNce1MrXHZo3IkrPCaPvMKNPS2JxxJjGM8c57msZmltQmn3KEasVJFz14+e+kfVy6u'
    b'dPONuMAxdil5TqoWOt2Qaoj0D25BR/mo5CyyumSKVUvWtaBQDcHR4sQ1pGnOeRyTi1rv4PMdcTUqyyvFhShJxcE7t2ePnpig+3wj'
    b'qeng+SijZE6WAPxfRWCfFiT67TG4ZhMOyDOOnO08Vjmlz2GmOQ1JSdvSm7U2SFI2nKQSd9qM4ggXHFXJfI03fgRlYaubZGVcVCD/'
    b'tLhZtQeF6bPPHs2+AqPjs72D337KRhZl3oqDJ7+f3cXMVJMUsMFhLx5cq6fNBOk51E4+yLc2IxlJLSNzJQQeAfdzzrXo52mwSCNR'
    b'2skc4HlGwlo+2PSH+yqU6SF6JkGDFBJKzBhTJ2TLgmjrNR3jsFbFzhu4+i1GDPhgxJY6NgOuDUFy3CKWSux8DEsQNqkeUytQCx2f'
    b'KiH3x7xsCRS/XvICx/zsjhaeIxtiLqJFf0DOoeV2kyUXqJTooN6aTVknd0hJykC6Eva3tCO7CmPX8TclJfJP6E+APKaUrG+5VfUY'
    b'vuWELHqBed93lvrBO4uw0aqgv3ZGFr1I/hyU9kctAO6AahlZM4DthKalAPM00eaFVdufluEWRlBgQa/0izxNF7B220a83eYlay0+'
    b'ZxbRiyirzZRiB1cL2EVFtRkGHegwX8c+MUHUPgPng+8aDjtLTQpVLA8sONyUvMfPQQ2IUblDEc7g226ST5Izvi1KwuoISzOq+iNK'
    b'63PVkczjWGJF7B4YUfDT0zqIhmKp3NA/YuKNtqGiu/L8r5wHv+GFgdHoxh46WV7VPVnjnGNixP5nt0GJUMK8kzeOu0f2Kk0OTCH3'
    b'b1EcvLtjYzAOsRqh6wkb+wYPYoCPykTWFI+jCYXdZKaMbaq1TepQW17X0RuryTK0Q/Ym3ZQsOs43XfQtwWRgvC8O3EuLz9pYLqXP'
    b'ubOWn2Nrbc9fdYYMd9Xleqy18avlZtJT7ZWpGi6LokGBYo5A0ucjDgnp+07YsovaGRafp1nJ3lfLHjObDLp6XpNTZ2U1WfNA0VmV'
    b'VaPIgW/FNmHnSq/6091bPdNz8osUR7ol4OEN5K6CJSQesxr91aFarp7uLQMAJbAY18GXD264hGjBWfDsBUO5St4k42ZV5sqCUosn'
    b'VdlrtHPI/fQmVjbw5IE2yIxe5RiFUpOMSu5Vnakr1eU32ls4Mc2HbLUdBXrkhFqIIO/qyNjoMGthTQenal0aED9ksiYtOxpiq7Wo'
    b'VtSarxNwdUhyajEpFXEP528HKwJKlokTBMUSVHOOm7tqLeaeN1OTpNkIOtzdOdx5QpfRHt5T9mqDYfMN5SFq1fkij/1aaNGR6/gb'
    b'yz1LF1P+knV+jCP1g46asvp2lw3mzrLa3TJ5zIqNlZNI5ZEHf/4owKUgh8OxK8RbD155w24KXXGlHQLANsmgGVxTiNu98BK0TW4s'
    b'iaC2lESNuAEWbRXcYCe8YTeBuxkVcm+CCAsCDxpVlIte1WS41J0ar1/xQ/GSG1UjV0xD2Y5FMrASqZkcR05jKFFs6b4HMRhsaQNL'
    b'9fxOcGLj8aTa7BBS/KT8ukdP9v/wFA+E+MzgcHfv4O0PhZeY99RLBDWSYlGtBrkzU75Co/sdJuvTgnpj9mFetlZgBK1WK6dsk806'
    b'sFcmYOhHExlwpfU5Lx265aoVZoofQlaUcOi21LQwdG3rjF6WvVqLj0m0aZxotNOE4sUXX1OBJwKtm7eYMsbana5Bv+J8LS2ZC18c'
    b'37g9e/NTwXdt6ZIeZUWSGK3VgYUqq1WoRN8qY45xC75exX20axnvTHgP1lNU5lmv7d40U/eA6V5WmwdEbClbBNpwZZjuk9mgG61e'
    b'zwoESFE9hDkAu3a61qjT5YHvEfNp2UZ0PutPpyXmOJhhi0A+AGIikO1r0WAdxBvuLOQ0f+KtNQtGXtQjhUYnqoGDcozKg/uDQVmH'
    b'A+5yQ1prbtixm5u2T1uiarKPx/lGfA5QhPlwCArEyfL3paIXUJYXy335dBGU4K3nEFLzjMMwQT1P1KBh5ZPwXb+o19VeR6MC9i7S'
    b'UEbSFXlRCPUtqWDPL2CVxLk6lnEo7zaqILR1i862kt3EFnmyRrCWIpGw6saSAeGucIlIS3dY5OPz0tr1jF9Jj2v58h2loTR5udCP'
    b'+diDGra8Q9eeoy89svyERYsHtTbzNLji7rfR4Jq5w7jgCdLYGpSjNb+gqY+BpOlCQB3Zr4/RNlnB5G7EyOEKp0fweJq5o7hpBrRs'
    b'fiNtC459YTd17Ys0jwYdrvZMG02jZdr4PnI0WKGmvn+cDI5eviQl2JM7ISOt9o0oT2DYWYIN0N0yTfpx6MoHK4MQtvk3zx/Eo5GV'
    b'NAGxQEms+HlVq9FGCQH8As7Zd8+sQ0moC831tLYZUu0SGzI1ydbfgKUSZhYyeZEgw4srl/J+lMbyTmBwI+/8+Bpoga1xdCsZT8cX'
    b'iohQvZasJ1W5IP5uu6ETFHgS5VpUtNHgn0wr2P86ZjtOyhLw65kFsKbbmQQtbwLbtMt7s8rRHXanWYKCOZR4UcPR6ZU0NoyJxaTU'
    b'BIB33xY7uZwP4nBep/OUJVPiXJfRQ5Vdz1PtHIIedMZRgTdMA0l+86VOewG5u4MPiVgE0ZJpc65h/fay8A+mjVkzrN2loU3FiOhy'
    b'3bBLH61W/eSjjKU5aLGIi+gcjcjuUGsnOixh5luyukurkaQIs49ldVshsrxTL16S32owxiRdeCzEyXg2jLpmzGQ4l4011qiwWyQZ'
    b'zCZmQOPKJomljjApBMvl6qZzEWXrMfjqgLg7qsbpBXqGiFt63eBdLnXth2aaLwONE+T365jmCD+BF/A/bDasiW7pmugW1kS3sMYE'
    b'V6Abbg7/M13chv5fomLYT/j/SXEm7vwANhRUMaRSFRv8WVbxhA/XN4NGAEsHWOi9McJGsVnJ+wZ5Cb/m86dR7LDMsUQiXu2SF75c'
    b'FtTvevMUzg3DKGTCdMmjbdU0AsZGjlQIR9Nv99fmdvUDNr4JMbA2fi03AjCYLQ4fbXG9+eiMtKG6N+8dc0kdjLxR+Vl6WV93T6oE'
    b'g3W9xSmHqOtgkUri8Qrbomrkrlu3UXTLa9TUrVp6Bs4DczhObdqyKcZE5JsLK8ka6NX1ti8sAZ1Ngh8Ac+SO5Rzhv0Z970GBkNJO'
    b'VrTWFmpBAH+kzFs3Mk+fkEGrJneMZducSJdEJ5ML5qobm2Av5Vml9lnnQAw8zyrRhJngQacfFWRAujFDk5SnHFft1pJDa1ClyUYs'
    b'Q0T+0ZiHQR6Fgddx4ezFS5YLjEVXz66s+FjV9aXmfFYvTctxCfpRdk3td3m3I3RNyBZa7CdseWE6Z1FRCwpKlIsOiE4NdqQM4Dbw'
    b'vsGOkNOyntNkyy4M4jy5PfvXX8iAG6UKPXs0e7i7/+QDTK7GR47e+wSZ6JnGy1bkyR9yU8ItB4WO6Eu/ledwmGNNtj9AJagt+JaM'
    b'ya92OIPOgcVKhvV3hxO6tNHV01uNU55RpE29ReTEGjQHPIWnDiLM8Zq1SCnhwQ9zWUEuK4Sj0TKtboDSC0/qqJHV6VGBIzZ6nFB6'
    b'k9l/EeWnkRBuZKOZC8Rd44bBmm1y7thbMT5hLZDromk1OXba0EUff4hTJIU/WEX0DpIe3zf30Ow7Ya583OKkUBQP22p/udEqmRri'
    b'37d1owvqvn7DDWFFtHJi5qWYY1M7vzyqmfiRFsC6G76+HDW5Z/1pAcOm7OWJfeEvgqWJMbx58DUddSzlyDyb8jV5ueyoB33WnKsw'
    b'OrXJjiMh1XNuBvBTk6vEMisBAxBgEmBpi1xi1Qk/A9lcvO0Mkzgd2C0kprReY1/FfkHe0ezMgT3BCwcVCK8Oa2Dmua8OT43VLOR2'
    b'IAJD/8QTcGlmOW+GtepauwHx0ei4WWBhUiu4hsqw1F/kpJSz+qhMC7pQZcuWo/jR8pLN/XZNQ225ss5qcvTtfWMfnZW1OpecBdS1'
    b'abYg3+xQF745Vx3ktnxebKH24JjzEJt/Z1c+41Yu8MMIxmZRDyRYibD6WbhSZoSX25ZBisNTkX1FDHAknxh+1A6ZnSM2zM4q8lTG'
    b'nvVd7tJ/yoiR6Oy3cklKPlhL/tDxRrKfvq26kXNltT5RQ23NXK2upuLLNK+WaEkQZMeMoINVgcsqTcYkQpEnnQlYnwjbImQ6rU2C'
    b'ek8dzMdCyxwouZkXN8pJRLvTUNssS8PgOxpcvCJIvHdGHN2CaYyGGHWvUcJ/zLq9BFtrGaUuyclbVbiF0cANfGdDr3zafm39XtaC'
    b'sJ2Awqxw+eCg80qWNhmb06bAKYh/FJUjX8PKnH4nx18Gbs+Y5HWKdDIo0hmjWUHw9B6AqdArShW7L2WpewP0RJbZ52AwIWzT6U5c'
    b'XUPKfapVdP9Hz0G9M06LD42nO9ZThP6Occ/xY1giJQcNXGJcNizbHwsOqKTT4or3+lPD84iG04Z5sD0bpKOSMz+ON8tukvXT6QBc'
    b'VE02ToAZg3UooZ2vPMNLuA18sKfuFFrYNQBrOuWO1uhOLLn8aj3PuwWcAvAdystSmNzpQ1GKp55lE73ulNhaSjdrzc8Pqivctah/'
    b'w9Hdc1bKHJGPWTyqX+dohOWAcO8BsS3VJo7ipNEKWHDNJRyLWRllMqYHxgI1KDYjjBHhHq6alxhkxpdmpZOCdmVOIthQZSYdlxHl'
    b'XtWUYD1L9HPJ8ySGGtiSai9mVf4TYF64tQaS4MZC0KfHBILtBrUwZweFtVUDAswXCvWrmSDc1uOqeZPUl4xYMIGsBgvOyyDjM/6S'
    b'2abW0FLw4kmfrJMvBj3QS/J2p3VT89Qp8dMoqcQ0q5KUnk6g89OsivjBROi2wAhPhbeSqF5drdIHEWvxEB8yoDnBw6Gk0q8rSPFx'
    b'NkvGhO9CEY3jkCO+R9Uxz3Qi3NF+MSqeN3Il1UInncEREst0rq4Ar8hxWBOmoHEqQm9h1IAcYcRP5rIMMrap5rLRUfMHkmRJ5RIv'
    b'j1eX6YLJsjqxx9AKBywaKmoxwtrLao8xJiSf5z/Ye4+yuuhhZUrK+bc7+DT+7P6f6E/tpT9Ffv3FXimRboAqCb1wSotfLWk1Pn7X'
    b'9KYmYxfLywLTQs6Y5/GszAl9Dd6Y1XiCYaVW8F12ZWt7lc4jS20r2NjQlfvKUtt5g0BCr66ad4iE/klJT/KlISF/cJndPVTxD6py'
    b'OmurUIWTE4Vsw+xX93DhBXx6r+lJ3RGdfqGLQ563yk2mpybxHAiLu7zh5Dl/ww2Z+m0QYAyqgY588UC9oTD/TV/e2eaNBGrRGSRR'
    b'mqOJXI7ym8DUKA1bTR6sVKjz0fty4Ag3eD4SwyNXhmtnZMlhVz8FNpX6wWUWw+wddqSx36s7LozJOfnhGdF1OrLCuM5JVEvzAH7i'
    b'3Kg/+oaTdz/YO7xlfP6yOGqcHJb3Rsl19SHaz13xT28kWOMfrK02vZSlM8h5p5iLy71mxK97d8K+PYukDp3Lo0adbClfj1UnZHHt'
    b'5jZjlybOa/EwmqZV7UYm3xuRKFw3VjMgdk1Oo8Ewg5vV11aTYmSDytdqZM47Nwzqyq0x9foo0eRdmaDUn9gTSvWrEH43Mgn7OBGk'
    b'0x87ZzBh2UvUfu7WZ47KmDt2sJp5DelmtaG7Yf5a0KghmO+E8vWKIjvmr3+l7dvG/o8N+ze8DODmuB0l/tWArcb6+O64Sd3yxskZ'
    b'BXX6/tqA+nPSIb0xN8K+6Hpj23r5SZuvjhv9GL3s1C41yUn1p1StyIfrO9uhDPlK44r14qB5sZHfIVSN7ZdtJgjZxszUKE3zm/GA'
    b'3rexDSfzS1l0vba2n/SLjWTNYQXnrUn53zYWHNbJNyzUX8tiwxRZT7mrRAY9SDr7J3rdrcaA4Am67rccT5u3nvSolXllZ05aJ2lu'
    b'X/qlRvsNyJrWqx1bPc9rnW4c0wQk5E7WO0wdVps3sDipxpXtNIIKlN+WdFcWwT3q08WFMEYPw4nB5SkIFPI7uG5xLjXUmbfnaxTN'
    b'I9m7qMu+zcF/fQ2+y9O6D0MHvkQPCKaytN5I3W7RKP8fUEsDBBQAAAAIAAAAIVy9tgB4mWQAAPhkAAAUAAAAYXNzZXRzL3Nlb3Vs'
    b'dGVjaC5wbmdMuGVUW9HWBYq7BHeH4sWluLu7u0OR4u4hlGAt7u4uxaE4xd0tUIq7++PeN+733o8zMs5Jsnf2XGvKSrSaiiw6CjEK'
    b'FBQUuryclAYUFDTSxwWHhPDxZJ67IuLjBdpdQ1YCqmaS9PDjBs5WXFkcCqo+HvXFHP7jHtlVTt8dCgqj/z8X9LBLmRUUlFWsvJS4'
    b'lo/JadfXce2l5P1HM0vdqKKhQwfvEnVtEL0K0wCx7qPymZ2RDkuLhS9LpXXbV90Yr47RvGlOpogwkFFDwh5lRj44PFQOlKiuWYZM'
    b'AcBugqknisRauIAufxRLYM7Dlm6JTiAkLk9ATVZusZp6b8l5F/lyL3K/t+4/FZjjf974Pjvb5p3bde+75njavGTif1oOju4LiyL3'
    b'O3CemUWkCLgQLLCVZjt+Z5rxm7F53YI/vA+aCZVSECzbdZvJ/9Zu32JXajfWjyn6khJX6WlUs+suIHL3GxZzvXQrhsLv4Nn7QYST'
    b'k/MfjOnzWe4LTZo6mDEn6EL/NUi5SRqOJhc3GyeQtp3qScvjOFGW/NFoOE/0pV/0xQjN+CXqQdXvMfjRO12uUMQ4s52qxl3/Jv8g'
    b'6aDO+dSYbAkEoIxH6bnv2PKFoAZFgMFgAbF4lk8dhuMg3jqNJu33eNDkdzMFQm5CAgRVJQxYPpxDRpenDcbq9FHf1YXcs/yk+5SD'
    b'CqR8T6UI/AaDqcuiuJjzjvNuwdcyIiKiDTE25qE205uCNLvCOFnpVCmK/ojTtKT3LEcLFSSErk8ShXlRojQCxe2qBz5yw+EJQec4'
    b'vZ3RdyXuIlPTsKcRV/P9wr0PfJm1Wwpylz3Rzt9rQGWp5mPMdlJPgamm0jIywDoxNM/4tIR8mH44QgSb7vS0rnG76BUNgUcp9qOo'
    b'CtgS2zRx4WOpMSlVxlfB+63g9/dJz5tck2dFgc8F9zmLat3Bw/OobOtnz/J6CZP6MVTvqVpTujf+0TXBFJKIC69FB3TF1VjBPdU0'
    b'Xug50OiI0L9fNxzouPNotUZ2X9DUvV56aeJf6uMUG4GJHOdihQSWQtQIZmAMyTmSllPfwSQ3XI5FUTaJymUqA2YLsOpURyv8zyki'
    b'Frmz1AsfA1m0IsMbEuWI/CHPnNh9B/wQAQJ7UmkkcCHTPTDnEhkuqXJqJI1lunVhhEIz3PZTKPkdE1oiodR7f0JaRATSGkxYeOfa'
    b'IC2zcdBlK/EzAIyEAZdxgCeMmoHRdxaGBCGYMg2iKL53N/ZYNRjVLOgw/ioz9ABjk4eoFQ6ccWk65lG2V+qWt85ZcjssMnzDIvab'
    b'9L/NyZnBgkRD32lgYzwZI6EFGWZK+OQsCq4y+GUJGBnLDB1IxnpHE7+gkNmfLCPacHs4olDETJYl7qaG1PbN1iGOu2wPu9XKSZam'
    b'MQ1+csu+tw6dYbdmlrgWK+NcNzgS4OSUwUA9mJiXq0fPKsVKXbBWbxMv3Ty313JOnbKD7upnU1wWKfHWtjMPio9EsDFH5aBdc/xq'
    b'lVg5MpImWEa1Uyh2Hv/LtTBWOV8tesEnd/q83qmz/bxDysf+u43pnDlD/v39gWS80MV+exQAX56fGxl1k0+zodJt+tslGLwSTkyt'
    b'CayNuUBt1f7FnBQxII0lAm/ponWtRX+2OC6RBVQPdFDJ89ejDX1ujU1Z11Qqfuoi2JLsSb9dqXq/b7OTGbrIGxoiRiRN+zyL5ImW'
    b'aklc6M/27zWe8WtxnKJRlUjnRd9pDrJY7JnvOHohV6FGIsouRY9n19zW02LLTrq06uN8Vvh9/nPvfjjjbp0urTiVwha84fRkG74T'
    b'EQ4Kz+dOkpYYVxcV9AucoEzC91mo9FqKDG3jpd+llFUvAs5e36z16qYrJXykftHkuFfHRIYkTAsmRuQFiR5q0sAjf31R5I2evIxj'
    b'GRgDKpcoXmIHrktzcj5FEYblD9jMJM9z5XO01ouXtShNTXyHN17SH9bKJUxxpLCEpKhqh8ENMNtBAzy5fx6BbV/+8fX8OWf9jJ8x'
    b'zA4fcWSE4r7EU135lAIClIyH0dK4rXyOqHdv2RwO//wjUZ2MsGXeR28xINpkRFjNN8vfoKkiTh8pLR6oEFjwatFtG8iU1zSo8IzQ'
    b'k3yu/trzL+eyIU44tlqb3LayaTzTkisfeaOhbvmvRSMVZZ3L75HOJc/2IFaDtKO+utGL8EgLSHeNJSSieKtKc2Xm2H88rVSt3yob'
    b'BuzHi4zAITlL6NxLS23DesQl0P2Be8U5lNIhx5s/Ehq04BA5FtO7G88Z23GrnMdQLAlQY/f9jewp3iGwx/GEpP2f+FGOMrQ5Sd+X'
    b'o3+PbYg1+3PNUBNStw2bkSufTqQu3xSIB6W9kWKMaWkKsZzFhquppGCvsPq+qYYkrZYysCbdJaeR3/I1wRGzSaKcyS8Fh70ItKzF'
    b'ZnTyG9TLxcj0mJYSJJSqbo+5URvr3nad3eSjIC20TJ4LraDoPGq9JrDfeYsYvE2+3DVmL/ibqLeEjBJagqhAwCbdGzeLTo3d3iEx'
    b'sZRVboSFZrlb0TzgiB9ciTgRfeFRQXlSpMZTsH5sBj/AfD8P+lnE8g4O+OtfaPbfnFY5CjXfebcSm/KY48/X5flISAuRMk06uDEt'
    b'Hn998/ezrO2meaYHUi6Vil2ywZNCzxDaBK5/jPNIdrRVZS8MyAg8aaqvz9+JRwz7XZtC27SCfeC+VRd9ac3/EUdGmbZlvyz+naMh'
    b'iCurVceCabSu0++e8r7y+SnuuGDz2O+tL4QPFKJmouPhrBZoZ8a+p/DMlqUwru+HHzd48qcu35EKVzdm8tqpO75JKJsoXtlzOZ1z'
    b'CM2hqFWaolC8aMheJlJ8k5nLakPtVbGNXBKRjIg4gn0ay0XxDNVFGs2RIvFsqJ2edX/RhfiW8Sz1GokTyKj+CJVHvjDWTCmEFbPN'
    b'Go6EZCF4URW0SXnUOwlpot3+8XX7xomruKZNaioieEz7TLlnrJuVv7/roIroJxrhH7DrBIUoB72Hxn6O22K++JK4uz6zxdNNQ228'
    b'wdp2QNH7jRMEr2w3ssEr711Q/r7NQqDBtAyjBJ5IZbADEN4J0QwVh4sYZU/iZ2GSzbPIJ86YNV8YHNWuCWZCxio+zUAVDOkWPRbB'
    b'SFmVmnUAmAg2HN/BSVK8uakTQrA123t3cQfmDaa66o5PHIVqHBscOEhrpW4K0PE9eHRKRGoNkepwO9OKp7/oxAAvttNv/PPUvjJN'
    b'cVti8w/Y2l3AnMqKPZDfHz98P1pgxuwYKyyg18qBKM3x9NEJw7X0TJm8nq2VzPIVlbtNtb99gdPRNBQHYWzI/OCImUYsHv4Et6bN'
    b'JcbRrStpbXCOZVuNpmW20Cg+wJ9sP5KzUeF56lJmhA3IPQhufO93L8js3m+0bjZ8vzwZqPvTxsyeq3oLN/z775cfbjf44NM5eD88'
    b'AOO7bs/TwoAZwW0uSKPSd+uUtJPU4UwAfOg4WBXmf5ZjY6fllUdEnywbYiklswYxGV0dSLm6HyHULFMPCgci/2zLL6l/pyuuVdp9'
    b'Msl/SntslTG22c7ZyNFG6I0MlmznK2FBDrmiS5N7T9+Q273po4fmv3mVH5W4ZBGGKdEkg6ssfpMiCWiH7kIF1f3EdaSp46PVIAbj'
    b'y2inmcoid2yh0VeZDzR3v566lBJl0Dy9W9seolxVoC1t0RLbISjsYc3bvp7sMc5oti8NZ7Farm9j+ue/mE+AuLNCs79rDT/92G6r'
    b'GJq9lqBMZm6K0IpH6gVkwPdB28ycE2EIKaxd3tYGC1+xM2//rVH7klK2G3FLtXT73MbRBW6/be3RhYZOwoQGid9JYwlzDHXrFaDv'
    b'ut9wydKyLsiD0Wx8AJ//qCnKCTSBcpwkmRp/0XZO5aXfrBFBoWrmUNlj2f+KOW/2S2jnsiE6KgaRhFBdWfIlcEu6oX/a7my8i9Qy'
    b'uZ0BHSLj/Dx1GTbLNrOJLdfxW25SkbAve0VM2vxGqqIaY6b2yH71pY01Kd5NtD96jv0T2t9nmdfgzRWDAgpo6JvNc02THXsRpJ+H'
    b'fI3chHaXdlY++GGZ+7dchd252iJebxYKHsDqAhItYP6a9JGy57EoOPYXt9pw3hVStWIQpnTp7vOEG6cs2ZPc/ZFlchSuPb6Zmaea'
    b'Jws+x7WrkH6jJ+t6zZwSEngucWZV3Lp+Z/dnaL1r/JGba/odjCw6Beb4czJmODE4uFa1+cNX5PttqFJIfPjNDr11Jc16YCR8vf1B'
    b'IexmKQesoyqia5IUT129nXZY5nlSHeyaktJZKurJ8G4RVWunLnEhe+0c45ddhYdddJAHkudQv2Dj2m+l+QJ6V/HCxXaWNf6Tu1ZW'
    b'HiEiGKiJxEPfE0T+1QARZmgIzyud09gXbad97K0Os2YxnzMA/eHLkhLDt/mri3BHeKy3XScR5p4RobNqRYVkMJ90N5f9JX2RITpt'
    b'fB/cY6AQNw5LbO3B3i2k267/M46uBA7RK923WESgivbCEqH8K/tbzcQ+0tZW8MCP3xov8/HhywoJrdCn8uG+cGlzKlcPKyTcnJ/Z'
    b'cN+IRntAvHmWUlhzHOhfAO2BnthEkhEi+EM1TaP1hBRHlrdOncySe0Q4UZJ4sTGFJBQ5KRD7MqGyCb4sFUvb0AW3+6yy83rsRt0y'
    b'p1ar41alVD/dW0pA3xwHRxYRPVBNoGdM2lH2A80I9LBDxQIXCKpbpP9tR+iPkBDzy18BMktmNFTgMbRswnsusOXyzKUw05TxIfkG'
    b'hoSe+yQMCcR9RnFlimErlSro+rPnwM+74rIq6qRcTzJIZDnNVGLccSVKJphKgiJHTnbAUs7E58/mb7AYHU8rnlYOUHkXrHbrDJWP'
    b'EDNbZ13bMDSfGdRoxc+DEVeeOFuo1Y1pjPgvhGM5kiQ0pP4KX9geGwlfah1xM45dJ6NASDncW7u5QBW6lzgl7PJW5AxHuGDLTuw8'
    b'2uwlTYLFnqBTNGyl7sT4HPLsfZCernFGfGnou5gCx39qDuyBuc/z83YTfVk653tRAsQZKn2lntah0ipQI2Bg+xq593denRd4Trp4'
    b'P1IGJUJJQSJzgyhvKe5XkfOKHTJqDpFlfUWyYeGgZWKoJ9RJJoaK/dJJof0JzbKgFXMG/Ux5OAdsMdoDbyOPBuuGOU9vgQ9FMsi0'
    b'herw2fKxTzDRQ1eb+QkXEKXQD4s0RH90g7LBloFl6dvE1oQKxKNC88W/P7Ct5CzfCh5/+VDuBy1DBsxuWnWg41F3yhrb36pazDld'
    b'FLiigPFOp1Ly4Jh5/PTIw0pWGzQoVUEyLzbjlFXDp+RVB6ubdXbzNvXrYP1vJzMu8/8suz/juhEHYNhWeVAggXL6M2bkFGFCyfHH'
    b'nh0rUB3f0Ji/LH2iuN/195sodZCu/WAVezuQLPSlYHoAQFizK3DLgVq4pXRLzeIzZAGd+ubi6Zl9KTEw5xPvZ4xfcj60TMh1rzl0'
    b'754kRTYjo0kM01MIaYGeu6/Xwe0XU5+14TD5N6LdCM9D6hfjyj7LUb5UVgFbDaP1eMHs2sXdcOswzwXOVJCFj9345RkRxqiNYSNd'
    b'rDKuAEjLKdFifVjsCxHQQTEpCGilLX22WdYUBAAqBMMWn9oEEaoXfNGCqVo9I2Ys8ErjGB20kVBPoCfD+ZjeGBk3P63qF8NrWIjs'
    b'OA3du65Qx0kLMky5t+dyk3bmC5AvPNN0mjl5SAmv1zbewyXvr/T7sCjE+VIcEa+UOyxPR0nyKHPhHcJecyDcxXvDiltS8g6AycuE'
    b'EBYfcZvgmRY/l6nnR8JZtkJ7NXdiohhb4sFEQ0DnxXdlcvgA+/tLmg0/qWxbpsTnaEgKyHyLuOtnqfQWRDhaT1g+cKnVu/I2GkBt'
    b'rO0OpBzV9Um6Mpx3M0aRMPWVSDDMiyCoirOODaNS3apZFSocJTidJxuyjkhvtJpH7/EYqt9LVTnXMkTyWmgualvaF0U32MeI7iv5'
    b'rZ6kYyExx8xUbMPk8mDe6kbpCjwSKzzmiJPdfZRrKk1e1EQUKu5ggBnzuiTFpTEjQf4ach8CdfH8mw2SdJYOxQ9B2uvEitf06A3b'
    b'A1UeIR1tE79hoB0TLzY2hV0NsvdZ24kuZ6fFyq0yEA/+7uo6yo+NuJjl8LSxY7CesEtAMiNCDmDvWo45tKb/p/k0PezFbUP8s/Sf'
    b'l2C6Bzi9aFD4MHiZtJX+NX6j44tsNwM77XTMEfEWUYrZAUE7fQkTkU5eYj3KFQ6cNOfvp1fKZUIDs55e01AVSrioykOkPesSysDw'
    b'fhVn1L1Qe/11mSA4mFX6SRdz/4LPgd3e2YFmZSpZx3GtXMxAbr/unBJNLgFK5KibHxuUKrNQ2dZl083E4PiCaT2PgQWBsOojQnwX'
    b'LKwy9WxUPguywxVm/X56vCC2Ze2LBys9LKXvv0J+XwgqAVcmnkz/TFd11mounqdv+ipeffsKjJK3dzOwQ01yXykSphxxyPZUC2zC'
    b'Mfo3ttSWEimFbkdDyq42aZAF5WdnykVEEV/8SnKTmLsgzFk7xU0Q9GS/ns4A1hrl46YvcQvf3M+2ULCQ3F4famJFGFWdYWLHvu6p'
    b'4C3q7A0oAHAG3RPCpaZ+lRE7tO63R8KZWWkI2c7J6mJtDd4bPNP8cpR2hgrLi+Ex2Cw1/teqdixoRoafNAdV24ACm+DDyKP7+k6f'
    b'B8o8Uc23n4voiyAlKxjzo91kLZ+IAlS7cktvyPVLQ931xuj2T/NeWj24kpDjZbpDtx7Vu2OvKX+rzqWs5/TZFO2Gaqwm0j6sifum'
    b'/VNRcYtAqqoabGeZ9E5ijZDKPnu4Rniq44fhQY2icaciRfs3cf8QRDlUpeTdQGYKxx/6UC2Dg5o3mhF13rOfXfeP5CbOrKC7wLK3'
    b'iqlDEleE4I3cJ4uzasUiH9r8QAX452/omPfxUUtBwDrFpKp6zyiu4qWn0erpc3tAY4JZayJPdAUABxtMF3v603W7cPzwm4ExBYkk'
    b'C82/bikIYBcIonjvnbekOxB1v5FeV3w9r+izQUPosrSRtngFr6kEUOBsbeNh4qD0F8Ul7/gxUaBNsiBtibStc3UMCmCi1Ri2T1y4'
    b'fm3G63SaC3SzGtFcc1ofkGBjDEtNiQwv9pDtx9pV3rNsxwyn1rEX0VN1njSGMCotkNwvFimzOFbnBHnnT0bS4Fg67U+4wQLRmvgC'
    b'K5G+06BAts/xyH8K3MscPmujEDGEhmNiIOgIREn9KUkk7JqtSm4eC3TeP9zUW9a1v7MxkWBDlZycaXCdToSXI0P/MSo5NekjemdS'
    b'JOutX3RFbE3kU6NPgQEJb1StWvV45b+ui8uj6a8c/m6vOgP/Sj56ZkRUne9tbCKI87HjrMkDeWJNU41BtrDRlN5IFLtr9iGhhNzA'
    b'iTZdvMme5e2heEvxPISy6t8tWFdxGZlefv6mIe3bURk8gymarILlZJ5GoR07Q0q+Y/16S+FFfRHbUHO36LziUGKyaNEV57Ao81wD'
    b'0dy0oC2QZsfvqYOu38pHqb3Lg0cJZs9wnzcaIOaeJ2mx6FBdBjIp3jIW/jKmZvJCG/f4hhLbtqF12hlpMlkyi7jtI/+jq5Av80pK'
    b'DFvRU4Q4x4eFY5NWYZJdTVLKLo976Md4NNfEAi91k/YCTjEPrOyN6JQMGPqmmtqmLE5thT19lbAjynPLxMUPS+eBoxW9zP1hArei'
    b'5jKYiXUQti2yUPsa15G+bNP1kg0VmQxLTH8Ozg9rGVVC+lrxX7/nrb5utx73Xo6Z6mPhgSgznKaej9ZYAZUe83J/VJ3333wVCq19'
    b'GurEI72aBtjBxvE0sgNDjqp+O0Kl6nNZOzGBSBG0nxCzQTRiaztNdIPqN4Lb7wXo90y0ZR+SCcNqP22MnoODCRdqIuW06QBx1bRP'
    b'ZnkdJRGGo1BBNxviTpykuJIdRBcIuLnNjCfCYHamtWeVNRSMJBkRI5mzGicXMhIG2xy6GBF+eqUQ2Iohrm3oqCpvoHcIH/oTXExw'
    b'tiYiQeJ3qJaUi8HWdlDqp/N88xJuyoI2GmMG+u3WpeodeXW2HW6IZAZ2CpnVc574wjveNgUmz5DExlA4953LAs8Au33hsDnDZ0ga'
    b'h+XM03Cb10nLcLS2FOf3c7Kb6czTFhORtGSxNWNcK+MXygXO5AwignYHVzyJNX3rHHExfJ+M7aFXB8Qx46AZBz3kmBbOTEijk3o6'
    b'mc47TawgBwXv9Z+2KI4SavrRkDOvPoX2gcO+Cz1Ylb5Scg7hBKiez0YqMzlpB/i3NCootmFxv6V7UaJWS3nOpNcbkWbqfh/PPiEe'
    b'uDLjDyfxNpJ8T3emM0HuK6xMUOsIGPMsUflJ93LtYANbO7AckJIakjCtOLCUT/8O1SVHatHH/5dgdFQIiKm2msWnM3nYmn1MN9Hb'
    b'F5ocrssqtdx29Oswg+sT8tMvyLaNv2Zx8boDiZIjF6wGy4TOWm+aT9bdj5FTxsdW0oV6KqmcWb0hcvDkrf3+hG9G/jW/W2RJ5a6y'
    b'tx3XUY7eASzWz4QoFQ0C5JVGzZ9RaJmsdmE+6QmihAh0pKUWlgamXCUqG1DUfd/kfzvl3Mvk/xmACbQt6b8/7HDxMDBkoNCM32dV'
    b'Iw7DOBbNYKtZa6IJIE+7Guq1r1w17ldKn0VCBPTDt8xcezi4dD/aLMWB2pPei8boRMqttMgcD4pnHKPEh5VWOJ9ctZcpB9VgS+lo'
    b'edh+xg9dOe6gDOhxGyu+m14JG8lICHYJ/VvTsjYRsmSpzxsF6HyFkuTtZrPnH03y7/com9XrVrGqGp5hyTISe7RM2+aFD5QLyq2B'
    b'WwjVJOj/oTVVHW2yXIwo9bRD9KcfuDoYc3MYmtf+YBbBZcnv1lMTOkEF5AhqM8KU+AoGLQg0iCEyBv8Q6mYDMjYPwY4QirbuRt/t'
    b'eqn/yTuFiLOgKRa9O/VOn28yELKOcdEQ3h4bS7BT/z4TG7An5/wSTkq82KrgmRqFJ88fUbLtiEP9hoel2DyH0GNHTsh3ma+3FdPL'
    b'bXmVxxvyCet0hGy0TUWiry90oUs6PhcuosyFpnDU4qIoZ4Avir7m62oB2s+SS9wfdV5jLDCytymlnGRCf/O5AliC2YHEbNf1t88/'
    b'wostxgNMfDkCTDwNvLTS99VIxORIxcT05AD7ljIMAS0daXTMzY3fpqZUjgKVyzvO/jGcGdN4x6PfsFd9RN70ElAf/vZccy/bNzaK'
    b'P2xc4Fybp7ovByMeOL+QwUkE2sAmAAa1RIFxPtVD/87PRFvef1/mMVxn4qS1nSXRNGMmY68LAuX5D/g8xKzTzjq3JxHCbbbG2rR1'
    b'G0/jCLGFzzs4f0z3FwEu5aVXIZrN4p7AKNpbw9lhrRIkSVX2rjgfe84qkBm3/aoim4A9RmpmhKSMjNgp1YuXHYUHkwOXE7XUuhJw'
    b'Mt+cgfU0tLc9FlRe7hVZyi4JDm2xViOr59QeBhmV0ChODft3IaD9gU33KdP0azUolChXEdkMom01NdJ3bz1qmiZNAk5ANAQnxGVh'
    b'eupyRKNopuxCVhEyXKs6i6oP72eaZrDAx5PxeH/Qob2TdRRfMFWPS7db7HaaiR734YJ8Cb00aseTbE7V3bVs+ft8lmy4o4bHb1JZ'
    b'kfooy7nnm2L+/KO08C4GmkdGSg6xQBqnhhQBldVSYjSr3wWT9DyRCytOAXQOZcLtR7bquk72djkWn5yFwscP/v1s+UtPWnzZc6rZ'
    b'3A8OEupiCRKU4JRgvNOfvizkJp9/R5gQ79Gf5vnRB3mF967xDe4le94yrXOdop1B1GwJnorn11ET7PUUaLLwFhs0YWyErnGBqG1S'
    b'+nQCidvNdUoGa+bwsR9qlrrpjIie9AaTyk2oYUK7uHS+91HaR1Os3TBWL9RZ/L1IBwqcq7K+TIlmZjwFzMpJsP3qJKFv3WCHJeDC'
    b'tZnPKXDFRMHkwUivnVX6w5RLHnhgg1yMJyh+TKiZKeBllFgSNYiXIsbWrBxYUdMk/IanaIDkbSixHCWuIesXlsgjBwxpPY3DjPue'
    b'H6e8wYF18zZ/mvtuNHV9De8NXnjQPy1aTuJDjqqDRhPB6xY7/elJ/qA2rpe8jtL++fLzqHjiZ/Uo1Xhej0bzphkO+F0peEfBRa2p'
    b'+PA/zpXvcraLqvMWyzOBdUWdoARWi8AhnrMY/6Q6QvvMflpU0D3Bugj5HTkyVDNOCUt6hZIBrOSSp4BgHTr8hK4n2XWVQcSni/I4'
    b'tc1lbaVhbsFW97+vXizIYzK4i3Ie8yi06On6oJBGgRIqZPeJsSM94AYtrQWvNWkE7AiMxRmENxA5du5rBq9WeWktCN6OuknRsdlf'
    b'PlNkgbydLQVHalx5i6DxWyEZhjpf2wY4zULIIzDRj7HKyJAZJdVWlGUgit9oWJImWXtJ35GRxjHBSQYf4I4pwNicakU4kGrTprqA'
    b'0IRkvBsBL2UtK7GnmPlO+zXQg8+24ZOY3GdnXIvgGIXMOhhhFkGaQRVteQ3D5bzVW1zpdjwGF3njzaDAokT4gQOxU5tb9gjJsCNb'
    b'dLXv72KANabO8EIdqcNFDhsdqbEA5yIAuXUxSXHqmaMgR7IlQtje6ry2iZmn/L5eoH5MoAVpAvxAJ4zQDflXsq8hk+OHZPmdVYxM'
    b'JCzpHKSs5DP92xrEFXHpj9OUCDjJ8Tx487p+F1Klnl3LIhMr9Pj6YmDME8JlHq2QB9hMBMkjIt9k4JxphnlHgddbnqonnIhMtKkU'
    b'qSz9cvXSJAUEYWJ84Y7ELpy75gqWBh0Z6ZoqjB4ZlYI+KP47C+UQzM3LwFczXZYdnV8nrXXWIDY9/Zf8q+kgw6dQBjJIYkEBWdns'
    b'DBMFeY4SElwwCOTDo9VTODodK6WGyuGY4XzIX72CzGT4oEYJN40rJ3tETefZjYSz7wjhfM2xow63s4LmeBKjLHsd5C5eO0ETjFzl'
    b'7rfhfYwl3ySG0TzjOnFQ6FDERe33sCozWTB7BApOFkmPdwXHO4dpJ9XrbPDxWVom2uTxIrOe4jB1xBFY/hNdJH1T7gu9xJ+JsEwp'
    b'omVAQgVCfys4wfkABHH+jtBi+A4sUCAvdV79Pj4NgSIUT1I8xQvO5Tltjr2QUiH7zMHQ/stxjyrlUwasdR6qe3ckBbiGBNlFXnRc'
    b'JdcBOVs2D+CV1fl8Y0FxWx4yqxOT1mxWsW9PzyfBlCo64oZaTIkpP3m0jkI27E9U9dEBD2JfP9/Z57NWYAbonhLsVzQ6p1rHpvqk'
    b'mgdPJ6Y3I5DLTbdlJ9VPl/+drA5wDOwCfG6PavMf1qke/RVVI4OXbbp50+dqLN2Hr+6nRRCnjK7J8xR/CbwwHXRQM6bA5L4TFrOQ'
    b'za4hwYuJNLSkUKNBBV2GrpJmHuQRTSMgswEUG6geJE8Tq8m+36GyHYh6wXJHEN3BFKubfrsIbzFA+cFZVZ/F7JnFepyDdwDMvYzV'
    b'miUPuWJfGlMeVgwfn+/UszjPN2AFPt5K9FD1mck/0XUUnDne1dD2gNT+DmagJu/z362lWENzmKhlMoe1i70pr5lkg2N3SF4iLfg+'
    b'r3Zn3yMVcPc7l958exhQqGdIrtU72rbMNsld2Maztu5B5KU9ZIKEXGH3oQYj4Kfhhkm8U2mxmzBIwB0SNxL95Zpr2TAxPqxKtp3L'
    b'mqbUKmn4uVhG/XG8vvvu+y62ilMyHlMxqUCFfmQBToGOPvJEAdnLye9XQUQKw4syVcjAtd6DpHxNr5RfFx7Hjxqv2tk1R7BHgnym'
    b'7cgvw/5hoyzawnArv4PDBPriqbvQhkwSTHnDLHMnmzcqRKGrYRlPeyxjP7oe08G/irIb4uVPDNTOtBIEWlRs7hMCT6bbqGm730pj'
    b'fSVIPu9F8qVVVzbRhZ9BWFNRZSXJbJc6NAiUENKnyaXC4f4OTKcPOXciDTk7EYZJ36VNuuBiIdlsJ7vvAj+Wx3GoNVzwwgme/oWF'
    b'8KK6ypnTZ52jvz1yPlDLwu0QV1HZ66UOPxo/8RlfWSP+4KDqKxJdr1rVclMCf1jvbOlzmAkM8Z+9WVgqVoKp+y7GhhBC1bLTnVaP'
    b'nF8nvLF52yN1vrFladZzvuCrZynzeZZLPN8li3j3xZy8BsHps8DXFcPD8his2vyX6eYyNo2YuqNPY+dR7iJRgjAfwhpABQTj5dmo'
    b'rfJkm3AYDoNhJaGLeTDpzf4ZF3R77Sqo+WY1Wrg7Lj3nqKJjtgMcpzlwv4kjJZfh79Mu9POe0jvNtRanEpgkXRN9UI7t4HEh7mfv'
    b'j7vOvtLZugxrOCpC7Jk36erXYL8IemwMekjhFtqardOTJrPHtZIgNfrPO7VKwdIjw37Yx+LF7uChVqqPqgMfIvPdOfVyVA3qg86V'
    b'alZEvPWbdLQqw3OPmO/umhL0jjX7Qz8Drhu6CVVUmmtCE5KsNTPjT4W9Bv5c/0cHRefjWvLwOpRlS+nJ++KG31g9mvihFvFjmtGA'
    b'HBWCaLnrsMTfgzCHx/SScabp0KJT/J4DK3gfiO2XKjVVclo+AHkx74lwxwcMgnObL/MR2WY9eUvMO0B0aP0cOhVXC4ukrYBKPsct'
    b'U01MCbtWR37p8rfw//d7nCHQ5Jv1Cfyb5+NSogBViAeeiOLZcsuzVqAcB4VCf0xjGZuIMUmZZph58X5EVIFXLE5DSBoa7Zu4WCsf'
    b'PfXdyXYkgfPSbdxTez/EWF5s5yJVmL7lQWsI8CEsf8XITJUES3ikw58wbmGMaztlir6Bo0fVIl302Af4ZeZb9q1kPD+UVT8kfn5l'
    b'0m8d+/Kz5L1isblMoAiWTnxcqjbujNSAIeHHRxLVCQYasV5XM+DOtm5ZYFPNfo+48aCzIb3+0ySS/LBEIk8qIgWc6NLjdHF16Ye4'
    b'UgVEg7TkGZKGkJEy1Fnyiy6GDkaP2C0N+Jbygv5iyKC9tsidG/4QvL6Y1Xwkbj+8iZdtsM32Cpq2xHKlXps9lfo7qYOM4X+2pR/o'
    b'gYxprdmJ7aboaiEnF19oTz1qTYldp90xkQRIbj6GsVByjiJtEplJVqTfDTh0eDdHMsWMtONjEDzrh1V/8/Z1iFpwhEsTrng3lrS1'
    b'Hs8JCbHPLNfuFgC1N4YcoO8Q7SgC7L8DvOCszhxRFcKGyliOOX6Q7ehtkfEKdzOB6MprqmY/i1q7SjK1CPomUNk9VHNTn9xUx44T'
    b'jP8K2Rbox8VQwwd09Tp+UWl4gSIP+3j7V/yBvlzZ+D+N0qmwsTehFDr7i5fvG+3G+lOK0trDc0ypOzsQMzyqvVZxxYYT1RnoRlZK'
    b'Eb26CwP2c0Ck1Mda0KdrZNzm+GEDgvVuSUH34z+ZrrMeOdLRn1AfisIgOYcKT6sumnuLKeQ1AEDNT54LnDZrE2PCXyFyYaFPomnt'
    b'u9sfYfOd4pytdbfnE1VimfZKUPRTQ0gZgiAjOV4vG/y7K7dpfUF7qV419ud6CwMp37IeaxwmvbhXMaiVoPl0bTK4AWnnRX0uA7M0'
    b'GGqOYDRmWtw4pY3HZyPNJUMd9vrrJqYtNjxPW+gZvKolQO7AP60L5egfIculTsLIoCZXpY/17heKcdV6G17za5cxseHg/oLRvT1Z'
    b'4CKG1fyvwTK248CQh8c+QdH37V+CKP7Ttpq5rNNqu+85i0zOYzAWcfkqN+jXZixNnJeZTdqTizhaGOG2Ry/I0kuZZBLwyxGfeE/r'
    b'1OvPN3y5uc0rbohvH8Spqur7Y+P5oAlLQkIey+/3UfEnkU7v3+bnzwPYmy96XtBkJmEsVKhEzGvBekwY77QaxMwSz7E+Exje8j9l'
    b't294zfNgpFkEyQ5vEb+VJSD0vhz7zWAgg/f8fp/E6kN7oiARNirNjfdciNKgBbQhBLB7Pt9vmtZdyPiWQTdXdBAUxLFQ+sG+UG/q'
    b's37dyYtD9DBaqXWF+iVpFNpTDXWDb6gDzxvDgGQ8j765q0nUCDJHRjoKf+RQeNJghcaR3dTQL9N+1Y6+0hcbZz0JckV5kyERv2Bo'
    b'y2CV/HGooljx10TYv+PKituMEIYanXXT1NWWw2ngbDsXXa17yy/4KO49CUgcbbBgmsyQCy81VRao++XyVqUJMR57WbozQ6d23ImT'
    b'WNA18+op5ovEBgwMBKqRq7i8PWbCQjB0Bd3my2iGVOVTpQY+oBD60tM3+U57HEpkgQhTNSoHM/grwdmYRgYH/xE+YC6jnyyYFeHU'
    b'fmSEZXjKxZAQvFFxZsKACpoJeXhinBn+d3lkfjCih40BS8LA9SSbDWORwUiwyaRqfwdjI/gDf6birSIJfsBOLGACoefkHTnXMqrs'
    b'TjjJN5s1c7zZRL33ZJxbtkxRLKkpaqKm3ZZ9rbdKluz+B/zAOmxmuI8gvvPKYutaqYAk0VZ/g7w41qSG96PWEIulGjQ0F36f+C1p'
    b'TsbTV90NghLjepJSEUPjFpyPpMGpR7m5Ge/K3kMxPDa7vxomwc9R/DgDqzKVBjtPRckwRl2FWYIvImRsf0wUo8Iw9Y39GTqcnmrm'
    b'qD37P6cKffDH6XQWWOLJCueENEuPA2kpr94I3EHi8FLsnEODa0GVy/pPjVN+uZyFSkz37yrKrPNq1u83TiNfWWvXoj8clswOVI9t'
    b'0tKVCJ+O+aTlyIDzeRFreTZS51lriDSPAhoa9hPKeyQ86n1r+yolQk/USgJh+4NB9VkxXiLff0CFG5i7aIuDeFVb7gcK0gHSnlrN'
    b'IdMd8V4y1WLNqh+MtMB7iuWaJwt+fZvXOgmejv83jTwOZGeGaXTv0rmfiSs5Z0UFtSEQh/sIeY3PJQI8xgIreJLKOxF2gShC/zRp'
    b'YtpJ3sqgoUM/QWlqF6u9E6y/3VeVuvLcdpVqCI9/b2oP4tt5C+rejuvdoZqkQKsOjBlGtvYWT4KT2ncpUHIEYOAD4JIP2tG0HP5c'
    b'jw4f1bVlnj686gY/x7yvXWmbvqxe8REEni6I5uLu+L5923PkUDqIPVsWLdvIx9EIHP9OSdtqcvx8IOVds9L5Si8acL/hvZVG+TTz'
    b'6+uaQ2zLqEeRj2M2X1ONLR+L5C0rdn2yNBLS5dXnXAd0ayZDnimvRgcmzEl8KWD7yqT2Tw/jB2u46KCt/b8Gl1tBr1uiBFyvp/Oi'
    b'b0u5W29Tb6dS0/Oir3zipnpXDr0HPyMoXNbuUt/f3ldvHgXPnTi6uO6a7OdKpuhoKx5xtCJ8jj/PRLoEXWeWz21OqYkNF4dLtaqo'
    b'CctiAe4i+f/+XVQDbtBRgGoSbTwKa/kfxuRnwA8/ylgUesTJp74b0VWPBjiyMcANcEsqw21cdgRjNx04Bj/RB41Hw4BvCIIvCdjn'
    b'BxJyS93Z1hEH+NBekYW9d9e23rxQDPy1PfQGMr4/Qxgvl3UPIhaIRJ1jC4+RxHzv9PjhprwN0trE8ChY5HHsE7K1Nff0p9CP+S0F'
    b'cKtD87/DYygq+v5Wfah1Z86uxqeFFp/qOHAcow8LOr5/47b7oM+aS49w+J+h9BehZlQQHLcft9vljBfZZZgSwpAj9XrJl6Gn77XB'
    b'r8fJd11qb6zURyGr57+Kf4JlLQhcUEE1FT+unB4WW7oHgd3nAoy/pT3OsiKHoWc2WGiWONrcFK8WCJw/f+StcEJGVBA0JTkd0hyH'
    b'gNE1rqA1FS2IIgbxhkN9SV8OmfhuWc5r+LpgMXHTA4a+HCRpf3REOwjoJ+6Dd07jfrUZb8LpzbeU7BTcszWITLZsBnZOfWQoSplR'
    b'mAJMkAvS8EX7QYGgGZB4jZWdfwnHNH+ChpSF8nNlzqKXhMs0lkmSGt7tQEYfESosOBkcreLGodgM1Et5mnJCPIxqQJhJ/2CiKHFJ'
    b'CHtwDU6gXe9vheOunTnZ7GK2sjhrOmg3Vs8bLkp5iax2xUn+8LY18b3ucJm876LDsw6OzCo6xGvcKNDFp9ZORS/NAn8+8lEQgMYa'
    b'Wh1rR76gPzfcu6qeAhvT886vCmnhNuvoyf/6NfbX7RGtZgrWiMZwDlr0uFcZmklarTjTc6tqcq8EOzco++tCmsh/Bj1xcBK8lDQo'
    b'dzkfoxutQyJ7tYU7wVbL9ipHRkzoVDO2LkmBSNQ2Y6BUhvwjkVIMyOmLaUU8YMUPT4ZBPlLefkB6QAkNLSW55gaWuIoskJXtSYuG'
    b'cEzOL4lvzy77kk8v5FPIL0qLtJnEVqwhPo3EM/WN5rM/6f/bF7MO3QK5MVQFhQG9mnSNwpz4QlaAMcgSOwQ5Snl0luPO7mfIg9a7'
    b'6WW5DCVlEuRnkThIAAVkz4inmXYyP4GLOkuP9V5f0/Co8iXb16Cz1wHdMvX/O5FpmrkUVJbsnPc3MftxOzj3GOzc4o3jtLuTVnG8'
    b'7JarujG+RxdtPIDcjziRPXzAsJBh7zrzLg15GM1cTpG7+WycYUUxlVJ1pVTjR9lAiR95BYnb5RINZlvi+gqxmBW/VgRBX9OWNmQi'
    b'TFqP77YjWbgu5MrMXynzUWeRUmTxPa7Dlx7aXLwO/D5H8k3qyWHK5iR7k4V7NiGMvtyU77Wqshz+//CE67TD/IujhMTfRjPgCLkp'
    b'azAWeHqDG5hggpHwfaNABSHEih0yp/1Q91shueYlZ0cFOXz418MMAB6uc0Uj3A5+r98cpSQK0nHh5gJD/fVAXz+8zsp/8w90ce3T'
    b'kW6PgrB/Nu5aHA1lUgq8FPzoR0fb6cU0D1iyPIpYd/ShvRcgDDgNSWZm3bNMgkXmsEe5hKCh+9cqK8XD1QSAmLxErHDDN2q7+XPr'
    b'PviAjQ9+XRZ+ZAbKnOhXhxMGvM7iXY0IxH6M125doRjV/jeN7ppME/WoshYqhPnk6FK6BYcZlb3qBm+EOA0W5Q0qg50mg4T/lohb'
    b'AybMB4P9gbLJbXdoKtodIltFtsMVNm7C6qvFyQzi+CGtM048xKRC5iJ0MwIbXENtDAvPyOZmp8+1YCx2gIAiivRa8wtPF7VMiFmS'
    b'QyHj6PrFIfI/s6/FqPocZRDdqvXqBuIp1qvH2q+vYy8gydAHZOAm5ZtVK4YlDSEAtypSoPCmemdvNJ/6jyIZ+ZcmAkCOAuMLpUc+'
    b'QocEX9m4RvIjF9n9078VqLRD1ThZD/OwYQ90sxnM/1D4t1YhNWUAhehldSz6gKq34s/fl67Iv4B8WwGNs8Bx6xtqyjNmaymxzhNN'
    b'MsjlFMKohenFqAqSLePBrsZT8i8+dqj/LAKi+sj6sDtUAjupngPi3xeyHW+Diw/s1afWrCrGdytg0eHeBg7rm+N/qJhVMeA7RjMR'
    b'8lt8sixFTwaoaKzfuMt9mikUwZY8RwqTkOU9KOMx8MIH7CJyWOEDhEPiHiBRFAGGL+7wQf1TIBWCnZav2PyfLH5Xdc5qdup9rU/R'
    b'To6hg66fLF2V8M1RxIsh9G/WdhOKqZ/KGFChXwr7L4gjLJRMEi9hyi61ghZOEREu69Q2n4jnP5F5R/dptuE6QzwJzpH2LFmHla8v'
    b'PRfmVq9nY8TriBKwVrc1v+YLZbbaa7cvyJPlB0y1n1lmh1neff//LQqD08+HBt/nuFKKwhCIRdwRd957AlgNVW2JvOr8caXZ89ay'
    b'GaRKn+7GH2tb1EXzMXMaUhIS8h7oMXrBKY5Uo5BJFrpe/f7PbEsJHIcpoN7mckRIvhulMzU42i76pUZuhPcjxMxN9zg64tATdy4n'
    b'ER+gzWRqi75jxgfc7yvQ1PmpBzQg+V8FypAux5y5XgzoPSOaQvQ6oHs8dxX3rL0SOwE0oDsRBQHfPFrKOI+1NFhPqccaP2n6y8uc'
    b'aTcOBDyy85RtSjBZYknanlxmcBb9hvb8/x+3K+BXb+P7Cmi7ozNQx1Xd1XarnAmIENv7eV7pgBayLSF2UKIipxew8lEBCfPI0Ug3'
    b'KWv2uLwSwAs+Zm0aHgQyOy3xiIjSsILyX4VI+K/iflrPF0YdUYJosvpq9okJjXBG4cq1j0r1v/3QcFVaskOSm4Oyziulp4kI16RL'
    b'teMQnsT3l3rw4CoMzZODtgDgZ1l65xnQyNP91zkkbaBnYAcECZlqkwQs/PztTzlu20ya9KWgSh3xMWyZal6E4kJcEYN+/6nOR6tU'
    b'wFc24ju/L1dQe5Nuf3TJoyvDsDD67Ly3UeyBVuBrCsb40KKTGX4kpDwTclsZIFx963dzuIhpMQa9/rzwTWZgz/DgKgyrlO+UWqos'
    b'erYtTfKltLrBTPSc1LAdt/ZvZTmzsgrE3KVLVjLMirNrT4TBif+VVvX3yw5NgQwHbC9wjSVtncGAUSa4aJc9Hy65QzdCnhKdQ+BZ'
    b'5QCm1bjk9c115MAXEj26ziYesk/r/0aGVT97gq8Rl2wjJ1TJlczSoP1fzUH7sB0AZXdfuUPp019vTycXV9zpm2T6u6t5rKPx89EQ'
    b'jr98mftKbETVcMZoglLgUDVPSkU6mKUcSXex8Olz63XCjMgYDPD/6gyE4ka6JORF0fH97PVN8SDARyKG708wKnxvqYFk+rLuNWmk'
    b'kKf+HzqDx7TRTp0q6dzNx330met11+y+PLz/6z+oS4BkdPNFWlBwoeEB3J7vH7Lremff5NITWk/pvXYXu2Lwg2+p+W8IynUZUvIu'
    b'GpmHO2JgYk0o05HU//i+wU6WdMgOIZm4sYMnxLuPWdKL6i2QC0g8Uwmo2KpdQyyopOf2LVvy1HQZppIXS/eiJGXRTjs60ZPbJ0ph'
    b'B4f4ZdyWoSKBpE39b98zn2ZjclVf54K5AK+Ftd2rv8vcpT/mQPJHkc0PrcPGlwPUBUWno75QfD5+L7W7pzMkJ/ZHg0iT3D43zQnW'
    b'DN0pOPGuy8PsjMzPexM8efgz7BKbQtHQdbx6aQl6aPoolpTxbsD0Abyc60cBPcGRcbBTP0I6zp9/Bt9F1rJuPQ76m7yqhmOHIQy9'
    b'9P1YBAsa/qevsCD/PF6YZ1Dmeo5/vjl9aHnw3w+fuFf2Z8BRRxEkv+t8pfZ7u7CRsdPzD/EWdFYpvpbqjmNUmcPIPUKzHqDaTeFB'
    b'ysoWcP5GY64R19qR/q5gst1MpsiCNluFoAEYLs/06tgUNR4ze3A6aoTX3Ap0Nwe3eZzElJQ4P288p7xPFvinvBNwR7OxpBsq/+df'
    b'3ELlTF43UoXpVbs1VuDzTn7HwcCg5YDnb516VSFvtYDlGUyJl9jcWeuH9U6TrzrqRIlqe785tNd5TCXD9K/FmDi6fBVwuajtv88B'
    b'VQsWKWkxaPiNBuW2me97XgZZKG0QLYqicQBwNQv1nQTjvwG57NB1hnCi2fjXOPcQYe4LDAkoEjNZwbwjhuFQM8Qah8R/yURsww1H'
    b'vbDenYRxRDq+EpQPBWVfpFrza7qo18XdBiSgzJfKFhIeV2x55u+fa9+8sAExH53HZFaEjAdotgfs4BT8Dv6eamVhpY5Gs77SZ9ox'
    b'M2tcxOlq/vtu2+8yo4aU7Y7XetO2H54LJ7nlWWNTr8vec59RiwLzi4GE7/JiAEOo07OEvliT2epK0Qcr4j+S/cd0BAiS5huPEoTQ'
    b'w0ELdwXNrTTsn7J24LOL50Gk9+0nOJOCayPRBtrjjhQpqtBv6IwFxG/Xi9svNw3o+spRdm326Uoaoz+wQLf4WFJATKh+MKbm7ks5'
    b'NBIsKhZaMkdn6oVPf6lg39Bk40VL5AB5bgUCnlkAtiMnC+3TWqy/HzkBa2g+vIxChLhU2+cVGowD7+HTXhv0jy4m/k/S8ghJe6WU'
    b'REYOjfMSAN7vUMFI96uy/PT5XboaJjTqj775a6OuxRqTnGm6YysscYYhoIKZUEOvwVzdOueW2NOsrKnuS+WTN+MUs1EUosdMmyw+'
    b'oBGBQwMfQEYpsuKIXuDopAdV6/u9kbmx33801YbpsEhQJXoyBKXO6VmqQRIU96SFGOCdP7q9Eem+gO68uEdUQDrIYNHLQdwfrfNh'
    b'aIv/HTRgB+gHVEODa6Jr2yfZGUzhEhbrFersmx7nzXPP2UlmyZlayW77kwFkFYYXhFl5d6s90Pliemf7M9gBQTcfcb7qv+EX0ScT'
    b'NKB6c8XuqWiYN6vf64uibPyy6NbPvC+ssn+K8eJqatCJQt076iCnKwhXEVO87EYfS9AQksbzn5x7AHOJ9Rlx3Gz9yjXcXJRkt+7n'
    b'4s8dvrs5a44l6BM/gR3TeTf40ggYcdvRIJVkIDtXXtgDc0QpHt6hTfsqlZp2EsGWK7mVRwlb5Qdj9P87keEDtrYDX6oIu11Zp4N/'
    b'PQ2jPuLAwWfXzeoVKA+T3QmTQdpqsluvivJRgxROBlc8z8EpapA6SbV07cTCDcm1YRgAjOkV1IfJEzJ+2JfjfwafGZiBNO5+rt2o'
    b'Qi2OJgJVrAR8CpCkSHzXedKsd7QshduvOLW3eyF3aOMq7JYG1taVH2QFP3RCSsz3Y3OMVFiN/i2GpP8PK1QQoivHb2SmwTRa2vUU'
    b'G+i8pg43TECwTlyzhEkyKpv9g0HYXp7qLaJ2yBJ+BdK8pwr+BeVojHjx7Hz0VX650NjEER9byS6hQ9n/lRB9Xb8BIdzugm8dwln0'
    b'm/GorRv8PcznRP6IeYUCAfW5DEUP2y8URXj8oH1NR1suzLyWsmBCfkaZhM9FDql5k8SVN+F/vw0eRA9q6avbMZLPjLLdzlZY06Bt'
    b'zdFCnCsVroWkQWvjHnMaHbaFDrHA8O2FZKSmpcjznTwtecWY8Wj9H1CwnW13jgW4AIS+VzPFZJWFuZLh9RmuzrLOoQoaj0s8GxMg'
    b'EQtq4GYpk+Te2afxrjgW2B7rr6HLb3o2/djMFZ49k90hIQ+rlcHGslYVoYcU78d5bCy+npHnzgWUMk+HQ7Ek4eWfIn3IhXVdjonR'
    b'mt8JBg35iWfHuKTov+NKoiyykEXle1r9ueeBg4OjwIpTsTeujQaod4P0XKA1MXvKC6hnm5lrcEcWj9lTdsTLd/Wb4B3RnADtGMoS'
    b'HtP2/v760bwsgL//FE0Nuz1nfujGt3zn5aG/ucVTfbr7hGJRJIrzKnHTiEydsz/1AkrOv4tX7J3A5YIXcS8Fj0Ex80QvDs06C2gH'
    b'kKX1mqX1aiDYcLevPift387KhcR1l3jxTBzUl9fGARyUl1YQSJhrV3/3Cdz122HJV8+8Z+dMile2MqMQteMvLuY7zS1hNA/8HBk5'
    b'gCUXyeMxCplatzfBwzmfxbKk+/W7AxITBISf6EedWTEAEiC3zyRrZQGJn95/qDZHUjwhYTLe/qtvAOa9uxwilMcwplosSmC65l4V'
    b'2uRbz/+qV9G2okrkSE2A+u3ao+OhEQDw1wZN48t1LK34AR9iAai6Ez25u93bmrdifGNHkxcVTZ/U7bMiR89y4bWWFBRHLBJBQTR0'
    b'WziDm8TdQ1WrtACMyJCHk8YvBLj6ehOYIN9crGoG7zyHZ6XXxrjo8vdvamnZo88RjdrA0WRbNsJfN7/8GkmE2AxzJlpB0xeHo2rp'
    b'qVopEISYNtfHiDjNUvRUimivAzqhRYVWKyslbELOsq7S6ieO5V2m18w48X5/v+Cpp0ArcvFK/k8mfvrDNf2uV6BpCQZU8wMnwtkl'
    b'GO12Jb7kefLPNxmq2mGjO5/8BlehPxfYEtokAYkdn7EEiIh2UQTEm32B5/v1w23XdEy3aO9wxY0zn0PNJw0KH9Ko2v4zFORnI25l'
    b'3C8+a3VN120zV2TF+swBxLBrV8fD0VMo2o04+/I46yXV+vuSwOBHhMvejR1YJ5fUH/15IO0sLt6CMN0ibcCF9Ve8t8KcH/9Ucctr'
    b'sEqfECri0klZYWqHFXap9jbC56+Vqa14y51k9zFMIq42XN6jc4SGODmHsBz27ZAjWlUlnUt4+W6OsxhMBg+IcqbnGak86hxKNwk8'
    b'Qoc98xvYvIs3fLQweI5aI/pQyAxVEpkCOWBkZY3kkH9SJJZP82oFLalRsNBYSuXx9gxms8c0zQqgvVAUcdz8SlN/tHQ3wSJ7YuXG'
    b'zCXG8MBCI69vq42E49v0fJJe/Z1tXUhz3SDHt8EOuayv20HtRZXfpSWVfHiP/oore8VOa4ltFi4qgim4cMmzvD6AqSTL2fmgtZ/j'
    b'FRWAZNIo44bw6RzfC5qBrdOvgbvzAcAVqoqJ2d67121m8Y9HZAE9oshyMSy1v2IC5GDpD8dFYofW4QvdSfoa14ot0LApTMLG9Qnm'
    b'DrPdieAw/oIbn2Lwx9fXLdv93m9l/rwX1qPXEc3RitoCinu2dF4r/F8EnWHbAeZ1rvd/CwAxsu018rLhaps/g6CR4IQ4vwRRW+SC'
    b'0xrqOXBjQwNkM4ZMV/goLU/yVdjvGhkcEQpOqZuixgRE+0Wi1ABzOA41xwYMjozPiqv9yTqeGOjty4ZGRgRx9bF26aqeEaPmlnpj'
    b'qA20gVNsDGFjBxC3EYGvVH1qn4aMSKVJWj+/c3EO4Wxlb5r5Eds7vlvazVyE+j9Jhq+uDdBzaInzp6neTx4x2Rsn/U6lcIMNYgDC'
    b'CiPWq33BLzdzMbtEmhOyZSG9S2nGzu6Poua9mqk3YasDg/VDVll5ocHnVZMs4NhlnPluN7//J6cjWNxKzkx0uHSOfbdzld1hvqQu'
    b'hhmzzzO66M7STbA+42mf6gkqt1HlqSc5Te2dMcaaXjC22efxBOvJmjuO2Lp167e3bdv2jOmP3nzzP3Q1TCW8ufU/fJly77777o9E'
    b'PzH9QPTPnaVvUEfpvh52ciXwDCrzL1THD0Vv+Pgvf/zjH/+Os0wspOG/XZq6nOHfQJsWEYPyoj0r4as96owrxZpMUJlid/7Uec/J'
    b'DGBZjfGNHEaF8unKkIBYWVKFds4QDobysF3YFU97bnTyxOHNN9+8TUwDM//dO++88/k772whxsBHYqxKviAwrvL/krLsNr1p06Yg'
    b'fm/bFoFNflq1rjIQOiq7mTqom/gH+v8L7tdZOkJ5/0B0UhT3koj/ol+J/qWzThw8tIbhu26zz9CboTRtvWSv21RVQ0cQ9TP8HwbY'
    b'BZyhQDKE3NDDV15jjlTTi8Aj7Dp1qOzWdi9BeQjkGSqYZz3qCZc1YhDjflOMcqDEgImJfl2FqaV1PKG8f0eZaeHyDmX/TnQTQQMh'
    b'LPRfjF1dI9G1H1aZk9yT60z3VUlAKN8fvLtt699y7en7iDr+gXr477r4P5FCQu11i5n9PSd1hYfxO8xb+6toAcqHo1XEbkFIiEcI'
    b'MlP/uouqEINjjY0oNb6hylFyVfYZylk4aJgx8wWobjb+jZdktYuxGTsB8ZvFLRMz1IA5RH+TmBvmgSwoumoQ39+16w7l+4UFQKJ3'
    b'PFSBwfckoQFTKv1PXbQtXCeBXa61ua+uAsIa0cEkHPQbQcDQ4p+L/p3oGvVaSPwKTcVFJwZqp/tov3SITqoM8cbj4pFKW+PpOpus'
    b'zWN3qBRketiI7fbcq6POVN6IQwKF9Rk4Q81cPDJtc8Bn4oIl73Xmixl+6DdC46LHc3OmPtUJMcYPYBKYzoz3P0Q3RZUFhIVADEvM'
    b'bH9VZl4PEc5Qn8//rJMWwTnl2ZXuyfcR2ogo/e8qIHRf2Bz+AeHgMu/4VED/f0j6tOB6p5LgGjeone6mHYs3Ks3CKT/2iF69JrE9'
    b'xMSBjlAl94OhAwmnmylPqRyu4ullIaCHatQclEaIO6y9yWh5VNdoGE4oDeGxSTQRGoSYBO3hf7j3Zzy+QnSyxFRdBYTy/CsReVOZ'
    b'zT5VQGm7EA491PnD0hDgr0R/LPpV6b66Cgjl+RHlYX79/geGQT4VQMNRugRbcZ2f+tTEQO13pdsyvj9d95ZRng2icyrXw5C9YeYC'
    b't+o51x4S0CL2lG9O1HPPjv1B5XCYumytgZgRr3WKC6HzaBPsHdB1y7FRhxgDoXBQTPtN//eYv5qRUueXKR95E/P+e58qoLQQEIlZ'
    b'VabrLAT1iHa/uf0//i+Qfv9NVQHh4cXPpq9ZPEc8X4I1m9MlAXF6EoYZYm58HFiRucSa70kPk5mFaysknPe0NeRK7draeHmoj+1h'
    b'VkM2doSkFTMaLCVNWkRPQSlc/jBCxuX3iTpKWoYyynMOl1W9kOGuUpslJGYT831RjNKTgFCeZg3iFz4VMHOfnq4zBMT/bO7NW6Es'
    b'AFTmfxX1ICBimPJLGN/5z/zkJz/5Jz4dcJ5flJ71b7o966hD7RJj4Xm7RsdSBLVRfHnSFCYhFaUFt7S7rXVnS56um0hRh/LtNd9E'
    b'B80KaJ8eHejGCr8Ij4NW+1RXUNa+6ahgaB9tXaqRsIzluI5f9mFdb3hr3OcAZuaeBERZVdcx0Y+2b9/+e5B+b07pSUCozj9y8UpQ'
    b'mZ4EBP4NyvNRSUCc/OHm3b/t0wELiKPTzxr39WuexafHDtYAjloLbtgpzkIiRZCCiNm6kg5ShMGfocWntumtcrGOcEfJVOgtC4kj'
    b'lYb4sw3dGLaDixYOEBF6K1lfYXDl36SX1XFRlvJgiDlq9YuXsn4SQ9P1IyCA8u2ani0IRkv0EUQ9KX22BIQF00fkTQKCZ/PpQCsB'
    b'IfoDnx43MNze4vZ5QQw7I+KTmP8raudbdf46gsLCgL1hPqUcnazO7+phxeZxypjvPlbZ0d0mwXtgcKOf+kG3+tTAUJ0YJpN9AvWr'
    b'2X0UrWMiFnMNICBg4IOiGM9DCAxv6HJNdHTa0Snq/Ltee2qV6W2IMW1f+FXpOWbYFxoFhPJs2/q3etYGO8WYAOGw2ox6k57d6QGl'
    b'/4uy6o/WoHx0itgLiMWKzY2VyyuragDk9fXSis2+Nu2ZNegmi92DfePX9SJ6jsJbBhJX9bDLUJK2GCULZqF+/WdGg5gSEGpa3yHC'
    b'RwH9CggAwyov3pQMKX4qYkOX8IfQ8Qcl5v5lry7OKtOPDeI0gsrP8Su0Cp8OqB7sLWGDIJ9+93xfIwIExHsaYtBG8UNYk2wMaBL6'
    b'Hw5MzYJD+e/0sOQufju5KyQcWNgYGrt57aNWGsvIQTdKTx/r0D0mOtbvmEgvgd23TnjMRgzL1alB+gURnusmWgXCg4+TjED6EI9F'
    b'JWOIQQREM8oMDCMmzeLH27b9pZMrQ+V7EhBAeQ6WnuNas9ZSrtMC4igOWj49FpgOZRDGQlT+TTCse3Q6NobFR5JNot/wcU1AGCWb'
    b'36fms+EEo60bflH73duHR5eoksElwRKVcFnX/WLZSKTwhdBvAspc9DnW0LOnxjIJBYLNnHA6rtlj6SdRp4BIUPmYBnV9UM+WbpXp'
    b'R0C84by69kxHKGs7cc4C4kc+NRag11c7Y9ZtPxo0abRF0RXbImLhlI5n6dSiUAlKe17nuvpGlIEWojLYLVInfCZdeyygFxILq0rq'
    b'D6HpZqxgawflJVR3mvLczjDDp9LLv+6Xf5Ihhk8F9KII1HneZcfS07JfAeFZgz+ml+Y3433KKc0uzUUvfYZruFhlqFw/AoJFWnFt'
    b'lzmTnsVGzNBq/Jy4YY+NgRLNWG1sh9siYQuKNk6Hpv+n0Wrd02/xqQJKWwZ/0KlVZXDyUa+IcnTAGOvHzw9IN098B15MGCx1PFA1'
    b'aIXy4mrKBjoNO1urTrw2r3kYgZbSMsaezm1Hi1D5sQww06+AUJ4/MpPhDn1GdFr0a3pn6rJwwEGqkjt8M1S2ZwEBlG9zml3x8+At'
    b'in3kl/wvaQ8NbtgjDgK+bLSmzD6aMyI9KZ09Nfe5/dPjr0/DbbVNdttOWsaWqvYH2rTrS9OhlReAjRR043eJYgpGx/CN0Etc6dM9'
    b'Q3UgNE5ZOBxgGOJTM6DrHPSLr+yLMUqwgPglsw92v75WUUAsS2WaKRh629a/VV3/ytl7hnv8X1OfZ0ZOVhEQujaGyF2ilvdmoRHe'
    b'mi4y8kgzdmgIOu518gzEEGQ676fOuw+tV8fjHgoTQKaS16Pa9ZPKGx6TOkIXxV+VXAlGEn6gWKeRhhpS/fuytOqlvuIXTDzMtrMU'
    b'viaq1w1dqwi20a+hdC5g6z8BVehloXeqWPYlIFguzuzFUdEvTWgSTH3+oIqQ6QRPW6bZEegHPlUJys9ajoMWVNd8PIhdYowMkxgI'
    b'V5WYNC1S7Kitql1ia7jsjuuqO86zVRlc+RhanEodLqRrNmjYYwk9yAbbA9JQg+Xa/YSn22vtYZ2TZkAfgZmNs5bMO52cfNVx/56I'
    b'1Z9VgJBJ5KSRARoFwoajk8YG7v2Tn88bdFz6/7E7rx1d1g4xo5E0B+KnPO5TXVEKBJOGFvtauWqPHfQgd+lFYIThoZIbds9b+6vM'
    b'YUvflkyOZqJzaQiCESd6S6efsV/8/sickdEn1IawK+wXbXcSaWXD+W4Ji7bDX51nqMysW+WZPWsf4U4t4hqVVoWODfSAWHRjMZcF'
    b'RM8OVKpjqyUvTN7gMak0PtBFC4EPEQpOx/37LBLX1+1pw+GMjJaIUAUzwhQw83aVNqq2erCdAb1XqE4WfiEQaL+juxhrUOjBkhvq'
    b'J1aV6OW7rlZLUBmGCVdFlN2DVJWQWc7HoF5Lb6JMxVSTjiwFP1USDpeS4MjIGAbUFpllS0GOjkprHsiAqDoW0b7NL8khqhg6TxTs'
    b'QHXAQ41PfNxTdeoTeLwX+xVSHqFgreG6XuRGpSVHFdTA4x5upAVkh8tSX/mxV7w4TsbLjNkFtjK1kyfV7nBMqjTToLxMX6Yt+k8/'
    b'+uijfa8r0bXfMJ8k4XC6Ls1kJGGmPOuH7cseoQ/AslgCcbCUVkz/0PqyZsAL5Fwajoh2okXoWEx56ndoFyLSX3RyRkYBtQs6GdpX'
    b'WmHJoqpKzn7Kt5T8boNEhqpsjExQOQI1l2cAr6ntP+rTkwtL4/KD3yDNpyvDPX+zLQID0AFL76PevYthB2O3MOroeLc+2EHnwU9j'
    b'fOeRM4YGtY0t7sg2i3Z4luJomoHTb/x8YOKWgZGUTid0LGkSnQyXzVD+CJ0gomzYHUQ9LVcYa+hh1yEcxKhprQYvYyCrrMrzwQ7z'
    b'QSztERZIcq5xvJzHkh0NorINJGP+QO2CRVf0/CecRBrrLWhLycb1uqhjpGqdpw0SX3VNj17EycEwTWlid5iIUAaVYHtEioadjJbs'
    b'UdjX+ArprPIROVjHM/qwsShGv9el4UW6ZsojmiGQ0CYkuCYqOlVG76CtuJNBrY9Nb/V/pf5jCwjnO/3HIMnUY0ftoGz36ga30d3m'
    b'h+RrcaJfvhhr6AUwxkueYcloybZ7PTlRqUzseWhVriQc4mVjp2BKFbvFDhstz4pmCAflwQGGQDQMeUYmInDG3EBtYIU7kw/Vpl7S'
    b'kTgkzKIVK4T1mx2vZsR46Beqh1CKXDOt0uxpkePEgd7aL4GXkTbn3aBTldUpaw+HRBf0gostzvWCcZAihgQCAcFD3ReaNQQEktLX'
    b'iXDNTkFpdvh0xoRDHdOX0Rz9t4DaAB0P9ofULtEW8H7cpeMqtbUn9PtlnyucpvqF6goNRZSM91yr4zZ98wJ6EQ3WWr+cngwyys+4'
    b'rWF9Bi/czB5b++mIAGmwAisNQ9J++1AQ8guB0pMLbMb4wp0Iu7W11CoBgkDnkqH7Km0KTdTtlPYCU7MB1HbROrWdnmNC6hoY7qmL'
    b'OpOAmD9GyW6w9IwX45cDk77s071jelOeA2gEFg5XmoWD6mffggsedmBISgtwjjSPG+lh0FT8N2PcofbhNnfJQ1PaR1vPXp1Hk2A/'
    b'WHwiHhOt0G8CzyJcSE/GdjqZnmIzqCy2DMpRHiHEccamR/MeeikbzKDpJV1Fsvp0T3DPcMkaBAFBiwC3+o13GrEqQiDpGoz7UCf3'
    b'OH/DWg/9x9UVoyZOXuMTtSejJdw2mJFIw8nDSuu4xb7y4HfzMWWdFFAaGijMfRjhofbUk4Gb/CrL0oBo9+7M6KxGZ9ObUYGNikWc'
    b'PRHHy50kezuo3FMWNnhYFiqf/jO/fMTXwPYR0p4Got+MMWeE7lLabvcyzIFnLWKMwbfVdzxtrRGD46oqswzK95ptWHumpr670Mmk'
    b'v0662mg/m/LiNEh7o9600hn37NwJtQMMqJcUQwNemo8X9QF6CkCrMklLKLQB/ccSHTsbuedAPQxJreNO2yEalpK7DOlXRPPXmjzG'
    b'cMdzf+r99Xu9vz9xRRr8YPT/7lb+CsqPd+5ZhIHaxEH9Jl5q2pqfmbiemFpl6KhOp3aOcFC9TKsOFK9jXkAvCYMjkjReXr9CIsEf'
    b'd4uIeiDcZy+7RyBM/osiBAA9SvGBdH1iW37ofGMZmWq+Q0xH8KADOqKRnqMDchzJI3QUSt/lrBgKWefDULKl673yxq5YdCSU5QhT'
    b'izpu9tQMt8fjFlKpfbc1kma0gF2kC28yv8QLfCRnqQwEi8oSUBSnFyLwLNAxfB78kT72dX4ztTlt5HyPeXBdkx6j85iwopdcxuxB'
    b'3w0j5E0PJ+gA8GMIjcFj/wg/oOPahx9+8F1+W2i03exJee9W21kuwm61TO2mJ83B7fqo23OyOWCD6GgDyWgB9+DJkarQJPoREpRp'
    b'Lqe6MD4mewTOUYWtQ3nT0AKtouPQwveJ0YvhTNf4jBnDB99a3+MG31a/8VtY2izElbZGFLNmbltMM64XDWWrBNUbazOa2nNfnV6G'
    b'AfPpBaZoVMlwiZCoxU9Bda2y7eGI1M/w4DTDn7d20XUumt7EGw8fqmLwyqgfDB3KAkDfYqe9IPe2+yYeahxIGoba1ND2tFT9YXNI'
    b'7djHGX45GX0gCQlL3CR5cUxp3puzJ9CoqNc2hmljphqZ0nZ5wVfXoYXOo4WkeBMz7ycPPYYOfaeX9e4JPhTv30bJ43xXnZsRir4M'
    b'tSWmPBl+MLU+I5Shzj8iJi68c/uB6iUOZSEc3H7P696y5lAXkpBoMuy03IugKgjbZeHA+otYskuafpPWsAlKO6A9uAc60NxT6d4w'
    b'kGEEHb9NTcYIhJT3NPQ+J7FfRQh+fZ+ufjTKu9LMe1m/pw2OEuwqu1xpDDs+7He7PNXHUOd8Eg4+sut3tjnUDYSEXm5h4BFxxM+h'
    b'r702bKhiN+U3+G8DUor9tyYydYDyJCeZW6qjUT1VA1N6xKXQuY0k0RMp7f4q+0hkzITeHXE8nqYdOCmgdL4D3+3j1Nvr934L7rYR'
    b'0BOscaTFfvtVB7tu46yU9rw41I+A0L3iqUuYQ+pInRrb72XNYVjQC2YK9LAlcfJZR1is70edpz7V9WWPR4vl4qKunmxqSG+loUjz'
    b'tXXuCd8bXpxLXD9qMAIl+1P0Ab235L9wSszW7NG4yd8utrfTcZUFBKt5u35L5YkALf5mV10W7WGtqGv5Zuj7J+2DepLmwPfPU5nD'
    b'BgytF03Y8GJxFyRG3cU5Z+sJanjMTR9JQxjX33ZzHs6J8MREODXYHtwjHaDBIkRIo+cTpVWBDUMO/SeITcuoRPMVeh9MJ7KAaaeO'
    b'sTkM71D/b/kb4RdTDB8QGEpjE2cE8mK1A7RNbAvknWFbaAXVhx9E0hqO6no99/T+9syEpG+dpjJxystOULOAWAauj8gS7S1JOPAh'
    b'rMIx5m/L2J2AcIGhVf6GeyPiALzcaiMU8jlPO9sDQobGGvei424atu+1ocHqP37+p1WuJ4ebSYPeAdrhU/gk6HiWd+XZoePW0G7j'
    b'N9/ZTEecj2JnKf3f4xmpGB7quMWaANsetAy4QrraUuE+r7w7dP23dexZa6D96BvuatEmiYs6lrvMjz304pnLZg0FHyKpcn0FCU2g'
    b'rCgFHL3ZrM7aVnGJRqB8zVNjbMsWU2cIERKcnz0UU8MuB89FtaXnu57GuaoTBx+ExnxQR0Pgu+eNALHWEOI7inaI0NDCbkMvb+ZD'
    b'fQ8/Bx0jfojeGwZBNDq8EhfB/Dp+aCFxoFlIWOtoXoTXV1g315V8HMqrkrd02mkrYxagj8CmOZctrcszHH1vFEyDUR2bpjWKRg2B'
    b'RupGrPHtTO3BDSNsD05b6bQrPm6KzIJ+r3GvF16cNCb9PoOaS136vXj6HsQkfdhYRhVmXoQgFL21ju/5XWA4fraZoYHOoWUgAAgH'
    b'sFHHcy6z2+fY1Jn/oaXpGLFGnOc434669XutKO1fQWzSvnt41clQ6IKFQ/LVQeh3NXRnzBL0kXCnjh20Sh+J3mRHqXeoBapzCw1O'
    b'DS1mPxIQFko76B6LXi3S9JvxJ1oOvSENZw/nEAbKf8JCI+wY+v2A/7OQaJGE3SNu8GzyOuM5HNl7ZIH6XmLIDfpOy3knehZsBHip'
    b'FhqaGY1nPRKF20DnX/eMwxbXc8r/D6mOt/z+junaKfp0rLUhD98NRkYwWGgQCKY/TW16popIZCwDp66kwfYcEyJjFqCPsgQG1ZGP'
    b'hHBIY0B6jr4WerWCrrGrlYDQNV7x9TBehu1BaUyZfYog0G/WfyAgjnJOaQQKIT89WOpF17hX281/BIZ+U4Zes6GX89CFOAQHYRQn'
    b'zyoQALq2tK2Z3op+3pMwLO/LTEyMjtAM9PsA6bw3/0/aAVrgtJ/ANBMu5RrxX+BZlVYsrrM2ss+dA+m8r49FhfEYIaT/LNhjJoGh'
    b'y1Fdd0W53l6g8hip9/FsFkiprZ0s7j1j9KAPROCXTf5oUCHV1SBqCUSruta5V8dV9hkPC9iXMW3tXqiW+r3BjEHcAJayM3Y+7XNb'
    b'bISbnqufZgZ2Pkf4RDQt/ccLD6eti81z8Upb47pp8G1VZJhD9T0vekn3W4trr+piRgFfAYQbTHcYYebTSbBdsrDD65XZCIZKLJNO'
    b'wnC177/YSg4DpZ9/K/esc6xxwRjZsLW+0raX7Tx8Axs3g2HNrKGplaE02gfvqu8Q8nxz1ZG01U9KbY0o7fMv+vQ4Qh8rNvO1cCim'
    b'nPiIzYzWK1THYjXeEx5KUCdOOp8mY1gySul3uUdMsQhQP0mjB2IYQW8XKq7qJIAI57GfpLD9GDFJu1S+b/ea580ILdVZhh+qh3H6'
    b'NRqzhRrDr33luhBczgfDs+IxEczZMIULxCArlP6phSE9NXQLxokM04Jun4UDhruW2o2u+R1/FwyFMc2rI4KWdxrDxPSOlZcVlgVT'
    b'00srnevy7gvhqN+via6bea+Tz6cGBtqG6twgKozifv8I8DWttKiMEYYaLJ6LMS2WBIQFBgw60BiRRq868JVIS4ZTtONyY8VAxjnG'
    b'1GGF12+Y4QLuwS53QMm25MfyYdKKPUT1O3kJflRmav1Pxk2NoVs3TJ1bj1DwdXAYwhZyA6bTvR5sEmQRm5P8idy7N2yLaMGUQqRt'
    b'0Tt+1O8Zxo5n1xHhh5EWRp8hYBLIL0JI3kRYkIawIq30ndZzjvQoVILOpdmiYqoTKJ33/hHPoGMthkJdAxsX77BVW2r7jBkjDje4'
    b'TSKMYXzQZMDkuLMGbeJeNeAnVXfDVCjQuQi1r8ZVDG2UxlQeWsN5EQxU+ETod7LiF0zJ/ek/AqLQIPSb/UQI30/elo0TptK5iBSu'
    b'Y7EiVenYPa7QuNMW8voPozJMwVayUvSS16SghTUY8CwMqJPoSi3D7+lc0gIQhm2HPkDnd5uRi3tkqBDvQULUSS2he3mGb6r7Zd1F'
    b'w734Prn/jtfvBpW/S3WFb4wFAs+VhMTuQdtPxohAH5Nepdg0GPLvM8EoNU8hqt7k39AwNFBjxtsz+UMUtgMd8aZEENxUgyzsBJwX'
    b'wWgwdajq+r3W6vsMJ60EXWdjyqO/DeNtzll1D0Oo6kV1pif/+26zIsqDTQThil2hpfVf6c/5+Y4nLaUddC8rLSDSQivSnk1aT6fy'
    b'CAXljUVZSdjVCX0HjKyttIZL3LezZUwK3Bsz7x69gChpE/zf00oL6BdqQBjxqLswwAH938D42GPkWDcA9JtelzS2cSt2FjPzYgQM'
    b'W4UoBAkNVtdo6QoMUynPKV9jhpsxPa/LnyAAq+tEQBBZq6NVP92PNZ2TquMlhh0+HeDZzVBdNQi9c2wJPFthS+AoQngixAsbgv6j'
    b'OaEVFGtZ9CzYQ4gP0veq3mb4Osx4JK0h2bAgImDX1k4yRhD6yDQy/Apm9Awi5rUHUksBPTGagOptXnm4xj1mw+Y8+r/BvXrDfgj6'
    b'T/BdgpkmAfGay9P7t7TEWxBiOMNIN6Mxmykx8MUwQcckIDC+id/v/wp1IAxcpAEefoQ7ut8fw6XN6Vn13Kj3XP9KN2ZSHmYVImqY'
    b'yhVT0UrbYg0IO8czegfYd5Jj015nS8Jw4O8F/M1YZIVwKtqGnoEjNpViBiZjwqEPjfEPbeKmhUPSKqJndY/U91RYO6jel+l9zfRp'
    b'ui8JAZikOX4Brts48zDnj5aBUYzweG2DmKhhM8UIs8O4M3YvV1l8MziPx2YSELH2QUfKwCAIy7bbD+oc98Isx1UEloVb7JbuOiOc'
    b'u57rJRdpC2wOaSrYSVG/7yd675IwQpuqfccp3Se2mUO+BlS2NezXMW/oPB+hhsEqy2BON4YYdigNg91BGo6z1gLVDTMyFVfMouga'
    b'aQ0BavYMhlYaC9BwANrfPDRpBdWX3L1PtRrDI4Q4r3yM3+9EU1BeBA9luA7TqmgsM/wImoHWoHxsg3/Nw471pOu43b39/sjYAcrz'
    b'op+rPHtTDDNEp3TPb/k91dqDqz5sKnQUaFvcQ6yj8G9iN7ycpy/nOcwgNPJLSZtQw0gOVqjKNKChxXBQ3fTGMGaDvSJB6bvN8DAL'
    b'zNvRNdiMRN7QEJxcQOeTYTCY18/PytW/9/AD7Yqpysqqu/Kut4AIN2kxNNOC3MOnrQyIStc4vxAGDJ1wIONdF8+m+8GO81SrZxgU'
    b'qpdnxKchvnl6vxYM16XVvJ1nKDIaoIaxVI2SsW4xpUXD8e8rqML6PwxVk2EEhrEZ2gNQekwF0svSkzqZ9PsZLuhnw1BI6TA3GkAx'
    b'81GG0ve4d0+9ffgjICB07CsuhcqFkVV1nEgzIfq/00OP8ITUORafkQ8DYLGrGVqOzuEif1b5Bor/2A26xr3cC9dHGFgwJIcntEf2'
    b'0MgRnzLaQ42ERoy/QjHLQUNyI7qMoNBx1qJC0aDdkFG5Y4Wo7oW1BdgJMHY2LDlXGoa/0xYoDU5ELkdvzRAqhk/6HQJC9DEGysjY'
    b'GQ0CiRB6KpsWsBXRtZSGx+lB7oNzPAOE0PDzvBYVCDasLq57ujkBQZkEg6jQGNJv3Sd2p5eGdf2MCQPqrxrPizQcGpCFQ4NGIdqp'
    b'80PvbXSdu3QddpUu/CP0PxZ6eagwwysUJyOr/EwBspqSCE36+eAJGwQPK1vy7uxJQFCP8m5RXThVEbtib3pHOtew3kXnEFbE7MDQ'
    b'yrQnS7nR0hg6FNO5w4IFIkOJcLtPgsFHCNsLM0O1D2My5gFoOGrQL8NYJUERlnX/pjfer/PPzmYjQ4CJGYltsLKVc5PuCaY/Wuqt'
    b'6TlTpCw0kUID0u8kIG5WFBDLqRdCCHkYgUaysR3Tk877Ub5ZmCb87kLdC0F/EEQI8gaNwcQ7WF1RY8rI6Az1PoSjW65Gl+I3pAaX'
    b'fCgYjuB1t2pUjFtW27eLYH4EGQbOA6KG4ZH+IyCYQfm0CsNQXoQd4ZBoH4JBxzlfj6B74DnwceG+rpc1BlH6ZmgM+Lrk+JAZ9UMN'
    b'C5WZRojKHDMdLRohvfV2MQ5GuTl3rNE9wDjMFLRkCrQR3StLq5e10wBGFb53Zm0YRoQvB5pd+ial74OPxipRLU5VGRkdoYaGcxNj'
    b'e3rkax5uhP8EDdJaBTMJaBX0WOp183x6XdD7ZSMl7B/4iOBE1vD+/T3wFj2mtJeVv6/AMBkZA0NDDzwTUblR0xt6MH5bWNCIif60'
    b'UmnZl78P6P0RMYxt9ohVEUGDLQjCb4Xf/s8OWbtE0uCyUM4YEbgB06sx/EieedGAU2O24MAWQM+3WmnEnMwW9BbAP0Lv5z4JYBZk'
    b'oamxE3YIgiSAS0ICH46TonXKM6+3D8gYcTCOVyNlGpI4FBjFkiEzGnZq1G7YeA8yDEEDec4GztrXgIwL9A5iez0JBXwWELQxC+F3'
    b'Vbw/3idHpaG17aCMjnkhVcZ4gbGvGi6xKHDXRliEYdMNvjwfDzETgvMTTlpEUnqW3rDVeopJAOq/3gW2BIy5a0WhJYgipBvvyO8n'
    b'DMAloYARmPB4GItbep9mZIwdaMyiJCyYh0+xDQtG4AgjQD4PMxAqjlmRlepZWeOwZOzG1tNxKtnjA3vNsoend69imMUU7A2EQRIA'
    b'iZSeCMGJ4Nird4ANouNalIyMsYcaOVOPuHQzPVeo0rglc2zDKGVmOS5mwRHodRZD6TeOQd8Qk0ljmRvhwXWxp+gecGt+TPfD1Cle'
    b'lOwHgpALb01RwzOVn5XnT0MvlWeVbQy9RFlTyJifUOPHt4KFVwQrgZmYs78iBgmDXOpZlRaOWfwmraSCIzSwZaBt4M5Mz8xOU5tF'
    b'61QvRr7ndHxCZVityWIuVjOi0dyNcxTEbxHL0SPN/yHyLTHj67bCvkJ9bHa7Rv83ihBWDI2I18B9xKY4vr8GGwLP1eIZuH+GYHt0'
    b'Hk3p0Wy8zchoATHJIjHNA2IU1Gl6UHpfArkUU3llhmsmzsF89MYQ+Sgrwi8Dj0q0FWZSqBOmhBjyEP+AXhshk9Ihen7yw/QwMvUU'
    b'TM41ErMrfcb9kAal+0JA6D9ChA2NMDCGQNC57KuQkdErmBVhdkNM9JgILQOhQW8NIxMKDYYtfC46CY9mIl8ValW2TCkf14ecxnAC'
    b'YcR9IuTQjl7TMzyhPPdMqvE1I2MkwDBAwoDVik8hONQTvwET6khsBYYp9NKpx4dZY4giCiGSBEk6dqKU34yPBoABlXqpHyHF0OKI'
    b'rr1L90LsB7SCZ0Ss/BzaMu6MjIxeIWakd0ZlR/MQYz8ihn1SxNZ72A3WinD/xkC6hRmFTqQ8+HMQcWut6kIQvaTfCKUIyst19H9R'
    b'9lrMyMjIyMjIyMgAU1P/P28LFlfec+STAAAAAElFTkSuQmCCUEsDBBQAAAAIAAAAIVw485/ZlAkAAPAcAAAIAAAAZmxvdy5jc3OV'
    b'WVlvpLgWfu9fYU0UKZGKumCzo5FGmp9xNQ8G7CpuKCgBlWWi/Pd7jo3BLJXufknR3s7+naUfLm0pakfW7Rv5LKv+WvOPNK/b4iV7'
    b'q8rhnHqu+5gVbd126YMopS+LTLbN4Eh+qeqPtGrOoquGrx8P1kNHWTtX3oiafF7bvhqqtkk7UfOhehVZ1bf4BUv6S2Ttq+jwXnqu'
    b'ylI02YV3p6pJ3Sxvu1J0qXd9J3C0KskDDZnvR+OG0/GyuvWpF1zfs5wXL6euvTVlisu8dk74K5rhSdR1de0F4QPxo0fi+4+HB8/1'
    b'fMqJexg63vRX3sFBwpLH58M3t2O8zeC2G3kJ9da3fbhdV43g3Xzb89xSnOBG7hYe0MPLoZt7PgnUd+SWXkRQyc/ZlZdl1ZzSouaX'
    b'65MXXd8P9Ehf3w7Mv74/k3E5UMtRAOs+xXUl/sJCXz/QAgW/HvC3aq63QX21t8F89lUpevV1EQNXH0XbCUdZcfYEWYv3jNfVqXGq'
    b'QVz6tAChRLc1NxAjn/+79UMlP+AlONQMKWimEE4uhjcBZj3xK3gT8GrsS1xiieodYxCJwidoYu01+wTPlHxOzjJqQFIZSKl9tK/+'
    b'FUaboSIRoNooQxrqxJuoTuchDamb1WIAyRzkGY3gHF0/EJcMDeqc9THvyLRqUWfkc6TIizwvCouiB2ZZ3Qv09ivvKg6/ze0CUVOk'
    b'A89vNbgL/LvfYcADBmaCaZoLCTZCwlq/f/xhu/1DFBZCsjFu0SlG8io82nenP/MSogz1HkNIPQRhXpTFOpgw3rVSnU5dh7OaCeUz'
    b'P7Py2h65x/0y3toDHOFwjNHk3sYcQbAxh60MzQfsNGnN+8EpzlVdTuZIkiIvQ4NeyePmTsolvLzQ4hL4RumH9pqC14wvUX9WqLfE'
    b'm+LWIQD8jfSzFhkePtJjqAkDElzP5HO8qYWnTAWxCm3Pv+PweLkBpbbdiwWjPAckvAFoVk0vBlCzhdKGO/yeMPW16qu8FkChwsh1'
    b'xCuw2qdN2yxpQOTnVS3m0J9PKH2dVIaQVQ3foKdb94Tgow8ohOktiOn3OEZ9IqYPQ3uBD0Pn1FVlhn8cfhtap2vfwAlltzagpkE+'
    b'ayFB7K8FLe2nrnXQ4mUvByEUaVMgLBwjtITnoSEuYHhN2R1xrxe1HGEvG8T74KjlFPlYBTndopRhYcxkru02Vu6Y4JsDfMtVRKIP'
    b'gov1cGA0ogoWk3qntAHnCIQSGX/nSESZRib9FRZoI+9znZ7RiQ53NmVb3Hpn9C4QcJZrnQITnQE9SjmLytJ8+f5zBm/haTvD+yyK'
    b'49DsOK2U6OfUYJCyLphUy7xBqI9L3kL60hYcg00nzBCRn8Vo42UsbrYx5ynFLF0UvgDm7CxorFa4PJisZssSssCLk5U5Ie//YrFC'
    b'40dCKVQJlFPXp6A4z2OUkpBCsWAZUUEBQViPENa5H0MO9NhhAvrEDwPJXbFQUv96MooKvQk88HOBhvrO6Me2jkfho1j4IjcyjouM'
    b'hkHk/a6YXsAYk6o2y2mkxLSp/7fkA1d+iAtFexF/yuYfi6fD92ev/+zxL2XhJnLFf5j4pc9/l3+wTUQL4D/yYupb/FetU/NczESF'
    b'KyLpb5MiRTRKVFIMfiEpQonAoER5O4NXqkUBfvsGCcfECshzg8p0LJIchZ2IssZzuUjiki8K+lsFmaBp1WuHv9sGa/T+MC1tefbm'
    b'RK5S2T1u7rGyzL1GQaGM9qq4eC4Uk0lB31ZVCxWyPRUG2zLP0yzfmgo4VmAbuC7BmuU/HukBtiErdJU03CZRHhdBZoumSsAlKdfo'
    b'AUs4x2m73EjFsBjymKr1vcRVWlSBCZI9qZMTaFkr2wz7L5i8BPCimeIBkQaTrvrFZAPV40WnHey7nhxsQfDP80+R7m71gNLsFqb3'
    b'KhYHwuUXAuvwEPoR5EIaLHqs0FfQt8LTESW6HM11pyC6X0GtS6URJa+QXcVe8aAJRMn0Pn5uMf4nLVS2LqPHZTzulFUnCkUVPOx2'
    b'0b0TFqDb5vnXMIpB58qwc4UEwvxY96GFF9CSMGr6UE5CtV7S0KckVm1ySIVv+lMr5ThYaLiq1HjgQcSkTIqDXlMZh9IylgVnBydW'
    b'i1RlpiQJXSlZeBgXA3VUloUMWWmr/bc8yl0pf6qLtj67zZr0iExgzgZYQXagmYulPOhdB8KYOMdIbStuYxBVhuO2P15NlBpAhzLM'
    b'mbkamneZktItYlEm0VLKbSdyT0i2djEj5Wx/p7rwk9h4AYB8HgsZBAQlWETTUWGo9YKCWjbVj/3LnTdNkNqP+TH6jusmJGbj1/Pc'
    b'DcUzXJgZw50AMEUVdI0yvNc3st2+McQUuS7JkazsuAqnbwYbOYdCH+6qULMnKlA5mUz0fftuE95JM+E3mXriL9fpxpZYJQd29NTA'
    b'R01HNGfqrRXVRbKLXN2vWG0/JmvyEOW5J6W/1g02x1vy4+AkxJS7qUmYO/X5EY8FF+snh65tTjuPJlh0q/Z3U+bMT/IkB2xYwHF/'
    b'4fVcRuWsYGWy8ZFEuQh6CLao2wnOXy/iA1i8iJ7gy0Mn+AV47Fr4ixy/CKfk/XlsPdwvMrR7Gw6g4he8dhEQHE/XTkjR9U4nylsh'
    b'SnByFcZN6+gd0RTi+VPFgB4XkE/eQHSpUzMbwTHuie6gSNXIqkEjTwcdCBxwXl0EqO9ne3PKGuMB8+/nmc25v41c1D3hTUmeLvx9'
    b'XE3Q3TSfy8kFxYr0a9tkUWvQRM2RbQ8+RtXXshy2ZmbeuKnKRHsjnt7c7rnjHhZqy8HF3TmRYRuqBmuGYKqG5Bg8Wsqa1BK5Si0/'
    b'CLk35x6bcE/BPqYNT02JlrM1FHLnDTU8HavHcT4yaVuPGndkHqdxy52Ns38zL1sOegi5MybbO7Z0DeZG07jBTM3MSTNdAjWuZ0vf'
    b'DZ90M6BTn6+rhSCcHa3gdfGERQlxoDbx1SBK09sbRemRUTZOicwESjUfeialbawWzMgUE+CdCZWqFU1dNq3qBT26UquQVa5YoU0T'
    b'LcPixBcSV0SnmZihHs8K3Ezv742YFpntu+IS006Kf8b8tzqDkYr+i3G9U7YaR2e6vLGHZAhhQ3G2502uPTIz/3dgCbbfvZMdmGEW'
    b'zLCVeshetwu0V1GzvTIC0Zr0DFB6pEPtKetuRTIOkPYSjr+0O9n0wktGDdxZp3UbuheHdi/pUQwQ9CkVHYEKDjs05tprF04WCXat'
    b'uR1IZCGWA5+7eDjN51TogUjZdmBnwM2ildzLAeFWKdo9JjS3vMNIpEBqSl8xYBQg+/8BUEsDBBQAAAAIAAAAIVxvU5HvaQ4AAEci'
    b'AAAHAAAAZmxvdy5qc6VZ64/bxrX/3r9iMnYAUqK4fIh6relFEqRpAK9zkRT9Igg1RQ0lZilSJSlplbWA3Hudi9w8cNMAaV3Abh0g'
    b'faBoUTfpwwH6qf1vduX/oWdefGi3m7bX612RZ857fnPmzEhRVOTeRmffQggvM4KyPA39HB9+Cwh+Emc5ylbTu28hF+FZni8GBwfr'
    b'9Vpf23qSTg8swzAOYBzYJXeyzP1kTu54YxJlIPXG+G3i53qQEvIOUc5AA7740/sXP/tftHvy2cWHf8QaCuKS9vALTsuBtvvRD59/'
    b'+n6Fb1HSON9WLQ1Po81iRi3SUCCY3YePzp8+wAN8bFrI9vqojwxkwi88UVJn1YnayDo2O8ieOSsHa0Lu0YPd1w//+ufd/3x88X9M'
    b'3kZmN3JawAc/vZZpHJsOas/aqzYMWcbM7Bayn3128eTnUqawCT89ZFCjpkMVHTswOrPmdqsPY9a8i5yZVeh4+Cth1wTZtu58z/Es'
    b'ZIEiqqqNjFVfd7w2faKKW22uub/qz52Wac7secsG7wp9KVXVpiG0W/1ZD2LuH3dB8cw0JMtUsszakQ3xQZgmxNrqzWzJMhZBdX7A'
    b'GDotO+8g9ik58oXQYkUOcu5YMCiHgpgOQdDWzGxTZ52VPTdQb1UIBwsxUe07YKQ/M3vv8KDawGetzMJILPywIpqBbqs/b1moy2YG'
    b'XjBwbSkkgmXs52ESIxIpuTfVkB9lGlp50ZKoAiAcNWFO5oCZSeIv5yTOdT8lXk5ejQh9o6IMYQiFAVJAh8oEdD/ysuyuNycgCtSS'
    b'hVlAL7goXkaRYM7Jaf5KEuegENgZBxdISb5MY8ZECduq37CoXhWue3meZv+C13ffUtiShUVUuB8kqcJFhyfaaoSSQC5MEEhDkinc'
    b'inA5I/lL8B6OlzlRTjT0FjzHU2Wlqt/seQh2lBOyqXu8CH1wmEeFacXQzlYhWb+cnA4wRbYFS7GNtSCMogGOk5hgDSpRckIG2F+m'
    b'KXj5ShIlKdYwJ7fW4SSf4YGpt52CFoUx8T0KpTRZxhNcG3g7CePKiJeGXmsWTiYEqHm6JFsRG3iqe4sFiSeKcHfhgSXtbDLgJWYI'
    b'wY3Q/fui4ujTLaRFpgSkZUZ44Gk8gcCVmFdZQVwB6Ri06lkYKzFqoL6pd60+aiLT1G3LUYHU7tl9S3e6dqF7hVpcKogSmM8VWN2W'
    b'9S9ezktDd5fzMUmVWM+Tb4enZKJYfOqKWZpCHhaZwiZBCwA9y5RkWzlnDMow4rouDufelGA5Usz9cIjpbOye/Ofuv6Fu//7BxYNP'
    b'4P1NPNKGUFA0fPHe17WR19jImMp8+dvayMt4NOK531YQMw5jWs1jsoagF0oJZCSQHFAUS9dL/8RuQONzA5190snC51/9EXaS86ef'
    b'4kPBGQbKC9SKPvMyhTEC/hkB8M8J2nCkSnY2MpUjqr5YZjMl0CO606lV/0WGXkpTbwMbXzJXqKiGlGEMJaPI9kh1b3NKjaxHJJ7m'
    b'syY+f/oIl1QKXwWjv/4ZYZX7VFt1ANcFcOSZEmtonozDiGgojGErhoUrk3PZsTNubBBvNeX7WggenZXJ4WrUYsYVJWzqjnoQqw27'
    b'Y5Tqj+yB5XRHh3sAKYbNvjPoGQ4koFRg9Qw555eDCUIA77WR8En2oSyQFEDC2Y6GZs/QTNsYDYaOAU9taUO4VE2S0Fwo1ucAMmV4'
    b'qm1GGkdPJRmyhhGfZO6wiFR4QQsTOCFVoSM0xDc8p+sFPqD7Rt/sWUFAn7x2JyA2fer2u2OgjYbM0ggNqIjTI/3AoMOdju8TWqVu'
    b'9Nq+Fzj0yTFIzyeFiPSBVvaI5IiWONc4pB+3TJt9NpuqDED6+naYQ8ZcBaqSYlp2k7I17CZT2TD7agump2HBzuEqdKjVUQ86h4UO'
    b'agf0QE2Ve94eUkpz0qDnljAYtMzDOgPT5A6Hp828YdPMs6e+tml6DcXuNXsN7rAKI3yyh8aoqZy2ihe1odsGyFiWJmjmqAXCZg+I'
    b'nbpcnWs0Kp3ZQp8Ave+/7T44DMr1LguAWgefbEM6z0YVy2y2rwqHedvu0gzYaukeVWg3TUeIVCVqTGa3FsjefHO4u9JXAfLFqbbY'
    b'0PIDe4ayOFWbGOEme96o6uGeiomLj3GTK6JZxOgV+apnUegTxVRldcJqDRYMk67bUcXS4SXz3i26oSLWQ7k4iFpeANFMo2SNqbGb'
    b'Z5MtRnzjpm9seRUUvu+72MEoWXh+mG9crFsOPrh9r2L7CnPXaC4U3TyTHh/pve6AZkQ3O01AWIMuGLam+FKByeyaqnrJrYoG6EwG'
    b'sKlv91z759Mi+h6MKP0Oq9MuNg3jyiwVMMU3Jo7vQG0ZQL0JgnHQx5e8NPWeU9AmXjbz6I7gYmg3UL+rs7FNBHpbrQmJvM3g5hnN'
    b'RYsmgcXftNWGo26zQ2AIU8Kq9qDqRJykcy+i7RZZQSkn+HIaEMvDixZkwriqcgSubrabeqfNcm+ajTL9TctUoUi7Zis4vCS3JuF0'
    b'BpgfThtQU+zGFH4C9hnAZwDE0WUhL3e90zDjK6JYLSmZLAHfSracawu2O8JTUxgYhqPGYkilRppRXTb78PPD1I8I8k/pPHm5YlDY'
    b'+BvxZtK3lL4wuHWcZh1qzZ4FNa5rUTbaHV8JXL23l15ZB+TnNR6dFt5suCf96wyZJlj6BgW23r6k4huFTN1xpNQN0g3gXy0msYXf'
    b'uzUVTOyQcPvmmQiNVyCsbm8dTG/fk61FQb6ixyDRpOgD6n3F2hUNBbQ5A1hxhjaTFAso0LscVrjhlODWDjZsCQ/oEo5Jvk7SE6iu'
    b'Yos8qlBbnISrnHSFQrOtybPRPXo2unm23sKf2faetoBWkKQr8lK2gFX3pgehyOPSPz7RiDq+zHL3itZPOOZApG2naANF1vewQiFK'
    b'4RnS6tdYl0AuB3rtjtqY1UHdbvIxs0ehXEVy+KINFatvjKH1oRVr7Hm0dtWLMq/DNtRhs8EVOW1aeyk8ahOM6FzoYRyT9DvfPb5D'
    b'T8gQNJyqioZSdH00O2pTUNuSGnjQBNRPuKDvEnKSdKzU8ZKF7xAXcFJNN3CFuXv1gbdlmj3E/lh2h/5eNXtaCSOmC8vppF3Y3EtP'
    b'YJfA5emeUkNoAMNb/c5hCK3f3oEIOpkGOzz+x+sH7Z4Gp5mpG77Yo9VXg6mC1yMaRtMasA9HrjtmqemWu+gxnxCmy08yxVMbqUrx'
    b'WVDpoZZTo8u8CrXUGVi6rV4pVRuvwYAO6N2Bbjts6qsnLpagcuLdvSpR7JM3+lY/mEz290O9SwsJi5SVjyulC2aoU0Uxo4XLtCoG'
    b'en7fIPXmpFoxaXntVNi7HunADl1ht/uUnTpRJLxlGgAXq/OSaZqI/vKrwFani1q93rFptJHt7A12e/C/Gvh4TBdWxVCnKNIsynqB'
    b'NvjCbrHgwGmrKM3jCRxIgnICxEJhM3BpqUBTNyZQ+qCLYBfCGoBxCY3jXrlNvYVLYJlMwhWsBNr6JCmtgihbzEhK6mOchmu1jR6g'
    b'GVe28OJSRYtZxlrpQE0qSD3mZl2/pEoL8l1eClFmeouBNR6Lni9UrWIb/h9gQYHsx9M6b1M8BbHsGXhAUj2/CxA2uRbopCKuuHZz'
    b'jg7Q7sMvdk8eIU7GUiHNp1THipXGTZS3VJTj0mRNUm+t+PlpfXLSJMnd4qJxSnJxy/jy5vWJgllmWwHt3YuLUuUFKkPvXF4AbXq6'
    b'jOUVQjX5/OYJBiuzA35GYc4fk/gN/k3C1gUtVckwXiyhvxM3WNTh6ihPr0u/aDC0IKZ/6FMOT1uB2GWsQ4Gl92hJ+qrnzxRlw/Y8'
    b'LjrcHCmUBbbaCfR4R/xiOwA8DOp0dmedA30E1bbqwtzL/RmZuKUhvtVWeQArJGLAC8LpMiUce4wqM8le6lexfJdgN05Y27uhO8K7'
    b'x3+4+N2z3S/fBb+ev/fx7oMvnn/wDNPT3cWvf3Xx8bPd44do99P3Lp78/Pyrv6Dzpz/ZPX4XIPTo+Y+B/uTR80/fpxzPP/oE8IXO'
    b'v3wKXPVl5ot1Ci7DI1skfK15izrjjLHR7yAYapl1qfj5408ufvGgzj8nube3fikJVwDRZHdfwlvcFDnmt2RSVwn7mUblazamgPlZ'
    b'fakzkpRmL1Ked4ccaWL2RHugXTXE+omatTCqm+L8tKYleyPJMudDYv1cN+WXZpzNprxJHRTvzz4XV53qYXKdPnz+5bu7//oNOn/2'
    b'9OLzxxQVFx+9u/v86fPPHslU13Egwi4WDr0L15gyXuG0CaQ9jEaX7s7SZH1FQsr7AigbXFSlrHoe5nD+5JS92zbYpPagkm3m44Qu'
    b'GzomZ7D4GkKty1+xVYSJzIe4yxWX9F60zxi3WJSinJdnE/BYmKUu8PtcEIeCC9MpRoBJ3hKLz71vYGrfnKrVHHO/Lid1zPyDac3l'
    b'SuRgglSgsZ5vFrDzi9HDsT7xcg+gQL89WIva6p4Ul9vXoCQS6w+LvWt4MmLrThQNdPHVHwBAeC/RsIMtIYMnFK9QQu/fZ09QR4/E'
    b'Noblt7m4LkgLbOjnUED3ZRfXyI4FZrDYE3GTO8DrhihBu4fvw9qAscLGtfFPSOanoSh0woD6/4HjPhh/AJ2Y7CdYz1KCi2ZZPQSG'
    b'at9RGlnGcCLQePUrv6GoofB6kGuguio4mby6AiTeCbOcQButYD8K/RPYZQB1xV58pLMYkgLU4z1I14poGGmXGkDR/2lJvRXLlmOW'
    b'3Wyv14PTcFbfKsL4u2ye/0EphLl+87WX6YF7HcYTWJdvvmZ//3uvv/X6G3ePYOtO8sQH71krf/++2THo7vi3H38T/4xd+YCA1VMH'
    b'FVP8O6Wy3tIlAi3PlV/liGZPBnrFtGJNBLffT+7+9EgaFPWaFWVRrAsA8IZBQsBbaIUxjc2LPNpCd6anZBF5PnllFkaTlMQKky1u'
    b'ScpcfBuKhXsGHBOSDmiHqNXKFLRUW5V+N/d3UEsDBBQAAAAIAAAAIVwuNClD/wsAAPcnAAAKAAAAaW5kZXguaHRtbKVa3W/b1hV/'
    b'H7D/gVNfNiC0bAcp+iBpyAoM27BhQ4ftdbgiryTWFMmRlGK9OZlauHGK2qmd2JmVyYDT1p2BKbGTuoCHAftT+ihe/Q8794u8/JJk'
    b'7yExeXnv7557vs+5qv3EdI1w4GGtE3btxo9/VKN/NRs57Xplw62wEYxM+KtptS4OkWZ0kB/gsF7phS39g4ryxUFdXK/0LfzAc/2w'
    b'ohmuE2IHZj6wzLBTN3HfMrDOXu5YjhVayNYDA9m4vpaHCTu4i3XDtV1fQXpv9d7qB2tyemiFNm7c/7VGRnvkxRkZH5OTiXZ39mRL'
    b'++93Gnl0Tt4da+Toanq5pUXvtqN/fKaRw21ydVKr8qUMxbacDc3Hdr0ShAMbBx2MgfiOj1tyZMUIgp/36/339fXV9ffX1lclAfOW'
    b'tmz3wa0Wesjy9S7ybrUYvuFbLUQOsgeBJc8qX0ECXQ/5VuA6Em19mTP4OACBodBynSxiBiYwfMsLNRO3sK8FvlGvmChEVVgeuP7K'
    b'x7mT1Kp8xdzVfSugO39csvEiDMuBR+wY+Bb7e75r9oww3v7mxMeiuC35TPVuQblUvJsvTdQFBThLeKEKLY2INz0bWVlZGh0XnMlN'
    b'mFLC1dsR53n/Nz0pE7kBWK0qHHKt6ZoD6aAB1bBREIAxWiGmI8K8TKuvfrEcB/v8E3xE8tMD1ze7yN+Q9vteiDfBmIExSLdRkxp5'
    b'oZudHW0DcVa3LfgSQGQIwHbdnh1io7PiOW1AscFzk+ExeXE1vbieHRxNryZkexw92aLPb3cBIQh912nnXHmt2aDb1KpNygE+p1ZF'
    b'knwHxWfrgorAa5rk6N2QDEdA5H50dikPzY6dOiU1Op2GLYg6ybGNnu+zmOOhNq40Zp98Th6fzh5fadG330SfXyVkqIBWl05WEflI'
    b'g4wuo39dka+35i6XGpBCiAcb0zcTYKA2O7iEYxUjUP+fWs0GQESSUcAk3evZARbH7FimiR04ud+j86pWQ8bNnWPyfKJwuwpL5XOz'
    b'F4auo9HMoV7hLxXNMsH19GwbVBVjRw/ddtuGbcTGf+1ZONTlXLY3NYEA01WIEtQg4yF5c8nFBTJnU7kWV0GNY93HPn2kEpfYLR9y'
    b'BkXhKSW2i0w9APvqATt9F7KMinwTq9QZDbJzOnt+qHEWR6+uecJwTg5Po8f7GjndIy8/iXa2o53TFUmNshnYz0bgIQOOyxkqGZW2'
    b'TSoSnQ5ZYBeJ9ChcrbPGkKi26Sw7KdK5zloj2V2uZeu6rgnrUDM5njKiGkUWVANrjB6/SsgpEy9TKgoKRGK/5fpd5Bg4K0quR2T4'
    b'GjA1boApUS67g49NywjLFAVkMX41nTyN87nMDiqTFKVhrwFm0ZlxDRJL06JvCdtorgnqkuGaUA9wStPXlxoZjmd/GykSZLMYotX1'
    b'eiH29ZaFbZOZLNBHvoelbw6jr86jNwdAgA0kqLOZg2ej8MCwMtAN8m6fGmU0OSM7IxUh8GwrXLg+VhFbEpbTLRWT5V5MEvZy0MzL'
    b'6akNch5P2YCnZws2oMNMUkWCUzRQZw5aio/Zj4ccnAkFXNdTelkptiI4AeRPGfFzhQPnK4BmT3bJ+ICMDrXZaDf6aljJ2qUkVsZe'
    b'w/WxLgZTtqYGaP5Z5+FbuIX1Bt8yuhgK8kGh1xs1Tyhwh9ZasLsnKEjTkd5A5ZoJtZZlq6Tkqe6i0Lc2GTttlSE2NpsDyS1kQKhE'
    b'xkB6LRWQesC7Cmezc5WjjQ9mRwfRF0M43d0shhSPVExGlmR5/FVqFf8qHXGWH3nFKjk7BhhDsKmUBVyu/HBOHIQypMfipVqOTR28'
    b'GeRH2akJr/KgBUyh2LbgisDlK4JeF1K5QR5eRhozzLklYBKYn2lyPA6gK87JNAv4mMFMu6giwNhXLQWXKISAYuGB807n0oHkSCjU'
    b'DVCjydYiVIg3BlOmpWFfns8Oh+T4m7mwgIpse1nMX65p4KHJv/fJs8u5sK21uZAwame1smBiSlOZAgJn+zmFTk/0XSPJZ6T6snXS'
    b'wj/6/Yfa9OIEIibT4RpkSY66ugkFI81R9Q0MQozOL8nLPXI8pC46enUIpgrzyw7GsJIdB9wyYU/GZ+2nsVR+JnDmHYVjKJnkoqnU'
    b'iRkbQXEezbZbk+Sz/1dX7qXf5x6uaEfkY1REG2VFv83dLPdaXHQazTd/4W7WK6vaqra2yv5VNFZ5wvf7gQd+4yNagUJd4NKQyfNk'
    b'qOcKXJ0qVv7VxLQqbfLPVJh8wGNulL7buI0ds5hkekCYzqjOrIW0CWz05Ji8gwi7BZXIKdSDGnm2N3u6TUZD0csjx9cwR2SAswPw'
    b'PN9TWd+BKHmVWyyWwGLy8oSO88lJUs8mDsdsCcvuGCILTzTKQzWUlAeQ2kwvxnc0qGCnk4cwHaLXrlic1WCaXpPTrVT1ACctY4mH'
    b'wk5a6G3fMiE1rld+B0L8FQgQ/t6TD/C/eFr9M/17Tz5QYbOnSnWZrVRLlJvB4t8ymHKIdiw9uhCqKA6qDsLiWrVdrLRV0NoixV/a'
    b'IDYXmuDqXBNcW2SCGQ+zKT0M10WNVoc7b6NX4zL/Uuy3Mg6UW4nuQ9Ip/CMzsnol8Z0aORhGLw81KIzJ+GGlcf9PH0rSZfaj2lvO'
    b'y1LnGs/qI5vX+srZCyNC0Vhp5e96UPOLzEVkYFwqKPBcr+fVK6aFbFd6FllmxdkOTzXFnMbs8Dr64mj27LNofE6b+dOLIXk0gcRC'
    b'iy4uwaQKasrixK4gHaY7qHlWaucCv+c6rR7LLAsSXFHgJ7EvO5lHPZp1a+CbO64Z86EheVncIOmFbss1ekEj2vmneuBalYI1MlWt'
    b'oAbKfRtnCaFjNz0XxWJ9xloIhwtpbkH/A+MGplHRGy41A+Z7hXOFGZ2yGdxe+IwqRayG8bWSuqVoaWbshZEQ4zI7Sbl1sbPIjtxe'
    b'aLjsCslLOotJ+5ApvbwNgmxw521sCOyEWZSWsxCFeYEUCj3jDY6hsidPQPkxUm5o/jHC8mNIlDwz8seAoZyMYIyqWHpM1CYiH6Eq'
    b'27MRy1PtjHVSY1AaN5mif24TgDeJlmoA0HJnfDCdPBVpw+zgDMQnsodM1y5TNPNdqKHYaAAMLSvfLQfqpSDjHxaX99OLt0CZFhMo'
    b'yvuGSDlAP9S0h3Ykp68n0SMIBpN92qgkf98iXz8kz89Fd4pNnexP/7MPrhJyIfJif6W8PZAhEXU9m/YpaEXp+kHOKYhulEoasHI4'
    b'G05SDSQO07Ls+c2tNChH49lXAZplLkYSHjXp/7KliW74FitEm2AN6RDWSJhbGlwKGccItC3wxEG2B1QQfFAAM+OutUsLwiAs1xip'
    b'4AbyzYqq8lSN+CDXcatPe6YulNd5P67mAuy2CwBFGpNcC1AE3XRDfgWQ6xHLNmtBlgMqzPlNEWg3nQe99TnlpR9XjNz/iCgietwi'
    b'P2MeKkFOeoXSh+XbOvM0G5LCsMN5RoN17HnZrwOmb7bIo3Meqj1V5+TtALMfRbl83MfIzuhQYSBvcGxROWSzl0SF+H6MykzrKq9U'
    b'TItKet1z3GV8v7iMv0zdNeX9Y2kaGG/SRMZGyeWPAPvh010ttQ13zflmvmSSuFrXk669HthcZ0vvRGw9uT/LTmOtvYCnS1D86LgP'
    b'fGV3Gix2ytd445Q7rImuVtoZ0lbm9Ltr8NCxqOU8dWmuzWp09KbLlPOm0WNyxMpOlopASbq3q1StvEut9ov5Vo7LrXRBUEgWdJFX'
    b'5N0K0m25jjGUB4DkboW/Q0nr9rxMeObOP/r2LDoZiYhSsGPKN3JlaEIiFSR32vmJjBLBtYLwpUYaNrUwzqR2Rm3uvRSHwFaCc87c'
    b'QJMR1GtDsVM25ID+J44gi+XkLuAj8FijJ6VYT5UKYYFM2Qay/z8/ZtFuBbOSZRwM6+OVORfp0zLGzNIqfkctyFY3UK5aHVf8BAJ4'
    b'yn7bNbqEAMUSIHh5cTY7OIzGp1Aga79BffRHNpd9vT6Ok6AYgyG2XDADXwah8t8n0Pqz6NcPMlQhfp4BVHcOxNAHDk095C8p/Pbd'
    b'v+BND0PmgZ1wxRss+vGJJhEK1sbX1H9gm2lUJV5cgs+MvjzWfvj0S3pbT+tDdi56XU4vydkDS9rBEfBf+f0PUEsDBBQAAAAIAAAA'
    b'IVxfh1+0mQQAAFYKAAAMAAAAaW5mZXJlbmNlLmpzpVZLb9tGEL77V4x1CEibkV89WVGCHpIeiqZGEvQiGAUtrizGFCnsLiOpjgDD'
    b'UIs0dgGjiBK1kFsHSIu28EFI1FQH9w+J9H/o7IMUKRtBgAKOvZydxzcz38xmZQm2Orwe+PGrk7g3hOhwHL0bR4cTePDZBsS9Cyn8'
    b'64/oh0l82oP4p0n0/gCi04v4dBxNjqNfz6PfzyF+9R1+w/SfSXR8EL0eQnz05vLl95f9YXT0pghLKwtGLfSr3A18MHa9YMf2TNhf'
    b'ACiEjADj1K3yQmkBBakaeWJ7oc3JI0qI4QcOYRYIEWHKEsAjHJoBc6V6GVZLUloLKBilUqIEUA18xkF4QCXpqJJYbZe0jlsDGaPo'
    b'EX+X16FcLsOaCZTwkPrSqLKaKq+sANvziE39+HQA07ej+KwfHQ6i83H0/AVE73vTyeiyfwZR/xjiX76Nzn4Tlat5gc031mVxTv9F'
    b'TVEZ7TGTxRc2rxdrNAh9x1DpVnT4bRNuqQQqa9twR53Wt2FTnTY0vu6C+Jet5C7hW5Q0bWqLT6OB2l5SHlWcJl5jbNWYIjb+64d3'
    b'7z/88kFRXNCgShgLKKtISyn7nHR0OFG5RSEygddp0AKftOAupQE1CgltBhCf9eK3A8GU6bte/GwwHR1Izjz/Ozp6JgpRMJU7XXHh'
    b'sHQlkZrreQq+BdRufZVjQz6T61LOAP6UUrtTdJn8a2R8PX0685yQYRHJIPwWRXwtnNHrStbrn0xHQz0509GPYi4u+7345xeX/T/n'
    b'su2miGZBWdAgqvNQvq0YLxH4oefBjRuweD9s7BCK4O+5vsu1rml+AFEGC5Z9eIZjiT+AfYBocCJIK0g8eW2IGCYCjl+O4/4FfBxg'
    b'8oTQzjziskb8IVjT8QEGjU7minUtL7pZdsxiN+ymoUJb8NgU4fczE50vXjrOUlzKbQcaemI7yC6LM6s8zu2GRSE0s+yUZMhoKT+u'
    b'3ww5Q09Cv1gNPA0RTxbsSYAp+AoKcY7vKN0GcVzbZ5W9bTMbWN7JpZVGzy3G2b2lg6fmWl1Ji5Q4YZUYBuq1EygMlqENSwlYUsPo'
    b'lvrace3EU9e8OolYAQdX9v8eRqUnSkkc1Lx+wLOqjNu+Y1PH/SY1II6qMablyrSyK9Row03Vrwax/YqLS3RFfbOq7REh0P7Fa8Kq'
    b'ASWzNaH23Z7rO5LPhYbXLMz4LAzUhkYgWVxJA+RLJLTQAWnLF0ofb4Fy7dkdQpM9oy+Xl2chkqylHjrIWlWkdsq/RDUIOfYbdaVW'
    b'sUXc3TrXLNQf86MyM+YBtz20TaxS0oQNC1opbcIGEqeFxNEPlGCNCidog0NhljKuNQ+zXVFVWIY1WddraoHPm8KyqewadttYtZTM'
    b'zHjvZs5pL1QJkouu/it7O/fAriEZ8NeyEpJ207ipU1pFXiT8B+Lhf1L25/wo1Nhjwni+UBwHM1Oo3LyKOyvHFtOCVUHKnD/NiKur'
    b'b1+Gt6Bmu94mqKfAUJBuJ5hw0RJWDzzH7KaTO3va7+HI6Mkp5S621EyrNShOpYWuafBOkwQ1aGHLcHvLMcDKkZrrE6eAbVL2j+ou'
    b'w14pLazbf1BLAwQUAAAACAAAACFcNk42IPsLAAChKQAACAAAAGxpbmUuY3NzpRrbjqM49n2k/ge2o5YqPSGDzSWEaEcr7Wes+sGA'
    b'qTBNIAukLo3q3/ccGwM25FI7D10djH3ud7M611V6Sdq8Ku0iL3n35TfLsu2itHn6zKMVDVzXcw9i5czOvI5WTkwISeVSXv6MVjzL'
    b'/CyTC02VtdGKBbGfhHLluarSaBWkPOC+XIkZLGRZ7IXpAdElVVHV0QurnxTM9eHM0jQvn+24atvqFBF6fvvy28eX37YIsc7TLs2b'
    b'c8HeI3w44B+75SdYabkN8C6nsolOeXlib0/Ohm4DP6vXVr9AHf/8ttmGuHZ4ZufIOcRVnQJv5PxmNVWRp9ZADYph3b+3a5bml0ZQ'
    b'c6heeJ0V1Wt0zNOUlz1tTcueeQeI7Nc8bY8ImiU/n+vqUqYRHmcF0A//87J94kWRnxtusdYK6DfLc75tVsQDkfsW/nQY8SmVy84O'
    b'xO5ZIfm2PizIq8deXdrzpb2GHvXL6hE9cf2UPwNKhzAaAo49KDaxQvptkH9EPWBVyTor+NsB/9hpXnNhNJEUthJQwUH916Q4FZF9'
    b'5CzdbIVVlbwYH49501b1u1joNMSsyJ+BW1BzEyVAP68Pf12aNs/eQePwWLZRc2YJt2PevnJeCtWiqmZ4u4E7F0ilYA2WA5tWhi9Y'
    b'R7qZr7ndidXPeQmyXVbEApguAwLtJv/Fo6RgpzOYIFgg3ZKX140LP9cHseGV58/HNgp2zgEPAq3imWwpPRS8BY5t5BApt7eO7/PT'
    b'Ijp3go7sQH8acN9ZgOVJWCimhJ0R1iD7uKiSnwfJs3JHvwca+Y5jEdD3H2Tr9to+VWW1+XdVggWwZoNPQivKbFexxygnJg0aCaCp'
    b'9tIMFOSlkMY1I0A1h0CQUqpQp8KW0CRJd4eJQKgpEOpoaK28k76Dkus1gD/1EOA736autdolYcbI1NL+k7KW2cgAEPXPr2194V9/'
    b'WBqeKYDA5YTHgOXNbo4shbjiWI61B15Wgc+9LN7v59DzprlwBfsews4wVwjD678J0uAhy1iwm/EQIg9ZtqeBF4Y9whNLjphtdCOT'
    b'cicOyLYXPLu01WHwtywviqisSn5o2rr6yYW9/1XBO0HAdBWsWC72CFlZVkAyGLbV8re2k9brgfW6aL1Ww8rGbnidZxLLirt8n/k9'
    b'yAhjMSGxwiAJdYXR5WBKMnvIlxaeV3KFIMi7tgbgWVWfIvELc9RTAP5vk62Pvi9WcxFNh63W1t03VnKJ8wTi2a+c109buoE8ttm6'
    b'G6LpLcqbp15RR9aA7pyvPzbaAjEX6Ncfa+s2gTa6NYQoMP0BW1Lz1+4KtbT5ME1/QG4Zpw1UvpQFHTEl7CVv30U+qHmTl12FYaJ9'
    b'j7YknIqrX7a2JGgWfE8nQEDaXBfbdSlJcgYiBjeHUATpvIFkcx5eOspGUgY+UNdg3J61Cx+MDEsQoVA5sDI/CeuNhl0WhNzGkjnd'
    b'ysssLyEqDppiU5nRK6rxBtVMt1MTHby1gIjG4nAKshyWGT2its5PI+tXVeD2iMR2DXjKixwKKWvrewMzkGSON+SVsaJBgX0fIYmX'
    b'Iibx6MwuDU//kZ/OVd2yEin910/+ntXsxAHFgLJzvo0aPSzZpeeBSW5IACXQ2gIpFPxpu1t/0PDuwd0OfYdMD4brD5/eO+iHAiPi'
    b'HQ7u1x97/97BnefhQcfVD2IonVjm4klfniT6yZnUpNF1bdVN7LvKsoa3kR3ShQNoVFC6ajRsif/hT5+94GOq6uZuyaeSgSjbhpyP'
    b'eQbFrbK0ahseqEQbC2qQ8i5erDJELQXvQQnTEtvIq9gCrW9VHL5v1nfu4fUI2EQ1xCHDvdbsPKcRXrRPEVRVrQ3Zs0jXUcQyoK1T'
    b'5e/XrypvEhTFJDNDE0d9byBeyRCTH0jO02tkTOtLiTkYC6JgEPVExqudH3r7ZKFSEngxcetotsmlroHwvjJZMR9ayf3Hwg6j0NiF'
    b'fJcxhag/PSzOq48dSfdZFiYqvYC86qq4b2yi10FlRPhnVmkSLDWxQ7Kwnle8nTlPP1O7olU9YEJT8FbDC+i/ZBUTOKqK2dLHanC9'
    b'1RZr4K5HfuJRyuqfmuXI5nBB2W7ixT43lQ28oGv0ZuIGE2mhnFB6oNIGiDhD3QYiWGAryqrk0tgveZPHBe8g26AMIzoxNAda7uTQ'
    b'v7H7MOQOQsrLNE8Y9JGNPidQ/aLUAYeSUepEOZCKMSMH3qjYGmcL4IK8EyaW/0Km+pMQcDTGydbjJ8PJvQUnNxWCNfnNZsV3DBu2'
    b'4guEurJb0FnvF2nCg4x8RoNKY+g7xFRpqEiSFGIRbDSrZnu1rHGDgeiIAxXQCQOdpxo71HM9T4YF89DfthQDoBhIQJHC6neNBBbz'
    b'GGJLL1GQbwJVkh5+5Ja7YCWfGvA0yViWLfE3OadnqT6saG0T1RVD5jzKQgq7oaT9sSjqLEt8Fig+PUp9sjf4lFseAr3Aa5ZxJ0mW'
    b'eB0gQJ3O2x/9lEVOlLANvGI2IBHJRk9e6O6hV9NCmBMTl2QGGzR0dx5TppnyjF0KVdWOI6k/UeqzuZRY7Qw3vR7CYS2HQtQuLydo'
    b'MJOoZfGlYDU+q64FeAb03TBTkVMiDD4bb+u/vG52WJ9BhHe8eyF+PtzZ+RCL+pyPkoSsOPFyu63OIpMprYdkT5gyZDlRlLqB30l1'
    b'4liB58XYVAHhQkK4asU3pgyLsM6saeawcHUOC0fJ67mOBstp+H9/dNje2yKsRzVGoOulVV5C1km0Ydcj02SCo2QxmJgm9BgaHfRJ'
    b'kdIx1WHq64W+F1WWa0RWZyhW0Yvv1aojsVZzYkXRCSolcRH5wyb6lPb+ZDT4VNkxRQ/+Vz6buhGlhDnmRLPakG0ABkzRgM1M4c+h'
    b'j4HkueZQkZQQCm4nxEcULKFCs5gch4Z7AVM/cUhAL0snbhrkFWSqW/0ENnXkli9dwXaGmgbsCw5LLV1DMe6bIRFGMATbC2bsR9wD'
    b'vMKCf8rksSAGmx9sXASZO7crd5q2sex2+4H9hMQ/0/zlejk/OOdCQY81/G6SKwdwvyPIR+41hkgqdxETmHRYoYrkyEqIW03vw4/7'
    b'nwIV62DiPmVQR/Qh/28LsHy58HD2OlUpxOK8zKpuflWkSxtVB+HwemcvLWVkfIRtjVlXOX/gGKXoh3lEiFmvihaj3pCHWdp0pg0P'
    b'hodhmxq99exWjcpbNSfD27v+Vi1ef/aKcew7lLIf8cKanzlrn7yNlq3Wmmz9GWThPOMoBdn8zIXeFEyU5bWaT3SaXzgaSOdjwR3u'
    b'XDkZ6EZ7kNdQ9DPXUIbPTYvNEVNbw4nrdxQg4H4GRB1nnI2IwVRvQn5vQebNRbTa+WnIM/1CATLlrTsMTc5le5RSfqrSdG2N5CoE'
    b'cbxXXYV4IbaoQDjscpkX+KFOxjacz7Cp5fZUaBe0ylOw4CHStT8mmz5hsoFpsuL2Vne1RY951KPCq3f2ili7z5R2Xb2qImUX6u1v'
    b'workSeKZbV5bv1uTS4weLP4Entt3w5CGoBIYszrxfUViTgFuBi0kZHBgDB1yGPrAvT1KmV6RsvjeY/0xotCcezJng2KEt2DnVMza'
    b'/P1+aB/kOdUdPHSeJ/t0F06wTtKnWjDar2tB/RPtl4DbZ1OoKS3UygPRBKfeJ57m7GkMBiEGg3U3fKly7+OUyZcpZIcd33bnZb3c'
    b'+w86pgNHQKluYM3PGcQ8Eim3HK3DHjeQ3jTEn8mgtRtHwvqL24Pn4ZTAadGRumupBdPaktBA5ii0/vQjciOGjLTs8lDZ+YmqVj7b'
    b'IiZ5RvkCgqpbxffYls4atI9Jo6+9k7ghjkR0vOuedufBKNdJzzprAAcw7qCFvn6fbqVTdJIPyAmZeb8yxKepOc1LbRHLpm+nxa6q'
    b'WY3dPXGTqnHGSk/FTqZPLaXczCKukUUULnXYjOTU+m7diOZ4nWZYBmwYsFFphD0OWTsOruYNVYC0Qqf3q6Gcu8kINdMhEibMjyw7'
    b'mVEQfKL2iiehlE5d2JgwGwlpah/InDYk9udBxAjYkob+W6PJK2ckYOmbjX7XXuwaA8m55hmvG9BBekl4CrYlkpx8XHezb6S+zz/s'
    b'+q6C2ng/jQXbeJE8/fBAf3Plel279b59fxsEIU5KMHYbt7D/A1BLAwQUAAAACAAAACFcMbSWQFgEAADYCgAADAAAAHBhaXItbWFw'
    b'LmNzc51W247CNhB9r9R/iISQoN2gOBcCjipV6mdUfXDiCbibxJHtAFu0/95x7gm0UvsAxGY8nss5Z3KomVBuBeYu1afzdN0CcuOK'
    b'6pNu0vTM8jxxXSUu134vjiHGvUwWUtEN8DzE1V1wc6XE87aJ0LJgRsiKdk/w/eMPh/aKKzAuqot2nlzoumBf9KIET+yXa6CsrbGL'
    b'fpuy0jQgWyc44Ydsk5Kpi6io53jOuX4kBh7GZYW4VDSDyoBKclkZV4u/gJIADdrlHWzM9Bh5SQEGrVxdswzvpwePRFC+hoX/VzQX'
    b'Shs3u4qCO88uyRtTu6kq++93xwr2/tRYuP14XwpoU0st2iIpsNW6QXLt4s1Yke3IqX44Pzudi/aQkne9/ymI6sc+KUXl9ta+52G+'
    b'JXsMG4E1SeQNVF7IO70KzqFKUpZ9XpRsKk4VRs0K92J/sXg7KApRa3CYcSJvaz8fGxKhm3PgfRjFKkxPoaETnbb7JJWKYyWNrCnB'
    b'ELHBgjsbkvrngC0S1LfLLEmWomVjIBGVBkO9OV76wO3z6AH4BZxnLoqCVrKCRBslP8HtTx2CKGkj65xL21bz5Rx8/TE3tBt9r1rE'
    b'dE47C7ph4ckH3v8vSnaBlUEY8VPuD80Wxnn2F9FDPGyXQuvhhMuZvjKlENbBIXLCZDQPwkVi/VNZX5kWenJLlmn6h+B7afqSCxYI'
    b'cU25krWLd3N531mOIAWczSk8Ep7t37qYp/tvPgI/jflpQq5sTCZL+OhWtZK8ycy7NrfdyaUqaftkib1zLbTs14CiOYICCLNjNMDL'
    b'YrPR9DhQGXkgGP5WTQlKZNSwtCmYsmu9Ds55zsC+8VLi+14y6E1ewCNplcMVqDh60I8/G21E/oXig8vKDNsXVtMYg6gZt1S3ATmE'
    b'DFFNelOICgYCWnS+xCScZ9dUS87e0D4u88XazJmaNcoS7zerJmj56NvTyqDVh/n/440tOsZSWM2iJDpE2+StlA0B9GIencMwPi84'
    b'0bvqPJ3CtadJ3lau/DjKYm9diIPQLWdgVMlNGqQ5H/j0aoaVe0HLsjBTwWZqNa+XVZAxkBG0bUK24kNzI9vcU99cKqorQs3MO+2/'
    b'dNpfThrPSzA0jVnVUrQAmkOREML8bJib3OMZQHJHYYF2MAHGeVesXkf6u8U+LsCW4xejGvhjyT96tWq/2stl1mj3JrRIixUlSO6n'
    b'YbhqF4sZAO+Da4NaI87i3tnEfpxyHpwwyl9LwEmys7Onx/YJZ9H+uZyOz2UBv1dcnf1reWUJF84IF72cED2RwolI4Wg0KdKsp+cl'
    b'X8lojWPqORulJJ6Rs5vC/j9MYfSx/55KgM3JQWlXAd4O3C1lP9ntciiIVdvnbGq1qEQfY7uRbWp6M/ofSkW6VwH7qtQO6HCZuIXv'
    b'wLlzdubpf9DWLri0MUZWU3VJX903ch6GxyhdyZuNZ0UIfG8YYzoCy8MVgd4GQLFGDGHNZxMZ3wj6kxxy1hQGT/4NUEsDBBQAAAAI'
    b'AAAAIVzkkc5shgYAABwTAAALAAAAcGFpci1tYXAuanOdWM1v1EYUv1fq/zAdtZLNOs6GNECJFgSIVpUAIdILWq2EY8/ujuL1WDOz'
    b'u0lRJA60orT0gx7aA6gckFr1UoRQy7l/Ckd28z/0vRnb64/NB80hdvw+573f+5g4jks6F8jd998jhI4VI0pLHmq6iR9CkShN1GRw'
    b'Y4t0CB1qnZ5fXZ1Op/503RdysHq63W6vAh3ZUaA/TkLNRUIkSyImnaFQ2iOpFNE41MojisUs1Cwqvl0LtlnsEZFsGYprHcktD2SQ'
    b'DsFyJMLxiCXaDyULNLsaM/zLoRGfUHfTShheP4wDpW4EI4b+pgGXKwnTUyF36GZZcRoM2Bb/ErnONAjw8Xqgh34/FkI65nUU7Drt'
    b'xUH8Pk+iz+GEu44UU4wfPHwekU6nU5zRdclqYcitWFE6kBrMGGunCqYKz4Qrvh2jM4VVFfOQOUbYy3S0GhZsHJTei5mvmL4pRcqk'
    b'3nPoyoqJB3iqqJer92OWDPSw6t6QBRFPBuqEkc/ZlwQ/J+XR7wtJHGskxswT0SddevDVo/nD5wcPX5PZn3/MHr0G9+j82+fzZ0/I'
    b'7O8Hs9++IfB68PiB+f701eyv1/Pf7+W8vQIzufuaaxO3w3xXaZAUzhPL7mu2q6+IRAMHiBrnCo7igEGaAq4dI5Er2C9HbptFJwwa'
    b'cC6JF3ytAjUcWqQsV3ljyzHFCXHBIiyyiEKY/Esainl7rJlDJ5xNL4tdDGGbtMkaFK75daRQKplicsIuqRQgfSuA0kYFiUjYkXKB'
    b'5MHKkEcRS5Bfy3GJ35yLY/F8IW7D0TjWj8MByv4GlkwVmVAe6Ga1fHjEUHLINcri4yI5fbZNzpOz6+1aPesh4jhhUyjq1Mm9KBpV'
    b'AI8JRNThUQlIJZx2d9ieR2KeMNVDuBqNJVZiaT6IXA3CoYN09AqfNsPXuNK+FoNBjCHFNLNROgwUxzoE7aZrgPkFJPcr0Cp8BYcS'
    b'yAP2HI9wz8Shgf6Y9REwSDOKKVoxkSKXhYhZkKB8F+m9hUUru4vQR/mLZG1jA8J57uONrNPcznTedkCX65E9zFyWRIfXFdkgHI9a'
    b'5CuVoolZFUoReH/nOvnw7u4+/LKu7JMr8J45ur6GeT/zSbtE98rkc0g+dxrJe0DZAODj250jzZrEoWmbrwj6dKHS5hAbhiFQ0G8/'
    b'8RH0YvsNrVlcZo2Q6wXfiIPuYxyYQKIFWO734SUruhUVBgC2wQrMaLHDSoGzRZi1J9S2IEmmxzIxJqodK6+zHLgZrNwcvAo9cuxg'
    b'80i3Dj7AFcCg8RU6XM8tN7nMKeOh2xwDBqdmCmC4Qby3vAwxmMiGvcQj/SBWrFepwmKy6vFJBxf+WIFKK7Y5F2MdihGmvVxK1fRn'
    b'PHUE5J9LIDAsXJnUQ4/fv9N0wY5sLdJKpa2utVv0I7pZP2gkDh8LDuWYGzthj5uDmMNxcpQyRFsyqETNqK7NzCm0AwDLrc/WP43h'
    b'mQXBLHiqm4VBpyYQ/YT2KicCB2raSqtWrGGTlAjLooFl7ctkBaOUDYsWffviCW2GNsMgxCyLSnZod7MMUct8WBdeWi58sTyXmp/g'
    b'R8YTClyL8gZiBHy9l5pFICPXqM1dIYtQnbEMo1KDruMoY26ObZz5CFGPbAEhGThLV9tavzdBVZ2jIHC8ZaOEVq8GmXW3Rcm//5DF'
    b'okhb1mQX6eoiAuu8gZVlXGyJFcZJibERflzqOvZ9cJhzDaFlmK04XhMIoujqBLhxJ2AJ4JqOBNy64AuT1HPczoViIckUnFAD1MWE'
    b'1TQsSddhOvqAVfV/HdiOx3Xn38F0CLeaHSueXwObpktlavQU23f+0rRcuQ9lsvkm76HCnIP3iVO0m2zrvLC4V9XLOwkmJ54vwLus'
    b'ckG1pBWmajlIaHM4DQdSjNOauiMKh1ZuS2T+y4u3L1/MfrhPDr7/FSoCyoHWC1cGyeAd7kqGvYZ6On92f/7yVX5Vo61aLE1TJvPn'
    b'PwHJXl5ba1DPb+79XPy9/DJaXcMjLplZg4sWrvZG2yI2S3m3u7Lm4d0QfCkui/TN1z/SntcFygxuk0+/K1Me096y/cE233dp3sWt'
    b'M5DQNkqTq5vf0AvPT+WYKg8/q/DQ7l8wHJ5383CXqKykyUaryRVxFUDs8d76gT1Dk+dkRWulq3Vrq6uIAAyRNdfAOCtIA6gye4lm'
    b'jTfmca2kQaB2Fcd/OvmSpXEQsitDHkeSJY6RsYyGbTGqbkJJwtWwc9f+z2ofePZdc1H8D1BLAwQUAAAACAAAACFcWH0rC1cLAABu'
    b'LAAAEAAAAHByZXNlbnRhdGlvbi5jc3OtWtmO2zoSfb/A/QfNbQRoA5aj1YsMNAaYz7jIAy3RtibahqLanTHy71NcJHHz0skAWbyQ'
    b'xWLVqVOL/HIcqqrPCcaNT9vTqcLetSj7rkI/srKpygb7xwp/7FFVnhq/pLjusxw3FJP9v4eelscfft7C24aOH59Ql627j/3lDKv9'
    b'vkM5zpr2QlC3r8vGP+PydKZZHHQfP//848U6PssO+NgSUGOU+9df+0tZ0HMWxiBW7g8jeH1A+fcTaYemyJimiPgngooSNr3mAyHw'
    b'/7/aqiVL9c3Cq/CRerTtvqbdhxeu4N/lr+zmO71P7iZM+V8/fN7+S6dz3Q8tpW39G5eXAn7j/r+jgiZh0kGBgk9whxEFzMlXALN/'
    b'1rgo0WuNPnwBpU0C+FtcVz1gtGwaTK5dC6/LtskIrhAt3/FPG5vzInTo22qgeA++yHZwPlcrC/ZHAK3fl//FWRjCxwriIxYUHSqK'
    b'sjllgF5vAxHAQ6CkfodOmMyRx0PuRnw5IpGFXJiw4xA5lU0WeIHHTsuZybKXIi5yjFXVYhl808mHAezZeFemr7BQvHaof2hJgUkG'
    b'N/Pg/mXhvcRJsk4PaiS+hGF4iHZyrc9cOvRZMqtzWGN0TPacW8ZoVpVLTeWAQzTVwmgL0ij+oD43xmgGLuMdkRLB/81QY1LmGUWH'
    b'oQJswfsexP5dIIr8HnTHfluX9Nts9KZt8D/KumsJBQGwdkVOsQ9qeDNMlvNnR4JqYCmhEij3Gm7WAKpljqr8NQyCL57v5RWqu9eI'
    b'fZysovfLcgNWXCwWbuHijtIkYmsMN12mq+T9vEwBZvrGC1gYPP7du87WE9uYDZchbLsso5Btc2wq69OofbSZiZW91k6R91RUC7Tv'
    b'30t8gW8Qw7V3HQEu9EiYGqA7Y+sFgJJFqo1fVdw5tG8TAVyX8WoDghgqFxPMNT3qFlwK3u5nJeDqP10LVLTfis6dYQYWhaStQLo4'
    b'3RcUlDHTsfhLZEQ79/S4wjldOr5xqbKdVfEPVZt/Zwqpgo9tSxlcRn3XjEjhL8uPOgHpQMshr/o9aFLyI8U9GINtlMsLm285gFLm'
    b'O2Zyj/2r+SlyoA7ELCMO1ig1waofvpIvOHDeivI9O5akp35+LqvC4EEVMAcEpgTiEJQXsPvCEp9VFxn7Rz9SOcPr1PvqyOkwgYqj'
    b'Rk2O/QJTVFaacXbSw/KSAbfMhoVWYl6yxhQ4RwoB9mowiCLtxZcIURe/AAaOQ88UpCVldZcOrDvL0QGW00JwWTvQvK3xtwkOEjOx'
    b'sV/qxm4KhKjdMFEAJ987fCeOvUpeZ4Udgwsc40VanKmrKbc9PXvXkenNGBGrc1xVDvqTkR+zyGfGNsIiNK8IEV5BvdpegLYm++vA'
    b'3kn3AUY5KUmvxhy6jKL5QWYom6Jz1Jn+ik3erCA2Ctzz9JVl6MhDVrF6ZG+AAqibbSVVS7huzAbR2gorpguvln2/JYdxi+D/nYjf'
    b'XWBsMi8DCOoGqlHQ7hEF8ev9qA9tdbU9lqwY6bPctZClu/tLPQoJ1GgiYCH0QafriZSFD2EPVACdBFQPQ930LNVCHfcaLMMjlIPy'
    b'XbiLmJGiLwseqiZ5lw1csFf4l5KBnsGLpFhaGtgft8UAHx8gkHutBKgRzc/gf1jvRJkwv+Uy8FeOeurN5WRPoeTMuepmfKhKAetK'
    b'ALFlXvDTdaGJ6XhoBt7WQHIP+lUQn2wDKwJ0/605cnjODi2wCTO+WeT9Cb7WY1+oIrJjS/pR8YQrvtNZxVjrVeiAqyun/6IkQqMM'
    b'XOQqMO6IEQl4eWeFePW5DP3CK0y4kRvDojF5TZYamBdKmtlwADE+sgEkZPus3u68c6wQv2CiaOoElFyiFgaJblkhDkw32l/WnqDC'
    b'ah0BFLa8ehM+FHSvV++rKHLK8zhgDDqL+M12DGEWByhbuXuXzq8kXykXim5cyOtrVFXqShOCJYL/G2Y98JUMP9e3V1d5FKfjLTzt'
    b'cluWRiIreiZhnigQejUbpObB+B1uASXJjTptfK/XCBBu08a/2w4336bYZEjcu+EI4INGPEiP0/TGC01AO0TrBMhFC4nQz/F34IEs'
    b'/Bo763W3wGNZ0RHamsRoEiLjG6LymOGmeCzT4G9drF6vs+3duaXt0vUhZ0urRtnxglBUyoHoTj70FSGvGaOI1xwWqXL5jEnNM4ey'
    b'MEoMHSN8EcH9UNEJnWwcEtzxMhrgGvDCGAbsHfWpKr8HmlGjSIsSYXUB6fs5e8PsEAdfprQteM+ZsjtUEv+AC4M9Ui6CVxABry8U'
    b'f4SxZqAXgc4adVezuFWSsQI4mQsmY8Z2S/ciwcSrFKBAk3r1xqICmFJ0Eu7Vu7XYyN+wtEbQ/YBIgy7n6m8TzAUVGzA4z5qSaMBj'
    b'eK/0wpBTY+3ysGdsRK/j2FZFkkkC6gY7cTINOoyLBwmTm3VrCyYMMA00tmr7zlXwElNrmQHGhTtpUUukFhzc+/E8JYt4rFjDhjWv'
    b'UVmDkAb66ITffmAFhdE82TbiqzwNSaa3eQ1eNsf2qurjWQgigJ3JqalYo3sptJx6Rg20Pr2ppraIEpRPYGNJTCWuyMyTsOFc9lAP'
    b'/RBg1vSJTNlQjrVKTczqufVNgdC6iPUsX4wKrMV6a3ALXComty728R7QD8vOkLSVvkEQkJ54a1Q29wWF24DXRltd0oq9/3ln3Pzn'
    b'H57nmPtpAE31sWus+c0xkp4hqMpmd2jQu4fuRaGxRx3k3USuxhc6m0zMYJZu0xer/wwlhkQsaNaqylRl7G5Q7TFUApfd1P1KOzIq'
    b'beM06fV58MSLeh0WqOkvduQ7lkADplfHSaofd7dMM05+okxSuz3joKe6EMs2RiXNp/DFI2Gw1TDqcx2b2K81bXwFJDNC7WmmesA4'
    b'MDEy5nYqEaLtVmdwOS2RwxJOJabSz48pFYQ/bIyFV40YdQ0L7epe3QKkyayfnVH/OmV865HGYnl7h8ic9panvfqkCo8PVB+72GfY'
    b'dRM3ydbMNO6iKeEF944PolMriTP91TgWVAh/HrQSWSb7tvGR3MwX8oPe7mZl9Gh2c3js5j6lE7yx91bWE75zihXesRtScc+FSmam'
    b'n/7/SLCOGNPnnLk2POl7qCm81/k54C51ZFWlofeu9jxFPs+w+X+0hNHoTx39WYz71Ud6fFq8vSvN+Zhkx2fNacoZyrl9tL21dS3G'
    b'1JM6xhwmjW6r0g81YP6HQ2g8XZE1dnduI1GiTbGFDDY1FDMdOfbQqyCpYKq4sSXsST/iOaCCT/ocddh0plUFSOByuv1sJPyOYGVo'
    b'++w8xTqTM4rI3ApB649PjWdU7nJRLQ/10lsTdg4VV0d2+tRSncmH9x+qWA01d/gNBrth69Gin3Wjwg6CBtJUIQcFbFPNfb+eeQCa'
    b'G5fSZrDPYEIWW7E58hXf8weEkazjnzmSjX21idtXP7TCTtgniSxD6NnNHEPeXvkmScR41LgeEWD5Zh3ovlGJ2/ZYYCt6acl3/huy'
    b'p4w89mcs6S8jx6BJ28XmgRmfiE1jsfFJPh+dqDWpKEeNSYLuLDX4lq4bvPGHuAV/5KM8jJp/6aJ79Lb06zxd3d989KJW0c6Sm0PO'
    b'dPcNbecTI/1E/fH7XnaF6sT3sfA3pTE4oL7s+XTL+v0T3+kfML1A+zu5QvxI0cbtrbNk8zlNk40O46GAcbplPH3QzjYcyswWT6Yx'
    b'LKbEXnhTzjiZnAMrMuYC2o+llHUBP0//gZV1znTVtxUTwjnemL4r8/zkDkHcbI+f4hGb/57vxuxWS8n2jh94PHq4vAojY7qTssGR'
    b'S7/xpw5qaWUM5Vy/idC0l15df3m0qWGPedmW13ghd8WhvUv8oML4NaIRMyZuV/lA3rGPCEbGbxCSaHwqvJH13bN9LPvFqJztw5//'
    b'AVBLAwQUAAAACAAAACFcgzo9jFEMAABrIgAADwAAAHByZXNlbnRhdGlvbi5qc51aW28bxxV+L9D/MNoAwm5ErqUGbWwxK8EJLDRo'
    b'3QR2gKIV9DDiDsmtlrvszqwkRhTgtkph2A7gBnbqBFLgNG6bFn1wYzdQgfyaPIqr/9Bz5rI7y4tk9CEWOXPmzLmf7wzjuh4J1sjB'
    b'D39AiJNzRrjIorZwWrjQThMuSJi2A/gv77NE+ObDjZjhnwbZzoVIk4qgy8ze28N3Q9fp5HHM2xljSVOk3W7MHK+BjEWWxnz+MaAI'
    b'IxGBAI4nZYk6xF1Ql5HRiCwYFh7JmMizxBKY5iLtUxG1A/i33bvJwoi6jtuPkuZeFIre6rXl5cG+R2gSErnaY1G3J1Z/bC2nWQSy'
    b'UJRgNYYV3qYD5mlZtF0iPojpcAMUrF+kN5r9NGSrlf7mdMwE6dA43qbtnQA+cNYgvN1jYR6z0CxEScj2g+UGGWRsN0pz/j7tssBx'
    b'wHZ5loFoweZWg/RptgNnNrcssRK4NeAsZm2RZsFaaeHf5iwb3tbrriGwFRrAFVnlEhCaCqa94jphtAsKKCI/CgOnE4mm/Oa01GIv'
    b'CkOWBCLLmV7hTFwXEFDgN+Y64C7mNJxuluYDYDWLhGYRbcZ0m8VAeP7Zo/E/XpLx/a+L46Pxl8dk/OLl2enzmhPQPHNFVuECAZew'
    b'fXE5lYhEzOaS8QFN9NV4qS+GAxYgY/XJsGmpTVh/ByIUHeV8/8eHTktR1pc/0dQX2KA4eVk8PSLKFHC9ZHMB/fj+s+LkQUUvdZp5'
    b'INpFZwzSOBLM6CU9QgcDloQuSqZMIs3ntebm6oBlnTTr06TNZEA4nr/NYIW5kqHtrh7lG2VCBK4XrL2dQlTQxC25VwmjL8F0L3f3'
    b'2PZOJDZm0lT56Mt8ZByvxss7edLGVCYU/uyy92nCoO7Jokd0/SBzEsV5bS/NdsD5bUbWiI8agZIJW01S4W6qkN8yqX1YuyxjYPeb'
    b'kKK8ukxlrA/WuUHbPZfFwRqL/Yz1011muSikgjZ5HIWsmfYj4Xheq57r9ZtQqttMcBclK+9SJgdvBTxYw53JGuBhBUmGuH09y+jQ'
    b'72Rp352mvB7HQKxUNGxBtcCVUdfwfR+LDgdvugdqSX5flf/6nSgWLHO1o71Dw4fvReAkdV0UllLDBRT60HRUrZr90mWbIITrjP/5'
    b'9fjjU3L+4GHx9DE5P3k4/tuR0+ji1mtYguNmJ073wIQNi3z84ogUR/8e3/urJvV5GyK2yZm0KFBvtSbkyaC8t4WWpZLWGCRKBrng'
    b'gWKmvjhea47Mxad/Gn97lxRP7hanXxoJMGXgLvQ22hRdg3JhFGRNXTVhdSCjBtlA5EwEa+8NILGqzJJDii8+Gj8FLZVIDRbbqh3W'
    b'daQJjYc84jOUxP6rbIqkTWhKEPhtzPUUyoVnk07q+vT4/JO7aPCzb+4U30IZ/+/R2X8eGq1lqja3U5qFpY+K+8fnf35C1EkoZo+L'
    b'k9PSSjKcjD304iBLwxycs52lexw6kq2jpaXxFYpsPEWbHWi2UdIlIRM0ivkm7m7VfIfKKzW1Zla64Pp0ukjGxkhQODZlRkc6qYF7'
    b'w3Ii7sFHOHIbd6WP5kXOvPAF1tiHeGnD88fHZy+Ois/ukLPnx8XRU4swjqCmSErbacryX31XfP4IOu2d4u4TPFw8eVY8/9o63KGo'
    b'I3cuCKM4Si7J2bPnd4o//I4Uv/+XDIiT78DBZy++Q48Xn740t8VJkwvZUIxOH31c3Ht2fu+U1JLeok9zAWFeBZKKIEgyIMMLAD+M'
    b'vzyxDkCTD3kZR7DQizjoNwRQSMMZ6zW9Q9aheSxWjW5m53BmiY4SwBOy3jXQ2Lwq1BrS4aLmoPDfTSp6kCD77nJDfYwSV+6gdtyP'
    b'WdIVvebKZGnupXuATPYItAQXCTflmS1dpRsEwGdt3+/EFBrVQPZrbBVdpmkNYzhR61kHUcddwHt86OguxusBxHEdZkz2sIbjmC7m'
    b'D3KOjLzW4WFddtk+AltouQJ1jDhLSvelFQ++XoHvlhGM2TquQjxWDVwIAsnDI1NbakOflVAMQATdRhyuHBAEywpyTa3XHGA42DBY'
    b'AvlyA3pcO6ac/xyiyKchoCZlGTwSVuihFjIAsG/hBOJOdHToEhaa3U7DIUKyt9NclrF3YpxcbgGNWzdtJ02Fje8nWgdUM9rHUqXo'
    b'oLC/ClM1OlWBirL5arGhGIGAAIz7Tbkj0kGjFAAQXBpDrehqEKcXfipPr+2BpSG+oiRhmVoi6+TVzpJVsmzE1KnpTrNrvuFBFJWS'
    b'rzSU2LOQHAzGv06h1u/SOK/wVd0FXAwhuD4EskCSrQX+tWvXQGbHAXluQ1okXc1gxg3g69sS0FbOnpgJ677EobMGpl3Ia7Y/iKN2'
    b'JALcHo3MkFk7yRIVx+WQbLDyaGSOt0r1rJhVwzsMcd03oGFCNmtGxs5q/Jk1aUBecQ5B3tA2MNdMVC3duuU4PQPKk8VFsnDBkFDb'
    b'njMl1O6DgR4tHxhxwFOusRh6zUyff/+i+PYZOX8Mc9gxetKSE8k2VlZwNC3+8tH4qwe4Dz3nqPjmpT6u173JDacqWNpy9YqlpfPI'
    b'9K7ZKwO8mjJmDOLVc0FrImon878cbfxaaVq3gkDNKbNqFylzZKXuVmQY2GNXpfiCDqHRaEHOLdZDTvmUowHpewjYZowwr4DfFKMd'
    b'Ngz0pLE0Y8KZhrXrEteuO9XSKvSvJdeWaL1EboZoNHIcS0P78QacCkLYY44u5qj0u7KraAGhu0wgcRnd9s24YDOH6kMzwX8ZiZ47'
    b'cdarINg6uXTMm2VQgDw+LkkhZfs3lrSwq7EACG8LZt2+SspGSerPWmCXckP1V8sqa8EyCG4tAKPLHaiCQMNuAIXttM+aanSA0ACG'
    b'K9gkbLgmHVa13Lf8q1ffnPIWdv2gPm1XkndcCxSsrXgTmE9CvvqN+BRIB1B/oCAb2wDMcuW6EKw/EABA9Ke3rppPS0vTYYRSB5X4'
    b'tlRyT7Ujbxvw7k65ae4um6D/5k8U0oSRGeTQ+69LDq+vLC8ve1fkvyUHk/WasnavXnsrAK61iyt7666smvevvNrXD1KAvcuzmqXp'
    b'jFWvlHDU9EvvoGqdsgZmDGKFi+tJ1JcvuhuIdNyy5QIKnXGHYAM3ZLGgtUt0OdVOrpesSzD7kuTWqHOQ4N1q/pW2Eo4CUryxC9RY'
    b'fRkgF9dpQ7PacRr4dCZFlAwkRL2c1gwKV66QD3oMI6eTc1QWzJJF+9AS8eMOIwKGHZlkREBHBMyQ5t0eESlBS0YZIxQyAZ/oJeT1'
    b'Nc+fMTaAo4zIp5TykV8uIQgA2VhGfpNDuELYhER6EtUmtIM7fUZ5jhCB0C6NEskWxxDI7cnHIDL5XHOx9gfKNSutwwYGhP0iuQNC'
    b'b8iR9h2ahQFDHnCgjhTMhg9VFlAxdMSUQ0BNDMRl3ScuHvF0QPxI+bRlqTNRoecLX5fOEv7VGfVoAlvzOWmAMVcEyodJWxqxqpIa'
    b'JkFm1H/IaFWZ2dKpcVgHn3oC8XVKVhBtNMJlBdxuTW7WEex+ZI0/+G2Ci40Bb9S2NR+RDav6CfrMh5VT/KYwpUfoHo2UVH4brFFy'
    b'q2ohA9PI6jHribr+yOZKE5VM8UvJ1X4TkixL48sqVz7GWPfNVax2LeQuwFhSERGYitOkyzHlMXs15m2RSHCS7iUIp3RLLmkSzM+Y'
    b'6BJeMTcAVv644oxPH+Brz+fPi6d3iA2Ii5M7Uojxk4fje4/IDd6uYPX54yfF0Wnx+SPfqbTUrQSyE+xoBaK0xWF9hDJ1Vf0prTId'
    b'86AXSJ/AdKPrAHpEZj4CSMBlN+QPgc7iYpkDF6TA4eUX6t9EG7PqjoJftcpTQUu1aaJo3b8QCi8u1oc5LM1QYXk1znlWQMyeEOah'
    b'Q3NH+T6UQjRkynTyIwBfRerJrxJXa1sdTuChSX9ZZeoCG1Zxa4qd4WP9aDV9TCX0RYfxXh3P08ehoUUf1sjnksKg3pvNvZrC51du'
    b'SxmrfLwKfdXlyt+w5v/iXpLoRoYPhLekju9tQ+7vwhX1LnBpSOGQ8n8/9iyt4PFf5P1tuHjeS8totOKtIbqcznQ/VVK7pV6VWjdz'
    b'9ct+qVgGYCYLua2dXvI5DA76S7Cm/upchLiW4/bi4oIau0sT1Mgg+WrfYW6Ck7P+v4hX0qJxwPNtAedWMTca7V4Uh+gA9ZWatxc+'
    b'8X1Djj6rm456G3AaDqahs3V4SZTHKQ1n5lMHlIWyg8/nQx/yOnEropoah56rfob9H1BLAwQUAAAACAAAACFcAOJRnNsgAAAAVwAA'
    b'DQAAAHByb2R1Y3Rpb24uanONfG2THEVy8PeLuP9QNHHeGU3vbL/Nm3ZnFYDhTnHoIBDxhO2NCaKnu2anTz3TQ3fPagesCPkQhM5A'
    b'cJzRIe6RZBHmfGDzYQ0C5DD+Yv+T+7gz+x+cmVXdXd0zK7g4NN1VlVlZWfle1btzga1+8+Xq23v0c//R2T88Yqt3760+Pmni79nH'
    b'd9nq4b2z399e3b/Lzj68B21sdfve6ta95Z/fwxHL39xd/uuXq7ufrT7+HVv++cHq2xO2uvXw7K37Z3fuLd/9rMku7Pz0J7VanfX3'
    b'2Zs//Qlj2jzhLEnjwEu13Z/+BJu8aJqkbDZ2E56wPjvQTh/fPrt7hy3f/fezB3c1nWmrb79YPbyFT8u3fnt68g/U9t3nQDg9ffL4'
    b'9NHN069uwiK0wW6B0p/HbhpEU0TaMgydtVvZPy38p9sy1OHJjHP/pRlCEB2mziwYqTOzNCx0p5LO1R8+BN4QWd/eXv7zb0uTj7ib'
    b'zmP+S74Qg59145iHr73KJzMeU9drJoJecY9fuzz9Nfdw3tdejnmSQN96z1WkDpufW3ghf+3VYMI3zfeiO+ShmHF5crL8Z9jQu58v'
    b'PyDmrb65t3zvZr7ld+4sH/5pQ/s772fjVaE4PblVmm8S+Tz8lTshXrzJ/PQi006/Olk9vINC8eUjQBCPoG354N7y/c/OPvhy+fD2'
    b'6h8/O/vHx9AzCWfQdeXFlzV2o7QDYZAWOGN36kcTxPHu5yh2D26BHAJ0skhSPoGt9XDOr2+dvfMNtqa426OA+9C6evzN2ScflbEH'
    b'k1mBe8LdKYw7++C3p989PD35PRLF/YAaV599uLrziWhMY87XVxYGU+7GOBSE/e6dsz++d/rdTTEbzrezw152YzcMechmcSS3kF3j'
    b'fJYwfsTjBZtPg5TB+lg65jCJe8QB5yFwNfTxF0ZjRwL0Mj92r2PbDCWvifhH86nAiF1XXG8M5ICOkYLl+iTmhcXWjvWF/gap4EHb'
    b'aRw3FheabUO3es728YWm5XSwwTG237jQ7Jlii3MkUTBNkWFeFMV+gijEU3PizmozfJfz1JrN5qxOzdP+/rSZRi8Ex9yvmfV689eA'
    b'pabpWv7ItHppmpHriW0RjYwNwRZcPNCeNg3Ltm0AfdoYmi2LnswutDn4ZPdaRtvRBnoGdhREIU8R0G7ZptPFQZZpcrtNww2rbY/w'
    b'qWd0zWFPAQR54iHBmY7d6tA0ntWzh4ShbTsOTdjhPcf1FLiUuwRmWTCCBpuONRTTwbQ9xyIwZ+h5rgLmu/E1Wl4blmLSYMN0LaLX'
    b'tLI2x2w57RKVweFUzOcYHbfjEnG202sJvoxa3bZB8/W4zQFQwN2QrM6FZhaFi5rYRp2NgjAk3YmucZ1dD/x03DfrxU7EHKzKlG3t'
    b'IdQhQaNI9LWthniSmOqNLY2QYQ/+4rtAiy3iqWjbFjNBDz1Ax87+liT0RoXe60HMM3q9KIxiXZKp82PQnL6mnUcvqumPIHgaTblK'
    b'LE3yJFrZVoOmbmydT/UwOhaKp1/XfX2sg73iceCGCq1C+A/SaKYngc91PvV17h/yAagCqcRBBjTQ2d/0jxvX9b/tLxq+/nf9Nxrj'
    b'3cqSaVsPDnDOvxvoB3+T//4t/R7T70DH2XCSeiODZxloeaj4fUOieANABZGbYbNpq7DEAoDN1lY/h13pfMiBXzgMeRafz6+ZCzqe'
    b'8k08isFM9mtuqoM+z5K+ZZDReyaO3UVzFEeT2pshnx6m44vUf0OvvaYH9f7+m8VqxBRuP7hwxU3HzZcvX7B2aPBuMUby+wDmWTRi'
    b'MdCLkppb19/I3hMwc259kEPdqOeP4BxeRdMOzGQgRbDihA15ep1zYfPT6xF0huNoTsuUJjgaUae0ttxnXhB789CNWSK8S7PMJbeP'
    b'zKgd1/WheIJ5ChrEGC+OkqQ/AwZISUyO9WQx6JdM+q5cLjqKC8lxI1ns3qjgCaO+2wymPj9+aVRzmzH35x6v1Wb668BcmqQ2q++J'
    b'h9frl2YXX69XSRkHPwLF/jkoVAUY6lI+DoxB/mgP6g0hp+5BGA30ofx3HAx0F/8thpplqGLXyQqRnMMeN1st2utmF8YfkNBWWlU0'
    b'erMr53fzVqs0z7k2JEylEUnGrg/G6emh4bV8S1u3It6x7il7J3x+lUVbeyg2IWfeMRm6YzRm3oKeF/gc9zWz2S4sOU37ROvsQZgT'
    b'zTMy02M9XehpkIZc2mo3BK/V15LUjdNzyQZlLhOuM2BqX8D2+xq8aJfS44ZzMT3edtZXdci80AVZ1sLptjudRinF/dr+3gyUkfl9'
    b'7YpYLBPrZC/mr7V00eiAL2C/AJs+9cteK3cE0cz1ghT41Gx3S15jZ/9HcNRqtgqOZjgBMgX1ZwSWEhhBpQSFXbASbxzF2EiMgPZ9'
    b'6EfeNrb2dnDI/t7OYXVnMisZg9M72NpLjlTmTESwqEGoxK8/G8HkBjNYt2cxu2cAsRA/9bVgcqgxF2zqdojZRF9b/tN/QNYlE4TV'
    b'rf+AkBdShGaeMdx7uHz3/0MKCIkh5Id3V3++ufzT92z1L9+vHrx9dufu6dcP2fLD3zGZ14m0IhtO2CBbzDPNW2z1X58vv3qIY/7w'
    b'aPkp9CgJHoNM5fQxZJn3bq3+8y6lnV8/Wr719vLd25hvwpb7fJTs7wG7wS2wwKdlj90w0pDV223jZ8To7Q4+SM9uWfgy5sHhOIU3'
    b'B94AA/+5O08SSAmeDedgZlP/r/lRQILV12zcvx0xyf6eSAd+Hrt+wKdpNmkMasG3D6EVsCXgdxn+s00CAJrs9noQsiEe6otGo4TD'
    b'7GBEtPLAju32+GhtoFkZ1h5xnw+JrjI9+3v44IZV+kYhBELbh2F0fSN9ZgcCUE9OUihAx/pBSowOhLPDKqRBpJVJgQbarq08xt3a'
    b'42EYzBKhUE6rK7TJgpCYxdhioZhCC6QDmVLN47D2dGlBdTRYmfcFh3sV1AFQ0gB2GAc+pV4inma0TwwzE3KxQZZy66g3kxmmXjja'
    b'DxJv7MaHWL4gKUikyx1FcQ0sOYjXtm3sHu/1O134afStbl2oYXM2T8a13IFsg5swKDQy6WlAuYnTBmbrzXZL3yqYDfnDVu7osnkW'
    b'fcCwu9jrm/gD8zib5gFawJLiPJ2uRU8/dh5hQIgrfcBjGrppdXV0dPSbPTsdHZIderYNs3i2Hd00O/TcMnrFs43jDXpud538uWMD'
    b'rNESz21bPmd7V10XUaXnO16oWF3T2+qKLJOkA9SzkA+0AnVYaC5s7Adxms1OXVdHPe37o84IskhL3yrMqpCk7QSCuFl5x1hN2mOM'
    b'4A4ICUYm4sHOHlrZQyd76A0G4Cw3+3YRlyms+TFu3S7c+tM9z8diUu7pILumPLuS8JhNNE9b9d0buSK9Oo45Z7EbJBCCTqL5NKXK'
    b'hAsxbFbMwBIGdM4C7vGtBHy0x4MjHAWLOeKLKG6ubS3mSg5w1NStbk/vtUEIdA2TZA3CV+izDQO0BrrNHvxr2NX+VtZvWabec/Re'
    b'1quqjuDlMe1Dq2Xr7Y4FLC56FtRj9vRWb1CvUodRCUza1ru63dY1qhcU6KtL6aHK6A4sCQhrdfV1iMJmtAwbbEa720aTYVqbTYZp'
    b'6y2TTEa7i0+oyi2za3WHKKL2JkIkrNMDrrX1lk1q15XPCN/pDkdeD+EtKeJiNM5g4WhYhXjG0T2Xt/2RGF0vDOtLM46Bd5yCHZ0A'
    b'yxNpQpOZrHm9PudzFBhojqHPnYKcsGDighmdcBdLnRN0Sf48VspfmyWkbfcEI3TkaNvRNSy/SBHAzrZ1bieIFPABNsV09LaxYUPW'
    b'Ode2W8gt0+giM+Cl3aIX5EbX5+6oA0ag6dQV16VGWonnTjFek/kxkQAW0OgRtrbApryIHRKj5A45Xd/iVHhqc9/mbY0SiS2K+ZQ9'
    b'eDXgbAj+DRVsiiW/EVbeSB8n0ZGsHEKeCXsT0fbkbs3DConPz9FI8BXIb2RcB9Slh5RlbJNqSfKEDqENa9BbuiYqcEp/x9zYv66Y'
    b'Qv2sFkCU1Y8qAzZQ4YDSLnTHRq4XhFS60Tqo/Rv2lyAccF9Orwv/6bA4XFmJdAe9WVu3SZHbHb3behLGys6HkNrD1gsedGBHe7pN'
    b'Nqtt6p1uhYctsBKO7qDt0lsGSkJBSSZZUiJpbFt3Ouhm4bljlJ4h6JIvVrv8AqNQnjzHNTlHHVakVvAPzK4DjhsIwK3eaK5K2wRK'
    b'1ilZzzeo3WnrvTXrCTks0oFpXcVrqYK8Jnwkb3IDWnrXqfANLP2P5hvKDDkOZAm8dJzyiyMsqme4rRFZxNZ5Wu25RxBfoF7nuC3d'
    b'AtNjEDYw+kCKI59bKDfyGWVI2A7ecf0R2G1ngyrnxz2guSkED6jDLvPmqXvdXaCSxzyEVUFO60K6EgaQfLPEi/l1GjnmWApjb0Bi'
    b'mmxWactGYQRlsdBcAhdaZT8LHSYJTE/+/3y/ZbfAbXU66LXam50WbEynLZxWT3myesKEOr2W6yGzjda5fpq02W5t8se2RXtq6WCZ'
    b'7R/Wd1BDC/5DAScnkAuTUADss3pW1m/k7kP0Qg+aGNGb+5ZywIz7cdw/GOxS1IdMmvaN3SmE6Q78NBp5OOf2pzvQdsHKa4ymsUvQ'
    b'gt6Dbq8xvQCOFsg1G91mq1Ri7NhFk6wy5gHa+SYJZSSXWpoLfXpnOOImbkG7VRXG6k50waQgv8GQW2DWLQf+6xgbLPWxftywcz6j'
    b'Ja7a/HOpjDksSNEtC90imEzSJ6Mrnyl2sfgIg3B7gw694HocC6TjaDbjsS7UhVCzoyAJhhAmp2MIsg/H5AwjjGDiYNJU9xIiWwiA'
    b'Dw4wGcFVk5k1YVGll46ZvRit7GWgM/DB1xAWlA1CwB4KvmmXn1vZs5U9b0h4UM4lki6FxPh/s5BcEVkQqVhOFA9g1XD+/FdEb5bj'
    b'2OKUqOd6FkR9hX1TsdgZFkNCGzk2xGL6lufQ0VS31Ru5PKOBYMTJXM+mw7Oh53ERLTrVmYBZ4A6RWcQA8BilF5Av+QLD5AslrmbL'
    b'w8QV416YG9ZirhmlAPQt2DO7uwFom1S24z5EfY1a8LNW/UJHX/Rtp0GqQ6WAWrADzd3dqruiaB8ChOBndr/fNy7hyZ/XGfraRZge'
    b'ktduB6W5yIpeiKNpuk0VfW+MxYTUvcYTxmWpPgXxYjBCRF9+dB0Ii7k7eUJGJHllAxHgRaSXBysKtg5jcwe0AbJ6em6hZtgiZsdn'
    b'CCHp2cGAwxFjbAyNu/K5RamJjAks04awgE4Nu2572EW+rscdEF1BqNQlTBAI22B0sxm64rllwEYCIUI/u67nepVsQewH8aLPDg4M'
    b'3aDqRFvfBkuOG96DFkEgmFjsQreJdYsfshuIU9uHpjR2pwlIw6Sv0SOGvbVtYMK21XPquWXB8bjgDu+iEQFHrDZzc0S2BWkX1uW8'
    b'OCUrfZvAckwWHAx0O2gJtFJlFLnrOr2O31b0LgO2IWKwMB6BLXEoW5T3X0iPej1vZGyAajs9EZvDdF08ywcotT4qjoH9ru9vAMb8'
    b'tI15IIQtGONCECCKrwxrru98KoA9w+9uNNra3k5ydLifn+Fnxy80Qhzwy74bynURUXiGrS/dWaALEzgK9ZfqCTrz0mMYNp3jwbQL'
    b'0dCROOsLE65jJrPAzCVvSIMJhDxi+G6GiO4SQeO2CQMizE37zABkIY/pNgM8T0FK3PA5nFE0BEky58p7zL3oiMegvvlcI3ceptlr'
    b'MVkUiQs3B2D7D9ABePM4iZAoEHJmDASu2M8XNQ4SCO4WOAA6IQMLxPUHfCPSn8czQUnFxA2mYsVGPmXMIa0GN+C/4tJBKCwz8cbc'
    b'n4dqEzg2TKafCd14onJIbMghx6UkPAQbhcTuC/Y3AXO8uCqba1l/XYGczelWSdalsyM3nHNxxQvRFkBNPKN4DiwfJ67SuN38lkx+'
    b'hJSAAM2K+ysTuQl+5M2xONAEnM+HVCd4dnHZr2mzOPLnBLqNle5cEIMRqz0loP/+7+VyfDcFhqZNsLf+oi5ldVeZqDwCpgXTMeda'
    b'aUgAeXX8i1evvAjdW3t+cKQYH6wm46lDqTFJ3UOuMUS9TTva1wI/5JvHbUPcLlHs7yUzd1rKN2biJEs9e2H/8x175ec2e+UXoIkw'
    b'fn9vbO2fntxcvZWd0bDl/e9X9x/v7UDH3g4hLk9MQufCHiWbaErnSXYWJN/29wJAFEj6aF350H1hcjJaxHQJaFeoxnYgltvTKM24'
    b'Ipuqs+wQXIaE/t1i+SlsZkQaa7tAjEzKp1aSFadff7N6iLcJPz/9+paG6ORdQ7qsVJu6E1DtgMR3q7o8PsMaaoAnb5IBWw0EQL9A'
    b'q92q5xYP2yr0VqkE/UlhwbjQ4TxN8drDYgbLFy+aMnIGvsiNFwWzJKjcAFrmOPB9Pu0Led3/yx++lTQxEIXlB5/QTc4HH+7tCOzn'
    b'TJnhB0OLJxwuhMf+/urTk9V/3mWr7z7H0zvc2gwHsVblO91K3F+enKzeeZ/tCc0vGIi9wDL1ZiVxnbaeGB5RqzANyGvsEQed4ul/'
    b'P97bEWNyXm9tEa/FXHjahTT9wPIg/ufqAh/dhmWdffJRsbLNEre154qwLl8xOFAwgBIzvHjRhMvD4KomwWbwMNPusb1/9vb74gYk'
    b'W/7b58v3H7PV3durx5+CltpVxeKvb9SqMn5YFDik0iLhff8vNz/6QUksKrRrii40MDMn6tFrmUZphfdzCqXq4hkC+KtsWDHTfilC'
    b'gfE0sLJy9zDmZOr3Syt/olKBieZxbkCJitVb91e/OcHD6JyuYT4HhQT7Buy9wtcMUlzlzbdmDVgEESXoTXtD12Nh8aNIq6yQevLV'
    b'CTuZM2sCsoUnyjkzS910P3bNSJKEbuKTvBlUkhjXT4Qwiohv+fUtBusEA3l68nshiBXujl1wfmiythqlK8aK9cQ7VFsqDxUjWWVf'
    b'ruhkVElUhxUG4dXYwuxmfDoqR/yQ5FcuMZhWm1m2tsk2FtdATGYZY9NyVFuLl00pjtjJBmZygrNklODhNYa9ks/rdh8tkpDzJwir'
    b'DP0Uo7D65t7pd98zKbCgGMtP7xcWIetun57ce5IpkHgLWyAbMnJlOIPRmXZQ8SkDrd50ff/5I9C6FwGMQ7BT07ww8K5pOhN397O4'
    b'+xKE+fMELxtfpLZaniCUUYM7eTLaAHUWuvhmeLLXT8ZAQzLoFMLpytWixD2i4P1X88kQ4MII0p+rwBMIFDCivJzySU2LD+0m7n1T'
    b'ODLlUhkGkyW/FUy9cO7zpEaI6/W1KJzas7s4kGyl3hgC4p0LbPnpvdV/fckwgBS3XpYf3GJnd2+tHnzJVrcer96+i99XCB9K918g'
    b'cPnjF2d3HqL9YqsHt+WXFOUbPnL3YOIy64jogXrDGoc1SfFg8NWUrgOWiK+O3cB0MAOHPBeHCquneJEp53RpxjJDn9rMUYSvV4Jz'
    b'tsZfHJV30oaz0qYm52yqnq1ZTLNb3pzVw5urB39avfMePH0IqgYpMF1FunNv+bt77OyTu6df/bfCe8bmM+A0fzWYIMr85l72kCct'
    b'6zyk6mMAFnxR5SbxJocUtqueadpugfw6hO3R9Q2oZ7D+MZ466QIqT7/LeVYazfC7kbjItXBikUI/1RcpYh2sCndjHIe1AurMtaya'
    b'bFdnIJ0ssCsTZmWEcv6+q6Tqu0Wqvquk6rvVVH23kqrnVYhKvr5bydc35sPl1Hy3lJrvVhP53Q3pOFZGwJbVzuE4F+nvcSqET2W7'
    b'yFTrWfa7MYd9CqGa8XxavMyCGXmrirpIm0CChct5CqsoAAQ/BE/bqyDD9gxV0Zm1ZEhFJabQu7wc82wEQaM7pVU1Rau6AkmHct2z'
    b'WiUp7v8KApuBnzRHUfw8pHi1WuDrIiMjsIPMsMihM9jlg2BQH4h61JswGuzBPB1frAykRhx5QzHseB1sHOGJGS5nDhLn8xFmLeKw'
    b'jYQF5A+FBPQgXOCC6Fscyjfo2osvvuvBO8o+G0bpuHr5GqFxtYJ8U1kt9fNjdzILRc1HjG2OQLVrs/7+TBBd11ml46msZ9AU95pq'
    b'cg+KlWWzAdpshiZMCMauliMjSESXj8it8Kyuur+8KqV8yEYx3zW+wJ2RtuiVn9uvXX3+V1dfeqUpBwqSL+Nd7toIR46aBAIyBr/K'
    b'FBDqKm6LuDrAz7DyD8sOsn0UfYo4i5bzUMkoGpHRh1sQ32I2+xV+qwhxi9aoZZ+C5TNkIOocsu1ciikaH4jvEz+iosvJF6t374sZ'
    b'ik/ZaA4xNsNOb/WGhNPWuK4qwnGmCTD31sGmGHmwpT9hNw4AxeBSk743g+k1rXRxnsx1HrNwFH2yQFLR/+qvMotduKONdg4U6iqW'
    b'YKpfoVFdJgtRmnllLJuS3vIKXOYLxO8exPSXmKibAU+lD6e+c8Bz35KNlaRvHE1OpBgrfAUwKLNsqreoXo0U8QgfodkANmF8Uts8'
    b'ixyaBV3lWAsjpyjlaxEcDhtUPpEDQUoEKwnlXiU6upR9gyoTVywRaqKEov3vx8i/wj/CppZcKigmcTqr+nxya/kv7yGIpikmHSkt'
    b'1XPRaUiq6mytN+8rDmZ/yflM3BAUZTxws9mdQQ8CuWvMTYuPHpF0Hb+VnLKxG47w+kN2autKHueHf9kdS3caTMQHv9FIjgHGPpO1'
    b'JrU3k/mQPujEtBB8QuGecIU5OEnS0PWuEWtxnbRx7JwBorsU52IRCmh47urVV/EcKiCiEJE2B7sI9hFvX8I+FBQHsAB36q1BKTTK'
    b'4CATcxWcCAIFRGpwFjBfGKVoJZoV/RX/y9X9x6AkcF+rckFBKCPkG2rlvHSa8EwYquYz5TPM8HJbhw1ZJTZfNDY2Kc9FY5obByQp'
    b'QKGFEC0GeSuJq2CUMrAu0IBCPpOCJg7BrNc0qhNk4GDEcQgoneAKjYdoD1TmPJC10D/7PBwrpBCAKUwlUvb7Qsvuf4+F2Yd3Vn++'
    b'iVSXotJCC+UxHgwQlokgH2FJ7vSbL/FbbJmAi6RcQ3xYrvvjI/xQHpkhEWRBatlzUa0PXBcRW6bfS9dTyqJQkAeGYelQpKBk6/wC'
    b'9dufZgVqlQdbuJCCP0+ALwrc4tMQ/HxElLoRx48CLFXGNxdF8spDVizOZG7PwK2UOUq/iP83Fj4U4KfUHd7oPWUGkWdNhTNVkwII'
    b'HCoxf3lTibJBke3Se3F+Wxor0itlsGio+LmEv75eXeCvF2IALxWjL9MpkMintUZeasC25rQOJsi/it+B1WxdM7T6upgSQvzAqYRK'
    b'Hk5f/mt0aQJZ4KsKn0cXsjhfz/2vLNCr6DJ6Rm4QInb8JY2ZgZERRFE1fyPjRIl9oOnn43vhmcsvEr6Xn7l6VeD7y82PKu5cVsVJ'
    b'QAT8pWbeVg42uJvQn7AoQEAM5ZyUEcCkSvj3/y5fvfzSr5qyOp8c5AwbNCWqTYxTzgMK5k2oSqLOfImV91TMj9ogMy+FF3VauhT+'
    b'zdyURJbYifExaA9alMt+LaeekGmbpbkgfkCVxYJa+lsdByqxg0ZNsgG2SkZJBVvqMlAScifPK1affUj7Wb5gcY5iZccXVUryDrmk'
    b'8no2xv1VVyjk4UiRmNi9TuF9KUEpkoRSrR2zhCOIQajQgSIkdgzi4BcCyA147agOZMptPMr/foNVr8Pzi1hn43LvtWvR9i9fWZds'
    b'xWzMOYQyQKgsp4gzP1xMnNNcB3GEeLQUkgj4aJhgadin6wkCVZa4VmiuQoaQ1vcZ3e+aBFP8TibDVcdbF4fjvNc9LvXmePB2hbxG'
    b'r1SSyrPkfxQjp46OQo509uvyhknDvc5oMPUbZsku0oB2FtXGbFIsxFiNWns7n1R8yt74df2CVXwRmw1fEPNhwfvElEvMMrZrR9v4'
    b'adwFs7NTwz56g000zTVwb+LTH/3ISARlEDbtCtCmUo4eVoGWKwDwxnFDA91aKH8IpFGDdvya94qGCMdNUyspQekrebRMhSSXTmIG'
    b'W/VKKOdrutiU4u+LnBOdAf+pMFN2alJMB+WbJJnwCkbjnhF0xeNpIqY4u3N3+cUjppyqUR52+vX3bNNR6ulXJ9AFPfLPKi1/90X2'
    b'BeuunIaCXizxYr23hoc8fDJLFxiiyiggk5LqeBG3lkDUgTEH4+rx58ZB6EMki4qwpqcVo4OA6o0cL8ar5vJSDvA/OFKLGDC4FLKL'
    b'k0eyqhprgMPMfSV+tJm5XzowRw9cRlR1RnFzkzva4InOd0IScxZolOML8DXr9uwJa6cTTrxHDsYMjHj6hKFDum4uCD0fHwSqCg/W'
    b'Qyw1stoQVIF/w4KsUFp0cBvS+gK9JLoaxTXPcV11xQ+iW1SOY2BVVUJlKUJrCDdc3hh0xKVpNPaXd37PJPIMRm7soEI27Z87w32t'
    b'AYd0uQxdVEhzS4rDcjuwuXJVLE4GI3kYLnEIOmRnHkOU3kHq5NqyZlohrQn/atS73xDbwSR8hs+bCfHGUZTwlwWCahktxe+OxVEG'
    b'JoPgvZUzkJ8xh2oLNkxowkRGyeIdxtF8lpeiBaKBtGkAIDGDF9gWjyVgBMphCVP570MlVEOWIw7EcYkc12gAYdgs5yoDQhQAUOtV'
    b'yzxsFZgxbK1Ew4k40ylAX4457n1NPdHQcYL81AoToUYjO8IQJ0sNJWRFlGLLlLMkOhQCk+9fzEnJThlkA73QTHg1NAgvKph0Nr1I'
    b'8ypR4EVxtHBD8THq3NXzKUGEHJwZ6Pk0GQejPIhUUJW9Ffj9dj2HmkXlAyaSoroiQ8AdUfdQCoOSY1U5xRMf+hN05UPEp3LJVGuL'
    b'+32RHonC4yXWBUGz1bpbdkRHccTmg73s2xZZHDY2UlWpxVZ0uMRZrMeUON1XksM8djT1SoV1h1kiO1AaN5Iyn44gzkvG3K9UxCUx'
    b'eQBqqLd9t4GoGK+uYxGwOY2u14BNF8rXejdPVzqOVrckr9xnSGprpBW3u59whplBJ8Fkjjfq/SvJE054qxeRN1fJ5R9o5EAiBtIF'
    b'ZuDz+ppZ6Vr0GqMgpiBMlVNqiBqyU+zKrYW1c+xcirNCFh63yjMQeFw7mn+zOJyvxGJK7REES140FTq5bZaKuVlqq1QCKtG0ompK'
    b'q7pXpB9CcxXMNGtu8H6Ypqrv2c3nyJCvl6RYseBcQLK/t3lAUxR/1Uin3dksXaKGXLIkBd+zQ+wK/7EpF+5yRSw/AlJYmS9+z8DF'
    b'qlwtHehXyM+3dH3x+Ypz8MJzVC8IrBf7xP0pdcWbF6PiWtPc3XX9W79cUaW8Skt+Cev8HSgdg1WYrXTJkLPE9/O+P2DVixk/dMGj'
    b'dLdDmWDDTRy5wiI6eFF8dPJmcRMD/e+NOo3/P1BLAwQUAAAACAAAACFcSTwCDiYWAACEUAAACgAAAHN0eWxlcy5jc3OtPNuO6zhy'
    b'7wvsPyjHaKA9kXx0l2xjBpvdAMEimEWQfUkwOA+URLW1LUuOJPdlGv73VJGURFK022dmMZe2KapYLNa9it51bTtYH3/8g2Xlbd12'
    b'Tp8f6JHurIJ0z3scdpwTOdFuZ63cyE09bxpsaI2Dmed5hRjsSNXTAkZhjPhbMVpXDQBc+WHghaEYO54HPjHxoyAWg1XzDEO0LKOy'
    b'FEP9ORtqfJsEWZCPE4vqCEMp2ZJsxCd/Jw2MxTGNSyLGXqq2pgOMZjBzAllWHQIsyyxMR8SfOkoXrx/bpt1ZX/7655+t/6rpm/Uz'
    b'fP9iW1/+QvqcFBUZB/7SNn1bk9628I3+RHI6gj0PA+36nZXX5Hh69P3Tmx1u/JdXO4lPb2s2q2wbQDGMXMuDsa/eJrL+2sBb9pe/'
    b'tUNr/Z00vfWf//3F/vIzqZ/OjfUf7XCocvj+b6dTTa2//7sYsf5GAZkepjs97Sq+W3amO+uFdI+MvHzJjOTPT117borxETviGR+n'
    b'f2+GA+0rQL1pG9zO5Y9/+MH6yNo3p69+rZqnXdZ2Be0cGIFHWVu8Wx9H0j1Vzc7dW8eqcV6rYjjs/NQ9ve3lJTukXQ0kh7+0GR5p'
    b'XVennlpksDz3wXLt7ikjj1Foh6G99eyNF67toYN9nUgH84FUD2vAyunoiZLBljeAmADJ28buaU3zwa6a0xnYm9G4ag5Al2Exh1gf'
    b'Q3vODw7Jh6ptdkfSVKdzTfDL3nJeafZcDc5ATs6hejrU8N/gcLpKWE1QrQ/+TKy2t/Jz18P3U1vhqU7zdkXVk6ymhUBj+g4A+BtN'
    b'OzikrttXWuxbYKpqeN9twhQgEH2Rgb4NTkHztmNY7/DMYN6ubPNzD2LQVwDZ+mjPA5NFYEMLOLYqxOmj7Kz/pTqe2m4gzbAX85y2'
    b'LHuQn+CER/zLoSoK2nyzPgDTU03e2SrzWzDl4NkH3z4E9skuq6dzR2eWkJ5aH6/AOk7WUfK8e6b0hLtEbHecEhUSUeKXVZgHcZLu'
    b'+ZZfD9WAe9v08PdASYFMKTgR6HrcedPmVr7rb0G5yLyHrJXYnmt7qb3ZxusRUtU0IHKbsiNHwJqzLjDxowfaCYQ2J3X+6LnAno7l'
    b'Wz8IugnxXq/Xe75PEDFGYHIeWgUyEAKeHigyzy4OQSJGIpagWfYEuApeHuix3+UU+WT/j3M/VOU7cBp8Be5lasXJ6PAKmmr/RE47'
    b'P2bnskFqwvLP88FwLJxroPFlD3hgz2jpMMhwmK8dOe1BX8IUNoZC7mzcKKLHPVcK1a90xzWZlwBRQFVFoMp84I+1gkh1fBppGOBe'
    b'xb7Z5zb7B5wxKOFhh1sjVbMvqxrW3IFCeAfFWtNHb21lHb7S0L5/dNdW1bzQbnjcbEN1oX7o2uaJyzcIKqdu5F7mGZn6MHFdwUcS'
    b'5yPIIyDSkJeZhhLxgC3LHSxFh/zAiMdpkDISJEiBVFBghEKMcG6erxg+tcAzKMIdRQ30QtmCqfmwTqQo8JRcCykr74ubzbV0bh5O'
    b'kUkRJe6eKTC+Hnvb2nhxr2xkd2hfUDCmgV9IVxEHVBRqvR9P5Il+G7XRbGVUEDtSDigC41a/fJm3STKQVfAF9kJ6HW/mF2TRqgEN'
    b'NIqVK4uydIB8H2XbHXeMgf4HeEbe2/SY7c+ipKcKhoY9TUgvQHvrPbOCB1K0r0B6B7UpipO1Cr0so2FYIHAA7IAV6am9qeEYnQLd'
    b'LE1As7rNn/dcUOJ53/hR6DS0ked+F7kP17au4OJaW4aHn6V5ud0iHkKjSeonjV8Ol81LRV8d1J8VCtBVbqVNcYcqQs9l4kbh64BW'
    b'sP1NAOIRoHgAbl7EFNbBG82CM7Sn3cSXknoJYKYdsJejEB0lRi6Bv7fxEoOeikc1NeoBnxkdXygACbrvMclNUXK3S+iBAXgYadCj'
    b'LYMeyNBRKWqwQhMsI6KbY1tQ8DKyXjsNpuol8gYTd0imjnMErr3WWIcxk2RM3dSl3lZdcPRcFmAlB0cDG6pg5Ymf6KFA00Ogr6e9'
    b'RShKOEFi18DjZk5HlwvtqQMTQYsfh+6MikggyVFYBW4YR6myfS+CeMMTOK6KbQlxAUJH3u7aWie+QXHjuIPqd8d0MB4Pnvvo6Fjc'
    b'j1dg1iSjtb3pgflq6nAvp+2m8Rz0ERNFPvA5CrjmVlCJaw9XprB/yxiM/Bu7SxQNHKAwlsxGmed7VFdTEpu6Fkg9EsM3EUN4pq8V'
    b'RC6NdmyqZebUUhQY8yPkvR/Jm/iMLtpe9bj3unG6xrdi764saZaqnZgRXUp0YFQO7QmNjw1/cLHT0kqqjOl5Wz9RKCVvXRgJ1KDT'
    b'hJ9GuRXatKblMLme/3euwHCKSGdz6iqY9O5kA34hT6j0p7clykZL0yOdaSws3Sf6R96Vi7uaxC2gHi1vKgPP1ZEfPRAF63GQu44O'
    b'J7D6SNcXfFxXEVGU+Gm04BFEQqKZGo+QmKYQkwkIIAmZH+5VsHzKRYYxrS9ByrMyLjGiWzEdQF8qiLByqthHieD8u4noCxA/9ecj'
    b'rmx9jIfn4Yu6auA+xK0D8d39IoIFDjwC9w/Od+ir9HMPlceZmx7CWNSSLBK0NyyE7+0NaPjh4OSkK5Cd2+IM62dd+9pz9xR8c4gA'
    b'4alCYSQO6eZcg+e5BX2yV2ADIz+w3Af4SIBJiZW6D+vvsatbA7LquaULn4hFTZj9CVwRMIgXufb/7pjB4IiFAi0ZrqZ6rthk1XGJ'
    b'9tJWuN+2OdEOHWEC7OUUFEI36eifuqrY4/8cQBhGIFSBNc/HpscwGhT0I4TcZbe25m+bOIIBKaBC/5CTx0evTCZAP5BukFEaN2rA'
    b'CZ2yharVdbjq8UWy+U6Fv0GGrnrjeU5ZB7vzsQ+EpVUk0zNrgZqcerrrKRgXMkyGcjQagIOFmpVBADF6b8/DrqzeaKFDHw53nZ5i'
    b'fsCjWkaLS8CwYNcPTn6oamA+lkNiNN+hIRFhCT+ZCBOXvvdgpyLWX/W0AZ3gcCJZGmBkOni3QXlF4I/BesoHuA/4OqakgD3Nr6t4'
    b'yXhg1tQOogfbQ15ZfwrpBiJTisbwgvUxRqC+LOU5rYETlhF6hdlfNsQ/0T1q+rKGkIznzPYSh9y2tkbnfuWngR9GumFN/GgyrBGN'
    b'ypAxAZ4+86GF7sKU9Frdw26XURAa+klEzkJvkAikFIiFK3Yh8q1d+4Sut2LudW275crWz/0wjO1VkARhFK/3v4JIFvQNYn0Vrzs8'
    b'ehJvoyIet126dMvd95tA7ktAdFx2UCi5yhP7lRJY4X2BOS87LEJz9J5WWUbcksaxdiJG3ySNtkkWMF1EgbtzoeAMKml/vxr2ULna'
    b'm0TTxcGoitFrF+rYZ2FyjGEyC8IFdszNNJtIYe74FAUKS5NFk9VDx5YWDpzSuR7skRLn7oXqqnY1TUaHrnYmv2YqNtzS9UvDFt6A'
    b'+ZNVVOYUILdCGXhYCO0OQxxLIeHkBWCS6Nae2PqatvrM85toPnKtmlq5sVoxmC2L0XRcB7KULmv35dYbhXR2ktFh8qf6nq4Ia19Q'
    b'puFvcz5SkIMdaOtzDYoGvvc3VvqlIAMRPOZwEfrxS+l9mRKWKxLRvCTIkl2b35EN+z4G0OGiYyJOR2Q7g3nSCNp5pu/2iomC8+6I'
    b'DAFOqOkTbUBk2lcl5+SZ/WoTWKPev5GSZJHH5Bihy4JmxdWDkYL0BwpWKi22GSlYJCJjP5OTw1YpkIjsAHtD5CrvUWYQ8YtNWIp/'
    b'qc3H+ICZemv6357DcEYpHeWnm1T8J+6Wt9ApYIjv4dPNSJehyp9764OhChjuPLUaxDJMRdVxH37H8f2E5bSc7XI1mA7xiYy3O08i'
    b'HSUCH77azt9L2C1dHgFCFEIw1euFLwfbi1xmKNREUeijoV8JIya0vMoUkoM0UhU/T36UKGEuwJwIemtlBSaU1alfWGbNoWWJJVUY'
    b'cjBrj8eLpaJnOm8Zt2d98NHdKghDP/L2/OuYSxq/IoOTrgNkfSvQBWuGwflfg7Hxl1BCK5TMP9sHV1VMff1YDN/sqw/zBiuwjoMo'
    b'CCWWuNSn21sQu1J/pywykiS33jnWJ/2lPCQBc7dWTB/Jm+fCMs1dq1TwIZwUA/jWP1pQKIw95uN4U4RiYkJFLm5LgGT3uFpdjZCF'
    b'GlIhS5ZHRNcSAMebFfOsd+3V/P0eI4EaBjVmagKm5AriMYL7zNLJCKiJ6HEF0PMQ4ixrhbeqoGPGS7z/vXZi+6mZ0BsOZkZh59Q2'
    b'5ZlFcSKgNgTLwbwGK7g5IVtDBIdTdf5fkdjr+2ipL4uaRK2oLnnkE9Pg3xuJLxdnHTSIglAcD6oz7Wp2KlXRwzlGsAWX6fY85O0R'
    b'4ykR1PgPpjhzGyQYZ96q9GCiOvNjpWSzNdLqzo0XShUfE46sgCKHr2O8R9My5ArIBIUZOKUPw2FpI1ae+fzgzGAhpH9USPjjcPpm'
    b'ayPNt7Wa1/U8P/JzLSeMwW9E712mXCxTLpbxU9+Fo9Ay2iSMwuR37mY8EgFzG9OYkt+JugazLAs3Y9FYe6Jop9EOiTSOoqu9r443'
    b'6X7Ri4HZQIkSzPabjlgu5bhzhUcTWb19CkDSjqlw9mT6OjZEgcNHj0bMx0DeVMlayRMd7IFrn+RWoy2mPiOWGmYVLeEIbd2Xw7QP'
    b'TCpbvrEEswpImMWB6nzl6HxpAq1n4oX2N6EHlgCgFV17UhnP9d3EC7Pi2q4w4kEy/BMS2u4c0o4NXkJYhSOI6V/Q63rYAO+6o8VA'
    b'ICyDpZ27lhmIllB/UhICn2dXIkxQAiQlu+KPuRU8LLahe4N6VnFzDZvF2H1y0Jnm86/kQeZY2gRGjsVHZ5v7FKR5fz3QjnnMYrrT'
    b'nWtqzBnIk2AIDnU484IIw6Ekx6p+3xk0euFhty+vttGi4kULng7/7bUFH2XI9rcP67k5ZVFMwDW/v7Sk1XNiUbBgbSTMm9ZL/Lc7'
    b'a8ZCvtZTMLItr6D7Y13s3vYBc/y4LKfg6tEV2KI3VgK+rEZv5dpwyB3d7ymhLTwL10t9JoQ9vEhl6t1gAd4G/OjbCi/wo/eZ6+he'
    b'O3++jKgeL0o88kNM3YwOmFBD8UIxzdtf9qLKVJC00Eh+vpYUFgidpSZ2TaXVO8SCZT2QHEiNRG1oCCZjsMqjIqC+ho5ooGbLYJZg'
    b'53/1vjKFI/74ptg9krOfWjsGyRF1Y6+HvDBoAG1l76s/qY243JalqHeEy3rHIq9oBt4fCVZ0TAptUx1PZ5ZSZJ21codFpNnPMd2v'
    b'poiESqQgQINUNOoxzH1nJQamlxZGa+yXEfqQaSWMw0dYS8KZHPk8oJFu97fLerSiv/b39ujPTfpBYnvYS+1H9saL1Db9xH9YT835'
    b'Da3X+q40F5FU9berG8U7G2vN0Q23AWzzN2DthYmdunbs/wakrbGhkAUqop8wZd2KIRAyREJ+9Ta+f98lDum6xpXOa4UKCmnWk50Y'
    b'vYRNZ8xg3+FlSZnehOmd+1o1xvVU115zQXbg01pYddcrkrPZtU7C0pwrMMGgzYZ3jN0GqqS6gytxnNa5EOmwJ52qdKSthM1jM3nL'
    b'+qc5Sc9csRXgt4xyhgZ32cjRFP6JRIPB7FhoLi5WD1Z8wpHABqZEKNPlSjTgskaCPu/aus7ILB1uFMTE4n1l8bwez3suOkyXPhJv'
    b'd9cq1yJambPvM2BYV4P7uR9yMwwgjGKjlyItH4ULGzajwXwg8BzkZRgi3Oe5ESQ6UwV4hia8Qe5TYSZ8pDxa5/j3uTsuxRL+Yq0r'
    b'fWphHCfFYrK5ZC77VIEfBb6uOdPU3SZ6fZr3sPtB6EVBIC11qIbRCz5WfT9+bs7H7J4YT2p48F3jPQZlqbk2l5ReGV6kladHeQpb'
    b'TC8aIovSmjkiwoZjY4PEhMKY/5R3bcyJGjv3jYlSgdvcY/Bb+/tZE0GYkDjPInfGWkXxdoOr5CdkGWgjT15D3BxTGyvN6uJK0BIr'
    b'bb+GBs3vuqeUSE5Lcl/76aJ9VRG6wot87w7zZuqWNm0mm7kyBg96dEq3Qp40HjNAMIrwmPDcUhf8XCXn53lFoOf8EjfKtvHlXvCZ'
    b'aqmFA8uKMVO493uvhKTLvM1Y69Xj1WtN9rPpAJ/9MjYAL5kR2xz0pmY58Ten5fnppiLZi3h8fx8jq3HaQfqw1ivPcyNjyu6+oEMY'
    b'jD0vbLXTAb1BQwuZpCS9KNV4FriA0NggvqEfuVFu4Hit/0xb3+DrLNaXEpB+6E7NUMsK7cLb0RYrq6ecnHgy6Oqtr5S11WNbkTvH'
    b'o0EYBmGhUKJ0S4/mxXa2w6KPUiWBdt6exHe8G2TyD1g6WTJUY/yvTlav+bB8zOSuimgAeQzvbkdKGCp0YsRVonwyyySbtOL3sGOC'
    b'TbNy9ivEajy6idPINOVWb/ZEUd/U43EziREu6Hsjsjbm3rVIPSPFE5gFEExbfD4RNP9yH1VisgPX7ysFKkvohbo4cZcVLBUVdTem'
    b'gDSKgiJIVG2derlHL8ourgXwIxg/CZMo0Wpufhyw1gMlNpLjAHhYtu3wT8q66zmOojouTm46DZbWxrqEgsZ0SX0Fm89oohrU1L2M'
    b'867WTK7XZS6buiUFI8NZ4ovYFYHwn44QsZNHsHol7XpgSvCVWXuYuB3v8Cd4UWLNf/wC7QdlMT/eu38cL7vDU9JUR748PgU/0tp4'
    b'Kb9EismLC779p2f6zpqXemuc9FF27RECt/HifixdUmWfUJj/95H1U1toFMaZnjSReWMX9uMLYkvzVact7lZgv+O/4jH/4IRoXIZ9'
    b'SVfQpwsC821nNuTJQ0QPuTkYU+//yClXEEzCGwiK91QElylqcwgpGitkq+UqfZDetP35crzqAIx672K8te5LPr24Zg+wJqp9LkCh'
    b'/g6ZuXQrOiR4aUttB5fOQe2CV5sBOGz1Cq8ijjzCuUjXGqcw2lRLA2A3L5W5l8VNQbFL6b5frIMylAxcPW5fXJKUr34ph+bfZEWj'
    b'iQSbdzH3Tk+aMxKVQbm3+XPrJzhXufuj3eW5kn9YNO3ghq6Xvq7nUS6ieiVfP7mYM86gvfI9N5WO952XdNBrkFw/EZKJ/UtVC+2g'
    b'tJKanMqeSB9e1RyRe0tzjIyA98jnZdk1YU0kDLZvWl2Eqa5BUDU7J7TNxXBhWs5tyOn1sRi2cEJl6RirdWpnqbjufTFL0agqXPVC'
    b'+KK0rS2lSZX8Zrq8bW1E+8qtvPvKpd6kD1UhGSuQt0UJQDujuuZnZRLp20EbK3VsUl+79uCl8r2HmXLK/S6tHc3n14Iv2tUhW7kl'
    b'ZCKhQc4nK2SsMYh4gy9mrtDqt4NNfDCXUyeLPVcKNEQXKX0TX0nJde0XECJV9jH3fl0z6Gx5TZoC7u6PcjpnsafgX8pAz+QIwyUr'
    b'a0nieXKQzk8/TQGaLgZx7NS02YSfMQsmd9Aly/BEdiPUXMVVY8d99zk8FekGObjnJ6QnA/QZcyF3ctOU8HRhxG9Ey+40gUvzomZ+'
    b'4b86xmMXTRtOCiQRnr3JXASSJ3xFj3tm/S3NkDTq+HMzkfqSHH5+qspdowrXMJIE86r/wtlqMus3HB3tKrJcqlAIdyUq4l8FGX+w'
    b'f5hE4Ifphs8cCqk//SX/1o72hNelwDc+kJcKwjtMTCi/GQb//j9QSwECFAAUAAAACAAAACFcAAAAAAIAAAAAAAAACQAAAAAAAAAA'
    b'AAAAgAEAAAAALm5vamVreWxsUEsBAhQAFAAAAAgAAAAhXJmjWaPWFgAAhD4AABEAAAAAAAAAAAAAAIABKQAAAGFuYWx5c2lzLWNh'
    b'c2VzLmpzUEsBAhQAFAAAAAgAAAAhXAO0QJhXDgAAgSEAABMAAAAAAAAAAAAAAIABLhcAAGFuYWx5c2lzLWV4cGxhaW4uanNQSwEC'
    b'FAAUAAAACAAAACFc056IfVkIAAACHgAADAAAAAAAAAAAAAAAgAG2JQAAYW5hbHlzaXMuY3NzUEsBAhQAFAAAAAgAAAAhXBleHjMp'
    b'BgAA3RAAAAsAAAAAAAAAAAAAAIABOS4AAGFuYWx5c2lzLmpzUEsBAhQAFAAAAAgAAAAhXHxxooVJIQAA+24AAAYAAAAAAAAAAAAA'
    b'AIABizQAAGFwcC5qc1BLAQIUABQAAAAIAAAAIVy9tgB4mWQAAPhkAAAUAAAAAAAAAAAAAACAAfhVAABhc3NldHMvc2VvdWx0ZWNo'
    b'LnBuZ1BLAQIUABQAAAAIAAAAIVw485/ZlAkAAPAcAAAIAAAAAAAAAAAAAACAAcO6AABmbG93LmNzc1BLAQIUABQAAAAIAAAAIVxv'
    b'U5HvaQ4AAEciAAAHAAAAAAAAAAAAAACAAX3EAABmbG93LmpzUEsBAhQAFAAAAAgAAAAhXC40KUP/CwAA9ycAAAoAAAAAAAAAAAAA'
    b'AIABC9MAAGluZGV4Lmh0bWxQSwECFAAUAAAACAAAACFcX4dftJkEAABWCgAADAAAAAAAAAAAAAAAgAEy3wAAaW5mZXJlbmNlLmpz'
    b'UEsBAhQAFAAAAAgAAAAhXDZONiD7CwAAoSkAAAgAAAAAAAAAAAAAAIAB9eMAAGxpbmUuY3NzUEsBAhQAFAAAAAgAAAAhXDG0lkBY'
    b'BAAA2AoAAAwAAAAAAAAAAAAAAIABFvAAAHBhaXItbWFwLmNzc1BLAQIUABQAAAAIAAAAIVzkkc5shgYAABwTAAALAAAAAAAAAAAA'
    b'AACAAZj0AABwYWlyLW1hcC5qc1BLAQIUABQAAAAIAAAAIVxYfSsLVwsAAG4sAAAQAAAAAAAAAAAAAACAAUf7AABwcmVzZW50YXRp'
    b'b24uY3NzUEsBAhQAFAAAAAgAAAAhXIM6PYxRDAAAayIAAA8AAAAAAAAAAAAAAIABzAYBAHByZXNlbnRhdGlvbi5qc1BLAQIUABQA'
    b'AAAIAAAAIVwA4lGc2yAAAABXAAANAAAAAAAAAAAAAACAAUoTAQBwcm9kdWN0aW9uLmpzUEsBAhQAFAAAAAgAAAAhXEk8Ag4mFgAA'
    b'hFAAAAoAAAAAAAAAAAAAAIABUDQBAHN0eWxlcy5jc3NQSwUGAAAAABIAEgAUBAAAnkoBAAAA'
)

if __name__ == "__main__":
    main()
