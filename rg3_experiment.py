"""AI 응용제조 4조. RG3 우측 몰딩 텍스트 36조합·이미지 6조합을 학습해 발표 HTML을 만든다.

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
    b'2kJ3pqdkEXk+eWUWRpOUxAqTLW5Jylx8G4qFewYcE5IOaIeo1coUtFRblX4393dQSwMEFAAAAAgAAAAhXKXjW7D7CwAA4ScAAAoA'
    b'AABpbmRleC5odG1spVpbbxvHFX4v0P+wZV5awCtKch3kgWThBijaIkWLFO1rMdwdkhsNd7e7S1p6k10mcCwHkR3JllzRpQA5iVIB'
    b'ZSzZUQAVBfpT8sgd/oeeue3O3qhLHyzvzs5858yZcx82fmJ7VrThY6MX9Unrxz9qsP8Ngtxus7bm1fgIRjb8bxiNPo6QYfVQEOKo'
    b'WRtEHfO9mvbFRX3crA0dfM/3gqhmWJ4bYRdm3nPsqNe08dCxsMlfbjmuEzmImKGFCG6uFGGiHu5j0/KIF2hI7yzfWX5vRU2PnIjg'
    b'1t3fGHT8hL44ppMDejg1fs7+/Pc7gz44oW8PDLp/PjvbNOK3D+N/fGrQvYf0/LBRF0s5CnHcNSPApFkLow2Cwx7GwHwvwB01smSF'
    b'4S+GzeG75ury6rsrq8uKgUVLO8S7d6OFPnICs4/8Gy2Gb/hGC5GLyEboqL2qV9P1IhwqoNWrsB/gEM4KRY7n5sFyMKEVOH5k2LiD'
    b'AyMMrGbNRhGqw/LQC5Y+KmyiURcrFq4eOiGj/FEF4cswHBcesWvhG9D3A88eWFFC/vrMJ6dwU/a51t2Ac6Vz11+aMGmhEOcZz2vP'
    b'lcHwuk+Qkz/Gm8L9vzC+n0Oweh74sutgZMziGmCNuvS/jbZnbyh/DKgWQWEIBuhEmI1Ik7Kdof7FcV0ciE/wEalP97zA7qNgTdns'
    b'OxFeBwNGgYNMgtrMsEu96nz/ITDn9LtSLiEEghDs1RuQCFu9Jd/tAgoBR01HB/TF+ez0Yr67Pzuf0oeT+PEme36zDQhhFHhut+C5'
    b'G+0WI9Oot5kExJxGHSn2XZTsrQ+6Aa9ZluO3IzoaA5M78fGZ2jTfdmaXzNBMFqUgyKTbtgZBwEOMj7q41pp//Bl9dDR/dG7E33wd'
    b'f3aesqEDOn02WUcUIy06Pov/dU6/2ly4XGlABiEZbM1eT0GAxnz3DLZVjsDcfWY1H4AjUoICIZn+gIRYbrPn2DZ2YefBgM2rOy0V'
    b'JrcO6POpJu06LFXP7UEUea7BEoVmTbzUDMcGdzMgBFQVY9eMvG6XABlJ+K8DB0emmstpMxMIMVuFGEMtOhnR12fiuODM+VShxXVQ'
    b'40T3ccAe2Ykr7E4AKYKm8IwT4iHbDMG+BiDOwIOkoqbe5Cp9RotuHc2f7xlCxPGrC5EfnNC9o/jRjkGPntCXH8dbD+OtoyXFjUYM'
    b'7Gct9JEF2xUCVYLK2iY7EpMNOWAX6ekxuEZvhSMxbTN5MlKmc72VVkpdreXr+p4N61A73Z42ohtFHtQAa4wfvUrZqTperlQMFJjE'
    b'QccL+si1cP4ohR7R0beAaQgDzBzlVSkE2HasqEpR4Cwmr2bTp0n6lqOgC0lTGv4aYh6RudQgj7Qd9paKjaWWoC45qUn1AGc0+/bM'
    b'oKPJ/G9j7QT5LI7o9P1BhAOz42Bic5MF/uj3sPT1XvzlSfx6FxggwII+mzt4PgoPHCsH3aJvd5hRxtNjujXWEUKfONGl6xMVIYqx'
    b'gm7pmDzf4idBrgbNvZyZIVDweBoBkZJdQoAN85MqOzhNA03uoNXxcfvxkYtzoUDoekYva+VWBDuAnCl3/ELhwPlKoPnjbTrZpeM9'
    b'Yz7ejr8c1fJ2qZhVsdfyAmzKwYyt6QFafDZF+JZuYbUlSManI8k+KPRqq+FLBe6x0gqo+5KDLB9ZArrUbCitHKKzUuS6j6LAWefi'
    b'JLpACLbbG0payIJQiawN5bV0QOYBb2uSzc/VtjbZne/vxp+PYHe38xjqeJRicraUyJOvSqvEV+WI8/IoKlbF3jHAWFJMlSIQ5yo2'
    b'5yZBKMd6crxMy7FtgjeD/Cg/NZVVEbREKAybSKlIXLEiHPQhldsowqtIY0cFtwRCAvOzbYEnAEzNOdl2iRxzmFkXVQaY+KorwaUK'
    b'IaF4eBCyM8XpQHIkFeoaqPF08zJUiDcWV6Yrw748me+N6MHXC2EBFRFyVcxfrRjgoem/d+izs4WwnZWFkDBK8lpZMjGjqVwBQbLD'
    b'gkJnJwaeleYzSn35OmXhH/7+fWN2eggRk+twA7IkV1/dhiKR5ajmGoZDjE/O6Msn9GDEXHT8ag9MFeZXbYxjpRQ3hGUCTS5n46fJ'
    b'qfxM4izaisDQMsnLpjInZq2F5Xk0J7ei2Od/l5fuZN8Xbq6MIgowKuONiWLYFW5WeC1xdAbLN3/prTdry8aysbLM/9UMXnnC97uh'
    b'D37jQ1aBQl3gsZAp8mSo50pcnX6s4quNWVXaFp/ZYYoBn7tR9k5wF7t2OctsgzCdc51bC2kT2OjhAX0LEXYTKpEjqAcN+uzJ/OlD'
    b'Oh7J1h09uIA5MgOc74Ln+Z6d9S2IkueFxXIJLKYvD9m4mJwm9XziaMKX8OyOI/LwxKI8VENpeQCpzex0csuACnY2vQ/TIXpty8V5'
    b'DWbpNT3azFQPsNMqkfgo6mUPvRs4NqTGzdrv4BB/DQcI/99RD/BXPi3/mf1/Rz2ww+ZPtfpVSOmWqIjB4g84TDVENzk9thCqKAGq'
    b'D8LiRr1brrR10Noyxb+yQaxfaoLLC01w5TITzHmYdeVhhC4arDrcehO/mlT5l3K/lXOgwkrMAJJO6R+5kTVrqe806O4ofrlnQGFM'
    b'J/drrbt/el+xrrIf3d4KXpY512TWEBFR62t7L40IZWOVlb/nQ80vMxeZgYlTQaHv+QO/WbMdRDzlWVSZlWQ7ItWUc1rzvYv48/35'
    b's0/jyQnr3c9OR/TBFBILIz49A5MqqSnLE7uSdJhR0POsDOUSv+e5nQHPLEsSXFngp7EvP1lEPZZ1G+Cbe56dyKGlZFneIBlEXsez'
    b'BmEr3vqnvuFGnYG1clWt5AbKfYLzjLCx6+6LYfE+YyOCzUUst2B/wLhBaOzoLY+ZAfe90rnCjF7VDGEvYkadIdaj5BZJJylbmjl7'
    b'4SwkuNxOMm5dUpbZkTeILI/fGPlpZzFtH3KlV5c/kA1uvUkMge8wj9JxL0XhXiCDwvZ4jW3o4ikyUL2NjBtavI2oehsKpSiM4jZg'
    b'qHBGMMZULDsmaxOZjzCVHRDE81SSs05mDFrjJlf0L2wCiCbRlRoArNyZ7M6mT2XaMN89huOT2UOua5crmgUVZigEbYBAq8p3x4V6'
    b'Kcz5h8vL+9npG+DMSBiU5X1LphygH3rawzqSs2+n8QMIBtMd1qikf9+kX92nz09kd4pPne7M/rMDrhJyIfpiZ6m6PZBjEfV9wvoU'
    b'rKL0grDgFGQ3SmcNRDmaj6aZBpKA6ThkcXMrCyrQRPZVgubYlyNJj5r2f/nSVDcChxeibbCGbAhrpcKtDC6lguMMEgc8cZjvAZUE'
    b'HxTCzKRr7bGCMIyqNUYpuIUCu6arPFMjMSh03BmynqkH5XXRj+u5APgCHwGgTGPSawGGYNpeJK4ACj1i1WYtyXJAhYW8GQLrpoug'
    b't7qgvAySilH4HxlFZI9b5mfcQ6XIaa9Q+bBiW2eRZkNSGPWEzFiwTjwv/zHA7PUmfXAiQrWv65y6HeD2oylXgIcYkZwOlQbylsCW'
    b'lUM+e0lVSNDjXOZaV0Wl4lpU0ete4C6T+8Wr+MvMXVPRP1amgQmRNrLWKi5/JNgPn2wbGTLCNReb+UpI8jrdTLv2ZkiEzlbeiRAz'
    b'vT/LT+OtvVCkS1D8mHgIcuV3Gjx2qteEcMYdNmRXK+sMWStz9t0FeOjkqNU8fWmhzWr1zLbHlfO60WO6z8tOnopASfpkW6taRZda'
    b'7xcLUuy+e1HPWJchX9BHfpl3K0m31TouUBEA0rsV8Q4lrTfwc+FZOP/4m+P4cCwjSgnFjG8UytCGRCpM77SLEzknUmol4UuPNHxq'
    b'aZzJUEZd4b00h8BXgnPO3UDTMdRrI0kpH3JA/1NHkMdyCxfwMXis8eNKrKdahXDJmXICqv+/OGaxbgW3kqs4GN7Hq3IuyqfljJmn'
    b'VeKOWrKtE9CuWl1P/gQCZMp/yjU+gwDFEyB4eXE8392LJ0dQIBu/RUP0Rz6Xf704SJKgBIMjdjwwg0AFoerfJ7D6s+zXDypUIbGf'
    b'DajuXIih91yWeqhfUgTd23/B6z6GzAO70ZK/seB3J4ZaXLIsuaH+A6djMG14cQbuMv7iwPjhky/YRT0rDfmW2E05ux/nDzxfBx8g'
    b'fs/3P1BLAwQUAAAACAAAACFcX4dftJkEAABWCgAADAAAAGluZmVyZW5jZS5qc6VWS2/bRhC++1eMdQhIm5FfPVlRgh6SHoqmRhL0'
    b'IhgFLa4sxhQp7C4jqY4Aw1CLNHYBo4gStZBbB0iLtvBBSNRUB/cPifR/6OyDFCkbQYACjr2cncc3M9/MZmUJtjq8Hvjxq5O4N4To'
    b'cBy9G0eHE3jw2QbEvQsp/OuP6IdJfNqD+KdJ9P4AotOL+HQcTY6jX8+j388hfvUdfsP0n0l0fBC9HkJ89Oby5feX/WF09KYISysL'
    b'Ri30q9wNfDB2vWDH9kzYXwAohIwA49St8kJpAQWpGnlie6HNySNKiOEHDmEWCBFhyhLAIxyaAXOlehlWS1JaCygYpVKiBFANfMZB'
    b'eEAl6aiSWG2XtI5bAxmj6BF/l9ehXC7DmgmU8JD60qiymiqvrADb84hN/fh0ANO3o/isHx0OovNx9PwFRO9708nosn8GUf8Y4l++'
    b'jc5+E5WreYHNN9ZlcU7/RU1RGe0xk8UXNq8XazQIfcdQ6VZ0+G0TbqkEKmvbcEed1rdhU502NL7ugviXreQu4VuUNG1qi0+jgdpe'
    b'Uh5VnCZeY2zVmCI2/uuHd+8//PJBUVzQoEoYCyirSEsp+5x0dDhRuUUhMoHXadACn7TgLqUBNQoJbQYQn/XitwPBlOm7XvxsMB0d'
    b'SM48/zs6eiYKUTCVO11x4bB0JZGa63kKvgXUbn2VY0M+k+tSzgD+lFK7U3SZ/GtkfD19OvOckGERySD8FkV8LZzR60rW659MR0M9'
    b'OdPRj2IuLvu9+OcXl/0/57LtpohmQVnQIKrzUL6tGC8R+KHnwY0bsHg/bOwQiuDvub7Lta5pfgBRBguWfXiGY4k/gH2AaHAiSCtI'
    b'PHltiBgmAo5fjuP+BXwcYPKE0M484rJG/CFY0/EBBo1O5op1LS+6WXbMYjfspqFCW/DYFOH3MxOdL146zlJcym0HGnpiO8guizOr'
    b'PM7thkUhNLPslGTIaCk/rt8MOUNPQr9YDTwNEU8W7EmAKfgKCnGO7yjdBnFc22eVvW0zG1jeyaWVRs8txtm9pYOn5lpdSYuUOGGV'
    b'GAbqtRMoDJahDUsJWFLD6Jb62nHtxFPXvDqJWAEHV/b/HkalJ0pJHNS8fsCzqozbvmNTx/0mNSCOqjGm5cq0sivUaMNN1a8Gsf2K'
    b'i0t0RX2zqu0RIdD+xWvCqgElszWh9t2e6zuSz4WG1yzM+CwM1IZGIFlcSQPkSyS00AFpyxdKH2+Bcu3ZHUKTPaMvl5dnIZKspR46'
    b'yFpVpHbKv0Q1CDn2G3WlVrFF3N061yzUH/OjMjPmAbc9tE2sUtKEDQtaKW3CBhKnhcTRD5RgjQonaINDYZYyrjUPs11RVViGNVnX'
    b'a2qBz5vCsqnsGnbbWLWUzMx472bOaS9UCZKLrv4rezv3wK4hGfDXshKSdtO4qVNaRV4k/Afi4X9S9uf8KNTYY8J4vlAcBzNTqNy8'
    b'ijsrxxbTglVBypw/zYirq29fhregZrveJqinwFCQbieYcNESVg88x+ymkzt72u/hyOjJKeUuttRMqzUoTqWFrmnwTpMENWhhy3B7'
    b'yzHAypGa6xOngG1S9o/qLsNeKS2s239QSwMEFAAAAAgAAAAhXDZONiD7CwAAoSkAAAgAAABsaW5lLmNzc6Ua246jOPZ9pP4HtqOW'
    b'Kj0hg80lhGhHK+1nrPrBgKkwTSALpC6N6t/3HBsDNuRSOw9dHYx97nezOtdVeknavCrtIi959+U3y7LtorR5+syjFQ1c13MPYuXM'
    b'zryOVk5MCEnlUl7+jFY8y/wskwtNlbXRigWxn4Ry5bmq0mgVpDzgvlyJGSxkWeyF6QHRJVVR1dELq58UzPXhzNI0L5/tuGrb6hQR'
    b'en778tvHl9+2CLHO0y7Nm3PB3iN8OOAfu+UnWGm5DfAup7KJTnl5Ym9PzoZuAz+r11a/QB3//LbZhrh2eGbnyDnEVZ0Cb+T8ZjVV'
    b'kafWQA2KYd2/t2uW5pdGUHOoXnidFdVrdMzTlJc9bU3LnnkHiOzXPG2PCJolP5/r6lKmER5nBdAP//OyfeJFkZ8bbrHWCug3y3O+'
    b'bVbEA5H7Fv50GPEplcvODsTuWSH5tj4syKvHXl3a86W9hh71y+oRPXH9lD8DSocwGgKOPSg2sUL6bZB/RD1gVck6K/jbAf/YaV5z'
    b'YTSRFLYSUMFB/dekOBWRfeQs3WyFVZW8GB+PedNW9btY6DTErMifgVtQcxMlQD+vD39dmjbP3kHj8Fi2UXNmCbdj3r5yXgrVoqpm'
    b'eLuBOxdIpWANlgObVoYvWEe6ma+53YnVz3kJsl1WxAKYLgMC7Sb/xaOkYKczmCBYIN2Sl9eNCz/XB7HhlefPxzYKds4BDwKt4pls'
    b'KT0UvAWObeQQKbe3ju/z0yI6d4KO7EB/GnDfWYDlSVgopoSdEdYg+7iokp8HybNyR78HGvmOYxHQ9x9k6/baPlVltfl3VYIFsGaD'
    b'T0IrymxXsccoJyYNGgmgqfbSDBTkpZDGNSNANYdAkFKqUKfCltAkSXeHiUCoKRDqaGitvJO+g5LrNYA/9RDgO9+mrrXaJWHGyNTS'
    b'/pOyltnIABD1z69tfeFff1ganimAwOWEx4DlzW6OLIW44liOtQdeVoHPvSze7+fQ86a5cAX7HsLOMFcIw+u/CdLgIctYsJvxECIP'
    b'WbangReGPcITS46YbXQjk3InDsi2Fzy7tNVh8LcsL4qorEp+aNq6+smFvf9VwTtBwHQVrFgu9ghZWVZAMhi21fK3tpPW64H1umi9'
    b'VsPKxm54nWcSy4q7fJ/5PcgIYzEhscIgCXWF0eVgSjJ7yJcWnldyhSDIu7YG4FlVnyLxC3PUUwD+b5Otj74vVnMRTYet1tbdN1Zy'
    b'ifME4tmvnNdPW7qBPLbZuhui6S3Km6deUUfWgO6crz822gIxF+jXH2vrNoE2ujWEKDD9AVtS89fuCrW0+TBNf0BuGacNVL6UBR0x'
    b'Jewlb99FPqh5k5ddhWGifY+2JJyKq1+2tiRoFnxPJ0BA2lwX23UpSXIGIgY3h1AE6byBZHMeXjrKRlIGPlDXYNyetQsfjAxLEKFQ'
    b'ObAyPwnrjYZdFoTcxpI53crLLC8hKg6aYlOZ0Suq8QbVTLdTEx28tYCIxuJwCrIclhk9orbOTyPrV1Xg9ojEdg14yoscCilr63sD'
    b'M5BkjjfklbGiQYF9HyGJlyIm8ejMLg1P/5GfzlXdshIp/ddP/p7V7MQBxYCyc76NGj0s2aXngUluSAAl0NoCKRT8abtbf9Dw7sHd'
    b'Dn2HTA+G6w+f3jvohwIj4h0O7tcfe//ewZ3n4UHH1Q9iKJ1Y5uJJX54k+smZ1KTRdW3VTey7yrKGt5Ed0oUDaFRQumo0bIn/4U+f'
    b'veBjqurmbsmnkoEo24acj3kGxa2ytGobHqhEGwtqkPIuXqwyRC0F70EJ0xLbyKvYAq1vVRy+b9Z37uH1CNhENcQhw73W7DynEV60'
    b'TxFUVa0N2bNI11HEMqCtU+Xv168qbxIUxSQzQxNHfW8gXskQkx9IztNrZEzrS4k5GAuiYBD1RMarnR96+2ShUhJ4MXHraLbJpa6B'
    b'8L4yWTEfWsn9x8IOo9DYhXyXMYWoPz0szquPHUn3WRYmKr2AvOqquG9sotdBZUT4Z1ZpEiw1sUOysJ5XvJ05Tz9Tu6JVPWBCU/BW'
    b'wwvov2QVEziqitnSx2pwvdUWa+CuR37iUcrqn5rlyOZwQdlu4sU+N5UNvKBr9GbiBhNpoZxQeqDSBog4Q90GIlhgK8qq5NLYL3mT'
    b'xwXvINugDCM6MTQHWu7k0L+x+zDkDkLKyzRPGPSRjT4nUP2i1AGHklHqRDmQijEjB96o2BpnC+CCvBMmlv9CpvqTEHA0xsnW4yfD'
    b'yb0FJzcVgjX5zWbFdwwbtuILhLqyW9BZ7xdpwoOMfEaDSmPoO8RUaahIkhRiEWw0q2Z7taxxg4HoiAMV0AkDnacaO9RzPU+GBfPQ'
    b'37YUA6AYSECRwup3jQQW8xhiSy9RkG8CVZIefuSWu2AlnxrwNMlYli3xNzmnZ6k+rGhtE9UVQ+Y8ykIKu6Gk/bEo6ixLfBYoPj1K'
    b'fbI3+JRbHgK9wGuWcSdJlngdIECdztsf/ZRFTpSwDbxiNiARyUZPXujuoVfTQpgTE5dkBhs0dHceU6aZ8oxdClXVjiOpP1Hqs7mU'
    b'WO0MN70ewmEth0LULi8naDCTqGXxpWA1PquuBXgG9N0wU5FTIgw+G2/rv7xudlifQYR3vHshfj7c2fkQi/qcj5KErDjxcrutziKT'
    b'Ka2HZE+YMmQ5UZS6gd9JdeJYgefF2FQB4UJCuGrFN6YMi7DOrGnmsHB1DgtHyeu5jgbLafh/f3TY3tsirEc1RqDrpVVeQtZJtGHX'
    b'I9NkgqNkMZiYJvQYGh30SZHSMdVh6uuFvhdVlmtEVmcoVtGL79WqI7FWc2JF0QkqJXER+cMm+pT2/mQ0+FTZMUUP/lc+m7oRpYQ5'
    b'5kSz2pBtAAZM0YDNTOHPoY+B5LnmUJGUEApuJ8RHFCyhQrOYHIeGewFTP3FIQC9LJ24a5BVkqlv9BDZ15JYvXcF2hpoG7AsOSy1d'
    b'QzHumyERRjAE2wtm7EfcA7zCgn/K5LEgBpsfbFwEmTu3K3eatrHsdvuB/YTEP9P85Xo5PzjnQkGPNfxukisHcL8jyEfuNYZIKncR'
    b'E5h0WKGK5MhKiFtN78OP+58CFetg4j5lUEf0If9vC7B8ufBw9jpVKcTivMyqbn5VpEsbVQfh8HpnLy1lZHyEbY1ZVzl/4Bil6Id5'
    b'RIhZr4oWo96Qh1nadKYND4aHYZsavfXsVo3KWzUnw9u7/lYtXn/2inHsO5SyH/HCmp85a5+8jZat1pps/Rlk4TzjKAXZ/MyF3hRM'
    b'lOW1mk90ml84GkjnY8Ed7lw5GehGe5DXUPQz11CGz02LzRFTW8OJ63cUIOB+BkQdZ5yNiMFUb0J+b0HmzUW02vlpyDP9QgEy5a07'
    b'DE3OZXuUUn6q0nRtjeQqBHG8V12FeCG2qEA47HKZF/ihTsY2nM+wqeX2VGgXtMpTsOAh0rU/Jps+YbKBabLi9lZ3tUWPedSjwqt3'
    b'9opYu8+Udl29qiJlF+rtb8KK5EnimW1eW79bk0uMHiz+BJ7bd8OQhqASGLM68X1FYk4BbgYtJGRwYAwdchj6wL09SplekbL43mP9'
    b'MaLQnHsyZ4NihLdg51TM2vz9fmgf5DnVHTx0nif7dBdOsE7Sp1ow2q9rQf0T7ZeA22dTqCkt1MoD0QSn3iee5uxpDAYhBoN1N3yp'
    b'cu/jlMmXKWSHHd9252W93PsPOqYDR0CpbmDNzxnEPBIptxytwx43kN40xJ/JoLUbR8L6i9uD5+GUwGnRkbprqQXT2pLQQOYotP70'
    b'I3Ijhoy07PJQ2fmJqlY+2yImeUb5AoKqW8X32JbOGrSPSaOvvZO4IY5EdLzrnnbnwSjXSc86awAHMO6ghb5+n26lU3SSD8gJmXm/'
    b'MsSnqTnNS20Ry6Zvp8WuqlmN3T1xk6pxxkpPxU6mTy2l3MwirpFFFC512Izk1Ppu3YjmeJ1mWAZsGLBRaYQ9Dlk7Dq7mDVWAtEKn'
    b'96uhnLvJCDXTIRImzI8sO5lREHyi9oonoZROXdiYMBsJaWofyJw2JPbnQcQI2JKG/lujyStnJGDpm41+117sGgPJueYZrxvQQXpJ'
    b'eAq2JZKcfFx3s2+kvs8/7Pqugtp4P40F23iRPP3wQH9z5Xpdu/W+fX8bBCFOSjB2G7ew/wNQSwMEFAAAAAgAAAAhXDG0lkBYBAAA'
    b'2AoAAAwAAABwYWlyLW1hcC5jc3OdVtuOwjYQfa/Uf4iEkKDdoDgXAo4qVepnVH1w4gm4m8SR7QBbtP/ece4JtFL7AMRmPJ7LOWdy'
    b'qJlQbgXmLtWn83TdAnLjiuqTbtL0zPI8cV0lLtd+L44hxr1MFlLRDfA8xNVdcHOlxPO2idCyYEbIinZP8P3jD4f2iiswLqqLdp5c'
    b'6LpgX/SiBE/sl2ugrK2xi36bstI0IFsnOOGHbJOSqYuoqOd4zrl+JAYexmWFuFQ0g8qASnJZGVeLv4CSAA3a5R1szPQYeUkBBq1c'
    b'XbMM76cHj0RQvoaF/1c0F0obN7uKgjvPLskbU7upKvvvd8cK9v7UWLj9eF8KaFNLLdoiKbDVukFy7eLNWJHtyKl+OD87nYv2kJJ3'
    b'vf8piOrHPilF5fbWvudhviV7DBuBNUnkDVReyDu9Cs6hSlKWfV6UbCpOFUbNCvdif7F4OygKUWtwmHEib2s/HxsSoZtz4H0YxSpM'
    b'T6GhE522+ySVimMljawpwRCxwYI7G5L654AtEtS3yyxJlqJlYyARlQZDvTle+sDt8+gB+AWcZy6KglaygkQbJT/B7U8dgihpI+uc'
    b'S9tW8+UcfP0xN7Qbfa9axHROOwu6YeHJB97/L0p2gZVBGPFT7g/NFsZ59hfRQzxsl0Lr4YTLmb4ypRDWwSFywmQ0D8JFYv1TWV+Z'
    b'FnpyS5Zp+ofge2n6kgsWCHFNuZK1i3dzed9ZjiAFnM0pPBKe7d+6mKf7bz4CP435aUKubEwmS/joVrWSvMnMuza33cmlKmn7ZIm9'
    b'cy207NeAojmCAgizYzTAy2Kz0fQ4UBl5IBj+Vk0JSmTUsLQpmLJrvQ7Oec7AvvFS4vteMuhNXsAjaZXDFag4etCPPxttRP6F4oPL'
    b'ygzbF1bTGIOoGbdUtwE5hAxRTXpTiAoGAlp0vsQknGfXVEvO3tA+LvPF2syZmjXKEu83qyZo+ejb08qg1Yf5/+ONLTrGUljNoiQ6'
    b'RNvkrZQNAfRiHp3DMD4vONG76jydwrWnSd5Wrvw4ymJvXYiD0C1nYFTJTRqkOR/49GqGlXtBy7IwU8FmajWvl1WQMZARtG1CtuJD'
    b'cyPb3FPfXCqqK0LNzDvtv3TaX04az0swNI1Z1VK0AJpDkRDC/GyYm9zjGUByR2GBdjABxnlXrF5H+rvFPi7AluMXoxr4Y8k/erVq'
    b'v9rLZdZo9ya0SIsVJUjup2G4aheLGQDvg2uDWiPO4t7ZxH6cch6cMMpfS8BJsrOzp8f2CWfR/rmcjs9lAb9XXJ39a3llCRfOCBe9'
    b'nBA9kcKJSOFoNCnSrKfnJV/JaI1j6jkbpSSekbObwv4/TGH0sf+eSoDNyUFpVwHeDtwtZT/Z7XIoiFXb52xqtahEH2O7kW1qejP6'
    b'H0pFulcB+6rUDuhwmbiF78C5c3bm6X/Q1i64tDFGVlN1SV/dN3IehscoXcmbjWdFCHxvGGM6AsvDFYHeBkCxRgxhzWcTGd8I+pMc'
    b'ctYUBk/+DVBLAwQUAAAACAAAACFc5JHObIYGAAAcEwAACwAAAHBhaXItbWFwLmpznVjNb9RGFL9X6v8wHbWSzTrOhjRAiRYEiFaV'
    b'ACHSC1qthGPP7o7i9Vgzs7tJUSQOtKK09IMe2gOoHJBa9VKEUMu5fwpHdvM/9L0Z2+uPzQfNIXb8Pue93/uYOI5LOhfI3fffI4SO'
    b'FSNKSx5quokfQpEoTdRkcGOLdAgdap2eX12dTqf+dN0XcrB6ut1urwId2VGgP05CzUVCJEsiJp2hUNojqRTRONTKI4rFLNQsKr5d'
    b'C7ZZ7BGRbBmKax3JLQ9kkA7BciTC8Ygl2g8lCzS7GjP8y6ERn1B300oYXj+MA6VuBCOG/qYBlysJ01Mhd+hmWXEaDNgW/xK5zjQI'
    b'8PF6oId+PxZCOuZ1FOw67cVB/D5Pos/hhLuOFFOMHzx8HpFOp1Oc0XXJamHIrVhROpAazBhrpwqmCs+EK74dozOFVRXzkDlG2Mt0'
    b'tBoWbByU3ouZr5i+KUXKpN5z6MqKiQd4qqiXq/djlgz0sOrekAURTwbqhJHP2ZcEPyfl0e8LSRxrJMbME9EnXXrw1aP5w+cHD1+T'
    b'2Z9/zB69Bvfo/Nvn82dPyOzvB7PfviHwevD4gfn+9NXsr9fz3+/lvL0CM7n7mmsTt8N8V2mQFM4Ty+5rtquviEQDB4ga5wqO4oBB'
    b'mgKuHSORK9gvR26bRScMGnAuiRd8rQI1HFqkLFd5Y8sxxQlxwSIssohCmPxLGop5e6yZQyecTS+LXQxhm7TJGhSu+XWkUCqZYnLC'
    b'LqkUIH0rgNJGBYlI2JFygeTBypBHEUuQX8txid+ci2PxfCFuw9E41o/DAcr+BpZMFZlQHuhmtXx4xFByyDXK4uMiOX22Tc6Ts+vt'
    b'Wj3rIeI4YVMo6tTJvSgaVQCPCUTU4VEJSCWcdnfYnkdinjDVQ7gajSVWYmk+iFwNwqGDdPQKnzbD17jSvhaDQYwhxTSzUToMFMc6'
    b'BO2ma4D5BST3K9AqfAWHEsgD9hyPcM/EoYH+mPURMEgziilaMZEil4WIWZCgfBfpvYVFK7uL0Ef5i2RtYwPCee7jjazT3M503nZA'
    b'l+uRPcxclkSH1xXZIByPWuQrlaKJWRVKEXh/5zr58O7uPvyyruyTK/CeObq+hnk/80m7RPfK5HNIPncayXtA2QDg49udI82axKFp'
    b'm68I+nSh0uYQG4YhUNBvP/ER9GL7Da1ZXGaNkOsF34iD7mMcmECiBVju9+ElK7oVFQYAtsEKzGixw0qBs0WYtSfUtiBJpscyMSaq'
    b'HSuvsxy4GazcHLwKPXLsYPNItw4+wBXAoPEVOlzPLTe5zCnjodscAwanZgpguEG8t7wMMZjIhr3EI/0gVqxXqcJisurxSQcX/liB'
    b'Siu2ORdjHYoRpr1cStX0Zzx1BOSfSyAwLFyZ1EOP37/TdMGObC3SSqWtrrVb9CO6WT9oJA4fCw7lmBs7YY+bg5jDcXKUMkRbMqhE'
    b'zaiuzcwptAMAy63P1j+N4ZkFwSx4qpuFQacmEP2E9ionAgdq2kqrVqxhk5QIy6KBZe3LZAWjlA2LFn374glthjbDIMQsi0p2aHez'
    b'DFHLfFgXXloufLE8l5qf4EfGEwpci/IGYgR8vZeaRSAj16jNXSGLUJ2xDKNSg67jKGNujm2c+QhRj2wBIRk4S1fbWr83QVWdoyBw'
    b'vGWjhFavBpl1t0XJv/+QxaJIW9ZkF+nqIgLrvIGVZVxsiRXGSYmxEX5c6jr2fXCYcw2hZZitOF4TCKLo6gS4cSdgCeCajgTcuuAL'
    b'k9Rz3M6FYiHJFJxQA9TFhNU0LEnXYTr6gFX1fx3Yjsd159/BdAi3mh0rnl8Dm6ZLZWr0FNt3/tK0XLkPZbL5Ju+hwpyD94lTtJts'
    b'67ywuFfVyzsJJieeL8C7rHJBtaQVpmo5SGhzOA0HUozTmrojCodWbktk/suLty9fzH64Tw6+/xUqAsqB1gtXBsngHe5Khr2Gejp/'
    b'dn/+8lV+VaOtWixNUybz5z8ByV5eW2tQz2/u/Vz8vfwyWl3DIy6ZWYOLFq72RtsiNkt5t7uy5uHdEHwpLov0zdc/0p7XBcoMbpNP'
    b'vytTHtPesv3BNt93ad7FrTOQ0DZKk6ub39ALz0/lmCoPP6vw0O5fMByed/Nwl6ispMlGq8kVcRVA7PHe+oE9Q5PnZEVrpat1a6ur'
    b'iAAMkTXXwDgrSAOoMnuJZo035nGtpEGgdhXHfzr5kqVxELIrQx5HkiWOkbGMhm0xqm5CScLVsHPX/s9qH3j2XXNR/A9QSwMEFAAA'
    b'AAgAAAAhXFh9KwtXCwAAbiwAABAAAABwcmVzZW50YXRpb24uY3NzrVrZjts6En2/wP0HzW0EaAOWo9WLDDQGmM+4yAMt0bYm2oai'
    b'2p0x8u9TXCRx89LJAFm8kMVi1alTi/xyHKqqzwnGjU/b06nC3rUo+65CP7KyqcoG+8cKf+xRVZ4av6S47rMcNxST/b+HnpbHH37e'
    b'wtuGjh+fUJetu4/95Qyr/b5DOc6a9kJQt6/Lxj/j8nSmWRx0Hz///OPFOj7LDvjYElBjlPvXX/tLWdBzFsYgVu4PI3h9QPn3E2mH'
    b'psiYpoj4J4KKEja95gMh8P+/2qolS/XNwqvwkXq07b6m3YcXruDf5a/s5ju9T+4mTPlfP3ze/kunc90PLaVt/RuXlwJ+4/6/o4Im'
    b'YdJBgYJPcIcRBczJVwCzf9a4KNFrjT58AaVNAvhbXFc9YLRsGkyuXQuvy7bJCK4QLd/xTxub8yJ06NtqoHgPvsh2cD5XKwv2RwCt'
    b'35f/xVkYwscK4iMWFB0qirI5ZYBebwMRwEOgpH6HTpjMkcdD7kZ8OSKRhVyYsOMQOZVNFniBx07LmcmylyIucoxV1WIZfNPJhwHs'
    b'2XhXpq+wULx2qH9oSYFJBjfz4P5l4b3ESbJOD2okvoRheIh2cq3PXDr0WTKrc1hjdEz2nFvGaFaVS03lgEM01cJoC9Io/qA+N8Zo'
    b'Bi7jHZESwf/NUGNS5hlFh6ECbMH7HsT+XSCK/B50x35bl/TbbPSmbfA/yrprCQUBsHZFTrEPangzTJbzZ0eCamApoRIo9xpu1gCq'
    b'ZY6q/DUMgi+e7+UVqrvXiH2crKL3y3IDVlwsFm7h4o7SJGJrDDddpqvk/bxMAWb6xgtYGDz+3bvO1hPbmA2XIWy7LKOQbXNsKuvT'
    b'qH20mYmVvdZOkfdUVAu0799LfIFvEMO1dx0BLvRImBqgO2PrBYCSRaqNX1XcObRvEwFcl/FqA4IYKhcTzDU96hZcCt7uZyXg6j9d'
    b'C1S034rOnWEGFoWkrUC6ON0XFJQx07H4S2REO/f0uMI5XTq+camynVXxD1Wbf2cKqYKPbUsZXEZ914xI4S/LjzoB6UDLIa/6PWhS'
    b'8iPFPRiDbZTLC5tvOYBS5jtmco/9q/kpcqAOxCwjDtYoNcGqH76SLzhw3oryPTuWpKd+fi6rwuBBFTAHBKYE4hCUF7D7whKfVRcZ'
    b'+0c/UjnD69T76sjpMIGKo0ZNjv0CU1RWmnF20sPykgG3zIaFVmJessYUOEcKAfZqMIgi7cWXCFEXvwAGjkPPFKQlZXWXDqw7y9EB'
    b'ltNCcFk70Lyt8bcJDhIzsbFf6sZuCoSo3TBRACffO3wnjr1KXmeFHYMLHONFWpypqym3PT1715HpzRgRq3NcVQ76k5Efs8hnxjbC'
    b'IjSvCBFeQb3aXoC2JvvrwN5J9wFGOSlJr8Ycuoyi+UFmKJuic9SZ/opN3qwgNgrc8/SVZejIQ1axemRvgAKom20lVUu4bswG0doK'
    b'K6YLr5Z9vyWHcYvg/52I311gbDIvAwjqBqpR0O4RBfHr/agPbXW1PZasGOmz3LWQpbv7Sz0KCdRoImAh9EGn64mUhQ9hD1QAnQRU'
    b'D0Pd9CzVQh33GizDI5SD8l24i5iRoi8LHqomeZcNXLBX+JeSgZ7Bi6RYWhrYH7fFAB8fIJB7rQSoEc3P4H9Y70SZML/lMvBXjnrq'
    b'zeVkT6HkzLnqZnyoSgHrSgCxZV7w03Whiel4aAbe1kByD/pVEJ9sAysCdP+tOXJ4zg4tsAkzvlnk/Qm+1mNfqCKyY0v6UfGEK77T'
    b'WcVY61XogKsrp/+iJEKjDFzkKjDuiBEJeHlnhXj1uQz9witMuJEbw6IxeU2WGpgXSprZcAAxPrIBJGT7rN7uvHOsEL9gomjqBJRc'
    b'ohYGiW5ZIQ5MN9pf1p6gwmodARS2vHoTPhR0r1fvqyhyyvM4YAw6i/jNdgxhFgcoW7l7l86vJF8pF4puXMjra1RV6koTgiWC/xtm'
    b'PfCVDD/Xt1dXeRSn4y087XJblkYiK3omYZ4oEHo1G6TmwfgdbgElyY06bXyv1wgQbtPGv9sON9+m2GRI3LvhCOCDRjxIj9P0xgtN'
    b'QDtE6wTIRQuJ0M/xd+CBLPwaO+t1t8BjWdER2prEaBIi4xui8pjhpngs0+BvXaxer7Pt3bml7dL1IWdLq0bZ8YJQVMqB6E4+9BUh'
    b'rxmjiNccFqly+YxJzTOHsjBKDB0jfBHB/VDRCZ1sHBLc8TIa4BrwwhgG7B31qSq/B5pRo0iLEmF1Aen7OXvD7BAHX6a0LXjPmbI7'
    b'VBL/gAuDPVIuglcQAa8vFH+EsWagF4HOGnVXs7hVkrECOJkLJmPGdkv3IsHEqxSgQJN69caiAphSdBLu1bu12MjfsLRG0P2ASIMu'
    b'5+pvE8wFFRswOM+akmjAY3iv9MKQU2Pt8rBnbESv49hWRZJJAuoGO3EyDTqMiwcJk5t1awsmDDANNLZq+85V8BJTa5kBxoU7aVFL'
    b'pBYc3PvxPCWLeKxYw4Y1r1FZg5AG+uiE335gBYXRPNk24qs8DUmmt3kNXjbH9qrq41kIIoCdyampWKN7KbScekYNtD69qaa2iBKU'
    b'T2BjSUwlrsjMk7DhXPZQD/0QYNb0iUzZUI61Sk3M6rn1TYHQuoj1LF+MCqzFemtwC1wqJrcu9vEe0A/LzpC0lb5BEJCeeGtUNvcF'
    b'hduA10ZbXdKKvf95Z9z85x+e55j7aQBN9bFrrPnNMZKeIajKZndo0LuH7kWhsUcd5N1ErsYXOptMzGCWbtMXq/8MJYZELGjWqspU'
    b'ZexuUO0xVAKX3dT9SjsyKm3jNOn1efDEi3odFqjpL3bkO5ZAA6ZXx0mqH3e3TDNOfqJMUrs946CnuhDLNkYlzafwxSNhsNUw6nMd'
    b'm9ivNW18BSQzQu1ppnrAODAxMuZ2KhGi7VZncDktkcMSTiWm0s+PKRWEP2yMhVeNGHUNC+3qXt0CpMmsn51R/zplfOuRxmJ5e4fI'
    b'nPaWp736pAqPD1Qfu9hn2HUTN8nWzDTuoinhBfeOD6JTK4kz/dU4FlQIfx60Elkm+7bxkdzMF/KD3u5mZfRodnN47OY+pRO8sfdW'
    b'1hO+c4oV3rEbUnHPhUpmpp/+/0iwjhjT55y5Njzpe6gpvNf5OeAudWRVpaH3rvY8RT7PsPl/tITR6E8d/VmM+9VHenxavL0rzfmY'
    b'ZMdnzWnKGcq5fbS9tXUtxtSTOsYcJo1uq9IPNWD+h0NoPF2RNXZ3biNRok2xhQw2NRQzHTn20KsgqWCquLEl7Ek/4jmggk/6HHXY'
    b'dKZVBUjgcrr9bCT8jmBlaPvsPMU6kzOKyNwKQeuPT41nVO5yUS0P9dJbE3YOFVdHdvrUUp3Jh/cfqlgNNXf4DQa7YevRop91o8IO'
    b'ggbSVCEHBWxTzX2/nnkAmhuX0mawz2BCFluxOfIV3/MHhJGs4585ko19tYnbVz+0wk7YJ4ksQ+jZzRxD3l75JknEeNS4HhFg+WYd'
    b'6L5Ridv2WGAremnJd/4bsqeMPPZnLOkvI8egSdvF5oEZn4hNY7HxST4fnag1qShHjUmC7iw1+JauG7zxh7gFf+SjPIyaf+mie/S2'
    b'9Os8Xd3ffPSiVtHOkptDznT3DW3nEyP9RP3x+152herE97HwN6UxOKC+7Pl0y/r9E9/pHzC9QPs7uUL8SNHG7a2zZPM5TZONDuOh'
    b'gHG6ZTx90M42HMrMFk+mMSymxF54U844mZwDKzLmAtqPpZR1AT9P/4GVdc501bcVE8I53pi+K/P85A5B3GyPn+IRm/+e78bsVkvJ'
    b'9o4feDx6uLwKI2O6k7LBkUu/8acOamllDOVcv4nQtJdeXX95tKlhj3nZltd4IXfFob1L/KDC+DWiETMmblf5QN6xjwhGxm8Qkmh8'
    b'KryR9d2zfSz7xaic7cOf/wFQSwMEFAAAAAgAAAAhXIM6PYxRDAAAayIAAA8AAABwcmVzZW50YXRpb24uanOdWltvG8cVfi/Q/zDa'
    b'AMJuRK6lBm1sMSvBCSw0aN0EdoCiFfQw4g7JrZa77M6sJEYU4LZKYdgO4AZ26gRS4DRumxZ9cGM3UIH8mjyKq//Qc+ayO8uLZPQh'
    b'Fjlz5sy5n+8M47oeCdbIwQ9/QIiTc0a4yKK2cFq40E4TLkiYtgP4L++zRPjmw42Y4Z8G2c6FSJOKoMvM3tvDd0PX6eRxzNsZY0lT'
    b'pN1uzByvgYxFlsZ8/jGgCCMRgQCOJ2WJOsRdUJeR0YgsGBYeyZjIs8QSmOYi7VMRtQP4t927ycKIuo7bj5LmXhSK3uq15eXBvkdo'
    b'EhK52mNRtydWf2wtp1kEslCUYDWGFd6mA+ZpWbRdIj6I6XADFKxfpDea/TRkq5X+5nTMBOnQON6m7Z0APnDWILzdY2Ees9AsREnI'
    b'9oPlBhlkbDdKc/4+7bLAccB2eZaBaMHmVoP0abYDZza3LLESuDXgLGZtkWbBWmnh3+YsG97W664hsBUawBVZ5RIQmgqmveI6YbQL'
    b'CigiPwoDpxOJpvzmtNRiLwpDlgQiy5le4UxcFxBQ4DfmOuAu5jScbpbmA2A1i4RmEW3GdJvFQHj+2aPxP16S8f2vi+Oj8ZfHZPzi'
    b'5dnp85oT0DxzRVbhAgGXsH1xOZWIRMzmkvEBTfTVeKkvhgMWIGP1ybBpqU1YfwciFB3lfP/Hh05LUdaXP9HUF9igOHlZPD0iyhRw'
    b'vWRzAf34/rPi5EFFL3WaeSDaRWcM0jgSzOglPUIHA5aELkqmTCLN57Xm5uqAZZ0069OkzWRAOJ6/zWCFuZKh7a4e5RtlQgSuF6y9'
    b'nUJU0MQtuVcJoy/BdC9399j2TiQ2ZtJU+ejLfGQcr8bLO3nSxlQmFP7ssvdpwqDuyaJHdP0gcxLFeW0vzXbA+W1G1oiPGoGSCVtN'
    b'UuFuqpDfMql9WLssY2D3m5CivLpMZawP1rlB2z2XxcEai/2M9dNdZrkopII2eRyFrJn2I+F4Xque6/WbUKrbTHAXJSvvUiYHbwU8'
    b'WMOdyRrgYQVJhrh9Pcvo0O9kad+dprwex0CsVDRsQbXAlVHX8H0fiw4Hb7oHakl+X5X/+p0oFixztaO9Q8OH70XgJHVdFJZSwwUU'
    b'+tB0VK2a/dJlmyCE64z/+fX441Ny/uBh8fQxOT95OP7bkdPo4tZrWILjZidO98CEDYt8/OKIFEf/Ht/7qyb1eRsitsmZtChQb7Um'
    b'5MmgvLeFlqWS1hgkSga54IFipr44XmuOzMWnfxp/e5cUT+4Wp18aCTBl4C70NtoUXYNyYRRkTV01YXUgowbZQORMBGvvDSCxqsyS'
    b'Q4ovPho/BS2VSA0W26od1nWkCY2HPOIzlMT+q2yKpE1oShD4bcz1FMqFZ5NO6vr0+PyTu2jws2/uFN9CGf/v0dl/HhqtZao2t1Oa'
    b'haWPivvH539+QtRJKGaPi5PT0koynIw99OIgS8McnLOdpXscOpKto6Wl8RWKbDxFmx1otlHSJSETNIr5Ju5u1XyHyis1tWZWuuD6'
    b'dLpIxsZIUDg2ZUZHOqmBe8NyIu7BRzhyG3elj+ZFzrzwBdbYh3hpw/PHx2cvjorP7pCz58fF0VOLMI6gpkhK22nK8l99V3z+CDrt'
    b'neLuEzxcPHlWPP/aOtyhqCN3LgijOEouydmz53eKP/yOFL//lwyIk+/AwWcvvkOPF5++NLfFSZML2VCMTh99XNx7dn7vlNSS3qJP'
    b'cwFhXgWSiiBIMiDDCwA/jL88sQ5Akw95GUew0Is46DcEUEjDGes1vUPWoXksVo1uZudwZomOEsATst410Ni8KtQa0uGi5qDw300q'
    b'epAg++5yQ32MElfuoHbcj1nSFb3mymRp7qV7gEz2CLQEFwk35ZktXaUbBMBnbd/vxBQa1UD2a2wVXaZpDWM4UetZB1HHXcB7fOjo'
    b'LsbrAcRxHWZM9rCG45gu5g9yjoy81uFhXXbZPgJbaLkCdYw4S0r3pRUPvl6B75YRjNk6rkI8Vg1cCALJwyNTW2pDn5VQDEAE3UYc'
    b'rhwQBMsKck2t1xxgONgwWAL5cgN6XDumnP8cosinIaAmZRk8ElbooRYyALBv4QTiTnR06BIWmt1OwyFCsrfTXJaxd2KcXG4BjVs3'
    b'bSdNhY3vJ1oHVDPax1Kl6KCwvwpTNTpVgYqy+WqxoRiBgACM+025I9JBoxQAEFwaQ63oahCnF34qT6/tgaUhvqIkYZlaIuvk1c6S'
    b'VbJsxNSp6U6za77hQRSVkq80lNizkBwMxr9Oodbv0jiv8FXdBVwMIbg+BLJAkq0F/rVr10BmxwF5bkNaJF3NYMYN4OvbEtBWzp6Y'
    b'Ceu+xKGzBqZdyGu2P4ijdiQC3B6NzJBZO8kSFcflkGyw8mhkjrdK9ayYVcM7DHHdN6BhQjZrRsbOavyZNWlAXnEOQd7QNjDXTFQt'
    b'3brlOD0DypPFRbJwwZBQ254zJdTug4EeLR8YccBTrrEYes1Mn3//ovj2GTl/DHPYMXrSkhPJNlZWcDQt/vLR+KsHuA8956j45qU+'
    b'rte9yQ2nKljacvWKpaXzyPSu2SsDvJoyZgzi1XNBayJqJ/O/HG38Wmlat4JAzSmzahcpc2Sl7lZkGNhjV6X4gg6h0WhBzi3WQ075'
    b'lKMB6XsI2GaMMK+A3xSjHTYM9KSxNGPCmYa16xLXrjvV0ir0ryXXlmi9RG6GaDRyHEtD+/EGnApC2GOOLuao9Luyq2gBobtMIHEZ'
    b'3fbNuGAzh+pDM8F/GYmeO3HWqyDYOrl0zJtlUIA8Pi5JIWX7N5a0sKuxAAhvC2bdvkrKRknqz1pgl3JD9VfLKmvBMghuLQCjyx2o'
    b'gkDDbgCF7bTPmmp0gNAAhivYJGy4Jh1Wtdy3/KtX35zyFnb9oD5tV5J3XAsUrK14E5hPQr76jfgUSAdQf6AgG9sAzHLluhCsPxAA'
    b'QPSnt66aT0tL02GEUgeV+LZUck+1I28b8O5OuWnuLpug/+ZPFNKEkRnk0PuvSw6vrywvL3tX5L8lB5P1mrJ2r157KwCutYsre+uu'
    b'rJr3r7za1w9SgL3Ls5ql6YxVr5Rw1PRL76BqnbIGZgxihYvrSdSXL7obiHTcsuUCCp1xh2ADN2SxoLVLdDnVTq6XrEsw+5Lk1qhz'
    b'kODdav6VthKOAlK8sQvUWH0ZIBfXaUOz2nEa+HQmRZQMJES9nNYMCleukA96DCOnk3NUFsySRfvQEvHjDiMChh2ZZERARwTMkObd'
    b'HhEpQUtGGSMUMgGf6CXk9TXPnzE2gKOMyKeU8pFfLiEIANlYRn6TQ7hC2IREehLVJrSDO31GeY4QgdAujRLJFscQyO3JxyAy+Vxz'
    b'sfYHyjUrrcMGBoT9IrkDQm/IkfYdmoUBQx5woI4UzIYPVRZQMXTElENATQzEZd0nLh7xdED8SPm0ZakzUaHnC1+XzhL+1Rn1aAJb'
    b'8zlpgDFXBMqHSVsasaqSGiZBZtR/yGhVmdnSqXFYB596AvF1SlYQbTTCZQXcbk1u1hHsfmSNP/htgouNAW/UtjUfkQ2r+gn6zIeV'
    b'U/ymMKVH6B6NlFR+G6xRcqtqIQPTyOox64m6/sjmShOVTPFLydV+E5IsS+PLKlc+xlj3zVWsdi3kLsBYUhERmIrTpMsx5TF7NeZt'
    b'kUhwku4lCKd0Sy5pEszPmOgSXjE3AFb+uOKMTx/ga8/nz4und4gNiIuTO1KI8ZOH43uPyA3ermD1+eMnxdFp8fkj36m01K0EshPs'
    b'aAWitMVhfYQydVX9Ka0yHfOgF0ifwHSj6wB6RGY+AkjAZTfkD4HO4mKZAxekwOHlF+rfRBuz6o6CX7XKU0FLtWmiaN2/EAovLtaH'
    b'OSzNUGF5Nc55VkDMnhDmoUNzR/k+lEI0ZMp08iMAX0Xqya8SV2tbHU7goUl/WWXqAhtWcWuKneFj/Wg1fUwl9EWH8V4dz9PHoaFF'
    b'H9bI55LCoN6bzb2awudXbksZq3y8Cn3V5crfsOb/4l6S6EaGD4S3pI7vbUPu78IV9S5waUjhkPJ/P/YsreDxX+T9bbh43kvLaLTi'
    b'rSG6nM50P1VSu6VelVo3c/XLfqlYBmAmC7mtnV7yOQwO+kuwpv7qXIS4luP24uKCGrtLE9TIIPlq32FugpOz/r+IV9KiccDzbQHn'
    b'VjE3Gu1eFIfoAPWVmrcXPvF9Q44+q5uOehtwGg6mobN1eEmUxykNZ+ZTB5SFsoPP50Mf8jpxK6KaGoeeq36G/R9QSwMEFAAAAAgA'
    b'AAAhXADiUZzbIAAAAFcAAA0AAABwcm9kdWN0aW9uLmpzjXxtkxxFcvD3i7j/UDRx3hlN72y/zZt2ZxWA4U5x6CAQ8YTtjQmip7tm'
    b'p08900N3z2oHrAj5EITOQHCc0SHukWQR5nxg82ENAuQw/mL/k/u4M/sfnJlV3V3dMyu4ODTdVZVZWVn5XtW7c4GtfvPl6tt79HP/'
    b'0dk/PGKrd++tPj5p4u/Zx3fZ6uG9s9/fXt2/y84+vAdtbHX73urWveWf38MRy9/cXf7rl6u7n60+/h1b/vnB6tsTtrr18Oyt+2d3'
    b'7i3f/azJLuz89Ce1Wp3199mbP/0JY9o84SxJ48BLtd2f/gSbvGiapGw2dhOesD470E4f3z67e4ct3/33swd3NZ1pq2+/WD28hU/L'
    b't357evIP1Pbd50A4PX3y+PTRzdOvbsIitMFugdKfx24aRFNE2jIMnbVb2T8t/KfbMtThyYxz/6UZQhAdps4sGKkzszQsdKeSztUf'
    b'PgTeEFnf3l7+829Lk4+4m85j/ku+EIOfdeOYh6+9yiczHlPXayaCXnGPX7s8/TX3cN7XXo55kkDfes9VpA6bn1t4IX/t1WDCN833'
    b'ojvkoZhxeXKy/GfY0LufLz8g5q2+ubd872a+5XfuLB/+aUP7O+9n41WhOD25VZpvEvk8/JU7IV68yfz0ItNOvzpZPbyDQvHlI0AQ'
    b'j6Bt+eDe8v3Pzj74cvnw9uofPzv7x8fQMwln0HXlxZc1dqO0A2GQFjhjd+pHE8Tx7ucodg9ugRwCdLJIUj6BrfVwzq9vnb3zDbam'
    b'uNujgPvQunr8zdknH5WxB5NZgXvC3SmMO/vgt6ffPTw9+T0Sxf2AGleffbi684loTGPO11cWBlPuxjgUhP3unbM/vnf63U0xG863'
    b's8NedmM3DHnIZnEkt5Bd43yWMH7E4wWbT4OUwfpYOuYwiXvEAechcDX08RdGY0cC9DI/dq9j2wwlr4n4R/OpwIhdV1xvDOSAjpGC'
    b'5fok5oXF1o71hf4GqeBB22kcNxYXmm1Dt3rO9vGFpuV0sMExtt+40OyZYotzJFEwTZFhXhTFfoIoxFNz4s5qM3yX89SazeasTs3T'
    b'/v60mUYvBMfcr5n1evPXgKWm6Vr+yLR6aZqR64ltEY2MDcEWXDzQnjYNy7ZtAH3aGJoti57MLrQ5+GT3Wkbb0QZ6BnYURCFPEdBu'
    b'2abTxUGWaXK7TcMNq22P8KlndM1hTwEEeeIhwZmO3erQNJ7Vs4eEoW07Dk3Y4T3H9RS4lLsEZlkwggabjjUU08G0PcciMGfoea4C'
    b'5rvxNVpeG5Zi0mDDdC2i17SyNsdsOe0SlcHhVMznGB234xJxttNrCb6MWt22QfP1uM0BUMDdkKzOhWYWhYua2EadjYIwJN2JrnGd'
    b'XQ/8dNw368VOxBysypRt7SHUIUGjSPS1rYZ4kpjqjS2NkGEP/uK7QIst4qlo2xYzQQ89QMfO/pYk9EaF3utBzDN6vSiMYl2SqfNj'
    b'0Jy+pp1HL6rpjyB4Gk25SixN8iRa2VaDpm5snU/1MDoWiqdf1319rIO94nHghgqtQvgP0mimJ4HPdT71de4f8gGoAqnEQQY00Nnf'
    b'9I8b1/W/7S8avv53/Tca493KkmlbDw5wzr8b6Ad/k//+Lf0e0+9Ax9lwknojg2cZaHmo+H1DongDQAWRm2GzaauwxAKAzdZWP4dd'
    b'6XzIgV84DHkWn8+vmQs6nvJNPIrBTPZrbqqDPs+SvmWQ0Xsmjt1FcxRHk9qbIZ8epuOL1H9Dr72mB/X+/pvFasQUbj+4cMVNx82X'
    b'L1+wdmjwbjFG8vsA5lk0YjHQi5KaW9ffyN4TMHNufZBD3ajnj+AcXkXTDsxkIEWw4oQNeXqdc2Hz0+sRdIbjaE7LlCY4GlGntLbc'
    b'Z14Qe/PQjVkivEuzzCW3j8yoHdf1oXiCeQoaxBgvjpKkPwMGSElMjvVkMeiXTPquXC46igvJcSNZ7N6o4AmjvtsMpj4/fmlUc5sx'
    b'9+cer9Vm+uvAXJqkNqvviYfX65dmF1+vV0kZBz8Cxf45KFQFGOpSPg6MQf5oD+oNIafuQRgN9KH8dxwMdBf/LYaaZahi18kKkZzD'
    b'HjdbLdrrZhfGH5DQVlpVNHqzK+d381arNM+5NiRMpRFJxq4PxunpoeG1fEtbtyLese4peyd8fpVFW3soNiFn3jEZumM0Zt6Cnhf4'
    b'HPc1s9kuLDlN+0Tr7EGYE80zMtNjPV3oaZCGXNpqNwSv1deS1I3Tc8kGZS4TrjNgal/A9vsavGiX0uOGczE93nbWV3XIvNAFWdbC'
    b'6bY7nUYpxf3a/t4MlJH5fe2KWCwT62Qv5q+1dNHogC9gvwCbPvXLXit3BNHM9YIU+NRsd0teY2f/R3DUarYKjmY4ATIF9WcElhIY'
    b'QaUEhV2wEm8cxdhIjID2fehH3ja29nZwyP7ezmF1ZzIrGYPTO9jaS45U5kxEsKhBqMSvPxvB5AYzWLdnMbtnALEQP/W1YHKoMRds'
    b'6naI2URfW/7Tf0DWJROE1a3/gJAXUoRmnjHce7h89/9DCgiJIeSHd1d/vrn80/ds9S/frx68fXbn7unXD9nyw98xmdeJtCIbTtgg'
    b'W8wzzVts9V+fL796iGP+8Gj5KfQoCR6DTOX0MWSZ926t/vMupZ1fP1q+9fby3duYb8KW+3yU7O8Bu8EtsMCnZY/dMNKQ1dtt42fE'
    b'6O0OPkjPbln4MubB4TiFNwfeAAP/uTtPEkgJng3nYGZT/6/5UUCC1dds3L8dMcn+nkgHfh67fsCnaTZpDGrBtw+hFbAl4HcZ/rNN'
    b'AgCa7PZ6ELIhHuqLRqOEw+xgRLTywI7t9vhobaBZGdYecZ8Pia4yPft7+OCGVfpGIQRC24dhdH0jfWYHAlBPTlIoQMf6QUqMDoSz'
    b'wyqkQaSVSYEG2q6tPMbd2uNhGMwSoVBOqyu0yYKQmMXYYqGYQgukA5lSzeOw9nRpQXU0WJn3BYd7FdQBUNIAdhgHPqVeIp5mtE8M'
    b'MxNysUGWcuuoN5MZpl442g8Sb+zGh1i+IClIpMsdRXENLDmI17Zt7B7v9Ttd+Gn0rW5dqGFzNk/GtdyBbIObMCg0MulpQLmJ0wZm'
    b'6812S98qmA35w1bu6LJ5Fn3AsLvY65v4A/M4m+YBWsCS4jydrkVPP3YeYUCIK33AYxq6aXV1dHT0mz07HR2SHXq2DbN4th3dNDv0'
    b'3DJ6xbON4w16bned/LljA6zREs9tWz5ne1ddF1Gl5zteqFhd09vqiiyTpAPUs5APtAJ1WGgubOwHcZrNTl1XRz3t+6POCLJIS98q'
    b'zKqQpO0EgrhZecdYTdpjjOAOCAlGJuLBzh5a2UMne+gNBuAsN/t2EZcprPkxbt0u3PrTPc/HYlLu6SC7pjy7kvCYTTRPW/XdG7ki'
    b'vTqOOWexGyQQgk6i+TSlyoQLMWxWzMASBnTOAu7xrQR8tMeDIxwFizniiyhurm0t5koOcNTUrW5P77VBCHQNk2QNwlfosw0DtAa6'
    b'zR78a9jV/lbWb1mm3nP0Xtarqo7g5THtQ6tl6+2OBSwuehbUY/b0Vm9Qr1KHUQlM2ta7ut3WNaoXFOirS+mhyugOLAkIa3X1dYjC'
    b'ZrQMG2xGu9tGk2Fam02Gaestk0xGu4tPqMots2t1hyii9iZCJKzTA6619ZZNateVzwjf6Q5HXg/hLSniYjTOYOFoWIV4xtE9l7f9'
    b'kRhdLwzrSzOOgXecgh2dAMsTaUKTmax5vT7ncxQYaI6hz52CnLBg4oIZnXAXS50TdEn+PFbKX5slpG33BCN05Gjb0TUsv0gRwM62'
    b'dW4niBTwATbFdPS2sWFD1jnXtlvILdPoIjPgpd2iF+RG1+fuqANGoOnUFdelRlqJ504xXpP5MZEAFtDoEba2wKa8iB0So+QOOV3f'
    b'4lR4anPf5m2NEoktivmUPXg14GwI/g0VbIolvxFW3kgfJ9GRrBxCngl7E9H25G7NwwqJz8/RSPAVyG9kXAfUpYeUZWyTaknyhA6h'
    b'DWvQW7omKnBKf8fc2L+umEL9rBZAlNWPKgM2UOGA0i50x0auF4RUutE6qP0b9pcgHHBfTq8L/+mwOFxZiXQHvVlbt0mR2x2923oS'
    b'xsrOh5Daw9YLHnRgR3u6TTarbeqdboWHLbASju6g7dJbBkpCQUkmWVIiaWxbdzroZuG5Y5SeIeiSL1a7/AKjUJ48xzU5Rx1WpFbw'
    b'D8yuA44bCMCt3miuStsEStYpWc83qN1p67016wk5LNKBaV3Fa6mCvCZ8JG9yA1p616nwDSz9j+Ybygw5DmQJvHSc8osjLKpnuK0R'
    b'WcTWeVrtuUcQX6Be57gt3QLTYxA2MPpAiiOfWyg38hllSNgO3nH9EdhtZ4Mq58c9oLkpBA+owy7z5ql73V2gksc8hFVBTutCuhIG'
    b'kHyzxIv5dRo55lgKY29AYppsVmnLRmEEZbHQXAIXWmU/Cx0mCUxP/v98v2W3wG11Oui12pudFmxMpy2cVk95snrChDq9lushs43W'
    b'uX6atNlubfLHtkV7aulgme0f1ndQQwv+QwEnJ5ALk1AA7LN6VtZv5O5D9EIPmhjRm/uWcsCM+3HcPxjsUtSHTJr2jd0phOkO/DQa'
    b'eTjn9qc70HbBymuMprFL0ILeg26vMb0AjhbINRvdZqtUYuzYRZOsMuYB2vkmCWUkl1qaC316ZzjiJm5Bu1UVxupOdMGkIL/BkFtg'
    b'1i0H/usYGyz1sX7csHM+oyWu2vxzqYw5LEjRLQvdIphM0iejK58pdrH4CINwe4MOveB6HAuk42g247Eu1IVQs6MgCYYQJqdjCLIP'
    b'x+QMI4xg4mDSVPcSIlsIgA8OMBnBVZOZNWFRpZeOmb0YrexloDPwwdcQFpQNQsAeCr5pl59b2bOVPW9IeFDOJZIuhcT4f7OQXBFZ'
    b'EKlYThQPYNVw/vxXRG+W49jilKjnehZEfYV9U7HYGRZDQhs5NsRi+pbn0NFUt9UbuTyjgWDEyVzPpsOzoedxES061ZmAWeAOkVnE'
    b'APAYpReQL/kCw+QLJa5my8PEFeNemBvWYq4ZpQD0Ldgzu7sBaJtUtuM+RH2NWvCzVv1CR1/0badBqkOlgFqwA83d3aq7omgfAoTg'
    b'Z3a/3zcu4cmf1xn62kWYHpLXbgeluciKXoijabpNFX1vjMWE1L3GE8ZlqT4F8WIwQkRffnQdCIu5O3lCRiR5ZQMR4EWklwcrCrYO'
    b'Y3MHtAGyenpuoWbYImbHZwgh6dnBgMMRY2wMjbvyuUWpiYwJLNOGsIBODbtue9hFvq7HHRBdQajUJUwQCNtgdLMZuuK5ZcBGAiFC'
    b'P7uu53qVbEHsB/Gizw4ODN2g6kRb3wZLjhvegxZBIJhY7EK3iXWLH7IbiFPbh6Y0dqcJSMOkr9Ejhr21bWDCttVz6rllwfG44A7v'
    b'ohEBR6w2c3NEtgVpF9blvDglK32bwHJMFhwMdDtoCbRSZRS56zq9jt9W9C4DtiFisDAegS1xKFuU919Ij3o9b2RsgGo7PRGbw3Rd'
    b'PMsHKLU+Ko6B/a7vbwDG/LSNeSCELRjjQhAgiq8Ma67vfCqAPcPvbjTa2t5OcnS4n5/hZ8cvNEIc8Mu+G8p1EVF4hq0v3VmgCxM4'
    b'CvWX6gk689JjGDad48G0C9HQkTjrCxOuYyazwMwlb0iDCYQ8YvhuhojuEkHjtgkDIsxN+8wAZCGP6TYDPE9BStzwOZxRNARJMufK'
    b'e8y96IjHoL75XCN3HqbZazFZFIkLNwdg+w/QAXjzOImQKBByZgwErtjPFzUOEgjuFjgAOiEDC8T1B3wj0p/HM0FJxcQNpmLFRj5l'
    b'zCGtBjfgv+LSQSgsM/HG3J+HahM4NkymnwndeKJySGzIIcelJDwEG4XE7gv2NwFzvLgqm2tZf12BnM3pVknWpbMjN5xzccUL0RZA'
    b'TTyjeA4sHyeu0rjd/JZMfoSUgADNivsrE7kJfuTNsTjQBJzPh1QneHZx2a9pszjy5wS6jZXuXBCDEas9JaD//u/lcnw3BYamTbC3'
    b'/qIuZXVXmag8AqYF0zHnWmlIAHl1/ItXr7wI3Vt7fnCkGB+sJuOpQ6kxSd1DrjFEvU072tcCP+Sbx21D3C5R7O8lM3dayjdm4iRL'
    b'PXth//Mde+XnNnvlF6CJMH5/b2ztn57cXL2VndGw5f3vV/cf7+1Ax94OIS5PTELnwh4lm2hK50l2FiTf9vcCQBRI+mhd+dB9YXIy'
    b'WsR0CWhXqMZ2IJbb0yjNuCKbqrPsEFyGhP7dYvkpbGZEGmu7QIxMyqdWkhWnX3+zeoi3CT8//fqWhujkXUO6rFSbuhNQ7YDEd6u6'
    b'PD7DGmqAJ2+SAVsNBEC/QKvdqucWD9sq9FapBP1JYcG40OE8TfHaw2IGyxcvmjJyBr7IjRcFsySo3ABa5jjwfT7tC3nd/8sfvpU0'
    b'MRCF5Qef0E3OBx/u7Qjs50yZ4QdDiyccLoTH/v7q05PVf95lq+8+x9M73NoMB7FW5TvdStxfnpys3nmf7QnNLxiIvcAy9WYlcZ22'
    b'nhgeUaswDchr7BEHneLpfz/e2xFjcl5vbRGvxVx42oU0/cDyIP7n6gIf3YZlnX3yUbGyzRK3teeKsC5fMThQMIASM7x40YTLw+Cq'
    b'JsFm8DDT7rG9f/b2++IGJFv+2+fL9x+z1d3bq8efgpbaVcXir2/UqjJ+WBQ4pNIi4X3/Lzc/+kFJLCq0a4ouNDAzJ+rRa5lGaYX3'
    b'cwql6uIZAvirbFgx034pQoHxNLCycvcw5mTq90srf6JSgYnmcW5AiYrVW/dXvznBw+icrmE+B4UE+wbsvcLXDFJc5c23Zg1YBBEl'
    b'6E17Q9djYfGjSKuskHry1Qk7mTNrArKFJ8o5M0vddD92zUiShG7ik7wZVJIY10+EMIqIb/n1LQbrBAN5evJ7IYgV7o5dcH5osrYa'
    b'pSvGivXEO1RbKg8VI1llX67oZFRJVIcVBuHV2MLsZnw6Kkf8kORXLjGYVptZtrbJNhbXQExmGWPTclRbi5dNKY7YyQZmcoKzZJTg'
    b'4TWGvZLP63YfLZKQ8ycIqwz9FKOw+ube6XffMymwoBjLT+8XFiHrbp+e3HuSKZB4C1sgGzJyZTiD0Zl2UPEpA63edH3/+SPQuhcB'
    b'jEOwU9O8MPCuaToTd/ezuPsShPnzBC8bX6S2Wp4glFGDO3ky2gB1Frr4Zniy10/GQEMy6BTC6crVosQ9ouD9V/PJEODCCNKfq8AT'
    b'CBQworyc8klNiw/tJu59Uzgy5VIZBpMlvxVMvXDu86RGiOv1tSic2rO7OJBspd4YAuKdC2z56b3Vf33JMIAUt16WH9xiZ3dvrR58'
    b'yVa3Hq/evovfVwgfSvdfIHD54xdndx6i/WKrB7fllxTlGz5y92DiMuuI6IF6wxqHNUnxYPDVlK4Dloivjt3AdDADhzwXhwqrp3iR'
    b'Ked0acYyQ5/azFGEr1eCc7bGXxyVd9KGs9KmJudsqp6tWUyzW96c1cObqwd/Wr3zHjx9CKoGKTBdRbpzb/m7e+zsk7unX/23wnvG'
    b'5jPgNH81mCDK/OZe9pAnLes8pOpjABZ8UeUm8SaHFLarnmnaboH8OoTt0fUNqGew/jGeOukCKk+/y3lWGs3wu5G4yLVwYpFCP9UX'
    b'KWIdrAp3YxyHtQLqzLWsmmxXZyCdLLArE2ZlhHL+vquk6rtFqr6rpOq71VR9t5Kq51WISr6+W8nXN+bD5dR8t5Sa71YT+d0N6ThW'
    b'RsCW1c7hOBfp73EqhE9lu8hU61n2uzGHfQqhmvF8WrzMghl5q4q6SJtAgoXLeQqrKAAEPwRP26sgw/YMVdGZtWRIRSWm0Lu8HPNs'
    b'BEGjO6VVNUWrugJJh3Lds1olKe7/CgKbgZ80R1H8PKR4tVrg6yIjI7CDzLDIoTPY5YNgUB+IetSbMBrswTwdX6wMpEYceUMx7Hgd'
    b'bBzhiRkuZw4S5/MRZi3isI2EBeQPhQT0IFzgguhbHMo36NqLL77rwTvKPhtG6bh6+RqhcbWCfFNZLfXzY3cyC0XNR4xtjkC1a7P+'
    b'/kwQXddZpeOprGfQFPeaanIPipVlswHabIYmTAjGrpYjI0hEl4/IrfCsrrq/vCqlfMhGMd81vsCdkbbolZ/br119/ldXX3qlKQcK'
    b'ki/jXe7aCEeOmgQCMga/yhQQ6ipui7g6wM+w8g/LDrJ9FH2KOIuW81DJKBqR0YdbEN9iNvsVfqsIcYvWqGWfguUzZCDqHLLtXIop'
    b'Gh+I7xM/oqLLyRerd++LGYpP2WgOMTbDTm/1hoTT1riuKsJxpgkw99bBphh5sKU/YTcOAMXgUpO+N4PpNa10cZ7MdR6zcBR9skBS'
    b'0f/qrzKLXbijjXYOFOoqlmCqX6FRXSYLUZp5ZSybkt7yClzmC8TvHsT0l5iomwFPpQ+nvnPAc9+SjZWkbxxNTqQYK3wFMCizbKq3'
    b'qF6NFPEIH6HZADZhfFLbPIscmgVd5VgLI6co5WsRHA4bVD6RA0FKBCsJ5V4lOrqUfYMqE1csEWqihKL978fIv8I/wqaWXCooJnE6'
    b'q/p8cmv5L+8hiKYpJh0pLdVz0WlIqupsrTfvKw5mf8n5TNwQFGU8cLPZnUEPArlrzE2Ljx6RdB2/lZyysRuO8PpDdmrrSh7nh3/Z'
    b'HUt3GkzEB7/RSI4Bxj6TtSa1N5P5kD7oxLQQfELhnnCFOThJ0tD1rhFrcZ20ceycAaK7FOdiEQpoeO7q1VfxHCogohCRNge7CPYR'
    b'b1/CPhQUB7AAd+qtQSk0yuAgE3MVnAgCBURqcBYwXxilaCWaFf0V/8vV/cegJHBfq3JBQSgj5Btq5bx0mvBMGKrmM+UzzPByW4cN'
    b'WSU2XzQ2NinPRWOaGwckKUChhRAtBnkriatglDKwLtCAQj6TgiYOwazXNKoTZOBgxHEIKJ3gCo2HaA9U5jyQtdA/+zwcK6QQgClM'
    b'JVL2+0LL7n+PhdmHd1Z/volUl6LSQgvlMR4MEJaJIB9hSe70my/xW2yZgIukXEN8WK774yP8UB6ZIRFkQWrZc1GtD1wXEVum30vX'
    b'U8qiUJAHhmHpUKSgZOv8AvXbn2YFapUHW7iQgj9PgC8K3OLTEPx8RJS6EcePAixVxjcXRfLKQ1YszmRuz8CtlDlKv4j/NxY+FOCn'
    b'1B3e6D1lBpFnTYUzVZMCCBwqMX95U4myQZHt0ntxflsaK9IrZbBoqPi5hL++Xl3grxdiAC8Voy/TKZDIp7VGXmrAtua0DibIv4rf'
    b'gdVsXTO0+rqYEkL8wKmESh5OX/5rdGkCWeCrCp9HF7I4X8/9ryzQq+gyekZuECJ2/CWNmYGREURRNX8j40SJfaDp5+N74ZnLLxK+'
    b'l5+5elXg+8vNjyruXFbFSUAE/KVm3lYONrib0J+wKEBADOWclBHApEr49/8uX7380q+asjqfHOQMGzQlqk2MU84DCuZNqEqiznyJ'
    b'lfdUzI/aIDMvhRd1WroU/s3clESW2InxMWgPWpTLfi2nnpBpm6W5IH5AlcWCWvpbHQcqsYNGTbIBtkpGSQVb6jJQEnInzytWn31I'
    b'+1m+YHGOYmXHF1VK8g65pPJ6Nsb9VVco5OFIkZjYvU7hfSlBKZKEUq0ds4QjiEGo0IEiJHYM4uAXAsgNeO2oDmTKbTzK/36DVa/D'
    b'84tYZ+Ny77Vr0fYvX1mXbMVszDmEMkCoLKeIMz9cTJzTXAdxhHi0FJII+GiYYGnYp+sJAlWWuFZorkKGkNb3Gd3vmgRT/E4mw1XH'
    b'WxeH47zXPS715njwdoW8Rq9Uksqz5H8UI6eOjkKOdPbr8oZJw73OaDD1G2bJLtKAdhbVxmxSLMRYjVp7O59UfMre+HX9glV8EZsN'
    b'XxDzYcH7xJRLzDK2a0fb+GncBbOzU8M+eoNNNM01cG/i0x/9yEgEZRA27QrQplKOHlaBlisA8MZxQwPdWih/CKRRg3b8mveKhgjH'
    b'TVMrKUHpK3m0TIUkl05iBlv1Sijna7rYlOLvi5wTnQH/qTBTdmpSTAflmySZ8ApG454RdMXjaSKmOLtzd/nFI6acqlEedvr192zT'
    b'UerpVyfQBT3yzyotf/dF9gXrrpyGgl4s8WK9t4aHPHwySxcYosooIJOS6ngRt5ZA1IExB+Pq8efGQehDJIuKsKanFaODgOqNHC/G'
    b'q+byUg7wPzhSixgwuBSyi5NHsqoaa4DDzH0lfrSZuV86MEcPXEZUdUZxc5M72uCJzndCEnMWaJTjC/A16/bsCWunE068Rw7GDIx4'
    b'+oShQ7puLgg9Hx8EqgoP1kMsNbLaEFSBf8OCrFBadHAb0voCvSS6GsU1z3FddcUPoltUjmNgVVVCZSlCawg3XN4YdMSlaTT2l3d+'
    b'zyTyDEZu7KBCNu2fO8N9rQGHdLkMXVRIc0uKw3I7sLlyVSxOBiN5GC5xCDpkZx5DlN5B6uTasmZaIa0J/2rUu98Q28EkfIbPmwnx'
    b'xlGU8JcFgmoZLcXvjsVRBiaD4L2VM5CfMYdqCzZMaMJERsniHcbRfJaXogWigbRpACAxgxfYFo8lYATKYQlT+e9DJVRDliMOxHGJ'
    b'HNdoAGHYLOcqA0IUAFDrVcs8bBWYMWytRMOJONMpQF+OOe59TT3R0HGC/NQKE6FGIzvCECdLDSVkRZRiy5SzJDoUApPvX8xJyU4Z'
    b'ZAO90Ex4NTQILyqYdDa9SPMqUeBFcbRwQ/Ex6tzV8ylBhBycGej5NBkHozyIVFCVvRX4/XY9h5pF5QMmkqK6IkPAHVH3UAqDkmNV'
    b'OcUTH/oTdOVDxKdyyVRri/t9kR6JwuMl1gVBs9W6W3ZER3HE5oO97NsWWRw2NlJVqcVWdLjEWazHlDjdV5LDPHY09UqFdYdZIjtQ'
    b'GjeSMp+OIM5LxtyvVMQlMXkAaqi3fbeBqBivrmMRsDmNrteATRfK13o3T1c6jla3JK/cZ0hqa6QVt7ufcIaZQSfBZI436v0ryRNO'
    b'eKsXkTdXyeUfaORAIgbSBWbg8/qaWela9BqjIKYgTJVTaogaslPsyq2FtXPsXIqzQhYet8ozEHhcO5p/szicr8RiSu0RBEteNBU6'
    b'uW2WirlZaqtUAirRtKJqSqu6V6QfQnMVzDRrbvB+mKaq79nN58iQr5ekWLHgXECyv7d5QFMUf9VIp93ZLF2ihlyyJAXfs0PsCv+x'
    b'KRfuckUsPwJSWJkvfs/AxapcLR3oV8jPt3R98fmKc/DCc1QvCKwX+8T9KXXFmxej4lrT3N11/Vu/XFGlvEpLfgnr/B0oHYNVmK10'
    b'yZCzxPfzvj9g1YsZP3TBo3S3Q5lgw00cucIiOnhRfHTyZnETA/3vjTqN/z9QSwMEFAAAAAgAAAAhXEk8Ag4mFgAAhFAAAAoAAABz'
    b'dHlsZXMuY3NzrTzbjus4cu8L7D8ox2igPZF8dJdsYwab3QDBIphFkH1JMDgPlES1tS1LjiT3ZRr+91SRlERStNtnZjGXtimqWCzW'
    b'vYredW07WB9//INl5W3ddk6fH+iR7qyCdM97HHacEznRbmet3MhNPW8abGiNg5nneYUY7EjV0wJGYYz4WzFaVw0AXPlh4IWhGDue'
    b'Bz4x8aMgFoNV8wxDtCyjshRD/TkbanybBFmQjxOL6ghDKdmSbMQnfycNjMUxjUsixl6qtqYDjGYwcwJZVh0CLMssTEfEnzpKF68f'
    b'26bdWV/++uefrf+q6Zv1M3z/Yltf/kL6nBQVGQf+0jZ9W5PetvCN/kRyOoI9DwPt+p2V1+R4evT905sdbvyXVzuJT29rNqtsG0Ax'
    b'jFzLg7Gv3iay/trAW/aXv7VDa/2dNL31n//9xf7yM6mfzo31H+1wqHL4/m+nU02tv/+7GLH+RgGZHqY7Pe0qvlt2pjvrhXSPjLx8'
    b'yYzkz09de26K8RE74hkfp39vhgPtK0C9aRvczuWPf/jB+sjaN6evfq2ap13WdgXtHBiBR1lbvFsfR9I9Vc3O3VvHqnFeq2I47PzU'
    b'Pb3t5SU7pF0NJIe/tBkeaV1Xp55aZLA898Fy7e4pI49RaIehvfXsjReu7aGDfZ1IB/OBVA9rwMrp6ImSwZY3gJgAydvG7mlN88Gu'
    b'mtMZ2JvRuGoOQJdhMYdYH0N7zg8OyYeqbXZH0lSnc03wy95yXmn2XA3OQE7OoXo61PDf4HC6SlhNUK0P/kystrfyc9fD91Nb4alO'
    b'83ZF1ZOspoVAY/oOAPgbTTs4pK7bV1rsW2CqanjfbcIUIBB9kYG+DU5B87ZjWO/wzGDermzzcw9i0FcA2fpozwOTRWBDCzi2KsTp'
    b'o+ys/6U6ntpuIM2wF/Octix7kJ/ghEf8y6EqCtp8sz4A01NN3tkq81sw5eDZB98+BPbJLqunc0dnlpCeWh+vwDpO1lHyvHum9IS7'
    b'RGx3nBIVElHil1WYB3GS7vmWXw/VgHvb9PD3QEmBTCk4Eeh63HnT5la+629Buci8h6yV2J5re6m92cbrEVLVNCBym7IjR8Casy4w'
    b'8aMH2gmENid1/ui5wJ6O5Vs/CLoJ8V6v13u+TxAxRmByHloFMhACnh4oMs8uDkEiRiKWoFn2BLgKXh7osd/lFPlk/49zP1TlO3Aa'
    b'fAXuZWrFyejwCppq/0ROOz9m57JBasLyz/PBcCyca6DxZQ94YM9o6TDIcJivHTntQV/CFDaGQu5s3Ciixz1XCtWvdMc1mZcAUUBV'
    b'RaDKfOCPtYJIdXwaaRjgXsW+2ec2+wecMSjhYYdbI1WzL6sa1tyBQngHxVrTR29tZR2+0tC+f3TXVtW80G543GxDdaF+6Nrmics3'
    b'CCqnbuRe5hmZ+jBxXcFHEucjyCMg0pCXmYYS8YAtyx0sRYf8wIjHaZAyEiRIgVRQYIRCjHBunq8YPrXAMyjCHUUN9ELZgqn5sE6k'
    b'KPCUXAspK++Lm821dG4eTpFJESXunikwvh5729p4ca9sZHdoX1AwpoFfSFcRB1QUar0fT+SJfhu10WxlVBA7Ug4oAuNWv3yZt0ky'
    b'kFXwBfZCeh1v5hdk0aoBDTSKlSuLsnSAfB9l2x13jIH+B3hG3tv0mO3PoqSnCoaGPU1IL0B76z2zggdStK9Aege1KYqTtQq9LKNh'
    b'WCBwAOyAFempvanhGJ0C3SxNQLO6zZ/3XFDied/4Ueg0tJHnfhe5D9e2ruDiWluGh5+lebndIh5Co0nqJ41fDpfNS0VfHdSfFQrQ'
    b'VW6lTXGHKkLPZeJG4euAVrD9TQDiEaB4AG5exBTWwRvNgjO0p93El5J6CWCmHbCXoxAdJUYugb+38RKDnopHNTXqAZ8ZHV8oAAm6'
    b'7zHJTVFyt0vogQF4GGnQoy2DHsjQUSlqsEITLCOim2NbUPAysl47DabqJfIGE3dIpo5zBK691liHMZNkTN3Upd5WXXD0XBZgJQdH'
    b'AxuqYOWJn+ihQNNDoK+nvUUoSjhBYtfA42ZOR5cL7akDE0GLH4fujIpIIMlRWAVuGEepsn0vgnjDEziuim0JcQFCR97u2lonvkFx'
    b'47iD6nfHdDAeD5776OhY3I9XYNYko7W96YH5aupwL6ftpvEc9BETRT7wOQq45lZQiWsPV6awf8sYjPwbu0sUDRygMJbMRpnne1RX'
    b'UxKbuhZIPRLDNxFDeKavFUQujXZsqmXm1FIUGPMj5L0fyZv4jC7aXvW497pxusa3Yu+uLGmWqp2YEV1KdGBUDu0JjY8Nf3Cx09JK'
    b'qozpeVs/USglb10YCdSg04SfRrkV2rSm5TC5nv93rsBwikhnc+oqmPTuZAN+IU+o9Ke3JcpGS9MjnWksLN0n+kfelYu7msQtoB4t'
    b'byoDz9WRHz0QBetxkLuODiew+kjXF3xcVxFRlPhptOARREKimRqPkJimEJMJCCAJmR/uVbB8ykWGMa0vQcqzMi4xolsxHUBfKoiw'
    b'cqrYR4ng/LuJ6AsQP/XnI65sfYyH5+GLumrgPsStA/Hd/SKCBQ48AvcPznfoq/RzD5XHmZsewljUkiwStDcshO/tDWj44eDkpCuQ'
    b'ndviDOtnXfvac/cUfHOIAOGpQmEkDunmXIPnuQV9sldgAyM/sNwH+EiASYmVug/r77GrWwOy6rmlC5+IRU2Y/QlcETCIF7n2/+6Y'
    b'weCIhQItGa6meq7YZNVxifbSVrjftjnRDh1hAuzlFBRCN+non7qq2OP/HEAYRiBUgTXPx6bHMBoU9COE3GW3tuZvmziCASmgQv+Q'
    b'k8dHr0wmQD+QbpBRGjdqwAmdsoWq1XW46vFFsvlOhb9Bhq5643lOWQe787EPhKVVJNMza4GanHq66ykYFzJMhnI0GoCDhZqVQQAx'
    b'em/Pw66s3mihQx8Od52eYn7Ao1pGi0vAsGDXD05+qGpgPpZDYjTfoSERYQk/mQgTl773YKci1l/1tAGd4HAiWRpgZDp4t0F5ReCP'
    b'wXrKB7gP+DqmpIA9za+reMl4YNbUDqIH20NeWX8K6QYiU4rG8IL1MUagvizlOa2BE5YReoXZXzbEP9E9avqyhpCM58z2EofctrZG'
    b'537lp4EfRrphTfxoMqwRjcqQMQGePvOhhe7ClPRa3cNul1EQGvpJRM5Cb5AIpBSIhSt2IfKtXfuErrdi7nVtu+XK1s/9MIztVZAE'
    b'YRSv97+CSBb0DWJ9Fa87PHoSb6MiHrddunTL3febQO5LQHRcdlAoucoT+5USWOF9gTkvOyxCc/SeVllG3JLGsXYiRt8kjbZJFjBd'
    b'RIG7c6HgDCppf78a9lC52ptE08XBqIrRaxfq2GdhcoxhMgvCBXbMzTSbSGHu+BQFCkuTRZPVQ8eWFg6c0rke7JES5+6F6qp2NU1G'
    b'h652Jr9mKjbc0vVLwxbegPmTVVTmFCC3Qhl4WAjtDkMcSyHh5AVgkujWntj6mrb6zPObaD5yrZpaubFaMZgti9F0XAeylC5r9+XW'
    b'G4V0dpLRYfKn+p6uCGtfUKbhb3M+UpCDHWjrcw2KBr73N1b6pSADETzmcBH68UvpfZkSlisS0bwkyJJdm9+RDfs+BtDhomMiTkdk'
    b'O4N50gjaeabv9oqJgvPuiAwBTqjpE21AZNpXJefkmf1qE1ij3r+RkmSRx+QYocuCZsXVg5GC9AcKViotthkpWCQiYz+Tk8NWKZCI'
    b'7AB7Q+Qq71FmEPGLTViKf6nNx/iAmXpr+t+ew3BGKR3lp5tU/CfulrfQKWCI7+HTzUiXocqfe+uDoQoY7jy1GsQyTEXVcR9+x/H9'
    b'hOW0nO1yNZgO8YmMtztPIh0lAh++2s7fS9gtXR4BQhRCMNXrhS8H24tcZijURFHoo6FfCSMmtLzKFJKDNFIVP09+lChhLsCcCHpr'
    b'ZQUmlNWpX1hmzaFliSVVGHIwa4/Hi6WiZzpvGbdnffDR3SoIQz/y9vzrmEsavyKDk64DZH0r0AVrhsH5X4Ox8ZdQQiuUzD/bB1dV'
    b'TH39WAzf7KsP8wYrsI6DKAgllrjUp9tbELtSf6csMpIkt9451if9pTwkAXO3VkwfyZvnwjLNXatU8CGcFAP41j9aUCiMPebjeFOE'
    b'YmJCRS5uS4Bk97haXY2QhRpSIUuWR0TXEgDHmxXzrHft1fz9HiOBGgY1ZmoCpuQK4jGC+8zSyQioiehxBdDzEOIsa4W3qqBjxku8'
    b'/712YvupmdAbDmZGYefUNuWZRXEioDYEy8G8Biu4OSFbQwSHU3X+X5HY6/toqS+LmkStqC555BPT4N8biS8XZx00iIJQHA+qM+1q'
    b'dipV0cM5RrAFl+n2POTtEeMpEdT4D6Y4cxskGGfeqvRgojrzY6VkszXS6s6NF0oVHxOOrIAih69jvEfTMuQKyASFGTilD8NhaSNW'
    b'nvn84MxgIaR/VEj443D6Zmsjzbe1mtf1PD/ycy0njMFvRO9dplwsUy6W8VPfhaPQMtokjMLkd+5mPBIBcxvTmJLfiboGsywLN2PR'
    b'WHuiaKfRDok0jqKrva+ON+l+0YuB2UCJEsz2m45YLuW4c4VHE1m9fQpA0o6pcPZk+jo2RIHDR49GzMdA3lTJWskTHeyBa5/kVqMt'
    b'pj4jlhpmFS3hCG3dl8O0D0wqW76xBLMKSJjFgep85eh8aQKtZ+KF9jehB5YAoBVde1IZz/XdxAuz4tquMOJBMvwTEtruHNKODV5C'
    b'WIUjiOlf0Ot62ADvuqPFQCAsg6Wdu5YZiJZQf1ISAp9nVyJMUAIkJbvij7kVPCy2oXuDelZxcw2bxdh9ctCZ5vOv5EHmWNoERo7F'
    b'R2eb+xSkeX890I55zGK6051raswZyJNgCA51OPOCCMOhJMeqft8ZNHrhYbcvr7bRouJFC54O/+21BR9lyPa3D+u5OWVRTMA1v7+0'
    b'pNVzYlGwYG0kzJvWS/y3O2vGQr7WUzCyLa+g+2Nd7N72AXP8uCyn4OrRFdiiN1YCvqxGb+XacMgd3e8poS08C9dLfSaEPbxIZerd'
    b'YAHeBvzo2wov8KP3mevoXjt/voyoHi9KPPJDTN2MDphQQ/FCMc3bX/aiylSQtNBIfr6WFBYInaUmdk2l1TvEgmU9kBxIjURtaAgm'
    b'Y7DKoyKgvoaOaKBmy2CWYOd/9b4yhSP++KbYPZKzn1o7BskRdWOvh7wwaABtZe+rP6mNuNyWpah3hMt6xyKvaAbeHwlWdEwKbVMd'
    b'T2eWUmSdtXKHRaTZzzHdr6aIhEqkIECDVDTqMcx9ZyUGppcWRmvslxH6kGkljMNHWEvCmRz5PKCRbve3y3q0or/29/boz036QWJ7'
    b'2EvtR/bGi9Q2/cR/WE/N+Q2t1/quNBeRVPW3qxvFOxtrzdENtwFs8zdg7YWJnbp27P8GpK2xoZAFKqKfMGXdiiEQMkRCfvU2vn/f'
    b'JQ7pusaVzmuFCgpp1pOdGL2ETWfMYN/hZUmZ3oTpnftaNcb1VNdec0F24NNaWHXXK5Kz2bVOwtKcKzDBoM2Gd4zdBqqkuoMrcZzW'
    b'uRDpsCedqnSkrYTNYzN5y/qnOUnPXLEV4LeMcoYGd9nI0RT+iUSDwexYaC4uVg9WfMKRwAamRCjT5Uo04LJGgj7v2rrOyCwdbhTE'
    b'xOJ9ZfG8Hs97LjpMlz4Sb3fXKtciWpmz7zNgWFeD+7kfcjMMIIxio5ciLR+FCxs2o8F8IPAc5GUYItznuREkOlMFeIYmvEHuU2Em'
    b'fKQ8Wuf497k7LsUS/mKtK31qYRwnxWKyuWQu+1SBHwW+rjnT1N0men2a97D7QehFQSAtdaiG0Qs+Vn0/fm7Ox+yeGE9qePBd4z0G'
    b'Zam5NpeUXhlepJWnR3kKW0wvGiKL0po5IsKGY2ODxITCmP+Ud23MiRo7942JUoHb3GPwW/v7WRNBmJA4zyJ3xlpF8XaDq+QnZBlo'
    b'I09eQ9wcUxsrzeriStASK22/hgbN77qnlEhOS3Jf++mifVURusKLfO8O82bqljZtJpu5MgYPenRKt0KeNB4zQDCK8Jjw3FIX/Fwl'
    b'5+d5RaDn/BI3yrbx5V7wmWqphQPLijFTuPd7r4Sky7zNWOvV49VrTfaz6QCf/TI2AC+ZEdsc9KZmOfE3p+X56aYi2Yt4fH8fI6tx'
    b'2kH6sNYrz3MjY8ruvqBDGIw9L2y10wG9QUMLmaQkvSjVeBa4gNDYIL6hH7lRbuB4rf9MW9/g6yzWlxKQfuhOzVDLCu3C29EWK6un'
    b'nJx4Mujqra+UtdVjW5E7x6NBGAZhoVCidEuP5sV2tsOij1IlgXbensR3vBtk8g9YOlkyVGP8r05Wr/mwfMzkropoAHkM725HShgq'
    b'dGLEVaJ8Msskm7Ti97Bjgk2zcvYrxGo8uonTyDTlVm/2RFHf1ONxM4kRLuh7I7I25t61SD0jxROYBRBMW3w+ETT/ch9VYrID1+8r'
    b'BSpL6IW6OHGXFSwVFXU3poA0ioIiSFRtnXq5Ry/KLq4F8CMYPwmTKNFqbn4csNYDJTaS4wB4WLbt8E/Kuus5jqI6Lk5uOg2W1sa6'
    b'hILGdEl9BZvPaKIa1NS9jPOu1kyu12Uum7olBSPDWeKL2BWB8J+OELGTR7B6Je16YErwlVl7mLgd7/AneFFizX/8Au0HZTE/3rt/'
    b'HC+7w1PSVEe+PD4FP9LaeCm/RIrJiwu+/adn+s6al3prnPRRdu0RArfx4n4sXVJln1CY//eR9VNbaBTGmZ40kXljF/bjC2JL81Wn'
    b'Le5WYL/jv+Ix/+CEaFyGfUlX0KcLAvNtZzbkyUNED7k5GFPv/8gpVxBMwhsIivdUBJcpanMIKRorZKvlKn2Q3rT9+XK86gCMeu9i'
    b'vLXuSz69uGYPsCaqfS5Aof4Ombl0KzokeGlLbQeXzkHtglebAThs9QqvIo48wrlI1xqnMNpUSwNgNy+VuZfFTUGxS+m+X6yDMpQM'
    b'XD1uX1ySlK9+KYfm32RFo4kEm3cx905PmjMSlUG5t/lz6yc4V7n7o93luZJ/WDTt4Iaul76u51EuonolXz+5mDPOoL3yPTeVjved'
    b'l3TQa5BcPxGSif1LVQvtoLSSmpzKnkgfXtUckXtLc4yMgPfI52XZNWFNJAy2b1pdhKmuQVA1Oye0zcVwYVrObcjp9bEYtnBCZekY'
    b'q3VqZ6m47n0xS9GoKlz1QviitK0tpUmV/Ga6vG1tRPvKrbz7yqXepA9VIRkrkLdFCUA7o7rmZ2US6dtBGyt1bFJfu/bgpfK9h5ly'
    b'yv0urR3N59eCL9rVIVu5JWQioUHOJytkrDGIeIMvZq7Q6reDTXwwl1Mniz1XCjREFyl9E19JyXXtFxAiVfYx935dM+hseU2aAu7u'
    b'j3I6Z7Gn4F/KQM/kCMMlK2tJ4nlykM5PP00Bmi4GcezUtNmEnzELJnfQJcvwRHYj1FzFVWPHffc5PBXpBjm45yekJwP0GXMhd3LT'
    b'lPB0YcRvRMvuNIFL86JmfuG/OsZjF00bTgokEZ69yVwEkid8RY97Zv0tzZA06vhzM5H6khx+fqrKXaMK1zCSBPOq/8LZajLrNxwd'
    b'7SqyXKpQCHclKuJfBRl/sH+YROCH6YbPHAqpP/0l/9aO9oTXpcA3PpCXCsI7TEwovxkG//4/UEsBAhQAFAAAAAgAAAAhXAAAAAAC'
    b'AAAAAAAAAAkAAAAAAAAAAAAAAIABAAAAAC5ub2pla3lsbFBLAQIUABQAAAAIAAAAIVwXQDoQYxgAAOdCAAARAAAAAAAAAAAAAACA'
    b'ASkAAABhbmFseXNpcy1jYXNlcy5qc1BLAQIUABQAAAAIAAAAIVzRWTEIRw4AAJQgAAATAAAAAAAAAAAAAACAAbsYAABhbmFseXNp'
    b'cy1leHBsYWluLmpzUEsBAhQAFAAAAAgAAAAhXOBTFCRnCAAARB4AAAwAAAAAAAAAAAAAAIABMycAAGFuYWx5c2lzLmNzc1BLAQIU'
    b'ABQAAAAIAAAAIVwZXh4zKQYAAN0QAAALAAAAAAAAAAAAAACAAcQvAABhbmFseXNpcy5qc1BLAQIUABQAAAAIAAAAIVx8caKFSSEA'
    b'APtuAAAGAAAAAAAAAAAAAACAARY2AABhcHAuanNQSwECFAAUAAAACAAAACFcvbYAeJlkAAD4ZAAAFAAAAAAAAAAAAAAAgAGDVwAA'
    b'YXNzZXRzL3Nlb3VsdGVjaC5wbmdQSwECFAAUAAAACAAAACFcOPOf2ZQJAADwHAAACAAAAAAAAAAAAAAAgAFOvAAAZmxvdy5jc3NQ'
    b'SwECFAAUAAAACAAAACFcb1OR72kOAABHIgAABwAAAAAAAAAAAAAAgAEIxgAAZmxvdy5qc1BLAQIUABQAAAAIAAAAIVyl41uw+wsA'
    b'AOEnAAAKAAAAAAAAAAAAAACAAZbUAABpbmRleC5odG1sUEsBAhQAFAAAAAgAAAAhXF+HX7SZBAAAVgoAAAwAAAAAAAAAAAAAAIAB'
    b'ueAAAGluZmVyZW5jZS5qc1BLAQIUABQAAAAIAAAAIVw2TjYg+wsAAKEpAAAIAAAAAAAAAAAAAACAAXzlAABsaW5lLmNzc1BLAQIU'
    b'ABQAAAAIAAAAIVwxtJZAWAQAANgKAAAMAAAAAAAAAAAAAACAAZ3xAABwYWlyLW1hcC5jc3NQSwECFAAUAAAACAAAACFc5JHObIYG'
    b'AAAcEwAACwAAAAAAAAAAAAAAgAEf9gAAcGFpci1tYXAuanNQSwECFAAUAAAACAAAACFcWH0rC1cLAABuLAAAEAAAAAAAAAAAAAAA'
    b'gAHO/AAAcHJlc2VudGF0aW9uLmNzc1BLAQIUABQAAAAIAAAAIVyDOj2MUQwAAGsiAAAPAAAAAAAAAAAAAACAAVMIAQBwcmVzZW50'
    b'YXRpb24uanNQSwECFAAUAAAACAAAACFcAOJRnNsgAAAAVwAADQAAAAAAAAAAAAAAgAHRFAEAcHJvZHVjdGlvbi5qc1BLAQIUABQA'
    b'AAAIAAAAIVxJPAIOJhYAAIRQAAAKAAAAAAAAAAAAAACAAdc1AQBzdHlsZXMuY3NzUEsFBgAAAAASABIAFAQAACVMAQAAAA=='
)

if __name__ == "__main__":
    main()
