"""RG3 모델별 검증 변수 중요도와 시험 오류 분포를 data/analysis.js에 기록한다."""
import argparse
import json
from pathlib import Path
from build_dashboard import prepared_csv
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    run(args.dataset, args.output)
