/* Python에서 내보낸 RG3 센서 모델을 외부 라이브러리 없이 그대로 실행한다. */
(function (global) {
  "use strict";

  function evaluateTree(nodes, values) {
    let position = 0;
    for (;;) {
      const node = nodes[position];
      if (node.length === 1) return node[0];
      // sklearn의 결정나무는 분기할 때 입력을 float32로 읽는다.
      position = Math.fround(values[node[0]]) <= node[1] ? node[2] : node[3];
    }
  }

  function getPreparation(model) {
    const prep = global.RG3_SENSOR.preprocessors[model.prepKey];
    if (!prep) throw new Error("모델의 전처리 계수가 없습니다.");
    return prep;
  }

  function fill(model, rawValues) {
    const prep = getPreparation(model);
    if (!Array.isArray(rawValues) || rawValues.length !== prep.fill.length) {
      throw new Error("24개 센서값이 필요합니다.");
    }
    if (rawValues.some(value => value !== null && !Number.isFinite(value))) {
      throw new Error("센서값은 유한한 수 또는 결측(null)이어야 합니다.");
    }
    if (rawValues.every(value => value === null)) {
      throw new Error("관측된 센서값이 없습니다.");
    }
    return rawValues.map((value, j) => {
      if (value !== null) return value;
      const rule = prep.rules[j];
      if (!rule) return prep.fill[j];
      const inputs = rule.cols.map((col, k) => rawValues[col] ?? rule.medians[k]);
      if (rule.nodes) return evaluateTree(rule.nodes, inputs);
      return inputs.reduce((s, x, k) => s + x * rule.coef[k], rule.bias);
    });
  }

  function predict(model, rawValues) {
    const prep = getPreparation(model);
    const filled = fill(model, rawValues);
    const standardized = filled.map((x, i) => Math.fround((x - prep.mean[i]) / prep.scale[i]));
    let score;
    if (model.kind === "mlp") {
      let values = standardized;
      for (let index = 0; index < model.layers.length; index++) {
        const layer = model.layers[index];
        const output = layer.weights.map((weights, j) => {
          const total = weights.reduce((sum, w, k) => sum + w * values[k], layer.bias[j]);
          return Math.fround(index + 1 === model.layers.length ? total : Math.max(0, total));
        });
        values = output;
      }
      score = Math.fround(1 / (1 + Math.exp(-values[0])));
    } else {
      score = model.forest.reduce((sum, tree) => sum + evaluateTree(tree, standardized), 0) / model.forest.length;
    }
    return {score, fail: Number(score >= model.threshold)};
  }

  global.RG3Fill = fill;
  global.RG3Predict = predict;
})(typeof window === "undefined" ? globalThis : window);
