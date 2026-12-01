(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const sensor = window.RG3_SENSOR;
  const vision = window.RG3_VISION;
  const imputers = {mean: "평균값", median: "중앙값", tree: "결정나무", linear: "선형회귀"};
  const splits = {random: "단순임의추출", systematic: "계통추출", stratified: "층화추출"};
  const textModels = {dt: "결정나무", rf: "랜덤포레스트", mlp: "MLP"};
  const imageModels = {mlp: "MLP", cnn: "CNN"};
  const titles = {text: "텍스트 모델", image: "이미지 모델", analysis: "결과 해석", line: "사출 시연"};
  const metrics = {
    accuracy: {
      name: "정확도", description: "전체 시험 제품 중 양품과 불량을 맞힌 비율입니다.",
      rule: "(불량 정답 + 양품 정답) ÷ 전체 제품", terms: ["tp", "fn", "fp", "tn"],
      calculate: ({tp, tn}, total) => [tp + tn, total, `(${tp} + ${tn}) ÷ ${total}`]
    },
    precision: {
      name: "정밀도", description: "모델이 불량으로 예측한 제품 중 실제 불량의 비율입니다.",
      rule: "불량 정답 ÷ (불량 정답 + 양품 오답)", terms: ["tp", "fp"],
      calculate: ({tp, fp}) => [tp, tp + fp, `${tp} ÷ (${tp} + ${fp})`]
    },
    recall: {
      name: "재현율", description: "실제 불량 제품 중 모델이 불량으로 맞힌 비율입니다.",
      rule: "불량 정답 ÷ (불량 정답 + 불량 오답)", terms: ["tp", "fn"],
      calculate: ({tp, fn}) => [tp, tp + fn, `${tp} ÷ (${tp} + ${fn})`]
    },
    f1: {
      name: "F1 스코어", description: "정밀도와 재현율의 조화평균입니다. 두 지표가 함께 높을수록 1에 가까워집니다.",
      rule: "2 × 불량 정답 ÷ (2 × 불량 정답 + 양품 오답 + 불량 오답)", terms: ["tp", "fp", "fn"],
      calculate: ({tp, fp, fn}) => [2 * tp, 2 * tp + fp + fn, `2 × ${tp} ÷ (2 × ${tp} + ${fp} + ${fn})`]
    }
  };
  const candidates = {
    all: ["전체", () => true],
    actual: ["실제 불량", row => row.truth],
    text: ["텍스트 불량 예측", row => row.s],
    image: ["이미지 불량 예측", row => row.v]
  };
  const samples = {
    text: candidates.text,
    actual: candidates.actual,
    pass: ["텍스트 양품 예측", row => !row.s],
    all: candidates.all
  };
  const outcomeLabels = window.RG3Flow.outcomeLabels;
  const state = {
    view: "text", mode: "performance", imputer: "median", split: "random", model: "mlp",
    image: "cnn", metric: "accuracy", scoreView: "graph", caseFilter: "actual", caseId: null, caseOutcome: null,
    sampleFilter: "text", sampleId: null, raw: null, edited: false, reveal: false
  };
  const countsByRun = new WeakMap();
  let rows = [], caseRows = [], numbers = new Map();

  function element(tag, className, value) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (value != null) el.textContent = value;
    return el;
  }
  function button(label, title, onClick, selected) {
    const el = element("button", "", title);
    el.type = "button";
    el.setAttribute("aria-label", label);
    if (selected != null) el.setAttribute("aria-pressed", selected);
    el.addEventListener("click", onClick);
    return el;
  }
  function options(el, obj) {
    el.replaceChildren(...Object.entries(obj).map(([id, name]) => new Option(name, id)));
  }
  function displayId(id) { return "제품 " + String(numbers.get(id)).padStart(3, "0"); }
  function sr() { return sensor.runs.find(r => r.split === state.split && r.imputer === state.imputer && r.model === state.model); }
  function vr() { return vision.runs.find(r => r.split === state.split && r.model === state.image); }
  function pipeline() { return sensor.models[[state.imputer, state.split, state.model].join("|")]; }
  function photo(id) {
    const el = element("img");
    el.src = vision.products[id].image;
    el.alt = displayId(id) + "의 합성 외관 이미지";
    el.decoding = "async";
    return el;
  }
  function score(value, digits = 3) {
    if (!Number.isFinite(value)) return "—";
    if (value === 0 || value === 1) return String(value);
    return value < .001 ? value.toExponential(2) : value.toFixed(digits);
  }
  function counts(run) {
    if (countsByRun.has(run)) return countsByRun.get(run);
    const c = {tp: 0, fp: 0, fn: 0, tn: 0};
    run.truth.forEach((actual, i) => { c[actual ? (run.pred[i] ? "tp" : "fn") : (run.pred[i] ? "fp" : "tn")]++; });
    countsByRun.set(run, c);
    return c;
  }
  function metricValue(run) {
    const [numerator, denominator, expression] = metrics[state.metric].calculate(counts(run), run.ids.length);
    if (!denominator) return {value: "—", ratio: 0, calculation: expression + " → 분모가 0이어서 계산할 수 없습니다."};
    const ratio = numerator / denominator;
    const value = state.metric === "f1" ? ratio.toFixed(3) : (100 * ratio).toFixed(1) + "%";
    return {value, ratio, calculation: expression + " = " + value};
  }
  function updatePairs() {
    const t = sr(), v = vr();
    const paired = new Map(v.ids.map((id, i) => [id, i]));
    if (t.ids.length !== paired.size || new Set(t.ids).size !== t.ids.length) throw Error("시험 제품 ID 구성이 다릅니다.");
    rows = t.ids.map((id, i) => {
      const j = paired.get(id);
      if (j == null || t.truth[i] !== v.truth[j]) throw Error("시험 제품의 양불 기록이 일치하지 않습니다.");
      return {id, truth: Number(t.truth[i]), s: Number(t.pred[i]), v: Number(v.pred[j]), ss: t.scores[i], vs: v.scores[j]};
    });
  }
  // Each score is the training set's out-of-fold AP. A model pair must share a test cohort.
  const candidatePairs = sensor.runs.flatMap(t => vision.runs
    .filter(v => v.split === t.split).map(v => ({text: t, image: v, ap: (t.ap + v.ap) / 2})));
  const topAP = runs => runs.reduce((a,b) => a.ap >= b.ap ? a : b);
  function searchScope(view) {
    if (view === "image") return "image";
    return view === "analysis" ? "pair" : "text";
  }
  const selections = {
    text: {n:sensor.runs.length, rule:"결측치 처리법·추출 방식·텍스트 모델을 모두 바꾸어 학습 검증 AP를 비교합니다."},
    image: {n:vision.runs.length, rule:"추출 방식과 이미지 모델을 모두 바꾸어 학습 검증 AP를 비교합니다."},
    pair: {n:candidatePairs.length, rule:"결측치 처리법, 추출 방식, 두 모델을 모두 비교합니다. 같은 시험 ID를 쓰는 쌍 중 두 학습 검증 AP의 산술평균이 가장 높은 조합을 고릅니다."}
  };
  let selectedByAP = null;
  function selectBest(view, announce) {
    const scope = searchScope(view);
    const isPair = scope === "pair";
    const best = topAP(isPair ? candidatePairs : scope === "image" ? vision.runs : sensor.runs);
    const t = isPair ? best.text : scope === "text" ? best : null;
    const v = isPair ? best.image : scope === "image" ? best : null;
    state.split = (t || v).split;
    if (t) {state.imputer = t.imputer; state.model = t.model;}
    if (v) state.image = v.model;
    selectedByAP = announce ? scope : null;
  }
  function conditionValues() {
    $("imputer").value = state.imputer;
    $("split").value = state.split;
    $("sensor-model").value = state.model;
    $("vision-model").value = state.image;
  }
  function chooseCondition() {
    conditionValues(); updatePairs();
    if (location.protocol === "https:" || location.protocol === "http:") {
      const url = new URL(location.href);
      url.searchParams.set("imputer",state.imputer);
      url.searchParams.set("split",state.split);
      url.searchParams.set("text",state.model);
      url.searchParams.set("image",state.image);
      history.replaceState(history.state,"",url);
    }
    state.caseId = null; state.raw = null; state.sampleId = null; state.edited = false; state.reveal = false;
    renderPage();
  }
  function bindTabs(list, onSelect) {
    const tabs = Array.from(list.querySelectorAll('[role="tab"]'));
    for (const tab of tabs) {
      tab.addEventListener("click", () => {
        for (const sibling of tabs) {
          sibling.tabIndex = sibling === tab ? 0 : -1;
          sibling.setAttribute("aria-selected", String(sibling === tab));
        }
        onSelect(tab);
      });
    }
    list.addEventListener("keydown", event => {
      const index = tabs.indexOf(event.target);
      if (index < 0) return;
      const positions = {ArrowLeft: (index + tabs.length - 1) % tabs.length,
        ArrowRight: (index + 1) % tabs.length, Home: 0, End: tabs.length - 1};
      if (!Object.hasOwn(positions, event.key)) return;
      event.preventDefault();
      const next = tabs[positions[event.key]];
      next.focus();
      next.click();
    });
  }

  function renderScoreDetail(textMode, run) {
    const metric = metrics[state.metric];
    const modelNames = textMode ? textModels : imageModels;
    const showGraph = state.scoreView === "graph";
    $("metric-graph-view").hidden = !showGraph;
    $("metric-matrix-view").hidden = showGraph;
    $("display-graph").textContent = metric.name + " 그래프";
    if (showGraph) {
      const limit = state.metric === "f1" ? "0–1" : "0–100%";
      $("metric-graph-title").textContent = (textMode ? imputers[state.imputer] + " 대치 · " : "") + splits[state.split] + " · " + limit;
      const runs = textMode ? sensor.runs.filter(r => r.imputer === state.imputer && r.split === state.split)
        : vision.runs.filter(r => r.split === state.split);
      $("metric-bars").replaceChildren(...runs.map(item => {
        const {value, ratio} = metricValue(item);
        const row = element("div", "metric-bar-row");
        row.dataset.model = item.model;
        row.dataset.selected = String(item === run);
        row.style.setProperty("--progress", (100 * ratio) + "%");
        const label = element("span", "metric-bar-label", modelNames[item.model]);
        if (item === run) label.setAttribute("aria-current", "true");
        const track = element("span", "metric-bar-track");
        track.setAttribute("aria-hidden", "true");
        track.append(element("i", "metric-bar-fill"));
        row.append(label, track, element("b", "metric-bar-value", value));
        return row;
      }));
      return;
    }
    $("confusion-title").textContent = modelNames[run.model] + " · 시험 제품 " + run.ids.length + "개";
    const outcomes = counts(run);
    $("confusion-table").querySelectorAll("[data-outcome]").forEach(cell => {
      cell.querySelector("strong").textContent = outcomes[cell.dataset.outcome];
      cell.dataset.used = String(metric.terms.includes(cell.dataset.outcome));
    });
    $("metric-formula").querySelector(".formula-rule").textContent = metric.name + " = " + metric.rule;
    $("metric-formula").querySelector(".formula-substitution").textContent = metricValue(run).calculation;
  }

  function renderScores() {
    const textMode = state.view === "text";
    const metric = metrics[state.metric];
    $("metric-name").textContent = metric.name;
    $("metric-definition").textContent = metric.description;
    $("metric-content").setAttribute("aria-labelledby", "metric-" + state.metric);
    $("sensor-matrix").hidden = !textMode;
    $("vision-matrix").hidden = textMode;
    if (textMode) drawTextMatrix(); else drawImageComparison();
    renderScoreDetail(textMode, textMode ? sr() : vr());
  }
  function renderModels() {
    const textMode = state.view === "text";
    const run = textMode ? sr() : vr();
    const {tp, fn} = counts(run);
    window.RG3Flow.render({
      view: state.view, run, features: sensor.features,
      modelLabel: textMode ? textModels[state.model] : imageModels[state.image],
      imputerLabel: textMode ? imputers[state.imputer] : "", splitLabel: splits[state.split],
      onOutcome: key => {
        if (!Object.hasOwn(outcomeLabels, key)) return;
        state.caseOutcome = {view: textMode ? "text" : "image", key};
        state.caseId = null;
        location.hash = "analysis";
      }
    });
    $("cohort").textContent = splits[state.split] + " · 시험 " + rows.length + "개 중 불량 " + (tp + fn) + "개";
    renderScores();
  }
  function drawTextMatrix() {
    const table = element("table", "score-table");
    const head = table.createTHead().insertRow();
    ["결측치 처리", ...Object.values(textModels)].forEach(label => {
      const th = element("th", "", label); th.scope = "col"; head.append(th);
    });
    const body = table.createTBody();
    Object.entries(imputers).forEach(([im, label]) => {
      const row = body.insertRow();
      const th = element("th", "", label); th.scope = "row"; row.append(th);
      Object.entries(textModels).forEach(([model, name]) => {
        const run = sensor.runs.find(r => r.split === state.split && r.model === model && r.imputer === im);
        const {value, ratio} = metricValue(run);
        const cell = button(label + " · " + name + " · " + metrics[state.metric].name + " " + value, value, () => {
          selectedByAP = null; state.imputer = im; state.model = model; chooseCondition();
        }, state.imputer === im && state.model === model);
        cell.style.setProperty("--progress", (100 * ratio) + "%");
        cell.className = "score-cell";
        row.insertCell().append(cell);
      });
    });
    $("sensor-matrix").replaceChildren(table);
  }
  function drawImageComparison() {
    $("vision-matrix").replaceChildren(...Object.entries(imageModels).map(([model, label]) => {
      const run = vision.runs.find(r => r.split === state.split && r.model === model);
      const {value, ratio} = metricValue(run);
      const b = button(label + " · " + metrics[state.metric].name + " " + value, "", () => {
        selectedByAP = null; state.image = model; chooseCondition();
      }, state.image === model);
      b.className = "image-score";
      const bar = element("i", "score-bar");
      bar.style.setProperty("--progress", 100 * ratio + "%");
      b.append(element("strong", "", label), bar, element("b", "", value));
      return b;
    }));
  }
  function renderMatchMap() {
    const actual = rows.filter(r => r.truth);
    const matched = actual.filter(r => r.s && r.v).length, images = actual.filter(r => r.v).length;
    $("match-note").textContent = "이미지가 검출한 실제 불량 " + images + "개 중 텍스트 모델도 검출한 제품 " + matched + "개";
    window.RG3PairMap.render($("match-map"), actual, state.caseId, displayId, id => {
      state.caseOutcome = null; state.caseFilter = "actual"; state.caseId = id;
      renderProducts();
      $("match-map").querySelector('[aria-pressed="true"]')?.focus({preventScroll:true});
    });
  }
  function renderProducts() {
    const outcome = state.caseOutcome;
    caseRows = rows.filter(outcome ? r => {
      const predicted = outcome.view === "text" ? r.s : r.v;
      const key = r.truth ? (predicted ? "tp" : "fn") : (predicted ? "fp" : "tn");
      return key === outcome.key;
    } : candidates[state.caseFilter][1]);
    if (!caseRows.some(r => state.caseId === r.id)) state.caseId = caseRows[0]?.id || null;
    renderMatchMap();
    const filters = Object.entries(candidates).map(([key, [title, accepts]]) => {
      const count = rows.filter(accepts).length;
      const b = button(title + " " + count + "개", title, () => {state.caseOutcome = null; state.caseFilter = key; state.caseId = null; renderProducts();}, !outcome && state.caseFilter === key);
      b.dataset.caseFilter = key;
      b.append(element("b", "", count)); return b;
    });
    if (outcome) {
      const label = (outcome.view === "text" ? "텍스트 · " : "이미지 · ") + outcomeLabels[outcome.key];
      const pill = button(label + " 필터 해제", label, () => {
        state.caseOutcome = null; state.caseFilter = "all"; renderProducts();
        $("case-filters").querySelector('[aria-pressed="true"]')?.focus();
      }, true);
      pill.dataset.outcomeFilter = outcome.key;
      pill.append(element("b", "", caseRows.length), element("span", "", "×")); filters.push(pill);
    }
    $("case-filters").replaceChildren(...filters);
    $("case-id").replaceChildren(...caseRows.map(r => new Option(displayId(r.id), r.id)));
    $("case-id").disabled = !caseRows.length;
    $("case-id").value = state.caseId || "";
    $("case-prev").disabled = $("case-next").disabled = caseRows.length < 2;
    const row = caseRows.find(r => r.id === state.caseId);
    if (!row) { $("case-detail").replaceChildren(element("p", "empty-state", "이 조건에 해당하는 시험 제품이 없습니다.")); return; }
    const plate = element("figure", "case-photo");
    plate.append(photo(row.id), element("figcaption", "", "합성 외관 이미지"));
    const detail = element("div", "case-results");
    detail.append(element("h3", "", displayId(row.id)), element("p", "case-uid", "ID " + row.id));
    [["실제 외관검사", row.truth, vision.products[row.id].reason], ["텍스트 모델", row.s, "점수 " + score(row.ss)], ["이미지 모델", row.v, "점수 " + score(row.vs)]].forEach(([label, fail, sub]) => {
      const line = element("div", "case-result");
      line.append(element("span", "", label), element("strong", fail ? "badge-fail" : "badge-pass", fail ? "불량" : "양품"), element("small", "", sub));
      detail.append(line);
    });
    $("case-detail").replaceChildren(plate, detail);
  }
  function moveCase(offset) {
    if (!caseRows.length) return;
    const i = caseRows.findIndex(r => r.id === state.caseId);
    state.caseId = caseRows[(i + offset + caseRows.length) % caseRows.length].id;
    renderProducts();
  }
  function sampleOptions(preselect) {
    const filtered = rows.filter(samples[state.sampleFilter][1]);
    const previous = $("sample-id").value;
    options($("sample-filter"), Object.fromEntries(Object.entries(samples).map(([key, [name, f]]) => [key, name + " · " + rows.filter(f).length + "개"])));
    $("sample-filter").value = state.sampleFilter;
    $("sample-id").replaceChildren(...filtered.map(r => new Option(displayId(r.id), r.id)));
    const preferred = filtered.find(r => r.id === preselect) || filtered.find(r => r.id === previous) ||
      (state.sampleFilter === "text" && filtered.find(r => r.truth)) || filtered[0];
    $("sample-id").value = preferred ? preferred.id : "";
    $("sample-id").disabled = $("load-sample").disabled = !filtered.length;
  }
  function readSample() {
    const id = $("sample-id").value;
    if (!id || !sensor.products[id]) return;
    state.raw = sensor.products[id].slice();
    state.sampleId = id; state.edited = false; state.reveal = false;
    drawSliders(); drawPrediction();
  }
  function filled() { return window.RG3Fill(pipeline(), state.raw); }
  function readingText(n) { return Number(n).toLocaleString("ko-KR", {maximumFractionDigits: 4}); }
  function renderNumber(bar, output, f, value, missing) {
    bar.setAttribute("aria-valuetext", readingText(value) + " " + f.unit + (missing ? " 대치" : ""));
    output.replaceChildren(document.createTextNode(readingText(value) + " "), element("small", "", f.unit));
    if (missing) output.append(element("span", "imputed-mark", "대치"));
  }
  function drawSliders() {
    const values = filled(), groups = new Map();
    sensor.features.forEach((f, i) => {
      if (!groups.has(f.group)) {
        const section = element("section", "slider-group");
        section.append(element("h3", "", f.group));
        groups.set(f.group, section);
      }
      const box = element("div", "slider-row"), lab = element("label", "", f.label);
      const bar = element("input"); bar.id = "sensor-" + i; bar.type = "range"; lab.htmlFor = bar.id;
      const v = Number(values[i]), min = Math.min(f.min, v), max = Math.max(f.max, v);
      bar.min = min; bar.max = max === min ? min + 1e-6 : max; bar.value = v; bar.step = "any"; bar.value = v; bar.disabled = max === min;
      const out = element("output"); out.htmlFor = bar.id;
      renderNumber(bar, out, f, v, state.raw[i] == null);
      bar.addEventListener("input", () => {
        state.raw[i] = Number(bar.value); state.edited = true; state.reveal = false;
        renderNumber(bar, out, f, state.raw[i], false);
        const updated = filled();
        state.raw.forEach((raw, j) => {
          if (raw == null) {
            const input = $("sensor-" + j);
            input.min = Math.min(Number(input.min), updated[j]); input.max = Math.max(Number(input.max), updated[j]);
            input.value = updated[j];
            renderNumber(input, input.nextElementSibling, sensor.features[j], updated[j], true);
          }
        });
        drawPrediction();
      });
      box.append(lab, bar, out); groups.get(f.group).append(box);
    });
    $("sliders").replaceChildren(...groups.values());
  }
  function drawPrediction() {
    const result = window.RG3Predict(pipeline(), state.raw);
    const threshold = Number(sr().threshold);
    $("prediction-card").dataset.outcome = result.fail ? "fail" : "pass";
    $("live-state").textContent = result.fail ? "불량 · FAIL" : "양품 · PASS";
    $("live-score").textContent = score(result.score, 4); $("live-threshold").textContent = score(threshold, 4);
    $("live-fill").style.width = 100 * result.score + "%";
    $("threshold-mark").style.left = 100 * threshold + "%";
    const canReveal = Boolean(state.sampleId) && !state.edited;
    $("reveal").disabled = !canReveal; $("reveal").hidden = state.reveal && canReveal;
    $("sample-status").textContent = state.edited ? "가상 조건 · 측정값 수정됨" : state.sampleId ? displayId(state.sampleId) + " · 시험 제품" : "가상 조건 · 측정값 중앙값";
    const truth = $("sample-truth"); truth.hidden = !state.reveal || !canReveal; truth.replaceChildren();
    if (!truth.hidden) {
      const r = rows.find(row => row.id === state.sampleId);
      const label = r.truth ? "불량 · " + vision.products[r.id].reason : "양품";
      truth.append(photo(r.id), element("strong", r.truth ? "badge-fail" : "badge-pass", label));
    }
  }
  function renderInput() {
    sampleOptions(state.sampleId);
    if (!state.raw && $("sample-id").value) { readSample(); return; }
    if (!state.raw) state.raw = sensor.features.map(f => Number(f.median));
    drawSliders(); drawPrediction();
  }
  function renderPage() {
    const {view, mode} = state;
    const image = view === "image";
    const paired = view === "analysis";
    document.querySelectorAll("[data-view]").forEach(a => {
      if (a.dataset.view === view) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    });
    document.querySelectorAll("[data-mode]").forEach(b => b.setAttribute("aria-pressed", b.dataset.mode === mode));
    $("page-title").textContent = titles[view];
    $("mode-tabs").hidden = view !== "text";
    $("imputer-field").hidden = $("model-field").hidden = image;
    $("image-model-field").hidden = !image && !paired;
    const scope = searchScope(view), search = selections[scope];
    $("select-best").textContent = "전체 " + search.n + "조합 · 최고 " + (paired ? "평균 AP" : "AP");
    $("select-best").title = search.rule;
    const apNote = $("ap-selection-note");
    apNote.hidden = selectedByAP !== scope;
    if (!apNote.hidden) {
      const tv = sr().ap, iv = vr().ap;
      apNote.textContent = paired ? "학습 검증 AP  ·  텍스트 " + tv.toFixed(4) + "  +  이미지 " + iv.toFixed(4) +
        "  →  동일 가중 평균 " + ((tv + iv) / 2).toFixed(4) + "  ·  동일 추출 방식의 전체 " + search.n + "쌍 중 1위" :
        "학습 검증 AP " + (image ? iv : tv).toFixed(4) + "  ·  전체 " + search.n + "개 조합 중 1위";
    }
    $("performance-page").hidden = !(image || (view === "text" && mode === "performance"));
    $("predict-page").hidden = !(view === "text" && mode === "predict");
    $("analysis-page").hidden = view !== "analysis";
    $("line-page").hidden = view !== "line";
    if (!$("performance-page").hidden) renderModels();
    if (!$("predict-page").hidden) renderInput();
    if (view === "analysis") {
      window.RG3Analysis.render({sensorRun: sr(), imageRun: vr(), displayId});
      if ($("case-evidence").open) renderProducts();
    }
    window.RG3Rationale?.render({split: state.split, sensorRun: sr(), imageRun: vr(), selectedByAP});
    window.RG3Line?.setContext({active: view === "line", pipeline: pipeline(), run: sr(), split: state.split});
  }
  function routeHash() {
    const hash = location.hash.slice(1);
    return hash === "evaluation" || hash === "products" ? "analysis" : hash;
  }
  function setRoute() {
    const previousHash = location.hash.slice(1);
    const hash = routeHash();
    if (hash !== previousHash) history.replaceState(history.state, "", "#" + hash);
    if (hash !== "analysis") state.caseOutcome = null;
    const openCases = hash === "analysis" && (Boolean(state.caseOutcome) || previousHash === "products");
    if (openCases) {
      document.querySelectorAll("#model-analysis details[open]").forEach(detail => { detail.open = false; });
    }
    $("case-evidence").open = openCases;
    state.view = Object.hasOwn(titles, hash) ? hash : "text";
    if (hash === "simulate") state.mode = "predict";
    renderPage();
    if (openCases && state.caseOutcome) {
      const filter = $("case-filters").querySelector("[data-outcome-filter]");
      filter?.focus({preventScroll:true});
      filter?.scrollIntoView({block:"center"});
    }
  }
  function init() {
    if (!sensor?.runs?.length || !vision?.runs?.length || !window.RG3Predict) throw Error("실험 결과 또는 예측 모듈을 읽을 수 없습니다.");
    numbers = new Map(Object.keys(vision.products).sort().map((id, i) => [id, i + 1]));
    options($("imputer"), imputers); options($("split"), splits); options($("sensor-model"), textModels);
    options($("vision-model"), imageModels);
    [["imputer", "imputer"], ["split", "split"], ["sensor-model", "model"], ["vision-model", "image"]].forEach(([id, key]) => {
      $(id).addEventListener("change", event => {selectedByAP = null; state[key] = event.target.value; chooseCondition();});
    });
    bindTabs($("metric-tabs"), tab => { state.metric = tab.dataset.metric; renderScores(); });
    bindTabs($("score-view-tabs"), tab => {
      state.scoreView = tab.dataset.scoreView;
      const textMode = state.view === "text";
      renderScoreDetail(textMode, textMode ? sr() : vr());
    });
    $("select-best").addEventListener("click", () => {selectBest(state.view, true); chooseCondition();});
    $("case-evidence").addEventListener("toggle", () => {
      if (state.view === "analysis" && $("case-evidence").open) renderProducts();
    });
    $("case-id").addEventListener("change", e => {state.caseId = e.target.value; renderProducts();});
    $("case-prev").addEventListener("click", () => moveCase(-1)); $("case-next").addEventListener("click", () => moveCase(1));
    $("sample-filter").addEventListener("change", e => {
      state.sampleFilter = e.target.value; sampleOptions();
      if ($("sample-id").value) readSample();
      else {state.sampleId = null; state.edited = false; state.reveal = false; state.raw = sensor.features.map(f => Number(f.median)); drawSliders(); drawPrediction();}
    });
    $("load-sample").addEventListener("click", readSample);
    $("reveal").addEventListener("click", () => {state.reveal = true; drawPrediction();});
    document.querySelectorAll("[data-mode]").forEach(b => b.addEventListener("click", () => {state.mode = b.dataset.mode; renderPage();}));
    window.addEventListener("hashchange", setRoute);
    const initialView = routeHash();
    if (initialView === "image") selectBest("image", false);
    else if (initialView === "analysis") selectBest("analysis", false);
    else selectBest("text", false);
    // Start with the strongest companion for this cohort until the presenter picks another one.
    if (initialView === "image") {
      const t = topAP(sensor.runs.filter(r => r.split === state.split));
      state.imputer = t.imputer; state.model = t.model;
    } else if (initialView !== "analysis") {
      state.image = topAP(vision.runs.filter(r => r.split === state.split)).model;
    }
    const requested = new URLSearchParams(location.search);
    for (const [param,key,allowed] of [["imputer","imputer",imputers],["split","split",splits],["text","model",textModels],["image","image",imageModels]]) {
      const value = requested.get(param);
      if (value && Object.hasOwn(allowed,value)) state[key] = value;
    }
    conditionValues(); updatePairs();
    $("workspace").hidden = false; $("load-status").hidden = true; setRoute();
  }
  try { init(); } catch (error) {
    console.error(error); $("workspace").hidden = true;
    $("load-status").hidden = false; $("load-status").textContent = "결과를 열 수 없습니다. " + error.message;
  }
})();
