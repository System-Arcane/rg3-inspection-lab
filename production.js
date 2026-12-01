/* 사출 사이클 시연. 시험 제품의 표시 순서만 시나리오에 맞춰 선택한다. */
(() => {
  "use strict";

  const phases = ["금형 닫힘", "충전", "냉각", "취출"];
  const duration = [500, 650, 650, 550];
  const lanes = ["양품", "불량"];
  const featureKeys = ["Barrel_Temperature_1", "Max_Injection_Pressure", "Max_Injection_Speed", "Cycle_Time"];
  const featureLabels = ["배럴 온도", "최대 사출 압력", "최대 사출 속도", "사이클 시간"];
  const modelNames = { dt: "결정나무", rf: "랜덤포레스트", mlp: "MLP" };
  const splitNames = { random: "단순임의", systematic: "계통", stratified: "층화" };
  const impNames = { mean: "평균값", median: "중앙값", tree: "결정나무", linear: "선형회귀" };

  // The moving platen is to the right of the fixed platen. The screw feeds resin from the left.
  const machine = '<svg class="ln-machine" viewBox="0 0 740 250" role="img" aria-label="호퍼, 스크루, 금형, 취출구를 거쳐 제품이 나오는 사출성형기 단면 모식도">' +
    '<defs><pattern id="ln-crosshatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(42)"><path d="M0 0v7" stroke="#3c5263" stroke-width="1.4"/></pattern><pattern id="ln-screen" width="16" height="16" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r=".8" fill="#344950"/></pattern><linearGradient id="ln-steel" x2="0" y2="1"><stop stop-color="#566e79"/><stop offset=".34" stop-color="#354955"/><stop offset="1" stop-color="#21333d"/></linearGradient><linearGradient id="ln-melt"><stop stop-color="#19897d"/><stop offset="1" stop-color="#83f5ca"/></linearGradient></defs>' +
    '<rect width="740" height="250" fill="url(#ln-screen)"/>' +
    '<g fill="none" stroke="#455c64" stroke-width="1"><path d="M32 189H708M32 151h676" stroke-dasharray="3 7"/><path d="M158 51V31h-48M409 69V38h-35M594 167v55h52"/><g fill="#c7d2d2" stroke="none" font-size="11" font-family="sans-serif"><text x="75" y="34">호퍼</text><text x="333" y="41">금형</text><text x="651" y="226">제품 배출</text></g></g>' +
    '<g stroke="#92a5aa" stroke-width="1.5" stroke-linejoin="round"><path d="M48 180h506l-7 15H55z" fill="#344850"/><path d="M56 195h491v9H56z" fill="#25333b"/><path d="M91 204v12h26l4-12m354 0 4 12h26v-12" fill="#23343b"/>' +
    '<g fill="url(#ln-steel)"><path d="M54 106h57v70H54z"/><path d="M49 118h9v42h-9z"/><path d="M75 104v-6h22v8m-24 69v5h26v-5"/><rect x="112" y="119" width="172" height="38" rx="3"/></g>' +
    '<path d="M130 60h60l-21 43v15h-17v-15z" fill="url(#ln-steel)"/><path d="M131 68h55l-16 32h-17z" fill="#62b9a9" opacity=".68"/><path d="M127 58h65v5h-65z" fill="#aec5c6"/>' +
    '<g fill="#1e3740" stroke="#768d96"><path d="M119 125h161v26H119z"/><path d="M281 121h18l26 13h17v8h-17l-26 13h-18z"/><path d="M296 130h9l17 5v6l-17 6h-9z" fill="#60ac9c"/></g>' +
    '<g class="ln-screw"><path d="M118 137h155" stroke="#9fbbbb" stroke-width="4"/><path d="m126 148 9-23m6 23 9-23m6 23 9-23m6 23 9-23m6 23 9-23m6 23 9-23m6 23 9-23m6 23 9-23m6 23 9-23m6 23 9-23" stroke="#83cabd" stroke-width="3.5" fill="none"/></g>' +
    '<path d="M276 138h77" class="ln-resin" fill="none" stroke="url(#ln-melt)" stroke-width="4"/>' +
    '<path d="M330 172h173v7H330z" fill="#536a75"/><path d="M347 97h151v5H347zm0 63h151v5H347z" fill="#5e7480"/>' +
    '<path d="M341 90h16v83h-16z" fill="url(#ln-steel)"/><path d="M357 100h33v12l-8 5v26l8 7v12h-33z" fill="#526672"/><path d="M359 103h27v8l-8 5v29l8 7v7h-27z" fill="url(#ln-crosshatch)"/>' +
    '<g class="ln-platen"><path d="M404 100h33v63h-33v-13l-6-7v-25l6-7z" fill="#657983"/><path d="M406 103h27v56h-27v-9l-4-8v-23l4-7z" fill="url(#ln-crosshatch)"/><path d="M437 91h12v82h-12z" fill="url(#ln-steel)"/><path d="M449 120h35v10h-35zm0 15h35v10h-35z" fill="#657d85"/></g>' +
    '<g fill="url(#ln-steel)"><path d="M490 92h16v81h-16z"/><path d="M506 111h27l11 8v31l-11 9h-27z"/></g>' +
    '<path d="M382 118l8-5 7 5v24l-7 6-8-6z" class="ln-cavity" fill="#82e6c1" stroke="#a3f5d5"/>' +
    '<path d="M386 166h13l19 13h39l20-10h152v8H480l-19 12h-46z" fill="#425861"/>' +
    '<rect x="478" y="164" width="205" height="20" rx="10" fill="#23353d"/><g fill="#607782" stroke="#a5b6bb" stroke-width="1"><circle cx="489" cy="174" r="6"/><circle cx="671" cy="174" r="6"/></g><path d="M504 174h151" stroke-dasharray="3 6" class="ln-belt"/><path d="M517 185v21h7v-21m111 0v21h7v-21" fill="#44575f"/>' +
    '<path class="ln-piece" d="m0 0 7-5h16l11 5-2 3-10-3H9L3 3z" fill="#94f5d4" stroke="#c8f7e5" stroke-width="1.1"/>' +
    '</g><g fill="#c0d1d0"><circle cx="60" cy="111" r="2"/><circle cx="60" cy="170" r="2"/><circle cx="346" cy="95" r="1.5"/><circle cx="497" cy="96" r="1.5"/></g></svg>';

  let mount, ctx = null, active = false, playing = false, timer = null;
  let phase = -1, total = 0, alerts = 0, normalCount = 0, issueCount = 0, recovered = false, fault = false;
  let pools = [[], []], cursor = [0, 0], record = null, history = [], indices = [], phaseEnds = 0, remaining = 0;
  const get = selector => mount.querySelector(selector);
  const put = (selector, value) => { get(selector).textContent = value; };

  function setup() {
    mount = document.getElementById("production-line");
    if (!mount || mount.dataset.ready) return;
    mount.dataset.ready = "true";
    mount.innerHTML = '<div class="ln-grid"><div class="ln-stage" data-phase="idle"><div class="ln-stage-head"><div><span class="ln-caption">사출성형 · RG3 RH</span><h2>사출 라인</h2></div><div class="ln-status" role="status"><i></i><span data-ln-status>대기</span></div></div>' +
      machine + '<div class="ln-stages" aria-label="사출 공정 단계">' + phases.map((name, i) => '<span data-ln-step="'+i+'"><i></i>'+name+'</span>').join("")+'</div>' +
      '<div class="ln-controls"><button type="button" class="ln-primary" data-ln-control><span aria-hidden="true">▶</span> 가동 시작</button><button type="button" data-ln-act disabled>조치 취하기</button><button type="button" data-ln-reset disabled>초기화</button></div></div>' +
      '<aside class="ln-output" data-outcome="none"><div class="ln-panel-head"><h3>텍스트 모델 예측</h3><span data-ln-seq>대기</span></div><div class="ln-result" data-ln-result>—</div><p data-ln-current>첫 제품 대기 중</p><div class="ln-counter"><div><small>생산 수</small><b data-ln-total>0</b></div><div><small>불량 예측</small><b data-ln-alerts>0</b></div></div><div class="ln-model-info"><span data-ln-model></span><small data-ln-settings></small></div></aside></div>' +
      '<section class="ln-reads"><h3>제품별 측정값</h3><div class="ln-channels">'+featureLabels.map((name,i)=>'<div><small>'+name+'</small><b data-ln-value="'+i+'">—</b><span data-ln-unit="'+i+'"></span><svg class="ln-trace" viewBox="0 0 126 23" aria-hidden="true"><path d="M1 20h124" class="ln-baseline"/><path data-ln-trace="'+i+'"/></svg></div>').join("")+'</div></section>' +
      '<div class="ln-history-head"><h3>최근 생산 기록</h3><span>최근 6개</span></div><div class="ln-history" data-ln-history></div>' +
      '<p class="ln-disclosure">시험 제품을 재생하는 시연입니다. 이상 구간에는 불량 예측 사례를, 조치 후에는 양품 예측 사례를 우선 표시합니다.</p><p class="ln-limit" data-ln-limit hidden></p>';
    get("[data-ln-control]").addEventListener("click", () => playing ? pause() : play());
    get("[data-ln-act]").addEventListener("click", intervene);
    get("[data-ln-reset]").addEventListener("click", reset);
    document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
    window.addEventListener("pagehide", pause);
  }

  function stopTimer() {
    if (timer !== null) clearTimeout(timer);
    timer = null;
  }

  function reset() {
    stopTimer();
    playing = false; phase = -1; total = 0; alerts = 0; normalCount = 0; issueCount = 0;
    recovered = false; fault = false; record = null; history = []; cursor = [0, 0]; remaining = 0;
    paint();
  }

  function setContext(next) {
    if (!mount) setup();
    if (!mount || !next.run || !next.pipeline) return;
    const changed = !ctx || ctx.run !== next.run || ctx.pipeline !== next.pipeline;
    ctx = next;
    active = Boolean(next.active);
    if (changed) {
      pools = [[], []];
      ctx.run.ids.forEach((id,i) => pools[Number(ctx.run.pred[i])].push({id, truth:Number(ctx.run.truth[i])}));
      indices = featureKeys.map(key => window.RG3_SENSOR.features.findIndex(f => f.key === key));
      put("[data-ln-model]", modelNames[ctx.run.model] || ctx.run.model);
      put("[data-ln-settings]", (impNames[ctx.run.imputer] || ctx.run.imputer)+" 대치 · "+(splitNames[ctx.split] || ctx.split)+"추출");
      indices.forEach((idx,i) => put('[data-ln-unit="'+i+'"]', window.RG3_SENSOR.features[idx]?.unit || ""));
      const absent = pools.findIndex(pool => pool.length === 0);
      get("[data-ln-limit]").hidden = absent < 0;
      if (absent >= 0) put("[data-ln-limit]", "이 조합은 시험 제품에서 "+lanes[absent]+"을 예측한 사례가 0개입니다. 시연에는 가능한 판정만 표시합니다.");
      reset();
    } else if (!active && playing) pause();
  }

  function showStage() {
    const stage = get(".ln-stage");
    stage.dataset.phase = phase < 0 ? "idle" : String(phase);
    stage.dataset.playing = String(playing);
    stage.dataset.issue = String(fault);
    mount.querySelectorAll("[data-ln-step]").forEach((step, i) => {
      step.className = phase === i ? "current" : "";
      if (phase === i) step.setAttribute("aria-current", "step"); else step.removeAttribute("aria-current");
    });
    const label = !playing && phase>=0 ? "일시정지" : fault ? "이상 구간" : playing ? "정상 운전" : "대기";
    put("[data-ln-status]",label);
    const ctl = get("[data-ln-control]");
    ctl.innerHTML = playing ? '<span aria-hidden="true">Ⅱ</span> 일시정지' : phase>=0 ? '<span aria-hidden="true">▶</span> 이어서 가동' : '<span aria-hidden="true">▶</span> 가동 시작';
    get("[data-ln-reset]").disabled = phase<0 && total === 0;
    get("[data-ln-act]").disabled = !fault || !playing;
  }

  function paint() {
    showStage();
    if (!ctx) return;
    put("[data-ln-total]", String(total));
    put("[data-ln-alerts]", String(alerts));
    put("[data-ln-seq]", total ? "#"+String(total).padStart(3,"0") : "대기");
    get(".ln-output").dataset.outcome = record ? (record.fail ? "fail" : "pass") : "none";
    put("[data-ln-result]", record ? (record.fail ? "FAIL" : "PASS") : "—");
    put("[data-ln-current]", record ? "불량 점수 "+formatScore(record.score)+" · 기준 "+formatScore(ctx.run.threshold) : "첫 제품 대기 중");
    indices.forEach((idx, i) => {
      const v = record?.raw[idx];
      put('[data-ln-value="'+i+'"]', v != null && Number.isFinite(v) ? Number(v.toFixed(2)).toLocaleString("ko-KR") : "—");
      const sequence = history.map(r => r.raw[idx]).reverse();
      const observed = sequence.filter(Number.isFinite);
      const low = Math.min(...observed), high = Math.max(...observed);
      let connected = false;
      const points = sequence.map((v, j) => {
        if (!Number.isFinite(v)) { connected = false; return ""; }
        const x = 2+(6-sequence.length+j)*24;
        const y = high > low ? 20-(v-low)*17/(high-low) : 11;
        const cmd = connected ? "L" : "M"; connected = true;
        return cmd+x+" "+y.toFixed(1)+(cmd==="M" ? "h.1" : "");
      });
      get('[data-ln-trace="'+i+'"]').setAttribute("d",points.join(" "));
    });
    const items = get("[data-ln-history]");
    if (!history.length) { items.textContent = "가동하면 제품별 예측과 실제 양불이 표시됩니다."; items.classList.add("ln-empty"); return; }
    items.classList.remove("ln-empty");
    items.replaceChildren(...history.map(r => {
      const item = document.createElement("div");
      item.className = "ln-record " + (r.fail ? "ln-fail" : "ln-pass");
      item.title = "제품 ID "+r.id;
      const seq = document.createElement("small"), verdict = document.createElement("b"), truth = document.createElement("span");
      seq.textContent = "#"+String(r.n).padStart(3,"0");
      verdict.textContent = r.fail ? "FAIL" : "PASS";
      truth.textContent = "실제 "+lanes[r.truth];
      item.append(seq,verdict,truth); return item;
    }));
  }

  function formatScore(x) {
    if (x===0 || x===1) return String(x);
    return x>0 && x<.001 ? x.toExponential(1) : x.toFixed(3);
  }

  function chooseProduct() {
    const target = fault && issueCount % 4 !== 3 ? 1 : 0;
    const group = pools[target].length ? target : 1-target;
    const pool = pools[group];
    const sample = pool[cursor[group]++ % pool.length];
    const raw = window.RG3_SENSOR.products[sample.id];
    const result = window.RG3Predict(ctx.pipeline, raw);
    total++;
    alerts += Number(result.fail);
    record = { id:sample.id, truth:sample.truth, raw, score:result.score, fail:result.fail, n:total };
    history.unshift(record);
    if (history.length > 6) history.pop();
    if (fault) issueCount++; else normalCount++;
  }

  function nextCycle() {
    if (!fault && normalCount >= (recovered ? 8 : 3)) {
      fault = true; issueCount = 0;
    }
    phase = 0;
  }

  function schedule(delay) {
    stopTimer();
    phaseEnds = performance.now() + delay;
    timer = setTimeout(() => {
      timer = null;
      if (!playing || !active || document.hidden) { pause(); return; }
      if (phase===phases.length-1) { chooseProduct(); nextCycle(); paint(); } else { phase++; showStage(); }
      schedule(duration[phase]);
    },delay);
  }

  function play() {
    if (!active || !ctx || document.hidden || playing) return;
    playing = true;
    if (phase<0) nextCycle();
    showStage();
    schedule(remaining || duration[phase]);
    remaining = 0;
  }

  function pause() {
    if (!playing) return;
    remaining = Math.max(10, phaseEnds - performance.now());
    stopTimer(); playing = false; showStage();
  }

  function intervene() {
    if (!playing || !fault) return;
    fault = false; normalCount = 0; issueCount = 0; recovered = true;
    showStage();
  }

  window.RG3Line = {setContext};
})();
