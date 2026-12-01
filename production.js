/* 사출 사이클 시연. 시험 제품의 표시 순서만 시나리오에 맞춰 선택한다. */
(() => {
  "use strict";

  const phases = ["금형 닫힘", "충전", "냉각", "취출", "외관검사"];
  const duration = [500, 650, 650, 550, 850];
  const speedOptions = [1, 2, 5, 10];
  const lanes = ["양품", "불량"];
  const featureKeys = ["Barrel_Temperature_1", "Max_Injection_Pressure", "Max_Injection_Speed", "Cycle_Time"];
  const featureLabels = ["배럴 온도", "최대 사출 압력", "최대 사출 속도", "사이클 시간"];
  const modelNames = { dt: "결정나무", rf: "랜덤포레스트", mlp: "MLP" };
  const splitNames = { random: "단순임의", systematic: "계통", stratified: "층화" };
  const impNames = { mean: "평균값", median: "중앙값", tree: "결정나무", linear: "선형회귀" };

  // Parallel projection keeps every unit and the traveling molding on the same drawing plane.
  function drawMachine() {
    const project = (x,y,z) => [64+x+y*.60,294-x*.247+y*.40-z*.91];
    const points = coords => coords.map(p => project(...p).map(n=>n.toFixed(1)).join(",")).join(" ");
    const faces = {
      base:["#102333","#0b1523","#182334","#395064"],
      violet:["#353148","#211e36","#30263f","#9081b9"],
      steel:["#314357","#1c293b","#263444","#7e94ac"],
      teal:["#22444b","#142b36","#1e3942","#74bcca"],
      dark:["#162331","#101a28","#122331","#415469"],
      signal:["#407a7a","#234953","#1f5860","#79e3e9"]
    };
    function poly(coords, fill, stroke, width=1) {
      return '<polygon points="'+points(coords)+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+width+'"/>';
    }
    function wire(coords,color,width=1,extra="") {
      return '<polyline points="'+points(coords)+'" fill="none" stroke="'+color+'" stroke-width="'+width+'" '+extra+'/>';
    }
    function box(x,y,z,w,d,h,material) {
      const [top,side,end,edge] = faces[material], X=x+w,Y=y+d,Z=z+h;
      return poly([[x,y,Z],[X,y,Z],[X,Y,Z],[x,Y,Z]],top,edge)+
        poly([[X,Y,Z],[x,Y,Z],[x,Y,z],[X,Y,z]],side,edge)+
        poly([[x,y,Z],[x,Y,Z],[x,Y,z],[x,y,z]],end,edge);
    }
    function tube(x,end,y,z,r,material) {
      const palette = faces[material], ring=(at,steps=20) => Array.from({length:steps},(_,i)=>{
        const a=i*Math.PI*2/steps;
        return [at,y+r*Math.cos(a),z+r*Math.sin(a)];
      });
      // The side extends between the two silhouette points of the projected circular section.
      const a=ring(x),b=ring(end);
      const cross=p=>{const [sx,sy]=project(...p);return .247*sx+sy;};
      const lo=a.indexOf(a.reduce((p,q)=>cross(p)<cross(q)?p:q));
      const hi=a.indexOf(a.reduce((p,q)=>cross(p)>cross(q)?p:q));
      return poly(b,palette[0],palette[3])+poly([a[lo],b[lo],b[hi],a[hi]],palette[1],palette[3])+
        wire([[x,y+r*.55,z+r*.81],[end,y+r*.55,z+r*.81]],palette[3],.8)+poly(a,palette[2],palette[3]);
    }
    function bolt(x,y,z,shade="#b0c5d2") {
      const [cx,cy]=project(x,y,z);
      return '<circle cx="'+cx+'" cy="'+cy+'" r="1.6" fill="'+shade+'"/>';
    }
    function callout(x,y,z,tx,ty,title,color,align="start") {
      const [cx,cy] = project(x,y,z), end=align==="end"?tx+4:tx-4;
      return '<g class="ln-annotation"><path d="M'+cx+' '+cy+' L'+cx+' '+(ty+7)+' H'+end+'" stroke="'+color+'" opacity=".68" fill="none"/><circle cx="'+cx+'" cy="'+cy+'" r="2.5" fill="'+color+'"/><text x="'+tx+'" y="'+ty+'" text-anchor="'+align+'">'+title+'</text></g>';
    }
    const parts=['<svg class="ln-machine" viewBox="0 0 892 390" role="img" aria-label="등각 사출성형도. 사출 유닛에서 수지를 주입하고 두 금형 사이에서 성형한 제품을 컨베이어로 외관검사 대기 위치에 보냅니다."><defs><filter id="ln-halo" x="-60%" y="-70%" width="220%" height="240%"><feGaussianBlur stdDeviation="3"/></filter><linearGradient id="ln-route-grad"><stop stop-color="#a991f5"/><stop offset=".55" stop-color="#73a9ef"/><stop offset="1" stop-color="#6fedeb"/></linearGradient><radialGradient id="ln-floor-glow"><stop stop-color="#17415c" stop-opacity=".72"/><stop offset="1" stop-color="#07101b" stop-opacity="0"/></radialGradient></defs>',
      '<ellipse cx="458" cy="231" rx="420" ry="152" fill="url(#ln-floor-glow)"/>'];
    // Sparse floor grid and signal route join the injection, clamping and discharge stations.
    for(let x=-30;x<=780;x+=28) parts.push(wire([[x,-55,0],[x,155,0]],"#30465c",.65,'opacity=".42"'));
    for(let y=-55;y<=155;y+=24) parts.push(wire([[-30,y,0],[782,y,0]],"#30465c",.65,'opacity=".42"'));
    const route=[[-10,128,1],[128,128,1],[147,142,1],[301,142,1],[334,117,1],[509,117,1],[537,140,1],[684,140,1],[731,105,1],[763,105,1]];
    parts.push(wire(route,"url(#ln-route-grad)",6,'opacity=".21" filter="url(#ln-halo)"'),
       wire(route,"url(#ln-route-grad)",1.7),wire(route,"#ddf7ff",2,'class="ln-signal-sweep"'));
    for (const p of [route[0],route[3],route[5],route[7],route[9]]) {const [cx,cy]=project(...p);parts.push('<circle cx="'+cx+'" cy="'+cy+'" r="3.6" fill="#9cdeed" stroke="#0b2333" stroke-width="1.5"/>');}
    // Three raised mounting pads and the molded piece's receiving conveyor.
    parts.push(box(4,2,1,289,96,10,"dark"),box(300,-5,1,195,103,10,"dark"),box(500,-5,1,221,94,9,"dark"));
    for(const x of [553,672]) for(const y of [19,59]) parts.push(box(x,y,10,6,8,36,"steel"));
    parts.push(box(490,12,44,200,58,6,"steel"));
    for(let x=503;x<686;x+=12) parts.push(wire([[x,13,51],[x,68,51]],"#51828b",1.3));
    parts.push(wire([[491,16,53],[688,16,53]],"#78bfc9",1.2),wire([[491,68,52],[690,68,52]],"#9ae6df",1.2));
    // Open portal marks the inspection queue rather than an image measurement during molding.
    parts.push(box(639,13,51,8,6,64,"teal"),box(639,62,51,8,6,64,"teal"),box(636,11,112,14,60,6,"steel"));
    parts.push(wire([[635,16,108],[635,65,108]],"#8deaf7",2.4),
      '<g class="ln-scan">'+poly([[636,17,109],[636,65,109],[636,65,53],[636,17,53]],"#48d2e4","#6ed3e6",.8)+'</g>');
    // Tie bars connect fixed and moving platens to the clamping cylinder.
    parts.push(box(304,13,11,173,69,17,"steel"),box(308,16,28,166,6,5,"violet"),box(308,71,28,166,6,5,"violet"));
    for(const y of [25,71]) parts.push(tube(311,453,y,43,2.4,"steel"),tube(311,453,y,103,2.4,"steel"));
    parts.push(tube(447,498,49,73,17,"violet"),box(442,16,30,12,67,85,"steel"));
    parts.push('<g class="ln-slide">',box(376,19,33,10,61,78,"steel"),box(354,24,41,22,50,65,"violet"),
      wire([[354,26,47],[354,70,47],[354,70,101],[354,26,101],[354,26,47]],"#c4a1ee",1.4),
      tube(389,434,50,73,6,"steel"));
    for(const y of [28,67]) for(const z of [46,99]) parts.push(bolt(354,y,z));parts.push('</g>');
    parts.push(box(309,17,30,12,65,84,"steel"),box(321,24,41,22,50,65,"violet"),
      wire([[343,25,103],[343,74,103],[343,74,41]],"#c0a5f9",1.5),
      '<g class="ln-cavity">'+wire([[342,29,60],[342,40,64],[342,57,85],[342,67,88]],"#e7adfb",4)+'</g>');
    // Injection motor and a cutaway barrel with a helical screw and heater zones.
    parts.push(box(23,19,11,239,64,15,"dark"),box(31,21,26,49,49,49,"steel"));
    for(let x=35;x<77;x+=6) parts.push(wire([[x,22,76],[x,69,76],[x,69,29]],"#8495ac",1.05));
    for(const x of [103,235]) parts.push(box(x,32,25,12,35,34,"steel"));
    parts.push(tube(76,276,50,72,14,"steel"), tube(276,292,50,72,10,"teal"),tube(292,311,50,72,4,"teal"));
    const helix=[];for (let n=0;n<=140;n++) {const a=n/140*2*Math.PI*10;helix.push([89+n*1.26,51+8.5*Math.cos(a),73+8.5*Math.sin(a)]);}
    parts.push('<g class="ln-screw">'+wire(helix,"#97bfe1",1.65)+'</g>');
    for(const x of [86,125,166,208,248,270]) parts.push(tube(x,x+3,50,72,14.4,"violet"));
    parts.push('<g class="ln-resin">'+wire([[265,51,74],[308,51,74]],"#72efff",3)+'</g>');
    // Faceted hopper, with resin visible through the open rim.
    const mouth=[[105,25,147],[150,25,147],[150,71,147],[105,71,147]], neck=[[123,44,96],[133,44,96],[133,54,96],[123,54,96]];
    parts.push(box(123,44,86,10,10,11,"steel"),poly([mouth[2],mouth[3],neck[3],neck[2]],"#244353","#9ac2c9"),
      poly([mouth[3],mouth[0],neck[0],neck[3]],"#1d2c41","#859fae"),poly(mouth,"#182937","#bccedf",1.4),
      poly([[109,31,146],[146,31,146],[146,66,146],[109,66,146]],"#315c5c","#519fa3",1));
    for(let i=0;i<18;i++){const x=112+(i%5)*7,y=34+Math.floor(i/5)*8;parts.push(bolt(x,y,147,i%3===0?"#7ec7bd":"#568487"));}
    // Front-side chute takes ejected trim onto the downstream conveyor.
    parts.push(poly([[347,57,47],[359,75,32],[408,82,32],[508,53,52],[508,36,52],[410,64,32],[362,58,32],[352,44,47]],"#213c4a","#78a6b8",1),
      wire([[351,48,48],[365,63,35],[410,68,35],[506,38,54]],"#8acacf",1.2));
    const trim = [[0,0,0],[6,-2,2],[19,0,2],[35,4,0],[42,6,0]];
    parts.push('<g class="ln-trim"><g transform="translate(-64,-294)">'+wire(trim,"#77e8ff",4)+wire(trim,"#e1ffff",1.2)+'</g></g>');
    parts.push(callout(136,35,148,167,71,"사출 유닛","#a497d6"),
      callout(340,24,104,440,58,"금형","#b99cf0"),
      callout(649,13,117,780,29,"검사 대기","#79d8dd"),
      callout(490,66,53,606,305,"제품 이송","#79c0d8"));
    parts.push("</svg>");
    return parts.join("");
  }
  const machine = drawMachine();


  let mount, ctx = null, active = false, playing = false, timer = null;
  let phase = -1, total = 0, alerts = 0, normalCount = 0, issueCount = 0, recovered = false, fault = false;
  let pools = [[], []], cursor = [0, 0], record = null, history = [], indices = [], phaseEnds = 0, remaining = 0;
  let requestedRate = 1, scheduledRate = 1, reviewingFail = false;
  const get = selector => mount.querySelector(selector);
  const put = (selector, value) => { get(selector).textContent = value; };

  function setup() {
    mount = document.getElementById("production-line");
    if (!mount || mount.dataset.ready) return;
    mount.dataset.ready = "true";
    mount.innerHTML = '<div class="ln-grid"><div class="ln-stage" data-phase="idle"><div class="ln-stage-head"><div><span class="ln-caption">사출성형 · RG3 RH</span><h2>사출 라인</h2></div><div class="ln-indicators"><div class="ln-status" role="status"><i></i><span data-ln-status>대기</span></div><small class="ln-rate-note" data-ln-rate role="status" hidden></small></div></div>' +
      machine + '<div class="ln-stages" aria-label="사출 공정 단계">' + phases.map((name, i) => '<span data-ln-step="'+i+'"><i></i>'+name+'</span>').join("")+'</div>' +
      '<div class="ln-controls"><button type="button" class="ln-primary" data-ln-control><span aria-hidden="true">▶</span> 가동 시작</button><button type="button" data-ln-act disabled>조치 취하기</button><label class="ln-speed">배속 <select data-ln-speed>'+speedOptions.map(rate => '<option value="'+rate+'">'+rate+'×</option>').join('')+'</select></label><button type="button" data-ln-reset disabled>초기화</button></div></div>' +
      '<aside class="ln-output" data-outcome="none"><div class="ln-panel-head"><h3>텍스트 모델 예측</h3><span data-ln-seq>대기</span></div><div class="ln-result" data-ln-result>—</div><p data-ln-current>첫 제품 대기 중</p>' +
      '<div class="ln-inspection" role="status"><small>가상 외관검사 <span data-ln-product></span></small><strong data-ln-inspection>검사 대기</strong><span data-ln-agreement></span></div>' +
      '<div class="ln-score-history"><div><span>최근 불량 점수</span><small><i></i>판정 기준</small></div><svg data-ln-chart viewBox="0 0 228 59" role="img" aria-label="최대 여섯 제품의 실제 모델 출력 점수"></svg></div><div class="ln-counter"><div><small>생산 수</small><b data-ln-total>0</b></div><div><small>불량 예측</small><b data-ln-alerts>0</b></div></div><div class="ln-model-info"><span data-ln-model></span><small data-ln-imputer></small><small data-ln-split></small></div></aside></div>' +
      '<section class="ln-reads"><h3>제품별 측정값</h3><div class="ln-channels">'+featureLabels.map((name,i)=>'<div><small>'+name+'</small><b data-ln-value="'+i+'">—</b><span data-ln-unit="'+i+'"></span><svg class="ln-trace" viewBox="0 0 126 23" aria-hidden="true"><path d="M1 20h124" class="ln-baseline"/><path data-ln-trace="'+i+'"/></svg></div>').join("")+'</div></section>' +
      '<div class="ln-history-head"><h3>최근 생산 기록</h3><span>최근 6개</span></div><div class="ln-history" data-ln-history></div>' +
      '<p class="ln-disclosure">시연은 이상 구간에서 불량 예측 사례를, 조치 후에는 양품 예측 사례를 우선 재생합니다. 가상 외관검사 결과는 같은 시험 제품의 검사 기록입니다.</p><p class="ln-limit" data-ln-limit hidden></p>';
    get("[data-ln-control]").addEventListener("click", () => playing ? pause() : play());
    get("[data-ln-act]").addEventListener("click", intervene);
    get("[data-ln-reset]").addEventListener("click", reset);
    try {
      const saved = Number(localStorage.getItem("rg3.line.speed"));
      if (speedOptions.includes(saved)) requestedRate = saved;
    } catch { /* 로컬 HTML에서도 현재 세션의 배속을 사용할 수 있다. */ }
    const control = get("[data-ln-speed]");
    control.value = String(requestedRate);
    control.addEventListener("change", () => {
      const next = Number(control.value);
      if (!speedOptions.includes(next)) return;
      requestedRate = next;
      try { localStorage.setItem("rg3.line.speed", String(next)); } catch { /* 저장소 접근이 제한된 환경 */ }
      updateTiming();
    });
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
    recovered = false; fault = false; reviewingFail = false; record = null; history = []; cursor = [0, 0]; remaining = 0;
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
      // Show an actual defect and a false alarm early if the selected model produced both.
      const alarms = pools[1];
      const examples = [alarms.find(p=>p.truth), alarms.find(p=>!p.truth)].filter(Boolean);
      pools[1] = examples.concat(alarms.filter(p=>!examples.includes(p)));
      indices = featureKeys.map(key => window.RG3_SENSOR.features.findIndex(f => f.key === key));
      put("[data-ln-model]", modelNames[ctx.run.model] || ctx.run.model);
      put("[data-ln-imputer]", "결측치 처리 : "+(impNames[ctx.run.imputer] || ctx.run.imputer));
      put("[data-ln-split]", "추출 방식 : "+(splitNames[ctx.split] || ctx.split)+"추출");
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
    const rate = effectiveRate();
    stage.dataset.rate = String(rate);
    const note = get("[data-ln-rate]");
    const message = reviewingFail ? "불량 예측 · "+rate+"×" : "";
    if (note.textContent !== message) note.textContent = message;
    note.hidden = !reviewingFail;
    // Keep the machinery and the clock at the same rate, even halfway through a stage.
    for (const animation of stage.getAnimations({subtree:true})) {
      if (animation.playbackRate !== rate) animation.playbackRate = rate;
      if (typeof CSSTransition !== "undefined" && animation instanceof CSSTransition) {
        if (!playing && animation.playState === "running") animation.pause();
        else if (playing && animation.playState === "paused") animation.play();
      }
    }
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
    const seq = get("[data-ln-seq]");
    seq.textContent = record ? "#"+String(record.n).padStart(3,"0") : "대기";
    seq.title = record ? "제품 ID "+record.id : "";
    get(".ln-output").dataset.outcome = record ? (record.fail ? "fail" : "pass") : "none";
    put("[data-ln-result]", record ? (record.fail ? "FAIL" : "PASS") : "—");
    put("[data-ln-current]", record ? "불량 점수 "+formatScore(record.score)+" · 기준 "+formatScore(ctx.run.threshold) : "첫 제품 대기 중");
    const inspected = record?.inspected;
    const reason = inspected && record.truth ? window.RG3_VISION.products[record.id].reason : "";
    get(".ln-inspection").dataset.match = inspected ? String(record.truth === Number(record.fail)) : "pending";
    put("[data-ln-product]", record ? ctx.displayId(record.id) : "");
    put("[data-ln-inspection]", inspected ? lanes[record.truth]+(reason ? " · "+reason : "") : record ? "검사 중" : "검사 대기");
    put("[data-ln-agreement]", inspected ? agreement(record) : "");
    drawScoreHistory();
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
    if (!history.length) { items.textContent = "가동하면 제품별 예측과 가상 외관검사 결과가 표시됩니다."; items.classList.add("ln-empty"); return; }
    items.classList.remove("ln-empty");
    items.replaceChildren(...history.map(r => {
      const item = document.createElement("div");
      item.className = "ln-record " + (r.fail ? "ln-fail" : "ln-pass");
      item.dataset.match = r.inspected ? String(r.truth === Number(r.fail)) : "pending";
      item.title = "제품 ID "+r.id;
      const seq = document.createElement("small"), verdict = document.createElement("b"), truth = document.createElement("span");
      seq.textContent = "#"+String(r.n).padStart(3,"0");
      verdict.textContent = r.inspected ? agreement(r) : "검사 중";
      truth.textContent = "예측 "+lanes[Number(r.fail)]+(r.inspected ? " → 검사 "+lanes[r.truth] : "");
      item.append(seq,verdict,truth); return item;
    }));
  }

  function drawScoreHistory() {
    const chart = get("[data-ln-chart]"), products = history.slice().reverse();
    const svg = (tag, attrs) => {
      const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [key,value] of Object.entries(attrs)) el.setAttribute(key, String(value));
      return el;
    };
    const height = score => 52 - 46 * Math.min(1,Math.max(0,score));
    const limit = height(ctx.run.threshold);
    const marks = [.0,.5,1].map(level=>svg("path",{d:"M3 "+height(level)+"h222",stroke:"#273446","stroke-width":.8}));
    marks.push(svg("path",{d:"M3 "+limit+"h222",stroke:"#9c8fb8","stroke-width":1,"stroke-dasharray":"3 4"}));
    const points = products.map((p,i)=>[5+(6-products.length+i)*43,height(p.score)]);
    if(points.length) marks.push(svg("polyline",{points:points.map(p=>p.join(",")).join(" "),stroke:"#8acbea",fill:"none","stroke-width":1.7}));
    products.forEach((p,i)=>{
      const dot = svg("circle",{cx:points[i][0],cy:points[i][1],r:i===products.length-1?3.6:2.6,fill:p.fail?"#ffb48d":"#66e6fa"});
      const title = svg("title",{}); title.textContent="#"+p.n+" · "+formatScore(p.score);
      dot.append(title); marks.push(dot);
    });
    chart.replaceChildren(...marks);
  }

  function formatScore(x) {
    if (x===0 || x===1) return String(x);
    return x>0 && x<.001 ? x.toExponential(1) : x.toFixed(3);
  }

  function agreement(product) {
    return lanes[product.truth]+(product.truth===Number(product.fail) ? " 정답" : " 오답");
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
    record = { id:sample.id, truth:sample.truth, raw, score:result.score, fail:result.fail, n:total, inspected:false };
    reviewingFail = Boolean(result.fail);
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

  function effectiveRate() {
    return reviewingFail ? Math.min(1, requestedRate / 2) : requestedRate;
  }

  function unfinishedStage() {
    return Math.max(0, phaseEnds - performance.now()) * scheduledRate;
  }

  function updateTiming() {
    if (playing) schedule(unfinishedStage());
    showStage();
  }

  function schedule(simulatedMs) {
    stopTimer();
    scheduledRate = effectiveRate();
    const delay = simulatedMs / scheduledRate;
    phaseEnds = performance.now() + delay;
    timer = setTimeout(() => {
      timer = null;
      if (!playing || !active || document.hidden) { pause(); return; }
      if (phase===phases.length-1) {
        record.inspected = true;
        nextCycle();
        paint();
      } else {
        phase++;
        if (phase===phases.length-1) { chooseProduct(); paint(); } else showStage();
      }
      schedule(duration[phase]);
    },delay);
  }

  function play() {
    if (!active || !ctx || document.hidden || playing) return;
    playing = true;
    if (phase<0) { nextCycle(); remaining = duration[phase]; }
    showStage();
    schedule(remaining);
    remaining = 0;
  }

  function pause() {
    if (!playing) return;
    remaining = unfinishedStage();
    stopTimer(); playing = false; showStage();
  }

  function intervene() {
    if (!playing || !fault) return;
    fault = false; normalCount = 0; issueCount = 0; recovered = true;
    reviewingFail = false;
    updateTiming();
  }

  window.RG3Line = {setContext};
})();
