(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const node = (tag, className, text) => {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text != null) element.textContent = text;
    return element;
  };
  const sensor = window.RG3_SENSOR;
  const vision = window.RG3_VISION;
  const imputers = {mean:"평균값", median:"중앙값", tree:"결정나무", linear:"선형회귀"};
  const splits = {random:"단순임의추출", systematic:"계통추출", stratified:"층화추출"};
  const sensorNames = {dt:"결정나무", rf:"랜덤포레스트", mlp:"MLP"};
  const imageNames = {mlp:"이미지 MLP", cnn:"2D CNN"};
  const metrics = {detected:"불량 검출 수", recall:"재현율", precision:"정밀도", f1:"F1", accuracy:"정확도"};
  const state = {
    imputer:"mean", split:"random", model:"dt", image:"cnn", metric:"detected", view:"compare",
    caseGroup:null, caseId:null, sampleId:null, sampleEdited:false, reveal:false, raw:null
  };
  let rows = [], caseRows = [], numbers = new Map();
  function options(select, values) {
    select.replaceChildren(...Object.entries(values).map(([value, text]) => new Option(text, value)));
  }
  function scoreText(value) { return Number.isFinite(Number(value)) ? Number(value).toFixed(3) : "—"; }
  function decisionScore(value) {
    const number=Number(value);
    if(!Number.isFinite(number))return "—";
    if(number===0 || number===1)return String(number);
    return number < .001 ? number.toExponential(2) : number.toFixed(4);
  }
  function percent(numerator, denominator) { return denominator ? (100 * numerator / denominator).toFixed(1) + "%" : "—"; }
  function numeric(x) { return x != null && Number.isFinite(Number(x)); }
  function asset(id) { return vision.products[id] || {}; }
  function displayId(id) { return "제품 " + String(numbers.get(id) || 0).padStart(3,"0"); }
  function sr() { return sensor.runs.find(r => r.split === state.split && r.model === state.model && r.imputer === state.imputer); }
  function vr() { return vision.runs.find(r => r.split === state.split && r.model === state.image); }
  function selectedPipeline() { return sensor.models[[state.imputer,state.split,state.model].join("|")]; }
  function counts(run) {
    const result = {tp:0, fp:0, fn:0, tn:0};
    run.truth.forEach((actual, i) => {
      const key = Number(actual) ? (Number(run.pred[i]) ? "tp" : "fn") : (Number(run.pred[i]) ? "fp" : "tn");
      result[key]++;
    });
    return result;
  }
  function metric(run) {
    const {tp,fp,fn,tn} = counts(run);
    if (state.metric === "detected") return {text:tp+" / "+(tp+fn), rate:tp/(tp+fn || 1)};
    const [n,d] = {recall:[tp,tp+fn],precision:[tp,tp+fp],f1:[2*tp,2*tp+fp+fn],accuracy:[tp+tn,tp+tn+fp+fn]}[state.metric];
    return {text: state.metric === "f1" ? (d ? (n/d).toFixed(3) : "—") : percent(n,d), rate:d ? n/d : 0};
  }
  function makeButton(label, value, callback, active) {
    const button = node("button", "", value);
    button.type = "button"; button.setAttribute("aria-label", label);
    if (active != null) button.setAttribute("aria-pressed", String(active));
    button.addEventListener("click", callback);
    return button;
  }
  function drawTable(container, headings, bodyRows) {
    const table = node("table","model-table");
    const head = table.createTHead().insertRow();
    headings.forEach(text => {const th = node("th", "", text); th.scope="col"; head.append(th);});
    const body = table.createTBody();
    for (const [label, cells] of bodyRows) {
      const tr = body.insertRow(), th = node("th", "", label); th.scope="row";tr.append(th);
      for (const button of cells) tr.insertCell().append(button);
    }
    container.replaceChildren(table);
  }
  function updatePairs() {
    const sensorRun = sr(), imageRun = vr();
    if (!sensorRun || !imageRun) throw Error("선택한 실험 결과가 없습니다.");
    const indices = new Map(imageRun.ids.map((id, i) => [id,i]));
    if (sensorRun.ids.length !== indices.size || new Set(sensorRun.ids).size !== sensorRun.ids.length) throw Error("제품 ID 구성이 일치하지 않습니다.");
    rows = sensorRun.ids.map((id,i) => {
      const j=indices.get(id), truth=Number(sensorRun.truth[i]);
      if (j == null || truth !== Number(imageRun.truth[j])) throw Error("센서와 이미지 시험 제품이 일치하지 않습니다.");
      return {id, truth, s:Number(sensorRun.pred[i]), v:Number(imageRun.pred[j]), ss:sensorRun.scores[i], vs:imageRun.scores[j]};
    });
  }
  function syncControls() {
    $("imputer").value=state.imputer; $("split").value=state.split; $("sensor-model").value=state.model;
    $("vision-model").value=state.image; $("metric").value=state.metric;
  }
  function renderSummary() {
    const s=counts(sr()), v=counts(vr()), bad=s.tp+s.fn;
    $("tested-n").textContent=rows.length; $("test-classes").textContent="양품 "+(s.fp+s.tn)+" · 불량 "+bad;
    $("sensor-tp").textContent=s.tp; $("sensor-fp").textContent="양품 오경보 "+s.fp+"개";
    $("vision-tp").textContent=v.tp; $("vision-fp").textContent="양품 오경보 "+v.fp+"개";
    const both=rows.filter(row=>row.truth && row.s && row.v).length;
    $("both-tp").textContent=both;
    document.querySelectorAll(".bad-den").forEach(el=>el.textContent="/ "+bad);
    $("result-sentence").textContent="실제 불량 "+bad+"개 중 센서가 "+s.tp+"개를 사전 검출했습니다. 이미지가 검출한 "+v.tp+"개 중 센서도 잡은 제품은 "+both+"개입니다.";
    $("matrix-split").textContent=splits[state.split]+" · "+metrics[state.metric];
  }
  function renderMatrix() {
    const body=Object.entries(imputers).map(([im, label])=>[label,Object.entries(sensorNames).map(([model, name])=>{
      const run=sensor.runs.find(r=>r.split===state.split && r.model===model && r.imputer===im);
      const m=metric(run);
      const b=makeButton(label+" · "+name+" · "+metrics[state.metric]+" "+m.text,m.text,
        ()=>{ state.imputer=im;state.model=model;updateSelection(); }, im===state.imputer && model===state.model);
      b.style.setProperty("--heat","hsl(214 80% "+(96-Math.min(m.rate,1)*15)+"%)");
      return b;
    })]);
    drawTable($("sensor-matrix"),["결측치 처리",...Object.values(sensorNames)],body);
    const list=node("div","vision-list");
    Object.entries(imageNames).forEach(([model,name])=>{
      const r=vision.runs.find(v=>v.model===model && v.split===state.split);
      const m=metric(r);
      const b=makeButton(name+" · "+metrics[state.metric]+" "+m.text,"",()=>{state.image=model;updateSelection();},state.image===model);
      b.className="vision-choice";b.append(node("span","",name),node("b","",m.text));list.append(b);
    });
    $("vision-matrix").replaceChildren(list);
    $("cv-note").textContent="선택 모델의 학습 3겹 검증 AP · 센서 "+scoreText(sr().ap)+" / 이미지 "+scoreText(vr().ap);
  }
  function confusionSpec(type) {
    if (type === "paired") return {
      heads:["센서 / 이미지","이미지 정상","이미지 불량"], r:["센서 정상","센서 불량"],
      label:(i,j)=>[["모두 놓침","이미지만 검출"],["센서만 검출","함께 검출"]][i][j],
      filter:(row,i,j)=>row.truth===1&&row.s===i&&row.v===j
    };
    const key=type==="sensor"?"s":"v";const name=type==="sensor"?"센서":"이미지";
    return {heads:["실제 / 예측","예측 양품","예측 불량"], r:["실제 양품","실제 불량"],
      label:(i,j)=>name+" · "+[["양품 정답","양품 오경보"],["불량 미검출","불량 검출"]][i][j],
      filter:(row,i,j)=>row.truth===i && row[key]===j};
  }
  function renderConfusions() {
    const band=node("div","detection-band");
    const key=node("div","band-key");
    const grouped=[[1,1,"함께 검출","both"],[1,0,"센서만 검출","sensor-only"],[0,1,"이미지만 검출","image-only"],[0,0,"모두 놓침","neither"]];
    for(const [i,j,label,style] of grouped){
      const n=rows.filter(r=>r.truth===1&&r.s===i&&r.v===j).length;
      if(n){const seg=node("span",style);seg.style.flex=String(n);seg.title=label+" "+n+"개";band.append(seg);}
      const item=node("span");item.append(node("i",style),document.createTextNode(label+" "+n+"개"));key.append(item);
    }
    $("paired-bars").replaceChildren(band,key);
    for (const type of ["sensor","vision","paired"]) {
      const spec=confusionSpec(type);
      const body=spec.r.map((rowName,i)=>[rowName, [0,1].map(j=>{
        const n=rows.filter(r=>spec.filter(r,i,j)).length, k=[type,i,j].join("|");
        const b=makeButton(spec.label(i,j)+" "+n+"개",String(n),()=>setCaseGroup(k,true),null);
        b.className=[(i===1&&j===1)?"hit":((type==="paired" ? i===0&&j===0 : i!==j)?"miss":""),state.caseGroup===k?"active":""].join(" ");
        b.setAttribute("aria-pressed",String(state.caseGroup===k));
        return b;
      })]);
      drawTable($(type+"-conf"),spec.heads,body);
    }
  }
  function pairLabel(flag) { return flag ? "불량 (Fail)" : "양품 (Pass)"; }
  function makePhoto(id, alt) {
    const image=node("img"); image.src=asset(id).image || ""; image.alt=alt || "가상 검사 이미지";
    image.loading="lazy"; image.decoding="async"; return image;
  }
  function setCaseGroup(group, scroll) {
    state.caseGroup=group;state.caseId=null;renderConfusions();renderCases();
    if (scroll) $("cases").scrollIntoView({behavior:matchMedia("(prefers-reduced-motion: reduce)").matches?"instant":"smooth",block:"center"});
  }
  function renderCases() {
    if (state.caseGroup) {
      const [type,i,j]=state.caseGroup.split("|"), spec=confusionSpec(type);
      caseRows=rows.filter(r=>spec.filter(r,Number(i),Number(j)));
      $("case-filter").textContent=spec.label(Number(i),Number(j))+" · "+caseRows.length+"개";
    } else {caseRows=rows.slice();$("case-filter").textContent="전체 시험 제품 · "+rows.length+"개";}
    if (!caseRows.some(r=>r.id===state.caseId)) state.caseId=caseRows[0]?.id??null;
    $("case-id").replaceChildren(...caseRows.map(r=>new Option(displayId(r.id),r.id)));
    $("case-id").value=state.caseId??"";
    $("case-id").disabled=!caseRows.length;
    $("case-prev").disabled=caseRows.length<2;
    $("case-next").disabled=caseRows.length<2;
    const row=caseRows.find(r=>r.id===state.caseId);
    if (!row) { $("case-detail").replaceChildren(node("p","empty","이 조건에 해당하는 시험 제품은 0개입니다."));return;}
    const wrap=node("div","case-content refreshed"), info=node("div","case-info");
    const photo=makePhoto(row.id,displayId(row.id)+"의 가상 검사 이미지");
    info.append(node("h3","",displayId(row.id)),node("span","id-text","ID "+row.id));
    const readings=node("div","case-list");
    for (const [type,flag,detail] of [["실제 검사",row.truth,asset(row.id).reason||pairLabel(row.truth)],["센서 예측",row.s,"점수 "+scoreText(row.ss)],["이미지 예측",row.v,"점수 "+scoreText(row.vs)]]) {
      const item=node("div");item.append(node("small","",type),node("strong",flag?"is-fail":"is-pass",pairLabel(flag)),node("small","",detail));readings.append(item);
    }
    info.append(readings);wrap.append(photo,info);$("case-detail").replaceChildren(wrap);
  }
  function moveCase(steps) {
    if(!caseRows.length)return;
    const i=caseRows.findIndex(r=>r.id===state.caseId);
    state.caseId=caseRows[(i+steps+caseRows.length)%caseRows.length].id;renderCases();
  }
  function renderCompare() {
    renderSummary();renderMatrix();renderConfusions();renderCases();
  }
  function resetSim() {
    state.sampleId=null;state.sampleEdited=false;state.reveal=false;
    state.raw=sensor.features.map(f=>Number(f.median));
  }
  function setView(view) {
    state.view=view;
    const simulation=view==="simulate";
    document.querySelectorAll("[data-view]").forEach(b=>{
      if(b.dataset.view===view)b.setAttribute("aria-current","page");else b.removeAttribute("aria-current");
    });
    $("compare-page").hidden=simulation;$("simulate-page").hidden=!simulation;$("image-model-field").hidden=simulation;
    $("page-title").textContent=simulation?"센서 조건으로 합불 예측":"공정·외관 모델 성능 비교";
    $("page-description").textContent=simulation?"사출 사이클 종료 시점의 센서값으로 외관검사 전 결과를 예측합니다.":"같은 제품에서 공정 센서와 외관 이미지가 검출한 불량을 대조합니다.";
    if(simulation) renderSim(); else renderCompare();
    const current=simulation?$("simulate-page"):$("compare-page");
    current.classList.remove("refreshed");void current.offsetWidth;current.classList.add("refreshed");
  }
  function changePage(view) {
    if (view===state.view)return;
    location.hash=view;
  }
  function updateSelection() {
    syncControls();updatePairs();state.caseGroup=null;state.caseId=null;
    if(state.sampleId&&!rows.some(r=>r.id===state.sampleId))resetSim();
    if(state.view==="compare")renderCompare();else renderSim();
  }
  function selectByValidation() {
    const top = runs => runs.filter(r=>r.split===state.split).reduce((best,r)=>!best||r.ap>best.ap?r:best,null);
    const bestSensor=top(sensor.runs), bestImage=top(vision.runs);
    state.imputer=bestSensor.imputer;state.model=bestSensor.model;state.image=bestImage.model;
  }
  function setSimSample() {
    const id=$("sample-id").value, raw=sensor.products[id];
    if (!Array.isArray(raw))return;
    state.raw=raw.slice();state.sampleId=id;state.sampleEdited=false;state.reveal=false;
    renderSim();
  }
  function imputed() {
    const pipe=selectedPipeline();
    return typeof window.RG3Fill==="function" ? window.RG3Fill(pipe,state.raw) : state.raw.map((x,i)=> numeric(x)?x:sensor.features[i].median);
  }
  function sensorValue(v) { return Number(v).toLocaleString("ko-KR",{maximumFractionDigits:4}); }
  function renderSliders() {
    const filled=imputed(), parent=$("sliders");
    const groups=new Map();
    sensor.features.forEach((feature,i)=>{
      const group=feature.group||"공정 센서";
      if(!groups.has(group)){
        const box=node("section","slider-group");box.append(node("h3","",group));groups.set(group,box);
      }
      const row=node("div","slider-row"), lab=node("label","",feature.label||feature.key);
      const id="sensor-"+i;
      const bar=node("input");bar.type="range";bar.id=id;lab.htmlFor=id;bar.dataset.sensor=feature.key;
      const value=Number(filled[i]);const min=Math.min(Number(feature.min),value), max=Math.max(Number(feature.max),value);
      bar.min=String(min);bar.max=String(max===min?min+1e-6:max);
      bar.step="any";bar.value=String(value);bar.disabled=max===min;
      const out=node("output");out.htmlFor=id;
      const writeValue=(n,missing)=>{
        out.replaceChildren(document.createTextNode(sensorValue(n)+" "),node("small","",feature.unit||""));
        if(missing) out.append(node("span","was-missing","대치"));
        bar.setAttribute("aria-valuetext",sensorValue(n)+" "+(feature.unit||"")+(missing?" 대치값":""));
      };
      writeValue(value,state.raw[i]==null);
      bar.addEventListener("input",()=>{
        state.raw[i]=Number(bar.value);state.sampleEdited=true;state.reveal=false;
        writeValue(bar.value,false);
        const refreshed=imputed();
        state.raw.forEach((raw,j)=>{
          if(raw==null && j!==i){
            const other=$("sensor-"+j);
            other.value=String(refreshed[j]);
            other.setAttribute("aria-valuetext",sensorValue(refreshed[j])+" "+(sensor.features[j].unit||"")+" 대치값");
            other.nextElementSibling.replaceChildren(document.createTextNode(sensorValue(refreshed[j])+" "),node("small","",sensor.features[j].unit||""),node("span","was-missing","대치"));
          }
        });
        renderPrediction();
      });
      row.append(lab,bar,out);groups.get(group).append(row);
    });
    parent.replaceChildren(...groups.values());
  }
  function renderPrediction() {
    const pipeline=selectedPipeline(), result=window.RG3Predict(pipeline,state.raw);
    const threshold=Number(sr().threshold);
    $("live-state").textContent=result.fail?"불량 · FAIL":"양품 · PASS";
    $("live-model").textContent=imputers[state.imputer]+" 대치 · "+sensorNames[state.model];
    $("live-score").textContent=decisionScore(result.score);$("live-threshold").textContent=decisionScore(threshold);
    $("live-fill").style.width=(100*Number(result.score))+"%";
    $("threshold-mark").style.left=(100*threshold)+"%";
    const canReveal=Boolean(state.sampleId && !state.sampleEdited);
    $("reveal").disabled=!canReveal;$("reveal").hidden=Boolean(state.reveal&&canReveal);
    $("sample-status").textContent=canReveal ? displayId(state.sampleId)+"의 원래 시험 조건으로 예측했습니다." :
      (state.sampleEdited?"수정한 가상 조건입니다. 원래 검사 결과는 시험 제품을 다시 불러오면 확인할 수 있습니다.":"시험 제품을 불러오면 예측 후 실제 검사 결과를 확인할 수 있습니다.");
    const truth=$("sample-truth");truth.hidden=!state.reveal || !canReveal;truth.replaceChildren();
    if(!truth.hidden){
      const row=rows.find(r=>r.id===state.sampleId);
      truth.append(makePhoto(row.id,displayId(row.id)+" 외관 이미지"),node("strong",row.truth?"is-fail":"is-pass",pairLabel(row.truth)+" · "+(asset(row.id).reason||"검사 기록")));
    }
  }
  function renderSim() {
    if(!state.raw)resetSim();
    const previous=$("sample-id").value;
    $("sample-id").replaceChildren(...rows.map(r=>new Option(displayId(r.id),r.id)));
    if(rows.some(r=>r.id===previous))$("sample-id").value=previous;
    renderSliders();renderPrediction();
  }
  function init() {
    if(!sensor?.runs?.length||!vision?.runs?.length||typeof window.RG3Predict!=="function"){
      throw Error("실험 결과 파일을 읽을 수 없습니다. 배포 폴더의 data와 inference.js를 확인하세요.");
    }
    numbers=new Map(Object.keys(vision.products).sort().map((id,i)=>[id,i+1]));
    options($("imputer"),imputers);options($("split"),splits);options($("sensor-model"),sensorNames);
    options($("vision-model"),imageNames);options($("metric"),metrics);
    [["imputer","imputer"],["split","split"],["sensor-model","model"],["vision-model","image"]].forEach(([id,key])=>{
      $(id).addEventListener("change",e=>{state[key]=e.target.value;updateSelection();});
    });
    $("metric").addEventListener("change",e=>{state.metric=e.target.value;renderMatrix();$("matrix-split").textContent=splits[state.split]+" · "+metrics[state.metric];});
    $("show-all").addEventListener("click",()=>setCaseGroup(null,false));
    $("case-prev").addEventListener("click",()=>moveCase(-1));$("case-next").addEventListener("click",()=>moveCase(1));
    $("case-id").addEventListener("change",e=>{state.caseId=e.target.value;renderCases();});
    $("load-sample").addEventListener("click",setSimSample);
    $("select-best").addEventListener("click",()=>{selectByValidation();updateSelection();});
    $("reveal").addEventListener("click",()=>{state.reveal=true;renderPrediction();});
    window.addEventListener("hashchange",()=>setView(location.hash==="#simulate"?"simulate":"compare"));
    document.querySelectorAll("[data-view]").forEach(b=>b.addEventListener("click",()=>changePage(b.dataset.view)));
    selectByValidation();syncControls();updatePairs();resetSim();
    const heroId=Object.keys(vision.products).sort().find(id=>vision.products[id].image);
    if(heroId){$("hero-image").src=asset(heroId).image;$("hero-image").hidden=false;}
    $("workspace").hidden=false;$("load-status").hidden=true;
    setView(location.hash==="#simulate"?"simulate":"compare");
  }
  try{init();}catch(e){console.error(e);$("workspace").hidden=true;$("load-status").hidden=false;$("load-status").textContent="결과를 열 수 없습니다. "+e.message;}
})();
