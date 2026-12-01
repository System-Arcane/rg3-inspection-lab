(() => {
  "use strict";
  const splits = {
    random: ["단순임의추출", "제품 ID를 무작위로 나눠, 별도 조건 없이 표본을 뽑았을 때의 기준 성능을 확인합니다. 불량 수는 뽑힌 표본에 따라 달라집니다."],
    systematic: ["계통추출", "생산 시각 순서로 정렬한 뒤 일정 간격으로 시험 제품을 뽑습니다. 생산 전반을 고르게 포함하지만 생산 주기와 추출 간격이 겹치면 특정 조건이 몰릴 수 있습니다."],
    stratified: ["층화추출", "양품과 불량을 각각 학습·시험으로 나눠 전체 불량 비율을 두 집단에 가깝게 유지합니다. 불량이 적은 이번 데이터에서 분할에 따른 표본 수 변동을 줄여 줍니다."]
  };
  const textModels = {
    dt:["결정나무", "온도·압력 같은 공정값을 조건별로 나눠 양불을 구분합니다. 어떤 측정값의 경계에서 판정이 바뀌는지 살펴보기 위해 포함했습니다."],
    rf:["랜덤포레스트", "서로 다른 표본과 변수로 학습한 결정나무 100개의 출력을 평균합니다. 하나의 나무가 소수의 제품에 민감하게 반응하는 문제를 줄이는지 비교합니다."],
    mlp:["MLP", "24개 공정 측정값을 함께 입력해 숨은 층에서 비선형 조합을 학습합니다. 여러 센서 조건이 겹칠 때 드러나는 불량 징후를 포착하는지 확인합니다."]
  };
  const imageModels = {
    mlp:["MLP","같은 크기로 맞춘 사진의 RGB 값을 한 줄로 펼쳐 학습합니다. 정렬된 제품 사진의 픽셀 조합만으로 어디까지 구분할 수 있는지 확인하는 기준 모델입니다."],
    cnn:["CNN","작은 필터를 사진 전체에 이동시키며 가장자리·표면 무늬 같은 국소 특징을 학습합니다. 몰딩 끝단의 형상이나 가스 자국처럼 일부 영역에 나타나는 패턴을 구분하는지 확인합니다."]
  };
  const imps = {mean:"평균값",median:"중앙값",tree:"결정나무",linear:"선형회귀"};
  const tabs = {split:"추출 방식",text:"텍스트 모델",image:"이미지 모델",tools:"구현 도구"};
  let context, dialog, tab = "split";
  const format = value => value.toFixed(4);
  const rank = (scores, value) => 1 + scores.filter(s => s > value).length;
  const prevalence = (n, total) => n + " / " + total + " (" + (100*n/total).toFixed(1) + "%)";

  function splitPanel() {
    const {split,sensorRun,imageRun} = context;
    const sensor = window.RG3_SENSOR.runs, vision = window.RG3_VISION.runs;
    const {total,fail} = window.RG3_ANALYSIS.overview;
    const scores = sensor.flatMap(t => vision.filter(v=>v.split===t.split).map(v=>(t.ap+v.ap)/2));
    const average = (sensorRun.ap + imageRun.ap)/2;
    const lines=Object.entries(splits).map(([key,[name]]) => {
      const run=sensor.find(r=>r.split===key);
      const n=run.truth.length, bad=run.truth.filter(Boolean).length;
      return '<tr'+(key===split?' class="why-chosen"':'')+'><th scope="row">'+name+'</th><td>'+prevalence(fail-bad,total-n)+'</td><td>'+prevalence(bad,n)+'</td></tr>';
    }).join("");
    return '<h3>'+splits[split][0]+'</h3><p>'+splits[split][1]+'</p>'+
      '<table><caption>불량 수 / 제품 수 · 전체 불량률 '+(100*fail/total).toFixed(1)+'%</caption><thead><tr><th scope="col">추출 방식</th><th scope="col">학습</th><th scope="col">시험</th></tr></thead><tbody>'+lines+'</tbody></table>'+
      '<div class="why-foot"><strong>두 모델의 공동 선택</strong><span>같은 시험 ID를 쓰는 72쌍의 검증 AP를 두 모델에 절반씩 가중해 비교합니다. 현재 평균은 '+format(average)+' · '+rank(scores,average)+'위입니다.</span></div>';
  }

  function modelPanel() {
    const {split,sensorRun,imageRun} = context;
    const isText = tab==="text";
    const run = isText?sensorRun:imageRun;
    const runs = (isText?window.RG3_SENSOR:window.RG3_VISION).runs;
    const [name,reason]=(isText?textModels:imageModels)[run.model];
    const subset = runs.filter(r=>r.split===split), top=runs.reduce((a,b)=>a.ap>=b.ap?a:b);
    const nameOf = r=>splits[r.split][0]+" · "+(isText?imps[r.imputer]+" 대치 · ":"")+(isText?textModels:imageModels)[r.model][0];
    const localRank=rank(subset.map(r=>r.ap),run.ap), allRank=rank(runs.map(r=>r.ap),run.ap);
    return '<h3>'+name+'</h3><p>'+reason+'</p><div class="why-scores"><div><small>현재 검증 AP</small><b>'+format(run.ap)+'</b></div><div><small>'+splits[split][0]+' 안에서</small><b>'+localRank+'위 <em>/ '+subset.length+'</em></b></div><div><small>모든 추출 방식에서</small><b>'+allRank+'위 <em>/ '+runs.length+'</em></b></div></div>'+
      '<div class="why-foot"><strong>전체 최고 검증 AP</strong><span>'+nameOf(top)+' · '+format(top.ap)+'</span></div><p class="why-metric">AP(평균 정밀도)는 불량을 높은 점수에 얼마나 잘 모았는지 평가합니다. 순위는 학습 데이터 내부 3겹 검증으로 정했습니다.</p>';
  }

  function implementationPanel() {
    return '<h3>어떤 라이브러리로 학습했나?</h3><table class="why-tools"><thead><tr><th>모델</th><th>라이브러리</th><th>파이썬 구현</th></tr></thead><tbody>'+
      '<tr><th>텍스트 결정나무</th><td>scikit-learn</td><td><code>DecisionTreeClassifier</code></td></tr>'+
      '<tr><th>텍스트 랜덤포레스트</th><td>scikit-learn</td><td><code>RandomForestClassifier</code> · 나무 100개</td></tr>'+
      '<tr><th>텍스트 MLP</th><td>PyTorch</td><td><code>nn.Linear</code> · Adam</td></tr>'+
      '<tr><th>이미지 MLP</th><td>PyTorch</td><td><code>nn.Flatten</code>, <code>nn.Linear</code> · AdamW</td></tr>'+
      '<tr><th>이미지 CNN</th><td>PyTorch</td><td><code>nn.Conv2d</code>, 풀링 · AdamW</td></tr></tbody></table>'+
      '<p class="why-library-note"><strong>신경망 손실함수</strong>　세 신경망 모두 양불 분류용 <code>BCEWithLogitsLoss</code>를 사용했습니다.</p>'+
      '<p class="why-library-note"><strong>결측치 처리용 결정나무</strong>　빈 측정값은 <code>DecisionTreeRegressor</code>로 예측했습니다.</p>';
  }
  function paint() {
    const button = id=>document.getElementById("why-tab-"+id);
    const panel = document.getElementById("why-panel");
    for (const id of Object.keys(tabs)) {
      button(id).setAttribute("aria-selected",String(id===tab));
      button(id).tabIndex=id===tab?0:-1;
    }
    panel.setAttribute("aria-labelledby","why-tab-"+tab);
    panel.innerHTML= tab==="split" ? splitPanel() : tab==="tools" ? implementationPanel() : modelPanel();
    const rule = {text:"텍스트 36개 조합 중 검증 AP 1위", image:"이미지 6개 조합 중 검증 AP 1위", pair:"두 모델 72쌍 중 평균 검증 AP 1위"}[context.selectedByAP];
    const source = dialog.querySelector(".why-origin");
    source.hidden = !rule;
    source.textContent = rule ? "자동 선택 · "+rule : "";
  }

  function init() {
    dialog=document.getElementById("method-dialog");
    const trigger=document.getElementById("selection-why");
    if(!dialog||!trigger) return false;
    dialog.setAttribute("aria-labelledby","method-rationale-title");
    dialog.innerHTML='<div class="why-header"><h2 id="method-rationale-title">선정 근거</h2><button type="button" class="why-close" aria-label="선정 근거 닫기">닫기</button></div><p class="why-origin" hidden></p><div class="why-tabs" role="tablist" aria-label="근거 유형">'+
      Object.entries(tabs).map(([id,label])=>'<button type="button" id="why-tab-'+id+'" data-why-tab="'+id+'" role="tab" aria-controls="why-panel">'+label+'</button>').join("")+'</div><section id="why-panel" role="tabpanel" tabindex="0"></section>';
    const close=()=>dialog.close();
    dialog.querySelector(".why-close").addEventListener("click",close);
    dialog.addEventListener("close",()=>trigger.focus({preventScroll:true}));
    dialog.addEventListener("click",event=>{
      if(event.target===dialog) {
        const box=dialog.getBoundingClientRect();
        if(event.clientX<box.left||event.clientX>box.right||event.clientY<box.top||event.clientY>box.bottom)close();
      }
    });
    const bar=dialog.querySelector(".why-tabs");
    function choose(id) {
      tab=id;paint();document.getElementById("why-tab-"+id).focus();
    }
    bar.addEventListener("click",event=>{const id=event.target.dataset.whyTab;if(id)choose(id);});
    bar.addEventListener("keydown",event=>{
      const keys=Object.keys(tabs),i=keys.indexOf(tab);
      const destination = {ArrowRight:keys[(i+1)%keys.length],ArrowLeft:keys[(i+keys.length-1)%keys.length],Home:keys[0],End:keys[keys.length-1]}[event.key];
      if(destination){event.preventDefault();choose(destination);}
    });
    trigger.addEventListener("click",()=>{
      if(!context)return;
      const view=document.querySelector('[data-view][aria-current="page"]')?.dataset.view;
      tab=view==="text"||view==="image"?view:"split";
      paint();dialog.showModal();document.getElementById("why-tab-"+tab).focus();
    });
    return true;
  }
  window.RG3Rationale={render(next){
    if(!dialog&&!init())return;
    context=next;
    if(dialog.open)paint();
  }};
})();
