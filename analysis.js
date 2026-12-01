(() => {
  "use strict";
  const sections = [
    ["types", null, "모델 선정 근거와 시험 결과 보기"],
    ["limits", "모델의 한계점 및 성능 개선 방안 제시", "현재 모델 개선안과 오토인코더 실험 보기"]
  ];

  function finding([key, heading, detailLabel], content) {
    const titleId = heading ? "ia-title-"+key : "ia-paired-question";
    const answer = '<div class="ia-answer">'+content.answer+'</div>';
    const body = heading
      ? '<div class="ia-main"><h2 id="'+titleId+'">'+heading+'</h2>'+answer+'</div>'
      : answer;
    return '<section class="ia-finding ia-'+key+'" aria-labelledby="'+titleId+'">'+body+
      '<details data-evidence="'+key+'"><summary>'+detailLabel+'</summary><div class="ia-evidence">'+content.evidence+'</div></details></section>';
  }

  function conditionSelectors(kind, label, choices) {
    const buttons=Object.entries(choices).map(([key,name])=>
      '<button type="button" aria-pressed="false" data-factor-control="'+kind+'" data-factor-value="'+key+'">'+name+'</button>').join('');
    return '<div role="group" aria-label="'+label+'" data-condition-group="'+kind+'"><span>'+label+'</span><div>'+buttons+'</div></div>';
  }

  function modelSelectors(models) {
    const groups=["text","image"].map(kind=>{
      const label=kind==="text"?"텍스트":"이미지";
      const buttons=Object.entries(models[kind]).map(([key,name])=>
        '<button type="button" aria-pressed="false" data-factor-kind="'+kind+'" data-factor-model="'+key+'" aria-label="'+label+' '+name+' 분석">'+name+'</button>').join('');
      return '<div role="group" aria-label="'+label+' 모델"><span>'+label+'</span><div>'+buttons+'</div></div>';
    });
    return '<aside class="ia-selector" aria-label="분석할 모델 선택"><h2 id="ia-title-factors">주요 영향 변수 및 오차 발생 원인 검토</h2>'+
      '<div class="ia-model-picks">'+groups.join("")+'</div><div class="ia-model-picks ia-condition-picks">'+
      conditionSelectors("imputer","결측치 처리",models.imputers)+conditionSelectors("split","추출 방식",models.splits)+'</div></aside>';
  }

  function render({sensorRun, imageRun, evidence, factorKind, models}) {
    const root = document.getElementById("model-analysis");
    if (!root.firstElementChild) {
      root.innerHTML = '<div class="ia-findings">'+
        finding(sections[0], window.RG3Cases.overview())+
        finding(sections[1], window.RG3Explain.overviewLimits())+
        '<section class="ia-finding ia-factors" aria-labelledby="ia-title-factors">'+modelSelectors(models)+
        '<div class="ia-answer" aria-live="polite"></div></section></div>';
    }
    const factors = root.querySelector(".ia-factors");
    const key = [sensorRun.split, sensorRun.imputer, sensorRun.model, imageRun.model, factorKind].join("|");
    if (factors.dataset.condition !== key) {
      factors.dataset.kind=factorKind;
      const active=factorKind==="text"?sensorRun.model:imageRun.model;
      factors.querySelectorAll("[data-factor-model]").forEach(btn=>{
        btn.setAttribute("aria-pressed",btn.dataset.factorKind===factorKind && btn.dataset.factorModel===active);
      });
      factors.querySelectorAll("[data-factor-control]").forEach(btn=>{
        btn.setAttribute("aria-pressed",btn.dataset.factorValue===sensorRun[btn.dataset.factorControl]);
      });
      renderFactors(factors, sensorRun, imageRun, factorKind);
      factors.dataset.condition = key;
    }
    root.querySelectorAll("details").forEach(el => {el.open = el.dataset.evidence === evidence;});
  }

  function renderFactors(card, sensorRun, imageRun, factorKind) {
    const analysis = window.RG3_ANALYSIS;
    const model = analysis.runs[[sensorRun.imputer,sensorRun.split,sensorRun.model].join("|")];
    const image = analysis.runs[["image",imageRun.split,imageRun.model].join("|")];
    const args = {sensorRun, imageRun, model, image};
    const text = factorKind==="text";
    const content = text ? window.RG3Explain.textFactors(args) : window.RG3Explain.imageFactors(args);
    card.querySelector(".ia-answer").innerHTML = content.answer;
  }
  window.RG3Analysis = {render, evidenceKeys: [...sections.map(([key]) => key), "products"]};
})();

