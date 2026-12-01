(() => {
  "use strict";
  const categories = [
    ["both", "함께 검출"],
    ["text", "텍스트만 검출"],
    ["image", "이미지만 검출"],
    ["miss", "모두 미검출"]
  ];
  const descriptions = {
    detected: "실제 불량을 불량으로 맞힌 수",
    missed: "실제 불량을 양품으로 놓친 수",
    goodCorrect: "실제 양품을 양품으로 맞힌 수",
    alarms: "실제 양품에 불량 경보를 낸 수",
    recall: "실제 불량 중 검출한 비율",
    precision: "불량으로 예측한 제품 중 실제 불량 비율",
    f1: "정밀도와 재현율의 조화평균",
    accuracy: "전체 제품 중 맞힌 비율"
  };
  function element(tag, css, content) {
    const item = document.createElement(tag);
    if (css) item.className = css;
    if (content !== undefined) item.textContent = content;
    return item;
  }
  function percentage(value) {
    return Number.isFinite(value) ? (100 * value).toFixed(1) + "%" : "—";
  }
  function summarize(rows) {
    const groups = {both:0, text:0, image:0, miss:0};
    for (const row of rows) {
      if (row.truth) {
        const group = row.s ? (row.v ? "both" : "text") : (row.v ? "image" : "miss");
        groups[group]++;
      }
    }
    const defects = Object.values(groups).reduce((sum,n)=>sum+n,0);
    return {groups, defects};
  }
  function measures(tp,fp,defects,goods) {
    const fn = defects - tp;
    const f1Denom = 2 * tp + fp + fn;
    return {
      detected: tp, missed: fn, goodCorrect: goods-fp, alarms: fp, recall: tp / defects,
      precision: tp / (tp + fp), f1: f1Denom ? 2 * tp / f1Denom : NaN,
      accuracy: (tp + goods - fp) / (defects + goods)
    };
  }
  function cohortLine(total,defects,splitLabel) {
    const header=element("header","ev-cohort");
    const title=element("h2","","같은 시험 제품 ");
    title.append(element("b","",total), "개");
    const info=element("p","ev-cohort-info");
    info.append(element("span","",splitLabel), element("span","","양품 "+(total-defects)+"개"),
      element("span","ev-bad","불량 "+defects+"개 ("+percentage(defects/total)+")"));
    header.append(title,info);
    return header;
  }
  function matchPanel(groups,defects) {
    const panel=element("section","ev-match");
    const heading=element("h3","","이미지가 잡은 불량을 텍스트도 잡았나?");
    const imageHits=groups.both+groups.image;
    const result=element("div","ev-result");
    result.append(element("strong","ev-match-number",groups.both), element("span","ev-slash","/"),
      element("b","ev-image-number",imageHits), element("span","ev-result-unit","개"));
    const explanation=imageHits
      ? "이미지 모델이 찾은 실제 불량 "+imageHits+"개 중 텍스트 모델도 "+groups.both+"개를 검출함."
      : "이미지 모델이 찾은 실제 불량이 0개여서 공동 검출 비율을 계산할 수 없음.";
    const annotation=element("p","ev-explain",explanation);
    const figure=element("figure","ev-breakdown");
    figure.append(element("figcaption","","실제 불량 "+defects+"개의 검출 결과"));
    const units=element("div","ev-units");
    units.setAttribute("aria-hidden","true");
    const legend=element("ul","ev-legend");
    for (const [cls,label] of categories) {
      for(let i=0;i<groups[cls];i++) {
        const unit=element("i","ev-unit ev-"+cls);
        unit.title=label;
        units.append(unit);
      }
      const line=element("li","");
      line.append(element("i","ev-dot ev-"+cls),element("span","",label),
        element("b","",groups[cls]+"개"));
      legend.append(line);
    }
    figure.append(units,legend);
    panel.append(heading,result,annotation,figure);
    return panel;
  }
  const labels = window.RG3Flow.outcomeLabels;
  const countMetrics = [
    ["detected",labels.tp],["missed",labels.fn],["goodCorrect",labels.tn],["alarms",labels.fp]
  ];
  const metricNames = [...countMetrics,
    ["recall","재현율"],["precision","정밀도"],["f1","F1"],["accuracy","정확도"]
  ];
  const modelNames = {dt:"결정나무",rf:"랜덤포레스트",mlp:"MLP",cnn:"CNN"};
  let mobileMetricGroup = "counts";
  let comparisonMode = "chart";

  function statsForRun(run) {
    let defects = 0, tp = 0, fp = 0;
    run.truth.forEach((truth,i) => {
      if (truth) { defects++; tp+=Number(run.pred[i]); }
      else fp+=Number(run.pred[i]);
    });
    return measures(tp,fp,defects,run.truth.length-defects);
  }

  function plotHeader() {
    const chart=element("table","ev-plot");
    chart.setAttribute("aria-label","모델별 불량 검출률과 양품 오경보율. 각 막대의 축은 0%부터 100%입니다.");
    const head=chart.createTHead().insertRow();
    const who=element("th","","모델"); who.scope="col"; head.append(who);
    for(const [metric,description] of [["불량 검출률","검출 / 실제 불량"],["양품 오경보율","오경보 / 실제 양품"]]) {
      const th=element("th","");th.scope="col";
      th.append(element("strong","",metric),element("small","",description));
      const scale=element("div","ev-axis"); scale.setAttribute("aria-hidden","true");
      for(const tick of ["0","50","100%"]) scale.append(element("span","",tick));
      th.append(scale);head.append(th);
    }
    chart.createTBody();return chart;
  }

  function plotRate(row, key, numerator, denominator) {
    const td=row.insertCell(), ratio=numerator/denominator;
    td.dataset.evRate=key;
    const caption=element("div","ev-rate-label");
    caption.append(element("b","",percentage(ratio)),element("span","",numerator+"/"+denominator+"개"));
    const track=element("div","ev-track"),bar=element("i","");
    track.setAttribute("aria-hidden","true");
    bar.style.width=(denominator?ratio*100:0)+"%";track.append(bar);
    td.append(caption,track);
  }

  function modelTable(sensorRun,imageRun) {
    const area=element("section","ev-performance");
    const header=element("div","ev-table-heading");
    header.append(element("h3","","같은 조건의 5개 모델 비교"),element("span","ev-selected-key","현재 선택한 모델"));
    const switcher=element("div","ev-display");
    switcher.setAttribute("role","group"); switcher.setAttribute("aria-label","모델 성능 비교 방식");
    const viewControls=[["chart","그래프"],["table","성능표"]].map(([key,label])=>{
      const b=element("button","",label); b.type="button"; b.dataset.evDisplay=key;
      b.addEventListener("click",()=>{comparisonMode=key;syncDisplay();});
      switcher.append(b); return b;
    });
    const modes=element("div","ev-table-modes");
    modes.setAttribute("role","group"); modes.setAttribute("aria-label","표시할 성능 지표");
    const tabs=[["counts","판정 건수"],["rates","분류 지표"]].map(([key,name])=>{
      const b=element("button","",name); b.type="button"; b.dataset.evGroup=key;
      b.addEventListener("click",() => {mobileMetricGroup=key; syncMode();});
      modes.append(b); return b;
    });
    function syncMode() {
      area.dataset.evGroup=mobileMetricGroup;
      tabs.forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.evGroup===mobileMetricGroup)));
    }
    syncMode();
    const chart=plotHeader();
    const table=element("table","ev-table");
    table.setAttribute("aria-label","같은 시험 제품에 대한 텍스트 세 모델·이미지 두 모델의 성능 비교");
    const head=table.createTHead().insertRow();
    const name=element("th","","모델"); name.scope="col"; head.append(name);
    metricNames.forEach(([key,label], index) => {
      const th=element("th",index<countMetrics.length?"ev-count-col":"ev-rate-col",label);
      th.scope="col";th.title=descriptions[key];head.append(th);
    });
    const body=table.createTBody();
    const candidates=[
      ["text",window.RG3_SENSOR.runs.filter(r=>r.split===sensorRun.split&&r.imputer===sensorRun.imputer),sensorRun],
      ["image",window.RG3_VISION.runs.filter(r=>r.split===imageRun.split),imageRun]
    ];
    for(const [kind,runs,selected] of candidates) {
      const type=kind==="text"?"텍스트":"이미지";
      for(const run of runs) {
        const tr=body.insertRow(), stats=statsForRun(run);
        tr.dataset.evModel=kind+"-"+run.model;
        const active=run.model===selected.model;
        tr.className=kind==="text"?"ev-t-row":"ev-i-row";
        if(active) tr.classList.add("ev-selected");
        const label=modelNames[run.model]||run.model;
        const th=element("th","ev-model");
        th.scope="row";th.setAttribute("aria-label",type+" 모델 "+label+(active?" · 현재 선택":""));
        th.append(element("span","ev-kind",type),element("strong","",label));tr.append(th);
        const plotRow=chart.tBodies[0].insertRow();
        plotRow.dataset.evPlotModel=kind+"-"+run.model;
        plotRow.className=tr.className;
        plotRow.append(th.cloneNode(true));
        const defects=stats.detected+stats.missed;
        plotRate(plotRow,"recall",stats.detected,defects);
        plotRate(plotRow,"falseAlarm",stats.alarms,run.truth.length-defects);
        metricNames.forEach(([key],index) => {
          const td=tr.insertCell(), count=index<countMetrics.length, value=stats[key];
          td.className=count?"ev-count-col":"ev-rate-col";
          td.dataset.evMetric=key;
          const output=count?value+"개":key==="f1"?(Number.isFinite(value)?value.toFixed(3):"—"):percentage(value);
          td.textContent=output;
        });
      }
    }
    const details=element("details","ev-help");
    details.append(element("summary","","지표 뜻 보기"));
    const dl=element("dl","");
    for(const [key,label] of metricNames) {
      const block=element("div","");
      block.append(element("dt","",label),element("dd","",descriptions[key]));dl.append(block);
    }
    function syncDisplay() {
      const showChart=comparisonMode==="chart";
      viewControls.forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.evDisplay===comparisonMode)));
      chart.hidden=!showChart; table.hidden=showChart; modes.hidden=showChart;
    }
    syncDisplay();
    details.append(dl);area.append(header,switcher,chart,modes,table,details);return area;
  }
  function render({rows,sensorRun,imageRun,splitLabel}) {
    const host=document.getElementById("evaluation-overview");
    if (!host) return;
    const {groups,defects}=summarize(rows);
    const shell=element("div","ev-shell");
    const panels=element("div","ev-panels");
    panels.append(matchPanel(groups,defects),modelTable(sensorRun,imageRun));
    shell.append(cohortLine(rows.length,defects,splitLabel),panels);
    const helpOpen=Boolean(host.querySelector(".ev-help[open]"));
    host.replaceChildren(shell);
    if (helpOpen) host.querySelector(".ev-help").open=true;
  }
  window.RG3Evaluation={render};
})();
