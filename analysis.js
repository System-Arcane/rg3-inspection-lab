(() => {
  "use strict";
  const splits = {random:"단순임의", systematic:"계통", stratified:"층화"};
  const sections = [
    ["types", "성능이 우수하거나 낮은 데이터의 특성 분석", "맞힌 제품과 틀린 제품 보기"],
    ["factors", "주요 영향 변수 및 오차 발생 원인 검토", "실제 측정값과 판정 근거 보기"],
    ["limits", "모델의 한계점 및 성능 개선 방안 제시", "판정 기준과 다음 실험 보기"]
  ];

  function verdict(rows) {
    const defects = rows.filter(p => p.truth);
    const found = defects.filter(p => p.s).length;
    const imageHits = defects.filter(p => p.v);
    const both = imageHits.filter(p => p.s).length;
    const falseAlarms = rows.filter(p => !p.truth && p.s).length;
    let answer;
    if (found + falseAlarms === rows.length) {
      answer = "시험 제품 "+rows.length+"개 모두에 경보를 냈습니다. 불량 "+found+"개를 잡았지만 양품 "+falseAlarms+"개도 전부 불량으로 판정했습니다.";
    } else {
      let sensor;
      if (found===0) sensor="센서 모델은 실제 불량 "+defects.length+"개를 모두 놓쳤습니다.";
      else if (found===defects.length) sensor="센서 모델은 실제 불량 "+found+"개를 모두 찾았지만 양품 "+(rows.length-defects.length)+"개 중 "+falseAlarms+"개에도 경보를 냈습니다.";
      else sensor="미리 잡은 불량은 "+found+"개입니다. 센서 판정만으로 출하했다면 나머지 불량 "+(defects.length-found)+"개는 통과했을 것입니다.";
      let match;
      if (!imageHits.length) {
        match = "사진으로 검사한 이미지 모델은 실제 불량을 한 개도 찾지 못했습니다.";
      } else if (imageHits.length === 1) {
        const reason = window.RG3_VISION.products[imageHits[0].id].reason;
        const defectLabel = {가스:"가스 불량",미성형:"미성형 불량",초기허용불량:"초기허용불량"}[reason] || "외관 불량";
        match = !found ? "같은 제품의 사진에서는 "+defectLabel+" 1개를 찾았습니다." :
          both ? "사진에서 찾은 "+defectLabel+" 1개도 센서 경보에 포함됐습니다." :
          "사진에서 찾은 "+defectLabel+" 1개는 센서 경보에 포함되지 않았습니다.";
      } else {
        match = "이미지 모델이 잡은 "+imageHits.length+"개 중 센서 모델도 잡은 제품은 "+both+"개입니다.";
      }
      answer = sensor+" "+ match;
    }
    return '<section class="ia-verdict"><h2>센서값만으로 외관 불량을 미리 잡았나?</h2><p>'+answer+'</p></section>';
  }

  function compareSplits(sensorRun, imageRun) {
    const goodAlarmRates = window.RG3_SENSOR.runs.filter(r => r.truth.every((y,i) => !y || r.pred[i]))
      .map(r => r.pred.filter((p,i) => p && !r.truth[i]).length / r.truth.filter(y => !y).length);
    const fullDetection = goodAlarmRates.length
      ? "전체 텍스트 조합 "+window.RG3_SENSOR.runs.length+"개 중 시험 불량을 모두 잡은 조합은 "+goodAlarmRates.length+"개였습니다. 이때 가장 낮은 양품 오경보율도 "+(100*Math.min(...goodAlarmRates)).toFixed(1)+"%였습니다."
      : "전체 텍스트 조합 중 시험 불량을 모두 잡은 조합은 없었습니다.";
    const lines = Object.entries(splits).map(([key,name]) => {
      const t=window.RG3_SENSOR.runs.find(r => r.imputer === sensorRun.imputer && r.model === sensorRun.model && r.split === key);
      const v=window.RG3_VISION.runs.find(r => r.model === imageRun.model && r.split === key);
      const photoHits=new Set(v.ids.filter((id,i) => v.truth[i] && v.pred[i]));
      const textHits=t.ids.filter((id,i) => t.truth[i] && t.pred[i]);
      const matches=textHits.filter(id => photoHits.has(id)).length;
      const alarms=t.pred.filter((flag,i) => flag && !t.truth[i]).length;
      const defects=t.truth.filter(Boolean).length;
      const coverage=photoHits.size ? matches+" / "+photoHits.size : "이미지 검출 0개";
      return '<tr><th scope="row">'+name+(sensorRun.split===key?' (선택)':'')+'</th><td>'+textHits.length+' / '+defects+'</td><td>'+alarms+' / '+(t.ids.length-defects)+'</td><td>'+coverage+'</td></tr>';
    });
    return '<section data-ia-slide="시험 제품을 바꾼 결과"><h3>시험 제품을 바꿔도 같은 결과가 나올까?</h3>'+
      '<p>결측치 처리법과 모델 종류를 고정하고, 세 방식으로 제품을 나눠 각각 학습하고 평가했습니다.</p>'+
      '<table><thead><tr><th>추출 방식</th><th>센서 검출 / 실제 불량</th><th>오경보 / 실제 양품</th><th>공동 검출 / 이미지 검출</th></tr></thead><tbody>'+lines.join("")+'</tbody></table>'+
      '<p>'+fullDetection+' 추출 방식 간 시험 제품은 일부 겹칩니다.</p></section>';
  }

  function finding([key, heading, detailLabel], content) {
    return '<section class="ia-finding ia-'+key+'" aria-labelledby="ia-title-'+key+'"><div class="ia-main">'+
      '<h2 id="ia-title-'+key+'">'+heading+'</h2><div class="ia-answer">'+content.answer+'</div></div>'+
      '<details data-evidence="'+key+'"><summary>'+detailLabel+'</summary><div class="ia-evidence">'+content.evidence+'</div></details></section>';
  }

  function render({sensorRun, imageRun, rows, displayId}) {
    const root = document.getElementById("model-analysis");
    const analysis = window.RG3_ANALYSIS;
    const model = analysis.runs[[sensorRun.imputer,sensorRun.split,sensorRun.model].join("|")];
    const image = analysis.runs[["image",imageRun.split,imageRun.model].join("|")];
    const args = {sensorRun, imageRun, model, image, rows, displayId, overview:analysis.overview};
    const content = [window.RG3Cases.build(args), window.RG3Explain.factors(args), window.RG3Explain.limits(args)];
    content[2].evidence += compareSplits(sensorRun,imageRun);
    const open = new Set(Array.from(root.querySelectorAll("details[open]"), el => el.dataset.evidence));
    root.innerHTML = verdict(rows)+'<div class="ia-findings">'+sections.map((section,i) => finding(section,content[i])).join("")+'</div>';
    root.querySelectorAll("details").forEach(el => {el.open = open.has(el.dataset.evidence);});
  }
  window.RG3Analysis = {render};
})();

