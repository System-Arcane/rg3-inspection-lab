(() => {
  "use strict";
  const escape = value => String(value).replace(/[&<>"']/g, c => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"}[c]));
  const titles = [
    "성능이 우수하거나 낮은 데이터의 특성 분석",
    "주요 영향 변수 및 오차 발생 원인 검토",
    "모델의 한계점 및 성능 개선 방안 제시"
  ];
  const pct = (n, total) => (100 * n / total).toFixed(1).replace(/\.0$/, "");
  const change = n => (n >= 0 ? "+" : "") + n.toFixed(4);
  const threshold = n => n > 0 && n < .001 ? n.toExponential(2) : String(Number(n.toFixed(4)));

  function finding(key, index, answer, label, evidence) {
    return '<section class="ia-finding ia-'+key+'" aria-labelledby="ia-title-'+key+'">' +
      '<div class="ia-main"><h2 id="ia-title-'+key+'">'+titles[index]+'</h2><div class="ia-answer">'+answer+'</div></div>' +
      '<details data-evidence="'+key+'"><summary>'+label+'</summary><div class="ia-evidence">'+evidence+'</div></details></section>';
  }

  function table(headers, rows, label) {
    return '<table aria-label="'+label+'"><thead><tr>'+headers.map(h=>'<th scope="col">'+h+'</th>').join("")+
      '</tr></thead><tbody>'+rows.map(cells=>'<tr><th scope="row">'+cells[0]+'</th>'+
        cells.slice(1).map(c=>'<td>'+c+'</td>').join("")+'</tr>').join("")+'</tbody></table>';
  }

  function productFinding(model, image) {
    const t=model.counts, v=image.counts, good=t.tn+t.fp, bad=t.tp+t.fn;
    const detected = desc => desc.reasons.filter(r=>r.total>0)
      .map(r=>escape(r.reason)+' '+r.detected+'/'+r.total).join(' · ');
    const goodRate=t.tn/good, badRate=t.tp/bad;
    const comparison=goodRate>badRate?'양품을 더 잘 구분했습니다.':goodRate<badRate?'불량을 더 잘 구분했습니다.':'양품과 불량의 정답률이 같았습니다.';
    const answer='<p>텍스트 모델은 <strong>양품 정답률 '+pct(t.tn,good)+'%, 불량 검출률 '+pct(t.tp,bad)+'%</strong>로 '+comparison+'</p>'+
      '<p class="ia-secondary">유형별 검출 수(검출/실제)는 텍스트 '+detected(model)+', 이미지 '+detected(image)+'입니다.</p>';
    const imageByReason=new Map(image.reasons.map(r=>[r.reason,r]));
    const items=model.reasons.map(r=>[escape(r.reason),r.total+'개',r.detected+' / '+r.missed,imageByReason.get(r.reason).detected+' / '+imageByReason.get(r.reason).missed]);
    let noSample="";
    if(!model.reasons.some(r=>r.reason==='초기허용불량' && r.total>0)) noSample='<p>초기허용불량은 이 시험 분할에 표본이 없어 검출률을 계산할 수 없습니다.</p>';
    const evidence=table(['불량 유형','실제 불량','텍스트 검출 / 누락','이미지 검출 / 누락'],items,'외관 불량 유형별 모델 검출 및 누락 수')+
      '<p>실제 양품 '+good+'개 중 텍스트 모델은 '+t.tn+'개, 이미지 모델은 '+v.tn+'개를 양품으로 판정했습니다. 양품 오경보는 각각 '+t.fp+'개와 '+v.fp+'개입니다.</p>'+noSample;
    return finding('types',0,answer,'유형별 검출·누락 수 보기',evidence);
  }

  function variableFinding(model, imageRun, sensorRun, overview) {
    const top=model.importance.slice(0,3), first=top[0], m=model.missing;
    const flat=imageRun.regionEffects.flat(), peak=Math.max(...flat), best=flat.indexOf(peak);
    const where=i=>['위','중간','아래'][Math.floor(i/4)]+'쪽 '+['왼쪽 끝','왼쪽 중앙','오른쪽 중앙','오른쪽 끝'][i%4];
    const withGood=m.with.fp+m.with.tn, withoutGood=m.without.fp+m.without.tn;
    const textModelError=sensorRun.threshold===0
      ? '불량 판정 기준이 0점이어서 시험 제품 '+sensorRun.ids.length+'개가 모두 불량으로 분류됐습니다.'
      : '측정값에 결측이 있던 제품은 전체 양품 '+overview.pass+'개 중 '+overview.missingPass+'개, 불량 '+overview.fail+'개 중 '+overview.missingFail+'개였습니다. 이 차이가 대치 후 오경보에 영향을 줬는지는 원래 측정값으로 확인해야 합니다.';
    const answer='<p>텍스트 모델은 <strong>'+escape(first.label)+'</strong> 값을 제품 간에 섞었을 때 검증 평균 정밀도(AP)가 가장 크게 낮아졌습니다(<strong>'+first.deltaAP.toFixed(4)+'</strong> 감소).</p>'+
      '<p class="ia-secondary">'+textModelError+'</p>';
    const max=Math.max(...top.map(f=>Math.abs(f.deltaAP)));
    const ranked=top.map(f=>'<li><span>'+escape(f.label)+'</span><i><b style="width:'+100*Math.abs(f.deltaAP)/max+'%"></b></i><strong>'+change(f.deltaAP)+'</strong></li>').join("");
    const heatmap=flat.map((v,i)=>'<span title="'+where(i)+' · '+v.toFixed(4)+'" style="--intensity:'+(peak ? .1+.85*v/peak : .1)+'">'+v.toFixed(2)+'</span>').join("");
    const evidence='<div class="ia-columns"><div><h3>텍스트 · 주요 변수 3개</h3><ol class="ia-ranks">'+ranked+'</ol>'+
      '<p>학습 데이터 내부 3겹 검증에서 변수 하나를 세 차례 섞어 AP 감소량을 평균했습니다. 값이 클수록 모델의 예측이 그 변수에 더 의존합니다.</p></div>'+
      '<div><h3>이미지 · 위치별 점수 변화</h3><div class="ia-tiles" aria-label="세로 3칸 가로 4칸의 구역별 점수 변화">'+heatmap+'</div><p>시험 이미지의 '+where(best)+'을 가렸을 때 불량 점수가 평균 '+peak.toFixed(3)+'점으로 가장 크게 변했습니다. 실제 결함 위치는 사진 주석으로 확인해야 합니다.</p></div></div>'+
      '<p class="ia-measure">텍스트 모델의 양품 오경보는 결측이 있던 양품에서 '+m.with.fp+'/'+withGood+'개, 결측이 없던 양품에서 '+m.without.fp+'/'+withoutGood+'개였습니다.</p>';
    return finding('factors',1,answer,'변수 영향도와 오경보 근거 보기',evidence);
  }

  function limitsFinding(model, sensorRun) {
    const base=model.counts, bad=base.tp+base.fn, alt=model.secondaryAdvisory;
    const answer='<p>시험 불량은 <strong>'+bad+'개</strong>로, 한 제품당 재현율이 '+pct(1,bad)+'%p 달라집니다. <strong>사진 CNN의 불량 점수를 함께 배우고 측정값만으로 예측하는 MLP</strong>를 후속 실험으로 제안합니다.</p>'+
      '<p class="ia-secondary">학습 검증에서 불량 재현율 '+pct(alt.targetRecall,1)+'% 이상을 목표로 기준을 정하면, 시험 불량 검출은 '+base.tp+'→'+alt.test.tp+'개, 양품 오경보는 '+base.fp+'→'+alt.test.fp+'개입니다.</p>';
    const evidence=table(['텍스트 모델 판정 기준','불량 점수 기준','불량 검출','양품 오경보'],[
      ['검증 F1 최대',threshold(sensorRun.threshold),base.tp+' / '+bad,base.fp+'개'],
      ['검증 재현율 '+pct(alt.targetRecall,1)+'% 이상',threshold(alt.threshold),alt.test.tp+' / '+bad,alt.test.fp+'개']
    ],'판정 기준 변경 전후 같은 시험 제품의 결과')+
      '<div class="ia-proposals"><div><h3>사진에서 배워 측정값으로 판정하는 MLP</h3>'+
      '<p>현재 사진은 합성 이미지입니다. 실제 검사 사진과 측정값을 제품 ID로 묶고, 학습 제품마다 그 제품을 학습에 쓰지 않은 CNN으로 불량 점수를 구합니다. MLP는 측정값 24개를 입력받아 실제 양불과 CNN 점수를 함께 학습합니다.</p>'+
      '<p>다른 생산일의 같은 시험 ID에서 사진 없이 예측하고, 기존 MLP와 불량 검출 수·양품 오경보를 비교합니다. 성능 향상 여부는 이 실험에서 확인해야 합니다. <a href="https://arxiv.org/abs/1511.03643" target="_blank" rel="noopener noreferrer">학습 방법 근거 · Lopez-Paz 외, ICLR 2016</a></p></div>'+
      '<div><h3>충전 중에 경보를 내는 시계열 모델</h3>'+
      '<p>현재 24개 값은 사이클 요약값입니다. 사출 중 압력·속도 파형을 추가 수집한 뒤 충전 시점까지의 신호로 1차원 CNN이나 LSTM을 학습합니다. 같은 제품에서 얼마나 일찍 불량을 잡는지, 오경보는 얼마나 생기는지 평가합니다.</p></div></div>'+
      '<p class="ia-measure">새 생산분은 학습 데이터에서 정한 IQR 기준으로 평가하고, 전처리에서 제외한 35개(양품 33개·가스 불량 2개)도 따로 점검합니다. 현장 경보 기준에는 불량 유출 비용과 양품 재검사 비용을 함께 반영합니다.</p>';
    return finding('limits',2,answer,'기준별 시험 결과와 후속 모델 설계 보기',evidence);
  }

  function render(context) {
    const root=document.getElementById("model-analysis");
    if(!root || !context?.sensorRun || !context.imageRun) return;
    const sr=context.sensorRun, vr=context.imageRun, analysis=window.RG3_ANALYSIS;
    const model=analysis?.runs[[sr.imputer,sr.split,sr.model].join("|")];
    const image=analysis?.runs[["image",vr.split,vr.model].join("|")];
    if(!model || !image) {root.textContent="선택한 조합의 해석 자료를 불러올 수 없습니다.";return;}
    const open=new Set(Array.from(root.querySelectorAll('details[open]'),node=>node.dataset.evidence));
    root.innerHTML='<div class="ia-findings">'+productFinding(model,image)+variableFinding(model,vr,sr,analysis.overview)+limitsFinding(model,sr)+'</div>';
    root.querySelectorAll('details').forEach(el=>el.open=open.has(el.dataset.evidence));
  }
  window.RG3Analysis={render};
})();

