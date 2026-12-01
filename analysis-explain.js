(() => {
  "use strict";
  const escape = value => String(value).replace(/[&<>"']/g, ch => ({
    "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"
  })[ch]);

  function slide(title, contents) {
    return '<section data-ia-slide="'+title+'"><h3>'+title+'</h3>'+contents+'</section>';
  }

  function table(label, columns, rows) {
    return '<table aria-label="'+label+'"><thead><tr>'+columns.map(c=>'<th scope="col">'+c+'</th>').join('')+
      '</tr></thead><tbody>'+rows.map(([label,...cells])=>'<tr><th scope="row">'+label+'</th>'+
        cells.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
  }

  function measurements(sensorRun,feature) {
    const {features,products} = window.RG3_SENSOR;
    const column = features.findIndex(f=>f.key===feature.key);
    const groups = [[],[]], byValue = new Map();
    sensorRun.ids.forEach((id,i)=>{
      const raw = products[id][column];
      if (!Number.isFinite(raw)) return;
      const value = Number(raw.toFixed(3));
      const truth = sensorRun.truth[i];
      groups[truth].push(value);
      if (!byValue.has(value)) byValue.set(value,[0,0]);
      byValue.get(value)[truth]++;
    });
    const shared = [...byValue].filter(([,counts])=>counts.every(Boolean))
      .sort(([a,ac],[b,bc])=>bc[1]-ac[1] || bc[0]-ac[0] || a-b);
    const overlap = shared.reduce((sum,[,counts])=>sum+counts[1],0);
    return {groups,shared,overlap};
  }

  // Keep near-threshold scores distinguishable, even for the smallest MLP scores.
  function score(value) {
    if (value===0 || value===1) return String(value);
    return value<.0001 ? value.toExponential(3) : String(Number(value.toPrecision(5)));
  }

  function errorExamples(run,displayId,missing) {
    const rows = run.ids.map((id,i)=>({id,actual:run.truth[i],pred:run.pred[i],s:run.scores[i]}));
    const wrong = rows.filter(row=>row.pred!==row.actual).sort((a,b)=>
      Math.abs(a.s-run.threshold)-Math.abs(b.s-run.threshold) || a.id.localeCompare(b.id));
    const examples = [wrong.find(row=>row.actual),wrong.find(row=>!row.actual)].filter(Boolean);
    const data = examples.map(row=>[escape(displayId(row.id)),
      row.actual?escape(window.RG3_VISION.products[row.id].reason):"양품",score(row.s),row.pred?"불량":"양품"]);
    const marker = score(run.threshold);
    let explanation = '모델은 센서 24개로 불량 점수를 매기고 '+marker+'점 이상이면 경보를 냅니다. ';
    if (run.threshold===0) explanation+='모든 점수가 0 이상이어서 양품에도 전부 경보가 울렸습니다.';
    else explanation+='놓친 불량은 기준보다 점수가 낮았고, 잘못 경보한 양품은 기준 이상이었습니다.';
    const withGaps=missing.with, complete=missing.without;
    const alarms='센서값이 빈 양품은 '+(withGaps.fp+withGaps.tn)+'개 중 '+withGaps.fp+
      '개, 빈칸이 없는 양품은 '+(complete.fp+complete.tn)+'개 중 '+complete.fp+'개에 경보가 났습니다.';
    return slide("틀린 제품의 판정 점수",'<p>'+explanation+'</p>'+
      (data.length ? table("판정 기준에 가까웠던 오판 제품",["시험 제품","검사 결과","모델 점수","모델 판정"],data)+
        '<p>각 오류 유형에서 경보 기준에 가장 가까웠던 예입니다.</p>' : '<p>이 시험에서는 오판이 없었습니다.</p>')+
      '<p>'+alarms+'</p>');
  }

  function factors({model,sensorRun,imageRun,displayId}) {
    const first = model.importance[0], name=escape(first.label), unit=escape(first.unit);
    const {groups,shared,overlap} = measurements(sensorRun,first);
    const example = shared[0];
    const frequency = example ? '<strong>'+example[0]+' '+unit+'</strong>에서 양품 '+example[1][0]+'개와 불량 '+example[1][1]+'개가 함께 나왔습니다.' :
      '이번 시험에서는 이 센서에 양품과 같은 값이 기록된 불량이 없었습니다.';
    const answer='<p>텍스트 모델이 가장 많이 참고한 값은 <strong>'+name+'</strong>입니다. '+frequency+
      (example?' 이 값 하나로는 양불을 가르기 어렵습니다.':'')+'</p>';
    const extent = values=>values.length ? Math.min(...values)+'–'+Math.max(...values)+' '+unit : '기록 없음';
    const rangeRows = groups.map((values,i)=>[i?"실제 불량":"실제 양품",values.length+'개',extent(values)]);
    const ranges = slide("같은 센서값에서 나온 양품과 불량",
      '<p><strong>'+name+'</strong> 측정값이 있는 불량 '+groups[1].length+'개 중 '+overlap+
      '개에서 양품과 같은 값이 나왔습니다.'+(overlap?' 이 값 하나만으로는 이 제품들을 구분하기 어렵습니다.':'')+'</p>'+
      table("시험 제품의 주요 센서 측정 범위",["구분","측정값 있는 제품","최솟값–최댓값"],rangeRows)+
      '<p>결측치를 채우기 전 시험 기록을 소수 셋째 자리까지 비교했습니다.</p>');
    const names = model.importance.slice(0,3).map(f=>[escape(f.label),f.deltaAP.toFixed(4)]);
    const importance = slide("어떤 센서를 참고했는지 확인한 방법",
      '<p>검증 제품에서 한 센서의 값만 다른 제품 값과 바꿔 보았습니다. <strong>'+name+
      '</strong> 값을 바꿨을 때 모델이 불량을 높은 점수에 모으는 능력이 가장 크게 떨어졌습니다.</p>'+
      table("센서별 검증 평균 정밀도 감소량",["센서","평균 정밀도(AP) 감소량"],names)+
      '<p>이 실험은 예측에 쓰인 단서를 보여줍니다. 불량의 발생 원인을 확인하려면 공정 조건을 바꿔 재시험해야 합니다.</p>');
    const areas = imageRun.regionEffects.flat(), peak=Math.max(...areas), index=areas.indexOf(peak);
    const where = ["위","가운데","아래"][Math.floor(index/4)]+' 줄 '+["왼쪽 끝","왼쪽에서 두 번째","오른쪽에서 두 번째","오른쪽 끝"][index%4];
    const tiles=areas.map((v,i)=>'<span title="'+(i+1)+'번 구역 · '+v.toFixed(4)+'" style="--intensity:'+(peak ? .1+.85*v/peak : .1)+'">'+v.toFixed(2)+'</span>').join('');
    const image = slide("이미지 모델이 반응한 위치",'<p>시험 사진을 12칸으로 나눠 한 칸씩 가렸습니다. <strong>'+where+
      '</strong>을 가렸을 때 모델 점수가 평균 '+peak.toFixed(3)+'점으로 가장 크게 변했습니다.</p>'+
      '<div class="ia-tiles" aria-label="제품 사진 구역별 평균 점수 변화">'+tiles+'</div><p>실제 흠이 어디 있는지는 검사 사진에 표시된 결함 위치와 대조해야 합니다.</p>');
    const idLabel=typeof displayId==="function" ? displayId : (id => '제품 '+id);
    return {answer,evidence:ranges+errorExamples(sensorRun,idLabel,model.missing)+importance+image};
  }

  function countChange(delta,noun) {
    if (delta===0) return noun+'가 같았습니다';
    return noun+'가 '+Math.abs(delta)+'개 '+(delta>0?'늘었습니다':'줄었습니다');
  }

  function limits({model,sensorRun}) {
    const current=model.counts, other=model.secondaryAdvisory, next=other.test;
    const defects=current.tp+current.fn, goods=current.tn+current.fp;
    const detected=next.tp-current.tp, alarms=next.fp-current.fp;
    const direction=other.threshold<sensorRun.threshold?'낮추면':'높이면';
    const outcome=detected===0 && alarms===0
      ? '두 기준 모두 불량 '+defects+'개 중 '+current.tp+'개를 잡고 양품 '+current.fp+'개에도 경보를 냈습니다.'
      : '경보 기준을 '+direction+' 불량 검출은 <strong>'+current.tp+'개 → '+next.tp+'개</strong>, 양품 오경보는 <strong>'+current.fp+'개 → '+next.fp+'개</strong>가 됩니다.';
    const answer='<p>'+outcome+' 지금은 외관검사를 유지하고, 실제 불량 기록을 더 학습한 모델이 다른 생산일에도 오경보를 늘리지 않고 불량을 잡는지 확인해야 합니다.</p>';
    const verdict=detected===0 && alarms===0 ? '두 기준에서 불량 검출 수와 양품 오경보 수가 같았습니다.' :
      '불량은 '+(detected===0?'같은 수를 잡았고':Math.abs(detected)+'개 '+(detected>0?'더':'덜')+' 잡았고')+', '+countChange(alarms,'양품 오경보')+'.';
    const trial=slide("경보 기준을 바꾸면",'<p>검증 자료에서 두 기준을 정한 뒤 같은 시험 제품에 적용했습니다. '+verdict+'</p>'+
      table("텍스트 모델의 판정 기준에 따른 결과",["경보 기준","경보 점수","불량 검출","양품 오경보"],[
        ['기존 기준',score(sensorRun.threshold),current.tp+'/'+defects+'개',current.fp+'/'+goods+'개'],
        ['검증 불량 '+Math.round(100*other.targetRecall)+'% 이상 검출',score(other.threshold),next.tp+'/'+defects+'개',next.fp+'/'+goods+'개']
      ])+'<p>검출 목표는 검증 자료에서 정했습니다. 표의 건수는 별도로 남긴 시험 제품에서 셌습니다.</p>');
    const plans=slide("다음 생산일에 검증할 방법",
      '<p><strong>수집</strong>　이번 시험의 불량은 '+defects+'개뿐이고 사진은 합성 이미지입니다. 다른 생산일의 센서 기록·실물 사진·검사자의 불량 유형을 같은 제품 ID로 더 모읍니다.</p>'+
      '<p><strong>검증</strong>　현장에서 감당할 수 있는 양품 오경보율을 먼저 정합니다. 이전 생산일 자료로 경보 기준을 고정한 뒤, 새 생산일에 센서값만 넣고 불량 검출과 오경보를 셉니다.</p>');
    const future=slide("후속 AI 모델 두 가지",
      '<p><strong>외관 사진에서 배우는 MLP</strong>　학습 때는 실제 검사 정답과, 다른 제품 사진으로 학습한 CNN이 매긴 점수를 함께 가르칩니다. 새 제품은 센서값만 넣고 기존 MLP와 비교합니다. <a href="https://arxiv.org/abs/1511.03643" target="_blank" rel="noopener noreferrer">학습 방법 근거</a></p>'+
      '<p><strong>사출 중 압력 변화를 보는 모델</strong>　사이클 요약값에 담기지 않은 짧은 변화를 찾도록 압력·속도를 시간순으로 추가 수집합니다. 1차원 CNN이나 LSTM이 몇 초 일찍 경보하는지 시험합니다.</p>');
    return {answer,evidence:trial+plans+future};
  }

  window.RG3Explain={factors,limits};
})();
