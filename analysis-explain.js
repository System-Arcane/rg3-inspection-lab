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
      if (!byValue.has(value)) byValue.set(value,[[],[]]);
      byValue.get(value)[truth].push(i);
    });
    const shared = [...byValue].filter(([,indices])=>indices.every(group=>group.length))
      .sort(([a,ac],[b,bc])=>bc[1].length-ac[1].length || bc[0].length-ac[0].length || a-b);
    const overlap = shared.reduce((sum,[,indices])=>sum+indices[1].length,0);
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
    // Fall back to the full test cohort when no measured value occurs in both classes.
    const members = example ? example[1] : [0,1].map(truth=>sensorRun.ids.map((id,i)=>i).filter(i=>sensorRun.truth[i]===truth));
    const [goods,defects] = members;
    const detected = defects.filter(i=>sensorRun.pred[i]).length;
    const alarms = goods.filter(i=>sensorRun.pred[i]).length;
    const lowestDefectScore = Math.min(...defects.map(i=>sensorRun.scores[i]));
    const unavoidable = goods.filter(i=>sensorRun.scores[i]>=lowestDefectScore).length;
    const tradeoff = unavoidable ? '이 불량 '+defects.length+'개를 모두 잡으려면 같은 그룹의 양품도 최소 '+unavoidable+'개가 경보 대상이 됩니다.' :
      '이 제품들에서는 모든 불량의 점수가 모든 양품보다 높았습니다. 현재 경보 기준이 그 사이에 있는지 확인할 수 있습니다.';
    const modelName = {dt:"결정나무", rf:"랜덤포레스트", mlp:"MLP"}[sensorRun.model];
    const zeroCutoff = sensorRun.threshold===0;
    const cause = zeroCutoff ? "모든 제품에 경보를 내는 판정 기준" :
      unavoidable ? "일부 양품에도 실제 불량만큼 높은 점수를 부여" : "불량 점수와 맞지 않는 판정 기준";
    const cohort = example ? name+' '+example[0]+' '+unit+' 조건에서 ' : '시험 제품 전체에서 ';
    const alarmReason = zeroCutoff ? '불량 점수가 0점 이상이면 경보를 내도록 정해, 실제 양품 '+(model.counts.tn+model.counts.fp)+'개를 모두 불량으로 판정했습니다.' :
      cohort+'불량 '+defects.length+'개 중 '+detected+'개, 양품 '+goods.length+'개 중 '+alarms+'개에 경보를 냈습니다.';
    const answer='<dl class="ia-points"><div><dt>주요 변수</dt><dd><strong>'+name+' · 텍스트 '+modelName+'</strong>'+
      '<span class="ia-why">이유 · 검증 제품끼리 이 센서값만 섞었을 때, 실제 불량에 높은 점수를 주는 능력이 가장 크게 떨어졌습니다.</span></dd></div>'+
      '<div><dt>오차 원인</dt><dd><strong>'+cause+'</strong><span class="ia-why">이유 · '+alarmReason+'</span></dd></div></dl>';
    const extent = values=>values.length ? Math.min(...values)+'–'+Math.max(...values)+' '+unit : '기록 없음';
    const rangeRows = groups.map((values,i)=>[i?"실제 불량":"실제 양품",values.length+'개',extent(values)]);
    const ranges = slide("같은 센서값에서 나온 양품과 불량",
      '<p><strong>'+name+'</strong> 측정값이 있는 불량 '+groups[1].length+'개 중 '+overlap+
      '개에서 양품과 같은 값이 나왔습니다.'+(overlap?' 이 값 하나만으로는 이 제품들을 구분하기 어렵습니다.':'')+'</p>'+
      table("시험 제품의 주요 센서 측정 범위",["구분","측정값 있는 제품","최솟값–최댓값"],rangeRows)+
      '<p>결측치를 채우기 전 값을 소수 셋째 자리까지 비교했습니다. 양품과 불량이 함께 나온 값 중 불량이 가장 많았던 값을 예시로 골랐습니다.</p>');
    const scoreEvidence = slide("경보 기준으로 풀 수 있는 오차인가?",
      '<p>여기서는 '+(example?name+' '+example[0]+' '+unit+'인 제품만':'전체 시험 제품을')+' 비교했습니다. 모델은 24개 센서를 함께 사용합니다.</p>'+
      '<p>실제 불량 중 가장 낮은 모델 점수는 <strong>'+score(lowestDefectScore)+'점</strong>입니다. 양품 '+goods.length+'개 중 <strong>'+unavoidable+'개</strong>가 이 점수 이상이었습니다. '+tradeoff+'</p>'+
      '<p>공정에서 확인할 가설은 충진 도중의 짧은 압력 변화입니다. 제품당 충진 시간과 최대 압력이 같아도 압력이 오르내린 과정은 다를 수 있습니다. 같은 조건의 양품과 불량에서 시간대별 압력 곡선과 실물 검사 결과를 대조해야 이 가설을 확인할 수 있습니다.</p>');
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
    return {answer,evidence:scoreEvidence+ranges+errorExamples(sensorRun,idLabel,model.missing)+importance+image};
  }

  function limits({model,sensorRun,overview,outsideIds}) {
    const current=model.counts, other=model.secondaryAdvisory, next=other.test;
    const defects=current.tp+current.fn, goods=current.tn+current.fp;
    const detected=next.tp-current.tp, alarms=next.fp-current.fp;
    const weakestFail=Math.min(...sensorRun.scores.filter((_,i)=>sensorRun.truth[i]));
    const unavoidable=sensorRun.scores.filter((s,i)=>!sensorRun.truth[i] && s>=weakestFail).length;
    let outcome;
    if (!detected && alarms>0) {
      outcome='경보 기준을 낮춰도 불량 '+current.tp+'개는 그대로였고 양품 '+alarms+'개에 경보만 더 울렸습니다.';
    } else if (detected>0) {
      outcome='기준을 낮춰 불량 '+detected+'개를 더 잡았고, '+(alarms?'양품 '+alarms+'개에도 경보를 더 냈습니다.':'양품 오경보는 늘지 않았습니다.');
    } else if (detected<0) {
      outcome='기준을 높이자 양품 오경보가 '+Math.abs(alarms)+'개 줄었지만 불량 '+Math.abs(detected)+'개를 더 놓쳤습니다.';
    } else if (alarms<0) {
      outcome='기준을 높이자 같은 수의 불량을 잡으면서 오경보가 '+Math.abs(alarms)+'개 줄었습니다.';
    } else {
      outcome=current.fp===goods ? '두 경보 기준 모두 양품 '+goods+'개 전부를 불량으로 판정했습니다. 이 점수로는 검사할 제품을 골라낼 수 없었습니다.' :
        '두 경보 기준에서 판정이 같았습니다. 기준을 바꿔도 놓친 불량 '+current.fn+'개와 양품 오경보 '+current.fp+'개는 그대로였습니다.';
    }
    const outside=new Set(outsideIds);
    const outsideFail=sensorRun.ids.filter((id,i)=>outside.has(id) && sensorRun.truth[i]).length;
    const trainBad=overview.fail-defects, trainGood=overview.pass-goods;
    let rangeResult='이번 시험에는 학습 범위를 벗어난 측정값이 없었습니다.';
    if (outside.size) {
      const result=outsideFail ? ' 중 '+(outside.size-outsideFail)+'개가 실제 양품이었습니다.' : '는 모두 양품이었습니다.';
      rangeResult='학습 범위 밖의 시험 제품 '+outside.size+'개'+result;
    }
    const answer='<dl class="ia-points"><div><dt>한계</dt><dd><strong>실제 불량 사례가 적고, 처음 보는 센서값만으로 불량을 단정하기 어렵습니다.</strong>'+
      '<span class="ia-why">이유 · 학습에 쓴 실제 제품은 양품 '+trainGood+'개, 불량 '+trainBad+'개입니다. '+rangeResult+'</span></dd></div>'+
      '<div><dt>개선 방법</dt><dd><strong>양품만 학습하는 오토인코더를 후속 실험으로 제안합니다.</strong>'+
      '<span class="ia-why">양품의 센서값 24개를 복원하도록 학습하고, 새 제품에서 원래 값과 복원값의 차이가 크면 검사 대상으로 표시합니다.</span></dd></div></dl>';
    const rangeCheck=slide("학습 범위를 벗어난 제품",
      '<p>학습 제품에서 센서별 최솟값과 최댓값을 구했습니다. 시험 제품의 실제 측정값이 한 항목이라도 이 범위를 벗어나면 제품을 한 번만 셌습니다. 빈칸을 채운 값과 SMOTE로 만든 제품은 제외했습니다.</p>'+
      table("센서값이 학습 범위 밖인 시험 제품",["구분","실제 양품","실제 불량"],[
        ["학습 범위 밖",outside.size-outsideFail,outsideFail],["전체 시험 제품",goods,defects]
      ])+'<p>양불은 외관검사 기록을 기준으로 셌습니다. SMOTE로 늘린 표본은 기존 불량에서 만든 값이므로, 실제로 관찰한 불량의 종류는 늘어나지 않습니다.</p>');
    const autoencoder=slide("오토인코더를 어떻게 검증할까?",
      '<p><strong>학습</strong>　과거 생산일의 양품만 사용합니다. 학습 양품으로 결측 대치와 표준화를 한 뒤, 오토인코더가 24개 센서값을 압축하고 다시 복원하도록 학습합니다.</p>'+
      '<p><strong>이상 점수</strong>　입력값과 복원값의 평균 절대 차이를 사용합니다. 검증 제품에서 허용할 양품 오경보율을 정하고, 이에 맞춰 기존 모델과 오토인코더의 경보 기준을 각각 고정합니다.</p>'+
      '<p><strong>개선 판정</strong>　새 생산일의 같은 제품에 두 모델을 적용합니다. 양품 오경보를 늘리지 않고 실제 불량을 더 잡으면 개선입니다. 양품처럼 복원되는 불량은 놓칠 수 있어 가스·미성형·초기허용불량별로 확인합니다. <a href="https://www.tensorflow.org/tutorials/generative/autoencoder#third_example_anomaly_detection" target="_blank" rel="noopener noreferrer">정상 데이터로 이상을 탐지하는 예시</a></p>');
    const trial=slide("경보 기준만 바꿔서 해결될까?",'<p><strong>'+outcome+'</strong></p>'+
      table("텍스트 모델의 판정 기준에 따른 결과",["경보 기준","경보 점수","불량 검출","양품 오경보"],[
        ['기존 기준',score(sensorRun.threshold),current.tp+'/'+defects+'개',current.fp+'/'+goods+'개'],
        ['검증 불량 '+Math.round(100*other.targetRecall)+'% 이상 검출',score(other.threshold),next.tp+'/'+defects+'개',next.fp+'/'+goods+'개']
      ])+'<p>시험 결과를 점수순으로 다시 보니, 가장 낮은 점수를 받은 실제 불량만큼 또는 그보다 높은 점수를 받은 양품이 <strong>'+unavoidable+'개</strong>였습니다. 따라서 이 시험에서 현재 점수로 불량 '+defects+'개를 모두 잡으려면 어떤 경보 기준을 택해도 양품 최소 '+unavoidable+'개에 경보가 납니다. 표의 두 기준은 학습 자료 안에서 미리 정했습니다.</p>');
    return {answer,evidence:rangeCheck+autoencoder+trial};
  }

  window.RG3Explain={factors,limits};
})();
