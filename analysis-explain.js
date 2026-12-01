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

  function barrelTemperature(groups, testCount) {
    const values = groups.flat().sort((a,b)=>a-b);
    if (values.length < 2) return null;
    const mid = Math.floor(values.length/2);
    const median = values.length%2 ? values[mid] : (values[mid-1]+values[mid])/2;
    const cutoff = Number(median.toFixed(4))+' °C';
    const bins = [cutoff+' 이하',cutoff+' 초과'].map(label=>({label,good:0,bad:0}));
    groups.forEach((group,truth)=>{
      for (const value of group) bins[Number(value>median)][truth?'bad':'good']++;
    });
    if (bins.some(bin=>bin.good+bin.bad===0)) return null;
    const [low,high]=bins;
    const rate = bin => (100*bin.bad/(bin.good+bin.bad)).toFixed(1)+'%';
    const trend = high.bad*low.good < low.bad*high.good
      ? '이번 시험에서는 높은 온도 구간의 불량률이 낮았습니다.'
      : '이번 시험에서는 온도가 높은 쪽에서 불량률이 줄지 않았습니다.';
    const summary = trend+' 불량은 '+bins.map(bin=>bin.label+' '+(bin.good+bin.bad)+'개 중 '+bin.bad+'개('+rate(bin)+')').join(', ')+'였습니다.';
    const rows = bins.map(bin=>[bin.label,bin.good+'개',bin.bad+'개',rate(bin)]);
    const evidence=slide('온도가 높을수록 양품이 많았나?',
      '<p>시험 제품 '+testCount+'개 중 해당 배럴 온도를 측정한 '+values.length+'개를 중앙값 '+cutoff+'로 나눴습니다. 온도 기록이 없는 '+(testCount-values.length)+'개는 제외했습니다.</p>'+
      table('배럴 온도 구간별 실제 외관검사 결과',['온도 구간','실제 양품','실제 불량','불량률'],rows)+
      '<p>불량률은 각 구간에서 외관검사로 확인한 불량의 비율입니다. 온도를 올리면 불량이 줄어드는지는 다른 공정 조건을 맞춰 따로 시험해야 합니다.</p>');
    return {summary,evidence};
  }

  function processMeaning(key) {
    if (key.startsWith("Barrel_Temperature_")) return "배럴은 수지를 녹이는 곳입니다. 이 구간의 온도는 수지가 금형 안으로 얼마나 잘 흐를지 가늠하는 단서입니다.";
    if (key.startsWith("Mold_Temperature_")) return "금형은 닿아 있는 수지의 열을 빼앗습니다. 금형 온도는 제품 표면이 굳는 조건을 보여 줍니다.";
    const descriptions = {
      Cycle_Time:"제품 한 개의 사출 사이클이 시작해 다음 사이클이 시작할 때까지 걸린 시간입니다. 충진이나 냉각 등 여러 단계의 시간이 합쳐진 값입니다.",
      Cushion_Position:"충진 후 스크류 앞에 남는 수지의 양을 간접적으로 보여 주는 위치값입니다. 수축을 보충할 때 쓸 수 있는 수지와 관련이 있습니다.",
      Hopper_Temperature:"호퍼는 원료가 배럴에 들어가기 전에 머무는 곳입니다. 이 온도는 원료 공급 조건을 간접적으로 보여 줍니다.",
      Filling_Time:"수지가 금형 안으로 들어가는 데 걸린 시간입니다. 수지의 흐름이 달라지면 충진 시간도 달라질 수 있습니다.",
      Max_Injection_Speed:"수지를 금형 안으로 가장 빠르게 밀어 넣은 순간의 속도입니다. 금형을 채우는 속도 조건을 보여 줍니다.",
      Average_Back_Pressure:"스크류가 다음 제품의 수지를 준비할 때 받는 평균 배압입니다. 수지를 녹이고 섞는 조건을 보여 줍니다.",
      Max_Switch_Over_Pressure:"금형을 채우는 단계에서 보압 단계로 넘어갈 때의 최대 압력입니다. 충진이 끝날 무렵의 압력 조건을 보여 줍니다.",
      Clamp_Close_Time:"사출을 시작하기 전 금형이 닫히는 데 걸린 시간입니다. 설비 동작 조건이 달랐는지 살필 수 있습니다."
    };
    return descriptions[key] || "모델이 제품 한 개의 성형 조건을 구분할 때 참고한 측정값입니다.";
  }

  // Compare only complete, as-measured rows. No imputed value can create a match.
  function matchingPair(run) {
    const products = window.RG3_SENSOR.products;
    const complete = run.ids.map((id,i)=>({id,actual:run.truth[i],pred:run.pred[i],raw:products[id]}))
      .filter(row=>row.raw.every(Number.isFinite));
    const goods=complete.filter(row=>!row.actual);
    let pair;
    for (const defect of complete.filter(row=>row.actual)) {
      for (const good of goods) {
        if (good.pred!==defect.pred) continue;
        const shared=defect.raw.filter((v,i)=>v===good.raw[i]).length;
        if (!pair || shared>pair.shared) pair={good,defect,shared};
      }
    }
    return pair;
  }

  function monthlyResults(byMonth) {
    const months = Object.entries(byMonth || {}).sort(([a], [b]) => a.localeCompare(b));
    if (!months.length) return {summary:"", evidence:""};
    const label = month => month.slice(0,4)+"년 "+Number(month.slice(5,7))+"월";
    const fraction = (part, total) => total ? part+" / "+total : "—";
    const summary = months.map(([month, c]) => Number(month.slice(5,7))+"월 "+fraction(c.tp,c.tp+c.fn)).join(" · ");
    const rows = months.map(([month,c]) => [label(month),fraction(c.tp,c.tp+c.fn),fraction(c.fp,c.fp+c.tn)]);
    const evidence = slide("생산월별 텍스트 모델 판정",
      table("생산월별 시험 결과", ["생산월","불량 정답 / 실제 불량","양품 오답 / 실제 양품"], rows)+
      '<p>같은 텍스트 모델로 시험 제품을 판정한 뒤 생산월별로 집계했습니다. —는 전처리 후 해당 등급의 시험 제품이 없다는 뜻입니다.</p>'+
      (byMonth["2020-11"] && byMonth["2020-11"].fp+byMonth["2020-11"].tn === 0
        ? '<p>전처리 후 11월 자료에는 불량만 남았습니다. 이 자료로는 11월 양품에 얼마나 자주 경보를 내는지 평가할 수 없습니다.</p>' : ''));
    return {summary:'<p class="ia-screening"><strong>생산월별 불량 정답 / 실제 불량</strong>　'+summary+'</p>', evidence};
  }

  function factors({model,sensorRun,imageRun,displayId,overview}) {
    const first = model.importance[0], name=escape(first.label), unit=escape(first.unit);
    const {groups,shared,overlap} = measurements(sensorRun,first);
    const temperature = first.key.startsWith('Barrel_Temperature_') ? barrelTemperature(groups,sensorRun.ids.length) : null;
    const example = shared[0];
    const modelName = {dt:"결정나무", rf:"랜덤포레스트", mlp:"MLP"}[sensorRun.model];
    const pair = matchingPair(sensorRun);
    const zeroCutoff = sensorRun.threshold===0;
    const cause = zeroCutoff ? "양품 오답에 상한을 두지 않은 기준 선택" : pair?.shared ? "양품과 불량에서 같은 공정 측정값이 나타남" : "제품 표면의 위치별 정보가 입력에 없음";
    const errorReason = zeroCutoff
      ? "검증에서 F1이 가장 큰 기준을 골랐습니다. 이 모델은 검증 제품 전체에 경보를 낼 때 F1이 가장 높았습니다."
      : (pair?.shared ? "양품과 불량 한 쌍은 센서 24개 중 "+pair.shared+"개 값이 같았습니다. " : "")+
        "제품 표면의 위치별 상태는 입력에 없어, 일부 측정값이 비슷하면 외관 차이를 놓칠 수 있습니다.";
    const featureExample = example
      ? ' 시험에서 같은 '+example[0]+' '+unit+'에 양품 '+example[1][0].length+'개와 불량 '+example[1][1].length+'개가 있어, 이 값 하나로는 두 집단을 구분하기 어렵습니다.'
      : ' 검증에서 이 측정값을 섞었을 때 양품과 불량을 구분하는 능력이 가장 크게 떨어졌습니다.';
    const months = monthlyResults(model.byProductionMonth);
    const answer='<dl class="ia-points"><div><dt>주요 변수</dt><dd><strong>'+name+' · 텍스트 '+modelName+'</strong>'+
      '<span class="ia-why">'+(temperature ? temperature.summary : processMeaning(first.key)+featureExample)+'</span></dd></div>'+
      '<div><dt>오차 원인'+(zeroCutoff?'':' 후보')+'</dt><dd><strong>'+cause+'</strong><span class="ia-why">'+errorReason+'</span></dd></div></dl>'+months.summary;
    const extent = values=>values.length ? Math.min(...values)+'–'+Math.max(...values)+' '+unit : '기록 없음';
    const rangeRows = groups.map((values,i)=>[i?"실제 불량":"실제 양품",values.length+'개',extent(values)]);
    const ranges = slide("같은 센서값에서 나온 양품과 불량",
      '<p><strong>'+name+'</strong> 측정값이 있는 불량 '+groups[1].length+'개 중 '+overlap+
      '개에서 양품과 같은 값이 나왔습니다.'+(example?' 예를 들어 '+example[0]+' '+unit+'에는 양품 '+example[1][0].length+'개와 불량 '+example[1][1].length+'개가 함께 있었습니다.':'')+'</p>'+
      table("시험 제품의 주요 센서 측정 범위",["구분","측정값 있는 제품","최솟값–최댓값"],rangeRows)+
      '<p>결측치를 채우기 전 값을 소수 셋째 자리까지 비교했습니다. 양품과 불량이 함께 나온 값 중 불량이 가장 많았던 값을 예시로 골랐습니다.</p>');
    let pairEvidence="";
    if (pair) {
      const features=window.RG3_SENSOR.features;
      const fields=[...new Set([first.key,"Filling_Time","Max_Injection_Pressure"])].map(key=>features.find(f=>f.key===key));
      const rows=[pair.good,pair.defect].map(row=>[escape(displayId(row.id)),row.actual?escape(window.RG3_VISION.products[row.id].reason):'양품',
        row.pred?'불량':'양품', ...fields.map(f=>Number(row.raw[features.indexOf(f)].toFixed(3)))]);
      const cols=fields.map(f=>escape(f.label)+' ('+escape(f.unit)+')');
      pairEvidence=slide("겉모습이 달랐던 두 제품의 센서값",'<p>양품 한 개와 불량 한 개에서 센서 24개 중 '+pair.shared+
        '개의 실측값이 일치했고 모델도 같은 판정을 냈습니다. 결측이 없고 같은 판정을 받은 양불 쌍 중 일치 항목이 가장 많은 사례입니다.</p>'+
        table("양품과 불량의 실측값 예시",["제품","외관검사","모델 판정",...cols],rows)+
        '<p>나머지 항목은 서로 다릅니다. 최대 압력이 같더라도 압력이 언제, 얼마나 오래 작용했는지는 이 표로 알 수 없습니다. 시간대별 압력 기록을 추가해 오답이 줄어드는지 확인할 수 있습니다.</p>');
    }
    const trainFail=overview.fail-model.counts.tp-model.counts.fn;
    const trainTotal=overview.total-sensorRun.ids.length;
    const thresholdEvidence=slide("양품 오답이 기준에 반영되는 방식",
      '<p>학습 제품을 세 묶음으로 나눠 각 제품을 학습에서 한 번씩 빼고 예측했습니다. 이 검증 결과에서 불량 F1이 최대가 되는 기준을 골랐습니다. 양품 오답은 F1에 반영되지만, 허용할 최대 건수는 따로 정하지 않았습니다.</p>'+
      (zeroCutoff?'<p>검증 제품 '+trainTotal+'개를 전부 불량으로 판정하면 불량 '+trainFail+'개를 모두 찾습니다. 정밀도는 낮지만 검증 F1 '+(2*trainFail/(trainTotal+trainFail)).toFixed(3)+
        '이 이 모델의 최고값이었습니다. 더 엄격한 기준은 양품 오답을 줄이는 대신 불량을 놓쳐 F1이 더 낮았습니다.</p>':'')+
      '<p>후속 실험에서는 현장이 허용할 양품 오답률을 먼저 정하고, 그 범위 안에서 불량을 가장 많이 찾는 기준을 검증 제품으로 고릅니다.</p>');
    const names = model.importance.slice(0,3).map(f=>[escape(f.label),f.deltaAP.toFixed(4)]);
    const importance = slide("어떤 센서를 참고했는지 확인한 방법",
      '<p>'+processMeaning(first.key)+' 검증에서 다른 입력은 그대로 두고 센서 한 열만 제품끼리 섞었습니다. 모델의 평균 정밀도(AP)가 가장 많이 떨어진 변수는 <strong>'+name+'</strong>입니다.</p>'+
      table("센서별 검증 평균 정밀도 감소량",["센서","평균 정밀도(AP) 감소량"],names)+
      '<p>AP 감소량은 이 모델이 해당 센서를 얼마나 참고했는지 보여줍니다. 실제 불량 발생 원인은 공정 조건을 통제한 재시험으로 확인해야 합니다. 변수 설명은 KAMP 「사출성형기 AI 데이터셋」 가이드북 PDF 7~10, 19~22쪽을 참고했습니다.</p>');
    const areas = imageRun.regionEffects.flat(), peak=Math.max(...areas), index=areas.indexOf(peak);
    const where = ["위","가운데","아래"][Math.floor(index/4)]+' 줄 '+["왼쪽 끝","왼쪽에서 두 번째","오른쪽에서 두 번째","오른쪽 끝"][index%4];
    const tiles=areas.map((v,i)=>'<span title="'+(i+1)+'번 구역 · '+v.toFixed(4)+'" style="--intensity:'+(peak ? .1+.85*v/peak : .1)+'">'+v.toFixed(2)+'</span>').join('');
    const image = slide("이미지 모델이 반응한 위치",'<p>시험 사진을 12칸으로 나눠 한 칸씩 가렸습니다. <strong>'+where+
      '</strong>을 가렸을 때 분류기의 출력 변화가 평균 '+peak.toFixed(3)+'으로 가장 컸습니다.</p>'+
      '<div class="ia-tiles" aria-label="사진 구역별 분류기 출력의 평균 절대 변화">'+tiles+'</div><p>색이 밝을수록 가렸을 때 모델의 반응이 크게 달라진 구역입니다. 실제 결함 위치는 따로 표시해 대조해야 합니다.</p>');
    return {answer,evidence:months.evidence+(temperature?.evidence || '')+importance+ranges+pairEvidence+thresholdEvidence+image};
  }

  function conditionEvidence({model,sensorRun,outsideIds}) {
    const current=model.counts, other=model.secondaryAdvisory, next=other.test;
    const defects=current.tp+current.fn, goods=current.tn+current.fp;
    const detected=next.tp-current.tp, alarms=next.fp-current.fp;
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
      outcome=current.fp===goods ? '두 경보 기준 모두 양품 '+goods+'개 전부를 불량으로 판정했습니다.' :
        '두 경보 기준에서 판정이 같았습니다. 기준을 바꿔도 놓친 불량 '+current.fn+'개와 양품 오경보 '+current.fp+'개는 그대로였습니다.';
    }
    const outside=new Set(outsideIds);
    const outsideFail=sensorRun.ids.filter((id,i)=>outside.has(id) && sensorRun.truth[i]).length;
    const rangeCheck=slide("학습 범위를 벗어난 제품",
      '<p>학습 제품에서 센서별 최솟값과 최댓값을 구했습니다. 시험 제품의 실제 측정값이 한 항목이라도 이 범위를 벗어나면 제품을 한 번만 셌습니다. 빈칸을 채운 값과 SMOTE로 만든 제품은 제외했습니다.</p>'+
      table("센서값이 학습 범위 밖인 시험 제품",["구분","실제 양품","실제 불량"],[
        ["학습 범위 밖",outside.size-outsideFail,outsideFail],["전체 시험 제품",goods,defects]
      ])+'<p>양불은 외관검사 기록을 기준으로 셌습니다. SMOTE로 늘린 표본은 기존 불량에서 만든 값이므로, 실제로 관찰한 불량의 종류는 늘어나지 않습니다.</p>');
    const trial=slide("경보 기준만 바꿔서 해결될까?",'<p><strong>'+outcome+'</strong></p>'+
      table("텍스트 모델의 판정 기준에 따른 결과",["검증에서 기준을 고른 방법","시험 불량 정답","시험 양품 오답"],[
        ['불량 F1 최대',current.tp+'/'+defects+'개',current.fp+'/'+goods+'개'],
        ['불량 '+Math.round(100*other.targetRecall)+'% 이상 검출',next.tp+'/'+defects+'개',next.fp+'/'+goods+'개']
      ])+'<p>기존 예측에 두 기준을 적용한 결과입니다. 두 기준 모두 시험 제품을 보기 전에 학습 자료 안에서 정했습니다.</p>');
    return trial+rangeCheck;
  }

  function overviewLimits() {
    const {overview}=window.RG3_ANALYSIS;
    const answer='<dl class="ia-points"><div><dt>예측의 한계</dt><dd><strong>최대 압력은 알지만, 언제 어디서 덜 채워졌는지는 모릅니다.</strong>'+
      '<span class="ia-why">텍스트 모델은 제품 한 개를 측정값 24개로만 봅니다. 표면 결함의 위치를 직접 볼 수 없습니다. 이미지 모델은 합성 사진의 생성 흔적을, 텍스트 모델은 추가 생산 묶음의 특징을 학습했을 수 있습니다.</span></dd></div>'+
      '<div><dt>개선 방향</dt><dd><strong>① 현재 모델 개선</strong><span class="ia-why">새 생산일의 측정값과 현장 사진으로 경보를 검증합니다.</span>'+
      '<strong>② 오토인코더 실험</strong><span class="ia-why">양품의 공정 패턴만 학습해, 그 패턴에서 벗어난 제품을 찾습니다.</span></dd></div></dl>';
    const improve=slide("현재 모델을 어떻게 개선할까?",
      '<p><strong>입력 보강</strong>　충진 중 압력 곡선을 제품 ID에 연결해 압력이 변한 시점과 지속시간을 기록합니다. 기존 24개 측정값만 쓴 모델과 같은 시험 제품으로 비교합니다.</p>'+
      '<p><strong>불량 사례 확보</strong>　전체 '+overview.total+'개 제품 중 실제 불량은 '+overview.fail+'개입니다. 추가한 생산 묶음의 특징이나 합성 사진의 생성 흔적만으로 판정하는지 확인하려면, 새로운 생산일에 찍은 실제 검사 사진과 측정값으로 다시 시험해야 합니다.</p>'+
      '<p><strong>다른 생산일에서 검증</strong>　학습 자료에서 불량 보강 비율을 바꿔 보고, 별도 검증 제품에서 현장이 허용하는 양품 오답률에 맞춰 판정 기준을 정합니다. 그 기준을 새 생산일에 그대로 적용해 불량을 더 잡는지 확인합니다.</p>');
    const autoencoder=slide("오토인코더를 어떻게 검증할까?",
      '<p><strong>학습</strong>　과거 생산일의 양품만 사용합니다. 학습 양품으로 결측 대치와 표준화를 한 뒤, 오토인코더가 24개 센서값을 압축하고 다시 복원하도록 학습합니다.</p>'+
      '<p><strong>판정</strong>　입력값과 복원값의 평균 절대 차이가 크면 검사 대상으로 표시합니다. 검증 제품에서 허용할 양품 오경보율을 정하고, 이에 맞춰 기존 모델과 오토인코더의 경보 기준을 각각 고정합니다.</p>'+
      '<p><strong>개선 판정</strong>　새 생산일의 같은 제품에 두 모델을 적용합니다. 양품 오경보를 늘리지 않고 실제 불량을 더 잡으면 개선입니다. 양품처럼 복원되는 불량은 놓칠 수 있어 검출 결과를 불량 유형별로 확인합니다. <a href="https://www.tensorflow.org/tutorials/generative/autoencoder#third_example_anomaly_detection" target="_blank" rel="noopener noreferrer">정상 데이터로 이상을 탐지하는 예시</a></p>');
    return {answer,evidence:improve+autoencoder};
  }

  window.RG3Explain={factors,overviewLimits,conditionEvidence};
})();
