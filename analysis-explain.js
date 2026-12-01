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

  function measurements(run,feature) {
    const {features,products}=window.RG3_SENSOR;
    const column=features.findIndex(f=>f.key===feature.key), groups=[[],[]];
    run.ids.forEach((id,i)=>{
      const raw=products[id][column];
      if (Number.isFinite(raw)) groups[run.truth[i]].push(raw);
    });
    return groups;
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

  function pearson(groups) {
    const n = groups[0].length+groups[1].length;
    if (!groups[0].length || !groups[1].length) return null;
    const values = groups.flat();
    const mean = values.reduce((a,b)=>a+b,0)/n, failRate=groups[1].length/n;
    const spread = values.reduce((sum,x)=>sum+(x-mean)**2,0);
    if (!spread) return null;
    return groups[1].reduce((sum,x)=>sum+x-mean,0)/Math.sqrt(spread*n*failRate*(1-failRate));
  }

  // One input changes in each replay. Freeze the other 23 values after imputation.
  function replayTextErrors(run, feature, displayId) {
    const data = window.RG3_SENSOR, column = data.features.findIndex(f=>f.key===feature.key);
    const model = data.models[[run.imputer,run.split,run.model].join("|")];
    const correct = [[],[]], errors = [[],[]];
    run.ids.forEach((id,i)=>{
      const actual=run.truth[i], raw=data.products[id];
      if (!Number.isFinite(raw[column])) return;
      if (run.pred[i]===actual) correct[actual].push(raw[column]);
      else errors[actual].push({id, raw});
    });
    const good = role => role ? "불량" : "양품";
    const fmt = value => Number(value.toFixed(3))+(feature.unit==="s"?"초":" "+escape(feature.unit));
    const trials=errors.map((items, actual)=>{
      const reference=correct[actual].sort((a,b)=>a-b);
      if (!reference.length) return {count:0,hits:0};
      const mid=Math.floor(reference.length/2);
      const value=reference.length%2 ? reference[mid] : (reference[mid-1]+reference[mid])/2;
      let hits=0, first;
      for (const {id,raw} of items) {
        const values=window.RG3Fill(model,raw);
        values[column]=value;
        if (window.RG3Predict(model,values).fail===actual) {
          hits++;
          if (!first) first={id,from:raw[column]};
        }
      }
      return {value, count:items.length, hits, first, actual};
    });
    const changed = [trials[1],trials[0]].find(t=>t.hits);
    const number = escape(feature.label);
    let title, reason;
    if (changed) {
      const {actual,first,value}=changed;
      const mechanism=run.model==="dt" ? "결정나무가 분기를 바꾼 값" : run.model==="rf" ? "나무들의 최종 판정을 바꾼 값" : "MLP의 판정을 바꾼 값";
      title = mechanism+" · "+number;
      reason=displayId(first.id)+"은 실제 "+good(actual)+"입니다. "+number+" 입력만 "+fmt(first.from)+"에서 "+fmt(value)+"로 바꾸자 "+good(1-actual)+" 판정이 "+good(actual)+"으로 바뀌었습니다.";
    } else {
      title="주요 변수 하나를 바꾼 결과";
      const method=run.model==="dt" ? "결정나무는 여러 센서 조건을 차례로 적용합니다." : run.model==="rf" ? "랜덤포레스트는 여러 센서 조건으로 나눈 나무들의 판정을 모읍니다." : "MLP는 24개 센서값에 가중치를 주어 조합합니다.";
      reason=method+" 오답 제품에서 "+number+" 입력 하나를 정답 제품의 대표값으로 바꿔도 오답이 남았습니다.";
    }
    const rows=trials.map((t,y)=>[good(y),Number.isFinite(t.value)?fmt(t.value):"—",t.count+"개",t.hits+"개"]);
    const evidence=slide("센서 하나를 바꾸면 오답이 바뀔까?",
      '<p>시험 제품에서 '+number+' 실측값이 있는 오답을 골랐습니다. 모델이 맞힌 같은 등급의 제품에서 얻은 중앙값으로 이 입력만 교체하고 다시 예측했습니다. 다른 23개 입력은 결측치를 채운 값까지 고정했습니다.</p>'+
      table("한 센서 입력만 교체한 모의 판정",["실제 등급","교체한 값","검토한 오답","정답으로 바뀜"],rows)+
      '<p>값을 바꿨을 때 모델의 판정이 어떻게 변하는지 본 실험입니다. 생산 설비의 설정을 바꾼 실험은 별도로 필요합니다.</p>');
    return {title,reason,evidence};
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

  function textFactors({model,sensorRun,displayId,overview}) {
    const first=model.importance[0], name=escape(first.label);
    const groups=measurements(sensorRun,first), r=pearson(groups);
    const months=monthlyResults(model.byProductionMonth);
    const replay=replayTextErrors(sensorRun, first, displayId);
    const explanation=first.deltaAP>0
      ? "검증에서 "+name+" 값만 제품 간에 섞자 평균 정밀도(AP)가 "+first.deltaAP.toFixed(3)+" 낮아졌습니다. 24개 센서 중 하락 폭이 가장 컸습니다."
      : "이 조합에서 센서 하나를 섞어도 검증 AP가 낮아지지 않았습니다. 아래 값은 감소량 순서의 첫 항목입니다.";
    const title=first.deltaAP>0?"주요 변수":"변수 중요도";
    const correlation=r===null?"":'<small class="ia-correlation">시험 자료 · 피어슨 r = '+r.toFixed(3)+'</small>';
    const answer='<dl class="ia-points"><div><dt>'+title+'</dt><dd><strong>'+name+'</strong><span class="ia-why">'+explanation+'</span>'+correlation+'</dd></div>'+
      '<div><dt>오차 원인 검토 · 입력 교체 실험</dt><dd><strong>'+replay.title+'</strong><span class="ia-why">'+replay.reason+'</span></dd></div></dl>'+months.summary;
    const ranked=model.importance.slice(0,3).map(f=>[escape(f.label),f.deltaAP.toFixed(4)]);
    const importance=slide("주요 변수 선정 근거",
      '<p>검증에서 센서 한 열의 값만 무작위로 섞어 세 번 측정했습니다. 원래 제품과 센서값의 짝이 깨졌을 때 평균 정밀도(AP)가 얼마나 낮아졌는지를 비교했습니다.</p>'+
      table("모델별 순열 중요도 상위 세 센서",["센서","검증 AP 감소량"],ranked)+
      '<p><strong>공정에서의 의미</strong>　'+processMeaning(first.key)+'</p>');
    const strongest=overview.strongestPearson;
    const link=slide("피어슨 상관분석으로 본 센서값",
      '<p>양품을 0, 불량을 1로 두고 '+name+'의 실측값과 외관검사 결과 간 상관계수를 구했습니다. r이 양수이면 값이 큰 쪽에서 불량이 더 자주 나타나는 경향이고, 음수이면 반대 방향입니다.</p>'+
      '<p>선택한 시험 제품 중 측정값이 있는 '+groups.flat().length+'개에서 <strong>'+name+' r = '+(r===null?'계산 불가':r.toFixed(3))+'</strong>입니다. 전처리 후 전체 자료에서 절댓값이 가장 큰 변수는 '+escape(strongest.label)+'(r = '+strongest.rWithFail.toFixed(3)+')였습니다.</p>'+
      '<p>피어슨 r은 한 센서와 양불 사이의 직선 관계를 나타냅니다. 위의 주요 변수는 선택한 모델이 여러 센서를 함께 사용했을 때의 검증 AP 감소량으로 선정했습니다.</p>');
    const temperature=first.key.startsWith('Barrel_Temperature_')?barrelTemperature(groups,sensorRun.ids.length):null;
    return {answer,evidence:importance+replay.evidence+link+months.evidence+(temperature?.evidence || '')};
  }

  const regionName = i => ["위","가운데","아래"][Math.floor(i/4)]+" 줄 "+["왼쪽 끝","왼쪽 두 번째","오른쪽 두 번째","오른쪽 끝"][i%4];

  function imageFactors({image,imageRun}) {
    const areas=imageRun.regionEffects.flat(), peak=Math.max(...areas), area=regionName(areas.indexOf(peak));
    const masked=imageRun.errorMaskCounts;
    const moreGood=image.counts.fp>=image.counts.fn;
    const corrections=moreGood?masked?.fpToGood:masked?.fnToFail;
    const truth=moreGood?"양품":"불량", original=moreGood?"불량":"양품";
    const errors=moreGood?image.counts.fp:image.counts.fn;
    const most=corrections?Math.max(...corrections):0;
    const region=most?regionName(corrections.indexOf(most)):"";
    const name=imageRun.model.toUpperCase();
    const title=most ? region+"의 모양·색에 민감" : (name==="MLP"?"픽셀 위치에 민감한 구조":"작은 자국을 줄여 보는 구조");
    const reason=most
      ? name+(name==="CNN"?"이 ":"가 ")+original+"으로 잘못 본 "+truth+" "+errors+"장 중 "+most+"장은 이 칸만 가리자 "+truth+"으로 돌아왔습니다. 모델이 이 구역의 색이나 윤곽을 판정의 단서로 사용했을 가능성이 있습니다."
      : (name==="MLP"?"MLP는 각 위치의 픽셀 색에 서로 다른 가중치를 줍니다. 제품 윤곽이 조금 이동하면 같은 모양에도 반응이 달라질 수 있습니다.":"CNN은 사진을 여러 번 줄여 특징을 모읍니다. 작은 가스 자국은 이 과정에서 약해질 수 있습니다.");
    const ranking=areas.map((v,i)=>'<span title="'+regionName(i)+' · '+v.toFixed(4)+'" style="--intensity:'+(peak ? .1+.85*v/peak : .1)+'">'+v.toFixed(2)+'</span>').join('');
    const answer='<dl class="ia-points"><div><dt>주요 이미지 영역 · '+name+'</dt><dd><strong>'+area+'</strong><span class="ia-why">사진을 12칸으로 나눠 한 칸씩 가렸습니다. 이 칸을 가리자 모델 출력이 평균 '+(100*peak).toFixed(1)+'%p 변해 영향이 가장 컸습니다.</span></dd></div>'+
      '<div><dt>오차 원인 '+(most?'검토 · 가림 실험':'후보')+'</dt><dd><strong>'+title+'</strong><span class="ia-why">'+reason+'</span></dd></div></dl>';
    const evidence=slide("이미지 모델이 참고한 위치",
      '<p>'+name+'의 시험 사진 '+imageRun.ids.length+'장을 3행 4열로 나눴습니다. 각 칸을 학습 사진의 평균색으로 덮기 전후, 불량으로 분류하는 모델 출력(0~1)이 달라진 크기를 모든 시험 제품에서 평균 냈습니다.</p>'+
      '<div class="ia-tiles" aria-label="구역별 모델 출력의 평균 절대 변화">'+ranking+'</div><p>가장 큰 변화는 '+area+'에서 '+peak.toFixed(3)+'이었습니다. 한 칸에는 제품의 표면과 배경이 함께 들어갈 수 있습니다.</p>')+
      (masked ? slide("어느 영역이 오답에 영향을 줬나?",
        '<p>같은 '+name+'와 같은 판정 기준으로, 원래 틀린 사진에 한 칸씩 가림을 적용했습니다. 표는 등급별로 정답으로 바뀐 사진이 가장 많은 칸입니다.</p>'+
        table("가림에 따라 바뀐 오답",["실제 등급","가린 칸","정답으로 변경 / 원래 오답"],
          [[masked.fpToGood,"양품",image.counts.fp],[masked.fnToFail,"불량",image.counts.fn]].map(([v,label,n])=>{
            const max=Math.max(...v);return [label,max?regionName(v.indexOf(max)):"—",max+" / "+n];}))+
        '<p>가림은 사진에 인위적인 변화도 만듭니다. 이 결과는 어느 위치에 모델이 민감한지를 보여 줍니다. 실제 결함과의 일치 여부는 위치 표시가 있는 사진으로 검증할 수 있습니다.</p>'):'');
    return {answer,evidence};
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
    const answer='<dl class="ia-points"><div><dt>예측의 한계</dt><dd><strong>작업장 기온이 달라지면 같은 설정으로 만든 제품도 다르게 식을 수 있습니다.</strong>'+
      '<span class="ia-why">작업장이 추워지면 금형에서 꺼낸 제품 표면이 더 빨리 식을 수 있습니다. 부위마다 식는 속도가 달라지면 수축 차이로 제품이 휠 수 있습니다. 현재 모델은 실내 온도를 입력받지 않습니다.</span></dd></div>'+
      '<div><dt>개선 방향</dt><dd><strong>사출기 옆에 온도계 설치</strong><span class="ia-why">제품마다 생산 시각의 실내 온도를 기록하고, 다른 생산일에도 예측이 맞는지 확인합니다.</span>'+
      '<strong>대안 모델 · 오토인코더</strong><span class="ia-why">양품 센서값만 학습합니다. 새 제품의 센서값을 복원했을 때 원래 값과 차이가 크면 검사 대상으로 표시합니다.</span></dd></div></dl>';
    const improve=slide("작업장 기온이 예측에 영향을 주는지 어떻게 확인할까?",
      '<p><strong>지금 측정한 온도</strong>　24개 입력에는 배럴·호퍼 온도와 금형 두 지점의 온도가 있습니다. 작업장 기온은 기록하지 않아 이번 시험에서 계절의 영향은 따로 측정하지 못했습니다.</p>'+
      '<p><strong>현장 측정</strong>　사출기 옆에 온도계를 설치하고, 생산 시각을 기준으로 실내 온도와 금형 온도, 냉각 후 외관검사 결과를 같은 제품 ID에 연결합니다. 부위마다 식는 속도가 다르면 제품이 휠 수 있습니다. <a href="https://help.autodesk.com/cloudhelp/2016/ENU/MoldflowAdviser-UsersGuide/files/GUID-D8F1A55B-76D6-4158-A6FC-03937B9C3DCE.htm" target="_blank" rel="noopener noreferrer">Autodesk 금형 냉각 해설</a></p>'+
      '<p><strong>검증</strong>　기온이 다른 생산일의 양품과 불량을 모읍니다. 기존 모델과 실내 온도를 추가해 학습한 모델을 같은 새 생산일에 시험하고, 불량 정답 수와 양품 오답 수를 비교합니다.</p>');
    const autoencoder=slide("대안 모델로 양품만 학습하면 어떻게 판정할까?",
      '<p><strong>학습</strong>　외관검사를 통과한 제품으로 학습합니다. 오토인코더는 24개 센서값을 압축한 다음 원래 값으로 복원하는 연습을 합니다.</p>'+
      '<p><strong>판정</strong>　센서별 단위를 표준화한 뒤 원래 값과 복원값의 평균 절대 차이를 계산합니다. 검증용 양품에서 정한 기준보다 차이가 크면 외관검사를 요청합니다.</p>'+
      '<p><strong>비교</strong>　두 모델의 기준은 검증 자료에서 같은 양품 오답률을 목표로 정합니다. 새 생산일에는 정해 둔 기준을 그대로 써서 두 모델이 불량을 몇 개 잡고 양품을 몇 개 잘못 선별하는지 확인합니다. <a href="https://www.tensorflow.org/tutorials/generative/autoencoder#third_example_anomaly_detection" target="_blank" rel="noopener noreferrer">TensorFlow 오토인코더 예시</a></p>');
    return {answer,evidence:improve+autoencoder};
  }

  window.RG3Explain={textFactors,imageFactors,overviewLimits,conditionEvidence};
})();
