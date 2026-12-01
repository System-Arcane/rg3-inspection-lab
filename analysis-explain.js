(() => {
  "use strict";
  const escape = value => String(value).replace(/[&<>"']/g, ch => ({
    "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"
  })[ch]);

  function slide(title, contents) {
    return '<section data-ia-slide="'+title+'"><h3>'+title+'</h3>'+contents+'</section>';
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

  function pearson(groups) {
    const n = groups[0].length+groups[1].length;
    if (!groups[0].length || !groups[1].length) return null;
    const values = groups.flat();
    const mean = values.reduce((a,b)=>a+b,0)/n, failRate=groups[1].length/n;
    const spread = values.reduce((sum,x)=>sum+(x-mean)**2,0);
    if (!spread) return null;
    return groups[1].reduce((sum,x)=>sum+x-mean,0)/Math.sqrt(spread*n*failRate*(1-failRate));
  }

  function textFactors({model,sensorRun}) {
    const first=model.importance[0], name=escape(first.label);
    const r=pearson(measurements(sensorRun,first));
    const explanation=first.deltaAP>0
      ? "검증에서 "+name+" 값만 제품 간에 섞자 평균 정밀도(AP)가 "+first.deltaAP.toFixed(3)+" 낮아졌습니다. 24개 센서 중 하락 폭이 가장 컸습니다."
      : "각 센서값을 섞기 전후의 검증 AP를 비교했습니다. 이 조합에서는 AP를 떨어뜨린 센서가 없었습니다.";
    const correlation=r===null?"":'<small class="ia-correlation">피어슨 r = '+r.toFixed(3)+' · 시험 제품의 센서값과 양불(양품 0, 불량 1)</small>';
    const reasons={
      dt:["센서값이 같은 구간에 속한 제품", "결정나무는 학습한 기준값으로 제품을 나눕니다. 외관이 달라도 같은 분기를 거친 제품에는 같은 판정을 내립니다."],
      rf:["여러 나무가 같은 생산 조건을 단서로 학습", "불량이 특정 생산 조건에 몰리면 여러 나무가 그 조건을 불량의 특징으로 배울 수 있습니다. 다른 조건에서 생긴 불량에는 양품 판정이 모일 수 있습니다."],
      mlp:["학습 때 함께 나타난 센서값 조합", "MLP는 여러 센서값의 조합으로 양불을 배웁니다. 학습 때 양품에 흔했던 조합으로 생산된 제품은 표면에 결함이 생겨도 양품으로 판단할 수 있습니다."]
    };
    const [cause,why]=reasons[sensorRun.model];
    const gap='<small class="ia-correlation">AUC · 학습 '+model.trainingFit.rocAuc.toFixed(3)+' / 교차검증 '+model.validationRocAuc.toFixed(3)+'</small>';
    const answer='<dl class="ia-points"><div><dt>'+(first.deltaAP>0?"주요 변수":"변수 중요도")+'</dt><dd><strong>'+name+'</strong><span class="ia-why">'+explanation+'</span>'+correlation+'</dd></div>'+
      '<div><dt>오차 원인</dt><dd><strong>'+cause+'</strong><span class="ia-why">'+why+'</span>'+gap+'</dd></div></dl>';
    return {answer};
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
    const answer='<dl class="ia-points"><div><dt>주요 이미지 영역 · '+name+'</dt><dd><strong>'+area+'</strong><span class="ia-why">사진을 12칸으로 나눠 한 칸씩 가렸습니다. 이 칸을 가리자 모델 출력이 평균 '+(100*peak).toFixed(1)+'%p 변해 영향이 가장 컸습니다.</span></dd></div>'+
      '<div><dt>오차 원인 '+(most?'검토 · 가림 실험':'후보')+'</dt><dd><strong>'+title+'</strong><span class="ia-why">'+reason+'</span></dd></div></dl>';
    return {answer};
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

  window.RG3Explain={textFactors,imageFactors,overviewLimits};
})();
