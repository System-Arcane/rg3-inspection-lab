(() => {
  "use strict";

  const escape = text => String(text).replace(/[&<>"']/g, ch => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[ch]));

  function grid(headers, rows, label) {
    return '<table aria-label="'+label+'"><thead><tr>'+headers.map(h=>'<th scope="col">'+h+'</th>').join('')+
      '</tr></thead><tbody>'+rows.map(cells=>'<tr><th scope="row">'+cells[0]+'</th>'+
        cells.slice(1).map(value=>'<td>'+value+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
  }
  function slide(key, label, title, contents) {
    return '<section class="ia-case-part" data-case-part="'+key+'" data-ia-slide="'+label+'"><h3>'+title+'</h3>'+contents+'</section>';
  }
  function lines(...sentences) {
    return sentences.filter(Boolean).map(sentence=>'<span class="ia-line">'+sentence+'</span>').join(' ');
  }
  function paragraph(...sentences) {
    return '<p>'+lines(...sentences)+'</p>';
  }

  function modelProfile(run, name) {
    const entry = window.RG3_ANALYSIS.runs[[run.imputer || "image", run.split, run.model].join("|")];
    const {tp, fp, fn, tn} = entry.counts;
    return {run, name, entry, tp, fp, fn, tn, f1: 2*tp/(2*tp+fp+fn)};
  }

  const splitNames = {random:"단순임의", systematic:"계통", stratified:"층화"};
  const mean = values => values.reduce((total,v)=>total+v,0)/values.length;

  function overview() {
    const families = new Map(), labels={dt:"결정나무",rf:"랜덤포레스트",mlp:"MLP",cnn:"CNN"};
    for (const run of [...window.RG3_SENSOR.runs,...window.RG3_VISION.runs]) {
      const name=(run.imputer?"텍스트 ":"이미지 ")+labels[run.model];
      if (!families.has(name)) families.set(name,[]);
      const profile=modelProfile(run,name);
      profile.auc=window.RG3Roc(run).auc;
      families.get(name).push(profile);
    }
    const splits=Object.keys(splitNames);
    const ranked=Array.from(families,([name,profiles])=>{
      const bySplit=splits.map(split=>profiles.filter(p=>p.run.split===split));
      const f1=bySplit.map(group=>mean(group.map(p=>p.f1)));
      const auc=bySplit.map(group=>mean(group.map(p=>p.auc)));
      return {name,profiles,f1,auc,meanF1:mean(f1),meanAuc:mean(auc)};
    }).sort((a,b)=>b.meanF1-a.meanF1);
    const imagePairs = splits.map(split=>({
      split, cnn:families.get("이미지 CNN").find(p=>p.run.split===split),
      mlp:families.get("이미지 MLP").find(p=>p.run.split===split)
    }));
    const spatial = window.RG3_VISION.spatialControl.splits;
    const splitProfiles=ranked.flatMap(f=>f.profiles.filter(p=>p.run.split==="stratified"));
    const byValidation=(a,b)=>b.run.ap-a.run.ap;
    const textCandidates=splitProfiles.filter(p=>p.run.imputer).sort(byValidation);
    const imageCandidates=splitProfiles.filter(p=>!p.run.imputer).sort(byValidation);
    const [text]=textCandidates, [photo]=imageCandidates;
    const imputerNames={mean:"평균값",median:"중앙값",tree:"결정나무",linear:"선형회귀"};
    function reason(family, high) {
      const examples=family.profiles.filter(p=>p.run.split==="stratified");
      const example=examples.reduce((a,b)=>a.run.ap>=b.run.ap?a:b);
      let method, condition="층화추출";
      if (example.run.imputer) {
        condition+=" · "+imputerNames[example.run.imputer]+" 대치";
        if (high && example.run.model==="rf") {
          const {split,imputer}=example.run;
          const data=window.RG3_SENSOR;
          const model=data.models[[imputer,split,"rf"].join("|")];
          const tree=data.runs.find(r=>r.imputer===imputer && r.split===split && r.model==="dt");
          const missed=new Set(tree.ids.filter((id,i)=>tree.truth[i] && !tree.pred[i]));
          const found=example.run.ids.filter((id,i)=>missed.has(id) && example.run.pred[i]).length;
          const firstSensors=new Map();
          for (const nodes of model.forest) {
            if (nodes[0].length===1) continue;
            const name=data.features[nodes[0][0]].label;
            firstSensors.set(name,(firstSensors.get(name) || 0)+1);
          }
          const sensors=[...firstSensors].sort((a,b)=>b[1]-a[1]).slice(0,2).map(([name])=>escape(name));
          return lines("결정나무는 제품 하나를 한 경로로 판정함.",
            sensors.length===2 ? "랜덤포레스트에서는 어떤 나무는 "+sensors[0]+"부터, 어떤 나무는 "+sensors[1]+"부터 확인함." : "",
            "나무 "+model.forest.length+"개의 예측을 평균내므로 한 나무가 놓친 불량도 잡을 수 있음.",
            condition+"에서 결정나무가 놓친 불량 "+missed.size+"개 중 랜덤포레스트는 "+found+"개를 찾아냄.");
        }
        const first=example.entry.importance[0];
        method=first.deltaAP>0
          ? "이 조건에서 모델이 가장 많이 참고한 값은 "+escape(first.label)+"임."
          : "검증에서 뚜렷한 영향을 보인 개별 센서는 없었음.";
        const fit=example.entry.trainingFit?.rocAuc, valid=example.entry.validationRocAuc;
        const months=Object.entries(example.entry.byProductionMonth || {}).filter(([,c])=>c.tp+c.fn>0);
        const caught=months.find(([,c])=>c.fn===0), missed=months.find(([,c])=>c.tp===0);
        if (high && caught && missed) {
          return lines(method,Number(caught[0].slice(5))+"월 불량 "+caught[1].tp+"개는 모두 잡았고, "+
            Number(missed[0].slice(5))+"월 불량 "+missed[1].fn+"개는 모두 놓침.","특정 생산월의 공정 조건을 구분한 결과일 수 있음.");
        }
        if (!high && Number.isFinite(fit) && Number.isFinite(valid) && fit-valid>0.1) {
          method="학습 AUC "+fit.toFixed(2)+", 교차검증 AUC "+valid.toFixed(2)+"로 새 제품에서 구분 능력이 떨어짐.";
        }
      } else {
        method=example.run.model==="cnn"
          ? "CNN은 사진 여러 위치에서 몰딩 윤곽이나 표면 자국 같은 모양을 찾음."
          : "이미지 MLP는 사진을 한 줄로 펼쳐 각 위치의 색을 조합함.";
        if (!high && example.run.model==="mlp") {
          const atHalf=example.run.scores.filter((s,i)=>s>=.5 && !example.run.truth[i]).length;
          const threshold=example.run.threshold.toFixed(3);
          return lines("MLP는 같은 흠집도 위치가 달라지면 다른 픽셀에서 그 모양을 다시 학습해야 함.",
            "층화추출에서 선택한 불량 경보 기준은 약 <b>"+threshold+"</b>임.",
            "모델 출력이 이 값 이상이면 불량으로 판정함.",
            example.run.threshold<.5 && example.fp>atHalf ? "같은 양품 "+(example.fp+example.tn)+"장 중 기준 0.50에서는 "+atHalf+"장, 선택한 기준에서는 "+example.fp+"장에 경보를 냄." : "");
        }
      }
      return lines(method,condition+"에서 불량 "+(example.tp+example.fn)+"개 중 "+example.tp+
        "개를 잡았고, 양품 "+(example.tn+example.fp)+"개 중 "+example.fp+"개에 경보를 냄.");
    }
    function point(label,family,high) {
      return '<div><dt>'+label+'</dt><dd><strong>'+family.name+'</strong> <small>평균 F1 '+family.meanF1.toFixed(3)+
        '</small><span class="ia-why"><b>이유 : </b>'+reason(family,high)+'</span></dd></div>';
    }
    const chosenImputer=imputerNames[text.run.imputer];
    const photoHits=new Set(photo.run.ids.filter((id,i)=>photo.run.truth[i] && photo.run.pred[i]));
    const sharedHits=text.run.ids.filter((id,i)=>text.run.truth[i] && text.run.pred[i] && photoHits.has(id)).length;
    const percent=(part,total)=>total ? (100*part/total).toFixed(1)+'%' : '산출 불가';
    const metrics=[
      [labels[photo.run.model]+'이 잡은 불량 중 공동 검출',sharedHits,photoHits.size],
      ['전체 불량 중 검출 · Recall',text.tp,text.tp+text.fn],
      ['양품 오답',text.fp,text.fp+text.tn]
    ];
    const useCase='<p class="ia-screening ia-paired-recall"><strong id="ia-paired-question">'+
      (photoHits.size?percent(sharedHits,photoHits.size)+' · ':'')+'이미지 모델이 잡은 불량을 텍스트 모델도 잡았나?</strong>'+
      lines('층화추출에서 검증 <abbr title="실제 불량이 예측 순위 앞쪽에 모일수록 높은 지표">평균 정밀도(AP)</abbr>가 가장 높은 모델을 각각 선정함. '+text.name+"("+chosenImputer+" 대치, "+text.run.ap.toFixed(3)+"), "+photo.name+"("+photo.run.ap.toFixed(3)+").",
        photoHits.size ? photo.name+"이 잡은 실제 불량 "+photoHits.size+"개 중 "+sharedHits+"개를 "+text.name+"도 외관검사 전에 검출함." : "시험에서 이미지 모델이 맞힌 불량이 없어 공동 검출 비율을 계산할 수 없음.",
        "전체 불량 "+(text.tp+text.fn)+"개 중 "+text.tp+"개를 검출함(Recall "+percent(text.tp,text.tp+text.fn)+").",
        "양품 "+(text.fp+text.tn)+"개 중 "+text.fp+"개를 불량으로 판정함(양품 오답 "+percent(text.fp,text.fp+text.tn)+").",
        sharedHits ? "외관검사 전에 먼저 확인할 제품을 고르는 데 활용할 수 있음." : "")+'</p>';
    const answer=useCase+'<dl class="ia-points">'+point('성능이 우수한 모델',ranked[0],true)+
      point('성능이 낮은 모델',ranked[ranked.length-1],false)+'</dl>';
    const headers=['모델',...Object.values(splitNames),'평균'];
    const sameCutoff=splitProfiles.filter(p=>p.run.imputer===text.run.imputer).map(p=>{
      const found=p.run.scores.filter((s,i)=>s>=.5 && p.run.truth[i]).length;
      const falseAlarms=p.run.scores.filter((s,i)=>s>=.5 && !p.run.truth[i]).length;
      return [p.name,found+' / '+(p.tp+p.fn),falseAlarms+' / '+(p.fp+p.tn)];
    });
    const f1=slide('overall-f1','전체 모델 F1 비교','세 추출 방식에서 실제 불량을 얼마나 잘 구분했나?',
      grid(headers,ranked.map(f=>[f.name,...[...f.f1,f.meanF1].map(n=>n.toFixed(3))]),'세 추출 방식별 시험 F1과 평균')+
      paragraph('텍스트 모델은 각 추출 방식에서 네 결측치 처리법의 F1을 먼저 평균냄.','마지막 열은 세 추출 방식의 평균임.','상단 사례는 층화추출 결과이며, 텍스트 모델의 대치 방법은 학습 검증 AP로 선정함.')+
      '<h4>판정 기준을 같게 두면?</h4>'+paragraph('위 F1은 모델마다 검증에서 고른 판정 기준을 적용한 결과임.','아래 표는 층화추출 · '+chosenImputer+' 대치에서 세 모델 모두 기준을 0.50으로 맞춰 같은 시험 제품을 다시 판정한 결과임.')+
      grid(['텍스트 모델','불량 정답 / 실제 불량','양품 오답 / 실제 양품'],sameCutoff,'같은 기준 0.50에서 텍스트 모델 간 판정 비교'));
    const auc=slide('overall-auc','전체 모델 AUC 비교','판정 기준을 바꿔 보아도 양품과 불량을 구분할 수 있나?',
      grid(headers,ranked.map(f=>[f.name,...[...f.auc,f.meanAuc].map(n=>n.toFixed(3))]),'세 추출 방식별 시험 ROC AUC와 평균')+
      paragraph('AUC는 1에 가까울수록 양품과 불량을 잘 구분하며, 0.5는 무작위 분류 수준임.','F1과 같은 방식으로 평균을 계산함.'));
    const cnn=families.get('이미지 CNN');
    const reasons=[...new Set(cnn.flatMap(p=>p.entry.reasons.map(r=>r.reason)))];
    const rows=splits.map(split=>{
      const p=cnn.find(profile=>profile.run.split===split);
      return [splitNames[split],...reasons.map(name=>{
        const r=p.entry.reasons.find(x=>x.reason===name);
        return r?.total?r.detected+' / '+r.total:'—';
      }),p.fp+' / '+(p.fp+p.tn)];
    });
    const types=slide('overall-types','이미지 CNN의 불량 유형별 판정','이미지 CNN은 어떤 불량을 잡았나?',
      grid(['추출 방식',...reasons.map(escape),'양품 오답 / 양품'],rows,'이미지 CNN의 유형별 불량 정답 수와 양품 오답 수')+
      paragraph('불량 유형별 값은 검출 수 / 실제 불량 수임.','같은 CNN도 학습 자료와 시험 제품이 달라지면 검출 결과가 달라짐.','— 표시는 해당 유형의 시험 제품이 없음을 뜻함.'));
    const pairRows=imagePairs.flatMap(({split,cnn,mlp})=>[cnn,mlp].map(m=>[
      splitNames[split],m.run.model.toUpperCase(),m.tp+" / "+(m.tp+m.fn),m.fp+" / "+(m.fp+m.tn),
      m.tp+m.fp?(100*m.tp/(m.tp+m.fp)).toFixed(1)+"%":"경보 없음",m.f1.toFixed(3)]));
    const comparison=slide('image-errors','같은 사진의 오답 비교','같은 제품을 본 CNN과 이미지 MLP는 무엇을 맞혔나?',
      grid(['추출','이미지 모델','불량 정답 / 불량','양품 오답 / 양품','불량 정밀도','F1'],pairRows,'같은 시험 사진에 대한 CNN과 이미지 MLP의 판정')+
      paragraph('F1은 불량을 얼마나 잡았는지와 불량 경보 중 실제 불량의 비율을 함께 반영함.','같은 추출 방식의 두 모델은 같은 제품 사진으로 시험함.'));
    const spatialRows = splits.map(split => [splitNames[split],
      spatial[split].originalAuc.toFixed(3), spatial[split].permutedAuc.toFixed(3)]);
    const shapeTest = slide('pixel-layout','사진의 픽셀 배치 실험','사진의 모양이 CNN의 양불 구분에 도움이 됐나?',
      grid(['추출 방식','원래 사진 AUC','픽셀을 섞은 사진 AUC'],spatialRows,'같은 제품에서 픽셀 배치에 따른 CNN 판별력 비교')+
      paragraph('각 픽셀의 색을 유지한 채 모든 사진에 같은 방식으로 픽셀 위치를 섞음.','같은 CNN을 같은 제품으로 다시 학습하고 시험함.','AUC가 클수록 양품과 불량을 잘 구분함.')+
      paragraph('세 추출 방식 중 원래 사진의 AUC가 더 높았던 경우는 '+splits.filter(split=>spatial[split].originalAuc>spatial[split].permutedAuc).length+'개임.','이 비교로 픽셀 배치가 판별에 미친 영향을 확인함.'));
    const candidate=p=>p.name+(p.run.imputer?' ('+imputerNames[p.run.imputer]+')':'')+' · '+p.run.ap.toFixed(3);
    const common=slide('paired-recall','같은 제품에서 비교','이미지 모델이 맞힌 불량을 센서값만으로 미리 찾았나?',
      paragraph('양품과 불량의 비율을 유지하도록 층화추출을 적용함.','시험 전에 학습 자료를 세 묶음으로 나눠 교차검증하고, 텍스트와 이미지에서 각각 AP가 가장 높은 모델을 선정함.','평균 정밀도(AP)는 모델이 불량일 가능성이 높다고 본 제품 중 앞순위에 실제 불량이 얼마나 모였는지를 나타냄.')+
      grid(['비교 대상','검증 AP 1위','검증 AP 2위'],[
        ['텍스트 '+textCandidates.length+'개 조합',candidate(text),candidate(textCandidates[1])],
        ['이미지 '+imageCandidates.length+'개 모델',candidate(photo),candidate(imageCandidates[1])]
      ],'층화추출에서 입력별 검증 AP 상위 두 모델')+
      '<h4>같은 시험 제품 '+text.run.ids.length+'개에서 확인한 결과</h4>'+
      grid(['센서 모델 판정','제품 수','비율'],metrics.map(([label,part,total])=>
        [label,part+' / '+total,percent(part,total)]),'공동 검출과 텍스트 모델의 시험 결과')+
      paragraph('외관검사 기록을 정답으로 삼고 같은 제품 ID의 판정을 대조함.','이미지 평가에는 추가 불량의 합성 이미지가 포함됨.','센서값으로 먼저 검사할 제품을 선별하는 데 활용할 수 있음.','출하에 적용하려면 새로운 생산일에도 놓친 불량과 양품 오답이 현장의 허용 범위에 드는지 확인해야 함.'));
    const mlp=families.get('이미지 MLP').find(p=>p.run.split==='stratified');
    const atHalf=mlp.run.scores.reduce((counts,s,i)=>{
      if (s>=.5) counts[mlp.run.truth[i]]++;
      return counts;
    },[0,0]);
    const position=mlp.run.translationCheck;
    const imageCheck=slide('image-threshold','이미지 MLP의 경보 원인','같은 사진에서 판정 기준만 바꾸면?',
      paragraph('층화추출에서는 학습 검증 F1이 가장 높은 '+mlp.run.threshold.toFixed(3)+'을 경보 기준으로 선정함.','같은 MLP와 같은 시험 사진에서 기준 0.50을 적용한 판정과 비교함.')+
      grid(['판정 기준','불량 정답','양품 오답'],[['0.50',atHalf[1]+'개',atHalf[0]+'개'],[mlp.run.threshold.toFixed(3)+' (검증에서 선택)',mlp.tp+'개',mlp.fp+'개']],'층화추출 이미지 MLP의 판정 기준 대조')+
      (position?paragraph('위치의 영향도 별도로 확인함.','원래 사진을 왼쪽과 오른쪽으로 각각 '+position.pixels+'픽셀 옮기고 가장자리 색을 채움.','한 방향 이상에서 판정이 바뀐 제품은 '+mlp.run.ids.length+'개 중 '+position.changed+'개임.','처음에 불량으로 판정한 양품 '+mlp.fp+'개 중 '+position.falseAlarmsCleared+'개가 양품 판정으로 바뀜.'):''));
    return {answer,evidence:common+imageCheck+comparison+shapeTest+f1+auc+types};
  }

  window.RG3Cases = {overview};
})();
