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
          return "센서 조합을 달리한 나무 "+model.forest.length+"개의 판단을 모아, 단일 결정나무가 놓친 불량 "+missed.size+"개 중 "+found+"개를 찾았습니다.";
        }
        const first=example.entry.importance[0];
        method=first.deltaAP>0
          ? "이 조건에서 모델이 가장 많이 참고한 값은 "+escape(first.label)+"입니다."
          : "검증에서는 센서 한 개의 뚜렷한 영향이 확인되지 않았습니다.";
        const fit=example.entry.trainingFit?.rocAuc, valid=example.entry.validationRocAuc;
        const months=Object.entries(example.entry.byProductionMonth || {}).filter(([,c])=>c.tp+c.fn>0);
        const caught=months.find(([,c])=>c.fn===0), missed=months.find(([,c])=>c.tp===0);
        if (high && caught && missed) {
          return method+" "+Number(caught[0].slice(5))+"월 불량 "+caught[1].tp+"개는 모두 잡았고, "+
            Number(missed[0].slice(5))+"월 불량 "+missed[1].fn+"개는 모두 놓쳤습니다. 특정 생산월의 공정 조건을 구분한 결과일 수 있습니다.";
        }
        if (!high && Number.isFinite(fit) && Number.isFinite(valid) && fit-valid>0.1) {
          method="학습 AUC "+fit.toFixed(2)+", 교차검증 AUC "+valid.toFixed(2)+"로 새 제품에서 구분 능력이 떨어졌습니다.";
        }
      } else {
        method=example.run.model==="cnn"
          ? "CNN은 사진 여러 위치에서 몰딩 윤곽이나 표면 자국 같은 모양을 찾습니다."
          : "이미지 MLP는 사진을 한 줄로 펼쳐 각 위치의 색을 조합합니다.";
        if (!high && example.run.model==="mlp") {
          const atHalf=example.run.scores.filter((s,i)=>s>=.5 && !example.run.truth[i]).length;
          const threshold=example.run.threshold.toFixed(3);
          const criterion=example.run.threshold<.5 && example.fp>atHalf
            ? "경보 기준을 "+threshold+"로 낮추자 양품 오답이 늘었습니다."
            : "경보 기준은 "+threshold+"입니다.";
          return "흠집 위치가 바뀌면 같은 모양도 다시 배워야 합니다. "+criterion;
        }
      }
      return method+" "+condition+"에서 불량 "+(example.tp+example.fn)+"개 중 "+example.tp+
        "개를 잡았고, 양품 "+(example.tn+example.fp)+"개 중 "+example.fp+"개에 경보를 냈습니다.";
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
    const useCase='<div class="ia-paired-recall"><h2 id="ia-paired-question">외관검사 전, 센서값으로 몇 개를 찾았나?</h2>'+
      '<p class="ia-selection">층화추출 · 검증 AP 각 1위 <b>'+text.name+'</b> ('+chosenImputer+' 대치, '+text.run.ap.toFixed(3)+
      ') · <b>'+photo.name+'</b> ('+photo.run.ap.toFixed(3)+')</p>'+
      '<dl class="ia-test-metrics">'+metrics.map(([label,part,total])=>'<div><dt>'+label+'</dt><dd><strong>'+
        percent(part,total)+'</strong> <span>'+part+' / '+total+'개</span></dd></div>').join('')+'</dl></div>';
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
      '<p>텍스트 모델은 각 추출 방식에서 네 결측치 처리법의 F1을 먼저 평균냈습니다. 마지막 열은 세 추출 방식의 평균입니다. 위 설명의 사례는 층화추출이며, 텍스트 모델의 대치 방법은 해당 모델의 학습 검증 AP로 골랐습니다.</p>'+
      '<h4>판정 기준을 같게 두면?</h4><p>위 F1은 모델마다 검증에서 고른 기준을 사용합니다. 아래는 층화추출 · '+chosenImputer+' 대치에서 세 모델의 판정 기준을 모두 0.50으로 맞춰 같은 시험 제품을 다시 판정한 결과입니다.</p>'+
      grid(['텍스트 모델','불량 정답 / 실제 불량','양품 오답 / 실제 양품'],sameCutoff,'같은 기준 0.50에서 텍스트 모델 간 판정 비교'));
    const auc=slide('overall-auc','전체 모델 AUC 비교','판정 기준을 바꿔 보아도 양품과 불량을 구분할 수 있나?',
      grid(headers,ranked.map(f=>[f.name,...[...f.auc,f.meanAuc].map(n=>n.toFixed(3))]),'세 추출 방식별 시험 ROC AUC와 평균')+
      '<p>AUC는 1에 가까울수록 양불을 잘 구분하며 0.5는 무작위 수준입니다. F1과 같은 방식으로 평균을 냈습니다.</p>');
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
      '<p>불량 유형 열은 검출 수 / 실제 불량 수입니다. 같은 이미지 CNN도 시험 제품과 학습 자료가 달라지면 검출 결과가 달라졌습니다. —는 해당 유형이 시험에 없었다는 뜻입니다.</p>');
    const pairRows=imagePairs.flatMap(({split,cnn,mlp})=>[cnn,mlp].map(m=>[
      splitNames[split],m.run.model.toUpperCase(),m.tp+" / "+(m.tp+m.fn),m.fp+" / "+(m.fp+m.tn),
      m.tp+m.fp?(100*m.tp/(m.tp+m.fp)).toFixed(1)+"%":"경보 없음",m.f1.toFixed(3)]));
    const comparison=slide('image-errors','같은 사진의 오답 비교','같은 제품을 본 CNN과 이미지 MLP는 무엇을 맞혔나?',
      grid(['추출','이미지 모델','불량 정답 / 불량','양품 오답 / 양품','불량 정밀도','F1'],pairRows,'같은 시험 사진에 대한 CNN과 이미지 MLP의 판정')+
      '<p>F1은 불량을 몇 개 잡았는지와 불량 경보를 얼마나 믿을 수 있는지를 함께 평가합니다. 같은 추출 방식의 두 모델은 같은 제품 사진으로 시험했습니다.</p>');
    const spatialRows = splits.map(split => [splitNames[split],
      spatial[split].originalAuc.toFixed(3), spatial[split].permutedAuc.toFixed(3)]);
    const shapeTest = slide('pixel-layout','사진의 픽셀 배치 실험','사진의 모양이 CNN의 양불 구분에 도움이 됐나?',
      grid(['추출 방식','원래 사진 AUC','픽셀을 섞은 사진 AUC'],spatialRows,'같은 제품에서 픽셀 배치에 따른 CNN 판별력 비교')+
      '<p>각 픽셀의 색을 그대로 두고 위치만 같은 순서로 뒤섞었습니다. 같은 CNN을 같은 제품으로 다시 학습한 뒤 시험했습니다. AUC가 클수록 양품과 불량을 잘 구분합니다.</p>'+
      '<p>세 추출 방식 중 원래 사진의 AUC가 더 높았던 경우는 '+splits.filter(split=>spatial[split].originalAuc>spatial[split].permutedAuc).length+'개입니다. 이 실험은 사진의 배치가 판별에 미친 영향을 확인합니다.</p>');
    const candidate=p=>p.name+(p.run.imputer?' ('+imputerNames[p.run.imputer]+')':'')+' · '+p.run.ap.toFixed(3);
    const common=slide('paired-recall','모델 선정과 시험 결과','왜 이 두 모델을 비교했나?',
      '<p>양품과 불량의 비율을 유지하는 층화추출을 사용했습니다. 시험 전에 학습 자료를 세 묶음으로 나눠 교차검증하고, 센서와 이미지에서 각각 AP가 가장 높은 모델을 골랐습니다. AP는 실제 불량이 예측 순위 앞쪽에 모일수록 높아집니다.</p>'+
      grid(['비교 대상','검증 AP 1위','검증 AP 2위'],[
        ['텍스트 '+textCandidates.length+'개 조합',candidate(text),candidate(textCandidates[1])],
        ['이미지 '+imageCandidates.length+'개 모델',candidate(photo),candidate(imageCandidates[1])]
      ],'층화추출에서 입력별 검증 AP 상위 두 모델')+
      '<h4>같은 시험 제품 '+text.run.ids.length+'개에서 확인한 결과</h4>'+
      grid(['센서 모델 판정','제품 수','비율'],metrics.map(([label,part,total])=>
        [label,part+' / '+total,percent(part,total)]),'공동 검출과 텍스트 모델의 시험 결과')+
      '<p>외관검사 기록을 정답으로 삼고 제품 ID로 비교했습니다. 이미지 평가에는 추가 불량의 합성 이미지가 포함됩니다.</p>');
    const mlp=families.get('이미지 MLP').find(p=>p.run.split==='stratified');
    const atHalf=mlp.run.scores.reduce((counts,s,i)=>{
      if (s>=.5) counts[mlp.run.truth[i]]++;
      return counts;
    },[0,0]);
    const position=mlp.run.translationCheck;
    const imageCheck=slide('image-threshold','이미지 MLP의 경보 원인','같은 사진에서 판정 기준만 바꾸면?',
      '<p>층화추출에서는 학습 검증 F1이 가장 높은 '+mlp.run.threshold.toFixed(3)+'을 경보 기준으로 골랐습니다. 같은 MLP로 같은 시험 사진을 보고 기준만 0.50과 비교했습니다.</p>'+
      grid(['판정 기준','불량 정답','양품 오답'],[['0.50',atHalf[1]+'개',atHalf[0]+'개'],[mlp.run.threshold.toFixed(3)+' (검증에서 선택)',mlp.tp+'개',mlp.fp+'개']],'층화추출 이미지 MLP의 판정 기준 대조')+
      (position?'<p>위치 영향도 따로 확인했습니다. 원래 사진을 왼쪽과 오른쪽으로 각각 '+position.pixels+'픽셀 옮기고 가장자리 색을 채웠습니다. 한 방향 이상에서 판정이 바뀐 제품은 '+mlp.run.ids.length+'개 중 '+position.changed+'개였고, 처음에 양품 오답이었던 '+mlp.fp+'개 중 '+position.falseAlarmsCleared+'개가 양품으로 바뀌었습니다.</p>':''));
    return {answer,evidence:common+imageCheck+comparison+shapeTest+f1+auc+types};
  }

  window.RG3Cases = {overview};
})();
