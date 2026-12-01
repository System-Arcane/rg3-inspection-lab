(() => {
  "use strict";

  const outcomes = window.RG3Flow.outcomeLabels;
  const measures = [
    {key:"Filling_Time", label:"충진 시간", unit:"초"},
    {key:"Max_Injection_Pressure", label:"최대 사출 압력", unit:" MPa"}
  ];
  const number = new Intl.NumberFormat("ko-KR", {maximumFractionDigits:3});
  const escape = text => String(text).replace(/[&<>"']/g, ch => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[ch]));

  function median(values) {
    if (!values.length) return null;
    values.sort((a,b) => a-b);
    const mid = Math.floor(values.length/2);
    return values.length%2 ? values[mid] : (values[mid-1]+values[mid])/2;
  }
  function quantity(value, measure) {
    return Number.isFinite(value) ? number.format(value)+measure.unit : "측정값 없음";
  }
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

  function treeReason(m, wantFail) {
    const {run} = m, sensor = window.RG3_SENSOR;
    const model = sensor.models[[run.imputer,run.split,run.model].join("|")];
    const prep = sensor.preprocessors[model.prepKey], tree = model.forest[0];
    const leaves = new Map();
    run.ids.forEach((id,i) => {
      const filled = window.RG3Fill(model,sensor.products[id]);
      let node = 0, parent = -1, left = false;
      while (tree[node].length > 1) {
        parent = node;
        const [j,cut,yes,no] = tree[node];
        left = Math.fround((filled[j]-prep.mean[j])/prep.scale[j]) <= cut;
        node = left ? yes : no;
      }
      if (!leaves.has(node)) leaves.set(node,{parent,left,goods:0,bad:[],fail:run.pred[i]});
      const group = leaves.get(node);
      if (run.truth[i]) group.bad.push(id);
      else group.goods++;
    });
    const candidates = [...leaves.values()].filter(g => g.bad.length && g.fail === Number(wantFail) && (wantFail || g.goods));
    candidates.sort((a,b) => {
      if (!wantFail && (a.parent === 0) !== (b.parent === 0)) return a.parent === 0 ? -1 : 1;
      return b.bad.length-a.bad.length || (wantFail ? a.goods-b.goods : b.goods-a.goods);
    });
    const leaf = candidates[0];
    if (!leaf || leaf.parent < 0) return "결정나무는 같은 분기를 거친 제품을 모두 같은 등급으로 묶습니다. 한 분기 안에서 외관이 다른 제품을 구별하기 어렵습니다.";
    const [j,cut] = tree[leaf.parent], feature = sensor.features[j];
    const raw = cut*prep.scale[j]+prep.mean[j];
    const unit = feature.unit === "s" ? "초" : " "+escape(feature.unit);
    const condition = escape(feature.label)+" 약 "+number.format(raw)+unit+(leaf.left ? " 이하" : " 초과");
    const reasons = [...new Set(leaf.bad.map(id=>window.RG3_VISION.products[id].reason))];
    const bad = (reasons.length === 1 ? escape(reasons[0])+" " : "")+"불량 "+leaf.bad.length+"개";
    if (wantFail) return "마지막에 "+condition+" 조건으로 나눈 가지에서 "+bad+"를 구분했습니다. 이 가지에 들어온 양품은 "+leaf.goods+"개였습니다.";
    if (leaf.parent === 0) return condition+"면 결정나무가 다른 센서를 보지 않고 양품으로 판단합니다. "+bad+"도 양품 "+leaf.goods+"개와 이 조건이 같았습니다.";
    return "결정나무는 마지막에 "+condition+"인 가지를 양품으로 묶었습니다. 앞선 조건까지 같았던 양품 "+leaf.goods+"개와 "+bad+"를 따로 구분할 수 없었습니다.";
  }

  function regionLabel(cell) {
    return ["위쪽","가운데","아래쪽"][Math.floor(cell/4)]+" 줄 "+["왼쪽 끝","왼쪽 두 번째","오른쪽 두 번째","오른쪽 끝"][cell%4];
  }

  function convolutionReason(m) {
    const r = m.run;
    const ids = r.ids.filter((id,i) => r.truth[i] && r.pred[i] === Number(m.tp > 0) && r.defectRegionScores?.[id]);
    if (m.tp) {
      const peer = window.RG3_ANALYSIS.runs[["image",r.split,"mlp"].join("|")].counts;
      const higherPrecision = m.tp * peer.fp > peer.tp * m.fp;
      const peerF1 = 2*peer.tp/(2*peer.tp+peer.fp+peer.fn);
      if (m.f1 > peerF1 && m.fp < peer.fp && higherPrecision) {
        return "양품 오답이 줄어 불량 경보의 정밀도가 높아졌습니다. 같은 양품 "+(m.fp+m.tn)+"개 중 이미지 MLP는 "+peer.fp+"개, CNN은 "+m.fp+"개를 불량으로 판정했습니다.";
      }
      return "CNN은 이웃한 픽셀을 함께 보므로 몰딩 끝의 윤곽 같은 특징을 여러 위치에서 찾을 수 있습니다.";
    }
    if (ids.length) {
      const counts = Array(12).fill(0);
      for (const id of ids) r.defectRegionScores[id].flat().forEach((p,i) => { if (p >= r.threshold) counts[i]++; });
      const max = Math.max(...counts);
      if (max) return "CNN이 놓친 불량 "+(max===ids.length?ids.length+"개 모두":ids.length+"개 중 "+max+"개")+" 같은 구역("+regionLabel(counts.indexOf(max))+")을 가리자 불량으로 바뀌었습니다. CNN이 이 위치의 모양에 민감해 가림 자체를 단서로 삼았을 수 있습니다.";
    }
    return "CNN은 사진을 단계마다 축소해 특징을 모읍니다. 이 과정에서 가는 자국이나 작은 끝단 차이가 희미해졌을 가능성이 있습니다.";
  }

  function modelReason(m, isBest) {
    const trainBad = window.RG3_ANALYSIS.overview.fail-m.tp-m.fn;
    if (!m.run.imputer) {
      if (m.run.model === "cnn") return convolutionReason(m);
      return "이미지 MLP는 사진을 펼쳐서 픽셀 위치마다 별도 가중치를 배웁니다. 불량 원본 "+trainBad+"장으로는 위치가 다른 비슷한 흠집을 같은 특징으로 익히기 어려웠을 수 있습니다.";
    }
    if (m.run.model === "dt") return treeReason(m,isBest);
    const forest = m.run.model === "rf";
    const mechanism = forest
      ? "랜덤포레스트는 나무 100개를 썼지만, SMOTE로 만든 불량은 원본 "+trainBad+"개에서 나왔습니다."
      : "MLP가 센서 24개의 조합을 배울 때 불량 원본은 "+trainBad+"개였습니다.";
    const train = m.entry.trainingFit?.rocAuc, validation = m.entry.validationRocAuc;
    if (Number.isFinite(train) && Number.isFinite(validation) && train-validation > .1) {
      return mechanism+" 학습·교차검증 AUC 차이("+train.toFixed(2)+" → "+validation.toFixed(2)+")가 커서 학습 사례에 과적합했을 가능성이 있습니다.";
    }
    return mechanism+(forest ? " 나무를 늘려도 원본에 없던 불량 조건은 배울 수 없습니다." : " 소수 사례에만 나타난 센서 조합까지 불량의 특징으로 배웠을 가능성이 있습니다.");
  }

  function compareModels(sensorRun) {
    const split=sensorRun.split, imputer=sensorRun.imputer;
    const labels={dt:"결정나무",rf:"랜덤포레스트",mlp:"MLP",cnn:"CNN"};
    const candidates=[
      ...window.RG3_SENSOR.runs.filter(r=>r.split===split && r.imputer===imputer),
      ...window.RG3_VISION.runs.filter(r=>r.split===split)
    ].map(run=>modelProfile(run,(run.imputer?"텍스트 ":"이미지 ")+labels[run.model])).sort((a,b)=>b.f1-a.f1);
    const best=candidates[0].f1, worst=candidates[candidates.length-1].f1;

    function point(label, value) {
      const tied = candidates.filter(m=>m.f1===value);
      const allAlarm = tied.every(m=>!m.fn && !m.tn);
      const why = allAlarm
        ? "검증에서 불량 F1이 가장 높았던 판정 기준을 적용하자 두 모델 모두 모든 제품에 경보를 냈습니다. 양품을 모두 틀려도 불량 재현율이 100%여서 낮은 F1로 공동 1위가 됐습니다."
        : tied.map(m=>modelReason(m,value === best)).join(" ");
      const names = tied.map(m=>m.name).join(" · ")+(tied.length>1?" (공동)":"");
      return '<div><dt>'+label+'</dt><dd><strong>'+names+'</strong> <small>F1 '+value.toFixed(3)+'</small>'+
        '<span class="ia-why">이유 · '+why+'</span></dd></div>';
    }
    const answer='<dl class="ia-points">'+point("성능이 우수한 모델",best)+point("성능이 낮은 모델",worst)+'</dl>';
    const rows=candidates.map(m=>[m.name,m.tp+" / "+(m.tp+m.fn),m.fp+" / "+(m.fp+m.tn),m.f1.toFixed(3)]);
    const evidence=slide("models","5개 모델 비교","같은 시험 제품에서 어느 모델이 앞섰나?",
      grid(["모델","불량 정답 / 실제 불량","양품 오답 / 실제 양품","불량 F1"],rows,"같은 조건의 5개 모델 시험 결과")+
      '<p>텍스트 모델은 같은 결측치 처리법을 사용합니다. 순위는 불량의 정밀도와 재현율을 함께 반영하는 F1을 기준으로 매겼습니다.</p>');
    const textModels = candidates.filter(m=>m.run.imputer && m.entry.trainingFit && Number.isFinite(m.entry.validationRocAuc));
    const fitRows = textModels.map(({name,entry})=>[name,entry.trainingFit.rocAuc.toFixed(3),entry.validationRocAuc.toFixed(3),entry.testRocAuc.toFixed(3)]);
    const generalization = fitRows.length ? slide("generalization","과적합 확인","학습한 제품에서만 양불을 잘 구분했나?",
      grid(["텍스트 모델","학습 원본 AUC","교차검증 AUC","시험 AUC"],fitRows,"텍스트 모델이 학습한 제품과 처음 보는 제품에서의 분류 성능")+
      '<p>ROC AUC가 1에 가까울수록 양품과 불량을 잘 구분합니다. 0.5는 무작위 분류 수준입니다. 학습 원본에는 SMOTE로 만든 제품을 제외했습니다. 교차검증에서는 각 제품을 학습할 때 보지 않은 모델로 판정했습니다.</p>'+
      '<p>학습에 비해 검증·시험 성능이 크게 낮으면 과적합을 의심할 수 있습니다. 불량 원본이 적어 어떤 제품이 배정됐는지도 결과에 영향을 줄 수 있습니다.</p>') : "";
    return {answer,evidence:evidence+generalization};
  }


  function overlappingProfile(groups, error) {
    const profiles = new Map();
    for (const [key,rows] of Object.entries(groups)) {
      for (const {values} of rows) {
        if (!values.every(Number.isFinite)) continue;
        const pair=values.join("|");
        if (!profiles.has(pair)) profiles.set(pair,{values,tn:0,tp:0,fn:0,fp:0});
        profiles.get(pair)[key]++;
      }
    }
    return [...profiles.values()].filter(p=>p[error] && p.tn+p.fp && p.tp+p.fn)
      .sort((a,b)=>b[error]-a[error] || (b.tn+b.fp)-(a.tn+a.fp) ||
        a.values[0]-b.values[0] || a.values[1]-b.values[1])[0];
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
    function reason(family,high) {
      const first=family.profiles[0];
      if (high && family.name==="이미지 CNN") {
        const {cnn,mlp}=imagePairs.find(pair=>pair.split==="random");
        const detectedIds=m=>m.run.ids.filter((id,i)=>m.run.truth[i] && m.run.pred[i]);
        const cnnIds=detectedIds(cnn), mlpIds=detectedIds(mlp);
        const sameProduct=cnnIds.length===1 && mlpIds.length===1 && cnnIds[0]===mlpIds[0];
        const hits=sameProduct ? "두 모델 모두 같은 불량 1개를 찾았습니다." :
          "불량 "+(cnn.tp+cnn.fn)+"개 중 CNN은 "+cnn.tp+"개, 이미지 MLP는 "+mlp.tp+"개를 찾았습니다.";
        const fewerMistakes=sameProduct && cnn.fp<mlp.fp ? " 양품을 덜 틀린 CNN의 F1이 더 높았습니다." : "";
        return "CNN은 몰딩 끝이 덜 채워진 모양을 사진의 여러 위치에서 찾을 수 있습니다. "+
          "단순임의추출에서 "+hits+" 양품 오답은 CNN "+cnn.fp+"개, 이미지 MLP "+mlp.fp+"개였습니다."+fewerMistakes;
      }
      if (first.run.imputer && first.entry.trainingFit) {
        const train=mean(family.profiles.map(p=>p.entry.trainingFit.rocAuc));
        const validation=mean(family.profiles.map(p=>p.entry.validationRocAuc));
        const bad=family.profiles.map(p=>window.RG3_ANALYSIS.overview.fail-p.tp-p.fn);
        return '학습에 쓴 불량 원본은 분할당 '+Math.min(...bad)+'~'+Math.max(...bad)+'개였습니다. 학습 AUC '+train.toFixed(3)+'에 비해 교차검증 AUC가 '+validation.toFixed(3)+'에 그쳐 학습 사례에 과적합했을 가능성이 있습니다.';
      }
      const strongest=family.profiles.reduce((a,b)=>a.f1>=b.f1?a:b);
      return escape(splitNames[strongest.run.split])+'추출 사례 · '+modelReason(strongest,high);
    }
    function point(label,family,high) {
      return '<div><dt>'+label+'</dt><dd><strong>'+family.name+'</strong> <small>평균 F1 '+family.meanF1.toFixed(3)+
        '</small><span class="ia-why">'+reason(family,high)+'</span></dd></div>';
    }
    const completeDetection=Array.from(families.values()).flat().filter(p=>p.run.imputer && p.tp>0 && p.fn===0);
    const leastFalseAlarms=completeDetection.sort((a,b)=>a.fp/(a.fp+a.tn)-b.fp/(b.fp+b.tn))[0];
    let useText="모든 시험 불량을 미리 찾아낸 텍스트 모델 조합은 없었습니다.";
    if (leastFalseAlarms) {
      const {fp,tn}=leastFalseAlarms;
      useText="불량을 모두 미리 잡은 조합 중 양품 오답률이 가장 낮았던 경우에도 양품 "+
        (fp+tn)+"개 중 "+fp+"개에 경보를 냈습니다.";
    }
    const useCase='<p class="ia-screening"><strong>텍스트 모델만 써도 될까?</strong> '+useText+
      ' 현재 결과로는 외관검사를 유지하고, 먼저 검사할 제품을 고르는 용도로 검토할 수 있습니다.</p>';
    const answer='<dl class="ia-points">'+point('전체 평균 F1이 가장 높은 모델',ranked[0],true)+
      point('전체 평균 F1이 가장 낮은 모델',ranked[ranked.length-1],false)+'</dl>'+useCase;
    const headers=['모델',...Object.values(splitNames),'평균'];
    const f1=slide('overall-f1','전체 모델 F1 비교','세 추출 방식에서 실제 불량을 얼마나 잘 구분했나?',
      grid(headers,ranked.map(f=>[f.name,...[...f.f1,f.meanF1].map(n=>n.toFixed(3))]),'세 추출 방식별 시험 F1과 평균')+
      '<p>텍스트 모델은 각 추출 방식에서 네 결측치 처리법의 F1을 먼저 평균냈습니다. 마지막 열은 세 추출 방식을 같은 비중으로 평균낸 값입니다. 추출 방식 간에 시험 제품이 겹치므로 제품 수를 합산하지 않았습니다.</p>');
    const auc=slide('overall-auc','전체 모델 AUC 비교','판정 기준을 바꿔 보아도 양품과 불량을 구분할 수 있나?',
      grid(headers,ranked.map(f=>[f.name,...[...f.auc,f.meanAuc].map(n=>n.toFixed(3))]),'세 추출 방식별 시험 ROC AUC와 평균')+
      '<p>AUC는 1에 가까울수록 양불을 잘 구분하며 0.5는 무작위 수준입니다. F1과 같은 방식으로 평균을 냈습니다.</p>');
    const cnn=families.get('이미지 CNN');
    const reasons=[...new Set(['가스','미성형','초기허용불량',...cnn.flatMap(p=>p.entry.reasons.map(r=>r.reason))])];
    const rows=splits.map(split=>{
      const p=cnn.find(profile=>profile.run.split===split);
      return [splitNames[split],...reasons.map(name=>{
        const r=p.entry.reasons.find(x=>x.reason===name);
        return r?r.detected+' / '+r.total:'—';
      }),p.fp+' / '+(p.fp+p.tn)];
    });
    const types=slide('overall-types','이미지 CNN의 불량 유형별 판정','이미지 CNN이 잡은 불량은 추출 방식에 따라 달랐습니다.',
      grid(['추출 방식',...reasons.map(escape),'양품 오답 / 양품'],rows,'이미지 CNN의 유형별 불량 정답 수와 양품 오답 수')+
      '<p>불량 유형 열은 검출 수 / 실제 불량 수입니다. 같은 이미지 CNN도 시험 제품과 학습 자료가 달라지면 검출 결과가 달라졌습니다. —는 해당 유형이 시험에 없었다는 뜻입니다.</p>');
    const pairRows=imagePairs.flatMap(({split,cnn,mlp})=>[cnn,mlp].map(m=>[
      splitNames[split],m.run.model.toUpperCase(),m.tp+" / "+(m.tp+m.fn),m.fp+" / "+(m.fp+m.tn),
      m.tp+m.fp?(100*m.tp/(m.tp+m.fp)).toFixed(1)+"%":"경보 없음",m.f1.toFixed(3)]));
    const comparison=slide('image-errors','같은 사진의 오답 비교','CNN은 왜 평균 F1이 더 높았나?',
      grid(['추출','이미지 모델','불량 정답 / 불량','양품 오답 / 양품','불량 정밀도','F1'],pairRows,'같은 시험 사진에 대한 CNN과 이미지 MLP의 판정')+
      '<p>F1은 불량을 몇 개 잡았는지와 불량 경보를 얼마나 믿을 수 있는지를 함께 평가합니다. 같은 추출 방식의 두 모델은 같은 제품 사진으로 시험했습니다.</p>');
    const spatialRows = splits.map(split => [splitNames[split],
      spatial[split].originalAuc.toFixed(3), spatial[split].permutedAuc.toFixed(3)]);
    const shapeTest = slide('pixel-layout','사진의 픽셀 배치 실험','사진의 모양이 CNN의 양불 구분에 도움이 됐나?',
      grid(['추출 방식','원래 사진 AUC','픽셀을 섞은 사진 AUC'],spatialRows,'같은 제품에서 픽셀 배치에 따른 CNN 판별력 비교')+
      '<p>각 픽셀의 색을 그대로 두고 위치만 같은 순서로 뒤섞었습니다. 같은 CNN을 같은 제품으로 다시 학습한 뒤 시험했습니다. AUC가 클수록 양품과 불량을 잘 구분합니다.</p>'+
      '<p>계통·층화추출에서는 원래 사진이 유리했고 단순임의추출에서는 섞은 사진이 유리했습니다. 이 실험은 픽셀 배치의 영향을 보여 줍니다. 모델이 어느 결함을 보았는지는 별도로 확인해야 합니다.</p>');
    return {answer,evidence:comparison+shapeTest+f1+auc+types};
  }

  function conditionEvidence({sensorRun, imageRun, displayId}) {
    const source = window.RG3_SENSOR, photos = window.RG3_VISION.products;
    const featureIndexes = measures.map(m=>source.features.findIndex(f=>f.key===m.key));
    const imageById = new Map(imageRun.ids.map((id,i)=>[id, imageRun.pred[i]]));
    const groups = {tn:[],tp:[],fn:[],fp:[]};
    const reasons = new Map(["가스","미성형","초기허용불량"].map(r=>[r, {total:0,text:0,image:0}]));
    sensorRun.ids.forEach((id,i)=>{
      const defect = sensorRun.truth[i], textFail = sensorRun.pred[i], imageFail = imageById.get(id);
      const key = defect ? (textFail ? "tp" : "fn") : (textFail ? "fp" : "tn");
      const reason = photos[id].reason;
      groups[key].push({id, reason, imageFail, values:featureIndexes.map(j=>source.products[id][j])});
      if (defect) {
        if (!reasons.has(reason)) reasons.set(reason, {total:0,text:0,image:0});
        const summary = reasons.get(reason);
        summary.total++;
        summary.text+=Number(textFail);
        summary.image+=Number(imageFail);
      }
    });
    const stats = {};
    for (const [key,group] of Object.entries(groups)) {
      stats[key] = measures.map((_, j) => {
        const observed = group.map(row=>row.values[j]).filter(Number.isFinite);
        return {n:observed.length, median:median(observed)};
      });
    }
    const goods = groups.tn.length+groups.fp.length, defects = groups.tp.length+groups.fn.length;
    const goodRate=groups.tn.length/goods, defectRate=groups.tp.length/defects;
    const weakDefects=defectRate<goodRate, error=weakDefects?"fn":"fp";
    const profile=overlappingProfile(groups,error);
    let takeaway="", detail="";
    if (profile) {
      const nGood=profile.tn+profile.fp, nBad=profile.tp+profile.fn;
      const missedShortShot=groups.fn.some(row=>row.reason==="미성형" && row.values.every((v,i)=>v===profile.values[i]));
      takeaway = weakDefects
        ? (missedShortShot ? "충진 시간과 최대 사출 압력이 양품과 같아도 제품이 끝까지 성형됐다고 볼 수 없었습니다."
          : "충진 시간과 최대 사출 압력이 양품과 같아도 외관 불량이 통과했습니다.")
        : "충진 시간과 최대 사출 압력만으로는 경보가 필요한 제품을 좁히기 어렵습니다.";
      const readings=quantity(profile.values[0],measures[0])+"·"+quantity(profile.values[1],measures[1]);
      detail = weakDefects
        ? readings+"인 양품은 "+nGood+"개였습니다. 같은 값을 보인 불량 "+nBad+"개 중 "+profile.fn+"개가 양품으로 통과했습니다."
        : readings+"에서 불량 "+nBad+"개 중 "+profile.tp+"개, 양품 "+nGood+"개 중 "+profile.fp+"개에 경보를 냈습니다.";
    } else {
      takeaway="이번 시험에서 양품 정답률은 "+Math.round(100*goodRate)+"%, 불량 검출률은 "+Math.round(100*defectRate)+"%였습니다.";
    }
    const ranked=compareModels(sensorRun);

    const matches=[
      ["두 모델 모두 맞힘", groups.tp.filter(row=>row.imageFail)],
      ["텍스트 모델만 맞힘", groups.tp.filter(row=>!row.imageFail)],
      ["이미지 모델만 맞힘", groups.fn.filter(row=>row.imageFail)],
      ["두 모델 모두 놓침", groups.fn.filter(row=>!row.imageFail)]
    ];
    const pairedRows=matches.map(([label,products])=>[
      label,products.length+"개",products.length ? products.map(({id,reason})=>
        '<span title="'+escape(id)+'">'+escape(displayId(id))+' · '+escape(reason)+'</span>').join(", ") : "—"
    ]);
    const pairedEvidence=slide("paired","같은 불량 제품 대조","두 모델이 같은 불량 제품을 맞혔나?",
      '<p>외관검사에서 불량으로 확인된 '+defects+'개의 제품 ID를 기준으로, 선택한 두 모델의 판정을 대조했습니다.</p>'+
      grid(["판정 결과","제품 수","제품 번호 · 불량 유형"],pairedRows,"실제 불량 제품에서 두 모델의 판정 대조"));

    const reasonRows=Array.from(reasons, ([reason,v])=>[escape(reason),v.total+"개",v.total?v.text+"개":"—",v.total?v.image+"개":"—"]);
    const reasonTable=slide("types","불량 유형별 비교","어떤 종류의 불량을 잡았나?",
      grid(["불량 유형","실제 불량","텍스트 검출","이미지 검출"],reasonRows,"시험 제품의 불량 유형별 검출 수")+
      '<p>현재 선택한 텍스트 모델과 이미지 모델의 결과입니다. 표의 — 표시는 이 시험에 해당 불량이 없다는 뜻입니다.</p>');

    const medianRows=Object.entries(outcomes).map(([key,label])=>[
      label,groups[key].length+"개",...stats[key].map((s,j)=>s.n
        ? quantity(s.median,measures[j])+(s.n<groups[key].length?' <small>('+s.n+'개 관측)</small>':'')
        : groups[key].length?"측정값 없음":"—")
    ]);
    const measurements=slide("measurements","그룹별 센서값","맞힌 제품과 틀린 제품은 센서값이 얼마나 달랐나?",
      '<p>'+takeaway+' '+detail+'</p>'+
      grid(["텍스트 판정 결과","제품 수","충진 시간 중앙값","최대 사출 압력 중앙값"],medianRows,"시험 그룹별 충진 시간과 최대 사출 압력의 중앙값")+
      '<p>중앙값은 빈칸을 뺀 뒤 측정값을 순서대로 놓았을 때 가운데 값입니다. 사례는 두 값이 같았던 양품·불량 중 취약한 쪽의 오류가 가장 많았던 조건입니다.</p>');

    function examples(keys, name, label) {
      const rows = keys.map(key=>{
        const ids=groups[key];
        if (!ids.length) return [outcomes[key],"해당 제품 0개","—","—"];
        const example=ids.reduce((a,b)=>a.id<b.id?a:b);
        return [outcomes[key],escape(displayId(example.id))+" · "+escape(example.reason),
          quantity(example.values[0],measures[0])+" / "+quantity(example.values[1],measures[1]),example.imageFail?"불량":"양품"];
      });
      return slide(name,label,label,grid(["텍스트 판정 결과","제품 번호 · 실제 검사","충진 시간 / 최대 사출 압력","이미지 판정"],rows,label)+
        '<p>각 그룹에서 제품 ID순으로 첫 번째 시험 제품을 뽑았습니다. 센서값은 결측치를 채우기 전 기록입니다.</p>');
    }
    const current=slide("selected-models","선택 조건의 모델별 성능","선택한 추출·결측치 조건에서는 어떤 모델이 앞섰나?",ranked.answer);
    return pairedEvidence+current+ranked.evidence+reasonTable+measurements+examples(["tn","tp"],"right","맞힌 제품 예시")+examples(["fn","fp"],"wrong","틀린 제품 예시");
  }
  window.RG3Cases = {overview,conditionEvidence};
})();
