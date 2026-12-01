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
      if (isBest) return "이미지 MLP는 각 위치의 색을 함께 봅니다. 같은 방향으로 정렬한 제품 사진에서는 특정 위치의 외관 차이가 단서가 될 수 있습니다. 이번 시험에서 불량 "+(m.tp+m.fn)+"개 중 "+m.tp+"개를 맞혔습니다.";
      return "이미지 MLP는 사진을 펼쳐서 픽셀 위치마다 별도 가중치를 배웁니다. 불량 원본 "+trainBad+"장으로는 위치가 다른 비슷한 흠집을 같은 특징으로 익히기 어려웠을 수 있습니다.";
    }
    if (m.run.model === "dt") return treeReason(m,isBest);
    const forest = m.run.model === "rf";
    if (isBest) {
      const first = m.entry.importance[0];
      const method = forest
        ? "랜덤포레스트는 센서 조건을 여러 방식으로 나눈 나무들의 판정을 모읍니다."
        : "MLP는 여러 센서값이 함께 변하는 패턴을 학습합니다.";
      return method+(first.deltaAP>0 ? " 검증에서 가장 많이 참고한 값은 "+escape(first.label)+"였습니다." : "")+
        " 이 조합은 불량 "+(m.tp+m.fn)+"개 중 "+m.tp+"개를 잡고, 양품 "+(m.fp+m.tn)+"개 중 "+m.fp+"개에 경보를 냈습니다.";
    }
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
        ? "검증에서 F1이 가장 높았던 기준을 적용하자 시험 제품 전체에 경보를 냈습니다. 실제 불량과 함께 양품도 모두 불량으로 판정했습니다."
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
    const splitProfiles=ranked.flatMap(f=>f.profiles.filter(p=>p.run.split==="stratified"));
    const bestValidation=rows=>rows.reduce((a,b)=>a.run.ap>=b.run.ap?a:b);
    const text=bestValidation(splitProfiles.filter(p=>p.run.imputer));
    const photo=bestValidation(splitProfiles.filter(p=>!p.run.imputer));
    function cycleCheck(profile) {
      const {run}=profile, data=window.RG3_SENSOR;
      if (run.model!=="rf" || run.imputer!=="median" || profile.entry.importance[0]?.key!=="Cycle_Time") return null;
      const model=data.models[[run.imputer,run.split,run.model].join("|")];
      const column=data.features.findIndex(f=>f.key==="Cycle_Time");
      const replacement=data.preprocessors[model.prepKey].fill[column];
      const changed=run.ids.filter((id,i)=>{
        if (!run.truth[i] || !run.pred[i]) return false;
        const values=data.products[id].slice();
        values[column]=replacement;
        return !window.RG3Predict(model,values).fail;
      }).length;
      return {seconds:number.format(replacement),changed};
    }
    const counterfactual=cycleCheck(text);
    function reason(family, high) {
      const examples=family.profiles.filter(p=>p.run.split==="stratified");
      const example=examples.reduce((a,b)=>a.run.ap>=b.run.ap?a:b);
      let method, condition="층화추출";
      if (example.run.imputer) {
        const names={mean:"평균값",median:"중앙값",tree:"결정나무",linear:"선형회귀"};
        condition+=" · "+names[example.run.imputer]+" 대치";
        const first=example.entry.importance[0];
        method=first.deltaAP>0
          ? "이 조건에서 모델이 가장 많이 참고한 값은 "+escape(first.label)+"입니다."
          : "검증에서는 센서 한 개의 뚜렷한 영향이 확인되지 않았습니다.";
        const fit=example.entry.trainingFit?.rocAuc, valid=example.entry.validationRocAuc;
        const months=Object.entries(example.entry.byProductionMonth || {}).filter(([,c])=>c.tp+c.fn>0);
        const caught=months.find(([,c])=>c.fn===0), missed=months.find(([,c])=>c.tp===0);
        if (high && example===text && counterfactual?.changed) {
          const cohort=months.find(([key,c])=>{
            const all=window.RG3_ANALYSIS.overview.byProductionMonth?.[key];
            return all && all.pass===0 && all.fail>c.tp+c.fn && c.tp>0;
          });
          const explanation=cohort
            ? Number(cohort[0].slice(5))+"월 학습 제품은 모두 불량이어서 그달의 공정 조건이 불량을 찾는 단서가 됐을 수 있습니다."
            : "랜덤포레스트는 여러 나무에서 사이클 시간과 다른 측정값을 함께 비교해 불량을 찾았습니다.";
          return explanation+" 시험 제품의 사이클 시간만 "+counterfactual.seconds+"초로 맞추자 잡았던 불량 "+counterfactual.changed+"개를 놓쳤습니다.";
        }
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
          if (example.run.threshold<.5 && example.fp>atHalf) {
            return "같은 흠집도 사진에서 위치가 달라지면 MLP는 다른 입력칸에서 그 모양을 배워야 합니다. 층화 검증에서 고른 경보 기준("+example.run.threshold.toFixed(3)+
              ")도 낮아, 같은 사진에서 양품 오답이 기준 0.50일 때 "+atHalf+"개에서 "+example.fp+"개로 늘었습니다.";
          }
          return "MLP는 흠집이 나타나는 위치마다 따로 학습합니다. 흠집 위치가 달라지면 같은 모양도 처음 보는 입력처럼 받아들일 수 있습니다.";
        }
      }
      return method+" "+condition+"에서 불량 "+(example.tp+example.fn)+"개 중 "+example.tp+
        "개를 잡았고, 양품 "+(example.tn+example.fp)+"개 중 "+example.fp+"개에 경보를 냈습니다.";
    }
    function point(label,family,high) {
      return '<div><dt>'+label+'</dt><dd><strong>'+family.name+'</strong> <small>평균 F1 '+family.meanF1.toFixed(3)+
        '</small><span class="ia-why">'+reason(family,high)+'</span></dd></div>';
    }
    const chosenImputer = {mean:"평균값",median:"중앙값",tree:"결정나무",linear:"선형회귀"}[text.run.imputer];
    const photoHits=new Set(photo.run.ids.filter((id,i)=>photo.run.truth[i] && photo.run.pred[i]));
    const sharedHits=text.run.ids.filter((id,i)=>text.run.truth[i] && text.run.pred[i] && photoHits.has(id)).length;
    const coverage=photoHits.size ? (100*sharedHits/photoHits.size).toFixed(1)+'%' : '';
    const useCase='<p class="ia-screening ia-paired-recall"><strong>'+(coverage ? coverage+' · ' : '')+
      '이미지 모델이 잡은 불량을 텍스트 모델도 잡았나?</strong> '+
      (photoHits.size ? photo.name+'이 맞힌 불량 '+photoHits.size+'개 중 '+sharedHits+'개를 '+text.name+
        '가 외관검사 전에 찾았습니다.' : '이번 시험에서 이미지 모델이 맞힌 불량이 없어 비율을 계산할 수 없습니다.')+
      ' 전체 불량 기준 Recall은 '+(text.tp+text.fn ? (100*text.tp/(text.tp+text.fn)).toFixed(1)+'% ('+text.tp+'/'+(text.tp+text.fn)+')' : '해당 없음')+
      '입니다. 양품 '+(text.fp+text.tn)+'개 중 '+text.fp+'개에 경보를 냈습니다.'+
      (sharedHits ? ' 외관검사 전에 먼저 확인할 제품을 고르는 데 쓸 수 있습니다.' : '')+'</p>';
    const answer=useCase+'<dl class="ia-points">'+point('전체 평균 F1이 가장 높은 모델',ranked[0],true)+
      point('전체 평균 F1이 가장 낮은 모델',ranked[ranked.length-1],false)+'</dl>';
    const headers=['모델',...Object.values(splitNames),'평균'];
    const f1=slide('overall-f1','전체 모델 F1 비교','세 추출 방식에서 실제 불량을 얼마나 잘 구분했나?',
      grid(headers,ranked.map(f=>[f.name,...[...f.f1,f.meanF1].map(n=>n.toFixed(3))]),'세 추출 방식별 시험 F1과 평균')+
      '<p>텍스트 모델은 각 추출 방식에서 네 결측치 처리법의 F1을 먼저 평균냈습니다. 마지막 열은 세 추출 방식의 평균입니다. 위 설명의 사례는 층화추출이며, 텍스트 모델의 대치 방법은 해당 모델의 학습 검증 AP로 골랐습니다.</p>'+
      (counterfactual ? '<p>사이클 시간의 영향은 층화 시험 제품의 다른 23개 센서값을 유지하고, 사이클 시간만 학습 중앙값인 '+counterfactual.seconds+'초로 바꿔 확인했습니다. 같은 모델과 판정 기준을 쓰자 원래 잡았던 불량 '+text.tp+'개 중 '+counterfactual.changed+'개가 양품 판정으로 바뀌었습니다. 이는 모델 입력을 바꾼 실험이며 실제 사출 시간을 변경한 실험은 별도로 필요합니다.</p>' : ''));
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
    const common=slide('paired-recall','같은 제품에서 비교','이미지 모델이 맞힌 불량을 센서값만으로 미리 찾았나?',
      '<p>층화추출에서 학습 검증 AP로 고른 '+photo.name+'과 '+text.name+'('+chosenImputer+' 대치)를 같은 시험 제품에 적용했습니다. 외관검사 기록이 불량인 제품만 제품 ID로 대조했습니다.</p>'+
      grid(['질문','잡은 제품 / 기준 제품','비율'],[
        ['이미지가 맞힌 불량 중 텍스트도 맞힌 제품',sharedHits+' / '+photoHits.size,coverage || '산출 불가'],
        ['전체 불량 중 텍스트가 맞힌 제품',text.tp+' / '+(text.tp+text.fn),text.tp+text.fn?(100*text.tp/(text.tp+text.fn)).toFixed(1)+'%':'산출 불가'],
        ['전체 양품 중 텍스트가 불량으로 본 제품',text.fp+' / '+(text.fp+text.tn),text.fp+text.tn?(100*text.fp/(text.fp+text.tn)).toFixed(1)+'%':'산출 불가']
      ],'공동 검출과 텍스트 모델의 전체 시험 결과')+
      '<p>센서값으로 먼저 검사할 제품을 고르는 데 활용할 수 있습니다. 실제 출하에 쓸 수 있는지는 새로운 생산일에도 놓치는 불량과 양품 오답이 허용 범위에 드는지 확인해야 합니다.</p>');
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

  function conditionEvidence({sensorRun, imageRun, displayId}) {
    const source = window.RG3_SENSOR, photos = window.RG3_VISION.products;
    const featureIndexes = measures.map(m=>source.features.findIndex(f=>f.key===m.key));
    const imageById = new Map(imageRun.ids.map((id,i)=>[id, imageRun.pred[i]]));
    const groups = {tn:[],tp:[],fn:[],fp:[]};
    const key = [sensorRun.imputer,sensorRun.split,sensorRun.model].join("|");
    const reasons = new Map(window.RG3_ANALYSIS.runs[key].reasons.map(({reason})=>[reason, {total:0,text:0,image:0}]));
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
      label,products.length+"개",products.length ? products.slice(0,3).map(({id,reason})=>
        '<span title="'+escape(id)+'">'+escape(displayId(id))+' · '+escape(reason)+'</span>').join(", ") : "—"
    ]);
    const pairedEvidence=slide("paired","같은 불량 제품 대조","두 모델이 같은 불량 제품을 맞혔나?",
      '<p>외관검사에서 불량으로 확인된 '+defects+'개의 제품 ID를 기준으로, 선택한 두 모델의 판정을 대조했습니다.</p>'+
      grid(["판정 결과","제품 수","제품 예시 (최대 3개) · 불량 유형"],pairedRows,"실제 불량 제품에서 두 모델의 판정 대조"));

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
