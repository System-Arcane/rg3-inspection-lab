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

  function scoreLabel(value) {
    return value && value<.0001 ? value.toExponential(2) : String(Number(value.toPrecision(4)));
  }

  function modelProfile(run, name) {
    const {tp,fp,fn,tn}=window.RG3_ANALYSIS.runs[[run.imputer || "image",run.split,run.model].join("|")].counts;
    const bad=run.ids.map((id,i)=>({id,s:run.scores[i],actual:run.truth[i]}))
      .filter(row=>row.actual).sort((a,b)=>b.s-a.s || a.id.localeCompare(b.id));
    const good=run.scores.filter((_,i)=>!run.truth[i]);
    return {run,name,tp,fp,fn,tn,bad,good,f1:2*tp/(2*tp+fp+fn)};
  }

  // Tightest score cutoff that catches at least n real defects, including every tied product.
  function goodAtRecall(m,n) {
    const cutoff=m.bad[n-1].s;
    return m.good.filter(score=>score>=cutoff).length;
  }

  function missedTreeBranch(m) {
    const {run}=m, sensor=window.RG3_SENSOR;
    const model=sensor.models[[run.imputer,run.split,run.model].join("|")];
    const prep=sensor.preprocessors[model.prepKey], tree=model.forest[0];
    const [feature,threshold,left,right]=tree[0];
    if (threshold===undefined) return "";
    const rawCutoff=threshold*prep.scale[feature]+prep.mean[feature];
    for (const [side,leaf] of [[true,left],[false,right]]) {
      if (tree[leaf].length!==1 || tree[leaf][0]>=run.threshold) continue;
      const matches=run.ids.filter(id=>{
        const filled=window.RG3Fill(model,sensor.products[id]);
        return (Math.fround((filled[feature]-prep.mean[feature])/prep.scale[feature])<=threshold)===side;
      });
      const defects=matches.filter(id=>m.bad.some(p=>p.id===id));
      if (!defects.length || defects.length===matches.length) continue;
      const f=sensor.features[feature], reasons=[...new Set(defects.map(id=>window.RG3_VISION.products[id].reason))];
      const defectLabel=reasons.length===1 ? escape(reasons[0])+" 불량" : "불량";
      const unit=f.unit==="s" ? "초" : " "+escape(f.unit);
      return "결정나무는 "+escape(f.label)+" 약 "+Number(rawCutoff.toFixed(3))+unit+(side?" 이하":" 초과")+
        "를 곧바로 양품으로 분류해, 양품 "+(matches.length-defects.length)+"개와 같은 조건의 "+defectLabel+" "+defects.length+"개를 놓쳤습니다.";
    }
    return "";
  }

  function missedReason(m,shortName) {
    if (m.run.model==="dt" && m.run.imputer) {
      const branch=missedTreeBranch(m);
      if (branch) return branch;
      const common=m.bad.filter(row=>row.s===m.bad[0].s).length;
      const goods=m.good.filter(s=>s===m.bad[0].s).length;
      if (common===m.bad.length && goods) {
        return shortName+"는 불량 "+common+"개를 양품 "+goods+"개와 똑같이 "+scoreLabel(m.bad[0].s)+"점으로 묶어 기준으로 나눌 수 없었습니다.";
      }
    }
    const top=m.bad[0].s, alarms=goodAtRecall(m,1);
    return shortName+"에서 불량 최고점("+scoreLabel(top)+")이 기준("+scoreLabel(m.run.threshold)+")에 못 미쳤습니다. "+
      (alarms ? "첫 불량을 잡으려면 양품 "+alarms+"개도 함께 걸립니다." : "이 점수까지 기준을 낮추면 양품 경보 없이 첫 불량을 잡습니다.");
  }

  function imageComparison(m,peer,displayId) {
    const n=m.tp, alarms=goodAtRecall(m,n), other=goodAtRecall(peer,n);
    const describe=row=>escape(window.RG3_VISION.products[row.id].reason)+" "+escape(displayId(row.id));
    const short=m.name.slice(4), otherName=peer.name.slice(4);
    let mask="";
    for (const row of m.bad.slice(0,n)) {
      const scores=m.run.defectRegionScores?.[row.id]?.flat();
      if (!scores || Math.min(...scores)>=m.run.threshold) continue;
      const cell=scores.indexOf(Math.min(...scores));
      const where=["위쪽","가운데","아래쪽"][Math.floor(cell/4)]+" 줄 "+["왼쪽 끝","왼쪽 두 번째","오른쪽 두 번째","오른쪽 끝"][cell%4];
      mask=describe(row)+" 사진의 "+where+" 구역을 가리자 "+short+" 판정이 불량에서 양품으로 바뀌었습니다.";
      break;
    }
    if (n===1 && m.bad[0].id===peer.bad[0].id) {
      const intro=mask || describe(m.bad[0])+"은 두 모델 모두 잡았습니다.";
      const uniqueTop=r=>r.bad.filter(row=>row.s===r.bad[0].s).length===1 && !r.good.includes(r.bad[0].s);
      if (uniqueTop(m) && uniqueTop(peer)) {
        const earlier=alarms<other?short:otherName;
        return intro+" 불량 점수 순위는 "+short+" "+(alarms+1)+"위, "+otherName+" "+(other+1)+
          "위여서 "+(earlier==="CNN"?"CNN이":"MLP가")+" 더 적은 경보로 같은 불량을 잡을 수 있었습니다.";
      }
      return intro+" 이 제품을 높은 점수부터 찾을 때 함께 걸리는 양품은 "+short+" "+alarms+"개, "+otherName+" "+other+"개입니다.";
    }
    return "높은 점수부터 불량 "+n+"개를 찾을 때 함께 걸리는 양품은 "+m.name+" "+alarms+"개, "+
      peer.name+" "+other+"개입니다. "+(mask || (alarms<other?"불량이 높은 점수에 더 모여 양품 경보를 줄일 수 있었습니다.":"양품과 불량의 점수가 더 많이 겹쳤습니다."));
  }

  function compareModels(sensorRun,displayId) {
    const split=sensorRun.split, imputer=sensorRun.imputer;
    const labels={dt:"결정나무",rf:"랜덤포레스트",mlp:"MLP",cnn:"CNN"};
    const candidates=[
      ...window.RG3_SENSOR.runs.filter(r=>r.split===split && r.imputer===imputer),
      ...window.RG3_VISION.runs.filter(r=>r.split===split)
    ].map(run=>modelProfile(run,(run.imputer?"텍스트 ":"이미지 ")+labels[run.model])).sort((a,b)=>b.f1-a.f1);
    const best=candidates[0].f1, worst=candidates[candidates.length-1].f1;

    function point(label,score) {
      const tied=candidates.filter(m=>m.f1===score);
      let why;
      if (tied.every(m=>m.fn===0 && m.tn===0)) {
        why="학습에서 정한 기준이 시험 최저점 이하라 모든 제품에 경보를 냈습니다. 불량을 전부 잡아 F1이 높아졌지만 양품도 전부 불량으로 판정했습니다.";
      } else {
        why=tied.map(m=>{
          const shortName=tied.every(r=>Boolean(r.run.imputer)===Boolean(m.run.imputer)) ? labels[m.run.model] : m.name;
          if (!m.tp) return missedReason(m,shortName);
          if (!m.run.imputer) {
            const peer=candidates.find(r=>!r.run.imputer && r!==m);
            if (goodAtRecall(m,m.tp)!==goodAtRecall(peer,m.tp)) return imageComparison(m,peer,displayId);
          }
          if (score===best) {
            const runner=candidates.find(r=>r.f1<score);
            return "판정 기준 "+scoreLabel(m.run.threshold)+" 이상으로 경보 범위를 좁혀 양품 "+m.tn+"개를 통과시켰습니다. "+
              "불량 "+m.fn+"개도 놓쳤지만, "+runner.name+"보다 양품 오답이 "+(runner.fp-m.fp)+"개 적어 근소하게 앞섰습니다.";
          }
          const alarms=goodAtRecall(m,m.tp);
          return "불량 "+m.tp+"개를 잡으려면 높은 점수부터 골라도 양품 "+alarms+"개가 함께 걸립니다. "+
            "양품과 불량의 점수가 겹쳐 경보 기준만 조정해서는 둘을 가르기 어렵습니다.";
        }).join(" ");
      }
      const names=tied.map(m=>m.name).join(" · ")+(tied.length>1?" (공동)":"");
      return '<div><dt>'+label+'</dt><dd><strong>'+names+'</strong> <small>F1 '+score.toFixed(3)+'</small>'+
        '<span class="ia-why">이유 · '+why+'</span></dd></div>';
    }
    const answer='<dl class="ia-points">'+point("성능이 우수한 모델",best)+point("성능이 낮은 모델",worst)+'</dl>';
    const rows=candidates.map(m=>[m.name,m.tp+" / "+(m.tp+m.fn),m.fp+" / "+(m.fp+m.tn),m.f1.toFixed(3)]);
    const evidence=slide("models","5개 모델 비교","같은 시험 제품에서 어느 모델이 앞섰나?",
      grid(["모델","불량 정답 / 실제 불량","양품 오답 / 실제 양품","불량 F1"],rows,"같은 조건의 5개 모델 시험 결과")+
      '<p>텍스트 모델은 같은 결측치 처리법을 사용합니다. 불량 F1은 불량 재현율과 정밀도의 조화평균입니다.</p>');
    const cutoffRows=candidates.map(m=>[m.name,scoreLabel(m.run.threshold),scoreLabel(m.bad[0].s),goodAtRecall(m,1)+"개"]);
    const cutoffs=slide("cutoffs","불량 점수와 경보 기준","첫 불량을 잡으려면 양품이 몇 개 포함되나?",
      grid(["모델","실제 경보 기준","불량 최고점","함께 걸리는 양품"],cutoffRows,"시험 제품의 실제 불량 최고점과 같은 점수 이상인 양품")+
      '<p>각 모델에서 가장 높은 점수를 받은 실제 불량까지 경보한다고 가정했습니다. 이 제품과 같거나 더 높은 점수를 받은 양품을 셉니다. 실제 판정에는 학습에서 정한 경보 기준을 사용했습니다.</p>');
    return {answer,evidence:evidence+cutoffs};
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

  function build({sensorRun, imageRun, displayId}) {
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
    const ranked=compareModels(sensorRun,displayId);

    const matches=[
      ["두 모델 모두 맞힘", groups.tp.filter(row=>row.imageFail)],
      ["텍스트 모델만 맞힘", groups.tp.filter(row=>!row.imageFail)],
      ["이미지 모델만 맞힘", groups.fn.filter(row=>row.imageFail)],
      ["두 모델 모두 놓침", groups.fn.filter(row=>!row.imageFail)]
    ];
    const pairedRows=matches.map(([label,products])=>[
      label,products.length+"개",products.length ? products.map(({id})=>
        '<span title="'+escape(id)+'">'+escape(displayId(id))+'</span>').join(", ") : "—"
    ]);
    const pairedEvidence=slide("paired","같은 불량 제품 대조","두 모델이 같은 불량 제품을 맞혔나?",
      '<p>외관검사에서 불량으로 확인된 '+defects+'개의 제품 ID를 기준으로, 선택한 두 모델의 판정을 대조했습니다.</p>'+
      grid(["판정 결과","제품 수","시험 제품 번호"],pairedRows,"실제 불량 제품에서 두 모델의 판정 대조"));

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
    return {answer:ranked.answer, evidence:ranked.evidence+pairedEvidence+reasonTable+measurements+examples(["tn","tp"],"right","맞힌 제품 예시")+examples(["fn","fp"],"wrong","틀린 제품 예시")};
  }
  window.RG3Cases = {build};
})();
