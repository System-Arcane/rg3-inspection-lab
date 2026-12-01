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

  function compareModels(sensorRun) {
    const split=sensorRun.split, imputer=sensorRun.imputer;
    const candidates=[
      ["텍스트 결정나무",imputer,"dt"], ["텍스트 랜덤포레스트",imputer,"rf"], ["텍스트 MLP",imputer,"mlp"],
      ["이미지 MLP","image","mlp"], ["이미지 CNN","image","cnn"]
    ].map(([name,kind,model])=>{
      const result=window.RG3_ANALYSIS.runs[[kind,split,model].join("|")];
      const {tp,fp,fn,tn}=result.counts;
      const denominator=2*tp+fp+fn;
      return {name,tp,fp,fn,tn,reasons:result.reasons,f1:denominator ? 2*tp/denominator : 0};
    }).sort((a,b)=>b.f1-a.f1);

    function point(label,score) {
      const tied=candidates.filter(m=>m.f1===score);
      const m=tied[0], defects=m.tp+m.fn, goods=m.fp+m.tn;
      let why;
      if (!m.tp) {
        const alarms=tied.map(r=>r.fp+"개").join(", ");
        why="실제 불량 "+defects+"개를 하나도 잡지 못했습니다. 양품 오답은 "+(tied.length>1?"각각 ":"")+alarms+"였습니다.";
      } else if (tied.every(r=>r.fp===goods && r.fn===0)) {
        why="모든 제품을 불량으로 판정해 실제 불량 "+defects+"개를 모두 잡았지만, 양품 "+goods+"개에도 전부 경보를 냈습니다.";
      } else if (tied.length===1) {
        const types=m.reasons.filter(r=>r.detected).map(r=>escape(r.reason)+" "+r.detected+"개").join("·");
        const peers=candidates.filter(r=>r.tp===m.tp && r.fp!==m.fp);
        const peer=score===candidates[0].f1 ? peers.at(-1) : peers[0];
        if (peer) {
          why="불량 "+defects+"개 중 "+m.tp+"개를 잡았습니다. 같은 수를 잡은 "+peer.name+"의 양품 오답은 "+peer.fp+"개, 이 모델의 양품 오답은 "+m.fp+"개였습니다.";
        } else {
          why="실제 불량 "+defects+"개 중 "+types+"를 잡았습니다. 경보 "+(m.tp+m.fp)+"개 중 "+m.fp+"개는 양품 오답이었습니다.";
        }
      } else {
        why=tied.map(r=>r.name+"의 불량 정답 "+r.tp+"/"+defects+"개, 양품 오답 "+r.fp+"개").join(" / ")+".";
      }
      const names=tied.map(r=>r.name).join(" · ")+(tied.length>1?" (공동)":"");
      return '<div><dt>'+label+'</dt><dd><strong>'+names+'</strong> <small>F1 '+score.toFixed(3)+'</small>'+
        '<span class="ia-why">이유 · '+why+'</span></dd></div>';
    }
    const best=candidates[0].f1, worst=candidates[candidates.length-1].f1;
    const answer='<dl class="ia-points">'+point("성능이 우수한 모델",best)+point("성능이 낮은 모델",worst)+'</dl>'+
      '<p class="ia-basis">비교 기준 · 같은 시험 제품 '+sensorRun.ids.length+'개의 불량 F1. 놓친 불량과 양품 오답을 함께 반영합니다.</p>';
    const rows=candidates.map(m=>[m.name,m.tp+" / "+(m.tp+m.fn),m.fp+" / "+(m.fp+m.tn),m.f1.toFixed(3)]);
    const evidence=slide("models","5개 모델 비교","같은 시험 제품에서 어느 모델이 앞섰나?",
      grid(["모델","불량 정답 / 실제 불량","양품 오답 / 실제 양품","불량 F1"],rows,"같은 조건의 5개 모델 시험 결과")+
      '<p>텍스트 모델은 같은 결측치 처리법을 사용합니다. 불량 F1은 불량 재현율과 정밀도의 조화평균입니다. 여기서는 시험 F1을 비교하며, 상단 최고 AP 버튼은 학습 데이터 내부 검증에서 모델을 고릅니다.</p>');
    return {answer,evidence};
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
    const ranked=compareModels(sensorRun);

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
