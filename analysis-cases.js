(() => {
  "use strict";

  const outcomes = {
    tn: "맞힌 양품",
    tp: "잡은 불량",
    fn: "놓친 불량",
    fp: "불량으로 잘못 본 양품"
  };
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
    const defectTypes = [...reasons].filter(([,v])=>v.total>0).sort((a,b)=>a[1].text/a[1].total-b[1].text/b[1].total);
    const typeResult=defectTypes.map(([reason,v])=>{
      const label=escape(reason);
      if (!v.text) return label+" "+v.total+"개 모두 놓침";
      if (v.text===v.total) return label+" "+v.total+"개 모두 검출";
      return label+" "+v.total+"개 중 "+v.text+"개 검출";
    }).join(" · ");
    const classLabel = (cls,good) => goodRate===defectRate ? cls :
      ((good && weakDefects) || (!good && !weakDefects) ? "더 잘 맞힌 쪽 · " : "취약한 쪽 · ")+cls;
    const goodBlock='<div><b>'+classLabel("양품",true)+'</b><p>양품 '+goods+'개 중 '+groups.tn.length+'개 통과 · '+groups.fp.length+'개 오경보</p></div>';
    const badBlock='<div><b>'+classLabel("불량",false)+'</b><p>'+typeResult+'</p></div>';
    const answer='<p><strong>'+takeaway+'</strong> '+detail+'</p><div class="ia-case-summary">'+
      (weakDefects?goodBlock+badBlock:badBlock+goodBlock)+'</div>';

    const reasonRows=Array.from(reasons, ([reason,v])=>[escape(reason),v.total+"개",v.total?v.text+"개":"—",v.total?v.image+"개":"—"]);
    const reasonTable=slide("types","불량 유형별 비교","어떤 종류의 불량을 잡았나?",
      grid(["불량 유형","실제 불량","텍스트 검출","이미지 검출"],reasonRows,"시험 제품의 불량 유형별 검출 수")+
      '<p>같은 시험 제품을 센서값과 사진으로 각각 판정했습니다. 표의 — 표시는 이 시험에 해당 불량이 없다는 뜻입니다.</p>');

    const medianRows=Object.entries(groups).map(([key,group])=>[
      outcomes[key],group.length+"개",...stats[key].map((s,j)=>s.n
        ? quantity(s.median,measures[j])+(s.n<group.length?' <small>('+s.n+'개 관측)</small>':'')
        : group.length?"측정값 없음":"—")
    ]);
    const measurements=slide("measurements","그룹별 센서값","맞힌 제품과 틀린 제품은 센서값이 얼마나 달랐나?",
      grid(["텍스트 판정 결과","제품 수","충진 시간 중앙값","최대 사출 압력 중앙값"],medianRows,"시험 그룹별 충진 시간과 최대 사출 압력의 중앙값")+
      '<p>중앙값은 빈칸을 뺀 뒤 측정값을 순서대로 놓았을 때 가운데 값입니다. 첫 화면의 사례는 두 센서값이 모두 기록되고 양품·불량이 함께 나온 조합 중, 취약한 쪽의 오류가 가장 많았던 사례입니다.</p>');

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
    return {answer, evidence:reasonTable+measurements+examples(["tn","tp"],"right","맞힌 제품 예시")+examples(["fn","fp"],"wrong","틀린 제품 예시")};
  }
  window.RG3Cases = {build};
})();
