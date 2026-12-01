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
    const reasonText = found => Array.from(reasons, ([reason, v])=>[reason,found?v.text:v.total-v.text])
      .filter(([,count])=>count>0).map(([reason,count])=>escape(reason)+" "+count+"개").join(" · ");
    const goods = groups.tn.length+groups.fp.length, defects = groups.tp.length+groups.fn.length;
    const right = groups.tp.length
      ? "불량 "+defects+"개 중 <strong>"+reasonText(true)+"</strong>를 잡았습니다."
      : "";
    const wrong = groups.fn.length
      ? "<strong>"+reasonText(false)+"</strong>를 놓쳤습니다."
      : "놓친 불량은 <strong>0개</strong>였습니다.";
    const comparison = groups.fn.length ? [groups.tp.length ? "tp" : "tn", "fn"] : ["tp","fp"];
    const [leftKey,rightKey] = comparison;
    const [left,rightValue] = comparison.map(key=>stats[key][0].median);
    let observation = "";
    if (left!==null && rightValue!==null) {
      const lv=quantity(left,measures[0]), rv=quantity(rightValue,measures[0]);
      observation = lv===rv
        ? outcomes[leftKey]+"과 "+outcomes[rightKey]+"의 충진 시간 중앙값은 모두 <strong>"+lv+"</strong>였습니다."
        : "충진 시간 중앙값은 "+outcomes[leftKey]+"에서 <strong>"+lv+"</strong>, "+outcomes[rightKey]+"에서 <strong>"+rv+"</strong>였습니다.";
    }
    const answer = '<div class="ia-case-summary"><div><b>잘 맞힌 제품</b><p>양품 '+goods+'개 중 <strong>'+groups.tn.length+
      '개</strong>를 맞혔습니다. '+right+'</p></div><div><b>놓치거나 잘못 경보한 제품</b><p>'+wrong+
      ' 양품 <strong>'+groups.fp.length+'개</strong>에 불량 경보를 냈습니다.</p></div></div>'+
      (observation?'<p class="ia-case-observation">'+observation+'</p>':'');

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
      '<p>실험 조합을 바꿔도 같은 두 항목을 비교합니다. 중앙값은 각 그룹의 센서값을 순서대로 놓았을 때 가운데 값입니다. 빈칸은 계산에서 뺐습니다.</p>');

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
