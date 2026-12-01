(() => {
  "use strict";
  const text = value => String(value).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const choices = {types:"불량 유형별 성능", factors:"변수와 오차", limits:"한계와 개선"};
  const reasons = ["가스", "미성형", "초기허용불량"];
  let selected = "types", context;

  function reasonName(value) {
    const clean = String(value || "").replace(/\s/g, "");
    return reasons.find(r => clean.includes(r)) || clean || "사유 미기록";
  }
  function count(run) {
    return run.truth.reduce((acc,y,i) => {
      const isDefect = Number(y) === 1, flagged = Number(run.pred[i]) === 1;
      acc[isDefect ? (flagged ? "tp" : "fn") : (flagged ? "fp" : "tn")]++;
      return acc;
    }, {tp:0,fn:0,fp:0,tn:0});
  }
  function defectTable(sr, vr) {
    const iv = new Map(vr.ids.map((id,i) => [id,i]));
    const groups = new Map(reasons.map(k => [k,{n:0,t:0,v:0}]));
    sr.ids.forEach((id,i) => {
      if (!sr.truth[i]) return;
      const reason = reasonName(window.RG3_VISION.products[id].reason);
      if (!groups.has(reason)) groups.set(reason,{n:0,t:0,v:0});
      const g = groups.get(reason);
      g.n++; g.t+=Number(sr.pred[i]); g.v+=Number(vr.pred[iv.get(id)]);
    });
    const bar = (n,d,k) => d ? `<div class="ia-count-bar"><span><b>${n}</b> / ${d}</span><i><em class="${k}" style="width:${100*n/d}%"></em></i></div>` : "—";
    const rows = Array.from(groups).map(([reason,g]) => `<tr><th scope="row">${text(reason)}</th><td>${g.n}개</td><td>${bar(g.t,g.n,"ia-text")}</td><td>${bar(g.v,g.n,"ia-image")}</td></tr>`).join("");
    const t=count(sr),v=count(vr),good=t.tn+t.fp;
    function describe(model, key) {
      const observed = Array.from(groups).filter(([,g])=>g.n>0);
      if (observed.every(([,g])=>g[key]===0)) return model+" 모델은 모든 유형의 불량을 놓쳤어요.";
      if (observed.every(([,g])=>g[key]===g.n)) return model+" 모델은 이번 시험의 모든 불량을 잡았어요.";
      const missed = observed.filter(([,g])=>g[key]===0).map(([reason])=>reason);
      if (missed.length) return model+" 모델이 한 건도 잡지 못한 유형은 "+missed.map(text).join("·")+"입니다.";
      const highest=observed.map(([name,g])=>({name,n:g.n,hits:g[key]})).sort((a,b)=>b.hits/b.n-a.hits/a.n);
      if (highest.every(x=>x.hits/x.n===highest[0].hits/highest[0].n)) return model+" 모델의 불량 유형별 검출률이 같았어요.";
      const r=highest[0]; return model+" 모델은 "+text(r.name)+"에서 가장 높은 검출률을 보였어요("+r.hits+"/"+r.n+"개).";
    }
    return `<section class="ia-card ia-type"><h2>어떤 불량을 잡았을까?</h2><p class="ia-caption">같은 시험 제품에서 확인한 ‘검출 수 / 실제 불량 수’</p>
      <table><thead><tr><th scope="col">불량 유형</th><th scope="col">실제 불량</th><th scope="col">텍스트 검출</th><th scope="col">이미지 검출</th></tr></thead><tbody>${rows}</tbody></table>
      <div class="ia-callout">${describe("텍스트","t")} ${describe("이미지","v")}</div></section>
      <section class="ia-card ia-side"><h2>양품은 얼마나 잘 구분했나?</h2><p class="ia-caption">실제 양품 ${good}개 기준</p>${[
        ["텍스트",t],["이미지",v]].map(([n,c])=>`<div class="ia-score"><span>${n}</span><div><strong>${c.tn}</strong>개 양품 판정 <small>불량 오경보 ${c.fp}개</small></div></div>`).join("")}</section>`;
  }
  function factors(sr,vr,analysis) {
    const run = analysis.runs[[sr.imputer,sr.split,sr.model].join("|")];
    const imps = run.importance.slice(0,3);
    const max = Math.max(0.000001,...imps.map(i=>Math.abs(i.deltaAP)));
    const ranks = imps.map((f,i) => `<li><span class="ia-rank">${i+1}</span><span>${text(f.label)}</span><i><em style="width:${Math.abs(f.deltaAP)*100/max}%"></em></i><b>${f.deltaAP>=0?"+":""}${f.deltaAP.toFixed(3)}</b></li>`).join("");
    const flat = vr.regionEffects.flat(), peak=Math.max(...flat);
    const rowNames=["위","가운데","아래"], colNames=["왼쪽","왼쪽 중앙","오른쪽 중앙","오른쪽"];
    const loc=i=>rowNames[Math.floor(i/4)]+" · "+colNames[i%4];
    const best=flat.indexOf(peak);
    const overview=analysis.overview;
    const m=run.missing, withG=m.with.tn+m.with.fp, withoutG=m.without.tn+m.without.fp;
    return `<section class="ia-card"><h2>텍스트 모델의 주요 변수</h2><p class="ia-caption">학습 중 검증 제품에서 변수 하나를 섞었을 때의 평균 정밀도(AP) 감소량</p>
      <ol class="ia-ranks">${ranks}</ol><p class="ia-note">값이 클수록 이 조합의 예측이 해당 변수에 더 의존했어요. 서로 연관된 변수는 영향을 나눠 가질 수 있어요.</p></section>
      <section class="ia-card"><h2>이미지 모델이 민감한 위치</h2><p class="ia-caption">시험 이미지의 한 구역을 가렸을 때 불량 점수가 평균적으로 바뀐 크기</p>
      <div class="ia-occlusion"><div class="ia-tiles" aria-label="사진 속 세로 3칸, 가로 4칸의 평균 점수 변화">${flat.map((v,i)=>`<span title="${loc(i)} · ${v.toFixed(4)}" style="--intensity:${peak ? (.12+.83*v/peak) : .12}">${v.toFixed(2)}</span>`).join("")}</div>
      <div><small>가장 큰 변화</small><strong>${loc(best)}</strong><b>${peak.toFixed(3)}점</b></div></div><p class="ia-note">색은 모델 반응의 크기예요. 실제 결함 위치를 판독하려면 위치 주석이 필요해요.</p></section>
      <section class="ia-card ia-wide"><h2>오차 원인 후보 · 양품에 집중된 결측</h2><div class="ia-inline-kpis"><span>결측이 있던 양품 <strong>${overview.missingPass} / ${overview.pass}</strong></span><span>결측이 있던 불량 <strong>${overview.missingFail} / ${overview.fail}</strong></span></div><p class="ia-note">이번 시험에서 텍스트 모델은 결측이 있던 양품 ${withG}개 중 ${m.with.fp}개, 결측이 없던 양품 ${withoutG}개 중 ${m.without.fp}개를 불량으로 오판했어요. 인위적으로 넣은 결측의 영향을 확인하려면 원래 측정값으로 같은 시험을 반복해야 해요.</p></section>`;
  }
  function limitations(sr,analysis) {
    const run=analysis.runs[[sr.imputer,sr.split,sr.model].join("|")], base=count(sr);
    const n=base.tp+base.fn;
    const alt=run.secondaryAdvisory;
    let alternative="";
    if(alt) {
      const a=alt.test||alt.counts||alt;
      alternative=`<div class="ia-thresh"><h3>판정 기준을 바꾸면?</h3><p>학습 검증에서 불량 재현율 80% 이상을 목표로 판정 기준을 다시 정한 뒤, 같은 시험 제품을 채점했어요.</p>
       <table><thead><tr><th>판정 기준</th><th>불량 검출</th><th>양품 오경보</th></tr></thead><tbody><tr><th>발표 모델 · F1 기준</th><td>${base.tp} / ${n}</td><td>${base.fp}개</td></tr><tr><th>재현율 우선 기준</th><td>${a.tp} / ${n}</td><td>${a.fp}개</td></tr></tbody></table></div>`;
    }
    return `<section class="ia-card"><h2>현재 결과의 한계</h2><dl class="ia-next"><div><dt>불량 표본 ${n}개</dt><dd>이번 시험에서는 제품 하나로 재현율이 ${(100/n).toFixed(1)}%p 바뀌어요. 다른 생산일·로트의 불량을 모아 다시 검증해야 해요.</dd></div><div><dt>교육용 합성 사진</dt><dd>실제 냉각 후 촬영한 사진과 검사 기록을 같은 제품 ID로 모아 현장 성능을 확인해야 해요.</dd></div><div><dt>사전 예측의 시점</dt><dd>사이클 시간이 측정된 뒤에 판정해요. 생산 중 개입하려면 충전·보압 시점까지 확보한 신호만으로 다시 학습해야 해요.</dd></div></dl></section>
      <section class="ia-card ia-alternative">${alternative}<p class="ia-note">현장에서는 놓친 불량의 비용과 양품 재검사 비용으로 경보 기준을 정하고, 이후 생산분에서 효과를 확인해요.</p>
      <details class="ia-coverage"><summary>전처리에서 빠진 제품은?</summary><p>RG3 RH 628개 중 IQR 이상치가 7개 항목 이상인 35개(양품 33개·가스 불량 2개)를 제외했어요. 다음 검증에서는 학습 제품으로 IQR을 정하고, 제외 대상 제품의 검출률도 따로 측정해야 해요.</p></details></section>`;
  }
  function draw() {
    const root=document.getElementById("model-analysis");
    if (!root || !context?.sensorRun || !context.imageRun) return;
    const sr=context.sensorRun,vr=context.imageRun,analysis=window.RG3_ANALYSIS;
    if (!analysis) {root.textContent="결과 해석 데이터를 불러올 수 없습니다.";return;}
    const body = selected==="types" ? defectTable(sr,vr) : selected==="factors" ? factors(sr,vr,analysis) : limitations(sr,analysis);
    root.innerHTML = `<div class="ia-controls" role="group" aria-label="해석 항목">${Object.entries(choices).map(([id,label])=>`<button type="button" data-ia-page="${id}" aria-pressed="${id===selected}">${label}</button>`).join("")}</div><div class="ia-grid">${body}</div>`;
    root.querySelectorAll("[data-ia-page]").forEach(button=>button.addEventListener("click",()=>{
      selected=button.dataset.iaPage; draw(); root.querySelector(`[data-ia-page="${selected}"]`).focus();
    }));
  }
  window.RG3Analysis={render(next){context=next; draw();}};
})();
