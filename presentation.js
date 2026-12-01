(() => {
  "use strict";
  const doc=document.documentElement, button=document.getElementById("fullscreen-toggle"), controls=document.getElementById("conditions");
  if (!button || !controls) return;
  const automatic=matchMedia("(min-width:900px) and (min-height:500px) and (orientation:landscape)");
  const displayFull=matchMedia("(display-mode:fullscreen)");
  let fallback=false, scheduled=false, index=0, previousPage="", current=[], marked=[];
  const node=selector=>document.querySelector(selector);
  const pager=document.createElement("div"); pager.id="fit-pager";pager.hidden=true;pager.setAttribute("role","group");pager.setAttribute("aria-label","화면 단위로 보기");
  const prev=document.createElement("button"),next=document.createElement("button"),title=document.createElement("span");
  prev.type=next.type="button";prev.textContent="←";next.textContent="→";prev.setAttribute("aria-label","이전 화면");next.setAttribute("aria-label","다음 화면");title.setAttribute("aria-live","polite");
  pager.append(prev,title,next);document.getElementById("performance-page").before(pager);
  const hasFullscreen=()=>Boolean(document.fullscreenElement || document.webkitFullscreenElement || displayFull.matches);

  function activePane() {
    return document.querySelector("#workspace > .page-pane:not([hidden])");
  }
  function resetMarks() {
    marked.forEach(el=>el.removeAttribute("data-slide-omit"));marked=[];
  }
  function pageSets(pane) {
    const get=s=>pane.querySelector(s), many=s=>Array.from(pane.querySelectorAll(s));
    const set=(label,...nodes)=>({label,nodes:nodes.filter(Boolean)});
    switch(pane.id) {
      case "performance-page":
        return [set("모델 판정 흐름",get("#model-flow")),set("모델별 성능",get(".score-section"))];
      case "predict-page": {
        const inputs=get(".inputs");
        return [set("양불 예측",get(".forecast")),...many(".slider-group").map(el=>set(el.querySelector("h3").textContent+" 입력",inputs,el))];
      }
      case "analysis-page": {
        if (get("#case-evidence").open) {
          return [set("제품별 검출 비교",get(".match-board")),set("시험 제품 확인",get(".filter-group"),get(".product-browser"))];
        }
        const open=get(".ia-finding details[open]");
        if (open) return Array.from(open.querySelectorAll(".ia-evidence > [data-ia-slide]"),el=>set(el.dataset.iaSlide,el));
        return [set("모델별 성능",get(".ia-types")),set("한계와 개선",get(".ia-limits")),
          set("주요 변수와 오차",get(".ia-factors"))];
      }
      case "line-page":
        return [set("가상 사출 라인과 제어",get(".ln-stage")),set("텍스트 모델 판정",get(".ln-output")),set("제품 측정과 기록",get(".ln-reads"),get(".ln-history-head"),get(".ln-history"))];
      default:return [];
    }
  }
  function paginate(pane, sets) {
    current=sets;
    index=Math.max(0,Math.min(index,sets.length-1));
    const show=new Set(sets[index].nodes), all=new Set(sets.flatMap(page=>page.nodes));
    all.forEach(el=>{if(!show.has(el)){el.setAttribute("data-slide-omit","");marked.push(el);}});
    const label=sets[index].label+"  "+(index+1)+" / "+sets.length;
    if(title.textContent!==label) title.textContent=label;
    prev.disabled=index===0;next.disabled=index===sets.length-1;
    pager.hidden=false;
    pane.classList.add("slide-paged");
  }

  function fitRatio() {
    const rect=document.body.getBoundingClientRect();
    const footer=document.querySelector(".frame > footer").getBoundingClientRect();
    const height=Math.max(rect.height,footer.bottom-rect.top,document.scrollingElement.scrollHeight>window.innerHeight ? document.scrollingElement.scrollHeight : 0);
    return (window.innerHeight-3) / Math.max(1,height);
  }
  function useZoom(value) {
    document.body.style.zoom=value>=.999 ? "" : String(value);
  }
  function fitScreen() {
    scheduled=false;
    const full=hasFullscreen(), explicit=full||fallback;
    const enabled=automatic.matches||explicit;
    doc.classList.toggle("rg3-fit",enabled);
    button.setAttribute("aria-pressed",String(explicit));
    const browserFull=displayFull.matches && !document.fullscreenElement && !document.webkitFullscreenElement;
    const caption=explicit ? (fallback ? "화면 맞춤 해제" : browserFull ? "F11로 종료" : "전체화면 종료") : "전체화면";
    if(button.textContent!==caption) button.textContent=caption;
    resetMarks();pager.hidden=true;current=[];
    document.querySelector(".page-pane.slide-paged")?.classList.remove("slide-paged");
    useZoom(1);
    const pane=activePane();
    if(!enabled||!pane)return;
    const analysisOpen=pane.querySelector(".ia-finding details[open]");
    const key=pane.id+(pane.querySelector("#case-evidence")?.open?"-evidence":"")+(analysisOpen?.dataset.evidence||"");
    if(previousPage!==key) {
      const returnIndex=pane.id==="analysis-page" && !analysisOpen && previousPage.startsWith("analysis-page")
        ? Array.from(pane.querySelectorAll(".ia-finding details")).findIndex(el=>pane.id+el.dataset.evidence===previousPage)
        : -1;
      previousPage=key;
      index=returnIndex>=0 ? returnIndex : pane.querySelector("#case-evidence[open] [data-outcome-filter]") ? 1 : 0;
    }
    if(fitRatio()<.887) {
      const sets=pageSets(pane);
      if(sets.length>1) paginate(pane,sets);
    }
    let applied=1;
    for(let attempt=0;attempt<8;attempt++) {
      const ratio=fitRatio();
      if(ratio>=.999)break;
      applied=Math.max(.76,Math.floor(applied*ratio*1000)/1000);
      useZoom(applied);
      if(applied<=.76)break;
    }
    if(window.scrollY)window.scrollTo(0,0);
  }
  function schedule() {
    if(!scheduled){scheduled=true;requestAnimationFrame(fitScreen);}
  }
  function step(delta) {
    if(!current.length)return;
    index=Math.max(0,Math.min(index+delta,current.length-1));fitScreen();
  }
  prev.addEventListener("click",()=>step(-1));next.addEventListener("click",()=>step(1));
  // The confusion matrix can make this pane tall enough to require a second page.
  // Keep the score controls the presenter just used on screen after measuring again.
  node("#performance-page .score-section").addEventListener("click",()=>{index=1;},true);
  const keepFactorCard=event=>{
    const card=event.target.closest(".ia-factors");
    if (card && !card.querySelector("details[open]")) index=2;
  };
  node("#analysis-page").addEventListener("click",keepFactorCard,true);
  node("#analysis-page").addEventListener("change",keepFactorCard,true);
  button.addEventListener("click",async()=>{
    if(fallback) {fallback=false;schedule();return;}
    const enter=doc.requestFullscreen||doc.webkitRequestFullscreen;
    const exit=document.exitFullscreen||document.webkitExitFullscreen;
    try {
      if(document.fullscreenElement||document.webkitFullscreenElement) await exit.call(document);
      else if(!displayFull.matches) {
        if(enter) await enter.call(doc);
        else fallback=true;
      } else if(!document.fullscreenElement) {
        // F11 fullscreen belongs to the browser; its own key returns to the normal window.
        button.title="브라우저 전체화면은 F11 또는 Esc로 종료하세요.";
      }
    } catch {fallback=true;}
    schedule();
  });
  document.addEventListener("keydown",event=>{if(event.key==="Escape"&&fallback){fallback=false;schedule();}});
  document.addEventListener("toggle",event=>{
    const detail=event.target;
    if(detail.matches?.(".ia-finding details[open]")&&doc.classList.contains("rg3-fit")) {
      document.querySelectorAll(".ia-finding details[open]").forEach(other=>{if(other!==detail)other.open=false;});
    }
    schedule();
  },true);
  document.addEventListener("fullscreenchange",schedule);document.addEventListener("webkitfullscreenchange",schedule);
  window.addEventListener("resize",schedule);window.addEventListener("hashchange",schedule);
  automatic.addEventListener("change",schedule);displayFull.addEventListener("change",schedule);
  const workspace=document.getElementById("workspace");
  new ResizeObserver(()=>{
    if(doc.classList.contains("rg3-fit") && document.scrollingElement.scrollHeight>window.innerHeight+1 && Number(document.body.style.zoom||1)>.76) schedule();
  }).observe(workspace);
  new MutationObserver(records=>{
    if(records.some(record=>record.target!==pager&&!pager.contains(record.target)&&record.target.id!=="fullscreen-toggle")) schedule();
  }).observe(workspace,{subtree:true,childList:true,attributes:true,attributeFilter:["hidden","open"]});
  window.addEventListener("load",schedule);document.fonts?.ready.then(schedule);schedule();
})();

