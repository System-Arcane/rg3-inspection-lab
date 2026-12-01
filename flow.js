(() => {
  "use strict";

  const svgNS = "http://www.w3.org/2000/svg";
  const outcomeLabels = Object.freeze({tp:"불량 정답", fn:"불량 오답", tn:"양품 정답", fp:"양품 오답"});
  const glyphs = {
    "시간":"M12 3a9 9 0 1 0 9 9M12 6v6l4 2M16 3h5v5",
    "위치·속도":"M3 17l5-6 3 3 8-10M15 4h4v4M3 20h17",
    "압력":"M3 17a9 9 0 1 1 18 0M12 15l5-6M5 17h2m3-9 1 2m7 5h2",
    "온도":"M10 14.5V5a2 2 0 0 1 4 0v9.5a4 4 0 1 1-4 0M12 9v9m5-11h3m-3 4h2",
    "r":"M4 17l4-9h8l4 9M7 14h10",
    "g":"M4 17h4l3-10 3 13 3-8h3",
    "b":"M3 16q3-10 6-3t6 0 6-3",
    "tp":"M4 12l5 5L20 6",
    "fn":"M5 12h14M12 5v3m0 8v3",
    "fp":"M12 4L3 19h18zM12 9v4m0 2v1",
    "tn":"M3 12l4 4 7-9m-2 7 3 3 7-9"
  };
  function el(tag, cls, value) {
    const item = document.createElement(tag);
    if (cls) item.className = cls;
    if (value != null) item.textContent = value;
    return item;
  }
  function svgEl(tag, attrs) {
    const item = document.createElementNS(svgNS, tag);
    for(const [k,v] of Object.entries(attrs)) item.setAttribute(k, String(v));
    return item;
  }
  function icon(key) {
    const pic = svgEl("svg",{viewBox:"0 0 24 24",fill:"none",stroke:"currentColor","stroke-width":1.45,"stroke-linecap":"round","stroke-linejoin":"round","aria-hidden":true});
    pic.append(svgEl("path",{d:glyphs[key] || glyphs.g})); return pic;
  }
  const rnd = (n) => { const v = Math.sin(n * 91.729 + 11.325) * 48392.573; return v - Math.floor(v); };
  const num = (n) => Number(n.toFixed(2));
  function groups({view,features}) {
    if (view==="image") {
      return [["r","적색 채널","R"],["g","녹색 채널","G"],["b","청색 채널","B"]];
    }
    const bins = new Map();
    for (const f of features) {
      const group=f.group || "공정값";
      if(!bins.has(group)) bins.set(group,[]);
      bins.get(group).push(f.label);
    }
    return Array.from(bins, ([name,features])=>[name,name,features.length+"개",features.join(" · ")]);
  }
  function endpoints(n, mobile, incoming) {
    return Array.from({length:n},(_,i)=>{
      if(mobile) return [((i+.5)/n)*360, incoming?3:257];
      return [incoming?195:805, ((i+.5)/n)*280];
    });
  }
  function fibers(n, mobile, incoming) {
    const center = mobile?[180,130]:[500,140];
    return endpoints(n,mobile,incoming).map(([x,y], group)=>{
      const pieces=[];
      const color = incoming ? ["#a57afc","#9182ff","#a46fe3","#797bff"][group] : ["#58e9f0","#66cced","#84caf5","#50e8ce"][group];
      for(let line=0;line<13;line++){
        const jitter=(rnd(123+line*3+group*19)-.5)*2, t=(line-6)/6;
        let controls;
        if(mobile) {
          const a=incoming?1:-1;
          controls=[[x+t*3,y],[x+t*9,y+a*(38+8*jitter)],[center[0]+(x-center[0])*.30+t*22,center[1]-a*(18+t*6)],[center[0]+t*22,center[1]]];
        } else {
          const a=incoming?1:-1;
          controls=[[x,y+t*2.7],[x+a*(130+30*jitter),y+t*(21+4*jitter)],[center[0]-a*(147+t*33),center[1]+t*23+15*jitter],[center[0],center[1]+t*17]];
        }
        const points=controls.map(([px,py])=>num(px)+" "+num(py));
        const d="M"+points[0]+" C"+points.slice(1).join(" ");
        if(line===6) pieces.push(`<path class="fl-afterglow" d="${d}" stroke="${color}" stroke-width="5" opacity=".25"/>`);
        pieces.push(`<path d="${d}" stroke="${color}" opacity="${line===6?.87:num(.16+.30*rnd(line+group*21+71))}" stroke-width="${line===6?1.4:.72}"/>`);
        if(line===6) pieces.push(`<path class="fl-current" pathLength="100" d="${d}" stroke="${incoming?"#d5c5ff":"#affbf9"}" stroke-width="1.85" stroke-dasharray="2.5 97.5" style="--delay:${num(-rnd(group+3)*5)}s;--direction:${incoming?"normal":"reverse"}"/>`);
        if (line%2===0) {
          const f=.14+.64*rnd(11*line+group+21), g=1-f;
          const weights=[g**3,3*g*g*f,3*g*f*f,f**3];
          const at=axis=>num(controls.reduce((sum,p,i)=>sum+weights[i]*p[axis],0));
          pieces.push(`<circle cx="${at(0)}" cy="${at(1)}" r="${num(.65+rnd(line+group+82)*.72)}" fill="${color}" opacity=".8"/>`);
        }
      }
      pieces.push(`<circle cx="${x}" cy="${y}" r="9" fill="${color}" opacity=".11"/><circle cx="${x}" cy="${y}" r="3.4" fill="${color}"/><circle cx="${x}" cy="${y}" r="1.55" fill="#e7ffff"/>`);
      return `<g fill="none">${pieces.join("")}</g>`;
    }).join("");
  }
  function field(n,mobile) {
    const w=mobile?360:1000,h=mobile?260:280;
    const svg=svgEl("svg",{class:"fl-network "+(mobile?"fl-network-mobile":"fl-network-wide"),viewBox:`0 0 ${w} ${h}`,preserveAspectRatio:"none","aria-hidden":true});
    const dust=Array.from({length:mobile?50:145},(_,i)=>
      `<circle cx="${num(rnd(i+71)*w)}" cy="${num(rnd(i+846)*h)}" r="${num(.4+rnd(i+18)*.7)}" fill="${i%3?"#90b8e9":"#baa5ff"}" opacity="${num(.13+.31*rnd(i+54))}"/>`).join("");
    svg.innerHTML = dust + fibers(n,mobile,true)+fibers(4,mobile,false);
    return svg;
  }
  function orb() {
    const size=100;
    const orbit=svgEl("svg",{viewBox:"-118 -118 236 236","aria-hidden":true,class:"fl-orbit"});
    let marks="";
    for(let i=0;i<96;i++) {
      const a=i*Math.PI/48, big=i%8===0, r=big?size+2:size+5;
      marks+=`<path d="M${num(Math.cos(a)*r)} ${num(Math.sin(a)*r)}l${num(Math.cos(a)*(big?6:2.3))} ${num(Math.sin(a)*(big?6:2.3))}" opacity="${big?.7:.35}"/>`;
    }
    orbit.innerHTML=`<g fill="none" stroke="#929fdd" stroke-width=".7">${marks}</g><g fill="none" stroke-width=".55"><circle r="112" stroke="#8c90e5" opacity=".21"/><circle r="96" stroke="#7ae6f9" opacity=".39"/></g><path d="M-108 -26A111 111 0 0 1 -67 -88M104 35A111 111 0 0 1 78 78" stroke="#9bb5ff" opacity=".64" fill="none"/><circle cx="0" cy="-112" r="2" fill="#bdcaff"/>`;
    return orbit;
  }
  function globe(modelLabel, counts) {
    const wrap=el("div","fl-core"), sphere=el("div","fl-sphere");
    const name=el("span","fl-core-model",modelLabel);
    const fraction=el("div","fl-fraction");
    fraction.append(el("b","",counts.tp),el("span","","/"),el("strong","",counts.tp+counts.fn));
    sphere.append(name,fraction,el("small","","불량 정답 / 실제 불량"));
    wrap.append(orb(),sphere); return wrap;
  }
  function scoreTerrain(scores,labels) {
    // Every profile vertex represents one test product, kept in the run's evaluation order.
    const x=(i)=>12+i*976/Math.max(1,scores.length-1);
    const track=scores.map((s,i)=>[num(x(i)),num(34-s*24)]);
    const path=track.map(([a,b],i)=>(i?"L":"M")+a+" "+b).join("");
    const svg=svgEl("svg",{viewBox:"0 0 1000 52",preserveAspectRatio:"none","aria-hidden":true});
    // Perspective echoes are offset copies of the identical observed score profile.
    let mesh="";
    for(let row=7;row>=0;row--){
      const points=track.map(([a,b])=>[num(500+(a-500)*(1-row*.007)),num(9+row*2.6+(b-9)*(1-row*.055))]);
      const d=points.map(([a,b],i)=>(i?"L":"M")+a+" "+b).join("");
      mesh+=`<path d="${d}" fill="none" stroke="url(#fl-spectrum)" opacity="${row?num(.10+(7-row)*.027):.65}" stroke-width="${row?.65:1.12}"/>`;
      if (row===6) mesh+=points.map(([a,b],i)=>i%3?"":`<path d="M${a} ${b}L${track[i][0]} ${track[i][1]}" stroke="url(#fl-spectrum)" stroke-width=".6" opacity=".26"/>`).join("");
    }
    const hits=track.flatMap(([a,b],i)=>labels[i]?`<circle cx="${a}" cy="${b}" r="2.3" fill="#ffb48d"/>`:[]).join("");
    svg.innerHTML=`<defs><linearGradient id="fl-spectrum" x1="0" x2="1" y1="0" y2="0"><stop stop-color="#ae7dff"/><stop offset=".52" stop-color="#597df1"/><stop offset="1" stop-color="#51e4e8"/></linearGradient></defs><path d="${path} L988 52H12Z" fill="url(#fl-spectrum)" opacity=".06"/>${mesh}${hits}`;
    return svg;
  }
  function draw(ctx) {
    const root=document.getElementById("model-flow");
    if(!root || !ctx.run) return;
    const {view,run,modelLabel,splitLabel,onOutcome}=ctx;
    const inputs=groups(ctx);
    const counts={tp:0,fn:0,fp:0,tn:0};
    run.truth.forEach((y,i)=>counts[y?(run.pred[i]?"tp":"fn"):(run.pred[i]?"fp":"tn")]++);
    const matched=run.truth.length;
    const panel=el("figure","fl-panel");
    panel.setAttribute("aria-label",(view==="image"?"이미지":"텍스트")+" 모델의 입력과 같은 시험 제품의 판정 결과");
    const cap=el("figcaption","fl-cap");
    const h=el("h2","","모델 판정 흐름");
    const meta=el("span","fl-meta",splitLabel+" · 시험 "+matched+"개");
    cap.append(h,meta);
    const graph=el("div","fl-graph");
    graph.append(field(inputs.length,false),field(inputs.length,true));
    const il=el("div","fl-inputs"), ol=el("div","fl-outputs");
    il.setAttribute("aria-label",view==="image"?"입력 채널":"입력 측정값");ol.setAttribute("aria-label","검사 기록과 대조한 시험 결과");
    inputs.forEach(([key,label,count,detail])=>{
      const row=el("div","fl-input");
      if(detail) row.title=detail;
      const circ=el("span","fl-symbol");circ.append(icon(key));
      const name=el("span","fl-io-label",label);const val=el("span","fl-in-count",count);
      row.append(circ,name,val); il.append(row);
    });
    Object.entries(outcomeLabels).forEach(([k,label])=>{
      const b=el("button","fl-output"); b.type="button";b.dataset.flowOutcome=k;
      b.setAttribute("aria-label",label+" "+counts[k]+"개 제품 보기");
      const actual=k==="tp"||k==="fn"?"불량":"양품";
      const predicted=k==="tp"||k==="fp"?"불량":"양품";
      b.title="실제 "+actual+" · 모델 예측 "+predicted;
      b.setAttribute("aria-description",b.title);
      const circ=el("span","fl-symbol");circ.append(icon(k));
      const qty=el("b","fl-count",counts[k]);qty.append(el("span","fl-unit","개"));
      b.append(circ,el("span","fl-io-label",label),qty);
      b.addEventListener("click",()=>onOutcome?.(k));ol.append(b);
    });
    graph.append(il,globe(modelLabel,counts),ol);
    const subtitles=el("div","fl-sides");
    const inTitle=view==="image"?"입력 · RGB "+(window.RG3_VISION?.protocol.width||160)+" × "+(window.RG3_VISION?.protocol.height||128):"입력 · 공정 측정값 "+ctx.features.length+"개";
    subtitles.append(el("span","",inTitle),el("span","","출력 · 검사 결과 대조"));
    const base=el("div","fl-base");base.append(scoreTerrain(run.scores,run.truth));
    const legends=el("div","fl-legends");
    legends.append(el("span","","시험 제품별 불량 점수"),el("span","fl-actual","실제 불량"),el("span","fl-axis","시험 제품 순서 →"));
    base.append(legends);
    panel.append(cap,subtitles,graph);
    if (matched > 0 && counts.tp+counts.fp===matched) {
      panel.append(el("p","fl-verdict-note","시험 제품 "+matched+"개를 모두 불량으로 예측했습니다. 실제 양품 "+counts.fp+"개도 전부 불량으로 판정됐습니다."));
    }
    panel.append(base);
    root.replaceChildren(panel);
  }
  window.RG3Flow={render:draw,outcomeLabels};
})();
