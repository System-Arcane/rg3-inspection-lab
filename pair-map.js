(() => {
  "use strict";
  const svgNS = "http://www.w3.org/2000/svg";

  function render(host, products, selected, productLabel, onSelect) {
    const graph = document.createElement("div");
    graph.className = "pair-network";
    const pageSize = 6;
    const page = Math.floor(Math.max(0, products.findIndex(row => row.id === selected)) / pageSize);
    const start = page * pageSize;
    const visible = products.slice(start, start + pageSize);
    graph.style.setProperty("--pair-rows", visible.length);
    const headings = document.createElement("div");
    headings.className = "pair-headings";
    for (const label of ["텍스트 모델", "실제 불량 제품", "이미지 모델"]) {
      const title = document.createElement("span");
      title.textContent = label;
      headings.append(title);
    }
    const bed = document.createElement("div");
    bed.className = "pair-bed";
    const chart = document.createElementNS(svgNS, "svg");
    chart.setAttribute("viewBox", "0 0 1000 1000");
    chart.setAttribute("preserveAspectRatio", "none");
    chart.setAttribute("aria-hidden", "true");
    const indexToY = i => (i + .5) / visible.length * 1000;
    const sideY = hit => hit ? 270 : 730;
    const paths = new Map();
    function activate(id) {
      for (const [key, lines] of paths) {
        lines.forEach(path => path.classList.toggle("pair-emphasis", key === id));
      }
    }
    function connect(row, i, side) {
      const left = side === "s", hit = Boolean(row[side]);
      const x = left ? 155 : 845, startY = sideY(hit), y = indexToY(i);
      const path = document.createElementNS(svgNS, "path");
      path.setAttribute("d", `M ${x} ${startY} C ${left ? 310 : 690} ${startY}, ${left ? 318 : 682} ${y}, 500 ${y}`);
      path.setAttribute("class", `pair-edge ${left ? "pair-text-edge" : "pair-image-edge"} ${hit ? "pair-hit" : "pair-miss"}`);
      path.setAttribute("vector-effect", "non-scaling-stroke");
      chart.append(path);
      return path;
    }
    visible.forEach((row, i) => paths.set(row.id, [connect(row, i, "s"), connect(row, i, "v")]));
    bed.append(chart);
    for (const side of ["s", "v"]) {
      for (const hit of [true, false]) {
        const status = document.createElement("div");
        status.className = `pair-outcome ${side === "s" ? "pair-text-outcome" : "pair-image-outcome"} ${hit ? "" : "is-missed"}`;
        status.style.top = sideY(hit)/10+"%";
        const dot = document.createElement("i"), label = document.createElement("span"), count = document.createElement("strong");
        label.textContent = window.RG3Flow.outcomeLabels[hit ? "tp" : "fn"];
        count.textContent = products.filter(r => Boolean(r[side]) === hit).length+"개";
        status.append(dot, label, count); bed.append(status);
      }
    }
    visible.forEach((row,i) => {
      const point = document.createElement("button");
      point.type = "button";
      point.className = "pair-product";
      point.style.top = indexToY(i)/10+"%";
      point.setAttribute("aria-pressed", String(row.id === selected));
      const labels=window.RG3Flow.outcomeLabels;
      point.setAttribute("aria-label", productLabel(row.id)+" · 텍스트 "+labels[row.s?"tp":"fn"]+" · 이미지 "+labels[row.v?"tp":"fn"]);
      point.title=point.getAttribute("aria-label");
      point.textContent = productLabel(row.id);
      point.addEventListener("mouseenter",()=>activate(row.id));
      point.addEventListener("mouseleave",()=>activate(selected));
      point.addEventListener("focus",()=>activate(row.id));
      point.addEventListener("blur",()=>activate(selected));
      point.addEventListener("click",()=>onSelect(row.id));
      bed.append(point);
    });
    activate(selected);
    graph.append(headings, bed);
    if (products.length > pageSize) {
      const nav = document.createElement("div");
      nav.className = "pair-pager";
      nav.setAttribute("role", "group");
      nav.setAttribute("aria-label", "불량 제품 연결도 페이지");
      const range = document.createElement("span");
      range.textContent = "전체 불량 "+products.length+"개 중 "+(start+1)+"–"+(start+visible.length);
      for (const [direction, label, symbol] of [[-1,"이전 제품","←"],[1,"다음 제품","→"]]) {
        const button = document.createElement("button");
        const target = products[start + direction*pageSize];
        button.type = "button";
        button.setAttribute("aria-label",label);
        button.textContent = symbol;
        button.disabled = !target;
        button.addEventListener("click",()=>onSelect(target.id));
        if (direction===1) nav.append(range);
        nav.append(button);
      }
      graph.append(nav);
    }
    host.replaceChildren(graph);
  }
  window.RG3PairMap={render};
})();
