/* BenthicSage project page: task explorer, native charts and a lightbox. Data: static/data/site.json */
(function () {
  "use strict";
  const THEMES = [["Seabed cover", "#2E8FD1"], ["Occurrence and abundance", "#22A890"], ["Coral status", "#E8573C"]];
  const OK = "#1E9E6A", BAD = "#D8483B", OURS = "#EF7722";
  const NS = "http://www.w3.org/2000/svg";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const el = (tag, attrs = {}, kids = []) => {
    const e = tag.startsWith("svg:") ? document.createElementNS(NS, tag.slice(4)) : document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null) continue;
      if (k === "text") e.textContent = v; else if (k === "html") e.innerHTML = v; else e.setAttribute(k, v);
    }
    (Array.isArray(kids) ? kids : [kids]).forEach((c) => c != null && e.append(c));
    return e;
  };
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const fmt = (v, d = 2) => Number(v).toFixed(d);

  /* ---------- CATAMI path rendering ---------- */
  function pathHTML(p) {
    if (p == null || p === "") return '<span class="ans__none">no answer</span>';
    const parts = String(p).split(">").map((x) => x.trim()).filter(Boolean);
    return '<span class="path">' + parts.map((x, i) => `<span class="path__n" style="--d:${i}">${esc(x)}</span>`).join('<span class="path__s">›</span>') + "</span>";
  }
  function valueHTML(task, v, gold) {
    if (v == null) return '<span class="ans__none">no answer</span>';
    if (Array.isArray(v)) { // unparseable / wrong format, e.g. zero-shot point lists
      const labels = [...new Set(v.map((x) => (x && (x.label || x.bbox_2d)) ? (x.label || "box") : JSON.stringify(x)))];
      return `<span class="ans__raw">${esc(labels.join(", "))}</span> <span class="ans__tag">wrong format</span>`;
    }
    if (typeof v !== "object") return `<span class="ans__raw">${esc(v)}</span>`;
    const out = [];
    if ("present" in v) out.push(`<b class="ans__big">${v.present ? "Present" : "Absent"}</b>`);
    if ("count" in v) out.push(`<b class="ans__big">${v.count}</b> <span class="ans__unit">${v.count === 1 ? "individual" : "individuals"}</span>`);
    if ("genus" in v) out.push(`<b class="ans__big"><i>${esc(v.genus)}</i></b>`);
    if ("catami" in v) out.push(typeof v.catami === "string" ? pathHTML(v.catami) : `<span class="ans__raw">${esc(JSON.stringify(v.catami))}</span> <span class="ans__tag">not a path</span>`);
    if ("state" in v) out.push(`<span class="ans__state">${esc(v.state)}</span>`);
    return out.join("");
  }
  function verdict(ok) {
    if (typeof ok === "boolean") return ok ? `<span class="mark mark--ok" title="right">✓</span>` : `<span class="mark mark--bad" title="wrong">✕</span>`;
    if (ok && typeof ok === "object") {
      const m = ok.major_acc, f = ok.fine_acc, good = m === 1 && f === 1;
      return `<span class="vd"><span class="mark ${good ? "mark--ok" : "mark--bad"}">${good ? "✓" : "✕"}</span><small>category ${Math.round(m * 100)}%<br>growth form ${Math.round(f * 100)}%</small></span>`;
    }
    return "";
  }

  /* ---------- overlay on an example image ---------- */
  function overlay(task, c) {
    const W = c.w, H = c.h, sx = W / 1000, sy = H / 1000;
    const svg = el("svg:svg", { viewBox: `0 0 ${W} ${H}`, class: "tx__ov", "aria-hidden": "true" });
    const r = Math.max(W, H) / 60;
    if (c.points) {
      c.points.forEach((p) => {
        const right = c.trained && c.gold && c.trained[String(p.n)] === c.gold[String(p.n)];
        const g = el("svg:g", { transform: `translate(${p.x * sx},${p.y * sy})` });
        g.append(el("svg:circle", { r: r * 1.12, fill: right ? OK : BAD, stroke: "#fff", "stroke-width": r * 0.18 }));
        g.append(el("svg:text", { "text-anchor": "middle", dy: "0.35em", "font-size": r * 1.15, fill: "#fff", "font-weight": 600, text: p.n }));
        svg.append(g);
      });
    }
    const boxes = (c.boxes || []).concat(c.box ? [c.box] : []);
    boxes.forEach((b) => svg.append(el("svg:rect", { x: b[0] * sx, y: b[1] * sy, width: (b[2] - b[0]) * sx, height: (b[3] - b[1]) * sy,
      rx: r * 0.35, fill: "none", stroke: "#FFD34D", "stroke-width": r * 0.32, "vector-effect": "non-scaling-stroke", style: "stroke-width:3px" })));
    return svg;
  }

  /* ---------- task explorer ---------- */
  function explorer(D) {
    const root = $("#tx");
    if (!root) return;
    const state = { task: "habitat", mode: "fixed" };
    const tabs = $(".tx__tabs", root);
    THEMES.forEach(([name, col], th) => {
      const grp = el("div", { class: "tx__theme", style: `--t:${col}` }, el("span", { class: "tx__tname", text: name }));
      D.tasks.filter((t) => t.theme === th).forEach((t) => {
        grp.append(el("button", { class: "tx__tab", role: "tab", type: "button", "data-task": t.key, "aria-selected": "false", text: t.name }));
      });
      tabs.append(grp);
    });
    tabs.addEventListener("click", (e) => { const b = e.target.closest("[data-task]"); if (b) { state.task = b.dataset.task; render(); } });
    $$(".seg button", root).forEach((b) => b.addEventListener("click", () => { state.mode = b.dataset.mode; render(); }));
    function render() {
      const t = D.tasks.find((x) => x.key === state.task), c = D.cases[state.task][state.mode];
      const col = THEMES[t.theme][1];
      root.style.setProperty("--t", col);
      $$(".tx__tab", root).forEach((b) => b.setAttribute("aria-selected", String(b.dataset.task === state.task)));
      $$(".seg button", root).forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === state.mode)));
      const stage = $(".tx__stage", root);
      stage.replaceChildren(el("img", { src: c.image, width: c.w, height: c.h, alt: `${t.name} example from ${c.source}` }), overlay(state.task, c));
      stage.style.aspectRatio = `${c.w} / ${c.h}`;
      $(".tx__src", root).textContent = `${THEMES[t.theme][0]} · test image from ${({ benthicnet: "BenthicNet", coralscapes: "Coralscapes", deepfish: "DeepFish", coralvqa: "CoralVQA", noaa: "NOAA" })[c.source] || c.source}`;
      $(".tx__name", root).textContent = t.name;
      $(".tx__q", root).textContent = c.question;
      $(".tx__metrics", root).textContent = t.metrics.join(" · ");
      const ans = $(".tx__ans", root);
      if (state.task === "point_label") {
        const keys = Object.keys(c.gold).sort((a, b) => a - b);
        const zsList = Array.isArray(c.zero_shot);
        ans.innerHTML = `<div class="pt"><div class="pt__head"><span>#</span><span>Expert label</span><span>BenthicSage</span></div>` +
          keys.map((k) => { const ok = c.trained[k] === c.gold[k];
            return `<div class="pt__row"><span class="pt__n" style="background:${ok ? OK : BAD}">${k}</span><span>${pathHTML(c.gold[k])}</span><span>${ok ? '<span class="mark mark--ok">✓</span>' : pathHTML(c.trained[k])}</span></div>`; }).join("") +
          `</div><div class="ans ans--zs"><span class="ans__who">Zero-shot</span><span class="ans__v">${zsList ? valueHTML("point_label", c.zero_shot) : esc(JSON.stringify(c.zero_shot))}</span>${verdict(c.ok_zero_shot)}</div>` +
          `<div class="ans ans--ours"><span class="ans__who">BenthicSage</span><span class="ans__v">labels in the table above</span>${verdict(c.ok_trained)}</div>`;
      } else {
        ans.innerHTML =
          `<div class="ans ans--gold"><span class="ans__who">Reference</span><span class="ans__v">${valueHTML(state.task, c.gold)}</span></div>` +
          `<div class="ans ans--zs"><span class="ans__who">Zero-shot</span><span class="ans__v">${valueHTML(state.task, c.zero_shot)}</span>${verdict(c.ok_zero_shot)}</div>` +
          `<div class="ans ans--ours"><span class="ans__who">BenthicSage</span><span class="ans__v">${valueHTML(state.task, c.trained)}</span>${verdict(c.ok_trained)}</div>`;
      }
      $(".tx__note", root).textContent = c.note.replace(/^[^:]*:\s*/, "").replace(/\btrained\b/gi, "BenthicSage").replace(/^./, (m) => m.toUpperCase());
    }
    render();
    // hard-case thumbnails elsewhere on the page open the explorer
    $$("[data-open-task]").forEach((a) => a.addEventListener("click", (e) => {
      e.preventDefault(); state.task = a.dataset.openTask; state.mode = a.dataset.openMode || "fixed"; render();
      root.scrollIntoView({ behavior: "smooth", block: "start" });
    }));
  }

  /* ---------- composition ---------- */
  function composition(D) {
    const C = D.composition, SRC_COL = ["#003092", "#8F93D1", "#00879E", "#9FE0E3", "#B03A6F", "#F2C14E"];
    const box = $("#comp-tasks");
    if (box) {
      const max = Math.max(...Object.values(C.per_task).map((v) => v.reduce((a, b) => a + b, 0)));
      box.append(el("div", { class: "legend" }, C.sources.map((s, i) => el("span", {}, [el("i", { style: `background:${SRC_COL[i]}` }), s + (s === "ReefVitals" ? " (ours)" : "")]))));
      D.tasks.forEach((t) => {
        const v = C.per_task[t.key], tot = v.reduce((a, b) => a + b, 0);
        const bar = el("div", { class: "sbar__track" });
        v.forEach((n, i) => n && bar.append(el("span", { style: `width:${(n / max) * 100}%;background:${SRC_COL[i]}`, title: `${C.sources[i]}: ${n}` })));
        box.append(el("div", { class: "sbar" }, [el("span", { class: "sbar__name", style: `color:${THEMES[t.theme][1]}`, text: t.name }), bar, el("span", { class: "sbar__n", text: tot.toLocaleString("en-US") })]));
      });
    }
    const dn = $("#comp-splits");
    if (dn) {
      const S = Object.entries(C.splits), tot = S.reduce((a, [, v]) => a + v, 0), cols = ["#3E5C8A", "#CBD6E6", "#8FA6C8"];
      const R = 60, r = 38, svg = el("svg:svg", { viewBox: "-70 -70 140 140", class: "donut", role: "img", "aria-label": "Questions per split" });
      let a0 = -Math.PI / 2;
      S.forEach(([, v], i) => {
        const a1 = a0 + (v / tot) * 2 * Math.PI, large = a1 - a0 > Math.PI ? 1 : 0, p = (a, rad) => `${rad * Math.cos(a)} ${rad * Math.sin(a)}`;
        svg.append(el("svg:path", { d: `M${p(a0, R)} A${R} ${R} 0 ${large} 1 ${p(a1, R)} L${p(a1, r)} A${r} ${r} 0 ${large} 0 ${p(a0, r)}Z`, fill: cols[i], stroke: "#fff", "stroke-width": 1 }));
        a0 = a1;
      });
      svg.append(el("svg:text", { "text-anchor": "middle", y: 2, class: "donut__n", text: tot.toLocaleString("en-US") }));
      svg.append(el("svg:text", { "text-anchor": "middle", y: 16, class: "donut__l", text: "questions" }));
      dn.append(svg, el("ul", { class: "donut__key" }, S.map(([k, v], i) => el("li", {}, [el("i", { style: `background:${cols[i]}` }), el("b", { text: k }), ` ${v.toLocaleString("en-US")} · ${((v / tot) * 100).toFixed(1)}%`]))));
    }
    const dp = $("#comp-depth");
    if (dp) {
      const L = ["#CFE2F3", "#F4C7C3", "#8F93D1", "#93C2B0", "#F3D47F", "#E8B7D9"], m = Math.max(...C.depth);
      C.depth.forEach((v, i) => dp.append(el("div", { class: "vbar" }, [el("span", { class: "vbar__n", text: v.toLocaleString("en-US") }),
        el("span", { class: "vbar__b", style: `height:${Math.max((v / m) * 100, 1.5)}%;background:${L[i]}` }), el("span", { class: "vbar__l", text: `Level ${i + 1}` })])));
    }
  }

  /* ---------- results chart ---------- */
  function results(D) {
    const root = $("#res");
    if (!root) return;
    const state = { task: "habitat", second: false };
    const tabs = $(".res__tabs", root);
    D.tasks.forEach((t) => tabs.append(el("button", { type: "button", class: "chip", "data-task": t.key, style: `--t:${THEMES[t.theme][1]}`, text: t.name })));
    tabs.addEventListener("click", (e) => { const b = e.target.closest("[data-task]"); if (b) { state.task = b.dataset.task; draw(); } });
    $$(".res__metric button", root).forEach((b) => b.addEventListener("click", () => { state.second = b.dataset.second === "1"; draw(); }));
    const GROUPS = [["reference", "Image-free baselines"], ["zero-shot", "Open models, zero-shot"], ["proprietary", "Proprietary models, zero-shot"], ["trained", "BenthicSage"]];
    function draw() {
      const t = D.tasks.find((x) => x.key === state.task);
      const rs = D.results.filter((r) => r.task === state.task);
      const R = rs[state.second ? 1 : 0];
      $$(".chip", tabs).forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.task === state.task)));
      $$(".res__metric button", root).forEach((b, i) => { b.textContent = rs[i].metric_name; b.setAttribute("aria-pressed", String((i === 1) === state.second)); });
      const max = R.lower_better ? Math.max(...R.systems.map((s) => s.hi)) * 1.05 : 1;
      const chart = $(".res__chart", root);
      chart.replaceChildren();
      GROUPS.forEach(([use, label]) => {
        const sys = R.systems.filter((s) => s.use === use);
        if (!sys.length) return;
        const g = el("div", { class: `rg rg--${use}` }, el("p", { class: "rg__label", text: label }));
        sys.forEach((s) => {
          const w = (v) => `${Math.max(0, Math.min(1, v / max)) * 100}%`;
          g.append(el("div", { class: "rrow" }, [
            el("span", { class: "rrow__name", text: s.label }),
            el("span", { class: "rrow__track" }, [
              el("span", { class: "rrow__bar", style: `width:${w(s.v)};background:${s.color}` }),
              el("span", { class: "rrow__ci", style: `left:${w(s.lo)};width:calc(${w(s.hi)} - ${w(s.lo)})` }),
            ]),
            el("span", { class: "rrow__v", text: fmt(s.v) }),
          ]));
        });
        chart.append(g);
      });
      $(".res__note", root).textContent = R.lower_better ? `${R.metric_name}: lower is better. Bars show the estimate, whiskers the 95% bootstrap interval.`
        : `${R.metric_name}, from 0 to 1. Bars show the estimate, whiskers the 95% bootstrap interval.`;
      const best = (u) => Math.max(...R.systems.filter((s) => s.use === u).map((s) => s.v));
      const bestLow = (u) => Math.min(...R.systems.filter((s) => s.use === u).map((s) => s.v));
      const ours = R.lower_better ? bestLow("trained") : best("trained"), zs = R.lower_better ? Math.min(bestLow("zero-shot"), bestLow("proprietary")) : Math.max(best("zero-shot"), best("proprietary"));
      $(".res__lead", root).innerHTML = `<span style="color:${THEMES[t.theme][1]}">${t.name}</span> · best BenthicSage <b style="color:${OURS}">${fmt(ours)}</b> vs best zero-shot <b>${fmt(zs)}</b>`;
    }
    draw();
  }

  /* ---------- monitoring ---------- */
  function monitoring(D) {
    const g = $("#cover-grid");
    if (g) D.cover.forEach((c) => {
      const S = 100, max = Math.max(5, ...c.points.flat()) * 1.05, k = S / max;
      const svg = el("svg:svg", { viewBox: `-2 -2 ${S + 4} ${S + 4}`, class: "sc", role: "img", "aria-label": `${c.name}: predicted against reference cover` });
      svg.append(el("svg:rect", { x: 0, y: 0, width: S, height: S, fill: "none", stroke: "var(--color-rule)" }));
      svg.append(el("svg:line", { x1: 0, y1: S, x2: S, y2: 0, stroke: "#9AA1AC", "stroke-dasharray": "3 3", "stroke-width": 0.8 }));
      c.points.forEach(([x, y]) => svg.append(el("svg:circle", { cx: x * k, cy: S - y * k, r: 1.6, fill: "#1F9BB0", "fill-opacity": 0.55 })));
      g.append(el("figure", { class: "scell" }, [svg, el("figcaption", { html: `<b>${esc(c.name)}</b><span>r ${fmt(c.r)} · MAE ${fmt(c.mae, 1)} pp</span>` })]));
    });
    const cb = $("#cost");
    if (cb) {
      const lo = Math.log10(0.1), hi = Math.log10(30);
      const rows = D.cost.slice().sort((a, b) => a.usd - b.usd);
      rows.forEach((r) => cb.append(el("div", { class: "rrow" }, [
        el("span", { class: "rrow__name", text: r.label + (r.use === "trained" ? "" : "") }),
        el("span", { class: "rrow__track" }, el("span", { class: "rrow__bar", style: `width:${((Math.log10(r.usd) - lo) / (hi - lo)) * 100}%;background:${r.color}` })),
        el("span", { class: "rrow__v", text: "$" + (r.usd < 1 ? r.usd.toFixed(2) : r.usd.toFixed(1)) }),
      ])));
    }
    const rg = $("#regions");
    if (rg) D.regions.forEach((r) => rg.append(el("div", { class: "rrow" }, [
      el("span", { class: "rrow__name", html: `${esc(r.name)} <small>${r.sites} sites</small>` }),
      el("span", { class: "rrow__track" }, [el("span", { class: "rrow__bar", style: `width:${r.v * 100}%;background:#1F9BB0` }),
        el("span", { class: "rrow__ci", style: `left:${r.lo * 100}%;width:${(r.hi - r.lo) * 100}%` })]),
      el("span", { class: "rrow__v", text: fmt(r.v) }),
    ])));
  }


  /* ---------- ReefVitals expert points: CATAMI class colour, state marker, hover path ---------- */
  function rvOverlay(R, i, big) {
    const f = R.frames[i];
    const r = (big ? 0.0062 : 0.0095) * f.w, sx = f.w / 1000, sy = f.h / 1000;
    const svg = el("svg:svg", { viewBox: `0 0 ${f.w} ${f.h}`, class: "rvp__ov" });
    f.points.forEach((p) => {
      const g = el("svg:g", { class: "rvp__pt", transform: `translate(${p.x * sx},${p.y * sy})` });
      const c = R.colors[p.g];
      if (p.s === "predation") g.append(el("svg:circle", { r: r * 1.75, fill: "none", stroke: "#FF3B30", "stroke-width": r * 0.55 }));
      if (p.s === "dead") g.append(el("svg:circle", { r: r * 0.85, fill: "rgba(0,0,0,.25)", stroke: c, "stroke-width": r * 0.55 }));
      else g.append(el("svg:circle", { r, fill: c, stroke: "rgba(0,0,0,.55)", "stroke-width": r * 0.22 }));
      g.append(el("svg:circle", { r: r * 2.2, fill: "transparent" }));
      g.dataset.k = p.g;
      g.dataset.tip = p.p;
      g.dataset.grp = p.s ? "Health state: " + (p.s === "predation" ? "starfish feeding scar" : p.s) : "No health state (not a coral point)";
      svg.append(g);
    });
    return svg;
  }
  function rvHighlight(key) {
    $$(".rvp__ov").forEach((svg) => {
      svg.classList.toggle("hl", !!key);
      $$(".rvp__pt", svg).forEach((g) => g.classList.toggle("on", g.dataset.k === key));
    });
    $$(".rvleg__i").forEach((b) => b.classList.toggle("on", b.dataset.k === key));
  }
  function rvLegend(R) {
    const box = $("#rvleg");
    if (!box) return;
    R.legend.forEach((grp) => {
      const row = el("div", { class: "rvleg__g" }, el("span", { class: "rvleg__pre", text: grp.prefix + " ›" }));
      const items = el("div", { class: "rvleg__items" });
      grp.items.forEach((it) => {
        const b = el("button", { type: "button", class: "rvleg__i", "data-k": it.key, title: it.key.replace(/ > /g, " › ") },
          [el("i", { style: `background:${it.color}` }), el("span", { text: it.label }), el("small", { text: String(it.n) })]);
        ["mouseenter", "focus"].forEach((ev) => b.addEventListener(ev, () => rvHighlight(it.key)));
        ["mouseleave", "blur"].forEach((ev) => b.addEventListener(ev, () => rvHighlight(null)));
        items.append(b);
      });
      row.append(items);
      box.append(row);
    });
  }
  function rvPoints(D) {
    const R = D.rv_points;
    if (!R) return;
    const tip = el("div", { class: "rvp__tip", role: "tooltip" });
    document.body.append(tip);
    window.__rvTip = tip;
    const show = (e) => {
      const g = e.target.closest(".rvp__pt");
      if (!g) { tip.style.opacity = 0; return; }
      tip.innerHTML = `<b>${esc(g.dataset.tip)}</b><span>${esc(g.dataset.grp)}</span>`;
      tip.style.opacity = 1;
      const x = Math.min(e.clientX + 14, window.innerWidth - tip.offsetWidth - 8), y = e.clientY + 16;
      tip.style.transform = `translate(${x}px, ${y}px)`;
    };
    document.addEventListener("pointermove", show);
    $$(".rvp[data-rvp]").forEach((fig) => {
      const a = $("a", fig);
      a.append(rvOverlay(R, +fig.dataset.rvp, false));
    });
    window.__rvp = (i) => rvOverlay(R, i, true);
    rvLegend(R);
  }


  /* ---------- world map of the benchmark images ---------- */
  function worldMap(D) {
    const M = D.map, box = $("#worldmap");
    if (!M || !box) return;
    const SRC = { BenthicNet: "#003092", CoralVQA: "#8F93D1", Coralscapes: "#00879E", DeepFish: "#5FC9CF", NOAA: "#B03A6F", ReefVitals: "#F2B705" };
    const k = M.w / (M.x1 - M.x0);
    const X = (lon) => ((lon < M.x0 ? lon + 360 : lon) - M.x0) * k, Y = (lat) => (M.lat1 - lat) * k;
    const svg = el("svg:svg", { viewBox: `0 0 ${M.w} ${M.h}`, class: "wm", role: "img", "aria-label": "World map of Benthic-VLBench image locations by source" });
    svg.append(el("svg:rect", { x: 0, y: 0, width: M.w, height: M.h, rx: 10, class: "wm__sea" }));
    svg.append(el("svg:path", { d: M.land, class: "wm__land" }));
    const max = Math.max(...M.points.map((p) => p.n)), R = (n) => 2.2 + 17 * Math.sqrt(n / max);
    M.points.slice().sort((a, b) => b.n - a.n).forEach((p) => {
      const c = SRC[p.src] || "#888";
      const g = el("svg:circle", { cx: X(p.lon), cy: Y(p.lat), r: p.approx ? Math.max(R(p.n), 6) : R(p.n), class: "wm__pt" + (p.approx ? " wm__pt--approx" : ""),
        fill: c, stroke: p.approx ? c : "#fff" });
      g.dataset.tip = p.name;
      g.dataset.grp = `${p.src} · ${p.n.toLocaleString("en-US")} image${p.n === 1 ? "" : "s"}${p.approx ? " · approximate location" : ""}`;
      g.classList.add("rvp__pt");
      svg.append(g);
    });
    // size key
    const ky = M.h - 22;
    [[100, "100"], [1000, "1k"], [5000, "5k images"]].forEach(([n, lab], i) => {
      const x = 28 + i * 70;
      svg.append(el("svg:circle", { cx: x, cy: ky, r: R(n), class: "wm__key" }));
      svg.append(el("svg:text", { x: x + R(n) + 4, y: ky + 4, class: "wm__keyt", text: lab }));
    });
    box.append(svg);
    const tot = {};
    M.points.forEach((p) => { tot[p.src] = (tot[p.src] || 0) + p.n; });
    const key = $("#mapkey");
    Object.keys(SRC).forEach((s) => key.append(el("li", {}, [el("i", { class: "sw", style: `--c:${SRC[s]}` }), `${s}${s === "ReefVitals" ? " (ours)" : ""} `, el("small", { text: (tot[s] || 0).toLocaleString("en-US") })])));
    key.append(el("li", {}, [el("i", { class: "sw sw--dash" }), "approximate location"]));
  }

  /* ---------- lightbox ---------- */
  function lightbox() {
    const dlg = el("dialog", { class: "lb", "aria-label": "Enlarged image" }, [el("button", { class: "lb__x", type: "button", "aria-label": "Close", text: "×" }), el("div", { class: "lb__wrap" }, el("img", { alt: "" }))]);
    document.body.append(dlg);
    const close = () => dlg.close();
    dlg.addEventListener("close", () => { if (window.__rvTip) { window.__rvTip.style.opacity = 0; document.body.append(window.__rvTip); } });
    $(".lb__x", dlg).addEventListener("click", close);
    dlg.addEventListener("click", (e) => { if (e.target === dlg) close(); });
    document.addEventListener("click", (e) => {
      const a = e.target.closest("a[data-zoom], a[data-zoom-rvp]");
      if (!a) return;
      e.preventDefault();
      const img = $("img", dlg); img.src = a.getAttribute("href"); img.alt = ($("img", a) || {}).alt || "";
      const old = $(".rvp__ov", dlg); if (old) old.remove();
      dlg.classList.toggle("lb--pts", a.hasAttribute("data-zoom-rvp"));
      if (a.hasAttribute("data-zoom-rvp") && window.__rvp) $(".lb__wrap", dlg).append(window.__rvp(+a.dataset.zoomRvp));
      if (window.__rvTip) { window.__rvTip.style.opacity = 0; dlg.append(window.__rvTip); }
      dlg.showModal();
    });
  }

  lightbox();
  fetch("static/data/site.json").then((r) => r.json()).then((D) => { explorer(D); composition(D); results(D); monitoring(D); rvPoints(D); worldMap(D); })
    .catch((e) => console.error("site data", e));
})();
