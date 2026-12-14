/* ShopLens site: k-means galaxy hero, cohorts, segments, churn and value charts */
(async () => {
  const K = window.KIT, css = K.css;
  const get = n => fetch("data/" + n + "?v=1").then(r => r.json());
  const [O, C, S, CH, V] = await Promise.all(["overview.json", "cohorts.json", "segments.json", "churn.json", "clv.json"].map(get));
  const COL = ["#f97316", "#db2777", "#8b5cf6", "#0ea5e9", "#10b981", "#eab308"];
  const fmt = v => v.toLocaleString(undefined, { maximumFractionDigits: 0 });
  const dlong = d => new Date(d).toLocaleDateString(undefined, { day: "numeric", month: "long", year: "numeric" });
  document.querySelectorAll(".hz").forEach(e => e.textContent = CH.horizon); document.querySelectorAll(".snap").forEach(e => e.textContent = dlong(CH.test_cutoff)); document.querySelectorAll(".cutA").forEach(e => e.textContent = dlong(CH.train_cutoff));

  // ------------------------------------------------ hero: live k-means
  (() => {
    let W, H, pts = [], cents = [], phase = 0, tPhase = 0, lastT = null;
    const K4 = 4;
    const reseed = () => {
      const blobs = Array.from({ length: K4 }, (_, k) => ({ x: W * (W < 760 ? .2 + .6 * Math.random() : .55 + .4 * Math.random()), y: H * (.15 + .7 * Math.random()), s: 40 + Math.random() * 60 }));
      pts.forEach(p => { const b = blobs[Math.floor(Math.random() * K4)]; const a = Math.random() * 6.28, r = Math.sqrt(Math.random()) * b.s * 1.6; p.tx = b.x + Math.cos(a) * r; p.ty = b.y + Math.sin(a) * r * .8; p.k = -1; });
      cents = Array.from({ length: K4 }, () => ({ x: W * (.5 + .45 * Math.random()), y: H * (.1 + .8 * Math.random()), tx: 0, ty: 0 })); cents.forEach(c => { c.tx = c.x; c.ty = c.y; });
      phase = 0; tPhase = 0;
    };
    K.hero(document.getElementById("fx"), {
      resize(w, h) { W = w; H = h; const n = Math.min(900, Math.floor(w * h / 1400)); pts = Array.from({ length: n }, () => ({ x: Math.random() * w, y: Math.random() * h, tx: 0, ty: 0, k: -1 })); reseed(); },
      draw(c, w, h, t, m) {
        const dark = document.documentElement.dataset.theme === "dark";
        c.clearRect(0, 0, w, h);
        const dt = lastT == null ? 1 / 60 : Math.min(.1, Math.max(0, t - lastT)); lastT = t; tPhase += dt;
        const fp = 1 - Math.pow(1 - .03, dt * 60), fc = 1 - Math.pow(1 - .08, dt * 60);
        // every ~1.1 s run one k-means step: assign then move centroids; restart after 9 steps
        if (tPhase > 1.1) { tPhase = 0; phase++;
          if (phase > 9) reseed();
          else { pts.forEach(p => { let best = 0, bd = 1e12; cents.forEach((q, i) => { const d = (p.tx - q.x) ** 2 + (p.ty - q.y) ** 2; if (d < bd) { bd = d; best = i; } }); p.k = best; });
            cents.forEach((q, i) => { const mine = pts.filter(p => p.k === i); if (mine.length) { q.tx = mine.reduce((s, p) => s + p.tx, 0) / mine.length; q.ty = mine.reduce((s, p) => s + p.ty, 0) / mine.length; } }); } }
        for (const p of pts) {
          let ax = (p.tx - p.x) * fp, ay = (p.ty - p.y) * fp; const dx = p.x - m.x, dy = p.y - m.y, d2 = dx * dx + dy * dy;
          if (d2 < 9000) { ax += dx / Math.sqrt(d2) * 3 * dt * 60; ay += dy / Math.sqrt(d2) * 3 * dt * 60; }
          p.x += ax + Math.sin(t + p.tx) * .2; p.y += ay + Math.cos(t + p.ty) * .2;
          c.fillStyle = p.k < 0 ? (dark ? "rgba(148,163,184,.5)" : "rgba(100,116,139,.4)") : COL[p.k] + (dark ? "dd" : "bb");
          c.beginPath(); c.arc(p.x, p.y, 2.3, 0, 7); c.fill();
        }
        cents.forEach((q, i) => { q.x += (q.tx - q.x) * fc; q.y += (q.ty - q.y) * fc;
          c.strokeStyle = COL[i]; c.lineWidth = 2; c.beginPath(); c.arc(q.x, q.y, 11 + Math.sin(t * 3 + i) * 2, 0, 7); c.stroke();
          c.beginPath(); c.moveTo(q.x - 6, q.y); c.lineTo(q.x + 6, q.y); c.moveTo(q.x, q.y - 6); c.lineTo(q.x, q.y + 6); c.stroke(); });
        c.fillStyle = dark ? "#c3cede" : "#334155"; c.font = "600 12px " + css("--mono"); c.textAlign = "right";
        c.fillText(phase === 0 ? "k-means: initialising" : `k-means iteration ${Math.min(phase, 9)}`, w - 24, h - 30); c.textAlign = "left";
      }
    });
  })();

  // ------------------------------------------------ overview
  const set = (id, v, d, pre, suf) => { const el = document.getElementById(id); el.dataset.count = v; el.dataset.dec = d || 0; if (pre) el.dataset.pre = pre; if (suf) el.dataset.suf = suf; };
  set("kCust", O.customers); set("kOrders", O.orders); set("kRev", O.revenue / 1e6, 2, "", "M"); set("kTop", O.top20_share, 1, "", "%");
  document.getElementById("ovLead").textContent = `${fmt(O.customers)} customers in ${O.countries} countries placed ${fmt(O.orders)} orders between ${O.start} and ${O.end}, with an average order of £${O.aov.toFixed(0)}. ${O.uk_share}% of revenue came from the UK, and the top 20% of customers brought in ${O.top20_share}% of it.`;
  const mon = K.lineChart(document.getElementById("cMonthly"), { x: O.monthly.month, height: 290, xTicks: 8, yMin: 0,
    xFmt: (v, full) => { const [y, m] = v.split("-"); return new Date(+y, +m - 1).toLocaleDateString(undefined, full ? { month: "long", year: "numeric" } : { month: "short", year: "2-digit" }); },
    yFmt: v => fmt(v), series: [{ name: "Revenue £k", data: O.monthly.revenue.map(v => Math.round(v / 1000)), color: "#f97316", fill: true, width: 2.5 }, { name: "Active customers", data: O.monthly.customers, color: "#db2777", width: 2 }] });
  K.observe(document.getElementById("monCard"), () => mon.play(2200));
  const lz = K.lineChart(document.getElementById("cLorenz"), { x: O.lorenz.x, height: 290, yMin: 0, yMax: 100, xTicks: 5, xFmt: (v, full) => full ? "Top " + v + "% of customers" : v + "%", yFmt: v => Math.round(v) + "%",
    series: [{ name: "Equality", data: O.lorenz.x, color: "#94a3b8", dash: [5, 5], width: 1.4 }, { name: "Revenue share", data: O.lorenz.y, color: "#f97316", fill: true, width: 2.6 }] });
  K.observe(document.getElementById("lzCard"), () => lz.play());
  const dh = K.heatmap(document.getElementById("cDH"), { rows: O.dowhour.rows, cols: O.dowhour.cols, values: O.dowhour.values, labelW: 46, cell: 30,
    color: f => `rgba(249,115,22,${.06 + .94 * f})`, tipFmt: v => fmt(v) + " orders" });
  K.observe(document.getElementById("dhCard"), () => dh.play());
  const ct = K.barChart(document.getElementById("cCountry"), { labels: O.country_revenue.labels, values: O.country_revenue.revenue, labelW: 130, fmt: v => "£" + (v / 1e6 >= 1 ? (v / 1e6).toFixed(2) + "M" : (v / 1e3).toFixed(0) + "k"), color: "#db2777", rowH: 30 });
  K.observe(document.getElementById("ctCard"), () => ct.play());

  // ------------------------------------------------ cohorts
  const coh = K.heatmap(document.getElementById("cCohort"), { rows: C.cohorts, cols: C.values[0].map((_, i) => i === 0 ? "Month 0" : "+" + i), values: C.values.map(r => r.map(v => v ?? 0)),
    labelW: 80, cell: 30, max: 50, showVal: v => v ? Math.round(v) : "", tipFmt: v => v ? v.toFixed(1) + "% ordered again" : "no data yet",
    color: (f, v) => v ? `rgba(219,39,119,${.08 + .92 * Math.min(1, f)})` : "rgba(148,163,184,.08)" });
  K.observe(document.getElementById("cohCard"), () => coh.play(1800));

  // ------------------------------------------------ segments
  const segs = S.segments, wrap = document.getElementById("segCards"); let focus = null;
  const colOf = id => COL[segs.findIndex(s => s.id === id) % COL.length];
  segs.forEach((s, i) => { const el = document.createElement("div"); el.className = "card seg-c rv" + (i ? " d" + i : ""); el.style.setProperty("--c", COL[i]);
    el.innerHTML = `<h3>${s.name}</h3><div class="n">${s.share}%</div><div style="color:var(--mute);font-size:13px">${fmt(s.customers)} customers</div>
      <dl><dt>Days since last order</dt><dd>${s.median_recency}</dd><dt>Orders</dt><dd>${s.median_frequency}</dd><dt>Total spend</dt><dd>£${fmt(s.median_spend)}</dd>
      <dt>Churned next ${CH.horizon} months</dt><dd>${s.churn_next_6m}%</dd><dt>Share of next ${CH.horizon} months' revenue</dt><dd>${s.future_rev_share}%</dd></dl>`;
    el.onclick = () => { focus = focus === s.id ? null : s.id; wrap.querySelectorAll(".seg-c").forEach((x, j) => x.classList.toggle("on", segs[j].id === focus)); drawScatter(1); };
    wrap.appendChild(el); K.observe(el); });
  document.getElementById("segLegend").innerHTML = segs.map((s, i) => `<span><b style="background:${COL[i]}"></b>${s.name}</span>`).join("");
  document.getElementById("silNote").textContent = `Silhouette score by number of clusters: ${Object.entries(S.silhouette).map(([k, v]) => k + " → " + v).join(", ")}. Four clusters were kept because each is distinct and easy to act on. Axes use log scales; showing a sample of 1,800 customers.`;
  const pts = S.scatter.recency.map((r, i) => ({ x: Math.log10(r + 1), y: Math.log10(S.scatter.monetary[i] + 1), k: S.scatter.seg[i] }));
  let sc;
  const drawScatter = p => { const o = { height: 360, xMin: 0, xMax: 3, yMin: 0, yMax: 5.5, r: 2.6, alpha: .75, xLabel: "Days since last order (log10, 1 to 1,000)", yLabel: "Total spend £ (log10)",
      points: pts.map(d => ({ x: d.x, y: d.y, c: focus == null || d.k === focus ? colOf(d.k) : "rgba(148,163,184,.25)" })) };
    if (!sc) { sc = K.scatter(document.getElementById("cScatter"), o); K.observe(document.getElementById("scCard"), () => sc.play(1800)); } else { sc = K.scatter(document.getElementById("cScatter"), o); sc.play(700); } };
  drawScatter(0);

  // ------------------------------------------------ churn
  const tb = document.querySelector("#tChurn tbody"); const bestC = CH.models.reduce((a, b) => b.AUROC > a.AUROC ? b : a);
  CH.models.forEach(m => { const tr = document.createElement("tr"); if (m === bestC) tr.className = "best"; tr.innerHTML = `<td>${m.model}</td><td class="n">${m.AUROC.toFixed(3)}</td><td class="n">${m.PR_AUC.toFixed(3)}</td>`; tb.appendChild(tr); });
  document.getElementById("churnNote").textContent = `${fmt(CH.train_customers)} customers at the training cutoff (${CH.train_churn_rate}% churned) and ${fmt(CH.test_customers)} at the test cutoff (${CH.test_churn_rate}% churned).`;
  const roc = K.lineChart(document.getElementById("cRoc"), { x: CH.roc.grid, height: 290, yMin: 0, yMax: 1, xTicks: 5, xFmt: v => (+v).toFixed(1), yFmt: v => (+v).toFixed(1),
    series: [{ name: "Chance", data: CH.roc.grid, color: "#cbd5e1", dash: [5, 5], width: 1.2, noTip: true }, { name: "Recency only", data: CH.roc.recency, color: "#94a3b8", width: 2 }, { name: "XGBoost", data: CH.roc.xgb, color: "#db2777", width: 1.8 }, { name: "Logistic regression", data: CH.roc.lr, color: "#f97316", width: 2.6, fill: true }] });
  K.observe(document.getElementById("rocCard"), () => roc.play());
  const ib = K.barChart(document.getElementById("cImp"), { labels: CH.importance.map(d => d.feature), values: CH.importance.map(d => d.value), labelW: 210, fmt: v => v.toFixed(3), color: "#db2777", rowH: 30 });
  K.observe(document.getElementById("impCard"), () => ib.play());

  // ------------------------------------------------ value
  const cap = K.groupBars(document.getElementById("cCapture"), { labels: V.capture.q.map(q => "Top " + q + "%"), height: 320, valFmt: v => Math.round(v) + "%",
    series: [{ name: "Model", data: V.capture.model, color: "#f97316" }, { name: "Past spend rate", data: V.capture.baseline, color: "#94a3b8" }, { name: "Perfect hindsight", data: V.capture.perfect, color: "#e5e7eb" }] });
  K.observe(document.getElementById("capCard"), () => cap.play());
  const i20 = V.capture.q.indexOf(20);
  set("kCap", V.capture.model[i20], 1, "", "%"); document.getElementById("kCapL").textContent = `Next-${CH.horizon}-month revenue covered by the model's top 20% (past spend rate: ${V.capture.baseline[i20]}%)`;
  set("kRho", V.spearman_model, 2); document.getElementById("kRhoL").textContent = `Spearman rank correlation with actual spend (past spend rate: ${V.spearman_baseline})`;

  // ------------------------------------------------ cleaning funnel
  const f = document.getElementById("funnel"), mx = O.cleaning[0].rows;
  f.innerHTML = O.cleaning.map(s => `<div class="fstep"><div><div style="font-size:13.5px">${s.step}</div><div class="fbar" style="--w:${(s.rows / mx).toFixed(3)}"></div></div><b style="font-family:var(--mono)">${fmt(s.rows)}</b></div>`).join("");
  f.closest(".card").classList.add("rv"); K.observe(f.closest(".card"));
})();
