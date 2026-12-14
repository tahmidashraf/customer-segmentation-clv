/* Customer Analytics front end */
(() => {
  const K = window.KIT, E = window.ENGINE; E.workerUrl = window.ENGINE_WORKER;
  const $ = id => document.getElementById(id), COL = ["#f97316", "#db2777", "#8b5cf6", "#0ea5e9", "#10b981", "#eab308"];
  const engine = () => E.start(["pandas", "scikit-learn", "scipy", "lightgbm"], "customers.py?v=2");
  engine().catch(() => {});
  const pg = $("prog"), bar = pg.querySelector("i"), msg = pg.querySelector(".msg");
  const setP = (m, p) => { pg.classList.add("on"); msg.textContent = m; if (p != null) bar.style.width = Math.max(2, p) + "%"; };
  const fail = e => { $("err").textContent = e.message || String(e); $("err").classList.add("on"); pg.classList.remove("on"); $("run").disabled = false; };
  let scale = .6; E.onProgress((m, p) => setP(m, p * scale));
  const money = v => Math.abs(v) >= 1e6 ? (v / 1e6).toFixed(2) + "M" : Math.abs(v) >= 1e4 ? (v / 1e3).toFixed(0) + "k" : Math.round(v).toLocaleString();
  let info, R, fname = "";

  const load = async (bytes, name) => {
    $("err").classList.remove("on"); $("res").classList.remove("on"); $("map").style.display = "none";
    try { fname = name; setP("Starting Python", 4); scale = .6; await engine(); info = await E.call("inspect", {}, bytes); pg.classList.remove("on");
      $("info").innerHTML = `<b>${name}</b> · ${info.rows.toLocaleString()} rows · ${info.columns.length} columns`;
      $("prev").innerHTML = `<table><thead><tr>${info.columns.map(c => `<th>${c}</th>`).join("")}</tr></thead><tbody>${info.preview.map(r => `<tr>${r.map(v => `<td>${v}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
      const opts = (list, sel, blank) => (blank ? `<option value="">(none)</option>` : "") + list.map(c => `<option${c === sel ? " selected" : ""}>${c}</option>`).join("");
      const g = info.guess;
      $("mCust").innerHTML = opts(info.columns, g.customer); $("mDate").innerHTML = opts(info.dates, g.date);
      $("mAmt").innerHTML = opts(info.numeric, g.amount, true); $("mQty").innerHTML = opts(info.numeric, g.quantity, true); $("mPrice").innerHTML = opts(info.numeric, g.price, true);
      $("mOrder").innerHTML = opts(info.columns, g.order, true); $("map").style.display = "block";
    } catch (e) { fail(e); }
  };
  E.dropzone($("drop"), async f => { try { load(await E.readBytes(f), f.name); } catch (e) { fail(e); } });
  $("sample").onclick = async e => { e.stopPropagation(); try { setP("Loading the sample", 3); load(await E.fetchBytes("samples/online_retail_orders.csv"), "online_retail_orders.csv"); } catch (er) { fail(er); } };

  $("run").onclick = async () => {
    $("err").classList.remove("on"); $("run").disabled = true; scale = 1;
    try { R = await E.call("analyze", { customer: $("mCust").value, date: $("mDate").value, amount: $("mAmt").value || null, quantity: $("mQty").value || null, price: $("mPrice").value || null, order: $("mOrder").value || null, horizon_months: +$("mH").value || null });
      pg.classList.remove("on"); show(); } catch (e) { fail(e); }
    $("run").disabled = false;
  };

  const show = () => {
    const O = R.overview, H = R.horizon_months; $("res").classList.add("on");
    const set = (id, v) => $(id).textContent = v;
    set("kC", O.customers.toLocaleString()); set("kR", money(O.revenue)); set("kT", O.top20_share.toFixed(1) + "%"); set("kV", money(R.total_clv)); set("kVL", `Predicted revenue from current customers, next ${H} months`);
    const c = R.clv_check, champ = R.segments[0], ch = R.churn;
    let s = `${O.customers.toLocaleString()} customers placed ${O.orders.toLocaleString()} orders between ${O.start} and ${O.end} (average order ${money(O.aov)}). ${O.repeat_share.toFixed(0)}% bought on more than one day, and the top 20% of customers brought in ${O.top20_share.toFixed(0)}% of revenue. ` +
      `The ${R.k} segments were chosen by silhouette score; "${champ.name}" are ${champ.share.toFixed(0)}% of customers but ${champ.revenue_share.toFixed(0)}% of revenue. `;
    if (c) { const err = (c.predicted_total / c.actual_total - 1) * 100; s += `Checked on the ${c.weeks.toFixed(0)} weeks after ${c.cal_end}, the lifetime-value model predicted ${Math.round(c.predicted_total).toLocaleString()} repeat purchase days against ${Math.round(c.actual_total).toLocaleString()} actual (${err >= 0 ? "+" : ""}${err.toFixed(0)}%), with a rank correlation of ${c.spearman.toFixed(2)}. ` + (Math.abs(err) > 15 ? "Totals that far off usually mean seasonality, which BG/NBD does not model, so treat the totals as a baseline and the ranking as the useful part. " : ""); }
    if (ch) { const best = ch.models.reduce((a, b) => b.AUROC > a.AUROC ? b : a); s += `For churn, ${best.model} ranked customers best (AUROC ${best.AUROC.toFixed(2)}). `; }
    if (R.unusual) s += `${R.unusual} customers are unusual big accounts that fit no segment.`;
    $("summary").textContent = s;
    $("segs").innerHTML = R.segments.map((g, i) => `<div class="card seg-c" style="--c:${COL[i % 6]}"><h3>${g.name}</h3><div class="n">${g.share.toFixed(1)}%</div><div style="color:var(--mute);font-size:13px">${g.customers.toLocaleString()} customers</div>
      <dl><dt>Days since last purchase</dt><dd>${g.median_recency}</dd><dt>Purchase days</dt><dd>${g.median_orders}</dd><dt>Total spend</dt><dd>${money(g.median_spend)}</dd><dt>Share of revenue</dt><dd>${g.revenue_share.toFixed(1)}%</dd>
      <dt>Share of predicted value</dt><dd>${g.clv_share.toFixed(1)}%</dd><dt>Churn risk</dt><dd>${g.churn_risk.toFixed(0)}%</dd></dl></div>`).join("");
    const segIx = Object.fromEntries(R.segments.map((g, i) => [g.name, i]));
    $("lgS").innerHTML = R.segments.map((g, i) => `<span><b style="background:${COL[i % 6]}"></b>${g.name}</span>`).join("");
    const S = R.scatter;
    K.scatter($("cScatter"), { height: 320, xMin: 0, xMax: Math.ceil(Math.log10(Math.max(...S.recency) + 1) * 2) / 2, r: 2.6, alpha: .7, xLabel: "Days since last purchase (log10)", yLabel: "Total spend (log10)",
      points: S.recency.map((r, i) => ({ x: Math.log10(r + 1), y: Math.log10(Math.max(S.spend[i], 0) + 1), c: S.unusual[i] ? "#111827" : COL[segIx[S.seg[i]] % 6] })) }).play(1300);
    const M = O.monthly;
    K.lineChart($("cMonth"), { x: M.month, height: 300, xTicks: 6, yMin: 0, yFmt: money, series: [{ name: "Revenue", data: M.revenue, color: "#f97316", fill: true, width: 2.4 }] }).play(1600);
    const Co = O.cohorts;
    K.heatmap($("cCoh"), { rows: Co.rows, cols: Co.values[0].map((_, i) => i ? "+" + i : "Month 0"), values: Co.values.map(r => r.map(v => v ?? 0)), labelW: 80, cell: 28, max: 50, showVal: v => v ? Math.round(v) : "",
      tipFmt: v => v ? v.toFixed(1) + "% bought again" : "no data", color: (f, v) => v ? `rgba(219,39,119,${.08 + .92 * Math.min(1, f)})` : "rgba(148,163,184,.08)" }).play(1500);
    if (c) { K.groupBars($("cHold"), { labels: c.by_freq.x.map(x => x + " repeat days"), height: 300, valFmt: v => v.toFixed(1), series: [{ name: "Predicted", data: c.by_freq.pred, color: "#f97316" }, { name: "Actual", data: c.by_freq.act, color: "#64748b" }] }).play(1200);
      $("holdNote").textContent = `Average purchases in the ${c.weeks.toFixed(0)} weeks after ${c.cal_end}, grouped by how many repeat purchase days each customer had before it. ${c.customers.toLocaleString()} customers.`; }
    else $("holdNote").textContent = "Not enough history before the holdout period to run the check.";
    const tb = $("tChurn").querySelector("tbody"); tb.innerHTML = "";
    if (ch) { const best = ch.models.reduce((a, b) => b.AUROC > a.AUROC ? b : a);
      ch.models.forEach(m => { const tr = document.createElement("tr"); if (m === best) tr.className = "best"; tr.innerHTML = `<td>${m.model}</td><td class="n">${m.AUROC.toFixed(3)}</td>`; tb.appendChild(tr); });
      $("churnNote").textContent = `Trained at ${ch.train_cutoff}, tested at ${ch.test_cutoff} on ${ch.test_customers.toLocaleString()} customers (${ch.churn_rate.toFixed(0)}% did not buy in the next ${H} months).` + (R.palive_uninformative ? " BG/NBD estimates almost no permanent drop-out in this data, so its P(active) cannot rank churn; the churn risk in the download uses LightGBM." : "");
    } else $("churnNote").textContent = "The data is too short for a churn backtest (it needs two prediction periods plus two months of history); churn risk uses the BG/NBD model instead.";
    const tt = $("tTop").querySelector("tbody"); tt.innerHTML = R.top.slice(0, 10).map(t => `<tr><td>${t.customer}</td><td>${t.segment}</td><td class="n">${(t.p_alive * 100).toFixed(0)}%</td><td class="n">${money(t.clv)}</td></tr>`).join("");
    $("res").scrollIntoView({ behavior: "smooth", block: "start" });
  };
  $("dlCsv").onclick = async () => { const t = await E.call("table", {}); E.download("customers_scored.csv", t.csv); };
  $("dlPdf").onclick = () => { const O = R.overview;
    E.pdfReport({ title: "ShopLens customer analytics report", subtitle: `${fname} · ${O.start} to ${O.end}`, accent: [249, 115, 22],
      stats: [[O.customers.toLocaleString(), "Customers"], [money(O.revenue), "Revenue after cleaning"], [O.top20_share.toFixed(0) + "%", "Revenue from top 20%"], [money(R.total_clv), `Predicted revenue, next ${R.horizon_months} months`]],
      canvases: [$("cScatter"), $("cMonth"), $("cCoh"), $("cHold")],
      table: { head: ["Segment", "Customers", "Share", "Revenue share", "Churn risk"], rows: R.segments.map(g => [g.name, g.customers, g.share.toFixed(1) + "%", g.revenue_share.toFixed(1) + "%", g.churn_risk.toFixed(0) + "%"]) },
      notes: [$("summary").textContent], file: "customer-analytics.pdf" }); };
})();
