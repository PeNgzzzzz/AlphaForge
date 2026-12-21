import { $, arrow, bp, change, crossed, day, docs, download, metric, save, sum, weight } from "./ui.js";

const tradeId = row => `${row.symbol}-${row.date}`;

function trace({ windows, daily, trades }, chosen, filterWindow) {
  const view = $("#trace");
  if (!chosen) {
    view.innerHTML = `<p class="panel empty">No trades in this selection. <button id="clear">Show all trades</button>
      ${filterWindow ? ` · <a href="#ledger/${filterWindow.test_start}">Open the first day of window ${filterWindow.fold_index}</a>` : ""}</p>`;
    return;
  }
  const plan = trades.filter(t => t.symbol === chosen.symbol && t.decision_date === chosen.decision_date);
  const interval = daily.findIndex(row => row.date === chosen.date);
  const start = interval ? daily[interval - 1].date : windows[0].train_end;
  const onDay = trades.filter(t => t.date === chosen.date);
  const fold = windows.find(w => w.fold_index === chosen.fold_index);
  const direction = chosen.trade_weight > 0 ? "buy" : "sale";

  view.innerHTML = `
    <section class="panel">
      <div class="line"><h2>${chosen.symbol} rebalance</h2><a href="#backtest/${chosen.decision_fold_index}">Window ${chosen.decision_fold_index} ${arrow}</a></div>
      <p>${day(chosen.decision_date)} decision · Target weight ${weight(chosen.decision_target_weight)}</p>
      <table aria-label="Trades from this decision">
        <thead><tr><th>Return date</th><th>Window</th><th>Start</th><th>Trade (pp)</th><th>Cost (bp)</th></tr></thead>
        <tbody>${plan.map(t => `<tr class="${t === chosen ? "selected" : ""}">
          <td><a href="#trades/${tradeId(t)}" ${t === chosen ? 'aria-current="true"' : ""}>${day(t.date)}</a></td>
          <td>${t.fold_index}</td><td>${weight(t.starting_weight)}</td>
          <td>${change(t.trade_weight)}</td><td>${bp(t.trading_cost)}</td></tr>`).join("")}</tbody>
      </table>
      <p class="caption">The starting weight drifts with market returns. Trade sizes are changes in portfolio weight, in percentage points.</p>
    </section>
    <section class="panel">
      <div class="line"><h2>${day(chosen.date)} fee breakdown</h2><a href="#backtest/${fold.fold_index}">Window ${fold.fold_index} ${arrow}</a></div>
      <p>${day(start)} close to ${day(chosen.date)} close · ${crossed(chosen) ? "Carried from window " + chosen.decision_fold_index : "Same window"}</p>
      <dl class="facts">
        ${metric(`${chosen.symbol} ${direction}`, bp(chosen.trading_cost) + " bp")}
        ${metric(`${day(chosen.date)} · ${onDay.map(t => t.symbol).join(", ")}`, bp(daily[interval].trading_cost) + " bp")}
        ${metric(`Window ${fold.fold_index} · all trades`, bp(fold.test_transaction_cost) + " bp")}
      </dl>
      <p class="formula">${Math.abs(chosen.trade_weight).toFixed(6)} × (1 bp commission + 2 bp slippage) ≈ <b>${bp(chosen.trading_cost)} bp</b></p>
      <p class="caption">Totals include all symbols. <a href="#ledger/${chosen.date}">Open the ${day(chosen.date)} daily ledger</a></p>
    </section>`;
}

// Filters apply to the trade list, never to the underlying decision or cost totals.
export function trades(main, data, selection) {
  const { windows, trades } = data;
  const symbols = [...new Set(trades.map(t => t.symbol))].sort();
  const requested = trades.find(t => tradeId(t) === selection);
  const fold = windows.find(w => w.fold_index === Number(selection));
  const pageSize = 8;
  let page, filtered;
  main.innerHTML = `
    <div class="intro">
      <div><h1>Trade explorer</h1>
        <p>${trades.filter(crossed).length} of ${trades.length} trades came from an earlier window. The return window pays the fee.</p></div>
      <a href="${docs}/aapl.md#tracing-a-trade-across-folds" class="button">Accounting guide ↗</a>
    </div>
    <div class="pair" id="trace" aria-live="polite"></div>
    <section class="panel" id="trade-log">
      <div class="line"><h2>Trade ledger</h2><button id="export" class="button">${save} Filtered CSV</button></div>
      <div class="filters">
        <select aria-label="Symbol" id="symbol"><option value="">All symbols</option>
          ${symbols.map(name => `<option>${name}</option>`).join("")}</select>
        <select aria-label="Return window" id="fold"><option value="">All windows</option>
          ${windows.map(w => `<option value="${w.fold_index}">Window ${w.fold_index}</option>`).join("")}</select>
        <label><input type="checkbox" id="cross">Cross-window only</label>
        <output id="count" aria-live="polite"></output>
      </div>
      <table id="entries" aria-label="Matching trades">
        <thead><tr><th>Symbol</th><th>Decision date</th><th>Return date</th><th>Windows</th>
          <th>Trade (pp)</th><th>Cost (bp)</th></tr></thead>
        <tbody></tbody>
      </table>
      <div class="line" id="pages">
        <button class="button" id="prev">Previous</button>
        <span></span><button class="button" id="next">Next</button>
      </div>
    </section>
    <p class="note">Dates mark the end of each return interval in 2026. The windows run from decision to return.
      Costs use unrounded trades. One basis point (bp) is 0.01% of portfolio value.</p>`;

  const symbol = $("#symbol"), windowFilter = $("#fold"), cross = $("#cross");
  if (fold) windowFilter.value = fold.fold_index;
  cross.checked = !fold && !requested;

  function showPage(selected) {
    const offset = page * pageSize;
    const rows = filtered.slice(offset, offset + pageSize);
    const active = selected ?? rows[0];
    trace(data, active, windows.find(w => w.fold_index === Number(windowFilter.value)));
    $("#entries").hidden = !rows.length;
    $("#export").disabled = !rows.length;
    if (!rows.length) $("#clear").onclick = () => {
      symbol.value = windowFilter.value = "";
      cross.checked = false;
      filter();
    };
    $("#entries tbody").innerHTML = rows.map(t => `
      <tr class="${t === active ? "selected" : ""}">
        <td><button aria-label="Inspect ${t.symbol} on ${t.date}" aria-pressed="${t === active}">${t.symbol}</button></td>
        <td data-field="Decision">${day(t.decision_date)}</td><td data-field="Return">${day(t.date)}</td>
        <td data-field="Windows">${t.decision_fold_index} → ${t.fold_index}</td>
        <td>${change(t.trade_weight)}<span> pp</span></td><td>${bp(t.trading_cost)}<span> bp</span></td>
      </tr>`).join("");
    document.querySelectorAll("#entries tbody tr").forEach((tr, i) => {
      tr.onclick = () => {
        trace(data, rows[i]);
        for (const other of tr.parentElement.rows) {
          other.classList.toggle("selected", other === tr);
          other.querySelector("button").setAttribute("aria-pressed", other === tr);
        }
        if ($("#trace").getBoundingClientRect().top < 0) $("#trace").scrollIntoView();
      };
    });
    $("#pages").hidden = filtered.length <= pageSize;
    $("#pages span").textContent = `${offset + 1}–${offset + rows.length} of ${filtered.length}`;
    $("#prev").disabled = !page;
    $("#next").disabled = offset + rows.length >= filtered.length;
  }

  function filter(selected) {
    filtered = trades.filter(t => (!symbol.value || symbol.value === t.symbol)
      && (!windowFilter.value || Number(windowFilter.value) === t.fold_index) && (!cross.checked || crossed(t)));
    $("#count").textContent = `${filtered.length} of ${trades.length} trades · ${bp(sum(filtered, "trading_cost"))} bp`;
    page = selected ? Math.floor(filtered.indexOf(selected) / pageSize) : 0;
    showPage(selected);
  }

  for (const field of [symbol, windowFilter, cross]) field.onchange = () => filter();
  $("#export").onclick = () => download(filtered, "trades");
  $("#prev").onclick = () => { page--; showPage(); };
  $("#next").onclick = () => { page++; showPage(); };
  filter(requested);
}
