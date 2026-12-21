import { $, arrow, bp, change, day, docs, download, metric, save, signed, weight } from "./ui.js";

const example = "2026-03-04";
const names = new Intl.ListFormat("en-US");
// Tiny residuals in the cash account should not display as negative zero.
const amount = value => signed(value, 8).replace(/^\+/, "");

function funding(row, positions) {
  const buys = positions.filter(p => p.trade_weight > 0).map(p => p.symbol);
  const sales = positions.filter(p => p.trade_weight < 0).map(p => p.symbol);
  if (!buys.length && !sales.length) {
    return row.closing_inventory ? "No fills. Market returns changed the weights of existing holdings."
      : "No fills. The portfolio stayed entirely in cash.";
  }
  const source = sales.length ? `Selling ${names.format(sales)}` : "Opening cash";
  return `${source} funded purchases of ${names.format(buys)} at the ${day(row.price_date)} close.`;
}

function position(p, nav) {
  const fill = p.trade_weight;
  const side = fill > 0 ? "Buy" : "Sell";
  const stock = fill
    ? `<a href="#trades/${p.symbol}-${p.date}">${p.symbol} · ${side}<small>${day(p.decision_date)} decision</small></a>`
    : `${p.symbol}<small>${p.starting_weight ? "Hold" : "Flat"}</small>`;
  return `<tr>
    <td>${stock}</td>
    <td data-field="Start">${weight(p.starting_weight)}</td>
    <td data-field="Fill (pp)">${change(fill)}</td>
    <td data-field="After fill">${weight(p.ending_weight)}</td>
    <td data-field="Close">${weight(p.post_return_weight)}</td>
    <td data-field="Cash flow">${signed(-fill * nav, 8)}</td>
    <td data-field="Cost (bp)">${bp(p.transaction_cost_contribution)}</td>
  </tr>`;
}

function fees(row) {
  const total = row.transaction_cost;
  const commission = total ? 100 * row.commission_cost / total : 0;
  return `<section class="panel" id="fees">
    <div class="line"><h2>Fees</h2><span>${(row.turnover * 100).toFixed(6)}% turnover</span></div>
    <strong>${bp(total)} <small>bp</small></strong>
    <svg aria-hidden="true" width="100%" height="6">
      <rect width="100%" height="6" fill="var(--rule)"/>
      <rect width="${commission}%" height="6" fill="var(--blue)"/>
      <rect x="${commission}%" width="${total ? 100 * row.slippage_cost / total : 0}%" height="6" fill="var(--spy)"/>
    </svg>
    <dl class="facts">
      ${metric("Commission", bp(row.commission_cost) + " bp")}
      ${metric("Slippage", bp(row.slippage_cost) + " bp")}
      ${metric("Market impact", bp(row.market_impact_cost) + " bp")}
      ${metric("Borrow", bp(row.borrow_cost) + " bp")}
    </dl>
    <dl class="facts">
      ${metric("Gross return", signed(row.gross_return * 100, 6) + "%")}
      ${metric("Net return", signed(row.net_return * 100, 6) + "%")}
    </dl>
    <p>Each trade costs 1 bp in commission and 2 bp in slippage. Fees reduce the return compounded in net NAV. Gross cash stays available for trades.</p>
  </section>`;
}

function session(row, positions) {
  const count = positions.filter(p => p.trade_weight).length;
  return `<section class="panel" id="funding">
    <div class="line"><h2>Cash flow <small>Gross NAV units</small></h2>
      <a href="#backtest/${row.fold_index}">Window ${row.fold_index} ${arrow}</a></div>
    <p>${funding(row, positions)}</p>
    <dl class="cash-flow">
      ${metric("Opening cash", amount(row.opening_cash))}
      ${metric("Sales", amount(row.sales))}
      ${metric("Purchases", amount(row.purchases))}
      ${metric("Settlement", amount(row.settlement_cash))}
      ${metric("Closing cash", amount(row.closing_cash))}
    </dl>
  </section>
  <div class="report-grid">
    <section class="panel" id="holdings">
      <div class="line"><h2>Positions and fills</h2><span>${count} fills</span></div>
      <p>Opening gross NAV ${amount(row.opening_nav)} · Buys use cash. Sales bring cash in.</p>
      <table aria-label="Position weights, cash flows and fees">
        <thead><tr><th>Stock</th><th>Start</th><th>Fill (pp)</th><th>After fill</th><th>Close</th><th>Cash flow</th><th>Cost (bp)</th></tr></thead>
        <tbody>${positions.map(p => position(p, row.opening_nav)).join("")}</tbody>
      </table>
      <p class="caption">Fills change weights in percentage points (pp). The closing weights include price changes.</p>
      <dl class="balances">
        ${metric("Closing inventory", amount(row.closing_inventory))}
        ${metric("Gross NAV", amount(row.gross_nav))}
        ${metric("Net NAV", amount(row.net_nav))}
      </dl>
    </section>
    ${fees(row)}
  </div>`;
}

export function ledger(main, { daily, positions }, selection = example) {
  const index = daily.findIndex(row => row.date === selection);
  if (index < 0) {
    main.innerHTML = `<h1>Daily ledger</h1><p>No test session for this date.
      <a href="#ledger">Open the March 4 example</a></p>`;
    return;
  }
  main.innerHTML = `
    <div class="intro">
      <div><h1>Daily ledger</h1><p id="interval" aria-live="polite"></p></div>
      <div class="controls" id="sessions">
        <div role="group" aria-label="Test session">
          <button aria-label="Previous session">${arrow}</button>
          <select aria-label="Return date">
            ${daily.map(d => `<option value="${d.date}">${day(d.date)}, ${d.date.slice(0, 4)}</option>`).join("")}
          </select>
          <button aria-label="Next session">${arrow}</button>
        </div>
        <button class="button" id="journal-csv" aria-label="Download ledger CSV">${save} <span>Ledger CSV</span></button>
      </div>
    </div>
    <div id="journal"></div>
    <p class="note">The independent ledger starts at 1. Closing cash plus inventory gives gross NAV.
      Totals use unrounded fills. <a href="${docs}/reference-ledger.md">Reproduce the ledger ↗</a></p>`;
  const picker = $("#sessions select");
  const [previous, next] = document.querySelectorAll("#sessions [role=group] button");
  function show(i) {
    const row = daily[i];
    picker.selectedIndex = i;
    previous.disabled = i === 0;
    next.disabled = i === daily.length - 1;
    $("#interval").textContent = `${day(row.price_date)} close to ${day(row.date)} close · Session ${i + 1} of ${daily.length}`;
    $("#journal").innerHTML = session(row, positions.filter(p => p.date === row.date));
  }
  function select(i) {
    // Keep focus on the controls and one browser history entry for the whole visit.
    history.replaceState(null, "", `#ledger/${daily[i].date}`);
    show(i);
  }
  previous.onclick = () => select(picker.selectedIndex - 1);
  next.onclick = () => select(picker.selectedIndex + 1);
  picker.onchange = () => select(picker.selectedIndex);
  $("#journal-csv").onclick = () => download(daily, "ledger");
  show(index);
}
