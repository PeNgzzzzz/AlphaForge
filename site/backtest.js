import { performanceChart } from "./chart.js";
import { $, arrow, bp, change, day, docs, download, metric, pct, period, save, sum, tabs } from "./ui.js";

function windowDetail(window, { scores, trades, daily }) {
  const id = window.fold_index;
  const candidates = scores.filter(row => row.fold_index === id);
  const fills = trades.filter(row => row.fold_index === id);
  const opening = daily.find(row => row.fold_index === id);
  $("#detail").innerHTML = `
    <div class="line"><h2>Window ${id}</h2><span>${day(window.test_start)} – ${day(window.test_end)}</span></div>
    <h3>Training returns</h3>
    <p>${day(window.train_start)}${window.train_start.slice(0, 4) === window.train_end.slice(0, 4)
      ? "" : ", " + window.train_start.slice(0, 4)} – ${day(window.train_end)} · 40 sessions</p>
    <ul class="candidates">${candidates.map(row => {
      const won = row.parameter_value === window.selected_parameter_value;
      return `<li class="${won ? "winner" : ""}">${row.parameter_value} days
        ${won ? "<span>Selected</span>" : ""}<b>${pct(row.train_selection_score)}</b></li>`;
    }).join("")}</ul>
    <h3>Out of sample</h3>
    <dl class="facts">
      ${metric("Net return", pct(window.test_cumulative_return))}
      ${metric("SPY return", pct(window.test_benchmark_cumulative_return))}
      ${metric("First-day turnover", (opening.turnover * 100).toFixed(2) + "%")}
      ${metric("Total turnover", (window.test_total_turnover * 100).toFixed(2) + "%")}
      ${metric("Trading cost", bp(window.test_transaction_cost) + " bp")}
    </dl>
    <a class="action" href="#trades/${id}">${fills.length ? `Inspect ${fills.length} trades` : "Check empty ledger"} ${arrow}</a>`;
}

export function backtest(main, data, selection) {
  const { windows, daily, trades } = data;
  const last = daily.at(-1);
  const plan = trades.filter(t => t.symbol === "AAPL" && t.decision_date === "2026-02-27");
  const switches = windows.filter((w, i) => i && w.selected_parameter_value !== windows[i - 1].selected_parameter_value);
  const initial = windows.find(w => w.fold_index === Number(selection))?.fold_index ?? plan.at(-1).fold_index;

  main.innerHTML = `
    <div class="intro">
      <div><h1>Walk-forward backtest</h1>
        <p>US equity momentum · ${daily.length} test sessions <span class="period">${period(daily[0].date, last.date)}</span></p></div>
      <div class="controls">
        <button class="button" id="daily">${save} Daily CSV</button>
        <a class="button primary" href="#trades">Trace AAPL ${arrow}</a>
      </div>
    </div>
    <div class="report-grid">
      <section class="panel" id="performance">
        <dl class="metrics">
          ${metric("Net return", pct(last.net_nav - 1))}
          ${metric("SPY return", pct(last.benchmark_nav - 1))}
          ${metric("Relative return", pct(last.net_nav / last.benchmark_nav - 1))}
          ${metric("Trading cost", `${(sum(daily, "trading_cost") * 10000).toFixed(2)} <small>bp</small>`)}
        </dl>
        <div class="line chart-head">
          <div id="legend"><span>Net strategy</span><span>SPY</span></div>
          ${tabs("Performance measure", ["Return", "NAV", "Costs"])}
        </div>
        <div id="plot" tabindex="0" role="slider" aria-label="Inspect a trading session" aria-valuemin="0"
          aria-valuemax="${daily.length}" aria-describedby="scale">
          <svg id="series" aria-hidden="true"></svg>
          <div id="tooltip" hidden></div>
        </div>
        <div id="windows" role="group" aria-label="Select a test window">
          ${windows.map(w => `<button value="${w.fold_index}"
            aria-label="W${w.fold_index}, ${w.selected_parameter_value}-day lookback">W${w.fold_index}</button>`).join("")}
        </div>
        <div class="line caption">
          <span id="scale">Dashed lines mark new lookbacks. Select a date to inspect its cash flows.</span>
          <a id="session-link"><span></span> ${arrow}</a>
        </div>
      </section>
      <section class="panel" id="detail" aria-live="polite"></section>
    </div>
    <div class="pair">
      <section class="panel">
        <div class="line"><h2>Lookback changes</h2><a href="${docs}/aapl.md#parameter-stability-across-test-windows">Method ↗</a></div>
        <p>The monthly turnover budget was empty at each switch.</p>
        <table><thead><tr><th>Test start</th><th>Days</th><th>Budget left</th><th>Day 1 turnover</th></tr></thead>
          <tbody>${switches.map(w => {
            const first = daily.find(row => row.date === w.test_start);
            return `<tr><td><a href="#backtest/${w.fold_index}">${day(w.test_start)}</a></td>
              <td>${windows[w.fold_index - 2].selected_parameter_value} → ${w.selected_parameter_value}</td>
              <td>${(first.turnover_budget_remaining_before * 100).toFixed(2)}%</td>
              <td>${(first.turnover * 100).toFixed(2)}%</td></tr>`;
          }).join("")}
          </tbody></table>
      </section>
      <section class="panel">
        <div class="line"><h2>AAPL across windows</h2><a href="#trades">Trace trades ${arrow}</a></div>
        <p>Window 3 set the target. Window 4 paid for the last buy.</p>
        <table><thead><tr><th>Return date</th><th>Window</th><th>Buy (pp)</th><th>Cost (bp)</th></tr></thead>
          <tbody>${plan.map(t => `<tr><td><a href="#trades/${t.symbol}-${t.date}">${day(t.date)}</a></td>
            <td>${t.fold_index}</td><td>${change(t.trade_weight)}</td><td>${bp(t.trading_cost)}</td></tr>`).join("")}
          </tbody></table>
      </section>
    </div>
    <p class="note">AAPL, MSFT, NVDA and XOM · Same-close fills are possible. Net returns include trading costs.
      Relative return divides net NAV by SPY NAV and subtracts one. <a href="${docs}/aapl.md">Check the math ↗</a></p>`;

  $("#daily").onclick = () => download(daily, "daily");
  return performanceChart(data, initial, window => windowDetail(window, data));
}
