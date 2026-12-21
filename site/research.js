import { $, docs, onSelect, pct, signed, tabs } from "./ui.js";

const names = {
  walk_forward: "Rolling",
  equal_weight: "Equal weight",
  fixed_5: "Fixed 5d",
  fixed_10: "Fixed 10d",
  fixed_20: "Fixed 20d",
};

function gap(a, b) {
  return signed((a.cumulative_return - b.cumulative_return) * 100);
}

function portfolios(rows) {
  const rolling = rows.find(row => row.portfolio === "walk_forward");
  const equal = rows.find(row => row.portfolio === "equal_weight");
  const fixed = rows.find(row => row.portfolio === "fixed_20");
  // One scale across years. Center the bars on zero even for an all-positive period.
  $("#comparison").innerHTML = `
    <div class="estimate">
      <strong>${pct(rolling.cumulative_return)}</strong>
      <span>Rolling net return<br>${rolling.periods.toLocaleString("en-US")} sessions</span>
    </div>
    <table aria-label="Net portfolio returns, drawdowns and costs">
      <thead><tr><th>Portfolio</th><th>Net return</th><th>Max drawdown</th><th>Cost (bp)</th></tr></thead>
      <tbody>${rows.map(row => {
        const points = row.cumulative_return * 100;
        return `<tr><td>${names[row.portfolio]}
          <svg viewBox="-50 0 100 8" class="bar" aria-hidden="true">
            <rect x="${Math.min(points, 0)}" y="2" height="4" width="${Math.abs(points)}" fill="${row === rolling ? "var(--blue)" : "var(--muted)"}"/>
            <path d="M0 0v8" stroke="var(--soft)" stroke-width=".75"/>
          </svg></td><td>${pct(row.cumulative_return)}</td><td>${pct(row.max_drawdown)}</td>
          <td>${(row.total_transaction_cost * 10000).toFixed(2)}</td></tr>`;
      }).join("")}</tbody>
    </table>
    <p class="finding">Rolling return gaps · <b>${gap(rolling, equal)} pp</b> vs. equal weight · <b>${gap(rolling, fixed)} pp</b> vs. fixed 20d</p>
    <p class="caption">${rolling.start} to ${rolling.end} · SPY returned ${pct(rolling.benchmark_cumulative_return)} before simulated costs. Gaps use unrounded returns.</p>`;
}

function intervals(signals, metric) {
  const rank = metric === "Rank IC";
  const rows = signals.filter(row => row.metric === (rank ? "rank_ic" : "spread"));
  const limit = rank ? .08 : .008;
  const unit = rank ? "" : " bp";
  const format = n => rank ? signed(n, 5) : signed(n * 10000);
  const position = n => n / limit * 100;
  $("#intervals").innerHTML = `
    <p class="explain">${rank
      ? "Rank IC measures how closely momentum ranks track subsequent return ranks."
      : "Spread is the gross return of the six strongest stocks minus the six weakest."}</p>
    <div class="axis"><span>−${rank ? "0.08" : "80 bp"}</span><span>0</span><span>+${rank ? "0.08" : "80 bp"}</span></div>
    ${rows.map(row => `
      <h3>${row.rule === "rolling" ? "Rolling" : "Fixed 20 days"}</h3>
      ${["_prior", ""].map(suffix => {
        const low = row["boot_low" + suffix], high = row["boot_high" + suffix], point = row["observed" + suffix];
        return `<div class="interval">
          <span>${suffix ? "2021–24" : "2025"}</span>
          <svg viewBox="-100 0 200 26" aria-hidden="true">
            <path d="M0 0v26" stroke="var(--edge)"/>
            <path d="M${position(low)} 13 H${position(high)} M${position(low)} 8v10 M${position(high)} 8v10" stroke="currentColor" stroke-width="1.6"/>
            <circle cx="${position(point)}" cy="13" r="4.5" fill="currentColor"/>
          </svg>
          <div>${format(point)}${unit}<small>[${format(low)}, ${format(high)}]</small></div>
        </div>`;
      }).join("")}`).join("")}
    <p class="caption">Dots show five-session estimates. Lines show pointwise 95% block bootstrap intervals. Returns start at the next close.</p>`;
}

export function research(main, { overall, yearly, signals }) {
  const years = [...new Set(yearly.map(row => row.start.slice(0, 4)))];
  const repeated = signals.filter(row => row.observed_prior < 0 && row.observed < 0);
  main.innerHTML = `
    <div class="intro">
      <div><h1>Momentum in the Dow</h1>
        <p>Rolling selection trailed both primary baselines over four years. The 2025 holdout gave little evidence of a stable signal.</p></div>
      <a class="button" href="${docs}/research/README.md">Study inputs ↗</a>
    </div>
    <div class="pair studies">
      <section class="panel">
        <div class="line"><h2>Portfolio comparison</h2><a href="${docs}/research/four-year.md">Rules ↗</a></div>
        ${tabs("Test period", ["Full period", ...years])}
        <div id="comparison" aria-live="polite"></div>
      </section>
      <section class="panel">
        <div class="line"><h2>Signal holdout</h2><a href="${docs}/research/holdout.md">Evidence ↗</a></div>
        ${tabs("Signal statistic", ["Rank IC", "Spread (bp)"])}
        <div id="intervals" aria-live="polite"></div>
        <p class="finding">${repeated.length} of ${signals.length} estimates stayed negative. All four 2025 intervals include zero.</p>
      </section>
    </div>
    <div class="context">
      <section><h2>Execution</h2>
        <p>Each portfolio used historical Dow membership and carried positions and open orders through 167 windows. The first possible fill was at the next close, one session later than in the four-stock demo.</p>
        <a href="${docs}/research/return-gap.md">Turnover budget effects ↗</a></section>
      <section><h2>Statistical checks</h2>
        <p>The earlier sample had ${signals[0].origins_prior} matched decisions and the holdout had ${signals[0].origins}. All four holdout p-values were 1.00 after Holm correction for both the bootstrap and permutation tests.</p>
        <a href="${docs}/research/inference.md">Test design ↗</a></section>
      <section><h2>Data gaps</h2>
        <p>The interaction between company size and lookback selection changed sign between 2018 and 2019. Allowing for 157 vacant seats across trading days and nine missing returns left both signs plausible.</p>
        <a href="${docs}/research/joint-gaps.md">Sensitivity analysis ↗</a></section>
    </div>`;

  onSelect($(".studies .tabs"), year => portfolios(
    years.includes(year) ? yearly.filter(row => row.start.startsWith(year)) : overall,
  ));
  onSelect($(".studies section + section .tabs"), metric => intervals(signals, metric));
  portfolios(overall);
  intervals(signals, "Rank IC");
}
