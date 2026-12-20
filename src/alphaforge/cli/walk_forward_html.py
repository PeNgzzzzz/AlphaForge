"""HTML section for a walk-forward run inside the offline research report."""

from __future__ import annotations

from html import escape
from typing import Any

import pandas as pd

from alphaforge.analytics.attribution import summarize_oos_attribution
from alphaforge.analytics.parameter_stability import ParameterStability
from alphaforge.analytics.performance import TRADING_DAYS_PER_YEAR, format_active_risk


WALK_FORWARD_STYLES = """
    .oos { margin-bottom: 28px; padding: clamp(16px, 3vw, 30px); font-variant-numeric: tabular-nums; }
    .oos p { color: #486581; font-size: 0.94rem; overflow-wrap: anywhere; }
    .oos h3 { margin-top: 22px; }
    .oos dl { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
              margin: 20px 0 24px; padding: 16px; gap: 16px; background: #F0F6F8; border-radius: 10px; }
    .oos dt { color: #486581; font-size: 0.84rem; }
    .oos dd { margin: 5px 0 0; font-size: 1.35rem; font-weight: 650; color: #0B4F6C; overflow-wrap: anywhere; }
    @media (min-width: 1000px) {
      .oos dl { grid-template-columns: repeat(5, minmax(0, 1fr)); }
    }
    @media (min-width: 800px) {
      .oos dl.benchmark { grid-template-columns: repeat(4, minmax(0, 1fr)); }
    }
    .oos dl.benchmark { margin-bottom: 12px; }
    .oos .risk-note { margin: 0 0 22px; font-size: 0.88rem; }
    .oos img { display: block; width: 100%; height: auto; margin-bottom: 14px; }
    .oos .scroll { overflow-x: auto; }
    .oos table { width: 100%; border-collapse: collapse; white-space: nowrap; font-size: 0.92rem; }
    .oos th, .oos td { text-align: right; padding: 10px 12px; border-bottom: 1px solid #D9E2EC; }
    .oos th { background: #F0F6F8; color: #334E68; }
    .oos th:first-child, .oos td:first-child { text-align: left; }
    .oos .change { font-weight: 650; color: #7543A6; }
    .oos .fold-scroll { max-height: min(30rem, 65vh); margin-top: 12px; }
    .oos .folds { border-collapse: separate; border-spacing: 0; }
    .oos .folds th, .oos .folds td { padding: 10px 9px; }
    .oos .folds thead th { position: sticky; top: 0; z-index: 1; }
    .oos .folds th:first-child { position: sticky; left: 0; }
    .oos .folds thead th:first-child { z-index: 2; }
    .oos .folds tbody th { background: white; }
    .oos .folds tbody tr:hover > * { background: #F0F6F8; }
    .oos #cross-fold-trades { scroll-margin-top: 1rem; }
    .oos .trace-scroll { max-height: 42rem; }
    .oos .trades tbody tr.carried > * { background: #E8F2F5; }
    .oos .trades .carried .fold-pair { color: #0B4F6C; font-weight: 700; }
    .oos .trades th[scope="row"] { max-width: 9rem; white-space: normal; overflow-wrap: anywhere; }
    .oos .sensitivity tbody tr:first-child > * { background: #E8F2F5; font-weight: 650; }
    .oos .sensitivity td:first-of-type { font-weight: 650; }
    .oos .sensitivity th[scope="row"] { min-width: 6rem; max-width: 10rem;
                                        white-space: normal; overflow-wrap: anywhere; }
    .oos .folds .change::before { content: "◆"; font-size: 0.75rem; margin-right: 6px; }
    .oos .folds tfoot > tr > * { background: #E8F2F5; font-weight: 650; }
    .oos .matrix td.gain { background: #ECF7F2; }
    .oos .matrix td.loss { background: #FDF1EE; }
    .oos .matrix td.picked { box-shadow: inset 0 0 0 2px #7543A6; font-weight: 650; }
    .oos .matrix .mark { color: #7543A6; font-weight: 700; }
    .oos .matrix th, .oos .matrix td { text-align: center; }
    .oos .matrix th:first-child { text-align: left; }
    .oos .matrix tfoot td { color: #0B4F6C; }
    .oos .stability th[scope="row"] { color: #0B4F6C; }
    .oos .attribution { scroll-margin-top: 4rem; }
    .oos .attribution td:first-of-type { font-weight: 650; }
    .oos .bar { display: inline-block; vertical-align: middle; position: relative;
                width: 128px; height: 12px; }
    .oos .bar::before { content: ""; position: absolute; left: 50%; top: -2px;
                        height: 16px; border-left: 1px solid #829AB1; }
    .oos .bar span { display: block; position: absolute; top: 2px; height: 8px;
                     background: currentColor; border-radius: 2px; }
    .oos .bar-value { display: inline-block; min-width: 5.5rem; }
    .oos details { border-bottom: 1px solid #D9E2EC; }
    .oos details[open] { padding-bottom: 14px; }
    .oos summary { position: relative; cursor: pointer; padding: 12px 6rem 12px 0;
                   font-size: 0.94rem; color: #334E68; }
    .oos summary:hover { color: #0B4F6C; background: #F0F6F8; }
    .oos summary strong { display: inline-block; min-width: 5rem; }
    .oos summary span { display: inline-block; }
    .oos summary b { position: absolute; right: 8px; top: 12px; }
    .oos .gain { color: #08705B; }
    .oos .loss { color: #A03736; }
    .oos nav { display: flex; flex-wrap: wrap; gap: 8px 20px; margin-top: 18px; }
    .oos a { color: #0B4F6C; text-underline-offset: 3px; }
    .oos .note { margin-top: 10px; }
    .oos .hint { display: none; margin: 8px 0 12px; font-size: 0.85rem; }
    @media (max-width: 1100px) {
      .oos dl.benchmark ~ .fold-hint { display: block; }
      .oos .stability-hint { display: block; }
    }
    @media (max-width: 880px) {
      .oos .cost-hint { display: block; }
      .oos .trades, .oos .trades tbody { display: block; }
      .oos .trades thead { position: absolute; width: 1px; height: 1px; overflow: hidden;
                           clip-path: inset(50%); }
      .oos .trades tbody tr { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
                              border-bottom: 1px solid #BCCCDC; }
      .oos .trades tbody tr > * { position: static; padding: 6px 4px; text-align: left;
                                  font-size: clamp(0.75rem, 3.5vw, 0.92rem); border: 0; }
      .oos .trades [data-label]::before { content: attr(data-label); display: block;
          color: #486581; font-size: 0.86em; font-weight: 500; margin-bottom: 3px; }
    }
    @media (max-width: 740px) {
      .oos .fold-hint { display: block; }
      .oos .bar, .oos .bar-note { display: none; }
      .oos .sensitivity th[scope="row"] { max-width: 7rem; }
      .oos summary { font-size: 0.84rem; padding-right: 4.25rem; }
      .oos summary strong { min-width: 0; margin-right: 6px; }
      .oos summary b { right: 0; }
    }
    @media (max-width: 365px) {
      .oos summary span { display: block; margin: 4px 0 0 12px; }
    }
    @media (max-width: 600px) {
      .oos dl { grid-template-columns: 1fr 1fr; padding: 12px; }
      .oos dd { font-size: 1.08rem; }
      .oos img { min-width: 720px; }
      .oos .hint { display: block; }
    }
"""


def render_walk_forward_section(
    summary: dict[str, Any],
    *,
    chart: dict[str, Any],
    standalone: bool,
    folds: pd.DataFrame | None = None,
    attribution: pd.DataFrame | None = None,
    cost_sensitivity: pd.DataFrame | None = None,
    stability: ParameterStability | None = None,
    cross_fold_trades: pd.DataFrame | None = None,
) -> str:
    """Keep the attached run's source, test dates and units separate from full-sample metrics."""
    parameter = escape(str(summary["parameter"]))
    metric = escape(summary["selection_metric"].replace("_", " "))
    sources = [] if standalone else [f'Source configuration · {escape(str(summary["config"]))}']
    if summary.get("run_id"):
        sources.append(f'Run · {escape(str(summary["run_id"]))}')
    source_html = f'<p>{" · ".join(sources)}</p>' if sources else ""
    chart_path = "charts/" + escape(chart["filename"])
    returns = [("Net return", f'{summary["cumulative_return"]:.2%}')]
    nav = [("Ending net NAV", f'{summary["ending_net_nav"]:,.4f}')]
    risk = []
    benchmark_label = ""
    benchmark_note = ""
    risk_note = ""
    if "benchmark_name" in summary:
        benchmark_label = f' · Benchmark <strong>{escape(summary["benchmark_name"])}</strong>'
        returns.extend([
            ("Benchmark return", f'{summary["benchmark_cumulative_return"]:.2%}'),
            ("Cumulative excess", f'{summary["excess_cumulative_return"]:.2%}'),
            ("Max relative drawdown", f'{summary["max_relative_drawdown"]:.2%}'),
        ])
        nav.append(("Ending benchmark NAV", f'{summary["ending_benchmark_nav"]:,.4f}'))
        risk = [
            (label, format_active_risk(key, summary[key]))
            for key, label in (
                ("tracking_error", "Tracking error (ann.)"),
                ("information_ratio", "Information ratio (ann.)"),
                ("active_observations", "Paired days"),
            )
        ]
        risk_note = _active_risk_note(summary)
        benchmark_note = """
      <p class="note">Both NAVs start at the same value before the first test return.
         Cumulative excess is strategy net NAV divided by benchmark NAV, minus one.
         Relative drawdown tracks the decline from the highest ratio reached since inception,
         including the starting ratio of 1.</p>"""
    elif summary.get("benchmark_unavailable"):
        benchmark_note = """
      <p class="note">This saved run has no out-of-sample benchmark series.
         Re-run walk-forward-signal to include the configured benchmark.</p>"""
    metrics = [
        *returns, *nav,
        ("Total turnover", f'{summary["total_turnover"]:,.2%}'),
        ("Total cost", f'{summary["total_transaction_cost"] * 10_000:,.2f} bp'),
        *risk,
        ("Parameter switches", str(summary["switch_count"])),
    ]
    metrics_html = "".join(
        f"<div><dt>{label}</dt><dd>{escape(value)}</dd></div>" for label, value in metrics
    )
    links = [
        ("results.csv" if standalone else "walk_forward_folds.csv", "Folds"),
        ("oos_daily.csv", "Daily ledger"),
    ]
    if standalone:
        links.extend([("oos_positions.csv", "Positions"), ("oos_trades.csv", "Trades")])
    if attribution is not None:
        links.append(("oos_attribution.csv", "Attribution"))
    if cost_sensitivity is not None:
        links.append(("oos_cost_sensitivity.csv", "Cost sensitivity"))
    if stability is not None:
        links.extend([
            ("candidate_folds.csv", "Candidate folds"),
            ("parameter_stability.csv", "Parameter stability"),
        ])
    links_html = "".join(f'<a href="{path}">{label} CSV</a>' for path, label in links)
    trace_link = (
        ' · <a href="#cross-fold-trades">Trace cross-fold trades</a>'
        if cross_fold_trades is not None else ""
    )
    scroll_target = "chart and switch table" if summary["switch_count"] else "chart"
    return f"""
    <section class="card oos" id="walk-forward">
      <h2>Walk-Forward Out-of-Sample</h2>
      <p>{escape(summary["first_date"])} to {escape(summary["last_date"])} ·
         {summary["periods"]} trading days · {summary["fold_count"]} folds ·
         {summary["train_periods"]} train / {summary["test_periods"]} test ·
         {parameter} selected by {metric}{benchmark_label}{trace_link}</p>
      {source_html}
      <dl{' class="benchmark"' if risk else ''}>{metrics_html}</dl>
      {risk_note}
      <p class="hint">Scroll horizontally to see the full {scroll_target}.</p>
      <div class="scroll"><a href="{chart_path}">
        <img src="{chart_path}" alt="{escape(chart["description"])}">
      </a></div>
      <p>Net NAV starts from {summary["initial_nav"]:,.4f} before the first return and includes
         all costs. Turnover sums absolute executed weight changes.
         Daily costs sum to {summary["total_trading_cost"] * 10_000:,.2f} bp for trading
         and {summary["total_borrow_cost"] * 10_000:,.2f} bp for borrowing.</p>
      {benchmark_note}
      {_fold_table(folds, summary, attribution is not None) if folds is not None else ""}
      <h3>Parameter switches</h3>
      {_switch_table(summary, parameter)}
      {_trade_trace(cross_fold_trades) if cross_fold_trades is not None else ""}
      {_stability_section(stability, folds, parameter) if folds is not None else ""}
      {_cost_sensitivity_section(cost_sensitivity) if folds is not None else ""}
      {_attribution_section(attribution, folds) if folds is not None else ""}
      <nav aria-label="Walk-forward data">{links_html}</nav>
    </section>"""


def _trade_trace(trades: pd.DataFrame) -> str:
    """Show the original decision alongside each realized weight change and fee."""
    rows = []
    crossed = 0
    for trade in trades.itertuples(index=False):
        carried = trade.decision_fold_index != trade.fold_index
        crossed += int(carried)
        style = ' class="carried"' if carried else ""
        change = float(trade.trade_weight) * 100
        cost = float(trade.trading_cost) * 10_000
        weight_text = f"{change:+.4f}" if abs(change) >= 0.0001 else f"{change:+.2g}"
        cost_text = "&lt;0.0001" if 0 < cost < 0.0001 else f"{cost:.4f}"
        rows.append(f"""<tr{style}><th scope="row" data-label="Symbol">{escape(str(trade.symbol))}</th>
          <td data-label="Decision close">{trade.decision_date.date()}</td>
          <td data-label="Return date">{trade.date.date()}</td>
          <td class="fold-pair" data-label="Folds">{int(trade.decision_fold_index)} → {int(trade.fold_index)}</td>
          <td data-label="Change (pp)">{weight_text}</td>
          <td data-label="Cost (bp)">{cost_text}</td></tr>""")
    return f"""
      <h3 id="cross-fold-trades">Cross-fold trades</h3>
      <p><strong>{crossed} {"trade" if crossed == 1 else "trades"} crossed into a later fold.</strong>
         Highlighted rows show these trades alongside earlier ones from the same decisions.
         Arrows point from decision fold to return fold. Weight changes use percentage points.
         Trading costs use basis points and exclude borrow fees.</p>
      <div class="scroll fold-scroll trace-scroll" tabindex="0" role="region"
           aria-labelledby="cross-fold-trades">
        <table class="folds trades" aria-label="Cross-fold trades">
          <thead><tr><th scope="col">Symbol</th><th scope="col">Decision close</th>
            <th scope="col">Return date</th><th scope="col">Decision → return fold</th>
            <th scope="col">Weight change (pp)</th><th scope="col">Trading cost (bp)</th></tr></thead>
          <tbody>{"".join(rows)}</tbody>
        </table>
      </div>"""


def _active_risk_note(summary: dict[str, Any]) -> str:
    if summary["active_observations"] < 2:
        note = "Tracking error and information ratio require at least two paired daily returns."
    elif summary["tracking_error"] == 0:
        note = (
            "Daily excess returns were constant. With zero tracking error "
            "the information ratio is undefined."
        )
    else:
        note = (
            "Tracking error and information ratio use daily net returns minus benchmark returns "
            f"and a {TRADING_DAYS_PER_YEAR}-day trading year. "
            "Short samples can produce extreme ratios."
        )
    return f'<p class="risk-note">{note}</p>'


def _fold_table(folds: pd.DataFrame, summary: dict[str, Any], link_symbols: bool) -> str:
    """Show all reconciled test windows, including repeats and dates without trades."""
    benchmark = "benchmark_name" in summary
    headers = ["Fold", "Test dates", summary["parameter"], "Days", "Net return"]
    if benchmark:
        headers.extend(["Benchmark", "Excess"])
    headers.extend(["Turnover", "Cost (bp)"])
    if benchmark:
        headers.extend(["TE (ann.)", "IR (ann.)"])
    headings = "".join(f'<th scope="col">{escape(label)}</th>' for label in headers)
    switches = {event["fold_index"] for event in summary["parameter_switches"]}
    rows = []
    for fold in folds.itertuples(index=False):
        index = int(fold.fold_index)
        dates = _date_range(fold.test_start, fold.test_end)
        label = f'<a href="#attribution-fold-{index}">{index}</a>' if link_symbols else str(index)
        change = ' class="change" title="Parameter changed"' if index in switches else ""
        cells = [
            f'<th scope="row">{label}</th>',
            f"<td>{escape(dates)}</td>",
            f"<td{change}>{int(fold.selected_parameter_value)}</td>",
            f'<td>{summary["test_periods"]}</td>',
            _return_cell(fold.test_cumulative_return),
        ]
        if benchmark:
            cells.append(_return_cell(fold.test_benchmark_cumulative_return))
            cells.append(_return_cell(fold.test_excess_cumulative_return))
        cells.append(f"<td>{_format_amount(fold.test_total_turnover * 100)}%</td>")
        cells.append(f"<td>{_format_amount(fold.test_transaction_cost * 10_000)}</td>")
        if benchmark:
            for key in ("tracking_error", "information_ratio"):
                value = format_active_risk(key, getattr(fold, f"test_{key}"))
                cells.append(f"<td>{escape(value)}</td>")
        rows.append(f'<tr>{"".join(cells)}</tr>')

    note = "Turnover and costs cover the entire test window. Net returns already include costs."
    if link_symbols:
        note += " Select a fold number to inspect contributions by symbol."
    if switches:
        note += " A diamond marks a changed parameter."
    if benchmark:
        note += (
            " Excess compares compounded growth within each fold. Tracking error (TE) and "
            "information ratio (IR) use that fold’s paired days only."
        )
        if summary["test_periods"] == 1:
            note += " One day is too short to estimate TE or IR."
    return f"""
      <h3 id="fold-performance">Performance by fold</h3>
      <p>{note}</p>
      <p class="hint fold-hint">Scroll horizontally for more columns.</p>
      <div class="scroll fold-scroll" tabindex="0" role="region" aria-labelledby="fold-performance">
        <table class="folds" aria-label="Performance by fold">
          <thead><tr>{headings}</tr></thead>
          <tbody>{"".join(rows)}</tbody>
        </table>
      </div>"""


def _date_range(start: str, end: str) -> str:
    return start if start == end else f"{start} – {end}"


def _stability_section(
    stability: ParameterStability | None, folds: pd.DataFrame, parameter: str
) -> str:
    """Keep the realized training winners distinct from the fixed-parameter paths."""
    if stability is None:
        return '<p class="note">Parameter stability is unavailable without candidate folds.</p>'
    rows = stability.candidate_folds
    selected = rows.loc[rows["selected"]]
    summary_rows = []
    for item in stability.by_parameter.itertuples(index=False):
        rank = "N/A" if pd.isna(item.mean_train_rank) else f"{item.mean_train_rank:.2f}"
        summary_rows.append(f"""<tr><th scope="row">{item.parameter_value}</th>
          <td>{item.selection_count}/{item.fold_count} ({item.selection_frequency:.1%})</td>
          <td>{item.valid_score_count}/{item.fold_count}</td><td>{rank}</td>
          <td>{_signed_bp(item.mean_train_daily_return)}</td>
          <td>{_signed_bp(item.mean_fixed_test_daily_return)}</td>
          <td>{_signed_bp(item.mean_daily_return_gap)}</td>
          {_return_cell(item.fixed_oos_cumulative_return)}</tr>""")
    return f"""
      <h3 id="parameter-stability">Parameter stability</h3>
      <p>The selected parameters averaged
         <strong>{_signed_bp(selected.train_daily_return.mean())} bp/day</strong> in training.
         The switching portfolio realized
         <strong>{_signed_bp(selected.realized_test_daily_return.mean())} bp/day</strong> in testing,
         a gap of <strong>{_signed_bp(selected.realized_daily_return_gap.mean())} bp/day</strong>.</p>
      {_selected_gap_table(selected, parameter)}
      <p>Each row below holds one parameter fixed over all test folds. Each portfolio starts
         in cash and carries its own positions, pending trades and costs across folds.</p>
      <p class="hint stability-hint">Scroll horizontally for all columns.</p>
      <div class="scroll fold-scroll" tabindex="0" role="region" aria-labelledby="parameter-stability">
        <table class="folds stability" aria-label="Parameter stability">
          <thead><tr><th scope="col">{parameter}</th><th scope="col">Selected</th>
            <th scope="col">Scored</th><th scope="col">Avg. rank</th>
            <th scope="col">Train (bp/day)</th><th scope="col">Test (bp/day)</th>
            <th scope="col">Gap (bp/day)</th><th scope="col">Fixed return</th></tr></thead>
          <tbody>{"".join(summary_rows)}</tbody>
        </table>
      </div>
      <p class="note">Each window's net return is converted to a geometric daily rate.
         Folds receive equal weight. Gap is test minus train before rounding.
         Fixed return compounds all test windows. Average rank uses scored folds only.
         Ties share a rank and the first tied input wins.
         Training windows may overlap.</p>
      {_candidate_matrix(rows, folds, parameter)}"""


def _selected_gap_table(selected: pd.DataFrame, parameter: str) -> str:
    """Compare the realized switching path to the winner's own training period."""
    rows = []
    for item in selected.itertuples(index=False):
        gap = item.realized_daily_return_gap
        style = "gain" if gap > 0 else "loss" if gap < 0 else ""
        rows.append(f"""<tr><th scope="row">{item.fold_index}</th><td>{item.parameter_value}</td>
          {_return_cell(item.train_cumulative_return)}
          {_return_cell(item.realized_test_cumulative_return)}
          <td>{_signed_bp(item.train_daily_return)}</td>
          <td>{_signed_bp(item.realized_test_daily_return)}</td>
          <td class="{style}">{_signed_bp(gap)}</td></tr>""")
    lower = int(selected["realized_daily_return_gap"].lt(0).sum())
    return f"""
      <details>
        <summary id="selection-gaps">Selected path by fold · Test rate below training
          in {lower} of {len(selected)} folds</summary>
        <div class="scroll fold-scroll" tabindex="0" role="region" aria-labelledby="selection-gaps">
          <table class="folds" aria-label="Selected path by fold">
            <thead><tr><th scope="col">Fold</th><th scope="col">{parameter}</th>
              <th scope="col">Train return</th><th scope="col">Test return</th>
              <th scope="col">Train (bp/day)</th><th scope="col">Test (bp/day)</th>
              <th scope="col">Gap (bp/day)</th></tr></thead>
            <tbody>{"".join(rows)}</tbody>
          </table>
        </div>
      </details>"""


def _candidate_matrix(rows: pd.DataFrame, folds: pd.DataFrame, parameter: str) -> str:
    headers = "".join(f'<th scope="col">{int(index)}</th>' for index in folds["fold_index"])
    actual = "".join(f"<td>{_signed_percent(value)}</td>" for value in folds["test_cumulative_return"])
    body = []
    for value, group in rows.groupby("parameter_value", sort=False):
        cells = []
        for item in group.itertuples(index=False):
            net = item.fixed_test_cumulative_return
            style = "gain" if net > 0 else "loss" if net < 0 else ""
            mark = ""
            if item.selected:
                style += " picked"
                mark = '<span class="mark" aria-label="Training winner">✓</span> '
            cells.append(f'<td class="{style}">{mark}{_signed_percent(net)}</td>')
        body.append(f'<tr><th scope="row">{value}</th>{"".join(cells)}</tr>')
    return f"""
      <h4 id="candidate-folds">Net return by test fold</h4>
      <p>A check mark identifies the training winner. The switching portfolio may earn a
         different return because it inherits the previous winner's trades and holdings.</p>
      <div class="scroll fold-scroll" tabindex="0" role="region" aria-labelledby="candidate-folds">
        <table class="folds matrix" aria-label="Net return by test fold">
          <thead><tr><th scope="col">{parameter}</th>{headers}</tr></thead>
          <tbody>{"".join(body)}</tbody>
          <tfoot><tr><th scope="row">Switching</th>{actual}</tr></tfoot>
        </table>
      </div>"""


def _cost_sensitivity_section(table: pd.DataFrame | None) -> str:
    """Compare daily repricing scenarios on the same continuous test path."""
    if table is None:
        return '<p class="note">Cost sensitivity requires recorded daily short exposure.</p>'

    def rate(value: float) -> str:
        # Preserve the input precision even when two shocks round to the same bp.
        return str(value).removesuffix(".0") if value else "0"

    labels = {
        "baseline": "Baseline",
        "no_cost": "No costs",
        "half_cost": "Half costs",
        "double_cost": "Double costs",
        "combined": "Combined increases",
    }
    rows = []
    for item in table.itertuples(index=False):
        if item.scenario == "commission":
            label = f"Commission +{rate(item.commission_add_bps)} bp"
        elif item.scenario == "slippage":
            label = f"Slippage +{rate(item.slippage_add_bps)} bp"
        elif item.scenario == "borrow":
            label = f"Borrow +{rate(item.annual_borrow_add_bps)} bp/yr"
        else:
            label = labels[item.scenario]
        cells = [f'<th scope="row">{escape(label)}</th>']
        if item.status == "ok":
            sharpe = "N/A" if pd.isna(item.sharpe_ratio) else f"{item.sharpe_ratio:.2f}"
            delta = item.return_delta
            style = "gain" if delta > 0 else "loss" if delta < 0 else ""
            cells.extend([
                _return_cell(item.cumulative_return),
                f'<td class="{style}">{_signed_bp(delta)}</td>',
                f"<td>{sharpe}</td>",
                f"<td>{_signed_percent(item.max_drawdown)}</td>",
            ])
        else:
            cells.append('<td colspan="4" class="loss">Non-positive daily growth</td>')
        cells.append(f"<td>{_format_amount(item.total_transaction_cost * 10_000)}</td>")
        rows.append(f'<tr>{"".join(cells)}</tr>')
    return f"""
      <h3 id="cost-sensitivity">Cost sensitivity</h3>
      <p>Selections, holdings and trades stay fixed. Change measures the difference in
         compounded net return from baseline. Cost sums the daily fee rates.</p>
      <p class="hint cost-hint">Scroll horizontally for all metrics.</p>
      <div class="scroll fold-scroll" tabindex="0" role="region" aria-labelledby="cost-sensitivity">
        <table class="folds sensitivity" aria-label="Cost sensitivity">
          <thead><tr><th scope="col">Scenario</th><th scope="col">Net return</th>
            <th scope="col">Change (bp)</th><th scope="col">Sharpe (ann.)</th>
            <th scope="col">Max drawdown</th><th scope="col">Cost (bp)</th></tr></thead>
          <tbody>{"".join(rows)}</tbody>
        </table>
      </div>
      <p class="note">Multipliers scale all fees, including market impact. Commission and slippage
         increases apply to executed turnover. Borrow increases apply to daily short exposure
         using a {TRADING_DAYS_PER_YEAR}-day year. The last row adds all three increases.
         Sharpe uses zero risk-free return and needs at least two returns
         with nonzero volatility.</p>"""


def _attribution_section(attribution: pd.DataFrame | None, folds: pd.DataFrame) -> str:
    if attribution is None:
        return '<p class="note">Symbol attribution is unavailable without position and trade ledgers.</p>'

    overall = summarize_oos_attribution(attribution)
    windows = []
    by_fold = attribution.groupby("fold_index")
    for fold in folds.itertuples(index=False):
        index = int(fold.fold_index)
        dates = escape(_date_range(fold.test_start, fold.test_end))
        table = _attribution_table(by_fold.get_group(index), f"fold {index}", f"attribution-fold-{index}")
        windows.append(f"""
      <details>
        <summary><strong>Fold {index}</strong> <span>{dates}</span>
          <b>{_signed_percent(fold.test_cumulative_return)}</b></summary>
        {table}
      </details>""")
    return f"""
      <h3 id="return-attribution">Return attribution by symbol</h3>
      <p>Net equals gross less trading and borrow costs. Contributions are in basis points
         of starting NAV, weighted by the previous close’s net NAV. The performance table
         sums daily cost rates. <span class="bar-note">Bars compare net contributions
         within each table.</span></p>
      <p class="hint">Scroll horizontally for costs and turnover.</p>
      <p class="note"><strong>All test days</strong></p>
      {_attribution_table(overall, "all test days", "attribution-overall")}
      <p class="note"><strong>By test window</strong> · Each fold uses its own starting NAV.</p>
      {"".join(windows)}
      <p class="note"><a href="#fold-performance">Back to performance by fold</a></p>"""


def _attribution_table(data: pd.DataFrame, period: str, anchor: str) -> str:
    """Rank signed contributions within one period. Show costs as positive deductions."""
    ordered = data.sort_values(["net_return_contribution", "symbol"], ascending=[False, True])
    largest = ordered["net_return_contribution"].abs().max()

    def row(label: str, values: Any, *, show_bar: bool) -> str:
        net = values.net_return_contribution
        style = "gain" if net > 0 else "loss" if net < 0 else ""
        bar = ""
        if show_bar and largest > 0:
            width = abs(net) / largest * 50
            side = "left" if net > 0 else "right"
            bar = (
                '<span class="bar" aria-hidden="true">'
                f'<span style="{side}:50%;width:{width:.2f}%"></span></span>'
            )
        return f"""<tr><th scope="row">{escape(label)}</th>
          <td class="{style}">{bar}<span class="bar-value">{_signed_bp(net)}</span></td>
          <td>{_signed_bp(values.gross_return_contribution)}</td>
          <td>{_format_amount(values.trading_cost_contribution * 10_000)}</td>
          <td>{_format_amount(values.borrow_cost_contribution * 10_000)}</td>
          <td>{_format_amount(values.turnover * 100)}%</td></tr>"""

    rows = "".join(row(item.symbol, item, show_bar=True) for item in ordered.itertuples(index=False))
    total = row("Portfolio", ordered.sum(numeric_only=True), show_bar=False)
    return f"""
      <div class="scroll fold-scroll attribution" id="{anchor}" tabindex="0" role="region"
           aria-label="Contributions for {period}">
        <table class="folds" aria-label="Return attribution for {period}">
          <thead><tr><th scope="col">Symbol</th><th scope="col">Net (bp)</th>
            <th scope="col">Gross (bp)</th><th scope="col">Trading (bp)</th>
            <th scope="col">Borrow (bp)</th><th scope="col">Turnover</th></tr></thead>
          <tbody>{rows}</tbody>
          <tfoot>{total}</tfoot>
        </table>
      </div>"""


def _signed_bp(value: float) -> str:
    if value == 0:
        return "0.00"
    bp = value * 10_000
    return f"{bp:+.2g}" if abs(bp) < 0.01 else f"{bp:+,.2f}"


def _signed_percent(value: float) -> str:
    if value == 0:
        return "0.00%"
    return f"{value * 100:+.2g}%" if abs(value) < 0.0001 else f"{value:+.2%}"


def _return_cell(value: float) -> str:
    style = "gain" if value > 0 else "loss"
    attr = f' class="{style}"' if value else ""
    return f'<td{attr}>{_signed_percent(value)}</td>'


def _format_amount(value: float) -> str:
    """Distinguish small realized turnover or costs from an exact zero."""
    return "&lt;0.01" if 0 < value < 0.01 else f"{value:,.2f}"


def _switch_table(summary: dict[str, Any], parameter: str) -> str:
    if not summary["parameter_switches"]:
        return f'<p>No parameter switches. {parameter} stayed at {summary["initial_value"]}.</p>'

    rows = "".join(
        f"""<tr><td>{event["fold_index"]}</td>
        <td>{escape(event["decision_date"])}</td><td>{escape(event["date"])}</td>
        <td class="change">{event["previous_value"]} → {event["selected_parameter_value"]}</td>
        <td>{event["turnover"]:.2%}</td>
        <td>{event["transaction_cost"] * 10_000:.2f} bp</td></tr>"""
        for event in summary["parameter_switches"]
    )
    return f"""
      <div class="scroll" tabindex="0" role="region" aria-label="Switch details">
        <table aria-label="Parameter switches and first-day execution">
          <thead><tr><th>Fold</th><th>Decision close</th><th>First test date</th>
            <th>{parameter}</th><th>Day turnover</th><th>Day cost</th></tr></thead>
          <tbody>{rows}</tbody>
        </table>
      </div>
      <p class="note">Diamonds mark the first test date after a change in the selected value.
         Trades can occur later or follow an earlier decision. The first selection and
         repeated values are excluded.</p>"""
