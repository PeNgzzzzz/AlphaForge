import { $, bp, day, onSelect, pct } from "./ui.js";

// The training close is the origin, before either series earns its first return.
// X is trading-session time, so each six-session test occupies the same width.
export function performanceChart({ windows, daily }, initial, selectWindow) {
  const plot = $("#plot");
  const chart = $("svg#series");
  const tip = $("#tooltip");
  const strip = $("#windows");
  const points = [{ date: windows[0].train_end, net_nav: 1, benchmark_nav: 1 }, ...daily];
  const changes = windows.filter((w, i) => i && w.selected_parameter_value !== windows[i - 1].selected_parameter_value);
  let mode = "Return";
  let selected = initial;
  let cursor = points.findIndex(row => row.fold_index === initial);
  let x, y, step;

  function choose(i, show = false) {
    // Only an explicit selection moves the link. Hovering on the way to it must not.
    cursor = i;
    inspect(i, show);
    const row = points[i];
    const link = $("#session-link");
    link.hidden = i === 0;
    if (i) {
      link.href = `#ledger/${row.date}`;
      link.querySelector("span").textContent = `${day(row.date)} ledger`;
    } else {
      link.removeAttribute("href");
    }
    const index = row.fold_index || 1;
    if (index === selected && strip.querySelector('[aria-pressed="true"]')) return;
    selected = index;
    for (const button of strip.children) {
      button.setAttribute("aria-pressed", Number(button.value) === index);
    }
    $("#band")?.setAttribute("x", x((index - 1) * daily.length / windows.length));
    selectWindow(windows[index - 1]);
  }

  function inspect(i, show = true) {
    const row = points[i];
    const label = row.fold_index ? `Window ${row.fold_index}` : "Starting NAV";
    const value = mode === "NAV" ? n => n.toFixed(6) : n => pct(n - 1);
    const lines = mode === "Costs"
      ? [["Cost", i ? `${bp(row.trading_cost)} bp` : "—"], ["Turnover", i ? `${(row.turnover * 100).toFixed(2)}%` : "—"]]
      : [["Net", value(row.net_nav)], ["SPY", value(row.benchmark_nav)]];
    plot.setAttribute("aria-valuenow", i);
    plot.setAttribute("aria-valuetext", [row.date, label, ...lines.map(line => line.join(" "))].join(", "));
    tip.hidden = !show;
    const marker = $("#cursor");
    marker.setAttribute("visibility", show ? "visible" : "hidden");
    if (!show) return;
    tip.innerHTML = `<strong>${day(row.date)} · ${label}</strong>` +
      lines.map(([k, v]) => `<div class="line">${k}<b>${v}</b></div>`).join("");
    const offset = x(i) > plot.clientWidth / 2 ? x(i) - tip.offsetWidth - 9 : x(i) + 9;
    tip.style.left = `${Math.max(0, Math.min(offset, plot.clientWidth - tip.offsetWidth))}px`;
    marker.setAttribute("transform", `translate(${x(i)},0)`);
    if (mode !== "Costs") {
      $("#net-point").setAttribute("cy", y(row.net_nav));
      $("#spy-point").setAttribute("cy", y(row.benchmark_nav));
    }
  }

  function draw() {
    const width = chart.clientWidth, height = chart.clientHeight;
    const left = strip.getBoundingClientRect().left - plot.getBoundingClientRect().left;
    const top = 26, bottom = height - 32;
    const costs = mode === "Costs";
    const tick = n => costs ? `${n} bp` : mode === "NAV" ? (1 + n / 100).toFixed(2) : `${n}%`;
    const ticks = costs ? [0, 1, 2, 3] : [-9, -6, -3, 0, 3, 6];
    const ordinate = n => bottom - (n - ticks[0]) / (ticks.at(-1) - ticks[0]) * (bottom - top);
    step = strip.getBoundingClientRect().width / daily.length;
    x = i => left + i * step;
    y = nav => ordinate((nav - 1) * 100);
    const line = key => points.map((row, i) => `${x(i)},${y(row[key])}`).join(" ");
    const labels = width < 500 ? 20 : 10;
    const barWidth = Math.max(2, step * .65);
    chart.innerHTML = `
      <rect id="band" y="18" width="${strip.clientWidth / windows.length}" height="${bottom - 18}" fill="var(--blue)" opacity=".07"/>
      ${ticks.map(n => `<path d="M${left} ${ordinate(n)} H${x(daily.length)}" stroke="var(--${n ? "rule" : "edge"})"/>
        <text x="${left - 9}" y="${ordinate(n) + 4}" text-anchor="end">${tick(n)}</text>`).join("")}
      ${points.map((row, i) => i % labels ? "" : `<text x="${x(i)}" y="${height - 9}"
        text-anchor="${i === 0 ? "start" : i === daily.length ? "end" : "middle"}">${day(row.date)}</text>`).join("")}
      ${changes.map(w => {
        const at = x(points.findIndex(row => row.date === w.test_start));
        return `<path d="M${at} 18 V${bottom}" stroke="var(--muted)" stroke-dasharray="3 5" opacity=".65"/>
          <text x="${at}" y="12" text-anchor="middle">${w.selected_parameter_value}d</text>`;
      }).join("")}
      ${costs ? daily.map((row, i) => {
        const at = ordinate(row.trading_cost * 10000);
        return `<rect x="${x(i + 1) - barWidth / 2}" y="${at}" width="${barWidth}" height="${bottom - at}" fill="var(--blue)"/>`;
      }).join("") : `<polyline points="${line("benchmark_nav")}" stroke="var(--spy)" stroke-width="1.6"/>
        <polyline points="${line("net_nav")}" stroke="var(--blue)" stroke-width="2.4"/>`}
      <g id="cursor" visibility="hidden"><path d="M0 18 V${bottom}" stroke="var(--soft)"/>
        ${costs ? "" : `<circle id="spy-point" r="4" fill="var(--spy)"/><circle id="net-point" r="4" fill="var(--blue)"/>`}</g>`;
    $("#band").setAttribute("x", x((selected - 1) * daily.length / windows.length));
    inspect(cursor, false);
  }

  for (const button of strip.children) {
    button.onclick = () => choose(points.findIndex(row => row.fold_index === Number(button.value)));
  }
  onSelect($("#performance .tabs"), name => {
    mode = name;
    $("#legend").innerHTML = mode === "Costs"
      ? "Daily trading cost in basis points"
      : `<span>Net strategy</span><span>SPY</span>`;
    draw();
  });
  function index(event) {
    return Math.max(0, Math.min(daily.length, Math.round((event.clientX - strip.getBoundingClientRect().left) / step)));
  }
  plot.onpointermove = event => inspect(index(event));
  plot.onpointerleave = () => inspect(cursor, false);
  plot.onclick = event => choose(index(event), true);
  plot.onfocus = () => inspect(cursor);
  plot.onblur = plot.onpointerleave;
  plot.onkeydown = event => {
    const keys = { ArrowLeft: cursor - 1, ArrowRight: cursor + 1, ArrowUp: cursor + 1,
      ArrowDown: cursor - 1, Home: 0, End: daily.length };
    if (event.key === "Escape") return inspect(cursor, false);
    if (!Object.hasOwn(keys, event.key)) return;
    event.preventDefault();
    choose(Math.min(daily.length, Math.max(0, keys[event.key])), true);
  };
  draw();
  choose(cursor);
  const observer = new ResizeObserver(draw);
  observer.observe(plot);
  return () => observer.disconnect();
}
