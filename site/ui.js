export const docs = "https://github.com/PeNgzzzzz/AlphaForge/blob/main/docs";
export const $ = selector => document.querySelector(selector);
export const sum = (rows, key) => rows.reduce((total, row) => total + row[key], 0);

const calendar = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
export const day = date => calendar.format(new Date(date));
export const period = (start, end) => `${day(start)} – ${day(end)}, ${end.slice(0, 4)}`;

export function signed(value, decimals = 2) {
  const amount = Math.abs(value).toFixed(decimals);
  if (Number(amount) === 0) return amount;
  return (value < 0 ? "−" : "+") + amount;
}

export const pct = value => `${signed(value * 100)}%`;
export const bp = value => (value * 10000).toFixed(4);
export const weight = value => `${(value * 100).toFixed(4)}%`;
export const change = value => signed(value * 100, 4);
export const crossed = row => row.decision_fold_index !== row.fold_index;

export function metric(label, value) {
  return `<div><dt>${label}</dt><dd>${value}</dd></div>`;
}

export function tabs(label, options) {
  return `<div class="tabs" role="group" aria-label="${label}">
    ${options.map((name, i) => `<button aria-pressed="${!i}">${name}</button>`).join("")}
  </div>`;
}

export function onSelect(group, callback) {
  const buttons = [...group.querySelectorAll("button")];
  for (const button of buttons) {
    button.onclick = () => {
      for (const item of buttons) item.setAttribute("aria-pressed", item === button);
      callback(button.textContent);
    };
  }
}

// Export the rows behind the current view, in the original CSV units.
export function download(rows, name) {
  if (!rows.length) return;
  const columns = Object.keys(rows[0]);
  const lines = [columns, ...rows.map(row => columns.map(key => row[key]))];
  const csv = lines.map(line => line.join(",")).join("\r\n") + "\r\n";
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  link.download = `alphaforge-${name}.csv`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

export const arrow = `<svg aria-hidden="true" width="16" height="16" viewBox="0 0 20 20" fill="none"
  stroke="currentColor" stroke-width="1.6"><path d="M3 10h14m-6-6 6 6-6 6"/></svg>`;

export const save = `<svg aria-hidden="true" width="16" height="16" viewBox="0 0 20 20" fill="none"
  stroke="currentColor" stroke-width="1.5"><path d="M10 2v11m-4-4 4 4 4-4M3 13v4h14v-4"/></svg>`;
