import { $ } from "./ui.js";
import { backtest } from "./backtest.js";
import { trades } from "./trades.js";
import { ledger } from "./ledger.js";
import { research } from "./research.js";

const views = new Map([
  ["backtest", { file: "walk", render: backtest }],
  ["trades", { file: "walk", render: trades }],
  ["ledger", { file: "ledger", render: ledger }],
  ["research", { file: "research", render: research }],
]);
const snapshots = new Map();
const main = $("main");
let dispose;

async function route() {
  const hash = location.hash;
  const [path, selection] = hash.slice(1).split("/");
  const page = views.has(path) ? path : "backtest";
  const { file, render } = views.get(page);
  dispose?.();
  dispose = null;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === "#" + page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  main.setAttribute("aria-busy", "true");
  try {
    if (!snapshots.has(file)) {
      const response = await fetch(`./${file}.json`);
      if (!response.ok) throw new Error("Snapshot unavailable");
      snapshots.set(file, await response.json());
    }
    if (location.hash !== hash) return;
    dispose = render(main, snapshots.get(file), selection);
  } catch {
    if (location.hash !== hash) return;
    snapshots.delete(file);
    main.innerHTML = `<h1>Results unavailable</h1><p>The saved tables could not be read.</p>
      <button class="button">Retry</button>`;
    $("main button").onclick = route;
  }
  main.removeAttribute("aria-busy");
  document.title = $("h1").textContent + " · AlphaForge";
  window.scrollTo(0, 0);
  if (hash) main.focus({ preventScroll: true });
}

$(".skip").onclick = event => {
  event.preventDefault();
  main.focus();
};
// A link to the current fragment still resets the local window or ledger filters.
document.addEventListener("click", event => {
  const link = event.target.closest('a[href^="#"]');
  if (link?.hash === location.hash && !event.defaultPrevented && !event.metaKey && !event.ctrlKey) {
    event.preventDefault();
    route();
  }
});
window.addEventListener("hashchange", route);
route();
