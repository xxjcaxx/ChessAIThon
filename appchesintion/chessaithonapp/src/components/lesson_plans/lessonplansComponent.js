import { marked } from "marked";
import { lessonPlans } from "./lesson.js";

const markdownFiles = import.meta.glob("./originals/markdown/*.md", { query: "?raw", import: "default" });

const escapeHtml = (text = "") =>
  String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

class LessonPlansComponent extends HTMLElement {
  // Set by the router as a property; also accepted as an HTML attribute.
  get identificator() {
    return this._identificator ?? this.getAttribute("identificator");
  }

  set identificator(value) {
    this._identificator = value;
    if (this.isConnected) this.render();
  }

  connectedCallback() {
    this.render();
  }

  render() {
    const raw = this.identificator;
    const requestedId = raw !== null && raw !== undefined && raw !== "" ? parseInt(raw) : null;
    const activeIndex = Math.max(0, lessonPlans.findIndex((plan) => plan.id === requestedId));

    const tabs = lessonPlans
      .map(
        (plan, i) => `
        <li class="${i === activeIndex ? "is-active" : ""}" data-target="lp-pane-${plan.id}" role="presentation">
          <a role="tab" aria-selected="${i === activeIndex}" aria-controls="lp-pane-${plan.id}" title="${escapeHtml(plan.title)}">${escapeHtml(plan.title)}</a>
        </li>`
      )
      .join("");

    const panes = lessonPlans
      .map(
        (plan, i) => `
        <div class="lp-pane box p-4 has-background-dark has-text-white ${i === activeIndex ? "" : "is-hidden"}" id="lp-pane-${plan.id}" role="tabpanel">
          <h2 class="title is-4 has-text-white">${escapeHtml(plan.title)}</h2>
          <div class="content lp-markdown has-text-white" data-plan="${plan.id}"><p class="has-text-grey-light">Loading…</p></div>
          ${this.renderScenarios(plan.startingScenarios)}
        </div>`
      )
      .join("");

    this.innerHTML = `
      <style>
        chess-lesson-plans .tabs li a { color: #dbdbdb; border-color: #4a4a55; }
        chess-lesson-plans .tabs.is-boxed li:not(.is-active) a:hover { color: #363636; }
        chess-lesson-plans .tabs.is-boxed li.is-active a { background-color: #485fc7; color: #fff; font-weight: 700; border-color: #485fc7; border-bottom-color: transparent !important; box-shadow: 0 -3px 0 #8c9eff inset; }
        chess-lesson-plans .lp-pane { padding: 1.5rem 2rem !important; }
        chess-lesson-plans .lp-pane > h2, chess-lesson-plans .lp-markdown, chess-lesson-plans .lp-pane > h3, chess-lesson-plans .lp-pane > ul { max-width: 60rem; margin-left: auto; margin-right: auto; }
        chess-lesson-plans .tabs { overflow: visible; }
        chess-lesson-plans .tabs ul { border-bottom-color: #4a4a55; flex-wrap: wrap; flex-shrink: 1; width: 100%; }
        chess-lesson-plans .tabs li { flex: 1 1 8rem; min-width: 0; display: flex; }
        chess-lesson-plans .tabs li a { font-size: 0.7rem; line-height: 1.2; padding: 0.4em 0.5em; white-space: normal; overflow-wrap: anywhere; text-align: center; justify-content: center; width: 100%; }
        chess-lesson-plans .lp-pane { background-color: #303039 !important; }
        chess-lesson-plans .lp-markdown h1, chess-lesson-plans .lp-markdown h2, chess-lesson-plans .lp-markdown h3,
        chess-lesson-plans .lp-markdown h4, chess-lesson-plans .lp-markdown strong { color: #fff; }
        chess-lesson-plans .lp-markdown a { color: #8c9eff; }
        chess-lesson-plans .lp-markdown table { background: transparent; color: #fff; display: block; overflow-x: auto; }
        chess-lesson-plans .lp-markdown table th, chess-lesson-plans .lp-markdown table td { color: #fff; border-color: #4a4a55; }
        chess-lesson-plans .lp-markdown blockquote { background: #3a3a45; border-left-color: #4a4a55; }
        chess-lesson-plans .lp-markdown code, chess-lesson-plans .lp-markdown pre { background: #26262d; color: #fff; }
        chess-lesson-plans .lp-markdown img { max-width: 100%; height: auto; }
      </style>
      <section class="section has-background-dark has-text-white px-3 px-5-tablet" style="min-height: calc(100vh - 3.25rem);">
        <div class="container is-fluid">
          <div class="tabs is-boxed">
            <ul role="tablist">${tabs}</ul>
          </div>
          ${panes}
        </div>
      </section>`;

    this.setupTabs();
    this.loadMarkdown(lessonPlans[activeIndex]);
  }

  async loadMarkdown(plan) {
    const container = this.querySelector(`.lp-markdown[data-plan="${plan.id}"]`);
    if (!container || container.dataset.loaded) return;
    container.dataset.loaded = "true";
    const loader = markdownFiles[`./${plan.markdown}`];
    if (!loader) {
      container.innerHTML = `<p class="has-text-danger">Markdown not found: ${escapeHtml(plan.markdown)}</p>`;
      return;
    }
    try {
      container.innerHTML = marked.parse(await loader());
    } catch (error) {
      container.innerHTML = `<p class="has-text-danger">Could not load the lesson: ${escapeHtml(error.message)}</p>`;
    }
  }

  renderScenarios(scenarios = []) {
    if (!scenarios.length) return "";
    const items = scenarios
      .map(
        (s) => `
        <li class="mb-3">
          <p class="has-text-weight-semibold">${escapeHtml(s.description)}</p>
          <a href="/#scenarios/${escapeHtml(s.fen.replace(/\//g, "%2F"))}" title="Open this scenario">🔗 <code class="is-size-7" style="word-break: break-all; background-color: #303039; color: #fff;">${escapeHtml(s.fen)}</code></a>
        </li>`
      )
      .join("");
    return `
      <h3 class="subtitle is-6 has-text-grey-light is-uppercase mt-5 mb-2">Starting scenarios</h3>
      <ul>${items}</ul>`;
  }

  setupTabs() {
    const tabs = this.querySelectorAll(".tabs li");
    tabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        tabs.forEach((t) => t.classList.toggle("is-active", t === tab));
        this.querySelectorAll(".lp-pane").forEach((p) =>
          p.classList.toggle("is-hidden", p.id !== tab.dataset.target)
        );
        const plan = lessonPlans.find((p) => `lp-pane-${p.id}` === tab.dataset.target);
        if (plan) {
          this.loadMarkdown(plan);
          history.pushState(null, "", `#lesson-plans/${plan.id}`);
        }
      });
    });
  }
}

customElements.define("chess-lesson-plans", LessonPlansComponent);

export { LessonPlansComponent };
