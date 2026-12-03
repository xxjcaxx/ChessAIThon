import { lessonPlans } from "./lesson.js";
import { fromEvent, filter, map } from 'rxjs';

class LessonPlanComponent extends HTMLElement {
  constructor() {
    super();
    this.lessonPlan = null;
  }

  connectedCallback() {
    const lessonId = parseInt(this.getAttribute('lesson-id'));
    this.lessonPlan = lessonPlans.find(plan => plan.id === lessonId);

    if (!this.lessonPlan) {
      console.warn(`Lesson plan with id ${lessonId} not found`);
      return;
    }

    this.render();
    this.setupEventListeners();
  }

  render() {
    const container = document.createElement('div');
    container.className = 'lesson-plan-container mb-3';

    // Expandable header
    const header = document.createElement('div');
    header.className = 'lesson-plan-header box has-background-grey-lighter is-clickable p-3 mb-2';
    header.innerHTML = `
      <div class="level is-mobile mb-0">
        <div class="level-left">
          <div>
            <p class="title is-6 mb-1">${this.escapeHtml(this.lessonPlan.title)}</p>
            
          </div>
        </div>
        <div class="level-right">
          <span class="icon has-text-info lesson-plan-toggle">
            <i class="fas fa-chevron-down"></i>
          </span>
        </div>
      </div>
    `;

    // Content div (initially hidden)
    const content = document.createElement('div');
    content.className = 'lesson-plan-content is-hidden';

    // Description
    const description = document.createElement('div');
    description.className = 'box has-background-white mb-3 p-4';
    description.innerHTML = `
      <p class="title is-7">Description</p>
      <p class="is-size-7 mb-3">${this.escapeHtml(this.lessonPlan.description)}</p>
      
      <p class="title is-7">Instructions</p>
      <p class="is-size-7">${this.escapeHtml(this.lessonPlan.instructions)}</p>
    `;

    // Scenarios table
    const scenariosDiv = document.createElement('div');
    scenariosDiv.className = 'has-background-white p-3';
    
    const scenariosHeader = document.createElement('div');
    scenariosHeader.className = 'level is-mobile mb-3';
    scenariosHeader.innerHTML = `
      <div class="level-left">
        <h4 class="title is-7 mb-0">Starting Scenarios</h4>
      </div>
    `;

    const tableContainer = document.createElement('div');
    tableContainer.className = 'table-container';
    
    const table = document.createElement('table');
    table.className = 'table is-striped is-hoverable is-fullwidth is-narrow is-size-7 is-nowrap';
    
    const thead = document.createElement('thead');
    thead.innerHTML = `
      <tr>
        <th class="is-narrow">Scenario</th>
        <th class="is-narrow">Description</th>
        <th class="is-narrow"></th>
      </tr>
    `;
    
    const tbody = document.createElement('tbody');
    this.lessonPlan.startingScenarios.forEach(scenario => {
      const row = document.createElement('tr');
      row.className = 'is-clickable lesson-scenario-row';
      row.dataset.fen = scenario.fen;
      
      row.innerHTML = `
        <td data-fen="${scenario.fen}">
          <span class="is-block has-text-weight-medium" style="white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 200px;">
            ${scenario.fen}
          </span>
        </td>
        <td>${this.escapeHtml(scenario.description)}</td>
        <td>
          <span data-action="linktoplay" data-fen="${scenario.fen}" title="Open in play" class="lesson-action-icon">
            <img src="/linktoplay.png" alt="Play" style="width: 1.35rem; height: 1.35rem; cursor: pointer;" />
          </span>
          <span data-action="representation" data-fen="${scenario.fen}" title="Open representation" class="lesson-action-icon" style="margin-left: 0.35rem;">
            <img src="/matrixiconsmall.png" alt="Representation" style="width: 1.35rem; height: 1.35rem; cursor: pointer;" />
          </span>
        </td>
      `;
      
      tbody.appendChild(row);
    });
    
    table.appendChild(thead);
    table.appendChild(tbody);
    tableContainer.appendChild(table);
    
    scenariosDiv.appendChild(scenariosHeader);
    scenariosDiv.appendChild(tableContainer);
    
    content.appendChild(description);
    content.appendChild(scenariosDiv);
    
    container.appendChild(header);
    container.appendChild(content);
    
    this.appendChild(container);
    
    // Store references for event handling
    this.headerElement = header;
    this.contentElement = content;
    this.tableElement = tableContainer;
  }

  setupEventListeners() {
    // Toggle expand/collapse
    fromEvent(this.headerElement, 'click').subscribe(() => {
      this.contentElement.classList.toggle('is-hidden');
      const icon = this.headerElement.querySelector('.lesson-plan-toggle i');
      icon.classList.toggle('fa-chevron-down');
      icon.classList.toggle('fa-chevron-up');
    });

    // Hover effects for scenario FEN display
    const tableElement = this.tableElement;
    const lessonsDiv = this.closest('#lessonPlans') || this.closest('.lesson-plans-container');
    
    if (lessonsDiv) {
      fromEvent(tableElement.querySelectorAll('td'), 'mouseover').pipe(
        map(event => event.currentTarget),
        filter(target => target.dataset.fen),
        map(target => target.dataset.fen),
      ).subscribe(fen => {
        this.dispatchEvent(new CustomEvent('scenario-hover', { 
          detail: { fen }, 
          bubbles: true 
        }));
      });

      fromEvent(tableElement.querySelectorAll('td'), 'mouseout').subscribe(() => {
        this.dispatchEvent(new CustomEvent('scenario-out', { 
          bubbles: true 
        }));
      });

      fromEvent(tableElement.querySelectorAll('td'), 'click').pipe(
        filter(event => event.currentTarget.dataset.fen)
      ).subscribe((event) => {
        const fen = event.currentTarget.dataset.fen;
        this.dispatchEvent(new CustomEvent('scenario-select', { 
          detail: { fen }, 
          bubbles: true 
        }));
      });
    }

    // Action buttons
    fromEvent(this.tableElement, 'click').pipe(
      map(event => event.target.closest('span[data-action="linktoplay"]')),
      filter(Boolean)
    ).subscribe((actionElement) => {
      const fen = actionElement.dataset.fen;
      window.location.href = `#play/${encodeURIComponent(fen)}`;
    });

    fromEvent(this.tableElement, 'click').pipe(
      map(event => event.target.closest('span[data-action="representation"]')),
      filter(Boolean)
    ).subscribe((actionElement) => {
      const fen = actionElement.dataset.fen;
      window.location.href = `#representation/${encodeURIComponent(fen)}`;
    });
  }

  escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
  }
}

customElements.define('lesson-plan', LessonPlanComponent);

export { LessonPlanComponent };
