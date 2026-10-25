// Saved observations only: no training, external chart libraries or network calls.
export function trainingEfficiencyPoints(runs) {
  return runs.filter(run => run.status === 'completed').map(run => {
    const {scored_tokens: tokens, initial_finewiki_macro_bpb: initial, final_finewiki_macro_bpb: final} = run;
    if (!Number.isFinite(tokens) || tokens <= 0 || !Number.isFinite(initial) || !Number.isFinite(final)) {
      throw new Error(`Invalid saved training metrics for ${run.tokenizer}.`);
    }
    const reduction = initial - final;
    return {id: run.profile_id || run.tokenizer, name: run.tokenizer, basis: run.scoring_basis,
      tokens, x: tokens / 1e6, reduction, ratio: reduction / (tokens / 1e6),
      related: run.profile_match === 'related_unverified'};
  });
}

export function trainingLinearFit(points) {
  const included = points.filter(point => point.basis === 'original');
  if (included.length < 2) return null;
  const meanX = included.reduce((sum, point) => sum + point.x, 0) / included.length;
  const meanY = included.reduce((sum, point) => sum + point.reduction, 0) / included.length;
  const xx = included.reduce((sum, point) => sum + (point.x - meanX) ** 2, 0);
  if (!xx) return null;
  const slope = included.reduce((sum, point) => sum + (point.x - meanX) * (point.reduction - meanY), 0) / xx;
  const intercept = meanY - slope * meanX;
  const error = included.reduce((sum, point) => sum + (point.reduction - intercept - slope * point.x) ** 2, 0);
  const total = included.reduce((sum, point) => sum + (point.reduction - meanY) ** 2, 0);
  return {slope, intercept, r2: total ? 1 - error / total : 1, count: included.length};
}

const NS = 'http://www.w3.org/2000/svg';
const COLORS = {
  gemma3_parent: 'var(--blue)', gemma4: 'var(--green)', o200k: 'var(--training-purple)',
  bloom: 'var(--orange)', llama3: 'var(--training-pink)', qwen3: 'var(--training-gold)',
  deepseek_v3_base: 'var(--training-teal)', minimax_m3: 'var(--training-red)',
  glm47_flash: 'var(--training-indigo)', kimi_k3: 'var(--training-lime)',
};
let chartSequence = 0;

function node(tag, attributes = {}, content) {
  const result = document.createElement(tag);
  for (const [key, value] of Object.entries(attributes)) result.setAttribute(key, value);
  if (content != null) result.textContent = content;
  return result;
}
function mark(tag, attributes = {}, content) {
  const result = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attributes)) result.setAttribute(key, value);
  if (content != null) result.textContent = content;
  return result;
}
function ticks(low, high, count) {
  const span = high - low || Math.abs(low) * .2 || 1;
  const raw = span / count, scale = 10 ** Math.floor(Math.log10(raw));
  const step = ([1, 2, 2.5, 5, 10].find(value => value * scale >= raw) || 10) * scale;
  const start = Math.floor(low / step) * step, end = Math.ceil(high / step) * step;
  const values = [];
  for (let i = 0; i <= Math.round((end - start) / step); i++) values.push(Number((start + step * i).toPrecision(12)));
  return {start, end, values};
}

export function mountTrainingChart(container, runs) {
  const points = trainingEfficiencyPoints(runs), fit = trainingLinearFit(points);
  if (!points.length) {
    container.append(node('p', {class: 'note'}, 'No completed training observations are available.'));
    return () => {};
  }
  const root = node('div', {class: 'training-efficiency-chart'});
  const key = node('div', {class: 'training-chart-key'});
  if (fit) {
    const above = node('span'); above.append(node('i', {class: 'training-area-swatch', 'aria-hidden': 'true'}), 'Above best fit');
    const line = node('span'); line.append(node('i', {class: 'training-line-swatch', 'aria-hidden': 'true'}), 'Linear best fit');
    key.append(above, line);
  }
  const legend = node('div', {class: 'training-chart-legend', 'aria-label': 'Inspect a tokenizer'});
  const host = node('div', {class: 'training-chart-host'});
  const svg = mark('svg', {class: 'training-scatter', role: 'img', 'aria-label': 'Processed training tokens versus initial-to-final FineWiki BPB reduction'});
  host.append(svg);
  const tooltip = node('div', {class: 'training-chart-tooltip', role: 'tooltip', hidden: ''});
  const live = node('div', {class: 'sr-only', 'aria-live': 'polite'});
  const nfcNames = points.filter(point => point.basis === 'NFC').map(point => point.name + '*').join(', ');
  const note = node('p', {class: 'note training-chart-note'}, fit
    ? `20-minute runs · ${fit.count} original-byte runs in fit · R² ${fit.r2.toFixed(3)}` + (nfcNames ? ` · ${nfcNames}: NFC text, excluded from fit` : '')
    : 'At least two original-byte observations at different token counts are needed for a fitted line.');
  root.append(key, legend, host, tooltip, note, live); container.append(root);
  const clipId = `training-scatter-clip-${++chartSequence}`;
  const buttons = new Map(), circles = new Map();
  let selected = null, pinned = false, geometry = null, destroyed = false;
  const color = point => COLORS[point.id] || 'var(--ink)';
  const label = point => (point.id === 'o200k' ? 'o200k' : point.name) + (point.basis === 'NFC' ? '*' : '');

  function refresh() {
    buttons.forEach((button, id) => button.setAttribute('aria-pressed', String(pinned && selected === id)));
    circles.forEach((circle, id) => circle.setAttribute('opacity', id === selected ? '1' : '0'));
    const point = points.find(item => item.id === selected);
    if (!point || !geometry) { tooltip.hidden = true; return; }
    const title = node('strong', {}, label(point));
    const ratio = node('div', {class: 'training-ratio'}, `${point.ratio.toFixed(6)} BPB reduction / 1M tokens`);
    const totals = node('div', {}, `${point.tokens.toLocaleString('en-US')} tokens · ΔBPB ${point.reduction.toFixed(6)}`);
    tooltip.replaceChildren(title, ratio, totals);
    if (point.related) tooltip.append(node('div', {class: 'note'}, 'Related Gemma 3 run; parent parity unverified.'));
    tooltip.hidden = false;
    const box = root.getBoundingClientRect(), chartBox = host.getBoundingClientRect();
    const px = chartBox.left - box.left + geometry.x(point.x), py = chartBox.top - box.top + geometry.y(point.reduction);
    let left = px + 15;
    if (left + tooltip.offsetWidth > root.clientWidth - 6) left = px - tooltip.offsetWidth - 15;
    left = Math.max(6, Math.min(left, root.clientWidth - tooltip.offsetWidth - 6));
    let top = py - tooltip.offsetHeight - 15;
    if (top < chartBox.top - box.top + 4) top = py + 15;
    top = Math.min(top, chartBox.top - box.top + geometry.bottom - tooltip.offsetHeight - 4);
    tooltip.style.left = `${left}px`; tooltip.style.top = `${Math.max(0, top)}px`;
  }
  function select(point) {
    if (pinned && selected === point.id) { selected = null; pinned = false; }
    else { selected = point.id; pinned = true; }
    live.textContent = selected ? `${label(point)}: ${point.ratio.toFixed(6)} BPB reduction per million training tokens.` : 'Selection cleared.';
    refresh();
  }
  for (const point of points) {
    const button = node('button', {type: 'button', 'aria-pressed': 'false', 'aria-label': `Inspect ${label(point)}`});
    const swatch = node('span', {class: 'training-dot-swatch', 'aria-hidden': 'true'});
    swatch.style.background = color(point); button.append(swatch, label(point));
    button.addEventListener('click', () => select(point)); buttons.set(point.id, button); legend.append(button);
  }

  function draw() {
    if (destroyed || !root.isConnected) return;
    const width = host.getBoundingClientRect().width;
    if (width < 180) return;
    const narrow = width < 430, height = narrow ? 400 : 405;
    const left = narrow ? 64 : 76, right = width - 18, top = 20, bottom = height - 62;
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`); svg.setAttribute('width', width); svg.setAttribute('height', height);
    svg.replaceChildren(); circles.clear();
    svg.append(mark('title', {}, 'Tokenizer training efficiency'), mark('desc', {},
      'Each dot is one saved 20-minute run. X is processed tokens in millions; Y is initial minus final FineWiki BPB. Click a dot or its legend label for reduction per million tokens. Green is above a linear fit of original-byte runs. Asterisks mark NFC-scored runs excluded from the fit.'));
    const xs = points.map(point => point.x), ys = points.map(point => point.reduction);
    const minX = Math.min(...xs), maxX = Math.max(...xs), xPad = (maxX - minX || maxX * .2) * .22;
    const xTicks = ticks(Math.max(0, minX - xPad), maxX + xPad, narrow ? 3 : 6);
    const referenceY = fit ? [fit.intercept + fit.slope * xTicks.start, fit.intercept + fit.slope * xTicks.end] : [];
    const minY = Math.min(...ys, ...referenceY), maxY = Math.max(...ys, ...referenceY), yPad = (maxY - minY || 1) * .18;
    const yTicks = ticks(minY - yPad, maxY + yPad, 5);
    const x = value => left + 9 + (value - xTicks.start) / (xTicks.end - xTicks.start) * (right - left - 18);
    const y = value => bottom - 9 - (value - yTicks.start) / (yTicks.end - yTicks.start) * (bottom - top - 18);
    geometry = {x, y, bottom};
    const invertX = pixel => xTicks.start + (pixel - left - 9) / (right - left - 18) * (xTicks.end - xTicks.start);
    const defs = mark('defs'), clip = mark('clipPath', {id: clipId});
    clip.append(mark('rect', {x: left, y: top, width: right - left, height: bottom - top})); defs.append(clip); svg.append(defs);
    const marks = mark('g', {'clip-path': `url(#${clipId})`}); svg.append(marks);
    if (fit) {
      const yLeft = y(fit.intercept + fit.slope * invertX(left)), yRight = y(fit.intercept + fit.slope * invertX(right));
      marks.append(mark('path', {class: 'training-above-fit', d: `M${left},${top}H${right}V${yRight}L${left},${yLeft}Z`}));
      marks.append(mark('path', {class: 'training-best-fit', d: `M${left},${yLeft}L${right},${yRight}`}));
    }
    for (const value of yTicks.values) {
      svg.append(mark('line', {class: 'training-grid-line', x1: left, x2: right, y1: y(value), y2: y(value)}),
        mark('text', {class: 'training-axis-tick', x: left - 10, y: y(value) + 4, 'text-anchor': 'end'}, value.toFixed(1)));
    }
    const stride = narrow ? Math.ceil(xTicks.values.length / 4) : 1;
    xTicks.values.filter((_, index) => index % stride === 0).forEach(value => {
      svg.append(mark('text', {class: 'training-axis-tick', x: x(value), y: bottom + 23, 'text-anchor': 'middle'}, String(value)));
    });
    svg.append(mark('rect', {class: 'training-chart-frame', x: left, y: top, width: right - left, height: bottom - top}),
      mark('text', {class: 'training-axis-title', 'data-axis': 'x', x: (left + right) / 2, y: height - 13, 'text-anchor': 'middle'}, 'Training tokens (millions)'),
      mark('text', {class: 'training-axis-title', 'data-axis': 'y', transform: `translate(17,${(top + bottom) / 2}) rotate(-90)`, 'text-anchor': 'middle'}, 'FineWiki BPB reduction'));
    for (const point of points) {
      const ring = mark('circle', {class: 'training-selection-ring', cx: x(point.x), cy: y(point.reduction), r: 10, opacity: point.id === selected ? 1 : 0});
      circles.set(point.id, ring); marks.append(ring, mark('circle', {class: 'training-observation', 'data-training-dot': point.id, cx: x(point.x), cy: y(point.reduction), r: 6.5, fill: color(point)}));
    }
    const preferred = {gemma4: [-10, -17, 'end'], gemma3_parent: [10, -19, 'start'], bloom: [10, 23, 'start'],
      o200k: [0, 25, 'middle'], llama3: [-12, -15, 'end'], qwen3: [-10, -18, 'end'], deepseek_v3_base: [-12, 29, 'end'],
      minimax_m3: [10, -18, 'start'], glm47_flash: [10, -18, 'start'], kimi_k3: [-10, -18, 'end']};
    const labels = mark('g'); svg.append(labels);
    const svgBox = svg.getBoundingClientRect();
    const box = element => { const b = element.getBoundingClientRect(); return {x: b.x - svgBox.x, y: b.y - svgBox.y, w: b.width, h: b.height}; };
    const obstacles = Array.from(svg.querySelectorAll('.training-axis-tick,.training-axis-title')).map(box);
    points.forEach(point => obstacles.push({x: x(point.x) - 9, y: y(point.reduction) - 9, w: 18, h: 18}));
    const collides = (a, b) => a.x < b.x + b.w + 4 && a.x + a.w + 4 > b.x && a.y < b.y + b.h + 4 && a.y + a.h + 4 > b.y;
    for (const point of points) {
      const text = mark('text', {class: 'training-point-label'}, label(point)); labels.append(text);
      const options = [preferred[point.id] || [10, -17, 'start'], [11, -16, 'start'], [-11, -16, 'end'], [-11, 24, 'end'],
        [11, 24, 'start'], [0, -35, 'middle'], [0, 40, 'middle'], [0, 58, 'middle'], [0, 76, 'middle'], [0, -55, 'middle'], [0, 94, 'middle']];
      let placed = false;
      for (const [dx, dy, anchor] of options) {
        text.setAttribute('x', x(point.x) + dx); text.setAttribute('y', y(point.reduction) + dy); text.setAttribute('text-anchor', anchor);
        let bounds = box(text);
        const shift = bounds.x < left + 4 ? left + 4 - bounds.x : bounds.x + bounds.w > right - 4 ? right - 4 - bounds.x - bounds.w : 0;
        if (shift) text.setAttribute('x', Number(text.getAttribute('x')) + shift);
        bounds = box(text);
        if (bounds.y < top + 4 || bounds.y + bounds.h > bottom - 4 || obstacles.some(other => collides(bounds, other))) continue;
        obstacles.push(bounds); placed = true; break;
      }
      if (!placed) text.remove();
    }
    const overlay = mark('rect', {class: 'training-hit-overlay', 'data-training-hit': '', x: left, y: top, width: right - left, height: bottom - top});
    svg.append(overlay);
    const nearest = (event, limit) => {
      const b = svg.getBoundingClientRect(), px = event.clientX - b.left, py = event.clientY - b.top;
      let best = null, distance = limit;
      for (const point of points) {
        const candidate = Math.hypot(x(point.x) - px, y(point.reduction) - py);
        if (candidate < distance) { best = point; distance = candidate; }
      }
      return best;
    };
    overlay.addEventListener('pointermove', event => {
      if (pinned || event.pointerType === 'touch') return;
      selected = nearest(event, 24)?.id || null; refresh();
    });
    overlay.addEventListener('pointerleave', () => { if (!pinned) { selected = null; refresh(); } });
    overlay.addEventListener('click', event => {
      const point = nearest(event, event.pointerType === 'touch' ? 36 : 25);
      if (point) select(point); else { selected = null; pinned = false; refresh(); }
    });
    refresh();
  }
  root.addEventListener('keydown', event => { if (event.key === 'Escape') { selected = null; pinned = false; refresh(); } });
  const observer = new ResizeObserver(draw); observer.observe(host); draw();
  document.fonts?.ready.then(() => { if (!destroyed) draw(); });
  return () => { destroyed = true; observer.disconnect(); };
}
