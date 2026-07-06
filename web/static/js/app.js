/* ============================================================
   GalaxyNet — Frontend Logic
   ============================================================ */

// ── Starfield ─────────────────────────────────────────────────────────

(function initStarfield() {
  const canvas = document.getElementById('bg-canvas');
  const ctx = canvas.getContext('2d');
  let stars = [];

  function resize() {
    canvas.width  = window.innerWidth;
    canvas.height = window.innerHeight;
  }

  function make() {
    stars = [];
    const n = Math.floor((canvas.width * canvas.height) / 6000);
    for (let i = 0; i < n; i++) {
      stars.push({
        x:     Math.random() * canvas.width,
        y:     Math.random() * canvas.height,
        r:     Math.random() * 1.2 + 0.2,
        base:  Math.random() * 0.45 + 0.08,
        phase: Math.random() * Math.PI * 2,
        speed: Math.random() * 0.015 + 0.004,
        drift: (Math.random() - 0.5) * 0.018,
      });
    }
  }

  function draw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (const s of stars) {
      s.phase += s.speed;
      s.x += s.drift;
      if (s.x < -2)                  s.x = canvas.width + 2;
      if (s.x > canvas.width + 2)    s.x = -2;
      const op = s.base + Math.sin(s.phase) * (s.base * 0.4);
      ctx.beginPath();
      ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(185, 210, 255, ${Math.max(0, Math.min(1, op))})`;
      ctx.fill();
    }
    requestAnimationFrame(draw);
  }

  resize();
  make();
  draw();
  window.addEventListener('resize', () => { resize(); make(); });
})();


// ── State ─────────────────────────────────────────────────────────────

let selectedFile = null;
let classes      = [];

const els = {
  fileInput:    document.getElementById('file-input'),
  dropZone:     document.getElementById('drop-zone'),
  dzIdle:       document.getElementById('dz-idle'),
  dzPreview:    document.getElementById('dz-preview'),
  previewImg:   document.getElementById('preview-img'),
  previewFile:  document.getElementById('preview-filename'),
  previewDims:  document.getElementById('preview-dims'),
  clearBtn:     document.getElementById('clear-btn'),
  classifyBtn:  document.getElementById('classify-btn'),
  statusDot:    document.getElementById('status-dot'),
  statusLabel:  document.getElementById('status-label'),
  stateEmpty:   document.getElementById('state-empty'),
  stateLoading: document.getElementById('state-loading'),
  stateResults: document.getElementById('state-results'),
  resultName:   document.getElementById('result-name'),
  resultConf:   document.getElementById('result-confidence'),
  resultDesc:   document.getElementById('result-desc'),
  spectrum:     document.getElementById('spectrum'),
  atlasGrid:    document.getElementById('atlas-grid'),
  perfCards:    document.getElementById('perf-cards'),
  perfViewer:   document.getElementById('perf-viewer'),
  perfTabs:     document.getElementById('perf-tabs'),
  perfGallery:  document.getElementById('perf-gallery'),
  lightbox:     document.getElementById('lightbox'),
  lightboxImg:  document.getElementById('lightbox-img'),
  lightboxCap:  document.getElementById('lightbox-caption'),
  lightboxClose:document.getElementById('lightbox-close'),
};


// ── Model Status ──────────────────────────────────────────────────────

async function fetchStatus() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    if (d.loaded) {
      els.statusDot.dataset.state  = 'ok';
      els.statusLabel.textContent  = `${d.experiment} · ${d.val_acc}% val acc`;
    } else {
      els.statusDot.dataset.state  = 'warn';
      els.statusLabel.textContent  = 'No model — run train.py first';
    }
  } catch {
    els.statusDot.dataset.state = 'err';
    els.statusLabel.textContent = 'Server not responding';
  }
}


// ── Class Atlas ───────────────────────────────────────────────────────

const CLASS_COLORS = [
  '#ff6060','#ff8c42',
  '#9090c8','#8080b8','#7070a8',
  '#4a9eff','#5cb4ff','#70c8ff',
  '#40d0a0','#30b888',
];

async function fetchClasses() {
  try {
    const r = await fetch('/api/classes');
    classes = await r.json();
    renderAtlas(classes, -1);
  } catch {
    // Atlas will remain empty; not critical
  }
}

function renderAtlas(classList, highlightId) {
  els.atlasGrid.innerHTML = '';
  for (const c of classList) {
    const card = document.createElement('div');
    card.className = 'atlas-card' + (c.id === highlightId ? ' highlighted' : '');
    card.setAttribute('role', 'listitem');
    card.innerHTML = `
      <span class="atlas-card-num">${String(c.id).padStart(2,'0')}</span>
      <div class="atlas-card-dot" style="background:${CLASS_COLORS[c.id]}"></div>
      <span class="atlas-card-name">${c.name}</span>
      <span class="atlas-card-desc">${c.description}</span>
    `;
    els.atlasGrid.appendChild(card);
  }
}


// ── Model Performance ─────────────────────────────────────────────────

const PLOT_KINDS = [
  { key: 'curves',    label: 'Training Curves' },
  { key: 'confusion', label: 'Confusion Matrix' },
  { key: 'auc',       label: 'Per-Class AUC' },
];

let experiments = [];

async function fetchExperiments() {
  try {
    const r = await fetch('/api/experiments');
    experiments = await r.json();
    if (!experiments.length) return;
    renderPerfCards(experiments);

    els.perfViewer.hidden = false;
    renderPerfTabs(experiments);
    // Default to the best experiment (or the first)
    const best = experiments.find(e => e.best) || experiments[0];
    selectExperiment(best.id);
  } catch {
    // Performance section stays hidden; not critical
  }
}

function renderPerfCards(exps) {
  els.perfCards.innerHTML = '';
  for (const e of exps) {
    const card = document.createElement('div');
    card.className = 'perf-card' + (e.best ? ' is-best' : '');
    card.setAttribute('role', 'listitem');
    card.innerHTML = `
      <div class="perf-card-top">
        <div>
          <div class="perf-card-name">${e.name}</div>
          <div class="perf-card-subtitle">${e.subtitle}</div>
        </div>
        ${e.best ? '<span class="perf-best-tag">BEST</span>' : ''}
      </div>
      <div class="perf-metrics">
        <div class="perf-metric">
          <span class="perf-metric-val">${e.test_acc.toFixed(1)}%</span>
          <span class="perf-metric-label">Test Acc</span>
        </div>
        <div class="perf-metric">
          <span class="perf-metric-val">${e.macro_auc.toFixed(3)}</span>
          <span class="perf-metric-label">Macro AUC</span>
        </div>
      </div>
      <div class="perf-trainable">Trainable params: <b>${e.trainable}</b></div>
    `;
    // Clicking a card jumps the gallery to that experiment
    card.addEventListener('click', () => selectExperiment(e.id));
    els.perfCards.appendChild(card);
  }
}

function renderPerfTabs(exps) {
  els.perfTabs.innerHTML = '';
  for (const e of exps) {
    const tab = document.createElement('button');
    tab.className = 'perf-tab';
    tab.dataset.exp = e.id;
    tab.setAttribute('role', 'tab');
    tab.textContent = e.name;
    tab.addEventListener('click', () => selectExperiment(e.id));
    els.perfTabs.appendChild(tab);
  }
}

function selectExperiment(expId) {
  const exp = experiments.find(e => e.id === expId);
  if (!exp) return;

  els.perfTabs.querySelectorAll('.perf-tab').forEach(t => {
    t.classList.toggle('active', t.dataset.exp === expId);
    t.setAttribute('aria-selected', t.dataset.exp === expId);
  });

  els.perfGallery.innerHTML = '';
  for (const kind of PLOT_KINDS) {
    const src = exp.plots[kind.key];
    if (src) {
      const fig = document.createElement('figure');
      fig.className = 'perf-figure';
      fig.innerHTML = `
        <img src="${src}" alt="${exp.name} — ${kind.label}" loading="lazy">
        <figcaption class="perf-figure-cap">${kind.label}</figcaption>
      `;
      fig.addEventListener('click', () => openLightbox(src, `${exp.name} — ${kind.label}`));
      els.perfGallery.appendChild(fig);
    } else {
      const missing = document.createElement('div');
      missing.className = 'perf-figure-missing';
      missing.textContent = `${kind.label} — not available`;
      els.perfGallery.appendChild(missing);
    }
  }
}

// Lightbox
function openLightbox(src, caption) {
  els.lightboxImg.src = src;
  els.lightboxImg.alt = caption;
  els.lightboxCap.textContent = caption;
  els.lightbox.hidden = false;
}
function closeLightbox() {
  els.lightbox.hidden = true;
  els.lightboxImg.src = '';
}
els.lightboxClose.addEventListener('click', closeLightbox);
els.lightbox.addEventListener('click', (e) => {
  if (e.target === els.lightbox) closeLightbox();
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !els.lightbox.hidden) closeLightbox();
});


// ── File Handling ─────────────────────────────────────────────────────

function setFile(file) {
  if (!file || !file.type.startsWith('image/')) return;
  selectedFile = file;

  const url = URL.createObjectURL(file);
  els.previewImg.src = url;
  els.previewFile.textContent = file.name;

  // Read actual dimensions
  const img = new Image();
  img.onload = () => {
    els.previewDims.textContent = `${img.naturalWidth} × ${img.naturalHeight} px`;
    URL.revokeObjectURL(url);
  };
  img.src = url;

  els.dzIdle.hidden    = true;
  els.dzPreview.hidden = false;
  els.clearBtn.disabled    = false;
  els.classifyBtn.disabled = false;

  setResultsState('empty');
}

function clearFile() {
  selectedFile = null;
  els.previewImg.src = '';
  els.dzIdle.hidden    = false;
  els.dzPreview.hidden = true;
  els.clearBtn.disabled    = true;
  els.classifyBtn.disabled = true;
  setResultsState('empty');
  renderAtlas(classes, -1);
}


// ── Drop Zone ─────────────────────────────────────────────────────────

els.dropZone.addEventListener('click', (e) => {
  if (e.target.closest('.dz-browse')) return; // label handles it
  els.fileInput.click();
});

els.dropZone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    els.fileInput.click();
  }
});

els.dropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  els.dropZone.classList.add('drag-over');
});

els.dropZone.addEventListener('dragleave', (e) => {
  if (!els.dropZone.contains(e.relatedTarget)) {
    els.dropZone.classList.remove('drag-over');
  }
});

els.dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  els.dropZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) setFile(file);
});

els.fileInput.addEventListener('change', () => {
  if (els.fileInput.files[0]) setFile(els.fileInput.files[0]);
  els.fileInput.value = '';   // allow re-selecting same file
});

els.clearBtn.addEventListener('click', clearFile);


// ── Classify ─────────────────────────────────────────────────────────

els.classifyBtn.addEventListener('click', classify);

async function classify() {
  if (!selectedFile) return;

  els.classifyBtn.disabled = true;
  setResultsState('loading');

  const form = new FormData();
  form.append('image', selectedFile);

  try {
    const r = await fetch('/api/predict', { method: 'POST', body: form });
    const d = await r.json();

    if (!r.ok) {
      showError(d.error || 'Prediction failed.');
      return;
    }

    renderResults(d.predictions);
  } catch {
    showError('Could not reach the server. Is app.py running?');
  } finally {
    els.classifyBtn.disabled = false;
  }
}


// ── Results ───────────────────────────────────────────────────────────

function setResultsState(state) {
  els.stateEmpty.hidden   = state !== 'empty';
  els.stateLoading.hidden = state !== 'loading';
  els.stateResults.hidden = state !== 'results';
}

function showError(msg) {
  setResultsState('empty');
  els.els?.emptyLabel && (els.emptyLabel.textContent = msg);
  // Fall back: put the message in the empty label if we can reach it
  const label = document.querySelector('.empty-label');
  if (label) label.textContent = msg;
}

function renderResults(predictions) {
  const top = predictions[0];

  // Primary result
  els.resultName.textContent = top.class_name;
  els.resultConf.textContent = `${top.pct.toFixed(1)}%`;
  els.resultDesc.textContent = top.description;

  // Emission spectrum
  renderSpectrum(predictions);

  // Highlight atlas card
  renderAtlas(classes, top.class_id);

  setResultsState('results');
}

function renderSpectrum(predictions) {
  els.spectrum.innerHTML = '';

  // Sort by probability for rendering (already sorted by API)
  predictions.forEach((p, i) => {
    const row   = document.createElement('div');
    row.className = 'emission-row' + (i === 0 ? ' is-top' : '');
    row.setAttribute('role', 'listitem');

    const label = document.createElement('span');
    label.className = 'em-label';
    label.textContent = p.class_name;
    label.title = p.class_name;

    const track = document.createElement('div');
    track.className = 'em-track';

    const bar = document.createElement('div');
    bar.className = 'em-bar';

    // Emission-line color: interpolate dim steel-blue → near-white based on probability
    const { color, glow } = emissionStyle(p.probability);
    bar.style.background  = color;
    bar.style.boxShadow   = `0 0 ${glow}px ${color}`;
    track.appendChild(bar);

    const pct = document.createElement('span');
    pct.className = 'em-pct';
    pct.textContent = `${p.pct.toFixed(1)}%`;

    row.append(label, track, pct);
    els.spectrum.appendChild(row);

    // Animate bar width with staggered delay
    requestAnimationFrame(() => {
      setTimeout(() => {
        bar.style.transform = `scaleX(${p.probability})`;
      }, 40 + i * 30);
    });
  });
}

function emissionStyle(prob) {
  // Low prob (≈0): dim steel blue #243a58
  // High prob (≈1): near-white #c8e0ff with strong glow
  const t = Math.pow(prob, 0.6);   // gamma curve — brighter at moderate values
  const r = Math.round(36  + (200 - 36)  * t);
  const g = Math.round(58  + (224 - 58)  * t);
  const b = Math.round(88  + (255 - 88)  * t);
  const glowPx = Math.round(2 + t * 14);
  return {
    color: `rgb(${r},${g},${b})`,
    glow:  glowPx,
  };
}


// ── Boot ──────────────────────────────────────────────────────────────

fetchStatus();
fetchClasses();
fetchExperiments();
