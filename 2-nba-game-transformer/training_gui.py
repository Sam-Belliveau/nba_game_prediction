"""Live training dashboard — browser-based, zero native dependencies.

Spins up a tiny HTTP server on localhost and opens the browser.
The HTML page uses Chart.js (CDN) and polls a JSON endpoint for updates.

Usage from train_base.py:
    gui = TrainingGUI(total_epochs=50, batches_per_epoch=120)
    gui.on_batch_end(epoch, batch_idx, total_batches, loss_dict, lr)
    gui.on_epoch_end(epoch, train_loss, val_loss, epoch_time)
    gui.close()

Safe to close the browser tab — training continues unaffected.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Any

logger = logging.getLogger(__name__)

_PORT_RANGE = range(8765, 8785)  # Try up to 20 ports


# ─── Shared state (written by training thread, read by HTTP thread) ──────────


class _DashboardState:
    """Thread-safe container for the latest training metrics."""

    def __init__(self, total_epochs: int, batches_per_epoch: int) -> None:
        self.total_epochs = total_epochs
        self.batches_per_epoch = batches_per_epoch
        self.lock = threading.Lock()

        # Accumulated series
        self.train_steps: list[int] = []
        self.train_losses: list[float] = []
        self.val_steps: list[int] = []
        self.val_losses: list[float] = []
        self.global_step = 0

        # Per-task raw loss histories: {task_name: [values]}
        self.task_histories: dict[str, list[float]] = {}
        # Per-task EMA histories: {task_name: [ema_values]} (snapshot at each log step)
        self.task_ema_histories: dict[str, list[float]] = {}
        # Current loss EMA (squared) snapshot for normalization + stats display
        self.loss_ema: dict[str, float] = {}

        # Latest snapshot
        self.epoch = 0
        self.batch = 0
        self.total_batches = 0
        self.lr = 0.0
        self.loss_dict: dict[str, float] = {}
        self.epoch_time = 0.0
        self.last_train_loss = 0.0
        self.last_val_loss = 0.0
        self.epoch_start = time.monotonic()

        # Batch timing (EMA smoothed)
        self._last_batch_time: float = 0.0
        self.batch_time_ema: float = 0.0  # seconds per batch
        self._batch_time_ema_decay: float = 0.95

    def to_json(self) -> str:
        with self.lock:
            return json.dumps(
                {
                    "totalEpochs": self.total_epochs,
                    "batchesPerEpoch": self.batches_per_epoch,
                    "epoch": self.epoch,
                    "batch": self.batch,
                    "totalBatches": self.total_batches,
                    "lr": self.lr,
                    "lossDict": self.loss_dict,
                    "trainSteps": self.train_steps,
                    "trainLosses": self.train_losses,
                    "valSteps": self.val_steps,
                    "valLosses": self.val_losses,
                    "taskHistories": self.task_histories,
                    "taskEmaHistories": self.task_ema_histories,
                    "lossEma": self.loss_ema,
                    "epochTime": self.epoch_time,
                    "lastTrainLoss": self.last_train_loss,
                    "lastValLoss": self.last_val_loss,
                    "elapsed": time.monotonic() - self.epoch_start,
                    "batchTimeEma": self.batch_time_ema,
                }
            )


# ─── HTTP handler factory ───────────────────────────────────────────────────


def _make_handler(state: _DashboardState) -> type[BaseHTTPRequestHandler]:
    """Create a handler class with `state` baked in via closure."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/data":
                body = state.to_json().encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif self.path in ("/", "/index.html"):
                body = _HTML_PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def log_message(self, format: str, *args: Any) -> None:
            pass  # Silence HTTP access logs

    return Handler


# ─── Public API ──────────────────────────────────────────────────────────────


class TrainingGUI:
    """Non-blocking web-based training dashboard."""

    def __init__(self, total_epochs: int, batches_per_epoch: int) -> None:
        self._state = _DashboardState(total_epochs, batches_per_epoch)
        self._closed = False
        self._server: HTTPServer | None = None

        handler_cls = _make_handler(self._state)

        for port in _PORT_RANGE:
            try:
                self._server = HTTPServer(("0.0.0.0", port), handler_cls)
                break
            except OSError:
                continue

        if self._server is None:
            raise RuntimeError(
                f"Could not bind to any port in {_PORT_RANGE.start}-{_PORT_RANGE.stop}"
            )

        self._port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

        url = f"http://127.0.0.1:{self._port}"
        logger.info("Training dashboard: %s", url)
        webbrowser.open(url)

    def on_progress(
        self,
        epoch: int,
        batch_idx: int,
        total_batches: int,
    ) -> None:
        """Lightweight progress-only update — called every batch."""
        if self._closed:
            return
        now = time.monotonic()
        with self._state.lock:
            epoch_changed = epoch != self._state.epoch
            if epoch_changed:
                self._state.epoch = epoch
                self._state.epoch_start = now
            self._state.batch = batch_idx
            self._state.total_batches = total_batches

            # Update batch time EMA (skip on first batch / epoch transition)
            prev = self._state._last_batch_time
            if prev > 0 and not epoch_changed:
                dt = now - prev
                if dt > 0:
                    if self._state.batch_time_ema <= 0:
                        self._state.batch_time_ema = dt
                    else:
                        d = self._state._batch_time_ema_decay
                        self._state.batch_time_ema = (
                            d * self._state.batch_time_ema + (1 - d) * dt
                        )
            self._state._last_batch_time = now

    def on_batch_end(
        self,
        epoch: int,
        batch_idx: int,
        total_batches: int,
        loss_dict: dict[str, float] | None,
        lr: float,
        loss_ema: dict[str, float] | None = None,
    ) -> None:
        if self._closed:
            return
        with self._state.lock:
            self._state.batch = batch_idx
            self._state.total_batches = total_batches
            self._state.lr = lr
            self._state.global_step += 1
            if loss_dict:
                self._state.loss_dict = dict(loss_dict)
                if "total" in loss_dict:
                    self._state.train_steps.append(self._state.global_step)
                    self._state.train_losses.append(loss_dict["total"])
                # Store raw per-task losses (normalized at display time by current EMA)
                for name, raw_val in loss_dict.items():
                    if name == "total":
                        continue
                    if name not in self._state.task_histories:
                        self._state.task_histories[name] = []
                    self._state.task_histories[name].append(raw_val)
                # Snapshot current per-task EMA values for the smoothed history
                if loss_ema:
                    for name, ema_sq in loss_ema.items():
                        if name not in self._state.task_ema_histories:
                            self._state.task_ema_histories[name] = []
                        self._state.task_ema_histories[name].append(ema_sq)
                    self._state.loss_ema = dict(loss_ema)

    def on_epoch_end(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        epoch_time: float,
    ) -> None:
        if self._closed:
            return
        with self._state.lock:
            step = self._state.global_step if self._state.global_step > 0 else 1
            self._state.val_steps.append(step)
            self._state.val_losses.append(val_loss)
            self._state.epoch_time = epoch_time
            self._state.last_train_loss = train_loss
            self._state.last_val_loss = val_loss

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._server:
            self._server.shutdown()


# ─── HTML dashboard (single-page, self-contained) ───────────────────────────

_HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NBA Transformer — Training</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4/dist/chart.umd.min.js"></script>
<style>
  :root {
    --bg: #1e1e2e; --surface: #282a3a; --surface2: #313244;
    --text: #cdd6f4; --subtext: #a6adc8; --accent: #89b4fa;
    --green: #a6e3a1; --peach: #fab387; --red: #f38ba8;
    --mauve: #cba6f7;
  }
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    font-family: 'SF Mono', 'Menlo', 'Consolas', monospace;
    background: var(--bg); color: var(--text);
    min-height: 100vh; padding: 20px;
  }
  h1 {
    font-size: 18px; font-weight: 700; margin-bottom: 16px;
    color: var(--accent); letter-spacing: 0.5px;
  }
  .chart-container {
    background: var(--surface); border-radius: 12px;
    padding: 16px; margin-bottom: 16px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.3);
  }
  .chart-container h2 {
    font-size: 13px; color: var(--subtext); margin-bottom: 8px;
    font-weight: 600; letter-spacing: 0.5px;
  }
  .info-grid {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr 1fr;
    gap: 12px; margin-bottom: 16px;
  }
  .info-card {
    background: var(--surface); border-radius: 10px;
    padding: 14px 16px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.2);
  }
  .info-card .label {
    font-size: 11px; color: var(--subtext); text-transform: uppercase;
    letter-spacing: 1px; margin-bottom: 6px;
  }
  .info-card .value {
    font-size: 20px; font-weight: 700;
  }
  .progress-outer {
    background: var(--surface2); border-radius: 6px;
    height: 22px; overflow: hidden; position: relative;
    margin-top: 8px;
  }
  .progress-inner {
    background: linear-gradient(90deg, var(--accent), var(--mauve));
    height: 100%; border-radius: 6px;
    transition: width 0.3s ease;
  }
  .progress-text {
    position: absolute; top: 0; left: 0; right: 0; bottom: 0;
    display: flex; align-items: center; justify-content: center;
    font-size: 11px; font-weight: 600; color: var(--text);
  }
  .tasks-section {
    background: var(--surface); border-radius: 10px;
    padding: 14px 16px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.2);
  }
  .tasks-section .label {
    font-size: 11px; color: var(--subtext); text-transform: uppercase;
    letter-spacing: 1px; margin-bottom: 10px;
  }
  .task-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
    gap: 6px;
  }
  .task-item {
    display: flex; justify-content: space-between; gap: 12px;
    font-size: 12px; padding: 6px 10px;
    background: var(--surface2); border-radius: 4px;
  }
  .task-item .name { color: var(--subtext); min-width: 120px; }
  .task-item .val  { color: var(--text); font-weight: 600; font-variant-numeric: tabular-nums; }

  .epoch-summary {
    margin-top: 12px; font-size: 12px; color: var(--green);
    text-align: center; min-height: 16px;
  }
  @media (max-width: 700px) {
    .info-grid { grid-template-columns: 1fr 1fr; }
  }
</style>
</head>
<body>

<h1>NBA Transformer — Training Dashboard</h1>

<div class="info-grid">
  <div class="info-card">
    <div class="label">Epoch</div>
    <div class="value" id="epoch">—</div>
  </div>
  <div class="info-card">
    <div class="label">Learning Rate</div>
    <div class="value" style="color:var(--green)" id="lr">—</div>
  </div>
  <div class="info-card">
    <div class="label">Total Loss</div>
    <div class="value" style="color:var(--peach)" id="total-loss">—</div>
  </div>
  <div class="info-card">
    <div class="label">Elapsed</div>
    <div class="value" style="color:var(--mauve)" id="elapsed">—</div>
  </div>
</div>

<div class="info-grid" style="grid-template-columns: 1fr 1fr; margin-bottom:16px">
  <div class="info-card">
    <div class="label">Batch Progress</div>
    <div class="progress-outer">
      <div class="progress-inner" id="prog-bar" style="width:0%"></div>
      <div class="progress-text" id="prog-text">0 / 0</div>
    </div>
  </div>
  <div class="info-card">
    <div class="label">Timing</div>
    <div style="display:flex; gap: 24px; margin-top: 4px">
      <div>
        <span style="font-size:11px; color:var(--subtext)">Batch: </span>
        <span id="batch-time" style="font-size:16px; font-weight:700; color:var(--green)">—</span>
      </div>
      <div>
        <span style="font-size:11px; color:var(--subtext)">ETA: </span>
        <span id="eta" style="font-size:16px; font-weight:700; color:var(--peach)">—</span>
      </div>
    </div>
  </div>
</div>

<div class="chart-container">
  <h2>Per-Task Smoothed Loss (EMA / current RMS EMA)</h2>
  <canvas id="taskChart" height="110"></canvas>
</div>

<div class="chart-container">
  <h2>Total Weighted Loss / Current EMA (train + val)</h2>
  <canvas id="totalChart" height="70"></canvas>
</div>

<div class="tasks-section">
  <div class="label">Per-Task Raw Losses (current step)</div>
  <div class="task-grid" id="task-grid"></div>
</div>

<div class="epoch-summary" id="epoch-summary"></div>

<script>
// ── Per-task colours by category ──
const TASK_COLORS = {
  cos_clock:        '#89b4fa',  // blue
  ce_pts_diff:      '#f38ba8',  // red
  ce_pts:           '#fab387',  // peach
  ce_action:        '#a6e3a1',  // green
  ce_player:        '#94e2d5',  // teal
  ce_team:          '#f5c2e7',  // pink
  aux_next_scorer:  '#cba6f7',  // mauve
  aux_score_delta:  '#f9e2af',  // yellow
  aux_final_margin: '#eba0ac',  // maroon
};
function colorFor(name) {
  return TASK_COLORS[name] || '#cdd6f4';
}

// ── Per-task chart ──
const taskCtx = document.getElementById('taskChart').getContext('2d');
const taskChart = new Chart(taskCtx, {
  type: 'line',
  data: { datasets: [] },
  options: {
    responsive: true,
    animation: { duration: 0 },
    interaction: { intersect: false, mode: 'nearest' },
    plugins: {
      legend: {
        position: 'right',
        labels: { color: '#cdd6f4', font: { family: 'monospace', size: 10 },
                  boxWidth: 12, padding: 8 },
      },
    },
    scales: {
      x: {
        type: 'linear',
        title: { display: true, text: 'Training Step', color: '#a6adc8', font: { size: 10 } },
        ticks: { color: '#a6adc8', font: { size: 9 } },
        grid: { color: 'rgba(166,173,200,0.08)' },
      },
      y: {
        title: { display: true, text: 'Normalized Loss', color: '#a6adc8', font: { size: 10 } },
        ticks: { color: '#a6adc8', font: { size: 9 } },
        grid: { color: 'rgba(166,173,200,0.08)' },
      },
    },
  },
});

// ── Total loss chart ──
const totalCtx = document.getElementById('totalChart').getContext('2d');
const totalChart = new Chart(totalCtx, {
  type: 'line',
  data: {
    datasets: [
      {
        label: 'Train',
        data: [],
        borderColor: '#89b4fa',
        backgroundColor: 'rgba(137,180,250,0.08)',
        borderWidth: 1.5,
        pointRadius: 0,
        fill: true,
        tension: 0.3,
      },
      {
        label: 'Val',
        data: [],
        borderColor: '#fab387',
        borderWidth: 2.5,
        pointRadius: 5,
        pointBackgroundColor: '#fab387',
        borderDash: [6, 3],
        fill: false,
      },
    ],
  },
  options: {
    responsive: true,
    animation: { duration: 0 },
    interaction: { intersect: false, mode: 'index' },
    plugins: {
      legend: { labels: { color: '#cdd6f4', font: { family: 'monospace', size: 10 } } },
    },
    scales: {
      x: {
        type: 'linear',
        title: { display: true, text: 'Training Step', color: '#a6adc8', font: { size: 10 } },
        ticks: { color: '#a6adc8', font: { size: 9 } },
        grid: { color: 'rgba(166,173,200,0.08)' },
      },
      y: {
        title: { display: true, text: 'Loss / Current EMA', color: '#a6adc8', font: { size: 10 } },
        ticks: { color: '#a6adc8', font: { size: 9 } },
        grid: { color: 'rgba(166,173,200,0.08)' },
      },
    },
  },
});

// Track known task names so we create datasets once
const knownTasks = new Set();

async function poll() {
  try {
    const r = await fetch('/data');
    const d = await r.json();

    // Info cards
    document.getElementById('epoch').textContent =
      d.epoch > 0 ? `${d.epoch} / ${d.totalEpochs}` : '—';
    document.getElementById('lr').textContent =
      d.lr ? d.lr.toExponential(2) : '—';
    document.getElementById('total-loss').textContent =
      d.lossDict.total != null ? d.lossDict.total.toFixed(4) : '—';
    const mins = Math.floor(d.elapsed / 60);
    const secs = Math.floor(d.elapsed % 60);
    document.getElementById('elapsed').textContent =
      d.epoch > 0 ? `${mins}m ${secs}s` : '—';

    // Progress bar
    const frac = d.totalBatches > 0 ? d.batch / d.totalBatches : 0;
    document.getElementById('prog-bar').style.width = (frac * 100) + '%';
    document.getElementById('prog-text').textContent =
      `${d.batch} / ${d.totalBatches}  (${(frac*100).toFixed(0)}%)`;

    // Batch timing & ETA
    const bt = d.batchTimeEma;
    if (bt && bt > 0) {
      document.getElementById('batch-time').textContent =
        bt >= 1 ? bt.toFixed(2) + 's' : (bt * 1000).toFixed(0) + 'ms';
      // ETA: remaining batches this epoch + remaining full epochs
      const batchesLeft = Math.max(0, d.totalBatches - d.batch);
      const epochsLeft = Math.max(0, d.totalEpochs - d.epoch);
      const totalBatchesLeft = batchesLeft + epochsLeft * d.batchesPerEpoch;
      const etaSec = totalBatchesLeft * bt;
      if (etaSec < 60) {
        document.getElementById('eta').textContent = Math.round(etaSec) + 's';
      } else if (etaSec < 3600) {
        const m = Math.floor(etaSec / 60);
        const s = Math.round(etaSec % 60);
        document.getElementById('eta').textContent = m + 'm ' + s + 's';
      } else {
        const h = Math.floor(etaSec / 3600);
        const m = Math.round((etaSec % 3600) / 60);
        document.getElementById('eta').textContent = h + 'h ' + m + 'm';
      }
    }

    // ── Per-task chart (plot EMA history / current RMS EMA) ──
    const teh = d.taskEmaHistories || {};
    const ema = d.lossEma || {};
    const steps = d.trainSteps || [];
    for (const [name, emaValues] of Object.entries(teh)) {
      if (!knownTasks.has(name)) {
        knownTasks.add(name);
        taskChart.data.datasets.push({
          label: name,
          data: [],
          borderColor: colorFor(name),
          borderWidth: 1.3,
          pointRadius: 0,
          tension: 0.3,
          fill: false,
        });
      }
      const ds = taskChart.data.datasets.find(ds => ds.label === name);
      if (ds) {
        // Normalize: sqrt(EMA(loss²) at each step) / sqrt(current EMA(loss²))
        const curEmaSq = ema[name];
        const curScale = (curEmaSq && curEmaSq > 0) ? Math.sqrt(curEmaSq) : 1;
        ds.data = emaValues.map((emaSq, i) => {
          const smoothed = (emaSq && emaSq > 0) ? Math.sqrt(emaSq) : 0;
          return {x: steps[i] || i, y: smoothed / curScale};
        });
      }
    }
    taskChart.update('none');

    // ── Total loss chart (normalize by current total EMA) ──
    // Compute a current scale from average of per-task scales (approximation)
    const lastTrainLoss = d.trainLosses.length > 0 ? d.trainLosses[d.trainLosses.length - 1] : 1;
    const currentScale = lastTrainLoss > 0 ? lastTrainLoss : 1;
    const trainPts = d.trainSteps.map((s, i) => ({x: s, y: d.trainLosses[i] / currentScale}));
    const valPts = d.valSteps.map((s, i) => ({x: s, y: d.valLosses[i] / currentScale}));
    totalChart.data.datasets[0].data = trainPts;
    totalChart.data.datasets[1].data = valPts;
    totalChart.update('none');

    // Task grid — sorted, showing both raw loss and RMS EMA
    const TASK_ORDER = ['cos_clock','ce_pts_diff','ce_pts','ce_action','ce_player','ce_team','aux_next_scorer','aux_score_delta','aux_final_margin'];
    const grid = document.getElementById('task-grid');
    grid.innerHTML = '';
    const sortedKeys = TASK_ORDER.filter(k => k in d.lossDict && k !== 'total');
    // Add any unknown tasks at the end
    for (const k of Object.keys(d.lossDict)) {
      if (k !== 'total' && !sortedKeys.includes(k)) sortedKeys.push(k);
    }
    for (const k of sortedKeys) {
      const v = d.lossDict[k];
      const emaSq = ema[k];
      const emaVal = (emaSq && emaSq > 0) ? Math.sqrt(emaSq) : null;
      const el = document.createElement('div');
      el.className = 'task-item';
      el.innerHTML = `<span class="name">${k}</span>`
        + `<span class="val">raw: ${v.toFixed(4)}</span>`
        + `<span class="val" style="color:var(--accent)">${emaVal ? 'ema: ' + emaVal.toFixed(4) : ''}</span>`;
      grid.appendChild(el);
    }

    // Epoch summary
    if (d.lastValLoss > 0) {
      document.getElementById('epoch-summary').textContent =
        `Last epoch — train: ${d.lastTrainLoss.toFixed(4)}  val: ${d.lastValLoss.toFixed(4)}  time: ${d.epochTime.toFixed(1)}s`;
    }
  } catch(e) {}
}

setInterval(poll, 1000);
poll();
</script>
</body>
</html>
"""
