/* ================================================
   SubClear v3 — Premium app.js
   Python Flask backend with LaMa AI + Base64 Live Streaming
   ================================================ */

// ─── State ────────────────────────────────────────
const state = {
  file: null,
  mode: 'auto',       // 'auto' | 'soft' | 'hard'
  isDrawing: false,
  hasMask: false,
  startPoint: null,
  rectangles: [],
  processing: false,
  currentJobId: null,
  serverReady: false
};

// ─── DOM Refs ─────────────────────────────────────
const dropzone        = document.getElementById('dropzone');
const fileInput       = document.getElementById('file-input');
const fileInfoBar     = document.getElementById('file-info-bar');
const fileNameEl      = document.getElementById('file-name');
const fileSizeEl      = document.getElementById('file-size');
const modeCards       = document.querySelectorAll('.mode-card');
const hardcodeOptions = document.getElementById('hardcode-options');
const videoPreviewSection = document.getElementById('video-preview-section');
const previewVideo    = document.getElementById('preview-video');
const overlayCanvas   = document.getElementById('overlay-canvas');
const ctx             = overlayCanvas.getContext('2d');
const maskCanvas      = document.createElement('canvas'); // Offscreen solid mask
const maskCtx         = maskCanvas.getContext('2d');
const regionHint      = document.getElementById('region-hint');
const videoTools      = document.getElementById('video-tools');
const videoTimeline   = document.getElementById('video-timeline');
const timeDisplay     = document.getElementById('time-display');
const btnClearMask    = document.getElementById('btn-clear-mask');
const livePreviewCont = document.getElementById('live-preview-container');
const livePreviewImg  = document.getElementById('live-preview-img');
const btnProcess      = document.getElementById('btn-process');
const btnPreview      = document.getElementById('btn-preview');
const progressSection = document.getElementById('progress-section');
const progressFill    = document.getElementById('progress-fill');
const progressPct     = document.getElementById('progress-pct');
const progressLabel   = document.getElementById('progress-label');
const logBox          = document.getElementById('log-box');
const resultSection   = document.getElementById('result-section');
const resultTime      = document.getElementById('result-time');
const resultSizeBefore= document.getElementById('result-size-before');
const resultSizeAfter = document.getElementById('result-size-after');
const btnDownload     = document.getElementById('btn-download');
const btnReset        = document.getElementById('btn-reset');
const btnCancel       = document.getElementById('btn-cancel');
const serverBadge     = document.getElementById('server-badge');
const toastContainer  = document.getElementById('toast-container');

// ─── Server Status ────────────────────────────────
async function checkServer() {
  try {
    const res  = await fetch('/api/status');
    const data = await res.json();
    state.serverReady = data.ready;

    if (data.ready) {
      serverBadge.textContent = '● Server Ready';
      serverBadge.style.color = 'var(--accent-green)';
    } else {
      serverBadge.textContent = '⚠ ffmpeg/ffprobe missing';
      serverBadge.style.color = '#f59e0b';
    }

    const lamaCard  = document.getElementById('algo-lama');
    const lamaBadge = document.getElementById('lama-badge');
    const methodEl  = document.getElementById('inpaint-method');

    if (data.lama_available) {
      if (lamaBadge) lamaBadge.classList.add('ai-badge-ready');
      if (lamaCard)  lamaCard.setAttribute('title', '🤖 LaMa AI model loaded and ready!');
      if (methodEl)  methodEl.value = 'lama';
    } else {
      if (lamaCard) {
        lamaCard.classList.add('algo-disabled');
        lamaCard.setAttribute('title', '⚠ LaMa not installed (pip install iopaint)');
      }
      if (lamaBadge) lamaBadge.textContent = 'Unavailable';
      document.querySelectorAll('.algo-card').forEach(c => c.classList.remove('active'));
      const mpCard = document.querySelector('[data-method="multipass"]');
      if (mpCard) mpCard.classList.add('active');
      if (methodEl) methodEl.value = 'multipass';
    }
  } catch {
    serverBadge.textContent = '● Server OK';
    serverBadge.style.color = 'var(--accent-green)';
    state.serverReady = true;
  }
}

// ─── Drag & Drop ─────────────────────────────────
dropzone.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('dragover', e => { e.preventDefault(); dropzone.classList.add('drag-over'); });
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('drag-over'));
dropzone.addEventListener('drop', e => {
  e.preventDefault(); dropzone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});
fileInput.addEventListener('change', () => { if (fileInput.files[0]) handleFile(fileInput.files[0]); });

function handleFile(file) {
  if (!file.name.match(/\.(mp4|mkv|avi|mov|webm|ts|flv|m4v)$/i) && !file.type.startsWith('video/')) {
    toast('Please upload a valid video file', 'error'); return;
  }
  state.file = file;
  fileNameEl.textContent = file.name;
  fileSizeEl.textContent = formatBytes(file.size);
  fileInfoBar.style.display = 'flex';
  previewVideo.src = URL.createObjectURL(file);
  videoPreviewSection.style.display = 'block';
  
  clearMask();
  hideResult();
  
  btnProcess.disabled = false;
  btnPreview.disabled = false;
  log(`Loaded: ${file.name} (${formatBytes(file.size)})`, 'info');
}

// ─── Mode Selection ──────────────────────────────
modeCards.forEach(card => {
  card.addEventListener('click', () => {
    modeCards.forEach(c => c.classList.remove('active'));
    card.classList.add('active');
    state.mode = card.dataset.mode;
    hardcodeOptions.style.display = (state.mode === 'hard') ? 'block' : 'none';
    videoTools.style.display = (state.mode === 'hard' && state.file) ? 'flex' : 'none';
    regionHint.style.display = (state.mode === 'hard' && state.file && !state.hasMask) ? 'block' : 'none';
  });
});

// ─── Canvas Brush Drawing & Timeline ────────────────────────
previewVideo.addEventListener('loadedmetadata', initCanvases);
window.addEventListener('resize', () => { if (state.file) initCanvases(false); });

function initCanvases(resetMask = true) {
  const w = previewVideo.videoWidth || previewVideo.clientWidth;
  const h = previewVideo.videoHeight || previewVideo.clientHeight;
  
  overlayCanvas.width = w;
  overlayCanvas.height = h;
  
  if (resetMask) {
    maskCanvas.width = w;
    maskCanvas.height = h;
    maskCtx.fillStyle = '#000000';
    maskCtx.fillRect(0, 0, w, h);
    state.hasMask = false;
    state.rectangles = [];
    
    if (state.mode === 'hard') {
      videoTools.style.display = 'flex';
      regionHint.style.display = 'block';
    }
  }
}

// Timeline Logic
previewVideo.addEventListener('timeupdate', () => {
  if (!previewVideo.duration) return;
  const pct = (previewVideo.currentTime / previewVideo.duration) * 100;
  videoTimeline.value = pct;
  const cur = formatTime(previewVideo.currentTime);
  const tot = formatTime(previewVideo.duration);
  timeDisplay.textContent = `${cur} / ${tot}`;
});

videoTimeline.addEventListener('input', (e) => {
  if (!previewVideo.duration) return;
  previewVideo.currentTime = (e.target.value / 100) * previewVideo.duration;
});

function formatTime(s) {
  const m = Math.floor(s / 60);
  const ms = Math.floor(s % 60).toString().padStart(2, '0');
  return `${m}:${ms}`;
}

// Brush Logic
overlayCanvas.addEventListener('mousedown', startDraw);
overlayCanvas.addEventListener('mousemove', draw);
window.addEventListener('mouseup', endDraw);
overlayCanvas.addEventListener('touchstart', (e) => { e.preventDefault(); startDraw(e.touches[0]); });
overlayCanvas.addEventListener('touchmove', (e) => { e.preventDefault(); draw(e.touches[0]); });
window.addEventListener('touchend', endDraw);

function canvasPoint(e) {
  const rect = overlayCanvas.getBoundingClientRect();
  const vw = overlayCanvas.width;
  const vh = overlayCanvas.height;
  
  const canvasRatio = rect.width / rect.height;
  const videoRatio = vw / vh;
  
  let drawW, drawH, curX = 0, curY = 0;
  
  if (canvasRatio > videoRatio) {
    drawH = rect.height;
    drawW = drawH * videoRatio;
    curX = (rect.width - drawW) / 2;
  } else {
    drawW = rect.width;
    drawH = drawW / videoRatio;
    curY = (rect.height - drawH) / 2;
  }
  
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  
  return {
    x: ((x - curX) / drawW) * vw,
    y: ((y - curY) / drawH) * vh
  };
}

function startDraw(e) {
  if (state.mode !== 'hard') return;
  state.isDrawing = true;
  state.startPoint = canvasPoint(e);
  regionHint.style.display = 'none';
}

function draw(e) {
  if (!state.isDrawing) return;
  const pt = canvasPoint(e);
  
  const x = Math.min(state.startPoint.x, pt.x);
  const y = Math.min(state.startPoint.y, pt.y);
  const w = Math.abs(pt.x - state.startPoint.x);
  const h = Math.abs(pt.y - state.startPoint.y);

  redrawOverlay();

  // Visual Overlay (Green Rectangle)
  ctx.strokeStyle = 'rgba(68, 214, 44, 0.9)';
  ctx.lineWidth = 2;
  ctx.setLineDash([5, 5]);
  ctx.strokeRect(x, y, w, h);
  ctx.fillStyle = 'rgba(68, 214, 44, 0.2)';
  ctx.fillRect(x, y, w, h);
  ctx.setLineDash([]);
}

function redrawOverlay() {
  ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  state.rectangles.forEach(r => {
    ctx.strokeStyle = 'rgba(68, 214, 44, 0.7)';
    ctx.lineWidth = 2;
    ctx.strokeRect(r.x, r.y, r.w, r.h);
    ctx.fillStyle = 'rgba(68, 214, 44, 0.15)';
    ctx.fillRect(r.x, r.y, r.w, r.h);
  });
}

function endDraw(e) {
  if (!state.isDrawing) return;
  state.isDrawing = false;
  
  const pt = e ? canvasPoint(e) : null;
  if (!pt) return;
  
  const x = Math.min(state.startPoint.x, pt.x);
  const y = Math.min(state.startPoint.y, pt.y);
  const w = Math.abs(pt.x - state.startPoint.x);
  const h = Math.abs(pt.y - state.startPoint.y);
  
  if (w > 5 && h > 5) {
    state.rectangles.push({x, y, w, h});
    state.hasMask = true;
    
    // Actual Mask (White on Black)
    maskCtx.fillStyle = '#FFFFFF';
    maskCtx.fillRect(x, y, w, h);
  }
  
  redrawOverlay();
}

btnClearMask.addEventListener('click', clearMask);
function clearMask() {
  state.rectangles = [];
  ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  if (maskCanvas.width) {
    maskCtx.fillStyle = '#000000';
    maskCtx.fillRect(0, 0, maskCanvas.width, maskCanvas.height);
  }
  state.hasMask = false;
  if (state.mode === 'hard' && state.file) regionHint.style.display = 'block';
}

// ─── Processing ───────────────────────────────────
btnProcess.addEventListener('click', () => startProcessing(false));
btnPreview.addEventListener('click', () => startProcessing(true));

async function startProcessing(previewOnly) {
  if (!state.file) { toast('Upload a video first', 'error'); return; }
  if (state.processing) return;

  const mode = resolveMode();
  if (mode === 'hard' && !state.hasMask) {
    toast('Please draw a mask over the subtitles first', 'error'); return;
  }

  state.processing = true;
  btnProcess.disabled = true;
  btnPreview.disabled = true;
  btnProcess.innerHTML = previewOnly ? '✨ Remove Subtitles' : '<span class="spinner"></span> Processing...';
  btnPreview.innerHTML = previewOnly ? '<span class="spinner"></span> Previewing...' : '🔍 Preview 5s';
  progressSection.style.display = 'block';
  livePreviewCont.style.display = 'none'; // hide until frames start arriving
  btnCancel.style.display = 'block';
  btnCancel.disabled = false;
  btnCancel.innerHTML = '🛑 Stop Processing';
  hideResult();
  setProgress(0);
  clearLog();

  const method = document.getElementById('inpaint-method')?.value || 'multipass';
  const radius = document.getElementById('inpaint-radius')?.value || '7';
  const crf    = document.getElementById('quality-crf')?.value || '18';

  const params = {
    mode,
    method,
    radius: parseInt(radius),
    crf: parseInt(crf),
    preview_secs: previewOnly ? 10 : null
  };
  
  if (mode === 'hard' && state.hasMask) {
    // Inject the raw base64 string directly into params for the Python backend
    params.mask_base64 = maskCanvas.toDataURL('image/png');
  }

  log(`Starting ${previewOnly ? '10-second preview' : 'full video'} processing...`, 'info');
  log(`Mode: ${mode} | Method: ${method} | CRF: ${crf}`, 'info');

  const startTime = Date.now();

  try {
    progressLabel.textContent = 'Uploading video & mask...';
    log('Uploading data to server...', 'info');
    
    const formData = new FormData();
    formData.append('video', state.file);
    formData.append('params', JSON.stringify(params));

    const res = await fetch('/api/process', { method: 'POST', body: formData });
    if (!res.ok) throw new Error(`Upload failed: ${res.status}`);
    const { job_id } = await res.json();
    state.currentJobId = job_id;
    log(`Job started: ${job_id.slice(0,8)}`, 'info');

    // Stream progress via SSE
    await streamProgress(job_id);

    const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
    showResult(job_id, elapsed, previewOnly);
    toast(previewOnly ? '🔍 Preview ready!' : '🎉 Done! Download your video.', 'success');

  } catch (err) {
    log('Error: ' + err.message, 'error');
    toast('Processing failed: ' + err.message, 'error');
  } finally {
    state.processing = false;
    btnProcess.disabled = false;
    btnPreview.disabled = false;
    btnProcess.innerHTML = '✨ Remove Subtitles';
    btnPreview.innerHTML = '🔍 Preview 5s';
    btnCancel.style.display = 'none';
  }
}

btnCancel.addEventListener('click', async () => {
  if (!state.currentJobId) return;
  try {
    btnCancel.disabled = true;
    btnCancel.innerHTML = '<span class="spinner" style="width:10px;height:10px;"></span> Stopping...';
    await fetch('/api/cancel/' + state.currentJobId, { method: 'POST' });
    toast('Cancelling job...', 'info');
  } catch (e) {
    console.error(e);
  }
});

function streamProgress(jobId) {
  return new Promise((resolve, reject) => {
    const es = new EventSource(`/api/progress/${jobId}`);
    es.onmessage = e => {
      const data = JSON.parse(e.data);
      setProgress(data.progress || 0);
      if (data.status) {
        progressLabel.textContent = data.status;
        log(data.status);
      }
      if (data.last_frame) {
        livePreviewCont.style.display = 'block';
        livePreviewImg.src = 'data:image/jpeg;base64,' + data.last_frame;
        livePreviewImg.style.opacity = 1;
      }
      if (data.done) {
        es.close();
        if (data.status === 'Cancelled by user.') {
           toast('Job cancelled successfully.', 'info');
           reject(new Error('Cancelled by user'));
        }
        else if (data.error) reject(new Error(data.error));
        else resolve();
      }
    };
    es.onerror = err => { es.close(); reject(new Error('Connection lost')); };
  });
}

function resolveMode() {
  if (state.mode === 'auto') return state.hasMask ? 'hard' : 'soft';
  return state.mode;
}

function setProgress(pct) {
  progressFill.style.width = Math.min(pct, 100) + '%';
  progressPct.textContent = Math.round(pct) + '%';
}

// ─── Result ───────────────────────────────────────
function showResult(jobId, elapsed, previewOnly) {
  resultSection.style.display = 'block';
  resultTime.textContent = elapsed + 's';
  resultSizeBefore.textContent = previewOnly ? '10s clip' : formatBytes(state.file.size);
  resultSizeAfter.textContent = '—';

  document.querySelector('.result-title').textContent = previewOnly ? 'Preview Ready!' : 'Subtitles Removed!';
  document.querySelector('.result-subtitle').textContent = previewOnly
    ? 'Check the result. Adjust region/settings then preview again, or process the full video.'
    : 'Download your clean video below.';

  const videoContainer = document.getElementById('result-video-container');
  const resultVideoEl  = document.getElementById('result-video');
  const resultBadge    = document.getElementById('result-badge');
  const downloadUrl    = `/api/download/${jobId}`;
  
  resultVideoEl.src = downloadUrl;
  videoContainer.style.display = 'block';
  resultBadge.textContent = previewOnly ? '🔍 Preview (10s)' : '✅ Full Output';
  resultBadge.style.background = previewOnly ? 'rgba(124,58,237,0.4)' : 'rgba(16,185,129,0.3)';

  btnDownload.textContent = previewOnly ? '⬇️ Download Preview' : '⬇️ Download Full Video';
  btnDownload.onclick = () => {
    const a = document.createElement('a');
    a.href = downloadUrl;
    a.download = state.file.name.replace(/\.[^.]+$/, (previewOnly ? '_preview10s' : '_nosubs') + '.mp4');
    a.click();
    toast('⬇️ Download started!', 'success');
  };
}

function hideResult() {
  resultSection.style.display = 'none';
  const vc = document.getElementById('result-video-container');
  if (vc) vc.style.display = 'none';
}

btnReset.addEventListener('click', () => location.reload());

// ─── Log ──────────────────────────────────────────
function log(msg, type='') {
  const line = document.createElement('div');
  line.className = 'log-line ' + type;
  line.textContent = msg;
  logBox.appendChild(line);
  logBox.scrollTop = logBox.scrollHeight;
}
function clearLog() { logBox.innerHTML = ''; }

// ─── Toast ────────────────────────────────────────
function toast(msg, type='info') {
  const icons = {success:'✅', error:'❌', info:'ℹ️'};
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.innerHTML = `<span>${icons[type]}</span><span>${msg}</span>`;
  toastContainer.appendChild(el);
  setTimeout(() => el.remove(), 4500);
}

// ─── Utilities ────────────────────────────────────
function formatBytes(b) {
  if (b < 1024) return b + ' B';
  if (b < 1048576) return (b/1024).toFixed(1) + ' KB';
  return (b/1048576).toFixed(1) + ' MB';
}

// ─── Boot ─────────────────────────────────────────
checkServer();
