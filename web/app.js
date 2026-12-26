const fileInput = document.getElementById('fileInput');
const dropzone = document.getElementById('dropzone');
const previewBox = document.getElementById('previewBox');
const videoPreview = document.getElementById('videoPreview');
const fileNameLabel = document.getElementById('fileNameLabel');
const fileSizeLabel = document.getElementById('fileSizeLabel');
const analyzeBtn = document.getElementById('analyzeBtn');
const changeFileBtn = document.getElementById('changeFileBtn');
const sampleBtn = document.getElementById('sampleBtn');

const emptyState = document.getElementById('emptyState');
const loadingState = document.getElementById('loadingState');
const errorState = document.getElementById('errorState');
const resultsView = document.getElementById('resultsView');

const top1Id = document.getElementById('top1Id');
const top1Word = document.getElementById('top1Word');
const top1English = document.getElementById('top1English');
const top1Prob = document.getElementById('top1Prob');
const distList = document.getElementById('distList');
const keyframeBox = document.getElementById('keyframeBox');
const keyframeImg = document.getElementById('keyframeImg');
const metricsStrip = document.getElementById('metricsStrip');

const historyCard = document.getElementById('historyCard');
const historyList = document.getElementById('historyList');
const historyCount = document.getElementById('historyCount');
const statusText = document.getElementById('statusText');

const vocabBtn = document.getElementById('vocabBtn');
const vocabModal = document.getElementById('vocabModal');
const closeVocabBtn = document.getElementById('closeVocabBtn');
const vocabSearch = document.getElementById('vocabSearch');
const vocabGrid = document.getElementById('vocabGrid');

let selectedFile = null;
let objectUrl = null;
let vocabItems = [];
const historyItems = [];

fetch('/api/info')
  .then((r) => r.json())
  .then((info) => {
    statusText.textContent = `READY · ${info.num_classes} SIGNS · ${info.device.toUpperCase()}`;
    vocabItems = info.vocab || [];
    vocabBtn.textContent = `القاموس (${vocabItems.length})`;
    renderVocab('');
  })
  .catch(() => {});

function renderVocab(query) {
  const q = query.trim().toLowerCase();
  const filtered = q
    ? vocabItems.filter(
        (v) =>
          v.ar.toLowerCase().includes(q) ||
          v.en.toLowerCase().includes(q) ||
          String(v.id).includes(q)
      )
    : vocabItems;
  vocabGrid.innerHTML = filtered
    .map(
      (v) => `
      <div class="vocab-item">
        <div class="vocab-id">#${String(v.id).padStart(4, '0')}</div>
        <div class="vocab-ar">${v.ar}</div>
        <div class="vocab-en">${v.en}</div>
      </div>
    `
    )
    .join('');
}

vocabBtn.addEventListener('click', () => {
  vocabModal.classList.remove('hidden');
  vocabSearch.focus();
});
closeVocabBtn.addEventListener('click', () => vocabModal.classList.add('hidden'));
vocabModal.addEventListener('click', (e) => {
  if (e.target === vocabModal) vocabModal.classList.add('hidden');
});
vocabSearch.addEventListener('input', (e) => renderVocab(e.target.value));

function formatBytes(bytes) {
  if (!bytes) return 'sample';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1048576) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1048576).toFixed(2)} MB`;
}

function setPreview(src, name, sizeBytes) {
  if (objectUrl) {
    URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  }
  if (src.startsWith('blob:')) objectUrl = src;
  videoPreview.src = src;
  fileNameLabel.textContent = name;
  fileSizeLabel.textContent = formatBytes(sizeBytes);
  dropzone.classList.add('hidden');
  previewBox.classList.remove('hidden');
  changeFileBtn.classList.remove('hidden');
}

function selectFile(file) {
  if (!file) return;
  selectedFile = file;
  setPreview(URL.createObjectURL(file), file.name, file.size);
  analyzeBtn.disabled = false;
}

dropzone.addEventListener('click', () => fileInput.click());
changeFileBtn.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    fileInput.click();
  }
});

fileInput.addEventListener('change', (e) => {
  if (e.target.files.length > 0) selectFile(e.target.files[0]);
});

dropzone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropzone.classList.add('dragover');
});
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.classList.remove('dragover');
  if (e.dataTransfer.files.length > 0) selectFile(e.dataTransfer.files[0]);
});

function showPanel(state) {
  emptyState.classList.toggle('hidden', state !== 'empty');
  loadingState.classList.toggle('hidden', state !== 'loading');
  errorState.classList.toggle('hidden', state !== 'error');
  resultsView.classList.toggle('hidden', state !== 'results');
}

function renderResults(data, sourceName) {
  const preds = data.predictions || [];
  if (preds.length === 0) {
    errorState.textContent = 'لم يتم إرجاع أي توقعات.';
    showPanel('error');
    return;
  }

  const first = preds[0];
  const pct1 = `${(first.prob * 100).toFixed(1)}%`;
  top1Id.textContent = `SIGN #${String(first.id || 0).padStart(4, '0')}`;
  top1Word.textContent = first.word;
  top1English.textContent = first.english || '';
  top1Prob.textContent = pct1;

  distList.innerHTML = preds
    .map((item, idx) => {
      const pct = `${(item.prob * 100).toFixed(1)}%`;
      const width = `${Math.max(item.prob * 100, 1).toFixed(1)}%`;
      return `
        <div class="dist-row ${idx === 0 ? 'is-top' : ''}">
          <div class="dist-head">
            <div class="dist-label">
              <span class="dist-rank">0${idx + 1}</span>
              <span class="dist-word">${item.word}</span>
              ${item.english ? `<span class="dist-en">${item.english}</span>` : ''}
            </div>
            <span class="dist-pct">${pct}</span>
          </div>
          <div class="bar-bg"><div class="bar-fg" style="width: ${width}"></div></div>
        </div>
      `;
    })
    .join('');

  if (data.preview_image) {
    keyframeImg.src = data.preview_image;
    keyframeBox.classList.remove('hidden');
  } else {
    keyframeBox.classList.add('hidden');
  }

  metricsStrip.innerHTML = `
    <div class="metric-cell"><span class="metric-k">FRAMES</span><span class="metric-v">${data.source_frames || data.frames}/${data.frames}</span></div>
    <div class="metric-cell"><span class="metric-k">LATENCY</span><span class="metric-v">${(data.elapsed_ms / 1000).toFixed(2)}s</span></div>
    <div class="metric-cell"><span class="metric-k">DEVICE</span><span class="metric-v">${data.device.toUpperCase()}</span></div>
  `;

  showPanel('results');

  historyItems.unshift({ sourceName, word: first.word, prob: pct1 });
  if (historyItems.length > 6) historyItems.pop();
  historyCount.textContent = String(historyItems.length);
  historyList.innerHTML = historyItems
    .map(
      (h) => `
      <div class="log-row">
        <span class="log-word">${h.word}</span>
        <span class="log-file">${h.sourceName}</span>
        <span class="log-pct">${h.prob}</span>
      </div>
    `
    )
    .join('');
  historyCard.classList.remove('hidden');
}

async function runAnalysis({ isSample = false } = {}) {
  analyzeBtn.disabled = true;
  sampleBtn.disabled = true;
  changeFileBtn.disabled = true;
  showPanel('loading');

  try {
    let response;
    let labelName;
    if (isSample) {
      labelName = 'skel.mp4';
      setPreview('/samples/skel.mp4', 'skel.mp4', 0);
      response = await fetch('/api/analyze?sample=1', { method: 'POST' });
    } else {
      labelName = selectedFile.name;
      response = await fetch('/api/analyze', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/octet-stream',
          'X-Filename': encodeURIComponent(selectedFile.name),
        },
        body: selectedFile,
      });
    }

    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'حدث خطأ أثناء تحليل الفيديو');
    renderResults(data, labelName);
  } catch (err) {
    errorState.textContent = `خطأ: ${err.message}`;
    showPanel('error');
  } finally {
    analyzeBtn.disabled = !selectedFile;
    sampleBtn.disabled = false;
    changeFileBtn.disabled = false;
  }
}

analyzeBtn.addEventListener('click', () => runAnalysis({ isSample: false }));
sampleBtn.addEventListener('click', () => runAnalysis({ isSample: true }));
