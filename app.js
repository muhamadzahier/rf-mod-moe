(() => {
  const MODEL_PATH = "./models/rf_mod_int8.onnx";
  const CALIBRATION_PATH = "./models/calibration.json";

  const statusText = document.getElementById("statusText");
  const sampleSelect = document.getElementById("sampleSelect");
  const presetButtons = document.getElementById("presetButtons");
  const randomRealBtn = document.getElementById("randomRealBtn");
  const randomSynthBtn = document.getElementById("randomSynthBtn");

  const awgnSlider = document.getElementById("awgnSlider");
  const cfoSlider = document.getElementById("cfoSlider");
  const phaseSlider = document.getElementById("phaseSlider");
  const jammerSlider = document.getElementById("jammerSlider");
  const resetChannelBtn = document.getElementById("resetChannelBtn");

  const awgnVal = document.getElementById("awgnVal");
  const cfoVal = document.getElementById("cfoVal");
  const phaseVal = document.getElementById("phaseVal");
  const jammerVal = document.getElementById("jammerVal");

  const constellationCanvas = document.getElementById("constellationCanvas");
  const waveformCanvas = document.getElementById("waveformCanvas");
  const fftCanvas = document.getElementById("fftCanvas");
  const runsChartCanvas = document.getElementById("runsChartCanvas");

  const trueLabelEl = document.getElementById("trueLabel");
  const predLabelEl = document.getElementById("predLabel");
  const predConfEl = document.getElementById("predConf");
  const reconErrEl = document.getElementById("reconErr");
  const anomalyScoreEl = document.getElementById("anomalyScore");
  const thresholdValEl = document.getElementById("thresholdVal");
  const alertStatusEl = document.getElementById("alertStatus");
  const top3Container = document.getElementById("top3Container");

  const iqPasteInput = document.getElementById("iqPasteInput");
  const loadPasteBtn = document.getElementById("loadPasteBtn");
  const csvFileInput = document.getElementById("csvFileInput");

  const runLabelInput = document.getElementById("runLabelInput");
  const saveRunBtn = document.getElementById("saveRunBtn");
  const runAllBtn = document.getElementById("runAllBtn");
  const clearTableBtn = document.getElementById("clearTableBtn");
  const exportCsvBtn = document.getElementById("exportCsvBtn");
  const runsTableBody = document.getElementById("runsTableBody");

  const samples = Array.isArray(window.RF_SAMPLES) ? window.RF_SAMPLES : [];
  let session = null;
  let calibration = null;
  let baseI = new Float32Array(128);
  let baseQ = new Float32Array(128);
  let currentSourceLabel = "None";
  let lastResult = null;
  let savedRuns = [];
  let fixedNoiseI = new Float32Array(128);
  let fixedNoiseQ = new Float32Array(128);

  function gaussianPair() {
    const u1 = Math.max(1e-7, Math.random());
    const u2 = Math.random();
    const mag = Math.sqrt(-2.0 * Math.log(u1));
    return [mag * Math.cos(2 * Math.PI * u2), mag * Math.sin(2 * Math.PI * u2)];
  }

  function regenNoisePool() {
    for (let k = 0; k < 128; k++) {
      const pair = gaussianPair();
      fixedNoiseI[k] = pair[0];
      fixedNoiseQ[k] = pair[1];
    }
  }

  function boxFilter(arr, radius) {
    const out = new Float32Array(arr.length);
    for (let n = 0; n < arr.length; n++) {
      let sum = 0;
      let cnt = 0;
      for (let d = -radius; d <= radius; d++) {
        const idx = n + d;
        if (idx >= 0 && idx < arr.length) {
          sum += arr[idx];
          cnt++;
        }
      }
      out[n] = sum / cnt;
    }
    return out;
  }

  function generateRandomSignal() {
    const mods = ["BPSK", "QPSK", "8PSK", "QAM16", "PAM4", "CPFSK", "GFSK", "AM-DSB", "WBFM", "QAM64"];
    const mod = mods[Math.floor(Math.random() * mods.length)];
    const snrDb = Math.round(2 + Math.random() * 14);
    const sps = 8;
    const rawI = new Float32Array(128);
    const rawQ = new Float32Array(128);

    if (mod === "BPSK" || mod === "QPSK" || mod === "8PSK" || mod === "PAM4" || mod === "QAM16" || mod === "QAM64") {
      const symCount = 128 / sps;
      for (let s = 0; s < symCount; s++) {
        let si = 0;
        let sq = 0;
        if (mod === "BPSK") {
          si = Math.random() < 0.5 ? -1 : 1;
        } else if (mod === "QPSK") {
          const a = (Math.floor(Math.random() * 4) * Math.PI) / 2 + Math.PI / 4;
          si = Math.cos(a);
          sq = Math.sin(a);
        } else if (mod === "8PSK") {
          const a = (Math.floor(Math.random() * 8) * Math.PI) / 4;
          si = Math.cos(a);
          sq = Math.sin(a);
        } else if (mod === "PAM4") {
          const lv = [-3, -1, 1, 3];
          si = lv[Math.floor(Math.random() * 4)] / 3;
        } else if (mod === "QAM16") {
          const lv = [-3, -1, 1, 3];
          si = lv[Math.floor(Math.random() * 4)] / 3;
          sq = lv[Math.floor(Math.random() * 4)] / 3;
        } else {
          const lv = [-7, -5, -3, -1, 1, 3, 5, 7];
          si = lv[Math.floor(Math.random() * 8)] / 7;
          sq = lv[Math.floor(Math.random() * 8)] / 7;
        }
        for (let k = 0; k < sps; k++) {
          rawI[s * sps + k] = si;
          rawQ[s * sps + k] = sq;
        }
      }
      const smI = boxFilter(rawI, 2);
      const smQ = boxFilter(rawQ, 2);
      rawI.set(smI);
      rawQ.set(smQ);
    } else if (mod === "CPFSK" || mod === "GFSK") {
      let phase = 0;
      const bits = new Float32Array(128);
      for (let s = 0; s < 128 / sps; s++) {
        const b = Math.random() < 0.5 ? -1 : 1;
        for (let k = 0; k < sps; k++) bits[s * sps + k] = b;
      }
      const shaped = mod === "GFSK" ? boxFilter(bits, 3) : bits;
      for (let n = 0; n < 128; n++) {
        phase += 0.35 * shaped[n];
        rawI[n] = Math.cos(phase);
        rawQ[n] = Math.sin(phase);
      }
    } else if (mod === "AM-DSB") {
      const f1 = 0.04 + Math.random() * 0.06;
      const f2 = 0.09 + Math.random() * 0.05;
      for (let n = 0; n < 128; n++) {
        const msg = 0.6 + 0.35 * Math.sin(2 * Math.PI * f1 * n) + 0.15 * Math.cos(2 * Math.PI * f2 * n);
        rawI[n] = msg;
        rawQ[n] = 0;
      }
    } else {
      let phase = 0;
      const f1 = 0.03 + Math.random() * 0.05;
      for (let n = 0; n < 128; n++) {
        const msg = Math.sin(2 * Math.PI * f1 * n) + 0.4 * Math.cos(2 * Math.PI * 1.7 * f1 * n);
        phase += 0.45 * msg;
        rawI[n] = Math.cos(phase);
        rawQ[n] = Math.sin(phase);
      }
    }

    const phi0 = (Math.random() * 2 - 1) * Math.PI;
    const cfo = (Math.random() * 2 - 1) * 0.015;
    let sigPow = 0;
    for (let n = 0; n < 128; n++) {
      sigPow += rawI[n] * rawI[n] + rawQ[n] * rawQ[n];
    }
    const sigRms = Math.sqrt(sigPow / 128 + 1e-8);
    const noiseStd = sigRms / Math.pow(10, snrDb / 20) / Math.sqrt(2);

    const outI = new Float32Array(128);
    const outQ = new Float32Array(128);
    for (let n = 0; n < 128; n++) {
      const th = phi0 + 2 * Math.PI * cfo * n;
      const c = Math.cos(th);
      const s = Math.sin(th);
      const g = gaussianPair();
      outI[n] = rawI[n] * c - rawQ[n] * s + noiseStd * g[0];
      outQ[n] = rawI[n] * s + rawQ[n] * c + noiseStd * g[1];
    }

    const clipVal = calibration ? calibration.clip_value || 6.0 : 6.0;
    const norm = normalizeFrame(outI, outQ, clipVal);
    return { mod, snrDb, i: norm.i, q: norm.q };
  }

  function normalizeFrame(iArr, qArr, clipVal) {
    let power = 0;
    for (let k = 0; k < 128; k++) {
      power += iArr[k] * iArr[k] + qArr[k] * qArr[k];
    }
    const rms = Math.sqrt(power / 128 + 1e-8);
    const outI = new Float32Array(128);
    const outQ = new Float32Array(128);
    for (let k = 0; k < 128; k++) {
      outI[k] = Math.max(-clipVal, Math.min(clipVal, iArr[k] / rms));
      outQ[k] = Math.max(-clipVal, Math.min(clipVal, qArr[k] / rms));
    }
    return { i: outI, q: outQ };
  }

  function applyImpairments() {
    const sigma = parseFloat(awgnSlider.value);
    const cfo = parseFloat(cfoSlider.value);
    const phaseDeg = parseFloat(phaseSlider.value);
    const jammerAmp = parseFloat(jammerSlider.value);

    awgnVal.textContent = sigma.toFixed(2);
    cfoVal.textContent = cfo.toFixed(3);
    phaseVal.textContent = String(phaseDeg);
    jammerVal.textContent = jammerAmp.toFixed(1);

    const phaseRad = (phaseDeg * Math.PI) / 180.0;
    const rawI = new Float32Array(128);
    const rawQ = new Float32Array(128);

    for (let n = 0; n < 128; n++) {
      const theta = 2.0 * Math.PI * cfo * n + phaseRad;
      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);
      let ri = baseI[n] * cosT - baseQ[n] * sinT + sigma * fixedNoiseI[n];
      let rq = baseI[n] * sinT + baseQ[n] * cosT + sigma * fixedNoiseQ[n];
      if (jammerAmp > 0 && n >= 56 && n < 72) {
        ri += jammerAmp * Math.cos(0.9 * n);
        rq += jammerAmp * Math.sin(0.9 * n);
      }
      rawI[n] = ri;
      rawQ[n] = rq;
    }

    const clipVal = calibration ? calibration.clip_value || 6.0 : 6.0;
    return normalizeFrame(rawI, rawQ, clipVal);
  }

  function computeFft(iArr, qArr) {
    const N = 128;
    const mags = new Float32Array(N);
    let maxMag = 1e-8;
    for (let k = 0; k < N; k++) {
      let re = 0;
      let im = 0;
      const freq = k - N / 2;
      for (let n = 0; n < N; n++) {
        const angle = (-2.0 * Math.PI * freq * n) / N;
        const c = Math.cos(angle);
        const s = Math.sin(angle);
        re += iArr[n] * c - qArr[n] * s;
        im += iArr[n] * s + qArr[n] * c;
      }
      const mag = Math.sqrt(re * re + im * im) / N;
      mags[k] = mag;
      if (mag > maxMag) maxMag = mag;
    }

    const fftNorm = new Float32Array(N);
    const fftDb = new Float32Array(N);
    for (let k = 0; k < N; k++) {
      const ratio = mags[k] / maxMag;
      const logVal = Math.log10(ratio + 1e-4);
      fftNorm[k] = Math.max(0, Math.min(1, (logVal + 4.0) / 4.0));
      fftDb[k] = Math.max(-50, 20.0 * Math.log10(ratio + 1e-6));
    }
    return { fftNorm, fftDb };
  }

  function extractDspFeatures(normI, normQ) {
    const feat = new Float32Array(4 * 128);
    feat.set(normI, 0);
    feat.set(normQ, 128);
    for (let n = 0; n < 128; n++) {
      feat[256 + n] = Math.sqrt(normI[n] * normI[n] + normQ[n] * normQ[n] + 1e-8);
      if (n === 0) {
        feat[384] = 0;
      } else {
        const cross = normI[n - 1] * normQ[n] - normQ[n - 1] * normI[n];
        const dot = normI[n - 1] * normI[n] + normQ[n - 1] * normQ[n];
        feat[384 + n] = Math.atan2(cross, dot) / Math.PI;
      }
    }
    const { fftNorm, fftDb } = computeFft(normI, normQ);
    return { feat, fftNorm, fftDb };
  }

  function softmax(arr) {
    let maxVal = -Infinity;
    for (let k = 0; k < arr.length; k++) {
      if (arr[k] > maxVal) maxVal = arr[k];
    }
    const exps = new Float32Array(arr.length);
    let sum = 0;
    for (let k = 0; k < arr.length; k++) {
      exps[k] = Math.exp(arr[k] - maxVal);
      sum += exps[k];
    }
    for (let k = 0; k < arr.length; k++) {
      exps[k] /= sum;
    }
    return exps;
  }

  function minCosineDistance(latent, centroids) {
    let normSq = 0;
    for (let k = 0; k < latent.length; k++) {
      normSq += latent[k] * latent[k];
    }
    const invNorm = 1.0 / (Math.sqrt(normSq) + 1e-8);
    let maxSim = -1.0;
    for (let c = 0; c < centroids.length; c++) {
      let dot = 0;
      const cent = centroids[c];
      for (let k = 0; k < latent.length; k++) {
        dot += latent[k] * invNorm * cent[k];
      }
      if (dot > maxSim) maxSim = dot;
    }
    return 1.0 - maxSim;
  }

  function drawConstellation(iArr, qArr) {
    const ctx = constellationCanvas.getContext("2d");
    const w = constellationCanvas.width;
    const h = constellationCanvas.height;
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = "#cccccc";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.moveTo(w / 2, 0);
    ctx.lineTo(w / 2, h);
    ctx.stroke();

    const scale = Math.min(w, h) * 0.18;
    ctx.beginPath();
    ctx.arc(w / 2, h / 2, scale, 0, Math.PI * 2);
    ctx.stroke();

    ctx.fillStyle = "black";
    for (let k = 0; k < 128; k++) {
      const x = w / 2 + iArr[k] * scale;
      const y = h / 2 - qArr[k] * scale;
      ctx.fillRect(x - 2, y - 2, 4, 4);
    }
  }

  function drawWaveform(iArr, qArr, attn) {
    const ctx = waveformCanvas.getContext("2d");
    const w = waveformCanvas.width;
    const h = waveformCanvas.height;
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, w, h);

    if (attn && attn.length === 16) {
      let maxA = 0;
      for (let k = 0; k < 16; k++) {
        if (attn[k] > maxA) maxA = attn[k];
      }
      const patchW = w / 16;
      for (let k = 0; k < 16; k++) {
        const strength = maxA > 0 ? attn[k] / maxA : 0;
        const gray = Math.round(255 - strength * 75);
        ctx.fillStyle = `rgb(${gray},${gray},${gray})`;
        ctx.fillRect(k * patchW, 0, patchW + 0.5, h);
      }
    }

    ctx.strokeStyle = "#cccccc";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    const yScale = h * 0.16;
    ctx.strokeStyle = "#777777";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    for (let k = 0; k < 128; k++) {
      const x = (k / 127) * w;
      const y = h / 2 - qArr[k] * yScale;
      if (k === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    ctx.strokeStyle = "black";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let k = 0; k < 128; k++) {
      const x = (k / 127) * w;
      const y = h / 2 - iArr[k] * yScale;
      if (k === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    ctx.fillStyle = "black";
    ctx.font = "11px Arial";
    ctx.fillText("I black   Q gray   Shade attention", 6, 14);
  }

  function drawFft(dbArr) {
    const ctx = fftCanvas.getContext("2d");
    const w = fftCanvas.width;
    const h = fftCanvas.height;
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = "#dddddd";
    ctx.lineWidth = 1;
    for (let db = -40; db <= -10; db += 10) {
      const y = ((0 - db) / 50) * (h - 20) + 10;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    ctx.strokeStyle = "black";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let k = 0; k < 128; k++) {
      const x = (k / 127) * w;
      const y = ((0 - dbArr[k]) / 50) * (h - 20) + 10;
      if (k === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    ctx.fillStyle = "black";
    ctx.font = "11px Arial";
    ctx.fillText("0 dB", 4, 14);
    ctx.fillText("-50 dB", 4, h - 6);
  }

  function drawRunsChart() {
    const ctx = runsChartCanvas.getContext("2d");
    const w = runsChartCanvas.width;
    const h = runsChartCanvas.height;
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, w, h);

    if (!calibration) {
      ctx.fillStyle = "#555555";
      ctx.font = "12px Arial";
      ctx.fillText("Waiting for calibration", 12, 24);
      return;
    }

    const thresh = calibration.threshold;
    let maxScore = thresh * 1.5;
    for (const r of savedRuns) {
      if (r.score > maxScore) maxScore = r.score * 1.15;
    }

    const padL = 44;
    const padR = 16;
    const padT = 18;
    const padB = 26;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    ctx.strokeStyle = "#cccccc";
    ctx.strokeRect(padL, padT, plotW, plotH);

    const threshY = padT + plotH - (thresh / maxScore) * plotH;
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = "black";
    ctx.beginPath();
    ctx.moveTo(padL, threshY);
    ctx.lineTo(padL + plotW, threshY);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = "black";
    ctx.font = "11px Arial";
    ctx.fillText(`Thresh ${thresh.toFixed(3)}`, padL + 4, Math.max(12, threshY - 4));
    ctx.fillText(maxScore.toFixed(2), 4, padT + 8);
    ctx.fillText("0.00", 10, padT + plotH);

    if (savedRuns.length === 0) {
      ctx.fillStyle = "#666666";
      ctx.fillText("Save runs or click Run all samples to plot anomaly scores", padL + 12, padT + plotH / 2);
      return;
    }

    ctx.strokeStyle = "#555555";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    savedRuns.forEach((run, idx) => {
      const x = savedRuns.length === 1 ? padL + plotW / 2 : padL + (idx / (savedRuns.length - 1)) * plotW;
      const y = padT + plotH - (Math.min(run.score, maxScore) / maxScore) * plotH;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    savedRuns.forEach((run, idx) => {
      const x = savedRuns.length === 1 ? padL + plotW / 2 : padL + (idx / (savedRuns.length - 1)) * plotW;
      const y = padT + plotH - (Math.min(run.score, maxScore) / maxScore) * plotH;
      ctx.fillStyle = run.isAlert ? "black" : "white";
      ctx.strokeStyle = "black";
      ctx.beginPath();
      ctx.arc(x, y, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    });
  }

  function renderTop3(probs, classes) {
    const order = Array.from(probs.keys()).sort((a, b) => probs[b] - probs[a]);
    top3Container.innerHTML = "";
    for (let k = 0; k < Math.min(3, order.length); k++) {
      const idx = order[k];
      const pct = (probs[idx] * 100).toFixed(1);
      const row = document.createElement("div");
      row.className = "probRow";
      row.innerHTML = `
        <span class="probName">${classes[idx]}</span>
        <div class="probBarWrap"><div class="probBarFill" style="width:${pct}%"></div></div>
        <span class="probPct">${pct}%</span>
      `;
      top3Container.appendChild(row);
    }
  }

  async function runInferenceForFrame(normI, normQ) {
    const { feat, fftNorm, fftDb } = extractDspFeatures(normI, normQ);
    drawConstellation(normI, normQ);
    drawFft(fftDb);

    if (!session || !calibration) {
      drawWaveform(normI, normQ, null);
      return null;
    }

    const featTensor = new ort.Tensor("float32", feat, [1, 4, 128]);
    const fftTensor = new ort.Tensor("float32", fftNorm, [1, 1, 128]);
    const outputs = await session.run({ iq_feat: featTensor, fft_mag: fftTensor });

    const logits = outputs.logits.data;
    const latent = outputs.latent.data;
    const reconErr = outputs.recon_err.data[0];
    const attn = outputs.attn.data;

    drawWaveform(normI, normQ, attn);

    const probs = softmax(logits);
    let bestIdx = 0;
    for (let k = 1; k < probs.length; k++) {
      if (probs[k] > probs[bestIdx]) bestIdx = k;
    }

    const cosDist = minCosineDistance(latent, calibration.centroids);
    const score = cosDist + calibration.recon_weight * reconErr;
    const isAlert = score > calibration.threshold;
    const predLabel = calibration.classes[bestIdx];
    const confPct = probs[bestIdx] * 100.0;

    trueLabelEl.textContent = currentSourceLabel;
    predLabelEl.textContent = predLabel;
    predConfEl.textContent = `${confPct.toFixed(2)}%`;
    reconErrEl.textContent = reconErr.toFixed(4);
    anomalyScoreEl.textContent = score.toFixed(4);
    thresholdValEl.textContent = calibration.threshold.toFixed(4);
    alertStatusEl.textContent = isAlert ? "ANOMALY ALERT" : "Normal";
    alertStatusEl.className = isAlert ? "alertBadge anomaly" : "alertBadge";

    renderTop3(probs, calibration.classes);

    lastResult = {
      trueLabel: currentSourceLabel,
      pred: predLabel,
      conf: confPct,
      reconErr,
      score,
      isAlert,
      baseI: new Float32Array(baseI),
      baseQ: new Float32Array(baseQ),
      awgn: awgnSlider.value,
      cfo: cfoSlider.value,
      phase: phaseSlider.value,
      jammer: jammerSlider.value,
    };
    return lastResult;
  }

  async function updateAndRun() {
    const norm = applyImpairments();
    return await runInferenceForFrame(norm.i, norm.q);
  }

  function loadSampleByIndex(idx) {
    if (!samples[idx]) return;
    const s = samples[idx];
    baseI = Float32Array.from(s.i);
    baseQ = Float32Array.from(s.q);
    currentSourceLabel = s.isHidden ? `Hidden ${s.label} (${s.snr} dB)` : `${s.label} (${s.snr} dB)`;
    sampleSelect.value = String(idx);
    updateAndRun();
  }

  function renderSavedTable() {
    runsTableBody.innerHTML = "";
    savedRuns.forEach((r, idx) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${idx + 1}</td>
        <td>${r.runLabel}</td>
        <td>${r.trueLabel}</td>
        <td>${r.pred}</td>
        <td>${r.conf.toFixed(1)}%</td>
        <td>${r.reconErr.toFixed(4)}</td>
        <td>${r.score.toFixed(4)}</td>
        <td>${r.isAlert ? "ANOMALY ALERT" : "Normal"}</td>
      `;
      tr.addEventListener("click", () => {
        baseI = new Float32Array(r.baseI);
        baseQ = new Float32Array(r.baseQ);
        currentSourceLabel = r.trueLabel;
        awgnSlider.value = r.awgn;
        cfoSlider.value = r.cfo;
        phaseSlider.value = r.phase;
        jammerSlider.value = r.jammer;
        updateAndRun();
      });
      runsTableBody.appendChild(tr);
    });
    drawRunsChart();
  }

  function parseIqText(text) {
    const lines = text
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => l.length > 0);
    const rows = [];
    for (const line of lines) {
      const parts = line
        .split(",")
        .map((p) => p.trim())
        .filter((p) => p.length > 0);
      const nums = parts.map(Number);
      if (nums.some((v) => Number.isNaN(v))) continue;
      rows.push(nums);
    }
    if (rows.length === 1 && rows[0].length >= 256) {
      return {
        i: Float32Array.from(rows[0].slice(0, 128)),
        q: Float32Array.from(rows[0].slice(128, 256)),
      };
    }
    if (rows.length === 2 && rows[0].length >= 128 && rows[1].length >= 128) {
      return {
        i: Float32Array.from(rows[0].slice(0, 128)),
        q: Float32Array.from(rows[1].slice(0, 128)),
      };
    }
    if (rows.length >= 128 && rows.slice(0, 128).every((r) => r.length >= 2)) {
      const iArr = new Float32Array(128);
      const qArr = new Float32Array(128);
      for (let k = 0; k < 128; k++) {
        iArr[k] = rows[k][0];
        qArr[k] = rows[k][1];
      }
      return { i: iArr, q: qArr };
    }
    return null;
  }

  function buildSampleControls() {
    sampleSelect.innerHTML = "";
    presetButtons.innerHTML = "";
    if (samples.length === 0) {
      const opt = document.createElement("option");
      opt.textContent = "No samples loaded yet";
      sampleSelect.appendChild(opt);
      return;
    }

    const seenPreset = new Set();
    samples.forEach((s, idx) => {
      const tag = s.isHidden ? `Hidden ${s.label}` : s.label;
      const opt = document.createElement("option");
      opt.value = String(idx);
      opt.textContent = `${s.id} ${tag} (${s.snr} dB)`;
      sampleSelect.appendChild(opt);

      if (!seenPreset.has(tag)) {
        seenPreset.add(tag);
        const btn = document.createElement("button");
        btn.type = "button";
        btn.textContent = tag;
        btn.addEventListener("click", () => loadSampleByIndex(idx));
        presetButtons.appendChild(btn);
      }
    });
  }

  sampleSelect.addEventListener("change", () => {
    loadSampleByIndex(parseInt(sampleSelect.value, 10));
  });

  randomRealBtn.addEventListener("click", () => {
    if (samples.length === 0) return;
    const idx = Math.floor(Math.random() * samples.length);
    loadSampleByIndex(idx);
  });

  randomSynthBtn.addEventListener("click", () => {
    const gen = generateRandomSignal();
    baseI = gen.i;
    baseQ = gen.q;
    currentSourceLabel = gen.mod === "QAM64"
      ? `Random synthetic Hidden QAM64 (${gen.snrDb} dB)`
      : `Random synthetic ${gen.mod} (${gen.snrDb} dB)`;
    updateAndRun();
  });

  [awgnSlider, cfoSlider, phaseSlider, jammerSlider].forEach((slider) => {
    slider.addEventListener("input", () => {
      updateAndRun();
    });
  });

  resetChannelBtn.addEventListener("click", () => {
    awgnSlider.value = "0";
    cfoSlider.value = "0";
    phaseSlider.value = "0";
    jammerSlider.value = "0";
    regenNoisePool();
    updateAndRun();
  });

  loadPasteBtn.addEventListener("click", () => {
    const parsed = parseIqText(iqPasteInput.value);
    if (!parsed) {
      alert("Provide 256 comma separated numbers or 128 I,Q rows");
      return;
    }
    baseI = parsed.i;
    baseQ = parsed.q;
    currentSourceLabel = "Custom pasted IQ";
    updateAndRun();
  });

  csvFileInput.addEventListener("change", (ev) => {
    const file = ev.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const parsed = parseIqText(String(reader.result || ""));
      if (!parsed) {
        alert("CSV must have 128 I,Q rows or 256 numbers");
        return;
      }
      baseI = parsed.i;
      baseQ = parsed.q;
      currentSourceLabel = `CSV ${file.name}`;
      updateAndRun();
    };
    reader.readAsText(file);
  });

  saveRunBtn.addEventListener("click", () => {
    if (!lastResult) return;
    const label = runLabelInput.value.trim() || `Run ${savedRuns.length + 1}`;
    savedRuns.push({ runLabel: label, ...lastResult });
    runLabelInput.value = "";
    renderSavedTable();
  });

  runAllBtn.addEventListener("click", async () => {
    if (!session || !calibration || samples.length === 0) return;
    savedRuns = [];
    awgnSlider.value = "0";
    cfoSlider.value = "0";
    phaseSlider.value = "0";
    jammerSlider.value = "0";
    for (let idx = 0; idx < samples.length; idx++) {
      const s = samples[idx];
      baseI = Float32Array.from(s.i);
      baseQ = Float32Array.from(s.q);
      currentSourceLabel = s.isHidden ? `Hidden ${s.label} (${s.snr} dB)` : `${s.label} (${s.snr} dB)`;
      const res = await updateAndRun();
      if (res) {
        savedRuns.push({ runLabel: `Sample ${s.id}`, ...res });
      }
    }
    renderSavedTable();
  });

  clearTableBtn.addEventListener("click", () => {
    savedRuns = [];
    renderSavedTable();
  });

  exportCsvBtn.addEventListener("click", () => {
    if (savedRuns.length === 0) return;
    const header = "idx,label,source,pred,conf_pct,recon_err,anomaly_score,status\n";
    const rows = savedRuns
      .map((r, i) => `${i + 1},"${r.runLabel}","${r.trueLabel}","${r.pred}",${r.conf.toFixed(2)},${r.reconErr.toFixed(4)},${r.score.toFixed(4)},${r.isAlert ? "ANOMALY ALERT" : "Normal"}`)
      .join("\n");
    const blob = new Blob([header + rows], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "rf_mod_runs.csv";
    a.click();
    URL.revokeObjectURL(url);
  });

  async function init() {
    regenNoisePool();
    buildSampleControls();

    const gen = generateRandomSignal();
    baseI = gen.i;
    baseQ = gen.q;
    currentSourceLabel = gen.mod === "QAM64"
      ? `Random synthetic Hidden QAM64 (${gen.snrDb} dB)`
      : `Random synthetic ${gen.mod} (${gen.snrDb} dB)`;

    try {
      const calResp = await fetch(CALIBRATION_PATH);
      if (!calResp.ok) throw new Error(`HTTP ${calResp.status} loading calibration.json`);
      calibration = await calResp.json();
      session = await ort.InferenceSession.create(MODEL_PATH, {
        executionProviders: ["wasm"],
      });
      statusText.textContent = "INT8 ONNX model loaded";
      drawRunsChart();
      if (samples.length > 0) {
        loadSampleByIndex(0);
      } else {
        await updateAndRun();
      }
    } catch (err) {
      statusText.textContent =
        "Model files not found yet, run notebooks/rf_mod_moe.ipynb on Colab and extract rf_mod_moe_colab_outputs.zip here";
      console.warn(err);
      const norm = applyImpairments();
      const { fftDb } = extractDspFeatures(norm.i, norm.q);
      drawConstellation(norm.i, norm.q);
      drawWaveform(norm.i, norm.q, null);
      drawFft(fftDb);
      drawRunsChart();
    }
  }

  init();
})();
