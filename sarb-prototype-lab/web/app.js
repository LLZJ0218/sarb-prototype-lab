const state = {
  latest: null,
  view: "synthetic",
  palette: ["#14634d", "#2f6f8f", "#b76b25", "#a34542", "#657b45", "#795f8d", "#477c7b", "#8b6e4c", "#4d6377", "#7a7750"],
};

const $ = (id) => document.getElementById(id);

function init() {
  if (window.lucide) window.lucide.createIcons();
  bindEvents();
  checkService();
  runSyntheticExperiment();
}

function bindEvents() {
  $("experimentForm").addEventListener("submit", (event) => {
    event.preventDefault();
    runSyntheticExperiment();
  });
  $("csvFile").addEventListener("change", async (event) => {
    const file = event.target.files[0];
    if (file) await analyzeCsv(file);
    event.target.value = "";
  });
  $("exportButton").addEventListener("click", exportLatest);
  window.addEventListener("resize", () => {
    const source = currentPlotSource();
    if (source) drawPlot(source);
  });
}

async function checkService() {
  try {
    const response = await fetch("/api/health");
    if (!response.ok) throw new Error("health check failed");
    $("serviceDot").classList.add("is-online");
    $("serviceText").textContent = "本地服务在线";
  } catch (error) {
    $("serviceDot").classList.add("is-error");
    $("serviceText").textContent = "本地服务未连接";
  }
}

async function postJson(path, payload) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  let result;
  try {
    result = await response.json();
  } catch (error) {
    throw new Error(`服务返回了无法解析的响应 (${response.status})`);
  }
  if (!response.ok) throw new Error(result.error || `请求失败 (${response.status})`);
  return result;
}

async function runSyntheticExperiment() {
  const payload = {
    dimension: Number($("dimension").value),
    repeats: Number($("repeats").value),
    reg_low: Number($("regLow").value),
    reg_high: Number($("regHigh").value),
    adaptive_min_samples: Number($("minSamples").value),
  };
  setBusy(true, `运行 ${payload.repeats} 次重复实验`);
  try {
    const result = await postJson("/api/experiment", payload);
    state.latest = result;
    state.view = "synthetic";
    renderSynthetic(result);
    setBusy(false, `完成：${result.summary.elapsed_ms} ms`);
  } catch (error) {
    setError(error.message);
  }
}

function renderSynthetic(result) {
  $("kmeansMetric").textContent = formatNumber(result.summary.kmeans_mean_rmse, 4);
  $("gmmMetric").textContent = formatNumber(result.summary.gmm_mean_rmse, 4);
  $("adaptiveMetric").textContent = formatNumber(result.summary.adaptive_mean_rmse, 4);
  const gain = result.summary.eligible_gmm_improvement_pct;
  $("gainMetric").textContent = `${formatNumber(gain, 1)}%`;
  $("elapsedMetric").textContent = `${result.config.repeats} 次重复 · ${result.summary.elapsed_ms} ms`;
  $("plotMeta").textContent = `N=${result.visual.sample_size} · ${result.config.dimension}D · PCA`;
  $("adaptiveMethod").textContent = result.visual.adaptive_method;
  $("uploadMeta").textContent = `N < ${result.config.adaptive_min_samples} 时使用 KMeans；其余情况优先使用全协方差 GMM。`;

  const body = $("resultBody");
  body.innerHTML = result.table.map((row) => {
    const changeClass = row.gmm_change_pct <= 0 ? "change-negative" : "change-positive";
    const sign = row.gmm_change_pct > 0 ? "+" : "";
    return `<tr>
      <td>${row.sample_size}</td>
      <td>${formatNumber(row.kmeans, 4)}</td>
      <td>${formatNumber(row.gmm_low, 4)}</td>
      <td>${formatNumber(row.gmm_high, 4)}</td>
      <td>${formatNumber(row.adaptive, 4)}</td>
      <td class="${changeClass}">${sign}${formatNumber(row.gmm_change_pct, 1)}%</td>
    </tr>`;
  }).join("");
  drawPlot(result.visual);
  showPlot(true);
  $("exportButton").disabled = false;
}

async function analyzeCsv(file) {
  setBusy(true, `读取 ${file.name}`);
  try {
    const parsed = parseCsv(await file.text());
    if (parsed.features.length < 4) throw new Error("CSV 至少需要 4 行数值特征");
    const result = await postJson("/api/cluster", {
      features: parsed.features,
      labels: parsed.labels,
      n_clusters: Number($("clusterCount").value),
      regularization: Number($("regLow").value),
      regularization_alt: Number($("regHigh").value),
      adaptive_min_samples: Number($("minSamples").value),
    });
    state.latest = result;
    state.view = "upload";
    renderUploaded(result, file.name);
    setBusy(false, `已分析 ${file.name}`);
  } catch (error) {
    setError(`CSV 分析失败：${error.message}`);
  }
}

function renderUploaded(result, filename) {
  $("kmeansMetric").textContent = "已计算";
  $("gmmMetric").textContent = "已计算";
  $("adaptiveMetric").textContent = result.adaptive_method.replace("adaptive-", "");
  $("gainMetric").textContent = "—";
  $("elapsedMetric").textContent = `${filename} · 无真实均值`;
  $("plotMeta").textContent = `${result.sample_count}×${result.dimension} · K=${result.n_clusters} · PCA`;
  $("adaptiveMethod").textContent = result.adaptive_method;
  $("uploadMeta").textContent = `已读取 ${result.sample_count} 行、${result.dimension} 个特征列。上传数据没有生成均值，因此不计算 RMSE。`;
  $("resultBody").innerHTML = `<tr><td colspan="6" class="table-empty">上传数据仅展示原型位置；RMSE 使用内置受控数据。</td></tr>`;
  drawPlot({
    points_2d: result.points_2d,
    labels: result.labels,
    truth_2d: null,
    gmm_centroids_2d: result.centroids_2d.gmm_low,
    kmeans_centroids_2d: result.centroids_2d.kmeans,
    adaptive_centroids_2d: result.centroids_2d.adaptive,
  });
  showPlot(true);
  $("exportButton").disabled = false;
}

function parseCsv(text) {
  const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/).filter((line) => line.trim());
  if (lines.length < 3) throw new Error("CSV 至少需要表头和 2 行数据");
  const delimiter = lines[0].includes(";") && !lines[0].includes(",") ? ";" : ",";
  const rows = lines.map((line) => line.split(delimiter).map((cell) => cell.trim()));
  const headers = rows[0];
  const labelIndex = headers.findIndex((name) => /^(cluster|label|class)$/i.test(name));
  const excluded = new Set(["id", "index", "sample_id"]);
  const featureIndices = headers
    .map((name, index) => ({ name: name.toLowerCase(), index }))
    .filter(({ name, index }) => index !== labelIndex && !excluded.has(name))
    .map(({ index }) => index);
  if (featureIndices.length < 2) throw new Error("至少需要 2 个数值特征列");
  const features = [];
  const labels = [];
  for (const row of rows.slice(1)) {
    const values = featureIndices.map((index) => Number(row[index]));
    if (values.some((value) => !Number.isFinite(value))) continue;
    features.push(values);
    labels.push(labelIndex >= 0 && Number.isFinite(Number(row[labelIndex])) ? Number(row[labelIndex]) : null);
  }
  return { features, labels: labels.every((value) => value !== null) ? labels : null };
}

function currentPlotSource() {
  if (!state.latest) return null;
  if (state.view === "synthetic") return state.latest.visual;
  return {
    points_2d: state.latest.points_2d,
    labels: state.latest.labels,
    truth_2d: null,
    gmm_centroids_2d: state.latest.centroids_2d.gmm_low,
    kmeans_centroids_2d: state.latest.centroids_2d.kmeans,
    adaptive_centroids_2d: state.latest.centroids_2d.adaptive,
  };
}

function drawPlot(source) {
  const canvas = $("prototypePlot");
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  canvas.height = Math.max(1, Math.floor(rect.height * dpr));
  const context = canvas.getContext("2d");
  context.scale(dpr, dpr);
  const width = rect.width;
  const height = rect.height;
  const pad = { left: 45, right: 20, top: 20, bottom: 38 };
  const all = [...source.points_2d];
  for (const key of ["truth_2d", "gmm_centroids_2d", "kmeans_centroids_2d", "adaptive_centroids_2d"]) {
    if (source[key]) all.push(...source[key]);
  }
  const xs = all.map((point) => point[0]);
  const ys = all.map((point) => point[1]);
  let minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  const span = Math.max(maxX - minX, maxY - minY, 0.1);
  const centerX = (minX + maxX) / 2, centerY = (minY + maxY) / 2;
  minX = centerX - span * 0.55; maxX = centerX + span * 0.55;
  minY = centerY - span * 0.55; maxY = centerY + span * 0.55;
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const sx = (x) => pad.left + ((x - minX) / (maxX - minX)) * plotW;
  const sy = (y) => pad.top + ((maxY - y) / (maxY - minY)) * plotH;

  context.clearRect(0, 0, width, height);
  context.fillStyle = "#fbfcfb";
  context.fillRect(0, 0, width, height);
  context.lineWidth = 1;
  context.strokeStyle = "#dfe5e1";
  context.fillStyle = "#82908a";
  context.font = "10px Segoe UI, Microsoft YaHei UI, sans-serif";
  for (let i = 0; i <= 4; i++) {
    const x = pad.left + (plotW * i) / 4;
    const y = pad.top + (plotH * i) / 4;
    context.beginPath(); context.moveTo(x, pad.top); context.lineTo(x, height - pad.bottom); context.stroke();
    context.beginPath(); context.moveTo(pad.left, y); context.lineTo(width - pad.right, y); context.stroke();
  }
  context.textAlign = "center";
  context.fillText("主成分 1", pad.left + plotW / 2, height - 12);
  context.save();
  context.translate(12, pad.top + plotH / 2);
  context.rotate(-Math.PI / 2);
  context.fillText("主成分 2", 0, 0);
  context.restore();

  context.globalAlpha = 0.68;
  source.points_2d.forEach((point, index) => {
    const label = source.labels[index] ?? index;
    context.beginPath();
    context.arc(sx(point[0]), sy(point[1]), 3.1, 0, Math.PI * 2);
    context.fillStyle = state.palette[label % state.palette.length];
    context.fill();
    context.globalAlpha = 1;
    context.strokeStyle = "rgba(255,255,255,.75)";
    context.lineWidth = 0.7;
    context.stroke();
    context.globalAlpha = 0.68;
  });
  context.globalAlpha = 1;

  drawCentroids(context, source.kmeans_centroids_2d, sx, sy, "triangle", "#b76b25", 7);
  drawCentroids(context, source.adaptive_centroids_2d, sx, sy, "ring", "#a34542", 6);
  drawCentroids(context, source.gmm_centroids_2d, sx, sy, "diamond", "#2f6f8f", 7);
  drawCentroids(context, source.truth_2d, sx, sy, "square", "#17231d", 7);
}

function drawCentroids(context, points, sx, sy, shape, color, size) {
  if (!points) return;
  for (const point of points) {
    const x = sx(point[0]), y = sy(point[1]);
    context.save();
    context.translate(x, y);
    context.strokeStyle = color;
    context.fillStyle = color;
    context.lineWidth = 2;
    context.beginPath();
    if (shape === "diamond") {
      context.moveTo(0, -size); context.lineTo(size, 0); context.lineTo(0, size); context.lineTo(-size, 0); context.closePath(); context.fill();
    } else if (shape === "triangle") {
      context.moveTo(0, -size); context.lineTo(size, size * 0.8); context.lineTo(-size, size * 0.8); context.closePath(); context.stroke();
    } else if (shape === "ring") {
      context.arc(0, 0, size, 0, Math.PI * 2); context.stroke();
    } else {
      context.strokeRect(-size / 2, -size / 2, size, size); context.fillStyle = "#ffffff"; context.fillRect(-size / 2 + 1.5, -size / 2 + 1.5, size - 3, size - 3); context.strokeStyle = color; context.strokeRect(-size / 2, -size / 2, size, size);
    }
    context.restore();
  }
}

function showPlot(visible) { $("plotEmpty").classList.toggle("is-hidden", visible); }

function setBusy(busy, message) {
  const status = $("runStatus");
  status.className = `run-status is-visible${busy ? " is-loading" : ""}`;
  $("runStatusText").textContent = message;
  $("runButton").disabled = busy;
  $("csvFile").disabled = busy;
}

function setError(message) {
  const status = $("runStatus");
  status.className = "run-status is-visible is-error";
  $("runStatusText").textContent = message;
  $("runButton").disabled = false;
  $("csvFile").disabled = false;
}

function exportLatest() {
  if (!state.latest) return;
  const blob = new Blob([JSON.stringify(state.latest, null, 2)], { type: "application/json;charset=utf-8" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = state.view === "synthetic" ? "controlled-experiment.json" : "uploaded-clustering.json";
  link.click();
  URL.revokeObjectURL(link.href);
}

function formatNumber(value, digits) {
  if (!Number.isFinite(Number(value))) return "—";
  return Number(value).toFixed(digits);
}

window.addEventListener("DOMContentLoaded", init);
