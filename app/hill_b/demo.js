"use strict";

const byId = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("zh-CN", {maximumFractionDigits: 3});
const format = (value) => Number.isFinite(value) ? number.format(value) : "—";

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

const statusLabels = {ok: "已生成预测", partial: "部分可用", failed: "失败", empty: "无曲线点"};
const colors = ["#15674d", "#2c5ba2", "#8c417d", "#ad5b22"];
const sampleId = /^[a-z0-9_]+$/;
const imagePath = /^(?:chart\.png|samples\/[a-z0-9_]+\.jpg)$/;

async function loadJson(path, signal) {
  const response = await fetch(path, {signal});
  if (!response.ok) throw new Error("sample data unavailable");
  return response.json();
}

async function loadImage(sample, label) {
  const sourceImage = byId("source-image");
  if (!imagePath.test(sample.image)) throw new Error("invalid image path");
  sourceImage.width = sample.size.width;
  sourceImage.height = sample.size.height;
  sourceImage.alt = `${label} 的论文折线图`;
  sourceImage.src = sample.image;
  await sourceImage.decode();
  if (sourceImage.naturalWidth !== sample.size.width || sourceImage.naturalHeight !== sample.size.height) {
    throw new Error("image size does not match sample data");
  }
}

function attributionLink(text, url) {
  const link = element("a", text);
  link.href = url;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  link.setAttribute("aria-label", `${text}（在新标签页打开）`);
  return link;
}

function render(sample, mode, signal) {
  const {report, cv, vlm} = sample.runs[mode];
  const sourceImage = byId("source-image");
  const credit = byId("credit");
  const licenseUrl = sample.license === "CC0 1.0"
    ? "https://creativecommons.org/publicdomain/zero/1.0/"
    : "https://creativecommons.org/licenses/by/4.0/";
  credit.textContent = `${sample.credit}。 `;
  if (typeof sample.doi === "string" && /^https:\/\/doi\.org\/10\.\d+\/[^\s]+$/.test(sample.doi)) {
    credit.append(attributionLink("论文", sample.doi), " · ");
  }
  credit.append(attributionLink(sample.license, licenseUrl));
  const pathStatuses = byId("path-statuses");
  pathStatuses.replaceChildren();
  for (const [label, result] of [["CV · 内置 OCR", cv], ["VLM", vlm]]) {
    const card = element("article", undefined, "path-status");
    const title = element("div", undefined, "path-title");
    title.append(element("strong", label), element("span", statusLabels[result.state], `path-badge ${result.state}`));
    card.append(title, element("p", result.reason));
    pathStatuses.append(card);
  }
  pathStatuses.hidden = false;
  const groups = {disputed: report.disputed_points, aligned: report.aligned_points};
  const records = Object.entries(groups).flatMap(([kind, points]) =>
    points.map((point) => ({
      ...point,
      kind,
      anchor: (cv.state !== "failed" && point.cv) || (vlm.state !== "failed" && point.vlm) || null,
      markerPoint: [point.cv, point.vlm].find((reading) =>
        reading && Number.isFinite(reading.x_px) && Number.isFinite(reading.y_px) &&
        reading.x_px >= 0 && reading.x_px <= sample.size.width &&
        reading.y_px >= 0 && reading.y_px <= sample.size.height
      ),
    }))
  );
  const unit = sample.axis.x_axis.unit ?? "";
  const yUnit = sample.axis.y_axis.unit ?? "";
  const canvas = byId("recovered");
  const context = canvas.getContext("2d");
  const list = byId("records");
  const filters = Array.from(document.querySelectorAll("[data-filter]"));
  const details = byId("details");
  const overlayMode = byId("overlay-mode");
  const positionNote = element("p", "", "marker-note");
  const sourceJump = element("a", "回到原图", "mobile-jump");
  sourceJump.href = "#source-title";
  const plotted = [];
  let filter = groups.disputed.length ? "disputed" : "aligned";
  let selected = records[0];

  byId("aligned-count").textContent = groups.aligned.length;
  byId("disputed-count").textContent = groups.disputed.length;
  list.replaceChildren();
  list.scrollTop = 0;
  details.replaceChildren();
  byId("markers").replaceChildren();
  for (const button of filters) button.textContent = button.dataset.filter === "disputed" ? "待复核" : "两路对齐";
  canvas.hidden = report.series.length === 0;
  byId("empty-curve").hidden = report.series.length !== 0;
  const recoveredSeries = byId("recovered-series");
  recoveredSeries.replaceChildren();
  recoveredSeries.hidden = canvas.hidden;
  for (const [index, series] of report.series.entries()) {
    const entry = element("span");
    const dot = element("i", undefined, "dot");
    dot.style.backgroundColor = colors[index % colors.length];
    entry.append(dot, element("span", series.name ?? "未命名曲线"));
    recoveredSeries.append(entry);
  }

  function seriesName(record) {
    return record.series ?? record.vlm?.name ?? record.cv?.name ?? "未命名曲线";
  }

  function withUnit(value, axisUnit) {
    return `${format(value)}${Number.isFinite(value) && axisUnit ? ` ${axisUnit}` : ""}`;
  }

  function recordPosition(record) {
    if (record.anchor) return withUnit(record.anchor.x, unit);
    return record.marker ? "像素候选" : "无有效坐标";
  }

  function reading(label, point, state) {
    const card = element("div", undefined, "reading");
    card.append(element("strong", label));
    if (!point) {
      card.append(element("p", "无对应读数"));
      return card;
    }
    card.append(
      element("p", point.name ?? "未命名曲线"),
      element("p", state === "failed"
        ? "坐标无效，仅保留候选位置。"
        : `x ${withUnit(point.x, unit)} · y ${withUnit(point.y, yUnit)}`),
    );
    if (Number.isFinite(point.x_px) && Number.isFinite(point.y_px)) {
      card.append(element("p", `${point.projected ? "反投影" : "原图像素"} (${format(point.x_px)}, ${format(point.y_px)})`));
    }
    return card;
  }

  function visibleMarkers() {
    return records.filter((record) => record.marker && !record.marker.hidden);
  }

  function sameLocation(a, b) {
    return a.markerPoint.x_px === b.markerPoint.x_px && a.markerPoint.y_px === b.markerPoint.y_px;
  }

  function updateMarkers() {
    const mode = overlayMode.value;
    for (const record of records) {
      if (!record.marker) continue;
      const isSelected = record === selected;
      record.marker.hidden = mode === "none" || (mode === "selected" ? !isSelected : record.kind !== filter);
      record.marker.classList.toggle("selected", isSelected);
      record.marker.setAttribute("aria-pressed", String(isSelected));
    }
    sourceJump.hidden = !selected?.marker || mode === "none";
    if (!selected?.marker) {
      positionNote.textContent = "这条记录没有可用的原图位置。";
    } else if (mode === "none") {
      positionNote.textContent = "图上标记已隐藏。";
    } else {
      const count = visibleMarkers().filter((record) => sameLocation(record, selected)).length;
      positionNote.textContent = count > 1 ? `这里有 ${count} 条记录，重复点击标记可切换。` : "";
    }
    positionNote.hidden = !positionNote.textContent;
  }

  function selectMarker(event, record) {
    if (event.detail === 0) {
      select(record, true);
      return;
    }
    const bounds = sourceImage.getBoundingClientRect();
    const distance = ({markerPoint}) => Math.hypot(
      event.clientX - bounds.left - markerPoint.x_px / sample.size.width * bounds.width,
      event.clientY - bounds.top - markerPoint.y_px / sample.size.height * bounds.height,
    );
    const candidates = visibleMarkers();
    const nearest = candidates.reduce((best, next) => distance(next) < distance(best) ? next : best, record);
    const overlapping = candidates.filter((item) => sameLocation(item, nearest));
    select(overlapping[(overlapping.indexOf(selected) + 1) % overlapping.length], true);
  }

  function select(record, fromChart = false) {
    if (record && filter !== record.kind) setFilter(record.kind);
    selected = record;
    updateMarkers();
    for (const item of records) {
      item.row.setAttribute("aria-current", String(item === record));
    }
    if (!record) {
      details.replaceChildren(element("p", "这组没有可查看的记录。", "detail-reason"));
      draw();
      return;
    }
    const state = record.kind === "aligned" ? "两路对齐" : "待复核";
    const reason = record.reason ?? (record.match === "trajectory"
      ? "两条曲线的轨迹一致，且这对读数在容差内。"
      : "两路读数在横纵坐标容差内。");
    const cards = element("div", undefined, "readings");
    cards.append(reading("CV", record.cv, cv.state), reading("VLM", record.vlm, vlm.state));
    details.replaceChildren(
      element("span", state, `detail-status ${record.kind}`),
      element("h3", `${seriesName(record)} · ${recordPosition(record)}`),
      element("p", reason, "detail-reason"),
      cards,
    );
    if (record.delta) details.append(element("p", `VLM − CV · Δx ${withUnit(record.delta.x, unit)} · Δy ${withUnit(record.delta.y, yUnit)}`, "delta"));
    details.append(positionNote, sourceJump);
    draw();
    if (fromChart) {
      const row = record.row.getBoundingClientRect();
      const view = list.getBoundingClientRect();
      if (row.top < view.top || row.bottom > view.bottom) list.scrollTop += row.top - view.top;
      if (window.matchMedia("(max-width: 690px)").matches) details.scrollIntoView({block: "nearest"});
    }
  }

  function setFilter(kind) {
    filter = kind;
    for (const button of filters) button.setAttribute("aria-pressed", String(button.dataset.filter === filter));
    for (const item of records) item.listItem.hidden = item.kind !== filter;
    list.scrollTop = 0;
  }

  for (const record of records) {
    const item = element("li");
    const row = element("button");
    row.type = "button";
    row.append(
      element("strong", seriesName(record)),
      element("span", "", "record-x"),
      element("span", record.reason ?? "读数在容差内", "record-reason"),
    );
    row.addEventListener("click", (event) => {
      select(record);
      if (event.detail > 0 && window.matchMedia("(max-width: 690px)").matches) {
        details.scrollIntoView({block: "nearest"});
      }
    });
    item.append(row);
    list.append(item);
    record.listItem = item;
    record.row = row;

    const point = record.markerPoint;
    if (point) {
      const marker = element("button", undefined, `marker ${record.kind}${point.projected ? " projected" : ""}`);
      marker.type = "button";
      marker.style.left = `${point.x_px / sample.size.width * 100}%`;
      marker.style.top = `${point.y_px / sample.size.height * 100}%`;
      byId("markers").append(marker);
      record.marker = marker;
      marker.setAttribute("aria-label", `${record.kind === "disputed" ? "待复核" : "两路对齐"} ${seriesName(record)}，${recordPosition(record)}`);
      marker.addEventListener("click", (event) => selectMarker(event, record));
    }
    row.children[1].textContent = recordPosition(record);
  }

  for (const button of filters) {
    const count = groups[button.dataset.filter].length;
    button.textContent += ` ${count}`;
    button.disabled = count === 0;
    button.addEventListener("click", () => {
      if (filter === button.dataset.filter) return;
      setFilter(button.dataset.filter);
      select(records.find((item) => item.kind === button.dataset.filter));
    }, {signal});
  }

  function draw() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    const left = 49, right = width - 21, top = 25, bottom = height - 44;
    const [xMin, xMax] = sample.axis.x_axis.range;
    const [yMin, yMax] = sample.axis.y_axis.range;
    const xPixel = (x) => left + (x - xMin) / (xMax - xMin) * (right - left);
    const yPixel = (y) => bottom - (y - yMin) / (yMax - yMin) * (bottom - top);
    context.font = "13px system-ui";
    context.strokeStyle = "#d8e3dc";
    context.fillStyle = "#52635b";
    context.textAlign = "right";
    context.textBaseline = "middle";
    for (let i = 0; i <= 4; i += 1) {
      const y = yMin + (yMax - yMin) * i / 4;
      context.beginPath();
      context.moveTo(left, yPixel(y));
      context.lineTo(right, yPixel(y));
      context.stroke();
      context.fillText(format(y), left - 8, yPixel(y));
    }
    context.textAlign = "center";
    for (let i = 0; i <= 4; i += 1) {
      const x = xMin + (xMax - xMin) * i / 4;
      context.fillText(format(x), xPixel(x), bottom + 13);
    }
    context.fillText(`${sample.axis.x_axis.name}${unit ? ` (${unit})` : ""}`, (left + right) / 2, height - 10);
    context.textAlign = "left";
    context.fillText(`${sample.axis.y_axis.name}${yUnit ? ` (${yUnit})` : ""}`, left, 12, right - left);
    plotted.length = 0;
    for (const [seriesIndex, series] of report.series.entries()) {
      const color = colors[seriesIndex % colors.length];
      context.strokeStyle = color;
      context.lineWidth = 2;
      context.beginPath();
      const disputedX = groups.disputed.filter((point) => (point.series ?? point.vlm?.name ?? point.cv?.name) === series.name)
        .map((point) => point.vlm?.x ?? point.cv?.x).filter(Number.isFinite);
      series.points.forEach((point, index) => {
        const x = xPixel(point.x), y = yPixel(point.y);
        if (index === 0 || disputedX.some((value) => series.points[index - 1].x < value && value < point.x)) context.moveTo(x, y);
        else context.lineTo(x, y);
        const record = records.find((item) => item.kind === "aligned" &&
          item.series === series.name && item.cv?.x === point.x && item.cv?.y === point.y);
        plotted.push({x, y, record, color});
      });
      context.stroke();
    }
    for (const point of plotted) {
      context.beginPath();
      context.arc(point.x, point.y, point.record === selected ? 7 : 4, 0, Math.PI * 2);
      context.fillStyle = point.record === selected ? "#172822" : point.color;
      context.fill();
    }
  }

  canvas.addEventListener("click", (event) => {
    const box = canvas.getBoundingClientRect();
    const x = event.clientX - box.left, y = event.clientY - box.top;
    const closest = plotted.filter((point) => point.record).reduce((best, point) =>
      Math.hypot(x - point.x, y - point.y) < Math.hypot(x - best.x, y - best.y) ? point : best,
    {x: Infinity, y: Infinity});
    if (closest.record && Math.hypot(x - closest.x, y - closest.y) <= 15) select(closest.record, true);
  }, {signal});

  overlayMode.addEventListener("change", updateMarkers, {signal});
  byId("workspace").hidden = false;
  setFilter(filter);
  select(selected);
  const observer = new ResizeObserver(draw);
  observer.observe(canvas);
  signal.addEventListener("abort", () => observer.disconnect(), {once: true});
}

async function start() {
  const manifest = await loadJson("samples/index.json");
  if (!Array.isArray(manifest) || !manifest.length ||
      manifest.some((entry) => typeof entry?.id !== "string" || !sampleId.test(entry.id) || typeof entry.label !== "string") ||
      new Set(manifest.map((entry) => entry.id)).size !== manifest.length) {
    throw new Error("invalid sample manifest");
  }
  const select = byId("sample-select");
  const mode = byId("mode-select");
  for (const entry of manifest) {
    const option = element("option", entry.label);
    option.value = entry.id;
    select.append(option);
  }
  select.disabled = false;
  let active;
  const cache = new Map();

  async function switchSample() {
    active?.abort();
    active = new AbortController();
    const {signal} = active;
    const id = select.value;
    byId("workspace").hidden = true;
    byId("path-statuses").hidden = true;
    byId("credit").replaceChildren();
    byId("error").hidden = true;
    byId("loading").hidden = false;
    byId("sample-title").textContent = select.selectedOptions[0].textContent;
    byId("aligned-count").textContent = "—";
    byId("disputed-count").textContent = "—";
    try {
      const sample = cache.get(id) ?? await loadJson(`samples/${id}.json`, signal);
      if (signal.aborted) return;
      try {
        await loadImage(sample, select.selectedOptions[0].textContent);
      } catch {
        if (!signal.aborted) showError("image");
        return;
      }
      if (signal.aborted) return;
      cache.set(id, sample);
      render(sample, mode.value, signal);
    } catch {
      if (!signal.aborted) showError();
    } finally {
      if (!signal.aborted) byId("loading").hidden = true;
    }
  }

  select.addEventListener("change", switchSample);
  mode.addEventListener("change", switchSample);
  await switchSample();
}

function showError(kind) {
  const message = byId("error");
  if (location.protocol === "file:") {
    message.textContent = "请按离线包里的说明启动本地服务，再通过浏览器打开演示。";
  } else {
    message.textContent = kind === "image"
      ? "这张论文图加载失败。可以切换样本或刷新页面重试。"
      : "演示数据加载失败。请刷新页面重试。";
  }
  message.hidden = false;
  byId("loading").hidden = true;
}

start().catch(showError);
