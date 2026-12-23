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

async function loadJson(path, signal) {
  const response = await fetch(path, {signal});
  if (!response.ok) throw new Error(`无法读取 ${path}。`);
  return response.json();
}

function render(sample, mode, signal) {
  const {report, cv, vlm} = sample.runs[mode];
  const sourceImage = byId("source-image");
  sourceImage.width = sample.size.width;
  sourceImage.height = sample.size.height;
  sourceImage.alt = `${byId("sample-title").textContent} 的论文折线图`;
  sourceImage.src = sample.image;
  const credit = byId("credit");
  const paper = element("a", "论文");
  paper.href = sample.doi;
  const license = element("a", sample.license);
  license.href = sample.license === "CC0 1.0"
    ? "https://creativecommons.org/publicdomain/zero/1.0/"
    : "https://creativecommons.org/licenses/by/4.0/";
  credit.replaceChildren(document.createTextNode(`${sample.credit}。 `), paper, " · ", license);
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
    points.map((point) => ({...point, kind, anchor: point.cv ?? point.vlm}))
  );
  const unit = sample.axis.x_axis.unit ?? "";
  const canvas = byId("recovered");
  const context = canvas.getContext("2d");
  const list = byId("records");
  const filters = Array.from(document.querySelectorAll("[data-filter]"));
  const details = byId("details");
  const plotted = [];
  let filter = "disputed";
  let selected = records[0];

  byId("aligned-count").textContent = groups.aligned.length;
  byId("disputed-count").textContent = groups.disputed.length;
  list.replaceChildren();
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

  function reading(label, point) {
    const card = element("div", undefined, "reading");
    card.append(element("strong", label));
    if (!point) {
      card.append(element("p", "无对应读数"));
      return card;
    }
    card.append(
      element("p", point.name ?? "未命名曲线"),
      element("p", `x ${format(point.x)} ${unit} · y ${format(point.y)}`),
    );
    if (Number.isFinite(point.x_px) && Number.isFinite(point.y_px)) {
      card.append(element("p", `${point.projected ? "反投影" : "原图像素"} (${format(point.x_px)}, ${format(point.y_px)})`));
    }
    return card;
  }

  function select(record, fromChart = false) {
    if (!record) {
      selected = null;
      details.replaceChildren(element("p", "这组没有可查看的记录。", "detail-reason"));
      draw();
      return;
    }
    if (filter !== record.kind) setFilter(record.kind);
    selected = record;
    const state = record.kind === "aligned" ? "两路对齐" : "待复核";
    const reason = record.reason ?? (record.match === "trajectory"
      ? "两条曲线的轨迹一致，且这对读数在容差内。"
      : "两路读数在横纵坐标容差内。");
    const cards = element("div", undefined, "readings");
    cards.append(reading("CV", record.cv), reading("VLM", record.vlm));
    details.replaceChildren(
      element("span", state, `detail-status ${record.kind}`),
      element("h3", `${seriesName(record)} · ${format(record.anchor?.x)} ${unit}`),
      element("p", reason, "detail-reason"),
      cards,
    );
    if (record.delta) details.append(element("p", `VLM − CV · Δx ${format(record.delta.x)} ${unit} · Δy ${format(record.delta.y)}`, "delta"));
    for (const item of records) {
      item.marker?.classList.toggle("selected", item === record);
      item.marker?.setAttribute("aria-pressed", String(item === record));
      item.row?.setAttribute("aria-current", String(item === record));
    }
    draw();
    if (fromChart && window.matchMedia("(max-width: 690px)").matches) {
      details.scrollIntoView({block: "nearest"});
    }
  }

  function setFilter(kind) {
    filter = kind;
    for (const button of filters) button.setAttribute("aria-pressed", String(button.dataset.filter === filter));
    for (const item of records) item.listItem.hidden = item.kind !== filter;
  }

  for (const record of records) {
    const item = element("li");
    const row = element("button");
    row.type = "button";
    row.append(
      element("strong", seriesName(record)),
      element("span", `${format(record.anchor?.x)} ${unit}`, "record-x"),
      element("span", record.reason ?? "读数在容差内", "record-reason"),
    );
    row.addEventListener("click", () => select(record));
    item.append(row);
    list.append(item);
    record.listItem = item;
    record.row = row;

    const point = record.anchor;
    if (point && Number.isFinite(point.x_px) && Number.isFinite(point.y_px) &&
        point.x_px >= 0 && point.x_px <= sample.size.width &&
        point.y_px >= 0 && point.y_px <= sample.size.height) {
      const marker = element("button", undefined, `marker ${record.kind}${point.projected ? " projected" : ""}`);
      marker.type = "button";
      marker.style.left = `${point.x_px / sample.size.width * 100}%`;
      marker.style.top = `${point.y_px / sample.size.height * 100}%`;
      marker.setAttribute("aria-label", `${record.kind === "disputed" ? "待复核" : "两路对齐"} ${seriesName(record)}，${format(point.x)} ${unit}`);
      marker.addEventListener("click", () => select(record, true));
      byId("markers").append(marker);
      record.marker = marker;
    }
  }

  for (const button of filters) {
    button.textContent += ` ${groups[button.dataset.filter].length}`;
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
    context.fillText(sample.axis.y_axis.name, left, 12, right - left);
    plotted.length = 0;
    for (const [seriesIndex, series] of report.series.entries()) {
      const color = colors[seriesIndex % colors.length];
      context.strokeStyle = color;
      context.lineWidth = 2;
      context.beginPath();
      series.points.forEach((point, index) => {
        const x = xPixel(point.x), y = yPixel(point.y);
        if (index === 0) context.moveTo(x, y);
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
    const closest = plotted.reduce((best, point) =>
      Math.hypot(x - point.x, y - point.y) < Math.hypot(x - best.x, y - best.y) ? point : best,
    {x: Infinity, y: Infinity});
    if (Math.hypot(x - closest.x, y - closest.y) <= 15) select(closest.record, true);
  }, {signal});

  byId("workspace").hidden = false;
  setFilter(filter);
  select(selected);
  const observer = new ResizeObserver(draw);
  observer.observe(canvas);
  signal.addEventListener("abort", () => observer.disconnect(), {once: true});
}

async function start() {
  const manifest = await loadJson("samples/index.json");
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
    byId("error").hidden = true;
    byId("loading").hidden = false;
    byId("sample-title").textContent = select.selectedOptions[0].textContent;
    byId("aligned-count").textContent = "—";
    byId("disputed-count").textContent = "—";
    try {
      const sample = cache.get(id) ?? await loadJson(`samples/${id}.json`, signal);
      if (signal.aborted) return;
      cache.set(id, sample);
      render(sample, mode.value, signal);
    } catch (error) {
      if (!signal.aborted) showError(error);
    } finally {
      if (!signal.aborted) byId("loading").hidden = true;
    }
  }

  select.addEventListener("change", switchSample);
  mode.addEventListener("change", switchSample);
  await switchSample();
}

function showError(error) {
  const message = byId("error");
  message.textContent = `${error.message} 请从仓库根目录启动本地 HTTP 服务后重试。`;
  message.hidden = false;
  byId("loading").hidden = true;
}

start().catch(showError);
