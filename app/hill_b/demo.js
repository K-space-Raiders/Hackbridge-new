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

async function start() {
  const response = await fetch("../../verification/examples/hill_b.json");
  if (!response.ok) throw new Error("无法读取 hill_b 核验数据。");
  const report = await response.json();
  const groups = {disputed: report.disputed_points, aligned: report.aligned_points};
  const records = Object.entries(groups).flatMap(([kind, points]) =>
    points.map((point) => ({...point, kind, anchor: point.cv ?? point.vlm}))
  );
  const unit = report.x_axis.unit;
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
  byId("recovered-series").textContent = report.series.map((series) => series.name).join(" / ");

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
    if (!record) return;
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
        point.x_px >= 0 && point.x_px <= report.image_size.width &&
        point.y_px >= 0 && point.y_px <= report.image_size.height) {
      const marker = element("button", undefined, `marker ${record.kind}${point.projected ? " projected" : ""}`);
      marker.type = "button";
      marker.style.left = `${point.x_px / report.image_size.width * 100}%`;
      marker.style.top = `${point.y_px / report.image_size.height * 100}%`;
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
      select(records.find((item) => item.kind === button.dataset.filter));
    });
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
    const xPixel = (x) => left + x / 800 * (right - left);
    const yPixel = (y) => bottom - y / 80 * (bottom - top);
    context.font = "13px system-ui";
    context.strokeStyle = "#d8e3dc";
    context.fillStyle = "#52635b";
    context.textAlign = "right";
    context.textBaseline = "middle";
    for (let y = 0; y <= 80; y += 20) {
      context.beginPath();
      context.moveTo(left, yPixel(y));
      context.lineTo(right, yPixel(y));
      context.stroke();
      context.fillText(String(y), left - 8, yPixel(y));
    }
    context.textAlign = "center";
    for (let x = 0; x <= 800; x += 200) context.fillText(String(x), xPixel(x), bottom + 13);
    context.fillText(`${report.x_axis.name} (${unit})`, (left + right) / 2, height - 10);
    context.textAlign = "left";
    context.fillText(report.y_axis.name, left, 12);
    plotted.length = 0;
    for (const series of report.series) {
      context.strokeStyle = "#15674d";
      context.lineWidth = 2;
      context.beginPath();
      series.points.forEach((point, index) => {
        const x = xPixel(point.x), y = yPixel(point.y);
        if (index === 0) context.moveTo(x, y);
        else context.lineTo(x, y);
        const record = records.find((item) => item.kind === "aligned" &&
          item.series === series.name && item.cv?.x === point.x && item.cv?.y === point.y);
        plotted.push({x, y, record});
      });
      context.stroke();
    }
    for (const point of plotted) {
      context.beginPath();
      context.arc(point.x, point.y, point.record === selected ? 7 : 4, 0, Math.PI * 2);
      context.fillStyle = point.record === selected ? "#172822" : "#15674d";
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
  });

  byId("workspace").hidden = false;
  setFilter(filter);
  select(selected);
  new ResizeObserver(draw).observe(canvas);
}

start().catch((error) => {
  const message = byId("error");
  message.textContent = `${error.message} 请从仓库根目录启动本地 HTTP 服务后重试。`;
  message.hidden = false;
});
