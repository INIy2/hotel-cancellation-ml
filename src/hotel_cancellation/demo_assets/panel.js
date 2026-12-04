"use strict";

const byId = (id) => document.getElementById(id);
const buttons = {
  start: byId("start"),
  warmup: byId("warmup"),
  predict: byId("predict"),
};
const numbers = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 4 });
const percent = new Intl.NumberFormat("ru-RU", { style: "percent", maximumFractionDigits: 2 });
const riskLabels = { low: "Низкий риск", medium: "Средний риск", high: "Высокий риск" };
const display = (value) => typeof value === "number" ? numbers.format(value) : "—";
const text = (id, value) => { byId(id).textContent = value; };
const pending = new Set();
const examplePicker = byId("booking-example");
const randomExample = byId("random-example");
let refreshRunning = false;
let mlflowReady = false;
let experimentLoaded = false;

async function request(path, method = "GET") {
  const headers = method === "POST" ? { "X-Demo-Panel": "1" } : {};
  const response = await fetch(path, { method, headers, cache: "no-store" });
  const result = await response.json();
  if (!response.ok) throw new Error(result.detail || `HTTP ${response.status}`);
  return result;
}

function indicator(name, ready, label) {
  const target = byId(`${name}-status`);
  target.textContent = label;
  target.classList.toggle("ready", ready);
}

function cell(tag, value) {
  const node = document.createElement(tag);
  node.textContent = value;
  return node;
}

async function loadExperiments() {
  try {
    const result = await request("/experiments");
    const tbody = byId("experiments");
    tbody.replaceChildren();
    for (const step of ["S3", "S8"]) {
      const run = result.steps[step];
      const row = tbody.insertRow();
      const link = document.createElement("a");
      link.textContent = step;
      if (run) {
        link.href = `http://127.0.0.1:5000/#/experiments/${encodeURIComponent(result.experiment_id)}/runs/${encodeURIComponent(run.run_id)}?workflowType=machine_learning`;
        link.target = "_blank";
        link.rel = "noopener";
      }
      row.insertCell().append(link);
      row.append(cell("td", display(run?.cv_roc_auc)), cell("td", display(run?.holdout_roc_auc)));
    }
    byId("open-experiments").href = `http://127.0.0.1:5000/#/experiments/${encodeURIComponent(result.experiment_id)}/runs?workflowType=machine_learning`;
    experimentLoaded = Object.keys(result.steps).length > 0;
  } catch (error) {
    const row = document.createElement("tr");
    const errorCell = cell("td", error.message);
    errorCell.colSpan = 3;
    row.append(errorCell);
    byId("experiments").replaceChildren(row);
  }
}

async function refresh() {
  if (refreshRunning) return;
  refreshRunning = true;
  try {
    const { api, grafana, mlflow, prometheus, jobs } = await request("/status");
    const ready = Boolean(api.model_loaded);
    indicator("api", ready, ready ? `Модель ${api.model_version} готова` : api.status ? "Нет модели" : "Остановлен");
    indicator("grafana", grafana, grafana ? "Готова" : "Остановлена");
    indicator("mlflow", mlflow, mlflow ? "Готов" : "Остановлен");
    indicator("prometheus", prometheus, prometheus ? "Готов" : "Остановлен");
    for (const action of ["start", "warmup"]) {
      const job = jobs[action];
      buttons[action].disabled = pending.has(action) || job.state === "running" || (action === "warmup" && !ready);
    }
    buttons.predict.disabled = !ready || !examplePicker.value || pending.has("predict");
    randomExample.disabled = buttons.predict.disabled || examplePicker.options.length < 2;
    const start = jobs.start;
    if (start.state !== "idle") {
      text("launch-message", start.message || "Запущено");
    } else if (ready && mlflow && grafana && prometheus) {
      text("launch-message", "Запущено");
    }

    const warmup = jobs.warmup;
    if (warmup.state !== "idle") {
      text("warmup-message", warmup.message || "Прогнозы завершены");
    }
    if (!mlflow) experimentLoaded = false;
    if (mlflow && (!mlflowReady || !experimentLoaded)) void loadExperiments();
    mlflowReady = mlflow;
    if (prometheus) {
      const values = await request("/metrics-summary");
      text("rps", display(values.rps));
      text("p95", values.p95 === null ? "—" : `${display(values.p95 * 1000)} мс`);
      text("metrics-message", values.rps === null ? "Подготовь графики и дождись сбора метрик." : "");
    } else {
      text("rps", "—");
      text("p95", "—");
      text("metrics-message", "Prometheus недоступен.");
    }
  } catch (error) {
    text("launch-message", `Не удалось обновить статусы. ${error.message}`);
  } finally {
    refreshRunning = false;
  }
}

async function startAction(action, messageId) {
  if (pending.has(action)) return;
  pending.add(action);
  buttons[action].disabled = true;
  text(messageId, "Запускаю…");
  try {
    await request(`/actions/${action}`, "POST");
  } catch (error) {
    text(messageId, error.message);
  } finally {
    pending.delete(action);
    void refresh();
  }
}

buttons.start.addEventListener("click", () => startAction("start", "launch-message"));
buttons.warmup.addEventListener("click", () => startAction("warmup", "warmup-message"));
randomExample.addEventListener("click", () => {
  if (pending.has("predict")) return;
  const choices = Array.from(examplePicker.options).filter((row) => row.value !== examplePicker.value);
  if (!choices.length) return;
  examplePicker.value = choices[Math.floor(Math.random() * choices.length)].value;
  void sendExample();
});

async function loadBookingExamples() {
  try {
    const cases = (await request("/booking-examples")).filter(({ id }) => id !== "city-group");
    if (!cases.length) throw new Error("Список примеров пуст.");
    examplePicker.replaceChildren(...cases.map(({ label, id }) => new Option(label, id)));
    examplePicker.disabled = false;
  } catch (error) {
    examplePicker.options[0].text = "Примеры не загрузились";
    text("trace-error", error.message);
  }
}

async function sendExample() {
  const example = examplePicker.value;
  if (!example || pending.has("predict")) return;
  pending.add("predict");
  buttons.predict.disabled = true;
  randomExample.disabled = true;
  examplePicker.disabled = true;
  const score = byId("forecast-score");
  score.hidden = true;
  text("request-id", "Отправляю бронь…");
  text("sent-example", "");
  text("trace-error", "");
  for (const field of ["response", "log", "postgres"]) text(field, "Ожидает ответа");
  try {
    const result = await request(`/actions/predict?example=${encodeURIComponent(example)}`, "POST");
    const { cancel_proba, risk_segment } = result.response;
    score.dataset.risk = risk_segment;
    text("score-percent", percent.format(cancel_proba));
    text("score-risk", riskLabels[risk_segment]);
    score.hidden = false;
    text("sent-example", result.example);
    text("request-id", `X-Request-ID  ${result.request_id}`);
    for (const field of ["response", "log", "postgres"]) {
      text(field, result[field] ? JSON.stringify(result[field], null, 2) : "Запись не найдена");
    }
    text("trace-error", result.trace_error || "");
  } catch (error) {
    text("request-id", "Прогноз не получен.");
    text("trace-error", error.message);
  } finally {
    pending.delete("predict");
    examplePicker.disabled = false;
    void refresh();
  }
}

buttons.predict.addEventListener("click", sendExample);

void loadBookingExamples().then(refresh);
setInterval(refresh, 2500);
