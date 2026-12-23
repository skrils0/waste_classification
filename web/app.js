const byId = (id) => document.getElementById(id);
const percent = new Intl.NumberFormat("ru", { style: "percent", maximumFractionDigits: 1 });
const number = new Intl.NumberFormat("ru", { maximumFractionDigits: 1 });
const photoInputs = [byId("photo"), byId("camera")];
const dropZone = byId("dropZone");
const preview = byId("preview");
const analyzeButton = byId("analyze");

let metadata;
let photo;
let previewUrl;
let request;

function node(tag, content, className) {
  const item = document.createElement(tag);
  if (content !== undefined) item.textContent = content;
  if (className) item.className = className;
  return item;
}

function status(message, error = false) {
  byId("status").textContent = message;
  byId("status").classList.toggle("error", error);
}

function setBusy(busy) {
  analyzeButton.disabled = busy || !photo || !metadata;
  analyzeButton.textContent = busy ? "Модели анализируют фото…" : "Сравнить модели";
}

function resetResult() {
  request?.abort();
  request = undefined;
  byId("results").hidden = true;
  status("");
  setBusy(false);
}

function choosePhoto(next) {
  resetResult();
  photo = undefined;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = undefined;
  preview.hidden = true;
  preview.removeAttribute("src");
  byId("fileName").hidden = true;
  document.querySelectorAll(".sample").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.url === next?.url));
  });

  if (next?.file && !next.file.size) {
    status("Выберите непустую фотографию.", true);
  } else if (next) {
    photo = next;
    previewUrl = next.file ? URL.createObjectURL(next.file) : next.url;
    preview.src = previewUrl;
    preview.alt = next.name;
    preview.hidden = false;
    byId("fileName").textContent = `Фото выбрано: ${next.name}`;
    byId("fileName").hidden = false;
  }
  setBusy(false);
}

preview.addEventListener("error", () => { preview.hidden = true; });
for (const input of photoInputs) {
  input.addEventListener("change", () => {
    const file = input.files[0];
    if (!file) return;
    for (const other of photoInputs) {
      if (other !== input) other.value = "";
    }
    choosePhoto({ file, name: file.name || "Фотография" });
  });
}
document.addEventListener("paste", (event) => {
  const file = Array.from(event.clipboardData?.files ?? []).find((item) => item.type.startsWith("image/"));
  if (file) {
    event.preventDefault();
    choosePhoto({ file, name: file.name || "Фото из буфера обмена" });
  }
});
byId("mode").addEventListener("change", resetResult);
dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("dragging");
});
dropZone.addEventListener("dragleave", (event) => {
  if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove("dragging");
});
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("dragging");
  const file = event.dataTransfer.files[0];
  if (file) choosePhoto({ file, name: file.name });
});

function modeLabel(model) {
  return model.augmented ? "С аугментацией" : "Без аугментации";
}

function classLabel(key) {
  return metadata.classes[key] ?? key;
}

function track(value) {
  const bar = node("div", undefined, "track");
  bar.setAttribute("aria-hidden", "true");
  const fill = node("i");
  fill.style.width = `${100 * value}%`;
  bar.append(fill);
  return bar;
}

function renderPredictions(predictions) {
  const cards = predictions.map((model) => {
    const card = node("article", undefined, `panel prediction-card model-${model.key.split("_")[0]}`);
    const header = node("div", undefined, "card-top");
    header.append(node("strong", model.name), node("span", modeLabel(model)));
    const list = node("ul", undefined, "probabilities");
    for (const [key, value] of Object.entries(model.probabilities)) {
      const row = node("li");
      row.append(node("span", classLabel(key)), track(value), node("output", percent.format(value)));
      list.append(row);
    }
    card.append(header, node("h4", classLabel(model.prediction)),
      node("p", `Уверенность ${percent.format(model.confidence)}`, "muted"), list);
    return card;
  });
  const distinct = new Set(predictions.map((model) => model.prediction));
  byId("agreement").textContent = distinct.size === 1
    ? `Модели согласны · ${classLabel(predictions[0].prediction)}`
    : `Ответы различаются · ${Array.from(distinct, classLabel).join(", ")}`;
  byId("predictionCards").replaceChildren(...cards);
  byId("results").hidden = false;
  byId("result-title").focus();
}

async function preparePhoto(file) {
  const limit = 10 * 1024 * 1024;
  const image = new Image();
  const url = URL.createObjectURL(file);
  try {
    await new Promise((resolve, reject) => {
      image.onload = resolve;
      image.onerror = reject;
      image.src = url;
    });
    const supported = /^(image\/(jpeg|png|webp|heic|heif))$/i.test(file.type) || /\.(jpe?g|png|webp|heic|heif)$/i.test(file.name);
    if (supported && file.size <= limit && image.naturalWidth * image.naturalHeight <= 25_000_000) return file;
    const scale = Math.min(1, 2000 / Math.max(image.naturalWidth, image.naturalHeight));
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
    canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
    const compressed = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
    if (compressed && compressed.size <= limit) return compressed;
  } catch {
    // HEIC images may be supported only by the server.
  } finally {
    URL.revokeObjectURL(url);
  }
  if (file.size <= limit) return file;
  throw new Error("Фото больше 10 МБ. Выберите снимок меньшего размера.");
}

analyzeButton.addEventListener("click", async () => {
  if (!photo || request) return;

  const controller = new AbortController();
  request = controller;
  const mode = document.querySelector('input[name="mode"]:checked').value;
  const selectedPhoto = photo;
  setBusy(true);
  status("Обработка фотографии. Первая загрузка моделей может занять несколько секунд.");

  try {
    let image = selectedPhoto.file;
    if (image) {
      image = await preparePhoto(image);
    } else {
      const sample = await fetch(selectedPhoto.url, { signal: controller.signal });
      if (!sample.ok) throw new Error("Не удалось загрузить готовый пример.");
      image = await sample.blob();
    }
    const response = await fetch("/api/predict", {
      method: "POST",
      body: image,
      headers: { "X-Model-Mode": mode },
      signal: controller.signal,
    });
    if (!response.headers.get("content-type")?.includes("application/json")) {
      throw new Error("Сервер временно недоступен. Попробуйте ещё раз через несколько секунд.");
    }
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    if (request === controller) {
      renderPredictions(data.predictions);
      status("");
    }
  } catch (error) {
    if (request === controller) status(error instanceof TypeError ? "Сервер недоступен. Проверьте запуск сайта." : error.message, true);
  } finally {
    if (request === controller) {
      request = undefined;
      setBusy(false);
    }
  }
});

function renderSamples(samples) {
  const names = { bottle: "Пластик", cardboard: "Картон", glass: "Стекло", metal: "Металл", paper: "Бумага" };
  for (const sample of samples) {
    const button = node("button", undefined, "sample");
    button.type = "button";
    button.title = sample.name;
    button.setAttribute("aria-label", sample.name);
    button.setAttribute("aria-pressed", "false");
    button.dataset.url = sample.url;
    const image = node("img");
    image.src = sample.url;
    image.alt = "";
    const key = sample.url.split("/").pop().split(".")[0];
    button.append(image, node("span", names[key] ?? sample.name));
    button.addEventListener("click", () => choosePhoto(sample));
    byId("sampleList").append(button);
  }
  byId("examples").hidden = !samples.length;
}

function addRow(table, labels, header = false) {
  const row = node("tr");
  for (const [index, label] of labels.entries()) {
    const cell = node(header || index === 0 ? "th" : "td", label);
    if (cell.tagName === "TH") cell.scope = header ? "col" : "row";
    row.append(cell);
  }
  table.append(row);
  return row;
}

function renderDiagnostic(model) {
  const { classes, confusion_matrix: matrix } = model.metrics;
  const labels = classes.map((key) => key === "trash" ? "Прочее" : classLabel(key));
  const table = node("table", undefined, "matrix-table");
  table.append(node("caption", "Матрица ошибок"));
  addRow(table, ["Класс", ...labels], true);
  const max = Math.max(...matrix.flat(), 1);
  matrix.forEach((values, i) => {
    const row = addRow(table, [labels[i], ...values]);
    values.forEach((count, j) => {
      const cell = row.children[j + 1];
      cell.style.setProperty("--heat", (count / max) * 0.39);
      cell.title = `Фактически ${labels[i]}, модель выбрала ${labels[j]}`;
    });
  });
  byId("matrix").replaceChildren(table, node("p", "Строки — фактические классы. Столбцы — ответы модели.", "muted matrix-key"));

  const learning = byId("learning");
  learning.hidden = !model.learning;
  if (model.learning) learning.querySelector("img").src = model.learning;
}

function renderBenchmark(models) {
  const measured = models.filter((model) => model.metrics);
  if (!measured.length) {
    byId("benchmarkInfo").textContent = "Сохранённые метрики отсутствуют. Запустите оценку моделей из проекта.";
    return;
  }
  const best = measured.reduce((first, second) => first.metrics.accuracy >= second.metrics.accuracy ? first : second);
  const count = best.metrics.confusion_matrix.flat().reduce((sum, value) => sum + value, 0);
  byId("benchmarkInfo").textContent = `${count} снимков TrashNet в тестовой выборке. Ниже — доля правильных ответов.`;
  const table = node("table");
  addRow(table, ["Вариант", "Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)", "Обучение, с"], true);
  const select = byId("diagnosticModel");

  for (const model of measured) {
    const card = node("article", undefined, model === best ? "panel metric best" : "panel metric");
    card.append(node("h3", model.name), node("p", modeLabel(model), "muted"),
      node("p", percent.format(model.metrics.accuracy), "metric-number"),
      track(model.metrics.accuracy));
    if (model === best) card.append(node("span", "Лучшая точность", "leader"));
    byId("metricCards").append(card);

    const m = model.metrics;
    addRow(table, [`${model.name} · ${modeLabel(model)}`,
      ...[m.accuracy, m.precision, m.recall, m.f1_score].map((value) => percent.format(value)),
      number.format(m.training_time)]);
    const option = node("option", `${model.name} · ${modeLabel(model)}`);
    option.value = model.key;
    select.append(option);
  }
  byId("metricTable").append(table);
  select.value = best.key;
  select.addEventListener("change", () => renderDiagnostic(measured.find((model) => model.key === select.value)));
  renderDiagnostic(best);
  byId("metricDetails").hidden = false;
}

async function init() {
  try {
    const response = await fetch("/api/meta");
    if (!response.ok) throw new Error("Метаданные недоступны.");
    metadata = await response.json();
    renderSamples(metadata.samples);
    renderBenchmark(metadata.models);
    byId("classes").replaceChildren(...Object.values(metadata.classes).map((label) => node("span", label)));
    setBusy(false);
  } catch {
    status("Не удалось загрузить данные проекта. Проверьте запуск сайта и обновите страницу.", true);
  }
}

init();
