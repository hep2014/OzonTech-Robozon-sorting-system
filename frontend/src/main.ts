import "./styles.css";

type FileKind = "cad" | "images";
type TabId = "image" | "cad";

type StoredFile = {
  id: string;
  name: string;
  kind: FileKind;
  size_bytes: number;
  created_at: string;
  preview_url: string;
};

type StorageResponse = {
  cad: StoredFile[];
  images: StoredFile[];
};

type HealthResponse = {
  status: string;
  service: string;
  version: string;
  pybullet: boolean;
  mode: string;
};

type PipelineRun = {
  run_id: string;
  created_at: string;
  source_type: string;
  source: Record<string, unknown>;
  analysis: Record<string, unknown> | null;
  inference: Record<string, unknown>;
  simulation: {
    status: string;
    success: boolean;
    final_zone: string | null;
    duration_s: number;
    steps: number;
    error: string | null;
  };
  artifacts: {
    run_dir: string;
    simulation_dir: string;
  };
};

const app = document.querySelector<HTMLDivElement>("#app");

if (!app) {
  throw new Error("App root is missing");
}

const state: {
  health: HealthResponse | null;
  storage: StorageResponse;
  activeTab: TabId;
  selectedCadId: string;
  selectedImageId: string;
  selectionCleared: Record<FileKind, boolean>;
  imageObjectHint: string;
  dragTarget: TabId | null;
  activeRun: PipelineRun | null;
  loading: boolean;
  message: string | null;
  error: string | null;
} = {
  health: null,
  storage: { cad: [], images: [] },
  activeTab: "image",
  selectedCadId: "",
  selectedImageId: "",
  selectionCleared: { cad: false, images: false },
  imageObjectHint: "",
  dragTarget: null,
  activeRun: null,
  loading: false,
  message: null,
  error: null,
};

function render(): void {
  app.innerHTML = `
    <header class="topbar">
      <div class="brand" aria-label="Robozon Sort">
        <span class="brand-mark">RZ</span>
        <span class="brand-word">ROBOZON</span>
      </div>
      <div class="header-title">
        <strong>Сортировка товаров</strong>
        <span>Загрузка, распознавание и направление в нужную зону</span>
      </div>
      <div class="user-actions">
        <span class="icon-pill ${state.health?.status === "ok" ? "ok" : "warn"}">${state.health?.status === "ok" ? "Сервис работает" : "Сервис недоступен"}</span>
        <span class="icon-pill ${state.health?.pybullet ? "ok" : "warn"}">${state.health?.pybullet ? "Анимация доступна" : "Анимация недоступна"}</span>
      </div>
    </header>

    <nav class="category-row" aria-label="Этапы обработки">
      <span>Загрузка</span>
      <span>Распознавание</span>
      <span>Выбор направления</span>
      <span>Анимация сортировки</span>
    </nav>

    <main class="page">
      <section class="lead">
        <div class="lead-copy">
          <p class="eyebrow">Панель сортировки</p>
          <h1>Загрузите товар, система определит направление и запустит анимацию</h1>
          <p>Поддерживаются фотографии и 3D-модели. Система анализирует товар, выбирает зону сортировки и показывает движение на линии.</p>
        </div>
        ${pipelineStripView()}
      </section>

      <section class="work-grid">
        <div class="left-column">
          ${inputPanelView()}
          ${resultView()}
        </div>
        ${storageView()}
      </section>
    </main>
  `;

  bindEvents();
}

function pipelineStripView(): string {
  const run = state.activeRun;
  return `
    <div class="pipeline-strip">
      <div>
        <span class="step-index">1</span>
        <strong>Файл</strong>
        <small>${selectedFile() ? shortName(selectedFile()?.name || "") : "ожидание"}</small>
      </div>
      <div>
        <span class="step-index">2</span>
        <strong>Решение</strong>
        <small>${run ? escapeHtml(classLabel(run.inference.class_id)) : "ожидание"}</small>
      </div>
      <div>
        <span class="step-index">3</span>
        <strong>Направление</strong>
        <small>${run ? escapeHtml(zoneLabel(run.simulation.final_zone)) : "ожидание"}</small>
      </div>
    </div>
  `;
}

function inputPanelView(): string {
  const file = selectedFile();
  const isImage = state.activeTab === "image";
  return `
    <section class="panel input-panel">
      <div class="panel-head">
        <div>
          <p class="eyebrow">Новый запуск</p>
          <h2>Выберите входной файл</h2>
        </div>
        <span class="counter">${fileCountLabel(totalFiles())}</span>
      </div>

      <div class="tabs" role="tablist" aria-label="Тип входного файла">
        <button class="${isImage ? "active" : ""}" data-tab="image" type="button">Фото товара</button>
        <button class="${state.activeTab === "cad" ? "active" : ""}" data-tab="cad" type="button">3D-модель</button>
      </div>

      ${uploadDropzoneView()}
      ${file ? selectedFileView(file) : emptySelectionView()}
    </section>
  `;
}

function uploadDropzoneView(): string {
  const isCad = state.activeTab === "cad";
  const isActive = state.dragTarget === state.activeTab;
  const file = selectedFile();
  return `
    <label class="dropzone ${isActive ? "drag-active" : ""}" data-dropzone="${state.activeTab}">
      <input id="file-input" type="file" accept="${isCad ? ".stl,.stp,.step" : ".png,.jpg,.jpeg,.bmp,.webp,image/*"}" />
      <span class="drop-icon">${isCad ? "3D" : "Фото"}</span>
      <span>
        <strong>${isCad ? "Загрузить 3D-модель" : "Загрузить фото товара"}</strong>
        <small>${dropzoneHint(isCad, Boolean(file))}</small>
      </span>
    </label>
  `;
}

function selectedFileView(file: StoredFile): string {
  const isImage = file.kind === "images";
  return `
    <div class="selected-file-card">
      <div class="selected-preview">
        ${isImage ? `<img src="${escapeAttribute(file.preview_url)}" alt="Превью файла ${escapeAttribute(file.name)}" />` : `<span>3D</span>`}
      </div>
      <div class="selected-details">
        <span class="muted-label">Выбранный файл</span>
        <strong>${escapeHtml(shortName(file.name))}</strong>
        <small>${formatBytes(file.size_bytes)} · ${formatDate(file.created_at)}</small>
      </div>
      ${
        isImage
          ? `
            <label class="field">
              <span>Размеры, если известны</span>
              <input id="object-hint" type="text" value="${escapeAttribute(state.imageObjectHint)}" placeholder="Например: короб 300х200х200" />
            </label>
          `
          : ""
      }
      <div class="selected-actions">
        <button id="replace-file" class="secondary-button" type="button">${isImage ? "Загрузить другое фото" : "Загрузить другую модель"}</button>
        <button id="reset-file" class="ghost-button" type="button">Сбросить выбор</button>
      </div>
      <button id="run-animation" data-testid="run-animation" class="launch-button" ${runDisabled() ? "disabled" : ""} type="button">
        ${runButtonText()}
      </button>
    </div>
  `;
}

function emptySelectionView(): string {
  const hasActiveFiles = activeFiles().length > 0;
  const hasOtherFiles = state.activeTab === "cad" ? state.storage.images.length > 0 : state.storage.cad.length > 0;
  return `
    <div class="empty-selection">
      <strong>${state.activeTab === "cad" ? "3D-модель не выбрана" : "Фото не выбрано"}</strong>
        <span>${emptySelectionText(hasActiveFiles, hasOtherFiles)}</span>
    </div>
  `;
}

function resultView(): string {
  const run = state.activeRun;
  return `
    <section class="panel result-panel">
      <div class="panel-head">
        <div>
          <p class="eyebrow">Решение системы</p>
          <h2>Результат сортировки</h2>
        </div>
        <span class="counter">${state.loading ? "идет запуск" : run ? statusLabel(run.simulation.status) : "ожидание"}</span>
      </div>
      ${state.message ? `<div class="notice">${escapeHtml(state.message)}</div>` : ""}
      ${state.error ? `<div class="error">${escapeHtml(state.error)}</div>` : ""}
      ${run ? runMetricsView(run) : `<div class="empty-result">После запуска здесь появится итоговое направление и краткое объяснение решения.</div>`}
    </section>
  `;
}

function runMetricsView(run: PipelineRun): string {
  const inference = run.inference;
  const reason = stringValue(inference.reason);
  return `
    <div class="result-summary ${run.simulation.success ? "success" : "danger"}">
      <strong>${run.simulation.success ? "Товар отсортирован" : "Требуется проверка"}</strong>
      <span>${escapeHtml(resultSummaryText(run))}</span>
    </div>
    <div class="metrics">
      <div class="${run.simulation.success ? "metric success" : "metric danger"}">
        <span>Статус</span>
        <strong>${escapeHtml(statusLabel(run.simulation.status))}</strong>
      </div>
      <div class="metric">
        <span>Категория</span>
        <strong>${escapeHtml(classLabel(inference.class_id))}</strong>
      </div>
      <div class="metric">
        <span>Направить</span>
        <strong>${escapeHtml(zoneLabel(run.simulation.final_zone))}</strong>
      </div>
      <div class="metric">
        <span>Основание</span>
        <strong>${escapeHtml(classificationSourceLabel(inference.classification_source))}</strong>
      </div>
      <div class="metric">
        <span>Уверенность</span>
        <strong>${escapeHtml(formatConfidence(inference.confidence))}</strong>
      </div>
      <div class="metric">
        <span>Время</span>
        <strong>${Number(run.simulation.duration_s).toFixed(2)} c</strong>
      </div>
    </div>
    ${reason ? `<div class="decision-note">${escapeHtml(reasonLabel(reason))}</div>` : ""}
  `;
}

function storageView(): string {
  return `
    <section class="panel storage-panel">
      <div class="panel-head">
        <div>
          <p class="eyebrow">Хранилище</p>
          <h2>Загруженные товары</h2>
        </div>
        <button id="refresh-storage" class="refresh-button" type="button">Обновить</button>
      </div>
      <div class="storage-grid">
        ${state.storage.images.map((file) => fileCard(file)).join("")}
        ${state.storage.cad.map((file) => fileCard(file)).join("")}
        ${totalFiles() === 0 ? `<div class="empty-result wide">Пока нет загруженных файлов.</div>` : ""}
      </div>
    </section>
  `;
}

function fileCard(file: StoredFile): string {
  const isSelected = file.kind === "cad" ? state.selectedCadId === file.id : state.selectedImageId === file.id;
  const kindLabel = file.kind === "images" ? "Фото" : "3D";
  return `
    <button class="product-card ${isSelected ? "selected" : ""}" data-file-kind="${file.kind}" data-file-id="${escapeAttribute(file.id)}" type="button">
      <span class="badge">${kindLabel}</span>
      <span class="product-preview">
        ${file.kind === "images" ? `<img src="${escapeAttribute(file.preview_url)}" alt="" />` : `<span>3D-модель</span>`}
      </span>
      <span class="price-line">${file.kind === "images" ? "Фото" : "3D-модель"} → сортировка</span>
      <strong>${escapeHtml(shortName(file.name))}</strong>
      <small>${formatBytes(file.size_bytes)} · ${formatDate(file.created_at)}</small>
      <span class="select-line">${isSelected ? "Выбрано для запуска" : "Выбрать товар"}</span>
    </button>
  `;
}

function bindEvents(): void {
  document.querySelectorAll<HTMLButtonElement>("[data-tab]").forEach((button) => {
    button.addEventListener("click", () => {
      state.activeTab = button.dataset.tab as TabId;
      normalizeSelection({ allowTabFallback: false });
      render();
    });
  });
  document.querySelector<HTMLInputElement>("#file-input")?.addEventListener("change", (event) => uploadFromInput(event.currentTarget));
  document.querySelector<HTMLInputElement>("#object-hint")?.addEventListener("input", (event) => {
    state.imageObjectHint = event.currentTarget.value;
  });
  document.querySelector<HTMLButtonElement>("#run-animation")?.addEventListener("click", () => runSelectedAnimation());
  document.querySelector<HTMLButtonElement>("#replace-file")?.addEventListener("click", () => {
    document.querySelector<HTMLInputElement>("#file-input")?.click();
  });
  document.querySelector<HTMLButtonElement>("#reset-file")?.addEventListener("click", () => resetSelectedFile());
  document.querySelector<HTMLButtonElement>("#refresh-storage")?.addEventListener("click", () => refreshStorage());
  document.querySelectorAll<HTMLButtonElement>("[data-file-id]").forEach((button) => {
    button.addEventListener("click", () => selectStoredFile(button.dataset.fileKind as FileKind, button.dataset.fileId || ""));
  });
  bindDropzone();
}

function bindDropzone(): void {
  const dropzone = document.querySelector<HTMLElement>("[data-dropzone]");
  if (!dropzone) {
    return;
  }
  dropzone.addEventListener("dragover", (event) => {
    event.preventDefault();
    if (state.dragTarget !== state.activeTab) {
      state.dragTarget = state.activeTab;
      render();
    }
  });
  dropzone.addEventListener("dragleave", () => {
    if (state.dragTarget !== null) {
      state.dragTarget = null;
      render();
    }
  });
  dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    state.dragTarget = null;
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      void uploadFile(file);
    } else {
      render();
    }
  });
}

async function boot(): Promise<void> {
  try {
    state.health = await request<HealthResponse>("/api/health");
    await refreshStorage(false);
  } catch (error) {
    state.error = errorMessage(error);
  }
  render();
}

async function uploadFromInput(input: HTMLInputElement): Promise<void> {
  const file = input.files?.[0];
  try {
    if (file) {
      await uploadFile(file);
    }
  } finally {
    input.value = "";
  }
}

async function uploadFile(file: File): Promise<void> {
  const targetKind = activeKind();
  state.loading = true;
  state.error = null;
  state.message = null;
  render();
  try {
    const body = new FormData();
    body.append("file", file);
    const endpoint = targetKind === "cad" ? "/api/storage/cad" : "/api/storage/image";
    const saved = await request<StoredFile>(endpoint, { method: "POST", body });
    selectStoredFile(saved.kind, saved.id, false);
    await refreshStorage(false);
    state.message = "Файл загружен и выбран для запуска";
  } catch (error) {
    state.error = errorMessage(error);
  } finally {
    state.loading = false;
    normalizeSelection();
    render();
  }
}

async function refreshStorage(shouldRender = true): Promise<void> {
  state.storage = await request<StorageResponse>("/api/storage");
  normalizeSelection();
  if (shouldRender) {
    render();
  }
}

function normalizeSelection(options: { allowTabFallback?: boolean } = {}): void {
  const allowTabFallback = options.allowTabFallback ?? true;
  if (!state.storage.cad.some((file) => file.id === state.selectedCadId)) {
    state.selectedCadId = state.selectionCleared.cad ? "" : state.storage.cad[0]?.id || "";
  }
  if (!state.storage.images.some((file) => file.id === state.selectedImageId)) {
    state.selectedImageId = state.selectionCleared.images ? "" : state.storage.images[0]?.id || "";
  }

  if (state.selectedCadId) {
    state.selectionCleared.cad = false;
  }
  if (state.selectedImageId) {
    state.selectionCleared.images = false;
  }

  const activeFileExists = state.activeTab === "cad" ? Boolean(state.selectedCadId) : Boolean(state.selectedImageId);
  if (activeFileExists) {
    return;
  }
  if (!allowTabFallback || state.selectionCleared[activeKind()]) {
    return;
  }
  if (state.selectedImageId) {
    state.activeTab = "image";
  } else if (state.selectedCadId) {
    state.activeTab = "cad";
  }
}

function selectStoredFile(kind: FileKind, fileId: string, shouldRender = true): void {
  if (kind === "cad") {
    state.selectedCadId = fileId;
    state.activeTab = "cad";
  } else {
    state.selectedImageId = fileId;
    state.activeTab = "image";
  }
  state.selectionCleared[kind] = false;
  state.activeRun = null;
  state.error = null;
  state.message = null;
  if (shouldRender) {
    render();
  }
}

function resetSelectedFile(): void {
  const kind = activeKind();
  if (kind === "cad") {
    state.selectedCadId = "";
  } else {
    state.selectedImageId = "";
    state.imageObjectHint = "";
  }
  state.selectionCleared[kind] = true;
  state.activeRun = null;
  state.error = null;
  state.message = "Выбор сброшен. Можно загрузить новый файл.";
  render();
}

async function runSelectedAnimation(): Promise<void> {
  const file = selectedFile();
  if (!file || runDisabled()) {
    return;
  }
  const endpoint = file.kind === "cad" ? "/api/animation/cad" : "/api/animation/image";
  await performRun(() =>
    request<PipelineRun>(endpoint, {
      method: "POST",
      body: JSON.stringify({
        file_id: file.id,
        object_id: file.kind === "images" ? state.imageObjectHint.trim() || null : null,
      }),
    }),
  );
}

async function performRun(action: () => Promise<PipelineRun>): Promise<void> {
  state.loading = true;
  state.error = null;
  state.message = "Запускаю анимацию сортировки";
  render();
  try {
    state.activeRun = await action();
    state.message = "Анимация завершена";
  } catch (error) {
    state.error = errorMessage(error);
    state.message = null;
  } finally {
    state.loading = false;
    render();
  }
}

async function request<T>(url: string, init: RequestInit = {}): Promise<T> {
  const headers = init.body instanceof FormData ? undefined : { "Content-Type": "application/json" };
  const response = await fetch(url, { ...init, headers });
  if (!response.ok) {
    throw new Error(await responseErrorText(response));
  }
  return response.json() as Promise<T>;
}

async function responseErrorText(response: Response): Promise<string> {
  const text = await response.text();
  try {
    const data = JSON.parse(text) as { detail?: unknown };
    return typeof data.detail === "string" ? data.detail : text;
  } catch {
    return text || response.statusText;
  }
}

function selectedFile(): StoredFile | null {
  if (state.activeTab === "cad") {
    return state.storage.cad.find((file) => file.id === state.selectedCadId) || null;
  }
  return state.storage.images.find((file) => file.id === state.selectedImageId) || null;
}

function activeFiles(): StoredFile[] {
  return state.activeTab === "cad" ? state.storage.cad : state.storage.images;
}

function activeKind(): FileKind {
  return state.activeTab === "cad" ? "cad" : "images";
}

function runDisabled(): boolean {
  return state.loading || !selectedFile() || !state.health?.pybullet;
}

function runButtonText(): string {
  if (state.loading) {
    return "Запуск...";
  }
  if (!state.health?.pybullet) {
    return "Анимация недоступна";
  }
  if (!selectedFile()) {
    return "Выберите файл";
  }
  return "Запустить анимацию";
}

function totalFiles(): number {
  return state.storage.cad.length + state.storage.images.length;
}

function fileCountLabel(count: number): string {
  const lastTwo = count % 100;
  const last = count % 10;
  if (lastTwo >= 11 && lastTwo <= 14) {
    return `${count} файлов`;
  }
  if (last === 1) {
    return `${count} файл`;
  }
  if (last >= 2 && last <= 4) {
    return `${count} файла`;
  }
  return `${count} файлов`;
}

function dropzoneHint(isCad: boolean, hasSelectedFile: boolean): string {
  if (isCad) {
    return hasSelectedFile ? "Можно заменить текущую модель или перетащить новую" : "Поддерживаются STEP, STP и STL";
  }
  return hasSelectedFile ? "Можно заменить текущее фото или перетащить новое" : "Система определит, куда направить товар";
}

function emptySelectionText(hasActiveFiles: boolean, hasOtherFiles: boolean): string {
  if (hasActiveFiles) {
    return "Выбор сброшен. Загрузите новый файл или выберите сохраненный из хранилища.";
  }
  if (hasOtherFiles) {
    return "Переключите тип файла или загрузите новый товар.";
  }
  return "Загрузите файл, чтобы запустить сортировку.";
}

function shortName(value: string): string {
  return value.replace(/^\d{8}_\d{6}_\d{6}_/, "");
}

function formatBytes(value: number): string {
  if (value < 1024) {
    return `${value} Б`;
  }
  if (value < 1024 * 1024) {
    return `${(value / 1024).toFixed(1)} КБ`;
  }
  return `${(value / 1024 / 1024).toFixed(1)} МБ`;
}

function formatDate(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return date.toLocaleString("ru-RU", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });
}

function resultSummaryText(run: PipelineRun): string {
  if (!run.simulation.success) {
    return run.simulation.error || "Система остановила запуск, чтобы не отправить товар в неверную зону.";
  }
  return `Направление: ${zoneLabel(run.simulation.final_zone)}. Решение: ${classLabel(run.inference.class_id)}.`;
}

function statusLabel(value: unknown): string {
  const status = stringValue(value);
  const labels: Record<string, string> = {
    completed: "Завершено",
    timeout: "Не завершено",
    safe_stop: "Остановлено",
    error: "Ошибка",
    ok: "Готово",
  };
  return labels[status] || status || "-";
}

function classLabel(value: unknown): string {
  const classId = stringValue(value);
  const labels: Record<string, string> = {
    B: "Стандартный товар",
    C: "Нестандартный размер",
    D: "Нужна отдельная упаковка",
  };
  return labels[classId] || classId || "-";
}

function zoneLabel(value: unknown): string {
  const zone = stringValue(value);
  return zone ? `Зона ${zone}` : "-";
}

function reasonLabel(value: unknown): string {
  const reason = stringValue(value);
  const labels: Record<string, string> = {
    visual_size_out_of_range: "По изображению товар выглядит нестандартным по размеру.",
    visual_circular_or_cylindrical_shape: "Форма похожа на круглый или цилиндрический товар.",
    visual_size_valid_and_shape_not_circular: "Размер выглядит допустимым, круглых признаков не найдено.",
    dimensions_hint_out_of_range: "Указанные размеры выходят за допустимый диапазон.",
    dimensions_out_of_range: "Габариты выходят за допустимый диапазон.",
    circular_section_detected: "Найдено круглое сечение, товар лучше отправить на отдельную упаковку.",
    dimensions_valid_and_no_circular_section: "Габариты подходят, круглое сечение не найдено.",
  };
  return labels[reason] || reason || "Решение принято по результатам анализа товара.";
}

function formatConfidence(value: unknown): string {
  return typeof value === "number" ? `${Math.round(value * 100)}%` : "-";
}

function classificationSourceLabel(value: unknown): string {
  const source = stringValue(value);
  const labels: Record<string, string> = {
    visual_baseline: "Анализ изображения",
    yolo_object_detector: "Распознавание товара",
    yolo_visual_fusion: "Распознавание и проверка размеров",
    yolo_zone_detector: "Распознавание направления",
    expected_index: "Геометрия модели",
  };
  return labels[source] || source || "-";
}

function stringValue(value: unknown): string {
  return typeof value === "string" ? value : "";
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function escapeHtml(value: string): string {
  return value.replace(/[&<>"']/g, (character) => {
    const replacements: Record<string, string> = {
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    };
    return replacements[character];
  });
}

function escapeAttribute(value: string): string {
  return escapeHtml(value);
}

render();
void boot();
