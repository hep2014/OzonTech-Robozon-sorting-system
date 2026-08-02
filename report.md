# Технический отчет по решению Sorting System Control

## Введение

Проект решает задачу предварительной сортировки товара перед основным сортировщиком. На вход подается фотография товара или трехмерная модель в формате `STL`, `STP` или `STEP`. На выходе система получает одну из трех категорий, формирует команду маршрутизации и показывает в цифровой симуляции, как товар уходит в соответствующую зону.

Сквозной смысл решения можно выразить так: система сначала понимает признаки товара, затем принимает решение по формальным правилам, затем проверяет, что решение можно безопасно исполнить, и только после этого запускает движение в симуляции. Это важное отличие от решения, которое просто "угадывает класс". Здесь есть связка распознавания, правил, команды и исполнительной части.

## Общая логика работы

Весь пользовательский путь начинается в интерфейсе, но реальная логика выбора находится в модуле `system`. Интерфейс принимает файл и отправляет его на сервер. Сервер сохраняет файл и вызывает нужный сценарий: для модели - геометрический анализ, для фотографии - зрительный анализ. После классификации результат переводится в единый формат для симуляции. Симуляция уже не знает, как именно был распознан товар. Она видит только команду, целевую зону, уверенность и размеры.

Именно это разделение делает решение управляемым. Распознавание может улучшаться отдельно: можно заменить нейросетевой детектор, добавить калибровку камеры или расширить набор признаков. Исполнительная часть при этом останется прежней, пока входной формат не меняется. И наоборот, можно менять модель исполнительного механизма, не переписывая классификатор.

Главный сквозной сценарий реализован в [system/scripts/product_pipeline.py](system/scripts/product_pipeline.py). Для моделей точка входа - [run_model_pipeline, строки 40-65](system/scripts/product_pipeline.py#L40-L65). В этих строках виден весь путь: проверить файл, создать папку запуска, выполнить анализ, перевести его в формат для симуляции, запустить симуляцию и сохранить общий результат.

Листинг 1. Основной сценарий для CAD-модели:

```python
def run_model_pipeline(model_path, product_config=None):
    config = product_config or load_product_config()
    source = _project_path(model_path)
    if not source.exists():
        raise FileNotFoundError(source)
    if source.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Неподдерживаемый формат модели: {source.suffix}")

    run_id, run_dir = _create_run_directory(config, source.stem)
    analysis = analyze_file(source, config=_sorting_config(config), catch_errors=True)
    inference_payload = analysis_to_inference(analysis, config)
    simulation = _run_simulation_for_payload(inference_payload, config, run_dir)

    run = _run_payload(
        run_id=run_id,
        source_type="model",
        run_dir=run_dir,
        analysis=analysis.to_dict(),
        inference=inference_payload,
        simulation=simulation,
        source={"model_path": _display_path(source)},
    )
    _write_json(run_dir / "run.json", run)
    return run
```

## Как пользовательский ввод попадает в систему

Пользовательский вход начинается во фронтенде. Файл выбирается или перетаскивается в панель, после чего отправляется на сервер как обычная загрузка. В интерфейсе этот участок находится в [frontend/src/main.ts, строки 404-424](frontend/src/main.ts#L404-L424). Там выбирается адрес `/api/storage/cad` или `/api/storage/image` в зависимости от активной вкладки.

Листинг 2. Отправка файла из интерфейса:

```ts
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
  } finally {
    state.loading = false;
    normalizeSelection();
    render();
  }
}
```

После загрузки пользователь нажимает кнопку запуска. В [frontend/src/main.ts, строки 497-511](frontend/src/main.ts#L497-L511) видно, что интерфейс выбирает другой адрес: `/api/animation/cad` для модели или `/api/animation/image` для фотографии. Для фотографии дополнительно передается поле `object_id`. В интерфейсе оно используется как подсказка: например, туда можно ввести размеры `короб 300х200х200`, и дальше сервер попробует извлечь из этой строки реальные габариты.

На стороне сервера загрузка защищена от произвольных расширений. В [backend/services/storage_service.py, строки 88-106](backend/services/storage_service.py#L88-L106) файл сохраняется только после проверки суффикса. Это небольшая, но важная часть: система не пытается обработать любой файл как модель или изображение, а сразу отсекает неподдерживаемые форматы.

Листинг 3. Сохранение файла с проверкой расширения:

```python
suffix = Path(original_name).suffix.lower()
if suffix not in allowed_extensions:
    raise HTTPException(status_code=400, detail=f"Неподдерживаемый формат {kind}: {suffix}")

uploads_dir.mkdir(parents=True, exist_ok=True)
target = uploads_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{safe_filename(original_name)}"
with target.open("wb") as stream:
    shutil.copyfileobj(file.file, stream)
return target
```

Дальше серверные обработчики очень тонкие. В [backend/routers/animation.py, строки 14-32](backend/routers/animation.py#L14-L32) они только принимают запрос и передают его в сервисный слой. А уже [backend/services/animation_service.py, строки 13-31](backend/services/animation_service.py#L13-L31) выбирает нужный сценарий: `run_model_pipeline` для модели и `run_image_pipeline` для фотографии.

Это хороший признак архитектуры: серверная ручка не занимается классификацией, не знает деталей геометрии и не двигает объект. Она только связывает внешний запрос с внутренним сценарием.

## Правила выбора класса

Сердце решения - правило, которое переводит признаки товара в один из классов `B`, `C` или `D`. Оно находится в [system/scripts/classifier.py, строки 54-82](system/scripts/classifier.py#L54-L82). Здесь реализован приоритет из постановки задачи: сначала габариты, потом круглая форма.

Листинг 4. Приоритет правил классификации:

```python
def classify_dimensions(dimensions, has_circular_section, config=None):
    valid = dimensions_are_valid(dimensions, config=config)

    if not valid:
        return ClassificationDecision(
            class_id="C",
            target_zone="C",
            reason="dimensions_out_of_range",
            is_dimension_valid=False,
        )

    if has_circular_section:
        return ClassificationDecision(
            class_id="D",
            target_zone="D",
            reason="circular_section_detected",
            is_dimension_valid=True,
        )
```

Этот код короткий, но именно он делает решение логически правильным. Если габариты не проходят допустимый диапазон, система не продолжает спорить о форме товара. Такой товар должен уйти в `C`. Только если размеры допустимы, система смотрит на круглое сечение и может отправить товар в `D`.

Параметры этих правил вынесены в конфигурацию, а не зашиты в код. В [system/config/pipeline.json, строки 15-27](system/config/pipeline.json#L15-L27) заданы минимальные размеры `10x10x10`, максимальные `450x320x320`, строгий режим границ и порог круглотости `0.8`. Это значит, что код описывает порядок принятия решения, а численные допуски можно менять в одном месте.

## Почему трехмерная модель классифицируется надежнее фотографии

Для трехмерной модели система работает с реальной геометрией, поэтому может измерить размеры напрямую. В [system/scripts/geometry.py, строки 307-329](system/scripts/geometry.py#L307-L329) собран общий ход геометрического анализа: загрузить сетку, выровнять модель по ориентированному габаритному ящику, найти круговые сечения и вернуть численные признаки.

Листинг 5. Геометрический анализ модели:

```python
def analyze_geometry(path, config=None):
    config = config or SortingConfig()
    mesh, method, warnings = load_mesh(path, config=config)
    oriented_mesh, dimensions = orient_mesh(mesh)
    has_circle, score, axis, slice_count, section_warnings = detect_circular_sections(
        oriented_mesh,
        config=config,
    )
    warnings.extend(section_warnings)
    return GeometryAnalysis(
        dimensions_mm=tuple(round(value, 3) for value in dimensions),
        has_circular_section=has_circle,
        circularity_score=None if score is None else round(score, 4),
        circular_axis=axis,
        circular_slice_count=slice_count,
        ...
    )
```

Здесь есть несколько важных решений. Во-первых, используется ориентированный габаритный ящик, а не просто размеры по осям файла. Это нужно, потому что модель может быть повернута в исходном файле. Если считать размеры только по мировым осям, одна и та же коробка при разном повороте давала бы разные габариты. Ориентированный ящик делает оценку более устойчивой.

Во-вторых, круглое сечение ищется не по имени модели. Система режет модель плоскостями по главным осям и оценивает контуры срезов. Ключевой участок находится в [system/scripts/geometry.py, строки 229-304](system/scripts/geometry.py#L229-L304). Там по каждой оси выбираются несколько долей длины, строится сечение, контур переводится в двумерную плоскость, после чего считается круглотость. Если несколько срезов по одной оси проходят порог, объект считается имеющим круглое сечение.

Такой подход важен для проверяемости. Например, бутылка и цилиндр не получают класс `D` потому, что так написано в названии файла, а потому, что их форма действительно дает круглые сечения. Это ближе к инженерному способу решения: измерить свойства объекта и применить правило.

## Как обрабатывается фотография

Фотография сложнее модели, потому что по одному изображению без калиброванной камеры нельзя точно узнать реальные миллиметры. Поэтому в решении используется два слоя: детектор объекта и запасной визуальный анализ.

Общий выбор ветки находится в [system/scripts/product_pipeline.py, строки 172-207](system/scripts/product_pipeline.py#L172-L207). Сначала система извлекает визуальные признаки. Потом, если в конфигурации выбран детектор и файл весов существует, пробует распознавание через обученную модель. Если распознавание не удалось или результат не содержит класса `B`, `C` или `D`, система переходит к визуальному анализу.

Листинг 6. Выбор между детектором и запасным визуальным анализом:

```python
visual_features = detect_visual_features_from_rgb(image_path)
if cv_settings.get("detector") == "yolo_object":
    weights = _project_path(str(cv_settings.get("yolo_weights", "")))
    if weights.exists():
        try:
            detection = infer_with_yolo_detector(
                image_file=image_path,
                weights=weights,
                expected_index=load_expected_class_index(_project_path(config["paths"]["expected_classes"])),
                ...
                visual_features=visual_features,
                sorting_config=_sorting_config(config),
            )
            if detection.status == "ok" and detection.class_id in {"B", "C", "D"}:
                return detection
        except Exception:
            pass

return infer_with_rgb_detector(
    image_file=image_path,
    object_id=object_id,
    sorting_config=_sorting_config(config),
    visual_features=visual_features,
)
```

Здесь намеренно нет жесткой зависимости от нейросетевого распознавания. Если веса отсутствуют, библиотека недоступна или модель ошиблась, система не падает полностью. Она переходит к более простому, но объяснимому способу. Это особенно полезно для демонстрации и проверки: можно показать работу контура даже на машине без подготовленного окружения для детектора.

Запасной визуальный анализ начинается с выделения объекта на фоне. После этого в [system/scripts/cv_baseline.py, строки 344-392](system/scripts/cv_baseline.py#L344-L392) считаются признаки маски: площадь, прямоугольник, заполненность, округлость, вытянутость, положение центра и цветовое отличие от фона.

Листинг 7. Признаки объекта на изображении:

```python
return VisualObjectFeatures(
    bbox=bbox,
    image_size=(image_width, image_height),
    mask_area_px=mask_area_px,
    area_ratio=mask_area_px / image_area,
    bbox_area_ratio=bbox_area / image_area,
    width_ratio=width_ratio,
    height_ratio=height_ratio,
    min_extent_ratio=min(width_ratio, height_ratio),
    max_extent_ratio=max(width_ratio, height_ratio),
    aspect_ratio=bbox.width / max(bbox.height, 1),
    fill_ratio=fill_ratio,
    circularity=0.0 if perimeter <= 0 else float(4.0 * math.pi * mask_area_px / (perimeter * perimeter)),
    elongation=elongation,
    centroid_x_ratio=centroid_x / image_width,
    centroid_y_ratio=centroid_y / image_height,
    edge_touch_fraction=_edge_touch_fraction(component_mask),
    ...
)
```

Дальше эти признаки переводятся в класс. Правила находятся в [system/scripts/cv_inference.py, строки 152-195](system/scripts/cv_inference.py#L152-L195). Сначала проверяется подсказка размеров, если она есть. Потом проверяется визуально слишком маленький или слишком большой объект. Потом проверяется круглая или цилиндрическая форма. Если ничего из этого не сработало, объект считается обычным и идет в `B`.

Листинг 8. Визуальный выбор класса:

```python
dimensions_mm = parse_dimensions_hint(object_id)
if dimensions_mm is not None and not dimensions_are_valid(dimensions_mm, config=config):
    return VisualRouteDecision(
        class_id="C",
        target_zone="C",
        reason="dimensions_hint_out_of_range",
        confidence=0.92,
        dimensions_mm=dimensions_mm,
    )

if _is_visual_size_outlier(features):
    return VisualRouteDecision(class_id="C", target_zone="C", ...)

if _is_visual_circular_or_cylindrical(features):
    return VisualRouteDecision(class_id="D", target_zone="D", ...)

return VisualRouteDecision(class_id="B", target_zone="B", ...)
```

Такой подход честно отражает границы фотографии. Если система не знает точных миллиметров, она не делает вид, что знает их идеально. Она использует видимый размер и форму как приближение, а при наличии подсказки размеров применяет уже строгие правила задачи.

## Как решение передается исполнительной части

Между классификацией и симуляцией есть отдельный слой перевода. Это очень важная часть решения, потому что исполнительная часть не должна зависеть от внутренних деталей геометрии или распознавания изображения.

Для модели перевод находится в [system/scripts/product_pipeline.py, строки 122-141](system/scripts/product_pipeline.py#L122-L141). Для фотографии - в [system/scripts/product_pipeline.py, строки 144-166](system/scripts/product_pipeline.py#L144-L166). В обоих случаях итог приводится к похожей структуре: объект, класс, зона, команда, статус, уверенность, размеры и поясняющие данные.

Листинг 9. Перевод результата модели в данные для симуляции:

```python
return {
    "object_id": analysis.object_id,
    "source_file": analysis.source_file,
    "class_id": analysis.class_id,
    "class_name": analysis.class_name,
    "target_zone": analysis.target_zone,
    "command": _routing_command_for_zone(analysis.target_zone, config),
    "status": "ok" if is_ok else "error",
    "reason": analysis.reason,
    "bbox": None,
    "confidence": 1.0 if is_ok else None,
    "dimensions_mm": list(analysis.dimensions_mm) if analysis.dimensions_mm is not None else None,
    "warnings": list(analysis.warnings),
    "error": analysis.error,
}
```

Здесь видно, почему геометрический путь дает уверенность `1.0`: если модель успешно прочитана и правила применены, результат считается детерминированным. Для фотографии уверенность может приходить от детектора или от визуальной эвристики.

Команда выбирается через конфигурацию. В [system/config/pipeline.json, строки 48-52](system/config/pipeline.json#L48-L52) записано соответствие: `B` превращается в `route_to_zone_b`, `C` - в `route_to_zone_c`, `D` - в `route_to_zone_d`. Такой перевод специально вынесен в конфигурацию, чтобы логика классификации не была смешана с названиями команд исполнительной части.

## Почему симуляция не исполняет плохие команды

После классификации команда еще не исполняется сразу. Сначала она проходит проверку в [system/simulation/contracts.py, строки 123-181](system/simulation/contracts.py#L123-L181). Этот класс называется `SimulationCommand`. Он берет результат распознавания и решает, можно ли запускать обычный маршрут.

Листинг 10. Проверка команды перед движением:

```python
expected_zone = SUPPORTED_ROUTING_COMMANDS.get(inference.command)

if expected_zone is not None:
    if inference.target_zone != expected_zone:
        raise SimulationInputError(
            f"Command {inference.command} requires target_zone={expected_zone}, got {inference.target_zone}"
        )
elif inference.status == "ok":
    return cls(..., normal_routing_allowed=False, safe_stop_reason=f"unknown_command: {inference.command}")

if inference.status != "ok":
    return cls(..., normal_routing_allowed=False, safe_stop_reason=f"inference_status_not_ok: {inference.status}")

if inference.confidence is None:
    return cls(..., normal_routing_allowed=False, safe_stop_reason="confidence_missing")

if inference.confidence < confidence_threshold:
    return cls(..., normal_routing_allowed=False, safe_stop_reason="confidence_below_threshold: ...")
```

Этот фрагмент объясняет, почему решение можно считать безопасным на уровне логики. Если распознавание неуспешно, если команда неизвестна или если уверенность ниже порога, система не делает обычное движение. Она возвращает причину остановки. Для сортировочного участка это правильное поведение: сомнительный товар лучше остановить или отправить на ручную проверку, чем направить в неправильный поток.

В самом цикле симуляции эта проверка превращается в событие `safe_stop`. Участок находится в [system/simulation/runner.py, строки 75-93](system/simulation/runner.py#L75-L93). Там создается контроллер, применяется нулевая скорость, записывается событие и собирается результат со статусом `safe_stop`.

## Как устроено движение товара

Движение товара описано не как заранее нарисованный ролик, а как управляемый сценарий. Контроллер получает состояние товара и команду. На основе этого он возвращает действие: ехать вперед, включить боковой механизм или остановиться.

Ключевой код находится в [system/simulation/controller.py, строки 28-72](system/simulation/controller.py#L28-L72).

Листинг 11. Контроллер маршрута:

```python
def compute_action(self, state: ProductState) -> ControlAction:
    if not self.command.normal_routing_allowed:
        return ControlAction(
            velocity_m_s=(0.0, 0.0, 0.0),
            safe_stop=True,
            reason=self.command.safe_stop_reason,
        )

    if state.position_m[1] < self.config.sorter_position_m[1] - self.config.actuator.sorter_y_tolerance_m:
        return ControlAction(velocity_m_s=(0.0, self.config.conveyor_speed_m_s, 0.0))

    if self.command.expected_zone == "B":
        return ControlAction(velocity_m_s=(0.0, self.config.conveyor_speed_m_s, 0.0))

    if self.command.expected_zone in {"C", "D"}:
        return self._side_route_action(state)
```

Пока товар не дошел до позиции сортировочного механизма, он просто едет вперед по ленте. Если целевая зона `B`, он продолжает движение вперед. Если целевая зона `C` или `D`, вызывается боковое действие. Внутри `_side_route_action` направление выбирается знаком скорости по оси `X`: для `C` влево, для `D` вправо. При этом вперед сохраняется небольшая скорость, чтобы движение выглядело как перенаправление на конвейере, а не как телепортация.

Успех маршрута фиксируется не по факту вызова команды, а по фактическому входу объекта в нужную зону. Это видно в [system/simulation/runner.py, строки 176-224](system/simulation/runner.py#L176-L224). Если объект входит в зону и она совпадает с ожидаемой, результат становится `completed`. Если зона другая, результат становится `error`. Если объект не успел попасть в зону за отведенное время, результат становится `timeout`.

Листинг 12. Проверка фактической зоны:

```python
if zone_hint is not None:
    zone_entered = zone_hint
    events.append(_event(time_s, "zone_entered", inference, {"zone": zone_hint}))
    if zone_hint == command.expected_zone:
        events.append(_event(time_s, "completed", inference, {"zone": zone_hint}))
        return _build_result(
            status="completed",
            success=True,
            final_zone=zone_hint,
            ...
        )

    events.append(_event(time_s, "error", inference, {"expected_zone": command.expected_zone, "actual_zone": zone_hint}))
    return _build_result(
        status="error",
        success=False,
        error=f"entered_wrong_zone: expected {command.expected_zone}, got {zone_hint}",
        ...
    )
```

Такой контроль важен: система не считает маршрут успешным только потому, что была выдана команда. Успех наступает тогда, когда объект реально оказался в нужной зоне цифровой сцены.

## Как сохраняется доказательство работы

Каждый запуск сохраняет отдельную папку в `backend/runs`. Это не просто журнал для отладки. Это доказательная часть решения: по ней можно восстановить входные данные, принятое решение, события движения и траекторию.

Запись артефактов находится в [system/simulation/logging.py, строки 16-52](system/simulation/logging.py#L16-L52). Там сохраняются `input.json`, `simulation_result.json`, `events.csv`, `trajectory.csv` и `debug.json`. Общий файл запуска `run.json` создается в [system/scripts/product_pipeline.py, строки 55-64](system/scripts/product_pipeline.py#L55-L64).

Смысл этих файлов такой. `input.json` показывает, что именно получила исполнительная часть. `simulation_result.json` показывает итог: статус, успешность, конечную зону, время и ошибку, если она была. `events.csv` показывает смысловые события маршрута: появление товара, прохождение зоны камеры, достижение сортировщика, включение механизма, вход в зону. `trajectory.csv` показывает движение по времени. Поэтому результат можно проверить не только глазами в окне PyBullet, но и по сохраненным данным.

## Почему решение не является просто демонстрацией

В проекте есть визуальная симуляция, но она не подменяет алгоритм. Решение сначала классифицирует товар, затем передает команду, а уже потом показывает движение. Если изменить входной файл, изменится результат классификации и маршрут. Если команда неверная, симуляция не будет делать вид, что все хорошо.

Это подтверждается тестами. Например, в [system/tests/test_product_pipeline.py, строки 20-45](system/tests/test_product_pipeline.py#L20-L45) проверяется, что результат анализа модели превращается в команду `route_to_zone_b`, статус `ok`, уверенность `1.0` и размеры. В [system/tests/test_product_pipeline.py, строки 48-75](system/tests/test_product_pipeline.py#L48-L75) проверяется, что ручной запуск зоны `D` действительно создает папку запуска и завершает симуляцию в зоне `D`. В [system/tests/test_product_pipeline.py, строки 89-99](system/tests/test_product_pipeline.py#L89-L99) отдельно проверяется, что загруженный `.step` файл поддерживается и классифицируется как `B`.

Важны и тесты симуляции. В `system/tests/test_simulation_controller.py` проверяется, что контроллер ведет объекты в зоны `B`, `C`, `D`, а также что неизвестная команда, низкая уверенность или ошибка распознавания приводят к безопасной остановке. В `system/tests/test_simulation_runner.py` проверяется полный прогон симуляции и запись файлов результата.

Таким образом, проверяется не только "какой класс вернул классификатор", а вся цепочка: признаки, решение, команда, движение, итоговая зона и артефакты.

## Как связаны основные файлы

Если читать проект как инженерную схему, то его можно пройти в таком порядке.

Сначала стоит открыть [frontend/src/main.ts](frontend/src/main.ts). Там видно, как пользователь загружает файл и запускает обработку. Затем [backend/routers/animation.py](backend/routers/animation.py) и [backend/services/animation_service.py](backend/services/animation_service.py) показывают, как запрос превращается в вызов внутреннего сценария.

Дальше центральный файл - [system/scripts/product_pipeline.py](system/scripts/product_pipeline.py). Он связывает все части. Для модели он вызывает [system/scripts/pipeline.py](system/scripts/pipeline.py), который использует [system/scripts/geometry.py](system/scripts/geometry.py) и [system/scripts/classifier.py](system/scripts/classifier.py). Для фотографии он использует [system/scripts/cv_baseline.py](system/scripts/cv_baseline.py), [system/scripts/cv_inference.py](system/scripts/cv_inference.py) и при наличии весов [system/scripts/yolo_runtime.py](system/scripts/yolo_runtime.py).

После классификации управление переходит в [system/simulation/contracts.py](system/simulation/contracts.py), где проверяется корректность команды, затем в [system/simulation/controller.py](system/simulation/controller.py), где выбирается действие, и в [system/simulation/runner.py](system/simulation/runner.py), где выполняется шаговая симуляция. Сохранение доказательных файлов находится в [system/simulation/logging.py](system/simulation/logging.py).

Такая структура читается естественно: вход, анализ, решение, команда, исполнение, результат.

## Ограничения и развитие

У решения есть понятные ограничения. Фотография без калибровки камеры не дает точных физических размеров, поэтому визуальная ветка использует приближенные признаки и подсказку размеров. Нейросетевой детектор зависит от файла весов `system/models/sorting_detector.pt`. Пользовательская анимация требует графического режима PyBullet. Физический механизм представлен цифровой моделью, а не железным прототипом.

Эти ограничения не скрыты в коде. Они отражены в структуре решения. Для фотографии есть запасная ветка, для сомнительных команд есть безопасная остановка, для проверки без окна есть прямой режим симуляции, а все параметры вынесены в `system/config/pipeline.json`.

Дальше решение можно развивать в нескольких направлениях. Для фотографий можно добавить калиброванную камеру и перевод пикселей в миллиметры. Для исполнительной части можно заменить упрощенное кинематическое движение на более подробную физическую модель актуатора. Для распознавания можно расширить обучающий набор и переобучить детектор. При этом основной формат связи между распознаванием и симуляцией уже есть, поэтому развитие не требует переписывать проект с нуля.

## Заключение

Решение работает потому, что в нем есть полный и проверяемый путь от входного файла до физического действия в цифровой среде. Модель товара измеряется через геометрию, фотография анализируется через детектор и визуальные признаки, результат переводится в единый формат, команда проверяется на безопасность, а симуляция подтверждает маршрут фактическим входом объекта в нужную зону.

Это не набор разрозненных демонстрационных скриптов. В проекте есть связанная система: интерфейс, сервер, классификация, анализ изображений, контракт исполнительной части, контроллер движения, симуляция и сохранение артефактов. Именно эта связность и делает решение пригодным для проверки: эксперт может открыть конкретные участки кода, увидеть правило, увидеть команду, увидеть движение и затем сверить итоговые файлы запуска.
