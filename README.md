# Система управления сортировкой товаров

Это программная часть интеллектуальной роботизированной системы сортировки. Пользователь загружает фотографию или 3D-модель товара, система определяет его категорию, выбирает нужное направление и показывает перемещение объекта в цифровой модели сортировочной линии.

В проект входят сервер на FastAPI, веб-интерфейс на Vite и TypeScript, модуль классификации и компьютерного зрения в папке `system/`, физическая модель на PyBullet, а также инструменты Blender для создания синтетических данных и демонстрационных сцен.

## Содержание

- [Что умеет система](#что-умеет-система)
- [Правила классификации](#правила-классификации)
- [Архитектура](#архитектура)
- [Структура репозитория](#структура-репозитория)
- [Зависимости](#зависимости)
- [Конфигурационные файлы](#конфигурационные-файлы)
- [Запуск локально](#запуск-локально)
- [Запуск через Docker](#запуск-через-docker)
- [Работа с интерфейсом](#работа-с-интерфейсом)
- [HTTP API](#http-api)
- [Как обрабатываются данные](#как-обрабатываются-данные)
- [Файлы, создаваемые при запуске](#файлы-создаваемые-при-запуске)
- [Blender, наборы данных и YOLO](#blender-наборы-данных-и-yolo)
- [Проверка проекта](#проверка-проекта)
- [Ограничения и важные замечания](#ограничения-и-важные-замечания)

## Что умеет система

Система работает как предварительный этап перед основным сортировщиком. На вход поступает фотография или 3D-модель товара, после чего система:

1. Принимает пользовательский файл через веб-интерфейс.
2. Сохраняет файл в локальном хранилище серверной части.
3. Определяет категорию товара:
   - по CAD-модели через геометрию, габариты и поиск круглых сечений;
   - по изображению через YOLO-детектор, если доступны веса, и через базовый визуальный алгоритм как резервный вариант и объясняющий слой.
4. Приводит результат распознавания к единому формату, понятному исполнительной части.
5. Проверяет управляющую команду, уверенность модели и выбранную зону.
6. Запускает моделирование сортировочной линии в окне PyBullet.
7. Сохраняет `run.json`, входные данные, результат моделирования, журнал событий и траекторию объекта.
8. Показывает в веб-интерфейсе категорию, направление, состояние маршрута, причину решения, уверенность модели и расположение созданных файлов.

Общий путь обработки выглядит так:

```text
Фото или файл STEP/STP/STL
  -> веб-интерфейс frontend
  -> загрузка через FastAPI
  -> хранилище backend/storage/uploads
  -> обработка в system/scripts/product_pipeline.py
  -> анализ геометрии или изображения
  -> выбор класса B/C/D
  -> формирование команды route_to_zone_*
  -> моделирование в system/simulation
  -> отображение маршрута в PyBullet
  -> сохранение результата в backend/runs/<run_id>/
```

## Правила классификации

В задаче есть три взаимоисключающие категории. В коде они представлены как `class_id` и `target_zone` со значениями `B`, `C`, `D`.

| Класс | Зона | Название | Условие |
|---|---|---|---|
| `B` | `B` | Подходит для сортировки | Габариты строго больше `10x10x10` мм, строго меньше `450x320x320` мм, круговое сечение не найдено. |
| `C` | `C` | Не подходит по габаритам | Хотя бы один габарит не проходит допустимый диапазон. |
| `D` | `D` | Не подходит без доупаковки | Габариты допустимы, но найдено круглое или цилиндрическое сечение. |

Приоритет правил:

1. Сначала проверяются габариты.
2. Если габариты выходят за допустимые пределы, объект сразу получает класс `C`.
3. Если габариты допустимы, система проверяет наличие круглого сечения.
4. Если круговое сечение найдено, объект получает класс `D`.
5. Если обе проверки пройдены, объект получает класс `B`.

Это важно: если товар одновременно круглый и не проходит по габаритам, итоговый класс будет `C`, потому что габаритный запрет имеет более высокий приоритет.

В реализации эти правила находятся в:

- `system/scripts/config.py` — численные параметры классификации.
- `system/scripts/classifier.py` — проверка габаритов и выбор класса.
- `system/scripts/geometry.py` — извлечение габаритов и поиск круглых сечений в CAD-моделях.
- `system/scripts/cv_inference.py` — визуальная классификация изображения и выбор маршрута.

## Архитектура

```text
frontend/
  Веб-интерфейс на Vite: загрузка файлов, выбор фото или CAD-модели,
  запуск обработки и отображение результата

backend/
  Сервер FastAPI: HTTP API, CORS, раздача frontend/dist,
  хранение файлов и координация работы модулей

system/
  Вычислительное ядро:
  - анализ геометрии CAD-моделей
  - классификация по правилам
  - компьютерное зрение и YOLO
  - единый формат результата распознавания
  - моделирование в PyBullet
  - инструменты Blender для наборов данных

system/models/
  Тестовые модели STEP/STL, expected_classes.csv и веса YOLO

backend/runs/
  Результаты пользовательских запусков

backend/storage/uploads/
  Загруженные фотографии и CAD-файлы
```

Связь серверной и клиентской частей:

- В режиме разработки веб-интерфейс работает через сервер Vite по адресу `http://127.0.0.1:5173`.
- Vite перенаправляет запросы к `/api` на `http://127.0.0.1:8000`.
- При запуске через Docker собранный интерфейс раздаёт nginx, который перенаправляет запросы `/api/` в контейнер `backend:8000`.
- После команды `npm --prefix frontend run build` сервер FastAPI может самостоятельно раздавать содержимое `frontend/dist` через `StaticFiles`.

Связь алгоритмической и исполнительной части:

- Алгоритмическая часть возвращает JSON с `object_id`, `class_id`, `target_zone`, `command`, `status`, `bbox`, `confidence`, `dimensions_mm`.
- Модуль моделирования читает эти данные через `InferenceResult`.
- `SimulationCommand` проверяет, что команда соответствует зоне, уверенность не ниже порога, статус успешный, а зона входит в `B/C/D`.
- `SortingController` преобразует команду в скорость объекта и включение бокового исполнительного механизма.
- `SimulationWorld` создаёт сцену PyBullet, а для тестов без графического окна использует упрощённый кинематический режим DIRECT.

## Структура репозитория

```text
.
+-- backend/
|   +-- app.py
|   +-- main.py
|   +-- schemas.py
|   +-- routers/
|   |   +-- animation.py
|   |   +-- health.py
|   |   +-- storage.py
|   +-- services/
|   |   +-- animation_service.py
|   |   +-- config_service.py
|   |   +-- health_service.py
|   |   +-- storage_service.py
|   +-- storage/uploads/
|   +-- runs/
|   +-- tests/
|   +-- Dockerfile
+-- frontend/
|   +-- src/main.ts
|   +-- src/styles.css
|   +-- index.html
|   +-- package.json
|   +-- package-lock.json
|   +-- vite.config.ts
|   +-- nginx.conf
|   +-- Dockerfile
+-- system/
|   +-- classifier.py
|   +-- config.py
|   +-- geometry.py
|   +-- models.py
|   +-- pipeline.py
|   +-- product_pipeline.py
|   +-- cv_baseline.py
|   +-- cv_learning_baseline.py
|   +-- cv_inference.py
|   +-- cv_compare.py
|   +-- yolo_export.py
|   +-- yolo_runtime.py
|   +-- config/pipeline.json
|   +-- models/
|   +-- simulation/
|   +-- blender_dataset/
|   +-- tests/
+-- docker-compose.yml
+-- docker-compose.linux.yml
+-- pyproject.toml
+-- .gitignore
+-- .dockerignore
+-- README.md
```

### `backend/`

Сервер FastAPI связывает веб-интерфейс с вычислительным ядром `system`.

- `backend/main.py` — точка входа ASGI, которая собирает приложение из маршрутов.
- `backend/app.py` — создание приложения FastAPI, настройка CORS, подключение маршрутов и при необходимости раздача `frontend/dist`.
- `backend/schemas.py` - Pydantic-схемы запросов:
  - `StoredFileRequest` - запуск по ранее загруженному файлу.
  - `ManualAnimationRequest` - ручной диагностический маршрут `B/C/D`.
- `backend/routers/health.py` — `GET /api/health`.
- `backend/routers/storage.py` - загрузка и чтение пользовательских файлов.
- `backend/routers/animation.py` — запуск обработки CAD-модели, изображения или ручного диагностического маршрута.
- `backend/services/config_service.py` - загрузка `system/config/pipeline.json`, поддержка `SORTING_CONFIG_PATH`.
- `backend/services/storage_service.py` — безопасное сохранение файлов, проверка разрешённых расширений и получение списка хранилища.
- `backend/services/animation_service.py` — координация обработки: поиск файла и вызов `run_model_pipeline` или `run_image_pipeline`.
- `backend/services/health_service.py` — состояние серверной части и доступность PyBullet.
- `backend/storage/uploads/` - пользовательские загрузки, разделены на `cad/` и `images/`.
- `backend/runs/` - результаты запусков, по одной папке на `run_id`.
- `backend/tests/` - тесты API через `fastapi.testclient.TestClient`.

### `frontend/`

Одностраничное приложение без React и Vue, написанное на TypeScript и собранное с помощью Vite.

- `frontend/src/main.ts` — состояние интерфейса, формирование HTML, обработчики событий, загрузка файлов и вызовы API.
- `frontend/src/styles.css` — оформление верхней панели, карточек, области загрузки, списка файлов и адаптивной вёрстки.
- `frontend/vite.config.ts` — сервер разработки на порту `5173`, перенаправление `/api` на серверную часть с портом `8000` и сборка в `dist`.
- `frontend/nginx.conf` — раздача собранного приложения и перенаправление `/api/` в контейнер серверной части.
- `frontend/package.json` — команды npm `dev`, `build`, `preview` и зависимости для разработки.
- `frontend/Dockerfile` - многоэтапная сборка: Node 22 для Vite, nginx для отдачи статики.

Интерфейс поддерживает:

- вкладки `Фото товара` и `3D-модель`;
- загрузку файлов перетаскиванием;
- выбор ранее загруженных файлов;
- подсказку размеров для фото, например `короб 300х200х200`;
- запуск анимации;
- вывод категории, зоны, уверенности модели, источника классификации и причины решения;
- состояние серверной части и доступность PyBullet.

### `system/`

Основное вычислительное ядро проекта.

- `system/scripts/config.py` — класс данных `SortingConfig`: допустимые размеры, строгие границы, порог округлости и параметры преобразования STEP-моделей в полигональную сетку.
- `system/scripts/classifier.py` — правила классификации B/C/D.
- `system/scripts/models.py` — классы данных для результатов классификации, геометрии и анализа.
- `system/scripts/geometry.py` — загрузка STL и STEP, объединение сцены в полигональную сетку, вычисление ориентированных габаритов и поиск круглых сечений.
- `system/scripts/pipeline.py` — пакетный анализ CAD-файлов и запись отчётов в форматах JSON, JSONL и CSV.
- `system/scripts/product_pipeline.py` — основная цепочка: модель или фотография → распознавание → моделирование → сохранение `run.json`.
- `system/scripts/cv_baseline.py` — базовый алгоритм компьютерного зрения: маска объекта, связные компоненты, ограничивающая рамка и признаки формы, размера и цвета.
- `system/scripts/cv_learning_baseline.py` — обучаемый калибратор ограничивающей рамки поверх базового детектора.
- `system/scripts/cv_inference.py` — преобразование результатов компьютерного зрения и YOLO в маршрут B/C/D, резервная визуальная проверка и приоритет габаритов.
- `system/scripts/yolo_export.py` — экспорт данных Blender в набор для обучения детектора YOLO.
- `system/scripts/yolo_runtime.py` — запуск Ultralytics YOLO: обучение, проверка и распознавание изображений.
- `system/scripts/cv_compare.py` — сравнение базового алгоритма, калибратора и результатов проверки YOLO.
- `system/simulation/` — формат входных данных, контроллер, сцена PyBullet, цикл моделирования и сохранение результатов.
- `system/blender_dataset/` — сцены Blender, создание синтетических данных, отрисовка изображений и сценарии анимации.
- `system/models/` - эталонные STP/STL модели, `expected_classes.csv`, `sorting_detector.pt`.
- `system/tests/` - модульные и интеграционные тесты ядра.

### `system/simulation/`

Цифровая исполнительная часть.

- `config.py` - геометрия мира: размеры конвейера, позиции камеры, сортировщика и зон, скорость ленты, радиус зон, порог уверенности.
- `contracts.py` — входной JSON с результатом распознавания, поддерживаемые команды, правила безопасной остановки, события, траектория и итог моделирования.
- `controller.py` - `SortingController`, который превращает команду маршрута в скорости движения и активацию исполнительного механизма.
- `world.py` - сцена PyBullet для режимов GUI и DIRECT: пол, конвейер, зоны, сканер, боковые исполнительные механизмы, формы товаров и процедурные текстуры.
- `runner.py` - основной цикл моделирования: появление объекта, прохождение камеры и сортировщика, включение механизма, вход в зону и завершение сценария.
- `logging.py` - запись `input.json`, `simulation_result.json`, `events.csv`, `trajectory.csv`, `debug.json`.

## Зависимости

### Python

Проект рассчитан на Python `>=3.12,<3.13`. Все Python-зависимости зафиксированы в `pyproject.toml`.

| Пакет | Версия | Назначение |
|---|---:|---|
| `fastapi` | `0.139.2` | HTTP API серверной части. |
| `uvicorn` | `0.51.0` | ASGI-сервер для FastAPI. |
| `pydantic` | `2.13.4` | Валидация схем API. |
| `python-multipart` | `0.0.32` | Приём файлов, отправленных в формате multipart. |
| `httpx` | `0.28.1` | Клиентский слой, используется тестовым стеком FastAPI. |
| `pytest` | `9.1.1` | Тестирование серверной части и модулей `system`. |
| `numpy` | `2.4.6` | Геометрия, компьютерное зрение и численные расчёты. |
| `scipy` | `1.18.0` | Морфологические операции и поиск связных компонентов. |
| `pillow` | `12.3.0` | Чтение изображений и процедурные текстуры. |
| `trimesh` | `4.12.2` | Загрузка STL, вычисление ориентированных габаритов и сечений полигональной сетки. |
| `shapely` | `2.1.2` | Оценка 2D-контуров и круглотости. |
| `cadquery` | `2.8.0` | Импорт STEP/STP и преобразование CAD-геометрии в полигональную сетку. |
| `pybullet` | `3.2.7` | Цифровое моделирование исполнительной части. |
| `ultralytics` | `8.4.112` | Обучение, проверка и запуск YOLO на фотографиях. |

### Веб-интерфейс

Зависимости веб-интерфейса перечислены в `frontend/package.json`, а их точные версии зафиксированы в `frontend/package-lock.json`.

| Пакет | Версия | Назначение |
|---|---:|---|
| `typescript` | `5.9.2` | Типизация кода веб-интерфейса. |
| `vite` | `7.3.6` | Сервер разработки и сборка готовой версии. |

Для локальной разработки рекомендуется Node.js 22.x: эта же версия используется в Dockerfile веб-интерфейса (`node:22-alpine`).

### Системные зависимости

Для полного сценария нужны:

- Python 3.12.
- Node.js и npm.
- Docker Desktop или Docker Engine, если используется контейнерный запуск.
- доступ к графическому дисплею для окна PyBullet.
- В Windows для вывода графики из Docker обычно нужен X-сервер, например VcXsrv или X410.
- В Linux контейнеру нужен доступ к сокету X11.
- Blender, если запускаются скрипты из `system/blender_dataset/`.
- Видеокарта необязательна: по умолчанию YOLO работает на процессоре (`cpu`).

## Конфигурационные файлы

### `system/config/pipeline.json`

Это основной файл настроек проекта. Серверная часть перечитывает его через `current_config()`, поэтому многие изменения применяются без перезапуска процесса.

Ключевые секции:

- `app` — имя, версия и описание приложения для метаданных FastAPI.
- `paths` — пути к `expected_classes.csv`, хранилищу, загруженным файлам, результатам запусков и `frontend/dist`.
- `classification` - правила B/C/D:
  - `min_dimensions_mm`: `[10.0, 10.0, 10.0]`;
  - `max_dimensions_mm`: `[450.0, 320.0, 320.0]`;
  - `strict_dimension_limits`: `true`;
  - `circularity_threshold`: `0.8`.
- `cv` — настройки обработки фотографий:
  - `detector`: `yolo_object`;
  - `yolo_weights`: `system/models/sorting_detector.pt`;
  - `yolo_class_mode`: `object`;
  - `yolo_confidence`: `0.45`;
  - `yolo_imgsz`: `640`;
  - `yolo_device`: `cpu`;
  - `fallback_detector`: `visual_baseline`.
- `simulation` — режим и параметры моделирования:
  - `mode`: `gui`;
  - `seed`: `42`;
  - `max_seconds`: `10.0`;
  - `confidence_threshold`: `0.5`;
  - `realtime`: `true`;
  - `gui_linger_seconds`: `4.0`;
  - `save_events`: `true`;
  - `save_trajectory`: `true`.
- `routing` — соответствие зоны управляющей команде:
  - `B`: `route_to_zone_b`;
  - `C`: `route_to_zone_c`;
  - `D`: `route_to_zone_d`.

Как использовать другой файл настроек:

```powershell
$env:SORTING_CONFIG_PATH = "C:\path\to\pipeline.json"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

Если путь относительный, он разрешается от корня проекта.

### `pyproject.toml`

Описывает Python-пакет `sorting-system-control`.

- `requires-python = ">=3.12,<3.13"`.
- `dependencies` - полный список рабочих и тестовых зависимостей.
- `tool.setuptools.packages.find.include` - пакеты `backend*` и `system*`.
- `tool.pytest.ini_options.testpaths` - тесты в `backend/tests` и `system/tests`.
- `cache_dir = "system/.pytest_cache"` — папка локального кэша pytest.

### `frontend/package.json`

Описывает веб-приложение:

- `npm run dev` — запуск сервера разработки Vite на `127.0.0.1:5173`.
- `npm run build` — создание готовой сборки в `frontend/dist`.
- `npm run preview` — предварительный просмотр собранной версии.

### `frontend/vite.config.ts`

- `root: "."`.
- `build.outDir: "dist"`.
- `server.port: 5173`.
- `server.proxy["/api"] = "http://127.0.0.1:8000"`.

### `frontend/nginx.conf`

Используется только в Docker-образе веб-интерфейса.

- Отдает `/usr/share/nginx/html`.
- `try_files $uri $uri/ /index.html` поддерживает маршрутизацию одностраничного приложения.
- `/api/` проксируется в `http://backend:8000/api/`.

### `docker-compose.yml`

Поднимает два сервиса:

- `backend`:
  - контекст сборки `.` и `backend/Dockerfile`;
  - порт `8000:8000`;
  - переменные `PYTHONUNBUFFERED`, `SORTING_CONFIG_PATH`, `DISPLAY`, `QT_X11_NO_MITSHM`, `LIBGL_ALWAYS_INDIRECT`;
  - подключение локальных каталогов `backend/storage`, `backend/runs`, `backend/results`;
  - проверка состояния через `/api/health`.
- `frontend`:
  - контекст сборки `./frontend`;
  - nginx с собранным Vite-приложением;
  - запускается после успешной проверки состояния серверной части;
  - порт `5173:80`.

### `docker-compose.linux.yml`

Дополнительные настройки графического режима для Linux:

- подставляет `DISPLAY=${DISPLAY:-:0}`;
- монтирует `/tmp/.X11-unix:/tmp/.X11-unix:rw`.

### `.gitignore`

Исключает виртуальные окружения, кэш, сборку веб-интерфейса, `node_modules`, пользовательские загрузки, результаты запусков и почти все файлы весов `.pt`. Файл `system/models/sorting_detector.pt` оставлен в репозитории, потому что он входит в состав решения.

### `.dockerignore`

Исключает `.git`, файлы среды разработки, виртуальные окружения, кэш Python, сборку веб-интерфейса и создаваемые результаты, чтобы контекст Docker оставался компактным.

### `system/models/expected_classes.csv`

Эталонная таблица для встроенных моделей:

- `file` - путь к STP/STL.
- `model_name` - человекочитаемое имя.
- `format` - формат модели.
- `expected_class` и `expected_zone`.
- `expected_reason`.
- `expect_dimension_valid`.
- `expect_circular_section`.

Таблица используется:

- тестами ожиданий;
- при распознавании YOLO в режиме `object`;
- для сопоставления смыслового идентификатора объекта с классом и маршрутом.

## Запуск локально

Команды ниже рассчитаны на Windows PowerShell из корня репозитория:

```powershell
cd C:\Users\sie45\PycharmProjects\sorting-system
```

### 1. Создать виртуальное окружение Python

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -e .
```

Если `py -3.12` недоступен, используйте полный путь к установленному Python 3.12:

```powershell
C:\Path\To\Python312\python.exe -m venv .venv
```

### 2. Установить зависимости веб-интерфейса

```powershell
npm --prefix frontend install
```

Для автоматической сборки и полностью воспроизводимой установки используйте:

```powershell
npm --prefix frontend ci
```

### 3. Запустить серверную часть

В первом терминале:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Проверка:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
```

В ответе важно проверить:

- `status: "ok"` - серверная часть запущена.
- `pybullet: true` - Python может импортировать PyBullet.
- `mode: "gui"` - пользовательский сценарий настроен на анимацию в графическом окне.

### 4. Запустить веб-интерфейс

Во втором терминале:

```powershell
npm --prefix frontend run dev
```

Открыть:

```text
http://127.0.0.1:5173/
```

### 5. Запустить собранный веб-интерфейс через серверную часть

Если нужно отдать веб-интерфейс тем же FastAPI-процессом:

```powershell
npm --prefix frontend run build
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

После этого серверная часть найдёт `frontend/dist` и смонтирует его на `/`.

Открыть:

```text
http://127.0.0.1:8000/
```

## Запуск через Docker

### Обычный запуск

```powershell
docker compose up --build
```

После старта:

```text
frontend: http://127.0.0.1:5173/
backend:  http://127.0.0.1:8000/api/health
```

Остановить:

```powershell
docker compose down
```

### Docker и графическое окно PyBullet на Windows

Контейнер серверной части использует:

```yaml
DISPLAY: ${DISPLAY:-host.docker.internal:0.0}
```

Чтобы окно PyBullet открылось из контейнера, в Windows потребуется X-сервер:

1. Установить и запустить VcXsrv или X410.
2. Разрешить подключения от Docker.
3. Убедиться, что `DISPLAY` соответствует X-серверу, обычно `host.docker.internal:0.0`.
4. Запустить `docker compose up --build`.

Если графический интерфейс не открывается, сначала проверьте локальный запуск без Docker. Так проще отделить проблему PyBullet от проблемы X11-проброса.

### Docker и графическое окно PyBullet на Linux

Перед запуском разрешите Docker подключаться к локальному X-серверу:

```bash
xhost +local:docker
DISPLAY=$DISPLAY docker compose -f docker-compose.yml -f docker-compose.linux.yml up --build
```

После завершения работы снова закройте доступ:

```bash
xhost -local:docker
```

## Работа с интерфейсом

1. Откройте `http://127.0.0.1:5173/`.
2. Проверьте индикаторы в шапке:
   - `Сервис работает`;
   - `Анимация доступна`.
3. Выберите тип входа:
   - `Фото товара`;
   - `3D-модель`.
4. Загрузите файл:
   - фото: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`;
   - CAD: `.stl`, `.stp`, `.step`.
5. Для фото можно указать подсказку размеров в поле `Размеры, если известны`, например:

```text
короб 300х200х200
```

6. Нажмите `Запустить анимацию`.
7. Дождитесь завершения анимации в окне PyBullet.
8. В блоке результата появятся:
   - состояние моделирования;
   - категория;
   - итоговая зона;
   - источник решения;
   - уверенность;
   - время моделирования;
   - причина классификации.

## HTTP API

| Метод | Путь | Назначение |
|---|---|---|
| `GET` | `/api/health` | Состояние серверной части, версия, режим работы и доступность PyBullet. |
| `GET` | `/api/storage` | Список загруженных CAD и файлов изображений. |
| `GET` | `/api/storage/{kind}/{file_id}` | Получить загруженный файл. `kind` - `cad` или `images`. |
| `POST` | `/api/storage/cad` | Загрузить `STEP/STP/STL` без запуска моделирования. |
| `POST` | `/api/storage/image` | Загрузить изображение без запуска моделирования. |
| `POST` | `/api/animation/cad` | Классифицировать CAD-модель и запустить анимацию в PyBullet. |
| `POST` | `/api/animation/image` | Классифицировать фотографию и запустить анимацию в PyBullet. |
| `POST` | `/api/animation/manual` | Диагностический запуск маршрута `B`, `C` или `D` без входного файла. |

Пример ручного запуска маршрута:

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/api/animation/manual `
  -ContentType "application/json" `
  -Body '{"target_zone":"D"}'
```

Пример запуска по уже загруженному файлу:

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/api/animation/cad `
  -ContentType "application/json" `
  -Body '{"file_id":"20260731_120000_000000_sample.step"}'
```

## Как обрабатываются данные

### Обработка CAD-модели

Основная функция: `system.scripts.product_pipeline.run_model_pipeline()`.

Как это работает:

1. Проверяется существование файла и расширение `.stl`, `.step`, `.stp`.
2. Создаётся папка запуска `backend/runs/<run_id>/`.
3. `system.scripts.pipeline.analyze_file()` вызывает `system.scripts.geometry.analyze_geometry()`.
4. `load_mesh()` загружает:
   - STL через `trimesh`;
   - STEP/STP через `cadquery`, затем преобразует в треугольную сетку.
5. Полигональная сетка приводится к одному `Trimesh`.
6. `orient_mesh()` считает ориентированный ограничивающий параллелепипед, чтобы габариты не зависели от поворота модели.
7. `detect_circular_sections()` режет модель плоскостями по главным осям и оценивает 2D-контуры.
8. `classify_dimensions()` применяет правила `C -> D -> B`.
9. `analysis_to_inference()` переводит результат в контракт исполнительной части.
10. `run_simulation()` запускает графическое окно PyBullet.
11. `run.json` сохраняет полный результат.

Поддерживаемые форматы 3D-моделей:

```text
.stl
.step
.stp
```

### Обработка изображения

Основная функция: `system.scripts.product_pipeline.run_image_pipeline()`.

Как это работает:

1. Проверяется существование файла и расширение `.bmp`, `.jpeg`, `.jpg`, `.png`, `.webp`.
2. `detect_visual_features_from_rgb()` вычисляет признаки изображения:
   - маску объекта;
   - ограничивающую рамку;
   - долю площади объекта;
   - долю площади ограничивающей рамки;
   - отношение ширины к высоте;
   - соотношение сторон;
   - коэффициент заполнения;
   - коэффициент округлости;
   - вытянутость;
   - координаты центра объекта;
   - касание границ кадра;
   - цветовой контраст объекта с фоном.
3. Если `cv.detector = "yolo_object"` и файл весов существует, запускается `infer_with_yolo_detector()`.
4. YOLO возвращает наиболее подходящую ограничивающую рамку и имя класса.
5. При `yolo_class_mode = "object"` имя класса связывается с `expected_classes.csv`.
6. Базовый визуальный алгоритм добавляется как объясняющий слой.
7. Если YOLO недоступен, не дал уверенного класса или упал, система переходит на `infer_with_rgb_detector()`.
8. Базовый визуальный алгоритм самостоятельно выбирает `B/C/D` по размеру, круглотости и подсказке габаритов.
9. `routed_detection_to_inference()` формирует входные данные для моделирования.
10. Запускается графическое окно PyBullet.

Как работает приоритет габаритов:

- Если в подсказке к фото есть размеры вида `300x200x200` или `300х200х200`, они проверяются как реальные габариты.
- Если указанные размеры выходят за допустимый диапазон, визуальная проверка может переопределить класс YOLO и назначить категорию `C`.

### Запуск моделирования

Основная функция: `system.simulation.runner.run_simulation()`.

Как это работает:

1. `InferenceResult.from_dict()` проверяет входной JSON.
2. `SimulationCommand.from_inference()` проверяет:
   - команда известна;
   - команда соответствует `target_zone`;
   - `status == "ok"`;
   - значение уверенности указано;
   - уверенность не ниже `simulation.confidence_threshold`;
   - зона входит в `B/C/D`.
3. Если проверка не пройдена, система выполняет безопасную остановку `safe_stop`.
4. Если маршрут корректен, создаётся сцена PyBullet.
5. Объект появляется в начальной зоне.
6. До позиции сортировщика объект движется по конвейеру.
7. Для `B` объект продолжает движение вперед в зону `B`.
8. Для `C` включается левый боковой исполнительный механизм.
9. Для `D` включается правый боковой исполнительный механизм.
10. При входе в нужную зону результат становится `completed`.
11. При входе в неправильную зону результат становится `error`.
12. При превышении лимита времени результат становится `timeout`.

В графическом режиме отображаются:

- конвейер;
- боковые направляющие;
- ролики;
- сканирующая рамка;
- зоны `B/C/D`;
- лотки зон;
- боковые исполнительные механизмы для зон `C` и `D`;
- товар в форме коробки, цилиндра или вытянутой коробки;
- процедурные текстуры для пола, резины, металла, картона, пластика и зон.

## Файлы, создаваемые при запуске

Каждый пользовательский запуск создает папку:

```text
backend/runs/<run_id>/
```

Обычно внутри находятся:

```text
run.json
simulation/
  input.json
  simulation_result.json
  events.csv
  trajectory.csv
  debug.json
```

`run.json` содержит:

- `run_id`;
- `created_at`;
- `source_type`: `model`, `image` или `manual_simulation`;
- `source`;
- `analysis` для CAD-запуска или `null` для фотографии или ручного запуска;
- `inference`;
- `simulation`;
- `artifacts`.

`simulation/input.json` - нормализованный набор входных данных распознавания.

`simulation/simulation_result.json` - итог маршрута:

- `status`;
- `success`;
- `final_zone`;
- `final_position_m`;
- `duration_s`;
- `steps`;
- ссылки на файлы событий, траектории и отладочной информации.

`simulation/events.csv` - события сценария:

- `spawn`;
- `camera_zone`;
- `sorter_reached`;
- `actuator_c_on` или `actuator_d_on`;
- `zone_entered`;
- `completed`;
- `safe_stop`;
- `error`;
- `timeout`.

`simulation/trajectory.csv` - покадровая траектория объекта:

- время;
- позиция `x/y/z`;
- скорость `vx/vy/vz`;
- текущая зона, если объект вошел в радиус зоны.

`simulation/debug.json` — параметры моделирования, разобранная команда, количество событий и точек траектории.

## Blender, наборы данных и YOLO

Папка `system/blender_dataset/` содержит инструменты для создания синтетических изображений, наборов данных и демонстрационных анимаций. Эти скрипты запускаются встроенным интерпретатором Blender, а не обычной командой `python`.

### Структура

```text
system/blender_dataset/
+-- scenes/
|   +-- sorting_scene.blend
|   +-- robozon.blend
+-- configs/
|   +-- dataset_config.json
|   +-- dataset_config.example.json
|   +-- dataset_large_config.json
+-- scripts/
|   +-- blender_pipeline.py
|   +-- generate_dataset.py
|   +-- run_sorting_scene.py
|   +-- stl_to_png.py
+-- classifier_results/
```

### Настройки Blender

`dataset_config.json` и `dataset_large_config.json` описывают:

- папку моделей;
- выходную папку;
- число изображений на модель;
- начальное значение генератора;
- единицы измерения;
- движок отрисовки;
- разрешение;
- камеры;
- имена объектов сцены;
- точки маршрута;
- кадры анимации;
- объекты исполнительных механизмов;
- ограничения на размещение объектов;
- случайное освещение;
- материалы;
- сохранение цветных изображений, масок, карт глубины и метаданных;
- путь к результатам классификатора.

### Создание синтетического набора данных

Пример:

```powershell
blender `
  --background system\blender_dataset\scenes\sorting_scene.blend `
  --python system\blender_dataset\scripts\generate_dataset.py `
  -- `
  --project-root . `
  --config system\blender_dataset\configs\dataset_config.json `
  --output-dir system\blender_dataset\output `
  --images-per-model 5 `
  --continue-on-error
```

Результат:

```text
system/blender_dataset/output/
  images/
  masks/
  depth/
  annotations/
  manifest.csv
  dataset_summary.json
  generation.log
```

### Отрисовка одной модели в PNG

```powershell
blender `
  --background system\blender_dataset\scenes\sorting_scene.blend `
  --python system\blender_dataset\scripts\stl_to_png.py `
  -- `
  --project-root . `
  --model system\models\Короб 300х200х200.stl `
  --output backend\results\preview.png
```

### Blender-анимация маршрута

```powershell
blender `
  --background system\blender_dataset\scenes\sorting_scene.blend `
  --python system\blender_dataset\scripts\run_sorting_scene.py `
  -- `
  --project-root . `
  --model system\models\Бутылка.stl `
  --result-json system\blender_dataset\classifier_results\objects\bottle_d_circular.json `
  --output-dir system\blender_dataset\output\demo_bottle `
  --animate `
  --render `
  --video-format mp4
```

### Экспорт набора данных для YOLO

Логика экспорта находится в `system/scripts/yolo_export.py`. Модуль читает `manifest.csv`, делит данные на обучающую, проверочную и тестовую части по идентификатору объекта, копирует изображения или создаёт на них жёсткие ссылки, записывает разметку YOLO в формате `cx cy w h`, а также создаёт `data.yaml`, `export_manifest.csv` и `summary.json`.

Поддерживаемые режимы класса YOLO:

- `product` - один класс `product`;
- `object` - классом является `object_id`;
- `zone` - классом является `target_zone` или `class_id`.

Модуль запуска YOLO находится в `system/scripts/yolo_runtime.py`:

- `train_yolo_detector()` - обучение Ultralytics YOLO.
- `validate_yolo_detector()` - проверка модели и сохранение итоговой сводки.
- `predict_yolo_detections()` - распознавание одного изображения.

## Проверка проекта

### Тесты Python

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Что покрывается:

- `backend/tests/test_backend_api.py` — состояние сервера, загрузка файлов, обработка CAD-моделей и изображений, ручной запуск.
- `system/tests/test_classifier.py` - правила B/C/D и граничные условия.
- `system/tests/test_geometry.py` — округлость, габариты с учётом ориентации, обработка STL и пакетная обработка ошибок.
- `system/tests/test_model_expectations.py` - все модели из `system/models` соответствуют `expected_classes.csv`.
- `system/tests/test_product_pipeline.py` — преобразование анализа в результат распознавания, сохранение запуска и обработка изображений.
- `system/tests/test_cv_baseline.py` - ограничивающая рамка, IoU, признаки объекта на переднем плане.
- `system/tests/test_cv_inference.py` — визуальная маршрутизация, подсказки размеров и переопределение результата YOLO.
- `system/tests/test_cv_learning_baseline.py` — разделение данных на обучающую, проверочную и тестовую части, а также калибратор ограничивающей рамки.
- `system/tests/test_cv_compare.py` — сводка метрик базового алгоритма компьютерного зрения и YOLO.
- `system/tests/test_yolo_export.py` — формат ограничивающей рамки YOLO, карта классов и структура экспортированного набора.
- `system/tests/test_simulation_controller.py` - маршруты, безопасная остановка, ошибки команд.
- `system/tests/test_simulation_runner.py` — полный цикл моделирования, создание файлов CSV/JSON и корректное закрытие соединения PyBullet.

### Сборка веб-интерфейса

```powershell
npm --prefix frontend run build
```

### Проверка Python зависимостей

```powershell
.\.venv\Scripts\python.exe -m pip check
```

### Проверка npm-пакетов

```powershell
npm --prefix frontend audit --audit-level=moderate
```

## Полезные команды разработки

### Пакетно проанализировать встроенные модели

```powershell
.\.venv\Scripts\python.exe -c "from system.scripts.pipeline import analyze_path; analyze_path('system/models', 'backend/results/model_analysis')"
```

Результаты будут в:

```text
backend/results/model_analysis/
  *.json
  summary.jsonl
  summary.csv
```

### Проверить графическое окно PyBullet локально

```powershell
.\.venv\Scripts\python.exe -m pip show pybullet
.\.venv\Scripts\python.exe -c "import pybullet as p; cid=p.connect(p.GUI); print(cid); p.disconnect(cid)"
```

### Запустить моделирование без графического окна

Полезно для отладки на сервере без дисплея:

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from system.scripts.product_pipeline import load_product_config, run_manual_simulation; c=load_product_config(); c['simulation']['mode']='direct'; c['simulation']['realtime']=False; print(run_manual_simulation({'object_id':'manual_zone_b','class_id':'B','target_zone':'B','command':'route_to_zone_b','status':'ok','bbox':None,'confidence':1.0,'dimensions_mm':[300,200,200]}, c)['simulation'])"
```

## Ограничения и важные замечания

- Пользовательский сценарий рассчитан на графическое окно PyBullet. Если нет графического дисплея, используйте `simulation.mode = "direct"` только для тестов и серверной проверки.
- В Docker графический режим требует проброса X11. Без него серверная часть запустится, но окно пользовательской анимации не откроется.
- STEP/STP требует `cadquery`. STL читается через `trimesh`.
- STL не хранит единицы измерения, поэтому координаты трактуются как миллиметры с `scale_to_mm=1.0`.
- YOLO веса `system/models/sorting_detector.pt` включены в репозиторий как исключение из правила игнорирования `*.pt`.
- Если YOLO недоступен, файл весов отсутствует или модель не смогла определить класс, система использует базовый визуальный алгоритм.
- Базовый визуальный алгоритм использует эвристические признаки изображения, поэтому указание реальных размеров повышает надёжность маршрутизации по фотографии.
- `backend/runs/`, `backend/results/` и пользовательские загрузки создаются во время работы программы и не должны попадать в Git, кроме файлов `.gitkeep`.
- Blender-скрипты требуют установленный Blender и запускаются через `blender --python`, а не через обычный интерпретатор Python.
- Физического прототипа в репозитории нет. Исполнительная часть представлена цифровыми моделями PyBullet и Blender, а также алгоритмом управления маршрутом.

## Что находится в репозитории как материалы решения

- Исходный код серверной и клиентской частей.
- Исходный код классификации, компьютерного зрения, инструментов YOLO и моделирования.
- Конфигурации продукта и Blender-сцен.
- Тестовые CAD-модели в STP/STL.
- Таблица ожидаемых классов для тестового набора.
- Веса `system/models/sorting_detector.pt`.
- Blender-сцены `sorting_scene.blend` и `robozon.blend`.
- Тесты для классификации, API, компьютерного зрения, экспорта данных и моделирования.

Когда появятся внешние материалы — демонстрационные видео, крупные наборы данных, дополнительные веса моделей или архивы CAD-файлов — ссылки на них стоит добавить в отдельный раздел README и кратко описать содержимое каждого ресурса.
