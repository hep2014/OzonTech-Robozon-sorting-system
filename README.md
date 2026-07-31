# Sorting System Control

Веб-продукт для управления сортировочным пайплайном. Пользователь загружает свой `STEP/STP/STL` файл или фото товара, нажимает кнопку запуска, а backend классифицирует объект и открывает PyBullet GUI-анимацию маршрута в зону `B`, `C` или `D`.

## Структура проекта

- `backend/` - FastAPI backend, HTTP API, загрузка файлов и запуск пайплайна.
  - `backend/Dockerfile` - контейнер backend с Python, системными GUI-библиотеками и ядром `system`.
  - `backend/storage/uploads/` - пользовательские CAD-файлы и изображения.
  - `backend/runs/` - технические артефакты выполненных запусков.
  - `backend/results/` - диагностические и проверочные результаты.
- `frontend/` - Vite/TypeScript панель управления.
  - `frontend/Dockerfile` - сборка Vite-приложения и отдача через nginx.
  - `frontend/package.json` и `frontend/node_modules/` - npm-окружение интерфейса.
  - `frontend/dist/` - сборка панели, которую backend может отдавать как статический frontend.
- `system/` - основное ядро: геометрия, CV baseline, классификация, контракты и PyBullet-симуляция.
  - `system/config/pipeline.json` - единый продуктовый конфиг путей, правил классификации, маршрутизации и параметров GUI-анимации.
  - `system/models/` - эталонные STEP/STL-модели, таблица ожидаемых классов и веса CV-модели.
  - `system/blender_dataset/` - Blender-сцены и внутренние скрипты генерации синтетики.

## Пользовательский сценарий

```text
Файл пользователя
        |
frontend: загрузка и кнопка "Запустить анимацию"
        |
backend: сохранение в backend/storage/uploads
        |
system/product_pipeline.py
        |
геометрия или visual CV -> классификация -> команда маршрута
        |
system/simulation/
        |
PyBullet GUI + backend/runs/<run_id>/
```

В интерфейсе больше нет каталога предустановленных моделей, истории запусков, быстрых ручных маршрутов и большой панели ручного редактирования конфига. Для оператора оставлен прямой сценарий: загрузить файл, выбрать товар и запустить анимацию.

Фото-пайплайн не требует заранее известного `object_id`. Сначала backend пробует YOLO object detector из `system/models/sorting_detector.pt`: модель визуально находит товар, возвращает bbox, уверенность и имя распознанного объекта, а затем это имя переводится в `class_id`, `target_zone` и `command`. Параллельно считается visual baseline: foreground-маска, bbox, размер в кадре, округлость, вытянутость, заполненность, центр, касание краев и цветовой контраст с фоном. Эти признаки попадают в `visual_features`, а объяснение fallback-решения - в `visual_decision`.

Если YOLO недоступен, не уверен или не смог связать объект с классом, маршрут строится по visual baseline. Если в необязательной подсказке есть размеры вида `300х200х200`, они проверяются теми же правилами габаритов и могут переопределить semantic-класс YOLO, потому что класс `C` по габаритам имеет приоритет. Для неизвестных фото симуляция также использует `visual_features`, чтобы выбрать демонстрационную форму и размер товара, а не рисовать любой объект одинаковой коробкой.

## Классификация

| Класс | Зона | Условие |
|---|---|---|
| B | B | габариты допустимы, круглое сечение не найдено |
| C | C | хотя бы один габарит вне допустимого диапазона |
| D | D | габариты допустимы, найдено круглое сечение |

Сначала проверяются габариты, затем форма. Если объект одновременно круглый и не проходит по габаритам, итоговый класс будет `C`.

Для CAD габариты берутся из геометрии модели. Для фото основной путь использует YOLO-распознавание объекта и visual-признаки как объясняющий слой. Fallback baseline использует видимый размер в кадре, форму foreground-маски, округлость, вытянутость, заполненность bbox, положение объекта и цветовой контраст с фоном. Если в необязательной подсказке есть размеры вида `300х200х200`, они проверяются теми же правилами габаритов и имеют приоритет над визуальной оценкой размера.

## API

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/api/health` | статус backend и доступность PyBullet |
| GET | `/api/storage` | список загруженных пользователем файлов |
| GET | `/api/storage/{kind}/{file_id}` | получить файл из хранилища |
| POST | `/api/storage/cad` | загрузить `STEP/STP/STL` без запуска |
| POST | `/api/storage/image` | загрузить фото без запуска |
| POST | `/api/animation/cad` | запустить GUI-анимацию по загруженному CAD-файлу |
| POST | `/api/animation/image` | запустить GUI-анимацию по загруженному фото |
| POST | `/api/animation/manual` | внутренний диагностический запуск маршрута `B`, `C` или `D` |

## Запуск разработки

Python-зависимости:

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
```

Frontend-зависимости:

```powershell
npm --prefix frontend install
```

Backend:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

Frontend:

```powershell
npm --prefix frontend run dev
```

Открыть панель:

```text
http://127.0.0.1:5173/
```

## Docker

Общий запуск backend и frontend:

```powershell
docker compose up --build
```

После старта:

```text
frontend: http://127.0.0.1:5173/
backend:  http://127.0.0.1:8000/api/health
```

Compose поднимает два сервиса:

- `backend` - FastAPI + `system`, порт `8000`, bind-mount папок `backend/storage`, `backend/runs`, `backend/results`.
- `frontend` - nginx со сборкой Vite, порт `5173`, проксирует `/api` в backend-контейнер.

Для PyBullet GUI внутри Docker нужен дисплей хоста.

Linux:

```bash
xhost +local:docker
DISPLAY=$DISPLAY docker compose -f docker-compose.yml -f docker-compose.linux.yml up --build
```

После работы можно закрыть доступ:

```bash
xhost -local:docker
```

Windows: запустите X-сервер, например VcXsrv или X410, с разрешением подключений от Docker. В `docker-compose.yml` по умолчанию используется `DISPLAY=host.docker.internal:0.0`.

После сборки frontend backend может отдавать панель из `frontend/dist`:

```powershell
npm --prefix frontend run build
.\.venv\Scripts\python.exe -m uvicorn backend.main:app
```

## PyBullet GUI

Пользовательский запуск всегда рассчитан на PyBullet GUI. Кнопка `Запустить анимацию` открывает окно PyBullet, выполняет маршрут, сохраняет артефакты в `backend/runs/<run_id>/` и закрывает окно после паузы из `system/config/pipeline.json`.

Сцена собирается как презентационный рендер: камера настроена на конвейер, включены тени, добавлены рельсы, ролики, сканирующая рамка, цветные зоны-лотки `B/C/D`, направляющие заслонки и процедурные текстуры резины, металла, пола, картона и пластика. Текстуры генерируются автоматически во временном кеше и не требуют отдельных бинарных ассетов в репозитории.

Если окно PyBullet не появляется, проверьте текущую среду:

```powershell
.\.venv\Scripts\python.exe -m pip show pybullet
.\.venv\Scripts\python.exe -c "import pybullet as p; cid=p.connect(p.GUI); print(cid); p.disconnect(cid)"
```

## Проверка

```powershell
.\.venv\Scripts\python.exe -m pytest
npm --prefix frontend run build
npm --prefix frontend audit --audit-level=moderate
.\.venv\Scripts\python.exe -m pip check
```
