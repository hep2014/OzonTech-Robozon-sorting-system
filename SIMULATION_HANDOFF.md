# Передача по PyBullet-симуляции sorting-system

Дата остановки: 2026-07-31.
Ветка: `feature/simulation-pybullet`.

## Коротко

Реализован первый вертикальный слой физической симуляции сортировочной линии на PyBullet: контракты входного inference JSON, проверка маршрутов, контроллер без зависимости от PyBullet, DIRECT/GUI world, runner, запись JSON/CSV-артефактов, CLI для simulation-only и CLI для CV -> simulation.

Работа не закоммичена, не staged, push не выполнялся.

## Что уже сделано

- Добавлен `requirements-sim.txt` с зависимостью `pybullet`.
- Добавлен пакет `src/simulation/`:
  - `config.py` — dataclass-конфиг геометрии, зон, скорости, timestep, threshold и actuator-параметров.
  - `contracts.py` — `InferenceResult`, `SimulationCommand`, `SimulationResult`, `SimulationEvent`, `TrajectoryPoint`, загрузка и валидация inference JSON.
  - `controller.py` — deterministic routing policy без прямого импорта PyBullet.
  - `world.py` — PyBullet DIRECT/GUI world, floor/conveyor/zones/actuators/product, step и zone detection.
  - `logging.py` — запись `input.json`, `simulation_result.json`, `events.csv`, `trajectory.csv`, `debug.json`.
  - `runner.py` — полный цикл: validate -> spawn -> control loop -> artifacts -> result.
- Добавлены CLI:
  - `scripts/run_simulation.py`
  - `scripts/run_cv_to_simulation.py`
- Добавлены тесты:
  - `tests/test_simulation_controller.py`
  - `tests/test_simulation_runner.py`
  - fixtures в `tests/fixtures/`
- Реализованы сценарии:
  - `route_to_zone_b` -> зона `B`
  - `route_to_zone_c` -> зона `C`
  - `route_to_zone_d` -> зона `D`
  - unknown command -> `safe_stop`
  - command/target-zone mismatch -> `error`
  - low confidence -> `safe_stop`
  - inference `status != "ok"` -> `safe_stop`

## Уже выполненные проверки

Исходное состояние Git перед работой:

```powershell
git status --short
git branch --show-current
git diff
```

Результат: рабочее дерево было чистым, ветка `feature/simulation-pybullet`, diff пустой.

Создано `.venv` на Python 3.11:

```powershell
py -3.11 -m venv .venv
```

Установка `requirements-sim.txt` точной командой сначала упала из-за SSL:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-sim.txt
```

Ошибка: `CERTIFICATE_VERIFY_FAILED` для `files.pythonhosted.org`.

После этого PyBullet установлен успешно так:

```powershell
.\.venv\Scripts\python.exe -m pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org --timeout 120 -r requirements-sim.txt
```

Результат: `pybullet-3.2.7` установлен, exit code `0`.

`pytest` установлен отдельно, потому что полного базового окружения из `requirements.txt` не удалось собрать на Python 3.11:

```powershell
.\.venv\Scripts\python.exe -m pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org --timeout 120 pytest==9.1.1
```

Результат: exit code `0`.

`pip check` был выполнен после установки PyBullet и pytest:

```powershell
.\.venv\Scripts\python.exe -m pip check
```

Результат: `No broken requirements found.`, exit code `0`.

Focused tests прошли:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_simulation_controller.py -v
```

Результат: `8 passed`, exit code `0`.

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_simulation_runner.py -v
```

Результат: `8 passed`, exit code `0`.

Полный suite запускался:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Результат: exit code `1`, collection остановился на отсутствующих базовых пакетах `numpy` и `PIL`.

После этого вручную были установлены часть базовых пакетов:

```powershell
.\.venv\Scripts\python.exe -m pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org --timeout 120 numpy==2.4.6 pillow==12.3.0 networkx==3.5 shapely==2.1.2 trimesh==4.12.2
```

Результат: exit code `0`.

## Где остановились

Остановка произошла на попытке установить `cadquery==2.8.0` для полного существующего CAD/STP test suite:

```powershell
.\.venv\Scripts\python.exe -m pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org --timeout 120 cadquery==2.8.0
```

Этот шаг был прерван пользователем. После прерывания оставшиеся фоновые `pip install cadquery==2.8.0` процессы были остановлены вручную через `Stop-Process`.

Полный `pytest` после установки `numpy`, `PIL`, `trimesh`, `shapely`, `networkx` ещё не перезапускался.

## Важная проблема окружения

`requirements.txt` целиком не установился на Python 3.11, потому что в проекте зафиксирован:

```text
scipy==1.18.0
```

`pip` сообщил, что `scipy==1.18.0` требует Python `>=3.12`, поэтому для полного suite нужно либо использовать проектное окружение на Python 3.12+, либо отдельно решить совместимость окружения. Файлы зависимостей не менялись.

## Что осталось сделать

1. Проверить, что после прерванного `cadquery` окружение в порядке:

```powershell
.\.venv\Scripts\python.exe -m pip check
```

2. Перезапустить focused simulation tests:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_simulation_controller.py -v
.\.venv\Scripts\python.exe -m pytest tests\test_simulation_runner.py -v
```

3. Решить окружение для полного suite и снова выполнить:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

4. Выполнить ручные CLI acceptance checks для:
  - B
  - C
  - D
  - unknown command / safe-stop
  - command/target-zone mismatch

Пример команды:

```powershell
.\.venv\Scripts\python.exe scripts\run_simulation.py --input-json tests\fixtures\inference_route_d.json --output-dir results\simulation_manual_d --engine pybullet --mode direct --seed 42 --save-trajectory --save-events
```

5. Проверить созданные `simulation_result.json`, `events.csv`, `trajectory.csv`, а не только наличие файлов.

6. Обновить README только разделом по PyBullet-симуляции:
  - что делает simulation layer;
  - отличие от Blender;
  - установка `requirements-sim.txt`;
  - команды B/C/D/safe-stop;
  - DIRECT/GUI;
  - CV-to-simulation;
  - структура артефактов;
  - фактически выполненные проверки.

7. Минимально обновить `.gitignore`, если ручные результаты будут писаться в `results/` и текущих правил недостаточно.

8. Выполнить финальные Git-проверки:

```powershell
git status --short
git diff --check
git diff --stat
git diff
```

9. Только после проверки diff — commit и push, если это нужно человеку, который продолжит работу.

## Текущий Git status на момент передачи

```text
?? requirements-sim.txt
?? scripts/run_cv_to_simulation.py
?? scripts/run_simulation.py
?? src/simulation/
?? tests/fixtures/
?? tests/test_simulation_controller.py
?? tests/test_simulation_runner.py
```

Этот файл `SIMULATION_HANDOFF.md` добавлен уже после этого status и тоже должен появиться как untracked.

## Что не проверено

- Ручные CLI acceptance checks ещё не выполнялись.
- `scripts/run_cv_to_simulation.py` ещё не запускался.
- YOLO-интеграция не проверялась, наличие весов локально не проверялось.
- README ещё не обновлён.
- `.gitignore` ещё не обновлён.
- Финальные `git diff --check`, `git diff --stat`, полный `git diff` ещё не выполнялись.
