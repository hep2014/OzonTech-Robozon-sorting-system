# Blender Dataset Sorting

Проект автоматизирует Blender-сцену сортировочного конвейера и генерацию синтетических данных. Blender не классифицирует продукты: он импортирует 3D-модель, масштабирует её, размещает на конвейере, читает внешний classifier result JSON и визуализирует маршрут B, C или D.

## Архитектура

- `scenes/sorting_scene.blend` — готовая сцена сортировочного конвейера.
- `scripts/run_sorting_scene.py` — один запуск preview или сортировочной анимации.
- `scripts/generate_dataset.py` — batch-генератор RGB, mask, depth, annotation и manifest.
- `scripts/stl_to_png.py` — утилита STL/модель в один PNG.
- `scripts/blender_pipeline.py` — общий код импорта, масштаба, рендера, depth, mask, bbox и анимации.
- `configs/dataset_config.json` — рабочая конфигурация, по умолчанию берёт модели из `../models`.
- `configs/dataset_config.example.json` — переносимый пример конфигурации.
- `classifier_results/objects/*.json` — примеры результатов внешнего классификатора.

## Требования

- Blender 5.2.0 LTS.
- Windows PowerShell или Linux/macOS shell.
- Поддерживаемые форматы модели: STL обязательно, также подключены OBJ, FBX, GLB и GLTF при наличии соответствующих операторов Blender.
- STEP/STP нужно конвертировать вне Blender: STEP/STP -> FreeCAD/CadQuery -> STL/OBJ/GLTF -> этот проект.

## Система сцены

- `1 Blender Unit = 1 meter`.
- Ось `Y` — направление основного конвейера.
- `B` идёт прямо в положительный `Y`.
- `C` уходит в отрицательный `X`.
- `D` уходит в положительный `X`.
- Верх конвейера примерно `Z=0.86`.

Обязательные имена объектов сцены:

- `CAM_RGB_TOP`
- `CAM_RGB_SIDE`
- `CONVEYOR_BELT`
- `PRODUCT_SPAWN_POINT`
- `CAMERA_ZONE`
- `PRODUCTS`
- `LIGHT_MAIN`
- `LIGHT_FILL`
- `LIGHT_SIDE`
- `ACTUATOR_C_ROD`
- `ACTUATOR_C_PUSHER`
- `ACTUATOR_D_ROD`
- `ACTUATOR_D_PUSHER`

## Установка

Склонируйте или скопируйте проект в любую папку. В исходном коде не нужно менять пути. Команды ниже выполняются из папки `blender_dataset`; launcher-скрипты сами переходят в неё перед запуском Blender. Единственный абсолютный путь, который указывает пользователь, это путь к `blender.exe` или бинарнику `blender`.

Пример пути Blender на Windows:

```powershell
C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe
```

## Preview

Windows PowerShell:

```powershell
& "C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe" scenes/sorting_scene.blend --background --python scripts/run_sorting_scene.py -- --model "../models/Короб 300х200х200.stl" --output-dir output/preview --config configs/dataset_config.json --preview
```

Через launcher:

```powershell
.\run_preview.ps1 -BlenderPath "C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe" -Model "../models/Короб 300х200х200.stl" -OutputDir "output/preview"
```

Linux/macOS:

```bash
./run_preview.sh /path/to/blender "../models/Короб 300х200х200.stl" output/preview
```

Ожидаемый результат: `rgb/*.png`, `mask/*.png`, `depth/*.exr`, `metadata.json`, `run.log`, статус `completed`.

## Один Sorting Run

```powershell
& "C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe" scenes/sorting_scene.blend --background --python scripts/run_sorting_scene.py -- --model "../models/Короб 300х200х200.stl" --result-json classifier_results/objects/box_b.json --output-dir output/box_b_run --config configs/dataset_config.json --seed 42 --animate --render --save-depth --save-mask
```

Короткий тест frame sequence:

```powershell
& "C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe" scenes/sorting_scene.blend --background --python scripts/run_sorting_scene.py -- --model "../models/Короб 300х200х200.stl" --result-json classifier_results/objects/box_b.json --output-dir output/route_b_frames_test --config configs/dataset_config.json --animate --render --frame-end 12 --no-save-depth --no-save-mask
```

Для MP4:

```powershell
& "C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe" scenes/sorting_scene.blend --background --python scripts/run_sorting_scene.py -- --model "../models/Короб 300х200х200.stl" --result-json classifier_results/objects/box_b.json --output-dir output/route_b_video_test --config configs/dataset_config.json --animate --render --frame-end 12 --video-format mp4 --no-save-depth --no-save-mask
```

## End-to-End из корня репозитория

Скрипт `scripts/run_end_to_end.py` сначала классифицирует STL/STEP модель основным Python-пайплайном, сохраняет `classifier_result.json`, затем запускает Blender-сцену с этим JSON. Для STEP/STP он ищет соседний STL/OBJ/GLTF/GLB с тем же именем, потому что Blender-сцена не импортирует STEP напрямую.

```powershell
.\.venv\Scripts\python.exe scripts\run_end_to_end.py "models\Бутылка.stp" --output-dir "blender_dataset\output\end_to_end_bottle"
```

Ожидаемый результат: `classifier_result.json`, `metadata.json`, `rgb/*.png`, `run.log`, статус `completed`.

## Classifier JSON

Минимальный формат:

```json
{
  "object_id": "box_300_200_200",
  "class_id": "B",
  "target_zone": "B",
  "dimensions_mm": [301.0, 200.5, 200.0],
  "has_circular_section": false,
  "is_dimension_valid": true,
  "reason": "dimensions_valid"
}
```

Правила:

- `class_id` и `target_zone` принимают только `B`, `C`, `D`.
- `class_id` должен совпадать с `target_zone`.
- Неизвестный класс останавливает продукт перед сортировщиком.
- Без `--strict` ошибка пишется в metadata, процесс может завершиться кодом `0`.
- С `--strict` контролируемая ошибка маршрута возвращает код `2`.

## Output

`run_sorting_scene.py` создаёт:

```text
output/<run_id>/
├── rgb/
├── mask/
├── depth/
├── frames/
├── video/
├── metadata.json
└── run.log
```

- RGB: PNG.
- Mask: binary PNG, фон `0`, продукт `255`.
- Depth: OpenEXR, единицы — метры.
- Frames: PNG-последовательность анимации.
- Video: MP4, если включён `--video-format mp4` и Blender поддерживает FFmpeg.

## Dataset Batch

Один файл:

```powershell
& "C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe" scenes/sorting_scene.blend --background --python scripts/generate_dataset.py -- --model "../models/Короб 300х200х200.stl" --output-dir output/dataset --config configs/dataset_config.json --images-per-model 1 --seed 42
```

Папка рекурсивно:

```powershell
& "C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe" scenes/sorting_scene.blend --background --python scripts/generate_dataset.py -- --models-dir ../models --output-dir output/dataset --config configs/dataset_config.json --images-per-model 5 --seed 42 --continue-on-error
```

Большой датасет для CV baseline:

```powershell
& "C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe" scenes/sorting_scene.blend --background --python scripts/generate_dataset.py -- --models-dir ../models --output-dir output/dataset_large_100x11_seed42_visible85_20260730 --config configs/dataset_large_config.json --images-per-model 100 --seed 42 --classifier-results output/classifier_results_all_stl --continue-on-error
```

`configs/dataset_large_config.json` отличается от обычного конфига увеличенным числом попыток placement, порогом видимости `0.85` и рандомизацией света.

После генерации датасета можно запустить обучаемый bbox baseline из корня репозитория:

```powershell
.\.venv\Scripts\python.exe scripts\train_cv_bbox_baseline.py "blender_dataset\output\dataset_large_100x11_seed42_visible85_20260730"
```

Он сохраняет `model.json`, `summary.json` и `detections.csv` в `output/dataset_large_100x11_seed42_visible85_20260730/cv_baseline/rgb-warm-bbox-calibrator/`. На текущем датасете test split дает `0.713 mean IoU` против `0.680` у raw `rgb-warm` на том же split.

Для перехода к YOLO/RT-DETR датасет экспортируется в YOLO detection format:

```powershell
.\.venv\Scripts\python.exe scripts\export_yolo_dataset.py "blender_dataset\output\dataset_large_100x11_seed42_visible85_20260730" --class-mode object
```

Результат находится в `output/dataset_large_100x11_seed42_visible85_20260730/yolo/object/`: `data.yaml`, `summary.json`, `export_manifest.csv`, `images/<split>` и `labels/<split>`. Изображения по умолчанию создаются hardlink-ами, поэтому экспорт почти не увеличивает размер датасета.

Проверка готовности YOLO-обучения из корня репозитория:

```powershell
.\.venv\Scripts\python.exe scripts\train_yolo_detector.py "blender_dataset\output\dataset_large_100x11_seed42_visible85_20260730\yolo\object\data.yaml" --dry-run
```

Сравнение CV baseline:

```powershell
.\.venv\Scripts\python.exe scripts\compare_cv_baselines.py "blender_dataset\output\dataset_large_100x11_seed42_visible85_20260730"
```

Проверка связки CV -> команда сортировки:

```powershell
.\.venv\Scripts\python.exe scripts\run_cv_inference.py "<image.png>" --detector calibrated-rgb-warm --object-id "бутылка" --calibrator-model "blender_dataset\output\dataset_large_100x11_seed42_visible85_20260730\cv_baseline\rgb-warm-bbox-calibrator\model.json"
```

Ожидаемый результат:

```text
output/dataset/
├── images/
├── masks/
├── depth/
├── annotations/
├── manifest.csv
├── dataset_summary.json
└── generation.log
```

Annotation содержит `bbox_xyxy`, `bbox_width`, `bbox_height`, `center_xy`, `visible_fraction`, положение, rotation, seed и classifier fields при наличии.

`manifest.csv` содержит колонки:

```text
sample_id,object_id,source_file,rgb_file,mask_file,depth_file,camera,bbox_x_min,bbox_y_min,bbox_x_max,bbox_y_max,rotation_z,class_id,target_zone,status,error
```

## STL To PNG

```powershell
& "C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe" scenes/sorting_scene.blend --background --python scripts/stl_to_png.py -- --model "../models/Короб 300х200х200.stl" --output output/box.png --config configs/dataset_config.json
```

Ожидаемый результат: один PNG по указанному пути.

## Конфигурация

Основные поля `configs/dataset_config.json`:

- `models_directory` — относительная папка моделей, сейчас `../models`.
- `output_directory` — папка вывода по умолчанию.
- `images_per_model` — число samples на модель для batch.
- `seed` — базовый seed.
- `source_units` — единицы исходной модели, сейчас `millimeters`.
- `scene_units` — единицы сцены, сейчас `meters`.
- `render_engine` — `BLENDER_EEVEE`, `BLENDER_WORKBENCH` или `CYCLES`.
- `resolution_x`, `resolution_y`, `resolution_percentage` — размер рендера.
- `cameras` — список камер.
- `scene_objects` — стабильные имена объектов сцены.
- `routing.points` — точки start, camera, sorter, B/C/D end.
- `animation` — кадры keyframe-маршрута.
- `actuators` — объекты и направление выдвижения актуаторов.
- `placement` — диапазоны random placement и visibility threshold.
- `lighting` — умеренная рандомизация света.
- `save_rgb`, `save_mask`, `save_depth`, `save_metadata` — включение артефактов.
- `continue_on_error` — продолжать batch после ошибки.
- `classifier_results` — путь к classifier summary или JSON-папке.

## Reproducibility

Batch-генератор использует локальный deterministic random на основе `seed`, `object_id` и `sample_index`. Один и тот же seed, модель и index должны давать то же размещение и rotation.

## Acceptance Tests

Запускать из папки `blender_dataset`. Launcher-скрипты можно вызывать из любой папки: они сами переходят в свой каталог.

1. Preview:

```powershell
& "C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe" scenes/sorting_scene.blend --background --python scripts/run_sorting_scene.py -- --model "../models/Короб 300х200х200.stl" --output-dir output/refactor_preview_3 --config configs/dataset_config.json --preview
```

Ожидаемо: код `0`, RGB/mask/depth существуют, metadata `status=completed`, `source_scale=0.001`, размеры около `301 x 200.5 x 200 мм`.

2. B-route:

```powershell
& "C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe" scenes/sorting_scene.blend --background --python scripts/run_sorting_scene.py -- --model "../models/Короб 300х200х200.stl" --result-json classifier_results/objects/box_b.json --output-dir output/route_b_test --config configs/dataset_config.json --animate --seed 42
```

Ожидаемо: `status=completed`, `class_id=B`, `active_actuator=null`, `final_position=[0.0,4.2,~0.96]`.

3. C-route:

```powershell
& "C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe" scenes/sorting_scene.blend --background --python scripts/run_sorting_scene.py -- --model "../models/Короб 400х400х300.stl" --result-json classifier_results/objects/box_c_invalid_dimensions.json --output-dir output/route_c_test --config configs/dataset_config.json --animate --seed 42
```

Ожидаемо: `status=completed`, `active_actuator=C`, `final_position=[-2.3,1.8,~0.96]`.

4. D-route:

```powershell
& "C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe" scenes/sorting_scene.blend --background --python scripts/run_sorting_scene.py -- --model "../models/Бутылка.stl" --result-json classifier_results/objects/bottle_d_circular.json --output-dir output/route_d_test --config configs/dataset_config.json --animate --seed 42
```

Ожидаемо: `status=completed`, `active_actuator=D`, `final_position=[2.3,1.8,~0.96]`.

5. Unknown class non-strict:

```powershell
& "C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe" scenes/sorting_scene.blend --background --python scripts/run_sorting_scene.py -- --model "../models/Короб 300х200х200.stl" --result-json classifier_results/objects/unknown_class.json --output-dir output/unknown_route_test --config configs/dataset_config.json --animate --no-save-depth --no-save-mask
```

Ожидаемо: код `0`, metadata `status=error`, `final_position=[0.0,1.1,~0.96]`, актуаторы не активированы.

6. Unknown class strict:

```powershell
& "C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe" scenes/sorting_scene.blend --background --python scripts/run_sorting_scene.py -- --model "../models/Короб 300х200х200.stl" --result-json classifier_results/objects/unknown_class.json --output-dir output/unknown_route_strict_test --config configs/dataset_config.json --animate --no-save-depth --no-save-mask --strict
```

Ожидаемо: код `2`, metadata `status=error`.

7. Frame sequence:

```powershell
& "C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe" scenes/sorting_scene.blend --background --python scripts/run_sorting_scene.py -- --model "../models/Короб 300х200х200.stl" --result-json classifier_results/objects/box_b.json --output-dir output/route_b_frames_test --config configs/dataset_config.json --animate --render --frame-end 12 --no-save-depth --no-save-mask
```

Ожидаемо: 12 PNG в `frames`, metadata `animation_frame_files` содержит 12 путей.

8. MP4:

```powershell
& "C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe" scenes/sorting_scene.blend --background --python scripts/run_sorting_scene.py -- --model "../models/Короб 300х200х200.stl" --result-json classifier_results/objects/box_b.json --output-dir output/route_b_video_test_2 --config configs/dataset_config.json --animate --render --frame-end 12 --video-format mp4 --no-save-depth --no-save-mask
```

Ожидаемо: `video/box_300_200_200.mp4` существует, `video_error=null`.

9. Dataset smoke:

```powershell
& "C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe" scenes/sorting_scene.blend --background --python scripts/generate_dataset.py -- --model "../models/Короб 300х200х200.stl" --output-dir output/dataset_smoke_test --config configs/dataset_config.json --images-per-model 1 --seed 42
```

Ожидаемо: annotation `status=ok`, bbox ненулевой, manifest содержит одну строку.

10. STL to PNG:

```powershell
& "C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe" scenes/sorting_scene.blend --background --python scripts/stl_to_png.py -- --model "../models/Короб 300х200х200.stl" --output output/stl_to_png_test/box.png --config configs/dataset_config.json
```

Ожидаемо: `output/stl_to_png_test/box.png` существует.

## Git Workflow

Generated output находится в `.gitignore`. Если нужно хранить новые большие `.blend`, `.stl` или видео, стоит обсудить Git LFS отдельно.

## Troubleshooting Blender 5.2

- `BLENDER_EEVEE_NEXT` в этой сборке не принимается; используйте `BLENDER_EEVEE`.
- Для depth используется Blender 5.2 compositor node group через `scene.compositing_node_group`.
- Для MP4 в Blender 5.2 нужно переключать `image_settings.media_type` в `VIDEO`.
- Если EXR кажется чёрным, откройте его в viewer с нормализацией depth range.
