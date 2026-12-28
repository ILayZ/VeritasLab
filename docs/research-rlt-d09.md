# D-09 (#82): репликация одного акустического метода RLT

**Результат:** направление падения на новых делах подтверждено по заранее
зафиксированному правилу, но численное воспроизведение опубликованного LogReg
не удалось. Это судебный outcome proxy, не доказательство способности
распознавать фактическую ложь или намерение.

## Зафиксированная процедура

- A-09 план ae79441f64ceafabcdc6fd2ed1c130fbf89dd808, SHA256
  e9f54de995c353b130216591f7fdabbdafee3278c8f8fda58d77b22797e4d5b9.
  [Preflight до обучения](https://github.com/ILayZ/VeritasLab/issues/82#issuecomment-8137674626).
- Alsaffar (2026), Sistemasi 15(12), 5222–5233,
  [DOI](https://doi.org/10.32520/stmsi.v15i12.7141).
  [Код и признаки автора](https://github.com/AliAlsaffarMosulUniversity/rlt-voice-confounds/tree/0527a61769fdaa56b416f59a0b1ccd8bf3041e53),
  коммит 0527a61769fdaa56b416f59a0b1ccd8bf3041e53. README явно включает
  extracted features в results: “Code: MIT. Annotations and results:
  CC BY 4.0.” (проверено 28.12.2026). Использованы только опубликованные
  metadata/features, не аудио/видео. Не распространяется на права на записи.
- 121/121 уникальный клип, file и ID, one-to-one join; 56 говорящих, 32 дела,
  61/60 proxy, 47 акустических полей; 0 пропусков, nonfinite или точных дублей.
  32 компоненты speaker ∪ trial, крупнейшая 33/121, говорящих в нескольких
  делах 0. Исходные 47 столбцов содержат dur; не удаляли его, потому что
  воспроизводим метод, а не чистый изолированный эффект голоса.
- Python 3.12.16; NumPy 2.3.5; pandas 2.2.3; scikit-learn 1.8.0;
  SciPy 1.17.0. SHA256: meta.csv 92f6c0f5954f0de1717f523207a7ad3680c82195e071fc596926e76c703e7ac8,
  features.csv 98ff7db808104339cca1b2f5d8b5821bd4a506b8d05e97a2d165b396d1ecebb5,
  experiments.py 3f70b76fe7416512669e27a28687671f9623d2d79b2668ac8882f35e2fcab3cf,
  README.md 2fbd97173f03735221e325d7c1ea52c77fab42dd27885393bed4f7b5b74d4e87,
  requirements.txt 8b3ee562a8d21d5db7507156e27b0880be1ca49395051be069d022d85ddca03e.
- Все 80 frozen jobs, 10 seed × 5 протоколов + 10 seed × 3 исходных
  протокола с нормализацией пола. StandardScaler → SelectKBest(f_classif,20)
  → LogReg(max_iter=3000); C=.01/.1/1/10 по inner accuracy, никакого
  подбора по test. Shuffled stratified outer 10/8, inner 5; speaker
  stratified grouped outer 10, trial/component outer 8, grouped inner 5.
  Тождественный guard проверил фактические fit preprocess (20 inner и
  1 refit на внешний fold). 0 missing, импутация не нужна. Порядок
  исходных строк сохранён. Gender norm по коду автора: per-group train
  mean и std+1e−9; пол — опубликованная бинарная аннотация, не идентичность.
- Контроли на тех же OOF fold/клипах: авторское фиксированное правило
  witness/victim/prosecutor witness → proxy truth, прочие → proxy lie;
  LogReg(C=1) только dur со scaler train-only; majority на train (tie→truth);
  NumPy PCG64 fair coin seed 20261228, фиксированная по клипам для всех
  protocol/seed. Gender norm использует те же контрольные прогнозы.
- Парный перцентильный bootstrap, 95%, 10000 draws, PCG64 seed 20261228:
  средняя correctness клипа по 10 seed, единица ресэмплинга связная
  компонента; одинаковые draw для методов, условные интервалы на фиксированных
  OOF, не неопределённость повторного обучения на других делах.
- Собственные OOF predictions сохранены owner-only, 113546 bytes, SHA256
  74af77edc433f954173f063e4d5ede1602e728d2e3dd16eb00566370e572d874.
  [Публичная фиксация](https://github.com/ILayZ/VeritasLab/issues/82#issuecomment-8137768204)
  ДО чтения авторского cv_results.csv. Затем прочитаны совпадающие строки
  speech, LogReg, три протокола, seed 0…9. Авторский файл SHA256
  a0ca8ff2f5ac4cdf9da4999b22f2e6ad0a41bf34132d1c9be8c6359bce9e88fd.

Runner SHA256 (exact executed source): 017d7ea8b1e06e4274bb8bfc335085bc35c48dbfdcf28bb18daeee4e8e395c3c

## Первичный результат и численное воспроизведение

| Разбиение | Наш accuracy, % | Авторский accuracy, % | Отклонение, п.п. |
|---|---:|---:|---:|
| random | 68.84 | 68.84 | 0.00 |
| speaker | 56.20 | 57.69 | 1.49 |
| trial | 49.50 | 54.88 | 5.37 |

Максимальное отклонение **5.37 п.п. > 3 п.п.**, значит численно
**не воспроизведено**, несмотря на точное совпадение random. Возможная
причина grouped-различия — неприкреплённые версии в авторском requirements
(scikit-learn ≥1.5, без точной версии); это гипотеза, не установленная
причина. Не изменяли версии, split, пороги или seed после сверки.

Первичный random 68.84% минус trial 49.50%:
**+19.34 п.п., 95% CI [+1.60, +34.12] п.п.** Нижняя граница >0 и
точечная разница ≥10 п.п.; компоненты 32, крупнейшая 33/121.
По замороженному правилу **падение подтверждено** независимо от провала
численного воспроизведения. Нижняя граница не доказывает падение ≥10 п.п.

Trial-voice минус роль: **−28.18 п.п. [−43.62, −3.56]**;
trial-voice минус trained majority: **+12.81 п.п. [−0.10, +32.73]**.
Преимущество звука над ролью не показано. Эти данные не дают
основания классифицировать реальных людей по лживости.

## Все фиксированные точности и интервалы

Accuracy %, затем компонентный 95% CI.

| Протокол | Speech LogReg | Роль | Только dur | Majority | Монета |
|---|---|---|---|---|---|
| random | 68.84 [52.86, 79.73] | 77.69 [64.00, 86.57] | 44.46 [33.85, 50.68] | 49.59 [34.69, 58.82] | 57.02 [50.00, 67.07] |
| speaker | 56.20 [46.22, 72.04] | 77.69 [64.00, 86.57] | 34.71 [26.36, 47.16] | 36.69 [26.78, 52.32] | 57.02 [50.00, 67.07] |
| trial | 49.50 [40.53, 64.93] | 77.69 [64.00, 86.57] | 35.12 [26.27, 44.77] | 36.69 [28.25, 46.36] | 57.02 [50.00, 67.07] |
| random8 | 71.24 [55.93, 81.56] | 77.69 [64.00, 86.57] | 41.98 [34.83, 46.11] | 47.11 [45.19, 50.29] | 57.02 [50.00, 67.07] |
| component | 54.30 [46.86, 64.70] | 77.69 [64.00, 86.57] | 35.21 [26.43, 44.93] | 37.60 [28.71, 48.16] | 57.02 [50.00, 67.07] |
| random_gendernorm | 60.41 [47.00, 71.05] | 77.69 [64.00, 86.57] | 44.46 [33.85, 50.68] | 49.59 [34.69, 58.82] | 57.02 [50.00, 67.07] |
| speaker_gendernorm | 46.78 [35.60, 65.00] | 77.69 [64.00, 86.57] | 34.71 [26.36, 47.16] | 36.69 [26.78, 52.32] | 57.02 [50.00, 67.07] |
| trial_gendernorm | 48.26 [39.03, 57.57] | 77.69 [64.00, 86.57] | 35.12 [26.27, 44.77] | 36.69 [28.25, 46.36] | 57.02 [50.00, 67.07] |

| Протокол без gender norm | Speech − роль, п.п. | Speech − dur | Speech − majority | Speech − монета |
|---|---|---|---|---|
| random | -8.84 [-22.85, 3.44] | 24.38 [8.28, 38.94] | 19.26 [0.99, 38.00] | 11.82 [-9.72, 26.55] |
| speaker | -21.49 [-37.02, 1.75] | 21.49 [7.11, 38.92] | 19.50 [1.76, 38.31] | -0.83 [-13.13, 16.06] |
| trial | -28.18 [-43.62, -3.56] | 14.38 [1.62, 34.74] | 12.81 [-0.10, 32.73] | -7.52 [-18.43, 8.99] |
| random8 | -6.45 [-20.29, 5.98] | 29.26 [14.21, 41.39] | 24.13 [7.27, 35.13] | 14.21 [-6.75, 28.22] |
| component | -23.39 [-35.45, -3.89] | 19.09 [6.11, 34.15] | 16.69 [1.91, 32.34] | -2.73 [-15.00, 9.52] |

## Вторичные контрасты (описательные)

| Контраст | Разница, п.п. | 95% CI |
|---|---:|---:|
| random8_minus_trial | 21.74 | [3.78, 35.86] |
| random_gendernorm_minus_speaker_gendernorm | 13.64 | [-1.58, 26.70] |
| random_gendernorm_minus_trial_gendernorm | 12.15 | [1.45, 21.51] |
| random_minus_component | 14.55 | [0.27, 24.97] |
| random_minus_speaker | 12.64 | [-3.15, 27.36] |

Random8 сохраняет падение с одинаковым числом внешних fold. Strict component
и primary trial имеют **одну и ту же** underlying partition (каждый человек
только в одном деле): разница обусловлена реализацией fold, а не дополнительной
независимостью. Проверка сохранённых OOF fold assignments: во всех 10 seed
различается partition test-fold (не просто перестановка номеров); 435–629
различающихся пар решений «тот же fold» за seed, 5312 суммарно. При relabel
групп (индексы компонент против строковых trial) shuffled SGKF меняет
реализацию. Strict 54.30% против trial 49.50% — описательный разброс
split при одинаковой независимости, не улучшение.

Альтернативная карта #50: 121/121 уникальный идентификатор соединён по stem
filename; документированная C-1 уже внесена, удалён только один буквальный
суффикс '(inferred)' согласно записке Muse. 32/32 группы, все 7260/7260
попарных решений co-membership совпадают с автором, 0 расхождений.
Это переименование той же partition, а не независимая проверка устойчивости.
Не подбирали новые разбиения: результат primary trial относится к той же
группе независимости, дополнительного fit нет.

## Максимальные пересечения групп и проверка fit

Outer / inner; gendernorm повторяет те же fold.

| Протокол | Speaker | Trial | Component | Train fit checks (все seed) |
|---|---:|---:|---:|---:|
| random | 9/11 | 11/15 | 11/15 | 2100 |
| speaker | 0/0 | 7/9 | 7/9 | 2100 |
| trial | 0/0 | 0/0 | 0/0 | 1680 |
| random8 | 10/11 | 12/14 | 12/14 | 1680 |
| component | 0/0 | 0/0 | 0/0 | 1680 |
| random_gendernorm | 9/11 | 11/15 | 11/15 | 2100 |
| speaker_gendernorm | 0/0 | 7/9 | 7/9 | 2100 |
| trial_gendernorm | 0/0 | 0/0 | 0/0 | 1680 |

Точные дубликаты ID/feature vectors отсутствуют. Speaker-only не разделяет
дела, а random не разделяет ни то ни другое; это намеренная диагностика,
не leakage-safe benchmark. Trial и component — строго нулевые пересечения
в outer и inner. Не проверяли почти-дубликаты аудио: записи не загружались,
признаки взяты из авторского репозитория.

## Воспроизведение

Только локальная машина с pinned experiments dependencies; для inputs
скачать исключительно 6 названных исходных файлов по закреплённым версиям,
runner проверяет SHA. Авторский cv_results.csv — только после сохранения и
публичной фиксации собственных прогнозов. Output вне git checkout; JSON
receipt создаётся с mode 0600, не перезаписывает существующий файл.

    python -m pip install '.[experiments]'
    python -m unittest tests.test_rlt_frozen -v
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m veritaslab.rlt_frozen preflight --inputs /PRIVATE/inputs
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m veritaslab.rlt_frozen run --inputs /PRIVATE/inputs --receipt /PRIVATE/predictions.json --workers 4
    # После фиксации SHA-256 receipt, только затем взять авторский cv_results.csv:
    python -m veritaslab.rlt_frozen compare --inputs /PRIVATE/inputs --receipt /PRIVATE/predictions.json --receipt-sha <COMMITTED_SHA> --author-csv /PRIVATE/inputs/cv_results.csv > /PRIVATE/aggregate.json

CLI aggregate помечает alternative_case_map как unavailable_pending_authoritative_mapping,
поскольку приватная карта runner не передаётся; выполненная отдельно label-free
сверка карты описана выше. Это отдельное сопоставление групп, не модельный запуск.
Построчные прогнозы, clip IDs и labels не публикуются. Никаких изменений E1,
training на дополнительных данных, моделей, медиа, agreements или merges.
