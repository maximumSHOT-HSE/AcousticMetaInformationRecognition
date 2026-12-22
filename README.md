# AcousticMetaInformationRecognition

Текст диссертации, реализация методов и эксперименты по совместному распознаванию аудиометаинформации компактными нейронными сетями.

**Тема:** «Методы построения и обучения компактных многозадачных нейросетевых моделей распознавания аудиометаинформации при ограниченных вычислительных ресурсах».

**Автор:** Сурков Максим Константинович. Университет ИТМО, специальность 1.2.1 «Искусственный интеллект и машинное обучение».

- [Исходники диссертации](dissertation/dissertation.tex) · [Реферат](dissertation/synopsis.tex) · [Сборка PDF](#сборка-pdf)
- [Реализация методов](#реализация) · [Конфиги экспериментов](#эксперименты) · [Анализ результатов](#анализ-результатов)
- [Статьи с полными текстами PDF](#публикации)

## О чём работа

Для локальной аудиоаналитики, например в умной колонке, требуется одновременно распознавать несколько типов информации о записи. Развёртывание отдельной нейросетевой модели для каждой функции увеличивает требования к памяти и вычислениям. В работе исследуется, как совместить эти функции в компактных моделях, уменьшив число параметров и операций при сохранении точности либо повысив точность при сопоставимом числе параметров.

Рассматриваются пять задач:

| Сокращение | Что распознаётся |
| --- | --- |
| **SED** — Sound Event Detection | Звуковые события и их временные границы |
| **ASC** — Acoustic Scene Classification | Акустическая сцена, то есть общий контекст записи |
| **GC** — Gender Classification | Пол диктора |
| **AC** — Age Classification | Возрастная группа диктора |
| **SCR** — Speech Command Recognition | Речевая команда из заданного набора |

Предложены и исследованы три метода:

1. **Многоголовый GRU-декодер.** Один крупный рекуррентный блок заменяется несколькими параллельными блоками меньшей размерности, выходы которых объединяются. Метод исследуется на SED. В одном из сравнений при неизменном кодировщике число параметров сети уменьшается с 5 до 3,2 млн, а событийная мера F₁ повышается с 61,07 до 62,53%.
2. **MTL-LTH.** Ограниченным перебором выбирается глубина общего кодировщика, затем выполняются разреживание весов и дообучение в выбранной структуре общих и специализированных ветвей. Метод исследуется на GC, AC и SCR; итоговая модель содержит 30 тыс. активных параметров при максимальном относительном снижении точности около 1,3% по сравнению с отдельными моделями.
3. **Cross Mean Teacher.** Записи с разметкой одной задачи используются также для обучения другим задачам: недостающие обучающие цели формирует учитель, параметры которого экспоненциально усредняются по состояниям ученика. При поочерёдном обучении ASC и SED добавление метода повышает точность ASC с 40,92 до 42,30%, а F₁ SED — с 39,05 до 39,96% без увеличения числа параметров итоговой сети.

Дополнительно исследуются расширение состава задач до пяти и совместное применение методов. Выигрыш от их сочетания зависит от постановки; результаты отдельных методов и комбинаций рассматриваются раздельно в соответствующих главах.

## Текст диссертации

| Материал | Где находится |
| --- | --- |
| Главный LaTeX-файл и порядок включения глав | [dissertation.tex](dissertation/dissertation.tex) |
| Название, автор и сведения о работе | [common/data.tex](dissertation/common/data.tex) |
| Общая характеристика, цель, задачи и положения | [common/characteristic.tex](dissertation/common/characteristic.tex) |
| Глава 1: обзор и постановка задачи | [part1.tex](dissertation/Dissertation/part1.tex) |
| Глава 2: многоголовый GRU | [part2.tex](dissertation/Dissertation/part2.tex) |
| Глава 3: MTL-LTH и иерархическое многозадачное обучение | [part5.tex](dissertation/Dissertation/part5.tex) |
| Глава 4: Cross Mean Teacher и сочетания методов | [part3.tex](dissertation/Dissertation/part3.tex) |
| Формулы методов и экспериментальные таблицы, подключаемые из глав | [Dissertation/research/](dissertation/Dissertation/research/) |
| Заключение | [common/concl.tex](dissertation/common/concl.tex) |
| Отдельный реферат | [synopsis.tex](dissertation/synopsis.tex), [Synopsis/](dissertation/Synopsis/) |
| Библиография и список публикаций автора | [biblio/](dissertation/biblio/), [author_publications.tex](dissertation/common/author_publications.tex) |
| Полные тексты статей для приложения | [papers/](dissertation/papers/), [appendix.tex](dissertation/Dissertation/appendix.tex) |
| Презентация: исходники и сборка | [presentation/README.md](dissertation/presentation/README.md) |

Имена файлов глав исторические: порядок глав 1–4 задаётся в `dissertation.tex` как `part1`, `part2`, `part5`, `part3`.

### Сборка PDF

Из корня репозитория:

```bash
# Проверить наличие XeLaTeX, Biber, пакетов и шрифтов.
python3 dissertation/build.py --check

# Собрать диссертацию.
python3 dissertation/build.py

# Собрать отдельный реферат.
python3 dissertation/build.py synopsis

# Пересобирать диссертацию при изменении исходников; остановка — Ctrl+C.
python3 dissertation/build.py --watch
```

Результаты локальной сборки:

- [Диссертация — PDF](dissertation/build/dissertation/dissertation.pdf)
- [Реферат — PDF](dissertation/build/synopsis/synopsis.pdf)

Каталог `dissertation/build/` исключён из Git. Эти две ссылки работают в локальном checkout после сборки; PDF диссертации и реферата не входят в содержимое репозитория на GitHub. PDF статей из раздела «Публикации» хранятся в Git и доступны сразу.

Для сборки текста нужны Python 3, XeLaTeX, Biber, TeX-пакеты и шрифты Times New Roman, Arial и Courier New. Тренировочное окружение Python для этого не требуется. Установка зависимостей и настройка редактора описаны в [LOCAL_BUILD.md](dissertation/LOCAL_BUILD.md).

## Реализация

Обучение организовано на PyTorch и PyTorch Lightning; модели, данные и параметры запуска задаются YAML-конфигами Hydra/OmegaConf.

| Компонент | Код |
| --- | --- |
| SED-модель с параллельными GRU; размеры голов задаются списком `rnn_hidden_size` | [models/crnn.py](src/models/crnn.py) |
| Общий кодировщик и специализированные ветви многозадачной сети | [models/mtl/mtl_model.py](src/models/mtl/mtl_model.py) |
| Свёрточные кодировщики и модели распознавания классов | [models/cnn.py](src/models/cnn.py) |
| Многозадачное обучение, обновление учителя и Cross Mean Teacher | [trainers/mtl.py](src/trainers/mtl.py), [cross_pairs.py](src/trainers/cross_pairs.py) |
| Разреживание, маски задач и сравниваемые способы разреживания | [pruning/](src/pruning/) |
| Датасеты, признаки и распределённая загрузка данных | [data/](src/data/) |
| Запуск обучения | [train.py](src/train.py) |
| Инференс и оценка | [inference.py](src/inference.py), [evaluate_on_test.py](src/evaluate_on_test.py) |

## Эксперименты

Основная папка экспериментов — [data/experiments/final/](data/experiments/final/). В ней находятся конфигурации отдельных моделей, многозадачных сетей, Cross Mean Teacher и сопоставимых серий. Ранние и дополнительные конфиги находятся в [src/configs/train_configs/](src/configs/train_configs/); конфиги данных — в [src/configs/data_configs/](src/configs/data_configs/).

| Серия | Конфиги |
| --- | --- |
| SED с одной GRU и с восемью головами | [2M, одна голова](data/experiments/final/task_4.2M.1_head/sed.yaml), [3.5M, одна голова](data/experiments/final/task_4.3.5M.1_head/sed.yaml), [3.5M, восемь голов](data/experiments/final/task_4.3.5M.8_head/sed.yaml) |
| MTL-LTH: выбор общей глубины и разреживание для GC, AC и SCR | [Семейство конфигов](src/configs/train_configs/mtl/30k/), [финальная серия](data/experiments/final/method_3/find_n_common_layers/) |
| Совместное обучение ASC и SED | [Обычное MTL](data/experiments/final/sed_asc/config.yaml), [Cross Mean Teacher](data/experiments/final/cross/sed_asc/config.yaml) |
| Пять задач | [Обычное MTL](data/experiments/final/gender_age_cmd_asc_sed/config.yaml), [Cross Mean Teacher](data/experiments/final/cross/gender_age_cmd_asc_sed/config.yaml) |
| Сопоставимые серии: число голов, глубина, Cross Mean Teacher и разреживание | [fair/](data/experiments/final/fair/), [описание сравнений](data/experiments/final/fair/README.md) |
| Cross Mean Teacher на четырёх задачах: GC + AC + SCR + ASC либо SED | [Список запусков](scripts/experiments_cross_4tasks.txt) |

Число в имени SED-серии, например `3.5M`, относится к исходной одноголовой модели: после замены декодера на восемь голов итоговое число параметров меняется. Обозначение `c4l` соответствует четырём общим слоям, `cross` — включённому Cross Mean Teacher, `prune_53` — разреживанию 53% весов.

### Запуск обучения

Перед запуском настройте окружение и пути к данным, предсказаниям учителей, результатам и сохранённым весам в YAML. Конфиги содержат абсолютные пути исходного серверного окружения. Проверьте также число GPU в `trainer.devices`; многие финальные конфиги рассчитаны на восемь GPU.

[requirements.txt](requirements.txt) содержит снимок исследовательского окружения, включая зависимости по локальным путям. Для переноса на другую машину их потребуется адаптировать; точка входа обучения также использует NVIDIA NeMo (`nemo.core.config`).

Пример запуска одной пятизадачной модели из корня репозитория в подготовленном окружении:

```bash
PYTHONPATH=. python src/train.py \
  -cp "$(pwd)/data/experiments/final/fair/gender_age_cmd_asc_sed.c4l.1_head" \
  -cn config
```

Для последовательного запуска экспериментов используется [scripts/run_experiments.py](scripts/run_experiments.py). Сначала можно проверить список без запуска обучения:

```bash
python scripts/run_experiments.py scripts/experiments_8gpu.txt --dry-run
python -u scripts/run_experiments.py scripts/experiments_8gpu.txt
```

Очередь запускает эксперименты по одному; DDP-процессы создаёт сам тренировочный запуск. Дополнительный `torchrun` не нужен. Для разреживания сначала должен завершиться соответствующий исходный запуск и появиться файл с его весами. Формат списков, логи и управление очередью описаны в [scripts/README.md](scripts/README.md).

## Анализ результатов

- [Сводная таблица на 19.10.2026 — Markdown](reports/2026-10-19/results.md), [HTML](reports/2026-10-19/results.html), [JSON](reports/2026-10-19/results.json).
- [Скрипт формирования отчётов](scripts/summarize_experiments.py): метрики задач, число параметров, размер весов, оценки операций, шаги и скорость обучения.
- [Выбор состояния многозадачной модели](src/data/choose_mtl_ckpt.py) и [критерии сравнения в диссертации](dissertation/Dissertation/research/protocol.tex).

Для формирования нового отчёта по локальным логам:

```bash
python scripts/summarize_experiments.py \
  --root data/experiments/final \
  --output reports/local
```

**Accuracy Reduction (AR)** отражает худшее относительное изменение метрики среди задач по сравнению с соответствующими однозадачными моделями. Большее значение лучше; рост одной метрики не компенсирует ухудшение другой. Вместе с AR рассматриваются отдельные метрики всех задач, число активных параметров и MACs.

Сохранённые отчёты являются снимками экспериментальных логов на указанную дату. Результаты исходных опубликованных исследований и дополнительных запусков относятся к своим условиям оценки; итоговый анализ и правила подсчёта ресурсов приведены в тексте соответствующих глав.

## Публикации

Основное содержание диссертации изложено в четырёх работах. Ниже — полные тексты PDF, используемые в приложении:

1. Surkov M. K. **Memory-Efficient Sound Event Detection using Multi-Head Gated Recurrent Unit.** FRUCT, 2025, с. 311–316. [PDF](dissertation/papers/paper01.frcut37.optimize_gru.pdf).
2. Сурков М. К. **Иерархическое многозадачное обучение компактных моделей на основе анализа синергии задач.** Научно-технический вестник информационных технологий, механики и оптики, 2026, т. 26, № 2, с. 306–314. [PDF](dissertation/papers/paper05.vestnik_itmo.hierarchical_synergy.pdf).
3. Сурков М. К. **Совместное распознавание акустических сцен и аудиособытий с помощью многозадачного обучения компактных моделей.** Научно-технический вестник информационных технологий, механики и оптики, 2024, т. 24, № 5, с. 758–769. [PDF](dissertation/papers/paper02.vestnik_itmo.freeze_cross_mtl.pdf).
4. Surkov M. K. **One Model–Three Tasks: Discovering a Shared Winning Ticket for Low-Complexity Audio Intelligence.** ICASSP, 2026, с. 15342–15346. [PDF](dissertation/papers/paper04.icassp2026.lth.pdf).
