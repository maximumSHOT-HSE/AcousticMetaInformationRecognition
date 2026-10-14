# Пять задач, 8 GPU, opt-in DDP

Базовый эксперимент: ../gender_age_cmd_asc_sed.c4l.1_head.cross/config.yaml.
Ничего не запускалось; GPU/runtime-проверка требуется в тренировочном окружении.

## Запуск

На одном узле с восемью выделенными GPU, из корня репозитория, тем же Python-окружением, что и старые запуски:

```bash
python -m src.train \
  --config-path "$PWD/data/experiments/final/fair/gender_age_cmd_asc_sed.c4l.1_head.cross.8gpu" \
  --config-name config
```

DDPStrategy запускает 8 процессов самостоятельно. Не оборачивайте эту команду дополнительно в torchrun/mpirun с восемью копиями: иначе число процессов может перемножиться. Конфиг рассчитан на PyTorch Lightning 1.x из присланного серверного лога (replace_sampler_ddp=false). Для Lightning 2.x требуется переименовать этот параметр в use_distributed_sampler=false и адаптировать старый entrypoint отдельно.

## Что изменено

- model.distributed_data=true: после инициализации strategy setup заменяет только opt-in DataLoader. Старые конфиги используют исходный путь; на одной GPU даже opt-in режим оставляет прежние loaders/validation.
- trainer.devices=8, accelerator=gpu, strategy=DDPStrategy; устаревший gpus удалён.
- find_unused_parameters=true: у CRNN есть параметры attention для weak prediction, которые не участвуют в текущем strong-only loss. broadcast_buffers=false: все CNN используют GroupNorm.
- train batch_sizes=[5,5,5,5,5] на процесс, accumulation=1. Глобально 40 примеров каждой задачи на optimizer step вместо 42 у baseline (21×2×1). LR не масштабируется, 100000 шагов и schedules прежние. Это близкий, но не строго одинаковый глобальный batch. Для проверки large-batch throughput отдельно можно поставить 21 на rank, но это уже batch=168 при accumulation=1.
- validation каждые 750 training batches: при accumulation=1 это каждые 750 optimizer steps, как 1500 training batches при accumulation=2 у baseline.
- precision=32, все 20 cross-пар, max_weight, архитектура и веса задач сохранены; BF16 и sampling из .fast не включены.
- workers=2 на rank (16 суммарно на каждый DataLoader), persistent_workers и pin_memory. Validation batch_sizes=[21]*5 на rank.

## Данные и метрики

На обучении каждый датасет получает отдельный DistributedSampler(seed=100, shuffle=true, drop_last=true). Шарды rank не пересекаются; set_epoch вызывается явно на старте эпохи. Сохраняется прежнее ограничение длины эпохи по самому короткому датасету. До world_size−1 примеров каждого датасета могут отбрасываться sampler; ещё часть примеров не попадает в эпоху из-за ограничения короткой задачей, как и ранее.

Смещения ConcatDataset считаются по ПОЛНЫМ длинам датасетов, а не по длинам rank-shard. Это необходимо для корректных индексов второй и последующих задач.

На validation используется отдельный sampler: каждая задача обходится полностью, число батчей одинаково на всех rank. Индексы, дополняющие shard до одинакового размера, удаляются перед scoring. Выходы сразу переносятся на CPU. gather_object собирает их только на rank 0, где считаются F1/accuracy/PSDS. Затем готовые метрики broadcast всем rank, чтобы ModelCheckpoint получал одинаковые monitor values. Ошибки scoring также передаются всем rank.

Старый validation sampler прекращает обход по кратчайшей задаче; новый DDP-режим оценивает ВСЕ примеры каждого датасета. Поэтому DDP-метрики не гарантированно сопоставимы со старыми метриками на усечённых случайных подмножествах. Для итогового сравнения оцените checkpoints обоих режимов на одном полном test/validation протоколе.

gather_object требует CPU-памяти на rank 0 под все предсказания и передаёт их через backend; для огромного validation это может стать узким местом. Проверяйте host memory и время scoring. Временные SED TSV создаются только на rank 0.

## Проверки перед долгим запуском

```bash
python -m unittest discover -s tests
```

Тесты проверяют непересечение 8 rank, глобальные смещения, смену эпох, полный охват validation и удаление дублей, а также прежний single-GPU batch sampler. Они требуют torch. Локально torch отсутствует: runtime-тесты пропускаются; проверены синтаксис, YAML и конфигурационные инварианты.

Сначала рекомендуется короткий серверный smoke с trainer.max_steps=800: он пройдёт одну validation на шаге 750. Не меняйте LR schedules при smoke. Для тренировки используйте исходные 100000 шагов. Проверяйте сообщения всех rank, идентичный global_step и наличие всех пяти validation-метрик.

DDP не обещает ускорение ×8: локальный batch небольшой, NFS и синхронизация могут ограничивать throughput. Сравнивайте processed samples/second и время достижения одинакового качества на одинаковом наборе данных; один только steps/hour недостаточен при разном global batch.
