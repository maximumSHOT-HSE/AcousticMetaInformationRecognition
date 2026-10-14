# Вспомогательный эксперимент: ускорение пятизадачного cross

Ничего не запускалось. Базовый конфиг: ../gender_age_cmd_asc_sed.c4l.1_head.cross/config.yaml.

## Что изменено

- precision: bf16 — mixed precision для A100; строка bf16 рассчитана на Lightning 1.x из серверного лога. В Lightning 2.x используйте bf16-mixed и обновите остальные устаревшие аргументы Trainer отдельно.
- cross_mean_teacher.targets_per_source: 1 — из четырёх чужих целей каждого домена случайно выбирается одна. Всего 5 cross-пар вместо 20. Потеря каждой выбранной пары умножается на 4. При фиксированных текущих student/teacher ожидаемая сумма loss и её градиент совпадают с полной суммой; дисперсия и траектория обучения меняются. Python RNG инициализируется существующим seed_everything.
- pin_memory, persistent_workers, prefetch_factor=2 в обоих DataLoader. Число workers оставлено 8. Prefetch_factor=2 совпадает с обычным default, повышение параллелизма не предполагается.
- sync_batchnorm=false: все головы и common используют GroupNorm, GPU один.
- SpeedMonitor: каждые 150 optimizer steps пишет speed/optimizer_steps_per_second и speed/seconds_per_optimizer_step; окно включает загрузку данных, предыдущую validation и прочие паузы. В конце окна выполняется CUDA synchronize. Это throughput всей работы, а не чистое kernel time. Первое окно прогревочное.

Архитектура, веса supervised-задач, max_weight=0.5, optimizer, LR/weight schedules, batch_sizes=[21]*5, accumulation=2, seed=100, 100000 optimizer steps и val_check_interval=1500 не изменены. Общие признаки уже переиспользуются существующим кодом. Матрицы student/teacher сохраняются FP32, BF16 применяется autocast. Другие эксперименты сохраняют полный набор cross-пар.

## Откуда ожидается ускорение

На training batch без учёта encoder: baseline выполняет 25 student-head и 20 teacher-head forwards, fast — 10 и 5 соответственно. Это в четыре раза меньше cross-пар, но не гарантия четырёхкратного wall-clock ускорения. Загрузка данных, encoder, supervised forward/backward и validation остаются. Подбатчи разных доменов имеют разную длительность, поэтому число вызовов не равно FLOPs. BF16 отдельно снижает нагрузку и расход памяти; фактическое ускорение нужно измерить.

## Как сравнивать

Сначала выполнить короткую проверку forward/backward/validation в серверном окружении: локально torch отсутствует, совместимость BF16 с установленными CUDA/cuDNN/GRU не проверена.

Сравнивать с baseline на том же GPU без изменения соседней нагрузки, с одинаковыми batch size, accumulation и validation frequency. Для baseline можно подключить тот же SpeedMonitor. Сопоставлять steps/hour после прогрева, пиковую GPU-память, метрики при одинаковых optimizer steps и при одинаковом времени. Сохранение математического ожидания cross-loss не гарантирует равного финального качества.

Не снижайте число шагов scheduler при короткой диагностике скорости: меняйте только Trainer.max_steps. Полную validation стоит проверить хотя бы один раз. Текущие пятизадачные cross fair-логи содержат только заголовок; baseline throughput из них оценить невозможно.

## Дополнительные направления, пока не включённые

1. Группировать примеры по длине отдельно внутри домена. Сейчас random sampling + padding до максимума подбатча: выигрыш зависит от отношения max_length / mean_length; нужны длительности и маскирование. GroupNorm и attention зависят от padding, поэтому качество может измениться.
2. Перенести features/pseudo-labels с NFS на локальный SSD либо объединить мелкие torch.load в shards/memmap. Необходимы реальные замеры ожидания DataLoader; текущие логи не разделяют I/O и GPU.
3. Укрупнить передачу CPU→GPU: текущий collator возвращает списки отдельных tensor-view, затем prepare_input_data делает stack. Lightning может переносить каждый элемент отдельно. Переработка batch в tensors по доменам позволит уменьшить число H2D-копирований, но требует согласования dataset/collator/trainer.
4. Проверить TF32 для FP32 baseline и torch.compile отдельно после профилирования; выгода для маленьких CNN/GRU и переменных длин не гарантирована.
5. Валидация уже каждые 1500 training batches (750 optimizer steps). Прежние 20–43% относились к интервалу 150 и не характеризуют текущие запуски. Частоту здесь не меняем.
6. Сократить checkpoint I/O: save_top_k=-1 сохраняет все checkpoints по текущему расписанию, включая optimizer и teacher. При большом накоплении это нагружает NFS. Менять политику следует отдельно, чтобы сохранить возможность выбора checkpoint по min_rel.

Обновлённые five-task baseline fair-логи: примерно 5550 шагов за 24.3 ч (~228 шагов/ч), SED+ASC ~32000 за 25 ч (~1280 шагов/ч). Это наблюдение о разных задачах, длительностях и возможной нагрузке GPU, а не измерение чистой цены cross. В baseline пяти задач cross отсутствует, поэтому sampling ускорит именно cross-вариант, но не объясняет всю медленность обычного MTL.
