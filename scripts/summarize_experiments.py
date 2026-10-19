#!/usr/bin/env python3
"""Summarize each TensorBoard version separately (requires only PyYAML)."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone, timedelta
import html
import json
from pathlib import Path
import statistics
import struct
import yaml

TARGETS = {'gender': ('tot_accuracy_score', .962), 'age': ('tot_accuracy_score', .672),
           'cmd': ('tot_accuracy_score', .945), 'asc': ('tot_f1_score', .493),
           'sed': ('f_measure.devtest', .633)}


def varint(data, offset):
    value = shift = 0
    while True:
        byte = data[offset]
        offset += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, offset
        shift += 7


def fields(data):
    offset = 0
    while offset < len(data):
        key, offset = varint(data, offset)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, offset = varint(data, offset)
        elif wire in (1, 5):
            size = 8 if wire == 1 else 4
            value = data[offset:offset+size]
            offset += size
        elif wire == 2:
            size, offset = varint(data, offset)
            value = data[offset:offset+size]
            offset += size
        else:
            raise ValueError(f'Unsupported protobuf wire type: {wire}')
        yield number, value


def events(path):
    """Read Event/Summary.Value.simple_value; ignore a partially written tail."""
    with path.open('rb') as stream:
        while header := stream.read(12):
            if len(header) != 12:
                return
            size = struct.unpack('<Q', header[:8])[0]
            payload = stream.read(size)
            crc = stream.read(4)
            if len(payload) != size or len(crc) != 4:
                return
            event = list(fields(payload))
            step = next((v for n, v in event if n == 2), 0) + 1
            stamp = next((struct.unpack('<d', v)[0] for n, v in event if n == 1), 0)
            for number, summary in event:
                if number != 5:
                    continue
                for number, value in fields(summary):
                    if number != 1:
                        continue
                    scalar = dict(fields(value))
                    if 1 in scalar and 2 in scalar:
                        yield step, scalar[1].decode(), struct.unpack('<f', scalar[2])[0], stamp


def architecture_cost(net):
    def cnn(channels, kernels, pools, time, freq, normalization):
        params = macs = norm_params = 0
        for ci, co, kernel, pool in zip(channels, channels[1:], kernels, pools):
            macs += time * freq * ci * co * kernel * kernel
            params += ci * co * kernel * kernel + co
            if normalization in ('batch', 'layer'):
                params += 2 * co
                norm_params += 2 * co
            time //= pool[0]
            freq //= pool[1]
        return params, macs, norm_params, time, freq
    common = net['common']
    params, macs, norm, time, freq = cnn(
        [common['n_in_channel']] + common['nb_filters'], common['kernel_size'],
        common['pooling'], 1000, 64, common.get('normalization', 'layer'))
    common_macs = macs
    for head in net['task_specific']['modules']:
        tt, ff = time, freq
        for a, b in head.get('pooling', []):
            tt //= a
            ff //= b
        p, m, n, tt, ff = cnn(head['channels'], head['kernel_size'],
                              head['avg_kernel_size'], tt, ff, head.get('normalization', 'layer'))
        params += p
        macs += m
        norm += n
        if 'rnn_hidden_size' in head:
            for hs in head['rnn_hidden_size']:
                for ins in (head.get('rnn_input_size', head['channels'][-1]), 2 * hs):
                    macs += tt * 6 * hs * (ins + hs)
                    params += 2 * (3 * hs * (ins + hs) + 6 * hs)
            dim, labels = 2 * sum(head['rnn_hidden_size']), head.get('output_dimenstion', 10)
            params += 2 * (dim * labels + labels)
            macs += 2 * tt * dim * labels
        else:
            dim, labels = head['channels'][-1], head['n_labels']
            params += dim * labels + labels
            macs += dim * labels
            if head.get('use_attn', True):
                params += dim * dim + dim
                macs += tt * dim * dim
    return dict(parameters=params, fp32_mib=params*4/2**20,
                ops_gflops=2*(macs+(len(net['task_specific']['modules'])-1)*common_macs)/1e9,
                joint_ops_gflops=2*macs/1e9, normalization_parameters=norm)


def summarize(root):
    configs = {}
    for path in sorted(root.rglob('*.yaml')):
        if 'inference_dir' in path.parts or path.name in ('hparams.yaml', 'pruning_source.yaml'):
            continue
        cfg = yaml.safe_load(path.read_text())
        if not isinstance(cfg, dict) or not isinstance(cfg.get('model'), dict) or 'net' not in cfg['model']:
            continue
        if path.parent not in configs or path.name == 'config.yaml':
            configs[path.parent] = (path, cfg)
    results = []
    for folder, (path, cfg) in sorted(configs.items()):
        model, trainer = cfg['model'], cfg['trainer']
        tasks = [next(t for t in TARGETS if t in d.get('name', d.get('_target_', '')).lower())
                 for d in model['train_dl']['dataset']['datasets']]
        tags = [f'val/ds_id_{i}.{TARGETS[t][0]}' for i, t in enumerate(tasks)]
        versions = defaultdict(list)
        for event_file in folder.glob('logs/**/events.out*'):
            versions[str(event_file.parent.relative_to(folder))].append(event_file)
        if not versions:
            versions['—'] = []
        for version, files in sorted(versions.items()):
            raw = sorted((e for f in sorted(files) for e in events(f)), key=lambda e: e[3])
            scalar, times = defaultdict(dict), defaultdict(dict)
            for step, tag, value, stamp in raw:
                scalar[step][tag] = value
                times[step][tag] = stamp
            valid = {s: [v[tag] for tag in tags] for s, v in scalar.items() if all(tag in v for tag in tags)}
            row = dict(experiment=str(folder.relative_to(root)), version=version, config=str(path),
                       tasks=tasks, max_steps=trainer['max_steps'], last_step=max(scalar, default=None),
                       gpus_config=trainer.get('gpus', trainer.get('devices')),
                       status='нет метрик', **architecture_cost(model['net']))
            if model.get('pruner'):
                p, n = row['parameters'], row['normalization_parameters']
                row['estimated_active_parameters'] = n+(p-n)*(1-model['pruner']['st_amount'])
            if valid:
                score = lambda values: min(v/TARGETS[t][1]-1 for t, v in zip(tasks, values))
                best = max(sorted(valid), key=lambda s: score(valid[s]))
                last = max(valid)
                row.update(best_step=best, accuracy_reduction_percent=100*score(valid[best]),
                           best_primary=dict(zip(tasks, valid[best])), last_primary=dict(zip(tasks, valid[last])),
                           last_validation_step=last, validation_points=len(valid),
                           selected_validation_metrics={k: v for k, v in scalar[best].items() if k.startswith('val/')},
                           last_validation_metrics={k: v for k, v in scalar[last].items() if k.startswith('val/')},
                           peak_primary={t: max(v[i] for v in valid.values()) for i, t in enumerate(tasks)},
                           primary_history={s: dict(zip(tasks, v)) for s, v in valid.items()})
                row['status'] = ('бюджет достигнут' if row['last_step'] >= row['max_steps'] else
                                 'около бюджета' if row['max_steps']-row['last_step'] <= trainer.get('log_every_n_steps', 150)
                                 else 'неполный лог')
            train = sorted((s, t['train/total_loss']) for s, t in times.items() if 'train/total_loss' in t)
            if len(train) > 1 and train[-1][1] > train[0][1]:
                steps, seconds = train[-1][0]-train[0][0], train[-1][1]-train[0][1]
                row.update(timing_first_step=train[0][0], timing_last_step=train[-1][0],
                           timing_hours=seconds/3600, steps_per_hour=steps/seconds*3600,
                           seconds_per_step=seconds/steps)
                row['last_training_metrics'] = {k: v for k, v in scalar[train[-1][0]].items() if k.startswith('train/')}
            if raw:
                row['latest_scalar_moscow'] = datetime.fromtimestamp(max(e[3] for e in raw), timezone(timedelta(hours=3))).isoformat()
            results.append(row)
    return results


HEADERS = ['Эксперимент', 'Версия', 'Статус', 'GPU¹', 'Парам., млн', 'FP32, MiB',
           'OPS, GFLOPs', 'Gender acc.', 'Age acc.', 'CMD acc.', 'ASC F1', 'SED F1',
           'Accuracy Reduction, % ↑', 'Шаг выбора', 'Последний шаг', 'Шагов/час', 'Часов²']
NOTES = '''Метрики качества в процентах одного checkpoint, выбранного как в choose_mtl_ckpt: max по шагам min по задачам (metric/STL−1). Выше Accuracy Reduction — лучше. Все версии раздельно. Прочерк означает отсутствие значения, а не ноль. В деталях каждой строки — все validation-метрики выбранного и последнего checkpoint, индивидуальные максимумы и последние training-потери.

Статус «бюджет достигнут» означает наличие scalar с step+1 ≥ max_steps. «Около бюджета» — до max_steps осталось не больше интервала логирования: завершение вероятно, но без stdout/результатов очереди не доказано. «Неполный лог» не означает, что процесс сейчас работает. Без подтверждающих файлов статус завершения training job не устанавливается. Шаги приводятся как TensorBoard step+1.

¹ GPU взяты из текущего YAML; hparams не фиксируют историческое окружение. Новые DDP-метрики рассчитаны на полных датасетах, старые single-GPU — на усечённых подмножествах. Нельзя считать их автоматически сопоставимыми.

² Время и средняя скорость между первым и последним train/total_loss, включая validation и любые паузы внутри интервала, без начальной загрузки и последнего хвоста. Не характеризует изолированную эффективность GPU.

OPS — аналитические Conv/GRU-матрицы/Linear, 1 MAC=2 FLOPs, вход 1000×64. Основная колонка — сумма отдельных вызовов задач с повторным common; joint_ops_gflops в JSON — все головы при однократном common на той же записи. Feature extraction, нормализация, pooling, активации, teacher, backward и постобработка исключены. FP32 — плотные веса student без optimizer/teacher/buffers. Pruning масками не уменьшает плотные OPS/размер; оценка активных параметров приведена отдельно.

Источники: локальная выгрузка data/experiments/final, текущие конфиги и исходный код архитектур. Числа не дополнены результатами из прежних архивов. История основных метрик, полные метрики и интервалы скорости сохранены в results.json.'''


def cells(row):
    fmt = lambda v, n=2: '—' if v is None else f'{v:.{n}f}'
    primary = row.get('best_primary', {})
    return [row['experiment'], row['version'].split('/')[-1], row['status'], str(row['gpus_config']),
            fmt(row['parameters']/1e6, 3), fmt(row['fp32_mib'], 3), fmt(row['ops_gflops'], 3)] + [
            fmt(primary[t]*100) if t in primary else '—' for t in TARGETS] + [
            fmt(row.get('accuracy_reduction_percent')), str(row.get('best_step', '—')),
            str(row.get('last_step') or '—'), fmt(row.get('steps_per_hour'), 0), fmt(row.get('timing_hours'))]


def write_report(rows, output):
    output.mkdir(parents=True, exist_ok=True)
    (output/'results.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2)+'\n')
    table = '| '+' | '.join(HEADERS)+' |\n|'+'---|'*len(HEADERS)+'\n'
    table += '\n'.join('| '+' | '.join(cells(r))+' |' for r in rows)
    (output/'results.md').write_text('# Полная таблица экспериментов\n\n'+table+'\n\n'+NOTES+'\n')
    esc = html.escape
    header = ''.join(f'<th><button data-col="{i}">{esc(h)} ↕</button></th>' for i, h in enumerate(HEADERS))
    body = []
    for row in rows:
        values = cells(row)
        detail_keys = ['selected_validation_metrics', 'last_validation_metrics', 'last_training_metrics',
                       'last_primary', 'peak_primary', 'estimated_active_parameters', 'joint_ops_gflops',
                       'validation_points', 'last_validation_step', 'latest_scalar_moscow',
                       'timing_first_step', 'timing_last_step']
        detail = {key: row[key] for key in detail_keys if key in row}
        first = esc(values[0])+'<details><summary>Все метрики</summary><pre>'+esc(json.dumps(detail, ensure_ascii=False, indent=2))+'</pre></details>'
        body.append('<tr><td>'+first+'</td>'+''.join('<td>'+esc(v)+'</td>' for v in values[1:])+'</tr>')
    page = '''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Результаты экспериментов</title><style>body{font:14px system-ui;margin:24px;color:#172838;background:#f5f7fb}input{padding:10px;width:380px;max-width:80vw}.wrap{overflow:auto;max-height:78vh;border:1px solid #ccd6e0;background:white}table{border-collapse:separate;border-spacing:0;font-variant-numeric:tabular-nums;width:100%}th{position:sticky;top:0;background:#e7eef7;z-index:1}button{border:0;background:transparent;padding:12px;font:inherit;font-weight:600;cursor:pointer}td{padding:10px;border-bottom:1px solid #e7edf4;text-align:right;white-space:nowrap}td:first-child{text-align:left;font-family:monospace}tr:nth-child(even){background:#f7f9fc}details{font-family:system-ui;font-size:12px}summary{cursor:pointer;color:#33679a}pre{white-space:pre-wrap;max-width:650px;text-align:left}section{line-height:1.7;max-width:1200px}@media print{.wrap{max-height:none;overflow:visible}th{position:static}table{font-size:8px}input{display:none}}</style><h1>Результаты · DATE</h1><p>COUNT строк, версии запусков разделены. Подробные метрики раскрываются в строке.</p><p><label>Поиск <input id="q" type="search" placeholder="cross, fair, task_4…"></label></p><div class="wrap"><table><thead><tr>HEADER</tr></thead><tbody>BODY</tbody></table></div><section>NOTES</section><script>const tb=document.querySelector('tbody'),rr=[...tb.rows];document.querySelector('#q').oninput=e=>rr.forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(e.target.value.toLowerCase()));let col=-1,asc=true;document.querySelectorAll('th button').forEach(b=>b.onclick=()=>{let i=+b.dataset.col;asc=col===i?!asc:i<3;col=i;rr.sort((a,b)=>{let x=a.cells[i].childNodes[0]?.textContent||a.cells[i].textContent,y=b.cells[i].childNodes[0]?.textContent||b.cells[i].textContent;if(x==='—'||y==='—')return x===y?0:x==='—'?1:-1;return(asc?1:-1)*(i<3?x.localeCompare(y):parseFloat(x)-parseFloat(y))});rr.forEach(r=>tb.append(r))});</script></html>'''
    page = page.replace('DATE', esc(output.name)).replace('COUNT', str(len(rows))).replace('HEADER', header).replace('BODY', ''.join(body)).replace('NOTES', ''.join('<p>'+esc(p)+'</p>' for p in NOTES.split('\n\n')))
    (output/'results.html').write_text(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/experiments/final'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = summarize(args.root)
    write_report(rows, args.output)
    for row in rows:
        print(row['experiment'], row['version'].split('/')[-1], row['status'],
              row.get('last_step'), 'best', row.get('best_step'),
              'AR', round(row.get('accuracy_reduction_percent', 0), 2),
              'metrics', {k: round(v*100, 2) for k, v in row.get('best_primary', {}).items()},
              'steps/h', round(row.get('steps_per_hour', 0)))
    print(f'{len(rows)} rows; {sum("best_step" in r for r in rows)} with validation metrics')


if __name__ == '__main__':
    main()
