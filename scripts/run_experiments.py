#!/usr/bin/env python3
"""Run experiment paths sequentially; each training command owns a process group."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time


def read_configs(list_path, repo):
    configs = []
    for line_no, line in enumerate(list_path.read_text().splitlines(), 1):
        entry = line.strip()
        if not entry or entry.startswith('#'):
            continue
        if entry[:1] in ('"', "'") and entry[-1:] == entry[:1]:
            entry = entry[1:-1]
        path = Path(os.path.expandvars(entry)).expanduser()
        if not path.is_absolute():
            path = repo / path
        path = path.resolve()
        if path.is_dir():
            default = path / 'config.yaml'
            if default.is_file():
                path = default
            else:
                candidates = [p for p in path.glob('*.yaml')
                              if p.name not in ('pruning_source.yaml', 'hparams.yaml')]
                if len(candidates) != 1:
                    raise ValueError(f'Line {line_no}: specify an exact YAML file: {path}')
                path = candidates[0]
        if not path.is_file() or path.suffix not in ('.yaml', '.yml'):
            raise ValueError(f'Line {line_no}: YAML does not exist: {path}')
        if path in configs:
            raise ValueError(f'Line {line_no}: duplicate experiment: {path}')
        configs.append(path)
    if not configs:
        raise ValueError('Experiment list is empty')
    return configs


def group_alive(pgid):
    # Ignore zombie children: they no longer execute or hold a CUDA context.
    if Path('/proc').is_dir():
        for path in Path('/proc').glob('[0-9]*/stat'):
            try:
                fields = path.read_text().rsplit(')', 1)[1].split()
                if int(fields[2]) == pgid and fields[0] != 'Z':
                    return True
            except (OSError, ValueError, IndexError):
                continue
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def stop_group(process, grace=15):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + grace
    while group_alive(process.pid) and time.monotonic() < deadline:
        process.poll()
        time.sleep(.1)
    if group_alive(process.pid):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()
    deadline = time.monotonic() + 5
    while group_alive(process.pid) and time.monotonic() < deadline:
        time.sleep(.1)
    if group_alive(process.pid):
        raise RuntimeError('Training processes remain alive; refusing to start another experiment')


def run_one(command, repo, logfile):
    with logfile.open('w') as output:
        process = subprocess.Popen(command, cwd=repo, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait()
            if group_alive(process.pid):
                # A failed DDP leader may leave ranks running. Clean them before continuing.
                stop_group(process)
                return code or 1
            return code
        except BaseException:
            stop_group(process)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('list', type=Path, help='One experiment directory or YAML per line')
    parser.add_argument('--python', default=sys.executable, help='Training Python (default: current interpreter)')
    parser.add_argument('--repo-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--log-dir', type=Path, help='Queue logs; default: queue_logs/<timestamp>')
    parser.add_argument('--continue-on-error', action='store_true', help='Default: stop on first failure')
    parser.add_argument('--dry-run', action='store_true', help='Validate paths and print commands only')
    args = parser.parse_args(argv)
    repo = args.repo_root.resolve()
    try:
        configs = read_configs(args.list.resolve(), repo)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    commands = [[args.python, '-u', 'src/train.py', '-cp', str(p.parent), '-cn', p.stem]
                for p in configs]
    if args.dry_run:
        for command in commands:
            print(shlex.join(command))
        return 0
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        with (repo / '.experiment_queue.lock').open('a+') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print('Another queue already holds the repository lock.', file=sys.stderr)
                return 1
            logdir = (args.log_dir or repo / 'queue_logs' /
                      datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
            logdir.mkdir(parents=True, exist_ok=True)
            failures = 0
            for index, (config, command) in enumerate(zip(configs, commands), 1):
                logfile = logdir / f'{index:03d}_{config.parent.name}.log'
                print(f'[{index}/{len(configs)}] {config}\nLog: {logfile}', flush=True)
                started = time.monotonic()
                try:
                    code = run_one(command, repo, logfile)
                except OSError as error:
                    print(str(error), file=sys.stderr)
                    code = 127
                except KeyboardInterrupt:
                    print('Queue interrupted; training process group stopped.', file=sys.stderr)
                    return 130
                record = dict(config=str(config), command=command, returncode=code,
                              seconds=round(time.monotonic()-started, 2), log=str(logfile))
                with (logdir / 'results.jsonl').open('a') as result:
                    result.write(json.dumps(record, ensure_ascii=False)+'\n')
                print(f'Finished: exit={code}, {record["seconds"]} seconds', flush=True)
                if code:
                    failures += 1
                    if not args.continue_on_error:
                        return 1
            return 1 if failures else 0
    except KeyboardInterrupt:
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == '__main__':
    sys.exit(main())
