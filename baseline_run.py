"""Run isolated baselines against the selected FastMD measurements."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parent
METHODS = ('ase', 'torchsim', 'torchsim-fastmd')
TASKS = ('md', 'neb', 'phonon', 'relax')


def load_plan(reference, requested):
    plan = json.loads((reference / 'plan.json').read_text())
    tasks = requested or plan['tasks']
    if not tasks or not set(tasks) <= set(TASKS).intersection(plan['tasks']):
        raise ValueError('请选择优化组已完成的任务')
    if 'md' in tasks and plan.get('ensemble') != 'nve':
        raise ValueError('MD 对照要求优化组使用 --ensemble nve')
    selected = plan['relaxation_reference']
    if 'relax' in tasks and selected['anchors']['cell_filter'] != 'frechet':
        raise ValueError('弛豫对照要求 Frechet 晶胞过滤器')
    for key in ['model'] + (['cache'] if 'relax' in tasks else []):
        path = Path(plan[key])
        if hashlib.sha256(path.read_bytes()).hexdigest() != plan[key + '_sha256']:
            raise ValueError(f'{path} 与优化组文件不一致')
    for task in tasks:
        if not (reference / f"{task}_{selected['precision']}.json").is_file():
            raise ValueError(f'优化组缺少 {task} 结果')
    return plan, tasks


def worker(reference, plan, task, method, output):
    repo = Path(os.getenv('FASTMD_REPO_ROOT') or os.getenv('REPO_ROOT') or ROOT.parent)
    if not (repo / 'fastmd/__init__.py').is_file():
        repo = repo / 'fastmd'
    sys.path[:0] = [str(repo), str(ROOT / 'src')]
    import torch
    from backends import measure
    from policy_tasks import compare

    if (torch.cuda.get_device_name(0) != plan['gpu'] or
            torch.cuda.get_device_properties(0).total_memory != plan['gpu_bytes']):
        raise ValueError('请使用与优化组相同的 GPU 型号与显存')
    selected = plan['relaxation_reference']
    precision = selected['precision']
    target = json.loads((reference / f'{task}_{precision}.json').read_text())
    args = SimpleNamespace(**plan, atoms=selected['atoms_per_struct'], structures=selected['structures'],
                           anchors=selected['anchors'], slots=selected['slots'])
    result = measure(args, method, task)
    metrics = compare(task, result, target)
    if task == 'neb' and not (target['converged'] and result['converged']):
        metrics['total_speedup'] = metrics['run_speedup'] = None
    result.update(metrics, selected_precision=precision, selected_total_s=target['total_s'],
                  selected_run_s=target['run_s'], selected_converged=target.get('converged'))
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path, help='tasks_run.py 的输出目录')
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--tasks', nargs='+', choices=TASKS)
    parser.add_argument('--execute', action='store_true', help='默认只检查计划，不运行 GPU')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    plan, tasks = load_plan(args.reference, args.tasks)
    if len(set(tasks)) != len(tasks) or len(set(args.methods)) != len(args.methods):
        parser.error('任务和方法不能重复')
    if args.worker and args.execute:
        worker(args.reference, plan, tasks[0], args.methods[0], args.worker)
        return
    print(f"[对照] {plan['gpu']} | {', '.join(tasks)} × {', '.join(args.methods)}", flush=True)
    if not args.execute:
        return
    out = args.out or ROOT / 'results/runs' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    print(f'[输出] {out}', flush=True)
    (out / 'plan.json').write_text(json.dumps(dict(reference=str(args.reference.resolve()),
                                                  optimized=plan, tasks=tasks, methods=args.methods), indent=2))
    fields = ['task', 'method', 'status', 'systems', 'batch_limit', 'selected_precision', 'construct_s', 'run_s',
              'total_s', 'selected_run_s', 'selected_total_s', 'run_speedup', 'total_speedup', 'peak_gib',
              'converged', 'selected_converged', 'initial_force_rmse_mev_per_angstrom',
              'final_positions_angstrom_max_abs_delta', 'energies_ev_max_abs_delta', 'profile_ev_max_abs_delta',
              'gamma_thz_max_abs_delta']
    failed = []
    with (out / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        for task in tasks:
            for method in args.methods:
                name = f'{task}_{method}'
                print(f'[运行] {name}', flush=True)
                path = out / f'{name}.json'
                command = [sys.executable, '-u', __file__, str(args.reference), '--tasks', task,
                           '--methods', method, '--worker', str(path), '--execute']
                with (out / f'{name}.log').open('w') as log:
                    process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                if process.returncode:
                    failed.append(name)
                    writer.writerow(dict(task=task, method=method, status='failed'))
                    print(f'[失败] 详见 {out / (name + ".log")}', flush=True)
                else:
                    result = json.loads(path.read_text())
                    writer.writerow(dict(result, status='ok'))
                    print(f"[完成] 基线 {result['total_s']:.3f}s，优化组端到端加速 {result['total_speedup']}", flush=True)
                stream.flush()
    if failed:
        raise SystemExit('失败项：' + ', '.join(failed))


if __name__ == '__main__':
    main()
