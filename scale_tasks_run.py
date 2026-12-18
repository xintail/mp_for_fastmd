"""Isolated NEB path-copy and multi-material phonon benchmarks."""

import argparse
from contextlib import ExitStack
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
METHODS = ('ase', 'torchsim', 'torchsim-fastmd', 'fp32', 'fp16')
sys.path.insert(0, str(ROOT / 'src'))


def methods_for(plan):
    methods = METHODS + (('generic',) if plan.get('generic') else ())
    if plan.get('replay'):
        methods += ('replay', 'generic-replay') if plan.get('generic') else ('replay',)
    return methods


def select_materials(data, count):
    import numpy as np
    import phonon_batch as phonon

    phonon.DATA = data
    selected = []
    for folder in sorted(data.glob('mp-*'), key=lambda path: (path.name != 'mp-1000', path.name)):
        files = sorted(folder.glob('disp_*.extxyz'))
        if len(files) != 2:
            continue
        with files[0].open() as source:
            if int(source.readline()) != 64:
                continue
        try:
            reference, displacements = phonon.load_displacements(folder.name)
            _, ranks, *_ = phonon.reconstruct_full_force_constants(
                reference, displacements, np.zeros((2, 64, 3)))
        except (ValueError, RuntimeError) as error:
            print('跳过', folder.name, error)
            continue
        if np.all(ranks == 3):
            selected.append(folder.name)
            if len(selected) == count:
                return selected
    raise SystemExit(f'可用材料 {len(selected)} 种，要求 {count} 种；检查 --data 或缩小 --sizes')


def run_once(tasks, engine, groups, task):
    import numpy as np

    inputs = [[atoms.copy() for atoms in structures] for structures, _ in groups]
    systems = [atoms for structures in inputs for atoms in structures]
    start = tasks.timestamp()
    energies, forces = engine.evaluate(systems)
    evaluated = tasks.timestamp()
    offset = 0
    observables, steps, converged = [], [], []
    for structures, (_, context) in zip(inputs, groups):
        section = slice(offset, offset + len(structures))
        offset += len(structures)
        if task == 'neb':
            profile, _, updates, success = tasks.neb_multi.solve_path(
                engine, structures, energies[section], forces[section])
            observables.append((profile - profile[0]) * 1000)
            steps.append(int(updates))
            converged.append(bool(success))
        else:
            reference, displacements = context
            constants, ranks, *_ = tasks.phonon_batch.reconstruct_full_force_constants(
                reference, displacements, forces[section])
            if not np.all(ranks == 3):
                raise ValueError('Incomplete force constants')
            _, values = tasks.phonon_batch.supercell_gamma_frequencies(constants, reference)
            observables.append(np.sign(values) * np.sqrt(np.abs(values)) * tasks.phonon_batch.THZ)
    end = tasks.timestamp()
    return dict(initial_eval_s=evaluated-start, remainder_s=end-evaluated, run_s=end-start,
                steps=steps, converged=converged, observables=np.asarray(observables).tolist(),
                forces=np.concatenate(forces).tolist())


def worker(args):
    import numpy as np
    import torch
    import policy_tasks as tasks
    import backends

    task, size, method, output = args.worker
    tasks.neb_multi.DATA = tasks.phonon_batch.DATA = args.data
    materials = json.loads((args.out / 'materials.json').read_text())
    groups = []
    for index in range(int(size)):
        args.material = materials[index] if task == 'phonon' else 'mp-1000'
        groups.append(tasks.batch_inputs(args, task))
    systems = [atoms for structures, _ in groups for atoms in structures]
    import_start = time.perf_counter()
    import mace.modules.models
    if method in METHODS[:3]:
        backends.prepare_backend(method)
    prepare_s = time.perf_counter() - import_start
    reference = None
    if args.steady and method != 'ase':
        reference = json.loads((args.out / f'{task}_{size}_ase_r1.json').read_text())
    torch.cuda.reset_peak_memory_stats()
    details = {}
    with ExitStack() as stack:
        start = tasks.timestamp()
        if method == 'ase':
            engine = backends.SerialASE(args.model, False)
        elif method.startswith('torchsim'):
            engine = backends.TorchSim(args.model, False, method == 'torchsim-fastmd', args.slots)
        else:
            precision = 'fp16' if method == 'fp16' else 'off'
            profile = 'generic' if method.startswith('generic') else 'topology'
            config = tasks.resolve_config(tasks.InferenceConfig(
                linear_precision=precision, optimization_profile=profile))
            stack.enter_context(config.scope())
            adapter = tasks.load_adapter('mace', model_path=str(args.model), device='cuda',
                                         optimization_profile=profile)
            loaded = tasks.timestamp()
            details = dict(load_s=loaded-start, kernel_reason=getattr(adapter, 'kernel_reason', ''),
                           load_timings=getattr(adapter, 'load_timings', {}))
            guard = stack.enter_context(tasks.install_linear_precision_for_batch(
                adapter, config, union_rows=64 * min(args.slots, len(systems))))
            tasks.check_plan(guard.manifest(), precision)
            engine = tasks.BatchEvaluator(adapter, 'cuda', slots=args.slots, replay=method.endswith('replay'))
            details['union_stats'] = engine.stats
        ready = tasks.timestamp()
        cold = run_once(tasks, engine, groups, task)
        reference = reference or cold
        samples = []
        for index in range(args.warmup + args.steady):
            sample = run_once(tasks, engine, groups, task)
            sample['phase'] = 'warmup' if index < args.warmup else 'steady'
            sample['max_error'] = float(np.abs(np.subtract(
                sample.pop('observables'), reference['observables'])).max())
            sample['force_rmse_mev_A'] = float(np.mean(np.subtract(
                sample.pop('forces'), reference['forces'])**2)**0.5)*1000
            samples.append(sample)
        peak_gib = torch.cuda.max_memory_allocated()/2**30
        if method.endswith('replay'):
            details['union_stats'] = engine.stats.copy()
            probe = [atoms.copy() for atoms in systems[:args.slots]]
            probe[0].positions[0, 0] += 0.02
            replay_energy, replay_force = engine.evaluate(probe)
            eager = tasks.BatchEvaluator(adapter, 'cuda', slots=args.slots)
            eager_energy, eager_force = eager.evaluate(probe)
            np.testing.assert_allclose(replay_energy, eager_energy, atol=2e-4, rtol=1e-6)
            np.testing.assert_allclose(replay_force, eager_force, atol=1e-4, rtol=1e-4)
    record = dict(task=task, size=int(size), method=method, gpu=torch.cuda.get_device_name(),
                  structures=len(systems), slots=1 if method == 'ase' else args.slots,
                  construct_s=ready-start, total_s=ready-start+cold['run_s'],
                  peak_gib=peak_gib, prepare_s=prepare_s, samples=samples, **details, **cold)
    Path(output).write_text(json.dumps(record, allow_nan=False))


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def phase_samples(run, phase):
    if phase == 'cold':
        return [run]
    if phase == 'cumulative':
        return [run, *run['samples']]
    return [sample for sample in run['samples'] if sample['phase'] == 'steady']


def diagnostics(grouped, rows, plan):
    results = []
    methods = methods_for(plan)
    for task, size in sorted({(row['task'], row['size']) for row in rows}):
        group = [row for row in rows if row['task'] == task and row['size'] == size]
        group = [row for row in group if row['repeats'] == plan['repeat']]
        missing = set(methods) - {row['method'] for row in group}
        if missing.intersection(METHODS):
            continue
        tolerance = plan.get('neb_tol_mev' if task == 'neb' else 'phonon_tol_thz')
        for phase in ('cold', 'steady', 'cumulative'):
            if phase != 'cold' and not plan.get('steady'):
                continue
            entries = []
            for row in group:
                runs = grouped[task, size, row['method']]
                repeats = [phase_samples(run, phase) for run in runs]
                samples = [item for repeat in repeats for item in repeat]
                elapsed = []
                for run, repeat in zip(runs, repeats):
                    timings = [(item['initial_eval_s'], item['run_s']-item['initial_eval_s'], item['run_s'])
                               for item in repeat]
                    aggregate = sum if phase == 'cumulative' else statistics.median
                    evaluation, remainder, runtime = map(aggregate, zip(*timings))
                    build = 0 if phase == 'steady' else run['construct_s']
                    elapsed.append((build, evaluation, remainder, build + runtime))
                build, evaluation, remainder, total = map(statistics.median, zip(*elapsed))
                load_details = {}
                for key in ('torch_load_s', 'select_kernel_s'):
                    values = [run.get('load_timings', {}).get(key) for run in runs]
                    load_details[key] = statistics.median(values) if phase != 'steady' and None not in values else ''
                if phase != 'steady' and all('load_s' in run for run in runs):
                    load_details['setup_s'] = statistics.median(run['construct_s']-run['load_s'] for run in runs)
                else:
                    load_details['setup_s'] = ''
                valid = all(all(item['converged']) for item in samples)
                errors = [item['max_error'] for item in samples if 'max_error' in item]
                if phase != 'steady':
                    errors.append(row['max_error'])
                entries.append(dict(gpu=row['gpu'], task=task, size=size, phase=phase, method=row['method'],
                                    batches=len(repeats[0]) if phase == 'cumulative' else 1,
                                    construct_s=build, **load_details,
                                    eval_s=evaluation, remainder_s=remainder, total_s=total,
                                    converged=valid, max_error=max(errors), unit=row['unit']))
            for entry in entries:
                entry['missing'] = ','.join(sorted(missing))
                entry['tolerance'] = tolerance
                entry['eligible'] = entry['converged'] and (tolerance is None or entry['max_error'] <= tolerance)
            eligible = [entry for entry in entries if entry['eligible']]
            raw_fastest = min(entries, key=lambda entry: entry['total_s'])
            fastest = min(eligible, key=lambda entry: entry['total_s'], default=None)
            baseline = min((entry['total_s'] for entry in eligible if entry['method'] in METHODS[:3]), default=None)
            for entry in entries:
                entry['raw_fastest'] = raw_fastest['method']
                entry['fastest'] = fastest['method'] if fastest else ''
                entry['vs_best_baseline'] = baseline/entry['total_s'] if baseline and entry['eligible'] else ''
                for key in ('construct_s', 'eval_s', 'remainder_s', 'total_s'):
                    entry['gap_' + key] = entry[key] - fastest[key] if fastest else ''
                for other in ('torchsim', 'torchsim-fastmd', 'fp32', 'ase'):
                    reference = next((item for item in eligible if item['method'] == other), None)
                    entry['vs_' + other] = (reference['total_s']/entry['total_s']
                                            if reference and entry['eligible'] else '')
            results.extend(entries)
    return results


def summarize(folder, *, offline=False):
    import numpy as np

    grouped = {}
    for path in sorted(folder.glob('*_r*.json')):
        record = json.loads(path.read_text())
        grouped.setdefault((record['task'], record['size'], record['method']), []).append(record)
    rows = []
    for (task, size, method), runs in sorted(grouped.items()):
        ref = grouped.get((task, size, 'ase'))
        if not ref:
            continue
        row = {key: runs[0][key] for key in ('task', 'size', 'method', 'gpu', 'structures', 'slots')}
        row['repeats'] = len(runs)
        for key in ('construct_s', 'initial_eval_s', 'run_s', 'total_s'):
            row[key] = statistics.median(run[key] for run in runs)
        row['peak_gib'] = max(run['peak_gib'] for run in runs)
        row['all_converged'] = all(all(run['converged']) for run in runs) if task == 'neb' else ''
        for baseline in ('ase', 'torchsim', 'torchsim-fastmd', 'fp32'):
            comparison = grouped.get((task, size, baseline), [])
            valid = comparison and (task != 'neb' or row['all_converged'] and
                                    all(all(run['converged']) for run in comparison))
            row[f'vs_{baseline}'] = (statistics.median(run['total_s'] for run in comparison)
                                     / row['total_s'] if valid else '')
        row['max_error'] = max(float(np.abs(np.subtract(run['observables'], ref[0]['observables'])).max())
                               for run in runs)
        row['unit'] = 'meV' if task == 'neb' else 'THz'
        row['force_rmse_mev_A'] = max(float(np.mean(np.subtract(run['forces'], ref[0]['forces'])**2)**0.5)*1000
                                      for run in runs)
        rows.append(row)
    if not offline:
        write_csv(folder / 'summary.csv', rows)
    return diagnostics(grouped, rows, json.loads((folder / 'plan.json').read_text()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/disp_struct')
    parser.add_argument('--model', type=Path, default=Path(os.getenv('FASTMD_DATA_ROOT', 'data')) /
                        'pretrained/mace/mace-small.model')
    parser.add_argument('--tasks', nargs='+', choices=['neb', 'phonon'], default=['neb', 'phonon'])
    parser.add_argument('--sizes', type=int, nargs='+', default=[1, 2, 4, 8, 16, 32, 64])
    parser.add_argument('--slots', type=int, default=32)
    parser.add_argument('--images', type=int, default=5)
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--warmup', type=int, default=0, help='首次任务后的额外预热次数')
    parser.add_argument('--steady', type=int, default=0, help='同一模型上的稳态任务次数')
    parser.add_argument('--generic', action='store_true', help='加测 generic FP32 参考后端')
    parser.add_argument('--replay', action='store_true', help='加测 FP32 求力图重放')
    parser.add_argument('--neb-tol-mev', type=float, help='相对 ASE 的路径相对能量最大误差限制')
    parser.add_argument('--phonon-tol-thz', type=float, help='相对 ASE 的频率最大误差限制')
    parser.add_argument('--report', type=Path, help='离线分析已有结果目录，--out 指定新目录')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--worker', nargs=4, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args)
    if args.report:
        report = []
        for plan in sorted(args.report.rglob('plan.json')):
            if (plan.parent / 'materials.json').exists():
                report.extend(dict(source=plan.parent.name, **row) for row in summarize(plan.parent, offline=True))
        if not report:
            parser.error('未找到五种方法均已完成的规模扫描')
        args.out.mkdir(parents=True)
        write_csv(args.out / 'diagnostics.csv', report)
        print(args.out / 'diagnostics.csv')
        return
    if min(args.warmup, args.steady) < 0 or (args.warmup and not args.steady):
        parser.error('预热和稳态次数须非负，预热时应指定 --steady')
    if min(args.repeat, args.slots, *args.sizes) < 1 or args.images < 3:
        parser.error('参数应为正，且 --images 至少为 3')
    if not args.model.is_file() or not args.data.is_dir() or args.out.exists():
        parser.error('检查模型、位移数据路径及输出目录（须尚不存在）')
    import torch
    import spglib
    import backends
    if not torch.cuda.is_available():
        parser.error('需要 CUDA')
    for method in METHODS[:3]:
        backends.prepare_backend(method)
    materials = select_materials(args.data, max(args.sizes)) if 'phonon' in args.tasks else []
    args.out.mkdir(parents=True)
    (args.out / 'materials.json').write_text(json.dumps(materials))
    (args.out / 'plan.json').write_text(json.dumps(vars(args), default=str, indent=2))
    failures = []
    for task in args.tasks:
        for size in args.sizes:
            for repeat in range(args.repeat):
                methods = methods_for(vars(args))
                for method in (methods if repeat % 2 == 0 else reversed(methods)):
                    name = f'{task}_{size}_{method}_r{repeat+1}'
                    print(name, flush=True)
                    command = [sys.executable, *sys.argv, '--worker', task, str(size), method,
                               str(args.out / f'{name}.json')]
                    with (args.out / f'{name}.log').open('w') as log:
                        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                    if result.returncode:
                        failures.append(name)
                        print('失败，查看', args.out / f'{name}.log')
                        if method in METHODS and repeat == 0 and size == args.sizes[0]:
                            raise SystemExit('首组失败，停止扫描')
            report = summarize(args.out)
            write_csv(args.out / 'diagnostics.csv', report)
            for row in report:
                if (row['task'], row['size'], row['method']) == (task, size, row['fastest']):
                    print(f"{task} {size} {row['phase']} 合格最快：{row['method']} {row['total_s']:.4f} s"
                          f"，原始最快：{row['raw_fastest']}，缺测：{row['missing'] or '无'}")
    if failures:
        raise SystemExit(f'失败配置：{failures}')


if __name__ == '__main__':
    main()
