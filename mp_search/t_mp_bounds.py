"""Standalone GPU calibration. Optional fixed-input MACE graph replay and Roofline."""

import argparse
import csv
import hashlib
import json
import math
import os
import socket
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

METRICS = ['dram__bytes_read.sum', 'dram__bytes_write.sum'] + [
    f'smsp__sass_thread_inst_executed_op_{op}_pred_on.sum' for op in ('fadd', 'fmul', 'ffma')
]


def timed_call(operation, warmup, repeat):
    import torch
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeat):
        operation()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeat


def counters(path):
    totals = [0.0] * len(METRICS)
    launches = 0
    indices = None
    with path.open(encoding='utf-8-sig', newline='') as source:
        for row in csv.reader(source):
            if 'ID' in row and 'Kernel Name' in row:
                indices = [row.index(name) for name in METRICS]
                launch_id = row.index('ID')
            elif indices and len(row) > launch_id and row[launch_id].isdigit():
                for index, column in enumerate(indices):
                    value = float(row[column].replace(',', ''))
                    if not math.isfinite(value) or value < 0:
                        raise ValueError(f'Invalid metric: {METRICS[index]}')
                    totals[index] += value
                launches += 1
    if not launches or not sum(totals[:2]) or not sum(totals[2:]):
        raise ValueError('Incomplete Nsight Compute data; check the log and counter permissions')
    return dict(ncu_kernels=launches, dram_gb=sum(totals[:2]) / 1e9,
                fp32_gflop=(totals[2] + totals[3] + 2 * totals[4]) / 1e9,
                counters=dict(zip(METRICS, totals)))


def roofline(data):
    intensity = data['fp32_gflop'] / data['dram_gb']
    bandwidth_limit = intensity * data['copy_gbs'] / 1000
    roof = min(data['sgemm_tflops'], bandwidth_limit)
    actual = data['fp32_gflop'] / data['replay_ms']
    result = dict(flop_per_byte=intensity, roof_tflops=roof, replay_tflops=actual,
                roof_ms=data['fp32_gflop'] / roof,
                roof_efficiency=actual / roof, roof_headroom=roof / actual,
                limiting_resource='DRAM' if bandwidth_limit < data['sgemm_tflops'] else 'FP32')
    if data.get('peak_tflops') and data.get('peak_gbs'):
        nominal = min(data['peak_tflops'], intensity * data['peak_gbs'] / 1000)
        result.update(nominal_roof_tflops=nominal, nominal_efficiency=actual / nominal,
                      nominal_roof_ms=data['fp32_gflop'] / nominal)
    return result


def calibration(torch):
    size = 8192
    left = torch.randn((size, size), device='cuda', dtype=torch.float32)
    right = torch.randn_like(left)
    output = torch.empty_like(left)

    def best_time(operation):
        return min(timed_call(operation, warmup=2, repeat=5) for _ in range(5))

    gemm = best_time(lambda: torch.mm(left, right, out=output))
    copy = best_time(lambda: output.copy_(left))
    return dict(sgemm_tflops=2 * size**3 / gemm / 1e12, copy_gbs=8 * size**2 / copy / 1e9)


def hardware(args):
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('CUDA 不可用，请在 GPU 主机运行。')
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(args.seed)
    device = torch.cuda.get_device_properties(0)
    result = dict(mode='hardware', gpu=device.name, gpu_gib=device.total_memory / 2**30,
                  sm_count=device.multi_processor_count, capability=[device.major, device.minor],
                  torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                  seed=args.seed, matrix_size=8192, **calibration(torch))
    values = torch.zeros(4096, device='cuda', dtype=torch.float32)

    def chain():
        for _ in range(100):
            values.add_(1.0)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        chain()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        chain()
    samples = {'eager': [], 'replay': []}
    operations = [('eager', chain), ('replay', graph.replay)]
    for trial in range(args.repeat):
        for name, operation in operations[::1 if trial % 2 == 0 else -1]:
            samples[name].append(1000 * timed_call(operation, 2, args.inner))
    eager_ms, replay_ms = map(statistics.median, samples.values())
    result.update(chain='100 dependent FP32 add_ operations on 4096 elements',
                  samples_ms=samples, inner=args.inner, eager_ms=eager_ms, replay_ms=replay_ms,
                  replay_speedup=eager_ms / replay_ms)
    try:
        result.update(profile_streams(torch, chain))
        result['schedule_ref'] = eager_ms / result['path_ms']
    except (RuntimeError, AssertionError) as error:
        result['profile_error'] = str(error)
    return result


def add_peaks(data, args):
    if args.peak_gbs:
        data.update(peak_tflops=args.peak_tflops, peak_gbs=args.peak_gbs,
                    compute_fraction=data['sgemm_tflops'] / args.peak_tflops,
                    bandwidth_fraction=data['copy_gbs'] / args.peak_gbs)
        if 'fp32_gflop' in data:
            data.update(roofline(data))


def load_inputs(args, count):
    import numpy as np
    import pyarrow.dataset as datasets
    from ase import Atoms

    chosen = {}
    for path in args.dataset:
        source = datasets.dataset(path, format='parquet')
        for batch in source.to_batches(columns=['mp_id', 'ionic_step', 'numbers', 'positions', 'cell', 'pbc'],
                                       filter=datasets.field('num_atoms') == args.atoms, batch_size=4096):
            for row in batch.to_pylist():
                key = row['mp_id']
                step = int(row['ionic_step'] or 0)
                if key in chosen and chosen[key][0] >= step:
                    continue
                if key not in chosen and len(chosen) >= count:
                    continue
                if not all(row['pbc']):
                    continue
                atoms = Atoms(numbers=row['numbers'], positions=np.reshape(row['positions'], (-1, 3)),
                              cell=np.reshape(row['cell'], (3, 3)), pbc=True)
                if len(atoms) == args.atoms and atoms.get_volume() >= 1 and np.isfinite(atoms.positions).all():
                    chosen[key] = step, atoms
        if len(chosen) == count:
            break
    if len(chosen) < count:
        raise SystemExit('Not enough distinct structures for the requested slots')
    rng = np.random.default_rng(args.seed)
    structures = [atoms for _, atoms in chosen.values()]
    for atoms in structures:
        atoms.positions += rng.uniform(-0.1, 0.1, atoms.positions.shape)
    return structures


def configure_mace(args, parser):
    roots = [Path.cwd(), *Path(__file__).resolve().parents]
    repo = os.getenv('FASTMD_REPO_ROOT') or os.getenv('REPO_ROOT')
    candidates = [Path(repo)] if repo else [root / name for root in roots for name in ('fastmd', 'fastMD', '.')]
    for candidate in candidates:
        if (candidate / 'fastmd/__init__.py').is_file():
            sys.path.insert(0, str(candidate.resolve()))
            break
    data = os.getenv('FASTMD_DATA_ROOT') or os.getenv('DATA_ROOT')
    directory = Path(data) if data else next((root / 'data' for root in roots
                                             if (root / 'data/mptrj/data').is_dir()), Path('data'))
    args.model_path = args.model_path or directory / 'pretrained/mace/mace-small.model'
    if not args.model_path.is_file():
        parser.error(f'模型不存在：{args.model_path}，请用 --model-path 指定')
    if not args.dataset:
        args.dataset = sorted((directory / 'mptrj/data').glob('*.parquet'))
        if not args.dataset:
            parser.error('请用 --dataset 指定 MPtrj parquet 文件')
    if args.mace and not args.scan:
        args.scan = [args.slots]


def make_batch(adapter, structures):
    import torch
    from fastmd.execution.replica_batch import union_capacity, union_triplet_capacity
    from fastmd.execution.system_batch import SlotLayout, slot_union_builder, slot_union_demand

    counts = [len(system) for system in structures]
    positions = torch.cat([torch.from_numpy(system.positions) for system in structures]).cuda()
    options = dict(layout=SlotLayout(tuple(counts)), atoms=counts, device='cuda', candidate_skin=0.0,
                   cells=torch.stack([torch.from_numpy(system.cell.array) for system in structures]).cuda(),
                   atomic_numbers=torch.cat([torch.from_numpy(system.numbers) for system in structures]).int().cuda())
    pairs, triplets = slot_union_demand(adapter, positions, **options)
    builder = slot_union_builder(adapter, **options, u_capacity=union_capacity(pairs),
                                 t_capacity=union_triplet_capacity(triplets) if triplets else 0)
    neighbors, _ = builder.build(positions)
    return builder.batch, neighbors


def profile_streams(torch, operation):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as trace:
        operation()
        torch.cuda.synchronize()
    streams = defaultdict(float)
    count = 0
    for event in trace.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            streams[getattr(event, 'device_resource_id', event.thread)] += event.time_range.elapsed_us() / 1000
            count += 1
    if not streams or max(streams.values()) <= 0:
        raise RuntimeError('No CUDA activity recorded. Check PyTorch CUPTI support.')
    return dict(stream_ms=dict(streams), activities=count, path_ms=max(streams.values()),
                path_method='longest CUDA stream activity sum, not full dependency DAG')


def paired_replay(torch, adapter, structures, args):
    from fastmd.accuracy.mixed_precision import install_linear_precision
    from fastmd.execution.system_batch import system_energy_derivative

    batch, neighbors = make_batch(adapter, structures)
    rows = int(batch.species.shape[0])
    stream = torch.cuda.Stream()

    def capture():
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):
                system_energy_derivative(adapter, batch, neighbors, stress=True)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = system_energy_derivative(adapter, batch, neighbors, stress=True)
        return graph, outputs

    base, reference = capture()
    guard = install_linear_precision(adapter.module, 'fp16', union_rows=rows, family='mace')
    try:
        if not guard.active:
            raise RuntimeError(f'FP16 未启用: {guard.plan.reason}')
        mixed, candidate = capture()
        samples = {'fp32': [], 'fp16': []}
        operations = [('fp32', base.replay), ('fp16', mixed.replay)]
        for trial in range(args.repeat):
            for name, operation in operations[::1 if trial % 2 == 0 else -1]:
                seconds = timed_call(operation, warmup=2, repeat=args.inner)
                samples[name].append(seconds * 1000)
        baseline_ms, mixed_ms = map(statistics.median, samples.values())
        energy, force, stress = [second.detach().double() - first.detach().double()
                                 for first, second in zip(reference, candidate)]
        errors = dict(energy_max_mev_atom=energy.abs().max().item() * 1000 / args.atoms,
                      force_rmse_ev_ang=force.square().mean().sqrt().item(),
                      stress_max_ev_ang3=stress.abs().max().item())
        if not all(math.isfinite(value) for value in errors.values()):
            raise RuntimeError('Nonfinite mixed precision comparison')
        return dict(slots=len(structures), rows=rows, fp32_ms=baseline_ms, fp16_ms=mixed_ms,
                    speedup=baseline_ms / mixed_ms, saved_ms=baseline_ms - mixed_ms,
                    samples_ms=samples, **errors)
    finally:
        guard.restore()


def measure(args):
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('CUDA 不可用：请在目标 GPU 主机运行，或用 --merge 汇总已有结果。')
    from fastmd.adapters import load_adapter
    from fastmd.execution.system_batch import system_energy_derivative
    from fastmd.precision import matmul_precision_scope

    pool = load_inputs(args, max([args.slots, *args.scan]))
    structures = pool[:args.slots]
    digest = hashlib.sha256()
    for atoms in structures:
        for array in (atoms.numbers, atoms.positions, atoms.cell.array, atoms.pbc):
            digest.update(array.tobytes())
    adapter = load_adapter(model='mace', model_path=str(args.model_path), device='cuda',
                           model_dtype='float32', optimization_profile=args.profile)
    adapter.module.eval().requires_grad_(False)
    batch, neighbors = make_batch(adapter, structures)

    def eager():
        return system_energy_derivative(adapter, batch, neighbors, stress=True)

    with matmul_precision_scope('highest'):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5):
                reference = eager()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = eager()
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        identity = dict(model_hash=hashlib.sha256(args.model_path.read_bytes()).hexdigest(),
                        input_hash=digest.hexdigest(), kernel=adapter.kernel, gpu=torch.cuda.get_device_name())
        if args.collect:
            previous = json.loads(args.worker.read_text())
            if any(previous[key] != value for key, value in identity.items()):
                raise RuntimeError('Timing and Nsight workloads differ')
            torch.cuda.profiler.start()
            graph.replay()
            torch.cuda.synchronize()
            torch.cuda.profiler.stop()
            return
        errors = {}
        for name, baseline, replayed in zip(('energy', 'force', 'stress'), reference, captured):
            error = (baseline.detach() - replayed.detach()).abs().max().item()
            if not math.isfinite(error):
                raise RuntimeError(f'Nonfinite {name} output')
            errors[name] = error
        samples = {'eager': [], 'replay': []}
        operations = [('eager', eager), ('replay', graph.replay)]
        for trial in range(args.repeat):
            for name, operation in operations[::1 if trial % 2 == 0 else -1]:
                samples[name].append(1000 * timed_call(operation, warmup=1, repeat=args.inner))
        eager_ms, replay_ms = map(statistics.median, samples.values())
        try:
            profile = profile_streams(torch, graph.replay)
            profile['path_source'] = 'fp32_graph_replay'
            profile['schedule_ref'] = eager_ms / profile['path_ms']
            profile['replay_over_path'] = replay_ms / profile['path_ms']
        except (RuntimeError, AssertionError) as error:
            profile = dict(profile_error=str(error))
        data = dict(**identity, mode='mace', model=args.model_path.stem, inner=args.inner,
                    scope='fixed neighbors, FP32 MACE energy + forces + stress, no relaxation',
                    rows=int(batch.species.shape[0]), profile=args.profile,
                    gpu_gib=torch.cuda.get_device_properties(0).total_memory / 2**30,
                    peak_tflops=args.peak_tflops, peak_gbs=args.peak_gbs,
                    atoms=args.atoms, slots=args.slots, seed=args.seed, torch_version=str(torch.__version__),
                    cuda_version=torch.version.cuda, max_abs_error=errors, samples_ms=samples,
                    eager_ms=eager_ms, replay_ms=replay_ms,
                    replay_speedup=eager_ms / replay_ms, **profile)
        if not args.timing_only:
            data.update(calibration(torch))
            data['ridge_flop_per_byte'] = 1000 * data['sgemm_tflops'] / data['copy_gbs']
        if args.scan:
            args.worker.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
            del graph, captured, reference, operations, operation
            data['scan'] = []
            for slots in sorted(set(args.scan)):
                try:
                    point = paired_replay(torch, adapter, pool[:slots], args)
                except (ImportError, RuntimeError) as error:
                    data['scan_error'] = f'{slots} 槽位精度配对失败：{error}'
                    break
                print(f"[Graph] {slots} 槽位 FP32/FP16: {point['speedup']:.3f}×", flush=True)
                data['scan'].append(point)
    args.worker.write_text(json.dumps(data, ensure_ascii=False, indent=2))


def table(records):
    columns = [('GPU', 'gpu'), ('GiB', 'gpu_gib'), ('模型', 'model'), ('后端', 'kernel'), ('原子数', 'atoms'),
               ('槽位', 'slots'), ('即时 ms', 'eager_ms'), ('流参照 ms', 'path_ms'),
               ('重放 ms', 'replay_ms'), ('调度参照 ×', 'schedule_ref'), ('实测 ×', 'replay_speedup'),
               ('重放/流参照', 'replay_over_path'), ('转折点 FLOP/B', 'ridge_flop_per_byte'),
               ('实测 SGEMM TF/s', 'sgemm_tflops'), ('实测复制 GB/s', 'copy_gbs'), ('FLOP/B', 'flop_per_byte'),
               ('标称屋顶 TF/s', 'nominal_roof_tflops'), ('校准屋顶 TF/s', 'roof_tflops'),
               ('校准参照 ms', 'roof_ms'), ('重放 TF/s', 'replay_tflops'),
               ('屋顶达成率', 'roof_efficiency'), ('剩余 ×', 'roof_headroom')]
    if records[0].get('mode') == 'hardware':
        columns = [('GPU', 'gpu'), ('GiB', 'gpu_gib'), ('FP32 标称 TF/s', 'peak_tflops'),
                   ('FP32 实测 TF/s', 'sgemm_tflops'), ('标称 GB/s', 'peak_gbs'), ('实测 GB/s', 'copy_gbs'),
                   ('合成链即时 ms', 'eager_ms'), ('流参照 ms', 'path_ms'), ('重放 ms', 'replay_ms'),
                   ('调度参照 ×', 'schedule_ref'), ('实测 ×', 'replay_speedup')]
    print('| ' + ' | '.join(title for title, _ in columns) + ' |')
    print('|' + '---|' * len(columns))
    for record in records:
        values = [record.get(key, '—') for _, key in columns]
        print('| ' + ' | '.join(f'{value:.3f}' if isinstance(value, float) else str(value) for value in values) + ' |')
        for key in ('profile_error', 'scan_error', 'ncu_error'):
            if record.get(key):
                print(record[key], file=sys.stderr)
        if record['replay_ms'] < record.get('path_ms', 0) or record.get('roof_headroom', 1) < 1:
            print('注意：测量超出经验参照，请核查分析器开销、内核路径及计数范围。', file=sys.stderr)
    if any(record.get('scan') for record in records):
        print('\n| GPU | GiB | 槽位 | 原子行 | FP32 ms | FP16 ms | 加速 × | 力 RMSE (eV/Å) |')
        print('|' + '---|' * 8)
        for record in records:
            for point in record.get('scan', []):
                print(f"| {record['gpu']} | {record['gpu_gib']:.2f} | {point['slots']} | {point['rows']} | "
                      f"{point['fp32_ms']:.3f} | {point['fp16_ms']:.3f} | {point['speedup']:.3f} | "
                      f"{point['force_rmse_ev_ang']:.3g} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mace', action='store_true', help='补测 MACE-small：FP32 边界与同槽位 FP16 对照')
    parser.add_argument('--model-path', type=Path, help='指定 MACE 检查点并启用模型测量')
    parser.add_argument('--profile', choices=['topology', 'generic'], default='topology')
    parser.add_argument('--dataset', nargs='+', help='模型测量使用的 MPtrj parquet 文件')
    parser.add_argument('--atoms', type=int, default=64)
    parser.add_argument('--slots', type=int, default=32)
    parser.add_argument('--scan', nargs='+', type=int, default=[], help='额外测量 FP32/FP16 图重放的槽位列表')
    parser.add_argument('--peak-tflops', type=float, help='标称 FP32 算力 TFLOP/s，和 --peak-gbs 一起指定')
    parser.add_argument('--peak-gbs', type=float, help='标称显存带宽 GB/s')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--repeat', type=int, default=7)
    parser.add_argument('--inner', type=int, default=10)
    parser.add_argument('--out', type=Path, help='默认写入 results/bounds/ 下按主机名区分的 JSON')
    parser.add_argument('--timing-only', action='store_true')
    parser.add_argument('--merge', type=Path, nargs='+')
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--collect', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    peaks = [value for value in (args.peak_tflops, args.peak_gbs) if value is not None]
    if len(peaks) == 1 or any(not math.isfinite(value) or value <= 0 for value in peaks):
        parser.error('标称算力和带宽需同时指定为正数')
    if args.merge:
        records = [json.loads(path.read_text()) for path in args.merge]
        if len({row.get('mode', 'mace') for row in records}) != 1:
            parser.error('硬件基准与 MACE 结果请分开汇总')
        if peaks:
            if len(records) != 1 or 'sgemm_tflops' not in records[0]:
                parser.error('补填标称值时请选择单个含硬件校准的 JSON')
            add_peaks(records[0], args)
        if len({(row.get('model_hash'), row.get('input_hash'), row.get('kernel')) for row in records}) > 1:
            print('注意：模型、输入或后端不同，请分组比较。', file=sys.stderr)
        return table(records)
    if min(args.slots, args.atoms, args.repeat, args.inner, *args.scan) < 1:
        parser.error('Provide positive sizes')
    if args.mace or args.model_path:
        configure_mace(args, parser)
    mode = 'mace' if args.model_path else 'hardware'
    if args.out is None:
        args.out = Path('results/bounds') / f'{mode}_{socket.gethostname()}.json'
    if not args.model_path:
        if args.scan or args.dataset or args.timing_only:
            parser.error('--scan、--dataset 和 --timing-only 需要 --model-path')
        data = hardware(args)
        add_peaks(data, args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
        print(f'结果：{args.out}', file=sys.stderr)
        return table([data])
    if args.timing_only and peaks:
        parser.error('--timing-only 不执行硬件校准')
    if args.worker:
        return measure(args)
    print(f'[MACE] {args.model_path} | {args.atoms} 原子 × {args.slots} 槽位 | 输出 {args.out}', flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        snapshot = Path(temp) / 'timing.json'
        command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], '--worker', str(snapshot)]
        status = subprocess.run(command, stdout=sys.stderr).returncode
        if status and not snapshot.is_file():
            raise SystemExit('计时失败，未生成测量结果。')
        data = json.loads(snapshot.read_text())
        if status:
            data['scan_error'] = f'精度配对子进程退出码 {status}，已保留 FP32 计时'
        add_peaks(data, args)
        if not args.timing_only:
            data['ncu_error'] = '计数器采集未完成'
            args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
            print('[MACE] 已保存计时；开始采集单次 FP32 重放的 Nsight Compute 计数。', flush=True)
            report = args.out.with_suffix('.ncu.csv')
            try:
                profiler = shutil.which('ncu') or shutil.which('/usr/local/cuda/bin/ncu')
                if not profiler:
                    raise FileNotFoundError('未找到 ncu，请检查 CUDA Toolkit 的 bin 目录')
                subprocess.run([profiler, '--profile-from-start', 'off', '--graph-profiling', 'node',
                                '--cache-control', 'none', '--clock-control', 'none', '--csv', '--page', 'raw',
                                '--print-units', 'base', '--metrics', ','.join(METRICS), '--log-file', str(report),
                                *command, '--collect'], stdout=sys.stderr, check=True)
                data.update(counters(report))
                data.update(roofline(data))
                del data['ncu_error']
            except (OSError, ValueError, IndexError, subprocess.CalledProcessError) as error:
                detail = str(error)
                if report.is_file() and not isinstance(error, FileNotFoundError):
                    with report.open(errors='replace') as source:
                        detail = next((line.strip() for line in source if 'ERR_NVGPUCTRPERM' in line
                                       or '==ERROR==' in line), detail)
                data['ncu_error'] = f'未获得 Roofline，计时有效：{detail}'
        print(f'结果：{args.out}', file=sys.stderr)
        args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        table([data])


if __name__ == '__main__':
    main()
