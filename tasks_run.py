"""Select one measured relaxation configuration and replay downstream workloads."""

import argparse
import csv
import hashlib
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys



PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parent
TASKS = ('md', 'neb', 'phonon')


def release_dir():
    for folder in ('mp_for_fastmd', 'mytest', ''):
        candidate = WORKSPACE / folder / 'mixed_precision_release'
        if (candidate / 'policy/query_policy.py').is_file():
            return candidate
    return None


def parse_args():
    data = Path(os.environ.get('FASTMD_DATA_ROOT', WORKSPACE / 'data'))
    if 'FASTMD_DATA_ROOT' not in os.environ and not (data / 'pretrained').is_dir():
        data = WORKSPACE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path, help='仅外部查表时指定 mixed_precision_release 目录')
    parser.add_argument('--update', type=Path, help='兼容旧版预热 3 次的增量写表')
    parser.add_argument('--table', type=Path, help='默认使用 1000 步、预热 1 次的网格表')
    parser.add_argument('--cache', type=Path, help='弛豫使用的可信 MPtrj 搜索缓存 .pt')
    parser.add_argument('--ensemble', choices=['nve', 'nvt_nhc'], default='nve')
    parser.add_argument('--model', type=Path, default=data / 'pretrained/mace/mace-small.model')
    parser.add_argument('--gpu', help='离线预览用设备名；实际运行自动识别 GPU')
    parser.add_argument('--vram', type=float, help='离线预览用显存 GiB；按 11/24/48/64/96 档位查表')
    parser.add_argument('--atoms', type=int, default=64, help='弛豫参考点的单结构原子数')
    parser.add_argument('--structures', type=int, help='弛豫参考点的结构总数，默认选匹配的最大规模')
    parser.add_argument('--tasks', nargs='+', choices=(*TASKS, 'relax'), default=TASKS)
    parser.add_argument('--steps', type=int, default=50, help='MD 步数，10 的正整数倍')
    parser.add_argument('--md-copies', type=int, default=1, help='三体系 MD 输入的复制份数')
    parser.add_argument('--images', type=int, default=5, help='NEB 图像数，含端点')
    parser.add_argument('--material', default='mp-1000', help='声子材料编号')
    parser.add_argument('--compare', action='store_true', help='若推荐 FP16，同一布局加跑 FP32 对照')
    parser.add_argument('--execute', action='store_true', help='执行 GPU 任务；默认只查表')
    parser.add_argument('--out', type=Path, help='新建结果目录，默认 results/runs/时间戳')
    args = parser.parse_args()
    if args.images < 3 or args.steps < 1 or args.steps % 10 or args.md_copies < 1:
        parser.error('需要 images >= 3、steps 为 10 的正整数倍、md-copies >= 1')
    if args.execute and (args.gpu or args.vram is not None):
        parser.error('执行时请用 CUDA_VISIBLE_DEVICES 选择设备，不传 --gpu/--vram')
    if len(set(args.tasks)) != len(args.tasks):
        parser.error('任务不可重复')
    if args.update and args.table:
        parser.error('--update 仅用于旧版默认表，请勿与 --table 同用')
    if args.table or args.update or args.release:
        args.release = args.release or release_dir()
        if not args.release or not (args.release / 'policy/query_policy.py').is_file():
            parser.error('外部查表请用 --release 指定 mixed_precision_release 目录')
        if not args.table:
            name = 'mace_mptrj_policy.json' if args.update else 'mace_mptrj_1000_w1.json'
            args.table = args.release / 'policy' / name
    if 'relax' in args.tasks and args.execute and not (args.cache and args.cache.is_file()):
        parser.error('弛豫复测请用 --cache 指定搜索使用的 .pt 文件')
    return args


def select(args):
    vram = args.vram
    gpu = args.gpu
    if vram is None and not gpu:
        import torch
        if not torch.cuda.is_available():
            raise SystemExit('未检测到 CUDA，离线查表请指定 --vram 或唯一的 --gpu')
        gpu = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 2**30
    if not args.table:
        from fastmd.accuracy.lookup_policy import relaxation_reference

        try:
            selected = relaxation_reference(args.model, args.atoms, args.structures, vram_gib=vram, gpu=gpu)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        args.structures = selected['structures']
        return selected

    sys.path.insert(0, str(args.release / 'policy'))
    import query_policy

    table = query_policy.load_table(args.table)
    is_vram = table.get('schema') == 'fastmd.mixed_precision.lookup/v2' or 'vram_profiles' in table
    try:
        if is_vram and vram is not None:
            gpu_id = query_policy.resolve_vram(table, vram)
        else:
            gpu_id = query_policy.resolve_gpu(table, gpu)
    except (ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
    profiles = table.get('vram_profiles') if is_vram else table.get('gpu_profiles')
    profile = (profiles or {})[gpu_id]
    if not args.gpu and not is_vram:
        capacity = torch.cuda.get_device_properties(0).total_memory / 2**30
        if gpu != profile['name'] or abs(capacity - profile['total_gib']) > 0.5:
            raise SystemExit(f'实际设备 {gpu} {capacity:.2f} GiB 与表中设备不一致，停止迁移')
    matches = [
        cell for cell in table['cells']
        if (cell.get('vram_id') or cell.get('gpu_id')) == gpu_id
               and cell['model_checkpoint'] == args.model.name and cell['atoms_per_struct'] == args.atoms]
    if args.update:
        keys = table['source']['updated_keys']
        matches = [cell for cell in matches if [gpu_id, cell['model_id'], args.atoms, cell['structures']] in keys]
    if args.structures is not None:
        matches = [cell for cell in matches if cell['structures'] == args.structures]
    if not matches:
        target = f'{vram:.2f} GiB' if vram is not None else (gpu or gpu_id)
        raise SystemExit(f'没有 {target} / {args.model.name} / {args.atoms} 原子的测点，请核对查找表')
    count = max(cell['structures'] for cell in matches)
    selected = query_policy.recommend(table, vram_gib=vram, gpu=None if vram is not None else gpu_id,
                                      model=args.model.name,
                                      atoms=args.atoms, structures=count)
    if selected['status'] != 'exact' or not selected['slots']:
        raise SystemExit(f"没有可用的精确槽位配置：{selected['reason']}")
    cell = next(cell for cell in matches if cell['structures'] == count)
    selected['cell_source'] = cell.get('source_files') or [cell['source_file']]
    selected['anchors'] = table['scope']['anchors']
    args.structures = count
    return selected


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def execute(args, selected):
    if not args.model.is_file():
        raise SystemExit(f'找不到模型：{args.model}')
    sys.path.insert(0, str(PROJECT / 'src'))
    from policy_tasks import compare, measure
    import torch

    out = args.out or PROJECT / 'results/runs' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    print(f'[输出] {out}', flush=True)
    slots = selected['slots']
    precision = selected['precision']
    union_rows = int(selected['target_union_rows'] or slots * args.atoms)
    save(out / 'plan.json', dict(relaxation_reference=selected, model=str(args.model.resolve()),
                                 model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                                 gpu=torch.cuda.get_device_name(0), gpu_bytes=torch.cuda.get_device_properties(0).total_memory,
                                 ensemble=args.ensemble, cache=str(args.cache.resolve()) if args.cache else None,
                                 cache_sha256=hashlib.sha256(args.cache.read_bytes()).hexdigest() if args.cache else None,
                                 tasks=args.tasks, compare=args.compare, md_copies=args.md_copies,
                                 steps=args.steps, images=args.images, material=args.material))
    fields = ['task', 'precision', 'active', 'systems', 'batch_sizes', 'union_rows', 'construct_s',
              'run_s', 'total_s', 'peak_gib', 'converged', 'total_speedup', 'run_speedup']
    with (out / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for task in args.tasks:
            baseline = None
            modes = ['off', 'fp16'] if args.compare and precision == 'fp16' else [precision]
            for mode in modes:
                print(f'[开始] {task} {mode}', flush=True)
                result, forces = measure(args, task, mode, slots, union_rows, selected['anchors'])
                if forces is not None:
                    result['initial_forces'] = forces.tolist()
                if baseline is not None:
                    result.update(compare(task, baseline, result))
                else:
                    baseline = result
                save(out / f'{task}_{mode}.json', result)
                writer.writerow(result)
                stream.flush()
                print(f"[完成] {task} {mode} {result['total_s']:.3f}s，分批 {result['batch_sizes']}", flush=True)


def main():
    args = parse_args()
    if not args.table or args.execute:
        root = Path(os.getenv('FASTMD_REPO_ROOT') or os.getenv('REPO_ROOT') or WORKSPACE)
        for repo in (root, root / 'fastmd', root / 'fastMD'):
            if (repo / 'fastmd/__init__.py').is_file():
                sys.path.insert(0, str(repo.resolve()))
                break
    if args.update:
        subprocess.run([sys.executable, str(args.release / 'tools/build_lookup_table.py'),
                        '--results', str(args.update), '--update'], check=True)
    selected = select(args)
    label = selected.get('vram_id') or selected.get('gpu_id') or selected.get('gpu_name')
    print(f"[弛豫参考] {label} / {selected['model_checkpoint']} / "
          f"{args.atoms}×{selected['structures']} → {selected['precision']}，{selected['slots']} 槽")
    print(f"[迁移任务] {', '.join(args.tasks)}；实际批量受任务规模限制，性能以复测为准。")
    if args.execute:
        execute(args, selected)


if __name__ == '__main__':
    main()
