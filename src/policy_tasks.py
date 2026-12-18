"""Run the application workloads with a measured relaxation policy."""

import time

import numpy as np
import torch

from fastmd import InferenceConfig, MultiSystemMolecularDynamics
from fastmd.config import resolve_config
from fastmd.models import load_adapter

from batch_eval import BatchEvaluator, install_linear_precision_for_batch
import md_multi
import neb_multi
import phonon_batch


def check_plan(plan, precision):
    if bool(plan.get('active')) != (precision == 'fp16'):
        raise RuntimeError(f'请求 {precision}，实际精度计划不匹配：{plan}')
    return {'active': bool(plan['active']), 'backend': plan.get('backend'), 'chosen': plan.get('chosen')}


def timestamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def load_md(args):
    systems, names = md_multi.load_systems()
    systems = [atoms.copy() for _ in range(args.md_copies) for atoms in systems]
    return systems, names * args.md_copies


def run_md(args, precision, union_rows):
    systems, names = load_md(args)
    row_limit = max(max(map(len, systems)), min(sum(map(len, systems)), union_rows))
    config = InferenceConfig(linear_precision=precision, optimization_profile='topology')
    started = timestamp()
    with MultiSystemMolecularDynamics(
        'mace', systems, model_path=str(args.model), device='cuda', config=config,
        union_rows=row_limit, steps_per_launch=md_multi.STEPS_PER_LAUNCH,
        temperature=md_multi.TEMPERATURE, timestep=md_multi.TIMESTEP, seed=0, ensemble=args.ensemble,
    ) as engine:
        ready = timestamp()
        plan = check_plan(engine.linear_precision_summary(), precision)
        initial_forces = np.concatenate(engine.get_forces())
        initial_energy = engine.conserved_energies().numpy().copy()
        compute = timestamp()
        engine.run(args.steps)
        elapsed = timestamp() - compute
        layout = engine.stats()['slot_atoms']
        return dict(**plan, construct_s=ready-started, run_s=elapsed, systems=len(systems),
                    materials=names, steps=args.steps, union_rows=row_limit, ensemble=args.ensemble,
                    batch_sizes=[len(group) for group in layout],
                    drift_mev=((engine.conserved_energies().numpy()-initial_energy)*1000).tolist(),
                    final_positions_angstrom=np.concatenate(engine.get_positions()).tolist(),
                    forces=initial_forces)


def batch_inputs(args, task):
    if task == 'neb':
        initial, final = neb_multi.load_endpoints()
        return neb_multi.interpolate(initial, final, args.images), None
    reference, displacements = phonon_batch.load_displacements(args.material)
    return [entry[2] for entry in displacements], (reference, displacements)


def solve_batch(args, task, evaluator, structures, context):
    energies, forces = evaluator.evaluate(structures)
    if task == 'neb':
        energies, history, steps, converged = neb_multi.solve_path(evaluator, structures, energies, forces)
        output = dict(material=neb_multi.MATERIAL, converged=converged, steps=steps,
                      fmax_eva=history[-1][1], profile_ev=(energies-energies[0]).tolist())
    else:
        reference, displacements = context
        constants, ranks, *_ = phonon_batch.reconstruct_full_force_constants(reference, displacements, forces)
        if not np.all(ranks == 3):
            raise ValueError(f'{args.material} 力常数不完整，无法计算完整的 Γ 点频率')
        _, eigenvalues = phonon_batch.supercell_gamma_frequencies(constants, reference)
        signed = np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues)) * phonon_batch.THZ
        output = dict(material=args.material, gamma_thz=signed.tolist())
    return output, np.concatenate(forces)


def run_batch(args, task, precision, slots):
    structures, context = batch_inputs(args, task)
    batches = [structures[start:start + slots] for start in range(0, len(structures), slots)]
    rows = max(sum(map(len, batch)) for batch in batches)
    config = resolve_config(InferenceConfig(linear_precision=precision, optimization_profile='topology'))
    started = timestamp()
    with config.scope():
        adapter = load_adapter('mace', model_path=str(args.model), device='cuda',
                               optimization_profile=config.optimization_profile)
        with install_linear_precision_for_batch(adapter, config, union_rows=rows) as guard:
            plan = check_plan(guard.manifest(), precision)
            evaluator = BatchEvaluator(adapter, 'cuda', slots=slots)
            ready = timestamp()
            output, forces = solve_batch(args, task, evaluator, structures, context)
            elapsed = timestamp() - ready
    return dict(**plan, **output, construct_s=ready-started, run_s=elapsed, union_rows=rows,
                batch_sizes=list(map(len, batches)), systems=len(structures), forces=forces)


def load_relax(args):
    systems = torch.load(args.cache, weights_only=False)[:args.structures]
    if len(systems) != args.structures or any(len(atoms) != args.atoms for atoms in systems):
        raise ValueError('弛豫缓存与查表规模不符')
    return systems


def run_relax(args, precision, slots, anchors):
    from fastmd import CapacityConfig, MultiSystemRelaxation
    systems = load_relax(args)
    config = InferenceConfig(linear_precision=precision, optimization_profile=anchors['profile'],
                             execution=anchors['execution'], capacity=CapacityConfig(warmup=anchors.get('capacity_warmup', 3)))
    started = timestamp()
    with MultiSystemRelaxation('mace', systems, model_path=str(args.model), device='cuda', config=config,
                               slots=slots, fmax=anchors['fmax'], max_steps=anchors['max_steps'],
                               cell_filter=anchors['cell_filter'], steps_per_launch=anchors['steps_per_launch'],
                               drain=anchors['drain_mode'], union_rows=anchors['union_rows'],
                               self_check=anchors['self_check'], measure_memory=anchors['measure_memory'],
                               validate_queued=anchors['validate_queued']) as engine:
        ready = timestamp()
        plan = check_plan(engine.linear_precision_summary(), precision)
        results = engine.run()
        elapsed = timestamp() - ready
        if len(results) != len(systems) or any(item.status == 'failed' for item in results):
            raise RuntimeError('弛豫结果缺失或存在失败结构')
        ordered = sorted(results, key=lambda item: item.index)
        return dict(**plan, construct_s=ready-started, run_s=elapsed, systems=len(results), slots=slots,
                    batch_sizes=[slots], converged=sum(item.converged for item in results),
                    energies_ev=[float(item.energy) for item in ordered])


def measure(args, task, precision, slots, union_rows, anchors):
    torch.cuda.reset_peak_memory_stats()
    if task == 'relax':
        result = run_relax(args, precision, slots, anchors)
    elif task == 'md':
        result = run_md(args, precision, union_rows)
    else:
        result = run_batch(args, task, precision, slots)
    result.update(task=task, precision=precision, total_s=result['construct_s'] + result['run_s'],
                  peak_gib=torch.cuda.max_memory_allocated() / 2**30)
    forces = result.pop('forces', None)
    if forces is not None and not np.isfinite(forces).all():
        raise ValueError(f'{task} 出现非有限力')
    return result, forces


def compare(task, base, candidate):
    field = {'md': 'final_positions_angstrom', 'neb': 'profile_ev', 'phonon': 'gamma_thz', 'relax': 'energies_ev'}[task]
    if base['systems'] != candidate['systems'] or np.shape(candidate[field]) != np.shape(base[field]):
        raise ValueError('输入数量或输出形状不一致')
    difference = np.asarray(candidate[field]) - np.asarray(base[field])
    if task == 'md':
        from ase.geometry import find_mic
        systems, _ = md_multi.load_systems()
        offset = 0
        for atoms in systems * (base['systems'] // len(systems)):
            stop = offset + len(atoms)
            difference[offset:stop] = find_mic(difference[offset:stop], atoms.cell, atoms.pbc)[0]
            offset = stop
    metrics = {'total_speedup': base['total_s'] / candidate['total_s'],
               'run_speedup': base['run_s'] / candidate['run_s'],
               f'{field}_max_abs_delta': float(np.abs(difference).max())}
    if task != 'relax':
        delta = np.asarray(candidate['initial_forces']) - np.asarray(base['initial_forces'])
        metrics['initial_force_rmse_mev_per_angstrom'] = float(np.sqrt(np.mean(delta**2)) * 1000)
    return metrics
