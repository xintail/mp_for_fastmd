"""FP32 baselines sharing the optimized run's inputs and postprocessing."""

import numpy as np
import torch
from ase import units
from ase.filters import FrechetCellFilter
from ase.md.verlet import VelocityVerlet
from ase.optimize import FIRE
from fastmd.execution.gpu_nhc import maxwell_boltzmann_momenta

import policy_tasks as tasks


class SerialASE:
    def __init__(self, checkpoint, stress, device='cuda'):
        from mace.calculators import MACECalculator
        self.calculator = MACECalculator(model_paths=str(checkpoint), device=device, default_dtype='float32')

    def evaluate(self, systems):
        energies, forces = [], []
        for atoms in systems:
            atoms.calc = self.calculator
            energies.append(atoms.get_potential_energy())
            forces.append(atoms.get_forces())
        return np.asarray(energies), forces

    def md(self, systems, steps):
        initial = []
        for atoms in systems:
            atoms.calc = self.calculator
            initial.append(atoms.get_forces())
            VelocityVerlet(atoms, timestep=tasks.md_multi.TIMESTEP * units.fs, logfile=None).run(steps)
        return np.concatenate(initial), np.concatenate([atoms.positions for atoms in systems])

    def relax(self, systems, anchors):
        energies, converged = [], 0
        for atoms in systems:
            atoms.calc = self.calculator
            optimizer = FIRE(FrechetCellFilter(atoms), logfile=None)
            converged += int(optimizer.run(fmax=anchors['fmax'], steps=anchors['max_steps']))
            energies.append(float(atoms.get_potential_energy()))
        return energies, converged


class TorchSim:
    def __init__(self, checkpoint, stress, adapter, slots, device='cuda'):
        self.device = torch.device(device)
        self.slots = slots
        if adapter:
            from fastmd.models import load_adapter
            from stillmd_torchsim import tsMaceMLIPModel
            model = load_adapter('mace', model_path=str(checkpoint), device=device, optimization_profile='topology')
            self.model = tsMaceMLIPModel(model=model, device=device, compute_stress=stress)
        else:
            from torch_sim.models.mace import MaceModel
            model = torch.load(checkpoint, map_location='cpu', weights_only=False)
            self.model = MaceModel(model=model, device=self.device, dtype=torch.float32, compute_stress=stress)

    def batches(self, systems):
        for start in range(0, len(systems), self.slots):
            yield systems[start:start + self.slots]

    def state(self, systems):
        from torch_sim.io import atoms_to_state
        return atoms_to_state(systems, self.device, torch.float32)

    def evaluate(self, systems):
        energies, forces = [], []
        for batch in self.batches(systems):
            output = self.model(self.state(batch))
            energies.append(output['energy'].detach().cpu().double().numpy().reshape(-1))
            values = output['forces'].detach().cpu().double().numpy()
            forces.extend(np.split(values, np.cumsum(list(map(len, batch)))[:-1]))
        return np.concatenate(energies), forces

    def md(self, systems, steps):
        from torch_sim.integrators.nve import nve
        initial, positions = [], []
        init, update = nve(self.model, dt=torch.tensor(tasks.md_multi.TIMESTEP * units.fs, device=self.device),
                           kT=torch.tensor(tasks.md_multi.TEMPERATURE * units.kB, device=self.device), seed=0)
        for batch in self.batches(systems):
            state = init(self.state(batch))
            momenta = np.concatenate([atoms.get_momenta() for atoms in batch])
            state.momenta = torch.as_tensor(momenta, dtype=state.positions.dtype, device=self.device)
            initial.append(state.forces.detach().cpu().numpy().copy())
            for _ in range(steps):
                state = update(state)
            positions.append(state.positions.detach().cpu().numpy())
        return np.concatenate(initial), np.concatenate(positions)

    def relax(self, systems, anchors):
        from torch_sim.optimizers import frechet_cell_fire
        from torch_sim.runners import generate_force_convergence_fn, optimize
        check = generate_force_convergence_fn(anchors['fmax'], include_cell_forces=True)
        energies, converged = [], 0
        for batch in self.batches(systems):
            state = optimize(system=batch, model=self.model, optimizer=frechet_cell_fire,
                             convergence_fn=check, max_steps=anchors['max_steps'],
                             steps_between_swaps=anchors['steps_per_launch'], autobatcher=False)
            energies.extend(state.energy.detach().cpu().reshape(-1).tolist())
            converged += int(check(state).sum().item())
        return energies, converged


def prepare_backend(method):
    from importlib import import_module
    if method == 'ase':
        import_module('mace.calculators')
    else:
        for module in ('torch_sim.io', 'torch_sim.integrators.nve', 'torch_sim.optimizers', 'torch_sim.runners'):
            import_module(module)
        import_module('torch_sim.models.mace' if method == 'torchsim' else 'stillmd_torchsim')


def measure(args, method, task):
    prepare_backend(method)
    if task == 'md':
        systems, _ = tasks.load_md(args)
        for index, atoms in enumerate(systems):
            atoms.set_momenta(maxwell_boltzmann_momenta(atoms.get_masses(), tasks.md_multi.TEMPERATURE, seed=index))
    elif task == 'relax':
        systems = tasks.load_relax(args)
    else:
        systems, context = tasks.batch_inputs(args, task)
    torch.cuda.reset_peak_memory_stats()
    start = tasks.timestamp()
    if method == 'ase':
        engine = SerialASE(args.model, task == 'relax')
    else:
        engine = TorchSim(args.model, task == 'relax', method == 'torchsim-fastmd', args.slots)
    ready = tasks.timestamp()
    if task == 'md':
        forces, positions = engine.md(systems, args.steps)
        end = tasks.timestamp()
        result = dict(final_positions_angstrom=positions.tolist(), initial_forces=forces.tolist())
    elif task == 'relax':
        energies, converged = engine.relax(systems, args.anchors)
        end = tasks.timestamp()
        result = dict(energies_ev=energies, converged=converged)
    else:
        result, forces = tasks.solve_batch(args, task, engine, systems, context)
        end = tasks.timestamp()
        result['initial_forces'] = forces.tolist()
    return dict(**result, method=method, task=task, systems=len(systems), precision='off',
                batch_limit=1 if method == 'ase' else args.slots, construct_s=ready-start,
                run_s=end-ready, total_s=end-start, peak_gib=torch.cuda.max_memory_allocated()/2**30)
