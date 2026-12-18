"""The public reduced-linear plan: resolution, installation and the entry-point lifecycle.

Everything here is CPU-runnable: ``torch.cuda.is_available`` is patched where the plan gate
reads it, and no forward runs in the reduced dtype (``test_layered_precision`` covers the
arithmetic itself).
"""
from __future__ import annotations

import gc
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from fastmd.accuracy.mixed_precision import (
    RECOMMENDED_MIN_UNION_ROWS,
    _fp32_forward,
    check_installable,
    install_for_entry,
    install_linear_precision,
    release_for_entry,
    resolve_plan,
    summary,
)
from fastmd.models.mace import MACEAdapter, _warm_up

CUDA = "fastmd.accuracy.mixed_precision.torch.cuda.is_available"


class ToyMatRIS(nn.Module):
    """The shape the MatRIS group plan keys on: an interaction stack plus readouts."""

    def __init__(self):
        super().__init__()
        self.atomtype_embedding = nn.Linear(4, 4)
        self.interaction_block = nn.ModuleList([nn.Linear(4, 4)])
        self.energy_head = nn.Linear(4, 1)

    def forward(self, x):
        return self.energy_head(self.interaction_block[0](self.atomtype_embedding(x))).sum()


def frozen(model):
    return model.eval().requires_grad_(False)


def resolved(**overrides):
    """A resolved configuration as an entry point holds it.

    ``capacity.u_step`` is deliberately large/configured here so tests catch any attempt to
    mistake that pair-capacity tier for the actual union atom-row count.
    """
    configuration = SimpleNamespace(linear_precision="off",
                                    linear_precision_min_union_rows=RECOMMENDED_MIN_UNION_ROWS,
                                    capacity=SimpleNamespace(u_step=4096))
    for key, value in overrides.items():
        if key == "u_step":
            configuration.capacity = SimpleNamespace(u_step=value)
        else:
            setattr(configuration, key, value)
    return configuration


def patched(model):
    """The module paths whose ``forward`` the plan replaced (a def in the instance ``__dict__``)."""
    return [name for name, module in model.named_modules() if "forward" in module.__dict__]


class PlanResolutionTests(unittest.TestCase):
    def setUp(self):
        self.model = frozen(ToyMatRIS())

    def test_off_and_fp32_install_nothing(self):
        for requested in (None, "off", "fp32"):
            with self.subTest(requested=requested):
                plan = resolve_plan(self.model, requested, union_rows=4096)
                self.assertFalse(plan.installed)
                self.assertEqual(plan.chosen, "fp32")
                self.assertEqual(dict(plan.groups), {})
                with patch(CUDA, return_value=True):
                    guard = install_linear_precision(self.model, requested, union_rows=4096)
                self.assertFalse(guard.active)
                self.assertEqual(patched(self.model), [])

    def test_auto_stays_fp32_below_the_crossover(self):
        with patch(CUDA, return_value=True):
            for rows, installed in ((1200, False), (RECOMMENDED_MIN_UNION_ROWS, True), (4096, True)):
                with self.subTest(rows=rows):
                    plan = resolve_plan(self.model, "auto", union_rows=rows, family="mace")
                    self.assertEqual(plan.installed, installed)
                    self.assertEqual(plan.min_union_rows, RECOMMENDED_MIN_UNION_ROWS)
                    self.assertEqual(plan.union_rows, rows)
                    if not installed:
                        self.assertIn("crossover", plan.reason)

    def test_auto_needs_a_capacity_and_a_gpu(self):
        with patch(CUDA, return_value=True):
            plan = resolve_plan(self.model, "auto", family="mace")
            self.assertFalse(plan.installed)
            self.assertIn("union_rows", plan.reason)
        with patch(CUDA, return_value=False):
            plan = resolve_plan(self.model, "fp16", union_rows=4096)
            self.assertFalse(plan.installed)
            self.assertIn("CUDA", plan.reason)

    def test_auto_is_conservative_for_unmeasured_patch_families(self):
        with patch(CUDA, return_value=True):
            plan = resolve_plan(self.model, "auto", union_rows=4096)
        self.assertFalse(plan.installed)
        self.assertEqual(plan.family, "matris")
        self.assertIn("no measured crossover", plan.reason)

    def test_explicit_precision_plans_the_whole_interaction_stack(self):
        with patch(CUDA, return_value=True):
            for name in ("fp16", "bf16"):
                with self.subTest(name=name):
                    plan = resolve_plan(self.model, name, union_rows=8)
                    self.assertTrue(plan.installed)
                    self.assertEqual(dict(plan.groups), {"interaction": name, "protected": "fp32"})
                    self.assertIsNone(plan.min_union_rows)  # the crossover gates auto only

    def test_unknown_name_an_unknown_family_and_the_default_summary(self):
        with self.assertRaises(ValueError):
            resolve_plan(self.model, "int8")
        with patch(CUDA, return_value=True):
            plan = resolve_plan(nn.Sequential(nn.Linear(2, 2)), "fp16", union_rows=4096)
        self.assertFalse(plan.installed)
        self.assertIsNone(plan.family)
        self.assertIn("no reduced-precision group plan", plan.reason)
        self.assertEqual(summary(None), {"requested": "off", "chosen": "fp32", "installed": False,
                                         "active": False, "reason": "no entry point installed a plan"})


class InstallationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = frozen(ToyMatRIS())
        self.readout = self.model.energy_head.forward

    def install(self, requested="fp16", **kwargs):
        with patch(CUDA, return_value=True):
            return install_linear_precision(self.model, requested, union_rows=kwargs.pop("union_rows", 4096),
                                            **kwargs)

    def test_only_the_interaction_stack_is_patched(self):
        checkpoint = {key: value.clone() for key, value in self.model.state_dict().items()}
        guard = self.install()
        try:
            self.assertTrue(guard.active)
            self.assertEqual(patched(self.model), ["interaction_block.0"])
            self.assertNotIn("forward", self.model.energy_head.__dict__)
            manifest = guard.manifest()
            # The decision and what it actually selected are separate fields.
            self.assertEqual(manifest["group_precisions"], {"interaction": "fp16", "protected": "fp32"})
            self.assertEqual(manifest["groups"], {"interaction": ["interaction_block.0"],
                                                  "protected": ["atomtype_embedding", "energy_head"]})
            coverage = manifest["coverage"]
            self.assertEqual(coverage["patched_linear_modules"], 1)
            self.assertEqual(coverage["linear_modules"], 3)
            self.assertGreater(manifest["cached_weight_bytes"], 0)
            self.assertFalse(manifest["checkpoint_tensors_changed"])
            json.dumps(manifest)  # the record is logged into config_summary verbatim
            guard.validate()
            self.assertEqual(set(checkpoint), set(self.model.state_dict()))
            for key, value in self.model.state_dict().items():
                torch.testing.assert_close(value, checkpoint[key], rtol=0, atol=0)
        finally:
            guard.restore()
        self.assertEqual(patched(self.model), [])
        self.assertNotIn("forward", self.model.energy_head.__dict__)
        self.assertFalse([name for name in vars(self.model) if name.startswith("_fastmd_layered")])

    def test_guards_reject_the_wrong_switch(self):
        self.model.interaction_block[0].use_fp16 = True
        with self.assertRaisesRegex(ValueError, "use_fp16"):
            check_installable(self.model)
        del self.model.interaction_block[0].use_fp16
        with patch.object(self.model, "_compiled_call_impl", lambda *args: None):
            with self.assertRaisesRegex(ValueError, "before torch.compile"):
                check_installable(self.model)
        self.model._fastmd_operator_backend = ()
        with self.assertRaisesRegex(ValueError, "operator rewrites"):
            check_installable(self.model)
        del self.model._fastmd_operator_backend
        check_installable(self.model)  # nothing left to reject

    def test_a_nested_autocast_is_rejected(self):
        with torch.autocast("cpu", dtype=torch.bfloat16), self.assertRaisesRegex(RuntimeError, "autocast"):
            check_installable(self.model)


class ToyMACE(nn.Module):
    """MACE's shape: the compute is not addressable per ``nn.Linear``, so it needs the autocast backend.

    The two protected names are the ones ``_FAMILY_PROTECTED["mace"]`` keys on. No forward runs in
    the reduced dtype here: with no CUDA device ``torch.autocast('cuda')`` disables itself, so these
    tests cover the structure, the guards and the restore, not the arithmetic.
    """

    def __init__(self):
        super().__init__()
        self.node_embedding = nn.Linear(4, 4)
        self.atomic_energies = nn.Linear(4, 1)
        self.readouts = nn.Linear(4, 1)

    def forward(self, x):
        hidden = self.node_embedding(x)
        return self.atomic_energies(hidden).sum() + self.readouts(hidden).sum()


class AutocastBackendTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.model = frozen(ToyMACE())
        self.input = torch.randn(6, 4)
        self.reference = self.model(self.input)

    def install(self, requested="fp16", **kwargs):
        with patch(CUDA, return_value=True):
            return install_linear_precision(self.model, requested, family="mace", **kwargs)

    def test_the_plan_reports_the_autocast_backend_and_its_protected_modules(self):
        guard = self.install()
        try:
            self.assertTrue(guard.active)
            manifest = guard.manifest()
            self.assertEqual(manifest["backend"], "autocast")
            self.assertEqual(manifest["family"], "mace")
            # Same spelling as the patch backend's public record: the plan's short dtype names.
            self.assertEqual(manifest["group_precisions"], {"reduced": "fp16", "protected": "fp32"})
            self.assertEqual(manifest["protected_substrings"], ["atomic_energies", "readouts"])
            self.assertEqual(sorted(manifest["groups"]["protected"]),
                             ["atomic_energies", "readouts"])
            self.assertEqual(manifest["groups"]["reduced"], [])  # the reduced group is the whole forward
            self.assertEqual(manifest["coverage"]["patched_linear_modules"], 0)
            self.assertGreaterEqual(manifest["coverage"]["protected_modules"], 2)
            self.assertFalse(manifest["checkpoint_tensors_changed"])
            json.dumps(manifest)
        finally:
            guard.restore()

    def test_restore_puts_the_class_forward_back(self):
        """The root forward lives on the class; restoring it must not shadow the binding."""
        self.assertNotIn("forward", self.model.__dict__)
        guard = self.install()
        self.assertIn("forward", self.model.__dict__)
        guard.restore()
        self.assertNotIn("forward", self.model.__dict__)
        torch.testing.assert_close(self.model(self.input), self.reference, rtol=0, atol=0)
        self.assertFalse(guard.active)

    def test_release_for_entry_restores_an_autocast_entry(self):
        instance = Entry(linear_precision="fp16")
        instance._linear_precision_guard = self.install()
        release_for_entry(instance)
        self.assertIsNone(instance._linear_precision_guard)
        self.assertNotIn("forward", self.model.__dict__)
        torch.testing.assert_close(self.model(self.input), self.reference, rtol=0, atol=0)

    def test_explicit_groups_are_rejected_by_the_autocast_backend(self):
        with self.assertRaisesRegex(ValueError, "protected substrings"):
            self.install(groups={"reduced": ["node_embedding"]})

    def test_fp32_guard_casts_half_activations_before_fp32_weights(self):
        """A protected readout can receive a Half activation from the preceding FP16 op."""
        linear = nn.Linear(4, 2)
        wrapped, _ = _fp32_forward(linear)
        output = wrapped(torch.ones(3, 4, dtype=torch.float16))
        self.assertEqual(output.dtype, torch.float32)
        self.assertEqual(output.shape, (3, 2))


class _RecordingMACE(nn.Module):
    """Enough of ``ScaleShiftMACE`` to test the multi-graph padded warm-up contract."""

    def __init__(self, nonfinite=False):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.register_buffer("atomic_numbers", torch.tensor([1, 6, 8, 14]))
        self.register_buffer("r_max", torch.tensor(4.5))
        self.heads = ["default"]
        self.nonfinite = nonfinite
        self.calls = []

    def forward(self, data, training=False, compute_force=False):
        self.calls.append({key: value.detach().clone() if isinstance(value, torch.Tensor) else value
                           for key, value in data.items()})
        energy = data["positions"].sum(dim=1) * 0.0
        if self.nonfinite:
            energy = energy + float("nan")
        return {"node_energy": energy.to(torch.float64)}


class _ScriptLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 2)

    def forward(self, x):
        return self.linear(x)


class _ScriptedReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.atomic_energies = nn.Linear(4, 1)
        self.readouts = nn.Sequential(torch.jit.script(_ScriptLinear()))

    def forward(self, x):
        return self.atomic_energies(x).sum() + self.readouts(x).sum()


class MACEWarmupTests(unittest.TestCase):
    def test_warmup_exercises_multiple_graphs_and_far_self_loops(self):
        model = _RecordingMACE()
        _warm_up(model, 0)
        data = model.calls[0]
        self.assertEqual(data["ptr"].shape, (17,))
        self.assertEqual(data["batch"].unique().numel(), 16)
        self.assertGreater(data["node_attrs"].argmax(dim=1).unique().numel(), 1)
        edge = data["edge_index"]
        loops = edge[0] == edge[1]
        self.assertTrue(bool(loops.any()))
        self.assertGreater(float(data["shifts"][loops].abs().max()), float(model.r_max) * 2.0)

    def test_warmup_rejects_nonfinite_output(self):
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            _warm_up(_RecordingMACE(nonfinite=True), 0)

    def test_runtime_fallback_restores_the_retained_reference_kernel(self):
        reference = _RecordingMACE()
        adapter = MACEAdapter(reference)
        adapter.module = _RecordingMACE()
        adapter.kernel = "cueq"
        adapter._in_use = True
        adapter._constants[(1, "cpu")] = (torch.tensor(0),)
        adapter.kernel_basis_corrections = [{"layer": 0}]

        self.assertTrue(adapter.fallback_to_reference("non-finite forces"))
        self.assertIs(adapter.module, reference)
        self.assertEqual(adapter.kernel, "e3nn")
        self.assertIn("non-finite forces", adapter.kernel_reason)
        self.assertFalse(adapter._in_use)
        self.assertEqual(adapter._constants, {})
        self.assertEqual(adapter.kernel_basis_corrections, [])
        self.assertFalse(adapter.fallback_to_reference("already on e3nn"))

    def test_scripted_protected_descendant_is_left_unwrapped(self):
        model = frozen(_ScriptedReadout())
        with patch(CUDA, return_value=True):
            guard = install_linear_precision(model, "fp16", family="mace")
        try:
            protected = guard.manifest()["groups"]["protected"]
            self.assertIn("readouts", protected)
            self.assertNotIn("readouts.0", protected)
            output = model.readouts(torch.ones(3, 4, dtype=torch.float16))
            self.assertEqual(output.dtype, torch.float32)
            self.assertEqual(output.shape, (3, 2))
        finally:
            guard.restore()


class Entry:
    """What an entry point looks like to the plan: a weakly referenceable ordinary object."""

    def __init__(self, **configuration):
        self._inference_config = resolved(**configuration)
        self._linear_precision_guard = None
        self._linear_precision_finalizer = None


class EntryLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.model = frozen(ToyMatRIS())

    def entry(self, **configuration):
        return Entry(**configuration)

    def test_an_entry_that_cannot_be_weakly_referenced_still_installs(self):
        instance = SimpleNamespace(_inference_config=resolved(linear_precision="fp16"))
        with patch(CUDA, return_value=True):
            guard = install_for_entry(instance, self.model)
        self.assertTrue(guard.active)  # SimpleNamespace has no __weakref__: closed release only
        self.assertIsNone(instance._linear_precision_finalizer)
        self.assertEqual(patched(self.model), ["interaction_block.0"])
        release_for_entry(instance)
        self.assertEqual(patched(self.model), [])

    def test_install_and_release_are_idempotent(self):
        instance = self.entry(linear_precision="fp16")
        with patch(CUDA, return_value=True):
            guard = install_for_entry(instance, self.model)
        self.assertIs(instance._linear_precision_guard, guard)
        self.assertTrue(guard.active)
        self.assertEqual(patched(self.model), ["interaction_block.0"])
        release_for_entry(instance)
        self.assertIsNone(instance._linear_precision_guard)
        self.assertEqual(patched(self.model), [])
        release_for_entry(instance)  # a second release restores nothing and raises nothing
        self.assertEqual(patched(self.model), [])

    def test_auto_reads_the_captured_union_rows(self):
        for rows, active in ((1200, False), (RECOMMENDED_MIN_UNION_ROWS, True)):
            with self.subTest(rows=rows):
                instance = self.entry(linear_precision="auto", u_step=512)
                model = frozen(ToyMACE())
                with patch(CUDA, return_value=True), patch(
                        "fastmd.accuracy.mixed_precision._family_of", return_value="mace"):
                    guard = install_for_entry(instance, model, union_rows=rows)
                try:
                    self.assertEqual(guard.active, active)
                    self.assertEqual(guard.plan.union_rows, rows)
                    self.assertEqual("" in patched(model), active)
                finally:
                    release_for_entry(instance)

    def test_capacity_u_step_is_not_a_union_row_count(self):
        """u_step is a pair-capacity tier; auto must not mistake it for captured atom rows."""
        instance = self.entry(linear_precision="auto", u_step=4096)
        model = frozen(ToyMACE())
        with patch(CUDA, return_value=True), patch(
                "fastmd.accuracy.mixed_precision._family_of", return_value="mace"):
            guard = install_for_entry(instance, model)
        self.assertFalse(guard.active)
        self.assertIsNone(guard.plan.union_rows)
        self.assertIn("union_rows", guard.plan.reason)
        release_for_entry(instance)

    def test_deprecated_capacity_rows_alias_still_supplies_the_row_count(self):
        instance = self.entry(linear_precision="auto", u_step=512)
        model = frozen(ToyMACE())
        with patch(CUDA, return_value=True), patch(
                "fastmd.accuracy.mixed_precision._family_of", return_value="mace"
        ), self.assertWarns(DeprecationWarning):
            guard = install_for_entry(instance, model, capacity_rows=4096)
        self.assertTrue(guard.active)  # the union it captures at, not the configuration default
        self.assertEqual(guard.plan.union_rows, 4096)
        release_for_entry(instance)

    def test_a_failed_constructor_restores_the_plan(self):
        instance = self.entry(linear_precision="fp16")
        with patch(CUDA, return_value=True):
            install_for_entry(instance, self.model)
        self.assertEqual(patched(self.model), ["interaction_block.0"])
        del instance  # the entry point never reached close()
        gc.collect()
        self.assertEqual(patched(self.model), [])
        self.assertFalse([name for name in vars(self.model) if name.startswith("_fastmd_layered")])


if __name__ == "__main__":
    unittest.main()
