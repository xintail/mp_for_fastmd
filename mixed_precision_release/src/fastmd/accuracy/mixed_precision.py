"""Opt-in reduced precision for the frozen compute of a known model family.

This module turns a requested precision name (``InferenceConfig(linear_precision=...)``)
into a validated, reversible plan for a known model family, installs it, and reports what
it did. Two backends exist, because the measured evidence is family-specific:

``patch`` (MatRIS, CHGNet, ORB)
    A per-layer replacement of selected ``nn.Linear.forward`` calls, installed through
    :mod:`fastmd.accuracy.layered_precision`. No process precision flag changes and nothing
    runs under ``torch.amp.autocast``: the fused Triton kernels of this package bail out
    while autocast is active (``torch.is_autocast_enabled``, see
    ``engine.kernels.triton_row_gemm``, ``engine.kernels.triton_wide_gemm``,
    ``models.matris.op.triton_edge_ffn``), so autocast would *disable* the launch-bound
    path instead of accelerating it. A per-layer plan does not: it sets an instance
    ``forward``, which ``models.matris.functions._unhooked`` reports as routed-around, so
    the wide-GEMM dispatch hands the call to the patched module.

``autocast`` (MACE)
    The plan of record measured on MACE-small: ``torch.autocast(cuda, fp16)`` around the
    model's own forward, with the two summing modules (``atomic_energies`` and
    ``readouts``) wrapped in ``autocast(enabled=False)`` and any floating inputs cast back
    to the protected module's weight dtype. MACE's linear layers are
    ``o3.Linear`` / cuequivariance contractions, not ``nn.Linear``, so the patch backend
    cannot describe them at all; it also has no fused kernels of this package to lose.
    This is the arrangement measured in the early layered-precision experiments; the
    retained evidence and numbers are summarized in
    ``mytest/docs/混合精度端到端优化说明.md`` §1.4.

Measured contract (RTX 4060 Laptop, **MACE-small** + cuEquivariance, 8 structures x 1000
atoms; summarized in ``mytest/docs/混合精度端到端优化说明.md`` §1.4): layered FP16 --
``autocast`` plus the two protected summing modules -- reaches 1.82x while the energy
bias stays at -0.10 meV/atom
(the repo's ``ieee`` tolerance is 1e-4 eV/atom) and the force RMSE is 7.8e-4 eV/A (the
``tf32`` gate, not the ``ieee`` one). Without the protection the same speedup costs 27x
the tolerance. The speedup only exists above a crossover: the launch-bound regime is
*slower* in FP16 (0.85-0.94x up to ~1200 union rows) and the reduced GEMM only pays once
the union carries more atoms than ~2000-2500 rows. Because of that, ``auto`` refuses to
switch on unless the caller supplies the real atom-row count captured by one union and it
reaches the crossover. ``CapacityConfig.u_step`` is a pair-capacity tier and is never
used as a substitute. The explicit ``fp16``/``bf16`` names always install so that the
trade can be measured rather than guessed.

The ``patch`` backend's accuracy contract is *not* separately measured: those three
families have automatic group discovery, but no reduced-precision numbers were taken on
them. Treat them as untested wiring -- measure before quoting any number; ``auto`` is
therefore limited to MACE, while ``fp16``/``bf16`` remain available explicitly.

Use :func:`fastmd.precision.oracle_report` with ``precision_force_rmse_tolerance`` to
record both gates, and treat this as a *simulation* speed knob, not a way to publish
energies.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MethodType
from typing import Any
import warnings
import weakref

import torch
from torch import nn

from fastmd.config import ConfigurationWarning
from fastmd.accuracy.layered_precision import LayeredPrecisionInstallation
from fastmd.accuracy.layered_precision import _dtype
from fastmd.accuracy.layered_precision import apply_layered_precision
from fastmd.accuracy.layered_precision import discover_linear_groups

#: Accepted ``InferenceConfig.linear_precision`` values.
LINEAR_PRECISIONS = ("off", "fp32", "bf16", "fp16", "auto")
#: The reduced name ``auto`` selects (measured on MACE: FP16).
_AUTOMATIC = "fp16"
#: Group plans per family, as ``group -> precision``. ``protected`` stays FP32 always.
#: MACE is a single ``reduced`` group: its compute is not addressable per ``nn.Linear``.
_FAMILY_PLANS = {
    "mace": {"reduced": "fp16", "protected": "fp32"},
    "matris": {"interaction": "fp16", "protected": "fp32"},
    "chgnet": {"atom_message": "fp16", "bond_message": "fp16", "angle_message": "fp16",
               "protected": "fp32"},
    "orb": {"edge_message": "fp16", "node_message": "fp16", "attention": "fp16",
            "protected": "fp32"},
}
#: Families for which an automatic crossover decision has been measured. Explicit
#: ``fp16``/``bf16`` requests remain available for every family with a plan, but ``auto``
#: must not silently enable an unmeasured backend merely because a row count is large.
_AUTO_MEASURED_FAMILIES = frozenset({"mace"})
#: How a family's plan is executed. Omitted means ``patch``.
_FAMILY_BACKENDS = {"mace": "autocast"}
#: The modules an ``autocast`` family keeps in FP32, by module-name substring. These are the
#: two long sums: the reference energies and the hidden->1 readout (see
#: ``mytest/docs/混合精度端到端优化说明.md`` §1.4).
_FAMILY_PROTECTED = {"mace": ("atomic_energies", "readouts")}
#: Union rows per evaluation below which a reduced plan is slower than FP32 on the
#: measured RTX 4060 Laptop / MACE-small pair. ``auto`` reads it, explicit plans ignore it.
RECOMMENDED_MIN_UNION_ROWS = 2000


def _family_of(model: nn.Module) -> str | None:
    """The group-plan family of ``model``, or None when no plan is known for it."""
    if hasattr(model, "interaction_block"):
        return "matris"
    names = {type(module).__module__ for module in model.modules() if type(module) is not nn.Linear}
    for family, marker in (("mace", "mace"), ("chgnet", "chgnet"), ("orb", "orb_models")):
        if any(marker in name for name in names):
            return family
    return None


def _backend_of(family: str | None) -> str:
    return _FAMILY_BACKENDS.get(family or "", "patch")


def _union_rows_arg(union_rows: int | None, capacity_rows: int | None) -> int | None:
    """Resolve the real union atom-row count, keeping the old keyword as an alias.

    ``CapacityConfig.u_step`` is a pair-capacity tier in pairs, not a number of atoms in a
    union.  Callers that need ``auto`` therefore have to supply the row count they will
    actually capture; there is no safe fallback to a configuration field.
    """
    if capacity_rows is not None:
        warnings.warn(
            "capacity_rows is deprecated; pass union_rows (the actual number of atom rows captured "
            "by one union)",
            DeprecationWarning,
            stacklevel=3,
        )
        if union_rows is not None and union_rows != capacity_rows:
            raise ValueError("union_rows and the deprecated capacity_rows disagree")
        union_rows = capacity_rows
    if union_rows is not None and (
            isinstance(union_rows, bool) or not isinstance(union_rows, int) or union_rows < 0):
        raise ValueError("union_rows must be None or a nonnegative integer")
    return union_rows


@dataclass(frozen=True)
class LinearPrecisionPlan:
    """A resolved decision: what to install, and why it was or was not installed."""

    requested: str
    chosen: str
    family: str | None
    groups: Mapping[str, str]
    installed: bool
    reason: str
    min_union_rows: int | None = None
    union_rows: int | None = None

    def as_dict(self) -> dict[str, Any]:
        """JSON-safe record for ``config_summary`` and experiment logs."""
        return {"requested": self.requested, "chosen": self.chosen, "family": self.family,
                "backend": _backend_of(self.family), "groups": dict(self.groups),
                "installed": self.installed, "reason": self.reason,
                "min_union_rows": self.min_union_rows, "union_rows": self.union_rows}


def resolve_plan(model: nn.Module, requested: str | None, *, union_rows: int | None = None,
                 min_union_rows: int = RECOMMENDED_MIN_UNION_ROWS,
                 family: str | None = None,
                 capacity_rows: int | None = None) -> LinearPrecisionPlan:
    """Decide a plan for ``model`` without touching it.

    ``requested`` is one of :data:`LINEAR_PRECISIONS` (None means ``off``). ``auto``
    keeps FP32 unless ``union_rows`` (the actual atom-row count the caller will capture in
    one union) reaches ``min_union_rows``: below it, the measurement says the reduced plan
    is slower.  A missing row count is also FP32: ``CapacityConfig.u_step`` counts
    undirected pairs and cannot be substituted for union atom rows.
    Explicit ``fp16``/``bf16`` always plan an install -- a caller asking for a precision
    wants the trade, and the plan's ``reason`` records the crossover it ignores.
    """
    union_rows = _union_rows_arg(union_rows, capacity_rows)
    if (isinstance(min_union_rows, bool) or not isinstance(min_union_rows, int)
            or min_union_rows < 0):
        raise ValueError("min_union_rows must be a nonnegative integer")
    name = "off" if requested is None else str(requested).strip().lower()
    if name not in LINEAR_PRECISIONS:
        raised = ValueError(f"linear_precision must be one of {LINEAR_PRECISIONS}, got {requested!r}")
        raise raised
    family = family or _family_of(model)
    if name in {"off", "fp32"}:
        return LinearPrecisionPlan(name, "fp32", family, {}, False,
                                   "requested fp32: no compute is changed", None, union_rows)
    if family is None or family not in _FAMILY_PLANS:
        return LinearPrecisionPlan(name, "fp32", None, {}, False,
                                   "no reduced-precision group plan for this model family", None, union_rows)
    if not torch.cuda.is_available():
        return LinearPrecisionPlan(name, "fp32", family, {}, False,
                                   "reduced precision needs CUDA", None, union_rows)
    plan = dict(_FAMILY_PLANS[family])
    if name == "auto":
        if family not in _AUTO_MEASURED_FAMILIES:
            return LinearPrecisionPlan(
                name, "fp32", family, plan, False,
                f"auto has no measured crossover for family {family!r}; use explicit fp16/bf16 after measuring",
                min_union_rows, union_rows,
            )
        if union_rows is None:
            return LinearPrecisionPlan(name, "fp32", family, plan, False,
                                       "auto needs the actual union_rows to compare with the crossover",
                                       min_union_rows, None)
        if union_rows < min_union_rows:
            return LinearPrecisionPlan(name, "fp32", family, plan, False,
                                       f"auto stays FP32: union_rows={union_rows} is below the "
                                       f"{min_union_rows}-row crossover, where reduced precision is slower",
                                       min_union_rows, union_rows)
        chosen = _AUTOMATIC
    else:
        chosen = name
    groups = {group: (chosen if precision != "fp32" else "fp32") for group, precision in plan.items()}
    return LinearPrecisionPlan(name, chosen, family, groups, True,
                               f"{chosen} compute in {len(groups) - 1} group(s); protected stays FP32",
                               min_union_rows if name == "auto" else None, union_rows)


def check_installable(model: nn.Module) -> None:
    """Reject models a reduced plan cannot describe, before any forward is replaced.

    Two upstream switches mean the caller asked for the wrong knob: ``use_fp16`` (MatRIS's
    own autocast path) nests a second precision context under the plan, and a
    ``torch.compile``'d or externally patched module has a forward this package will not
    replace.
    """
    autocast_models = [name for name, module in model.named_modules() if getattr(module, "use_fp16", False)]
    if autocast_models:
        raise ValueError(
            "linear_precision cannot be combined with the model's own autocast path "
            f"(use_fp16=True on {autocast_models[:3]}): rebuild the model with use_fp16=False. "
            "Autocast disables the fused kernels (torch.is_autocast_enabled guards), which is "
            "the opposite of the launch-bound optimization; the per-layer plan replaces it.")
    if torch.is_autocast_enabled() or torch.is_autocast_enabled("cpu"):
        raise RuntimeError("install linear_precision outside torch.amp.autocast")
    compiled = [name for name, module in model.named_modules()
                if getattr(module, "_compiled_call_impl", None) is not None or hasattr(module, "_orig_mod")]
    if compiled:
        # Compilation/capture must come AFTER installation (a compiled forward is not replaced).
        raise ValueError(
            "linear_precision must be installed before torch.compile, but the model was loaded compiled "
            f"({compiled[:3]}): load it with enable_compile=False, or drop linear_precision")
    for name in ("_fastmd_projection_weights", "_fastmd_operator_backend"):
        holders = [path for path, module in model.named_modules() if hasattr(module, name)]
        if holders:
            raise ValueError(
                f"linear_precision cannot be installed over the operator rewrites ({name} on "
                f"{holders[:3]}): load the model without them, or drop linear_precision")


class AutocastLinearPrecision:
    """An installed ``autocast``-backend plan (MACE): a reduced forward plus FP32 guards.

    The model's own ``forward`` runs under ``torch.autocast(cuda, dtype)`` and every module
    whose path contains one of ``protected`` runs under ``autocast(enabled=False)``. Nothing
    is cast in place: the frozen weights stay FP32, so ``state_dict`` is unchanged.

    Lifecycle: install on a frozen ``eval()`` model on its final device, before any CUDA
    graph capture; ``restore`` is idempotent and must run after every runner that captured
    this forward is destroyed.
    """

    _OWNER = "_fastmd_autocast_precision_owner"
    _FORWARD = "_fastmd_autocast_precision_forward"

    def __init__(self, model: nn.Module, precision: torch.dtype,
                 protected: Sequence[str], *, family: str | None = None) -> None:
        self.model = model
        self.precision = precision
        self.family = family
        self.protected = tuple(protected)
        self._active = False
        self._saved: list[tuple[nn.Module, Any]] = []
        self._guarded: list[str] = []
        if hasattr(model, self._OWNER):
            raise RuntimeError("this model already has an autocast precision plan")
        if any(module.training for module in model.modules()):
            raise ValueError("module is training; call eval() before installation")
        if any(parameter.requires_grad for parameter in model.parameters()):
            raise ValueError("a precision plan is inference-only; freeze model parameters before installation")
        for name, module in model.named_modules():
            if name and any(marker in name for marker in self.protected):
                # A ScriptModule binds forward as a ScriptMethod; wrapping it like a Python
                # method adds an extra ``self`` argument. The enclosing protected Python
                # module already disables autocast for its whole subtree.
                if isinstance(module, torch.jit.ScriptModule):
                    continue
                if not callable(getattr(module, "forward", None)):
                    continue
                self._guarded.append(name)
        total = sum(1 for _ in model.named_modules())

        saved_root = model.__dict__.get("forward")
        original = (getattr(saved_root, "__func__", saved_root)
                    if saved_root is not None else type(model).forward)
        installed: list[tuple[nn.Module, Any]] = []
        try:
            setattr(model, self._OWNER, self)
            self._active = True
            for name, module in model.named_modules():
                if name not in self._guarded:
                    continue
                guard_forward, saved = _fp32_forward(module)
                installed.append((module, saved))
                module.forward = guard_forward
            # Restore what the instance actually had: ``saved_root`` is None when the model
            # only defines ``forward`` on its class (every upstream module), and putting the
            # unbound function back in the instance ``__dict__`` would shadow the binding.
            installed.append((model, saved_root))
            model.forward = MethodType(_reduced_forward(original, precision), model)
        except BaseException:
            self._restore(installed)
            raise
        self._saved = installed
        self._total_modules = total

    @property
    def active(self) -> bool:
        return self._active

    def validate(self) -> None:
        """Check frozen state outside compiled/captured work; never call per step."""
        if not self._active:
            raise RuntimeError("the precision plan has been restored")
        if any(module.training for module in self.model.modules()):
            raise RuntimeError("the installed inference model was switched to training")
        if any(parameter.requires_grad for parameter in self.model.parameters()):
            raise RuntimeError("the installed inference model was unfrozen")

    def restore(self) -> None:
        """Restore the original forwards; caller must first destroy captured runners."""
        if not self._active:
            return
        self._restore(self._saved)
        self._saved = []

    def _restore(self, installed: Sequence[tuple[nn.Module, Any]]) -> None:
        for module, saved in reversed(list(installed)):
            if saved is None:
                module.__dict__.pop("forward", None)
            else:
                module.forward = saved
        self.model.__dict__.pop(self._OWNER, None)
        self._active = False

    def manifest(self) -> dict[str, Any]:
        """JSON-safe plan and structural coverage, without GPU synchronization."""
        return {
            "schema": "fastmd.autocast_precision/1", "family": self.family, "backend": "autocast",
            "active": self._active,
            "group_precisions": {"reduced": str(self.precision).removeprefix("torch."),
                                 "protected": "float32"},
            "groups": {"reduced": [], "protected": list(self._guarded)},
            "protected_substrings": list(self.protected),
            "coverage": {"modules": self._total_modules, "protected_modules": len(self._guarded),
                         "patched_linear_modules": 0,
                         "meaning": "structural counts; the reduced group is the whole forward"},
            "cached_weight_bytes": 0, "checkpoint_tensors_changed": False,
            "accumulator_precision": "torch autocast policy; FP32 master weights",
            "backward": "autograd through autocast",
        }

    def __enter__(self) -> "AutocastLinearPrecision":
        self.validate()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.restore()

    def __repr__(self) -> str:
        return (f"AutocastLinearPrecision(precision={str(self.precision).removeprefix('torch.')!r}, "
                f"protected={len(self._guarded)}, active={self.active})")


def _cast_floating(value: Any, dtype: torch.dtype) -> Any:
    """Cast floating tensors in a module call to the protected module's weight dtype.

    An upstream op running under ``autocast(fp16)`` can hand a Half activation to a
    protected readout/reference block.  Disabling autocast inside that block suppresses
    PyTorch's automatic operand cast, so Half input + FP32 weights fails with
    ``expected scalar type Half but found Float``.  Preserve non-tensors and recursive
    containers while bringing floating tensors back to the module's master dtype.
    """
    if isinstance(value, torch.Tensor):
        return value.to(dtype=dtype) if value.is_floating_point() and value.dtype != dtype else value
    if isinstance(value, tuple):
        items = tuple(_cast_floating(item, dtype) for item in value)
        return type(value)(*items) if hasattr(value, "_fields") else items
    if isinstance(value, list):
        return [_cast_floating(item, dtype) for item in value]
    if isinstance(value, dict):
        return {key: _cast_floating(item, dtype) for key, item in value.items()}
    return value


def _fp32_forward(module: nn.Module) -> tuple[Any, Any]:
    """A bound ``forward`` of ``module`` that runs its original under ``autocast(enabled=False)``.

    Returns the replacement and what to restore: the instance's own ``forward`` when it had
    one, else None (the class attribute is then simply un-shadowed again).
    """
    saved = module.__dict__.get("forward")
    inner = saved if saved is not None else type(module).forward
    dtype = next((parameter.dtype for parameter in module.parameters()
                  if parameter.is_floating_point()), torch.float32)

    def forward(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
        with torch.autocast(device_type="cuda", enabled=False):
            return inner(self, *_cast_floating(args, dtype), **_cast_floating(kwargs, dtype))

    return MethodType(forward, module), saved


def _reduced_forward(original: Any, precision: torch.dtype) -> Any:
    """A bound ``forward`` that runs ``original`` under ``autocast(cuda, precision)``."""
    def forward(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
        with torch.autocast(device_type="cuda", dtype=precision):
            return original(self, *args, **kwargs)

    return forward


class LinearPrecisionGuard:
    """An installed plan plus the decision that produced it.

    ``restore`` is idempotent and must run after every runner/captured graph that
    references the plan is destroyed (the installation's own lifecycle contract).
    """

    def __init__(self, plan: LinearPrecisionPlan,
                 installation: LayeredPrecisionInstallation | AutocastLinearPrecision | None = None) -> None:
        self.plan = plan
        self.installation = installation
        self._restored = False

    @property
    def active(self) -> bool:
        return self.installation is not None and not self._restored and self.installation.active

    def validate(self) -> None:
        """Check the frozen weights are unchanged; outside compiled/captured work."""
        if self.installation is not None and not self._restored:
            self.installation.validate()

    def restore(self) -> None:
        if self.installation is not None and not self._restored:
            self.installation.restore()
        self._restored = True

    def manifest(self) -> dict[str, Any]:
        """The plan, its reason, and the installation's structural coverage.

        ``group_precisions`` is the decision (``group -> dtype``); ``groups`` is what was
        actually selected (``group -> module paths``), and ``coverage`` counts it. The two
        are kept apart on purpose: a family plan can be installed with nothing to patch,
        and a reader must be able to tell that from the record instead of trusting the
        request. After ``restore`` the manifest still describes what was installed, with
        ``active`` false.
        """
        record = self.plan.as_dict()
        record["group_precisions"] = record.pop("groups")
        if self.installation is None:
            record.update({"groups": {}, "coverage": None, "cached_weight_bytes": 0,
                           "checkpoint_tensors_changed": False, "active": False})
            return record
        installed = self.installation.manifest()
        record.update({
            "groups": {group: list(names) for group, names in installed["groups"].items()},
            "coverage": installed["coverage"],
            "cached_weight_bytes": installed["cached_weight_bytes"],
            "checkpoint_tensors_changed": installed["checkpoint_tensors_changed"],
            "active": self.active})
        if "protected_substrings" in installed:
            # The autocast backend protects by name substring; a reader must see which, or
            # the record cannot explain why those modules stayed FP32.
            record["protected_substrings"] = list(installed["protected_substrings"])
        return record

    def __enter__(self) -> "LinearPrecisionGuard":
        self.validate()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.restore()

    def __repr__(self) -> str:
        return (f"LinearPrecisionGuard(chosen={self.plan.chosen!r}, family={self.plan.family!r}, "
                f"active={self.active})")


def install_linear_precision(model: nn.Module, requested: str | None, *, union_rows: int | None = None,
                             min_union_rows: int = RECOMMENDED_MIN_UNION_ROWS, family: str | None = None,
                             groups: Mapping[str, Sequence[str]] | None = None,
                             capacity_rows: int | None = None) -> LinearPrecisionGuard:
    """Resolve and install a plan; an FP32 decision installs nothing and stays a no-op.

    Call this on a frozen FP32 ``eval()`` model on its final device, before
    ``torch.compile`` and before any CUDA graph capture. ``groups`` supplies explicit
    module-path lists for a model whose family this package cannot classify; those always
    use the ``patch`` backend.
    """
    plan = resolve_plan(model, requested, union_rows=union_rows, capacity_rows=capacity_rows,
                        min_union_rows=min_union_rows, family=family)
    if not plan.installed and groups is not None:
        # Explicit groups are the documented escape hatch for an unclassified model: the
        # caller has already named the modules, so the family table has nothing to add.
        if plan.chosen not in {"fp16", "bf16"}:
            return LinearPrecisionGuard(plan)
        if not torch.cuda.is_available():
            return LinearPrecisionGuard(plan)
        plan = replace(plan, installed=True, family=plan.family,
                       groups={name: plan.chosen for name in groups},
                       reason=f"{plan.chosen} compute in {len(groups)} explicit group(s)")
    if not plan.installed:
        return LinearPrecisionGuard(plan)
    check_installable(model)
    backend = _backend_of(plan.family)
    if backend == "autocast":
        if groups is not None:
            raise ValueError("explicit groups select nn.Linear modules; the autocast backend "
                             "takes protected substrings instead -- pass family='mace' or use a "
                             "family with the patch backend")
        installation = AutocastLinearPrecision(model, _dtype(plan.chosen),
                                               _FAMILY_PROTECTED[plan.family], family=plan.family)
    else:
        installation = apply_layered_precision(model, plan.groups,
                                               family=None if groups is not None else plan.family,
                                               groups=groups)
    return LinearPrecisionGuard(plan, installation)


def install_from_config(model: nn.Module, resolved: Any) -> LinearPrecisionGuard:
    """``install_linear_precision`` driven by a ``ResolvedConfig``.

    A resolved configuration does not carry the number of atom rows in a captured union;
    its ``capacity.u_step`` is a pair-capacity tier.  ``auto`` therefore stays FP32 here.
    Callers that capture unions use :func:`install_for_entry` with their actual row count.
    """
    return install_linear_precision(
        model, getattr(resolved, "linear_precision", "off"),
        union_rows=None,
        min_union_rows=int(getattr(resolved, "linear_precision_min_union_rows", RECOMMENDED_MIN_UNION_ROWS)),
    )


def _resolved_of(instance: Any) -> Any:
    """The entry point's resolved config (``_inference_config``, else the runtime's ``_config``)."""
    return getattr(instance, "_inference_config", None) or getattr(instance, "_config", None)


def install_for_entry(instance: Any, model: nn.Module, *, union_rows: int | None = None,
                      capacity_rows: int | None = None) -> LinearPrecisionGuard:
    """Install an entry point's plan from its resolved config and record it on the instance.

    Call once, on the frozen ``eval()`` model on its final device and before the instance
    builds a runner or captures a graph. ``union_rows`` is the actual number of atom rows
    captured by one union; it is required for ``linear_precision='auto'``. A caller that
    does not know it leaves ``auto`` at FP32. ``capacity_rows`` is a deprecated alias.

    The plan is released by :func:`release_for_entry` (the entry point's ``close``) *and*,
    for an instance that is garbage-collected without ever closing -- a constructor that
    raises after this point -- by a weak-reference finaliser. Objects that cannot be weakly
    referenced (``__slots__`` without ``__weakref__``) fall back to ``close`` only; every
    entry point in :mod:`fastmd.interfaces` is an ordinary class and so is covered.
    """
    resolved = _resolved_of(instance)
    guard = install_linear_precision(
        model, getattr(resolved, "linear_precision", "off"),
        union_rows=union_rows, capacity_rows=capacity_rows,
        min_union_rows=int(getattr(resolved, "linear_precision_min_union_rows", RECOMMENDED_MIN_UNION_ROWS)))
    instance._linear_precision_guard = guard
    instance._linear_precision_finalizer = None
    if guard.active:
        try:
            instance._linear_precision_finalizer = weakref.finalize(instance, guard.restore)
        except TypeError:  # not weakly referenceable: close() stays the only release
            instance._linear_precision_finalizer = None
    manifest = guard.manifest() if guard.active else None
    coverage = manifest["coverage"] if manifest is not None else None
    if coverage is not None:
        if manifest.get("backend") == "autocast" and not coverage.get("protected_modules"):
            warnings.warn(
                f"linear_precision={guard.plan.requested!r} installed the autocast backend on a "
                f"{guard.plan.family!r} model, but matched no FP32-protected modules; verify the "
                "model's summing/readout module names before using reduced precision.",
                ConfigurationWarning, stacklevel=3)
        elif (manifest.get("backend") != "autocast"
              and not coverage.get("patched_linear_modules")):
            # A patch-family plan whose candidates are all custom/protected modules changed nothing.
            warnings.warn(
                f"linear_precision={guard.plan.requested!r} changed no module of this "
                f"{guard.plan.family!r} model; the plan is a no-op. Check "
                "fastmd.accuracy.mixed_precision.discover_groups(model) for the classified sites.",
                ConfigurationWarning, stacklevel=3)
    return guard


def release_for_entry(instance: Any) -> None:
    """Restore an entry point's plan; call after its runners and captured graphs are gone.

    Idempotent: the finaliser installed by :func:`install_for_entry` is detached first, so an entry point
    that closes and is then finalised restores nothing twice.
    """
    finalizer = getattr(instance, "_linear_precision_finalizer", None)
    instance._linear_precision_finalizer = None
    if finalizer is not None:
        finalizer.detach()
    guard = getattr(instance, "_linear_precision_guard", None)
    instance._linear_precision_guard = None
    if guard is not None:
        guard.restore()


def summary(guard: LinearPrecisionGuard | None) -> dict[str, Any]:
    """The guard's manifest, or a record saying no plan was installed."""
    if guard is None:
        return {"requested": "off", "chosen": "fp32", "installed": False, "active": False,
                "reason": "no entry point installed a plan"}
    return {**guard.manifest()}


def discover_groups(model: nn.Module, family: str | None = None) -> dict[str, list[str]]:
    """The modules a plan would split, by group (for inspection and tests).

    For an ``autocast`` family this lists the modules that stay FP32 (by the substrings the
    plan protects); its ``reduced`` group is the whole forward, so it names no module.
    """
    family = family or _family_of(model)
    if _backend_of(family) == "autocast":
        markers = _FAMILY_PROTECTED[family]
        protected = [name for name, _ in model.named_modules()
                     if name and any(marker in name for marker in markers)]
        return {"reduced": [], "protected": protected}
    return discover_linear_groups(model, family=family)
