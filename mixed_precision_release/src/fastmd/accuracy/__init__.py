"""Opt-in numerical-accuracy experiments; production precision stays explicit.

The names are re-exported lazily (PEP 562, :func:`fastmd._lazy.lazy_attributes`) so
importing this package does not import the torch-using modules it re-exports.
"""
from fastmd._lazy import lazy_attributes

_EXPORTS = {
    'recommend_config': 'fastmd.accuracy.lookup_policy',
    # fastmd.accuracy.layered_precision: reversible per-group linear precision patches.
    'LayeredPrecisionInstallation': 'fastmd.accuracy.layered_precision',
    'apply_layered_precision': 'fastmd.accuracy.layered_precision',
    'discover_linear_groups': 'fastmd.accuracy.layered_precision',
    # fastmd.accuracy.mixed_precision: the public plan in front of those patches.
    'LINEAR_PRECISIONS': 'fastmd.accuracy.mixed_precision',
    'RECOMMENDED_MIN_UNION_ROWS': 'fastmd.accuracy.mixed_precision',
    'LinearPrecisionGuard': 'fastmd.accuracy.mixed_precision',
    'LinearPrecisionPlan': 'fastmd.accuracy.mixed_precision',
    'check_installable': 'fastmd.accuracy.mixed_precision',
    'discover_groups': 'fastmd.accuracy.mixed_precision',
    'install_from_config': 'fastmd.accuracy.mixed_precision',
    'install_linear_precision': 'fastmd.accuracy.mixed_precision',
    'resolve_plan': 'fastmd.accuracy.mixed_precision',
    'summary': 'fastmd.accuracy.mixed_precision',
}
__all__ = list(_EXPORTS)
__getattr__, __dir__ = lazy_attributes(__name__, _EXPORTS)
