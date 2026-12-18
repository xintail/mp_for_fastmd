"""CPU-only tests for the published mixed-precision lookup table and query helper."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


PACKAGE = Path(__file__).resolve().parents[1]
POLICY_DIR = PACKAGE / "policy"
RESULTS_DIR = PACKAGE.parent / "results" / "published"
TABLE_PATH = POLICY_DIR / "mace_mptrj_policy.json"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BUILDER = _load("mp_lookup_builder", PACKAGE / "tools" / "build_lookup_table.py")
QUERY = _load("mp_lookup_query", POLICY_DIR / "query_policy.py")


class EmbeddedPolicyTests(unittest.TestCase):
    def test_grid_parity_and_fallback(self):
        from fastmd.accuracy import recommend_config
        from fastmd.accuracy.lookup_policy import relaxation_reference

        table = QUERY.load_table(POLICY_DIR / 'mace_mptrj_1000_w1.json')
        for cell in table['cells']:
            result = recommend_config(cell['model_checkpoint'], cell['atoms_per_struct'],
                                      cell['structures'], vram_gib=cell['vram_gib'])
            expected = cell['recommendation']
            self.assertEqual(result, (expected['precision'], expected['slots'], 'exact'))
            plan = relaxation_reference(cell['model_checkpoint'], cell['atoms_per_struct'],
                                        cell['structures'], vram_gib=cell['vram_gib'])
            self.assertEqual(plan['anchors'], table['scope']['anchors'])
            self.assertEqual(plan['target_union_rows'], expected['target_union_rows'])
            self.assertEqual(plan['cell_source'], cell['source_files'])
        self.assertEqual(recommend_config('unknown', 64, 128, vram_gib=11), ('off', None, 'fallback'))
        self.assertEqual(recommend_config('mace-small', 64, 129, vram_gib=11).status, 'fallback')

    def test_relaxation_selection_before_engine_construction(self):
        from ase import Atoms
        from fastmd import InferenceConfig, MultiSystemRelaxation

        structures = [Atoms('Si64', cell=[20, 20, 20], pbc=True)] * 128
        config = InferenceConfig(linear_precision='auto')
        with patch('torch.cuda.is_available', return_value=True), \
                patch('torch.cuda.get_device_properties') as properties, \
                patch('fastmd.interfaces.multi_system_relax._SlotRelaxationEngine', side_effect=StopIteration) as engine:
            properties.return_value.total_memory = 11 * 2**30
            for requested, slots, precision, count in [(config, None, 'fp16', 12), (config, 8, 'auto', 8),
                                                        (InferenceConfig(linear_precision='off'), 8, 'off', 8)]:
                with self.assertRaises(StopIteration):
                    MultiSystemRelaxation('mace', structures, model_path='/models/mace-small.model',
                                          device='cuda:1', config=requested, slots=slots)
                self.assertEqual(engine.call_args.kwargs['config'].linear_precision, precision)
                self.assertEqual(len(engine.call_args.kwargs['slot_atoms']), count)
            properties.assert_called_once_with('cuda:1')
            self.assertEqual(config.linear_precision, 'auto')


class UpdateTests(unittest.TestCase):
    def test_grid_separates_warmup_and_deduplicates_copies(self):
        runs = [dict(ok=True, slots=16, precision=mode, precision_active=mode == 'fp16',
                     drain=False, run_s=seconds-1, total_s=seconds, per_structure_ms=seconds*10,
                     converged=converged, max_steps_hit=100-converged)
                for mode, seconds, converged in [('off', 10, 100), ('fp16', 7, 98)]]
        doc = dict(schema='t_mp_adaptive_scan/v3', gpu=dict(name='GPU', total_gib=31.47),
                   data=dict(structures=100, atoms_per_struct=64, max_steps=1000),
                   execution_options=dict(capacity_warmup=1), model=dict(family='mace', path='test.model'), runs=runs)
        with TemporaryDirectory() as folder:
            source = Path(folder)
            for name in ('original.json', 'copy.json'):
                (source / name).write_text(json.dumps(doc))
            table = BUILDER.build_table(source, grid=True)
            self.assertEqual(table['source']['result_json_count'], 1)
            self.assertEqual(table['cells'][0]['vram_id'], 'vram_24gb')
            self.assertEqual(table['cells'][0]['recommendation']['precision'], 'off')
            with self.assertRaises(ValueError):
                BUILDER.build_table(source)
            doc['execution_options']['capacity_warmup'] = 3
            (source / 'copy.json').write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                BUILDER.build_table(source, grid=True)

    def test_guarded_update(self):
        def measurement(slots, precision, seconds, converged):
            return dict(ok=True, slots=slots, precision=precision, precision_active=precision == 'fp16',
                        drain=False, run_s=seconds - 2, construct_s=2, total_s=seconds,
                        per_structure_ms=10 * seconds, rows_per_union=slots * 64,
                        converged=converged, max_steps_hit=100 - converged)

        doc = dict(schema='t_mp_adaptive_scan/v3', gpu=dict(name='Test GPU', total_gib=32),
                   data=dict(structures=100, atoms_per_struct=64), model=dict(family='mace', path='test.model'),
                   runs=[measurement(8, 'off', 10, 100), measurement(8, 'fp16', 6, 98),
                         measurement(16, 'fp16', 8, 99)])
        with TemporaryDirectory() as folder:
            source = Path(folder) / 'input.json'
            target = Path(folder) / 'table.json'
            args = ['--update', '--results', str(source), '--out', str(target)]
            source.write_text(json.dumps(doc))
            BUILDER.main(args)
            table = QUERY.load_table(target)
            selected = QUERY.recommend(table, vram_gib=32, model='test.model', atoms=64, structures=100)
            self.assertEqual((selected['precision'], selected['slots']), ('fp16', 16))
            doc['data']['atoms_per_struct'] = 32
            doc['runs'].pop()
            source.write_text(json.dumps(doc))
            BUILDER.main(args)
            self.assertEqual(BUILDER.main(args + ['--check']), 0)
            updated = QUERY.load_table(target)
            self.assertEqual(len(updated['cells']), 2)
            self.assertIn(table['cells'][0], updated['cells'])
            self.assertEqual(updated['cells'][0]['recommendation']['precision'], 'off')
            doc['runs'][0]['ok'] = False
            source.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                BUILDER.main(args)
            self.assertEqual(QUERY.load_table(target), updated)

    def test_same_vram_tier_merges_different_gpu_names(self):
        def measurement(slots, precision, seconds, converged):
            return dict(ok=True, slots=slots, precision=precision, precision_active=precision == 'fp16',
                        drain=False, run_s=seconds - 2, construct_s=2, total_s=seconds,
                        per_structure_ms=10 * seconds, rows_per_union=slots * 64,
                        converged=converged, max_steps_hit=100 - converged)

        def document(name, total_gib):
            return dict(
                schema='t_mp_adaptive_scan/v3',
                gpu=dict(name=name, total_gib=total_gib),
                data=dict(structures=100, atoms_per_struct=64, structures_requested=100),
                model=dict(family='mace', path='test.model'),
                runs=[measurement(8, 'off', 10, 100), measurement(8, 'fp16', 6, 98)],
            )

        with TemporaryDirectory() as folder:
            source = Path(folder) / 'results'
            source.mkdir()
            for index, (name, gib) in enumerate((('GPU A', 47.0), ('GPU B', 47.8))):
                (source / f'{index}.json').write_text(json.dumps(document(name, gib)))
            table = BUILDER.build_table(source)
            self.assertEqual(table['schema'], 'fastmd.mixed_precision.lookup/v2')
            self.assertEqual(list(table['vram_profiles']), ['vram_48gb'])
            self.assertEqual(len(table['cells']), 1)
            cell = table['cells'][0]
            self.assertEqual(cell['vram_id'], 'vram_48gb')
            self.assertEqual(cell['gpu_names'], ['GPU A', 'GPU B'])
            self.assertEqual(table['source']['result_json_count'], 2)
            self.assertEqual(table['source']['cell_count'], 1)


@unittest.skipUnless(len(list(RESULTS_DIR.rglob('*__fast__r1.json'))) == 80 and 'updated_keys' not in QUERY.load_table(TABLE_PATH)['source'],
                     'Requires the original 80 published snapshots and unmodified release table')
class LookupBuildTests(unittest.TestCase):
    def test_published_table_matches_raw_results(self):
        table = BUILDER.build_table(RESULTS_DIR, min_gain=0.05)
        self.assertEqual(table["source"]["result_json_count"], 80)
        self.assertEqual(table["source"]["cell_count"], 80)
        self.assertEqual(table["summary"]["overall"]["raw_fp16_end_to_end_wins"], 10)
        # With a 5% safety margin, near-ties on faster GPUs and one 2.6% win are off.
        self.assertEqual(table["summary"]["overall"]["recommended_fp16_end_to_end"], 7)
        self.assertEqual(table["summary"]["overall"]["run_only_speedup_median"], 1.494)
        self.assertTrue(table["scope"]["anchors_consistent"])
        self.assertEqual(table, __import__("json").loads(TABLE_PATH.read_text(encoding="utf-8")))

    def test_check_mode_is_deterministic(self):
        code = BUILDER.main(
            [
                "--results",
                str(RESULTS_DIR),
                "--out",
                str(TABLE_PATH),
                "--check",
            ]
        )
        self.assertEqual(code, 0)


class LookupQueryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = QUERY.load_table(TABLE_PATH)

    def test_exact_strong_fp16_win(self):
        result = QUERY.recommend(
            self.table,
            vram_gib=10.57,
            model="mace-large",
            atoms=64,
            structures=512,
        )
        self.assertEqual(result["status"], "exact")
        self.assertEqual(result["precision"], "fp16")
        self.assertEqual(result["vram_id"], "vram_11gb")
        self.assertEqual(result["slots"], 32)
        self.assertEqual(result["target_union_rows"], 2048.0)
        self.assertGreater(result["expected_speedup"], 1.3)

    def test_safety_margin_turns_near_tie_off(self):
        arguments = dict(
            table=self.table,
            vram_gib=47.37,
            model="mace-large",
            atoms=64,
            structures=512,
        )
        default = QUERY.recommend(**arguments)
        raw = QUERY.recommend(**arguments, min_gain=0.0)
        self.assertEqual(default["raw_best"]["winner"], "fp16")
        self.assertEqual(default["precision"], "off")
        self.assertEqual(raw["precision"], "fp16")

    def test_run_objective_can_differ_from_end_to_end(self):
        result = QUERY.recommend(
            self.table,
            vram_gib=94.97,
            model="mace-large",
            atoms=128,
            structures=128,
            objective="run",
        )
        self.assertEqual(result["precision"], "fp16")
        self.assertEqual(result["raw_best"]["winner"], "fp16")
        self.assertEqual(result["end_to_end_raw_winner"]["winner"], "off")
        self.assertGreater(result["expected_speedup"], 1.5)
        self.assertIn("端到端", result["reason"])

    def test_unknown_hardware_falls_back_safely(self):
        result = QUERY.recommend(
            self.table,
            gpu="NVIDIA A100",
            model="mace-large",
            atoms=64,
            structures=512,
        )
        self.assertEqual(result["status"], "fallback")
        self.assertEqual(result["precision"], "off")
        self.assertIsNone(result["slots"])
        self.assertIsNone(result["target_union_rows"])
        self.assertEqual(result["policy"], "runtime_planner")

    def test_ambiguous_gpu_model_requires_vram_tier(self):
        result = QUERY.recommend(
            self.table,
            gpu="RTX 4090",
            model="mace-large",
            atoms=64,
            structures=512,
        )
        self.assertEqual(result["status"], "fallback")
        self.assertIn("--vram", result["reason"])


if __name__ == "__main__":
    unittest.main()
