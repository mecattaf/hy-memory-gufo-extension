"""Small independent checks for diagnostic metrics, using known vectors."""

import importlib.util
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np


SPEC = importlib.util.spec_from_file_location(
    "compare_forward", Path(__file__).parents[1] / "tools" / "compare_forward.py"
)
COMPARE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMPARE)


class ComparisonMetrics(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def stage(self, name, values, dtype="F32"):
        values = np.asarray(values, dtype=np.float32)
        rows, width = values.shape
        file = f"{name}.{dtype.lower()}"
        if dtype == "BF16":
            # Test values are exact BF16 numbers; truncation loses no bits.
            (values.view(np.uint32) >> 16).astype("<u2").tofile(self.directory / file)
        elif dtype == "U32":
            values.astype("<u4").tofile(self.directory / file)
        else:
            values.astype("<f4").tofile(self.directory / file)
        return COMPARE.RawStage(self.directory, {
            "file": file, "dtype": dtype, "rows": rows, "width": width,
        })

    def test_exact_bf16_and_f32_captures(self):
        native = self.stage("native", [[1.0, -2.0], [0.0, 0.125]], "BF16")
        teacher = self.stage("teacher", [[1.0, -2.0], [0.0, 0.125]])
        result = COMPARE.compare_values(native, teacher, logits=False)
        self.assertEqual(result["bitwise_f32_mismatches"], 0)
        self.assertEqual(result["max_abs_finite"], 0)
        self.assertEqual(result["relative_l2_finite"], 0)
        self.assertEqual(result["cosine_finite"], 1)

    def test_known_vector_metrics(self):
        native = self.stage("native", [[1.0, 3.0]], "BF16")
        teacher = self.stage("teacher", [[1.0, 2.0]])
        result = COMPARE.compare_values(native, teacher, logits=False)
        self.assertEqual(result["numeric_mismatches"], 1)
        self.assertEqual(result["max_abs_finite"], 1)
        self.assertEqual(result["mean_abs_finite"], 0.5)
        self.assertAlmostEqual(result["relative_l2_finite"], 1 / math.sqrt(5))
        self.assertAlmostEqual(result["cosine_finite"], 7 / math.sqrt(50))
        self.assertEqual(result["first_bitwise_mismatch"]["column"], 1)

    def test_last_logit_row_alignment_and_kl(self):
        native = self.stage("native", [[7.0, -7.0], [0.0, math.log(3)]])
        teacher = self.stage("teacher", [[0.0, 0.0]])
        values = COMPARE.compare_values(native, teacher, logits=True)
        self.assertEqual(values["compared_shape"], [1, 2])
        self.assertIn("last row", values["alignment"])
        result = COMPARE.compare_logits(native, teacher, 2, None)
        self.assertEqual(result["top1_equal_rows"], 0)
        self.assertEqual(result["top_k_identical_order_rows"], 0)
        self.assertEqual(result["per_row"][0]["native_top1"], 1)
        logit = float(np.float32(math.log(3)))
        expected = math.log1p(math.exp(logit)) - logit / 2 - math.log(2)
        self.assertAlmostEqual(result["mean_kl_reference_to_native_nats"], expected)

    def test_head_padding_excluded_only_from_distribution(self):
        native = self.stage("native", [[1.0, 2.0, 1000.0]])
        teacher = self.stage("teacher", [[1.0, 2.0, 0.0]])
        values = COMPARE.compare_values(native, teacher, logits=True)
        distribution = COMPARE.compare_logits(native, teacher, 2, 2)
        self.assertEqual(values["numeric_mismatches"], 1)
        self.assertEqual(distribution["padded_logits_excluded"], 1)
        self.assertEqual(distribution["mean_kl_reference_to_native_nats"], 0)
        self.assertEqual(distribution["top1_equal_rows"], 1)

    def test_integer_ids_preserve_exact_values(self):
        native = self.stage("native_ids", [[0, 127]], "U32")
        teacher = self.stage("teacher_ids", [[0, 127]])
        result = COMPARE.compare_values(native, teacher, logits=False)
        self.assertEqual(result["bitwise_f32_mismatches"], 0)

    def test_forced_decode_history_requires_identical_cache_prefix(self):
        native = {"input_ids": [5], "prompt_input_ids": [1, 2],
                  "decode_prefix_ids": [4, 5], "start_position": 3}
        teacher = dict(native)
        self.assertTrue(COMPARE.verify_forced_history(native, teacher)["matched"])
        teacher["prompt_input_ids"] = [1, 3]
        with self.assertRaisesRegex(ValueError, "prompt_input_ids"):
            COMPARE.verify_forced_history(native, teacher)
        teacher = dict(native)
        teacher.pop("decode_prefix_ids")
        with self.assertRaisesRegex(ValueError, "decode_prefix_ids"):
            COMPARE.verify_forced_history(native, teacher)
        teacher = dict(native)
        teacher["input_ids"] = [6]
        with self.assertRaisesRegex(ValueError, "captured input token"):
            COMPARE.verify_forced_history(native, teacher)

    def test_routing_weights_align_by_expert_id(self):
        native_ids = self.stage("native_ids", [[7, 2]], "U32")
        teacher_ids = self.stage("teacher_ids", [[2, 7]])
        native_weights = self.stage("native_weights", [[0.25, 0.75]])
        teacher_weights = self.stage("teacher_weights", [[0.75, 0.25]])
        def metadata(stage):
            return {"file": stage.path.name, "rows": stage.rows,
                    "width": stage.width, "dtype": stage.dtype}
        result = COMPARE.compare_routing(self.directory, self.directory, {
            "text.block.0.router.ids": metadata(native_ids),
            "text.block.0.router.weights": metadata(native_weights),
        }, {
            "text.block.0.router.ids": metadata(teacher_ids),
            "text.block.0.router.weights": metadata(teacher_weights),
        })[0]
        self.assertEqual(result["selected_expert_sets_equal_rows"], 1)
        self.assertEqual(result["selected_expert_order_equal_rows"], 0)
        self.assertEqual(result["aligned_weight_mismatches"], 0)


if __name__ == "__main__":
    unittest.main()
