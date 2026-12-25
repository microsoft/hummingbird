"""
Tests ONNX export compatibility across PyTorch versions with and without dynamo=.
"""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from hummingbird.ml import _topology
from hummingbird.ml.operator_converters import constants


class TestONNXExportCompat(unittest.TestCase):
    def _run_convert_with_fake_export(self, fake_export):
        topology = SimpleNamespace(
            topological_operator_iterator=lambda: [],
            input_container=SimpleNamespace(input_names=["input"], output_names=["output"]),
        )
        dummy_input = np.zeros((2, 4), dtype=np.float32)
        extra_config = {constants.CONTAINER: False, constants.REMAINDER_SIZE: 1}

        with patch.object(_topology, "tvm_installed", return_value=False), \
                patch.object(_topology, "Executor") as mock_executor, \
                patch.object(
                    _topology,
                    "_get_trace_input_from_test_input",
                    return_value=(dummy_input, dummy_input[:1]),
                ), \
                patch.object(_topology.torch.onnx, "export", new=fake_export), \
                patch.object(_topology.onnx, "load", return_value=object()), \
                patch.object(_topology.os, "remove"):
            mock_executor.return_value.eval.return_value = object()
            _topology.convert(topology, "onnx", dummy_input, "cpu", extra_config)

    def test_onnx_export_passes_dynamo_false_when_supported(self):
        calls = []

        def fake_export(model, args, f, dynamo=True, **kwargs):
            calls.append({"dynamo": dynamo, **kwargs})

        self._run_convert_with_fake_export(fake_export)

        self.assertEqual(len(calls), 2)
        for call_kwargs in calls:
            self.assertIs(call_kwargs["dynamo"], False)

    def test_onnx_export_omits_dynamo_when_unsupported(self):
        calls = []

        def fake_export(model, args, f, **kwargs):
            calls.append(kwargs)

        self._run_convert_with_fake_export(fake_export)

        self.assertEqual(len(calls), 2)
        for call_kwargs in calls:
            self.assertNotIn("dynamo", call_kwargs)


if __name__ == "__main__":
    unittest.main()
