"""Contrats CPU du nouvel extracteur ; aucun modèle complet exécuté."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnx import numpy_helper

import prepare_tfix_block_inputs as tfix


class TfixBlockInputsTest(unittest.TestCase):
    def test_pool_fp16_before_and_after_rgb_channel_order(self):
        raw = np.array([[[0, 65535, 32768], [32768, 0, 65535]],
                        [[65535, 32768, 0], [16384, 16384, 16384]]], dtype="<u2")
        output = tfix.pool_rgb48(raw)
        expected = []
        for c in range(3):
            codes = [float(np.float16(np.float32(raw[y, x, c]) / np.float32(65535)))
                     for y, x in ((0, 0), (0, 1), (1, 0), (1, 1))]
            expected.append(np.float16(sum(codes) * .25))
        np.testing.assert_array_equal(output[:, 0, 0], np.array(expected, dtype="<f2"))
        self.assertEqual(output.shape, (3, 1, 1))
        with self.assertRaises(ValueError):
            tfix.pool_rgb48(raw[:1])
        with self.assertRaises(ValueError):
            tfix.pool_rgb48(raw.astype(np.uint8))

    def test_window_frame_major_rgb_and_center(self):
        frames = [np.full((3, 2, 4), 10 * f, dtype="<f2") +
                  np.arange(3, dtype="<f2")[:, None, None] for f in range(7)]
        output = tfix.pack_window(frames)
        self.assertEqual(output.shape, (1, 21, 2, 4))
        self.assertTrue(output.flags.c_contiguous)
        np.testing.assert_array_equal(output[0, :, 0, 0], [10 * f + c for f in range(7) for c in range(3)])
        np.testing.assert_array_equal(output[0, 9:12], frames[3])
        with self.assertRaises(ValueError):
            tfix.pack_window(frames[:-1])

    def test_piece_contract_and_budget(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            paths = []
            for name, (role, channels) in tfix.ROLES.items():
                shape = [6, channels, 270, 480]
                src = helper.make_tensor_value_info(name, TensorProto.FLOAT16, shape)
                dst = helper.make_tensor_value_info("out", TensorProto.FLOAT16, shape)
                model = helper.make_model(helper.make_graph([helper.make_node("Identity", [name], ["out"])],
                                                             role, [src], [dst]))
                path = root / (role + ".onnx")
                onnx.save(model, path)
                paths.append(path)
            pieces = tfix.inspect_pieces(paths, 540, 960)
            self.assertEqual(tfix.disk_budget(pieces, 1), 79_315_200)
            with self.assertRaises(ValueError):
                tfix.disk_budget(pieces, 2)  # 151,28 Mio > borne 150
            self.assertLess(tfix.disk_budget(tfix.inspect_pieces(paths[1:], 540, 960), 2), tfix.MAX_BYTES)
            with self.assertRaises(ValueError):
                tfix.inspect_pieces(paths, 1080, 1920)
            with self.assertRaises(ValueError):
                tfix.inspect_pieces(paths + paths, 540, 960)

    def test_capture_source_and_promote(self):
        src = helper.make_tensor_value_info("input", TensorProto.FLOAT16, [1, 21, "height", "width"])
        dst = helper.make_tensor_value_info("output", TensorProto.FLOAT16, [1, 21, "height", "width"])
        nodes = [helper.make_node("Identity", ["input"], ["middle"]),
                 helper.make_node("Identity", ["middle"], ["output"])]
        model = helper.make_model(helper.make_graph(nodes, "source", [src], [dst]))
        self.assertEqual(tfix.inspect_source(model), "input")
        capture = tfix.capture_model(model, {"middle": [1, 21, 2, 4]})
        self.assertEqual(capture.graph.input[0].type.tensor_type.elem_type, TensorProto.FLOAT)
        self.assertEqual(capture.graph.output[0].name, "middle")
        self.assertEqual(capture.graph.output[0].type.tensor_type.elem_type, TensorProto.FLOAT)
        self.assertEqual(model.graph.output[0].name, "output")
        with self.assertRaises(ValueError):
            tfix.capture_model(model, {"absent": [1]})

    def test_piece_weight_provenance(self):
        def model(value):
            init = numpy_helper.from_array(np.array([value], dtype="<f2"), "w")
            src = helper.make_tensor_value_info("input", TensorProto.FLOAT16, [1])
            dst = helper.make_tensor_value_info("output", TensorProto.FLOAT16, [1])
            graph = helper.make_graph([helper.make_node("Add", ["input", "w"], ["output"])],
                                      "source", [src], [dst], [init])
            return helper.make_model(graph)
        source = model(.5)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "piece.onnx"
            onnx.save(model(.5), path)
            tfix.verify_piece_weights(source, [path])
            onnx.save(model(.25), path)
            with self.assertRaises(ValueError):
                tfix.verify_piece_weights(source, [path])

    def test_decoder_no_resize_and_seven_frames(self):
        command = tfix.decode_command(Path("fixture.mkv"), 7)
        vf = command[command.index("-vf") + 1]
        self.assertIn("between(n\\,7\\,13)", vf)
        self.assertIn("scale=iw:ih:", vf)
        self.assertEqual(command[command.index("-frames:v") + 1], "7")
        self.assertEqual(command[command.index("-fps_mode") + 1], "passthrough")
        self.assertEqual(command[command.index("-pix_fmt") + 1], "rgb48le")


if __name__ == "__main__":
    unittest.main()
