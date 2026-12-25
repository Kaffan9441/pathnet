import json

import numpy as np
import pytest
import torch

from pathnet.live import (
    LivePredictor, OnnxEngine, TorchEngine, export_onnx, for_onnx_runtime, layer_types, onnx_precision, precision_text,
)
from pathnet.model import ModelConfig, PathNet
from pathnet.preprocess import OUT_H, OUT_W
from pathnet.samples import HISTORY


KINDS = [{}, {"use_speed": True}]
if "pair_gap" in ModelConfig.__dataclass_fields__:
    KINDS.append({"pair_gap": 2, "speed_head": True})


def fake_model(**options):
    torch.manual_seed(0)
    model = PathNet(ModelConfig(n_paths=3, **options), pretrained=False).eval()
    # A fresh network barely reacts to its input; scale it up so that mistakes would show.
    with torch.no_grad():
        model.encoder.out[1].weight.mul_(30)
        model.head.paths.weight.mul_(30)
    return model


@pytest.fixture
def video():
    return np.random.default_rng(0).integers(0, 255, (20, OUT_H, OUT_W, 3), dtype=np.uint8)


@pytest.mark.parametrize("options", KINDS[:1] + KINDS[2:])
def test_live_answer_equals_the_training_time_model(video, options):
    model, gap = fake_model(**options), options.get("pair_gap", 0)
    window = np.stack([video[18 - back] for back in HISTORY])
    if gap:
        window = np.concatenate([window, np.stack([video[18 - back - gap] for back in HISTORY])], axis=-1)
    with torch.inference_mode():
        paths, scores = model(torch.from_numpy(window)[None])
    live = LivePredictor(TorchEngine(model, half=False), gap)
    for n, frame in enumerate(video[:19]):
        live.push(frame)
        out = live.predict()
        assert (out is None) == (n < 16 + gap)  # needs 0.8 s of video first, and a partner for the oldest frame
    np.testing.assert_allclose(out[0], paths[0].numpy(), atol=1e-3)
    np.testing.assert_allclose(out[1], scores[0].softmax(-1).numpy(), atol=1e-4)
    live.reset()
    assert live.predict() is None


def test_a_frame_waits_until_it_has_a_partner():
    seen = []

    class Spy:
        def encode(self, image):
            seen.append(image[0, 0].tolist())

    live = LivePredictor(Spy(), pair_gap=2)
    for n in range(5):
        live.push(np.full((1, 1, 1), n))
    assert seen == [[2, 0], [3, 1], [4, 2]]


@pytest.mark.parametrize("options", KINDS)
def test_exported_files_give_the_same_answer(video, tmp_path, options):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    model = fake_model(**options)
    files = export_onnx(model, tmp_path)
    assert set(files) == {"encoder_fp32", "encoder_fp16", "head_fp32", "head_fp16"}
    for precision in ("fp32", "fp16"):
        found = onnx_precision([files[f"{part}_{precision}"] for part in ("encoder", "head")])
        assert set(found) == {precision} and found[precision] > 80  # every layer with weights
    assert files["encoder_fp16"].stat().st_size < 0.6 * files["encoder_fp32"].stat().st_size

    def answer(engine):
        live = LivePredictor(engine, options.get("pair_gap", 0))
        for frame in video[:19]:
            live.push(frame)
        return live.predict(speed=12.0 if "use_speed" in options else None)

    reference = answer(TorchEngine(model, half=False))
    for precision, tolerance in [("fp32", 1e-3), ("fp16", 0.05)]:  # metres
        paths, scores = answer(OnnxEngine(tmp_path, precision, allow_cpu=True))
        np.testing.assert_allclose(paths, reference[0], atol=tolerance)
        np.testing.assert_allclose(scores, reference[1], atol=0.01)


def test_precision_label_says_what_was_really_built():
    def described(kinds):
        return json.dumps({"Layers": [{"Name": "a", "Outputs": [{"Name": "x", "Format/Datatype": k}]} for k in kinds]})

    assert precision_text(layer_types(described(["Half"] * 19 + ["Float"])), "fp16") == "fp16 in 19 of 20 layers"
    assert "NOT really fp16" in precision_text(layer_types(described(["FP32 NCHW"] * 9 + ["FP16 NCHW"])), "fp16")
    assert precision_text(layer_types('{"Layers": ["only", "names"]}'), "fp16") == "not verified"


def test_onnx_runtime_averages_in_fp32(tmp_path):
    """FP16 stops at 65,504. An average adds up thousands of numbers first, and ONNX Runtime does that
    sum in FP16, so on the GPU it overflowed and every path came out as NaN."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    files = export_onnx(fake_model(pair_gap=2), tmp_path)

    def averages(model):
        casts = {n.output[0]: n.attribute[0].i for n in model.graph.node if n.op_type == "Cast"}
        return [casts.get(n.input[0]) for n in model.graph.node if n.op_type == "ReduceMean"]

    changed = onnx.load_from_string(for_onnx_runtime(files["encoder_fp16"]))
    onnx.checker.check_model(changed, full_check=True)
    assert set(averages(changed)) == {onnx.TensorProto.FLOAT}
    assert set(averages(onnx.load(files["encoder_fp16"]))) == {None}  # TensorRT gets the plain file
    assert for_onnx_runtime(files["encoder_fp32"]) == files["encoder_fp32"].read_bytes()
