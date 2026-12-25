import numpy as np
import pytest
import torch

from pathnet.live import LivePredictor, OnnxEngine, TorchEngine, export_onnx
from pathnet.model import ModelConfig, PathNet
from pathnet.preprocess import OUT_H, OUT_W
from pathnet.samples import HISTORY


def fake_model(use_speed=False):
    torch.manual_seed(0)
    model = PathNet(ModelConfig(n_paths=3, use_speed=use_speed), pretrained=False).eval()
    # A fresh network barely reacts to its input; scale it up so that mistakes would show.
    with torch.no_grad():
        model.encoder.out[1].weight.mul_(30)
        model.head.paths.weight.mul_(30)
    return model


@pytest.fixture
def video():
    return np.random.default_rng(0).integers(0, 255, (20, OUT_H, OUT_W, 3), dtype=np.uint8)


def test_live_answer_equals_the_training_time_model(video):
    model = fake_model()
    with torch.inference_mode():
        window = torch.from_numpy(np.stack([video[18 - back] for back in HISTORY]))[None]
        paths, scores = model(window)
    live = LivePredictor(TorchEngine(model, half=False))
    for n, frame in enumerate(video[:19]):
        live.push(frame)
        out = live.predict()
        assert (out is None) == (n < 16)  # needs 0.8 s of video first
    np.testing.assert_allclose(out[0], paths[0].numpy(), atol=1e-3)
    np.testing.assert_allclose(out[1], scores[0].softmax(-1).numpy(), atol=1e-4)
    live.reset()
    assert live.predict() is None


@pytest.mark.parametrize("use_speed", [False, True])
def test_exported_files_give_the_same_answer(video, tmp_path, use_speed):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    model = fake_model(use_speed)
    files = export_onnx(model, tmp_path)
    assert set(files) == {"encoder_fp32", "encoder_fp16", "head_fp32", "head_fp16"}
    assert files["encoder_fp16"].stat().st_size < 0.6 * files["encoder_fp32"].stat().st_size

    def answer(engine):
        live = LivePredictor(engine)
        for frame in video[:17]:
            live.push(frame)
        return live.predict(speed=12.0 if use_speed else None)

    reference = answer(TorchEngine(model, half=False))
    for precision, tolerance in [("fp32", 1e-3), ("fp16", 0.05)]:  # metres
        paths, scores = answer(OnnxEngine(tmp_path, precision, allow_cpu=True))
        np.testing.assert_allclose(paths, reference[0], atol=tolerance)
        np.testing.assert_allclose(scores, reference[1], atol=0.01)
