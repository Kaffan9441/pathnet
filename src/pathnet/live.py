"""Run the model on a live stream of frames, one at a time.

During training the model sees five frames per example. Live, four of those five were already
encoded a moment ago. So each new frame goes through the image backbone once, its 256 numbers
are kept for 0.8 s, and only the small head looks at five of them together.

Three engines do the same maths: PyTorch, ONNX Runtime and TensorRT. All take the same input
and give the same output, so they can be timed and checked against each other.
"""

import json
import re
from collections import Counter, deque
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from pathnet.model import PathNet
from pathnet.preprocess import OUT_H, OUT_W
from pathnet.samples import HISTORY

ENGINES = ("pytorch", "onnxruntime", "tensorrt")


class EncoderExport(torch.nn.Module):
    """Encoder with float32 in and out, whatever precision it uses inside."""

    def __init__(self, model: PathNet):
        super().__init__()
        self.encoder = model.encoder
        self.eval()

    def forward(self, image):
        return self.encoder(image).float()


class HeadExport(torch.nn.Module):
    def __init__(self, model: PathNet):
        super().__init__()
        self.head = model.head
        self.dtype = next(model.head.parameters()).dtype
        self.eval()

    def forward(self, features, speed=None):
        paths, scores = self.head(features.to(self.dtype), speed)
        return paths, scores.softmax(dim=-1)


def pair_gap_of(config) -> int:
    """Models that compare close frame pairs have a pair_gap setting; the others do not."""
    return getattr(config, "pair_gap", 0)


def as_image(frame: np.ndarray) -> np.ndarray:
    """Cropped RGB frame or pair (H x W x 3 or 6, uint8) -> 1 x 3 or 6 x H x W, float32, still 0-255."""
    return frame.transpose(2, 0, 1)[None].astype(np.float32)


class TorchEngine:
    def __init__(self, model: PathNet, half: bool | None = None):
        self.device = next(model.parameters()).device
        half = self.device.type == "cuda" if half is None else half
        model = model.half() if half else model
        self.name = f"pytorch {'fp16' if half else 'fp32'} on {self.device.type}"
        self.encoder, self.head = EncoderExport(model).eval(), HeadExport(model).eval()

    @torch.inference_mode()
    def encode(self, frame):
        image = torch.from_numpy(as_image(frame)).to(self.device, memory_format=torch.channels_last)
        return self.encoder(image)

    @torch.inference_mode()
    def decide(self, features, speed):
        speed = None if speed is None else torch.tensor([speed], dtype=torch.float32, device=self.device)
        paths, scores = self.head(torch.stack(features, dim=1), speed)
        return paths[0].cpu().numpy(), scores[0].cpu().numpy()

    def wait(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()


def for_onnx_runtime(file: Path) -> bytes:
    """The ONNX file with its averages working in fp32. Only changes fp16 files.

    ONNX Runtime adds up everything before it divides, in the number type of the file. The first
    average here covers 64 x 128 = 8,192 numbers, their sum can pass fp16's limit of 65,504, and the
    result is infinity, then NaN. PyTorch and TensorRT don't have this problem, and the extra
    conversions slow TensorRT down, so the file itself stays as it is.
    """
    import onnx
    from onnx import TensorProto, helper

    model = onnx.load(str(file))
    if all(t.data_type != TensorProto.FLOAT16 for t in model.graph.initializer):
        return file.read_bytes()
    nodes = []
    for node in model.graph.node:
        if node.op_type != "ReduceMean":
            nodes.append(node)
            continue
        source, answer = node.input[0], node.output[0]
        node.input[0], node.output[0] = f"{source}_fp32_for_{answer}", f"{answer}_fp32"
        nodes += [helper.make_node("Cast", [source], [node.input[0]], to=TensorProto.FLOAT), node,
                  helper.make_node("Cast", [node.output[0]], [answer], to=TensorProto.FLOAT16)]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    return model.SerializeToString()


class OnnxEngine:
    def __init__(self, folder: Path, precision: str, allow_cpu: bool = False):
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()  # use the CUDA libraries that came with PyTorch
        wanted = ["CUDAExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else []
        self.encoder, self.head = (
            ort.InferenceSession(for_onnx_runtime(folder / f"{part}_{precision}.onnx"), providers=[*wanted, "CPUExecutionProvider"])
            for part in ("encoder", "head"))
        provider = self.encoder.get_providers()[0]
        if provider != "CUDAExecutionProvider" and not allow_cpu:
            raise RuntimeError("ONNX Runtime has no working CUDA support here; its CPU timing would be misleading")
        self.name = f"onnxruntime {precision} on {'cuda' if provider.startswith('CUDA') else 'cpu'}"
        self.takes_speed = len(self.head.get_inputs()) == 2

    def encode(self, frame):
        return self.encoder.run(None, {"image": as_image(frame)})[0]

    def decide(self, features, speed):
        inputs = {"features": np.stack(features, axis=1)}
        if self.takes_speed:
            inputs["speed"] = np.array([speed], dtype=np.float32)
        paths, scores = self.head.run(None, inputs)
        return paths[0], scores[0]

    def wait(self):
        pass  # run() already waits for the answer


def build_tensorrt(onnx_file: Path, engine_file: Path) -> None:
    """Compile an ONNX file for this machine's GPU. Takes a while; the result is only valid here.

    TensorRT 11 always computes in the number types written in the file ("strongly typed"), so an
    fp16 engine needs an fp16 file. engine_precision() checks that it came out that way.
    """
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_file.read_bytes()):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED  # keeps what engine_precision() reads
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT could not build {onnx_file.name}")
    engine_file.write_bytes(bytes(serialized))


def onnx_precision(files: list[Path]) -> Counter:
    """How many of the layers that do the heavy work (those with weights) use each number type."""
    import onnx

    found = Counter()
    for file in files:
        graph = onnx.load(str(file)).graph
        types = {t.name: onnx.TensorProto.DataType.Name(t.data_type) for t in graph.initializer}
        found.update({"FLOAT16": "fp16", "FLOAT": "fp32"}.get(types.get(n.input[1]), "other")
                     for n in graph.node if n.op_type in ("Conv", "Gemm", "MatMul"))
    return found


def layer_types(information: str) -> Counter:
    """Number types of the layers in TensorRT's own description of a finished engine (JSON)."""
    found = Counter()
    for layer in json.loads(information).get("Layers", []):
        if not isinstance(layer, dict):
            continue
        text = " ".join(str(v) for out in layer.get("Outputs", []) for k, v in out.items() if "type" in k.lower())
        half, full = re.search(r"half|fp16|float16", text, re.I), re.search(r"float\b|fp32|float32", text, re.I)
        if half or full:
            found["fp16" if half else "fp32"] += 1
    return found


def engine_precision(files: list[Path]) -> Counter:
    import tensorrt as trt

    found = Counter()
    for file in files:
        engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(file.read_bytes())
        found.update(layer_types(engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)))
    return found


def precision_text(found: Counter, wanted: str) -> str:
    """For the timing report: what the engine really computes in, not what it was asked for."""
    total = sum(found.values())
    if not total:
        return "not verified"
    share = found[wanted] / total
    return f"{wanted} in {found[wanted]} of {total} layers" + ("" if share >= 0.9 else ": NOT really " + wanted)


class _TensorRTNetwork:
    """One compiled network. Inputs and outputs are PyTorch tensors on the GPU, never copied."""

    def __init__(self, engine_file: Path):
        import tensorrt as trt

        self._runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self._engine = self._runtime.deserialize_cuda_engine(engine_file.read_bytes())
        self._context = self._engine.create_execution_context()
        self._context.nvtx_verbosity = trt.ProfilingVerbosity.NONE  # detailed markers would slow it down
        self.inputs, self.outputs = [], {}
        types = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            if self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append(name)
            else:
                self.outputs[name] = torch.empty(tuple(self._engine.get_tensor_shape(name)), device="cuda",
                                                 dtype=types[self._engine.get_tensor_dtype(name)])

    def __call__(self, **inputs):
        inputs = {k: v.contiguous() for k, v in inputs.items()}
        for name, tensor in (inputs | self.outputs).items():
            self._context.set_tensor_address(name, tensor.data_ptr())
        stream = torch.cuda.current_stream()
        if not self._context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT failed to run")
        stream.synchronize()  # inputs must stay alive until the GPU is done with them
        return self.outputs


class TensorRTEngine:
    def __init__(self, folder: Path, precision: str):
        self.name = f"tensorrt {precision} on cuda"
        self.encoder, self.head = (_TensorRTNetwork(folder / f"{part}_{precision}.engine") for part in ("encoder", "head"))

    def encode(self, frame):
        return self.encoder(image=torch.from_numpy(as_image(frame)).cuda())["feature"].clone()

    def decide(self, features, speed):
        inputs = {"features": torch.stack(features, dim=1)}
        if "speed" in self.head.inputs:
            inputs["speed"] = torch.tensor([speed], dtype=torch.float32, device="cuda")
        out = self.head(**inputs)
        return out["paths"][0].cpu().numpy(), out["scores"][0].cpu().numpy()

    def wait(self):
        torch.cuda.synchronize()


def make_engine(kind: str, model: PathNet, folder: Path, precision: str = "fp16", allow_cpu: bool = False):
    if kind == "pytorch":
        return TorchEngine(model, half=precision == "fp16")
    if kind == "onnxruntime":
        return OnnxEngine(folder, precision, allow_cpu)
    return TensorRTEngine(folder, precision)


class LivePredictor:
    """Feed frames in order; returns (paths K x 30 x 2, scores K) once 0.8 s (0.9 s with pairs) have been seen.

    pair_gap: for models that see each frame together with the one pair_gap frames earlier.
    Earlier frames are remembered here, so each pair still goes through the encoder only once.
    """

    def __init__(self, engine, pair_gap: int = 0):
        self.engine, self.pair_gap = engine, pair_gap
        self.reset()

    def reset(self) -> None:
        """Forget the past. Call this when the video jumps to another place."""
        self.features = deque(maxlen=max(HISTORY) + 1)
        self.crops = deque(maxlen=self.pair_gap + 1)

    def push(self, crop: np.ndarray) -> None:
        self.crops.append(crop)
        if len(self.crops) <= self.pair_gap:
            return  # nothing to pair it with yet
        image = np.concatenate([crop, self.crops[0]], axis=-1) if self.pair_gap else crop
        self.features.append(self.engine.encode(image))

    def predict(self, speed: float | None = None):
        if len(self.features) < self.features.maxlen:
            return None
        return self.engine.decide([self.features[-1 - back] for back in HISTORY], speed)


def export_onnx(model: PathNet, folder: Path) -> dict[str, Path]:
    """Write encoder and head, each as fp32 and fp16. Shapes come from the model's own config."""
    folder.mkdir(parents=True, exist_ok=True)
    files, config = {}, model.config
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    for precision in ("fp32", "fp16"):
        copy = PathNet(config, pretrained=False)
        copy.load_state_dict(state)
        copy.eval()
        if precision == "fp16":
            copy.half()
        head_inputs = [torch.zeros(1, len(HISTORY), config.feature_dim)] + ([torch.zeros(1)] if config.use_speed else [])
        jobs = {
            "encoder": (EncoderExport(copy), (torch.zeros(1, 6 if pair_gap_of(config) else 3, OUT_H, OUT_W),), ["image"], ["feature"]),
            "head": (HeadExport(copy), tuple(head_inputs), ["features", "speed"][:len(head_inputs)], ["paths", "scores"]),
        }
        for part, (module, inputs, names, outputs) in jobs.items():
            path = folder / f"{part}_{precision}.onnx"
            torch.onnx.export(module, inputs, str(path), input_names=names, output_names=outputs, opset_version=18,
                              dynamo=True, external_data=False, verbose=False)
            files[path.stem] = path
    (folder / "model.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    return files
