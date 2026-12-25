GPU: NVIDIA GeForce RTX 3060 Ti. Milliseconds per frame (median unless p99), one frame at a time.

| engine | decode | crop | encode | decide | draw | model_only | total_median | total_p99 | fps_median | furthest_from_pytorch_fp32_m | computes_in |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pytorch fp32 | 5.81 | 0.48 | 9.14 | 0.72 | 1.63 | 9.86 | 17.88 | 26.85 | 55.9 | 0.0 | fp32 in 89 of 89 layers |
| pytorch fp16 | 5.85 | 0.48 | 9.96 | 0.79 | 1.68 | 10.76 | 18.9 | 27.83 | 52.9 | 0.167 | fp16 in 89 of 89 layers |
| onnxruntime fp32 | 5.76 | 0.47 | 6.11 | 0.6 | 1.58 | 6.72 | 14.65 | 23.56 | 68.3 | 0.0523 | fp32 in 88 of 88 layers |
| onnxruntime fp16 | 5.74 | 0.47 | 6.18 | 0.59 | 1.59 | 6.77 | 14.84 | 23.77 | 67.4 | 0.1617 | fp16 in 88 of 88 layers |
| tensorrt fp32 | 5.79 | 0.48 | 4.29 | 0.47 | 1.57 | 4.76 | 12.61 | 21.62 | 79.3 | 0.0854 | fp32 in 301 of 301 layers |
| tensorrt fp16 | 5.79 | 0.48 | 3.74 | 0.45 | 1.61 | 4.18 | 12.43 | 21.24 | 80.5 | 0.1809 | fp16 in 217 of 221 layers |

Plain PyTorch fits in 50 ms per frame (p99 26.85 ms), so another engine is not needed for real time; it only leaves more room.
