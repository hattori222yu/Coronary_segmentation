# Inference benchmark
Install psutil and activate the matching model environment. Run both commands with the same input and output paths; the case manifest is shared.

```sh
python benchmark_inference.py --model nnunet --source PATH_TO_IMAGES --out PATH_TO_BENCHMARK
python benchmark_inference.py --model umamba --source PATH_TO_IMAGES --out PATH_TO_BENCHMARK
```
GPU memory is device-wide; RAM is process-tree RSS. Timing includes CLI startup and probability export. Different TTA settings preclude an architecture-only speed comparison.
