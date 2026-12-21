# PathSense speed on this laptop

CPU: 13th Gen Intel(R) Core(TM) i5-13420H  |  ONNX Runtime CPU  |  40 frames at 1280x720

| Stage | Median | 95th percentile |
|---|---|---|
| Object detection (YOLOX-s, 640x640) | 112 ms | 128 ms |
| Depth estimation (MiDaS small, 256x256) | 78 ms | 91 ms |
| Distances + tracking + zones + cue planner | 2 ms | 3 ms |
| Whole frame (both networks in parallel) | 115 ms | 131 ms |

Throughput: about **8.7 frames per second**; each spoken cue is decided about **115 ms** after the frame is captured (target: under 300 ms).
