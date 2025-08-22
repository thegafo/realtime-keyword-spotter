# realtime-keyword-spotter

```
Usage: realtime-keyword-spotter <model.onnx> [options]

Options:
  --standardize         Enable standardization of MFCC features  [boolean] [default: false]
  --threshold           Detection threshold (default: 0.5)       [number]   [default: 0.5]
  --hop, -h             Hop duration in seconds (default: 0.10)  [number]   [default: 0.2]
  --device, -d          Audio input device (see `arecord -l`)    [string]
  --cooldown            Detection cooldown in milliseconds        [number]   [default: 1000]
  -h, --help            Show help                                [boolean]

```