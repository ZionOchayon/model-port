# Demo results

One `make demo` and `make verify` run: GitHub Actions run 48971206855, 2026-12-12, GitHub runner (4 vCPU, 16 GiB), smoke profile. Data: [demo/demo-2026-12-12.json](demo/demo-2026-12-12.json); drawn by `scripts/demo_charts.py`.

Checks passed: V-01, V-02, V-04, V-05, V-06, V-07a, V-14, V-16.

## Timeline

| Stage | Start min | End min | Minutes |
| --- | --- | --- | --- |
| Datasets: ingest and quality checks | 0.0 | 3.7 | 3.7 |
| image-classifier: train (own RayJob) | 3.8 | 14.1 | 10.2 |
| image-classifier: evaluation gate | 14.1 | 14.9 | 0.8 |
| image-classifier: canary, then champion | 14.9 | 26.3 | 11.4 |
| covertype-classifier: train (own RayJob) | 26.5 | 29.0 | 2.5 |
| covertype-classifier: evaluation gate | 29.0 | 30.2 | 1.2 |
| covertype-classifier: canary, then champion | 30.2 | 41.3 | 11.1 |
| Batch day: both champions | 42.1 | 43.2 | 1.1 |
| Drifted traffic, then drift check | 43.3 | 48.4 | 5.1 |

## Models

| Model | Macro F1 | Gate minimum | Train job s | Eval job s | Batch job s | Gate latency median ms | Requests | Failed | p50 ms | p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| image-classifier | 0.728 | 0.60 | 591 | 32 | 21 | 866 (batch of 256) | 4500 | 0 | 75 | 98 |
| covertype-classifier | 0.638 | 0.50 | 130 | 59 | 26 | 5 (batch of 256) | 3000 | 0 | 17 | 45 |

## F1 per class

**image-classifier**

| Class | F1 |
| --- | --- |
| AnnualCrop | 0.836 |
| Forest | 0.886 |
| HerbaceousVegetation | 0.698 |
| Highway | 0.385 |
| Industrial | 0.885 |
| Pasture | 0.686 |
| PermanentCrop | 0.563 |
| Residential | 0.863 |
| River | 0.586 |
| SeaLake | 0.894 |

**covertype-classifier**

| Class | F1 |
| --- | --- |
| Spruce/Fir | 0.791 |
| Lodgepole Pine | 0.841 |
| Ponderosa Pine | 0.701 |
| Cottonwood/Willow | 0.667 |
| Aspen | 0.286 |
| Douglas-fir | 0.429 |
| Krummholz | 0.750 |

## Drift

5 minutes of 'invert' images sent to image-classifier; warning at PSI 0.1, critical at 0.25.

| Feature | PSI |
| --- | --- |
| stat_brightness | 0.3079 |
| prediction | 0.1813 |
| confidence | 0.0153 |
| stat_contrast | 0.0000 |

| Alert | Feature | First firing (min) |
| --- | --- | --- |
| ModelDriftCritical | stat_brightness | 49.5 |
| ModelDriftWarning | prediction | 49.5 |

## Training loss

- image-classifier (loss): 1.2885, 0.8929, 0.7668, 0.8765, 0.7025, 0.6443, 0.57, 0.4543, 0.3902, 0.3509
- covertype-classifier (train-mlogloss): 0.868, 0.7278, 0.6288, 0.5561, 0.4974, 0.4463, 0.4097, 0.38, 0.3545, 0.3347, 0.3176, 0.3048, 0.2896, 0.2797, 0.2692, 0.2601, 0.2533, 0.2442, 0.2367, 0.2308, 0.2251, 0.2214, 0.2156, 0.2085, 0.203, 0.1994, 0.196, 0.1899, 0.1826, 0.177
