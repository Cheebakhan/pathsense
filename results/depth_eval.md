# Depth accuracy: MiDaS v2.1 small vs ground truth

Scene: Middlebury 2014 'Motorcycle' (741x500), 343,274 pixels with true depth (2.11 to 5.02 m).

| Measure | Result |
|---|---|
| Rank correlation (Spearman) of predicted vs true inverse depth | **0.79** |
| Median distance error, scale-only fit (1 known object) | **19.4%** |
| Median distance error, scale + shift fit (objects at several distances) | **8.2%** |
| Pixels within 10% of true distance (scale + shift) | 56% |
| Pixels within 25% of true distance (scale + shift) | 91% |

Fitted scale a = 7.45e-04 (used as PathSense's default before it sees any known object).

## Distance from known object size (pinhole model)

Motorbike detected (0.92); camera field of view 40.8 deg; assumed real height 1.10 m.

| | Distance |
|---|---|
| PathSense estimate (size) | 2.83 m |
| Ground truth (median over the object) | 2.38 m |
| Error | 19% |

With the wrong field of view (70 deg instead of 41) the same estimate would be 1.51 m: calibrating the camera (key K) matters.
