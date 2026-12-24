# mlp-20261224-220149: test

Samples: 1882

- Accuracy: **0.966**
- Macro precision / recall / F1 (classes present in this set): 0.969 / 0.965 / **0.965**
- Confidence threshold 0.70: coverage 94.4%, accuracy on accepted samples 0.983

## Per class

| class | precision | recall | F1 | support |
| --- | ---: | ---: | ---: | ---: |
| open_palm | 0.981 | 1.000 | 0.991 | 317 |
| fist | 0.872 | 0.997 | 0.930 | 307 |
| thumbs_up | 1.000 | 0.975 | 0.987 | 320 |
| peace | 0.975 | 1.000 | 0.988 | 316 |
| pointing | 0.996 | 0.827 | 0.904 | 307 |
| rock | 0.987 | 0.994 | 0.991 | 315 |

## Confusion matrix (rows: true class, columns: predicted class)

| true \ predicted | open_palm | fist | thumbs_up | peace | pointing | rock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| open_palm | 317 | 0 | 0 | 0 | 0 | 0 |
| fist | 1 | 306 | 0 | 0 | 0 | 0 |
| thumbs_up | 0 | 7 | 312 | 0 | 1 | 0 |
| peace | 0 | 0 | 0 | 316 | 0 | 0 |
| pointing | 5 | 36 | 0 | 8 | 254 | 4 |
| rock | 0 | 2 | 0 | 0 | 0 | 313 |
