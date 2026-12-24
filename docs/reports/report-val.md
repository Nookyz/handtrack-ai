# mlp-20261224-220149: val

Samples: 1976

- Accuracy: **0.993**
- Macro precision / recall / F1 (classes present in this set): 0.994 / 0.993 / **0.994**
- Confidence threshold 0.70: coverage 99.9%, accuracy on accepted samples 0.993

## Per class

| class | precision | recall | F1 | support |
| --- | ---: | ---: | ---: | ---: |
| open_palm | 1.000 | 0.994 | 0.997 | 332 |
| fist | 0.971 | 1.000 | 0.985 | 364 |
| thumbs_up | 0.997 | 1.000 | 0.998 | 324 |
| peace | 1.000 | 0.969 | 0.984 | 325 |
| pointing | 0.997 | 1.000 | 0.998 | 315 |
| rock | 1.000 | 0.997 | 0.998 | 316 |

## Confusion matrix (rows: true class, columns: predicted class)

| true \ predicted | open_palm | fist | thumbs_up | peace | pointing | rock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| open_palm | 330 | 1 | 0 | 0 | 1 | 0 |
| fist | 0 | 364 | 0 | 0 | 0 | 0 |
| thumbs_up | 0 | 0 | 324 | 0 | 0 | 0 |
| peace | 0 | 10 | 0 | 315 | 0 | 0 |
| pointing | 0 | 0 | 0 | 0 | 315 | 0 |
| rock | 0 | 0 | 1 | 0 | 0 | 315 |
