| Model | Val accuracy | Test accuracy | Macro F1 |
|---|---|---|---|
| custom_cnn | 84.58% | 84.50% | 84.65% |
| resnet50v2 (best) | 94.58% | 92.25% | 92.26% |

Per-class results for **resnet50v2** (test set):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| accident | 90.3% | 93.5% | 91.9% |
| dense_traffic | 96.1% | 86.5% | 91.1% |
| fire | 97.0% | 96.5% | 96.7% |
| sparse_traffic | 86.4% | 92.5% | 89.4% |