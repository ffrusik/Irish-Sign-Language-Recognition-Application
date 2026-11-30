GRU (hands_body_mouth), held-out session S3 (30 examples), 5 runs:
accuracy 1.00 in all 5 runs (30/30); final test loss 0.006–0.009 (epoch 90).

## Baseline (simple model), each session held out in turn

| Test session | Accuracy                                 |
| ------------ | ---------------------------------------- |
| S1           | 1.00                                     |
| S2           | 0.97 (1 of 30: hello predicted as sorry) |
| S3           | 1.00                                     |

## Feature-group ablation (logistic regression on flattened 30-frame sequences (scikit-learn), features standardised using training sessions only. Accuracy is the mean over three runs, each holding out one whole session (30 test examples each). Same camera for all sessions.)

| Features            | Accuracy |
| ------------------- | -------- |
| hands only          | 1.00     |
| body only           | 0.72     |
| face only           | 0.71     |
| hands + body        | 1.00     |
| hands + body + face | 0.99     |
