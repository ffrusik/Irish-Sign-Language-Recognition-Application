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

Leave-one-person-out, hands_body_mouth, 5 signs, train on 2 people, test on the third, one run each (no fixed seed): P00 0.960 (144/150), P01 0.907 (136/150), P02 0.987 (148/150), total 428/450 = 0.951. 15 of 22 errors are help vs how_are_you.

Leave-one-person-out, hands_body_mouth, 5 signs, train on 2 people, test on the third, seed 42: P00 0.953 (143/150), P01 0.907 (136/150), P02 0.993 (149/150), total 428/450 = 0.951. A first run without a fixed seed also gave 428/450. The pairs of signs that get confused change between runs.

Leave-one-person-out, 5 signs, train on 2 people, test on the third, seed 42, one run per person. hands: 144 / 134 / 148 of 150 (P00 / P01 / P02), total 426/450 = 0.947. hands_body: 146 / 135 / 147, total 428/450 = 0.951. hands_body_mouth: 143 / 136 / 149, total 428/450 = 0.951. The differences are within run-to-run noise. P01 is the weakest person in every feature set (0.89 to 0.91).
