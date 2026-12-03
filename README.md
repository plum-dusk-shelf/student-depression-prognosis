After random forest has been added, it appeared that one of parameters dramatically affects fitting and without it data becomes almost meaningless and progress stuck at metrics near random guesses. So now im trying to figure out how to rebuild model in order to achive valuable outcome. Check logs/logs.txt for more information on experiments.

# Student depression prognosis

[Dataset source](https://www.kaggle.com/datasets/mkhoirulmustaqim/student-depression-detection-dataset)

This prognosis based on following parametrs:
- Gender
- Age
- Economic status of family
- Romantic relationship status
- Marital status
- Living arrangement (alone or with peers)
- Semester the student is currently enrolled in
- Academic performance
- Respondents friend circle (yes/no)
- Home region

"Health condition" parametr was dropped due to identified leakage


## Classical ML model

Architecture
```
Model: NeuralNetwork(
  (stack): Sequential(
    (0): Linear(in_features=11, out_features=12, bias=True)
    (1): ReLU()
    (2): Linear(in_features=12, out_features=12, bias=True)
    (3): ReLU()
    (4): Linear(in_features=12, out_features=6, bias=True)
    (5): ReLU()
    (6): Linear(in_features=6, out_features=1, bias=True)
  )
)
```

Hyperparametrs
```
Epoches: 100
Batch size: 64
Optimizer: Adam (
Parameter Group 0
    amsgrad: False
    betas: (0.9, 0.999)
    capturable: False
    decoupled_weight_decay: False
    differentiable: False
    eps: 1e-08
    foreach: None
    fused: None
    lr: 0.001
    maximize: False
    weight_decay: 0.0001
)
Loss function: BCEWithLogitsLoss()
Device: cpu
Total time: 126.28931617736816
Avg epoch time: 1.2628931617736816
Accuracy: 63.5%
Avg loss: 0.894032
ROC AUC: 0.751603
F1: 0.458333
Shifted treshold: 0.75
Metrics after shifting treshold:
Accuracy: 73.0%, Avg loss: 0.894032, ROC AUC: 0.64, F1: 0.2
```

Outcome
```
Accuracy: 95.0%
Avg loss: 0.239004
ROC AUC: 0.97
F1: 0.89
```

Graph
![Training visualization](./logs/03-12-2026-10-07.png)

## Random Forest

Outcome
```
Forest accuracy: 0.74
Forest F1: 0.41
Forest ROC AUC: 0.75
Forest confusion matrix:
[[583  64]
 [165  81]]
```
