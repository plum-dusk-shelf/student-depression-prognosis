import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    import datetime
    import time
    import marimo as mo
    import numpy as np
    import pandas as pd
    from matplotlib import pyplot as plt
    import torch
    from torch.utils.data import DataLoader
    from torch import nn
    from sklearn.preprocessing import OrdinalEncoder, StandardScaler
    from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix, classification_report, roc_curve, auc, accuracy_score

    return (
        DataLoader,
        OrdinalEncoder,
        StandardScaler,
        accuracy_score,
        auc,
        confusion_matrix,
        datetime,
        f1_score,
        mo,
        nn,
        np,
        os,
        pd,
        plt,
        roc_auc_score,
        roc_curve,
        time,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Data processing
    """)
    return


@app.cell
def _(device):
    from torch.utils.data import Dataset

    class DepressionDataset(Dataset):
        def __init__(self, data, labels, transform=None, target_transform=None, device='cpu'):
            self.labels = labels
            self.data = data
            self.transform = transform
            self.target_transform = target_transform
            self.device = device

        def __len__(self):
            return(len(self.labels))

        def __getitem__(self, idx):
            label = self.labels.iloc[idx]
            entry = self.data[idx]
            if self.target_transform:
                label = self.target_transform(label, device)
            if self.transform:
                entry = self.transform(entry, device)
            return entry, label

    return (DepressionDataset,)


@app.cell
def _():
    import kagglehub

    # Download latest version
    path = kagglehub.dataset_download("mkhoirulmustaqim/student-depression-detection-dataset")

    print("Path to dataset files:", path)
    return (path,)


@app.cell
def _(os, path, pd):
    file = os.path.join(path, 'Student Depression Detection Dataset', 'Student_Depression_Dataset.csv')
    data = pd.read_csv(file)
    data = data.drop('Health_condition', axis=1)
    data.shape
    return (data,)


@app.cell
def _(data):
    for col in data.columns:
        col_uniques = data[col].unique()
        print(f'{col}({len(col_uniques)}): {col_uniques}')

    categorical_features = ['Family_background', 'Relationship_status', 'Marital_status', 'Home_division']#, 'Health_condition']
    binary_features = ['Gender', 'Living_style', 'friend_circle', ]
    numerical_features = ['Age', 'Current_semester', 'CGPA', 'Cost_without_study']
    other_features = []
    return binary_features, categorical_features, numerical_features


@app.cell
def _(data):
    # Runnig this cell twice will lead to all Nans in column
    data['Depression'] = data['Depression'].map({'No': 0, 'Yes': 1})
    print(data["Depression"].unique())
    return


@app.cell
def _(data):
    train_data = data.sample(frac=0.8)
    test_data = data.drop(train_data.index)
    y_train = train_data['Depression']
    y_train = y_train[:-1]
    y_test = test_data['Depression']
    train_data = train_data.drop('Depression', axis=1)
    input_shape = train_data.shape[1]
    test_data = test_data.drop('Depression', axis=1)
    train_data.shape, y_train.shape, test_data.shape, y_test.shape, input_shape
    return input_shape, test_data, train_data, y_test, y_train


@app.cell
def _(
    OrdinalEncoder,
    StandardScaler,
    binary_features,
    categorical_features,
    np,
    numerical_features,
    test_data,
    train_data,
):
    ord_encoder = OrdinalEncoder()
    X_train_cat = ord_encoder.fit_transform(train_data[(categorical_features + binary_features)])
    X_test_cat = ord_encoder.transform(test_data[(categorical_features + binary_features)])

    scaler = StandardScaler()
    X_train_num = scaler.fit_transform(train_data[numerical_features])
    X_test_num = scaler.transform(test_data[numerical_features])

    X_train = np.hstack([X_train_cat, X_train_num])
    X_test = np.hstack([X_test_cat, X_test_num])

    one_example = X_train[-1]
    X_train = X_train[:-1]

    X_train.shape, X_test.shape
    return X_test, X_train, one_example, ord_encoder, scaler


@app.cell
def _(
    X_train,
    binary_features,
    categorical_features,
    numerical_features,
    pd,
    y_train,
):
    corr = pd.concat([pd.DataFrame(X_train, columns=(categorical_features + binary_features + numerical_features)), pd.Series(y_train)], axis=1).corr()[y_train.name].abs().sort_values(ascending=False)
    print(corr.to_string())
    return


@app.cell
def _(binary_features, categorical_features, forest, numerical_features, pd):
    imp = pd.Series(forest.feature_importances_, index=(categorical_features + binary_features + numerical_features))
    imp = imp.sort_values(ascending=False)
    print(imp.to_string())
    print("\nСумма:", imp.sum())
    return


@app.cell
def _(torch):
    def transform(x, device):
        return torch.tensor(x, dtype=torch.float32, device=device)

    return (transform,)


@app.cell
def _(X_test, X_train, roc_auc_score, y_test, y_train):
    import lightgbm as lgb

    clf = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, verbose=-1)
    clf.fit(X_train, y_train)
    print("LGB train AUC:", roc_auc_score(y_train, clf.predict_proba(X_train)[:,1]))
    print("LGB test  AUC:", roc_auc_score(y_test,  clf.predict_proba(X_test)[:,1]))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Classical ML model
    ## Model implementation
    """)
    return


@app.cell
def _():
    # device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    # print(f"Using {device} device")
    device = 'cpu'
    return (device,)


@app.cell
def _(input_shape, nn):
    class NeuralNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            self.stack = nn.Sequential(
                nn.Linear(input_shape, 12),
                nn.ReLU(),
                nn.Linear(12, 12),
                nn.ReLU(),
                nn.Linear(12, 6),
                nn.ReLU(),
                nn.Linear(6, 1),
            )
        def forward(self, x):
            logits = self.stack(x)
            return logits.squeeze(-1)

    return (NeuralNetwork,)


@app.cell
def _(NeuralNetwork, device):
    model = NeuralNetwork().to(device)
    model
    return (model,)


@app.cell
def _(device, input_shape, model, nn, torch):
    # Model test
    X = torch.rand((64, input_shape), device=device)
    logits = model(X)
    prob = nn.Softmax(dim=0)(logits)
    y_pred = prob.argmax(0)
    logits, prob, y_pred
    return


@app.cell
def _(device, model, nn, torch, y_train):
    learning_rate = 1e-3
    batch_size = 64
    epochs = 100
    patience = 10
    treshold = 0.1
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    pos_weight = torch.tensor(
        [(y_train == 0).sum() / (y_train == 1).sum()],
        dtype=torch.float32,
    ).to(device)
    print(f"pos_weight = {pos_weight.item():.2f}")   # ожидается ~2.77
    loss_fn = nn.BCEWithLogitsLoss()#pos_weight=pos_weight)
    return batch_size, epochs, loss_fn, optimizer, patience, treshold


@app.cell
def _(DepressionDataset, X_test, X_train, device, transform, y_test, y_train):
    dataset_train = DepressionDataset(X_train, y_train, transform=transform, target_transform=transform, device=device)
    dataset_test = DepressionDataset(X_test, y_test, transform=transform, target_transform=transform)
    return dataset_test, dataset_train


@app.cell
def _(DataLoader, batch_size, dataset_test, dataset_train):
    loader_train = DataLoader(dataset_train, batch_size=batch_size, shuffle=True)
    loader_test = DataLoader(dataset_test, batch_size=batch_size, shuffle=True)
    return loader_test, loader_train


@app.cell
def _(batch_size, f1_score, roc_auc_score, torch):
    # from torch.profiler import profile, ProfilerActivity
    def train_loop(dataloader, model, loss_fn, optimizer):
        size = len(dataloader.dataset)
        # Set the model to training mode - important for batch normalization and dropout layers
        # Unnecessary in this situation but added for best practices
        model.train()
        num_batches = len(dataloader)
        train_loss = 0
        # with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for batch, (X, y) in enumerate(dataloader):
            # if batch > 5:
                # break
            # Compute prediction and loss
            pred = model(X)
            loss = loss_fn(pred, y)

            # Backpropagation
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            # if batch % 100 == 0:
            loss_, current = loss.item(), (batch * batch_size + len(X))
            train_loss += loss_

        train_loss /= num_batches
        print(f"loss: {train_loss:>7f}")
        # print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
        return train_loss


    def test_loop(dataloader, model, loss_fn, best_treshold=0.5):
        # Set the model to evaluation mode - important for batch normalization and dropout layers
        # Unnecessary in this situation but added for best practices
        model.eval()
        size = len(dataloader.dataset)
        num_batches = len(dataloader)
        test_loss, correct = 0, 0

        # Evaluating the model with torch.no_grad() ensures that no gradients are computed during test mode
        # also serves to reduce unnecessary gradient computations and memory usage for tensors with requires_grad=True
        with torch.no_grad():
            for batch, (X, y) in enumerate(dataloader):
                pred = model(X)
                test_loss += loss_fn(pred, y).item() * len(y)

                probs = torch.sigmoid(pred)
                preds = (probs > best_treshold).to(torch.float32)
                correct += (preds == y).sum().item()

                roc_auc_score_ = roc_auc_score(y.cpu(), probs.cpu())
                f1_score_ = f1_score(y.cpu(), preds.cpu(), average='binary')

                current = (batch * batch_size + len(X))

        test_loss /= num_batches * batch_size
        test_accuracy = 100 * correct/size
        print(f'Test Error: \nAccuracy: {test_accuracy:>0.1f}%, Avg loss: {test_loss:>8f}, ROC AUC: {roc_auc_score_:>8f}, F1: {f1_score_:>8f}')
        return test_loss, test_accuracy, roc_auc_score_, f1_score_

    return test_loop, train_loop


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Training initialization
    """)
    return


@app.cell
def _(
    batch_size,
    device,
    epochs,
    loader_test,
    loader_train,
    loss_fn,
    model,
    optimizer,
    patience,
    test_loop,
    time,
    train_loop,
    treshold,
):
    train_history, test_history = [], []
    counter, best_accuracy = 0, 0
    logs = {'Model': str(model),
           'Epoches': epochs,
           'Batch size': batch_size,
           'Optimizer': optimizer,
           'Loss function': loss_fn,
           'Device': device}

    total_time, epochs_count = 0, 0
    test_loss, test_accuracy, test_roc_auc_score, test_f1_score = 0, 0, 0, 0
    for e in range(epochs):
        print(f'\nEpoch: {e+1}')
        epochs_count += 1
        epoch_start = time.time()
        train_history.append(train_loop(loader_train, model, loss_fn, optimizer))
        test_loss, test_accuracy, test_roc_auc_score, test_f1_score = test_loop(loader_test, model, loss_fn)
        test_history.append((test_loss, test_accuracy, test_roc_auc_score, test_f1_score))
        epoch_time_taken = time.time() - epoch_start
        total_time += epoch_time_taken

        delta = test_accuracy - best_accuracy
        print(f'Early stopiing delta = {delta:.2f}')
        if abs(delta) < treshold:
            counter += 1
            if counter == patience:
                print('Early stopping interupted')
                logs['Epoches'] = f'{e+1} / {epochs}'
                break

            continue
        best_accuracy = test_accuracy
        counter = 0

    print(f'Total time: {total_time}')
    logs['Total time'] = total_time
    logs['Avg epoch time'] = total_time / epochs_count
    logs['Accuracy'] = f'{test_accuracy:>0.1f}%'
    logs['Avg loss'] = f'{test_loss:>8f}'
    logs['ROC AUC'] = f'{test_roc_auc_score:>2f}'
    logs['F1'] = f'{test_f1_score:>2f}'
    return logs, test_history, train_history


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Results
    """)
    return


@app.cell
def _(X_test, accuracy_score, device, model, np, torch, y_test):
    probs_val = model(torch.tensor(X_test, device=device, dtype=torch.float32))
    thresholds = np.linspace(0.1, 0.9, 81)
    accs = [accuracy_score(y_test, (probs_val >= t).to(int)) for t in thresholds]
    best_t = thresholds[np.argmax(accs)]
    print(f"Best threshold: {best_t:.2f}, acc: {max(accs):.4f}")
    return (best_t,)


@app.cell
def _(
    X_train,
    accuracy_score,
    device,
    f1_score,
    model,
    roc_auc_score,
    torch,
    y_train,
):
    train_probs = torch.sigmoid(model(torch.tensor(X_train, device=device, dtype=torch.float32, requires_grad=False))).detach()
    train_preds = (train_probs > 0.5)
    print(accuracy_score(y_train, train_preds))
    print(f1_score(y_train, train_preds))
    print(roc_auc_score(y_train, train_probs))
    return


@app.cell
def _(best_t, loader_test, logs, loss_fn, model, test_loop):
    shifted = test_loop(loader_test, model, loss_fn, best_treshold=best_t)
    logs['Shifted treshold'] = best_t
    logs['Metrics after shifting treshold'] = f'Accuracy: {shifted[1]:>0.1f}%, Avg loss: {shifted[0]:>8f}, ROC AUC: {shifted[2]:>4f}, F1: {shifted[3]:>4f}'
    return


@app.cell
def _(datetime, logs, np, plt, test_history, train_history):
    # hash_name = abs(hash(str(logs))) % (10 ** 8)
    now = datetime.datetime.now().strftime("%d-%m-%Y-%H-%M")
    print(now)

    test_history_np = np.array(test_history)

    fig, (ax_train, ax_test, ax_test_additional) = plt.subplots(3,1, figsize=(10, 20))

    l1, = ax_train.plot(train_history, color='tab:red', label='Loss')

    ax_train.set_xlabel('Epoch')
    ax_train.set_ylabel('Loss', color='tab:red')
    ax_train.set_title('Train history')

    ax_test_acc = ax_test.twinx()

    l1, = ax_test.plot(test_history_np[:, 0], color='tab:red', label='Loss')
    l2, = ax_test_acc.plot(test_history_np[:, 1], color='tab:blue', label='Accuracy')

    ax_test.set_xlabel('Epoch')
    ax_test.set_ylabel('Loss', color='tab:red')
    ax_test_acc.set_ylabel('Accuracy', color='tab:blue')
    ax_test.set_title('Test history')

    ax_test_additional_f1 = ax_test_additional.twinx()

    l1, = ax_test_additional.plot(test_history_np[:, 2], color='tab:red', label='ROC AUC')
    l2, = ax_test_additional_f1.plot(test_history_np[:, 3], color='tab:blue', label='F1')

    ax_test_additional.set_xlabel('Epoch')
    ax_test_additional.set_ylabel('ROC AUC', color='tab:red')
    ax_test_additional_f1.set_ylabel('F1', color='tab:blue')
    ax_test_additional.set_title('Additional test_metrics')

    plt.tight_layout()
    plt.savefig(f'logs/{now}.png')
    with open(f'logs/logs.txt', 'a') as f:
        f.write(f'{now}\n')
        for log in logs.keys():
            f.write(f'{log}: {logs[log]}\n')
        f.write(f'=====\n')
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Prediction example
    """)
    return


@app.cell
def _(
    binary_features,
    categorical_features,
    device,
    model,
    np,
    numerical_features,
    one_example,
    ord_encoder,
    scaler,
    torch,
):
    one_prediction = torch.sigmoid(model(torch.tensor(one_example, device=device).to(torch.float32)))

    parametrs = np.hstack([ord_encoder.inverse_transform(one_example[:len(categorical_features + binary_features)].reshape(1, -1))[0], scaler.inverse_transform(one_example[len(categorical_features + binary_features):].reshape(1, -1))[0]])

    columns = categorical_features + binary_features + numerical_features

    for p in zip(columns, parametrs):
        print(f'{p[0]}: {p[1]}')

    print(f'\nPrognosis: will {'not ' * (one_prediction.item()<0.5)}have depression')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Random Forest
    """)
    return


@app.cell
def _(X_train, y_train):
    from sklearn.ensemble import RandomForestClassifier

    forest = RandomForestClassifier()
    forest.fit(X_train, y_train)
    return (forest,)


@app.cell
def _(
    X_test,
    auc,
    confusion_matrix,
    f1_score,
    forest,
    roc_auc_score,
    roc_curve,
    y_test,
):
    forest_pred = forest.predict(X_test)
    forest_pred_proba = forest.predict_proba(X_test)

    forest_accuracy = forest.score(X_test, y_test)
    forest_confusion_matrix = confusion_matrix(y_test, forest_pred)
    forest_f1 = f1_score(y_test, forest_pred)
    forest_roc_auc = roc_auc_score(y_test, forest_pred_proba[:, 1])
    fpr, tpr, _ = roc_curve(y_test, forest_pred_proba[:, 1])
    roc_auc_curve = auc(fpr, tpr)
    return forest_accuracy, forest_confusion_matrix, forest_f1, forest_roc_auc


@app.cell
def _(forest_accuracy, forest_confusion_matrix, forest_f1, forest_roc_auc):
    print(f'Forest accuracy: {forest_accuracy:.2f}\n'
         f'Forest F1: {forest_f1:.2f}\n'
         f'Forest ROC AUC: {forest_roc_auc:.2f}\n'
         f'Forest confusion matrix:\n{forest_confusion_matrix}')
    return


@app.cell
def _(forest, one_example):
    one_prediction_forest = forest.predict(one_example.reshape(1,-1))

    print(f'\nRandom Forest prognosis: will {'not ' * (one_prediction_forest.item())}have depression')
    return


if __name__ == "__main__":
    app.run()
