import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix

X = np.load("features.npy", allow_pickle=False)
data = pd.read_csv("splits.csv")

y = data["diagnosis"].to_numpy()

train = data["split"] == "train"
val = data["split"] == "val"
test = data["split"] == "test"

X_train = X[train]
y_train = y[train]

X_val = X[val]
y_val = y[val]

X_test = X[test]
y_test = y[test]

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

k_values = [1, 3, 5, 7, 9, 11, 15, 21]

best_k = None
best_qwk = -np.inf

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    knn.fit(X_train, y_train)

    predictions = knn.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)
    qwk = cohen_kappa_score(y_val, predictions, weights="quadratic")

    print(f"k={k}, Accuracy={accuracy:.4f}, QWK={qwk:.4f}")

    if qwk > best_qwk:
        best_qwk = qwk
        best_k = k

print("Best k:", best_k)
print("Best QWK:", best_qwk)

knn = KNeighborsClassifier(n_neighbors=best_k, metric="euclidean")
knn.fit(X_train, y_train)

test_predictions = knn.predict(X_test)

test_accuracy = accuracy_score(y_test, test_predictions)
test_qwk = cohen_kappa_score(y_test, test_predictions, weights="quadratic")

print("Test accuracy:", test_accuracy)
print("Test QWK:", test_qwk)

cm = confusion_matrix(y_test, test_predictions, labels=[0, 1, 2, 3, 4])

print("Confusion matrix:")
print(cm)

baseline_predictions = np.zeros(len(y_test), dtype=int)

baseline_accuracy = accuracy_score(y_test, baseline_predictions)
baseline_qwk = cohen_kappa_score(y_test, baseline_predictions, weights="quadratic")

print("Baseline accuracy:", baseline_accuracy)
print("Baseline QWK:", baseline_qwk)
