import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.svm import SVC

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

c_values = [0.1, 1, 10, 100]
gamma_values = ["scale", 0.0001, 0.001, 0.01]

best_c = None
best_gamma = None
best_qwk = -np.inf

for c in c_values:
    for gamma in gamma_values:
        svm = SVC(kernel="rbf", C=c, gamma=gamma)
        svm.fit(X_train, y_train)

        predictions = svm.predict(X_val)

        accuracy = accuracy_score(y_val, predictions)
        qwk = cohen_kappa_score(y_val, predictions, weights="quadratic")

        print(f"C={c}, gamma={gamma}, Accuracy={accuracy:.4f}, QWK={qwk:.4f}")

        if qwk > best_qwk:
            best_qwk = qwk
            best_c = c
            best_gamma = gamma

print("Best C:", best_c)
print("Best gamma:", best_gamma)
print("Best QWK:", best_qwk)

svm = SVC(kernel="rbf", C=best_c, gamma=best_gamma)

svm.fit(X_train, y_train)

test_predictions = svm.predict(X_test)

test_accuracy = accuracy_score(y_test, test_predictions)
test_qwk = cohen_kappa_score(y_test, test_predictions, weights="quadratic")

print("Test accuracy:", test_accuracy)
print("Test QWK:", test_qwk)

cm = confusion_matrix(y_test, test_predictions, labels=[0, 1, 2, 3, 4])

print("Confusion matrix:")
print(cm)
