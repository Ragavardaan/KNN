import numpy as np
import pandas as pd
from collections import Counter, defaultdict

# ------------------------------------------------
# 1. Load Dataset
# ------------------------------------------------
def load_dataset(filename, target_column=None):
    df = pd.read_csv(filename)

    if target_column and target_column in df.columns:
        y = df[target_column]
        X = df.drop(columns=[target_column])
    else:
        y = None
        X = df

    X = pd.get_dummies(X)

    if y is not None:
        if y.dtype == object:
            y = pd.factorize(y)[0]
        y = np.array(y, dtype=int)

    X = np.array(X, dtype=float)

    return X, y


# ------------------------------------------------
# 2. Distance Functions
# ------------------------------------------------
def euclidean(x1, x2):
    return np.sum((x1 - x2) ** 2)

def manhattan(x1, x2):
    return np.sum(np.abs(x1 - x2))

def chebyshev(x1, x2):
    return np.max(np.abs(x1 - x2))


# ------------------------------------------------
# 3. KNN Classifier
# ------------------------------------------------
class KNN:
    def __init__(self, k=3, distance="euclidean", weighted=False):
        self.k = k
        self.distance_type = distance
        self.weighted = weighted

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def compute_distance(self, x1, x2):
        if self.distance_type == "euclidean":
            return euclidean(x1, x2)
        elif self.distance_type == "manhattan":
            return manhattan(x1, x2)
        elif self.distance_type == "chebyshev":
            return chebyshev(x1, x2)

    def predict(self, X):
        predictions = []

        for x in X:
            distances = []

            for x_train in self.X_train:
                dist = self.compute_distance(x, x_train)
                distances.append(dist)

            distances = np.array(distances)
            k_indices = np.argsort(distances)[:self.k]

            k_labels = self.y_train[k_indices]
            k_distances = distances[k_indices]

            if self.weighted:
                votes = defaultdict(float)

                for label, dist in zip(k_labels, k_distances):
                    if dist == 0:
                        weight = 1e9
                    else:
                        weight = 1 / dist
                    votes[label] += weight

                predicted = max(votes, key=votes.get)
            else:
                predicted = Counter(k_labels).most_common(1)[0][0]

            predictions.append(predicted)

        return np.array(predictions)


# ------------------------------------------------
# 4. Accuracy
# ------------------------------------------------
def accuracy(y_true, y_pred):
    return np.sum(y_true == y_pred) / len(y_true)


# ------------------------------------------------
# 5. Main
# ------------------------------------------------
if __name__ == "__main__":

    train_file = input("Enter training CSV filename: ")
    test_file = input("Enter testing CSV filename: ")
    target_column = input("Enter target column name: ")
    k = int(input("Enter value of k: "))

    print("\nChoose Distance Metric:")
    print("1. Euclidean")
    print("2. Manhattan")
    print("3. Chebyshev")

    choice = int(input("Enter choice (1/2/3): "))

    if choice == 1:
        distance = "euclidean"
    elif choice == 2:
        distance = "manhattan"
    elif choice == 3:
        distance = "chebyshev"
    else:
        print("Invalid choice")
        exit()

    weighted_input = input("Use Weighted KNN (1/d^2)? (yes/no): ")
    weighted = True if weighted_input.lower() == "yes" else False

    # Load training data (must have target)
    X_train, y_train = load_dataset(train_file, target_column)

    if y_train is None:
        print("Training file must contain target column.")
        exit()

    # Load test data (may or may not have target)
    X_test, y_test = load_dataset(test_file, target_column)

    if k <= 0 or k > len(X_train):
        print("Invalid k value")
        exit()

    model = KNN(k=k, distance=distance, weighted=weighted)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\n--- Predictions ---")
    for i in range(len(y_pred)):
        print(f"Sample {i+1}: Predicted = {y_pred[i]}")

    # If test file has actual labels → evaluate
    if y_test is not None:
        acc = accuracy(y_test, y_pred)
        print("\nAccuracy:", round(acc, 4))
    else:
        print("\n(No actual labels in test file — prediction only mode)")