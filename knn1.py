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
    return np.sum((x1 - x2) ** 2)  # squared Euclidean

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

    def predict(self, X, verbose=False):
        predictions = []

        for idx, x in enumerate(X):
            distances = []

            if verbose:
                print("\n======================================")
                print(f"Test Sample {idx+1}: {x}")
                print("======================================")

            for i, x_train in enumerate(self.X_train):
                dist = self.compute_distance(x, x_train)

                if verbose:
                    print(f"\nComparing with Train Sample {i+1}: {x_train}")

                    if self.distance_type == "euclidean":
                        print("Euclidean (squared) calculation:")
                        total = 0
                        for j in range(len(x)):
                            diff_sq = (x[j] - x_train[j]) ** 2
                            total += diff_sq
                            print(f"({x[j]} - {x_train[j]})^2 = {diff_sq}")
                        print(f"Total Distance = {total}")

                    elif self.distance_type == "manhattan":
                        print("Manhattan calculation:")
                        total = 0
                        for j in range(len(x)):
                            diff = abs(x[j] - x_train[j])
                            total += diff
                            print(f"|{x[j]} - {x_train[j]}| = {diff}")
                        print(f"Total Distance = {total}")

                    elif self.distance_type == "chebyshev":
                        diffs = [abs(x[j] - x_train[j]) for j in range(len(x))]
                        print("Absolute Differences:", diffs)
                        print(f"Max Difference = {max(diffs)}")

                distances.append((dist, self.y_train[i]))

            # Sort distances
            distances.sort(key=lambda x: x[0])
            k_nearest = distances[:self.k]

            if verbose:
                print("\n--- K Nearest Neighbors ---")
                for d, label in k_nearest:
                    print(f"Distance: {d}, Class: {label}")

            # Voting
            if self.weighted:
                votes = defaultdict(float)

                for dist, label in k_nearest:
                    if dist == 0:
                        weight = 1e9
                    else:
                        weight = 1 / dist  # Correct 1/d²

                    votes[label] += weight

                    if verbose:
                        print(f"Class {label} gets weight {weight}")

                predicted = max(votes, key=votes.get)

            else:
                labels = [label for _, label in k_nearest]
                vote_count = Counter(labels)

                if verbose:
                    print("Vote Count:", vote_count)

                predicted = vote_count.most_common(1)[0][0]

            if verbose:
                print("Final Prediction:", predicted)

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

    # Load training data
    X_train, y_train = load_dataset(train_file, target_column)

    if y_train is None:
        print("Training file must contain target column.")
        exit()

    # Load test data
    X_test, y_test = load_dataset(test_file, target_column)

    if k <= 0 or k > len(X_train):
        print("Invalid k value")
        exit()

    model = KNN(k=k, distance=distance, weighted=weighted)
    model.fit(X_train, y_train)

    # Enable detailed calculation only for very small test sets
    verbose_mode = True if len(X_test) <= 2 else False

    y_pred = model.predict(X_test, verbose=verbose_mode)

    print("\n--- Predictions ---")
    for i in range(len(y_pred)):
        print(f"Sample {i+1}: Predicted = {y_pred[i]}")

    # Evaluation mode
    if y_test is not None:
        acc = accuracy(y_test, y_pred)
        print("\nAccuracy:", round(acc, 4))
    else:
        print("\n(No actual labels in test file — prediction only mode)")