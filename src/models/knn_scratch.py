
import numpy as np


class KNNFromScratch:

    def __init__(self, k=5):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):

        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y, dtype=int)

        if self.k < 1 or self.k > len(self.X_train):
            raise ValueError("Invalid value of k")

        return self

    def euclidean_distance(self, x):

        distances = np.sqrt(
            np.sum(
                (self.X_train - x) ** 2,
                axis=1
            )
        )

        return distances

    def get_neighbors(self, x):

        distances = self.euclidean_distance(x)

        nearest_indices = np.argsort(
            distances,
            kind="stable"
        )[:self.k]

        return self.y_train[nearest_indices]

    def predict_proba(self, X):

        X = np.asarray(X, dtype=float)

        probabilities = []

        for x in X:

            neighbors = self.get_neighbors(x)

            positive_score = np.mean(neighbors == 1)

            probabilities.append([
                1 - positive_score,
                positive_score
            ])

        return np.array(probabilities)

    def predict(self, X):

        probabilities = self.predict_proba(X)

        return np.argmax(probabilities, axis=1)


if __name__ == "__main__":

    X_train = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [8, 8],
        [9, 9],
        [10, 10]
    ])

    y_train = np.array([0, 0, 0, 1, 1, 1])

    model = KNNFromScratch(k=3)

    model.fit(X_train, y_train)

    X_new = np.array([
        [2, 2],
        [9, 8]
    ])

    print("===== KNN FROM SCRATCH =====")
    print("Predictions:", model.predict(X_new))
    print("Class scores:")
    print(model.predict_proba(X_new))
