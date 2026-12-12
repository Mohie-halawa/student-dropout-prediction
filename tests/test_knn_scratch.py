
import numpy as np
import pytest

from src.models.knn_scratch import KNNFromScratch


def test_euclidean_distance():
    X = np.array([
        [0, 0],
        [3, 4],
        [6, 8],
    ])

    y = np.array([0, 1, 1])

    model = KNNFromScratch(n_neighbors=1)
    model.fit(X, y)

    distances = model._compute_distances(
        np.array([0, 0])
    )

    np.testing.assert_allclose(
        distances,
        [0, 5, 10],
    )


def test_single_neighbor():
    X = np.array([
        [0, 0],
        [1, 1],
        [10, 10],
        [11, 11],
    ])

    y = np.array([0, 0, 1, 1])

    model = KNNFromScratch(n_neighbors=1)
    model.fit(X, y)

    predictions = model.predict([
        [0.5, 0.5],
        [10.5, 10.5],
    ])

    np.testing.assert_array_equal(
        predictions,
        [0, 1],
    )


def test_majority_voting():
    X = np.array([[0], [1], [2], [10], [11]])
    y = np.array([0, 1, 1, 0, 0])

    model = KNNFromScratch(n_neighbors=3)
    model.fit(X, y)

    assert model.predict([[1]])[0] == 1


def test_predict_proba():
    X = np.array([[0], [1], [2]])
    y = np.array([0, 1, 1])

    model = KNNFromScratch(n_neighbors=3)
    model.fit(X, y)

    probabilities = model.predict_proba([[1]])

    np.testing.assert_allclose(
        probabilities,
        [[1 / 3, 2 / 3]],
    )


def test_voting_tie():
    X = np.array([[0], [2]])
    y = np.array([0, 1])

    model = KNNFromScratch(n_neighbors=2)
    model.fit(X, y)

    assert model.predict([[1]])[0] == 0


def test_multiclass_labels():
    X = np.array([[0], [10], [20]])
    y = np.array(["A", "B", "C"])

    model = KNNFromScratch(n_neighbors=1)
    model.fit(X, y)

    predictions = model.predict([
        [1],
        [11],
        [19],
    ])

    np.testing.assert_array_equal(
        predictions,
        ["A", "B", "C"],
    )


@pytest.mark.parametrize("k", [0, -1, 4, 1.5])
def test_invalid_k(k):
    X = np.array([[0], [1], [2]])
    y = np.array([0, 1, 1])

    model = KNNFromScratch(n_neighbors=k)

    with pytest.raises(ValueError):
        model.fit(X, y)


def test_predict_before_fit():
    model = KNNFromScratch(n_neighbors=1)

    with pytest.raises(ValueError):
        model.predict([[0]])


def test_incorrect_feature_count():
    model = KNNFromScratch(n_neighbors=1)

    model.fit(
        [[0, 1], [2, 3]],
        [0, 1],
    )

    with pytest.raises(ValueError):
        model.predict([[0, 1, 2]])


def test_probability_sum():
    model = KNNFromScratch(n_neighbors=3)

    model.fit(
        [[0], [1], [2]],
        [0, 1, 1],
    )

    probabilities = model.predict_proba([
        [0],
        [1],
        [2],
    ])

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(3),
    )
