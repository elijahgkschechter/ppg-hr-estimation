"""Subject-leakage tests for the LOSO and nested LOSO loops."""

import numpy as np

from ppghr.evaluate import loso_predict, nested_loso, per_subject_mae


class SpyModel:
    """Records the subjects it was fitted on and fails if asked to predict one of them."""

    fits = []                                    # subjects seen by every fit, in call order

    def __init__(self, n_trees=3):
        self.n_trees = n_trees

    def fit(self, X, y):
        self.trained_on = set(X[:, 0].astype(int).tolist())
        SpyModel.fits.append(self.trained_on)
        return self

    def _check(self, X):
        overlap = self.trained_on & set(X[:, 0].astype(int))
        assert not overlap, f"model predicted people it trained on: {overlap}"

    def predict(self, X):
        self._check(X)
        return np.zeros(len(X))

    def staged_predict(self, X):
        self._check(X)
        for _ in range(self.n_trees):
            yield np.zeros(len(X))


def _data():
    subjects = np.repeat([1, 2, 3, 4, 5], 20)
    X = subjects[:, None].astype(float)          # column 0 = person id, so the spy can see it
    return X, np.zeros(len(X)), subjects


def test_loso_never_trains_on_the_test_person():
    X, y, subjects = _data()
    loso_predict(SpyModel, X, y, subjects)


def test_nested_loso_never_fits_on_the_held_out_person():
    X, y, subjects = _data()
    SpyModel.fits = []
    nested_loso(SpyModel, X, y, subjects, feature_sets={"only": np.array([0])},
                peak_bpm=np.zeros((len(y), 5)), tree_options=(2, 3), inner_folds=3)
    fits_per_person = np.reshape(SpyModel.fits, (5, 4))      # 3 inner folds + 1 final fit each
    for held_out, fits in zip([1, 2, 3, 4, 5], fits_per_person):
        assert all(held_out not in trained_on for trained_on in fits)


def test_per_subject_mae_counts_each_person_equally():
    predictions = np.array([0, 0, 0, 10.0])
    truth = np.zeros(4)
    subjects = np.array([1, 1, 1, 2])
    per_subject, average = per_subject_mae(predictions, truth, subjects)
    assert per_subject == {1: 0.0, 2: 10.0}
    assert average == 5.0            # pooling all windows would give 2.5
