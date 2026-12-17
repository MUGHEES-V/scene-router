import numpy as np

from scene import noise, room
from scene_router import stats, threshold


def test_features_shape_and_ranges():
    f = stats.features(room(256, 256))
    assert f.shape == (4,) and np.isfinite(f).all() and 0 <= f[2] <= 1 and 0 <= f[3] <= 1


def test_noise_is_bigger_and_sharper_than_a_flat_picture():
    a, b = stats.features(noise(256, 256)), stats.features(np.full((256, 256, 3), 120, np.uint8))
    assert a[0] > b[0] and a[1] > b[1]


def test_softmax_regression_separates_classes():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(c * 3, 1, (100, 4)) for c in range(3)])
    y = np.repeat(np.arange(3), 100)
    m = stats.Softmax().fit(x, y)
    p = m.predict_proba(x)
    assert np.allclose(p.sum(1), 1) and (p.argmax(1) == y).mean() > 0.95


def test_threshold_choice_picks_lowest_that_reaches_the_target():
    p = np.array([[0.9, 0.05, 0.05]] * 50 + [[0.5, 0.4, 0.1]] * 10 + [[0.5, 0.4, 0.1]] * 10)
    y = np.array([0] * 50 + [0] * 10 + [1] * 10)             # the unsure ones are half wrong
    r = threshold.choose(p, y, target=0.98)
    assert r["reached"] and 0.5 < r["threshold"] <= 0.9 and r["accuracy_on_kept"] >= 0.98
    assert abs(r["declined"] - 20 / 70) < 1e-9
    assert threshold.choose(p, y, target=0.0)["threshold"] == 0.0


def test_threshold_falls_back_when_the_target_cannot_be_reached():
    p = np.array([[0.4, 0.3, 0.3]] * 10)
    r = threshold.choose(p, np.ones(10, dtype=int), target=0.98)
    assert not r["reached"] and r["threshold"] == threshold.FALLBACK == 0.99


def test_apply_declines_below_the_threshold_only():
    p = np.array([[0.7, 0.2, 0.1], [0.4, 0.3, 0.3]])
    guess, declined = threshold.apply(p, 0.5)
    assert guess.tolist() == [0, 0] and declined.tolist() == [False, True]
    assert not threshold.apply(p, 0.4)[1][1]                 # a probability equal to the threshold is kept


def test_file_size_feature_is_on_a_log_scale():
    f = stats.features(noise(256, 256))
    assert 9 < f[0] < 14            # tens of thousands of bytes, as a natural logarithm


def test_a_larger_ridge_gives_smaller_weights_and_still_classifies():
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.normal(c * 2, 1, (100, 4)) for c in range(3)])
    y = np.repeat(np.arange(3), 100)
    loose, tight = stats.Softmax(ridge=1e-6).fit(x, y), stats.Softmax(ridge=1.0).fit(x, y)
    assert np.abs(tight.w[:-1]).sum() < 0.5 * np.abs(loose.w[:-1]).sum()
    assert (tight.predict_proba(x).argmax(1) == y).mean() > 0.8


def test_a_threshold_of_one_is_never_chosen():
    p = np.array([[1.0, 0.0, 0.0]] * 10 + [[0.995, 0.003, 0.002]] * 10 + [[0.95, 0.03, 0.02]] * 80)
    y = np.array([0] * 10 + [0] * 9 + [1] + [0] * 40 + [1] * 40)       # right at 1.0 only; 19 of 20 right at 0.99 and above
    r = threshold.choose(p, y, target=0.98)
    assert not r["reached"] and r["threshold"] == 0.99
