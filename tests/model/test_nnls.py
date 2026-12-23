"""Small non-negative least squares by active-set enumeration."""

from __future__ import annotations

import numpy as np
import pytest

from rtm_core.estimate import nnls_small


def test_nnls_respects_signs_and_free_columns():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 4))
    theta = np.array([0.7, 0.0, 0.05, -0.2])
    y = X @ theta + rng.normal(scale=0.01, size=400)
    est = nnls_small(X, y, None, free=(3,))
    assert est[1] == 0.0 and est[3] < 0
    np.testing.assert_allclose(est, theta, atol=0.01)


def test_nnls_clamps_negative_truth_to_exact_zero():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 3))
    y = X @ np.array([1.0, -0.5, 0.3]) + rng.normal(scale=0.01, size=300)
    est = nnls_small(X, y, None)
    assert est[1] == 0.0
    assert (est >= 0).all()


def test_all_zero_y_gives_zero_vector_except_free():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 3))
    est = nnls_small(X, np.zeros(50), None)
    np.testing.assert_array_equal(est, np.zeros(3))
    est = nnls_small(X, np.zeros(50), None, free=(1,))
    assert est[0] == 0.0 and est[2] == 0.0
    assert abs(est[1]) < 1e-12


def test_free_column_fits_nonzero_constant():
    X = np.column_stack([np.linspace(0, 1, 40), np.ones(40)])
    y = 2.0 * X[:, 0] - 3.0
    est = nnls_small(X, y, None, free=(1,))
    np.testing.assert_allclose(est, [2.0, -3.0], atol=1e-9)


def test_duplicated_column_is_still_solved():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(100, 1))
    X = np.hstack([a, a])
    y = 2.0 * a[:, 0]
    est = nnls_small(X, y, None)
    assert (est >= 0).all()
    np.testing.assert_allclose(X @ est, y, atol=1e-9)
    assert np.count_nonzero(est) == 1


def test_weights_change_the_answer():
    X = np.ones((4, 1))
    y = np.array([1.0, 1.0, 5.0, 5.0])
    assert nnls_small(X, y, None)[0] == pytest.approx(3.0)
    assert nnls_small(X, y, np.array([1.0, 1.0, 0.0, 0.0]))[0] == pytest.approx(1.0)
    assert nnls_small(X, y, np.array([0.0, 0.0, 1.0, 1.0]))[0] == pytest.approx(5.0)
    assert nnls_small(X, y, np.array([3.0, 1.0, 1.0, 3.0]))[0] == pytest.approx(3.0)
    assert nnls_small(X, y, np.array([1.0, 1.0, 1.0, 5.0]))[0] > 3.0


def test_too_many_columns_raises():
    with pytest.raises(ValueError):
        nnls_small(np.ones((20, 8)), np.ones(20), None)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        nnls_small(np.ones((5, 2)), np.ones(4), None)
    with pytest.raises(ValueError):
        nnls_small(np.ones((5, 2)), np.ones(5), np.ones(4))
    with pytest.raises(ValueError):
        nnls_small(np.ones(5), np.ones(5), None)
    with pytest.raises(ValueError):
        nnls_small(np.ones((5, 2)), np.ones(5), None, free=(2,))


def test_negative_weights_raise():
    with pytest.raises(ValueError):
        nnls_small(np.ones((3, 1)), np.ones(3), np.array([1.0, -1.0, 1.0]))


@pytest.mark.parametrize("which", ["X", "y", "w"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_raises(which, bad):
    X, y, w = np.ones((4, 1)), np.ones(4), np.ones(4)
    {"X": X, "y": y, "w": w}[which][2] = bad
    with pytest.raises(ValueError):
        nnls_small(X, y, w)


def test_seven_column_solve_on_two_years_of_hours_is_fast():
    import time

    rng = np.random.default_rng(4)
    X = rng.normal(size=(17_520, 7))
    theta = np.array([0.5, 0.0, 0.2, 1.0, 0.0, 0.3, -0.1])
    y = X @ theta + rng.normal(scale=0.05, size=17_520)
    w = rng.uniform(0.15, 1.0, size=17_520)
    nnls_small(X, y, w, free=(6,))  # warm-up
    best = float("inf")
    for _ in range(3):
        t0 = time.process_time()  # CPU time: robust to a parallel run (-n 2) or load
        est = nnls_small(X, y, w, free=(6,))
        best = min(best, time.process_time() - t0)
    assert best < 0.060
    np.testing.assert_allclose(est, theta, atol=0.01)


def test_gram_solution_matches_lstsq_reference():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(500, 5)) * np.array([1.0, 10.0, 0.1, 3.0, 1.0])
    y = X @ np.array([0.3, -0.02, 2.0, 0.0, 0.5]) + rng.normal(scale=0.1, size=500)
    w = rng.uniform(0.1, 1.0, size=500)
    est = nnls_small(X, y, w, free=(4,))
    # reference: lstsq on the selected support of the weighted system
    s = np.sqrt(w)
    cols = np.flatnonzero(est != 0.0)
    ref = np.linalg.lstsq(X[:, cols] * s[:, None], y * s, rcond=None)[0]
    np.testing.assert_allclose(est[cols], ref, rtol=1e-9, atol=1e-12)
    assert est[1] == 0.0
