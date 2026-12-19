import unittest
import numpy as np
from triathlon_model.model import response, predict, Parameters, demo_data, training_load, fit_model, race_simulations


class TrainingTests(unittest.TestCase):
    def test_known_impulse_response_and_no_same_day_leakage(self):
        states = response([10, 0, 0, 0], 7)
        np.testing.assert_allclose(states, [0, 10, 10 * np.exp(-1 / 7), 10 * np.exp(-2 / 7)])
        self.assertEqual(predict([10, 0], Parameters())[0], 1500)

    def test_holdout_times_cannot_influence_fit(self):
        log, runs = demo_data()
        load = training_load(log)
        p1, evaluation, _ = fit_model(load, runs)
        changed = runs.copy()
        changed.loc[changed.index[-6:], "seconds_5k"] += 500
        p2, _, _ = fit_model(load, changed)
        self.assertEqual(p1, p2)
        self.assertTrue(evaluation.day[evaluation.split == "train"].max() < evaluation.day[evaluation.split == "holdout"].min())

    def test_fit_improves_on_constant_baseline(self):
        log, runs = demo_data()
        _, evaluation, report = fit_model(training_load(log), runs)
        train = evaluation[evaluation.split == "train"]
        fit_error = np.mean((train.seconds_5k - train.predicted_seconds) ** 2)
        constant_error = np.var(train.seconds_5k)
        self.assertLess(fit_error, constant_error)
        self.assertGreater(report["parameters"]["fitness_tau"], report["parameters"]["fatigue_tau"])

    def test_reproducible_race_comparison(self):
        log, _ = demo_data()
        args = (training_load(log), Parameters(), [-10, 0, 10])
        races, report = race_simulations(*args, races=100)
        other, _ = race_simulations(*args, races=100)
        np.testing.assert_array_equal(races, other)
        self.assertTrue((races > 0).all().all())
        self.assertEqual(len(races), 100)
        self.assertIn("taper_10d", report)

    def test_missing_days_and_invalid_rpe(self):
        log, _ = demo_data()
        with self.assertRaises(ValueError):
            training_load(log.drop(index=4))
        log.loc[0, "session_rpe"] = 11
        with self.assertRaises(ValueError):
            training_load(log)


if __name__ == "__main__":
    unittest.main()
