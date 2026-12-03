import datetime
import inspect
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
from PIL import Image

from celestial_nav import LostInSpace, Navigator


def solver_result(**overrides):
    result = {
        "RA": 123.5,
        "Dec": -22.25,
        "Roll": 17.0,
        "FOV": 42.0,
        "distortion": -0.01,
        "RMSE": 3.5,
        "Matches": 2,
        "Prob": 1e-8,
        "visual": Image.new("RGB", (8, 6)),
        "matched_centroids": [[1.25, 2.5], [3.75, 4.0]],
        "matched_stars": [[10.0, 20.0, 1.5], [30.0, 40.0, 2.5]],
        "matched_catID": [101, 202],
    }
    result.update(overrides)
    return result


def solution():
    return LostInSpace.Solution(
        ra=123.5,
        dec=-22.25,
        roll=17.0,
        fov=42.0,
        distortion=-0.01,
        rmse=3.5,
        matches=2,
        false_positive_prob=1e-8,
        visual=Image.new("RGB", (8, 6)),
    )


class LostInSpaceMatchTests(unittest.TestCase):
    def make_solver(self, result):
        tetra3_solver = Mock()
        tetra3_solver.solve_from_image.return_value = result
        with patch(
            "celestial_nav.lost_in_space.tetra3.Tetra3",
            return_value=tetra3_solver,
        ):
            lost_in_space = LostInSpace("unused.npz")
        return lost_in_space, tetra3_solver

    def test_solve_requests_and_exposes_raw_match_data(self):
        raw_result = solver_result()
        lost_in_space, tetra3_solver = self.make_solver(raw_result)
        image = Image.new("L", (8, 6))

        result = lost_in_space.solve(image)

        options = dict(
            distortion=(-0.5, 0.5),
            pattern_checking_stars=30,
            return_matches=True,
            return_visual=True,
        )
        self.assertEqual(
            tetra3_solver.solve_from_image.call_args_list,
            [call(image, **options), call(image, fov_estimate=42.0, **options)],
        )
        self.assertIs(
            result.matched_centroids,
            raw_result["matched_centroids"],
        )
        self.assertIs(
            result.matched_stars,
            raw_result["matched_stars"],
        )
        self.assertIs(
            result.matched_catalog_ids,
            raw_result["matched_catID"],
        )

    def test_solve_can_raise_the_number_of_checked_pattern_stars(self):
        lost_in_space, tetra3_solver = self.make_solver(solver_result())
        image = Image.new("L", (8, 6))

        lost_in_space.solve(image, pattern_checking_stars=12)

        tetra3_solver.solve_from_image.assert_any_call(
            image,
            distortion=(-0.5, 0.5),
            return_matches=True,
            return_visual=True,
            pattern_checking_stars=12,
        )

    def test_second_solve_uses_first_fov_without_fov_max_error(self):
        lost_in_space, tetra3_solver = self.make_solver(None)
        tetra3_solver.solve_from_image.side_effect = [
            solver_result(FOV=45.4, RA=1.0),
            solver_result(FOV=45.9, RA=2.0),
        ]

        result = lost_in_space.solve(Image.new("L", (8, 6)))

        second = tetra3_solver.solve_from_image.call_args_list[1].kwargs
        self.assertEqual(second["fov_estimate"], 45.4)
        self.assertNotIn("fov_max_error", second)
        self.assertEqual((result.ra, result.fov), (2.0, 45.9))

    def test_failed_second_solve_keeps_first_solution(self):
        lost_in_space, tetra3_solver = self.make_solver(None)
        tetra3_solver.solve_from_image.side_effect = [
            solver_result(RA=1.0),
            {"RA": None, "Dec": None, "Roll": None},
        ]

        result = lost_in_space.solve(Image.new("L", (8, 6)))

        self.assertEqual(result.ra, 1.0)

    def test_second_solve_far_from_first_is_a_false_match(self):
        lost_in_space, tetra3_solver = self.make_solver(None)
        tetra3_solver.solve_from_image.side_effect = [
            solver_result(RA=74.9, Dec=-19.4, Prob=8e-13),
            solver_result(RA=350.0, Dec=53.6, Prob=2e-4),
        ]

        result = lost_in_space.solve(Image.new("L", (8, 6)))

        self.assertEqual((result.ra, result.dec), (74.9, -19.4))

    def test_second_solve_far_from_false_first_solve_wins_on_probability(self):
        lost_in_space, tetra3_solver = self.make_solver(None)
        tetra3_solver.solve_from_image.side_effect = [
            solver_result(RA=10.0, Dec=5.0, Prob=2e-4),
            solver_result(RA=120.0, Dec=-60.0, Prob=4.5e-15),
        ]

        result = lost_in_space.solve(Image.new("L", (8, 6)))

        self.assertEqual((result.ra, result.dec), (120.0, -60.0))

    def test_bright_non_catalogue_spot_is_moved_out_of_the_pattern_search(self):
        lost_in_space, tetra3_solver = self.make_solver(None)
        planet = [5.0, 5.0]
        centroids = np.array([planet] + [[10.0 + i, 20.0 + i] for i in range(19)])
        calls = []

        def solve(subset, _size, **kwargs):
            calls.append((subset[0].tolist(), kwargs["pattern_checking_stars"]))
            depth = kwargs["pattern_checking_stars"]
            if planet in subset[:depth].tolist():
                return {"RA": None, "Dec": None, "Roll": None}
            return solver_result()

        tetra3_solver.solve_from_centroids.side_effect = solve

        result = lost_in_space.solve_centroids(centroids, (48, 64), pattern_checking_stars=30)

        self.assertIsNotNone(result)
        self.assertEqual(calls[0], (planet, 12))  # shallow search with all spots fails
        self.assertEqual(calls[1][1], 12)  # brightest moved to the end: solved
        last_subset = tetra3_solver.solve_from_centroids.call_args.args[0]
        self.assertEqual(last_subset[-1].tolist(), planet)  # still offered for matching

    def test_unsolved_image_is_not_solved_twice(self):
        lost_in_space, tetra3_solver = self.make_solver(
            {"RA": None, "Dec": None, "Roll": None}
        )

        self.assertIsNone(lost_in_space.solve(Image.new("L", (8, 6))))
        tetra3_solver.solve_from_image.assert_called_once()

    def test_solve_rejects_invalid_pattern_star_counts(self):
        lost_in_space, tetra3_solver = self.make_solver(solver_result())
        image = Image.new("L", (8, 6))

        invalid_values = (
            (True, TypeError),
            (4.5, TypeError),
            (3, ValueError),
        )
        for value, error in invalid_values:
            with self.subTest(value=value):
                with self.assertRaises(error):
                    lost_in_space.solve(
                        image,
                        pattern_checking_stars=value,
                    )

        tetra3_solver.solve_from_image.assert_not_called()

    def test_solve_preserves_numpy_catalog_ids_without_processing(self):
        raw_result = solver_result(
            matched_catID=np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint16)
        )
        lost_in_space, _ = self.make_solver(raw_result)

        result = lost_in_space.solve(Image.new("L", (8, 6)))

        self.assertIs(
            result.matched_catalog_ids,
            raw_result["matched_catID"],
        )

    def test_solve_allows_database_without_catalog_ids(self):
        lost_in_space, _ = self.make_solver(solver_result(matched_catID=None))

        result = lost_in_space.solve(Image.new("L", (8, 6)))

        self.assertIsNone(result.matched_catalog_ids)

    def test_solve_leaves_misaligned_correspondences_for_caller(self):
        raw_result = solver_result(
            matched_stars=[[10.0, 20.0, 1.5]],
        )
        lost_in_space, _ = self.make_solver(raw_result)

        result = lost_in_space.solve(Image.new("L", (8, 6)))

        self.assertIs(
            result.matched_centroids,
            raw_result["matched_centroids"],
        )
        self.assertIs(result.matched_stars, raw_result["matched_stars"])

    def test_unsolved_image_returns_none_without_requiring_match_keys(self):
        lost_in_space, _ = self.make_solver(
            {
                "RA": None,
                "Dec": None,
                "Roll": None,
            }
        )

        self.assertIsNone(lost_in_space.solve(Image.new("L", (8, 6))))


class NavigatorOrientationTests(unittest.TestCase):
    def make_navigator(self):
        navigator = Navigator.__new__(Navigator)
        navigator.sky = Mock()
        navigator.sky.radec_to_ecef.return_value = (
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
        )
        navigator.find_solution = Mock()
        return navigator

    def test_estimate_orientation_has_no_solution_handoff(self):
        parameters = inspect.signature(
            Navigator.estimate_orientation,
        ).parameters

        self.assertNotIn("solution", parameters)

    def test_find_solution_forwards_configured_pattern_star_count(self):
        navigator = Navigator.__new__(Navigator)
        navigator._lis = Mock()
        navigator._pattern_checking_stars = 12
        image = Image.new("L", (8, 6))

        navigator.find_solution(image)

        args, kwargs = navigator._lis.solve_centroids.call_args
        self.assertEqual(args[1], (6, 8))
        self.assertEqual(kwargs, dict(distortion=0.0, pattern_checking_stars=12))

    def test_find_solution_preserves_default_solver_call_shape(self):
        navigator = Navigator.__new__(Navigator)
        navigator._lis = Mock()
        image = Image.new("L", (8, 6))

        navigator.find_solution(image)

        args, kwargs = navigator._lis.solve_centroids.call_args
        self.assertEqual(args[1], (6, 8))
        self.assertEqual(kwargs, dict(distortion=0.0))

    def test_star_centroids_are_subpixel_and_brightest_first(self):
        from celestial_nav.lost_in_space import star_centroids
        rows, cols = np.indices((120, 160))
        stars = ((30.3, 40.7, 500.0), (80.6, 120.2, 2000.0), (60.0, 75.5, 1000.0))
        image = np.random.default_rng(1).normal(100.0, 2.0, rows.shape)
        for y, x, flux in stars:  # (y, x) of the star centre; pixel centres at index + 0.5
            image += flux * np.exp(-((rows + 0.5 - y) ** 2 + (cols + 0.5 - x) ** 2) / (2 * 1.2 ** 2))

        centroids = star_centroids(image)

        expected = np.array([[80.6, 120.2], [60.0, 75.5], [30.3, 40.7]])
        np.testing.assert_allclose(centroids, expected, atol=0.05)

    def test_estimate_orientation_solves_image_once(self):
        navigator = self.make_navigator()
        known_solution = solution()
        navigator.find_solution.return_value = known_solution
        image = Image.new("L", (8, 6))

        with patch(
            "celestial_nav.navigator.ECEF.ecef_to_ned",
            return_value=np.eye(3),
        ):
            observer = navigator.estimate_orientation(
                image,
                time=datetime.datetime(
                    2026,
                    7,
                    28,
                    tzinfo=datetime.timezone.utc,
                ),
                latitude_deg=51.0,
                longitude_deg=19.0,
            )

        navigator.find_solution.assert_called_once_with(image)
        self.assertIsNotNone(observer)

    def test_failed_solve_returns_initialized_observer(self):
        navigator = self.make_navigator()
        navigator.find_solution.return_value = None

        image = Image.new("L", (8, 6))
        timestamp = datetime.datetime(
            2026,
            7,
            28,
            tzinfo=datetime.timezone.utc,
        )
        observer = navigator.estimate_orientation(
            image,
            time=timestamp,
            latitude_deg=51.0,
            longitude_deg=19.0,
        )

        self.assertEqual(observer.time, timestamp)
        self.assertEqual(observer.latitude, 51.0)
        self.assertEqual(observer.longitude, 19.0)
        self.assertIsNone(observer.observer_matrix)
        navigator.find_solution.assert_called_once_with(image)


if __name__ == "__main__":
    unittest.main()
