import datetime as dt
import unittest
from unittest.mock import patch

import numpy as np

from common import Config, Observer, Sky, geoid
from experiments import frames as frames_module
from experiments import static_position
from experiments.common import Location, body_from_camera_observer, body_from_ned
from imu import AccelerometerParameters
from sky_render import Camera, CameraGeometry, CameraImageModel, ImageFormat


class StaticPositionTests(unittest.TestCase):
    def setUp(self):
        # no deflection of the vertical, and no EGM2008 grid load or download
        zero = np.zeros((181, 360), dtype=np.float32)
        grid = patch.object(geoid, "_grid", (zero, zero))
        grid.start()
        self.addCleanup(grid.stop)

    def test_singular_zeniths_are_rejected(self):
        for vector in (
            np.zeros(3),
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, 0.0, -1.0]),
        ):
            with self.subTest(vector=vector):
                self.assertIsNone(static_position._zenith_location(vector))

    def test_regular_zenith_is_retained(self):
        np.testing.assert_allclose(
            static_position._zenith_location([1.0, 0.0, 1.0]),
            (45.0, 0.0),
        )

    def test_mean_is_taken_over_errors_not_positions(self):
        error = static_position._mean_position_error_m(
            0.0,
            0.0,
            ((0.0, -1.0), (0.0, 1.0)),
        )
        self.assertGreater(error, 100_000.0)

    def _input(self, correction):
        timestamp = dt.datetime(
            2026,
            1,
            15,
            23,
            tzinfo=dt.timezone.utc,
        )
        location = Location("Warsaw", 52.2297, 21.0122, 100.0, timestamp)
        camera = Camera(
            CameraGeometry(10.0, 64, 48, ImageFormat.MONO8),
            CameraImageModel(),
        )
        actual = AccelerometerParameters(noise_stddev=np.zeros(3))
        return static_position.Input(
            camera=camera,
            sky=Sky.__new__(Sky),
            camera_to_body=Config.FRD_CAMERA_TO_BODY,
            true_accelerometer_parameters=actual,
            accelerometer_models={(location.name, 0): correction},
            locations=(location,),
            repetitions=1,
            random_seed=1234,
        )

    def test_uses_calibrated_sensor_and_solved_camera_attitude(self):
        class TrackingCorrection(AccelerometerParameters):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def correct(self, reading):
                self.calls += 1
                return super().correct(reading)

        class FakeRenderer:
            calls = 0

            def __init__(self, _sky, _camera):
                pass

            def render(self, observer, noise_seed):
                self.__class__.calls += 1
                return observer

        class FakeNavigator:
            calls = 0
            options = None

            def __init__(self, _sky, fov_range, **kwargs):
                self.__class__.options = kwargs

            def estimate_orientation(self, image, *_args):
                self.__class__.calls += 1
                return image

        correction = TrackingCorrection()
        with (
            patch.object(static_position, "Renderer", FakeRenderer),
            patch.object(static_position, "Navigator", FakeNavigator),
            patch.object(static_position, "_AZIMUTHS_DEG", (0.0,)),
            patch.object(static_position, "_SAMPLES_PER_POSE", 1),
        ):
            output = static_position.run(self._input(correction))

        self.assertEqual(correction.calls, 1)
        self.assertEqual(FakeRenderer.calls, 1)
        self.assertEqual(FakeNavigator.calls, 1)
        self.assertEqual(
            FakeNavigator.options,
            {
                "pattern_checking_stars": (
                    static_position._PATTERN_CHECKING_STARS
                ),
                "distortion": 0.0,
            },
        )
        self.assertEqual(static_position._PATTERN_CHECKING_STARS, 30)
        self.assertEqual(len(output.results), 1)
        result = output.results[0]
        self.assertNotIn("procedure", result)
        self.assertEqual(result["accepted_images"], 1)
        self.assertEqual(result["rejected_images"], 0)
        self.assertEqual(result["status"], "complete")
        self.assertLess(result["four_pose_error_m"], 1e-6)

    def test_averages_20_accelerometer_readings_for_each_image(self):
        reference = (
            body_from_ned(0.0, 60.0, 0.0)
            @ np.array([0.0, 0.0, -Config.GRAVITY])
        )

        class TrackingCorrection(AccelerometerParameters):
            def __init__(self):
                super().__init__()
                self.reading = None

            def correct(self, reading):
                self.reading = np.asarray(reading)
                return reference.copy()

        class FakeAccelerometer:
            calls = 0

            def __init__(self, _parameters, seed):
                self.seed = seed

            def measure(self, _attitude, gravity_ned=None):
                index = self.__class__.calls
                self.__class__.calls += 1
                return np.array([index, 2 * index, -index], dtype=float)

        class FakeRenderer:
            def __init__(self, _sky, _camera):
                pass

            def render(self, observer, noise_seed):
                return observer

        class FakeNavigator:
            def __init__(self, _sky, fov_range, **_kwargs):
                pass

            def estimate_orientation(self, image, *_args):
                return image

        correction = TrackingCorrection()
        with (
            patch.object(static_position, "Accelerometer", FakeAccelerometer),
            patch.object(static_position, "Renderer", FakeRenderer),
            patch.object(static_position, "Navigator", FakeNavigator),
            patch.object(static_position, "_AZIMUTHS_DEG", (0.0,)),
            patch.object(static_position, "_SAMPLES_PER_POSE", 1),
        ):
            output = static_position.run(self._input(correction))

        self.assertEqual(FakeAccelerometer.calls, 20)
        np.testing.assert_allclose(correction.reading, [9.5, 19.0, -9.5])
        self.assertEqual(output.results[0]["accepted_images"], 1)

    def test_failed_direction_stops_at_attempt_limit_and_is_incomplete(self):
        class FakeRenderer:
            def __init__(self, _sky, _camera):
                pass

            def render(self, _observer, noise_seed):
                return object()

        class FakeNavigator:
            def __init__(self, _sky, fov_range, **_kwargs):
                pass

            def estimate_orientation(self, _image, *_args):
                return Observer()

        correction = AccelerometerParameters()
        with (
            patch.object(static_position, "Renderer", FakeRenderer),
            patch.object(static_position, "Navigator", FakeNavigator),
            patch.object(static_position, "_AZIMUTHS_DEG", (0.0,)),
            patch.object(static_position, "_SAMPLES_PER_POSE", 1),
        ):
            output = static_position.run(self._input(correction))

        result = output.results[0]
        self.assertEqual(result["accepted_images"], 0)
        self.assertEqual(result["attempted_images"], 50)
        self.assertEqual(result["rejected_images"], 50)
        self.assertEqual(result["direction_attempted_images"], {"North": 50})
        self.assertEqual(result["direction_valid_images"], {"North": 0})
        self.assertEqual(result["incomplete_directions"], ("North",))
        self.assertEqual(result["status"], "insufficient_direction_samples")

    def test_retries_until_direction_reaches_valid_sample_target(self):
        class FakeRenderer:
            seeds = []

            def __init__(self, _sky, _camera):
                pass

            def render(self, observer, noise_seed):
                self.__class__.seeds.append(noise_seed)
                return observer

        class FakeNavigator:
            calls = 0
            timestamps = []

            def __init__(self, _sky, fov_range, **_kwargs):
                pass

            def estimate_orientation(self, image, timestamp, *_args):
                call = self.__class__.calls
                self.__class__.calls += 1
                self.__class__.timestamps.append(timestamp)
                return Observer() if call in (0, 2) else image

        correction = AccelerometerParameters()
        input = self._input(correction)
        with (
            patch.object(static_position, "Renderer", FakeRenderer),
            patch.object(static_position, "Navigator", FakeNavigator),
            patch.object(static_position, "_AZIMUTHS_DEG", (0.0,)),
            patch.object(static_position, "_SAMPLES_PER_POSE", 3),
            patch.object(
                static_position,
                "_MAXIMUM_ATTEMPTS_PER_DIRECTION",
                5,
            ),
        ):
            output = static_position.run(input)

        result = output.results[0]
        self.assertEqual(result["attempted_images"], 5)
        self.assertEqual(result["accepted_images"], 3)
        self.assertEqual(result["rejected_images"], 2)
        self.assertEqual(result["direction_attempted_images"], {"North": 5})
        self.assertEqual(result["direction_valid_images"], {"North": 3})
        self.assertEqual(result["incomplete_directions"], ())
        self.assertEqual(result["status"], "complete")
        self.assertEqual(
            [row["sample"] for row in output.observations],
            [1, 3, 4],
        )
        self.assertEqual(
            [row["direction_attempt"] for row in output.observations],
            [1, 3, 4],
        )
        self.assertEqual(len(set(FakeRenderer.seeds)), 5)
        self.assertEqual(len(set(FakeNavigator.timestamps)), 5)

    def test_replaces_outlier_and_uses_fixed_frame_block_per_direction(self):
        class OutlierCorrection(AccelerometerParameters):
            def __init__(self):
                super().__init__()
                self.calls = 0
                self.attitude = None

            def correct(self, _reading):
                tilt_deg = 2.5 if self.calls == 2 else 0.0
                self.calls += 1
                tilt = np.radians(tilt_deg)
                zenith_ned = np.array([
                    np.sin(tilt),
                    0.0,
                    -np.cos(tilt),
                ])
                return self.attitude @ zenith_ned

        class FakeRenderer:
            def __init__(self, _sky, _camera):
                pass

            def render(self, observer, noise_seed):
                return observer, noise_seed

        class FakeNavigator:
            def __init__(self, _sky, fov_range, **_kwargs):
                pass

        correction = OutlierCorrection()
        seeds = []
        timestamps = []

        def solve(_navigator, camera_to_body, _location, timestamp, image):
            observer, noise_seed = image
            actual_attitude = body_from_camera_observer(observer, camera_to_body)
            correction.attitude = actual_attitude
            timestamps.append(timestamp)
            seeds.append(noise_seed)
            return actual_attitude

        input = self._input(correction)
        with (
            patch.object(static_position, "Renderer", FakeRenderer),
            patch.object(static_position, "Navigator", FakeNavigator),
            patch.object(
                frames_module,
                "solve_body_attitude",
                side_effect=solve,
            ),
            patch.object(static_position, "_AZIMUTHS_DEG", (0.0, 90.0)),
            patch.object(static_position, "_SAMPLES_PER_POSE", 3),
            patch.object(
                static_position,
                "_MAXIMUM_ATTEMPTS_PER_DIRECTION",
                4,
            ),
        ):
            output = static_position.run(input)

        result = output.results[0]
        self.assertEqual(result["attempted_images"], 7)
        self.assertEqual(result["accepted_images"], 6)
        self.assertEqual(result["rejected_images"], 1)
        self.assertEqual(result["outlier_images"], 1)
        self.assertEqual(
            result["direction_attempted_images"],
            {"North": 4, "East": 3},
        )
        self.assertEqual(
            result["direction_valid_images"],
            {"North": 3, "East": 3},
        )
        self.assertEqual(result["incomplete_directions"], ())
        self.assertEqual(result["status"], "complete")
        self.assertEqual(
            [row["sample"] for row in output.observations],
            [0, 1, 3, 4, 5, 6],
        )
        self.assertEqual(
            [row["direction_attempt"] for row in output.observations],
            [0, 1, 3, 0, 1, 2],
        )
        self.assertEqual(
            seeds,
            [
                static_position.seed(
                    input.random_seed,
                    "position",
                    "Warsaw",
                    input.locations[0].observation_time.isoformat(),
                    sample,
                    "render",
                )
                for sample in range(7)
            ],
        )
        self.assertEqual(
            timestamps,
            [
                input.locations[0].observation_time
                + dt.timedelta(
                    seconds=(
                        sample * input.camera.image_model.exposure_time
                    )
                )
                for sample in range(7)
            ],
        )

    def test_outlier_shortfall_at_attempt_cap_is_incomplete(self):
        class OutlierCorrection(AccelerometerParameters):
            def __init__(self):
                super().__init__()
                self.calls = 0
                self.attitude = None

            def correct(self, _reading):
                tilt_deg = 2.5 if self.calls == 2 else 0.0
                self.calls += 1
                tilt = np.radians(tilt_deg)
                zenith_ned = np.array([
                    np.sin(tilt),
                    0.0,
                    -np.cos(tilt),
                ])
                return self.attitude @ zenith_ned

        class FakeRenderer:
            def __init__(self, _sky, _camera):
                pass

            def render(self, observer, noise_seed):
                return observer, noise_seed

        class FakeNavigator:
            def __init__(self, _sky, fov_range, **_kwargs):
                pass

        correction = OutlierCorrection()
        seeds = []
        timestamps = []

        def solve(_navigator, camera_to_body, _location, timestamp, image):
            observer, noise_seed = image
            actual_attitude = body_from_camera_observer(observer, camera_to_body)
            attempt = len(seeds)
            correction.attitude = actual_attitude
            timestamps.append(timestamp)
            seeds.append(noise_seed)
            return None if attempt == 3 else actual_attitude

        input = self._input(correction)
        with (
            patch.object(static_position, "Renderer", FakeRenderer),
            patch.object(static_position, "Navigator", FakeNavigator),
            patch.object(
                frames_module,
                "solve_body_attitude",
                side_effect=solve,
            ),
            patch.object(static_position, "_AZIMUTHS_DEG", (0.0,)),
            patch.object(static_position, "_SAMPLES_PER_POSE", 3),
            patch.object(
                static_position,
                "_MAXIMUM_ATTEMPTS_PER_DIRECTION",
                4,
            ),
        ):
            output = static_position.run(input)

        result = output.results[0]
        self.assertEqual(result["attempted_images"], 4)
        self.assertEqual(result["accepted_images"], 2)
        self.assertEqual(result["rejected_images"], 2)
        self.assertEqual(result["outlier_images"], 1)
        self.assertEqual(result["direction_attempted_images"], {"North": 4})
        self.assertEqual(result["direction_valid_images"], {"North": 2})
        self.assertEqual(result["incomplete_directions"], ("North",))
        self.assertEqual(result["status"], "insufficient_direction_samples")
        self.assertEqual(
            [row["sample"] for row in output.observations],
            [0, 1],
        )
        self.assertEqual(len(set(seeds)), 4)
        self.assertEqual(len(set(timestamps)), 4)

    def test_collects_25_samples_at_each_of_four_azimuths(self):
        class FakeRenderer:
            def __init__(self, _sky, _camera):
                pass

            def render(self, observer, noise_seed):
                self.__class__.seeds.append(noise_seed)
                return observer

            seeds = []

        class FakeNavigator:
            timestamps = []

            def __init__(self, _sky, fov_range, **_kwargs):
                pass

            def estimate_orientation(self, image, timestamp, *_args):
                self.__class__.timestamps.append(timestamp)
                return image

        correction = AccelerometerParameters()
        input = self._input(correction)
        with self.assertLogs(static_position.LOGGER, level="INFO") as logs:
            with (
                patch.object(static_position, "Renderer", FakeRenderer),
                patch.object(static_position, "Navigator", FakeNavigator),
            ):
                output = static_position.run(input)

        self.assertEqual(len(output.observations), 100)
        self.assertTrue(
            all("procedure" not in row for row in output.observations)
        )
        for azimuth in (0.0, 90.0, 180.0, 270.0):
            self.assertEqual(
                sum(row["azimuth_deg"] == azimuth for row in output.observations),
                25,
            )
        result = output.results[0]
        self.assertEqual(result["target_accepted_images"], 100)
        self.assertEqual(result["attempted_images"], 100)
        self.assertEqual(result["accepted_images"], 100)
        self.assertEqual(result["rejected_images"], 0)
        self.assertEqual(
            result["direction_attempted_images"],
            {"North": 25, "East": 25, "South": 25, "West": 25},
        )
        self.assertEqual(
            result["direction_valid_images"],
            {"North": 25, "East": 25, "South": 25, "West": 25},
        )
        self.assertEqual(result["incomplete_directions"], ())
        self.assertEqual(result["status"], "complete")
        self.assertEqual(
            [row["sample"] for row in output.observations],
            [block * 50 + attempt for block in range(4) for attempt in range(25)],
        )
        self.assertEqual(len(set(FakeRenderer.seeds)), 100)
        self.assertEqual(
            FakeRenderer.seeds,
            [
                static_position.seed(
                    input.random_seed,
                    "position",
                    "Warsaw",
                    input.locations[0].observation_time.isoformat(),
                    sample,
                    "render",
                )
                for sample in [block * 50 + attempt for block in range(4) for attempt in range(25)]
            ],
        )
        self.assertEqual(
            FakeNavigator.timestamps,
            [
                input.locations[0].observation_time
                + dt.timedelta(
                    seconds=(
                        sample * input.camera.image_model.exposure_time
                    )
                )
                for sample in [block * 50 + attempt for block in range(4) for attempt in range(25)]
            ],
        )
        acquisition_span = (
            FakeNavigator.timestamps[-1] - FakeNavigator.timestamps[0]
        ).total_seconds()
        self.assertAlmostEqual(
            acquisition_span,
            174 * input.camera.image_model.exposure_time,  # last slot of the West block
        )
        messages = "\n".join(logs.output)
        self.assertIn("Warsaw/North: 10/50 attempts", messages)
        self.assertIn("Warsaw/West: 25/50 attempts, 25/25 valid", messages)


if __name__ == "__main__":
    unittest.main()
