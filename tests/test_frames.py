import datetime as dt
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from common import Config
from experiments import frames as frames_module
from experiments.common import Location
from experiments.frames import BINNING, FrameStore, PlannedFrame, binned_readout, frame_attitudes
from sky_render import Camera, CameraGeometry, CameraImageModel, ImageFormat


class FakeRenderer:
    def __init__(self, _sky, camera):
        self.shape = (camera.geometry.height, camera.geometry.width)

    def render(self, _observer, noise_seed):
        pixels = np.random.default_rng(noise_seed).integers(0, 65536, self.shape, dtype=np.uint16)
        return Image.fromarray(pixels)


class FakeNavigator:
    def __init__(self, _sky, **_options):
        self.last_timings = {"match_ms": 1.0}


def fake_solve(_navigator, _camera_to_body, _location, _timestamp, image):
    value = int(np.asarray(image)[0, 0])
    return None if value % 2 else np.eye(3) * value  # odd pixel: unsolved


class FrameStoreTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(CameraGeometry(46.0, 64, 48, ImageFormat.MONO16), CameraImageModel())
        location = Location("Warsaw", 52.2297, 21.0122, 100.0, dt.datetime(2026, 1, 15, 23, tzinfo=dt.timezone.utc))
        self.plan = tuple(
            PlannedFrame(location, location.observation_time + dt.timedelta(seconds=i), 0.0, 60.0, 90.0 * i, 100 + i)
            for i in range(3)
        )

    def test_frames_round_trip_bit_exact_and_plan_is_checked(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(frames_module, "Sky", lambda **_: None), \
                patch.object(frames_module, "Renderer", FakeRenderer):
            store = FrameStore(Path(directory), self.camera, Config.FRD_CAMERA_TO_BODY, 7)
            store.render({"run": self.plan}, workers=1)
            images = list(store.read("run", self.plan))
            expected = [binned_readout(FakeRenderer(None, self.camera).render(None, f.noise_seed)) for f in self.plan]
            for image, reference in zip(images, expected):
                self.assertEqual(image.size, (64 // BINNING, 48 // BINNING))
                np.testing.assert_array_equal(np.asarray(image), np.asarray(reference))
            with self.assertRaises(ValueError):
                next(store.read("run", self.plan[:2]))
            other = FrameStore(Path(directory), self.camera, np.eye(3), 7)
            with self.assertRaises(ValueError):
                next(other.read("run", self.plan))

    def test_solutions_are_cached_per_navigator_options_and_match_a_fresh_solve(self):
        options = {"fov_range": (44, 48)}
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(frames_module, "Sky", lambda **_: None), \
                patch.object(frames_module, "Renderer", FakeRenderer), \
                patch.object(frames_module, "Navigator", FakeNavigator), \
                patch.object(frames_module, "solve_body_attitude", fake_solve):
            store = FrameStore(Path(directory), self.camera, Config.FRD_CAMERA_TO_BODY, 7)
            store.render({"run": self.plan}, workers=1)
            self.assertIsNone(store.solutions("run", self.plan, options))
            fresh = list(frame_attitudes(store, None, FakeNavigator(None), options, "run", self.plan,
                                         Config.FRD_CAMERA_TO_BODY))
            store.solve({"run": (self.plan, options)}, workers=1)
            cached = store.solutions("run", self.plan, options)
            self.assertEqual(len(cached), len(self.plan))
            for (attitude, timing), (expected, _) in zip(cached, fresh):
                self.assertEqual(attitude is None, expected is None)
                if expected is not None:
                    np.testing.assert_array_equal(attitude, expected)
                self.assertEqual(timing["match_ms"], 1.0)
            self.assertIsNone(store.solutions("run", self.plan, {"fov_range": (40, 60)}))

    def test_discarded_runs_keep_only_their_solutions(self):
        options = {"fov_range": (44, 48)}
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(frames_module, "Sky", lambda **_: None), \
                patch.object(frames_module, "Renderer", FakeRenderer), \
                patch.object(frames_module, "Navigator", FakeNavigator), \
                patch.object(frames_module, "solve_body_attitude", fake_solve):
            store = FrameStore(Path(directory), self.camera, Config.FRD_CAMERA_TO_BODY, 7)
            jobs = {"kept": (self.plan, options), "dropped": (self.plan, options)}
            store.prepare(jobs, discard_video=frozenset({"dropped"}), workers=1)
            self.assertTrue((Path(directory) / "kept.mkv").exists())
            self.assertFalse((Path(directory) / "dropped.mkv").exists())
            dropped = store.solutions("dropped", self.plan, options)
            kept = store.solutions("kept", self.plan, options)
            self.assertEqual([a is None for a, _ in dropped], [a is None for a, _ in kept])
            with patch.object(frames_module, "_render_solve_discard") as rerender:
                store.prepare(jobs, discard_video=frozenset({"dropped"}), workers=1)
                rerender.assert_not_called()  # cached solutions are enough


if __name__ == "__main__":
    unittest.main()
