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
from experiments.frames import FrameStore, PlannedFrame, binned_readout
from sky_render import Camera, CameraGeometry, CameraImageModel, ImageFormat


class FakeRenderer:
    def __init__(self, _sky, camera):
        self.shape = (camera.geometry.height, camera.geometry.width)

    def render(self, _observer, noise_seed):
        pixels = np.random.default_rng(noise_seed).integers(0, 65536, self.shape, dtype=np.uint16)
        return Image.fromarray(pixels)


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
                self.assertEqual(image.size, (32, 24))  # 2x2-binned 64x48 frame
                np.testing.assert_array_equal(np.asarray(image), np.asarray(reference))
            with self.assertRaises(ValueError):
                next(store.read("run", self.plan[:2]))
            other = FrameStore(Path(directory), self.camera, np.eye(3), 7)
            with self.assertRaises(ValueError):
                next(other.read("run", self.plan))


if __name__ == "__main__":
    unittest.main()
