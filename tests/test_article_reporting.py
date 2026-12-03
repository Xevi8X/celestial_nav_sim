import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PathCollection
from PIL import Image

from experiments.reporting import (
    ARTIFACT_FILENAMES,
    plot_accelerometer_convergence,
    plot_accelerometer_results,
    plot_magnetometer_parameter_errors,
    plot_magnetometer_results,
    plot_position_results,
    plot_renderer_histograms,
    _renderer_parameter_table,
    write_artifact_csv,
    write_records_csv,
    write_renderer_montage,
)
from sky_render import Camera, CameraGeometry, CameraImageModel, ImageFormat


class CsvReportingTests(unittest.TestCase):
    def test_renderer_parameter_table_includes_impulsive_noise(self):
        camera = Camera(
            CameraGeometry(
                fov=10.0, width=20, height=10, image_format=ImageFormat.MONO8,
            ),
            CameraImageModel(
                impulsive_noise_probability=0.02,
                impulsive_noise_sigma=5.0,
            ),
        )
        output = type("Output", (), {
            "fitted_cameras": (camera,), "camera": camera,
        })()

        rows = _renderer_parameter_table(output)
        values = {row["parameter"]: row for row in rows}
        self.assertEqual(
            values["Impulsive-noise probability"]["average"], 0.02,
        )
        self.assertEqual(
            values["Impulsive-noise scale"]["average"], 5.0,
        )
    def test_generic_writer_is_canonical_and_independent_of_mapping_order(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            first = root / "first.csv"
            second = root / "second.csv"
            write_records_csv(
                first,
                [
                    {
                        "value": np.float64(1.23456789),
                        "label": "trial",
                        "metadata": {"z": 2, "a": 1},
                    }
                ],
                float_precision=6,
            )
            write_records_csv(
                second,
                [
                    {
                        "metadata": {"a": 1, "z": 2},
                        "value": 1.23456789,
                        "label": "trial",
                    }
                ],
                float_precision=6,
            )

            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertNotIn(b"\r\n", first.read_bytes())
            with first.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows[0], ["label", "metadata", "value"])
            self.assertEqual(rows[1], ["trial", '{"a":1,"z":2}', "1.23457"])

    def test_named_writer_uses_article_name_and_appends_extra_fields(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = write_artifact_csv(
                temporary_directory,
                "position_results",
                [
                    {
                        "location": "Warsaw",
                        "four_pose_error_m": 4.25,
                        "individual_image_mean_error_m": 9.5,
                        "diagnostic": "accepted",
                    }
                ],
            )

            self.assertEqual(path.name, ARTIFACT_FILENAMES["position_results"])
            with path.open(newline="", encoding="utf-8") as stream:
                header = next(csv.reader(stream))
            self.assertEqual(header[-1], "diagnostic")
            self.assertEqual(header[:3], ["location", "latitude_deg", "longitude_deg"])

    def test_non_finite_csv_values_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            with self.assertRaisesRegex(ValueError, "non-finite"):
                write_records_csv(
                    Path(temporary_directory) / "bad.csv",
                    [{"value": float("nan")}],
                )


class EpsPlotTests(unittest.TestCase):
    @staticmethod
    def _assert_vector_eps(path):
        content = Path(path).read_text(encoding="latin-1")
        if not content.startswith("%!PS-Adobe"):
            raise AssertionError("output is not PostScript")
        if "%%BoundingBox:" not in content:
            raise AssertionError("EPS bounding box is missing")
        if "%%CreationDate: 1970-01-01T00:00:00Z" not in content:
            raise AssertionError("EPS metadata was not canonicalized")
        if "colorimage" in content:
            raise AssertionError("publication plot contains a raster image")

    def test_all_publication_plots_are_vector_eps(self):
        histogram = []
        for image_id in ("Image 1", "Image 2", "Image 3"):
            for source, offset in (("Real", 0.0), ("Rendered", 0.02)):
                for intensity in (0, 64, 128, 192, 255):
                    histogram.append(
                        {
                            "image_id": image_id,
                            "source": source,
                            "intensity": intensity,
                            "fraction": max(0.0, 0.2 - intensity / 2000 + offset),
                        }
                    )
        accelerometer = []
        for location_index, location in enumerate(("Warsaw", "Sydney")):
            for azimuth in (0.0, 90.0, 180.0, 270.0):
                accelerometer.append(
                    {
                        "location": location,
                        "azimuth_deg": azimuth,
                        "rotation_error_deg": 0.1 + location_index * 0.02,
                        "scale_rmse": 0.003 + azimuth / 180000,
                        "bias_error_mps2": 0.01 + azimuth / 36000,
                        "accepted_observations": 20 + int(azimuth / 90),
                    }
                )
        magnetometer = [
            {
                "location": location,
                "procedure": procedure,
                "vector_error_ut": 0.2 + procedure_index * 0.1,
                "heading_error_deg": 0.4 + procedure_index * 0.2,
            }
            for location in ("Warsaw", "Sydney")
            for procedure_index, procedure in enumerate(
                ("Uncalibrated", "Complete pattern", "Constrained turn")
            )
        ]
        position = [
            {
                "location": location,
                "individual_image_mean_error_m": 20 + index,
                "four_pose_error_m": 5 + index,
            }
            for index, location in enumerate(("Warsaw", "Sydney"))
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            paths = (
                plot_renderer_histograms(histogram, root / "histogram.eps", ("A", "B", "C")),
                plot_accelerometer_results(accelerometer, root / "accel.eps"),
                plot_magnetometer_results(magnetometer, root / "mag.eps"),
                plot_position_results(position, root / "position.eps"),
            )
            for path in paths:
                with self.subTest(path=path.name):
                    self._assert_vector_eps(path)
                    png = path.with_suffix(".png")
                    self.assertTrue(png.is_file())
                    with Image.open(png) as image:
                        self.assertEqual(image.format, "PNG")
                        self.assertGreater(image.width, 0)
                        self.assertGreater(image.height, 0)

    def test_same_plot_records_produce_identical_eps_bytes(self):
        records = [
            {
                "location": "Warsaw",
                "individual_image_mean_error_m": 12.0,
                "four_pose_error_m": 3.0,
            }
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            first = plot_position_results(records, root / "first.eps")
            second = plot_position_results(records, root / "second.eps")
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertEqual(
                first.with_suffix(".png").read_bytes(),
                second.with_suffix(".png").read_bytes(),
            )


class PlotLayoutTests(unittest.TestCase):
    @staticmethod
    def _capture_figure(plotter, records):
        """Capture a plot before the normal save helper clears its figure."""

        with patch("experiments.reporting._save_vector_eps") as save:
            save.side_effect = lambda figure, path: Path(path)
            plotter(records, Path("unused.eps"))
        return save.call_args.args[0]

    def assert_common_legend_below(self, figure):
        visible_axes = [axis for axis in figure.axes if axis.get_visible()]
        self.assertEqual(len(figure.legends), 1)
        self.assertTrue(all(axis.get_legend() is None for axis in visible_axes))

        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        renderer = canvas.get_renderer()
        legend_top = figure.legends[0].get_window_extent(renderer).y1
        axes_bottom = min(axis.get_window_extent(renderer).y0 for axis in visible_axes)
        self.assertLess(legend_top, axes_bottom)

    def assert_grid_on_every_axis(self, figure):
        for axis in (axis for axis in figure.axes if axis.get_visible()):
            gridlines = axis.get_xgridlines() + axis.get_ygridlines()
            self.assertTrue(
                any(line.get_visible() for line in gridlines),
                f"grid is disabled on axis {axis.get_ylabel()!r}",
            )

    def test_renderer_histograms_use_line_styles_and_common_legend(self):
        records = []
        for image_index, image_id in enumerate(("Image 1", "Image 2", "Image 3"), 1):
            for source, multiplier in (("Real", 1.0), ("Rendered", 0.8)):
                for intensity, fraction in ((0, 0.01), (128, 0.04), (255, 0.02)):
                    records.append(
                        {
                            "image_id": image_id,
                            "source": source,
                            "intensity": intensity,
                            "fraction": fraction * image_index * multiplier,
                        }
                    )

        figure = self._capture_figure(
            lambda rows, path: plot_renderer_histograms(rows, path, ("A", "B", "C")), records)

        self.assertEqual(len(figure.axes), 3)
        self.assertTrue(
            all(
                len(axis.lines) == 2
                and len({line.get_linestyle() for line in axis.lines}) == 2
                for axis in figure.axes
            )
        )
        self.assertEqual(len({axis.get_ylim() for axis in figure.axes}), 1)
        self.assertEqual(
            [
                (
                    axis.get_subplotspec().rowspan.start,
                    axis.get_subplotspec().colspan.start,
                )
                for axis in figure.axes
            ],
            [(0, 0), (0, 1), (0, 2)],  # one row of panels (current article layout)
        )
        width, height = figure.get_size_inches()
        self.assertGreater(width, height)
        self.assert_common_legend_below(figure)
        self.assert_grid_on_every_axis(figure)

    def test_accelerometer_shows_samples_used_instead_of_time(self):
        records = [
            {
                "location": location,
                "azimuth_deg": azimuth,
                "rotation_error_deg": 0.1 + location_index * 0.02,
                "scale_rmse": 0.003 + azimuth / 180000,
                "bias_error_mps2": 0.01 + azimuth / 36000,
                "accepted_observations": 20 + int(azimuth / 90),
            }
            for location_index, location in enumerate(("Warsaw", "Sydney"))
            for azimuth in (0.0, 90.0, 180.0, 270.0)
        ]

        figure = self._capture_figure(plot_accelerometer_results, records)

        labels = [axis.get_ylabel() for axis in figure.axes]
        self.assertEqual(len(figure.axes), 4)
        self.assertEqual(
            {
                (
                    axis.get_subplotspec().rowspan.start,
                    axis.get_subplotspec().colspan.start,
                )
                for axis in figure.axes
            },
            {(0, 0), (0, 1), (1, 0), (1, 1)},
        )
        self.assertIn("Samples used", labels)
        self.assertNotIn("Calibration time (s)", labels)
        self.assertTrue(
            all(
                axis.collections
                and all(isinstance(artist, PathCollection) for artist in axis.collections)
                for axis in figure.axes
            )
        )
        marker_paths = {
            collection.get_paths()[0].vertices.tobytes()
            for collection in figure.axes[0].collections
        }
        self.assertEqual(len(marker_paths), 4)
        self.assertEqual(
            figure.legends[0].get_title().get_text(),
            "Initial direction",
        )
        self.assertEqual(
            [text.get_text() for text in figure.legends[0].get_texts()],
            ["North", "East", "South", "West"],
        )
        self.assert_common_legend_below(figure)
        self.assert_grid_on_every_axis(figure)

    def test_accelerometer_convergence_is_a_logarithmic_vertical_stack(self):
        records = [
            {
                "accepted_observations": sample,
                "rotation_error_deg": 10.0 / sample,
                "scale_rmse": 0.1 / sample,
                "bias_error_mps2": 1.0 / sample,
            }
            for sample in range(4, 11)
        ]

        figure = self._capture_figure(
            plot_accelerometer_convergence,
            records,
        )

        self.assertEqual(len(figure.axes), 3)
        self.assertEqual(
            [
                (
                    axis.get_subplotspec().rowspan.start,
                    axis.get_subplotspec().colspan.start,
                )
                for axis in figure.axes
            ],
            [(0, 0), (1, 0), (2, 0)],
        )
        self.assertTrue(all(axis.get_yscale() == "log" for axis in figure.axes))
        self.assertEqual(figure.axes[-1].get_xlabel(), "Accepted samples")
        self.assertTrue(all(len(axis.lines) == 1 for axis in figure.axes))
        self.assert_grid_on_every_axis(figure)

    def test_magnetometer_uses_common_legend_below_and_grids(self):
        records = [
            {
                "location": location,
                "procedure": procedure,
                "vector_error_ut": 0.2 + procedure_index * 0.1,
                "heading_error_deg": 0.4 + procedure_index * 0.2,
            }
            for location in ("Warsaw", "Sydney")
            for procedure_index, procedure in enumerate(
                ("Uncalibrated", "Complete pattern", "Constrained turn")
            )
        ]

        figure = self._capture_figure(plot_magnetometer_results, records)

        self.assertEqual(
            len({patch.get_hatch() for patch in figure.axes[0].patches}),
            3,
        )
        self.assertEqual(
            [text.get_text() for text in figure.legends[0].get_texts()],
            ["Uncalibrated", "One turn", "Full pattern"],
        )
        self.assert_common_legend_below(figure)
        self.assert_grid_on_every_axis(figure)

    def test_magnetometer_caps_overflowing_errors_and_labels_them(self):
        records = [
            {
                "location": "Warsaw",
                "procedure": "Uncalibrated",
                "vector_error_ut": 1.0,
                "heading_error_deg": 3.25,
            },
            {
                "location": "Warsaw",
                "procedure": "Complete pattern",
                "vector_error_ut": 0.1,
                "heading_error_deg": 0.5,
            },
        ]

        figure = self._capture_figure(plot_magnetometer_results, records)
        axis = figure.axes[0]

        self.assertEqual(axis.get_ylim(), (0.0, 0.5))
        self.assertEqual(
            [patch.get_height() for patch in axis.patches],
            [0.5, 0.5],
        )
        self.assertIn("↑ 3.25°", [text.get_text() for text in axis.texts])

    def test_magnetometer_parameter_errors_are_a_vertical_stack(self):
        records = [
            {
                "location": location,
                "rotation_error_deg": 0.01 + index * 0.01,
                "scale_rmse": 0.0001 + index * 0.0001,
                "bias_error_ut": 0.02 + index * 0.01,
            }
            for index, location in enumerate(("Warsaw", "Sydney"))
        ]

        figure = self._capture_figure(
            plot_magnetometer_parameter_errors,
            records,
        )

        self.assertEqual(len(figure.axes), 3)
        self.assertEqual(
            [
                (
                    axis.get_subplotspec().rowspan.start,
                    axis.get_subplotspec().colspan.start,
                )
                for axis in figure.axes
            ],
            [(0, 0), (1, 0), (2, 0)],
        )
        self.assertTrue(all(len(axis.patches) == 2 for axis in figure.axes))
        self.assert_grid_on_every_axis(figure)

    def test_static_position_uses_separate_scales_and_one_blue_dotted_style(self):
        records = [
            {
                "location": location,
                "individual_image_mean_error_m": 200 + index * 20,
                "four_pose_error_m": 5 + index,
            }
            for index, location in enumerate(("Warsaw", "Sydney"))
        ]

        figure = self._capture_figure(plot_position_results, records)

        self.assertEqual(len(figure.axes), 2)
        self.assertIn(
            "Combined accepted-sample error",
            [axis.get_title() for axis in figure.axes],
        )
        self.assertEqual(
            len({patch.get_hatch() for patch in figure.axes[0].patches}),
            1,
        )
        self.assertEqual(
            len({patch.get_facecolor() for patch in figure.axes[0].patches}),
            1,
        )
        self.assertNotEqual(figure.axes[0].get_ylim(), figure.axes[1].get_ylim())
        self.assertFalse(figure.legends)
        self.assert_grid_on_every_axis(figure)


class MontageTests(unittest.TestCase):
    def test_montage_writes_deterministic_png_and_optional_eps_wrapper(self):
        image = np.arange(64, dtype=np.uint16).reshape(8, 8) * 100
        records = [
            {
                "image_id": "Image 1",
                "real_image": Image.fromarray(image),
                "rendered_image": Image.fromarray(np.flipud(image)),
                "marked_image": Image.fromarray(image),
            },
            {
                "image_id": "Image 2",
                "real_image": Image.fromarray(np.fliplr(image)),
                "rendered_image": Image.fromarray(image),
                "marked_image": Image.fromarray(np.flipud(image)),
            },
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            png, eps = write_renderer_montage(
                records,
                root / "montage.png",
                eps_path=root / "montage.eps",
                panel_width=64,
            )
            duplicate, _ = write_renderer_montage(
                records,
                root / "duplicate.png",
                panel_width=64,
            )

            self.assertEqual(png.read_bytes(), duplicate.read_bytes())
            with Image.open(png) as output:
                self.assertEqual(output.mode, "RGB")
                self.assertEqual(output.width, 264)
                self.assertGreater(output.height, 198)  # third row: marked images
            self.assertIsNotNone(eps)
            self.assertTrue(eps.read_bytes().startswith(b"%!PS-Adobe"))


if __name__ == "__main__":
    unittest.main()
