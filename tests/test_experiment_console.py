import json
import io
import os
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import pandas as pd

import console
from src.experiment_console import runner
from src.experiment_console.benchmark import build_variant_matrix
from src.experiment_console.config import (
    parse_tile_shape,
    resolve_experiment_config,
)
from src.experiment_console.estimates import estimate_experiment
from src.experiment_console.optimization import (
    build_batch_size_sweep,
    load_recommended_settings,
    make_profile_settings,
    optimization_summary,
    save_recommendation,
    select_fastest_stable_profile,
)
from src.experiment_console.profiling import classify_pipeline
from src.experiment_console.telemetry import (
    HardwareTelemetry,
    sample_gpu_telemetry,
)
from src.experiment_console.tile_cache import (
    build_cache_spec,
    build_tile_cache,
    cache_is_complete,
    estimate_cache_bytes,
    plan_tile_cache,
)
from src.experiment_console.empty_tiles import (
    EmptyTileEpochSampler,
    inspect_training_tiles,
    select_epoch_tiles,
    select_training_validation_rows,
)
from src.experiment_console.reports import (
    compare_experiments,
    write_comparison_report,
)
from src.experiment_console.selection import (
    nested_stratified_order,
    select_image_subset,
    tile_rows_for_selection,
)
from src.experiment_console.state import (
    ExperimentLock,
    QueueStore,
    process_is_alive,
)
from src.tiling import extract_rect_tile, iter_tile_positions, stitch


class ExperimentConfigurationTests(unittest.TestCase):
    def test_rectangular_shapes_and_invalid_values(self):
        self.assertEqual(parse_tile_shape("256x512"), (256, 512))
        self.assertEqual(parse_tile_shape("256"), (256, 256))
        with self.assertRaisesRegex(ValueError, "divisible by 32"):
            parse_tile_shape("250x512")
        with self.assertRaisesRegex(ValueError, "must be integers"):
            parse_tile_shape((256.5, 512))
        with self.assertRaisesRegex(ValueError, "positive"):
            parse_tile_shape("0x512")

    def test_custom_epoch_and_dataset_percentages_resolve(self):
        config = resolve_experiment_config("M04", {
            "epochs": 3,
            "train_percent": 37.5,
            "val_percent": 50,
            "tile_shape": "256x512",
        })
        self.assertEqual(config["training"]["epochs"], 3)
        self.assertEqual(config["data"]["train_percent"], 37.5)
        self.assertEqual(config["data"]["val_percent"], 50)
        self.assertEqual(config["data"]["tile_shape"], [256, 512])
        self.assertEqual(config["inference"]["stride"], [192, 384])
        for invalid in (0, 100.1, float("nan")):
            with self.subTest(percent=invalid), self.assertRaises(ValueError):
                resolve_experiment_config("M04", {"train_percent": invalid})
        with self.assertRaisesRegex(ValueError, "epochs must be an integer"):
            resolve_experiment_config("M04", {"epochs": 1.5})

    def test_training_efficiency_controls_resolve_and_reject_invalid_values(self):
        config = resolve_experiment_config("M04", {
            "epochs": 5,
            "freeze_encoder_epochs": 2,
            "empty_fraction": 0.3,
            "val_every": 2,
            "train_val_percent": 25,
        })
        training = config["training"]
        self.assertEqual(training["freeze_encoder_epochs"], 2)
        self.assertEqual(training["empty_fraction"], 0.3)
        self.assertEqual(training["val_every"], 2)
        self.assertEqual(training["validation_subset_percent"], 25)
        for overrides in (
            {"empty_fraction": -0.1},
            {"empty_fraction": 1.1},
            {"val_every": 0},
            {"train_val_percent": 0},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                resolve_experiment_config("M04", overrides)


class BenchmarkPlanningTests(unittest.TestCase):
    def test_batch_variants_keep_effective_batch_near_sixteen(self):
        variants = build_variant_matrix(
            "M04", [2, 4, 8, 12, 16, 20], [0], [True], [True], [True])
        effective = {row["batch_size"]: row["effective_batch_size"] for row in variants}
        self.assertEqual(effective[2], 16)
        self.assertEqual(effective[4], 16)
        self.assertEqual(effective[8], 16)
        self.assertEqual(effective[12], 12)
        self.assertEqual(effective[16], 16)
        self.assertEqual(effective[20], 20)


class GpuOptimizationPlanningTests(unittest.TestCase):
    def test_batch_sweep_caps_custom_sizes_and_extends_only_to_requested_maximum(self):
        self.assertEqual(
            build_batch_size_sweep(40), [2, 4, 8, 12, 16, 24, 32, 40])
        self.assertEqual(
            build_batch_size_sweep(128),
            [2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128])
        with self.assertRaisesRegex(ValueError, "at least 2"):
            build_batch_size_sweep(1)

    def test_effective_batch_and_behavior_changes_are_recorded(self):
        original = {
            "batch_size": 4,
            "gradient_accumulation_steps": 4,
            "effective_batch_size": 16,
            "optimizer": "AdamW",
        }
        preserved = make_profile_settings(original, 8, 16)
        changed = make_profile_settings(original, 24, 16)
        self.assertEqual(preserved["gradient_accumulation_steps"], 2)
        self.assertEqual(preserved["effective_batch_size"], 16)
        self.assertFalse(preserved["effective_batch_changed"])
        self.assertTrue(preserved["physical_batch_changed"])
        self.assertEqual(changed["effective_batch_size"], 24)
        self.assertTrue(changed["effective_batch_changed"])

    def test_only_safe_profiles_can_be_selected(self):
        unsafe = {
            "status": "passed",
            "safe_vram_headroom": False,
            "end_to_end_samples_per_second": 100,
        }
        safe = {
            "status": "passed",
            "safe_vram_headroom": True,
            "end_to_end_samples_per_second": 25,
        }
        fastest = select_fastest_stable_profile([unsafe, safe])
        self.assertIs(fastest, safe)
        with self.assertRaisesRegex(ValueError, "No profile completed"):
            select_fastest_stable_profile([unsafe])

    def test_recommendation_round_trip_and_duration_comparison(self):
        original = {
            "batch_size": 4,
            "gradient_accumulation_steps": 4,
            "effective_batch_size": 16,
            "optimizer": "AdamW",
            "gradient_checkpointing": True,
            "workers": 2,
            "pin_memory": True,
            "persistent_workers": True,
            "prefetch_factor": 2,
            "amp": True,
            "channels_last": True,
            "cudnn_benchmark": False,
            "effective_batch_changed": False,
            "physical_batch_changed": False,
        }
        settings = make_profile_settings(
            original, 8, 16, gradient_checkpointing=False)
        with tempfile.TemporaryDirectory() as temporary:
            path = save_recommendation(
                "M04", settings,
                {"end_to_end_samples_per_second": 20.0},
                original_settings=original,
                root=temporary)
            self.assertTrue(path.is_file())
            loaded, document = load_recommended_settings("M04", temporary)
        self.assertEqual(loaded["batch_size"], 8)
        self.assertEqual(loaded["gradient_accumulation_steps"], 2)
        self.assertEqual(document["model_id"], "M04")
        self.assertTrue(document["optimization_behavior_changes"][
            "physical_batch_changed"])

        profiles = [
            {
                "phase": "original",
                "end_to_end_samples_per_second": 10,
                "validation_samples_per_second": 5,
                "peak_allocated_gib": 1.0,
                "peak_reserved_gib": 1.2,
            },
        ]
        recommendation = {
            "settings": settings,
            "end_to_end_samples_per_second": 20,
            "validation_samples_per_second": 10,
            "peak_allocated_gib": 1.1,
            "peak_reserved_gib": 1.3,
            "optimizer_state_gib": 0.02,
        }
        summary = optimization_summary(
            "M04", original, recommendation, profiles,
            full_train_tiles=100, full_validation_tiles=50, epochs=40)
        self.assertEqual(summary["speedup_factor"], 2)
        self.assertEqual(summary["original_estimated_seconds_per_epoch"], 26)
        self.assertEqual(summary["optimized_estimated_seconds_per_epoch"], 13)
        self.assertEqual(summary["revised_training_duration_hours"], 13 * 40 / 3600)

    def test_optimize_dry_run_never_queries_or_uses_cuda(self):
        output = io.StringIO()
        with (redirect_stdout(output),
              mock.patch.object(console, "_gpu_info") as gpu_info,
              mock.patch.object(console, "run_gpu_optimization") as run_optimization):
            self.assertEqual(
                console.main(["optimize", "--model", "M04", "--dry-run"]), 0)
        gpu_info.assert_not_called()
        run_optimization.assert_not_called()
        self.assertIn("DRY RUN", output.getvalue())

    def test_optimized_recommendation_is_merged_under_explicit_overrides(self):
        recommended_settings = {
            "batch_size": 4,
            "gradient_accumulation_steps": 4,
            "gradient_checkpointing": False,
            "workers": 1,
            "pin_memory": True,
            "persistent_workers": True,
            "prefetch_factor": 1,
            "amp": True,
            "channels_last": False,
            "cudnn_benchmark": True,
        }
        captured = []

        def fake_plan(model_id, overrides, config_path=None):
            captured.append(dict(overrides))
            return {
                "model_id": model_id,
                "config": {},
                "train_selection": {},
                "validation_selection": {},
            }

        args = SimpleNamespace(optimized=True, epochs=5, batch_size=8)
        with (mock.patch.object(
                    console, "load_recommended_settings",
                    return_value=(recommended_settings, {"model_id": "M04"})),
              mock.patch.object(console, "plan_experiment", side_effect=fake_plan),
              mock.patch.object(console, "estimate_experiment", return_value={}),
              mock.patch.object(console, "_available_vram", return_value=None)):
            console._prepare_plans(args, ["M04"])
        self.assertEqual(captured[0]["batch_size"], 8)
        self.assertEqual(captured[0]["epochs"], 5)
        self.assertEqual(captured[0]["gradient_accumulation_steps"], 4)
        self.assertTrue(captured[0]["cudnn_benchmark"])
        self.assertEqual(captured[0]["workers"], 1)

    def test_profile_verdict_uses_loader_wait_and_sampled_utilization(self):
        data_bound = classify_pipeline(
            data_wait_seconds_per_batch=0.08,
            gpu_compute_seconds_per_batch=0.10,
            mean_gpu_utilization_percent=45)
        gpu_bound = classify_pipeline(
            data_wait_seconds_per_batch=0.01,
            gpu_compute_seconds_per_batch=0.10,
            mean_gpu_utilization_percent=96)
        self.assertEqual(data_bound["verdict"], "data-bound")
        self.assertAlmostEqual(data_bound["data_wait_fraction"], 0.08 / 0.18)
        self.assertEqual(gpu_bound["verdict"], "GPU-bound")

    def test_profile_dry_run_does_not_query_gpu(self):
        output = io.StringIO()
        with (redirect_stdout(output),
              mock.patch.object(console, "_gpu_info") as gpu_info,
              mock.patch.object(console, "run_pipeline_profile") as profile_run):
            self.assertEqual(
                console.main(["profile", "--model", "M04", "--dry-run"]), 0)
        gpu_info.assert_not_called()
        profile_run.assert_not_called()
        self.assertIn("DRY RUN", output.getvalue())

    def test_matching_optimization_measurements_drive_runtime_estimate(self):
        config = resolve_experiment_config("M04", {})
        settings = {
            "batch_size": config["training"]["batch_size"],
            "gradient_accumulation_steps": (
                config["training"]["gradient_accumulation_steps"]),
            "gradient_checkpointing": config["model"]["gradient_checkpointing"],
            "workers": config["data"]["num_workers"],
            "pin_memory": config["training"]["pin_memory"],
            "persistent_workers": config["training"]["persistent_workers"],
            "prefetch_factor": config["training"]["prefetch_factor"],
            "amp": config["training"]["amp"],
            "channels_last": config["training"]["channels_last"],
            "cudnn_benchmark": config["training"].get("cudnn_benchmark", False),
            "optimizer": config["training"]["optimizer"],
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "M04.yaml"
            path.write_text(json.dumps({
                "model_id": "M04",
                "settings": settings,
                "metrics": {
                    "tile_shape": config["data"]["tile_shape"],
                    "end_to_end_samples_per_second": 20,
                    "validation_samples_per_second": 10,
                    "peak_reserved_gib": 1.2,
                },
            }), encoding="utf-8")
            with (mock.patch(
                    "src.experiment_console.estimates.recommendation_path",
                    return_value=path),
                  mock.patch(
                    "src.experiment_console.estimates._smoke_results",
                    return_value={"M04": {"train_step_seconds_median": 0.1,
                                          "validation_step_seconds_median": 0.1,
                                          "batch_size": 4,
                                          "peak_allocated_gib": 0.5}})):
                estimate = estimate_experiment(
                    config, {"selected_tiles": 100}, {"selected_tiles": 50})
        self.assertEqual(estimate["source"], "user-run GPU optimizer profile")
        self.assertEqual(estimate["estimated_seconds_per_epoch"], 13)


class HardwareTelemetryTests(unittest.TestCase):
    def test_nvidia_smi_values_are_parsed_without_gpu_access(self):
        values = [
            "2026/01/01 12:00:00.000",
            "92",
            "87",
            "1500",
            "65.5",
            "P2",
            "Active",
            "Not Active",
            "Not Active",
        ]
        with mock.patch(
                "src.experiment_console.telemetry._query_nvidia_smi",
                return_value=values):
            sample = sample_gpu_telemetry()
        self.assertEqual(sample["gpu_utilization_percent"], 92)
        self.assertEqual(sample["temperature_c"], 87)
        self.assertEqual(sample["sm_clock_mhz"], 1500)
        self.assertEqual(sample["power_state"], "P2")
        self.assertTrue(sample["thermal_throttle"])

    def test_hardware_stats_persist_and_warn_on_throttling(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "hardware_stats.json"
            telemetry = HardwareTelemetry(path)
            telemetry.samples.append({
                "temperature_c": 86,
                "sm_clock_mhz": 1200,
                "gpu_utilization_percent": 80,
                "thermal_throttle": True,
                "power_brake": True,
            })
            telemetry._persist()
            document = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(document["summary"]["max_temperature_c"], 86)
        self.assertEqual(document["summary"]["mean_sm_clock_mhz"], 1200)
        warnings = telemetry.throttling_warnings()
        self.assertTrue(any("thermal slowdown" in value for value in warnings))
        self.assertTrue(any("power-brake" in value for value in warnings))


class DatasetSelectionTests(unittest.TestCase):
    def setUp(self):
        self.records = []
        for signature, count in (
            ("normal", 50), ("1", 20), ("2", 2), ("3", 20), ("4", 8),
        ):
            self.records.extend(
                {"image_id": f"{signature}_{index}.jpg", "signature": signature}
                for index in range(count)
            )

    def test_selection_is_reproducible_nested_and_stratified(self):
        order = nested_stratified_order(self.records, 42)
        smaller = select_image_subset(self.records, 20, 42, (256, 512), (256, 1600))
        larger = select_image_subset(self.records, 50, 42, (256, 512), (256, 1600))
        repeated = select_image_subset(self.records, 20, 42, (256, 512), (256, 1600))
        self.assertEqual(smaller["image_ids"], repeated["image_ids"])
        self.assertLessEqual(set(smaller["image_ids"]), set(larger["image_ids"]))
        self.assertEqual(len(order), len(self.records))
        self.assertEqual(smaller["selected_images"], 20)
        self.assertEqual(smaller["selected_tiles"], 80)
        self.assertEqual(smaller["normal_images"], 10)
        self.assertEqual(smaller["defective_images"], 10)
        self.assertLessEqual(abs(smaller["class_positive_images"]["class_1"] - 4), 1)
        self.assertLessEqual(abs(smaller["class_positive_images"]["class_3"] - 4), 1)

    def test_rectangular_tiles_are_generated_from_selected_image_ids(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tiles.csv"
            path.write_text("image_id,split,x,y\n", encoding="utf-8")
            selection = select_image_subset(
                self.records, 5, 42, (256, 512), (256, 1600))
            rows = tile_rows_for_selection(path, selection, "train")
        self.assertEqual(len(rows), selection["selected_images"] * 4)
        self.assertEqual(
            {row["image_id"] for row in rows}, set(selection["image_ids"]))
        self.assertTrue(all(row["split"] == "train" for row in rows))

    def test_square_training_grid_avoids_overlapping_flush_edge_tiles(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tiles.csv"
            path.write_text(
                "image_id,split,x,y\n"
                "one.jpg,train,0,0\n"
                "one.jpg,train,256,0\n"
                "one.jpg,train,512,0\n"
                "one.jpg,train,768,0\n"
                "one.jpg,train,1024,0\n"
                "one.jpg,train,1280,0\n"
                "one.jpg,train,1344,0\n",
                encoding="utf-8")
            rows = tile_rows_for_selection(
                path,
                {
                    "image_ids": ["one.jpg"],
                    "tile_shape": [256, 256],
                    "image_shape": [256, 1600],
                },
                "train")
        self.assertEqual([row["x"] for row in rows],
                         [0, 256, 512, 768, 1024, 1280, 1536])
        self.assertEqual(len(rows), 7)


class TileCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.images = self.root / "images"
        self.masks = self.root / "masks"
        self.images.mkdir()
        self.masks.mkdir()
        self.splits = self.root / "splits.csv"
        self.tiles = self.root / "tiles.csv"
        split_rows = [
            ("train_defect.png", "train", "1"),
            ("train_normal.png", "train", "normal"),
            ("val_defect.png", "val", "2"),
            ("test_secret.png", "test", "4"),
        ]
        self.splits.write_text(
            "image_id,split,signature\n" + "".join(
                f"{image_id},{split},{signature}\n"
                for image_id, split, signature in split_rows),
            encoding="utf-8")
        self.tiles.write_text("image_id,split,x,y\n", encoding="utf-8")
        for image_id, split, _ in split_rows:
            image = np.full((32, 64), 100, dtype=np.uint8)
            mask = np.zeros((32, 64, 4), dtype=np.uint8)
            if split != "test":
                mask[0:2, 0:3, 0] = 255
            image_path = self.images / image_id
            mask_path = self.masks / image_id
            self.assertTrue(cv2.imwrite(str(image_path), image))
            self.assertTrue(cv2.imwrite(str(mask_path), mask))
        self.config = {
            "data": {
                "splits_csv": str(self.splits),
                "tiles_csv": str(self.tiles),
                "img_dir": str(self.images),
                "multilabel_mask_dir": str(self.masks),
                "tile_shape": [32, 32],
                "image_shape": [32, 64],
                "use_clahe": False,
            },
            "training": {"seed": 42},
        }
        self.output = self.root / "outputs"

    def tearDown(self):
        self.temporary.cleanup()

    def test_cache_size_key_and_plan_include_only_train_validation(self):
        spec = build_cache_spec(
            self.config, tile_shape=(32, 32), root=self.root)
        self.assertEqual(spec["spec"]["tile_count"], 6)
        self.assertEqual(estimate_cache_bytes(spec), 6 * 32 * 32 * 5)
        self.assertNotIn(
            str((self.images / "test_secret.png").resolve()),
            {row["path"] for row in spec["source_manifest"]["source_files"]})
        clahe_spec = build_cache_spec(
            self.config, tile_shape=(32, 32), clahe=True, root=self.root)
        self.assertNotEqual(spec["key"], clahe_spec["key"])
        plan = plan_tile_cache(
            self.config, tile_shape=(32, 32), output_root=self.output,
            disk_margin=1.0)
        self.assertTrue(plan["sufficient_space"])
        self.assertFalse(plan["test_split_used"])
        with self.assertRaisesRegex(ValueError, "non-overlapping tiles"):
            build_cache_spec(
                self.config, tile_shape=(32, 32), stride=(32, 16), root=self.root)

    def test_cache_build_resumes_and_dataset_reads_memmap_tiles(self):
        real_imread = cv2.imread
        read_images = set()

        def fail_on_second_source_image(path, flags):
            candidate = Path(path)
            if candidate.parent == self.images:
                read_images.add(candidate.name)
                if len(read_images) > 1:
                    raise OSError("simulated interrupted cache build")
            return real_imread(path, flags)

        with mock.patch(
                "src.experiment_console.tile_cache.cv2.imread",
                side_effect=fail_on_second_source_image):
            with self.assertRaisesRegex(OSError, "simulated interrupted"):
                build_tile_cache(
                    self.config, tile_shape=(32, 32), output_root=self.output,
                    disk_margin=1.0, progress_interval=1)

        spec = build_cache_spec(
            self.config, tile_shape=(32, 32), root=Path("F:\\steel surface defect"))
        with mock.patch("src.experiment_console.tile_cache.cv2.imread",
                        wraps=real_imread):
            cache_path, result = build_tile_cache(
                self.config, tile_shape=(32, 32), output_root=self.output,
                disk_margin=1.0, progress_interval=1)
        self.assertEqual(result["state"], "built")
        self.assertTrue(cache_is_complete(cache_path, spec))
        manifest = json.loads(
            (cache_path / "manifest.json").read_text(encoding="utf-8"))
        self.assertNotIn("test_secret.png", {
            row["image_id"] for row in manifest["entries"]})
        dataset = __import__(
            "src.multilabel_dataset", fromlist=["MultiLabelSteelTileDataset"]
        ).MultiLabelSteelTileDataset(
            self.tiles, self.images, self.masks, split="train",
            tile_size=(32, 32), use_clahe=False, normalize_imagenet=False,
            rows=pd.DataFrame([
                row for row in spec["rows"] if row["split"] == "train"]),
            cache_dir=cache_path)
        image, mask = dataset[0]
        self.assertEqual(tuple(image.shape), (3, 32, 32))
        self.assertEqual(tuple(mask.shape), (4, 32, 32))

    def test_changed_source_metadata_changes_cache_key(self):
        before = build_cache_spec(
            self.config, tile_shape=(32, 32), root=self.root)["key"]
        image_path = self.images / "train_normal.png"
        image_path.write_bytes(image_path.read_bytes() + b"x")
        after = build_cache_spec(
            self.config, tile_shape=(32, 32), root=self.root)["key"]
        self.assertNotEqual(before, after)


class EmptyTileSamplingTests(unittest.TestCase):
    def test_epoch_subsampling_keeps_all_defects_and_only_drops_empty(self):
        empty_flags = [False, True, True, False, True, True, False, True]
        first = select_epoch_tiles(empty_flags, 0.4, seed=17, epoch=2)
        repeat = select_epoch_tiles(empty_flags, 0.4, seed=17, epoch=2)
        other_epoch = select_epoch_tiles(empty_flags, 0.4, seed=17, epoch=3)
        kept = set(first["indices"])
        dropped = set(range(len(empty_flags))) - kept
        self.assertEqual(first["indices"], repeat["indices"])
        self.assertNotEqual(first["indices"], other_epoch["indices"])
        self.assertEqual(
            sum(not empty_flags[index] for index in kept),
            sum(not value for value in empty_flags))
        self.assertTrue(all(empty_flags[index] for index in dropped))
        self.assertTrue(first["dropped_tiles_all_empty"])
        self.assertEqual(first["defect_tile_count"], 3)
        with self.assertRaisesRegex(ValueError, "empty_fraction"):
            select_epoch_tiles(empty_flags, 1.1, seed=1, epoch=0)

    def test_ground_truth_pixel_conservation_and_tile_classification(self):
        with tempfile.TemporaryDirectory() as temporary:
            mask_dir = Path(temporary)
            mask = np.zeros((32, 64, 4), dtype=np.uint8)
            mask[0:2, 0:3, 0] = 1
            mask[20:21, 40:44, 2] = 1
            self.assertTrue(cv2.imwrite(str(mask_dir / "steel.png"), mask))
            rows = [
                {"split": "train", "image_id": "steel.png", "x": x, "y": 0}
                for x in (0, 32)
            ]
            stats = inspect_training_tiles(rows, mask_dir, (32, 32))
        self.assertTrue(stats["pixel_conservation_passed"])
        self.assertEqual(stats["tile_defect_pixels_per_channel"], [6, 0, 4, 0])
        self.assertEqual(stats["full_mask_defect_pixels_per_channel"], [6, 0, 4, 0])
        self.assertEqual(stats["defect_tile_count"], 2)

    def test_padded_nonoverlap_grid_conserves_pixels_at_old_flush_edge(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mask_dir = root / "masks"
            mask_dir.mkdir()
            manifest = root / "tiles.csv"
            manifest.write_text("image_id,split,x,y\n", encoding="utf-8")
            mask = np.zeros((256, 1600, 4), dtype=np.uint8)
            mask[12, 1500, 3] = 1
            self.assertTrue(cv2.imwrite(str(mask_dir / "steel.png"), mask))
            rows = tile_rows_for_selection(
                manifest,
                {
                    "image_ids": ["steel.jpg"],
                    "tile_shape": [256, 256],
                    "image_shape": [256, 1600],
                },
                "train")
            stats = inspect_training_tiles(rows, mask_dir, (256, 256))
        self.assertEqual(stats["tile_defect_pixels_per_channel"], [0, 0, 0, 1])
        self.assertEqual(stats["full_mask_defect_pixels_per_channel"], [0, 0, 0, 1])
        self.assertEqual(stats["empty_available"], 6)

    def test_pixel_conservation_fails_if_a_ground_truth_tile_is_missing(self):
        with tempfile.TemporaryDirectory() as temporary:
            mask_dir = Path(temporary)
            mask = np.zeros((32, 64, 4), dtype=np.uint8)
            mask[0, 40, 1] = 1
            self.assertTrue(cv2.imwrite(str(mask_dir / "steel.png"), mask))
            rows = [
                {"split": "train", "image_id": "steel.png", "x": 0, "y": 0}
            ]
            with self.assertRaisesRegex(ValueError, "coverage mismatch"):
                inspect_training_tiles(rows, mask_dir, (32, 32))

    def test_training_validation_subset_is_deterministic_nested_by_image(self):
        rows = [
            {"image_id": f"image_{index}.png", "split": "val"}
            for index in range(10)
        ]
        selection = {"image_ids": [f"image_{index}.png" for index in range(10)]}
        small = select_training_validation_rows(rows, selection, 20)
        large = select_training_validation_rows(rows, selection, 50)
        self.assertEqual(len(small), 2)
        self.assertLessEqual(
            {row["image_id"] for row in small},
            {row["image_id"] for row in large})


class RectangularTilingTests(unittest.TestCase):
    def test_rectangular_extract_padding_and_reconstruction(self):
        source = np.ones((33, 70, 4), dtype="float32")
        padded = extract_rect_tile(source, 32, 64, (32, 64))
        self.assertEqual(padded.shape, (32, 64, 4))
        self.assertTrue((padded[0, 0] == 1).all())
        self.assertTrue((padded[1:, :] == 0).all())
        self.assertTrue((padded[:, 6:] == 0).all())

        positions = iter_tile_positions(33, 70, (32, 64), (16, 32))
        patches = [
            (extract_rect_tile(source, y, x, (32, 64)), y, x)
            for y, x in positions
        ]
        result = stitch(patches, 33, 70, 4, (32, 64))
        self.assertEqual(result.shape, source.shape)
        self.assertTrue(np.allclose(result, source))


class QueueRecoveryTests(unittest.TestCase):
    def _job(self, experiment_id, output_dir):
        return {
            "experiment_id": experiment_id,
            "model_id": "M01",
            "output_dir": str(output_dir),
            "config_path": str(output_dir / "resolved_config.yaml"),
            "selection_manifest": str(output_dir / "dataset_selection.json"),
            "control_file": str(output_dir / "control.json"),
            "config": {},
        }

    def test_stale_running_job_becomes_interrupted_without_restart(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = QueueStore(Path(temporary) / "state.json")
            store.create_queue(
                "recovery",
                [self._job("EXP_STALE", Path(temporary) / "exp")],
            )
            store.update_job("EXP_STALE", status="RUNNING", pid=99999999)
            with mock.patch("src.experiment_console.state.process_is_alive",
                            return_value=False):
                self.assertEqual(store.recover_stale_jobs(), ["EXP_STALE"])
            self.assertEqual(store.find_job("EXP_STALE")[1]["status"], "INTERRUPTED")

    def test_mock_failure_preserves_completed_job_and_resume_completes_interrupted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = QueueStore(root / "state.json")
            jobs = [
                self._job("EXP_DONE", root / "done"),
                self._job("EXP_FAIL", root / "fail"),
            ]
            for job in jobs:
                Path(job["output_dir"]).mkdir()
            queue_id = store.create_queue("mock-failure", jobs)

            def simulated_child(job, queue_store):
                queue_store.update_job(job["experiment_id"], status="RUNNING", pid=0)
                state = "COMPLETED" if job["experiment_id"] == "EXP_DONE" else "FAILED"
                (Path(job["output_dir"]) / "training_status.json").write_text(
                    json.dumps({"state": state}), encoding="utf-8")
                return 0 if state == "COMPLETED" else 1

            with (
                mock.patch.object(runner, "ExperimentLock", return_value=nullcontext()),
                mock.patch.object(runner, "_preflight_job"),
                mock.patch.object(runner, "_run_child", side_effect=simulated_child),
            ):
                self.assertEqual(runner.run_queue(queue_id, store), 1)

            self.assertEqual(store.find_job("EXP_DONE")[1]["status"], "COMPLETED")
            self.assertEqual(store.find_job("EXP_FAIL")[1]["status"], "FAILED")
            self.assertTrue(
                (root / "done" / "training_status.json").is_file())

            store.update_job("EXP_FAIL", status="INTERRUPTED")
            queue_id = store.create_queue(
                "mock-resume", [self._job("EXP_FAIL", root / "fail")])

            def simulated_resume(job, queue_store):
                queue_store.update_job(job["experiment_id"], status="RUNNING", pid=0)
                (Path(job["output_dir"]) / "training_status.json").write_text(
                    json.dumps({"state": "COMPLETED"}), encoding="utf-8")
                return 0

            with (
                mock.patch.object(runner, "ExperimentLock", return_value=nullcontext()),
                mock.patch.object(runner, "_preflight_job"),
                mock.patch.object(runner, "_run_child", side_effect=simulated_resume),
            ):
                self.assertEqual(runner.run_queue(queue_id, store), 0)
            self.assertEqual(store.find_job("EXP_FAIL")[1]["status"], "COMPLETED")


class ExperimentIsolationTests(unittest.TestCase):
    def test_pilots_use_separate_output_group(self):
        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch.object(runner, "PROJECT_ROOT", Path(temporary)):
                plan = runner.plan_experiment("M04", {
                    "pilot": True,
                    "epochs": 2,
                    "train_percent": 5,
                    "val_percent": 10,
                })
        self.assertIn(
            str(Path(temporary) / "outputs" / "pilot_runs" / "M04"),
            plan["output_dir"])

    def test_materialized_experiment_artifacts_are_isolated(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for model_id in ("M03", "M04"):
                experiment_id = f"EXP_{model_id}"
                output_dir = root / model_id / experiment_id
                config = resolve_experiment_config(model_id, {
                    "epochs": 2,
                    "train_percent": 5,
                    "val_percent": 10,
                })
                plan = {
                    "experiment_id": experiment_id,
                    "model_id": model_id,
                    "output_dir": str(output_dir),
                    "config": config,
                    "train_selection": {
                        "image_ids": [f"{model_id}_train.jpg"],
                        "image_ids_sha256": model_id,
                    },
                    "validation_selection": {
                        "image_ids": [f"{model_id}_val.jpg"],
                        "image_ids_sha256": model_id,
                    },
                    "selection_manifest": str(output_dir / "dataset_selection.json"),
                    "config_path": str(output_dir / "resolved_config.yaml"),
                    "control_file": str(output_dir / "control.json"),
                }
                runner.materialize_plan(plan)
            self.assertTrue((root / "M03" / "EXP_M03" / "plan.json").is_file())
            self.assertTrue((root / "M04" / "EXP_M04" / "plan.json").is_file())
            self.assertNotEqual(
                (root / "M03" / "EXP_M03" / "dataset_selection.json").read_text(
                    encoding="utf-8"),
                (root / "M04" / "EXP_M04" / "dataset_selection.json").read_text(
                    encoding="utf-8"),
            )


class SimulatedComparisonTests(unittest.TestCase):
    def test_comparison_flags_different_data_budgets_without_test_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for experiment_id, model_id, train_percent in (
                ("EXP_A", "M01", 25), ("EXP_B", "M02", 50),
            ):
                directory = root / "outputs" / "experiments" / model_id / experiment_id
                directory.mkdir(parents=True)
                (directory / "experiment.json").write_text(json.dumps({
                    "experiment_id": experiment_id,
                    "model_id": model_id,
                    "architecture": model_id,
                    "status": "COMPLETED",
                    "selection_manifest": str(directory / "dataset_selection.json"),
                    "config": {
                        "training": {"batch_size": 4},
                        "data": {"train_percent": train_percent, "val_percent": 100},
                    },
                }), encoding="utf-8")
                (directory / "history.json").write_text(json.dumps([{
                    "epoch": 1,
                    "train_loss": 0.7,
                    "val_loss": 0.6,
                    "val_mean_defect_dice": 0.5,
                    "epoch_seconds": 10,
                }]), encoding="utf-8")
                (directory / "dataset_selection.json").write_text(json.dumps({
                    "train": {"image_ids_sha256": experiment_id},
                    "validation": {"image_ids_sha256": "same"},
                }), encoding="utf-8")
            report = compare_experiments(["EXP_A", "EXP_B"], root)
            report_path = write_comparison_report(report, root / "comparison")
            self.assertFalse(report["test_split_used"])
            self.assertTrue(
                any("percentages differ" in warning for warning in report["warnings"]))
            self.assertTrue(
                any("subsets differ" in warning for warning in report["warnings"]))
            self.assertEqual(len(report["results"]), 2)
            self.assertTrue(report_path.is_file())
            self.assertTrue(report_path.with_name("comparison.csv").is_file())
            self.assertTrue(report_path.with_name("comparison.png").is_file())


class ContinuationConfigurationTests(unittest.TestCase):
    def test_extend_and_finetune_resolve_separate_child_settings(self):
        config_path = Path("experiments/configs/M04_deeplabv3plus_resnet18.yaml")
        with tempfile.TemporaryDirectory() as temporary:
            parent_dir = Path(temporary)
            (parent_dir / "last.pth").write_bytes(b"mock checkpoint")
            (parent_dir / "best.pth").write_bytes(b"mock checkpoint")
            record = {
                "experiment_id": "EXP_PARENT",
                "model_id": "M04",
                "_directory": str(parent_dir),
                "parent_experiment": None,
            }
            with (
                mock.patch.object(console, "find_experiment", return_value=record),
                mock.patch.object(
                    console, "_read_experiment_config",
                    return_value=({}, config_path.resolve())),
            ):
                extended = console._continuation_plan(SimpleNamespace(
                    experiment="EXP_PARENT",
                    additional_epochs=5,
                    scheduler_policy="continue",
                ), "extend")
                finetuned = console._continuation_plan(SimpleNamespace(
                    parent="EXP_PARENT",
                    epochs=10,
                    train_percent=75,
                    lr=0.0001,
                ), "finetune")

        self.assertEqual(extended["resume_mode"], "extend")
        self.assertEqual(extended["additional_epochs"], 5)
        self.assertEqual(extended["scheduler_policy"], "continue")
        self.assertEqual(extended["parent_experiment"], "EXP_PARENT")
        self.assertEqual(finetuned["resume_mode"], "finetune")
        self.assertEqual(finetuned["config"]["training"]["epochs"], 10)
        self.assertEqual(finetuned["config"]["data"]["train_percent"], 75)
        self.assertEqual(finetuned["config"]["training"]["lr"], 0.0001)


class InteractiveRecoveryNoticeTests(unittest.TestCase):
    def test_interrupted_jobs_show_manual_recovery_without_execution(self):
        store = mock.Mock()
        store.list_jobs.return_value = [{
            "experiment_id": "EXP_INTERRUPTED",
            "status": "INTERRUPTED",
        }]
        output = io.StringIO()
        with mock.patch.object(console, "QueueStore", return_value=store):
            with redirect_stdout(output):
                console._show_recovery_notice()
        self.assertIn("RECOVERY OPTIONS", output.getvalue())
        self.assertIn("python console.py resume --experiment EXP_INTERRUPTED",
                      output.getvalue())
        self.assertIn("No job was resumed automatically.", output.getvalue())


class PretrainedCacheTests(unittest.TestCase):
    def _cache_environment(self, root):
        hf_cache = root / "hf-cache"
        torch_home = root / "torch-home"
        torch_checkpoints = torch_home / "checkpoints"
        torch_checkpoints.mkdir(parents=True)
        patch_env = mock.patch.dict(
            os.environ, {
                "HF_HUB_CACHE": str(hf_cache),
                "HUGGINGFACE_HUB_CACHE": "",
                "TRANSFORMERS_CACHE": "",
                "HF_HOME": "",
            }, clear=False)
        patch_torch = mock.patch("torch.hub.get_dir", return_value=str(torch_home))
        patch_home = mock.patch("pathlib.Path.home", return_value=root / "home")
        patch_hf_constant = mock.patch(
            "huggingface_hub.constants.HF_HUB_CACHE", str(hf_cache))
        return (hf_cache, torch_checkpoints, patch_env, patch_torch,
                patch_home, patch_hf_constant)

    def test_all_model_caches_pass_preflight_offline(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (hf_cache, torch_checkpoints, patch_env, patch_torch,
             patch_home, patch_hf_constant) = (
                self._cache_environment(root))
            torch_checkpoints.joinpath("resnet34-b627a593.pth").write_bytes(b"weights")
            for repository, filename in (
                ("models--smp-hub--timm-efficientnet-b0.imagenet", "model.safetensors"),
                ("models--smp-hub--resnet18.imagenet", "pytorch_model.bin"),
            ):
                snapshot = hf_cache / repository / "snapshots" / "revision-a"
                snapshot.mkdir(parents=True)
                (snapshot / filename).write_bytes(b"weights")

            with patch_env, patch_torch, patch_home, patch_hf_constant:
                for model_id in ("M01", "M02", "M03", "M04"):
                    with self.subTest(model=model_id):
                        job_dir = root / model_id
                        job_dir.mkdir()
                        self.assertTrue(runner._cached_pretrained_weights(model_id))
                        runner._preflight_job({
                            "model_id": model_id,
                            "output_dir": str(job_dir / "experiment"),
                            "config": {
                                "model": {"encoder_weights": "imagenet"},
                                "training": {"minimum_free_gib": 0},
                            },
                            "allow_weight_download": False,
                        })

    def test_snapshot_without_weight_file_is_not_a_cache_hit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (hf_cache, _, patch_env, patch_torch,
             patch_home, patch_hf_constant) = self._cache_environment(root)
            snapshot = (
                hf_cache / "models--smp-hub--resnet18.imagenet"
                / "snapshots" / "revision-a")
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text("{}", encoding="utf-8")
            with patch_env, patch_torch, patch_home, patch_hf_constant:
                self.assertFalse(runner._cached_pretrained_weights("M04"))

    def test_snapshot_weight_symlink_is_followed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (hf_cache, _, patch_env, patch_torch,
             patch_home, patch_hf_constant) = self._cache_environment(root)
            repository = hf_cache / "models--smp-hub--resnet18.imagenet"
            snapshot = repository / "snapshots" / "revision-a"
            blobs = repository / "blobs"
            snapshot.mkdir(parents=True)
            blobs.mkdir()
            blob = blobs / "model-content"
            blob.write_bytes(b"cached safetensors weights")
            try:
                (snapshot / "model.safetensors").symlink_to(blob)
            except OSError as exc:
                self.skipTest(f"Windows symlink creation is unavailable: {exc}")
            with patch_env, patch_torch, patch_home, patch_hf_constant:
                self.assertTrue(runner._cached_pretrained_weights("M04"))

    def test_missing_cache_is_rejected_without_download_permission(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            job_dir = root / "experiment"
            job_dir.mkdir()
            with mock.patch.object(runner, "_cached_pretrained_weights",
                                   return_value=False):
                with self.assertRaisesRegex(RuntimeError, "No download was attempted"):
                    runner._preflight_job({
                        "model_id": "M04",
                        "output_dir": str(job_dir),
                        "config": {
                            "model": {"encoder_weights": "imagenet"},
                            "training": {"minimum_free_gib": 0},
                        },
                        "allow_weight_download": False,
                    })


class WindowsProcessMonitoringTests(unittest.TestCase):
    def test_windows_path_never_uses_os_kill(self):
        from src.experiment_console import state

        with (
            mock.patch.object(state.os, "name", "nt"),
            mock.patch.object(state, "_windows_process_is_alive",
                              return_value=True) as query,
            mock.patch.object(state.os, "kill") as kill,
        ):
            self.assertTrue(state.process_is_alive(4321))
        query.assert_called_once_with(4321)
        kill.assert_not_called()

    def test_windows_query_uses_query_only_access_and_closes_handle(self):
        from src.experiment_console import state

        calls = []

        class FakeFunction:
            def __init__(self, callback):
                self.callback = callback

            def __call__(self, *args):
                return self.callback(*args)

        class FakeKernel:
            OpenProcess = FakeFunction(
                lambda access, inherit, pid: calls.append(
                    ("open", access, inherit, pid)) or 123)
            GetExitCodeProcess = FakeFunction(
                lambda handle, exit_code: (
                    setattr(exit_code._obj, "value", 259) or 1))
            CloseHandle = FakeFunction(
                lambda handle: calls.append(("close", handle)) or 1)

        with mock.patch.object(state.ctypes, "WinDLL", return_value=FakeKernel(),
                               create=True):
            self.assertTrue(state._windows_process_is_alive(4321))
        self.assertIn(("open", 0x1000, False, 4321), calls)
        self.assertIn(("close", 123), calls)
        self.assertEqual(len(calls), 2)

    def test_invalid_windows_pid_is_dead_but_access_error_is_conservative(self):
        from src.experiment_console import state

        class FakeFunction:
            def __init__(self, callback):
                self.callback = callback

            def __call__(self, *args):
                return self.callback(*args)

        class FakeKernel:
            def __init__(self, result):
                self.OpenProcess = FakeFunction(lambda *_: result)
                self.GetExitCodeProcess = FakeFunction(lambda *_: 1)
                self.CloseHandle = FakeFunction(lambda *_: 1)

        with (
            mock.patch.object(state.ctypes, "WinDLL",
                              return_value=FakeKernel(0), create=True),
            mock.patch.object(state.ctypes, "get_last_error", return_value=87),
        ):
            self.assertFalse(state._windows_process_is_alive(4321))
        with (
            mock.patch.object(state.ctypes, "WinDLL",
                              return_value=FakeKernel(0), create=True),
            mock.patch.object(state.ctypes, "get_last_error", return_value=5),
        ):
            self.assertTrue(state._windows_process_is_alive(4321))

    def test_current_process_stays_live_and_lock_is_not_removed(self):
        self.assertTrue(process_is_alive(os.getpid()))
        with tempfile.TemporaryDirectory() as temporary:
            store = QueueStore(Path(temporary) / "state.json")
            store.create_queue("active-job", [{
                "experiment_id": "EXP_ACTIVE",
                "model_id": "M04",
            }])
            store.update_job("EXP_ACTIVE", status="RUNNING", pid=os.getpid())
            self.assertEqual(store.recover_stale_jobs(), [])
            self.assertEqual(store.find_job("EXP_ACTIVE")[1]["status"], "RUNNING")

            lock_path = Path(temporary) / "active.lock"
            payload = json.dumps({"pid": os.getpid(), "token": "active"})
            lock_path.write_text(payload, encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Another experiment console"):
                ExperimentLock(lock_path).acquire()
            self.assertEqual(lock_path.read_text(encoding="utf-8"), payload)

    def test_pause_then_resume_releases_live_process_without_termination(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            experiment_dir = root / "experiment"
            experiment_dir.mkdir()
            (experiment_dir / "last.pth").write_bytes(b"mock checkpoint")
            store = QueueStore(root / "state.json")
            store.create_queue("live-job", [{
                "experiment_id": "EXP_LIVE",
                "model_id": "M04",
                "output_dir": str(experiment_dir),
                "config_path": str(experiment_dir / "resolved_config.yaml"),
                "selection_manifest": str(experiment_dir / "dataset_selection.json"),
                "control_file": str(experiment_dir / "control.json"),
                "config": {},
            }])
            store.update_job("EXP_LIVE", status="RUNNING", pid=os.getpid())
            record = {
                "experiment_id": "EXP_LIVE",
                "model_id": "M04",
                "_directory": str(experiment_dir),
            }
            with (
                mock.patch.object(console, "find_experiment", return_value=record),
                mock.patch.object(console, "QueueStore", return_value=store),
                mock.patch.object(
                    console, "_read_experiment_config",
                    return_value=({}, experiment_dir / "resolved_config.yaml")),
            ):
                console._command_pause(SimpleNamespace(experiment="EXP_LIVE"))
                self.assertEqual(
                    json.loads((experiment_dir / "control.json").read_text(
                        encoding="utf-8"))["action"], "pause")
                _, already_running = console._resume_job(
                    "EXP_LIVE", dry_run=False)
            self.assertTrue(already_running)
            self.assertEqual(store.find_job("EXP_LIVE")[1]["status"], "RUNNING")
            self.assertEqual(
                json.loads((experiment_dir / "control.json").read_text(
                    encoding="utf-8"))["action"], "run")


if __name__ == "__main__":
    unittest.main()
