from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from PIL import Image

from webdreamer_test_support import load_scoring


@contextmanager
def temporary_cwd():
    previous = Path.cwd()
    with tempfile.TemporaryDirectory() as directory:
        os.chdir(directory)
        try:
            yield Path(directory)
        finally:
            os.chdir(previous)


class ScreenshotIsolationTests(unittest.TestCase):
    def setUp(self):
        self.scoring = load_scoring()

    def evaluate(self, color, action="click submit"):
        return self.scoring.evaluate_simulation(
            [Image.new("RGB", (2, 2), color)],
            [],
            "submit",
            "https://example.test",
            [action],
            num_of_sim=1,
            num_workers=1,
        )

    @staticmethod
    def result(action, score=1.0):
        return {
            "action_description": action,
            "imagination": "submitted",
            "score": score,
            "duration": 0.0,
            "sim_idx": 0,
        }

    def test_existing_screenshot_in_cwd_is_preserved(self):
        with temporary_cwd() as directory:
            existing = directory / "last_screenshot.png"
            existing.write_bytes(b"existing-user-file")
            with patch.object(
                self.scoring,
                "single_action_simulation",
                return_value=self.result("click submit"),
            ):
                self.evaluate("red")
            self.assertEqual(existing.read_bytes(), b"existing-user-file")

    def test_concurrent_evaluations_read_their_own_screenshot(self):
        barrier = threading.Barrier(2)
        paths = []

        def simulate(screenshots, converted, path, actions, task, url, action, *args):
            paths.append(Path(path).resolve())
            barrier.wait(timeout=5)
            with Image.open(path) as stored:
                score = float(
                    stored.getpixel((0, 0)) == screenshots[-1].getpixel((0, 0))
                )
            return self.result(action, score)

        with (
            temporary_cwd(),
            patch.object(
                self.scoring, "single_action_simulation", side_effect=simulate
            ),
        ):
            with ThreadPoolExecutor(max_workers=2) as executor:
                red = executor.submit(self.evaluate, "red", "red action")
                blue = executor.submit(self.evaluate, "blue", "blue action")
                self.assertEqual(red.result(timeout=10)[0], {"red action": 1.0})
                self.assertEqual(blue.result(timeout=10)[0], {"blue action": 1.0})
            self.assertEqual(len(set(paths)), 2)
            self.assertTrue(all(not path.exists() for path in paths))

    def test_screenshot_exists_for_worker_and_is_cleaned_after_success(self):
        paths = []

        def simulate(screenshots, converted, path, actions, task, url, action, *args):
            paths.append(Path(path).resolve())
            with Image.open(path) as stored:
                self.assertEqual(stored.getpixel((0, 0)), (255, 0, 0))
            return self.result(action)

        with (
            temporary_cwd(),
            patch.object(
                self.scoring, "single_action_simulation", side_effect=simulate
            ),
        ):
            scores, _ = self.evaluate("red")
            self.assertEqual(scores, {"click submit": 1.0})
            self.assertEqual(len(paths), 1)
            self.assertFalse(paths[0].exists())

    def test_screenshot_is_cleaned_when_a_worker_raises(self):
        paths = []

        def simulate(screenshots, converted, path, *args):
            paths.append(Path(path).resolve())
            self.assertTrue(paths[0].exists())
            raise RuntimeError("worker failed")

        with (
            temporary_cwd(),
            patch.object(
                self.scoring, "single_action_simulation", side_effect=simulate
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "worker failed"):
                self.evaluate("red")
            self.assertEqual(len(paths), 1)
            self.assertFalse(paths[0].exists())

    def test_cleanup_waits_for_other_workers_after_a_failure(self):
        started = threading.Event()
        failed = threading.Event()
        release = threading.Event()
        paths = []

        def simulate(screenshots, converted, path, actions, task, url, action, *args):
            paths.append(Path(path).resolve())
            if action == "fail":
                self.assertTrue(started.wait(timeout=5))
                failed.set()
                raise RuntimeError("worker failed")
            started.set()
            self.assertTrue(release.wait(timeout=5))
            with Image.open(path) as stored:
                self.assertEqual(stored.getpixel((0, 0)), (255, 0, 0))
            return self.result(action)

        with (
            temporary_cwd(),
            patch.object(
                self.scoring, "single_action_simulation", side_effect=simulate
            ),
        ):
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(
                    self.scoring.evaluate_simulation,
                    [Image.new("RGB", (2, 2), "red")],
                    [],
                    "submit",
                    "https://example.test",
                    ["fail", "wait"],
                    num_of_sim=1,
                    num_workers=2,
                )
                try:
                    self.assertTrue(failed.wait(timeout=5))
                    self.assertFalse(future.done())
                    self.assertTrue(all(path.exists() for path in paths))
                finally:
                    release.set()
                with self.assertRaisesRegex(RuntimeError, "worker failed"):
                    future.result(timeout=10)
            self.assertTrue(all(not path.exists() for path in paths))


if __name__ == "__main__":
    unittest.main()
