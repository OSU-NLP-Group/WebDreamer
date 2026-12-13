from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from webdreamer_test_support import load_scoring


class ScoringSampleBudgetTests(unittest.TestCase):
    def setUp(self):
        self.scoring = load_scoring()
        self.create = Mock(side_effect=self.completions)
        self.scoring.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=self.create))
        )

    @staticmethod
    def completions(*, model, n, **kwargs):
        if n < 1:
            raise AssertionError("completion requests require positive n")
        status = "success" if model == "a" else "failure"
        text = 'Status: "{}"\nOn the right track to success: "no"'.format(status)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content=text)) for _ in range(n)
            ]
        )

    def evaluate(self, name, models, n):
        args = (
            [],
            ["stop [done]"],
            "https://example.test",
            "click submit",
            "submit a form",
            models,
        )
        result = getattr(self.scoring, name)(*args, n=n)
        return result[0] if isinstance(result, tuple) else result

    def test_nondivisible_budget_is_fully_used_by_each_scorer(self):
        for name in [
            "evaluate_success_with_action",
            "evaluate_simulation_inner",
            "evaluate_success",
        ]:
            with self.subTest(scorer=name):
                self.create.reset_mock()
                score = self.evaluate(name, ["a", "b"], 5)
                self.assertEqual(
                    [call.kwargs["n"] for call in self.create.call_args_list], [3, 2]
                )
                self.assertAlmostEqual(score, 3 / 5)

    def test_small_budget_does_not_send_zero_sample_requests(self):
        for name in [
            "evaluate_success_with_action",
            "evaluate_simulation_inner",
            "evaluate_success",
        ]:
            with self.subTest(scorer=name):
                self.create.reset_mock()
                self.assertEqual(self.evaluate(name, ["a", "b", "c"], 1), 1.0)
                self.assertEqual(
                    [
                        (c.kwargs["model"], c.kwargs["n"])
                        for c in self.create.call_args_list
                    ],
                    [("a", 1)],
                )

    def test_divisible_budget_preserves_equal_allocation(self):
        for name in [
            "evaluate_success_with_action",
            "evaluate_simulation_inner",
            "evaluate_success",
        ]:
            with self.subTest(scorer=name):
                self.create.reset_mock()
                self.assertEqual(self.evaluate(name, ["a", "b"], 4), 0.5)
                self.assertEqual(
                    [c.kwargs["n"] for c in self.create.call_args_list], [2, 2]
                )

    def test_empty_models_fail_before_any_provider_request(self):
        for name in [
            "evaluate_success_with_action",
            "evaluate_simulation_inner",
            "evaluate_success",
        ]:
            with self.subTest(scorer=name):
                self.create.reset_mock()
                with self.assertRaisesRegex(ValueError, "models"):
                    self.evaluate(name, [], 3)
                self.create.assert_not_called()

    def test_nonpositive_budget_fails_before_any_provider_request(self):
        for name in [
            "evaluate_success_with_action",
            "evaluate_simulation_inner",
            "evaluate_success",
        ]:
            for n in [0, -1]:
                with self.subTest(scorer=name, n=n):
                    self.create.reset_mock()
                    with self.assertRaisesRegex(ValueError, "n"):
                        self.evaluate(name, ["a", "b"], n)
                    self.create.assert_not_called()


if __name__ == "__main__":
    unittest.main()
