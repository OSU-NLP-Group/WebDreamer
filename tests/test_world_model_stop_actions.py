import unittest
from unittest.mock import Mock

from webdreamer_test_support import load_world_model


class StopActionTests(unittest.TestCase):
    def model(self, proposals):
        model = load_world_model().WebWorldModel(object())
        model.state_change_prediction_in_website = Mock(
            return_value="initial page change"
        )
        model.action_proposal_in_imagination = Mock(side_effect=proposals)
        model.state_change_prediction_in_imagination = Mock(
            return_value="imagined page change"
        )
        return model

    def predict(self, model, steps):
        return model.multiple_step_change_prediction(
            "data:image/png;base64,offline",
            "unused.png",
            "find bus departures",
            "click the schedule",
            k=steps,
        )

    def test_stop_in_nonterminal_action_text_does_not_end_planning(self):
        for action in [
            "type 'nonstop' into the search box",
            "click the Stop button",
            "scroll down to the bus stop timetable",
        ]:
            with self.subTest(action=action):
                model = self.model([action, "click the departure time"])
                output = self.predict(model, 2)
                self.assertEqual(model.action_proposal_in_imagination.call_count, 2)
                self.assertEqual(
                    model.state_change_prediction_in_imagination.call_count, 2
                )
                self.assertIn("click the departure time", output)

    def test_completion_stops_before_requesting_a_page_change(self):
        for action in [
            "stop",
            "STOP [The bus departs at noon]",
            "  Stop: task completed",
        ]:
            with self.subTest(action=action):
                model = self.model([action])
                output = self.predict(model, 3)
                model.action_proposal_in_imagination.assert_called_once()
                model.state_change_prediction_in_imagination.assert_not_called()
                self.assertIn(action, output)
                self.assertEqual(output.count("Predicted new webpage:"), 1)

    def test_nonterminal_action_sequence_is_unchanged(self):
        model = self.model(["click the departure time", "scroll down"])
        output = self.predict(model, 2)
        self.assertEqual(model.state_change_prediction_in_imagination.call_count, 2)
        self.assertEqual(output.count("Predicted new webpage:"), 3)

    def test_initial_completion_does_not_request_any_model_prediction(self):
        model = self.model([])
        output = model.multiple_step_change_prediction(
            "data:image/png;base64,offline",
            "unused.png",
            "find departures",
            "stop [The bus departs at noon]",
            k=0,
        )
        model.state_change_prediction_in_website.assert_not_called()
        model.action_proposal_in_imagination.assert_not_called()
        model.state_change_prediction_in_imagination.assert_not_called()
        self.assertIn("stop [The bus departs at noon]", output)
        self.assertNotIn("Predicted new webpage:", output)

    def test_zero_additional_steps_only_predicts_the_initial_action(self):
        model = self.model([])
        output = self.predict(model, 0)
        model.action_proposal_in_imagination.assert_not_called()
        model.state_change_prediction_in_imagination.assert_not_called()
        self.assertIn("initial page change", output)


if __name__ == "__main__":
    unittest.main()
