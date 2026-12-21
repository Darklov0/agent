import unittest

from agent import TravelAgent
from tools import ToolRegistry
  

class TravelAgentTests(unittest.TestCase):
    def test_agent_calls_model_selected_tool(self):
        replies = iter(
            [
                '{"tool":"create_itinerary","args":{"destination":"Tbilisi","days":2,"interests":"food,culture"}}',
                '{"tool":"answer","answer":"The two-day itinerary is ready."}',
            ]
        )
        agent = TravelAgent(lambda messages: next(replies), ToolRegistry())
        result = agent.run("Create a 2-day Tbilisi itinerary about food and culture")
        self.assertEqual(result, "The two-day itinerary is ready.")

    def test_invalid_model_json_does_not_crash(self):
        agent = TravelAgent(lambda messages: "not json", ToolRegistry())
        self.assertIn("valid JSON", agent.run("hello"))

    def test_unknown_tool_returns_error(self):
        result = ToolRegistry().execute("does_not_exist", {})
        self.assertEqual(result["code"], "UNKNOWN_TOOL")

    def test_create_itinerary_contract(self):
        result = ToolRegistry().create_itinerary("Tbilisi", 2, "food, architecture")
        self.assertEqual(len(result["days"]), 2)
        self.assertEqual(result["destination"], "Tbilisi")

    def test_invalid_itinerary_parameters(self):
        with self.assertRaises(ValueError):
            ToolRegistry().create_itinerary("", 2)

    def test_currency_validation(self):
        with self.assertRaises(ValueError):
            ToolRegistry().currency_convert(-1, "USD", "EUR")


if __name__ == "__main__":
    unittest.main()
