import unittest
from unittest.mock import Mock, patch

import requests

from agent import OllamaProvider, TravelAgent, parse_args
from tools import ToolRegistry


class TravelAgentTests(unittest.TestCase):
    @patch("sys.argv", ["agent.py"])
    def test_default_model_is_sized_for_target_hardware(self):
        self.assertEqual(parse_args().model, "qwen2.5:7b")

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

    def test_empty_model_response_does_not_crash(self):
        agent = TravelAgent(lambda messages: "  ", ToolRegistry())
        self.assertIn("empty or invalid", agent.run("hello"))

    def test_provider_network_failure_is_reported(self):
        def unavailable(messages):
            raise requests.ConnectionError("Ollama is offline")

        agent = TravelAgent(unavailable, ToolRegistry())
        self.assertIn("request failed", agent.run("hello"))

    def test_model_can_recover_from_unknown_tool(self):
        replies = iter(
            [
                '{"tool":"unknown_tool","args":{}}',
                '{"tool":"answer","answer":"I can still help."}',
            ]
        )
        agent = TravelAgent(lambda messages: next(replies), ToolRegistry())
        self.assertEqual(agent.run("hello"), "I can still help.")

    def test_non_string_tool_name_is_rejected(self):
        agent = TravelAgent(lambda messages: '{"tool":null}', ToolRegistry())
        self.assertIn("invalid action", agent.run("hello"))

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

    def test_currency_rejects_non_finite_amount_and_invalid_code(self):
        registry = ToolRegistry()
        with self.assertRaises(ValueError):
            registry.currency_convert(float("nan"), "USD", "EUR")
        with self.assertRaises(ValueError):
            registry.currency_convert(10, "U1D", "EUR")

    @patch("tools.requests.get")
    def test_currency_conversion_uses_pair_rate_even_for_zero_amount(self, get):
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "date": "2026-12-22",
            "base": "USD",
            "quote": "GEL",
            "rate": 2.5,
        }
        get.return_value = response

        result = ToolRegistry().currency_convert(0, "usd", "gel")

        self.assertEqual(result["converted"], 0)
        self.assertEqual(result["rate"], 2.5)
        self.assertEqual(result["to"], "GEL")
        self.assertEqual(
            get.call_args.args[0],
            "https://api.frankfurter.dev/v2/rate/usd/gel",
        )

    @patch("tools.requests.get")
    def test_currency_invalid_api_pair_returns_parameter_error(self, get):
        response = Mock()
        response.status_code = 422
        response.json.return_value = {"message": "invalid currency: XXX"}
        get.return_value = response

        result = ToolRegistry().execute(
            "currency_convert",
            {"amount": 100, "from_currency": "XXX", "to_currency": "USD"},
        )

        self.assertEqual(result["code"], "INVALID_PARAMETERS")
        self.assertIn("invalid currency", result["error"])

    @patch("tools.requests.get")
    def test_currency_invalid_api_rate_returns_response_error(self, get):
        response = Mock()
        response.status_code = 200
        response.json.return_value = {"date": "2026-12-22", "rate": None}
        get.return_value = response

        result = ToolRegistry().execute(
            "currency_convert",
            {"amount": 100, "from_currency": "USD", "to_currency": "EUR"},
        )

        self.assertEqual(result["code"], "INVALID_RESPONSE")

    @patch("tools.requests.get")
    def test_weather_empty_forecast_returns_error(self, get):
        geocoding = Mock()
        geocoding.json.return_value = {
            "results": [{"name": "Tbilisi", "latitude": 41.7, "longitude": 44.8}]
        }
        forecast = Mock()
        forecast.json.return_value = {"daily": {}}
        get.side_effect = [geocoding, forecast]

        result = ToolRegistry().execute("weather_forecast", {"city": "Tbilisi"})

        self.assertEqual(result["code"], "EMPTY_RESULT")

    @patch("agent.requests.post")
    def test_ollama_provider_rejects_empty_model_response(self, post):
        response = Mock()
        response.json.return_value = {"message": {"content": " "}}
        post.return_value = response

        with self.assertRaisesRegex(ValueError, "empty response"):
            OllamaProvider().chat([])

        request_payload = post.call_args.kwargs["json"]
        self.assertEqual(request_payload["format"], "json")
        self.assertEqual(request_payload["options"]["temperature"], 0)


if __name__ == "__main__":
    unittest.main()
