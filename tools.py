from datetime import date
import logging
import math
import re
from typing import Any, Dict

import requests

LOGGER = logging.getLogger(__name__)


class ToolRegistry:
    """Registers and executes the agent's travel tools."""

    def __init__(self) -> None:
        self._tools = {
            "weather_forecast": self.weather_forecast,
            "currency_convert": self.currency_convert,
            "create_itinerary": self.create_itinerary,
        }

    def describe(self) -> str:
        return "\n".join(
            [
                "- weather_forecast(city: string, days: integer) -> "
                "returns JSON with coordinates, weather codes, maximum and minimum temperatures",
                "- currency_convert(amount: number, from_currency: string, to_currency: string) -> "
                "returns converted amount and exchange rate",
                "- create_itinerary(destination: string, days: integer, interests: string) -> "
                "returns a day-by-day offline itinerary outline",
            ]
        )

    def execute(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name not in self._tools:
            return {"error": f"Unknown tool: {name}", "code": "UNKNOWN_TOOL"}
        try:
            return self._tools[name](**args)
        except requests.RequestException as exc:
            return {"error": f"Network/tool request failed: {exc}", "code": "NETWORK_ERROR"}
        except (TypeError, ValueError) as exc:
            return {"error": f"Invalid tool parameters: {exc}", "code": "INVALID_PARAMETERS"}
        except KeyError as exc:
            LOGGER.exception("Tool response was missing an expected field")
            return {"error": f"Tool response was incomplete: {exc}", "code": "INVALID_RESPONSE"}
        except Exception as exc:
            LOGGER.exception("Unexpected tool failure")
            return {"error": f"Unexpected tool failure: {exc}", "code": "TOOL_ERROR"}

    def weather_forecast(self, city: str, days: int = 3) -> Dict[str, Any]:
        """
        Name: weather_forecast
        Description: Retrieves a future daily weather forecast for a city.
        Parameters:
          city: City name to geocode and forecast.
          days: Number of forecast days, from 1 through 7.
        Returns:
          JSON containing location coordinates and daily forecast values.
        """
        if not isinstance(city, str) or not city.strip():
            raise ValueError("city must be a non-empty string")
        if not isinstance(days, int) or isinstance(days, bool) or not 1 <= days <= 7:
            raise ValueError("days must be an integer from 1 through 7")

        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city.strip(), "count": 1, "language": "en", "format": "json"},
            timeout=15,
        )
        geo.raise_for_status()
        geo_data = geo.json()
        if not isinstance(geo_data, dict) or not geo_data.get("results"):
            return {"error": f"City '{city}' was not found", "code": "EMPTY_RESULT"}

        location = geo_data["results"][0]
        weather = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": location["latitude"],
                "longitude": location["longitude"],
                "daily": "weather_code,temperature_2m_max,temperature_2m_min",
                "timezone": "auto",
                "forecast_days": days,
            },
            timeout=15,
        )
        weather.raise_for_status()
        data = weather.json()
        if not isinstance(data, dict) or not isinstance(data.get("daily"), dict):
            return {"error": "Weather service returned no forecast", "code": "EMPTY_RESULT"}
        daily = data["daily"]
        forecast_rows = zip(
            daily.get("time", []),
            daily.get("weather_code", []),
            daily.get("temperature_2m_max", []),
            daily.get("temperature_2m_min", []),
        )
        forecasts = [
            {
                "date": forecast_date,
                "weather_code": code,
                "temperature_max": maximum,
                "temperature_min": minimum,
            }
            for forecast_date, code, maximum, minimum in forecast_rows
        ]
        if not forecasts:
            return {"error": "Weather service returned no forecast", "code": "EMPTY_RESULT"}
        return {
            "city": location["name"],
            "country": location.get("country"),
            "timezone": data["timezone"],
            "daily": forecasts,
        }

    def currency_convert(
        self, amount: float, from_currency: str, to_currency: str
    ) -> Dict[str, Any]:
        """
        Name: currency_convert
        Description: Converts an amount using Frankfurter reference exchange rates.
        Parameters:
          amount: Non-negative numeric amount.
          from_currency: Three-letter source ISO currency code.
          to_currency: Three-letter destination ISO currency code.
        Returns:
          The source amount, converted amount, exchange rate, and source date.
        """
        try:
            finite_amount = math.isfinite(amount)
        except (OverflowError, TypeError):
            finite_amount = False
        if (
            not isinstance(amount, (int, float))
            or isinstance(amount, bool)
            or not finite_amount
            or amount < 0
        ):
            raise ValueError("amount must be a non-negative number")
        if not isinstance(from_currency, str) or not re.fullmatch(r"[A-Za-z]{3}", from_currency):
            raise ValueError("from_currency must be a three-letter currency code")
        if not isinstance(to_currency, str) or not re.fullmatch(r"[A-Za-z]{3}", to_currency):
            raise ValueError("to_currency must be a three-letter currency code")

        source = from_currency.upper()
        target = to_currency.upper()
        response = requests.get(
            f"https://api.frankfurter.dev/v2/rate/{source.lower()}/{target.lower()}",
            timeout=15,
        )
        if response.status_code in {404, 422}:
            try:
                error_data = response.json()
            except requests.exceptions.JSONDecodeError:
                error_data = {}
            error = error_data.get("message") if isinstance(error_data, dict) else None
            return {
                "error": error or "Unsupported currency code or currency pair",
                "code": "INVALID_PARAMETERS",
            }
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            return {"error": "Exchange service returned an invalid response", "code": "INVALID_RESPONSE"}
        rate = data.get("rate")
        if (
            not isinstance(rate, (int, float))
            or isinstance(rate, bool)
            or not math.isfinite(rate)
            or rate <= 0
        ):
            return {"error": "Exchange service returned an invalid rate", "code": "INVALID_RESPONSE"}
        converted = amount * rate
        if not math.isfinite(converted):
            return {"error": "Converted amount is outside the supported numeric range", "code": "INVALID_PARAMETERS"}
        rate_date = data.get("date")
        if not isinstance(rate_date, str) or not rate_date:
            return {"error": "Exchange service returned no rate date", "code": "INVALID_RESPONSE"}
        return {
            "amount": amount,
            "from": source,
            "to": target,
            "converted": converted,
            "rate": rate,
            "date": rate_date,
        }

    def create_itinerary(
        self, destination: str, days: int, interests: str = "sightseeing"
    ) -> Dict[str, Any]:
        """
        Name: create_itinerary
        Description: Creates a simple offline day-by-day travel outline.
        Parameters:
          destination: Destination city or region.
          days: Number of itinerary days.
          interests: Comma-separated interests used to personalize each day.
        Returns:
          A JSON object with destination and a daily plan.
        """
        if not isinstance(destination, str) or not destination.strip():
            raise ValueError("destination must be a non-empty string")
        if not isinstance(days, int) or isinstance(days, bool) or not 1 <= days <= 30:
            raise ValueError("days must be an integer from 1 through 30")
        if not isinstance(interests, str):
            raise ValueError("interests must be a string")

        interest_list = [item.strip() for item in interests.split(",") if item.strip()]
        interest_text = ", ".join(interest_list) or "sightseeing"
        plan = []
        for day in range(1, days + 1):
            plan.append(
                {
                    "day": day,
                    "morning": f"Explore a {interest_text} area in {destination.strip()}",
                    "afternoon": f"Visit a local attraction related to {interest_text}",
                    "evening": "Choose a local restaurant and review the next day's route",
                }
            )
        return {
            "destination": destination.strip(),
            "start_date": date.today().isoformat(),
            "days": plan,
        }
