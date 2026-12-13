import xml.etree.ElementTree as ET

import requests


GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
NEWS_FEED_URL = "https://feeds.bbci.co.uk/news/world/rss.xml"

WEATHER_DESCRIPTIONS = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    61: "light rain",
    63: "moderate rain",
    65: "heavy rain",
    71: "light snow",
    73: "moderate snow",
    75: "heavy snow",
    80: "rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    95: "thunderstorm",
    96: "thunderstorm with hail",
    99: "thunderstorm with heavy hail",
}


def get_weather(city):
    try:
        location_response = requests.get(
            GEOCODING_URL,
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            timeout=10,
        )
        location_response.raise_for_status()
        locations = location_response.json().get("results", [])
        if not locations:
            return f"Could not find a location matching '{city}'."

        location = locations[0]
        weather_response = requests.get(
            WEATHER_URL,
            params={
                "latitude": location["latitude"],
                "longitude": location["longitude"],
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
                "timezone": "auto",
            },
            timeout=10,
        )
        weather_response.raise_for_status()
        current = weather_response.json()["current"]
        description = WEATHER_DESCRIPTIONS.get(
            current["weather_code"],
            f"weather code {current['weather_code']}",
        )
        place = ", ".join(
            part for part in (location.get("name"), location.get("country")) if part
        )
        return (
            f"Weather in {place}: {current['temperature_2m']}°C, {description}; "
            f"feels like {current['apparent_temperature']}°C, "
            f"humidity {current['relative_humidity_2m']}%, "
            f"wind {current['wind_speed_10m']} km/h."
        )
    except (requests.RequestException, KeyError, TypeError, ValueError) as error:
        return f"Weather lookup failed: {error}"


def get_news(limit=3):
    try:
        response = requests.get(NEWS_FEED_URL, timeout=10)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        articles = root.findall("./channel/item")[:limit]
        if not articles:
            return "No news headlines are currently available."

        lines = ["Latest BBC World News headlines:"]
        for article in articles:
            title = article.findtext("title", default="").strip()
            link = article.findtext("link", default="").strip()
            if title:
                lines.append(f"- {title}" + (f" ({link})" if link else ""))
        return "\n".join(lines)
    except (requests.RequestException, ET.ParseError, ValueError) as error:
        return f"News lookup failed: {error}"
