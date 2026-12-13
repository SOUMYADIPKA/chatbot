import free_services


class FakeResponse:
    def __init__(self, payload=None, content=b""):
        self.payload = payload
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def test_weather_uses_free_geocoding_and_forecast(monkeypatch):
    responses = iter([
        FakeResponse({
            "results": [{
                "name": "London",
                "country": "United Kingdom",
                "latitude": 51.5,
                "longitude": -0.12,
            }]
        }),
        FakeResponse({
            "current": {
                "temperature_2m": 14.2,
                "apparent_temperature": 13.1,
                "relative_humidity_2m": 72,
                "weather_code": 2,
                "wind_speed_10m": 8.5,
            }
        }),
    ])
    calls = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return next(responses)

    monkeypatch.setattr(free_services.requests, "get", fake_get)

    result = free_services.get_weather("London")

    assert "Weather in London, United Kingdom: 14.2°C, partly cloudy" in result
    assert calls[0][0] == free_services.GEOCODING_URL
    assert calls[1][0] == free_services.WEATHER_URL
    assert all(call[1]["timeout"] == 10 for call in calls)
    assert "appid" not in calls[0][1].get("params", {})


def test_weather_reports_unknown_city(monkeypatch):
    monkeypatch.setattr(
        free_services.requests,
        "get",
        lambda *args, **kwargs: FakeResponse({"results": []}),
    )

    assert free_services.get_weather("No such city") == (
        "Could not find a location matching 'No such city'."
    )


def test_news_reads_limited_rss_headlines(monkeypatch):
    rss = b"""<?xml version="1.0"?>
    <rss><channel>
      <item><title>First headline</title><link>https://example.com/1</link></item>
      <item><title>Second headline</title><link>https://example.com/2</link></item>
    </channel></rss>"""
    monkeypatch.setattr(
        free_services.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(content=rss),
    )

    result = free_services.get_news(limit=1)

    assert "First headline" in result
    assert "https://example.com/1" in result
    assert "Second headline" not in result
