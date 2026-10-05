import pytest

from app.crisis import assess_crisis
from app.regions import REGIONAL_CRISIS_RESOURCES, get_crisis_resource, get_deployment_region


def test_every_region_cites_a_source():
    for code, entry in REGIONAL_CRISIS_RESOURCES.items():
        assert entry["sources"], code
        assert all(url.startswith("https://") for url in entry["sources"]), code
        assert entry["checked_on"], code


def test_crisis_numbers_follow_region_not_language(monkeypatch):
    monkeypatch.setenv("DEPLOYMENT_REGION", "AE")
    level, res = assess_crisis("I want to kill myself", "hi")
    assert level == "crisis"
    assert res["region"] == "AE"
    assert "800 4673" in res["spoken_message"]
    assert "कृपया" in res["spoken_message"]  # spoken script stays in the patient's language


def test_explicit_region_overrides_env(monkeypatch):
    monkeypatch.setenv("DEPLOYMENT_REGION", "US")
    _, res = assess_crisis("magpapakamatay ako", "fil", region="PH")
    assert res["region"] == "PH"
    assert "1553" in res["helpline_number"]


def test_default_region_is_us(monkeypatch):
    monkeypatch.delenv("DEPLOYMENT_REGION", raising=False)
    assert get_deployment_region() == "US"


def test_unknown_region_falls_back_without_numbers(monkeypatch):
    monkeypatch.setenv("DEPLOYMENT_REGION", "ZZ")
    res = get_crisis_resource("ar")
    assert res["region"] == "INTL"
    assert res["helpline_number"] == ""
    assert "{" not in res["spoken_message"]


@pytest.mark.parametrize("language", ["en", "hi", "ar", "fil", "xx"])
@pytest.mark.parametrize("region", list(REGIONAL_CRISIS_RESOURCES))
def test_templates_fill_for_every_language_and_region(language, region):
    res = get_crisis_resource(language, region)
    assert res["spoken_message"] and "{" not in res["spoken_message"]
