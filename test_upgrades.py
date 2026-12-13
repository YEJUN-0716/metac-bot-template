"""Offline checks for upgrades.py and its wiring in main.py. No keys, no network.
Run: python test_upgrades.py"""
import asyncio
import os
import sys
from types import SimpleNamespace

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

from test_budget import _block_external_network  # noqa: E402

if __name__ == "__main__":
    sys.addaudithook(_block_external_network)

import litellm  # noqa: E402

import main  # noqa: E402
import upgrades  # noqa: E402
from forecasting_tools import Percentile  # noqa: E402


def test_narrow_shrinks_only_wide_distributions() -> None:
    wide = [(0.1, 10.0), (0.2, 20.0), (0.4, 40.0), (0.6, 60.0), (0.8, 80.0), (0.9, 90.0)]
    out, factor = upgrades.narrow_percentiles(wide, 0, 100, max_span_ratio=0.5)
    assert factor is not None and abs(factor - 0.5 / 0.8) < 1e-9
    values = [v for _, v in out]
    assert values == sorted(values)  # order kept
    assert abs((values[-1] - values[0]) - 50) < 1e-9  # p10..p90 now 50% of range
    assert abs((out[2][1] + out[3][1]) / 2 - 50) < 1e-9  # median kept

    narrow = [(0.1, 45.0), (0.5, 50.0), (0.9, 55.0)]
    assert upgrades.narrow_percentiles(narrow, 0, 100) == (narrow, None)
    # Log-scaled, open or broken bounds are left alone.
    assert upgrades.narrow_percentiles(wide, 0, 100, zero_point=-1)[1] is None
    assert upgrades.narrow_percentiles(wide, None, 100)[1] is None
    assert upgrades.narrow_percentiles(wide, 100, 0)[1] is None


def test_narrow_percentile_list_uses_question_bounds() -> None:
    q = SimpleNamespace(lower_bound=0.0, upper_bound=100.0, zero_point=None)
    pl = [Percentile(percentile=p, value=v) for p, v in [(0.1, 5), (0.5, 50), (0.9, 95)]]
    out, note = main.narrow_percentile_list(pl, q)
    assert note.startswith("[Post-processing]")
    assert abs((out[-1].value - out[0].value) - 100 * main.MAX_SPAN_RATIO) < 1e-9
    q.zero_point = 0.0
    assert main.narrow_percentile_list(pl, q) == (pl, "")


def test_find_market_symbols() -> None:
    f = upgrades.find_market_symbols
    assert f("What will Anthropic (ANT) close at on Friday, December 11?") == ["ANT"]
    assert f("What will NVIDIA (NVDA) stock close at?") == ["NVDA"]
    assert f("Will the USD/JPY exchange rate be above 150?") == ["USDJPY=X"]
    assert f("Berkshire (BRK.B) share price on Dec 31?") == ["BRK-B"]
    # Acronyms and non-market questions are ignored.
    assert f("How many UN (UN) members will vote in favour?") == []
    assert f("What will the WHO (WHO) report as the price of care?") == []
    assert f("How many measles cases will Bangladesh (BGD) report?") == []
    many = "Prices: (AAA) (BBB) (CCC) (DDD) close"
    assert len(f(many)) == upgrades.MAX_SYMBOLS


def _ts(day: str) -> int:
    from datetime import datetime, timezone

    return int(datetime.fromisoformat(day).replace(hour=14, tzinfo=timezone.utc).timestamp())


def test_parse_and_format_yahoo_chart() -> None:
    data = {
        "chart": {
            "result": [
                {
                    "meta": {"symbol": "NVDA", "currency": "USD", "shortName": "NVIDIA",
                             "regularMarketPrice": 191.5},
                    "timestamp": [_ts("2026-12-11"), _ts("2026-12-12"), _ts("2026-12-13")],
                    "indicators": {"quote": [{"close": [188.0, None, 191.5]}]},
                }
            ]
        }
    }
    q = upgrades.parse_yahoo_chart(data)
    assert q["rows"] == [("2026-12-11", 188.0), ("2026-12-13", 191.5)]
    from datetime import datetime, timezone

    block = upgrades.format_market_block([q], datetime(2026, 12, 13, tzinfo=timezone.utc))
    assert "NVDA (NVIDIA), USD: 2026-12-11 188" in block and "latest price 191.5" in block
    assert upgrades.format_market_block([], datetime.now(timezone.utc)) == ""


def test_market_block_never_raises() -> None:
    def broken(symbol):
        raise OSError("offline")

    text = "What will NVIDIA (NVDA) stock close at?"
    assert asyncio.run(upgrades.market_data_block(text, fetch=broken)) == ""
    assert asyncio.run(upgrades.market_data_block("Will it rain?", fetch=broken)) == ""


def test_rotation_gives_one_strong_per_question() -> None:
    r = upgrades.ModelRotation(["strong", "cheap", "cheap"])
    assert [r.next(1) for _ in range(3)] == ["strong", "cheap", "cheap"]
    assert r.next(2) == "strong"
    r.reset(1)
    assert r.next(1) == "strong"


def test_make_bot_upgrades_main_arm_only() -> None:
    plain = main.make_bot("none", publish=False)
    assert plain.forecast_rotation is None and not plain.narrow_numeric
    assert plain.prompt_version == "v1"

    bot = main.make_bot("none", publish=False, upgraded=True)
    assert bot.prompt_version == "v3" and bot.narrow_numeric and bot.market_data
    models = [m.model for m in bot.forecast_rotation.models]
    assert models.count(main.STRONG_MODEL) == main.STRONG_PREDICTIONS
    assert len(models) == main.PREDICTIONS_PER_QUESTION
    assert "openai/gpt-6.2-sol+openai/gpt-6-luna+openai/gpt-6-luna|3x" in bot.arm_config
    assert "+market" in bot.arm_config and "narrow=0.5" in bot.arm_config

    shadow = main.make_bot("none", publish=False, research_source=bot)
    assert shadow.forecast_rotation is None and not shadow.market_data
    try:
        main.make_bot("none", publish=False, research_source=bot, upgraded=True)
    except ValueError:
        pass
    else:
        raise AssertionError("shadow arm must not take upgrades")


def test_strong_model_is_priced_for_the_cost_cap() -> None:
    cost = litellm.model_cost[main.STRONG_MODEL]
    assert cost["input_cost_per_token"] == main.STRONG_MODEL_PRICES[main.STRONG_MODEL][0]
    assert cost["output_cost_per_token"] == main.STRONG_MODEL_PRICES[main.STRONG_MODEL][1]


def test_forecast_llm_follows_rotation_and_research_resets_it() -> None:
    bot = main.make_bot("none", publish=False, upgraded=True)
    bot.market_data = False  # no network here
    q = SimpleNamespace(id_of_question=7, page_url="x", question_text="q",
                        background_info="")
    got = [bot._forecast_llm(q).model for _ in range(2)]
    assert got[0] == main.STRONG_MODEL and got[1] == main.CHEAP_MODEL

    async def run():
        bot._fetch_research = lambda question: asyncio.sleep(0, result="r")
        assert await bot.run_research(q) == "r"

    asyncio.run(run())
    assert bot._forecast_llm(q).model == main.STRONG_MODEL


def test_market_data_reaches_main_but_not_shared_research() -> None:
    bot = main.make_bot("none", publish=False, upgraded=True)
    q = SimpleNamespace(id_of_question=8, page_url="x",
                        question_text="What will NVIDIA (NVDA) stock close at?",
                        background_info="")

    async def run():
        loop = asyncio.get_running_loop()
        shared = loop.create_future()
        bot._shared_research[8] = shared
        bot._fetch_research = lambda question: asyncio.sleep(0, result="news")
        orig = upgrades.market_data_block

        async def fake_block(text, fetch=None):
            return "## Market data\n- NVDA 191.5"

        upgrades.market_data_block = fake_block
        try:
            research = await bot.run_research(q)
        finally:
            upgrades.market_data_block = orig
        assert research.startswith("news") and "NVDA 191.5" in research
        assert shared.result() == "news"

    asyncio.run(run())


if __name__ == "__main__":
    test_narrow_shrinks_only_wide_distributions()
    test_narrow_percentile_list_uses_question_bounds()
    test_find_market_symbols()
    test_parse_and_format_yahoo_chart()
    test_market_block_never_raises()
    test_rotation_gives_one_strong_per_question()
    test_make_bot_upgrades_main_arm_only()
    test_strong_model_is_priced_for_the_cost_cap()
    test_forecast_llm_follows_rotation_and_research_resets_it()
    test_market_data_reaches_main_but_not_shared_research()
    print("ok")
