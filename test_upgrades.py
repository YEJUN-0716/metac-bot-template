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


def test_narrow_skips_open_bounds_and_stays_valid_for_the_sdk() -> None:
    """PR #7 review: with an open upper bound, a valid p10=100..p90=200 forecast on
    [0, 100] was narrowed to p10=135 and the SDK rejected it."""
    from forecasting_tools import DiscreteQuestion, NumericDistribution, NumericQuestion

    raw = [(0.1, 100), (0.2, 120), (0.4, 150), (0.6, 160), (0.8, 180), (0.9, 200)]
    pl = [Percentile(percentile=p, value=v) for p, v in raw]
    for cls, extra in ((NumericQuestion, {}), (DiscreteQuestion, {"cdf_size": 102})):
        q = cls(question_text="x", id_of_post=1, id_of_question=2, lower_bound=0,
                upper_bound=100, open_lower_bound=False, open_upper_bound=True, **extra)
        out, note = main.narrow_percentile_list(pl, q)
        assert (out, note) == (pl, "")
        assert len(NumericDistribution.from_question(out, q).cdf) > 0
    # Closed bounds: narrowed values stay inside and the SDK accepts them.
    closed = [(0.1, 2), (0.2, 15), (0.4, 40), (0.6, 60), (0.8, 85), (0.9, 98)]
    pl = [Percentile(percentile=p, value=v) for p, v in closed]
    for cls, extra in ((NumericQuestion, {}), (DiscreteQuestion, {"cdf_size": 102})):
        q = cls(question_text="x", id_of_post=1, id_of_question=2, lower_bound=0,
                upper_bound=100, open_lower_bound=False, open_upper_bound=False, **extra)
        out, note = main.narrow_percentile_list(pl, q)
        assert note and all(0 <= x.value <= 100 for x in out)
        assert len(NumericDistribution.from_question(out, q).cdf) > 0
    # Values already outside the bounds are left alone.
    outside = [(0.1, -10.0), (0.5, 50.0), (0.9, 90.0)]
    assert upgrades.narrow_percentiles(outside, 0, 100)[1] is None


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
    # PR #7 review: "price" alone made this acronym a ticker.
    assert f("Will the Climate Action Tracker (CAT) rate the carbon price as adequate?") == []
    many = "Stock prices: (AAA) (BBB) (CCC) (DDD)"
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


def test_string_closes_do_not_stop_the_forecast() -> None:
    """PR #7 review: a string close passed parsing and then crashed formatting,
    outside the per-symbol try, which stopped the main arm."""
    data = {"chart": {"result": [{
        "meta": {"symbol": "NVDA", "currency": "USD", "regularMarketPrice": "191.5"},
        "timestamp": [_ts("2026-12-11"), _ts("2026-12-12")],
        "indicators": {"quote": [{"close": ["188.0", 189.5]}]},
    }]}}
    q = upgrades.parse_yahoo_chart(data)
    assert q["rows"] == [("2026-12-12", 189.5)] and q["last_price"] is None

    def bad_shape(symbol):
        return {"symbol": "X", "name": "", "currency": "", "last_price": None,
                "rows": [("2026-12-12", "not a number")]}

    text = "What will NVIDIA (NVDA) stock close at?"
    assert asyncio.run(upgrades.market_data_block(text, fetch=bad_shape)) == ""


def test_market_block_never_raises() -> None:
    def broken(symbol):
        raise OSError("offline")

    text = "What will NVIDIA (NVDA) stock close at?"
    assert asyncio.run(upgrades.market_data_block(text, fetch=broken)) == ""
    assert asyncio.run(upgrades.market_data_block("Will it rain?", fetch=broken)) == ""


def test_rotation_gives_at_most_one_strong_per_post() -> None:
    r = upgrades.ModelRotation(["strong", "cheap", "cheap"])
    assert [r.next(1) for _ in range(3)] == ["strong", "cheap", "cheap"]
    assert r.next(2) == "strong"
    # More calls on the same post (conditional sub-questions, a second pass) stay cheap.
    assert [r.next(1) for _ in range(9)] == ["cheap"] * 9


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
    assert "+market+pm" in bot.arm_config and "narrow=0.5" in bot.arm_config
    assert bot.prediction_markets

    shadow = main.make_bot("none", publish=False, research_source=bot)
    assert shadow.forecast_rotation is None and not shadow.market_data
    assert not shadow.prediction_markets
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


def test_forecast_llm_one_strong_per_post_across_subquestions_and_reruns() -> None:
    """PR #7 review: a conditional post (4 sub-questions x 3 predictions) called the
    strong model 4 times, and forecasting the same question twice called it twice."""
    bot = main.make_bot("none", publish=False, upgraded=True)
    bot.market_data = bot.prediction_markets = bot.source_pages = bot.similar_questions = False  # no network here
    subs = [SimpleNamespace(id_of_question=100 + i, id_of_post=7, page_url="x",
                            question_text="q", background_info="") for i in range(4)]
    models = [bot._forecast_llm(q).model for q in subs for _ in range(3)]
    assert models.count(main.STRONG_MODEL) == main.STRONG_PREDICTIONS

    async def run():
        bot._fetch_research = lambda question: asyncio.sleep(0, result="r")
        assert await bot.run_research(subs[0]) == "r"  # research no longer resets

    asyncio.run(run())
    assert bot._forecast_llm(subs[0]).model == main.CHEAP_MODEL
    other = SimpleNamespace(id_of_question=9, id_of_post=None, page_url="x")
    assert bot._forecast_llm(other).model == main.STRONG_MODEL  # falls back to question id


def test_market_data_reaches_main_but_not_shared_research() -> None:
    bot = main.make_bot("none", publish=False, upgraded=True)
    q = SimpleNamespace(id_of_question=8, id_of_post=8, page_url="x",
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

        async def fake_pm(text, search=None):
            return "## Prediction markets\n- 40%"

        orig_pm = upgrades.prediction_market_block
        upgrades.market_data_block = fake_block
        upgrades.prediction_market_block = fake_pm
        try:
            research = await bot.run_research(q)
        finally:
            upgrades.market_data_block = orig
            upgrades.prediction_market_block = orig_pm
        assert research.startswith("news") and "NVDA 191.5" in research
        assert "Prediction markets" in research
        assert shared.result() == "news"

    asyncio.run(run())


def test_tournament_failure_does_not_skip_the_next() -> None:
    """PR #7 review: in tournament mode a failure loading the Fall questions skipped
    MiniBench too."""
    calls = []

    class FakeBot:
        async def forecast_on_tournament(self, tid, return_exceptions=True):
            calls.append(tid)
            if tid == "fall":
                raise RuntimeError("Fall list unavailable")
            return ["minibench report"]

    out = main.forecast_each_tournament(FakeBot(), ["fall", "minibench"])
    assert calls == ["fall", "minibench"]
    assert isinstance(out[0], RuntimeError) and out[1] == "minibench report"


MARKETS = [
    {"question": "Will Donald Trump be impeached during his second term?", "probability": 0.67,
     "outcomeType": "BINARY", "isResolved": False, "volume": 150000, "url": "u1"},
    {"question": "Will Brazil's ferroniobium exports exceed 30 kt?", "probability": 0.98,
     "outcomeType": "BINARY", "isResolved": False, "volume": 400, "url": "u2"},
    {"question": "Donald Trump impeached before 2027?", "probability": 0.5,
     "outcomeType": "BINARY", "isResolved": True, "url": "u3"},
    {"question": "Who will impeach Donald Trump?", "probability": None,
     "outcomeType": "MULTIPLE_CHOICE", "isResolved": False, "url": "u4"},
]


def test_relevant_markets_keep_only_open_binary_on_topic() -> None:
    q = "Will Donald Trump be impeached before 2027?"
    kept = upgrades.relevant_markets(q, MARKETS)
    assert [m["url"] for m in kept] == ["u1"]
    assert upgrades.relevant_markets("Will South Korea export more?", MARKETS) == []
    from datetime import datetime, timezone

    block = upgrades.format_prediction_markets(kept, datetime(2026, 12, 13, tzinfo=timezone.utc))
    assert "Manifold" in block and "67%" in block and "volume 150,000" in block
    assert upgrades.format_prediction_markets([], datetime.now(timezone.utc)) == ""


def test_prediction_market_block_never_raises() -> None:
    def broken(term):
        raise OSError("offline")

    q = "Will Donald Trump be impeached before 2027?"
    assert asyncio.run(upgrades.prediction_market_block(q, search=broken)) == ""
    assert asyncio.run(upgrades.prediction_market_block(q, search=lambda t: [{"bad": 1}])) == ""
    got = asyncio.run(upgrades.prediction_market_block(q, search=lambda t: MARKETS))
    assert "67%" in got


def test_v3_numeric_asks_for_tails_and_the_sdk_accepts_them() -> None:
    from forecasting_tools import NumericDistribution, NumericQuestion

    bot = main.make_bot("none", publish=False, upgraded=True)
    fmt = bot._numeric_answer_format()
    assert fmt.splitlines()[0].startswith("Percentile 2.5:")
    assert fmt.splitlines()[-1].startswith("Percentile 97.5:") and len(fmt.splitlines()) == 8
    old = main.make_bot("none", publish=False)._numeric_answer_format()
    assert old.splitlines()[0].startswith("Percentile 10:") and len(old.splitlines()) == 6
    q = NumericQuestion(question_text="x", id_of_post=1, id_of_question=2, lower_bound=0,
                        upper_bound=100, open_lower_bound=False, open_upper_bound=False)
    pts = [(0.025, 5), (0.1, 20), (0.2, 30), (0.4, 45), (0.6, 55), (0.8, 70), (0.9, 80), (0.975, 95)]
    pl = [Percentile(percentile=p, value=v) for p, v in pts]
    out, note = main.narrow_percentile_list(pl, q)   # 10..90 = 60% of range -> narrowed
    assert note and len(out) == 8
    assert len(NumericDistribution.from_question(out, q).cdf) > 0


def test_timing_rules_only_on_v3() -> None:
    assert "NOT yet been determined" in main.make_bot("none", publish=False, upgraded=True)._timing_assumption()
    assert main.make_bot("none", publish=False)._timing_assumption() == ""


def test_strong_forecast_counts_twice_in_aggregation() -> None:
    from forecasting_tools import BinaryQuestion, ReasonedPrediction

    bot = main.make_bot("none", publish=False, upgraded=True)
    assert "strong_weight=2" in bot.arm_config
    strong = bot.forecast_rotation.models[0]
    cheap = bot.forecast_rotation.models[1]
    assert strong is not cheap
    replies = {id(strong): "strong says 0.9", id(cheap): "cheap says"}

    async def fake_invoke(self, prompt):
        return replies[id(self)]

    q = BinaryQuestion(question_text="x", id_of_post=77, id_of_question=78)
    orig = type(strong).invoke
    type(strong).invoke = fake_invoke
    try:
        got = [asyncio.run(bot._invoke_forecast(q, "p")) for _ in range(3)]
    finally:
        type(strong).invoke = orig
    assert got == ["strong says 0.9", "cheap says", "cheap says"]
    # The library passes bare values to aggregation; _make_prediction tags the strong one.
    from forecasting_tools import ForecastBot

    outs = iter([
        ReasonedPrediction(prediction_value=0.9, reasoning="strong says 0.9"),
        ReasonedPrediction(prediction_value=0.3, reasoning="cheap says"),
        ReasonedPrediction(prediction_value=0.4, reasoning="cheap says"),
    ])

    async def fake_make(self, question, research):
        return next(outs)

    orig_make = ForecastBot._make_prediction
    ForecastBot._make_prediction = fake_make
    try:
        values = [asyncio.run(bot._make_prediction(q, "r")).prediction_value for _ in range(3)]
    finally:
        ForecastBot._make_prediction = orig_make
    weighted = asyncio.run(bot._aggregate_predictions(values, q))
    assert weighted > 0.4  # the unweighted median would be 0.4
    assert len(bot._individual_predictions[78]) == 3  # the log keeps the raw three
    assert 78 not in bot._strong_values  # consumed, so a rerun starts clean
    assert asyncio.run(bot._aggregate_predictions(values, q)) == 0.4

    shadow = main.make_bot("none", publish=False, research_source=bot)
    assert shadow._weighted(values, q) == values and "strong_weight" not in shadow.arm_config


def test_daily_quota_caps_resets_and_spaces(tmp_path=None) -> None:
    import tempfile
    from datetime import datetime, timezone
    from pathlib import Path

    d = Path(tmp_path or tempfile.mkdtemp())
    now = [datetime(2026, 12, 13, 10, 0, tzinfo=timezone.utc)]  # 02:00 PST, 12-13
    q = upgrades.DailyQuota(d / "q.json", daily_cap=2, min_interval_s=13, clock=lambda: now[0])
    assert q.take() and q.take() and not q.take()
    assert q.used_today() == 2
    now[0] = datetime(2026, 12, 14, 7, 59, tzinfo=timezone.utc)  # 23:59 PST, still 12-13
    assert not q.take()
    now[0] = datetime(2026, 12, 14, 8, 0, tzinfo=timezone.utc)  # 00:00 PST 12-14 -> reset
    assert q.take() and q.used_today() == 1
    (d / "q.json").write_text("not json", encoding="utf-8")
    assert q.used_today() == 0

    slept, t = [], [100.0]

    async def fake_sleep(s):
        slept.append(s)
        t[0] += s

    async def two_calls():
        await q.wait_turn(monotonic=lambda: t[0], sleep=fake_sleep)
        await q.wait_turn(monotonic=lambda: t[0], sleep=fake_sleep)

    asyncio.run(two_calls())
    assert slept == [13]


def test_free_tier_llm_falls_back_to_luna() -> None:
    import tempfile
    from pathlib import Path

    class FakeLuna:
        calls = 0

        async def invoke(self, prompt):
            FakeLuna.calls += 1
            return "luna answer"

    quota = upgrades.DailyQuota(Path(tempfile.mkdtemp()) / "q.json", daily_cap=2, min_interval_s=0)
    llm = main.FreeTierLlm(model=main.FREE_MODEL, allowed_tries=1, fallback=FakeLuna(), quota=quota)
    results = iter(["gemini answer", RuntimeError("429 RESOURCE_EXHAUSTED")])

    async def fake_super_invoke(self, prompt, *a, **k):
        r = next(results)
        if isinstance(r, Exception):
            raise r
        return r

    orig = main.CappedLlm.invoke
    main.CappedLlm.invoke = fake_super_invoke
    try:
        assert asyncio.run(llm.invoke("p")) == "gemini answer"
        assert asyncio.run(llm.invoke("p")) == "luna answer"   # 429 -> luna
        assert asyncio.run(llm.invoke("p")) == "luna answer"   # cap of 2 used -> luna, no call
    finally:
        main.CappedLlm.invoke = orig
    assert FakeLuna.calls == 2 and llm.fallbacks == 2 and quota.used_today() == 2


def test_free_model_takes_one_cheap_slot_only_with_a_key() -> None:
    import os

    old = os.environ.pop("GEMINI_API_KEY", None)
    try:
        bot = main.make_bot("none", publish=False, upgraded=True)
        assert not any(isinstance(m, main.FreeTierLlm) for m in bot.forecast_rotation.models)
        os.environ["GEMINI_API_KEY"] = "test-key"
        bot = main.make_bot("none", publish=False, upgraded=True)
        models = bot.forecast_rotation.models
        assert [type(m).__name__ for m in models] == ["CappedLlm", "FreeTierLlm", "CappedLlm"]
        assert "gemini/gemini-4-hydrogen" in bot.arm_config
        shadow = main.make_bot("none", publish=False, research_source=bot)
        assert shadow.forecast_rotation is None
    finally:
        os.environ.pop("GEMINI_API_KEY", None)
        if old is not None:
            os.environ["GEMINI_API_KEY"] = old


def test_criteria_query_adds_names_and_dates_not_in_title() -> None:
    q = upgrades.criteria_query(
        "How many UN member states will vote in favour of the resolution on the US embargo against Cuba?",
        "Resolves per the UN General Assembly press release for the vote expected on 29 October 2026.",
        "If no vote occurs before December 31, 2026, resolves annulled.",
    )
    assert q.endswith("(29 October 2026; UN General Assembly; December 31, 2026)"), q
    assert upgrades.criteria_query("Will it rain?", None, None) == "Will it rain?"
    assert upgrades.criteria_query("Will it rain?", "Resolves Yes if it rains.", "") == "Will it rain?"
    many = ", ".join(f"Name{i} Corp" for i in range(20))
    assert upgrades.criteria_query("T", many, None).count(";") == upgrades.MAX_CRITERIA_TERMS - 1


def test_criteria_search_only_on_main_arm_and_only_for_asknews() -> None:
    bot = main.make_bot("none", publish=False, upgraded=True)
    assert bot.criteria_search and "+criteria" in bot.arm_config
    shadow = main.make_bot("none", publish=False, research_source=bot)
    assert not shadow.criteria_search


def test_source_urls_skip_metaculus_social_and_binaries() -> None:
    text = ("See https://www.metaculus.com/faq/#definitions and https://x.com/a, data at "
            "https://stats.example.gov/table.pdf, https://stats.example.gov/latest. "
            "Also https://news.example.com/p?id=3), https://a.example.org/1 https://b.example.org/2")
    assert upgrades.source_urls(text) == [
        "https://stats.example.gov/latest", "https://news.example.com/p?id=3"]
    assert upgrades.source_urls(None, "") == []


def test_source_pages_block_keeps_content_and_never_raises() -> None:
    page = "Menu\nHome\nSearch\n" + "The agency reported 1,271 new suspected cases in week 44 of 2026.\n" * 80

    def fake(url):
        if "bad" in url:
            raise OSError("403")
        return page

    block = asyncio.run(upgrades.source_pages_block(
        "Per https://bad.example.org/x and https://good.example.org/y", fetch=fake))
    assert "### https://good.example.org/y" in block and "bad.example" not in block
    assert "Menu" not in block and "1,271" in block and "[...]" in block
    assert len(block) < upgrades.MAX_SOURCE_CHARS + 600
    assert asyncio.run(upgrades.source_pages_block("no urls here", fetch=fake)) == ""
    assert asyncio.run(upgrades.source_pages_block(
        "https://good.example.org/y", fetch=lambda u: "too short")) == ""
    html = "<html><head><title>t</title><script>x()</script></head><body><p>A &amp; B</p><nav>menu</nav></body></html>"
    assert upgrades.html_to_text(html) == "A & B"


def test_source_pages_only_on_main_arm() -> None:
    bot = main.make_bot("none", publish=False, upgraded=True)
    assert bot.source_pages and "+sources" in bot.arm_config
    assert not main.make_bot("none", publish=False, research_source=bot).source_pages


def test_v3_numeric_prompt_starts_from_past_values() -> None:
    import inspect

    src = inspect.getsource(main.FallTemplateBot2026._run_forecast_on_numeric)
    assert "past values of this exact quantity" in src
    assert "latest value plus that typical change" in src


def test_v3_multiple_choice_uses_criteria_rationale_not_moderate_spread() -> None:
    from forecasting_tools import MultipleChoiceQuestion

    seen = {}

    async def capture(self, question, prompt):
        seen[self.prompt_version] = prompt
        return None

    q = MultipleChoiceQuestion(question_text="Which?", id_of_post=5, id_of_question=6,
                               options=["A", "B"], resolution_criteria="Per the record.")
    orig = main.FallTemplateBot2026._multiple_choice_prompt_to_forecast
    main.FallTemplateBot2026._multiple_choice_prompt_to_forecast = capture
    try:
        for bot in (main.make_bot("none", publish=False, upgraded=True), main.make_bot("none", publish=False)):
            asyncio.run(bot._run_forecast_on_multiple_choice(q, "research"))
    finally:
        main.FallTemplateBot2026._multiple_choice_prompt_to_forecast = orig
    assert "moderate probability on most options" not in seen["v3"]
    assert "the criteria select at resolution time" in seen["v3"]
    assert "moderate probability on most options" in seen["v1"]  # old arm unchanged


def test_similar_questions_keep_same_series_and_never_raise() -> None:
    title = "How many new suspected measles cases will Bangladesh DGHS report for week 49?"
    search = {"results": [
        {"id": 1, "status": "resolved", "title": "How many new suspected measles cases will Bangladesh's DGHS report on 13 November?"},
        {"id": 2, "status": "resolved", "title": "Will Bitcoin close above $100k?"},
        {"id": 3, "status": "open", "title": "How many suspected measles cases will Bangladesh DGHS report next week?"},
        {"id": 9, "status": "resolved", "title": title},
        {"id": 4, "status": "resolved", "title": "Bangladesh DGHS measles cases annulled question"},
    ]}
    details = {
        1: {"title": "Measles Bangladesh 13 Nov", "question": {"resolution": 1271.0, "unit": "cases", "scheduled_close_time": "2026-11-02T00:00:00Z"}},
        4: {"title": "x", "question": {"resolution": "annulled"}},
    }

    def fake(path, token):
        if path.startswith("/api/posts/?"):
            assert "statuses=resolved" in path
            return search
        pid = int(path.strip("/").split("/")[-1])
        return details[pid]

    async def no_sleep(_):
        return None

    orig_sleep = upgrades.asyncio.sleep
    upgrades.asyncio.sleep = no_sleep
    try:
        block = asyncio.run(upgrades.similar_questions_block(title, 9, "t", get_json=fake))
        assert "(2026-11-02) Measles Bangladesh 13 Nov -> resolved: 1271.0 cases" in block
        assert "Bitcoin" not in block and "annulled" not in block
        def broken(path, token):
            raise OSError("429")
        assert asyncio.run(upgrades.similar_questions_block(title, 9, "t", get_json=broken)) == ""
        assert asyncio.run(upgrades.similar_questions_block("Will it?", 9, "t", get_json=fake)) == ""
    finally:
        upgrades.asyncio.sleep = orig_sleep
    bot = main.make_bot("none", publish=False, upgraded=True)
    assert bot.similar_questions and "+similar" in bot.arm_config
    assert not main.make_bot("none", publish=False, research_source=bot).similar_questions


def test_news_caution_in_v3_binary_and_mc_only() -> None:
    import inspect

    assert "News caution" in main.make_bot("none", publish=False, upgraded=True)._news_caution()
    assert main.make_bot("none", publish=False)._news_caution() == ""
    for fn in (main.FallTemplateBot2026._run_forecast_on_binary,
               main.FallTemplateBot2026._run_forecast_on_multiple_choice):
        assert "self._news_caution()" in inspect.getsource(fn)


if __name__ == "__main__":
    test_narrow_shrinks_only_wide_distributions()
    test_news_caution_in_v3_binary_and_mc_only()
    test_similar_questions_keep_same_series_and_never_raise()
    test_v3_multiple_choice_uses_criteria_rationale_not_moderate_spread()
    test_v3_numeric_prompt_starts_from_past_values()
    test_source_urls_skip_metaculus_social_and_binaries()
    test_source_pages_block_keeps_content_and_never_raises()
    test_source_pages_only_on_main_arm()
    test_criteria_query_adds_names_and_dates_not_in_title()
    test_criteria_search_only_on_main_arm_and_only_for_asknews()
    test_daily_quota_caps_resets_and_spaces()
    test_free_tier_llm_falls_back_to_luna()
    test_free_model_takes_one_cheap_slot_only_with_a_key()
    test_strong_forecast_counts_twice_in_aggregation()
    test_relevant_markets_keep_only_open_binary_on_topic()
    test_prediction_market_block_never_raises()
    test_v3_numeric_asks_for_tails_and_the_sdk_accepts_them()
    test_timing_rules_only_on_v3()
    test_narrow_skips_open_bounds_and_stays_valid_for_the_sdk()
    test_string_closes_do_not_stop_the_forecast()
    test_tournament_failure_does_not_skip_the_next()
    test_narrow_percentile_list_uses_question_bounds()
    test_find_market_symbols()
    test_parse_and_format_yahoo_chart()
    test_market_block_never_raises()
    test_rotation_gives_at_most_one_strong_per_post()
    test_make_bot_upgrades_main_arm_only()
    test_strong_model_is_priced_for_the_cost_cap()
    test_forecast_llm_one_strong_per_post_across_subquestions_and_reruns()
    test_market_data_reaches_main_but_not_shared_research()
    print("ok")
