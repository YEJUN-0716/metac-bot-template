"""Offline checks for the budget settings in main.py. No API keys, no network:
litellm's mock_response fakes the LLM reply. Run: python test_budget.py"""
import asyncio
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"


def _block_external_network(event, args) -> None:
    # Windows asyncio uses a loopback socket pair to wake the event loop.
    if event == "socket.connect" and args[1][0] not in ("127.0.0.1", "::1"):
        raise AssertionError("External network access in offline tests")
    if event in ("socket.getaddrinfo", "socket.gethostbyname") and args[0] not in (
        None, "127.0.0.1", "::1",
    ):
        raise AssertionError("External DNS lookup in offline tests")


if __name__ == "__main__":
    sys.addaudithook(_block_external_network)

for k in ("ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET", "ASKNEWS_API_KEY"):
    os.environ.pop(k, None)

from forecasting_tools.ai_models.resource_managers.hard_limit_manager import (
    HardLimitExceededError,
)

import main
import upgrades


def _mock_llm(reply: str) -> "main.CappedLlm":
    # A string mock strips OpenRouter's provider prefix from the returned model ID.
    # Keep the registered ID so LiteLLM prices the mock with the local cost map.
    response = {
        "model": main.CHEAP_MODEL,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
    }
    return main.CappedLlm(model=main.CHEAP_MODEL, mock_response=response)


def test_no_paid_research_without_asknews() -> None:
    llms = main.budget_llms()
    assert llms["researcher"] == "no_research"
    os.environ["ASKNEWS_CLIENT_ID"], os.environ["ASKNEWS_SECRET"] = "x", "y"
    try:
        assert main.budget_llms()["researcher"] == "asknews/news-summaries"
    finally:
        os.environ.pop("ASKNEWS_CLIENT_ID")
        os.environ.pop("ASKNEWS_SECRET")
    for role in ("default", "summarizer", "parser"):
        assert llms[role].model == main.CHEAP_MODEL


def test_cost_is_tracked_and_cap_stops_calls() -> None:
    llm = _mock_llm("Probability: 40%")

    async def run() -> float:
        with main.MonetaryCostManager(1e-9) as cap:
            await llm.invoke("hello " * 1000)
            spent = cap.current_usage
            try:
                await llm.invoke("hello")
            except HardLimitExceededError:
                return spent
            raise AssertionError("cap did not stop the second call")

    spent = asyncio.run(run())
    assert spent > 0, "cost tracker read $0, so the per-run cap would never trigger"


def test_requests_are_spaced_under_the_rate_limit() -> None:
    main.MAX_REQUESTS_PER_MINUTE = 600  # 0.1 s apart, so the test stays fast
    llm = _mock_llm("ok")

    async def run() -> float:
        start = time.monotonic()
        await asyncio.gather(*(llm.invoke("hi") for _ in range(5)))  # like 3 predictions + parsing at once
        return time.monotonic() - start

    elapsed = asyncio.run(run())
    assert elapsed >= 0.4 - 0.02, f"5 concurrent calls took {elapsed:.2f}s; expected >= 0.4s at 600/min"


def _mock_bot(
    publish: bool, research: str = "none", research_source=None
) -> "main.FallTemplateBot2026":
    llms = main.budget_llms(research)
    mock = '{"prediction_in_decimal": 0.4} Probability: 40%'
    for role in ("default", "summarizer", "parser"):
        llms[role] = _mock_llm(mock)
    bot = main.FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=3,
        publish_reports_to_metaculus=publish,
        skip_previously_forecasted_questions=False,
        llms=llms,
    )
    bot.arm_config = main.arm_config_name(llms, 3)
    if research_source is not None:
        bot.research_source = research_source
        bot.prompt_version = "v2"
        bot.arm_config = main.arm_config_name(
            llms, 3, shared_research=True, prompt_version="v2"
        )
    return bot


def test_shadow_arm_is_logged_and_shares_the_run_cap() -> None:
    from forecasting_tools import BinaryQuestion

    main.MAX_REQUESTS_PER_MINUTE = 60000
    main.FORECAST_LOG_PATH = os.path.join(tempfile.mkdtemp(), "log.jsonl")
    bot = _mock_bot(publish=False)  # never publish in a test
    bot.shadow_bot = _mock_bot(publish=False)
    question = BinaryQuestion(
        question_text="Will X happen?",
        id_of_post=1,
        id_of_question=2,
        page_url="https://example.invalid/questions/1/",
    )

    async def run() -> float:
        with main.MonetaryCostManager(10) as run_cap:
            reports = await bot.forecast_questions([question], return_exceptions=True)
            assert not isinstance(reports[0], BaseException), reports[0]
            return run_cap.current_usage

    run_total = asyncio.run(run())
    rows = [json.loads(line) for line in open(main.FORECAST_LOG_PATH, encoding="utf-8")]
    assert len(rows) == 1
    row = rows[0]
    assert (row["post_id"], row["question_id"], row["type"]) == (1, 2, "BinaryQuestion")
    main_arm, shadow_arm = row["arms"]
    assert (main_arm["role"], shadow_arm["role"]) == ("main", "shadow")
    assert shadow_arm["published"] is False
    for arm in (main_arm, shadow_arm):
        assert arm["ok"] and arm["final"] == 0.4 and arm["individual"] == [0.4] * 3
        assert arm["config"] == "openai/gpt-6-luna|3x|research=no_research"
    # The run cap sees both arms' spending, not just the submitted one.
    assert abs(run_total - (main_arm["cost_usd"] + shadow_arm["cost_usd"])) < 1e-9
    assert shadow_arm["cost_usd"] > 0


def test_log_keeps_full_distributions() -> None:
    from forecasting_tools import (
        MultipleChoiceQuestion,
        NumericDistribution,
        NumericQuestion,
        Percentile,
        PredictedOptionList,
    )
    from forecasting_tools.data_models.multiple_choice_report import PredictedOption

    mc_q = MultipleChoiceQuestion(question_text="Which?", options=["a", "b"])
    mc = PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name="a", probability=0.7),
            PredictedOption(option_name="b", probability=0.3),
        ]
    )
    assert main.prediction_to_json(mc, mc_q) == {"a": 0.7, "b": 0.3}

    num_q = NumericQuestion(
        question_text="How many?",
        lower_bound=0,
        upper_bound=100,
        open_lower_bound=False,
        open_upper_bound=True,
    )
    dist = NumericDistribution.from_question(
        [Percentile(percentile=p / 10, value=p * 10) for p in range(1, 10)], num_q
    )
    cdf = main.prediction_to_json(dist, num_q)["cdf"]
    assert len(cdf) == num_q.cdf_size == 201
    assert cdf == sorted(cdf) and cdf[0] == 0.0  # closed lower bound
    assert main.prediction_to_json(0.25, num_q) == 0.25


def test_shadow_setting_rejects_typos() -> None:
    try:
        main.budget_llms("nonee")
    except ValueError:
        return
    raise AssertionError("an unknown research setting should fail at startup")


def test_binary_log_variants() -> None:
    question = main.BinaryQuestion(question_text="Will X happen?")
    arm = {"role": "main", "ok": True, "individual": [0.2, 0.5, 0.8], "final": 0.99}
    shadow = {"role": "shadow", "ok": True, "individual": [0.6] * 3, "final": None}
    row = main.forecast_log_row(question, [arm, shadow])
    assert row["schema"] == 2
    assert math.isclose(row["variants"]["logit_mean"], 0.5)
    assert math.isclose(row["variants"]["extremized_sqrt3"], 0.5)
    assert row["variants"]["clamp_03_97"] == 0.97
    assert math.isclose(row["variants_shadow"]["logit_mean"], 0.6)
    expected = 1 / (1 + math.exp(-math.sqrt(3) * math.log(0.6 / 0.4)))
    assert math.isclose(row["variants_shadow"]["extremized_sqrt3"], expected)
    assert "clamp_03_97" not in row["variants_shadow"]

    row = main.forecast_log_row(
        question, [dict(arm, individual=[]), dict(shadow, ok=False)]
    )
    assert row.keys().isdisjoint({"variants", "variants_shadow"})
    row = main.forecast_log_row(question, [dict(arm, individual=[None]), shadow])
    assert "variants" not in row and "variants_shadow" in row
    row = main.forecast_log_row(question, [dict(arm, individual=[0, 1], final=0.01)])
    assert math.isclose(row["variants"]["logit_mean"], 0.5)
    assert row["variants"]["clamp_03_97"] == 0.03
    for bad in (math.nan, math.inf, -math.inf):
        row = main.forecast_log_row(question, [dict(arm, individual=[0.5, bad])])
        assert row["variants"] == {"clamp_03_97": 0.97,
                                   "logit_shift_m040": upgrades.logit_shift(0.99, -0.4)}
        row = main.forecast_log_row(question, [dict(arm, individual=[bad], final=bad)])
        assert "variants" not in row
    multiple_choice = main.MultipleChoiceQuestion(question_text="Which?", options=["a", "b"])
    row = main.forecast_log_row(multiple_choice, [arm, shadow])
    assert row.keys().isdisjoint({"variants", "variants_shadow"})


def test_prompt_v2_shares_research() -> None:
    bot = _mock_bot(publish=False, research="asknews")
    shadow = _mock_bot(publish=False, research="asknews", research_source=bot)
    bot.shadow_bot = shadow
    question = main.BinaryQuestion(question_text="Will X happen?", id_of_question=2)
    research = "First news item.\n  Second news item."
    v1_rationale = (
        "You write your rationale remembering that good forecasters put extra weight "
        "on the status quo outcome since the world changes slowly most of the time."
    )
    v2_rationale = (
        "You write your rationale by applying the question's resolution criteria exactly as written. "
        "If the criteria are not met by the resolution date, the question resolves No — take that into account."
    )

    async def run():
        shadow_started = asyncio.Event()
        main_research = bot.run_research
        shadow_research = shadow.run_research

        async def start_main(q):
            await shadow_started.wait()
            return await main_research(q)

        async def start_shadow(q):
            shadow_started.set()
            return await shadow_research(q)

        with (
            patch.object(main, "AskNewsSearcher") as searcher,
            patch.object(bot, "run_research", start_main),
            patch.object(shadow, "run_research", start_shadow),
            patch.object(bot, "_run_forecast_on_binary", wraps=bot._run_forecast_on_binary) as main_forecast,
            patch.object(shadow, "_run_forecast_on_binary", wraps=shadow._run_forecast_on_binary) as shadow_forecast,
            patch.object(bot, "_binary_prompt_to_forecast", wraps=bot._binary_prompt_to_forecast) as main_prompt,
            patch.object(shadow, "_binary_prompt_to_forecast", wraps=shadow._binary_prompt_to_forecast) as shadow_prompt,
        ):
            fetch = AsyncMock(return_value=research)
            searcher.return_value.call_preconfigured_version = fetch
            result = await asyncio.wait_for(bot._run_individual_question(question), timeout=5)
            assert result.prediction == 0.4
            fetch.assert_awaited_once()
            for forecast in (main_forecast, shadow_forecast):
                assert forecast.await_count == 3
                assert all(call.args[1] == research for call in forecast.await_args_list)
            for v1, v2 in zip(main_prompt.await_args_list, shadow_prompt.await_args_list, strict=True):
                assert v1_rationale in v1.args[1]
                assert v2.args[1] == v1.args[1].replace(v1_rationale, v2_rationale)
            assert not bot._shared_research

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "log.jsonl"
        with (
            patch.object(main, "FORECAST_LOG_PATH", path),
            patch.object(main, "MAX_REQUESTS_PER_MINUTE", 60000),
            patch.object(main, "_next_request_slot", 0.0),
        ):
            asyncio.run(run())
        row = json.loads(path.read_text(encoding="utf-8"))

    assert row["schema"] == 2
    main_arm, shadow_arm = row["arms"]
    assert main_arm["config"] == "openai/gpt-6-luna|3x|research=asknews/news-summaries"
    assert shadow_arm["config"] == "openai/gpt-6-luna|3x|research=shared|prompt=v2"
    assert shadow_arm["ok"] and not shadow_arm["published"]
    assert "variants" in row and "variants_shadow" in row


def test_prompt_v2_main_research_failure() -> None:
    question = main.BinaryQuestion(question_text="Will X happen?", id_of_question=2)

    async def capture_failure(bot):
        try:
            await bot._run_individual_question(question)
        except Exception as exc:
            return type(exc), str(exc)
        raise AssertionError("The main question should have failed")

    async def run(fail_at, error):
        baseline = _mock_bot(publish=False)
        bot = _mock_bot(publish=False)
        bot.shadow_bot = _mock_bot(publish=False, research_source=bot)
        with (
            patch.object(baseline, fail_at, side_effect=LookupError(error)),
            patch.object(bot, fail_at, side_effect=LookupError(error)),
        ):
            expected = await capture_failure(baseline)
            actual = await asyncio.wait_for(capture_failure(bot), timeout=5)
            assert actual == expected
        assert not bot._shared_research

    for fail_at, error, shadow_error in (
        ("_get_research_prompt", "research failed", "research failed"),
        ("_initialize_notepad", "setup failed", "main research unavailable"),
    ):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "log.jsonl"
            with patch.object(main, "FORECAST_LOG_PATH", path):
                asyncio.run(run(fail_at, error))
            row = json.loads(path.read_text(encoding="utf-8"))
        main_arm, shadow_arm = row["arms"]
        assert not main_arm["ok"] and error in main_arm["error"]
        assert not shadow_arm["ok"] and shadow_error in shadow_arm["error"]
        assert row.keys().isdisjoint({"variants", "variants_shadow"})


def test_duplicate_question_gets_its_own_research() -> None:
    bot = main.make_bot("none", publish=False)
    shadow = main.make_bot("none", publish=False, research_source=bot)
    bot.shadow_bot = shadow
    question_id = 2
    question = main.BinaryQuestion(question_text="Will X happen?", id_of_question=question_id)

    async def run():
        first_started = asyncio.Event()
        finish_first = asyncio.Event()
        futures = []

        async def fetch(_question):
            futures.append(bot._shared_research[question_id])
            if len(futures) == 1:
                first_started.set()
                await finish_first.wait()
            return f"Research for invocation {len(futures)}"

        prediction = main.ReasonedPrediction(prediction_value=0.4, reasoning="Offline")
        with (
            patch.object(bot, "_fetch_research", side_effect=fetch),
            patch.object(bot, "summarize_research", return_value="Offline summary"),
            patch.object(bot, "_run_forecast_on_binary", return_value=prediction) as main_forecast,
            patch.object(shadow, "_run_forecast_on_binary", return_value=prediction) as shadow_forecast,
        ):
            first = asyncio.create_task(bot._run_individual_question(question))
            await first_started.wait()
            second = asyncio.create_task(bot._run_individual_question(question))
            await asyncio.sleep(0)
            finish_first.set()
            reports = await asyncio.gather(first, second)
            reports.append(await bot._run_individual_question(question))
            assert [report.prediction for report in reports] == [0.4] * 3
            expected = [
                f"Research for invocation {i}"
                for i in range(1, 4)
                for _ in range(main.PREDICTIONS_PER_QUESTION)
            ]
            for arm in (main_forecast, shadow_forecast):
                assert [call.args[1] for call in arm.await_args_list] == expected
        assert len(set(futures)) == 3
        assert not bot._shared_research
        assert not bot._active_shadow_runs

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "log.jsonl"
        with patch.object(main, "FORECAST_LOG_PATH", path):
            asyncio.run(asyncio.wait_for(run(), timeout=5))
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    for row in rows:
        for arm in row["arms"]:
            assert arm["ok"] and arm["individual"] == [0.4] * main.PREDICTIONS_PER_QUESTION


def test_make_bot_enables_summary_llm_only_for_main_arm() -> None:
    bot = main.make_bot("none", publish=False)
    shadow = main.make_bot("none", publish=False, research_source=bot)
    question = main.BinaryQuestion(question_text="Will X happen?")

    async def run():
        with patch.object(bot, "get_llm") as get_llm:
            get_llm.return_value.invoke = AsyncMock(return_value="Mock summary")
            assert await bot.summarize_research(question, "Offline research") == "Mock summary"
            get_llm.assert_called_once_with("summarizer", "llm")
            get_llm.return_value.invoke.assert_awaited_once()

        with patch.object(shadow, "get_llm") as get_llm:
            get_llm.return_value.invoke = AsyncMock()
            assert await shadow.summarize_research(question, "Offline research") == (
                "Summarize research was disabled for this run"
            )
            get_llm.assert_not_called()
            get_llm.return_value.invoke.assert_not_awaited()

        assert not bot.use_research_summary_to_forecast
        assert not shadow.use_research_summary_to_forecast

    asyncio.run(run())


if __name__ == "__main__":
    test_no_paid_research_without_asknews()
    test_cost_is_tracked_and_cap_stops_calls()
    test_requests_are_spaced_under_the_rate_limit()
    test_shadow_arm_is_logged_and_shares_the_run_cap()
    test_log_keeps_full_distributions()
    test_shadow_setting_rejects_typos()
    test_binary_log_variants()
    test_prompt_v2_shares_research()
    test_prompt_v2_main_research_failure()
    test_duplicate_question_gets_its_own_research()
    test_make_bot_enables_summary_llm_only_for_main_arm()
    print("ok")
