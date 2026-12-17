import argparse
import asyncio
import logging
import math
from datetime import datetime, timezone
from functools import cached_property
from typing import Literal

import dotenv

import upgrades

# Runtime helpers (env validation, banners, dependency-warning suppression).
from bot_helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

silence_noisy_dependencies()

from forecasting_tools import (
    AskNewsSearcher,
    BinaryQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    DateQuestion,
    DatePercentile,
    Percentile,
    ConditionalQuestion,
    ConditionalPrediction,
    PredictionTypes,
    PredictionAffirmed,
    BinaryPrediction,
    PredictedOptionList,
    ReasonedPrediction,
    SmartSearcher,
    clean_indents,
    structure_output,
)

import json
import os
import time
from pathlib import Path

import litellm
from forecasting_tools.ai_models.resource_managers.monetary_cost_manager import (
    MonetaryCostManager,
)

dotenv.load_dotenv()
logger = logging.getLogger(__name__)

# ---- Budget settings ($5 OpenRouter balance for the rest of the fall 2026 season) ----
# One cheap model for every role. Price from https://openrouter.ai/api/v1/models
# (checked 2026-10-21): $0.10 / 1M input tokens, $0.50 / 1M output tokens.
CHEAP_MODEL = "openrouter/openai/gpt-6-luna"
CHEAP_MODEL_PRICE_PER_TOKEN = (0.10e-6, 0.50e-6)  # (input, output) in USD
# Stop calling the LLM once one run has spent this much (USD). Questions left
# unforecast are retried on the next run because already-forecast ones are skipped.
MAX_COST_PER_RUN_USD = float(os.getenv("MAX_COST_PER_RUN_USD", "0.5"))
# New OpenRouter accounts get 20 requests/min per model; stay under it for the
# whole process (all questions, predictions and parsing calls share this).
MAX_REQUESTS_PER_MINUTE = float(os.getenv("MAX_REQUESTS_PER_MINUTE", "15"))
_next_request_slot = 0.0


async def wait_for_request_slot() -> None:
    """Space LLM requests 60/MAX_REQUESTS_PER_MINUTE seconds apart, process-wide.
    The slot is reserved before the first await, so concurrent callers never share one."""
    global _next_request_slot
    now = time.monotonic()
    slot = max(now, _next_request_slot)
    _next_request_slot = slot + 60 / MAX_REQUESTS_PER_MINUTE
    await asyncio.sleep(slot - now)

# litellm's price list does not know this model, so without this the cost
# tracker would read $0 and the per-run cap above would never trigger.
litellm.register_model(
    {
        CHEAP_MODEL: {
            "input_cost_per_token": CHEAP_MODEL_PRICE_PER_TOKEN[0],
            "output_cost_per_token": CHEAP_MODEL_PRICE_PER_TOKEN[1],
            "litellm_provider": "openrouter",
            "mode": "chat",
        }
    }
)


class CappedLlm(GeneralLlm):
    """GeneralLlm that refuses to call once an active MonetaryCostManager is spent
    (the library only checks the cap inside a litellm callback, which does not stop
    the call) and that waits for a rate-limit slot before every HTTP attempt."""

    async def _call_litellm(self, *args, **kwargs):
        await wait_for_request_slot()
        return await super()._call_litellm(*args, **kwargs)

    async def _invoke_with_request_cost_time_and_token_limits_and_retry(self, *args, **kwargs):
        MonetaryCostManager.raise_error_if_limit_would_be_reached()
        return await super()._invoke_with_request_cost_time_and_token_limits_and_retry(
            *args, **kwargs
        )


def has_asknews_keys() -> bool:
    return bool(
        (os.getenv("ASKNEWS_CLIENT_ID") and os.getenv("ASKNEWS_SECRET"))
        or os.getenv("ASKNEWS_API_KEY")
    )


def budget_llms(research: str = "auto") -> dict[str, str | GeneralLlm]:
    """research: "auto" (AskNews if its keys are set, else none), "asknews" or "none"."""
    # allowed_tries=5: the library retries failed calls (e.g. 429) with random
    # exponential backoff of 5-60 s between attempts.
    cheap = CappedLlm(model=CHEAP_MODEL, temperature=0.3, timeout=120, allowed_tries=5)
    if research == "auto":
        research = "asknews" if has_asknews_keys() else "none"
    if research not in ("asknews", "none"):
        raise ValueError(f"research must be auto, asknews or none, not {research!r}")
    return {
        "default": cheap,
        "summarizer": cheap,
        "parser": cheap,
        # AskNews is free for registered bots. Without its keys, skip research
        # instead of falling back to a paid search model (the library default
        # would be openrouter/openai/gpt-4o-search-preview).
        "researcher": "asknews/news-summaries" if research == "asknews" else "no_research",
    }


# ---- Shadow forecasts (see docs: scoring pre-registration) ----
# Each tournament/MiniBench question is forecast twice in the same run, at the same
# time: the main arm (submitted) and a shadow arm (never submitted, only logged).
# SHADOW_RESEARCH picks the shadow arm's research:
#   "same"  -> identical to the main arm (A/A, measures noise and correlation). Default.
#   "none"  -> no research. Use this once AskNews keys exist (main = AskNews, shadow = none).
#   "prompt_v2" -> share main research and test prompt v2, pausing the "none" AskNews comparison.
#   "asknews" -> AskNews. "off" -> no shadow arm.
SHADOW_RESEARCH = os.getenv("SHADOW_RESEARCH", "same")
FORECAST_LOG_PATH = os.getenv("FORECAST_LOG_PATH", "forecast_log.jsonl")
PREDICTIONS_PER_QUESTION = 3  # template default 5; 3 keeps a median at ~60% of the cost

# ---- Main-arm upgrades (2026-12-13, see upgrades.py) ----
# MAIN_UPGRADES=off restores the previous main arm exactly.
MAIN_UPGRADES = os.getenv("MAIN_UPGRADES", "on").strip().lower()
if MAIN_UPGRADES not in ("on", "off"):
    raise ValueError(f"MAIN_UPGRADES must be on or off, not {MAIN_UPGRADES!r}")
# One of the PREDICTIONS_PER_QUESTION forecasts uses a stronger model.
# Prices from https://openrouter.ai/api/v1/models (checked 2026-12-13), USD/token.
STRONG_MODEL_PRICES = {
    "openrouter/openai/gpt-6.2-sol": (2.00e-6, 10.00e-6),
    "openrouter/anthropic/claude-sonnet-5.5": (2.00e-6, 10.00e-6),
    "openrouter/google/gemini-4-hydrogen": (1.50e-6, 7.50e-6),
    "openrouter/anthropic/claude-opus-5.5": (4.00e-6, 20.00e-6),
}
STRONG_MODEL = os.getenv("STRONG_MODEL", "openrouter/openai/gpt-6.2-sol")
if STRONG_MODEL not in STRONG_MODEL_PRICES:
    # Without a registered price the per-run cost cap cannot see this model's spend.
    raise ValueError(f"STRONG_MODEL {STRONG_MODEL!r} has no price in STRONG_MODEL_PRICES")
STRONG_PREDICTIONS = int(os.getenv("STRONG_PREDICTIONS", "1"))
# How many times the strong model's forecast counts when the forecasts are aggregated.
# 2 with [strong, cheap, cheap] = the strong model is half the vote instead of a third of
# a median that the two cheap forecasts usually decide. No extra LLM calls.
STRONG_WEIGHT = int(os.getenv("STRONG_WEIGHT", "2"))
if STRONG_WEIGHT < 1:
    raise ValueError("STRONG_WEIGHT must be >= 1")
if not 0 <= STRONG_PREDICTIONS <= PREDICTIONS_PER_QUESTION:
    raise ValueError(f"STRONG_PREDICTIONS must be 0..{PREDICTIONS_PER_QUESTION}")
MAX_SPAN_RATIO = float(os.getenv("MAX_SPAN_RATIO", str(upgrades.DEFAULT_MAX_SPAN_RATIO)))
# Log-odds shift applied to every published binary forecast (negative = toward "no").
# 0 = off. No extra LLM calls. Evidence and risk: upgrades.BINARY_SHIFT_VARIANT.
BINARY_LOGIT_SHIFT = float(os.getenv("BINARY_LOGIT_SHIFT", "0"))
if not -2.0 <= BINARY_LOGIT_SHIFT <= 2.0:
    raise ValueError("BINARY_LOGIT_SHIFT must be within -2..2")
litellm.register_model(
    {
        STRONG_MODEL: {
            "input_cost_per_token": STRONG_MODEL_PRICES[STRONG_MODEL][0],
            "output_cost_per_token": STRONG_MODEL_PRICES[STRONG_MODEL][1],
            "litellm_provider": "openrouter",
            "mode": "chat",
        }
    }
)


# Free second model (2026-12-13): Gemini 4 Hydrogen on Google AI Studio's free tier
# takes one cheap slot of the main arm. Limits 5/min and 20/day, so a daily counter
# and spacing keep it inside them; anything else (cap reached, 429, error) uses luna.
FREE_MODEL = os.getenv("FREE_MODEL", "gemini/gemini-4-hydrogen")
FREE_DAILY_CAP = int(os.getenv("FREE_DAILY_CAP", "18"))  # of 20; 2 left for manual checks
FREE_MIN_INTERVAL_S = float(os.getenv("FREE_MIN_INTERVAL_S", "13"))  # 5/min -> 12 s
FREE_QUOTA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".local", "free_quota.json")
litellm.register_model(
    {
        FREE_MODEL: {
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
            "litellm_provider": FREE_MODEL.split("/", 1)[0],
            "mode": "chat",
        }
    }
)


def free_model_enabled() -> bool:
    return FREE_MODEL.lower() != "off" and bool(os.getenv("GEMINI_API_KEY"))


class FreeTierLlm(CappedLlm):
    """A free-tier model that falls back to `fallback` when the daily cap is used up
    or the call fails. One try only: a retried 429 would burn more of the day's 20."""

    def __init__(self, *args, fallback: GeneralLlm, quota: "upgrades.DailyQuota", **kwargs):
        super().__init__(*args, **kwargs)
        self._fallback = fallback
        self._quota = quota
        self.fallbacks = 0

    async def invoke(self, prompt, *args, **kwargs):
        if not self._quota.take():
            self.fallbacks += 1
            logger.info("FREE_MODEL_CAP_REACHED: using fallback")
            return await self._fallback.invoke(prompt, *args, **kwargs)
        await self._quota.wait_turn()
        try:
            out = await super().invoke(prompt, *args, **kwargs)
            if not isinstance(out, str) or not out.strip():
                raise ValueError("empty response")
            return out
        except Exception as e:
            self.fallbacks += 1
            logger.warning(f"FREE_MODEL_FAILED: {type(e).__name__}: {str(e)[:200]}")
            return await self._fallback.invoke(prompt, *args, **kwargs)


def free_llm(fallback: GeneralLlm) -> FreeTierLlm:
    quota = upgrades.DailyQuota(Path(FREE_QUOTA_FILE), FREE_DAILY_CAP, FREE_MIN_INTERVAL_S)
    return FreeTierLlm(
        model=FREE_MODEL, temperature=0.3, timeout=180, allowed_tries=1,
        fallback=fallback, quota=quota,
    )


def strong_llm() -> "CappedLlm":
    return CappedLlm(model=STRONG_MODEL, temperature=0.3, timeout=180, allowed_tries=5)


def arm_config_name(
    llms: dict[str, str | GeneralLlm],
    predictions: int,
    *,
    shared_research: bool = False,
    prompt_version: Literal["v1", "v2", "v3"] = "v1",
    rotation: "upgrades.ModelRotation | None" = None,
    narrow: bool = False,
    market: bool = False,
) -> str:
    if rotation is None:
        model = GeneralLlm.to_model_name(llms["default"]).removeprefix("openrouter/")
    else:
        names = [GeneralLlm.to_model_name(m).removeprefix("openrouter/") for m in rotation.models]
        model = "+".join(names)
    research = "shared" if shared_research else GeneralLlm.to_model_name(llms["researcher"])
    if market:
        research += "+market+pm+criteria+sources+similar"
    prompt = f"|prompt={prompt_version}" if prompt_version != "v1" else ""
    extra = f"|narrow={MAX_SPAN_RATIO:g}" if narrow else ""
    if rotation is not None and STRONG_WEIGHT > 1:
        extra += f"|strong_weight={STRONG_WEIGHT}"
    return f"{model}|{predictions}x|research={research}{prompt}{extra}"


def prediction_to_json(prediction: object, question: MetaculusQuestion) -> object:
    """The forecast as submitted: binary -> P(yes); multiple choice -> {option: p};
    numeric/date -> {"cdf": [...]} on Metaculus's grid (same conversion as publishing)."""
    if isinstance(prediction, (int, float)):
        return float(prediction)
    if isinstance(prediction, PredictedOptionList):
        return {o.option_name: o.probability for o in prediction.predicted_options}
    if isinstance(prediction, NumericDistribution):
        if prediction.cdf_size is None:
            prediction = NumericDistribution.from_question(
                prediction.declared_percentiles, question  # type: ignore[arg-type]
            )
        return {"cdf": [p.percentile for p in prediction.get_cdf()]}
    if hasattr(prediction, "model_dump"):
        return prediction.model_dump(mode="json")  # type: ignore[attr-defined]
    return str(prediction)


def _safe_prediction_json(prediction: object, question: MetaculusQuestion) -> object:
    try:
        return prediction_to_json(prediction, question)
    except Exception as e:  # one odd prediction must not lose the whole row
        return {"unserializable": f"{type(e).__name__}: {e}"[:300]}


def forecast_log_row(question: MetaculusQuestion, arms: list[dict]) -> dict:
    bounds = {
        k: getattr(question, k)
        for k in (
            "lower_bound",
            "upper_bound",
            "open_lower_bound",
            "open_upper_bound",
            "zero_point",
            "cdf_size",
        )
        if hasattr(question, k)
    }
    row = {
        "schema": 2,
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": os.getenv("GITHUB_RUN_ID"),
        "post_id": question.id_of_post,
        "question_id": question.id_of_question,
        "url": question.page_url,
        "type": type(question).__name__,
        "options": getattr(question, "options", None),
        "bounds": json.loads(json.dumps(bounds, default=str)),
        "arms": arms,
    }
    if isinstance(question, BinaryQuestion):
        variant_keys = {"main": "variants", "shadow": "variants_shadow"}
        for arm in arms:
            try:
                key = variant_keys[arm["role"]]
                if not arm["ok"] or not arm["individual"]:
                    continue
                individual = arm["individual"]
                variants = {}
                if all(math.isfinite(p) for p in individual):
                    clipped = [min(0.99, max(0.01, p)) for p in individual]
                    mean_logit = math.fsum(math.log(p / (1 - p)) for p in clipped) / len(clipped)
                    variants = {
                        "logit_mean": 1 / (1 + math.exp(-mean_logit)),
                        "extremized_sqrt3": 1 / (1 + math.exp(-math.sqrt(3) * mean_logit)),
                    }
                final = arm.get("final")
                if type(final) in (int, float) and math.isfinite(final):
                    variants["clamp_03_97"] = min(0.97, max(0.03, final))
                    if not BINARY_LOGIT_SHIFT:  # what the published forecast would be with the shift on
                        variants["logit_shift_m040"] = upgrades.logit_shift(final, upgrades.BINARY_SHIFT_VARIANT)
                variants = {name: value for name, value in variants.items() if math.isfinite(value)}
                if variants:
                    row[key] = variants
            except Exception as e:  # A variant failure must not prevent writing the row.
                logger.warning("Could not compute binary variants for %s: %s", question.page_url, e)
    return row


class FallTemplateBot2026(ForecastBot):
    """
    This is the template bot for the Fall 2026 FutureEval Bot Tournament.
    This is a copy of what is used by Metaculus to run the Metac Bots in our benchmark, provided as a template for new bot makers.
    This template is given as-is, and is use-at-your-own-risk.
    We have covered most test cases in forecasting-tools it may be worth double checking key components locally.
    So far our track record has been 1 mentionable bug per season (affecting forecasts for 1-2% of total questions)

    This bot is identical to SummerTemplateBot2026.

    The main entry point of this bot is `bot.forecast_on_tournament(tournament_id)` in the parent class.
    See the script at the bottom of the file for more details on how to run the bot.
    Ignoring the finer details, the general flow is:
    - Load questions from Metaculus
    - For each question
        - Execute run_research a number of times equal to research_reports_per_question
        - Execute respective run_forecast function `predictions_per_research_report * research_reports_per_question` times
        - Aggregate the predictions
        - Submit prediction (if publish_reports_to_metaculus is True)
    - Return a list of ForecastReport objects

    Alternatively, you can use the MetaculusClient to make a custom filter of questions to forecast on
    and forecast them with `bot.forecast_questions(questions)`

    Only the research and forecast functions need to be implemented in ForecastBot subclasses,
    though you may want to override other ForecastBot functions.
    In this example, you can change the prompts to be whatever you want since,
    structure_output uses an LLM to intelligently reformat the output into the needed structure.

    By default (i.e. 'tournament' mode), when you run this script, it will forecast on any open questions in the
    primary bot tournament and MiniBench. If you want to forecast on only one or the other, you can remove one
    of them from the 'tournament' mode code at the bottom of the file.

    You can experiment with what models work best with your bot by using the `llms` parameter when initializing the bot.
    You can initialize the bot with any number of models. For example,
    ```python
    my_bot = MyBot(
        ...
        llms={  # choose your model names or GeneralLlm llms here, otherwise defaults will be chosen for you
            "default": GeneralLlm(
                model="openrouter/openai/gpt-4o", # "anthropic/claude-sonnet-4-20250514", etc (see docs for litellm)
                temperature=0.3,
                timeout=40,
                allowed_tries=2,
            ),
            "summarizer": "openai/gpt-4o-mini",
            "researcher": "asknews/news-summaries",
            "parser": "openai/gpt-4o-mini",
        },
    )
    ```

    Then you can access the model in custom functions like this:
    ```python
    research_strategy = self.get_llm("researcher", "model_name")
    if research_strategy == "asknews/news-summaries":
        ...
    # OR
    summarizer = await self.get_llm("summarizer", "llm").invoke(prompt)
    # OR
    reasoning = await self.get_llm("default", "llm").invoke(prompt)
    ```

    If you end up having trouble with rate limits and want to try a more sophisticated rate limiter try:
    ```python
    from forecasting_tools import RefreshingBucketRateLimiter
    rate_limiter = RefreshingBucketRateLimiter(
        capacity=2,
        refresh_rate=1,
    ) # Allows 1 request per second on average with a burst of 2 requests initially. Set this as a class variable
    await self.rate_limiter.wait_till_able_to_acquire_resources(1) # 1 because it's consuming 1 request (use more if you are adding a token limit)
    ```
    Additionally OpenRouter has large rate limits immediately on account creation
    """

    _max_concurrent_questions = (
        1  # Set this to whatever works for your search-provider/ai-model rate limits
    )
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)
    _structure_output_validation_samples = 2

    # Shadow forecasting (set in __main__). A bot with a shadow_bot forecasts each
    # question with both, concurrently, and appends one row per question to the log.
    shadow_bot: "FallTemplateBot2026 | None" = None
    research_source: "FallTemplateBot2026 | None" = None
    is_shadow: bool = False  # set on the unpublished comparison arm
    prompt_version: Literal["v1", "v2", "v3"] = "v1"
    arm_config: str = ""
    # Main-arm upgrades (off for the shadow arm, so the pair measures the bundle).
    forecast_rotation: "upgrades.ModelRotation | None" = None
    narrow_numeric: bool = False
    market_data: bool = False
    prediction_markets: bool = False
    criteria_search: bool = False
    source_pages: bool = False
    similar_questions: bool = False

    def _news_caution(self) -> str:
        """v3, binary and MC: in the scored log the arm with AskNews news lost to the
        no-news arm on 12 of 15 paired questions, mostly by following dramatic
        headlines (e.g. a grand-jury question). Weak signal, free to try."""
        if self.prompt_version != "v3":
            return ""
        return clean_indents(
            """
            News caution:
            - News coverage over-represents dramatic developments and speculation. Count only events that have actually happened, not predictions or rumours in articles.
            - Ask what concrete steps must still occur before the resolution date for the outcome to change, and how often such steps finish in that much time.
            """
        )

    def _timing_assumption(self) -> str:
        """v3: guard against the costly misreadings seen in our log and other bots'
        (an event treated as already settled, or 'before <date>' read backwards)."""
        if self.prompt_version != "v3":
            return ""
        return clean_indents(
            """
            Interpretation rules:
            - Assume the outcome has NOT yet been determined as of today unless the research shows the resolution source has already published it.
            - "Before <date>" or "by <date>" means the window from today until that date; it does not include events that happened earlier unless the criteria say so.
            - Give each option the probability that the resolution criteria, read literally, select it. Do not leave the most likely option below 0.5 when the research makes it clearly likely.
            """
        )

    def _numeric_answer_format(self) -> str:
        lines = [
            "Percentile 10: XX (lowest number value)",
            "Percentile 20: XX",
            "Percentile 40: XX",
            "Percentile 60: XX",
            "Percentile 80: XX",
            "Percentile 90: XX (highest number value)",
        ]
        if self.prompt_version == "v3":
            lines = (
                ["Percentile 2.5: XX (lowest number value)", lines[0].replace(" (lowest number value)", "")]
                + lines[1:-1]
                + [lines[-1].replace(" (highest number value)", ""), "Percentile 97.5: XX (highest number value)"]
            )
        return "\n".join(lines)

    def _forecast_llm(self, question: MetaculusQuestion) -> GeneralLlm:
        if self.forecast_rotation is None:
            return self.get_llm("default", "llm")
        # Key by post: conditional sub-questions share one post and one strong forecast.
        key = question.id_of_post or question.id_of_question
        return self.forecast_rotation.next(key)

    async def _invoke_forecast(self, question: MetaculusQuestion, prompt: str) -> str:
        llm = self._forecast_llm(question)
        reasoning = await llm.invoke(prompt)
        if self.forecast_rotation is not None and llm is self.forecast_rotation.models[0]:
            self._strong_reasonings.add(reasoning)
        return reasoning

    @cached_property
    def _strong_reasonings(self) -> set[str]:
        return set()

    @cached_property
    def _strong_values(self) -> dict[int, list]:
        return {}

    async def _make_prediction(self, question, research):
        # The library aggregates bare prediction values, so remember which values
        # came from the strong model while the reasoning is still attached.
        pred = await super()._make_prediction(question, research)
        if getattr(pred, "reasoning", None) in self._strong_reasonings:
            self._strong_values.setdefault(question.id_of_question, []).append(
                pred.prediction_value
            )
        return pred

    def _weighted(self, predictions: list, question: MetaculusQuestion) -> list:
        """Repeat each strong-model forecast so it counts STRONG_WEIGHT times."""
        strong = self._strong_values.pop(question.id_of_question, [])
        if STRONG_WEIGHT == 1 or self.forecast_rotation is None:
            return list(predictions)
        out = list(predictions)
        for v in strong:
            # Identity first; equality is safe too, since an equal value is the same forecast.
            match = next((p for p in predictions if p is v), None)
            if match is None:
                match = next((p for p in predictions if p == v), None)
            if match is not None:
                out += [match] * (STRONG_WEIGHT - 1)
        return out

    @cached_property
    def _shared_research(self) -> dict[int, asyncio.Future[str]]:
        return {}

    @cached_property
    def _active_shadow_runs(self) -> dict[int, asyncio.Event]:
        return {}

    async def _aggregate_predictions(self, predictions, question):
        # Keep the individual predictions so the log can store them too.
        if not hasattr(self, "_individual_predictions"):
            self._individual_predictions = {}
        self._individual_predictions[question.id_of_question] = list(predictions)
        result = await super()._aggregate_predictions(self._weighted(predictions, question), question)
        # Main arm only (the shadow keeps the old bot for comparison). Conditional posts
        # are aggregated as one ConditionalQuestion by the SDK, so their binary legs are
        # not shifted.
        if (isinstance(question, BinaryQuestion) and BINARY_LOGIT_SHIFT and not self.is_shadow
                and isinstance(result, (int, float))):
            result = upgrades.logit_shift(float(result), BINARY_LOGIT_SHIFT)
        return result

    def _arm_record(self, question: MetaculusQuestion, result, role: str) -> dict:
        ok = not isinstance(result, BaseException)
        individual = getattr(self, "_individual_predictions", {}).pop(
            question.id_of_question, []
        )
        return {
            "role": role,
            "config": self.arm_config,
            "published": ok and self.publish_reports_to_metaculus,
            "ok": ok,
            "error": None if ok else f"{type(result).__name__}: {result}"[:300],
            "final": _safe_prediction_json(result.prediction, question) if ok else None,
            "individual": [_safe_prediction_json(p, question) for p in individual],
            "cost_usd": result.price_estimate if ok else None,
        }

    async def _run_individual_question(self, question: MetaculusQuestion):
        if self.shadow_bot is None:
            return await super()._run_individual_question(question)
        question_id = question.id_of_question
        # The SDK notepad and our log state also need one active pair per question.
        while (previous := self._active_shadow_runs.get(question_id)) is not None:
            await previous.wait()
        finished = asyncio.Event()
        self._active_shadow_runs[question_id] = finished
        try:
            return await self._run_question_pair(question)
        finally:
            self._active_shadow_runs.pop(question_id, None)
            finished.set()

    async def _run_question_pair(self, question: MetaculusQuestion):
        question_id = question.id_of_question
        shared_research = (
            asyncio.get_running_loop().create_future()
            if self.shadow_bot.research_source is self
            else None
        )
        if shared_research is not None:
            self._shared_research[question_id] = shared_research
        run_main_question = super()._run_individual_question

        async def run_main():
            try:
                return await run_main_question(question)
            finally:
                if shared_research is not None and not shared_research.done():
                    shared_research.set_exception(RuntimeError("main research unavailable"))

        try:
            main_result, shadow_result = await asyncio.gather(
                run_main(),
                self.shadow_bot._run_individual_question(question),
                return_exceptions=True,
            )
        finally:
            if shared_research is not None:
                if shared_research.done() and not shared_research.cancelled():
                    shared_research.exception()
                self._shared_research.pop(question_id, None)
        try:
            row = forecast_log_row(
                question,
                [
                    self._arm_record(question, main_result, "main"),
                    self.shadow_bot._arm_record(question, shadow_result, "shadow"),
                ],
            )
            with open(FORECAST_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception as e:  # logging must never block a submitted forecast
            logger.error(f"Could not write forecast log for {question.page_url}: {e}")
        if isinstance(main_result, BaseException):
            raise main_result
        return main_result

    ##################################### RESEARCH #####################################

    async def run_research(self, question: MetaculusQuestion) -> str:
        question_id = question.id_of_question
        if self.research_source is not None:
            # The main and shadow share a semaphore. Wait outside it.
            shared_research = self.research_source._shared_research.get(question_id)
            if shared_research is None:
                raise RuntimeError("main research unavailable")
            return await asyncio.shield(shared_research)

        shared_research = self._shared_research.get(question_id)
        try:
            research = await self._fetch_research(question)
        except Exception as e:
            if shared_research is not None and not shared_research.done():
                # Leave the main exception's traceback with the main arm.
                shared_research.set_exception(RuntimeError(f"{type(e).__name__}: {e}"))
            raise
        if shared_research is not None and not shared_research.done():
            # The shadow gets the research without market data (old baseline).
            shared_research.set_result(research)
        if self.market_data:
            block = await upgrades.market_data_block(
                f"{question.question_text}\n{question.background_info or ''}"
            )
            if block:
                research = f"{research}\n\n{block}" if research else block
        if self.prediction_markets:
            block = await upgrades.prediction_market_block(question.question_text)
            if block:
                research = f"{research}\n\n{block}" if research else block
        if self.similar_questions:
            block = await upgrades.similar_questions_block(
                question.question_text, question.id_of_post, os.getenv("METACULUS_TOKEN")
            )
            if block:
                research = f"{research}\n\n{block}" if research else block
        if self.source_pages:
            block = await upgrades.source_pages_block(
                *(getattr(question, k, None) for k in ("resolution_criteria", "fine_print", "background_info"))
            )
            if block:
                research = f"{research}\n\n{block}" if research else block
        return research

    async def _fetch_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            research = ""
            researcher = self.get_llm("researcher")

            prompt = self._get_research_prompt(question, researcher)
            if self.criteria_search and researcher == "asknews/news-summaries":
                prompt = upgrades.criteria_query(
                    question.question_text, question.resolution_criteria, question.fine_print
                )

            if isinstance(researcher, GeneralLlm):
                research = await researcher.invoke(prompt)
            elif (
                researcher == "asknews/news-summaries"
                or researcher == "asknews/deep-research/low-depth"
                or researcher == "asknews/deep-research/medium-depth"
                or researcher == "asknews/deep-research/high-depth"
            ):
                # 보너스 지갑이 바닥나는 등 AskNews가 거절해도 예측은 뉴스 없이 계속한다.
                # ponytail: 이 경우 주 팔도 사실상 뉴스 없음이라 그 질문의 짝비교는 무의미 — 로그로 가려낸다.
                try:
                    research = await AskNewsSearcher().call_preconfigured_version(
                        researcher, prompt
                    )
                except Exception as e:
                    logger.warning(f"ASKNEWS_FAILED {question.page_url}: {e!r} — 뉴스 없이 진행")
                    research = ""
            elif researcher.startswith("smart-searcher"):
                model_name = researcher.removeprefix("smart-searcher/")
                searcher = SmartSearcher(
                    model=model_name,
                    temperature=0,
                    num_searches_to_run=2,
                    num_sites_per_search=10,
                    use_advanced_filters=False,
                )
                research = await searcher.invoke(prompt)
            elif not researcher or researcher == "None" or researcher == "no_research":
                research = ""
            else:
                research = await self.get_llm("researcher", "llm").invoke(prompt)
            logger.info(f"Found Research for URL {question.page_url}:\n{research}")
            return research

    @staticmethod
    def _get_research_prompt(
        question: MetaculusQuestion, researcher: str | GeneralLlm
    ) -> str:
        if GeneralLlm.to_model_name(researcher) == "asknews/news-summaries":
            return question.question_text

        prompt = clean_indents(
            f"""
            You are an assistant to a superforecaster.
            The superforecaster will give you a question they intend to forecast on.
            To be a great assistant, you generate a concise but detailed rundown of the most relevant news, including if the question would resolve Yes or No based on current information.
            You do not produce forecasts yourself.

            Question:
            {question.question_text}

            This question's outcome will be determined by the specific criteria below:
            {question.resolution_criteria}

            {question.fine_print}
            """
        )
        return prompt

    ##################################### BINARY QUESTIONS #####################################

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        rationale = (
            "You write your rationale remembering that good forecasters put extra weight "
            "on the status quo outcome since the world changes slowly most of the time."
        )
        if self.prompt_version == "v2":
            # Replace the v1 status-quo weighting sentence with the criteria and No deadline.
            rationale = (
                "You write your rationale by applying the question's resolution criteria exactly as written. "
                "If the criteria are not met by the resolution date, the question resolves No — take that into account."
            )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Question background:
            {question.background_info}


            This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:
            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A brief description of a scenario that results in a No outcome.
            (d) A brief description of a scenario that results in a Yes outcome.

            {rationale}
            {self._news_caution()}
            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write is your final answer as: "Probability: ZZ%", 0-100
            """
        )

        return await self._binary_prompt_to_forecast(question, prompt)

    async def _binary_prompt_to_forecast(
        self,
        question: BinaryQuestion,
        prompt: str,
    ) -> ReasonedPrediction[float]:
        reasoning = await self._invoke_forecast(question, prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a probability forecast for a binary question.
            {self._create_resolved_question_parsing_message()}
            """
        )
        binary_prediction: BinaryPrediction = await structure_output(
            reasoning,
            BinaryPrediction,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )
        decimal_pred = max(0.01, min(0.99, binary_prediction.prediction_in_decimal))

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {decimal_pred}."
        )
        return ReasonedPrediction(prediction_value=decimal_pred, reasoning=reasoning)

    ##################################### MULTIPLE CHOICE QUESTIONS #####################################

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        rationale = (
            "You write your rationale remembering that (1) good forecasters put extra weight on "
            "the status quo outcome since the world changes slowly most of the time, and (2) good "
            "forecasters leave some moderate probability on most options to account for unexpected outcomes."
        )
        if self.prompt_version in ("v2", "v3"):
            # v2 and v3: replace the v1 "moderate probability on most options" sentence with criteria-based selection.
            rationale = (
                "You write your rationale by applying the question's resolution criteria exactly as written. "
                "The option that resolves is the one the criteria select at resolution time."
            )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            The options are: {question.options}


            Background:
            {question.background_info}

            This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:
            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A description of a scenario that results in an unexpected outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            {rationale}
            {self._news_caution()}
            {self._timing_assumption()}

            The last thing you write is your final probabilities for the N options in this order {question.options} as:
            Option_A: Probability_A
            Option_B: Probability_B
            ...
            Option_N: Probability_N
            """
        )
        return await self._multiple_choice_prompt_to_forecast(question, prompt)

    async def _multiple_choice_prompt_to_forecast(
        self,
        question: MultipleChoiceQuestion,
        prompt: str,
    ) -> ReasonedPrediction[PredictedOptionList]:
        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}

            The text you are parsing may prepend these options with some variation of "Option" which you should remove if not part of the option names I just gave you.
            Additionally, you may sometimes need to parse a 0% probability. Please do not skip options with 0% but rather make it an entry in your final list with 0% probability.
            {self._create_resolved_question_parsing_message()}
            """
        )
        reasoning = await self._invoke_forecast(question, prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        predicted_option_list: PredictedOptionList = await structure_output(
            text_to_structure=reasoning,
            output_type=PredictedOptionList,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {predicted_option_list}."
        )
        return ReasonedPrediction(
            prediction_value=predicted_option_list, reasoning=reasoning
        )

    ##################################### NUMERIC QUESTIONS #####################################

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        # v2 adds one resolution-criteria sentence after the unchanged v1 90/10 guidance.
        criteria_instruction = (
            "\nApply the question's resolution criteria exactly as written."
            if self.prompt_version == "v2"
            else ""
        )
        # v3 (main arm, 2026-12-13): calibrated rather than maximally wide intervals,
        # anchored on the current value. Too-wide forecasts lost most of our points.
        width_instruction = (
            "You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns."
            if self.prompt_version != "v3"
            else clean_indents(
                """
                Calibration rules:
                - First list the past values of this exact quantity that appear in the research, market data or resolution source pages above, each with its date (the latest value, the previous release, the same period last year). Say plainly if you found none.
                - From that list, estimate how much the quantity typically changes over a horizon like the time left, and center your median on the latest value plus that typical change. Only move away from it for a specific, stated reason.
                - Anchor on the current value (the latest data point, or market data above if given) and the time left; most quantities move little over days or weeks.
                - Write your median first, then choose percentiles 10 and 90 so the true value falls outside them only about 1 time in 5.
                - Too-wide distributions are scored as badly as too-narrow ones. Do not spread probability evenly over the whole allowed range.
                - Also give percentiles 2.5 and 97.5 for genuine tail risks, beyond your 10 and 90.
                Apply the question's resolution criteria exactly as written.
                """
            )
        )
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:
            {question.resolution_criteria}

            {question.fine_print}

            Units for answer: {question.unit_of_measure if question.unit_of_measure else "Not stated (please infer this)"}

            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - Please notice the units requested and give your answer in these units (e.g. whether you represent a number as 1,000,000 or 1 million).
            - Never use scientific notation.
            - Always start with a smaller number (more negative if negative) and then increase from there. The value for percentile 10 should always be less than the value for percentile 20, and so on.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            {width_instruction}{criteria_instruction}

            {self._timing_assumption()}
            The last thing you write is your final answer as:
            "
            {self._numeric_answer_format()}
            "
            """
        )
        return await self._numeric_prompt_to_forecast(question, prompt)

    async def _numeric_prompt_to_forecast(
        self,
        question: NumericQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self._invoke_forecast(question, prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a numeric question.
            - This text is trying to answer the numeric question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - When parsing the text, please make sure to give the values (the ones assigned to percentiles) in terms of the correct units.
            - The units for the forecast are: {question.unit_of_measure}
            - Your work will be shown publicly with these units stated verbatim after the numbers your parse.
            - As an example, someone else guessed that the answer will be between {question.lower_bound} {question.unit_of_measure} and {question.upper_bound} {question.unit_of_measure}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - If the answer doesn't give the answer in the correct units, you should parse it in the right units. For instance if the answer gives numbers as $500,000,000 and units are "B $" then you should parse the answer as 0.5 (since $500,000,000 is $0.5 billion).
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            - Turn any values that are in scientific notation into regular numbers.
            """
        )
        percentile_list: list[Percentile] = await structure_output(
            reasoning,
            list[Percentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )
        if self.narrow_numeric:
            percentile_list, note = narrow_percentile_list(percentile_list, question)
            if note:
                reasoning = f"{reasoning}\n\n{note}"
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    ##################################### DATE QUESTIONS #####################################

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        # v2 adds one resolution-criteria sentence after the unchanged v1 90/10 guidance.
        criteria_instruction = (
            "\nApply the question's resolution criteria exactly as written."
            if self.prompt_version == "v2"
            else ""
        )
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:
            {question.resolution_criteria}

            {question.fine_print}

            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - This is a date question, and as such, the answer must be expressed in terms of dates.
            - The dates must be written in the format of YYYY-MM-DD. If hours matter, please append the date with the hour in UTC and military time: YYYY-MM-DDTHH:MM:SSZ. No other formatting is allowed.
            - Always start with a lower date chronologically and then increase from there.
            - Do NOT forget this. The dates must be written in chronological order starting at the earliest time at percentile 10 and increasing from there.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns.{criteria_instruction}

            The last thing you write is your final answer as:
            "
            Percentile 10: YYYY-MM-DD (oldest date)
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD (newest date)
            "
            """
        )
        forecast = await self._date_prompt_to_forecast(question, prompt)
        return forecast

    async def _date_prompt_to_forecast(
        self,
        question: DateQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self._invoke_forecast(question, prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a date question.
            - This text is trying to answer the question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - As an example, someone else guessed that the answer will be between {question.lower_bound} and {question.upper_bound}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - The output is given as dates/times please format it into a valid datetime parsable string. Assume midnight UTC if no hour is given.
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            """
        )
        date_percentile_list: list[DatePercentile] = await structure_output(
            reasoning,
            list[DatePercentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )

        percentile_list = [
            Percentile(
                percentile=percentile.percentile,
                value=percentile.value.timestamp(),
            )
            for percentile in date_percentile_list
        ]
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    def _create_resolved_question_parsing_message(self) -> str:
        return "- If the text concludes that the question has already resolved *in the past* (i.e. it treats the question as decided rather than something to forecast), please DO NOT return a parsed output, even if a final forecast is also given. Instead indicate that the answer is not explicitly given in the text.\n"

    def _create_single_distribution_parsing_message(
        self, question: NumericQuestion | DateQuestion
    ) -> str:
        message = (
            "- The text may contain multiple percentile distributions (e.g. forecasts for several related questions/entities, or intermediate drafts before a final answer). You must return exactly ONE distribution: the single final distribution that answers the question stated above.\n"
            "- Never merge or concatenate percentile lists that refer to different entities, options, or scenarios. Each percentile should appear at most once in your output.\n"
            "- If there are multiple final distributions and you cannot tell which one answers the question stated above, do not guess or combine them. Instead indicate that the answer is not explicitly given in the text."
        )
        if question.group_question_option is not None:
            message += (
                f'\n- This question is specifically about "{question.group_question_option}" (one subquestion within a group of related questions). '
                f'If the text gives distributions for multiple subjects, return only the distribution for "{question.group_question_option}".'
            )
        return message

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        if isinstance(question, NumericQuestion):
            if question.nominal_upper_bound is not None:
                upper_bound_number = question.nominal_upper_bound
            else:
                upper_bound_number = question.upper_bound
            if question.nominal_lower_bound is not None:
                lower_bound_number = question.nominal_lower_bound
            else:
                lower_bound_number = question.lower_bound
            unit_of_measure = question.unit_of_measure
        elif isinstance(question, DateQuestion):
            upper_bound_number = question.upper_bound.date().isoformat()
            lower_bound_number = question.lower_bound.date().isoformat()
            unit_of_measure = ""
        else:
            raise ValueError()

        if question.open_upper_bound:
            upper_bound_message = f"The question creator thinks the number is likely not higher than {upper_bound_number} {unit_of_measure}."
        else:
            upper_bound_message = f"The outcome can not be higher than {upper_bound_number} {unit_of_measure}."

        if question.open_lower_bound:
            lower_bound_message = f"The question creator thinks the number is likely not lower than {lower_bound_number} {unit_of_measure}."
        else:
            lower_bound_message = f"The outcome can not be lower than {lower_bound_number} {unit_of_measure}."
        return upper_bound_message, lower_bound_message

    ##################################### CONDITIONAL QUESTIONS #####################################

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
        """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(
            reasoning=full_reasoning, prediction_value=full_prediction
        )

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            # TODO: add option to not affirm current parent/child forecasts, create new forecast
            previous_forecast = previous_forecasts[-1]
            current_utc_time = datetime.now(timezone.utc)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > current_utc_time
            ):
                pretty_value = DataOrganizer.get_readable_prediction(previous_forecast)  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self,
        research: str,
        reasoning: ReasonedPrediction[PredictionTypes],
        question_type: str,
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast, but previous forecasting information that is relevant to your current forecast.
            The reasoning for the {question_type} Question was as such:
            ```
            {reasoning.reasoning}
            ```
            This is absolutely essential: do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )

    def _get_conditional_disclaimer_if_necessary(
        self, question: MetaculusQuestion
    ) -> str:
        if question.conditional_type not in ["yes", "no"]:
            return ""
        return clean_indents(
            """
            As you are given a conditional question with a parent and child, you are to only forecast the **CHILD** question, given the parent question's resolution.
            You never re-forecast the parent question under any circumstances, but you use probabilistic reasoning, strongly considering the parent question's resolution, to forecast the child question.
            """
        )


def narrow_percentile_list(
    percentile_list: list[Percentile], question: NumericQuestion
) -> tuple[list[Percentile], str]:
    """Apply upgrades.narrow_percentiles; returns (list, note for the reasoning)."""
    points = [(p.percentile, p.value) for p in percentile_list]
    narrowed, factor = upgrades.narrow_percentiles(
        points,
        question.lower_bound,
        question.upper_bound,
        zero_point=getattr(question, "zero_point", None),
        open_lower_bound=bool(getattr(question, "open_lower_bound", False)),
        open_upper_bound=bool(getattr(question, "open_upper_bound", False)),
        max_span_ratio=MAX_SPAN_RATIO,
    )
    if factor is None:
        return percentile_list, ""
    note = (
        f"[Post-processing] The 10-90 interval covered more than {MAX_SPAN_RATIO:.0%} of the "
        f"question range, so it was narrowed toward the median by a factor of {factor:.2f}."
    )
    return [Percentile(percentile=p, value=v) for p, v in narrowed], note


def forecast_each_tournament(bot: FallTemplateBot2026, tournament_ids: list) -> list:
    """Forecast each tournament on its own, so a failure loading one (e.g. the Fall
    question list) does not skip the next (MiniBench). A failed tournament adds its
    exception to the list, like return_exceptions=True does per question."""
    reports: list = []
    for tournament_id in tournament_ids:
        try:
            reports += asyncio.run(
                bot.forecast_on_tournament(tournament_id, return_exceptions=True)
            )
        except Exception as e:
            logger.error(f"TOURNAMENT_FAILED {tournament_id}: {e!r}")
            reports.append(e)
    return reports


def make_bot(
    research: str,
    publish: bool,
    *,
    research_source: FallTemplateBot2026 | None = None,
    upgraded: bool = False,
) -> FallTemplateBot2026:
    llms = budget_llms(research)
    bot = FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=PREDICTIONS_PER_QUESTION,
        use_research_summary_to_forecast=False,
        enable_summarize_research=research_source is None,
        publish_reports_to_metaculus=publish,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        llms=llms,
    )
    bot.research_source = research_source
    if research_source is not None:
        bot.prompt_version = "v2"
    if upgraded:
        if research_source is not None:
            raise ValueError("upgrades are for the main arm (own research) only")
        bot.prompt_version = "v3"
        bot.narrow_numeric = True
        bot.market_data = True
        bot.prediction_markets = True
        bot.criteria_search = True
        bot.source_pages = True
        bot.similar_questions = True
        if STRONG_PREDICTIONS:
            cheap = llms["default"]
            rest = [cheap] * (PREDICTIONS_PER_QUESTION - STRONG_PREDICTIONS)
            if rest and free_model_enabled():
                rest[0] = free_llm(fallback=cheap)
            bot.forecast_rotation = upgrades.ModelRotation(
                [strong_llm()] * STRONG_PREDICTIONS + rest
            )
    bot.arm_config = arm_config_name(
        llms,
        PREDICTIONS_PER_QUESTION,
        shared_research=research_source is not None,
        prompt_version=bot.prompt_version,
        rotation=bot.forecast_rotation,
        narrow=bot.narrow_numeric,
        market=bot.market_data,
    )
    return bot


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run the template forecasting bot")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["tournament", "minibench", "metaculus_cup", "test_questions"],
        default="tournament",
        help="What to forecast on (default: tournament)",
    )
    args = parser.parse_args()
    run_mode: Literal["tournament", "minibench", "metaculus_cup", "test_questions"] = (
        args.mode
    )

    check_environment(strict=True)
    publish_to_metaculus = True
    print_startup_banner(run_mode, will_publish=publish_to_metaculus)

    template_bot = make_bot(
        "auto", publish_to_metaculus, upgraded=MAIN_UPGRADES == "on"
    )
    # Shadow arm only on scored questions (not test/cup runs). Never published.
    if run_mode in ("minibench", "tournament") and SHADOW_RESEARCH != "off":
        if SHADOW_RESEARCH == "prompt_v2":
            template_bot.shadow_bot = make_bot(
                "auto", publish=False, research_source=template_bot
            )
        else:
            template_bot.shadow_bot = make_bot(
                "auto" if SHADOW_RESEARCH == "same" else SHADOW_RESEARCH, publish=False
            )
        template_bot.shadow_bot.is_shadow = True
        print(f"Shadow arm: {template_bot.shadow_bot.arm_config} (main: {template_bot.arm_config})")

    # Per-mode tournament URL shown in the summary banner footer. These
    # piggyback on the forecasting_tools SDK constants and need updating
    # whenever those rotate seasons.
    TOURNAMENT_URLS = {
        "tournament": "https://www.metaculus.com/tournament/fall-futureeval-2026/",
        "metaculus_cup": "https://www.metaculus.com/tournament/metaculus-cup-fall-2026/",
        "test_questions": "https://www.metaculus.com/tournament/bot-testing-area/",
    }

    # Dispatch on mode. Each branch produces a list of ForecastReport (or
    # exceptions, since return_exceptions=True) which then flows into the
    # summary printers below.
    client = MetaculusClient()
    # Per-run spending cap. Entered for the whole process (no exit needed); once
    # spent, further LLM calls raise HardLimitExceededError and those questions
    # are reported as failed, not posted.
    run_cost = MonetaryCostManager(MAX_COST_PER_RUN_USD).__enter__()
    if run_mode == "minibench":
        # Budget mode: MiniBench only (see README "Budget mode").
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_MINIBENCH_ID, return_exceptions=True
            )
        )
    elif run_mode == "tournament":
        forecast_reports = forecast_each_tournament(
            template_bot, [client.CURRENT_AI_COMPETITION_ID, client.CURRENT_MINIBENCH_ID]
        )
    elif run_mode == "metaculus_cup":
        # The Metaculus Cup may be uninitialized near the start of a season
        # (Jan/May/Sep). MetaculusClient.ACX_2025_TOURNAMENT = 32564 and
        # MetaculusClient.AI_2027_TOURNAMENT_ID = "ai-2027" are also valid
        # targets here.
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_METACULUS_CUP_ID, return_exceptions=True
            )
        )
    elif run_mode == "test_questions":
        # The bot-testing-area tournament contains all question types and is
        # the recommended target for smoke-testing your bot.
        # https://www.metaculus.com/tournament/bot-testing-area/
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                "bot-testing-area", return_exceptions=True
            )
        )

    template_bot.log_report_summary(forecast_reports)
    print(f"Run LLM cost: ${run_cost.current_usage:.4f} (cap ${MAX_COST_PER_RUN_USD})")
    print_run_summary_banner(
        forecast_reports,
        will_publish=publish_to_metaculus,
        tournament_url=TOURNAMENT_URLS.get(run_mode),
    )
