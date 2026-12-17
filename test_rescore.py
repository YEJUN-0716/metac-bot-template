"""Offline checks for rescore.py and the binary log-odds shift. No keys, no network.
Run: python test_rescore.py"""
import asyncio
import math
import os
import sys

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

from test_budget import _block_external_network  # noqa: E402

if __name__ == "__main__":
    sys.addaudithook(_block_external_network)

import main  # noqa: E402
import rescore  # noqa: E402
import upgrades  # noqa: E402


def _binary(res="no", p_yes=0.7, peer=-20.0, cov=1.0):
    q = {"type": "binary", "resolution": res, "options": None, "scaling": {}}
    return {"pid": 1, "q": q, "values": [1 - p_yes, p_yes], "peer": peer, "coverage": cov,
            "baseline": rescore.baseline_spot(q, [1 - p_yes, p_yes]) * cov, "resolved_at": ""}


def _numeric(resolution="50", open_lower=False, open_upper=False):
    scaling = {"range_min": 0, "range_max": 100, "zero_point": None,
               "open_lower_bound": open_lower, "open_upper_bound": open_upper}
    n = 201
    cdf = [i / (n - 1) for i in range(n)]  # uniform over the range
    return {"type": "numeric", "resolution": resolution, "scaling": scaling}, cdf


def test_logit_shift() -> None:
    assert math.isclose(upgrades.logit_shift(0.5, 0.0), 0.5)
    assert upgrades.logit_shift(0.5, -0.4) < 0.5 < upgrades.logit_shift(0.5, 0.4)
    assert math.isclose(upgrades.logit_shift(upgrades.logit_shift(0.3, -0.4), 0.4), 0.3)
    assert upgrades.logit_shift(0.999, 3) == 0.99 and upgrades.logit_shift(0.001, -3) == 0.01


def test_binary_baseline_and_delta() -> None:
    row = _binary(res="no", p_yes=0.7)
    assert math.isclose(rescore.baseline_spot(row["q"], row["values"]),
                        100 * math.log(0.3 * 2) / math.log(2))
    new = rescore.binary_shift(-0.4)(row["values"], row["q"])
    d = rescore.delta_peer(row, new)
    assert math.isclose(d, 100 * (math.log(new[0]) - math.log(0.3)))
    assert d > 0  # moving toward "no" helps a question that resolved "no"
    assert rescore.delta_peer(dict(row, coverage=0.5), new) == d / 2  # time-averaged


def test_multiple_choice_flatten() -> None:
    q = {"type": "multiple_choice", "resolution": "b", "options": ["a", "b", "c", "d"]}
    vals = [0.7, 0.1, 0.1, 0.1]
    flat = rescore.mc_flatten(0.2)(vals, q)
    assert math.isclose(sum(flat), 1.0) and math.isclose(flat[1], 0.8 * 0.1 + 0.05)
    assert math.isclose(rescore.baseline_spot(q, [0.25] * 4), 0.0, abs_tol=1e-9)


def test_continuous_buckets_and_baseline() -> None:
    q, cdf = _numeric("50.2")
    assert rescore.resolution_bucket(q, len(cdf)) == 101  # bins 1..200 in range
    # A uniform forecast on a closed range scores exactly the baseline: 0.
    assert math.isclose(rescore.baseline_spot(q, cdf), 0.0, abs_tol=1e-9)
    assert rescore.resolution_bucket(dict(q, resolution="above_upper_bound"), len(cdf)) == len(cdf)
    assert rescore.resolution_bucket(dict(q, resolution="-3"), len(cdf)) == 0
    row = {"q": q, "values": cdf, "coverage": 1.0}
    wider = rescore.continuous_scale(1.0, 0.1)(cdf, q)
    assert abs(rescore.delta_peer(row, wider)) < 1e-6  # mixing uniform into uniform changes nothing
    log_q = dict(q, scaling=dict(q["scaling"], range_min=1, range_max=1000, zero_point=0))
    assert rescore.resolution_bucket(dict(log_q, resolution="32"), len(cdf)) == 101


def test_continuous_scale_keeps_a_valid_cdf() -> None:
    q, _ = _numeric(open_lower=True, open_upper=True)
    n = 201
    cdf = [0.02 + 0.96 / (1 + math.exp(-(i - 100) / 8)) for i in range(n)]
    for fn in (rescore.continuous_scale(0.8, 0.05), rescore.continuous_scale(1.5)):
        out = fn(cdf, q)
        assert len(out) == n and all(b > a for a, b in zip(out, out[1:]))
        assert 0 <= out[0] and out[-1] <= 1


def test_self_check_and_report() -> None:
    rows = [_binary(res="no", p_yes=0.7), _binary(res="yes", p_yes=0.2)]
    assert rescore.self_check(rows) == []
    assert rescore.self_check([dict(rows[0], baseline=99.0)]) == [1]
    out = {r["candidate"]: r for r in rescore.report(rows) if r["type"] == "binary"}
    r = out["shift -0.4"]
    assert r["helped"] == 1 and r["hurt"] == 1
    assert math.isclose(r["delta"], r["delta_early"] + r["delta_late"])


def test_rows_from_posts_skips_unscored() -> None:
    def post(res, peer):
        return {"question": {"type": "binary", "resolution": res, "actual_resolve_time": "t",
                             "my_forecasts": {"history": [{"forecast_values": [0.4, 0.6]}],
                                              "score_data": {"peer_score": peer, "baseline_score": 1,
                                                             "coverage": 1}}}}
    rows = rescore.rows_from_posts({"1": post("yes", 3.0), "2": post("annulled", 1.0),
                                    "3": post("no", None), "4": post(None, 2.0)})
    assert [r["pid"] for r in rows] == [1]


def test_shift_is_off_by_default_and_logged_as_a_variant() -> None:
    assert main.BINARY_LOGIT_SHIFT == 0
    question = main.BinaryQuestion(question_text="Will X happen?")
    arm = {"role": "main", "ok": True, "individual": [0.6] * 3, "final": 0.6}
    row = main.forecast_log_row(question, [arm])
    assert math.isclose(row["variants"]["logit_shift_m040"], upgrades.logit_shift(0.6, -0.4))


def test_shift_applies_to_binary_aggregation_only_when_set() -> None:
    from forecasting_tools import BinaryQuestion

    bot = main.make_bot("none", publish=False)
    q = BinaryQuestion(question_text="x", id_of_post=5, id_of_question=6)
    assert asyncio.run(bot._aggregate_predictions([0.6, 0.6, 0.6], q)) == 0.6
    main.BINARY_LOGIT_SHIFT = -0.4
    try:
        got = asyncio.run(bot._aggregate_predictions([0.6, 0.6, 0.6], q))
        row = main.forecast_log_row(q, [{"role": "main", "ok": True, "individual": [0.6], "final": got}])
    finally:
        main.BINARY_LOGIT_SHIFT = 0.0
    assert math.isclose(got, upgrades.logit_shift(0.6, -0.4))
    assert "logit_shift_m040" not in row["variants"]  # already published shifted


if __name__ == "__main__":
    test_logit_shift()
    test_binary_baseline_and_delta()
    test_multiple_choice_flatten()
    test_continuous_buckets_and_baseline()
    test_continuous_scale_keeps_a_valid_cdf()
    test_self_check_and_report()
    test_rows_from_posts_skips_unscored()
    test_shift_is_off_by_default_and_logged_as_a_variant()
    test_shift_applies_to_binary_aggregation_only_when_set()
    print("ok")
