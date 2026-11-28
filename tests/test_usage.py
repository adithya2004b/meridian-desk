import pytest

from desk.llm import LLMReply
from desk.usage import estimate_cost_usd, format_footer


def make_reply(**overrides) -> LLMReply:
    base = dict(text="hi", input_tokens=55, output_tokens=10,
                reasoning_tokens=0, latency_s=1.86, attempts=1)
    base.update(overrides)
    return LLMReply(**base)


def test_cost_matches_hand_calculation():
    # approx: floats can't represent most decimals exactly (0.1 + 0.2 != 0.3)
    assert estimate_cost_usd(55, 10, 2.40, 12.00) == pytest.approx(0.000252)


@pytest.mark.parametrize("p_in, p_out", [(None, 12.0), (2.4, None), (None, None)])
def test_cost_unknown_when_any_price_missing(p_in, p_out):
    assert estimate_cost_usd(55, 10, p_in, p_out) is None


def test_footer_exact_format():
    assert format_footer(make_reply(), 0.000252) == \
        "[in=55 out=10 tokens | 1.86s | est. cost $0.000252]"


def test_footer_says_na_for_unknown_cost():
    assert "n/a" in format_footer(make_reply(), None)


def test_footer_shows_attempts_only_after_retries():
    assert "attempts" not in format_footer(make_reply(attempts=1), None)
    assert "attempts=3" in format_footer(make_reply(attempts=3), None)


def test_footer_shows_reasoning_tokens_when_present():
    assert "incl. 7 reasoning" in format_footer(make_reply(reasoning_tokens=7), None)