from cab.pricing import (
    CACHE_READ_MULT,
    CACHE_WRITE_MULT,
    cache_hit_rate,
    cost_no_cache,
    cost_with_single_slot_cache,
    lcp_len,
)


def test_lcp_basic():
    assert lcp_len([1, 2, 3], [1, 2, 4]) == 2
    assert lcp_len([1, 2], [3, 4]) == 0
    assert lcp_len([1, 2, 3], [1, 2, 3]) == 3
    assert lcp_len([], [1, 2]) == 0


def test_cost_with_cache_single_prompt():
    cost = cost_with_single_slot_cache([[1] * 10])
    assert abs(cost - CACHE_WRITE_MULT * 10) < 1e-9


def test_cost_with_cache_identical_prompts():
    cost = cost_with_single_slot_cache([[1] * 10, [1] * 10])
    expected = CACHE_WRITE_MULT * 10 + CACHE_READ_MULT * 10
    assert abs(cost - expected) < 1e-9


def test_cache_hit_rate_all_unique():
    assert cache_hit_rate([[1, 2, 3], [4, 5, 6]]) == 0.0


def test_cache_hit_rate_partial():
    # second prompt shares 2 of 3 tokens with first
    rate = cache_hit_rate([[1, 2, 3], [1, 2, 9]])
    assert abs(rate - (2 / 6)) < 1e-9


def test_no_cache_cost_is_sum_of_tokens():
    assert cost_no_cache([[1, 2, 3], [4, 5]]) == 5.0
