from cab.pricing import cost_with_single_slot_cache
from cab.reorder import cache_aware_order


def test_reorder_lowers_cost():
    prompts = [
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        [99, 98, 97, 96, 95],
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 11],
        [99, 98, 97, 96, 94],
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 12],
    ]
    baseline = cost_with_single_slot_cache(prompts)
    order = cache_aware_order(prompts)
    reordered = [prompts[i] for i in order]
    optimized = cost_with_single_slot_cache(reordered)
    assert optimized < baseline


def test_reorder_handles_empty():
    assert cache_aware_order([]) == []


def test_reorder_handles_single():
    assert cache_aware_order([[1, 2, 3]]) == [0]


def test_order_is_a_permutation():
    prompts = [[i, i + 1, i + 2] for i in range(10)]
    order = cache_aware_order(prompts)
    assert sorted(order) == list(range(10))
