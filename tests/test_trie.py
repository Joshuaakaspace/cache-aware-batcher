from cab.trie import build_trie, dfs_order


def test_dfs_emits_every_prompt_once():
    prompts = [
        [1, 2, 3, 4],
        [1, 2, 3, 5],
        [1, 2, 9, 9],
        [1, 2, 3, 4],
    ]
    root = build_trie(prompts)
    order = dfs_order(root)
    assert sorted(order) == [0, 1, 2, 3]


def test_dfs_groups_long_shared_prefix_adjacent():
    prompts = [
        [1, 2, 3, 4],
        [9, 9, 9, 9],
        [1, 2, 3, 4],
    ]
    root = build_trie(prompts)
    order = dfs_order(root)
    pos = {p: i for i, p in enumerate(order)}
    assert abs(pos[0] - pos[2]) == 1


def test_subtree_size_tracks_total_leaves():
    prompts = [[1, 2], [1, 3], [4, 5]]
    root = build_trie(prompts)
    assert root.subtree_size == 3
