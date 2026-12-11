from rsi_local.cache import ResponseCache, cache_key


# ---------------------------------------------------------------- cache

def test_cache_key_ignores_dict_order():
    assert cache_key({"a": 1, "b": [1, 2]}) == cache_key({"b": [1, 2], "a": 1})
    assert cache_key({"a": 1}) != cache_key({"a": 2})


def test_cache_persists_and_skips_a_cut_line(tmp_path):
    path = tmp_path / "c.jsonl"
    cache = ResponseCache(path)
    cache.put("k1", {"text": "one"})
    with path.open("a") as handle:
        handle.write('{"key": "k2", "val')  # a session killed mid-write
    reloaded = ResponseCache(path)
    assert reloaded.get("k1") == {"text": "one"}
    assert reloaded.get("k2") is None
    assert len(reloaded) == 1


def test_cache_without_a_path_stays_in_memory():
    cache = ResponseCache(None)
    cache.put("k", {"x": 1})
    assert cache.get("k") == {"x": 1}
