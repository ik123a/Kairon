import numpy as np

from kairon.cache import SemanticCache
from kairon.models import CachedEntry, CacheTier


def test_semantic_alias_promotions_respect_l1_capacity():
    cache = SemanticCache(embedding_dim=2, l1_max_size=2, reranking_threshold=0.1)
    vector = np.array([1.0, 0.0], dtype=np.float32)
    original = CachedEntry(query_text="office opening hours", response="9am")
    cache.insert(original, vector)

    for query in ("office opening schedule", "office opening times", "office opening information"):
        entry, tier = cache.get(query, vector)
        assert entry is original
        assert tier == CacheTier.L2
        assert cache.size[0] <= 2

    assert cache.get("office opening information", vector)[1] == CacheTier.L1
    assert cache.invalidate(original.id)
    assert cache.size == (0, 0)
