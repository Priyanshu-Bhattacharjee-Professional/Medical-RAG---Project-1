from medrag.eval.medquad import url_key
from medrag.models import Chunk, RetrievedPassage, SourceType
from medrag.retrieval.hybrid import diversify, reciprocal_rank_fusion


def test_rrf_rewards_agreement_between_rankers():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "d"]], k=60))
    assert max(fused, key=fused.get) == "b"  # ranked high in both lists
    assert fused["b"] == 1 / 62 + 1 / 61
    assert fused["d"] < fused["a"]


def test_rrf_empty():
    assert reciprocal_rank_fusion([]) == []


def _p(doc, n):
    c = Chunk(
        chunk_id=f"{doc}#{n}",
        doc_id=doc,
        source=SourceType.MEDLINEPLUS_TOPIC,
        title=doc,
        url=f"https://x/{doc}",
        blocks=["t"],
        position=n,
    )
    return RetrievedPassage(chunk=c)


def test_diversify_caps_chunks_per_doc():
    ps = [_p("a", 0), _p("a", 1), _p("a", 2), _p("b", 0), _p("c", 0)]
    out = diversify(ps, max_per_doc=2, top_k=4)
    assert [p.chunk.chunk_id for p in out] == ["a#0", "a#1", "b#0", "c#0"]


def test_url_key_matches_old_and_new_urls():
    assert url_key("https://www.nlm.nih.gov/medlineplus/a1c.html") == url_key(
        "https://medlineplus.gov/a1c.html"
    )
    assert url_key("https://ghr.nlm.nih.gov/condition/cystic-fibrosis") == url_key(
        "https://medlineplus.gov/genetics/condition/cystic-fibrosis"
    )
    assert url_key("https://medlineplus.gov/a1c.html") != url_key(
        "https://medlineplus.gov/genetics/gene/a1c"
    )
