from app.prompts import NOT_FOUND_ANSWER
from app.rag import extract_citations, format_context


def test_retrieves_the_right_policy(make_pipeline):
    pipeline = make_pipeline(responses=["unused"])
    hits = pipeline.retrieve("What is the no-claim bonus discount after three claim-free years?")
    assert hits, "expected at least one relevant chunk"
    assert hits[0][0].metadata["source"] == "motor_policy.md"


def test_answer_returns_only_cited_sources(make_pipeline):
    pipeline = make_pipeline(responses=["Maternity is covered after a waiting period of 9 months [1]."])
    result = pipeline.answer("What is the maternity waiting period?")
    assert result.found
    assert [s.number for s in result.sources] == [1]
    assert result.sources[0].source == "health_policy.md"


def test_no_relevant_chunks_skips_llm(make_pipeline):
    # An impossible threshold means nothing is retrieved; the fake LLM would fail if called with no responses.
    pipeline = make_pipeline(responses=[], min_relevance=1.01)
    result = pipeline.answer("Does Crescent Shield offer life insurance?")
    assert not result.found
    assert result.answer == NOT_FOUND_ANSWER
    assert result.sources == []


def test_llm_refusal_is_marked_not_found(make_pipeline):
    pipeline = make_pipeline(responses=[NOT_FOUND_ANSWER])
    result = pipeline.answer("What is the premium for the motor policy?")
    assert not result.found


def test_extract_citations_ignores_invalid_numbers():
    assert extract_citations("A [2] and B [1][2] and C [9].", max_number=3) == [2, 1]


def test_format_context_numbers_chunks(vectorstore):
    docs = [doc for doc, _ in vectorstore.similarity_search_with_relevance_scores("ICU limit", k=2)]
    context = format_context(docs)
    assert context.startswith("[1] ")
    assert "\n\n[2] " in context
