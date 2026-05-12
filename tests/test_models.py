from __future__ import annotations

from langgraph.graph import END, StateGraph

from autowiki.models import (
    Claim,
    Contradiction,
    EntityMention,
    Finding,
    ResearchGraphState,
    ResearchOutput,
    Source,
    empty_research_state,
    state_to_research_output,
)


def test_structured_output_models_have_json_schemas() -> None:
    for model in (Source, Finding, EntityMention, Claim, Contradiction, ResearchOutput):
        schema = model.model_json_schema()

        assert schema["type"] == "object"
        assert schema["properties"]


def test_state_serializes_to_report_writer_shape() -> None:
    state = empty_research_state("LangGraph", model="fake-model", search_provider="fake")
    state["summary"] = "LangGraph orchestrates stateful agent workflows."
    state["sources"] = [
        Source(title="LangGraph docs", url="https://example.com/langgraph", content="state graphs")
    ]
    state["findings"] = [
        Finding(summary="LangGraph uses typed state.", source_urls=["https://example.com/langgraph"])
    ]
    state["entities"] = [
        EntityMention(name="LangGraph", kind="project", aliases=["LG"])
    ]
    state["claims"] = [
        Claim(text="LangGraph supports state reducers.", subject="LangGraph")
    ]
    state["contradictions"] = [
        Contradiction(summary="No contradiction found.")
    ]

    report = state_to_research_output(state).to_report_dict()

    assert report["metadata"]["topic"] == "LangGraph"
    assert report["metadata"]["model"] == "fake-model"
    assert report["metadata"]["search_provider"] == "fake"
    assert report["summary"] == "LangGraph orchestrates stateful agent workflows."
    assert report["sources"][0]["url"] == "https://example.com/langgraph"
    assert report["findings"][0]["summary"] == "LangGraph uses typed state."
    assert report["entities"][0]["name"] == "LangGraph"
    assert report["claims"][0]["text"] == "LangGraph supports state reducers."
    assert report["contradictions"][0]["summary"] == "No contradiction found."


def test_fake_langgraph_node_execution_round_trips_state() -> None:
    def add_source(state: ResearchGraphState) -> ResearchGraphState:
        return {
            "sources": [Source(title="One", url="https://example.com/one", content="source one")],
            "findings": [Finding(summary=f"Finding for {state['topic']}")],
        }

    def add_claims(state: ResearchGraphState) -> ResearchGraphState:
        return {
            "entities": [EntityMention(name=state["topic"], kind="topic")],
            "claims": [Claim(text="A sourced claim", subject=state["topic"])],
            "contradictions": [Contradiction(summary="none")],
            "summary": "Synthesis complete.",
        }

    graph = StateGraph(ResearchGraphState)
    graph.add_node("source", add_source)
    graph.add_node("claim", add_claims)
    graph.set_entry_point("source")
    graph.add_edge("source", "claim")
    graph.add_edge("claim", END)

    result = graph.compile().invoke(empty_research_state("LangGraph"))
    report = state_to_research_output(result).to_report_dict()

    assert report["metadata"]["topic"] == "LangGraph"
    assert report["summary"] == "Synthesis complete."
    assert report["sources"][0]["title"] == "One"
    assert report["findings"][0]["summary"] == "Finding for LangGraph"
    assert report["entities"][0]["name"] == "LangGraph"
    assert report["claims"][0]["subject"] == "LangGraph"
    assert report["contradictions"][0]["summary"] == "none"
