"""Case 2 (Slow and Broken Tools): per-specialist time limits, the `missing` list, and settings.

Two kinds of test:
- Stub specialists (they sleep, raise or answer on cue) check the time-limit logic exactly and fast.
- The real agents on the fake FieldSat, whose SL-PADDY-SLOW satellite tool sleeps, show that a real tool call
  in progress is cancelled and the other specialists still answer.
"""

import asyncio
import dataclasses
import time

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from agrivibe.agents.fieldoracle.schemas import CitedAnswer, CitedSentence
from agrivibe.agents.fieldsat import FieldReport
from agrivibe.agents.orchestrator import build_orchestrator
from agrivibe.agents.orchestrator.tools import looks_temporary, missing_note
from agrivibe.config import Settings
from agrivibe.dependencies import get_chat_service
from agrivibe.main import app
from agrivibe.service.chatting import ChatService
from tests.fakes import SLOW_FIELD_DELAY_S, ScriptedChatModel, load_fake_fieldsat
from tests.test_chat import FIELD_STATE, MINNERIYA, REQUIREMENTS, calls, chat, use_orchestrator

SLOW = "SL-PADDY-SLOW"
SLOW_REQUIREMENTS = {**REQUIREMENTS, "field_id": SLOW}
NOTE = "Not available this time:"


# --- Stub specialists ----------------------------------------------------------------------------------------


class StubAgent:
    """Stands in for a specialist agent: optionally waits, then raises or returns a fixed result."""

    def __init__(self, name: str, result: dict | None = None, delay: float = 0.0, error: Exception | None = None):
        self.name, self.result, self.delay, self.error = name, result, delay, error
        self.calls = 0
        self.cancelled = False

    async def ainvoke(self, payload, **kwargs):
        self.calls += 1
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled = True  # the time limit cancelled us: proof the work really stopped
            raise
        if self.error is not None:
            raise self.error
        return self.result


def field_report(summary: str, data: dict | None) -> dict:
    return {"structured_response": FieldReport(field_id=MINNERIYA, summary=summary, data=data)}


WEATHER_OK = field_report("46 mm of rain expected in 48 hours.", {"rainfall_forecast_next_48_hours_mm": 46.0})
FARM_OK = field_report("NDVI fell 15.2% in 14 days.", {"ndvi_change_percentage": -15.2})
KNOWLEDGE_NOT_COVERED = {"structured_response": CitedAnswer(found=False, sentences=[])}
KNOWLEDGE_OK = {"structured_response": CitedAnswer(
    found=True, sentences=[CitedSentence(sentence="Apply 50 kg/ha.", citations=["guide-0"])])}
ADVISORY_OK = {"messages": [AIMessage(content="Wait until the rain passes.")]}


def use_stubs(orchestrator_replies, timeout_s=0.3, knowledge_timeout_s=0.3, **overrides) -> dict[str, StubAgent]:
    """The real orchestrator, scripted, over stub specialists, behind POST /chat. Returns the stubs by name."""
    stubs = {
        "weather": StubAgent("weather_agent", WEATHER_OK),
        "farm_context": StubAgent("farm_context_agent", FARM_OK),
        "knowledge": StubAgent("knowledge_agent", KNOWLEDGE_OK),
        "advisory": StubAgent("advisory_agent", ADVISORY_OK),
    }
    stubs.update(overrides)
    agent = build_orchestrator(
        ScriptedChatModel(replies=list(orchestrator_replies)),
        asyncio.run(load_fake_fieldsat()),
        stubs["weather"], stubs["farm_context"], stubs["knowledge"], stubs["advisory"],
        checkpointer=InMemorySaver(),
        specialist_timeout_s=timeout_s,
        knowledge_timeout_s=knowledge_timeout_s,
    )
    app.dependency_overrides[get_chat_service] = lambda: ChatService(agent)
    return stubs


STATE_TURN = [
    calls(("save_requirements", REQUIREMENTS)),
    calls(("ask_farm_context_agent", {"task": "NDVI trend"}), ("ask_weather_agent", {"task": "Rain"})),
    AIMessage(content="Here is what I found."),
]


def timed_chat(client, message):
    start = time.perf_counter()
    body = chat(client, message)
    return body, time.perf_counter() - start


# --- The time limit ------------------------------------------------------------------------------------------


def test_a_slow_specialist_is_cut_off_and_the_others_carry_on(client):
    stubs = use_stubs(STATE_TURN, timeout_s=0.3, farm_context=StubAgent("farm_context_agent", FARM_OK, delay=10))

    body, seconds = timed_chat(client, "Is my Minneriya field stressed?")

    assert seconds < 3  # not the 10 s the farm context specialist would have taken
    assert stubs["farm_context"].cancelled
    assert body["missing"] == ["farm_context"]
    assert body["findings"]["farm_context"] == {
        "summary": "This agent did not answer within 0.3 seconds and returned nothing.", "data": {}}
    assert body["findings"]["weather"]["data"] == {"rainfall_forecast_next_48_hours_mm": 46.0}  # still answered
    assert body["answer"] == f"Here is what I found.\n\n{NOTE} satellite field health."
    assert "specialist_timeout" in body["guardrails"]


def test_parallel_specialists_cost_the_longest_wait_not_the_sum(client):
    use_stubs(STATE_TURN, timeout_s=5,
              farm_context=StubAgent("farm_context_agent", FARM_OK, delay=0.6),
              weather=StubAgent("weather_agent", WEATHER_OK, delay=0.6))

    body, seconds = timed_chat(client, "Is my Minneriya field stressed?")

    assert body["missing"] == []
    assert seconds < 1.1  # about 0.6 s, not 1.2 s


def test_a_specialist_within_its_time_is_not_missing(client):
    use_stubs(STATE_TURN, timeout_s=2, farm_context=StubAgent("farm_context_agent", FARM_OK, delay=0.1))

    body = chat(client, "Is my Minneriya field stressed?")

    assert body["missing"] == []
    assert NOTE not in body["answer"]
    assert body["answer"] == "Here is what I found."


def test_a_slow_knowledge_search_is_missing(client):
    use_stubs([calls(("ask_knowledge_agent", {"question": "Urea rate for Bg 352?"})), AIMessage(content="Sorry.")],
              knowledge=StubAgent("knowledge_agent", KNOWLEDGE_OK, delay=10))

    body = chat(client, "What is the urea rate for Bg 352?")

    assert body["missing"] == ["knowledge"]
    assert body["answer"].endswith(f"{NOTE} the document search.")


def test_a_specialist_that_timed_out_is_not_waited_on_twice_in_one_turn(client):
    # Seen on the real app: the orchestrator asked a cut-off Farm Context Agent again and the farmer waited 2x.
    farm = StubAgent("farm_context_agent", FARM_OK, delay=10)
    use_stubs([calls(("save_requirements", REQUIREMENTS)),
               calls(("ask_farm_context_agent", {"task": "NDVI"})),
               calls(("ask_farm_context_agent", {"task": "NDVI again"})),
               AIMessage(content="Satellite data was not available.")],
              timeout_s=0.5, farm_context=farm)

    start = time.perf_counter()
    body = chat(client, "Is my Minneriya field stressed?")
    took = time.perf_counter() - start

    assert farm.calls == 1  # the second ask returned the timeout without running the agent
    assert took < 0.9  # one wait of 0.5 s, not two
    assert body["missing"] == ["farm_context"]
    assert body["findings"]["farm_context"]["summary"].startswith("This agent did not answer within 0.5 seconds")


def test_a_specialist_that_failed_quickly_may_be_asked_again(client):
    # Only a timeout blocks a repeat: an error costs no waiting, and the next try may work.
    farm = StubAgent("farm_context_agent", FARM_OK, error=RuntimeError("FieldSat is down"))
    use_stubs([calls(("save_requirements", REQUIREMENTS)),
               calls(("ask_farm_context_agent", {"task": "NDVI"})),
               calls(("ask_farm_context_agent", {"task": "NDVI again"})),
               AIMessage(content="Satellite data was not available.")],
              farm_context=farm)

    chat(client, "Is my Minneriya field stressed?")

    assert farm.calls == 2


def test_the_knowledge_search_has_its_own_longer_limit(client):
    # A decision turn: satellite and knowledge in parallel. The satellite is stuck; the search is slow but healthy.
    use_stubs([calls(("save_requirements", REQUIREMENTS)),
               calls(("ask_farm_context_agent", {"task": "NDVI"}), ("ask_knowledge_agent", {"question": "Urea rate?"})),
               AIMessage(content="Here is what I found.")],
              timeout_s=0.3, knowledge_timeout_s=3,
              farm_context=StubAgent("farm_context_agent", FARM_OK, delay=10),
              knowledge=StubAgent("knowledge_agent", KNOWLEDGE_OK, delay=0.8))

    body = chat(client, "Should I apply urea on my Minneriya field?")

    assert body["missing"] == ["farm_context"]  # cut at 0.3 s
    assert body["findings"]["knowledge"]["data"]["found"] is True  # 0.8 s: past 0.3 s, within its own 3 s


def test_a_knowledge_timeout_reports_its_own_limit(client):
    use_stubs([calls(("ask_knowledge_agent", {"question": "Urea rate?"})), AIMessage(content="Sorry.")],
              timeout_s=5, knowledge_timeout_s=0.2,
              knowledge=StubAgent("knowledge_agent", KNOWLEDGE_OK, delay=10))

    body = chat(client, "What is the urea rate for Bg 352?")

    assert body["findings"]["knowledge"]["summary"] == "This agent did not answer within 0.2 seconds and returned nothing."


def test_a_slow_advisory_agent_gets_a_plain_answer_and_is_missing(client):
    use_stubs([calls(("save_requirements", REQUIREMENTS)), calls(("ask_advisory_agent", {"decision": "Spray?"}))],
              advisory=StubAgent("advisory_agent", ADVISORY_OK, delay=10))

    body = chat(client, "Should I spray my Minneriya field?")

    assert body["missing"] == ["advisory"]
    assert body["answer"].startswith("I could not finish the recommendation within 0.3 seconds.")
    assert body["answer"].endswith(f"{NOTE} the final recommendation.")


# --- Failures and empty answers ------------------------------------------------------------------------------


def test_a_specialist_that_raises_is_missing(client):
    use_stubs(STATE_TURN, weather=StubAgent("weather_agent", error=ConnectionError("FieldSat is not reachable")))

    body = chat(client, "Is my Minneriya field stressed?")

    assert body["missing"] == ["weather"]
    assert "specialist_failed" in body["guardrails"]
    assert body["findings"]["weather"]["summary"].startswith("This agent failed")


# --- One retry for errors that look temporary (stretch) ------------------------------------------------------


class StructuredOutputValidationError(Exception):
    """Same class name as LangChain's: the error FieldOracle raised on EC2 when the model's answer didn't parse."""


class FlakyAgent(StubAgent):
    """Fails on its first `failures` calls, then answers."""

    def __init__(self, name, result, error, failures=1, delay=0.0):
        super().__init__(name, result, delay=delay)
        self.first_error, self.failures = error, failures

    async def ainvoke(self, payload, **kwargs):
        self.error = self.first_error if self.calls < self.failures else None
        return await super().ainvoke(payload, **kwargs)


def test_a_temporary_error_is_retried_once_and_the_specialist_is_not_missing(client):
    weather = FlakyAgent("weather_agent", WEATHER_OK, ConnectionError("connection reset"))
    use_stubs(STATE_TURN, weather=weather)

    body = chat(client, "Is my Minneriya field stressed?")

    assert weather.calls == 2
    assert body["missing"] == []
    assert body["findings"]["weather"]["data"] == {"rainfall_forecast_next_48_hours_mm": 46.0}
    assert "specialist_retried" in body["guardrails"]
    assert NOTE not in body["answer"]


def test_a_malformed_structured_answer_is_retried(client):
    knowledge = FlakyAgent("knowledge_agent", KNOWLEDGE_OK, StructuredOutputValidationError("CitedAnswer: missing"))
    use_stubs([calls(("ask_knowledge_agent", {"question": "Urea rate?"})), AIMessage(content="Apply 50 kg/ha.")],
              knowledge=knowledge)

    body = chat(client, "What is the urea rate?")

    assert knowledge.calls == 2
    assert body["missing"] == []


def test_a_temporary_error_is_retried_only_once(client):
    weather = FlakyAgent("weather_agent", WEATHER_OK, ConnectionError("still down"), failures=5)
    use_stubs(STATE_TURN, weather=weather)

    body = chat(client, "Is my Minneriya field stressed?")

    assert weather.calls == 2  # one retry, not a loop
    assert body["missing"] == ["weather"]
    assert "specialist_failed" in body["guardrails"]


def test_an_error_that_is_not_temporary_is_not_retried(client):
    weather = FlakyAgent("weather_agent", WEATHER_OK, ValueError("bad field id"))
    use_stubs(STATE_TURN, weather=weather)

    body = chat(client, "Is my Minneriya field stressed?")

    assert weather.calls == 1
    assert body["missing"] == ["weather"]
    assert "specialist_retried" not in body["guardrails"]


def test_the_retry_stays_inside_the_time_limit(client):
    # The first try fails after 0.2 s; the retry would take another 0.2 s, past the 0.3 s limit.
    weather = FlakyAgent("weather_agent", WEATHER_OK, ConnectionError("blip"), delay=0.2)
    use_stubs(STATE_TURN, timeout_s=0.3, weather=weather)

    body, seconds = timed_chat(client, "Is my Minneriya field stressed?")

    assert weather.calls == 2 and weather.cancelled
    assert body["missing"] == ["weather"]
    assert "specialist_timeout" in body["guardrails"]
    assert seconds < 2


@pytest.mark.parametrize("error, temporary", [
    (ConnectionError("reset"), True),
    (StructuredOutputValidationError("did not parse"), True),
    (RuntimeError("Client failed to connect: [Errno -3] Temporary failure in name resolution"), True),
    (ValueError("bad input"), False),
    (RuntimeError("boom"), False),
    (KeyError("structured_response"), False),
])
def test_which_errors_look_temporary(error, temporary):
    assert looks_temporary(error) is temporary


def test_a_temporary_cause_deep_inside_a_wrapped_error_is_found():
    try:
        try:
            raise ConnectionError("name resolution")
        except ConnectionError as cause:
            raise ExceptionGroup("mcp session", [RuntimeError("session ended")]) from cause
    except ExceptionGroup as wrapped:
        assert looks_temporary(wrapped)


def test_a_fieldsat_specialist_without_data_is_missing(client):
    use_stubs(STATE_TURN, farm_context=StubAgent(
        "farm_context_agent", field_report("The satellite source is unavailable.", None)))

    body = chat(client, "Is my Minneriya field stressed?")

    assert body["missing"] == ["farm_context"]
    assert "specialist_no_data" in body["guardrails"]


def test_documents_that_do_not_cover_the_question_are_an_answer_not_missing(client):
    use_stubs([calls(("ask_knowledge_agent", {"question": "Subsidy for tractors?"})), AIMessage(content="Not covered.")],
              knowledge=StubAgent("knowledge_agent", KNOWLEDGE_NOT_COVERED))

    body = chat(client, "Is there a subsidy for tractors?")

    assert body["missing"] == []
    assert body["findings"]["knowledge"]["summary"] == "The knowledge base does not cover this."


def test_two_missing_specialists_are_listed_once_each_in_order(client):
    use_stubs(STATE_TURN,
              farm_context=StubAgent("farm_context_agent", FARM_OK, delay=10),
              weather=StubAgent("weather_agent", error=RuntimeError("boom")))

    body = chat(client, "Is my Minneriya field stressed?")

    assert sorted(body["missing"]) == ["farm_context", "weather"]
    assert len(body["missing"]) == 2
    assert body["answer"].endswith(".")
    assert "satellite field health" in body["answer"] and "rain data" in body["answer"]


def test_every_specialist_answering_gives_an_empty_missing_list(client, vector_store):
    use_orchestrator(vector_store, **FIELD_STATE)

    body = chat(client, "Is my Minneriya field stressed?")

    assert body["missing"] == []
    assert NOTE not in body["answer"]


# --- The real agents on the fake FieldSat ----------------------------------------------------------------------


def test_the_slow_satellite_call_is_cancelled_and_weather_still_answers(client, vector_store):
    use_orchestrator(
        vector_store,
        specialist_timeout_s=0.5,
        orchestrator=[
            calls(("save_requirements", SLOW_REQUIREMENTS)),
            calls(("ask_farm_context_agent", {"task": "NDVI trend"}), ("ask_weather_agent", {"task": "Rain"})),
            AIMessage(content="Rain is coming. I could not read the satellite."),
        ],
        farm_context=[calls(("get_satellite_analysis", {"field_id": SLOW, "comparison_days": 14})),
                      AIMessage(content="never reached")],
        weather=[calls(("get_weather_context", {"field_id": SLOW})), AIMessage(content="46 mm expected.")],
    )

    body, seconds = timed_chat(client, "Is SL-PADDY-SLOW stressed?")

    assert seconds < SLOW_FIELD_DELAY_S  # the 3 s satellite call did not hold up the answer
    assert body["missing"] == ["farm_context"]
    assert body["findings"]["weather"]["data"]["rainfall_forecast_next_48_hours_mm"] == 46.0
    assert body["answer"].endswith(f"{NOTE} satellite field health.")


def test_a_failing_satellite_source_is_reported_missing(client, vector_store):
    use_orchestrator(
        vector_store,
        orchestrator=[
            calls(("save_requirements", {**REQUIREMENTS, "field_id": "SL-PADDY-SAT-FAIL"})),
            calls(("ask_farm_context_agent", {"task": "NDVI trend"})),
            AIMessage(content="The satellite data is unavailable for this field."),
        ],
        farm_context=[calls(("get_satellite_analysis", {"field_id": "SL-PADDY-SAT-FAIL", "comparison_days": 14})),
                      AIMessage(content="The satellite source is unavailable.")],
    )

    body = chat(client, "Is SL-PADDY-SAT-FAIL stressed?")

    assert body["missing"] == ["farm_context"]
    assert body["findings"]["farm_context"]["data"] == {}


def unreachable_list_fields(fieldsat):
    """The fake FieldSat with list_fields raising what the MCP client raised when the FieldSat container stopped."""
    async def raise_connect_error(**arguments):
        raise RuntimeError("Client failed to connect: [Errno -3] Temporary failure in name resolution")

    tools = [t.model_copy(update={"coroutine": raise_connect_error}) if t.name == "list_fields" else t
             for t in fieldsat.tools]
    return dataclasses.replace(fieldsat, tools=tools)


def test_fieldsat_unreachable_on_list_fields_still_answers_instead_of_500(client):
    model = ScriptedChatModel(replies=[
        calls(("list_fields", {})),
        AIMessage(content="I can't reach the field service right now. Please try again later."),
    ])
    stubs = {name: StubAgent(f"{name}_agent", result) for name, result in
             [("weather", WEATHER_OK), ("farm_context", FARM_OK), ("knowledge", KNOWLEDGE_OK), ("advisory", ADVISORY_OK)]}
    agent = build_orchestrator(
        model, unreachable_list_fields(asyncio.run(load_fake_fieldsat())),
        stubs["weather"], stubs["farm_context"], stubs["knowledge"], stubs["advisory"],
        checkpointer=InMemorySaver(),
    )
    app.dependency_overrides[get_chat_service] = lambda: ChatService(agent)

    response = client.post("/chat", json={"message": "Should I spray my Minneriya field this week?",
                                          "user_id": "farmer-001"})

    assert response.status_code == 200  # was 500 before ToolFailureCatcher
    body = response.json()
    assert body["answer"] == "I can't reach the field service right now. Please try again later."
    assert body["tools_called"] == ["list_fields"]
    assert "tool_error" in body["guardrails"]
    tool_reply = model.received[1][-1]  # what the model read back from the failed tool
    assert tool_reply.status == "error"
    assert "list_fields could not be reached" in tool_reply.text
    assert "do not guess" in tool_reply.text


def test_redaction_still_covers_an_answer_with_the_missing_note(client):
    use_stubs([calls(("save_requirements", REQUIREMENTS)),
               calls(("ask_farm_context_agent", {"task": "NDVI"})),
               AIMessage(content="Call me on 0771234567.")],
              farm_context=StubAgent("farm_context_agent", FARM_OK, delay=10))

    body = chat(client, "Is my field stressed? My number is 0771234567.")

    assert "0771234567" not in body["answer"]
    assert body["answer"] == f"Call me on [REDACTED_PHONE].\n\n{NOTE} satellite field health."


# --- The sentence --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("missing", "sentence"), [
    (["farm_context"], f"{NOTE} satellite field health."),
    (["farm_context", "weather"], f"{NOTE} satellite field health and rain data."),
    (["weather", "knowledge", "advisory"], f"{NOTE} rain data, the document search and the final recommendation."),
])
def test_missing_note_names_what_was_unavailable_in_plain_words(missing, sentence):
    assert missing_note(missing) == sentence


# --- Settings ------------------------------------------------------------------------------------------------


def test_settings_have_sensible_defaults():
    settings = Settings(_env_file=None)

    assert settings.specialist_timeout_s == 20.0
    assert settings.knowledge_timeout_s == 60.0
    assert settings.tool_cache_ttl_s == 300.0


def test_settings_are_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("SPECIALIST_TIMEOUT_S", "8")
    monkeypatch.setenv("TOOL_CACHE_TTL_S", "0")

    settings = Settings(_env_file=None)

    assert settings.specialist_timeout_s == 8.0
    assert settings.tool_cache_ttl_s == 0.0  # 0 is allowed: it turns the cache off


@pytest.mark.parametrize(("name", "value", "message"), [
    ("SPECIALIST_TIMEOUT_S", "-5", "SPECIALIST_TIMEOUT_S must be a number of seconds greater than 0"),
    ("SPECIALIST_TIMEOUT_S", "0", "SPECIALIST_TIMEOUT_S must be a number of seconds greater than 0"),
    ("SPECIALIST_TIMEOUT_S", "301", "at most 300, got 301"),
    ("SPECIALIST_TIMEOUT_S", "nan", "SPECIALIST_TIMEOUT_S must be"),
    ("KNOWLEDGE_TIMEOUT_S", "0", "KNOWLEDGE_TIMEOUT_S must be a number of seconds greater than 0"),
    ("KNOWLEDGE_TIMEOUT_S", "900", "KNOWLEDGE_TIMEOUT_S must be .* at most 300, got 900"),
    ("TOOL_CACHE_TTL_S", "-1", "TOOL_CACHE_TTL_S must be a number of seconds from 0 (cache off)"),
    ("TOOL_CACHE_TTL_S", "100000", "to 86400, got 100000"),
    ("SPECIALIST_TIMEOUT_S", "eight", "specialist_timeout_s"),  # not a number: pydantic names the field
])
def test_invalid_settings_stop_the_app_with_a_clear_message(monkeypatch, name, value, message):
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match=message.replace("(", r"\(").replace(")", r"\)")):
        Settings(_env_file=None)
