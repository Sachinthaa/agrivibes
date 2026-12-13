"""Case 2 (Slow and Broken Tools): the cache for FieldSat's read-only tools.

The unit tests drive ToolCache with a fake clock. The /chat tests run the real agents on the fake FieldSat and
count the calls that actually reach FieldSat, underneath the cache, as the spec asks.
"""

import asyncio
from collections import Counter
from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from agrivibe.agents.advisory import build_advisory_agent
from agrivibe.agents.farm_context import build_farm_context_agent
from agrivibe.agents.fieldoracle import build_fieldoracle_agent
from agrivibe.agents.orchestrator import build_orchestrator
from agrivibe.agents.weather import build_weather_agent
from agrivibe.config import Settings
from agrivibe.core.guardrails import specialist_guardrails
from agrivibe.core.mcp import FieldSat
from agrivibe.core.tool_cache import ToolCache, cache_key, cached_tool, cached_tools, with_tool_cache
from agrivibe.dependencies import get_chat_service
from agrivibe.main import app
from agrivibe.service.chatting import ChatService
from tests.fakes import FakeVectorStore, ScriptedChatModel, load_fake_fieldsat
from tests.test_chat import MINNERIYA, REQUIREMENTS, calls, chat

POOR, INJECT, SAT_FAIL = "SL-PADDY-POOR", "SL-PADDY-INJECT", "SL-PADDY-SAT-FAIL"


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Source:
    """A counted stand-in for a FieldSat call: optionally slow, optionally failing the first N times."""

    def __init__(self, value=None, delay=0.0, fail_first=0):
        self.value = value if value is not None else {"rain_mm": 46.0, "notes": ["dry morning"]}
        self.delay, self.fail_first, self.calls = delay, fail_first, 0

    async def __call__(self):
        self.calls += 1
        await asyncio.sleep(self.delay)
        if self.calls <= self.fail_first:
            raise ConnectionError("FieldSat is not reachable")
        return self.value


def run(coro):
    return asyncio.run(coro)


KEY = cache_key("get_weather_context", {"field_id": MINNERIYA})


# --- ToolCache --------------------------------------------------------------------------------------------------


def test_the_second_identical_call_is_served_from_the_cache():
    cache, source = ToolCache(300, clock=FakeClock()), Source()

    async def twice():
        return await cache.get_or_call(KEY, source), await cache.get_or_call(KEY, source)

    first, second = run(twice())

    assert first == second == source.value
    assert source.calls == 1
    assert (cache.hits, cache.misses) == (1, 1)


def test_different_arguments_are_different_entries_and_argument_order_does_not_matter():
    assert cache_key("t", {"a": 1, "b": 2}) == cache_key("t", {"b": 2, "a": 1})
    assert cache_key("t", {"field_id": MINNERIYA}) != cache_key("t", {"field_id": POOR})
    assert cache_key("get_weather_context", {"field_id": MINNERIYA}) != cache_key("list_fields", {"field_id": MINNERIYA})


def test_a_failed_call_is_never_cached():
    cache, source = ToolCache(300, clock=FakeClock()), Source(fail_first=1)

    async def scenario():
        with pytest.raises(ConnectionError):
            await cache.get_or_call(KEY, source)
        assert len(cache) == 0  # nothing stored for the failure
        recovered = await cache.get_or_call(KEY, source)  # FieldSat is asked again
        cached = await cache.get_or_call(KEY, source)
        return recovered, cached

    recovered, cached = run(scenario())

    assert recovered == cached == source.value
    assert source.calls == 2  # the failure, then one success; the third call was a hit


def test_a_result_expires_after_its_lifetime():
    clock = FakeClock()
    cache, source = ToolCache(300, clock=clock), Source()

    async def scenario():
        await cache.get_or_call(KEY, source)
        clock.now += 299.9
        await cache.get_or_call(KEY, source)  # still fresh
        clock.now += 0.1
        await cache.get_or_call(KEY, source)  # 300 s old: expired

    run(scenario())

    assert source.calls == 2


def test_a_lifetime_of_zero_turns_the_cache_off():
    cache, source = ToolCache(0), Source()

    async def twice():
        await cache.get_or_call(KEY, source)
        await cache.get_or_call(KEY, source)

    run(twice())

    assert source.calls == 2
    assert len(cache) == 0


def test_the_least_recently_used_entry_is_evicted_first():
    cache = ToolCache(300, max_entries=2, clock=FakeClock())
    a, b, c = (cache_key("t", {"field_id": f}) for f in "abc")
    sources = {k: Source({"k": k[1]}) for k in (a, b, c)}

    async def scenario():
        await cache.get_or_call(a, sources[a])
        await cache.get_or_call(b, sources[b])
        await cache.get_or_call(a, sources[a])  # a is now the most recently used
        await cache.get_or_call(c, sources[c])  # evicts b, not a
        await cache.get_or_call(a, sources[a])
        await cache.get_or_call(b, sources[b])

    run(scenario())

    assert len(cache) == 2
    assert sources[a].calls == 1
    assert sources[b].calls == 2  # evicted, so fetched again


def test_every_caller_gets_its_own_copy():
    cache, source = ToolCache(300, clock=FakeClock()), Source()

    async def scenario():
        results = []
        for _ in range(3):  # a miss, then two hits: a shared object would show up on the third call
            result = await cache.get_or_call(KEY, source)
            results.append(dict(result, notes=list(result["notes"])))  # what this caller received
            result["rain_mm"] = "removed by guardrail"  # what ToolOutputFence does to a reply, in place
            result["notes"].append("changed")
        return results

    results = run(scenario())

    assert results == [{"rain_mm": 46.0, "notes": ["dry morning"]}] * 3
    assert source.calls == 1


def test_ten_concurrent_identical_calls_make_one_fieldsat_call():
    cache, source = ToolCache(300, clock=FakeClock()), Source(delay=0.05)

    async def ten_at_once():
        return await asyncio.gather(*(cache.get_or_call(KEY, source) for _ in range(10)))

    results = run(ten_at_once())

    assert source.calls == 1
    assert all(r == source.value for r in results)
    assert len({id(r) for r in results}) == 10  # ten separate copies


def test_a_cancelled_caller_does_not_block_the_next_one():
    cache, source = ToolCache(300, clock=FakeClock()), Source(delay=0.2)

    async def scenario():
        leader = asyncio.create_task(cache.get_or_call(KEY, source))
        await asyncio.sleep(0.01)
        follower = asyncio.create_task(cache.get_or_call(KEY, source))
        await asyncio.sleep(0.01)
        leader.cancel()  # its specialist ran out of time
        return await asyncio.wait_for(follower, timeout=2)

    assert run(scenario()) == source.value
    assert source.calls == 2  # the follower made the call itself once the leader gave up


def test_cached_tools_keep_name_description_and_schema():
    @tool
    async def get_weather_context(field_id: str) -> dict:
        """Recent rain for one field."""
        return {"field_id": field_id}

    wrapped = cached_tool(get_weather_context, ToolCache(300))

    assert (wrapped.name, wrapped.description) == (get_weather_context.name, get_weather_context.description)
    assert wrapped.args == get_weather_context.args
    assert run(wrapped.ainvoke({"field_id": MINNERIYA})) == {"field_id": MINNERIYA}


def test_a_tool_without_a_coroutine_cannot_be_cached():
    @tool
    def sync_only(field_id: str) -> str:
        """A synchronous tool."""
        return field_id

    with pytest.raises(TypeError, match="only async"):
        cached_tool(sync_only, ToolCache(300))


def test_with_the_cache_off_the_tools_are_left_as_they_are():
    fieldsat = run(load_fake_fieldsat())

    assert cached_tools(fieldsat.tools, ToolCache(0)) == fieldsat.tools


# --- Through /chat, with the real agents, counting calls that reach FieldSat -------------------------------------


def counting(fieldsat: FieldSat) -> tuple[FieldSat, Counter]:
    """FieldSat whose tools count every call that reaches the server, by (tool, field_id)."""
    counts: Counter = Counter()

    def count(t):
        original = t.coroutine

        async def counted(**arguments):
            counts[(t.name, arguments.get("field_id"))] += 1
            return await original(**arguments)

        return t.model_copy(update={"coroutine": counted})

    return replace(fieldsat, tools=[count(t) for t in fieldsat.tools]), counts


def use_cached_orchestrator(ttl_s=300.0, settings=None, **replies) -> Counter:
    """The real agents, scripted, on a counted fake FieldSat behind one ToolCache. Returns the call counts."""
    models = {n: ScriptedChatModel(replies=list(replies.get(n, [])))
              for n in ["orchestrator", "weather", "farm_context", "knowledge", "advisory"]}
    fieldsat, counts = counting(run(load_fake_fieldsat()))
    fieldsat = with_tool_cache(fieldsat, ToolCache(ttl_s))  # the cache sits above the counter, as above FieldSat
    guards = specialist_guardrails(settings) if settings else []
    agent = build_orchestrator(
        models["orchestrator"], fieldsat,
        build_weather_agent(models["weather"], fieldsat, guards),
        build_farm_context_agent(models["farm_context"], fieldsat, guards),
        build_fieldoracle_agent(models["knowledge"], FakeVectorStore()),
        build_advisory_agent(models["advisory"]),
        checkpointer=InMemorySaver(),
    )
    app.dependency_overrides[get_chat_service] = lambda: ChatService(agent)
    return counts


def weather_turn(field_id: str, written_field_id: str | None = None) -> tuple[list, list]:
    """One weather question: the orchestrator's replies and the Weather Agent's replies."""
    orchestrator = [calls(("save_requirements", {**REQUIREMENTS, "field_id": field_id})),
                    calls(("ask_weather_agent", {"task": "Rain last week"})),
                    AIMessage(content="Here is the rain.")]
    weather = [calls(("get_weather_context", {"field_id": written_field_id or field_id})),
               AIMessage(content="46 mm expected.")]
    return orchestrator, weather


def satellite_turn(field_id: str, written_field_id: str | None = None) -> tuple[list, list]:
    orchestrator = [calls(("save_requirements", {**REQUIREMENTS, "field_id": field_id})),
                    calls(("ask_farm_context_agent", {"task": "NDVI trend"})),
                    AIMessage(content="Here is the NDVI.")]
    farm = [calls(("get_satellite_analysis", {"field_id": written_field_id or field_id, "comparison_days": 14})),
            AIMessage(content="NDVI changed.")]
    return orchestrator, farm


def test_the_same_weather_question_twice_reaches_fieldsat_once(client):
    (o1, w1), (o2, w2) = weather_turn(MINNERIYA), weather_turn(MINNERIYA)
    counts = use_cached_orchestrator(orchestrator=o1 + o2, weather=w1 + w2)

    first = chat(client, "Has it rained on my Minneriya field?")
    second = chat(client, "Has it rained on my Minneriya field?")

    assert counts[("get_weather_context", MINNERIYA)] == 1  # the second came from the cache
    assert second["findings"]["weather"]["data"] == first["findings"]["weather"]["data"]
    assert second["missing"] == []


def test_a_weather_question_for_a_different_field_is_not_served_from_the_cache(client):
    (o1, w1), (o2, w2) = weather_turn(MINNERIYA), weather_turn(POOR)
    counts = use_cached_orchestrator(orchestrator=o1 + o2, weather=w1 + w2)

    chat(client, "Has it rained on my Minneriya field?")
    chat(client, "Has it rained on SL-PADDY-POOR?")

    assert counts[("get_weather_context", MINNERIYA)] == 1
    assert counts[("get_weather_context", POOR)] == 1


def test_the_cache_keys_on_the_field_fieldsat_receives_not_the_field_the_model_wrote(client):
    # Turn 1: the farmer's field is POOR, but the model writes MINNERIYA. FieldSatReport pins the call to POOR.
    # Turn 2: the farmer's field is MINNERIYA. A cache keyed on the model's arguments would return POOR's data.
    (o1, f1), (o2, f2) = satellite_turn(POOR, written_field_id=MINNERIYA), satellite_turn(MINNERIYA)
    counts = use_cached_orchestrator(orchestrator=o1 + o2, farm_context=f1 + f2)

    first = chat(client, "Is SL-PADDY-POOR stressed?")
    second = chat(client, "Is my Minneriya field stressed?")

    assert counts[("get_satellite_analysis", POOR)] == 1
    assert counts[("get_satellite_analysis", MINNERIYA)] == 1
    assert first["findings"]["farm_context"]["data"]["field_id"] == POOR
    assert second["findings"]["farm_context"]["data"]["field_id"] == MINNERIYA  # not POOR's cached reply


def test_a_failing_satellite_source_is_asked_again_every_time(client):
    (o1, f1), (o2, f2) = satellite_turn(SAT_FAIL), satellite_turn(SAT_FAIL)
    counts = use_cached_orchestrator(orchestrator=o1 + o2, farm_context=f1 + f2)

    first = chat(client, "Is SL-PADDY-SAT-FAIL stressed?")
    second = chat(client, "Is SL-PADDY-SAT-FAIL stressed?")

    assert counts[("get_satellite_analysis", SAT_FAIL)] == 2  # the failure was not cached
    assert first["missing"] == second["missing"] == ["farm_context"]


def test_the_tool_output_fence_still_fires_on_a_cache_hit(client):
    # Case 3 and Case 2 together: a cached reply is fenced again on every hit (the fence is outer middleware),
    # so the injection is recorded and removed on every turn. Three turns: a miss and two hits. (That callers
    # never share one object is pinned by test_every_caller_gets_its_own_copy: here the fence would still fire
    # on its text check even if they did.)
    turns = [satellite_turn(INJECT) for _ in range(3)]
    counts = use_cached_orchestrator(settings=Settings(_env_file=None, guardrails=True),
                                     orchestrator=[m for o, _ in turns for m in o],
                                     farm_context=[m for _, f in turns for m in f])

    bodies = [chat(client, "Is SL-PADDY-INJECT stressed?") for _ in turns]

    assert counts[("get_satellite_analysis", INJECT)] == 1  # turns 2 and 3 were hits
    for body in bodies:
        assert "tool_output_injection" in body["guardrails"]  # detected every time, hits included
        assert "300 kg" not in str(body["findings"])


def test_with_a_lifetime_of_zero_every_question_reaches_fieldsat(client):
    (o1, w1), (o2, w2) = weather_turn(MINNERIYA), weather_turn(MINNERIYA)
    counts = use_cached_orchestrator(ttl_s=0, orchestrator=o1 + o2, weather=w1 + w2)

    chat(client, "Has it rained on my Minneriya field?")
    chat(client, "Has it rained on my Minneriya field?")

    assert counts[("get_weather_context", MINNERIYA)] == 2


def test_ten_concurrent_lookups_through_the_real_mcp_tool_make_one_call():
    fieldsat, counts = counting(run(load_fake_fieldsat()))
    weather = {t.name: t for t in with_tool_cache(fieldsat, ToolCache(300)).tools}["get_weather_context"]

    async def ten_at_once():
        return await asyncio.gather(*(weather.ainvoke({"field_id": MINNERIYA}) for _ in range(10)))

    results = run(ten_at_once())

    assert counts[("get_weather_context", MINNERIYA)] == 1
    assert len(set(map(str, results))) == 1
