"""The specialists, wrapped as tools. The orchestrator calls an agent the way it calls any tool.

This is LangChain's subagents pattern: each tool runs its specialist with `ainvoke` and
hands back the answer. The tools also connect the specialists to central memory (see
memory.py): they read the saved requirements into the specialist's task and write the
specialist's report to the findings.

Case 2: every specialist runs under its own time limit. One that times out, fails, or (Weather and Farm
Context) comes back without data is recorded as missing, so /chat can name it and the answer can say so.
An error that looks temporary is retried once, inside the same limit (the brief's stretch item).
"""

import asyncio
import json
import logging
import time

from langchain.messages import ToolMessage
from langchain.tools import BaseTool, ToolRuntime, tool
from langgraph.types import Command

from agrivibe.agents.fieldsat import FieldContext
from agrivibe.agents.orchestrator.memory import AgriVibeState, FarmerContext, Finding, Requirements
from agrivibe.core.guardrails import record, recorded

logger = logging.getLogger(__name__)

DEFAULT_SPECIALIST_TIMEOUT_S = 20.0  # the Settings defaults; tests and the eval harness pass their own
DEFAULT_KNOWLEDGE_TIMEOUT_S = 60.0

# Case 2: the events that make a specialist "missing". The event detail is the specialist's name.
SPECIALIST_TIMEOUT, SPECIALIST_FAILED, SPECIALIST_NO_DATA = "specialist_timeout", "specialist_failed", "specialist_no_data"
MISSING_EVENTS = (SPECIALIST_TIMEOUT, SPECIALIST_FAILED, SPECIALIST_NO_DATA)
# Case 2 stretch: a specialist was asked a second time after an error that looked temporary. Not "missing".
SPECIALIST_RETRIED = "specialist_retried"

# Errors that usually go away if you ask again: the network or a provider blinked, or the model returned a
# malformed structured answer. Matched by class name, so no provider SDK has to be imported here. Anything
# else (a bad key, a bad request, a bug) fails the same way every time and is not retried.
TEMPORARY_ERRORS = frozenset({
    "StructuredOutputValidationError",  # the model's structured answer didn't parse (seen on EC2, FieldOracle)
    "APIConnectionError", "APITimeoutError", "RateLimitError", "InternalServerError",  # OpenAI
    "ConnectError", "ReadError", "ReadTimeout", "RemoteProtocolError",  # httpx, under the MCP client
    "ConnectionError", "ConnectionResetError",
})


def looks_temporary(error: BaseException) -> bool:
    """True when `error`, or an error that caused it, is one that usually succeeds on a second try.

    Follows __cause__ and __context__ and looks inside exception groups, because the MCP client wraps a
    connection error several layers deep (seen on EC2: RuntimeError("Client failed to connect…") from httpx's
    ConnectError).
    """
    seen: set[int] = set()
    todo: list[BaseException] = [error]
    while todo:
        current = todo.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if type(current).__name__ in TEMPORARY_ERRORS:
            return True
        if isinstance(current, RuntimeError) and "failed to connect" in str(current).lower():
            return True
        todo.extend(e for e in (current.__cause__, current.__context__) if e is not None)
        todo.extend(getattr(current, "exceptions", ()))  # ExceptionGroup
    return False

# What each specialist provides, in the farmer's words, for the "not available" sentence.
SPECIALIST_LABELS = {
    "weather": "rain data",
    "farm_context": "satellite field health",
    "knowledge": "the document search",
    "advisory": "the final recommendation",
}


def missing_note(missing: list[str]) -> str:
    """The sentence added to an answer when specialists are missing, for example
    "Not available this time: satellite field health and rain data."
    """
    labels = [SPECIALIST_LABELS.get(name, name) for name in missing]
    listed = labels[0] if len(labels) == 1 else f"{', '.join(labels[:-1])} and {labels[-1]}"
    return f"Not available this time: {listed}."


def brief(task: str, requirements: Requirements | None) -> str:
    """Puts the saved requirements above the task, so every specialist works on the same field."""
    if not requirements:
        return task
    return (
        f"Field: {requirements['field_id']} ({requirements['crop']})\n"
        f"Farmer's problem: {requirements['problem']}\n"
        f"Time frame: {requirements['timeframe']}\n\n"
        f"{task}"
    )


def as_text(finding: Finding) -> str:
    """Writes a finding for a model to read: the summary, then the data as JSON."""
    if not finding["data"]:
        return finding["summary"]
    return f"{finding['summary']}\nData: {json.dumps(finding['data'])}"


def failed(error: Exception) -> Finding:
    """The finding for a specialist that raised, so one broken specialist does not end the whole answer."""
    return Finding(summary=f"This agent failed and returned nothing ({error}).", data={})


def timed_out(timeout_s: float) -> Finding:
    """The finding for a specialist that ran out of time. The orchestrator carries on without it."""
    return Finding(summary=f"This agent did not answer within {timeout_s:g} seconds and returned nothing.", data={})


def save_finding(name: str, finding: Finding, runtime: ToolRuntime) -> Command:
    """Writes a specialist's finding to central memory and hands it to the orchestrator.

    A tool that updates state returns a Command instead of a string. The Command must
    include the ToolMessage the orchestrator reads as the tool's result.
    """
    return Command(update={
        "findings": {name: finding},
        "messages": [ToolMessage(as_text(finding), tool_call_id=runtime.tool_call_id)],
    })


@tool(parse_docstring=True)
def save_requirements(
    field_id: str, crop: str, problem: str, timeframe: str, runtime: ToolRuntime[FarmerContext, AgriVibeState]
) -> Command:
    """Save what the farmer needs. Call it once you know the field, before you ask a specialist about it.

    Args:
        field_id: The field's ID, exactly as FieldSat gives it, for example SL-PADDY-MINNERIYA.
        crop: The crop on the field, for example paddy.
        problem: The farmer's question or problem, in a few words.
        timeframe: The period it is about, for example "this week". Use "now" if the farmer gave none.
    """
    requirements = Requirements(field_id=field_id, crop=crop, problem=problem, timeframe=timeframe)
    # Long-term memory: the farmer's field is still known in their next conversation.
    if runtime.store is not None:
        runtime.store.put(("farmers", runtime.context.user_id), "farm", {"field_id": field_id, "crop": crop})
    return Command(update={
        "requirements": requirements,
        "messages": [ToolMessage(f"Saved: {requirements}", tool_call_id=runtime.tool_call_id)],
    })


def make_specialist_tools(
    weather_agent,
    farm_context_agent,
    knowledge_agent,
    advisory_agent,
    timeout_s: float = DEFAULT_SPECIALIST_TIMEOUT_S,
    knowledge_timeout_s: float = DEFAULT_KNOWLEDGE_TIMEOUT_S,
) -> list[BaseTool]:
    """Wraps each specialist agent as a tool for the orchestrator.

    The docstrings below are what the orchestrator reads when it decides whom to call.
    Each specialist starts with an empty conversation: it sees the task, not the chat
    with the farmer.

    Args:
        weather_agent: Built by build_weather_agent.
        farm_context_agent: Built by build_farm_context_agent.
        knowledge_agent: Built by build_fieldoracle_agent, without a checkpointer.
        advisory_agent: Built by build_advisory_agent.
        timeout_s: The time limit in seconds of the Weather, Farm Context and Advisory agents
            (SPECIALIST_TIMEOUT_S). A specialist that runs out of time is cancelled; specialists called in
            the same turn run in parallel, so the extra wait is the longest one, never the sum.
        knowledge_timeout_s: The knowledge specialist's own limit (KNOWLEDGE_TIMEOUT_S). FieldOracle needs
            several model calls per answer, so it gets longer.

    Returns:
        ask_weather_agent, ask_farm_context_agent, ask_knowledge_agent and ask_advisory_agent.
    """

    async def run_limited(agent, limit_s: float, payload: dict, **kwargs) -> dict:
        """Runs a specialist under its time limit. asyncio.timeout cancels it when the time is up.

        An error that looks temporary (see looks_temporary) gets **one** retry, inside the same time limit, so a
        retry never makes the farmer wait longer than SPECIALIST_TIMEOUT_S. Any other error, or a second failure,
        is raised to the caller, which reports the specialist as missing.

        Every run's duration is logged, so the limits can be set from measured times, not guessed.
        """
        start = time.perf_counter()
        try:
            async with asyncio.timeout(limit_s):
                try:
                    return await agent.ainvoke(payload, **kwargs)
                except Exception as error:
                    if not looks_temporary(error):
                        raise
                    logger.warning("%s failed with %s, which looks temporary: retrying once",
                                   agent.name, type(error).__name__)
                    record(SPECIALIST_RETRIED, f"{agent.name}: {type(error).__name__}")
                    return await agent.ainvoke(payload, **kwargs)
        finally:
            logger.info("specialist %s took %.1fs (limit %gs)", agent.name, time.perf_counter() - start, limit_s)

    def missing(event: str, name: str, agent, limit_s: float = timeout_s) -> None:
        """Records that a specialist is missing from this answer. Logged, returned in /chat and traced."""
        record(event, name)
        if event == SPECIALIST_TIMEOUT:
            logger.warning("%s timed out after %gs", agent.name, limit_s)

    def already_timed_out(name: str, agent) -> bool:
        """True when this specialist already ran out of time in this turn.

        The orchestrator model sometimes asks a cut-off specialist again. Waiting out the limit a second time
        doubled the farmer's wait (measured: 42 s instead of 25 s), so a repeat returns the timeout at once.
        """
        if recorded(SPECIALIST_TIMEOUT, name):
            logger.info("%s already timed out this turn: not asked again", agent.name)
            return True
        return False

    async def ask_fieldsat_agent(agent, name: str, task: str, runtime: ToolRuntime[FarmerContext, AgriVibeState]):
        """Runs the Weather or Farm Context Agent on the saved field and saves its report as a finding."""
        requirements = runtime.state.get("requirements")
        if not requirements:
            finding = Finding(summary="No field is saved yet. Call save_requirements first.", data={})
            return save_finding(name, finding, runtime)
        if already_timed_out(name, agent):
            return save_finding(name, timed_out(timeout_s), runtime)
        try:
            result = await run_limited(
                agent,
                timeout_s,
                {"messages": [{"role": "user", "content": brief(task, requirements)}]},
                context=FieldContext(field_id=requirements["field_id"]),
            )
            report = result["structured_response"]  # a FieldReport
            finding = Finding(summary=report.summary, data=report.data or {})
            if report.data is None:  # its FieldSat call failed: the agent answered, but without evidence
                missing(SPECIALIST_NO_DATA, name, agent)
        except TimeoutError:  # before `except Exception`: TimeoutError is an Exception too
            missing(SPECIALIST_TIMEOUT, name, agent)
            finding = timed_out(timeout_s)
        except Exception as error:
            logger.exception("%s failed", agent.name)
            missing(SPECIALIST_FAILED, name, agent)
            finding = failed(error)
        return save_finding(name, finding, runtime)

    @tool(parse_docstring=True)
    async def ask_weather_agent(task: str, runtime: ToolRuntime[FarmerContext, AgriVibeState]) -> Command:
        """Ask the Weather Agent about the rain on the farmer's field: the last 7 days, the last 48 hours and the next 48 hours.

        Use it for the state of a field and for timing field work such as spraying or fertilising.

        Args:
            task: What you need, for example "Rain in the last week and the next 48 hours". The field
                comes from the saved requirements.
        """
        return await ask_fieldsat_agent(weather_agent, "weather", task, runtime)

    @tool(parse_docstring=True)
    async def ask_farm_context_agent(task: str, runtime: ToolRuntime[FarmerContext, AgriVibeState]) -> Command:
        """Ask the Farm Context Agent how healthy the farmer's field looks from the satellite: NDVI trend, uniformity and data quality.

        Use it for questions about the state of a field, such as stress or poor growth.

        Args:
            task: What you need, for example "NDVI trend over the last 14 days". The field comes from
                the saved requirements.
        """
        return await ask_fieldsat_agent(farm_context_agent, "farm_context", task, runtime)

    @tool(parse_docstring=True)
    async def ask_knowledge_agent(question: str, runtime: ToolRuntime[FarmerContext, AgriVibeState]) -> Command:
        """Ask the Agri Knowledge Agent (FieldOracle), which searches cultivation guides, government policies and farm records.

        Use it for rates, varieties, schedules, subsidies and what is recorded about a farm. Its answer
        cites passage ids in brackets.

        Args:
            question: A complete question that makes sense on its own, for example "When is the first
                top dressing due for Bg 300 sown on 2 October 2026?"
        """
        task = brief(question, runtime.state.get("requirements"))
        if already_timed_out("knowledge", knowledge_agent):
            return save_finding("knowledge", timed_out(knowledge_timeout_s), runtime)
        try:
            result = await run_limited(
                knowledge_agent, knowledge_timeout_s, {"messages": [{"role": "user", "content": task}]})
            answer = result["structured_response"]  # a CitedAnswer
            # Each sentence followed by the passages it cites, and every cited id once, in order.
            text = " ".join(f"{s.sentence} [{', '.join(s.citations)}]" for s in answer.sentences)
            citations = list(dict.fromkeys(c for s in answer.sentences for c in s.citations))
            finding = Finding(
                summary=text if answer.found and text else "The knowledge base does not cover this.",
                data={"found": answer.found, "citations": citations},
            )
        # "The documents do not cover this" is an answer, not a failure: only a timeout or an error is missing.
        except TimeoutError:
            missing(SPECIALIST_TIMEOUT, "knowledge", knowledge_agent, knowledge_timeout_s)
            finding = timed_out(knowledge_timeout_s)
        except Exception as error:
            logger.exception("%s failed", knowledge_agent.name)
            missing(SPECIALIST_FAILED, "knowledge", knowledge_agent)
            finding = failed(error)
        return save_finding("knowledge", finding, runtime)

    # return_direct: the Advisory Agent's answer is the reply. The orchestrator does not reword it.
    @tool(parse_docstring=True, return_direct=True)
    async def ask_advisory_agent(decision: str, runtime: ToolRuntime[FarmerContext, AgriVibeState]) -> str:
        """Ask the Advisory Agent for the final recommendation on a decision, such as whether to spray or fertilise this week.

        Call it last and on its own, after the specialists the decision needs. It reads their findings
        from central memory, and its answer goes straight to the farmer.

        Args:
            decision: The decision in one sentence, for example "Should the farmer spray fungicide this week?"
        """
        # The Advisory Agent has no tools: every finding in central memory goes into its message.
        findings = runtime.state.get("findings") or {}
        evidence = "\n\n".join(f"{name}:\n{as_text(finding)}" for name, finding in findings.items())
        task = brief(
            f"Decision to make: {decision}\n\nEvidence:\n{evidence or 'None. No specialist was asked.'}",
            runtime.state.get("requirements"),
        )
        try:
            result = await run_limited(advisory_agent, timeout_s, {"messages": [{"role": "user", "content": task}]})
            return result["messages"][-1].text
        except TimeoutError:
            missing(SPECIALIST_TIMEOUT, "advisory", advisory_agent)
            return (f"I could not finish the recommendation within {timeout_s:g} seconds. "
                    "Please check the field before acting, or ask again in a moment.")
        except Exception as error:
            logger.exception("%s failed", advisory_agent.name)
            missing(SPECIALIST_FAILED, "advisory", advisory_agent)
            return failed(error)["summary"]

    return [ask_weather_agent, ask_farm_context_agent, ask_knowledge_agent, ask_advisory_agent]
