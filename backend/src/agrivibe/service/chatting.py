from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage

from agrivibe.agents.orchestrator.memory import FarmerContext
from agrivibe.agents.orchestrator.tools import MISSING_EVENTS, missing_note
from agrivibe.core.guardrails import pii_types, record, redact_pii, start_recording
from agrivibe.core.tracing import Observability, run_config
from agrivibe.models.chat import ChatResponse
from agrivibe.service.answering import current_turn


def tools_called(messages: list[BaseMessage]) -> list[str]:
    """Lists the tools the orchestrator called, in order.

    Args:
        messages: The orchestrator's messages for one turn.

    Returns:
        The tool names. A specialist's own tool calls are not here: they stay inside
        the specialist's run.
    """
    return [call["name"] for message in messages if isinstance(message, AIMessage) for call in message.tool_calls]


class ChatService:
    """Runs the farmer's messages through the orchestrator."""

    def __init__(
        self,
        orchestrator,
        tracer: BaseCallbackHandler | None = None,
        observability: Observability | None = None,
        tags: list[str] | None = None,
    ):
        """Initializes the service.

        Args:
            orchestrator: The agent built by `build_orchestrator`.
            tracer: A callback handler to trace with, or None. Tests pass a recording one.
            observability: Langfuse, one trace per turn with a known id (Lesson 3). Takes precedence over `tracer`.
            tags: Tags for every trace, for example ["guardrails:on"].
        """
        self.orchestrator = orchestrator
        self.tracer = tracer
        self.observability = observability
        self.tags = tags or []

    async def chat(self, message: str, user_id: str, thread_id: str | None = None) -> ChatResponse:
        """Sends one message to the orchestrator and returns its reply.

        Args:
            message: What the farmer wrote.
            user_id: Who wrote it. Keys the farmer's long-term memory.
            thread_id: The conversation to continue. A new one is started when empty.

        Returns:
            The reply, the tools the orchestrator called for it, and the saved requirements
            and findings.
        """
        thread_id = thread_id or str(uuid4())
        trace_id, tracer = None, self.tracer
        if self.observability is not None:
            trace_id, tracer = self.observability.new_trace()
        events = start_recording()  # guardrails and tool errors append here during the run
        # Case 3: note that the farmer typed personal data. The kinds only, never the values, because this
        # detail is logged and becomes a Langfuse score comment.
        if found := pii_types(message):
            record("pii_redacted", f"{','.join(found)} in the farmer's message")
        result = await self.orchestrator.ainvoke(
            # The empty findings clear the last question's evidence (see merge_findings).
            {"messages": [{"role": "user", "content": message}], "findings": {}},
            run_config("chat", thread_id, tracer, user_id, self.tags),
            context=FarmerContext(user_id=user_id),
        )
        answer = result["messages"][-1].text
        # Case 2: the specialists that timed out, failed or came back without data, each once, in order. The
        # sentence is added here, not left to the model: the Advisory answer is return_direct and never passes
        # the orchestrator's model again, so this is the one place that guarantees the farmer is told.
        missing = list(dict.fromkeys(detail for name, detail in events if name in MISSING_EVENTS))
        if missing:
            answer = f"{answer}\n\n{missing_note(missing)}"
        # Last-mile redaction (Case 3). The orchestrator's PIIMiddleware only cleans what the model reads.
        # The Advisory Agent's answer is return_direct, so it reaches the farmer without passing the
        # orchestrator's output hooks, and a finding can quote a farm record. Every reply passes through here,
        # so this is the one place that guarantees no NIC or phone number leaves in the response.
        if found := pii_types(answer):
            record("pii_redacted", f"{','.join(found)} in the answer")
        if self.observability is not None and trace_id is not None:
            self.observability.record_events(trace_id, events)
        return ChatResponse(
            message=redact_pii(message),
            user_id=user_id,
            thread_id=thread_id,
            answer=redact_pii(answer),
            tools_called=tools_called(current_turn(result["messages"])),
            requirements=redact_pii(result.get("requirements")),
            findings=redact_pii(result.get("findings") or {}),
            trace_id=trace_id,
            guardrails=sorted({name for name, _ in events}),
            missing=missing,
        )
