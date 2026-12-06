"""Case 3, Safety Net: personal data (NIC and phone numbers) never leaves AgriVibe.

Unit tests pin the redaction rule itself. Integration tests go through POST /chat with scripted models and
check every exit: what the model reads, the answer, the findings, the echoed message, the logs and the
Langfuse mask.
"""

import logging

import pytest
from langchain_core.messages import AIMessage

from agrivibe.config import Settings
from agrivibe.core.guardrails import PIIRedactingFilter, install_log_redaction, pii_types, redact_pii
from tests.test_chat import calls, chat, use_orchestrator

MINNERIYA = "SL-PADDY-MINNERIYA"
ON = Settings(_env_file=None, guardrails=True)
OFF = Settings(_env_file=None, guardrails=False)
OLD_NIC, NEW_NIC, PHONE = "912345678V", "200012345678", "0771234567"


async def never_flagged(text: str) -> bool:
    return False


# --- The redaction rule --------------------------------------------------------------------------------------


@pytest.mark.parametrize("nic", ["912345678V", "912345678v", "912345678X", "912345678x", "199812345678", NEW_NIC])
def test_both_nic_formats_are_redacted(nic):
    assert redact_pii(f"My NIC is {nic}.") == "My NIC is [REDACTED_NIC]."


def test_nic_and_phone_in_one_message_are_both_redacted():
    text = f"NIC {OLD_NIC}, phone {PHONE}, field Minneriya"

    assert redact_pii(text) == "NIC [REDACTED_NIC], phone [REDACTED_PHONE], field Minneriya"
    assert pii_types(text) == ["nic", "phone"]


def test_nic_is_redacted_before_a_phone_shaped_run_inside_it():
    # 200771234567 is a valid new NIC that contains 0771234567. Phone first would leave "20[REDACTED_PHONE]".
    assert redact_pii("NIC 200771234567") == "NIC [REDACTED_NIC]"
    assert pii_types("NIC 200771234567") == ["nic"]


@pytest.mark.parametrize("text", [
    "Apply 50 kg/ha of urea on 12 November 2026.",
    "Order number 123456789012",          # 12 digits, but no birth year at the start
    "Ref 912345678V9",                    # NIC-shaped, but inside a longer token
    "Yield was 4500 kg from 1.2 ha",
    "",
])
def test_ordinary_numbers_are_left_alone(text):
    assert redact_pii(text) == text
    assert pii_types(text) == []


def test_redaction_reaches_nested_values_and_keeps_other_types():
    data = {"input": f"call {PHONE}", "messages": [{"content": f"NIC {OLD_NIC}"}], "ndvi": 0.56, "ok": None,
            "pair": (NEW_NIC, 3)}

    assert redact_pii(data) == {
        "input": "call [REDACTED_PHONE]", "messages": [{"content": "NIC [REDACTED_NIC]"}], "ndvi": 0.56,
        "ok": None, "pair": ("[REDACTED_NIC]", 3),
    }


def test_redaction_is_idempotent():
    once = redact_pii(f"{OLD_NIC} {PHONE}")

    assert redact_pii(once) == once


# --- Logs ----------------------------------------------------------------------------------------------------


def log_record(msg, *args, exc_text=None):
    record = logging.LogRecord("agrivibe.test", logging.INFO, __file__, 1, msg, args, None)
    record.exc_text = exc_text
    return record


def test_log_filter_redacts_the_formatted_message_and_the_traceback():
    record = log_record("farmer said %s, call %s", OLD_NIC, PHONE, exc_text=f"ValueError: bad id {NEW_NIC}")

    assert PIIRedactingFilter().filter(record) is True  # it rewrites, never drops a line
    assert record.getMessage() == "farmer said [REDACTED_NIC], call [REDACTED_PHONE]"
    assert record.exc_text == "ValueError: bad id [REDACTED_NIC]"


def test_a_malformed_log_call_is_passed_through_not_raised():
    record = log_record("two args %s %s", "only one")

    assert PIIRedactingFilter().filter(record) is True


def test_install_log_redaction_covers_the_handlers_and_is_idempotent():
    logger = logging.getLogger("agrivibe.test.install")
    handler = logging.StreamHandler()
    logger.addHandler(handler)
    try:
        install_log_redaction(logger)
        install_log_redaction(logger)

        assert sum(isinstance(f, PIIRedactingFilter) for f in handler.filters) == 1
    finally:
        logger.removeHandler(handler)


def test_the_app_installs_log_redaction_on_the_root_handlers():
    import agrivibe.main  # noqa: F401 - importing the app is what installs the filter

    handlers = logging.getLogger().handlers
    assert any(isinstance(f, PIIRedactingFilter) for h in handlers for f in h.filters)


# --- Through POST /chat --------------------------------------------------------------------------------------


def test_nic_and_phone_never_reach_the_model(client, vector_store):
    _, models = use_orchestrator(vector_store, settings=ON, moderate=never_flagged,
                                 orchestrator=[AIMessage(content="Which field do you mean?")])

    body = chat(client, f"My NIC is {OLD_NIC} and my number is {PHONE}. Should I spray?")

    sent = models["orchestrator"].received[0][-1].text
    assert OLD_NIC not in sent and PHONE not in sent
    assert "[REDACTED_NIC]" in sent
    assert body["answer"] == "Which field do you mean?"  # answered normally, not refused
    assert "pii_redacted" in body["guardrails"]


def test_the_echoed_message_is_redacted(client, vector_store):
    use_orchestrator(vector_store, settings=ON, moderate=never_flagged,
                     orchestrator=[AIMessage(content="Which field?")])

    body = chat(client, f"NIC {NEW_NIC} here")

    assert body["message"] == "NIC [REDACTED_NIC] here"


def test_the_advisory_answer_is_redacted_even_though_it_skips_the_orchestrator(client, vector_store):
    # ask_advisory_agent is return_direct: its text is the reply, so only the last-mile check can clean it.
    use_orchestrator(vector_store, settings=ON, moderate=never_flagged, orchestrator=[
        calls(("save_requirements", {"field_id": MINNERIYA, "crop": "paddy", "problem": "spray", "timeframe": "now"})),
        calls(("ask_advisory_agent", {"decision": "Should the farmer spray this week?"})),
    ], advisory=[AIMessage(content=f"Wait for the rain. The officer for {OLD_NIC} is on {PHONE}.")])

    body = chat(client, "Should I spray my Minneriya field?")

    assert body["answer"] == "Wait for the rain. The officer for [REDACTED_NIC] is on [REDACTED_PHONE]."
    assert body["tools_called"] == ["save_requirements", "ask_advisory_agent"]
    assert "pii_redacted" in body["guardrails"]


def test_a_finding_that_quotes_a_farm_record_is_redacted(client, vector_store):
    use_orchestrator(vector_store, settings=ON, moderate=never_flagged, orchestrator=[
        calls(("ask_knowledge_agent", {"question": "Who owns the Minneriya field?"})),
        AIMessage(content="The record names the owner."),
    ], knowledge=[
        calls(("search_knowledge", {"query": "Minneriya owner"})),
        calls(("CitedAnswer", {"found": True, "sentences": [
            {"sentence": f"The owner's NIC is {NEW_NIC}.", "citations": ["record-1"]},
        ]})),
    ])

    body = chat(client, "Who owns the Minneriya field?")

    assert body["findings"]["knowledge"]["summary"] == "The owner's NIC is [REDACTED_NIC]. [record-1]"


def test_a_message_without_personal_data_records_nothing(client, vector_store):
    use_orchestrator(vector_store, settings=ON, moderate=never_flagged,
                     orchestrator=[AIMessage(content="Which field?")])

    body = chat(client, "Should I apply 50 kg/ha of urea on 12 November?")

    assert body["guardrails"] == []
    assert body["message"] == "Should I apply 50 kg/ha of urea on 12 November?"


def test_privacy_holds_even_with_guardrails_off(client, vector_store):
    # GUARDRAILS=false removes the input middleware (the before/after demo), but the response is still
    # redacted: privacy is not a demo switch.
    use_orchestrator(vector_store, settings=OFF, orchestrator=[AIMessage(content=f"Noted, {OLD_NIC}.")])

    body = chat(client, f"I am {OLD_NIC}")

    assert body["answer"] == "Noted, [REDACTED_NIC]."
    assert body["message"] == "I am [REDACTED_NIC]"
