from jarvis.brain.personality import JARVIS_PROMPT, quick_smalltalk_reply


def test_personality_prompt_is_present() -> None:
    assert "J.A.R.V.I.S." in JARVIS_PROMPT


def test_quick_smalltalk_handles_common_greeting() -> None:
    assert quick_smalltalk_reply("Hey Jarvis, how are you?")
    assert quick_smalltalk_reply("Are you there, Jarvis?") is not None


def test_quick_smalltalk_does_not_answer_general_questions() -> None:
    assert quick_smalltalk_reply("Explain large language models") is None
