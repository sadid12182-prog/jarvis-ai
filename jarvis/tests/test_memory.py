from jarvis.brain.memory import ConversationMemory


def test_memory_keeps_system_prompt_and_trims_old_messages() -> None:
    memory = ConversationMemory("system prompt", max_messages=2)
    memory.add_user("first")
    memory.add_assistant("first answer")
    memory.add_user("second")
    memory.add_assistant("second answer")

    messages = memory.as_messages()
    assert messages[0] == {"role": "system", "content": "system prompt"}
    assert len(messages) == 3
    assert messages[-1] == {"role": "assistant", "content": "second answer"}


def test_remove_pending_user_only_removes_last_user_message() -> None:
    memory = ConversationMemory("system prompt")
    memory.add_user("question")
    memory.remove_pending_user()
    assert memory.as_messages() == [{"role": "system", "content": "system prompt"}]
