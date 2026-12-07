"""A scripted chat model for testing agent graphs without API calls.

It supports bind_tools / with_structured_output / create_agent: the `responder` decides what to
return from the messages and the names of the currently bound tools.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

_ids = itertools.count()


def tool_call(name: str, args: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{next(_ids)}", "type": "tool_call"}])


class ScriptedChatModel(BaseChatModel):
    responder: Callable[[list[BaseMessage], list[str]], AIMessage]
    bound_tools: list[str] = []
    log: list[dict] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: list[Any], **kwargs: Any):
        names = [convert_to_openai_tool(t)["function"]["name"] for t in tools]
        return self.model_copy(update={"bound_tools": names})

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        message = self.responder(messages, self.bound_tools)
        self.log.append({"tools": list(self.bound_tools), "messages": list(messages), "response": message})
        return ChatResult(generations=[ChatGeneration(message=message)])
