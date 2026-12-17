import re
from collections.abc import Sequence

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda


class DeterministicEmbeddings(Embeddings):
    """Fixed bag-of-words vectors for API and isolation tests."""

    def embed_query(self, text):
        vector = [0.0] * 128
        for word in re.findall(r"[a-z]+", text.casefold()):
            index = int.from_bytes(word.encode(), "little") % 128
            vector[index] += 1
        return vector

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


def call(name, **args):
    return {"name": name, "args": args, "id": f"{name}-{id(args)}", "type": "tool_call"}


def final(answer, *, status="answered", citations=None, assumptions=None, calculation_ids=None):
    return [call("AgentDraft", answer=answer, status=status, citations=citations or [],
                 assumptions=assumptions or [], calculation_ids=calculation_ids or [])]


class ScriptedModel(BaseChatModel):
    steps: list[list[dict]] = []
    draft: dict | None = None
    fail: Exception | None = None
    seen: list = []

    @property
    def _llm_type(self):
        return "leaseqa-scripted"

    def bind_tools(self, tools: Sequence, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        if self.fail:
            raise self.fail
        index = sum(isinstance(message, ToolMessage) for message in messages)
        return ChatResult(generations=[ChatGeneration(
            message=AIMessage(content="", tool_calls=self.steps[index]),
        )])

    def with_structured_output(self, schema, **kwargs):
        def generate(messages):
            self.seen.append(messages)
            if self.fail:
                raise self.fail
            if schema.__name__ == "Grounding":
                return schema(supported=True)
            return schema.model_validate(self.draft)

        return RunnableLambda(generate)



def fixed_plan(intent="answer", sections=(), language="en"):
    from app.workflow import Plan

    async def planner(factory, body, labels):
        return Plan(intent=intent, standalone=body.question, queries=[body.question],
                    sections=list(sections), language=language)
    return planner
