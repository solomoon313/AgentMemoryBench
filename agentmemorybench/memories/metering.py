"""Count calls and propagate errors swallowed by async memory SDKs."""

import asyncio


def meter_async(bank, resource, *, llm, ignore=(), configure=None, validate=None):
    original = resource.create

    async def counted(**kwargs):
        if configure is not None:
            configure(kwargs, llm)
        slots = bank.slots if llm else None
        if slots is not None:
            while not slots.acquire(False):
                await asyncio.sleep(0.05)
        try:
            if bank.failure:
                raise bank.failure
            answer = await original(**kwargs)
            usage = answer.usage
            if llm:
                bank.usage.add_llm(
                    usage.prompt_tokens if usage else None,
                    usage.completion_tokens if usage else None,
                )
            else:
                bank.usage.add_embedding(usage.prompt_tokens if usage else None)
            if validate:
                validate(answer)
            return answer
        except Exception as exc:
            # Some background strategies consume provider exceptions.
            if not isinstance(exc, ignore):
                bank.failure = exc
            raise
        finally:
            if slots is not None:
                slots.release()

    resource.create = counted
