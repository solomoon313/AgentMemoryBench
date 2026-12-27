"""Drive an async task inside the existing serial Transfer worker process."""

import asyncio
from types import SimpleNamespace


class NativeSession:
    """Deliver the same session.action / inject protocol without a second controller."""

    def __init__(self, run, tools):
        self.loop = asyncio.new_event_loop()
        self.messages = []
        self.reward = None
        self.pending = None
        self.task = self.loop.create_task(run(self))
        try:
            reply = self._advance()
            if reply["finish"]:
                raise RuntimeError("Worker terminated before its first request")
            self.initial = dict(messages=reply["messages"], tools=tools)
        except BaseException:
            self.close()
            raise

    def inject(self, item):
        if hasattr(item, "reward"):
            self.reward = item.reward
        elif isinstance(item, list):
            self.messages.extend(item)
        else:
            self.messages.append(item)

    async def action(self):
        self.pending = self.loop.create_future()
        self.ready.set_result(None)
        message = await self.pending
        return SimpleNamespace(messages=[message])

    def _advance(self):
        self.ready = self.loop.create_future()
        self.loop.run_until_complete(
            asyncio.wait([self.ready, self.task], return_when=asyncio.FIRST_COMPLETED)
        )
        done = self.task.done()
        status = "running"
        if done:
            result = self.task.result()
            status = result.status
            if status not in ("completed", "task limit reached") or self.reward not in (0, 1):
                raise RuntimeError(f"Unscored native termination: {status}")
        messages, self.messages = self.messages, []
        return dict(
            messages=messages, finish=done, status=status, reward=self.reward if done else 0
        )

    def interact(self, message):
        if self.task.done():
            raise RuntimeError("Episode finished")
        self.pending.set_result(message)
        return self._advance()

    def close(self):
        if not self.task.done():
            self.task.cancel()
            self.loop.run_until_complete(asyncio.gather(self.task, return_exceptions=True))
        self.loop.close()
