"""Compatibility imports for the original recording API."""

from ..tracing.messages import decode_message, model_requests, model_trace
from ..tracing.proxy import record_messages

__all__ = ["decode_message", "model_requests", "model_trace", "record_messages"]
