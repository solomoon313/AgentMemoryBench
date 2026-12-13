"""Interfaces to the shared AgentRL controller."""

from .controller import Controller
from .session import Session, Step

TASKS = {
    "db": "dbbench-std",
    "os": "os-std",
    "alfworld": "alfworld-std",
    "webshop": "webshop-std",
    "kg": "kg-std",
}

__all__ = ["TASKS", "Controller", "Session", "Step"]
