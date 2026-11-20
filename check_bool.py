from utils.logging import log_event, log_payloads_enabled
import logging
from .run_agent_loop import task_func as task

print(log_payloads_enabled())

if log_payloads_enabled():
    log_event(
        "agent.task",
        level=logging.DEBUG,
        task=task,
        )