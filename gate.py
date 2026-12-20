"""The optional decision gate on each user message (``gate.mode``: off, nudge or auto).

The decision model itself arrives in a later commit; until then the gate never fires,
and this hook only captures the session's history.
"""

from __future__ import annotations

import logging
from typing import Any

from . import config, history

logger = logging.getLogger(__name__)


def on_pre_llm_call(session_id: str = "", user_message: Any = None, conversation_history: Any = None,
                    platform: str = "", sender_id: str = "", model: str = "", turn_id: str = "",
                    **_: Any) -> dict[str, str] | None:
    messages = conversation_history if isinstance(conversation_history, list) else []
    history.begin_turn(str(session_id or ""), messages, sender=str(sender_id or ""), platform=str(platform or ""),
                       model=str(model or ""), turn_id=str(turn_id or ""))
    s = config.load()
    logger.debug("advisor: gate hook platform=%s mode=%s chars=%d", platform or "-", s.gate.mode,
                 len(history.text(user_message).strip()))
    return None
