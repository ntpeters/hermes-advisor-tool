"""Plugin settings: plugins.entries.advisor.* over DEFAULTS."""

from __future__ import annotations

import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)

PLUGIN_ID = "advisor"
DEFAULTS: Dict[str, Any] = {
    "provider": "",            # empty = main provider
    "model": "claude-opus-5-5",
    "reasoning_effort": "high",
    "max_tokens": 1500,
    "timeout": 120,
    "transcript_chars": 60000,  # tail of the conversation the advisor sees
    "mode": "auto",             # off | nudge | auto  (Jev gate)
    "threshold": 0.7,           # Jev p(needs advisor) to escalate
    "min_message_chars": 25,    # skip "thanks", "ok", ...
    "platforms": [],            # empty = every platform
    "allowed_users": [],        # sender ids allowed to trigger the advisor; empty = anyone the gateway admits
    "max_per_hour": 20,         # escalations per sender per hour (0 = unlimited)
}


def settings() -> Dict[str, Any]:
    """plugins.entries.advisor.* over DEFAULTS, read per call so config edits apply live."""
    cfg: Dict[str, Any] = {}
    try:
        from hermes_cli.config import load_config_readonly
        node: Any = load_config_readonly() or {}
        for key in ("plugins", "entries", PLUGIN_ID):
            node = node.get(key) if isinstance(node, dict) else None
        if isinstance(node, dict):
            cfg = {k: v for k, v in node.items() if k in DEFAULTS}
    except Exception:  # config IO failure -> defaults
        logger.debug("advisor: config read failed", exc_info=True)
    return {**DEFAULTS, **cfg}
