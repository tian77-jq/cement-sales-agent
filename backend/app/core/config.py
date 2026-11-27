from __future__ import annotations

import os


HOST = os.getenv("CEMENT_SALESAGENT_HOST", "127.0.0.1")
PORT = int(os.getenv("CEMENT_SALESAGENT_PORT", "8091"))
