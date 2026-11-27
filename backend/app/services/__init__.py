"""Service package exports kept lazy to avoid adapter import cycles."""

__all__ = ["SessionService"]


def __getattr__(name: str):
    if name == "SessionService":
        from .session_service import SessionService

        return SessionService
    raise AttributeError(name)
