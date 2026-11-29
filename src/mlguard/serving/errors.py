"""Sanitized serving failure categories."""


class ServingError(RuntimeError):
    def __init__(self, code: str, status: int = 503) -> None:
        super().__init__(code)
        self.code = code
        self.status = status
