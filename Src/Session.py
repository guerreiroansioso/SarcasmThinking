"""In-memory session holder (run-side only; never exposed to the agent)."""

from pathlib import Path
from typing import ClassVar

from Errors import Errors
from Provider import Provider


class Session:
    path: ClassVar[Path | None] = None
    provider: ClassVar[Provider] = Provider()

    def set(
        self,
        path: str | Path,
        provider: Provider | None = None,
    ) -> None:
        Session.path = Path(path)
        Session.provider = provider if provider is not None else Provider()

    def get(self) -> Path:
        if self.path is None:
            Errors().fail("SE001")

        return self.path
