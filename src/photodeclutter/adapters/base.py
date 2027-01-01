"""Abstract base class for read-only photo library adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

from photodeclutter.models import PhotoRecord


class LibraryAdapter(ABC):
    """Unified read-only interface for Apple Photos, legacy iPhoto, and plain folders."""

    library_type: str

    def __init__(self, library_path: Path) -> None:
        self.library_path = library_path.expanduser().resolve()

    @abstractmethod
    def iter_photos(self, limit: int | None = None) -> Iterator[PhotoRecord]:
        """Yield normalized PhotoRecord items in read-only mode."""
        raise NotImplementedError
