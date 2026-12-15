"""Private mailbox for GPU prefix eviction in the opt-in vLLM scheduler."""
import json
from pathlib import Path
from uuid import uuid4


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload))
    temporary.replace(path)


class EvictionMailbox:
    def __init__(self, directory: Path):
        self.directory = directory

    def submit(self, block_hashes: list[str]) -> str:
        job = uuid4().hex
        atomic_json(self.directory / f'{job}.request', {'hashes': block_hashes})
        return job

    def withdraw(self, job: str) -> bool:
        """Only withdraw commands the scheduler has not claimed."""
        try:
            (self.directory / f'{job}.request').unlink()
        except FileNotFoundError:
            return False
        return True

    def result(self, job: str) -> dict | None:
        path = self.directory / f'{job}.result'
        try:
            return json.loads(path.read_text())
        except FileNotFoundError:
            return None

    def forget(self, job: str) -> None:
        (self.directory / f'{job}.result').unlink(missing_ok=True)
