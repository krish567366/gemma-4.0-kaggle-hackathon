from dataclasses import dataclass


@dataclass
class ChunkRecord:
    text: str
    source_path: str
    domain: str
    chunk_id: int
