import hashlib
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List


DATA_DIR = Path("data")
CHAIN_FILE = DATA_DIR / "prediction_chain.json"


@dataclass
class Block:
    index: int
    timestamp: float
    profile_id: str
    payload: Dict
    previous_hash: str
    hash: str


class PredictionBlockchain:
    def __init__(self, chain_file: Path = CHAIN_FILE) -> None:
        self.chain_file = chain_file
        self.chain_file.parent.mkdir(parents=True, exist_ok=True)
        self.chain: List[Block] = []
        self._load_or_init()

    @staticmethod
    def _hash_block_content(index: int, timestamp: float, profile_id: str, payload: Dict, previous_hash: str) -> str:
        raw = json.dumps(
            {
                "index": index,
                "timestamp": timestamp,
                "profile_id": profile_id,
                "payload": payload,
                "previous_hash": previous_hash,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _create_genesis_block(self) -> Block:
        timestamp = time.time()
        payload = {"message": "genesis"}
        block_hash = self._hash_block_content(0, timestamp, "GENESIS", payload, "0")
        return Block(
            index=0,
            timestamp=timestamp,
            profile_id="GENESIS",
            payload=payload,
            previous_hash="0",
            hash=block_hash,
        )

    def _load_or_init(self) -> None:
        if not self.chain_file.exists():
            self.chain = [self._create_genesis_block()]
            self._persist()
            return

        try:
            raw = json.loads(self.chain_file.read_text(encoding="utf-8"))
            self.chain = [Block(**item) for item in raw]
            if not self.chain or not self.is_valid():
                self.chain = [self._create_genesis_block()]
                self._persist()
        except (json.JSONDecodeError, TypeError):
            self.chain = [self._create_genesis_block()]
            self._persist()

    def _persist(self) -> None:
        serializable = [asdict(block) for block in self.chain]
        self.chain_file.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    def add_prediction(self, profile_id: str, payload: Dict) -> Block:
        previous = self.chain[-1]
        index = previous.index + 1
        timestamp = time.time()
        block_hash = self._hash_block_content(index, timestamp, profile_id, payload, previous.hash)
        block = Block(
            index=index,
            timestamp=timestamp,
            profile_id=profile_id,
            payload=payload,
            previous_hash=previous.hash,
            hash=block_hash,
        )
        self.chain.append(block)
        self._persist()
        return block

    def is_valid(self) -> bool:
        for i, block in enumerate(self.chain):
            if i == 0:
                if block.previous_hash != "0":
                    return False
                continue
            prev = self.chain[i - 1]
            expected_hash = self._hash_block_content(
                block.index,
                block.timestamp,
                block.profile_id,
                block.payload,
                block.previous_hash,
            )
            if block.previous_hash != prev.hash:
                return False
            if block.hash != expected_hash:
                return False
        return True

    def latest(self, limit: int = 20) -> List[Block]:
        return list(reversed(self.chain[-limit:]))
