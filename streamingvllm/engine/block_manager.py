"""KV blocks are owned by one session until eviction or close."""

from collections import deque


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.free_block_ids = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    def take(self, count: int) -> list[int]:
        if count > len(self.free_block_ids):
            raise RuntimeError("Insufficient KV blocks. Reduce the window or close idle sessions.")
        ids = [self.free_block_ids.popleft() for _ in range(count)]
        self.used_block_ids.update(ids)
        return ids

    def release_blocks(self, block_ids):
        for block_id in block_ids:
            self.used_block_ids.remove(block_id)
            self.free_block_ids.append(block_id)

    def can_allocate(self, seq):
        return len(self.free_block_ids) >= seq.num_blocks

    def allocate(self, seq):
        if seq.block_table:
            raise ValueError("Sequence already owns KV blocks")
        seq.block_table = self.take(seq.num_blocks)

    def deallocate(self, seq):
        self.release_blocks(reversed(seq.block_table))
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def _extra_blocks(self, seq, extra_slots=0):
        total = len(seq) + extra_slots
        needed = (total + self.block_size - 1) // self.block_size
        return max(0, needed - len(seq.block_table))

    def can_append_slots(self, seq, extra_slots=0):
        return len(self.free_block_ids) >= self._extra_blocks(seq, extra_slots)

    def may_append_slots(self, seq, extra_slots=0):
        seq.block_table.extend(self.take(self._extra_blocks(seq, extra_slots)))

    can_append = can_append_slots
    may_append = may_append_slots
