from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from streamingvllm.config import Config

from streamingvllm.engine.block_manager import BlockManager
from streamingvllm.engine.streaming import CompactPlan, StreamingChatManager, StreamingConfig
from streamingvllm.engine.streaming_sequence import StreamingSequence, StreamingSequenceStatus


@dataclass
class BatchKVOps:
    """Batch KV Operations (Decoupled Architecture)"""

    move_src: list[int] = field(default_factory=list)
    move_dst: list[int] = field(default_factory=list)

    inplace_slots: list[int] = field(default_factory=list)
    inplace_deltas: list[int] = field(default_factory=list)

    @classmethod
    def empty(cls) -> BatchKVOps:
        return cls()

    def add_plan(self, plan: CompactPlan):
        if not plan.needs_compact:
            return
        for op in plan.move_ops:
            self.move_src.append(op.src_slot)
            self.move_dst.append(op.dst_slot)
        for op in plan.inplace_ops:
            self.inplace_slots.append(op.slot)
            self.inplace_deltas.append(op.delta)
        # Batch uniform-delta reuse region
        if plan.uniform_inplace_count > 0:
            slots = plan.uniform_slots
            if slots:
                self.inplace_slots.extend(slots)
                self.inplace_deltas.extend([plan.uniform_inplace_delta] * len(slots))

    @property
    def has_moves(self):
        return len(self.move_src) > 0

    @property
    def has_inplace(self):
        return len(self.inplace_slots) > 0

    @property
    def has_any(self):
        return self.has_moves or self.has_inplace


class StreamingScheduler:
    def __init__(self, config: Config, streaming_config: StreamingConfig):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.spec_decode_mode = config.spec_decode_mode
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[StreamingSequence] = deque()
        self.running: deque[StreamingSequence] = deque()
        self.idle: dict[int, StreamingSequence] = {}

    def is_finished(self):
        return not self.waiting and not self.running

    def add_session(self, seq: StreamingSequence):
        self.idle[seq.seq_id] = seq

    def continue_session(
        self, seq_id: int, user_message: str, _timing=None
    ) -> StreamingSequence | None:
        if seq_id not in self.idle:
            return None

        seq = self.idle[seq_id]
        old_bt = list(seq.block_table)

        # 1. Plan eviction (based on current state)
        t0 = time.perf_counter()
        plan = seq.plan_eviction()
        if _timing is not None:
            _timing["eviction_plan_ms"] = (time.perf_counter() - t0) * 1000

        # 2. Apply block changes if eviction is needed
        if plan.needs_compact:
            if _timing is not None:
                _timing["did_evict"] = 1
            oldest = seq.state.dialogue_turns[0]
            evicted_start = oldest.start_pos
            evicted_end = oldest.end_pos

            # Keep the sources live until their move is scheduled. Otherwise
            # another session could overwrite them before the GPU reads them.
            t0 = time.perf_counter()
            try:
                new_blocks = self.block_manager.take(plan.new_blocks_needed)
            except RuntimeError:
                seq.pending_plan = None
                raise
            new_bt = new_blocks + plan.reusable_blocks
            seq.block_table = new_bt
            if _timing is not None:
                _timing["eviction_block_ops_ms"] = (time.perf_counter() - t0) * 1000

            # Resolve physical slots for KV operations
            t0 = time.perf_counter()
            StreamingChatManager.finalize_kv_ops(plan, old_bt, new_bt, self.block_size)
            if _timing is not None:
                _timing["eviction_finalize_kv_ms"] = (time.perf_counter() - t0) * 1000

            # Apply state changes (removes oldest turn, updates history)
            t0 = time.perf_counter()
            seq.manager.apply_eviction(seq.state, plan)
            uncached = seq.num_tokens - seq.num_cached_tokens
            seq.num_cached_tokens = seq.state.total_tokens() - uncached
            if _timing is not None:
                _timing["eviction_apply_ms"] = (time.perf_counter() - t0) * 1000

            # Clean up vision cache for evicted turn
            t0 = time.perf_counter()
            seq.evict_vision_cache(evicted_start, evicted_end)
            old_turn2_start = evicted_end
            new_turn2_start = seq.state.turns_start()
            position_delta = new_turn2_start - old_turn2_start
            seq.update_vision_cache_positions(position_delta)
            if _timing is not None:
                _timing["eviction_vision_cache_ms"] = (time.perf_counter() - t0) * 1000

            # Prefill recomputes the decode offset from the retained grids.
            seq.mrope_position_delta = 0

        # 3. Add user turn — only these new tokens will need prefill
        t0 = time.perf_counter()
        del self.idle[seq_id]
        seq.add_turn(user_message)
        if _timing is not None:
            _timing["add_turn_ms"] = (time.perf_counter() - t0) * 1000

        self.waiting.append(seq)
        return seq

    def schedule(self) -> tuple[list[StreamingSequence], bool, BatchKVOps]:
        seqs, plans = self._schedule_prefill()
        if seqs:
            ops = BatchKVOps.empty()
            for p in plans:
                ops.add_plan(p)
                self.block_manager.release_blocks(p.blocks_to_release)
            return seqs, True, ops

        seqs = self._schedule_decode()
        if not seqs and self.waiting:
            raise RuntimeError("KV cache is full. Reduce the window or close idle sessions.")
        return seqs, False, BatchKVOps.empty()

    def _schedule_prefill(self):
        seqs, plans, n = [], [], 0
        while self.waiting and len(seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            needed = seq.num_tokens - seq.num_cached_tokens

            if needed <= 0:
                self.waiting.popleft()
                seq.num_scheduled_tokens = 0
                seq.status = StreamingSequenceStatus.RUNNING
                self.running.append(seq)
                continue

            remaining = self.max_num_batched_tokens - n
            if remaining <= 0 or not self.block_manager.can_append(seq):
                break
            if remaining < needed and seqs:
                break

            if seq._pending_vision and needed > self.max_num_batched_tokens:
                raise ValueError("Image prefill must fit in max_num_batched_tokens")
            self.block_manager.may_append(seq)
            seq.num_scheduled_tokens = min(needed, remaining)
            if seq.num_scheduled_tokens == needed:
                seq.status = StreamingSequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)

            seqs.append(seq)
            plans.append(seq.pending_plan or CompactPlan.empty())
            seq.pending_plan = None  # Apply moves once, even with chunked prefill.
            n += seq.num_scheduled_tokens

        return seqs, plans

    def _schedule_decode(self):
        seqs = []
        while self.running and len(seqs) < self.max_num_seqs:
            single_running = len(self.running) == 1 and not seqs
            seq = self.running.popleft()
            seq.spec_scheduled = False
            seq.spec_scheduled_draft_token = None
            seq.spec_scheduled_draft_tokens = None
            seq.spec_scheduled_draft_type = None
            seq.spec_skip_reason = None
            while not self.block_manager.can_append(seq):
                if self.running:
                    self._preempt(self.running.pop())
                else:
                    self._preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                spec_reason = self._spec_skip_reason(seq, single_running)
                if self.spec_decode_mode == "graph2" and spec_reason is None:
                    draft_tokens = list(
                        getattr(seq, "spec_draft_tokens", None) or [seq.spec_draft_token]
                    )
                    self.block_manager.may_append_slots(seq, extra_slots=len(draft_tokens))
                    seq.spec_scheduled = True
                    seq.spec_scheduled_draft_token = seq.spec_draft_token
                    seq.spec_scheduled_draft_tokens = draft_tokens
                    seq.spec_scheduled_draft_type = seq.spec_draft_type
                else:
                    seq.spec_skip_reason = spec_reason
                    self.block_manager.may_append(seq)
                seqs.append(seq)

        if seqs:
            self.running.extendleft(reversed(seqs))
        return seqs

    def postprocess(self, seqs: list[StreamingSequence], token_ids: list[int], is_prefill: bool):
        appended = 0
        stats = {}

        def bump(key, value=1):
            stats[key] = stats.get(key, 0) + value

        for seq, tid in zip(seqs, token_ids):
            if is_prefill:
                seq.num_cached_tokens = min(
                    seq.num_cached_tokens + seq.num_scheduled_tokens, seq.num_tokens
                )

                if seq.num_cached_tokens < seq.num_tokens or seq.num_completion_tokens > 0:
                    seq.num_scheduled_tokens = 0
                    continue

            tids = tid if isinstance(tid, list) else [tid]
            if seq.spec_scheduled:
                draft_type = seq.spec_scheduled_draft_type or "unknown"
                draft_tokens = list(getattr(seq, "spec_scheduled_draft_tokens", None) or [])
                accepted_drafts = 0
                for got, draft in zip(tids, draft_tokens):
                    if got != draft:
                        break
                    accepted_drafts += 1
                bump("spec_attempts")
                bump(f"spec_{draft_type}_attempts")
                if accepted_drafts > 0:
                    bump("spec_accepts")
                    bump(f"spec_{draft_type}_accepts")
                    bump(f"spec_{draft_type}_token_accepts", accepted_drafts)
                    if accepted_drafts == len(draft_tokens):
                        bump(f"spec_{draft_type}_full_accepts")
                    else:
                        bump(f"spec_{draft_type}_partial_accepts")
                else:
                    bump("spec_rejects")

            finished = False
            for one_tid in tids:
                seq.num_cached_tokens = seq.num_tokens
                seq.append_token(one_tid)
                appended += 1

                eos = not seq.ignore_eos and one_tid == self.eos
                limit = seq.num_completion_tokens >= seq.max_tokens

                if eos or limit:
                    seq.end_turn()
                    if seq in self.running:
                        self.running.remove(seq)
                    self.idle[seq.seq_id] = seq
                    finished = True
                    break

            seq.num_scheduled_tokens = 0
            seq.spec_scheduled = False
            seq.spec_scheduled_draft_token = None
            seq.spec_scheduled_draft_tokens = None
            seq.spec_scheduled_draft_type = None
            if finished:
                continue

        return appended, stats

    def _spec_skip_reason(self, seq: StreamingSequence, single_running: bool):
        if self.spec_decode_mode != "graph2":
            return None
        if not single_running:
            return "unsupported_shape"
        if getattr(seq, "spec_state_uncertain", False):
            return "state_uncertain"
        draft_tokens = list(getattr(seq, "spec_draft_tokens", None) or [])
        if not draft_tokens and seq.spec_draft_token is not None and seq.spec_draft_token >= 0:
            draft_tokens = [seq.spec_draft_token]
        if not draft_tokens:
            return "no_draft"
        if seq.num_completion_tokens + len(draft_tokens) + 1 > seq.max_tokens:
            return "near_max_tokens"
        if not self.block_manager.can_append_slots(seq, extra_slots=len(draft_tokens)):
            return "kv_slot_insufficient"
        return None

    def _preempt(self, seq):
        seq.status = StreamingSequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        seq.num_cached_tokens = 0
        self.waiting.appendleft(seq)

    def close_session(self, seq_id: int):
        seq = self.idle.pop(seq_id, None)
        if seq is None:
            for q in [self.running, self.waiting]:
                for s in list(q):
                    if s.seq_id == seq_id:
                        q.remove(s)
                        seq = s
                        break
                if seq:
                    break
        if seq:
            if seq.pending_plan:
                self.block_manager.release_blocks(seq.pending_plan.blocks_to_release)
                seq.pending_plan = None
            seq.finish()
            if seq.block_table:
                self.block_manager.deallocate(seq)
                seq.block_table.clear()
                seq.num_cached_tokens = 0
