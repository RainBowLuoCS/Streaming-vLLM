"""Exercise the real streaming scheduler with deterministic token IDs, without a GPU."""

import unittest
from types import SimpleNamespace

from examples.cache_walkthrough import CharacterTokenizer
from streamingvllm import SamplingParams, StreamingConfig
from streamingvllm.engine.streaming import StreamingChatManager
from streamingvllm.engine.streaming_scheduler import StreamingScheduler
from streamingvllm.engine.streaming_sequence import StreamingSequence


def session(block_size=16, budget=512, max_tokens=128, **windows):
    config = StreamingConfig(**windows)
    manager = StreamingChatManager(config, block_size, CharacterTokenizer())
    args = SimpleNamespace(
        max_num_seqs=4,
        max_num_batched_tokens=budget,
        eos=0,
        kvcache_block_size=block_size,
        num_kvcache_blocks=512,
        spec_decode_mode="off",
    )
    scheduler = StreamingScheduler(args, config)
    seq = StreamingSequence("S", manager, config, SamplingParams(max_tokens=max_tokens))
    scheduler.add_session(seq)
    return scheduler, seq


def reply(scheduler, seq, message, answer):
    scheduler.continue_session(seq.seq_id, message)
    output = iter([*map(ord, answer), 0])
    moves = 0
    while not seq.is_idle:
        batch, prefill, ops = scheduler.schedule()
        moves += int(ops.has_moves)
        partial = prefill and seq.num_cached_tokens + seq.num_scheduled_tokens < len(seq)
        scheduler.postprocess(batch, [0 if partial else next(output)], prefill)
    return moves


class CacheTests(unittest.TestCase):
    def test_history_off_overrides_sink(self):
        scheduler, seq = session(dialogue_window=1, history_window=0)
        for i in range(8):
            reply(scheduler, seq, "move", "x" * 70)
            self.assertEqual(seq.state.history_content_ids, [])
            self.assertLessEqual(len(seq.state.dialogue_turns), 2)

    def test_sink_and_tail_share_a_budget(self):
        scheduler, seq = session(dialogue_window=1, history_window=6, history_sink=2)
        for answer in ["key", "bridge", "gate", "map"]:
            reply(scheduler, seq, "go", answer)
        self.assertEqual(seq.manager.tokenizer.decode(seq.state.history_content_ids), "keidge")

    def test_chunked_prefill_moves_exactly_once(self):
        scheduler, seq = session(budget=9, dialogue_window=1)
        for i in range(7):
            self.assertEqual(reply(scheduler, seq, "m" * 100, "go"), int(i >= 2))
            self.assertEqual(seq.num_cached_tokens, len(seq))

    def test_uncached_last_token_is_prefilled_next_time(self):
        scheduler, seq = session(max_tokens=1, dialogue_window=1)
        for i in range(4):
            reply(scheduler, seq, "move", "a")
            self.assertEqual(seq.num_cached_tokens, len(seq) - 1)
        scheduler.continue_session(seq.seq_id, "more")
        self.assertEqual(seq.token_ids[seq.num_cached_tokens], ord("a"))

    def test_cancel_before_move_releases_both_tables(self):
        scheduler, seq = session(dialogue_window=1)
        for _ in range(2):
            reply(scheduler, seq, "move", "x")
        scheduler.continue_session(seq.seq_id, "more")
        self.assertTrue(seq.pending_plan.needs_compact)
        scheduler.close_session(seq.seq_id)
        self.assertFalse(scheduler.block_manager.used_block_ids)
        self.assertEqual(len(set(scheduler.block_manager.free_block_ids)), 512)

    def test_remap_matches_logical_layout(self):
        for size in (1, 7, 16, 64, 256):
            scheduler, seq = session(block_size=size, dialogue_window=1, history_window=7)
            for i in range(9):
                old_table, old_ids = seq.block_table.copy(), seq.token_ids[: seq.num_cached_tokens]
                scheduler.continue_session(seq.seq_id, "m" * (i + 1))
                batch, prefill, ops = scheduler.schedule()

                def slots(table, n):
                    return [table[j // size] * size + j % size for j in range(n)]

                old_slots = slots(old_table, len(old_ids))
                new_slots = slots(seq.block_table, seq.num_cached_tokens)
                origins = dict(zip(old_slots, range(len(old_ids))))
                self.assertTrue(set(ops.move_src).isdisjoint(ops.move_dst))
                self.assertEqual(len(set(ops.move_dst)), len(ops.move_dst))
                for src, dst in zip(ops.move_src, ops.move_dst, strict=True):
                    origins[dst] = origins[src]
                deltas = dict(zip(ops.inplace_slots, ops.inplace_deltas, strict=True))
                self.assertEqual(len(deltas), len(ops.inplace_slots))
                self.assertTrue(set(deltas).issubset(new_slots))
                for j, slot in enumerate(new_slots):
                    origin = origins[slot]
                    self.assertEqual(old_ids[origin], seq.token_ids[j])
                    self.assertEqual(origin + deltas.get(slot, 0), j)
                scheduler.postprocess(batch, [ord("A") + i], prefill)
                batch, prefill, _ = scheduler.schedule()
                scheduler.postprocess(batch, [0], prefill)
                self.assertEqual(len(seq.block_table), seq.num_blocks)
            scheduler.close_session(seq.seq_id)
            self.assertFalse(scheduler.block_manager.used_block_ids)

    def test_budget_failure_is_explicit(self):
        scheduler, seq = session(block_size=1)
        scheduler.continue_session(seq.seq_id, "x" * 600)
        with self.assertRaisesRegex(RuntimeError, "KV cache"):
            scheduler.schedule()

    def test_multiple_sessions_own_disjoint_blocks(self):
        scheduler, first = session(dialogue_window=1)
        other = StreamingSequence("T", first.manager, first.config)
        scheduler.add_session(other)
        for _ in range(5):
            for seq in (first, other):
                scheduler.continue_session(seq.seq_id, "go")
            batch, prefill, ops = scheduler.schedule()
            self.assertEqual(len(batch), 2)
            self.assertTrue(set(first.block_table).isdisjoint(other.block_table))
            self.assertTrue(set(ops.move_src).isdisjoint(ops.move_dst))
            scheduler.postprocess(batch, [0, 0], prefill)
        for seq in (first, other):
            scheduler.close_session(seq.seq_id)
        self.assertFalse(scheduler.block_manager.used_block_ids)

    def test_invalid_parameters(self):
        for opts in (dict(dialogue_window=0), dict(history_window=-1), dict(initial_padding=-1)):
            with self.assertRaises(ValueError):
                StreamingConfig(**opts)
        with self.assertRaises(ValueError):
            SamplingParams(temperature=-1)
        with self.assertRaises(ValueError):
            SamplingParams(max_tokens=0)
