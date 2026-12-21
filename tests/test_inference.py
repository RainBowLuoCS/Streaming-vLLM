"""CPU checks for sampling, position updates and the public chat API."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

import torch

from examples.cache_walkthrough import CharacterTokenizer
from streamingvllm import SamplingParams, StreamingConfig, StreamingLLM
from streamingvllm.engine.streaming import compute_mrope_positions
from streamingvllm.layers.rotary_embedding import apply_rotary_emb
from streamingvllm.layers.sampler import Sampler


class TestTokenizer(CharacterTokenizer):
    def encode(self, text, **kwargs):
        return super().encode(text.replace("<|image_pad|>", "▣"))


class ScriptedRunner:
    """Return one scripted character and EOS. Keep the actual scheduler and API."""

    def __init__(self, config, *args):
        self.model = SimpleNamespace(visual=True)
        self.positions = []
        self.saw_image = []

    def call(self, name, *args):
        if name == "exit":
            return
        seqs, prefill, ops, vision, positions, timing = args
        if prefill:
            self.positions.append(positions)
            self.saw_image.append(sum(vision["mask"]) if vision else 0)
        return [ord("好") if prefill else 0 for seq in seqs]


def make_engine():
    vision = SimpleNamespace(spatial_merge_size=2, out_hidden_size=4, deepstack_visual_indexes=[])
    args = SimpleNamespace(
        world_size=1,
        model="xxx",
        max_num_seqs=4,
        max_num_batched_tokens=1024,
        eos=0,
        kvcache_block_size=16,
        num_kvcache_blocks=512,
        spec_decode_mode="off",
        enable_spec_decode=False,
        is_multimodal=True,
        hf_config=SimpleNamespace(image_token_id=ord("▣"), vision_config=vision),
    )
    with (
        patch("streamingvllm.engine.streaming_engine.Config", return_value=args),
        patch("streamingvllm.engine.streaming_engine.ModelRunner", ScriptedRunner),
        patch(
            "streamingvllm.engine.streaming_engine.AutoTokenizer.from_pretrained",
            return_value=TestTokenizer(),
        ),
    ):
        return StreamingLLM("xxx", StreamingConfig(dialogue_window=1))


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.engine = make_engine()
        self.addCleanup(self.engine.exit)
        self.sid = self.engine.create_session("S", SamplingParams(temperature=0))

    def test_stream_batch_and_close(self):
        stream = self.engine.chat(self.sid, "one", stream=True)
        self.assertEqual("".join(stream), "好")
        other = self.engine.create_session()
        requests = [{"session_id": i, "message": "two"} for i in (other, self.sid)]
        self.assertEqual(self.engine.chat_batch(requests), ["好", "好"])
        with self.assertRaises(ValueError):
            self.engine.chat_batch(requests * 2)
        text, timing = self.engine.chat(self.sid, "three", return_timing=True)
        self.assertEqual(text, "好")
        self.assertEqual(timing["did_evict"], 1)
        self.assertEqual(self.engine.get_stats(self.sid)["dialogue_turns"], 2)
        self.engine.close_all()
        self.assertEqual(self.engine.get_last_timing(self.sid), {})
        self.engine.exit()

    def test_vision_validation_leaves_session_idle(self):
        with self.assertRaises(ValueError):
            self.engine.chat(self.sid, "test", pixel_values=torch.zeros(4, 8))
        with self.assertRaises(ValueError):
            self.engine.chat(
                self.sid, "test", pixel_values=torch.zeros(4, 8), image_grid_thw=[[1, 4, 4]]
            )
        self.assertEqual(self.engine.chat(self.sid, "retry"), "好")

    def test_mixed_image_eviction_matches_recomputed_positions(self):
        engine, sid = self.engine, self.sid
        seq = engine.sessions[sid]
        image = dict(pixel_values=torch.zeros(16, 8), image_grid_thw=torch.tensor([[1, 4, 4]]))
        for i in range(8):
            before = seq.cached_mrope
            plan = seq.manager.plan_eviction(seq, seq.block_table)
            engine.chat(sid, f"frame {i}", **(image if i % 3 else {}))
            self.assertEqual(engine.model_runner.saw_image[-1], 4 if i % 3 else 0)
            if not plan.needs_compact or before is None:
                continue
            # Reconstruct the mapping for both the copied prefix and the untouched suffix.
            origin = [op.old_pos for op in plan.move_ops]
            origin += list(range(len(plan.blocks_to_release) * seq.block_size, before.size(1)))
            expected = before[:, origin].clone()
            for op in plan.inplace_ops:
                expected[:, op.new_pos] += op.delta
            if plan.uniform_inplace_count:
                expected[:, plan.uniform_inplace_start :] += plan.uniform_inplace_delta
            after = seq.cached_mrope
            if after is None:
                after = torch.arange(len(seq)).expand(3, -1)
            torch.testing.assert_close(expected, after[:, : len(origin)])

    def test_position_grid_and_invalid_placeholders(self):
        ids = [1, 2, 7, 7, 7, 7, 3]
        positions, delta = compute_mrope_positions(ids, [(1, 4, 4)], 7, 2)
        self.assertEqual(positions[:, 2].tolist(), [4, 4, 4])  # First image token
        relative = positions[:, 2:6] - positions[:, 2:3]
        self.assertEqual(relative.tolist(), [[0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 0, 1]])
        self.assertEqual(positions[0, -1].item() + 1, len(ids) + delta)
        with self.assertRaises(ValueError):
            compute_mrope_positions(ids, [(1, 6, 4)], 7, 2)

    def test_delta_rotation(self):
        key = torch.randn(3, 64, generator=torch.Generator().manual_seed(0))
        inv_freq = 10000.0 ** (-torch.arange(32, dtype=torch.float32) / 32)

        def rotate(x, pos):
            phase = pos * inv_freq
            return apply_rotary_emb(x, phase.cos(), phase.sin())

        for old, new in [(15, 3), (0, 100), (9, 9), (97, 112)]:
            torch.testing.assert_close(
                rotate(rotate(key, old), new - old), rotate(key, new), atol=1e-5, rtol=1e-5
            )

    def test_greedy_and_sampling_share_a_batch(self):
        logits = torch.tensor([[-3.0, -2.0, -1.0], [0.0, -torch.inf, -torch.inf]])
        self.assertEqual(Sampler()(logits, torch.tensor([0.0, 1.0])).tolist(), [2, 0])
