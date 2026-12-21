from __future__ import annotations

import atexit
import time

import torch
import torch.multiprocessing as mp
from transformers import AutoTokenizer

from streamingvllm.config import Config
from streamingvllm.engine.model_runner import ModelRunner
from streamingvllm.engine.streaming import (
    StreamingChatManager,
    StreamingConfig,
    compute_mrope_positions,
)
from streamingvllm.engine.streaming_scheduler import StreamingScheduler
from streamingvllm.engine.streaming_sequence import StreamingSequence
from streamingvllm.sampling_params import SamplingParams

SPEC_TIMING_DEFAULTS = (
    "normal_graph_replays",
    "spec_graph_replays",
    "eager_forwards",
    "spec_attempts",
    "spec_accepts",
    "spec_rejects",
    "spec_skips",
    "spec_space_attempts",
    "spec_space_accepts",
    "spec_semicolon_attempts",
    "spec_semicolon_accepts",
    "spec_z_zero_attempts",
    "spec_z_zero_accepts",
    "spec_empty_key_group_attempts",
    "spec_empty_key_group_accepts",
    "spec_action_start_seq_attempts",
    "spec_action_start_seq_accepts",
    "spec_action_start_seq_token_accepts",
    "spec_action_start_seq_full_accepts",
    "spec_action_start_seq_partial_accepts",
    "spec_action_end_seq_attempts",
    "spec_action_end_seq_accepts",
    "spec_action_end_seq_token_accepts",
    "spec_action_end_seq_full_accepts",
    "spec_action_end_seq_partial_accepts",
    "fallback_no_draft",
    "fallback_near_max_tokens",
    "fallback_kv_slot_insufficient",
    "fallback_unsupported_shape",
    "fallback_state_uncertain",
)


class StreamingLLMEngine:
    def __init__(self, model: str, streaming_config: StreamingConfig | None = None, **kwargs):
        config = Config(model, **kwargs)
        self.streaming_config = streaming_config or StreamingConfig()
        if config.enable_spec_decode and not self.streaming_config.spec_start_marker:
            raise ValueError("Set spec_start_marker and spec_end_marker for speculative decoding")

        self.ps, self.events = [], []
        ctx = mp.get_context("spawn")
        for i in range(1, config.world_size):
            event = ctx.Event()
            p = ctx.Process(target=ModelRunner, args=(config, i, event))
            p.start()
            self.ps.append(p)
            self.events.append(event)

        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id

        self.chat_manager = StreamingChatManager(
            self.streaming_config, config.kvcache_block_size, self.tokenizer
        )
        self.scheduler = StreamingScheduler(config, self.streaming_config)
        self.config = config
        self.sessions: dict[int, StreamingSequence] = {}
        self._last_timing: dict[int, dict] = {}

        # VL detection
        self.is_vl = config.is_multimodal and hasattr(self.model_runner.model, "visual")
        if self.is_vl:
            hf = config.hf_config
            self.image_token_id = getattr(hf, "image_token_id", None)
            self.vision_config = getattr(hf, "vision_config", None)
            self.spatial_merge_size = (
                self.vision_config.spatial_merge_size if self.vision_config else 2
            )

        atexit.register(self.exit)

    def exit(self):
        if not hasattr(self, "model_runner"):
            return
        atexit.unregister(self.exit)
        self.close_all()
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    # ---- Session management ----

    def create_session(
        self, system_prompt="You are a helpful assistant.", sampling_params=None
    ) -> int:
        seq = StreamingSequence(
            system_prompt,
            self.chat_manager,
            self.streaming_config,
            sampling_params or SamplingParams(),
        )
        self.sessions[seq.seq_id] = seq
        self.scheduler.add_session(seq)

        if self.is_vl:
            seq._image_token_id = self.image_token_id
            seq._spatial_merge_size = self.spatial_merge_size

        # hybrid (Qwen3.5): allocate a GDN state slot for this session
        if getattr(self.config, "is_hybrid", False):
            self.model_runner.call("gdn_alloc", seq.seq_id)

        return seq.seq_id

    def close_session(self, sid):
        if sid in self.sessions:
            # free GDN slot
            if getattr(self.config, "is_hybrid", False):
                self.model_runner.call("gdn_free", sid)
            self.scheduler.close_session(sid)
            del self.sessions[sid]
            self._last_timing.pop(sid, None)

    def close_all(self):
        for sid in list(self.sessions):
            self.close_session(sid)

    # ---- Vision message building ----

    def _prepare_message(self, message, pixel_values, image_grid_thw):
        if pixel_values is None and image_grid_thw is None:
            return message, None
        if not self.is_vl or pixel_values is None or image_grid_thw is None:
            raise ValueError(
                "A vision model, pixel_values and image_grid_thw are required together"
            )
        grid = torch.as_tensor(image_grid_thw, dtype=torch.long, device="cpu")
        if grid.ndim != 2 or grid.size(0) == 0 or grid.size(1) != 3:
            raise ValueError("image_grid_thw must have shape [images, 3]")
        merge = self.spatial_merge_size
        parts = [message]
        for t, h, w in grid.tolist():
            if min(t, h, w) <= 0 or h % merge or w % merge:
                raise ValueError("Image grid must be positive and divisible by the merge size")
            n = t * (h // merge) * (w // merge)
            parts.append(f"<|vision_start|>{'<|image_pad|>' * n}<|vision_end|>")
        if pixel_values.size(0) != grid.prod(dim=1).sum().item():
            raise ValueError("Patch count does not match image_grid_thw")
        return "\n".join(parts), {"pixel_values": pixel_values, "image_grid_thw": grid}

    def _enqueue(self, session_id, prepared, timing=None):
        message, vision = prepared
        seq = self.scheduler.continue_session(session_id, message, _timing=timing)
        if seq is None:
            raise ValueError(f"Unknown or busy session {session_id}")
        if vision:
            seq._pending_vision = vision
            seq.current_turn.image_grid_thw_list = [
                tuple(g) for g in vision["image_grid_thw"].tolist()
            ]
        return seq

    def chat(
        self,
        session_id,
        message,
        stream=False,
        pixel_values=None,
        image_grid_thw=None,
        return_timing=False,
    ):
        """Return a reply, a (reply, timing) pair or an iterator over text chunks."""
        chat_timing = {} if return_timing or stream else None
        prepared = self._prepare_message(message, pixel_values, image_grid_thw)
        seq = self._enqueue(session_id, prepared, chat_timing)
        if stream:
            return self._stream(seq, chat_timing)
        if return_timing:
            return self._generate_with_timing(seq, _chat_timing=chat_timing)
        return self._generate(seq)

    def chat_batch(self, requests):
        """Generate one turn per distinct, idle session in input order."""
        requests = list(requests)
        ids = [req["session_id"] for req in requests]
        if len(set(ids)) != len(ids) or any(sid not in self.scheduler.idle for sid in ids):
            raise ValueError("Each request needs a distinct idle session")
        prepared = [
            self._prepare_message(
                req["message"], req.get("pixel_values"), req.get("image_grid_thw")
            )
            for req in requests
        ]
        active = [self._enqueue(sid, item) for sid, item in zip(ids, prepared)]
        while any(not s.is_idle and not s.is_finished for s in active):
            self._step()
        return [
            self.tokenizer.decode(s.completion_token_ids, skip_special_tokens=False) for s in active
        ]

    # ---- Generation helpers ----

    def _generate(self, seq):
        while not seq.is_idle and not seq.is_finished:
            self._step()
        return self.tokenizer.decode(seq.completion_token_ids, skip_special_tokens=False)

    def _timed_steps(self, seq, timing):
        for stage in ("prefill", "decode"):
            timing[f"{stage}_ms"] = 0.0
            timing[f"{stage}_steps"] = 0
            timing[f"{stage}_tokens"] = 0
        while not seq.is_idle and not seq.is_finished:
            start = time.perf_counter()
            prefill, count = self._step(_timing=timing)
            stage = "prefill" if prefill else "decode"
            timing[f"{stage}_ms"] += (time.perf_counter() - start) * 1000
            timing[f"{stage}_steps"] += 1
            timing[f"{stage}_tokens"] += count
            yield seq.completion_token_ids
        timing["model_ms"] = timing["prefill_ms"] + timing["decode_ms"]
        self._finalize_timing(timing)
        if seq.seq_id in self.sessions:
            self._last_timing[seq.seq_id] = timing

    def _generate_with_timing(self, seq, _chat_timing):
        for _ in self._timed_steps(seq, _chat_timing):
            pass
        start = time.perf_counter()
        text = self.tokenizer.decode(seq.completion_token_ids, skip_special_tokens=False)
        _chat_timing["tokenizer_decode_ms"] = (time.perf_counter() - start) * 1000
        return text, dict(_chat_timing)

    def _stream(self, seq, timing):
        # One UTF-8 character may span several tokens.
        emitted = 0
        for ids in self._timed_steps(seq, timing):
            text = self.tokenizer.decode(ids, skip_special_tokens=False)
            if not seq.is_idle:
                text = text.rstrip("\ufffd")
            if len(text) > emitted:
                yield text[emitted:]
                emitted = len(text)

    # ---- Core step ----
    def _bump_timing(self, timing, key, value=1):
        if timing is not None:
            timing[key] = timing.get(key, 0) + value

    def _record_spec_fallbacks(self, seqs, timing):
        if timing is None or self.config.spec_decode_mode != "graph2":
            return
        for seq in seqs:
            if getattr(seq, "spec_scheduled", False):
                continue
            reason = getattr(seq, "spec_skip_reason", None)
            if reason:
                self._bump_timing(timing, "spec_skips")
                self._bump_timing(timing, f"fallback_{reason}")

    def _merge_timing_stats(self, timing, stats):
        if timing is None or not stats:
            return
        for k, v in stats.items():
            timing[k] = timing.get(k, 0) + v

    def _finalize_timing(self, timing):
        for key in SPEC_TIMING_DEFAULTS:
            timing.setdefault(key, 0)
        attempts = timing.get("spec_attempts", 0)
        accepts = timing.get("spec_accepts", 0)
        decode_steps = timing.get("decode_steps", 0)
        decode_tokens = timing.get("decode_tokens", 0)
        timing["spec_accept_rate"] = accepts / attempts if attempts else 0.0
        timing["tokens_per_step"] = decode_tokens / decode_steps if decode_steps else 0.0

    def _step(self, _timing=None):
        t0 = time.perf_counter()
        seqs, is_prefill, kv_ops = self.scheduler.schedule()
        if _timing is not None:
            _timing["schedule_ms"] = (
                _timing.get("schedule_ms", 0.0) + (time.perf_counter() - t0) * 1000
            )

        if not seqs:
            raise RuntimeError("No scheduled tokens for an active session")
        total_scheduled = sum(s.num_scheduled_tokens for s in seqs)
        if not is_prefill:
            self._record_spec_fallbacks(seqs, _timing)

        vision_data = None
        mrope_positions = None

        if is_prefill and self.is_vl:
            t0 = time.perf_counter()
            vision_data = self._prepare_vision_data(seqs)
            if _timing is not None:
                _timing["vision_data_ms"] = (
                    _timing.get("vision_data_ms", 0.0) + (time.perf_counter() - t0) * 1000
                )

            t0 = time.perf_counter()
            mrope_positions = self._compute_batch_mrope(seqs)
            if _timing is not None:
                _timing["mrope_ms"] = (
                    _timing.get("mrope_ms", 0.0) + (time.perf_counter() - t0) * 1000
                )

        t0 = time.perf_counter()
        runner_result = self.model_runner.call(
            "run_streaming",
            seqs,
            is_prefill,
            kv_ops,
            vision_data,
            mrope_positions,
            _timing is not None,
        )
        if isinstance(runner_result, tuple):
            tids, runner_stats = runner_result
        else:
            tids, runner_stats = runner_result, {}
        self._merge_timing_stats(_timing, runner_stats)
        if _timing is not None:
            key = "model_forward_pf_ms" if is_prefill else "model_forward_dc_ms"
            _timing[key] = _timing.get(key, 0.0) + (time.perf_counter() - t0) * 1000

        appended_start = time.perf_counter()
        appended, post_stats = self.scheduler.postprocess(seqs, tids, is_prefill)
        self._merge_timing_stats(_timing, post_stats)
        if _timing is not None:
            _timing["postprocess_ms"] = (
                _timing.get("postprocess_ms", 0.0) + (time.perf_counter() - appended_start) * 1000
            )

        return is_prefill, total_scheduled if is_prefill else appended

    # ---- Vision data preparation ----

    def _prepare_vision_data(self, seqs):
        """
        Prepare raw vision data (pixel_values, masks, cached embeddings) for model_runner.
        Strictly distinguishes between new image tokens and orphaned old image tokens.
        """
        new_pv, new_thw = [], []

        for seq in seqs:
            v = getattr(seq, "_pending_vision", None)
            if v and v.get("pixel_values") is not None:
                new_pv.append(v["pixel_values"])
                thw = v["image_grid_thw"]
                new_thw.append(
                    thw if isinstance(thw, torch.Tensor) else torch.tensor(thw, dtype=torch.int32)
                )
                seq._pending_vision = None

        mask_list = []
        all_cached_main = []
        all_cached_ds = {}
        cache_ops = []

        for seq in seqs:
            start = seq.num_cached_tokens
            end = start + seq.num_scheduled_tokens
            seq_tokens = seq[start:end]

            current_turn_start = seq.current_turn.start_pos if seq.current_turn else float("inf")

            i = 0
            while i < len(seq_tokens):
                if seq_tokens[i] == self.image_token_id:
                    span_start = i
                    while i < len(seq_tokens) and seq_tokens[i] == self.image_token_id:
                        i += 1
                    span_len = i - span_start
                    abs_start = start + span_start
                    abs_end = start + i

                    cached_main, cached_ds = seq.get_vision_embeds_for_range(abs_start, abs_end)
                    is_new_turn_token = abs_start >= current_turn_start

                    if cached_main is not None:
                        all_cached_main.append(cached_main)
                        if cached_ds:
                            for level, d in enumerate(cached_ds):
                                all_cached_ds.setdefault(level, []).append(d)
                        mask_list.extend([True] * span_len)

                    elif is_new_turn_token:
                        mask_list.extend([True] * span_len)
                        cache_ops.append(
                            {
                                "seq": seq,
                                "abs_start": abs_start,
                                "abs_end": abs_end,
                                "length": span_len,
                                "is_new": True,
                            }
                        )

                    else:
                        mask_list.extend([False] * span_len)
                else:
                    mask_list.append(False)
                    i += 1

        has_new = len(new_pv) > 0
        has_cached = len(all_cached_main) > 0

        if not has_new and not has_cached:
            return None

        ds_num = (
            len(getattr(self.vision_config, "deepstack_visual_indexes", []))
            if self.vision_config
            else 0
        )
        ds_indices = (
            list(getattr(self.vision_config, "deepstack_visual_indexes", []))
            if ds_num > 0
            else None
        )
        visual_dim = self.vision_config.out_hidden_size * (1 + ds_num) if self.vision_config else 0

        return {
            "pixel_values": torch.cat(new_pv, dim=0) if new_pv else None,
            "image_grid_thw": torch.cat(new_thw, dim=0) if new_thw else None,
            "image_token_id": self.image_token_id,
            "mask": mask_list,
            "cached_main_embeds": torch.cat(all_cached_main, dim=0) if all_cached_main else None,
            "cached_ds_embeds": {k: torch.cat(v, dim=0) for k, v in all_cached_ds.items()}
            if all_cached_ds
            else None,
            "deepstack_indices": ds_indices,
            "visual_dim": visual_dim,
            "_cache_ops": cache_ops,
        }

    def _compute_batch_mrope(self, seqs):
        """Slice each scheduled chunk from the complete multimodal layout."""
        parts = []
        for seq in seqs:
            start = seq.num_cached_tokens
            end = start + seq.num_scheduled_tokens
            grids = [grid for turn in seq.state.dialogue_turns for grid in turn.image_grid_thw_list]
            positions, seq.mrope_position_delta = compute_mrope_positions(
                seq.token_ids, grids, self.image_token_id, self.spatial_merge_size
            )
            parts.append(positions[:, start:end])
        return torch.cat(parts, dim=1) if parts else None

    def get_stats(self, sid):
        if sid not in self.sessions:
            return {}
        seq = self.sessions[sid]
        st = seq.state
        return dict(
            session_id=sid,
            total_tokens=st.total_tokens(),
            cached_tokens=seq.num_cached_tokens,
            system_tokens=st.sys_len(),
            history_tokens=len(st.history_content_ids),
            padding_tokens=st.padding_count,
            dialogue_turns=len(st.dialogue_turns),
            blocks=len(seq.block_table),
            vision_cache_entries=len(seq.vision_cache),
        )

    def get_last_timing(self, sid):
        return dict(self._last_timing.get(sid, {}))


class StreamingLLM(StreamingLLMEngine):
    pass
