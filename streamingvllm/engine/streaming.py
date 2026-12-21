"""Plan KV movement and key rotation separately, before touching the cache."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


def compute_mrope_positions(
    input_tokens: list[int],
    image_grid_thw_list: list[tuple],
    image_token_id: int,
    spatial_merge_size: int,
):
    """Return [3, tokens] MRoPE positions and the offset for the next text token."""
    import torch

    llm_pos_ids_list = []
    st = 0
    img_idx = 0
    i = 0
    while i < len(input_tokens):
        if input_tokens[i] == image_token_id and img_idx < len(image_grid_thw_list):
            text_len = i - st
            if text_len > 0:
                st_idx = llm_pos_ids_list[-1].max() + 1 if llm_pos_ids_list else 0
                llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

            t, h, w = image_grid_thw_list[img_idx]
            if (
                min(t, h, w, spatial_merge_size) <= 0
                or h % spatial_merge_size
                or w % spatial_merge_size
            ):
                raise ValueError("Invalid image grid or spatial merge size")
            llm_h = h // spatial_merge_size
            llm_w = w // spatial_merge_size
            llm_t = t

            st_idx = llm_pos_ids_list[-1].max() + 1 if llm_pos_ids_list else 0

            t_index = torch.arange(llm_t).view(-1, 1).expand(-1, llm_h * llm_w).flatten()
            h_index = torch.arange(llm_h).view(1, -1, 1).expand(llm_t, -1, llm_w).flatten()
            w_index = torch.arange(llm_w).view(1, 1, -1).expand(llm_t, llm_h, -1).flatten()

            llm_pos_ids_list.append(torch.stack([t_index, h_index, w_index]) + text_len + st_idx)

            num_vis = llm_t * llm_h * llm_w
            if i + num_vis > len(input_tokens) or any(
                token != image_token_id for token in input_tokens[i : i + num_vis]
            ):
                raise ValueError("Image placeholders do not match the grid")
            st = i + num_vis
            i = st
            img_idx += 1
        else:
            i += 1

    if img_idx != len(image_grid_thw_list):
        raise ValueError("Missing image placeholders")
    if st < len(input_tokens):
        text_len = len(input_tokens) - st
        st_idx = llm_pos_ids_list[-1].max() + 1 if llm_pos_ids_list else 0
        llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

    if not llm_pos_ids_list:
        return torch.arange(len(input_tokens)).view(1, -1).expand(3, -1), 0

    positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
    delta = int(positions.max() + 1 - len(input_tokens))
    return positions, delta


@dataclass
class DialogueTurn:
    user_content: str
    assistant_content: str = ""
    user_token_ids: list[int] = field(default_factory=list)
    assistant_token_ids: list[int] = field(default_factory=list)
    start_pos: int = 0
    end_pos: int = 0
    image_grid_thw_list: list[tuple[int, int, int]] = field(default_factory=list)


@dataclass
class StreamingConfig:
    dialogue_window: int = 5
    history_window: int = 512
    history_sink: int = 64
    initial_padding: int = 16
    spec_num_key_groups: int = 6
    spec_start_marker: str = ""
    spec_end_marker: str = ""

    def __post_init__(self):
        for name in (
            "dialogue_window",
            "history_window",
            "history_sink",
            "initial_padding",
            "spec_num_key_groups",
        ):
            value = getattr(self, name)
            minimum = 1 if name in ("dialogue_window", "spec_num_key_groups") else 0
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if bool(self.spec_start_marker) != bool(self.spec_end_marker):
            raise ValueError("Provide both draft markers or neither")


@dataclass
class KVMoveOp:
    old_pos: int
    new_pos: int
    src_slot: int = -1
    dst_slot: int = -1


@dataclass
class KVInplaceOp:
    new_pos: int
    delta: int
    slot: int = -1


@dataclass
class CompactPlan:
    move_ops: list[KVMoveOp] = field(default_factory=list)
    inplace_ops: list[KVInplaceOp] = field(default_factory=list)
    blocks_to_release: list[int] = field(default_factory=list)
    new_blocks_needed: int = 0
    reusable_blocks: list[int] = field(default_factory=list)
    new_history_ids: list[int] = field(default_factory=list)
    new_padding_count: int = 0
    # Batch uniform-delta range: avoids creating O(n) KVInplaceOp objects for reuse region
    uniform_inplace_start: int = -1
    uniform_inplace_count: int = 0
    uniform_inplace_delta: int = 0
    uniform_slots: list[int] = field(default_factory=list)

    @classmethod
    def empty(cls) -> CompactPlan:
        return cls()

    @property
    def needs_compact(self) -> bool:
        return len(self.blocks_to_release) > 0


@dataclass
class StreamingState:
    system_ids: list[int] = field(default_factory=list)
    history_prefix_ids: list[int] = field(default_factory=list)
    history_content_ids: list[int] = field(default_factory=list)
    padding_ids: list[int] = field(default_factory=list)
    padding_count: int = 0
    newline_template_pos: int = -1
    dialogue_turns: deque[DialogueTurn] = field(default_factory=deque)

    def sys_len(self) -> int:
        return len(self.system_ids)

    def hist_len(self) -> int:
        return len(self.history_prefix_ids) + len(self.history_content_ids) + len(self.padding_ids)

    def turns_start(self) -> int:
        return self.sys_len() + self.hist_len()

    def total_tokens(self) -> int:
        t = self.sys_len() + self.hist_len()
        for turn in self.dialogue_turns:
            t += len(turn.user_token_ids) + len(turn.assistant_token_ids)
        return t

    def all_token_ids(self) -> list[int]:
        ids = list(self.system_ids)
        ids.extend(self.history_prefix_ids)
        ids.extend(self.history_content_ids)
        ids.extend(self.padding_ids)
        for turn in self.dialogue_turns:
            ids.extend(turn.user_token_ids)
            ids.extend(turn.assistant_token_ids)
        return ids


class StreamingChatManager:
    def __init__(self, config: StreamingConfig, block_size: int, tokenizer):
        if type(block_size) is not int or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        self.config = config
        self.block_size = block_size
        self.tokenizer = tokenizer
        self.newline_id = tokenizer.encode("\n", add_special_tokens=False)[0]
        self._hist_prefix = tokenizer.encode("<|im_start|>history\n", add_special_tokens=False)
        self._turn_prefix = tokenizer.encode(
            "<|im_end|>\n<|im_start|>user\n", add_special_tokens=False
        )
        self._turn_middle = tokenizer.encode(
            "<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False
        )
        self.eos_id = getattr(tokenizer, "eos_token_id", None)
        # Draft delimiters belong to the caller's tokenizer.
        start, end = config.spec_start_marker, config.spec_end_marker
        self.spec_action_start_ids = (
            tokenizer.encode(start, add_special_tokens=False) if start else []
        )
        self.spec_action_end_ids = tokenizer.encode(end, add_special_tokens=False) if end else []
        self.spec_action_end_space_ids = (
            tokenizer.encode(" " + end, add_special_tokens=False) if end else []
        )
        self.spec_space_id = self._single_token_id(" ")
        self.spec_semicolon_id = self._single_token_id(";")
        self.spec_sep_id = self._single_token_id(" ;")
        self.spec_zero_id = self._single_token_id("0")
        self.spec_num_key_groups = config.spec_num_key_groups

    def _single_token_id(self, text: str) -> int:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return ids[0] if len(ids) == 1 else -1

    def create_state(self, system_content: str) -> StreamingState:
        st = StreamingState()
        sys_text = f"<|im_start|>system\n{system_content}<|im_end|>\n"
        st.system_ids = self.tokenizer.encode(sys_text, add_special_tokens=False)
        st.history_prefix_ids = list(self._hist_prefix)
        st.history_content_ids = []
        st.padding_ids = [self.newline_id] * self.config.initial_padding
        st.padding_count = self.config.initial_padding
        st.newline_template_pos = st.sys_len() + len(st.history_prefix_ids) - 1
        return st

    def add_user_turn(self, state: StreamingState, user_content: str) -> DialogueTurn:
        user_ids = (
            list(self._turn_prefix)
            + self.tokenizer.encode(user_content, add_special_tokens=False)
            + list(self._turn_middle)
        )
        start = state.total_tokens()
        turn = DialogueTurn(
            user_content=user_content,
            user_token_ids=user_ids,
            start_pos=start,
            end_pos=start + len(user_ids),
        )
        state.dialogue_turns.append(turn)
        return turn

    def add_assistant_token(self, state: StreamingState, token_id: int):
        if state.dialogue_turns:
            t = state.dialogue_turns[-1]
            t.assistant_token_ids.append(token_id)
            t.end_pos += 1

    def finalize_turn(self, state: StreamingState):
        if not state.dialogue_turns:
            return
        t = state.dialogue_turns[-1]
        while t.assistant_token_ids and t.assistant_token_ids[-1] == self.eos_id:
            t.assistant_token_ids.pop()
            t.end_pos -= 1
        t.assistant_content = self.tokenizer.decode(t.assistant_token_ids, skip_special_tokens=True)

    def plan_eviction(self, seq, block_table: list[int]) -> CompactPlan:
        """Compact the prefix while keeping the following blocks in their original slots."""
        state = seq.state
        if len(state.dialogue_turns) <= self.config.dialogue_window:
            return CompactPlan.empty()

        oldest = state.dialogue_turns[0]
        new_history, sources = self._plan_history_content(state, oldest)
        # Align the first retained turn with its original offset within a block.
        old_start = oldest.end_pos
        first_full = (old_start + self.block_size - 1) // self.block_size
        history_start = state.sys_len() + len(state.history_prefix_ids)
        before_padding = history_start + len(new_history)
        padding = (old_start - before_padding) % self.block_size
        new_start = before_padding + padding
        cached = min(seq.num_tokens, seq.num_cached_tokens)
        partial = min(first_full * self.block_size, cached) - old_start
        if partial < 0:
            raise ValueError("The evicted turn must have a complete cache")

        # Every destination in the compact prefix has exactly one source.
        prefix = list(range(history_start)) + sources + [state.newline_template_pos] * padding
        moves = [KVMoveOp(src, dst) for dst, src in enumerate(prefix)]
        moves.extend(KVMoveOp(old_start + i, new_start + i) for i in range(partial))
        plan = CompactPlan(
            move_ops=moves,
            blocks_to_release=block_table[:first_full],
            new_blocks_needed=(len(moves) + self.block_size - 1) // self.block_size,
            reusable_blocks=block_table[first_full:],
            new_history_ids=new_history,
            new_padding_count=padding,
        )
        self._plan_rotations(seq, plan, prefix, history_start, old_start, partial, cached)
        return plan

    def _plan_history_content(
        self, state: StreamingState, oldest: DialogueTurn
    ) -> tuple[list[int], list[int]]:
        old_hc_start = state.sys_len() + len(state.history_prefix_ids)
        old_hc = state.history_content_ids
        old_turns_start = state.turns_start()
        asst_start = old_turns_start + len(oldest.user_token_ids)
        asst_ids = oldest.assistant_token_ids
        template = state.newline_template_pos

        ids, sources = [], []
        for i, tid in enumerate(old_hc):
            ids.append(tid)
            sources.append(old_hc_start + i)
        if old_hc and asst_ids:
            ids.append(self.newline_id)
            sources.append(template)
        for i, tid in enumerate(asst_ids):
            ids.append(tid)
            sources.append(asst_start + i)

        limit = self.config.history_window
        if len(ids) > limit:
            sink = min(self.config.history_sink, limit)
            tail = len(ids) - (limit - sink)
            ids = ids[:sink] + ids[tail:]
            sources = sources[:sink] + sources[tail:]
        return ids, sources

    @staticmethod
    def _plan_rotations(seq, plan, prefix, history_start, old_start, partial, cached):
        """Derive key shifts from old absolute positions. Values only move."""

        def old_position(index):
            if seq.cached_mrope is None:
                return index
            return int(seq.cached_mrope[0, index])

        for dst in range(history_start, len(prefix)):
            delta = dst - old_position(prefix[dst])
            if delta:
                plan.inplace_ops.append(KVInplaceOp(dst, delta))

        if old_start == cached:
            return
        new_start = len(prefix)
        text_delta = new_start - old_position(old_start)
        boundary = cached
        image_delta = text_delta
        image_id = getattr(seq, "_image_token_id", -1)
        if image_id >= 0 and any(t.image_grid_thw_list for t in list(seq.state.dialogue_turns)[1:]):
            boundary = seq.token_ids.index(image_id, old_start, cached)
            # Match the image offset used by compute_mrope_positions.
            new_image_start = new_start + boundary - old_start
            image_delta = 2 * new_image_start - old_position(boundary)

        # The surviving suffix shares one shift after its first image.
        uniform_start = old_start + partial
        if boundary < cached:
            uniform_start = max(uniform_start, boundary)
        for src in range(old_start, uniform_start):
            delta = text_delta if src < boundary else image_delta
            if delta:
                plan.inplace_ops.append(KVInplaceOp(new_start + src - old_start, delta))
        if image_delta and uniform_start < cached:
            plan.uniform_inplace_start = new_start + uniform_start - old_start
            plan.uniform_inplace_count = cached - uniform_start
            plan.uniform_inplace_delta = image_delta

    @staticmethod
    def finalize_kv_ops(plan: CompactPlan, old_bt: list[int], new_bt: list[int], block_size: int):
        """Translate logical offsets to physical cache slots after allocation."""

        def slot(pos, table):
            block, offset = divmod(pos, block_size)
            return table[block] * block_size + offset

        for op in plan.move_ops:
            op.src_slot = slot(op.old_pos, old_bt)
            op.dst_slot = slot(op.new_pos, new_bt)
        for op in plan.inplace_ops:
            op.slot = slot(op.new_pos, new_bt)
        start = plan.uniform_inplace_start
        plan.uniform_slots = [
            slot(pos, new_bt) for pos in range(start, start + plan.uniform_inplace_count)
        ]

    def apply_eviction(self, state: StreamingState, plan: CompactPlan):
        if not plan.needs_compact:
            return
        state.dialogue_turns.popleft()
        state.history_content_ids = plan.new_history_ids
        state.padding_ids = [self.newline_id] * plan.new_padding_count
        state.padding_count = plan.new_padding_count

        base = state.turns_start()
        for turn in state.dialogue_turns:
            tl = len(turn.user_token_ids) + len(turn.assistant_token_ids)
            turn.start_pos = base
            turn.end_pos = base + tl
            base += tl
