"""Play a scripted adventure through the streaming scheduler. No weights required."""

import argparse
from types import SimpleNamespace

from streamingvllm import SamplingParams, StreamingConfig
from streamingvllm.engine.streaming import StreamingChatManager
from streamingvllm.engine.streaming_scheduler import StreamingScheduler
from streamingvllm.engine.streaming_sequence import StreamingSequence

STORY = [
    ("Pick up the key", "key"),
    ("Cross the bridge", "bridge"),
    ("Light the torch", "torch"),
    ("Open the gate", "gate"),
    ("Read the map", "map"),
    ("Find the exit", "exit"),
]


class CharacterTokenizer:
    """One Unicode code point per token so all lengths can be checked by hand."""

    eos_token_id = 0

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids if i != self.eos_token_id)


def play(window=2, history=12, block_size=16):
    config = StreamingConfig(
        dialogue_window=window, history_window=history, history_sink=3, initial_padding=0
    )
    tokenizer = CharacterTokenizer()
    manager = StreamingChatManager(config, block_size, tokenizer)
    budgets = SimpleNamespace(
        max_num_seqs=1,
        max_num_batched_tokens=1024,
        eos=tokenizer.eos_token_id,
        kvcache_block_size=block_size,
        num_kvcache_blocks=1024,
        spec_decode_mode="off",
    )
    scheduler = StreamingScheduler(budgets, config)
    seq = StreamingSequence("Explore.", manager, config, SamplingParams())
    scheduler.add_session(seq)
    print("turn  reply     kept  reused  moved  rotated  history")
    for turn, (message, reply) in enumerate(STORY, 1):
        scheduler.continue_session(seq.seq_id, message)
        plan = seq.pending_plan
        # The only stand-in for model inference is this scripted token stream.
        for token in tokenizer.encode(reply) + [tokenizer.eos_token_id]:
            batch, prefill, ops = scheduler.schedule()
            if prefill:
                moved = len(ops.move_src)
                rotated = len(ops.inplace_slots)
            scheduler.postprocess(batch, [token], prefill)
        memory = tokenizer.decode(seq.state.history_content_ids).replace("\n", "|")
        print(
            f"{turn:>4}  {reply:<8}  {len(seq.state.dialogue_turns):>4}  "
            f"{len(plan.reusable_blocks):>6}  {moved:>5}  {rotated:>7}  {memory or '-'}"
        )
    scheduler.close_session(seq.seq_id)
    print(f"live blocks after close = {len(scheduler.block_manager.used_block_ids)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=int, default=2)
    parser.add_argument("--history", type=int, default=12)
    parser.add_argument("--block-size", type=int, default=16)
    play(**vars(parser.parse_args()))
