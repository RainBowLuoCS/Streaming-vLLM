# Streaming-vLLM

An unofficial, simplified implementation of the streaming inference engine described in [Gamer](https://arxiv.org/abs/2611.18397). This unoptimized version is for educational use only.

## Key Features

- 🚀 **Streaming Sessions** - Start a session once, then send new observations as they arrive. Read each reply token by token without resending the full conversation.
- 👁️ **Multimodal Input** - Send screenshots and text to Qwen3-VL/Qwen3.5/Dense/MOE in the same session. Track changes across game frames or generate live video commentary.
- ⚡ **KV Cache Reuse** - As older turns leave the context window, the scheduler reuses blocks from recent turns. Delta RoPE updates key positions in place.
- 📖 **CPU Walkthrough** - Trace six turns of cache updates without a GPU or model weights.

## Installation

```bash
python -m pip install --no-build-isolation -e ".[gpu,vision]"
```

Run this command from the repository root with Python 3.10–3.12 and CUDA-enabled PyTorch. For the [CPU walkthrough](#cpu-walkthrough), skip installation.

### Docker Setup

On a Linux host with NVIDIA Container Toolkit, start the [Docker image](https://hub.docker.com/layers/verlai/verl/vllm012.latest/images/sha256-9576682f85ca36f4ef719efccc5a5deb4d0b6f66f06fc14f43fdfed0749fbf5d) from the repository root. Run the installation command above inside the container.

```bash
docker run --rm -it --gpus all --shm-size=8g \
  -v "$PWD:/repo" -w /repo verlai/verl:vllm020.latest bash
```

## Quick Start

### CPU Walkthrough

Run the [six-turn example](examples/cache_walkthrough.py) from the repository root. It uses scripted replies and the real scheduler with only the Python standard library.

```bash
python -m examples.cache_walkthrough
```

By turn 4, the first turn has left the window, but the reply `key` remains in history. Watch block **09** as its logical position changes.

![On turn 4, the scheduler rebuilds the prefix, reuses blocks 09 through 18, and prefills 74 new tokens. Block 09 stays in place as its logical start shifts from 144 to 80.](assets/kv-cache.gif)

The `gate` row shows the plan for turn 4. The scheduler reuses **10 blocks** and schedules **80 KV moves** and **179 key rotations**.

<details>
<summary><strong>Inference architecture and source code</strong></summary>

![The CPU tracks session state and schedules cache operations. The GPU updates the cache, runs the model, and samples tokens. Each token returns to the session and the output stream.](assets/architecture.png)

[Session](streamingvllm/engine/streaming_engine.py) → [Eviction plan](streamingvllm/engine/streaming.py) → [Scheduler](streamingvllm/engine/streaming_scheduler.py) → [Model runner](streamingvllm/engine/model_runner.py) → [Delta RoPE](streamingvllm/layers/streaming_rope.py)

</details>

### Multimodal Chat

Download Qwen3-VL and run the [chat example](examples/chat.py). Replace `xxx` with an image path or omit `--image xxx` for text only. For a single GPU, use `--tp 1`.

```bash
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir ./weights/qwen3-vl
python -m examples.chat --model ./weights/qwen3-vl --image xxx --tp 2
```

<details>
<summary><strong>Python API · Send consecutive frames to one session</strong></summary>

Replace the two image paths with your own frames. Run the script from the repository root.

```python
from examples.chat import load_image
from streamingvllm import SamplingParams, StreamingConfig, StreamingLLM


def main():
    model = "./weights/qwen3-vl"
    llm = StreamingLLM(
        model,
        streaming_config=StreamingConfig(
            dialogue_window=20, history_window=0, initial_padding=8
        ),
        tensor_parallel_size=2,
        enforce_eager=False,
    )
    try:
        sid = llm.create_session(
            "Describe each frame in one sentence.",
            SamplingParams(temperature=0, max_tokens=30),
        )
        for path in ["xxx/01.png", "xxx/02.png"]:
            image = load_image(model, path)
            for chunk in llm.chat(sid, "What changed?", stream=True, **image):
                print(chunk, end="", flush=True)
            print()
    finally:
        llm.exit()


if __name__ == "__main__":
    main()
```

`dialogue_window` sets how many complete turns to keep. Setting `history_window=0` disables excerpts from earlier replies. The MRoPE image offset differs from Transformers 4.57.6. See the [position tests](tests/test_inference.py).

</details>

## Reference Benchmarks

These figures come from the original project. They have not been reproduced with this educational implementation.

### Real-Time Action Prediction in Games

The original evaluation fed high-resolution screenshots to Qwen3-VL-8B fine-tuned for GUI actions. It used eight NVIDIA GPUs with tensor parallelism set to 8.

| Engine | Turns | Throughput (tokens/s) | Interaction |
| :--- | ---: | ---: | :--- |
| Native vLLM | 20 | ~15 | Stuttering after 10 turns as prefill repeats |
| **Streaming-vLLM** | **100+** | **~120** | **Smooth interaction at 24 Hz** |

The two runs used different conversation lengths.

### LiveCC-3K Sports Commentary

Each cell reports the row model’s win rate (%) against the column model, as judged by GPT-4o. A dash indicates an unreported result.

| Model | Qwen3-VL-vLLM | LLaVA | GPT-4o | Gemini-1.5-Pro | LiveCC | LiveCC-Instruct |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| LiveCC-Instruct | — | 41.50 | **40.06** | 39.73 | — | — |
| **Qwen3-VL · Streaming-vLLM** | **50.44** | **43.77** | 35.28 | **42.95** | **49.65** | **44.83** |
| Qwen3-VL · Native vLLM | — | 43.54 | 35.25 | 42.89 | 49.47 | 44.89 |

[Cache tests](tests/test_cache.py) · [Multimodal and inference tests](tests/test_inference.py)

## License

Original contributions to this repository use the [MIT + NO CLAUDE License](LICENSE) (MITNC-1.0). Upstream code retains its [MIT license and copyright notice](LICENSE-MIT).
