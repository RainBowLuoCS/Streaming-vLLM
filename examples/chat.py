"""Chat with a local Qwen checkpoint. Pass --image for a visual first turn."""

import argparse
from pathlib import Path

from streamingvllm import SamplingParams, StreamingConfig, StreamingLLM


def load_image(model, path):
    from PIL import Image
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model, local_files_only=True)
    with Image.open(path) as image:
        data = processor.image_processor(images=[image.convert("RGB")], return_tensors="pt")
    return {"pixel_values": data.pixel_values, "image_grid_thw": data.image_grid_thw}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local model directory")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallel size")
    parser.add_argument("--window", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    model = str(args.model.expanduser())
    vision = load_image(model, args.image.expanduser()) if args.image else {}
    params = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens)
    engine = StreamingLLM(
        model,
        streaming_config=StreamingConfig(dialogue_window=args.window, history_window=128),
        tensor_parallel_size=args.tp,
        enforce_eager=True,
        max_num_seqs=1,
        max_model_len=8192,
        max_num_batched_tokens=8192,
    )
    try:
        sid = engine.create_session("Answer briefly in the user's language.", params)
        print("Enter a message, /stats or /quit.")
        while True:
            message = input("\nyou › ").strip()
            if message == "/quit":
                break
            if message == "/stats":
                print(engine.get_stats(sid))
                continue
            if not message:
                continue
            print("bot › ", end="", flush=True)
            for piece in engine.chat(sid, message, stream=True, **vision):
                print(piece.removesuffix(engine.tokenizer.eos_token or ""), end="", flush=True)
            print()
            vision.clear()
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        engine.exit()


if __name__ == "__main__":
    main()
