
"""End-to-end demo: preprocessing -> translation -> reconstruction."""

import argparse
import asyncio
from pathlib import Path
import re
import json

from translation_pipeline import (
    OllamaTranslator,
    run_preprocessing_pipeline,
    save_document,
    translate_chunks,
)

class SimpleWhitespaceTokenizer:
    """Lightweight tokenizer for pipeline integration testing only."""

    def encode(self, text: str):
        return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)

    def decode(self, token_ids):
        return " ".join(token_ids)
    
def save_chunks(chunks, input_path: Path):
    output_dir = Path("output/chunks")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{input_path.stem}_chunks.json"

    chunk_data = []

    for chunk in chunks:
        chunk_data.append({
            "chunkId": chunk.chunkId,
            "unitIndex": chunk.unitIndex,
            "documentId": chunk.documentId,
            "srcText": chunk.srcText,
            "precedingContext": chunk.precedingContext,
            "followingContext": chunk.followingContext,
        })

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(chunk_data, file, ensure_ascii=False, indent=4)

    print(f"      Chunks saved to: {output_path.resolve()}")

async def run_demo(
    input_path: Path,
    output_path: Path,
    target_language: str,
    max_tokens: int,
):
    # Check whether the input file exists
    if not input_path.exists():
        raise FileNotFoundError(f"Input document not found: {input_path}")

    print(f"\nInput document: {input_path}")

    # STAGE 1: Preprocessing and chunking
    print("\n[1/3] Running preprocessing and chunking...")

    queue = await run_preprocessing_pipeline(
        file_path=str(input_path),
        document_id=input_path.stem,
        max_tokens=max_tokens,
        target_language=target_language,
        tokenizer=SimpleWhitespaceTokenizer(),
    )

    # Retrieve all chunks from the queue
    chunks = []

    while not queue.empty():
        chunk = await queue.get()
        chunks.append(chunk)
        queue.task_done()

    if not chunks:
        raise RuntimeError("No chunks were generated.")

    print(f"      Generated {len(chunks)} chunks.")

    save_chunks(chunks, input_path)

    # STAGE 2: translation
    print("\n[2/3] Translating chunks using Translator...")

    translator = OllamaTranslator(model_name="gemma3:4b")
    
    translations = translate_chunks(
        chunks=chunks,
        translator=translator,
    )

    print(f"      Translated {len(translations)} chunks.")

    # STAGE 3: Document reconstruction
    print("\n[3/3] Reconstructing the translated document...")

    saved_path = save_document(
        translations=translations,
        output_path=output_path,
    )

    print("\nDemo completed successfully!")
    print(f"Total chunks : {len(chunks)}")
    print(f"Translator   : {translator.model_name}")
    print(f"Output file  : {saved_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description="Run the complete translation pipeline."
    )

    parser.add_argument(
        "input_file",
        nargs="?",
        type=Path,
        default=Path("legal-3.txt"),
        help="Input English text file.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output translated document path. Defaults to output/<input_filename>_translated.txt.",
    )

    parser.add_argument(
        "--target-language",
        default="hin_Deva",
        help="Target language code.",
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum token budget per chunk.",
    )

    args = parser.parse_args()

    if args.output is None:
        args.output = (
            Path("output") /
            f"{args.input_file.stem}_translated{args.input_file.suffix}"
        )
    asyncio.run(
        run_demo(
            input_path=args.input_file,
            output_path=args.output,
            target_language=args.target_language,
            max_tokens=args.max_tokens,
        )
    )


if __name__ == "__main__":
    main()
