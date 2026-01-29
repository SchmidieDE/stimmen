"""Pre-download models so they're cached and ready."""
from huggingface_hub import snapshot_download

print("Downloading nvidia/personaplex-7b-v1 ...")
snapshot_download("nvidia/personaplex-7b-v1")

print("Downloading Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice ...")
snapshot_download("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")

print("Done! All models cached.")
