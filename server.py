import io
import torch
import soundfile as sf
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel, AutoProcessor

app = FastAPI(title="Stimmen API")

# Lazy-loaded models
personaplex_model = None
personaplex_tokenizer = None
tts_model = None
tts_processor = None

PERSONAPLEX_ID = "nvidia/Llama-3.1-Nemotron-Nano-8B-v1"  # personaplex-7b-v1 redirects here; adjust if needed
TTS_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"


def get_personaplex():
    global personaplex_model, personaplex_tokenizer
    if personaplex_model is None:
        print("Loading PersonaPlex model...")
        personaplex_tokenizer = AutoTokenizer.from_pretrained(
            "nvidia/personaplex-7b-v1", trust_remote_code=True
        )
        personaplex_model = AutoModelForCausalLM.from_pretrained(
            "nvidia/personaplex-7b-v1",
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
    return personaplex_model, personaplex_tokenizer


def get_tts():
    global tts_model, tts_processor
    if tts_model is None:
        print("Loading Qwen TTS model...")
        tts_processor = AutoProcessor.from_pretrained(TTS_ID, trust_remote_code=True)
        tts_model = AutoModel.from_pretrained(
            TTS_ID,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
    return tts_model, tts_processor


# --- PersonaPlex ---

class PersonaRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 512


@app.post("/persona")
def persona_generate(req: PersonaRequest):
    model, tokenizer = get_personaplex()
    inputs = tokenizer(req.prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=req.max_new_tokens)
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    return {"text": text}


# --- TTS ---

class TTSRequest(BaseModel):
    text: str
    voice_prompt: str | None = None


@app.post("/tts")
def tts_generate(req: TTSRequest):
    model, processor = get_tts()
    inputs = processor(text=req.text, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        output = model.generate(**inputs)
    audio = output.cpu().numpy().squeeze()
    buf = io.BytesIO()
    sf.write(buf, audio, samplerate=24000, format="WAV")
    buf.seek(0)
    return StreamingResponse(buf, media_type="audio/wav")


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
