# Runs inside .venv-typhoon; receives microphone PCM from Photonix.
from pathlib import Path
import json
import sys
import numpy as np
import sherpa_onnx
from thai_commands import parse_thai_command

MODEL = Path(__file__).resolve().parent / 'models' / 'typhoon'

def main():
    rate = int(sys.argv[1])
    pcm = sys.stdin.buffer.read()
    audio = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.0
    if not audio.size:
        raise ValueError('No microphone audio received')
    if rate != 16000:
        n = max(1, round(len(audio) * 16000 / rate))
        audio = np.interp(np.arange(n) * rate / 16000,
                          np.arange(len(audio)), audio).astype(np.float32)
    recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(MODEL / 'encoder.int8.onnx'),
        decoder=str(MODEL / 'decoder.int8.onnx'),
        joiner=str(MODEL / 'joiner.int8.onnx'),
        tokens=str(MODEL / 'tokens.txt'),
        num_threads=2, sample_rate=16000, feature_dim=80,
        decoding_method='greedy_search', model_type='nemo_transducer',
        provider='cpu')
    stream = recognizer.create_stream()
    stream.accept_waveform(16000, audio)
    recognizer.decode_stream(stream)
    text = stream.result.text
    print('TYPHOON_RESULT:' + json.dumps({
        'text': text, 'target': parse_thai_command(text)}, ensure_ascii=True),
        flush=True)

if __name__ == '__main__':
    main()
