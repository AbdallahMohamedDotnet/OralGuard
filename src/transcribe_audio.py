"""Optional local Whisper transcription, separate from the text service."""
import argparse
from pathlib import Path

def transcribe(path: Path, output: Path):
    if path.suffix.lower() not in {'.mp3','.wav'} or not path.is_file() or not path.stat().st_size:
        raise ValueError('Provide a nonempty WAV or MP3 file.')
    import whisper
    import numpy as np
    audio=whisper.load_audio(str(path))
    if not audio.size or np.max(np.abs(audio))<.001:
        raise ValueError('Recording contains no audible signal.')
    text=whisper.load_model('base.en').transcribe(audio,fp16=False)['text'].strip()
    if not text:
        raise ValueError('No speech recognized.')
    with output.open('x',encoding='utf8') as f:
        f.write(text)
    print('Review the saved transcript before using it.')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('audio',type=Path)
    parser.add_argument('output',type=Path)
    try:
        args=parser.parse_args()
        transcribe(args.audio,args.output)
    except Exception as err:
        parser.error(f'Transcription failed: {err}')
