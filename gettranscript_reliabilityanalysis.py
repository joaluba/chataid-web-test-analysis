import json
from pathlib import Path

from my_gemini_API_calls import transcribe_gemini
from my_asr_API_calls import diarize_audio, transcribe_qwen

# ----------------- GENERATE MULTIPLE TRANSCRIPT TAKES FOR RELIABILITY ANALYSIS -----------------

# Runs gettranscript N_TAKES times for each temperature in TEMPERATURES (Gemini) and once with
# pyannote+Qwen ASR, saving the results, for every participant in DATA_DIR. The output files are
# named transcript_experiment_temp{temp}_take{take}.json / transcript_experiment_asr_take{take}.json,
# saved under reliability-analysis/transcript-reliability/ (alongside the human-rated ground truth transcripts),
# and are found by analysis_helpers.find_transcript_files() to compute reliability metrics.

TEMPERATURES = [0, 1.0]
N_TAKES = 5
DATA_DIR = Path("data")
TARGET_FILES = ["transcript_experiment.wav"]
RELIABILITY_SUBDIR = Path("reliability-analysis") / "transcript-reliability"


def _save_take(participant_dir, target_file, suffix, transcribe_fn, redo=False):
    audio_path = participant_dir / target_file
    if not audio_path.exists():
        return
    output_path = participant_dir / RELIABILITY_SUBDIR / target_file.replace(".wav", f"_{suffix}.json")
    if output_path.exists() and not redo:
        print(f"  ℹ️  Skipping {output_path} (already exists)")
        return
    print(f"\nTranscribing {audio_path}  suffix={suffix}")
    segments = transcribe_fn(audio_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(segments, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  ✓ Saved to {output_path}")


def run_transcriptions_gemini(participant_dir, redo=False):
    for temp in TEMPERATURES:
        temp_tag = str(int(temp))
        for take in range(1, N_TAKES + 1):
            suffix = f"temp{temp_tag}_take{take}"
            for target_file in TARGET_FILES:
                _save_take(participant_dir, target_file, suffix, lambda p: transcribe_gemini(p, temperature=temp), redo=redo)


def run_transcriptions_asr(participant_dir, redo=False):
    for take in range(1, N_TAKES + 1):
        suffix = f"asr_take{take}"
        for target_file in TARGET_FILES:
            _save_take(participant_dir, target_file, suffix, lambda p: transcribe_qwen(diarize_audio(str(p)), str(p)), redo=redo)


if __name__ == "__main__":
    for participant_dir in sorted(DATA_DIR.glob("experiment_*")):
        if not participant_dir.is_dir():
            continue

        print(f"\n{'='*60}")
        print(f"Processing {participant_dir.name}")
        print(f"{'='*60}")

        run_transcriptions_gemini(participant_dir, redo=False)
        # run_transcriptions_asr(participant_dir, redo=False)
