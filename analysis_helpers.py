import json
import re
import string
from itertools import combinations
from pathlib import Path

import jiwer
import numpy as np
from word2number.w2n import american_number_system, word_to_num


# ───── ANALYSIS OF THE TRANSCRIPTS (TEXT NORMALIZATION AND WER COMPUTATION) ─────


NUMBER_WORDS = set(american_number_system.keys())

NORMALIZE_TRANSFORM = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemovePunctuation(),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
    jiwer.ReduceToListOfListOfWords(),
])


def _normalize_numbers(text):
    """Rewrite spelled-out numbers ("twenty", "one point nine") as digits, so they
    compare equal to numerals ("20", "1.9") regardless of which form a transcript uses."""
    tokens = text.replace("-", " ").split()
    out = []
    buffer = []

    def flush():
        if not buffer:
            return
        try:
            out.append(str(word_to_num(" ".join(buffer))))
        except ValueError:
            out.extend(buffer)
        buffer.clear()

    def clean(tok):
        return tok.lower().strip(string.punctuation)

    for i, tok in enumerate(tokens):
        word = clean(tok)
        next_is_number = i + 1 < len(tokens) and clean(tokens[i + 1]) in NUMBER_WORDS
        if word in NUMBER_WORDS or (word == "and" and buffer and next_is_number):
            buffer.append(word)
        else:
            flush()
            out.append(tok)
    flush()

    return " ".join(out)


def _strip_bracketed_artifacts(text):
    """Remove bracketed ASR artifacts like "[music]" or "(inaudible)", including
    their contents, so they don't count as literal words when comparing transcripts."""
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"\(.*?\)", "", text)
    return re.sub(r"\s+", " ", text).strip()


# Filler/backchannel spellings that should compare equal, grouped by canonical form.
# "um" = hesitation sounds; "hmm" = backchannel/acknowledgment sounds. Kept separate
# since they likely signal different things when analysing communication difficulty.
FILLER_GROUPS = {
    "um":  {"um", "umm", "ummm", "uh", "uhh", "uhm", "ehm", "erm", "er"},
    "hmm": {"hmm", "hm", "mhm", "mm", "mmm"},
}

FILLER_CANONICAL = {
    variant: canonical
    for canonical, variants in FILLER_GROUPS.items()
    for variant in variants
}


def _normalize_fillers(text):
    """Rewrite filler/backchannel word variants (e.g. "uh", "ehm") to one canonical
    spelling per group (see FILLER_GROUPS), so they compare equal regardless of
    which spelling a transcript used."""
    tokens = text.split()
    out = [
        FILLER_CANONICAL.get(tok.strip(string.punctuation).lower(), tok)
        for tok in tokens
    ]
    return " ".join(out)


def _process_words(reference, hypothesis, normalize_text):
    if normalize_text:
        return jiwer.process_words(
            reference, hypothesis,
            reference_transform=NORMALIZE_TRANSFORM,
            hypothesis_transform=NORMALIZE_TRANSFORM,
        )
    return jiwer.process_words(reference, hypothesis)


def compute_wer(reference, hypothesis, normalize_text=True):
    return _process_words(reference, hypothesis, normalize_text).wer


def get_text(seg):
    if "text" in seg:
        return seg["text"]
    fallback_key = next((k for k in seg if k.startswith("text")), None)
    if fallback_key:
        print(f"  ⚠️  Schema violation: field is '{fallback_key}' instead of 'text'. Using its content as fallback.")
        return seg[fallback_key]
    raise KeyError(f"No 'text'-like key found in segment: {seg}")


def segments_to_text(segments):
    return " ".join(get_text(seg) for seg in segments)

def find_transcript_files(participant_dir, tag):
    """Find every take file for one transcription method (e.g. "temp0", "temp1",
    "asr", "human") in participant_dir/reliability-analysis/transcript-reliability/, sorted by
    take number. Requires "transcript" in the filename too, defensively, in case this
    ever runs against a directory shared with non-transcript "_temp0"/"_temp1"-tagged
    files (e.g. gemini_NCR_decided_temp0_take*.json)."""
    return sorted(Path(participant_dir).glob(f"reliability-analysis/transcript-reliability/*transcript*_{tag}*.json"))

def load_transcripts(files):
    return [json.loads(Path(f).read_text(encoding="utf-8")) for f in files]

def _wer_stats(pairwise):
    wer_values = [p.wer for p in pairwise]
    return {
        "mean_wer": float(np.mean(wer_values)),
        "median_wer": float(np.median(wer_values)),
        "max_wer": float(np.max(wer_values)),
        "std_wer": float(np.std(wer_values)),
        "word_edits": sum(p.substitutions + p.deletions + p.insertions for p in pairwise),
        "reference_words": sum(p.hits + p.substitutions + p.deletions for p in pairwise),
    }


def pooled_wer(comparisons):
    """Divide total edits by total reference words, using jiwer's empty-reference convention."""
    comparisons = list(comparisons)
    edits = sum(p["word_edits"] for p in comparisons)
    words = sum(p["reference_words"] for p in comparisons)
    return edits / words if words else float(edits)


def analyse_wer_within(files, label, normalize_text=True):
    """Pairwise WER between every take in `files` (repeated takes of a single
    transcription method).

    normalize_text: if True (default), lowercase and strip punctuation/extra
    whitespace before computing WER, so casing/punctuation differences don't
    count as errors.

    Returns None if fewer than 2 transcripts were found, otherwise:
        {
          "mean_wer":   float,
          "median_wer": float,
          "max_wer":    float,
          "std_wer":    float,
        }
    """
    transcripts = load_transcripts(files)
    if len(transcripts) < 2:
        print(f"\n[SKIP] {label}: only {len(transcripts)} transcript(s) found")
        return None

    texts = [segments_to_text(t) for t in transcripts]
    if normalize_text:
        texts = [_strip_bracketed_artifacts(t) for t in texts]
        texts = [_normalize_fillers(t) for t in texts]
        texts = [_normalize_numbers(t) for t in texts]

    pairwise = [
        _process_words(texts[i], texts[j], normalize_text)
        for i, j in combinations(range(len(transcripts)), 2)
    ]
    return _wer_stats(pairwise)


def analyse_wer_across(files_a, files_b, label, normalize_text=True):
    """Pairwise WER between every take in `files_a` and every take in `files_b`
    (e.g. Gemini takes vs ASR takes), as a measure of agreement between two
    transcription methods.

    Returns None if either list has no transcripts, otherwise the same shape
    as analyse_wer_within().
    """
    transcripts_a = load_transcripts(files_a)
    transcripts_b = load_transcripts(files_b)
    if not transcripts_a or not transcripts_b:
        print(f"\n[SKIP] {label}: {len(transcripts_a)} vs {len(transcripts_b)} transcript(s) found")
        return None

    texts_a = [segments_to_text(t) for t in transcripts_a]
    texts_b = [segments_to_text(t) for t in transcripts_b]
    if normalize_text:
        texts_a = [_strip_bracketed_artifacts(t) for t in texts_a]
        texts_b = [_strip_bracketed_artifacts(t) for t in texts_b]
        texts_a = [_normalize_fillers(t) for t in texts_a]
        texts_b = [_normalize_fillers(t) for t in texts_b]
        texts_a = [_normalize_numbers(t) for t in texts_a]
        texts_b = [_normalize_numbers(t) for t in texts_b]

    pairwise = [
        _process_words(ta, tb, normalize_text)
        for ta in texts_a
        for tb in texts_b
    ]
    return _wer_stats(pairwise)


# ──────────────── CLARIFICATION REQUEST (NCR) DATA ──────────────────────


def add_NCR_data(data_json_path: Path, ncr_json_path: Path) -> Path:
    """Merge one clarification-request rating file (e.g. joa_NCR.json or
    gemini_NCR_decided_temp0_take1.json) into a copy of the given experiment_data.json,
    under an added "NCR" key. Saves the result as <data-json-stem>_<ncr-json-stem>.json
    next to ncr_json_path, and returns the path to that new file."""
    data_json_path = Path(data_json_path)
    ncr_json_path = Path(ncr_json_path)

    experiment_data = json.loads(data_json_path.read_text(encoding="utf-8"))
    experiment_data["NCR"] = json.loads(ncr_json_path.read_text(encoding="utf-8"))

    output_path = ncr_json_path.parent / f"{data_json_path.stem}_{ncr_json_path.stem}.json"
    output_path.write_text(json.dumps(experiment_data, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


# ── NCR RELIABILITY & ACCURACY (repeated "decided" takes) ─────────────────────
#
# Distinct from add_NCR_data above: that merges one specific rating file into
# experiment_data. These compare *repeated* takes of the same (temperature)
# condition against each other (reliability) and against the human-rated ground
# truth (accuracy) — see getNCR_gemini.py's gemini_NCR_decided_temp{0,1}_take*.json.


def find_ncr_files(participant_dir, tag):
    """Find every "decided" NCR take file for one temperature condition (e.g. "temp0",
    "temp1") in participant_dir/reliability-analysis/NCR-reliability/, sorted by take number.
    Requires "NCR" in the filename too, defensively, in case this ever runs against a
    directory shared with non-NCR "_temp0"/"_temp1"-tagged files."""
    return sorted(Path(participant_dir).glob(f"reliability-analysis/NCR-reliability/*NCR*_{tag}*.json"))


def find_ncr_proposal_files(participant_dir):
    """Find every "proposal" NCR take file (gemini_NCR_proposals_take*.json) in
    participant_dir/reliability-analysis/NCR-reliability/, sorted by take number. Proposals only
    ever run at temperature=0, so unlike find_ncr_files there's no temperature tag to
    select — and the filename deliberately has no "_temp0" in it, so it can't collide
    with find_ncr_files' tag matching."""
    return sorted(Path(participant_dir).glob("reliability-analysis/NCR-reliability/gemini_NCR_proposals_take*.json"))


def load_ncr_indices(files, phase: str = "experiment") -> list[set[int]]:
    """Load a list of NCR take files, returning one flagged-line-index set per file."""
    indices = []
    for f in files:
        data = json.loads(Path(f).read_text(encoding="utf-8"))
        cr_lines = data.get(phase, {}).get("cr_lines", [])
        indices.append({item["index"] for item in cr_lines})
    return indices


def match_ncr_indices(first: set[int], second: set[int], max_index_shift: int = 1) -> list[tuple[int, int]]:
    """Return a maximum set of one-to-one matches within a transcript index tolerance."""
    first_indices = iter(sorted(first))
    second_indices = iter(sorted(second))
    left = next(first_indices, None)
    right = next(second_indices, None)
    matches = []
    while left is not None and right is not None:
        if left + max_index_shift < right:
            left = next(first_indices, None)
        elif right + max_index_shift < left:
            right = next(second_indices, None)
        else:
            # Pair the earliest compatible indices so later flags remain available.
            matches.append((left, right))
            left = next(first_indices, None)
            right = next(second_indices, None)
    return matches


def count_ncr_matches(first: set[int], second: set[int], max_index_shift: int = 1) -> int:
    """Count one-to-one matches within a transcript index tolerance."""
    return len(match_ncr_indices(first, second, max_index_shift))


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def analyse_ncr_agreement_within(files, label: str, phase: str = "experiment") -> dict | None:
    """Pairwise agreement between every take in `files` (repeated NCR judgments of the
    same transcript, same temperature condition).

    Returns None if fewer than 2 takes were found, otherwise:
        {
          "mean_exact_match": float,  # fraction of pairs that flagged the identical set
          "mean_jaccard":     float,  # mean |intersection|/|union| across pairs (1.0 = identical)
          "median_jaccard":   float,
        }
    """
    index_sets = load_ncr_indices(files, phase)
    if len(index_sets) < 2:
        print(f"\n[SKIP] {label}: only {len(index_sets)} take(s) found")
        return None

    pairs = list(combinations(index_sets, 2))
    exact_matches = sum(first == second for first, second in pairs)
    jaccards = [_jaccard(first, second) for first, second in pairs]
    return {
        "mean_exact_match": exact_matches / len(pairs),
        "mean_jaccard": float(np.mean(jaccards)),
        "median_jaccard": float(np.median(jaccards)),
        "exact_matches": exact_matches,
        "pairs": len(pairs),
        "intersection": sum(len(first & second) for first, second in pairs),
        "union": sum(len(first | second) for first, second in pairs),
    }


def ncr_scores_from_counts(matched: int, predicted: int, reference: int) -> dict:
    # Convention: precision is vacuously 1.0 when nothing was predicted (no false
    # positives possible); recall is vacuously 1.0 when there was nothing to find.
    precision = matched / predicted if predicted else 1.0
    recall = matched / reference if reference else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def analyse_ncr_accuracy(files, human_set: set[int], label: str, phase: str = "experiment") -> dict | None:
    """Precision/recall/F1 of every take in `files` against `human_set` (the
    human-rated ground truth), averaged across takes. The human set defines the
    positive class: precision = how much of what the LLM flagged was a real
    clarification request; recall = how much of what the human flagged the LLM caught.

    Returns None if no takes were found, otherwise:
        {"mean_precision": float, "mean_recall": float, "mean_f1": float}
    """
    index_sets = load_ncr_indices(files, phase)
    if not index_sets:
        print(f"\n[SKIP] {label}: no takes found")
        return None

    matches = [len(s & human_set) for s in index_sets]
    per_take = [ncr_scores_from_counts(n, len(s), len(human_set)) for n, s in zip(matches, index_sets)]
    return {
        "mean_precision": float(np.mean([p["precision"] for p in per_take])),
        "mean_recall": float(np.mean([p["recall"] for p in per_take])),
        "mean_f1": float(np.mean([p["f1"] for p in per_take])),
        "matched": sum(matches),
        "predicted": sum(map(len, index_sets)),
        "reference": len(index_sets) * len(human_set),
    }
