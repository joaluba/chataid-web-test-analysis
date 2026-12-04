import json
from pathlib import Path

from my_gemini_API_calls import judge_clarification_requests, propose_clarification_requests

# ----------------- GENERATE MULTIPLE NCR TAKES FOR RELIABILITY ANALYSIS -----------------

# Runs judge_clarification_requests N_TAKES times for each temperature in TEMPERATURES ("decided"
# takes), and propose_clarification_requests N_TAKES times at temperature 0 ("proposal" takes, which
# only ever run at temp=0 — see CLARIFICATION_PROPOSAL_SYSTEM_INSTRUCTION), for every participant in
# DATA_DIR, on the experiment-phase transcript. Output files are named
# gemini_NCR_decided_temp{temp}_take{take}.json / gemini_NCR_proposals_take{take}.json (no temp tag,
# since proposals don't vary by temperature — this also keeps them out of find_ncr_files' "_temp0"/
# "_temp1" tag matching, which is scoped to the decided takes), saved under reliability-analysis/NCR-reliability/,
# and are found by analysis_helpers to compute reliability/accuracy metrics. The human-rated ground
# truth NCR file (<alias>_NCR.json) lives in objective-analysis/ directly, not in this subfolder — it's the
# final data used for objective analysis, not a reliability-measurement take.
#
# Proposals are permissive by design (see CLARIFICATION_PROPOSAL_SYSTEM_INSTRUCTION: "err heavily on
# the side of inclusion") — they're meant to be a superset that a human then filters down. So each
# proposal take is checked against the human-rated ground truth as it's generated: it should always
# include every turn the human flagged, and a miss is printed as a warning.

TEMPERATURES = [0.0, 1.0]
N_TAKES = 10
DATA_DIR = Path("data")
PHASE = "experiment"
RELIABILITY_SUBDIR = Path("reliability-analysis") / "NCR-reliability"
HUMAN_ALIAS = "joa"


def _numbered_transcript(analysis_dir, phase_key):
    tx_path = analysis_dir / f"transcript_{phase_key}.json"
    if not tx_path.exists():
        return None

    segments = json.loads(tx_path.read_text(encoding="utf-8"))
    raw_lines = [f"[{s['timestamp']}] {s['speakerID']}: {s['text']}" for s in segments]
    numbered_transcript = "\n".join(f"[{i}] {line}" for i, line in enumerate(raw_lines))
    return raw_lines, numbered_transcript


def _human_judged_set(participant_dir):
    human_path = participant_dir / "objective-analysis" / f"{HUMAN_ALIAS}_NCR.json"
    if not human_path.exists():
        return None
    data = json.loads(human_path.read_text(encoding="utf-8"))
    cr_lines = data.get(PHASE, {}).get("cr_lines", [])
    return {item["index"] for item in cr_lines}


def _save_take(participant_dir, temperature, take, redo=False):
    temp_tag = str(int(temperature))
    output_path = participant_dir / RELIABILITY_SUBDIR / f"gemini_NCR_decided_temp{temp_tag}_take{take}.json"
    if output_path.exists() and not redo:
        print(f"  ℹ️  Skipping {output_path} (already exists)")
        return

    result = _numbered_transcript(participant_dir / "objective-analysis", PHASE)
    if result is None:
        return
    raw_lines, numbered_transcript = result
    cr_indices = judge_clarification_requests(numbered_transcript, temperature=temperature)
    cr_lines = [{"index": i, "text": raw_lines[i]} for i in sorted(cr_indices) if i < len(raw_lines)]
    save_data = {PHASE: {"cr_lines": cr_lines}}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(save_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  ✓ Saved to {output_path}")


def _save_proposal_take(participant_dir, take, redo=False):
    output_path = participant_dir / RELIABILITY_SUBDIR / f"gemini_NCR_proposals_take{take}.json"
    if output_path.exists() and not redo:
        print(f"  ℹ️  Skipping {output_path} (already exists)")
        return

    result = _numbered_transcript(participant_dir / "objective-analysis", PHASE)
    if result is None:
        return
    raw_lines, numbered_transcript = result
    cr_indices = propose_clarification_requests(numbered_transcript)
    cr_lines = [{"index": i, "text": raw_lines[i]} for i in sorted(cr_indices) if i < len(raw_lines)]
    save_data = {PHASE: {"cr_lines": cr_lines}}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(save_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  ✓ Saved to {output_path}")

    human_set = _human_judged_set(participant_dir)
    if human_set:
        missing = human_set - cr_indices
        if missing:
            print(f"  ⚠️  Proposal take {take} is missing {len(missing)} human-judged turn(s): {sorted(missing)}")


def run_ncr_decided(participant_dir, redo=False):
    for temperature in TEMPERATURES:
        for take in range(1, N_TAKES + 1):
            _save_take(participant_dir, temperature, take, redo=redo)


def run_ncr_proposals(participant_dir, redo=False):
    for take in range(1, N_TAKES + 1):
        _save_proposal_take(participant_dir, take, redo=redo)


if __name__ == "__main__":
    for participant_dir in sorted(DATA_DIR.glob("experiment_*")):
        if not participant_dir.is_dir():
            continue

        print(f"\n{'='*60}")
        print(f"Processing {participant_dir.name}")
        print(f"{'='*60}")

        run_ncr_decided(participant_dir)
        run_ncr_proposals(participant_dir)
