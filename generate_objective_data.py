"""Prepare objective experiment data and refresh the two participant CSVs."""

import argparse
import json
import re
import tkinter as tk
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from getNCR_gemini import PHASES, PROPOSALS_FILENAME, build_ncr_proposals
from humanrate_ICS import GROUND_TRUTH, RatingApp, output_filename
from humanrate_NCR import NCRApp, ncr_only_filename
from my_gemini_API_calls import transcribe_gemini

DATA_DIR = Path(__file__).parent / "data"
RESULTS_CSV = Path(__file__).parent / "all_objective_data.csv"
QUESTIONNAIRE_CSV = Path(__file__).parent / "all_questionnaire_data.csv"
QUESTIONNAIRE_STRUCTURE = Path(__file__).parent / "questionnaire_structure.json"
OBJECTIVE_SUBDIR = Path("analysis/objective-metrics")
RAW_DATA_FILENAME = "experiment_data.json"
OUTPUT_FILENAME = "experiment_data_objective.json"
PHASE_KEYS = tuple(key for key, _ in PHASES)
TRANSCRIPT_NAMES = {phase: f"transcript_{phase}.json" for phase in PHASE_KEYS}
PHASE_PREFIXES = {"training": "train", "experiment": "exp"}
PARTICIPANT_FIELDS = (
    "alias", "age", "gender", "isNativeSpeaker", "hearingStatus", "isListeningExpert", "usingHeadphones",
)
REVERSED_QUESTIONNAIRE_ITEMS = {"understandEffort", "stressful", "noiseDifficulty", "askRepeat"}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        staged.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        staged.replace(path)


def reuse_saved_file(target: Path, *sources: Path) -> bool:
    """Keep the selected file or copy the first available saved result."""
    if target.is_file():
        return True
    for source in sources:
        if source.is_file():
            write_json(target, read_json(source))
            print(f"Reused {source} as {target.name}.")
            return True
    return False


def prepare_transcripts(participant: Path, objective: Path) -> None:
    for name in TRANSCRIPT_NAMES.values():
        target = objective / name
        if reuse_saved_file(
            target, participant / "objective-analysis" / name, participant / "analysis" / name
        ):
            continue
        audio = participant / Path(name).with_suffix(".wav")
        if not audio.is_file():
            print(f"Missing recording: {audio}")
            continue
        print(f"Transcribing {audio} with Gemini at temperature 0.")
        write_json(target, transcribe_gemini(audio, temperature=0.0))


def open_rater(app, *args, **kwargs) -> None:
    root = tk.Tk()
    app(root, *args, **kwargs)
    root.mainloop()


def assemble_objective_data(participant: Path, alias: str) -> Path | None:
    objective = participant / OBJECTIVE_SUBDIR
    transcripts = {phase: objective / name for phase, name in TRANSCRIPT_NAMES.items()}
    ncr_path = objective / ncr_only_filename(alias, with_proposals=True)
    ics_path = objective / output_filename(alias)
    missing = [path.name for path in (*transcripts.values(), ncr_path, ics_path) if not path.is_file()]
    if missing:
        print(f"{participant.name} is incomplete. Missing: {', '.join(missing)}")
        return None

    experiment = read_json(participant / RAW_DATA_FILENAME)
    ratings = read_json(ncr_path)
    manual = read_json(ics_path)["analysis"]
    analysis = experiment.setdefault("analysis", {})
    analysis["rater_alias"] = alias
    analysis["transcript_paths"] = {
        phase: path.relative_to(participant).as_posix() for phase, path in transcripts.items()
    }
    for phase in PHASE_KEYS:
        scores_key = f"{phase}_userinput_scores"
        scores = manual[scores_key]
        turns = ratings[phase]["cr_lines"]
        analysis[scores_key] = scores
        analysis[f"{phase}_score_total"] = sum(scores.values())
        analysis[f"clarification_turns_{phase}"] = turns
        analysis[f"clarification_requests_{phase}"] = len(turns)

    output = objective / OUTPUT_FILENAME
    if not output.is_file() or read_json(output) != experiment:
        write_json(output, experiment)
    print(f"Objective data ready: {output}")
    return output


def generate_objective_data(participants: list[Path], alias: str) -> int:
    ncr_filename = ncr_only_filename(alias, with_proposals=True)
    ics_filename = output_filename(alias)
    completed = 0

    for participant in participants:
        print(f"\nProcessing {participant.name}")
        objective = participant / OBJECTIVE_SUBDIR
        existing = participant / "objective-analysis"
        older = participant / "analysis"
        prepare_transcripts(participant, objective)
        if not reuse_saved_file(objective / ncr_filename, existing / ncr_filename, older / ncr_filename):
            if all((objective / name).is_file() for name in TRANSCRIPT_NAMES.values()):
                proposals = objective / PROPOSALS_FILENAME
                if not reuse_saved_file(proposals, existing / proposals.name, older / proposals.name):
                    print(f"Generating clarification suggestions for {participant.name}.")
                    write_json(proposals, build_ncr_proposals(objective))
                print("Opening assisted NCR review.")
                open_rater(
                    NCRApp, alias, with_proposals=True, participants=[participant], analysis_subdir=OBJECTIVE_SUBDIR,
                )
        if not reuse_saved_file(
            objective / ics_filename, existing / ics_filename, older / ics_filename, participant / ics_filename
        ):
            print("Opening manual ICS scoring.")
            participant_data = read_json(participant / RAW_DATA_FILENAME)
            open_rater(
                RatingApp, alias, participants=[(participant, participant_data)], analysis_subdir=OBJECTIVE_SUBDIR,
            )

        if assemble_objective_data(participant, alias) is not None:
            completed += 1
    print(f"Objective data ready for {completed}/{len(participants)} participant(s).")
    return completed


def participant_metadata(folder_name: str, experiment: dict) -> dict:
    participant = experiment.get("participant", {})
    metadata = experiment.get("metadata", {})
    return {
        "participant_folder": folder_name,
        "exportId": experiment.get("exportId"),
        **{field: participant.get(field) for field in PARTICIPANT_FIELDS},
        "appVersion": metadata.get("appVersion"),
        "timestamp": metadata.get("timestamp"),
    }


def snr_condition(version: str | None):
    match = re.search(r"\bSNR\s*=\s*([+-]?\d+(?:\.\d+)?)", version or "")
    return pd.to_numeric(match[1]) if match else None


def participant_result(folder_name: str, experiment: dict) -> dict:
    analysis = experiment.get("analysis", {})
    row = participant_metadata(folder_name, experiment)
    for phase, prefix in PHASE_PREFIXES.items():
        questions = GROUND_TRUTH[phase]
        n_items = len(questions)
        answers = experiment.get(f"{phase}_userinput", {})
        scores = analysis.get(f"{phase}_userinput_scores", {})
        row.update({f"{prefix}_ans_{question}": answers.get(question) for question in questions})
        row.update({f"{prefix}_score_{question}": scores.get(question) for question in questions})
        complete_scores = len(scores) == n_items and scores.keys() == answers.keys()
        row[f"{prefix}_pct_correct"] = 100 * sum(scores.values()) / n_items if complete_scores else None

        turns = analysis.get(f"clarification_turns_{phase}")
        count = analysis.get(f"clarification_requests_{phase}")
        row[f"{prefix}_repetition_requests"] = count
        row[f"{prefix}_repetition_examples"] = (
            [turn["text"] for turn in sorted(turns, key=lambda turn: turn["index"])]
            if turns is not None else None
        )
        row[f"{prefix}_repetition_requests_per_item"] = count / n_items if count is not None else None

    row["SNR_condition"] = snr_condition(row["appVersion"])
    return row


def completed_exports(data_dir: Path):
    for folder in sorted(data_dir.glob("experiment_*")):
        source = folder / OBJECTIVE_SUBDIR / OUTPUT_FILENAME
        if source.is_file():
            yield folder.name, read_json(source)


def collect_objective_results(data_dir: Path) -> pd.DataFrame:
    """Build the existing CSV layout from one completed export per participant folder."""
    rows = [participant_result(name, experiment) for name, experiment in completed_exports(data_dir)]
    template = participant_result("", {})
    return pd.DataFrame(rows, columns=list(template))


def collect_questionnaire_results(data_dir: Path) -> pd.DataFrame:
    """Keep the original questionnaire column order and reverse-scoring convention."""
    question_columns = {
        question["id"]: f"{category['id']}_{question['id']}"
        for category in read_json(QUESTIONNAIRE_STRUCTURE)
        for question in category["questions"]
    }
    rows = []
    extra_columns = {}
    for name, experiment in completed_exports(data_dir):
        row = participant_metadata(name, experiment)
        responses = {
            **experiment.get("training_questionnaire", {}),
            **experiment.get("experiment_questionnaire", {}),
        }
        for question, score in responses.items():
            column = question_columns.get(question, f"unknown_{question}")
            if question not in question_columns:
                extra_columns[column] = None
            row[column] = 8 - score if score is not None and question in REVERSED_QUESTIONNAIRE_ITEMS else score
        row["SNR_condition"] = snr_condition(row["appVersion"])
        rows.append(row)

    columns = [*participant_metadata("", {}), *question_columns.values(), *extra_columns, "SNR_condition"]
    return pd.DataFrame(rows, columns=columns)


def print_condition_summary(results: pd.DataFrame) -> None:
    if results.empty:
        return
    training = results[["train_pct_correct", "train_repetition_requests"]].set_axis(
        ["ics_percent", "ncr"], axis=1
    ).assign(condition="Training (no noise)")
    experiment = results[["exp_pct_correct", "exp_repetition_requests"]].set_axis(
        ["ics_percent", "ncr"], axis=1
    ).assign(condition=results["SNR_condition"].map(
        lambda value: f"Experiment ({value:+g} dB)" if pd.notna(value) else "Experiment (SNR unavailable)"
    ))
    observations = pd.concat([training, experiment], ignore_index=True)
    observations["ics_percent"] = pd.to_numeric(observations["ics_percent"])
    observations["ncr"] = pd.to_numeric(observations["ncr"])
    summary = observations.groupby("condition", sort=False).agg(
        participants=("condition", "size"),
        scores_available=("ics_percent", "count"),
        mean_ics_percent=("ics_percent", "mean"),
        ratings_available=("ncr", "count"),
        mean_ncr=("ncr", "mean"),
    )
    print(summary.round(2).to_string())


def write_results_csv(results: pd.DataFrame, output: Path) -> None:
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / output.name
        results.to_csv(staged, index=False)
        staged.replace(output)
    print(f"Saved {len(results)} participant(s) to {output}")


def refresh_objective_results(data_dir: Path, output: Path) -> pd.DataFrame:
    results = collect_objective_results(data_dir)
    write_results_csv(results, output)
    print_condition_summary(results)
    return results


def refresh_results() -> None:
    refresh_objective_results(DATA_DIR, RESULTS_CSV)
    write_results_csv(collect_questionnaire_results(DATA_DIR), QUESTIONNAIRE_CSV)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alias", default="joa", help="Rater alias for assisted NCR and manual ICS (default: joa).")
    parser.add_argument("--summary-only", action="store_true", help="Refresh both CSVs from completed participant files.")
    parser.add_argument("participants", nargs="*", help="Participant folder names under data/ (default: all).")
    args = parser.parse_args()
    if args.summary_only:
        if args.participants:
            parser.error("--summary-only refreshes all completed participant files.")
        refresh_results()
        return 0
    if not re.fullmatch(r"[\w-]+", args.alias):
        parser.error("Use a rater alias with letters, digits, underscores, or hyphens.")

    folders = {
        folder.name: folder for folder in sorted(DATA_DIR.glob("experiment_*"))
        if (folder / RAW_DATA_FILENAME).is_file()
    }
    names = list(dict.fromkeys(args.participants)) if args.participants else list(folders)
    unknown = [name for name in names if name not in folders]
    if unknown:
        parser.error(f"No participant export found for: {', '.join(unknown)}")
    if not names:
        parser.error(f"No participant exports found in {DATA_DIR}")

    completed = generate_objective_data([folders[name] for name in names], args.alias)
    refresh_results()
    return 0 if completed == len(names) else 1


if __name__ == "__main__":
    raise SystemExit(main())
