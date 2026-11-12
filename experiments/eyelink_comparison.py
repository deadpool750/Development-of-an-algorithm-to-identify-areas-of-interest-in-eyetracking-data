"""Compare I-DT fixations exported by this project against published EyeLink events.

Put this file and eyelink_reference_fixations.csv in your project root.
First generate the project's fixation files, e.g.: python -m src.pipeline
Then:
    python eyelink_comparison.py --participant 01
    python eyelink_comparison.py --all

Reference CSV is extracted from the original article's supplementary
1-s2.0-S000169182300118X-mmc2.xlsx (fixations sheet).

IMPORTANT: Reference events have no start/end timestamps. We compare per-trial
counts, duration distributions, and participant summaries; we do NOT claim
one-to-one event matching, precision, recall, F1, or detection accuracy.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Brak pliku: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def normalize_stimulus(value: object) -> str:
    return str(value if value is not None else "").strip().replace("′", "'").replace("’", "'").lower()


def extract_grouped(rows: list[dict], column: str, participant: int | None = None) -> dict[int, list[dict]]:
    groups = defaultdict(list)
    for r in rows:
        if participant is not None and int(r["PARTICIPANT_ID"]) != participant:
            continue
        groups[int(r["TRIAL_INDEX"])].append(r)
    return dict(groups)


def as_number(value: object) -> float:
    return float(value)


def make_plot(per_trial: list[dict], output_dir: Path, participant_id: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib nie jest zainstalowany — raport CSV został zapisany bez wykresu.")
        return
    ref = [r["N_EYELINK"] for r in per_trial]
    idt = [r["N_IDT"] for r in per_trial]
    plt.figure(figsize=(7, 6))
    plt.scatter(ref, idt, alpha=0.7)
    maximum = max([1] + ref + idt)
    plt.plot([0, maximum], [0, maximum], linestyle="--")
    plt.xlabel("Liczba fiksacji: EyeLink")
    plt.ylabel("Liczba fiksacji: I-DT")
    plt.title(f"Uczestnik {participant_id}: liczba fiksacji na trial")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plot_path = output_dir / f"{participant_id}_counts_scatter.png"
    plt.savefig(plot_path, dpi=160)
    plt.close()
    print(f"Zapisano wykres: {plot_path}")

    plt.figure(figsize=(12, 4))
    plt.bar([r["TRIAL_INDEX"] for r in per_trial], [r["DIFF_IDT_MINUS_EYELINK"] for r in per_trial])
    plt.axhline(0, linestyle="--")
    plt.xlabel("TRIAL_INDEX")
    plt.ylabel("I-DT - EyeLink (liczba fiksacji)")
    plt.title(f"Uczestnik {participant_id}: różnica dla poszczególnych triali")
    plt.tight_layout()
    plot_path = output_dir / f"{participant_id}_counts_difference.png"
    plt.savefig(plot_path, dpi=160)
    plt.close()
    print(f"Zapisano wykres: {plot_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Porównanie detekcji I-DT z EyeLink Data Viewer")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--participant", default="01", help="Numer uczestnika, np. 01")
    source.add_argument("--all", action="store_true", help="Wszyscy uczestnicy z wygenerowanymi CSV")
    parser.add_argument("--reference", type=Path, default=ROOT / "eyelink_reference_fixations.csv")
    parser.add_argument("--fixations-root", type=Path, default=ROOT / "output")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output" / "eyelink_comparison")
    args = parser.parse_args()

    ref_rows = read_csv(args.reference)
    for needed in ("PARTICIPANT_ID", "TRIAL_INDEX", "CURRENT_FIX_DURATION", "CURRENT_FIX_X", "CURRENT_FIX_Y"):
        if not ref_rows or needed not in ref_rows[0]:
            parser.error(f"Nieprawidłowy plik referencyjny (brak kolumny: {needed})")

    if args.all:
        available = sorted(args.fixations_root.glob("[0-9][0-9]/[0-9][0-9]_fixations.csv"))
        participants = [int(p.parent.name) for p in available]
    else:
        participants = [int(args.participant)]
    if not participants:
        parser.error("Nie znaleziono plików wynikowych *_fixations.csv; uruchom najpierw pipeline.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    trial_report = []
    for participant in participants:
        participant_id = f"{participant:02d}"
        fixation_file = args.fixations_root / participant_id / f"{participant_id}_fixations.csv"
        if not fixation_file.exists():
            print(f"Pominięto {participant_id}: brak {fixation_file}")
            continue
        idt_rows = read_csv(fixation_file)
        if idt_rows:
            for needed in ("TRIAL_INDEX", "DURATION_MS", "FIXATION_X", "FIXATION_Y"):
                if needed not in idt_rows[0]:
                    raise ValueError(f"{fixation_file}: brak wymaganej kolumny {needed}")
        ref_trial = extract_grouped(ref_rows, "TRIAL_INDEX", participant)
        idt_trial = extract_grouped(idt_rows, "TRIAL_INDEX")
        trial_ids = sorted(set(ref_trial) | set(idt_trial))
        if not ref_trial:
            print(f"Pominięto {participant_id}: brak danych w publikacji")
            continue
        report = []
        mismatches = 0
        for trial in trial_ids:
            ref = ref_trial.get(trial, [])
            idt = idt_trial.get(trial, [])
            rdur = [as_number(v["CURRENT_FIX_DURATION"]) for v in ref]
            idur = [as_number(v["DURATION_MS"]) for v in idt]
            ref_stimulus = ref[0].get("STIMULUS", "") if ref else ""
            idt_stimulus = idt[0].get("TrialTextShown", "") if idt else ""
            stimulus_match = (normalize_stimulus(ref_stimulus) == normalize_stimulus(idt_stimulus)) if ref and idt else False
            if ref and idt and not stimulus_match:
                mismatches += 1
            row = {
                "PARTICIPANT_ID": participant_id,
                "TRIAL_INDEX": trial,
                "STIMULUS_EYELINK": ref_stimulus,
                "STIMULUS_IDT": idt_stimulus,
                "STIMULUS_MATCH": stimulus_match,
                "N_EYELINK": len(ref),
                "N_IDT": len(idt),
                "DIFF_IDT_MINUS_EYELINK": len(idt) - len(ref),
                "MEDIAN_DURATION_EYELINK_MS": median(rdur) if rdur else "",
                "MEDIAN_DURATION_IDT_MS": median(idur) if idur else "",
                "N_EYELINK_UNDER_100MS": sum(t < 100 for t in rdur),
            }
            report.append(row)
            trial_report.append(row)

        ref_durs = [float(r["CURRENT_FIX_DURATION"]) for rows in ref_trial.values() for r in rows]
        idt_durs = [float(r["DURATION_MS"]) for rows in idt_trial.values() for r in rows]
        nref, nidt = len(ref_durs), len(idt_durs)
        comparable = [r for r in report if r["N_EYELINK"] and r["N_IDT"]]
        summary = {
            "PARTICIPANT_ID": participant_id,
            "N_TRIALS_EYELINK": len(ref_trial),
            "N_TRIALS_IDT": len(idt_trial),
            "N_EYELINK": nref,
            "N_IDT": nidt,
            "DELTA_N": nidt - nref,
            "DELTA_N_PERCENT_VS_EYELINK": round(100*(nidt/nref - 1), 3) if nref else "",
            "MEDIAN_DURATION_EYELINK_MS": median(ref_durs),
            "MEDIAN_DURATION_IDT_MS": median(idt_durs) if idt_durs else "",
            "N_TRIALS_IDT_MORE": sum(r["DIFF_IDT_MINUS_EYELINK"] > 0 for r in report),
            "N_TRIALS_EQUAL": sum(r["DIFF_IDT_MINUS_EYELINK"] == 0 for r in report),
            "N_TRIALS_IDT_LESS": sum(r["DIFF_IDT_MINUS_EYELINK"] < 0 for r in report),
            "MEAN_ABSOLUTE_COUNT_DIFF_PER_TRIAL": round(mean(abs(r["DIFF_IDT_MINUS_EYELINK"]) for r in report), 3),
            "STIMULUS_MISMATCHES": mismatches,
        }
        summaries.append(summary)
        print(f"\nUczestnik {participant_id}: EyeLink={nref}, I-DT={nidt} "
              f"(różnica={nidt-nref:+d}, {summary['DELTA_N_PERCENT_VS_EYELINK']}%).")
        print(f"Mediana czasu fiksacji: EyeLink={summary['MEDIAN_DURATION_EYELINK_MS']} ms, "
              f"I-DT={summary['MEDIAN_DURATION_IDT_MS']} ms")
        if mismatches:
            print(f"UWAGA: {mismatches} triali ma różne etykiety bodźców!")
        if not args.all:
            make_plot(report, args.output_dir, participant_id)

    if not summaries:
        parser.error("Nie udało się porównać żadnego uczestnika.")
    columns_trial = list(trial_report[0])
    columns_summary = list(summaries[0])
    path_trial = args.output_dir / "eyelink_vs_idt_per_trial.csv"
    path_summary = args.output_dir / "eyelink_vs_idt_summary.csv"
    write_csv(path_trial, trial_report, columns_trial)
    write_csv(path_summary, summaries, columns_summary)
    print(f"Zapisano: {path_trial}\nZapisano: {path_summary}")
    print("Uwaga: bez czasów rozpoczęcia fiksacji w EyeLink nie można obliczyć precyzji/czułości detekcji pojedynczych zdarzeń.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
