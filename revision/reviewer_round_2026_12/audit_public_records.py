"""Audit committed public record availability and known cross-file inconsistencies.

This script does not run experiments or certify historical data.
No third-party packages required.
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results"
REV = ROOT / "revision" / "experiments" / "raw_results" / "results.jsonl"

def check():
    out = {"baseline_results_path": str(BASE / "results.jsonl"),
           "followup_results_path": str(REV),
           "followup_records_present": REV.is_file()}
    if (BASE / "results.jsonl").is_file():
        rows = [json.loads(line) for line in (BASE / "results.jsonl").read_text().splitlines() if line.strip()]
        out["baseline_record_count"] = len(rows)
        out["baseline_phase_counts"] = dict(Counter(r.get("phase", "missing") for r in rows))
    if REV.is_file():
        rows = [json.loads(line) for line in REV.read_text().splitlines() if line.strip()]
        out["followup_record_count"] = len(rows)
        out["followup_phase_counts"] = dict(Counter(r.get("phase", "missing") for r in rows))
    stage3 = json.loads((BASE / "stage3_operatingpoint.json").read_text())["phases"]
    gain32 = stage3["gain"]["g32"]
    out["published_4_seed_gain32_dz"] = gain32["paired_std_dk"]["dz"]
    out["published_4_seed_gain32_n"] = gain32["paired_std_dk"]["n"]
    out["softcap_bridge_summary"] = {k: stage3["bridge"][k]["acc"] for k in ("cap3_std_g32", "cap3_dk_g32")}
    out["gain32_summary"] = {k: gain32["acc"][k] for k in ("standard", "dk")}
    out["softcap_gain32_values_identical"] = (
        out["softcap_bridge_summary"]["cap3_std_g32"] == out["gain32_summary"]["standard"] and
        out["softcap_bridge_summary"]["cap3_dk_g32"] == out["gain32_summary"]["dk"])
    out["limitations"] = [
        "Identical summary values do not prove duplicate raw runs; require record IDs and hashes.",
        "Historical Stage-1 per-seed evidence is unavailable in this public branch.",
        "This script audits availability and summary values; it does not verify statistical results."
    ]
    return out

if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
