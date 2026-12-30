"""Reporting-only corrections. No policy, tensor, learner or model imports."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import cache_audit as audit


ALIASES = {
    "never_cached_client_invitations": "unknown_at_decision_invitations",
    "never_cached_client_acceptances": "unknown_at_decision_acceptances",
    "cache_age_rounds_mean": "candidate/computation_round_age/mean",
}
AGE_CONVENTION = {
    "weighting": "known-representation client-round observations, not unique clients",
    "missing": "unknown-cache observations excluded, never assigned age zero; empty samples have count=0 and null statistics",
    "computation_round_age": "decision round minus representation computation round",
    "receipt_round_age": "decision round minus accepted receipt round",
    "global_aggregation_version_age": "accepted-nonempty-round aggregation count at decision minus that at computation; logical updates, not guaranteed numerical changes",
    "populations": {"candidate": "known members of candidate_ids at decision", "selected": "known members of selected at decision"},
}


def round_details(t, before, candidates, selected, accepted, versions, cached=True):
    """Only read already-known metadata and post-feedback outcomes; consume no RNG."""
    if not cached:
        return None
    return {
        "unknown_at_decision_invitations": sum(c not in before for c in selected),
        "unknown_at_decision_acceptances": sum(c not in before for c in accepted),
        "age_convention": AGE_CONVENTION,
        "age_statistics": {pop: {clock: audit.distribution(
            audit.ages(t, before[c], versions)[clock] for c in members if c in before)
            for clock in ("computation_round_age", "receipt_round_age", "global_aggregation_version_age")}
            for pop, members in (("candidate", candidates), ("selected", selected))},
    }


def corrected_summary(records, client_ids, cached):
    """Derive all cohorts from individual records, preserving missing baseline data."""
    clients = set(client_ids)
    feasible, candidate, invited, accepted = set(), set(), set(), set()
    cache, versions, version = {}, {}, 0
    samples = {p: {a: [] for a in ("computation_round_age", "receipt_round_age", "global_aggregation_version_age")}
               for p in ("candidate", "selected")}
    unknown_invited = unknown_accepted = 0
    for r in records:
        t = r["round"]
        versions[t] = version
        feasible.update(r["independently_feasible_ids"])
        candidate.update(r["candidate_ids"])
        invited.update(r["selected"])
        accepted.update(r["accepted"])
        if cached:
            before = audit.before_cache(cache, r)
            detail = round_details(t, before, r["candidate_ids"], r["selected"], r["accepted"], versions)
            if "cache_reporting" in r and r["cache_reporting"] != detail:
                raise ValueError("round corrected cache reporting differs from reconstructed metadata")
            unknown_invited += detail["unknown_at_decision_invitations"]
            unknown_accepted += detail["unknown_at_decision_acceptances"]
            for pop, members in (("candidate", r["candidate_ids"]), ("selected", r["selected"])):
                for c in members:
                    if c in before:
                        ages = audit.ages(t, before[c], versions)
                        for clock in samples[pop]:
                            samples[pop][clock].append(ages[clock])
            cache = audit.after_cache(cache, r)
        version += bool(r["accepted"])
    final_uncached = clients - set(cache)
    counts = {
        "cache_final_entries": len(cache) if cached else None,
        "unknown_at_decision_invitations": unknown_invited if cached else None,
        "unknown_at_decision_acceptances": unknown_accepted if cached else None,
        "final_never_cached_clients": len(final_uncached) if cached else None,
        "final_never_cached_clients_invitations": sum(c in final_uncached for r in records for c in r["selected"]) if cached else None,
        "final_never_cached_clients_acceptances": sum(c in final_uncached for r in records for c in r["accepted"]) if cached else None,
        "age_statistics": {p: {clock: audit.distribution(v) for clock, v in values.items()} for p, values in samples.items()} if cached else None,
        "age_convention": AGE_CONVENTION if cached else None,
        "legacy_aliases": ALIASES,
    }
    for old, new in ALIASES.items():
        counts[old] = counts[new] if new in counts else (audit.distribution(samples["candidate"]["computation_round_age"])["mean"] if cached else None)
    cohorts = {
        "never_independently_feasible": clients - feasible,
        "ever_feasible_never_candidate": feasible - candidate,
        "ever_candidate_never_invited": candidate - invited,
        "invited_never_accepted": invited - accepted,
        "ever_feasible_never_cached": feasible - set(cache) if cached else None,
    }
    return {"cache_summary": counts, "eligibility_context": {
        k: {"count": len(v), "client_ids": sorted(v)} if v is not None else None for k, v in cohorts.items()},
        "reporting_conventions": {
            "cohorts": "final-horizon unique-client sets; not mutually exclusive; uncached is not synonymous with scheduler-starved",
            "eligibility_jain": "Jain of C_i/E_i over clients with common update-only E_i>0; zero-E clients excluded; raw Jain includes all configured clients",
            "unknown_counters": "invitation/acceptance events without a prior received representation at that decision, NOT events in the finally uncached cohort",
        }}


def extract(root, output, audit_root):
    """NEW derived report only. Verify historical seals; never amend old files."""
    root, output, audit_root = Path(root), Path(output), Path(audit_root)
    if output.exists() or any(p.resolve() == output.resolve() or p.resolve() in output.resolve().parents
                              or output.resolve() in p.resolve().parents for p in (root, audit_root)):
        raise ValueError("choose a fresh derived directory outside historical inputs")
    originals = {str(p): audit.tree_hashes(p) for p in (root, audit_root)}
    seal = audit.read(audit_root / "audit_manifest.json")
    for name, expected in seal["output_hashes"].items():
        audit.require(audit.sha(audit_root / name) == expected, "historical audit hash mismatch")
    manifest, _, _, runs, _ = audit.verify(root)
    entries = []
    for x in runs:
        corrected = corrected_summary(x["records"], x["summary"]["native_summary"]["accepted_counts"], x["spec"]["arm"] == "abc_cached")
        old = x["summary"].get("cache_summary", {})
        for alias in ALIASES:
            audit.require(audit.optional_equal(old.get(alias), corrected["cache_summary"][alias]), "legacy alias reconstruction disagrees")
        entries.append({"run": x["spec"], **corrected})
    provenance = {"historical_root": str(root), "historical_manifest_sha256": audit.sha(root / "manifest.json"),
                  "historical_identity_sha256": manifest["identity_sha256"], "audit_root": str(audit_root),
                  "audit_manifest_sha256": audit.sha(audit_root / "audit_manifest.json"),
                  "reporter_sha256": audit.sha(Path(__file__)), "input_hashes": originals}
    audit.require(originals == {str(p): audit.tree_hashes(p) for p in (root, audit_root)}, "historical input changed during extraction")
    output.mkdir(parents=True, exist_ok=False)
    audit.write_json(output / "corrected_reporting.json", {"provenance": provenance, "runs": entries})
    lines = ["# Reporting-only historical correction", "", "Original summaries, decisions and audit remain unchanged. No new policy replay or statistical analysis.",
             "", "Legacy never_cached fields are aliases for unknown-at-decision events, not final cohorts. Age weighting is known-representation client-round observations; unknown age is missing, not zero.",
             "", "|Task|Unknown invitations|Unknown acceptances|Finally uncached clients|Their invitations|Their acceptances|", "|---|---:|---:|---:|---:|---:|"]
    for e in entries:
        if e["run"]["arm"] == "abc_cached":
            c = e["cache_summary"]
            lines.append("|" + e["run"]["task"] + "|" + "|".join(str(c[k]) for k in (
                "unknown_at_decision_invitations", "unknown_at_decision_acceptances", "final_never_cached_clients",
                "final_never_cached_clients_invitations", "final_never_cached_clients_acceptances")) + "|")
    lines += ["", "Full age distributions, exact cohort IDs, missing conventions and provenance: corrected_reporting.json."]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    audit.write_json(output / "manifest.json", {"provenance": provenance,
        "output_hashes": {n: audit.sha(output / n) for n in ("corrected_reporting.json", "report.md")}})
    return {"output": str(output), "verified_runs": len(entries), "historical_files_unchanged": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=audit.DEFAULT)
    parser.add_argument("--audit", type=Path, default=Path("outputs/coverage-audits/abc-information-p29004-v1-audit-v3"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(extract(args.root, args.output, args.audit), indent=2))


if __name__ == "__main__":
    main()
