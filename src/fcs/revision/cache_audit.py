"""Artifact-only cache audit. Never imports training, policy or model modules.

Writes only to a new --output directory; does not replay scheduling or scores.
All strata below are fixed before calculation: horizon thirds, recorded dropout
tiers and dyadic candidate-opportunity bands. No resource bins are invented.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

DEFAULT = Path("outputs/coverage-information/abc-information-p29004-v1")
ARMS = {"abc_fresh", "abc_cached", "abc_no_coverage", "random", "fedcsga", "rbcsf"}
COMPLETION_FILES = {"manifest.json", "resolved_config.yaml", "pairing.json", "rounds.jsonl",
                    "summary.json", "report.md", "client_summary.csv", "tier_summary.csv"}
CATEGORIES = ("not_online", "online_independently_infeasible", "feasible_not_candidate", "candidate_unknown", "candidate_known")


def read(path):
    return json.loads(Path(path).read_text(), parse_constant=lambda v: (_ for _ in ()).throw(ValueError(f"nonfinite JSON: {v}")))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tree_hashes(root):
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


def ratio(n, d):
    return n / d if d else None


def optional_equal(a, b, tolerance=1e-12):
    return a is None and b is None if a is None or b is None else abs(a-b) < tolerance


def distribution(values):
    values = [v for v in values if v is not None]
    if not values:
        return dict(count=0, mean=None, median=None, p90=None, p95=None, maximum=None)
    if not np.all(np.isfinite(values)):
        raise ValueError("nonfinite audit quantity")
    return dict(count=len(values), mean=float(np.mean(values)), median=float(np.median(values)),
                p90=float(np.quantile(values, .9)), p95=float(np.quantile(values, .95)), maximum=float(max(values)))


def band(n):
    if n == 0:
        return "0"
    lo = 2 ** (n.bit_length() - 1)
    hi = min(2 * lo - 1, 300)
    return str(lo) if lo == hi else f"{lo}-{hi}"


def segment(t):
    return ("001-100", "101-200", "201-300")[(t - 1) // 100]


def classify(client, online, feasible, candidates, known):
    if client not in online:
        return "not_online"
    if client not in feasible:
        return "online_independently_infeasible"
    if client not in candidates:
        return "feasible_not_candidate"
    return "candidate_known" if client in known else "candidate_unknown"


def before_cache(previous, record):
    """Validate BEFORE state before consuming this round's accepted receipts."""
    cache = record.get("coverage_cache", {})
    actual = cache.get("available_before")
    if actual is None:
        raise ValueError("before-decision cache not recorded")
    if actual != previous:
        raise ValueError(f"round {record['round']}: cache discontinuity/unaccepted receipt")
    if any(v["received_round"] >= record["round"] for v in actual.values()):
        raise ValueError("current/future receipt in decision cache")
    return actual


def after_cache(previous, record):
    cache, t = record["coverage_cache"], record["round"]
    accepted = set(record["accepted"])
    if set(cache["newly_received"]) != accepted or set(cache["receipt_provenance"]) != accepted:
        raise ValueError("cache receipt not exactly accepted payloads")
    if set(cache["first_time_entries"]) != accepted - set(previous):
        raise ValueError("incorrect first-time cache receipts")
    new = dict(previous)
    for c, p in cache["receipt_provenance"].items():
        if p["client"] != c or p["computed_round"] != t or p["received_round"] != t or p["model_round"] != t - 1:
            raise ValueError("wrong cache provenance/round/model label")
        new[c] = p
    return new


def ages(t, entry, versions):
    return {"computation_round_age": t - entry["computed_round"],
            "receipt_round_age": t - entry["received_round"],
            "global_model_round_label_age": t - 1 - entry["model_round"],
            "global_aggregation_version_age": versions[t] - versions[entry["computed_round"]]}


def masked_formula(similarity, known, selected):
    """Synthetic-only formula check, not a substitute for missing genuine vectors."""
    sim = np.asarray(similarity, dtype=float)
    n = len(sim)
    representatives = [i for i in selected if i in known]
    return float(sum(max(sim[i, j] for j in representatives) for i in known) / n) if n and representatives else 0.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_seal(folder, done):
    require(set(done["artifact_hashes"]) == COMPLETION_FILES, "missing sealed hashes")
    for name, value in done["artifact_hashes"].items():
        require(sha(folder / name) == value, f"artifact hash mismatch: {folder / name}")


def rows(path):
    with Path(path).open() as f:
        return [json.loads(line, parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v))) for line in f]


def csv_rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def verify(root):
    manifest = read(root / "manifest.json")
    identity = manifest["identity"]
    require(hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest() == manifest["identity_sha256"], "manifest identity digest invalid")
    require(len(manifest["specs"]) == 12 and len({s["run_id"] for s in manifest["specs"]}) == 12, "not twelve distinct runs")
    require(read(root / "plan.json") == manifest["specs"], "saved plan differs from manifest")
    for task in ("cifar10", "femnist"):
        specs = [s for s in manifest["specs"] if s["task"] == task]
        require(len(specs) == 6 and {s["arm"] for s in specs} == ARMS and all(s["partition"] == 29004 for s in specs), "wrong task/arms/partition")
    require(not (root / "execution.lock").exists(), "writer lock exists: preserve active/uncertain writer; stop audit")
    status = read(root / "status.json")
    require(status["state"] == "completed" and status["completed"] == 12 and all(status[k] == 0 for k in ("failed", "incomplete", "running", "pending")), "root is not fully complete")
    require(sha(root / "protocol.md") == identity["protocol_sha256"], "frozen protocol hash mismatch")
    resolved = yaml.safe_load((root / "resolved_config.yaml").read_text())
    require(resolved["study"] == identity["study"], "resolved study differs from frozen identity")
    source = {name: {"recorded_sha256": value, "exists": Path(name).is_file(),
                     "matches": Path(name).is_file() and sha(Path(name)) == value} for name, value in identity["source_files"].items()}
    # Hash-matched bytes may be inspected as the executed version. Never pretend
    # that a dirty/untracked implementation was contained in the recorded commit.
    require(all(x["matches"] for x in source.values()), "source snapshot unavailable/mismatched; full source audit cannot proceed")
    config_path = Path("experimental-revision/configs/coverage_pilot.yaml")
    require(config_path.is_file() and sha(config_path) == identity["config_sha256"], "recorded original config unavailable/mismatched")
    require(yaml.safe_load(config_path.read_text()) == resolved["settings"], "original and frozen configurations disagree")
    runs, pairs, extra_attempts = [], {}, []
    for spec in manifest["specs"]:
        attempts = sorted((root / "runs" / spec["run_id"]).glob("attempt-???"))
        complete = [p for p in attempts if (p / "status.json").exists() and read(p / "status.json")["state"] == "completed"]
        require(len(complete) == 1, "missing/duplicate completion")
        folder = complete[0]
        extra_attempts += [str(p) for p in attempts if p != folder]
        done = read(folder / "status.json")
        require(done["rounds_complete"] == 300 and done["invariants_passed"] is True, "invalid completion")
        check_seal(folder, done)
        who, summary = read(folder / "manifest.json"), read(folder / "summary.json")
        require(who["run"] == spec and summary["run"] == spec and who["plan_identity_sha256"] == manifest["identity_sha256"], "run identity mismatch")
        n = summary["native_summary"]
        require(summary["complete"] and summary["invariants_passed"] and summary["rounds"] == 300 and summary["test_evaluations"] == 0 and n["test_rounds_averaged"] == 0 and n["final_test"] is None, "invalid run/test evaluation record")
        records, clients = rows(folder / "rounds.jsonl"), csv_rows(folder / "client_summary.csv")
        require(len(records) == 300 and [r["round"] for r in records] == list(range(1, 301)), "wrong round sequence")
        ids = set(n["accepted_counts"])
        require(len(ids) == 300 and {c["client"] for c in clients} == ids, "population mismatch")
        counts = {key: Counter() for key in ("online_ids", "independently_feasible_ids", "candidate_ids", "selected", "accepted")}
        previous_q = None
        for r in records:
            require(r["run_id"] == spec["run_id"] and r["plan_identity_sha256"] == manifest["identity_sha256"] and r["config_sha256"] == identity["config_sha256"], "round identity mismatch")
            require(r["policy_algorithm_seed"] == spec["policy_seed"] and r["policy_algorithm_domain"] == spec["policy_domain"], "policy RNG identity mismatch")
            require(isinstance(r["fallback_occurred"], bool) and "test" not in r, "fallback/test field invalid")
            for k in counts:
                require(len(r[k]) == len(set(r[k])) and set(r[k]) <= ids, "duplicate/unknown client in round")
                counts[k].update(r[k])
            require(set(r["accepted"]) <= set(r["selected"]) <= set(r["candidate_ids"]) <= set(r["independently_feasible_ids"]) <= set(r["online_ids"]), "opportunity nesting violated")
            require(set(r["selected"]) == {o["client_id"] for o in r["outcomes"]} and len(r["selected"]) == len(r["outcomes"]), "outcomes not one per invitation")
            require(set(r["accepted"]) == {o["client_id"] for o in r["outcomes"] if o["accepted"]}, "accepted outcome mismatch")
            q = r["queue"]
            if q is not None:
                if previous_q is not None:
                    require(q["before"] == previous_q, "queue discontinuity")
                expected = np.maximum(0, np.array(q["before"]) + q["arrivals"] - np.array([c in r["accepted"] for c in q["client_order"]]))
                require(np.allclose(q["after"], expected, atol=1e-12, rtol=0), "accepted queue credit mismatch")
                require(abs(q["raw_total"] - q["operational_total"] - q["withheld_total"]) < 1e-9, "arrival accounting mismatch")
                require(abs(sum(q["before"][i] * q["acceptance_before"][i] for i,c in enumerate(q["client_order"]) if c in r["selected"]) - q["queue_service"]) < 1e-9, "queue weighting mismatch")
                require(abs(q["objective"] - q["weighted_coverage"] - q["queue_service"]) < 1e-9, "objective components mismatch")
                require(np.all(np.isfinite(q["before"])) and np.all(np.isfinite(q["acceptance_before"])), "nonfinite queue/estimate")
                require(np.all(np.array(q["arrivals"]) >= -1e-12) and np.all(np.array(q["arrivals"]) <= np.array(q["raw_requests"]) + 1e-12), "invalid operational arrivals")
                ref = q["reference"]
                if ref is not None:
                    require(ref["witness_supports_arrivals"] and ref["simplex_valid"], "invalid reference flags")
                    probabilities = np.array(ref["probabilities"])
                    require(np.all(probabilities >= -1e-12) and abs(probabilities.sum()-1)<1e-10, "invalid reference simplex")
                    at = {c:i for i,c in enumerate(q["client_order"])}
                    service = np.zeros(len(at))
                    for probability, group in zip(probabilities,ref["groups"],strict=True):
                        for c in group:
                            service[at[c]] += probability*q["acceptance_before"][at[c]]
                    require(np.allclose(service,ref["predicted_service"],atol=1e-10,rtol=0) and np.all(service+1e-12>=q["arrivals"]), "reference service mismatch")
                require(r["search_module"]["final_fitness"] >= r["search_module"]["greedy_fitness"] - 1e-12 and r["search_module"]["abc_score_requests"] <= 128, "ABC incumbent/budget mismatch")
                require(r["search_module"]["configuration"] == resolved["settings"]["bee"] and r["search_module"]["completed_cycles"] <= 6, "ABC configuration differs from frozen preparation")
                previous_q = q["after"]
        for c in clients:
            for column, key in (("online","online_ids"),("feasible","independently_feasible_ids"),("candidates","candidate_ids"),("invited","selected"),("accepted","accepted")):
                require(int(c[column]) == counts[key][c["client"]], "client CSV discrepancy")
        require(n["accepted_counts"] == {c: counts["accepted"][c] for c in ids} and n["eligible_counts"] == {c: counts["independently_feasible_ids"][c] for c in ids}, "native vectors mismatch")
        require(n["accepted"] == sum(len(r["accepted"]) for r in records) and n["invited"] == sum(len(r["selected"]) for r in records) and n["accepted_examples"] == sum(r["accepted_examples"] for r in records), "native totals mismatch")
        require(n["deadline_misses"] == sum(o["deadline_miss"] for r in records for o in r["outcomes"]), "deadline totals mismatch")
        tiers = csv_rows(folder / "tier_summary.csv")
        for tier in tiers:
            members = [c for c in clients if c["tier"] == tier["tier"]]
            for k in ("online", "feasible", "candidates", "invited", "accepted", "accepted_examples"):
                require(sum(int(c[k]) for c in members) == int(tier[k]), "tier counts mismatch")
        pair = read(folder / "pairing.json")
        if spec["task"] in pairs:
            require(pair == pairs[spec["task"]], "paired initialization/exogenous identity mismatch")
        pairs[spec["task"]] = pair
        runs.append(dict(spec=spec, folder=folder, summary=summary, records=records, clients=clients, pair=pair, tiers=tiers))
    for task in pairs:
        family = [x for x in runs if x["spec"]["task"] == task]
        for t in range(300):
            first = family[0]["records"][t]
            draws = {}
            for x in family:
                r = x["records"][t]
                require(r["online_ids"] == first["online_ids"] and r["independently_feasible_ids"] == first["independently_feasible_ids"], "paired opportunities mismatch")
                for c,v in r["keyed_dropout_uniform_after_feedback"].items():
                    require(c not in draws or draws[c] == v, "paired common-invitation dropout draw mismatch")
                    draws[c] = v
    comparison = read(root / "comparison.json")
    require(comparison["counts"]["completed"] == 12, "comparison completion count mismatch")
    saved_context = {r["run_id"]: r for r in comparison["runs"]}
    require(set(saved_context) == {r["spec"]["run_id"] for r in runs}, "comparison population mismatch")
    for x in runs:
        metrics, native = saved_context[x["spec"]["run_id"]]["metrics"], x["summary"]["native_summary"]
        for k in ("accepted", "accepted_examples", "jain_accepted", "jain_eligibility_normalised"):
            require(metrics[k] == native[k], "saved comparison differs from sealed summary")
    return manifest, resolved, source, runs, extra_attempts


def resource_catalog(runs, task):
    """Recover STATIC reservations from logs only; never reconstruct a model.

    A client's first recorded own cached reservation is preferred. Otherwise use
    a paired arm's update-only reservation, adding the recorded fresh probe work
    and applying the exact payload ratio. Missing resources remain missing.
    """
    family = [x for x in runs if x["spec"]["task"] == task]
    own, base, probes = {}, {}, {}
    for x in family:
        for r in x["records"]:
            cost = r["costs"]
            target = own if x["spec"]["arm"] == "abc_cached" else base
            for c in r["selected"]:
                v = (cost["selected_planned_compute_seconds"][c], cost["selected_planned_upload_seconds"][c])
                if c in target:
                    require(np.allclose(target[c][:2], v, atol=1e-10, rtol=1e-10), "static resource costs changed")
                else:
                    target[c] = (*v, f"{x['spec']['run_id']}:round{r['round']}")
            if x["spec"]["arm"] == "abc_fresh":
                for c, v in cost["probe_modeled_computation_charges"].items():
                    require(c not in probes or abs(probes[c] - v) < 1e-12, "probe calibration changed")
                    probes[c] = v
    pair = family[0]["pair"]
    factor = (pair["payload_bytes"] + pair["head_payload_bytes"]) / pair["payload_bytes"]
    found = dict(own)
    for c,(compute, upload, origin) in base.items():
        if c not in probes:
            continue
        reconstructed = (compute + probes[c], upload * factor)
        if c in own:
            require(np.allclose(own[c][:2], reconstructed, atol=1e-10, rtol=1e-10), "cached reservation does not add probe/bytes exactly once")
        else:
            found[c] = (*reconstructed, f"paired-static-adjustment:{origin}")
    return found, probes


def opportunity_rates(events):
    n = len(events)
    invited, accepted = sum(e["invited"] for e in events), sum(e["accepted"] for e in events)
    return dict(candidate_opportunities=n, invitations=invited, accepted=accepted,
        invitation_per_candidate=ratio(invited, n), accepted_per_candidate=ratio(accepted, n),
        accepted_per_invitation=ratio(accepted, invited))


def analyse_cache(x, catalog, probes):
    task, records = x["spec"]["task"], x["records"]
    clients = {c["client"]: c for c in x["clients"]}
    first = {c: dict(first_candidate=None, first_invitation=None, first_acceptance=None, first_receipt=None) for c in clients}
    category_counts = {c: Counter() for c in clients}
    events, age_events, search_rows, client_rounds, receipt_events = [], [], [], [], []
    previous, versions, version, previous_q = {}, {}, 0, None
    probe_definitions = {}
    failed_old, failed_unknown, byte_changed_refreshes, replacements = 0, 0, 0, 0
    retained_failure_example = None
    for r in records:
        t, cache = r["round"], r["coverage_cache"]
        versions[t] = version
        known = before_cache(previous, r)
        online, feasible, candidates, selected, accepted = [set(r[k]) for k in ("online_ids", "independently_feasible_ids", "candidate_ids", "selected", "accepted")]
        order = {c: i for i,c in enumerate(r["queue"]["client_order"])}
        require(r["report_kind"] == "resource" and r["costs"]["coverage_report_requested_bytes"] == 0, "cached pre-round gradient request")
        cost, pair = r["costs"], x["pair"]
        require(set(cost["probe_modeled_computation_charges"]) == selected and set(cost["probe_host_computed_clients"]) == selected, "probe work not exactly selected clients")
        require(cost["piggyback_reserved_bytes"] == len(selected) * pair["head_payload_bytes"] and cost["piggyback_received_bytes"] == len(accepted) * pair["head_payload_bytes"], "piggyback byte charge mismatch")
        require(cost["update_reserved_payload_bytes"] == len(selected) * pair["payload_bytes"] and cost["update_received_payload_bytes"] == len(accepted) * pair["payload_bytes"], "update byte charge mismatch")
        require(cost["resource_metadata_requested_bytes"] == 16 * len(r["reports_requested"]), "resource metadata bytes mismatch")
        require(set(r["reports_requested"]) == online and cost["fixed_scheduler_reserve_seconds"] == pair["deadline"]["scheduler_reserve_seconds"], "report scope/reserve changed")
        for c in selected:
            require(c in probes and abs(cost["probe_modeled_computation_charges"][c] - probes[c]) < 1e-12, "probe cost changed/doubled")
        fraction = len(candidates & set(known)) / len(candidates) if candidates else 0.
        coverage = cache["actual_coverage"]
        require(coverage is not None and -1e-12 <= coverage <= fraction + 1e-9, "coverage violates known-subset bound")
        if not selected & set(known):
            require(abs(coverage) < 1e-12, "unknown representative creates coverage")
        require(cache["denominator"] == len(candidates) and cache["universe_size"] == len(candidates & set(known)), "coverage universe/denominator mismatch")
        computed_ages = [t - known[c]["computed_round"] for c in r["candidate_ids"] if c in known]
        # Logged ages use sorted candidate order; compare distributions as well as
        # multiplicities, not merely a coincidentally matching mean.
        require(sorted(computed_ages) == sorted(cache["used_representation_ages_rounds"]), "recorded age sample differs")
        for c in sorted(clients):
            category = classify(c, online, feasible, candidates, known)
            category_counts[c][category] += 1
            for key, members in (("first_candidate", candidates),("first_invitation",selected),("first_acceptance",accepted)):
                if c in members and first[c][key] is None:
                    first[c][key] = t
            q = r["queue"]["before"][order[c]]
            p = r["queue"]["acceptance_before"][order[c]]
            resource = catalog.get(c)
            row = dict(task=task, client=c, round=t, segment=segment(t), tier=clients[c]["tier"], category=category,
                known_before=c in known, invited=c in selected, accepted=c in accepted,
                queue_before=q, acceptance_before=p, queue_credit=q*p,
                predicted_compute_seconds=resource[0] if resource else None,
                predicted_upload_seconds=resource[1] if resource else None,
                resource_origin=resource[2] if resource else "unavailable")
            client_rounds.append(row)
            if c in candidates:
                events.append(row)
                if c in known:
                    age_events.append(dict(task=task, client=c, round=t, segment=segment(t), tier=clients[c]["tier"] ,
                        selected=c in selected, **ages(t, known[c], versions)))
        for c in selected - accepted:
            failed_old += c in known
            failed_unknown += c not in known
            if c in known and retained_failure_example is None:
                retained_failure_example = dict(run=x["spec"]["run_id"], round=t, client=c,
                    previous_computed_round=known[c]["computed_round"],
                    terminal_status=next(o["status"] for o in r["outcomes"] if o["client_id"] == c),
                    proof="unchanged entry checked against next before-cache snapshot, unless final horizon")
        new = after_cache(previous, r)
        require(len({v["model_sha256"] for v in cache["receipt_provenance"].values()}) <= 1, "clients computed against different round-start model hashes")
        for c in accepted:
            v = new[c]
            definition = (v["probe_indices_sha256"], v["probe_examples"], v["dimension"], v["dtype"], v["bytes"])
            require(c not in probe_definitions or definition == probe_definitions[c], "incompatible probe/layer/dtype between receipts")
            require(v["dtype"] == "float32" and v["bytes"] == pair["head_payload_bytes"] and v["dimension"] * 4 == v["bytes"], "representation payload mismatch")
            probe_definitions[c] = definition
            if c in previous:
                replacements += 1
                byte_changed_refreshes += previous[c]["representation_sha256"] != v["representation_sha256"]
            if first[c]["first_receipt"] is None:
                first[c]["first_receipt"] = t
            receipt_events.append(dict(task=task, client=c, round=t, first_time=c not in previous,
                interval_since_previous_receipt=t-previous[c]["received_round"] if c in previous else None))
        previous = new
        version += bool(accepted)
        search = r["search_module"]
        listed = [("greedy", search["greedy_group"])]
        listed += [("initial_source_snapshot", [r["candidate_ids"][i] for i in g]) for g in search["initial_sources"]]
        listed += [(f"{e['phase']}_scored_post_repair", [r["candidate_ids"][i] for i in e["group"]])
                   for e in search["events"] if "group" in e]
        counts = Counter()
        for label, members in listed:
            counts[f"{label}_groups"] += 1
            counts[f"{label}_memberships"] += len(members)
            counts[f"{label}_unknown_memberships"] += sum(c not in known for c in members)
        planned_upload = sum(cost["selected_planned_upload_seconds"].values())
        planned_compute = max(cost["selected_planned_compute_seconds"].values(), default=0.)
        deadline = pair["deadline"]
        slack_upload = deadline["upload_window_seconds"] - planned_upload
        slack_time = deadline["service_deadline_seconds"] - r["report_seconds"] - deadline["scheduler_reserve_seconds"] - planned_compute - planned_upload
        require(slack_upload >= -1e-9 and slack_time >= -1e-9 and len(selected) <= deadline["client_count_limit"], "infeasible planned dispatch")
        can_add, unobserved = [], []
        for c in candidates-selected:
            if c not in catalog:
                unobserved.append(c)
                continue
            compute, upload = catalog[c][:2]
            if len(selected) < deadline["client_count_limit"] and planned_upload+upload <= deadline["upload_window_seconds"]+1e-12 and r["report_seconds"]+deadline["scheduler_reserve_seconds"]+max(planned_compute,compute)+planned_upload+upload <= deadline["service_deadline_seconds"]+1e-12:
                can_add.append(c)
        search_rows.append(dict(task=task, round=t, segment=segment(t), group_size=len(selected), unknown_selected=len(selected-set(known)),
            coverage=coverage, known_fraction_upper_bound=fraction, queue_service=r["queue"]["queue_service"],
            objective=r["queue"]["objective"], upload_slack_seconds=slack_upload, deadline_slack_seconds=slack_time,
            unfilled_count_slots=deadline["client_count_limit"]-len(selected),
            addable_unselected_clients_with_known_static_costs=can_add,
            addable_clients_with_positive_queue_lower_bound=[c for c in can_add if r["queue"]["before"][order[c]] * r["queue"]["acceptance_before"][order[c]] > 1e-12],
            unselected_candidates_without_costs=unobserved,
            recorded_exclusion_reasons=r["selection_exclusions"],
            raw_proposed_unknown_count=None, removed_client_ids=None,
            repair_completed_removals=sum(v["removed"] for v in search["accounting"].values()),
            incomplete_repairs=sum(v["incomplete_repairs"] for v in search["accounting"].values()),
            termination=search["termination"], **dict(counts)))
        # Verify realised completion against the SAME combined reservations.
        cursor = r["report_seconds"] + deadline["scheduler_reserve_seconds"] + planned_compute
        for o in r["outcomes"]:
            cursor += cost["selected_realised_upload_seconds"][o["client_id"]]
            require(abs(cursor - o["unconstrained_completion_seconds"]) < 1e-8, "combined payload missing/doubled in completion")
    per_client = []
    for c, stored in clients.items():
        e = [v for v in events if v["client"] == c]
        row = dict(task=task, client=c, tier=stored["tier"], dropout_probability=float(stored["dropout_probability"]),
            **dict(category_counts[c]), **first[c], candidate_count=int(stored["candidates"]),
            candidate_band=band(int(stored["candidates"])), feasible_count=int(stored["feasible"]),
            invitations=int(stored["invited"]), accepted=int(stored["accepted"]),
            ever_cached=c in previous, ever_feasible=int(stored["feasible"]) > 0,
            never_invited=int(stored["invited"]) == 0,
            invited_never_accepted=int(stored["invited"]) > 0 and int(stored["accepted"]) == 0,
            never_cached_repeated_candidates=c not in previous and int(stored["candidates"]) >= 2,
            candidate_opportunities_before_first_receipt=sum(v["round"] <= first[c]["first_receipt"] for v in e) if first[c]["first_receipt"] else len(e),
            accepted_per_independently_feasible=ratio(int(stored["accepted"]), int(stored["feasible"])),
            final_cache_computation_round=previous[c]["computed_round"] if c in previous else None)
        for k in CATEGORIES:
            row.setdefault(k, 0)
        for k, condition in (("known", True), ("unknown", False)):
            row.update({f"{k}_{key}": value for key,value in opportunity_rates([v for v in e if v["known_before"] == condition]).items()})
        require(row["ever_cached"] == (row["accepted"] > 0), "cache/contributor identity failed")
        per_client.append(row)
    actual_unknown_inv = sum(not e["known_before"] and e["invited"] for e in events)
    actual_unknown_acc = sum(not e["known_before"] and e["accepted"] for e in events)
    stored = x["summary"]["cache_summary"]
    require(stored["never_cached_client_invitations"] == actual_unknown_inv and stored["never_cached_client_acceptances"] == actual_unknown_acc, "legacy cache event totals mismatch")
    require(stored["cache_final_entries"] == len(previous), "cache final size mismatch")
    result = dict(task=task, ever_feasible=sum(c["ever_feasible"] for c in per_client),
        never_feasible=sum(not c["ever_feasible"] for c in per_client),
        ever_candidates=sum(c["candidate_count"] > 0 for c in per_client), ever_cached=len(previous), never_cached=len(clients)-len(previous),
        ever_feasible_never_cached=sum(c["ever_feasible"] and not c["ever_cached"] for c in per_client),
        never_invited=sum(c["never_invited"] for c in per_client),
        ever_feasible_never_invited=sum(c["ever_feasible"] and c["never_invited"] for c in per_client),
        invited_never_accepted=sum(c["invited_never_accepted"] for c in per_client),
        never_cached_repeated_candidates=sum(c["never_cached_repeated_candidates"] for c in per_client),
        failed_refresh_known=failed_old, failed_attempts_unknown=failed_unknown, refresh_replacements=replacements,
        byte_changed_refreshes=byte_changed_refreshes, unknown_at_decision_invitations=actual_unknown_inv,
        unknown_at_decision_acceptances=actual_unknown_acc,
        final_never_cached_clients_invitations=sum(c["invitations"] for c in per_client if not c["ever_cached"]),
        final_never_cached_clients_acceptances=sum(c["accepted"] for c in per_client if not c["ever_cached"]),
        raw_proposals_and_removed_identities_available=False,
        candidate_compute_resource_observations=sum(e["predicted_compute_seconds"] is not None for e in events),
        candidate_observations=len(events),
        age_reconstruction_matches_recorded_mean=optional_equal(distribution(a["computation_round_age"] for a in age_events)["mean"], stored["cache_age_rounds_mean"]))
    result["examples"] = dict(
        failed_refresh=retained_failure_example,
        oldest_candidate=max(age_events,key=lambda a:a["computation_round_age"]) if age_events else None,
        repeated_candidate_never_cached=[{k:c[k] for k in ("client","tier","candidate_count","invitations","accepted","first_candidate")}
            for c in sorted(per_client,key=lambda c:(-c["candidate_count"],c["client"])) if c["never_cached_repeated_candidates"]][:3],
        positive_queue_extension_rounds=[dict(round=r["round"], clients=r["addable_clients_with_positive_queue_lower_bound"])
            for r in search_rows if r["addable_clients_with_positive_queue_lower_bound"]][:3])
    return dict(summary=result, clients=per_client, events=events, ages=age_events, search=search_rows,
                client_rounds=client_rounds, receipts=receipt_events)


def strata(result):
    events, clients = result["events"], {c["client"]: c for c in result["clients"]}
    groups = [("overall", "all", events)]
    groups += [("tier", tier, [e for e in events if e["tier"] == tier]) for tier in ("low", "medium", "high")]
    groups += [("segment", seg, [e for e in events if e["segment"] == seg]) for seg in ("001-100", "101-200", "201-300")]
    groups += [("candidate_opportunity_band", b, [e for e in events if clients[e["client"]]["candidate_band"] == b])
               for b in sorted({c["candidate_band"] for c in clients.values()}, key=lambda v: int(v.split("-")[0]))]
    output = []
    for kind, label, group in groups:
        for known in (False, True):
            sample = [e for e in group if e["known_before"] == known]
            per_client = defaultdict(list)
            for e in sample:
                per_client[e["client"]].append(e)
            individual = [opportunity_rates(v) for v in per_client.values()]
            row = dict(task=result["summary"]["task"], stratum=kind, label=label,
                cache_status="known" if known else "unknown", **opportunity_rates(sample),
                clients_with_opportunities=len(per_client))
            for metric in ("invitation_per_candidate", "accepted_per_candidate", "accepted_per_invitation"):
                row.update({f"client_{metric}_{k}": v for k,v in distribution(r[metric] for r in individual).items()})
            for metric in ("queue_before", "acceptance_before", "queue_credit", "predicted_compute_seconds", "predicted_upload_seconds"):
                row.update({f"{metric}_{k}": v for k,v in distribution(e[metric] for e in sample).items()})
            output.append(row)
    return output


def age_summary(result):
    output = []
    for population in ("candidate", "selected"):
        events = [a for a in result["ages"] if population == "candidate" or a["selected"]]
        groups = [("overall", "all", events)]
        groups += [("segment", seg, [e for e in events if e["segment"] == seg]) for seg in ("001-100", "101-200", "201-300")]
        groups += [("tier", tier, [e for e in events if e["tier"] == tier]) for tier in ("low", "medium", "high")]
        for kind, label, sample in groups:
            for metric in ("computation_round_age", "receipt_round_age", "global_model_round_label_age", "global_aggregation_version_age"):
                output.append(dict(task=result["summary"]["task"], population=population, stratum=kind, label=label,
                                   age_definition=metric, unit="rounds" if metric != "global_aggregation_version_age" else "accepted-round aggregation versions",
                                   **distribution(e[metric] for e in sample)))
    return output


def context_row(x):
    s, n = x["summary"], x["summary"]["native_summary"]
    return dict(task=x["spec"]["task"], arm=x["spec"]["arm"], accepted_updates=n["accepted"], accepted_examples=n["accepted_examples"],
        contributors=n["clients_with_an_accepted_update"], eligible_clients=sum(v>0 for v in n["eligible_counts"].values()),
        accepted_jain=n["jain_accepted"], eligibility_jain=n["jain_eligibility_normalised"],
        validation_accuracy_percent=100*n["final_val"]["accuracy"], validation_loss=n["final_val"]["loss"],
        deadline_miss_numerator=n["deadline_misses"], deadline_miss_denominator=n["invited"], deadline_miss_rate=ratio(n["deadline_misses"],n["invited"]),
        scheduler_seconds=n["scheduler_seconds_total"], host_seconds=s["end_to_end_host_seconds"],
        reserved_payload_bytes=s["cost_totals"]["communication_reserved_payload_bytes_total"],
        common_feasible_client_rounds=sum(len(r["independently_feasible_ids"]) for r in x["records"]),
        combined_payload_feasible_client_rounds=sum(len(r["combined_payload_independently_feasible_ids"]) for r in x["records"]),
        candidate_client_rounds=sum(len(r["candidate_ids"]) for r in x["records"]),
        modeled_report_phase_seconds=s["cost_totals"]["report_phase_seconds"],
        modeled_probe_client_seconds=s["cost_totals"]["probe_modeled_client_compute_seconds"],
        **{f"high_minus_low_{k}":v for k,v in s["high_minus_low"].items()})


def source_locations(source):
    found = {}
    for name in source:
        if Path(name).name not in ("coverage_information.py", "coverage_pilot.py", "policies.py", "bee_search.py", "search.py", "tasks.py", "run.py"):
            continue
        text = Path(name).read_text()
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                found[f"{Path(name).name}:{node.name}"] = f"{name}:{node.lineno}"
    return found


def finding(identifier, severity, claim, evidence, limits, action):
    return dict(id=identifier, severity=severity, claim=claim, supporting_evidence=evidence,
                does_not_establish=limits, correction_category=action)


def findings(results, context, locations):
    facts = [r["summary"] for r in results]
    return [
        finding("integrity", "informational", "No scheduler correctness defect established: sealed completions, before-decision cache lifecycle, accepted-only receipts, queue equations and payload checks passed.",
            {"completed_runs":12,"round_records":3600,"cached_run_rounds":600,"source":locations.get("coverage_information.py:receive_feedback")},
            "Hash-consistent logs/source do not independently prove tensor values or rule out unrecorded behavior outside the captured source scope.", "no correctness change justified"),
        finding("unknown-coverage", "design tradeoff", "Unknown-cache candidates have exactly zero coverage marginal gain at fixed candidate set, but remain selectable through Q*p and all native ABC stages.",
            {"source":[locations.get("coverage_information.py:vectors"), locations.get("search.py:score"), locations.get("search.py:priority")], "counts":facts},
            "Pooled known/unknown invitation differences are not a causal cache-bias estimate; availability, queue, p_hat, resources and prior success differ.", "optional design work, not a bug; no behavioral intervention selected by this audit"),
        finding("normalisation", "design tradeoff", "Coverage divides by all current candidates, so its upper bound is known-candidate fraction and its effective scale relative to queue service varies with cache availability.",
            {"source":[locations.get("search.py:score"), locations.get("policies.py:similarity_matrix")], "bounds_checked_rounds":600},
            "Changing denominator to known clients does not give unknown representatives any coverage benefit and may strengthen known-client preference; no evidence justifies calling that a correctness fix.", "retain frozen results; label objective scale; optional method change requires new verification"),
        finding("age", "unresolved", "Recorded age is repeated known-candidate observation-weighted computation age; selected ages and server-aggregation version ages are reported separately. No gradient-drift magnitude is identifiable.",
            {"file":"cache_age_summary.csv", "source":locations.get("coverage_pilot.py:finish")},
            "A hash change or an eight-round age does not measure directional drift or show harm caused by stale coverage.", "reporting clarification only; age decay/expiry not justified"),
        finding("bounded-search", "design tradeoff", "Some final groups admit a statically feasible positive-queue single-client extension. Native ABC retains its same-state greedy incumbent but has neither a maximality guarantee nor post-repair refill.",
            {"file":"cache_search_summary.json", "counts":[dict(task=r["summary"]["task"], positive_queue_extension_rounds=sum(bool(v["addable_clients_with_positive_queue_lower_bound"]) for v in r["search"]), denominator=300) for r in results],
             "source":[locations.get("bee_search.py:bee_search"), locations.get("search.py:repair")]},
            "A feasible extension and objective lower bound do not guarantee an accepted update or better fairness/learning, identify a global winner, or prove why any unlogged proposal lost.",
            "optional search-design investigation, not a correctness violation or authorization to change ABC"),
        finding("legacy-names", "low / reporting ambiguity", "never_cached_client_invitations and never_cached_client_acceptances count events while a client is not yet cached, including clients subsequently cached; they are not counts for clients uncached at the final horizon.",
            {"source":locations.get("coverage_pilot.py:finish"), "counts":facts},
            "This naming ambiguity does not invalidate scheduling, stored counts or the actual participation differences.", "clarify terminology in derived reporting only; do not overwrite original fields"),
        finding("limited-evidence", "unresolved", "No saved gradient vectors/similarity matrices, raw pre-repair proposals or removed-client identities permit a full counterfactual coverage or exclusion audit.",
            {"files":["evidence_inventory.json","cache_search_summary.json"]},
            "Recorded post-repair groups show unknown clients were considered but do not reveal every raw proposal, removal or exact counterfactual winner.", "do not invent a fix or launch another experiment"),
        finding("outcomes", "descriptive only", "Cached versus fresh participation differs in opposite Jain directions across the two tasks; fewer contributors do not by themselves prove a software defect or general method failure.",
            {"file":"arm_context.csv","observations":context},
            "One block per dataset supports neither causal attribution, statistical superiority nor SOTA claims.", "preserve unfavorable and favorable observations without pooling datasets"),
    ]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n")


def write_csv(path, entries):
    fields = list(dict.fromkeys(k for e in entries for k in e))
    with Path(path).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for e in entries:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v,(list,dict)) else v for k,v in e.items()})


LIFECYCLE = """# Cache lifecycle: source-matched, artifact-checked

This audit reads saved metadata, never tensors, training/test examples or models.
All recorded behavior-source hashes match current file bytes. The recorded HEAD
alone is NOT the pilot implementation: these pilot modules were uncommitted and
are identified by their recorded content hashes. No unavailable commit snapshot
or dependency byte identity is claimed.

1. Before selection, online clients report **only 16 resource bytes** in cached
   mode. The server uses the previous receipt cache, checked exactly against the
   prior round's accepted receipts. Unknowns receive no fabricated cache entries.
2. ABC sees prior Q and p_hat plus known, masked cached coverage; reference arrivals
   use p_hat/resource feasibility, not gradient similarities. Fixed reserve remains
   .74s; measured host savings do not create simulated capacity.
3. After selection, the local Pipeline calls the ORIGINAL Learner.head_gradients
   for all selected clients, including clients whose later payload is rejected.
   It uses its tracked round-start global state, before local SGD. The native
   runner constructs hidden dropout arguments first; the wrapper computes probes
   without inspecting them and no hidden tier/probability is sent to selection.
4. The representation is the mean cross-entropy gradient of the final linear
   weight then bias, computed as (softmax-onehot)'features/n and bias error sum/n,
   on fixed keyed TRAINING probe indices. It is not a model delta. Receipt metadata
   consistently records probe hash/count, float32 dimension, tensor byte count,
   model hash/round and representation hash. The tensors/indices themselves are
   not saved here, so their content cannot be independently recomputed by audit.
5. Each selected reservation includes calibrated probe compute once, and
   model+representation bytes once, in candidate checks/reference/repair/dispatch
   and realised upload/completion. Actual host probe clients match selected IDs;
   unsuccessful probes incur work but do not deliver cache entries. Only accepted
   updates train and enter ordinary example-weighted FedAvg, as in all arms.
6. After accepted payloads/training/aggregation succeed, feedback refreshes only
   accepted clients. The new entry first appears at the next decision. Failed
   refreshes leave old entries intact; acceptance/queue estimates still update.
   Last-round receipt metadata is verified, but no independent round-301 cache
   snapshot exists. A fresh policy/cache is created for each run; round 1 is empty.
7. Entries persist indefinitely, with no expiry/decay. Same-client probe identity,
   dimension/dtype and layer definition remain compatible. Different model states
   can still produce semantically drifting directions; hashes and ages do not
   reveal that drift. Full accepted-receipt and before-cache equality checks passed.

Actual wire bytes (including partial failures) are unavailable: planned/reserved
and fully received payload bytes must not be described as measured wire traffic.
Fresh resource declarations are implicitly contained in its gradient messages,
with no extra serialized resource bytes, as disclosed in the frozen protocol.
Cached and no-coverage explicitly pay resource-only messages; Random requests none.
No hidden initial reporting round or cache imputation was observed in source/logs.
"""


COVERAGE = r"""# Exact cached coverage and interpretation

Let C_t be the currently admitted-to-search candidate universe, n=|C_t|,
K_t subset C_t the clients with a server cache entry **before** selection, and
S subset C_t a proposed execution group. Let g_i be the previously RECEIVED fixed
training-probe final-head gradient, not an update delta.

u_i=g_i/||g_i|| if nonzero, otherwise zero;
s_ij=clip(u_i^T u_j,0,1) for i,j in K_t, and zero for missing rows/columns.
The implementation also takes max(s,s^T) to enforce numerical symmetry.

    coverage_t(S) = (1/n) sum_{i in K_t} max_{j in S intersect K_t} s_ij
    F_t(S) = coverage_weight * coverage_t(S) + sum_{j in S} Q_j(t)*p_hat_j(t)

Empty n or no known selected representative yields zero coverage. The coefficient
is unchanged at 1. Unknown clients do not act as representatives AND their own
coverage demand rows contribute zero. Code maps: GradientCache.vectors implements
zero masks; InformationPolicy.prepare_selection supplies them; similarity_matrix
normalises/clips/symmetrises; GroupProblem.score takes max-over-selected then mean
over ALL candidates. The resource reference uses no gradient/coverage values.

Bounds: 0 <= coverage <= |K_t|/|C_t| <= 1. With a fixed C_t, adding an unknown
client to S does not change coverage; it can add Q*p and consume resources. Adding
an unknown to C_t instead dilutes existing coverage by n/(n+1), with the same queue
coefficient. Expanding the known set can increase coverage scale. Thus unlike
states/arms do not have directly comparable objective magnitudes or gradient
semantics. These are explicit frozen design choices, NOT specification violations.

Empty cache: all coverage is zero. With all Q=0, Greedy has no positive marginal
gain and stops empty; ABC's equal-fitness duration tie prefers empty. Queue arrivals
can enable subsequent service, not guaranteed exploration. Partial cache: known
representatives can gain coverage even at Q=0; unknowns cannot. Full nonzero cache:
the original full-candidate nonnegative-cosine objective is recovered. Actual zero
gradients, if any, are known entries with zero similarity, not unknown imputations.

Repair uses SINGLETON (coverage+Q*p)/(upload+compute/K+1e-12), so, other things equal,
unknowns can have lower retention priority. Tie rank is (-F,duration,canonical ID
tuple); there is no explicit cache-status tie key. Zero-objective groups can lose
to a smaller/empty group. Initial random subsets, add/remove/swap neighbours and
scouts range over ALL candidates. Onlooker recruitment uses 1+F, not a cache gate.
No hard exclusion of unknowns was found. No refilling after repair is performed.

Synthetic illustration (not genuine-run evidence): n=2, K={A}, s_AA=1, queues zero.
coverage({A})=.5, coverage({B})=0 and coverage({A,B})=.5. A known-only denominator
would change those values to 1,0,1: it does NOT give B a positive coverage marginal.
Consequently a denominator change is an optional objective redesign, not a proved
remedy for unknown-client selection rates. No behavioral change is implemented.

Saved genuine artifacts contain hashes/provenance and used coverage values, NOT
the gradient vectors or pairwise matrices. No exact fresh-gradient, alternative
normalisation, missing-vector or age-decayed counterfactual winner can be computed.
No such missing quantity is filled by this audit. Planned single-client extension
feasibility uses only static logged resources; any reported positive queue lower
bound is not an exact counterfactual coverage score or global optimum.
"""


def render_report(results, context, age_rows, strata_rows, inventory):
    lines = ["# Completed cached-gradient pilot audit", "",
        "## Decision", "",
        "1. **Verified correctness defects:** none established in cache/queue/payload/scheduling behavior. A legacy summary-field naming ambiguity needs reporting clarification, not a scheduler fix.",
        "2. **Verified design tradeoffs:** unknowns have no coverage marginal; known representatives can earn an extra bonus, and coverage scale varies with the known-candidate fraction. Only accepted outcomes unlock/refresh entries.",
        "3. **Unresolved:** actual gradient drift, exact counterfactual winners, raw proposal/removal histories and causal explanations for cross-arm differences are not identifiable from these records.",
        "4. **Specific change justified?** Clarify reporting names and age units. Existing evidence does not identify a justified behavioral correction, age-decay rule, denominator change or new search method.", "",
        "## Verification and limits", "",
        f"Verified {inventory['verified_completed_runs']}/12 sealed runs, 3,600 round records and six-arm paired exogenous/initial-model identities within each dataset. All recorded source bytes match. The recorded HEAD is not a complete committed pilot snapshot; content hashes cover the uncommitted implementation. No reserved-test data were accessed. No p-values or confidence intervals are computed.",
        "", "## Descriptive context (one block per task)", "",
        "|Task|Arm|Accepted Jain|Eligibility Jain|Contributors|Accepted updates|Accepted examples|Deadline misses / invitations|Validation %|Scheduler s|",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    for r in context:
        lines.append(f"|{r['task']}|{r['arm']}|{r['accepted_jain']:.6f}|{r['eligibility_jain']:.6f}|{r['contributors']}|{r['accepted_updates']}|{r['accepted_examples']}|{r['deadline_miss_numerator']}/{r['deadline_miss_denominator']}|{r['validation_accuracy_percent']:.3f}|{r['scheduler_seconds']:.3f}|")
    lines += ["", "Raw Jain includes all 300 clients; eligibility Jain uses A_i/E_i for E_i>0 with common update-only, zero-metadata E_i. Neither is predictive fairness. Validation, not test accuracy, is shown. Baselines remain local adapters, not native end-to-end reproductions.",
        "", "### Reporting/resource opportunity context", "",
        "|Task|ABC arm|Common feasible client-rounds|Combined-payload feasible client-rounds|Candidate client-rounds|Modeled report-phase total s|Modeled client-probe total s|Reserved payload MB|",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in context:
        if r["arm"].startswith("abc_"):
            lines.append(f"|{r['task']}|{r['arm']}|{r['common_feasible_client_rounds']}|{r['combined_payload_feasible_client_rounds']}|{r['candidate_client_rounds']}|{r['modeled_report_phase_seconds']:.3f}|{r['modeled_probe_client_seconds']:.3f}|{r['reserved_payload_bytes']/1e6:.3f}|")
    lines += ["", "MB is decimal reserved payload, not measured wire traffic. Report-phase totals are sums of simulated per-opportunity delays, not scheduler-host runtime; client-probe totals sum modeled client work, not parallel elapsed time. FEMNIST has many more fresh-report candidate exclusions, whereas CIFAR candidate totals are nearly equal. This is a documented resource-policy difference, not proof of a particular downstream causal effect.",
        "", "## Before-decision missing-cache opportunities", "",
        "|Task|Cache status|Candidate opportunities|Invitations|Accepted|Invite/opportunity|Accepted/opportunity|Accepted/invitation|Mean Q|Mean p_hat|Mean Q*p_hat|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in strata_rows:
        if r["stratum"] == "overall":
            vals = [r[k] for k in ("invitation_per_candidate","accepted_per_candidate","accepted_per_invitation","queue_before_mean","acceptance_before_mean","queue_credit_mean")]
            lines.append(f"|{r['task']}|{r['cache_status']}|{r['candidate_opportunities']}|{r['invitations']}|{r['accepted']}|" + "|".join("N/A" if v is None else f"{v:.6f}" for v in vals) + "|")
    lines += ["", "Candidate-observation-weighted resource context (seconds; static reservations recovered from matching paired logs):", "",
        "|Task|Cache status|Mean predicted compute s|Mean predicted upload s|Resource observations / candidate events|",
        "|---|---|---:|---:|---|"]
    for r in strata_rows:
        if r["stratum"] == "overall":
            lines.append(f"|{r['task']}|{r['cache_status']}|{r['predicted_compute_seconds_mean']:.6f}|{r['predicted_upload_seconds_mean']:.6f}|{r['predicted_upload_seconds_count']}/{r['candidate_opportunities']}|")
    lines += ["", "Unknowns have higher mean queue-service credit here, but also roughly double the mean upload reservation. FEMNIST unknowns also have substantially longer modeled compute. Those distributions accompany lower invitation rates; they do not isolate whether coverage, resource packing or prior outcomes caused the rates."]
    for result in results:
        s = result["summary"]
        lines += ["", f"### {s['task']}", "",
            f"Ever feasible: {s['ever_feasible']}/300; never feasible: {s['never_feasible']}/300; ever candidates: {s['ever_candidates']}/300; ever cached/contributors: {s['ever_cached']}/300. Of ever-feasible clients, {s['ever_feasible_never_cached']} never cached and {s['ever_feasible_never_invited']} never invited. {s['never_cached_repeated_candidates']} never cached despite at least two candidate opportunities. {s['invited_never_accepted']} were invited but never accepted. Never-feasible clients are NOT labelled cache-starved.",
            f"Legacy never_cached_client_invitations={s['unknown_at_decision_invitations']} and never_cached_client_acceptances={s['unknown_at_decision_acceptances']} mean NOT-YET-cached events. Clients still uncached at the end instead had {s['final_never_cached_clients_invitations']} invitations and {s['final_never_cached_clients_acceptances']} accepted updates.",
            f"There were {s['refresh_replacements']} cache replacements, {s['failed_refresh_known']} failed refresh attempts of known clients and {s['failed_attempts_unknown']} failed unknown-client attempts. Old entries survive failed attempts; exact before-state continuity was checked. Of replacements, {s['byte_changed_refreshes']} changed the representation byte hash, not a measured drift magnitude."]
        for pop in ("candidate", "selected"):
            a = next(v for v in age_rows if v["task"] == s["task"] and v["population"] == pop and v["stratum"] == "overall" and v["age_definition"] == "computation_round_age")
            lines += [f"Known {pop} computation-age observations: n={a['count']}; mean/median/p90/p95/max = {a['mean']:.3f}/{a['median']:.3f}/{a['p90']:.3f}/{a['p95']:.3f}/{a['maximum']:.0f} rounds."]
            v = next(v for v in age_rows if v["task"] == s["task"] and v["population"] == pop and v["stratum"] == "overall" and v["age_definition"] == "global_aggregation_version_age")
            lines += [f"The corresponding {pop} logical aggregation-version age has mean {v['mean']:.3f}, median {v['median']:.0f}, p95 {v['p95']:.3f} and max {v['maximum']:.0f}; it is not the same clock as elapsed rounds."]
        search = result["search"]
        lines += [f"Final group sizes: {dict(sorted(Counter(r['group_size'] for r in search).items()))}. Logged scored post-repair unknown memberships: {sum(sum(v for k,v in r.items() if k.endswith('_scored_post_repair_unknown_memberships')) for r in search)} (duplicate group/client appearances included, not raw proposals). {sum(bool(r['addable_unselected_clients_with_known_static_costs']) for r in search)}/300 rounds had a statically verified feasible single-client extension; {sum(bool(r['addable_clients_with_positive_queue_lower_bound']) for r in search)}/300 had one with strictly positive queue contribution. These are lower-bound mechanical checks, not exact counterfactual coverage winners. Raw rejected/removed identities and their reasons were not recorded.",
            f"Resource observations reconstructed from own/paired static logs cover {s['candidate_compute_resource_observations']}/{s['candidate_observations']} candidate events. Missing costs stay null. They are not regenerated model-dependent state."]
    lines += ["", "## Interpretation", "",
        "The unknown group has different Q, p_hat, availability, static resource costs and prior completion histories. Conditioning on cache status also conditions on earlier accepted participation. Pooled rate gaps cannot establish cache bias as the cause, even though the objective's known-client incentive is mathematically verified. Per-client distributions, dyadic opportunity bands, original dropout tiers and fixed horizon thirds are exported to avoid hiding those differences.",
        "The cache coverage denominator and common fairness E_i are different objects. The former varies with candidates; the latter is held common across arms. Cached combined-payload singleton feasibility and report-dependent candidates are logged separately. Differences in candidates between fresh/cached/no-coverage are part of their reporting/resource policies, not silently identical denominators.",
        "Age is counted from computation and receipt separately. The source currently computes and receives accepted probes in the same round, so those ages coincide here. Model-round-label age also coincides under model_round=computed_round-1. Aggregation-version age counts server updates only in nonempty accepted rounds; it is separate, and does not guarantee numerically distinct parameters. Ages are candidate/selected observation-weighted; an entry appearing in multiple rounds is counted repeatedly, not once per distinct vector. Unused cache entries are not in the candidate-age mean. Actual gradient drift and current-model similarity are unavailable.",
        "Cached and fresh training, queues and future models diverge after different decisions. CIFAR's lower cached Jain and FEMNIST's higher cached Jain cannot be attributed to a single cause. No-coverage is additional descriptive context, not proof that removing coverage will generally help. Search quality or participation fairness need not imply more contributors, accepted examples or validation accuracy.",
        "Full receipts/candidate status/queue and cost mechanics are auditable; gradient semantics are supported by matched source and provenance, not independently regenerated tensors. Evidence is partial for behavioral attribution and exact objective counterfactuals. Nothing here authorizes another experiment.",
        "", "## What needs fixing (priority order)", "",
        "|Issue|Evidence|Minimal proposed correction|Scheduling changes?|Historical results valid?|Targeted verification|New genuine execution needed?|",
        "|---|---|---|---|---|---|---|",
        "|Ambiguous never_cached field names|Counts match unknown-at-decision events, not finally-uncached cohort|Clarify labels in derived reporting; preserve raw records|No|Yes|Count events from before-cache snapshots|No|",
        "|Ambiguous age summary|All known-candidate observations, not selected-only or unique entries|Report population, weighting and computation/receipt/version clocks|No|Yes|Reconstruct provenance ages and aggregation counters|No|",
        "|Unqualified missing-cache/staleness causal claim|Confounded histories; vectors/matrices absent|Remove causal wording, retain observed differences and mathematical incentive|No|Yes|Inspect this audit and source mapping|No|",
        "|Known-only coverage incentive|Frozen masking/reference denominator and repair score|No required correctness fix; any alternative is a separately specified design change, not selected here|Would, if changed|Existing results remain valid for frozen method|New specification and synthetic checks before considering execution|Only to evaluate a changed method, not to validate current logs|",
        "|Incomplete proposal/drift evidence|No raw proposals, removed IDs or comparable gradient tensors|Mark unavailable; do not invent histories or select age decay/imputation/bonuses|No change now|Yes, within stated limits|Future instrumentation requires separate authorization|No rerun recommended by this audit|",
        f"|No maximal-group guarantee|{sum(bool(v['addable_clients_with_positive_queue_lower_bound']) for v in results[0]['search'])} CIFAR/{sum(bool(v['addable_clients_with_positive_queue_lower_bound']) for v in results[1]['search'])} FEMNIST rounds permit a positive-queue feasible extension|Do not claim groups are always maximal/optimal; no automatic refill is proposed|No change now|Yes, for bounded ABC as specified|Inspect static feasibility checks and native no-refill contract|No, for this audit's conclusion|",
        "", "No training, gradient recomputation, model evaluation or new experiments were launched."]
    return "\n".join(lines)+"\n"


def audit(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    require(output != root and root not in output.parents and output not in root.parents, "audit output must be separate from historical input")
    if output.exists():
        raise FileExistsError("preserving previous audit output; choose a fresh directory")
    before = tree_hashes(root)
    manifest, resolved, source, runs, extras = verify(root)
    locations = source_locations(source)
    results = []
    for task in ("cifar10", "femnist"):
        catalog, probes = resource_catalog(runs, task)
        x = next(x for x in runs if x["spec"]["task"] == task and x["spec"]["arm"] == "abc_cached")
        results.append(analyse_cache(x, catalog, probes))
    contexts = [context_row(x) for x in runs]
    strata_rows = [r for result in results for r in strata(result)]
    age_rows = [r for result in results for r in age_summary(result)]
    inventory = {"input_root":str(root), "verified_completed_runs":len(runs), "additional_preserved_attempts":extras,
        "input_hashes_before":before, "manifest_identity_sha256":manifest["identity_sha256"],
        "recorded_source":manifest["source"], "source_hash_verification":source, "source_locations":locations,
        "recorded_software":manifest["software"], "source_snapshot_interpretation":"recorded content hashes match current file bytes; uncommitted pilot source is not wholly represented by recorded HEAD",
        "audit_software":{"python":sys.version,"numpy":np.__version__},
        "available":["all twelve sealed artifacts and per-round logs", "pre-decision cache provenance, accepted receipts", "full-population prior queues/p_hat and candidate/selected/accepted IDs", "exclusive outcomes and overlapping flags", "static selected resource reservations and fresh modeled probe costs", "post-repair scored groups, counts and incumbent values", "existing validation trajectories, common E_i and client/tier summaries"],
        "missing":["saved gradient tensor values/pairwise similarities", "raw pre-repair proposals and removed client identities/reasons", "exact unobserved counterfactual coverage/winners", "partial/actual wire bytes", "unrecorded model hashes at every post-aggregation boundary", "unobserved resource costs if no paired arm ever records a client"],
        "derived":["exhaustive before-decision client-round classes", "known/unknown pooled and client-level rates by fixed strata", "first exposure/receipt times", "computation/receipt/round-label/aggregation-version ages", "exact static resource transfer across paired identities", "feasible append checks and positive queue lower bounds, not counterfactual coverage scores"],
        "evidence_scope":"cache lifecycle/accounting/payload consistency verified; partial audit of reasons/gradient drift/counterfactual selection",
        "strata_definition":{"time":"fixed thirds 1-100,101-200,201-300", "candidate_bands":"dyadic integer intervals 0,1,2-3,...,256-300; all defined before audit calculations", "resource_bins":"none invented; original dropout tiers only; continuous resource distributions"},
        "no_training_or_model_imports":True, "reserved_test_examples_accessed":False}
    require(tree_hashes(root) == before, "historical input changed during audit; refuse conclusions")
    inventory["input_hashes_after_equal_before"] = True
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "evidence_inventory.json", inventory)
    (output / "cache_lifecycle.md").write_text(LIFECYCLE)
    (output / "coverage_definition.md").write_text(COVERAGE)
    write_csv(output / "cache_opportunities.csv", [c for r in results for c in r["clients"]])
    write_csv(output / "cache_client_rounds.csv", [c for r in results for c in r["client_rounds"]])
    write_csv(output / "cache_opportunity_strata.csv", strata_rows)
    write_csv(output / "cache_age_summary.csv", age_rows)
    write_csv(output / "cache_age_events.csv", [a for r in results for a in r["ages"]])
    write_csv(output / "cache_receipts.csv", [a for r in results for a in r["receipts"]])
    write_csv(output / "arm_context.csv", contexts)
    write_csv(output / "arm_client_service.csv", [dict(task=x["spec"]["task"],arm=x["spec"]["arm"], client=c["client"],
        tier=c["tier"],feasible=int(c["feasible"]),candidates=int(c["candidates"]),invited=int(c["invited"]),
        accepted=int(c["accepted"]),accepted_examples=int(c["accepted_examples"]),
        accepted_per_feasible=ratio(int(c["accepted"]),int(c["feasible"]))) for x in runs for c in x["clients"]])
    write_json(output / "cache_search_summary.json", [{"summary":r["summary"],"rounds":r["search"]} for r in results])
    write_json(output / "findings.json", findings(results, contexts, locations))
    (output / "AUDIT_REPORT.md").write_text(render_report(results, contexts, age_rows, strata_rows, inventory))
    require(tree_hashes(root) == before, "historical input changed while exporting; audit output is not certified")
    write_json(output / "audit_manifest.json", {"historical_files_unchanged":True,"input_manifest_sha256":sha(root/"manifest.json"),
        "audit_utility_sha256":sha(Path(__file__)), "output_hashes":tree_hashes(output)})
    return {"output_directory":str(output),"verified_runs":12,"historical_files_unchanged":True,
        "correctness_defects_established":0,"cache_runs":[r["summary"] for r in results]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.input,args.output), indent=2))


if __name__ == "__main__":
    main()
