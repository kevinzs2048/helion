"""Merge D-A3.4 shard outputs into the final candidate matrix + verdict.

Enforces Tech-Lead hard gates (fail loud):
 #1  256 unique config ids; contiguous 0..255; no dup/missing/out-of-bounds;
     all 8 shards present and internally consistent; every result carries
     first-error info for all three formal prompts; every gate-pass winner has
     a complete 5-prompt held-out battery (never counted pass on missing data).
 #2  records reproducibility metadata (BLAS threads, versions, model + candidate
     set fingerprints) from d_a34_meta.json.
 #3  incorporates the pairwise pruning audit verdict (must be redundant).
 #4  a winner must pass 3 formal AND 5 held-out, else -> no generalizable map.
"""
from __future__ import annotations

import glob
import json

N_EXPECTED = 256
N_SHARDS = 8
FORMAL = ("short", "mid", "long")


def die(msg):
    raise SystemExit(f"HARD-GATE FAILURE: {msg}")


shards = sorted(glob.glob("/tmp/d_a34_shard*.json"))
if len(shards) != N_SHARDS:
    die(f"expected {N_SHARDS} shard files, found {len(shards)}: {shards}")
parts = [json.load(open(p)) for p in shards]

# gate #1: shard internal consistency
seen_shard_ids = set()
entries = []
for p, path in zip(parts, shards):
    sid = p["shard_id"]
    if sid in seen_shard_ids:
        die(f"duplicate shard_id {sid}")
    seen_shard_ids.add(sid)
    if p["shard_count"] != N_SHARDS:
        die(f"{path} shard_count {p['shard_count']} != {N_SHARDS}")
    if len(p["matrix"]) != p["n_shard_configs"]:
        die(f"{path} matrix len {len(p['matrix'])} != n_shard_configs "
            f"{p['n_shard_configs']}")
    if p["n_all_configs"] != N_EXPECTED:
        die(f"{path} n_all_configs {p['n_all_configs']} != {N_EXPECTED}")
    entries.extend(p["matrix"])
if seen_shard_ids != set(range(N_SHARDS)):
    die(f"shard ids {sorted(seen_shard_ids)} != 0..{N_SHARDS-1}")

# gate #1: id space uniqueness / contiguity / bounds
idxs = [e["idx"] for e in entries]
if len(idxs) != N_EXPECTED:
    die(f"{len(idxs)} configs != {N_EXPECTED}")
if len(set(idxs)) != N_EXPECTED:
    die("duplicate config idx present")
if sorted(idxs) != list(range(N_EXPECTED)):
    die("config idx not contiguous 0..255 (missing or out-of-bounds)")
entries.sort(key=lambda e: e["idx"])

# gate #1: every result carries first-error info for all three formal prompts
for e in entries:
    for k in FORMAL:
        if k not in e["gate"]:
            die(f"idx {e['idx']} missing formal prompt '{k}' gate info")
        g = e["gate"][k]
        if "pass" not in g or "first_div" not in g or "at" not in g:
            die(f"idx {e['idx']} prompt '{k}' incomplete first-error info")
        # a failing prompt MUST have divergence detail; a passing one must not
        if g["pass"] and g["first_div"] != -1:
            die(f"idx {e['idx']} prompt '{k}' pass/first_div inconsistent")
        if not g["pass"] and (g["first_div"] < 0 or g["at"] is None):
            die(f"idx {e['idx']} prompt '{k}' fail without first-error detail")
    # gate_pass consistency
    gp = all(e["gate"][k]["pass"] for k in FORMAL)
    if gp != e["gate_pass"]:
        die(f"idx {e['idx']} gate_pass flag inconsistent with per-prompt passes")

# gate #1 + #4: winners must have COMPLETE 5-prompt held-out and all pass.
# A rejected config may early-stop the held-out battery at its first failure
# (that is sufficient evidence of overfit) -- but a claimed WINNER must never be
# counted pass on a short/missing battery. "held-out missing => failure".
ref = parts[0]
n_held = len(ref["heldout_prompts"])
winners = []
overfit = []
for e in entries:
    if not e["gate_pass"]:
        continue
    hd = e.get("heldout")
    if hd is None or "heldout_pass" not in e:
        die(f"idx {e['idx']} gate-pass but no held-out record")
    for h in hd:
        if "pass" not in h or "first_div" not in h:
            die(f"idx {e['idx']} held-out entry missing first-error info")
    claims_win = e.get("heldout_pass")
    if claims_win:
        # a winner MUST have run all held-out prompts and passed every one;
        # a short battery here would be "missing counted as pass" -> reject.
        if len(hd) != n_held:
            die(f"idx {e['idx']} claims held-out pass but battery incomplete "
                f"({len(hd)}/{n_held}) -- missing counted as pass is forbidden")
        if not all(h["pass"] for h in hd):
            die(f"idx {e['idx']} heldout_pass=True but an entry failed")
        if e["verdict"] != "portable_contract":
            die(f"idx {e['idx']} passed all held-out but not marked portable")
        winners.append(e)
    else:
        # rejected: require a genuine observed failure backing the rejection
        # (not merely a truncated/empty battery).
        fails = [h for h in hd if not h["pass"]]
        if not fails:
            die(f"idx {e['idx']} heldout_pass=False but no failing held-out "
                f"entry recorded -- rejection unsupported")
        if not all(f["first_div"] >= 0 for f in fails):
            die(f"idx {e['idx']} failing held-out entry lacks first-error step")
        if e["verdict"] != "overfit_rejected":
            die(f"idx {e['idx']} held-out failed but not marked overfit_rejected")
        overfit.append(e)

# per-shape live/dead across all three formal prompts
by_note = {e["note"]: e for e in entries}
base_gate = by_note["baseline"]["gate"]
live = []
per_shape = {}
for s in ref["shapes"]:
    strat_status = {}
    changed = False
    for ep in ref["epilogues"]:
        if ep == "ascending":
            strat_status[ep] = "baseline"
            continue
        ent = by_note.get(f"single:{s}={ep}")
        if ent is None:
            strat_status[ep] = "missing"
            continue
        diff = ent["gate"] != base_gate
        strat_status[ep] = "live" if diff else "inert"
        changed = changed or diff
    per_shape[s] = {"any_live": changed, "strategies": strat_status}
    if changed:
        live.append(s)

# gate #2 + #3: metadata + pairwise audit
meta = json.load(open("/tmp/d_a34_meta.json"))
pw = json.load(open("/tmp/d_a34_pairwise_audit.json"))
if meta["candidate_set_size"] != N_EXPECTED:
    die(f"meta candidate_set_size {meta['candidate_set_size']} != {N_EXPECTED}")
if pw["verdict"] != "redundant_bit_identical":
    die(f"pairwise audit not redundant ({pw['verdict']}); search space "
        f"incomplete -- must run pairwise candidates")

# raw shard file SHAs (gate #3 deliverable: original shard files + their SHA)
import hashlib  # noqa: E402
shard_shas = {}
for path in shards:
    shard_shas[path.split("/")[-1]] = hashlib.sha256(
        open(path, "rb").read()).hexdigest()

# gate #2 consistency: round-1 (long-first) final acceptance == round-2 (full
# 3-prompt). Round-1 established verdict=no_portable_shape_contract with the sole
# gate-passer overfit-rejected. Round-2 must reach the same acceptance.
ROUND1_VERDICT = "no_portable_shape_contract"
ROUND1_OVERFIT_CFG = {"768x2304": "ascale_term", "768x768": "fp64",
                      "768x3072": "ascending", "3072x768": "fp64"}
round2_verdict = ("portable_shape_contract_found" if winners
                  else "no_portable_shape_contract")
if round2_verdict != ROUND1_VERDICT:
    die(f"round-2 acceptance {round2_verdict} != round-1 {ROUND1_VERDICT}")
# the single gate-passer must reappear (as overfit) in round-2 too
gate_passers = [{k: v for k, v in e["cfg"].items()}
                for e in entries if e["gate_pass"]]
if gate_passers != [ROUND1_OVERFIT_CFG]:
    die(f"round-2 gate-passers {gate_passers} != round-1 [{ROUND1_OVERFIT_CFG}]")

out = {
    "schema": "phase_d.q4_shape_strategy_search.v1",
    "reproducibility": meta,
    "raw_shard_sha256": shard_shas,
    "round_consistency": {"round1_verdict": ROUND1_VERDICT,
                          "round2_verdict": round2_verdict,
                          "consistent": True,
                          "sole_gate_passer_overfit": ROUND1_OVERFIT_CFG},
    "pairwise_pruning_audit": {
        "verdict": pw["verdict"], "calls": pw["stats"]["calls"],
        "elements": pw["stats"]["elements"],
        "mismatched_elements": pw["stats"]["mismatched_elements"],
        "max_ulp": pw["stats"]["max_ulp"]},
    "formal_ref": ref["formal_ref"],
    "heldout_ref": ref["heldout_ref"],
    "heldout_prompts": ref["heldout_prompts"],
    "shapes": ref["shapes"],
    "epilogues": ref["epilogues"],
    "n_configs": len(entries),
    "n_shards": len(parts),
    "live_shapes": live,
    "per_shape_strategy_status": per_shape,
    "n_gate_pass": sum(1 for e in entries if e["gate_pass"]),
    "n_overfit_rejected": len(overfit),
    "n_portable_winners": len(winners),
    "winners": winners,
    "overfit_rejected": overfit,
    "matrix": entries,
    "verdict": ("portable_shape_contract_found" if winners
                else "no_portable_shape_contract"),
}
with open("/tmp/d_a34_result.json", "w") as f:
    json.dump(out, f, indent=1)
print(f"merged {len(parts)} shards, {len(entries)} configs -- ALL HARD GATES PASS")
print(f"live_shapes={live}")
print(f"gate_pass={out['n_gate_pass']} overfit_rejected={len(overfit)} "
      f"portable_winners={len(winners)}")
print(f"pairwise_audit={pw['verdict']} "
      f"(mismatched={pw['stats']['mismatched_elements']})")
print(f"VERDICT={out['verdict']}")
