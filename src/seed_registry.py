# This module is the seed registry of Stage 3. Run it from the repo root:
#   python src/seed_registry.py
#   python src/seed_registry.py --write-json results/raw/stage3-seeds/seed_registry.json
#
# It lists every seed of the earlier scripts and of Stage 3, each with its role. Then it checks that no two roles
# share a seed by accident. A market with the seed s gives its random generators the seeds s, s + 1, s + 2 and s + 3.
# So for every market seed I check all four of these generator seeds. The other seeds, for random quotes, for the
# action noise of sampled PPO, for initialisations and for probe draws, are single streams, and I check them as they are.
# Some seeds are shared on purpose: the four arms A, B, C and D of one pair use the same training seed, and every
# policy plays the same test markets. I record this sharing, and the check allows only the sharing that is recorded.
#
# I take market_seeds and the seeds of Stage 2 from my own scripts/check_env.py, and the seeds of the DP checks from
# my own scripts/dp_reference.py. I do not change scripts/check_env.py. Its SHA-256 is printed and saved with the
# registry, so I can see that it is still the frozen file.
# The Stage 3 seeds are the ones written in Plan.md.

import argparse
import ast
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK_ENV_PATH = ROOT / "scripts" / "check_env.py"
DP_REFERENCE_PATH = ROOT / "scripts" / "dp_reference.py"

schema_version = 1
ARMS = ["A", "B", "C", "D"]


def load_check_env():
    """Imports scripts/check_env.py as it is, also when this module is imported as src.stage3_seeds."""
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import check_env
    return check_env


def read_constants(path, names):
    """Reads constants from a script without running it. scripts/dp_reference.py imports scipy, which the registry
    does not need, so I read its seed constants from the source with ast."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in names:
                found[node.targets[0].id] = ast.literal_eval(node.value)
    missing = [name for name in names if name not in found]
    if missing:
        raise ValueError(f"{path.name} does not define {missing}.")
    return found


def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spaced(first, last, step):
    """Returns [first, first + step, ..., last]. It stops if last is not reached exactly."""
    values = list(range(first, last + 1, step))
    if not values or values[-1] != last:
        raise ValueError(f"The range {first} to {last} with step {step} does not end at {last}.")
    return values


def role(name, stage, kind, seeds, source, description, shared_with=(), arms=None,
         separate_runs_may_overlap=False):
    return {"role": name, "stage": stage, "kind": kind, "seeds": list(seeds), "source": source,
            "description": description, "shared_with": list(shared_with), "arms": arms,
            "separate_runs_may_overlap": separate_runs_may_overlap}


def build_registry():
    """Returns the list of roles. kind is "market" for a market seed, which uses s to s + 3, or "stream" for a
    single random stream. shared_with names the roles that use the same seeds on purpose."""
    env = load_check_env()
    dp = read_constants(DP_REFERENCE_PATH, ["CHECK_SEED_BASE", "CHECK_SEED_STEP", "TRAIN_SEEDS"])
    pilot = read_constants(ROOT / "scripts" / "ppo_pilot.py", ["TRAIN_SEED", "EVAL_SEED"])
    cj = read_constants(ROOT / "scripts" / "reproduce_cj.py", ["DEFAULT_SEED"])
    train_script = read_constants(ROOT / "scripts" / "ppo_train.py", ["PROBE_ACTION_SEED"])

    if list(dp["TRAIN_SEEDS"]) != list(env.TRAIN_SEEDS):
        raise ValueError(f"scripts/dp_reference.py has the training seeds {dp['TRAIN_SEEDS']}, "
                         f"but scripts/check_env.py has {env.TRAIN_SEEDS}.")
    if dict(env.market_seeds(1000)) != {"initial_inventory": 1000, "midprice_model": 1001,
                                        "arrival_model": 1002, "fill_probability_model": 1003}:
        raise ValueError("market_seeds of scripts/check_env.py no longer gives s, s + 1, s + 2 and s + 3.")

    step = env.TEST_SEED_STEP
    stage2_test = [env.TEST_SEED_BASE + step * i for i in range(env.N_TEST_MARKETS)]
    stage2_random = [env.RANDOM_QUOTE_SEED_BASE + step * i for i in range(env.N_TEST_MARKETS)]
    probe_random = env.RANDOM_QUOTE_SEED_BASE + step * env.N_TEST_MARKETS   # the next seed of this row, see ppo_eval.py
    dp_base, dp_step = dp["CHECK_SEED_BASE"], dp["CHECK_SEED_STEP"]
    dp_checks = [dp_base + k * dp_step for k in range(5)]                  # settings, CJ agent, two one-step checks, bounds
    dp_play = [dp_base + (10 + n) * dp_step for n in range(5)]             # one market for each of the five policies

    stage3_train = spaced(6000, 15000, 1000)
    stage3_extension = spaced(16000, 20000, 1000)
    stage3_test = [60_000_000 + 10_000 * i for i in range(10)]
    stage3_random = [80_000_000 + 10_000 * i for i in range(10)]
    stage3_noise = [81_000_000 + 10_000 * i for i in range(10)]

    roles = [
        # Earlier scripts
        role("stage2_training", "stage2", "market", env.TRAIN_SEEDS, "scripts/check_env.py TRAIN_SEEDS",
             "training seeds of Stage 2, for gamma 0.99 and gamma 1. A seed sets the market and PPO."),
        role("stage2_development", "stage2", "market", [env.DEV_SEED], "scripts/check_env.py DEV_SEED",
             "development market of the learning curves."),
        role("stage2_test", "stage2", "market", stage2_test, "scripts/check_env.py TEST_SEED_BASE",
             "test markets of the held-out Stage 2 test."),
        role("stage2_probe", "stage2", "market", [env.PROBE_SEED], "scripts/check_env.py PROBE_SEED",
             "markets that only check the code."),
        role("stage2_random_quotes", "stage2", "stream", stage2_random,
             "scripts/check_env.py RANDOM_QUOTE_SEED_BASE", "random quotes in the Stage 2 test markets."),
        role("stage2_probe_random_quotes", "stage2", "stream", [probe_random],
             "scripts/ppo_eval.py PROBE_RANDOM_QUOTE_SEED", "random quotes in the probe market."),
        role("environment_check", "earlier", "market", [env.SEED], "scripts/check_env.py SEED",
             "market of the environment check. It has the same number as the pilot training.",
             shared_with=["pilot_training"]),
        role("pilot_training", "earlier", "market", [pilot["TRAIN_SEED"]], "scripts/ppo_pilot.py TRAIN_SEED",
             "training market of the pilot. It has the same number as the environment check.",
             shared_with=["environment_check"]),
        role("pilot_evaluation", "earlier", "market", [pilot["EVAL_SEED"]], "scripts/ppo_pilot.py EVAL_SEED",
             "evaluation market of the pilot."),
        role("cj_reproduction", "earlier", "market", [cj["DEFAULT_SEED"]] + list(range(1, 13)),
             "scripts/reproduce_cj.py DEFAULT_SEED and Plan.md", "CJ notebook seed 410 and the single-rollout seeds 1 to 12. These are separate runs, and the seeds 1 to 12 "
             "are less than 4 apart, so their generator seeds overlap each other.",
             separate_runs_may_overlap=True),
        role("probe_actions", "earlier", "stream", [train_script["PROBE_ACTION_SEED"]],
             "scripts/ppo_train.py PROBE_ACTION_SEED", "draws that check the action path."),
        role("dp_checks", "dp", "market", dp_checks, "scripts/dp_reference.py CHECK_SEED_BASE",
             "markets of the DP checks: settings, CJ agent, two one-step checks and the inventory bounds."),
        role("dp_play", "dp", "market", dp_play, "scripts/dp_reference.py CHECK_SEED_BASE + 10 * CHECK_SEED_STEP",
             "markets that play the five reference policies in mbt_gym."),
        # Stage 3 development
        role("stage3_development", "stage3", "market", [20_000_000, 21_000_000], "Plan.md",
             "development runs before the main runs."),
        role("stage3_calibration_initialisations", "stage3", "stream", spaced(22_000_000, 22_004_000, 1000),
             "Plan.md", "initialisations of the matched-start calibration."),
        role("stage3_probe_sampling", "stage3", "stream", spaced(23_000_000, 23_003_000, 1000),
             "Plan.md", "draws of the matched-start probe."),
        # Stage 3 test
        role("stage3_test", "stage3", "market", stage3_test, "Plan.md", "test markets of Stage 3."),
        role("stage3_random_quotes", "stage3", "stream", stage3_random, "Plan.md",
             "random quotes in the Stage 3 test markets."),
        role("stage3_sampled_action_noise", "stage3", "stream", stage3_noise, "Plan.md",
             "action noise of sampled PPO in the Stage 3 test markets."),
    ]
    # Stage 3 training: one role for each arm. The arms of one pair use the same seed on purpose.
    for label, seeds, text in [("training", stage3_train, "paired training seeds"),
                               ("extension", stage3_extension, "extension seeds, only if I decide to run them")]:
        names = [f"stage3_{label}_arm_{arm}" for arm in ARMS]
        for arm, name in zip(ARMS, names):
            roles.append(role(name, "stage3", "market", seeds, "Plan.md",
                              f"{text} of arm {arm}. A seed sets the market and PPO.",
                              shared_with=[other for other in names if other != name], arms=[arm]))
    return roles


def stream_values(entry, market_seeds):
    """Returns the seeds that a role really uses, as a list of (value, text). A market seed gives four values."""
    values = []
    for seed in entry["seeds"]:
        if entry["kind"] == "market":
            for purpose, value in market_seeds(seed).items():
                values.append((value, f"{entry['role']} market {seed} {purpose}"))
        elif entry["kind"] == "stream":
            values.append((seed, f"{entry['role']} stream {seed}"))
        else:
            raise ValueError(f"The role {entry['role']} has the unknown kind {entry['kind']}.")
    return values


def check_registry(roles, market_seeds):
    """Stops with ValueError if a role lists a seed twice, or if two roles share a seed that is not shared on purpose.
    The duplicates are counted in lists, so a seed that is written twice is found."""
    names = [entry["role"] for entry in roles]
    for name in names:
        if names.count(name) > 1:
            raise ValueError(f"The role {name} is registered twice.")
    by_name = {entry["role"]: entry for entry in roles}

    # The recorded sharing must go both ways and must use the same seeds.
    for entry in roles:
        for other in entry["shared_with"]:
            if other not in by_name:
                raise ValueError(f"The role {entry['role']} shares seeds with {other}, which is not registered.")
            if entry["role"] not in by_name[other]["shared_with"]:
                raise ValueError(f"{entry['role']} shares seeds with {other}, but {other} does not say so.")
            if list(entry["seeds"]) != list(by_name[other]["seeds"]):
                raise ValueError(f"{entry['role']} and {other} share seeds on purpose, but their seeds differ.")

    # Duplicates inside one role
    for entry in roles:
        seeds = list(entry["seeds"])
        for seed in seeds:
            if seeds.count(seed) > 1:
                raise ValueError(f"The role {entry['role']} lists the seed {seed} twice.")
        if not entry["separate_runs_may_overlap"]:
            values = [value for value, _ in stream_values(entry, market_seeds)]
            for value in values:
                if values.count(value) > 1:
                    raise ValueError(f"The role {entry['role']} uses the seed {value} twice.")

    # Collisions between two roles, including a partial overlap of s to s + 3
    used = {}
    for entry in roles:
        for value, text in stream_values(entry, market_seeds):
            used.setdefault(value, []).append((entry["role"], text))
    shared_values = set()
    for value in sorted(used):
        owners = used[value]
        owner_roles = []
        for name, _ in owners:
            if name not in owner_roles:
                owner_roles.append(name)
        if len(owners) > len(owner_roles) and not all(by_name[name]["separate_runs_may_overlap"] for name in owner_roles):
            raise ValueError(f"The seed {value} is used twice inside one role: {[text for _, text in owners]}.")
        for i, first in enumerate(owner_roles):
            for second in owner_roles[i + 1:]:
                if second in by_name[first]["shared_with"]:
                    shared_values.add(value)
                    continue
                texts = [text for name, text in owners if name in (first, second)]
                raise ValueError(f"The seed {value} is used by two roles: {texts[0]} and {texts[1]}.")
    return {"distinct_seed_values": len(used), "shared_on_purpose": len(shared_values)}


def run_self_tests(roles, market_seeds):
    """The real registry must pass. Then I change copies of it so that they must fail, and check that they do."""
    import copy
    passed = ["the real registry passes"]

    def must_fail(label, changed):
        try:
            check_registry(changed, market_seeds)
        except ValueError as error:
            passed.append(f"{label}: stopped with \"{error}\"")
            return
        raise ValueError(f"Self-test failed: {label} was not found.")

    def find(changed, name):
        return next(entry for entry in changed if entry["role"] == name)

    # A market seed whose last generator seed s + 3 is the first seed of another market
    changed = copy.deepcopy(roles)
    find(changed, "stage3_development")["seeds"] = [20_000_000, 20_000_003]
    must_fail("a market overlap of one seed (s + 3 = s2)", changed)

    # The same seed written twice in one role
    changed = copy.deepcopy(roles)
    find(changed, "stage3_test")["seeds"].append(60_000_000)
    must_fail("a duplicate entry in one role", changed)

    # A stream that falls inside the generator seeds of a market
    changed = copy.deepcopy(roles)
    find(changed, "stage3_random_quotes")["seeds"][0] = 60_000_002
    must_fail("a stream inside a market block", changed)

    # Two arms with seeds that differ, although they are recorded as shared
    changed = copy.deepcopy(roles)
    find(changed, "stage3_training_arm_B")["seeds"][0] = 6001
    must_fail("arms that should share a seed but do not", changed)

    # A Stage 3 training seed that is a Stage 2 training seed
    changed = copy.deepcopy(roles)
    for arm in ARMS:
        find(changed, f"stage3_training_arm_{arm}")["seeds"][0] = 5000
    must_fail("a Stage 3 training seed equal to a Stage 2 training seed", changed)
    return passed


def manifest(roles, market_seeds, summary, self_tests):
    entries = []
    for entry in roles:
        item = dict(entry)
        item["n_seeds"] = len(entry["seeds"])
        item["generator_seeds"] = [value for value, _ in stream_values(entry, market_seeds)]
        item["n_generator_seeds"] = len(item["generator_seeds"])
        entries.append(item)
    return {
        "schema_version": schema_version,
        "market_seed_rule": "a market with the seed s uses the generator seeds s, s + 1, s + 2 and s + 3",
        "check_env_sha256": sha256_of(CHECK_ENV_PATH),
        "dp_reference_sha256": sha256_of(DP_REFERENCE_PATH),
        "n_roles": len(entries),
        "distinct_seed_values": summary["distinct_seed_values"],
        "shared_on_purpose": summary["shared_on_purpose"],
        "roles": entries,
        "self_tests": self_tests,
    }


def seed_text(seeds):
    steps = [b - a for a, b in zip(seeds, seeds[1:])]
    if len(seeds) <= 6 or len(set(steps)) != 1 or steps[0] <= 0:
        return ", ".join(f"{seed:,}" for seed in seeds)
    return f"{seeds[0]:,} to {seeds[-1]:,}, step {steps[0]:,} ({len(seeds)} seeds)"


def main():
    parser = argparse.ArgumentParser(description="Check the seed registry of Stage 3.")
    parser.add_argument("--write-json", metavar="PATH", help="write the registry to this JSON file")
    args = parser.parse_args()

    env = load_check_env()
    roles = build_registry()
    summary = check_registry(roles, env.market_seeds)
    self_tests = run_self_tests(roles, env.market_seeds)
    data = manifest(roles, env.market_seeds, summary, self_tests)

    print("Experiment seed registry")
    print(f"{'role':<38}{'kind':<8}{'seeds':>6}{'used':>6}  seed numbers")
    for item in data["roles"]:
        print(f"{item['role']:<38}{item['kind']:<8}{item['n_seeds']:>6}{item['n_generator_seeds']:>6}  "
              f"{seed_text(item['seeds'])}")
    print(f"roles: {data['n_roles']}, distinct seed values used: {summary['distinct_seed_values']}, "
          f"seed values shared on purpose: {summary['shared_on_purpose']}")
    print("shared on purpose:")
    for item in data["roles"]:
        if item["shared_with"]:
            print(f"  {item['role']} shares its seeds with {', '.join(item['shared_with'])}")
    print(f"SHA-256 of scripts/check_env.py: {data['check_env_sha256']}")
    for text in self_tests:
        print(f"self-test passed: {text}")
    print("Check passed: no role uses a seed twice, and no two roles share a seed unless it is shared on purpose.")

    if args.write_json:
        path = Path(args.write_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
