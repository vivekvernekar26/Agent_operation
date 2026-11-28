"""
eval_all.py - Test harness for Operation Dead Drop.

Usage:
    python eval_all.py

Runs the agent on:
  - map_A and map_B (practice maps)
  - ~200 randomly generated maps

Logs survival rate, extraction rate, and average actions used.
"""

import os
import sys
import json
import random
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from sim import Sim, MP, SIZE
import agent


def make_random_map(seed=None):
    """
    Generate a random map JSON dict.
    Rules: 3-5 mines, 1 file. MP=(1,1), (1,2), (2,1) always clear.
    Returns dict.
    """
    rng = random.Random(seed)
    forbidden = {(1, 1), (1, 2), (2, 1)}
    all_cells = [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)]
    available = [c for c in all_cells if c not in forbidden]

    n_mines = rng.randint(3, 5)
    chosen = rng.sample(available, n_mines + 1)
    mines = chosen[:n_mines]
    file_cell = chosen[n_mines]

    return {
        "size": SIZE,
        "mp": [1, 1],
        "mines": [list(m) for m in mines],
        "file": list(file_cell),
        "actions": 100
    }


def run_on_map(map_json_path, map_dir, data_dir, timeout=30):
    """Run the agent on a map and return summary dict."""
    try:
        sim = Sim(map_json_path, map_dir, data_dir)
        agent.run(sim)
        return sim.summary()
    except Exception as e:
        return {"error": str(e), "file_extracted": False, "agent_alive": False,
                "actions_used": 100, "actions_left": 0}


def main():
    data_dir = os.path.join(HERE, "data")
    maps_dir = os.path.join(HERE, "maps")

    results = []

    # --- Practice maps ---------------------------------------------------
    for map_name in ["map_A", "map_B"]:
        map_json = os.path.join(maps_dir, map_name + ".json")
        map_dir = os.path.join(maps_dir, map_name)
        print(f"\n{'='*40}")
        print(f"Running on {map_name}...")
        summary = run_on_map(map_json, map_dir, data_dir)
        summary["map"] = map_name
        summary["random"] = False
        results.append(summary)
        print(f"  Result: {summary}")

    # --- Random maps -----------------------------------------------------
    n_random = 200
    print(f"\n{'='*40}")
    print(f"Running on {n_random} random maps...")

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a minimal data dir symlink (for intel/signals which are map-specific)
        rand_map_dir = os.path.join(tmpdir, "rand_map")
        os.makedirs(rand_map_dir, exist_ok=True)

        # Create dummy map-specific files so intel/signals don't crash
        dummy_intel = "report_id,row,col,claim,source,age_hrs,corroborations,signal\n"
        dummy_pings = "ping_id,x,y\n"
        dummy_posts = "post_id,row,col,foliage,strength_dbm\n"
        for fname, content in [
            ("intel_live.csv", dummy_intel),
            ("sigint_pings.csv", dummy_pings),
            ("listening_posts.csv", dummy_posts)
        ]:
            with open(os.path.join(rand_map_dir, fname), "w") as f:
                f.write(content)

        survived = 0
        extracted = 0
        total_actions = 0

        for seed in range(n_random):
            map_data = make_random_map(seed)
            map_json_path = os.path.join(tmpdir, f"map_{seed}.json")
            with open(map_json_path, "w") as f:
                json.dump(map_data, f)

            summary = run_on_map(map_json_path, rand_map_dir, data_dir)
            summary["map"] = f"random_{seed}"
            summary["random"] = True
            results.append(summary)

            if summary.get("agent_alive", False):
                survived += 1
            if summary.get("file_extracted", False):
                extracted += 1
            total_actions += summary.get("actions_used", 100)

            if (seed + 1) % 50 == 0:
                print(f"  {seed+1}/{n_random}: survival={survived/(seed+1):.2%} "
                      f"extraction={extracted/(seed+1):.2%} "
                      f"avg_actions={total_actions/(seed+1):.1f}")

    # --- Summary ---------------------------------------------------------
    print(f"\n{'='*40}")
    print("FINAL SUMMARY")
    print(f"{'='*40}")

    practice = [r for r in results if not r.get("random")]
    random_runs = [r for r in results if r.get("random")]

    for r in practice:
        print(f"\n[{r['map']}]")
        print(f"  Extracted: {r.get('file_extracted')}  Alive: {r.get('agent_alive')}"
              f"  Actions used: {r.get('actions_used')}  Left: {r.get('actions_left')}")

    if random_runs:
        n = len(random_runs)
        surv = sum(1 for r in random_runs if r.get("agent_alive", False)) / n
        extr = sum(1 for r in random_runs if r.get("file_extracted", False)) / n
        avg_a = sum(r.get("actions_used", 100) for r in random_runs) / n
        print(f"\n[Random {n} maps]")
        print(f"  Survival rate:   {surv:.2%}")
        print(f"  Extraction rate: {extr:.2%}")
        print(f"  Avg actions:     {avg_a:.1f}")

    # Save results JSON
    out_path = os.path.join(HERE, "eval_results.json")
    with open(out_path, "w") as f:
        json.dump(results[:10], f, indent=2)  # Save first 10 for brevity
    print(f"\nFull results saved to {out_path} (first 10 shown)")


if __name__ == "__main__":
    main()
