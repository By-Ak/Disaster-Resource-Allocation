"""
allocator_interface.py  -  start the simulator from the FUSED zone state and let the agents allocate.

Why this file exists: disaster_pz.py normally invents a random disaster in reset(). Here we start the same
simulator from the numbers that came out of fusion/fusion.py (text + photos) instead. disaster_pz.py itself is NOT
changed: DisasterEnvFromState below is a thin copy of DisasterEnv with one extra option in reset().

Lives in allocation_rl/ next to disaster_pz.py, baselines.py, show_allocation.py and mappo_agent.py.
It finds fusion/fusion.py by itself. Trained agents (clean.pt / noisy.pt) are passed in as a file path;
without one it falls back to the greedy rule.

Use:
    from allocator_interface import allocate
    allocate(fused, model_path="results_and_weights/allocator/noisy.pt")      # fused = fusion.fuse(...)
"""
import os
import sys
import numpy as np

# fusion/ is a sibling folder of allocation_rl/
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fusion"))

from disaster_pz import DisasterEnv, NUM_ZONES, IDLE_ACTION, MAX_STEPS, MAX_WAITING_STEPS_COUNTED
from baselines import greedy_policy
from fusion import FIELD_ORDER, ZONE_SECTORS

assert len(ZONE_SECTORS) == NUM_ZONES, "ZONE_SECTORS in fusion.py must list exactly as many sectors as the simulator has zones"

# ---------------- settings (both are modelling choices; say so in the presentation) ----------------
# The simulator computes severity itself from the counts, so the fused severity (text urgency + reported deaths)
# has no direct input. It is used here as "this zone has already waited": severity 0 -> 0 steps, severity 1 -> 4 steps.
# That feeds both the agents' "waiting" feature and the zone's death chance.
URGENCY_BECOMES_WAITING = True

# The agents were trained with confidence between 0.5 and 1.0. The fused confidence can be lower (for example 0.1 for a
# zone with no information). Values outside the trained range are unfamiliar to the agents, so by default they are
# clipped into it. This hides how unsure the system really is; set to False to pass the raw value (and consider retraining).
CLIP_CONFIDENCE_TO_TRAINING_RANGE = True
TRAINING_CONFIDENCE_RANGE = (0.5, 1.0)


class DisasterEnvFromState(DisasterEnv):
    """DisasterEnv that can start from a given situation:  env.reset(seed=0, options={"zone_state": array})
    where array is the 4 x 8 table from fusion.fuse(...)["array"] (columns in the order of fusion.FIELD_ORDER)."""

    def reset(self, seed=None, options=None):
        observations, infos = super().reset(seed=seed, options=options)       # builds everything with a random scenario
        if not options or "zone_state" not in options:
            return observations, infos

        state = np.asarray(options["zone_state"], dtype=float)
        assert state.shape == (NUM_ZONES, len(FIELD_ORDER)), f"zone_state must be {NUM_ZONES} x {len(FIELD_ORDER)}"

        def column(name):
            return state[:, FIELD_ORDER.index(name)]

        # overwrite the random scenario with the real one (raw counts, as the simulator stores them)
        self.trapped_people = np.round(np.clip(column("trapped"), 0, None))
        self.injured_people = np.round(np.clip(column("injured"), 0, None))
        self.food_need = np.clip(column("food_need"), 0, None).astype(float)
        self.road_access = np.round(np.clip(column("road_access"), 0, 1) * 2) / 2            # only 0, 0.5 or 1 exist
        self.damage_extent = np.clip(column("damage_extent"), 0, 1)
        self.dead_people = np.zeros(NUM_ZONES)

        confidence = np.clip(column("confidence"), 0, 1)
        if CLIP_CONFIDENCE_TO_TRAINING_RANGE:
            confidence = np.clip(confidence, *TRAINING_CONFIDENCE_RANGE)
        self.confidence = confidence

        if URGENCY_BECOMES_WAITING:
            self.steps_without_rescue = np.round(np.clip(column("severity"), 0, 1) * MAX_WAITING_STEPS_COUNTED)
        else:
            self.steps_without_rescue = np.zeros(NUM_ZONES)

        return self._build_observations(), infos


def load_policy(model_path):
    if model_path and os.path.exists(model_path):
        from show_allocation import load_trained_policy          # needs torch; reuses your existing loader
        return load_trained_policy(model_path), f"trained agents ({model_path})"
    if model_path:
        print(f"note: trained agents '{model_path}' not found, using the simple greedy rule instead\n")
    return greedy_policy, "simple greedy rule"


UNIT_LABELS = {"rescue": "Rescue team", "medical": "Ambulance", "logistics": "Supply truck"}
ROAD_WORDS = {1.0: "open", 0.5: "partly blocked", 0.0: "BLOCKED"}


def _where(choice):
    return "stays idle" if choice == IDLE_ACTION else f"goes to Sector {', '.join(map(str, ZONE_SECTORS[choice]))}"

def allocate(fused, model_path=None, perception_noise=0.0, seed=0, verbose=True):
    """Runs one episode from the fused situation. Step 1 is the allocation for the situation you reported; the later
    steps show how the agents reallocate as the (simulated) world changes.

    perception_noise=0 means the agents see exactly the fused numbers (they ARE the perceived situation).
    Returns {"first_allocation": {agent: [sector or 'idle', ...]}, "steps": [one dictionary per step: situation, allocation,
    team_reward, trapped_left, injured_left, deaths_so_far], "policy", "total_return", "deaths"}."""
    env = DisasterEnvFromState(perception_noise=perception_noise)
    observations, _ = env.reset(seed=seed, options={"zone_state": fused["array"]})
    policy, policy_name = load_policy(model_path)
    if verbose:
        print(f"decisions by: {policy_name} | perception noise {perception_noise} | seed {seed}")

    steps, total_return, step_number = [], 0.0, 0
    while env.agents:
        step_number += 1
        # the situation the agents are about to decide on (one entry per sector)
        situation = [{"sector": ", ".join(map(str, ZONE_SECTORS[zone])), "damage_extent": round(float(env.damage_extent[zone]), 3),
              "trapped": float(env.trapped_people[zone]), "injured": float(env.injured_people[zone]),
              "food_need": float(env.food_need[zone]), "road_access": float(env.road_access[zone])}
             for zone in range(NUM_ZONES)]
        if verbose:
            title = "FIRST ALLOCATION (your reported situation)" if step_number == 1 else "REALLOCATION (world has changed)"
            print(f"\n=== Step {step_number}/{MAX_STEPS}: {title} ===")
            print(f"  {'Sector':8s}{'Damage':>8s}{'Trapped':>9s}{'Injured':>9s}{'Food need':>11s}   Road")
            for row in situation:
                print(f"  {row['sector']:8s}{row['damage_extent'] * 100:7.0f}%{row['trapped']:9.0f}"
                      f"{row['injured']:9.0f}{row['food_need']:11.0f}   {ROAD_WORDS[row['road_access']]}")

        actions = policy(env, observations)
        choices = {agent: [int(choice) for choice in units] for agent, units in actions.items()}
        if verbose:
            print("  Decisions:")
            for agent, units in choices.items():
                for unit_number, choice in enumerate(units, start=1):
                    print(f"    {UNIT_LABELS[agent]} {unit_number} {_where(choice)}")

        observations, rewards, terminated, truncated, infos = env.step(actions)
        total_return += rewards["rescue"]
        steps.append({
            "step": step_number,
            "situation": situation,                                    # before the decisions
            "choices": choices,                                        # zone numbers (4 = idle)
            "allocation": {agent: ["idle" if c == IDLE_ACTION else ZONE_SECTORS[c] for c in units]
                           for agent, units in choices.items()},       # the same, as sector labels
            "team_reward": float(rewards["rescue"]),
            "trapped_left": float(env.trapped_people.sum()),           # after the decisions and the world's change
            "injured_left": float(env.injured_people.sum()),
            "deaths_so_far": float(env.dead_people.sum()),
        })
        if verbose:
            print(f"  Result: team reward {rewards['rescue']:+.1f} | still trapped {env.trapped_people.sum():.0f}"
                  f" | still injured {env.injured_people.sum():.0f} | deaths so far {env.dead_people.sum():.0f}")

    if verbose:
        print(f"\nFINAL (simulated): total return {total_return:.1f}, deaths {env.dead_people.sum():.0f}")
    return {"first_allocation": steps[0]["allocation"], "steps": steps, "policy": policy_name,
            "total_return": float(total_return), "deaths": float(env.dead_people.sum())}
