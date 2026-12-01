"""Measure reproducible simulated behavior checks, without sending network traffic."""
import argparse
import json
from random import Random
from statistics import mean

from Support.frontend.autonomous_lab import FleetDetector, NORMAL_DELAY, TelemetrySchedule


def run(rng, duration, *, change, stress=None):
    schedule = TelemetrySchedule(0, rng, NORMAL_DELAY, simulated_change=change)
    detector = FleetDetector(0)
    while schedule.next_time < duration:
        now = schedule.next_time
        for device, payload in schedule.readings(now):
            observations = 1
            size = len(payload)
            if stress == "packet_loss" and rng.random() < .1:
                continue
            if stress == "camera_motion" and device == "camera" and 20 <= now < 22:
                observations = 3
            if stress == "firmware_like_update" and device == "camera" and 20 <= now < 28:
                size += 90
            if stress == "gradual_size_drift" and device == "thermostat":
                size += int(max(0, now - 10) * .8)
            for _ in range(observations):
                detector.observe(device, size, now)
    detector.advance(duration)
    return schedule, detector.snapshot()


def evaluate(seed):
    rng = Random(seed)
    by_type = {}
    detect_times = []
    isolation_times = []
    requires_approval = 0
    misclassified = missed = 0
    for _ in range(50):
        schedule, result = run(Random(rng.getrandbits(64)), 140, change=True)
        group = by_type.setdefault(schedule.category, {"cases": 0, "correct": 0})
        group["cases"] += 1
        incident = result["incident"]
        if incident is None:
            missed += 1
            continue
        if incident["device_key"] != schedule.profile.key or incident["category"] != schedule.category:
            misclassified += 1
            continue
        group["correct"] += 1
        when = {event["name"]: event["seconds"] for event in incident["timeline"]}
        detect_times.append(when["confirmed"] - schedule.first_changed_reading)
        requires_approval += int(incident["approval_required"])
        if "isolated" in when:
            isolation_times.append(when["isolated"] - schedule.first_changed_reading)
    _, normal = run(Random(seed), 24 * 3600, change=False)
    stress_tests = {}
    for case in ("camera_motion", "firmware_like_update", "gradual_size_drift", "packet_loss"):
        _, result = run(Random(seed), 100, change=False, stress=case)
        stress_tests[case] = result["confirmed_count"]
    return {
        "source": "simulated readings and timestamps, not attacks or wall-clock network timings",
        "seed": seed, "scenarios": 50, "by_type": by_type,
        "correctly_identified": len(detect_times), "missed": missed, "misclassified": misclassified,
        "mean_seconds_to_detect": round(mean(detect_times), 2) if detect_times else None,
        "automatically_isolated": len(isolation_times), "requires_operator_approval": requires_approval,
        "mean_seconds_to_automatic_isolation": round(mean(isolation_times), 2) if isolation_times else None,
        "normal_simulated_hours": 24, "false_alarms": normal["confirmed_count"],
        "false_alarms_per_simulated_hour": normal["confirmed_count"] / 24,
        "benign_stress_seconds_per_case": 100,
        "benign_stress_false_alarms": stress_tests,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.seed), indent=2))


if __name__ == "__main__":
    main()
