"""Send the local simulator's readings from a separate operating-system process."""
import argparse
from contextlib import ExitStack
from random import Random
import socket
from time import monotonic, sleep

from Support.frontend.autonomous_lab import PROFILES, TelemetrySchedule
from Support.frontend.virtual_testbed import LOOPBACK


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("descriptors", type=int, nargs=len(PROFILES))
    parser.add_argument("--delay", type=float, nargs=2, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--normal-only", action="store_true")
    parser.add_argument("--exclude-devices", nargs="*", default=())
    args = parser.parse_args()
    target = (LOOPBACK, args.port)
    schedule = TelemetrySchedule(
        monotonic(), Random(args.seed), args.delay,
        simulated_change=not args.normal_only, excluded_devices=args.exclude_devices,
    )
    with ExitStack() as resources:
        senders = {
            profile.key: resources.enter_context(socket.socket(fileno=descriptor))
            for profile, descriptor in zip(PROFILES, args.descriptors, strict=True)
        }
        for sender in senders.values():
            if sender.family != socket.AF_INET or sender.type != socket.SOCK_DGRAM or sender.getsockname()[0] != LOOPBACK:
                parser.error("The lab requires inherited loopback UDP sockets.")
        while True:
            for key, payload in schedule.readings(monotonic()):
                senders[key].sendto(payload, target)
            sleep(.025)


if __name__ == "__main__":
    main()
