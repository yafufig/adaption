"""Run a command with one locally supplied Adaption credential."""

import argparse
import os
import shutil
import subprocess
import sys


SERVICE = "yafufig.adaption"
SLOTS = range(1, 5)


def keychain_command(slot):
    security = shutil.which("security") if sys.platform == "darwin" else None
    if security:
        return [security, "find-generic-password", "-s", SERVICE, "-a", f"slot-{slot}"]
    return None


def configured(slot, *, reveal=False):
    key = os.getenv(f"ADAPTION_API_KEY_{slot}") or (os.getenv("ADAPTION_API_KEY") if slot == 1 else None)
    if key:
        return key if reveal else True
    command = keychain_command(slot)
    if not command:
        return None
    if not reveal:
        result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return result.returncode == 0
    result = subprocess.run([*command, "-w"], capture_output=True, text=True)
    return result.stdout.rstrip("\r\n") if result.returncode == 0 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--check", action="store_true", help="List configured slots without reading their values.")
    operation.add_argument("--store", type=int, choices=SLOTS, help="Prompt privately to store a key in macOS Keychain.")
    operation.add_argument("--slot", type=int, choices=SLOTS, help="Select a slot for the supplied command.")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command

    if args.check:
        if command:
            parser.error("--check does not take a command")
        for slot in SLOTS:
            print(f"Slot {slot}: {'configured' if configured(slot) else 'missing'}")
        return 0

    if args.store:
        if command:
            parser.error("--store does not take a command")
        lookup = keychain_command(args.store)
        if not lookup:
            parser.error("--store requires macOS Keychain; supply slot variables from a local secret manager")
        if not sys.stdin.isatty():
            parser.error("Run --store in an interactive terminal so that Keychain can prompt for the key")
        return subprocess.run([lookup[0], "add-generic-password", "-U", *lookup[2:], "-w"]).returncode

    if not command:
        parser.error("--slot requires a command after --")
    key = configured(args.slot, reveal=True)
    if not key:
        parser.error(f"Slot {args.slot} is missing; configure it in the local environment or Keychain")
    environment = os.environ.copy()
    for slot in SLOTS:
        environment.pop(f"ADAPTION_API_KEY_{slot}", None)
    environment["ADAPTION_API_KEY"] = key
    try:
        os.execvpe(command[0], command, environment)
    except OSError as error:
        parser.exit(status=1, message=f"Cannot start command: {error.strerror}\n")


if __name__ == "__main__":
    sys.exit(main())
