#!/bin/bash
# Print the commands that create and register Custodiet's signing keys (docs/KEY_CUSTODY.md).
# This script creates nothing: the key holder reads the commands and runs them.
set -eu
host=$(hostname -s 2>/dev/null || echo host)
cat <<EOF
# Battery key (signs tool certificates, run reports, receipts, declaration and lemma certificates on this machine):
mkdir -p ~/.config/custodes/keys && chmod 700 ~/.config/custodes/keys
ssh-keygen -t ed25519 -C battery@${host} -f ~/.config/custodes/keys/battery

# Release key (the author's; signs everything a release run signs: tool certificates, reports, receipts and
# declaration certificates). Choose the path; keep it off producer machines:
ssh-keygen -t ed25519 -C release@author -f <path chosen by the author>

# Release key fingerprint pin (outside every checkout; the runner trusts the release@author line of
# keys/allowed_signers only if its key has this fingerprint). On every machine that makes or accepts release runs:
mkdir -p ~/.config/custodes && chmod go-w ~/.config/custodes
ssh-keygen -lf <release key>.pub | cut -d' ' -f2 > ~/.config/custodes/release.fpr
chmod 644 ~/.config/custodes/release.fpr
# Rotation: change the release@author line of keys/allowed_signers, this pin and the repository variable
# RELEASE_KEY_PIN of the public mirror (read by .github/workflows/pypi.yml) together.

# Challenge owner key (signs challenge locks):
ssh-keygen -t ed25519 -C owner@author -f <path chosen by the owner>

# Register the public halves (one line each) in keys/allowed_signers, then commit:
echo "battery@${host} namespaces=\"custodes.toolcert/1,custodes.runreport/1,custodes.receipt/1,custodes.declcert/1,custodes.lemmacert/1\" \$(cut -d' ' -f1,2 ~/.config/custodes/keys/battery.pub)" >> keys/allowed_signers
echo "release@author namespaces=\"custodes.toolcert/1,custodes.runreport/1,custodes.receipt/1,custodes.declcert/1\" \$(cut -d' ' -f1,2 <release key>.pub)" >> keys/allowed_signers
echo "owner@author namespaces=\"custodes.challenge-lock/1\" \$(cut -d' ' -f1,2 <owner key>.pub)" >> keys/allowed_signers

# Sign the challenge lock with the owner key:
python -m custodes_cert.sign sign --kind challenge-lock --key <owner key> challenges/<target>/challenges.lock
EOF
