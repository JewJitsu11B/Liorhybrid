# Papers

Papers by Sam Leizerman whose formal parts were checked with the tools of this project. Each folder holds the PDF, a
README that says what is proved and what is assumed, and archives with the LaTeX source, the figures, the scripts and,
where there are any, the Lean files.

| Folder | Paper | State |
|---|---|---|
| [`lior_theory/`](lior_theory/) | Lior Theory: A Closed Field Theory of Matter, Quanta, Gauge Fields, Gravity and Memory; with a reader's edition | final, signed 30 December 2026 |
| [`lior_lattice/`](lior_lattice/) | The Lior Lattice: The Standard Model along an Ordered Chain of Exceptional and Clifford Algebras | final, signed 30 December 2026 |
| [`fiber_of_the_marginalization_map/`](fiber_of_the_marginalization_map/) | The Fiber of the Marginalization Map: Sheaves, Copulas and Bayesian Weighting as Steps of One Reconstruction Problem | final, signed 31 December 2026 |
| [`dynamics_record/`](dynamics_record/) | What the Dynamics of Causal Accumulation Cannot Be | research record, closed 26 December 2026 |

The papers have not been refereed by a journal. The checks named in them were made by automated readers.

## Checking the files

In each folder: `sha256sum -c --ignore-missing SHA256SUMS`. In `lior_theory/` the option is needed because
`Lior_Theory_certificates.zip` is stored unpacked, as the folder `certificates/`; the archive itself is in the Zenodo
record 10.5281/zenodo.25674081.

The records in `lior_theory/certificates/` are signed. The public keys are in `custodes/keys/allowed_signers`. From
`lior_theory/`:

```bash
xz -dk certificates/library.jsonl.xz
ssh-keygen -Y verify -f ../../../keys/allowed_signers -I battery@custodes -n custodes.declcert/1 \
  -s certificates/library.jsonl.sig < certificates/library.jsonl
```

The same with `older` in place of `library`.
