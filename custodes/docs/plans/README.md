# Plans

Release and phase plans of Custodiet Scientiam. Every plan is a DRAFT until its release; plans are kept, never
deleted, when they are done.

## Layout (from 19 December 2026)

- `versions/<version>/`: everything that belongs to one release: its plan (`PLAN.md`), supporting plans, and the
  sources of its figures (`figures/`, generated from data by a script, never drawn by hand).
- Top level: plans that span releases (runner, self-test, housekeeping, inventories) and, for now, the five
  version plans that released editions of the field manual and the release battery link by path. They move into
  `versions/` after the v0.1.8.2 tag, with a one-line pointer left at each old path and the code that reads them
  (`gates/attacks.py` reads `V0.1.8_PLAN.md`) updated in the same change. Moving them earlier would change a
  release-battery input during the release.
- Spikes: `v017_spikes/` and `v018_spikes/` stay until the same move (they go to `versions/v0.1.7/spikes/` and
  `versions/v0.1.8/spikes/`).

## Version plans

| version | plan | supporting | state |
|:-|:-|:-|:-|
| v0.1.6 | [V0.1.6_PLAN.md](V0.1.6_PLAN.md) | | released |
| v0.1.8 | [V0.1.8_PLAN.md](V0.1.8_PLAN.md) (attack catalog source) | [v018_spikes](v018_spikes/) | released |
| v0.1.8.1 | [V0.1.8.1_PLAN.md](V0.1.8.1_PLAN.md) | [v017_spikes](v017_spikes/) (v0.1.7, merged into v0.1.8.1) | released |
| v0.1.8.2 | [versions/v0.1.8.2/PLAN.md](versions/v0.1.8.2/PLAN.md) | [ITERATION_TIME_PLAN.md](versions/v0.1.8.2/ITERATION_TIME_PLAN.md) | release in progress |
| v0.1.9 | [V0.1.9_PLAN.md](V0.1.9_PLAN.md) (rev. 2) | [rev. 1](versions/v0.1.9/PLAN_rev1.md), [figures](versions/v0.1.9/figures/), [HELDOUT_MATH_INVENTORY.md](HELDOUT_MATH_INVENTORY.md), [IMAGING_FIDELITY_PLAN.md](IMAGING_FIDELITY_PLAN.md) | step 0 built on branches |
| v0.1.10 | [CERT_LIBRARY_OF_ALEXANDRIA_PLAN.md](CERT_LIBRARY_OF_ALEXANDRIA_PLAN.md) and [versions/v0.1.10/PLAN.md](versions/v0.1.10/PLAN.md) | [versions/v0.1.10/PREFLIGHT_PLAN.md](versions/v0.1.10/PREFLIGHT_PLAN.md), [versions/v0.1.10/EXPERIMENT_READINESS_PLAN.md](versions/v0.1.10/EXPERIMENT_READINESS_PLAN.md), [ALEXANDRIA_INVENTORY.md](ALEXANDRIA_INVENTORY.md), [ONDEMAND_INVENTORY.md](ONDEMAND_INVENTORY.md) | planned |
| v0.1.11 | [versions/v0.1.11/README.md](versions/v0.1.11/README.md) | [versions/v0.1.10/ABDUCTION_PLAN.md](versions/v0.1.10/ABDUCTION_PLAN.md), [versions/v0.1.11/ROCQ_PLAN.md](versions/v0.1.11/ROCQ_PLAN.md) | planned |
| v0.2 | [V0.2_PLAN.md](V0.2_PLAN.md) | [LOCAL_WORKBENCH_PLAN.md](LOCAL_WORKBENCH_PLAN.md), [STRUCTURES_PLAN.md](versions/v0.2/STRUCTURES_PLAN.md), [RETRO_DISCOVERY_PLAN.md](versions/v0.2/RETRO_DISCOVERY_PLAN.md), [ALEXANDRIA_ADDRESSING_PLAN.md](versions/v0.2/ALEXANDRIA_ADDRESSING_PLAN.md) | planned |
| v0.2.1 | [versions/v0.2.1/PAPER_STANDARDS_PLAN.md](versions/v0.2.1/PAPER_STANDARDS_PLAN.md) | | planned |

## Cross-release plans

[ALL_GREEN_PLAN.md](ALL_GREEN_PLAN.md), [TOOLS_AND_RUNNER_PLAN.md](TOOLS_AND_RUNNER_PLAN.md),
[RUNNER_API.md](RUNNER_API.md), [SELFTEST_ADVANCED_PLAN.md](SELFTEST_ADVANCED_PLAN.md),
[INCIDENT_LOG_PLAN.md](INCIDENT_LOG_PLAN.md), [DOC_HOUSEKEEPING.md](DOC_HOUSEKEEPING.md),
[SPEEDUP_AUDIT.md](SPEEDUP_AUDIT.md), [TESTABILITY_MAP.md](TESTABILITY_MAP.md), [MATHIFESTO_PLAN.md](MATHIFESTO_PLAN.md),
[PROJPLANES_PLAN.md](PROJPLANES_PLAN.md), [HANDOFF.md](HANDOFF.md).

## Figures in plans

Every update of a plan reviews its figures for currency, accuracy and relevance and states where new ones belong
(owner, 19 December 2026). Figures are generated from data by a script in the version's `figures/` folder, with a
check that the figure and any table it mirrors agree; projected values are labeled in the figure itself.
