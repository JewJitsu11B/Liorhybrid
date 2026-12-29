# Claim library (prototype)

Keeps track of what a set of papers claims, how each claim was checked, what it rests on, and which ideas were refuted and why. This is a working prototype, not part of the released package. No Custodiet command calls it yet.

| File | What it does |
|---|---|
| `tools/schema.sql` | The SQLite database and its own rules: history cannot be rewritten, a verified claim needs a method, a dead idea needs a cause, a refuted claim returns only after its case was reopened and checked independently |
| `tools/registry.py` | Imports papers, claims and sources. A paper counts as certified only if every file matches its fingerprint, the signed records verify, and both proof kernels accepted them |
| `tools/graph.py` | A derivation joins one conclusion to all its premises. Answers what falls when a claim falls, what still stands another way, and which refuted ideas have to be reopened |
| `tools/links.py` | Typed links between claims: which paths compose, under which assumptions, and how firmly a claim stands |
| `proofs/Support.lean` | Lean proofs of the rules for assumption sets. Not refereed, not part of any gate |
| `tools/rag.py` | Search that answers from verified claims only, and warns of dead ideas |
| `tools/pages.py`, `tools/view_template.html` | Writes the tables and a viewer in one offline HTML page |
| `tools/plot.py` | The same network as a figure |
| `tools/doi_check.py` | Looks up DOIs at Crossref and DataCite |

## Use

A project folder holds `papers.toml`; the results go beside it.

    [[paper]]
    id = "trees"
    title = "Trees"
    level = "draft"            # or "certified", which the gate then checks
    state = "draft"
    file = "Trees.pdf"
    source = "$P/trees.pdf"    # $P is the project folder, or the setting work = "..."
    claims = "$P/claims.json"  # list of {id, page, statement, verdict, kind, evidence}

    export REGISTRY_ROOT=/path/to/project
    python tools/registry.py                  import what changed
    python tools/graph.py falls <claim id>    what falls with a claim
    python tools/pages.py                     write the tables and view.html
    python tools/rag.py "question"            search

What only one project knows (how its results are numbered, where its dead ideas are written) goes into an optional `project/readers.py` in the project folder.

## Typed links

An optional `links.json` in the project folder says how claims bear on each other:

    {"links": [{"id": "l1", "type": "implies", "from": ["trees/lemma-1", "trees/lemma-2"], "to": "trees/theorem-3",
                "assumptions": ["finite"], "status": "certified", "evidence": "proof of theorem 3"},
               {"id": "l2", "type": "implies", "from": ["trees/theorem-3"], "to": "trees/remark-4",
                "assumptions": ["no leaves"], "status": "candidate"}],
     "conflicts": [["finite", "no leaves"]],
     "about": {"comparison-1": ["l1", "l2"]},
     "background": ["axiom/Classical.choice"]}

All names under `from` and `to` are entries of the library. `conflicts` holds sets of assumptions that cannot hold together. `background` holds axioms and other assumptions that are never withdrawn.

    python tools/links.py audit               counts by type and status, paths, conflicts, floors
    python tools/links.py label <claim id>    what shows and what refutes a claim, and how firmly it stands
    python tools/links.py compose l1 l2       what two links give together, if anything

[ARCHITECTURE.md](ARCHITECTURE.md) gives the rules and their reasons.

## Test

    python tests/test_core.py
    python tests/test_links.py

The second checks the table of link types for all statements over three cases, compares labels and composites with all truth assignments on generated systems, tries malformed input, and plants 42 faults, each of which has to be noticed. The first sets up a made-up project with throwaway keys and damages it in turn. Python 3.11 or later and `ssh-keygen` are enough. `rag.py` also needs `fastembed` and `numpy`, `plot.py` needs `matplotlib`; the test does not cover these two or `doi_check.py`.

## Limits

- That a Lean statement says what the paper says is compared by readers, not by this program.
- The search cutoffs were set on a small set of questions about one project. Another project has to set its own.
- The signer's name `battery@custodes` is fixed in the code.
- Labels, resilience and floors speak of what was recorded. The program checks types and assumptions, not whether two cards mean the same thing.
- A graph shows dependence. It does not by itself establish a sheaf obstruction.
