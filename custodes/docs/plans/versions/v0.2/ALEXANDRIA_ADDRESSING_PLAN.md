# Operation Library of Alexandria: phase-line addressing (plan draft)

DRAFT, pending audits and checks.

**Owner, 18 December 2026:**

> "add to the operation library of alexndria the phase line Dewey decimal system where you create an org structure
> for the keys. like a sorted SQL database meets filesystem? ... I am striving for lookup efficiency with this. Is it
> possible to have semantic addressing? Something like an IP address but file path like where each bin is a level on
> the tree so t haat the actuaal address and name of the file are the same and it tells you what it is?"

**Status.** Plan only. Nothing is built. It joins the hash-locked certificate ledger now being built (brief
`~/v018-briefs/v0182/ONDEMAND_CERT_BRIEF.md`) at one point: the ledger's Merkle tree (section 5). It is not
handed to that build until approved.

## 1. Short answer

Yes, it makes sense, and part of it already exists. The Library store is already a tree:

```
libroot/<pinset>/<package>/<Module>/<Path>.jsonl
```

Example: `libroot/lean-v4.35.0-mathlib-56a0058-9a58ad78/mathlib/Mathlib/Data/Matrix/Mul.jsonl`, holding one JSON line
per declaration. This plan extends that tree down to the single declaration, gives every level a defined meaning,
and makes three things the same object:
- the path;
- the address;
- the proof path in the ledger's Merkle tree.

**Semantic addressing is possible in one sense and not the other:**
- **Structural meaning: yes, exactly and for free.** Which toolchain and library pin, which package, which module,
  what kind of declaration, which name. All of it comes from Lean itself, deterministically, with no judgment.
- **Topical meaning ("this is linear algebra"): only as a curated mapping.** It is available through the Mathematics
  Subject Classification (MSC 2020), which is the existing "Dewey decimal" of mathematics. But the topic is
  assigned by a table, not derived. It can change and can be argued about. So it belongs in a view of the tree, not
  in the identity (option B, section 3).

**Lookup efficiency, stated honestly:**
- An exact lookup by key is already as fast as it gets with a hash table.
- What the tree adds:
  - prefix and range queries, such as "everything in `Mathlib.LinearAlgebra`" or "every theorem in this module", as
    one sorted scan;
  - locality: a unit's dependency closure sits in a few subtrees, so it loads in few reads;
  - partial verification: check one subtree's Merkle hash without the whole ledger;
  - a file name that tells a person what it is.

## 2. The address

```
alx:/<pinset>/<package>/<module path, one level per name component>/<kind>/<declaration name>
```

Example:

```
alx:/L4.35.0-M56a0058/mathlib/Mathlib/Data/Matrix/Mul/thm/Matrix.one_mul
```

| Level | Meaning | Source |
|---|---|---|
| 1 pinset | toolchain plus library commits plus checker binary set | pins already in the reuse key |
| 2 package | Mathlib, Physlib, Batteries, Custodes, ... | `alexindex.PACKAGES` |
| 3 to n module | the module that defines the declaration, one directory per component | the Lean environment |
| n+1 kind | `thm`, `def`, `ind`, `ctor`, `rec`, `ax`, `opaque`, `quot` | the constant's kind |
| n+2 name | the full Lean name | the Lean environment |

- **The content key is not in the path.** It lives in the record, and the ledger maps address to key to
  certificate. The address names the object; the key fixes its content.
- **A new Mathlib pin is a new pinset tree.** Addresses never change meaning inside a pinset, so the address is
  stable for exactly as long as its content can be.
- **The path is the file system path** under `libroot`, character for character, after the escaping rule in
  section 6.

## 3. The phase lines: a compositional namespace (revised 18 December 2026)

The owner's reference, quoted from the panel: "A compositional namespace. Not an arbitrary numerical
classification." Example: `cert.cat.kan.left`, with a tree `cert` (certificates), `cat` (category theory), `kan`
(Kan extensions), then `left`, `right` and `enriched`. Each component narrows the scope, and the address reads as
what the object is.

**The numeric form is dropped.** The earlier draft proposed `04.01.15A.0233.00017`. Numbers are assigned, mean
nothing without a table, and were never identity in the recommendation. They are replaced by this namespace.

**Two sources for the components:**

| Source | Example for the left Kan extension | Derived or curated |
|---|---|---|
| Lean's own module and namespace path | `Mathlib/CategoryTheory/Functor/KanExtension/Basic/thm/CategoryTheory.Functor.leftKanExtension...` | derived, exact, long |
| A short phase-line vocabulary over it | `cert.cat.kan.left` | curated, short, readable |

Mathlib already is a compositional namespace (CategoryTheory, Functor, KanExtension). What the short form adds is
brevity and a fixed vocabulary.

**Design:**
- **Identity stays derived.** The section 2 path (pinset, package, module, kind, name) is the canonical address
  and the Merkle path.
- **The phase-line namespace is the human address layer:**
  - a versioned vocabulary table maps short components to module prefixes, for example
    `cat = Mathlib.CategoryTheory` and `kan = Functor.KanExtension`;
  - an address like `cert.cat.kan.left` resolves by prefix to a set of canonical addresses;
  - the set is a single declaration only when the vocabulary names one.
- **Leaves are concepts, not single declarations.** `left` (the left Kan extension) is a concept node. Under it sit
  the declarations that define it and the theorems about it.
- **The project's own certificates are named natively.** Custodes certificates and challenge statements are
  authored here, so they can take the phase-line address as their real name, for example the Kan bounds
  certificates as `cert.cat.kan.left.bound`. There the short address is the identity, with no curation layer,
  because the project defines it.
- **Rules for the vocabulary:**
  - each component is a lowercase word or common abbreviation;
  - each level is unique within its parent;
  - the table is reviewed and versioned like the MSC idea it replaces;
  - an unmapped module keeps its derived path, never a guess.

**Option C (namespace as identity for imported mathematics) is still not recommended.** Correcting the
vocabulary would rename and re-sign certificates. The owner can choose it anyway: decision D1.

## 4. Storage: "sorted SQL meets filesystem"

One SQLite database per pinset. Its main table is keyed by the address, `WITHOUT ROWID`, so rows are physically
stored in address order (a clustered B-tree):

```
decl(address TEXT PRIMARY KEY, kind, module, name, key BLOB, cert_sha256, phase_number, msc, deps BLOB)
```

- **Lookups:**
  - exact address: one B-tree descent;
  - prefix: one range scan (`address >= 'alx:/.../Matrix/' AND address < 'alx:/.../Matrix0'`);
  - by key or by phase number: secondary indexes.
- **Files stay as they are:** one packed `.jsonl` per module, as now, plus the certificate files. Each file sits at
  the path its address names, so the file system and the database agree and either can rebuild the other.
- **One file per declaration is rejected.** Millions of tiny files are slow to list, back up and hash on ext4, and
  worse over the WSL and Windows boundary. The declaration is the last path segment inside its module file, not a
  file of its own.
- **Alternatives considered:**
  - LMDB or RocksDB: faster at scale, but less inspectable and a new dependency.
  - Plain sorted text files with binary search: no dependency, but no secondary indexes.

  SQLite is in the Python standard library, is a single file, and can be queried by hand.

## 5. One tree for address, storage and proof

Make the ledger's Merkle tree follow the address tree:
- each directory node's hash is the hash of its sorted children (name plus hash);
- each declaration leaf hashes its address, key and certificate sha256;
- the signed ledger head is the root hash, plus the monotonic counter and checkpoint from the rollback design.

**What this buys:**
- the proof that a declaration is in the ledger is its path: the sibling hashes along it;
- verifying "all of Mathlib.LinearAlgebra is unchanged" means one subtree hash, not a scan of the ledger;
- an unchanged run compares top-level hashes and stops.

**Integration.** The ledger build now in progress chooses between a hash chain and a Merkle root by measurement.
This plan asks that, if it chooses the Merkle root, the tree's shape be the address tree. If the chain is kept, the
address index still works and only the subtree proofs are lost. That choice is for the owner once both are
measured.

## 6. Hazards when the name is the address

- **Case.** Lean names are case sensitive, but Windows and OneDrive are not (`Foo.bar` and `Foo.Bar` collide).
  Escape upper case, or add a fold-collision suffix computed from the sorted list.
  - G0 case: two names differing only in case map to different paths.
- **Characters.** Unicode, `/`, `\`, `:`, `«»`, `?` and `*` in names are percent-encoded, with one documented rule
  that has a round-trip test.
- **Length.** Deep names can exceed Windows' 260-character path limit. The address is unaffected; only file paths
  use the module directory plus an in-file key.
- **Internal names.** `_private.*`, `*._proof_N`, `*.match_N`, `*._auxLemma.N` and instance names get their own kind
  marker (`aux`) so they do not crowd browsing. They are still addressed, because the ledger must cover them.
- **Renames across Mathlib versions.** A rename is a new address in a new pinset. An optional alias table links old
  to new names, and is never used for trust.
- **One name, one pinset.** Uniqueness holds only inside a pinset, which is why the pinset is level 1.

## 7. Steps

1. **Address spec:** the grammar, the escaping rule and the kind list in `docs/plans/ALEXANDRIA_ADDRESSING.md`,
   with round-trip property tests.
2. **SQLite index builder:** extend `alexindex build` to write the per-pinset database beside `index.jsonl`.
   Measure:
   - the build time;
   - the database size;
   - exact and prefix lookup latency at full Library size, with the count reported, not assumed.
3. **Phase-line vocabulary:** a draft table for Mathlib's top-level directories and the Custodes certificate
   families, for owner review, with unmapped modules listed; resolver `resolve("cert.cat.kan.left")`.
4. **Address-shaped Merkle tree:** only if the ledger build adopts the Merkle form. G0 cases:
   - a subtree altered under an unchanged root, which must be refused;
   - a path proof for an absent declaration, which must be refused;
   - case-fold collisions.

   Each gets a sabotage test.
5. **Library API:** `get(address)`, `ls(prefix)`, `find(name)` and `by_topic(msc)`. Returned text is data, as in
   the Library's existing rule.

6. **Measure the cost of finding mathematics (added 18 December 2026).** No performance claim is made until this
   runs.
   - **Retrieval benchmark.** A fixed task set of 30 tasks, each needing one or more existing certified
     declarations. Each task is run twice by the same agent configuration: once with the address resolver
     (`resolve`, `ls`, `get`), once with plain search over the sources.
   - **Measure:**
     - tokens spent;
     - tool calls;
     - wall time;
     - whether the declaration found is the right one, checked against the ledger key.
   - **Also measure at the Library's real size** (the ledger measured 231,004 keys):
     - SQLite exact and prefix lookup latency;
     - database size;
     - file count, against one file per declaration;
     - Merkle subtree verification time, against a full ledger check.
   - **Report with intervals; no extrapolation to sizes not measured.**
   - **Controls:**
     - order counterbalanced across tasks, each arm in a fresh agent context, so nothing carries over;
     - paired per task over the 30 tasks, with correctness reported beside cost (a cheap wrong retrieval
       is not a saving);
     - index construction and maintenance measured and included.
   - **Break-even:** `N_break-even = C_setup / (C_search - C_address)`, defined only when the per-task saving is
     positive, with recurring maintenance counted per task in `C_address`.

## 8. Decisions for the owner

- **D1.** For imported mathematics, the phase-line namespace as a resolving layer over the derived path
  (recommended), or as identity. For the project's own certificates it is identity either way.
- **D2.** The vocabulary: a fresh short-word table like `cat`, `kan`, `left` (recommended), seeded from
  Mathlib's top-level directories, with MSC 2020 kept only as a cross-reference column.
- **D3.** SQLite as the sorted index, or an alternative.
- **D4.** Whether the ledger's Merkle tree, if chosen, follows the address tree.
