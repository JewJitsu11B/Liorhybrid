"""Runs every kind of imaging claim once, from a synthetic slide to the inputs of its certificate.

  run_corpus.py            run the thirteen entries and write tools/imaging/entries.toml
  run_corpus.py --check    run them again and compare with that file; one line per entry

One entry goes this way: the slide is made from its name and compared with its reference hash; the stages run on it, each
on the image that really arrived; tools/imaging/measure.py gives the exact error of each stage and of the whole chain;
python/check_imaging.py, which shares no line with it, decides each of these claims again on the same samples;
python/gen_imaging_corpus.py computes the bound U, the verdict and the certificate. That generator reads entries.toml and
writes the files of python/corpus/imaging. A file stands between the two programs because two entries need a decoder,
which exists only in the imaging environment:

  ~/.venvs/imaging/bin/python -I -B tools/imaging/run_corpus.py --check

Without a decoder the other eleven entries are still checked, and the exit code is 2. An error that was measured is a fact
about the slide named in the entry and no bound for another image. A lossy codec gets no tolerance here: its error is what
this library returned for this slide.

Exit codes: 0 done; 1 a difference or a refusal, with its name; 2 not carried out for some entry (no decoder).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction as F
from math import floor
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "python")]   # `python -I` leaves both out
import gen_imaging_corpus as gen  # noqa: E402
from custodes_cert import imaging, imaging_rules, schema  # noqa: E402
from tools.imaging import gen_slides, measure, readers  # noqa: E402
from tools.imaging.gen_slides import Raw, Refused, levels, raw_sha256, tiff_bytes  # noqa: E402

CHECKER = ROOT / "python" / "check_imaging.py"
BUDGET = ROOT / "python" / "corpus" / "imaging_budget" / "split_optimal.meta.toml"
HEAD = ("# The inputs of the thirteen imaging certificates that start from a slide. tools/imaging/run_corpus.py writes this\n"
        "# file, python/gen_imaging_corpus.py reads it. Not edited by hand: run_corpus.py --check measures everything again.\n")
HALF = F(1, 2)
QUALITY = 90        # of the JPEG file, on the scale of readers.lossy_copy

# ---- the ideals and what the texts say ----


def stencil(*kernel: str) -> measure.Map:
    return {"map": "stencil", "axis": "x", "kernel": list(kernel), "border": "ring"}


SHARPEN, BLUR = ("-1/2", "2", "-1/2"), ("1/4", "1/2", "1/4")
COMPOSED = ("-1/8", "1/4", "3/4", "1/4", "-1/8")            # sharpen, then blur, as one kernel
SHIFT: measure.Map = {"map": "affine", "factor": "1", "offset": "1/2"}

LISTED = "this slide with the intermediate images made here; nothing about another slide, file, setting or version"
EVERY = "every input whose stages are as recorded; nothing about a program or a file"
CUT = "the listed cells and level sizes; nothing about pixel contents"
READER = ("the reader is constructed: it raises the last two of the eight samples by 1; its error of 1 is measured on this "
          "slide; rounding costs at most 1/2 each time")
ROUNDS = "rounding, half up, costs at most 1/2 each time; M is measured on this slide"
BY_CERTIFICATE = "Lean kernel and python/check_imaging_specs.py (certificate)"
BY_SAMPLES = f"{BY_CERTIFICATE}; python/check_imaging.py (samples)"
BY_RULES = f"{BY_SAMPLES}; python/custodes_cert/imaging_rules.py"


@dataclass(frozen=True)
class Step:
    """One stage of a run. `e` is the own error on record; None: it is measured here."""
    name: str
    kind: str
    e: F | None
    factor: F
    kernel: tuple[str, ...]
    maps: list[measure.Map]
    out: Raw


@dataclass(frozen=True)
class Built:
    """An entry as it stands in the file, and the claims about samples that it rests on, with their images."""
    entry: gen.Entry
    claims: list[measure.Claim]
    images: dict[str, Raw]


def known(name: str) -> Raw:
    """The slide, made anew; refused if a sample is not the one behind the reference hash."""
    raw = gen_slides.slide(name)
    if raw_sha256(raw) != gen_slides.REFERENCE.get(name):
        raise Refused("slide_hash_mismatch", name)
    return raw


def rounded(raw: Raw, *maps: measure.Map) -> Raw:
    """A stage that computes its ideal and rounds once, half up; the size stays."""
    return Raw(raw.width, raw.height, raw.channels, raw.bits, tuple(floor(x + HALF) for x in measure.apply(maps, raw)))


def described(name: str, claim_kind: str, slide: str, reader: str, inputs: Mapping[str, object], claim: str,
              assumptions: str, scope: str, checked_by: str) -> gen.Entry:
    return {"name": name, "spec_id": "Q.img_stack" if "e" in inputs else "Q.img_grid", "claim_kind": claim_kind,
            "slide": slide, "slide_sha256": "none" if slide == "none" else raw_sha256(known(slide)), "reader": reader,
            **inputs, "source": f"constructed ({'no' if slide == 'none' else 'synthetic'} slide)",
            "citation_status": "constructed", "assumptions": assumptions, "claim": claim, "scope_text": scope,
            "checked_by": checked_by}


def stage_text(name: str, factor: object, e: object, source: str) -> str:
    return f"{name}: L = {factor}, e = {e} ({source})"


def chain(name: str, claim_kind: str, slide: str, steps: Sequence[Step], budget: F, verdict: str, claim: str,
          assumptions: str, scope: str, reader: str = "none", checked_by: str = BY_SAMPLES) -> Built:
    """Measures each stage on the image that arrived and the whole chain on the slide."""
    start = arrived = known(slide)
    claims: list[measure.Claim] = []
    images: dict[str, Raw] = {}

    def error(label: str, given: Raw, actual: Raw, maps: Sequence[measure.Map]) -> F:
        claims.append(measure.measure_stage(label, given, actual, maps))
        images.update({f"{label}_input.raw": given, f"{label}_actual.raw": actual})
        return F(str(claims[-1]["e"]))

    errors: list[str] = []
    for i, s in enumerate(steps):
        own = error(f"stage_{i}", arrived, s.out, s.maps)
        if s.e is not None and own > s.e:
            raise Refused("own_error_above_record", f"{name}, stage {i}: measured {own}, on record {s.e}")
        errors.append(str(own if s.e is None else s.e))
        arrived = s.out
    total = error("chain", start, arrived, [m for s in steps for m in s.maps])
    sources = ["measured" if s.e is None else "proved" for s in steps]
    inputs = {"d0": "0", "kind": [s.kind for s in steps], "e_source": sources, "e": errors,
              "L": [str(s.factor) for s in steps], "kernel": [list(s.kernel) for s in steps], "M": str(total), "t": str(budget),
              "scope": "listed_inputs" if "measured" in sources else "all_inputs"}
    entry = described(name, claim_kind, slide, reader, inputs, claim, assumptions, scope, checked_by)
    entry["stages"] = [stage_text(s.name, s.factor, e, w) for s, e, w in zip(steps, errors, sources)]
    return Built({**entry, "expected_verdict": verdict}, claims, images)


# ---- the entries ----

def lossless_copy() -> Built:
    slide = known("ramp_gray16")
    data = tiff_bytes([slide], deflate=True)
    copy = readers.agree(data)
    names = " and ".join(f"{r} {readers.read(data, r).version}" for r in readers.READERS)
    built = chain("lossless_copy", "pixel_equality", "ramp_gray16", [Step("write and read", "other", None, F(1), ("1",), [], copy)],
                  F(1), "pass", "the 16-bit ramp, written as a TIFF file with deflate and read back by both readers, has the "
                  "same 65,536 samples: the measured error is 0", "the error of 0 is measured on this file; no reader is "
                  "proved to be without loss on other files", LISTED, names)
    built.images.update({"slide.raw": slide, "copy.raw": copy})
    built.claims.append({"claim": "pixel_equality", "a": measure.named("slide.raw", slide), "b": measure.named("copy.raw", copy)})
    return built


def lossy_tile() -> Built:
    slide = known("checker_rgb8")
    back = readers.lossy_copy(slide, QUALITY, full_chroma=False)
    e = measure.largest_error(back.image, measure.apply([], slide))
    t = F(floor(e) + 1)
    return chain("lossy_tile", "stage_error", "checker_rgb8",
                 [Step(f"JPEG, quality {QUALITY}, color at half size", "other", None, F(1), ("1",), [], back.image)], t, "pass",
                 f"writing the color checkerboard as JPEG and reading it back changes a sample by at most {e}, below {t}",
                 f"the error of {e} belongs to this slide, these settings and this library; the budget is the next whole number "
                 "above it, not a tolerance for a codec", LISTED, f"{back.reader} {back.version}")


def pyramid_chained() -> Built:
    slide = known("impulse_gray8")
    halve: measure.Map = {"map": "blocks", "size": 2}
    made = levels(slide, 3, chained=True)
    built = chain("pyramid_chained", "pyramid_level", "impulse_gray8",
                  [Step(f"halve {i}, rounded", "round", HALF, F(1), ("1/2", "1/2"), [halve], x) for i, x in enumerate(made, 1)],
                  F(1), "abstain", "level 3, made from level 2, is at most 3/2 from the exact halvings; measured is 7/8, so the "
                  "budget of 1 lies between the two", ROUNDS, EVERY)
    return level_claim(built, slide, made, "halvings", "previous_level")


def pyramid_from_base() -> Built:
    slide = known("impulse_gray8")
    made, n = levels(slide, 3, chained=False), slide.width
    built = chain("pyramid_from_base", "pyramid_level", "impulse_gray8",
                  [Step("mean of eight, rounded", "round", HALF, F(1), (str(F(1, n)),) * n, [{"map": "blocks", "size": n}], made[-1])],
                  F(1), "pass", "level 3, made from the base with one rounding, is at most 1/2 from the exact mean of eight "
                  "samples, below 1; measured is 1/8", ROUNDS, EVERY)
    return level_claim(built, slide, made, "block_mean", "base")


def level_claim(built: Built, base: Raw, made: Sequence[Raw], ideal: str, source: str) -> Built:
    """Adds the claim that every sample of the last level is within the bound U of the certificate."""
    bound = gen.certificate(built.entry)["data"]["U"]
    built.images.update({"base.raw": base, "level.raw": made[-1]})
    built.claims.append({"claim": "pyramid_level", "base": measure.named("base.raw", base), "steps": len(made), "ideal": ideal,
                         "level": measure.named("level.raw", made[-1]), "source": source, "bound": bound})
    return built


def read_step() -> Step:
    """The constructed reader: it raises two neighbors by 1."""
    gray = known("flat100_gray8")
    return Step("read", "other", None, F(1), ("1",), [], Raw(8, 1, 1, 8, (*gray.samples[:6], 101, 101)))


def three_stages(name: str, budget: F, verdict: str, claim: str) -> Built:
    read = read_step()
    sharp = rounded(read.out, stencil(*SHARPEN))
    steps = [read, Step("sharpen, rounded", "round", HALF, F(3), SHARPEN, [stencil(*SHARPEN)], sharp),
             Step("blur, rounded", "round", HALF, F(1), BLUR, [stencil(*BLUR)], rounded(sharp, stencil(*BLUR)))]
    return chain(name, "error_budget", "flat100_gray8", steps, budget, verdict, claim, READER, LISTED,
                 checked_by=BY_RULES if verdict == "abstain" else BY_SAMPLES)


def with_composed_bound(built: Built, value: str) -> Built:
    """States the bound of the stages taken together (step 9), with what it needs: border, row length and no clamp."""
    built.entry.update({"composed_bound": value, "border": "ring", "width": 8, "clamp": False})
    imaging_rules.check_composed(plan(built.entry), F(value))
    return built


def plan(e: gen.Entry) -> imaging_rules.Chain:
    """The chain of an entry as the design rules read it. A stage of kind `other` is taken with its stated factor."""
    def stage(kind: str, source: str, error: str, factor: str, kernel: Sequence[str]) -> imaging_rules.Stage:
        if kind == "other":
            return imaging_rules.Stage(kind, "other", factor=F(factor), e=F(error), e_source=source)
        return imaging_rules.Stage(kind, "stencil", tuple(map(F, kernel)), e.get("border"), factor=F(factor),
                                   clamp=e.get("clamp"), rounded=kind == "round", e=F(error), e_source=source)
    return imaging_rules.Chain(F(e["d0"]), tuple(map(stage, e["kind"], e["e_source"], e["e"], e["L"], e["kernel"])), e.get("width"))


def chain_composed() -> Built:
    read = read_step()
    out = rounded(read.out, stencil(*COMPOSED))
    return with_composed_bound(chain(
        "chain_composed", "composed_bound", "flat100_gray8",
        [read, Step("sharpen and blur in one kernel, rounded", "round", HALF, F(3, 2), COMPOSED,
                    [stencil(*SHARPEN), stencil(*BLUR)], out)],
        F(3), "pass", "sharpening and blurring as one kernel with the factor 3/2, rounded once: the error is at most 2, below 3; "
        "measured is 1", READER, LISTED, checked_by=BY_RULES), "2")


def shifts(name: str, outs: Sequence[Raw], maps: list[measure.Map], text: str, verdict: str, claim: str) -> Built:
    steps = [Step(text, "round", HALF, F(1), ("1",), maps, out) for out in outs]
    built = chain(name, "design_rule", "flat0_gray8", steps, F(1), verdict, "", ROUNDS, EVERY, checked_by=BY_RULES)
    broken = [v.reason for v in imaging_rules.violations(plan(built.entry))]
    built.entry["claim"] = f"{claim}; design rules broken by the plan: {', '.join(broken) or 'none'}"
    return built


def shifts_rounded_each() -> Built:
    outs = [known("flat0_gray8")]
    for _ in range(3):
        outs.append(rounded(outs[-1], SHIFT))
    return shifts("shifts_rounded_each", outs[1:], [SHIFT], "add 1/2, rounded", "fail",
                  "three shifts by 1/2, each rounded, give 3 in place of 3/2: the measured error of 3/2 is above the budget of 1")


def shifts_rounded_once() -> Built:
    three = [SHIFT] * 3
    return shifts("shifts_rounded_once", [rounded(known("flat0_gray8"), *three)], three,
                  "add 1/2 three times, rounded once", "pass",
                  "three shifts by 1/2, rounded once at the end, give 2 in place of 3/2: the error is at most 1/2, below 1")


def budget_split() -> Built:
    """No slide and nothing measured: the allowances of step 10 as declared errors."""
    split = gen.toml_loads(BUDGET.read_text(encoding="utf-8"))
    allowances, factors, budget = split["allowances"], split["factors"], split["budget"]
    stages = [imaging.Stage("other", "declared", F(a), F(b)) for a, b in zip(allowances, factors, strict=True)]
    if imaging.bound(F(0), stages) != F(budget):
        raise Refused("budget_not_met", f"the allowances cost {imaging.bound(F(0), stages)}, the budget is {budget}")
    n = len(stages)
    inputs = {"d0": "0", "kind": ["other"] * n, "e_source": ["declared"] * n, "e": allowances, "L": factors,
              "kernel": [list[str]() for _ in stages], "M": "0", "t": "13/2", "scope": "all_inputs"}
    entry = described("budget_split", "budget_split", "none", "none", inputs,
                      f"stages that keep the allowances {', '.join(allowances)} add {', '.join(map(str, imaging.terms(stages)))}: "
                      f"together at most {budget}, below 13/2; against a budget of exactly {budget} the verdict would be abstain, "
                      "since equality decides nothing", "allowances and factors are declared, taken from "
                      "python/corpus/imaging_budget/split_optimal.meta.toml; M = 0 means that nothing was measured", EVERY,
                      f"{BY_CERTIFICATE}; python/check_imaging_budget.py (best division)")
    entry["stages"] = [stage_text(f"stage {i}", b, a, "declared") for i, (a, b) in enumerate(zip(allowances, factors))]
    return Built({**entry, "expected_verdict": "pass"}, [], {})


def grid(name: str, claim_kind: str, sizes: Sequence[tuple[int, int]], claim: str) -> Built:
    """The slide cut into tiles of 16, each tile compared with its place, and the factors of the levels."""
    slide = known("edges_gray8")
    (x0, x1), (y0, y1) = (imaging.cells(n, 16) for n in (slide.width, slide.height))
    fx, fy = [str(F(slide.width, w)) for w, _ in sizes], [str(F(slide.height, h)) for _, h in sizes]
    inputs = {"W": slide.width, "H": slide.height, "x0": x0, "x1": x1, "y0": y0, "y1": y1,
              "lw": [w for w, _ in sizes], "lh": [h for _, h in sizes], "fx": fx, "fy": fy}
    images = {"slide.raw": slide}
    tiles: list[measure.Claim] = []
    for top, bottom in zip(y0, y1):
        for left, right in zip(x0, x1):
            cut = tuple(s for y in range(top, bottom) for s in slide.samples[y * slide.width + left:y * slide.width + right])
            path = f"{top}_{left}.raw"
            images[path] = Raw(right - left, bottom - top, 1, 8, cut)
            tiles.append(measure.named(path, images[path]))
    claims: list[measure.Claim] = [
        {"claim": "tile_grid", "image": measure.named("slide.raw", slide), "columns": [list(c) for c in zip(x0, x1)],
         "rows": [list(r) for r in zip(y0, y1)], "tiles": tiles}]
    for (w, h), a, b in zip(sizes, fx, fy):
        claims.append({"claim": "level_factor", "base_size": [slide.width, slide.height], "level_size": [w, h], "factor": [a, b]})
    return Built(described(name, claim_kind, "edges_gray8", "none", inputs, claim, "none", CUT, BY_SAMPLES), claims, images)


def level_factors() -> Built:
    level = levels(known("edges_gray8"), 1, chained=False)[0]
    return grid("level_factors", "level_factor", [(level.width, level.height)],
                "the level of 35 by 23 pixels has the factors 2 and 45/23 to the image of 70 by 45; the row factor is not 2")


RECIPES: dict[str, Callable[[], Built]] = {
    "lossless_copy": lossless_copy,
    "lossy_tile": lossy_tile,
    "pyramid_chained": pyramid_chained,
    "pyramid_from_base": pyramid_from_base,
    "grid_edges": lambda: grid("grid_edges", "tile_grid", [], "15 tiles hold every pixel of the 70 by 45 slide exactly once; the "
                               "last column of tiles is 6 wide, the last row 13 high"),
    "level_factors": level_factors,
    "chain_pass": lambda: three_stages("chain_pass", F(5), "pass", "reader, sharpening, blurring: the error is at most 4, below "
                                       "5; measured is 2"),
    "chain_fail": lambda: three_stages("chain_fail", F(3, 2), "fail", "reader, sharpening, blurring: the measured error of 2 is "
                                       "above the budget of 3/2"),
    "chain_abstain": lambda: with_composed_bound(three_stages(
        "chain_abstain", F(3), "abstain", "reader, sharpening, blurring: the budget of 3 lies between the measured error 2 and "
        "the bound 4 of the single factors; the composed bound of 5/2 is below it"), "5/2"),
    "chain_composed": chain_composed,
    "shifts_rounded_each": shifts_rounded_each,
    "shifts_rounded_once": shifts_rounded_once,
    "budget_split": budget_split,
}


# ---- running and comparing ----

def confirm(name: str, built: Built) -> None:
    """python/check_imaging.py, as a program of its own, decides every claim about samples; the files are removed after it."""
    with TemporaryDirectory(prefix="run_corpus_") as folder:
        path = measure.write_claims(Path(folder), built.claims, built.images)
        r = subprocess.run([sys.executable, "-I", "-B", str(CHECKER), str(path)], capture_output=True, text=True)
    if not r.stdout.endswith(f"PASS={len(built.claims)} FAIL=0\n"):
        wrong = [line for line in r.stdout.splitlines() if line.startswith("FAIL ")]
        raise Refused("claim_not_confirmed", f"{name}: {(wrong or [r.stdout + r.stderr])[0]}")


def build(name: str) -> tuple[gen.Entry, str]:
    """The entry, made anew, and its line. The generator makes the certificate, and refuses a measured error above the bound
    and a verdict that the entry does not expect."""
    built = RECIPES[name]()
    if built.claims:
        confirm(name, built)
    return built.entry, shown(gen.certificate(built.entry))


def shown(cert: schema.Cert) -> str:
    d = cert["data"]
    if cert["spec_id"] == "Q.img_stack":
        return f"U = {d['U']}, M = {d['M']}, M <= U, t = {d['t']}, {d['verdict']}"
    wide, high = ([b - a for a, b in zip(d[lo], d[hi])] for lo, hi in (("x0", "x1"), ("y0", "y1")))
    factors = [f"level {w} x {h} with the factors {a} and {b}" for w, h, a, b in zip(d["lw"], d["lh"], d["fx"], d["fy"])]
    return f"widths {wide}, heights {high}, {len(wide) * len(high)} tiles, {'; '.join(factors) or 'no level'}"


def rendered(entries: Sequence[gen.Entry]) -> str:
    return HEAD + "".join("\n[[entry]]\n" + "".join(f"{k} = {gen.toml_value(v)}\n" for k, v in e.items()) for e in entries)


def compared(name: str, stated: gen.Entry, now: gen.Entry) -> str:
    """Empty if the file states what the run gave, else what differs."""
    if not stated:
        return "entry_missing"
    keys = [k for k in {**now, **stated} if stated.get(k) != now.get(k)]
    if "slide_sha256" in keys:
        return f"slide_hash_mismatch: {now['slide']}"
    return "; ".join(f"{k}: the file says {stated.get(k)}, the run gives {now.get(k)}" for k in keys)


def check() -> int:
    text = gen.ENTRIES.read_text(encoding="utf-8")
    stated: dict[str, gen.Entry] = {e["name"]: e for e in gen.toml_loads(text).get("entry", [])}
    entries: list[gen.Entry] = []
    bad = left = 0
    for name in RECIPES:
        old = stated.pop(name, {})
        try:
            now, line = build(name)
        except ModuleNotFoundError as e:
            print(f"NOT CARRIED OUT {name}: decoder not installed ({e.name})")
            entries.append(old)
            left += 1
            continue
        except (Refused, SystemExit) as e:
            now, line, why = old, "", f"{e}{f' ({e.where})' if isinstance(e, Refused) else ''}"
        else:
            why = compared(name, old, now)
        entries.append(now)
        bad += bool(why)
        print(f"DIFFERENCE {name}: {why}" if why else f"ok {name}: {line}")
    for name in stated:
        print(f"DIFFERENCE {name}: no run makes this entry")
        bad += 1
    if not bad and rendered(entries) != text:
        print(f"DIFFERENCE {gen.ENTRIES.name}: the text is not the one this program writes")
        bad += 1
    print(f"{len(RECIPES)} entries, {bad} differences" + (f", {left} not carried out" if left else ""))
    return 1 if bad else 2 if left else 0


def write() -> int:
    try:
        made = [build(name) for name in RECIPES]
    except ModuleNotFoundError as e:
        print(f"NOT CARRIED OUT: decoder not installed ({e.name}); nothing written")
        return 2
    except Refused as e:
        print(f"REFUSED {e.reason}: {e.where}; nothing written")
        return 1
    gen.ENTRIES.write_text(rendered([entry for entry, _ in made]), encoding="utf-8", newline="\n")
    print(f"wrote {gen.ENTRIES}: {len(made)} entries; now run python/gen_imaging_corpus.py")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Every kind of imaging claim, from a synthetic slide to its certificate.")
    ap.add_argument("--check", action="store_true", help="run everything again and compare with entries.toml")
    return check() if ap.parse_args(argv).check else write()


if __name__ == "__main__":
    sys.exit(main())
