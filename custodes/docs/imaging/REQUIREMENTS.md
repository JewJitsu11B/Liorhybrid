# Imaging: requirements, checks and limits

## The three requirements

An outside reviewer of an imaging core for digital pathology named three requirements:

1. **Fidelity.** Images keep their content through format conversions and transformations.
2. **Delivery.** Presentation stays fast in a browser.
3. **Separation.** The imaging core is walled off from clinical data.

The checks serve the first requirement. From the second they take only what is exact: the tiles of an image and the factors of its levels. For the third there is no check: the repository holds no real slide at all, and every slide is synthetic and made anew from its name (`tools/imaging/gen_slides.py`).

## The nine kinds of claims

| kind | what a claim of this kind says | checked by |
|:-|:-|:-|
| `pixel_equality` | Two images have the same size, channels and bits, and every sample is equal. | exact Python check on raw samples |
| `stage_error` | The largest difference between what a stage gave and its exact ideal, applied to the input that really arrived, is the stated number. | exact Python check on raw samples |
| `pyramid_level` | A smaller level has the right size, and every sample is within the stated bound of the named ideal of the base image. | exact Python check on raw samples |
| `tile_grid` | The tiles cover every pixel of the image exactly once. | exact Python check; certificate `Q.img_grid` |
| `level_factor` | The stated factors between two levels are exactly the quotients of their widths and of their heights. | exact Python check; certificate `Q.img_grid` |
| `error_budget` | Under the stated errors and factors of its stages, the total error of a chain is at most the stated bound; against a tolerance the check says pass, fail or abstain. | certificate `Q.img_stack` |
| `composed_bound` | The bound of a chain is computed from what all later stages do together, and is exactly the stated number. | theorem in Lean; exact Python rules |
| `design_rule` | A chain states the factor of every stage; it rounds once, takes each level from the base image and encodes with loss at most once, or it states the bound. | exact Python rules |
| `budget_split` | The stated division of an error budget over the stages is the best one for the stated needs and weights, or no division meets the needs. It does not show that real stages can keep to their shares. | certificate of a linear program; theorem in Lean |

A certificate is decided by the Lean kernel and again by programs that share no code with it. Whole images are compared by the Python check, never by the kernel. These checks are about the listed files. They say nothing about other images, decoders or displays. An error that was measured is a fact about the measured images; an error that was declared is an assumption.

## The files that are read

`tools/imaging/readers.py` reads classic TIFF files with two decoders, tifffile and Pillow. Each gives the samples or refuses by name; `agree` asks both for the same samples. Both readers share the rule that decides which files are accepted. Supported: one gray channel with 8 or 16 bits, or RGB with 8 bits; tiles or strips; plain or deflate; either byte order; a pyramid as a row of top-level directories.

An allow-list of tags stands in front of both decoders, and what is not on it is refused. The names of the refusals:

- form: `rgb16_unsupported`, `bits_unsupported`, `samples_unsupported`, `sample_format_unsupported`, `photometric_unsupported`, `orientation_unsupported`, `planar_unsupported`, `predictor_unsupported`, `compression_unsupported`, `subifd_pyramid`, and `tag_unsupported` for a tag that is not on the list, stands there twice, has an unusual number type or was left out by the library, and for strips and tiles in one directory;
- damage: `tile_incomplete` (missing, outside the file, or not of its full length), `tile_damaged` (a deflate stream with an error or without its end), `unreadable` (cut short, directories in a circle, or no classic TIFF file, which includes BigTIFF);
- calls: `level_missing`, `unknown_reader`, `readers_disagree`, `unknown_slide`, `sample_count`, `sample_out_of_range`, `quality_unsupported`.

The identity of an image is the sha256 of its width, height, channels, bits and samples (`raw_sha256`), never the hash of a file.

## The decoder environment

The decoders are installed apart from the environments of the gates and the release, and only `readers.py` imports them. The lock file names one wheel per package by its sha256, for Python 3.12 on Linux x86_64.

```sh
python3.12 -m venv ~/.venvs/imaging
PIP="$HOME/.venvs/imaging/bin/python -m pip" W=$HOME/.cache/imaging-wheels
OPT="--no-deps --require-hashes -r tools/imaging/requirements-imaging.lock"
$PIP download --only-binary=:all: -d $W $OPT
$PIP install --no-index --find-links $W $OPT
python3 tools/imaging/preflight_imaging.py
```

The preflight goes along one chain: lock, sha256 of the wheel, list of files inside the wheel, installed file. Then it makes every slide, lets both readers read back every supported form, and refuses a slide file that git tracks. It compares neither bytecode files nor pip nor the interpreter. Without the environment it ends with exit code 2, and the tests that need a decoder are skipped. A skipped test is not a passed one: a battery without the decoders does not count as a full pass.

## What is not claimed

- the speed of a browser, processing in floating point, color, perception, provenance or diagnosis;
- a tolerance for a lossy codec: the error of a JPEG round trip holds for one image, one setting and one version of the library;
- vendor formats and real slides: the readers have been tried on synthetic files only;
- that a decoder is right for every file on the allow-list: agreement of the two is evidence, not proof.
