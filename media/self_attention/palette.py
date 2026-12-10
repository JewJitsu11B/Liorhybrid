"""Shared colours for the self-attention video: pastels with at least 7:1 contrast on the background.

Contrast against BG #07070d (WCAG relative luminance): FG 17.4, BUTTER 16.0, SAGE 13.2, PEACH 13.2,
BLUE 12.2, LAVENDER 11.4, PINK 11.1, MIST 10.3, DIM 8.4.
"""
from manim import ManimColor

FG = ManimColor("#eeeef6")        # main text
DIM = ManimColor("#a9a9c0")       # secondary text, axes
BLUE = ManimColor("#9ccfff")      # queries; negative signs; route 1
PINK = ManimColor("#ffa6d2")      # positive signs
SAGE = ManimColor("#b5dcae")      # values
PEACH = ManimColor("#ffc69c")     # keys; route 2
LAVENDER = ManimColor("#cdb8ff")  # flux, phase
BUTTER = ManimColor("#ffe39a")    # light cone, emphasis
ZERO = ManimColor("#15151f")      # empty cell fill
