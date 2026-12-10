"""Jervis-lite 4B — flagship conversational model of S.T.A.R.L.A.B xAI.

Same architecture as NEMATRON-XO (QSA complex attention, Eternal-RoPE memory,
complex RMS norm, Elbàlor neurons with ALS complex activation, NecroGraft
expansions, NecroMerge folding), same 4B-class backbone, but built to *talk*:
a speech-to-speech loop in front of it and a persona contract that is part of
the model, not a prompt bolted on at serving time.

Public identity, non-negotiable:
  Jervis-lite 4B, created by Elbàlor, under S.T.A.R.L.A.B xAI.
"""

from .persona import IDENTITY, SYSTEM_PROMPT, sanitize
from .brain import build_brain, RetrievalBrain, HFBrain
from elbalor import ALSComplexActivation, ElbalorNeuron

__version__ = "1.0.0"
__all__ = ["IDENTITY", "SYSTEM_PROMPT", "sanitize", "build_brain",
           "RetrievalBrain", "HFBrain", "ALSComplexActivation", "ElbalorNeuron"]
