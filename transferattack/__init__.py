"""
DSD — Dual Stochastic Diversification for Transferable Adversarial Attacks on ViTs.

Public attack registry. Only DSD (our method) is exposed from `collection/`;
all comparison baselines live in their original sub-packages.
"""

from .collection.DSD import DSD

# Comparison baselines (gradient-based, input-transformation, model-related).
from .gradient.mifgsm  import MIFGSM
from .gradient.nifgsm  import NIFGSM
from .gradient.emifgsm import EMIFGSM
from .gradient.vmifgsm import VMIFGSM
from .gradient.pgn     import PGN
from .gradient.dta     import DTA
from .gradient.gra     import GRA
from .gradient.gff     import GFF_Attack

from .input_transformation.bsr import BSR
from .input_transformation.sia import SIA

from .model_related.gns          import GNS
from .model_related.pna_patchout import PNA_PatchOut
from .model_related.tgr          import TGR
from .model_related.ll2s         import LL2S
from .model_related.fpr          import FPR


attack_zoo = {
    # Ours
    'dsd':          DSD,

    # Gradient-based baselines
    'mifgsm':       MIFGSM,
    'nifgsm':       NIFGSM,
    'emifgsm':      EMIFGSM,
    'vmifgsm':      VMIFGSM,
    'pgn':          PGN,
    'dta':          DTA,
    'gra':          GRA,
    'gff':          GFF_Attack,

    # Input-transformation baselines
    'sia':          SIA,
    'bsr':          BSR,

    # Model-related baselines
    'gns':          GNS,
    'pna_patchout': PNA_PatchOut,
    'tgr':          TGR,
    'll2s':         LL2S,
    'fpr':          FPR,
}

__version__ = '1.0.0'
