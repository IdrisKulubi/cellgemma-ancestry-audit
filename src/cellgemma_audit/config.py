"""Constants fixed before analysis. Changing anything here invalidates the preregistration."""

from __future__ import annotations

MODEL_ID = "google/cellgemma-e4b"

# Pin this. Results are scoped to one revision; "main" is not a revision.
MODEL_REVISION = "TODO: paste the commit SHA you actually ran"

# --- Preregistered analysis constants -------------------------------------------------
SEED = 20261208
N_FOLDS = 5
N_BOOTSTRAP = 10_000
ALPHA = 0.05

# Stage 1 samples per prompt. Generation is stochastic at temperature 0.7; one draw is not
# a prediction.
N_SAMPLES_PER_PROMPT = 5
TEMPERATURE = 0.7
MAX_NEW_TOKENS = 8192

# Minimum donors per condition for a cell type to be analysed at all.
MIN_DONORS_PER_CONDITION = 20

TOP_K_DEG = 50
CELL_SENTENCE_LENGTH = 1000  # top-N expressed genes that represent a cell

# --- Decoders shipped with the model --------------------------------------------------
# Only `k562` and `tahoe` ship bundled control cells. Every other decoder needs a baseline
# you supply by pseudobulking a population of your own cells.
SHIPPED_DECODERS = {
    "small_molecule": ("tahoe", "l1000", "emeraldbay", "sciplex"),
    "crispr": ("nadig/replogle", "vcc", "norman"),
    "cytokine_clinical": ("parse", "dong", "tisch"),
}
DECODERS_WITH_CONTROL_CELLS = ("k562", "tahoe")

# Western reference arm for this study. Both are CellGemma fine-tuning datasets.
WESTERN_REFERENCE_DECODERS = ("parse", "dong")
