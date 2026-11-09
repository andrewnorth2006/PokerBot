# Typed containers for encoded decision inputs and supervised training targets.
# Encoding cards, seats, chip amounts, and history belongs in state_to_numeric.py.
from dataclasses import dataclass, field
from typing import Any


@dataclass
class NumericTargetAction:
    # Integer class index in the encoder's fixed action vocabulary.
    # The model output and legal-action mask must use the same class ordering.
    action: int

    # Optional size target for a bet/raise, expressed as a raise-to total in
    # big blinds. None means no size target applies to this action.
    amount: float | None = None


@dataclass
class NumericPokerState:
    # Snapshot immediately before the hero acts. Features contain only the
    # information available at that decision; the target is stored separately.
    # The index and metadata are for tracing examples, not model input.
    decision_index: int

    # Fixed-length MLP input. The encoder defines the order of card vectors,
    # street/position categories, normalized chip values, flags, and history.
    # All seat-based blocks must use the same hero-relative seat ordering.
    # Lists keep this container independent of NumPy and PyTorch; convert to
    # float32 arrays or tensors when preparing model batches.
    features: list[float]

    # One flag per output class: True means the action is currently legal.
    # Keep this separate so training/inference can mask illegal predictions.
    legal_action_mask: list[bool]

    # Identifies the feature layout, category mappings, and normalization rules.
    # Increment when those conventions change, even if vector length does not.
    encoding_version: int = 2

    # Source details such as hand_id, source path, and original acting seat.
    # default_factory gives each state its own metadata dictionary.
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class NumericTrainingExample:
    # Pair encoded inputs with the observed next action for supervised learning.
    # Prediction-time code can use NumericPokerState without needing a label.
    state: NumericPokerState
    target: NumericTargetAction
