"""E4: joint expert alignment and history weighted by token dispatch counts."""
from expert_e3 import ExpertE3
from expert_manifold import main as run_manifold


class ExpertE4(ExpertE3):
    """Each selected token contributes one to its expert, regardless of gate value."""

    route_stat = "activation_count"
    requires_activation_counts = True


if __name__ == "__main__":
    run_manifold("expert_e4", ExpertE4)
