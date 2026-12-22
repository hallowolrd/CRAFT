"""E3: one route-weighted history sphere per complete expert FFN."""
from expert_e2 import ExpertE2
from expert_joint_craft import ExpertJointCRAFT
from expert_manifold import main as run_manifold


class ExpertE3(ExpertE2, ExpertJointCRAFT):
    """Use E2's solver with ExpertJointCRAFT's contiguous FC1+FC2 groups."""

    def _finish(self, sphere, d, row):
        # Joint CRAFT uses the first FC key internally for base's group parser.
        row["group"] = row["group"].rsplit(".", 1)[0]
        return super()._finish(sphere, d, row)


if __name__ == "__main__":
    run_manifold("expert_e3", ExpertE3)
