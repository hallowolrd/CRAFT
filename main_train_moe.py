"""Entry point for the Switch Transformer (ViT-MoE) CRAFT transfer experiment.

This is a separate entry so that the original ``main_train.py`` reproduction path
stays untouched.  It uses exactly the same data pipeline, server, clients and
CRAFT implementation; only the model and the per-round timing instrumentation
differ.
"""

from fed.client import Clients
from fed.dataset import init_dataset
from fed.federate_timed import FL_train_timed
from fed.server import Server
from utils.args import args_parser
from utils.utils import load_cfg, select_device, set_seed


def main(cfg):
    """Set up data, server, clients, and run CRAFT training on the ViT-MoE model."""
    set_seed(cfg.seed)
    select_device(cfg)
    dataset = init_dataset(cfg)
    server = Server(cfg)
    clients = Clients(cfg, dataset)
    FL_train_timed(cfg, server, clients, dataset)


if __name__ == "__main__":
    arg = args_parser()
    cfg = load_cfg(arg)
    main(cfg)
