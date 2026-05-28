import hydra
from omegaconf import DictConfig

from constrained_neural_networks.main import main



# @hydra.main(version_base=None, config_path="./../config", config_name="water")
@hydra.main(version_base=None, config_path="./../config", config_name="water_tables")
def my_app(cfg: DictConfig) -> None:
    main(cfg)


if __name__ == "__main__":
    my_app()
