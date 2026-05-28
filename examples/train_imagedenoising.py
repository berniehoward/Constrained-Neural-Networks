import hydra
from omegaconf import DictConfig

from constrained_neural_networks.main import main


@hydra.main(version_base=None, config_path="./../config", config_name="imagedenoising_tables")
# @hydra.main(version_base=None, config_path="./../config", config_name="imagedenoising_penalty_search")
# @hydra.main(version_base=None, config_path="./../config", config_name="imagedenoising_regularization_search")
# @hydra.main(version_base=None, config_path="./../config", config_name="imagedenoising")
def my_app(cfg: DictConfig) -> None:
    main(cfg)


if __name__ == "__main__":
    my_app()
