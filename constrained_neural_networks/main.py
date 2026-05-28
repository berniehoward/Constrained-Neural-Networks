import torch

from constrained_neural_networks.constraints import generate_constraints
from constrained_neural_networks.dataloader import load_data_wrapper
from constrained_neural_networks.loss import Loss, loss_wrapper
from constrained_neural_networks.networks import generate_neural_network
from constrained_neural_networks.optimization import generate_constraints_minimizer
from constrained_neural_networks.training import optimize_model
from constrained_neural_networks.utils import fix_seed, configuration_processor

torch.set_printoptions(precision=10)


def main(c):
    """
    The main function which should be called with a fitting configuration.
    c is the input configuration, which dictates the run.
    """
    c = configuration_processor(c)
    torch.set_default_dtype(eval(c.run.precision))
    print(f"Default dtype = {torch.get_default_dtype()}")
    fix_seed(c.run.seed)
    dataloaders = load_data_wrapper(c.data)
    if 'scale' not in c.constraint:
        c.constraint.scale = dataloaders['train'].dataset.rscale
    con_fnc = generate_constraints(c.constraint)
    min_con_fnc = generate_constraints_minimizer(c.minimization,con_fnc)
    model = generate_neural_network(c.model, con_fnc=min_con_fnc)
    model.to(c.run.device)
    try:
        optimizer = torch.optim.Adam([{"params": model.params.base.parameters()},
                                      {"params": model.params.h.parameters()},
                                      {'params': model.params.close.parameters(), 'lr': c.optimizer.lr * 0.1}], lr=c.optimizer.lr)
    except:
        optimizer = torch.optim.Adam([{"params": model.params.convs1.parameters()},
                                      {"params": model.params.convs2.parameters()},
                                      {'params': model.params.close.parameters(), 'lr': c.optimizer.lr * 0.1}], lr=c.optimizer.lr)
        # optimizer = torch.optim.Adam(model.parameters(), lr=c.optimizer.lr)
    loss_fnc = loss_wrapper(c.run.loss_indices, c.run.loss_type)
    loss = optimize_model(c, model, dataloaders, optimizer, loss_fnc)
    return loss
