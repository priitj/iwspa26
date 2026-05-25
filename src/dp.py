import opacus
from opacus.utils.batch_memory_manager import BatchMemoryManager
import numpy as np

def group_budget(e, delta, k):
    return (k * e, k * np.exp(k * e) * delta)

def group_budget_rev(group_e, group_delta, k):
    e = group_e / k
    d = group_delta / (k * np.exp(k * e))
    return e, d

def calc_sigma(epsilon, delta, n_samples, batch_size, epochs):
    sample_rate = batch_size / n_samples
    sigma = opacus.accountants.utils.get_noise_multiplier(
                target_epsilon=epsilon,
                target_delta=delta,
                sample_rate=sample_rate,
                epochs=epochs,
                accountant="rdp"
            )
    return sigma

def calc_sigma_q(epsilon, delta, q, steps):
    sigma = opacus.accountants.utils.get_noise_multiplier(
                target_epsilon=epsilon,
                target_delta=delta,
                sample_rate=q,
                steps=steps,
                accountant="rdp"
            )
    return sigma

def make_private(model, optimizer, train_dl, sigma, max_grad_norm, phys_batch_size=256):
    privacy_engine = opacus.PrivacyEngine(accountant="rdp")
    dpmodel, dpoptimizer, dpdl = privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=train_dl,
            noise_multiplier=sigma,
            max_grad_norm=max_grad_norm
        )
    batchmm = BatchMemoryManager(data_loader=dpdl,
            max_physical_batch_size=phys_batch_size,
            optimizer=dpoptimizer)
    return dpmodel, dpoptimizer, batchmm

