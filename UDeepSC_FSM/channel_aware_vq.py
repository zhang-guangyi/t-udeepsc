"""Conditional expected receiver-codeword MSE for fixed hard TX indices."""
import torch


def expected_codebook_loss(features, embedding, tx_indices, transition):
    # Features N,G,D; embedding G,K,D; tx N,G; transition K,K.
    if features.ndim != 3 or embedding.ndim != 3 or tx_indices.shape != features.shape[:2]:
        raise ValueError('Expected N,G,D features, G,K,D codewords and N,G TX indices')
    if embedding.shape[0] != features.shape[1] or embedding.shape[2] != features.shape[2]:
        raise ValueError('Feature and codebook dimensions differ')
    if transition.shape != (embedding.shape[1], embedding.shape[1]):
        raise ValueError('Transition matrix must be K by K')
    probabilities = transition.detach().to(device=features.device, dtype=torch.float32)[tx_indices]
    distances = (features.detach().float().unsqueeze(-2)
                 - embedding.float().unsqueeze(0)).square().mean(-1)
    return (probabilities * distances).sum(-1).mean()
