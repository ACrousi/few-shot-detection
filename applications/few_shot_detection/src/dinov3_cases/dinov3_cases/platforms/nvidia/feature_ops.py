"""Torch feature operations, preserving tensors on their original device."""
import torch
import torch.nn.functional as F


class TorchFeatureOps:
    def normalize(self, vector):
        if not torch.isfinite(vector).all() or vector.norm() < 1e-8:
            raise ValueError("Invalid object descriptor.")
        return F.normalize(vector, dim=0)

    def stack(self, rows):
        return torch.stack(rows)

    def concatenate(self, rows):
        return torch.cat(rows)

    def cosine(self, query, references):
        return (query @ references.T).clamp(-1, 1).detach().cpu().numpy()

    def similarity_maps(self, features, reference):
        from .patches import compute_similarity_maps
        return compute_similarity_maps(features, reference).detach().cpu().numpy()
