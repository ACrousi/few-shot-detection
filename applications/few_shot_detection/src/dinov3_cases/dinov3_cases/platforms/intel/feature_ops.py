"""NumPy feature storage with an injected OpenVINO cosine operation."""
import numpy as np


class NumpyFeatureOps:
    def __init__(self, cosine):
        self._cosine = cosine

    def normalize(self, vector):
        norm = np.linalg.norm(vector)
        if not np.isfinite(vector).all() or norm < 1e-8:
            raise ValueError("Invalid object descriptor.")
        return vector / norm

    def stack(self, rows):
        return np.stack(rows)

    def concatenate(self, rows):
        return np.concatenate(rows)

    def cosine(self, query, references):
        return self._cosine(query, references)

    def similarity_maps(self, features, reference):
        return compute_similarity_maps(features, reference)


def compute_similarity_maps(features, reference):
    flat = features.reshape(-1, features.shape[-1])
    scores = np.full(len(flat), -1, dtype=np.float32)
    for start in range(0, len(flat), 2048):
        target = flat[start:start + 2048]
        best = scores[start:start + len(target)]
        for offset in range(0, len(reference), 2048):
            np.maximum(best, (target @ reference[offset:offset + 2048].T).max(axis=1), out=best)
    return scores.reshape(features.shape[:-1])
