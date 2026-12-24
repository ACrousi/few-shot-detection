"""Text-guided proposals followed by per-object DINOv3 gallery retrieval."""

import hashlib
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import GalleryDetection
from .diagnostics import build_object_diagnostic
from .feature_ops import FeatureOps
from .gallery_files import gallery_groups, gallery_images


def encode_object(encoder, image, max_side, stride, *, ops: FeatureOps):
    """Prepare a gallery/profile image and normalize its explicit model descriptor."""
    prepared = encoder.prepare_image(image, max_side, stride)
    features, vector = encoder.encode_with_descriptor(prepared)
    return prepared, features, ops.normalize(vector)


def compute_lab_histogram(image):
    """L1-normalized joint L/a/b histogram (8x16x16), excluding transparent pixels.

    Use the original crop before model resize/padding so padding cannot bias color.
    """
    rgba = np.asarray(image.convert("RGBA"))
    mask = (rgba[..., 3] > 0).astype(np.uint8)
    if not mask.any():
        raise ValueError("Cannot compute Lab histogram for a fully transparent image.")
    lab = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2LAB)
    histogram = cv2.calcHist([lab], [0, 1, 2], mask, [8, 16, 16], [0, 256] * 3)
    histogram = histogram.reshape(-1)
    return histogram / histogram.sum()


def gallery_signature(root):
    entries = []
    for folder in gallery_groups(root):
        for path in gallery_images(folder):
            stat = path.stat()
            entries.append((folder.name, str(path), stat.st_mtime_ns, stat.st_size))
    return tuple(entries)


def _empty_match():
    return dict(label="unknown", score=None, candidate=None, margin=None,
                reason="empty_gallery", dino_score=None, lab_score=None, reference=None)


class ObjectGallery:
    def __init__(self, ops: FeatureOps):
        self.ops = ops
        self.gallery_version = None
        self.key = None
        self.features = None
        self.labels = []
        self.paths = []
        self.patch_banks = []
        self.reference_inputs = []
        self.lab_histograms = None

    def refresh(self, root, encoder, max_side, stride):
        signature = gallery_signature(root)
        key = (signature, max_side, stride)
        if key == self.key:
            return False
        features, labels, patch_banks, reference_inputs = [], [], [], []
        lab_histograms = []
        revision = hashlib.sha256()
        for label, filename, _, _ in signature:
            path = Path(filename)
            content = path.read_bytes()
            revision.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
            revision.update(hashlib.sha256(content).digest())
            with Image.open(io.BytesIO(content)) as source:
                if source.width * source.height > 25_000_000:
                    raise ValueError(f"Reference exceeds 25 megapixels: {filename}")
                image = ImageOps.exif_transpose(source).convert("RGBA")
            prepared, patches, descriptor = encode_object(encoder, image, max_side, stride, ops=self.ops)
            lab_histograms.append(compute_lab_histogram(image))
            features.append(descriptor)
            patch_banks.append(patches)
            reference_inputs.append(prepared)
            labels.append(label)
        # Publish a complete gallery only after all references have encoded successfully.
        self.features = self.ops.stack(features) if features else None
        self.lab_histograms = np.stack(lab_histograms) if lab_histograms else None
        self.gallery_version = revision.hexdigest()
        self.labels, self.key = labels, key
        self.paths = [entry[1] for entry in signature]
        self.patch_banks = patch_banks
        self.reference_inputs = reference_inputs
        return True

    def similarities(self, descriptor, lab_histogram):
        """Return separate DINO cosine and Lab histogram similarities."""
        dino = self.ops.cosine(descriptor[None], self.features)[0]
        lab = np.sqrt(self.lab_histograms * lab_histogram).sum(axis=1).clip(0, 1)
        return dino, lab

    def _rank_references(self, dino, lab, indices):
        # Lab decides; DINO, class name and reference order break exact ties.
        return sorted(indices, key=lambda i: (-float(lab[i]), -float(dino[i]),
                                              self.labels[i], i))

    def best_reference(self, descriptor, case="", *, lab_histogram, threshold=-1):
        indices = [i for i, label in enumerate(self.labels) if not case or label == case]
        if not indices:
            return None, None
        dino, lab = self.similarities(descriptor, lab_histogram)
        if not case:
            eligible = np.flatnonzero(dino >= threshold).tolist()
            # An unknown object still shows its closest DINO reference for inspection.
            indices = eligible or [max(indices, key=lambda i: float(dino[i]))]
        best = self._rank_references(dino, lab, indices)[0]
        return best, float(dino[best])

    def classify(self, descriptor, threshold, *, lab_histogram):
        """Gate references by DINO, then choose the class with the highest Lab score."""
        if self.features is None:
            return _empty_match()
        dino, lab = self.similarities(descriptor, lab_histogram)
        return self._classify_scores(dino, lab, threshold)

    def classify_batch(self, descriptors, threshold, *, lab_histograms):
        """One backend cosine operation for all current object scores."""
        if self.features is None:
            return [_empty_match() for _ in descriptors]
        dino = self.ops.cosine(descriptors, self.features)
        lab = np.sqrt(np.asarray(lab_histograms)[:,None,:] * self.lab_histograms[None,:,:]).sum(axis=2).clip(0,1)
        return [self._classify_scores(d, l, threshold) for d,l in zip(dino,lab)]

    def _classify_scores(self, dino, lab, threshold):
        eligible = np.flatnonzero(dino >= threshold).tolist()
        ranked = self._rank_references(dino, lab, eligible)
        if ranked:
            best = ranked[0]
            # Report the Lab gap between distinct eligible classes for diagnostics only.
            runner = next((i for i in ranked if self.labels[i] != self.labels[best]), None)
            gap = float(lab[best] - lab[runner]) if runner is not None else None
            reason = "matched"
        else:
            best = max(range(len(dino)), key=lambda i: float(dino[i]))
            gap = None
            reason = "low_similarity"
        label = self.labels[best]
        return dict(
            label=label if reason == "matched" else "unknown",
            score=float(dino[best]),
            dino_score=float(dino[best]),
            lab_score=float(lab[best]),
            candidate=label,
            margin=gap,
            reason=reason,
            reference=dict(case=label, name=Path(self.paths[best]).name),
        )


def recognize_image(image, settings, detector, encoder, gallery) -> list[GalleryDetection]:
    """Single-image workflow for platforms using the shared gallery."""
    image = image.convert("RGB")
    gallery.refresh(settings["gallery"], encoder, encoder.size, encoder.stride)
    proposals = detector.detect(image, settings["prompt"], settings["box_threshold"],
                                settings["max_detections"])
    return recognize_objects(image, proposals, encoder, gallery, encoder.size, encoder.stride,
                             settings["recognition_threshold"])


def recognize_objects(
    image,
    proposals,
    encoder,
    gallery: ObjectGallery,
    max_side,
    stride,
    threshold,
    diagnostics=None,
    defer_diagnostics=False,
) -> list[GalleryDetection]:
    results = []
    if not proposals:
        return results
    rois = [image.crop(proposal["bbox"]) for proposal in proposals]
    encoded = encoder.encode_regions(image, [proposal["bbox"] for proposal in proposals])
    if len(encoded) != len(proposals):
        raise ValueError("Encoder did not return one result per ROI")
    histograms = [compute_lab_histogram(roi) for roi in rois]
    descriptors = gallery.ops.stack([row[2] for row in encoded])
    classifications = gallery.classify_batch(descriptors, threshold, lab_histograms=histograms)
    for proposal, roi, row, lab_histogram, classification in zip(
            proposals, rois, encoded, histograms, classifications, strict=True):
        prepared, patches, descriptor = row
        result = dict(proposal, **classification)
        result["gallery_version"] = gallery.gallery_version
        if diagnostics is not None:
            # The crop already owns its pixels; retain it for on-demand diagnostics.
            context = dict(
                recognition_threshold=threshold,
                roi=roi,
                roi_size=roi.size,
                prepared=prepared,
                patches=patches,
                descriptor=descriptor,
                lab_histogram=lab_histogram,
            )
            diagnostics.append(
                {"context": context}
                if defer_diagnostics
                else build_object_diagnostic(context, gallery, max_side, stride)
            )
        results.append(result)
    return results
