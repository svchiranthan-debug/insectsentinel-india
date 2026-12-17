import os
import io
import math
import random
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
import numpy as np

from backend.config import settings

# Unified 10 Curated Classes matching YOLO and Training Split Definitions + Out-of-Distribution
CLASS_NAMES = [
    "Tuta absoluta",
    "Spodoptera frugiperda",
    "Helicoverpa armigera",
    "Bactrocera dorsalis",
    "Nilaparvata lugens",
    "Schistocerca gregaria",
    "Apis cerana",
    "Tetragonula iridipennis",
    "Vespa velutina",
    "Chrysoperla carnea"
]

SPECIES_TAXONOMY = {
    "Tuta absoluta": {
        "genus": "Tuta",
        "family": "Gelechiidae",
        "category": "Invasive / Agricultural Pest",
        "common_name": "Tomato Leafminer / South American Pinworm",
        "risk_weight": 0.92,
        "base_accuracy": 0.91
    },
    "Spodoptera frugiperda": {
        "genus": "Spodoptera",
        "family": "Noctuidae",
        "category": "Invasive / Agricultural Pest",
        "common_name": "Fall Armyworm",
        "risk_weight": 0.95,
        "base_accuracy": 0.92
    },
    "Helicoverpa armigera": {
        "genus": "Helicoverpa",
        "family": "Noctuidae",
        "category": "Agricultural Pest",
        "common_name": "Cotton Bollworm / Gram Pod Borer",
        "risk_weight": 0.90,
        "base_accuracy": 0.89
    },
    "Bactrocera dorsalis": {
        "genus": "Bactrocera",
        "family": "Tephritidae",
        "category": "Agricultural Pest",
        "common_name": "Oriental Fruit Fly",
        "risk_weight": 0.85,
        "base_accuracy": 0.90
    },
    "Nilaparvata lugens": {
        "genus": "Nilaparvata",
        "family": "Delphacidae",
        "category": "Agricultural Pest",
        "common_name": "Brown Planthopper",
        "risk_weight": 0.88,
        "base_accuracy": 0.91
    },
    "Schistocerca gregaria": {
        "genus": "Schistocerca",
        "family": "Acrididae",
        "category": "Migratory",
        "common_name": "Desert Locust",
        "risk_weight": 0.98,
        "base_accuracy": 0.96
    },
    "Apis cerana": {
        "genus": "Apis",
        "family": "Apidae",
        "category": "Beneficial",
        "common_name": "Indian Honey Bee",
        "risk_weight": 0.10,
        "base_accuracy": 0.94
    },
    "Tetragonula iridipennis": {
        "genus": "Tetragonula",
        "family": "Apidae",
        "category": "Beneficial",
        "common_name": "Indian Stingless Bee / Dammer Bee",
        "risk_weight": 0.08,
        "base_accuracy": 0.88
    },
    "Vespa velutina": {
        "genus": "Vespa",
        "family": "Vespidae",
        "category": "Predatory",
        "common_name": "Asian Hornet / Yellow-Legged Hornet",
        "risk_weight": 0.78,
        "base_accuracy": 0.89
    },
    "Chrysoperla carnea": {
        "genus": "Chrysoperla",
        "family": "Chrysopidae",
        "category": "Beneficial Predator",
        "common_name": "Green Lacewing",
        "risk_weight": 0.10,
        "base_accuracy": 0.93
    },
    # Taxonomy aliases for backward compatibility with external datasets / presets
    "Apis dorsata": {
        "genus": "Apis",
        "family": "Apidae",
        "category": "Beneficial",
        "common_name": "Giant Honey Bee / Rock Bee",
        "risk_weight": 0.12,
        "base_accuracy": 0.92
    },
    "Apis florea": {
        "genus": "Apis",
        "family": "Apidae",
        "category": "Beneficial",
        "common_name": "Little Honey Bee / Dwarf Bee",
        "risk_weight": 0.10,
        "base_accuracy": 0.90
    },
    "Apis mellifera": {
        "genus": "Apis",
        "family": "Apidae",
        "category": "Beneficial",
        "common_name": "Western / European Honey Bee",
        "risk_weight": 0.10,
        "base_accuracy": 0.95
    },
    "Tetragonula spp.": {
        "genus": "Tetragonula",
        "family": "Apidae",
        "category": "Beneficial",
        "common_name": "Indian Stingless Bee",
        "risk_weight": 0.08,
        "base_accuracy": 0.88
    },
    "Vespa tropica": {
        "genus": "Vespa",
        "family": "Vespidae",
        "category": "Predatory",
        "common_name": "Greater Banded Hornet",
        "risk_weight": 0.72,
        "base_accuracy": 0.87
    },
    "Unknown / Other Insect": {
        "genus": "Incertae",
        "family": "Unclassified",
        "category": "Unknown / Other Insect",
        "common_name": "Unidentified / Non-Target Insect",
        "risk_weight": 0.25,
        "base_accuracy": 0.82
    }
}

VIEWPOINTS = ["Front", "Rear", "Left", "Right", "Top", "Bottom", "Diagonal", "Unknown"]

VIEWPOINT_ACCURACY_MODIFIERS = {
    "Top": 1.05,       # Dorsal view reveals distinct wing venation & abdominal banding
    "Diagonal": 1.02,  # Captures both dorsal patterns and lateral profile
    "Left": 0.98,      # Lateral view
    "Right": 0.98,
    "Front": 0.91,     # Head/antennal view, narrower feature footprint
    "Rear": 0.89,      # Tail/stinger profile only
    "Bottom": 0.84,    # Ventral features often shadowed or obscured
    "Unknown": 0.80
}

class BaseClassifier(ABC):
    """Abstract Base Class for Insect Species Classification"""

    @abstractmethod
    def classify(
        self, 
        crop_image: Any, 
        viewpoint: Optional[str] = None, 
        forced_species: Optional[str] = None,
        threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        """Classify species from crop with viewpoint-aware reasoning and OOD rejection"""
        pass

    @abstractmethod
    def load_weights(self, weights_path: str) -> bool:
        """Load trained PyTorch/timm/TensorFlow model weights"""
        pass


class RealSpeciesClassifier(BaseClassifier):
    """
    Production Deep Learning Species Classifier using EfficientNet-B0 weights.
    Performs forward inference on cropped insect image with entropy-based OOD rejection.
    """

    def __init__(self, weights_path: Optional[str] = None):
        models_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "models"
        )
        real_weights = os.path.join(models_dir, "efficientnet_b0_insects_real.pth")
        default_weights = real_weights if os.path.exists(real_weights) else os.path.join(models_dir, "efficientnet_b0_insects.pth")
        self.weights_path = weights_path or default_weights
        self.framework = "Ultralytics YOLO + EfficientNet-B0 (Production Model)"
        self.is_real_model = False
        self.model = None
        self.device = torch.device("cpu")
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self._load_checkpoint()

    def _load_checkpoint(self):
        if not self.weights_path or not os.path.exists(self.weights_path):
            self.is_real_model = False
            return

        try:
            ckpt = torch.load(self.weights_path, map_location=self.device, weights_only=False)
            model = models.efficientnet_b0(weights=None)
            num_classes = len(ckpt.get("classes", CLASS_NAMES))
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self.model = model
            self.is_real_model = True
        except Exception as e:
            print(f"Failed to initialize RealSpeciesClassifier: {e}")
            self.is_real_model = False

    def load_weights(self, weights_path: str) -> bool:
        self.weights_path = weights_path
        self._load_checkpoint()
        return self.is_real_model

    def classify(
        self,
        crop_image: Any = None,
        viewpoint: Optional[str] = None,
        forced_species: Optional[str] = None,
        threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        vp = viewpoint if viewpoint in VIEWPOINTS else "Top"
        vp_factor = VIEWPOINT_ACCURACY_MODIFIERS.get(vp, 0.90)
        ood_threshold = threshold if threshold is not None else settings.OOD_CONFIDENCE_THRESHOLD

        # Handle forced species / demo presets
        if forced_species and forced_species in SPECIES_TAXONOMY:
            meta = SPECIES_TAXONOMY[forced_species]
            base_acc = meta.get("base_accuracy", 0.90)
            confidence = min(0.99, max(0.40, base_acc * vp_factor))

            is_ood = confidence < ood_threshold and forced_species != "Unknown / Other Insect"
            final_species = "Unknown / Other Insect" if is_ood else forced_species
            final_meta = SPECIES_TAXONOMY[final_species]

            return {
                "species": final_species,
                "genus": final_meta["genus"],
                "family": final_meta["family"],
                "category": final_meta["category"],
                "common_name": final_meta["common_name"],
                "confidence": round(confidence, 3),
                "viewpoint": vp,
                "risk_weight": final_meta["risk_weight"],
                "notes": f"Preset Specimen: {forced_species} | Viewpoint: {vp}",
                "framework": self.framework,
                "is_ood_rejected": is_ood,
                "ood_threshold": ood_threshold,
                "rejection_reason": f"Preset confidence ({confidence:.2f}) was insufficient (< threshold {ood_threshold:.2f})." if is_ood else None
            }

        # Real Deep Learning Forward Pass on crop_image
        if self.is_real_model and self.model is not None and crop_image is not None:
            try:
                # Load PIL Image if path or bytes
                if isinstance(crop_image, str) and os.path.exists(crop_image):
                    pil_img = Image.open(crop_image).convert("RGB")
                elif isinstance(crop_image, Image.Image):
                    pil_img = crop_image.convert("RGB")
                elif isinstance(crop_image, bytes):
                    pil_img = Image.open(io.BytesIO(crop_image)).convert("RGB")
                else:
                    raise ValueError("Unsupported image input type")

                tensor_img = self.transform(pil_img).unsqueeze(0).to(self.device)

                with torch.no_grad():
                    logits = self.model(tensor_img)
                    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

                top_idx = int(np.argmax(probs))
                max_prob = float(probs[top_idx])

                # Shannon Entropy H = -sum(p * log(p))
                entropy = float(-np.sum(probs * np.log(probs + 1e-9)))
                norm_entropy = float(entropy / math.log(len(CLASS_NAMES)))

                # Modulate confidence by camera viewpoint
                raw_confidence = max_prob * vp_factor
                confidence = float(min(0.99, max(0.01, raw_confidence)))

                # Top-5 probabilities
                top5_indices = np.argsort(probs)[::-1][:5]
                top5 = [
                    {"species": CLASS_NAMES[i], "probability": round(float(probs[i]), 4)}
                    for i in top5_indices
                ]

                candidate_species = CLASS_NAMES[top_idx]

                # Scientific OOD Rejection Check:
                # If model confidence falls below ood_threshold OR normalized entropy is high (>0.85),
                # the sample is rejected as Out-of-Distribution (Unknown / Non-target)
                is_ood_rejected = (confidence < ood_threshold) or (norm_entropy > 0.88)
                rejection_reason = None

                if is_ood_rejected:
                    rejected_original = candidate_species
                    final_species = "Unknown / Other Insect"
                    rejection_reason = (
                        f"AI model confidence ({confidence:.1%}) below threshold ({ood_threshold:.1%}) "
                        f"with high entropy ({entropy:.2f}). Specimen '{rejected_original}' rejected to Unknown class."
                    )
                    notes = rejection_reason
                else:
                    final_species = candidate_species
                    notes = f"Classified via {self.framework}. Viewpoint: {vp} (Modifier {vp_factor:.2f})."

                final_meta = SPECIES_TAXONOMY.get(final_species, SPECIES_TAXONOMY["Unknown / Other Insect"])

                return {
                    "species": final_species,
                    "genus": final_meta["genus"],
                    "family": final_meta["family"],
                    "category": final_meta["category"],
                    "common_name": final_meta["common_name"],
                    "confidence": round(confidence, 3),
                    "entropy": round(entropy, 3),
                    "normalized_entropy": round(norm_entropy, 3),
                    "viewpoint": vp,
                    "risk_weight": final_meta["risk_weight"],
                    "notes": notes,
                    "framework": self.framework,
                    "top5": top5,
                    "is_ood_rejected": is_ood_rejected,
                    "ood_threshold": ood_threshold,
                    "rejection_reason": rejection_reason
                }
            except Exception as e:
                print(f"RealSpeciesClassifier error: {e}")

        # Fallback simulation
        return default_mock_classifier.classify(
            crop_image=crop_image,
            viewpoint=viewpoint,
            forced_species=forced_species,
            threshold=threshold
        )


class MockSpeciesClassifier(BaseClassifier):
    """
    Demo AI inference classifier simulating multi-view modeling and OOD rejection.
    Explicitly labeled as 'Demo AI inference'.
    """

    def __init__(self, weights_path: Optional[str] = None):
        self.framework = "Demo AI inference (EfficientNet-B3 Interface)"
        self.weights_path = weights_path

    def load_weights(self, weights_path: str) -> bool:
        self.weights_path = weights_path
        return True

    def classify(
        self, 
        crop_image: Any = None, 
        viewpoint: Optional[str] = None, 
        forced_species: Optional[str] = None,
        threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        vp = viewpoint if viewpoint in VIEWPOINTS else "Top"
        vp_factor = VIEWPOINT_ACCURACY_MODIFIERS.get(vp, 0.90)
        ood_threshold = threshold if threshold is not None else settings.OOD_CONFIDENCE_THRESHOLD

        if forced_species and forced_species in SPECIES_TAXONOMY:
            selected_species = forced_species
        else:
            candidates = list(CLASS_NAMES)
            weights = [0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10]
            selected_species = random.choices(candidates, weights=weights, k=1)[0]

        meta = SPECIES_TAXONOMY.get(selected_species, SPECIES_TAXONOMY["Unknown / Other Insect"])
        raw_conf = random.uniform(0.70, 0.98) * vp_factor
        confidence = min(0.99, max(0.40, raw_conf))

        is_ood_rejected = False
        rejection_reason = None

        if confidence < ood_threshold and selected_species != "Unknown / Other Insect":
            rejected_original = selected_species
            selected_species = "Unknown / Other Insect"
            meta = SPECIES_TAXONOMY[selected_species]
            is_ood_rejected = True
            rejection_reason = (
                f"AI confidence ({confidence:.2f}) was insufficient (< threshold {ood_threshold:.2f}). "
                f"Candidate '{rejected_original}' rejected to Unknown class to prevent false agrochemical alert."
            )
            notes = rejection_reason
        else:
            notes = f"Viewpoint: {vp} (Modifier {vp_factor:.2f}). Framework: {self.framework}"

        return {
            "species": selected_species,
            "genus": meta["genus"],
            "family": meta["family"],
            "category": meta["category"],
            "common_name": meta["common_name"],
            "confidence": round(confidence, 3),
            "viewpoint": vp,
            "risk_weight": meta["risk_weight"],
            "notes": notes,
            "framework": self.framework,
            "is_ood_rejected": is_ood_rejected,
            "ood_threshold": ood_threshold,
            "rejection_reason": rejection_reason
        }

default_mock_classifier = MockSpeciesClassifier()
default_real_classifier = RealSpeciesClassifier()

default_classifier = default_real_classifier if default_real_classifier.is_real_model else default_mock_classifier

