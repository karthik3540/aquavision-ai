from dataclasses import dataclass, field
from typing import Literal, Protocol
import numpy as np

Category = Literal["no_visible_abnormality","white_spot_indicators","black_gill_indicators","multiple_abnormalities","unable_to_assess"]

@dataclass
class Detection:
    bounding_box: tuple[int,int,int,int]
    detection_confidence: float

@dataclass
class Crop:
    image: np.ndarray
    occlusion: float = 0.0
    clipped: bool = False

@dataclass
class Screen:
    screening_category: Category
    classification_confidence: float | None
    quality_status: str
    warnings: list[str] = field(default_factory=list)

class DetectionEngine(Protocol):
    def detect(self, image: np.ndarray) -> list[Detection]: ...

class ScreeningEngine(Protocol):
    def screen(self, crops: list[Crop]) -> list[Screen]: ...
