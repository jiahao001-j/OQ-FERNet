from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from PIL import Image
from torch.utils.data import Dataset


RAFDB_CLASS_NAMES = [
    "neutral",
    "happiness",
    "sadness",
    "surprise",
    "fear",
    "disgust",
    "anger",
]


RAFDB_OFFICIAL_TO_UNIFIED = {
    1: 3,
    2: 4,
    3: 5,
    4: 1,
    5: 2,
    6: 6,
    7: 0,
}


class RAFDBDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        annotation_file: Optional[str] = None,
        image_dir: Optional[str] = None,
        use_aligned_images: bool = True,
        return_path: bool = False,
    ):
        super().__init__()

        self.root = Path(root)
        self.split = split.lower()
        self.transform = transform
        self.use_aligned_images = use_aligned_images
        self.return_path = return_path

        if self.split not in {"train", "test"}:
            raise ValueError("RAF-DB split must be 'train' or 'test'.")

        self.annotation_file = self._resolve_annotation_file(annotation_file)
        self.image_dir = self._resolve_image_dir(image_dir)

        self.samples = self._load_samples()

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No RAF-DB samples were found for split '{self.split}'."
            )

    def _resolve_annotation_file(
        self,
        annotation_file: Optional[str],
    ) -> Path:
        if annotation_file is not None:
            path = Path(annotation_file)

            if not path.is_absolute():
                path = self.root / path

            if not path.exists():
                raise FileNotFoundError(
                    f"Annotation file does not exist: {path}"
                )

            return path

        candidates = [
            self.root / "EmoLabel" / "list_patition_label.txt",
            self.root / "list_patition_label.txt",
            self.root / "labels" / "list_patition_label.txt",
        ]

        for path in candidates:
            if path.exists():
                return path

        raise FileNotFoundError(
            "RAF-DB annotation file could not be found."
        )

    def _resolve_image_dir(
        self,
        image_dir: Optional[str],
    ) -> Path:
        if image_dir is not None:
            path = Path(image_dir)

            if not path.is_absolute():
                path = self.root / path

            if not path.exists():
                raise FileNotFoundError(
                    f"Image directory does not exist: {path}"
                )

            return path

        candidates = [
            self.root / "Image" / "aligned",
            self.root / "aligned",
            self.root / "Image" / "original",
            self.root / "images",
            self.root,
        ]

        for path in candidates:
            if path.exists():
                return path

        raise FileNotFoundError(
            "RAF-DB image directory could not be found."
        )

    def _build_image_path(self, filename: str) -> Path:
        filename_path = Path(filename)

        if self.use_aligned_images:
            aligned_name = (
                f"{filename_path.stem}_aligned{filename_path.suffix}"
            )

            aligned_path = self.image_dir / aligned_name

            if aligned_path.exists():
                return aligned_path

        original_path = self.image_dir / filename

        if original_path.exists():
            return original_path

        aligned_name = (
            f"{filename_path.stem}_aligned{filename_path.suffix}"
        )

        aligned_path = self.image_dir / aligned_name

        if aligned_path.exists():
            return aligned_path

        raise FileNotFoundError(
            f"RAF-DB image could not be found: {filename}"
        )

    def _load_samples(self) -> List[Tuple[Path, int]]:
        samples = []

        prefix = "train" if self.split == "train" else "test"

        with open(
            self.annotation_file,
            "r",
            encoding="utf-8",
        ) as file:
            for line in file:
                line = line.strip()

                if not line:
                    continue

                parts = line.split()

                if len(parts) < 2:
                    continue

                filename = parts[0]

                if not filename.lower().startswith(prefix):
                    continue

                official_label = int(parts[1])

                if official_label not in RAFDB_OFFICIAL_TO_UNIFIED:
                    continue

                unified_label = RAFDB_OFFICIAL_TO_UNIFIED[
                    official_label
                ]

                image_path = self._build_image_path(filename)

                samples.append(
                    (
                        image_path,
                        unified_label,
                    )
                )

        return samples

    def get_image_paths(self) -> List[Path]:
        return [sample[0] for sample in self.samples]

    def get_class_distribution(self) -> Dict[str, int]:
        distribution = {
            class_name: 0
            for class_name in RAFDB_CLASS_NAMES
        }

        for _, label in self.samples:
            class_name = RAFDB_CLASS_NAMES[label]
            distribution[class_name] += 1

        return distribution

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        sample = {
            "image": image,
            "label": label,
            "intensity": None,
        }

        if self.return_path:
            sample["path"] = str(image_path)

        return sample