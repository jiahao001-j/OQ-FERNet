import math
from pathlib import Path
from typing import Callable, Dict, List, Optional

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


AFFECTNET_CLASS_NAMES = [
    "neutral",
    "happiness",
    "sadness",
    "surprise",
    "fear",
    "disgust",
    "anger",
]


VALID_EXPRESSION_IDS = set(range(7))


class AffectNetDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        annotation_file: Optional[str] = None,
        image_dir: Optional[str] = None,
        return_path: bool = False,
        use_intensity: bool = True,
    ):
        super().__init__()

        self.root = Path(root)
        self.split = split.lower()
        self.transform = transform
        self.return_path = return_path
        self.use_intensity = use_intensity

        if self.split not in {
            "train",
            "training",
            "val",
            "validation",
        }:
            raise ValueError(
                "AffectNet split must be 'train' or 'validation'."
            )

        self.annotation_file = self._resolve_annotation_file(
            annotation_file
        )

        self.image_dir = self._resolve_image_dir(image_dir)

        self.dataframe = self._load_annotations()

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

        if self.split in {"train", "training"}:
            filenames = [
                "training.csv",
                "train.csv",
            ]
        else:
            filenames = [
                "validation.csv",
                "val.csv",
            ]

        search_dirs = [
            self.root,
            self.root / "Manually_Annotated_file_lists",
            self.root / "annotations",
        ]

        for directory in search_dirs:
            for filename in filenames:
                path = directory / filename

                if path.exists():
                    return path

        raise FileNotFoundError(
            "AffectNet annotation file could not be found."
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
            self.root / "Manually_Annotated_Images",
            self.root / "images",
            self.root,
        ]

        for path in candidates:
            if path.exists():
                return path

        raise FileNotFoundError(
            "AffectNet image directory could not be found."
        )

    @staticmethod
    def _find_column(
        dataframe: pd.DataFrame,
        candidates: List[str],
    ) -> str:
        normalized_columns = {
            column.lower().strip(): column
            for column in dataframe.columns
        }

        for candidate in candidates:
            candidate_lower = candidate.lower()

            if candidate_lower in normalized_columns:
                return normalized_columns[candidate_lower]

        raise KeyError(
            f"None of the required columns were found: {candidates}"
        )

    def _load_annotations(self) -> pd.DataFrame:
        dataframe = pd.read_csv(self.annotation_file)

        self.path_column = self._find_column(
            dataframe,
            [
                "subDirectory_filePath",
                "filepath",
                "file_path",
                "path",
                "image",
                "image_path",
            ],
        )

        self.expression_column = self._find_column(
            dataframe,
            [
                "expression",
                "label",
                "emotion",
            ],
        )

        if self.use_intensity:
            self.arousal_column = self._find_column(
                dataframe,
                [
                    "arousal",
                ],
            )
        else:
            self.arousal_column = None

        dataframe = dataframe.copy()

        dataframe[self.expression_column] = pd.to_numeric(
            dataframe[self.expression_column],
            errors="coerce",
        )

        dataframe = dataframe.dropna(
            subset=[self.expression_column]
        )

        dataframe[self.expression_column] = dataframe[
            self.expression_column
        ].astype(int)

        dataframe = dataframe[
            dataframe[self.expression_column].isin(
                VALID_EXPRESSION_IDS
            )
        ]

        if self.use_intensity:
            dataframe[self.arousal_column] = pd.to_numeric(
                dataframe[self.arousal_column],
                errors="coerce",
            )

            dataframe = dataframe.dropna(
                subset=[self.arousal_column]
            )

            dataframe = dataframe[
                dataframe[self.arousal_column].between(
                    -1.0,
                    1.0,
                    inclusive="both",
                )
            ]

        dataframe = dataframe.reset_index(drop=True)

        return dataframe

    def _resolve_image_path(
        self,
        relative_path: str,
    ) -> Path:
        relative_path = str(relative_path).strip()

        path = Path(relative_path)

        if path.is_absolute() and path.exists():
            return path

        candidates = [
            self.image_dir / relative_path,
            self.root / relative_path,
        ]

        for candidate in candidates:
            if candidate.exists():
                return candidate

        raise FileNotFoundError(
            f"AffectNet image could not be found: {relative_path}"
        )

    @staticmethod
    def normalize_arousal(arousal: float) -> float:
        if math.isnan(arousal):
            raise ValueError("Arousal value cannot be NaN.")

        arousal = max(-1.0, min(1.0, float(arousal)))

        return (arousal + 1.0) / 2.0

    def get_image_paths(self) -> List[Path]:
        paths = []

        for relative_path in self.dataframe[
            self.path_column
        ].tolist():
            paths.append(
                self._resolve_image_path(relative_path)
            )

        return paths

    def get_class_distribution(self) -> Dict[str, int]:
        distribution = {
            class_name: 0
            for class_name in AFFECTNET_CLASS_NAMES
        }

        labels = self.dataframe[
            self.expression_column
        ].tolist()

        for label in labels:
            distribution[
                AFFECTNET_CLASS_NAMES[int(label)]
            ] += 1

        return distribution

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]

        relative_path = row[self.path_column]

        image_path = self._resolve_image_path(
            relative_path
        )

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        label = int(
            row[self.expression_column]
        )

        if self.use_intensity:
            arousal = float(
                row[self.arousal_column]
            )
            intensity = self.normalize_arousal(arousal)
        else:
            arousal = None
            intensity = None

        sample = {
            "image": image,
            "label": label,
            "intensity": intensity,
        }

        if self.use_intensity:
            sample["arousal"] = arousal

        if self.return_path:
            sample["path"] = str(image_path)

        return sample