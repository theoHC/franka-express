"""Prepare dataset for YOLO training.

Converts extracted frames into YOLO format with train/val split.
"""

import random
from pathlib import Path

import os
import shutil

import yaml

import cv2


class DatasetPreparer:
    """Prepare data."""

    def __init__(self, data_root, output_root, train_split=0.8):
        """Initialize necessary variables."""
        self.data_root = Path(data_root)
        self.output_root = Path(output_root)
        self.train_split = train_split

        # Map train names to class IDs
        self.train_classes = {
            'two_axle_low_wall_gondola': 0,
            '2_bay_hopper': 1,
            '3_axle_tank_car': 2,
            'three_bay_hopper': 3,
            '40_ft_boxcar': 4,
            '40_ft_reefer': 5,
            '50ft_box_car': 6,
            '50_ft_t_boxcar': 7,
            'covered_hopper': 8,
            'db_class191': 9,
            'hydrogen_gas_car': 10,
            'nyc_caboose': 11,
        }

    def setup_directories(self):
        """Create YOLO dataset directory structure."""
        dirs = [
            self.output_root / 'images' / 'train',
            self.output_root / 'images' / 'val',
            self.output_root / 'labels' / 'train',
            self.output_root / 'labels' / 'val'
        ]

        for dir_path in dirs:
            dir_path.mkdir(parents=True, exist_ok=True)

        return dirs

    def split_dataset(self, all_data):
        """Split data into train and validation sets."""
        random.shuffle(all_data)

        split_idx = int(len(all_data) * self.train_split)
        train_data = all_data[:split_idx]
        val_data = all_data[split_idx:]

        return train_data, val_data

    def save_yolo_format(self, data, split='train'):
        """Save data in YOLO format."""
        images_dir = self.output_root / 'images' / split
        labels_dir = self.output_root / 'labels' / split

        for item in data:
            img_path = item['image_path']

            # Copy image
            img_name = (
                f'{item["class_id"]:02d}_'
                f'{img_path.parent.parent.name}_{img_path.name}'
            )
            shutil.copy(img_path, images_dir / img_name)

            # Save label
            label_name = img_name.replace('.jpg', '.txt')
            label_path = labels_dir / label_name

            # YOLO format: class_id x_center y_center width height (normalized)
            with open(label_path, 'w') as f:
                bbox = item['bbox']
                (
                    f.write(f'{item["class_id"]} '
                            f'{bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}\n')
                )

        print(f'Saved {len(data)} samples to {split}')

    def create_yaml_config(self):
        """Create YAML configuration file for YOLO training."""
        config = {
            'path': str(self.output_root.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'nc': len(self.class_names),
            'names': self.class_names
        }

        yaml_path = self.output_root / 'dataset.yaml'
        with open(yaml_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)

        print(f'\nCreated dataset config: {yaml_path}')
        return yaml_path

    def prepare_dataset(self, use_auto_labels=True):
        """Prepare pipeline to prepare dataset."""
        print('Preparing YOLO dataset...')

        # Setup directories
        self.setup_directories()

        all_data = self.auto_generate_labels()

        # Split dataset
        train_data, val_data = self.split_dataset(all_data)

        # Save in YOLO format
        self.save_yolo_format(train_data, 'train')
        self.save_yolo_format(val_data, 'val')

        # Create YAML config
        yaml_path = self.create_yaml_config()

        print('\nDataset prepared!')
        print(f'  Train samples: {len(train_data)}')
        print(f'  Val samples: {len(val_data)}')
        print(f'  Config file: {yaml_path}')

        return yaml_path


if __name__ == '__main__':
    # Paths
    DATA_ROOT = (
        '/home/andnetdeboer/Documents/ME450Final_Ws/src/'
        'final-project-north-western-northwestern/franka_express/'
        'franka_express/data'
    )
    OUTPUT_ROOT = (
        '/home/andnetdeboer/Documents/ME450Final_Ws/src/'
        'final-project-north-western-northwestern/'
        'franka_express/franka_express/yolo_dataset'
    )

    # Prepare dataset
    preparer = DatasetPreparer(DATA_ROOT, OUTPUT_ROOT)

    yaml_path = preparer.prepare_dataset(use_auto_labels=True)
