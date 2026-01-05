#!/usr/bin/env python3
"""
Model Download Script
Run once with internet connection to download all required ML models.
After this, the system runs completely offline.

Usage:
    python scripts/setup_models.py
"""

import os
import sys
from pathlib import Path
from typing import Optional
import hashlib

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def download_yolov8_nano(models_dir: Path) -> bool:
    """Download YOLOv8-nano model (~6MB) for person detection."""
    print("\n[1/2] Downloading YOLOv8-nano model...")

    try:
        from ultralytics import YOLO
        import shutil

        model_path = models_dir / "yolov8n.pt"

        if model_path.exists():
            print(f"  ✓ Model already exists at {model_path}")
            return True

        # Download model (will be cached by ultralytics)
        model = YOLO('yolov8n.pt')

        # Check multiple possible locations where ultralytics might save the model
        possible_locations = [
            Path.home() / '.cache' / 'ultralytics' / 'yolov8n.pt',
            Path.home() / 'Library' / 'Application Support' / 'Ultralytics' / 'yolov8n.pt',
            Path.cwd() / 'yolov8n.pt',  # Current working directory
            models_dir.parent / 'yolov8n.pt',  # Project root
        ]

        # Try to find and copy the model
        for cache_path in possible_locations:
            if cache_path.exists():
                shutil.move(str(cache_path), str(model_path))
                print(f"  ✓ YOLOv8-nano downloaded successfully ({model_path.stat().st_size / 1e6:.1f} MB)")
                return True

        print("  ✗ Failed to find downloaded YOLOv8-nano model")
        print(f"  ℹ Searched locations: {[str(p) for p in possible_locations]}")
        return False

    except Exception as e:
        print(f"  ✗ Error downloading YOLOv8-nano: {e}")
        return False


def create_placeholder_action_model(models_dir: Path) -> bool:
    """
    Create placeholder for action recognition model.
    Note: Actual X3D-S model integration will be implemented in Phase 3.
    For now, we'll use motion detection and object detection only.
    """
    print("\n[2/2] Setting up action recognition model...")

    model_path = models_dir / "x3d_s.pyth"

    if model_path.exists():
        print(f"  ✓ Action model placeholder exists")
        return True

    # Create a placeholder file
    try:
        model_path.write_text("# Placeholder for X3D-S action recognition model\n")
        print(f"  ⚠ Placeholder created (will be replaced in Phase 3)")
        print(f"  ℹ For MVP, we'll use motion + object detection only")
        return True
    except Exception as e:
        print(f"  ✗ Error creating placeholder: {e}")
        return False


def verify_models(models_dir: Path) -> bool:
    """Verify all required models are present."""
    print("\n" + "="*60)
    print("Verifying model files...")
    print("="*60)

    required_models = {
        "yolov8n.pt": "YOLOv8-nano (person detection)",
        "x3d_s.pyth": "Action recognition (placeholder)",
    }

    all_present = True

    for model_file, description in required_models.items():
        model_path = models_dir / model_file
        if model_path.exists():
            size_mb = model_path.stat().st_size / 1e6
            print(f"  ✓ {description}: {size_mb:.1f} MB")
        else:
            print(f"  ✗ {description}: MISSING")
            all_present = False

    return all_present


def check_dependencies() -> bool:
    """Check if required Python packages are installed."""
    print("\n" + "="*60)
    print("Checking dependencies...")
    print("="*60)

    required_packages = [
        ('cv2', 'opencv-python'),
        ('torch', 'torch'),
        ('ultralytics', 'ultralytics'),
        ('pandas', 'pandas'),
        ('yaml', 'pyyaml'),
    ]

    all_installed = True

    for import_name, package_name in required_packages:
        try:
            __import__(import_name)
            print(f"  ✓ {package_name}")
        except ImportError:
            print(f"  ✗ {package_name} - NOT INSTALLED")
            all_installed = False

    if not all_installed:
        print("\n⚠ Missing dependencies detected!")
        print("Run: pip install -r requirements.txt")

    return all_installed


def main():
    """Main setup function."""
    print("="*60)
    print("Video Trimming Backend - Model Setup")
    print("="*60)
    print("\nThis script will download required ML models (~6-10 MB)")
    print("Internet connection required for initial download only.\n")

    # Get project root directory
    project_root = Path(__file__).parent.parent
    models_dir = project_root / "models"

    # Create models directory
    models_dir.mkdir(exist_ok=True)
    print(f"Models directory: {models_dir}")

    # Check dependencies first
    if not check_dependencies():
        print("\n" + "="*60)
        print("❌ Setup Failed: Missing dependencies")
        print("="*60)
        print("\nPlease run: pip install -r requirements.txt")
        return False

    # Download models
    print("\n" + "="*60)
    print("Downloading models...")
    print("="*60)

    success = True

    # Download YOLOv8-nano
    if not download_yolov8_nano(models_dir):
        success = False

    # Create action model placeholder
    if not create_placeholder_action_model(models_dir):
        success = False

    # Verify all models
    if not verify_models(models_dir):
        success = False

    # Final status
    print("\n" + "="*60)
    if success:
        print("✅ Setup Complete!")
        print("="*60)
        print("\nAll models downloaded and verified.")
        print("System is now ready for offline operation.")
        print("\nNext steps:")
        print("  1. Verify setup: python scripts/verify_setup.py")
        print("  2. Process video: python src/main.py --input <video> --output <folder>")
    else:
        print("❌ Setup Failed")
        print("="*60)
        print("\nSome models failed to download.")
        print("Please check your internet connection and try again.")

    return success


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
