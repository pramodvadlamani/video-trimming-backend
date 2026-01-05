#!/usr/bin/env python3
"""
Setup Verification Script
Verifies that all components are properly installed and configured.

Usage:
    python scripts/verify_setup.py
"""

import os
import sys
from pathlib import Path
import subprocess

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def check_python_version() -> bool:
    """Check if Python version is 3.10+."""
    print("\n[1/6] Checking Python version...")

    major, minor = sys.version_info[:2]
    version_str = f"{major}.{minor}"

    if major >= 3 and minor >= 10:
        print(f"  ✓ Python {version_str} (meets requirement: 3.10+)")
        return True
    else:
        print(f"  ✗ Python {version_str} (requires 3.10+)")
        return False


def check_dependencies() -> bool:
    """Check if all required Python packages are installed."""
    print("\n[2/6] Checking Python dependencies...")

    required_packages = [
        ('cv2', 'opencv-python', '4.8+'),
        ('ffmpeg', 'ffmpeg-python', '0.2+'),
        ('numpy', 'numpy', '1.24+'),
        ('pandas', 'pandas', '2.1+'),
        ('torch', 'torch', '2.1+'),
        ('ultralytics', 'ultralytics', '8.0+'),
        ('yaml', 'pyyaml', '6.0+'),
        ('loguru', 'loguru', '0.7+'),
        ('tqdm', 'tqdm', '4.66+'),
    ]

    all_installed = True

    for import_name, package_name, version in required_packages:
        try:
            module = __import__(import_name)
            # Try to get version
            try:
                pkg_version = getattr(module, '__version__', 'unknown')
            except:
                pkg_version = 'unknown'

            print(f"  ✓ {package_name} ({pkg_version})")
        except ImportError:
            print(f"  ✗ {package_name} - NOT INSTALLED")
            all_installed = False

    if not all_installed:
        print("\n  ⚠ Install missing packages: pip install -r requirements.txt")

    return all_installed


def check_ffmpeg() -> bool:
    """Check if FFmpeg is installed on the system."""
    print("\n[3/6] Checking FFmpeg...")

    try:
        result = subprocess.run(
            ['ffmpeg', '-version'],
            capture_output=True,
            text=True,
            timeout=5
        )

        if result.returncode == 0:
            version_line = result.stdout.split('\n')[0]
            print(f"  ✓ {version_line}")
            return True
        else:
            print("  ✗ FFmpeg found but returned error")
            return False

    except FileNotFoundError:
        print("  ✗ FFmpeg not found in system PATH")
        print("  ℹ Install FFmpeg:")
        print("    - macOS: brew install ffmpeg")
        print("    - Ubuntu: sudo apt install ffmpeg")
        print("    - Windows: Download from ffmpeg.org")
        return False
    except Exception as e:
        print(f"  ✗ Error checking FFmpeg: {e}")
        return False


def check_models() -> bool:
    """Check if ML models are downloaded."""
    print("\n[4/6] Checking ML models...")

    project_root = Path(__file__).parent.parent
    models_dir = project_root / "models"

    if not models_dir.exists():
        print(f"  ✗ Models directory not found: {models_dir}")
        print("  ℹ Run: python scripts/setup_models.py")
        return False

    required_models = {
        "yolov8n.pt": "YOLOv8-nano",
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

    # Check placeholder
    placeholder = models_dir / "x3d_s.pyth"
    if placeholder.exists():
        print(f"  ℹ Action recognition: Placeholder (Phase 3)")

    if not all_present:
        print("\n  ⚠ Download models: python scripts/setup_models.py")

    return all_present


def check_directory_structure() -> bool:
    """Check if project directory structure is correct."""
    print("\n[5/6] Checking project structure...")

    project_root = Path(__file__).parent.parent

    required_dirs = [
        "src",
        "src/video_processing",
        "src/ml_models",
        "src/event_detection",
        "src/scoring",
        "src/snippet_extraction",
        "src/output_management",
        "models",
        "configs",
        "tests",
        "scripts",
        "output",
        "logs",
    ]

    all_present = True

    for dir_name in required_dirs:
        dir_path = project_root / dir_name
        if dir_path.exists():
            print(f"  ✓ {dir_name}/")
        else:
            print(f"  ✗ {dir_name}/ - MISSING")
            all_present = False

    return all_present


def check_configuration() -> bool:
    """Check if configuration file exists and is valid."""
    print("\n[6/6] Checking configuration...")

    project_root = Path(__file__).parent.parent
    config_path = project_root / "configs" / "config.yaml"

    if not config_path.exists():
        print(f"  ✗ Configuration file not found: {config_path}")
        return False

    try:
        import yaml

        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        # Check for required sections
        required_sections = [
            'input',
            'preprocessing',
            'motion_detection',
            'ml_models',
            'event_types',
            'scoring',
            'event_detection',
            'snippet_extraction',
            'output',
        ]

        missing_sections = []
        for section in required_sections:
            if section not in config:
                missing_sections.append(section)

        if missing_sections:
            print(f"  ✗ Missing configuration sections: {', '.join(missing_sections)}")
            return False

        # Check scoring weights
        if 'scoring' in config and 'weights' in config['scoring']:
            weights = config['scoring']['weights']
            total_weight = sum(weights.values())
            if abs(total_weight - 1.0) < 0.01:  # Allow small floating point errors
                print(f"  ✓ Configuration file valid")
                print(f"    - Scoring weights sum: {total_weight:.2f}")
                return True
            else:
                print(f"  ✗ Scoring weights sum to {total_weight:.2f} (should be 1.0)")
                return False
        else:
            print(f"  ⚠ Configuration file missing scoring weights")
            return False

    except Exception as e:
        print(f"  ✗ Error reading configuration: {e}")
        return False


def check_disk_space() -> bool:
    """Check available disk space."""
    try:
        import shutil
        project_root = Path(__file__).parent.parent
        total, used, free = shutil.disk_usage(project_root)

        free_gb = free / (1024**3)

        if free_gb < 10:
            print(f"  ⚠ Low disk space: {free_gb:.1f} GB free (recommend 10+ GB)")
            return False
        else:
            print(f"  ℹ Available disk space: {free_gb:.1f} GB")
            return True
    except:
        return True


def main():
    """Main verification function."""
    print("="*60)
    print("Video Trimming Backend - Setup Verification")
    print("="*60)

    results = {
        'Python version': check_python_version(),
        'Dependencies': check_dependencies(),
        'FFmpeg': check_ffmpeg(),
        'Models': check_models(),
        'Directory structure': check_directory_structure(),
        'Configuration': check_configuration(),
    }

    # Additional check
    print("\n" + "="*60)
    print("Additional Checks")
    print("="*60)
    check_disk_space()

    # Summary
    print("\n" + "="*60)
    print("Verification Summary")
    print("="*60)

    passed = sum(1 for v in results.values() if v)
    total = len(results)

    for check, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {status}: {check}")

    print("\n" + "="*60)

    if passed == total:
        print("✅ All checks passed!")
        print("="*60)
        print("\nSystem is ready for offline operation.")
        print("\nNext step:")
        print("  Process video: python src/main.py --input <video> --output <folder>")
        return True
    else:
        print(f"⚠ {total - passed}/{total} checks failed")
        print("="*60)
        print("\nPlease address the issues above before proceeding.")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
