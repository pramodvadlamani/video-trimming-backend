# Video Trimming Backend

Offline backend system for processing long CCTV retail footage and extracting important 15-second event snippets with intelligent scoring.

## Features

- **Fully Offline**: Runs without internet connection after initial setup
- **Intelligent Event Detection**: Identifies 30+ retail event types
- **Weighted Scoring System**: Scores clips based on 6 parameters
- **Prioritized Output**: Clips sorted by importance (Critical/High/Medium/Low)
- **Detailed CSV Reports**: Complete scoring breakdown for analysis
- **Laptop Optimized**: CPU-only processing, memory efficient

## Event Categories

- **Security Events**: Theft, vandalism, slip/fall, unauthorized access
- **Crowd Events**: High traffic, crowd formation, rush hours
- **Customer Service**: Assistance requests, checkout, queues
- **Operational**: Restocking, spills, deliveries, equipment issues
- **Customer Activity**: Browsing, entry/exit, product comparison
- **Routine Events**: Cleaning, walkthroughs, normal traffic

## Scoring System

Each clip is scored 0-100 based on:
- Event Type (40%): Base importance of detected event
- Motion Intensity (15%): Amount and speed of movement
- Duration (10%): How long the event lasted
- People Count (15%): Number of people involved
- ML Confidence (10%): Model confidence level
- Time of Day (10%): Bonuses for after-hours, peak times

## Project Structure

```
video-trimming-backend/
├── src/
│   ├── video_processing/      # Video I/O, frame extraction
│   ├── ml_models/              # Model loading, inference
│   ├── event_detection/        # Event classification
│   ├── scoring/                # Scoring engine
│   ├── snippet_extraction/     # Clip extraction, encoding
│   ├── output_management/      # CSV generation, file organization
│   └── main.py                 # Main orchestrator & CLI
├── models/                     # Pre-trained ML models (download once)
├── configs/                    # Configuration files
├── tests/                      # Unit and integration tests
├── output/                     # Generated clips and reports
├── logs/                       # Processing logs
└── requirements.txt            # Python dependencies
```

## Installation

### Step 1: Initial Setup (Requires Internet)

```bash
# Navigate to project directory
cd ~/Desktop/projects/video-trimming-backend

# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate  # macOS/Linux
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Download ML models (one-time, ~200MB)
python scripts/setup_models.py
```

### Step 2: Verify Installation

```bash
python scripts/verify_setup.py
```

## Usage

### Basic Usage (Offline)

```bash
# Activate environment
source venv/bin/activate

# Process video
python src/main.py --input /path/to/cctv_footage.mp4 --output ./output
```

### Advanced Options

```bash
# Custom configuration
python src/main.py \
  --input video.mp4 \
  --output ./output \
  --config configs/custom_config.yaml

# Filter by minimum score
python src/main.py \
  --input video.mp4 \
  --output ./output \
  --min-score 60

# Limit number of clips
python src/main.py \
  --input video.mp4 \
  --output ./output \
  --max-clips 50

# Verbose mode
python src/main.py \
  --input video.mp4 \
  --output ./output \
  --verbose
```

## Output

After processing, the output folder contains:

```
output/
├── clips/
│   ├── 001_20231215_143022_theft_critical.mp4
│   ├── 002_20231215_143145_checkout_medium.mp4
│   └── ...
├── thumbnails/
│   ├── 001_thumbnail.jpg
│   └── ...
├── clips_manifest.csv      # Detailed scores for all clips
├── summary.csv             # Processing statistics
└── summary.txt             # Human-readable summary
```

### CSV Output

`clips_manifest.csv` includes:
- All scoring parameters (event type, motion, duration, people count, etc.)
- Final weighted score (0-100)
- Priority category (Critical/High/Medium/Low)
- Event metadata and review notes
- Pre-sorted by final score (highest first)

## Configuration

Edit `configs/config.yaml` to customize:
- Scoring weights (adjust importance of each parameter)
- Event type scores (prioritize specific events)
- Detection thresholds (tune for your footage)
- Performance settings (CPU threads, memory limits)
- Output preferences (clip duration, format, thumbnails)

## System Requirements

### Minimum
- CPU: Quad-core (Intel i5/Ryzen 5)
- RAM: 8GB
- Storage: 10GB free space
- OS: Windows 10+, macOS 10.15+, or Linux

### Recommended
- CPU: 6-8 core processor
- RAM: 16GB
- Storage: 20GB+ free space (SSD preferred)
- OS: Latest version

### Not Required
- GPU (runs on CPU only)
- Internet connection (after initial setup)

## Performance

Expected processing speed on typical laptop:
- **3-5x real-time**: 1 hour video processed in 12-20 minutes
- **Memory usage**: 2-4GB RAM peak
- **Storage**: Output = 1-5% of input video size

## Development Status

- [x] Project structure setup
- [ ] Phase 1: Video processing foundation
- [ ] Phase 2: Motion detection
- [ ] Phase 3: ML model integration
- [ ] Phase 4: Scoring engine
- [ ] Phase 5: Event aggregation
- [ ] Phase 6: Snippet extraction
- [ ] Phase 7: CSV generation
- [ ] Phase 8: Output organization
- [ ] Phase 9: CLI integration
- [ ] Phase 10: Testing & optimization

## License

TBD

## Support

For issues or questions, refer to the project documentation or implementation plan.
