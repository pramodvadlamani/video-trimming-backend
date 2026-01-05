# Video Trimming Backend - Quick Start Guide

## What Was Built

A complete offline video processing system that converts long CCTV footage into scored, prioritized 15-second clips.

**Pipeline Stages:**
1. Video loading and validation
2. Motion detection (MOG2 background subtraction)
3. ML-based event detection (YOLOv8-nano person detection)
4. Event classification (30+ retail event types)
5. Weighted scoring (6 parameters)
6. Event aggregation and deduplication
7. Clip extraction with FFmpeg
8. Thumbnail generation
9. CSV manifest creation

## How to Use

### 1. Activate Environment
```bash
cd ~/Desktop/Projects/video-trimming-backend
source venv/bin/activate
```

### 2. Basic Usage
```bash
python src/main.py --input /path/to/video.mp4 --output ./output
```

### 3. Advanced Options

**Filter by minimum score (0-100):**
```bash
python src/main.py --input video.mp4 --output ./output --min-score 60
```

**Limit number of clips:**
```bash
python src/main.py --input video.mp4 --output ./output --max-clips 50
```

**Verbose logging:**
```bash
python src/main.py --input video.mp4 --output ./output --verbose
```

**Custom configuration:**
```bash
python src/main.py --input video.mp4 --output ./output --config custom_config.yaml
```

## Output Structure

After processing, your output directory will contain:

```
output/
├── clips/
│   ├── 001_20231215_143022_unauthorized_access_critical.mp4
│   ├── 002_20231215_145533_browsing_high.mp4
│   └── ...
├── thumbnails/
│   ├── 001_20231215_143022_unauthorized_access_critical.jpg
│   ├── 002_20231215_145533_browsing_high.jpg
│   └── ...
├── clips_manifest.csv       # Detailed scoring for each clip
├── summary.csv              # Processing statistics
└── summary.txt              # Human-readable summary
```

## Understanding the Output

### clips_manifest.csv

Contains detailed information for each clip:

| Column | Description | Range |
|--------|-------------|-------|
| clip_id | Sequential clip number | 1-N |
| filename | Generated clip filename | - |
| timestamp | When event occurred | ISO format |
| duration_sec | Clip duration | ~15 seconds |
| event_type | Classified event | See event taxonomy |
| event_type_score | Base score for event | 0-100 |
| motion_intensity | Motion level | 0-100 |
| motion_score | Motion importance | 0-100 |
| people_count | Max people in frame | 0+ |
| avg_people_count | Average people | 0+ |
| people_score | People importance | 0-100 |
| ml_confidence | Detection confidence | 0-1 |
| confidence_score | Confidence importance | 0-100 |
| time_of_day | Time category | Peak/Regular/After Hours/etc |
| time_factor_score | Time bonus | 0-20 |
| final_score | Weighted total score | 0-100 |
| priority_category | Priority level | Critical/High/Medium/Low/Minimal |

### Priority Categories

- **Critical (85-100)**: Immediate attention required (theft, vandalism, accidents)
- **High (70-84)**: Review soon (unauthorized access, loitering, crowd formation)
- **Medium (50-69)**: Normal review (customer service, browsing)
- **Low (30-49)**: Optional review (routine activity)
- **Minimal (0-29)**: Low importance (cleaning, minimal activity)

### Event Types

**Security Events (Base Score: 85-100)**
- Theft/Shoplifting
- Vandalism
- Slip and Fall
- Unauthorized Access
- Aggressive Behavior

**Crowd Events (Base Score: 70-85)**
- High Traffic
- Queue Formation
- Crowd Gathering
- Entry Rush
- Exit Rush

**Customer Service Events (Base Score: 60-75)**
- Checkout Activity
- Customer Assistance
- Product Inquiry
- Return/Exchange
- Complaint

**Operational Events (Base Score: 55-70)**
- Restocking Activity
- Spill/Cleanup
- Equipment Issue
- Delivery/Receiving

**Customer Activity (Base Score: 40-60)**
- Browsing
- Product Interaction
- Entry/Exit
- Loitering
- Waiting

**Routine Events (Base Score: 20-40)**
- Staff Walkthrough
- Cleaning
- Minimal Activity
- Regular Movement

## Scoring Weights

The system uses weighted scoring (configurable in `configs/config.yaml`):

| Parameter | Weight | Description |
|-----------|--------|-------------|
| Event Type | 40% | Base importance of event category |
| Motion Intensity | 15% | Level of movement detected |
| Duration | 10% | How long event lasted |
| People Count | 15% | Number of people involved |
| ML Confidence | 10% | Detection confidence |
| Time of Day | 10% | When event occurred |

## Customization

### Adjust Scoring Weights

Edit `configs/config.yaml`:

```yaml
scoring:
  weights:
    event_type: 0.40      # Increase to prioritize event type
    motion_intensity: 0.15
    duration: 0.10
    people_count: 0.15    # Increase to prioritize crowd events
    ml_confidence: 0.10
    time_of_day: 0.10     # Increase for time-based priorities
```

### Adjust Clip Duration

```yaml
snippet_extraction:
  clip_duration: 15      # Change to desired duration in seconds
  context_before: 5      # Seconds before event
  context_after: 10      # Seconds after event
```

### Adjust Detection Sensitivity

```yaml
motion_detection:
  threshold: 0.02        # Lower = more sensitive
  min_motion_area: 500   # Lower = detect smaller motions

ml_models:
  confidence_threshold: 0.25  # Lower = more detections
```

## Performance Tips

**For faster processing:**
- Reduce `sampling_fps` in config (default: 2 FPS)
- Increase `min_motion_area` to skip small motions
- Disable thumbnails: `generate_thumbnails: false`
- Use `--max-clips` to limit output

**For better accuracy:**
- Increase `sampling_fps` to 3-4 FPS
- Lower `confidence_threshold` to catch more events
- Adjust event classification thresholds in config

## Typical Processing Times

On a modern laptop (CPU-only):

| Video Length | Processing Time | Clips Generated |
|--------------|----------------|-----------------|
| 1 hour | ~5-10 minutes | 10-30 |
| 4 hours | ~20-40 minutes | 30-100 |
| 8 hours | ~40-80 minutes | 50-150 |

*Times vary based on motion activity and configuration*

## Troubleshooting

**"No events detected"**
- Lower motion detection threshold
- Check if video has actual motion
- Verify video format is supported

**"Too many clips generated"**
- Increase `min_event_score` threshold
- Use `--min-score` flag
- Use `--max-clips` to limit output
- Increase `min_motion_area`

**"Processing too slow"**
- Reduce sampling FPS
- Increase motion threshold
- Disable thumbnail generation
- Check video resolution (4K videos are slower)

**"Out of memory"**
- Process shorter segments
- Reduce sampling FPS
- Close other applications

## Log Files

Processing logs are saved to `logs/processing_<timestamp>.log`

Use `--verbose` flag for detailed DEBUG-level logging.

## Next Steps

1. **Test with sample video:** Start with a short (5-10 minute) video
2. **Review outputs:** Check clips_manifest.csv and generated clips
3. **Tune configuration:** Adjust weights and thresholds based on results
4. **Process full footage:** Run on full-length CCTV recordings
5. **Optimize workflow:** Use min-score and max-clips to filter results

## Support

For issues or questions, check:
- `logs/` directory for error details
- Configuration in `configs/config.yaml`
- Test files in `tests/` for examples
