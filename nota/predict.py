"""Read pitched notes from a single V4-style treble staff crop."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from experiment import RUN, detections, read_boxes, write
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    state = json.loads((RUN/'metadata.json').read_text())
    selected = state['selected']
    checkpoint = RUN/'training'/'weights'/Path(selected['checkpoint']).name
    model = YOLO(str(checkpoint), task='detect')
    with Image.open(args.image) as png:
        image = np.array(png.convert('L'))
    device = 0 if torch.cuda.is_available() else 'cpu'
    result = detections(model, [{'id':'staff'}], image_loader=lambda row:image, device=device)['staff']
    if result['error']:
        raise ValueError(result['error'])
    events = read_boxes(result['boxes'], *result['geometry'], selected['threshold'])
    write(args.output, dict(checkpoint=str(checkpoint), image=str(args.image),
        event_columns=['step','octave','alteration_semitones','duration_quarter_lengths'],
        events=events, **result))


if __name__ == '__main__':
    main()
