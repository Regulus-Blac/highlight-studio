"""Prepare an ignored preset sample package from a local clip or a generated fixture."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from services.demo_sample import DEFAULT_ASSETS, ENGINE, load_assets
from services.media.probe import binary, digest_file, probe
from services.media.plan import make_plan


def prepare(output=DEFAULT_ASSETS, source=None, title='默认示例 · 操作流程体验'):
    output = Path(output).resolve()
    if (output/'manifest.json').exists() or (output/'source.mp4').exists():
        raise ValueError('Example already exists; select a new output directory')
    output.mkdir(parents=True, exist_ok=True)
    target = output/'source.mp4'
    command = [binary('ffmpeg'), '-v', 'error', '-nostdin']
    if source:
        command += ['-i', str(Path(source).resolve()), '-t', '10.5', '-vf', 'scale=360:640:force_original_aspect_ratio=increase,crop=360:640,fps=30']
    else:
        command += ['-f', 'lavfi', '-i', 'testsrc2=size=360x640:rate=30:duration=10.5', '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=10.5']
    command += ['-map', '0:v:0', '-map', '0:a:0?' if source else '1:a:0', '-c:v', 'libx264', '-threads', '1', '-crf', '24', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-movflags', '+faststart', str(target)]
    subprocess.run(command, check=True, timeout=120)
    metadata = probe(target)
    if metadata['duration_seconds'] < 10.5:
        raise ValueError('Choose a source at least 10.5 seconds long')
    sha = digest_file(target); sample_id = sha[:32]
    spans = [(1, 2.8), (3.6, 5.2), (8.1, 10.1)]
    fps = metadata['fps_num']/metadata['fps_den']
    results = {}
    for ratio in ([9, 16], [16, 9]):
        width = 324 if ratio == [9, 16] else 360
        x = (360-width)/2
        boxes = [[x, 32, width]]*3 if ratio == [9, 16] else [[0, 210, width], [0, 200, width], [0, 200, width]]
        predictions = [{'frame': frame, 'bboxes': boxes[index]} for index, (start, end) in enumerate(spans) for frame in range(round(start*fps), round(end*fps))]
        result = {'api_version': '1', 'video_id': sample_id, 'target_ratio': ratio, 'engine': ENGINE, 'mock': True, 'predictions': predictions}
        make_plan(result, metadata)
        results[':'.join(map(str, ratio))] = result
    manifest = {'api_version': '1', 'sample_id': sample_id, 'sha256': sha, 'title': title, 'metadata': metadata, 'results': results,
                'provenance': {'kind': 'local-record' if source else 'generated-fixture', 'source_sha256': digest_file(source) if source else None}}
    (output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    load_assets(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='Existing local video; not uploaded or committed')
    parser.add_argument('--output', type=Path, default=DEFAULT_ASSETS)
    parser.add_argument('--title', default='默认示例 · 操作流程体验')
    args = parser.parse_args()
    data = prepare(args.output, args.source, args.title)
    print(f"Prepared explicit preset demo: {data['title']} ({data['metadata']['duration_seconds']:.1f}s)")


if __name__ == '__main__': main()
