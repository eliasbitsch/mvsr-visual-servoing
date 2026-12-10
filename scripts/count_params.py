#!/usr/bin/env python3
"""Counts the parameters of the local models from their weights (CPU only, no GPU needed).

    docker compose run --rm --no-deps fm bash -lc '$VS_PYTHON /repo/scripts/count_params.py'

Hugging Face models are loaded with transformers; the SAM 2 tracker through ultralytics.
GGUF files (local VLMs on the host) are read with the gguf package if paths are given:
    count_params.py --gguf /models/gemma-4-e4b.gguf /models/qwen4-35b-a3b.gguf
Prints one CSV line per model: name,parameters,source.
"""
import argparse
import sys


def hf(model_id, cls_name):
    import transformers
    cls = getattr(transformers, cls_name)
    model = cls.from_pretrained(model_id)
    return sum(p.numel() for p in model.parameters())


def sam2(weights):
    from ultralytics import SAM
    from vs_perception.registry import weights_path
    model = SAM(weights_path(weights))
    return sum(p.numel() for p in model.model.parameters())


def gguf_params(path):
    from gguf import GGUFReader
    reader = GGUFReader(path)
    total = 0
    for t in reader.tensors:
        n = 1
        for d in t.shape:
            n *= int(d)
        total += n
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', nargs='*', default=[])
    args = ap.parse_args()
    jobs = [
        ('grounding_dino_tiny', lambda: hf('IDEA-Research/grounding-dino-tiny',
                                           'AutoModelForZeroShotObjectDetection')),
        ('grounding_dino_base', lambda: hf('IDEA-Research/grounding-dino-base',
                                           'AutoModelForZeroShotObjectDetection')),
        ('owlv2_base_patch16', lambda: hf('google/owlv2-base-patch16-ensemble',
                                          'Owlv2ForObjectDetection')),
        ('sam2.1_tiny', lambda: sam2('sam2.1_t.pt')),
    ]
    jobs += [(path.rsplit('/', 1)[-1], lambda p=path: gguf_params(p)) for path in args.gguf]
    print('name,parameters,source')
    for name, fn in jobs:
        try:
            print(f'{name},{fn()},counted from weights', flush=True)
        except Exception as exc:  # one missing model must not hide the others
            print(f'{name},,failed: {exc}'.replace('\n', ' ')[:300], flush=True)
            print(exc, file=sys.stderr)


if __name__ == '__main__':
    main()
