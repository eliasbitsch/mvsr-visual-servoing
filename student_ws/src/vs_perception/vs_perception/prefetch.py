"""Downloads the weights of the evaluated models into the model volume before a campaign.

Run inside the fm container (README, section "Evaluation"):
    $VS_PYTHON -m vs_perception.prefetch
A network hiccup then cannot fail a block halfway through a long campaign: every later load reads
the local copy. Retries each download a few times; files already present are not fetched again.
"""
import sys
import time

# Hugging Face models of the final comparison (detector name -> model id)
HF_MODELS = [
    'IDEA-Research/grounding-dino-tiny',   # main detector
    'IDEA-Research/grounding-dino-base',   # larger variant in the comparison
    'google/owlv2-base-patch16-ensemble',  # text vs. example image in the benchmark
]
# Ultralytics assets, downloaded on first use to VS_WEIGHTS_DIR
ULTRALYTICS_WEIGHTS = ['sam2.1_t.pt']      # SAM 2 tracker
ATTEMPTS = 4


def with_retries(what, fetch):
    for attempt in range(1, ATTEMPTS + 1):
        try:
            fetch()
            print(f'ok      {what}', flush=True)
            return True
        except Exception as exc:  # network errors come in many types (OSError, HTTPError, ...)
            print(f'retry   {what} ({attempt}/{ATTEMPTS}): {exc}', flush=True)
            time.sleep(10 * attempt)
    print(f'FAILED  {what}', flush=True)
    return False


def main():
    from huggingface_hub import snapshot_download

    from vs_perception.registry import weights_path

    results = [with_retries(model_id, lambda m=model_id: snapshot_download(m))
               for model_id in HF_MODELS]
    for name in ULTRALYTICS_WEIGHTS:
        def fetch(name=name):
            from ultralytics import SAM
            SAM(weights_path(name))
        results.append(with_retries(name, fetch))
    sys.exit(0 if all(results) else 1)


if __name__ == '__main__':
    main()
