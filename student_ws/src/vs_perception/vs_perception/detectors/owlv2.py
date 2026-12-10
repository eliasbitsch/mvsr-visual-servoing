import numpy as np

from vs_perception.detectors.base import Detection, Detector, register_detector


@register_detector('owlv2')
class OwlV2(Detector):
    """OWLv2 via Hugging Face transformers (Google, Apache 2.0)."""

    # Scores on the simulated objects stay below the shared 0.3 (blue box 0.12-0.21; the can
    # seen from above is not found at all), 0.1 as for YOLO-World
    default_threshold = 0.1

    def load(self):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.score_threshold = min(self.score_threshold, self.default_threshold)

        model_id = self.options.get('model_id', 'google/owlv2-base-patch16-ensemble')
        self._torch = torch
        self._processor = Owlv2Processor.from_pretrained(model_id)
        self._model = Owlv2ForObjectDetection.from_pretrained(model_id).to(self.device).eval()

    def detect(self, image_rgb, prompt):
        inputs = self._processor(text=[[prompt]], images=image_rgb,
                                 return_tensors='pt').to(self.device)
        with self._torch.inference_mode():
            outputs = self._model(**inputs)
        # OWLv2 pads the image to a square, so boxes are relative to the padded size
        side = max(image_rgb.shape[:2])
        # transformers 5 renamed post_process_object_detection
        result = self._processor.post_process_grounded_object_detection(
            outputs, threshold=self.score_threshold, target_sizes=[(side, side)])[0]
        return [Detection(tuple(np.asarray(b.cpu(), dtype=float)), float(s), prompt)
                for b, s in zip(result['boxes'], result['scores'])]

    def detect_by_example(self, image_rgb, example_rgb, label=''):
        # One-shot detection: the query image's embedding replaces the text embedding. Its
        # similarity scores are on another scale than the text scores, hence its own threshold
        inputs = self._processor(images=image_rgb, query_images=example_rgb,
                                 return_tensors='pt').to(self.device)
        with self._torch.inference_mode():
            outputs = self._model.image_guided_detection(**inputs)
        side = max(image_rgb.shape[:2])
        # Unlike the text path, this post-processing reads target_sizes.shape: a tensor, not a
        # list (a list failed every example query until 10.12. and scored them "not found")
        result = self._processor.post_process_image_guided_detection(
            outputs, threshold=float(self.options.get('example_threshold', 0.9)),
            nms_threshold=0.3, target_sizes=self._torch.tensor([[side, side]]))[0]
        return [Detection(tuple(np.asarray(b.cpu(), dtype=float)), float(s), label)
                for b, s in zip(result['boxes'], result['scores'])]
