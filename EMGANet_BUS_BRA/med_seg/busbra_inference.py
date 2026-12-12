"""Image-only prediction with the established 256x256 raw-intensity convention."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch


def load_image(path):
    """Return a 3x256x256 float tensor (0..255) plus original (width,height)."""
    with Image.open(path) as source:
        size = source.size
        image = source.convert('RGB').resize((256, 256), Image.Resampling.BILINEAR)
        pixels = np.array(image, dtype=np.float32).transpose(2, 0, 1).copy()
    return torch.from_numpy(pixels), size


@torch.inference_mode()
def predict_batch(model, images):
    """Accept CHW or BCHW images; return logits, foreground probabilities, masks.

    This changes the model to eval mode. Outputs are at prepared 256x256 geometry.
    Binary masks use two-class argmax, preserving the existing decision rule.
    """
    if images.ndim == 3:
        images = images.unsqueeze(0)
    if images.ndim != 4 or tuple(images.shape[1:]) != (3, 256, 256):
        raise ValueError('Prediction requires 3x256x256 or Bx3x256x256 images')
    model.eval()
    logits = model(images)
    if logits.shape != (images.shape[0], 2, 256, 256) or not torch.isfinite(logits).all():
        raise RuntimeError('Invalid prediction logits')
    return logits, logits.float().softmax(1)[:, 1], logits.argmax(1)


def export_predictions(model, paths, device, output, batch_size=4):
    """Predict without masks; write 0/255 PNGs, .npy probabilities and overlays.

    Preserve source dimensions as metadata; do not claim source-resolution scores.
    Filenames include a sequence number so duplicate input basenames cannot collide.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for offset in range(0, len(paths), batch_size):
        group = paths[offset:offset+batch_size]
        loaded = [load_image(p) for p in group]
        images = torch.stack([x[0] for x in loaded]).to(device)
        _, probabilities, masks = predict_batch(model, images)
        probs, predictions = probabilities.cpu().numpy(), masks.cpu().numpy()
        for j, path in enumerate(group):
            stem = f'{offset+j:04d}_{Path(path).stem}'
            mask_file = output/f'{stem}_predicted_mask.png'
            probability_file = output/f'{stem}_foreground_probability.npy'
            overlay_file = output/f'{stem}_predicted_overlay.png'
            Image.fromarray((predictions[j]*255).astype(np.uint8)).save(mask_file)
            np.save(probability_file, probs[j])
            rgb = loaded[j][0].numpy().transpose(1, 2, 0).astype(np.uint8)
            overlay = rgb.copy()
            selected = predictions[j].astype(bool)
            overlay[selected] = (0.5*rgb[selected]+0.5*np.array([255, 0, 0])).astype(np.uint8)
            Image.fromarray(overlay).save(overlay_file)
            records.append({'input': str(path), 'actual_source_width': loaded[j][1][0],
                            'actual_source_height': loaded[j][1][1], 'output_geometry': '256x256',
                            'mask': str(mask_file), 'probability': str(probability_file),
                            'overlay': str(overlay_file)})
    return records
