# predict_grad.py
# Updated: dynamic box sizing based on lesion region (U-MODE+), ResNet50 Grad-CAM,
# single green box when disease != 'normal' (no label on image), no box for normal.
#
# Path (local): /mnt/data/predict_grad.py

import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input as resnet_preprocess

# -----------------------
# Config
# -----------------------
CLASS_NAMES = ['cataract', 'diabetic_retinopathy', 'glaucoma', 'normal']
HEAT_SIZE = (224, 224)     # ResNet heatmap size
MIN_LESSION_AREA_FRAC = 0.0005
MILD_MAX = 0.005
MOD_MAX = 0.02

# -----------------------
# Safe image load (handles unicode paths on Windows)
# -----------------------
def _load_image_cv2(path):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        # fallback to PIL
        from tensorflow.keras.preprocessing.image import load_img, img_to_array
        pil = load_img(path)
        arr = img_to_array(pil).astype('uint8')
        img = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return img

# -----------------------
# safe overlay (aligns shapes/chan)
# -----------------------
def safe_add_weighted(A, B, alpha=0.6, beta=0.4, gamma=0):
    if A is None or B is None:
        raise ValueError("safe_add_weighted: one of inputs is None")
    def _to_bgr(img):
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img
    A2 = _to_bgr(A)
    B2 = _to_bgr(B)
    if A2.dtype != np.uint8:
        A2 = np.clip(A2, 0, 255).astype(np.uint8)
    if B2.dtype != np.uint8:
        B2 = np.clip(B2, 0, 255).astype(np.uint8)
    if (A2.shape[0] != B2.shape[0]) or (A2.shape[1] != B2.shape[1]):
        B2 = cv2.resize(B2, (A2.shape[1], A2.shape[0]), interpolation=cv2.INTER_LINEAR)
    if A2.shape != B2.shape:
        raise RuntimeError(f"safe_add_weighted shape mismatch A{A2.shape} B{B2.shape}")
    return cv2.addWeighted(A2, float(alpha), B2, float(beta), float(gamma))

# -----------------------
# ResNet50 Grad-CAM (initialized once)
# -----------------------
_RESNET = None
_RESNET_GRAD = None

def _init_resnet(layer_name="conv5_block3_out"):
    global _RESNET, _RESNET_GRAD
    if _RESNET is None:
        _RESNET = ResNet50(weights="imagenet", include_top=True)
    if _RESNET_GRAD is None:
        _RESNET_GRAD = Model(inputs=_RESNET.input,
                             outputs=[_RESNET.get_layer(layer_name).output, _RESNET.output])
    return _RESNET_GRAD

def generate_resnet_heatmap(img_path, layer_name="conv5_block3_out"):
    """
    Returns:
      heatmap_small: float array (Hc,Wc) values 0..1 (from conv feature map mean)
      superimposed_224: 224x224 BGR image (orig + heat)
    """
    grad_model = _init_resnet(layer_name)
    pil = load_img(img_path, target_size=HEAT_SIZE)
    arr = img_to_array(pil).astype(np.float32)
    x = np.expand_dims(arr, axis=0)
    x_proc = resnet_preprocess(x.copy())

    # ensure TF tensor for GradientTape
    x_tensor = tf.convert_to_tensor(x_proc, dtype=tf.float32)

    with tf.GradientTape() as tape:
        # run forward
        conv_out, preds = grad_model(x_tensor, training=False)
        class_idx = tf.argmax(preds[0])
        loss = preds[:, class_idx]

    # grads w.r.t conv feature map
    grads = tape.gradient(loss, conv_out)   # tensor shape (1,Hc,Wc,C)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2)).numpy()   # (C,)

    conv_val = conv_out[0].numpy()   # (Hc,Wc,C)
    for i in range(conv_val.shape[-1]):
        conv_val[..., i] *= pooled_grads[i]

    heat = np.mean(conv_val, axis=-1)   # (Hc,Wc)
    heat = np.maximum(heat, 0)
    if heat.max() > 0:
        heat = heat / (heat.max() + 1e-8)

    # optional amplify/sharpen to make red regions stronger (U-MODE friendly)
    heat = cv2.GaussianBlur(heat.astype(np.float32), (3,3), 0)
    heat = np.power(np.clip(heat, 0, 1), 1.6)

    # superimposed small (224)
    heat_u8 = np.uint8(255 * heat)
    heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    orig_224 = cv2.cvtColor(arr.astype('uint8'), cv2.COLOR_RGB2BGR)
    superimposed = safe_add_weighted(orig_224, heat_color, alpha=0.6, beta=0.4)

    return heat, superimposed

# -----------------------
# Extract lesion contours from heatmap resized to original image res
# -----------------------
def extract_lesions_from_heatmap(orig_bgr, heatmap_norm):
    """
    orig_bgr: original image BGR
    heatmap_norm: float map (0..1) same resolution as orig
    returns: list of lesion dicts {bbox, area_frac, mean_intensity, contour_area, mask}
    """
    h, w = orig_bgr.shape[:2]
    heat_u8 = np.uint8(np.clip(heatmap_norm * 255.0, 0, 255))

    # blur + threshold (sensitive to pick disease blobs)
    blur = cv2.GaussianBlur(heat_u8, (7,7), 0)
    _, thr = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # morphological clean
    kernel = np.ones((5,5), np.uint8)
    thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN, kernel, iterations=1)
    thr = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, kernel, iterations=1)

    cnts, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lesions = []
    for c in cnts:
        area = cv2.contourArea(c)
        area_frac = area / float(h * w)
        if area_frac < MIN_LESSION_AREA_FRAC:
            continue
        x,y,ww,hh = cv2.boundingRect(c)
        mask = np.zeros((h,w), dtype=np.uint8)
        cv2.drawContours(mask, [c], -1, 255, -1)
        mean_int = float(cv2.mean(heatmap_norm, mask=mask)[0])
        lesions.append({
            "bbox": (x, y, x+ww, y+hh),
            "area_frac": area_frac,
            "mean_intensity": mean_int,
            "contour_area": float(area),
            "mask": mask
        })
    return lesions, thr

# -----------------------
# Choose primary lesion
# -----------------------
def severity_from_area(area_frac):
    if area_frac < MILD_MAX:
        return "mild", 1
    if area_frac < MOD_MAX:
        return "moderate", 2
    return "severe", 3

def choose_primary_lesion(lesions):
    if not lesions:
        return None
    for L in lesions:
        sev, score = severity_from_area(L['area_frac'])
        L['severity'] = sev
        L['severity_score'] = score
    # priority severity -> area -> intensity
    lesions_sorted = sorted(lesions, key=lambda x: (x['severity_score'], x['area_frac'], x['mean_intensity']), reverse=True)
    return lesions_sorted[0]

# -----------------------
# Dynamic box sizing based on lesion region
# -----------------------
def dynamic_box_adjust(bbox, img_shape):
    """
    bbox: (x1,y1,x2,y2)
    img_shape: (h,w)
    Behavior:
      - If bbox covers a large fraction of image, shrink it a bit (to avoid huge full-frame boxes)
      - If bbox is tiny, expand moderately for visibility
      - Keep everything clamped to image bounds
      - This makes size dynamic and proportional to lesion region
    """
    if bbox is None:
        return None
    x1,y1,x2,y2 = bbox
    h, w = img_shape[:2]
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    area_frac = (bw * bh) / float(w * h)

    # shrink large boxes > 30% area by shrink_factor
    if area_frac > 0.30:
        shrink_factor = 0.80
    elif area_frac > 0.15:
        shrink_factor = 0.88
    else:
        shrink_factor = 1.0

    # expand tiny boxes < 1.5% by expansion
    if area_frac < 0.015:
        expand_factor = 1.25
    elif area_frac < 0.05:
        expand_factor = 1.1
    else:
        expand_factor = 1.0

    # combined factor
    factor = shrink_factor * expand_factor

    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    new_w = int(round(bw * factor))
    new_h = int(round(bh * factor))

    # if new dims too small, set minimum
    min_w = int(0.08 * w)
    min_h = int(0.08 * h)
    if new_w < min_w:
        new_w = min_w
    if new_h < min_h:
        new_h = min_h

    # clamp max dims
    max_w = int(0.60 * w)
    max_h = int(0.60 * h)
    new_w = min(new_w, max_w)
    new_h = min(new_h, max_h)

    nx1 = max(0, cx - new_w//2)
    ny1 = max(0, cy - new_h//2)
    nx2 = min(w-1, cx + new_w//2)
    ny2 = min(h-1, cy + new_h//2)
    return (int(nx1), int(ny1), int(nx2), int(ny2))

# -----------------------
# Main function expected by Flask
# -----------------------
def predict_disease(image_path, model_path):
    """
    Returns:
      {
        predicted_disease, confidence, all_probabilities,
        grad_cam (BGR numpy), boxed_image (BGR numpy), bbox (x1,y1,x2,y2 or None),
        lesions: list
      }
    """
    # 1) load original image
    orig = _load_image_cv2(image_path)   # BGR
    oh, ow = orig.shape[:2]

    # 2) load classifier model
    model = load_model(model_path, compile=False)

    # robustly get model input size
    try:
        in_shape = model.input_shape
        if isinstance(in_shape, list):
            in_shape = in_shape[0]
        target_h = int(in_shape[1]) if in_shape[1] else HEAT_SIZE[0]
        target_w = int(in_shape[2]) if in_shape[2] else HEAT_SIZE[1]
    except Exception:
        target_h, target_w = HEAT_SIZE

    # 3) prepare classifier input and predict
    pil = load_img(image_path, target_size=(target_h, target_w))
    arr = img_to_array(pil).astype(np.float32) / 255.0
    x = np.expand_dims(arr, axis=0)
    preds = model.predict(x)
    if isinstance(preds, (list, tuple)):
        preds = preds[0]
    preds = preds[0]
    pred_idx = int(np.argmax(preds))
    pred_label = CLASS_NAMES[pred_idx] if pred_idx < len(CLASS_NAMES) else "unknown"
    confidence = float(preds[pred_idx])

    # 4) generate ResNet heatmap (small) and superimposed 224x224
    heat_small, superimposed_224 = generate_resnet_heatmap(image_path)

    # 5) resize heat_small to original resolution (float 0..1)
    heat_orig = cv2.resize(heat_small.astype(np.float32), (ow, oh), interpolation=cv2.INTER_LINEAR)
    heat_orig = np.clip(heat_orig, 0.0, 1.0)

    # 6) make gradcam overlay (orig resolution)
    heat_uint = np.uint8(heat_orig * 255.0)
    heat_color_orig = cv2.applyColorMap(heat_uint, cv2.COLORMAP_JET)
    gradcam_orig = safe_add_weighted(orig.copy(), heat_color_orig, alpha=0.6, beta=0.4, gamma=0)

    # 7) extract lesions from heatmap (orig)
    lesions_raw, mask = extract_lesions_from_heatmap(orig, heat_orig)
    lesions_info = []
    for L in lesions_raw:
        sev, score = severity_from_area(L['area_frac'])
        info = {
            "bbox": L['bbox'],
            "area_frac": L['area_frac'],
            "mean_intensity": L['mean_intensity'],
            "contour_area": L['contour_area'],
            "severity": sev,
            "severity_score": score
        }
        lesions_info.append(info)

    # 8) choose primary lesion (priority severity then area)
    primary = choose_primary_lesion(lesions_info)

    # 9) compute final chosen bbox dynamically and draw green box if disease != normal
    chosen_bbox = None
    boxed = orig.copy()
    if pred_label != "normal" and primary is not None:
        # dynamic adjust
        chosen_bbox = dynamic_box_adjust(primary['bbox'], orig.shape)
        if chosen_bbox is not None:
            x1,y1,x2,y2 = chosen_bbox
            # draw green box (BGR)
            color = (0, 200, 0)
            thickness = 4
            cv2.rectangle(boxed, (x1,y1), (x2,y2), color, thickness)
            # NO label text per your request (only green box)
    else:
        # if normal ensure no bbox
        chosen_bbox = None
        boxed = orig.copy()

    # return dictionary for main.py to consume
    return {
        "predicted_disease": pred_label,
        "confidence": confidence,
        "all_probabilities": dict(zip(CLASS_NAMES, [float(p) for p in preds])),
        "grad_cam": gradcam_orig,
        "boxed_image": boxed,
        "bbox": chosen_bbox,
        "lesions": lesions_info
    }

# End of file
