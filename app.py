import base64
import io
import os
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps

try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    import tensorflow.lite as tflite

app = Flask(__name__)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "digit_cnn.tflite")
interpreter = None
input_details = None
output_details = None


def load_model():
    global interpreter, input_details, output_details
    if interpreter is None and os.path.exists(MODEL_PATH):
        interpreter = tflite.Interpreter(model_path=MODEL_PATH)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
    return interpreter


def preprocess_pil(image):
    """Convert a PIL image to a centered 28x28 MNIST-style tensor."""
    gray = image.convert("L")
    arr = np.array(gray)

    # MNIST digits are white strokes on a black background.
    if arr.mean() > 127:
        arr = 255 - arr

    # Remove light background noise and crop around the digit bounding box.
    thresh = 30
    ys, xs = np.where(arr > thresh)
    if len(xs) > 0 and len(ys) > 0:
        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()
        cropped = arr[y_min : y_max + 1, x_min : x_max + 1]
        h, w = cropped.shape
        side = max(h, w)
        square = np.zeros((side, side), dtype=np.uint8)
        y_off = (side - h) // 2
        x_off = (side - w) // 2
        square[y_off : y_off + h, x_off : x_off + w] = cropped
        # Fit digit into a 20x20 box then pad to 28x28 (like official MNIST).
        digit_img = Image.fromarray(square).resize((20, 20), Image.Resampling.LANCZOS)
        padded = ImageOps.expand(digit_img, border=4, fill=0)
    else:
        padded = Image.fromarray(arr).resize((28, 28), Image.Resampling.LANCZOS)

    # Encode preview of the exact 28x28 image fed into the CNN.
    preview_buf = io.BytesIO()
    padded.resize((112, 112), Image.Resampling.NEAREST).save(preview_buf, format="PNG")
    preview_b64 = base64.b64encode(preview_buf.getvalue()).decode("ascii")

    arr_out = np.array(padded).astype("float32") / 255.0
    arr_out = arr_out.reshape(1, 28, 28, 1)
    return arr_out, f"data:image/png;base64,{preview_b64}"


def run_inference(pil_image):
    loaded = load_model()
    if loaded is None:
        return None, "ملف الموديل (digit_cnn.tflite) غير موجود. شغّل ملف Colab أولاً وضع الملف في جذر المشروع."

    x, preview_url = preprocess_pil(pil_image)
    loaded.set_tensor(input_details[0]["index"], x)
    loaded.invoke()
    probs = loaded.get_tensor(output_details[0]["index"])[0]
    probs_list = [round(float(p) * 100, 2) for p in probs]
    prediction = int(np.argmax(probs))
    confidence = probs_list[prediction]
    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": probs_list,
        "preview": preview_url,
    }, None


@app.route("/health")
def health():
    return "ok", 200


@app.route("/predict", methods=["POST"])
def predict_api():
    """JSON endpoint for the interactive drawing canvas and image uploads."""
    try:
        if request.is_json:
            data = request.get_json(silent=True) or {}
            image_data = data.get("image", "")
            if not image_data or "," not in image_data:
                return jsonify({"error": "من فضلك ارسم رقماً داخل المربع أولاً."}), 400
            raw = base64.b64decode(image_data.split(",", 1)[1])
            pil_image = Image.open(io.BytesIO(raw))
        else:
            uploaded = request.files.get("image")
            if not uploaded or uploaded.filename == "":
                return jsonify({"error": "من فضلك اختر صورة أولاً."}), 400
            if not uploaded.filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                return jsonify({"error": "صيغة الصورة يجب أن تكون PNG أو JPG أو BMP."}), 400
            pil_image = Image.open(uploaded)

        result, error = run_inference(pil_image)
        if error:
            return jsonify({"error": error}), 400
        return jsonify(result)
    except Exception as exc:
        app.logger.exception(exc)
        return jsonify({"error": "تعذر تحليل الصورة. جرّب رسم أو رفع صورة أوضح لرقم واحد."}), 500


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    probabilities = None
    preview = None
    error = None

    if request.method == "POST":
        uploaded = request.files.get("image")
        if not uploaded or uploaded.filename == "":
            error = "من فضلك اختر صورة أولاً."
        elif not uploaded.filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
            error = "صيغة الصورة يجب أن تكون PNG أو JPG أو BMP."
        else:
            try:
                pil_image = Image.open(uploaded)
                result, error = run_inference(pil_image)
                if result:
                    prediction = result["prediction"]
                    confidence = result["confidence"]
                    probabilities = result["probabilities"]
                    preview = result["preview"]
            except Exception as exc:
                error = "تعذر تحليل الصورة. جرّب صورة أوضح لرقم واحد."
                app.logger.exception(exc)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        probabilities=probabilities,
        preview=preview,
        error=error,
    )


if __name__ == "__main__":
    app.run(debug=True)
