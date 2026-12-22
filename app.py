import base64
import io
import os
import tempfile
import traceback
from flask import Flask, jsonify, render_template, request
from PIL import Image

app = Flask(__name__)

HF_SPACE = os.environ.get("HF_SPACE", "fashn-ai/fashn-vton-1.5").strip()
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip() or None


def save_data_uri_to_temp(data_uri: str, suffix: str = ".jpg") -> str:
    if "," in data_uri:
        _, b64_data = data_uri.split(",", 1)
    else:
        b64_data = data_uri
    raw = base64.b64decode(b64_data)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    img.thumbnail((1024, 1024), Image.LANCZOS)
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    img.save(path, format="JPEG", quality=90)
    return path


def extract_result_path(result):
    if isinstance(result, str) and os.path.exists(result):
        return result
    if isinstance(result, dict):
        for k in ("path", "url", "image"):
            v = result.get(k)
            if isinstance(v, str) and os.path.exists(v):
                return v
    if isinstance(result, (list, tuple)):
        for item in result:
            found = extract_result_path(item)
            if found:
                return found
    return None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "space": HF_SPACE, "token_configured": bool(HF_TOKEN)})


@app.route("/api/tryon", methods=["POST"])
def api_tryon():
    data = request.get_json(silent=True) or {}
    person_uri = data.get("person_image", "")
    garment_uri = data.get("garment_image", "")
    category = data.get("category", "tops")

    if not person_uri or not garment_uri:
        return jsonify({"error": "Both person_image and garment_image are required."}), 400

    person_path = None
    garment_path = None
    out_path = None

    try:
        from gradio_client import Client, handle_file

        person_path = save_data_uri_to_temp(person_uri, ".jpg")
        garment_path = save_data_uri_to_temp(garment_uri, ".jpg")

        client = Client(HF_SPACE, hf_token=HF_TOKEN)

        # Inspect Space API endpoints dynamically so it works with fashn-vton-1.5 or duplicated Spaces
        api_info = client.view_api(return_format="dict")
        named = api_info.get("named_endpoints", {})

        result = None
        last_err = None

        # Try common VTON Space signatures cleanly
        candidate_calls = [
            lambda: client.predict(
                person_image=handle_file(person_path),
                garment_image=handle_file(garment_path),
                category=category,
                api_name="/tryon" if "/tryon" in named else next(iter(named.keys()), "/predict"),
            ),
            lambda: client.predict(
                handle_file(person_path),
                handle_file(garment_path),
                category,
                api_name=next(iter(named.keys()), "/predict"),
            ),
            lambda: client.predict(
                handle_file(person_path),
                handle_file(garment_path),
                api_name=next(iter(named.keys()), "/predict"),
            ),
        ]

        for fn in candidate_calls:
            try:
                result = fn()
                if result is not None:
                    break
            except Exception as exc:
                last_err = exc

        if result is None:
            raise RuntimeError(str(last_err) if last_err else "No image returned by Space.")

        out_path = extract_result_path(result)
        if not out_path:
            raise RuntimeError("AI model returned an unexpected output format.")

        with open(out_path, "rb") as f:
            b64_out = base64.b64encode(f.read()).decode("utf-8")

        return jsonify({"image": f"data:image/jpeg;base64,{b64_out}"})

    except Exception as e:
        traceback.print_exc()
        msg = str(e)
        if "ZeroGPU" in msg or "quota" in msg.lower():
            return jsonify({
                "error": "Free daily ZeroGPU quota reached on Hugging Face. Please try again later or duplicate the Space to your own account."
            }), 429
        return jsonify({"error": f"AI Try-On failed: {msg}"}), 500

    finally:
        # Strict privacy: immediately delete all temporary customer photos
        for p in (person_path, garment_path):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
