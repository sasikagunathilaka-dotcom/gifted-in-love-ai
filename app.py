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


def make_client():
    from gradio_client import Client
    try:
        return Client(HF_SPACE, token=HF_TOKEN)
    except TypeError:
        return Client(HF_SPACE, hf_token=HF_TOKEN)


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


@app.route("/api/debug-space")
def debug_space():
    try:
        client = make_client()
        info = client.view_api(return_format="dict")
        return jsonify({
            "space": HF_SPACE,
            "named_endpoints": list(info.get("named_endpoints", {}).keys()),
            "unnamed_endpoints": list(info.get("unnamed_endpoints", {}).keys()),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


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

    try:
        from gradio_client import handle_file

        person_path = save_data_uri_to_temp(person_uri, ".jpg")
        garment_path = save_data_uri_to_temp(garment_uri, ".jpg")

        client = make_client()
        api_info = client.view_api(return_format="dict")
        named = api_info.get("named_endpoints", {})
        unnamed = api_info.get("unnamed_endpoints", {})

        # Auto-discover the try-on endpoint that accepts >= 2 image parameters
        target_api = None
        target_fn_idx = None
        target_params = []

        def count_image_params(params):
            c = 0
            for p in params:
                comp = (p.get("component") or "").lower()
                ptype = (p.get("python_type", {}).get("type") or "").lower()
                if "image" in comp or "filepath" in ptype:
                    c += 1
            return c

        for ep_name, ep_data in named.items():
            params = ep_data.get("parameters", [])
            if count_image_params(params) >= 2:
                target_api = ep_name
                target_params = params
                break

        if not target_api:
            for fn_idx, ep_data in unnamed.items():
                params = ep_data.get("parameters", [])
                if count_image_params(params) >= 2:
                    target_fn_idx = int(fn_idx)
                    target_params = params
                    break

        if not target_api and target_fn_idx is None:
            raise RuntimeError(
                f"No 2-image try-on endpoint found in {HF_SPACE}. "
                f"Found: {list(named.keys())} / {list(unnamed.keys())}"
            )

        args = []
        img_count = 0
        for p in target_params:
            p_name = (p.get("parameter_name") or p.get("label") or "").lower()
            comp = (p.get("component") or "").lower()
            p_type = (p.get("python_type", {}).get("type") or "").lower()
            has_default = p.get("parameter_has_default", False)
            default_val = p.get("parameter_default")

            if "image" in comp or "filepath" in p_type:
                if img_count == 0:
                    args.append(handle_file(person_path))
                else:
                    args.append(handle_file(garment_path))
                img_count += 1
            elif "category" in p_name:
                args.append(category)
            elif has_default:
                args.append(default_val)
            elif "bool" in p_type:
                args.append(True)
            elif "int" in p_type:
                args.append(30)
            elif "float" in p_type:
                args.append(1.5)
            else:
                args.append("")

        if target_api:
            result = client.predict(*args, api_name=target_api)
        else:
            result = client.predict(*args, fn_index=target_fn_idx)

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
        for p in (person_path, garment_path):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
