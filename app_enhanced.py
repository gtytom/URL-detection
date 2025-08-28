import os
import json
import argparse
from typing import List, Union, Dict, Any

import torch
from torch.nn.functional import softmax
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from flask import Flask, request, jsonify

# 指定最新模型路径，确保能找到模型
DEFAULT_MODEL_PATH = "saved_models_complex\\complex_model_20250827_155909_final"

def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    try:
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device("mps")
    except Exception:
        pass
    return torch.device("cpu")

def load_tokenizer(model_dir: str, tokenizer_dir: str = None):
    # Prefer tokenizer saved alongside model
    errors = []
    try:
        return AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    except Exception as e:
        errors.append(f"model_dir load failed: {e}")
    if tokenizer_dir:
        try:
            return AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
        except Exception as e:
            errors.append(f"tokenizer_dir load failed: {e}")
    # Final attempt: check env TOKENIZER_DIR
    env_tok = os.environ.get('TOKENIZER_DIR')
    if env_tok:
        try:
            return AutoTokenizer.from_pretrained(env_tok, local_files_only=True)
        except Exception as e:
            errors.append(f"env TOKENIZER_DIR load failed: {e}")
    # No online fallback in offline mode
    raise RuntimeError(
        "Failed to load tokenizer locally. Provide --tokenizer_dir or set TOKENIZER_DIR.\n" + " | ".join(errors)
    )

def load_model(model_dir: str, device: torch.device, num_labels: int = 2):
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_dir,
            local_files_only=True
        )
    except Exception as e:
        raise RuntimeError(f"Failed to load model from {model_dir}: {e}")
    # 确保标签数一致
    if getattr(model.config, 'num_labels', None) != num_labels:
        model.config.num_labels = num_labels
    model.to(device)
    model.eval()
    return model

def create_app(model_dir: str, max_length: int = 128, batch_size: int = 32, tokenizer_dir: str = None):
    device = select_device()
    tokenizer = load_tokenizer(model_dir, tokenizer_dir)
    model = load_model(model_dir, device)

    app = Flask(__name__)

    @app.route('/health', methods=['GET'])
    def health():
        return jsonify({
            'status': 'ok',
            'device': str(device),
            'model_dir': model_dir,
            'num_labels': int(model.config.num_labels),
            'tokenizer_source': tokenizer_dir or model_dir
        })

    def _predict_batch(texts: List[str]) -> Dict[str, Any]:
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            outputs = model(**encoded)
            probs = softmax(outputs.logits, dim=-1).detach().cpu().numpy()
            preds = probs.argmax(axis=-1).tolist()
        return {
            'predictions': preds,
            'probabilities': probs.tolist()
        }

    @app.route('/predict', methods=['POST'])
    def predict():
        try:
            payload = request.get_json(force=True)
        except Exception:
            return jsonify({'error': 'Invalid JSON body'}), 400

        texts: Union[str, List[str]] = payload.get('text')
        if texts is None:
            return jsonify({'error': "Field 'text' is required (str or list[str])"}), 400

        threshold = payload.get('threshold')  # optional
        current_batch_size = int(payload.get('batch_size', batch_size))

        # 统一为list
        if isinstance(texts, str):
            texts_list = [texts]
        elif isinstance(texts, list) and all(isinstance(t, str) for t in texts):
            texts_list = texts
        else:
            return jsonify({'error': "'text' must be string or list of strings"}), 400

        results: List[Dict[str, Any]] = []
        for i in range(0, len(texts_list), current_batch_size):
            batch = texts_list[i:i + current_batch_size]
            out = _predict_batch(batch)
            # 二分类阈值
            if threshold is not None and model.config.num_labels == 2:
                probs = out['probabilities']
                preds = [1 if p[1] >= float(threshold) else 0 for p in probs]
            else:
                preds = out['predictions']
            for t, p, pr in zip(batch, preds, out['probabilities']):
                results.append({'text': t, 'label': int(p), 'probs': pr})

        return jsonify({
            'count': len(results),
            'results': results
        })

    return app

def parse_args():
    parser = argparse.ArgumentParser(description='BERT Inference API')
    parser.add_argument('--model_dir', type=str, required=False,
                        default=os.environ.get('MODEL_DIR', DEFAULT_MODEL_PATH))
    parser.add_argument('--select_latest', action='store_true',
                        help='Automatically select latest subdir in model_dir')
    parser.add_argument('--tokenizer_dir', type=str, required=False,
                        default=os.environ.get('TOKENIZER_DIR', None),
                        help='Path to local tokenizer directory (contains vocab.txt/tokenizer.json)')
    parser.add_argument('--host', type=str, default=os.environ.get('HOST', '0.0.0.0'))
    parser.add_argument('--port', type=int, default=int(os.environ.get('PORT', '8000')))
    parser.add_argument('--max_length', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=32)
    return parser.parse_args()

def resolve_model_path(model_dir: str, select_latest: bool) -> str:
    # 如果直接指定了模型目录（如DEFAULT_MODEL_PATH），直接返回
    if not select_latest:
        return model_dir
    if not os.path.isdir(model_dir):
        return model_dir
    # 选择最新的子目录
    subdirs = [os.path.join(model_dir, d) for d in os.listdir(model_dir)
               if os.path.isdir(os.path.join(model_dir, d))]
    if not subdirs:
        return model_dir
    subdirs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return subdirs[0]

if __name__ == '__main__':
    args = parse_args()
    # 如果用户没有指定--model_dir，则用DEFAULT_MODEL_PATH
    resolved = resolve_model_path(args.model_dir, args.select_latest)
    if not os.path.exists(resolved):
        raise RuntimeError(f"Model directory not found: {resolved}")
    app = create_app(model_dir=resolved, max_length=args.max_length, batch_size=args.batch_size, tokenizer_dir=args.tokenizer_dir)
    app.run(host=args.host, port=args.port, threaded=True)