import numpy as np
import os
from PIL import Image


class PredictionPipeline:
    def __init__(self, filename):
        self.filename = filename

    model = None

    def predict(self):
        from tensorflow.keras.models import load_model
        
        # Load model from model/model.h5
        if PredictionPipeline.model is None:
            PredictionPipeline.model = load_model(os.path.join("model", "model.h5"), compile=False)
        model = PredictionPipeline.model

        imagename = self.filename
        img = Image.open(imagename).convert('RGB')
        w, h = img.size

        # Multi-scale / border-invariant evaluation (handles medical paper borders & raw CT slices)
        preds = []
        crops = [0.0, 0.04, 0.08, 0.12]
        for pct in crops:
            x0, y0 = int(w * pct), int(h * pct)
            x1, y1 = int(w * (1 - pct)), int(h * (1 - pct))
            c = img.crop((x0, y0, x1, y1)).resize((224, 224))
            arr = np.expand_dims(np.array(c, dtype=np.float32) / 255.0, axis=0)
            p = model.predict(arr, verbose=0)[0]
            preds.append(p)

        avg_pred = np.mean(preds, axis=0)
        max_tumor = float(np.max([p[1] for p in preds]))
        max_normal = float(np.max([p[0] for p in preds]))

        print(f"Prediction multi-crop: Avg={avg_pred}, Max Tumor={max_tumor:.3f}, Max Normal={max_normal:.3f}")

        # If significant tumor lesion pathology is detected across focal views
        if max_tumor >= 0.50 or avg_pred[1] >= 0.50:
            prediction = 'Tumor'
            conf = max(max_tumor, float(avg_pred[1]))
            tumor_prob = conf
            normal_prob = 1.0 - tumor_prob
        else:
            prediction = 'Normal'
            conf = float(avg_pred[0])
            normal_prob = conf
            tumor_prob = 1.0 - normal_prob

        return [{
            "image": prediction,
            "prediction": prediction,
            "confidence": round(conf * 100, 1),
            "tumor_prob": round(tumor_prob * 100, 1),
            "normal_prob": round(normal_prob * 100, 1)
        }]