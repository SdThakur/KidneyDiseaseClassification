import tensorflow as tf
from pathlib import Path
import numpy as np
from urllib.parse import urlparse
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
from cnnClassifier.entity.config_entity import EvaluationConfig
from cnnClassifier.utils.common import read_yaml, create_directories, save_json


class Evaluation:
    def __init__(self, config: EvaluationConfig):
        self.config = config

    def _valid_generator(self):
        datagenerator_kwargs = dict(
            rescale=1./255,
            validation_split=0.30
        )

        dataflow_kwargs = dict(
            target_size=self.config.params_image_size[:-1],
            batch_size=self.config.params_batch_size,
            interpolation="bilinear"
        )

        valid_datagenerator = tf.keras.preprocessing.image.ImageDataGenerator(
            **datagenerator_kwargs
        )

        self.valid_generator = valid_datagenerator.flow_from_directory(
            directory=self.config.training_data,
            subset="validation",
            shuffle=False,
            **dataflow_kwargs
        )

    @staticmethod
    def load_model(path: Path) -> tf.keras.Model:
        return tf.keras.models.load_model(path)

    def evaluation(self):
        self.model = self.load_model(self.config.path_of_model)
        self._valid_generator()
        self.score = self.model.evaluate(self.valid_generator)

        # --- Extended metrics (AUC, sensitivity, specificity) ---
        self.valid_generator.reset()
        y_pred_prob = self.model.predict(self.valid_generator, verbose=0)
        y_pred      = np.argmax(y_pred_prob, axis=1)
        y_true      = self.valid_generator.classes

        self.auc  = float(roc_auc_score(y_true, y_pred_prob[:, 1]))
        cm        = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        self.sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        self.specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

        self.save_score()

    def save_score(self):
        scores = {
            "loss":        round(self.score[0], 4),
            "accuracy":    round(self.score[1], 4),
            "auc":         round(self.auc, 4),
            "sensitivity": round(self.sensitivity, 4),
            "specificity": round(self.specificity, 4),
        }
        save_json(path=Path("scores.json"), data=scores)

    def log_into_mlflow(self):
        try:
            import mlflow  # type: ignore
            import mlflow.keras  # type: ignore
        except ImportError:
            print("MLflow not installed in this environment. Skipping remote MLflow tracking.")
            return

        try:
            import dagshub  # type: ignore
            dagshub.init(repo_owner='SdThakur', repo_name='KidneyDiseaseClassification', mlflow=True)
        except Exception:
            pass

        mlflow.set_registry_uri(self.config.mlflow_uri)
        tracking_url_type_store = urlparse(mlflow.get_tracking_uri()).scheme

        with mlflow.start_run():
            mlflow.log_params(self.config.all_params)
            mlflow.log_metrics({
                "loss":        self.score[0],
                "accuracy":    self.score[1],
                "auc":         self.auc,
                "sensitivity": self.sensitivity,
                "specificity": self.specificity,
            })
            # Model registry does not work with file store
            if tracking_url_type_store != "file":
                mlflow.keras.log_model(self.model, "model", registered_model_name="VGG16Model")
            else:
                mlflow.keras.log_model(self.model, "model")
