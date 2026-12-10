import utils.clients
import utils.http_session
import utils.transport
import utils.session
from src.pipeline.training_pipeline import TrainingPipeline
if __name__ == "__main__":
    results = TrainingPipeline("config/config.yaml").run()
    print(results["comparison"].to_string(index=False))
    print("Best model:", results["best_model_name"])
