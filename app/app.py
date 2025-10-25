import os
import sys
import pandas as pd
import time
import logging
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from datetime import datetime

sys.path.append(os.path.abspath('./src'))
from preprocessing import load_train_data, run_preproc
from scorer import make_pred, get_predictions_proba, save_feature_importance_json
from visualization import plot_score_distribution

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/app/logs/service.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ProcessingService:
    def __init__(self):
        logger.info('Initializing ProcessingService...')
        self.input_dir = '/app/input'
        self.output_dir = '/app/output'
        self.train = load_train_data()
        logger.info('Service initialized')

    def process_single_file(self, file_path):
        try:
            logger.info('Processing file: %s', file_path)
            input_df = pd.read_csv(file_path).drop(columns=['name_1', 'name_2', 'street', 'post_code'])

            logger.info('Starting preprocessing')
            processed_df = run_preproc(self.train, input_df)
            
            logger.info('Making prediction')
            submission = make_pred(processed_df, file_path)
            
            logger.info('Getting prediction probabilities for visualization')
            prediction_scores = get_predictions_proba(processed_df)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_name = os.path.splitext(os.path.basename(file_path))[0]
            
            logger.info('Preparing submission file')
            output_filename = f"predictions_{timestamp}_{base_name}.csv"
            submission.to_csv(os.path.join(self.output_dir, output_filename), index=False)
            logger.info('Predictions saved to: %s', output_filename)
            
            logger.info('Generating feature importance JSON')
            json_filename = f"feature_importance_{timestamp}_{base_name}.json"
            json_path = os.path.join(self.output_dir, json_filename)
            save_feature_importance_json(json_path, top_n=5)
            logger.info('Feature importance saved to: %s', json_filename)
            
            logger.info('Generating score distribution plot')
            plot_filename = f"score_distribution_{timestamp}_{base_name}.png"
            plot_path = os.path.join(self.output_dir, plot_filename)
            plot_score_distribution(prediction_scores, plot_path)
            logger.info('Score distribution plot saved to: %s', plot_filename)
            
            logger.info('All outputs generated successfully!')

        except Exception as e:
            logger.error('Error processing file %s: %s', file_path, e, exc_info=True)
            return


class FileHandler(FileSystemEventHandler):
    def __init__(self, service):
        self.service = service

    def on_created(self, event):
        if not event.is_directory and event.src_path.endswith(".csv"):
            logger.debug('New file detected: %s', event.src_path)
            self.service.process_single_file(event.src_path)

if __name__ == "__main__":
    logger.info('Starting ML scoring service...')
    service = ProcessingService()
    observer = Observer()
    observer.schedule(FileHandler(service), path=service.input_dir, recursive=False)
    observer.start()
    logger.info('File observer started')
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info('Service stopped by user')
        observer.stop()
    observer.join()