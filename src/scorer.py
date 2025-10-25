import pandas as pd
import logging
import json
from catboost import CatBoostClassifier, Pool

# Настройка логгера
logger = logging.getLogger(__name__)

logger.info('Importing pretrained model...')

# Import model
model = CatBoostClassifier()
model.load_model('./models/fraud_detector.cbm')

# Define optimal threshold
model_th = 0.98
CATEGORICAL_FEATURES = ['gender_cat', 'merch_cat', 'cat_id_cat', 'one_city_cat', 'us_state_cat', 'jobs_cat']

logger.info('Pretrained model imported successfully...')

# Make prediction
def make_pred(dt, path_to_file):
    
    # Create Pool with categorical features specified
    pool = Pool(dt, cat_features=CATEGORICAL_FEATURES)
    
    # Make submission dataframe
    submission = pd.DataFrame({
        'index':  pd.read_csv(path_to_file).index,
        'prediction': (model.predict_proba(pool)[:, 1] > model_th) * 1
    })
    logger.info('Prediction complete for file: %s', path_to_file)

    # Return proba for positive class
    return submission


def get_predictions_proba(dt):
    pool = Pool(dt, cat_features=CATEGORICAL_FEATURES)
    proba = model.predict_proba(pool)[:, 1]
    logger.info('Generated prediction probabilities')
    return proba


def get_feature_importance(top_n=5):
    try:
        feature_importance = model.get_feature_importance()
        feature_names = model.feature_names_
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': feature_importance
        }).sort_values('importance', ascending=False)
        
        top_features = importance_df.head(top_n)
        
        result = dict(zip(top_features['feature'], top_features['importance'].tolist()))
        
        logger.info(f'Extracted top {top_n} feature importances')
        return result
    
    except Exception as e:
        logger.error(f'Error extracting feature importance: {e}')
        return {}


def save_feature_importance_json(output_path, top_n=5):
    try:
        importance_dict = get_feature_importance(top_n)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(importance_dict, f, indent=4, ensure_ascii=False)
        
        logger.info(f'Feature importance saved to: {output_path}')
        return True
    
    except Exception as e:
        logger.error(f'Error saving feature importance: {e}')
        return False
