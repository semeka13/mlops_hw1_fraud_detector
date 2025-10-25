import pandas as pd
import numpy as np
import logging
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, classification_report
from catboost import CatBoostClassifier
from preprocessing import add_time_features, add_distance_features

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

RANDOM_STATE = 42
TARGET_COL = 'target'
CATEGORICAL_COLS = ['gender', 'merch', 'cat_id', 'one_city', 'us_state', 'jobs']
CONTINUOUS_COLS = ['amount', 'population_city']
N_CATS = 50


def preprocess_train_data(train_df):
    logger.info('Starting preprocessing...')
    
    train_df = train_df.drop(columns=['name_1', 'name_2', 'street', 'post_code'])
    logger.info(f'Raw train data shape: {train_df.shape}')
    
    train_df = add_time_features(train_df)
    logger.info('Time features added')
    
    for col in CATEGORICAL_COLS:
        new_col = col + '_cat'
        
        temp_df = train_df\
            .groupby(col, dropna=False)[[TARGET_COL]]\
            .count()\
            .sort_values(TARGET_COL, ascending=False)\
            .reset_index()\
            .set_axis([col, 'count'], axis=1)\
            .reset_index()
        
        temp_df['index'] = temp_df.apply(
            lambda x: np.nan if pd.isna(x[col]) else x['index'], 
            axis=1
        )
        temp_df[new_col] = [
            'cat_NAN' if pd.isna(x) else 'cat_' + str(x) if x < N_CATS else f'cat_{N_CATS}+' 
            for x in temp_df['index']
        ]
        
        train_df = train_df.merge(temp_df[[col, new_col]], how='left', on=col)
    
    logger.info('Categorical encoding completed')
    
    train_df = add_distance_features(train_df)
    CONTINUOUS_COLS.append('distance')
    logger.info('Distance features added')
    
    categorical_cols_encoded = [x + '_cat' for x in CATEGORICAL_COLS]
    categorical_cols_encoded.extend(['hour', 'year', 'month', 'day_of_month', 'day_of_week'])
    
    for col in categorical_cols_encoded:
        train_df[col] = train_df[col].fillna('cat_NAN')
        
        means_tb = train_df.groupby(col)[[TARGET_COL]].mean()\
                           .reset_index().rename(columns={TARGET_COL: f'{col}_mean_enc'})
        
        train_df = train_df.merge(means_tb, how='left', on=col)
    
    logger.info('Mean encoding completed')
    
    for col in CONTINUOUS_COLS:
        train_df[col] = train_df[col].fillna(train_df[col].mean())
        train_df[col + '_log'] = np.log(train_df[col] + 1)
    
    logger.info('Continuous features preprocessing completed')
    logger.info(f'Final preprocessed shape: {train_df.shape}')
    
    return train_df


def train_model(train_df):
    logger.info('Preparing data for training...')
    
    y = train_df[TARGET_COL]
    X = train_df.drop(columns=[TARGET_COL])
    
    cols_to_drop = CATEGORICAL_COLS + CONTINUOUS_COLS + ['distance']
    X = X.drop(columns=[col for col in cols_to_drop if col in X.columns])
    
    categorical_features = [col for col in X.columns if '_cat' in col and '_mean_enc' not in col]
    
    logger.info(f'Feature matrix shape: {X.shape}')
    logger.info(f'Number of features: {len(X.columns)}')
    logger.info(f'Categorical features: {categorical_features}')
    logger.info(f'Target distribution: {y.value_counts().to_dict()}')
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    
    logger.info(f'Train size: {len(X_train)}, Validation size: {len(X_val)}')
    
    logger.info('Starting model training...')
    
    model = CatBoostClassifier(
        iterations=1000,
        learning_rate=0.05,
        depth=6,
        loss_function='Logloss',
        eval_metric='AUC',
        random_seed=RANDOM_STATE,
        logging_level='Verbose',
        task_type='CPU',
        early_stopping_rounds=50,
        use_best_model=True
    )
    
    model.fit(
        X_train, y_train,
        cat_features=categorical_features,
        eval_set=(X_val, y_val),
        verbose=100
    )
    
    logger.info('Model training completed')
    
    logger.info('Evaluating model...')
    
    y_pred_proba = model.predict_proba(X_val)[:, 1]
    y_pred = model.predict(X_val)
    
    roc_auc = roc_auc_score(y_val, y_pred_proba)
    precision = precision_score(y_val, y_pred)
    recall = recall_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)
    
    logger.info(f'ROC-AUC Score: {roc_auc:.4f}')
    logger.info(f'Precision: {precision:.4f}')
    logger.info(f'Recall: {recall:.4f}')
    logger.info(f'F1 Score: {f1:.4f}')
    
    logger.info('\nClassification Report:')
    logger.info('\n' + classification_report(y_val, y_pred))
    
    feature_importance = model.get_feature_importance()
    feature_names = X.columns
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)
    
    logger.info('\nTop 10 Most Important Features:')
    logger.info('\n' + importance_df.head(10).to_string(index=False))
    
    return model


def main():
    logger.info('=' * 80)
    logger.info('Starting Fraud Detection Model Training')
    logger.info('=' * 80)
    
    logger.info('Loading training data...')
    train_df = pd.read_csv('./data/train.csv')
    logger.info(f'Loaded {len(train_df)} rows')
    
    train_df = preprocess_train_data(train_df)
    
    model = train_model(train_df)
    
    model_path = './models/fraud_detector.cbm'
    model.save_model(model_path)
    logger.info(f'Model saved to {model_path}')
    
    logger.info('=' * 80)
    logger.info('Training completed successfully!')
    logger.info('=' * 80)


if __name__ == '__main__':
    main()

