"""Small, cwd-independent Python interface for the prepared experiment tables."""
from common import frame,OUT

AVAILABLE=['brfss65','brfss_full_design','neiss_candidates','neiss_roster','neiss_daily','weather_daily','state_month_climate','population65','R4_geographic_oof_predictions']

def load(name,columns=None):
    if name not in AVAILABLE:raise ValueError('Unknown data table: '+str(name))
    import pandas as pd
    return pd.read_parquet(OUT/'processed'/f'{name}.parquet',columns=columns)

def predict_research_score(harmonized_features):
    """Retrospective model score; not validated future individual fall probability."""
    import joblib
    artifact=joblib.load(OUT/'models/risk_model_export.joblib')
    x=artifact['preprocessor'].transform(harmonized_features[artifact['features']])
    return artifact['model'].predict_proba(x)[:,1]
