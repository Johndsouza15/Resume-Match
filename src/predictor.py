"""
src/predictor.py

Compatibility re-export module for src/predict.py.
Ensures both `from src.predict import predict` and `from src.predictor import predict`
function identically.
"""

from src.predict import predict, load_artifacts

if __name__ == "__main__":
    from src.predict import predict
    import json
    res = predict("Python, SQL, 2 yrs exp. MCA degree.", "Role requiring Python, SQL, 2 yrs exp.")
    print(json.dumps(res, indent=2))
