"""Usage: python monitor.py new_customers.csv"""
import json, sys
import pandas as pd
from churn.drift import report

reference = pd.read_csv("artifacts/reference.csv")
current = pd.read_csv(sys.argv[1])
current["TotalCharges"] = pd.to_numeric(current["TotalCharges"], errors="coerce")
result = report(reference, current[reference.columns])
print(json.dumps(result, indent=2))
sys.exit(1 if result["drifted"] else 0)
