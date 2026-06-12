from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import io, json


from core import validators as v

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # dev mode
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # dev mode: allow all
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def read_file(file: UploadFile) -> pd.DataFrame:
    name = file.filename.lower()
    data = file.file.read()

    if name.endswith(".csv"):
        return pd.read_csv(io.BytesIO(data))
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(io.BytesIO(data))
    raise ValueError("Only CSV or XLSX files allowed")
@app.post("/headers")
async def headers(file: UploadFile = File(...)):
    df = read_file(file)
    return {"headers": [str(c) for c in df.columns]}

@app.get("/health")
def health():
    return {"ok": True}

@app.get("/checks")
def list_checks():
    checks = [c for c in dir(v) if c.startswith("check_")]
    return {"checks": [{"check_id": c} for c in checks]}



@app.post("/validate")
async def validate(
    file: UploadFile = File(...),
    id_col: str = Form("Respondent"),
    selected_checks: str = Form(...)
):
    df = read_file(file)

    # override Respondent_Col globally
    v.Respondent_Col = id_col

    checks = json.loads(selected_checks)
    results = []

    for item in checks:
        fn = getattr(v, item["check_id"])
        params = item.get("params", {})
        try:
            ok = fn(df, **params)
            status = "PASS" if ok is True else ("FAIL" if ok is False else "SKIP")
        except Exception as e:
            status = "ERROR"

        results.append({
            "check_id": item["check_id"],
            "status": status
        })

    return {
        "file": file.filename,
        "rows": len(df),
        "results": results
    }



@app.post("/run_pipeline")
async def run_pipeline(
    file: UploadFile = File(...),
    id_col: str = Form("Respondent"),
    questionPrefix: str = Form(""),
    steps: str = Form(...),
):
    df = read_file(file)
    v.Respondent_Col = id_col

    steps_list = json.loads(steps)
    results = []

    for s in steps_list:
        fn_name = s.get("fnName")
        config = s.get("config", {})
        # Convert comma-separated option values to list
        if "option_vals" in config and isinstance(config["option_vals"], str):
            config["option_vals"] = [
                v.strip() for v in config["option_vals"].split(",") if v.strip()
            ]
                # Special parsing for expected_values if it's a comma string
        if "expected_values" in config and isinstance(config["expected_values"], str):
            config["expected_values"] = [
                x.strip() for x in config["expected_values"].split(",") if x.strip() != ""
            ]

        if "termination_value" in config:
            try:
                config["termination_value"] = int(config["termination_value"])
            except Exception:
                pass
        # Parse allowed_parent_values if comma-separated string
        if "allowed_parent_values" in config and isinstance(config["allowed_parent_values"], str):
            config["allowed_parent_values"] = [
                v.strip() for v in config["allowed_parent_values"].split(",") if v.strip()
            ]
        fn = getattr(v, fn_name, None)

        if fn is None:
            results.append({
                "fnName": fn_name,
                "status": "ERROR",
                "detail": "Function not found"
            })
            continue

        try:
            result = fn(
                df,
                q_prefix=questionPrefix,
                **config
            )

            if result is None:
                results.append({
                    "fnName": fn_name,
                    "status": "SKIP",
                    "detail": "Function returned None"
                })
            else:
                result["fnName"] = fn_name
                results.append(result)

        except Exception as e:
            results.append({
                "fnName": fn_name,
                "status": "ERROR",
                "detail": str(e)
            })

    return {
        "rows": int(len(df)),
        "id_col": id_col,
        "questionPrefix": questionPrefix,
        "results": results
    }