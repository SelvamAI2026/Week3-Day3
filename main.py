
import os
import re
import json
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "input" / "Product_Master.csv"
OUTPUT_DIR = BASE_DIR / "output"

FINAL_FILE = OUTPUT_DIR / "Final_Cleaned_Product_Master.csv"
CLEANING_REPORT = OUTPUT_DIR / "Cleaning_Report.csv"
VALIDATION_REPORT = OUTPUT_DIR / "Validation_Report.txt"

MODEL = "gpt-4o-mini"

# Only these fields can be cleaned by AI.
AI_FIELDS = [
    "ProductName",
    "Brand",
    "Department",
    "Class",
    "SubClass"
]

# These fields must never be modified by AI.
PROTECTED_FIELDS = [
    "ProductCode",
    "AlternateProductCodes",
    "Purchaseprice",
    "PurchaseUnit",
    "PurchaseTax",
    "Salesprice",
    "SalesUnit",
    "SalesTax",
    "MRP"
]

# Fields that should be standardized to uppercase.
UPPERCASE_FIELDS = [
    "ProductName",
    "Brand",
    "Department",
    "Class",
    "SubClass"
]

# Numeric validation fields.
NUMERIC_FIELDS = [
    "Purchaseprice",
    "PurchaseUnit",
    "Salesprice",
    "SalesUnit",
    "MRP"
]

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")

if not API_KEY:
    raise ValueError(
        "OPENAI_API_KEY not found. "
        "Please configure your .env file."
    )

client = OpenAI(
    api_key=API_KEY,
    timeout=90,
    max_retries=2
)


# ==========================================================
# 2. BASIC DATA CLEANING
# ==========================================================

def clean_spaces(value):

    if pd.isna(value):
        return ""

    value = str(value).strip()

    value = re.sub(r"\s+", " ", value)

    return value


def normalize_text(field, value):

    value = clean_spaces(value)

    if field in UPPERCASE_FIELDS:
        value = value.upper()

    return value


# ==========================================================
# 3. LOAD CSV FILE
# ==========================================================

def load_csv():

    print("\nSTEP 1: LOADING CSV FILE")
    print("-" * 50)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"CSV file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig"
    )

    if df.empty:
        raise ValueError("Input CSV is empty.")

    if len(df.columns) != len(set(df.columns)):
        raise ValueError(
            "Duplicate column names found in input CSV."
        )

    print("CSV loaded successfully!")
    print("Total Products:", len(df))
    print("Total Columns:", len(df.columns))

    return df


# ==========================================================
# 4. ANALYSE PRODUCT DATA
# ==========================================================

def analyse_data(df):

    print("\nSTEP 2: ANALYSING PRODUCT DATA")
    print("-" * 50)

    print("\nCSV Columns:")

    for column in df.columns:
        print("-", column)

    print("\nMissing Values:")

    for column in df.columns:

        missing = (
            df[column]
            .astype(str)
            .str.strip()
            .eq("")
            .sum()
        )

        if missing:
            print(f"{column}: {missing}")

    if "ProductCode" in df.columns:

        codes = df["ProductCode"].str.strip()

        duplicates = codes[
            codes.ne("")
        ].duplicated(keep=False).sum()

        print("\nDuplicate Product Codes:", duplicates)

    print("\nData analysis completed!")


# ==========================================================
# 5. OPENAI AI CLEANING
# ==========================================================

def ai_clean_product(product_data):

    # Create a dynamic JSON schema.
    properties = {}

    for field in product_data.keys():

        properties[field] = {
            "type": "string",
            "description": (
                f"Clean and standardize the {field} value. "
                "Do not invent missing information."
            )
        }

    schema = {
        "type": "object",
        "properties": properties,
        "required": list(product_data.keys()),
        "additionalProperties": False
    }

    prompt = f"""
You are an expert Product Master Data Cleaning Assistant.

Your task is to clean the supplied product master text fields.

CLEANING RULES:

1. Remove leading and trailing spaces.
2. Remove unnecessary spaces between words.
3. Correct obvious spelling mistakes.
4. Standardize product names.
5. Standardize brand names.
6. Standardize department and classification names.
7. Preserve the original product meaning.
8. Never invent missing information.
9. Never guess missing product attributes.
10. Never replace a brand with another brand.
11. If a value is ambiguous, preserve the original value.
12. Return only the fields provided in the input.
13. Return valid structured JSON.

IMPORTANT:
These are product master records. Accuracy is more
important than aggressive correction.

INPUT PRODUCT DATA:

{json.dumps(product_data, ensure_ascii=False, indent=2)}

Clean the supplied values and return the structured result.
"""

    response = client.responses.create(
        model=MODEL,
        input=prompt,
        text={
            "format": {
                "type": "json_schema",
                "name": "clean_product_data",
                "strict": True,
                "schema": schema
            }
        }
    )

    if not response.output_text:
        raise ValueError(
            "OpenAI returned an empty response."
        )

    result = json.loads(response.output_text)

    return result


# ==========================================================
# 6. PROCESS ALL PRODUCTS
# ==========================================================

def process_products(original_df):

    print("\nSTEP 3: OPENAI DATA CLEANING")
    print("-" * 50)

    cleaned_df = original_df.copy()

    report = []

    ai_fields = [
        field for field in AI_FIELDS
        if field in original_df.columns
    ]

    if not ai_fields:
        raise ValueError(
            "None of the configured AI_FIELDS "
            "were found in the CSV."
        )

    print("AI Fields:", ai_fields)

    for index, row in original_df.iterrows():

        product_number = index + 1

        product_code = row.get("ProductCode", "")

        print(
            f"\nProcessing Product "
            f"{product_number}/{len(original_df)}"
        )

        print("Product Code:", product_code)

        original_data = {}

        for field in ai_fields:
            original_data[field] = clean_spaces(
                row[field]
            )

        try:

            # Send product text to OpenAI.
            ai_result = ai_clean_product(
                original_data
            )

            # Apply returned values.
            for field in ai_fields:

                original_value = original_data[field]

                proposed_value = ai_result[field]

                # Do not allow AI to fill blank values.
                if not original_value:
                    proposed_value = ""

                cleaned_value = normalize_text(
                    field,
                    proposed_value
                )

                cleaned_df.at[index, field] = (
                    cleaned_value
                )

                if original_value != cleaned_value:

                    report.append({
                        "ProductCode": product_code,
                        "Field": field,
                        "OriginalValue": original_value,
                        "CleanedValue": cleaned_value,
                        "Status": "CHANGED"
                    })

            print("OpenAI cleaning successful!")

        except Exception as error:

            print("OpenAI Error:", str(error))

            # Keep original values if AI fails.
            for field in ai_fields:

                original_value = original_data[field]

                cleaned_value = normalize_text(
                    field,
                    original_value
                )

                cleaned_df.at[index, field] = (
                    cleaned_value
                )

                report.append({
                    "ProductCode": product_code,
                    "Field": field,
                    "OriginalValue": original_value,
                    "CleanedValue": cleaned_value,
                    "Status": "AI_FAILED_REVIEW"
                })

        # Small delay between API calls.
        time.sleep(0.2)

    return cleaned_df, report


# ==========================================================
# 7. VALIDATE CLEANED DATA
# ==========================================================

def validate_data(original_df, cleaned_df, report):

    print("\nSTEP 4: DATA VALIDATION")
    print("-" * 50)

    issues = []

    # Check record count.
    if len(original_df) != len(cleaned_df):

        issues.append(
            "Product record count has changed."
        )

    # Check original column order.
    if list(original_df.columns) != list(cleaned_df.columns):

        issues.append(
            "CSV column names or order have changed."
        )

    # Check protected columns.
    for field in PROTECTED_FIELDS:

        if field in original_df.columns:

            if not original_df[field].equals(
                cleaned_df[field]
            ):

                issues.append(
                    f"Protected field modified: {field}"
                )

    # Check product codes.
    if "ProductCode" in cleaned_df.columns:

        codes = cleaned_df["ProductCode"].str.strip()

        if codes.eq("").any():

            issues.append(
                "Missing ProductCode found."
            )

        duplicates = codes[
            codes.ne("")
        ].duplicated(keep=False)

        if duplicates.any():

            issues.append(
                "Duplicate ProductCode found."
            )

        if not original_df["ProductCode"].equals(
            cleaned_df["ProductCode"]
        ):

            issues.append(
                "ProductCode values were modified."
            )

    # Check mandatory product names.
    if "ProductName" in cleaned_df.columns:

        if cleaned_df["ProductName"].str.strip().eq("").any():

            issues.append(
                "Missing ProductName found."
            )

    # Validate numeric fields.
    for field in NUMERIC_FIELDS:

        if field in cleaned_df.columns:

            values = cleaned_df[field].str.strip()

            invalid = (
                values.ne("")
                & pd.to_numeric(
                    values,
                    errors="coerce"
                ).isna()
            )

            if invalid.any():

                issues.append(
                    f"Invalid numeric values in {field}: "
                    f"{int(invalid.sum())}"
                )

    # Check AI failures.
    failed_count = sum(
        1 for item in report
        if item["Status"] == "AI_FAILED_REVIEW"
    )

    if failed_count:

        issues.append(
            f"AI failed for {failed_count} field(s)."
        )

    if issues:

        print("\nVALIDATION WARNINGS:")

        for issue in issues:
            print("WARNING:", issue)

    else:

        print("All validation checks passed!")

    return issues


# ==========================================================
# 8. EXPORT FINAL CSV AND REPORTS
# ==========================================================

def export_files(cleaned_df, report, issues):

    print("\nSTEP 5: GENERATING OUTPUT FILES")
    print("-" * 50)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Export final cleaned product master.
    cleaned_df.to_csv(
        FINAL_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # Export field-level cleaning report.
    report_columns = [
        "ProductCode",
        "Field",
        "OriginalValue",
        "CleanedValue",
        "Status"
    ]

    report_df = pd.DataFrame(
        report,
        columns=report_columns
    )

    report_df.to_csv(
        CLEANING_REPORT,
        index=False,
        encoding="utf-8-sig"
    )

    # Export validation report.
    with open(
        VALIDATION_REPORT,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "OPENAI ETP PRODUCT MASTER AUTOMATION\n"
        )

        file.write("=" * 50 + "\n")

        file.write(
            f"Total Products: {len(cleaned_df)}\n"
        )

        file.write(
            f"Changed Fields: "
            f"{sum(1 for x in report if x['Status'] == 'CHANGED')}\n"
        )

        file.write(
            f"AI Failed Fields: "
            f"{sum(1 for x in report if x['Status'] == 'AI_FAILED_REVIEW')}\n"
        )

        file.write(
            f"Validation Issues: {len(issues)}\n\n"
        )

        if issues:

            file.write("WARNINGS:\n")

            for issue in issues:
                file.write("- " + issue + "\n")

        else:

            file.write(
                "All validation checks passed.\n"
            )

    print("\nOUTPUT FILES CREATED:")

    print("1.", FINAL_FILE)
    print("2.", CLEANING_REPORT)
    print("3.", VALIDATION_REPORT)


# ==========================================================
# 9. MAIN AUTOMATION WORKFLOW
# ==========================================================

def main():

    print("=" * 60)

    print(
        "OPENAI POWERED ETP PRODUCT MASTER AUTOMATION"
    )

    print("=" * 60)

    start_time = time.time()

    try:

        # STEP 1: Load CSV.
        original_df = load_csv()

        # STEP 2: Analyse data.
        analyse_data(original_df)

        # STEP 3: OpenAI cleaning.
        cleaned_df, report = process_products(
            original_df
        )

        # STEP 4: Validate.
        issues = validate_data(
            original_df,
            cleaned_df,
            report
        )

        # STEP 5: Export CSV and reports.
        export_files(
            cleaned_df,
            report,
            issues
        )

        elapsed = round(
            time.time() - start_time,
            2
        )

        print("\n" + "=" * 60)

        print("AUTOMATION COMPLETED!")

        print("Total Products:", len(cleaned_df))

        print(
            "Changed Fields:",
            sum(
                1 for x in report
                if x["Status"] == "CHANGED"
            )
        )

        print("Validation Issues:", len(issues))

        print("Execution Time:", elapsed, "seconds")

        if issues:

            print(
                "\nACTION REQUIRED: Review validation report "
                "before importing the CSV."
            )

        else:

            print(
                "\nSUCCESS: All configured validations passed."
            )

        print("=" * 60)

    except Exception as error:

        print("\nAUTOMATION FAILED!")

        print("Error:", str(error))


# ==========================================================
# 10. EXECUTE
# ==========================================================

if __name__ == "__main__":
    main()
