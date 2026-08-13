import pandas as pd
import numpy as np

def get_customer_profile(mobile_no):
    """
    Retrieves the customer's loan details and evaluates them for the mutual fund cross-sell.
    Returns: (profile_string, is_good_customer_boolean)
    """
    try:
        # 1. Load the dataset
        df = pd.read_csv("Customer_Data_.csv")
        
        # Ensure MobileNo is treated as string for safe comparison
        df['MobileNo'] = df['MobileNo'].astype(str)
        mobile_str = str(mobile_no).strip()
        
        # 2. Find the customer
        customer_records = df[df['MobileNo'] == mobile_str]
        
        if customer_records.empty:
            return "Customer not found in the database.", False
            
        # Get the most recent loan record (assuming the last row for that user is the latest)
        latest_loan = customer_records.iloc[-1]
        
        # 3. Apply the Business Logic (Cross-Sell Rule Engine)
        # Criteria: No 30-day DPD, No 90-day DPD, App Score > 7.0
        no_30_dpd = pd.isna(latest_loan['DPD_30'])
        no_90_dpd = pd.isna(latest_loan['DPD_90'])
        good_score = latest_loan['App_score'] > 7.0
        
        is_good_customer = bool(no_30_dpd and no_90_dpd and good_score)
        
        # 4. Format the profile for the LLM Context Injection
        profile_string = f"""
--- CUSTOMER LOAN ACCOUNT DATA ---
Name: {latest_loan['Name']}
Loan Account Number (LAN): {latest_loan['LAN']}
Loan Type: {latest_loan['Loan_type']}
Loan Status: {latest_loan['Loan_status']}
Principal Amount: ₹{latest_loan['Principal_amount']}
EMI Amount: ₹{latest_loan['EMI_amount']}
Tenure Remaining: {latest_loan['Tenure']} months
Interest Rate: {latest_loan['Interest'] * 100}%
"""
        return profile_string.strip(), is_good_customer
        
    except Exception as e:
        print(f"[ERROR] Database Lookup Failed: {e}")
        return f"Database Error: Could not retrieve customer data.", False

# Quick local test (Run this file directly to verify)
if __name__ == "__main__":
    # Testing Karthik Reddy's number from the dataset
    context, cross_sell_flag = get_customer_profile("9625095466")
    print("Cross-Sell Eligible:", cross_sell_flag)
    print(context)