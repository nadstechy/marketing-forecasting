import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_marketing_spends_data(n_months=24):
    """
    Generate synthetic marketing spends data
    Includes TV, Digital, Print, Radio spends and Target Sales
    """
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Create date range
    end_date = datetime.now()
    start_date = end_date - timedelta(days=n_months*30)
    dates = pd.date_range(start=start_date, end=end_date, freq='M')
    
    # Generate synthetic data
    n_points = len(dates)
    
    # Marketing spends (in thousands)
    tv_spends = np.random.normal(loc=100, scale=20, size=n_points)  # TV spends
    digital_spends = np.random.normal(loc=150, scale=30, size=n_points)  # Digital spends
    print_spends = np.random.normal(loc=75, scale=15, size=n_points)  # Print spends
    radio_spends = np.random.normal(loc=50, scale=10, size=n_points)  # Radio spends
    
    # Create a realistic target sales based on marketing spends with some noise
    # Assume marketing effectiveness: TV: 0.8, Digital: 1.2, Print: 0.5, Radio: 0.4
    target_sales = (
        tv_spends * 0.8 + 
        digital_spends * 1.2 + 
        print_spends * 0.5 + 
        radio_spends * 0.4 +
        np.random.normal(loc=0, scale=10, size=n_points)  # Add noise
    )
    
    # Ensure no negative values
    tv_spends = np.abs(tv_spends)
    digital_spends = np.abs(digital_spends)
    print_spends = np.abs(print_spends)
    radio_spends = np.abs(radio_spends)
    target_sales = np.abs(target_sales)
    
    # Create DataFrame
    df = pd.DataFrame({
        'date': dates,
        'tv_spends': tv_spends,
        'digital_spends': digital_spends,
        'print_spends': print_spends,
        'radio_spends': radio_spends,
        'target_sales': target_sales
    })
    
    # Round to 2 decimal places
    numeric_cols = ['tv_spends', 'digital_spends', 'print_spends', 'radio_spends', 'target_sales']
    df[numeric_cols] = df[numeric_cols].round(2)
    
    return df

def save_data(df, filename='marketing_spends.csv'):
    """Save the generated data to a CSV file"""
    filepath = os.path.join('data', filename)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f"Data saved to {filepath}")
    return filepath

if __name__ == "__main__":
    # Generate and save data
    df = generate_marketing_spends_data()
    save_data(df)
    print("Sample of generated data:")
    print(df.head())