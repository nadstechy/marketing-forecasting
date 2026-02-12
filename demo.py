#!/usr/bin/env python3
"""
End-to-end demonstration of the Marketing Spend Analysis & Forecasting System
"""

import os
from simple_analyzer import SimpleMarketingAnalyzer

def main():
    print("🚀 Marketing Spend Analysis & Forecasting - End-to-End Demo")
    print("=" * 60)
    
    # Initialize the analyzer
    analyzer = SimpleMarketingAnalyzer()
    
    print("\nStep 1: 📊 Generating Marketing Spend Data")
    print("-" * 40)
    print("Creating 24 months of synthetic marketing spend data...")
    print("Channels: TV, Digital, Print, Radio spends")
    print("Outcome: Target Sales (correlated with marketing spends)")
    
    data = analyzer.generate_data(24)
    print(f"✅ Generated {len(data)} months of data")
    
    # Save the data
    os.makedirs('data', exist_ok=True)
    analyzer.save_data(data, 'data/historical_marketing_spends.csv')
    print("💾 Data saved to data/historical_marketing_spends.csv")
    
    print("\nStep 2: 🤖 Training Linear Regression Model")
    print("-" * 40)
    print("Performing regression analysis to understand relationships...")
    print("Finding coefficients that explain how each marketing channel affects sales")
    
    analyzer.simple_regression()
    print(f"✅ Model trained with coefficients:")
    for channel, coeff in analyzer.coefficients.items():
        print(f"   - {channel.replace('_', ' ').title()}: {coeff:.4f}")
    print(f"   - Intercept: {analyzer.intercept:.4f}")
    
    print("\nStep 3: 🔮 Making Predictions")
    print("-" * 40)
    print("Applying the model to historical data to validate performance...")
    
    # Make predictions on historical data
    for record in data:
        record['predicted_sales'] = analyzer.predict_sales(record)
    
    # Calculate accuracy metrics
    actual_sales = [r['target_sales'] for r in data]
    predicted_sales = [r['predicted_sales'] for r in data]
    
    mse = sum((actual - pred)**2 for actual, pred in zip(actual_sales, predicted_sales)) / len(actual_sales)
    rmse = mse ** 0.5
    
    print(f"✅ Predictions made for {len(data)} records")
    print(f"📊 Model Performance Metrics:")
    print(f"   - Mean Squared Error (MSE): {mse:.4f}")
    print(f"   - Root Mean Squared Error (RMSE): {rmse:.4f}")
    
    print("\nStep 4: 📈 Forecasting Next 12 Months")
    print("-" * 40)
    print("Projecting marketing spends and sales for the next 12 months...")
    print("Based on historical trends and model coefficients")
    
    forecast_data = analyzer.simulate_forecast(12)
    analyzer.save_data(forecast_data, 'data/forecasted_marketing_spends.csv')
    print(f"✅ Forecast generated for 12 months")
    print("💾 Forecast data saved to data/forecasted_marketing_spends.csv")
    
    print("\nStep 5: 📋 Reviewing Results")
    print("-" * 40)
    print("Sample of forecasted data:")
    for i, record in enumerate(forecast_data[:3], 1):
        print(f"   Month {i}:")
        print(f"     - TV: ${record['tv_spends']:,.2f}k")
        print(f"     - Digital: ${record['digital_spends']:,.2f}k")
        print(f"     - Print: ${record['print_spends']:,.2f}k")
        print(f"     - Radio: ${record['radio_spends']:,.2f}k")
        print(f"     - Predicted Sales: ${record['predicted_sales']:,.2f}k")
    
    print(f"\nStep 6: 🎯 Key Insights")
    print("-" * 40)
    
    # Find the most impactful channel
    max_coeff_channel = max(analyzer.coefficients, key=analyzer.coefficients.get)
    min_coeff_channel = min(analyzer.coefficients, key=analyzer.coefficients.get)
    
    print(f"   - Highest ROI channel: {max_coeff_channel.replace('_', ' ').title()} ({analyzer.coefficients[max_coeff_channel]:.4f})")
    print(f"   - Lowest ROI channel: {min_coeff_channel.replace('_', ' ').title()} ({analyzer.coefficients[min_coeff_channel]:.4f})")
    
    # Calculate average spends across channels
    avg_tv = sum(r['tv_spends'] for r in data) / len(data)
    avg_digital = sum(r['digital_spends'] for r in data) / len(data)
    avg_print = sum(r['print_spends'] for r in data) / len(data)
    avg_radio = sum(r['radio_spends'] for r in data) / len(data)
    
    print(f"   - Average Monthly Spends:")
    print(f"     • TV: ${avg_tv:,.2f}k")
    print(f"     • Digital: ${avg_digital:,.2f}k")
    print(f"     • Print: ${avg_print:,.2f}k")
    print(f"     • Radio: ${avg_radio:,.2f}k")
    
    print(f"\n🎉 Complete! The marketing spend analysis and forecasting system has been successfully demonstrated.")
    print("\n📁 Files created:")
    print("   - data/historical_marketing_spends.csv")
    print("   - data/forecasted_marketing_spends.csv")
    
    print(f"\n💡 Next Steps:")
    print("   1. Install full dependencies: pip install -r requirements.txt")
    print("   2. Run complete workflow: python main.py --workflow")
    print("   3. Launch UI: streamlit run ui/app.py")
    print("   4. Test LangChain agents: python main.py --agent")

if __name__ == "__main__":
    main()